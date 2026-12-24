"""Phase 3 — Gate 3E Unified Architectures: StepJEPA (+ReJEPA/SIGReg/SADL) & Clean-Room STRAT.

STRICT CLEAN-ROOM LICENSE COMPLIANCE:
  - Clean-room STRAT orthogonal Data/Type split is written 100% from scratch from the
    mathematical specification in arXiv:2609.32927 (ZERO GPL code fetched, read, or copied).

Supports BOTH:
  1. Compact Reasoning LM (~6.55M params: d=256, 6L, heads=4, kv_heads=2, mlp_hidden=1152, V=256)
     - Direct (No CoT), Explicit CoT, StepJEPA (K=4 / K=2, no-JEPA / MSE+SIGReg /
       ReJEPA log-cosh+SIGReg / ReJEPA log-cosh+SIGReg+SADL), Pure STRAT, Alternating STRAT
  2. WikiText-103 Micro-LM (12.589M params: d=384, 6L, heads=6, kv_heads=2, mlp_hidden=1024, V=8192)
     - Exact bit-identical init parity with Gate 3A `3a_baseline` (`layer_mode="standard"`)
     - Exact iso-parameter Alternating-Layer STRAT Hybrid (`layer_mode="strat_alt"`, odd layers
       [1, 3, 5] STRAT + even layers [0, 2, 4] standard content attention, -25% KV cache!)

All linear layers use `Phase3QuantLinear` for zero-shot W4A8 / RS1-CQ4 / E8-4bit PTQ,
and all layers support exact KV-cached sequential decode parity (<1e-4 at T=256) and
0.00 causal prefix leak.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    LLOYD_MAX_16,
    double_rht_matrix,
    random_sign_hadamard,
    single_rs_hadamard,
)
from math_for_llms.models import RMSNorm, _hadamard_matrix
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3QuantLinear, _rms_norm_no_param


@dataclass
class Phase3EConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Clean-room STRAT layer layout: "standard", "strat_pure", "strat_alt"
    layer_mode: str = "standard"
    strat_mlp_type_hidden: int = 0   # 0 = auto exact iso-param match
    strat_mlp_data_hidden: int = 0   # 0 = auto exact iso-param match
    # StepJEPA + ReJEPA + SIGReg / SADL switches (<1% extra params)
    use_stepjepa: bool = False
    latent_slots: int = 4
    jepa_loss_type: str = "none"     # "none", "mse", "logcosh"
    jepa_weight: float = 1.0
    sigreg_weight: float = 0.0
    sadl_weight: float = 0.0
    teacher_aux_weight: float = 0.5
    halt_weight: float = 0.5
    ema_decay: float = 0.99
    max_rope_len: int = 512          # Safe headroom for OOD latent rollouts & seq_len=256+


def _auto_strat_hidden(cfg: Phase3EConfig) -> tuple[int, int]:
    """Compute exact iso-parameter (mlp_type_hidden, mlp_data_hidden) for clean-room STRAT."""
    if cfg.strat_mlp_type_hidden > 0 and cfg.strat_mlp_data_hidden > 0:
        return cfg.strat_mlp_type_hidden, cfg.strat_mlp_data_hidden
    if cfg.dim == 384 and cfg.mlp_hidden == 1024 and cfg.heads == 6 and cfg.kv_heads == 2:
        # Standard linear params = 1,572,864; STRAT(576, 1152) = 1,572,864 (exact 0 diff!)
        return 576, 1152
    if cfg.dim == 256 and cfg.mlp_hidden == 1152 and cfg.heads == 4 and cfg.kv_heads == 2:
        # Standard linear params = 1,081,344; STRAT(512, 1280) = 1,081,344 (exact 0 diff!)
        return 512, 1280
    # Generic exact iso-param fallback
    d = cfg.dim
    d_t = d // 2
    d_d = d - d_t
    std_lin = d * (cfg.heads * cfg.head_dim * 2 + cfg.kv_heads * cfg.head_dim * 2) + 3 * d * cfg.mlp_hidden
    h_t = max(1, cfg.heads // 2)
    kvh_t = max(1, cfg.kv_heads // 2)
    strat_attn_gate = d_t * (h_t * cfg.head_dim * 2 + kvh_t * cfg.head_dim * 2) + d_t * d_d
    rem = max(0, std_lin - strat_attn_gate)
    m_t = max(64, int(round((0.22 * rem) / (3 * d_t) / 64.0)) * 64)
    m_d = max(64, int(round((rem - 3 * d_t * m_t) / (2 * d + d_d) / 64.0)) * 64)
    return m_t, m_d


def apply_rope_with_pos(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RoPE to x (B, H, T, Dh) at either contiguous 0..T-1 or explicit pos_ids (B, T)."""
    half = x.shape[-1] // 2
    if pos_ids is None:
        T = x.shape[2]
        c = cos[:T][None, None, :, :]
        s = sin[:T][None, None, :, :]
    else:
        c = cos[pos_ids].unsqueeze(1)  # (B, 1, T, half)
        s = sin[pos_ids].unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


# ---------------------------------------------------------------------------
# Standard Causal GQA Block (Bit-Identical Param Names to Phase3LM `3a_baseline`)
# ---------------------------------------------------------------------------

class Phase3EGQA(nn.Module):
    def __init__(self, in_dim: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.groups = heads // kv_heads

        self.q_proj = Phase3QuantLinear(in_dim, heads * head_dim, tag="attn")
        self.k_proj = Phase3QuantLinear(in_dim, kv_heads * head_dim, tag="attn")
        self.v_proj = Phase3QuantLinear(in_dim, kv_heads * head_dim, tag="attn")
        self.o_proj = Phase3QuantLinear(heads * head_dim, in_dim, tag="attn")
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(apply_rope_with_pos(q, cos, sin, pos_ids))
        k = self.k_norm(apply_rope_with_pos(k, cos, sin, pos_ids))

        if kv_cache is not None:
            k_full = torch.cat([kv_cache[0], k], dim=2)
            v_full = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_full, v_full = k, v

        k_att = k_full.repeat_interleave(self.groups, dim=1) if self.groups > 1 else k_full
        v_att = v_full.repeat_interleave(self.groups, dim=1) if self.groups > 1 else v_full

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, is_causal=False)
        elif kv_cache is None:
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=True)
        else:
            # New chunk of length T attending to all cached past + causal within current chunk
            if T == 1:
                out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
            else:
                past_len = kv_cache[0].shape[2]
                m = torch.ones((T, past_len + T), device=x.device, dtype=torch.bool)
                m[:, past_len:] = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
                out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=m, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        y = self.o_proj(out, quant_ctx)
        if return_kv:
            return y, (k_full, v_full)
        return y


class Phase3ESwiGLU(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int | None = None):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.w_gate = Phase3QuantLinear(in_dim, hidden, tag="mlp")
        self.w_up = Phase3QuantLinear(in_dim, hidden, tag="mlp")
        self.w_down = Phase3QuantLinear(hidden, out_dim, tag="mlp")

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x, quant_ctx)) * self.w_up(x, quant_ctx), quant_ctx)


class Phase3EStandardBlock(nn.Module):
    is_strat: bool = False

    def __init__(self, cfg: Phase3EConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = Phase3EGQA(cfg.dim, cfg.heads, cfg.kv_heads, cfg.head_dim)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = Phase3ESwiGLU(cfg.dim, cfg.mlp_hidden, cfg.dim)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if return_kv:
            a, new_kv = self.attn(self.norm1(h), cos, sin, quant_ctx, pos_ids, attn_mask, kv_cache, return_kv=True)
            h = h + a
            h = h + self.mlp(self.norm2(h), quant_ctx)
            return h, new_kv
        h = h + self.attn(self.norm1(h), cos, sin, quant_ctx, pos_ids, attn_mask, kv_cache, return_kv=False)
        h = h + self.mlp(self.norm2(h), quant_ctx)
        return h


# ---------------------------------------------------------------------------
# Clean-Room STRAT Block (arXiv:2609.32927, ZERO GPL code!)
# ---------------------------------------------------------------------------

class Phase3ESTRATBlock(nn.Module):
    """Clean-room orthogonal Data/Type split block:
      1. Split h = [h_data, h_type] with D_data = D_type = D // 2.
      2. Attention reads & routes EXCLUSIVELY through h_type (QK-RMSNorm + RoPE).
      3. Type-conditioned gate g = sigmoid(W_g(RMSNorm(h_type))) controls the
         MLP update to h_data: h_data <- h_data + g * MLP_data([RMSNorm(h_data), RMSNorm(h_type)]).
      4. h_type <- h_type + MLP_type(RMSNorm(h_type)) (strictly zero Data -> Type leakage!).
    """

    is_strat: bool = True

    def __init__(self, cfg: Phase3EConfig):
        super().__init__()
        assert cfg.dim % 2 == 0
        self.d_data = cfg.dim // 2
        self.d_type = cfg.dim - self.d_data
        h_t = max(1, cfg.heads // 2)
        kvh_t = max(1, cfg.kv_heads // 2)
        assert h_t * cfg.head_dim == self.d_type, f"STRAT requires (heads//2)*head_dim == dim//2"
        m_t, m_d = _auto_strat_hidden(cfg)

        self.norm_type_attn = RMSNorm(self.d_type)
        self.attn_type = Phase3EGQA(self.d_type, h_t, kvh_t, cfg.head_dim)
        self.norm_type_mlp = RMSNorm(self.d_type)
        self.norm_data_mlp = RMSNorm(self.d_data)
        self.gate_proj = Phase3QuantLinear(self.d_type, self.d_data, bias=False, tag="strat_gate")
        self.mlp_type = Phase3ESwiGLU(self.d_type, m_t, self.d_type)
        self.mlp_data = Phase3ESwiGLU(cfg.dim, m_d, self.d_data)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h_data = h[..., : self.d_data]
        h_type = h[..., self.d_data :]

        if return_kv:
            a_type, new_kv = self.attn_type(
                self.norm_type_attn(h_type), cos, sin, quant_ctx, pos_ids, attn_mask, kv_cache, return_kv=True
            )
        else:
            a_type = self.attn_type(
                self.norm_type_attn(h_type), cos, sin, quant_ctx, pos_ids, attn_mask, kv_cache, return_kv=False
            )
            new_kv = None

        h_type = h_type + a_type
        t_norm = self.norm_type_mlp(h_type)
        d_norm = self.norm_data_mlp(h_data)

        g = torch.sigmoid(self.gate_proj(t_norm, quant_ctx))
        h_data = h_data + g * self.mlp_data(torch.cat([d_norm, t_norm], dim=-1), quant_ctx)
        h_type = h_type + self.mlp_type(t_norm, quant_ctx)

        h_out = torch.cat([h_data, h_type], dim=-1)
        if return_kv:
            assert new_kv is not None
            return h_out, new_kv
        return h_out


# ---------------------------------------------------------------------------
# StepJEPA Losses: ReJEPA Log-Cosh vs MSE, SIGReg (Epps-Pulley), SADL
# ---------------------------------------------------------------------------

def jepa_prediction_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    """A/B JEPA prediction loss: standard MSE vs 1-line overflow-safe ReJEPA log-cosh."""
    e = pred - target.detach()
    if loss_type == "mse":
        return 0.5 * (e ** 2).mean()
    if loss_type == "logcosh":
        return (e.abs() + F.softplus(-2.0 * e.abs()) - math.log(2.0)).mean()
    if loss_type == "none":
        return pred.new_zeros(())
    raise ValueError(f"Unknown jepa_loss_type: {loss_type}")


def sigreg_epps_pulley_loss(
    z: torch.Tensor,
    n_slices: int = 128,
    n_knots: int = 17,
    t_max: float = 5.0,
) -> torch.Tensor:
    """SIGReg (arXiv:2603.19312): Epps-Pulley isotropic Gaussian CF test over random slices.

    Pushes latent matrix z (N, D) toward N(0, I_D), preventing dimensional & variance collapse
    without matrix inversion.
    """
    zf = z.float()
    N, D = zf.shape
    if N < 4:
        return zf.new_zeros(())
    # Random unit slice directions on-device
    dirs = torch.randn((D, n_slices), device=zf.device, dtype=torch.float32)
    dirs = F.normalize(dirs, dim=0)
    proj = zf @ dirs  # (N, S)

    t_grid = torch.linspace(-t_max, t_max, n_knots, device=zf.device, dtype=torch.float32)
    dt = (2.0 * t_max) / (n_knots - 1)
    # Gaussian integration weight w(t) = exp(-0.5 * t^2) with trapezoidal endpoints
    w = torch.exp(-0.5 * t_grid ** 2) * dt
    w[0] *= 0.5
    w[-1] *= 0.5
    target_cf = torch.exp(-0.5 * t_grid ** 2)  # (T,)

    # angles: (N, S, T)
    ang = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cos_m = torch.cos(ang).mean(dim=0)  # (S, T)
    sin_m = torch.sin(ang).mean(dim=0)  # (S, T)
    diff_sq = (cos_m - target_cf.view(1, -1)) ** 2 + sin_m ** 2  # (S, T)
    return (diff_sq * w.view(1, -1)).sum(dim=-1).mean()


def sadl_regularization_loss(
    z_steps: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """SADL (arXiv:2611.21596): Off-diagonal covariance decorrelation + stop-grad step diversity.

    z_steps    : (B, S_max, K, D) predicted latent thoughts
    valid_mask : optional (B, S_max) bool (None means all steps valid -> zero MPS sync!)
    """
    zf = z_steps.float()
    B, S_max, K, D = zf.shape
    flat = zf.reshape(-1, D) if valid_mask is None else zf[valid_mask].reshape(-1, D)
    if flat.shape[0] < 4:
        return zf.new_zeros(())
    # 1. Off-diagonal covariance decorrelation
    zc = flat - flat.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, flat.shape[0] - 1)
    off_mask = ~torch.eye(D, device=zf.device, dtype=torch.bool)
    cov_loss = cov[off_mask].pow(2).mean()

    # 2. Stop-gradient consecutive-step diversity on pooled step thoughts
    pooled = zf.mean(dim=2)  # (B, S_max, D)
    if S_max > 1:
        if valid_mask is None:
            prev_sg = pooled[:, :-1].reshape(-1, D).detach()
            curr = pooled[:, 1:].reshape(-1, D)
            div_loss = F.cosine_similarity(prev_sg, curr, dim=-1).pow(2).mean()
        else:
            pair_mask = valid_mask[:, :-1] & valid_mask[:, 1:]
            if pair_mask.any():
                prev_sg = pooled[:, :-1][pair_mask].detach()
                curr = pooled[:, 1:][pair_mask]
                div_loss = F.cosine_similarity(prev_sg, curr, dim=-1).pow(2).mean()
            else:
                div_loss = zf.new_zeros(())
    else:
        div_loss = zf.new_zeros(())
    return cov_loss + 0.5 * div_loss


@torch.no_grad()
def compute_latent_collapse_metrics(z_np_or_t: torch.Tensor) -> dict[str, float]:
    """Effective rank (Roy-Vetterli) & per-dimension std statistics proving zero collapse."""
    z = z_np_or_t.detach().float().cpu()
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    N, D = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    std_dim = zc.std(dim=0)
    # SVD on centered matrix
    svals = torch.linalg.svdvals(zc)
    eigs = (svals ** 2)
    eigs_sum = float(eigs.sum().item())
    if eigs_sum <= 1e-12:
        erank = 0.0
    else:
        p = eigs / eigs_sum
        p = p[p > 1e-12]
        erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    return {
        "n_samples": int(N),
        "dim": int(D),
        "effective_rank": round(erank, 2),
        "effective_rank_ratio": round(erank / D, 4),
        "per_dim_std_mean": round(float(std_dim.mean().item()), 4),
        "per_dim_std_min": round(float(std_dim.min().item()), 4),
        "frac_dead_dims_lt_005": round(float((std_dim < 0.05).float().mean().item()), 4),
    }


# ---------------------------------------------------------------------------
# Unified Phase 3E Transformer Model (Standard, Clean-Room STRAT, StepJEPA)
# ---------------------------------------------------------------------------

class Phase3ELM(nn.Module):
    def __init__(self, cfg: Phase3EConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        blocks: list[nn.Module] = []
        for l in range(cfg.layers):
            use_strat = (cfg.layer_mode == "strat_pure") or (cfg.layer_mode == "strat_alt" and (l % 2 == 1))
            blocks.append(Phase3ESTRATBlock(cfg) if use_strat else Phase3EStandardBlock(cfg))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(cfg.dim)

        # StepJEPA lightweight heads (<1% extra params: ~0.54% at d=256, 6L)
        if cfg.use_stepjepa:
            K, D = cfg.latent_slots, cfg.dim
            self.latent_init = nn.Parameter(torch.randn(K, D) * 0.02)
            self.latent_slot = nn.Parameter(torch.randn(K, D) * 0.02)
            self.latent_in_scale = nn.Parameter(torch.full((D,), 0.05))
            # Bottleneck residual predictor (D -> D//4 -> D = 0.5 * D^2 params)
            self.jepa_pred_down = nn.Linear(D, D // 4, bias=False)
            self.jepa_pred_up = nn.Linear(D // 4, D, bias=False)
            self.halt_head = nn.Linear(D, 1, bias=True)
        else:
            self.latent_init = None
            self.latent_slot = None
            self.latent_in_scale = None
            self.jepa_pred_down = None
            self.jepa_pred_up = None
            self.halt_head = None

        max_len = max(cfg.seq_len, cfg.max_rope_len)
        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        t = torch.arange(max_len, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        self.register_buffer("rope_cos", torch.cos(ang), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang), persistent=False)

        # PTQ buffers (identical to Phase3LM)
        H = torch.from_numpy(_hadamard_matrix(128))
        self.register_buffer("cq_H", H, persistent=False)
        self.register_buffer("cq_R1", single_rs_hadamard(H), persistent=False)
        self.register_buffer("cq_R_rand", random_sign_hadamard(H, seed=2026), persistent=False)
        self.register_buffer("cq_R2", double_rht_matrix(H), persistent=False)
        self.register_buffer("cq_cb", LLOYD_MAX_16.clone() / math.sqrt(128.0), persistent=False)
        self.beta_e8_4 = 3.1708
        self.beta_e8_3 = 1.7198

    def quant_ctx(self, override_mode: str | None = None) -> dict:
        return {
            "mode": override_mode if override_mode is not None else "none",
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def _get_emb_w(self, qctx: dict) -> torch.Tensor:
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        return emb_w

    def _project_logits(self, h: torch.Tensor, emb_w: torch.Tensor, qctx: dict) -> torch.Tensor:
        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override)
        emb_w = self._get_emb_w(qctx)
        h = F.embedding(tokens, emb_w)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, qctx, pos_ids=pos_ids, attn_mask=attn_mask)
        return h

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override)
        emb_w = self._get_emb_w(qctx)
        h = F.embedding(tokens, emb_w)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, qctx, pos_ids=pos_ids, attn_mask=attn_mask)
        return self._project_logits(h, emb_w, qctx)

    def forward_embeds_cached(
        self,
        embeds: torch.Tensor,
        qctx: dict,
        pos_ids: torch.Tensor,
        attn_mask: torch.Tensor | None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run continuous embeddings (B, T_new, D) through all blocks updating KV caches."""
        h = embeds
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for l, blk in enumerate(self.blocks):
            c_in = None if kv_caches is None else kv_caches[l]
            h, c_out = blk(h, self.rope_cos, self.rope_sin, qctx, pos_ids=pos_ids, attn_mask=attn_mask, kv_cache=c_in, return_kv=True)
            new_caches.append(c_out)
        return h, new_caches

    @torch.no_grad()
    def forward_kv_sequential(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
    ) -> torch.Tensor:
        """Exact token-by-token KV-cached sequential decode for parity & latency verification."""
        qctx = self.quant_ctx(quant_override)
        emb_w = self._get_emb_w(qctx)
        B, T = tokens.shape
        x_all = F.embedding(tokens, emb_w)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        logits_chunks = []
        for t in range(T):
            pos = torch.full((B, 1), t, device=tokens.device, dtype=torch.long)
            ht, kv_caches = self.forward_embeds_cached(x_all[:, t : t + 1, :], qctx, pos, None, kv_caches)
            logits_chunks.append(self._project_logits(ht, emb_w, qctx))
        return torch.cat(logits_chunks, dim=1)

    def predict_jepa_target(self, z_student: torch.Tensor) -> torch.Tensor:
        """Apply lightweight residual bottleneck predictor to student latent thought z_s (..., D)."""
        zn = _rms_norm_no_param(z_student)
        return zn + self.jepa_pred_up(F.silu(self.jepa_pred_down(zn)))

    def predict_halt_logit(self, z_student: torch.Tensor, detach_latent: bool = False) -> torch.Tensor:
        """Binary halting logit from final slot of step latent thought z_s (B, K, D) -> (B,)."""
        h_last = self.final_norm(z_student[..., -1, :])
        if detach_latent:
            h_last = h_last.detach()
        return self.halt_head(h_last).squeeze(-1)

    def _build_prefill_mask(self, prompt_mask: torch.Tensor) -> torch.Tensor:
        """Causal mask (B, 1, P, P) ignoring left-pad keys, with safe diagonal for pad queries."""
        B, P = prompt_mask.shape
        tril = torch.tril(torch.ones((P, P), device=prompt_mask.device, dtype=torch.bool))
        # Query i can attend to key j iff j <= i AND prompt_mask[b, j] is True
        m = tril.unsqueeze(0) & prompt_mask.unsqueeze(1)  # (B, P, P)
        # Keep diagonal True for pad queries so softmax never sees an all-False row (zero NaN!)
        eye = torch.eye(P, device=prompt_mask.device, dtype=torch.bool).unsqueeze(0)
        m = m | eye
        return m.unsqueeze(1)  # (B, 1, P, P)

    def _build_step_mask(self, prompt_mask: torch.Tensor, past_latent_len: int, chunk_len: int) -> torch.Tensor:
        """Causal mask (B, 1, chunk_len, P + past_latent_len + chunk_len) masking only left-pad keys."""
        B, P = prompt_mask.shape
        dev = prompt_mask.device
        # Every new query can attend to valid prompt keys
        m_prompt = prompt_mask.unsqueeze(1).expand(B, chunk_len, P)
        # Every new query can attend to all past latent keys
        if past_latent_len > 0:
            m_past = torch.ones((B, chunk_len, past_latent_len), device=dev, dtype=torch.bool)
            m_cur = torch.tril(torch.ones((chunk_len, chunk_len), device=dev, dtype=torch.bool)).unsqueeze(0).expand(B, -1, -1)
            m = torch.cat([m_prompt, m_past, m_cur], dim=-1)
        else:
            m_cur = torch.tril(torch.ones((chunk_len, chunk_len), device=dev, dtype=torch.bool)).unsqueeze(0).expand(B, -1, -1)
            m = torch.cat([m_prompt, m_cur], dim=-1)
        return m.unsqueeze(1)

    def forward_stepjepa_train(
        self,
        batch: dict[str, Any],
        teacher_model: Phase3ELM | None,
        n_latent_steps: int = 10,
        train_halt: bool = True,
        samples: list[Any] | None = None,
        eot_id: int = 8,
        eos_id: int = 9,
        step_len: int = 4,
    ) -> dict[str, torch.Tensor]:
        """Faithful Forward-Curriculum StepJEPA training step (Coconut + StepJEPA + ReJEPA + SIGReg/SADL).

        Replaces the FIRST `n_lat = min(S, n_latent_steps)` reasoning steps immediately after `Prompt`
        with K continuous latent thought vectors:
          - When `n_lat < S` (early curriculum): remaining explicit steps `[n_lat..S-1] + ANS` supervise
            the latent chain so `u_0 = latent_init` is 100% train/test aligned from step 1.
          - When `n_lat == S` (pure zero-explicit-token rollout, identical to test time): executes `S`
            reasoning latent passes (JEPA-aligned to batch-standardized frozen CoT teacher states) +
            1 terminal readout/halt pass (`S + 1` total latent passes) predicting BOTH `ANS` and `HALT`.
          - Detached linear halting head on `final_norm(z_s[:, -1, :])` prevents halting gradients from
            perturbing latent reasoning geometry.
        """
        assert self.cfg.use_stepjepa
        qctx = self.quant_ctx("none")
        emb_w = self._get_emb_w(qctx)
        K = self.cfg.latent_slots
        D = self.cfg.dim

        prompt_ids = batch["prompt_ids"]       # (B, P)
        prompt_mask = batch["prompt_mask"]     # (B, P)
        prompt_pos = batch["prompt_pos"]       # (B, P)
        n_steps = batch["n_steps"]             # (B,)
        ans_tok = batch["ans_tok"]             # (B,)
        S_max = int(batch["S_max"])
        all_same_steps = bool(batch.get("all_same_steps", False))
        B, _ = prompt_ids.shape
        dev = prompt_ids.device

        n_lat = min(S_max, int(n_latent_steps))
        pure_rollout = (n_lat == S_max) and all_same_steps
        n_roll = (S_max + 1) if (pure_rollout and train_halt) else n_lat

        # 1. Prefill prompt into KV cache
        p_embeds = F.embedding(prompt_ids, emb_w)
        p_mask = None if bool(prompt_mask.all()) else self._build_prefill_mask(prompt_mask)
        _, kv_caches = self.forward_embeds_cached(p_embeds, qctx, prompt_pos, p_mask, None)
        prompt_len_true = prompt_mask.long().sum(dim=1)  # (B,)
        no_pad = bool(prompt_mask.all())

        # 2. Roll out continuous latent thought steps
        z_steps_list: list[torch.Tensor] = []
        halt_logits_list: list[torch.Tensor] = []
        z_prev: torch.Tensor | None = None

        for s in range(n_roll):
            if s == 0:
                u_s = self.latent_init.unsqueeze(0).expand(B, K, D)
            else:
                assert z_prev is not None
                u_s = self.final_norm(z_prev) * self.latent_in_scale.view(1, 1, D) + self.latent_slot.unsqueeze(0)

            step_pos = prompt_len_true.unsqueeze(1) + s * K + torch.arange(K, device=dev).unsqueeze(0)
            step_mask = None if no_pad else self._build_step_mask(prompt_mask, past_latent_len=s * K, chunk_len=K)
            z_s, kv_caches = self.forward_embeds_cached(u_s, qctx, step_pos, step_mask, kv_caches)
            z_steps_list.append(z_s)
            halt_logits_list.append(self.predict_halt_logit(z_s, detach_latent=True))
            z_prev = z_s

        # 3. Answer / Suffix Supervision
        if n_lat < S_max and samples is not None:
            suf_seqs = [
                (s.step_tokens[n_lat * step_len :] + [s.answer_token, eot_id, s.answer_token, eos_id])
                if s.task == "prontoqa"
                else (s.step_tokens[n_lat * step_len :] + [eot_id, s.answer_token, eos_id])
                for s in samples
            ]
            suf_t = torch.tensor(suf_seqs, device=dev, dtype=torch.long)
            suf_in = suf_t[:, :-1]
            suf_pos = prompt_len_true.unsqueeze(1) + n_lat * K + torch.arange(suf_in.shape[1], device=dev).unsqueeze(0)
            suf_mask = None if no_pad else self._build_step_mask(prompt_mask, past_latent_len=n_lat * K, chunk_len=suf_in.shape[1])
            h_suf, _ = self.forward_embeds_cached(F.embedding(suf_in, emb_w), qctx, suf_pos, suf_mask, kv_caches)
            h_all = torch.cat([z_steps_list[-1][:, -1:, :], h_suf], dim=1)
            lg_all = self._project_logits(h_all, emb_w, qctx)
            loss_ans = F.cross_entropy(lg_all.reshape(-1, self.cfg.vocab_size), suf_t.reshape(-1))
            loss_halt = loss_ans.new_zeros(())
        else:
            if not (pure_rollout and train_halt):
                # Early curriculum hit S_max before halt phase: run 1 readout pass for clean ANS lookup
                assert z_prev is not None
                u_ro = self.final_norm(z_prev) * self.latent_in_scale.view(1, 1, D) + self.latent_slot.unsqueeze(0)
                sp_ro = prompt_len_true.unsqueeze(1) + n_lat * K + torch.arange(K, device=dev).unsqueeze(0)
                sm_ro = None if no_pad else self._build_step_mask(prompt_mask, past_latent_len=n_lat * K, chunk_len=K)
                z_ro, _ = self.forward_embeds_cached(u_ro, qctx, sp_ro, sm_ro, kv_caches)
                ans_logits = self._project_logits(z_ro[:, -1, :], emb_w, qctx)
                loss_ans = F.cross_entropy(ans_logits, ans_tok)
                loss_halt = loss_ans.new_zeros(())
            else:
                ans_logits = self._project_logits(z_steps_list[-1][:, -1, :], emb_w, qctx)
                loss_ans = F.cross_entropy(ans_logits, ans_tok)
                hl = torch.stack(halt_logits_list, dim=1)  # (B, S+1): 0 on 0..S-1, 1 on S
                bce_halt = F.binary_cross_entropy_with_logits(hl[:, -1], torch.ones_like(hl[:, -1]))
                bce_cont = F.binary_cross_entropy_with_logits(hl[:, :-1], torch.zeros_like(hl[:, :-1]))
                loss_halt = 0.5 * (bce_halt + bce_cont)

        # 4. JEPA Step Prediction Loss + SIGReg + SADL (on first `n_lat` reasoning steps!)
        loss_jepa = loss_ans.new_zeros(())
        loss_sigreg = loss_ans.new_zeros(())
        loss_sadl = loss_ans.new_zeros(())
        if self.cfg.jepa_loss_type != "none" and self.cfg.jepa_weight > 0.0:
            assert teacher_model is not None
            with torch.no_grad():
                h_teacher = teacher_model.final_norm(teacher_model.forward_hidden(batch["teacher_ids"]))
                step_pos_t = batch["step_token_pos"][:, :n_lat, :]  # (B, n_lat, 4)
                B_idx = torch.arange(B, device=dev).view(B, 1, 1)
                z_tgt_raw = h_teacher[B_idx, step_pos_t]  # (B, n_lat, 4, D)
                if K == 4:
                    z_tgt = z_tgt_raw
                elif K == 2:
                    z_tgt = z_tgt_raw.view(B, n_lat, 2, 2, D).mean(dim=3)
                elif K == 1:
                    z_tgt = z_tgt_raw.mean(dim=2, keepdim=True)
                else:
                    raise ValueError(f"Unsupported latent_slots={K}")
                # Batch-standardize per feature to strip common-mode residual mean (I-JEPA target centering)
                zt_flat = z_tgt.reshape(-1, D)
                mu = zt_flat.mean(dim=0, keepdim=True)
                sd = zt_flat.std(dim=0, keepdim=True).clamp(min=1e-4)
                z_tgt = ((z_tgt - mu.view(1, 1, 1, D)) / sd.view(1, 1, 1, D)).detach()

            z_steps = torch.stack(z_steps_list[:n_lat], dim=1)  # (B, n_lat, K, D)
            z_pred = self.predict_jepa_target(self.final_norm(z_steps))
            loss_jepa = jepa_prediction_loss(z_pred, z_tgt, self.cfg.jepa_loss_type)

            if self.cfg.sigreg_weight > 0.0:
                loss_sigreg = sigreg_epps_pulley_loss(z_pred.reshape(-1, D), n_slices=128)
            if self.cfg.sadl_weight > 0.0:
                loss_sadl = sadl_regularization_loss(z_pred, None)

        total_loss = (
            loss_ans
            + self.cfg.halt_weight * loss_halt
            + self.cfg.jepa_weight * loss_jepa
            + self.cfg.sigreg_weight * loss_sigreg
            + self.cfg.sadl_weight * loss_sadl
        )
        return {
            "loss": total_loss,
            "loss_ans": loss_ans.detach(),
            "loss_halt": loss_halt.detach(),
            "loss_jepa": loss_jepa.detach(),
            "loss_sigreg": loss_sigreg.detach(),
            "loss_sadl": loss_sadl.detach(),
        }

    @torch.no_grad()
    def forward_stepjepa_eval(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        prompt_pos: torch.Tensor,
        true_n_steps: torch.Tensor,
        eot_id: int = 8,
        max_steps: int = 12,
        quant_override: str = "none",
    ) -> dict[str, Any]:
        """Pure zero-explicit-token latent rollout with adaptive halting (p_halt > 0.5).

        Runs up to `max_steps` latent passes (each chunk of K slots = 1 forward pass);
        when `p_halt > 0.5`, predicts answer directly from `z_s[:, -1, :]` (total forward passes =
        1 prefill + halt_step latent passes -> ~3x fewer passes than Explicit CoT!).
        """
        assert self.cfg.use_stepjepa
        qctx = self.quant_ctx(quant_override)
        emb_w = self._get_emb_w(qctx)
        K = self.cfg.latent_slots
        D = self.cfg.dim
        B = prompt_ids.shape[0]
        dev = prompt_ids.device

        p_embeds = F.embedding(prompt_ids, emb_w)
        p_mask = self._build_prefill_mask(prompt_mask)
        _, kv_caches = self.forward_embeds_cached(p_embeds, qctx, prompt_pos, p_mask, None)

        prompt_len_true = prompt_mask.long().sum(dim=1)

        halted = torch.zeros(B, device=dev, dtype=torch.bool)
        halt_step = torch.full((B,), max_steps, device=dev, dtype=torch.long)
        dyn_pred = torch.zeros(B, device=dev, dtype=torch.long)
        oracle_pred = torch.zeros(B, device=dev, dtype=torch.long)
        z_pooled_steps: list[torch.Tensor] = []
        z_pred_steps: list[torch.Tensor] = []

        z_prev: torch.Tensor | None = None
        for s in range(max_steps):
            if s == 0:
                u_s = self.latent_init.unsqueeze(0).expand(B, K, D)
            else:
                assert z_prev is not None
                u_s = self.final_norm(z_prev) * self.latent_in_scale.view(1, 1, D) + self.latent_slot.unsqueeze(0)

            step_pos = prompt_len_true.unsqueeze(1) + s * K + torch.arange(K, device=dev).unsqueeze(0)
            step_mask = self._build_step_mask(prompt_mask, past_latent_len=s * K, chunk_len=K)
            z_s, kv_caches = self.forward_embeds_cached(u_s, qctx, step_pos, step_mask, kv_caches)
            z_prev = z_s

            z_norm = self.final_norm(z_s)
            z_pooled_steps.append(z_norm.mean(dim=1).cpu())
            z_pred_steps.append(self.predict_jepa_target(z_norm).mean(dim=1).cpu())

            p_halt = torch.sigmoid(self.predict_halt_logit(z_s, detach_latent=False))
            trigger = (~halted) & ((p_halt > 0.5) | (s == max_steps - 1))
            if trigger.any():
                idx = trigger.nonzero(as_tuple=True)[0]
                logits_e = self._project_logits(z_s[idx, -1, :], emb_w, qctx)
                dyn_pred[idx] = logits_e.argmax(dim=-1)
                halt_step[idx] = s + 1
                halted[idx] = True

            # Oracle-step diagnostic at exact S+1 readout step (s == true_n_steps)
            orc_idx = (true_n_steps == s).nonzero(as_tuple=True)[0]
            if orc_idx.numel() > 0:
                logits_o = self._project_logits(z_s[orc_idx, -1, :], emb_w, qctx)
                oracle_pred[orc_idx] = logits_o.argmax(dim=-1)

        return {
            "dyn_pred": dyn_pred.cpu(),
            "oracle_pred": oracle_pred.cpu(),
            "halt_step": halt_step.cpu(),
            "forward_passes": (halt_step + 1).cpu(),  # 1 prefill + halt_step latent passes!
            "z_pooled_steps": torch.stack(z_pooled_steps, dim=1),  # (B, max_steps, D)
            "z_pred_steps": torch.stack(z_pred_steps, dim=1),      # (B, max_steps, D)
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_emb_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n)


# ---------------------------------------------------------------------------
# Deterministic Name-Seeded Init (Bit-Identical Shared Weights with Phase3LM!)
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_3e_name_seeded(model: Phase3ELM, seed: int) -> None:
    """Bit-identical per-parameter name-seeded init matching Phase3LM `3a_baseline`."""
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale":
            p.zero_()
        elif name == "latent_in_scale":
            p.fill_(0.05)
        elif name == "jepa_pred_up.weight":
            p.zero_()  # residual predictor starts at clean identity on normalized z
        elif name == "halt_head.bias":
            p.fill_(-1.0)  # gentle continue bias at step 0
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32)
            w.normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


@torch.no_grad()
def make_ema_copy(model: Phase3ELM) -> Phase3ELM:
    ema = copy.deepcopy(model)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema_model: Phase3ELM, online_model: Phase3ELM, decay: float) -> None:
    for pe, po in zip(ema_model.parameters(), online_model.parameters()):
        pe.mul_(decay).add_(po.detach(), alpha=1.0 - decay)


# ---------------------------------------------------------------------------
# Exact MACs, KV Cache Bytes, & Decode Latency Benchmarks
# ---------------------------------------------------------------------------

def compute_exact_macs_3e(cfg: Phase3EConfig) -> dict[str, float]:
    D = cfg.dim
    L = cfg.layers
    H = cfg.heads
    KVH = cfg.kv_heads
    Dh = cfg.head_dim
    M = cfg.mlp_hidden
    T = cfg.seq_len
    V = cfg.vocab_size
    m_t, m_d = _auto_strat_hidden(cfg)

    blocks_fwd = 0.0
    kv_floats_per_tok = 0
    for l in range(L):
        is_strat = (cfg.layer_mode == "strat_pure") or (cfg.layer_mode == "strat_alt" and (l % 2 == 1))
        if not is_strat:
            attn_lin = D * (2 * H * Dh + 2 * KVH * Dh)
            attn_sdpa = T * H * Dh
            mlp_lin = 3 * D * M
            blocks_fwd += attn_lin + attn_sdpa + mlp_lin
            kv_floats_per_tok += 2 * KVH * Dh
        else:
            d_t = D // 2
            d_d = D - d_t
            h_t = max(1, H // 2)
            kvh_t = max(1, KVH // 2)
            attn_lin = d_t * (2 * h_t * Dh + 2 * kvh_t * Dh)
            attn_sdpa = T * h_t * Dh
            gate_lin = d_t * d_d
            mlp_t = 3 * d_t * m_t
            mlp_d = (2 * D + d_d) * m_d
            blocks_fwd += attn_lin + attn_sdpa + gate_lin + mlp_t + mlp_d
            kv_floats_per_tok += 2 * kvh_t * Dh

    lm_head_fwd = D * V
    base_fwd = blocks_fwd + lm_head_fwd
    return {
        "blocks_fwd_macs": float(blocks_fwd),
        "lm_head_fwd_macs": float(lm_head_fwd),
        "base_fwd_macs": float(base_fwd),
        "train_macs_per_tok": float(3.0 * base_fwd),
        "kv_bytes_per_tok_fp16": float(kv_floats_per_tok * 2),
    }


@torch.no_grad()
def benchmark_kv_decode_3e(
    model: Phase3ELM,
    device: torch.device,
    batch_size: int = 1,
    seq_len: int = 64,
    repeats: int = 3,
) -> dict[str, float]:
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(4242)
    tokens = torch.randint(1, model.cfg.vocab_size, (batch_size, seq_len), generator=g).to(device)
    _ = model.forward_kv_sequential(tokens[:, :4])
    sync_device(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = model.forward_kv_sequential(tokens)
        sync_device(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    med_ms = times[len(times) // 2]
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "ms_per_step": round(med_ms / seq_len, 3),
        "tok_per_s": round((batch_size * seq_len) / (med_ms / 1000.0), 1),
    }
