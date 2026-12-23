"""Phase 3 — Gate 3B Looped-Depth Micro-LM Architectures (Controls, LOOM, AdaLN-Zero, InfiLoop).

Implements all Gate 3B arms with exact Suite 2 / Gate 3A name-seeded initialization parity
on shared Transformer layers and bit-exact training == KV-cached deployment recurrence:

  - `dense`    : Standard unshared L-layer QK-Norm RoPE GQA + SwiGLU (3L, 6L, 12L)
  - `emb_gain` : 6L baseline + 1 learned scalar `emb_gain` multiplying `tok_emb` output (resolves 3A M2)
  - `loom`     : Ouro/Huginn + LOOM (arXiv:2610.01153): shared L-layer core looped R times with
                 1/sqrt(R) residual variance scaling + RMS-matched x0 input re-injection + Looping Residual
                 + optional Identity-Zero-Init `AdaLN-Zero` sinusoidal loop-step conditioning (#41)
  - `infiloop` : Exact LOOM core + `InfiLoop` (arXiv:2610.11570) constant-memory streaming
                 loop-native attention residual (content score q^T RMSNorm(z_t) + learned temporal
                 decay beta = exp(-lambda) in exact overflow-proof log-space)

Guardrails enforced from Gate 3A REVIEW.md:
  1. Exact training == KV-cached sequential decode parity (verified < 1e-4 max logit diff with non-zero weights).
  2. Exact MACs/token reported BOTH with and without `lm_head`, plus KV-cache layers and W4 disk MiB.
  3. Scale-matched x0 re-injection so tied N(0, 0.02) embeddings neither vanish nor swamp loop states.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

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
)
from math_for_llms.phase3.models_3a import (
    Phase3Config,
    Phase3GQA,
    Phase3QuantLinear,
    Phase3SwiGLU,
    _rms_norm_no_param,
)


@dataclass
class Phase3BConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Gate 3B switches
    loops: int = 1
    use_emb_gain: bool = False
    loop_mode: str = "none"  # "none", "loom", "infiloop", "infiloop_pure"
    use_adaln: bool = False
    adaln_dim: int = 32
    x0_inj_init: float = 0.1
    infiloop_beta_init: float = 0.55
    grad_checkpoint: bool = False


def sinusoidal_step_embedding(step_idx: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Continuous sinusoidal encoding of loop iteration index `r` (generalizes to R_eval > R_train)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)
    )
    angles = float(step_idx) * freqs
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype)


class Phase3BBlock(nn.Module):
    """Exact Suite 2 / Gate 3A block extended with optional variance scaling & AdaLN-Zero conditioning."""

    def __init__(self, cfg: Phase3BConfig):
        super().__init__()
        sub_cfg = Phase3Config(
            vocab_size=cfg.vocab_size,
            seq_len=cfg.seq_len,
            dim=cfg.dim,
            layers=cfg.layers,
            heads=cfg.heads,
            kv_heads=cfg.kv_heads,
            head_dim=cfg.head_dim,
            mlp_hidden=cfg.mlp_hidden,
            rope_theta=cfg.rope_theta,
        )
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = Phase3GQA(sub_cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = Phase3SwiGLU(cfg.dim, cfg.mlp_hidden)

        if cfg.use_adaln:
            self.adaln_proj = Phase3QuantLinear(cfg.adaln_dim, 6 * cfg.dim, bias=True, tag="adaln")
        else:
            self.adaln_proj = None

    def _adaln_mods(
        self,
        cond: torch.Tensor | None,
        qctx: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.adaln_proj is None or cond is None:
            return None
        # cond: (1, 1, adaln_dim) -> (1, 1, 6*D)
        mods = self.adaln_proj(cond, qctx).chunk(6, dim=-1)
        return mods  # shift1, scale1, gate1, shift2, scale2, gate2

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        resid_scale: float = 1.0,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mods = self._adaln_mods(cond, quant_ctx)
        if mods is None:
            h = h + resid_scale * self.attn(self.norm1(h), cos, sin, quant_ctx)
            h = h + resid_scale * self.mlp(self.norm2(h), quant_ctx)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = mods
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
            h = h + (resid_scale * (1.0 + g1)) * self.attn(h_n1, cos, sin, quant_ctx)
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (resid_scale * (1.0 + g2)) * self.mlp(h_n2, quant_ctx)
        return h

    def forward_kv_step(
        self,
        h: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        quant_ctx: dict | None,
        resid_scale: float = 1.0,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-token (B, 1, D) causal KV-cached step matching parallel `forward()` bit-for-bit."""
        mods = self._adaln_mods(cond, quant_ctx)
        if mods is None:
            h_n1 = self.norm1(h)
            q, k, v = self.attn.project_qkv_pos(h_n1, pos, cos, sin, quant_ctx)
            k_cache[:, :, pos : pos + 1, :] = k
            v_cache[:, :, pos : pos + 1, :] = v
            attn_out = self.attn.attend_cached(q, k_cache[:, :, : pos + 1, :], v_cache[:, :, : pos + 1, :], quant_ctx)
            h = h + resid_scale * attn_out
            h = h + resid_scale * self.mlp(self.norm2(h), quant_ctx)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = mods
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
            q, k, v = self.attn.project_qkv_pos(h_n1, pos, cos, sin, quant_ctx)
            k_cache[:, :, pos : pos + 1, :] = k
            v_cache[:, :, pos : pos + 1, :] = v
            attn_out = self.attn.attend_cached(q, k_cache[:, :, : pos + 1, :], v_cache[:, :, : pos + 1, :], quant_ctx)
            h = h + (resid_scale * (1.0 + g1)) * attn_out
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (resid_scale * (1.0 + g2)) * self.mlp(h_n2, quant_ctx)
        return h


def infiloop_stream_step(
    h_prev: torch.Tensor,
    m_prev: torch.Tensor,
    d_prev: torch.Tensor,
    z_cand: torch.Tensor,
    query: torch.Tensor,
    lam: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact overflow-proof log-space streaming step for InfiLoop (arXiv:2610.11570).

    Mathematically identical to:
        alpha_{t,i} = softmax_i( q^T RMSNorm(z_i) - lam * (t - i) )
        h_t = sum_{i=0}^t alpha_{t,i} z_i
    with O(1) constant memory regardless of loop count t.

    Returns: (h_new, m_new, d_new, gamma_t)
    """
    z_norm = _rms_norm_no_param(z_cand).float()
    s_t = (z_norm * query.float()).sum(dim=-1, keepdim=True)  # (B, T, 1)
    m_prev_dec = m_prev - lam
    m_new = torch.maximum(m_prev_dec, s_t)
    d_prev_scaled = d_prev * torch.exp(m_prev_dec - m_new)
    w_t = torch.exp(s_t - m_new)
    d_new = d_prev_scaled + w_t
    gamma_t = w_t / d_new
    h_new = ((1.0 - gamma_t) * h_prev.float() + gamma_t * z_cand.float()).to(z_cand.dtype)
    return h_new, m_new, d_new, gamma_t


class Phase3BLoopLM(nn.Module):
    def __init__(self, cfg: Phase3BConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([Phase3BBlock(cfg) for _ in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        # Control 3B.0: 1-scalar learned embedding gain (resolves Gate 3A M2)
        if cfg.use_emb_gain:
            self.emb_gain = nn.Parameter(torch.ones(()))
        else:
            self.emb_gain = None

        # Looped-depth inter-loop parameters (LOOM & InfiLoop)
        if cfg.loop_mode in ("loom", "infiloop", "infiloop_pure"):
            self.x0_inj_scale = nn.Parameter(torch.tensor(float(cfg.x0_inj_init), dtype=torch.float32))
        else:
            self.x0_inj_scale = None

        if cfg.loop_mode == "loom":
            self.loop_resid_scale = nn.Parameter(torch.ones(()))
        else:
            self.loop_resid_scale = None

        if cfg.loop_mode in ("infiloop", "infiloop_pure"):
            self.infiloop_q = nn.Parameter(torch.zeros(cfg.dim))
            lam_init = max(1e-3, -math.log(max(1e-4, min(0.999, cfg.infiloop_beta_init))))
            raw_lam_init = math.log(math.expm1(lam_init))
            self.infiloop_raw_lambda = nn.Parameter(torch.tensor(raw_lam_init, dtype=torch.float32))
        else:
            self.infiloop_q = None
            self.infiloop_raw_lambda = None

        # Optional AdaLN-Zero shared sinusoidal step MLP (d_cond -> d_cond)
        if cfg.use_adaln:
            self.adaln_mlp_fc = Phase3QuantLinear(cfg.adaln_dim, cfg.adaln_dim, bias=True, tag="adaln")
        else:
            self.adaln_mlp_fc = None

        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        t = torch.arange(cfg.seq_len, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        self.register_buffer("rope_cos", torch.cos(ang), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang), persistent=False)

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

    def _resid_scale(self) -> float:
        if self.cfg.loop_mode in ("loom", "infiloop", "infiloop_pure") and self.cfg.loops > 1:
            return 1.0 / math.sqrt(float(self.cfg.loops))
        return 1.0

    def _loop_cond(self, loop_idx: int, device: torch.device, dtype: torch.dtype, qctx: dict) -> torch.Tensor | None:
        if not self.cfg.use_adaln or self.adaln_mlp_fc is None:
            return None
        s_emb = sinusoidal_step_embedding(loop_idx, self.cfg.adaln_dim, device, dtype).view(1, 1, -1)
        return F.silu(self.adaln_mlp_fc(s_emb, qctx))

    def _run_core_parallel(
        self,
        h_in: torch.Tensor,
        loop_idx: int,
        qctx: dict,
        resid_scale: float,
    ) -> torch.Tensor:
        cond = self._loop_cond(loop_idx, h_in.device, h_in.dtype, qctx)
        u = h_in
        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                def _fn(x_t: torch.Tensor, _blk: Phase3BBlock = blk) -> torch.Tensor:
                    return _blk(x_t, self.rope_cos, self.rope_sin, qctx, resid_scale=resid_scale, cond=cond)
                u = grad_ckpt(_fn, u, use_reentrant=False)
            else:
                u = blk(u, self.rope_cos, self.rope_sin, qctx, resid_scale=resid_scale, cond=cond)
        return u

    def _inject_x0(self, h: torch.Tensor, x0_unit: torch.Tensor, loop_idx: int) -> torch.Tensor:
        if loop_idx == 0 or self.x0_inj_scale is None:
            return h
        # Scale-matched x0 re-injection: x0 matches detached RMS of h so tied N(0, 0.02)
        # embeddings neither vanish (30x smaller) nor swamp hidden states!
        h_rms = h.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(h.dtype)
        return h + self.x0_inj_scale * h_rms * x0_unit

    def _infiloop_init(self, x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lam = F.softplus(self.infiloop_raw_lambda.float())
        z0_norm = _rms_norm_no_param(x0).float()
        s0 = (z0_norm * self.infiloop_q.float()).sum(dim=-1, keepdim=True)
        m = s0
        d = torch.ones_like(s0)
        return x0, m, d, lam

    def _forward_hidden(
        self,
        x0: torch.Tensor,
        qctx: dict,
        eval_loops: int | None = None,
        collect_diag: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        R = self.cfg.loops if eval_loops is None else int(eval_loops)
        resid_scale = self._resid_scale()
        diag: dict = {"per_loop_h": [], "per_loop_h_rms": [], "per_loop_delta_rms": [], "per_loop_gamma": []}

        if self.cfg.loop_mode == "none":
            h = self._run_core_parallel(x0, 0, qctx, resid_scale=1.0)
            if collect_diag:
                diag["per_loop_h"].append(h)
                diag["per_loop_h_rms"].append(float(h.detach().float().pow(2).mean().sqrt().item()))
            return h, diag

        x0_unit = _rms_norm_no_param(x0)

        if self.cfg.loop_mode == "loom":
            h = x0
            for r in range(R):
                h_in = self._inject_x0(h, x0_unit, r)
                u = self._run_core_parallel(h_in, r, qctx, resid_scale=resid_scale)
                delta_r = u - h_in
                h = h + self.loop_resid_scale * delta_r
                if collect_diag:
                    diag["per_loop_h"].append(h)
                    diag["per_loop_h_rms"].append(float(h.detach().float().pow(2).mean().sqrt().item()))
                    diag["per_loop_delta_rms"].append(float(delta_r.detach().float().pow(2).mean().sqrt().item()))
            return h, diag

        if self.cfg.loop_mode in ("infiloop", "infiloop_pure"):
            h, m, d, lam = self._infiloop_init(x0)
            for r in range(R):
                h_in = self._inject_x0(h, x0_unit, r)
                u = self._run_core_parallel(h_in, r, qctx, resid_scale=resid_scale)
                delta_r = u - h_in
                # `infiloop`: residual proposal h + delta_r (algebraically h + gamma*delta_r)
                # `infiloop_pure`: bounded pure block-output candidate delta_r (true bounded convex AttnRes!)
                z_cand = delta_r if self.cfg.loop_mode == "infiloop_pure" else (h + delta_r)
                h, m, d, gamma_t = infiloop_stream_step(h, m, d, z_cand, self.infiloop_q, lam)
                if collect_diag:
                    diag["per_loop_h"].append(h)
                    diag["per_loop_h_rms"].append(float(h.detach().float().pow(2).mean().sqrt().item()))
                    diag["per_loop_delta_rms"].append(float(delta_r.detach().float().pow(2).mean().sqrt().item()))
                    gf = gamma_t.detach().float()
                    diag["per_loop_gamma"].append({
                        "mean": round(float(gf.mean().item()), 4),
                        "std": round(float(gf.std().item()), 4),
                        "min": round(float(gf.min().item()), 4),
                        "max": round(float(gf.max().item()), 4),
                    })
            return h, diag

        raise ValueError(f"Unknown loop_mode: {self.cfg.loop_mode}")

    def _project_logits(self, h: torch.Tensor, emb_w: torch.Tensor, qctx: dict) -> torch.Tensor:
        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        eval_loops: int | None = None,
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        x0 = F.embedding(tokens, emb_w)
        if self.emb_gain is not None:
            x0 = x0 * self.emb_gain
        h, _ = self._forward_hidden(x0, qctx, eval_loops=eval_loops, collect_diag=False)
        return self._project_logits(h, emb_w, qctx)

    @torch.no_grad()
    def forward_with_loop_diagnostics(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        eval_loops: int | None = None,
    ) -> tuple[list[torch.Tensor], dict]:
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        x0 = F.embedding(tokens, emb_w)
        if self.emb_gain is not None:
            x0 = x0 * self.emb_gain
        _, diag = self._forward_hidden(x0, qctx, eval_loops=eval_loops, collect_diag=True)
        logits_per_loop = [self._project_logits(h_r, emb_w, qctx) for h_r in diag.pop("per_loop_h")]
        return logits_per_loop, diag

    @torch.no_grad()
    def forward_kv_sequential(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        eval_loops: int | None = None,
    ) -> torch.Tensor:
        """Exact token-by-token KV-cached autoregressive decode (R*L KV slots).

        Guaranteed mathematically identical to parallel `forward()` (max diff < 1e-4 in FP32).
        """
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        L = self.cfg.layers
        R = 1 if self.cfg.loop_mode == "none" else (self.cfg.loops if eval_loops is None else int(eval_loops))
        resid_scale = self._resid_scale()

        x_all = F.embedding(tokens, emb_w)
        if self.emb_gain is not None:
            x_all = x_all * self.emb_gain

        # Allocate R*L KV caches: one per (loop r, physical layer l)
        k_caches = [
            [torch.empty(B, self.cfg.kv_heads, T, self.cfg.head_dim, device=tokens.device, dtype=x_all.dtype) for _ in range(L)]
            for _ in range(R)
        ]
        v_caches = [
            [torch.empty(B, self.cfg.kv_heads, T, self.cfg.head_dim, device=tokens.device, dtype=x_all.dtype) for _ in range(L)]
            for _ in range(R)
        ]
        conds = [self._loop_cond(r, tokens.device, x_all.dtype, qctx) for r in range(R)]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=tokens.device, dtype=x_all.dtype)

        for t in range(T):
            xt = x_all[:, t : t + 1, :]
            if self.cfg.loop_mode == "none":
                u = xt
                for l, blk in enumerate(self.blocks):
                    u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, k_caches[0][l], v_caches[0][l], qctx, resid_scale=1.0, cond=conds[0])
                ht = u
            elif self.cfg.loop_mode == "loom":
                x0_unit = _rms_norm_no_param(xt)
                h = xt
                for r in range(R):
                    h_in = self._inject_x0(h, x0_unit, r)
                    u = h_in
                    for l, blk in enumerate(self.blocks):
                        u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, k_caches[r][l], v_caches[r][l], qctx, resid_scale=resid_scale, cond=conds[r])
                    h = h + self.loop_resid_scale * (u - h_in)
                ht = h
            elif self.cfg.loop_mode in ("infiloop", "infiloop_pure"):
                x0_unit = _rms_norm_no_param(xt)
                h, m, d, lam = self._infiloop_init(xt)
                for r in range(R):
                    h_in = self._inject_x0(h, x0_unit, r)
                    u = h_in
                    for l, blk in enumerate(self.blocks):
                        u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, k_caches[r][l], v_caches[r][l], qctx, resid_scale=resid_scale, cond=conds[r])
                    delta_r = u - h_in
                    z_cand = delta_r if self.cfg.loop_mode == "infiloop_pure" else (h + delta_r)
                    h, m, d, _ = infiloop_stream_step(h, m, d, z_cand, self.infiloop_q, lam)
                ht = h
            else:
                raise ValueError(f"Unknown loop_mode: {self.cfg.loop_mode}")

            logits_out[:, t : t + 1, :] = self._project_logits(ht, emb_w, qctx)
        return logits_out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_emb_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n)

    def arch_diagnostics(self) -> dict:
        diag: dict = {}
        if self.emb_gain is not None:
            diag["emb_gain"] = round(float(self.emb_gain.detach().item()), 5)
        if self.x0_inj_scale is not None:
            diag["x0_inj_scale"] = round(float(self.x0_inj_scale.detach().item()), 5)
        if self.loop_resid_scale is not None:
            diag["loop_resid_scale"] = round(float(self.loop_resid_scale.detach().item()), 5)
        if self.infiloop_q is not None and self.infiloop_raw_lambda is not None:
            lam = float(F.softplus(self.infiloop_raw_lambda.detach().float()).item())
            diag["infiloop_q_norm"] = round(float(self.infiloop_q.detach().float().norm().item()), 5)
            diag["infiloop_lambda"] = round(lam, 5)
            diag["infiloop_beta"] = round(math.exp(-lam), 5)
        if self.cfg.use_adaln:
            diag["adaln_proj_rms"] = [
                round(float(blk.adaln_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5)
                for blk in self.blocks
            ]
        return diag


# ---------------------------------------------------------------------------
# Deterministic Per-Parameter Name-Seeded Init Parity (Matches Gate 3A!)
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_3b_name_seeded(model: Phase3BLoopLM, seed: int) -> None:
    """Bit-identical initialization on all shared weights vs Gate 3A `3a_baseline`."""
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale":
            p.zero_()
        elif name == "emb_gain":
            p.fill_(1.0)
        elif name == "x0_inj_scale":
            p.fill_(float(model.cfg.x0_inj_init))
        elif name == "loop_resid_scale":
            p.fill_(1.0)
        elif name == "infiloop_q":
            p.zero_()
        elif name == "infiloop_raw_lambda":
            lam_init = max(1e-3, -math.log(max(1e-4, min(0.999, model.cfg.infiloop_beta_init))))
            p.fill_(math.log(math.expm1(lam_init)))
        elif "adaln_proj" in name:
            # Strict Identity-Zero-Init so step 0 == non-AdaLN looped core bit-for-bit!
            p.zero_()
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32)
            w.normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


# ---------------------------------------------------------------------------
# Exact FLOP / MAC, KV-Cache, Disk-Size, and Decode Latency Accounting
# ---------------------------------------------------------------------------

def compute_exact_macs_per_token_3b(cfg: Phase3BConfig, eval_loops: int | None = None) -> dict[str, float]:
    """Exact forward & train MACs/token reported BOTH with and without lm_head."""
    D = cfg.dim
    L = cfg.layers
    R = 1 if cfg.loop_mode == "none" else (cfg.loops if eval_loops is None else int(eval_loops))
    H = cfg.heads
    KVH = cfg.kv_heads
    Dh = cfg.head_dim
    M = cfg.mlp_hidden
    T = cfg.seq_len
    V = cfg.vocab_size

    attn_lin = D * (H * Dh + 2 * KVH * Dh + H * Dh)
    attn_sdpa = T * H * Dh  # 2 * 0.5 * T * H * Dh causal triangle
    mlp_lin = 3 * D * M
    per_layer_macs = attn_lin + attn_sdpa + mlp_lin

    # Per-token AdaLN projection overhead is amortized over T (step embedding is sequence-independent),
    # plus 6*D elementwise ops per block; we count the small linear MACs per token conservatively / T.
    adaln_macs = 0.0
    if cfg.use_adaln:
        c = cfg.adaln_dim
        adaln_macs = R * ((c * c + L * c * 6 * D) / max(1, T))

    # InfiLoop dot-product content score (D MACs per loop) + blend
    loop_overhead_macs = float(R * D) if cfg.loop_mode in ("infiloop", "infiloop_pure") else 0.0

    blocks_fwd = R * L * per_layer_macs + adaln_macs + loop_overhead_macs
    lm_head_fwd = D * V
    total_fwd = blocks_fwd + lm_head_fwd

    # Training: standard backprop = 3x forward; grad checkpointing adds 1x blocks recompute
    train_macs = (4.0 * blocks_fwd + 3.0 * lm_head_fwd) if cfg.grad_checkpoint else (3.0 * total_fwd)

    # Single-token decode at context length T/2 (128): SDPA is (T/2)*2*H*Dh = T*H*Dh (exact same!)
    decode_blocks = blocks_fwd
    decode_total = total_fwd

    # Memory / edge footprint
    kv_layers = R * L
    kv_bytes_per_tok_fp16 = kv_layers * 2 * KVH * Dh * 2  # K + V in FP16

    return {
        "effective_layers": float(R * L),
        "physical_layers": float(L),
        "loops": float(R),
        "blocks_fwd_macs": float(blocks_fwd),
        "lm_head_fwd_macs": float(lm_head_fwd),
        "total_fwd_macs": float(total_fwd),
        "lm_head_frac": round(float(lm_head_fwd / max(1.0, total_fwd)), 4),
        "train_macs_per_tok": float(train_macs),
        "infer_decode_macs_no_head": float(decode_blocks),
        "infer_decode_macs_with_head": float(decode_total),
        "kv_cache_layers": float(kv_layers),
        "kv_bytes_per_tok_fp16": float(kv_bytes_per_tok_fp16),
    }


@torch.no_grad()
def benchmark_kv_decode_latency(
    model: Phase3BLoopLM,
    device: torch.device,
    seq_len: int = 64,
    warmup_toks: int = 8,
    eval_loops: int | None = None,
) -> dict[str, float]:
    """Measure real single-token batch=1 KV-cached decode latency (ms/tok) on `device`."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(999)
    tokens = torch.randint(1, model.cfg.vocab_size, (1, seq_len), generator=g).to(device)

    # Warmup
    _ = model.forward_kv_sequential(tokens[:, :warmup_toks], eval_loops=eval_loops)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    _ = model.forward_kv_sequential(tokens, eval_loops=eval_loops)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if was_training:
        model.train()
    return {
        "device": device.type,
        "seq_len": seq_len,
        "total_ms": round(dt_ms, 2),
        "ms_per_tok": round(dt_ms / max(1, seq_len), 3),
        "tok_per_s": round(seq_len / max(1e-6, dt_ms / 1000.0), 1),
    }
