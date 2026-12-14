"""Modular Micro-LM Testbed (Revised after Independent Claude Peer Review!).

All peer-review bugs fixed:
1. MultiLaneMixer (A1 fix): Breaks lane symmetry by design using input-dependent
   dynamic pre/post gating (DeepSeek mHC style) + non-zero skew init (0.15*randn)
   + distinct initial lane projections. Also adds explicit `standard_half` (0.5x
   residual branch scale) and `standard_scaled` (1/sqrt(2L)) controls!
2. Quantization & DC-clipping probe (A2 fix): Explicitly supports:
   - `cq4` (plain Sylvester H_128)
   - `rs1_cq4` (SINGLE-STAGE Rudin-Shapiro D*H_128 — 1 WHT, 0 extra multiplies!)
   - `rand1_cq4` (SINGLE-STAGE random +-1 sign D_rand*H_128 control!)
   - `r2_cq4` (2-stage deterministic RHT D1*H*D2*H)
   - `e8_4bit` / `e8_3bit` (calibrated exact Suite 1 betas: 3.1708 and 1.7198!)
   - Per-tensor `quant_scope` ("all", "tok_emb_only", "attn_only") to isolate the
     exact DC-clipping contribution of tied embeddings vs attention!
3. nGPT (`hyperspherical`, A6 fix): Fixed 8x SDPA temperature cancellation bug
   (now passes `scale=math.sqrt(head_dim)` on cosines!), removed redundant RMSNorm,
   and added `renormalize_ngpt_weights_()` for per-step unit-sphere weight projection!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    LLOYD_MAX_16,
    double_rht_matrix,
    quantize_cq_scalar,
    quantize_spherical_lattice,
    random_sign_hadamard,
    single_rs_hadamard,
)


def _hadamard_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


@dataclass
class LMConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # standard | standard_half | standard_scaled | sinkhorn_mhc | cayley_mhc
    residual_mode: str = "standard"
    # swiglu | hadamard
    mlp_mode: str = "swiglu"
    # rmsnorm | qk_rmsnorm | hyperspherical
    norm_mode: str = "rmsnorm"
    engram: bool = False
    engram_slots: int = 8192
    # none | cq4 | rs1_cq4 | rand1_cq4 | r2_cq4 | e8_4bit | e8_3bit
    qat_mode: str = "none"
    lanes: int = 4


class QuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, tag: str = "attn"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tag = tag
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        w = self.weight
        if quant_ctx is not None and quant_ctx["mode"] != "none":
            scope = quant_ctx.get("scope", "all")
            if scope == "all" or (scope == "attn_only" and self.tag == "attn"):
                q = apply_weight_qat_ste(w, quant_ctx)
                return F.linear(x, q, self.bias)
        return F.linear(x, w, self.bias)


def apply_weight_qat_ste(w: torch.Tensor, quant_ctx: dict) -> torch.Tensor:
    mode = quant_ctx["mode"]
    if mode == "cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["H"])
    elif mode == "rs1_cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["R1"])
    elif mode == "rand1_cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["R_rand"])
    elif mode in ("r2_cq4", "ultraflat_cq4"):
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["R2"])
    elif mode in ("e8_4bit", "ultraflat_e8_4bit"):
        q, _ = quantize_spherical_lattice(w, quant_ctx["R1"], "E8", 4.0, quant_ctx["beta_e8_4"])
    elif mode in ("e8_3bit", "ultraflat_e8_3bit"):
        q, _ = quantize_spherical_lattice(w, quant_ctx["R1"], "E8", 3.0, quant_ctx["beta_e8_3"])
    elif mode == "r2_e8_4bit":
        q, _ = quantize_spherical_lattice(w, quant_ctx["R2"], "E8", 4.0, quant_ctx["beta_e8_4"])
    elif mode == "r2_e8_3bit":
        q, _ = quantize_spherical_lattice(w, quant_ctx["R2"], "E8", 3.0, quant_ctx["beta_e8_3"])
    else:
        return w
    return w + (q - w).detach()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((1.0 + self.scale.float()) * xf * rms).to(x.dtype)


def l2_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(dim=dim, keepdim=True) + eps)).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    half = x.shape[-1] // 2
    c = cos[:T][None, None, :, :]
    s = sin[:T][None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


# ---------------------------------------------------------------------------
# Symmetry-Broken 4-Lane Residual Manifold Mixers (Sinkhorn mHC vs Cayley SO(4))
# ---------------------------------------------------------------------------

def sinkhorn_4x4(logits: torch.Tensor, iters: int = 12) -> torch.Tensor:
    log_K = logits
    for _ in range(iters):
        log_K = log_K - torch.logsumexp(log_K, dim=-1, keepdim=True)
        log_K = log_K - torch.logsumexp(log_K, dim=-2, keepdim=True)
    return torch.exp(log_K)


class MultiLaneMixer(nn.Module):
    """Non-degenerate 4-Lane Residual Mixer (fixes A1 symmetry collapse!).

    Breaks lane symmetry cleanly by design:
    1. Distinct per-lane initial biases for `pre_b` and `post_b`
    2. Input-dependent dynamic gating `phi_pre(x_pool)` and `phi_post(x_pool)`
       (matching DeepSeek mHC dynamic H_pre / H_post!)
    3. Non-zero skew initialization (`0.15 * randn`) for Cayley SO(4) and
       asymmetric noise on Sinkhorn logits so lanes genuinely specialize & diverge!
    """

    def __init__(self, dim: int, lanes: int, mode: str, layer_idx: int = 0):
        super().__init__()
        self.lanes = lanes
        self.mode = mode
        # Dynamic input-dependent pre/post lane routers (compact: dim -> lanes)
        self.phi_pre = nn.Linear(dim, lanes, bias=False)
        self.phi_post = nn.Linear(dim, lanes, bias=False)
        nn.init.normal_(self.phi_pre.weight, std=0.02)
        nn.init.normal_(self.phi_post.weight, std=0.02)

        # Asymmetric initial lane biases so lane (layer_idx % lanes) starts dominant
        pre_init = torch.full((lanes,), -0.5)
        pre_init[layer_idx % lanes] = 1.0
        post_init = torch.full((lanes,), -0.5)
        post_init[(layer_idx + 1) % lanes] = 1.0
        self.pre_b = nn.Parameter(pre_init)
        self.post_b = nn.Parameter(post_init)

        if mode == "sinkhorn_mhc":
            init = torch.eye(lanes) * 2.5 + torch.randn(lanes, lanes) * 0.15
            self.res_logits = nn.Parameter(init)
        elif mode == "cayley_mhc":
            # Non-zero skew init breaks symmetry immediately!
            self.skew = nn.Parameter(torch.randn(lanes, lanes) * 0.15)
        else:
            raise ValueError(mode)

    def mix_matrix(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if self.mode == "sinkhorn_mhc":
            return sinkhorn_4x4(self.res_logits.float(), iters=12).to(dtype)
        A = self.skew.float()
        A = 0.5 * (A - A.T)
        I = torch.eye(self.lanes, device=device, dtype=torch.float32)
        return torch.linalg.solve(I + A, I - A).to(dtype)

    def read(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, L, D)
        h_mean = h.mean(dim=2)  # (B, T, D)
        w = F.softmax(self.phi_pre(h_mean) + self.pre_b, dim=-1)  # (B, T, L)
        return torch.einsum("btl,btld->btd", w, h)

    def write(self, h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        M = self.mix_matrix(h.dtype, h.device)
        mixed = torch.einsum("ij,btjd->btid", M, h)
        # Dynamic post-write weights summing to ~2.0 (matching Whistle/mHC scale)
        w_post = F.softmax(self.phi_post(delta) + self.post_b, dim=-1) * 2.0  # (B, T, L)
        return mixed + delta.unsqueeze(2) * w_post.unsqueeze(-1)


# ---------------------------------------------------------------------------
# MLP Variants
# ---------------------------------------------------------------------------

def kron_apply(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lead = z.shape[:-1]
    z = z.reshape(*lead, a.shape[0], b.shape[0])
    z = torch.einsum("...ij,ik,jl->...kl", z, a, b)
    return z.reshape(*lead, a.shape[0] * b.shape[0])


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, hyperspherical: bool = False):
        super().__init__()
        self.dim = dim
        self.hyperspherical = hyperspherical
        self.w_gate = QuantLinear(dim, hidden, tag="mlp")
        self.w_up = QuantLinear(dim, hidden, tag="mlp")
        self.w_down = QuantLinear(hidden, dim, tag="mlp")
        if hyperspherical:
            self.s_u = nn.Parameter(torch.ones(hidden))
            self.s_v = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        g = self.w_gate(x, quant_ctx)
        u = self.w_up(x, quant_ctx)
        if self.hyperspherical:
            scale = math.sqrt(self.dim)
            g = g * (self.s_v * scale)
            u = u * (self.s_u * scale)
        return self.w_down(F.silu(g) * u, quant_ctx)


class WhistleHadamardMLP(nn.Module):
    """Whistle-style 3-stage Kronecker HadamardMLP (for dim=384: 16x16 kron 24x24).
    Note: Small Kronecker factors (16x16, 24x24) & diagonal scales stay in FP (not
    CQ4-quantized, matching Cactus Whistle where only large kernels & embeddings are CQ4).
    """

    def __init__(self, dim: int, cond_rank: int = 8, seed: int = 0):
        super().__init__()
        m = 16
        n = dim // m
        assert m * n == dim
        self.m, self.n = m, n
        self.cond_v = nn.Parameter(torch.randn(dim, cond_rank) * 0.02)
        self.cond_u = nn.Parameter(torch.zeros(cond_rank, dim))
        for k in (1, 2, 3):
            setattr(self, f"w{k}a", nn.Parameter(torch.eye(m) + torch.randn(m, m) * 0.05))
            setattr(self, f"w{k}b", nn.Parameter(torch.eye(n) + torch.randn(n, n) * 0.05))
        for k in (1, 2, 3, 4):
            setattr(self, f"d{k}", nn.Parameter(torch.ones(dim)))
        self.b2 = nn.Parameter(torch.zeros(dim))
        rng = np.random.RandomState(seed + 1337)
        self.register_buffer("p1", torch.from_numpy(rng.permutation(dim).astype(np.int64)))
        self.register_buffer("p2", torch.from_numpy(rng.permutation(dim).astype(np.int64)))

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        cond = 1.0 + F.softmax(x @ self.cond_v, dim=-1) @ self.cond_u
        z = kron_apply(self.d1 * x, self.w1a, self.w1b)[..., self.p1]
        z = kron_apply(F.silu(self.d2 * cond * z + self.b2), self.w2a, self.w2b)[..., self.p2]
        z = kron_apply(self.d3 * z, self.w3a, self.w3b)
        return self.d4 * z


# ---------------------------------------------------------------------------
# Causal GQA Self-Attention (with Fixed nGPT Hyperspherical Scaling!)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.groups = cfg.heads // cfg.kv_heads
        self.use_qk_norm = cfg.norm_mode == "qk_rmsnorm"
        self.hyperspherical = cfg.norm_mode == "hyperspherical"

        self.q_proj = QuantLinear(cfg.dim, cfg.heads * cfg.head_dim, tag="attn")
        self.k_proj = QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.v_proj = QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.o_proj = QuantLinear(cfg.heads * cfg.head_dim, cfg.dim, tag="attn")

        if self.use_qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim)
            self.k_norm = RMSNorm(cfg.head_dim)
        if self.hyperspherical:
            # True nGPT (Loshchilov et al. 2024): cosine logits scaled by sqrt(head_dim)!
            self.s_qk = nn.Parameter(torch.ones(1, 1, 1, cfg.head_dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        if self.hyperspherical:
            # Fixed A6 bug: scale = sqrt(head_dim) directly on L2-normalized cosines (logits ~ 8 * cos)!
            q = l2_norm(q) * self.s_qk
            k = l2_norm(k) * self.s_qk
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=math.sqrt(self.head_dim))
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx)


# ---------------------------------------------------------------------------
# Transformer Block & Full Micro-LM
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, cfg: LMConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.hyperspherical = cfg.norm_mode == "hyperspherical"
        self.multi_lane = cfg.residual_mode in ("sinkhorn_mhc", "cayley_mhc")

        if cfg.residual_mode == "standard_half":
            self.branch_scale = 0.5
        elif cfg.residual_mode == "standard_scaled":
            self.branch_scale = 1.0 / math.sqrt(2.0 * cfg.layers)
        else:
            self.branch_scale = 1.0

        self.norm1 = RMSNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = (
            SwiGLUMLP(cfg.dim, cfg.mlp_hidden, hyperspherical=self.hyperspherical)
            if cfg.mlp_mode == "swiglu"
            else WhistleHadamardMLP(cfg.dim, seed=layer_idx)
        )

        if self.multi_lane:
            self.mhc_attn = MultiLaneMixer(cfg.dim, cfg.lanes, cfg.residual_mode, layer_idx=layer_idx)
            self.mhc_mlp = MultiLaneMixer(cfg.dim, cfg.lanes, cfg.residual_mode, layer_idx=layer_idx)

        if self.hyperspherical:
            self.alpha_a = nn.Parameter(torch.full((cfg.dim,), 0.15))
            self.alpha_m = nn.Parameter(torch.full((cfg.dim,), 0.15))

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        if self.multi_lane:
            x = self.mhc_attn.read(h)
            a_out = self.attn(self.norm1(x), cos, sin, quant_ctx)
            h = self.mhc_attn.write(h, a_out)
            x2 = self.mhc_mlp.read(h)
            m_out = self.mlp(self.norm2(x2), quant_ctx)
            h = self.mhc_mlp.write(h, m_out)
            return h

        if self.hyperspherical:
            a_out = l2_norm(self.attn(h, cos, sin, quant_ctx))
            h = l2_norm(h + self.alpha_a.abs() * (a_out - h))
            m_out = l2_norm(self.mlp(h, quant_ctx))
            h = l2_norm(h + self.alpha_m.abs() * (m_out - h))
            return h

        h = h + self.branch_scale * self.attn(self.norm1(h), cos, sin, quant_ctx)
        h = h + self.branch_scale * self.mlp(self.norm2(h), quant_ctx)
        return h


class MicroLM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Distinct per-lane input projection when using multi-lane mHC (breaks step-0 symmetry!)
        if cfg.residual_mode in ("sinkhorn_mhc", "cayley_mhc"):
            lane_init = torch.zeros(cfg.lanes, cfg.dim)
            lane_init[0] = 1.0
            for l in range(1, cfg.lanes):
                lane_init[l] = 0.25 * torch.randn(cfg.dim)
            self.lane_in_scale = nn.Parameter(lane_init)
        else:
            self.lane_in_scale = None

        self.blocks = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)
        if cfg.norm_mode == "hyperspherical":
            self.s_logit = nn.Parameter(torch.full((cfg.vocab_size,), 1.0))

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

        # Exact Suite 1 Gaussian-calibrated E8 betas (matches suite1_whistle_quant_fixedrate.json!)
        self.beta_e8_4 = 3.1708
        self.beta_e8_3 = 1.7198

        if cfg.norm_mode == "hyperspherical":
            self.renormalize_ngpt_weights_()

    @torch.no_grad()
    def renormalize_ngpt_weights_(self) -> None:
        """True nGPT per-step unit-sphere weight projection along the embedding dimension."""
        if self.cfg.norm_mode != "hyperspherical":
            return
        self.tok_emb.weight.copy_(l2_norm(self.tok_emb.weight, dim=-1))
        for name, m in self.named_modules():
            if isinstance(m, QuantLinear):
                # o_proj & w_down output into embedding dim (rows=dim -> dim=0); q/k/v/w_gate/w_up read from dim (dim=1)
                dim_to_norm = 0 if name.endswith(("o_proj", "w_down")) else 1
                m.weight.copy_(l2_norm(m.weight, dim=dim_to_norm))

    @torch.no_grad()
    def measure_lane_diagnostics(self, tokens: torch.Tensor) -> dict:
        """Verify non-degeneracy & orthogonality of multi-lane residual streams."""
        if self.lane_in_scale is None:
            return {}
        qctx = self.quant_ctx("none")
        x = F.embedding(tokens, self.tok_emb.weight)
        h = x.unsqueeze(2) * self.lane_in_scale[None, None, :, :]
        divs, orth_errs, skew_maxes = [], [], []
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, qctx)
            # Normalized pairwise lane divergence: std across lanes / rms
            rms = torch.sqrt((h * h).mean() + 1e-12)
            lane_std = h.std(dim=2).mean()
            divs.append(float((lane_std / rms).item()))
            for mixer in (blk.mhc_attn, blk.mhc_mlp):
                M = mixer.mix_matrix(torch.float32, h.device)
                if mixer.mode == "cayley_mhc":
                    I = torch.eye(M.shape[0], device=h.device)
                    orth_errs.append(float((M.T @ M - I).abs().max().item()))
                    A = 0.5 * (mixer.skew.float() - mixer.skew.float().T)
                    skew_maxes.append(float(A.abs().max().item()))
                else:
                    # Doubly-stochastic residual error
                    rs = (M.sum(dim=-1) - 1.0).abs().max().item()
                    cs = (M.sum(dim=-2) - 1.0).abs().max().item()
                    orth_errs.append(float(max(rs, cs)))
        return {
            "mean_lane_divergence": round(float(np.mean(divs)), 4),
            "final_lane_divergence": round(float(divs[-1]), 4),
            "max_manifold_err": float(f"{max(orth_errs):.2e}") if orth_errs else 0.0,
            "max_skew_abs": round(float(max(skew_maxes)), 4) if skew_maxes else None,
        }

    def quant_ctx(self, override_mode: str | None = None, scope: str = "all") -> dict:
        return {
            "mode": override_mode if override_mode is not None else self.cfg.qat_mode,
            "scope": scope,
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        quant_scope: str = "all",
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override, scope=quant_scope)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none" and quant_scope in ("all", "tok_emb_only"):
            emb_w = apply_weight_qat_ste(emb_w, qctx)
        x = F.embedding(tokens, emb_w)
        if self.cfg.norm_mode == "hyperspherical":
            x = l2_norm(x)

        if self.lane_in_scale is not None:
            # Distinct per-lane init (lane 0 = x, lanes 1..3 = learned scaled views of x)
            h = x.unsqueeze(2) * self.lane_in_scale[None, None, :, :]
        else:
            h = x

        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, qctx)

        x = h.mean(dim=2) if self.lane_in_scale is not None else h

        if self.cfg.norm_mode == "hyperspherical":
            x = l2_norm(x)
            w_out = l2_norm(emb_w)
            logits = F.linear(x, w_out) * (self.s_logit * math.sqrt(self.cfg.dim))
        else:
            x = self.final_norm(x)
            logits = F.linear(x, emb_w)
        return logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
