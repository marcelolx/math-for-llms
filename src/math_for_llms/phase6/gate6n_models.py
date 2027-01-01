"""Phase 6 — Gate 6N Unified Models:
  1. `6n_core_v3`: Grand Composition of all 4 Gate 6M winners (`SVFormer-KV` + `Canon-ABCD`
     + `Soft-MTP` + `Polar Express + NorMuon`) on `28.65M` `champ_g6`.
  2. `6n_gdn2_hybrid`: Clean-room `Gated DeltaNet-2` (`arXiv:2605.22791`) replacing the 5
     Local-SWA64 layers (`L={0,1,3,4,6}`) with decoupled key-channel decay `alpha_t in (0,1)`,
     separate erase gate `beta_t in (0,2)`, separate write gate `w_t > 0`, L2-normalized Q/K,
     short causal `Conv1d(k=4)` on Q/K/V, exact delta-rule state update
     `S_t = S_{t-1} diag(alpha_t) (I - beta_t k_t k_t^T) + w_t v_t k_t^T`,
     exact chunkwise parallel WY transform (`C=16`, exact O(log C) block-doubling inverse)
     AND exact O(1) recurrent `B=1` streaming verified to `< 1e-4` parity; keeping the 3
     Global-NoPE layers (`L={2,5,7}`) with `SVFormer-KV` + `g6` + `direct_ag` + `Polar+NorMuon`.
  3. Clean-room Meta `ParetoQ` (`NeurIPS 2025`) 2-bit (`{-1.5,-0.5,+0.5,+1.5}`) & 1.58-bit
     ternary (`{-1, 0, +1}`) STE QAT with learned per-group `g=64` positive scales + smooth
     100-step cosine FP->QAT transition, plus fair `W4-all` QAT control.
"""

from __future__ import annotations

import hashlib
import math
import statistics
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
from math_for_llms.models import RMSNorm, _hadamard_matrix, apply_rope
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
    quantize_w4_sym_block,
)
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FConfig,
    _layer_attn_spec,
)
from math_for_llms.phase6.gate6m_models import CausalCanonConv1d


@dataclass
class Gate6NConfig:
    base: Phase3FConfig
    optimizer_mode: str = "polar_normuon"
    # Core v3 features
    use_canon_abcd: bool = False
    canon_kernel: int = 4
    use_svformer_kv: bool = False
    use_soft_mtp: bool = False
    mtp_hidden: int = 1024
    mtp_lambda: float = 0.25
    # Track 6N.1 Arm 2: Gated DeltaNet-2 on Local layers
    use_gdn2_local: bool = False
    gdn2_heads: int = 6
    gdn2_head_dim: int = 64
    gdn2_decay_rank: int = 32
    gdn2_chunk_size: int = 16
    gdn2_conv_kernel: int = 4
    # Track 6N.2a: ParetoQ / W4 QAT mode
    # "none" | "w4_qat" | "paretoq_2bit" | "paretoq_158bit"
    paretoq_mode: str = "none"
    paretoq_group_size: int = 64


# ---------------------------------------------------------------------------
# 1. Quantization Primitives: A4, INT8 Emb, ParetoQ 2-Bit & 1.58-Bit STE
# ---------------------------------------------------------------------------

def quantize_a4_per_token(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token symmetric signed INT4 (`[-7, 7]`) activation quantization with STE."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0) * scale
    out = q.to(x.dtype)
    return x + (out - x).detach()


def quantize_a8_per_token_ste(x: torch.Tensor) -> torch.Tensor:
    q = quantize_a8_per_token(x)
    return x + (q - x).detach()


def quantize_w8_per_row(w: torch.Tensor) -> torch.Tensor:
    """Per-row symmetric INT8 (`[-127, 127]`) with FP16 scales (for INT8 embedding eval)."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax))
    scale = scale.to(torch.float16).to(torch.float32).clamp(min=1e-7)
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0) * scale
    deq = q.to(w.dtype)
    return w + (deq - w).detach()


def paretoq_2bit_ste(
    w: torch.Tensor,
    scale: torch.Tensor,
    group_size: int = 64,
    eval_fp16_scale: bool = False,
) -> torch.Tensor:
    """Clean-room Meta ParetoQ 2-bit symmetric 4-level grid `{-1.5, -0.5, +0.5, +1.5}`
    with learned per-group `g=64` scale `s > 0` and LSQ/STE gradients.
    """
    N, K = w.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    g = w.float().reshape(N, K // group_size, group_size)
    s = scale.float().abs().clamp(min=1e-5)
    if eval_fp16_scale:
        s = s.to(torch.float16).to(torch.float32).clamp(min=1e-5)
    u = g / s
    # Exact nearest-level projection onto {-1.5, -0.5, +0.5, +1.5}
    q_lvl = torch.clamp(torch.floor(u) + 0.5, -1.5, 1.5)
    u_clip = torch.clamp(u, -2.0, 2.0)
    q_ste = q_lvl.detach() + (u_clip - u_clip.detach())
    w_q = (s * q_ste).reshape(N, K).to(w.dtype)
    return w_q


def paretoq_158bit_ste(
    w: torch.Tensor,
    scale: torch.Tensor,
    group_size: int = 64,
    eval_fp16_scale: bool = False,
) -> torch.Tensor:
    """Clean-room Meta ParetoQ 1.58-bit ternary grid `{-1.0, 0.0, +1.0}`
    with learned per-group `g=64` scale `s > 0` and LSQ/STE gradients.
    """
    N, K = w.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    g = w.float().reshape(N, K // group_size, group_size)
    s = scale.float().abs().clamp(min=1e-5)
    if eval_fp16_scale:
        s = s.to(torch.float16).to(torch.float32).clamp(min=1e-5)
    u = g / s
    q_lvl = torch.clamp(torch.round(u), -1.0, 1.0)
    u_clip = torch.clamp(u, -1.5, 1.5)
    q_ste = q_lvl.detach() + (u_clip - u_clip.detach())
    w_q = (s * q_ste).reshape(N, K).to(w.dtype)
    return w_q


class Gate6NQuantLinear(nn.Module):
    """Unified Linear layer supporting:
      - Standard FP32
      - PTQ modes (`w4a8`, `w4_only`, `w4a4`, `rs1_cq4`, `e8_4bit`)
      - Optional orthogonal SpinQuant/RS1 input-space rotation `R` (`x' = x R`, `W' = W R`)
      - Clean-room ParetoQ 2-bit / 1.58-bit QAT with learned per-group `g=64` scale `pq_scale`
      - Clean-room W4 QAT (`group_size=128`) with smooth cosine warmup alpha
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        tag: str = "attn",
        paretoq_mode: str = "none",
        paretoq_group_size: int = 64,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.tag = tag
        self.paretoq_mode = paretoq_mode
        self.paretoq_group_size = int(paretoq_group_size)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if paretoq_mode in ("paretoq_2bit", "paretoq_158bit"):
            assert in_features % paretoq_group_size == 0, (
                f"in_features={in_features} must be divisible by group_size={paretoq_group_size} (tag={tag})"
            )
            self.pq_scale: nn.Parameter | None = nn.Parameter(
                torch.ones(out_features, in_features // paretoq_group_size, 1) * 0.02
            )
        else:
            self.pq_scale = None

    @torch.no_grad()
    def init_paretoq_scale(self) -> None:
        if self.pq_scale is None:
            return
        g = self.weight.float().reshape(self.out_features, -1, self.paretoq_group_size)
        mult = 1.25 if self.paretoq_mode == "paretoq_2bit" else 1.50
        s0 = (g.abs().mean(dim=-1, keepdim=True) * mult).clamp(min=1e-4)
        self.pq_scale.copy_(s0.to(self.pq_scale.dtype))

    def _apply_quant_weight(self, w: torch.Tensor, quant_ctx: dict[str, Any] | None) -> torch.Tensor:
        mode = quant_ctx.get("mode", "none") if quant_ctx is not None else "none"
        if mode == "none":
            return w
        if mode in ("w4_only", "w4a8", "w4a4"):
            q = quantize_w4_sym_block(w, group_size=128)
            return w + (q - w).detach()
        return apply_phase3_weight_quant(w, quant_ctx)

    def _apply_quant_act(self, x: torch.Tensor, quant_ctx: dict[str, Any] | None) -> torch.Tensor:
        mode = quant_ctx.get("mode", "none") if quant_ctx is not None else "none"
        if mode == "w4a8":
            return quantize_a8_per_token_ste(x)
        if mode == "w4a4":
            return quantize_a4_per_token(x)
        return x

    def forward(
        self,
        x: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
        rot_in: torch.Tensor | None = None,
        rot_in_blocks: int = 1,
    ) -> torch.Tensor:
        """Forward pass.

        When `rot_in` is provided (orthogonal `(K_b, K_b)` matrix with `rot_in_blocks` identical
        or per-head blocks covering `in_features`), applies exact equivalence transform
        `(x @ R) @ (W @ R)^T` BEFORE weight/activation quantization.
        """
        w = self.weight
        xin = x

        # 1. Optional ParetoQ / W4 QAT path (controlled by `quant_ctx["qat_alpha"]` or default 1.0 when mode active)
        pq_eval = bool(quant_ctx.get("paretoq_eval", False)) if quant_ctx is not None else False
        qat_alpha = float(quant_ctx.get("qat_alpha", 1.0)) if quant_ctx is not None else 1.0
        mode = quant_ctx.get("mode", "none") if quant_ctx is not None else "none"

        if self.paretoq_mode in ("paretoq_2bit", "paretoq_158bit") and (pq_eval or mode == "paretoq_qat"):
            assert self.pq_scale is not None
            if self.paretoq_mode == "paretoq_2bit":
                w_q = paretoq_2bit_ste(w, self.pq_scale, self.paretoq_group_size, eval_fp16_scale=pq_eval)
            else:
                w_q = paretoq_158bit_ste(w, self.pq_scale, self.paretoq_group_size, eval_fp16_scale=pq_eval)
            if qat_alpha < 1.0 and not pq_eval:
                w = (1.0 - qat_alpha) * w + qat_alpha * w_q
            else:
                w = w_q
            return F.linear(xin, w, self.bias)

        if self.paretoq_mode == "w4_qat" and mode == "w4_qat_train":
            w_q = w + (quantize_w4_sym_block(w, group_size=128) - w).detach()
            x_q = quantize_a8_per_token_ste(xin)
            if qat_alpha < 1.0:
                w = (1.0 - qat_alpha) * w + qat_alpha * w_q
                xin = (1.0 - qat_alpha) * xin + qat_alpha * x_q
            else:
                w = w_q
                xin = x_q
            return F.linear(xin, w, self.bias)

        # 2. Optional SpinQuant / RS1 orthogonal rotation on input dimension
        if rot_in is not None:
            R = rot_in.to(dtype=w.dtype)
            if rot_in_blocks == 1:
                w = w @ R
                xin = xin @ R
            else:
                # Per-head block-diagonal rotation R of shape (H, Dh, Dh) or shared (Dh, Dh)
                Dh = self.in_features // rot_in_blocks
                if R.ndim == 2:
                    w = (w.view(self.out_features, rot_in_blocks, Dh) @ R).reshape(self.out_features, self.in_features)
                    xin = (xin.view(*xin.shape[:-1], rot_in_blocks, Dh) @ R).reshape_as(xin)
                else:
                    # R: (rot_in_blocks, Dh, Dh)
                    w = torch.einsum("ohd,hde->ohe", w.view(self.out_features, rot_in_blocks, Dh), R).reshape(
                        self.out_features, self.in_features
                    )
                    xin = torch.einsum("...hd,hde->...he", xin.view(*xin.shape[:-1], rot_in_blocks, Dh), R).reshape_as(xin)

        # 3. Standard PTQ weight & activation quantization
        if quant_ctx is not None and mode != "none":
            w = self._apply_quant_weight(w, quant_ctx)
            xin = self._apply_quant_act(xin, quant_ctx)

        return F.linear(xin, w, self.bias)


# ---------------------------------------------------------------------------
# 2. Clean-Room Gated DeltaNet-2 (arXiv:2605.22791) — Chunkwise WY + Exact O(1) Step
# ---------------------------------------------------------------------------

def _invert_unit_lower_tri_block_doubling(L: torch.Tensor) -> torch.Tensor:
    """Exact O(log C) block-doubling inverse of unit lower-triangular `L = I + A` of shape `(..., C, C)`
    where `C` is a power of 2 (e.g. `C=16`). Pure batched matmuls — 100% MPS-native & differentiable!
    """
    C = L.shape[-1]
    assert (C & (C - 1)) == 0 and C >= 2, f"C must be power of 2, got {C}"
    prefix = L.shape[:-2]
    # Start from m=1 blocks (1x1 identity -> trivial)
    inv_blocks = torch.ones((*prefix, C, 1, 1), device=L.device, dtype=L.dtype)
    m = 1
    while m < C:
        n_pairs = C // (2 * m)
        L1_inv = inv_blocks[..., 0::2, :, :]  # (..., n_pairs, m, m)
        L2_inv = inv_blocks[..., 1::2, :, :]  # (..., n_pairs, m, m)

        # Extract the n_pairs off-diagonal lower-left m x m blocks of L cleanly via view + diagonal gather
        L_blk = L.reshape(*prefix, n_pairs, 2 * m, n_pairs, 2 * m)
        # Take pair-diagonal blocks: (..., n_pairs, 2m, 2m)
        pair_diag = torch.diagonal(L_blk, dim1=-4, dim2=-2)  # (..., 2m, 2m, n_pairs)
        pair_diag = pair_diag.movedim(-1, -3)  # (..., n_pairs, 2m, 2m)
        B_blk = pair_diag[..., m:, :m]  # (..., n_pairs, m, m)

        C_blk = -(L2_inv @ (B_blk @ L1_inv))
        zeros = torch.zeros_like(L1_inv)
        top = torch.cat([L1_inv, zeros], dim=-1)    # (..., n_pairs, m, 2m)
        bot = torch.cat([C_blk, L2_inv], dim=-1)    # (..., n_pairs, m, 2m)
        inv_blocks = torch.cat([top, bot], dim=-2)  # (..., n_pairs, 2m, 2m)
        m *= 2
    return inv_blocks.squeeze(-3)


class CausalShortConvSiLU(nn.Module):
    """Short causal depthwise `Conv1d(k=4)` + `SiLU` for Gated DeltaNet-2 Q/K/V branches."""

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.weight = nn.Parameter(torch.zeros(self.channels, 1, self.kernel_size))
        # Initialize identity tap at t=0 (last kernel index) so init passes signal cleanly!
        with torch.no_grad():
            self.weight[:, 0, -1] = 1.0

    def _eff_w(self, dtype: torch.dtype, quant_ctx: dict[str, Any] | None) -> torch.Tensor:
        if quant_ctx is not None and quant_ctx.get("mode", "none") != "none":
            return self.weight.to(torch.float16).to(dtype)
        return self.weight.to(dtype)

    def forward(self, x: torch.Tensor, quant_ctx: dict[str, Any] | None = None) -> torch.Tensor:
        w = self._eff_w(x.dtype, quant_ctx)
        xt = x.transpose(1, 2)
        xt_pad = F.pad(xt, (self.kernel_size - 1, 0))
        y = F.conv1d(xt_pad, w, bias=None, padding=0, groups=self.channels).transpose(1, 2)
        return F.silu(y)

    def init_buf(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(B, self.channels, self.kernel_size - 1, device=device, dtype=dtype)

    def forward_step(
        self,
        x_step: torch.Tensor,
        buf: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self._eff_w(x_step.dtype, quant_ctx).squeeze(1).unsqueeze(0)
        xt = x_step.transpose(1, 2)
        full = torch.cat([buf, xt], dim=2)
        conv_out = (full * w).sum(dim=-1, keepdim=True).transpose(1, 2)
        return F.silu(conv_out), full[:, :, 1:]


class GatedDeltaNet2Layer(nn.Module):
    """Clean-Room Gated DeltaNet-2 (`arXiv:2605.22791`):
      - Decoupled key-channel-wise decay `alpha_t = exp(g_t) in (0.223, 1.0)^{H x d_k}`
        (low-rank `D -> r -> H*d_k`, `g_t = -1.5 * sigmoid(-(a + 2.0))`, smooth & overflow-free!)
      - Separate erase gate `beta_t = 2 * sigmoid(beta_proj(x)) in (0, 2)^H`
      - Separate write gate `w_t = softplus(w_proj(x)) > 0` (`R^H`)
      - Short causal `Conv1d(k=4) + SiLU` on Q, K, V + L2-normalized Q & K
      - Exact delta-rule state update:
          `S_t = S_{t-1} diag(alpha_t) (I - beta_t k_t k_t^T) + w_t v_t k_t^T`, `o_t = S_t q_t`
      - Exact chunkwise parallel WY transform (`C=16`) + exact O(1) recurrent `B=1` streaming!
    """

    def __init__(self, cfg: Gate6NConfig, layer_idx: int, use_attn_gate: bool = True):
        super().__init__()
        bcfg = cfg.base
        self.layer_idx = layer_idx
        self.dim = int(bcfg.dim)
        self.heads = int(cfg.gdn2_heads)
        self.head_dim = int(cfg.gdn2_head_dim)
        self.d_inner = self.heads * self.head_dim
        self.chunk_size = int(cfg.gdn2_chunk_size)
        self.conv_kernel = int(cfg.gdn2_conv_kernel)
        self.use_attn_gate = use_attn_gate
        self.window_size = 0
        self.share_v_from_first_global = False

        self.q_proj = Gate6NQuantLinear(self.dim, self.d_inner, tag="gdn2", paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)
        self.k_proj = Gate6NQuantLinear(self.dim, self.d_inner, tag="gdn2", paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)
        self.v_proj = Gate6NQuantLinear(self.dim, self.d_inner, tag="gdn2", paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)
        self.o_proj = Gate6NQuantLinear(self.d_inner, self.dim, tag="gdn2", paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)

        self.q_conv = CausalShortConvSiLU(self.d_inner, self.conv_kernel)
        self.k_conv = CausalShortConvSiLU(self.d_inner, self.conv_kernel)
        self.v_conv = CausalShortConvSiLU(self.d_inner, self.conv_kernel)

        # Low-rank decoupled key-channel decay alpha_t in (0, 1)^{H x d_k}
        rank = int(cfg.gdn2_decay_rank)
        self.a_down = Gate6NQuantLinear(self.dim, rank, tag="gdn2_gate")
        self.a_up = Gate6NQuantLinear(rank, self.d_inner, bias=True, tag="gdn2_gate")
        # Separate erase gate beta_t in (0, 2)^H and write gate w_t > 0
        self.beta_proj = Gate6NQuantLinear(self.dim, self.heads, bias=True, tag="gdn2_gate")
        self.w_proj = Gate6NQuantLinear(self.dim, self.heads, bias=True, tag="gdn2_gate")
        self.g_proj: Gate6NQuantLinear | None = (
            Gate6NQuantLinear(self.dim, self.heads, bias=True, tag="attn_gate") if use_attn_gate else None
        )
        self.o_norm = RMSNorm(self.head_dim)

    def _compute_gates(
        self, x: torch.Tensor, quant_ctx: dict[str, Any] | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        # g_t = log(alpha_t) in (-1.5, 0) -> alpha_t in (0.2231, 1.0) strictly!
        a_raw = self.a_up(self.a_down(x, quant_ctx), quant_ctx)  # (B, T, H*Dh)
        g_log = -1.5 * torch.sigmoid(-(a_raw.float() + 2.0))
        g_log = g_log.view(B, T, self.heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)

        beta = 2.0 * torch.sigmoid(self.beta_proj(x, quant_ctx).float()).transpose(1, 2)  # (B, H, T)
        w_gate = F.softplus(self.w_proj(x, quant_ctx).float()).transpose(1, 2)            # (B, H, T)
        return g_log, beta, w_gate

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict[str, Any] | None,
        v_ref: torch.Tensor | None = None,
        rot_r1: torch.Tensor | None = None,
        rot_r2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, _ = x.shape
        C = self.chunk_size

        q = self.q_conv(self.q_proj(x, quant_ctx), quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2).float()
        k = self.k_conv(self.k_proj(x, quant_ctx), quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2).float()
        v = self.v_conv(self.v_proj(x, quant_ctx), quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2).float()

        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        g_log, beta, w_gate = self._compute_gates(x, quant_ctx)

        # Pad T to a multiple of chunk_size C cleanly
        pad_t = (-T) % C
        if pad_t > 0:
            q = F.pad(q, (0, 0, 0, pad_t))
            k = F.pad(k, (0, 0, 0, pad_t))
            v = F.pad(v, (0, 0, 0, pad_t))
            g_log = F.pad(g_log, (0, 0, 0, pad_t))
            beta = F.pad(beta, (0, pad_t))
            w_gate = F.pad(w_gate, (0, pad_t))

        T_pad = q.shape[2]
        N = T_pad // C
        H, Dh = self.heads, self.head_dim

        q_c = q.view(B, H, N, C, Dh)
        k_c = k.view(B, H, N, C, Dh)
        v_c = v.view(B, H, N, C, Dh)
        g_c = g_log.view(B, H, N, C, Dh)
        b_c = beta.view(B, H, N, C)
        w_c = w_gate.view(B, H, N, C)

        # Cumulative log-decay inside each chunk: G[t] = sum_{r=0..t} g[r] <= 0
        G = torch.cumsum(g_c, dim=-2)  # (B, H, N, C, Dh)
        G_mid = G[..., C // 2 : C // 2 + 1, :]  # (B, H, N, 1, Dh) -> max |G - G_mid| <= 8*1.5 = 12 -> exp(12) ~ 1.6e5 (safe FP32!)

        exp_G = torch.exp(G)
        exp_G_pos = torch.exp(G - G_mid)
        exp_G_neg = torch.exp(G_mid - G)

        # Strictly lower-triangular WY matrix A[t, i] = beta[t] * <exp(G[t]-G[i]) * k[i], k[t]>
        K_pos = k_c * exp_G_pos
        K_neg = k_c * exp_G_neg
        Q_pos = q_c * exp_G_pos

        strict_lower = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.float32), diagonal=-1)
        causal_mask = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.float32), diagonal=0)

        KK_dec = torch.matmul(K_pos, K_neg.transpose(-1, -2)) * strict_lower  # (B, H, N, C, C)
        A = b_c.unsqueeze(-1) * KK_dec
        I_C = torch.eye(C, device=x.device, dtype=torch.float32)
        T_mat = _invert_unit_lower_tri_block_doubling(I_C + A)  # Exact (I + A)^{-1}!

        W_v = w_c.unsqueeze(-1) * v_c                      # (B, H, N, C, Dh)
        K_g = (b_c.unsqueeze(-1) * exp_G) * k_c            # (B, H, N, C, Dh)
        U0 = torch.matmul(T_mat, W_v)                      # (B, H, N, C, Dh)
        W_mat = torch.matmul(T_mat, K_g)                   # (B, H, N, C, Dh)

        # Intra-chunk causal attention matrix M_qk[t, i] = <exp(G[t]-G[i]) * k[i], q[t]> for i <= t
        M_qk = torch.matmul(Q_pos, K_neg.transpose(-1, -2)) * causal_mask  # (B, H, N, C, C)
        Q_dec = q_c * exp_G                                # (B, H, N, C, Dh)
        G_end = G[..., -1:, :]                             # (B, H, N, 1, Dh)
        exp_G_end = torch.exp(G_end)                       # (B, H, N, 1, Dh)
        K_end = k_c * torch.exp(G_end - G)                 # (B, H, N, C, Dh), G_end - G <= 0 always!

        # Sequential recurrence across ONLY N = T/16 chunks (e.g. N=32 for T=512!)
        S = torch.zeros(B, H, Dh, Dh, device=x.device, dtype=torch.float32)  # (B, H, d_v, d_k)
        outs = []
        for ci in range(N):
            # U = U0 - W_mat @ S^T
            U_ci = U0[:, :, ci] - torch.matmul(W_mat[:, :, ci], S.transpose(-1, -2))  # (B, H, C, d_v)
            O_ci = torch.matmul(Q_dec[:, :, ci], S.transpose(-1, -2)) + torch.matmul(M_qk[:, :, ci], U_ci)
            outs.append(O_ci)
            # S_next = S * exp(G_end) + U^T @ K_end
            S = S * exp_G_end[:, :, ci] + torch.matmul(U_ci.transpose(-1, -2), K_end[:, :, ci])

        out = torch.cat(outs, dim=2)[:, :, :T, :].to(x.dtype)  # (B, H, T, Dh)
        out = self.o_norm(out)
        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_inner)
        return self.o_proj(out, quant_ctx), None

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        return {
            "gdn2_S": torch.zeros(B, self.heads, self.head_dim, self.head_dim, device=device, dtype=dtype),
            "gdn2_q_conv": self.q_conv.init_buf(B, device, dtype),
            "gdn2_k_conv": self.k_conv.init_buf(B, device, dtype),
            "gdn2_v_conv": self.v_conv.init_buf(B, device, dtype),
            "k": None,
            "v": None,
            "len": 0,
            "cap": 0,
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict[str, Any] | None = None,
        v_ref_step: torch.Tensor | None = None,
        shared_global_v_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = x_step.shape[0]
        q_f, cache["gdn2_q_conv"] = self.q_conv.forward_step(self.q_proj(x_step, quant_ctx), cache["gdn2_q_conv"], quant_ctx)
        k_f, cache["gdn2_k_conv"] = self.k_conv.forward_step(self.k_proj(x_step, quant_ctx), cache["gdn2_k_conv"], quant_ctx)
        v_f, cache["gdn2_v_conv"] = self.v_conv.forward_step(self.v_proj(x_step, quant_ctx), cache["gdn2_v_conv"], quant_ctx)

        q = F.normalize(q_f.view(B, self.heads, self.head_dim).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k_f.view(B, self.heads, self.head_dim).float(), p=2, dim=-1, eps=1e-6)
        v = v_f.view(B, self.heads, self.head_dim).float()

        g_log, beta, w_gate = self._compute_gates(x_step, quant_ctx)
        alpha = torch.exp(g_log[:, :, 0, :])       # (B, H, Dh)
        beta_t = beta[:, :, 0].unsqueeze(-1)       # (B, H, 1)
        w_t = w_gate[:, :, 0].unsqueeze(-1)        # (B, H, 1)

        # Exact O(1) recurrent delta-rule update:
        #   S_dec = S_{t-1} * diag(alpha_t)
        #   u_t   = w_t * v_t - beta_t * (S_dec @ k_t)
        #   S_t   = S_dec + u_t @ k_t^T
        #   o_t   = S_t @ q_t
        S = cache["gdn2_S"].float()
        S_dec = S * alpha.unsqueeze(-2)                                      # (B, H, d_v, d_k)
        sk = torch.einsum("bhvk,bhk->bhv", S_dec, k)                         # (B, H, d_v)
        u_t = w_t * v - beta_t * sk                                          # (B, H, d_v)
        S_new = S_dec + u_t.unsqueeze(-1) * k.unsqueeze(-2)                  # (B, H, d_v, d_k)
        cache["gdn2_S"] = S_new.to(cache["gdn2_S"].dtype)

        o_t = torch.einsum("bhvk,bhk->bhv", S_new, q).to(x_step.dtype)       # (B, H, d_v)
        o_t = self.o_norm(o_t).unsqueeze(2)                                  # (B, H, 1, d_v)
        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x_step, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            o_t = o_t * gate
        o_flat = o_t.transpose(1, 2).contiguous().view(B, 1, self.d_inner)
        return self.o_proj(o_flat, quant_ctx), None


# ---------------------------------------------------------------------------
# 3. Unified Gate 6N GQA (Canon-B + SVFormer-KV + SpinQuant R1/R2 + ParetoQ)
# ---------------------------------------------------------------------------

class Gate6NGQA(nn.Module):
    def __init__(
        self,
        cfg: Gate6NConfig,
        layer_idx: int,
        use_rope: bool,
        window_size: int,
        use_attn_gate: bool,
        is_first_of_type: bool,
        is_global: bool,
    ):
        super().__init__()
        bcfg = cfg.base
        self.layer_idx = layer_idx
        self.heads = bcfg.heads
        self.kv_heads = bcfg.kv_heads
        self.head_dim = bcfg.head_dim
        self.groups = bcfg.heads // bcfg.kv_heads
        self.use_rope = use_rope
        self.window_size = int(window_size)
        self.use_attn_gate = use_attn_gate
        self.is_first_of_type = is_first_of_type
        self.is_global = is_global
        self.share_v_from_first_global = bool(cfg.use_svformer_kv and is_global and not is_first_of_type)
        self.use_canon_b = bool(cfg.use_canon_abcd)

        pq_m, pq_g = cfg.paretoq_mode, cfg.paretoq_group_size
        self.q_proj = Gate6NQuantLinear(bcfg.dim, bcfg.heads * bcfg.head_dim, tag="attn", paretoq_mode=pq_m, paretoq_group_size=pq_g)
        self.k_proj = Gate6NQuantLinear(bcfg.dim, bcfg.kv_heads * bcfg.head_dim, tag="attn", paretoq_mode=pq_m, paretoq_group_size=pq_g)
        if not self.share_v_from_first_global:
            self.v_proj: Gate6NQuantLinear | None = Gate6NQuantLinear(
                bcfg.dim, bcfg.kv_heads * bcfg.head_dim, tag="attn", paretoq_mode=pq_m, paretoq_group_size=pq_g
            )
        else:
            self.v_proj = None
        self.o_proj = Gate6NQuantLinear(bcfg.heads * bcfg.head_dim, bcfg.dim, tag="attn", paretoq_mode=pq_m, paretoq_group_size=pq_g)
        self.q_norm = RMSNorm(bcfg.head_dim)
        self.k_norm = RMSNorm(bcfg.head_dim)

        if use_attn_gate:
            self.g_proj: Gate6NQuantLinear | None = Gate6NQuantLinear(
                bcfg.dim, bcfg.heads, bias=True, tag="attn_gate", paretoq_mode=pq_m, paretoq_group_size=pq_g
            )
        else:
            self.g_proj = None

        if self.use_canon_b:
            self.canon_b_q: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.heads * bcfg.head_dim, cfg.canon_kernel)
            self.canon_b_k: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.kv_heads * bcfg.head_dim, cfg.canon_kernel)
            self.canon_b_v: CausalCanonConv1d | None = (
                CausalCanonConv1d(bcfg.kv_heads * bcfg.head_dim, cfg.canon_kernel) if self.v_proj is not None else None
            )
        else:
            self.canon_b_q = None
            self.canon_b_k = None
            self.canon_b_v = None

        self._swa_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _get_swa_mask(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, device)
        mask = self._swa_mask_cache.get(key)
        if mask is None:
            idx = torch.arange(T, device=device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < self.window_size)
            self._swa_mask_cache[key] = mask
        return mask

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict[str, Any] | None,
        v_ref: torch.Tensor | None = None,
        rot_r1: torch.Tensor | None = None,
        rot_r2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, _ = x.shape
        q_flat = self.q_proj(x, quant_ctx, rot_in=rot_r1)
        k_flat = self.k_proj(x, quant_ctx, rot_in=rot_r1)
        if self.canon_b_q is not None and self.canon_b_k is not None:
            q_flat = self.canon_b_q(q_flat, quant_ctx)
            k_flat = self.canon_b_k(k_flat, quant_ctx)

        q = q_flat.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k_flat.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.share_v_from_first_global:
            assert v_ref is not None
            v = v_ref
        else:
            assert self.v_proj is not None
            v_flat = self.v_proj(x, quant_ctx, rot_in=rot_r1)
            if self.canon_b_v is not None:
                v_flat = self.canon_b_v(v_flat, quant_ctx)
            v = v_flat.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q = apply_rope(q, cos[:T], sin[:T])
            k = apply_rope(k, cos[:T], sin[:T])
        q = self.q_norm(q)
        k = self.k_norm(k)

        use_gqa = self.groups > 1
        if self.window_size > 0 and self.window_size < T:
            mask = self._get_swa_mask(T, x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=use_gqa)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)

        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x, quant_ctx, rot_in=rot_r1)).transpose(1, 2).unsqueeze(-1)
            out = out * gate

        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        # Per-head V-O rotation R_2 applies to head-dim input of o_proj: (out @ R_2)(W_o @ R_2)^T
        return self.o_proj(out, quant_ctx, rot_in=rot_r2, rot_in_blocks=self.heads), (v if self.is_first_of_type else None)

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        cap = min(max_len, self.window_size) if self.window_size > 0 else max_len
        cache: dict[str, Any] = {
            "k": torch.empty(B, self.kv_heads, cap, self.head_dim, device=device, dtype=dtype),
            "v": (
                None
                if self.share_v_from_first_global
                else torch.empty(B, self.kv_heads, cap, self.head_dim, device=device, dtype=dtype)
            ),
            "len": 0,
            "cap": cap,
        }
        if self.use_canon_b:
            assert self.canon_b_q is not None and self.canon_b_k is not None
            cache["canon_b_q"] = self.canon_b_q.init_buf(B, device, dtype)
            cache["canon_b_k"] = self.canon_b_k.init_buf(B, device, dtype)
            cache["canon_b_v"] = self.canon_b_v.init_buf(B, device, dtype) if self.canon_b_v is not None else None
        return cache

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict[str, Any] | None = None,
        v_ref_step: torch.Tensor | None = None,
        shared_global_v_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = x_step.shape[0]
        q_flat = self.q_proj(x_step, quant_ctx)
        k_flat = self.k_proj(x_step, quant_ctx)
        if self.canon_b_q is not None and self.canon_b_k is not None:
            q_flat, cache["canon_b_q"] = self.canon_b_q.forward_step(q_flat, cache["canon_b_q"], quant_ctx)
            k_flat, cache["canon_b_k"] = self.canon_b_k.forward_step(k_flat, cache["canon_b_k"], quant_ctx)

        q = q_flat.view(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = k_flat.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            half = self.head_dim // 2
            c = cos[pos : pos + 1][None, None, :, :]
            s = sin[pos : pos + 1][None, None, :, :]
            q = torch.cat([q[..., :half] * c - q[..., half:] * s, q[..., half:] * c + q[..., :half] * s], dim=-1).to(q.dtype)
            k = torch.cat([k[..., :half] * c - k[..., half:] * s, k[..., half:] * c + k[..., :half] * s], dim=-1).to(k.dtype)
        q = self.q_norm(q)
        k = self.k_norm(k)

        k_buf: torch.Tensor = cache["k"]
        cap: int = int(cache["cap"])
        cur_len: int = int(cache["len"])

        v_for_ref: torch.Tensor | None = None
        if self.share_v_from_first_global:
            assert shared_global_v_cache is not None and shared_global_v_cache["v"] is not None
            k_buf[:, :, pos : pos + 1, :] = k
            new_len = pos + 1
            cache["len"] = new_len
            k_use = k_buf[:, :, :new_len, :]
            v_use = shared_global_v_cache["v"][:, :, :new_len, :]
        else:
            assert self.v_proj is not None
            v_flat = self.v_proj(x_step, quant_ctx)
            if self.canon_b_v is not None:
                v_flat, cache["canon_b_v"] = self.canon_b_v.forward_step(v_flat, cache["canon_b_v"], quant_ctx)
            v = v_flat.view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
            if self.is_first_of_type:
                v_for_ref = v

            v_buf: torch.Tensor = cache["v"]
            if self.window_size > 0:
                slot = pos % cap
                k_buf[:, :, slot : slot + 1, :] = k
                v_buf[:, :, slot : slot + 1, :] = v
                new_len = min(cap, cur_len + 1)
                cache["len"] = new_len
                k_use = k_buf[:, :, :new_len, :]
                v_use = v_buf[:, :, :new_len, :]
            else:
                k_buf[:, :, pos : pos + 1, :] = k
                v_buf[:, :, pos : pos + 1, :] = v
                new_len = pos + 1
                cache["len"] = new_len
                k_use = k_buf[:, :, :new_len, :]
                v_use = v_buf[:, :, :new_len, :]

        out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=False, enable_gqa=(self.groups > 1))
        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x_step, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, 1, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx), v_for_ref


# ---------------------------------------------------------------------------
# 4. Unified SwiGLU, Soft-MTP Head, Block & Gate6NLM
# ---------------------------------------------------------------------------

class Gate6NSwiGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        use_canon_d: bool = False,
        canon_kernel: int = 4,
        paretoq_mode: str = "none",
        paretoq_group_size: int = 64,
    ):
        super().__init__()
        self.w_gate = Gate6NQuantLinear(dim, hidden, tag="mlp", paretoq_mode=paretoq_mode, paretoq_group_size=paretoq_group_size)
        self.w_up = Gate6NQuantLinear(dim, hidden, tag="mlp", paretoq_mode=paretoq_mode, paretoq_group_size=paretoq_group_size)
        self.w_down = Gate6NQuantLinear(hidden, dim, tag="mlp", paretoq_mode=paretoq_mode, paretoq_group_size=paretoq_group_size)
        self.canon_d: CausalCanonConv1d | None = (
            CausalCanonConv1d(hidden, canon_kernel) if use_canon_d else None
        )

    def forward(
        self,
        x: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
        rot_r1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = F.silu(self.w_gate(x, quant_ctx, rot_in=rot_r1)) * self.w_up(x, quant_ctx, rot_in=rot_r1)
        if self.canon_d is not None:
            h = self.canon_d(h, quant_ctx)
        return self.w_down(h, quant_ctx)

    def forward_step(
        self,
        x_step: torch.Tensor,
        canon_d_buf: torch.Tensor | None,
        quant_ctx: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = F.silu(self.w_gate(x_step, quant_ctx)) * self.w_up(x_step, quant_ctx)
        new_buf = canon_d_buf
        if self.canon_d is not None:
            assert canon_d_buf is not None
            h, new_buf = self.canon_d.forward_step(h, canon_d_buf, quant_ctx)
        return self.w_down(h, quant_ctx), new_buf


class Gate6NSoftMTPHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 1024, paretoq_mode: str = "none", paretoq_group_size: int = 64):
        super().__init__()
        self.norm_h = RMSNorm(dim)
        self.norm_e = RMSNorm(dim)
        self.mlp = Gate6NSwiGLU(dim, hidden, use_canon_d=False, paretoq_mode=paretoq_mode, paretoq_group_size=paretoq_group_size)
        self.out_norm = RMSNorm(dim)

    def forward_from_emb(
        self,
        h_t: torch.Tensor,
        e_in: torch.Tensor,
        emb_w: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        z = self.norm_h(h_t) + self.norm_e(e_in)
        h2 = self.out_norm(z + self.mlp(z, quant_ctx))
        mode = quant_ctx.get("mode", "none") if quant_ctx is not None else "none"
        if mode == "w4a8":
            h2 = quantize_a8_per_token_ste(h2)
        elif mode == "w4a4":
            h2 = quantize_a4_per_token(h2)
        return F.linear(h2, emb_w)

    def compute_soft_mtp_loss(
        self,
        h_trunk: torch.Tensor,
        logits_1: torch.Tensor,
        targets_t1: torch.Tensor,
        emb_w: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        V = logits_1.shape[-1]
        h_t = h_trunk[:, :-1, :]
        lg1 = logits_1[:, :-1, :]
        y_t1 = targets_t1[:, :-1]
        y_t2 = targets_t1[:, 1:]

        p1 = F.softmax(lg1.float(), dim=-1)
        e_soft = torch.matmul(p1.to(emb_w.dtype), emb_w)
        e_hard = F.embedding(y_t1, emb_w)

        p_true = p1.gather(-1, y_t1.unsqueeze(-1)).detach().to(emb_w.dtype)
        e_fwd = p_true * e_hard + (1.0 - p_true) * e_soft
        e_in = e_fwd.detach() + (e_soft - e_soft.detach())

        logits_2 = self.forward_from_emb(h_t, e_in, emb_w, quant_ctx)
        ce_2 = F.cross_entropy(logits_2.float().reshape(-1, V), y_t2.reshape(-1), reduction="none").reshape(y_t2.shape)
        ent = -(p1 * torch.log(p1.clamp(min=1e-8))).sum(dim=-1).detach()
        conf = (1.0 - ent / math.log(float(V))).clamp(min=0.1, max=1.0)
        w_t = conf / conf.mean().clamp(min=1e-6)
        loss_mtp = (w_t * ce_2).mean()
        return loss_mtp, {"mtp_ce_raw": float(ce_2.mean().item()), "mtp_mean_p_true": float(p_true.mean().item())}

    @torch.no_grad()
    def predict_second_token(
        self,
        h_t: torch.Tensor,
        logits_1: torch.Tensor,
        emb_w: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p1 = F.softmax(logits_1.float(), dim=-1)
        p_max, d1 = p1.max(dim=-1)
        e_soft = torch.matmul(p1.to(emb_w.dtype), emb_w)
        e_draft = F.embedding(d1, emb_w)
        w_m = p_max.unsqueeze(-1).to(emb_w.dtype)
        e_infer = w_m * e_draft + (1.0 - w_m) * e_soft
        logits_2 = self.forward_from_emb(h_t, e_infer, emb_w, quant_ctx)
        return d1, logits_2


class Gate6NBlock(nn.Module):
    def __init__(self, cfg: Gate6NConfig, layer_idx: int, is_first_of_type: bool, is_global: bool):
        super().__init__()
        bcfg = cfg.base
        self.layer_idx = layer_idx
        self.is_global = is_global
        self.is_first_of_type = is_first_of_type
        self.is_gdn2 = bool(cfg.use_gdn2_local and not is_global)
        use_rope, window, use_gate = _layer_attn_spec(bcfg, layer_idx)

        self.norm1 = RMSNorm(bcfg.dim)
        self.norm2 = RMSNorm(bcfg.dim)
        if self.is_gdn2:
            self.attn: Gate6NGQA | GatedDeltaNet2Layer = GatedDeltaNet2Layer(cfg, layer_idx=layer_idx, use_attn_gate=use_gate)
        else:
            self.attn = Gate6NGQA(
                cfg,
                layer_idx=layer_idx,
                use_rope=use_rope,
                window_size=window,
                use_attn_gate=use_gate,
                is_first_of_type=is_first_of_type,
                is_global=is_global,
            )
        self.mlp = Gate6NSwiGLU(
            bcfg.dim,
            bcfg.mlp_hidden,
            use_canon_d=cfg.use_canon_abcd,
            canon_kernel=cfg.canon_kernel,
            paretoq_mode=cfg.paretoq_mode,
            paretoq_group_size=cfg.paretoq_group_size,
        )
        if cfg.use_canon_abcd:
            self.canon_a: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.dim, cfg.canon_kernel)
            self.canon_c: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.dim, cfg.canon_kernel)
        else:
            self.canon_a = None
            self.canon_c = None

        self.direct_ag: nn.Parameter | None = nn.Parameter(torch.zeros(6, bcfg.dim)) if bcfg.use_direct_ag else None

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        c = self.attn.init_cache(B, max_len, device, dtype)
        if self.canon_a is not None:
            c["canon_a"] = self.canon_a.init_buf(B, device, dtype)
        if self.canon_c is not None:
            c["canon_c"] = self.canon_c.init_buf(B, device, dtype)
        if self.mlp.canon_d is not None:
            c["canon_d"] = self.mlp.canon_d.init_buf(B, device, dtype)
        return c

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict[str, Any] | None,
        v_ref: torch.Tensor | None = None,
        rot_r1: torch.Tensor | None = None,
        rot_r2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.direct_ag is None:
            h1 = self.norm1(x)
            if self.canon_a is not None:
                h1 = self.canon_a(h1, quant_ctx)
            a_out, v_first = self.attn(h1, cos, sin, quant_ctx, v_ref=v_ref, rot_r1=rot_r1, rot_r2=rot_r2)
            x = x + a_out
            h2 = self.norm2(x)
            if self.canon_c is not None:
                h2 = self.canon_c(h2, quant_ctx)
            x = x + self.mlp(h2, quant_ctx, rot_r1=rot_r1)
            return x, v_first

        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        if self.canon_a is not None:
            h1 = self.canon_a(h1, quant_ctx)
        a_out, v_first = self.attn(h1, cos, sin, quant_ctx, v_ref=v_ref, rot_r1=rot_r1, rot_r2=rot_r2)
        x = x + (1.0 + g1) * a_out

        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        if self.canon_c is not None:
            h2 = self.canon_c(h2, quant_ctx)
        x = x + (1.0 + g2) * self.mlp(h2, quant_ctx, rot_r1=rot_r1)
        return x, v_first

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict[str, Any] | None = None,
        v_ref_step: torch.Tensor | None = None,
        shared_global_v_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.direct_ag is None:
            h1 = self.norm1(x_step)
            if self.canon_a is not None:
                h1, cache["canon_a"] = self.canon_a.forward_step(h1, cache["canon_a"], quant_ctx)
            a_out, v_first = self.attn.forward_step(
                h1, pos, cos, sin, cache, quant_ctx,
                v_ref_step=v_ref_step, shared_global_v_cache=shared_global_v_cache,
            )
            x_step = x_step + a_out
            h2 = self.norm2(x_step)
            if self.canon_c is not None:
                h2, cache["canon_c"] = self.canon_c.forward_step(h2, cache["canon_c"], quant_ctx)
            m_out, cache["canon_d"] = self.mlp.forward_step(h2, cache.get("canon_d"), quant_ctx)
            x_step = x_step + m_out
            return x_step, v_first

        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        h1 = self.norm1(x_step) * (1.0 + sc1) + sh1
        if self.canon_a is not None:
            h1, cache["canon_a"] = self.canon_a.forward_step(h1, cache["canon_a"], quant_ctx)
        a_out, v_first = self.attn.forward_step(
            h1, pos, cos, sin, cache, quant_ctx,
            v_ref_step=v_ref_step, shared_global_v_cache=shared_global_v_cache,
        )
        x_step = x_step + (1.0 + g1) * a_out

        h2 = self.norm2(x_step) * (1.0 + sc2) + sh2
        if self.canon_c is not None:
            h2, cache["canon_c"] = self.canon_c.forward_step(h2, cache["canon_c"], quant_ctx)
        m_out, cache["canon_d"] = self.mlp.forward_step(h2, cache.get("canon_d"), quant_ctx)
        x_step = x_step + (1.0 + g2) * m_out
        return x_step, v_first


class Gate6NLM(nn.Module):
    def __init__(self, cfg: Gate6NConfig):
        super().__init__()
        self.g6n_cfg = cfg
        self.cfg = cfg.base
        bcfg = cfg.base

        self.tok_emb = nn.Embedding(bcfg.vocab_size, bcfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.first_local_layer: int | None = None
        self.first_global_layer: int | None = None
        blocks = []
        for i in range(bcfg.layers):
            is_global = (bcfg.arch == "dense") or (i in bcfg.global_layers)
            if is_global:
                is_first = self.first_global_layer is None
                if is_first:
                    self.first_global_layer = i
            else:
                is_first = self.first_local_layer is None
                if is_first:
                    self.first_local_layer = i
            blocks.append(Gate6NBlock(cfg, i, is_first_of_type=is_first, is_global=is_global))
        self.blocks = nn.ModuleList(blocks)

        if bcfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule3F(bcfg, layer_idx=l) for l in bcfg.engram_layers
            })
            # If ParetoQ mode is active, wrap Engram w_k and w_v with ParetoQ scales too?
            # Note: Engram w_k, w_v are tiny (2*128*768 = 196k params per layer, 0.7% of model)
            # We also support ParetoQ quantization on Engram w_k/w_v directly via Gate6NQuantLinear!
            if cfg.paretoq_mode in ("paretoq_2bit", "paretoq_158bit", "w4_qat"):
                for em in self.engram_modules.values():
                    d_e = em.w_k.in_features
                    d_m = em.w_k.out_features
                    em.w_k = Gate6NQuantLinear(d_e, d_m, bias=False, tag="engram", paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)
                    em.w_v = Gate6NQuantLinear(d_e, d_m, bias=False, tag="engram", paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)
        else:
            self.engram_modules = nn.ModuleDict()

        self.final_norm = RMSNorm(bcfg.dim)
        self.soft_mtp: Gate6NSoftMTPHead | None = (
            Gate6NSoftMTPHead(bcfg.dim, hidden=cfg.mtp_hidden, paretoq_mode=cfg.paretoq_mode, paretoq_group_size=cfg.paretoq_group_size)
            if cfg.use_soft_mtp
            else None
        )

        freqs = 1.0 / (bcfg.rope_theta ** (torch.arange(0, bcfg.head_dim, 2, dtype=torch.float32) / bcfg.head_dim))
        self.register_buffer("rope_inv_freq", freqs, persistent=False)
        t = torch.arange(bcfg.seq_len, dtype=torch.float32)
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

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[0] and self.rope_cos.device == device:
            return self.rope_cos, self.rope_sin
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        ang = torch.outer(t, self.rope_inv_freq.to(device))
        return torch.cos(ang), torch.sin(ang)

    def quant_ctx(
        self,
        override_mode: str | None = None,
        qat_alpha: float = 1.0,
    ) -> dict[str, Any]:
        raw = override_mode if override_mode is not None else "none"
        pq_eval = False
        emb_mode = "none"

        if raw == "none":
            bb_mode, tab_mode = "none", "none"
        elif raw in ("w4a8", "w4a8_ram8"):
            bb_mode, tab_mode, emb_mode = "w4a8", "int8", "w4"
        elif raw == "w4a8_all":
            bb_mode, tab_mode, emb_mode = "w4a8", "int4", "w4"
        elif raw == "w4_only_all":
            bb_mode, tab_mode, emb_mode = "w4_only", "int4", "w4"
        elif raw == "w4a4_all":
            bb_mode, tab_mode, emb_mode = "w4a4", "int4", "w4"
        elif raw == "w4a8_emb_int8":
            bb_mode, tab_mode, emb_mode = "w4a8", "int4", "int8"
        elif raw == "w4_qat_train":
            bb_mode, tab_mode, emb_mode = "w4_qat_train", "int4", "w4_qat"
        elif raw == "paretoq_qat":
            bb_mode, tab_mode, emb_mode = "paretoq_qat", "none", "none"
        elif raw == "paretoq_eval_emb_int8":
            bb_mode, tab_mode, emb_mode, pq_eval = "paretoq_eval", "int4", "int8", True
        elif raw == "paretoq_eval_emb_w4":
            bb_mode, tab_mode, emb_mode, pq_eval = "paretoq_eval", "int4", "w4", True
        elif raw == "paretoq_eval_emb_fp16":
            bb_mode, tab_mode, emb_mode, pq_eval = "paretoq_eval", "int4", "fp16", True
        else:
            bb_mode, tab_mode, emb_mode = raw, "none", "w4"

        return {
            "mode": bb_mode,
            "engram_table_mode": tab_mode,
            "emb_mode": emb_mode,
            "paretoq_eval": pq_eval,
            "qat_alpha": float(qat_alpha),
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    @torch.no_grad()
    def init_all_paretoq_scales(self) -> None:
        for mod in self.modules():
            if isinstance(mod, Gate6NQuantLinear):
                mod.init_paretoq_scale()

    def param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "pq_scale" not in n)

    def engram_table_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "engram_modules." in n and ".tables." in n)

    def active_param_count(self) -> int:
        return self.param_count() - self.engram_table_param_count()

    def vocab_param_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if ("tok_emb" in n) or ("lm_head" in n) or (p.ndim == 2 and self.cfg.vocab_size in p.shape and "engram" not in n)
        )

    @torch.no_grad()
    def init_weights_name_seeded(self, seed: int) -> None:
        resid_scale = 1.0 / math.sqrt(2.0 * self.cfg.layers)
        for name, p in self.named_parameters():
            if "pq_scale" in name:
                continue
            if ".canon_" in name:
                p.zero_()
                continue
            if any(k in name for k in (".q_conv.weight", ".k_conv.weight", ".v_conv.weight")):
                p.zero_()
                p[:, 0, -1] = 1.0
                continue
            if name.endswith(".beta_proj.bias"):
                p.fill_(-1.0)
                continue
            if name.endswith(".w_proj.bias"):
                p.fill_(0.5413)
                continue
            if name.endswith(".a_up.bias"):
                p.zero_()
                continue
            if (
                name.endswith(".scale")
                or "direct_ag" in name
                or "conv_weight" in name
                or "gate_bias" in name
                or name.endswith(".g_proj.bias")
            ):
                p.zero_()
                continue
            if "out_scale" in name:
                p.zero_() if self.cfg.engram_zero_init_scale else p.fill_(1.0)
                continue
            if p.ndim >= 2:
                digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
                s = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
                g = torch.Generator(device="cpu").manual_seed(s)
                w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=g)
                if "o_proj" in name or "w_down" in name:
                    w.mul_(resid_scale)
                p.copy_(w.to(device=p.device, dtype=p.dtype))
            else:
                p.zero_()
        self.init_all_paretoq_scales()

    def _effective_emb_weight(self, qctx: dict[str, Any]) -> torch.Tensor:
        emb_w = self.tok_emb.weight
        em = qctx.get("emb_mode", "none")
        if em == "none":
            return emb_w
        if em == "fp16":
            q = emb_w.to(torch.float16).to(emb_w.dtype)
            return emb_w + (q - emb_w).detach()
        if em == "int8":
            return quantize_w8_per_row(emb_w)
        if em == "w4":
            q = quantize_w4_sym_block(emb_w, group_size=128)
            return emb_w + (q - emb_w).detach()
        if em == "w4_qat":
            alpha = float(qctx.get("qat_alpha", 1.0))
            q = emb_w + (quantize_w4_sym_block(emb_w, group_size=128) - emb_w).detach()
            return (1.0 - alpha) * emb_w + alpha * q if alpha < 1.0 else q
        return emb_w

    def forward_trunk(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        qat_alpha: float = 1.0,
        rot_r1: torch.Tensor | None = None,
        rot_r2_per_layer: list[torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        qctx = self.quant_ctx(quant_override, qat_alpha=qat_alpha)
        B, T = tokens.shape
        emb_w = self._effective_emb_weight(qctx)
        h = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(T, tokens.device)

        v_local_0: torch.Tensor | None = None
        v_global_0: torch.Tensor | None = None

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                h = self.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=None)
            v_ref = v_global_0 if blk.is_global else v_local_0
            r2_l = rot_r2_per_layer[l] if rot_r2_per_layer is not None else None
            h, v_first = blk(h, cos, sin, qctx, v_ref=v_ref, rot_r1=rot_r1, rot_r2=r2_l)
            if v_first is not None:
                if blk.is_global:
                    v_global_0 = v_first
                else:
                    v_local_0 = v_first

        h = self.final_norm(h)
        return h, emb_w, qctx

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_hidden: bool = False,
        qat_alpha: float = 1.0,
        rot_r1: torch.Tensor | None = None,
        rot_r2_per_layer: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        h, emb_w, qctx = self.forward_trunk(
            tokens,
            quant_override=quant_override,
            engram_enabled=engram_enabled,
            qat_alpha=qat_alpha,
            rot_r1=rot_r1,
            rot_r2_per_layer=rot_r2_per_layer,
        )
        mode = qctx["mode"]
        h_head = h
        w_head = emb_w
        if rot_r1 is not None:
            R = rot_r1.to(dtype=h.dtype)
            h_head = h_head @ R
            w_head = self.tok_emb.weight @ R
            if qctx.get("emb_mode") == "w4":
                q = quantize_w4_sym_block(w_head, group_size=128)
                w_head = w_head + (q - w_head).detach()
        if mode == "w4a8":
            h_head = quantize_a8_per_token_ste(h_head)
        elif mode == "w4a4":
            h_head = quantize_a4_per_token(h_head)
        elif mode == "w4_qat_train":
            xq = quantize_a8_per_token_ste(h_head)
            a = float(qctx.get("qat_alpha", 1.0))
            h_head = (1.0 - a) * h_head + a * xq if a < 1.0 else xq

        logits = F.linear(h_head, w_head)
        if return_hidden:
            return logits, h, emb_w, qctx
        return logits

    def init_decode_state(
        self, B: int, max_len: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> dict[str, Any]:
        max_order = max(self.cfg.engram_orders) if self.cfg.use_engram else 1
        engram_conv = {}
        for key, em in self.engram_modules.items():
            engram_conv[key] = (
                torch.zeros(B, self.cfg.dim, em.conv_kernel - 1, device=device, dtype=dtype)
                if em.conv_kernel > 1
                else None
            )
        return {
            "layer_caches": [blk.init_cache(B, max_len, device, dtype) for blk in self.blocks],
            "engram_conv": engram_conv,
            "tok_window": torch.full((B, max_order), self.cfg.vocab_size, device=device, dtype=torch.long),
            "pos": 0,
            "max_len": max_len,
        }

    @torch.no_grad()
    def forward_decode_step(
        self,
        tok_step: torch.Tensor,
        state: dict[str, Any],
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qctx = self.quant_ctx(quant_override)
        pos = int(state["pos"])
        emb_w = self._effective_emb_weight(qctx)
        h = F.embedding(tok_step, emb_w)
        cos, sin = self._get_rope(max(pos + 2, self.cfg.seq_len), tok_step.device)

        win = state["tok_window"]
        win = torch.cat([win[:, 1:], tok_step], dim=1) if win.shape[1] > 1 else tok_step.clone()
        state["tok_window"] = win

        v_local_0_step: torch.Tensor | None = None
        v_global_0_step: torch.Tensor | None = None
        first_g_cache = state["layer_caches"][self.first_global_layer] if self.first_global_layer is not None else None

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                h, new_buf = self.engram_modules[key].forward_step(h, win, state["engram_conv"][key], qctx)
                state["engram_conv"][key] = new_buf
            v_ref_step = v_global_0_step if blk.is_global else v_local_0_step
            h, v_first = blk.forward_step(
                h, pos, cos, sin, state["layer_caches"][l], qctx,
                v_ref_step=v_ref_step,
                shared_global_v_cache=first_g_cache if blk.attn.share_v_from_first_global else None,
            )
            if v_first is not None:
                if blk.is_global:
                    v_global_0_step = v_first
                else:
                    v_local_0_step = v_first

        state["pos"] = pos + 1
        h = self.final_norm(h)
        h_head = quantize_a8_per_token(h) if qctx["mode"] == "w4a8" else h
        logits = F.linear(h_head, emb_w)
        if return_hidden:
            return logits, h, emb_w
        return logits


# ---------------------------------------------------------------------------
# 5. Exact Byte Accounting (KV/State + Packed Linear & Total Model MiB) & Verification
# ---------------------------------------------------------------------------

def compute_gate6n_accounting(
    cfg: Gate6NConfig,
    seq_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
) -> dict[str, Any]:
    b = cfg.base
    D, L, H, Hkv, Dh = b.dim, b.layers, b.heads, b.kv_heads, b.head_dim
    n_global = len(b.global_layers) if b.arch == "hybrid_swa_nope" else L
    n_local = L - n_global

    n_global_k = n_global
    n_global_v = 1 if (cfg.use_svformer_kv and n_global > 0) else n_global

    # Exact Canon-ABCD constant O(1) k-1=3 ring buffers (FP16) — excluding shared-V layers!
    canon_buf_bytes = 0
    if cfg.use_canon_abcd:
        k_m1 = cfg.canon_kernel - 1
        for i in range(L):
            is_g = (b.arch == "dense") or (i in b.global_layers)
            is_shared_v = cfg.use_svformer_kv and is_g and (i != b.global_layers[0])
            ch = D + (H * Dh) + (Hkv * Dh) + (0 if is_shared_v else (Hkv * Dh)) + D + b.mlp_hidden
            canon_buf_bytes += k_m1 * ch * 2

    # Exact GDN-2 recurrent state + short Q/K/V conv buffers (FP16)
    gdn2_state_bytes = 0
    if cfg.use_gdn2_local:
        per_l_S = cfg.gdn2_heads * cfg.gdn2_head_dim * cfg.gdn2_head_dim * 2
        per_l_conv = 3 * (cfg.gdn2_heads * cfg.gdn2_head_dim) * (cfg.gdn2_conv_kernel - 1) * 2
        gdn2_state_bytes = n_local * (per_l_S + per_l_conv)

    eng_state = len(b.engram_layers) * D * (b.engram_conv_kernel - 1) * 2 if b.use_engram else 0

    kv_by_T: dict[str, Any] = {}
    for T in seq_lens:
        global_kv = (n_global_k + n_global_v) * Hkv * T * Dh * 2
        local_kv = 0 if cfg.use_gdn2_local else (n_local * 2 * Hkv * min(T, b.swa_window) * Dh * 2)
        tot_b = global_kv + local_kv + gdn2_state_bytes + eng_state + canon_buf_bytes
        kv_by_T[f"T{T}"] = {
            "global_kv_bytes": int(global_kv),
            "local_kv_bytes": int(local_kv),
            "gdn2_state_bytes": int(gdn2_state_bytes),
            "engram_conv_bytes": int(eng_state),
            "canon_buf_bytes": int(canon_buf_bytes),
            "total_fp16_bytes": int(tot_b),
            "total_fp16_mib": round(tot_b / 1048576.0, 4),
        }
    return {
        "n_global_layers": n_global,
        "n_local_layers": n_local,
        "n_global_k_caches": n_global_k,
        "n_global_v_caches": n_global_v,
        "kv_state_by_T": kv_by_T,
    }


def compute_packed_weight_bytes(model: Gate6NLM, mode: str) -> dict[str, Any]:
    """Exact packed weight byte accounting for W4 (`g=128`), ParetoQ 2-bit (`g=64`),
    and ParetoQ 1.58-bit (`g=64`), separating non-embedding 2D linear bytes, 1D/conv FP16 bytes,
    embedding bytes (W4 / INT8 / FP16), and INT4 Engram table bytes!
    """
    lin_2d_params = 0
    lin_2d_no_mtp_params = 0
    fp16_other_params = 0
    emb_params = int(model.tok_emb.weight.numel())
    engram_table_params = int(model.engram_table_param_count())

    for n, p in model.named_parameters():
        if "pq_scale" in n:
            continue
        if "engram_modules." in n and ".tables." in n:
            continue
        if "tok_emb" in n:
            continue
        if p.ndim == 2 and "direct_ag" not in n:
            lin_2d_params += int(p.numel())
            if "soft_mtp" not in n:
                lin_2d_no_mtp_params += int(p.numel())
        else:
            fp16_other_params += int(p.numel())

    if mode == "w4":
        bpw_weights = 4.0
        bpw_scales = 16.0 / 128.0  # 0.125 bpw
        bpw_practical = bpw_weights + bpw_scales
        bpw_exact = bpw_practical
    elif mode == "paretoq_2bit":
        bpw_weights = 2.0
        bpw_scales = 16.0 / 64.0   # 0.25 bpw
        bpw_exact = bpw_weights + bpw_scales       # 2.25 bpw
        bpw_practical = bpw_exact
    elif mode == "paretoq_158bit":
        bpw_weights = math.log2(3.0)               # 1.5849625 bpw
        bpw_scales = 16.0 / 64.0                   # 0.25 bpw
        bpw_exact = bpw_weights + bpw_scales       # 1.8349625 bpw
        bpw_practical = 1.60 + bpw_scales          # 1.85 bpw (5 trits/byte packing!)
    elif mode == "fp32":
        bpw_weights = 32.0
        bpw_scales = 0.0
        bpw_exact = 32.0
        bpw_practical = 32.0
    else:
        raise ValueError(f"Unknown packed byte mode: {mode}")

    lin_bytes_exact = int(math.ceil(lin_2d_params * bpw_exact / 8.0))
    lin_bytes_practical = int(math.ceil(lin_2d_params * bpw_practical / 8.0))
    lin_no_mtp_bytes_exact = int(math.ceil(lin_2d_no_mtp_params * bpw_exact / 8.0))
    fp16_other_bytes = fp16_other_params * 2
    emb_w4_bytes = int(math.ceil(emb_params * 4.125 / 8.0))
    emb_int8_bytes = emb_params + int(model.cfg.vocab_size * 2)  # INT8 + FP16 per-row scale
    emb_fp16_bytes = emb_params * 2
    # Engram INT4: 0.5 B/param + 2 B FP16 scale per 32-dim row -> 4.5 bpw
    engram_int4_bytes = int(math.ceil(engram_table_params * (4.0 + 16.0 / 32.0) / 8.0))

    return {
        "mode": mode,
        "lin_2d_params": lin_2d_params,
        "lin_2d_no_mtp_params": lin_2d_no_mtp_params,
        "emb_params": emb_params,
        "fp16_other_params": fp16_other_params,
        "bpw_exact_incl_scales": round(bpw_exact, 5),
        "bpw_practical_incl_scales": round(bpw_practical, 5),
        "packed_non_emb_linear_bytes": lin_bytes_exact,
        "packed_non_emb_linear_mib": round(lin_bytes_exact / 1048576.0, 4),
        "packed_non_emb_linear_practical_mib": round(lin_bytes_practical / 1048576.0, 4),
        "packed_non_emb_linear_no_mtp_mib": round(lin_no_mtp_bytes_exact / 1048576.0, 4),
        "total_active_w4_emb_mib": round((lin_bytes_exact + fp16_other_bytes + emb_w4_bytes) / 1048576.0, 4),
        "total_active_int8_emb_mib": round((lin_bytes_exact + fp16_other_bytes + emb_int8_bytes) / 1048576.0, 4),
        "total_active_fp16_emb_mib": round((lin_bytes_exact + fp16_other_bytes + emb_fp16_bytes) / 1048576.0, 4),
        "total_with_engram_int4_and_int8_emb_mib": round(
            (lin_bytes_exact + fp16_other_bytes + emb_int8_bytes + engram_int4_bytes) / 1048576.0, 4
        ),
        "total_with_engram_int4_and_w4_emb_mib": round(
            (lin_bytes_exact + fp16_other_bytes + emb_w4_bytes + engram_int4_bytes) / 1048576.0, 4
        ),
    }


def measure_live_cache_fp16_bytes_6n(model: Gate6NLM, seq_len: int) -> int:
    st = model.init_decode_state(1, max_len=seq_len, device=torch.device("cpu"), dtype=torch.float16)
    tot = 0
    for lc in st["layer_caches"]:
        for key in (
            "k", "v", "canon_a", "canon_b_q", "canon_b_k", "canon_b_v", "canon_c", "canon_d",
            "gdn2_S", "gdn2_q_conv", "gdn2_k_conv", "gdn2_v_conv",
        ):
            t = lc.get(key)
            if isinstance(t, torch.Tensor):
                tot += t.numel() * t.element_size()
    for t in st["engram_conv"].values():
        if isinstance(t, torch.Tensor):
            tot += t.numel() * t.element_size()
    return int(tot)


@torch.no_grad()
def verify_gate6n_causality_and_parity(
    model: Gate6NLM,
    device: torch.device,
    seq_len: int = 128,
    seed: int = 202690,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = model.cfg.vocab_size
    x = torch.randint(1, V, (2, seq_len), generator=g).to(device)
    cut = seq_len // 2
    x_mod = x.clone()
    x_mod[:, cut:] = (x_mod[:, cut:] + 41) % (V - 1) + 1

    lg_a = model(x)
    lg_b = model(x_mod)
    causal_leak = float((lg_a[:, :cut] - lg_b[:, :cut]).abs().max().item())

    x1 = x[:1]
    st = model.init_decode_state(1, max_len=seq_len + 8, device=device, dtype=torch.float32)
    step_out = [model.forward_decode_step(x1[:, t : t + 1], st) for t in range(seq_len)]
    lg_step = torch.cat(step_out, dim=1)
    parity_max = float((lg_a[:1] - lg_step).abs().max().item())
    parity_mean = float((lg_a[:1] - lg_step).abs().mean().item())

    if was_training:
        model.train()
    return {
        "seq_len_tested": seq_len,
        "cut_pos": cut,
        "causal_leak_max_diff": causal_leak,
        "recurrent_vs_parallel_max_diff": round(parity_max, 8),
        "recurrent_vs_parallel_mean_diff": round(parity_mean, 8),
        "pass": bool(causal_leak < 1e-6 and parity_max < 1e-4),
    }


@torch.no_grad()
def benchmark_gate6n_cpu_decode(
    model: Gate6NLM,
    context_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
    thread_counts: tuple[int, ...] = (1, 4),
    decode_steps: int = 12,
    warmup_steps: int = 3,
    repeats: int = 3,
) -> dict[str, Any]:
    orig_threads = torch.get_num_threads()
    m_cpu = model.to("cpu").eval()
    V = m_cpu.cfg.vocab_size
    g = torch.Generator(device="cpu").manual_seed(202662)
    out: dict[str, Any] = {}

    try:
        for n_th in thread_counts:
            torch.set_num_threads(n_th)
            th_res: dict[str, Any] = {}
            for ctx in context_lens:
                st = m_cpu.init_decode_state(
                    1, max_len=ctx + warmup_steps + decode_steps + 8, device=torch.device("cpu"), dtype=torch.float32
                )
                for l, blk in enumerate(m_cpu.blocks):
                    lc = st["layer_caches"][l]
                    if lc.get("k") is not None:
                        fill_n = min(ctx, int(lc["cap"]))
                        lc["k"][:, :, :fill_n, :].normal_(0.0, 0.2)
                        if lc["v"] is not None:
                            lc["v"][:, :, :fill_n, :].normal_(0.0, 0.2)
                        lc["len"] = fill_n
                    elif lc.get("gdn2_S") is not None:
                        lc["gdn2_S"].normal_(0.0, 0.05)
                st["pos"] = ctx

                tok_seq = torch.randint(1, V, (1, warmup_steps + decode_steps), generator=g)
                for i in range(warmup_steps):
                    _ = m_cpu.forward_decode_step(tok_seq[:, i : i + 1], st)

                ms_runs: list[float] = []
                for _ in range(repeats):
                    st["pos"] = ctx + warmup_steps
                    for l, blk in enumerate(m_cpu.blocks):
                        if blk.is_global and st["layer_caches"][l].get("k") is not None:
                            st["layer_caches"][l]["len"] = ctx + warmup_steps
                    t0 = time.perf_counter()
                    for i in range(decode_steps):
                        _ = m_cpu.forward_decode_step(tok_seq[:, warmup_steps + i : warmup_steps + i + 1], st)
                    dt_ms = (time.perf_counter() - t0) * 1000.0 / float(decode_steps)
                    ms_runs.append(dt_ms)

                med_ms = statistics.median(ms_runs)
                th_res[f"T{ctx}"] = {
                    "threads": n_th,
                    "batch_size": 1,
                    "median_ms_per_tok": round(med_ms, 3),
                    "median_tok_per_s": round(1000.0 / max(med_ms, 1e-6), 1),
                    "all_ms": [round(x, 3) for x in ms_runs],
                }
                del st
            out[f"cpu_b1_{n_th}t"] = th_res
    finally:
        torch.set_num_threads(orig_threads)
    return out
