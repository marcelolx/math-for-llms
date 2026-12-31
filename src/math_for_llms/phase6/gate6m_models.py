"""Phase 6 — Gate 6M Unified Architecture & Objective Models ('20W Brain' Core v3 Frontier):

Supports:
  1. `6m_base_champ_g6` : Locked 28.65M `champ_g6` (8L, d=512, 8h/2kv, 2:1 Local-SWA64-RoPE +
                          Global-NoPE (2,5,7), all-layer g6 gate, folded R=1 direct_ag,
                          131k×32 Engram at L1-L2).
  2. `6m_canon_abcd`    : Clean-room Allen-Zhu `Canon-A/B/C/D` (arXiv:2512.17351):
                          causal depthwise `Conv1d(k=4, groups=C, padding=0)` with explicit
                          left-pad 3 zeros, residual `x + conv1d(x)`, zero-init weights,
                          FP16 kept under W4-all PTQ, < +0.5% params, exact 0.0 causal leak.
  3. `6m_satformer`     : Clean-room `SATFormer` (arXiv:2605.03953) same-type input-gated
                          value residuals: Local-SWA layers (l=1,3,4,6) mix with `v_local_0`
                          (l=0), Global-NoPE layers (l=5,7) mix with `v_global_0` (l=2) via
                          `g_vr = sigmoid(Linear(h_l))` (bias init -2.0). Exact 1.00x KV bytes!
  4. `6m_svformer_kv`   : Clean-room `SVFormer` Shared-V KV compression on Global-NoPE layers:
                          Global-NoPE layers l=5,7 share `v_global_0` from l=2 directly
                          (no v_proj, no separate v_cache -> -33.3% Global KV / -32.9% total 8K KV).
  5. `6m_soft_mtp`      : Clean-room `Soft-MTP` (arXiv:2610.38331): single lightweight
                          shared-vocab 1-layer projection head `MTP_Block(RMSNorm(h_t) +
                          RMSNorm(e_soft_st))` with straight-through soft routing + confidence
                          weighting (`lambda_mtp=0.25`), tied `lm_head` (+0 extra vocab params),
                          and held-out 2-token speculative acceptance-rate probing!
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
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3QuantLinear
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FConfig,
    _layer_attn_spec,
)


@dataclass
class Gate6MConfig:
    base: Phase3FConfig
    # Track 6M.1 optimizer mode: "muon" | "normuon" | "polar_normuon"
    optimizer_mode: str = "muon"
    # Track 6M.2 architecture/objective switches
    use_canon_abcd: bool = False
    canon_kernel: int = 4
    use_satformer_vr: bool = False
    satformer_bias_init: float = -2.0
    use_svformer_kv: bool = False
    use_soft_mtp: bool = False
    mtp_hidden: int = 1024
    mtp_lambda: float = 0.25


# ---------------------------------------------------------------------------
# 1. Allen-Zhu Canon-A/B/C/D Causal Depthwise Conv1d (arXiv:2512.17351)
# ---------------------------------------------------------------------------

class CausalCanonConv1d(nn.Module):
    """Strict causal depthwise `Conv1d(k=4, groups=C, padding=0)` residual `x + conv1d(x)`.

    - Explicit left-padding of `k - 1` zeros (ZERO future lookahead).
    - Zero-initialized weights so step-0 matches `champ_g6` identically.
    - Under W4-all PTQ, tiny `k=4` depthwise conv weights are kept at FP16 precision.
    - Exact O(1) `k - 1`-token streaming ring buffer for `B=1` CPU decode!
    """

    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.weight = nn.Parameter(torch.zeros(self.channels, 1, self.kernel_size))

    def _effective_weight(self, dtype: torch.dtype, quant_ctx: dict | None) -> torch.Tensor:
        w = self.weight
        if quant_ctx is not None and quant_ctx.get("mode", "none") != "none":
            w = w.to(torch.float16).to(dtype)
        else:
            w = w.to(dtype)
        return w

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        # x: (B, T, C)
        w = self._effective_weight(x.dtype, quant_ctx)
        xt = x.transpose(1, 2)  # (B, C, T)
        xt_pad = F.pad(xt, (self.kernel_size - 1, 0))
        y = F.conv1d(xt_pad, w, bias=None, padding=0, groups=self.channels).transpose(1, 2)
        return x + y

    def init_buf(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(B, self.channels, self.kernel_size - 1, device=device, dtype=dtype)

    def forward_step(
        self,
        x_step: torch.Tensor,
        buf: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x_step: (B, 1, C), buf: (B, C, k-1)
        w = self._effective_weight(x_step.dtype, quant_ctx).squeeze(1).unsqueeze(0)  # (1, C, k)
        xt = x_step.transpose(1, 2)  # (B, C, 1)
        full = torch.cat([buf, xt], dim=2)  # (B, C, k)
        conv_out = (full * w).sum(dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, C)
        new_buf = full[:, :, 1:]
        return x_step + conv_out, new_buf


# ---------------------------------------------------------------------------
# 2. Unified Gate 6M Attention (Canon-B + SATFormer VR + SVFormer Shared-V)
# ---------------------------------------------------------------------------

class Gate6MGQA(nn.Module):
    """Causal GQA with optional Canon-B, SATFormer input-gated value residual, and SVFormer Shared-V."""

    def __init__(
        self,
        cfg: Gate6MConfig,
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

        # SVFormer Shared-V: deeper Global-NoPE layers reuse v_global_0 directly (no v_proj, no v_cache!)
        self.share_v_from_first_global = bool(cfg.use_svformer_kv and is_global and not is_first_of_type)
        # SATFormer Value Residual: deeper layers of same type mix v_l with v_0_same_type via sigmoid(Linear(x))
        self.use_vr = bool(cfg.use_satformer_vr and not is_first_of_type)
        self.satformer_bias_init = float(cfg.satformer_bias_init)
        self.use_canon_b = bool(cfg.use_canon_abcd)

        self.q_proj = Phase3QuantLinear(bcfg.dim, bcfg.heads * bcfg.head_dim, tag="attn")
        self.k_proj = Phase3QuantLinear(bcfg.dim, bcfg.kv_heads * bcfg.head_dim, tag="attn")
        if not self.share_v_from_first_global:
            self.v_proj: Phase3QuantLinear | None = Phase3QuantLinear(bcfg.dim, bcfg.kv_heads * bcfg.head_dim, tag="attn")
        else:
            self.v_proj = None
        self.o_proj = Phase3QuantLinear(bcfg.heads * bcfg.head_dim, bcfg.dim, tag="attn")
        self.q_norm = RMSNorm(bcfg.head_dim)
        self.k_norm = RMSNorm(bcfg.head_dim)

        if use_attn_gate:
            self.g_proj: Phase3QuantLinear | None = Phase3QuantLinear(bcfg.dim, bcfg.heads, bias=True, tag="attn_gate")
        else:
            self.g_proj = None

        if self.use_vr:
            # Per-KV-head scalar gate so mixed v stays (B, Hkv, T, Dh) -> exact 1.00x KV cache bytes!
            self.vr_proj: Phase3QuantLinear | None = Phase3QuantLinear(bcfg.dim, bcfg.kv_heads, bias=True, tag="vr_gate")
        else:
            self.vr_proj = None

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
        quant_ctx: dict | None,
        v_ref: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns `(attn_out, v_for_cache)` where `v_for_cache` is non-None on first-of-type layers."""
        B, T, _ = x.shape
        q_flat = self.q_proj(x, quant_ctx)
        k_flat = self.k_proj(x, quant_ctx)
        if self.canon_b_q is not None and self.canon_b_k is not None:
            q_flat = self.canon_b_q(q_flat, quant_ctx)
            k_flat = self.canon_b_k(k_flat, quant_ctx)

        q = q_flat.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k_flat.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.share_v_from_first_global:
            assert v_ref is not None, "SVFormer deeper Global-NoPE layer requires v_global_0"
            v = v_ref
        else:
            assert self.v_proj is not None
            v_flat = self.v_proj(x, quant_ctx)
            if self.canon_b_v is not None:
                v_flat = self.canon_b_v(v_flat, quant_ctx)
            v = v_flat.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
            if self.use_vr and v_ref is not None:
                assert self.vr_proj is not None
                g_vr = torch.sigmoid(self.vr_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)  # (B, Hkv, T, 1)
                v = (1.0 - g_vr) * v + g_vr * v_ref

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
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate

        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx), (v if self.is_first_of_type else None)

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
        quant_ctx: dict | None = None,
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
            if self.use_vr and v_ref_step is not None:
                assert self.vr_proj is not None
                g_vr = torch.sigmoid(self.vr_proj(x_step, quant_ctx)).transpose(1, 2).unsqueeze(-1)
                v = (1.0 - g_vr) * v + g_vr * v_ref_step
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
# 3. Unified Gate 6M SwiGLU (optional Canon-D) & Transformer Block (Canon-A/C)
# ---------------------------------------------------------------------------

class Gate6MSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, use_canon_d: bool = False, canon_kernel: int = 4):
        super().__init__()
        self.w_gate = Phase3QuantLinear(dim, hidden, tag="mlp")
        self.w_up = Phase3QuantLinear(dim, hidden, tag="mlp")
        self.w_down = Phase3QuantLinear(hidden, dim, tag="mlp")
        self.canon_d: CausalCanonConv1d | None = (
            CausalCanonConv1d(hidden, canon_kernel) if use_canon_d else None
        )

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        h = F.silu(self.w_gate(x, quant_ctx)) * self.w_up(x, quant_ctx)
        if self.canon_d is not None:
            h = self.canon_d(h, quant_ctx)
        return self.w_down(h, quant_ctx)

    def forward_step(
        self,
        x_step: torch.Tensor,
        canon_d_buf: torch.Tensor | None,
        quant_ctx: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = F.silu(self.w_gate(x_step, quant_ctx)) * self.w_up(x_step, quant_ctx)
        new_buf = canon_d_buf
        if self.canon_d is not None:
            assert canon_d_buf is not None
            h, new_buf = self.canon_d.forward_step(h, canon_d_buf, quant_ctx)
        return self.w_down(h, quant_ctx), new_buf


class Gate6MBlock(nn.Module):
    def __init__(self, cfg: Gate6MConfig, layer_idx: int, is_first_of_type: bool, is_global: bool):
        super().__init__()
        bcfg = cfg.base
        self.layer_idx = layer_idx
        self.is_global = is_global
        self.is_first_of_type = is_first_of_type
        use_rope, window, use_gate = _layer_attn_spec(bcfg, layer_idx)

        self.norm1 = RMSNorm(bcfg.dim)
        self.norm2 = RMSNorm(bcfg.dim)
        self.attn = Gate6MGQA(
            cfg,
            layer_idx=layer_idx,
            use_rope=use_rope,
            window_size=window,
            use_attn_gate=use_gate,
            is_first_of_type=is_first_of_type,
            is_global=is_global,
        )
        self.mlp = Gate6MSwiGLU(
            bcfg.dim,
            bcfg.mlp_hidden,
            use_canon_d=cfg.use_canon_abcd,
            canon_kernel=cfg.canon_kernel,
        )

        if cfg.use_canon_abcd:
            self.canon_a: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.dim, cfg.canon_kernel)
            self.canon_c: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.dim, cfg.canon_kernel)
        else:
            self.canon_a = None
            self.canon_c = None

        if bcfg.use_direct_ag:
            self.direct_ag: nn.Parameter | None = nn.Parameter(torch.zeros(6, bcfg.dim))
        else:
            self.direct_ag = None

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
        quant_ctx: dict | None,
        v_ref: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.direct_ag is None:
            h1 = self.norm1(x)
            if self.canon_a is not None:
                h1 = self.canon_a(h1, quant_ctx)
            a_out, v_first = self.attn(h1, cos, sin, quant_ctx, v_ref=v_ref)
            x = x + a_out
            h2 = self.norm2(x)
            if self.canon_c is not None:
                h2 = self.canon_c(h2, quant_ctx)
            x = x + self.mlp(h2, quant_ctx)
            return x, v_first

        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        if self.canon_a is not None:
            h1 = self.canon_a(h1, quant_ctx)
        a_out, v_first = self.attn(h1, cos, sin, quant_ctx, v_ref=v_ref)
        x = x + (1.0 + g1) * a_out

        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        if self.canon_c is not None:
            h2 = self.canon_c(h2, quant_ctx)
        x = x + (1.0 + g2) * self.mlp(h2, quant_ctx)
        return x, v_first

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict | None = None,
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


# ---------------------------------------------------------------------------
# 4. Clean-Room Soft-MTP Head (arXiv:2610.38331) — +0 Extra Vocab Parameters
# ---------------------------------------------------------------------------

class SoftMTPHead(nn.Module):
    """Lightweight shared-vocab 1-layer Soft-MTP head (arXiv:2610.38331).

    Computes `h_t^{(2)} = MTP_Block(RMSNorm(h_t) + RMSNorm(e_in))` and shares the
    backbone's tied `tok_emb.weight` as `lm_head` (+0 extra vocab parameters!).
    - Training: straight-through soft routing blending target `Emb(x_{t+1})` and soft
      expected embedding `p_1 @ E` by detached target probability, with normalized
      inverse-entropy confidence weighting (`lambda_mtp = 0.25`) so unpredictable tokens
      don't inject noisy `t+2` gradients into the primary `t+1` trunk!
    - Speculative Inference: blends `Emb(argmax(p_1))` and `p_1 @ E` by `max(p_1)`
      (ZERO peek at ground-truth `x_{t+1}`!), matching the training soft distribution!
    """

    def __init__(self, dim: int, hidden: int = 1024):
        super().__init__()
        self.norm_h = RMSNorm(dim)
        self.norm_e = RMSNorm(dim)
        self.mlp = Gate6MSwiGLU(dim, hidden, use_canon_d=False)
        self.out_norm = RMSNorm(dim)

    def forward_from_emb(
        self,
        h_t: torch.Tensor,
        e_in: torch.Tensor,
        emb_w: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        z = self.norm_h(h_t) + self.norm_e(e_in)
        h2 = self.out_norm(z + self.mlp(z, quant_ctx))
        if quant_ctx is not None and quant_ctx.get("mode") == "w4a8":
            h2 = quantize_a8_per_token(h2)
        return F.linear(h2, emb_w)

    def compute_soft_mtp_loss(
        self,
        h_trunk: torch.Tensor,      # (B, T, D) post-final_norm hidden states
        logits_1: torch.Tensor,     # (B, T, V) primary next-token logits
        targets_t1: torch.Tensor,   # (B, T) targets x_{1..T}
        emb_w: torch.Tensor,        # (V, D) tied token embedding / lm_head
        quant_ctx: dict | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute clean-room Soft-MTP auxiliary loss predicting `x_{t+2}` for `t=0..T-2`."""
        V = logits_1.shape[-1]
        h_t = h_trunk[:, :-1, :]               # (B, T-1, D)
        lg1 = logits_1[:, :-1, :]              # (B, T-1, V)
        y_t1 = targets_t1[:, :-1]              # (B, T-1) = x_{t+1}
        y_t2 = targets_t1[:, 1:]               # (B, T-1) = x_{t+2}

        p1 = F.softmax(lg1.float(), dim=-1)    # (B, T-1, V)
        e_soft = torch.matmul(p1.to(emb_w.dtype), emb_w)       # (B, T-1, D)
        e_hard = F.embedding(y_t1, emb_w)                      # (B, T-1, D)

        # Straight-through soft routing: forward blends hard & soft by detached p_1(x_{t+1});
        # backward flows smoothly through e_soft (KL-recovered soft routing gradient)!
        p_true = p1.gather(-1, y_t1.unsqueeze(-1)).detach().to(emb_w.dtype)
        e_fwd = p_true * e_hard + (1.0 - p_true) * e_soft
        e_in = e_fwd.detach() + (e_soft - e_soft.detach())

        logits_2 = self.forward_from_emb(h_t, e_in, emb_w, quant_ctx)
        ce_2 = F.cross_entropy(
            logits_2.float().reshape(-1, V),
            y_t2.reshape(-1),
            reduction="none",
        ).reshape(y_t2.shape)

        # Inverse-entropy confidence weight (mean-normalized to 1.0 so effective scale = lambda_mtp)
        ent = -(p1 * torch.log(p1.clamp(min=1e-8))).sum(dim=-1).detach()
        conf = (1.0 - ent / math.log(float(V))).clamp(min=0.1, max=1.0)
        w_t = conf / conf.mean().clamp(min=1e-6)
        loss_mtp = (w_t * ce_2).mean()

        return loss_mtp, {
            "mtp_ce_raw": float(ce_2.mean().item()),
            "mtp_mean_p_true": float(p_true.mean().item()),
        }

    @torch.no_grad()
    def predict_second_token(
        self,
        h_t: torch.Tensor,
        logits_1: torch.Tensor,
        emb_w: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Speculative 2nd-token prediction WITHOUT seeing ground-truth `x_{t+1}`!"""
        p1 = F.softmax(logits_1.float(), dim=-1)
        p_max, d1 = p1.max(dim=-1)
        e_soft = torch.matmul(p1.to(emb_w.dtype), emb_w)
        e_draft = F.embedding(d1, emb_w)
        w_m = p_max.unsqueeze(-1).to(emb_w.dtype)
        e_infer = w_m * e_draft + (1.0 - w_m) * e_soft
        logits_2 = self.forward_from_emb(h_t, e_infer, emb_w, quant_ctx)
        return d1, logits_2


# ---------------------------------------------------------------------------
# 5. Unified Gate 6M Language Model
# ---------------------------------------------------------------------------

class Gate6MLM(nn.Module):
    def __init__(self, cfg: Gate6MConfig):
        super().__init__()
        self.g6_cfg = cfg
        self.cfg = cfg.base
        bcfg = cfg.base

        self.tok_emb = nn.Embedding(bcfg.vocab_size, bcfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Determine first local and first global layer indices cleanly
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
            blocks.append(Gate6MBlock(cfg, i, is_first_of_type=is_first, is_global=is_global))
        self.blocks = nn.ModuleList(blocks)

        if bcfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule3F(bcfg, layer_idx=l) for l in bcfg.engram_layers
            })
        else:
            self.engram_modules = nn.ModuleDict()
        self.final_norm = RMSNorm(bcfg.dim)

        if cfg.use_soft_mtp:
            self.soft_mtp: SoftMTPHead | None = SoftMTPHead(bcfg.dim, hidden=cfg.mtp_hidden)
        else:
            self.soft_mtp = None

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

    def quant_ctx(self, override_mode: str | None = None) -> dict[str, Any]:
        raw = override_mode if override_mode is not None else "none"
        if raw == "none":
            bb_mode, tab_mode = "none", "none"
        elif raw in ("w4a8", "w4a8_ram8"):
            bb_mode, tab_mode = "w4a8", "int8"
        elif raw == "w4a8_all":
            bb_mode, tab_mode = "w4a8", "int4"
        else:
            bb_mode, tab_mode = raw, "none"
        return {
            "mode": bb_mode,
            "engram_table_mode": tab_mode,
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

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
        """Bit-identical per-parameter name-seeded init parity across all Gate 6M arms."""
        resid_scale = 1.0 / math.sqrt(2.0 * self.cfg.layers)
        for name, p in self.named_parameters():
            if ".canon_" in name:
                p.zero_()  # Exact zero-init per Allen-Zhu Canon-ABCD!
                continue
            if name.endswith(".vr_proj.bias"):
                p.fill_(self.g6_cfg.satformer_bias_init)  # -2.0 per spec!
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

    def forward_trunk(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        qctx = self.quant_ctx(quant_override)
        B, T = tokens.shape
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        h = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(T, tokens.device)

        v_local_0: torch.Tensor | None = None
        v_global_0: torch.Tensor | None = None

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                # Pass non-negative tokens cleanly (zero MPS->CPU sync in discrete training!)
                h = self.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=None)
            v_ref = v_global_0 if blk.is_global else v_local_0
            h, v_first = blk(h, cos, sin, qctx, v_ref=v_ref)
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        h, emb_w, qctx = self.forward_trunk(tokens, quant_override=quant_override, engram_enabled=engram_enabled)
        h_head = quantize_a8_per_token(h) if qctx["mode"] == "w4a8" else h
        logits = F.linear(h_head, emb_w)
        if return_hidden:
            return logits, h, emb_w, qctx
        return logits

    def init_decode_state(
        self,
        B: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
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
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        h = F.embedding(tok_step, emb_w)

        cos, sin = self._get_rope(max(pos + 2, self.cfg.seq_len), tok_step.device)
        win = state["tok_window"]
        if win.shape[1] > 1:
            win = torch.cat([win[:, 1:], tok_step], dim=1)
        else:
            win = tok_step.clone()
        state["tok_window"] = win

        v_local_0_step: torch.Tensor | None = None
        v_global_0_step: torch.Tensor | None = None
        first_g_cache = (
            state["layer_caches"][self.first_global_layer]
            if self.first_global_layer is not None
            else None
        )

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                h, new_buf = self.engram_modules[key].forward_step(h, win, state["engram_conv"][key], qctx)
                state["engram_conv"][key] = new_buf
            v_ref_step = v_global_0_step if blk.is_global else v_local_0_step
            h, v_first = blk.forward_step(
                h,
                pos,
                cos,
                sin,
                state["layer_caches"][l],
                qctx,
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
# 6. Exact KV-Cache Byte Accounting, Causality/Parity & Real CPU 1T/4T Benchmark
# ---------------------------------------------------------------------------

def compute_gate6m_accounting(
    cfg: Gate6MConfig,
    seq_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
) -> dict[str, Any]:
    """Exact KV-cache + recurrent/conv state bytes (FP16) across T=512..8192."""
    b = cfg.base
    D, L, H, Hkv, Dh = b.dim, b.layers, b.heads, b.kv_heads, b.head_dim
    n_global = len(b.global_layers) if b.arch == "hybrid_swa_nope" else L
    n_local = L - n_global

    # Global K tensors = n_global; Global V tensors = 1 if SVFormer else n_global!
    n_global_k = n_global
    n_global_v = 1 if (cfg.use_svformer_kv and n_global > 0) else n_global

    # Canon-ABCD constant O(1) k-1=3 ring buffers (FP16)
    if cfg.use_canon_abcd:
        k_m1 = cfg.canon_kernel - 1
        per_layer_ch = D + (H * Dh) + (Hkv * Dh) + (Hkv * Dh) + D + b.mlp_hidden
        canon_buf_bytes = L * k_m1 * per_layer_ch * 2
    else:
        canon_buf_bytes = 0

    eng_state = len(b.engram_layers) * D * (b.engram_conv_kernel - 1) * 2 if b.use_engram else 0

    kv_by_T: dict[str, Any] = {}
    for T in seq_lens:
        global_kv = (n_global_k + n_global_v) * Hkv * T * Dh * 2
        local_kv = n_local * 2 * Hkv * min(T, b.swa_window) * Dh * 2
        tot_b = global_kv + local_kv + eng_state + canon_buf_bytes
        kv_by_T[f"T{T}"] = {
            "global_kv_bytes": int(global_kv),
            "local_kv_bytes": int(local_kv),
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


def measure_live_cache_fp16_bytes(model: Gate6MLM, seq_len: int) -> int:
    """Measure exact allocated FP16-equivalent state bytes from a live `init_decode_state` call!"""
    st = model.init_decode_state(1, max_len=seq_len, device=torch.device("cpu"), dtype=torch.float16)
    tot = 0
    for lc in st["layer_caches"]:
        for key in ("k", "v", "canon_a", "canon_b_q", "canon_b_k", "canon_b_v", "canon_c", "canon_d"):
            t = lc.get(key)
            if isinstance(t, torch.Tensor):
                tot += t.numel() * t.element_size()
    for t in st["engram_conv"].values():
        if isinstance(t, torch.Tensor):
            tot += t.numel() * t.element_size()
    return int(tot)


@torch.no_grad()
def verify_gate6m_causality_and_parity(
    model: Gate6MLM,
    device: torch.device,
    seq_len: int = 128,
    seed: int = 202660,
) -> dict[str, Any]:
    """Verify exact `< 1e-6` (0.0) causal leak AND `< 1e-4` parallel-vs-stepwise decode parity."""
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

    # Exact single-step decode parity across seq_len > W=64!
    x1 = x[:1]
    st = model.init_decode_state(1, max_len=seq_len + 8, device=device, dtype=torch.float32)
    step_out = []
    for t in range(seq_len):
        step_out.append(model.forward_decode_step(x1[:, t : t + 1], st))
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
def benchmark_gate6m_cpu_decode(
    model: Gate6MLM,
    context_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
    thread_counts: tuple[int, ...] = (1, 4),
    decode_steps: int = 12,
    warmup_steps: int = 3,
    repeats: int = 3,
) -> dict[str, Any]:
    """Real single-thread (1T) & 4-thread (4T) CPU B=1 decode latency at T=512..8192."""
    orig_threads = torch.get_num_threads()
    m_cpu = model.to("cpu").eval()
    V = m_cpu.cfg.vocab_size
    g = torch.Generator(device="cpu").manual_seed(202661)
    out: dict[str, Any] = {}

    try:
        for n_th in thread_counts:
            torch.set_num_threads(n_th)
            th_res: dict[str, Any] = {}
            for ctx in context_lens:
                st = m_cpu.init_decode_state(1, max_len=ctx + warmup_steps + decode_steps + 8, device=torch.device("cpu"), dtype=torch.float32)
                for l, blk in enumerate(m_cpu.blocks):
                    lc = st["layer_caches"][l]
                    fill_n = min(ctx, int(lc["cap"]))
                    lc["k"][:, :, :fill_n, :].normal_(0.0, 0.2)
                    if lc["v"] is not None:
                        lc["v"][:, :, :fill_n, :].normal_(0.0, 0.2)
                    lc["len"] = fill_n
                st["pos"] = ctx

                tok_seq = torch.randint(1, V, (1, warmup_steps + decode_steps), generator=g)
                for i in range(warmup_steps):
                    _ = m_cpu.forward_decode_step(tok_seq[:, i : i + 1], st)

                ms_runs: list[float] = []
                for _ in range(repeats):
                    st["pos"] = ctx + warmup_steps
                    for l, blk in enumerate(m_cpu.blocks):
                        if blk.is_global:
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
