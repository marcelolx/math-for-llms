"""Phase 5.5 — Gate 5V Track 5V.1 Models:
  1. `5v_champ_g6_swa`     : Locked `28.65M` `champ_g6` (`2:1 Local-SWA64-RoPE + Global-NoPE
                             + all-layer g6 + folded direct_ag + 131k×32 Engram`)
  2. `5v_champ_g6_swa_hkv` : `5v_champ_g6_swa` + Clean-Room `HorizonKV` (MIT) Zero-Drop 1-Slot
                             Value-Moment Residual on all Local-SWA64 layers (`0` extra weight
                             params, `+1` virtual KV slot = `O(1)` memory, exact parallel = streaming!)
  3. `5v_champ_g6_cyfa`    : Clean-Room `CyFA` (`arXiv:2609.36259v2`, MIT) drop-in replacement
                             for all Local-SWA64 layers (`2:1 CyFA (m=127, δ_t stop-grad) + Global-NoPE
                             + all-layer g6 + direct_ag + 131k×32 Engram`), pure PyTorch/MPS
                             Fourier-diagonalized chunkwise parallel scan + exact step-by-step recurrence!

Mathematical Guarantees (verified pre-flight & in read-only CPU audit):
  - Exact `0.0` causal leak on BOTH `HorizonKVGQA` and `CyFAMixer` (future token perturbation
    produces exact `0.0` diff at every position `t`).
  - Exact recurrent step-by-step vs parallel forward parity (`max_abs_diff < 1e-4` on both
    `HorizonKVGQA` and `CyFAMixer`, including past `W=64` wrap and `m=127` cyclic shift!).
  - Exact `W4-all` PTQ compatibility through `Phase3QuantLinear` & `quant_ctx`.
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
from math_for_llms.phase3.models_3a import Phase3QuantLinear, Phase3SwiGLU
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FConfig,
    Phase3FGQA,
    Phase3FLM,
)


@dataclass
class Gate5VTrack1Config:
    base: Phase3FConfig
    # Local mixer variant for non-global layers: "swa" | "swa_hkv" | "cyfa"
    local_mixer: str = "swa"
    # CyFA hyperparameters (arXiv:2609.36259v2, MIT)
    cyfa_slots: int = 127          # m = 127 cyclic relative-age KV slots (prime)
    cyfa_modes: int = 24           # F = 24 non-negative Fourier modes (f=0..23 -> 47 real comps, <= SWA64!)
    cyfa_chunk_size: int = 64      # Chunkwise parallel scan block size (8 chunks @ T=512, zero CUDA/Triton!)
    cyfa_delta_stopgrad: bool = True  # Paper's exact stability fix: δ_t = σ(W_δ sg(x_t) + b_δ)
    cyfa_init_decay: float = 0.015    # Gentle per-shift damping α_f so old slots decay before wraparound


def _apply_rope_single_pos(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Apply RoPE rotation `(c, s)` of shape broadcastable to `(..., half)` onto `x (..., d)`."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


def _apply_inv_rope_seq(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply exact inverse RoPE `RoPE(-t)` to `x (B, H, T, d)` given `cos, sin (T, d/2)`."""
    half = x.shape[-1] // 2
    c = cos[None, None, :, :].to(x.dtype)
    s = sin[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c + x2 * s, x2 * c - x1 * s], dim=-1)


# ---------------------------------------------------------------------------
# 1. Clean-Room `HorizonKV` (MIT) Zero-Drop 1-Slot Value-Moment Residual on Local-SWA64
# ---------------------------------------------------------------------------

class HorizonKVGQA(Phase3FGQA):
    """Local-SWA64-RoPE GQA + `HorizonKV` Zero-Drop 1-Slot Value-Moment Residual.

    Every token evicted outside the `W=64` sliding window (`j <= t - W`) is folded into ONE
    single virtual KV slot `(k_res, v_res)` with ZERO extra weight parameters (`0` extra params)
    and exact `O(1)` extra cache state (`+1` KV slot per KV head, `+1.56%` vs SWA64):
      - Per-token salience weight `w_j = exp(clamp(||k_j||_2 / sqrt(d_h) - 1.0, -4.0, 4.0))`
      - Running value-moment mean: `v_res[t] = (sum_{j<=t-W} w_j v_j) / (sum_{j<=t-W} w_j)`
      - Horizon-aligned key: `S_k[t] = RoPE(t-W) sum_{j<=t-W} w_j RoPE(-j) k_j`,
        `k_res[t] = (S_k[t] / S_w[t]) / rms(S_k[t] / S_w[t])`
        In streaming decode this obeys the exact O(1) recurrence:
        `S_k[t] = RoPE(+1) S_k[t-1] + w_{t-W} k_{t-W}` (zero extra ring buffer needed!).
      - Parallel forward uses O(T * W) unfolded local windows + 1 horizon slot (exact softmax over
        `W + 1 = 65` slots, ZERO `O(T^2)` memory, exact `< 1e-5` parity with streaming `forward_step`!).
    """

    def __init__(
        self,
        cfg: Phase3FConfig,
        use_rope: bool = True,
        window_size: int = 64,
        use_attn_gate: bool = False,
    ):
        super().__init__(cfg, use_rope=use_rope, window_size=window_size, use_attn_gate=use_attn_gate)
        assert self.window_size > 0, "HorizonKVGQA is for Local-SWA layers (window_size > 0)"
        self.inv_sqrt_hd = 1.0 / math.sqrt(float(self.head_dim))

    def _evict_weight(self, k: torch.Tensor) -> torch.Tensor:
        """Strictly positive, RoPE-invariant salience weight `w_j` from normed key `k (..., d)` -> `(..., 1)`."""
        kn = k.float().norm(dim=-1, keepdim=True) * self.inv_sqrt_hd
        return torch.exp((kn - 1.0).clamp(-4.0, 4.0))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        W = self.window_size
        H = self.heads
        Hkv = self.kv_heads
        G = self.groups
        Dh = self.head_dim
        dev = x.device
        dtype = x.dtype

        q = self.q_proj(x, quant_ctx).view(B, T, H, Dh).transpose(1, 2)       # (B, H, T, Dh)
        k = self.k_proj(x, quant_ctx).view(B, T, Hkv, Dh).transpose(1, 2)     # (B, Hkv, T, Dh)
        v = self.v_proj(x, quant_ctx).view(B, T, Hkv, Dh).transpose(1, 2)     # (B, Hkv, T, Dh)

        cos_t = cos[:T]
        sin_t = sin[:T]
        if self.use_rope:
            q = apply_rope(q, cos_t, sin_t)
            k = apply_rope(k, cos_t, sin_t)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # If sequence fits entirely inside the local window, no tokens are ever evicted!
        if T <= W:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(G > 1))
            if self.g_proj is not None:
                gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
                out = out * gate
            return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, H * Dh), quant_ctx)

        # 1. Exact HorizonKV 1-slot evicted prefix summary (j <= t - W) via O(T) FP32 prefix sums!
        w_tok = self._evict_weight(k)  # (B, Hkv, T, 1) fp32
        k_unrot = _apply_inv_rope_seq(k.float(), cos_t, sin_t) if self.use_rope else k.float()
        v_f = v.float()

        sw_cum = torch.cumsum(w_tok, dim=2)          # (B, Hkv, T, 1)
        sk_cum = torch.cumsum(w_tok * k_unrot, dim=2)  # (B, Hkv, T, Dh)
        sv_cum = torch.cumsum(w_tok * v_f, dim=2)      # (B, Hkv, T, Dh)

        # Shift right by W: for position t >= W, evicted summary is cum[t - W]
        n_ev = T - W
        sw_ev = sw_cum[:, :, :n_ev, :]
        sk_ev = sk_cum[:, :, :n_ev, :] / sw_ev.clamp(min=1e-6)
        sv_ev = sv_cum[:, :, :n_ev, :] / sw_ev.clamp(min=1e-6)

        if self.use_rope:
            # Rotate k_bar to exact horizon boundary position `t - W` (idx 0..T-W-1)!
            sk_ev = apply_rope(sk_ev, cos_t[:n_ev], sin_t[:n_ev])
        # Unit-RMS normalize horizon key to match in-window QK-RMSNorm scale
        sk_ev = sk_ev * torch.rsqrt(sk_ev.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        k_res = torch.zeros((B, Hkv, T, Dh), device=dev, dtype=dtype)
        v_res = torch.zeros((B, Hkv, T, Dh), device=dev, dtype=dtype)
        k_res[:, :, W:, :] = sk_ev.to(dtype)
        v_res[:, :, W:, :] = sv_ev.to(dtype)

        # 2. Exact O(T * (W + 1)) sliding-window + 1-slot residual attention (zero T^2 memory!)
        # Pad left by (W - 1) zeros so unfold(dim=2, size=W, step=1) aligns window [t-W+1 .. t] at index t!
        k_pad = F.pad(k, (0, 0, W - 1, 0))  # (B, Hkv, T + W - 1, Dh)
        v_pad = F.pad(v, (0, 0, W - 1, 0))
        # unfold -> (B, Hkv, T, Dh, W) -> permute -> (B, Hkv, T, W, Dh)
        k_win = k_pad.unfold(2, W, 1).permute(0, 1, 2, 4, 3)
        v_win = v_pad.unfold(2, W, 1).permute(0, 1, 2, 4, 3)

        # Append the 1 HorizonKV residual slot -> (B, Hkv, T, W + 1, Dh)
        k_all = torch.cat([k_win, k_res.unsqueeze(3)], dim=3)
        v_all = torch.cat([v_win, v_res.unsqueeze(3)], dim=3)

        # Mask out left-padded invalid slots for t < W - 1 AND the horizon slot for t < W
        t_idx = torch.arange(T, device=dev).unsqueeze(1)             # (T, 1)
        w_off = torch.arange(W, device=dev).unsqueeze(0)             # (1, W) -> pos = t - (W - 1 - w_off)
        win_valid = (t_idx - (W - 1 - w_off)) >= 0                   # (T, W)
        res_valid = (t_idx >= W)                                     # (T, 1)
        valid_mask = torch.cat([win_valid, res_valid], dim=1)        # (T, W + 1)

        # GQA grouped dot product via contiguous matmul (much faster than einsum on MPS!)
        # q_t: (B, Hkv, T, G, Dh), k_all: (B, Hkv, T, W+1, Dh) -> scores: (B, Hkv, T, G, W+1)
        q_t = q.view(B, Hkv, G, T, Dh).transpose(2, 3)
        scores = torch.matmul(q_t.float(), k_all.float().transpose(-1, -2)) * self.inv_sqrt_hd
        scores = scores.masked_fill(~valid_mask.view(1, 1, T, 1, W + 1), float("-inf"))
        attn = F.softmax(scores, dim=-1).to(dtype)
        out_t = torch.matmul(attn, v_all)                           # (B, Hkv, T, G, Dh)
        out = out_t.transpose(2, 3).reshape(B, H, T, Dh)

        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, T, H * Dh)
        return self.o_proj(out, quant_ctx)

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        base_c = super().init_cache(B, max_len, device, dtype)
        base_c["hkv_sk"] = torch.zeros(B, self.kv_heads, 1, self.head_dim, device=device, dtype=torch.float32)
        base_c["hkv_sv"] = torch.zeros(B, self.kv_heads, 1, self.head_dim, device=device, dtype=torch.float32)
        base_c["hkv_sw"] = torch.zeros(B, self.kv_heads, 1, 1, device=device, dtype=torch.float32)
        base_c["hkv_has_evicted"] = False
        return base_c

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        """Exact single-token causal step with O(1) HorizonKV 1-slot residual update!"""
        B = x_step.shape[0]
        H = self.heads
        Hkv = self.kv_heads
        G = self.groups
        Dh = self.head_dim
        dtype = x_step.dtype

        q = self.q_proj(x_step, quant_ctx).view(B, 1, H, Dh).transpose(1, 2)
        k = self.k_proj(x_step, quant_ctx).view(B, 1, Hkv, Dh).transpose(1, 2)
        v = self.v_proj(x_step, quant_ctx).view(B, 1, Hkv, Dh).transpose(1, 2)

        if self.use_rope:
            c = cos[pos : pos + 1][None, None, :, :]
            s = sin[pos : pos + 1][None, None, :, :]
            q = _apply_rope_single_pos(q, c, s)
            k = _apply_rope_single_pos(k, c, s)
        q = self.q_norm(q)
        k = self.k_norm(k)

        k_buf: torch.Tensor = cache["k"]
        v_buf: torch.Tensor = cache["v"]
        cap: int = int(cache["cap"])
        cur_len: int = int(cache["len"])

        slot = pos % cap
        if cur_len >= cap:
            # Token at `slot` is being evicted right now (its position was `pos - W`)!
            k_ev = k_buf[:, :, slot : slot + 1, :].float()
            v_ev = v_buf[:, :, slot : slot + 1, :].float()
            w_ev = self._evict_weight(k_ev)  # (B, Hkv, 1, 1)

            sk: torch.Tensor = cache["hkv_sk"]
            sv: torch.Tensor = cache["hkv_sv"]
            sw: torch.Tensor = cache["hkv_sw"]
            if cache["hkv_has_evicted"] and self.use_rope:
                # Exact incremental RoPE(+1) step brings previous S_k from pos-W-1 to pos-W!
                c1 = cos[1:2][None, None, :, :].float()
                s1 = sin[1:2][None, None, :, :].float()
                sk = _apply_rope_single_pos(sk, c1, s1)
            sk = sk + w_ev * k_ev
            sv = sv + w_ev * v_ev
            sw = sw + w_ev
            cache["hkv_sk"] = sk
            cache["hkv_sv"] = sv
            cache["hkv_sw"] = sw
            cache["hkv_has_evicted"] = True

        k_buf[:, :, slot : slot + 1, :] = k
        v_buf[:, :, slot : slot + 1, :] = v
        new_len = min(cap, cur_len + 1)
        cache["len"] = new_len

        k_use = k_buf[:, :, :new_len, :]
        v_use = v_buf[:, :, :new_len, :]
        if cache["hkv_has_evicted"]:
            sw = cache["hkv_sw"].clamp(min=1e-6)
            k_bar = cache["hkv_sk"] / sw
            k_bar = k_bar * torch.rsqrt(k_bar.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            v_bar = cache["hkv_sv"] / sw
            k_use = torch.cat([k_use, k_bar.to(dtype)], dim=2)
            v_use = torch.cat([v_use, v_bar.to(dtype)], dim=2)

        out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=False, enable_gqa=(G > 1))
        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x_step, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, 1, H * Dh)
        return self.o_proj(out, quant_ctx)


# ---------------------------------------------------------------------------
# 2. Clean-Room `CyFA` (arXiv:2609.36259v2, MIT) — Pure PyTorch/MPS Fourier-Diagonalized Mixer
# ---------------------------------------------------------------------------

class CyFAMixer(nn.Module):
    """Clean-room `CyFA` (`arXiv:2609.36259v2`, MIT) — Cyclic Fractional-Shift Attention.

    Implements relative-age fractional cyclic shifts over `m = 127` KV slots, diagonalized
    into `F` Fourier modes (`f = 0..F-1`, `ω_f = 2π f / m`) with:
      1. Exact stability fix: `δ_t = σ(W_δ sg(x_t) + b_δ)` stopping gradients through `x_t`
         into the shift gate (`x_t.detach()`), preventing shift-path instability!
      2. Paired real/imag complex-scalar recurrence per KV head & mode:
         `a_{t,f} = exp(-(α_f + i ω_f) δ_t)`
         `S^{(K)}_{t,f} = a_{t,f} S^{(K)}_{t-1,f} + k_t`
         `S^{(V)}_{t,f} = a_{t,f} S^{(V)}_{t-1,f} + v_t`
         `S^{(1)}_{t,f} = a_{t,f} S^{(1)}_{t-1,f} + 1`  (exact slot occupancy mass)
      3. Pure PyTorch/MPS chunkwise parallel scan (`chunk_size = 64`) in float32 real arithmetic
         (ZERO CUDA/Triton, ZERO complex64 MPS fallback!) matching step-by-step `forward_step`
         to `< 1e-5`!
      4. Fast Fourier-domain token-wise softmax readout over all `m = 127` cyclic slots:
         `z_{t,f} = q_t^T S^{(K)}_{t,f}` -> Fejér-windowed IDFT to `m = 127` slots ->
         occupancy-normalized logits `ℓ_t[u]` with `log(max(μ_t[u], 1e-5))` empty-slot masking ->
         softmax `p_t[u]` -> DFT of `p_t[u] / (μ_t[u] + ε)` -> readout from `S^{(V)}_{t,f}`!
    """

    def __init__(
        self,
        cfg: Phase3FConfig,
        m_slots: int = 127,
        n_modes: int = 32,
        chunk_size: int = 64,
        delta_stopgrad: bool = True,
        init_decay: float = 0.015,
        use_attn_gate: bool = True,
    ):
        super().__init__()
        self.dim = cfg.dim
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.groups = cfg.heads // cfg.kv_heads
        self.m_slots = int(m_slots)
        self.n_modes = int(n_modes)
        self.chunk_size = int(chunk_size)
        self.delta_stopgrad = bool(delta_stopgrad)
        self.use_attn_gate = bool(use_attn_gate)
        self.inv_sqrt_hd = 1.0 / math.sqrt(float(self.head_dim))

        # Exact same Q/K/V/O/G projection footprint as Phase3FGQA!
        self.q_proj = Phase3QuantLinear(cfg.dim, cfg.heads * cfg.head_dim, tag="attn")
        self.k_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.v_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.o_proj = Phase3QuantLinear(cfg.heads * cfg.head_dim, cfg.dim, tag="attn")
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)

        if use_attn_gate:
            self.g_proj = Phase3QuantLinear(cfg.dim, cfg.heads, bias=True, tag="attn_gate")
        else:
            self.g_proj = None

        # Learned fractional shift gate: δ_t = σ(W_δ sg(x_t) + b_δ) per KV head (tiny: dim * kv_heads!)
        self.delta_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads, bias=True, tag="cyfa_delta")
        # Per-KV-head log-decay α_h > 0 (gentle damping before m=127 wraparound: exp(-α * 127) ≈ 0.15)
        init_raw = math.log(math.expm1(max(init_decay, 1e-4)))
        self.log_decay = nn.Parameter(torch.full((cfg.kv_heads, 1), init_raw, dtype=torch.float32))

        # Precompute Fourier frequencies ω_f = 2π f / m and non-negative Fejér IDFT/DFT matrices
        f_idx = torch.arange(self.n_modes, dtype=torch.float32)          # (F,)
        omega = 2.0 * math.pi * f_idx / float(self.m_slots)              # (F,)
        u_idx = torch.arange(self.m_slots, dtype=torch.float32)          # (m,)
        angles = torch.outer(f_idx, u_idx) * (2.0 * math.pi / float(self.m_slots))  # (F, m)

        # Real-signal DFT multiplicity weights: c_0 = 1, c_f = 2 for f >= 1
        mult = torch.full((self.n_modes,), 2.0, dtype=torch.float32)
        mult[0] = 1.0
        # Fejér spectral window w_f = (1 - f / F) guarantees strictly non-negative kernel K(u) >= 0
        # everywhere on the cyclic ring (zero Gibbs ringing -> strictly positive slot occupancy μ_t[u]!)
        fejer = 1.0 - f_idx / float(self.n_modes)
        idft_w = (mult * fejer / float(self.m_slots)).unsqueeze(1)       # (F, 1)

        # IDFT(S)[u] = sum_f idft_w[f] * (cos(θ_{f,u}) S_re[f] - sin(θ_{f,u}) S_im[f])
        # Wait: Re(e^{i θ} (S_re + i S_im)) = cos(θ) S_re - sin(θ) S_im
        self.register_buffer("omega", omega, persistent=False)                         # (F,)
        self.register_buffer("idft_cos", idft_w * torch.cos(angles), persistent=False) # (F, m)
        self.register_buffer("idft_sin", -idft_w * torch.sin(angles), persistent=False) # (F, m)
        # Forward DFT for value readout: sum_u p_bar[u] * IDFT(S_V)[u]
        # = sum_f (sum_u p_bar[u] * idft_cos[f,u]) S_V_re[f] + (sum_u p_bar[u] * idft_sin[f,u]) S_V_im[f]
        # Exact transpose of (idft_cos, idft_sin)!
        self.register_buffer("dft_cos_t", (idft_w * torch.cos(angles)).T.contiguous(), persistent=False)  # (m, F)
        self.register_buffer("dft_sin_t", (-idft_w * torch.sin(angles)).T.contiguous(), persistent=False) # (m, F)

    def _compute_delta_and_alpha(self, x: torch.Tensor, quant_ctx: dict | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta (B, Hkv, T), alpha (1, Hkv, 1))` with exact stop-gradient on `x` into `δ_t`."""
        x_in = x.detach() if self.delta_stopgrad else x
        # Range (0.05, 1.05): fractional cyclic shift per token; bias=0 -> σ(0)=0.5 -> ~250-token horizon!
        delta = torch.sigmoid(self.delta_proj(x_in, quant_ctx)).transpose(1, 2).float()  # (B, Hkv, T)
        alpha = F.softplus(self.log_decay).clamp(1e-4, 0.25).view(1, self.kv_heads, 1)    # (1, Hkv, 1)
        return delta, alpha

    def _chunkwise_fourier_scan(
        self,
        delta: torch.Tensor,     # (B, Hkv, T) fp32
        alpha: torch.Tensor,     # (1, Hkv, 1) fp32
        kv1: torch.Tensor,       # (B, Hkv, T, D_pack) fp32  where D_pack = 2*Dh + 1 (K, V, 1)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact chunkwise parallel complex-scalar recurrence `S_t = exp(-(α + iω)δ_t) S_{t-1} + x_t`.

        Returns `(S_re, S_im)` each of shape `(B, Hkv, T, F, D_pack)` in float32.
        Zero CUDA/Triton, zero complex64 MPS fallback — pure float32 batched matmuls!
        """
        B, Hkv, T, Dp = kv1.shape
        Fm = self.n_modes
        C = self.chunk_size
        dev = kv1.device
        omega = self.omega  # (F,)

        # Pad T to multiple of C cleanly
        pad_t = (C - (T % C)) % C
        if pad_t > 0:
            delta_p = F.pad(delta, (0, pad_t), value=0.0)
            kv1_p = F.pad(kv1, (0, 0, 0, pad_t), value=0.0)
        else:
            delta_p = delta
            kv1_p = kv1
        T_p = delta_p.shape[2]
        n_chunks = T_p // C

        # Reshape into chunks: (B, Hkv, n_chunks, C)
        d_chk = delta_p.view(B, Hkv, n_chunks, C)
        x_chk = kv1_p.view(B, Hkv, n_chunks, C, Dp)

        # Cumulative shift within each chunk: phi[τ] = sum_{j=0}^{τ} δ_j
        phi_chk = torch.cumsum(d_chk, dim=-1)  # (B, Hkv, n_chunks, C)
        # Pairwise shift diff ΔΦ[τ, s] = phi[τ] - phi[s] for s <= τ
        dphi = phi_chk.unsqueeze(-1) - phi_chk.unsqueeze(-2)  # (B, Hkv, n_chunks, C, C)
        tril = torch.tril(torch.ones((C, C), device=dev, dtype=torch.bool))
        dphi_safe = dphi.masked_fill(~tril, 0.0)

        # Decay matrix (independent of mode f): exp(-α ΔΦ) * tril  -> (B, Hkv, n_chunks, C, C)
        dec = torch.exp(-alpha.view(1, Hkv, 1, 1, 1) * dphi_safe) * tril.to(torch.float32)

        # Mode-dependent phase rotations: (B, Hkv, n_chunks, F, C, C)
        ang = dphi_safe.unsqueeze(3) * omega.view(1, 1, 1, Fm, 1, 1)
        m_re = dec.unsqueeze(3) * torch.cos(ang)
        m_im = -dec.unsqueeze(3) * torch.sin(ang)

        # Intra-chunk parallel matmul: (B, Hkv, n_chunks, F, C, C) @ (B, Hkv, n_chunks, 1, C, Dp)
        x_exp = x_chk.unsqueeze(3)
        intra_re = torch.matmul(m_re, x_exp)  # (B, Hkv, n_chunks, F, C, Dp)
        intra_im = torch.matmul(m_im, x_exp)

        if n_chunks == 1:
            s_re = intra_re.squeeze(2).permute(0, 1, 3, 2, 4)  # (B, Hkv, C, F, Dp)
            s_im = intra_im.squeeze(2).permute(0, 1, 3, 2, 4)
            return s_re[:, :, :T], s_im[:, :, :T]

        # Inter-chunk state propagation (tiny loop of n_chunks = T/64 <= 32 steps!)
        # Decay/phase from start of chunk c to each τ in chunk c is phi_chk[:, :, c, τ] (already includes δ_0!)
        out_re_list: list[torch.Tensor] = []
        out_im_list: list[torch.Tensor] = []
        st_re = torch.zeros((B, Hkv, Fm, Dp), device=dev, dtype=torch.float32)
        st_im = torch.zeros((B, Hkv, Fm, Dp), device=dev, dtype=torch.float32)

        for c in range(n_chunks):
            phi_c = phi_chk[:, :, c, :]  # (B, Hkv, C)
            dec_c = torch.exp(-alpha.view(1, Hkv, 1) * phi_c).unsqueeze(2)          # (B, Hkv, 1, C)
            ang_c = phi_c.unsqueeze(2) * omega.view(1, 1, Fm, 1)                    # (B, Hkv, F, C)
            p_re = (dec_c * torch.cos(ang_c)).unsqueeze(-1)                         # (B, Hkv, F, C, 1)
            p_im = (-dec_c * torch.sin(ang_c)).unsqueeze(-1)

            # Rotate previous chunk state into all C positions of chunk c
            # (p_re + i p_im) * (st_re + i st_im)
            st_r_exp = st_re.unsqueeze(3)  # (B, Hkv, F, 1, Dp)
            st_i_exp = st_im.unsqueeze(3)
            cur_re = intra_re[:, :, c] + (p_re * st_r_exp - p_im * st_i_exp)        # (B, Hkv, F, C, Dp)
            cur_im = intra_im[:, :, c] + (p_re * st_i_exp + p_im * st_r_exp)

            out_re_list.append(cur_re)
            out_im_list.append(cur_im)
            st_re = cur_re[:, :, :, -1, :]
            st_im = cur_im[:, :, :, -1, :]

        # Concat chunks: (B, Hkv, n_chunks, F, C, Dp) -> (B, Hkv, T_p, F, Dp)
        s_re = torch.stack(out_re_list, dim=2).permute(0, 1, 2, 4, 3, 5).reshape(B, Hkv, T_p, Fm, Dp)
        s_im = torch.stack(out_im_list, dim=2).permute(0, 1, 2, 4, 3, 5).reshape(B, Hkv, T_p, Fm, Dp)
        return s_re[:, :, :T], s_im[:, :, :T]

    def _fourier_softmax_readout(
        self,
        q_t: torch.Tensor,    # (B, Hkv, T, G, Dh) fp32
        s_re: torch.Tensor,   # (B, Hkv, T, F, 2*Dh + 1) fp32
        s_im: torch.Tensor,   # (B, Hkv, T, F, 2*Dh + 1) fp32
    ) -> torch.Tensor:
        """Exact Fourier-domain softmax readout over `m = 127` cyclic slots -> `(B, Hkv, T, G, Dh)`."""
        Dh = self.head_dim
        sk_re, sv_re, s1_re = s_re[..., :Dh], s_re[..., Dh : 2 * Dh], s_re[..., 2 * Dh]
        sk_im, sv_im, s1_im = s_im[..., :Dh], s_im[..., Dh : 2 * Dh], s_im[..., 2 * Dh]

        # 1. Exact slot occupancy mass μ_t[u] >= 0 via Fejér IDFT: (B, Hkv, T, m)
        mu = torch.matmul(s1_re, self.idft_cos) + torch.matmul(s1_im, self.idft_sin)
        mu_pos = mu.clamp(min=0.0)
        inv_mu = 1.0 / (mu_pos + 1e-4)
        log_mu = torch.log(mu_pos.clamp(min=1e-5))  # Masks unoccupied cyclic slots cleanly!

        # 2. Fourier-domain query-key inner product via contiguous matmul: (B, Hkv, T, G, Dh) @ (B, Hkv, T, Dh, F) -> (B, Hkv, T, G, F)
        z_re = torch.matmul(q_t, sk_re.transpose(-1, -2))
        z_im = torch.matmul(q_t, sk_im.transpose(-1, -2))

        # 3. IDFT to m=127 slot logits -> occupancy-normalized softmax!
        qk_slots = torch.matmul(z_re, self.idft_cos) + torch.matmul(z_im, self.idft_sin)  # (B, Hkv, T, G, m)
        logits = qk_slots * (self.inv_sqrt_hd * inv_mu.unsqueeze(3)) + log_mu.unsqueeze(3)
        p = F.softmax(logits, dim=-1)                                                      # (B, Hkv, T, G, m)

        # 4. Fold occupancy normalization into weights -> DFT -> contiguous matmul readout from S^{(V)}!
        p_bar = p * inv_mu.unsqueeze(3)                                                    # (B, Hkv, T, G, m)
        pf_re = torch.matmul(p_bar, self.dft_cos_t)                                        # (B, Hkv, T, G, F)
        pf_im = torch.matmul(p_bar, self.dft_sin_t)

        out_t = torch.matmul(pf_re, sv_re) + torch.matmul(pf_im, sv_im)                    # (B, Hkv, T, G, Dh)
        return out_t

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
    ) -> torch.Tensor:
        del cos, sin  # CyFA encodes relative age directly via cyclic fractional shifts!
        B, T, _ = x.shape
        H, Hkv, G, Dh = self.heads, self.kv_heads, self.groups, self.head_dim
        dtype = x.dtype

        q = self.q_norm(self.q_proj(x, quant_ctx).view(B, T, H, Dh).transpose(1, 2))       # (B, H, T, Dh)
        k = self.k_norm(self.k_proj(x, quant_ctx).view(B, T, Hkv, Dh).transpose(1, 2))     # (B, Hkv, T, Dh)
        v = self.v_proj(x, quant_ctx).view(B, T, Hkv, Dh).transpose(1, 2)                  # (B, Hkv, T, Dh)

        delta, alpha = self._compute_delta_and_alpha(x, quant_ctx)
        ones = torch.ones((B, Hkv, T, 1), device=x.device, dtype=torch.float32)
        kv1 = torch.cat([k.float(), v.float(), ones], dim=-1)                              # (B, Hkv, T, 2*Dh+1)

        s_re, s_im = self._chunkwise_fourier_scan(delta, alpha, kv1)
        q_t = q.view(B, Hkv, G, T, Dh).transpose(2, 3).float()
        out_t = self._fourier_softmax_readout(q_t, s_re, s_im)
        out = out_t.transpose(2, 3).reshape(B, H, T, Dh).to(dtype)

        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, T, H * Dh)
        return self.o_proj(out, quant_ctx)

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        del max_len, dtype  # Strictly O(1) recurrent state independent of sequence length T!
        Dp = 2 * self.head_dim + 1
        return {
            "s_re": torch.zeros(B, self.kv_heads, self.n_modes, Dp, device=device, dtype=torch.float32),
            "s_im": torch.zeros(B, self.kv_heads, self.n_modes, Dp, device=device, dtype=torch.float32),
            "len": 0,
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        """Exact O(1)-state single-token recurrent CyFA step (`< 1e-5` parity with parallel scan!)."""
        del pos, cos, sin
        B = x_step.shape[0]
        H, Hkv, G, Dh = self.heads, self.kv_heads, self.groups, self.head_dim
        dtype = x_step.dtype

        q = self.q_norm(self.q_proj(x_step, quant_ctx).view(B, 1, H, Dh).transpose(1, 2))
        k = self.k_norm(self.k_proj(x_step, quant_ctx).view(B, 1, Hkv, Dh).transpose(1, 2))
        v = self.v_proj(x_step, quant_ctx).view(B, 1, Hkv, Dh).transpose(1, 2)

        delta, alpha = self._compute_delta_and_alpha(x_step, quant_ctx)  # delta: (B, Hkv, 1)
        d = delta.unsqueeze(-1)                                           # (B, Hkv, 1, 1)
        dec = torch.exp(-alpha.unsqueeze(-1) * d)                         # (B, Hkv, 1, 1)
        ang = delta * self.omega.view(1, 1, self.n_modes)                 # (B, Hkv, F)
        a_re = (dec.squeeze(-1) * torch.cos(ang)).unsqueeze(-1)           # (B, Hkv, F, 1)
        a_im = (-dec.squeeze(-1) * torch.sin(ang)).unsqueeze(-1)

        ones = torch.ones((B, Hkv, 1, 1), device=x_step.device, dtype=torch.float32)
        kv1 = torch.cat([k.float(), v.float(), ones], dim=-1)             # (B, Hkv, 1, 2*Dh+1)

        st_re: torch.Tensor = cache["s_re"]
        st_im: torch.Tensor = cache["s_im"]
        new_re = (a_re * st_re - a_im * st_im) + kv1
        new_im = (a_re * st_im + a_im * st_re)
        cache["s_re"] = new_re
        cache["s_im"] = new_im
        cache["len"] = int(cache["len"]) + 1

        out_t = self._fourier_softmax_readout(
            q.view(B, Hkv, G, 1, Dh).transpose(2, 3).float(),
            new_re.unsqueeze(2),
            new_im.unsqueeze(2),
        )
        out = out_t.transpose(2, 3).reshape(B, H, 1, Dh).to(dtype)

        if self.g_proj is not None:
            gate = torch.sigmoid(self.g_proj(x_step, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, 1, H * Dh)
        return self.o_proj(out, quant_ctx)


# ---------------------------------------------------------------------------
# 3. Unified Gate 5V Block & LM (`swa` | `swa_hkv` | `cyfa` on Local Layers + Global-NoPE)
# ---------------------------------------------------------------------------

class Gate5VBlock(nn.Module):
    """Exact `Phase3FBlock` generalized to swap Local-SWA64 with `HorizonKVGQA` or `CyFAMixer`."""

    def __init__(self, cfg: Gate5VTrack1Config, layer_idx: int):
        super().__init__()
        bcfg = cfg.base
        self.layer_idx = layer_idx
        self.is_global = (bcfg.arch == "dense") or (layer_idx in bcfg.global_layers)
        self.local_mixer = "global" if self.is_global else cfg.local_mixer

        use_gate = (bcfg.attn_gate_mode == "all") or (bcfg.attn_gate_mode == "global" and self.is_global)
        self.norm1 = RMSNorm(bcfg.dim)
        self.norm2 = RMSNorm(bcfg.dim)

        if self.is_global:
            use_rope = (bcfg.arch == "dense")
            self.attn: nn.Module = Phase3FGQA(bcfg, use_rope=use_rope, window_size=0, use_attn_gate=use_gate)
        elif cfg.local_mixer == "swa":
            self.attn = Phase3FGQA(bcfg, use_rope=True, window_size=bcfg.swa_window, use_attn_gate=use_gate)
        elif cfg.local_mixer == "swa_hkv":
            self.attn = HorizonKVGQA(bcfg, use_rope=True, window_size=bcfg.swa_window, use_attn_gate=use_gate)
        elif cfg.local_mixer == "cyfa":
            self.attn = CyFAMixer(
                bcfg,
                m_slots=cfg.cyfa_slots,
                n_modes=cfg.cyfa_modes,
                chunk_size=cfg.cyfa_chunk_size,
                delta_stopgrad=cfg.cyfa_delta_stopgrad,
                init_decay=cfg.cyfa_init_decay,
                use_attn_gate=use_gate,
            )
        else:
            raise ValueError(f"Unknown local_mixer: {cfg.local_mixer}")

        self.mlp = Phase3SwiGLU(bcfg.dim, bcfg.mlp_hidden)
        if bcfg.use_direct_ag:
            self.direct_ag = nn.Parameter(torch.zeros(6, bcfg.dim))
        else:
            self.direct_ag = None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        if self.direct_ag is None:
            x = x + self.attn(self.norm1(x), cos, sin, quant_ctx)
            x = x + self.mlp(self.norm2(x), quant_ctx)
            return x
        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        x = x + (1.0 + g1) * self.attn(self.norm1(x) * (1.0 + sc1) + sh1, cos, sin, quant_ctx)
        x = x + (1.0 + g2) * self.mlp(self.norm2(x) * (1.0 + sc2) + sh2, quant_ctx)
        return x

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            x_step = x_step + self.attn.forward_step(self.norm1(x_step), pos, cos, sin, cache, quant_ctx)
            x_step = x_step + self.mlp(self.norm2(x_step), quant_ctx)
            return x_step
        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        x_step = x_step + (1.0 + g1) * self.attn.forward_step(
            self.norm1(x_step) * (1.0 + sc1) + sh1, pos, cos, sin, cache, quant_ctx
        )
        x_step = x_step + (1.0 + g2) * self.mlp(self.norm2(x_step) * (1.0 + sc2) + sh2, quant_ctx)
        return x_step


class Gate5VLM(nn.Module):
    """Gate 5V Track 5V.1 Language Model supporting `swa`, `swa_hkv`, and `cyfa` local mixers."""

    def __init__(self, cfg: Gate5VTrack1Config):
        super().__init__()
        self.t1_cfg = cfg
        self.cfg = cfg.base  # Compatibility with Phase3FLM helpers!
        bcfg = cfg.base
        self.tok_emb = nn.Embedding(bcfg.vocab_size, bcfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([Gate5VBlock(cfg, i) for i in range(bcfg.layers)])
        if bcfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule3F(bcfg, layer_idx=l) for l in bcfg.engram_layers
            })
        else:
            self.engram_modules = nn.ModuleDict()
        self.final_norm = RMSNorm(bcfg.dim)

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

    def quant_ctx(self, override_mode: str | None = None) -> dict:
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

    def active_param_count(self) -> int:
        table_params = sum(
            p.numel() for n, p in self.named_parameters() if "engram_modules." in n and ".tables." in n
        )
        return self.param_count() - table_params

    @torch.no_grad()
    def init_weights_name_seeded(self, seed: int) -> None:
        """Bit-identical per-parameter name-seeded init parity with `init_model_3f_name_seeded`."""
        resid_scale = 1.0 / math.sqrt(2.0 * self.cfg.layers)
        for name, p in self.named_parameters():
            if name.endswith(".log_decay"):
                init_raw = math.log(math.expm1(max(self.t1_cfg.cyfa_init_decay, 1e-4)))
                p.fill_(init_raw)
                continue
            if name.endswith(".delta_proj.bias"):
                p.zero_()  # sigmoid(0) = 0.5 initial shift -> ~254-token effective cyclic span!
                continue
            if name.endswith(".delta_proj.weight"):
                digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
                s = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
                g = torch.Generator(device="cpu").manual_seed(s)
                p.copy_(torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=g).to(p.device, p.dtype))
                continue
            if name.endswith(".scale") or "direct_ag" in name or "conv_weight" in name or "gate_bias" in name or name.endswith(".g_proj.bias"):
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

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override)
        B, T = tokens.shape
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        h = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(T, tokens.device)
        cmask = tokens < 0

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                h = self.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=cmask)
            h = blk(h, cos, sin, qctx)

        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    def init_decode_state(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, Any]:
        max_order = max(self.cfg.engram_orders) if self.cfg.use_engram else 1
        engram_conv = {}
        for key, em in self.engram_modules.items():
            if em.conv_kernel > 1:
                engram_conv[key] = torch.zeros(B, self.cfg.dim, em.conv_kernel - 1, device=device, dtype=dtype)
            else:
                engram_conv[key] = None
        return {
            "layer_caches": [blk.attn.init_cache(B, max_len, device, dtype) for blk in self.blocks],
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
    ) -> torch.Tensor:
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

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                h, new_buf = self.engram_modules[key].forward_step(h, win, state["engram_conv"][key], qctx)
                state["engram_conv"][key] = new_buf
            h = blk.forward_step(h, pos, cos, sin, state["layer_caches"][l], qctx)

        state["pos"] = pos + 1
        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)


# ---------------------------------------------------------------------------
# 4. Exact FLOP, KV/State Byte Accounting & Verification Helpers
# ---------------------------------------------------------------------------

def compute_gate5v_accounting(cfg: Gate5VTrack1Config, seq_lens: tuple[int, ...] = (512, 2048, 4096, 8192)) -> dict[str, Any]:
    """Exact active/total params, forward MACs/tok (T=512), and FP16 KV/state bytes at T=512..8192."""
    b = cfg.base
    D, L, H, Hkv, Dh, M, V = b.dim, b.layers, b.heads, b.kv_heads, b.head_dim, b.mlp_hidden, b.vocab_size
    n_global = len(b.global_layers) if b.arch == "hybrid_swa_nope" else L
    n_local = L - n_global

    # Dense linear MACs/tok per layer (QKV + O + g_proj + SwiGLU)
    qkv_o_macs = D * (H * Dh + 2 * Hkv * Dh) + (H * Dh) * D
    gate_macs = D * H if b.attn_gate_mode == "all" else 0
    mlp_macs = 3 * D * M
    delta_macs = (D * Hkv) if cfg.local_mixer == "cyfa" else 0

    T_tr = b.seq_len
    # Attention / mixer MACs per token at training seq_len T_tr
    global_attn_macs = 2 * H * Dh * (T_tr / 2.0)  # Causal average length = T/2
    if cfg.local_mixer == "swa":
        local_mixer_macs = 2 * H * Dh * min(b.swa_window, T_tr / 2.0)
    elif cfg.local_mixer == "swa_hkv":
        local_mixer_macs = 2 * H * Dh * (min(b.swa_window, T_tr / 2.0) + 1.0)
    elif cfg.local_mixer == "cyfa":
        # Chunkwise scan (2 * F * C/2 * (2*Dh+1) * Hkv) + Fourier readout (2*H*F*Dh + 4*H*F*m)
        Fm = cfg.cyfa_modes
        C = cfg.cyfa_chunk_size
        scan_macs = Hkv * Fm * C * (2 * Dh + 1)
        read_macs = 2 * H * Fm * Dh + 4 * H * Fm * cfg.cyfa_slots + 2 * Hkv * Fm * cfg.cyfa_slots
        local_mixer_macs = scan_macs + read_macs
    else:
        raise ValueError(cfg.local_mixer)

    engram_macs = 0.0
    if b.use_engram:
        d_e = len(b.engram_orders) * b.engram_heads * b.engram_table_dim
        engram_macs = len(b.engram_layers) * (2 * d_e * D + D * b.engram_conv_kernel)

    lm_head_macs = D * V
    bb_fwd_macs = (
        n_global * (qkv_o_macs + gate_macs + mlp_macs + global_attn_macs)
        + n_local * (qkv_o_macs + gate_macs + mlp_macs + delta_macs + local_mixer_macs)
        + engram_macs
    )
    total_fwd_macs = bb_fwd_macs + lm_head_macs

    kv_bytes_by_T: dict[str, Any] = {}
    for T in seq_lens:
        global_kv = n_global * 2 * Hkv * T * Dh * 2  # FP16 K+V
        if cfg.local_mixer == "swa":
            local_kv = n_local * 2 * Hkv * min(T, b.swa_window) * Dh * 2
        elif cfg.local_mixer == "swa_hkv":
            # W=64 window + 1 virtual residual slot (K, V) + 1 scalar weight
            local_kv = n_local * (2 * Hkv * (min(T, b.swa_window) + 1) * Dh * 2 + Hkv * 4)
        elif cfg.local_mixer == "cyfa":
            # Complex Fourier state (re + im) of F modes for (K, V, 1) stored in FP16-equiv
            # Exact: 2 (re/im) * Hkv * F * (2*Dh + 1) * 2 B (FP16)
            local_kv = n_local * 2 * Hkv * cfg.cyfa_modes * (2 * Dh + 1) * 2
        else:
            local_kv = 0
        # Engram conv buffer (negligible: 2 * D * 3 * 2B = 6 KiB)
        eng_state = len(b.engram_layers) * D * (b.engram_conv_kernel - 1) * 2 if b.use_engram else 0
        tot_b = global_kv + local_kv + eng_state
        kv_bytes_by_T[f"T{T}"] = {
            "global_kv_bytes": int(global_kv),
            "local_state_bytes": int(local_kv),
            "engram_conv_bytes": int(eng_state),
            "total_fp16_bytes": int(tot_b),
            "total_fp16_mib": round(tot_b / 1048576.0, 4),
        }

    return {
        "local_mixer": cfg.local_mixer,
        "n_global_layers": n_global,
        "n_local_layers": n_local,
        "backbone_fwd_macs_per_tok_T512": round(float(bb_fwd_macs), 1),
        "total_fwd_macs_per_tok_T512": round(float(total_fwd_macs), 1),
        "kv_state_by_T": kv_bytes_by_T,
    }


@torch.no_grad()
def verify_gate5v_causality_and_parity(
    model: Gate5VLM,
    device: torch.device,
    seq_len: int = 160,
    seed: int = 202691,
) -> dict[str, Any]:
    """Verify exact `0.0` causal leak AND `< 1e-4` parallel-vs-recurrent step-by-step parity!

    Uses `seq_len = 160` (> `W = 64` and > `m = 127`!) so BOTH SWA eviction / HorizonKV
    residual accumulation AND multi-chunk CyFA cyclic shifts are thoroughly stressed!
    """
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = model.cfg.vocab_size
    x = torch.randint(1, V, (2, seq_len), generator=g).to(device)
    x_mod = x.clone()
    cut = seq_len // 2
    x_mod[:, cut:] = (x_mod[:, cut:] + 37) % (V - 1) + 1

    lg_a = model(x)
    lg_b = model(x_mod)
    causal_leak = float((lg_a[:, :cut] - lg_b[:, :cut]).abs().max().item())

    # Exact step-by-step streaming decode parity on batch=1 across all `seq_len = 160` steps!
    x1 = x[:1]
    st = model.init_decode_state(1, max_len=seq_len + 8, device=device, dtype=torch.float32)
    step_logits = []
    for t in range(seq_len):
        step_logits.append(model.forward_decode_step(x1[:, t : t + 1], st))
    lg_step = torch.cat(step_logits, dim=1)
    parity_max_diff = float((lg_a[:1] - lg_step).abs().max().item())
    parity_mean_diff = float((lg_a[:1] - lg_step).abs().mean().item())

    # Verify stop-grad on CyFA δ_t if CyFA
    cyfa_sg_verified = None
    if model.t1_cfg.local_mixer == "cyfa":
        cyfa_sg_verified = all(
            (not isinstance(blk.attn, CyFAMixer)) or blk.attn.delta_stopgrad
            for blk in model.blocks
        )

    if was_training:
        model.train()
    return {
        "seq_len_tested": seq_len,
        "cut_pos": cut,
        "causal_leak_max_diff": causal_leak,
        "recurrent_vs_parallel_max_diff": round(parity_max_diff, 8),
        "recurrent_vs_parallel_mean_diff": round(parity_mean_diff, 8),
        "cyfa_delta_stopgrad_verified": cyfa_sg_verified,
        "pass": bool(causal_leak == 0.0 and parity_max_diff < 1e-4),
    }


@torch.no_grad()
def benchmark_gate5v_decode(
    model: Gate5VLM,
    device: torch.device,
    context_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
    batch_size: int = 1,
    decode_steps: int = 16,
    warmup_steps: int = 4,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure real steady-state decode latency (`ms/tok`, `tok/s`) at `T = 512, 2048, 4096, 8192`.

    Fast synthetic state-fill places the exact cache at length `context_len` (without waiting
    through 8192 sequential prefill tokens!) and times `decode_steps` genuine `forward_decode_step`
    calls with full device synchronization.
    """
    was_training = model.training
    model.eval()
    results: dict[str, Any] = {}
    V = model.cfg.vocab_size
    g = torch.Generator(device="cpu").manual_seed(202699)

    for ctx in context_lens:
        st = model.init_decode_state(batch_size, max_len=ctx + warmup_steps + decode_steps + 8, device=device, dtype=torch.float32)
        # Fast exact cache fill to length `ctx` so every attention/mixer layer executes at exact context `ctx`!
        for l, blk in enumerate(model.blocks):
            lc = st["layer_caches"][l]
            if isinstance(blk.attn, HorizonKVGQA):
                lc["k"].normal_(0.0, 0.2)
                lc["v"].normal_(0.0, 0.2)
                lc["len"] = lc["cap"]
                lc["hkv_sk"].normal_(0.0, 1.0)
                lc["hkv_sv"].normal_(0.0, 1.0)
                lc["hkv_sw"].fill_(float(max(1, ctx - blk.attn.window_size)))
                lc["hkv_has_evicted"] = (ctx >= blk.attn.window_size)
            elif isinstance(blk.attn, Phase3FGQA):
                fill_n = min(ctx, int(lc["cap"]))
                lc["k"][:, :, :fill_n, :].normal_(0.0, 0.2)
                lc["v"][:, :, :fill_n, :].normal_(0.0, 0.2)
                lc["len"] = fill_n
            elif isinstance(blk.attn, CyFAMixer):
                lc["s_re"].normal_(0.0, 0.2)
                lc["s_im"].normal_(0.0, 0.2)
                lc["len"] = ctx
        st["pos"] = ctx

        tok_seq = torch.randint(1, V, (batch_size, warmup_steps + decode_steps), generator=g).to(device)
        for i in range(warmup_steps):
            _ = model.forward_decode_step(tok_seq[:, i : i + 1], st)
        sync_device(device)

        ms_runs: list[float] = []
        for _ in range(repeats):
            # Reset pos to ctx + warmup_steps cleanly for repeated timing at exact length!
            st["pos"] = ctx + warmup_steps
            for l, blk in enumerate(model.blocks):
                if isinstance(blk.attn, Phase3FGQA) and blk.attn.window_size == 0:
                    st["layer_caches"][l]["len"] = ctx + warmup_steps
            sync_device(device)
            t0 = time.perf_counter()
            for i in range(decode_steps):
                _ = model.forward_decode_step(tok_seq[:, warmup_steps + i : warmup_steps + i + 1], st)
            sync_device(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(decode_steps)
            ms_runs.append(dt_ms)

        med_ms = statistics.median(ms_runs)
        results[f"T{ctx}"] = {
            "batch_size": batch_size,
            "median_ms_per_step": round(med_ms, 3),
            "median_tok_per_s": round((batch_size * 1000.0) / max(med_ms, 1e-6), 1),
            "all_ms": [round(x, 3) for x in ms_runs],
        }
        del st
        if device.type == "mps":
            torch.mps.empty_cache()

    if was_training:
        model.train()
    return results
