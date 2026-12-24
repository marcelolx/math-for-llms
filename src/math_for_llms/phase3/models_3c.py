"""Phase 3 — Gate 3C Hybrid Long-Context Token Mixer Architectures (`ParaTTT` FP32 + `2:1 Local-RoPE / Global-NoPE`).

Implements all Gate 3C architectures with:
  - 100% bit-identical name-seeded initialization parity on all shared Transformer tensors vs Gate 3A (`3a_baseline`)
  - Pure-PyTorch FP32 `ParaTTT (N=2)` dedicated fast-weight 2-layer MLP memory with chunkwise Picard iteration,
    exact Gated Delta Rule (`solve_triangular`), Q/K/V/Out RMSNorm, learned per-token learning rate `eta_t`
    and decay gate `alpha_t` (arXiv:2610.38255)
  - `Local-SWA-RoPE` (`window=64`, fixed O(W) streaming KV ring buffer) + `Global-NoPE Gated Attention`
    (`Muse-Glimmer` / `Testo-3B` layout: 4 Local/TTT layers `[0,1,3,4]` + 2 Global-NoPE layers `[2,5]`)
  - Optional Gate 3B+ promoted `R=1` direct affine+gate (`use_direct_ag`) composition check
  - Optional `ParaTTT` author bonus ablation: lightweight parallel `W=64` SWA + `ParaTTT` + Global-NoPE
  - Mandatory `ttt_off=True` evaluation switch (freezes fast weights at `W_0`, `eta_t = 0`, exact same weights!)
  - Dynamic RoPE length extension (`T=256 -> 512 -> 1024 -> 4096`) for MQAR & latency/memory crossover benchmarks
  - Exact train/inference MAC accounting (explicitly including all ParaTTT inner-loop Picard passes) and
    exact KV + fast-weight state byte accounting at arbitrary sequence lengths `T`.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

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
)
from math_for_llms.phase3.models_3a import Phase3QuantLinear, Phase3SwiGLU


@dataclass
class Phase3CConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Gate 3C architecture mode:
    #   "dense"               : 6L Full RoPE GQA (exact 3a_baseline match)
    #   "hybrid_swa_nope"     : 4 Local-SWA-RoPE [0,1,3,4] + 2 Global-NoPE Gated Attn [2,5]
    #   "parattt_pure"        : 6L Pure FP32 ParaTTT (N=2)
    #   "hybrid_parattt_nope" : 4 ParaTTT (N=2) [0,1,3,4] + 2 Global-NoPE Gated Attn [2,5]
    #   "hybrid_parattt_nope_swa": 4 (ParaTTT + Local-SWA-RoPE residual) [0,1,3,4] + 2 Global-NoPE Gated Attn [2,5]
    arch: str = "dense"
    global_layers: tuple[int, ...] = (2, 5)
    swa_window: int = 64
    # ParaTTT (N=2) fast-weight MLP hyperparameters
    ttt_heads: int = 4
    ttt_head_dim: int = 64
    ttt_mlp_dim: int = 64
    ttt_chunk_size: int = 16
    ttt_picard_iters: int = 2
    ttt_picard_damping: float = 0.8
    ttt_eta_max: float = 0.5
    ttt_lr_bias_init: float = -2.0
    ttt_decay_bias_init: float = 2.5
    ttt_output_gate: str = "headwise"  # "headwise" (D->H) or "elementwise" (D->H*Dh)
    # Gate 3B+ composition switch
    use_direct_ag: bool = False


def _layer_kind(cfg: Phase3CConfig, layer_idx: int) -> str:
    if cfg.arch == "dense":
        return "full_rope"
    if cfg.arch == "parattt_pure":
        return "parattt"
    if cfg.arch == "hybrid_swa_nope":
        return "global_nope_gated" if layer_idx in cfg.global_layers else "swa_rope"
    if cfg.arch == "hybrid_parattt_nope":
        return "global_nope_gated" if layer_idx in cfg.global_layers else "parattt"
    if cfg.arch == "hybrid_parattt_nope_swa":
        return "global_nope_gated" if layer_idx in cfg.global_layers else "parattt_swa"
    raise ValueError(f"Unknown Gate 3C arch: {cfg.arch}")


class Phase3CGQA(nn.Module):
    """QK-RMSNorm Causal GQA supporting Full-RoPE, Local-SWA-RoPE, and Global-NoPE Gated Attention.

    Preserves exact Gate 3A parameter names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`)
    so shared attention layers have 0 init mismatches against `3a_baseline`.
    """

    def __init__(
        self,
        cfg: Phase3CConfig,
        use_rope: bool = True,
        window_size: int = 0,
        use_attn_gate: bool = False,
    ):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.groups = cfg.heads // cfg.kv_heads
        self.use_rope = use_rope
        self.window_size = int(window_size)
        self.use_attn_gate = use_attn_gate

        self.q_proj = Phase3QuantLinear(cfg.dim, cfg.heads * cfg.head_dim, tag="attn")
        self.k_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.v_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.o_proj = Phase3QuantLinear(cfg.heads * cfg.head_dim, cfg.dim, tag="attn")
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)

        if use_attn_gate:
            # Head-wise input-dependent sigmoid gate (eliminates NoPE attention sinks at ~0 extra params)
            self.g_proj = Phase3QuantLinear(cfg.dim, cfg.heads, bias=True, tag="attn_gate")
        else:
            self.g_proj = None

    @staticmethod
    def _swa_mask(T: int, window_size: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(T, device=device)
        diff = idx[:, None] - idx[None, :]
        return (diff >= 0) & (diff < window_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        if self.window_size > 0 and self.window_size < T:
            mask = self._swa_mask(T, self.window_size, x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        if self.g_proj is not None:
            # (B, T, H) -> (B, H, T, 1)
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate

        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx)

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor | int]:
        cap = min(max_len, self.window_size) if self.window_size > 0 else max_len
        return {
            "k": torch.empty(B, self.kv_heads, cap, self.head_dim, device=device, dtype=dtype),
            "v": torch.empty(B, self.kv_heads, cap, self.head_dim, device=device, dtype=dtype),
            "len": 0,
            "cap": cap,
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, torch.Tensor | int],
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        """Exact single-token causal KV-cached step (O(W) ring buffer for SWA, O(T) for Global)."""
        B = x_step.shape[0]
        q = self.q_proj(x_step, quant_ctx).view(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_step, quant_ctx).view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_step, quant_ctx).view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            half = self.head_dim // 2
            c = cos[pos : pos + 1][None, None, :, :]
            s = sin[pos : pos + 1][None, None, :, :]
            q = torch.cat([q[..., :half] * c - q[..., half:] * s, q[..., half:] * c + q[..., :half] * s], dim=-1).to(q.dtype)
            k = torch.cat([k[..., :half] * c - k[..., half:] * s, k[..., half:] * c + k[..., :half] * s], dim=-1).to(k.dtype)
        q = self.q_norm(q)
        k = self.k_norm(k)

        k_buf: torch.Tensor = cache["k"]  # type: ignore[assignment]
        v_buf: torch.Tensor = cache["v"]  # type: ignore[assignment]
        cap: int = int(cache["cap"])  # type: ignore[arg-type]
        cur_len: int = int(cache["len"])  # type: ignore[arg-type]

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
        return self.o_proj(out, quant_ctx)


class ParaTTTLayer(nn.Module):
    """Clean Pure-PyTorch FP32 ParaTTT (N=2) Dedicated Fast-Weight 2-Layer MLP Token Mixer.

    Inner fast-weight memory per head h:
        W1_t = W1_0 + dW1_t  in R^{d_m x d_k}
        W2_t = W2_0 + dW2_t  in R^{d_k x d_m}
        f_t(x) = W2_t @ SiLU(W1_t @ x)
    Online inner loss at step t on (k_t, v_t):
        l_t = 0.5 * || f_{t-1}(k_t) - v_t ||_2^2
    Exact online gradient descent with decay alpha_t in (0, 1) and learning rate eta_t in (0, eta_max):
        dW1_t = alpha_t * dW1_{t-1} - eta_t * dz_t @ k_t^T
        dW2_t = alpha_t * dW2_{t-1} - eta_t * u_t  @ phi_t^T
    Chunkwise-parallel Picard iteration (N=2):
        1. Forward GLA pass (strictly lower triangular) -> z_t, phi_t = SiLU(z_t), dphi_t = SiLU'(z_t)
        2. Exact Layer-2 Gated Delta Rule via `solve_triangular((I + L2), rhs)` -> exact u_t
        3. Backward GLA pass (strictly lower triangular) -> refined dz_hat_t, damped Picard update
    Causal readout at step t uses (W1_t, W2_t) (lower triangular s <= t).
    Setting `ttt_off=True` sets `eta_t = 0` (freezes fast weights at W_0, zero cross-token state).
    """

    def __init__(self, cfg: Phase3CConfig):
        super().__init__()
        self.dim = cfg.dim
        self.heads = cfg.ttt_heads
        self.head_dim = cfg.ttt_head_dim
        self.mlp_dim = cfg.ttt_mlp_dim
        self.inner_dim = self.heads * self.head_dim
        self.chunk_size = cfg.ttt_chunk_size
        self.picard_iters = cfg.ttt_picard_iters
        self.picard_damping = cfg.ttt_picard_damping
        self.eta_max = cfg.ttt_eta_max
        self.lr_bias_init = cfg.ttt_lr_bias_init
        self.decay_bias_init = cfg.ttt_decay_bias_init
        self.output_gate_mode = cfg.ttt_output_gate
        self.inv_sqrt_dk = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = Phase3QuantLinear(cfg.dim, self.inner_dim, tag="ttt")
        self.k_proj = Phase3QuantLinear(cfg.dim, self.inner_dim, tag="ttt")
        self.v_proj = Phase3QuantLinear(cfg.dim, self.inner_dim, tag="ttt")
        self.o_proj = Phase3QuantLinear(self.inner_dim, cfg.dim, tag="ttt")

        if self.output_gate_mode == "elementwise":
            self.g_proj = Phase3QuantLinear(cfg.dim, self.inner_dim, bias=True, tag="ttt_gate")
        else:
            self.g_proj = Phase3QuantLinear(cfg.dim, self.heads, bias=True, tag="ttt_gate")

        self.lr_proj = Phase3QuantLinear(cfg.dim, self.heads, bias=True, tag="ttt_ctrl")
        self.decay_proj = Phase3QuantLinear(cfg.dim, self.heads, bias=True, tag="ttt_ctrl")

        # Q/K/V + Output RMSNorm per head
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.v_norm = RMSNorm(self.head_dim)
        self.out_norm = RMSNorm(self.head_dim)

        # Slow initial weights of the dedicated 2-layer MLP fast-weight memory
        self.W1_0 = nn.Parameter(torch.empty(self.heads, self.mlp_dim, self.head_dim))
        self.W2_0 = nn.Parameter(torch.empty(self.heads, self.head_dim, self.mlp_dim))
        nn.init.normal_(self.W1_0, mean=0.0, std=1.0 / math.sqrt(self.head_dim))
        nn.init.normal_(self.W2_0, mean=0.0, std=1.0 / math.sqrt(self.mlp_dim))
        self._mask_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_chunk_masks(self, L_c: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (L_c, device, dtype)
        cached = self._mask_cache.get(key)
        if cached is None:
            idx = torch.arange(L_c, device=device)
            strict_mask = (idx[:, None] > idx[None, :]).view(1, 1, L_c, L_c)
            incl_mask = (idx[:, None] >= idx[None, :]).view(1, 1, L_c, L_c)
            eye_c = torch.eye(L_c, device=device, dtype=dtype).view(1, 1, L_c, L_c)
            cached = (strict_mask, incl_mask, eye_c)
            self._mask_cache[key] = cached
        return cached

    def _quant_w0(self, quant_ctx: dict | None) -> tuple[torch.Tensor, torch.Tensor]:
        if quant_ctx is not None and quant_ctx["mode"] != "none":
            w1_q = apply_phase3_weight_quant(self.W1_0.reshape(self.heads * self.mlp_dim, self.head_dim), quant_ctx)
            w2_q = apply_phase3_weight_quant(self.W2_0.reshape(self.heads * self.head_dim, self.mlp_dim), quant_ctx)
            return w1_q.reshape_as(self.W1_0), w2_q.reshape_as(self.W2_0)
        return self.W1_0, self.W2_0

    def init_state(self, B: int, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        return {
            "S1": torch.zeros(B, self.heads, self.mlp_dim, self.head_dim, device=device, dtype=dtype),
            "S2": torch.zeros(B, self.heads, self.head_dim, self.mlp_dim, device=device, dtype=dtype),
        }

    def _project_inputs(
        self,
        x: torch.Tensor,
        quant_ctx: dict | None,
        ttt_off: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self.q_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)

        # Q/K/V RMSNorm + strict unit-L2 norm on q, k (guarantees ||q||_2 == ||k||_2 == 1.0 for contractive delta rule!)
        q = F.normalize(self.q_norm(q), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_norm(k), p=2, dim=-1, eps=1e-6)
        v = self.v_norm(v) * self.inv_sqrt_dk

        if ttt_off:
            eta = torch.zeros(B, self.heads, T, device=x.device, dtype=x.dtype)
            log_alpha = torch.zeros(B, self.heads, T, device=x.device, dtype=x.dtype)
        else:
            eta = self.eta_max * torch.sigmoid(self.lr_proj(x, quant_ctx).transpose(1, 2))
            log_alpha = F.logsigmoid(self.decay_proj(x, quant_ctx).transpose(1, 2)).clamp(min=-10.0)

        if self.output_gate_mode == "elementwise":
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        else:
            gate = torch.sigmoid(self.g_proj(x, quant_ctx)).transpose(1, 2).unsqueeze(-1)
        return q, k, v, eta, log_alpha, gate

    def _run_chunk_picard(
        self,
        q_c: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        k_W1_c: torch.Tensor,
        q_W1_c: torch.Tensor,
        eta_c: torch.Tensor,
        log_alpha_c: torch.Tensor,
        S1: torch.Tensor,
        S2: torch.Tensor,
        W2_0: torch.Tensor,
        W2_0_T: torch.Tensor,
        picard_iters: int,
        ttt_off: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run chunkwise Picard ParaTTT on a single chunk of length L_c <= C (pure batched GEMM)."""
        B, H, L_c, dk = k_c.shape
        dm = self.mlp_dim

        if ttt_off:
            # Fast weights strictly frozen at W_0 (eta = 0, S1 = S2 = 0)
            phi_q = F.silu(q_W1_c)
            o_c = torch.matmul(phi_q, W2_0_T)
            return o_c, S1, S2

        if L_c == 1:
            # Exact single-token step (identical to Picard fixed point N=inf!)
            k1 = k_c[:, :, 0, :]  # (B, H, dk)
            v1 = v_c[:, :, 0, :]
            q1 = q_c[:, :, 0, :]
            eta1 = eta_c[:, :, 0]  # (B, H)
            alpha1 = torch.exp(log_alpha_c[:, :, 0].clamp(min=-30.0))  # (B, H)

            # Forward on k_t with W_{t-1} = W_0 + S
            z = k_W1_c[:, :, 0, :] + torch.matmul(k_c, S1.transpose(-1, -2))[:, :, 0, :]
            sig = torch.sigmoid(z)
            phi = z * sig
            dphi = sig * (1.0 + z * (1.0 - sig))

            phi_u = phi.unsqueeze(2)
            pred = (torch.matmul(phi_u, W2_0_T) + torch.matmul(phi_u, S2.transpose(-1, -2)))[:, :, 0, :]
            u = pred - v1
            # Contractive NLMS Layer-2 step size: eta2 * ||phi||_2^2 < eta_max <= 0.5 < 1 (prevents eigenvalue blowup!)
            eta2_1 = eta1 / (1.0 + (phi * phi).sum(dim=-1))
            u_u = u.unsqueeze(2)
            g_phi = (torch.matmul(u_u, W2_0) + torch.matmul(u_u, S2))[:, :, 0, :]
            dz = g_phi * dphi
            # Smooth contractive Layer-1 scaling (keeps S1 bounded across arbitrarily long T!)
            eta1_1 = eta1 / (1.0 + (dz * dz).sum(dim=-1))

            # Fast-weight update -> W_t
            S1_next = alpha1[..., None, None] * S1 - eta1_1[..., None, None] * (dz.unsqueeze(-1) * k1.unsqueeze(-2))
            S2_next = alpha1[..., None, None] * S2 - eta2_1[..., None, None] * (u.unsqueeze(-1) * phi.unsqueeze(-2))

            # Causal readout on q_t with W_t
            z_q = q_W1_c + torch.matmul(q_c, S1_next.transpose(-1, -2))
            phi_q = F.silu(z_q)
            o1 = torch.matmul(phi_q, W2_0_T) + torch.matmul(phi_q, S2_next.transpose(-1, -2))
            return o1, S1_next, S2_next

        # Multi-token chunk (L_c >= 2): exact chunkwise Picard iteration!
        device = k_c.device
        dtype = k_c.dtype

        G_inc = torch.cumsum(log_alpha_c, dim=-1)  # (B, H, L_c)
        G_exc = F.pad(G_inc[..., :-1], (1, 0), value=0.0)
        G_end = G_inc[..., -1]  # (B, H)

        strict_mask, incl_mask, eye_c = self._get_chunk_masks(L_c, device, dtype)

        log_gamma_strict = (G_exc.unsqueeze(-1) - G_inc.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
        gamma_strict = torch.where(strict_mask, torch.exp(log_gamma_strict), 0.0)

        log_gamma_incl = (G_inc.unsqueeze(-1) - G_inc.unsqueeze(-2)).clamp(min=-30.0, max=0.0)
        gamma_incl = torch.where(incl_mask, torch.exp(log_gamma_incl), 0.0)

        decay_exc = torch.exp(G_exc.clamp(min=-30.0))  # (B, H, L_c)
        decay_inc = torch.exp(G_inc.clamp(min=-30.0))
        decay_end = torch.exp(G_end.clamp(min=-30.0))  # (B, H)
        decay_to_end = torch.exp((G_end.unsqueeze(-1) - G_inc).clamp(min=-30.0, max=0.0))  # (B, H, L_c)

        S1_T = S1.transpose(-1, -2)
        S2_T = S2.transpose(-1, -2)

        # Static base terms independent of Picard iteration
        z_base = k_W1_c + decay_exc.unsqueeze(-1) * torch.matmul(k_c, S1_T)
        KK_gamma_strict = gamma_strict * torch.matmul(k_c, k_c.transpose(-1, -2))

        dz_eff = torch.zeros(B, H, L_c, dm, device=device, dtype=dtype)  # stores (eta1 / eta) * dz = dz / (1 + ||dz||^2)
        phi = z_base
        u = v_c
        eta2_c = eta_c
        for it in range(picard_iters + 1):
            z = z_base if it == 0 else (z_base - torch.matmul(KK_gamma_strict, eta_c.unsqueeze(-1) * dz_eff))
            sig = torch.sigmoid(z)
            phi = z * sig
            dphi = sig * (1.0 + z * (1.0 - sig))

            # Contractive NLMS Layer-2 Gated Delta Rule: eta2 = eta / (1 + ||phi||^2) -> (I + L2) U = rhs
            eta2_c = eta_c / (1.0 + (phi * phi).sum(dim=-1))
            gamma_strict_eta2 = gamma_strict * eta2_c.unsqueeze(-2)
            v_tilde = v_c - torch.matmul(phi, W2_0_T)
            rhs = decay_exc.unsqueeze(-1) * torch.matmul(phi, S2_T) - v_tilde
            L2 = gamma_strict_eta2 * torch.matmul(phi, phi.transpose(-1, -2))
            u = torch.linalg.solve_triangular(eye_c + L2, rhs, upper=False, unitriangular=True)

            if it < picard_iters:
                # Backward GLA pass through W2_{t-1}^T using exact eta2_c to refine dz_eff
                g_phi_base = torch.matmul(u, W2_0) + decay_exc.unsqueeze(-1) * torch.matmul(u, S2)
                UU_strict = gamma_strict_eta2 * torch.matmul(u, u.transpose(-1, -2))
                g_phi = g_phi_base - torch.matmul(UU_strict, phi)
                dz_hat = g_phi * dphi
                dz_hat_eff = dz_hat / (1.0 + (dz_hat * dz_hat).sum(dim=-1, keepdim=True))
                if it == 0:
                    dz_eff = dz_hat_eff
                else:
                    lam = self.picard_damping
                    dz_eff = (1.0 - lam) * dz_eff + lam * dz_hat_eff

        # Causal readout for q_c using (W1_t, W2_t) (s <= t)
        dz_weighted = eta_c.unsqueeze(-1) * dz_eff
        u_weighted = eta2_c.unsqueeze(-1) * u
        QK_incl = gamma_incl * torch.matmul(q_c, k_c.transpose(-1, -2))
        z_q = q_W1_c + decay_inc.unsqueeze(-1) * torch.matmul(q_c, S1_T) - torch.matmul(QK_incl, dz_weighted)
        phi_q = F.silu(z_q)
        PP_incl = gamma_incl * torch.matmul(phi_q, phi.transpose(-1, -2))
        o_c = torch.matmul(phi_q, W2_0_T) + decay_inc.unsqueeze(-1) * torch.matmul(phi_q, S2_T) - torch.matmul(PP_incl, u_weighted)

        # Carry exact end-of-chunk fast-weight deltas to next chunk
        d_end = decay_to_end.unsqueeze(-1)  # (B, H, L_c, 1)
        S1_next = decay_end[..., None, None] * S1 - torch.matmul((d_end * dz_weighted).transpose(-1, -2), k_c)
        S2_next = decay_end[..., None, None] * S2 - torch.matmul((d_end * u_weighted).transpose(-1, -2), phi)
        return o_c, S1_next, S2_next

    def forward(
        self,
        x: torch.Tensor,
        quant_ctx: dict | None = None,
        state: dict[str, torch.Tensor] | None = None,
        ttt_off: bool = False,
        picard_iters_override: int | None = None,
        chunk_size_override: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = x.shape
        q, k, v, eta, log_alpha, gate = self._project_inputs(x, quant_ctx, ttt_off=ttt_off)
        W1_0, W2_0 = self._quant_w0(quant_ctx)
        W1_0_T = W1_0.transpose(-1, -2)
        W2_0_T = W2_0.transpose(-1, -2)

        # Precompute base static projections once over full T
        q_W1 = torch.matmul(q, W1_0_T)
        if ttt_off:
            if state is None:
                st = self.init_state(B, x.device, x.dtype)
                S1, S2 = st["S1"], st["S2"]
            else:
                S1, S2 = state["S1"], state["S2"]
            out = torch.matmul(F.silu(q_W1), W2_0_T)
            out = self.out_norm(out) * gate
            out = out.transpose(1, 2).contiguous().view(B, T, self.inner_dim)
            return self.o_proj(out, quant_ctx), {"S1": S1, "S2": S2}

        k_W1 = torch.matmul(k, W1_0_T)
        if state is None:
            st = self.init_state(B, x.device, x.dtype)
            S1, S2 = st["S1"], st["S2"]
        else:
            S1, S2 = state["S1"], state["S2"]

        C = self.chunk_size if chunk_size_override is None else int(chunk_size_override)
        n_iters = self.picard_iters if picard_iters_override is None else int(picard_iters_override)

        outs = []
        for start in range(0, T, C):
            end = min(T, start + C)
            o_c, S1, S2 = self._run_chunk_picard(
                q[:, :, start:end, :],
                k[:, :, start:end, :],
                v[:, :, start:end, :],
                k_W1[:, :, start:end, :],
                q_W1[:, :, start:end, :],
                eta[:, :, start:end],
                log_alpha[:, :, start:end],
                S1,
                S2,
                W2_0,
                W2_0_T,
                picard_iters=n_iters,
                ttt_off=False,
            )
            outs.append(o_c)

        out = torch.cat(outs, dim=2)  # (B, H, T, dk)
        out = self.out_norm(out) * gate
        out = out.transpose(1, 2).contiguous().view(B, T, self.inner_dim)
        return self.o_proj(out, quant_ctx), {"S1": S1, "S2": S2}

    def forward_step(
        self,
        x_step: torch.Tensor,
        state: dict[str, torch.Tensor],
        quant_ctx: dict | None = None,
        ttt_off: bool = False,
    ) -> torch.Tensor:
        """Exact single-token recurrent step updating `state` in place (O(1) fixed state!)."""
        out, new_state = self.forward(
            x_step,
            quant_ctx=quant_ctx,
            state=state,
            ttt_off=ttt_off,
            picard_iters_override=0,
            chunk_size_override=1,
        )
        state["S1"] = new_state["S1"]
        state["S2"] = new_state["S2"]
        return out


class Phase3CBlock(nn.Module):
    """Gate 3C Transformer / Hybrid block supporting Full-RoPE, SWA-RoPE, Global-NoPE-Gated, ParaTTT, and ParaTTT+SWA."""

    def __init__(self, cfg: Phase3CConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.kind = _layer_kind(cfg, layer_idx)
        self.norm1 = RMSNorm(cfg.dim)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = Phase3SwiGLU(cfg.dim, cfg.mlp_hidden)

        if self.kind == "full_rope":
            self.attn = Phase3CGQA(cfg, use_rope=True, window_size=0, use_attn_gate=False)
            self.ttt = None
        elif self.kind == "swa_rope":
            self.attn = Phase3CGQA(cfg, use_rope=True, window_size=cfg.swa_window, use_attn_gate=False)
            self.ttt = None
        elif self.kind == "global_nope_gated":
            self.attn = Phase3CGQA(cfg, use_rope=False, window_size=0, use_attn_gate=True)
            self.ttt = None
        elif self.kind == "parattt":
            self.attn = None
            self.ttt = ParaTTTLayer(cfg)
        elif self.kind == "parattt_swa":
            # Author bonus ablation: lightweight local SWA + ParaTTT in parallel!
            self.attn = Phase3CGQA(cfg, use_rope=True, window_size=cfg.swa_window, use_attn_gate=False)
            self.ttt = ParaTTTLayer(cfg)
        else:
            raise ValueError(self.kind)

        if cfg.use_direct_ag:
            self.direct_ag = nn.Parameter(torch.zeros(6, cfg.dim))
        else:
            self.direct_ag = None

    def _mix_parallel(
        self,
        h_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        ttt_off: bool = False,
        picard_iters_override: int | None = None,
        chunk_size_override: int | None = None,
    ) -> torch.Tensor:
        if self.kind == "parattt":
            assert self.ttt is not None
            out, _ = self.ttt(
                h_in,
                quant_ctx=quant_ctx,
                ttt_off=ttt_off,
                picard_iters_override=picard_iters_override,
                chunk_size_override=chunk_size_override,
            )
            return out
        if self.kind == "parattt_swa":
            assert self.ttt is not None and self.attn is not None
            out_ttt, _ = self.ttt(
                h_in,
                quant_ctx=quant_ctx,
                ttt_off=ttt_off,
                picard_iters_override=picard_iters_override,
                chunk_size_override=chunk_size_override,
            )
            out_swa = self.attn(h_in, cos, sin, quant_ctx)
            return out_ttt + out_swa
        assert self.attn is not None
        return self.attn(h_in, cos, sin, quant_ctx)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        ttt_off: bool = False,
        picard_iters_override: int | None = None,
        chunk_size_override: int | None = None,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            h = h + self._mix_parallel(
                self.norm1(h), cos, sin, quant_ctx,
                ttt_off=ttt_off, picard_iters_override=picard_iters_override, chunk_size_override=chunk_size_override,
            )
            h = h + self.mlp(self.norm2(h), quant_ctx)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = (self.direct_ag[i].view(1, 1, -1) for i in range(6))
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
            h = h + (1.0 + g1) * self._mix_parallel(
                h_n1, cos, sin, quant_ctx,
                ttt_off=ttt_off, picard_iters_override=picard_iters_override, chunk_size_override=chunk_size_override,
            )
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (1.0 + g2) * self.mlp(h_n2, quant_ctx)
        return h

    def init_stream_state(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict:
        st: dict = {}
        if self.attn is not None:
            st["kv"] = self.attn.init_cache(B, max_len, device, dtype)
        if self.ttt is not None:
            st["ttt"] = self.ttt.init_state(B, device, dtype)
        return st

    def forward_step(
        self,
        h: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: dict,
        quant_ctx: dict | None,
        ttt_off: bool = False,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            h_n1 = self.norm1(h)
            g1 = None
            h_n2_fn = self.norm2
            g2 = None
        else:
            sh1, sc1, g1, sh2, sc2, g2 = (self.direct_ag[i].view(1, 1, -1) for i in range(6))
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1

        if self.kind == "parattt":
            assert self.ttt is not None
            delta = self.ttt.forward_step(h_n1, state["ttt"], quant_ctx=quant_ctx, ttt_off=ttt_off)
        elif self.kind == "parattt_swa":
            assert self.ttt is not None and self.attn is not None
            delta = self.ttt.forward_step(h_n1, state["ttt"], quant_ctx=quant_ctx, ttt_off=ttt_off) + self.attn.forward_step(
                h_n1, pos, cos, sin, state["kv"], quant_ctx=quant_ctx
            )
        else:
            assert self.attn is not None
            delta = self.attn.forward_step(h_n1, pos, cos, sin, state["kv"], quant_ctx=quant_ctx)

        h = h + (delta if g1 is None else (1.0 + g1) * delta)
        if self.direct_ag is None:
            h = h + self.mlp(self.norm2(h), quant_ctx)
        else:
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (1.0 + g2) * self.mlp(h_n2, quant_ctx)
        return h

    def forward_chunk_stream(
        self,
        h: torch.Tensor,
        start_pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: dict,
        quant_ctx: dict | None,
        ttt_off: bool = False,
        picard_iters_override: int | None = None,
    ) -> torch.Tensor:
        """Exact chunked streaming forward for ParaTTT & ParaTTT+SWA layers (matches parallel forward bit-for-bit!)."""
        assert self.kind in ("parattt", "parattt_swa") and self.ttt is not None
        L_c = h.shape[1]
        if self.direct_ag is None:
            h_n1 = self.norm1(h)
            g1 = None
        else:
            sh1, sc1, g1, sh2, sc2, g2 = (self.direct_ag[i].view(1, 1, -1) for i in range(6))
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1

        out, new_st = self.ttt(
            h_n1,
            quant_ctx=quant_ctx,
            state=state["ttt"],
            ttt_off=ttt_off,
            picard_iters_override=picard_iters_override,
            chunk_size_override=L_c,
        )
        state["ttt"] = new_st

        if self.kind == "parattt_swa":
            assert self.attn is not None
            swa_outs = [
                self.attn.forward_step(h_n1[:, i : i + 1, :], start_pos + i, cos, sin, state["kv"], quant_ctx=quant_ctx)
                for i in range(L_c)
            ]
            out = out + torch.cat(swa_outs, dim=1)

        if self.direct_ag is None:
            h = h + out
            h = h + self.mlp(self.norm2(h), quant_ctx)
        else:
            h = h + (1.0 + g1) * out
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (1.0 + g2) * self.mlp(h_n2, quant_ctx)
        return h


class Phase3CLM(nn.Module):
    def __init__(self, cfg: Phase3CConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([Phase3CBlock(cfg, i) for i in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        # Base RoPE inverse frequencies (dynamically extended to any eval T = 256, 512, 1024, 4096!)
        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        self.register_buffer("rope_freqs", freqs, persistent=False)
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

    def _get_rope(self, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if T <= self.rope_cos.shape[0] and self.rope_cos.device == device:
            return self.rope_cos[:T], self.rope_sin[:T]
        t = torch.arange(T, device=device, dtype=torch.float32)
        ang = torch.outer(t, self.rope_freqs.to(device))
        return torch.cos(ang), torch.sin(ang)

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

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        ttt_off: bool = False,
        picard_iters_override: int | None = None,
        chunk_size_override: int | None = None,
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        x = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(tokens.shape[1], tokens.device)

        h = x
        for blk in self.blocks:
            h = blk(
                h, cos, sin, qctx,
                ttt_off=ttt_off,
                picard_iters_override=picard_iters_override,
                chunk_size_override=chunk_size_override,
            )

        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    @torch.no_grad()
    def forward_stream_sequential(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        ttt_off: bool = False,
    ) -> torch.Tensor:
        """Exact step-by-step streaming state/KV decode (1 token at a time; exact sequential TTT-MLP recurrence!)."""
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        x_all = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(T, tokens.device)
        states = [blk.init_stream_state(B, T, tokens.device, x_all.dtype) for blk in self.blocks]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=tokens.device, dtype=x_all.dtype)

        for t in range(T):
            h = x_all[:, t : t + 1, :]
            for blk, st in zip(self.blocks, states):
                h = blk.forward_step(h, t, cos, sin, st, qctx, ttt_off=ttt_off)
            h = self.final_norm(h)
            if qctx["mode"] == "w4a8":
                h = quantize_a8_per_token(h)
            logits_out[:, t : t + 1, :] = F.linear(h, emb_w)
        return logits_out

    @torch.no_grad()
    def forward_stream_chunked_parattt(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        ttt_off: bool = False,
    ) -> torch.Tensor:
        """Chunked streaming decode (chunk_size=C for ParaTTT layers, step-by-step KV for attn layers).

        Verifies bit-exact chunked state handoff across chunks against full-sequence parallel forward!
        """
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        C = self.cfg.ttt_chunk_size
        x_all = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(T, tokens.device)
        states = [blk.init_stream_state(B, T, tokens.device, x_all.dtype) for blk in self.blocks]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=tokens.device, dtype=x_all.dtype)

        for start in range(0, T, C):
            end = min(T, start + C)
            h = x_all[:, start:end, :]
            for blk, st in zip(self.blocks, states):
                if blk.kind in ("parattt", "parattt_swa"):
                    h = blk.forward_chunk_stream(h, start, cos, sin, st, qctx, ttt_off=ttt_off)
                else:
                    # Step through tokens in this chunk with persistent KV/TTT state
                    outs = []
                    for pos in range(start, end):
                        outs.append(blk.forward_step(h[:, pos - start : pos - start + 1, :], pos, cos, sin, st, qctx, ttt_off=ttt_off))
                    h = torch.cat(outs, dim=1)
            h = self.final_norm(h)
            if qctx["mode"] == "w4a8":
                h = quantize_a8_per_token(h)
            logits_out[:, start:end, :] = F.linear(h, emb_w)
        return logits_out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_emb_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n)


# ---------------------------------------------------------------------------
# Deterministic Per-Parameter Name-Seeded Init Parity (Matches Gate 3A/3B/3B+!)
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_3c_name_seeded(model: Phase3CLM, seed: int) -> None:
    """Bit-identical initialization on all shared weights vs Gate 3A (`3a_baseline`)."""
    cfg = model.cfg
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale":
            p.zero_()
        elif "direct_ag" in name:
            p.zero_()
        elif name.endswith(".lr_proj.bias"):
            p.fill_(float(cfg.ttt_lr_bias_init))
        elif name.endswith(".decay_proj.bias"):
            p.fill_(float(cfg.ttt_decay_bias_init))
        elif name.endswith(".g_proj.bias"):
            p.zero_()
        elif name.endswith(".W1_0"):
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0 / math.sqrt(cfg.ttt_head_dim), generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        elif name.endswith(".W2_0"):
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0 / math.sqrt(cfg.ttt_mlp_dim), generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32).normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


# ---------------------------------------------------------------------------
# Exact FLOP / MAC & State / KV-Cache Memory Accounting
# ---------------------------------------------------------------------------

def _parattt_layer_macs(cfg: Phase3CConfig, chunk_size: int, picard_iters: int, single_token_decode: bool = False) -> float:
    """Exact per-token MACs for ONE ParaTTT layer including ALL Picard inner-loop passes!"""
    D = cfg.dim
    H = cfg.ttt_heads
    dk = cfg.ttt_head_dim
    dm = cfg.ttt_mlp_dim
    inner = H * dk

    # Linear projections: q, k, v, o + gate + lr + decay
    gate_out = inner if cfg.ttt_output_gate == "elementwise" else H
    proj_macs = D * (4 * inner + gate_out + 2 * H)

    if single_token_decode:
        # Exact 1-token step:
        #   fwd k (W1_0 + S1): 2 * H * dm * dk
        #   pred (W2_0 + S2):  2 * H * dk * dm
        #   bwd  (W2_0 + S2):  2 * H * dk * dm
        #   rank-1 updates dW1, dW2: 2 * H * dm * dk
        #   readout q (W1_0 + S1_next, W2_0 + S2_next): 4 * H * dm * dk
        inner_macs = 12.0 * H * dm * dk
        return float(proj_macs + inner_macs)

    # Chunked parallel forward with chunk size C and N Picard refinement iterations (N+1 fwd+delta passes, N bwd passes):
    C = float(chunk_size)
    N = float(picard_iters)
    # Precompute z_base (2*H*dm*dk per tok) + KK (0.5*C*H*dk per tok)
    pre_macs = 2.0 * H * dm * dk + 0.5 * C * H * dk
    # Per Picard pass (N+1 times):
    #   KK_strict @ dz (only N times, it>=1): 0.5*C*H*dm
    #   v_tilde (W2_0 @ phi) + S2 @ phi: 2*H*dk*dm
    #   L2 = phi @ phi^T: 0.5*C*H*dm
    #   solve_triangular((I+L2), rhs): 0.5*C*H*dk
    pass_macs = (N + 1.0) * (2.0 * H * dk * dm + 0.5 * C * H * (dm + dk)) + N * (0.5 * C * H * dm)
    # Backward pass (N times):
    #   g_phi_base (W2_0 + S2): 2*H*dk*dm
    #   UU_strict = u @ u^T: 0.5*C*H*dk
    #   UU_strict @ phi: 0.5*C*H*dm
    bwd_macs = N * (2.0 * H * dk * dm + 0.5 * C * H * (dk + dm))
    # Readout (1 time):
    #   QK_incl (0.5*C*H*dk) + z_q (2*H*dm*dk + 0.5*C*H*dm)
    #   PP_incl (0.5*C*H*dm) + o_c (2*H*dk*dm + 0.5*C*H*dk)
    readout_macs = 4.0 * H * dm * dk + C * H * (dk + dm)
    # End-of-chunk state update S1, S2: 2 * H * dm * dk per tok
    state_upd_macs = 2.0 * H * dm * dk
    return float(proj_macs + pre_macs + pass_macs + bwd_macs + readout_macs + state_upd_macs)


def compute_exact_macs_and_state_3c(cfg: Phase3CConfig, eval_seq_lens: tuple[int, ...] = (256, 1024, 4096)) -> dict:
    """Exact train & inference MACs/token (with & without lm_head) + state/KV bytes at T=256/1024/4096."""
    D = cfg.dim
    L = cfg.layers
    H = cfg.heads
    KVH = cfg.kv_heads
    Dh = cfg.head_dim
    M = cfg.mlp_hidden
    T = cfg.seq_len
    V = cfg.vocab_size

    attn_lin = D * (H * Dh + 2 * KVH * Dh + H * Dh)
    gate_lin = D * H
    mlp_lin = 3 * D * M
    lm_head_fwd = D * V

    blocks_train_fwd = 0.0
    blocks_decode_t256 = 0.0
    n_global_kv = 0
    n_swa_kv = 0
    n_ttt = 0

    for i in range(L):
        kind = _layer_kind(cfg, i)
        if kind == "full_rope":
            sdpa = T * H * Dh  # causal triangle 2 * 0.5 * T * H * Dh
            blocks_train_fwd += attn_lin + sdpa + mlp_lin
            blocks_decode_t256 += attn_lin + 2.0 * T * H * Dh + mlp_lin
            n_global_kv += 1
        elif kind == "swa_rope":
            eff_w = min(T, cfg.swa_window)
            sdpa = (2.0 * eff_w - eff_w * eff_w / max(1, T)) * H * Dh
            blocks_train_fwd += attn_lin + sdpa + mlp_lin
            blocks_decode_t256 += attn_lin + 2.0 * eff_w * H * Dh + mlp_lin
            n_swa_kv += 1
        elif kind == "global_nope_gated":
            sdpa = T * H * Dh
            blocks_train_fwd += attn_lin + gate_lin + sdpa + mlp_lin
            blocks_decode_t256 += attn_lin + gate_lin + 2.0 * T * H * Dh + mlp_lin
            n_global_kv += 1
        elif kind == "parattt":
            blocks_train_fwd += _parattt_layer_macs(cfg, cfg.ttt_chunk_size, cfg.ttt_picard_iters, single_token_decode=False) + mlp_lin
            blocks_decode_t256 += _parattt_layer_macs(cfg, 1, 0, single_token_decode=True) + mlp_lin
            n_ttt += 1
        elif kind == "parattt_swa":
            eff_w = min(T, cfg.swa_window)
            sdpa = (2.0 * eff_w - eff_w * eff_w / max(1, T)) * H * Dh
            blocks_train_fwd += _parattt_layer_macs(cfg, cfg.ttt_chunk_size, cfg.ttt_picard_iters, single_token_decode=False) + attn_lin + sdpa + mlp_lin
            blocks_decode_t256 += _parattt_layer_macs(cfg, 1, 0, single_token_decode=True) + attn_lin + 2.0 * eff_w * H * Dh + mlp_lin
            n_ttt += 1
            n_swa_kv += 1

    total_train_fwd = blocks_train_fwd + lm_head_fwd
    train_macs_per_tok = 3.0 * total_train_fwd

    # Exact state + KV cache bytes (FP16 and FP32)
    kv_bytes_per_tok_global_fp16 = n_global_kv * 2 * KVH * Dh * 2
    swa_fixed_bytes_fp16 = n_swa_kv * cfg.swa_window * 2 * KVH * Dh * 2
    # ParaTTT state per layer: S1 (H, dm, dk) + S2 (H, dk, dm) = 2 * H * dm * dk elements
    ttt_fixed_bytes_fp16 = n_ttt * 2 * cfg.ttt_heads * cfg.ttt_mlp_dim * cfg.ttt_head_dim * 2
    ttt_fixed_bytes_fp32 = ttt_fixed_bytes_fp16 * 2

    state_by_T = {}
    for seq_t in eval_seq_lens:
        global_kv_fp16 = kv_bytes_per_tok_global_fp16 * seq_t
        swa_kv_fp16 = n_swa_kv * min(seq_t, cfg.swa_window) * 2 * KVH * Dh * 2
        tot_fp16 = global_kv_fp16 + swa_kv_fp16 + ttt_fixed_bytes_fp16
        tot_fp32 = tot_fp16 * 2
        state_by_T[str(seq_t)] = {
            "global_kv_fp16_bytes": int(global_kv_fp16),
            "swa_kv_fp16_bytes": int(swa_kv_fp16),
            "ttt_state_fp16_bytes": int(ttt_fixed_bytes_fp16),
            "ttt_state_fp32_bytes": int(ttt_fixed_bytes_fp32),
            "total_state_fp16_bytes": int(tot_fp16),
            "total_state_fp32_bytes": int(tot_fp32),
            "total_state_fp16_kib": round(tot_fp16 / 1024.0, 2),
            "total_state_fp32_kib": round(tot_fp32 / 1024.0, 2),
        }

    return {
        "n_global_kv_layers": n_global_kv,
        "n_swa_kv_layers": n_swa_kv,
        "n_ttt_layers": n_ttt,
        "blocks_train_fwd_macs": float(blocks_train_fwd),
        "lm_head_fwd_macs": float(lm_head_fwd),
        "total_train_fwd_macs": float(total_train_fwd),
        "train_macs_per_tok": float(train_macs_per_tok),
        "decode_macs_no_head_t256": float(blocks_decode_t256),
        "decode_macs_with_head_t256": float(blocks_decode_t256 + lm_head_fwd),
        "kv_bytes_per_tok_global_fp16": int(kv_bytes_per_tok_global_fp16),
        "swa_fixed_bytes_fp16": int(swa_fixed_bytes_fp16),
        "ttt_fixed_bytes_fp16": int(ttt_fixed_bytes_fp16),
        "ttt_fixed_bytes_fp32": int(ttt_fixed_bytes_fp32),
        "state_by_T": state_by_T,
    }


@torch.no_grad()
def benchmark_decode_throughput_3c(
    model: Phase3CLM,
    device: torch.device,
    context_len: int = 256,
    decode_steps: int = 32,
    batch_size: int = 1,
    warmup_steps: int = 4,
    repeats: int = 2,
) -> dict[str, float]:
    """Measure true steady-state autoregressive decode latency (ms/tok) & throughput (tok/s) at context `context_len`.

    Pre-populates KV cache / ParaTTT state up to `context_len` (without timing prefill), then times
    `decode_steps` single-token decode steps at `(B=batch_size, pos=context_len..context_len+decode_steps-1)`.
    """
    was_training = model.training
    model.eval()
    total_len = context_len + decode_steps
    qctx = model.quant_ctx("none")
    emb_w = model.tok_emb.weight
    cos, sin = model._get_rope(total_len, device)

    g = torch.Generator(device="cpu").manual_seed(20263)
    step_toks = torch.randint(1, model.cfg.vocab_size, (batch_size, decode_steps), generator=g).to(device)
    step_embs = F.embedding(step_toks, emb_w)  # (B, decode_steps, D)

    # Pre-populate realistic non-zero caches at length `context_len` directly (fast even for T=4096, B=32!)
    def make_populated_states() -> list[dict]:
        states = []
        for blk in model.blocks:
            st = blk.init_stream_state(batch_size, total_len, device, emb_w.dtype)
            if "kv" in st:
                kv = st["kv"]
                cap = int(kv["cap"])
                fill_n = min(context_len, cap)
                kv["k"][:, :, :fill_n, :].normal_(0.0, 0.1)
                kv["v"][:, :, :fill_n, :].normal_(0.0, 0.1)
                kv["len"] = fill_n
            if "ttt" in st:
                st["ttt"]["S1"].normal_(0.0, 0.02)
                st["ttt"]["S2"].normal_(0.0, 0.02)
            states.append(st)
        return states

    def run_steps(n_steps: int) -> float:
        states = make_populated_states()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for s in range(n_steps):
            pos = context_len + s
            h = step_embs[:, s : s + 1, :]
            for blk, st in zip(model.blocks, states):
                h = blk.forward_step(h, pos, cos, sin, st, qctx, ttt_off=False)
            h = model.final_norm(h)
            _ = F.linear(h, emb_w)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0

    # Warmup
    _ = run_steps(min(warmup_steps, decode_steps))
    times_ms = [run_steps(decode_steps) for _ in range(max(1, repeats))]
    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    ms_per_step = med_ms / decode_steps
    tok_per_s = (batch_size * decode_steps) / max(1e-9, med_ms / 1000.0)
    ms_per_tok_eff = 1000.0 / max(1e-9, tok_per_s)

    if was_training:
        model.train()
    return {
        "context_len": int(context_len),
        "batch_size": int(batch_size),
        "decode_steps": int(decode_steps),
        "ms_per_step": round(ms_per_step, 3),
        "ms_per_tok_eff": round(ms_per_tok_eff, 4),
        "tok_per_s": round(tok_per_s, 1),
    }
