"""Phase 3 — Gate 3F Grand Composition Architecture:
  2:1 Local-SWA-RoPE (W=64) + Global-NoPE Gated Attention (Gate 3C PROMOTE)
+ DeepSeek Engram (L1-L2, 2g+3g) + HashTrace Tall-Narrow (Gate 3D PROMOTE)
+ R=1 Folded Per-Layer Affine+Gate `direct_ag` (Gate 3B+ PROMOTE)

Key guarantees:
  1. Bit-identical per-parameter name-seeded init parity on ALL shared weights vs
     `Phase3LM` (3A), `Phase3BPlusLM` (3B+), `Phase3CLM` (3C), and `Phase3DLM` (3D).
  2. Native PyTorch SDPA `enable_gqa=True` in both parallel forward and streaming decode
     (closing Gate 3C REVIEW_3C H2's `repeat_interleave` 3.6x-4.8x memory-traffic bug).
  3. Exact algebraic weight-folding of `R=1 direct_ag` into RMSNorm scales, input projection
     biases (`q/k/v/g_proj` and `w_gate/w_up`), and output projection weights (`o_proj`, `w_down`)
     for true 1.00x inference latency (< 1e-5 FP32 parity at T=256).
  4. Strict zero-lookahead causality at T=256 (`0.00` leak), exact streaming KV + SWA ring-buffer
     + N-gram ring-buffer + causal Conv1d(k=4) decode parity (< 1e-4) on both MPS and CPU host-RAM
     (including real quantized INT8 CPU host-RAM dequantize-on-gather!).
  5. Multimodal continuous-patch readiness: accepts `inputs_embeds` + `token_ids` (with `-1` or
     `continuous_mask=True` cleanly bypassing Engram lookup AND zeroing conv contribution!).
  6. True sparse-gradient Engram tables (`nn.Embedding(..., sparse=True)` -> `SparseAdam`, `wd=0.0`).
  7. Honest edge accounting: active params, total deployed MiB (backbone W4 + INT4/INT8 RAM +
     folded FP16 biases), train/decode MACs (with & without `lm_head`), and 256/1K/4K KV + state.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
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
from math_for_llms.phase3.models_3d import (
    _hash_primes_for_slot,
    compute_causal_ngram_indices,
    compute_step_ngram_index,
    quantize_row_sym_int,
)


@dataclass
class Phase3FConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Gate 3C token mixer: "dense" (all Full-RoPE) | "hybrid_swa_nope" (2:1 Local-SWA-RoPE + Global-NoPE)
    arch: str = "dense"
    global_layers: tuple[int, ...] = (2, 5)
    swa_window: int = 64
    # Gate 3C REVIEW_3C M1 ablation: "none" | "global" (global layers only) | "all" (all layers)
    attn_gate_mode: str = "none"
    # Gate 3B+ promoted R=1 direct affine+gate (algebraically weight-foldable!)
    use_direct_ag: bool = False
    # Gate 3D promoted DeepSeek Engram + HashTrace external conditional memory
    use_engram: bool = False
    engram_layers: tuple[int, ...] = (1, 2)
    engram_orders: tuple[int, ...] = (2, 3)
    engram_heads: int = 2
    engram_num_rows: int = 65536
    engram_table_dim: int = 32
    engram_conv_kernel: int = 4
    engram_zero_init_scale: bool = True
    engram_sparse: bool = True


def _layer_attn_spec(cfg: Phase3FConfig, layer_idx: int) -> tuple[bool, int, bool]:
    """Return `(use_rope, window_size, use_attn_gate)` for layer `layer_idx`."""
    if cfg.arch == "dense":
        use_rope = True
        window = 0
        is_global = True
    elif cfg.arch == "hybrid_swa_nope":
        is_global = layer_idx in cfg.global_layers
        use_rope = not is_global
        window = 0 if is_global else int(cfg.swa_window)
    else:
        raise ValueError(f"Unknown Gate 3F arch: {cfg.arch}")

    if cfg.attn_gate_mode == "none":
        use_gate = False
    elif cfg.attn_gate_mode == "global":
        use_gate = is_global and (cfg.arch == "hybrid_swa_nope")
    elif cfg.attn_gate_mode == "all":
        use_gate = True
    else:
        raise ValueError(f"Unknown attn_gate_mode: {cfg.attn_gate_mode}")
    return use_rope, window, use_gate


# ---------------------------------------------------------------------------
# Gate 3C Unified GQA (enable_gqa=True in both parallel & streaming decode!)
# ---------------------------------------------------------------------------

class Phase3FGQA(nn.Module):
    """QK-RMSNorm Causal GQA supporting Full-RoPE, Local-SWA-RoPE, and Global-NoPE Gated Attention."""

    def __init__(
        self,
        cfg: Phase3FConfig,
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
            self.g_proj = Phase3QuantLinear(cfg.dim, cfg.heads, bias=True, tag="attn_gate")
        else:
            self.g_proj = None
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
        """Exact single-token causal KV-cached step using native `enable_gqa=True`."""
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


# ---------------------------------------------------------------------------
# Gate 3D DeepSeek Engram + HashTrace (Sparse-Grad + Multimodal Bypass + Quantized Host-RAM)
# ---------------------------------------------------------------------------

class EngramModule3F(nn.Module):
    """DeepSeek Engram with sparse-grad tables, multimodal continuous-patch bypass, and real INT8 host-RAM offload."""

    def __init__(self, cfg: Phase3FConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dim = cfg.dim
        self.vocab_size = cfg.vocab_size
        self.pad_id = cfg.vocab_size
        self.orders = tuple(cfg.engram_orders)
        self.num_heads = int(cfg.engram_heads)
        self.num_rows = int(cfg.engram_num_rows)
        self.table_dim = int(cfg.engram_table_dim)
        self.conv_kernel = int(cfg.engram_conv_kernel)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(cfg.dim))

        self.table_specs: list[tuple[int, int, list[int], int]] = []
        tables = []
        for order in self.orders:
            for h_idx in range(self.num_heads):
                mults, offset = _hash_primes_for_slot(layer_idx, order, h_idx)
                self.table_specs.append((order, h_idx, mults, offset))
                emb = nn.Embedding(self.num_rows, self.table_dim, sparse=cfg.engram_sparse)
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
                tables.append(emb)
        self.tables = nn.ModuleList(tables)
        self.n_tables = len(tables)
        self.d_e = self.n_tables * self.table_dim

        self.w_k = Phase3QuantLinear(self.d_e, cfg.dim, bias=False, tag="engram_proj")
        self.w_v = Phase3QuantLinear(self.d_e, cfg.dim, bias=False, tag="engram_proj")
        self.norm_h = RMSNorm(cfg.dim)
        self.norm_k = RMSNorm(cfg.dim)
        self.norm_v = RMSNorm(cfg.dim)
        self.gate_bias = nn.Parameter(torch.zeros(1))

        if self.conv_kernel > 1:
            self.conv_weight = nn.Parameter(torch.zeros(cfg.dim, 1, self.conv_kernel))
        else:
            self.conv_weight = None

        if cfg.engram_zero_init_scale:
            self.out_scale = nn.Parameter(torch.zeros(cfg.dim))
        else:
            self.out_scale = nn.Parameter(torch.ones(cfg.dim))

    def _quantize_retrieved(self, e_part: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        if quant_ctx is None:
            return e_part
        tmode = quant_ctx.get("engram_table_mode", "none")
        if tmode == "int8":
            return quantize_row_sym_int(e_part, bits=8)
        if tmode == "int4":
            return quantize_row_sym_int(e_part, bits=4)
        return e_part

    def lookup_sequence(self, safe_tokens: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        parts = []
        for tab, (order, _h_idx, mults, offset) in zip(self.tables, self.table_specs):
            idx = compute_causal_ngram_indices(safe_tokens, order, mults, offset, self.num_rows, self.pad_id)
            tab_dev = tab.weight.device
            if tab_dev != idx.device:
                e_part = F.embedding(idx.to(tab_dev), tab.weight, sparse=tab.sparse).to(safe_tokens.device)
            else:
                e_part = F.embedding(idx, tab.weight, sparse=tab.sparse)
            e_part = self._quantize_retrieved(e_part, quant_ctx)
            parts.append(e_part)
        return torch.cat(parts, dim=-1)

    def lookup_step(
        self,
        window: torch.Tensor,
        target_device: torch.device,
        quant_ctx: dict | None = None,
        cpu_tables: list[torch.Tensor] | None = None,
        cpu_tables_int8: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        parts = []
        if cpu_tables_int8 is not None:
            win_cpu = window.to("cpu") if window.device.type != "cpu" else window
            for (q_w, scale_fp16), (order, _h_idx, mults, offset) in zip(cpu_tables_int8, self.table_specs):
                idx = compute_step_ngram_index(win_cpu, order, mults, offset, self.num_rows)
                # Real INT8 gather + per-row FP16 scale dequantize on CPU host RAM!
                q_row = F.embedding(idx, q_w).float()
                s_row = F.embedding(idx, scale_fp16).float()
                parts.append(q_row * s_row)
            return torch.cat(parts, dim=-1).unsqueeze(1).to(target_device)

        if cpu_tables is not None:
            win_cpu = window.to("cpu") if window.device.type != "cpu" else window
            for tab_w, (order, _h_idx, mults, offset) in zip(cpu_tables, self.table_specs):
                idx = compute_step_ngram_index(win_cpu, order, mults, offset, self.num_rows)
                e_part = F.embedding(idx, tab_w)
                e_part = self._quantize_retrieved(e_part, quant_ctx)
                parts.append(e_part)
            return torch.cat(parts, dim=-1).unsqueeze(1).to(target_device)

        for tab, (order, _h_idx, mults, offset) in zip(self.tables, self.table_specs):
            idx = compute_step_ngram_index(window, order, mults, offset, self.num_rows)
            tab_dev = tab.weight.device
            if tab_dev != idx.device:
                e_part = F.embedding(idx.to(tab_dev), tab.weight).to(target_device)
            else:
                e_part = F.embedding(idx, tab.weight)
            e_part = self._quantize_retrieved(e_part, quant_ctx)
            parts.append(e_part)
        return torch.cat(parts, dim=-1).unsqueeze(1)

    def forward(
        self,
        h: torch.Tensor,
        tokens: torch.Tensor,
        quant_ctx: dict | None = None,
        return_gate: bool = False,
        continuous_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Multimodal bypass: positions with token_id < 0 or continuous_mask=True map to pad_id
        # for hashing and receive exact 0.0 Engram contribution (both pre-conv and post-conv!).
        if continuous_mask is None:
            cmask = (tokens < 0)
            has_cont = bool(cmask.any().item()) if tokens.dtype.is_signed else False
        else:
            cmask = continuous_mask | (tokens < 0)
            has_cont = bool(cmask.any().item())

        if has_cont:
            safe_tokens = torch.where(cmask, torch.full_like(tokens, self.pad_id), tokens)
            active_f = (~cmask).to(h.dtype).unsqueeze(-1)  # (B, T, 1)
        else:
            safe_tokens = tokens
            active_f = None

        e = self.lookup_sequence(safe_tokens, quant_ctx)
        k = self.w_k(e, quant_ctx)
        v = self.w_v(e, quant_ctx)

        hn = self.norm_h(h).float()
        kn = self.norm_k(k).float()
        gate_logits = (hn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias.float()
        g = torch.sigmoid(gate_logits).to(h.dtype)

        v_tilde = g * v
        if active_f is not None:
            v_tilde = v_tilde * active_f

        if self.conv_weight is not None:
            vn = self.norm_v(v_tilde).transpose(1, 2)
            if active_f is not None:
                vn = vn * active_f.transpose(1, 2)
            vn_pad = F.pad(vn, (self.conv_kernel - 1, 0))
            conv_out = F.conv1d(vn_pad, self.conv_weight, bias=None, groups=self.dim).transpose(1, 2)
            y = F.silu(conv_out) + v_tilde
        else:
            y = v_tilde

        if active_f is not None:
            y = y * active_f

        out = h + self.out_scale.view(1, 1, -1) * y
        if return_gate:
            return out, g
        return out

    def forward_step(
        self,
        h_step: torch.Tensor,
        window: torch.Tensor,
        conv_buf: torch.Tensor | None,
        quant_ctx: dict | None = None,
        cpu_tables: list[torch.Tensor] | None = None,
        cpu_tables_int8: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        e = self.lookup_step(
            window,
            h_step.device,
            quant_ctx=quant_ctx,
            cpu_tables=cpu_tables,
            cpu_tables_int8=cpu_tables_int8,
        )
        k = self.w_k(e, quant_ctx)
        v = self.w_v(e, quant_ctx)

        hn = self.norm_h(h_step).float()
        kn = self.norm_k(k).float()
        gate_logits = (hn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias.float()
        g = torch.sigmoid(gate_logits).to(h_step.dtype)

        v_tilde = g * v
        new_buf = conv_buf
        if self.conv_weight is not None:
            assert conv_buf is not None
            vn = self.norm_v(v_tilde).transpose(1, 2)
            full_buf = torch.cat([conv_buf, vn], dim=2)
            w = self.conv_weight.squeeze(1).unsqueeze(0)
            conv_out = (full_buf * w).sum(dim=-1, keepdim=True).transpose(1, 2)
            new_buf = full_buf[:, :, 1:]
            y = F.silu(conv_out) + v_tilde
        else:
            y = v_tilde

        out = h_step + self.out_scale.view(1, 1, -1) * y
        return out, new_buf


# ---------------------------------------------------------------------------
# Phase 3F Block & Grand Composition Language Model
# ---------------------------------------------------------------------------

class Phase3FBlock(nn.Module):
    def __init__(self, cfg: Phase3FConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        use_rope, window, use_gate = _layer_attn_spec(cfg, layer_idx)
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = Phase3FGQA(cfg, use_rope=use_rope, window_size=window, use_attn_gate=use_gate)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = Phase3SwiGLU(cfg.dim, cfg.mlp_hidden)

        if cfg.use_direct_ag:
            self.direct_ag = nn.Parameter(torch.zeros(6, cfg.dim))
        else:
            self.direct_ag = None

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        if self.direct_ag is None:
            h = h + self.attn(self.norm1(h), cos, sin, quant_ctx)
            h = h + self.mlp(self.norm2(h), quant_ctx)
            return h
        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
        h = h + (1.0 + g1) * self.attn(h_n1, cos, sin, quant_ctx)
        h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
        h = h + (1.0 + g2) * self.mlp(h_n2, quant_ctx)
        return h

    def forward_step(
        self,
        h: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, torch.Tensor | int],
        quant_ctx: dict | None,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            h = h + self.attn.forward_step(self.norm1(h), pos, cos, sin, cache, quant_ctx)
            h = h + self.mlp(self.norm2(h), quant_ctx)
            return h
        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
        h = h + (1.0 + g1) * self.attn.forward_step(h_n1, pos, cos, sin, cache, quant_ctx)
        h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
        h = h + (1.0 + g2) * self.mlp(h_n2, quant_ctx)
        return h


class Phase3FLM(nn.Module):
    def __init__(self, cfg: Phase3FConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([Phase3FBlock(cfg, i) for i in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        if cfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule3F(cfg, layer_idx=l) for l in cfg.engram_layers
            })
        else:
            self.engram_modules = nn.ModuleDict()

        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        self.register_buffer("rope_inv_freq", freqs, persistent=False)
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
        elif raw == "rs1_cq4":
            bb_mode, tab_mode = "rs1_cq4", "int8"
        elif raw == "rs1_cq4_all4":
            bb_mode, tab_mode = "rs1_cq4", "int4"
        elif raw == "e8_4bit":
            bb_mode, tab_mode = "e8_4bit", "int8"
        elif raw == "e8_4bit_all4":
            bb_mode, tab_mode = "e8_4bit", "int4"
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

    def forward(
        self,
        tokens: torch.Tensor | None = None,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_gates: bool = False,
        inputs_embeds: torch.Tensor | None = None,
        continuous_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Forward pass supporting standard discrete `tokens` OR multimodal `inputs_embeds + tokens (-1 = patch)`."""
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        if inputs_embeds is not None:
            h = inputs_embeds
            B, T, _ = h.shape
            dev = h.device
            if tokens is None:
                tokens_for_engram = torch.full((B, T), -1, dtype=torch.int64, device=dev)
                cmask = torch.ones((B, T), dtype=torch.bool, device=dev)
            else:
                tokens_for_engram = tokens
                cmask = continuous_mask if continuous_mask is not None else (tokens < 0)
        else:
            assert tokens is not None
            B, T = tokens.shape
            dev = tokens.device
            h = F.embedding(tokens, emb_w)
            tokens_for_engram = tokens
            cmask = continuous_mask

        cos, sin = self._get_rope(T, dev)
        gates: dict[int, torch.Tensor] = {}
        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                if return_gates:
                    h, g = self.engram_modules[key](h, tokens_for_engram, qctx, return_gate=True, continuous_mask=cmask)
                    gates[l] = g
                else:
                    h = self.engram_modules[key](h, tokens_for_engram, qctx, return_gate=False, continuous_mask=cmask)
            h = blk(h, cos, sin, qctx)

        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        logits = F.linear(h, emb_w)
        if return_gates:
            return logits, gates
        return logits

    @torch.no_grad()
    def forward_kv_sequential(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        cpu_offload_tables: bool = False,
        pre_cpu_tables: dict[str, list[torch.Tensor]] | None = None,
        pre_cpu_tables_int8: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        """Exact step-by-step causal KV/SWA ring-buffer + streaming N-gram + Conv1d(k=4) decode."""
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        dev = tokens.device
        x_all = F.embedding(tokens, emb_w)
        dtype = x_all.dtype
        cos, sin = self._get_rope(T, dev)

        caches = [blk.attn.init_cache(B, T, dev, dtype) for blk in self.blocks]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=dev, dtype=dtype)

        use_eng = engram_enabled and len(self.engram_modules) > 0
        max_n = max(self.cfg.engram_orders) if use_eng else 1
        pad_id = self.cfg.vocab_size
        tok_hist = torch.full((B, max(0, max_n - 1)), pad_id, dtype=torch.int64, device=dev) if use_eng else None

        conv_bufs: dict[str, torch.Tensor | None] = {}
        cpu_tab_map: dict[str, list[torch.Tensor] | None] = {}
        cpu_i8_map: dict[str, list[tuple[torch.Tensor, torch.Tensor]] | None] = {}
        need_cpu_toks = use_eng and (cpu_offload_tables or pre_cpu_tables is not None or pre_cpu_tables_int8 is not None)
        if use_eng:
            for key, mod in self.engram_modules.items():
                conv_bufs[key] = (
                    torch.zeros(B, self.cfg.dim, mod.conv_kernel - 1, device=dev, dtype=dtype)
                    if mod.conv_weight is not None
                    else None
                )
                cpu_i8_map[key] = pre_cpu_tables_int8.get(key) if pre_cpu_tables_int8 is not None else None
                if pre_cpu_tables is not None:
                    cpu_tab_map[key] = pre_cpu_tables.get(key)
                elif cpu_offload_tables and cpu_i8_map[key] is None:
                    cpu_tab_map[key] = [tab.weight.detach().to("cpu").contiguous() for tab in mod.tables]
                else:
                    cpu_tab_map[key] = None

        tokens_cpu = tokens.to("cpu") if need_cpu_toks else None
        tok_hist_cpu = (
            torch.full((B, max(0, max_n - 1)), pad_id, dtype=torch.int64, device="cpu")
            if tokens_cpu is not None
            else None
        )

        for t in range(T):
            u = x_all[:, t : t + 1, :]
            if use_eng:
                if tokens_cpu is not None and tok_hist_cpu is not None:
                    cur_tok_cpu = tokens_cpu[:, t : t + 1]
                    win_cpu = torch.cat([tok_hist_cpu, cur_tok_cpu], dim=1) if max_n > 1 else cur_tok_cpu
                    if max_n > 1:
                        tok_hist_cpu = win_cpu[:, 1:]
                    win_for_lookup = win_cpu
                else:
                    cur_tok = tokens[:, t : t + 1].to(torch.int64)
                    win = torch.cat([tok_hist, cur_tok], dim=1) if max_n > 1 else cur_tok
                    if max_n > 1:
                        tok_hist = win[:, 1:]
                    win_for_lookup = win
            else:
                win_for_lookup = None

            for l, blk in enumerate(self.blocks):
                key = str(l)
                if use_eng and key in self.engram_modules:
                    u, conv_bufs[key] = self.engram_modules[key].forward_step(
                        u,
                        win_for_lookup,  # type: ignore[arg-type]
                        conv_bufs[key],
                        quant_ctx=qctx,
                        cpu_tables=cpu_tab_map[key],
                        cpu_tables_int8=cpu_i8_map[key],
                    )
                u = blk.forward_step(u, t, cos, sin, caches[l], qctx)

            ht = self.final_norm(u)
            if qctx["mode"] == "w4a8":
                ht = quantize_a8_per_token(ht)
            logits_out[:, t : t + 1, :] = F.linear(ht, emb_w)

        return logits_out

    def export_cpu_tables(self) -> dict[str, list[torch.Tensor]]:
        return {
            key: [tab.weight.detach().to("cpu").contiguous() for tab in mod.tables]
            for key, mod in self.engram_modules.items()
        }

    def export_cpu_tables_int8(self) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Materialize real per-row INT8 weights + FP16 scales on CPU host RAM for realistic edge offload."""
        out: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for key, mod in self.engram_modules.items():
            pairs = []
            for tab in mod.tables:
                w = tab.weight.detach().to("cpu").float()
                amax = w.abs().amax(dim=-1, keepdim=True)
                scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax)).to(torch.float16)
                scale_f = torch.clamp(scale.float(), min=1e-7)
                q = torch.clamp(torch.round(w / scale_f), -127.0, 127.0).to(torch.int8).contiguous()
                pairs.append((q, scale.contiguous()))
            out[key] = pairs
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def engram_table_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "engram_modules." in n and ".tables." in n)

    def engram_proj_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "engram_modules." in n and ".tables." not in n)

    def active_param_count(self) -> int:
        return self.param_count() - self.engram_table_param_count()

    def non_emb_active_param_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if "tok_emb" not in n and not ("engram_modules." in n and ".tables." in n)
        )

    def arch_diagnostics(self) -> dict:
        diag: dict = {}
        if self.cfg.use_direct_ag:
            diag["direct_ag_g1_mean"] = [round(float(b.direct_ag[2].detach().mean().item()), 4) for b in self.blocks]
            diag["direct_ag_g2_mean"] = [round(float(b.direct_ag[5].detach().mean().item()), 4) for b in self.blocks]
            diag["direct_ag_rms"] = [round(float(b.direct_ag.detach().float().pow(2).mean().sqrt().item()), 4) for b in self.blocks]
        attn_g = {}
        for i, b in enumerate(self.blocks):
            if b.attn.g_proj is not None:
                attn_g[f"L{i}_bias_mean"] = round(float(b.attn.g_proj.bias.detach().mean().item()), 4)
                attn_g[f"L{i}_w_rms"] = round(float(b.attn.g_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5)
        if attn_g:
            diag["attn_gate"] = attn_g
        if self.cfg.use_engram:
            eng_diag = {}
            for key, mod in self.engram_modules.items():
                tab_rms = [round(float(t.weight.detach().float().pow(2).mean().sqrt().item()), 5) for t in mod.tables]
                eng_diag[f"L{key}"] = {
                    "out_scale_rms": round(float(mod.out_scale.detach().float().pow(2).mean().sqrt().item()), 5),
                    "out_scale_abs_mean": round(float(mod.out_scale.detach().float().abs().mean().item()), 5),
                    "gate_bias": round(float(mod.gate_bias.detach().item()), 4),
                    "w_k_rms": round(float(mod.w_k.weight.detach().float().pow(2).mean().sqrt().item()), 5),
                    "w_v_rms": round(float(mod.w_v.weight.detach().float().pow(2).mean().sqrt().item()), 5),
                    "conv_rms": round(float(mod.conv_weight.detach().float().pow(2).mean().sqrt().item()), 5) if mod.conv_weight is not None else 0.0,
                    "table_rms": tab_rms,
                }
            diag["engram"] = eng_diag
        return diag


# ---------------------------------------------------------------------------
# True Algebraic Weight-Folding for R=1 `direct_ag` (Includes `g_proj`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def true_weight_fold_r1_3f(model: Phase3FLM, cast_bias_fp16: bool = False) -> Phase3FLM:
    """Fold R=1 `direct_ag` algebraically into RMSNorm scales, input projection biases (`q/k/v/g_proj`,
    `w_gate/w_up`), and output projection weights (`o_proj`, `w_down`) -> ZERO extra ops at inference!
    """
    m = copy.deepcopy(model)
    for blk in m.blocks:
        if blk.direct_ag is None:
            continue
        mods = blk.direct_ag.detach().float()
        blk.direct_ag = None
        sh1, sc1, g1, sh2, sc2, g2 = [mods[i] for i in range(6)]

        # 1. Fold sc1 into norm1.scale, sh1 into q/k/v (and g_proj if present!), g1 into o_proj.weight
        blk.norm1.scale.copy_(((1.0 + blk.norm1.scale.float()) * (1.0 + sc1) - 1.0).to(blk.norm1.scale.dtype))
        attn_in_lins = [blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj]
        if blk.attn.g_proj is not None:
            attn_in_lins.append(blk.attn.g_proj)
        for lin in attn_in_lins:
            b_add = F.linear(sh1, lin.weight.float())
            if lin.bias is not None:
                b_new = lin.bias.float() + b_add
            else:
                b_new = b_add
            if cast_bias_fp16:
                b_new = b_new.to(torch.float16).to(lin.weight.dtype)
            else:
                b_new = b_new.to(lin.weight.dtype)
            lin.bias = nn.Parameter(b_new)
        blk.attn.o_proj.weight.copy_(((1.0 + g1)[:, None] * blk.attn.o_proj.weight.float()).to(blk.attn.o_proj.weight.dtype))

        # 2. Fold sc2 into norm2.scale, sh2 into w_gate/w_up, g2 into w_down.weight
        blk.norm2.scale.copy_(((1.0 + blk.norm2.scale.float()) * (1.0 + sc2) - 1.0).to(blk.norm2.scale.dtype))
        for lin in (blk.mlp.w_gate, blk.mlp.w_up):
            b_add = F.linear(sh2, lin.weight.float())
            b_new = (lin.bias.float() + b_add) if lin.bias is not None else b_add
            if cast_bias_fp16:
                b_new = b_new.to(torch.float16).to(lin.weight.dtype)
            else:
                b_new = b_new.to(lin.weight.dtype)
            lin.bias = nn.Parameter(b_new)
        blk.mlp.w_down.weight.copy_(((1.0 + g2)[:, None] * blk.mlp.w_down.weight.float()).to(blk.mlp.w_down.weight.dtype))
    m.cfg.use_direct_ag = False
    return m


# ---------------------------------------------------------------------------
# Deterministic Per-Parameter Name-Seeded Init Parity (Matches Gates 3A/3B+/3C/3D!)
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_3f_name_seeded(model: Phase3FLM, seed: int) -> None:
    """Bit-identical initialization on ALL shared weights vs Gate 3A / 3B+ / 3C / 3D."""
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale":
            p.zero_()
        elif "direct_ag" in name:
            p.zero_()
        elif "conv_weight" in name:
            p.zero_()
        elif "gate_bias" in name or name.endswith(".g_proj.bias"):
            p.zero_()
        elif "out_scale" in name:
            if model.cfg.engram_zero_init_scale:
                p.zero_()
            else:
                p.fill_(1.0)
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32).normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


# ---------------------------------------------------------------------------
# Honest Edge Accounting: Active Params, Deployed MiB, MACs (w/ & w/o lm_head), 4K State
# ---------------------------------------------------------------------------

def compute_exact_accounting_3f(
    cfg: Phase3FConfig,
    eval_seq_lens: tuple[int, ...] = (256, 1024, 4096),
) -> dict:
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
    blocks_decode_t4096 = 0.0
    n_global_kv = 0
    n_swa_kv = 0
    n_gated = 0

    for i in range(L):
        _use_rope, window, use_gate = _layer_attn_spec(cfg, i)
        g_macs = gate_lin if use_gate else 0
        if use_gate:
            n_gated += 1
        if window > 0:
            eff_w = min(T, window)
            sdpa_tr = (2.0 * eff_w - eff_w * eff_w / max(1, T)) * H * Dh
            sdpa_dec256 = 2.0 * eff_w * H * Dh
            sdpa_dec4k = 2.0 * min(4096, window) * H * Dh
            n_swa_kv += 1
        else:
            sdpa_tr = T * H * Dh
            sdpa_dec256 = 2.0 * T * H * Dh
            sdpa_dec4k = 2.0 * 4096 * H * Dh
            n_global_kv += 1
        blocks_train_fwd += attn_lin + g_macs + sdpa_tr + mlp_lin
        blocks_decode_t256 += attn_lin + g_macs + sdpa_dec256 + mlp_lin
        blocks_decode_t4096 += attn_lin + g_macs + sdpa_dec4k + mlp_lin

    # Engram active MACs & external host-RAM bytes
    engram_fwd = 0.0
    n_eng_layers = len(cfg.engram_layers) if cfg.use_engram else 0
    n_tables_per_layer = (len(cfg.engram_orders) * cfg.engram_heads) if cfg.use_engram else 0
    total_tables = n_eng_layers * n_tables_per_layer
    d_e = n_tables_per_layer * cfg.engram_table_dim
    total_table_rows = total_tables * cfg.engram_num_rows
    engram_table_params = total_table_rows * cfg.engram_table_dim
    if cfg.use_engram:
        conv_macs = cfg.engram_conv_kernel * D if cfg.engram_conv_kernel > 1 else 0
        engram_fwd = float(n_eng_layers * (2 * d_e * D + D + conv_macs))

    total_no_head = blocks_train_fwd + engram_fwd
    total_with_head = total_no_head + lm_head_fwd
    train_macs = 3.0 * total_with_head

    # External host-RAM bytes including exact per-row FP16 scale overhead (2 bytes/row)
    scale_bytes = total_table_rows * 2.0
    tab_mib_fp32 = (engram_table_params * 4.0) / 1048576.0
    tab_mib_fp16 = (engram_table_params * 2.0) / 1048576.0
    tab_mib_int8 = (engram_table_params * 1.0 + scale_bytes) / 1048576.0
    tab_mib_int4 = (engram_table_params * 0.5 + scale_bytes) / 1048576.0

    # Folded R=1 direct_ag FP16 bias overhead (q/k/v + w_gate/w_up; g_proj already has bias!)
    folded_bias_params = L * (H * Dh + 2 * KVH * Dh + 2 * M) if cfg.use_direct_ag else 0
    folded_bias_fp16_kib = (folded_bias_params * 2.0) / 1024.0

    # Exact KV + constant Engram state bytes by context length T
    max_n = max(cfg.engram_orders) if cfg.use_engram else 1
    conv_state_elems = n_eng_layers * D * max(0, cfg.engram_conv_kernel - 1) if cfg.use_engram else 0
    # Use int64 (8 bytes) for tok_hist matching runtime allocation (closing REVIEW_3D L5)
    engram_state_fp16_bytes = conv_state_elems * 2 + max(0, max_n - 1) * 8

    state_by_T = {}
    for seq_t in eval_seq_lens:
        global_kv_fp16 = n_global_kv * seq_t * 2 * KVH * Dh * 2
        swa_kv_fp16 = n_swa_kv * min(seq_t, cfg.swa_window) * 2 * KVH * Dh * 2
        tot_fp16 = global_kv_fp16 + swa_kv_fp16 + engram_state_fp16_bytes
        state_by_T[str(seq_t)] = {
            "global_kv_fp16_bytes": int(global_kv_fp16),
            "swa_kv_fp16_bytes": int(swa_kv_fp16),
            "engram_state_fp16_bytes": int(engram_state_fp16_bytes),
            "total_state_fp16_bytes": int(tot_fp16),
            "total_state_fp16_kib": round(tot_fp16 / 1024.0, 2),
        }

    return {
        "n_global_kv_layers": n_global_kv,
        "n_swa_kv_layers": n_swa_kv,
        "n_gated_attn_layers": n_gated,
        "blocks_train_fwd_macs": float(blocks_train_fwd),
        "engram_fwd_macs": float(engram_fwd),
        "lm_head_fwd_macs": float(lm_head_fwd),
        "total_train_fwd_no_head_macs": float(total_no_head),
        "total_train_fwd_macs": float(total_with_head),
        "lm_head_frac": round(float(lm_head_fwd / max(1.0, total_with_head)), 4),
        "train_macs_per_tok": float(train_macs),
        "decode_macs_with_head_t256": float(blocks_decode_t256 + engram_fwd + lm_head_fwd),
        "decode_macs_with_head_t4096": float(blocks_decode_t4096 + engram_fwd + lm_head_fwd),
        "engram_total_tables": int(total_tables),
        "engram_total_rows": int(total_table_rows),
        "engram_table_params": int(engram_table_params),
        "engram_table_mib_fp32": round(tab_mib_fp32, 3),
        "engram_table_mib_fp16": round(tab_mib_fp16, 3),
        "engram_table_mib_int8": round(tab_mib_int8, 3),
        "engram_table_mib_int4": round(tab_mib_int4, 3),
        "folded_ag_bias_params": int(folded_bias_params),
        "folded_ag_bias_fp16_kib": round(folded_bias_fp16_kib, 2),
        "state_by_T": state_by_T,
    }


def compute_deployed_bytes_3f(model: Phase3FLM, acct: dict) -> dict[str, float]:
    """Honest deployed storage footprint: quantized 2D matrices (4.125 bpw) + unquantized FP16 1D/conv/biases + ext RAM."""
    q2d_params = 0
    fp16_params = 0
    for n, p in model.named_parameters():
        if "engram_modules." in n and ".tables." in n:
            continue
        if "direct_ag" in n:
            # Folded into FP16 biases at deployment (counted via folded_ag_bias_fp16_kib)
            continue
        if p.ndim == 2:
            q2d_params += p.numel()
        else:
            fp16_params += p.numel()
    # Account for folded biases (if model still has direct_ag unfolded)
    extra_bias_bytes = acct["folded_ag_bias_params"] * 2.0 if model.cfg.use_direct_ag else 0.0
    backbone_w4_bytes = q2d_params * (4.125 / 8.0) + fp16_params * 2.0 + extra_bias_bytes
    bb_mib = backbone_w4_bytes / 1048576.0
    return {
        "backbone_w4_exact_mib": round(bb_mib, 3),
        "total_w4_ram4_mib": round(bb_mib + acct["engram_table_mib_int4"], 3),
        "total_w4_ram8_mib": round(bb_mib + acct["engram_table_mib_int8"], 3),
    }


# ---------------------------------------------------------------------------
# Steady-State 4K Decode Scaling Benchmark (B=1 & B=32; MPS, Host-RAM FP32/INT8, CPU)
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_steady_decode_3f(
    model: Phase3FLM,
    device: torch.device,
    context_len: int = 256,
    decode_steps: int = 16,
    batch_size: int = 1,
    warmup_steps: int = 4,
    repeats: int = 2,
    hostram_mode: str = "none",  # "none" | "fp32" | "int8"
) -> dict[str, float]:
    """Measure steady-state decode latency at context length `context_len` (pre-populating KV outside timer)."""
    was_training = model.training
    model.eval()
    total_len = context_len + warmup_steps + decode_steps
    dtype = model.tok_emb.weight.dtype
    cos, sin = model._get_rope(total_len, device)
    emb_w = model.tok_emb.weight

    use_eng = len(model.engram_modules) > 0
    max_n = max(model.cfg.engram_orders) if use_eng else 1
    pre_cpu = model.export_cpu_tables() if (use_eng and hostram_mode == "fp32") else None
    pre_cpu_i8 = model.export_cpu_tables_int8() if (use_eng and hostram_mode == "int8") else None

    g = torch.Generator(device="cpu").manual_seed(7777 + batch_size + context_len)
    step_toks = torch.randint(1, model.cfg.vocab_size, (batch_size, warmup_steps + decode_steps), generator=g)
    step_toks_dev = step_toks.to(device)
    use_cpu_toks = use_eng and hostram_mode in ("fp32", "int8")

    def _run_once() -> float:
        # Pre-populate KV caches to steady-state length `context_len` outside timer
        caches = [blk.attn.init_cache(batch_size, total_len, device, dtype) for blk in model.blocks]
        for c in caches:
            fill_len = min(context_len, int(c["cap"]))
            c["k"][:, :, :fill_len, :].normal_(0.0, 0.02)  # type: ignore[index]
            c["v"][:, :, :fill_len, :].normal_(0.0, 0.02)  # type: ignore[index]
            c["len"] = fill_len

        conv_bufs = {}
        if use_eng:
            for key, mod in model.engram_modules.items():
                conv_bufs[key] = (
                    torch.zeros(batch_size, model.cfg.dim, mod.conv_kernel - 1, device=device, dtype=dtype)
                    if mod.conv_weight is not None
                    else None
                )
        hist_dev = "cpu" if use_cpu_toks else device
        tok_hist = torch.full((batch_size, max(0, max_n - 1)), model.cfg.vocab_size, dtype=torch.int64, device=hist_dev)

        def _do_step(idx: int) -> None:
            pos = context_len + idx
            tok_d = step_toks_dev[:, idx : idx + 1]
            u = F.embedding(tok_d, emb_w)
            nonlocal tok_hist
            win = None
            if use_eng:
                cur_t = step_toks[:, idx : idx + 1] if use_cpu_toks else tok_d.to(torch.int64)
                win = torch.cat([tok_hist, cur_t], dim=1) if max_n > 1 else cur_t
                if max_n > 1:
                    tok_hist = win[:, 1:]
            for l, blk in enumerate(model.blocks):
                key = str(l)
                if use_eng and key in model.engram_modules:
                    u, conv_bufs[key] = model.engram_modules[key].forward_step(
                        u,
                        win,  # type: ignore[arg-type]
                        conv_bufs[key],
                        quant_ctx=None,
                        cpu_tables=pre_cpu.get(key) if pre_cpu is not None else None,
                        cpu_tables_int8=pre_cpu_i8.get(key) if pre_cpu_i8 is not None else None,
                    )
                u = blk.forward_step(u, pos, cos, sin, caches[l], None)
            _ = F.linear(model.final_norm(u), emb_w)

        for i in range(warmup_steps):
            _do_step(i)
        sync_device(device)
        t0 = time.perf_counter()
        for i in range(warmup_steps, warmup_steps + decode_steps):
            _do_step(i)
        sync_device(device)
        return (time.perf_counter() - t0) * 1000.0

    times = [_run_once() for _ in range(repeats)]
    times.sort()
    med_ms = times[len(times) // 2]
    ms_per_step = med_ms / decode_steps
    tok_per_s = (batch_size * decode_steps) / (med_ms / 1000.0)
    if was_training:
        model.train()
    return {
        "context_len": int(context_len),
        "batch_size": int(batch_size),
        "decode_steps": int(decode_steps),
        "hostram_mode": hostram_mode,
        "ms_per_step": round(ms_per_step, 3),
        "ms_per_tok_eff": round(ms_per_step / batch_size, 4),
        "tok_per_s": round(tok_per_s, 1),
    }


# ---------------------------------------------------------------------------
# Experiment 3F.4 — `weight-xray` Model Health Diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_weight_xray_3f(
    model: Phase3FLM,
    val_arr: np.memmap,
    device: torch.device,
    n_batches: int = 8,
    batch_size: int = 16,
    seq_len: int = 256,
) -> dict:
    """Inspect model health (`weight-xray`):
      1. Dead-unit fraction (SwiGLU gate post-SiLU near-zero neurons across val batches)
      2. Matrix singular-value effective rank (Shannon entropy of normalized singular values) per layer
      3. Residual / activation outlier kurtosis & max/p99 ratio per layer (explains W4A8 stability!)
      4. Per-layer RMS norm balance across depth
    """
    was_training = model.training
    model.eval()

    # 1. Singular-value effective rank & Frobenius norm per layer (CPU SVD for exact numerical precision)
    erank_by_layer: dict[str, dict[str, float]] = {}
    all_erank_ratios: list[float] = []
    for i, blk in enumerate(model.blocks):
        layer_e: dict[str, float] = {}
        mats = {
            "q_proj": blk.attn.q_proj.weight,
            "k_proj": blk.attn.k_proj.weight,
            "v_proj": blk.attn.v_proj.weight,
            "o_proj": blk.attn.o_proj.weight,
            "w_gate": blk.mlp.w_gate.weight,
            "w_up": blk.mlp.w_up.weight,
            "w_down": blk.mlp.w_down.weight,
        }
        for name, w in mats.items():
            s = torch.linalg.svdvals(w.detach().to("cpu").float())
            s = s[s > 1e-12]
            p = s / s.sum()
            ent = float(-(p * torch.log(p)).sum().item())
            erank = math.exp(ent)
            max_r = float(min(w.shape))
            ratio = erank / max(1.0, max_r)
            layer_e[f"{name}_erank"] = round(erank, 2)
            layer_e[f"{name}_erank_ratio"] = round(ratio, 4)
            all_erank_ratios.append(ratio)
        erank_by_layer[f"L{i}"] = layer_e

    # 2. Forward hooks for dead SwiGLU units, activation outlier kurtosis, max/p99, and per-layer norm balance
    L = len(model.blocks)
    M = model.cfg.mlp_hidden
    swiglu_max_abs = [torch.zeros(M, device=device) for _ in range(L)]
    swiglu_active_cnt = [torch.zeros(M, device=device) for _ in range(L)]
    total_tokens_seen = 0

    act_samples: list[list[np.ndarray]] = [[] for _ in range(L)]
    layer_rms_sum = [0.0 for _ in range(L)]

    hooks = []

    def _make_gate_hook(li: int):
        def _hook(_mod, _inp, out):
            # SiLU(w_gate(x))
            a = F.silu(out.detach().float()).abs()  # (B, T, M)
            flat = a.reshape(-1, M)
            swiglu_max_abs[li] = torch.maximum(swiglu_max_abs[li], flat.amax(dim=0))
            swiglu_active_cnt[li] += (flat > 1e-2).float().sum(dim=0)
        return _hook

    def _make_blk_hook(li: int):
        def _hook(_mod, _inp, out):
            of = out.detach().float()
            layer_rms_sum[li] += float(of.pow(2).mean().sqrt().item())
            # Subsample 4096 values per batch for exact kurtosis & max/p99
            flat = of.reshape(-1)
            step = max(1, flat.numel() // 4096)
            act_samples[li].append(flat[::step].cpu().numpy())
        return _hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.mlp.w_gate.register_forward_hook(_make_gate_hook(i)))
        hooks.append(blk.register_forward_hook(_make_blk_hook(i)))

    try:
        for b in range(n_batches):
            base = b * batch_size * seq_len
            x_np = np.stack([val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            _ = model(x)
            total_tokens_seen += int(x.numel())
    finally:
        for hk in hooks:
            hk.remove()

    if was_training:
        model.train()

    dead_unit_by_layer = {}
    outlier_by_layer = {}
    rms_by_layer = {}
    all_dead_strict = []
    all_dead_rare = []
    all_kurt = []
    all_max_p99 = []

    for i in range(L):
        # Strict dead: never exceeds 0.05 across 32,768 val tokens; rare-fire: active < 0.1% of tokens
        dead_strict = float((swiglu_max_abs[i] < 0.05).float().mean().item())
        dead_rare = float(((swiglu_active_cnt[i] / max(1, total_tokens_seen)) < 0.001).float().mean().item())
        dead_unit_by_layer[f"L{i}"] = {
            "dead_max_lt_0.05_frac": round(dead_strict, 5),
            "rare_fire_lt_0.1pct_frac": round(dead_rare, 5),
        }
        all_dead_strict.append(dead_strict)
        all_dead_rare.append(dead_rare)

        arr = np.concatenate(act_samples[i]).astype(np.float64)
        mu = float(arr.mean())
        sd = float(arr.std() + 1e-12)
        kurt = float(np.mean(((arr - mu) / sd) ** 4))  # Pearson kurtosis (Gaussian = 3.0)
        abs_arr = np.abs(arr)
        p99 = float(np.percentile(abs_arr, 99.0))
        mx = float(abs_arr.max())
        max_p99 = mx / max(1e-8, p99)
        outlier_by_layer[f"L{i}"] = {
            "kurtosis": round(kurt, 3),
            "max_abs": round(mx, 3),
            "p99_abs": round(p99, 3),
            "max_over_p99": round(max_p99, 3),
        }
        all_kurt.append(kurt)
        all_max_p99.append(max_p99)
        rms_by_layer[f"L{i}"] = round(layer_rms_sum[i] / max(1, n_batches), 4)

    rms_vals = list(rms_by_layer.values())
    return {
        "tokens_inspected": total_tokens_seen,
        "summary": {
            "mean_erank_ratio": round(float(np.mean(all_erank_ratios)), 4),
            "min_erank_ratio": round(float(np.min(all_erank_ratios)), 4),
            "mean_dead_strict_frac": round(float(np.mean(all_dead_strict)), 5),
            "mean_rare_fire_frac": round(float(np.mean(all_dead_rare)), 5),
            "mean_kurtosis": round(float(np.mean(all_kurt)), 3),
            "max_kurtosis": round(float(np.max(all_kurt)), 3),
            "mean_max_over_p99": round(float(np.mean(all_max_p99)), 3),
            "max_over_p99_peak": round(float(np.max(all_max_p99)), 3),
            "rms_growth_ratio_last_over_first": round(rms_vals[-1] / max(1e-8, rms_vals[0]), 3),
        },
        "erank_by_layer": erank_by_layer,
        "dead_units_by_layer": dead_unit_by_layer,
        "outliers_by_layer": outlier_by_layer,
        "layer_rms_balance": rms_by_layer,
    }
