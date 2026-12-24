"""Phase 3 — Gate 3D Architecture: DeepSeek Engram + HashTrace External Conditional Memory.

Implements strict causal O(1) multi-head hashed N-gram conditional memory (DeepSeek Engram,
arXiv:2601.07372) with HashTrace sizing controls (4x rows x 1/4x width at exact iso-table-bytes)
on top of the locked Phase 3 Micro-LM backbone (with optional Gate 3B+ promoted R=1 `direct_ag`).

Key guarantees:
  1. Bit-identical per-parameter name-seeded initialization on ALL shared backbone weights vs
     `Phase3LM` (Gate 3A) and `Phase3BPlusLM` (Gate 3B+ `direct_ag`).
  2. Overflow-free deterministic multiplicative-XOR N-gram hashing (`2-gram` + `3-gram`, optional
     `4-gram`) bit-identical across CPU and Apple Silicon MPS (`int64` strictly < 2^62).
  3. Strict zero-lookahead causality at T=256 (tokens t' > t never affect prefix <= t, including
     the causal depthwise Conv1d(k=4)) and exact streaming KV + N-gram-ring-buffer + conv-state
     sequential decode parity (< 1e-4 max logit diff at T=256).
  4. Honest zero-shot PTQ supporting BOTH `w4a8_ram8` (W4A8 backbone + per-row INT8 Engram RAM)
     AND `w4a8_all` (W4A8 backbone + per-row INT4 Engram RAM), plus `rs1_cq4` and `e8_4bit`.
  5. Real CPU host-RAM table offload benchmarking (`cpu` lookup + transfer into `mps` backbone)
     at both B=1 and B=32!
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
from math_for_llms.models import RMSNorm, _hadamard_matrix
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3a import (
    Phase3Config,
    Phase3GQA,
    Phase3QuantLinear,
    Phase3SwiGLU,
)


@dataclass
class Phase3DConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Gate 3B+ promoted R=1 minimal affine+gate
    use_direct_ag: bool = False
    # Gate 3D DeepSeek Engram + HashTrace external conditional memory
    use_engram: bool = False
    engram_layers: tuple[int, ...] = (1, 2)  # injected BEFORE blocks[l] (after L0 & L1)
    engram_orders: tuple[int, ...] = (2, 3)  # causal 2-gram + 3-gram
    engram_heads: int = 2  # H hash heads per N-gram order
    engram_num_rows: int = 65536  # M rows per table
    engram_table_dim: int = 32  # d_tab width per table
    engram_conv_kernel: int = 4  # causal short depthwise conv (DeepSeek Engram Eq. 5)
    engram_zero_init_scale: bool = True  # zero-init per-channel out_scale for exact step-0 parity


# ---------------------------------------------------------------------------
# Per-Row Symmetric Table Quantization (Exact O(1) Row-Local Host-RAM PTQ)
# ---------------------------------------------------------------------------

def quantize_row_sym_int(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-row symmetric signed INT quantization with FP16 per-row scales.

    Because scale is strictly row-local along dim=-1, applying this to retrieved rows
    `F.embedding(idx, table)` is bit-identical to quantizing the entire table upfront!
    """
    qmax = float((1 << (bits - 1)) - 1)  # 127 for INT8, 7 for INT4
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / qmax, torch.ones_like(amax))
    scale = scale.to(torch.float16).to(torch.float32)
    scale = torch.clamp(scale, min=1e-7)
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
    return q.to(x.dtype)


# ---------------------------------------------------------------------------
# Deterministic Overflow-Free Multi-Head Causal N-gram Hashing (CPU == MPS)
# ---------------------------------------------------------------------------

def _hash_primes_for_slot(layer_idx: int, order: int, head_idx: int) -> tuple[list[int], int]:
    """Generate deterministic distinct 28-bit odd multipliers + offset per (layer, order, head)."""
    mults: list[int] = []
    for k in range(order):
        digest = hashlib.sha256(f"engram_prime:{layer_idx}:{order}:{head_idx}:{k}".encode("utf-8")).digest()
        # 28-bit odd integer in [2^26, 2^28 - 1]: max sum for order<=4, V<=65536 is < 4*65537*2^28 < 2^46 << 2^62
        val = (int.from_bytes(digest[:4], "little") & 0x0FFFFFFF) | 0x04000001
        mults.append(val)
    off_digest = hashlib.sha256(f"engram_off:{layer_idx}:{order}:{head_idx}".encode("utf-8")).digest()
    offset = (int.from_bytes(off_digest[:4], "little") & 0x0FFFFFFF) | 1
    return mults, offset


def _finalize_hash31(h: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Overflow-free 31-bit avalanche finalizer (CPU & MPS bit-identical)."""
    h = h & 0x7FFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
    h = (h ^ (h >> 16)) % num_rows
    return h


def compute_causal_ngram_indices(
    tokens: torch.Tensor,
    order: int,
    mults: list[int],
    offset: int,
    num_rows: int,
    pad_id: int,
) -> torch.Tensor:
    """Compute strictly causal n-gram hash indices for sequence `tokens` (B, T).

    At position t, uses ONLY (x_{t-order+1}, ..., x_t) with left-padding `pad_id` for t < order - 1.
    """
    if order == 1:
        h = (tokens.to(torch.int64) + 1) * mults[0] + offset
        return _finalize_hash31(h, num_rows)
    padded = F.pad(tokens.to(torch.int64), (order - 1, 0), value=pad_id)  # (B, T + order - 1)
    T = tokens.shape[1]
    h = torch.full((tokens.shape[0], T), offset, dtype=torch.int64, device=tokens.device)
    for k in range(order):
        # k=0 is oldest token (t - order + 1), k=order-1 is current token (t)
        h = h + (padded[:, k : k + T] + 1) * mults[k]
    return _finalize_hash31(h, num_rows)


def compute_step_ngram_index(
    window: torch.Tensor,
    order: int,
    mults: list[int],
    offset: int,
    num_rows: int,
) -> torch.Tensor:
    """Compute exact n-gram hash index for a single streaming decode step from window (B, max_n)."""
    # Take the last `order` tokens in the window: oldest -> current
    sub = window[:, -order:].to(torch.int64)
    h = torch.full((window.shape[0],), offset, dtype=torch.int64, device=window.device)
    for k in range(order):
        h = h + (sub[:, k] + 1) * mults[k]
    return _finalize_hash31(h, num_rows)


# ---------------------------------------------------------------------------
# DeepSeek Engram Conditional Memory Module
# ---------------------------------------------------------------------------

class EngramModule(nn.Module):
    """DeepSeek Engram (arXiv:2601.07372) conditional memory layer with HashTrace sizing.

    Forward math:
      e_t      = concat_{n in orders, h in 0..H-1} E_{n,h}[hash_{n,h}(x_{t-n+1..t})]   (B, T, d_e)
      k_t      = W_k(e_t),   v_t = W_v(e_t)                                             (B, T, D)
      g_t      = sigmoid((RMSNorm_h(h_t) . RMSNorm_k(k_t)) / sqrt(D) + gate_bias)       (B, T, 1)
      v_tilde  = g_t * v_t                                                              (B, T, D)
      y_t      = SiLU(CausalDepthwiseConv1d_k(RMSNorm_v(v_tilde))) + v_tilde            (B, T, D)
      h_out    = h_t + out_scale * y_t
    """

    def __init__(self, cfg: Phase3DConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dim = cfg.dim
        self.vocab_size = cfg.vocab_size
        self.pad_id = cfg.vocab_size  # Distinct from real vocab [0, V-1]
        self.orders = tuple(cfg.engram_orders)
        self.num_heads = int(cfg.engram_heads)
        self.num_rows = int(cfg.engram_num_rows)
        self.table_dim = int(cfg.engram_table_dim)
        self.conv_kernel = int(cfg.engram_conv_kernel)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(cfg.dim))

        # Hash specs & external lookup tables
        self.table_specs: list[tuple[int, int, list[int], int]] = []
        tables = []
        for order in self.orders:
            for h_idx in range(self.num_heads):
                mults, offset = _hash_primes_for_slot(layer_idx, order, h_idx)
                self.table_specs.append((order, h_idx, mults, offset))
                emb = nn.Embedding(self.num_rows, self.table_dim)
                nn.init.normal_(emb.weight, mean=0.0, std=0.02)
                tables.append(emb)
        self.tables = nn.ModuleList(tables)
        self.n_tables = len(tables)
        self.d_e = self.n_tables * self.table_dim

        # Context-aware key/value projections (quantizable via Phase3QuantLinear!)
        self.w_k = Phase3QuantLinear(self.d_e, cfg.dim, bias=False, tag="engram_proj")
        self.w_v = Phase3QuantLinear(self.d_e, cfg.dim, bias=False, tag="engram_proj")
        self.norm_h = RMSNorm(cfg.dim)
        self.norm_k = RMSNorm(cfg.dim)
        self.norm_v = RMSNorm(cfg.dim)
        self.gate_bias = nn.Parameter(torch.zeros(1))

        # Causal depthwise Conv1d(k=4, bias=False), zero-init per DeepSeek Engram §2.2
        if self.conv_kernel > 1:
            self.conv_weight = nn.Parameter(torch.zeros(cfg.dim, 1, self.conv_kernel))
        else:
            self.conv_weight = None

        # Per-channel residual output scale (zero-init -> exact step-0 baseline parity!)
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

    def lookup_sequence(self, tokens: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        """Retrieve concatenated N-gram embeddings (B, T, d_e) with exact causality."""
        parts = []
        for tab, (order, _h_idx, mults, offset) in zip(self.tables, self.table_specs):
            idx = compute_causal_ngram_indices(tokens, order, mults, offset, self.num_rows, self.pad_id)
            tab_dev = tab.weight.device
            if tab_dev != idx.device:
                e_part = F.embedding(idx.to(tab_dev), tab.weight).to(tokens.device)
            else:
                e_part = F.embedding(idx, tab.weight)
            e_part = self._quantize_retrieved(e_part, quant_ctx)
            parts.append(e_part)
        return torch.cat(parts, dim=-1)

    def lookup_step(
        self,
        window: torch.Tensor,
        target_device: torch.device,
        quant_ctx: dict | None = None,
        cpu_tables: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Single-token O(1) lookup from streaming token window (B, max_n) -> (B, 1, d_e).

        If `cpu_tables` is provided, computes indices and gathers physically on CPU host RAM
        and transfers only the tiny (B, 1, d_e) retrieved tensor to `target_device`!
        """
        parts = []
        if cpu_tables is not None:
            win_cpu = window.to("cpu") if window.device.type != "cpu" else window
            for tab_w, (order, _h_idx, mults, offset) in zip(cpu_tables, self.table_specs):
                idx = compute_step_ngram_index(win_cpu, order, mults, offset, self.num_rows)  # (B,) on CPU
                e_part = F.embedding(idx, tab_w)  # (B, table_dim) on CPU host RAM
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
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        e = self.lookup_sequence(tokens, quant_ctx)
        k = self.w_k(e, quant_ctx)
        v = self.w_v(e, quant_ctx)

        hn = self.norm_h(h).float()
        kn = self.norm_k(k).float()
        gate_logits = (hn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias.float()
        g = torch.sigmoid(gate_logits).to(h.dtype)  # (B, T, 1)

        v_tilde = g * v
        if self.conv_weight is not None:
            vn = self.norm_v(v_tilde).transpose(1, 2)  # (B, D, T)
            vn_pad = F.pad(vn, (self.conv_kernel - 1, 0))
            conv_out = F.conv1d(vn_pad, self.conv_weight, bias=None, groups=self.dim).transpose(1, 2)
            y = F.silu(conv_out) + v_tilde
        else:
            y = v_tilde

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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact streaming single-token step: h_step (B, 1, D), conv_buf (B, D, k-1)."""
        e = self.lookup_step(window, h_step.device, quant_ctx=quant_ctx, cpu_tables=cpu_tables)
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
            vn = self.norm_v(v_tilde).transpose(1, 2)  # (B, D, 1)
            full_buf = torch.cat([conv_buf, vn], dim=2)  # (B, D, k)
            # Exact depthwise conv dot product along kernel axis
            w = self.conv_weight.squeeze(1).unsqueeze(0)  # (1, D, k)
            conv_out = (full_buf * w).sum(dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, D)
            new_buf = full_buf[:, :, 1:]  # shift ring buffer
            y = F.silu(conv_out) + v_tilde
        else:
            y = v_tilde

        out = h_step + self.out_scale.view(1, 1, -1) * y
        return out, new_buf


# ---------------------------------------------------------------------------
# Phase 3D Block & Language Model
# ---------------------------------------------------------------------------

class Phase3DBlock(nn.Module):
    """Exact Phase 3 backbone block + optional Gate 3B+ promoted R=1 `direct_ag`."""

    def __init__(self, cfg: Phase3DConfig):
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

    def forward_kv_step(
        self,
        h: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        quant_ctx: dict | None,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            h_n1 = self.norm1(h)
            q, k, v = self.attn.project_qkv_pos(h_n1, pos, cos, sin, quant_ctx)
            k_cache[:, :, pos : pos + 1, :] = k
            v_cache[:, :, pos : pos + 1, :] = v
            h = h + self.attn.attend_cached(q, k_cache[:, :, : pos + 1, :], v_cache[:, :, : pos + 1, :], quant_ctx)
            h = h + self.mlp(self.norm2(h), quant_ctx)
            return h
        sh1, sc1, g1, sh2, sc2, g2 = [self.direct_ag[i].view(1, 1, -1) for i in range(6)]
        h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
        q, k, v = self.attn.project_qkv_pos(h_n1, pos, cos, sin, quant_ctx)
        k_cache[:, :, pos : pos + 1, :] = k
        v_cache[:, :, pos : pos + 1, :] = v
        h = h + (1.0 + g1) * self.attn.attend_cached(q, k_cache[:, :, : pos + 1, :], v_cache[:, :, : pos + 1, :], quant_ctx)
        h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
        h = h + (1.0 + g2) * self.mlp(h_n2, quant_ctx)
        return h


class Phase3DLM(nn.Module):
    def __init__(self, cfg: Phase3DConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([Phase3DBlock(cfg) for _ in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        if cfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule(cfg, layer_idx=l) for l in cfg.engram_layers
            })
        else:
            self.engram_modules = nn.ModuleDict()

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
        raw = override_mode if override_mode is not None else "none"
        # Map Gate 3D PTQ modes cleanly to (backbone_mode, engram_table_mode)
        if raw == "none":
            bb_mode, tab_mode = "none", "none"
        elif raw in ("w4a8", "w4a8_ram8"):
            bb_mode, tab_mode = "w4a8", "int8"
        elif raw == "w4a8_all":
            bb_mode, tab_mode = "w4a8", "int4"
        elif raw == "rs1_cq4":
            bb_mode, tab_mode = "rs1_cq4", "int8"
        elif raw == "e8_4bit":
            bb_mode, tab_mode = "e8_4bit", "int8"
        elif raw == "rs1_cq4_all4":
            bb_mode, tab_mode = "rs1_cq4", "int4"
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
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, torch.Tensor]]:
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        h = F.embedding(tokens, emb_w)

        gates: dict[int, torch.Tensor] = {}
        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                if return_gates:
                    h, g = self.engram_modules[key](h, tokens, qctx, return_gate=True)
                    gates[l] = g
                else:
                    h = self.engram_modules[key](h, tokens, qctx, return_gate=False)
            h = blk(h, self.rope_cos, self.rope_sin, qctx)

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
    ) -> torch.Tensor:
        """Exact step-by-step causal KV-cache + streaming N-gram ring-buffer + conv-state decode.

        When `cpu_offload_tables=True`, Engram tables physically live on CPU host RAM and only
        the tiny retrieved (B, 1, d_e) vectors cross to `tokens.device` on every token!
        """
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        L = self.cfg.layers
        dev = tokens.device
        x_all = F.embedding(tokens, emb_w)
        dtype = x_all.dtype

        k_caches = [torch.empty(B, self.cfg.kv_heads, T, self.cfg.head_dim, device=dev, dtype=dtype) for _ in range(L)]
        v_caches = [torch.empty(B, self.cfg.kv_heads, T, self.cfg.head_dim, device=dev, dtype=dtype) for _ in range(L)]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=dev, dtype=dtype)

        # Streaming N-gram token ring buffer & causal depthwise conv state
        use_eng = engram_enabled and len(self.engram_modules) > 0
        max_n = max(self.cfg.engram_orders) if use_eng else 1
        pad_id = self.cfg.vocab_size
        tok_hist = torch.full((B, max(0, max_n - 1)), pad_id, dtype=torch.int64, device=dev) if use_eng else None

        conv_bufs: dict[str, torch.Tensor | None] = {}
        cpu_tab_map: dict[str, list[torch.Tensor] | None] = {}
        if use_eng:
            for key, mod in self.engram_modules.items():
                if mod.conv_weight is not None:
                    conv_bufs[key] = torch.zeros(B, self.cfg.dim, mod.conv_kernel - 1, device=dev, dtype=dtype)
                else:
                    conv_bufs[key] = None
                if pre_cpu_tables is not None:
                    cpu_tab_map[key] = pre_cpu_tables.get(key)
                elif cpu_offload_tables:
                    cpu_tab_map[key] = [tab.weight.detach().to("cpu").contiguous() for tab in mod.tables]
                else:
                    cpu_tab_map[key] = None

        # Pre-extract tokens on CPU once when benchmarking realistic CPU host-RAM decode
        tokens_cpu = tokens.to("cpu") if (use_eng and (cpu_offload_tables or pre_cpu_tables is not None)) else None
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
                    )
                u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, k_caches[l], v_caches[l], qctx)

            ht = self.final_norm(u)
            if qctx["mode"] == "w4a8":
                ht = quantize_a8_per_token(ht)
            logits_out[:, t : t + 1, :] = F.linear(ht, emb_w)

        return logits_out

    def export_cpu_tables(self) -> dict[str, list[torch.Tensor]]:
        """Materialize contiguous CPU host-RAM copies of all Engram tables for offload benchmarks."""
        return {
            key: [tab.weight.detach().to("cpu").contiguous() for tab in mod.tables]
            for key, mod in self.engram_modules.items()
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def engram_table_param_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if "engram_modules." in n and ".tables." in n
        )

    def engram_proj_param_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if "engram_modules." in n and ".tables." not in n
        )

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
        if self.cfg.use_engram:
            eng_diag = {}
            for key, mod in self.engram_modules.items():
                tab_rms = [round(float(t.weight.detach().float().pow(2).mean().sqrt().item()), 5) for t in mod.tables]
                eng_diag[f"L{key}"] = {
                    "out_scale_rms": round(float(mod.out_scale.detach().float().pow(2).mean().sqrt().item()), 5),
                    "out_scale_mean": round(float(mod.out_scale.detach().float().mean().item()), 5),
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
# Deterministic Per-Parameter Name-Seeded Init Parity (Matches Gate 3A/3B/3B+!)
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_3d_name_seeded(model: Phase3DLM, seed: int) -> None:
    """Bit-identical initialization on all shared weights vs Gate 3A/3B/3B+."""
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale":
            p.zero_()
        elif "direct_ag" in name:
            p.zero_()
        elif "conv_weight" in name:
            # DeepSeek Engram §2.2: zero-init causal depthwise conv
            p.zero_()
        elif "gate_bias" in name:
            p.zero_()
        elif "out_scale" in name:
            if model.cfg.engram_zero_init_scale:
                p.zero_()
            else:
                p.fill_(1.0)
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32)
            w.normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


# ---------------------------------------------------------------------------
# Honest Edge Accounting: Active Params, External RAM Bytes, Active MACs, KV/State
# ---------------------------------------------------------------------------

def compute_exact_accounting_3d(cfg: Phase3DConfig) -> dict[str, float]:
    """Compute exact active MACs (with & without lm_head), backbone/table bytes, and KV/state."""
    D = cfg.dim
    L = cfg.layers
    H = cfg.heads
    KVH = cfg.kv_heads
    Dh = cfg.head_dim
    M = cfg.mlp_hidden
    T = cfg.seq_len
    V = cfg.vocab_size

    attn_lin = D * (H * Dh + 2 * KVH * Dh + H * Dh)
    attn_sdpa = T * H * Dh
    mlp_lin = 3 * D * M
    blocks_fwd = L * (attn_lin + attn_sdpa + mlp_lin)
    lm_head_fwd = D * V

    engram_fwd = 0.0
    n_eng_layers = len(cfg.engram_layers) if cfg.use_engram else 0
    n_tables_per_layer = (len(cfg.engram_orders) * cfg.engram_heads) if cfg.use_engram else 0
    total_tables = n_eng_layers * n_tables_per_layer
    d_e = n_tables_per_layer * cfg.engram_table_dim
    total_table_rows = total_tables * cfg.engram_num_rows
    engram_table_params = total_table_rows * cfg.engram_table_dim

    if cfg.use_engram:
        # Per Engram layer: W_k (d_e*D) + W_v (d_e*D) + gate dot (D) + depthwise conv (k*D)
        conv_macs = cfg.engram_conv_kernel * D if cfg.engram_conv_kernel > 1 else 0
        per_eng_layer = 2 * d_e * D + D + conv_macs
        engram_fwd = float(n_eng_layers * per_eng_layer)

    total_no_head = blocks_fwd + engram_fwd
    total_with_head = total_no_head + lm_head_fwd
    # Standard 3x (fwd + bwd) for dense active ops; table lookups have O(1) sparse grad scatter
    train_macs = 3.0 * total_with_head

    # External host-RAM bytes including exact per-row FP16 scale overhead (2 bytes/row)
    scale_bytes = total_table_rows * 2.0
    tab_mib_fp32 = (engram_table_params * 4.0) / 1048576.0
    tab_mib_fp16 = (engram_table_params * 2.0) / 1048576.0
    tab_mib_int8 = (engram_table_params * 1.0 + scale_bytes) / 1048576.0
    tab_mib_int4 = (engram_table_params * 0.5 + scale_bytes) / 1048576.0

    # KV cache + constant O(1) streaming Engram state per sequence
    kv_bytes_per_tok_fp16 = L * 2 * KVH * Dh * 2
    max_n = max(cfg.engram_orders) if cfg.use_engram else 1
    conv_state_elems = n_eng_layers * D * max(0, cfg.engram_conv_kernel - 1) if cfg.use_engram else 0
    engram_state_bytes_per_seq_fp16 = conv_state_elems * 2 + max(0, max_n - 1) * 4

    return {
        "blocks_fwd_macs": float(blocks_fwd),
        "engram_fwd_macs": float(engram_fwd),
        "lm_head_fwd_macs": float(lm_head_fwd),
        "infer_decode_macs_no_head": float(total_no_head),
        "infer_decode_macs_with_head": float(total_with_head),
        "total_fwd_macs": float(total_with_head),
        "lm_head_frac": round(float(lm_head_fwd / max(1.0, total_with_head)), 4),
        "engram_mac_overhead_pct": round(100.0 * engram_fwd / max(1.0, blocks_fwd + lm_head_fwd), 3),
        "train_macs_per_tok": float(train_macs),
        "kv_bytes_per_tok_fp16": float(kv_bytes_per_tok_fp16),
        "engram_state_bytes_per_seq_fp16": float(engram_state_bytes_per_seq_fp16),
        "engram_total_tables": float(total_tables),
        "engram_total_rows": float(total_table_rows),
        "engram_table_params": float(engram_table_params),
        "engram_table_mib_fp32": round(tab_mib_fp32, 3),
        "engram_table_mib_fp16": round(tab_mib_fp16, 3),
        "engram_table_mib_int8": round(tab_mib_int8, 3),
        "engram_table_mib_int4": round(tab_mib_int4, 3),
    }


# ---------------------------------------------------------------------------
# Decode Latency & Throughput Benchmarking (B=1 & B=32; MPS, Host-RAM, CPU)
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_decode_3d(
    model: Phase3DLM,
    device: torch.device,
    batch_size: int = 1,
    seq_len: int = 64,
    warmup_toks: int = 8,
    repeats: int = 3,
    cpu_offload_tables: bool = False,
) -> dict[str, float]:
    """Measure median KV-cached decode latency & throughput for B=1 or B=32 (with real CPU host-RAM offload)."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(999 + batch_size)
    tokens = torch.randint(1, model.cfg.vocab_size, (batch_size, seq_len), generator=g).to(device)
    pre_cpu = model.export_cpu_tables() if (cpu_offload_tables and model.cfg.use_engram) else None

    _ = model.forward_kv_sequential(tokens[:, :warmup_toks], cpu_offload_tables=cpu_offload_tables, pre_cpu_tables=pre_cpu)
    sync_device(device)

    times_ms = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        _ = model.forward_kv_sequential(tokens, cpu_offload_tables=cpu_offload_tables, pre_cpu_tables=pre_cpu)
        sync_device(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]

    if was_training:
        model.train()
    return {
        "device": device.type,
        "cpu_offload_tables": bool(cpu_offload_tables),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "repeats": repeats,
        "total_ms": round(med_ms, 2),
        "ms_per_step": round(med_ms / max(1, seq_len), 3),
        "tok_per_s": round((batch_size * seq_len) / max(1e-6, med_ms / 1000.0), 1),
    }
