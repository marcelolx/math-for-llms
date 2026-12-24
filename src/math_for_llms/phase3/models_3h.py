"""Phase 3 — Gate 3H `FWEM-Mini` + Sparse/Forget-Gated Store + Dual Verbatim Architecture.

Faithfully implements MIT `FWEM` (arXiv:2612.27029, Apache-2.0 — zero test-time gradients,
trained with HybridMuon) at micro scale (`~6M` 6L d=256 backbone + exact `1.500 MiB` FP32
blank 2-layer MLP external store `M=768, D=256`) plus our 3 Gate 3H upgrades:

  1. `3h_window_only`        : Pure 6L QK-Norm RoPE GQA + SwiGLU causal LM (zero external store).
  2. `3h_fwem_vanilla`       : MIT external blank 2-layer MLP store `y = q + W2 GELU(W1 RMSNorm(q))`
                               (`W1` unit-L2 orthonormal init + bank-token adaptation, `W2 = 0`
                               exact zero init per episode), zero test-time gradients, dense
                               additive FWP write `W2 ← W2 + dW2`, memory-as-a-modality `<memory>`
                               token injection + learned contextual read gate.
  3. `3h_fwem_forget_sparse` : Upgrade A — top-`k` (`k=24/768 = 3.1%` active neurons!) sparse
                               neuron write masking + content-conditioned forget/overwrite gate
                               `beta in (0, 1)` implementing delta-rule erasure of stale values
                               along active neurons:
                                 `dW2 = phi_n^T (cg * v_next - beta * (phi_s @ W2))`
                               Untouched neurons keep exact `1.0` retention across 8+ OOD chunks;
                               re-stated entities cleanly overwrite stale facts!
  4. `3h_fwem_plus_verbatim` : Upgrade C — pairs the `1.500 MiB` FWEM episodic gist store with a
                               tiny `5.00 KiB` (256-slot open-addressed) deterministic 2-gram
                               `VerbatimHashStore` populated strictly at chunk-eviction time
                               (zero query-time chunk access; cleared completely under `Mem-Off`!).
                               Retrieved verbatim embeddings are injected into the LM token stream
                               as `<verbatim_0..5>` tokens so decoding remains 100% neural!

Guardrails:
  - Native PyTorch `F.scaled_dot_product_attention(..., enable_gqa=True)` everywhere (closing
    Gate 3C REVIEW_3C.md H2 `repeat_interleave` bug from Day 0!).
  - Exact `Mem-On` vs `Mem-Off` evaluation (`W1 = W1_init`, `W2 = 0`, empty verbatim store) on
    the exact same weights (`arXiv:2612.20740`).
  - Supports FP32 / FP16 / INT8 external store quantization (`1.500 -> 0.750 -> 0.378 MiB`) both
    per-chunk and post-write, plus zero-shot W4A8 PTQ on the slow backbone weights.
  - Per-parameter SHA-256 name-seeded initialization guarantees exact init parity across all arms.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import RMSNorm, apply_rope
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
)
from math_for_llms.phase3.tasks_3h import (
    CODE_LEN,
    PAD_ID,
    REL_CODE,
    VOCAB_SIZE,
)


@dataclass
class Phase3HConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 256
    dim: int = 256
    layers: int = 6
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 768
    rope_theta: float = 10000.0
    # FWEM external store (D=256, M=768 -> exact 1.500 MiB FP32, 0.750 MiB FP16, 0.378 MiB INT8)
    use_fwem: bool = False
    store_neurons: int = 768
    store_banks: int = 32        # G = 768 // 32 = 24 neurons per bank token
    # Upgrade A: Forget-gated sparse top-k store
    use_forget_sparse: bool = False
    topk_neurons: int = 24       # 24 / 768 = 3.125% sparse neuron writes & reads
    forget_init_bias: float = 2.0
    # Upgrade C: Dual Verbatim exact-key hash store (populated at eviction time ONLY)
    use_verbatim_store: bool = False
    verbatim_slots: int = 256    # 256 x (8B key + 12B vals) = 5,120 B = 5.00 KiB
    # Read gate MLP hidden dim
    gate_hidden: int = 128


def _rms_norm_no_param(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def quantize_store_tensor(t: torch.Tensor, mode: str) -> torch.Tensor:
    """Quantize external episodic fast-weight store tensor (`fp32` / `fp16` / `int8` per-neuron)."""
    if mode in ("fp32", "none"):
        return t
    if mode == "fp16":
        return t.to(torch.float16).to(t.dtype)
    if mode == "int8":
        tf = t.float()
        amax = tf.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax))
        scale = scale.to(torch.float16).to(torch.float32).clamp(min=1e-7)
        q = torch.clamp(torch.round(tf / scale), -127.0, 127.0) * scale
        return q.to(t.dtype)
    raise ValueError(f"Unknown store precision mode: {mode}")


class QuantLinear3H(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        if quant_ctx is not None and quant_ctx["mode"] != "none":
            w = apply_phase3_weight_quant(self.weight, quant_ctx)
            xin = quantize_a8_per_token(x) if quant_ctx["mode"] == "w4a8" else x
            return F.linear(xin, w, self.bias)
        return F.linear(x, self.weight, self.bias)


class GQA3H(nn.Module):
    """QK-RMSNorm RoPE Causal GQA using native PyTorch `enable_gqa=True` (zero KV copy!)."""

    def __init__(self, cfg: Phase3HConfig):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.use_gqa = cfg.heads != cfg.kv_heads

        self.q_proj = QuantLinear3H(cfg.dim, cfg.heads * cfg.head_dim)
        self.k_proj = QuantLinear3H(cfg.dim, cfg.kv_heads * cfg.head_dim)
        self.v_proj = QuantLinear3H(cfg.dim, cfg.kv_heads * cfg.head_dim)
        self.o_proj = QuantLinear3H(cfg.heads * cfg.head_dim, cfg.dim)
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(apply_rope(q, cos, sin))
        k = self.k_norm(apply_rope(k, cos, sin))

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)
        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx)


class SwiGLU3H(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_gate = QuantLinear3H(dim, hidden)
        self.w_up = QuantLinear3H(dim, hidden)
        self.w_down = QuantLinear3H(hidden, dim)

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x, quant_ctx)) * self.w_up(x, quant_ctx), quant_ctx)


class Block3H(nn.Module):
    def __init__(self, cfg: Phase3HConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = GQA3H(cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = SwiGLU3H(cfg.dim, cfg.mlp_hidden)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), cos, sin, quant_ctx)
        h = h + self.mlp(self.norm2(h), quant_ctx)
        return h


# ---------------------------------------------------------------------------
# External Blank 2-Layer MLP Fast-Weight Store (MIT FWEM, arXiv:2612.27029)
# ---------------------------------------------------------------------------

@dataclass
class FWEMStoreState:
    w1: torch.Tensor                              # (B, M, D)
    w2_t: torch.Tensor                            # (B, M, D)  -- W2^T
    forget_mean: float = 0.0
    write_gate_mean: float = 0.0
    active_neuron_frac: float = 1.0
    verbatim_keys: torch.Tensor | None = None     # (B, S) int64 (-1 = empty)
    verbatim_vals: torch.Tensor | None = None     # (B, S, CODE_LEN) int64


def make_fixed_orthonormal_w1(m: int, d: int, seed: int = 314159) -> torch.Tensor:
    """Create fixed random unit-L2-norm orthonormal-block W1_init of shape (M, D)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    blocks = []
    rem = m
    while rem > 0:
        n = min(rem, d)
        mat = torch.randn(d, d, generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(mat)
        blocks.append(q[:n, :])
        rem -= n
    return F.normalize(torch.cat(blocks, dim=0), p=2, dim=-1)


def _hash_2gram(t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
    return (t0.to(torch.int64) * 1000003) ^ (t1.to(torch.int64) * 2654435761)


class VerbatimHashStore:
    """Fixed-size episodic exact-key hash table (256 slots = 5.00 KiB), populated ONLY at eviction."""

    @staticmethod
    def init_blank(batch_size: int, n_slots: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        keys = torch.full((batch_size, n_slots), -1, dtype=torch.int64, device=device)
        vals = torch.full((batch_size, n_slots, CODE_LEN), PAD_ID, dtype=torch.int64, device=device)
        return keys, vals

    @staticmethod
    def write_evicted_chunk(
        chunk_tokens: torch.Tensor,
        keys: torch.Tensor,
        vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = chunk_tokens.shape
        n_slots = keys.shape[1]
        max_pos = L - (2 + CODE_LEN) + 1
        if max_pos <= 0:
            return keys, vals
        rel_mask = chunk_tokens[:, :max_pos] == REL_CODE
        nz = rel_mask.nonzero(as_tuple=False)
        if nz.numel() == 0:
            return keys, vals
        b_idx = nz[:, 0]
        p_idx = nz[:, 1]
        order = torch.argsort(p_idx, stable=True)
        b_idx = b_idx[order]
        p_idx = p_idx[order]
        t0 = chunk_tokens[b_idx, p_idx]
        t1 = chunk_tokens[b_idx, p_idx + 1]
        h = _hash_2gram(t0, t1)
        slot = torch.remainder(h.abs(), n_slots)
        offsets = torch.arange(2, 2 + CODE_LEN, device=chunk_tokens.device)
        code_toks = chunk_tokens[b_idx.unsqueeze(1), p_idx.unsqueeze(1) + offsets.unsqueeze(0)]
        keys = keys.clone()
        vals = vals.clone()
        for idx in range(b_idx.numel()):
            bi = int(b_idx[idx].item())
            hi = int(h[idx].item())
            si = int(slot[idx].item())
            for p in range(8):
                pos = (si + p) % n_slots
                cur_k = int(keys[bi, pos].item())
                if cur_k == -1 or cur_k == hi:
                    keys[bi, pos] = hi
                    vals[bi, pos] = code_toks[idx]
                    break
            else:
                keys[bi, si] = hi
                vals[bi, si] = code_toks[idx]
        return keys, vals

    @staticmethod
    def read_keys(
        query_keys: torch.Tensor,
        keys: torch.Tensor,
        vals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, Q, _ = query_keys.shape
        n_slots = keys.shape[1]
        h = _hash_2gram(query_keys[..., 0], query_keys[..., 1])
        slot0 = torch.remainder(h.abs(), n_slots)
        hit = torch.zeros((B, Q), dtype=torch.bool, device=query_keys.device)
        found = torch.full((B, Q, CODE_LEN), PAD_ID, dtype=torch.int64, device=query_keys.device)
        for p in range(8):
            pos = (slot0 + p) % n_slots
            stored_h = torch.gather(keys, 1, pos)
            matched = (~hit) & (stored_h == h) & (stored_h != -1)
            if matched.any():
                pos_exp = pos.unsqueeze(-1).expand(B, Q, CODE_LEN)
                cand = torch.gather(vals, 1, pos_exp)
                found = torch.where(matched.unsqueeze(-1), cand, found)
                hit = hit | matched
        return hit, found


# ---------------------------------------------------------------------------
# Full Phase3HLM
# ---------------------------------------------------------------------------

class Phase3HLM(nn.Module):
    def __init__(self, cfg: Phase3HConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.store_neurons % cfg.store_banks == 0
        self.group_size = cfg.store_neurons // cfg.store_banks

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.05)

        self.blocks = nn.ModuleList([Block3H(cfg) for _ in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        t = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        self.register_buffer("rope_cos", torch.cos(ang), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang), persistent=False)

        if cfg.use_fwem:
            # Fixed blank store W1_init (unit-L2 orthonormal rows, NEVER mutated in slow weights!)
            self.register_buffer(
                "w1_init",
                make_fixed_orthonormal_w1(cfg.store_neurons, cfg.dim, seed=314159),
                persistent=True,
            )

            # MIT FWEM neuron-bank tokens for store state visibility & bounded W1 adaptation
            self.bank_pos = nn.Parameter(torch.randn(cfg.store_banks, cfg.dim) * 0.02)
            self.pool_w1 = nn.Parameter(torch.full((self.group_size,), 1.0 / self.group_size))
            self.pool_w2 = nn.Parameter(torch.full((self.group_size,), 1.0 / self.group_size))
            self.w_enc_1 = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_enc_2 = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_dw1_k = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_dw1_g = nn.Linear(cfg.dim, self.group_size, bias=True)

            # Strictly causal compositional key-query encoder: (x0_{t-1}, x0_t, h_t) -> key/query
            # Prevents global-attention blurring across filler tokens while staying 100% causal!
            self.w_x0_prev = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_x0_curr = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_h_ctx = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_key_out = QuantLinear3H(cfg.dim, cfg.dim)

            # Value write & memory read projections (memory-as-a-modality)
            self.w_val = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_out = QuantLinear3H(cfg.dim, cfg.dim)
            self.w_write_gate = nn.Linear(cfg.dim, 1, bias=True)

            if cfg.use_forget_sparse:
                self.w_forget = nn.Linear(cfg.dim, 1, bias=True)
            else:
                self.w_forget = None

            self.read_scale = nn.Parameter(torch.tensor(1.0))
            self.key_temp = nn.Parameter(torch.tensor(4.0))
            self.no_mem_tok = nn.Parameter(torch.randn(cfg.dim) * 0.02)

            # Contextual read-gate policy head: h_ans -> logit(p_mem)
            self.gate_fc1 = nn.Linear(cfg.dim, cfg.gate_hidden, bias=True)
            self.gate_fc2 = nn.Linear(cfg.gate_hidden, 1, bias=True)

            # Upgrade C: Verbatim exact-key modality projection (neural decoding, zero Python return!)
            if cfg.use_verbatim_store:
                self.verb_pos = nn.Parameter(torch.randn(CODE_LEN, cfg.dim) * 0.02)
                self.verb_proj = QuantLinear3H(cfg.dim, cfg.dim)
                self.verb_empty_tok = nn.Parameter(torch.randn(CODE_LEN, cfg.dim) * 0.02)
                self.verb_scale = nn.Parameter(torch.tensor(0.5))
            else:
                self.verb_pos = None
                self.verb_proj = None
                self.verb_empty_tok = None
                self.verb_scale = None

    def quant_ctx(self, override_mode: str | None = None) -> dict:
        return {"mode": override_mode if override_mode is not None else "none"}

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def backbone_param_count(self) -> int:
        return (
            self.tok_emb.weight.numel()
            + sum(p.numel() for p in self.blocks.parameters())
            + sum(p.numel() for p in self.final_norm.parameters())
        )

    def store_bytes_accounting(self) -> dict[str, float | int]:
        if not self.cfg.use_fwem:
            return {"store_floats": 0, "fp32_mib": 0.0, "fp16_mib": 0.0, "int8_mib": 0.0, "verbatim_kib": 0.0}
        m, d = self.cfg.store_neurons, self.cfg.dim
        n_floats = 2 * m * d
        fp32_b = n_floats * 4
        fp16_b = n_floats * 2
        int8_b = n_floats * 1 + 2 * m * 2  # per-neuron INT8 + FP16 scale
        verb_b = self.cfg.verbatim_slots * (8 + CODE_LEN * 2) if self.cfg.use_verbatim_store else 0
        return {
            "store_floats": n_floats,
            "fp32_bytes": fp32_b,
            "fp16_bytes": fp16_b,
            "int8_bytes": int8_b,
            "fp32_mib": round(fp32_b / (1024.0 * 1024.0), 4),
            "fp16_mib": round(fp16_b / (1024.0 * 1024.0), 4),
            "int8_mib": round(int8_b / (1024.0 * 1024.0), 4),
            "verbatim_bytes": verb_b,
            "verbatim_kib": round(verb_b / 1024.0, 3),
        }

    def forward_blocks(self, x: torch.Tensor, qctx: dict | None = None) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, qctx)
        return self.final_norm(h)

    def lm_logits(self, h: torch.Tensor, qctx: dict | None = None) -> torch.Tensor:
        w = self.tok_emb.weight
        if qctx is not None and qctx["mode"] != "none":
            w = apply_phase3_weight_quant(w, qctx)
            h_in = quantize_a8_per_token(h) if qctx["mode"] == "w4a8" else h
            return F.linear(h_in, w)
        return F.linear(h, w)

    def _extract_keys(self, x_emb: torch.Tensor, h: torch.Tensor, qctx: dict | None = None) -> torch.Tensor:
        """Strictly causal compositional key from `(x0_{t-1}, x0_t, h_t)`."""
        x_prev = torch.zeros_like(x_emb)
        x_prev[:, 1:, :] = x_emb[:, :-1, :]
        z = (
            self.w_x0_prev(_rms_norm_no_param(x_prev), qctx)
            + self.w_x0_curr(_rms_norm_no_param(x_emb), qctx)
            + self.w_h_ctx(h, qctx)
        )
        return _rms_norm_no_param(self.w_key_out(F.gelu(z), qctx))

    # -----------------------------------------------------------------------
    # External Episodic Store Init & Write (ZERO test-time backprop!)
    # -----------------------------------------------------------------------

    def init_blank_store(self, batch_size: int, device: torch.device) -> FWEMStoreState:
        w1 = self.w1_init.unsqueeze(0).expand(batch_size, -1, -1).clone()
        w2_t = torch.zeros_like(w1)
        v_keys, v_vals = (None, None)
        if self.cfg.use_verbatim_store:
            v_keys, v_vals = VerbatimHashStore.init_blank(batch_size, self.cfg.verbatim_slots, device)
        return FWEMStoreState(w1=w1, w2_t=w2_t, verbatim_keys=v_keys, verbatim_vals=v_vals)

    def _embed_store_banks(self, store: FWEMStoreState, qctx: dict | None = None) -> torch.Tensor:
        B = store.w1.shape[0]
        Nb, G, D = self.cfg.store_banks, self.group_size, self.cfg.dim
        w1_b = store.w1.view(B, Nb, G, D)
        w2_b = store.w2_t.view(B, Nb, G, D)
        s1 = torch.einsum("bngd,g->bnd", w1_b, self.pool_w1)
        s2 = torch.einsum("bngd,g->bnd", w2_b, self.pool_w2)
        return self.bank_pos.unsqueeze(0) + self.w_enc_1(s1, qctx) + self.w_enc_2(s2, qctx)

    def write_chunk(
        self,
        chunk_tokens: torch.Tensor,
        store: FWEMStoreState,
        qctx: dict | None = None,
        store_precision: str = "fp32",
    ) -> FWEMStoreState:
        """Evict one chunk into the external FWEM store via ONE LM forward pass (0 test-time grads!)."""
        B, Lc = chunk_tokens.shape
        Nb, G, D = self.cfg.store_banks, self.group_size, self.cfg.dim

        chunk_emb = self.tok_emb(chunk_tokens)
        bank_emb = self._embed_store_banks(store, qctx)
        h_all = self.forward_blocks(torch.cat([chunk_emb, bank_emb], dim=1), qctx)
        hc = h_all[:, :Lc, :]
        hb = h_all[:, Lc:, :]

        # Bounded bank-level adaptation of W1 (keeps W1 unit-L2-norm & OOD-stable across 8+ chunks!)
        dw1_dir = _rms_norm_no_param(self.w_dw1_k(hb, qctx))              # (B, Nb, D)
        dw1_g = torch.tanh(self.w_dw1_g(hb)) * 0.005                      # (B, Nb, G)
        dw1 = (dw1_dir.unsqueeze(2) * dw1_g.unsqueeze(-1)).reshape(B, self.cfg.store_neurons, D)
        w1_next = F.normalize(store.w1 + dw1, p=2, dim=-1)

        # Shift-by-1 causal FWP write into W2: key = (x_{t-2}, x_{t-1}, h_{t-1}), val = emb(x_t)!
        ck = self._extract_keys(chunk_emb, hc, qctx)[:, :-1, :]           # (B, Lc-1, D)
        v_next = self.w_val(_rms_norm_no_param(chunk_emb[:, 1:, :]), qctx)
        cg = torch.sigmoid(self.w_write_gate(hc[:, :-1, :]))              # (B, Lc-1, 1)

        temp = F.softplus(self.key_temp).clamp(1.0, 10.0)
        z = torch.einsum("bld,bmd->blm", ck, w1_next) * temp
        phi = F.gelu(z)

        if self.cfg.use_forget_sparse:
            # Upgrade A: Top-k sparse neuron write mask + learned forget/overwrite delta erasure!
            tk_idx = torch.topk(z, k=self.cfg.topk_neurons, dim=-1).indices
            hard_m = torch.zeros_like(phi).scatter_(-1, tk_idx, 1.0)
            phi_s = phi * hard_m
            phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
            beta = torch.sigmoid(self.w_forget(hc[:, :-1, :])) * cg       # (B, Lc-1, 1)
            # Current store readout along active sparse neurons (exact zero-grad delta-rule overwrite!)
            old_v = torch.einsum("blm,bmd->bld", phi_s, store.w2_t)
            dw2 = torch.einsum("blm,bld->bmd", phi_n, cg * v_next - beta * old_v)
            w2_next = store.w2_t + dw2
            forget_mean = float(beta.detach().mean().item())
            active_frac = float(self.cfg.topk_neurons) / float(self.cfg.store_neurons)
        else:
            # Vanilla MIT FWEM: dense additive W2 <- W2 + dW2 (no top-k mask, no forget erasure)
            phi_n = phi / (phi.pow(2).sum(dim=-1, keepdim=True) + 1.0)
            dw2 = torch.einsum("blm,bld->bmd", phi_n * cg, v_next)
            w2_next = store.w2_t + dw2
            forget_mean = 0.0
            active_frac = 1.0

        w1_q = quantize_store_tensor(w1_next, store_precision)
        w2_q = quantize_store_tensor(w2_next, store_precision)

        v_keys, v_vals = store.verbatim_keys, store.verbatim_vals
        if self.cfg.use_verbatim_store and v_keys is not None and v_vals is not None:
            v_keys, v_vals = VerbatimHashStore.write_evicted_chunk(chunk_tokens, v_keys, v_vals)

        return FWEMStoreState(
            w1=w1_q,
            w2_t=w2_q,
            forget_mean=forget_mean,
            write_gate_mean=float(cg.detach().mean().item()),
            active_neuron_frac=active_frac,
            verbatim_keys=v_keys,
            verbatim_vals=v_vals,
        )

    def write_all_chunks(
        self,
        chunks: torch.Tensor,
        mem_enabled: bool = True,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        per_chunk_quant: bool = True,
    ) -> FWEMStoreState | None:
        """Write multi-chunk stream `(B, N_chunks, Lc)` into fresh store (`mem_enabled=False` -> blank)."""
        if not self.cfg.use_fwem:
            return None
        B, N_chunks, _ = chunks.shape
        store = self.init_blank_store(B, chunks.device)
        if not mem_enabled:
            return store

        step_prec = store_precision if per_chunk_quant else "fp32"
        f_means, wg_means = [], []
        for c in range(N_chunks):
            store = self.write_chunk(chunks[:, c, :], store, qctx=qctx, store_precision=step_prec)
            f_means.append(store.forget_mean)
            wg_means.append(store.write_gate_mean)

        if not per_chunk_quant and store_precision != "fp32":
            store = FWEMStoreState(
                w1=quantize_store_tensor(store.w1, store_precision),
                w2_t=quantize_store_tensor(store.w2_t, store_precision),
                forget_mean=store.forget_mean,
                write_gate_mean=store.write_gate_mean,
                active_neuron_frac=store.active_neuron_frac,
                verbatim_keys=store.verbatim_keys,
                verbatim_vals=store.verbatim_vals,
            )

        store.forget_mean = float(sum(f_means) / max(1, len(f_means)))
        store.write_gate_mean = float(sum(wg_means) / max(1, len(wg_means)))
        return store

    # -----------------------------------------------------------------------
    # Read Path: Memory-as-a-Modality + Read Gate + Optional Verbatim Modality
    # -----------------------------------------------------------------------

    def compute_read_gate_logits(self, h_ans: torch.Tensor) -> torch.Tensor:
        return self.gate_fc2(F.gelu(self.gate_fc1(h_ans))).squeeze(-1)

    def _read_store_token(
        self,
        pref_emb: torch.Tensor,
        h_pref: torch.Tensor,
        store: FWEMStoreState | None,
        qctx: dict | None,
        B: int,
        Q: int,
        disable_fwem_read: bool = False,
    ) -> torch.Tensor:
        qn = self._extract_keys(pref_emb, h_pref, qctx)[:, -1, :].view(B, Q, self.cfg.dim)
        if store is None or disable_fwem_read:
            w1 = self.w1_init.unsqueeze(0).expand(B, -1, -1)
            w2_t = torch.zeros_like(w1)
        else:
            w1, w2_t = store.w1, store.w2_t

        temp = F.softplus(self.key_temp).clamp(1.0, 10.0)
        z = torch.einsum("bqd,bmd->bqm", qn, w1) * temp
        hm = F.gelu(z)
        if self.cfg.use_forget_sparse:
            tk_idx = torch.topk(z, k=self.cfg.topk_neurons, dim=-1).indices
            hm = hm * torch.zeros_like(hm).scatter_(-1, tk_idx, 1.0)
        rm = qn + torch.einsum("bqm,bmd->bqd", hm, w2_t)
        return _rms_norm_no_param(self.w_out(rm, qctx)) * self.read_scale

    def _build_verbatim_tokens(
        self,
        q_key_tokens: torch.Tensor | None,
        store: FWEMStoreState | None,
        qctx: dict | None,
        B: int,
        Q: int,
        disable_verbatim: bool = False,
    ) -> torch.Tensor | None:
        if not self.cfg.use_verbatim_store:
            return None
        if disable_verbatim or store is None or store.verbatim_keys is None or store.verbatim_vals is None or q_key_tokens is None:
            return self.verb_empty_tok.view(1, 1, CODE_LEN, self.cfg.dim).expand(B, Q, -1, -1)
        hit, found_toks = VerbatimHashStore.read_keys(q_key_tokens, store.verbatim_keys, store.verbatim_vals)
        found_emb = self.tok_emb(found_toks)
        proj_emb = _rms_norm_no_param(self.verb_proj(found_emb, qctx)) * self.verb_scale + self.verb_pos.view(1, 1, CODE_LEN, -1)
        empty = self.verb_empty_tok.view(1, 1, CODE_LEN, -1).expand(B, Q, -1, -1)
        return torch.where(hit.unsqueeze(-1).unsqueeze(-1), proj_emb, empty)

    def forward_queries(
        self,
        q_prefix: torch.Tensor,
        q_ans_in: torch.Tensor,
        store: FWEMStoreState | None = None,
        q_key_tokens: torch.Tensor | None = None,
        gate_action: torch.Tensor | None = None,
        use_hard_gate: bool = False,
        disable_fwem_read: bool = False,
        disable_verbatim: bool = False,
        quant_override: str = "none",
    ) -> dict[str, torch.Tensor]:
        B, Q, Lp = q_prefix.shape
        D = self.cfg.dim
        qctx = self.quant_ctx(quant_override)

        pref_flat = q_prefix.reshape(B * Q, Lp)
        ans_in_flat = q_ans_in.reshape(B * Q, CODE_LEN)
        pref_emb = self.tok_emb(pref_flat)
        ans_shift_emb = self.tok_emb(ans_in_flat[:, :-1])

        if not self.cfg.use_fwem:
            full_emb = torch.cat([pref_emb, ans_shift_emb], dim=1)
            h_full = self.forward_blocks(full_emb, qctx)
            h_pred = h_full[:, Lp - 1 : Lp - 1 + CODE_LEN, :]
            logits = self.lm_logits(h_pred, qctx).view(B, Q, CODE_LEN, self.cfg.vocab_size)
            zeros = torch.zeros((B, Q), device=q_prefix.device, dtype=h_full.dtype)
            return {"ans_logits": logits, "gate_logits": zeros, "gate_probs": zeros, "h_ans": h_full[:, Lp - 1, :].view(B, Q, D)}

        # Step 1: Query prefix encoding & contextual read gate
        h_pref = self.forward_blocks(pref_emb, qctx)
        h_ans = h_pref[:, Lp - 1, :].view(B, Q, D)
        gate_logits = self.compute_read_gate_logits(h_ans)
        gate_probs = torch.sigmoid(gate_logits)
        if gate_action is not None:
            g_mult = gate_action.to(h_ans.dtype)
        elif use_hard_gate:
            g_mult = (gate_probs >= 0.5).to(h_ans.dtype)
        else:
            g_mult = gate_probs

        # Step 2: Read continuous `<memory>` token from external 2-layer MLP store
        m_tok_raw = self._read_store_token(pref_emb, h_pref, store, qctx, B, Q, disable_fwem_read=disable_fwem_read)
        no_mem = self.no_mem_tok.view(1, 1, D).expand(B, Q, D)
        g3 = g_mult.unsqueeze(-1)
        m_tok_res = g3 * m_tok_raw                              # residual highway for direct store gradient
        m_tok_in = g3 * (m_tok_raw * 0.1) + (1.0 - g3) * no_mem # token-scale modality embedding

        # Step 3: Inject `<memory>` (+ optional `<verbatim_0..5>`) tokens into LM stream
        m_tok_flat = m_tok_in.reshape(B * Q, 1, D)
        if self.cfg.use_verbatim_store:
            v_toks = self._build_verbatim_tokens(q_key_tokens, store, qctx, B, Q, disable_verbatim=disable_verbatim)
            v_toks_flat = v_toks.reshape(B * Q, CODE_LEN, D)
            full_emb = torch.cat([pref_emb, m_tok_flat, v_toks_flat, ans_shift_emb], dim=1)
            pred_start = Lp + CODE_LEN
        else:
            full_emb = torch.cat([pref_emb, m_tok_flat, ans_shift_emb], dim=1)
            pred_start = Lp

        h_full = self.forward_blocks(full_emb, qctx)
        h_pred = h_full[:, pred_start : pred_start + CODE_LEN, :].clone()
        # Add gated memory residual highway to step-0 prediction (matching Transformer residual stream!)
        h_pred[:, 0, :] = h_pred[:, 0, :] + m_tok_res.reshape(B * Q, D)
        logits = self.lm_logits(h_pred, qctx).view(B, Q, CODE_LEN, self.cfg.vocab_size)
        return {"ans_logits": logits, "gate_logits": gate_logits, "gate_probs": gate_probs, "h_ans": h_ans}

    @torch.no_grad()
    def greedy_decode_queries(
        self,
        q_prefix: torch.Tensor,
        store: FWEMStoreState | None = None,
        q_key_tokens: torch.Tensor | None = None,
        gate_action: torch.Tensor | None = None,
        use_hard_gate: bool = True,
        disable_fwem_read: bool = False,
        disable_verbatim: bool = False,
        quant_override: str = "none",
        decode_len: int = CODE_LEN,
    ) -> dict[str, torch.Tensor]:
        """Exact autoregressive greedy decoding (NO teacher forcing!) for gist & 6-token verbatim codes."""
        B, Q, Lp = q_prefix.shape
        D = self.cfg.dim
        qctx = self.quant_ctx(quant_override)

        pref_flat = q_prefix.reshape(B * Q, Lp)
        pref_emb = self.tok_emb(pref_flat)

        if not self.cfg.use_fwem:
            cur_emb = pref_emb
            preds = []
            for _ in range(decode_len):
                h = self.forward_blocks(cur_emb, qctx)
                tok = self.lm_logits(h[:, -1:, :], qctx).argmax(dim=-1)
                preds.append(tok)
                cur_emb = torch.cat([cur_emb, self.tok_emb(tok)], dim=1)
            zeros = torch.zeros((B, Q), device=q_prefix.device)
            return {"preds": torch.cat(preds, dim=1).view(B, Q, decode_len), "gate_probs": zeros, "gate_action": zeros}

        h_pref = self.forward_blocks(pref_emb, qctx)
        h_ans = h_pref[:, Lp - 1, :].view(B, Q, D)
        gate_logits = self.compute_read_gate_logits(h_ans)
        gate_probs = torch.sigmoid(gate_logits)
        if gate_action is not None:
            g_mult = gate_action.to(h_ans.dtype)
        elif use_hard_gate:
            g_mult = (gate_probs >= 0.5).to(h_ans.dtype)
        else:
            g_mult = gate_probs

        m_tok_raw = self._read_store_token(pref_emb, h_pref, store, qctx, B, Q, disable_fwem_read=disable_fwem_read)
        no_mem = self.no_mem_tok.view(1, 1, D).expand(B, Q, D)
        g3 = g_mult.unsqueeze(-1)
        m_tok_res = (g3 * m_tok_raw).reshape(B * Q, 1, D)
        m_tok_in = (g3 * (m_tok_raw * 0.1) + (1.0 - g3) * no_mem).reshape(B * Q, 1, D)

        if self.cfg.use_verbatim_store:
            v_toks = self._build_verbatim_tokens(q_key_tokens, store, qctx, B, Q, disable_verbatim=disable_verbatim)
            cur_emb = torch.cat([pref_emb, m_tok_in, v_toks.reshape(B * Q, CODE_LEN, D)], dim=1)
        else:
            cur_emb = torch.cat([pref_emb, m_tok_in], dim=1)

        preds = []
        for step_i in range(decode_len):
            h = self.forward_blocks(cur_emb, qctx)
            h_last = h[:, -1:, :]
            if step_i == 0:
                h_last = h_last + m_tok_res
            tok = self.lm_logits(h_last, qctx).argmax(dim=-1)
            preds.append(tok)
            cur_emb = torch.cat([cur_emb, self.tok_emb(tok)], dim=1)

        return {
            "preds": torch.cat(preds, dim=1).view(B, Q, decode_len),
            "gate_probs": gate_probs,
            "gate_action": g_mult,
        }


def init_model_3h_name_seeded(model: Phase3HLM, seed: int) -> None:
    """Bit-identical per-parameter SHA-256 name-seeded init across all Gate 3H arms."""
    with torch.no_grad():
        val_weight_cache = None
        for name, p in model.named_parameters():
            h = int.from_bytes(hashlib.sha256(f"gate3h:{seed}:{name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h % (2**63 - 1))

            if name.endswith(".scale"):
                p.zero_()
            elif name == "tok_emb.weight":
                t = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.05
                p.copy_(t.to(p.device, p.dtype))
            elif name in ("w_x0_prev.weight", "w_x0_curr.weight", "w_key_out.weight", "w_val.weight"):
                mat = torch.randn(p.shape, generator=g, dtype=torch.float32)
                q, _ = torch.linalg.qr(mat)
                p.copy_(q.to(p.device, p.dtype))
                if name == "w_val.weight":
                    val_weight_cache = q
            elif name == "w_out.weight":
                if val_weight_cache is not None:
                    p.copy_(val_weight_cache.T.to(p.device, p.dtype))
                else:
                    mat = torch.randn(p.shape, generator=g, dtype=torch.float32)
                    q, _ = torch.linalg.qr(mat)
                    p.copy_(q.to(p.device, p.dtype))
            elif name == "read_scale":
                p.fill_(1.0)
            elif name == "key_temp":
                p.fill_(4.0)
            elif name == "verb_scale":
                p.fill_(0.5)
            elif name in ("pool_w1", "pool_w2"):
                p.fill_(1.0 / model.group_size)
            elif name == "w_write_gate.bias":
                p.fill_(-1.5)
            elif name == "w_forget.bias":
                p.fill_(model.cfg.forget_init_bias)
            elif name.endswith(".bias"):
                p.zero_()
            elif p.ndim >= 2:
                t = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02
                p.copy_(t.to(p.device, p.dtype))
            else:
                t = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02
                p.copy_(t.to(p.device, p.dtype))


def reset_read_gate_name_seeded(model: Phase3HLM, seed: int) -> None:
    """Re-initialize ONLY `gate_fc1` and `gate_fc2` deterministically (for 3H.2 RL parity!)."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not (name.startswith("gate_fc1.") or name.startswith("gate_fc2.")):
                continue
            h = int.from_bytes(hashlib.sha256(f"gate3h_rl_init:{seed}:{name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu")
            g.manual_seed(h % (2**63 - 1))
            if name.endswith(".bias"):
                p.zero_()
            else:
                std = 1.0 / math.sqrt(p.shape[1]) * 0.5
                t = torch.randn(p.shape, generator=g, dtype=torch.float32) * std
                p.copy_(t.to(p.device, p.dtype))


def build_arm_config_3h(arm: str, use_forget_sparse_for_verbatim: bool = True) -> Phase3HConfig:
    if arm == "3h_window_only":
        return Phase3HConfig(use_fwem=False, use_forget_sparse=False, use_verbatim_store=False)
    if arm == "3h_fwem_vanilla":
        return Phase3HConfig(use_fwem=True, use_forget_sparse=False, use_verbatim_store=False)
    if arm == "3h_fwem_forget_sparse":
        return Phase3HConfig(use_fwem=True, use_forget_sparse=True, use_verbatim_store=False)
    if arm == "3h_fwem_plus_verbatim":
        return Phase3HConfig(use_fwem=True, use_forget_sparse=use_forget_sparse_for_verbatim, use_verbatim_store=True)
    raise ValueError(f"Unknown Gate 3H arm: {arm}")
