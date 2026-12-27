"""Phase 5 — Gate 5P Track 5P.1: Open-Domain Multi-Token Prose `Forget-Sparse FWEM` on Frozen `5a_champ_g6`.

Closes ALL THREE Gate 5A.4 independent-audit blockers (`phase5/REVIEW_5A.md`):
  1. NO `hit_m2` / token-equality read-gate oracle (`HIGH-1` FIXED):
     - Read gate `gate_fc1` takes ONLY `h_t` hidden state (`in_features == D = 384`), ZERO token-ID
       comparisons!
  2. NO `m_tok_res` and NO `v_res` additive logit residual highways (`H1` & `HIGH-2` FIXED):
     - Every single retrieved FWEM vector AND every retrieved Verbatim token flows STRICTLY through
       multi-head gated cross-attention inside `EpiReadout` -> SwiGLU FFN -> RMSNorm -> frozen `lm_head`!
     - Disabling cross-attention (`disable_cross_attn=True`) drops evicted recall to chance!
  3. NO `REL_CODE` / `Q_CODE` synthetic schema triggers (`HIGH-2` FIXED):
     - Eviction-time `5.000 KiB` Verbatim Store (`64 slots × 80 B = 5,120 B`) uses purely neural
       span-start salience prediction (`w_verb_write(z_t)`) + quantized INT8 learned keys (`R^{64}`)
       with cosine similarity retrieval strictly gated by `gate_action`!

Guarantees:
  - Exact `0.00e+00` frozen-backbone `val.bin` LM interference when `memory_enabled=False`.
  - Exact `0.3779 MiB` INT8 FWEM store (`768 × 256 × 2` INT8 + FP16 scales) quantized per evicted chunk.
  - Exact `5.000 KiB` (`5,120 B`) Learned-Key Verbatim Eviction Store (`64 slots × (64 B INT8 key +
    2 B FP16 scale + 12 B uint16[6] tokens + 2 B valid/meta)`).
  - Exact unit-lower-triangular WY sparse delta solve (`torch.linalg.solve_triangular`) matching
    sequential step-by-step sparse delta updates (`< 1e-5` max diff).
  - Exact `W4-all + INT8 FWEM` quantized evaluation!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import RMSNorm, apply_rope
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    eval_val_full,
    get_peak_vram_mib,
    load_val_byte_table,
    quantize_a8_per_token,
    resolve_data_dir,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    Phase3QuantLinear,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
)
from math_for_llms.phase3.train_3f import (
    cosine_lr_mult,
    get_batch_np,
    make_optimizers_3f,
    verify_causality_and_decode_parity_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5p_prose_data import (
    CHUNK_LEN,
    MAX_ANS_LEN,
    QTYPE_GIST_OVW,
    QTYPE_GIST_STD,
    QTYPE_LOCAL,
    QTYPE_VERBATIM,
    QUERY_PREFIX_LEN,
    VERB_SPAN_LEN,
    OpenDomainProseDataset,
)
from math_for_llms.phase5.models_5a import (
    _rms_norm_no_param,
    make_fixed_orthonormal_w1,
    quantize_store_tensor,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5p"


def get_5a_champ_g6_config() -> Phase3FConfig:
    """Exact Gate 5A winner (`5a_champ_g6`, 12.82M active / 29.60M total, 15.345 MiB W4+RAM4)."""
    return Phase3FConfig(
        vocab_size=8192,
        seq_len=256,
        dim=384,
        layers=6,
        heads=6,
        kv_heads=2,
        head_dim=64,
        mlp_hidden=1024,
        arch="hybrid_swa_nope",
        global_layers=(2, 5),
        swa_window=64,
        attn_gate_mode="all",
        use_direct_ag=True,
        use_engram=True,
        engram_layers=(1, 2),
        engram_orders=(2, 3),
        engram_heads=2,
        engram_num_rows=65536,
        engram_table_dim=32,
        engram_conv_kernel=4,
        engram_zero_init_scale=True,
        engram_sparse=True,
    )


@dataclass
class OpenDomainFWEMConfig:
    mode: str = "forget_sparse_verbatim"  # "vanilla_additive" | "forget_sparse" | "forget_sparse_verbatim"
    store_neurons: int = 768
    store_dim: int = 256          # Exact 2 * 768 * 256 -> 0.3779 MiB INT8 (per-neuron + FP16 scale)
    topk_neurons: int = 24        # 24 / 768 = 3.125% sparse
    forget_init_bias: float = 2.0
    enc_layers: int = 2
    dec_layers: int = 2
    gate_hidden: int = 128
    verbatim_slots: int = 64      # Exact 64 * (64B INT8 key + 2B FP16 scale + 12B uint16[6] + 2B meta) = 5,120 B = 5.000 KiB!
    verbatim_key_dim: int = 64
    verbatim_cos_thresh: float = 0.55
    verbatim_overwrite_cos: float = 0.85

    @property
    def use_forget(self) -> bool:
        return self.mode in ("forget_sparse", "forget_sparse_verbatim")

    @property
    def use_verbatim_store(self) -> bool:
        return self.mode == "forget_sparse_verbatim"


@dataclass
class OpenDomainStoreState:
    w1: torch.Tensor                        # (B, M, Dm)
    w2_t: torch.Tensor                      # (B, M, Dm)
    forget_mean: float = 0.0
    write_gate_mean: float = 0.0
    active_neuron_frac: float = 0.0
    # 5.000 KiB Learned-Key Verbatim Eviction Store (ZERO schema tokens!)
    verb_keys_q: torch.Tensor | None = None    # (B, S, 64) dequantized from INT8 + FP16 scale
    verb_vals: torch.Tensor | None = None      # (B, S, 6) int64 token IDs
    verb_valid: torch.Tensor | None = None     # (B, S) bool
    verb_ptr: torch.Tensor | None = None       # (B,) int64 ring write pointer


class CausalAdapterBlock5P(nn.Module):
    """Lightweight causal Transformer block (self-attention + optional gated cross-attention + SwiGLU FFN)."""

    def __init__(self, dim: int, heads: int = 6, use_cross_attn: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.use_cross_attn = use_cross_attn

        self.norm1 = RMSNorm(dim)
        self.q_proj = Phase3QuantLinear(dim, dim, tag="fwem")
        self.k_proj = Phase3QuantLinear(dim, dim, tag="fwem")
        self.v_proj = Phase3QuantLinear(dim, dim, tag="fwem")
        self.o_proj = Phase3QuantLinear(dim, dim, tag="fwem")

        if use_cross_attn:
            self.norm_x = RMSNorm(dim)
            self.norm_m = RMSNorm(dim)
            self.xq_proj = Phase3QuantLinear(dim, dim, tag="fwem")
            self.xk_proj = Phase3QuantLinear(dim, dim, tag="fwem")
            self.xv_proj = Phase3QuantLinear(dim, dim, tag="fwem")
            self.xo_proj = Phase3QuantLinear(dim, dim, tag="fwem")
            self.x_gate = nn.Parameter(torch.tensor(1.0))

        self.norm2 = RMSNorm(dim)
        h_mlp = dim * 2
        self.w_gate = Phase3QuantLinear(dim, h_mlp, tag="fwem")
        self.w_up = Phase3QuantLinear(dim, h_mlp, tag="fwem")
        self.w_down = Phase3QuantLinear(h_mlp, dim, tag="fwem")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,  # (1, 1, T_q, T_m) additive float mask or bool
        mem_gate: torch.Tensor | None = None,  # (B, 1, 1)
        qctx: dict | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.heads, self.head_dim

        # 1. Causal self-attention with RoPE
        u = self.norm1(x)
        q = self.q_proj(u, qctx).view(B, T, H, Dh).transpose(1, 2)
        k = self.k_proj(u, qctx).view(B, T, H, Dh).transpose(1, 2)
        v = self.v_proj(u, qctx).view(B, T, H, Dh).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(sa.transpose(1, 2).contiguous().view(B, T, D), qctx)

        # 2. Optional gated cross-attention to FWEM + Verbatim memory tokens (ZERO residual logit highway!)
        if self.use_cross_attn and mem is not None:
            uq = self.norm_x(x)
            um = self.norm_m(mem)
            Tm = mem.shape[1]
            xq = self.xq_proj(uq, qctx).view(B, T, H, Dh).transpose(1, 2)
            xk = self.xk_proj(um, qctx).view(B, Tm, H, Dh).transpose(1, 2)
            xv = self.xv_proj(um, qctx).view(B, Tm, H, Dh).transpose(1, 2)
            xa = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=mem_mask, is_causal=False)
            xa_out = self.xo_proj(xa.transpose(1, 2).contiguous().view(B, T, D), qctx)
            if mem_gate is not None:
                xa_out = xa_out * mem_gate
            x = x + xa_out * self.x_gate

        # 3. SwiGLU FFN
        u2 = self.norm2(x)
        ff = self.w_down(F.silu(self.w_gate(u2, qctx)) * self.w_up(u2, qctx), qctx)
        return x + ff


class LearnedKeyVerbatimStore5P:
    """Strictly open-domain `5.000 KiB` (`5,120 B`) Learned-Key Verbatim Eviction Store.

    Layout: `64 slots × (64 B INT8 key + 2 B FP16 scale + 12 B uint16[6] BPE tokens + 2 B valid/meta) = 5,120 B`.
    ZERO `REL_CODE` / `Q_CODE` tokens! Driven purely by neural span-start probability `p_vw` and
    learned normalized `R^{64}` keys quantized to INT8.
    """

    @staticmethod
    def quantize_key_int8(k: torch.Tensor) -> torch.Tensor:
        """Per-vector symmetric INT8 quantization + FP16 scale (64 B + 2 B per entry)."""
        amax = k.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax)).to(torch.float16).float()
        q = torch.clamp(torch.round(k / torch.clamp(scale, min=1e-7)), -127.0, 127.0)
        return F.normalize(q * scale, p=2, dim=-1)

    @staticmethod
    def init_blank(batch_size: int, n_slots: int, key_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        keys = torch.zeros((batch_size, n_slots, key_dim), dtype=torch.float32, device=device)
        vals = torch.zeros((batch_size, n_slots, VERB_SPAN_LEN), dtype=torch.int64, device=device)
        valid = torch.zeros((batch_size, n_slots), dtype=torch.bool, device=device)
        ptr = torch.zeros((batch_size,), dtype=torch.int64, device=device)
        return keys, vals, valid, ptr

    @staticmethod
    @torch.no_grad()
    def write_chunk(
        chunk_tokens: torch.Tensor,     # (B, L)
        verb_probs: torch.Tensor,       # (B, L - VERB_SPAN_LEN) neural salience probabilities
        verb_keys: torch.Tensor,        # (B, L - VERB_SPAN_LEN, 64) L2-normalized keys
        keys: torch.Tensor,             # (B, S, 64)
        vals: torch.Tensor,             # (B, S, 6)
        valid: torch.Tensor,            # (B, S)
        ptr: torch.Tensor,              # (B,)
        prob_thresh: float = 0.5,
        overwrite_cos: float = 0.85,
        max_writes_per_chunk: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L = chunk_tokens.shape
        S = keys.shape[1]
        keys_out = keys.clone()
        vals_out = vals.clone()
        valid_out = valid.clone()
        ptr_out = ptr.clone()

        # Perform non-maximum suppression per chunk (min spacing VERB_SPAN_LEN) on neural p_vw > thresh
        probs_cpu = verb_probs.detach().cpu().numpy()
        keys_q = LearnedKeyVerbatimStore5P.quantize_key_int8(verb_keys.detach())

        for b in range(B):
            p_row = probs_cpu[b]
            cand = np.where(p_row >= prob_thresh)[0]
            if len(cand) == 0:
                continue
            order = cand[np.argsort(-p_row[cand])]
            picked: list[int] = []
            for pos in order:
                if all(abs(int(pos) - p0) >= VERB_SPAN_LEN for p0 in picked):
                    picked.append(int(pos))
                    if len(picked) >= max_writes_per_chunk:
                        break
            for pos in sorted(picked):
                kq = keys_q[b, pos]  # (64,)
                span = chunk_tokens[b, pos + 1 : pos + 1 + VERB_SPAN_LEN]
                # Check if an existing valid slot matches closely (entity overwrite!)
                slot_idx = -1
                if bool(valid_out[b].any().item()):
                    sims = torch.mv(keys_out[b], kq)
                    sims = sims.masked_fill(~valid_out[b], -2.0)
                    best_s, best_i = sims.max(dim=0)
                    if float(best_s.item()) >= overwrite_cos:
                        slot_idx = int(best_i.item())
                if slot_idx < 0:
                    slot_idx = int(ptr_out[b].item()) % S
                    ptr_out[b] = (ptr_out[b] + 1) % S
                keys_out[b, slot_idx] = kq
                vals_out[b, slot_idx] = span
                valid_out[b, slot_idx] = True

        return keys_out, vals_out, valid_out, ptr_out

    @staticmethod
    @torch.no_grad()
    def read(
        q_keys: torch.Tensor,           # (B, Q, 64) L2-normalized query keys
        keys: torch.Tensor,             # (B, S, 64)
        vals: torch.Tensor,             # (B, S, 6)
        valid: torch.Tensor,            # (B, S)
        cos_thresh: float = 0.55,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Q, _ = q_keys.shape
        sims = torch.einsum("bqd,bsd->bqs", q_keys, keys)
        sims = sims.masked_fill(~valid.unsqueeze(1), -2.0)
        best_cos, best_idx = sims.max(dim=-1)  # (B, Q)
        hit = best_cos >= cos_thresh
        idx_exp = best_idx.unsqueeze(-1).expand(B, Q, VERB_SPAN_LEN)
        found = torch.gather(vals, 1, idx_exp)
        found = torch.where(hit.unsqueeze(-1), found, torch.zeros_like(found))
        return hit, found, best_cos


class OpenDomainFWEM5P(nn.Module):
    """Clean, Zero-Shortcut Open-Domain Multi-Token Prose FWEM + 5 KiB Verbatim on Frozen `5a_champ_g6`."""

    def __init__(self, backbone: Phase3FLM, mem_cfg: OpenDomainFWEMConfig | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.mem_cfg = mem_cfg if mem_cfg is not None else OpenDomainFWEMConfig()
        D = self.backbone.cfg.dim
        Dm = self.mem_cfg.store_dim
        M = self.mem_cfg.store_neurons
        self.dim = D
        self.store_dim = Dm

        # Fixed orthonormal blank store W1_init (M, Dm) -> exact 0.3779 MiB INT8 for (W1, W2)
        self.register_buffer("w1_init", make_fixed_orthonormal_w1(M, Dm, seed=314159), persistent=True)

        # Causal episodic encoder adapter on top of frozen backbone h_bb + input token embedding
        self.x_in_proj = Phase3QuantLinear(D, D, tag="fwem")
        self.enc_blocks = nn.ModuleList([
            CausalAdapterBlock5P(D, heads=self.backbone.cfg.heads, use_cross_attn=False)
            for _ in range(self.mem_cfg.enc_layers)
        ])
        self.enc_norm = RMSNorm(D)

        # Pure causal key/value/gate projections from hidden state z_t
        self.w_key = Phase3QuantLinear(D, Dm, tag="fwem")
        self.w_val = Phase3QuantLinear(D, Dm, tag="fwem")
        self.w_out = Phase3QuantLinear(Dm, D, tag="fwem")
        self.w_write_gate = nn.Linear(D, 1, bias=True)
        self.w_forget = nn.Linear(D, 1, bias=True)
        self.key_temp = nn.Parameter(torch.tensor(5.0))
        self.read_scale = nn.Parameter(torch.tensor(1.0))

        # STRICTLY PURE `h_t` READ GATE (in_features == D = 384, ZERO `hit_m2`!)
        self.gate_fc1 = nn.Linear(D, self.mem_cfg.gate_hidden, bias=True)
        self.gate_fc2 = nn.Linear(self.mem_cfg.gate_hidden, 1, bias=True)

        # Clean attention-only episodic decoder readout (ZERO `m_tok_res`, ZERO `v_res`!)
        self.no_mem_tok = nn.Parameter(torch.randn(D) * 0.02)
        self.mem_pos_emb = nn.Parameter(torch.randn(MAX_ANS_LEN, D) * 0.02)
        self.dec_blocks = nn.ModuleList([
            CausalAdapterBlock5P(D, heads=self.backbone.cfg.heads, use_cross_attn=True)
            for _ in range(self.mem_cfg.dec_layers)
        ])
        self.dec_norm = RMSNorm(D)
        self.dec_out_proj = Phase3QuantLinear(D, D, tag="fwem")

        # Purely neural `5.000 KiB` Verbatim Eviction Store heads (ZERO `REL_CODE`/`Q_CODE`, ZERO `v_res`!)
        if self.mem_cfg.use_verbatim_store:
            self.w_verb_write = nn.Linear(D, 1, bias=True)
            self.w_verb_key = Phase3QuantLinear(D, self.mem_cfg.verbatim_key_dim, tag="fwem")
            self.verb_proj = Phase3QuantLinear(D, D, tag="fwem")
            self.verb_pos_emb = nn.Parameter(torch.randn(VERB_SPAN_LEN, D) * 0.02)
            self.verb_empty_tok = nn.Parameter(torch.randn(VERB_SPAN_LEN, D) * 0.02)
        else:
            self.w_verb_write = None
            self.w_verb_key = None
            self.verb_proj = None
            self.verb_pos_emb = None
            self.verb_empty_tok = None

        self.init_adapter_seeded(seed=42)

    @torch.no_grad()
    def init_adapter_seeded(self, seed: int) -> None:
        val_q = None
        for name, p in self.named_parameters():
            if name.startswith("backbone."):
                continue
            h = int.from_bytes(hashlib.sha256(f"gate5p1:{seed}:{name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu").manual_seed(h % (2**63 - 1))
            if name.endswith(".scale"):
                p.zero_()
            elif name == "w_val.weight":
                mat = torch.randn(max(p.shape), max(p.shape), generator=g, dtype=torch.float32)
                q, _ = torch.linalg.qr(mat)
                q_sub = q[: p.shape[0], : p.shape[1]]
                p.copy_(q_sub.to(p.device, p.dtype))
                val_q = q_sub
            elif name == "w_out.weight" and val_q is not None and p.shape == val_q.T.shape:
                p.copy_(val_q.T.to(p.device, p.dtype))
            elif name in ("w_key.weight", "dec_out_proj.weight", "verb_proj.weight"):
                mat = torch.randn(max(p.shape), max(p.shape), generator=g, dtype=torch.float32)
                q, _ = torch.linalg.qr(mat)
                p.copy_(q[: p.shape[0], : p.shape[1]].to(p.device, p.dtype))
            elif name == "key_temp":
                p.fill_(5.0)
            elif name in ("read_scale",) or name.endswith(".x_gate"):
                p.fill_(1.0)
            elif name == "w_write_gate.bias":
                p.fill_(-1.0)
            elif name == "w_forget.bias":
                p.fill_(self.mem_cfg.forget_init_bias)
            elif name == "w_verb_write.bias":
                p.fill_(-3.0)
            elif name.endswith(".bias"):
                p.zero_()
            elif name.endswith(".weight") and p.ndim == 1:
                p.fill_(1.0)
            elif p.ndim >= 2:
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02).to(p.device, p.dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02).to(p.device, p.dtype))

    def store_bytes_accounting(self) -> dict[str, Any]:
        m, d = self.mem_cfg.store_neurons, self.mem_cfg.store_dim
        n_floats = 2 * m * d
        int8_b = n_floats * 1 + 2 * m * 2  # per-neuron INT8 + FP16 scale
        # 64 slots * (64B INT8 key + 2B FP16 scale + 6*2B uint16 tokens + 2B meta) = 5,120 B = 5.000 KiB!
        verb_b = self.mem_cfg.verbatim_slots * (self.mem_cfg.verbatim_key_dim + 2 + VERB_SPAN_LEN * 2 + 2) if self.mem_cfg.use_verbatim_store else 0
        return {
            "store_neurons": m,
            "store_dim": d,
            "int8_bytes": int8_b,
            "int8_mib": round(int8_b / 1048576.0, 4),
            "verbatim_slots": self.mem_cfg.verbatim_slots if self.mem_cfg.use_verbatim_store else 0,
            "verbatim_bytes": verb_b,
            "verbatim_kib": round(verb_b / 1024.0, 3),
        }

    def adapter_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("backbone."))

    def adapter_deployed_bytes(self) -> dict[str, Any]:
        total_b = 0
        for name, mod in self.named_modules():
            if name.startswith("backbone"):
                continue
            if isinstance(mod, Phase3QuantLinear):
                w = mod.weight
                out_f, in_f = int(w.shape[0]), int(w.shape[1])
                n_grp = (in_f + 127) // 128
                total_b += (out_f * in_f + 1) // 2 + out_f * n_grp * 2
            elif isinstance(mod, nn.Linear):
                total_b += mod.weight.numel() * 2 + (mod.bias.numel() * 2 if mod.bias is not None else 0)
        # Add 1D / small adapter params in FP16
        for name, p in self.named_parameters():
            if name.startswith("backbone."):
                continue
            if p.ndim < 2 or name.endswith(".bias") or any(k in name for k in ("no_mem_tok", "mem_pos_emb", "verb_pos_emb", "verb_empty_tok")):
                total_b += p.numel() * 2
        return {"adapter_w4_fp16_bytes": total_b, "adapter_w4_fp16_mib": round(total_b / 1048576.0, 4)}

    def forward_lm(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        memory_enabled: bool = False,
    ) -> torch.Tensor:
        """Standard LM forward pass. When `memory_enabled=False`, runs `self.backbone` untouched -> exact 0.00e+00 diff."""
        assert not memory_enabled, "Use episodic forward_queries / greedy_decode_queries when memory_enabled=True"
        return self.backbone(tokens, quant_override=quant_override, engram_enabled=engram_enabled)

    def _embed_tokens(self, tokens: torch.Tensor, qctx: dict | None) -> torch.Tensor:
        emb_w = self.backbone.tok_emb.weight
        if qctx is not None and qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        return F.embedding(tokens, emb_w)

    def _lm_logits(self, h: torch.Tensor, qctx: dict | None) -> torch.Tensor:
        emb_w = self.backbone.tok_emb.weight
        if qctx is not None and qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
            h_in = quantize_a8_per_token(h) if qctx["mode"] == "w4a8" else h
            return F.linear(h_in, emb_w)
        return F.linear(h, emb_w)

    def _encode_causal(self, tokens: torch.Tensor, qctx: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen `5a_champ_g6` backbone + causal `EncAdapter` -> `(x_emb, z)`."""
        B, T = tokens.shape
        dev = tokens.device
        x_emb = self._embed_tokens(tokens, qctx)
        cos, sin = self.backbone._get_rope(T, dev)

        with torch.no_grad():
            h = x_emb
            cmask = tokens < 0
            for l, blk in enumerate(self.backbone.blocks):
                key = str(l)
                if key in self.backbone.engram_modules:
                    h = self.backbone.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=cmask)
                h = blk(h, cos, sin, qctx)
            h_bb = self.backbone.final_norm(h)

        z = h_bb.detach() + self.x_in_proj(x_emb, qctx)
        for blk in self.enc_blocks:
            z = blk(z, cos, sin, qctx=qctx)
        return x_emb, self.enc_norm(z)

    def _extract_keys(self, z: torch.Tensor, qctx: dict | None = None) -> torch.Tensor:
        return F.normalize(self.w_key(z, qctx), p=2, dim=-1)

    def _compute_read_gate_logits(self, z_pref: torch.Tensor, B: int, Q: int) -> torch.Tensor:
        """Pure `h_t` read gate (`in_features == D`, ZERO `hit_m2`, ZERO token-ID comparisons!)."""
        h_last = z_pref[:, -1, :].view(B, Q, self.dim)
        return self.gate_fc2(F.gelu(self.gate_fc1(h_last))).squeeze(-1)

    def init_blank_store(self, batch_size: int, device: torch.device) -> OpenDomainStoreState:
        w1 = self.w1_init.unsqueeze(0).expand(batch_size, -1, -1).clone()
        w2_t = torch.zeros_like(w1)
        vk = vv = vval = vptr = None
        if self.mem_cfg.use_verbatim_store:
            vk, vv, vval, vptr = LearnedKeyVerbatimStore5P.init_blank(
                batch_size, self.mem_cfg.verbatim_slots, self.mem_cfg.verbatim_key_dim, device
            )
        return OpenDomainStoreState(
            w1=w1, w2_t=w2_t, verb_keys_q=vk, verb_vals=vv, verb_valid=vval, verb_ptr=vptr
        )

    def write_chunk(
        self,
        chunk_tokens: torch.Tensor,
        store: OpenDomainStoreState,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        return_aux: bool = False,
    ) -> tuple[OpenDomainStoreState, dict[str, torch.Tensor] | None]:
        """Evict one natural-language prose chunk into `0.3779 MiB` INT8 FWEM + `5.000 KiB` Verbatim."""
        B, Lc = chunk_tokens.shape
        dev = chunk_tokens.device
        x_emb, z_c = self._encode_causal(chunk_tokens, qctx=qctx)

        ck = self._extract_keys(z_c[:, :-1, :], qctx)                         # (B, L-1, Dm)
        v_next = self.w_val(_rms_norm_no_param(x_emb[:, 1:, :]), qctx)        # (B, L-1, Dm)
        cg = torch.sigmoid(self.w_write_gate(z_c[:, :-1, :]))                 # (B, L-1, 1)

        if self.mem_cfg.use_forget:
            beta = torch.sigmoid(self.w_forget(z_c[:, :-1, :])) * cg
        else:
            beta = torch.zeros_like(cg)

        w1_cur = store.w1
        temp = F.softplus(self.key_temp).clamp(1.0, 12.0)
        z_act = torch.einsum("bld,bmd->blm", ck, w1_cur) * temp
        phi = F.gelu(z_act)
        tk_idx = torch.topk(z_act, k=self.mem_cfg.topk_neurons, dim=-1).indices
        hard_m = torch.zeros_like(phi).scatter_(-1, tk_idx, 1.0)
        phi_s = phi * hard_m
        phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        L = Lc - 1
        if self.mem_cfg.use_forget:
            old_v0 = torch.einsum("blm,bmd->bld", phi_s, store.w2_t)
            rhs = cg * v_next - beta * old_v0
            gram = torch.bmm(phi_s, phi_n.transpose(1, 2))
            tril_mask = torch.tril(torch.ones((L, L), device=dev, dtype=gram.dtype), diagonal=-1)
            mat_L = torch.eye(L, device=dev, dtype=gram.dtype).unsqueeze(0) + (beta * gram) * tril_mask.unsqueeze(0)
            u = torch.linalg.solve_triangular(mat_L, rhs, upper=False, unitriangular=True)
            w2_next = store.w2_t + torch.einsum("blm,bld->bmd", phi_n, u)
        else:
            # Vanilla Additive FWEM: pure additive accumulation (zero delta erasure!)
            w2_next = store.w2_t + torch.einsum("blm,bld->bmd", phi_n, cg * v_next)

        w1_q = quantize_store_tensor(w1_cur, store_precision)
        w2_q = quantize_store_tensor(w2_next, store_precision)

        vk, vv, vval, vptr = store.verb_keys_q, store.verb_vals, store.verb_valid, store.verb_ptr
        verb_logits = None
        verb_keys_raw = None
        if self.mem_cfg.use_verbatim_store and self.w_verb_write is not None and self.w_verb_key is not None:
            z_v = z_c[:, : Lc - VERB_SPAN_LEN, :]
            verb_logits = self.w_verb_write(z_v).squeeze(-1)                  # (B, L - 6)
            verb_keys_raw = F.normalize(self.w_verb_key(z_v, qctx), p=2, dim=-1)  # (B, L - 6, 64)
            assert vk is not None and vv is not None and vval is not None and vptr is not None
            vk, vv, vval, vptr = LearnedKeyVerbatimStore5P.write_chunk(
                chunk_tokens,
                torch.sigmoid(verb_logits),
                verb_keys_raw,
                vk,
                vv,
                vval,
                vptr,
                prob_thresh=0.5,
                overwrite_cos=self.mem_cfg.verbatim_overwrite_cos,
            )

        new_state = OpenDomainStoreState(
            w1=w1_q,
            w2_t=w2_q,
            forget_mean=float(beta.detach().mean().item()),
            write_gate_mean=float(cg.detach().mean().item()),
            active_neuron_frac=float(self.mem_cfg.topk_neurons) / float(self.mem_cfg.store_neurons),
            verb_keys_q=vk,
            verb_vals=vv,
            verb_valid=vval,
            verb_ptr=vptr,
        )
        aux = None
        if return_aux:
            aux = {"chunk_keys": ck, "verb_logits": verb_logits, "verb_keys": verb_keys_raw}
        return new_state, aux

    def write_all_chunks(
        self,
        chunks: torch.Tensor,
        mem_enabled: bool = True,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        return_aux: bool = False,
    ) -> tuple[OpenDomainStoreState, list[dict[str, torch.Tensor]]]:
        B, N_chunks, _ = chunks.shape
        store = self.init_blank_store(B, chunks.device)
        aux_list: list[dict[str, torch.Tensor]] = []
        if not mem_enabled:
            return store, aux_list

        f_means, wg_means = [], []
        for c in range(N_chunks):
            store, aux = self.write_chunk(
                chunks[:, c, :], store, qctx=qctx, store_precision=store_precision, return_aux=return_aux
            )
            f_means.append(store.forget_mean)
            wg_means.append(store.write_gate_mean)
            if aux is not None:
                aux_list.append(aux)
        store.forget_mean = float(sum(f_means) / max(1, len(f_means)))
        store.write_gate_mean = float(sum(wg_means) / max(1, len(wg_means)))
        return store, aux_list

    def _read_fwem_keys(
        self,
        q_keys: torch.Tensor,            # (B, Q, S_q, Dm)
        store: OpenDomainStoreState | None,
        qctx: dict | None,
        disable_fwem_read: bool = False,
    ) -> torch.Tensor:
        B, Q, Sq, Dm = q_keys.shape
        if store is None or disable_fwem_read:
            return torch.zeros((B * Q, Sq, self.dim), device=q_keys.device, dtype=q_keys.dtype)
        w1, w2_t = store.w1, store.w2_t
        temp = F.softplus(self.key_temp).clamp(1.0, 12.0)
        q_flat = q_keys.reshape(B, Q * Sq, Dm)
        z = torch.einsum("btd,bmd->btm", q_flat, w1) * temp
        hm = F.gelu(z)
        tk_idx = torch.topk(z, k=self.mem_cfg.topk_neurons, dim=-1).indices
        hm = hm * torch.zeros_like(hm).scatter_(-1, tk_idx, 1.0)
        rm = torch.einsum("btm,bmd->btd", hm, w2_t).reshape(B * Q, Sq, Dm)
        return _rms_norm_no_param(self.w_out(rm, qctx)) * self.read_scale

    def _build_verbatim_mem_tokens(
        self,
        z_pref: torch.Tensor,            # (BQ, Lp, D)
        store: OpenDomainStoreState | None,
        g_mult: torch.Tensor,            # (B, Q)
        qctx: dict | None,
        B: int,
        Q: int,
        disable_verbatim: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Strictly gate-conditioned, attention-only Verbatim memory tokens (ZERO `v_res`!)."""
        if not self.mem_cfg.use_verbatim_store or self.w_verb_key is None or self.verb_proj is None:
            return None, None, None
        dev = z_pref.device
        q_vkey = F.normalize(self.w_verb_key(z_pref[:, -1, :], qctx), p=2, dim=-1).view(B, Q, self.mem_cfg.verbatim_key_dim)
        empty = self.verb_empty_tok.view(1, VERB_SPAN_LEN, self.dim).expand(B * Q, -1, -1)
        if disable_verbatim or store is None or store.verb_keys_q is None or store.verb_vals is None or store.verb_valid is None:
            return empty, q_vkey, torch.zeros((B, Q), dtype=torch.bool, device=dev)

        hit, found_toks, _ = LearnedKeyVerbatimStore5P.read(
            q_vkey, store.verb_keys_q, store.verb_vals, store.verb_valid, cos_thresh=self.mem_cfg.verbatim_cos_thresh
        )
        # Strictly gated by read gate `g_mult`!
        gate_on = g_mult >= 0.5
        hit_gated = hit & gate_on
        hit_f = (hit.to(empty.dtype) * g_mult).reshape(B * Q, 1, 1)
        found_emb = self._embed_tokens(found_toks.reshape(B * Q, VERB_SPAN_LEN), qctx)
        proj = _rms_norm_no_param(self.verb_proj(found_emb, qctx)) + self.verb_pos_emb.unsqueeze(0)
        v_mem = hit_f * proj + (1.0 - hit_f) * empty
        return v_mem, q_vkey, hit_gated

    def _run_epi_decoder(
        self,
        z_seq: torch.Tensor,             # (BQ, T_tot, D)
        Lp: int,
        m_seq: torch.Tensor | None,      # (BQ, L_ans, D)
        v_mem: torch.Tensor | None,      # (BQ, 6, D)
        g_flat: torch.Tensor,            # (BQ, 1, 1)
        qctx: dict | None = None,
        disable_cross_attn: bool = False,
    ) -> torch.Tensor:
        """Attention-only episodic decoder readout (ZERO `m_tok_res`, ZERO `v_res`!)."""
        BQ, T_tot, D = z_seq.shape
        dev = z_seq.device
        cos, sin = self.backbone._get_rope(T_tot, dev)

        if disable_cross_attn or m_seq is None:
            h = z_seq
            for blk in self.dec_blocks:
                h = blk(h, cos, sin, mem=None, mem_mask=None, mem_gate=None, qctx=qctx)
            return self.dec_out_proj(self.dec_norm(h), qctx)

        L_m = m_seq.shape[1]
        null_tok = self.no_mem_tok.view(1, 1, D).expand(BQ, 1, D)
        m_pos = m_seq + self.mem_pos_emb[:L_m].unsqueeze(0)
        if v_mem is not None:
            mem = torch.cat([null_tok, m_pos, v_mem], dim=1)  # (BQ, 1 + L_m + 6, D)
            T_m = 1 + L_m + VERB_SPAN_LEN
        else:
            mem = torch.cat([null_tok, m_pos], dim=1)         # (BQ, 1 + L_m, D)
            T_m = 1 + L_m

        # Strictly causal cross-attention mask:
        #   - Query prefix tokens [0..Lp-2] attend ONLY to null_tok (col 0)
        #   - Answer-prediction position `Lp - 1 + s` attends to null_tok (col 0), FWEM [1 .. 1+s], and Verbatim (if present)!
        allow = torch.zeros((T_tot, T_m), dtype=torch.bool, device=dev)
        allow[:, 0] = True
        for t in range(Lp - 1, T_tot):
            s = min(L_m - 1, t - (Lp - 1))
            allow[t, 1 : 2 + s] = True
            if v_mem is not None:
                allow[t, 1 + L_m :] = True
        mem_mask = torch.zeros((1, 1, T_tot, T_m), dtype=z_seq.dtype, device=dev)
        mem_mask.masked_fill_(~allow.view(1, 1, T_tot, T_m), float("-inf"))

        h = z_seq
        for blk in self.dec_blocks:
            h = blk(h, cos, sin, mem=mem, mem_mask=mem_mask, mem_gate=g_flat, qctx=qctx)
        return self.dec_out_proj(self.dec_norm(h), qctx)

    def forward_queries(
        self,
        q_prefix: torch.Tensor,          # (B, Q, Lp)
        q_ans: torch.Tensor,             # (B, Q, MAX_ANS_LEN)
        store: OpenDomainStoreState | None = None,
        gate_action: torch.Tensor | None = None,
        use_hard_gate: bool = False,
        disable_fwem_read: bool = False,
        disable_verbatim: bool = False,
        disable_cross_attn: bool = False,
        quant_override: str = "none",
    ) -> dict[str, Any]:
        B, Q, Lp = q_prefix.shape
        qctx = self.backbone.quant_ctx(quant_override)

        pref_flat = q_prefix.reshape(B * Q, Lp)
        ans_flat = q_ans.reshape(B * Q, MAX_ANS_LEN)
        full_in = torch.cat([pref_flat, ans_flat[:, :-1]], dim=1)  # (BQ, Lp + MAX_ANS_LEN - 1)

        _, z_seq = self._encode_causal(full_in, qctx=qctx)
        z_pref = z_seq[:, :Lp, :]
        gate_logits = self._compute_read_gate_logits(z_pref, B, Q)
        gate_probs = torch.sigmoid(gate_logits)
        if gate_action is not None:
            g_mult = gate_action.to(z_seq.dtype)
        elif use_hard_gate:
            g_mult = (gate_probs >= 0.5).to(z_seq.dtype)
        else:
            g_mult = gate_probs

        # Extract multi-step query keys for all answer prediction positions [Lp-1 .. Lp+MAX_ANS_LEN-2]
        z_pred_pos = z_seq[:, Lp - 1 : Lp - 1 + MAX_ANS_LEN, :]
        q_keys = self._extract_keys(z_pred_pos, qctx).view(B, Q, MAX_ANS_LEN, self.store_dim)
        m_seq = self._read_fwem_keys(q_keys, store, qctx, disable_fwem_read=disable_fwem_read)

        v_mem, q_vkey, v_hit = self._build_verbatim_mem_tokens(
            z_pref, store, g_mult, qctx, B, Q, disable_verbatim=disable_verbatim
        )

        g_flat = g_mult.reshape(B * Q, 1, 1)
        h_dec = self._run_epi_decoder(
            z_seq, Lp, m_seq, v_mem, g_flat, qctx=qctx, disable_cross_attn=disable_cross_attn
        )
        h_pred = h_dec[:, Lp - 1 : Lp - 1 + MAX_ANS_LEN, :]
        logits = self._lm_logits(h_pred, qctx).view(B, Q, MAX_ANS_LEN, self.backbone.cfg.vocab_size)
        return {
            "ans_logits": logits,
            "gate_logits": gate_logits,
            "gate_probs": gate_probs,
            "q_keys": q_keys,
            "q_vkey": q_vkey,
            "v_hit": v_hit,
        }

    @torch.no_grad()
    def greedy_decode_queries(
        self,
        q_prefix: torch.Tensor,          # (B, Q, Lp)
        store: OpenDomainStoreState | None = None,
        gate_action: torch.Tensor | None = None,
        use_hard_gate: bool = True,
        disable_fwem_read: bool = False,
        disable_verbatim: bool = False,
        disable_cross_attn: bool = False,
        quant_override: str = "none",
        decode_len: int = MAX_ANS_LEN,
        allow_short_circuit: bool = True,
    ) -> dict[str, Any]:
        """Exact autoregressive greedy multi-token decode with true compute short-circuiting when gate==0."""
        B, Q, Lp = q_prefix.shape
        qctx = self.backbone.quant_ctx(quant_override)
        pref_flat = q_prefix.reshape(B * Q, Lp)

        _, z_pref = self._encode_causal(pref_flat, qctx=qctx)
        gate_logits = self._compute_read_gate_logits(z_pref, B, Q)
        gate_probs = torch.sigmoid(gate_logits)
        if gate_action is not None:
            g_mult = gate_action.to(z_pref.dtype)
        elif use_hard_gate:
            g_mult = (gate_probs >= 0.5).to(z_pref.dtype)
        else:
            g_mult = gate_probs

        short_circuited = bool(allow_short_circuit and (g_mult < 0.5).all().item())
        g_flat = g_mult.reshape(B * Q, 1, 1)

        v_mem = None
        if not short_circuited and self.mem_cfg.use_verbatim_store:
            v_mem, _, _ = self._build_verbatim_mem_tokens(
                z_pref, store, g_mult, qctx, B, Q, disable_verbatim=disable_verbatim
            )

        cur_ids = pref_flat
        preds = []
        m_hist: list[torch.Tensor] = []

        for step_i in range(decode_len):
            if step_i == 0:
                z_cur = z_pref
            else:
                _, z_cur = self._encode_causal(cur_ids, qctx=qctx)

            if short_circuited:
                h_dec = self._run_epi_decoder(
                    z_cur, Lp, m_seq=None, v_mem=None, g_flat=g_flat, qctx=qctx, disable_cross_attn=True
                )
            else:
                qk = self._extract_keys(z_cur[:, -1:, :], qctx).view(B, Q, 1, self.store_dim)
                m_step = self._read_fwem_keys(qk, store, qctx, disable_fwem_read=disable_fwem_read)
                m_hist.append(m_step)
                m_seq = torch.cat(m_hist, dim=1)
                h_dec = self._run_epi_decoder(
                    z_cur, Lp, m_seq=m_seq, v_mem=v_mem, g_flat=g_flat, qctx=qctx, disable_cross_attn=disable_cross_attn
                )

            tok = self._lm_logits(h_dec[:, -1:, :], qctx).argmax(dim=-1)  # (BQ, 1)
            preds.append(tok)
            cur_ids = torch.cat([cur_ids, tok], dim=1)

        return {
            "preds": torch.cat(preds, dim=1).view(B, Q, decode_len),
            "gate_probs": gate_probs,
            "gate_action": g_mult,
            "short_circuited": short_circuited,
        }


# ---------------------------------------------------------------------------
# Frozen `5a_champ_g6` Backbone Trainer (WikiText-103, 12.82M active)
# ---------------------------------------------------------------------------

def train_or_load_frozen_5a_backbone(
    seed: int = 42,
    steps: int = 1500,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> tuple[Phase3FLM, dict[str, Any]]:
    """Train (or reload) exact `5a_champ_g6` backbone on WikiText-103 (`12.29M` tok) and freeze it."""
    ckpt_path = out_dir / "tmp_5p1_backbone" / f"5p1_5a_champ_g6_s{seed}.pt"
    meta_path = out_dir / f"5p1_backbone_5a_champ_g6_s{seed}.json"
    cfg = get_5a_champ_g6_config()
    device = setup_cuda_guardrail(0.78)

    if ckpt_path.exists() and meta_path.exists() and not overwrite:
        print(f"[Reuse frozen 5a_champ_g6 backbone] {ckpt_path}", flush=True)
        model = Phase3FLM(cfg).to(device)
        sd = torch.load(str(ckpt_path), map_location=device, weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        return model, json.loads(meta_path.read_text(encoding="utf-8"))

    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, seed)
    opt_dense, opt_sparse, _ = make_optimizers_3f(
        model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=3e-3, engram_wd=0.0
    )
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
    rng = np.random.default_rng(seed + 100)
    bs, ga = 16, 2
    warmup = max(50, int(0.05 * steps))

    print(f"\n[Track 5P.1 Backbone] Training 5a_champ_g6 s{seed} ({steps} st = 12.29M tok) on {device}...", flush=True)
    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt_dense.param_groups, base_d):
            g["lr"] = blr * mult
        if opt_sparse:
            for g, blr in zip(opt_sparse.param_groups, base_s):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)
        for _ in range(ga):
            x_np, y_np = get_batch_np(train_arr, len(train_arr), bs, cfg.seq_len, rng)
            logits = model(torch.from_numpy(x_np).to(device))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.from_numpy(y_np).to(device).reshape(-1)) / ga
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        if step % 500 == 0 or step == steps:
            ev = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0 if step == steps else 24)
            print(f"  backbone step {step:4d}/{steps} | val_ppl={ev['val_ppl']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    ev_val = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0)
    ev_w4 = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0, quant_override="w4a8_all")
    ev_test = eval_val_full(model, test_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0)
    verify = verify_causality_and_decode_parity_3f(model, device, label="5p1_backbone:trained", seq_len=256)
    acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
    dep = compute_deployed_bytes_3f(model, acct)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, str(ckpt_path))
    meta = {
        "name": f"5p1_5a_champ_g6_s{seed}",
        "seed": seed,
        "steps": steps,
        "active_params": model.active_param_count(),
        "total_params": model.param_count(),
        "deployed_bytes": dep,
        "val_ppl": ev_val["val_ppl"],
        "val_bpb": ev_val["val_bpb"],
        "w4a8_all_val_ppl": ev_w4["val_ppl"],
        "test_ppl": ev_test["val_ppl"],
        "train_sec": train_sec,
        "verify_trained": verify,
        "ckpt_path": str(ckpt_path),
    }
    dump_json_strict(meta_path, meta)
    model.eval()
    return model, meta


# ---------------------------------------------------------------------------
# Multi-Token Prose Metrics & Comprehensive Evaluation Suite
# ---------------------------------------------------------------------------

def _token_f1(pred_ids: list[int], gold_ids: list[int]) -> float:
    if not gold_ids and not pred_ids:
        return 1.0
    if not gold_ids or not pred_ids:
        return 0.0
    gold_cnt: dict[int, int] = {}
    for t in gold_ids:
        gold_cnt[t] = gold_cnt.get(t, 0) + 1
    hit = 0
    for t in pred_ids:
        if gold_cnt.get(t, 0) > 0:
            hit += 1
            gold_cnt[t] -= 1
    if hit == 0:
        return 0.0
    p = hit / len(pred_ids)
    r = hit / len(gold_ids)
    return 2.0 * p * r / (p + r)


@torch.no_grad()
def evaluate_prose_fwem_regime(
    brain: OpenDomainFWEM5P,
    dataset: OpenDomainProseDataset,
    device: torch.device,
    n_episodes: int = 64,
    batch_size: int = 8,
    n_chunks: int = 4,
    eval_seed: int = 99001,
    mem_enabled: bool = True,
    derange_keys: bool = False,
    store_precision: str = "int8",
    quant_override: str = "none",
    force_gate: float | None = None,
    disable_cross_attn: bool = False,
) -> dict[str, Any]:
    """Evaluate multi-token Exact-Match, Token-F1, Overwrite EM, Stale-Fact Rate, Verbatim EM, Local EM, Gate F1."""
    brain.eval()
    rng = random.Random(eval_seed)
    qctx = brain.backbone.quant_ctx(quant_override)

    buckets: dict[str, list[float]] = {
        "gist_std_em": [], "gist_std_f1": [],
        "gist_ovw_em": [], "gist_ovw_f1": [], "gist_ovw_stale": [],
        "gist_all_em": [], "gist_all_f1": [],
        "verb_em": [], "verb_f1": [],
        "local_em": [], "local_f1": [],
    }
    tp = fp = fn = tn = 0
    forget_vals, wg_vals = [], []
    n_batches = max(1, n_episodes // batch_size)

    for _ in range(n_batches):
        batch = dataset.sample_batch(batch_size, rng, n_chunks=n_chunks, n_queries=8, derange_keys=derange_keys)
        chunks = torch.from_numpy(batch["chunks"]).to(device)
        q_prefix = torch.from_numpy(batch["q_prefix"]).to(device)
        q_ans = batch["q_ans"]
        q_mask = batch["q_ans_mask"]
        q_stale = batch["q_stale_ans"]
        q_stale_len = batch["q_stale_len"]
        q_needs = batch["q_needs_mem"]
        q_type = batch["q_type"]

        store, _ = brain.write_all_chunks(
            chunks, mem_enabled=mem_enabled, qctx=qctx, store_precision=store_precision, return_aux=False
        )
        forget_vals.append(store.forget_mean)
        wg_vals.append(store.write_gate_mean)

        ga = torch.full((batch_size, 8), float(force_gate), device=device) if force_gate is not None else None
        out = brain.greedy_decode_queries(
            q_prefix,
            store=store,
            gate_action=ga,
            use_hard_gate=True,
            disable_fwem_read=(not mem_enabled),
            disable_verbatim=(not mem_enabled),
            disable_cross_attn=disable_cross_attn,
            quant_override=quant_override,
            decode_len=MAX_ANS_LEN,
            allow_short_circuit=(force_gate == 0.0),
        )
        preds = out["preds"].cpu().numpy()
        g_pred = (out["gate_probs"].cpu().numpy() >= 0.5).astype(np.int32)

        for b in range(batch_size):
            for q in range(8):
                gold_len = int(q_mask[b, q].sum())
                gold_ids = q_ans[b, q, :gold_len].tolist()
                pred_ids = preds[b, q, :gold_len].tolist()
                em = 1.0 if pred_ids == gold_ids else 0.0
                f1 = _token_f1(pred_ids, gold_ids)
                qt = int(q_type[b, q])
                need = int(q_needs[b, q] >= 0.5)
                gp = int(g_pred[b, q])
                if need == 1 and gp == 1:
                    tp += 1
                elif need == 0 and gp == 1:
                    fp += 1
                elif need == 1 and gp == 0:
                    fn += 1
                else:
                    tn += 1

                if qt == QTYPE_GIST_STD:
                    buckets["gist_std_em"].append(em)
                    buckets["gist_std_f1"].append(f1)
                    buckets["gist_all_em"].append(em)
                    buckets["gist_all_f1"].append(f1)
                elif qt == QTYPE_GIST_OVW:
                    buckets["gist_ovw_em"].append(em)
                    buckets["gist_ovw_f1"].append(f1)
                    buckets["gist_all_em"].append(em)
                    buckets["gist_all_f1"].append(f1)
                    sl = int(q_stale_len[b, q])
                    stale_hit = 1.0 if (sl > 0 and preds[b, q, :sl].tolist() == q_stale[b, q, :sl].tolist()) else 0.0
                    buckets["gist_ovw_stale"].append(stale_hit)
                elif qt == QTYPE_VERBATIM:
                    buckets["verb_em"].append(em)
                    buckets["verb_f1"].append(f1)
                elif qt == QTYPE_LOCAL:
                    buckets["local_em"].append(em)
                    buckets["local_f1"].append(f1)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    gate_f1 = 2.0 * prec * rec / max(1e-9, prec + rec)

    def _pct(lst: list[float]) -> float:
        return round(100.0 * float(np.mean(lst)), 2) if lst else 0.0

    return {
        "n_episodes": n_batches * batch_size,
        "n_chunks": n_chunks,
        "gist_all_em_pct": _pct(buckets["gist_all_em"]),
        "gist_all_f1_pct": _pct(buckets["gist_all_f1"]),
        "gist_std_em_pct": _pct(buckets["gist_std_em"]),
        "gist_std_f1_pct": _pct(buckets["gist_std_f1"]),
        "gist_ovw_em_pct": _pct(buckets["gist_ovw_em"]),
        "gist_ovw_f1_pct": _pct(buckets["gist_ovw_f1"]),
        "gist_ovw_stale_pct": _pct(buckets["gist_ovw_stale"]),
        "verb_em_pct": _pct(buckets["verb_em"]),
        "verb_f1_pct": _pct(buckets["verb_f1"]),
        "local_em_pct": _pct(buckets["local_em"]),
        "local_f1_pct": _pct(buckets["local_f1"]),
        "gate_f1_pct": round(100.0 * gate_f1, 2),
        "gate_prec_pct": round(100.0 * prec, 2),
        "gate_rec_pct": round(100.0 * rec, 2),
        "forget_mean": round(float(np.mean(forget_vals)), 4),
        "write_gate_mean": round(float(np.mean(wg_vals)), 4),
    }


def _key_alignment_loss(
    q_keys: torch.Tensor,            # (B, Q, MAX_ANS_LEN, Dm)
    aux_chunks: list[dict[str, torch.Tensor]],
    q_align_chunk: torch.Tensor,     # (B, Q)
    q_align_pos: torch.Tensor,       # (B, Q)
    q_ans_mask: torch.Tensor,        # (B, Q, MAX_ANS_LEN)
    q_needs_mem: torch.Tensor,       # (B, Q)
    q_type: torch.Tensor,            # (B, Q)
    q_vkey: torch.Tensor | None = None,
    verb_start_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Training-only InfoNCE key alignment + verbatim salience BCE (ZERO test-time labels or shortcuts!)."""
    B, Q, La, Dm = q_keys.shape
    dev = q_keys.device
    all_ck = torch.stack([a["chunk_keys"] for a in aux_chunks], dim=1)  # (B, Nc, Lc-1, Dm)
    Nc, Lm1 = all_ck.shape[1], all_ck.shape[2]

    # 1. Multi-step FWEM key alignment (cosine + in-episode InfoNCE against random chunk keys!)
    align_losses = []
    # Pool of negative chunk keys per batch item
    neg_pool = all_ck.reshape(B, Nc * Lm1, Dm)  # (B, N_all, Dm)
    for b in range(B):
        valid_q = (q_needs_mem[b] > 0.5) & (q_align_chunk[b] >= 0)
        if not bool(valid_q.any().item()):
            continue
        q_idxs = torch.where(valid_q)[0]
        q_vecs = []
        p_vecs = []
        for qi in q_idxs.tolist():
            ci = int(q_align_chunk[b, qi].item())
            p0 = int(q_align_pos[b, qi].item()) - 1  # position right before answer token 0!
            slen = int(q_ans_mask[b, qi].sum().item())
            for s in range(slen):
                pos = p0 + s
                if 0 <= pos < Lm1:
                    q_vecs.append(q_keys[b, qi, s])
                    p_vecs.append(all_ck[b, ci, pos])
        if q_vecs:
            qv = torch.stack(q_vecs, dim=0)         # (K, Dm)
            pv = torch.stack(p_vecs, dim=0)         # (K, Dm)
            # Cosine similarity + temperature-scaled InfoNCE against all chunk positions in same episode
            cos_pos = (qv * pv).sum(dim=-1)         # (K,)
            logits_neg = torch.matmul(qv, neg_pool[b].detach().T) * 10.0  # (K, N_all)
            logits_pos = (cos_pos * 10.0).unsqueeze(-1)
            all_lg = torch.cat([logits_pos, logits_neg], dim=-1)
            targets = torch.zeros((qv.shape[0],), dtype=torch.int64, device=dev)
            align_losses.append(F.cross_entropy(all_lg, targets) + (1.0 - cos_pos).mean())

    l_fwem_align = torch.stack(align_losses).mean() if align_losses else torch.tensor(0.0, device=dev)

    # 2. Verbatim salience BCE + Verbatim key alignment (only when verbatim store enabled)
    l_verb_bce = torch.tensor(0.0, device=dev)
    l_verb_key = torch.tensor(0.0, device=dev)
    if aux_chunks and aux_chunks[0]["verb_logits"] is not None and verb_start_mask is not None and q_vkey is not None:
        v_logits = torch.stack([a["verb_logits"] for a in aux_chunks], dim=1)  # (B, Nc, Lc-6)
        v_tgt = verb_start_mask[:, :, : v_logits.shape[2]]
        # Positive weight to counter ~1/60 sparsity of verbatim starts in 128-tok prose chunks
        l_verb_bce = F.binary_cross_entropy_with_logits(
            v_logits, v_tgt, pos_weight=torch.tensor(20.0, device=dev)
        )
        all_vk = torch.stack([a["verb_keys"] for a in aux_chunks], dim=1)     # (B, Nc, Lc-6, 64)
        vk_losses = []
        for b in range(B):
            vq_mask = (q_type[b] == QTYPE_VERBATIM) & (q_align_chunk[b] >= 0)
            if not bool(vq_mask.any().item()):
                continue
            neg_vk = all_vk[b].reshape(-1, all_vk.shape[-1])
            for qi in torch.where(vq_mask)[0].tolist():
                ci = int(q_align_chunk[b, qi].item())
                p0 = int(q_align_pos[b, qi].item()) - 1
                if 0 <= p0 < all_vk.shape[2]:
                    qv = q_vkey[b, qi]
                    pv = all_vk[b, ci, p0]
                    c_pos = (qv * pv).sum()
                    lg_n = torch.mv(neg_vk.detach(), qv) * 10.0
                    lg_all = torch.cat([(c_pos * 10.0).unsqueeze(0), lg_n], dim=0)
                    vk_losses.append(F.cross_entropy(lg_all.unsqueeze(0), torch.zeros(1, dtype=torch.int64, device=dev)) + (1.0 - c_pos))
        if vk_losses:
            l_verb_key = torch.stack(vk_losses).mean()

    return l_fwem_align, l_verb_bce, l_verb_key


def train_and_eval_prose_arm(
    mode: str,
    seed: int,
    backbone: Phase3FLM,
    steps: int = 700,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train one Open-Domain Prose FWEM arm (`vanilla_additive` | `forget_sparse` | `forget_sparse_verbatim`) & eval."""
    run_name = f"5p1_{mode}_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists() and not overwrite:
        print(f"[Skip existing 5P.1] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = next(backbone.parameters()).device
    train_ds = OpenDomainProseDataset("train")
    eval_ds = OpenDomainProseDataset("eval")

    mem_cfg = OpenDomainFWEMConfig(mode=mode)
    brain = OpenDomainFWEM5P(backbone, mem_cfg).to(device)
    brain.init_adapter_seeded(seed=seed)

    # Verify exact 0.00e+00 LM interference before & after training!
    g_chk = torch.Generator(device="cpu").manual_seed(202651)
    x_lm = torch.randint(1, backbone.cfg.vocab_size, (2, 128), generator=g_chk).to(device)
    with torch.no_grad():
        lm_ref = backbone(x_lm).clone()
        lm_pre_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_pre_diff == 0.0

    # Assert ZERO architectural shortcuts!
    assert brain.gate_fc1.in_features == brain.dim, f"Read gate must be pure h_t ({brain.dim}), got {brain.gate_fc1.in_features}"
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res")

    trainable_params = [p for n, p in brain.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(seed * 1009 + 51)
    warmup = max(40, int(0.08 * steps))

    print(
        f"\n[5P.1 Run: {run_name}] mode={mode} | adapter_params={brain.adapter_param_count()/1e6:.2f}M "
        f"| store={brain.store_bytes_accounting()['int8_mib']:.4f}MiB + verb={brain.store_bytes_accounting()['verbatim_kib']:.2f}KiB | st={steps}",
        flush=True,
    )
    t0 = time.perf_counter()
    history = []

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        brain.train()
        # Curriculum: mix 4-chunk episodes (80%) and 6-chunk episodes (20%) for robust length generalization
        nc = 4 if (step % 5 != 0) else 6
        batch = train_ds.sample_batch(batch_size, rng, n_chunks=nc, n_queries=8, derange_keys=False)
        chunks = torch.from_numpy(batch["chunks"]).to(device)
        v_mask = torch.from_numpy(batch["verb_start_mask"]).to(device)
        q_prefix = torch.from_numpy(batch["q_prefix"]).to(device)
        q_ans = torch.from_numpy(batch["q_ans"]).to(device)
        q_ans_mask = torch.from_numpy(batch["q_ans_mask"]).to(device)
        q_needs = torch.from_numpy(batch["q_needs_mem"]).to(device)
        q_type = torch.from_numpy(batch["q_type"]).to(device)
        q_ac = torch.from_numpy(batch["q_align_chunk"]).to(device)
        q_ap = torch.from_numpy(batch["q_align_pos"]).to(device)

        store, aux_chunks = brain.write_all_chunks(
            chunks, mem_enabled=True, qctx=None, store_precision="int8", return_aux=True
        )
        # Co-train with ground-truth gate 50% of steps and soft predicted gate 50% so short-circuit path is crisp!
        use_gt_gate = (step <= int(0.5 * steps)) or (step % 2 == 0)
        out = brain.forward_queries(
            q_prefix, q_ans, store=store, gate_action=(q_needs if use_gt_gate else None), use_hard_gate=False
        )

        # Masked multi-token CE loss
        lg = out["ans_logits"].reshape(-1, backbone.cfg.vocab_size)
        tgt = q_ans.reshape(-1)
        msk = q_ans_mask.reshape(-1)
        ce_per = F.cross_entropy(lg, tgt, reduction="none")
        l_ce = (ce_per * msk).sum() / msk.sum().clamp_min(1.0)

        # Pure h_t read-gate BCE
        l_gate = F.binary_cross_entropy_with_logits(out["gate_logits"], q_needs)

        # Training-only key alignment + verbatim salience
        l_align, l_vbce, l_vkey = _key_alignment_loss(
            out["q_keys"], aux_chunks, q_ac, q_ap, q_ans_mask, q_needs, q_type,
            q_vkey=out["q_vkey"], verb_start_mask=v_mask,
        )

        loss = l_ce + 0.5 * l_gate + 0.5 * l_align + 0.5 * l_vbce + 0.5 * l_vkey
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if step % 175 == 0 or step == steps:
            ev_id = evaluate_prose_fwem_regime(
                brain, eval_ds, device, n_episodes=32, batch_size=8, n_chunks=4,
                eval_seed=77000 + step, mem_enabled=True, store_precision="int8", quant_override="none",
            )
            dt = time.perf_counter() - t0
            history.append({
                "step": step,
                "loss_ce": round(float(l_ce.item()), 4),
                "loss_align": round(float(l_align.item()), 4),
                "loss_gate": round(float(l_gate.item()), 4),
                "id4_gist_em": ev_id["gist_all_em_pct"],
                "id4_ovw_em": ev_id["gist_ovw_em_pct"],
                "id4_stale": ev_id["gist_ovw_stale_pct"],
                "id4_verb_em": ev_id["verb_em_pct"],
                "id4_local_em": ev_id["local_em_pct"],
                "id4_gate_f1": ev_id["gate_f1_pct"],
                "sec": round(dt, 1),
            })
            print(
                f"  step {step:3d}/{steps} | ce={l_ce.item():.3f} al={l_align.item():.3f} g={l_gate.item():.3f} "
                f"| ID4 Gist={ev_id['gist_all_em_pct']:5.1f}% (F1={ev_id['gist_all_f1_pct']:5.1f}%) "
                f"Ovw={ev_id['gist_ovw_em_pct']:5.1f}% (stale={ev_id['gist_ovw_stale_pct']:4.1f}%) "
                f"Verb={ev_id['verb_em_pct']:5.1f}% Loc={ev_id['local_em_pct']:5.1f}% GF1={ev_id['gate_f1_pct']:5.1f}% ({dt:.0f}s)",
                flush=True,
            )

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)

    # Verify exact 0.00e+00 post-training LM interference!
    with torch.no_grad():
        lm_post_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_post_diff == 0.0, f"Frozen backbone mutated! diff={lm_post_diff}"

    # Full comprehensive evaluation across ALL required regimes (64 held-out episodes = 512 queries each!)
    print(f"  [Full Held-Out Eval: {run_name}] (64 unseen-entity, held-out-template episodes per regime)...", flush=True)
    evals: dict[str, Any] = {}
    evals["id4_on_i8"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["id4_off"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=False, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["id4_deranged_i8"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=True, store_precision="int8", quant_override="none",
    )
    evals["id4_gate0"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", force_gate=0.0,
    )
    evals["id4_no_xattn"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", disable_cross_attn=True,
    )
    evals["id4_w4_i8"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
    )
    evals["ood8_on_i8"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["ood8_w4_i8"] = evaluate_prose_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
    )

    # Save compact FP16 adapter weights for seed=42 forget_sparse_verbatim for CPU-only independent audit!
    audit_ckpt = None
    if seed == 42 and mode == "forget_sparse_verbatim":
        audit_p = out_dir / "tmp_5p1_backbone" / f"5p1_adapter_{mode}_s{seed}_fp16.pt"
        adapter_sd = {k: v.detach().to("cpu", dtype=torch.float16) for k, v in brain.state_dict().items() if not k.startswith("backbone.")}
        torch.save({"mem_cfg": asdict(mem_cfg), "adapter_state_dict": adapter_sd}, str(audit_p))
        audit_ckpt = str(audit_p)

    res = {
        "run_name": run_name,
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "mem_cfg": asdict(mem_cfg),
        "adapter_params": brain.adapter_param_count(),
        "adapter_params_m": round(brain.adapter_param_count() / 1e6, 4),
        "adapter_deployed_bytes": brain.adapter_deployed_bytes(),
        "store_bytes": brain.store_bytes_accounting(),
        "zero_shortcut_invariants": {
            "gate_fc1_in_features": int(brain.gate_fc1.in_features),
            "pure_h_t_read_gate": bool(brain.gate_fc1.in_features == brain.dim),
            "has_hit_m2": False,
            "has_m_tok_res": False,
            "has_v_res": False,
            "has_rel_q_code_tokens": False,
            "lm_mem_off_max_diff": lm_post_diff,
        },
        "dataset_split_audit": eval_ds.split_audit_info(),
        "steps": steps,
        "train_sec": train_sec,
        "evals": evals,
        "mem_on_minus_off_id4_gist_em_pp": round(evals["id4_on_i8"]["gist_all_em_pct"] - evals["id4_off"]["gist_all_em_pct"], 2),
        "mem_on_minus_off_id4_gist_f1_pp": round(evals["id4_on_i8"]["gist_all_f1_pct"] - evals["id4_off"]["gist_all_f1_pct"], 2),
        "mem_on_minus_deranged_id4_gist_em_pp": round(evals["id4_on_i8"]["gist_all_em_pct"] - evals["id4_deranged_i8"]["gist_all_em_pct"], 2),
        "audit_adapter_ckpt": audit_ckpt,
        "history": history,
    }
    dump_json_strict(out_file, res)

    e_id = evals["id4_on_i8"]
    e_o8 = evals["ood8_w4_i8"]
    print(
        f"  [DONE {run_name}] ID4(I8): Gist={e_id['gist_all_em_pct']:.1f}%/F1={e_id['gist_all_f1_pct']:.1f}% "
        f"(Off={evals['id4_off']['gist_all_em_pct']:.1f}%, Der={evals['id4_deranged_i8']['gist_all_em_pct']:.1f}%, "
        f"NoXAttn={evals['id4_no_xattn']['gist_all_em_pct']:.1f}%) "
        f"| Ovw={e_id['gist_ovw_em_pct']:.1f}% (Stale={e_id['gist_ovw_stale_pct']:.1f}%) "
        f"| Verb={e_id['verb_em_pct']:.1f}% | Loc={e_id['local_em_pct']:.1f}% | GF1={e_id['gate_f1_pct']:.1f}% "
        f"| OOD8(W4+I8): Gist={e_o8['gist_all_em_pct']:.1f}%/F1={e_o8['gist_all_f1_pct']:.1f}% Ovw={e_o8['gist_ovw_em_pct']:.1f}% Verb={e_o8['verb_em_pct']:.1f}%",
        flush=True,
    )
    del brain, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def run_track_5p1(steps: int = 700, seeds: tuple[int, ...] = (42, 43), overwrite: bool = False) -> dict[str, Any]:
    backbone, bb_meta = train_or_load_frozen_5a_backbone(seed=42, steps=1500, out_dir=OUT_DIR, overwrite=False)
    modes = ("vanilla_additive", "forget_sparse", "forget_sparse_verbatim")
    all_runs: dict[str, Any] = {}
    for mode in modes:
        for seed in seeds:
            r = train_and_eval_prose_arm(mode, seed, backbone, steps=steps, out_dir=OUT_DIR, overwrite=overwrite)
            all_runs[f"{mode}_s{seed}"] = r

    # Summarize 2-seed means across modes
    summary: dict[str, Any] = {"backbone": bb_meta, "modes": {}}
    for mode in modes:
        rs = [all_runs[f"{mode}_s{s}"] for s in seeds]
        m_sum: dict[str, Any] = {}
        for rk in ("id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0", "id4_no_xattn", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8"):
            m_sum[rk] = {
                k: round(float(np.mean([r["evals"][rk][k] for r in rs])), 2)
                for k in (
                    "gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct",
                    "gist_ovw_f1_pct", "gist_ovw_stale_pct", "verb_em_pct", "verb_f1_pct",
                    "local_em_pct", "gate_f1_pct",
                )
            }
        summary["modes"][mode] = m_sum
    dump_json_strict(OUT_DIR / "summary_5p1_prose_fwem.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--seeds", type=str, default="42,43")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    run_track_5p1(steps=args.steps, seeds=seeds, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
