"""Phase 5 — Gate 5R Track 5R.2: Multi-Slot Span-Write Open-Domain Prose `Forget-Sparse FWEM`
on Frozen `12.8M` `5a_champ_g6` AND Frozen `28.6M` `5m_med_champ_g6`.

Upgrades Gate 5P.1's zero-shortcut open-domain prose `Forget-Sparse FWEM` with TWO clean,
zero-shortcut improvements:
  1. Multi-Slot Span-Vector Write (`K_slots = 4` learned orthogonalized span-slot key/value
     updates per evicted chunk position vs `K_slots = 1` pooled single-vector write):
       - Exact same `0.3779 MiB` (`396,288 B`) per-neuron INT8 FWEM store (`M=768, Dm=256`).
       - Exact `5.000 KiB` (`5,120 B`) schema-free learned-key Verbatim eviction store.
       - Quaternion-anchored + learned residual + exact Modified Gram-Schmidt orthonormal slot
         keys (`<k_i, k_j> = delta_ij`, `max |K K^T - I| < 1e-5`) so all `K=4` span slots
         activate disjoint top-24 sparse neuron sets during write, and ALL `K=4` old slots are
         erased synchronously on cross-chunk fact overwrites!
       - Exact batched WY unit-lower-triangular sparse delta solve (`torch.linalg.solve_triangular`)
         over all `N_upd = (Lc - 1) * K_slots` updates (`< 1e-5` max diff vs sequential step-by-step!).
       - Single-shot parallel span-slot read at query prefix end `z_pref[-1]` -> ZERO autoregressive
         key drift during multi-token answer generation!
  2. Backbone Scaling Comparison on BOTH:
       - Frozen `12.8M` `5a_champ_g6` (`D=384, 6L, 6h/2kv, mlp=1024`)
       - Frozen `28.6M` `5m_med_champ_g6` (`D=512, 8L, 8h/2kv, mlp=1536`)
     across `2` seeds (`42, 43`), preserving ALL Gate 5P.1 zero-shortcut invariants:
       - `0` special trigger tokens (WikiText-103 BPE `vocab=8192`)
       - `0` `hit_m2` (pure `h_t` read gate `gate_fc1.in_features == D`)
       - `0` `m_tok_res` and `0` `v_res` (attention-only `EpiReadout`, `NoXAttn` collapses recall!)
       - `0.00e+00` `Mem-Off` LM interference on frozen backbones!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import RMSNorm
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    eval_val_full,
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
from math_for_llms.phase5.gate5m_model import (
    dump_json_strict,
    export_compact_rescorer_5m,
    load_compact_rescorer_5m,
)
from math_for_llms.phase5.gate5p_prose_data import (
    MAX_ANS_LEN,
    QTYPE_GIST_OVW,
    QTYPE_GIST_STD,
    QTYPE_LOCAL,
    QTYPE_VERBATIM,
    VERB_SPAN_LEN,
    OpenDomainProseDataset,
)
from math_for_llms.phase5.gate5p_prose_fwem import (
    CausalAdapterBlock5P,
    LearnedKeyVerbatimStore5P,
    OpenDomainStoreState,
    _token_f1,
)
from math_for_llms.phase5.gate5r_configs import get_gate5r_configs
from math_for_llms.phase5.models_5a import (
    _rms_norm_no_param,
    make_fixed_orthonormal_w1,
    quantize_store_tensor,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5r"


def quaternion_orthogonal_slots(k_base: torch.Tensor, k_slots: int) -> torch.Tensor:
    """Apply exact block-4x4 quaternion isometries `Q_0..Q_{K-1}` to `k_base (..., Dm)`.

    For EVERY vector `k_base` with `Dm % 4 == 0`:
      - `||Q_j k_base||_2 == ||k_base||_2` (exact isometry)
      - `<Q_i k_base, Q_j k_base> == 0` identically for all `i != j`!
    """
    if k_slots == 1:
        return k_base.unsqueeze(-2)
    assert k_slots == 4, f"Supported k_slots in (1, 4), got {k_slots}"
    assert k_base.shape[-1] % 4 == 0
    lead = k_base.shape[:-1]
    Dm = k_base.shape[-1]
    q = k_base.reshape(*lead, Dm // 4, 4)
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    s0 = k_base
    s1 = torch.stack([-b, a, -d, c], dim=-1).reshape(*lead, Dm)
    s2 = torch.stack([-c, d, a, -b], dim=-1).reshape(*lead, Dm)
    s3 = torch.stack([-d, -c, b, a], dim=-1).reshape(*lead, Dm)
    return torch.stack([s0, s1, s2, s3], dim=-2)  # (..., 4, Dm)


def gram_schmidt_orthonormalize_slots(raw_slots: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Modified Gram-Schmidt orthonormalization across slot axis `-2` -> `(..., K, Dm)`."""
    K = raw_slots.shape[-2]
    if K == 1:
        return F.normalize(raw_slots, p=2, dim=-1, eps=eps)
    orth: list[torch.Tensor] = []
    for j in range(K):
        v = raw_slots[..., j, :]
        for u in orth:
            v = v - (v * u).sum(dim=-1, keepdim=True) * u
        orth.append(F.normalize(v, p=2, dim=-1, eps=eps))
    return torch.stack(orth, dim=-2)


@dataclass
class SpanWriteFWEMConfig5R:
    k_slots: int = 4                  # 1 = single pooled span vector; 4 = multi-slot orthogonalized span write
    store_neurons: int = 768
    store_dim: int = 256              # Exact 2 * 768 * 256 -> 0.3779 MiB INT8 (same for K=1 and K=4!)
    topk_neurons: int = 24            # 24 / 768 = 3.125% sparse
    forget_init_bias: float = 2.0
    enc_layers: int = 2
    dec_layers: int = 2
    gate_hidden: int = 128
    use_forget: bool = True
    use_verbatim_store: bool = True
    verbatim_slots: int = 64          # Exact 64 * 80 B = 5,120 B = 5.000 KiB
    verbatim_key_dim: int = 64
    verbatim_cos_thresh: float = 0.55
    verbatim_overwrite_cos: float = 0.85


class MultiSlotSpanFWEM5R(nn.Module):
    """Zero-Shortcut Multi-Slot Span-Write `Forget-Sparse FWEM` (`K_slots` in `{1, 4}`)."""

    def __init__(self, backbone: Phase3FLM, mem_cfg: SpanWriteFWEMConfig5R | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.mem_cfg = mem_cfg if mem_cfg is not None else SpanWriteFWEMConfig5R()
        assert self.mem_cfg.k_slots in (1, 4)
        D = int(self.backbone.cfg.dim)
        Dm = int(self.mem_cfg.store_dim)
        M = int(self.mem_cfg.store_neurons)
        K = int(self.mem_cfg.k_slots)
        self.dim = D
        self.store_dim = Dm
        self.k_slots = K

        # Fixed orthonormal blank store W1_init (M, Dm) -> exact 0.3779 MiB INT8 for (W1, W2)
        self.register_buffer("w1_init", make_fixed_orthonormal_w1(M, Dm, seed=314159), persistent=True)

        # Causal episodic encoder adapter on top of frozen backbone h_bb + input token embedding
        self.x_in_proj = Phase3QuantLinear(D, D, tag="fwem")
        self.enc_blocks = nn.ModuleList([
            CausalAdapterBlock5P(D, heads=self.backbone.cfg.heads, use_cross_attn=False)
            for _ in range(self.mem_cfg.enc_layers)
        ])
        self.enc_norm = RMSNorm(D)

        # Base key + learned slot-key residual (orthonormalized via quaternion anchor + Modified Gram-Schmidt)
        self.w_key = Phase3QuantLinear(D, Dm, tag="fwem")
        if K > 1:
            self.w_slot_k = Phase3QuantLinear(D, K * Dm, tag="fwem")
        else:
            self.w_slot_k = None

        # Multi-token span value encoder (eviction-time strictly within completed chunk!)
        # Maps 6 upcoming token embeddings -> K_slots value vectors in R^{Dm}
        self.w_val = Phase3QuantLinear(D, Dm, tag="fwem")
        self.span_tok_pos = nn.Parameter(torch.zeros(MAX_ANS_LEN, Dm))
        # Learned span-to-slot mixing matrix (K_slots, MAX_ANS_LEN=6) + slot-specific linear refiner
        self.span_slot_mix = nn.Parameter(torch.zeros(K, MAX_ANS_LEN))
        if K == 4:
            # Dedicated tail combiner for tokens [3, 4, 5] into slot 3 so all 6 tokens fit cleanly!
            self.w_tail_proj = Phase3QuantLinear(3 * Dm, Dm, tag="fwem")
        else:
            self.w_tail_proj = None
        self.w_out = Phase3QuantLinear(Dm, D, tag="fwem")

        # Pure hidden-state write gate and forget gate
        self.w_write_gate = nn.Linear(D, 1, bias=True)
        self.w_forget = nn.Linear(D, 1, bias=True)
        self.key_temp = nn.Parameter(torch.tensor(5.0))
        self.read_scale = nn.Parameter(torch.tensor(1.0))

        # STRICTLY PURE `h_t` READ GATE (`in_features == D`, ZERO `hit_m2`!)
        self.gate_fc1 = nn.Linear(D, self.mem_cfg.gate_hidden, bias=True)
        self.gate_fc2 = nn.Linear(self.mem_cfg.gate_hidden, 1, bias=True)

        # Attention-only episodic decoder readout (ZERO `m_tok_res`, ZERO `v_res`!)
        self.no_mem_tok = nn.Parameter(torch.randn(D) * 0.02)
        self.span_pos_emb = nn.Parameter(torch.randn(K, D) * 0.02)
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
            h = int.from_bytes(hashlib.sha256(f"gate5r2:{seed}:{name}".encode("utf-8")).digest()[:8], "little")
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
            elif name == "w_slot_k.weight":
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.005).to(p.device, p.dtype))
            elif name == "w_tail_proj.weight":
                # Initialize tail projection with orthogonal 3-block average so tokens 3, 4, 5 start cleanly separated
                Dm = self.store_dim
                w_init = torch.zeros((Dm, 3 * Dm), dtype=torch.float32)
                for ti, w_coef in enumerate((0.60, 0.50, 0.40)):
                    mat = torch.randn(Dm, Dm, generator=g, dtype=torch.float32)
                    q, _ = torch.linalg.qr(mat)
                    w_init[:, ti * Dm : (ti + 1) * Dm] = q * w_coef
                p.copy_(w_init.to(p.device, p.dtype))
            elif name == "span_slot_mix":
                if self.k_slots == 1:
                    init_m = torch.tensor([[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]], dtype=torch.float32)
                else:
                    init_m = torch.tensor(
                        [
                            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.45, 0.35, 0.20],
                        ],
                        dtype=torch.float32,
                    )
                p.copy_(init_m.to(p.device, p.dtype))
            elif name == "span_tok_pos":
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02).to(p.device, p.dtype))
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
            else:
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02).to(p.device, p.dtype))

    def store_bytes_accounting(self) -> dict[str, Any]:
        m, d = self.mem_cfg.store_neurons, self.mem_cfg.store_dim
        int8_b = 2 * m * d * 1 + 2 * m * 2  # Exact 396,288 B = 0.3779 MiB!
        verb_b = (
            self.mem_cfg.verbatim_slots * (self.mem_cfg.verbatim_key_dim + 2 + VERB_SPAN_LEN * 2 + 2)
            if self.mem_cfg.use_verbatim_store
            else 0
        )
        return {
            "k_slots": self.k_slots,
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
        for name, p in self.named_parameters():
            if name.startswith("backbone."):
                continue
            if p.ndim < 2 or name.endswith(".bias") or any(
                k in name for k in ("no_mem_tok", "span_pos_emb", "span_tok_pos", "span_slot_mix", "verb_pos_emb", "verb_empty_tok")
            ):
                total_b += p.numel() * 2
        return {"adapter_w4_fp16_bytes": total_b, "adapter_w4_fp16_mib": round(total_b / 1048576.0, 4)}

    def forward_lm(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        memory_enabled: bool = False,
    ) -> torch.Tensor:
        """Standard LM pass. When `memory_enabled=False`, runs frozen backbone untouched -> exact 0.00e+00 diff."""
        assert not memory_enabled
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

    def _extract_slot_keys(self, z: torch.Tensor, qctx: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(k_base (..., Dm), k_slots (..., K_slots, Dm))` with exact orthonormal slots."""
        k_base = F.normalize(self.w_key(z, qctx), p=2, dim=-1)
        if self.k_slots == 1 or self.w_slot_k is None:
            return k_base, k_base.unsqueeze(-2)
        q_anchor = quaternion_orthogonal_slots(k_base, self.k_slots)  # (..., 4, Dm)
        delta = 0.15 * torch.tanh(self.w_slot_k(z, qctx)).view(*z.shape[:-1], self.k_slots, self.store_dim)
        k_slots = gram_schmidt_orthonormalize_slots(q_anchor + delta)
        return k_base, k_slots

    def _extract_span_values(self, x_emb: torch.Tensor, qctx: dict | None = None) -> torch.Tensor:
        """Build `K_slots` span-value vectors `(B, Lc-1, K_slots, Dm)` strictly within completed evicted chunk."""
        B, Lc, D = x_emb.shape
        L = Lc - 1
        # Pad right with MAX_ANS_LEN - 1 zeros so every t in [0..L-1] reads [t+1 .. t+MAX_ANS_LEN]
        pad_z = torch.zeros((B, MAX_ANS_LEN - 1, D), device=x_emb.device, dtype=x_emb.dtype)
        x_pad = torch.cat([x_emb[:, 1:, :], pad_z], dim=1)  # (B, L + MAX_ANS_LEN - 1, D)
        # Unfold into (B, L, MAX_ANS_LEN, D)
        span_embs = x_pad.unfold(1, MAX_ANS_LEN, 1).permute(0, 1, 3, 2).contiguous()  # (B, L, 6, D)
        v_tok = self.w_val(_rms_norm_no_param(span_embs), qctx)  # (B, L, 6, Dm)

        if self.k_slots == 1:
            v_pos = v_tok + self.span_tok_pos.view(1, 1, MAX_ANS_LEN, self.store_dim)
            # Single pooled vector compressing all 6 tokens into 1 rank-1 update!
            v_pool = torch.einsum("km,blmd->blkd", self.span_slot_mix, v_pos)  # (B, L, 1, Dm)
            return v_pool

        # K_slots = 4: Slots 0, 1, 2 capture tokens 0, 1, 2 cleanly (+ soft learned span_slot_mix);
        # Slot 3 combines tail tokens [3, 4, 5] via dedicated orthogonalized tail projection!
        v_mix = torch.einsum("km,blmd->blkd", self.span_slot_mix, v_tok)  # (B, L, 4, Dm)
        assert self.w_tail_proj is not None
        tail_cat = v_tok[:, :, 3:6, :].reshape(B, L, 3 * self.store_dim)
        v_tail = self.w_tail_proj(tail_cat, qctx)  # (B, L, Dm)
        v_s3 = 0.5 * v_mix[:, :, 3, :] + 0.5 * v_tail
        return torch.stack([v_mix[:, :, 0, :], v_mix[:, :, 1, :], v_mix[:, :, 2, :], v_s3], dim=2)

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

    def _wy_delta_update(
        self,
        w1_cur: torch.Tensor,      # (B, M, Dm)
        w2_cur: torch.Tensor,      # (B, M, Dm)
        k_flat: torch.Tensor,      # (B, N, Dm)
        v_flat: torch.Tensor,      # (B, N, Dm)
        cg_flat: torch.Tensor,     # (B, N, 1)
        beta_flat: torch.Tensor,   # (B, N, 1)
    ) -> torch.Tensor:
        """Exact batched WY unit-lower-triangular sparse delta update over `N = (Lc-1) * K_slots` steps."""
        dev = k_flat.device
        N = k_flat.shape[1]
        temp = F.softplus(self.key_temp).clamp(1.0, 12.0)
        z_act = torch.einsum("bnd,bmd->bnm", k_flat, w1_cur) * temp
        phi = F.gelu(z_act)
        tk_idx = torch.topk(z_act, k=self.mem_cfg.topk_neurons, dim=-1).indices
        hard_m = torch.zeros_like(phi).scatter_(-1, tk_idx, 1.0)
        phi_s = phi * hard_m
        phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        if self.mem_cfg.use_forget:
            old_v0 = torch.einsum("bnm,bmd->bnd", phi_s, w2_cur)
            rhs = cg_flat * v_flat - beta_flat * old_v0
            gram = torch.bmm(phi_s, phi_n.transpose(1, 2))
            tril_mask = torch.tril(torch.ones((N, N), device=dev, dtype=gram.dtype), diagonal=-1)
            mat_L = torch.eye(N, device=dev, dtype=gram.dtype).unsqueeze(0) + (beta_flat * gram) * tril_mask.unsqueeze(0)
            u = torch.linalg.solve_triangular(mat_L, rhs, upper=False, unitriangular=True)
            return w2_cur + torch.einsum("bnm,bnd->bmd", phi_n, u)
        return w2_cur + torch.einsum("bnm,bnd->bmd", phi_n, cg_flat * v_flat)

    @torch.no_grad()
    def _sequential_delta_update_ref(
        self,
        w1_cur: torch.Tensor,
        w2_cur: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        cg_flat: torch.Tensor,
        beta_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Reference step-by-step sequential sparse delta update for exact `< 1e-5` WY parity verification."""
        temp = F.softplus(self.key_temp).clamp(1.0, 12.0)
        z_act = torch.einsum("bnd,bmd->bnm", k_flat, w1_cur) * temp
        phi = F.gelu(z_act)
        tk_idx = torch.topk(z_act, k=self.mem_cfg.topk_neurons, dim=-1).indices
        phi_s = phi * torch.zeros_like(phi).scatter_(-1, tk_idx, 1.0)
        phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        w2 = w2_cur.clone()
        N = k_flat.shape[1]
        for i in range(N):
            ps = phi_s[:, i, :]    # (B, M)
            pn = phi_n[:, i, :]    # (B, M)
            vi = v_flat[:, i, :]   # (B, Dm)
            gi = cg_flat[:, i, :]  # (B, 1)
            bi = beta_flat[:, i, :]  # (B, 1)
            if self.mem_cfg.use_forget:
                old_v = torch.einsum("bm,bmd->bd", ps, w2)
                delta = gi * vi - bi * old_v
            else:
                delta = gi * vi
            w2 = w2 + torch.einsum("bm,bd->bmd", pn, delta)
        return w2

    def write_chunk(
        self,
        chunk_tokens: torch.Tensor,
        store: OpenDomainStoreState,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        return_aux: bool = False,
    ) -> tuple[OpenDomainStoreState, dict[str, torch.Tensor] | None]:
        """Evict one completed natural-language prose chunk into `0.3779 MiB` INT8 FWEM + `5.000 KiB` Verbatim."""
        B, Lc = chunk_tokens.shape
        L = Lc - 1
        K = self.k_slots
        x_emb, z_c = self._encode_causal(chunk_tokens, qctx=qctx)

        k_base, k_slots = self._extract_slot_keys(z_c[:, :-1, :], qctx)   # (B, L, Dm), (B, L, K, Dm)
        v_slots = self._extract_span_values(x_emb, qctx)                   # (B, L, K, Dm)
        wg_logits = self.w_write_gate(z_c[:, :-1, :])                      # (B, L, 1)
        cg = torch.sigmoid(wg_logits)                                      # (B, L, 1)
        beta = (torch.sigmoid(self.w_forget(z_c[:, :-1, :])) * cg) if self.mem_cfg.use_forget else torch.zeros_like(cg)

        # Broadcast position-level write & forget gates synchronously across all K_slots span updates!
        k_flat = k_slots.reshape(B, L * K, self.store_dim)
        v_flat = v_slots.reshape(B, L * K, self.store_dim)
        cg_flat = cg.unsqueeze(2).expand(B, L, K, 1).reshape(B, L * K, 1)
        beta_flat = beta.unsqueeze(2).expand(B, L, K, 1).reshape(B, L * K, 1)

        w1_cur = store.w1
        w2_next = self._wy_delta_update(w1_cur, store.w2_t, k_flat, v_flat, cg_flat, beta_flat)

        w1_q = quantize_store_tensor(w1_cur, store_precision)
        w2_q = quantize_store_tensor(w2_next, store_precision)

        vk, vv, vval, vptr = store.verb_keys_q, store.verb_vals, store.verb_valid, store.verb_ptr
        verb_logits = None
        verb_keys_raw = None
        if self.mem_cfg.use_verbatim_store and self.w_verb_write is not None and self.w_verb_key is not None:
            z_v = z_c[:, : Lc - VERB_SPAN_LEN, :]
            verb_logits = self.w_verb_write(z_v).squeeze(-1)
            verb_keys_raw = F.normalize(self.w_verb_key(z_v, qctx), p=2, dim=-1)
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
            aux = {
                "chunk_keys_base": k_base,
                "chunk_keys_slots": k_slots,
                "write_gates": cg.squeeze(-1),
                "write_gate_logits": wg_logits.squeeze(-1),
                "verb_logits": verb_logits,
                "verb_keys": verb_keys_raw,
            }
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

    def _read_fwem_slots(
        self,
        q_slots: torch.Tensor,           # (B, Q, K_slots, Dm)
        store: OpenDomainStoreState | None,
        qctx: dict | None,
        disable_fwem_read: bool = False,
    ) -> torch.Tensor:
        B, Q, K, Dm = q_slots.shape
        if store is None or disable_fwem_read:
            return torch.zeros((B * Q, K, self.dim), device=q_slots.device, dtype=q_slots.dtype)
        w1, w2_t = store.w1, store.w2_t
        temp = F.softplus(self.key_temp).clamp(1.0, 12.0)
        q_flat = q_slots.reshape(B, Q * K, Dm)
        z = torch.einsum("btd,bmd->btm", q_flat, w1) * temp
        hm = F.gelu(z)
        tk_idx = torch.topk(z, k=self.mem_cfg.topk_neurons, dim=-1).indices
        hm = hm * torch.zeros_like(hm).scatter_(-1, tk_idx, 1.0)
        rm = torch.einsum("btm,bmd->btd", hm, w2_t).reshape(B * Q, K, Dm)
        return _rms_norm_no_param(self.w_out(rm, qctx)) * self.read_scale

    def _build_verbatim_mem_tokens(
        self,
        z_pref: torch.Tensor,
        store: OpenDomainStoreState | None,
        g_mult: torch.Tensor,
        qctx: dict | None,
        B: int,
        Q: int,
        disable_verbatim: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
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
        m_span: torch.Tensor | None,     # (BQ, K_slots, D)
        v_mem: torch.Tensor | None,      # (BQ, 6, D)
        g_flat: torch.Tensor,            # (BQ, 1, 1)
        qctx: dict | None = None,
        disable_cross_attn: bool = False,
    ) -> torch.Tensor:
        """Attention-only episodic decoder readout (ZERO `m_tok_res`, ZERO `v_res`!)."""
        BQ, T_tot, D = z_seq.shape
        dev = z_seq.device
        cos, sin = self.backbone._get_rope(T_tot, dev)

        if disable_cross_attn or m_span is None:
            h = z_seq
            for blk in self.dec_blocks:
                h = blk(h, cos, sin, mem=None, mem_mask=None, mem_gate=None, qctx=qctx)
            return self.dec_out_proj(self.dec_norm(h), qctx)

        K = m_span.shape[1]
        null_tok = self.no_mem_tok.view(1, 1, D).expand(BQ, 1, D)
        m_pos = m_span + self.span_pos_emb[:K].unsqueeze(0)
        if v_mem is not None:
            mem = torch.cat([null_tok, m_pos, v_mem], dim=1)  # (BQ, 1 + K + 6, D)
            T_m = 1 + K + VERB_SPAN_LEN
        else:
            mem = torch.cat([null_tok, m_pos], dim=1)         # (BQ, 1 + K, D)
            T_m = 1 + K

        # Strictly causal cross-attention mask:
        #   - Query prefix tokens [0..Lp-2] attend ONLY to null_tok (col 0)
        #   - Answer-prediction positions [Lp-1 .. T_tot-1] attend to null_tok + ALL K retrieved span slots + Verbatim!
        allow = torch.zeros((T_tot, T_m), dtype=torch.bool, device=dev)
        allow[:, 0] = True
        allow[Lp - 1 :, :] = True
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
        full_in = torch.cat([pref_flat, ans_flat[:, :-1]], dim=1)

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

        # Single-shot parallel K_slots span read from query prefix end `z_pref[:, -1, :]` (ZERO autoregressive key drift!)
        q_base, q_slots = self._extract_slot_keys(z_pref[:, -1, :], qctx)
        q_base = q_base.view(B, Q, self.store_dim)
        q_slots = q_slots.view(B, Q, self.k_slots, self.store_dim)
        m_span = self._read_fwem_slots(q_slots, store, qctx, disable_fwem_read=disable_fwem_read)

        v_mem, q_vkey, v_hit = self._build_verbatim_mem_tokens(
            z_pref, store, g_mult, qctx, B, Q, disable_verbatim=disable_verbatim
        )

        g_flat = g_mult.reshape(B * Q, 1, 1)
        h_dec = self._run_epi_decoder(
            z_seq, Lp, m_span, v_mem, g_flat, qctx=qctx, disable_cross_attn=disable_cross_attn
        )
        h_pred = h_dec[:, Lp - 1 : Lp - 1 + MAX_ANS_LEN, :]
        logits = self._lm_logits(h_pred, qctx).view(B, Q, MAX_ANS_LEN, self.backbone.cfg.vocab_size)
        return {
            "ans_logits": logits,
            "gate_logits": gate_logits,
            "gate_probs": gate_probs,
            "q_base": q_base,
            "q_slots": q_slots,
            "q_vkey": q_vkey,
            "v_hit": v_hit,
        }

    @torch.no_grad()
    def greedy_decode_queries(
        self,
        q_prefix: torch.Tensor,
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
        """Exact autoregressive greedy multi-token decode with single-shot span-slot read & gate==0 short-circuit."""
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

        m_span = None
        v_mem = None
        if not short_circuited:
            _, q_slots = self._extract_slot_keys(z_pref[:, -1, :], qctx)
            q_slots = q_slots.view(B, Q, self.k_slots, self.store_dim)
            m_span = self._read_fwem_slots(q_slots, store, qctx, disable_fwem_read=disable_fwem_read)
            if self.mem_cfg.use_verbatim_store:
                v_mem, _, _ = self._build_verbatim_mem_tokens(
                    z_pref, store, g_mult, qctx, B, Q, disable_verbatim=disable_verbatim
                )

        cur_ids = pref_flat
        preds = []
        for step_i in range(decode_len):
            z_cur = z_pref if step_i == 0 else self._encode_causal(cur_ids, qctx=qctx)[1]
            if short_circuited:
                h_dec = self._run_epi_decoder(
                    z_cur, Lp, m_span=None, v_mem=None, g_flat=g_flat, qctx=qctx, disable_cross_attn=True
                )
            else:
                h_dec = self._run_epi_decoder(
                    z_cur, Lp, m_span=m_span, v_mem=v_mem, g_flat=g_flat, qctx=qctx, disable_cross_attn=disable_cross_attn
                )
            tok = self._lm_logits(h_dec[:, -1:, :], qctx).argmax(dim=-1)
            preds.append(tok)
            cur_ids = torch.cat([cur_ids, tok], dim=1)

        return {
            "preds": torch.cat(preds, dim=1).view(B, Q, decode_len),
            "gate_probs": gate_probs,
            "gate_action": g_mult,
            "short_circuited": short_circuited,
        }


# ---------------------------------------------------------------------------
# Training-Only Key Alignment & Write-Gate Sparsity (Zero Test-Time Labels!)
# ---------------------------------------------------------------------------

def _span_key_alignment_loss(
    q_base: torch.Tensor,            # (B, Q, Dm)
    q_slots: torch.Tensor,           # (B, Q, K, Dm)
    aux_chunks: list[dict[str, torch.Tensor]],
    q_align_chunk: torch.Tensor,     # (B, Q)
    q_align_pos: torch.Tensor,       # (B, Q)
    q_needs_mem: torch.Tensor,       # (B, Q)
    q_type: torch.Tensor,            # (B, Q)
    q_vkey: torch.Tensor | None = None,
    verb_start_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric in-batch InfoNCE key alignment on base + K span slots, L1 write-gate sparsity, verbatim BCE."""
    B, Q, Dm = q_base.shape
    dev = q_base.device
    all_kb = torch.stack([a["chunk_keys_base"] for a in aux_chunks], dim=1)       # (B, Nc, L, Dm)
    all_ks = torch.stack([a["chunk_keys_slots"] for a in aux_chunks], dim=1)      # (B, Nc, L, K, Dm)
    all_wg = torch.stack([a["write_gates"] for a in aux_chunks], dim=1)           # (B, Nc, L)
    all_wgl = torch.stack([a["write_gate_logits"] for a in aux_chunks], dim=1)    # (B, Nc, L)
    Lm1 = all_kb.shape[2]

    qb_vecs, pb_vecs = [], []
    qs_vecs, ps_vecs = [], []
    pos_wgl_list = []
    for b in range(B):
        valid_q = (q_needs_mem[b] > 0.5) & (q_align_chunk[b] >= 0)
        if not bool(valid_q.any().item()):
            continue
        for qi in torch.where(valid_q)[0].tolist():
            ci = int(q_align_chunk[b, qi].item())
            p0 = int(q_align_pos[b, qi].item()) - 1
            if 0 <= p0 < Lm1:
                qb_vecs.append(q_base[b, qi])
                pb_vecs.append(all_kb[b, ci, p0])
                qs_vecs.append(q_slots[b, qi])
                ps_vecs.append(all_ks[b, ci, p0])
                pos_wgl_list.append(all_wgl[b, ci, p0])

    if len(qb_vecs) >= 2:
        qv = torch.stack(qb_vecs, dim=0)  # (N_p, Dm)
        pv = torch.stack(pb_vecs, dim=0)
        sim = torch.matmul(qv, pv.T) * 12.0
        tgt = torch.arange(qv.shape[0], device=dev)
        l_base = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.T, tgt)) + (1.0 - (qv * pv).sum(dim=-1)).mean()

        qsv = torch.stack(qs_vecs, dim=0)  # (N_p, K, Dm)
        psv = torch.stack(ps_vecs, dim=0)
        l_slot_pull = (1.0 - (qsv * psv).sum(dim=-1)).mean()
        l_align = l_base + 0.5 * l_slot_pull
    else:
        l_align = torch.tensor(0.0, device=dev)

    # Anti-collapse write-gate training loss (ZERO test-time labels! Applied identically to K=1 and K=4):
    #   - Positive pull on aligned fact boundaries prevents sigmoid death (write_gate -> 0.0001)
    #   - L1 sparsity keeps non-fact distractor prose silent (~2-3% active writes per chunk!)
    l_wg_pos = (
        F.binary_cross_entropy_with_logits(torch.stack(pos_wgl_list, dim=0), torch.ones(len(pos_wgl_list), device=dev))
        if pos_wgl_list
        else torch.tensor(0.0, device=dev)
    )
    l_wg_sparse = 0.5 * l_wg_pos + 1.5 * all_wg.mean()

    l_verb_bce = torch.tensor(0.0, device=dev)
    l_verb_key = torch.tensor(0.0, device=dev)
    if aux_chunks and aux_chunks[0]["verb_logits"] is not None and verb_start_mask is not None and q_vkey is not None:
        v_logits = torch.stack([a["verb_logits"] for a in aux_chunks], dim=1)
        v_tgt = verb_start_mask[:, :, : v_logits.shape[2]]
        l_verb_bce = F.binary_cross_entropy_with_logits(
            v_logits, v_tgt, pos_weight=torch.tensor(20.0, device=dev)
        )
        all_vk = torch.stack([a["verb_keys"] for a in aux_chunks], dim=1)
        vq_list, vp_list = [], []
        for b in range(B):
            vq_mask = (q_type[b] == QTYPE_VERBATIM) & (q_align_chunk[b] >= 0)
            for qi in torch.where(vq_mask)[0].tolist():
                ci = int(q_align_chunk[b, qi].item())
                p0 = int(q_align_pos[b, qi].item()) - 1
                if 0 <= p0 < all_vk.shape[2]:
                    vq_list.append(q_vkey[b, qi])
                    vp_list.append(all_vk[b, ci, p0])
        if len(vq_list) >= 2:
            vqv = torch.stack(vq_list, dim=0)
            vpv = torch.stack(vp_list, dim=0)
            vsim = torch.matmul(vqv, vpv.T) * 12.0
            vtgt = torch.arange(vqv.shape[0], device=dev)
            l_verb_key = 0.5 * (F.cross_entropy(vsim, vtgt) + F.cross_entropy(vsim.T, vtgt)) + (1.0 - (vqv * vpv).sum(dim=-1)).mean()

    return l_align, l_wg_sparse, l_verb_bce, l_verb_key


# ---------------------------------------------------------------------------
# Evaluation Suite (Exact Gate 5P.1 Multi-Token Metrics)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_span_fwem_regime(
    brain: MultiSlotSpanFWEM5R,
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
    disable_verbatim: bool = False,
) -> dict[str, Any]:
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
            disable_verbatim=(not mem_enabled) or disable_verbatim,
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


# ---------------------------------------------------------------------------
# Frozen Backbone Trainer (`12.8M` `5a_champ_g6` and `28.6M` `5m_med_champ_g6`)
# ---------------------------------------------------------------------------

def train_or_load_frozen_backbone_5r(
    bb_tag: str,
    cfg: Phase3FConfig,
    seed: int = 42,
    steps: int = 1500,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> tuple[Phase3FLM, dict[str, Any]]:
    """Train (or reload compact FP16+INT8) frozen backbone on WikiText-103 (`12.29M` tok)."""
    tmp_dir = out_dir / "tmp_5r2_backbones"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    compact_ckpt = tmp_dir / f"5r2_backbone_{bb_tag}_s{seed}_compact.pt"
    meta_path = out_dir / f"5r2_backbone_{bb_tag}_s{seed}.json"
    device = setup_cuda_guardrail(0.78)

    if compact_ckpt.exists() and meta_path.exists() and not overwrite:
        print(f"[Reuse frozen {bb_tag} backbone] {compact_ckpt}", flush=True)
        model, _ = load_compact_rescorer_5m(compact_ckpt, device=device)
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

    print(
        f"\n[Track 5R.2 Backbone: {bb_tag}] act={model.active_param_count()/1e6:.2f}M "
        f"tot={model.param_count()/1e6:.2f}M | {steps} st = 12.29M tok on {device}...",
        flush=True,
    )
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
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                torch.from_numpy(y_np).to(device).reshape(-1),
            ) / ga
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        if step % 500 == 0 or step == steps:
            ev = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0 if step == steps else 24)
            print(f"  backbone {bb_tag} step {step:4d}/{steps} | val_ppl={ev['val_ppl']:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    ev_val = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0)
    ev_w4 = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0, quant_override="w4a8_all")
    ev_test = eval_val_full(model, test_arr, token_bytes, cfg.seq_len, 16, device, max_batches=0)
    verify = verify_causality_and_decode_parity_3f(model, device, label=f"5r2_{bb_tag}:trained", seq_len=256)
    acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
    dep = compute_deployed_bytes_3f(model, acct)

    # Save compact folded FP16 + INT8 Engram checkpoint (keeps Mac disk < 90 MB even for 28.6M!)
    exp_info = export_compact_rescorer_5m(model, compact_ckpt, extra_meta={"bb_tag": bb_tag, "seed": seed})
    model.to(device).eval()

    meta = {
        "bb_tag": bb_tag,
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
        "compact_ckpt": exp_info,
    }
    dump_json_strict(meta_path, meta)
    return model, meta


# ---------------------------------------------------------------------------
# Arm Trainer (`1-slot` vs `4-slot span-write`)
# ---------------------------------------------------------------------------

def train_and_eval_span_arm(
    bb_tag: str,
    k_slots: int,
    seed: int,
    backbone: Phase3FLM,
    steps: int = 1000,
    batch_size: int = 8,
    lr: float = 1.0e-3,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    arm_tag = f"{k_slots}slot_span_fwem"
    run_name = f"5r2_{bb_tag}_{arm_tag}_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists() and not overwrite:
        print(f"[Skip existing 5R.2] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = next(backbone.parameters()).device
    train_ds = OpenDomainProseDataset("train")
    eval_ds = OpenDomainProseDataset("eval")

    mem_cfg = SpanWriteFWEMConfig5R(k_slots=k_slots)
    brain = MultiSlotSpanFWEM5R(backbone, mem_cfg).to(device)
    brain.init_adapter_seeded(seed=seed)

    # Verify exact 0.00e+00 LM interference before & after training!
    g_chk = torch.Generator(device="cpu").manual_seed(202658)
    x_lm = torch.randint(1, backbone.cfg.vocab_size, (2, 128), generator=g_chk).to(device)
    with torch.no_grad():
        lm_ref = backbone(x_lm).clone()
        lm_pre_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_pre_diff == 0.0

    # Assert ZERO architectural shortcuts!
    assert brain.gate_fc1.in_features == brain.dim
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")

    trainable_params = [p for n, p in brain.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(seed * 1009 + 58 + k_slots * 13)
    warmup = max(100, int(0.10 * steps))

    print(
        f"\n[5R.2 Run: {run_name}] bb={bb_tag} (D={brain.dim}) | K_slots={k_slots} "
        f"| adapter={brain.adapter_param_count()/1e6:.2f}M "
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
        use_gt_gate = (step <= int(0.5 * steps)) or (step % 2 == 0)
        out = brain.forward_queries(
            q_prefix, q_ans, store=store, gate_action=(q_needs if use_gt_gate else None), use_hard_gate=False
        )

        lg = out["ans_logits"].reshape(-1, backbone.cfg.vocab_size)
        tgt = q_ans.reshape(-1)
        msk = q_ans_mask.reshape(-1)
        ce_per = F.cross_entropy(lg, tgt, reduction="none")
        l_ce = (ce_per * msk).sum() / msk.sum().clamp_min(1.0)
        l_gate = F.binary_cross_entropy_with_logits(out["gate_logits"], q_needs)

        l_align, l_wg_sparse, l_vbce, l_vkey = _span_key_alignment_loss(
            out["q_base"], out["q_slots"], aux_chunks, q_ac, q_ap, q_needs, q_type,
            q_vkey=out["q_vkey"], verb_start_mask=v_mask,
        )

        loss = l_ce + 0.5 * l_gate + 0.8 * l_align + 0.25 * l_wg_sparse + 0.5 * l_vbce + 0.4 * l_vkey
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if step % 250 == 0 or step == steps:
            ev_id = evaluate_span_fwem_regime(
                brain, eval_ds, device, n_episodes=32, batch_size=8, n_chunks=4,
                eval_seed=88000 + step, mem_enabled=True, store_precision="int8", quant_override="none",
            )
            dt = time.perf_counter() - t0
            history.append({
                "step": step,
                "loss_ce": round(float(l_ce.item()), 4),
                "loss_align": round(float(l_align.item()), 4),
                "loss_gate": round(float(l_gate.item()), 4),
                "id4_gist_em": ev_id["gist_all_em_pct"],
                "id4_gist_f1": ev_id["gist_all_f1_pct"],
                "id4_ovw_em": ev_id["gist_ovw_em_pct"],
                "id4_stale": ev_id["gist_ovw_stale_pct"],
                "id4_verb_em": ev_id["verb_em_pct"],
                "id4_local_em": ev_id["local_em_pct"],
                "id4_gate_f1": ev_id["gate_f1_pct"],
                "sec": round(dt, 1),
            })
            print(
                f"  step {step:4d}/{steps} | ce={l_ce.item():.3f} al={l_align.item():.3f} g={l_gate.item():.3f} "
                f"| ID4 Gist={ev_id['gist_all_em_pct']:5.1f}% (F1={ev_id['gist_all_f1_pct']:5.1f}%) "
                f"Ovw={ev_id['gist_ovw_em_pct']:5.1f}% (stale={ev_id['gist_ovw_stale_pct']:4.1f}%) "
                f"Verb={ev_id['verb_em_pct']:5.1f}% Loc={ev_id['local_em_pct']:5.1f}% GF1={ev_id['gate_f1_pct']:5.1f}% ({dt:.0f}s)",
                flush=True,
            )

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)

    with torch.no_grad():
        lm_post_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_post_diff == 0.0, f"Frozen backbone mutated! diff={lm_post_diff}"

    # Verify trained WY vs sequential exact parity (< 1e-5) on CPU!
    with torch.no_grad():
        b_cpu = brain.to("cpu").eval()
        rng_p = random.Random(202677)
        chk_b = eval_ds.sample_batch(2, rng_p, n_chunks=1, n_queries=4)
        c_tok = torch.from_numpy(chk_b["chunks"][:, 0, :])
        st0 = b_cpu.init_blank_store(2, torch.device("cpu"))
        xe, zc = b_cpu._encode_causal(c_tok)
        _, ks = b_cpu._extract_slot_keys(zc[:, :-1, :])
        vs = b_cpu._extract_span_values(xe)
        cg_p = torch.sigmoid(b_cpu.w_write_gate(zc[:, :-1, :]))
        be_p = torch.sigmoid(b_cpu.w_forget(zc[:, :-1, :])) * cg_p
        # Verify slot key orthonormality
        if k_slots > 1:
            gram_k = torch.matmul(ks, ks.transpose(-1, -2))
            eye_k = torch.eye(k_slots).view(1, 1, k_slots, k_slots)
            slot_orth_err = float((gram_k - eye_k).abs().max().item())
        else:
            slot_orth_err = 0.0
        L_p = c_tok.shape[1] - 1
        kf = ks.reshape(2, L_p * k_slots, b_cpu.store_dim)
        vf = vs.reshape(2, L_p * k_slots, b_cpu.store_dim)
        cgf = cg_p.unsqueeze(2).expand(2, L_p, k_slots, 1).reshape(2, L_p * k_slots, 1)
        bef = be_p.unsqueeze(2).expand(2, L_p, k_slots, 1).reshape(2, L_p * k_slots, 1)
        w2_wy = b_cpu._wy_delta_update(st0.w1, st0.w2_t, kf, vf, cgf, bef)
        w2_seq = b_cpu._sequential_delta_update_ref(st0.w1, st0.w2_t, kf, vf, cgf, bef)
        wy_parity_max_diff = float((w2_wy - w2_seq).abs().max().item())
        assert wy_parity_max_diff < 1e-5, f"WY parity failed: {wy_parity_max_diff}"
        brain.to(device).eval()

    print(
        f"  [Full Held-Out Eval: {run_name}] (64 unseen-entity episodes/regime | WY_diff={wy_parity_max_diff:.2e} | orth_err={slot_orth_err:.2e})...",
        flush=True,
    )
    evals: dict[str, Any] = {}
    evals["id4_on_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["id4_off"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=False, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["id4_deranged_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=True, store_precision="int8", quant_override="none",
    )
    evals["id4_gate0"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", force_gate=0.0,
    )
    evals["id4_no_xattn"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", disable_cross_attn=True,
    )
    evals["id4_no_verb_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", disable_verbatim=True,
    )
    evals["id4_w4_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
    )
    evals["ood8_on_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["ood8_w4_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
    )

    # Save compact FP16 adapter weights for seed=42 4-slot on BOTH backbones for independent CPU audit!
    audit_ckpt = None
    if seed == 42 and k_slots == 4:
        audit_p = out_dir / "tmp_5r2_backbones" / f"5r2_adapter_{bb_tag}_4slot_s42_fp16.pt"
        adapter_sd = {
            k: v.detach().to("cpu", dtype=torch.float16)
            for k, v in brain.state_dict().items()
            if not k.startswith("backbone.")
        }
        torch.save({"mem_cfg": asdict(mem_cfg), "bb_tag": bb_tag, "adapter_state_dict": adapter_sd}, str(audit_p))
        audit_ckpt = str(audit_p)

    res = {
        "run_name": run_name,
        "bb_tag": bb_tag,
        "arm_tag": arm_tag,
        "k_slots": k_slots,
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
            "wy_vs_sequential_max_diff": wy_parity_max_diff,
            "slot_key_orthonormality_max_err": slot_orth_err,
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
        f"| Verb={e_id['verb_em_pct']:.1f}% (NoVerb={evals['id4_no_verb_i8']['verb_em_pct']:.1f}%) "
        f"| Loc={e_id['local_em_pct']:.1f}% | GF1={e_id['gate_f1_pct']:.1f}% "
        f"| OOD8(W4+I8): Gist={e_o8['gist_all_em_pct']:.1f}%/F1={e_o8['gist_all_f1_pct']:.1f}% Ovw={e_o8['gist_ovw_em_pct']:.1f}% Verb={e_o8['verb_em_pct']:.1f}%",
        flush=True,
    )
    del brain, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def run_track_5r2(
    steps: int = 1000,
    seeds: tuple[int, ...] = (42, 43),
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run full Track 5R.2 matrix: {12.8M, 28.6M} x {1-slot, 4-slot} x {s42, s43}."""
    cfgs = get_gate5r_configs()
    bb_specs = [
        ("12m_champ_g6", cfgs["5r_backbone_12m_champ_g6"]),
        ("28m_champ_g6", cfgs["5r_backbone_28m_champ_g6"]),
    ]

    summary: dict[str, Any] = {"backbones": {}, "arms": {}}
    regimes = (
        "id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0",
        "id4_no_xattn", "id4_no_verb_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8",
    )
    metric_keys = (
        "gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct",
        "gist_ovw_f1_pct", "gist_ovw_stale_pct", "verb_em_pct", "verb_f1_pct",
        "local_em_pct", "gate_f1_pct",
    )

    for bb_tag, bb_cfg in bb_specs:
        backbone, bb_meta = train_or_load_frozen_backbone_5r(
            bb_tag, bb_cfg, seed=42, steps=1500, out_dir=out_dir, overwrite=False
        )
        summary["backbones"][bb_tag] = bb_meta

        for k_slots in (1, 4):
            arm_key = f"{bb_tag}_{k_slots}slot"
            rs = []
            for seed in seeds:
                r = train_and_eval_span_arm(
                    bb_tag, k_slots, seed, backbone, steps=steps, out_dir=out_dir, overwrite=overwrite
                )
                rs.append(r)

            arm_sum: dict[str, Any] = {
                "bb_tag": bb_tag,
                "k_slots": k_slots,
                "seeds": list(seeds),
                "adapter_params": rs[0]["adapter_params"],
                "adapter_deployed_bytes": rs[0]["adapter_deployed_bytes"],
                "store_bytes": rs[0]["store_bytes"],
                "max_wy_parity_diff": max(r["zero_shortcut_invariants"]["wy_vs_sequential_max_diff"] for r in rs),
                "max_lm_mem_off_diff": max(r["zero_shortcut_invariants"]["lm_mem_off_max_diff"] for r in rs),
                "regimes": {},
            }
            for rk in regimes:
                arm_sum["regimes"][rk] = {
                    mk: round(float(np.mean([r["evals"][rk][mk] for r in rs])), 2)
                    for mk in metric_keys
                }
            summary["arms"][arm_key] = arm_sum

        del backbone
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    dump_json_strict(out_dir / "summary_5r2_span_fwem.json", summary)
    print(f"=== Track 5R.2 DONE -> {out_dir / 'summary_5r2_span_fwem.json'} ===", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", type=str, default="42,43")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    run_track_5r2(steps=args.steps, seeds=seeds, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
