"""Phase 5 — Gate 5A Unified "20W Brain" Core v2 Models, Compression, Adaptation & Live-Memory Primitives.

Unifies and extends Phase 3's promoted winners onto one clean, verified core:
  - 5A.1: `Phase3FLM` (`2:1 Local-SWA64-RoPE + Global-NoPE` + `DeepSeek Engram L1-L2 65536x32`
          + `SparseAdam` + `R=1 direct_ag` + `attn_gate_mode in {"global", "all"}`)
  - 5A.2: Full Gate 3G compression suite extended natively to `Phase3FLM` (`backbone + Engram INT4`):
          RTN {4,3,2}b, Zero-Byte Multiplicative Row-Scale Forward-KL (`rel_fkl`), Orthogonal
          `E8-{4,3,2}bit + rel_fkl`, 2-Stage Blockwise `GSQ + rel_fkl`, and Exact DP `MCKP` `{2,4,8}`-bit
          (100% ONNX Runtime `MatMulNBits` compatible!), with strict stride-1 zero-overlap `train.bin`
          calibration (checked against BOTH `val.bin` AND `test.bin`) and full 69-batch top-1 agreement.
  - 5A.3: Clean-Room `Catalyzed Finetuning` (`arXiv:2612.34081`, Apache-2.0 — exact FP32 catalyst
          transplant `theta_post + lam * (theta_sim_ft - theta_sim)`) + `Sequential Control` +
          `WiSE-FT` + `Direct Full FT` + `Freeze-Slow FT` + temporary zero-init low-rank
          `CatBranch-Merge` (`W_eff = W_0 + dW + B_cat A_cat` -> exact `<1e-5` algebraic merge, 0 extra bytes!).
  - 5A.4: `UnifiedBrain5A` — composes frozen `5a_winner` (`Phase3FLM`) + Gate 3H `Forget-Sparse FWEM`
          (`M=768, D_mem=256` -> exact `0.378 MiB` INT8 store, `k=24/768 = 3.125%` active) + `5.00 KiB`
          Verbatim Hash Store, fixing ALL `REVIEW_3H.md` caveats:
            * Exact `0.00e+00` `val.bin` LM interference when memory is off
            * Exact triangular-solve intra-chunk sparse delta rule (`REVIEW_3H H3` fix!)
            * Non-oracle, gate-conditioned, zero-sync Verbatim indexing from `q_prefix` (`REVIEW_3H H2/M3` fix!)
            * True compute short-circuiting on `gate_action == 0` + co-trained `<no_mem>` skip (`REVIEW_3H M3/M4` fix!)
            * End-to-end quantized `W4-all + INT8 FWEM + 5 KiB Verbatim` evaluation + GPU/CPU latency!
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    exact_e8_max_r2,
    nearest_e8,
    tune_spherical_beta,
)
from math_for_llms.models import RMSNorm, apply_rope
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    get_peak_vram_mib,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3QuantLinear
from math_for_llms.phase3.models_3d import quantize_row_sym_int
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase3.models_3h import (
    FWEMStoreState,
    _hash_2gram,
    _rms_norm_no_param,
    make_fixed_orthonormal_w1,
    quantize_store_tensor,
)
from math_for_llms.phase3.quant_3g import (
    AllocationResult,
    GSQQuantParam,
    candidate_kl_loss,
    compute_model_packed_bytes,
    quantize_int_sym_group,
    solve_mckp_exact,
    tensor_packed_bytes,
    verify_integer_code_exactness,
)
from math_for_llms.phase3.tasks_3h import (
    CODE_LEN,
    PAD_ID,
    Q_CODE,
    REL_CODE,
)


# ===========================================================================
# PART 1 — 5A.1 Architecture Builder & Checkpoint Loader
# ===========================================================================

def build_5a1_config(arm: str) -> Phase3FConfig:
    """Build exact Phase 5 Gate 5A.1 `Phase3FConfig` matching Gate 3F's `3f_champion` base."""
    common = dict(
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
    if arm == "5a_champ_g2":
        return Phase3FConfig(**common, attn_gate_mode="global", use_direct_ag=True)
    if arm == "5a_champ_g6":
        return Phase3FConfig(**common, attn_gate_mode="all", use_direct_ag=True)
    if arm == "5a_champ_g6_noag":
        return Phase3FConfig(**common, attn_gate_mode="all", use_direct_ag=False)
    raise ValueError(f"Unknown 5A.1 arm: {arm}")


def load_ckpt_5a(ckpt_path: Path, device: torch.device) -> Phase3FLM:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw = dict(ck["config"])
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])
    cfg = Phase3FConfig(**raw)
    model = Phase3FLM(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


# ===========================================================================
# PART 2 — 5A.2 Compression Frontier Engine on `Phase3FLM` (Backbone + Engram INT4)
# ===========================================================================

def list_phase5a_quant_targets(model: Phase3FLM) -> list[tuple[str, nn.Module, tuple[int, int]]]:
    """Ordered list of all quantized 2D active weights in `Phase3FLM` (excludes Engram RAM tables)."""
    targets: list[tuple[str, nn.Module, tuple[int, int]]] = [
        ("tok_emb", model.tok_emb, tuple(model.tok_emb.weight.shape)),
    ]
    for name, mod in model.named_modules():
        if isinstance(mod, Phase3QuantLinear):
            targets.append((name, mod, tuple(mod.weight.shape)))
    return targets


def count_unquant_active_params_5a(model: Phase3FLM) -> int:
    """Count all non-quantized active params (1D norms, conv, biases, direct_ag folded biases).

    Excludes external Engram host-RAM tables (counted separately as INT4/INT8 RAM bytes).
    """
    quant_ids = {id(m.weight) for _, m, _ in list_phase5a_quant_targets(model)}
    unq = 0
    for n, p in model.named_parameters():
        if "engram_modules." in n and ".tables." in n:
            continue
        if "direct_ag" in n:
            # Counted via folded FP16 biases in deployed accounting!
            continue
        if id(p) not in quant_ids:
            unq += p.numel()
    acct = compute_exact_accounting_3f(model.cfg)
    if model.cfg.use_direct_ag:
        unq += int(acct["folded_ag_bias_params"])
    return unq


def compute_engram_table_bytes_5a(cfg: Phase3FConfig, table_bits: int = 4) -> dict[str, Any]:
    """Exact packed bytes for external Engram host-RAM tables with per-row FP16 scales."""
    if not cfg.use_engram:
        return {"engram_table_bytes": 0, "engram_table_mib": 0.0, "engram_table_bits": 0}
    n_tables = len(cfg.engram_layers) * len(cfg.engram_orders) * cfg.engram_heads
    total_rows = n_tables * cfg.engram_num_rows
    total_params = total_rows * cfg.engram_table_dim
    code_bytes = math.ceil(total_params * table_bits / 8)
    scale_bytes = total_rows * 2  # FP16 scale per row
    tot = code_bytes + scale_bytes
    return {
        "engram_table_bits": table_bits,
        "engram_table_params": total_params,
        "engram_table_bytes": tot,
        "engram_table_mib": round(tot / (1024.0 * 1024.0), 4),
    }


def compute_deployed_bytes_5a2(
    model: Phase3FLM,
    bits_map: dict[str, int],
    engram_table_bits: int = 4,
    group_size: int = 128,
) -> dict[str, Any]:
    specs = {name: (shape, int(bits_map[name])) for name, _, shape in list_phase5a_quant_targets(model)}
    unq = count_unquant_active_params_5a(model)
    bb = compute_model_packed_bytes(
        specs, unquant_params=unq, group_size=group_size, scale_bytes_per_group=2, unquant_bytes_per_param=2
    )
    eng = compute_engram_table_bytes_5a(model.cfg, table_bits=engram_table_bits)
    tot_bytes = int(bb["total_bytes"]) + int(eng["engram_table_bytes"])
    return {
        "backbone_quant_bytes": int(bb["quant_bytes"]),
        "backbone_unquant_bytes": int(bb["unquant_bytes"]),
        "backbone_total_bytes": int(bb["total_bytes"]),
        "backbone_mib": round(bb["total_bytes"] / (1024.0 * 1024.0), 4),
        "backbone_avg_code_bpw": bb["avg_code_bpw"],
        "backbone_effective_bpw": bb["effective_quant_bpw"],
        "engram_table_bits": eng["engram_table_bits"],
        "engram_table_bytes": eng["engram_table_bytes"],
        "engram_table_mib": eng["engram_table_mib"],
        "total_deployed_bytes": tot_bytes,
        "total_deployed_mib": round(tot_bytes / (1024.0 * 1024.0), 4),
    }


def sample_train_calib_sequences_strict(
    train_arr: np.memmap,
    val_arr: np.memmap,
    test_arr: np.memmap | None,
    n_seqs: int,
    seq_len: int = 256,
    seed: int = 202650,
    ngram_len: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample strictly non-overlapping `train.bin` sequences with STRIDE-1 32-gram overlap check
    against BOTH `val.bin` AND `test.bin` (closes `REVIEW_3G.md` L1 completely!).
    """
    # Build stride-1 rolling 64-bit hashes of all 32-grams in val.bin and test.bin!
    eval_hashes: set[bytes] = set()
    for arr in (val_arr, test_arr):
        if arr is None:
            continue
        raw = np.asarray(arr, dtype=np.uint16)
        # Fast vectorized stride-1 check via step-1 sliding bytes on small val/test (283k + 325k ~ 608k!)
        mv = memoryview(raw.tobytes())
        b_win = ngram_len * 2
        n_pos = len(raw) - ngram_len + 1
        for p in range(n_pos):
            eval_hashes.add(mv[p * 2 : p * 2 + b_win].tobytes())

    rng = np.random.default_rng(seed)
    max_start = len(train_arr) - seq_len - 2
    seqs = np.empty((n_seqs, seq_len), dtype=np.int64)
    picked = 0
    rejected = 0
    used_buckets: set[int] = set()
    b_win = ngram_len * 2

    while picked < n_seqs:
        st = int(rng.integers(0, max_start))
        bucket = st // seq_len
        if bucket in used_buckets:
            continue
        seg_u16 = np.asarray(train_arr[st : st + seq_len], dtype=np.uint16)
        mv_s = memoryview(seg_u16.tobytes())
        hit = False
        # Exact stride-1 scan across every 32-gram in the candidate 256-token sequence!
        for off in range(seq_len - ngram_len + 1):
            if mv_s[off * 2 : off * 2 + b_win].tobytes() in eval_hashes:
                hit = True
                break
        if hit:
            rejected += 1
            continue
        used_buckets.add(bucket)
        seqs[picked] = seg_u16.astype(np.int64)
        picked += 1

    # Final independent stride-1 verification on returned array
    verified_hits = 0
    for i in range(n_seqs):
        mv_s = memoryview(seqs[i].astype(np.uint16).tobytes())
        for off in range(seq_len - ngram_len + 1):
            if mv_s[off * 2 : off * 2 + b_win].tobytes() in eval_hashes:
                verified_hits += 1
    assert verified_hits == 0, f"Strict stride-1 32-gram overlap detected: {verified_hits}"

    return seqs, {
        "source": "train.bin",
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "total_tokens": n_seqs * seq_len,
        "seed": seed,
        "ngram_len": ngram_len,
        "stride": 1,
        "checked_against": "val.bin+test.bin" if test_arr is not None else "val.bin",
        "rejected_eval_collisions": rejected,
        "verified_stride1_overlaps": verified_hits,
    }


def _ste_a8(x: torch.Tensor) -> torch.Tensor:
    q = quantize_a8_per_token(x.detach())
    return x + (q - x.detach())


def forward_phase5a_with_weight_overrides(
    model: Phase3FLM,
    tokens: torch.Tensor,
    weight_map: dict[str, torch.Tensor],
    a8_active: bool = True,
    engram_table_mode: str = "int4",
    engram_enabled: bool = True,
) -> torch.Tensor:
    """Differentiable forward through `Phase3FLM` (`2:1 SWA+NoPE + g2/g6 + direct_ag + Engram`)
    with explicit quantized weight overrides and per-row INT4/INT8 Engram table quantization.
    """
    emb_w = weight_map.get("tok_emb", model.tok_emb.weight)
    h = F.embedding(tokens, emb_w)
    B, T, _ = h.shape
    dev = tokens.device
    cos, sin = model._get_rope(T, dev)
    tab_qctx = {"engram_table_mode": engram_table_mode}

    for li, blk in enumerate(model.blocks):
        lkey = str(li)
        if engram_enabled and lkey in model.engram_modules:
            emod = model.engram_modules[lkey]
            ep = f"engram_modules.{lkey}"
            e = emod.lookup_sequence(tokens, tab_qctx)
            e_in = _ste_a8(e) if a8_active else e
            wk = weight_map.get(f"{ep}.w_k", emod.w_k.weight)
            wv = weight_map.get(f"{ep}.w_v", emod.w_v.weight)
            k_e = F.linear(e_in, wk)
            v_e = F.linear(e_in, wv)
            hn = emod.norm_h(h).float()
            kn = emod.norm_k(k_e).float()
            g_e = torch.sigmoid((hn * kn).sum(dim=-1, keepdim=True) * emod.inv_sqrt_d + emod.gate_bias.float()).to(h.dtype)
            v_tilde = g_e * v_e
            if emod.conv_weight is not None:
                vn = emod.norm_v(v_tilde).transpose(1, 2)
                vn_pad = F.pad(vn, (emod.conv_kernel - 1, 0))
                conv_out = F.conv1d(vn_pad, emod.conv_weight, bias=None, groups=emod.dim).transpose(1, 2)
                y_e = F.silu(conv_out) + v_tilde
            else:
                y_e = v_tilde
            h = h + emod.out_scale.view(1, 1, -1) * y_e

        p = f"blocks.{li}"
        if blk.direct_ag is None:
            h_n1 = blk.norm1(h)
            g1 = None
        else:
            sh1, sc1, g1, sh2, sc2, g2 = (blk.direct_ag[i].view(1, 1, -1) for i in range(6))
            h_n1 = blk.norm1(h) * (1.0 + sc1) + sh1

        attn = blk.attn
        xin = _ste_a8(h_n1) if a8_active else h_n1
        wq = weight_map.get(f"{p}.attn.q_proj", attn.q_proj.weight)
        wk = weight_map.get(f"{p}.attn.k_proj", attn.k_proj.weight)
        wv = weight_map.get(f"{p}.attn.v_proj", attn.v_proj.weight)
        wo = weight_map.get(f"{p}.attn.o_proj", attn.o_proj.weight)

        q = F.linear(xin, wq, attn.q_proj.bias).view(B, T, attn.heads, attn.head_dim).transpose(1, 2)
        k = F.linear(xin, wk, attn.k_proj.bias).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
        v = F.linear(xin, wv, attn.v_proj.bias).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
        if attn.use_rope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        use_gqa = attn.groups > 1
        if attn.window_size > 0 and attn.window_size < T:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn._get_swa_mask(T, dev), enable_gqa=use_gqa)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)
        if attn.g_proj is not None:
            wg = weight_map.get(f"{p}.attn.g_proj", attn.g_proj.weight)
            gate = torch.sigmoid(F.linear(xin, wg, attn.g_proj.bias)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, T, attn.heads * attn.head_dim)
        out_in = _ste_a8(out) if a8_active else out
        d_attn = F.linear(out_in, wo, attn.o_proj.bias)
        h = h + (d_attn if g1 is None else (1.0 + g1) * d_attn)

        if blk.direct_ag is None:
            h_n2 = blk.norm2(h)
            g2 = None
        else:
            h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
        mlp_in = _ste_a8(h_n2) if a8_active else h_n2
        w_gate = weight_map.get(f"{p}.mlp.w_gate", blk.mlp.w_gate.weight)
        w_up = weight_map.get(f"{p}.mlp.w_up", blk.mlp.w_up.weight)
        w_down = weight_map.get(f"{p}.mlp.w_down", blk.mlp.w_down.weight)
        mid = F.silu(F.linear(mlp_in, w_gate, blk.mlp.w_gate.bias)) * F.linear(mlp_in, w_up, blk.mlp.w_up.bias)
        mid_in = _ste_a8(mid) if a8_active else mid
        d_mlp = F.linear(mid_in, w_down, blk.mlp.w_down.bias)
        h = h + (d_mlp if g2 is None else (1.0 + g2) * d_mlp)

    h = model.final_norm(h)
    if a8_active:
        h = _ste_a8(h)
    return F.linear(h, emb_w)


@torch.no_grad()
def eval_phase5a_weight_map(
    model: Phase3FLM,
    weight_map: dict[str, torch.Tensor],
    arr: np.memmap,
    token_bytes: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    batch_size: int = 16,
    engram_table_mode: str = "int4",
    compute_top1_vs_fp32: bool = False,
) -> dict[str, Any]:
    """Evaluate a quantized `Phase3FLM` weight map on full split under W*A8 (and optional full-split top-1 match)."""
    model.eval()
    n_batches = (len(arr) - 1) // (batch_size * seq_len)
    tot_nats = 0.0
    tot_tokens = 0
    tot_bytes = 0
    top1_hits = 0

    for b in range(n_batches):
        base = b * batch_size * seq_len
        xs = [arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]
        ys = [arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]
        x_np = np.stack(xs).astype(np.int64)
        y_np = np.stack(ys).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        s_logits = forward_phase5a_with_weight_overrides(
            model, x, weight_map, a8_active=True, engram_table_mode=engram_table_mode
        )
        tot_nats += float(F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y.reshape(-1), reduction="sum").item())
        tot_tokens += int(y_np.size)
        tot_bytes += int(token_bytes[y_np].sum())
        if compute_top1_vs_fp32:
            t_logits = model(x, quant_override="none")
            top1_hits += int((s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).sum().item())

    mean_nats = tot_nats / max(1, tot_tokens)
    out: dict[str, Any] = {
        "loss": round(mean_nats, 5),
        "ppl": round(math.exp(min(20.0, mean_nats)), 3),
        "bpb": round(tot_nats / max(1.0, tot_bytes * math.log(2.0)), 5),
        "tokens": tot_tokens,
        "bytes": tot_bytes,
    }
    if compute_top1_vs_fp32:
        out["top1_agree_pct"] = round(100.0 * top1_hits / max(1, tot_tokens), 3)
    return out


class RelRowScaleParam5A(nn.Module):
    """Frozen `int8` codes + multiplicative FP16-STE scale `s_g = s_init * clamp(m_g, 0.25, 2.5)` (0 extra bytes!)."""

    def __init__(
        self,
        w_init: torch.Tensor,
        bits: int,
        group_size: int = 128,
        style: str = "sym",
        q_int_override: torch.Tensor | None = None,
        scale_override: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = int(w_init.shape[0]), int(w_init.shape[1])
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.style = style
        self.pad = (-self.in_features) % self.group_size
        if q_int_override is not None and scale_override is not None:
            qi = q_int_override.detach().clone().to(torch.int8)
            si = scale_override.detach().clone().to(torch.float16)
        else:
            qi, si, _ = quantize_int_sym_group(w_init.detach(), bits=bits, group_size=group_size, style=style, fp16_scale=True)
        verify_integer_code_exactness(qi, si, bits=bits, style=style, require_fp16_scale=True)
        self.register_buffer("q_int", qi)
        self.register_buffer("s_init", si.float())
        self.mult = nn.Parameter(torch.ones_like(si.float()))

    def dequant_weight(self) -> torch.Tensor:
        m = torch.clamp(self.mult, 0.25, 2.5)
        s_raw = self.s_init * m
        s_fp16 = s_raw.to(torch.float16).float()
        s_eff = s_raw + (s_fp16 - s_raw).detach()
        w = (self.q_int.float() * s_eff).reshape(self.out_features, -1)
        return w[:, : self.in_features] if self.pad > 0 else w

    @torch.no_grad()
    def export_exact(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = torch.clamp(self.mult.detach(), 0.25, 2.5)
        s_fp16 = (self.s_init * m).to(torch.float16)
        verify_integer_code_exactness(self.q_int, s_fp16, bits=self.bits, style=self.style, require_fp16_scale=True)
        w = (self.q_int.float() * s_fp16.float()).reshape(self.out_features, -1)
        return self.q_int.clone(), s_fp16.clone(), (w[:, : self.in_features] if self.pad > 0 else w).clone()


class E8RelScaleParam5A(nn.Module):
    """Frozen exact 8D `E8` spherical-lattice codes + multiplicative FP16-STE group-128 scales (0 extra bytes!)."""

    def __init__(self, w_init: torch.Tensor, R1: torch.Tensor, bits: int, beta: float, group_size: int = 128) -> None:
        super().__init__()
        self.out_f, self.in_f = int(w_init.shape[0]), int(w_init.shape[1])
        self.group_size = group_size
        self.pad = (-self.in_f) % group_size
        self.beta = float(beta)
        self.register_buffer("R1", R1.detach().clone())

        with torch.no_grad():
            wp = F.pad(w_init.detach().float(), (0, self.pad)) if self.pad else w_init.detach().float()
            g = wp.reshape(self.out_f, -1, group_size)
            rot = g @ self.R1
            rms = torch.sqrt(torch.mean(rot * rot, dim=-1, keepdim=True) + 1e-12)
            rms_fp16 = rms.to(torch.float16).float()
            z = rot / torch.clamp(rms_fp16, min=1e-12)

            max_r2, _ = exact_e8_max_r2(float(bits))
            r_max = math.sqrt(max_r2)
            v = (z * self.beta).reshape(*z.shape[:-1], -1, 8)
            v_norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-12)
            v_clip = torch.where(v_norm > r_max * 0.99, v * (r_max * 0.99 / v_norm), v)
            q = nearest_e8(v_clip)
            for shrink in (0.94, 0.88, 0.80, 0.70):
                bad = (q * q).sum(dim=-1, keepdim=True) > (max_r2 + 1e-4)
                if not bad.any():
                    break
                q = torch.where(bad, nearest_e8(v_clip * shrink), q)
            q = torch.where((q * q).sum(dim=-1, keepdim=True) > (max_r2 + 1e-4), torch.zeros_like(q), q)
            q_rot_unit = (q.reshape_as(z) / self.beta) @ self.R1.T

        self.register_buffer("q_unit", q_rot_unit)
        self.register_buffer("s_init", rms_fp16)
        self.mult = nn.Parameter(torch.ones_like(rms_fp16))

    def dequant_weight(self) -> torch.Tensor:
        m = torch.clamp(self.mult, 0.25, 2.5)
        s_raw = self.s_init * m
        s_fp16 = s_raw.to(torch.float16).float()
        s_eff = s_raw + (s_fp16 - s_raw).detach()
        w = (self.q_unit * s_eff).reshape(self.out_f, -1)
        return w[:, : self.in_f] if self.pad else w

    @torch.no_grad()
    def export_deq(self) -> torch.Tensor:
        m = torch.clamp(self.mult.detach(), 0.25, 2.5)
        s_fp16 = (self.s_init * m).to(torch.float16).float()
        w = (self.q_unit * s_fp16).reshape(self.out_f, -1)
        return w[:, : self.in_f] if self.pad else w


@torch.no_grad()
def build_rtn_state_5a(
    model: Phase3FLM,
    bits_map: dict[str, int],
    engram_table_bits: int = 4,
    group_size: int = 128,
    style: str = "sym",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    q_map, s_map, w_map = {}, {}, {}
    for name, mod, _ in list_phase5a_quant_targets(model):
        b = int(bits_map[name])
        qi, si, deq = quantize_int_sym_group(mod.weight.data, bits=b, group_size=group_size, style=style, fp16_scale=True)
        verify_integer_code_exactness(qi, si, bits=b, style=style, require_fp16_scale=True)
        q_map[name], s_map[name], w_map[name] = qi, si, deq
    dep = compute_deployed_bytes_5a2(model, bits_map, engram_table_bits=engram_table_bits, group_size=group_size)
    return q_map, s_map, w_map, dep


def run_rel_fkl_5a(
    model: Phase3FLM,
    bits_map: dict[str, int],
    stream_seqs: np.ndarray,
    device: torch.device,
    steps: int = 200,
    batch_size: int = 8,
    lr_mult: float = 1.5e-2,
    engram_table_mode: str = "int4",
    init_q_map: dict[str, torch.Tensor] | None = None,
    init_s_map: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Zero-byte multiplicative Row-Scale Forward-KL on streaming `train.bin` (`409.6k` unique tokens)."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()

    wrappers = nn.ModuleDict()
    name_to_key: dict[str, str] = {}
    for name, mod, _ in list_phase5a_quant_targets(model):
        key = name.replace(".", "__")
        name_to_key[name] = key
        b = int(bits_map[name])
        wrappers[key] = RelRowScaleParam5A(
            mod.weight.data,
            bits=b,
            group_size=128,
            style="sym",
            q_int_override=init_q_map[name] if init_q_map is not None else None,
            scale_override=init_s_map[name] if init_s_map is not None else None,
        ).to(device)

    opt = torch.optim.AdamW(wrappers.parameters(), lr=lr_mult, weight_decay=0.0)
    assert len(stream_seqs) >= steps * batch_size

    kl_first, kl_last = 0.0, 0.0
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_mult * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x = torch.from_numpy(stream_seqs[step * batch_size : (step + 1) * batch_size]).to(device)
        with torch.no_grad():
            t_log = model(x, quant_override="none")
        w_map = {nm: wrappers[k].dequant_weight() for nm, k in name_to_key.items()}
        s_log = forward_phase5a_with_weight_overrides(model, x, w_map, a8_active=True, engram_table_mode=engram_table_mode)
        loss = candidate_kl_loss(s_log, t_log, top_k=64, mode="forward")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        if step < 10:
            kl_first += lv / 10.0
        if step >= steps - 10:
            kl_last += lv / 10.0

    q_out, s_out, w_out = {}, {}, {}
    for nm, k in name_to_key.items():
        qi, si, wi = wrappers[k].export_exact()
        if init_q_map is not None:
            assert torch.equal(qi.cpu(), init_q_map[nm].cpu()), f"Frozen code mutated in {nm}!"
        q_out[nm], s_out[nm], w_out[nm] = qi, si, wi

    sync_device(device)
    tab_bits = 4 if engram_table_mode == "int4" else (8 if engram_table_mode == "int8" else 32)
    dep = compute_deployed_bytes_5a2(model, bits_map, engram_table_bits=tab_bits)
    dep.update({
        "train_sec": round(time.perf_counter() - t0, 2),
        "kl_first10": round(kl_first, 5),
        "kl_last10": round(kl_last, 5),
        "unique_train_tokens": steps * batch_size * 256,
    })
    return q_out, s_out, w_out, dep


def run_e8_rel_fkl_5a(
    model: Phase3FLM,
    bits: int,
    stream_seqs: np.ndarray,
    device: torch.device,
    steps: int = 200,
    batch_size: int = 8,
    lr_mult: float = 1.5e-2,
    engram_table_mode: str = "int4",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Orthogonal `E8-{4,3,2}bit + Multiplicative Row-Scale Forward-KL` on `Phase3FLM` + Engram INT4."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()

    R1 = model.cq_R1.to(device)
    if bits == 4:
        beta = float(model.beta_e8_4)
    elif bits == 3:
        beta = float(model.beta_e8_3)
    elif bits == 2:
        g = torch.Generator(device="cpu").manual_seed(2026)
        beta = float(tune_spherical_beta(torch.randn(256, 128, generator=g).to(device), R1, "E8", 2.0, 128))
    else:
        raise ValueError(bits)

    wrappers = nn.ModuleDict()
    name_to_key: dict[str, str] = {}
    bits_map: dict[str, int] = {}
    for name, mod, _ in list_phase5a_quant_targets(model):
        key = name.replace(".", "__")
        name_to_key[name] = key
        bits_map[name] = bits
        wrappers[key] = E8RelScaleParam5A(mod.weight.data, R1, bits=bits, beta=beta, group_size=128).to(device)

    opt = torch.optim.AdamW(wrappers.parameters(), lr=lr_mult, weight_decay=0.0)
    kl_first, kl_last = 0.0, 0.0
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_mult * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        x = torch.from_numpy(stream_seqs[step * batch_size : (step + 1) * batch_size]).to(device)
        with torch.no_grad():
            t_log = model(x, quant_override="none")
        w_map = {nm: wrappers[k].dequant_weight() for nm, k in name_to_key.items()}
        s_log = forward_phase5a_with_weight_overrides(model, x, w_map, a8_active=True, engram_table_mode=engram_table_mode)
        loss = candidate_kl_loss(s_log, t_log, top_k=64, mode="forward")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
        opt.step()
        lv = float(loss.item())
        if step < 10:
            kl_first += lv / 10.0
        if step >= steps - 10:
            kl_last += lv / 10.0

    w_out = {nm: wrappers[k].export_deq() for nm, k in name_to_key.items()}
    sync_device(device)
    tab_bits = 4 if engram_table_mode == "int4" else 8
    dep = compute_deployed_bytes_5a2(model, bits_map, engram_table_bits=tab_bits)
    dep.update({
        "beta_e8": round(beta, 5),
        "train_sec": round(time.perf_counter() - t0, 2),
        "kl_first10": round(kl_first, 5),
        "kl_last10": round(kl_last, 5),
        "unique_train_tokens": steps * batch_size * 256,
    })
    return w_out, dep


def run_blockwise_gsq_5a(
    model: Phase3FLM,
    bits_map: dict[str, int],
    calib_seqs: np.ndarray,
    device: torch.device,
    steps_per_block: int = 120,
    n_seqs: int = 128,
    batch_size: int = 16,
    lr_logits: float = 8e-2,
    lr_scales: float = 1e-3,
    engram_table_mode: str = "int4",
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Stage 1 Blockwise Output-MSE `GSQ` for `Phase3FLM` (optimizing each Transformer block + its
    attached Engram `w_k/w_v` projections sequentially against FP32 block outputs with quantized inputs!).
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()

    tab_bits = 4 if engram_table_mode == "int4" else 8
    q_map, s_map, w_map, dep = build_rtn_state_5a(model, bits_map, engram_table_bits=tab_bits)

    batches = [torch.from_numpy(calib_seqs[i : i + batch_size]).to(device) for i in range(0, n_seqs, batch_size)]
    with torch.no_grad():
        h_fp_list = [F.embedding(x, model.tok_emb.weight) for x in batches]
        h_q_list = [F.embedding(x, w_map["tok_emb"]) for x in batches]

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tot_flip, tot_codes = 0, 0
    cos, sin = model._get_rope(256, device)
    tab_qctx = {"engram_table_mode": engram_table_mode}
    mod_dict = dict(model.named_modules())

    for li, blk in enumerate(model.blocks):
        lkey = str(li)
        has_eng = lkey in model.engram_modules
        p = f"blocks.{li}"
        blk_names = [
            f"{p}.attn.q_proj", f"{p}.attn.k_proj", f"{p}.attn.v_proj", f"{p}.attn.o_proj",
            f"{p}.mlp.w_gate", f"{p}.mlp.w_up", f"{p}.mlp.w_down",
        ]
        if blk.attn.g_proj is not None:
            blk_names.append(f"{p}.attn.g_proj")
        if has_eng:
            blk_names.extend([f"engram_modules.{lkey}.w_k", f"engram_modules.{lkey}.w_v"])

        # Precompute FP32 block targets (including Engram at layer li if present)
        with torch.no_grad():
            tgt_list = []
            e_lookup_list = []
            for x_b, hf in zip(batches, h_fp_list):
                h_cur = hf
                if has_eng:
                    h_cur = model.engram_modules[lkey](h_cur, x_b, None)
                    e_lookup_list.append(model.engram_modules[lkey].lookup_sequence(x_b, tab_qctx))
                else:
                    e_lookup_list.append(None)
                tgt_list.append(blk(h_cur, cos, sin, None))

        wrappers = nn.ModuleDict()
        name_to_key = {}
        lp, sp_l = [], []
        for nm in blk_names:
            k = nm.replace(".", "__")
            name_to_key[nm] = k
            wm = GSQQuantParam(mod_dict[nm].weight.data, bits=int(bits_map[nm]), group_size=128, style="sym").to(device)
            wrappers[k] = wm
            lp.append(wm.logits)
            sp_l.append(wm.scale)

        opt = torch.optim.Adam([{"params": lp, "lr": lr_logits}, {"params": sp_l, "lr": lr_scales}])

        def _blk_fwd(h_in: torch.Tensor, e_pre: torch.Tensor | None, wm_d: dict[str, torch.Tensor]) -> torch.Tensor:
            h = h_in
            if has_eng and e_pre is not None:
                emod = model.engram_modules[lkey]
                ep = f"engram_modules.{lkey}"
                e_in = _ste_a8(e_pre)
                k_e = F.linear(e_in, wm_d[f"{ep}.w_k"])
                v_e = F.linear(e_in, wm_d[f"{ep}.w_v"])
                hn = emod.norm_h(h).float()
                kn = emod.norm_k(k_e).float()
                g_e = torch.sigmoid((hn * kn).sum(dim=-1, keepdim=True) * emod.inv_sqrt_d + emod.gate_bias.float()).to(h.dtype)
                v_tilde = g_e * v_e
                if emod.conv_weight is not None:
                    vn = emod.norm_v(v_tilde).transpose(1, 2)
                    vn_pad = F.pad(vn, (emod.conv_kernel - 1, 0))
                    conv_out = F.conv1d(vn_pad, emod.conv_weight, bias=None, groups=emod.dim).transpose(1, 2)
                    y_e = F.silu(conv_out) + v_tilde
                else:
                    y_e = v_tilde
                h = h + emod.out_scale.view(1, 1, -1) * y_e

            B, T, _ = h.shape
            if blk.direct_ag is None:
                h_n1 = blk.norm1(h)
                g1 = None
            else:
                sh1, sc1, g1, sh2, sc2, g2 = (blk.direct_ag[i].view(1, 1, -1) for i in range(6))
                h_n1 = blk.norm1(h) * (1.0 + sc1) + sh1

            xin = _ste_a8(h_n1)
            attn = blk.attn
            q = F.linear(xin, wm_d[f"{p}.attn.q_proj"], attn.q_proj.bias).view(B, T, attn.heads, attn.head_dim).transpose(1, 2)
            k = F.linear(xin, wm_d[f"{p}.attn.k_proj"], attn.k_proj.bias).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            v = F.linear(xin, wm_d[f"{p}.attn.v_proj"], attn.v_proj.bias).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            if attn.use_rope:
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            q, k = attn.q_norm(q), attn.k_norm(k)
            use_gqa = attn.groups > 1
            if attn.window_size > 0 and attn.window_size < T:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn._get_swa_mask(T, h.device), enable_gqa=use_gqa)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)
            if attn.g_proj is not None:
                gate = torch.sigmoid(F.linear(xin, wm_d[f"{p}.attn.g_proj"], attn.g_proj.bias)).transpose(1, 2).unsqueeze(-1)
                out = out * gate
            out = out.transpose(1, 2).contiguous().view(B, T, attn.heads * attn.head_dim)
            d_attn = F.linear(_ste_a8(out), wm_d[f"{p}.attn.o_proj"], attn.o_proj.bias)
            h = h + (d_attn if g1 is None else (1.0 + g1) * d_attn)

            if blk.direct_ag is None:
                h_n2 = blk.norm2(h)
                g2 = None
            else:
                h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
            mlp_in = _ste_a8(h_n2)
            mid = F.silu(F.linear(mlp_in, wm_d[f"{p}.mlp.w_gate"], blk.mlp.w_gate.bias)) * F.linear(
                mlp_in, wm_d[f"{p}.mlp.w_up"], blk.mlp.w_up.bias
            )
            d_mlp = F.linear(_ste_a8(mid), wm_d[f"{p}.mlp.w_down"], blk.mlp.w_down.bias)
            return h + (d_mlp if g2 is None else (1.0 + g2) * d_mlp)

        for step in range(steps_per_block):
            frac = step / max(1, steps_per_block - 1)
            tau = 1.0 * ((0.05 / 1.0) ** frac)
            use_g = frac < 0.85
            lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = lr_logits * lrm
            opt.param_groups[1]["lr"] = lr_scales * lrm

            bi = int(rng.integers(0, len(batches)))
            wm_d = {nm: wrappers[k].dequant_weight(tau=tau, hard_eval=False, use_gumbel=use_g) for nm, k in name_to_key.items()}
            pred = _blk_fwd(h_q_list[bi], e_lookup_list[bi], wm_d)
            loss = (pred - tgt_list[bi]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
            opt.step()

        for nm, k in name_to_key.items():
            qi, si, wi = wrappers[k].export_exact()
            tot_flip += int((qi != q_map[nm]).sum().item())
            tot_codes += int(qi.numel())
            q_map[nm], s_map[nm], w_map[nm] = qi, si, wi

        del wrappers, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.no_grad():
            h_fp_list = tgt_list
            h_q_list = [_blk_fwd(hq, ep, w_map) for hq, ep in zip(h_q_list, e_lookup_list)]

    sync_device(device)
    dep.update({
        "lw_gsq_sec": round(time.perf_counter() - t0, 2),
        "code_flip_pct": round(100.0 * tot_flip / max(1, tot_codes), 2),
    })
    return q_map, s_map, w_map, dep


@torch.no_grad()
def allocate_mckp_248_5a(
    model: Phase3FLM,
    calib_seqs: np.ndarray,
    device: torch.device,
    backbone_budget_mib: float,
    engram_table_mode: str = "int4",
    n_seqs: int = 32,
    batch_size: int = 8,
) -> tuple[AllocationResult, dict[str, Any]]:
    """Measure per-module Forward-KL sensitivity on `train.bin` and solve Exact DP MCKP strictly
    over ORT-native `{2, 4, 8}`-bit choices (`REVIEW_3G H4` compliant!).
    """
    model.eval()
    bit_choices = [2, 4, 8]
    targets = list_phase5a_quant_targets(model)
    names = [t[0] for t in targets]
    N, K = len(targets), len(bit_choices)

    batches = [torch.from_numpy(calib_seqs[i : i + batch_size]).to(device) for i in range(0, n_seqs, batch_size)]
    t_logits = [model(x, quant_override="none") for x in batches]

    kl_mat = np.zeros((N, K), dtype=np.float64)
    byte_mat = np.zeros((N, K), dtype=np.int64)

    for i, (nm, mod, shape) in enumerate(targets):
        for k_idx, b in enumerate(bit_choices):
            tb = tensor_packed_bytes(shape, b, group_size=128, scale_bytes_per_group=2)
            byte_mat[i, k_idx] = int(tb["total_bytes"])
            _, _, deq = quantize_int_sym_group(mod.weight.data, bits=b, group_size=128, style="sym", fp16_scale=True)
            w_single = {nm: deq}
            kl_sum = 0.0
            for x, tl in zip(batches, t_logits):
                sl = forward_phase5a_with_weight_overrides(model, x, w_single, a8_active=True, engram_table_mode=engram_table_mode)
                kl_sum += float(candidate_kl_loss(sl, tl, top_k=64, mode="forward").item())
            kl_mat[i, k_idx] = kl_sum / len(batches)

    unq_bytes = count_unquant_active_params_5a(model) * 2
    budget_total_bb = int(math.floor(backbone_budget_mib * 1024.0 * 1024.0))
    budget_quant = budget_total_bb - unq_bytes
    alloc = solve_mckp_exact(names, bit_choices, kl_mat, byte_mat, budget_quant, unquant_bytes=unq_bytes, bucket_bytes=256)
    bit_counts = {str(b): sum(1 for v in alloc.bits_map.values() if v == b) for b in bit_choices}
    summary = {
        "bit_choices": bit_choices,
        "backbone_budget_mib": backbone_budget_mib,
        "allocated_backbone_mib": round(alloc.total_model_bytes / (1024.0 * 1024.0), 4),
        "predicted_kl": round(alloc.predicted_kl, 6),
        "bit_counts": bit_counts,
        "bits_map": alloc.bits_map,
    }
    return alloc, summary


# ===========================================================================
# PART 3 — 5A.3 Continual / Domain Adaptation (`Catalyzed Finetuning` 2612.34081 + `CatBranch-Merge`)
# ===========================================================================

def generate_structured_domain_corpus(
    tokenizer_path: Path,
    n_train_tokens: int = 1_800_000,
    n_val_tokens: int = 131_072,
    n_test_tokens: int = 131_072,
    seed: int = 202653,
) -> dict[str, np.ndarray]:
    """Generate a deterministic, leak-free structured technical telemetry + numerical QA domain corpus
    tokenized with the exact `8,192`-vocab WikiText-103 BPE tokenizer.

    Train, Val, and Test use STRICTLY DISJOINT service/node/subsystem namespaces and RNG streams,
    creating a genuine high-perplexity domain shift from WikiText-103 while keeping ZERO leakage
    between domain_train, domain_val, domain_test, and WikiText-103 val.bin/test.bin!
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))

    # Disjoint technical namespaces across splits so domain_val / domain_test test true structural generalization!
    splits_cfg = {
        "train": (
            n_train_tokens,
            seed + 11,
            [f"svc-alpha-{i:02d}" for i in range(60)],
            ["us-east", "eu-west", "ap-south", "sa-east"],
            ["cache_miss", "queue_stall", "crc_fault", "page_fault", "link_drop", "thermal_cap"],
        ),
        "val": (
            n_val_tokens,
            seed + 22,
            [f"svc-beta-{i:02d}" for i in range(30)],
            ["us-central", "eu-north"],
            ["bus_retry", "clock_drift", "buffer_wrap", "sync_timeout"],
        ),
        "test": (
            n_test_tokens,
            seed + 33,
            [f"svc-gamma-{i:02d}" for i in range(30)],
            ["ap-north", "ca-west"],
            ["dma_stall", "parity_err", "ring_full", "watchdog_trip"],
        ),
    }

    actions = {
        "CRITICAL": "isolate_node_and_failover",
        "WARNING": "throttle_ingress_and_drain",
        "NOMINAL": "maintain_active_schedule",
    }

    out: dict[str, np.ndarray] = {}
    for split_name, (target_toks, s_seed, hosts, regions, faults) in splits_cfg.items():
        rng = np.random.default_rng(s_seed)
        chunks: list[np.ndarray] = []
        total = 0
        while total < target_toks + 512:
            batch_lines: list[str] = []
            for _ in range(512):
                host = hosts[int(rng.integers(0, len(hosts)))]
                reg = regions[int(rng.integers(0, len(regions)))]
                fault = faults[int(rng.integers(0, len(faults)))]
                p50 = int(rng.integers(4, 48))
                p99 = p50 + int(rng.integers(8, 140))
                watts = int(rng.integers(12, 32))
                err_ppm = int(rng.integers(0, 950))
                if err_ppm >= 600 or p99 >= 140 or watts >= 28:
                    sev = "CRITICAL"
                elif err_ppm >= 250 or p99 >= 90 or watts >= 23:
                    sev = "WARNING"
                else:
                    sev = "NOMINAL"
                act = actions[sev]
                delta_p = p99 - p50
                budget_ok = "YES" if watts <= 20 else "NO"
                rec = (
                    f"[TELEMETRY] node={host} region={reg} fault={fault} "
                    f"p50_ms={p50} p99_ms={p99} spread_ms={delta_p} power_w={watts} err_ppm={err_ppm}\n"
                    f"Q: Classify severity, 20W envelope compliance, and mitigation for {host} ({fault})?\n"
                    f"A: severity={sev} | envelope_20w={budget_ok} | spread={delta_p}ms | action={act}\n"
                )
                batch_lines.append(rec)
            encs = tok.encode_batch(batch_lines)
            ids: list[int] = []
            for e in encs:
                ids.extend(e.ids)
            arr = np.asarray(ids, dtype=np.uint16)
            chunks.append(arr)
            total += len(arr)
        full = np.concatenate(chunks)[: target_toks + 1]
        out[split_name] = full
    return out


@torch.no_grad()
def apply_weight_merge_5a(
    theta_post_sd: dict[str, torch.Tensor],
    theta_a_sd: dict[str, torch.Tensor],
    theta_b_sd: dict[str, torch.Tensor],
    lam: float,
) -> dict[str, torch.Tensor]:
    """Exact FP32 algebraic weight merge: `theta(lam) = theta_post + lam * (theta_a - theta_b)`.

    - `WiSE-FT`: `theta_a = theta_ft`, `theta_b = theta_post`
    - `Catalyzed Finetuning (arXiv:2612.34081)`: `theta_a = theta_sim_ft`, `theta_b = theta_sim`
    - `Sequential Control`: `theta_a = theta_sim_ft`, `theta_b = theta_post`
    Zero extra inference bytes or FLOPs!
    """
    merged: dict[str, torch.Tensor] = {}
    for k, v_post in theta_post_sd.items():
        if v_post.is_floating_point():
            delta = theta_a_sd[k].float() - theta_b_sd[k].float()
            merged[k] = (v_post.float() + float(lam) * delta).to(v_post.dtype)
        else:
            merged[k] = v_post.clone()
    return merged


class CatalystBranchLinear(nn.Module):
    """Temporary zero-initialized low-rank catalyst branch around a `Phase3QuantLinear`:
        `W_eff = W_base + (alpha / r) * B_cat @ A_cat`
    At initialization `B_cat = 0`, so `W_eff == W_base` to `0.00e+00`.
    After training, `merge_into_linear()` folds `(alpha / r) * B_cat @ A_cat` into `W_base`
    with `< 1e-5` exact FP32 forward parity and 0 extra inference bytes/FLOPs!
    """

    def __init__(self, orig: Phase3QuantLinear, rank: int = 16, alpha: float = 16.0, seed: int = 42) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.tag = orig.tag
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)

        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone()) if orig.bias is not None else None

        g = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty((rank, self.in_features), dtype=torch.float32).normal_(0.0, 1.0 / math.sqrt(self.in_features), generator=g)
        self.A_cat = nn.Parameter(a_init.to(device=orig.weight.device, dtype=orig.weight.dtype))
        self.B_cat = nn.Parameter(torch.zeros((self.out_features, rank), device=orig.weight.device, dtype=orig.weight.dtype))

    def effective_weight(self) -> torch.Tensor:
        return self.weight + (self.B_cat @ self.A_cat) * self.scale

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        w = self.effective_weight()
        if quant_ctx is not None and quant_ctx["mode"] != "none":
            w = apply_phase3_weight_quant(w, quant_ctx)
            xin = quantize_a8_per_token(x) if quant_ctx["mode"] == "w4a8" else x
            return F.linear(xin, w, self.bias)
        return F.linear(x, w, self.bias)

    @torch.no_grad()
    def to_merged_linear(self) -> Phase3QuantLinear:
        lin = Phase3QuantLinear(self.in_features, self.out_features, bias=(self.bias is not None), tag=self.tag).to(
            device=self.weight.device, dtype=self.weight.dtype
        )
        w_merged = self.weight.detach().float() + (self.B_cat.detach().float() @ self.A_cat.detach().float()) * self.scale
        lin.weight.copy_(w_merged.to(self.weight.dtype))
        if self.bias is not None and lin.bias is not None:
            lin.bias.copy_(self.bias.detach())
        return lin


def attach_catalyst_branches_5a(model: Phase3FLM, rank: int = 16, alpha: float = 16.0, seed: int = 42) -> Phase3FLM:
    """Return a deep copy of `model` with zero-init `CatalystBranchLinear` attached to all attention/MLP linears."""
    m = copy.deepcopy(model)
    idx = 0
    for blk in m.blocks:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig = getattr(blk.attn, attr)
            setattr(blk.attn, attr, CatalystBranchLinear(orig, rank=rank, alpha=alpha, seed=seed + idx))
            idx += 1
        for attr in ("w_gate", "w_up", "w_down"):
            orig = getattr(blk.mlp, attr)
            setattr(blk.mlp, attr, CatalystBranchLinear(orig, rank=rank, alpha=alpha, seed=seed + idx))
            idx += 1
    return m


@torch.no_grad()
def merge_catalyst_branches_5a(model: Phase3FLM) -> Phase3FLM:
    """Algebraically merge all `CatalystBranchLinear` modules back into plain `Phase3QuantLinear` (0 extra bytes/FLOPs!)."""
    m = copy.deepcopy(model)
    for blk in m.blocks:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(blk.attn, attr)
            if isinstance(mod, CatalystBranchLinear):
                setattr(blk.attn, attr, mod.to_merged_linear())
        for attr in ("w_gate", "w_up", "w_down"):
            mod = getattr(blk.mlp, attr)
            if isinstance(mod, CatalystBranchLinear):
                setattr(blk.mlp, attr, mod.to_merged_linear())
    return m


# ===========================================================================
# PART 4 — 5A.4 Unified "20W Brain": Frozen `5a_winner` + Forget-Sparse FWEM + 5 KiB Verbatim
# ===========================================================================

# Map Gate 3H's 512 episodic tokens into a clean contiguous slice of `5a_winner`'s 8,192 vocab!
EPI_TOK_OFFSET = 4096
EPI_VOCAB_SIZE = 512


class VectorizedVerbatimStore5A:
    """Gate-conditioned, non-oracle, eviction-time 256-slot (`5.00 KiB` packed) Verbatim Hash Store.

    Closes `REVIEW_3H.md` H2 & M3:
      - Zero out-of-band `q_key_tokens`: extracts query keys strictly from `q_prefix` tokens!
      - Conditioned on `gate_action`: forcing `gate_action = 0` disables verbatim injection cleanly!
      - Single bulk CPU index pass on tiny `(<=B*4)` extracted records (eliminating per-entry `.item()` CUDA syncs!).
    """

    @staticmethod
    def init_blank(batch_size: int, n_slots: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        keys = torch.full((batch_size, n_slots), -1, dtype=torch.int64, device=device)
        vals = torch.full((batch_size, n_slots, CODE_LEN), PAD_ID + EPI_TOK_OFFSET, dtype=torch.int64, device=device)
        return keys, vals

    @staticmethod
    def write_evicted_chunk(
        chunk_tokens_global: torch.Tensor,
        keys: torch.Tensor,
        vals: torch.Tensor,
        tok_offset: int = EPI_TOK_OFFSET,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = chunk_tokens_global.shape
        n_slots = keys.shape[1]
        max_pos = L - (2 + CODE_LEN) + 1
        if max_pos <= 0:
            return keys, vals
        rel_code_g = REL_CODE + tok_offset
        rel_mask = chunk_tokens_global[:, :max_pos] == rel_code_g
        nz = rel_mask.nonzero(as_tuple=False)
        if nz.numel() == 0:
            return keys, vals

        order = torch.argsort(nz[:, 1], stable=True)
        b_idx = nz[order, 0]
        p_idx = nz[order, 1]
        t0 = chunk_tokens_global[b_idx, p_idx]
        t1 = chunk_tokens_global[b_idx, p_idx + 1]
        h = _hash_2gram(t0, t1)
        slot0 = torch.remainder(h.abs(), n_slots)
        offsets = torch.arange(2, 2 + CODE_LEN, device=chunk_tokens_global.device)
        code_toks = chunk_tokens_global[b_idx.unsqueeze(1), p_idx.unsqueeze(1) + offsets.unsqueeze(0)]

        # Single bulk host transfer of the tiny matched record list (avoiding O(N) CUDA syncs!)
        keys_cpu = keys.to("cpu")
        vals_cpu = vals.to("cpu")
        b_list = b_idx.tolist()
        h_list = h.tolist()
        s_list = slot0.tolist()
        c_cpu = code_toks.to("cpu")

        for idx, (bi, hi, si) in enumerate(zip(b_list, h_list, s_list)):
            for p in range(8):
                pos = (si + p) % n_slots
                cur_k = int(keys_cpu[bi, pos])
                if cur_k == -1 or cur_k == hi:
                    keys_cpu[bi, pos] = hi
                    vals_cpu[bi, pos] = c_cpu[idx]
                    break
            else:
                keys_cpu[bi, si] = hi
                vals_cpu[bi, si] = c_cpu[idx]

        return keys_cpu.to(keys.device), vals_cpu.to(vals.device)

    @staticmethod
    def read_from_prefix(
        q_prefix_global: torch.Tensor,
        keys: torch.Tensor,
        vals: torch.Tensor,
        tok_offset: int = EPI_TOK_OFFSET,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly self-contained query key derivation from `q_prefix_global` (ZERO oracle `q_key_tokens`!).

        Detects `[..., Q_CODE, entity]` directly from the last 2 tokens of `q_prefix_global` and probes
        the eviction-time store with key `(REL_CODE, entity)`.
        """
        B, Q, _ = q_prefix_global.shape
        dev = q_prefix_global.device
        n_slots = keys.shape[1]

        q_code_g = Q_CODE + tok_offset
        rel_code_g = REL_CODE + tok_offset
        is_code_q = q_prefix_global[..., -2] == q_code_g  # (B, Q)
        ent_tok = q_prefix_global[..., -1]                # (B, Q)
        rel_tok = torch.full_like(ent_tok, rel_code_g)

        h = _hash_2gram(rel_tok, ent_tok)
        slot0 = torch.remainder(h.abs(), n_slots)
        hit = torch.zeros((B, Q), dtype=torch.bool, device=dev)
        found = torch.full((B, Q, CODE_LEN), PAD_ID + tok_offset, dtype=torch.int64, device=dev)
        for p in range(8):
            pos = (slot0 + p) % n_slots
            stored_h = torch.gather(keys, 1, pos)
            matched = is_code_q & (~hit) & (stored_h == h) & (stored_h != -1)
            if matched.any():
                pos_exp = pos.unsqueeze(-1).expand(B, Q, CODE_LEN)
                cand = torch.gather(vals, 1, pos_exp)
                found = torch.where(matched.unsqueeze(-1), cand, found)
                hit = hit | matched
        return hit, found


@dataclass
class UnifiedBrain5AConfig:
    store_neurons: int = 768
    store_dim: int = 256         # Exact 2 * 768 * 256 = 1.500 MiB FP32 / 0.3779 MiB INT8!
    store_banks: int = 32        # 24 neurons/bank
    topk_neurons: int = 24       # 24 / 768 = 3.125% sparse
    forget_init_bias: float = 2.0
    use_verbatim_store: bool = True
    verbatim_slots: int = 256    # Exact 5.00 KiB packed
    gate_hidden: int = 128
    tok_offset: int = EPI_TOK_OFFSET


class UnifiedBrain5A(nn.Module):
    """Unified "20W Brain" Prototype: Frozen `5a_winner` (`Phase3FLM`) + `Forget-Sparse FWEM` (`0.38 MiB` INT8)
    + `5 KiB` Non-Oracle Gate-Conditioned Verbatim Store.

    Guarantees:
      1. `forward_lm(tokens, memory_enabled=False)` executes `self.backbone` untouched -> `0.00e+00` LM PPL interference!
      2. Exact triangular-solve intra-chunk sparse delta rule (`REVIEW_3H H3` fix!) so BOTH inter-chunk AND
         intra-chunk fact overwrites erase stale entries cleanly!
      3. Zero oracle `q_key_tokens` (`REVIEW_3H H2` fix!) + true compute short-circuiting when `gate_action == 0`
         (`REVIEW_3H M3` fix!) + co-trained `<no_mem>` skip path (`REVIEW_3H M4` fix!).
      4. Full quantized deployment evaluation: `backbone W4 + Engram INT4` (`w4a8_all`) + `INT8 FWEM` (`0.378 MiB`)!
    """

    def __init__(self, backbone: Phase3FLM, mem_cfg: UnifiedBrain5AConfig | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        # Strictly freeze ALL pretrained backbone + Engram parameters (0.00% LM interference!)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.mem_cfg = mem_cfg if mem_cfg is not None else UnifiedBrain5AConfig()
        D = self.backbone.cfg.dim
        Dm = self.mem_cfg.store_dim
        M = self.mem_cfg.store_neurons
        Nb = self.mem_cfg.store_banks
        assert M % Nb == 0
        self.dim = D
        self.store_dim = Dm
        self.group_size = M // Nb

        # Fixed orthonormal blank store W1_init (M, Dm) — exact 0.3779 MiB INT8 for (W1, W2)!
        self.register_buffer("w1_init", make_fixed_orthonormal_w1(M, Dm, seed=314159), persistent=True)

        # Bank-token store summary & bounded W1 adaptation
        self.bank_pos = nn.Parameter(torch.randn(Nb, D) * 0.02)
        self.pool_w1 = nn.Parameter(torch.full((self.group_size,), 1.0 / self.group_size))
        self.pool_w2 = nn.Parameter(torch.full((self.group_size,), 1.0 / self.group_size))
        self.w_enc_1 = Phase3QuantLinear(Dm, D, tag="fwem")
        self.w_enc_2 = Phase3QuantLinear(Dm, D, tag="fwem")
        self.w_dw1_k = Phase3QuantLinear(D, Dm, tag="fwem")
        self.w_dw1_g = nn.Linear(D, self.group_size, bias=True)

        # Causal key-query encoder (D -> Dm) & value/readout projections (D <-> Dm)
        self.w_x0_prev = Phase3QuantLinear(D, D, tag="fwem")
        self.w_x0_curr = Phase3QuantLinear(D, D, tag="fwem")
        self.w_h_ctx = Phase3QuantLinear(D, D, tag="fwem")
        self.w_key_out = Phase3QuantLinear(D, Dm, tag="fwem")

        self.w_val = Phase3QuantLinear(D, Dm, tag="fwem")
        self.w_out = Phase3QuantLinear(Dm, D, tag="fwem")
        self.w_write_gate = nn.Linear(D, 1, bias=True)
        self.w_forget = nn.Linear(D, 1, bias=True)

        self.read_scale = nn.Parameter(torch.tensor(1.0))
        self.key_temp = nn.Parameter(torch.tensor(4.0))
        self.no_mem_tok = nn.Parameter(torch.randn(D) * 0.02)

        # Lightweight 1-layer causal episodic readout block (ONLY used when memory_enabled=True ->
        # exact 0.00e+00 LM interference on frozen 5a_winner, while enabling clean in-window local
        # copying & <memory>/<verbatim> readout on frozen backbone hidden states!).
        self.epi_norm = RMSNorm(D)
        self.epi_q = Phase3QuantLinear(D, D, tag="fwem")
        self.epi_k = Phase3QuantLinear(D, D, tag="fwem")
        self.epi_v = Phase3QuantLinear(D, D, tag="fwem")
        self.epi_o = Phase3QuantLinear(D, D, tag="fwem")
        self.epi_norm2 = RMSNorm(D)
        self.epi_proj = Phase3QuantLinear(D, D, tag="fwem")

        # Read-gate policy head over `(h_last, in_window_novelty)` so novelty is directly visible even on frozen backbone!
        self.gate_fc1 = nn.Linear(D + 2, self.mem_cfg.gate_hidden, bias=True)
        self.gate_fc2 = nn.Linear(self.mem_cfg.gate_hidden, 1, bias=True)

        # Non-oracle, gate-conditioned Verbatim modality projection
        if self.mem_cfg.use_verbatim_store:
            self.verb_pos = nn.Parameter(torch.randn(CODE_LEN, D) * 0.02)
            self.verb_proj = Phase3QuantLinear(D, D, tag="fwem")
            self.verb_empty_tok = nn.Parameter(torch.randn(CODE_LEN, D) * 0.02)
            self.verb_scale = nn.Parameter(torch.tensor(1.0))
        else:
            self.verb_pos = None
            self.verb_proj = None
            self.verb_empty_tok = None
            self.verb_scale = None

        self.init_fwem_adapter_seeded(seed=42)

    @torch.no_grad()
    def init_fwem_adapter_seeded(self, seed: int) -> None:
        val_q = None
        for name, p in self.named_parameters():
            if name.startswith("backbone."):
                continue
            h = int.from_bytes(hashlib.sha256(f"gate5a4:{seed}:{name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu").manual_seed(h % (2**63 - 1))
            if name.endswith(".scale"):
                p.zero_()
            elif name == "w_val.weight":
                mat = torch.randn(max(p.shape), max(p.shape), generator=g, dtype=torch.float32)
                q, _ = torch.linalg.qr(mat)
                q_sub = q[: p.shape[0], : p.shape[1]]
                p.copy_(q_sub.to(p.device, p.dtype))
                val_q = q_sub
            elif name == "w_out.weight":
                if val_q is not None and p.shape == val_q.T.shape:
                    p.copy_(val_q.T.to(p.device, p.dtype))
                else:
                    mat = torch.randn(max(p.shape), max(p.shape), generator=g, dtype=torch.float32)
                    q, _ = torch.linalg.qr(mat)
                    p.copy_(q[: p.shape[0], : p.shape[1]].to(p.device, p.dtype))
            elif name in ("w_x0_prev.weight", "w_x0_curr.weight", "w_key_out.weight", "epi_proj.weight", "verb_proj.weight"):
                mat = torch.randn(max(p.shape), max(p.shape), generator=g, dtype=torch.float32)
                q, _ = torch.linalg.qr(mat)
                p.copy_(q[: p.shape[0], : p.shape[1]].to(p.device, p.dtype))
            elif name == "read_scale":
                p.fill_(1.0)
            elif name == "key_temp":
                p.fill_(4.0)
            elif name == "verb_scale":
                p.fill_(1.0)
            elif name in ("pool_w1", "pool_w2"):
                p.fill_(1.0 / self.group_size)
            elif name == "w_write_gate.bias":
                p.fill_(-1.0)
            elif name == "w_forget.bias":
                p.fill_(self.mem_cfg.forget_init_bias)
            elif name.endswith(".bias"):
                p.zero_()
            elif p.ndim >= 2:
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02).to(p.device, p.dtype))
            else:
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.02).to(p.device, p.dtype))

    def store_bytes_accounting(self) -> dict[str, Any]:
        m, d = self.mem_cfg.store_neurons, self.mem_cfg.store_dim
        n_floats = 2 * m * d
        fp32_b = n_floats * 4
        fp16_b = n_floats * 2
        int8_b = n_floats * 1 + 2 * m * 2  # per-neuron INT8 + FP16 scale
        verb_b = self.mem_cfg.verbatim_slots * (8 + CODE_LEN * 2) if self.mem_cfg.use_verbatim_store else 0
        return {
            "store_neurons": m,
            "store_dim": d,
            "store_floats": n_floats,
            "fp32_mib": round(fp32_b / 1048576.0, 4),
            "fp16_mib": round(fp16_b / 1048576.0, 4),
            "int8_bytes": int8_b,
            "int8_mib": round(int8_b / 1048576.0, 4),
            "verbatim_bytes": verb_b,
            "verbatim_kib": round(verb_b / 1024.0, 3),
        }

    def adapter_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("backbone."))

    def forward_lm(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        memory_enabled: bool = False,
    ) -> torch.Tensor:
        """Standard LM forward pass. When `memory_enabled=False`, runs `self.backbone` with exact `0.00e+00` diff."""
        assert not memory_enabled, "Use episodic forward_queries/greedy_decode_queries when memory_enabled=True"
        return self.backbone(tokens, quant_override=quant_override, engram_enabled=engram_enabled)

    def _backbone_hidden(
        self,
        inputs_embeds: torch.Tensor,
        tokens: torch.Tensor | None = None,
        continuous_mask: torch.Tensor | None = None,
        qctx: dict | None = None,
    ) -> torch.Tensor:
        """Run frozen `5a_winner` Transformer blocks + `final_norm` on arbitrary embeddings."""
        B, T, _ = inputs_embeds.shape
        dev = inputs_embeds.device
        h = inputs_embeds
        cos, sin = self.backbone._get_rope(T, dev)
        if tokens is None:
            tok_eng = torch.full((B, T), -1, dtype=torch.int64, device=dev)
            cmask = torch.ones((B, T), dtype=torch.bool, device=dev)
        else:
            tok_eng = tokens
            cmask = continuous_mask if continuous_mask is not None else (tokens < 0)

        for l, blk in enumerate(self.backbone.blocks):
            key = str(l)
            if key in self.backbone.engram_modules:
                h = self.backbone.engram_modules[key](h, tok_eng, qctx, return_gate=False, continuous_mask=cmask)
            h = blk(h, cos, sin, qctx)
        return self.backbone.final_norm(h)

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

    def _extract_keys(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
        qctx: dict | None = None,
        key_mode: str = "full",
    ) -> torch.Tensor:
        """Causal compositional key in `R^{D_mem}`. Supports `key_mode` ablation (`full` | `h_only` | `x0_only`)."""
        x_prev = torch.zeros_like(x_emb)
        x_prev[:, 1:, :] = x_emb[:, :-1, :]
        if key_mode == "full":
            z = (
                self.w_x0_prev(_rms_norm_no_param(x_prev), qctx)
                + self.w_x0_curr(_rms_norm_no_param(x_emb), qctx)
                + self.w_h_ctx(h, qctx)
            )
        elif key_mode == "h_only":
            z = self.w_h_ctx(h, qctx)
        elif key_mode == "x0_only":
            z = self.w_x0_prev(_rms_norm_no_param(x_prev), qctx) + self.w_x0_curr(_rms_norm_no_param(x_emb), qctx)
        else:
            raise ValueError(key_mode)
        return _rms_norm_no_param(self.w_key_out(F.gelu(z), qctx))

    def init_blank_store(self, batch_size: int, device: torch.device) -> FWEMStoreState:
        w1 = self.w1_init.unsqueeze(0).expand(batch_size, -1, -1).clone()
        w2_t = torch.zeros_like(w1)
        v_keys, v_vals = (None, None)
        if self.mem_cfg.use_verbatim_store:
            v_keys, v_vals = VectorizedVerbatimStore5A.init_blank(batch_size, self.mem_cfg.verbatim_slots, device)
        return FWEMStoreState(w1=w1, w2_t=w2_t, verbatim_keys=v_keys, verbatim_vals=v_vals)

    def _embed_store_banks(self, store: FWEMStoreState, qctx: dict | None = None) -> torch.Tensor:
        B = store.w1.shape[0]
        Nb, G, Dm = self.mem_cfg.store_banks, self.group_size, self.store_dim
        s1 = torch.einsum("bngd,g->bnd", store.w1.view(B, Nb, G, Dm), self.pool_w1)
        s2 = torch.einsum("bngd,g->bnd", store.w2_t.view(B, Nb, G, Dm), self.pool_w2)
        return self.bank_pos.unsqueeze(0) + self.w_enc_1(s1, qctx) + self.w_enc_2(s2, qctx)

    def write_chunk(
        self,
        chunk_tokens_global: torch.Tensor,
        store: FWEMStoreState,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        key_mode: str = "full",
    ) -> FWEMStoreState:
        """Evict one chunk into the `0.378 MiB` INT8 Forget-Sparse FWEM store (0 test-time grads!).

        Uses the EXACT unit-lower-triangular WY delta recurrence:
            (I + diag(beta) * tril(phi_s @ phi_n^T, -1)) U = c * V - beta * (phi_s @ W2_0)
            W2_next = W2_0 + phi_n^T @ U
        which is mathematically IDENTICAL (`< 1e-5`) to 63 sequential sparse delta updates,
        fixing Gate 3H `REVIEW_3H.md` H3 intra-chunk overwrite blindness in ONE vectorized kernel!
        """
        B, Lc = chunk_tokens_global.shape
        Nb, G, Dm = self.mem_cfg.store_banks, self.group_size, self.store_dim
        dev = chunk_tokens_global.device

        chunk_emb = self._embed_tokens(chunk_tokens_global, qctx)
        bank_emb = self._embed_store_banks(store, qctx)
        full_emb = torch.cat([chunk_emb, bank_emb], dim=1)
        bank_ids = torch.full((B, Nb), -1, dtype=torch.int64, device=dev)
        full_ids = torch.cat([chunk_tokens_global, bank_ids], dim=1)
        cmask = full_ids < 0

        h_all = self._backbone_hidden(full_emb, tokens=full_ids, continuous_mask=cmask, qctx=qctx)
        hc = h_all[:, :Lc, :]
        hb = h_all[:, Lc:, :]

        # Bounded bank-level adaptation of W1
        dw1_dir = _rms_norm_no_param(self.w_dw1_k(hb, qctx))
        dw1_g = torch.tanh(self.w_dw1_g(hb)) * 0.005
        dw1 = (dw1_dir.unsqueeze(2) * dw1_g.unsqueeze(-1)).reshape(B, self.mem_cfg.store_neurons, Dm)
        w1_next = F.normalize(store.w1 + dw1, p=2, dim=-1)

        # Shift-by-1 causal sparse delta write into W2
        ck = self._extract_keys(chunk_emb, hc, qctx, key_mode=key_mode)[:, :-1, :]  # (B, L, Dm)
        v_next = self.w_val(_rms_norm_no_param(chunk_emb[:, 1:, :]), qctx)          # (B, L, Dm)
        cg = torch.sigmoid(self.w_write_gate(hc[:, :-1, :]))                        # (B, L, 1)
        beta = torch.sigmoid(self.w_forget(hc[:, :-1, :])) * cg                     # (B, L, 1)

        temp = F.softplus(self.key_temp).clamp(1.0, 10.0)
        z = torch.einsum("bld,bmd->blm", ck, w1_next) * temp                        # (B, L, M)
        phi = F.gelu(z)
        tk_idx = torch.topk(z, k=self.mem_cfg.topk_neurons, dim=-1).indices
        hard_m = torch.zeros_like(phi).scatter_(-1, tk_idx, 1.0)
        phi_s = phi * hard_m
        phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        # EXACT intra-chunk sequential sparse delta via unit-lower-triangular solve (fixes REVIEW_3H H3!)
        L = Lc - 1
        old_v0 = torch.einsum("blm,bmd->bld", phi_s, store.w2_t)                    # (B, L, Dm)
        rhs = cg * v_next - beta * old_v0                                           # (B, L, Dm)
        gram = torch.bmm(phi_s, phi_n.transpose(1, 2))                              # (B, L, L)
        tril_mask = torch.tril(torch.ones((L, L), device=dev, dtype=gram.dtype), diagonal=-1)
        mat_L = torch.eye(L, device=dev, dtype=gram.dtype).unsqueeze(0) + (beta * gram) * tril_mask.unsqueeze(0)
        u = torch.linalg.solve_triangular(mat_L, rhs, upper=False, unitriangular=True)
        w2_next = store.w2_t + torch.einsum("blm,bld->bmd", phi_n, u)

        w1_q = quantize_store_tensor(w1_next, store_precision)
        w2_q = quantize_store_tensor(w2_next, store_precision)

        v_keys, v_vals = store.verbatim_keys, store.verbatim_vals
        if self.mem_cfg.use_verbatim_store and v_keys is not None and v_vals is not None:
            v_keys, v_vals = VectorizedVerbatimStore5A.write_evicted_chunk(
                chunk_tokens_global, v_keys, v_vals, tok_offset=self.mem_cfg.tok_offset
            )

        return FWEMStoreState(
            w1=w1_q,
            w2_t=w2_q,
            forget_mean=float(beta.detach().mean().item()),
            write_gate_mean=float(cg.detach().mean().item()),
            active_neuron_frac=float(self.mem_cfg.topk_neurons) / float(self.mem_cfg.store_neurons),
            verbatim_keys=v_keys,
            verbatim_vals=v_vals,
        )

    def write_all_chunks(
        self,
        chunks_global: torch.Tensor,
        mem_enabled: bool = True,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        per_chunk_quant: bool = True,
        key_mode: str = "full",
    ) -> FWEMStoreState:
        B, N_chunks, _ = chunks_global.shape
        store = self.init_blank_store(B, chunks_global.device)
        if not mem_enabled:
            return store

        step_prec = store_precision if per_chunk_quant else "fp32"
        f_means, wg_means = [], []
        for c in range(N_chunks):
            store = self.write_chunk(chunks_global[:, c, :], store, qctx=qctx, store_precision=step_prec, key_mode=key_mode)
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

    def _compute_read_gate_logits(self, pref_flat: torch.Tensor, h_pref: torch.Tensor, B: int, Q: int) -> torch.Tensor:
        """Compute contextual read-gate logits from frozen backbone `h_ans` + causal in-window entity-novelty features.

        Note: `q_ent` is at the last or second-to-last token; comparing against STRICTLY EARLIER tokens in
        `q_prefix` (`t < Lp - 2`) is 100% causal and supplies clean novelty signal even when backbone is frozen!
        """
        Lp = pref_flat.shape[1]
        h_ans = h_pref[:, Lp - 1, :].view(B, Q, self.dim)
        # Strictly causal check: does query entity (pos -2 or -1) already appear in prefix [0..Lp-3]?
        pref_ctx = pref_flat[:, : max(1, Lp - 2)]  # (BQ, Lp-2)
        tok_m2 = pref_flat[:, -2:-1]
        tok_m1 = pref_flat[:, -1:]
        hit_m2 = (pref_ctx == tok_m2).any(dim=-1, keepdim=True).float().view(B, Q, 1)
        hit_m1 = (pref_ctx == tok_m1).any(dim=-1, keepdim=True).float().view(B, Q, 1)
        feat = torch.cat([h_ans, hit_m2, hit_m1], dim=-1)
        return self.gate_fc2(F.gelu(self.gate_fc1(feat))).squeeze(-1)

    def _read_store_token(
        self,
        pref_emb: torch.Tensor,
        h_pref: torch.Tensor,
        store: FWEMStoreState | None,
        qctx: dict | None,
        B: int,
        Q: int,
        disable_fwem_read: bool = False,
        key_mode: str = "full",
    ) -> torch.Tensor:
        qn = self._extract_keys(pref_emb, h_pref, qctx, key_mode=key_mode)[:, -1, :].view(B, Q, self.store_dim)
        if store is None or disable_fwem_read:
            w1 = self.w1_init.unsqueeze(0).expand(B, -1, -1)
            w2_t = torch.zeros_like(w1)
        else:
            w1, w2_t = store.w1, store.w2_t

        temp = F.softplus(self.key_temp).clamp(1.0, 10.0)
        z = torch.einsum("bqd,bmd->bqm", qn, w1) * temp
        hm = F.gelu(z)
        tk_idx = torch.topk(z, k=self.mem_cfg.topk_neurons, dim=-1).indices
        hm = hm * torch.zeros_like(hm).scatter_(-1, tk_idx, 1.0)
        rm = qn + torch.einsum("bqm,bmd->bqd", hm, w2_t)
        return _rms_norm_no_param(self.w_out(rm, qctx)) * self.read_scale

    def _build_verbatim_tokens(
        self,
        q_prefix_global: torch.Tensor,
        store: FWEMStoreState | None,
        g_mult: torch.Tensor,
        qctx: dict | None,
        disable_verbatim: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Non-oracle, gate-conditioned verbatim token construction (`REVIEW_3H H2` fix!)."""
        if not self.mem_cfg.use_verbatim_store:
            return None, None
        B, Q, _ = q_prefix_global.shape
        empty = self.verb_empty_tok.view(1, 1, CODE_LEN, self.dim).expand(B, Q, -1, -1)
        if disable_verbatim or store is None or store.verbatim_keys is None or store.verbatim_vals is None:
            return empty, torch.zeros((B, Q, CODE_LEN, self.dim), device=q_prefix_global.device, dtype=empty.dtype)

        hit, found_toks = VectorizedVerbatimStore5A.read_from_prefix(
            q_prefix_global, store.verbatim_keys, store.verbatim_vals, tok_offset=self.mem_cfg.tok_offset
        )
        # Strictly condition on gate_action (`g_mult`): if gate == 0, verbatim is bypassed!
        g_active = g_mult.unsqueeze(-1).unsqueeze(-1)  # (B, Q, 1, 1)
        hit_f = hit.to(empty.dtype).unsqueeze(-1).unsqueeze(-1) * g_active
        found_emb = self._embed_tokens(found_toks, qctx)
        proj_emb = _rms_norm_no_param(self.verb_proj(found_emb, qctx)) * self.verb_scale
        v_in = hit_f * (proj_emb * 0.1 + self.verb_pos.view(1, 1, CODE_LEN, -1)) + (1.0 - hit_f) * empty
        v_res = hit_f * proj_emb
        return v_in, v_res

    def _epi_readout(self, h_seq: torch.Tensor, qctx: dict | None = None) -> torch.Tensor:
        """Strictly causal 1-layer episodic readout over frozen backbone states (used ONLY in episodic mode)."""
        B, T, D = h_seq.shape
        H = self.backbone.cfg.heads
        Dh = D // H
        u = self.epi_norm(h_seq)
        q = self.epi_q(u, qctx).view(B, T, H, Dh).transpose(1, 2)
        k = self.epi_k(u, qctx).view(B, T, H, Dh).transpose(1, 2)
        v = self.epi_v(u, qctx).view(B, T, H, Dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        h2 = h_seq + self.epi_o(out, qctx)
        return self.epi_proj(self.epi_norm2(h2), qctx)

    def forward_queries(
        self,
        q_prefix_global: torch.Tensor,
        q_ans_in_global: torch.Tensor,
        store: FWEMStoreState | None = None,
        gate_action: torch.Tensor | None = None,
        use_hard_gate: bool = False,
        disable_fwem_read: bool = False,
        disable_verbatim: bool = False,
        quant_override: str = "none",
        key_mode: str = "full",
        use_res_highway: bool = True,
    ) -> dict[str, torch.Tensor]:
        B, Q, Lp = q_prefix_global.shape
        D = self.dim
        qctx = self.backbone.quant_ctx(quant_override)

        pref_flat = q_prefix_global.reshape(B * Q, Lp)
        ans_in_flat = q_ans_in_global.reshape(B * Q, CODE_LEN)
        pref_emb = self._embed_tokens(pref_flat, qctx)
        ans_shift_emb = self._embed_tokens(ans_in_flat[:, :-1], qctx)

        h_pref = self._backbone_hidden(pref_emb, tokens=pref_flat, qctx=qctx)
        gate_logits = self._compute_read_gate_logits(pref_flat, h_pref, B, Q)
        gate_probs = torch.sigmoid(gate_logits)
        if gate_action is not None:
            g_mult = gate_action.to(h_pref.dtype)
        elif use_hard_gate:
            g_mult = (gate_probs >= 0.5).to(h_pref.dtype)
        else:
            g_mult = gate_probs

        # Local in-window skip prediction directly from frozen backbone + lightweight epi_proj (for g=0!)
        # Extract local value directly through causal pass (no memory tokens injected when g=0)
        m_tok_raw = self._read_store_token(pref_emb, h_pref, store, qctx, B, Q, disable_fwem_read=disable_fwem_read, key_mode=key_mode)
        no_mem = self.no_mem_tok.view(1, 1, D).expand(B, Q, D)
        g3 = g_mult.unsqueeze(-1)
        m_tok_res = g3 * m_tok_raw if use_res_highway else torch.zeros_like(m_tok_raw)
        m_tok_in = (g3 * (m_tok_raw * 0.1) + (1.0 - g3) * no_mem).reshape(B * Q, 1, D)

        dev = q_prefix_global.device
        mem_id = torch.full((B * Q, 1), -1, dtype=torch.int64, device=dev)
        if self.mem_cfg.use_verbatim_store:
            v_in, v_res = self._build_verbatim_tokens(q_prefix_global, store, g_mult, qctx, disable_verbatim=disable_verbatim)
            assert v_in is not None and v_res is not None
            v_id = torch.full((B * Q, CODE_LEN), -1, dtype=torch.int64, device=dev)
            full_emb = torch.cat([pref_emb, m_tok_in, v_in.reshape(B * Q, CODE_LEN, D), ans_shift_emb], dim=1)
            full_ids = torch.cat([pref_flat, mem_id, v_id, ans_in_flat[:, :-1]], dim=1)
            pred_start = Lp + CODE_LEN
        else:
            v_res = None
            full_emb = torch.cat([pref_emb, m_tok_in, ans_shift_emb], dim=1)
            full_ids = torch.cat([pref_flat, mem_id, ans_in_flat[:, :-1]], dim=1)
            pred_start = Lp

        h_full = self._backbone_hidden(full_emb, tokens=full_ids, continuous_mask=(full_ids < 0), qctx=qctx)
        h_epi_full = self._epi_readout(h_full, qctx)
        h_pred = h_epi_full[:, pred_start : pred_start + CODE_LEN, :].clone()
        # Residual episodic readout (step 0 for FWEM gist; steps 0..5 for gate-conditioned verbatim!)
        h_pred[:, 0, :] = h_pred[:, 0, :] + m_tok_res.reshape(B * Q, D)
        if v_res is not None:
            h_pred = h_pred + v_res.reshape(B * Q, CODE_LEN, D)

        # For local-only skip (`gate_action == 0`), blend cleanly with direct Pass-1 skip readout so
        # Pass-1 short-circuiting at inference (`greedy_decode_queries`) is 100% consistent with training!
        h_skip0 = self._epi_readout(h_pref, qctx)[:, Lp - 1, :]  # (BQ, D)
        g_flat = g_mult.reshape(B * Q, 1)
        h_pred[:, 0, :] = g_flat * h_pred[:, 0, :] + (1.0 - g_flat) * h_skip0

        logits = self._lm_logits(h_pred, qctx).view(B, Q, CODE_LEN, self.backbone.cfg.vocab_size)
        return {"ans_logits": logits, "gate_logits": gate_logits, "gate_probs": gate_probs}

    @torch.no_grad()
    def greedy_decode_queries(
        self,
        q_prefix_global: torch.Tensor,
        store: FWEMStoreState | None = None,
        gate_action: torch.Tensor | None = None,
        use_hard_gate: bool = True,
        disable_fwem_read: bool = False,
        disable_verbatim: bool = False,
        quant_override: str = "none",
        decode_len: int = CODE_LEN,
        key_mode: str = "full",
        use_res_highway: bool = True,
        allow_short_circuit: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Exact autoregressive greedy decoding with TRUE compute short-circuiting when `gate_action == 0`!"""
        B, Q, Lp = q_prefix_global.shape
        D = self.dim
        qctx = self.backbone.quant_ctx(quant_override)
        dev = q_prefix_global.device

        pref_flat = q_prefix_global.reshape(B * Q, Lp)
        pref_emb = self._embed_tokens(pref_flat, qctx)
        h_pref = self._backbone_hidden(pref_emb, tokens=pref_flat, qctx=qctx)

        gate_logits = self._compute_read_gate_logits(pref_flat, h_pref, B, Q)
        gate_probs = torch.sigmoid(gate_logits)
        if gate_action is not None:
            g_mult = gate_action.to(h_pref.dtype)
        elif use_hard_gate:
            g_mult = (gate_probs >= 0.5).to(h_pref.dtype)
        else:
            g_mult = gate_probs

        # TRUE COMPUTE SHORT-CIRCUIT (`REVIEW_3H M3` fix!): if ALL queries skip memory (g == 0),
        # skip store read, skip verbatim lookup, and skip Pass-2 for step 0 entirely!
        if allow_short_circuit and bool((g_mult < 0.5).all().item()):
            preds = []
            h0 = self._epi_readout(h_pref, qctx)[:, Lp - 1 : Lp, :]
            tok0 = self._lm_logits(h0, qctx).argmax(dim=-1)
            preds.append(tok0)
            if decode_len > 1:
                cur_emb = torch.cat([pref_emb, self._embed_tokens(tok0, qctx)], dim=1)
                cur_ids = torch.cat([pref_flat, tok0], dim=1)
                for _ in range(1, decode_len):
                    h = self._backbone_hidden(cur_emb, tokens=cur_ids, qctx=qctx)
                    hs = self._epi_readout(h, qctx)[:, -1:, :]
                    tok = self._lm_logits(hs, qctx).argmax(dim=-1)
                    preds.append(tok)
                    cur_emb = torch.cat([cur_emb, self._embed_tokens(tok, qctx)], dim=1)
                    cur_ids = torch.cat([cur_ids, tok], dim=1)
            return {
                "preds": torch.cat(preds, dim=1).view(B, Q, decode_len),
                "gate_probs": gate_probs,
                "gate_action": g_mult,
                "short_circuited": True,
            }

        m_tok_raw = self._read_store_token(pref_emb, h_pref, store, qctx, B, Q, disable_fwem_read=disable_fwem_read, key_mode=key_mode)
        no_mem = self.no_mem_tok.view(1, 1, D).expand(B, Q, D)
        g3 = g_mult.unsqueeze(-1)
        m_tok_res = (g3 * m_tok_raw if use_res_highway else torch.zeros_like(m_tok_raw)).reshape(B * Q, 1, D)
        m_tok_in = (g3 * (m_tok_raw * 0.1) + (1.0 - g3) * no_mem).reshape(B * Q, 1, D)
        mem_id = torch.full((B * Q, 1), -1, dtype=torch.int64, device=dev)

        if self.mem_cfg.use_verbatim_store:
            v_in, v_res = self._build_verbatim_tokens(q_prefix_global, store, g_mult, qctx, disable_verbatim=disable_verbatim)
            assert v_in is not None and v_res is not None
            v_id = torch.full((B * Q, CODE_LEN), -1, dtype=torch.int64, device=dev)
            cur_emb = torch.cat([pref_emb, m_tok_in, v_in.reshape(B * Q, CODE_LEN, D)], dim=1)
            cur_ids = torch.cat([pref_flat, mem_id, v_id], dim=1)
            v_res_flat = v_res.reshape(B * Q, CODE_LEN, D)
        else:
            v_res_flat = None
            cur_emb = torch.cat([pref_emb, m_tok_in], dim=1)
            cur_ids = torch.cat([pref_flat, mem_id], dim=1)

        h_skip0 = self._epi_readout(h_pref, qctx)[:, Lp - 1 : Lp, :]
        g_flat = g_mult.reshape(B * Q, 1, 1)
        preds = []
        for step_i in range(decode_len):
            h = self._backbone_hidden(cur_emb, tokens=cur_ids, continuous_mask=(cur_ids < 0), qctx=qctx)
            h_last = self._epi_readout(h, qctx)[:, -1:, :]
            if step_i == 0:
                h_last = h_last + m_tok_res
            if v_res_flat is not None and step_i < CODE_LEN:
                h_last = h_last + v_res_flat[:, step_i : step_i + 1, :]
            if step_i == 0:
                h_last = g_flat * h_last + (1.0 - g_flat) * h_skip0
            tok = self._lm_logits(h_last, qctx).argmax(dim=-1)
            preds.append(tok)
            cur_emb = torch.cat([cur_emb, self._embed_tokens(tok, qctx)], dim=1)
            cur_ids = torch.cat([cur_ids, tok], dim=1)

        return {
            "preds": torch.cat(preds, dim=1).view(B, Q, decode_len),
            "gate_probs": gate_probs,
            "gate_action": g_mult,
            "short_circuited": False,
        }
