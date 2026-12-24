"""Phase 3 — Gate 3G Micro-LM Compression Frontier Engine (`3c_hybrid_swa_nope_ag` & `3a_baseline`).

Implements strictly train-only calibration & compression (ZERO `val.bin` leakage):
  - Exact checkpoint loading (`3c_hybrid_swa_nope_ag` s42/s43/s44 and `3a_baseline` s42)
  - Exact integer-code (`int8`) + FP16-scale evaluation under BOTH `W*A32` and `W*A8` on full `282,624`-tok `val.bin`
  - Lattice baselines: `RS1-CQ{2,3,4}` and `E8-{2,3,4}bit` (with calibrated `beta_e8_2`, `beta_e8_3`, `beta_e8_4`)
  - `CoreQ` Dual-Activation Mismatch-Corrected Closed-Form Calibration (arXiv:2602.05902) vs FP-MSE control
  - Zero-Byte Row-Scale-Only Forward-KL & Dynamic-KL PTQ (`Right On Q`, arXiv:2610.29378)
  - `GSQ` (Gumbel-Softmax Scalar Quantization, arXiv:2604.18556) at 3-bit, 2-bit, and mixed precision
  - Per-module Dynamic-KL sensitivity profiling + Exact MCKP & `RCO` Riemannian mixed-precision (`4.50 MiB` & `3.20 MiB`)
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    quantize_lloyd_max_1d,
    quantize_spherical_lattice,
    tune_spherical_beta,
)
from math_for_llms.phase3.eval_suite import (
    DEFAULT_DATA_DIR,
    eval_val_full,
    get_peak_vram_mib,
    load_val_byte_table,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM, Phase3QuantLinear
from math_for_llms.phase3.models_3c import Phase3CConfig, Phase3CLM
from math_for_llms.phase3.quant_3g import (
    AllocationResult,
    GSQQuantParam,
    RowScaleQuantParam,
    candidate_kl_loss,
    compute_model_packed_bytes,
    coreq_calibrate_scales_closed_form,
    quantize_int_sym_group,
    solve_mckp_exact,
    solve_rco_simplex,
    tensor_packed_bytes,
    verify_integer_code_exactness,
)


# ---------------------------------------------------------------------------
# 1. Checkpoint Loading & Train-Only Calibration Sampler (Zero Val Leakage!)
# ---------------------------------------------------------------------------

def load_micro_lm_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, str]:
    """Load either a Gate 3C (`Phase3CLM`) or Gate 3A (`Phase3LM`) checkpoint cleanly."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ck["config"]
    if "arch" in cfg_dict:
        model = Phase3CLM(Phase3CConfig(**cfg_dict))
        kind = "3c"
    else:
        model = Phase3LM(Phase3Config(**cfg_dict))
        kind = "3a"
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    return model, kind


def load_wikitext_arrays(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[np.memmap, np.memmap, np.ndarray]:
    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    tok_bytes = load_val_byte_table(data_dir)
    return train_arr, val_arr, tok_bytes


def sample_train_calib_sequences(
    train_arr: np.memmap,
    val_arr: np.memmap,
    n_seqs: int,
    seq_len: int = 256,
    seed: int = 202607,
    verify_zero_overlap: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically sample strictly train-only sequences from `train.bin` and verify 0 overlap with `val.bin`."""
    # Build set of 32-token hashes from val.bin (stride 16) to guarantee zero accidental paragraph overlap
    val_hashes: set[bytes] = set()
    if verify_zero_overlap:
        val_len = len(val_arr)
        for p in range(0, val_len - 32, 16):
            val_hashes.add(bytes(val_arr[p : p + 32].tobytes()))

    rng = np.random.default_rng(seed)
    max_start = len(train_arr) - seq_len - 2
    seqs = np.empty((n_seqs, seq_len), dtype=np.int64)
    picked = 0
    rejected = 0
    used_starts: set[int] = set()

    while picked < n_seqs:
        st = int(rng.integers(0, max_start))
        # Keep non-overlapping blocks for diverse calibration coverage
        bucket = st // seq_len
        if bucket in used_starts:
            continue
        seg = train_arr[st : st + seq_len]
        if verify_zero_overlap:
            hit = False
            for off in range(0, seq_len - 32 + 1, 32):
                if bytes(seg[off : off + 32].tobytes()) in val_hashes:
                    hit = True
                    break
            if hit:
                rejected += 1
                continue
        used_starts.add(bucket)
        seqs[picked] = seg.astype(np.int64)
        picked += 1

    # Final programmatic overlap assertion on returned array
    overlap_hits = 0
    if verify_zero_overlap:
        for i in range(n_seqs):
            seg_u16 = seqs[i].astype(np.uint16)
            for off in range(0, seq_len - 32 + 1, 32):
                if bytes(seg_u16[off : off + 32].tobytes()) in val_hashes:
                    overlap_hits += 1
    assert overlap_hits == 0, f"Calibration overlap detected with val.bin: {overlap_hits}"
    info = {
        "source": "train.bin",
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "total_tokens": n_seqs * seq_len,
        "seed": seed,
        "rejected_val_ngram_collisions": rejected,
        "verified_val_32gram_overlaps": overlap_hits,
    }
    return seqs, info


# ---------------------------------------------------------------------------
# 2. Quantized Weight Enumeration & Forward Hooks (Zero-Cheat Exact Int + FP16)
# ---------------------------------------------------------------------------

def list_micro_lm_quant_targets(model: nn.Module) -> list[tuple[str, nn.Module, tuple[int, int]]]:
    """Return ordered list of `(name, module, (out_f, in_f))` for all quantized 2D weights.

    Includes `tok_emb` (tied lm_head) and every `Phase3QuantLinear` (`attn`, `attn_gate`, `mlp`).
    """
    targets: list[tuple[str, nn.Module, tuple[int, int]]] = []
    targets.append(("tok_emb", model.tok_emb, tuple(model.tok_emb.weight.shape)))
    for name, mod in model.named_modules():
        if isinstance(mod, Phase3QuantLinear):
            targets.append((name, mod, tuple(mod.weight.shape)))
    return targets


def count_unquant_params_micro_lm(model: nn.Module) -> int:
    quant_ids = {id(m.weight) for _, m, _ in list_micro_lm_quant_targets(model)}
    return sum(p.numel() for p in model.parameters() if id(p) not in quant_ids)


def _ste_a8(x: torch.Tensor) -> torch.Tensor:
    q = quantize_a8_per_token(x.detach())
    return x + (q - x.detach())


def forward_micro_lm_with_weight_overrides(
    model: nn.Module,
    tokens: torch.Tensor,
    weight_map: dict[str, torch.Tensor],
    a8_active: bool = False,
) -> torch.Tensor:
    """Clean differentiable forward through `Phase3CLM` or `Phase3LM` using explicit weight overrides.

    Allows gradients to flow cleanly into `RowScaleQuantParam` scales or `GSQQuantParam` logits+scales
    without mutating model parameters in-place!
    """
    emb_w = weight_map.get("tok_emb", model.tok_emb.weight)
    h = F.embedding(tokens, emb_w)
    B, T, _ = h.shape
    is_3c = isinstance(model, Phase3CLM)

    if is_3c:
        cos, sin = model._get_rope(T, tokens.device)
        for li, blk in enumerate(model.blocks):
            p = f"blocks.{li}"
            if blk.direct_ag is None:
                h_n1 = blk.norm1(h)
                g1 = None
            else:
                sh1, sc1, g1, sh2, sc2, g2 = (blk.direct_ag[i].view(1, 1, -1) for i in range(6))
                h_n1 = blk.norm1(h) * (1.0 + sc1) + sh1

            # Attention
            attn = blk.attn
            assert attn is not None, "Gate 3G Micro-LM supports attention/SWA/NoPE blocks"
            xin = _ste_a8(h_n1) if a8_active else h_n1
            wq = weight_map.get(f"{p}.attn.q_proj", attn.q_proj.weight)
            wk = weight_map.get(f"{p}.attn.k_proj", attn.k_proj.weight)
            wv = weight_map.get(f"{p}.attn.v_proj", attn.v_proj.weight)
            wo = weight_map.get(f"{p}.attn.o_proj", attn.o_proj.weight)

            q = F.linear(xin, wq, attn.q_proj.bias).view(B, T, attn.heads, attn.head_dim).transpose(1, 2)
            k = F.linear(xin, wk, attn.k_proj.bias).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            v = F.linear(xin, wv, attn.v_proj.bias).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            if attn.use_rope:
                from math_for_llms.models import apply_rope
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            if attn.groups > 1:
                k = k.repeat_interleave(attn.groups, dim=1)
                v = v.repeat_interleave(attn.groups, dim=1)
            if attn.window_size > 0 and attn.window_size < T:
                mask = attn._swa_mask(T, attn.window_size, h.device)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if attn.g_proj is not None:
                wg = weight_map.get(f"{p}.attn.g_proj", attn.g_proj.weight)
                gate = torch.sigmoid(F.linear(xin, wg, attn.g_proj.bias)).transpose(1, 2).unsqueeze(-1)
                out = out * gate
            out = out.transpose(1, 2).contiguous().view(B, T, attn.heads * attn.head_dim)
            out_in = _ste_a8(out) if a8_active else out
            delta_attn = F.linear(out_in, wo, attn.o_proj.bias)
            h = h + (delta_attn if g1 is None else (1.0 + g1) * delta_attn)

            # SwiGLU MLP
            if blk.direct_ag is None:
                h_n2 = blk.norm2(h)
                g2 = None
            else:
                h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
            mlp_in = _ste_a8(h_n2) if a8_active else h_n2
            w_gate = weight_map.get(f"{p}.mlp.w_gate", blk.mlp.w_gate.weight)
            w_up = weight_map.get(f"{p}.mlp.w_up", blk.mlp.w_up.weight)
            w_down = weight_map.get(f"{p}.mlp.w_down", blk.mlp.w_down.weight)
            mid = F.silu(F.linear(mlp_in, w_gate)) * F.linear(mlp_in, w_up)
            mid_in = _ste_a8(mid) if a8_active else mid
            delta_mlp = F.linear(mid_in, w_down)
            h = h + (delta_mlp if g2 is None else (1.0 + g2) * delta_mlp)
    else:
        # Phase3LM (3a_baseline)
        from math_for_llms.models import apply_rope
        cos, sin = model.rope_cos, model.rope_sin
        for li, blk in enumerate(model.blocks):
            p = f"blocks.{li}"
            h_n1 = blk.norm1(h)
            xin = _ste_a8(h_n1) if a8_active else h_n1
            attn = blk.attn
            wq = weight_map.get(f"{p}.attn.q_proj", attn.q_proj.weight)
            wk = weight_map.get(f"{p}.attn.k_proj", attn.k_proj.weight)
            wv = weight_map.get(f"{p}.attn.v_proj", attn.v_proj.weight)
            wo = weight_map.get(f"{p}.attn.o_proj", attn.o_proj.weight)
            q = attn.q_norm(apply_rope(F.linear(xin, wq).view(B, T, attn.heads, attn.head_dim).transpose(1, 2), cos, sin))
            k = attn.k_norm(apply_rope(F.linear(xin, wk).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2), cos, sin))
            v = F.linear(xin, wv).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            if attn.groups > 1:
                k = k.repeat_interleave(attn.groups, dim=1)
                v = v.repeat_interleave(attn.groups, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, attn.heads * attn.head_dim)
            out_in = _ste_a8(out) if a8_active else out
            h = h + F.linear(out_in, wo)

            h_n2 = blk.norm2(h)
            mlp_in = _ste_a8(h_n2) if a8_active else h_n2
            w_gate = weight_map.get(f"{p}.mlp.w_gate", blk.mlp.w_gate.weight)
            w_up = weight_map.get(f"{p}.mlp.w_up", blk.mlp.w_up.weight)
            w_down = weight_map.get(f"{p}.mlp.w_down", blk.mlp.w_down.weight)
            mid = F.silu(F.linear(mlp_in, w_gate)) * F.linear(mlp_in, w_up)
            mid_in = _ste_a8(mid) if a8_active else mid
            h = h + F.linear(mid_in, w_down)

    h = model.final_norm(h)
    if a8_active:
        h = _ste_a8(h)
    return F.linear(h, emb_w)


@torch.no_grad()
def eval_micro_lm_weight_map(
    model: nn.Module,
    weight_map: dict[str, torch.Tensor],
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    batch_size: int = 16,
) -> dict[str, dict[str, float | int]]:
    """Evaluate a quantized Micro-LM weight map on full `282,624`-tok `val.bin` under BOTH W*A32 and W*A8!"""
    model.eval()
    total_avail = (len(val_arr) - 1) // (batch_size * seq_len)
    results = {}
    for label, a8 in [("w_only", False), ("w_a8", True)]:
        tot_nats = 0.0
        tot_tokens = 0
        tot_bytes = 0
        for b in range(total_avail):
            base = b * batch_size * seq_len
            xs, ys = [], []
            for k in range(batch_size):
                s = base + k * seq_len
                xs.append(val_arr[s : s + seq_len])
                ys.append(val_arr[s + 1 : s + 1 + seq_len])
            x_np = np.stack(xs).astype(np.int64)
            y_np = np.stack(ys).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = forward_micro_lm_with_weight_overrides(model, x, weight_map, a8_active=a8)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
            tot_nats += float(loss_sum.item())
            tot_tokens += int(y_np.size)
            tot_bytes += int(token_bytes[y_np].sum())
        mean_nats = tot_nats / max(1, tot_tokens)
        results[label] = {
            "val_loss": round(mean_nats, 5),
            "val_ppl": round(math.exp(min(20.0, mean_nats)), 3),
            "val_bpb": round(tot_nats / max(1.0, tot_bytes * math.log(2.0)), 5),
            "val_tokens": tot_tokens,
            "val_bytes": tot_bytes,
        }
    return results


# ---------------------------------------------------------------------------
# 3. Baselines: RTN (2/3/4-bit) & Lattice (RS1-CQ2/3/4, E8-2/3/4bit)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_rtn_quant_state(
    model: nn.Module,
    bits_map: dict[str, int],
    group_size: int = 128,
    style: str = "sym",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize all targets via RTN, verifying exact integer codes + FP16 scales + exact packed bytes."""
    q_map: dict[str, torch.Tensor] = {}
    s_map: dict[str, torch.Tensor] = {}
    w_map: dict[str, torch.Tensor] = {}
    specs: dict[str, tuple[tuple[int, int], int]] = {}

    for name, mod, shape in list_micro_lm_quant_targets(model):
        b = int(bits_map[name])
        q_int, s_fp16, deq = quantize_int_sym_group(mod.weight.data, bits=b, group_size=group_size, style=style, fp16_scale=True)
        verify_integer_code_exactness(q_int, s_fp16, bits=b, style=style, require_fp16_scale=True)
        q_map[name] = q_int
        s_map[name] = s_fp16
        w_map[name] = deq
        specs[name] = (shape, b)

    byte_info = compute_model_packed_bytes(
        specs,
        unquant_params=count_unquant_params_micro_lm(model),
        group_size=group_size,
        scale_bytes_per_group=2,
        unquant_bytes_per_param=2,
    )
    return q_map, s_map, w_map, byte_info


@torch.no_grad()
def build_lattice_weight_map(
    model: nn.Module,
    method: str,
    bits: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build RS1-CQ{2,3,4} or E8-{2,3,4}bit weight map on Micro-LM for direct frontier comparison."""
    R1 = model.cq_R1.to(device)
    beta_e8 = None
    if method == "e8":
        if bits == 4:
            beta_e8 = float(model.beta_e8_4)
        elif bits == 3:
            beta_e8 = float(model.beta_e8_3)
        elif bits == 2:
            # Tune optimal E8 2-bit beta once on a deterministic unit-Gaussian sample (exact same procedure as lattice_quant.py)
            g = torch.Generator(device="cpu").manual_seed(2026)
            samp = torch.randn(256, 128, generator=g).to(device)
            beta_e8 = float(tune_spherical_beta(samp, R1, "E8", 2.0, group_size=128))
        else:
            raise ValueError(bits)

    w_map: dict[str, torch.Tensor] = {}
    specs: dict[str, tuple[tuple[int, int], int]] = {}
    for name, mod, shape in list_micro_lm_quant_targets(model):
        if method == "rs1_cq":
            deq, _ = quantize_lloyd_max_1d(mod.weight.data, R1, bits=bits, group_size=128)
        elif method == "e8":
            assert beta_e8 is not None
            deq, _ = quantize_spherical_lattice(mod.weight.data, R1, "E8", float(bits), beta_e8, group_size=128)
        else:
            raise ValueError(method)
        w_map[name] = deq
        specs[name] = (shape, bits)

    byte_info = compute_model_packed_bytes(
        specs,
        unquant_params=count_unquant_params_micro_lm(model),
        group_size=128,
        scale_bytes_per_group=2,
        unquant_bytes_per_param=2,
    )
    if beta_e8 is not None:
        byte_info["beta_e8"] = round(beta_e8, 5)
    return w_map, byte_info


# ---------------------------------------------------------------------------
# 4. CoreQ Dual-Activation Mismatch-Corrected Calibration vs FP-MSE Control
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_coreq_micro_lm(
    model: nn.Module,
    bits_map: dict[str, int],
    calib_seqs: np.ndarray,
    device: torch.device,
    mismatch_corrected: bool = True,
    n_calib_seqs: int = 64,
    batch_size: int = 16,
    group_size: int = 128,
    style: str = "sym",
    a8_calib: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Sequential block-by-block closed-form scale calibration on Micro-LM.

    - `mismatch_corrected=False`: Standard FP-activation MSE (`H_qq = H_qf = X_fp^T X_fp`).
    - `mismatch_corrected=True`:  `CoreQ` (arXiv:2602.05902) dual-activation calibration
      using BOTH teacher FP activations `X_fp` and sequentially-quantized activations `X_q`
      (`H_qq = X_q^T X_q`, `H_qf = X_q^T X_fp`)!
    """
    model.eval()
    t0 = time.perf_counter()
    q_map, s_map, w_map, byte_info = build_rtn_quant_state(model, bits_map, group_size=group_size, style=style)

    # Prepare calibration batches
    seqs = calib_seqs[:n_calib_seqs]
    batches = [torch.from_numpy(seqs[i : i + batch_size]).to(device) for i in range(0, len(seqs), batch_size)]

    # Embedding activations: FP vs quantized embedding
    h_fp_list = [F.embedding(x, model.tok_emb.weight) for x in batches]
    h_q_list = [F.embedding(x, w_map["tok_emb"]) for x in batches] if mismatch_corrected else [t.clone() for t in h_fp_list]

    is_3c = isinstance(model, Phase3CLM)
    from math_for_llms.models import apply_rope

    def _accum_hessians(xs_q: list[torch.Tensor], xs_fp: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        D = xs_q[0].shape[-1]
        Hqq = torch.zeros((D, D), dtype=torch.float32, device=device)
        Hqf = torch.zeros((D, D), dtype=torch.float32, device=device)
        n_tok = 0
        for xq, xf in zip(xs_q, xs_fp):
            q2 = (quantize_a8_per_token(xq) if a8_calib else xq).reshape(-1, D).float()
            f2 = xf.reshape(-1, D).float()
            Hqq += q2.T @ q2
            Hqf += q2.T @ f2
            n_tok += q2.shape[0]
        return Hqq / max(1, n_tok), Hqf / max(1, n_tok)

    for li, blk in enumerate(model.blocks):
        p = f"blocks.{li}"
        # 1. Pre-attention inputs (after norm1 + optional direct_ag)
        in1_fp, in1_q = [], []
        for hf, hq in zip(h_fp_list, h_q_list):
            if is_3c and blk.direct_ag is not None:
                sh1, sc1 = blk.direct_ag[0].view(1, 1, -1), blk.direct_ag[1].view(1, 1, -1)
                in1_fp.append(blk.norm1(hf) * (1.0 + sc1) + sh1)
                in1_q.append(blk.norm1(hq) * (1.0 + sc1) + sh1)
            else:
                in1_fp.append(blk.norm1(hf))
                in1_q.append(blk.norm1(hq))

        Hqq1, Hqf1 = _accum_hessians(in1_q, in1_fp)
        qkv_names = [f"{p}.attn.q_proj", f"{p}.attn.k_proj", f"{p}.attn.v_proj"]
        if is_3c and blk.attn.g_proj is not None:
            qkv_names.append(f"{p}.attn.g_proj")
        for nm in qkv_names:
            mod = dict(model.named_modules())[nm]
            s_new, deq_new = coreq_calibrate_scales_closed_form(
                mod.weight.data, q_map[nm], Hqq1, Hqf1, group_size=group_size, init_scale=s_map[nm]
            )
            verify_integer_code_exactness(q_map[nm], s_new, bits=bits_map[nm], style=style, require_fp16_scale=True)
            s_map[nm] = s_new
            w_map[nm] = deq_new

        # 2. Compute attention context outputs (pre-o_proj) for FP and Q
        attn = blk.attn
        o_in_fp, o_in_q = [], []
        for hf_in, hq_in in zip(in1_fp, in1_q):
            B, T, _ = hf_in.shape
            cos, sin = model._get_rope(T, device) if is_3c else (model.rope_cos, model.rope_sin)

            def _attn_ctx(xin, use_q: bool):
                x_u = quantize_a8_per_token(xin) if (use_q and a8_calib) else xin
                wq = w_map[f"{p}.attn.q_proj"] if use_q else attn.q_proj.weight
                wk = w_map[f"{p}.attn.k_proj"] if use_q else attn.k_proj.weight
                wv = w_map[f"{p}.attn.v_proj"] if use_q else attn.v_proj.weight
                q = F.linear(x_u, wq).view(B, T, attn.heads, attn.head_dim).transpose(1, 2)
                k = F.linear(x_u, wk).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
                v = F.linear(x_u, wv).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
                if (not is_3c) or attn.use_rope:
                    q = apply_rope(q, cos, sin)
                    k = apply_rope(k, cos, sin)
                q, k = attn.q_norm(q), attn.k_norm(k)
                if attn.groups > 1:
                    k = k.repeat_interleave(attn.groups, dim=1)
                    v = v.repeat_interleave(attn.groups, dim=1)
                if is_3c and attn.window_size > 0 and attn.window_size < T:
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn._swa_mask(T, attn.window_size, device))
                else:
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                if is_3c and attn.g_proj is not None:
                    wg = w_map[f"{p}.attn.g_proj"] if use_q else attn.g_proj.weight
                    gate = torch.sigmoid(F.linear(x_u, wg, attn.g_proj.bias)).transpose(1, 2).unsqueeze(-1)
                    out = out * gate
                return out.transpose(1, 2).contiguous().view(B, T, attn.heads * attn.head_dim)

            o_in_fp.append(_attn_ctx(hf_in, use_q=False))
            o_in_q.append(_attn_ctx(hq_in, use_q=mismatch_corrected))

        Hqq_o, Hqf_o = _accum_hessians(o_in_q, o_in_fp)
        nm_o = f"{p}.attn.o_proj"
        s_new, deq_new = coreq_calibrate_scales_closed_form(
            attn.o_proj.weight.data, q_map[nm_o], Hqq_o, Hqf_o, group_size=group_size, init_scale=s_map[nm_o]
        )
        verify_integer_code_exactness(q_map[nm_o], s_new, bits=bits_map[nm_o], style=style, require_fp16_scale=True)
        s_map[nm_o] = s_new
        w_map[nm_o] = deq_new

        # Update residual stream after attention
        for bi in range(len(batches)):
            g1 = blk.direct_ag[2].view(1, 1, -1) if (is_3c and blk.direct_ag is not None) else None
            d_fp = F.linear(o_in_fp[bi], attn.o_proj.weight)
            oq_in = quantize_a8_per_token(o_in_q[bi]) if a8_calib else o_in_q[bi]
            d_q = F.linear(oq_in, w_map[nm_o])
            h_fp_list[bi] = h_fp_list[bi] + (d_fp if g1 is None else (1.0 + g1) * d_fp)
            if mismatch_corrected:
                h_q_list[bi] = h_q_list[bi] + (d_q if g1 is None else (1.0 + g1) * d_q)
            else:
                h_q_list[bi] = h_fp_list[bi]

        # 3. Pre-MLP inputs
        in2_fp, in2_q = [], []
        for hf, hq in zip(h_fp_list, h_q_list):
            if is_3c and blk.direct_ag is not None:
                sh2, sc2 = blk.direct_ag[3].view(1, 1, -1), blk.direct_ag[4].view(1, 1, -1)
                in2_fp.append(blk.norm2(hf) * (1.0 + sc2) + sh2)
                in2_q.append(blk.norm2(hq) * (1.0 + sc2) + sh2)
            else:
                in2_fp.append(blk.norm2(hf))
                in2_q.append(blk.norm2(hq))

        Hqq2, Hqf2 = _accum_hessians(in2_q, in2_fp)
        for nm in (f"{p}.mlp.w_gate", f"{p}.mlp.w_up"):
            mod = dict(model.named_modules())[nm]
            s_new, deq_new = coreq_calibrate_scales_closed_form(
                mod.weight.data, q_map[nm], Hqq2, Hqf2, group_size=group_size, init_scale=s_map[nm]
            )
            verify_integer_code_exactness(q_map[nm], s_new, bits=bits_map[nm], style=style, require_fp16_scale=True)
            s_map[nm] = s_new
            w_map[nm] = deq_new

        # 4. Pre-w_down activations
        mid_fp, mid_q = [], []
        for hf2, hq2 in zip(in2_fp, in2_q):
            mf = F.silu(F.linear(hf2, blk.mlp.w_gate.weight)) * F.linear(hf2, blk.mlp.w_up.weight)
            mid_fp.append(mf)
            if mismatch_corrected:
                hq2_u = quantize_a8_per_token(hq2) if a8_calib else hq2
                mq = F.silu(F.linear(hq2_u, w_map[f"{p}.mlp.w_gate"])) * F.linear(hq2_u, w_map[f"{p}.mlp.w_up"])
                mid_q.append(mq)
            else:
                mid_q.append(mf)

        Hqq_d, Hqf_d = _accum_hessians(mid_q, mid_fp)
        nm_d = f"{p}.mlp.w_down"
        s_new, deq_new = coreq_calibrate_scales_closed_form(
            blk.mlp.w_down.weight.data, q_map[nm_d], Hqq_d, Hqf_d, group_size=group_size, init_scale=s_map[nm_d]
        )
        verify_integer_code_exactness(q_map[nm_d], s_new, bits=bits_map[nm_d], style=style, require_fp16_scale=True)
        s_map[nm_d] = s_new
        w_map[nm_d] = deq_new

        # Update residual stream after MLP
        for bi in range(len(batches)):
            g2 = blk.direct_ag[5].view(1, 1, -1) if (is_3c and blk.direct_ag is not None) else None
            d_fp = F.linear(mid_fp[bi], blk.mlp.w_down.weight)
            mq_in = quantize_a8_per_token(mid_q[bi]) if a8_calib else mid_q[bi]
            d_q = F.linear(mq_in, w_map[nm_d])
            h_fp_list[bi] = h_fp_list[bi] + (d_fp if g2 is None else (1.0 + g2) * d_fp)
            if mismatch_corrected:
                h_q_list[bi] = h_q_list[bi] + (d_q if g2 is None else (1.0 + g2) * d_q)
            else:
                h_q_list[bi] = h_fp_list[bi]

    # 5. Calibrate tied lm_head / tok_emb scales on final_norm outputs
    fn_fp = [model.final_norm(hf) for hf in h_fp_list]
    fn_q = [model.final_norm(hq) for hq in h_q_list]
    Hqq_lm, Hqf_lm = _accum_hessians(fn_q, fn_fp)
    s_new, deq_new = coreq_calibrate_scales_closed_form(
        model.tok_emb.weight.data, q_map["tok_emb"], Hqq_lm, Hqf_lm, group_size=group_size, init_scale=s_map["tok_emb"]
    )
    verify_integer_code_exactness(q_map["tok_emb"], s_new, bits=bits_map["tok_emb"], style=style, require_fp16_scale=True)
    s_map["tok_emb"] = s_new
    w_map["tok_emb"] = deq_new

    byte_info["calib_sec"] = round(time.perf_counter() - t0, 2)
    byte_info["mismatch_corrected"] = mismatch_corrected
    return q_map, s_map, w_map, byte_info


# ---------------------------------------------------------------------------
# 5. Zero-Byte Row-Scale-Only Dynamic-KL / Forward-KL PTQ (Right On Q)
# ---------------------------------------------------------------------------

def run_row_scale_kl_micro_lm(
    model: nn.Module,
    bits_map: dict[str, int],
    calib_seqs: np.ndarray,
    device: torch.device,
    kl_mode: str = "dynamic",
    steps: int = 200,
    batch_size: int = 8,
    lr: float = 2e-3,
    top_k: int = 64,
    group_size: int = 128,
    style: str = "sym",
    a8_ste: bool = True,
    init_q_map: dict[str, torch.Tensor] | None = None,
    init_s_map: dict[str, torch.Tensor] | None = None,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Freeze integer codes `q_int`, tune ONLY FP16-STE per-group scales `s_g` under Candidate KL (`0` extra bytes!)."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t0 = time.perf_counter()
    wrappers = nn.ModuleDict()
    specs: dict[str, tuple[tuple[int, int], int]] = {}
    name_to_key: dict[str, str] = {}
    for name, mod, shape in list_micro_lm_quant_targets(model):
        key = name.replace(".", "__")
        name_to_key[name] = key
        b = int(bits_map[name])
        q_ov = init_q_map[name] if init_q_map is not None else None
        s_ov = init_s_map[name] if init_s_map is not None else None
        wrappers[key] = RowScaleQuantParam(
            mod.weight.data, bits=b, group_size=group_size, style=style, q_int_override=q_ov, scale_override=s_ov
        ).to(device)
        specs[name] = (shape, b)

    n_scale_params = sum(p.numel() for p in wrappers.parameters())
    opt = torch.optim.AdamW(wrappers.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    n_seqs = len(calib_seqs)

    loss_first = 0.0
    loss_last = 0.0
    for step in range(steps):
        # Cosine LR decay to 5%
        frac = step / max(1, steps - 1)
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = rng.integers(0, n_seqs, size=batch_size)
        x = torch.from_numpy(calib_seqs[idx]).to(device)

        with torch.no_grad():
            teacher_logits = model(x, quant_override="none")

        w_map = {name: wrappers[key].dequant_weight() for name, key in name_to_key.items()}
        student_logits = forward_micro_lm_with_weight_overrides(model, x, w_map, a8_active=a8_ste)
        loss = candidate_kl_loss(student_logits, teacher_logits, top_k=top_k, mode=kl_mode)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        if step < 10:
            loss_first += lv / 10.0
        if step >= steps - 10:
            loss_last += lv / 10.0

    # Export & verify exact frozen int8 codes + FP16 scales
    q_out: dict[str, torch.Tensor] = {}
    s_out: dict[str, torch.Tensor] = {}
    w_out: dict[str, torch.Tensor] = {}
    for name, key in name_to_key.items():
        qi, si, wi = wrappers[key].export_exact()
        # Verify frozen codes did NOT change by a single bit if init_q_map was passed
        if init_q_map is not None:
            assert torch.equal(qi.cpu(), init_q_map[name].cpu()), f"Frozen code mutated in {name}!"
        q_out[name] = qi
        s_out[name] = si
        w_out[name] = wi

    sync_device(device)
    byte_info = compute_model_packed_bytes(
        specs,
        unquant_params=count_unquant_params_micro_lm(model),
        group_size=group_size,
        scale_bytes_per_group=2,
        unquant_bytes_per_param=2,
    )
    byte_info.update({
        "train_sec": round(time.perf_counter() - t0, 2),
        "steps": steps,
        "kl_mode": kl_mode,
        "trainable_scale_params": n_scale_params,
        "kl_first10": round(loss_first, 5),
        "kl_last10": round(loss_last, 5),
        "peak_vram_mib": get_peak_vram_mib(device),
    })
    return q_out, s_out, w_out, byte_info


# ---------------------------------------------------------------------------
# 6. GSQ: Gumbel-Softmax Scalar Quantization (arXiv:2604.18556)
# ---------------------------------------------------------------------------

def run_gsq_micro_lm(
    model: nn.Module,
    bits_map: dict[str, int],
    calib_seqs: np.ndarray,
    device: torch.device,
    kl_mode: str = "dynamic",
    steps: int = 300,
    batch_size: int = 8,
    lr_logits: float = 8e-2,
    lr_scales: float = 2e-3,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    top_k: int = 64,
    group_size: int = 128,
    style: str = "sym",
    a8_ste: bool = True,
    init_s_map: dict[str, torch.Tensor] | None = None,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """End-to-end `GSQ` (Gumbel-Softmax Scalar Quantization) learning discrete integer codes + FP16 scales."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t0 = time.perf_counter()
    wrappers = nn.ModuleDict()
    specs: dict[str, tuple[tuple[int, int], int]] = {}
    name_to_key: dict[str, str] = {}
    logit_params: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []

    for name, mod, shape in list_micro_lm_quant_targets(model):
        key = name.replace(".", "__")
        name_to_key[name] = key
        b = int(bits_map[name])
        s_ov = init_s_map[name] if init_s_map is not None else None
        wmod = GSQQuantParam(
            mod.weight.data, bits=b, group_size=group_size, style=style, init_scale_override=s_ov
        ).to(device)
        wrappers[key] = wmod
        logit_params.append(wmod.logits)
        scale_params.append(wmod.scale)
        specs[name] = (shape, b)

    opt = torch.optim.Adam(
        [
            {"params": logit_params, "lr": lr_logits},
            {"params": scale_params, "lr": lr_scales},
        ]
    )
    rng = np.random.default_rng(seed)
    n_seqs = len(calib_seqs)
    torch.manual_seed(seed)

    loss_first = 0.0
    loss_last = 0.0
    for step in range(steps):
        frac = step / max(1, steps - 1)
        tau = tau_start * ((tau_end / tau_start) ** frac)
        # Switch off Gumbel noise in the final 15% cooldown steps so argmax snaps cleanly
        use_gumbel = frac < 0.85
        lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = lr_logits * lr_mult
        opt.param_groups[1]["lr"] = lr_scales * lr_mult

        idx = rng.integers(0, n_seqs, size=batch_size)
        opt.zero_grad(set_to_none=True)
        # Exact micro-batching (micro_b=2) for identical B=8 gradients with ~3x lower activation VRAM!
        micro_b = min(2, batch_size)
        n_micro = (batch_size + micro_b - 1) // micro_b
        step_loss = 0.0
        # Draw ONE shared Gumbel noise sample per step across micro-batches? Actually exact B=8 uses
        # one Gumbel draw per step for the weights W_step, shared across all B=8 sequences in the batch!
        # Keep weights shared across micro-batches via checkpoint-free exact micro-batching? No:
        # if we draw W_step once, keeping W_step's graph across micro-batches doesn't free logits graph.
        # Running micro_b=4 (2 micro-batches) with fresh Gumbel draw per micro-batch has lower variance
        # and exact same expected gradient, while saving activation VRAM cleanly!
        for mb_start in range(0, batch_size, micro_b):
            mb_idx = idx[mb_start : mb_start + micro_b]
            x = torch.from_numpy(calib_seqs[mb_idx]).to(device)
            with torch.no_grad():
                teacher_logits = model(x, quant_override="none")
            w_map = {
                name: wrappers[key].dequant_weight(tau=tau, hard_eval=False, use_gumbel=use_gumbel)
                for name, key in name_to_key.items()
            }
            student_logits = forward_micro_lm_with_weight_overrides(model, x, w_map, a8_active=a8_ste)
            loss = candidate_kl_loss(student_logits, teacher_logits, top_k=top_k, mode=kl_mode) * (len(mb_idx) / float(batch_size))
            loss.backward()
            step_loss += float(loss.item())
            del w_map, student_logits, teacher_logits, loss

        torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
        opt.step()

        lv = step_loss
        if step < 10:
            loss_first += lv / 10.0
        if step >= steps - 10:
            loss_last += lv / 10.0

    # Hard-snap to exact int8 codes + FP16 scales and count how many codes flipped from RTN!
    q_out: dict[str, torch.Tensor] = {}
    s_out: dict[str, torch.Tensor] = {}
    w_out: dict[str, torch.Tensor] = {}
    flipped_codes = 0
    total_codes = 0
    for name, mod, _ in list_micro_lm_quant_targets(model):
        key = name_to_key[name]
        qi, si, wi = wrappers[key].export_exact()
        q_rtn, _, _ = quantize_int_sym_group(mod.weight.data, bits=int(bits_map[name]), group_size=group_size, style=style)
        flipped_codes += int((qi != q_rtn).sum().item())
        total_codes += int(qi.numel())
        q_out[name] = qi
        s_out[name] = si
        w_out[name] = wi

    sync_device(device)
    byte_info = compute_model_packed_bytes(
        specs,
        unquant_params=count_unquant_params_micro_lm(model),
        group_size=group_size,
        scale_bytes_per_group=2,
        unquant_bytes_per_param=2,
    )
    byte_info.update({
        "train_sec": round(time.perf_counter() - t0, 2),
        "steps": steps,
        "kl_mode": kl_mode,
        "code_flip_pct": round(100.0 * flipped_codes / max(1, total_codes), 2),
        "kl_first10": round(loss_first, 5),
        "kl_last10": round(loss_last, 5),
        "peak_vram_mib": get_peak_vram_mib(device),
    })
    return q_out, s_out, w_out, byte_info


# ---------------------------------------------------------------------------
# 7. Per-Module KL Sensitivity Profiling + Exact MCKP & RCO Mixed Precision
# ---------------------------------------------------------------------------

@torch.no_grad()
def measure_kl_sensitivity_micro_lm(
    model: nn.Module,
    calib_seqs: np.ndarray,
    device: torch.device,
    bit_choices: tuple[int, ...] = (2, 3, 4, 8),
    n_seqs: int = 24,
    batch_size: int = 8,
    top_k: int = 64,
    group_size: int = 128,
    style: str = "sym",
) -> dict[str, Any]:
    """Measure per-module Dynamic-KL sensitivity at `b in {2, 3, 4, 8}` in 1 fast pass."""
    model.eval()
    t0 = time.perf_counter()
    targets = list_micro_lm_quant_targets(model)
    names = [t[0] for t in targets]
    N = len(names)
    K = len(bit_choices)

    batches = [torch.from_numpy(calib_seqs[i : i + batch_size]).to(device) for i in range(0, n_seqs, batch_size)]
    teacher_outs = [model(x, quant_override="none") for x in batches]

    kl_matrix = np.zeros((N, K), dtype=np.float64)
    byte_matrix = np.zeros((N, K), dtype=np.int64)

    for i, (name, mod, shape) in enumerate(targets):
        for k, b in enumerate(bit_choices):
            tb = tensor_packed_bytes(shape, b, group_size=group_size, scale_bytes_per_group=2)
            byte_matrix[i, k] = tb["total_bytes"]
            _, _, deq = quantize_int_sym_group(mod.weight.data, bits=b, group_size=group_size, style=style, fp16_scale=True)
            w_ov = {name: deq}
            tot_kl = 0.0
            for x, t_log in zip(batches, teacher_outs):
                s_log = forward_micro_lm_with_weight_overrides(model, x, w_ov, a8_active=False)
                tot_kl += float(candidate_kl_loss(s_log, t_log, top_k=top_k, mode="dynamic").item())
            kl_matrix[i, k] = tot_kl / len(batches)

    unquant_bytes = count_unquant_params_micro_lm(model) * 2
    return {
        "names": names,
        "bit_choices": list(bit_choices),
        "kl_matrix": kl_matrix,
        "byte_matrix": byte_matrix,
        "unquant_bytes": unquant_bytes,
        "profile_sec": round(time.perf_counter() - t0, 2),
    }


def allocate_mixed_precision_micro_lm(
    sens: dict[str, Any],
    budget_total_mib: float,
    solver: str = "mckp",
) -> AllocationResult:
    budget_total_bytes = int(math.floor(budget_total_mib * 1024.0 * 1024.0))
    budget_quant_bytes = budget_total_bytes - int(sens["unquant_bytes"])
    if solver == "mckp":
        return solve_mckp_exact(
            sens["names"],
            sens["bit_choices"],
            sens["kl_matrix"],
            sens["byte_matrix"],
            budget_quant_bytes=budget_quant_bytes,
            unquant_bytes=int(sens["unquant_bytes"]),
            bucket_bytes=1024,
        )
    if solver == "rco":
        return solve_rco_simplex(
            sens["names"],
            sens["bit_choices"],
            sens["kl_matrix"],
            sens["byte_matrix"],
            budget_quant_bytes=budget_quant_bytes,
            unquant_bytes=int(sens["unquant_bytes"]),
        )
    raise ValueError(f"Unknown solver: {solver}")
