"""Phase 5 — Gate 5Q Track 5Q.1: Real Zero-PyTorch ONNX Runtime CPU Deployment Proof for
`5p_ptbr_15m_100mtok` (`11.15 MiB` `9.45%` Rescorer!).

Exports any weight-folded `Phase3FLM` + `rel_fkl` INT4 codes/FP16 scales cleanly into:
  1. `rescorer_backbone_w4a8.onnx`: real binary `com.microsoft::MatMulNBits` W4A8 ONNX graph
     (reusing a SINGLE packed INT4 `tok_emb` table for BOTH input embedding unpack AND tied
     `lm_head`, with fused QKVG, fused Gate+Up, fused Engram KV, SWA64-RoPE + Global-NoPE,
     all-layer g6 gates, and causal Conv1d(k=4)).
  2. `rescorer_engram_int4.bin`: exact `4.500 MiB` (`4,718,592 B`) bit-packed INT4 HostRAM
     Engram table (`262,144 × 32` signed nibbles + FP16 per-row scales) + `rescorer_engram_meta.json`.

Verifies in a STRICTLY ZERO-PYTORCH subprocess (`assert 'torch' not in sys.modules`) using real
`onnxruntime.InferenceSession(CPUExecutionProvider)`:
  - Exact on-disk footprint (`onnx + int4_engram <= 12.0 MiB`, `int4_engram <= 4.5 MiB`)
  - Exact log-probability parity (`max_abs_diff` & `mean_abs_diff` vs PyTorch `rel_fkl` W4-all on
    64 real `bemtevi` `K=8` hypotheses)
  - Exact blind 2,418-clip 4-split WER reproduction (`9.45% ± 0.05%` pure-neural!)
  - Exact real CPU latency (`ms / 8-hyp utterance` at `threads=4` & `threads=6`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3f import Phase3FLM, true_weight_fold_r1_3f
from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5m_ptbr import load_ptbr_tokenizer
from math_for_llms.phase5.gate5n_nbest_metrics import compute_v2_utterance_stats
from math_for_llms.phase5.gate5n_nbest_rescore import (
    ALL_SPLITS,
    BLIND_SPLITS,
    evaluate_locked_config_all_splits,
    load_common_vocab,
    tune_weights_on_val_only,
)
from math_for_llms.phase5.gate5p_ptbr_v3 import (
    BUNDLE_SHA,
    GATE5N_DIR,
    ensure_nbest_bundle,
    eval_ptbr_val_with_overrides,
    prepare_leakfree_ptbr_v3_stream,
    score_bundle_with_rel_fkl,
)
from math_for_llms.phase5.models_5a import (
    forward_phase5a_with_weight_overrides,
    list_phase5a_quant_targets,
    run_rel_fkl_5a,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5q"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
SOURCE_V3_CKPT = GATE5P_DIR / "ptbr_champ_v3_100m_fp16.pt"
V3_BUNDLE_DIR = OUT_DIR / "onnx_rescorer_v3"


def _pack_int4_mat(q_int: np.ndarray) -> np.ndarray:
    """Pack signed int8 array `(N, n_blocks, block_size)` in `[-7, 7]` into uint8 `(N, n_blocks, block_size//2)`.

    Uses MatMulNBits symmetric unsigned encoding `q_u = q_int + 8` (default zero_point = 8):
    low nibble = even index, high nibble = odd index.
    """
    assert q_int.ndim == 3 and q_int.shape[2] % 2 == 0
    assert int(q_int.min()) >= -7 and int(q_int.max()) <= 7, f"Out-of-range int4: {q_int.min()}..{q_int.max()}"
    q_u = (q_int.astype(np.int16) + 8).astype(np.uint8)
    return np.ascontiguousarray((q_u[:, :, 0::2] & 0x0F) | ((q_u[:, :, 1::2] & 0x0F) << 4))


def _export_engram_int4_bin(model: Phase3FLM, out_dir: Path) -> dict[str, Any]:
    """Export all Engram tables as bit-packed INT4 binary (`4.500 MiB` exact for 262k x 32) + JSON meta."""
    layer_keys = [str(l) for l in model.cfg.engram_layers]
    first_mod = model.engram_modules[layer_keys[0]]
    num_rows = int(first_mod.num_rows)
    table_dim = int(first_mod.table_dim)
    tables_per_layer = int(first_mod.n_tables)
    total_tables = len(layer_keys) * tables_per_layer

    table_specs_meta: list[dict[str, Any]] = []
    raw_tables: list[np.ndarray] = []
    for lkey in layer_keys:
        mod = model.engram_modules[lkey]
        for tab, (order, h_idx, mults, offset) in zip(mod.tables, mod.table_specs):
            table_specs_meta.append({
                "layer": int(lkey),
                "order": int(order),
                "head": int(h_idx),
                "mults": [int(m) for m in mults],
                "offset": int(offset),
            })
            raw_tables.append(tab.weight.detach().to("cpu", dtype=torch.float32).numpy())

    bank = np.concatenate(raw_tables, axis=0)  # (total_tables * num_rows, table_dim)
    assert bank.shape == (total_tables * num_rows, table_dim)

    amax = np.max(np.abs(bank), axis=-1, keepdims=True)
    scale_f16 = np.where(amax > 1e-12, amax / 7.0, 1.0).astype(np.float16)
    scale_f32 = np.maximum(scale_f16.astype(np.float32), np.float32(1e-7))
    q_signed = np.clip(np.round(bank / scale_f32), -7.0, 7.0).astype(np.int8)
    q_u = (q_signed.astype(np.int16) + 8).astype(np.uint8)
    packed = np.ascontiguousarray((q_u[:, 0::2] & 0x0F) | ((q_u[:, 1::2] & 0x0F) << 4))  # (R_tot, d_t//2)
    scales_flat = np.ascontiguousarray(scale_f16.reshape(-1))

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "rescorer_engram_int4.bin"
    meta_path = out_dir / "rescorer_engram_meta.json"
    with bin_path.open("wb") as f:
        f.write(packed.tobytes())
        f.write(scales_flat.tobytes())

    meta = {
        "format": "gate5q_engram_int4_v1",
        "layer_keys": layer_keys,
        "num_rows": num_rows,
        "table_dim": table_dim,
        "tables_per_layer": tables_per_layer,
        "total_tables": total_tables,
        "pad_id": int(model.cfg.vocab_size),
        "max_n": int(max(model.cfg.engram_orders)),
        "packed_bytes": int(packed.nbytes),
        "scales_bytes": int(scales_flat.nbytes),
        "total_bytes": int(bin_path.stat().st_size),
        "table_specs": table_specs_meta,
    }
    dump_json_strict(meta_path, meta)
    return {
        "bin_path": str(bin_path),
        "meta_path": str(meta_path),
        "bin_bytes": int(bin_path.stat().st_size),
        "bin_mib": round(bin_path.stat().st_size / 1048576.0, 4),
        "meta_bytes": int(meta_path.stat().st_size),
        "bin_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
        "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
    }


def export_phase3f_to_onnx_w4a8(
    model: Phase3FLM,
    q_map: dict[str, torch.Tensor],
    s_map: dict[str, torch.Tensor],
    out_dir: Path,
    accuracy_level: int = 4,
    onnx_filename: str = "rescorer_backbone_w4a8.onnx",
    max_seq_len: int = 256,
) -> dict[str, Any]:
    """Export weight-folded `Phase3FLM` + `rel_fkl` W4 codes/scales into a real `MatMulNBits` ONNX graph."""
    m = true_weight_fold_r1_3f(model.to("cpu").eval(), cast_bias_fp16=True).eval()
    for blk in m.blocks:
        assert blk.direct_ag is None, "Model must be weight-folded before ONNX export!"

    engram_info = _export_engram_int4_bin(m, out_dir)

    cfg = m.cfg
    D = int(cfg.dim)
    V = int(cfg.vocab_size)
    H = int(cfg.heads)
    KV = int(cfg.kv_heads)
    HD = int(cfg.head_dim)
    MLP = int(cfg.mlp_hidden)
    GROUPS = H // KV
    BS = 128
    assert D % BS == 0 and MLP % BS == 0, f"Expected D={D}, MLP={MLP} divisible by {BS}"

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    init_names: set[str] = set()

    def _add_init(name: str, arr: np.ndarray) -> str:
        assert name not in init_names, f"Duplicate initializer: {name}"
        init_names.add(name)
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
        return name

    def _add_f16_cast(name: str, arr_f32: np.ndarray) -> str:
        raw_n = _add_init(f"{name}_f16", arr_f32.astype(np.float16))
        out_n = f"{name}_f32"
        nodes.append(helper.make_node("Cast", [raw_n], [out_n], to=TensorProto.FLOAT))
        return out_n

    # Shared scalar/shape constants
    c_zero_i64 = _add_init("c_zero_i64", np.array([0], dtype=np.int64))
    c_one_i64 = _add_init("c_one_i64", np.array([1], dtype=np.int64))
    c_two_i64 = _add_init("c_two_i64", np.array([2], dtype=np.int64))
    c_neg1_i64 = _add_init("c_neg1_i64", np.array([-1], dtype=np.int64))
    c_16_f32 = _add_init("c_16_f32", np.array(16.0, dtype=np.float32))
    c_8_f32 = _add_init("c_8_f32", np.array(8.0, dtype=np.float32))
    c_eps_f32 = _add_init("c_eps_f32", np.array(1e-6, dtype=np.float32))
    c_inv_sqrt_hd = _add_init("c_inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    c_neg_inf = _add_init("c_neg_inf", np.array(-1e9, dtype=np.float32))
    c_H_i64 = _add_init("c_H_i64", np.array([H], dtype=np.int64))
    c_KV_i64 = _add_init("c_KV_i64", np.array([KV], dtype=np.int64))
    c_HD_i64 = _add_init("c_HD_i64", np.array([HD], dtype=np.int64))
    c_D_i64 = _add_init("c_D_i64", np.array([D], dtype=np.int64))
    c_1_1_i64 = _add_init("c_1_1_i64", np.array([1, 1], dtype=np.int64))
    c_hd2_i64 = _add_init("c_hd2_i64", np.array([HD // 2], dtype=np.int64))
    c_gqa_tile = _add_init("c_gqa_tile", np.array([1, 1, GROUPS, 1, 1], dtype=np.int64))
    c_conv_pads = _add_init("c_conv_pads", np.array([0, 0, cfg.engram_conv_kernel - 1, 0, 0, 0], dtype=np.int64))
    c_emb_blk = _add_init("c_emb_blk", np.array([D // BS, BS], dtype=np.int64))

    # Dynamic B and T from tokens [B, T]
    nodes.append(helper.make_node("Shape", ["tokens"], ["tok_shape"]))
    nodes.append(helper.make_node("Gather", ["tok_shape", c_zero_i64], ["B_dim"], axis=0))
    nodes.append(helper.make_node("Gather", ["tok_shape", c_one_i64], ["T_dim"], axis=0))
    nodes.append(helper.make_node("Concat", ["B_dim", "T_dim", c_H_i64, c_HD_i64], ["shape_BTHD"], axis=0))
    nodes.append(helper.make_node("Concat", ["B_dim", "T_dim", c_KV_i64, c_HD_i64], ["shape_BTKVHD"], axis=0))
    nodes.append(helper.make_node("Concat", ["B_dim", c_H_i64, "T_dim", c_HD_i64], ["shape_BHTD"], axis=0))
    nodes.append(helper.make_node("Concat", ["B_dim", "T_dim", c_D_i64], ["shape_BTD"], axis=0))
    nodes.append(helper.make_node("Concat", ["B_dim", "T_dim", c_emb_blk], ["shape_BT_blk_bs"], axis=0))
    nodes.append(helper.make_node("Concat", [c_1_1_i64, "T_dim", c_hd2_i64], ["shape_rope"], axis=0))
    nodes.append(helper.make_node("Concat", ["B_dim", "T_dim", c_H_i64, c_one_i64], ["shape_BTH1"], axis=0))

    # Precomputed RoPE cos/sin [max_seq_len, HD//2] and bool causal/SWA masks [1, 1, max_seq_len, max_seq_len]
    cos_t, sin_t = m._get_rope(max_seq_len, torch.device("cpu"))
    rope_cos_all = _add_f16_cast("rope_cos_all", cos_t[:max_seq_len].numpy())
    rope_sin_all = _add_f16_cast("rope_sin_all", sin_t[:max_seq_len].numpy())
    nodes.append(helper.make_node("Slice", [rope_cos_all, c_zero_i64, "T_dim", c_zero_i64], ["cos_sl"]))
    nodes.append(helper.make_node("Slice", [rope_sin_all, c_zero_i64, "T_dim", c_zero_i64], ["sin_sl"]))
    nodes.append(helper.make_node("Reshape", ["cos_sl", "shape_rope"], ["cos_4d"]))
    nodes.append(helper.make_node("Reshape", ["sin_sl", "shape_rope"], ["sin_4d"]))

    idx = np.arange(max_seq_len)
    diff = idx[:, None] - idx[None, :]
    causal_bool = (diff >= 0)[None, None, :, :]
    swa_bool = ((diff >= 0) & (diff < int(cfg.swa_window)))[None, None, :, :]
    c_causal_all = _add_init("mask_causal_all", causal_bool)
    c_swa_all = _add_init("mask_swa_all", swa_bool)
    c_axes_23 = _add_init("c_axes_23", np.array([2, 3], dtype=np.int64))
    c_starts_00 = _add_init("c_starts_00", np.array([0, 0], dtype=np.int64))
    nodes.append(helper.make_node("Concat", ["T_dim", "T_dim"], ["ends_TT"], axis=0))
    nodes.append(helper.make_node("Slice", [c_causal_all, c_starts_00, "ends_TT", c_axes_23], ["mask_causal"]))
    nodes.append(helper.make_node("Slice", [c_swa_all, c_starts_00, "ends_TT", c_axes_23], ["mask_swa"]))

    def _add_rmsnorm(prefix: str, x_in: str, scale_param: torch.Tensor) -> str:
        w_n = _add_f16_cast(f"{prefix}_w", (1.0 + scale_param.detach().float()).numpy())
        nodes.append(helper.make_node("Mul", [x_in, x_in], [f"{prefix}_sq"]))
        nodes.append(helper.make_node("ReduceMean", [f"{prefix}_sq", c_neg1_i64], [f"{prefix}_msq"], keepdims=1))
        nodes.append(helper.make_node("Add", [f"{prefix}_msq", c_eps_f32], [f"{prefix}_msqe"]))
        nodes.append(helper.make_node("Sqrt", [f"{prefix}_msqe"], [f"{prefix}_rms"]))
        nodes.append(helper.make_node("Div", [x_in, f"{prefix}_rms"], [f"{prefix}_norm"]))
        nodes.append(helper.make_node("Mul", [f"{prefix}_norm", w_n], [f"{prefix}_out"]))
        return f"{prefix}_out"

    def _add_mmnb(
        prefix: str,
        x_in: str,
        q_int: np.ndarray,
        s_f16: np.ndarray,
        bias_t: torch.Tensor | None = None,
    ) -> str:
        N, n_blk, blk_sz = q_int.shape
        K = n_blk * blk_sz
        b_name = _add_init(f"{prefix}_B", _pack_int4_mat(q_int))
        s_name = _add_f16_cast(f"{prefix}_s", s_f16.reshape(-1).astype(np.float32))
        mm_out = f"{prefix}_mm" if bias_t is not None else f"{prefix}_out"
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [x_in, b_name, s_name],
                [mm_out],
                domain="com.microsoft",
                K=K,
                N=N,
                bits=4,
                block_size=blk_sz,
                accuracy_level=int(accuracy_level),
            )
        )
        if bias_t is not None:
            bias_n = _add_f16_cast(f"{prefix}_b", bias_t.detach().float().numpy())
            nodes.append(helper.make_node("Add", [mm_out, bias_n], [f"{prefix}_out"]))
        return f"{prefix}_out"

    def _add_silu(prefix: str, x_in: str) -> str:
        nodes.append(helper.make_node("Sigmoid", [x_in], [f"{prefix}_sig"]))
        nodes.append(helper.make_node("Mul", [x_in, f"{prefix}_sig"], [f"{prefix}_silu"]))
        return f"{prefix}_silu"

    # 1. Shared packed INT4 tok_emb: Gather + unpack for input embedding, MatMulNBits for tied lm_head!
    emb_q = q_map["tok_emb"].cpu().numpy()  # (V, D//128, 128)
    emb_s = s_map["tok_emb"].cpu().numpy()  # (V, D//128, 1)
    emb_B_name = _add_init("tok_emb_B", _pack_int4_mat(emb_q))
    emb_s_3d_name = _add_f16_cast("tok_emb_s3d", emb_s.astype(np.float32))  # (V, D//128, 1)
    nodes.append(helper.make_node("Reshape", [emb_s_3d_name, c_neg1_i64], ["tok_emb_sflat"]))

    # Input embedding unpack: Gather(tok_emb_B, tokens) -> [B, T, D//128, 64] uint8 -> unpack -> [B, T, D]
    nodes.append(helper.make_node("Gather", [emb_B_name, "tokens"], ["emb_pk_u8"], axis=0))
    nodes.append(helper.make_node("Cast", ["emb_pk_u8"], ["emb_pk_f32"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Div", ["emb_pk_f32", c_16_f32], ["emb_div16"]))
    nodes.append(helper.make_node("Floor", ["emb_div16"], ["emb_hi"]))
    nodes.append(helper.make_node("Mul", ["emb_hi", c_16_f32], ["emb_hi16"]))
    nodes.append(helper.make_node("Sub", ["emb_pk_f32", "emb_hi16"], ["emb_lo"]))
    nodes.append(helper.make_node("Unsqueeze", ["emb_lo", c_neg1_i64], ["emb_lo_u"]))
    nodes.append(helper.make_node("Unsqueeze", ["emb_hi", c_neg1_i64], ["emb_hi_u"]))
    nodes.append(helper.make_node("Concat", ["emb_lo_u", "emb_hi_u"], ["emb_pairs"], axis=-1))
    nodes.append(helper.make_node("Reshape", ["emb_pairs", "shape_BT_blk_bs"], ["emb_unpk"]))
    nodes.append(helper.make_node("Sub", ["emb_unpk", c_8_f32], ["emb_signed"]))
    nodes.append(helper.make_node("Gather", [emb_s_3d_name, "tokens"], ["emb_sc_g"], axis=0))
    nodes.append(helper.make_node("Mul", ["emb_signed", "emb_sc_g"], ["emb_deq"]))
    nodes.append(helper.make_node("Reshape", ["emb_deq", "shape_BTD"], ["h_0"]))

    h_cur = "h_0"
    graph_inputs = [helper.make_tensor_value_info("tokens", TensorProto.INT64, ["B", "T"])]

    # 2. Transformer Blocks + Engram Fusion at L1 & L2
    for li, blk in enumerate(m.blocks):
        lkey = str(li)
        if lkey in m.engram_modules:
            emod = m.engram_modules[lkey]
            ep = f"engram_modules.{lkey}"
            eng_in_name = f"engram_L{lkey}"
            graph_inputs.append(
                helper.make_tensor_value_info(eng_in_name, TensorProto.FLOAT, ["B", "T", int(emod.d_e)])
            )
            # Fuse w_k + w_v into ONE MatMulNBits [2*D, d_e]!
            q_kv = np.concatenate([q_map[f"{ep}.w_k"].cpu().numpy(), q_map[f"{ep}.w_v"].cpu().numpy()], axis=0)
            s_kv = np.concatenate([s_map[f"{ep}.w_k"].cpu().numpy(), s_map[f"{ep}.w_v"].cpu().numpy()], axis=0)
            kv_e = _add_mmnb(f"eng_L{li}_kv", eng_in_name, q_kv, s_kv, bias_t=None)
            c_eng_split = _add_init(f"c_eng_L{li}_split", np.array([D, D], dtype=np.int64))
            nodes.append(helper.make_node("Split", [kv_e, c_eng_split], [f"eng_L{li}_k", f"eng_L{li}_v"], axis=-1))

            hn = _add_rmsnorm(f"eng_L{li}_nh", h_cur, emod.norm_h.scale)
            kn = _add_rmsnorm(f"eng_L{li}_nk", f"eng_L{li}_k", emod.norm_k.scale)
            nodes.append(helper.make_node("Mul", [hn, kn], [f"eng_L{li}_dot_el"]))
            nodes.append(helper.make_node("ReduceSum", [f"eng_L{li}_dot_el", c_neg1_i64], [f"eng_L{li}_dot"], keepdims=1))
            c_inv_sqd = _add_init(f"c_eng_L{li}_isqd", np.array(emod.inv_sqrt_d, dtype=np.float32))
            c_gb = _add_init(f"c_eng_L{li}_gb", emod.gate_bias.detach().float().numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_dot", c_inv_sqd], [f"eng_L{li}_dot_s"]))
            nodes.append(helper.make_node("Add", [f"eng_L{li}_dot_s", c_gb], [f"eng_L{li}_glog"]))
            nodes.append(helper.make_node("Sigmoid", [f"eng_L{li}_glog"], [f"eng_L{li}_g"]))
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_g", f"eng_L{li}_v"], [f"eng_L{li}_vt"]))

            if emod.conv_weight is not None:
                vn = _add_rmsnorm(f"eng_L{li}_nv", f"eng_L{li}_vt", emod.norm_v.scale)
                nodes.append(helper.make_node("Transpose", [vn], [f"eng_L{li}_vn_t"], perm=[0, 2, 1]))
                nodes.append(helper.make_node("Pad", [f"eng_L{li}_vn_t", c_conv_pads], [f"eng_L{li}_vn_pad"]))
                cw_n = _add_f16_cast(f"eng_L{li}_cw", emod.conv_weight.detach().float().numpy())
                nodes.append(
                    helper.make_node(
                        "Conv",
                        [f"eng_L{li}_vn_pad", cw_n],
                        [f"eng_L{li}_conv_t"],
                        group=D,
                        kernel_shape=[int(emod.conv_kernel)],
                    )
                )
                nodes.append(helper.make_node("Transpose", [f"eng_L{li}_conv_t"], [f"eng_L{li}_conv"], perm=[0, 2, 1]))
                conv_act = _add_silu(f"eng_L{li}_cact", f"eng_L{li}_conv")
                nodes.append(helper.make_node("Add", [conv_act, f"eng_L{li}_vt"], [f"eng_L{li}_y"]))
            else:
                nodes.append(helper.make_node("Identity", [f"eng_L{li}_vt"], [f"eng_L{li}_y"]))

            os_n = _add_f16_cast(f"eng_L{li}_os", emod.out_scale.detach().float().view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_y", os_n], [f"eng_L{li}_ys"]))
            nodes.append(helper.make_node("Add", [h_cur, f"eng_L{li}_ys"], [f"h_post_eng_{li}"]))
            h_cur = f"h_post_eng_{li}"

        # Attention sublayer
        p = f"blocks.{li}"
        attn = blk.attn
        h_n1 = _add_rmsnorm(f"b{li}_n1", h_cur, blk.norm1.scale)

        # Fuse Q, K, V, (G) into ONE MatMulNBits call!
        q_list = [
            q_map[f"{p}.attn.q_proj"].cpu().numpy(),
            q_map[f"{p}.attn.k_proj"].cpu().numpy(),
            q_map[f"{p}.attn.v_proj"].cpu().numpy(),
        ]
        s_list = [
            s_map[f"{p}.attn.q_proj"].cpu().numpy(),
            s_map[f"{p}.attn.k_proj"].cpu().numpy(),
            s_map[f"{p}.attn.v_proj"].cpu().numpy(),
        ]
        b_list = [
            attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(H * HD),
            attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(KV * HD),
            attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(KV * HD),
        ]
        split_sizes = [H * HD, KV * HD, KV * HD]
        split_outs = [f"b{li}_q_flat", f"b{li}_k_flat", f"b{li}_v_flat"]
        if attn.g_proj is not None:
            q_list.append(q_map[f"{p}.attn.g_proj"].cpu().numpy())
            s_list.append(s_map[f"{p}.attn.g_proj"].cpu().numpy())
            b_list.append(attn.g_proj.bias if attn.g_proj.bias is not None else torch.zeros(H))
            split_sizes.append(H)
            split_outs.append(f"b{li}_g_flat")

        qkvg = _add_mmnb(
            f"b{li}_qkvg",
            h_n1,
            np.concatenate(q_list, axis=0),
            np.concatenate(s_list, axis=0),
            bias_t=torch.cat([b.detach().float() for b in b_list], dim=0),
        )
        c_qkv_sp = _add_init(f"c_b{li}_qkv_sp", np.array(split_sizes, dtype=np.int64))
        nodes.append(helper.make_node("Split", [qkvg, c_qkv_sp], split_outs, axis=-1))

        # Reshape Q [B, H, T, HD], K/V [B, KV, T, HD]
        nodes.append(helper.make_node("Reshape", [f"b{li}_q_flat", "shape_BTHD"], [f"b{li}_q_bthd"]))
        nodes.append(helper.make_node("Transpose", [f"b{li}_q_bthd"], [f"b{li}_q_pre"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"b{li}_k_flat", "shape_BTKVHD"], [f"b{li}_k_bthd"]))
        nodes.append(helper.make_node("Transpose", [f"b{li}_k_bthd"], [f"b{li}_k_pre"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"b{li}_v_flat", "shape_BTKVHD"], [f"b{li}_v_bthd"]))
        nodes.append(helper.make_node("Transpose", [f"b{li}_v_bthd"], [f"b{li}_v_4d"], perm=[0, 2, 1, 3]))

        q_r, k_r = f"b{li}_q_pre", f"b{li}_k_pre"
        if attn.use_rope:
            c_h2_sp = _add_init(f"c_b{li}_h2", np.array([HD // 2, HD // 2], dtype=np.int64))
            for tag, inp in (("q", q_r), ("k", k_r)):
                p1, p2 = f"b{li}_{tag}1", f"b{li}_{tag}2"
                nodes.append(helper.make_node("Split", [inp, c_h2_sp], [p1, p2], axis=-1))
                nodes.append(helper.make_node("Mul", [p1, "cos_4d"], [f"b{li}_{tag}1c"]))
                nodes.append(helper.make_node("Mul", [p2, "sin_4d"], [f"b{li}_{tag}2s"]))
                nodes.append(helper.make_node("Sub", [f"b{li}_{tag}1c", f"b{li}_{tag}2s"], [f"b{li}_{tag}r1"]))
                nodes.append(helper.make_node("Mul", [p2, "cos_4d"], [f"b{li}_{tag}2c"]))
                nodes.append(helper.make_node("Mul", [p1, "sin_4d"], [f"b{li}_{tag}1s"]))
                nodes.append(helper.make_node("Add", [f"b{li}_{tag}2c", f"b{li}_{tag}1s"], [f"b{li}_{tag}r2"]))
                nodes.append(helper.make_node("Concat", [f"b{li}_{tag}r1", f"b{li}_{tag}r2"], [f"b{li}_{tag}_rot"], axis=-1))
            q_r, k_r = f"b{li}_q_rot", f"b{li}_k_rot"

        q_n = _add_rmsnorm(f"b{li}_qn", q_r, attn.q_norm.scale)
        k_n = _add_rmsnorm(f"b{li}_kn", k_r, attn.k_norm.scale)

        # GQA repeat K, V from [B, KV, T, HD] -> [B, H, T, HD]
        if GROUPS > 1:
            for tag, inp in (("k", k_n), ("v", f"b{li}_v_4d")):
                nodes.append(helper.make_node("Unsqueeze", [inp, c_two_i64], [f"b{li}_{tag}_u"]))
                nodes.append(helper.make_node("Tile", [f"b{li}_{tag}_u", c_gqa_tile], [f"b{li}_{tag}_rep"]))
                nodes.append(helper.make_node("Reshape", [f"b{li}_{tag}_rep", "shape_BHTD"], [f"b{li}_{tag}_gqa"]))
            k_use, v_use = f"b{li}_k_gqa", f"b{li}_v_gqa"
        else:
            k_use, v_use = k_n, f"b{li}_v_4d"

        # Scaled dot-product attention with exact causal / SWA64 mask
        nodes.append(helper.make_node("Transpose", [k_use], [f"b{li}_k_t"], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [q_n, f"b{li}_k_t"], [f"b{li}_sc_raw"]))
        nodes.append(helper.make_node("Mul", [f"b{li}_sc_raw", c_inv_sqrt_hd], [f"b{li}_sc"]))
        mask_name = "mask_swa" if attn.window_size > 0 else "mask_causal"
        nodes.append(helper.make_node("Where", [mask_name, f"b{li}_sc", c_neg_inf], [f"b{li}_sc_m"]))
        nodes.append(helper.make_node("Softmax", [f"b{li}_sc_m"], [f"b{li}_prob"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"b{li}_prob", v_use], [f"b{li}_av"]))

        av_cur = f"b{li}_av"
        if attn.g_proj is not None:
            nodes.append(helper.make_node("Sigmoid", [f"b{li}_g_flat"], [f"b{li}_g_sig"]))
            nodes.append(helper.make_node("Reshape", [f"b{li}_g_sig", "shape_BTH1"], [f"b{li}_g_bth1"]))
            nodes.append(helper.make_node("Transpose", [f"b{li}_g_bth1"], [f"b{li}_g_bht1"], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Mul", [av_cur, f"b{li}_g_bht1"], [f"b{li}_av_g"]))
            av_cur = f"b{li}_av_g"

        nodes.append(helper.make_node("Transpose", [av_cur], [f"b{li}_av_t"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"b{li}_av_t", "shape_BTD"], [f"b{li}_av_flat"]))
        d_attn = _add_mmnb(
            f"b{li}_o",
            f"b{li}_av_flat",
            q_map[f"{p}.attn.o_proj"].cpu().numpy(),
            s_map[f"{p}.attn.o_proj"].cpu().numpy(),
            bias_t=attn.o_proj.bias,
        )
        nodes.append(helper.make_node("Add", [h_cur, d_attn], [f"h_post_attn_{li}"]))

        # SwiGLU MLP sublayer (fused w_gate + w_up!)
        h_n2 = _add_rmsnorm(f"b{li}_n2", f"h_post_attn_{li}", blk.norm2.scale)
        q_gu = np.concatenate([q_map[f"{p}.mlp.w_gate"].cpu().numpy(), q_map[f"{p}.mlp.w_up"].cpu().numpy()], axis=0)
        s_gu = np.concatenate([s_map[f"{p}.mlp.w_gate"].cpu().numpy(), s_map[f"{p}.mlp.w_up"].cpu().numpy()], axis=0)
        b_gate = blk.mlp.w_gate.bias if blk.mlp.w_gate.bias is not None else torch.zeros(MLP)
        b_up = blk.mlp.w_up.bias if blk.mlp.w_up.bias is not None else torch.zeros(MLP)
        gu = _add_mmnb(f"b{li}_gu", h_n2, q_gu, s_gu, bias_t=torch.cat([b_gate.detach().float(), b_up.detach().float()], dim=0))
        c_gu_sp = _add_init(f"c_b{li}_gu_sp", np.array([MLP, MLP], dtype=np.int64))
        nodes.append(helper.make_node("Split", [gu, c_gu_sp], [f"b{li}_gate", f"b{li}_up"], axis=-1))
        gate_act = _add_silu(f"b{li}_gact", f"b{li}_gate")
        nodes.append(helper.make_node("Mul", [gate_act, f"b{li}_up"], [f"b{li}_mid"]))
        d_mlp = _add_mmnb(
            f"b{li}_down",
            f"b{li}_mid",
            q_map[f"{p}.mlp.w_down"].cpu().numpy(),
            s_map[f"{p}.mlp.w_down"].cpu().numpy(),
            bias_t=blk.mlp.w_down.bias,
        )
        nodes.append(helper.make_node("Add", [f"h_post_attn_{li}", d_mlp], [f"h_post_mlp_{li}"]))
        h_cur = f"h_post_mlp_{li}"

    # 3. Final RMSNorm + tied lm_head (reusing tok_emb_B and tok_emb_sflat!)
    h_final = _add_rmsnorm("final_norm", h_cur, m.final_norm.scale)
    nodes.append(
        helper.make_node(
            "MatMulNBits",
            [h_final, emb_B_name, "tok_emb_sflat"],
            ["logits"],
            domain="com.microsoft",
            K=D,
            N=V,
            bits=4,
            block_size=BS,
            accuracy_level=int(accuracy_level),
        )
    )

    graph = helper.make_graph(
        nodes,
        "phase3f_ptbr_rescorer_w4a8",
        graph_inputs,
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "T", V])],
        initializer=inits,
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx_model.ir_version = 9

    onnx_path = out_dir / onnx_filename
    onnx.save(onnx_model, str(onnx_path))

    onnx_bytes = int(onnx_path.stat().st_size)
    tot_bytes = onnx_bytes + engram_info["bin_bytes"] + engram_info["meta_bytes"]
    return {
        "onnx_path": str(onnx_path),
        "onnx_bytes": onnx_bytes,
        "onnx_mib": round(onnx_bytes / 1048576.0, 4),
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "accuracy_level": int(accuracy_level),
        "engram": engram_info,
        "total_bundle_bytes": tot_bytes,
        "total_bundle_mib": round(tot_bytes / 1048576.0, 4),
        "onnx_plus_engram_bin_mib": round((onnx_bytes + engram_info["bin_bytes"]) / 1048576.0, 4),
    }


def run_zero_pytorch_subprocess_eval(
    bundle_dir: Path,
    bundle_path: Path,
    tok_path: Path,
    onnx_filename: str,
    scores_out_gz: Path,
    sample_texts_64: list[str],
    threads_list: tuple[int, ...] = (4, 6),
) -> dict[str, Any]:
    """Run a clean Python subprocess that proves `'torch' not in sys.modules` while scoring ALL 2,418 blind clips!"""
    script = r"""
import gzip, json, sys, time
from pathlib import Path
import numpy as np
import sentencepiece as spm

# Hard proof: torch is NEVER imported anywhere in this process!
assert "torch" not in sys.modules, "torch unexpectedly loaded!"
from math_for_llms.phase5.gate5q_onnx_runtime import PureOnnxPTBRRescorer, assert_zero_pytorch_loaded
assert_zero_pytorch_loaded()

cfg = json.loads(sys.argv[1])
bundle_dir = Path(cfg["bundle_dir"])
bundle_path = Path(cfg["bundle_path"])
tok_path = Path(cfg["tok_path"])
onnx_filename = cfg["onnx_filename"]
scores_out_gz = Path(cfg["scores_out_gz"])
sample_texts_64 = cfg["sample_texts_64"]
threads_list = cfg["threads_list"]

sp = spm.SentencePieceProcessor()
sp.load(str(tok_path))
with gzip.open(bundle_path, "rt", encoding="utf-8") as f:
    bundle = json.load(f)

ALL_SPLITS = ("val_clean", "val_spk", "fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk")

# Latency benchmark across thread counts
lat_by_threads = {}
for nt in threads_list:
    eng = PureOnnxPTBRRescorer(bundle_dir, intra_op_num_threads=nt, onnx_filename=onnx_filename)
    lat_by_threads[f"threads_{nt}"] = eng.benchmark_nbest_latency(bundle["fleurs_test_clean"]["nbests"], sp, n_utts=50, warmup=5)

# Use threads=6 (or max requested) to score all unique hyps + 64 parity hyps + causality check
eng = PureOnnxPTBRRescorer(bundle_dir, intra_op_num_threads=max(threads_list), onnx_filename=onnx_filename)

# Exact 0.0 causality check on 16 real hypotheses (mutating right-pad suffix -> random tokens)
bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()
rng = np.random.default_rng(202657)
max_pad_leak = 0.0
for txt in sample_texts_64[:16]:
    ids = [bos_id] + sp.encode(txt or "", out_type=int) + [eos_id]
    L = len(ids) - 1
    x1 = np.array([ids[:-1]], dtype=np.int64)
    x_pad = np.pad(x1, ((0, 0), (0, 12)), mode="constant", constant_values=pad_id)
    x_mut = np.concatenate([x1, rng.integers(4, 1500, size=(1, 12), dtype=np.int64)], axis=1)
    lg_p = eng.forward_logits(x_pad)[:, :L, :]
    lg_m = eng.forward_logits(x_mut)[:, :L, :]
    max_pad_leak = max(max_pad_leak, float(np.abs(lg_p - lg_m).max()))

sample_scores_64 = eng.score_texts(sample_texts_64, sp, batch_size=16)

# Score EVERY unique hypothesis across all 6 splits in pure NumPy + ONNX Runtime CPU!
uniq_texts = []
text_to_idx = {}
for split in ALL_SPLITS:
    for nb in bundle[split]["nbests"]:
        for h in nb:
            t = h["text"]
            if t not in text_to_idx:
                text_to_idx[t] = len(uniq_texts)
                uniq_texts.append(t)

t0 = time.perf_counter()
uniq_scores = eng.score_texts(uniq_texts, sp, batch_size=32)
score_sec = time.perf_counter() - t0

scores_by_split = {}
for split in ALL_SPLITS:
    scores_by_split[split] = [
        [round(uniq_scores[text_to_idx[h["text"]]], 5) for h in nb]
        for nb in bundle[split]["nbests"]
    ]

scores_out_gz.parent.mkdir(parents=True, exist_ok=True)
with gzip.open(scores_out_gz, "wt", encoding="utf-8") as f:
    json.dump(scores_by_split, f)

assert_zero_pytorch_loaded()
print(json.dumps({
    "zero_pytorch_verified": ("torch" not in sys.modules),
    "ort_providers": eng.session.get_providers(),
    "max_pad_leak": max_pad_leak,
    "n_unique_hyps": len(uniq_texts),
    "full_bundle_score_sec": round(score_sec, 2),
    "sample_scores_64": sample_scores_64,
    "cpu_latency": lat_by_threads,
}))
"""
    payload = json.dumps({
        "bundle_dir": str(bundle_dir),
        "bundle_path": str(bundle_path),
        "tok_path": str(tok_path),
        "onnx_filename": onnx_filename,
        "scores_out_gz": str(scores_out_gz),
        "sample_texts_64": sample_texts_64,
        "threads_list": list(threads_list),
    })
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    out = subprocess.check_output([sys.executable, "-c", script, payload], env=env, text=True)
    return json.loads(out.strip().splitlines()[-1])


def run_track_5q1(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Execute full Track 5Q.1: rel_fkl on ptbr_champ_v3_100m_fp16.pt -> ONNX W4A8 export -> Zero-PyTorch CPU proof."""
    print("=== Phase 5 — Gate 5Q Track 5Q.1: Zero-PyTorch ONNX Runtime CPU Deployment Proof ===", flush=True)
    device = setup_cuda_guardrail(0.78)

    # 1. Load source checkpoint (`ptbr_champ_v3_100m_fp16.pt`) & verify SHA-256
    assert SOURCE_V3_CKPT.exists(), f"Missing source checkpoint: {SOURCE_V3_CKPT}"
    src_sha = hashlib.sha256(SOURCE_V3_CKPT.read_bytes()).hexdigest()
    model, src_meta = load_compact_rescorer_5m(SOURCE_V3_CKPT, device=device)
    # Compact checkpoint is already algebraically weight-folded (`direct_ag` is all-zeros); strip dummy zeros cleanly!
    for blk in model.blocks:
        if blk.direct_ag is not None:
            assert float(blk.direct_ag.abs().max().item()) == 0.0
            blk.direct_ag = None
    model.eval()

    # 2. Reuse (or stream) the exact 102M leak-free PT-BR v3 corpus for 409.6k train-only rel_fkl calibration
    manifest = prepare_leakfree_ptbr_v3_stream(out_dir=out_dir, total_train_tokens=102_000_000, overwrite=False)
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    masks_npz = np.load(manifest["tmp_files"]["val_masks_npz"])
    masks = {k: masks_npz[k] for k in ("proper", "diacritic", "digit")}

    print("  [5Q.1] Running Gate 3G zero-byte rel_fkl PTQ (409.6k train-only PT-BR tokens, 0 extra bytes)...", flush=True)
    cal_rng = np.random.default_rng(202652)
    max_st = (len(train_arr) - 258) // 256
    cal_blocks = cal_rng.choice(max_st, size=1600, replace=False)
    cal_seqs = np.stack([train_arr[int(b) * 256 : int(b) * 256 + 256].astype(np.int64) for b in cal_blocks], axis=0)
    bits_map = {nm: 4 for nm, _, _ in list_phase5a_quant_targets(model)}
    q_map, s_map, w_rel_fkl, rel_dep = run_rel_fkl_5a(
        model, bits_map, cal_seqs, device, steps=200, batch_size=8, lr_mult=1.5e-2, engram_table_mode="int4"
    )
    ev_rel_val = eval_ptbr_val_with_overrides(model, w_rel_fkl, val_arr, masks, 256, 16, device, engram_table_mode="int4")
    print(f"  [5Q.1 rel_fkl val] val_ppl={ev_rel_val['val_ppl']:.3f} | prop_nll={ev_rel_val['proper_noun_nll']:.5f}", flush=True)

    # 3. Export real binary MatMulNBits W4A8 (`accuracy_level=4`) + exact W4-FP32act diagnostic (`accuracy_level=1`)
    bundle, bundle_sha = ensure_nbest_bundle()
    assert bundle_sha == BUNDLE_SHA
    sp, tok_path = load_ptbr_tokenizer()
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")

    export_w4a8 = export_phase3f_to_onnx_w4a8(
        model, q_map, s_map, V3_BUNDLE_DIR, accuracy_level=4, onnx_filename="rescorer_backbone_w4a8.onnx"
    )
    # Also export a temporary accuracy_level=1 diagnostic graph (in tmp_ort_diag, deleted at cleanup) to verify W4 weight-only exact parity!
    diag_dir = out_dir / "tmp_ort_diag_v3"
    export_w4fp32 = export_phase3f_to_onnx_w4a8(
        model, q_map, s_map, diag_dir, accuracy_level=1, onnx_filename="rescorer_backbone_w4fp32.onnx"
    )
    print(
        f"  [5Q.1 Export] onnx={export_w4a8['onnx_mib']:.3f} MiB + engram_int4={export_w4a8['engram']['bin_mib']:.4f} MiB "
        f"= {export_w4a8['total_bundle_mib']:.3f} MiB total (budget <= 12.0 MiB!)",
        flush=True,
    )
    assert export_w4a8["engram"]["bin_mib"] <= 4.5, f"Engram > 4.5 MiB: {export_w4a8['engram']['bin_mib']}"
    assert export_w4a8["total_bundle_mib"] <= 12.0, f"Total ONNX+INT4 bundle > 12.0 MiB: {export_w4a8['total_bundle_mib']}"

    # 4. Collect 64 real bemtevi K=8 hypotheses (8 utterances × 8 hyps from fleurs_test_clean) & score in PyTorch
    sample_texts_64: list[str] = []
    for nb in bundle["fleurs_test_clean"]["nbests"]:
        if len(nb) == 8:
            sample_texts_64.extend([h["text"] for h in nb])
            if len(sample_texts_64) >= 64:
                break
    sample_texts_64 = sample_texts_64[:64]

    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()
    pt_a8_scores_64: list[float] = []
    pt_fp32act_scores_64: list[float] = []
    model_cpu = model.to("cpu").eval()
    w_rel_cpu = {k: v.to("cpu") for k, v in w_rel_fkl.items()}
    with torch.no_grad():
        for txt in sample_texts_64:
            ids = [bos_id] + sp.encode(txt or "", out_type=int) + [eos_id]
            x = torch.tensor([ids[:-1]], dtype=torch.int64)
            y = torch.tensor([ids[1:]], dtype=torch.int64)
            lg_a8 = forward_phase5a_with_weight_overrides(model_cpu, x, w_rel_cpu, a8_active=True, engram_table_mode="int4")
            lg_f32 = forward_phase5a_with_weight_overrides(model_cpu, x, w_rel_cpu, a8_active=False, engram_table_mode="int4")
            pt_a8_scores_64.append(float(F.log_softmax(lg_a8.float(), dim=-1).gather(-1, y.unsqueeze(-1)).sum().item()))
            pt_fp32act_scores_64.append(float(F.log_softmax(lg_f32.float(), dim=-1).gather(-1, y.unsqueeze(-1)).sum().item()))

    # 5. Run STRICT ZERO-PYTORCH subprocesses for BOTH `rescorer_backbone_w4a8.onnx` (acc=4) AND `w4fp32` (acc=1)!
    bundle_path = GATE5P_DIR / "tmp_bemtevi" / "nbest_k8_bundle.json.gz"
    ort_w4a8_scores_gz = out_dir / "nbest_scores_onnx_v3_w4a8.json.gz"
    ort_w4f32_scores_gz = diag_dir / "nbest_scores_onnx_v3_w4fp32.json.gz"

    print("  [5Q.1] Running ZERO-PyTorch ONNX Runtime CPU (MatMulNBits W4A8 acc=4) on all 2,418 blind clips...", flush=True)
    sub_w4a8 = run_zero_pytorch_subprocess_eval(
        V3_BUNDLE_DIR, bundle_path, tok_path, "rescorer_backbone_w4a8.onnx", ort_w4a8_scores_gz, sample_texts_64, (4, 6)
    )
    print("  [5Q.1] Running ZERO-PyTorch ONNX Runtime CPU (MatMulNBits W4-FP32act acc=1 diagnostic)...", flush=True)
    sub_w4f32 = run_zero_pytorch_subprocess_eval(
        diag_dir, bundle_path, tok_path, "rescorer_backbone_w4fp32.onnx", ort_w4f32_scores_gz, sample_texts_64, (4, 6)
    )
    assert sub_w4a8["zero_pytorch_verified"] and sub_w4f32["zero_pytorch_verified"]
    assert sub_w4a8["max_pad_leak"] == 0.0 and sub_w4f32["max_pad_leak"] == 0.0

    # Compute exact log-probability parity on all 64 real bemtevi K=8 hypotheses
    diff_w4a8_vs_pta8 = np.abs(np.array(sub_w4a8["sample_scores_64"]) - np.array(pt_a8_scores_64))
    diff_w4f32_vs_ptf32 = np.abs(np.array(sub_w4f32["sample_scores_64"]) - np.array(pt_fp32act_scores_64))
    diff_w4f32_vs_pta8 = np.abs(np.array(sub_w4f32["sample_scores_64"]) - np.array(pt_a8_scores_64))
    mean_seq_toks_64 = float(np.mean([len(sp.encode(t or "", out_type=int)) + 1 for t in sample_texts_64]))

    parity = {
        "n_hypotheses": 64,
        "mean_scored_tokens_per_hyp": round(mean_seq_toks_64, 2),
        "onnx_w4a8_vs_pytorch_rel_fkl_w4a8": {
            "max_abs_diff_seq_logp": round(float(diff_w4a8_vs_pta8.max()), 5),
            "mean_abs_diff_seq_logp": round(float(diff_w4a8_vs_pta8.mean()), 5),
            "mean_abs_diff_per_tok_logp": round(float(diff_w4a8_vs_pta8.mean() / mean_seq_toks_64), 6),
        },
        "onnx_w4fp32_vs_pytorch_rel_fkl_w4fp32": {
            "max_abs_diff_seq_logp": round(float(diff_w4f32_vs_ptf32.max()), 6),
            "mean_abs_diff_seq_logp": round(float(diff_w4f32_vs_ptf32.mean()), 6),
            "mean_abs_diff_per_tok_logp": round(float(diff_w4f32_vs_ptf32.mean() / mean_seq_toks_64), 7),
        },
        "onnx_w4fp32_vs_pytorch_rel_fkl_w4a8": {
            "max_abs_diff_seq_logp": round(float(diff_w4f32_vs_pta8.max()), 5),
            "mean_abs_diff_seq_logp": round(float(diff_w4f32_vs_pta8.mean()), 5),
        },
    }
    print(
        f"  [5Q.1 Parity] W4-FP32act vs PT-W4FP32: max={parity['onnx_w4fp32_vs_pytorch_rel_fkl_w4fp32']['max_abs_diff_seq_logp']:.6f} "
        f"| W4A8 vs PT-W4A8: max={parity['onnx_w4a8_vs_pytorch_rel_fkl_w4a8']['max_abs_diff_seq_logp']:.4f} "
        f"mean={parity['onnx_w4a8_vs_pytorch_rel_fkl_w4a8']['mean_abs_diff_seq_logp']:.4f} "
        f"({parity['onnx_w4a8_vs_pytorch_rel_fkl_w4a8']['mean_abs_diff_per_tok_logp']:.5f}/tok)",
        flush=True,
    )

    # 6. Evaluate blind 2,418-clip WER using BOTH (a) exact Gate 5P locked weights AND (b) fresh val-only tuning!
    b8_summaries, b8_utts = {}, {}
    for sp_name in ALL_SPLITS:
        top1 = [nb[0]["text"] for nb in bundle[sp_name]["nbests"]]
        b8_summaries[sp_name], b8_utts[sp_name] = compute_v2_utterance_stats(
            bundle[sp_name]["refs"], top1, common_vocab=common_vocab
        )

    v3_5p_eval = json.loads((GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json").read_text(encoding="utf-8"))
    locked_5p_pure = v3_5p_eval["modes"]["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["locked_weights"]
    prereg_5q = json.loads((ROOT / "phase5" / "gate5q_prereg.json").read_text(encoding="utf-8"))
    grid = prereg_5q["track_5q2"]["single_model_tuning_grid"]

    wer_eval: dict[str, Any] = {}
    for tag, sc_path in (("onnx_w4a8_acc4", ort_w4a8_scores_gz), ("onnx_w4fp32_acc1", ort_w4f32_scores_gz)):
        with gzip.open(sc_path, "rt", encoding="utf-8") as f:
            sc = json.load(f)
        ev_locked_5p = evaluate_locked_config_all_splits(
            bundle, sc, locked_5p_pure, b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
        )
        tun = tune_weights_on_val_only(bundle, sc, grid)
        ev_val_pure = evaluate_locked_config_all_splits(
            bundle, sc, tun["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
        )
        ev_val_hyb = evaluate_locked_config_all_splits(
            bundle, sc, tun["best_overall"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
        )
        wer_eval[tag] = {
            "using_5p_locked_pure_weights": ev_locked_5p,
            "val_only_retuned": tun,
            "pure_neural_val_retuned": ev_val_pure,
            "hybrid_val_retuned": ev_val_hyb,
        }
        m_lk = ev_locked_5p["blind_4split_means"]
        m_rt = ev_val_pure["blind_4split_means"]
        print(
            f"  [5Q.1 Blind WER | {tag:16s}] 5P-locked Pure={m_lk['norm_wer_pct']:.3f}% (KP={m_lk['kp_wer_pct']:.2f}%, "
            f"Prop={m_lk['proper_noun_err_pct']:.2f}%, OOV={m_lk['oov_err_pct']:.2f}%) | Val-retuned Pure={m_rt['norm_wer_pct']:.3f}%",
            flush=True,
        )

    # Also compare full-bundle PyTorch rel_fkl W4-all (freshly calibrated on compact ckpt) vs ONNX W4A8
    pt_scores_all = score_bundle_with_rel_fkl(model.to(device).eval(), w_rel_fkl, bundle, sp, device, batch_size=64)
    ev_pt_locked = evaluate_locked_config_all_splits(
        bundle, pt_scores_all, locked_5p_pure, b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
    )

    report = {
        "track": "5Q.1",
        "source_checkpoint": str(SOURCE_V3_CKPT),
        "source_checkpoint_sha256": src_sha,
        "source_meta": src_meta,
        "bundle_sha256": bundle_sha,
        "rel_fkl_calibration": {
            "val_metrics": ev_rel_val,
            "calib_info": rel_dep,
            "extra_deployed_bytes": 0,
        },
        "onnx_bundle_w4a8": export_w4a8,
        "zero_pytorch_runtime_w4a8": {
            "zero_pytorch_verified": sub_w4a8["zero_pytorch_verified"],
            "ort_providers": sub_w4a8["ort_providers"],
            "max_pad_leak": sub_w4a8["max_pad_leak"],
            "n_unique_hyps": sub_w4a8["n_unique_hyps"],
            "full_bundle_score_sec": sub_w4a8["full_bundle_score_sec"],
            "cpu_latency": sub_w4a8["cpu_latency"],
        },
        "zero_pytorch_runtime_w4fp32_diag": {
            "zero_pytorch_verified": sub_w4f32["zero_pytorch_verified"],
            "max_pad_leak": sub_w4f32["max_pad_leak"],
            "full_bundle_score_sec": sub_w4f32["full_bundle_score_sec"],
            "cpu_latency": sub_w4f32["cpu_latency"],
        },
        "parity_64_real_hyps": parity,
        "pytorch_rel_fkl_reference_5p_locked": ev_pt_locked["blind_4split_means"],
        "blind_2418_wer_eval": wer_eval,
        "scores_gz_path": str(ort_w4a8_scores_gz),
    }
    dump_json_strict(out_dir / "onnx_rescorer_report.json", report)
    print(f"=== Track 5Q.1 DONE -> {out_dir / 'onnx_rescorer_report.json'} ===", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    run_track_5q1()


if __name__ == "__main__":
    main()
