"""Phase 6 — Gate 6P Track 6P.1: Zero-PyTorch ONNX `MatMulNBits` W4A8 (`block_size=32`)
Exporter for **`6p_core_v4_gdn2`** (5 Local `Gated DeltaNet-2` + `Canon-C/D` layers +
3 Global `SVFormer-KV` + `Canon-A/B/C/D` layers + `Soft-MTP`!).

Optimized Zero-Transpose / Packed-State ONNX Architecture:
  - Packs ALL `Canon` (`A/B/C/D` on Global, `C/D` on Local) AND ALL `GDN-2` (`q/k/v` `k=4`)
    causal ring buffers into ONE single contiguous `[3, C_total]` tensor (1 input + 1 output!).
  - Packs ALL 5 `GDN-2` recurrent state matrices `[H_gdn, d_k, d_v]` into ONE single
    `[n_gdn2, H_gdn, d_k, d_v]` tensor (1 input + 1 output, exact FP16 roundtrip in `step2`!).
  - Compiles `SVFormer-KV` shared Global V directly in-graph (`L=5, 7` reuse `L=2`'s V cache!).
  - Supports BOTH `step1` (1-token autoregressive) AND `step2_spec` (lossless 2-token `Soft-MTP`
    greedy speculative decode with in-graph `Where(accepted, ...)` rollback of `canon_state`,
    `gdn2_state`, and `engram_conv` buffers!).
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch

from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5t_onnx_decode_export import (
    _pack_int4_mat,
    _quantize_weight_sym_int4_bs,
)
from math_for_llms.phase6.gate6n_models import GatedDeltaNet2Layer
from math_for_llms.phase6.gate6p_models import Gate6PLM


def _export_engram_int4_6p(model: Gate6PLM, out_dir: Path) -> dict[str, Any] | None:
    if not model.cfg.use_engram or len(model.engram_modules) == 0:
        return None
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

    bank = np.concatenate(raw_tables, axis=0)
    amax = np.max(np.abs(bank), axis=-1, keepdims=True)
    scale_f16 = np.where(amax > 1e-12, amax / 7.0, 1.0).astype(np.float16)
    scale_f32 = np.maximum(scale_f16.astype(np.float32), np.float32(1e-7))
    q_signed = np.clip(np.round(bank / scale_f32), -7.0, 7.0).astype(np.int8)
    q_u = (q_signed.astype(np.int16) + 8).astype(np.uint8)
    packed = np.ascontiguousarray((q_u[:, 0::2] & 0x0F) | ((q_u[:, 1::2] & 0x0F) << 4))
    scales_flat = np.ascontiguousarray(scale_f16.reshape(-1))

    deq_bank = q_signed.astype(np.float32) * scale_f32
    off = 0
    with torch.no_grad():
        for lkey in layer_keys:
            mod = model.engram_modules[lkey]
            for tab in mod.tables:
                tab.weight.copy_(torch.from_numpy(deq_bank[off : off + num_rows]))
                off += num_rows

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "engram_int4.bin"
    meta_path = out_dir / "engram_meta.json"
    with bin_path.open("wb") as f:
        f.write(packed.tobytes())
        f.write(scales_flat.tobytes())

    meta = {
        "format": "gate6p_engram_int4_v1",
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
        "bin_filename": "engram_int4.bin",
        "meta_filename": "engram_meta.json",
        "bin_bytes": int(bin_path.stat().st_size),
        "bin_mib": round(bin_path.stat().st_size / 1048576.0, 4),
    }


def _fold_direct_ag_6p(model: Gate6PLM) -> Gate6PLM:
    assert not model.g6p_cfg.use_mhc, "ONNX exporter targets Core v4 GDN-2 (non-mHC)!"
    m = copy.deepcopy(model).to("cpu").eval()
    with torch.no_grad():
        for blk in m.blocks:
            if blk.direct_ag is None:
                blk.folded_sh1 = None  # type: ignore[attr-defined]
                blk.folded_sh2 = None  # type: ignore[attr-defined]
                continue
            sh1, sc1, g1, sh2, sc2, g2 = [blk.direct_ag[i].float() for i in range(6)]
            blk.norm1.scale.copy_((1.0 + blk.norm1.scale.float()) * (1.0 + sc1) - 1.0)
            blk.norm2.scale.copy_((1.0 + blk.norm2.scale.float()) * (1.0 + sc2) - 1.0)
            blk.attn.o_proj.weight.mul_((1.0 + g1).unsqueeze(1))
            if blk.attn.o_proj.bias is not None:
                blk.attn.o_proj.bias.mul_(1.0 + g1)
            blk.mlp.w_down.weight.mul_((1.0 + g2).unsqueeze(1))
            if blk.mlp.w_down.bias is not None:
                blk.mlp.w_down.bias.mul_(1.0 + g2)
            blk.folded_sh1 = sh1.clone()  # type: ignore[attr-defined]
            blk.folded_sh2 = sh2.clone()  # type: ignore[attr-defined]
            blk.direct_ag = None
    return m


def _compute_conv_ring_layout_6p(m: Gate6PLM) -> tuple[list[tuple[str, int]], int]:
    """Ordered list of `(slot_name, channels)` packed into ONE `[3, C_total]` tensor
    covering BOTH `Canon` slots and `GDN-2` `q/k/v` `k=4` short causal conv slots!
    """
    cfg = m.cfg
    D, H, KV, HD, MLP = int(cfg.dim), int(cfg.heads), int(cfg.kv_heads), int(cfg.head_dim), int(cfg.mlp_hidden)
    slots: list[tuple[str, int]] = []
    for li, blk in enumerate(m.blocks):
        if blk.canon_a is not None:
            slots.append((f"ca_{li}", D))
        if blk.is_gdn2:
            assert isinstance(blk.attn, GatedDeltaNet2Layer)
            di = int(blk.attn.d_inner)
            slots.append((f"gdn_qc_{li}", di))
            slots.append((f"gdn_kc_{li}", di))
            slots.append((f"gdn_vc_{li}", di))
        else:
            if blk.attn.canon_b_q is not None:
                slots.append((f"cbq_{li}", H * HD))
            if blk.attn.canon_b_k is not None:
                slots.append((f"cbk_{li}", KV * HD))
            if blk.attn.canon_b_v is not None:
                slots.append((f"cbv_{li}", KV * HD))
        if blk.canon_c is not None:
            slots.append((f"cc_{li}", D))
        if blk.mlp.canon_d is not None:
            slots.append((f"cd_{li}", MLP))
    return slots, sum(c for _, c in slots)


def _build_onnx_graph_6p(
    m: Gate6PLM,
    q_weights_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    model_name: str,
    seq_step: int,
    block_size: int = 32,
    accuracy_level: int = 4,
    max_pos: int = 8400,
    kv_dtype: str = "float16",
    include_soft_mtp_spec: bool = False,
) -> onnx.ModelProto:
    assert seq_step in (1, 2)
    cfg = m.cfg
    g6p = m.g6p_cfg
    D, V, L, H, KV, HD, MLP = (
        int(cfg.dim), int(cfg.vocab_size), int(cfg.layers),
        int(cfg.heads), int(cfg.kv_heads), int(cfg.head_dim), int(cfg.mlp_hidden),
    )
    GROUPS = H // KV
    BS = int(block_size)
    S = int(seq_step)
    kv_proto_dt = TensorProto.FLOAT16 if kv_dtype == "float16" else TensorProto.FLOAT

    gdn2_layers = [li for li, blk in enumerate(m.blocks) if blk.is_gdn2]
    n_gdn2 = len(gdn2_layers)
    H_gdn = int(g6p.gdn2_heads)
    Dh_gdn = int(g6p.gdn2_head_dim)
    D_gdn = H_gdn * Dh_gdn

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    init_names: set[str] = set()

    def _add_init(name: str, arr: np.ndarray) -> str:
        assert name not in init_names, f"Duplicate init: {name}"
        init_names.add(name)
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=name))
        return name

    def _add_f16_cast(name: str, arr_f32: np.ndarray) -> str:
        raw_n = _add_init(f"{name}_f16", arr_f32.astype(np.float16))
        out_n = f"{name}_f32"
        nodes.append(helper.make_node("Cast", [raw_n], [out_n], to=TensorProto.FLOAT))
        return out_n

    # Shared constants
    c_0_i64 = _add_init("c_0_i64", np.array([0], dtype=np.int64))
    c_1_i64 = _add_init("c_1_i64", np.array([1], dtype=np.int64))
    c_2_i64_v = _add_init("c_2_i64", np.array([2], dtype=np.int64))
    c_4_i64 = _add_init("c_4_i64", np.array([4], dtype=np.int64))
    c_neg1_i64 = _add_init("c_neg1_i64", np.array([-1], dtype=np.int64))
    c_16_f32 = _add_init("c_16_f32", np.array(16.0, dtype=np.float32))
    c_8_f32 = _add_init("c_8_f32", np.array(8.0, dtype=np.float32))
    c_eps_f32 = _add_init("c_eps_f32", np.array(1e-6, dtype=np.float32))
    c_inv_sqrt_hd = _add_init("c_inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    c_sh_1_S_D = _add_init("c_sh_1_S_D", np.array([1, S, D], dtype=np.int64))
    c_sh_1_S_blk_bs = _add_init("c_sh_1_S_blk_bs", np.array([1, S, D // BS, BS], dtype=np.int64))
    c_q_gqa_sp = _add_init("c_q_gqa_sp", np.array([GROUPS] * KV, dtype=np.int64))
    c_kv_sp = _add_init("c_kv_sp", np.array([1] * KV, dtype=np.int64))

    if n_gdn2 > 0:
        c_2p0_f32 = _add_init("c_2p0_f32", np.array(2.0, dtype=np.float32))
        c_neg1p5_f32 = _add_init("c_neg1p5_f32", np.array(-1.5, dtype=np.float32))
        c_sh_S_Hg_Dhg = _add_init("c_sh_S_Hg_Dhg", np.array([S, H_gdn, Dh_gdn], dtype=np.int64))
        c_sh_S_Hg_1 = _add_init("c_sh_S_Hg_1", np.array([S, H_gdn, 1], dtype=np.int64))
        c_sh_1_S_Dgdn = _add_init("c_sh_1_S_Dgdn", np.array([1, S, D_gdn], dtype=np.int64))
        c_gdn_sp = _add_init("c_gdn_layer_sp", np.array([1] * n_gdn2, dtype=np.int64))

    if S == 1:
        c_sh_S_H_HD = _add_init("c_sh_H_HD", np.array([H, HD], dtype=np.int64))
        c_sh_S_KV_HD = _add_init("c_sh_KV_HD", np.array([KV, HD], dtype=np.int64))
        c_sh_g = _add_init("c_sh_H_1", np.array([H, 1], dtype=np.int64))
        c_5_i64 = None
    else:
        c_5_i64 = _add_init("c_5_i64", np.array([5], dtype=np.int64))
        c_sh_S_H_HD = _add_init("c_sh_S_H_HD", np.array([S, H, HD], dtype=np.int64))
        c_sh_S_KV_HD = _add_init("c_sh_S_KV_HD", np.array([S, KV, HD], dtype=np.int64))
        c_causal_2x2 = _add_init("c_causal_2x2", np.array([[[0.0, -1e9], [0.0, 0.0]]], dtype=np.float32))
        c_one_f32 = _add_init("c_one_f32", np.array(1.0, dtype=np.float32))
        c_sh_1_1_D = _add_init("c_sh_1_1_D", np.array([1, 1, D], dtype=np.int64))
        c_sh_1_1_blk_bs = _add_init("c_sh_1_1_blk_bs", np.array([1, 1, D // BS, BS], dtype=np.int64))

    # Check if any layer uses RoPE (Core v4 Global layers are NoPE, Local layers are GDN-2 -> no RoPE needed!)
    any_rope = any((not blk.is_gdn2) and blk.attn.use_rope for blk in m.blocks)
    pos_in_name = "pos" if S == 1 else "pos2"
    cos_use = sin_use = None
    if any_rope:
        c_h2_sp = _add_init("c_h2_sp", np.array([HD // 2, HD // 2], dtype=np.int64))
        cos_t, sin_t = m._get_rope(max_pos, torch.device("cpu"))
        rope_cos_all = _add_f16_cast("rope_cos_all", cos_t[:max_pos].numpy())
        rope_sin_all = _add_f16_cast("rope_sin_all", sin_t[:max_pos].numpy())
        nodes.append(helper.make_node("Gather", [rope_cos_all, pos_in_name], ["cos_raw"], axis=0))
        nodes.append(helper.make_node("Gather", [rope_sin_all, pos_in_name], ["sin_raw"], axis=0))
        if S == 1:
            cos_use, sin_use = "cos_raw", "sin_raw"
        else:
            nodes.append(helper.make_node("Unsqueeze", ["cos_raw", c_0_i64], ["cos_u"]))
            nodes.append(helper.make_node("Unsqueeze", ["sin_raw", c_0_i64], ["sin_u"]))
            cos_use, sin_use = "cos_u", "sin_u"

    def _add_rmsnorm(prefix: str, x_in: str, scale_param: torch.Tensor) -> str:
        w_n = _add_f16_cast(f"{prefix}_w", (1.0 + scale_param.detach().float()).numpy())
        nodes.append(helper.make_node("Mul", [x_in, x_in], [f"{prefix}_sq"]))
        nodes.append(helper.make_node("ReduceMean", [f"{prefix}_sq", c_neg1_i64], [f"{prefix}_msq"], keepdims=1))
        nodes.append(helper.make_node("Add", [f"{prefix}_msq", c_eps_f32], [f"{prefix}_msqe"]))
        nodes.append(helper.make_node("Sqrt", [f"{prefix}_msqe"], [f"{prefix}_rms"]))
        nodes.append(helper.make_node("Div", [x_in, f"{prefix}_rms"], [f"{prefix}_norm"]))
        nodes.append(helper.make_node("Mul", [f"{prefix}_norm", w_n], [f"{prefix}_out"]))
        return f"{prefix}_out"

    def _add_mmnb(prefix: str, x_in: str, q_int: np.ndarray, s_f16: np.ndarray, bias_t: torch.Tensor | None = None) -> str:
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
                K=K, N=N, bits=4, block_size=blk_sz, accuracy_level=int(accuracy_level),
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

    def _add_l2norm(prefix: str, x_in: str) -> str:
        nodes.append(helper.make_node("Mul", [x_in, x_in], [f"{prefix}_sq"]))
        nodes.append(helper.make_node("ReduceSum", [f"{prefix}_sq", c_neg1_i64], [f"{prefix}_sum"], keepdims=1))
        nodes.append(helper.make_node("Sqrt", [f"{prefix}_sum"], [f"{prefix}_nrm"]))
        nodes.append(helper.make_node("Max", [f"{prefix}_nrm", c_eps_f32], [f"{prefix}_den"]))
        nodes.append(helper.make_node("Div", [x_in, f"{prefix}_den"], [f"{prefix}_out"]))
        return f"{prefix}_out"

    def _add_zero_transpose_conv_ring(
        prefix: str,
        x_in: str,
        buf_in: str,
        weight_param: torch.Tensor,
        residual: bool,
        silu_after: bool,
    ) -> tuple[str, list[str]]:
        w_4c = weight_param.detach().float().squeeze(1).T.numpy()
        w_n = _add_f16_cast(f"{prefix}_cw", w_4c)
        nodes.append(helper.make_node("Squeeze", [x_in, c_0_i64], [f"{prefix}_x2d"]))
        nodes.append(helper.make_node("Concat", [buf_in, f"{prefix}_x2d"], [f"{prefix}_full"], axis=0))

        if S == 1:
            buf_out = f"{prefix}_newbuf"
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_1_i64, c_4_i64, c_0_i64], [buf_out]))
            nodes.append(helper.make_node("Mul", [f"{prefix}_full", w_n], [f"{prefix}_mul"]))
            nodes.append(helper.make_node("ReduceSum", [f"{prefix}_mul", c_0_i64], [f"{prefix}_sum"], keepdims=1))
            nodes.append(helper.make_node("Unsqueeze", [f"{prefix}_sum", c_0_i64], [f"{prefix}_ct"]))
            out_bufs = [buf_out]
        else:
            assert c_5_i64 is not None
            buf0 = f"{prefix}_buf0"
            buf1 = f"{prefix}_buf1"
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_1_i64, c_4_i64, c_0_i64], [buf0]))
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_2_i64_v, c_5_i64, c_0_i64], [buf1]))
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_0_i64, c_4_i64, c_0_i64], [f"{prefix}_f0"]))
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_1_i64, c_5_i64, c_0_i64], [f"{prefix}_f1"]))
            nodes.append(helper.make_node("Mul", [f"{prefix}_f0", w_n], [f"{prefix}_m0"]))
            nodes.append(helper.make_node("ReduceSum", [f"{prefix}_m0", c_0_i64], [f"{prefix}_s0"], keepdims=1))
            nodes.append(helper.make_node("Mul", [f"{prefix}_f1", w_n], [f"{prefix}_m1"]))
            nodes.append(helper.make_node("ReduceSum", [f"{prefix}_m1", c_0_i64], [f"{prefix}_s1"], keepdims=1))
            nodes.append(helper.make_node("Concat", [f"{prefix}_s0", f"{prefix}_s1"], [f"{prefix}_s01"], axis=0))
            nodes.append(helper.make_node("Unsqueeze", [f"{prefix}_s01", c_0_i64], [f"{prefix}_ct"]))
            out_bufs = [buf0, buf1]

        cur = f"{prefix}_ct"
        if silu_after:
            cur = _add_silu(f"{prefix}_act", cur)
        if residual:
            nodes.append(helper.make_node("Add", [x_in, cur], [f"{prefix}_res"]))
            cur = f"{prefix}_res"
        return cur, out_bufs

    # Shared packed INT4 tok_emb
    emb_q, emb_s = q_weights_cache["tok_emb"]
    emb_B_name = _add_init("tok_emb_B", _pack_int4_mat(emb_q))
    emb_s_3d_name = _add_f16_cast("tok_emb_s3d", emb_s.astype(np.float32))
    nodes.append(helper.make_node("Reshape", [emb_s_3d_name, c_neg1_i64], ["tok_emb_sflat"]))

    def _add_emb_gather(prefix: str, tok_tensor: str, sh_blk_bs: str, sh_out: str) -> str:
        nodes.append(helper.make_node("Gather", [emb_B_name, tok_tensor], [f"{prefix}_pk_u8"], axis=0))
        nodes.append(helper.make_node("Cast", [f"{prefix}_pk_u8"], [f"{prefix}_pk_f32"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Div", [f"{prefix}_pk_f32", c_16_f32], [f"{prefix}_div16"]))
        nodes.append(helper.make_node("Floor", [f"{prefix}_div16"], [f"{prefix}_hi"]))
        nodes.append(helper.make_node("Mul", [f"{prefix}_hi", c_16_f32], [f"{prefix}_hi16"]))
        nodes.append(helper.make_node("Sub", [f"{prefix}_pk_f32", f"{prefix}_hi16"], [f"{prefix}_lo"]))
        nodes.append(helper.make_node("Unsqueeze", [f"{prefix}_lo", c_neg1_i64], [f"{prefix}_lo_u"]))
        nodes.append(helper.make_node("Unsqueeze", [f"{prefix}_hi", c_neg1_i64], [f"{prefix}_hi_u"]))
        nodes.append(helper.make_node("Concat", [f"{prefix}_lo_u", f"{prefix}_hi_u"], [f"{prefix}_pairs"], axis=-1))
        nodes.append(helper.make_node("Reshape", [f"{prefix}_pairs", sh_blk_bs], [f"{prefix}_unpk"]))
        nodes.append(helper.make_node("Sub", [f"{prefix}_unpk", c_8_f32], [f"{prefix}_signed"]))
        nodes.append(helper.make_node("Gather", [emb_s_3d_name, tok_tensor], [f"{prefix}_sc_g"], axis=0))
        nodes.append(helper.make_node("Mul", [f"{prefix}_signed", f"{prefix}_sc_g"], [f"{prefix}_deq"]))
        nodes.append(helper.make_node("Reshape", [f"{prefix}_deq", sh_out], [f"{prefix}_out"]))
        return f"{prefix}_out"

    tok_in_name = "token_id" if S == 1 else "token_ids"
    graph_inputs = [
        helper.make_tensor_value_info(tok_in_name, TensorProto.INT64, [1, S]),
    ]
    if any_rope:
        graph_inputs.append(helper.make_tensor_value_info(pos_in_name, TensorProto.INT64, [S]))
    graph_outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, S, V]),
    ]

    # Single packed conv ring buffer `[3, C_total]` covering Canon + GDN-2 short convs!
    conv_slots, conv_total_c = _compute_conv_ring_layout_6p(m)
    conv_in_map: dict[str, str] = {}
    conv_out0_list: list[str] = []
    conv_out1_list: list[str] = []
    if conv_total_c > 0:
        graph_inputs.append(helper.make_tensor_value_info("conv_state", TensorProto.FLOAT, [g6p.canon_kernel - 1, conv_total_c]))
        c_conv_sp = _add_init("c_conv_sp", np.array([c for _, c in conv_slots], dtype=np.int64))
        slot_names = [f"cs_in_{nm}" for nm, _ in conv_slots]
        nodes.append(helper.make_node("Split", ["conv_state", c_conv_sp], slot_names, axis=1))
        for (nm, _), sn in zip(conv_slots, slot_names):
            conv_in_map[nm] = sn

    # Single packed GDN-2 recurrent state `[n_gdn2, H_gdn, Dh_gdn, Dh_gdn]`!
    gdn2_in_map: dict[int, str] = {}
    gdn2_out0_list: list[str] = []
    gdn2_out1_list: list[str] = []
    if n_gdn2 > 0:
        graph_inputs.append(
            helper.make_tensor_value_info("gdn2_state", kv_proto_dt, [n_gdn2, H_gdn, Dh_gdn, Dh_gdn])
        )
        gdn_split_raw = [f"gdn_in_raw_{li}" for li in gdn2_layers]
        nodes.append(helper.make_node("Split", ["gdn2_state", c_gdn_sp], gdn_split_raw, axis=0))
        for li, rn in zip(gdn2_layers, gdn_split_raw):
            nodes.append(helper.make_node("Squeeze", [rn, c_0_i64], [f"gdn_in_sq_{li}"]))
            if kv_dtype == "float16":
                nodes.append(helper.make_node("Cast", [f"gdn_in_sq_{li}"], [f"gdn_in_f32_{li}"], to=TensorProto.FLOAT))
                gdn2_in_map[li] = f"gdn_in_f32_{li}"
            else:
                gdn2_in_map[li] = f"gdn_in_sq_{li}"

    engram_buf_pairs: list[tuple[str, str, str]] = []
    h_cur = _add_emb_gather("emb0", tok_in_name, c_sh_1_S_blk_bs, c_sh_1_S_D)
    first_global_v_past_names: list[str] = []
    first_global_v_new_names: list[str] = []

    for li, blk in enumerate(m.blocks):
        lkey = str(li)
        if lkey in m.engram_modules:
            emod = m.engram_modules[lkey]
            eng_in = f"engram_L{lkey}"
            cb_in = f"conv_buf_L{lkey}"
            graph_inputs.append(helper.make_tensor_value_info(eng_in, TensorProto.FLOAT, [1, S, int(emod.d_e)]))
            graph_inputs.append(helper.make_tensor_value_info(cb_in, TensorProto.FLOAT, [int(emod.conv_kernel) - 1, D]))

            qk, sk = q_weights_cache[f"eng_{li}_k"]
            qv, sv = q_weights_cache[f"eng_{li}_v"]
            kv_e = _add_mmnb(f"eng_L{li}_kv", eng_in, np.concatenate([qk, qv], axis=0), np.concatenate([sk, sv], axis=0))
            c_eng_sp = _add_init(f"c_eng_L{li}_sp", np.array([D, D], dtype=np.int64))
            nodes.append(helper.make_node("Split", [kv_e, c_eng_sp], [f"eng_L{li}_k", f"eng_L{li}_v"], axis=-1))

            hn = _add_rmsnorm(f"eng_L{li}_nh", h_cur, emod.norm_h.scale)
            kn = _add_rmsnorm(f"eng_L{li}_nk", f"eng_L{li}_k", emod.norm_k.scale)
            nodes.append(helper.make_node("Mul", [hn, kn], [f"eng_L{li}_dot_el"]))
            nodes.append(helper.make_node("ReduceSum", [f"eng_L{li}_dot_el", c_neg1_i64], [f"eng_L{li}_dot"], keepdims=1))
            c_isqd = _add_init(f"c_eng_L{li}_isqd", np.array(emod.inv_sqrt_d, dtype=np.float32))
            c_gb = _add_init(f"c_eng_L{li}_gb", emod.gate_bias.detach().float().numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_dot", c_isqd], [f"eng_L{li}_dot_s"]))
            nodes.append(helper.make_node("Add", [f"eng_L{li}_dot_s", c_gb], [f"eng_L{li}_glog"]))
            nodes.append(helper.make_node("Sigmoid", [f"eng_L{li}_glog"], [f"eng_L{li}_g"]))
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_g", f"eng_L{li}_v"], [f"eng_L{li}_vt"]))

            assert emod.conv_weight is not None
            vn = _add_rmsnorm(f"eng_L{li}_nv", f"eng_L{li}_vt", emod.norm_v.scale)
            conv_act, eng_cb_outs = _add_zero_transpose_conv_ring(
                f"eng_L{li}_c", vn, cb_in, emod.conv_weight, residual=False, silu_after=True
            )
            if S == 1:
                nodes.append(helper.make_node("Identity", [eng_cb_outs[0]], [f"new_conv_buf_L{lkey}"]))
                graph_outputs.append(helper.make_tensor_value_info(f"new_conv_buf_L{lkey}", TensorProto.FLOAT, [int(emod.conv_kernel) - 1, D]))
            else:
                engram_buf_pairs.append((lkey, eng_cb_outs[0], eng_cb_outs[1]))

            nodes.append(helper.make_node("Add", [conv_act, f"eng_L{li}_vt"], [f"eng_L{li}_y"]))
            os_n = _add_f16_cast(f"eng_L{li}_os", emod.out_scale.detach().float().view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_y", os_n], [f"eng_L{li}_ys"]))
            nodes.append(helper.make_node("Add", [h_cur, f"eng_L{li}_ys"], [f"h_post_eng_{li}"]))
            h_cur = f"h_post_eng_{li}"

        # Attention / GDN-2 sublayer
        h_n1 = _add_rmsnorm(f"b{li}_n1", h_cur, blk.norm1.scale)
        sh1 = getattr(blk, "folded_sh1", None)
        if sh1 is not None:
            sh1_n = _add_f16_cast(f"b{li}_sh1", sh1.view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Add", [h_n1, sh1_n], [f"b{li}_h1_sh"]))
            h_n1 = f"b{li}_h1_sh"
        if blk.canon_a is not None:
            h_n1, ca_outs = _add_zero_transpose_conv_ring(f"b{li}_ca", h_n1, conv_in_map[f"ca_{li}"], blk.canon_a.weight, True, False)
            conv_out0_list.append(ca_outs[0])
            if S == 2:
                conv_out1_list.append(ca_outs[1])

        if blk.is_gdn2:
            attn = blk.attn
            assert isinstance(attn, GatedDeltaNet2Layer)
            rank = int(attn.a_down.out_features)
            qq, sq = q_weights_cache[f"b{li}_q"]
            qk, sk = q_weights_cache[f"b{li}_k"]
            qv, sv = q_weights_cache[f"b{li}_v"]
            qad, sad = q_weights_cache[f"b{li}_adown"]
            qb, sb = q_weights_cache[f"b{li}_beta"]
            qw, sw = q_weights_cache[f"b{li}_w"]

            q_list = [qq, qk, qv, qad, qb, qw]
            s_list = [sq, sk, sv, sad, sb, sw]
            b_list = [
                torch.zeros(D_gdn), torch.zeros(D_gdn), torch.zeros(D_gdn), torch.zeros(rank),
                attn.beta_proj.bias.detach().float() if attn.beta_proj.bias is not None else torch.zeros(H_gdn),
                attn.w_proj.bias.detach().float() if attn.w_proj.bias is not None else torch.zeros(H_gdn),
            ]
            sp_sz = [D_gdn, D_gdn, D_gdn, rank, H_gdn, H_gdn]
            sp_out = [f"b{li}_q_in", f"b{li}_k_in", f"b{li}_v_in", f"b{li}_adn", f"b{li}_beta_raw", f"b{li}_w_raw"]
            if attn.g_proj is not None:
                qg, sg = q_weights_cache[f"b{li}_g"]
                q_list.append(qg); s_list.append(sg)
                b_list.append(attn.g_proj.bias.detach().float() if attn.g_proj.bias is not None else torch.zeros(H_gdn))
                sp_sz.append(H_gdn); sp_out.append(f"b{li}_g_raw")

            fused = _add_mmnb(
                f"b{li}_gdn_in", h_n1,
                np.concatenate(q_list, axis=0), np.concatenate(s_list, axis=0),
                bias_t=torch.cat(b_list, dim=0),
            )
            c_gsp = _add_init(f"c_b{li}_gdn_sp", np.array(sp_sz, dtype=np.int64))
            nodes.append(helper.make_node("Split", [fused, c_gsp], sp_out, axis=-1))

            # a_up: (1, S, rank) -> (1, S, D_gdn)
            qau, sau = q_weights_cache[f"b{li}_aup"]
            a_raw = _add_mmnb(f"b{li}_aup", f"b{li}_adn", qau, sau, bias_t=attn.a_up.bias)

            # Short causal k=4 conv + SiLU on Q, K, V
            q_c, qc_outs = _add_zero_transpose_conv_ring(f"b{li}_qc", f"b{li}_q_in", conv_in_map[f"gdn_qc_{li}"], attn.q_conv.weight, False, True)
            k_c, kc_outs = _add_zero_transpose_conv_ring(f"b{li}_kc", f"b{li}_k_in", conv_in_map[f"gdn_kc_{li}"], attn.k_conv.weight, False, True)
            v_c, vc_outs = _add_zero_transpose_conv_ring(f"b{li}_vc", f"b{li}_v_in", conv_in_map[f"gdn_vc_{li}"], attn.v_conv.weight, False, True)
            conv_out0_list.extend([qc_outs[0], kc_outs[0], vc_outs[0]])
            if S == 2:
                conv_out1_list.extend([qc_outs[1], kc_outs[1], vc_outs[1]])

            # Reshape to [S, H_gdn, Dh_gdn] & L2 normalize Q, K
            nodes.append(helper.make_node("Reshape", [q_c, c_sh_S_Hg_Dhg], [f"b{li}_qr"]))
            nodes.append(helper.make_node("Reshape", [k_c, c_sh_S_Hg_Dhg], [f"b{li}_kr"]))
            nodes.append(helper.make_node("Reshape", [v_c, c_sh_S_Hg_Dhg], [f"b{li}_vr"]))
            nodes.append(helper.make_node("Reshape", [a_raw, c_sh_S_Hg_Dhg], [f"b{li}_ar"]))
            q_n = _add_l2norm(f"b{li}_ql2", f"b{li}_qr")
            k_n = _add_l2norm(f"b{li}_kl2", f"b{li}_kr")

            # Gates: alpha = exp(-1.5 * sigmoid(-(a + 2))), beta = 2*sigmoid(beta_raw), w = softplus(w_raw)
            nodes.append(helper.make_node("Add", [f"b{li}_ar", c_2p0_f32], [f"b{li}_ap2"]))
            nodes.append(helper.make_node("Neg", [f"b{li}_ap2"], [f"b{li}_nap2"]))
            nodes.append(helper.make_node("Sigmoid", [f"b{li}_nap2"], [f"b{li}_asig"]))
            nodes.append(helper.make_node("Mul", [f"b{li}_asig", c_neg1p5_f32], [f"b{li}_glog"]))
            nodes.append(helper.make_node("Exp", [f"b{li}_glog"], [f"b{li}_alpha"]))

            nodes.append(helper.make_node("Reshape", [f"b{li}_beta_raw", c_sh_S_Hg_1], [f"b{li}_br"]))
            nodes.append(helper.make_node("Sigmoid", [f"b{li}_br"], [f"b{li}_bsig"]))
            nodes.append(helper.make_node("Mul", [f"b{li}_bsig", c_2p0_f32], [f"b{li}_beta"]))

            nodes.append(helper.make_node("Reshape", [f"b{li}_w_raw", c_sh_S_Hg_1], [f"b{li}_wr"]))
            nodes.append(helper.make_node("Softplus", [f"b{li}_wr"], [f"b{li}_wgate"]))

            S_cur = gdn2_in_map[li]
            o_steps: list[str] = []
            s_out_steps: list[str] = []
            for ti in range(S):
                tp = f"b{li}_t{ti}"
                if S == 1:
                    nodes.append(helper.make_node("Squeeze", [q_n, c_0_i64], [f"{tp}_q"]))
                    nodes.append(helper.make_node("Squeeze", [k_n, c_0_i64], [f"{tp}_k"]))
                    nodes.append(helper.make_node("Squeeze", [f"b{li}_vr", c_0_i64], [f"{tp}_v"]))
                    nodes.append(helper.make_node("Squeeze", [f"b{li}_alpha", c_0_i64], [f"{tp}_al"]))
                    nodes.append(helper.make_node("Squeeze", [f"b{li}_beta", c_0_i64], [f"{tp}_be"]))
                    nodes.append(helper.make_node("Squeeze", [f"b{li}_wgate", c_0_i64], [f"{tp}_wg"]))
                else:
                    c_s = c_0_i64 if ti == 0 else c_1_i64
                    c_e = c_1_i64 if ti == 0 else c_2_i64_v
                    for src, dst in (
                        (q_n, f"{tp}_q"), (k_n, f"{tp}_k"), (f"b{li}_vr", f"{tp}_v"),
                        (f"b{li}_alpha", f"{tp}_al"), (f"b{li}_beta", f"{tp}_be"), (f"b{li}_wgate", f"{tp}_wg"),
                    ):
                        nodes.append(helper.make_node("Slice", [src, c_s, c_e, c_0_i64], [f"{dst}_sl"]))
                        nodes.append(helper.make_node("Squeeze", [f"{dst}_sl", c_0_i64], [dst]))

                # Exact O(1) recurrent delta-rule update:
                #   S_dec = S_cur * alpha[:, None, :]
                #   sk    = S_dec @ k[:, :, None]
                #   u     = w * v[:, :, None] - beta * sk
                #   S_new = S_dec + u @ k[:, None, :]
                #   o_t   = S_new @ q[:, :, None]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_al", c_1_i64], [f"{tp}_alu"]))        # [H, 1, Dh]
                nodes.append(helper.make_node("Mul", [S_cur, f"{tp}_alu"], [f"{tp}_Sdec"]))             # [H, Dh, Dh]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_k", c_2_i64_v], [f"{tp}_kcol"]))     # [H, Dh, 1]
                nodes.append(helper.make_node("MatMul", [f"{tp}_Sdec", f"{tp}_kcol"], [f"{tp}_sk"]))    # [H, Dh, 1]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_v", c_2_i64_v], [f"{tp}_vcol"]))     # [H, Dh, 1]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_be", c_2_i64_v], [f"{tp}_beu"]))     # [H, 1, 1]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_wg", c_2_i64_v], [f"{tp}_wgu"]))     # [H, 1, 1]
                nodes.append(helper.make_node("Mul", [f"{tp}_wgu", f"{tp}_vcol"], [f"{tp}_wv"]))
                nodes.append(helper.make_node("Mul", [f"{tp}_beu", f"{tp}_sk"], [f"{tp}_bsk"]))
                nodes.append(helper.make_node("Sub", [f"{tp}_wv", f"{tp}_bsk"], [f"{tp}_u"]))           # [H, Dh, 1]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_k", c_1_i64], [f"{tp}_krow"]))       # [H, 1, Dh]
                nodes.append(helper.make_node("Mul", [f"{tp}_u", f"{tp}_krow"], [f"{tp}_uk"]))          # [H, Dh, Dh]
                nodes.append(helper.make_node("Add", [f"{tp}_Sdec", f"{tp}_uk"], [f"{tp}_Snew"]))       # [H, Dh, Dh]

                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_q", c_2_i64_v], [f"{tp}_qcol"]))     # [H, Dh, 1]
                nodes.append(helper.make_node("MatMul", [f"{tp}_Snew", f"{tp}_qcol"], [f"{tp}_ocol"]))  # [H, Dh, 1]
                nodes.append(helper.make_node("Squeeze", [f"{tp}_ocol", c_2_i64_v], [f"{tp}_o"]))       # [H, Dh]
                nodes.append(helper.make_node("Unsqueeze", [f"{tp}_o", c_0_i64], [f"{tp}_ou"]))         # [1, H, Dh]
                o_steps.append(f"{tp}_ou")

                if kv_dtype == "float16":
                    nodes.append(helper.make_node("Cast", [f"{tp}_Snew"], [f"{tp}_Snew_f16"], to=TensorProto.FLOAT16))
                    nodes.append(helper.make_node("Unsqueeze", [f"{tp}_Snew_f16", c_0_i64], [f"{tp}_Sout"]))
                    s_out_steps.append(f"{tp}_Sout")
                    if ti + 1 < S:
                        # Exact FP16 roundtrip between t=0 and t=1 for 100% step1/step2 parity!
                        nodes.append(helper.make_node("Cast", [f"{tp}_Snew_f16"], [f"{tp}_Snext_rt"], to=TensorProto.FLOAT))
                        S_cur = f"{tp}_Snext_rt"
                else:
                    nodes.append(helper.make_node("Unsqueeze", [f"{tp}_Snew", c_0_i64], [f"{tp}_Sout"]))
                    s_out_steps.append(f"{tp}_Sout")
                    S_cur = f"{tp}_Snew"

            gdn2_out0_list.append(s_out_steps[0])
            if S == 2:
                gdn2_out1_list.append(s_out_steps[1])

            if S == 1:
                o_cat = o_steps[0]
            else:
                nodes.append(helper.make_node("Concat", o_steps, [f"b{li}_o_cat"], axis=0))
                o_cat = f"b{li}_o_cat"
            o_n = _add_rmsnorm(f"b{li}_onorm", o_cat, attn.o_norm.scale)
            o_cur = o_n
            if attn.g_proj is not None:
                nodes.append(helper.make_node("Reshape", [f"b{li}_g_raw", c_sh_S_Hg_1], [f"b{li}_gr"]))
                nodes.append(helper.make_node("Sigmoid", [f"b{li}_gr"], [f"b{li}_gsig"]))
                nodes.append(helper.make_node("Mul", [o_cur, f"b{li}_gsig"], [f"b{li}_og"]))
                o_cur = f"b{li}_og"
            nodes.append(helper.make_node("Reshape", [o_cur, c_sh_1_S_Dgdn], [f"b{li}_oflat"]))
            qo, so_w = q_weights_cache[f"b{li}_o"]
            d_attn = _add_mmnb(f"b{li}_o", f"b{li}_oflat", qo, so_w, bias_t=attn.o_proj.bias)
            nodes.append(helper.make_node("Add", [h_cur, d_attn], [f"h_post_attn_{li}"]))
        else:
            # Global SVFormer-KV + Canon-B GQA
            attn = blk.attn
            qq, sq = q_weights_cache[f"b{li}_q"]
            qk, sk = q_weights_cache[f"b{li}_k"]
            q_list, s_list = [qq, qk], [sq, sk]
            b_list = [torch.zeros(H * HD), torch.zeros(KV * HD)]
            sp_sz = [H * HD, KV * HD]
            sp_out = [f"b{li}_q_flat", f"b{li}_k_flat"]
            if not attn.share_v_from_first_global:
                qv, sv = q_weights_cache[f"b{li}_v"]
                q_list.append(qv); s_list.append(sv); b_list.append(torch.zeros(KV * HD)); sp_sz.append(KV * HD); sp_out.append(f"b{li}_v_flat")
            if attn.g_proj is not None:
                qg, sg = q_weights_cache[f"b{li}_g"]
                q_list.append(qg); s_list.append(sg)
                b_list.append(attn.g_proj.bias if attn.g_proj.bias is not None else torch.zeros(H))
                sp_sz.append(H); sp_out.append(f"b{li}_g_flat")

            has_bias = (attn.g_proj is not None) and (attn.g_proj.bias is not None)
            qkvg = _add_mmnb(
                f"b{li}_qkvg", h_n1,
                np.concatenate(q_list, axis=0), np.concatenate(s_list, axis=0),
                bias_t=(torch.cat([b.detach().float() for b in b_list], dim=0) if has_bias else None),
            )
            c_qkv_sp = _add_init(f"c_b{li}_qkv_sp", np.array(sp_sz, dtype=np.int64))
            nodes.append(helper.make_node("Split", [qkvg, c_qkv_sp], sp_out, axis=-1))

            q_flat, k_flat = f"b{li}_q_flat", f"b{li}_k_flat"
            v_flat = f"b{li}_v_flat" if not attn.share_v_from_first_global else None

            if attn.canon_b_q is not None and attn.canon_b_k is not None:
                q_flat, cbq_outs = _add_zero_transpose_conv_ring(f"b{li}_cbq", q_flat, conv_in_map[f"cbq_{li}"], attn.canon_b_q.weight, True, False)
                k_flat, cbk_outs = _add_zero_transpose_conv_ring(f"b{li}_cbk", k_flat, conv_in_map[f"cbk_{li}"], attn.canon_b_k.weight, True, False)
                conv_out0_list.extend([cbq_outs[0], cbk_outs[0]])
                if S == 2:
                    conv_out1_list.extend([cbq_outs[1], cbk_outs[1]])
                if attn.canon_b_v is not None and v_flat is not None:
                    v_flat, cbv_outs = _add_zero_transpose_conv_ring(f"b{li}_cbv", v_flat, conv_in_map[f"cbv_{li}"], attn.canon_b_v.weight, True, False)
                    conv_out0_list.append(cbv_outs[0])
                    if S == 2:
                        conv_out1_list.append(cbv_outs[1])

            if S == 1:
                nodes.append(helper.make_node("Reshape", [q_flat, c_sh_S_H_HD], [f"b{li}_q_pre"]))
                nodes.append(helper.make_node("Reshape", [k_flat, c_sh_S_KV_HD], [f"b{li}_k_pre"]))
                if v_flat is not None:
                    nodes.append(helper.make_node("Reshape", [v_flat, c_sh_S_KV_HD], [f"b{li}_v_use"]))
            else:
                nodes.append(helper.make_node("Reshape", [q_flat, c_sh_S_H_HD], [f"b{li}_q_sh"]))
                nodes.append(helper.make_node("Transpose", [f"b{li}_q_sh"], [f"b{li}_q_pre"], perm=[1, 0, 2]))
                nodes.append(helper.make_node("Reshape", [k_flat, c_sh_S_KV_HD], [f"b{li}_k_sh"]))
                nodes.append(helper.make_node("Transpose", [f"b{li}_k_sh"], [f"b{li}_k_pre"], perm=[1, 0, 2]))
                if v_flat is not None:
                    nodes.append(helper.make_node("Reshape", [v_flat, c_sh_S_KV_HD], [f"b{li}_v_sh"]))
                    nodes.append(helper.make_node("Transpose", [f"b{li}_v_sh"], [f"b{li}_v_use"], perm=[1, 0, 2]))

            q_r, k_r = f"b{li}_q_pre", f"b{li}_k_pre"
            if attn.use_rope:
                assert cos_use is not None and sin_use is not None
                for tag, inp in (("q", q_r), ("k", k_r)):
                    p1, p2 = f"b{li}_{tag}1", f"b{li}_{tag}2"
                    nodes.append(helper.make_node("Split", [inp, c_h2_sp], [p1, p2], axis=-1))
                    nodes.append(helper.make_node("Mul", [p1, cos_use], [f"b{li}_{tag}1c"]))
                    nodes.append(helper.make_node("Mul", [p2, sin_use], [f"b{li}_{tag}2s"]))
                    nodes.append(helper.make_node("Sub", [f"b{li}_{tag}1c", f"b{li}_{tag}2s"], [f"b{li}_{tag}r1"]))
                    nodes.append(helper.make_node("Mul", [p2, cos_use], [f"b{li}_{tag}2c"]))
                    nodes.append(helper.make_node("Mul", [p1, sin_use], [f"b{li}_{tag}1s"]))
                    nodes.append(helper.make_node("Add", [f"b{li}_{tag}2c", f"b{li}_{tag}1s"], [f"b{li}_{tag}r2"]))
                    nodes.append(helper.make_node("Concat", [f"b{li}_{tag}r1", f"b{li}_{tag}r2"], [f"b{li}_{tag}_rot"], axis=-1))
                q_r, k_r = f"b{li}_q_rot", f"b{li}_k_rot"

            q_n = _add_rmsnorm(f"b{li}_qn", q_r, attn.q_norm.scale)
            k_n = _add_rmsnorm(f"b{li}_kn", k_r, attn.k_norm.scale)

            kv_out_shape = [KV, HD] if S == 1 else [KV, S, HD]
            if kv_dtype == "float16":
                nodes.append(helper.make_node("Cast", [k_n], [f"new_k_{li}"], to=TensorProto.FLOAT16))
                nodes.append(helper.make_node("Cast", [f"new_k_{li}"], [f"b{li}_kn_rt"], to=TensorProto.FLOAT))
                k_for_attn = f"b{li}_kn_rt"
            else:
                nodes.append(helper.make_node("Identity", [k_n], [f"new_k_{li}"]))
                k_for_attn = k_n
            graph_outputs.append(helper.make_tensor_value_info(f"new_k_{li}", kv_proto_dt, kv_out_shape))

            v_heads: list[str] = []
            if not attn.share_v_from_first_global:
                v_n = f"b{li}_v_use"
                if kv_dtype == "float16":
                    nodes.append(helper.make_node("Cast", [v_n], [f"new_v_{li}"], to=TensorProto.FLOAT16))
                    nodes.append(helper.make_node("Cast", [f"new_v_{li}"], [f"b{li}_vn_rt"], to=TensorProto.FLOAT))
                    v_for_attn = f"b{li}_vn_rt"
                else:
                    nodes.append(helper.make_node("Identity", [v_n], [f"new_v_{li}"]))
                    v_for_attn = v_n
                graph_outputs.append(helper.make_tensor_value_info(f"new_v_{li}", kv_proto_dt, kv_out_shape))
                v_heads = [f"b{li}_vn_h{h}" for h in range(KV)]
                nodes.append(helper.make_node("Split", [v_for_attn, c_kv_sp], v_heads, axis=0))
                if S == 2:
                    v_heads_2d = []
                    for h in range(KV):
                        nodes.append(helper.make_node("Squeeze", [v_heads[h], c_0_i64], [f"b{li}_vn2d_h{h}"]))
                        v_heads_2d.append(f"b{li}_vn2d_h{h}")
                    v_heads = v_heads_2d
                if li == m.first_global_layer:
                    first_global_v_new_names = list(v_heads)
            else:
                v_heads = list(first_global_v_new_names)

            q_heads = [f"b{li}_q_g{h}" for h in range(KV)]
            k_heads = [f"b{li}_kn_h{h}" for h in range(KV)]
            nodes.append(helper.make_node("Split", [q_n, c_q_gqa_sp], q_heads, axis=0))
            nodes.append(helper.make_node("Split", [k_for_attn, c_kv_sp], k_heads, axis=0))
            if S == 2:
                k_heads_2d = []
                for h in range(KV):
                    nodes.append(helper.make_node("Squeeze", [k_heads[h], c_0_i64], [f"b{li}_kn2d_h{h}"]))
                    k_heads_2d.append(f"b{li}_kn2d_h{h}")
                k_heads = k_heads_2d

            av_parts: list[str] = []
            for h in range(KV):
                pk_in = f"past_k_{li}_h{h}"
                dim_sym = f"L_{li}"
                graph_inputs.append(helper.make_tensor_value_info(pk_in, kv_proto_dt, [dim_sym, HD]))
                if kv_dtype == "float16":
                    nodes.append(helper.make_node("Cast", [pk_in], [f"b{li}_pkf_h{h}"], to=TensorProto.FLOAT))
                    pk_f = f"b{li}_pkf_h{h}"
                else:
                    pk_f = pk_in

                if not attn.share_v_from_first_global:
                    pv_in = f"past_v_{li}_h{h}"
                    graph_inputs.append(helper.make_tensor_value_info(pv_in, kv_proto_dt, [dim_sym, HD]))
                    if kv_dtype == "float16":
                        nodes.append(helper.make_node("Cast", [pv_in], [f"b{li}_pvf_h{h}"], to=TensorProto.FLOAT))
                        pv_f = f"b{li}_pvf_h{h}"
                    else:
                        pv_f = pv_in
                    if li == m.first_global_layer:
                        first_global_v_past_names.append(pv_f)
                else:
                    pv_f = first_global_v_past_names[h]

                nodes.append(helper.make_node("Transpose", [pk_f], [f"b{li}_pkt_h{h}"], perm=[1, 0]))
                nodes.append(helper.make_node("MatMul", [q_heads[h], f"b{li}_pkt_h{h}"], [f"b{li}_sp_h{h}"]))
                nodes.append(helper.make_node("Transpose", [k_heads[h]], [f"b{li}_knt_h{h}"], perm=[1, 0]))
                nodes.append(helper.make_node("MatMul", [q_heads[h], f"b{li}_knt_h{h}"], [f"b{li}_sn_h{h}"]))

                sp_use, sn_use = f"b{li}_sp_h{h}", f"b{li}_sn_h{h}"
                if S == 2:
                    nodes.append(helper.make_node("Add", [sn_use, c_causal_2x2], [f"b{li}_snm_h{h}"]))
                    sn_use = f"b{li}_snm_h{h}"

                nodes.append(helper.make_node("Concat", [sp_use, sn_use], [f"b{li}_sraw_h{h}"], axis=-1))
                nodes.append(helper.make_node("Mul", [f"b{li}_sraw_h{h}", c_inv_sqrt_hd], [f"b{li}_sc_h{h}"]))
                nodes.append(helper.make_node("Softmax", [f"b{li}_sc_h{h}"], [f"b{li}_pr_h{h}"], axis=-1))

                nodes.append(helper.make_node("Shape", [pk_f], [f"b{li}_spsh_h{h}"]))
                nodes.append(helper.make_node("Gather", [f"b{li}_spsh_h{h}", c_0_i64], [f"b{li}_lpg_h{h}"], axis=0))
                c_s_vec = c_1_i64 if S == 1 else c_2_i64_v
                nodes.append(helper.make_node("Concat", [f"b{li}_lpg_h{h}", c_s_vec], [f"b{li}_prsp_h{h}"], axis=0))
                nodes.append(helper.make_node("Split", [f"b{li}_pr_h{h}", f"b{li}_prsp_h{h}"], [f"b{li}_pp_h{h}", f"b{li}_pn_h{h}"], axis=-1))
                nodes.append(helper.make_node("MatMul", [f"b{li}_pp_h{h}", pv_f], [f"b{li}_avp_h{h}"]))
                nodes.append(helper.make_node("MatMul", [f"b{li}_pn_h{h}", v_heads[h]], [f"b{li}_avn_h{h}"]))
                nodes.append(helper.make_node("Add", [f"b{li}_avp_h{h}", f"b{li}_avn_h{h}"], [f"b{li}_av_h{h}"]))
                av_parts.append(f"b{li}_av_h{h}")

            nodes.append(helper.make_node("Concat", av_parts, [f"b{li}_av_all"], axis=0))
            av_cur = f"b{li}_av_all"
            if attn.g_proj is not None:
                nodes.append(helper.make_node("Sigmoid", [f"b{li}_g_flat"], [f"b{li}_g_sig"]))
                if S == 1:
                    nodes.append(helper.make_node("Reshape", [f"b{li}_g_sig", c_sh_g], [f"b{li}_g_use"]))
                else:
                    nodes.append(helper.make_node("Transpose", [f"b{li}_g_sig"], [f"b{li}_g_use"], perm=[2, 1, 0]))
                nodes.append(helper.make_node("Mul", [av_cur, f"b{li}_g_use"], [f"b{li}_av_g"]))
                av_cur = f"b{li}_av_g"

            if S == 2:
                nodes.append(helper.make_node("Transpose", [av_cur], [f"b{li}_av_t"], perm=[1, 0, 2]))
                av_cur = f"b{li}_av_t"
            nodes.append(helper.make_node("Reshape", [av_cur, c_sh_1_S_D], [f"b{li}_av_flat"]))

            qo, so_w = q_weights_cache[f"b{li}_o"]
            d_attn = _add_mmnb(f"b{li}_o", f"b{li}_av_flat", qo, so_w, bias_t=attn.o_proj.bias)
            nodes.append(helper.make_node("Add", [h_cur, d_attn], [f"h_post_attn_{li}"]))

        # SwiGLU MLP sublayer
        h_n2 = _add_rmsnorm(f"b{li}_n2", f"h_post_attn_{li}", blk.norm2.scale)
        sh2 = getattr(blk, "folded_sh2", None)
        if sh2 is not None:
            sh2_n = _add_f16_cast(f"b{li}_sh2", sh2.view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Add", [h_n2, sh2_n], [f"b{li}_h2_sh"]))
            h_n2 = f"b{li}_h2_sh"
        if blk.canon_c is not None:
            h_n2, cc_outs = _add_zero_transpose_conv_ring(f"b{li}_cc", h_n2, conv_in_map[f"cc_{li}"], blk.canon_c.weight, True, False)
            conv_out0_list.append(cc_outs[0])
            if S == 2:
                conv_out1_list.append(cc_outs[1])

        q_gt, s_gt = q_weights_cache[f"b{li}_gate"]
        q_up, s_up = q_weights_cache[f"b{li}_up"]
        gu = _add_mmnb(f"b{li}_gu", h_n2, np.concatenate([q_gt, q_up], axis=0), np.concatenate([s_gt, s_up], axis=0))
        c_gu_sp = _add_init(f"c_b{li}_gu_sp", np.array([MLP, MLP], dtype=np.int64))
        nodes.append(helper.make_node("Split", [gu, c_gu_sp], [f"b{li}_gate", f"b{li}_up"], axis=-1))
        gate_act = _add_silu(f"b{li}_gact", f"b{li}_gate")
        nodes.append(helper.make_node("Mul", [gate_act, f"b{li}_up"], [f"b{li}_mid"]))
        mid_cur = f"b{li}_mid"

        if blk.mlp.canon_d is not None:
            mid_cur, cd_outs = _add_zero_transpose_conv_ring(f"b{li}_cd", mid_cur, conv_in_map[f"cd_{li}"], blk.mlp.canon_d.weight, True, False)
            conv_out0_list.append(cd_outs[0])
            if S == 2:
                conv_out1_list.append(cd_outs[1])

        q_dn, s_dn = q_weights_cache[f"b{li}_down"]
        d_mlp = _add_mmnb(f"b{li}_down", mid_cur, q_dn, s_dn, bias_t=blk.mlp.w_down.bias)
        nodes.append(helper.make_node("Add", [f"h_post_attn_{li}", d_mlp], [f"h_post_mlp_{li}"]))
        h_cur = f"h_post_mlp_{li}"

    # Final RMSNorm + tied lm_head
    h_final = _add_rmsnorm("final_norm", h_cur, m.final_norm.scale)
    nodes.append(
        helper.make_node(
            "MatMulNBits",
            [h_final, emb_B_name, "tok_emb_sflat"],
            ["logits"],
            domain="com.microsoft",
            K=D, N=V, bits=4, block_size=BS, accuracy_level=int(accuracy_level),
        )
    )

    # Emit packed states for S=1
    if S == 1:
        if conv_total_c > 0:
            nodes.append(helper.make_node("Concat", conv_out0_list, ["new_conv_state"], axis=1))
            graph_outputs.append(helper.make_tensor_value_info("new_conv_state", TensorProto.FLOAT, [g6p.canon_kernel - 1, conv_total_c]))
        if n_gdn2 > 0:
            nodes.append(helper.make_node("Concat", gdn2_out0_list, ["new_gdn2_state"], axis=0))
            graph_outputs.append(helper.make_tensor_value_info("new_gdn2_state", kv_proto_dt, [n_gdn2, H_gdn, Dh_gdn, Dh_gdn]))

    # In-graph 2-token Soft-MTP verifier + state rollback + single-shot drafter
    if S == 2 and include_soft_mtp_spec and m.soft_mtp is not None:
        mtp = m.soft_mtp
        nodes.append(helper.make_node("ArgMax", ["logits"], ["v_both"], axis=-1, keepdims=0))
        nodes.append(helper.make_node("Slice", ["v_both", c_0_i64, c_1_i64, c_1_i64], ["v1_2d"]))
        nodes.append(helper.make_node("Slice", ["v_both", c_1_i64, c_2_i64_v, c_1_i64], ["v2_2d"]))
        nodes.append(helper.make_node("Slice", [tok_in_name, c_1_i64, c_2_i64_v, c_1_i64], ["d2_in_2d"]))
        nodes.append(helper.make_node("Equal", ["d2_in_2d", "v1_2d"], ["accepted_2d"]))
        nodes.append(helper.make_node("Where", ["accepted_2d", "v2_2d", "v1_2d"], ["next_d1_2d"]))

        if conv_total_c > 0:
            nodes.append(helper.make_node("Concat", conv_out0_list, ["conv_st_0"], axis=1))
            nodes.append(helper.make_node("Concat", conv_out1_list, ["conv_st_1"], axis=1))
            nodes.append(helper.make_node("Where", ["accepted_2d", "conv_st_1", "conv_st_0"], ["new_conv_state"]))
            graph_outputs.append(helper.make_tensor_value_info("new_conv_state", TensorProto.FLOAT, [g6p.canon_kernel - 1, conv_total_c]))

        if n_gdn2 > 0:
            nodes.append(helper.make_node("Concat", gdn2_out0_list, ["gdn2_st_0"], axis=0))
            nodes.append(helper.make_node("Concat", gdn2_out1_list, ["gdn2_st_1"], axis=0))
            nodes.append(helper.make_node("Unsqueeze", ["accepted_2d", c_neg1_i64], ["acc_3d_g"]))
            nodes.append(helper.make_node("Unsqueeze", ["acc_3d_g", c_neg1_i64], ["acc_4d_g"]))
            nodes.append(helper.make_node("Where", ["acc_4d_g", "gdn2_st_1", "gdn2_st_0"], ["new_gdn2_state"]))
            graph_outputs.append(helper.make_tensor_value_info("new_gdn2_state", kv_proto_dt, [n_gdn2, H_gdn, Dh_gdn, Dh_gdn]))

        for lkey, b0, b1 in engram_buf_pairs:
            out_n = f"new_conv_buf_L{lkey}"
            nodes.append(helper.make_node("Where", ["accepted_2d", b1, b0], [out_n]))
            graph_outputs.append(helper.make_tensor_value_info(out_n, TensorProto.FLOAT, [int(cfg.engram_conv_kernel) - 1, D]))

        nodes.append(helper.make_node("Slice", [h_final, c_0_i64, c_1_i64, c_1_i64], ["h_0_sel"]))
        nodes.append(helper.make_node("Slice", [h_final, c_1_i64, c_2_i64_v, c_1_i64], ["h_1_sel"]))
        nodes.append(helper.make_node("Unsqueeze", ["accepted_2d", c_neg1_i64], ["acc_3d"]))
        nodes.append(helper.make_node("Where", ["acc_3d", "h_1_sel", "h_0_sel"], ["mtp_h_in"]))

        nodes.append(helper.make_node("Slice", ["logits", c_0_i64, c_1_i64, c_1_i64], ["lg_0_sel"]))
        nodes.append(helper.make_node("Slice", ["logits", c_1_i64, c_2_i64_v, c_1_i64], ["lg_1_sel"]))
        nodes.append(helper.make_node("Where", ["acc_3d", "lg_1_sel", "lg_0_sel"], ["mtp_lg_in"]))

        c_k8 = _add_init("c_mtp_k8", np.array([8], dtype=np.int64))
        c_sh_1_8 = _add_init("c_sh_1_8", np.array([1, 8], dtype=np.int64))
        c_sh_1_8_blk_bs = _add_init("c_sh_1_8_blk_bs", np.array([1, 8, D // BS, BS], dtype=np.int64))
        c_sh_1_8_D = _add_init("c_sh_1_8_D", np.array([1, 8, D], dtype=np.int64))
        nodes.append(helper.make_node("Softmax", ["mtp_lg_in"], ["mtp_p1"], axis=-1))
        nodes.append(helper.make_node("TopK", ["mtp_p1", c_k8], ["mtp_top_p", "mtp_top_idx"], axis=-1))
        nodes.append(helper.make_node("ReduceSum", ["mtp_top_p", c_neg1_i64], ["mtp_top_sum"], keepdims=1))
        nodes.append(helper.make_node("Div", ["mtp_top_p", "mtp_top_sum"], ["mtp_top_pn"]))
        nodes.append(helper.make_node("Reshape", ["mtp_top_idx", c_sh_1_8], ["mtp_top_idx2"]))
        e_top8 = _add_emb_gather("mtp_etop", "mtp_top_idx2", c_sh_1_8_blk_bs, c_sh_1_8_D)
        nodes.append(helper.make_node("MatMul", ["mtp_top_pn", e_top8], ["mtp_e_soft"]))

        nodes.append(helper.make_node("Slice", ["mtp_top_p", c_0_i64, c_1_i64, c_2_i64_v], ["mtp_pmax"]))
        e_draft = _add_emb_gather("mtp_edraft", "next_d1_2d", c_sh_1_1_blk_bs, c_sh_1_1_D)
        nodes.append(helper.make_node("Sub", [c_one_f32, "mtp_pmax"], ["mtp_1mp"]))
        nodes.append(helper.make_node("Mul", ["mtp_pmax", e_draft], ["mtp_eh_w"]))
        nodes.append(helper.make_node("Mul", ["mtp_1mp", "mtp_e_soft"], ["mtp_es_w"]))
        nodes.append(helper.make_node("Add", ["mtp_eh_w", "mtp_es_w"], ["mtp_e_in"]))

        nh = _add_rmsnorm("mtp_nh", "mtp_h_in", mtp.norm_h.scale)
        ne = _add_rmsnorm("mtp_ne", "mtp_e_in", mtp.norm_e.scale)
        nodes.append(helper.make_node("Add", [nh, ne], ["mtp_z"]))
        q_mg, s_mg = q_weights_cache["mtp_gate"]
        q_mu, s_mu = q_weights_cache["mtp_up"]
        mtp_h_dim = int(mtp.mlp.w_gate.out_features)
        m_gu = _add_mmnb("mtp_gu", "mtp_z", np.concatenate([q_mg, q_mu], axis=0), np.concatenate([s_mg, s_mu], axis=0))
        c_mgu_sp = _add_init("c_mtp_gu_sp", np.array([mtp_h_dim, mtp_h_dim], dtype=np.int64))
        nodes.append(helper.make_node("Split", [m_gu, c_mgu_sp], ["mtp_g", "mtp_u"], axis=-1))
        m_ga = _add_silu("mtp_gact", "mtp_g")
        nodes.append(helper.make_node("Mul", [m_ga, "mtp_u"], ["mtp_mid"]))
        q_md, s_md = q_weights_cache["mtp_down"]
        m_dn = _add_mmnb("mtp_down", "mtp_mid", q_md, s_md)
        nodes.append(helper.make_node("Add", ["mtp_z", m_dn], ["mtp_z2"]))
        m_out = _add_rmsnorm("mtp_outn", "mtp_z2", mtp.out_norm.scale)
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [m_out, emb_B_name, "tok_emb_sflat"],
                ["mtp_logits"],
                domain="com.microsoft",
                K=D, N=V, bits=4, block_size=BS, accuracy_level=int(accuracy_level),
            )
        )
        nodes.append(helper.make_node("ArgMax", ["mtp_logits"], ["next_d2_2d"], axis=-1, keepdims=0))
        nodes.append(helper.make_node("Reshape", ["accepted_2d", c_1_i64], ["accepted"]))
        nodes.append(helper.make_node("Reshape", ["next_d1_2d", c_1_i64], ["next_d1"]))
        nodes.append(helper.make_node("Reshape", ["next_d2_2d", c_1_i64], ["next_d2"]))
        graph_outputs.append(helper.make_tensor_value_info("accepted", TensorProto.BOOL, [1]))
        graph_outputs.append(helper.make_tensor_value_info("next_d1", TensorProto.INT64, [1]))
        graph_outputs.append(helper.make_tensor_value_info("next_d2", TensorProto.INT64, [1]))

    graph = helper.make_graph(
        nodes,
        f"gate6p_{model_name}_step{S}_w4a8",
        graph_inputs,
        graph_outputs,
        initializer=inits,
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx_model.ir_version = 9
    return onnx_model


def export_gate6p_onnx_bundle(
    model_name: str,
    raw_model: Gate6PLM,
    bundle_dir: Path,
    block_size: int = 32,
    accuracy_level: int = 4,
    max_pos: int = 8400,
    kv_dtype: str = "float16",
    export_step2_spec: bool = True,
) -> tuple[Gate6PLM, dict[str, Any]]:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    m = _fold_direct_ag_6p(raw_model)
    engram_info = _export_engram_int4_6p(m, bundle_dir)

    q_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _q_and_replace(key: str, w_param: torch.Tensor) -> None:
        q_i, s_16, w_deq = _quantize_weight_sym_int4_bs(w_param, block_size=block_size)
        with torch.no_grad():
            w_param.copy_(w_deq)
        q_cache[key] = (q_i, s_16)

    _q_and_replace("tok_emb", m.tok_emb.weight)
    for li, blk in enumerate(m.blocks):
        lkey = str(li)
        if lkey in m.engram_modules:
            _q_and_replace(f"eng_{li}_k", m.engram_modules[lkey].w_k.weight)
            _q_and_replace(f"eng_{li}_v", m.engram_modules[lkey].w_v.weight)
        if blk.is_gdn2:
            assert isinstance(blk.attn, GatedDeltaNet2Layer)
            _q_and_replace(f"b{li}_q", blk.attn.q_proj.weight)
            _q_and_replace(f"b{li}_k", blk.attn.k_proj.weight)
            _q_and_replace(f"b{li}_v", blk.attn.v_proj.weight)
            _q_and_replace(f"b{li}_adown", blk.attn.a_down.weight)
            _q_and_replace(f"b{li}_aup", blk.attn.a_up.weight)
            _q_and_replace(f"b{li}_beta", blk.attn.beta_proj.weight)
            _q_and_replace(f"b{li}_w", blk.attn.w_proj.weight)
            if blk.attn.g_proj is not None:
                _q_and_replace(f"b{li}_g", blk.attn.g_proj.weight)
            _q_and_replace(f"b{li}_o", blk.attn.o_proj.weight)
        else:
            _q_and_replace(f"b{li}_q", blk.attn.q_proj.weight)
            _q_and_replace(f"b{li}_k", blk.attn.k_proj.weight)
            if not blk.attn.share_v_from_first_global:
                assert blk.attn.v_proj is not None
                _q_and_replace(f"b{li}_v", blk.attn.v_proj.weight)
            if blk.attn.g_proj is not None:
                _q_and_replace(f"b{li}_g", blk.attn.g_proj.weight)
            _q_and_replace(f"b{li}_o", blk.attn.o_proj.weight)
        _q_and_replace(f"b{li}_gate", blk.mlp.w_gate.weight)
        _q_and_replace(f"b{li}_up", blk.mlp.w_up.weight)
        _q_and_replace(f"b{li}_down", blk.mlp.w_down.weight)

    if export_step2_spec and m.soft_mtp is not None:
        _q_and_replace("mtp_gate", m.soft_mtp.mlp.w_gate.weight)
        _q_and_replace("mtp_up", m.soft_mtp.mlp.w_up.weight)
        _q_and_replace("mtp_down", m.soft_mtp.mlp.w_down.weight)

    _, conv_total_c = _compute_conv_ring_layout_6p(m)
    gdn2_layers = [li for li, blk in enumerate(m.blocks) if blk.is_gdn2]
    any_rope = any((not blk.is_gdn2) and blk.attn.use_rope for blk in m.blocks)

    m1 = _build_onnx_graph_6p(
        m, q_cache, model_name, seq_step=1, block_size=block_size,
        accuracy_level=accuracy_level, max_pos=max_pos, kv_dtype=kv_dtype, include_soft_mtp_spec=False,
    )
    fn1 = f"{model_name}_step1_w4a8.onnx"
    p1 = bundle_dir / fn1
    onnx.save(m1, str(p1))

    fn2 = None
    p2_bytes = 0
    if export_step2_spec and m.soft_mtp is not None:
        m2 = _build_onnx_graph_6p(
            m, q_cache, model_name, seq_step=2, block_size=block_size,
            accuracy_level=accuracy_level, max_pos=max_pos, kv_dtype=kv_dtype, include_soft_mtp_spec=True,
        )
        fn2 = f"{model_name}_step2_spec_w4a8.onnx"
        p2 = bundle_dir / fn2
        onnx.save(m2, str(p2))
        p2_bytes = int(p2.stat().st_size)

    cfg = m.cfg
    g6p = m.g6p_cfg
    decode_meta = {
        "model_name": model_name,
        "onnx_step1_filename": fn1,
        "onnx_step2_filename": fn2,
        "engram_bin_filename": engram_info["bin_filename"] if engram_info else None,
        "engram_meta_filename": engram_info["meta_filename"] if engram_info else None,
        "dim": int(cfg.dim),
        "layers": int(cfg.layers),
        "heads": int(cfg.heads),
        "kv_heads": int(cfg.kv_heads),
        "head_dim": int(cfg.head_dim),
        "mlp_hidden": int(cfg.mlp_hidden),
        "vocab_size": int(cfg.vocab_size),
        "is_gdn2_layers": [bool(blk.is_gdn2) for blk in m.blocks],
        "n_gdn2_layers": len(gdn2_layers),
        "gdn2_heads": int(g6p.gdn2_heads),
        "gdn2_head_dim": int(g6p.gdn2_head_dim),
        "layer_windows": [0 if blk.is_gdn2 else int(blk.attn.window_size) for blk in m.blocks],
        "share_v_layers": [False if blk.is_gdn2 else bool(blk.attn.share_v_from_first_global) for blk in m.blocks],
        "first_global_layer": m.first_global_layer,
        "any_rope": bool(any_rope),
        "conv_kernel": int(g6p.canon_kernel),
        "conv_total_channels": int(conv_total_c),
        "engram_layers": [str(l) for l in cfg.engram_layers] if cfg.use_engram else [],
        "engram_conv_kernel": int(cfg.engram_conv_kernel),
        "block_size": int(block_size),
        "accuracy_level": int(accuracy_level),
        "kv_dtype": kv_dtype,
        "step1_onnx_bytes": int(p1.stat().st_size),
        "step1_onnx_mib": round(p1.stat().st_size / 1048576.0, 4),
        "step2_onnx_bytes": int(p2_bytes),
        "step2_onnx_mib": round(p2_bytes / 1048576.0, 4),
        "engram_bin_bytes": engram_info["bin_bytes"] if engram_info else 0,
        "engram_bin_mib": engram_info["bin_mib"] if engram_info else 0.0,
    }
    dump_json_strict(bundle_dir / "decode_meta.json", decode_meta)
    return m, decode_meta


@torch.no_grad()
def _forward_folded_ref_6p(m_folded: Gate6PLM, tokens: torch.Tensor) -> torch.Tensor:
    m_folded.eval()
    B, T = tokens.shape
    emb_w = m_folded.tok_emb.weight
    h = torch.nn.functional.embedding(tokens, emb_w)
    cos, sin = m_folded._get_rope(T, tokens.device)
    qctx = m_folded.quant_ctx("none")

    v_local_0 = None
    v_global_0 = None
    for l, blk in enumerate(m_folded.blocks):
        key = str(l)
        if key in m_folded.engram_modules:
            h = m_folded.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=None)
        h1 = blk.norm1(h)
        sh1 = getattr(blk, "folded_sh1", None)
        if sh1 is not None:
            h1 = h1 + sh1.view(1, 1, -1).to(h1.device, h1.dtype)
        if blk.canon_a is not None:
            h1 = blk.canon_a(h1, None)
        v_ref = v_global_0 if blk.is_global else v_local_0
        a_out, v_first = blk.attn(h1, cos, sin, None, v_ref=v_ref)
        if v_first is not None:
            if blk.is_global:
                v_global_0 = v_first
            else:
                v_local_0 = v_first
        h = h + a_out
        h2 = blk.norm2(h)
        sh2 = getattr(blk, "folded_sh2", None)
        if sh2 is not None:
            h2 = h2 + sh2.view(1, 1, -1).to(h2.device, h2.dtype)
        if blk.canon_c is not None:
            h2 = blk.canon_c(h2, None)
        h = h + blk.mlp(h2, None)
    h = m_folded.final_norm(h)
    return torch.nn.functional.linear(h, emb_w)


def verify_onnx_w4a8_parity_6p(
    ref_folded_model: Gate6PLM,
    bundle_dir: Path,
    seq_len: int = 80,
    seed: int = 202675,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    toks = torch.randint(1, ref_folded_model.cfg.vocab_size, (1, seq_len), generator=g)
    ref_lg = _forward_folded_ref_6p(ref_folded_model, toks).numpy()

    tmp_tok_p = bundle_dir / "_parity_toks.npy"
    tmp_out_p = bundle_dir / "_parity_onnx_logits.npy"
    np.save(str(tmp_tok_p), toks[0].numpy().astype(np.int64))

    script = (
        "import sys, numpy as np; from pathlib import Path; "
        "from math_for_llms.phase6.gate6p_onnx_runtime import PureOnnxGate6PDecoder, assert_zero_pytorch_loaded; "
        "assert_zero_pytorch_loaded(); "
        f"dec = PureOnnxGate6PDecoder(Path({str(bundle_dir)!r}), intra_op_num_threads=4, load_step2=False); "
        f"toks = np.load({str(tmp_tok_p)!r}); "
        "outs = [dec.step1(int(t)) for t in toks]; "
        "arr = np.concatenate(outs, axis=1); "
        f"np.save({str(tmp_out_p)!r}, arr); "
        "assert_zero_pytorch_loaded()"
    )
    subprocess.check_call([sys.executable, "-c", script])
    onnx_lg = np.load(str(tmp_out_p))
    tmp_tok_p.unlink(missing_ok=True)
    tmp_out_p.unlink(missing_ok=True)

    diff = np.abs(ref_lg - onnx_lg)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    top1_agree = float(np.mean(ref_lg.argmax(axis=-1) == onnx_lg.argmax(axis=-1)) * 100.0)
    return {
        "seq_len_tested": int(seq_len),
        "max_abs_logit_diff": round(max_diff, 5),
        "mean_abs_logit_diff": round(mean_diff, 6),
        "top1_agree_pct": round(top1_agree, 2),
        "pass": bool(mean_diff < 0.05 and top1_agree >= 90.0),
    }


def run_zero_pytorch_onnx_benchmark_6p(
    v4_dir: Path,
    prefixes: list[list[int]],
    out_json: Path,
    contexts: tuple[int, ...] = (512, 2048, 4096, 8192),
    threads: tuple[int, ...] = (1, 4),
    decode_tokens: int = 48,
    repeats: int = 3,
) -> dict[str, Any]:
    pref_path = v4_dir / "_real_prefixes.json"
    pref_path.write_text(json.dumps(prefixes), encoding="utf-8")
    cmd = [
        sys.executable,
        "-m", "math_for_llms.phase6.gate6p_onnx_runtime",
        "--v4-dir", str(v4_dir),
        "--prefixes-json", str(pref_path),
        "--out-json", str(out_json),
        "--contexts", ",".join(str(c) for c in contexts),
        "--threads", ",".join(str(t) for t in threads),
        "--decode-tokens", str(decode_tokens),
        "--repeats", str(repeats),
    ]
    subprocess.check_call(cmd)
    pref_path.unlink(missing_ok=True)
    return json.loads(out_json.read_text(encoding="utf-8"))
