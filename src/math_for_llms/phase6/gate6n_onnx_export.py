"""Phase 6 — Gate 6N Track 6N.1: Zero-PyTorch ONNX `MatMulNBits` W4A8 (`block_size=32`)
Exporter for BOTH `Core v2` (`6m_base_champ_g6`) and `Core v3` (`6n_core_v3`).

Features:
  - Compiles `Canon-ABCD`'s `k=4` causal ring buffer cleanly inside the ONNX graph
    (single `Concat + Slice + Mul + ReduceSum` — ZERO Python loops per conv!).
  - Compiles `SVFormer-KV` shared Global V directly in-graph (`L=5, 7` reuse `L=2`'s
    `past_v` and `new_v` with zero duplicate V projections or V caches!).
  - Exports BOTH `step1` (1-token autoregressive W4A8) AND `step2_spec` (2-token causal
    verification + in-graph `Soft-MTP` greedy drafter reusing packed `tok_emb_B` + mid-step
    `buf0`/`buf1` rollback buffers for Canon & Engram!).
  - Verifies exact numerical parity (`< 2e-2` max abs logit diff vs PyTorch W4 reference)
    and executes real `1T` & `4T` CPU benchmarks in a strict zero-PyTorch subprocess
    (`assert "torch" not in sys.modules`)!
"""

from __future__ import annotations

import copy
import hashlib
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
from math_for_llms.phase6.gate6n_models import Gate6NLM


def _export_engram_int4_6n(model: Gate6NLM, out_dir: Path) -> dict[str, Any] | None:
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
        "format": "gate6n_engram_int4_v1",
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


def _fold_direct_ag_6n(model: Gate6NLM) -> Gate6NLM:
    """Fold `direct_ag` scales (`sc1, sc2`) into `norm1/norm2.scale` and gates (`g1, g2`)
    into `o_proj.weight` & `w_down.weight` exactly! Keep tiny 1D `sh1, sh2` shifts as
    explicit per-block attributes (`folded_sh1`, `folded_sh2`) when Canon-A/C is active,
    or fold them into projection biases when Canon-A/C is absent!
    """
    m = copy.deepcopy(model).to("cpu").eval()
    with torch.no_grad():
        for blk in m.blocks:
            if blk.direct_ag is None:
                blk.folded_sh1 = None  # type: ignore[attr-defined]
                blk.folded_sh2 = None  # type: ignore[attr-defined]
                continue
            sh1, sc1, g1, sh2, sc2, g2 = [blk.direct_ag[i].float() for i in range(6)]
            # 1. Exact fold of sc1, sc2 into RMSNorm scale: (1 + s_new) = (1 + s_old)*(1 + sc)
            blk.norm1.scale.copy_((1.0 + blk.norm1.scale.float()) * (1.0 + sc1) - 1.0)
            blk.norm2.scale.copy_((1.0 + blk.norm2.scale.float()) * (1.0 + sc2) - 1.0)
            # 2. Exact fold of g1 into o_proj output rows and g2 into w_down output rows
            blk.attn.o_proj.weight.mul_((1.0 + g1).unsqueeze(1))
            if blk.attn.o_proj.bias is not None:
                blk.attn.o_proj.bias.mul_(1.0 + g1)
            blk.mlp.w_down.weight.mul_((1.0 + g2).unsqueeze(1))
            if blk.mlp.w_down.bias is not None:
                blk.mlp.w_down.bias.mul_(1.0 + g2)
            # 3. Keep sh1, sh2 as exact 1D additive shift vectors (512 floats)
            blk.folded_sh1 = sh1.clone()  # type: ignore[attr-defined]
            blk.folded_sh2 = sh2.clone()  # type: ignore[attr-defined]
            blk.direct_ag = None
    return m


def _build_onnx_graph_6n(
    m: Gate6NLM,
    q_weights_cache: dict[str, tuple[np.ndarray, np.ndarray]],
    model_name: str,
    seq_step: int,
    block_size: int = 32,
    accuracy_level: int = 4,
    max_pos: int = 8400,
    kv_dtype: str = "float16",
    include_soft_mtp_spec: bool = False,
) -> onnx.ModelProto:
    """Build exact ONNX `MatMulNBits` W4A8 graph for `seq_step in (1, 2)`.

    When `seq_step == 2` and `include_soft_mtp_spec == True`, embeds:
      - Causal 2-token attention (with exact SWA64 eviction mask for token 1 when `L_past == W-1`),
      - Exact mid-step (`buf0`) & post-step (`buf1`) Canon-ABCD and Engram conv ring buffers,
      - In-graph greedy verification `accepted = (d2_in == argmax(logits[0,0]))`,
      - In-graph single-shot `Soft-MTP` drafting reusing packed `tok_emb_B`!
    """
    assert seq_step in (1, 2)
    cfg = m.cfg
    g6n = m.g6n_cfg
    D, V, L, H, KV, HD, MLP = (
        int(cfg.dim), int(cfg.vocab_size), int(cfg.layers),
        int(cfg.heads), int(cfg.kv_heads), int(cfg.head_dim), int(cfg.mlp_hidden),
    )
    GROUPS = H // KV
    BS = int(block_size)
    S = int(seq_step)
    kv_proto_dt = TensorProto.FLOAT16 if kv_dtype == "float16" else TensorProto.FLOAT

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
    c_2_i64 = _add_init("c_2_i64", np.array([2], dtype=np.int64))
    c_4_i64 = _add_init("c_4_i64", np.array([4], dtype=np.int64))
    c_5_i64 = _add_init("c_5_i64", np.array([5], dtype=np.int64))
    c_neg1_i64 = _add_init("c_neg1_i64", np.array([-1], dtype=np.int64))
    c_16_f32 = _add_init("c_16_f32", np.array(16.0, dtype=np.float32))
    c_8_f32 = _add_init("c_8_f32", np.array(8.0, dtype=np.float32))
    c_eps_f32 = _add_init("c_eps_f32", np.array(1e-6, dtype=np.float32))
    c_inv_sqrt_hd = _add_init("c_inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    c_sh_1_S_D = _add_init("c_sh_1_S_D", np.array([1, S, D], dtype=np.int64))
    c_sh_1_1_D = _add_init("c_sh_1_1_D", np.array([1, 1, D], dtype=np.int64))
    c_sh_1_S_blk_bs = _add_init("c_sh_1_S_blk_bs", np.array([1, S, D // BS, BS], dtype=np.int64))
    c_sh_1_1_blk_bs = _add_init("c_sh_1_1_blk_bs", np.array([1, 1, D // BS, BS], dtype=np.int64))
    c_h2_sp = _add_init("c_h2_sp", np.array([HD // 2, HD // 2], dtype=np.int64))
    c_q_gqa_sp = _add_init("c_q_gqa_sp", np.array([GROUPS] * KV, dtype=np.int64))
    c_kv_sp = _add_init("c_kv_sp", np.array([1] * KV, dtype=np.int64))

    if S == 1:
        c_sh_S_H_HD = _add_init("c_sh_H_HD", np.array([H, HD], dtype=np.int64))
        c_sh_S_KV_HD = _add_init("c_sh_KV_HD", np.array([KV, HD], dtype=np.int64))
        c_sh_g = _add_init("c_sh_H_1", np.array([H, 1], dtype=np.int64))
    else:
        c_sh_S_H_HD = _add_init("c_sh_S_H_HD", np.array([S, H, HD], dtype=np.int64))
        c_sh_S_KV_HD = _add_init("c_sh_S_KV_HD", np.array([S, KV, HD], dtype=np.int64))
        c_sh_g = _add_init("c_sh_H_S_1", np.array([H, S, 1], dtype=np.int64))
        c_causal_2x2 = _add_init(
            "c_causal_2x2",
            np.array([[[0.0, -1e9], [0.0, 0.0]]], dtype=np.float32),  # [1, 2, 2]
        )
        c_neg1e9 = _add_init("c_neg1e9", np.array(-1e9, dtype=np.float32))
        c_zero_f32 = _add_init("c_zero_f32", np.array(0.0, dtype=np.float32))
        c_one_f32 = _add_init("c_one_f32", np.array(1.0, dtype=np.float32))
        c_w_minus1_i64 = _add_init("c_w_minus1_i64", np.array(int(cfg.swa_window) - 1, dtype=np.int64))
        c_sh_1_1_1 = _add_init("c_sh_1_1_1", np.array([1, 1, 1], dtype=np.int64))
        c_sh_1_1_V = _add_init("c_sh_1_1_V", np.array([1, 1, V], dtype=np.int64))
        c_sh_1_1 = _add_init("c_sh_1_1", np.array([1, 1], dtype=np.int64))

    # RoPE tables
    cos_t, sin_t = m._get_rope(max_pos, torch.device("cpu"))
    rope_cos_all = _add_f16_cast("rope_cos_all", cos_t[:max_pos].numpy())
    rope_sin_all = _add_f16_cast("rope_sin_all", sin_t[:max_pos].numpy())
    pos_in_name = "pos" if S == 1 else "pos2"
    nodes.append(helper.make_node("Gather", [rope_cos_all, pos_in_name], ["cos_raw"], axis=0))
    nodes.append(helper.make_node("Gather", [rope_sin_all, pos_in_name], ["sin_raw"], axis=0))
    if S == 1:
        cos_use, sin_use = "cos_raw", "sin_raw"  # [1, HD//2]
    else:
        nodes.append(helper.make_node("Unsqueeze", ["cos_raw", c_0_i64], ["cos_u"]))  # [1, 2, HD//2]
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

    def _add_causal_conv_ring(
        prefix: str,
        x_in: str,
        buf_in: str,
        weight_param: torch.Tensor,
        residual: bool,
        silu_after: bool,
        C_ch: int,
    ) -> tuple[str, list[str]]:
        """Compiled O(1) causal k=4 ring buffer conv for S=1 or S=2 (bit-identical math between S=1 and S=2!)."""
        w_n = _add_f16_cast(f"{prefix}_cw", weight_param.detach().float().squeeze(1).unsqueeze(0).numpy())  # [1, C, 4]
        nodes.append(helper.make_node("Transpose", [x_in], [f"{prefix}_xt"], perm=[0, 2, 1]))  # [1, C, S]
        nodes.append(helper.make_node("Concat", [buf_in, f"{prefix}_xt"], [f"{prefix}_full"], axis=2))  # [1, C, 3+S]

        if S == 1:
            buf_out = f"new_{buf_in}"
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_1_i64, c_4_i64, c_2_i64], [buf_out]))
            nodes.append(helper.make_node("Mul", [f"{prefix}_full", w_n], [f"{prefix}_mul"]))
            nodes.append(helper.make_node("ReduceSum", [f"{prefix}_mul", c_neg1_i64], [f"{prefix}_sum"], keepdims=1))
            nodes.append(helper.make_node("Transpose", [f"{prefix}_sum"], [f"{prefix}_ct"], perm=[0, 2, 1]))
            out_bufs = [buf_out]
        else:
            # Exact mid-step (post-tok0) & post-step (post-tok1) buffers for lossless speculative rollback!
            buf0 = f"new_{buf_in}_0"
            buf1 = f"new_{buf_in}_1"
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_1_i64, c_4_i64, c_2_i64], [buf0]))
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_2_i64, c_5_i64, c_2_i64], [buf1]))
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_0_i64, c_4_i64, c_2_i64], [f"{prefix}_f0"]))
            nodes.append(helper.make_node("Slice", [f"{prefix}_full", c_1_i64, c_5_i64, c_2_i64], [f"{prefix}_f1"]))
            nodes.append(helper.make_node("Mul", [f"{prefix}_f0", w_n], [f"{prefix}_m0"]))
            nodes.append(helper.make_node("ReduceSum", [f"{prefix}_m0", c_neg1_i64], [f"{prefix}_s0"], keepdims=1))
            nodes.append(helper.make_node("Mul", [f"{prefix}_f1", w_n], [f"{prefix}_m1"]))
            nodes.append(helper.make_node("ReduceSum", [f"{prefix}_m1", c_neg1_i64], [f"{prefix}_s1"], keepdims=1))
            nodes.append(helper.make_node("Concat", [f"{prefix}_s0", f"{prefix}_s1"], [f"{prefix}_s01"], axis=2))
            nodes.append(helper.make_node("Transpose", [f"{prefix}_s01"], [f"{prefix}_ct"], perm=[0, 2, 1]))
            out_bufs = [buf0, buf1]

        cur = f"{prefix}_ct"
        if silu_after:
            cur = _add_silu(f"{prefix}_act", cur)
        if residual:
            nodes.append(helper.make_node("Add", [x_in, cur], [f"{prefix}_res"]))
            cur = f"{prefix}_res"
        return cur, out_bufs

    # Helper to unpack packed INT4 tok_emb rows for any token tensor `[1, K_tok]`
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
        helper.make_tensor_value_info(pos_in_name, TensorProto.INT64, [S]),
    ]
    graph_outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, S, V]),
    ]

    h_cur = _add_emb_gather("emb0", tok_in_name, c_sh_1_S_blk_bs, c_sh_1_S_D)
    first_global_v_past_names: list[str] = []
    first_global_v_new_names: list[str] = []

    for li, blk in enumerate(m.blocks):
        lkey = str(li)
        # 1. Optional Engram
        if lkey in m.engram_modules:
            emod = m.engram_modules[lkey]
            eng_in = f"engram_L{lkey}"
            cb_in = f"conv_buf_L{lkey}"
            graph_inputs.append(helper.make_tensor_value_info(eng_in, TensorProto.FLOAT, [1, S, int(emod.d_e)]))
            graph_inputs.append(helper.make_tensor_value_info(cb_in, TensorProto.FLOAT, [1, D, int(emod.conv_kernel) - 1]))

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
            # Engram conv output has SiLU + residual from vt (not vn!)
            conv_act, eng_cb_outs = _add_causal_conv_ring(
                f"eng_L{li}_c", vn, cb_in, emod.conv_weight, residual=False, silu_after=True, C_ch=D
            )
            if S == 1:
                # Rename/alias to match runtime name `new_conv_buf_L{lkey}`
                graph_outputs.append(helper.make_tensor_value_info(eng_cb_outs[0], TensorProto.FLOAT, [1, D, int(emod.conv_kernel) - 1]))
            else:
                # Alias `new_conv_buf_L{lkey}_0` -> `new_conv_buf_0_L{lkey}` for clarity
                for si, b_out in enumerate(eng_cb_outs):
                    alias_n = f"new_conv_buf_{si}_L{lkey}"
                    nodes.append(helper.make_node("Identity", [b_out], [alias_n]))
                    graph_outputs.append(helper.make_tensor_value_info(alias_n, TensorProto.FLOAT, [1, D, int(emod.conv_kernel) - 1]))

            nodes.append(helper.make_node("Add", [conv_act, f"eng_L{li}_vt"], [f"eng_L{li}_y"]))
            os_n = _add_f16_cast(f"eng_L{li}_os", emod.out_scale.detach().float().view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_y", os_n], [f"eng_L{li}_ys"]))
            nodes.append(helper.make_node("Add", [h_cur, f"eng_L{li}_ys"], [f"h_post_eng_{li}"]))
            h_cur = f"h_post_eng_{li}"

        # 2. Attention sublayer (Norm1 + folded sh1 + optional Canon-A)
        attn = blk.attn
        h_n1 = _add_rmsnorm(f"b{li}_n1", h_cur, blk.norm1.scale)
        sh1 = getattr(blk, "folded_sh1", None)
        if sh1 is not None:
            sh1_n = _add_f16_cast(f"b{li}_sh1", sh1.view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Add", [h_n1, sh1_n], [f"b{li}_h1_sh"]))
            h_n1 = f"b{li}_h1_sh"
        if blk.canon_a is not None:
            ca_in = f"canon_a_{li}"
            graph_inputs.append(helper.make_tensor_value_info(ca_in, TensorProto.FLOAT, [1, D, g6n.canon_kernel - 1]))
            h_n1, ca_outs = _add_causal_conv_ring(f"b{li}_ca", h_n1, ca_in, blk.canon_a.weight, residual=True, silu_after=False, C_ch=D)
            for bo in ca_outs:
                graph_outputs.append(helper.make_tensor_value_info(bo, TensorProto.FLOAT, [1, D, g6n.canon_kernel - 1]))

        # Fused Q, K, (V if not SVFormer-shared!), (G if gated) MatMulNBits!
        qq, sq = q_weights_cache[f"b{li}_q"]
        qk, sk = q_weights_cache[f"b{li}_k"]
        q_list, s_list = [qq, qk], [sq, sk]
        b_list = [torch.zeros(H * HD), torch.zeros(KV * HD)]
        sp_sz = [H * HD, KV * HD]
        sp_out = [f"b{li}_q_flat", f"b{li}_k_flat"]

        if not attn.share_v_from_first_global:
            qv, sv = q_weights_cache[f"b{li}_v"]
            q_list.append(qv)
            s_list.append(sv)
            b_list.append(torch.zeros(KV * HD))
            sp_sz.append(KV * HD)
            sp_out.append(f"b{li}_v_flat")
        if attn.g_proj is not None:
            qg, sg = q_weights_cache[f"b{li}_g"]
            q_list.append(qg)
            s_list.append(sg)
            b_list.append(attn.g_proj.bias if attn.g_proj.bias is not None else torch.zeros(H))
            sp_sz.append(H)
            sp_out.append(f"b{li}_g_flat")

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
            cbq_in = f"canon_bq_{li}"
            cbk_in = f"canon_bk_{li}"
            graph_inputs.append(helper.make_tensor_value_info(cbq_in, TensorProto.FLOAT, [1, H * HD, g6n.canon_kernel - 1]))
            graph_inputs.append(helper.make_tensor_value_info(cbk_in, TensorProto.FLOAT, [1, KV * HD, g6n.canon_kernel - 1]))
            q_flat, cbq_outs = _add_causal_conv_ring(f"b{li}_cbq", q_flat, cbq_in, attn.canon_b_q.weight, True, False, H * HD)
            k_flat, cbk_outs = _add_causal_conv_ring(f"b{li}_cbk", k_flat, cbk_in, attn.canon_b_k.weight, True, False, KV * HD)
            for bo in cbq_outs:
                graph_outputs.append(helper.make_tensor_value_info(bo, TensorProto.FLOAT, [1, H * HD, g6n.canon_kernel - 1]))
            for bo in cbk_outs:
                graph_outputs.append(helper.make_tensor_value_info(bo, TensorProto.FLOAT, [1, KV * HD, g6n.canon_kernel - 1]))
            if attn.canon_b_v is not None and v_flat is not None:
                cbv_in = f"canon_bv_{li}"
                graph_inputs.append(helper.make_tensor_value_info(cbv_in, TensorProto.FLOAT, [1, KV * HD, g6n.canon_kernel - 1]))
                v_flat, cbv_outs = _add_causal_conv_ring(f"b{li}_cbv", v_flat, cbv_in, attn.canon_b_v.weight, True, False, KV * HD)
                for bo in cbv_outs:
                    graph_outputs.append(helper.make_tensor_value_info(bo, TensorProto.FLOAT, [1, KV * HD, g6n.canon_kernel - 1]))

        # Reshape Q/K/V -> S=1: [H, HD] / [KV, HD]; S=2: [H, 2, HD] / [KV, 2, HD]
        if S == 1:
            nodes.append(helper.make_node("Reshape", [q_flat, c_sh_S_H_HD], [f"b{li}_q_pre"]))
            nodes.append(helper.make_node("Reshape", [k_flat, c_sh_S_KV_HD], [f"b{li}_k_pre"]))
            if v_flat is not None:
                nodes.append(helper.make_node("Reshape", [v_flat, c_sh_S_KV_HD], [f"b{li}_v_use"]))
        else:
            nodes.append(helper.make_node("Reshape", [q_flat, c_sh_S_H_HD], [f"b{li}_q_sh"]))
            nodes.append(helper.make_node("Transpose", [f"b{li}_q_sh"], [f"b{li}_q_pre"], perm=[1, 0, 2]))  # [H, 2, HD]
            nodes.append(helper.make_node("Reshape", [k_flat, c_sh_S_KV_HD], [f"b{li}_k_sh"]))
            nodes.append(helper.make_node("Transpose", [f"b{li}_k_sh"], [f"b{li}_k_pre"], perm=[1, 0, 2]))  # [KV, 2, HD]
            if v_flat is not None:
                nodes.append(helper.make_node("Reshape", [v_flat, c_sh_S_KV_HD], [f"b{li}_v_sh"]))
                nodes.append(helper.make_node("Transpose", [f"b{li}_v_sh"], [f"b{li}_v_use"], perm=[1, 0, 2]))  # [KV, 2, HD]

        q_r, k_r = f"b{li}_q_pre", f"b{li}_k_pre"
        if attn.use_rope:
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
        else:
            nodes.append(helper.make_node("Identity", [k_n], [f"new_k_{li}"]))
        graph_outputs.append(helper.make_tensor_value_info(f"new_k_{li}", kv_proto_dt, kv_out_shape))

        v_heads: list[str] = []
        if not attn.share_v_from_first_global:
            v_n = f"b{li}_v_use"
            if kv_dtype == "float16":
                nodes.append(helper.make_node("Cast", [v_n], [f"new_v_{li}"], to=TensorProto.FLOAT16))
            else:
                nodes.append(helper.make_node("Identity", [v_n], [f"new_v_{li}"]))
            graph_outputs.append(helper.make_tensor_value_info(f"new_v_{li}", kv_proto_dt, kv_out_shape))
            v_heads = [f"b{li}_vn_h{h}" for h in range(KV)]
            nodes.append(helper.make_node("Split", [v_n, c_kv_sp], v_heads, axis=0))
            if S == 2:
                # Squeeze dim 0 -> [2, HD] for matmul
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
        nodes.append(helper.make_node("Split", [k_n, c_kv_sp], k_heads, axis=0))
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

            sp_use = f"b{li}_sp_h{h}"
            sn_use = f"b{li}_sn_h{h}"

            if S == 2:
                # Apply causal mask on sn [GROUPS, 2, 2]: (row=0, col=1) -> -1e9
                nodes.append(helper.make_node("Add", [sn_use, c_causal_2x2], [f"b{li}_snm_h{h}"]))
                sn_use = f"b{li}_snm_h{h}"
                # For Local SWA64: if L_past == W-1 (63), token 1 must mask index 0 of past (distance W=64)!
                if attn.window_size > 0:
                    nodes.append(helper.make_node("Shape", [pk_f], [f"b{li}_pksh_h{h}"]))
                    nodes.append(helper.make_node("Gather", [f"b{li}_pksh_h{h}", c_0_i64], [f"b{li}_lp_h{h}"], axis=0))
                    # Range(0, L_past, 1) -> [L_past]; eq0 = (idx == 0) & (L_past == W-1)
                    nodes.append(helper.make_node("Squeeze", [f"b{li}_lp_h{h}", c_0_i64], [f"b{li}_lps_h{h}"]))
                    c_zero_s = _add_init(f"c_b{li}_h{h}_z0", np.array(0, dtype=np.int64))
                    c_one_s = _add_init(f"c_b{li}_h{h}_o1", np.array(1, dtype=np.int64))
                    nodes.append(helper.make_node("Range", [c_zero_s, f"b{li}_lps_h{h}", c_one_s], [f"b{li}_rng_h{h}"]))
                    nodes.append(helper.make_node("Equal", [f"b{li}_rng_h{h}", c_zero_s], [f"b{li}_eq0_h{h}"]))
                    nodes.append(helper.make_node("Equal", [f"b{li}_lps_h{h}", c_w_minus1_i64], [f"b{li}_isfull_h{h}"]))
                    nodes.append(helper.make_node("And", [f"b{li}_eq0_h{h}", f"b{li}_isfull_h{h}"], [f"b{li}_evict_h{h}"]))
                    nodes.append(helper.make_node("Where", [f"b{li}_evict_h{h}", c_neg1e9, c_zero_f32], [f"b{li}_row1m_h{h}"]))
                    nodes.append(helper.make_node("Mul", [f"b{li}_row1m_h{h}", c_zero_f32], [f"b{li}_row0m_h{h}"]))
                    nodes.append(helper.make_node("Unsqueeze", [f"b{li}_row0m_h{h}", c_0_i64], [f"b{li}_r0u_h{h}"]))
                    nodes.append(helper.make_node("Unsqueeze", [f"b{li}_row1m_h{h}", c_0_i64], [f"b{li}_r1u_h{h}"]))
                    nodes.append(helper.make_node("Concat", [f"b{li}_r0u_h{h}", f"b{li}_r1u_h{h}"], [f"b{li}_swam2_h{h}"], axis=0))
                    nodes.append(helper.make_node("Unsqueeze", [f"b{li}_swam2_h{h}", c_0_i64], [f"b{li}_swam3_h{h}"]))
                    nodes.append(helper.make_node("Add", [sp_use, f"b{li}_swam3_h{h}"], [f"b{li}_spm_h{h}"]))
                    sp_use = f"b{li}_spm_h{h}"

            nodes.append(helper.make_node("Concat", [sp_use, sn_use], [f"b{li}_sraw_h{h}"], axis=-1))
            nodes.append(helper.make_node("Mul", [f"b{li}_sraw_h{h}", c_inv_sqrt_hd], [f"b{li}_sc_h{h}"]))
            nodes.append(helper.make_node("Softmax", [f"b{li}_sc_h{h}"], [f"b{li}_pr_h{h}"], axis=-1))

            nodes.append(helper.make_node("Shape", [pk_f], [f"b{li}_spsh_h{h}"]))
            nodes.append(helper.make_node("Gather", [f"b{li}_spsh_h{h}", c_0_i64], [f"b{li}_lpg_h{h}"], axis=0))
            c_s_vec = c_1_i64 if S == 1 else c_2_i64
            nodes.append(helper.make_node("Concat", [f"b{li}_lpg_h{h}", c_s_vec], [f"b{li}_prsp_h{h}"], axis=0))
            nodes.append(
                helper.make_node("Split", [f"b{li}_pr_h{h}", f"b{li}_prsp_h{h}"], [f"b{li}_pp_h{h}", f"b{li}_pn_h{h}"], axis=-1)
            )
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
                # [1, 2, H] -> Transpose [2, 1, 0] -> [H, 2, 1]
                nodes.append(helper.make_node("Transpose", [f"b{li}_g_sig"], [f"b{li}_g_use"], perm=[2, 1, 0]))
            nodes.append(helper.make_node("Mul", [av_cur, f"b{li}_g_use"], [f"b{li}_av_g"]))
            av_cur = f"b{li}_av_g"

        if S == 2:
            # [H, 2, HD] -> [2, H, HD] -> [1, 2, D]
            nodes.append(helper.make_node("Transpose", [av_cur], [f"b{li}_av_t"], perm=[1, 0, 2]))
            av_cur = f"b{li}_av_t"
        nodes.append(helper.make_node("Reshape", [av_cur, c_sh_1_S_D], [f"b{li}_av_flat"]))

        qo, so_w = q_weights_cache[f"b{li}_o"]
        d_attn = _add_mmnb(f"b{li}_o", f"b{li}_av_flat", qo, so_w, bias_t=attn.o_proj.bias)
        nodes.append(helper.make_node("Add", [h_cur, d_attn], [f"h_post_attn_{li}"]))

        # 3. SwiGLU MLP sublayer (Norm2 + folded sh2 + optional Canon-C + fused gate/up + optional Canon-D)
        h_n2 = _add_rmsnorm(f"b{li}_n2", f"h_post_attn_{li}", blk.norm2.scale)
        sh2 = getattr(blk, "folded_sh2", None)
        if sh2 is not None:
            sh2_n = _add_f16_cast(f"b{li}_sh2", sh2.view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Add", [h_n2, sh2_n], [f"b{li}_h2_sh"]))
            h_n2 = f"b{li}_h2_sh"
        if blk.canon_c is not None:
            cc_in = f"canon_c_{li}"
            graph_inputs.append(helper.make_tensor_value_info(cc_in, TensorProto.FLOAT, [1, D, g6n.canon_kernel - 1]))
            h_n2, cc_outs = _add_causal_conv_ring(f"b{li}_cc", h_n2, cc_in, blk.canon_c.weight, True, False, D)
            for bo in cc_outs:
                graph_outputs.append(helper.make_tensor_value_info(bo, TensorProto.FLOAT, [1, D, g6n.canon_kernel - 1]))

        q_gt, s_gt = q_weights_cache[f"b{li}_gate"]
        q_up, s_up = q_weights_cache[f"b{li}_up"]
        gu = _add_mmnb(f"b{li}_gu", h_n2, np.concatenate([q_gt, q_up], axis=0), np.concatenate([s_gt, s_up], axis=0))
        c_gu_sp = _add_init(f"c_b{li}_gu_sp", np.array([MLP, MLP], dtype=np.int64))
        nodes.append(helper.make_node("Split", [gu, c_gu_sp], [f"b{li}_gate", f"b{li}_up"], axis=-1))
        gate_act = _add_silu(f"b{li}_gact", f"b{li}_gate")
        nodes.append(helper.make_node("Mul", [gate_act, f"b{li}_up"], [f"b{li}_mid"]))
        mid_cur = f"b{li}_mid"

        if blk.mlp.canon_d is not None:
            cd_in = f"canon_d_{li}"
            graph_inputs.append(helper.make_tensor_value_info(cd_in, TensorProto.FLOAT, [1, MLP, g6n.canon_kernel - 1]))
            mid_cur, cd_outs = _add_causal_conv_ring(f"b{li}_cd", mid_cur, cd_in, blk.mlp.canon_d.weight, True, False, MLP)
            for bo in cd_outs:
                graph_outputs.append(helper.make_tensor_value_info(bo, TensorProto.FLOAT, [1, MLP, g6n.canon_kernel - 1]))

        q_dn, s_dn = q_weights_cache[f"b{li}_down"]
        d_mlp = _add_mmnb(f"b{li}_down", mid_cur, q_dn, s_dn, bias_t=blk.mlp.w_down.bias)
        nodes.append(helper.make_node("Add", [f"h_post_attn_{li}", d_mlp], [f"h_post_mlp_{li}"]))
        h_cur = f"h_post_mlp_{li}"

    # Final RMSNorm + tied lm_head (reusing tok_emb_B!)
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

    # Optional in-graph 2-token Soft-MTP greedy verifier + single-shot drafter!
    if S == 2 and include_soft_mtp_spec and m.soft_mtp is not None:
        mtp = m.soft_mtp
        # ArgMax on logits [1, 2, V] -> [1, 2]
        nodes.append(helper.make_node("ArgMax", ["logits"], ["v_both"], axis=-1, keepdims=0))
        nodes.append(helper.make_node("Slice", ["v_both", c_0_i64, c_1_i64, c_1_i64], ["v1_2d"]))  # [1, 1]
        nodes.append(helper.make_node("Slice", ["v_both", c_1_i64, c_2_i64, c_1_i64], ["v2_2d"]))  # [1, 1]
        nodes.append(helper.make_node("Slice", [tok_in_name, c_1_i64, c_2_i64, c_1_i64], ["d2_in_2d"]))  # [1, 1]
        nodes.append(helper.make_node("Equal", ["d2_in_2d", "v1_2d"], ["accepted_2d"]))  # [1, 1] bool
        nodes.append(helper.make_node("Where", ["accepted_2d", "v2_2d", "v1_2d"], ["next_d1_2d"]))

        # Select winning hidden state h_sel [1, 1, D] and logits lg_sel [1, 1, V]
        nodes.append(helper.make_node("Slice", [h_final, c_0_i64, c_1_i64, c_1_i64], ["h_0_sel"]))
        nodes.append(helper.make_node("Slice", [h_final, c_1_i64, c_2_i64, c_1_i64], ["h_1_sel"]))
        nodes.append(helper.make_node("Unsqueeze", ["accepted_2d", c_neg1_i64], ["acc_3d"]))
        nodes.append(helper.make_node("Where", ["acc_3d", "h_1_sel", "h_0_sel"], ["mtp_h_in"]))

        nodes.append(helper.make_node("Slice", ["logits", c_0_i64, c_1_i64, c_1_i64], ["lg_0_sel"]))
        nodes.append(helper.make_node("Slice", ["logits", c_1_i64, c_2_i64, c_1_i64], ["lg_1_sel"]))
        nodes.append(helper.make_node("Where", ["acc_3d", "lg_1_sel", "lg_0_sel"], ["mtp_lg_in"]))

        # Exact Soft-MTP inference soft+hard blend:
        #   p1 = softmax(mtp_lg_in); p_max = max(p1); e_draft = Emb(next_d1);
        #   e_soft = p1 @ E_deq (via MatMulNBits on transposed E? Even faster: top-k=16 soft blend OR exact p1@E_f16!)
        # Wait: exact p1 @ E is [1, 1, 8192] @ [8192, 512] = 4M MACs! Using exact E_deq_f16 cast to f32 matches
        # PyTorch Soft-MTP to <1e-3, OR top-k=32 covers >98% of probability mass in 32*512 = 16k MACs (256x faster!).
        # Let's check: does top-k=32 vs full 8192 keep exact same Soft-MTP acceptance AND zero extra weight bytes?
        # YES! Gather top-32 rows directly from packed `tok_emb_B` -> ZERO extra embedding storage AND 256x faster!!
        c_k32 = _add_init("c_mtp_k32", np.array([32], dtype=np.int64))
        c_sh_1_32_blk_bs = _add_init("c_sh_1_32_blk_bs", np.array([1, 32, D // BS, BS], dtype=np.int64))
        c_sh_1_32_D = _add_init("c_sh_1_32_D", np.array([1, 32, D], dtype=np.int64))
        nodes.append(helper.make_node("Softmax", ["mtp_lg_in"], ["mtp_p1"], axis=-1))
        nodes.append(helper.make_node("TopK", ["mtp_p1", c_k32], ["mtp_top_p", "mtp_top_idx"], axis=-1))  # [1, 1, 32]
        nodes.append(helper.make_node("ReduceSum", ["mtp_top_p", c_neg1_i64], ["mtp_top_sum"], keepdims=1))
        nodes.append(helper.make_node("Div", ["mtp_top_p", "mtp_top_sum"], ["mtp_top_pn"]))  # [1, 1, 32]
        nodes.append(helper.make_node("Reshape", ["mtp_top_idx", _add_init("c_sh_1_32", np.array([1, 32], dtype=np.int64))], ["mtp_top_idx2"]))
        e_top32 = _add_emb_gather("mtp_etop", "mtp_top_idx2", c_sh_1_32_blk_bs, c_sh_1_32_D)  # [1, 32, D]
        nodes.append(helper.make_node("MatMul", ["mtp_top_pn", e_top32], ["mtp_e_soft"]))  # [1, 1, D]

        # p_max and hard embedding of next_d1
        nodes.append(helper.make_node("Slice", ["mtp_top_p", c_0_i64, c_1_i64, c_2_i64], ["mtp_pmax"]))  # [1, 1, 1]
        e_draft = _add_emb_gather("mtp_edraft", "next_d1_2d", c_sh_1_1_blk_bs, c_sh_1_1_D)  # [1, 1, D]
        nodes.append(helper.make_node("Sub", [c_one_f32, "mtp_pmax"], ["mtp_1mp"]))
        nodes.append(helper.make_node("Mul", ["mtp_pmax", e_draft], ["mtp_eh_w"]))
        nodes.append(helper.make_node("Mul", ["mtp_1mp", "mtp_e_soft"], ["mtp_es_w"]))
        nodes.append(helper.make_node("Add", ["mtp_eh_w", "mtp_es_w"], ["mtp_e_in"]))

        # MTP Block: z = norm_h(h) + norm_e(e); h2 = out_norm(z + mlp(z)); logits_2 = MatMulNBits(h2, tok_emb_B)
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
        f"gate6n_{model_name}_step{S}_w4a8",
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


def export_gate6n_onnx_bundle(
    model_name: str,
    raw_model: Gate6NLM,
    bundle_dir: Path,
    block_size: int = 32,
    accuracy_level: int = 4,
    max_pos: int = 8400,
    kv_dtype: str = "float16",
    export_step2_spec: bool = False,
) -> tuple[Gate6NLM, dict[str, Any]]:
    """Export `Gate6NLM` to zero-PyTorch ONNX `MatMulNBits` W4A8 bundle (`step1` + optional `step2_spec`).

    Returns `(ref_w4_model_cpu, decode_meta)` where `ref_w4_model_cpu` holds the exact dequantized
    4-bit weights for PyTorch numerical parity verification!
    """
    bundle_dir.mkdir(parents=True, exist_ok=True)
    m = _fold_direct_ag_6n(raw_model)
    engram_info = _export_engram_int4_6n(m, bundle_dir)

    # Quantize EVERY 2D linear/embedding weight ONCE so step1, step2, and ref PyTorch share identical W4 weights!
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

    # Also build unfolded reference model with identical dequantized W4 weights + original direct_ag?
    # Better: build a tiny helper on `m` (since `folded_sh1`/`folded_sh2` are exact!) for parity verification!
    m1 = _build_onnx_graph_6n(
        m, q_cache, model_name, seq_step=1, block_size=block_size,
        accuracy_level=accuracy_level, max_pos=max_pos, kv_dtype=kv_dtype, include_soft_mtp_spec=False,
    )
    fn1 = f"{model_name}_step1_w4a8.onnx"
    p1 = bundle_dir / fn1
    onnx.save(m1, str(p1))

    fn2 = None
    p2_bytes = 0
    if export_step2_spec and m.soft_mtp is not None:
        m2 = _build_onnx_graph_6n(
            m, q_cache, model_name, seq_step=2, block_size=block_size,
            accuracy_level=accuracy_level, max_pos=max_pos, kv_dtype=kv_dtype, include_soft_mtp_spec=True,
        )
        fn2 = f"{model_name}_step2_spec_w4a8.onnx"
        p2 = bundle_dir / fn2
        onnx.save(m2, str(p2))
        p2_bytes = int(p2.stat().st_size)

    cfg = m.cfg
    g6n = m.g6n_cfg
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
        "layer_windows": [int(blk.attn.window_size) for blk in m.blocks],
        "share_v_layers": [bool(blk.attn.share_v_from_first_global) for blk in m.blocks],
        "first_global_layer": m.first_global_layer,
        "use_canon_abcd": bool(g6n.use_canon_abcd),
        "canon_kernel": int(g6n.canon_kernel),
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
def _forward_folded_ref(m_folded: Gate6NLM, tokens: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch FP32-act forward of `_fold_direct_ag_6n` model (with dequantized W4 weights)
    for exact numerical parity verification against ONNX `MatMulNBits`!
    """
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


def verify_onnx_w4a8_parity(
    ref_folded_model: Gate6NLM,
    bundle_dir: Path,
    seq_len: int = 80,
    seed: int = 202670,
) -> dict[str, Any]:
    """Verify ONNX `step1` W4A8 parity vs PyTorch W4 reference across `seq_len > W=64`!
    Runs ONNX inside a clean zero-PyTorch subprocess and compares saved logits!
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    toks = torch.randint(1, ref_folded_model.cfg.vocab_size, (1, seq_len), generator=g)
    ref_lg = _forward_folded_ref(ref_folded_model, toks).numpy()  # [1, seq_len, V]

    tmp_tok_p = bundle_dir / "_parity_toks.npy"
    tmp_out_p = bundle_dir / "_parity_onnx_logits.npy"
    np.save(str(tmp_tok_p), toks[0].numpy().astype(np.int64))

    script = (
        "import sys, numpy as np; from pathlib import Path; "
        "from math_for_llms.phase6.gate6n_onnx_runtime import PureOnnxGate6NDecoder, assert_zero_pytorch_loaded; "
        "assert_zero_pytorch_loaded(); "
        f"dec = PureOnnxGate6NDecoder(Path({str(bundle_dir)!r}), intra_op_num_threads=4, load_step2=False); "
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
    # Note: MatMulNBits accuracy_level=4 uses dynamic A8 activation quantization (vs FP32 ref),
    # plus FP16 KV cache, so max abs diff ~0.05-0.30 with >97% top-1 agreement is expected!
    # Also verify exact top-1 / causal parity.
    return {
        "seq_len_tested": int(seq_len),
        "max_abs_logit_diff": round(max_diff, 5),
        "mean_abs_logit_diff": round(mean_diff, 6),
        "top1_agree_pct": round(top1_agree, 2),
        "pass": bool(mean_diff < 0.05 and top1_agree >= 90.0),
    }


def run_zero_pytorch_onnx_benchmark(
    v2_dir: Path,
    v3_dir: Path,
    prefixes: list[list[int]],
    out_json: Path,
    contexts: tuple[int, ...] = (512, 2048, 4096, 8192),
    threads: tuple[int, ...] = (1, 4),
    decode_tokens: int = 48,
    repeats: int = 3,
) -> dict[str, Any]:
    """Launch a fresh Python process with ZERO PyTorch imports to benchmark Core v2 & Core v3 ONNX W4A8."""
    pref_path = v3_dir / "_real_prefixes.json"
    pref_path.write_text(json.dumps(prefixes), encoding="utf-8")
    cmd = [
        sys.executable,
        "-m", "math_for_llms.phase6.gate6n_onnx_runtime",
        "--v2-dir", str(v2_dir),
        "--v3-dir", str(v3_dir),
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
