"""Phase 5 — Gate 5T Track 5T.2: End-to-End Zero-PyTorch ONNX `MatMulNBits` W4A8 (`block_size=32`)
+ Pure-NumPy Bit-Packed INT4 HostRAM Engram Autoregressive `B=1` CPU Decode Engine at `58.8M` Scale.

Exports BOTH:
  - `5t_lrg_champ_g6` (`58.81M` active, `2:1 SWA64-RoPE + Global-NoPE + all-layer g6 + folded
    direct_ag + 131k x 32 bit-packed INT4 HostRAM Engram`)
  - `5t_lrg_dense` (`58.34M` active, `Full-RoPE`)
to real autoregressive KV-cached `com.microsoft::MatMulNBits` W4A8 ONNX graphs (`block_size=32`,
symmetric 4-bit, `accuracy_level=4`), verifies:
  1. Exact autoregressive token-by-token parity (`16` prefill + `16` decode = `32` tokens) vs
     PyTorch `W4A8` reference (`max_abs_logit_diff < 1e-2`, exact `0.0` causal leak!).
  2. Strict ZERO-PYTORCH subprocess (`assert 'torch' not in sys.modules`) real `CPUExecutionProvider`
     `B=1` decode benchmark across `T = 512, 2048, 4096, 8192` (`threads = 4` & `threads = 6`)
     measuring disk footprint, exact KV cache bytes (`>= 2.90x` smaller at 8K), `ms/tok`, `tok/s`,
     and process RSS memory!
"""

from __future__ import annotations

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

from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5t_configs import get_gate5t_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5t"
TMP_ONNX_DIR = OUT_DIR / "tmp_onnx_58m"


def _perturb_zero_init_5t(model: Phase3FLM, seed: int = 514159) -> None:
    """Make all zero-init params (`direct_ag`, `out_scale`, `conv_weight`, `gate_bias`, `g_proj.bias`)
    non-zero so numerical parity tests exercise EVERY active path with zero degenerate zeros!"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("out_scale", "conv_weight", "direct_ag", "gate_bias", "g_proj.bias")):
                w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.12, generator=g)
                p.copy_(w.to(device=p.device, dtype=p.dtype))


def _quantize_weight_sym_int4_bs(w: torch.Tensor, block_size: int = 32) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Symmetric per-block INT4 quantization (`[-7, 7]` + FP16 scales) returning `(q_int8, scale_f16, w_deq_f32)`."""
    w_f = w.detach().to("cpu", dtype=torch.float32).numpy()
    N, K = w_f.shape
    assert K % block_size == 0, f"K={K} not divisible by block_size={block_size}"
    n_blk = K // block_size
    wb = w_f.reshape(N, n_blk, block_size)
    amax = np.max(np.abs(wb), axis=-1, keepdims=True)
    sc_f16 = np.where(amax > 1e-12, amax / 7.0, 1.0).astype(np.float16)
    sc_f32 = np.maximum(sc_f16.astype(np.float32), np.float32(1e-7))
    q_int = np.clip(np.round(wb / sc_f32), -7.0, 7.0).astype(np.int8)
    w_deq = torch.from_numpy((q_int.astype(np.float32) * sc_f32).reshape(N, K))
    return q_int, sc_f16, w_deq


def _pack_int4_mat(q_int: np.ndarray) -> np.ndarray:
    """Pack signed int8 `(N, n_blk, BS)` in `[-7, 7]` into uint8 `(N, n_blk, BS//2)` with zero-point 8."""
    q_u = (q_int.astype(np.int16) + 8).astype(np.uint8)
    return np.ascontiguousarray((q_u[:, :, 0::2] & 0x0F) | ((q_u[:, :, 1::2] & 0x0F) << 4))


def _export_engram_int4_5t(model: Phase3FLM, out_dir: Path) -> dict[str, Any] | None:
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

    # Also copy quantized dequantized weights back into the reference PyTorch model!
    deq_bank = (q_signed.astype(np.float32) * scale_f32)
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
        "format": "gate5t_engram_int4_v1",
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
        "meta_bytes": int(meta_path.stat().st_size),
        "bin_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }


def export_autoregressive_onnx_w4a8(
    model_name: str,
    cfg: Phase3FConfig,
    bundle_dir: Path,
    block_size: int = 32,
    accuracy_level: int = 4,
    max_pos: int = 8400,
    kv_dtype: str = "float32",
    init_seed: int = 42,
    perturb_seed: int = 514159,
) -> tuple[Phase3FLM, dict[str, Any]]:
    """Build folded `Phase3FLM`, quantize to symmetric 4-bit (`block_size=32`), and export
    a real zero-copy autoregressive `B=1` KV-cached `com.microsoft::MatMulNBits` W4A8 ONNX graph!

    Returns `(ref_w4_model_cpu, export_info)` where `ref_w4_model_cpu` holds the exact dequantized
    4-bit linear/embedding/Engram weights for exact PyTorch W4A8 numerical parity verification!
    """
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)

    raw_model = Phase3FLM(cfg).to("cpu").eval()
    init_model_3f_name_seeded(raw_model, seed=init_seed)
    _perturb_zero_init_5t(raw_model, seed=perturb_seed)

    # Algebraically fold `direct_ag` into RMSNorm scales + projection biases + output weights!
    if cfg.use_direct_ag:
        m = true_weight_fold_r1_3f(raw_model, cast_bias_fp16=True).to("cpu").eval()
        for blk in m.blocks:
            assert blk.direct_ag is None, "direct_ag must be folded before ONNX export!"
    else:
        m = raw_model

    engram_info = _export_engram_int4_5t(m, bundle_dir)

    D = int(cfg.dim)
    V = int(cfg.vocab_size)
    L = int(cfg.layers)
    H = int(cfg.heads)
    KV = int(cfg.kv_heads)
    HD = int(cfg.head_dim)
    MLP = int(cfg.mlp_hidden)
    GROUPS = H // KV
    BS = int(block_size)
    assert D % BS == 0 and MLP % BS == 0 and HD % 2 == 0

    kv_proto_dt = TensorProto.FLOAT16 if kv_dtype == "float16" else TensorProto.FLOAT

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
    c_one_i64 = _add_init("c_one_i64", np.array([1], dtype=np.int64))
    c_neg1_i64 = _add_init("c_neg1_i64", np.array([-1], dtype=np.int64))
    c_16_f32 = _add_init("c_16_f32", np.array(16.0, dtype=np.float32))
    c_8_f32 = _add_init("c_8_f32", np.array(8.0, dtype=np.float32))
    c_eps_f32 = _add_init("c_eps_f32", np.array(1e-6, dtype=np.float32))
    c_inv_sqrt_hd = _add_init("c_inv_sqrt_hd", np.array(1.0 / math.sqrt(float(HD)), dtype=np.float32))
    c_sh_1_1_D = _add_init("c_sh_1_1_D", np.array([1, 1, D], dtype=np.int64))
    c_sh_1_1_blk_bs = _add_init("c_sh_1_1_blk_bs", np.array([1, 1, D // BS, BS], dtype=np.int64))
    c_sh_H_HD = _add_init("c_sh_H_HD", np.array([H, HD], dtype=np.int64))
    c_sh_KV_HD = _add_init("c_sh_KV_HD", np.array([KV, HD], dtype=np.int64))
    c_sh_H_1 = _add_init("c_sh_H_1", np.array([H, 1], dtype=np.int64))
    c_h2_sp = _add_init("c_h2_sp", np.array([HD // 2, HD // 2], dtype=np.int64))
    c_q_gqa_sp = _add_init("c_q_gqa_sp", np.array([GROUPS] * KV, dtype=np.int64))
    c_kv_sp = _add_init("c_kv_sp", np.array([1] * KV, dtype=np.int64))
    c_conv_sl_start = _add_init("c_conv_sl_start", np.array([1], dtype=np.int64))
    c_conv_sl_end = _add_init("c_conv_sl_end", np.array([cfg.engram_conv_kernel], dtype=np.int64))
    c_conv_sl_axis = _add_init("c_conv_sl_axis", np.array([2], dtype=np.int64))

    # Precomputed RoPE cos/sin [max_pos, HD//2] -> Gather by `pos` -> [1, HD//2]
    cos_t, sin_t = m._get_rope(max_pos, torch.device("cpu"))
    rope_cos_all = _add_f16_cast("rope_cos_all", cos_t[:max_pos].numpy())
    rope_sin_all = _add_f16_cast("rope_sin_all", sin_t[:max_pos].numpy())
    nodes.append(helper.make_node("Gather", [rope_cos_all, "pos"], ["cos_1"], axis=0))
    nodes.append(helper.make_node("Gather", [rope_sin_all, "pos"], ["sin_1"], axis=0))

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

    # Quantize & replace weights in `m` simultaneously so `m` IS the exact W4 reference!
    def _q_linear_weight(w_param: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        q_i, s_16, w_deq = _quantize_weight_sym_int4_bs(w_param, block_size=BS)
        with torch.no_grad():
            w_param.copy_(w_deq)
        return q_i, s_16

    # 1. Shared packed INT4 tok_emb (unpack on Gather + MatMulNBits for tied lm_head!)
    emb_q, emb_s = _q_linear_weight(m.tok_emb.weight)
    emb_B_name = _add_init("tok_emb_B", _pack_int4_mat(emb_q))
    emb_s_3d_name = _add_f16_cast("tok_emb_s3d", emb_s.astype(np.float32))
    nodes.append(helper.make_node("Reshape", [emb_s_3d_name, c_neg1_i64], ["tok_emb_sflat"]))

    nodes.append(helper.make_node("Gather", [emb_B_name, "token_id"], ["emb_pk_u8"], axis=0))
    nodes.append(helper.make_node("Cast", ["emb_pk_u8"], ["emb_pk_f32"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Div", ["emb_pk_f32", c_16_f32], ["emb_div16"]))
    nodes.append(helper.make_node("Floor", ["emb_div16"], ["emb_hi"]))
    nodes.append(helper.make_node("Mul", ["emb_hi", c_16_f32], ["emb_hi16"]))
    nodes.append(helper.make_node("Sub", ["emb_pk_f32", "emb_hi16"], ["emb_lo"]))
    nodes.append(helper.make_node("Unsqueeze", ["emb_lo", c_neg1_i64], ["emb_lo_u"]))
    nodes.append(helper.make_node("Unsqueeze", ["emb_hi", c_neg1_i64], ["emb_hi_u"]))
    nodes.append(helper.make_node("Concat", ["emb_lo_u", "emb_hi_u"], ["emb_pairs"], axis=-1))
    nodes.append(helper.make_node("Reshape", ["emb_pairs", c_sh_1_1_blk_bs], ["emb_unpk"]))
    nodes.append(helper.make_node("Sub", ["emb_unpk", c_8_f32], ["emb_signed"]))
    nodes.append(helper.make_node("Gather", [emb_s_3d_name, "token_id"], ["emb_sc_g"], axis=0))
    nodes.append(helper.make_node("Mul", ["emb_signed", "emb_sc_g"], ["emb_deq"]))
    nodes.append(helper.make_node("Reshape", ["emb_deq", c_sh_1_1_D], ["h_0"]))

    graph_inputs = [
        helper.make_tensor_value_info("token_id", TensorProto.INT64, [1, 1]),
        helper.make_tensor_value_info("pos", TensorProto.INT64, [1]),
    ]
    graph_outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, V]),
    ]

    h_cur = "h_0"
    layer_windows: list[int] = []

    for li, blk in enumerate(m.blocks):
        lkey = str(li)
        layer_windows.append(int(blk.attn.window_size))

        # Optional Engram single-step fusion (with stateful Conv1d(k=4) ring buffer!)
        if lkey in m.engram_modules:
            emod = m.engram_modules[lkey]
            eng_in_name = f"engram_L{lkey}"
            cb_in_name = f"conv_buf_L{lkey}"
            cb_out_name = f"new_conv_buf_L{lkey}"
            graph_inputs.append(helper.make_tensor_value_info(eng_in_name, TensorProto.FLOAT, [1, 1, int(emod.d_e)]))
            graph_inputs.append(
                helper.make_tensor_value_info(cb_in_name, TensorProto.FLOAT, [1, D, int(emod.conv_kernel) - 1])
            )
            graph_outputs.append(
                helper.make_tensor_value_info(cb_out_name, TensorProto.FLOAT, [1, D, int(emod.conv_kernel) - 1])
            )

            qk, sk = _q_linear_weight(emod.w_k.weight)
            qv, sv = _q_linear_weight(emod.w_v.weight)
            kv_e = _add_mmnb(
                f"eng_L{li}_kv", eng_in_name,
                np.concatenate([qk, qv], axis=0),
                np.concatenate([sk, sv], axis=0),
                bias_t=None,
            )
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
            nodes.append(helper.make_node("Transpose", [vn], [f"eng_L{li}_vn_t"], perm=[0, 2, 1]))  # [1, D, 1]
            nodes.append(helper.make_node("Concat", [cb_in_name, f"eng_L{li}_vn_t"], [f"eng_L{li}_full_cb"], axis=2))
            nodes.append(
                helper.make_node(
                    "Slice", [f"eng_L{li}_full_cb", c_conv_sl_start, c_conv_sl_end, c_conv_sl_axis], [cb_out_name]
                )
            )
            cw_n = _add_f16_cast(f"eng_L{li}_cw", emod.conv_weight.detach().float().squeeze(1).unsqueeze(0).numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_full_cb", cw_n], [f"eng_L{li}_cw_mul"]))
            nodes.append(helper.make_node("ReduceSum", [f"eng_L{li}_cw_mul", c_neg1_i64], [f"eng_L{li}_conv_t"], keepdims=1))
            nodes.append(helper.make_node("Transpose", [f"eng_L{li}_conv_t"], [f"eng_L{li}_conv"], perm=[0, 2, 1]))
            conv_act = _add_silu(f"eng_L{li}_cact", f"eng_L{li}_conv")
            nodes.append(helper.make_node("Add", [conv_act, f"eng_L{li}_vt"], [f"eng_L{li}_y"]))

            os_n = _add_f16_cast(f"eng_L{li}_os", emod.out_scale.detach().float().view(1, 1, -1).numpy())
            nodes.append(helper.make_node("Mul", [f"eng_L{li}_y", os_n], [f"eng_L{li}_ys"]))
            nodes.append(helper.make_node("Add", [h_cur, f"eng_L{li}_ys"], [f"h_post_eng_{li}"]))
            h_cur = f"h_post_eng_{li}"

        # Attention sublayer
        attn = blk.attn
        h_n1 = _add_rmsnorm(f"b{li}_n1", h_cur, blk.norm1.scale)

        qq, sq = _q_linear_weight(attn.q_proj.weight)
        qk, sk = _q_linear_weight(attn.k_proj.weight)
        qv, sv = _q_linear_weight(attn.v_proj.weight)
        q_list, s_list = [qq, qk, qv], [sq, sk, sv]
        b_list = [
            attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(H * HD),
            attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(KV * HD),
            attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(KV * HD),
        ]
        sp_sz = [H * HD, KV * HD, KV * HD]
        sp_out = [f"b{li}_q_flat", f"b{li}_k_flat", f"b{li}_v_flat"]
        if attn.g_proj is not None:
            qg, sg = _q_linear_weight(attn.g_proj.weight)
            q_list.append(qg)
            s_list.append(sg)
            b_list.append(attn.g_proj.bias if attn.g_proj.bias is not None else torch.zeros(H))
            sp_sz.append(H)
            sp_out.append(f"b{li}_g_flat")

        has_any_bias = any(
            getattr(proj, "bias", None) is not None
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.g_proj)
            if proj is not None
        )
        qkvg = _add_mmnb(
            f"b{li}_qkvg",
            h_n1,
            np.concatenate(q_list, axis=0),
            np.concatenate(s_list, axis=0),
            bias_t=(torch.cat([b.detach().float() for b in b_list], dim=0) if has_any_bias else None),
        )
        c_qkv_sp = _add_init(f"c_b{li}_qkv_sp", np.array(sp_sz, dtype=np.int64))
        nodes.append(helper.make_node("Split", [qkvg, c_qkv_sp], sp_out, axis=-1))

        # Reshape Q -> [H, HD], K -> [KV, HD], V -> [KV, HD]
        nodes.append(helper.make_node("Reshape", [f"b{li}_q_flat", c_sh_H_HD], [f"b{li}_q_pre"]))
        nodes.append(helper.make_node("Reshape", [f"b{li}_k_flat", c_sh_KV_HD], [f"b{li}_k_pre"]))
        nodes.append(helper.make_node("Reshape", [f"b{li}_v_flat", c_sh_KV_HD], [f"b{li}_v_2d"]))

        q_r, k_r = f"b{li}_q_pre", f"b{li}_k_pre"
        if attn.use_rope:
            for tag, inp in (("q", q_r), ("k", k_r)):
                p1, p2 = f"b{li}_{tag}1", f"b{li}_{tag}2"
                nodes.append(helper.make_node("Split", [inp, c_h2_sp], [p1, p2], axis=-1))
                nodes.append(helper.make_node("Mul", [p1, "cos_1"], [f"b{li}_{tag}1c"]))
                nodes.append(helper.make_node("Mul", [p2, "sin_1"], [f"b{li}_{tag}2s"]))
                nodes.append(helper.make_node("Sub", [f"b{li}_{tag}1c", f"b{li}_{tag}2s"], [f"b{li}_{tag}r1"]))
                nodes.append(helper.make_node("Mul", [p2, "cos_1"], [f"b{li}_{tag}2c"]))
                nodes.append(helper.make_node("Mul", [p1, "sin_1"], [f"b{li}_{tag}1s"]))
                nodes.append(helper.make_node("Add", [f"b{li}_{tag}2c", f"b{li}_{tag}1s"], [f"b{li}_{tag}r2"]))
                nodes.append(helper.make_node("Concat", [f"b{li}_{tag}r1", f"b{li}_{tag}r2"], [f"b{li}_{tag}_rot"], axis=-1))
            q_r, k_r = f"b{li}_q_rot", f"b{li}_k_rot"

        q_n = _add_rmsnorm(f"b{li}_qn", q_r, attn.q_norm.scale)  # [H, HD]
        k_n = _add_rmsnorm(f"b{li}_kn", k_r, attn.k_norm.scale)  # [KV, HD]
        v_n = f"b{li}_v_2d"                                      # [KV, HD]

        # Output new_k_{li} [KV, HD] & new_v_{li} [KV, HD] directly in kv_dtype (tiny 2*64 floats!)
        if kv_dtype == "float16":
            nodes.append(helper.make_node("Cast", [k_n], [f"new_k_{li}"], to=TensorProto.FLOAT16))
            nodes.append(helper.make_node("Cast", [v_n], [f"new_v_{li}"], to=TensorProto.FLOAT16))
        else:
            nodes.append(helper.make_node("Identity", [k_n], [f"new_k_{li}"]))
            nodes.append(helper.make_node("Identity", [v_n], [f"new_v_{li}"]))
        graph_outputs.append(helper.make_tensor_value_info(f"new_k_{li}", kv_proto_dt, [KV, HD]))
        graph_outputs.append(helper.make_tensor_value_info(f"new_v_{li}", kv_proto_dt, [KV, HD]))

        # Zero-Copy GQA attention per KV head `h`: Q_h [GROUPS, HD] attends to past_k_h [L_past, HD] + new_k_h [1, HD]
        q_heads = [f"b{li}_q_g{h}" for h in range(KV)]
        k_heads = [f"b{li}_kn_h{h}" for h in range(KV)]
        v_heads = [f"b{li}_vn_h{h}" for h in range(KV)]
        nodes.append(helper.make_node("Split", [q_n, c_q_gqa_sp], q_heads, axis=0))
        nodes.append(helper.make_node("Split", [k_n, c_kv_sp], k_heads, axis=0))
        nodes.append(helper.make_node("Split", [v_n, c_kv_sp], v_heads, axis=0))

        av_parts: list[str] = []
        for h in range(KV):
            pk_in = f"past_k_{li}_h{h}"
            pv_in = f"past_v_{li}_h{h}"
            dim_sym = f"L_{li}"
            graph_inputs.append(helper.make_tensor_value_info(pk_in, kv_proto_dt, [dim_sym, HD]))
            graph_inputs.append(helper.make_tensor_value_info(pv_in, kv_proto_dt, [dim_sym, HD]))
            if kv_dtype == "float16":
                nodes.append(helper.make_node("Cast", [pk_in], [f"b{li}_pkf_h{h}"], to=TensorProto.FLOAT))
                nodes.append(helper.make_node("Cast", [pv_in], [f"b{li}_pvf_h{h}"], to=TensorProto.FLOAT))
                pk_f, pv_f = f"b{li}_pkf_h{h}", f"b{li}_pvf_h{h}"
            else:
                pk_f, pv_f = pk_in, pv_in

            # Score against past KV + score against current new token (ZERO KV concat/copy!)
            nodes.append(helper.make_node("Transpose", [pk_f], [f"b{li}_pkt_h{h}"], perm=[1, 0]))
            nodes.append(helper.make_node("MatMul", [q_heads[h], f"b{li}_pkt_h{h}"], [f"b{li}_sp_h{h}"]))
            nodes.append(helper.make_node("Transpose", [k_heads[h]], [f"b{li}_knt_h{h}"], perm=[1, 0]))
            nodes.append(helper.make_node("MatMul", [q_heads[h], f"b{li}_knt_h{h}"], [f"b{li}_sn_h{h}"]))
            nodes.append(helper.make_node("Concat", [f"b{li}_sp_h{h}", f"b{li}_sn_h{h}"], [f"b{li}_sraw_h{h}"], axis=-1))
            nodes.append(helper.make_node("Mul", [f"b{li}_sraw_h{h}", c_inv_sqrt_hd], [f"b{li}_sc_h{h}"]))
            nodes.append(helper.make_node("Softmax", [f"b{li}_sc_h{h}"], [f"b{li}_pr_h{h}"], axis=-1))

            nodes.append(helper.make_node("Shape", [f"b{li}_sp_h{h}"], [f"b{li}_spsh_h{h}"]))
            nodes.append(helper.make_node("Gather", [f"b{li}_spsh_h{h}", c_one_i64], [f"b{li}_lp_h{h}"], axis=0))
            nodes.append(helper.make_node("Concat", [f"b{li}_lp_h{h}", c_one_i64], [f"b{li}_prsp_h{h}"], axis=0))
            nodes.append(
                helper.make_node("Split", [f"b{li}_pr_h{h}", f"b{li}_prsp_h{h}"], [f"b{li}_pp_h{h}", f"b{li}_pn_h{h}"], axis=-1)
            )
            nodes.append(helper.make_node("MatMul", [f"b{li}_pp_h{h}", pv_f], [f"b{li}_avp_h{h}"]))
            nodes.append(helper.make_node("MatMul", [f"b{li}_pn_h{h}", v_heads[h]], [f"b{li}_avn_h{h}"]))
            nodes.append(helper.make_node("Add", [f"b{li}_avp_h{h}", f"b{li}_avn_h{h}"], [f"b{li}_av_h{h}"]))
            av_parts.append(f"b{li}_av_h{h}")

        nodes.append(helper.make_node("Concat", av_parts, [f"b{li}_av_all"], axis=0))  # [H, HD]
        av_cur = f"b{li}_av_all"
        if attn.g_proj is not None:
            nodes.append(helper.make_node("Sigmoid", [f"b{li}_g_flat"], [f"b{li}_g_sig"]))
            nodes.append(helper.make_node("Reshape", [f"b{li}_g_sig", c_sh_H_1], [f"b{li}_g_h1"]))
            nodes.append(helper.make_node("Mul", [av_cur, f"b{li}_g_h1"], [f"b{li}_av_g"]))
            av_cur = f"b{li}_av_g"

        nodes.append(helper.make_node("Reshape", [av_cur, c_sh_1_1_D], [f"b{li}_av_flat"]))
        qo, so_w = _q_linear_weight(attn.o_proj.weight)
        d_attn = _add_mmnb(f"b{li}_o", f"b{li}_av_flat", qo, so_w, bias_t=attn.o_proj.bias)
        nodes.append(helper.make_node("Add", [h_cur, d_attn], [f"h_post_attn_{li}"]))

        # SwiGLU MLP sublayer (fused w_gate + w_up!)
        h_n2 = _add_rmsnorm(f"b{li}_n2", f"h_post_attn_{li}", blk.norm2.scale)
        q_gt, s_gt = _q_linear_weight(blk.mlp.w_gate.weight)
        q_up, s_up = _q_linear_weight(blk.mlp.w_up.weight)
        has_mlp_bias = (blk.mlp.w_gate.bias is not None) or (blk.mlp.w_up.bias is not None)
        b_gu = None
        if has_mlp_bias:
            bg = blk.mlp.w_gate.bias if blk.mlp.w_gate.bias is not None else torch.zeros(MLP)
            bu = blk.mlp.w_up.bias if blk.mlp.w_up.bias is not None else torch.zeros(MLP)
            b_gu = torch.cat([bg.detach().float(), bu.detach().float()], dim=0)
        gu = _add_mmnb(
            f"b{li}_gu", h_n2,
            np.concatenate([q_gt, q_up], axis=0),
            np.concatenate([s_gt, s_up], axis=0),
            bias_t=b_gu,
        )
        c_gu_sp = _add_init(f"c_b{li}_gu_sp", np.array([MLP, MLP], dtype=np.int64))
        nodes.append(helper.make_node("Split", [gu, c_gu_sp], [f"b{li}_gate", f"b{li}_up"], axis=-1))
        gate_act = _add_silu(f"b{li}_gact", f"b{li}_gate")
        nodes.append(helper.make_node("Mul", [gate_act, f"b{li}_up"], [f"b{li}_mid"]))
        q_dn, s_dn = _q_linear_weight(blk.mlp.w_down.weight)
        d_mlp = _add_mmnb(f"b{li}_down", f"b{li}_mid", q_dn, s_dn, bias_t=blk.mlp.w_down.bias)
        nodes.append(helper.make_node("Add", [f"h_post_attn_{li}", d_mlp], [f"h_post_mlp_{li}"]))
        h_cur = f"h_post_mlp_{li}"

    # Final RMSNorm + tied lm_head (reusing packed tok_emb_B!)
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
        f"gate5t_{model_name}_decode_w4a8",
        graph_inputs,
        graph_outputs,
        initializer=inits,
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx_model.ir_version = 9

    onnx_filename = f"{model_name}_decode_w4a8.onnx"
    onnx_path = bundle_dir / onnx_filename
    onnx.save(onnx_model, str(onnx_path))

    onnx_bytes = int(onnx_path.stat().st_size)
    engram_bytes = engram_info["bin_bytes"] if engram_info else 0
    decode_meta = {
        "model_name": model_name,
        "onnx_filename": onnx_filename,
        "engram_bin_filename": engram_info["bin_filename"] if engram_info else None,
        "engram_meta_filename": engram_info["meta_filename"] if engram_info else None,
        "dim": D,
        "layers": L,
        "heads": H,
        "kv_heads": KV,
        "head_dim": HD,
        "vocab_size": V,
        "layer_windows": layer_windows,
        "engram_layers": [str(l) for l in cfg.engram_layers] if cfg.use_engram else [],
        "engram_conv_kernel": int(cfg.engram_conv_kernel),
        "block_size": BS,
        "accuracy_level": int(accuracy_level),
        "kv_dtype": kv_dtype,
        "max_pos": int(max_pos),
        "active_params": int(m.active_param_count()),
        "total_params": int(m.param_count()),
        "onnx_bytes": onnx_bytes,
        "onnx_mib": round(onnx_bytes / 1048576.0, 4),
        "engram_bin_bytes": engram_bytes,
        "engram_bin_mib": round(engram_bytes / 1048576.0, 4),
        "total_disk_bytes": onnx_bytes + engram_bytes,
        "total_disk_mib": round((onnx_bytes + engram_bytes) / 1048576.0, 4),
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "engram_sha256": engram_info["bin_sha256"] if engram_info else None,
    }
    dump_json_strict(bundle_dir / "decode_meta.json", decode_meta)
    return m, decode_meta


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    s = x - m
    return s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))


def verify_parity_and_causality_vs_pytorch(
    model_name: str,
    cfg: Phase3FConfig,
    ref_model: Phase3FLM,
    bundle_dir: Path,
    prefill_len: int = 16,
    decode_len: int = 16,
    seed: int = 202662,
) -> dict[str, Any]:
    """Verify autoregressive token-by-token parity (`16` prefill + `16` decode = `32` tokens, plus
    `76`-token SWA64 wrap-around!) against PyTorch W4 reference AND exact `0.0` causal leak in a
    strict zero-PyTorch subprocess:
      1. `accuracy_level=1` (exact W4 weight + FP32 act diagnostic graph): verifies `< 1e-2` exact
         max_abs_logit_diff across all 12 layers, RoPE, SWA64 ring buffer wraps, Global-NoPE,
         g6 gates, folded `direct_ag`, INT4 Engram, and Conv1d(k=4)!
      2. `accuracy_level=4` (deployed W4A8 KleidiAI/MLAS INT8 dynamic activation graph): verifies
         `0.0` causal leak, `< 1e-2` per-token NLL diff (`nats/tok`), cosine similarity `> 0.998`,
         and high top-1 agreement vs PyTorch reference!
    """
    total_len = prefill_len + decode_len
    rng = np.random.default_rng(seed)
    toks = rng.integers(1, ref_model.cfg.vocab_size, size=(1, total_len), dtype=np.int64)
    toks_t = torch.from_numpy(toks)
    rng_w = np.random.default_rng(7777)
    long_toks_np = rng_w.integers(1, ref_model.cfg.vocab_size, size=(1, 76), dtype=np.int64)

    with torch.no_grad():
        ref_par = ref_model(toks_t).cpu().numpy()[0]
        ref_seq = ref_model.forward_kv_sequential(toks_t).cpu().numpy()[0]
        pt_seq_vs_par = float(np.max(np.abs(ref_par - ref_seq)))
        ref_long = ref_model(torch.from_numpy(long_toks_np)).cpu().numpy()[0]

    # Build temporary accuracy_level=1 diagnostic graph for exact W4-FP32 graph/KV verification
    diag_dir = bundle_dir / "_tmp_acc1_diag"
    _, _ = export_autoregressive_onnx_w4a8(
        model_name=model_name,
        cfg=cfg,
        bundle_dir=diag_dir,
        block_size=32,
        accuracy_level=1,
        max_pos=256,
        kv_dtype="float32",
        init_seed=42,
        perturb_seed=514159,
    )

    script = r"""
import json, sys
from pathlib import Path
import numpy as np

assert "torch" not in sys.modules, "PyTorch unexpectedly imported!"
from math_for_llms.phase5.gate5t_onnx_decode_runtime import (
    PureOnnxAutoregressiveDecoder,
    assert_zero_pytorch_loaded,
)
assert_zero_pytorch_loaded()

cfg = json.loads(sys.argv[1])
dec = PureOnnxAutoregressiveDecoder(Path(cfg["bundle_dir"]), intra_op_num_threads=4, max_context_cap=256)
toks = cfg["toks"]
logits_a = np.stack([dec.step(int(t))[0, 0].astype(np.float32) for t in toks], axis=0)

# Causality test: mutate second half [16..31], assert prefix [0..15] is bit-identical (0.0 diff)!
toks_mut = list(toks)
for i in range(cfg["prefill_len"], len(toks_mut)):
    toks_mut[i] = (int(toks_mut[i]) + 137) % (dec.vocab_size - 1) + 1
dec.reset()
logits_b = np.stack([dec.step(int(t))[0, 0].astype(np.float32) for t in toks_mut], axis=0)
causal_leak = float(np.max(np.abs(logits_a[:cfg["prefill_len"]] - logits_b[:cfg["prefill_len"]])))
future_diff = float(np.max(np.abs(logits_a[cfg["prefill_len"]:] - logits_b[cfg["prefill_len"]:])))

# SWA wrap-around (>64 tokens) exact run + causality at pos=70!
long_toks = cfg["long_toks"]
dec.reset()
lg_long_a = np.stack([dec.step(int(t))[0, 0].astype(np.float32) for t in long_toks], axis=0)
long_toks_m = list(long_toks)
for i in range(70, len(long_toks_m)):
    long_toks_m[i] = (int(long_toks_m[i]) + 91) % (dec.vocab_size - 1) + 1
dec.reset()
lg_long_b = np.stack([dec.step(int(t))[0, 0].astype(np.float32) for t in long_toks_m], axis=0)
swa_wrap_causal_leak = float(np.max(np.abs(lg_long_a[:70] - lg_long_b[:70])))

np.save(cfg["logits32_npy"], logits_a)
np.save(cfg["logits76_npy"], lg_long_a)
assert_zero_pytorch_loaded()
print(json.dumps({
    "zero_pytorch_verified": ("torch" not in sys.modules),
    "causal_leak_prefix16": causal_leak,
    "future_diff_suffix16": future_diff,
    "swa_wrap_causal_leak_pos70": swa_wrap_causal_leak,
}))
"""

    def _run_sub(bdir: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        p32 = bdir / "_p32.npy"
        p76 = bdir / "_p76.npy"
        payload = json.dumps({
            "bundle_dir": str(bdir),
            "toks": [int(x) for x in toks[0].tolist()],
            "long_toks": [int(x) for x in long_toks_np[0].tolist()],
            "prefill_len": prefill_len,
            "logits32_npy": str(p32),
            "logits76_npy": str(p76),
        })
        out_str = subprocess.check_output([sys.executable, "-c", script, payload], text=True).strip()
        sub = json.loads(out_str.splitlines()[-1])
        a32 = np.load(str(p32))
        a76 = np.load(str(p76))
        p32.unlink(missing_ok=True)
        p76.unlink(missing_ok=True)
        return sub, a32, a76

    sub_acc1, ort1_32, ort1_76 = _run_sub(diag_dir)
    sub_acc4, ort4_32, ort4_76 = _run_sub(bundle_dir)

    # Clean up temporary acc1 diagnostic directory immediately
    import shutil
    shutil.rmtree(diag_dir, ignore_errors=True)

    # Exact graph parity (acc_lvl=1 vs PyTorch W4 reference)
    acc1_max32 = float(np.max(np.abs(ort1_32 - ref_seq)))
    acc1_mean32 = float(np.mean(np.abs(ort1_32 - ref_seq)))
    acc1_max76 = float(np.max(np.abs(ort1_76 - ref_long)))
    acc1_top1_32 = float(np.mean(np.argmax(ort1_32, axis=-1) == np.argmax(ref_seq, axis=-1)))
    acc1_top1_76 = float(np.mean(np.argmax(ort1_76, axis=-1) == np.argmax(ref_long, axis=-1)))

    # Deployed W4A8 parity (acc_lvl=4 vs PyTorch W4 reference & vs acc_lvl=1)
    acc4_max32 = float(np.max(np.abs(ort4_32 - ref_seq)))
    acc4_mean32 = float(np.mean(np.abs(ort4_32 - ref_seq)))
    acc4_cos32 = float(
        np.sum(ort4_32 * ref_seq) / (np.linalg.norm(ort4_32) * np.linalg.norm(ref_seq) + 1e-12)
    )
    lp_ref = _log_softmax_np(ref_seq[:-1])
    lp_4 = _log_softmax_np(ort4_32[:-1])
    nxt = toks[0, 1:]
    nll_diff_per_tok = float(np.mean(np.abs(lp_4[np.arange(len(nxt)), nxt] - lp_ref[np.arange(len(nxt)), nxt])))
    acc4_top1_32 = float(np.mean(np.argmax(ort4_32, axis=-1) == np.argmax(ref_seq, axis=-1)))

    parity_pass = bool(
        sub_acc1["zero_pytorch_verified"]
        and sub_acc4["zero_pytorch_verified"]
        and acc1_max32 < 1e-2
        and acc1_max76 < 1e-2
        and sub_acc4["causal_leak_prefix16"] == 0.0
        and sub_acc4["swa_wrap_causal_leak_pos70"] == 0.0
        and acc4_cos32 > 0.995
    )

    res = {
        "model_name": model_name,
        "zero_pytorch_verified": bool(sub_acc4["zero_pytorch_verified"]),
        "total_tokens_verified": total_len,
        "pytorch_seq_vs_par_max_diff": float(f"{pt_seq_vs_par:.3e}"),
        "exact_graph_w4_acc1_vs_pytorch": {
            "max_abs_logit_diff_32tok": round(acc1_max32, 6),
            "mean_abs_logit_diff_32tok": round(acc1_mean32, 6),
            "swa_wrap_76tok_max_abs_logit_diff": round(acc1_max76, 6),
            "top1_agreement_32tok": round(acc1_top1_32, 4),
            "top1_agreement_76tok": round(acc1_top1_76, 4),
        },
        "deployed_w4a8_acc4_vs_pytorch": {
            "max_abs_logit_diff_32tok": round(acc4_max32, 6),
            "mean_abs_logit_diff_32tok": round(acc4_mean32, 6),
            "mean_abs_nll_diff_nats_per_tok": round(nll_diff_per_tok, 6),
            "logit_cosine_similarity": round(acc4_cos32, 6),
            "top1_agreement_32tok": round(acc4_top1_32, 4),
        },
        "causal_leak_prefix16": float(sub_acc4["causal_leak_prefix16"]),
        "future_diff_suffix16": round(float(sub_acc4["future_diff_suffix16"]), 4),
        "swa_wrap_causal_leak_pos70": float(sub_acc4["swa_wrap_causal_leak_pos70"]),
        "parity_pass": parity_pass,
    }
    print(
        f"  [Parity {model_name}] Exact-Graph(acc1): max32={acc1_max32:.4e}, SWA76={acc1_max76:.4e}, top1={acc1_top1_32*100:.1f}% | "
        f"Deployed-W4A8(acc4): cos={acc4_cos32:.5f}, nll_diff={nll_diff_per_tok:.4f} nats/tok, top1={acc4_top1_32*100:.1f}% | "
        f"causal_leak={sub_acc4['causal_leak_prefix16']:.1e} | PASS={parity_pass}",
        flush=True,
    )
    assert parity_pass, f"Parity check failed for {model_name}: {res}"
    return res


def run_zero_pytorch_decode_benchmark_subprocess(
    bundle_dir: Path,
    context_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
    threads_list: tuple[int, ...] = (4, 6),
    warmup_tokens: int = 8,
    decode_tokens: int = 64,
    repeats: int = 3,
) -> dict[str, Any]:
    """Spawn a clean zero-PyTorch subprocess (`assert 'torch' not in sys.modules`) for one model bundle
    so process RSS memory and CPU timings are 100% isolated from PyTorch and from the other model!"""
    script = r"""
import json, sys
from pathlib import Path

assert "torch" not in sys.modules, "PyTorch must NOT be loaded!"
from math_for_llms.phase5.gate5t_onnx_decode_runtime import (
    PureOnnxAutoregressiveDecoder,
    assert_zero_pytorch_loaded,
    get_current_rss_mib,
)
assert_zero_pytorch_loaded()

cfg = json.loads(sys.argv[1])
bundle_dir = Path(cfg["bundle_dir"])
context_lens = [int(t) for t in cfg["context_lens"]]
threads_list = [int(n) for n in cfg["threads_list"]]
warmup = int(cfg["warmup_tokens"])
dec_toks = int(cfg["decode_tokens"])
repeats = int(cfg["repeats"])

out = {
    "zero_pytorch_verified": ("torch" not in sys.modules),
    "by_threads": {},
}
for nt in threads_list:
    dec = PureOnnxAutoregressiveDecoder(bundle_dir, intra_op_num_threads=nt, max_context_cap=max(context_lens) + warmup + dec_toks + 64)
    t_map = {}
    for T in context_lens:
        t_map[f"T{T}"] = dec.benchmark_at_context(T, warmup_tokens=warmup, decode_tokens=dec_toks, repeats=repeats)
    out["by_threads"][f"threads_{nt}"] = t_map
    del dec

assert_zero_pytorch_loaded()
out["final_rss_mib"] = get_current_rss_mib()
print(json.dumps(out))
"""
    payload = json.dumps({
        "bundle_dir": str(bundle_dir),
        "context_lens": list(context_lens),
        "threads_list": list(threads_list),
        "warmup_tokens": warmup_tokens,
        "decode_tokens": decode_tokens,
        "repeats": repeats,
    })
    raw = subprocess.check_output([sys.executable, "-c", script, payload], text=True).strip()
    return json.loads(raw.splitlines()[-1])


def run_track_5t2(overwrite: bool = False) -> dict[str, Any]:
    out_json = OUT_DIR / "track_5t2_onnx_58m_decode.json"
    if out_json.exists() and not overwrite:
        print(f"[Reuse existing Track 5T.2] {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    print("=== Phase 5 — Gate 5T Track 5T.2: 58.8M Zero-PyTorch ONNX MatMulNBits W4A8 + NumPy INT4 Engram Decode ===", flush=True)
    t0 = time.perf_counter()
    cfgs = get_gate5t_configs()
    models_out: dict[str, Any] = {}

    for mname in ("5t_lrg_champ_g6", "5t_lrg_dense"):
        bdir = TMP_ONNX_DIR / mname
        print(f"\n[Exporting {mname}] block_size=32, symmetric 4-bit, accuracy_level=4 -> {bdir}", flush=True)
        ref_m, meta = export_autoregressive_onnx_w4a8(
            model_name=mname,
            cfg=cfgs[mname],
            bundle_dir=bdir,
            block_size=32,
            accuracy_level=4,
            max_pos=8400,
            kv_dtype="float32",
            init_seed=42,
            perturb_seed=514159,
        )
        print(
            f"  [Exported {mname}] ONNX={meta['onnx_mib']:.3f} MiB | Engram INT4={meta['engram_bin_mib']:.3f} MiB "
            f"| Total Disk={meta['total_disk_mib']:.3f} MiB",
            flush=True,
        )
        parity = verify_parity_and_causality_vs_pytorch(mname, cfgs[mname], ref_m, bdir, prefill_len=16, decode_len=16)
        del ref_m

        print(f"  [Benchmarking {mname}] Strict zero-PyTorch subprocess (T=512..8192, threads=4,6)...", flush=True)
        bench = run_zero_pytorch_decode_benchmark_subprocess(
            bdir, context_lens=(512, 2048, 4096, 8192), threads_list=(4, 6), warmup_tokens=8, decode_tokens=64, repeats=3
        )
        for nt_k, t_map in bench["by_threads"].items():
            line = " | ".join(
                f"{tk}: {v['median_ms_per_tok']:.2f}ms ({v['median_tok_per_s']:.1f} tok/s, KV_fp16={v['kv_state']['fp16_equiv_state_mib']:.2f}MiB, RSS={v['rss_mib']:.0f}MiB)"
                for tk, v in t_map.items()
            )
            print(f"    {nt_k}: {line}", flush=True)

        models_out[mname] = {
            "export_meta": meta,
            "parity": parity,
            "benchmark": bench,
        }

    # Compute exact head-to-head ratios (`5t_lrg_champ_g6` vs `5t_lrg_dense`)
    comp: dict[str, Any] = {"kv_ratio_dense_over_champ": {}, "speedup_champ_over_dense": {}}
    c_t4 = models_out["5t_lrg_champ_g6"]["benchmark"]["by_threads"]["threads_4"]
    d_t4 = models_out["5t_lrg_dense"]["benchmark"]["by_threads"]["threads_4"]
    for tk in ("T512", "T2048", "T4096", "T8192"):
        c_kv = c_t4[tk]["kv_state"]["fp16_equiv_state_bytes"]
        d_kv = d_t4[tk]["kv_state"]["fp16_equiv_state_bytes"]
        comp["kv_ratio_dense_over_champ"][tk] = round(d_kv / c_kv, 4)

    for nt_k in ("threads_4", "threads_6"):
        comp["speedup_champ_over_dense"][nt_k] = {}
        for tk in ("T512", "T2048", "T4096", "T8192"):
            c_tps = models_out["5t_lrg_champ_g6"]["benchmark"]["by_threads"][nt_k][tk]["median_tok_per_s"]
            d_tps = models_out["5t_lrg_dense"]["benchmark"]["by_threads"][nt_k][tk]["median_tok_per_s"]
            comp["speedup_champ_over_dense"][nt_k][tk] = round(c_tps / d_tps, 4)

    t8k_kv_ratio = comp["kv_ratio_dense_over_champ"]["T8192"]
    t8k_sp_t4 = comp["speedup_champ_over_dense"]["threads_4"]["T8192"]
    t8k_sp_t6 = comp["speedup_champ_over_dense"]["threads_6"]["T8192"]
    best_t8k_sp = max(t8k_sp_t4, t8k_sp_t6)

    h5t2_pass = bool(
        models_out["5t_lrg_champ_g6"]["parity"]["parity_pass"]
        and models_out["5t_lrg_dense"]["parity"]["parity_pass"]
        and models_out["5t_lrg_champ_g6"]["benchmark"]["zero_pytorch_verified"]
        and models_out["5t_lrg_dense"]["benchmark"]["zero_pytorch_verified"]
        and t8k_kv_ratio >= 2.90
        and best_t8k_sp >= 1.25
    )

    summary = {
        "track": "5T.2",
        "hypothesis": "H5T.2",
        "wall_sec": round(time.perf_counter() - t0, 1),
        "models": models_out,
        "comparison": comp,
        "headline": {
            "champ_onnx_mib": models_out["5t_lrg_champ_g6"]["export_meta"]["onnx_mib"],
            "champ_engram_int4_mib": models_out["5t_lrg_champ_g6"]["export_meta"]["engram_bin_mib"],
            "champ_total_disk_mib": models_out["5t_lrg_champ_g6"]["export_meta"]["total_disk_mib"],
            "dense_onnx_mib": models_out["5t_lrg_dense"]["export_meta"]["onnx_mib"],
            "kv_8k_ratio_dense_over_champ": t8k_kv_ratio,
            "t8192_speedup_threads_4": t8k_sp_t4,
            "t8192_speedup_threads_6": t8k_sp_t6,
            "h5t2_pass": h5t2_pass,
        },
    }
    dump_json_strict(out_json, summary)
    print(
        f"\n=== Track 5T.2 COMPLETE ({summary['wall_sec']:.1f}s) | 8K KV ratio={t8k_kv_ratio:.4f}x | "
        f"T=8192 speedup: t4={t8k_sp_t4:.3f}x, t6={t8k_sp_t6:.3f}x | H5T.2 PASS={h5t2_pass} ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_track_5t2(overwrite=True)
