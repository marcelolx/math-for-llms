"""Phase 5 — Gate 5Q Model Configurations & Pre-Flight Invariant Verification Suite.

Covers all 3 Gate 5Q tracks BEFORE locking pre-registration & starting MPS training:
  - Track 5Q.1: `5p_ptbr_15m_100mtok` (`13.420M` active / `21.809M` total, `11.151 MiB` W4+RAM4)
    real zero-PyTorch ONNX Runtime CPU `MatMulNBits` W4A8 + pure-NumPy bit-packed INT4 Engram
    deployment (`onnx + int4_engram <= 12.0 MiB`).
  - Track 5Q.2: `5q_ptbr_28m_100mtok` (`d=512, 8L, 8h/2kv, mlp=1536`, `262k×32` Engram; `25.241M`
    active / `33.630M` total at `vocab=1536` — exact `28.6M` WikiText-8k architecture tier —
    `16.984 MiB` W4+RAM4) on the exact same `102M` leak-free PT-BR stream (`0` held-out 7-grams).
  - Track 5Q.3: Permissive Python Code transfer bake-off at `seq_len=512`, `12.8M` active (`d=384, 6L`):
      * `5q_code_dense` (`12.589M` active, Full-RoPE)
      * `5q_code_champ_g6` (`12.819M` active / `29.596M` total, `Engram 65k×32`, strictly sub-FLOP
        `0.97182x` total MACs / `0.96347x` non-head MACs at `T=512`, `2.95x` smaller 8K KV!).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
)
from math_for_llms.phase3.train_3f import verify_causality_and_decode_parity_3f
from math_for_llms.phase5.gate5m_model import dump_json_strict

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5q"


def get_gate5q_configs() -> dict[str, Phase3FConfig]:
    return {
        "5p_ptbr_15m_100mtok": Phase3FConfig(
            vocab_size=1536,
            seq_len=256,
            dim=384,
            layers=8,
            heads=6,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=1024,
            arch="hybrid_swa_nope",
            global_layers=(2, 5, 7),
            swa_window=64,
            attn_gate_mode="all",
            use_direct_ag=True,
            use_engram=True,
            engram_layers=(1, 2),
            engram_orders=(2, 3),
            engram_heads=2,
            engram_num_rows=32768,  # 8 tables * 32,768 = 262,144 x 32 total rows (4.500 MiB INT4!)
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
        "5q_ptbr_28m_100mtok": Phase3FConfig(
            vocab_size=1536,
            seq_len=256,
            dim=512,
            layers=8,
            heads=8,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=1536,
            arch="hybrid_swa_nope",
            global_layers=(2, 5, 7),
            swa_window=64,
            attn_gate_mode="all",
            use_direct_ag=True,
            use_engram=True,
            engram_layers=(1, 2),
            engram_orders=(2, 3),
            engram_heads=2,
            engram_num_rows=32768,  # 8 tables * 32,768 = 262,144 x 32 total rows (4.500 MiB INT4!)
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
        "5q_code_dense": Phase3FConfig(
            vocab_size=8192,
            seq_len=512,
            dim=384,
            layers=6,
            heads=6,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=1024,
            arch="dense",
            global_layers=(),
            swa_window=64,
            attn_gate_mode="none",
            use_direct_ag=False,
            use_engram=False,
        ),
        "5q_code_champ_g6": Phase3FConfig(
            vocab_size=8192,
            seq_len=512,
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
            engram_num_rows=65536,  # 8 tables * 65,536 x 32 (exact 5a_champ_g6 architecture!)
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
    }


def _verify_ort_matmul_nbits() -> dict[str, Any]:
    """Verify ONNX Runtime CPU `com.microsoft::MatMulNBits` (both FP32-act acc=1 and W4A8 acc=4)."""
    K, N, bs = 256, 384, 128
    rng = np.random.default_rng(202657)
    A = rng.standard_normal((2, 4, K)).astype(np.float32)
    q_int = rng.integers(-7, 8, size=(N, K // bs, bs), dtype=np.int8)
    s_f16 = rng.uniform(0.01, 0.05, size=(N, K // bs, 1)).astype(np.float16)
    W_ref = (q_int.astype(np.float32) * s_f16.astype(np.float32)).reshape(N, K)
    Y_ref = A @ W_ref.T

    q_u = (q_int + 8).astype(np.uint8)
    packed = (q_u[:, :, 0::2] & 0x0F) | ((q_u[:, :, 1::2] & 0x0F) << 4)

    res: dict[str, Any] = {"onnx_version": onnx.__version__, "ort_version": ort.__version__}
    for acc in (1, 4):
        nodes = [
            helper.make_node("Cast", ["scales_f16"], ["scales_f32"], to=TensorProto.FLOAT),
            helper.make_node(
                "MatMulNBits",
                ["A", "B", "scales_f32"],
                ["Y"],
                domain="com.microsoft",
                K=K,
                N=N,
                bits=4,
                block_size=bs,
                accuracy_level=acc,
            ),
        ]
        graph = helper.make_graph(
            nodes,
            f"preflight_mmnb_acc{acc}",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["B", "T", K])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["B", "T", N])],
            initializer=[
                numpy_helper.from_array(packed, "B"),
                numpy_helper.from_array(s_f16.reshape(-1), "scales_f16"),
            ],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        Y = sess.run(None, {"A": A})[0]
        diff = np.abs(Y - Y_ref)
        res[f"acc{acc}_max_abs_vs_fp32_ref"] = round(float(diff.max()), 6)
        res[f"acc{acc}_mean_abs_vs_fp32_ref"] = round(float(diff.mean()), 6)
    assert res["acc1_max_abs_vs_fp32_ref"] < 1e-5, f"MatMulNBits acc=1 mismatch: {res}"
    return res


def run_preflight() -> dict[str, Any]:
    dev = setup_cuda_guardrail(0.78)
    print(f"=== Gate 5Q Pre-Flight Verification (device={dev}) ===", flush=True)
    cfgs = get_gate5q_configs()
    report: dict[str, Any] = {"device": str(dev), "accounting": {}, "checks": {}}

    macs: dict[str, dict[str, Any]] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 512, 2048, 4096, 8192))
        d = compute_deployed_bytes_3f(m, a)
        tab_rat = m.engram_table_param_count() / max(1, m.active_param_count())
        assert tab_rat <= 3.0, f"Engram tab/act > 3.0x on {name}: {tab_rat:.2f}"
        macs[name] = a
        report["accounting"][name] = {
            "active_params": m.active_param_count(),
            "active_params_m": round(m.active_param_count() / 1e6, 4),
            "total_params": m.param_count(),
            "total_params_m": round(m.param_count() / 1e6, 4),
            "engram_table_params": m.engram_table_param_count(),
            "engram_table_to_active_ratio": round(tab_rat, 3),
            "total_train_fwd_macs": a["total_train_fwd_macs"],
            "total_train_fwd_no_head_macs": a["total_train_fwd_no_head_macs"],
            "kv_2k_fp16_kib": a["state_by_T"]["2048"]["total_state_fp16_kib"],
            "kv_8k_fp16_kib": a["state_by_T"]["8192"]["total_state_fp16_kib"],
            **d,
        }
        print(
            f"  [Acct] {name:22s} | act={m.active_param_count()/1e6:6.3f}M tot={m.param_count()/1e6:6.3f}M "
            f"(tab/act={tab_rat:.2f}x) | W4+R4={d['total_w4_ram4_mib']:6.3f}MiB",
            flush=True,
        )

    # Verify strict sub-FLOP ratio for Track 5Q.3 Python code bake-off
    r_tot = macs["5q_code_champ_g6"]["total_train_fwd_macs"] / macs["5q_code_dense"]["total_train_fwd_macs"]
    r_noh = macs["5q_code_champ_g6"]["total_train_fwd_no_head_macs"] / macs["5q_code_dense"]["total_train_fwd_no_head_macs"]
    assert r_tot <= 1.0 and r_noh <= 1.0, f"5q_code_champ_g6 NOT sub-FLOP: {r_tot:.5f}, {r_noh:.5f}"
    report["accounting"]["5q_code_champ_g6"]["mac_ratio_vs_dense"] = round(r_tot, 5)
    report["accounting"]["5q_code_champ_g6"]["mac_no_head_ratio_vs_dense"] = round(r_noh, 5)
    print(f"  [Iso-FLOP Code] 5q_code_champ_g6 / 5q_code_dense: tot={r_tot:.5f}, noHead={r_noh:.5f} (SUB-FLOP PASS)", flush=True)

    # Verify ONNX Runtime CPU MatMulNBits
    ort_check = _verify_ort_matmul_nbits()
    report["checks"]["ort_matmul_nbits"] = ort_check
    print(f"  [ORT MatMulNBits] acc1_max={ort_check['acc1_max_abs_vs_fp32_ref']:.2e}, acc4_mean={ort_check['acc4_mean_abs_vs_fp32_ref']:.4f} PASS", flush=True)

    # Verify causality + decode + weight-fold parity for 5q_ptbr_28m_100mtok & 5q_code_champ_g6
    for arm in ("5q_ptbr_28m_100mtok", "5q_code_champ_g6"):
        m = Phase3FLM(cfgs[arm]).to(dev).eval()
        init_model_3f_name_seeded(m, 42)
        v = verify_causality_and_decode_parity_3f(
            m, dev, label=f"preflight:{arm}", seq_len=128, check_cpu_offload=True, check_weight_fold=True
        )
        report["checks"][arm] = v
        del m
    if dev.type == "mps":
        torch.mps.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(OUT_DIR / "gate5q_preflight.json", report)
    print(f"=== Gate 5Q Pre-Flight ALL PASS -> {OUT_DIR / 'gate5q_preflight.json'} ===", flush=True)
    return report


if __name__ == "__main__":
    run_preflight()
