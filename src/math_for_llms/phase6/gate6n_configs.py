"""Phase 6 — Gate 6N Configurations & Pre-Registration Lock.

Locks `phase6/gate6n_prereg.json` and `phase6/gate6n_prereg.sha256` strictly BEFORE
running any unit tests, MPS training, or ONNX benchmarks ($0.00 cloud spend).
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from math_for_llms.phase3.models_3f import Phase3FConfig
from math_for_llms.phase3.mqar_3f import VOCAB_SIZE as MQAR_VOCAB
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs
from math_for_llms.phase6.gate6n_models import (
    Gate6NConfig,
    Gate6NLM,
    compute_gate6n_accounting,
    compute_packed_weight_bytes,
    measure_live_cache_fp16_bytes_6n,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase6" / "gate6n_prereg.json"
PREREG_SHA_PATH = ROOT / "phase6" / "gate6n_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase6_gate6n"
GATE6M_OUT_DIR = ROOT / "results" / "phase6_gate6m"

TRACK1_ARMS: tuple[str, ...] = (
    "6n_core_v3",
    "6n_gdn2_hybrid",
)

TRACK2A_ARMS: tuple[str, ...] = (
    "6n_28m_w4_qat",
    "6n_58m_fp_ctrl",
    "6n_58m_paretoq_2bit",
    "6n_58m_paretoq_158bit",
)

MQAR_ARMS_6N: tuple[str, ...] = (
    "6n_core_v3",
    "6n_gdn2_hybrid",
)


def _base_28m_cfg() -> Phase3FConfig:
    return replace(get_gate5m_configs()["5m_med_champ_g6"], seq_len=512)


def _base_wide_2x_cfg() -> Phase3FConfig:
    """2x-wide Core v3 backbone (`d=768, L=8, 12h/2kv, head_dim=64, mlp=1920, global=(2,5,7)`):
    53.17M active params, 46.71M non-emb 2D linear params -> exact <= 1.05x packed linear bytes
    at ParetoQ 2-bit (`g=64`, 2.25 bpw = 12.528 MiB) vs `6n_core_v3` W4 (`g=128`, 4.125 bpw =
    12.725 MiB incl. MTP / 11.952 MiB excl. MTP -> 0.9845x / 1.0482x)!
    """
    return replace(
        _base_28m_cfg(),
        dim=768,
        layers=8,
        heads=12,
        kv_heads=2,
        head_dim=64,
        mlp_hidden=1920,
        global_layers=(2, 5, 7),
    )


def get_gate6n_configs() -> dict[str, Gate6NConfig]:
    b28 = _base_28m_cfg()
    b58 = _base_wide_2x_cfg()
    return {
        # Locked reference anchor (for ONNX Core v2 export & accounting comparisons)
        "6m_base_champ_g6": Gate6NConfig(base=b28, optimizer_mode="muon"),
        # Track 6N.1
        "6n_core_v3": Gate6NConfig(
            base=b28,
            optimizer_mode="polar_normuon",
            use_canon_abcd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=1024,
            mtp_lambda=0.25,
        ),
        "6n_gdn2_hybrid": Gate6NConfig(
            base=b28,
            optimizer_mode="polar_normuon",
            use_canon_abcd=False,
            use_svformer_kv=True,
            use_soft_mtp=False,
            use_gdn2_local=True,
            gdn2_heads=6,
            gdn2_head_dim=64,
            gdn2_decay_rank=32,
            gdn2_chunk_size=16,
            gdn2_conv_kernel=4,
        ),
        # Track 6N.2a: Iso-Byte ParetoQ + Fair 1x W4 QAT Control
        "6n_28m_w4_qat": Gate6NConfig(
            base=b28,
            optimizer_mode="polar_normuon",
            use_canon_abcd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=1024,
            mtp_lambda=0.25,
            paretoq_mode="w4_qat",
            paretoq_group_size=128,
        ),
        "6n_58m_fp_ctrl": Gate6NConfig(
            base=b58,
            optimizer_mode="polar_normuon",
            use_canon_abcd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=False,
            paretoq_mode="none",
        ),
        "6n_58m_paretoq_2bit": Gate6NConfig(
            base=b58,
            optimizer_mode="polar_normuon",
            use_canon_abcd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=False,
            paretoq_mode="paretoq_2bit",
            paretoq_group_size=64,
        ),
        "6n_58m_paretoq_158bit": Gate6NConfig(
            base=b58,
            optimizer_mode="polar_normuon",
            use_canon_abcd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=False,
            paretoq_mode="paretoq_158bit",
            paretoq_group_size=64,
        ),
    }


def get_gate6n_mqar_configs() -> dict[str, Gate6NConfig]:
    """Exact Gate 3F/5V/6M Zoology MQAR (`d=192, 6L, 6h/2kv, mlp=512, global=(2,5)`) suite."""
    base_mqar = Phase3FConfig(
        vocab_size=MQAR_VOCAB,
        seq_len=256,
        dim=192,
        layers=6,
        heads=6,
        kv_heads=2,
        head_dim=32,
        mlp_hidden=512,
        arch="hybrid_swa_nope",
        global_layers=(2, 5),
        swa_window=64,
        attn_gate_mode="all",
        use_direct_ag=True,
        use_engram=False,
    )
    return {
        "6n_core_v3": Gate6NConfig(
            base=base_mqar,
            optimizer_mode="polar_normuon",
            use_canon_abcd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=384,
            mtp_lambda=0.25,
        ),
        "6n_gdn2_hybrid": Gate6NConfig(
            base=base_mqar,
            optimizer_mode="polar_normuon",
            use_canon_abcd=False,
            use_svformer_kv=True,
            use_soft_mtp=False,
            use_gdn2_local=True,
            gdn2_heads=6,
            gdn2_head_dim=32,
            gdn2_decay_rank=16,
            gdn2_chunk_size=16,
            gdn2_conv_kernel=4,
        ),
    }


def _git_head_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def build_gate6n_prereg() -> dict[str, Any]:
    cfgs = get_gate6n_configs()
    acct_table: dict[str, Any] = {}
    base_act = None
    base_vocab = None
    base_kv8k = None
    core_v3_w4_lin_bytes = None
    core_v3_w4_lin_nomtp_bytes = None

    order = (
        "6m_base_champ_g6",
        "6n_core_v3",
        "6n_gdn2_hybrid",
        "6n_28m_w4_qat",
        "6n_58m_fp_ctrl",
        "6n_58m_paretoq_2bit",
        "6n_58m_paretoq_158bit",
    )
    packed_mode_map = {
        "6m_base_champ_g6": "w4",
        "6n_core_v3": "w4",
        "6n_gdn2_hybrid": "w4",
        "6n_28m_w4_qat": "w4",
        "6n_58m_fp_ctrl": "w4",
        "6n_58m_paretoq_2bit": "paretoq_2bit",
        "6n_58m_paretoq_158bit": "paretoq_158bit",
    }

    for arm in order:
        c = cfgs[arm]
        m = Gate6NLM(c)
        a = compute_gate6n_accounting(c, seq_lens=(512, 2048, 4096, 8192))
        live_kv8k = measure_live_cache_fp16_bytes_6n(m, seq_len=8192)
        assert live_kv8k == a["kv_state_by_T"]["T8192"]["total_fp16_bytes"], (
            f"KV accounting mismatch on {arm}: live={live_kv8k} vs calc={a['kv_state_by_T']['T8192']['total_fp16_bytes']}"
        )
        pw = compute_packed_weight_bytes(m, packed_mode_map[arm])
        act_p = int(m.active_param_count())
        tot_p = int(m.param_count())
        voc_p = int(m.vocab_param_count())

        if arm == "6m_base_champ_g6":
            base_act = act_p
            base_vocab = voc_p
            base_kv8k = live_kv8k
        if arm == "6n_core_v3":
            core_v3_w4_lin_bytes = pw["packed_non_emb_linear_bytes"]
            core_v3_w4_lin_nomtp_bytes = int(round(pw["packed_non_emb_linear_no_mtp_mib"] * 1048576.0))

        rec: dict[str, Any] = {
            "optimizer_mode": c.optimizer_mode,
            "dim": int(c.base.dim),
            "layers": int(c.base.layers),
            "mlp_hidden": int(c.base.mlp_hidden),
            "use_canon_abcd": c.use_canon_abcd,
            "use_svformer_kv": c.use_svformer_kv,
            "use_soft_mtp": c.use_soft_mtp,
            "use_gdn2_local": c.use_gdn2_local,
            "paretoq_mode": c.paretoq_mode,
            "active_params": act_p,
            "active_param_delta_pct_vs_base": round(100.0 * (act_p - base_act) / base_act, 4),
            "total_params": tot_p,
            "vocab_params": voc_p,
            "extra_vocab_params_vs_base": int(voc_p - base_vocab),
            "kv8k_fp16_bytes": int(live_kv8k),
            "kv8k_ratio_vs_base": round(float(live_kv8k) / float(base_kv8k), 6),
            "kv8k_reduction_pct_vs_base": round(100.0 * (base_kv8k - live_kv8k) / float(base_kv8k), 2),
            "packed_weights": pw,
            "kv_state_by_T": a["kv_state_by_T"],
        }
        if core_v3_w4_lin_bytes is not None:
            rec["packed_lin_ratio_vs_core_v3_w4"] = round(pw["packed_non_emb_linear_bytes"] / float(core_v3_w4_lin_bytes), 4)
            rec["packed_lin_ratio_vs_core_v3_w4_nomtp"] = round(
                pw["packed_non_emb_linear_bytes"] / float(core_v3_w4_lin_nomtp_bytes), 4
            )
        acct_table[arm] = rec
        del m

    # Enforce strict pre-reg accounting invariants before locking!
    assert abs(acct_table["6n_gdn2_hybrid"]["active_param_delta_pct_vs_base"]) <= 3.0
    assert acct_table["6n_core_v3"]["extra_vocab_params_vs_base"] == 0
    assert acct_table["6n_core_v3"]["kv8k_reduction_pct_vs_base"] >= 30.0
    assert acct_table["6n_58m_paretoq_2bit"]["packed_lin_ratio_vs_core_v3_w4"] <= 1.05
    assert acct_table["6n_58m_paretoq_2bit"]["packed_lin_ratio_vs_core_v3_w4_nomtp"] <= 1.05
    assert acct_table["6n_58m_paretoq_158bit"]["packed_lin_ratio_vs_core_v3_w4"] <= 0.85

    return {
        "gate": "6N",
        "title": (
            "Phase 6 Gate 6N: Core v3 Grand Composition + Zero-PyTorch ONNX CPU Proof, "
            "Gated DeltaNet-2 (2605.22791) Challenger, Iso-Byte ParetoQ (NeurIPS 2025) 2-Bit/1.58-Bit QAT "
            "& SpinQuant (ICLR 2025) Cayley Orthogonal Rotations"
        ),
        "branch": "phase6-gate6n",
        "base_commit": _git_head_short(),
        "inherited_gate6m_commit": "3650e11",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, 14-core CPU, $0.00 cloud)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "never_touch_main": True,
            "min_free_disk_gib": 85,
            "max_committed_results_mb": 1.5,
            "strict_rfc8259_json": True,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 2026,
        },
        "data_protocol": {
            "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, streaming=True)",
            "tokenizer": "data/wikitext103_8k/tokenizer.json (ByteLevel BPE vocab=8192)",
            "expected_val_sha256": "75d42d1e2342e1de0d39dcf96a7af076a82fb8a821b756c4b81cf58789e77e2e",
            "expected_test_sha256": "332b42b26db00654a628c1d2c67db5024528314e1ea9074385bbba1fea33675c",
            "train_budget_tokens": 40960000,
            "val_tokens": 524288,
            "test_tokens": 524288,
            "n_test_chunks": 1023,
            "seq_len": 512,
            "steps_track1": 2500,
            "steps_track2a_shared_fp": 1500,
            "steps_track2a_branch": 1000,
            "steps_28m_w4_qat_branch_from_2000": 500,
            "micro_bs": 16,
            "grad_accum": 2,
            "effective_bs": 32,
            "seeds": [42, 43],
            "spinquant_calib_seqs": 128,
            "spinquant_adam_steps": 200,
        },
        "gate6m_locked_anchors": {
            "6m_base_champ_g6": {"test_fp32_ppl": 30.447, "test_w4_all_ppl": 31.361, "kv8k_fp16_bytes": 12752896, "cpu_4t_8k_ms": 3.038},
            "6m_canon_abcd": {"test_fp32_ppl": 29.830, "test_w4_all_ppl": 30.682},
            "6m_svformer_kv": {"test_fp32_ppl": 30.004, "test_w4_all_ppl": 30.942, "kv8k_fp16_bytes": 8558592, "cpu_4t_8k_ms": 3.056, "mean_train_sec": 3165.7},
            "6m_soft_mtp": {"test_fp32_ppl": 30.316, "test_w4_all_ppl": 31.254, "spec_accept_pct": 50.51},
        },
        "arms_accounting": acct_table,
        "hypotheses": {
            "H6N.1a_core_v3": (
                "PROMOTE if 6n_core_v3 beats 6m_base_champ_g6 by <= -2.50% FP32 AND <= -2.50% W4-all PPL "
                "(p < 0.01, 10k bootstrap), beats 6m_canon_abcd individually on both FP32 & W4 (p < 0.05), "
                "keeps >= 30% 8K KV reduction (-31.65% total / -33.33% Global), >= 98% 4x MQAR, >= 45% 2-tok "
                "speculative accept, AND in zero-PyTorch ONNX CPU @ 8K (4T) achieves either <= 1.08x 1-token "
                "latency OR >= 1.15x net effective tok/s speedup with lossless 2-token Soft-MTP speculative decoding"
            ),
            "H6N.1b_gdn2_hybrid": (
                "PROMOTE if 6n_gdn2_hybrid (within +-3% active params) beats 6m_svformer_kv by <= -0.80% FP32 "
                "AND <= -0.80% W4 (p < 0.01), achieves >= 95% 4x MQAR, AND runs at <= 1.15x CPU B=1 @ 8K (4T) "
                "latency and <= 1.50x train wall-time; DROP otherwise"
            ),
            "H6N.2a_paretoq_isobyte": (
                "PROMOTE if 6n_58m_paretoq_2bit (or 1.58-bit) strictly beats 6n_28m_w4_qat by <= -2.00% quantized "
                "Test PPL (p < 0.001, matched emb precision) at <= 1.05x packed non-emb linear bytes; CONDITIONAL "
                "if it beats 6n_core_v3 W4-all PTQ by <= -2.00% or beats 6n_28m_w4_qat by -0.50% to -2.00% at "
                "<= 1.05x packed linear bytes; DROP otherwise"
            ),
            "H6N.2b_spinquant_cayley": (
                "PROMOTE if SpinQuant Cayley rotations beat BOTH unrotated PTQ AND RS1 Rudin-Shapiro D*H by "
                "<= -0.30% on W4-all (p < 0.01) OR (<= -1.50% on W4A4 p < 0.01 AND improves on W4-all/W4A8 p < 0.05) "
                "with ||R^T R - I||_F < 1e-5 and exact FP32 invariance < 1e-4; CONDITIONAL if it beats both by "
                "<= -1.50% on W4A4 (p < 0.01) while tying RS1 on W4-all/W4A8; DROP otherwise"
            ),
        },
    }


def lock_gate6n_prereg() -> dict[str, Any]:
    PREREG_PATH.parent.mkdir(parents=True, exist_ok=True)
    prereg = build_gate6n_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  phase6/gate6n_prereg.json\n", encoding="utf-8")
    print(f"[Locked Gate 6N Pre-Reg] {PREREG_PATH} | SHA-256={sha}", flush=True)
    return {"prereg_path": str(PREREG_PATH), "sha256": sha}


if __name__ == "__main__":
    lock_gate6n_prereg()
