"""Phase 6 — Gate 6P Configurations & Pre-Registration Lock.

Locks `phase6/gate6p_prereg.json` and `phase6/gate6p_prereg.sha256` strictly BEFORE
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
from math_for_llms.phase6.gate6n_models import compute_packed_weight_bytes
from math_for_llms.phase6.gate6p_models import (
    Gate6PConfig,
    Gate6PLM,
    compute_gate6p_accounting,
    measure_live_cache_fp16_bytes_6p,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase6" / "gate6p_prereg.json"
PREREG_SHA_PATH = ROOT / "phase6" / "gate6p_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase6_gate6p"
GATE6N_OUT_DIR = ROOT / "results" / "phase6_gate6n"
GATE6M_OUT_DIR = ROOT / "results" / "phase6_gate6m"

TRACK1_ARMS: tuple[str, ...] = (
    "6p_core_v4_gdn2",
    "6p_mhc_core_v3",
)

MQAR_ARMS_6P: tuple[str, ...] = (
    "6p_core_v4_gdn2",
    "6p_mhc_core_v3",
)


def _base_28m_cfg() -> Phase3FConfig:
    return replace(get_gate5m_configs()["5m_med_champ_g6"], seq_len=512)


def get_gate6p_configs() -> dict[str, Gate6PConfig]:
    b28 = _base_28m_cfg()
    return {
        # Locked Gate 6N Core v3 anchor (for exact accounting & CPU reference)
        "6n_core_v3": Gate6PConfig(
            base=b28,
            optimizer_mode="polar_normuon",
            use_canon_global_abcd=True,
            use_canon_local_ab=True,
            use_canon_local_cd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=1024,
            mtp_lambda=0.25,
            use_gdn2_local=False,
            use_mhc=False,
        ),
        # Track 6P.1 Arm 1: Core v4 Grand Composition
        # 5 Local GDN-2 layers (+ Canon-C/D, NO double QKV conv!) + 3 Global SVFormer-KV (+ Canon-A/B/C/D) + Soft-MTP + Polar+NorMuon
        "6p_core_v4_gdn2": Gate6PConfig(
            base=b28,
            optimizer_mode="polar_normuon",
            use_canon_global_abcd=True,
            use_canon_local_ab=False,
            use_canon_local_cd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=1024,
            mtp_lambda=0.25,
            use_gdn2_local=True,
            gdn2_heads=6,
            gdn2_head_dim=64,
            gdn2_decay_rank=32,
            gdn2_chunk_size=16,
            gdn2_conv_kernel=4,
            use_mhc=False,
        ),
        # Track 6P.1 Arm 2: Clean-room DeepSeek mHC (n=4 streams + 20-iter Sinkhorn-Knopp) on 6n_core_v3
        "6p_mhc_core_v3": Gate6PConfig(
            base=b28,
            optimizer_mode="polar_normuon",
            use_canon_global_abcd=True,
            use_canon_local_ab=True,
            use_canon_local_cd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=1024,
            mtp_lambda=0.25,
            use_gdn2_local=False,
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=20,
            mhc_dyn_rank=8,
        ),
    }


def get_gate6p_mqar_configs() -> dict[str, Gate6PConfig]:
    """Exact Gate 3F/5V/6M/6N Zoology MQAR (`d=192, 6L, 6h/2kv, mlp=512, global=(2,5)`) suite."""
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
        "6p_core_v4_gdn2": Gate6PConfig(
            base=base_mqar,
            optimizer_mode="polar_normuon",
            use_canon_global_abcd=True,
            use_canon_local_ab=False,
            use_canon_local_cd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=384,
            mtp_lambda=0.25,
            use_gdn2_local=True,
            gdn2_heads=6,
            gdn2_head_dim=32,
            gdn2_decay_rank=16,
            gdn2_chunk_size=16,
            gdn2_conv_kernel=4,
            use_mhc=False,
        ),
        "6p_mhc_core_v3": Gate6PConfig(
            base=base_mqar,
            optimizer_mode="polar_normuon",
            use_canon_global_abcd=True,
            use_canon_local_ab=True,
            use_canon_local_cd=True,
            canon_kernel=4,
            use_svformer_kv=True,
            use_soft_mtp=True,
            mtp_hidden=384,
            mtp_lambda=0.25,
            use_gdn2_local=False,
            use_mhc=True,
            mhc_streams=4,
            mhc_sinkhorn_iters=20,
            mhc_dyn_rank=8,
        ),
    }


def _git_head_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def build_gate6p_prereg() -> dict[str, Any]:
    cfgs = get_gate6p_configs()
    acct_table: dict[str, Any] = {}
    base_kv8k = 12752896
    v3_act = None
    v3_vocab = None
    v3_kv8k = None

    for arm in ("6n_core_v3", "6p_core_v4_gdn2", "6p_mhc_core_v3"):
        c = cfgs[arm]
        m = Gate6PLM(c)
        a = compute_gate6p_accounting(c, seq_lens=(512, 2048, 4096, 8192))
        live_kv8k = measure_live_cache_fp16_bytes_6p(m, seq_len=8192)
        assert live_kv8k == a["kv_state_by_T"]["T8192"]["total_fp16_bytes"], (
            f"KV accounting mismatch on {arm}: live={live_kv8k} vs calc={a['kv_state_by_T']['T8192']['total_fp16_bytes']}"
        )
        pw = compute_packed_weight_bytes(m, "w4")  # type: ignore[arg-type]
        act_p = int(m.active_param_count())
        tot_p = int(m.param_count())
        voc_p = int(m.vocab_param_count())
        if arm == "6n_core_v3":
            v3_act = act_p
            v3_vocab = voc_p
            v3_kv8k = live_kv8k

        acct_table[arm] = {
            "optimizer_mode": c.optimizer_mode,
            "dim": int(c.base.dim),
            "layers": int(c.base.layers),
            "mlp_hidden": int(c.base.mlp_hidden),
            "use_gdn2_local": c.use_gdn2_local,
            "use_canon_global_abcd": c.use_canon_global_abcd,
            "use_canon_local_ab": c.use_canon_local_ab,
            "use_canon_local_cd": c.use_canon_local_cd,
            "use_svformer_kv": c.use_svformer_kv,
            "use_soft_mtp": c.use_soft_mtp,
            "use_mhc": c.use_mhc,
            "mhc_streams": c.mhc_streams if c.use_mhc else 1,
            "active_params": act_p,
            "active_param_delta_pct_vs_core_v3": round(100.0 * (act_p - v3_act) / v3_act, 4),
            "total_params": tot_p,
            "vocab_params": voc_p,
            "extra_vocab_params_vs_core_v3": int(voc_p - v3_vocab),
            "kv8k_fp16_bytes": int(live_kv8k),
            "kv8k_delta_bytes_vs_core_v3": int(live_kv8k - v3_kv8k),
            "kv8k_reduction_pct_vs_6m_base": round(100.0 * (base_kv8k - live_kv8k) / float(base_kv8k), 2),
            "packed_weights_w4": pw,
            "kv_state_by_T": a["kv_state_by_T"],
        }
        del m

    # Enforce strict pre-reg accounting invariants before locking!
    assert acct_table["6p_core_v4_gdn2"]["extra_vocab_params_vs_core_v3"] == 0
    assert acct_table["6p_mhc_core_v3"]["extra_vocab_params_vs_core_v3"] == 0
    assert acct_table["6p_mhc_core_v3"]["kv8k_delta_bytes_vs_core_v3"] == 0
    assert acct_table["6p_mhc_core_v3"]["active_param_delta_pct_vs_core_v3"] <= 2.0

    return {
        "gate": "6P",
        "title": (
            "Phase 6 Gate 6P: Core v4 Grand Composition (Gated DeltaNet-2 + Canon + SVFormer-KV + Soft-MTP + ONNX CPU Proof), "
            "DeepSeek mHC Sinkhorn Hyper-Connections, LLM-Domain RFF-BetaEdit + Rayleigh Gate, "
            "& 100M Full-Duplex Voice-to-Voice CPU Feasibility Pilot"
        ),
        "branch": "phase6-gate6p",
        "base_commit": _git_head_short(),
        "inherited_gate6n_commit": "927bc30",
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
            "micro_bs": 16,
            "grad_accum": 2,
            "effective_bs": 32,
            "seeds": [42, 43],
        },
        "gate6n_locked_anchors": {
            "6n_core_v3": {
                "test_fp32_ppl": 29.306,
                "test_w4_all_ppl": 30.186,
                "t2048_ppl": 28.455,
                "t2048_tail_ppl": 28.695,
                "mqar_4x_acc_pct": 99.81,
                "soft_mtp_accept_pct": 52.69,
                "kv8k_fp16_bytes": 8716800,
                "pytorch_cpu_4t_8k_ms": 3.675,
                "onnx_cpu_4t_8k_1tok_ms": 1.568,
                "onnx_cpu_4t_8k_1tok_tok_s": 637.57,
                "onnx_cpu_1t_8k_1tok_ms": 2.699,
                "onnx_cpu_1t_8k_1tok_tok_s": 370.56,
                "onnx_cpu_1t_8k_spec2_tok_s": 392.33,
            },
            "6n_gdn2_hybrid": {
                "test_fp32_ppl": 29.506,
                "test_w4_all_ppl": 30.533,
                "t2048_ppl": 27.660,
                "t2048_tail_ppl": 27.395,
                "mqar_4x_acc_pct": 100.00,
                "kv8k_fp16_bytes": 8675072,
                "pytorch_cpu_4t_8k_ms": 3.383,
            },
        },
        "arms_accounting": acct_table,
        "track2_rff_betaedit_protocol": {
            "target_checkpoint": "6p_core_v4_gdn2 s42",
            "n_edits_total": 100,
            "n_knowledge_edits": 50,
            "n_json_tool_edits": 50,
            "paraphrases_per_edit": 2,
            "null_space_train_chunks": 256,
            "rff_dim": 512,
            "lora_rank": 8,
            "lora_target_trigger_pct": 95.0,
        },
        "track3_voice_duplex_protocol": {
            "frame_ms": 40.0,
            "sample_rate_hz": 16000,
            "target_active_params": 100000000,
            "turn_taking_target_ms": 200.0,
            "engram_bpw": 2.50,
            "fwem_k_banks": 4,
            "durations_frames": {"1min": 1500, "5min": 7500, "15min": 22500},
            "threads": [1, 4],
        },
        "hypotheses": {
            "H6P.1a_core_v4_gdn2": (
                "PROMOTE if 6p_core_v4_gdn2 beats 6n_core_v3 (29.306 FP32 / 30.186 W4 / 28.455 4x T=2048) "
                "by <= -0.75% FP32 AND <= -0.50% W4-all AND <= -2.50% 4x T=2048 (p < 0.001, 10k bootstrap), "
                "maintains >= 99% 4x MQAR, >= 48% 2-tok Soft-MTP acceptance, and runs at <= 1.15x zero-PyTorch "
                "ONNX 4T CPU @ 8K latency vs 6n_core_v3 (1.568 ms/tok); CONDITIONAL if it wins strongly on "
                "4x T=2048 (<= -2.50%) and FP32 (<= -0.75%) with minor W4 or CPU latency tradeoff; DROP otherwise"
            ),
            "H6P.1b_mhc_core_v3": (
                "PROMOTE if 6p_mhc_core_v3 beats 6n_core_v3 (29.306 FP32 / 30.186 W4) by <= -1.00% FP32 "
                "AND <= -1.00% W4-all (p < 0.001), preserves >= 98% 4x MQAR, and runs at <= 1.12x 4T CPU "
                "B=1 @ 8K latency vs 6n_core_v3 (3.675 ms/tok PyTorch CPU); CONDITIONAL if it wins <= -1.00% "
                "FP32 & W4 but exceeds 1.12x CPU latency; DROP otherwise"
            ),
            "H6P.2_rff_betaedit_llm": (
                "PROMOTE if RFF-BetaEdit + Rayleigh Gate solves in < 500 ms, achieves >= 85% exact trigger "
                "efficacy AND >= 50% unseen paraphrase generalization, keeps untouched FineWeb-Edu Test PPL "
                "drift <= +0.05 PPL (beating Gradient LoRA on drift at matched efficacy), AND preserves "
                "efficacy under W4-all (<= 5 pp drop); CONDITIONAL if exact trigger efficacy >= 85% & drift "
                "<= +0.05 PPL (< 500 ms) while paraphrase generalization is < 50%; DROP otherwise"
            ),
            "H6P.3_voice_duplex_100m": (
                "FEASIBLE if 100M Core v4 Full-Duplex ONNX W4A8 achieves 0.0 causal future-frame leak, "
                "beats 40 ms/frame real-time deadline (RTFx > 1.0x) and < 200 ms turn-taking target across "
                "15 min (22,500 frames) on M4 Pro CPU (4T), and beats matched 100M Dense Full-RoPE on both "
                "15-min latency and KV/State RAM"
            ),
        },
    }


def lock_gate6p_prereg() -> dict[str, Any]:
    PREREG_PATH.parent.mkdir(parents=True, exist_ok=True)
    prereg = build_gate6p_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  phase6/gate6p_prereg.json\n", encoding="utf-8")
    print(f"[Locked Gate 6P Pre-Reg] {PREREG_PATH} | SHA-256={sha}", flush=True)
    return {"prereg_path": str(PREREG_PATH), "sha256": sha}


if __name__ == "__main__":
    lock_gate6p_prereg()
