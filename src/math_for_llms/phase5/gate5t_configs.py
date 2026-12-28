"""Phase 5 — Gate 5T Model & Experiment Configurations + Pre-Registration Builder.

Covers both Gate 5T tracks on Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, 14-core CPU, `$0.00` cloud):
  - Track 5T.1 (`H5T.1`): Zero-Shortcut Open-Domain Prose `K=4` Span-Write `Forget-Sparse FWEM`
    on frozen `FineWeb-Edu` `28.65M` `champ_g6` with `~10x` expanded training template diversity
    (`112` init, `84` overwrite, `112` query templates; `1,600` train entities), strictly disjoint
    validation split (`100` entities, `12` init / `8` ovw / `12` query templates), `adapter_dropout=0.15`,
    `weight_decay=0.02`, and validation early stopping across `2` seeds (`42, 43`), evaluated on the
    EXACT Gate `5P.1`/`5R.2`/`5S.2` held-out `OpenDomainProseDataset("eval")` benchmark (`400` unseen
    entities, `64` episodes/regime)!
  - Track 5T.2 (`H5T.2`): End-to-End Zero-PyTorch (`assert 'torch' not in sys.modules`) ONNX
    `MatMulNBits` W4A8 (`block_size=32`, symmetric 4-bit) + Pure-NumPy Bit-Packed INT4 HostRAM
    Engram Autoregressive `B=1` KV-Cached CPU Decode Engine at `58.8M` Scale (`5m_lrg_champ_g6`
    vs `5m_lrg_dense`) across `T = 512, 2048, 4096, 8192` (`threads = 4, 6`).
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs
from math_for_llms.phase5.gate5t_prose_data import verify_three_way_disjointness

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5t_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5t_prereg.sha256"

GATE5R2_WT103_28M_REF = {
    "id4_gist_all_em": 36.52,
    "id4_gist_all_f1": 43.16,
    "id4_gist_std_em": 46.48,
    "id4_gist_ovw_em": 26.56,
    "id4_verb_em": 94.92,
    "ood8_gist_all_em": 29.49,
    "ood8_w4_i8_gist_all_em": 27.34,
    "ood8_verb_em": 89.45,
}

GATE5S2_FWEDU_28M_ST1000_REF = {
    "id4_gist_all_em": 32.62,
    "id4_gist_all_f1": 41.02,
    "id4_gist_std_em": 34.38,
    "id4_gist_ovw_em": 30.86,
    "id4_verb_em": 95.70,
    "ood8_gist_all_em": 25.59,
    "ood8_w4_i8_gist_all_em": 24.41,
    "ood8_verb_em": 90.62,
}


def get_gate5t_configs() -> dict[str, Phase3FConfig]:
    """Exact model configurations for Gate 5T tracks."""
    m5_cfgs = get_gate5m_configs()
    return {
        # Track 5T.1: Exact Gate 5S FineWeb-Edu 28.65M champ_g6 backbone (T=512, vocab=8192)
        "5t_fwedu_champ_g6": replace(m5_cfgs["5m_med_champ_g6"], seq_len=512),
        # Track 5T.2: Exact Gate 5M 58.8M vs 58.3M large-tier models for Zero-PyTorch ONNX W4A8 decode
        "5t_lrg_dense": m5_cfgs["5m_lrg_dense"],
        "5t_lrg_champ_g6": m5_cfgs["5m_lrg_champ_g6"],
    }


def build_gate5t_prereg() -> dict[str, Any]:
    """Build exact pre-registration specification for Phase 5 Gate 5T."""
    cfgs = get_gate5t_configs()
    acct_summary: dict[str, Any] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(512, 2048, 4096, 8192))
        d = compute_deployed_bytes_3f(m, a)
        acct_summary[name] = {
            "dim": cfg.dim,
            "layers": cfg.layers,
            "heads": cfg.heads,
            "kv_heads": cfg.kv_heads,
            "head_dim": cfg.head_dim,
            "mlp_hidden": cfg.mlp_hidden,
            "vocab_size": cfg.vocab_size,
            "seq_len": cfg.seq_len,
            "arch": cfg.arch,
            "global_layers": list(cfg.global_layers),
            "swa_window": cfg.swa_window,
            "attn_gate_mode": cfg.attn_gate_mode,
            "use_direct_ag": cfg.use_direct_ag,
            "use_engram": cfg.use_engram,
            "engram_layers": list(cfg.engram_layers),
            "engram_num_rows": cfg.engram_num_rows,
            "engram_table_dim": cfg.engram_table_dim,
            "active_params": int(m.active_param_count()),
            "total_params": int(m.param_count()),
            "deployed_w4_ram4_mib": round(float(d["total_w4_ram4_mib"]), 3),
            "kv_state_fp16_kib_by_T": {
                k: round(float(v["total_state_fp16_kib"]), 3)
                for k, v in a["state_by_T"].items()
            },
        }

    disjoint_info = verify_three_way_disjointness()
    lrg_kv8k_ratio = round(
        acct_summary["5t_lrg_dense"]["kv_state_fp16_kib_by_T"]["8192"]
        / acct_summary["5t_lrg_champ_g6"]["kv_state_fp16_kib_by_T"]["8192"],
        4,
    )

    return {
        "gate": "5T",
        "title": (
            "Phase 5 Gate 5T: Zero-Shortcut Open-Domain FWEM 10x Template Diversity + Dropout/Early-Stop Fix "
            "and 58.8M Zero-PyTorch ONNX W4A8 + NumPy INT4 Engram CPU Edge Decode Proof"
        ),
        "branch": "phase5-gate5t",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified memory, 14-core CPU, $0.00 cloud spend)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "max_committed_results_mb": 5.0,
            "delete_all_temp_bin_pt_onnx_after_audit": True,
        },
        "model_accounting": acct_summary,
        "track_5t1": {
            "hypothesis": "H5T.1",
            "description": (
                "Re-train frozen 28.65M FineWeb-Edu champ_g6 (40.96M tok, 2,500 st, s42; verify test_ppl ~ 30.00), "
                "expand ONLY training template pool ~10x with strictly disjoint validation split, train 2 seeds "
                "(42, 43) of MultiSlotSpanFWEM5T(k_slots=4, adapter_dropout=0.15, weight_decay=0.02) for 1,500 steps "
                "with periodic disjoint-val checkpointing every 100 steps (best_val_step selected strictly on val; "
                "fixed step=1000 also logged transparently), and evaluate on the EXACT Gate 5P.1/5R.2/5S.2 "
                "OpenDomainProseDataset('eval') held-out benchmark (400 unseen entities, 64 episodes/regime)."
            ),
            "backbone_training": {
                "arm": "5t_fwedu_champ_g6",
                "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
                "tokenizer": "data/wikitext103_8k/tokenizer.json (vocab=8192)",
                "train_tokens": 40960000,
                "steps": 2500,
                "effective_batch_size": 32,
                "micro_batch_size": 16,
                "grad_accum": 2,
                "seq_len": 512,
                "seed": 42,
                "expected_test_ppl_approx": 30.00,
            },
            "dataset_disjointness_audit": disjoint_info,
            "fwem_training": {
                "k_slots": 4,
                "seeds": [42, 43],
                "max_steps": 1500,
                "fixed_ref_step": 1000,
                "val_every_steps": 100,
                "val_episodes": 32,
                "val_eval_seed": 77001,
                "val_selection_rule": "Strictly highest disjoint-val ID4 Gist All EM, tie-broken by val ID4 Gist All F1 (NEVER touching held-out eval split!)",
                "batch_size": 8,
                "lr": 1.0e-3,
                "adapter_dropout": 0.15,
                "weight_decay": 0.02,
                "eval_episodes_per_regime": 64,
                "eval_id4_seed": 91001,
                "eval_ood8_seed": 92001,
            },
            "zero_shortcut_invariants": {
                "special_trigger_tokens": 0,
                "pure_h_t_read_gate_in_features": 512,
                "has_hit_m2": False,
                "has_m_tok_res": False,
                "has_v_res": False,
                "has_rel_q_code_tokens": False,
                "lm_mem_off_max_diff": 0.0,
                "fwem_int8_bytes": 396288,
                "verbatim_bytes": 5120,
                "max_wy_parity_diff": 1.0e-5,
                "max_slot_orth_err": 1.0e-5,
            },
            "references": {
                "gate5r2_wt103_28m_4slot": GATE5R2_WT103_28M_REF,
                "gate5s2_fwedu_28m_4slot_st1000": GATE5S2_FWEDU_28M_ST1000_REF,
            },
            "pass_criteria": {
                "id4_gist_all_em_min_pct": 46.5,
                "id4_gist_all_em_stretch_pct": 55.0,
                "ood8_gist_all_em_min_pct": 35.5,
                "ood8_gist_all_em_stretch_pct": 42.0,
                "id4_verb_em_min_pct": 94.0,
                "ood8_verb_em_min_pct": 88.0,
                "lm_mem_off_diff_exact": 0.0,
                "wy_parity_max_diff": 1.0e-5,
                "slot_orth_max_err": 1.0e-5,
            },
        },
        "track_5t2": {
            "hypothesis": "H5T.2",
            "description": (
                "Export folded 58.81M 5m_lrg_champ_g6 (2:1 SWA64-RoPE + Global-NoPE + all-layer g6 + folded "
                "direct_ag + external pure-NumPy bit-packed INT4 HostRAM Engram 131k x 32) and matched 58.34M "
                "5m_lrg_dense (Full-RoPE) to real autoregressive KV-cached ONNX MatMulNBits W4A8 (block_size=32, "
                "symmetric 4-bit, accuracy_level=4), verify autoregressive token-by-token parity vs PyTorch W4A8 "
                "reference and 0.0 causal leak, and benchmark strict zero-PyTorch ('torch' not in sys.modules) "
                "CPUExecutionProvider B=1 autoregressive decode at T=512, 2048, 4096, 8192 (threads=4 and 6)."
            ),
            "models": ["5t_lrg_champ_g6", "5t_lrg_dense"],
            "weight_quant": {
                "op": "com.microsoft::MatMulNBits",
                "bits": 4,
                "symmetric": True,
                "block_size": 32,
                "accuracy_level": 4,
                "engram_format": "Pure-NumPy bit-packed INT4 + FP16 per-row scales (18.000 MiB for 1,048,576 x 32)",
            },
            "parity_protocol": {
                "init_seed": 42,
                "perturb_seed": 514159,
                "prefill_tokens": 16,
                "decode_tokens": 16,
                "total_tokens_verified": 32,
                "max_abs_logit_diff_vs_pytorch_w4a8_max": 1.0e-2,
                "causal_leak_exact": 0.0,
            },
            "benchmark_protocol": {
                "provider": "CPUExecutionProvider",
                "zero_pytorch_guard": "assert 'torch' not in sys.modules",
                "batch_size": 1,
                "context_lengths": [512, 2048, 4096, 8192],
                "threads_list": [4, 6],
                "warmup_tokens": 8,
                "timed_decode_tokens": 64,
                "repeats": 3,
                "expected_8k_kv_ratio_dense_over_champ": lrg_kv8k_ratio,
            },
            "pass_criteria": {
                "max_logit_diff_lt": 1.0e-2,
                "causal_leak_exact": 0.0,
                "kv_8k_ratio_min": 2.90,
                "cpu_b1_t8192_speedup_min": 1.25,
                "zero_pytorch_verified": True,
            },
        },
    }


def write_and_lock_gate5t_prereg() -> dict[str, Any]:
    prereg = build_gate5t_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  phase5/gate5t_prereg.json\n", encoding="utf-8")
    print(f"Locked {PREREG_PATH} | SHA-256: {sha}", flush=True)
    return prereg


if __name__ == "__main__":
    write_and_lock_gate5t_prereg()
