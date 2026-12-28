"""Phase 5 — Gate 5R Model & Experiment Configurations + Pre-Registration Builder.

Covers both Gate 5R tracks on Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `$0.00` cloud):
  - Track 5R.1: Spoken-Domain `WiSE-FT` Adaptation of `5p_ptbr_15m_100mtok` (`11.35 MiB`
    Zero-PyTorch ONNX `MatMulNBits` W4A8 + NumPy INT4 Engram bundle).
  - Track 5R.2: Multi-Slot Span-Write Open-Domain Prose `Forget-Sparse FWEM` (`K_slots=4` vs
    `K_slots=1`, exact `0.3779 MiB` INT8 store + `5.000 KiB` learned-key Verbatim store,
    ZERO shortcuts) on BOTH frozen `12.8M` `5a_champ_g6` AND frozen `28.6M` `5m_med_champ_g6`.
"""

from __future__ import annotations

import hashlib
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
from math_for_llms.phase5.gate5p_configs import get_gate5p_configs

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5r_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5r_prereg.sha256"

SOURCE_V3_CKPT_REL = "results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt"
SOURCE_V3_CKPT_SHA256 = "904f4ce67a8715e9b32d37ea5ef11fe44a59be0e56307988005fd995d78a8aba"
NBEST_BUNDLE_SHA256 = "54e1ab540d55ab3d6b63811fcc5edb3e7072fa1b05f4e427c23e7e96d9fbfb7a"
V3_ONNX_REF_WER_4MEAN_PCT = 9.447


def get_gate5r_configs() -> dict[str, Phase3FConfig]:
    """Exact model configurations for Gate 5R tracks."""
    p5_cfgs = get_gate5p_configs()
    m5_cfgs = get_gate5m_configs()
    return {
        # Track 5R.1: Exact iso-size `5p_ptbr_15m_100mtok` (13.42M active, 11.35 MiB ONNX W4A8+INT4)
        "5r_ptbr_15m_wise": p5_cfgs["5p_ptbr_15m_100mtok"],
        # Track 5R.2 Backbones: Frozen 12.8M `5a_champ_g6` and Frozen 28.6M `5m_med_champ_g6`
        "5r_backbone_12m_champ_g6": p5_cfgs["5p_backbone_5a_g6"],
        "5r_backbone_28m_champ_g6": m5_cfgs["5m_med_champ_g6"],
    }


def build_gate5r_prereg() -> dict[str, Any]:
    """Build exact pre-registration specification for Phase 5 Gate 5R."""
    cfgs = get_gate5r_configs()
    acct_summary: dict[str, Any] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
        d = compute_deployed_bytes_3f(m, a)
        acct_summary[name] = {
            "dim": cfg.dim,
            "layers": cfg.layers,
            "heads": cfg.heads,
            "kv_heads": cfg.kv_heads,
            "mlp_hidden": cfg.mlp_hidden,
            "vocab_size": cfg.vocab_size,
            "global_layers": list(cfg.global_layers),
            "engram_layers": list(cfg.engram_layers),
            "engram_num_rows": cfg.engram_num_rows,
            "engram_table_dim": cfg.engram_table_dim,
            "active_params": int(m.active_param_count()),
            "total_params": int(m.param_count()),
            "deployed_w4_ram4_mib": round(float(d["total_w4_ram4_mib"]), 3),
        }

    return {
        "gate": "5R",
        "title": (
            "Phase 5 Gate 5R: Spoken-Domain WiSE-FT Adaptation of 5p_ptbr_15m_100mtok "
            "(11.35 MiB Zero-PyTorch ONNX Rescorer) and Multi-Slot Span-Write (K=4 vs K=1) "
            "Open-Domain Prose Forget-Sparse FWEM on Frozen 12.8M and 28.6M champ_g6"
        ),
        "branch": "phase5-gate5r",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified memory, $0.00 cloud spend)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "hf_datasets_streaming_only": True,
            "max_disk_during_run_mb": 400,
            "max_disk_after_cleanup_mb": 30,
            "min_free_disk_gib": 90,
        },
        "model_accounting": acct_summary,
        "track_5r1": {
            "description": (
                "Spoken/conversational PT-BR continued pretraining + WiSE-FT weight-space "
                "interpolation (lambda in {0.0, 0.25, 0.50, 0.75, 1.0}) starting from "
                "5p_ptbr_15m_100mtok, followed by Gate 3G zero-byte rel_fkl PTQ and real "
                "zero-PyTorch ONNX MatMulNBits W4A8 + NumPy INT4 Engram export (<= 11.4 MiB)"
            ),
            "source_checkpoint": SOURCE_V3_CKPT_REL,
            "source_checkpoint_sha256": SOURCE_V3_CKPT_SHA256,
            "baseline_onnx_report": "results/phase5_gate5q/onnx_rescorer_report.json",
            "baseline_onnx_scores_gz": "results/phase5_gate5q/nbest_scores_onnx_v3_w4a8.json.gz",
            "baseline_onnx_4mean_wer_pct": V3_ONNX_REF_WER_4MEAN_PCT,
            "spoken_corpus_streaming": {
                "huggingfacefw_fineweb2_por_latn_spoken_filtered_odc_by_1": 0.85,
                "helsinki_nlp_europarl_en_pt_short_spoken_cc0": 0.15,
                "target_train_tokens": 14000000,
                "target_val_sentences": 1500,
                "sentence_word_len_range": [4, 24],
                "ptbr_spoken_filter": (
                    "Truecase PT-BR utterances with >=1 spoken/conversational cue "
                    "(first/second-person pronouns, spoken verbs/contractions, dialogue markers, "
                    "or question/exclamation turns), rejecting encyclopedic/boilerplate/URL/PT-PT markers"
                ),
                "general_calib_stream_tokens": 2000000,
            },
            "anti_leakage_guard": {
                "source": "https://raw.githubusercontent.com/marcelolx/bemtevi/main/phase4/heldout_dedup_texts.json",
                "heldout_texts": 793,
                "policy": "Zero exact normalized sentence AND zero normalized word 7-gram overlap post-tokenization on train, val, and rel_fkl calibration streams",
            },
            "continued_pretraining": {
                "seed": 45,
                "steps": 1500,
                "batch_size": 32,
                "grad_accum": 1,
                "seq_len": 256,
                "tokens": 12288000,
                "optimizer": "Muon(lr=0.005, wd=0.05) + AdamW(lr=6e-4, betas=(0.9, 0.95), wd=0.05) + SparseAdam(lr=6e-4, wd=0.0)",
                "lr_schedule": "5% linear warmup + cosine decay to 0.05x",
            },
            "wise_ft_lambdas": [0.0, 0.25, 0.50, 0.75, 1.0],
            "selection_rule": (
                "Strictly select lambda* and rescoring weights (w_neural, w_ilm, len_bonus; w_4gram=0 for pure-neural) "
                "on val_clean + val_spk ONLY (lowest val_mean_norm_wer, tie-broken by val_mean_tc_wer then spoken_val_ppl; "
                "NEVER peek at blind test splits!). If lambda* == 0.0 on val_clean + val_spk, also report best lambda > 0 "
                "(lambda_pos*) as diagnostic while keeping lambda* as primary."
            ),
            "rel_fkl_ptq": {
                "unique_train_tokens": 409600,
                "steps": 200,
                "batch_size": 8,
                "seq_len": 256,
                "seed": 202658,
                "extra_deployed_bytes": 0,
            },
            "onnx_size_budgets": {
                "engram_int4_max_mib": 4.5,
                "total_bundle_max_mib": 11.4,
            },
            "nbest_bundle_sha256": NBEST_BUNDLE_SHA256,
            "tune_splits_only": ["val_clean", "val_spk"],
            "blind_test_splits": ["fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk"],
            "total_blind_clips": 2418,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 2026,
            "single_model_tuning_grid": {
                "w_neural": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
                "w_4gram": [0.0, 0.03, 0.06, 0.09, 0.12, 0.15],
                "w_ilm": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
                "len_bonus": [-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15],
            },
            "promote_criterion": (
                "Zero-PyTorch ONNX W4A8 + NumPy INT4 Engram bundle (<= 11.4 MiB) of winning lambda* "
                "beats 5p_ptbr_15m_100mtok ONNX (9.447%) on blind 2,418-clip 4-split macro WER with "
                "10,000-resample paired cluster bootstrap p < 0.05"
            ),
            "promote_onnx_bundle_dir": "results/phase5_gate5r/onnx_rescorer_v3_wise",
        },
        "track_5r2": {
            "description": (
                "Multi-Slot Span-Write Open-Domain Prose Forget-Sparse FWEM (K_slots=4 learned "
                "orthogonalized span-slot writes vs K_slots=1 pooled write, exact 0.3779 MiB INT8 store "
                "+ 5.000 KiB learned-key Verbatim store, exact batched WY unit-lower-triangular delta rule) "
                "on frozen 12.8M 5a_champ_g6 AND frozen 28.6M 5m_med_champ_g6"
            ),
            "benchmark": "Gate 5P.1 OpenDomainProseDataset (WikiText-103 BPE vocab=8192, 0 special tokens, 0 entity/word/query-template/fact-template overlap, real WT103 train.bin/val.bin distractors)",
            "zero_shortcut_invariants": {
                "special_trigger_tokens": 0,
                "has_hit_m2": False,
                "has_m_tok_res": False,
                "has_v_res": False,
                "has_rel_q_code_tokens": False,
                "lm_mem_off_max_diff": 0.0,
                "wy_vs_sequential_max_diff_tol": 1e-5,
            },
            "store_budgets": {
                "fwem_int8_bytes": 396288,
                "fwem_int8_mib": 0.3779,
                "verbatim_bytes": 5120,
                "verbatim_kib": 5.0,
            },
            "backbones": {
                "12m_5a_champ_g6": {
                    "train_steps": 1500,
                    "seed": 42,
                    "tokens": 12288000,
                    "frozen_during_fwem": True,
                },
                "28m_5m_med_champ_g6": {
                    "train_steps": 1500,
                    "seed": 42,
                    "tokens": 12288000,
                    "frozen_during_fwem": True,
                },
            },
            "arms_per_backbone": ["1slot_span_fwem", "4slot_span_fwem"],
            "seeds": [42, 43],
            "fwem_train_steps": 1000,
            "fwem_batch_size": 8,
            "fwem_lr": 1.5e-3,
            "eval_episodes_per_regime": 64,
            "eval_regimes": [
                "id4_on_i8",
                "id4_off",
                "id4_deranged_i8",
                "id4_gate0",
                "id4_no_xattn",
                "id4_no_verb_i8",
                "id4_w4_i8",
                "ood8_on_i8",
                "ood8_w4_i8",
            ],
        },
        "hypotheses": [
            {
                "id": "H5R.1",
                "track": "5R.1",
                "desc": (
                    "Spoken-domain continued pretraining + WiSE-FT weight-space interpolation of "
                    "5p_ptbr_15m_100mtok (with val-only lambda* and rescoring weight selection, "
                    "zero-byte rel_fkl PTQ, and <=11.4 MiB zero-PyTorch ONNX W4A8 + NumPy INT4 Engram "
                    "export) reduces blind 2,418-clip 4-split macro WER below 9.447% (especially on "
                    "colloquial cv_test_spk) at ZERO extra bytes or latency"
                ),
            },
            {
                "id": "H5R.2",
                "track": "5R.2",
                "desc": (
                    "Replacing 1-slot pooled writes with K_slots=4 learned orthogonalized span-slot "
                    "writes via exact batched WY delta updates (same 0.3779 MiB INT8 store, <1e-5 WY "
                    "parity, zero shortcuts) substantially lifts open-domain unseen-entity multi-token "
                    "Gist EM/F1 and Cross-Chunk Overwrite EM (and cuts stale rate) on BOTH frozen "
                    "12.8M 5a_champ_g6 and frozen 28.6M 5m_med_champ_g6, with 28.6M further improving "
                    "open-domain generalization and holding under W4-all + INT8 FWEM"
                ),
            },
        ],
    }


def write_and_lock_prereg() -> tuple[dict[str, Any], str]:
    prereg = build_gate5r_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  gate5r_prereg.json\n", encoding="utf-8")
    return prereg, sha


if __name__ == "__main__":
    _, sha = write_and_lock_prereg()
    print(f"Wrote {PREREG_PATH} (SHA-256: {sha})")
