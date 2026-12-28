"""Phase 5 — Gate 5S Model & Experiment Configurations + Pre-Registration Builder.

Covers both Gate 5S tracks on Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `$0.00` cloud):
  - Track 5S.1: Zero-Byte MBR Decoding + Discriminative MWER Fine-Tuning of `5p_ptbr_15m_100mtok`
    (`11.35 MiB` Zero-PyTorch ONNX `MatMulNBits` W4A8 + Pure-NumPy INT4 Engram bundle) on real
    leak-free `bemtevi v2` `K=8` N-best speech decodes (`google/fleurs` `pt_br/train` +
    `ylacombe/cml-tts` `portuguese/train`, clean + synthetic noise aug) + tiny `<= 12`-feature
    L2-regularized N-best linear reranker diagnostic.
  - Track 5S.2: Modern Diverse Web Pretraining (`HuggingFaceFW/fineweb-edu` `sample-10BT`,
    `40.96M` train tok) `28.6M` Iso-FLOP Bake-Off (`5s_fwedu_champ_g6` vs `5s_fwedu_dense`,
    `T=512 -> 4x T=2048` extrapolation + unseen 2-gram OOD slice) + Zero-Shortcut Open-Domain
    Multi-Token Prose `K=4` Span-Write `Forget-Sparse FWEM` (`0.3779 MiB` INT8 + `5.000 KiB`
    Verbatim, `2` seeds `42, 43`) on frozen `5s_fwedu_champ_g6`.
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
from math_for_llms.phase5.gate5p_configs import get_gate5p_configs

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5s_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5s_prereg.sha256"

SOURCE_V3_CKPT_REL = "results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt"
SOURCE_V3_CKPT_SHA256 = "904f4ce67a8715e9b32d37ea5ef11fe44a59be0e56307988005fd995d78a8aba"
NBEST_BUNDLE_SHA256 = "54e1ab540d55ab3d6b63811fcc5edb3e7072fa1b05f4e427c23e7e96d9fbfb7a"
V3_ONNX_REF_WER_4MEAN_PCT = 9.447
GATE5R2_28M_4SLOT_REF = {
    "id4_gist_all_em": 36.52,
    "id4_gist_std_em": 46.48,
    "id4_verb_em": 94.92,
    "ood8_gist_all_em": 29.49,
    "ood8_w4_i8_gist_all_em": 27.34,
    "ood8_verb_em": 89.45,
}


def get_gate5s_configs() -> dict[str, Phase3FConfig]:
    """Exact model configurations for Gate 5S tracks."""
    p5_cfgs = get_gate5p_configs()
    m5_cfgs = get_gate5m_configs()
    return {
        # Track 5S.1: Exact iso-size `5p_ptbr_15m_100mtok` (13.42M active, 11.35 MiB ONNX W4A8+INT4)
        "5s_ptbr_15m_mwer": p5_cfgs["5p_ptbr_15m_100mtok"],
        # Track 5S.2: Exact Gate 5M/5R 28.6M-tier architecture at T=512 (vocab=8192 for exact 28.65M
        # active params and apples-to-apples OpenDomainProseDataset head-to-head vs Gate 5R.2!)
        "5s_fwedu_dense": replace(m5_cfgs["5m_med_dense"], seq_len=512),
        "5s_fwedu_champ_g6": replace(m5_cfgs["5m_med_champ_g6"], seq_len=512),
    }


def build_gate5s_prereg() -> dict[str, Any]:
    """Build exact pre-registration specification for Phase 5 Gate 5S."""
    cfgs = get_gate5s_configs()
    acct_summary: dict[str, Any] = {}
    macs_map: dict[str, dict[str, Any]] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(512, 1024, 2048, 4096))
        d = compute_deployed_bytes_3f(m, a)
        macs_map[name] = a
        acct_summary[name] = {
            "dim": cfg.dim,
            "layers": cfg.layers,
            "heads": cfg.heads,
            "kv_heads": cfg.kv_heads,
            "mlp_hidden": cfg.mlp_hidden,
            "vocab_size": cfg.vocab_size,
            "seq_len": cfg.seq_len,
            "global_layers": list(cfg.global_layers),
            "engram_layers": list(cfg.engram_layers),
            "engram_num_rows": cfg.engram_num_rows,
            "engram_table_dim": cfg.engram_table_dim,
            "active_params": int(m.active_param_count()),
            "total_params": int(m.param_count()),
            "train_fwd_macs_per_tok": float(a["total_train_fwd_macs"]),
            "train_fwd_no_head_macs_per_tok": float(a["total_train_fwd_no_head_macs"]),
            "deployed_w4_ram4_mib": round(float(d["total_w4_ram4_mib"]), 3),
        }

    fwedu_flop_ratio = round(
        macs_map["5s_fwedu_champ_g6"]["total_train_fwd_macs"]
        / macs_map["5s_fwedu_dense"]["total_train_fwd_macs"],
        5,
    )
    fwedu_flop_ratio_no_head = round(
        macs_map["5s_fwedu_champ_g6"]["total_train_fwd_no_head_macs"]
        / macs_map["5s_fwedu_dense"]["total_train_fwd_no_head_macs"],
        5,
    )

    return {
        "gate": "5S",
        "title": (
            "Phase 5 Gate 5S: Discriminative MWER + Zero-Byte MBR bemtevi Rescorer Push "
            "and FineWeb-Edu Diverse-Web 28.6M champ_g6 + K=4 Span-Write FWEM Proof"
        ),
        "branch": "phase5-gate5s",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified memory, 14-core CPU, $0.00 cloud spend)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "streaming_only": True,
            "max_disk_after_cleanup_mb": 30,
            "min_free_disk_gib": 90,
        },
        "model_accounting": acct_summary,
        "fwedu_flop_ratios": {
            "champ_over_dense_with_head": fwedu_flop_ratio,
            "champ_over_dense_no_head": fwedu_flop_ratio_no_head,
            "strictly_sub_flop": bool(fwedu_flop_ratio < 1.0 and fwedu_flop_ratio_no_head < 1.0),
        },
        "track_5s1": {
            "description": (
                "Step 1.1 Zero-Byte MBR Decoding on promoted 5p_v3 ONNX; Step 1.2 Real leak-free "
                "bemtevi v2 mckp75 K=8 RNN-T N-best speech corpus (>=5,000 train clips + 400 "
                "cml_dev_noisy clips); Step 1.3 Discriminative MWER + Ref-CE + Forward-KL fine-tuning "
                "of 5p_ptbr_15m_100mtok with WiSE-FT sweep, Gate 3G zero-byte rel_fkl PTQ, and real "
                "<=11.4 MiB zero-PyTorch ONNX W4A8 + NumPy INT4 Engram export; Step 1.4 Tiny <=12-feature "
                "L2-regularized linear N-best reranker diagnostic."
            ),
            "source_checkpoint": SOURCE_V3_CKPT_REL,
            "source_checkpoint_sha256": SOURCE_V3_CKPT_SHA256,
            "baseline_onnx_report": "results/phase5_gate5q/onnx_rescorer_report.json",
            "baseline_onnx_scores_gz": "results/phase5_gate5q/nbest_scores_onnx_v3_w4a8.json.gz",
            "baseline_onnx_4mean_wer_pct": V3_ONNX_REF_WER_4MEAN_PCT,
            "nbest_bundle_sha256": NBEST_BUNDLE_SHA256,
            "tune_splits_only": ["val_clean", "val_spk"],
            "blind_test_splits": ["fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk"],
            "total_blind_clips": 2418,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 2026,
            "anti_leakage_guard": {
                "source": "https://raw.githubusercontent.com/marcelolx/bemtevi/main/phase4/heldout_dedup_texts.json",
                "heldout_texts": 793,
                "policy": "Zero exact normalized sentence AND zero normalized word 7-gram overlap on ALL decoded train and cml_dev_noisy clips and rel_fkl calibration tokens",
            },
            "step_1_1_mbr_grid": {
                "w_neural": [0.30, 0.40, 0.50, 0.60, 0.70],
                "w_ilm": [0.0, 0.15, 0.25, 0.30, 0.35],
                "len_bonus": [-0.15, -0.05, 0.0, 0.05, 0.15],
                "tau": [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5],
                "gamma_hybrid": [0.0, 0.01, 0.02, 0.05, 0.10, 0.20],
                "selection_rule": "Strictly lowest val_mean_norm_wer on val_clean + val_spk, tie-broken by val_mean_tc_wer, then pure MBR (gamma=0), then smaller |w_neural-0.5|",
            },
            "step_1_2_speech_corpus": {
                "asr_model": "marcelolx/bemtevi v2/mckp75 (encoder_mckp248.onnx, decoder_step_w4a8.onnx, joint_out_w4a8.onnx, ptbr_truecase_1536.model, ptbr_truecase_4gram_lm.bin.gz)",
                "beam_size": 8,
                "beam_lm_weight": 0.15,
                "beam_ilm_weight": 0.10,
                "sources": {
                    "google_fleurs_pt_br_train": "All leak-free clean clips (~2,700) + 50% synthetic SNR 5-16 dB pink/white/bandpass noisy-augmented copies",
                    "ylacombe_cml_tts_portuguese_train": "Shards 0..3 streamed row-group-by-row-group (~2,500-3,500 clean + SNR 5-16 dB noisy-augmented clips)",
                    "ylacombe_cml_tts_portuguese_dev": "400 clean+noisy clips held out strictly as auxiliary cml_dev_noisy diagnostic split",
                },
                "min_train_clips": 5000,
                "noise_aug_snr_db_range": [5.0, 16.0],
            },
            "step_1_3_mwer_training": {
                "seeds": [42, 43],
                "epochs": 3,
                "clips_per_step": 16,
                "optimizer_dense": "AdamW(lr=2e-5 -> 2e-6 cosine, betas=(0.9, 0.95), wd=0.01, grad_clip=1.0)",
                "optimizer_engram": "SparseAdam(lr=2e-5 -> 2e-6 cosine, wd=0.0)",
                "score_scale": {"alpha_ac": 1.0, "w_lm": 0.50, "w_ilm": 0.30, "w_len": 0.15, "tau_train": 0.25},
                "loss_weights": {"mwer": 1.0, "ref_ce": 0.08, "fwd_kl_v3": 0.10},
                "wise_ft_lambdas": [0.0, 0.25, 0.50, 0.75, 1.0],
                "map_tuning_grid": {
                    "w_neural": [0.0, 0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70],
                    "w_4gram": [0.0, 0.05, 0.10, 0.15],
                    "w_ilm": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
                    "len_bonus": [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15],
                },
                "rel_fkl_ptq": {
                    "unique_train_tokens": 409600,
                    "steps": 200,
                    "batch_size": 8,
                    "seq_len": 256,
                    "seed": 202659,
                    "extra_deployed_bytes": 0,
                },
                "onnx_size_budgets": {
                    "engram_int4_max_mib": 4.5,
                    "total_bundle_max_mib": 11.4,
                    "cpu_t4_max_ms": 20.0,
                },
                "promote_criterion": (
                    "Zero-PyTorch ONNX W4A8 + NumPy INT4 Engram bundle (<= 11.4 MiB, <= 20 ms CPU t=4) "
                    "beats 5p_ptbr_15m_100mtok ONNX (9.447%) on blind 2,418-clip 4-split macro WER with "
                    "10,000-resample paired cluster bootstrap p < 0.05"
                ),
                "promote_onnx_bundle_dir": "results/phase5_gate5s/onnx_rescorer_v4",
            },
            "step_1_4_linear_reranker": {
                "max_features": 12,
                "features": [
                    "s_ac",
                    "s_lm_v3",
                    "s_lm_mwer",
                    "s_ilm",
                    "lm_per_tok",
                    "min_tok_logp",
                    "len_words",
                    "len_chars",
                    "punct_ratio",
                    "ac_rank_margin",
                    "mbr_expected_wer_v3",
                    "mbr_expected_wer_mwer",
                ],
                "l2_grid": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
                "fit_on": "leak-free train N-best clips ONLY; L2 lambda selected on val_clean + val_spk ONLY",
            },
        },
        "track_5s2": {
            "description": (
                "Modern diverse web pretraining on HuggingFaceFW/fineweb-edu (sample-10BT, 40.96M "
                "train tok) using the exact Gates 5A-5R ByteLevel BPE vocab=8192 tokenizer "
                "(data/wikitext103_8k/tokenizer.json, preserving exact 28.65M active params and direct "
                "apples-to-apples OpenDomainProseDataset head-to-head vs Gate 5R.2), followed by "
                "K=4 Span-Write Forget-Sparse FWEM (2 seeds 42, 43) on frozen 5s_fwedu_champ_g6."
            ),
            "tokenizer_note": (
                "All Gates 5A/5M/5N/5P/5R English models and OpenDomainProseDataset use "
                "data/wikitext103_8k/tokenizer.json (ByteLevel BPE, vocab=8192), yielding exact "
                "28,649,026 active params (28.65M) for 5m_med_champ_g6. Reusing this exact tokenizer "
                "ensures 0.97687x strictly sub-FLOP iso-param parity and exact apples-to-apples FWEM "
                "comparison against Gate 5R.2's WikiText-103 28.6M 4-slot baseline."
            ),
            "corpus_streaming": {
                "dataset": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "license": "ODC-BY-1.0",
                "doc_partition": "sha256(doc_id_or_text) % 100: 0..95 -> train, 96..97 -> val, 98..99 -> test",
                "train_tokens": 41000000,
                "val_tokens": 524288,
                "test_tokens": 524288,
                "zero_overlap_checks": [
                    "0 doc hash overlap across train/val/test",
                    "0 exact/7-gram doc overlap across train/val/test",
                    "0 overlap with OpenDomainProseDataset held-out eval full entity names & eval query templates",
                ],
            },
            "pretraining": {
                "arms": ["5s_fwedu_dense", "5s_fwedu_champ_g6"],
                "seed": 42,
                "steps": 2500,
                "micro_batch_size": 16,
                "grad_accum": 2,
                "effective_batch_size": 32,
                "seq_len": 512,
                "total_tokens": 40960000,
                "optimizer": "Muon(lr=0.02, wd=0.05) + AdamW(lr=2.5e-3, betas=(0.9, 0.95), wd=0.05) + SparseAdam(lr=3e-3, wd=0.0)",
                "lr_schedule": "5% linear warmup + cosine decay to 0.10x",
                "eval_checks": [
                    "fwedu_val & fwedu_test FP32 PPL",
                    "fwedu_test W4-all PTQ PPL",
                    "unseen & rare 2-gram OOD token NLL slice on fwedu_test",
                    "4x length extrapolation: T=512 -> 1024 (2x) -> 2048 (4x) on fwedu_test",
                ],
            },
            "fwem_step_2_3": {
                "backbone": "frozen 5s_fwedu_champ_g6 (seed=42)",
                "arm": "4slot_span_fwem",
                "k_slots": 4,
                "seeds": [42, 43],
                "fwem_train_steps": 1000,
                "fwem_batch_size": 8,
                "fwem_lr": 1.0e-3,
                "eval_episodes_per_regime": 64,
                "store_budgets": {
                    "fwem_int8_bytes": 396288,
                    "fwem_int8_mib": 0.3779,
                    "verbatim_bytes": 5120,
                    "verbatim_kib": 5.0,
                },
                "zero_shortcut_invariants": {
                    "special_trigger_tokens": 0,
                    "has_hit_m2": False,
                    "has_m_tok_res": False,
                    "has_v_res": False,
                    "has_rel_q_code_tokens": False,
                    "lm_mem_off_max_diff": 0.0,
                    "wy_vs_sequential_max_diff_tol": 1e-5,
                    "slot_orthonormality_tol": 1e-5,
                },
                "gate5r2_wt103_28m_4slot_ref": GATE5R2_28M_4SLOT_REF,
            },
        },
        "hypotheses": [
            {
                "id": "H5S.1",
                "track": "5S.1",
                "desc": (
                    "Zero-Byte MBR decoding and/or Discriminative MWER + KL-anchored fine-tuning of "
                    "5p_ptbr_15m_100mtok on >=5,000 real leak-free bemtevi v2 K=8 N-best speech decodes "
                    "reduces blind 2,418-clip 4-split macro WER below promoted 5p_v3 ONNX (9.447%, "
                    "p < 0.05 via 10k paired cluster bootstrap; target <= 9.15%, stretch < 9.0%) at "
                    "exact <= 11.4 MiB zero-PyTorch ONNX W4A8 + NumPy INT4 Engram and <= 20 ms CPU (t=4)."
                ),
            },
            {
                "id": "H5S.2a",
                "track": "5S.2",
                "desc": (
                    "On modern diverse web text (FineWeb-Edu sample-10BT, 40.96M train tok), strictly "
                    "sub-FLOP (0.97687x) 28.65M 5s_fwedu_champ_g6 beats iso-FLOP 5s_fwedu_dense on "
                    "FP32 test PPL (>= 3.0% relative reduction), W4-all test PPL, 4x T=2048 length "
                    "extrapolation (>= 10% relative reduction), with <= 0 unseen-2gram OOD regression."
                ),
            },
            {
                "id": "H5S.2b",
                "track": "5S.2",
                "desc": (
                    "Attaching exact Gate 5R.2 K=4 Span-Write Forget-Sparse FWEM (0.3779 MiB INT8 + "
                    "5.000 KiB Verbatim, ZERO shortcuts, 0.00e+00 Mem-Off diff) to FineWeb-Edu-pretrained "
                    "frozen 28.6M champ_g6 lifts unseen-entity/unseen-template prose ID4 and OOD8 Gist EM "
                    "above Gate 5R.2's WikiText-103 28.6M 4-slot baseline (36.52% ID4 / 29.49% OOD8)."
                ),
            },
        ],
    }


def write_and_lock_prereg() -> tuple[dict[str, Any], str]:
    prereg = build_gate5s_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  gate5s_prereg.json\n", encoding="utf-8")
    return prereg, sha


if __name__ == "__main__":
    _, sha = write_and_lock_prereg()
    print(f"Wrote {PREREG_PATH} (SHA-256: {sha})")
