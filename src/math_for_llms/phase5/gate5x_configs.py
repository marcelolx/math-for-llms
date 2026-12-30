"""Phase 5.5 — Gate 5X Configurations & Pre-Registration Builder.

Locks `phase5/gate5x_prereg.json` and `phase5/gate5x_prereg.sha256` strictly BEFORE any
training or evaluation on Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `$0.00` cloud).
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
from math_for_llms.phase5.gate5x_rl_tasks import audit_verifier_invariants, build_rl_task_datasets
from math_for_llms.phase5.gate5x_track1_data import build_track5x1_pools, verify_track5x1_disjointness

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5x_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5x_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5x"


def get_gate5x_configs() -> dict[str, Phase3FConfig]:
    """Exact model configurations for Gate 5X Track 5X.1 (`12.8M`) and Track 5X.2 (`28.65M`)."""
    m5 = get_gate5m_configs()
    # Track 5X.1: 12.8M champ_g6 (all-layer g6 + direct_ag + 65k x 32 Engram) vs matched 12.6M Dense
    kfac_champ = replace(
        m5["5m_small_champ"],
        attn_gate_mode="all",
        seq_len=256,
    )
    kfac_dense = Phase3FConfig(
        vocab_size=8192,
        seq_len=256,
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
    )
    # Track 5X.2: Exact Gate 5S/5T/5V 28.65M FineWeb-Edu champ_g6 (T=512, 131k x 32 Engram)
    rl_champ = replace(m5["5m_med_champ_g6"], seq_len=512)
    return {
        "5x_kfac_dense": kfac_dense,
        "5x_kfac_champ_g6": kfac_champ,
        "5x_rl_champ_g6": rl_champ,
    }


def build_gate5x_prereg() -> dict[str, Any]:
    cfgs = get_gate5x_configs()
    acct: dict[str, Any] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 512, 2048, 8192))
        d = compute_deployed_bytes_3f(m, a)
        acct[name] = {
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
            "engram_table_params": int(m.engram_table_param_count()),
            "deployed_w4_ram4_mib": round(float(d["total_w4_ram4_mib"]), 3),
        }
        del m

    pools = build_track5x1_pools()
    t1_disjoint = verify_track5x1_disjointness(pools)
    rl_train, rl_test = build_rl_task_datasets()
    t2_verif = audit_verifier_invariants(rl_test)
    assert t2_verif["pass"], f"RL verifier invariant audit failed: {t2_verif}"

    return {
        "gate": "5X",
        "title": (
            "Phase 5.5 Gate 5X: Wave 3 Finale — Clean-Room Goodfire K-FAC Curvature Spectrum Audit "
            "& NVIDIA FlashREINFORCE Post-Training RL on champ_g6"
        ),
        "branch": "phase5-gate5x",
        "base_commit": "6b6e68e",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, 14-core CPU, $0.00 cloud)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "min_free_disk_gib": 85,
            "max_committed_results_mb": 5.0,
            "delete_all_temp_bin_pt_after_audit": True,
            "clean_room_kfac_first_principles_only": True,
            "flash_reinforce_apache2_attribution": "NVIDIA Skill2Env arXiv:2612.31936 (Apache-2.0)",
        },
        "model_accounting": acct,
        "track_5x1_kfac": {
            "hypothesis": "H5X.1",
            "models": ["5x_kfac_dense", "5x_kfac_champ_g6"],
            "seeds": [42, 43],
            "curriculum": {
                "seq_len": 256,
                "batch_size": 32,
                "steps": 2400,
                "total_tokens": 19660800,
                "mixture_per_32_batch": {
                    "wikitext103_prose": 10,
                    "prontoqa_logic": 4,
                    "mod53_logic": 4,
                    "openbook_qa": 6,
                    "closedbook_4000_facts": 8,
                },
                "disjointness_audit": t1_disjoint,
            },
            "optimizer": "HybridMuon(lr_muon=0.02, lr_adamw=2.5e-3, wd=0.05) + SparseAdam(engram_lr=3e-3, wd=0.0)",
            "engram_tier1_check": "Evaluate champ_g6 with BOTH FP32 Engram AND clean-room 2.50-bpw Log2Bit STE Engram (100-step rel_fkl polish, backbone frozen)",
            "kfac_protocol": {
                "label_free_mc_sampling": True,
                "calibration_batches": 16,
                "calibration_batch_size": 16,
                "calibration_tokens": 65536,
                "calibration_source": "Unlabeled training-mixture sequences (ZERO ground-truth labels; Monte Carlo y_tilde ~ softmax(logits))",
                "pruned_layers": "Core transformer linear layers only (q/k/v/o/g_proj, w_gate/up/down); tok_emb & Engram untouched",
                "prune_bottom_fracs": [0.0, 0.25, 0.50, 0.75],
                "eval_axes": [
                    "logic_prontoqa_heldout (n=400)",
                    "logic_mod53_heldout (n=400)",
                    "openbook_qa_heldout (n=400)",
                    "closedbook_memorization_4000facts (n=500 sample)",
                    "wikitext103_val_fp32_and_w4_all_ppl",
                ],
            },
            "pass_criteria_H5X1": {
                "dense_50pct_prune_logic_openbook_retention_min_pct": 90.0,
                "dense_50pct_prune_retention_gap_logic_ob_minus_cb_min_pp": 35.0,
                "champ_g6_50pct_prune_cb_retention_min_pct": 80.0,
                "champ_g6_minus_dense_50pct_prune_cb_retention_min_pp": 30.0,
                "frobenius_identity_max_err_lt": 1.0e-5,
            },
        },
        "track_5x2_flash_reinforce": {
            "hypotheses": ["H5X.2a", "H5X.2b"],
            "base_model": "5x_rl_champ_g6 (28.65M active, 62.20M total, FineWeb-Edu pretrained base)",
            "base_pretrain": {
                "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, streaming, zero doc & 7-gram overlap)",
                "train_tokens": 16384000,
                "val_tokens": 524288,
                "test_tokens": 524288,
                "seq_len": 512,
                "steps": 1000,
                "effective_batch_size": 32,
                "seed": 42,
            },
            "tasks": {
                "skills": ["calc", "code_exec", "tool_json"],
                "n_train_tasks": len(rl_train),
                "n_test_tasks": len(rl_test),
                "n_test_per_skill": 200,
                "train_test_prompt_overlap": 0,
                "verifier_audit": t2_verif,
            },
            "arms": [
                "5x_base_sft_warm",
                "5x_offdist_sft_ctrl",
                "5x_vanilla_grpo",
                "5x_flash_reinforce_mult",
                "5x_flash_reinforce_add",
            ],
            "seeds": [42, 43],
            "sft_protocol": {
                "base_sft_warm": "Light concise in-distribution SFT (target ~30-45% strict Pass@1 headroom)",
                "offdist_sft_ctrl": "Matched-budget verbose off-distribution teacher SFT (100% valid & exact answers)",
                "warm_sft_steps": 120,
                "offdist_sft_steps": 240,
                "batch_size": 8,
                "lr": 3.0e-4,
            },
            "rl_protocol": {
                "steps": 120,
                "prompts_per_step": 4,
                "group_size": 8,
                "total_rollouts_per_arm": 3840,
                "mini_epochs": 2,
                "max_new_tokens_train": 96,
                "max_new_tokens_eval": 192,
                "temperature": 0.85,
                "top_p": 0.95,
                "lr": 3.0e-5,
                "flash_reinforce_kl_mask_delta": 1.0e-2,
                "flash_reinforce_ref_model": None,
                "vanilla_grpo_beta_kl": 0.04,
                "vanilla_grpo_ref_model": "frozen_copy_on_device",
            },
            "pass_criteria": {
                "H5X.2a_flash_vs_warm_strict_pass1_gain_min_pp": 15.0,
                "H5X.2a_flash_vs_grpo_lower_peak_mem_and_faster_step": True,
                "H5X.2a_fwedu_forgetting_max_delta_ppl": 1.5,
                "H5X.2b_flash_mult_beats_flash_add_strict_pass1": True,
                "H5X.2b_flash_mult_beats_offdist_sft_strict_pass1": True,
            },
        },
    }


def lock_gate5x_prereg() -> dict[str, Any]:
    prereg = build_gate5x_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  phase5/gate5x_prereg.json\n", encoding="utf-8")
    print(f"[Locked Gate 5X Pre-Reg] {PREREG_PATH} | SHA-256={sha}", flush=True)
    return {"prereg_path": str(PREREG_PATH), "sha256": sha}


if __name__ == "__main__":
    lock_gate5x_prereg()
