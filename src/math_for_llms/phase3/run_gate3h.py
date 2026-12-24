"""Phase 3 — Gate 3H Pre-Registration Lock & Orchestration Runner (`run_gate3h.py`).

Enforces strict scientific pre-registration:
  1. Writes `results/phase3_gate3h/gate3h_prereg.json` with SHA-256 hash BEFORE training.
  2. Executes Experiment 3H.1 (`3h_window_only`, `3h_fwem_vanilla`, `3h_fwem_forget_sparse`)
     and Experiment 3H.2 (`3h_fwem_plus_verbatim`, `3h_gate_sup`, `3h_gate_grpo`, `3h_gate_maxrl`)
     across 3 paired seeds (`42, 43, 44`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from math_for_llms.phase3.train_3h import OUT_DIR, train_episodic_arm, train_read_gate_rl_arms

PREREG_PATH = OUT_DIR / "gate3h_prereg.json"


def build_prereg_spec() -> dict:
    return {
        "gate": "3H",
        "title": "FWEM-Mini Live External Fast-Weight Memory + Sparse/Forget Store + MaxRL Read-Gate + Verbatim Pairing",
        "seeds": [42, 43, 44],
        "hardware_guardrail": {
            "device": "NVIDIA GTX 1650 (4 GB VRAM, pure FP32)",
            "memory_fraction": 0.78,
            "vram_cap_mib": 3200.0,
        },
        "architecture": {
            "backbone": "6L d=256 heads=4 kv_heads=2 head_dim=64 mlp_hidden=768 QK-Norm RoPE GQA (enable_gqa=True) + SwiGLU (~4.85M backbone, ~5.49M w/ FWEM)",
            "store": "External blank 2-layer MLP M=768, D=256 (exact 1.500 MiB FP32, 0.750 MiB FP16, 0.378 MiB INT8), zero test-time gradients, W2=0 init",
            "upgrade_a": "Top-k sparse neuron mask (k=24/768=3.125%) + learned content-conditioned delta forget/overwrite gate beta in (0,1)",
            "upgrade_b": "1-line MaxRL advantage (r-mean)/(mean+eps) vs GRPO (r-mean)/(std+eps) vs Supervised BCE on 6-turn mixed evicted+local episodes with binary r in {0,1}",
            "upgrade_c": "Dual 1.500 MiB FWEM episodic gist store + 5.00 KiB (256-slot) deterministic eviction-time VerbatimHashStore injected as neural <verbatim_0..5> tokens",
        },
        "training_protocol": {
            "exp_3h1_steps": 600,
            "exp_3h1_batch_size": 24,
            "exp_3h1_n_chunks_train": 4,
            "exp_3h1_optimizer": "HybridMuon (lr_muon=0.015, lr_adamw=2.5e-3, wd=0.01, warmup=42, cosine min_ratio=0.1, grad_clip=1.0)",
            "exp_3h2_rl_base_arm": "3h_fwem_forget_sparse",
            "exp_3h2_rl_steps": 200,
            "exp_3h2_rl_batch_size": 32,
            "exp_3h2_rl_k_turns": 6,
            "exp_3h2_rl_rollouts": 16,
            "exp_3h2_rl_lr": 2e-3,
            "eval_episodes_per_split": 256,
        },
        "arms": {
            "3h1": ["3h_window_only", "3h_fwem_vanilla", "3h_fwem_forget_sparse"],
            "3h2_rl": ["3h_gate_sup", "3h_gate_grpo", "3h_gate_maxrl"],
            "3h2_verbatim": ["3h_fwem_plus_verbatim"],
        },
        "hypothesis_families": {
            "Family_A_Core_FWEM_and_MemOnOff": [
                {"id": "H_A1", "desc": "Vanilla FWEM > Window-Only on ID4 Gist-All Acc", "arm_a": "3h_fwem_vanilla", "arm_b": "3h_window_only", "metric": "eval_id4_on.gist_all_acc", "direction": "higher"},
                {"id": "H_A2", "desc": "Vanilla FWEM Mem-On > Mem-Off on ID4 Gist-All Acc (2612.20740)", "arm_a": "3h_fwem_vanilla", "arm_b": "3h_fwem_vanilla", "metric_a": "eval_id4_on.gist_all_acc", "metric_b": "eval_id4_off.gist_all_acc", "direction": "higher"},
                {"id": "H_A3", "desc": "Forget-Sparse FWEM Mem-On > Mem-Off on ID4 Gist-All Acc (2612.20740)", "arm_a": "3h_fwem_forget_sparse", "arm_b": "3h_fwem_forget_sparse", "metric_a": "eval_id4_on.gist_all_acc", "metric_b": "eval_id4_off.gist_all_acc", "direction": "higher"},
                {"id": "H_A4", "desc": "Forget-Sparse FWEM > Window-Only on ID4 Gist-All Acc", "arm_a": "3h_fwem_forget_sparse", "arm_b": "3h_window_only", "metric": "eval_id4_on.gist_all_acc", "direction": "higher"},
            ],
            "Family_B_UpgradeA_ForgetSparse_vs_Vanilla": [
                {"id": "H_B1", "desc": "Forget-Sparse > Vanilla on ID4 Fact-Overwrite Acc", "arm_a": "3h_fwem_forget_sparse", "arm_b": "3h_fwem_vanilla", "metric": "eval_id4_on.gist_overwrite_acc", "direction": "higher"},
                {"id": "H_B2", "desc": "Forget-Sparse > Vanilla on OOD8 (2x chunks) Gist-All Acc", "arm_a": "3h_fwem_forget_sparse", "arm_b": "3h_fwem_vanilla", "metric": "eval_ood8_on.gist_all_acc", "direction": "higher"},
                {"id": "H_B3", "desc": "Forget-Sparse > Vanilla on OOD8 Fact-Overwrite Acc", "arm_a": "3h_fwem_forget_sparse", "arm_b": "3h_fwem_vanilla", "metric": "eval_ood8_on.gist_overwrite_acc", "direction": "higher"},
                {"id": "H_B4", "desc": "Forget-Sparse < Vanilla on ID4 Stale-Fact Rate (lower better)", "arm_a": "3h_fwem_forget_sparse", "arm_b": "3h_fwem_vanilla", "metric": "eval_id4_on.stale_fact_rate", "direction": "lower"},
            ],
            "Family_C_UpgradeB_MaxRL_vs_GRPO": [
                {"id": "H_C1", "desc": "MaxRL > GRPO on ID4 6-Turn Episode Pass@1", "arm_a": "3h_gate_maxrl", "arm_b": "3h_gate_grpo", "metric": "final_eval_id4.pass_at_1", "direction": "higher"},
                {"id": "H_C2", "desc": "MaxRL > GRPO on ID4 6-Turn Episode Pass@4", "arm_a": "3h_gate_maxrl", "arm_b": "3h_gate_grpo", "metric": "final_eval_id4.pass_at_4", "direction": "higher"},
                {"id": "H_C3", "desc": "MaxRL > GRPO on ID4 Read-Gate F1", "arm_a": "3h_gate_maxrl", "arm_b": "3h_gate_grpo", "metric": "final_eval_id4.gate_f1", "direction": "higher"},
                {"id": "H_C4", "desc": "MaxRL > GRPO on Mid-Training (50% budget) Pass@1 Efficiency", "arm_a": "3h_gate_maxrl", "arm_b": "3h_gate_grpo", "metric": "mid_eval_id4.pass_at_1", "direction": "higher"},
            ],
            "Family_D_UpgradeC_DualVerbatim": [
                {"id": "H_D1", "desc": "FWEM+Verbatim > FWEM-Only on ID4 6-Token Verbatim Exact-Match", "arm_a": "3h_fwem_plus_verbatim", "arm_b": "3h_fwem_forget_sparse", "metric": "eval_id4_on.verbatim_em_acc", "direction": "higher"},
                {"id": "H_D2", "desc": "FWEM+Verbatim > FWEM-Only on OOD8 6-Token Verbatim Exact-Match", "arm_a": "3h_fwem_plus_verbatim", "arm_b": "3h_fwem_forget_sparse", "metric": "eval_ood8_on.verbatim_em_acc", "direction": "higher"},
                {"id": "H_D3", "desc": "FWEM+Verbatim Mem-On > Mem-Off on ID4 Combined (Gist+Verbatim) Acc", "arm_a": "3h_fwem_plus_verbatim", "arm_b": "3h_fwem_plus_verbatim", "metric_a": "eval_id4_on.combined_acc", "metric_b": "eval_id4_off.combined_acc", "direction": "higher"},
            ],
        },
        "secondary_analyses": [
            "Store precision quantization (FP32 1.500 MiB -> FP16 0.750 MiB -> INT8 0.378 MiB) per-chunk & post-write",
            "Backbone zero-shot W4A8 PTQ with FP32 and INT8 store",
            "Key-deranged entity counterfactual on every trained arm (closing Gate 3C H1)",
            "Dual-store component ablations (FWEM-Only vs Verbatim-Only vs Both vs Mem-Off)",
            "MaxRL vs Supervised read-gate gap & OOD8 RL transfer",
            "B=1 and B=32 write prefill (ms/chunk) and read decode (ms/query, ms/tok) latency on GPU & CPU",
        ],
    }


def write_and_lock_prereg(overwrite: bool = False) -> tuple[dict, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if PREREG_PATH.exists() and not overwrite:
        raw = PREREG_PATH.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode("utf-8")), sha
    spec = build_prereg_spec()
    text = json.dumps(spec, indent=2, sort_keys=False) + "\n"
    PREREG_PATH.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    print(f"[PRE-REG LOCKED] {PREREG_PATH} | SHA-256: {sha}", flush=True)
    return spec, sha


def load_verified_prereg() -> tuple[dict, str]:
    assert PREREG_PATH.exists(), f"Missing pre-registration file: {PREREG_PATH}"
    raw = PREREG_PATH.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), sha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-prereg-only", action="store_true")
    parser.add_argument("--stage", choices=("all", "3h1", "3h2_verbatim", "3h2_rl"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    spec, sha = write_and_lock_prereg(overwrite=False)
    print(f"[Gate 3H Runner] Pre-reg SHA-256: {sha}", flush=True)
    if args.lock_prereg_only:
        return

    tp = spec["training_protocol"]

    if args.stage in ("all", "3h1"):
        for arm in spec["arms"]["3h1"]:
            for seed in args.seeds:
                train_episodic_arm(
                    arm=arm,
                    seed=seed,
                    steps=tp["exp_3h1_steps"],
                    batch_size=tp["exp_3h1_batch_size"],
                    n_eval_episodes=tp["eval_episodes_per_split"],
                    overwrite=args.overwrite,
                )

    if args.stage in ("all", "3h2_verbatim"):
        for arm in spec["arms"]["3h2_verbatim"]:
            for seed in args.seeds:
                train_episodic_arm(
                    arm=arm,
                    seed=seed,
                    steps=tp["exp_3h1_steps"],
                    batch_size=tp["exp_3h1_batch_size"],
                    n_eval_episodes=tp["eval_episodes_per_split"],
                    overwrite=args.overwrite,
                )

    if args.stage in ("all", "3h2_rl"):
        for seed in args.seeds:
            train_read_gate_rl_arms(
                base_arm=tp["exp_3h2_rl_base_arm"],
                seed=seed,
                steps=tp["exp_3h2_rl_steps"],
                batch_size=tp["exp_3h2_rl_batch_size"],
                k_turns=tp["exp_3h2_rl_k_turns"],
                n_rollouts=tp["exp_3h2_rl_rollouts"],
                lr=tp["exp_3h2_rl_lr"],
                n_eval_episodes=tp["eval_episodes_per_split"],
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
