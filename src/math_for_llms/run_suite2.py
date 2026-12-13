"""Automated Runner for Suite 2 (Controlled 15-Experiment Micro-LM Ablation Matrix).

Skips any experiment whose JSON result already exists so it can resume cleanly.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable
TRAIN_SCRIPT = Path(__file__).parent / "train_lm.py"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "suite2_lm"

EXPERIMENTS: list[tuple[str, list[str]]] = [
    # Part A: Optimizers & Matrix-Polynomial Orthogonalization (openai/math #325)
    ("01_baseline_adamw",         ["--opt", "adamw", "--lr", "1.5e-3"]),
    ("02_opt_muon",               ["--opt", "muon", "--lr", "1.5e-3", "--lr-muon", "0.025"]),
    ("03_opt_polar_express",      ["--opt", "polar_express", "--lr", "1.5e-3", "--lr-muon", "0.025"]),

    # Part B: Residual Manifolds (Whistle Sinkhorn vs Cayley Orthogonal vs Ramanujan #178)
    ("04_res_sinkhorn_mhc",       ["--opt", "adamw", "--residual-mode", "sinkhorn_mhc"]),
    ("05_res_cayley_mhc",         ["--opt", "adamw", "--residual-mode", "cayley_mhc"]),
    ("06_res_ramanujan_mhc",      ["--opt", "adamw", "--residual-mode", "ramanujan_mhc"]),

    # Part C: Compact Tensor-Network MLPs (#265 + Whistle HadamardMLP vs Kronecker-SwiGLU)
    ("07_mlp_whistle_hadamard",   ["--opt", "adamw", "--mlp-mode", "hadamard"]),
    ("08_mlp_kron_swiglu",        ["--opt", "adamw", "--mlp-mode", "kron_swiglu"]),
    ("09_mlp_kron_lowrank",       ["--opt", "adamw", "--mlp-mode", "kron_lowrank"]),
    ("10_mlp_kron_lowrank_engram",["--opt", "adamw", "--mlp-mode", "kron_lowrank", "--engram"]),

    # Part D: Geometry & Normalization (#093 Log-Sobolev / #222 Spherical + QK-Norm)
    ("11_norm_qk_polar",          ["--opt", "polar_express", "--norm-mode", "qk_rmsnorm"]),
    ("12_norm_hyperspherical",    ["--opt", "polar_express", "--norm-mode", "hyperspherical"]),

    # Part E: QAT Showdown (AdamW+CQ4 vs PolarExpress + Ultraflat E8 4-bit & 3-bit!)
    ("13_qat_adamw_cq4",          ["--opt", "adamw", "--qat-mode", "cq4"]),
    ("14_qat_polar_e8_4bit",      ["--opt", "polar_express", "--qat-mode", "ultraflat_e8_4bit"]),
    ("15_qat_polar_e8_3bit",      ["--opt", "polar_express", "--qat-mode", "ultraflat_e8_3bit"]),
]


def print_leaderboard() -> None:
    files = sorted(RESULTS_DIR.glob("*.json"))
    if not files:
        return
    print("\n" + "=" * 112)
    print(f"{'Experiment':28s} | {'Params':>9s} | {'BestPPL':>7s} | {'CQ4':>7s} | {'E8-4b':>7s} | {'E8-3b':>7s} | {'eRank':>5s} | {'Kurt':>5s} | {'TrainTok/s':>10s}")
    print("-" * 112)
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        q = r["quant_evals"]
        g = r["weight_geometry"]
        print(
            f"{r['name']:28s} | {r['params']:9,d} | {r['best_val_ppl']:7.2f} | "
            f"{q['cq4']['val_ppl']:7.2f} | {q['ultraflat_e8_4bit']['val_ppl']:7.2f} | {q['ultraflat_e8_3bit']['val_ppl']:7.2f} | "
            f"{g['mean_eff_rank_ratio']:5.3f} | {g['mean_weight_kurtosis']:5.2f} | {r['train_tok_s']:10,.0f}"
        )
    print("=" * 112 + "\n", flush=True)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, extra_args in EXPERIMENTS:
        out_path = RESULTS_DIR / f"{name}.json"
        if out_path.exists():
            print(f"[Skip] {name} already completed.")
            continue
        cmd = [
            PY,
            "-m", "math_for_llms.train_lm",
            "--name", name,
            "--steps", "1200",
            "--eval-every", "200",
            "--batch-size", "16",
            "--grad-accum", "2",
            *extra_args,
        ]
        print(f"\n>>> Launching {name} ...", flush=True)
        ret = subprocess.run(cmd, check=False)
        if ret.returncode != 0:
            print(f"[WARN] {name} exited with code {ret.returncode}", flush=True)
        print_leaderboard()


if __name__ == "__main__":
    main()
