"""Suite 2 Phase B: Fairness Control + Combined MathLM Champions!

Runs 3 high-impact follow-up experiments on exact same WikiText-103 8k-BPE split:
1. 16_fair_adamw_tuned     : Tuned high-LR AdamW (lr=3e-3) + QK-Norm (rock-solid fair baseline!)
2. 17_mathlm_dense_champ   : 12.6M Combined Champion (Muon + QK-Norm + Cayley 4-Lane Residual!)
3. 18_mathlm_compact_champ :  5.6M Edge Champion (Whistle HadamardMLP + Muon + QK-Norm + Cayley 4-Lane!)
                             -> Tests whether a 5.6M model (~2.1 MiB at 3-bit E8!) crushes a 12.6M baseline!
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PY = sys.executable
TRAIN_SCRIPT = Path(__file__).parent / "train_lm.py"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "suite2_lm"

CHAMPION_EXPERIMENTS: list[tuple[str, list[str]]] = [
    ("16_fair_adamw_tuned",     ["--opt", "adamw", "--lr", "3e-3", "--norm-mode", "qk_rmsnorm"]),
    ("17_mathlm_dense_champ",   ["--opt", "muon", "--lr", "1.5e-3", "--lr-muon", "0.025", "--norm-mode", "qk_rmsnorm", "--residual-mode", "cayley_mhc"]),
    ("18_mathlm_compact_champ", ["--opt", "muon", "--lr", "1.5e-3", "--lr-muon", "0.025", "--norm-mode", "qk_rmsnorm", "--residual-mode", "cayley_mhc", "--mlp-mode", "hadamard"]),
    # Also test 19: Same 5.6M compact champion WITH Whistle Sinkhorn mHC vs our Cayley mHC under Muon!
    ("19_whistle_compact_muon", ["--opt", "muon", "--lr", "1.5e-3", "--lr-muon", "0.025", "--norm-mode", "qk_rmsnorm", "--residual-mode", "sinkhorn_mhc", "--mlp-mode", "hadamard"]),
]


def print_full_leaderboard() -> None:
    files = sorted(RESULTS_DIR.glob("*.json"))
    print("\n" + "=" * 118)
    print(f"{'Experiment':28s} | {'Params':>9s} | {'BestPPL':>7s} | {'CQ4':>7s} | {'U-CQ4':>7s} | {'E8-4b':>7s} | {'E8-3b':>7s} | {'eRank':>5s} | {'TrainTok/s':>10s}")
    print("-" * 118)
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        q = r["quant_evals"]
        g = r["weight_geometry"]
        print(
            f"{r['name']:28s} | {r['params']:9,d} | {r['best_val_ppl']:7.2f} | "
            f"{q['cq4']['val_ppl']:7.2f} | {q['ultraflat_cq4']['val_ppl']:7.2f} | "
            f"{q['ultraflat_e8_4bit']['val_ppl']:7.2f} | {q['ultraflat_e8_3bit']['val_ppl']:7.2f} | "
            f"{g['mean_eff_rank_ratio']:5.3f} | {r['train_tok_s']:10,.0f}"
        )
    print("=" * 118 + "\n", flush=True)


def main() -> None:
    for name, extra_args in CHAMPION_EXPERIMENTS:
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
        subprocess.run(cmd, check=False)
        print_full_leaderboard()


if __name__ == "__main__":
    main()
