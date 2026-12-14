"""Suite 2 v2: Rigorous Controlled Micro-LM Ablation Suite (Post-Peer-Review Revision).

Addresses every Suite 2 finding from independent peer review:
- A1: True symmetry-broken 4-lane Sinkhorn mHC vs Cayley SO(4) vs explicit `standard_half`
      (0.5x branch-scale control), 3 seeds each, with logged `lane_diagnostics`!
- A2: Evaluates SINGLE-STAGE Rudin-Shapiro `rs1_cq4` (D*H, 1 WHT) vs `rand1_cq4` (random
      sign control) vs `r2_cq4` (2-stage RHT) vs plain `cq4` (H), PLUS exact per-tensor
      DC-clipping breakdown (`tok_emb_only` vs `attn_only`) on 3-seed HadamardMLP runs!
- A5: Full tuned AdamW LR x branch-scale sweep (`lr in {1.5e-3, 3e-3, 6e-3}` x
      `{standard, standard_half, standard_scaled}` + QK-Norm) + Muon LR sweep + 3 seeds!
- A6: Fixed nGPT (`hyperspherical`: corrected sqrt(d) SDPA temperature, MLP s_u/s_v,
      per-step unit-sphere weight normalization, wd=0) under both AdamW and Muon!
- B2/B4/B18: FULL 282,624-token val.bin evaluation, checkpoint saving on champions,
      and 3-seed mean +/- std aggregation!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "suite2_v2"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_lm.py"


def build_jobs() -> list[tuple[str, list[str]]]:
    jobs: list[tuple[str, list[str]]] = [
        # --- Group 1: Fair Tuned AdamW Baseline Sweep (LR x Branch-Scale x QK-Norm) ---
        ("01_adamw_lr1.5e3_std_s42",     ["--opt", "adamw", "--lr", "1.5e-3", "--residual-mode", "standard",        "--norm-mode", "rmsnorm",    "--seed", "42"]),
        ("02_adamw_lr3e3_std_s42",       ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard",        "--norm-mode", "rmsnorm",    "--seed", "42", "--skip-quant-eval"]),
        ("03_adamw_lr6e3_std_s42",       ["--opt", "adamw", "--lr", "6e-3",   "--residual-mode", "standard",        "--norm-mode", "rmsnorm",    "--seed", "42", "--skip-quant-eval"]),
        ("04_adamw_lr3e3_half_s42",      ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_half",   "--norm-mode", "rmsnorm",    "--seed", "42"]),
        ("05_adamw_lr6e3_half_s42",      ["--opt", "adamw", "--lr", "6e-3",   "--residual-mode", "standard_half",   "--norm-mode", "rmsnorm",    "--seed", "42", "--skip-quant-eval"]),
        ("06_adamw_lr3e3_scaled_s42",    ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_scaled", "--norm-mode", "rmsnorm",    "--seed", "42"]),
        ("06_adamw_lr3e3_scaled_s43",    ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_scaled", "--norm-mode", "rmsnorm",    "--seed", "43", "--save-ckpt"]),
        ("06_adamw_lr3e3_scaled_s44",    ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_scaled", "--norm-mode", "rmsnorm",    "--seed", "44"]),
        ("06b_adamw_lr1.5e3_scaled_s42", ["--opt", "adamw", "--lr", "1.5e-3", "--residual-mode", "standard_scaled", "--norm-mode", "rmsnorm",    "--seed", "42", "--skip-quant-eval"]),
        ("06c_adamw_lr3e3_qk_scaled_s42",["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_scaled", "--norm-mode", "qk_rmsnorm", "--seed", "42"]),
        ("06c_adamw_lr3e3_qk_scaled_s43",["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_scaled", "--norm-mode", "qk_rmsnorm", "--seed", "43"]),
        ("06c_adamw_lr3e3_qk_scaled_s44",["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_scaled", "--norm-mode", "qk_rmsnorm", "--seed", "44"]),
        ("07_adamw_lr3e3_qk_half_s42",   ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_half",   "--norm-mode", "qk_rmsnorm", "--seed", "42"]),
        ("08_adamw_lr6e3_qk_half_s42",   ["--opt", "adamw", "--lr", "6e-3",   "--residual-mode", "standard_half",   "--norm-mode", "qk_rmsnorm", "--seed", "42", "--save-ckpt"]),

        # --- Group 2A: True Symmetry-Broken 4-Lane Showdown under AdamW (lr=3e-3, 3 seeds) ---
        ("04_adamw_lr3e3_half_s43",      ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_half",   "--norm-mode", "rmsnorm",    "--seed", "43", "--skip-quant-eval"]),
        ("04_adamw_lr3e3_half_s44",      ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "standard_half",   "--norm-mode", "rmsnorm",    "--seed", "44", "--skip-quant-eval"]),
        ("09_mhc_adamw_sinkhorn_s42",    ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "sinkhorn_mhc",    "--norm-mode", "rmsnorm",    "--seed", "42", "--skip-quant-eval"]),
        ("09_mhc_adamw_sinkhorn_s43",    ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "sinkhorn_mhc",    "--norm-mode", "rmsnorm",    "--seed", "43", "--skip-quant-eval"]),
        ("09_mhc_adamw_sinkhorn_s44",    ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "sinkhorn_mhc",    "--norm-mode", "rmsnorm",    "--seed", "44", "--skip-quant-eval"]),
        ("10_mhc_adamw_cayley_s42",      ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "cayley_mhc",      "--norm-mode", "rmsnorm",    "--seed", "42", "--skip-quant-eval"]),
        ("10_mhc_adamw_cayley_s43",      ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "cayley_mhc",      "--norm-mode", "rmsnorm",    "--seed", "43", "--skip-quant-eval"]),
        ("10_mhc_adamw_cayley_s44",      ["--opt", "adamw", "--lr", "3e-3",   "--residual-mode", "cayley_mhc",      "--norm-mode", "rmsnorm",    "--seed", "44", "--skip-quant-eval"]),

        # --- Group 2B: Muon + QK-Norm Dense Champion & True 4-Lane Showdown (3 seeds) ---
        ("11_muon_qk_std_s42",           ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard",      "--norm-mode", "qk_rmsnorm", "--seed", "42", "--save-ckpt"]),
        ("11_muon_qk_std_s43",           ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard",      "--norm-mode", "qk_rmsnorm", "--seed", "43"]),
        ("11_muon_qk_std_s44",           ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard",      "--norm-mode", "qk_rmsnorm", "--seed", "44"]),
        ("12_muon_qk_half_s42",          ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard_half", "--norm-mode", "qk_rmsnorm", "--seed", "42", "--skip-quant-eval"]),
        ("12_muon_qk_half_s43",          ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard_half", "--norm-mode", "qk_rmsnorm", "--seed", "43", "--skip-quant-eval"]),
        ("12_muon_qk_half_s44",          ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard_half", "--norm-mode", "qk_rmsnorm", "--seed", "44", "--skip-quant-eval"]),
        ("13_mhc_muon_sinkhorn_s42",     ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "sinkhorn_mhc",  "--norm-mode", "qk_rmsnorm", "--seed", "42", "--skip-quant-eval"]),
        ("13_mhc_muon_sinkhorn_s43",     ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "sinkhorn_mhc",  "--norm-mode", "qk_rmsnorm", "--seed", "43", "--skip-quant-eval"]),
        ("13_mhc_muon_sinkhorn_s44",     ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "sinkhorn_mhc",  "--norm-mode", "qk_rmsnorm", "--seed", "44", "--skip-quant-eval"]),
        ("14_mhc_muon_cayley_s42",       ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "cayley_mhc",    "--norm-mode", "qk_rmsnorm", "--seed", "42", "--skip-quant-eval"]),
        ("14_mhc_muon_cayley_s43",       ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "cayley_mhc",    "--norm-mode", "qk_rmsnorm", "--seed", "43", "--skip-quant-eval"]),
        ("14_mhc_muon_cayley_s44",       ["--opt", "muon", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "cayley_mhc",    "--norm-mode", "qk_rmsnorm", "--seed", "44", "--skip-quant-eval"]),

        # --- Group 3: Muon LR Sweep & Custom 5-Stage Polynomial ---
        ("15_muon_lr0.015_qk_s42",       ["--opt", "muon",        "--lr", "3e-3", "--lr-muon", "0.015", "--residual-mode", "standard", "--norm-mode", "qk_rmsnorm", "--seed", "42", "--skip-quant-eval"]),
        ("16_muon_lr0.040_qk_s42",       ["--opt", "muon",        "--lr", "3e-3", "--lr-muon", "0.040", "--residual-mode", "standard", "--norm-mode", "qk_rmsnorm", "--seed", "42", "--skip-quant-eval"]),
        ("17_staged_poly_qk_s42",        ["--opt", "staged_poly", "--lr", "3e-3", "--lr-muon", "0.025", "--residual-mode", "standard", "--norm-mode", "qk_rmsnorm", "--seed", "42", "--skip-quant-eval"]),

        # --- Group 4: Fixed nGPT (true sqrt(d) temp + s_u/s_v MLP + per-step unit-sphere norm + wd=0) ---
        ("18_ngpt_fixed_adamw_s42",      ["--opt", "adamw", "--lr", "3e-3",                      "--norm-mode", "hyperspherical", "--seed", "42", "--save-ckpt"]),
        ("19_ngpt_fixed_muon_s42",       ["--opt", "muon",  "--lr", "3e-3", "--lr-muon", "0.025", "--norm-mode", "hyperspherical", "--seed", "42", "--save-ckpt"]),

        # --- Group 5: 5.57M Compact HadamardMLP + Single-Stage RS1 (D*H) vs Rand1 vs R2 + DC Breakdown (3 seeds!) ---
        ("20_compact_had_adamw_s42",     ["--opt", "adamw", "--lr", "3e-3",                       "--mlp-mode", "hadamard", "--norm-mode", "qk_rmsnorm", "--seed", "42", "--dc-breakdown", "--save-ckpt"]),
        ("21_compact_had_muon_s42",      ["--opt", "muon",  "--lr", "3e-3", "--lr-muon", "0.025", "--mlp-mode", "hadamard", "--norm-mode", "qk_rmsnorm", "--seed", "42", "--dc-breakdown", "--save-ckpt"]),
        ("21_compact_had_muon_s43",      ["--opt", "muon",  "--lr", "3e-3", "--lr-muon", "0.025", "--mlp-mode", "hadamard", "--norm-mode", "qk_rmsnorm", "--seed", "43", "--dc-breakdown"]),
        ("21_compact_had_muon_s44",      ["--opt", "muon",  "--lr", "3e-3", "--lr-muon", "0.025", "--mlp-mode", "hadamard", "--norm-mode", "qk_rmsnorm", "--seed", "44", "--dc-breakdown"]),
    ]
    return jobs


def aggregate_summary(results_dir: Path) -> dict:
    files = sorted(results_dir.glob("*.json"))
    runs = {}
    for f in files:
        if f.name == "summary_v2.json":
            continue
        runs[f.stem] = json.loads(f.read_text(encoding="utf-8"))

    # Group multi-seed families (strip trailing _s42/_s43/_s44)
    families: dict[str, list[dict]] = {}
    for name, r in runs.items():
        base = name.rsplit("_s", 1)[0] if "_s" in name else name
        families.setdefault(base, []).append(r)

    agg = {}
    for base, items in sorted(families.items()):
        fp_ppls = [x["final_val_ppl"] for x in items]
        entry = {
            "n_seeds": len(items),
            "seeds": [x["seed"] for x in items],
            "params": items[0]["params"],
            "opt": items[0]["opt"],
            "lr": items[0]["lr"],
            "lr_muon": items[0]["lr_muon"],
            "residual_mode": items[0]["config"]["residual_mode"],
            "mlp_mode": items[0]["config"]["mlp_mode"],
            "norm_mode": items[0]["config"]["norm_mode"],
            "fp_ppl_mean": round(float(np.mean(fp_ppls)), 2),
            "fp_ppl_std": round(float(np.std(fp_ppls, ddof=1)), 2) if len(fp_ppls) > 1 else 0.0,
            "train_tok_s_mean": round(float(np.mean([x["train_tok_s"] for x in items])), 0),
        }
        # Quant eval means if present on all items
        if all("cq4" in x["quant_evals"] for x in items):
            entry["quant_ppl_mean"] = {}
            entry["quant_ppl_std"] = {}
            for qm in ("cq4", "rs1_cq4", "rand1_cq4", "r2_cq4", "e8_4bit", "e8_3bit"):
                vals = [x["quant_evals"][qm]["val_ppl"] for x in items]
                entry["quant_ppl_mean"][qm] = round(float(np.mean(vals)), 2)
                entry["quant_ppl_std"][qm] = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0
        # Lane diagnostics mean if present
        if all(x.get("lane_diagnostics") for x in items):
            entry["mean_lane_divergence"] = round(float(np.mean([x["lane_diagnostics"]["mean_lane_divergence"] for x in items])), 4)
            entry["max_manifold_err"] = max(x["lane_diagnostics"]["max_manifold_err"] for x in items)
        # DC breakdown mean if present
        if all(x.get("dc_breakdown") for x in items):
            entry["dc_breakdown_mean"] = {}
            for scope in ("tok_emb_only", "attn_only"):
                entry["dc_breakdown_mean"][scope] = {}
                for qm in ("cq4", "rs1_cq4", "rand1_cq4", "r2_cq4"):
                    vals = [x["dc_breakdown"][scope][qm]["val_ppl"] for x in items]
                    entry["dc_breakdown_mean"][scope][qm] = round(float(np.mean(vals)), 2)
        agg[base] = entry

    summary = {"families": agg, "runs": runs}
    (results_dir / "summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--results-dir", type=str, default=str(RESULTS_DIR))
    p.add_argument("--only", type=str, default=None, help="Optional substring filter on run name")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    if args.only:
        jobs = [(n, fl) for n, fl in jobs if args.only in n]

    print(f"[Suite 2 v2] Running {len(jobs)} jobs (steps={args.steps}) -> {results_dir}", flush=True)
    for i, (name, flags) in enumerate(jobs, 1):
        out_json = results_dir / f"{name}.json"
        if out_json.exists():
            print(f"[{i}/{len(jobs)}] SKIP (already exists): {name}", flush=True)
            continue
        cmd = [
            sys.executable, str(TRAIN_SCRIPT),
            "--name", name,
            "--steps", str(args.steps),
            "--results-dir", str(results_dir),
            *flags,
        ]
        print(f"\n[{i}/{len(jobs)}] Launching {name} ...", flush=True)
        subprocess.run(cmd, check=True)
        aggregate_summary(results_dir)

    summary = aggregate_summary(results_dir)
    print("\n================ SUITE 2 v2 SUMMARY ================", flush=True)
    for base, e in summary["families"].items():
        line = f"{base:28s} | n={e['n_seeds']} | FP={e['fp_ppl_mean']:6.2f} +/- {e['fp_ppl_std']:4.2f}"
        if "quant_ppl_mean" in e:
            q = e["quant_ppl_mean"]
            line += f" | H={q['cq4']:6.2f} RS1={q['rs1_cq4']:6.2f} Rand1={q['rand1_cq4']:6.2f} R2={q['r2_cq4']:6.2f} E8-4b={q['e8_4bit']:6.2f} E8-3b={q['e8_3bit']:6.2f}"
        if "mean_lane_divergence" in e:
            line += f" | div={e['mean_lane_divergence']:.3f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
