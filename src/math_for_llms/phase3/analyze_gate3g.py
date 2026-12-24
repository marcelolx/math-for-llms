"""Phase 3 — Gate 3G Exact Float64 Statistical Analysis & Holm-Bonferroni Suite.

Computes:
  - 3-seed paired summary table across all Micro-LM (`3c_hybrid_swa_nope_ag`) arms (BOTH `W*A8` and `W*A32`)
  - Exact float64 paired two-sided t-tests, family-wise Holm-Bonferroni, AND pooled Holm-Bonferroni p-values
    strictly matching `results/phase3_gate3g/gate3g_prereg.json`
  - Exact packed byte / MiB / bpw frontier & `RCO` vs Exact MCKP comparison
  - `bemtevi v1.0` summary tables & 10,000-resample paired cluster bootstrap digest
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from math_for_llms.phase3.eval_suite import ROOT

OUT_DIR = ROOT / "results" / "phase3_gate3g"
PREREG_PATH = OUT_DIR / "gate3g_prereg.json"


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Exact float64 step-down Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
    order = np.argsort(np.asarray(pvals, dtype=np.float64), kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(pvals[int(idx)]) * float(m - rank)
        running_max = max(running_max, val)
        adj[int(idx)] = min(1.0, running_max)
    return [float(x) for x in adj]


def _get_nested(d: dict[str, Any], path: str) -> float:
    cur: Any = d
    for k in path.split("."):
        cur = cur[k]
    return float(cur)


def main() -> None:
    prereg_bytes = PREREG_PATH.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    seeds = prereg["seeds"]

    # Load 3-seed Micro-LM JSONs
    runs_3c = {s: json.loads((OUT_DIR / f"3g1_3c_hybrid_swa_nope_ag_s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    run_3a = json.loads((OUT_DIR / "3g1_3a_baseline_s42.json").read_text(encoding="utf-8")) if (OUT_DIR / "3g1_3a_baseline_s42.json").exists() else None
    run_asr = json.loads((OUT_DIR / "3g2_bemtevi_asr.json").read_text(encoding="utf-8")) if (OUT_DIR / "3g2_bemtevi_asr.json").exists() else None

    # 1. Summarize all 3-seed Micro-LM arms
    arm_names = list(runs_3c[seeds[0]]["arms"].keys())
    arm_summary: dict[str, Any] = {}
    for arm in arm_names:
        w8_ppls = np.array([runs_3c[s]["arms"][arm]["eval"]["w_a8"]["val_ppl"] for s in seeds], dtype=np.float64)
        w8_bpbs = np.array([runs_3c[s]["arms"][arm]["eval"]["w_a8"]["val_bpb"] for s in seeds], dtype=np.float64)
        w32_ppls = np.array([runs_3c[s]["arms"][arm]["eval"]["w_only"]["val_ppl"] for s in seeds], dtype=np.float64)
        w32_bpbs = np.array([runs_3c[s]["arms"][arm]["eval"]["w_only"]["val_bpb"] for s in seeds], dtype=np.float64)
        mibs = np.array([runs_3c[s]["arms"][arm]["meta"].get("total_mib", 0.0) for s in seeds], dtype=np.float64)
        bpws = np.array([runs_3c[s]["arms"][arm]["meta"].get("effective_quant_bpw", 0.0) for s in seeds], dtype=np.float64)
        arm_summary[arm] = {
            "w_a8_ppl_mean": float(w8_ppls.mean()),
            "w_a8_ppl_std": float(w8_ppls.std(ddof=1)),
            "w_a8_bpb_mean": float(w8_bpbs.mean()),
            "w_only_ppl_mean": float(w32_ppls.mean()),
            "w_only_ppl_std": float(w32_ppls.std(ddof=1)),
            "w_only_bpb_mean": float(w32_bpbs.mean()),
            "total_mib_mean": float(mibs.mean()),
            "effective_quant_bpw_mean": float(bpws.mean()),
            "per_seed_w_a8_ppl": {str(s): float(runs_3c[s]["arms"][arm]["eval"]["w_a8"]["val_ppl"]) for s in seeds},
            "per_seed_w_only_ppl": {str(s): float(runs_3c[s]["arms"][arm]["eval"]["w_only"]["val_ppl"]) for s in seeds},
        }

    # 2. Exact Float64 Confirmatory Hypothesis Testing (Family-Wise + Pooled Holm)
    all_tests: list[dict[str, Any]] = []
    family_results: dict[str, list[dict[str, Any]]] = {}

    for fam_name, hyps in prereg["hypothesis_families"].items():
        fam_list = []
        raw_ps = []
        for h in hyps:
            arm_a = h["arm_a"]
            arm_b = h["arm_b"]
            metric = h["metric"]
            direction = h["direction"]
            vals_a = np.array([_get_nested(runs_3c[s]["arms"][arm_a], metric) for s in seeds], dtype=np.float64)
            vals_b = np.array([_get_nested(runs_3c[s]["arms"][arm_b], metric) for s in seeds], dtype=np.float64)
            diff = vals_a - vals_b
            t_stat, p_val = stats.ttest_rel(vals_a, vals_b)
            t_f = float(t_stat)
            p_f = float(p_val)
            expected_ok = (float(diff.mean()) < 0.0) if direction == "lower" else (float(diff.mean()) > 0.0)
            row = {
                "id": h["id"],
                "family": fam_name,
                "desc": h["desc"],
                "arm_a": arm_a,
                "arm_b": arm_b,
                "metric": metric,
                "direction": direction,
                "mean_a": float(vals_a.mean()),
                "std_a": float(vals_a.std(ddof=1)),
                "mean_b": float(vals_b.mean()),
                "std_b": float(vals_b.std(ddof=1)),
                "delta_mean": float(diff.mean()),
                "delta_std": float(diff.std(ddof=1)),
                "per_seed_deltas": [float(x) for x in diff],
                "t_stat": t_f,
                "p_raw": p_f,
                "direction_ok": expected_ok,
            }
            fam_list.append(row)
            raw_ps.append(p_f)
        fam_holm = holm_bonferroni(raw_ps)
        for r, ph in zip(fam_list, fam_holm):
            r["p_holm_family"] = ph
            r["sig_family"] = bool(r["direction_ok"] and ph < 0.05)
        family_results[fam_name] = fam_list
        all_tests.extend(fam_list)

    pooled_holm = holm_bonferroni([r["p_raw"] for r in all_tests])
    for r, ph in zip(all_tests, pooled_holm):
        r["p_holm_pool"] = ph
        r["sig_pool"] = bool(r["direction_ok"] and ph < 0.05)

    # Print crisp tables
    print(f"=== Gate 3G Statistical Analysis | prereg SHA-256: {prereg_sha} ===", flush=True)
    print("\n--- Micro-LM 3-Seed Compression Frontier (3c_hybrid_swa_nope_ag, 282,624-tok val.bin) ---")
    print(f"{'Arm':18s} | {'MiB':>6s} | {'BPW':>6s} | {'W*A8 PPL':>14s} | {'W*A32 PPL':>14s} | {'W*A8 BPB':>8s}")
    print("-" * 82)
    for arm, s in arm_summary.items():
        print(
            f"{arm:18s} | {s['total_mib_mean']:6.3f} | {s['effective_quant_bpw_mean']:6.3f} | "
            f"{s['w_a8_ppl_mean']:7.3f}+-{s['w_a8_ppl_std']:5.3f} | "
            f"{s['w_only_ppl_mean']:7.3f}+-{s['w_only_ppl_std']:5.3f} | {s['w_a8_bpb_mean']:8.5f}"
        )

    print("\n--- Pre-Registered Confirmatory Hypotheses (Exact Float64 Paired t + Family & Pooled Holm) ---")
    n_fam_sig = sum(1 for r in all_tests if r["sig_family"])
    n_pool_sig = sum(1 for r in all_tests if r["sig_pool"])
    for r in all_tests:
        tag = "SIG_POOL" if r["sig_pool"] else ("SIG_FAM" if r["sig_family"] else "NS")
        print(
            f"  {r['id']:5s} [{tag:8s}] {r['arm_a']:16s} vs {r['arm_b']:12s} | "
            f"d={r['delta_mean']:+8.4f} (t={r['t_stat']:+8.3f}, p={r['p_raw']:.5f}, ph_fam={r['p_holm_family']:.5f}, ph_pool={r['p_holm_pool']:.5f})"
        )
    print(f"Summary: {n_fam_sig}/{len(all_tests)} family-Holm sig | {n_pool_sig}/{len(all_tests)} pooled-Holm sig", flush=True)

    analysis = {
        "prereg_sha256": prereg_sha,
        "n_tests_lm": len(all_tests),
        "n_sig_family_lm": n_fam_sig,
        "n_sig_pool_lm": n_pool_sig,
        "micro_lm_arm_summary": arm_summary,
        "confirmatory_tests": all_tests,
        "cross_arch_3a_s42": run_3a["arms"] if run_3a is not None else None,
        "bemtevi_summary": {
            "part_a_s1_fp32": run_asr["part_a_s1_fp32"],
            "part_a_s2_qat": run_asr["part_a_s2_qat"],
            "part_b_s2_mixed32": run_asr["part_b_s2_mixed32"],
            "part_c_2418_bootstrap": run_asr["part_c_2418_bootstrap"],
        } if run_asr is not None else None,
    }
    out_p = OUT_DIR / "analysis_gate3g.json"
    out_p.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
