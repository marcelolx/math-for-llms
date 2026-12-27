"""Complete Phase 5 — Gate 5A Post-Run Analysis (`analyze_gate5a.py`).

Produces `results/phase5_gate5a/analysis_gate5a.json`:
  1. Global integrity audit across all 5A.1/5A.2/5A.3/5A.4 JSONs (exact 282,624 val & 323,584 test tok,
     0.00 causal leak, < 3e-5 streaming & weight-fold & CatBranch merge parity, < 3,200 MiB VRAM).
  2. 5A.1 3-seed aggregate table + unseen-2g/rare-2g/unseen-3g/LOSO hard10% OOD breakdown on BOTH
     `val.bin` and disjoint `test.bin` (anchored to `5a_champ_g2`, exact non-overlapping train counts!).
  3. 5A.2 3-seed compression frontier table (RTN, Rel-FKL, Calibrated E8, 2-Stage Blockwise GSQ,
     Exact DP MCKP `{2,4,8}`-bit at `13.50 MiB` & `12.50 MiB` total deployed bytes, `val.bin` + `test.bin` + top-1).
  4. 5A.3 3-seed continual adaptation Pareto frontier (Direct FT, WiSE-FT, Freeze-Slow, Catalyzed 2612.34081,
     Sequential Control, CatBranch-Merge across `lam in {0.25, 0.50, 0.75, 1.0}`).
  5. 5A.4 3-seed Unified "20W Brain" aggregate table (`0.00e+00` LM interference, ID4/OOD8 FP32/INT8/W4+INT8,
     intra-chunk overwrite stress, gate-0 verbatim bypass, H1 ablation, GPU/CPU latency).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from math_for_llms.phase3.analyze_gate3f import (
    build_split_ngram_train_counts,
    run_bucket_suite,
)
from math_for_llms.phase3.eval_suite import resolve_data_dir

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5a"
SEEDS = [42, 43, 44]


def _m_sd(vals: list[float], dec: int = 3) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), dec), "std": round(float(a.std(ddof=1)), dec)}


def analyze_all() -> dict[str, Any]:
    win = json.loads((OUT_DIR / "5a1_winner.json").read_text(encoding="utf-8"))
    winner_arm = win["winner_arm"]
    summary = json.loads((OUT_DIR / "summary_gate5a.json").read_text(encoding="utf-8"))

    # 1. 5A.1 Aggregates + Integrity + OOD N-gram Breakdown
    arms_5a1 = ["5a_champ_g2", "5a_champ_g6", "5a_champ_g6_noag"]
    agg_5a1: dict[str, Any] = {}
    max_vram_all = 0.0
    max_leak_all = 0.0
    max_kv_all = 0.0
    max_wf_all = 0.0

    for arm in arms_5a1:
        items = [json.loads((OUT_DIR / f"{arm}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
        for x in items:
            assert x["val_tokens"] == 282624 and x["val_bytes"] == 1143021
            assert x["test_eval"]["fp32"]["val_tokens"] == 323584
            max_vram_all = max(max_vram_all, float(x["peak_vram_mib"]))
            max_leak_all = max(max_leak_all, float(x["verify_trained"]["max_prefix_leak"]))
            max_kv_all = max(max_kv_all, float(x["verify_trained"]["max_kv_decode_diff"]))
            max_wf_all = max(max_wf_all, float(x["verify_trained"]["max_weight_fold_diff"]))

        wf_w4 = None
        if items[0].get("weight_fold_eval"):
            wf_w4 = _m_sd([x["weight_fold_eval"]["ptq_bias_fp16"]["w4a8_all"]["val_ppl"] for x in items])

        fp_vals = [x["val_ppl"] for x in items]
        w4_vals = [x["ptq"]["w4a8_all"]["val_ppl"] for x in items]
        rel_nat_w4 = [float(np.log(w / f)) for w, f in zip(w4_vals, fp_vals)]

        agg_5a1[arm] = {
            "active_params_m": items[0]["active_params_m"],
            "total_params_m": items[0]["total_params_m"],
            "deployed_bytes": items[0]["deployed_bytes"],
            "train_fwd_macs": items[0]["accounting"]["total_train_fwd_macs"],
            "kv_4k_fp16_kib": items[0]["accounting"]["state_by_T"]["4096"]["total_state_fp16_kib"],
            "val_ppl": _m_sd(fp_vals),
            "val_bpb": _m_sd([x["val_bpb"] for x in items], 5),
            "test_ppl": _m_sd([x["test_eval"]["fp32"]["val_ppl"] for x in items]),
            "w4a8_ram8": _m_sd([x["ptq"]["w4a8_ram8"]["val_ppl"] for x in items]),
            "w4a8_all": _m_sd(w4_vals),
            "wf_w4a8_all": wf_w4,
            "rs1_cq4_all4": _m_sd([x["ptq"]["rs1_cq4_all4"]["val_ppl"] for x in items]),
            "e8_4bit_all4": _m_sd([x["ptq"]["e8_4bit_all4"]["val_ppl"] for x in items]),
            "w4_rel_nat_gap": _m_sd(rel_nat_w4, 5),
            "engram_off_val_ppl": _m_sd([x["engram_ablation"]["engram_off_ppl"] for x in items]),
            "engram_on_minus_off": _m_sd([x["engram_ablation"]["delta_on_minus_off_ppl"] for x in items]),
            "train_tok_s": _m_sd([x["train_tok_s"] for x in items], 0),
            "max_vram_mib": round(max(float(x["peak_vram_mib"]) for x in items), 1),
        }

    # Unseen-2g / Rare-2g / Unseen-3g / LOSO hard10% OOD breakdown on val.bin & test.bin!
    data_dir = resolve_data_dir(None)
    nll_dir = OUT_DIR / "scratch_nlls"
    ood_buckets = {}
    if nll_dir.exists():
        val_counts = build_split_ngram_train_counts(data_dir, "val.bin", 256, 16)
        test_counts = build_split_ngram_train_counts(data_dir, "test.bin", 256, 16)
        ood_buckets = {
            "val_vs_g2": run_bucket_suite(["5a_champ_g6", "5a_champ_g6_noag"], "5a_champ_g2", SEEDS, nll_dir, val_counts, ""),
            "test_vs_g2": run_bucket_suite(["5a_champ_g6", "5a_champ_g6_noag"], "5a_champ_g2", SEEDS, nll_dir, test_counts, "_test"),
        }

    # 2. 5A.2 Compression Frontier Aggregates
    runs_5a2 = [json.loads((OUT_DIR / f"5a2_{winner_arm}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    max_vram_all = max(max_vram_all, max(float(r["peak_vram_mib"]) for r in runs_5a2))
    agg_5a2: dict[str, Any] = {}
    for arm in runs_5a2[0]["arms"].keys():
        agg_5a2[arm] = {
            "backbone_mib": runs_5a2[0]["arms"][arm]["meta"]["backbone_mib"],
            "engram_int4_mib": runs_5a2[0]["arms"][arm]["meta"]["engram_table_mib"],
            "total_deployed_mib": runs_5a2[0]["arms"][arm]["meta"]["total_deployed_mib"],
            "backbone_avg_code_bpw": runs_5a2[0]["arms"][arm]["meta"]["backbone_avg_code_bpw"],
            "val_ppl": _m_sd([r["arms"][arm]["val"]["ppl"] for r in runs_5a2]),
            "val_bpb": _m_sd([r["arms"][arm]["val"]["bpb"] for r in runs_5a2], 5),
            "top1_agree_pct": _m_sd([r["arms"][arm]["val"]["top1_agree_pct"] for r in runs_5a2], 3),
            "test_ppl": _m_sd([r["arms"][arm]["test"]["ppl"] for r in runs_5a2]),
        }

    # 3. 5A.3 Continual Adaptation Pareto Aggregates
    runs_5a3 = [json.loads((OUT_DIR / f"5a3_{winner_arm}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    max_vram_all = max(max_vram_all, max(float(r["peak_vram_mib"]) for r in runs_5a3))
    max_cat_merge = max(float(r["catbranch_merge_parity_diff"]) for r in runs_5a3)
    agg_5a3: dict[str, Any] = {}
    for arm in runs_5a3[0]["arms"].keys():
        entry: dict[str, Any] = {
            "domain_val_ppl": _m_sd([r["arms"][arm]["domain_val_ppl"] for r in runs_5a3]),
            "domain_test_ppl": _m_sd([r["arms"][arm]["domain_test_ppl"] for r in runs_5a3]),
            "val_ppl": _m_sd([r["arms"][arm]["val_ppl"] for r in runs_5a3]),
            "val_forgetting_delta": _m_sd([r["arms"][arm]["val_forgetting_delta"] for r in runs_5a3]),
            "test_ppl": _m_sd([r["arms"][arm]["test_ppl"] for r in runs_5a3]),
        }
        if "domain_test_w4_ppl" in runs_5a3[0]["arms"][arm]:
            entry["domain_test_w4_ppl"] = _m_sd([r["arms"][arm]["domain_test_w4_ppl"] for r in runs_5a3])
            entry["val_w4_ppl"] = _m_sd([r["arms"][arm]["val_w4_ppl"] for r in runs_5a3])
        agg_5a3[arm] = entry

    # 4. 5A.4 Unified "20W Brain" Aggregates
    runs_5a4 = [json.loads((OUT_DIR / f"5a4_unified_{winner_arm}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    max_vram_all = max(max_vram_all, max(float(r["peak_vram_mib"]) for r in runs_5a4))
    max_lm_interf = max(float(r["lm_interference"]["lm_mem_off_logit_diff"]) for r in runs_5a4)
    agg_5a4: dict[str, Any] = {}
    for ev_key in runs_5a4[0]["evals"].keys():
        if ev_key == "intra_chunk_overwrite_int8":
            agg_5a4[ev_key] = {
                "intra_new_acc": _m_sd([r["evals"][ev_key]["intra_new_acc"] for r in runs_5a4], 2),
                "intra_stale_rate": _m_sd([r["evals"][ev_key]["intra_stale_rate"] for r in runs_5a4], 2),
            }
        else:
            agg_5a4[ev_key] = {
                m: _m_sd([r["evals"][ev_key][m] for r in runs_5a4], 2)
                for m in ("gist_all_acc", "gist_static_acc", "gist_overwrite_acc", "stale_fact_rate", "verbatim_em_acc", "local_acc", "gate_f1")
            }

    out = {
        "prereg_sha256": summary["prereg_sha256"],
        "winner_5a1": win,
        "integrity": {
            "max_vram_mib_all_stages": round(max_vram_all, 1),
            "vram_under_3200": bool(max_vram_all < 3200.0),
            "max_causal_prefix_leak": max_leak_all,
            "max_kv_decode_diff": max_kv_all,
            "max_weight_fold_diff": max_wf_all,
            "max_catbranch_merge_diff": max_cat_merge,
            "max_unified_lm_mem_off_diff": max_lm_interf,
        },
        "subgate_5a1": agg_5a1,
        "subgate_5a1_ood_buckets": ood_buckets,
        "subgate_5a2": agg_5a2,
        "subgate_5a3": agg_5a3,
        "subgate_5a4": agg_5a4,
        "subgate_5a4_store_accounting": runs_5a4[0]["store_accounting"],
        "subgate_5a4_h1_ablation_s42": runs_5a4[0]["h1_ablation_s42"],
        "subgate_5a4_latency_s42": runs_5a4[0]["latency_s42"],
        "hypotheses_summary": {
            "n_total": summary["n_hypotheses"],
            "n_sig_family": summary["n_sig_family"],
            "n_sig_pooled": summary["n_sig_pooled"],
            "hypotheses": summary["hypotheses"],
        },
    }
    out_p = OUT_DIR / "analysis_gate5a.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved complete Gate 5A analysis -> {out_p}", flush=True)
    return out


if __name__ == "__main__":
    analyze_all()
