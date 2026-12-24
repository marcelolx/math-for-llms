"""Machine-Enforced Pre-Registered Summarizer & Exact Float64 Holm-Bonferroni Engine for Gate 3C.

Strictly enforces Gate 3B+ audit guardrails:
  1. Loads ALL confirmatory hypothesis pairs EXCLUSIVELY from `results/phase3_gate3c/gate3c_prereg.json`.
  2. Computes & records the exact SHA-256 hash of `gate3c_prereg.json`.
  3. Verifies integrity across every loaded Gate 3C JSON: exact 282,624 val tokens / 1,143,021 val bytes,
     `peak_vram_mib < 3200`, `0` init parity mismatches, `0.00` causal prefix leak, chunk-stream parity `<1e-4`.
  4. Computes exact unrounded float64 paired t-tests and BOTH family-wise (A, B, C) AND pooled (m=19)
     Holm-Bonferroni adjusted p-values.
  5. Computes secondary W4A8 / RS1-CQ4 / E8-4bit and W4A8-FP32 gap statistics on the exact same Family A pairs.
  6. Emits `results/phase3_gate3c/analysis_gate3c.json` — the single source of truth for `GATE3C_REPORT.md`!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = ROOT / "results"
GATE3C_DIR = RESULTS_ROOT / "phase3_gate3c"
PREREG_PATH = GATE3C_DIR / "gate3c_prereg.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_stats_exact(arm_vals: list[float], base_vals: list[float]) -> dict:
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    if np.isnan(p_val):
        t_stat = 0.0
        p_val = 1.0
    return {
        "arm_per_seed": [round(float(v), 5) for v in a],
        "base_per_seed": [round(float(v), 5) for v in b],
        "diff_per_seed": [round(float(v), 5) for v in diff],
        "arm_mean": round(float(a.mean()), 4),
        "arm_std": round(float(a.std(ddof=1)), 4),
        "base_mean": round(float(b.mean()), 4),
        "base_std": round(float(b.std(ddof=1)), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "delta_std": round(float(diff.std(ddof=1)), 4),
        "t_stat": round(float(t_stat), 4),
        "p_value_raw": float(p_val),
        "p_value": round(float(p_val), 6),
    }


def holm_bonferroni_exact(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni on unrounded float64 p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        p_adj = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, p_adj)
        adj[name] = float(running_max)
    return adj


def extract_metric_pair(hyp: dict, loaded_arms: dict[str, list[dict]]) -> tuple[list[float], list[float]]:
    arm_items = loaded_arms[hyp["arm"]]
    base_items = loaded_arms[hyp["base"]]
    metric = hyp["metric"]

    if metric == "val_ppl":
        return [x["val_ppl"] for x in arm_items], [x["val_ppl"] for x in base_items]
    if metric == "w4a8_ppl":
        return [x["ptq"]["w4a8"]["val_ppl"] for x in arm_items], [x["ptq"]["w4a8"]["val_ppl"] for x in base_items]
    if metric == "w4a8_gap_ppl":
        return (
            [x["ptq"]["w4a8"]["val_ppl"] - x["val_ppl"] for x in arm_items],
            [x["ptq"]["w4a8"]["val_ppl"] - x["val_ppl"] for x in base_items],
        )
    if metric == "ttt_on_fp32_vs_off_fp32_ppl":
        return (
            [x["ttt_ablation"]["ttt_on_fp32"]["val_ppl"] for x in arm_items],
            [x["ttt_ablation"]["ttt_off_fp32"]["val_ppl"] for x in base_items],
        )
    if metric == "ttt_on_w4a8_vs_off_w4a8_ppl":
        return (
            [x["ttt_ablation"]["ttt_on_w4a8"]["val_ppl"] for x in arm_items],
            [x["ttt_ablation"]["ttt_off_w4a8"]["val_ppl"] for x in base_items],
        )
    if metric.startswith("mqar_acc_"):
        seq_t = metric.split("_")[-1]
        return (
            [x["eval_on"][seq_t]["acc_pct"] for x in arm_items],
            [x["eval_on"][seq_t]["acc_pct"] for x in base_items],
        )
    if metric.startswith("mqar_ttt_on_vs_off_"):
        seq_t = metric.split("_")[-1]
        return (
            [x["eval_on"][seq_t]["acc_pct"] for x in arm_items],
            [x["eval_off"][seq_t]["acc_pct"] for x in base_items],
        )
    raise ValueError(f"Unknown pre-registered metric: {metric}")


def summarize_gate3c() -> dict:
    assert PREREG_PATH.exists(), f"Missing pre-registration file: {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    seeds: list[int] = prereg["seeds"]

    # Load all pre-registered arms and verify integrity strictly
    loaded: dict[str, list[dict]] = {}
    integrity = {
        "prereg_path": str(PREREG_PATH),
        "prereg_sha256": prereg_sha,
        "gate3c_lm_runs_checked": 0,
        "gate3c_mqar_runs_checked": 0,
        "val_tokens_all_282624": True,
        "val_bytes_all_1143021": True,
        "max_vram_mib": 0.0,
        "max_init_mismatches": 0,
        "max_prefix_leak": 0.0,
        "max_chunk_stream_diff": 0.0,
    }

    for arm_name, spec in prereg["arms"].items():
        folder = RESULTS_ROOT / spec["source_dir"]
        items = []
        for s in seeds:
            f = folder / f"{arm_name}_s{s}.json"
            if not f.exists():
                raise FileNotFoundError(f"Missing required pre-registered run JSON: {f}")
            rec = json.loads(f.read_text(encoding="utf-8"))
            items.append(rec)

            if spec["source_dir"] == "phase3_gate3c":
                integrity["gate3c_lm_runs_checked"] += 1
                if rec.get("val_tokens") != 282624:
                    integrity["val_tokens_all_282624"] = False
                if rec.get("val_bytes") != 1143021:
                    integrity["val_bytes_all_1143021"] = False
                integrity["max_vram_mib"] = max(integrity["max_vram_mib"], float(rec.get("peak_vram_mib", 0.0)))
                integrity["max_init_mismatches"] = max(
                    integrity["max_init_mismatches"], int(rec.get("init_parity", {}).get("mismatches", 0))
                )
                vp = rec.get("verify_post_train", {})
                integrity["max_prefix_leak"] = max(integrity["max_prefix_leak"], float(vp.get("max_prefix_leak", 0.0)))
                integrity["max_chunk_stream_diff"] = max(
                    integrity["max_chunk_stream_diff"], float(vp.get("chunk_stream_max_diff", 0.0))
                )
            elif spec["source_dir"] == "phase3_gate3c/mqar":
                integrity["gate3c_mqar_runs_checked"] += 1
                integrity["max_vram_mib"] = max(integrity["max_vram_mib"], float(rec.get("peak_vram_mib", 0.0)))

        loaded[arm_name] = items

    assert integrity["val_tokens_all_282624"], "Integrity FAIL: val_tokens != 282624!"
    assert integrity["val_bytes_all_1143021"], "Integrity FAIL: val_bytes != 1143021!"
    assert integrity["max_vram_mib"] < 3200.0, f"Integrity FAIL: VRAM {integrity['max_vram_mib']} >= 3200!"
    assert integrity["max_init_mismatches"] == 0, "Integrity FAIL: init mismatches > 0!"
    assert integrity["max_prefix_leak"] < 1e-4, f"Integrity FAIL: prefix leak {integrity['max_prefix_leak']}!"
    assert integrity["max_chunk_stream_diff"] < 1e-4, f"Integrity FAIL: chunk stream diff {integrity['max_chunk_stream_diff']}!"

    # Arm-level aggregate summaries
    lm_summary: dict[str, dict] = {}
    mqar_summary: dict[str, dict] = {}
    for arm_name, spec in prereg["arms"].items():
        items = loaded[arm_name]
        if "mqar" in arm_name:
            entry = {
                "arch": items[0]["arch"],
                "params_m": items[0]["params_m"],
                "steps": items[0]["steps"],
                "train_sec_mean": round(float(np.mean([x["train_sec"] for x in items])), 1),
                "peak_vram_max": round(float(max(x["peak_vram_mib"] for x in items)), 1),
                "eval_on": {},
                "eval_off": {},
                "ttt_delta_pp": {},
            }
            for seq_t in ("256", "512", "1024"):
                accs = [x["eval_on"][seq_t]["acc_pct"] for x in items]
                nlls = [x["eval_on"][seq_t]["query_nll"] for x in items]
                entry["eval_on"][seq_t] = {
                    "acc_mean": round(float(np.mean(accs)), 3),
                    "acc_std": round(float(np.std(accs, ddof=1)), 3),
                    "nll_mean": round(float(np.mean(nlls)), 4),
                    "per_seed": accs,
                }
                if items[0].get("eval_off"):
                    accs_off = [x["eval_off"][seq_t]["acc_pct"] for x in items]
                    deltas = [a - b for a, b in zip(accs, accs_off)]
                    entry["eval_off"][seq_t] = {
                        "acc_mean": round(float(np.mean(accs_off)), 3),
                        "acc_std": round(float(np.std(accs_off, ddof=1)), 3),
                        "per_seed": accs_off,
                    }
                    entry["ttt_delta_pp"][seq_t] = {
                        "delta_mean": round(float(np.mean(deltas)), 3),
                        "delta_std": round(float(np.std(deltas, ddof=1)), 3),
                    }
            mqar_summary[arm_name] = entry
        else:
            ppls = [x["val_ppl"] for x in items]
            bpbs = [x["val_bpb"] for x in items]
            w4 = [x["ptq"]["w4a8"]["val_ppl"] for x in items]
            rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items]
            e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items]
            w4_gaps = [a - b for a, b in zip(w4, ppls)]
            tps = [x["train_tok_s"] for x in items if x.get("train_tok_s", 0) > 0]
            vram = [x["peak_vram_mib"] for x in items if x.get("peak_vram_mib", 0) > 0]

            ms_info = items[0].get("macs_and_state") or items[0].get("macs_per_tok", {})
            raw_params = items[0].get("params") or items[0].get("params_total") or int(round(items[0]["params_m"] * 1e6))
            raw_non_emb = items[0].get("non_emb_params") or items[0].get("params_non_emb") or 0
            entry = {
                "arch": items[0].get("arch", items[0].get("arm", "dense")),
                "params": int(raw_params),
                "params_m": items[0]["params_m"],
                "non_emb_m": round(raw_non_emb / 1e6, 4),
                "w4_weight_mib": round(items[0].get("w4_weight_mib", raw_params * 4.125 / 8.0 / 1048576.0), 3),
                "steps": items[0]["steps"],
                "total_tokens": items[0]["total_tokens"],
                "total_train_gmacs": items[0].get("total_train_gmacs"),
                "val_ppl_mean": round(float(np.mean(ppls)), 3),
                "val_ppl_std": round(float(np.std(ppls, ddof=1)), 3),
                "val_ppl_per_seed": ppls,
                "val_bpb_mean": round(float(np.mean(bpbs)), 5),
                "val_bpb_std": round(float(np.std(bpbs, ddof=1)), 5),
                "w4a8_ppl_mean": round(float(np.mean(w4)), 3),
                "w4a8_ppl_std": round(float(np.std(w4, ddof=1)), 3),
                "w4a8_gap_mean": round(float(np.mean(w4_gaps)), 3),
                "w4a8_gap_std": round(float(np.std(w4_gaps, ddof=1)), 3),
                "rs1_cq4_ppl_mean": round(float(np.mean(rs1)), 3),
                "e8_4bit_ppl_mean": round(float(np.mean(e8)), 3),
                "tok_s_mean": round(float(np.mean(tps)), 0) if tps else None,
                "peak_vram_max": round(float(max(vram)), 1) if vram else None,
            }
            if items[0].get("verify_post_train"):
                entry["seq_rel_l2_pct_mean"] = round(
                    float(np.mean([x["verify_post_train"]["exact_seq_rel_l2_pct"] for x in items])), 4
                )
                entry["val_subset_8k_seq_minus_par_ppl_mean"] = round(
                    float(np.mean([x["verify_post_train"]["val_subset_8k_seq_minus_par_ppl"] for x in items])), 4
                )
            if items[0].get("ttt_ablation"):
                off_f32 = [x["ttt_ablation"]["ttt_off_fp32"]["val_ppl"] for x in items]
                off_bpb = [x["ttt_ablation"]["ttt_off_fp32"]["val_bpb"] for x in items]
                off_w4 = [x["ttt_ablation"]["ttt_off_w4a8"]["val_ppl"] for x in items]
                entry["ttt_ablation_summary"] = {
                    "ttt_off_fp32_ppl_mean": round(float(np.mean(off_f32)), 3),
                    "ttt_off_fp32_ppl_std": round(float(np.std(off_f32, ddof=1)), 3),
                    "delta_on_minus_off_fp32_ppl": round(float(np.mean([a - b for a, b in zip(ppls, off_f32)])), 3),
                    "delta_on_minus_off_fp32_bpb": round(float(np.mean([a - b for a, b in zip(bpbs, off_bpb)])), 5),
                    "ttt_off_w4a8_ppl_mean": round(float(np.mean(off_w4)), 3),
                    "delta_on_minus_off_w4a8_ppl": round(float(np.mean([a - b for a, b in zip(w4, off_w4)])), 3),
                }
            if isinstance(ms_info, dict) and "state_by_T" in ms_info:
                entry["blocks_train_fwd_mmacs"] = round(ms_info["blocks_train_fwd_macs"] / 1e6, 2)
                entry["total_train_fwd_mmacs"] = round(ms_info["total_train_fwd_macs"] / 1e6, 2)
                entry["train_macs_per_tok_m"] = round(ms_info["train_macs_per_tok"] / 1e6, 2)
                entry["state_by_T"] = ms_info["state_by_T"]
            lm_summary[arm_name] = entry

    # Confirmatory Pre-Registered Hypothesis Tests (EXACT float64 family-wise AND pooled Holm!)
    confirmatory: dict[str, dict] = {}
    p_by_family: dict[str, dict[str, float]] = {}
    p_pooled: dict[str, float] = {}

    for hyp in prereg["confirmatory_hypotheses"]:
        hid = hyp["id"]
        fam = hyp["family"]
        a_vals, b_vals = extract_metric_pair(hyp, loaded)
        st = paired_stats_exact(a_vals, b_vals)
        confirmatory[hid] = {
            "family": fam,
            "description": hyp["description"],
            "arm": hyp["arm"],
            "base": hyp["base"],
            "metric": hyp["metric"],
            "lower_is_better": hyp["lower_is_better"],
            **st,
        }
        p_by_family.setdefault(fam, {})[hid] = st["p_value_raw"]
        p_pooled[hid] = st["p_value_raw"]

    holm_pooled = holm_bonferroni_exact(p_pooled)
    holm_family: dict[str, float] = {}
    for fam, pdict in p_by_family.items():
        holm_family.update(holm_bonferroni_exact(pdict))

    for hid, rec in confirmatory.items():
        rec["p_holm_family"] = round(holm_family[hid], 6)
        rec["p_holm_pooled"] = round(holm_pooled[hid], 6)
        rec["sig_family_005"] = bool(holm_family[hid] < 0.05)
        rec["sig_pooled_005"] = bool(holm_pooled[hid] < 0.05)

    # Secondary W4A8 & W4A8-FP32 gap tests on Family A pairs (explicitly marked secondary)
    secondary_ptq: dict[str, dict] = {}
    p_w4: dict[str, float] = {}
    p_gap: dict[str, float] = {}
    for hyp in prereg["confirmatory_hypotheses"]:
        if hyp["family"] != "A_LM_WikiText103":
            continue
        hid = hyp["id"]
        w4_h = dict(hyp, metric="w4a8_ppl")
        gap_h = dict(hyp, metric="w4a8_gap_ppl")
        a_w4, b_w4 = extract_metric_pair(w4_h, loaded)
        a_gap, b_gap = extract_metric_pair(gap_h, loaded)
        st_w4 = paired_stats_exact(a_w4, b_w4)
        st_gap = paired_stats_exact(a_gap, b_gap)
        secondary_ptq[f"{hid}_w4a8"] = {"arm": hyp["arm"], "base": hyp["base"], **st_w4}
        secondary_ptq[f"{hid}_w4gap"] = {"arm": hyp["arm"], "base": hyp["base"], **st_gap}
        p_w4[f"{hid}_w4a8"] = st_w4["p_value_raw"]
        p_gap[f"{hid}_w4gap"] = st_gap["p_value_raw"]
    hw4 = holm_bonferroni_exact(p_w4)
    hgap = holm_bonferroni_exact(p_gap)
    for k, v in hw4.items():
        secondary_ptq[k]["p_holm_w4"] = round(v, 6)
    for k, v in hgap.items():
        secondary_ptq[k]["p_holm_gap"] = round(v, 6)

    # Optional latency/memory scaling table
    lat_path = GATE3C_DIR / "latency_memory_scaling.json"
    latency_scaling = json.loads(lat_path.read_text(encoding="utf-8")) if lat_path.exists() else None

    out = {
        "integrity": integrity,
        "lm_summary": lm_summary,
        "mqar_summary": mqar_summary,
        "confirmatory_tests": confirmatory,
        "secondary_ptq_tests": secondary_ptq,
        "latency_memory_scaling": latency_scaling,
        "post_hoc": {},
    }
    out_path = GATE3C_DIR / "analysis_gate3c.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Pretty console report
    print("\n================ PHASE 3 GATE 3C — MACHINE-ENFORCED SUMMARY ================", flush=True)
    print(f"Pre-reg SHA-256: {prereg_sha}", flush=True)
    print(
        f"Integrity: LM={integrity['gate3c_lm_runs_checked']} MQAR={integrity['gate3c_mqar_runs_checked']} "
        f"| val282624={integrity['val_tokens_all_282624']} | maxVRAM={integrity['max_vram_mib']} MiB "
        f"| initMis={integrity['max_init_mismatches']} | maxLeak={integrity['max_prefix_leak']:.1e} "
        f"| maxChunkDiff={integrity['max_chunk_stream_diff']:.2e}\n",
        flush=True,
    )

    print("--- WikiText-103 3-Seed LM Table (282,624 val tok) ---", flush=True)
    for name, e in lm_summary.items():
        ttt_str = ""
        if "ttt_ablation_summary" in e:
            ts = e["ttt_ablation_summary"]
            ttt_str = f" | TTT-Off={ts['ttt_off_fp32_ppl_mean']:.3f} (Δ={ts['delta_on_minus_off_fp32_ppl']:+.3f})"
        print(
            f"  {name:24s} | {e['params_m']:6.3f}M | st={e['steps']:4d} | FP32={e['val_ppl_mean']:6.3f}±{e['val_ppl_std']:.3f} "
            f"(bpb={e['val_bpb_mean']:.5f}) | W4A8={e['w4a8_ppl_mean']:6.3f} (gap=+{e['w4a8_gap_mean']:.3f}) "
            f"RS1={e['rs1_cq4_ppl_mean']:6.3f} E8={e['e8_4bit_ppl_mean']:6.3f}{ttt_str}",
            flush=True,
        )

    print("\n--- MQAR Exact-Match Recall Table (T=256 -> 512 -> 1024, 3 seeds) ---", flush=True)
    for name, e in mqar_summary.items():
        e256, e512, e1024 = e["eval_on"]["256"], e["eval_on"]["512"], e["eval_on"]["1024"]
        off_str = ""
        if e["eval_off"]:
            off_str = (
                f" | TTT-Off: {e['eval_off']['256']['acc_mean']:5.1f}% / "
                f"{e['eval_off']['512']['acc_mean']:5.1f}% / {e['eval_off']['1024']['acc_mean']:5.1f}%"
            )
        print(
            f"  {name:24s} | {e['params_m']:5.3f}M | T256={e256['acc_mean']:6.2f}±{e256['acc_std']:4.2f}% "
            f"| T512={e512['acc_mean']:6.2f}±{e512['acc_std']:4.2f}% "
            f"| T1024={e1024['acc_mean']:6.2f}±{e1024['acc_std']:4.2f}%{off_str}",
            flush=True,
        )

    print("\n--- Pre-Registered Confirmatory Tests (m_total=19, Family-wise & Pooled Holm) ---", flush=True)
    for hid, r in confirmatory.items():
        sig = "SIG_POOL" if r["sig_pooled_005"] else ("SIG_FAM" if r["sig_family_005"] else "ns")
        print(
            f"  {hid:5s} [{r['family'][:10]:10s}] {r['arm']:22s} vs {r['base']:22s} "
            f"| Δ={r['delta_mean']:+8.3f} | p={r['p_value']:.5f} | ph_fam={r['p_holm_family']:.5f} | ph_pool={r['p_holm_pooled']:.5f} [{sig}]",
            flush=True,
        )

    print(f"\nSaved analysis artifact to {out_path}", flush=True)
    return out


if __name__ == "__main__":
    summarize_gate3c()
