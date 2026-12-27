"""Phase 5 — Gate 5M Master Orchestrator, Pre-Registration Enforcer, and OOD Scaling Analyzer.

Enforces `phase5/gate5m_prereg.json` (git-committed BEFORE MPS training & SHA-256 verified!) across:
  - Stage `track1`    : Track 5M.1 Scaling Law (`12.8M -> 28.6M -> 58.8M`) + Multi-Stream
                        (`arXiv:2605.12460`) continuous-patch prefill->decode + 4K & 8K latency
  - Stage `track2`    : Track 5M.2 Leak-Free Commercial-Safe PT-BR Neural Rescorer Bake-Off + Export
  - Stage `summarize` : Complete scaling-law deltas, unseen-2g/rare-2g OOD bucket breakdown on
                        `val.bin` & `test.bin`, Multi-Stream & 4K/8K latency tables, and PT-BR summary!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from math_for_llms.phase3.analyze_gate3f import build_split_ngram_train_counts
from math_for_llms.phase3.eval_suite import resolve_data_dir
from math_for_llms.phase5.gate5m_model import dump_json_strict

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5m_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5m_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5m"
TRAIN_SCALE_SCRIPT = Path(__file__).resolve().parent / "gate5m_train_scale.py"
PTBR_SCRIPT = Path(__file__).resolve().parent / "gate5m_ptbr.py"


def verify_prereg() -> tuple[dict, str]:
    assert PREREG_PATH.exists(), f"Missing pre-registration: {PREREG_PATH}"
    assert PREREG_SHA_PATH.exists(), f"Missing pre-registration SHA-256: {PREREG_SHA_PATH}"
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    assert actual == expected, f"PREREG SHA-256 MISMATCH! expected={expected}, actual={actual}"
    return json.loads(PREREG_PATH.read_text(encoding="utf-8")), actual


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_track1(prereg: dict, overwrite: bool = False) -> None:
    ov = ["--overwrite"] if overwrite else []
    # 1. Small anchor (12.81M, 1 seed 42, 1,500 st)
    run_cmd([
        sys.executable, str(TRAIN_SCALE_SCRIPT),
        "--arm", "5m_small_champ", "--seed", "42", "--steps", "1500", *ov,
    ])
    # 2. Medium (28.32M dense vs 28.65M champ_g6, 2 seeds 42, 43, 1,500 st)
    for arm in ("5m_med_dense", "5m_med_champ_g6"):
        for seed in prereg["track_5m1"]["medium_seeds"]:
            run_cmd([
                sys.executable, str(TRAIN_SCALE_SCRIPT),
                "--arm", arm, "--seed", str(seed), "--steps", "1500", *ov,
            ])
    # 3. Large (58.34M dense vs 58.81M champ_g6, 2 seeds 42, 43, 1,500 st)
    for arm in ("5m_lrg_dense", "5m_lrg_champ_g6"):
        for seed in prereg["track_5m1"]["large_seeds"]:
            extra = list(ov)
            if seed == 42:
                extra.append("--run-latency")
            if arm == "5m_lrg_champ_g6" and seed == 42:
                extra.extend(["--run-multimodal", "--save-fp16-audit-ckpt"])
            run_cmd([
                sys.executable, str(TRAIN_SCALE_SCRIPT),
                "--arm", arm, "--seed", str(seed), "--steps", "1500", *extra,
            ])


def run_track2(prereg: dict, overwrite: bool = False) -> None:
    ov = ["--overwrite"] if overwrite else []
    steps = str(prereg["track_5m2"]["steps"])
    run_cmd([sys.executable, str(PTBR_SCRIPT), "--stage", "all", "--steps", steps, *ov])


def _ood_bucket_delta(champ_nlls: list[np.ndarray], dense_nlls: list[np.ndarray], counts: dict[str, np.ndarray]) -> dict:
    c2 = counts["x_2gram_count"]
    c3 = counts["x_3gram_count"]
    not_t0 = ~counts["is_t0"]
    buckets = {
        "ng2_unseen_t_gt_0": (c2 == 0) & not_t0,
        "ng2_rare_1_5": (c2 >= 1) & (c2 <= 5),
        "ng2_mid_6_50": (c2 >= 6) & (c2 <= 50),
        "ng2_freq_gt50": (c2 > 50),
        "ng3_unseen_0": (c3 == 0),
        "ng3_seen_gt0": (c3 > 0),
    }
    out = {}
    for bname, mask in buckets.items():
        c_vals = [float(a[mask].mean()) for a in champ_nlls]
        d_vals = [float(b[mask].mean()) for b in dense_nlls]
        deltas = [cv - dv for cv, dv in zip(c_vals, d_vals)]
        out[bname] = {
            "frac_tokens": round(float(mask.mean()), 4),
            "champ_mean": round(float(np.mean(c_vals)), 5),
            "dense_mean": round(float(np.mean(d_vals)), 5),
            "delta_mean": round(float(np.mean(deltas)), 5),
            "per_seed_delta": [round(x, 5) for x in deltas],
        }
    return out


def summarize_all(prereg: dict, sha: str) -> dict:
    print(f"\n=== Gate 5M Complete Summary (Prereg SHA-256: {sha[:16]}...) ===", flush=True)
    # 1. Track 5M.1 scaling summary
    scale_arms = [
        ("5m_small_champ", [42]),
        ("5m_med_dense", prereg["track_5m1"]["medium_seeds"]),
        ("5m_med_champ_g6", prereg["track_5m1"]["medium_seeds"]),
        ("5m_lrg_dense", prereg["track_5m1"]["large_seeds"]),
        ("5m_lrg_champ_g6", prereg["track_5m1"]["large_seeds"]),
    ]
    t1_arms: dict = {}
    for arm, seeds in scale_arms:
        files = [OUT_DIR / f"{arm}_s{s}.json" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        items = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        vp = [x["val_ppl"] for x in items]
        vb = [x["val_bpb"] for x in items]
        tp = [x["test_eval"]["fp32"]["val_ppl"] for x in items]
        w4_k = "w4a8_all" if "w4a8_all" in items[0]["ptq"] else "w4a8"
        w4 = [x["ptq"][w4_k]["val_ppl"] for x in items]
        e8_k = "e8_4bit_all4" if "e8_4bit_all4" in items[0]["ptq"] else "e8_4bit"
        e8 = [x["ptq"][e8_k]["val_ppl"] for x in items]
        wf_w4 = [x["weight_fold_eval"]["ptq_bias_fp16"]["w4a8_all"]["val_ppl"] for x in items] if items[0].get("weight_fold_eval") else None
        on_off = [x["engram_ablation"]["delta_on_minus_off_ppl"] for x in items] if items[0].get("engram_ablation") else None
        t1_arms[arm] = {
            "seeds": seeds,
            "active_params_m": items[0]["active_params_m"],
            "total_params_m": items[0]["total_params_m"],
            "engram_table_to_active_ratio": items[0]["engram_table_to_active_ratio"],
            "deployed_w4_ram4_mib": items[0]["deployed_bytes"]["total_w4_ram4_mib"],
            "train_gmacs": items[0]["total_train_gmacs"],
            "kv_4k_fp16_kib": items[0]["accounting"]["state_by_T"]["4096"]["total_state_fp16_kib"],
            "kv_8k_fp16_kib": items[0]["accounting"]["state_by_T"]["8192"]["total_state_fp16_kib"],
            "val_ppl_mean": round(float(np.mean(vp)), 3),
            "val_ppl_per_seed": vp,
            "val_bpb_mean": round(float(np.mean(vb)), 5),
            "test_ppl_mean": round(float(np.mean(tp)), 3),
            "test_ppl_per_seed": tp,
            "w4_all_mean": round(float(np.mean(w4)), 3),
            "wf_w4_mean": round(float(np.mean(wf_w4)), 3) if wf_w4 else None,
            "e8_4bit_mean": round(float(np.mean(e8)), 3),
            "engram_on_minus_off_mean": round(float(np.mean(on_off)), 3) if on_off else None,
            "peak_vram_mib_max": round(max(float(x["peak_vram_mib"]) for x in items), 1),
            "train_tok_s_mean": round(float(np.mean([x["train_tok_s"] for x in items])), 0),
            "max_prefix_leak": max(float(x["verify_trained"]["max_prefix_leak"]) for x in items),
            "max_kv_decode_diff": max(float(x["verify_trained"]["max_kv_decode_diff"]) for x in items),
            "max_weight_fold_diff": max(float(x["verify_trained"]["max_weight_fold_diff"]) for x in items),
        }
        print(
            f"  {arm:18s} | act={items[0]['active_params_m']:5.2f}M | val={t1_arms[arm]['val_ppl_mean']:6.3f} "
            f"| test={t1_arms[arm]['test_ppl_mean']:6.3f} | W4={t1_arms[arm]['w4_all_mean']:6.3f} "
            f"| E8={t1_arms[arm]['e8_4bit_mean']:6.3f} | RAM={t1_arms[arm]['peak_vram_mib_max']:.0f}MiB",
            flush=True,
        )

    # Scaling deltas (Champ_g6 - Dense at Small(ref Gate 3F), Medium, Large)
    scaling_deltas: dict = {
        "small_12.8M_anchor_check": {
            "gate3f_ref_val_ppl": 40.899,
            "gate3f_ref_dense_val_ppl": 43.576,
            "gate5m_anchor_val_ppl": t1_arms.get("5m_small_champ", {}).get("val_ppl_mean"),
            "anchor_diff_vs_3f": round(t1_arms["5m_small_champ"]["val_ppl_mean"] - 40.899, 3) if "5m_small_champ" in t1_arms else None,
            "delta_val_ppl_vs_dense_3f": round(40.899 - 43.576, 3),
        }
    }
    for tier, dk, ck in [("medium_28.6M", "5m_med_dense", "5m_med_champ_g6"), ("large_58.8M", "5m_lrg_dense", "5m_lrg_champ_g6")]:
        if dk in t1_arms and ck in t1_arms:
            d, c = t1_arms[dk], t1_arms[ck]
            scaling_deltas[tier] = {
                "delta_val_ppl": round(c["val_ppl_mean"] - d["val_ppl_mean"], 3),
                "delta_val_ppl_pct": round(100.0 * (c["val_ppl_mean"] - d["val_ppl_mean"]) / d["val_ppl_mean"], 2),
                "delta_test_ppl": round(c["test_ppl_mean"] - d["test_ppl_mean"], 3),
                "delta_w4_all_ppl": round(c["w4_all_mean"] - d["w4_all_mean"], 3),
                "delta_e8_4bit_ppl": round(c["e8_4bit_mean"] - d["e8_4bit_mean"], 3),
                "kv_4k_reduction_x": round(d["kv_4k_fp16_kib"] / c["kv_4k_fp16_kib"], 2),
                "kv_8k_reduction_x": round(d["kv_8k_fp16_kib"] / c["kv_8k_fp16_kib"], 2),
                "train_gmac_ratio": round(c["train_gmacs"] / d["train_gmacs"], 5),
            }

    # 2. OOD unseen-2g / rare-2g / unseen-3g bucket breakdown for Medium & Large on val.bin & test.bin
    nll_dir = OUT_DIR / "scratch_nlls"
    ood_buckets: dict = {}
    if nll_dir.exists():
        data_dir = resolve_data_dir(None)
        val_counts = build_split_ngram_train_counts(data_dir, "val.bin", seq_len=256, batch_size=16)
        test_counts = build_split_ngram_train_counts(data_dir, "test.bin", seq_len=256, batch_size=16)
        for tier, dk, ck, seeds in [
            ("medium", "5m_med_dense", "5m_med_champ_g6", prereg["track_5m1"]["medium_seeds"]),
            ("large", "5m_lrg_dense", "5m_lrg_champ_g6", prereg["track_5m1"]["large_seeds"]),
        ]:
            v_c = [nll_dir / f"{ck}_s{s}.npy" for s in seeds]
            v_d = [nll_dir / f"{dk}_s{s}.npy" for s in seeds]
            t_c = [nll_dir / f"{ck}_s{s}_test.npy" for s in seeds]
            t_d = [nll_dir / f"{dk}_s{s}_test.npy" for s in seeds]
            if all(p.exists() for p in v_c + v_d):
                ood_buckets[f"{tier}_val"] = _ood_bucket_delta([np.load(str(p)) for p in v_c], [np.load(str(p)) for p in v_d], val_counts)
            if all(p.exists() for p in t_c + t_d):
                ood_buckets[f"{tier}_test"] = _ood_bucket_delta([np.load(str(p)) for p in t_c], [np.load(str(p)) for p in t_d], test_counts)

    # 3. Multi-Stream & 4K/8K latency summary from Large s42 JSONs
    lrg_c_p = OUT_DIR / "5m_lrg_champ_g6_s42.json"
    lrg_d_p = OUT_DIR / "5m_lrg_dense_s42.json"
    multimodal_summary = json.loads(lrg_c_p.read_text())["multimodal_prefill_to_decode"] if lrg_c_p.exists() else {}
    latency_summary = {}
    if lrg_d_p.exists():
        latency_summary["5m_lrg_dense_s42"] = json.loads(lrg_d_p.read_text()).get("latency_4k_8k", {})
    if lrg_c_p.exists():
        latency_summary["5m_lrg_champ_g6_s42"] = json.loads(lrg_c_p.read_text()).get("latency_4k_8k", {})

    # 4. Track 5M.2 PT-BR summary
    ptbr_summary: dict = {}
    pd_p = OUT_DIR / "5m_ptbr_dense_s42.json"
    pc_p = OUT_DIR / "5m_ptbr_champ_g6_s42.json"
    if pd_p.exists() and pc_p.exists():
        pd = json.loads(pd_p.read_text(encoding="utf-8"))
        pc = json.loads(pc_p.read_text(encoding="utf-8"))
        ptbr_summary = {
            "dense": {
                "active_params_m": pd["active_params_m"],
                "deployed_w4_mib": pd["deployed_bytes"]["total_w4_ram4_mib"],
                "val_ppl_fp32": pd["val_ppl"],
                "val_ppl_w4a8": pd["ptq"]["w4a8"]["val_ppl"],
                "proper_noun_nll": pd["proper_noun_nll"],
                "proper_noun_ppl": pd["proper_noun_ppl"],
                "diacritic_nll": pd["diacritic_nll"],
                "digit_nll": pd["digit_nll"],
                "cpu_8hyp_T32_ms": pd["cpu_nbest_rescoring_latency"]["8hyp_T32"]["median_ms_per_8hyp_batch"],
                "cpu_8hyp_T64_ms": pd["cpu_nbest_rescoring_latency"]["8hyp_T64"]["median_ms_per_8hyp_batch"],
            },
            "champ_g6": {
                "active_params_m": pc["active_params_m"],
                "total_params_m": pc["total_params_m"],
                "deployed_w4_ram4_mib": pc["deployed_bytes"]["total_w4_ram4_mib"],
                "val_ppl_fp32": pc["val_ppl"],
                "val_ppl_w4a8_all": pc["ptq"]["w4a8_all"]["val_ppl"],
                "val_ppl_wf_w4a8_all": pc["weight_fold_eval"]["w4a8_all"]["val_ppl"],
                "val_ppl_e8_4bit_all4": pc["ptq"]["e8_4bit_all4"]["val_ppl"],
                "engram_on_minus_off_ppl": pc["engram_ablation"]["delta_on_minus_off_ppl"],
                "proper_noun_nll": pc["proper_noun_nll"],
                "proper_noun_ppl": pc["proper_noun_ppl"],
                "diacritic_nll": pc["diacritic_nll"],
                "digit_nll": pc["digit_nll"],
                "cpu_8hyp_T32_ms": pc["cpu_nbest_rescoring_latency"]["8hyp_T32"]["median_ms_per_8hyp_batch"],
                "cpu_8hyp_T64_ms": pc["cpu_nbest_rescoring_latency"]["8hyp_T64"]["median_ms_per_8hyp_batch"],
                "compact_export": pc["compact_export"],
            },
            "deltas_champ_minus_dense": {
                "val_ppl_fp32": round(pc["val_ppl"] - pd["val_ppl"], 3),
                "val_ppl_w4_all": round(pc["ptq"]["w4a8_all"]["val_ppl"] - pd["ptq"]["w4a8"]["val_ppl"], 3),
                "proper_noun_nll": round(pc["proper_noun_nll"] - pd["proper_noun_nll"], 5),
                "proper_noun_ppl": round(pc["proper_noun_ppl"] - pd["proper_noun_ppl"], 3),
                "diacritic_nll": round(pc["diacritic_nll"] - pd["diacritic_nll"], 5),
                "digit_nll": round(pc["digit_nll"] - pd["digit_nll"], 5),
            },
        }
        print(
            f"\n  [Track 5M.2 PT-BR] champ_g6 vs dense: "
            f"val_ppl={pc['val_ppl']:.3f} vs {pd['val_ppl']:.3f} ({ptbr_summary['deltas_champ_minus_dense']['val_ppl_fp32']:+.3f}) | "
            f"W4-all={pc['ptq']['w4a8_all']['val_ppl']:.3f} vs {pd['ptq']['w4a8']['val_ppl']:.3f} | "
            f"prop_noun_ppl={pc['proper_noun_ppl']:.3f} vs {pd['proper_noun_ppl']:.3f}",
            flush=True,
        )

    summary = {
        "prereg_sha256": sha,
        "track_5m1_arms": t1_arms,
        "track_5m1_scaling_deltas": scaling_deltas,
        "track_5m1_ood_buckets": ood_buckets,
        "track_5m1_multimodal": multimodal_summary,
        "track_5m1_latency_4k_8k": latency_summary,
        "track_5m2_ptbr": ptbr_summary,
    }
    dump_json_strict(OUT_DIR / "summary_gate5m.json", summary)
    print(f"\nSaved complete Gate 5M summary -> {OUT_DIR / 'summary_gate5m.json'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["track1", "track2", "summarize", "all"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    prereg, sha = verify_prereg()
    if args.stage in ("track1", "all"):
        run_track1(prereg, overwrite=args.overwrite)
    if args.stage in ("track2", "all"):
        run_track2(prereg, overwrite=args.overwrite)
    if args.stage in ("summarize", "all"):
        summarize_all(prereg, sha)


if __name__ == "__main__":
    main()
