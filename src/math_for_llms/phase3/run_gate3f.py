"""Master Orchestrator & Machine-Enforced Pre-Registration Summarizer for Phase 3 — Gate 3F.

Enforces `results/phase3_gate3f/gate3f_prereg.json` (git-committed BEFORE training & SHA-256 verified!):
  - Stage `3f1`       : 8-arm x 3-seed 6L Composition Factorial Bake-Off (`val.bin` 282,624 tok + `test.bin` 323,584 tok)
  - Stage `3f2`       : 3-arm x 3-seed Fixed Associative Recall (`MQAR Q=4/16` + mandatory `key_deranged_acc`)
  - Stage `3f3`       : 2-arm x 3-seed High-TPP 4L d=160 Champion Check (exact 282,624 val tok!)
  - Stage `summarize` : Exact float64 paired t-tests + family-wise & pooled Holm-Bonferroni (NaN->1.0 safe!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3f"
PREREG_PATH = OUT_DIR / "gate3f_prereg.json"
LOCKED_PREREG_SHA256 = "c645a76e0ad3f7602561f45b22c6f65974140b6db063b45275d08410e197ec54"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_3f.py"
MQAR_SCRIPT = Path(__file__).resolve().parent / "mqar_3f.py"
ANALYZE_SCRIPT = Path(__file__).resolve().parent / "analyze_gate3f.py"


def prereg_sha256(path: Path = PREREG_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_prereg(path: Path = PREREG_PATH) -> tuple[dict, str]:
    sha = prereg_sha256(path)
    if LOCKED_PREREG_SHA256 != "PENDING_PREREG_COMMIT":
        assert sha == LOCKED_PREREG_SHA256, (
            f"PREREG SHA-256 MISMATCH! expected={LOCKED_PREREG_SHA256}, actual={sha}."
        )
    return json.loads(path.read_text(encoding="utf-8")), sha


def paired_stats_full(arm_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    t_f = float(t_stat) if np.isfinite(t_stat) else float("nan")
    p_f = float(p_val) if np.isfinite(p_val) else float("nan")
    return {
        "arm_mean": round(float(a.mean()), 4),
        "arm_std": round(float(a.std(ddof=1)), 4),
        "base_mean": round(float(b.mean()), 4),
        "base_std": round(float(b.std(ddof=1)), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "delta_std": round(float(diff.std(ddof=1)), 4),
        "t_stat": round(t_f, 4) if math.isfinite(t_f) else t_f,
        "p_value": round(p_f, 6) if math.isfinite(p_f) else p_f,
        "p_value_exact": p_f,
    }


def holm_bonferroni_exact(p_values: list[float]) -> list[float]:
    """Exact float64 Holm-Bonferroni step-down adjustment with explicit NaN -> 1.0 guard (closes REVIEW_3D L3!)."""
    m = len(p_values)
    safe = [1.0 if (p is None or not math.isfinite(p)) else float(p) for p in p_values]
    order = sorted(range(m), key=lambda i: safe[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, safe[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def launch_lm(run_name: str, arm: str, seed: int, steps: int, extra: list[str] | None = None) -> None:
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--run-name", run_name,
        "--arm", arm,
        "--seed", str(seed),
        "--steps", str(steps),
        "--out-dir", str(OUT_DIR),
        "--eval-batch-size", "16",
        "--save-nlls",
        *(extra or []),
    ]
    run_cmd(cmd)


def run_stage_3f1(prereg: dict, overwrite: bool = False) -> None:
    seeds = prereg["seeds"]
    ov = ["--overwrite"] if overwrite else []
    engram_lr = str(prereg["engram_lr"])

    arm_specs: list[tuple[str, int, list[str], bool, bool]] = [
        # (arm, steps, flags, save_s42_ckpt, run_weight_xray_all_seeds)
        ("3f_base", 1500, ["--arch", "dense", "--attn-gate-mode", "none"], True, True),
        ("3f_dense_isoflop", 1523, ["--arch", "dense", "--attn-gate-mode", "none"], False, False),
        ("3f_swa_nope", 1500, ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "global"], True, False),
        ("3f_swa_nope_g6", 1500, ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "all"], False, False),
        ("3f_engram", 1500, ["--arch", "dense", "--attn-gate-mode", "none", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32", "--engram-lr", engram_lr], False, False),
        ("3f_swa_engram", 1500, ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "global", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32", "--engram-lr", engram_lr], False, False),
        ("3f_champion", 1500, ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "global", "--use-direct-ag", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32", "--engram-lr", engram_lr], True, True),
        ("3f_champion_large", 1500, ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "global", "--use-direct-ag", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "262144", "--engram-table-dim", "32", "--engram-lr", engram_lr], True, False),
    ]

    for arm, steps, flags, save_s42, do_xray in arm_specs:
        for seed in seeds:
            extra = list(flags) + ov
            if save_s42 and seed == 42:
                extra.append("--save-ckpt")
            if do_xray:
                extra.append("--run-weight-xray")
            launch_lm(f"{arm}_s{seed}", arm, seed, steps, extra)


def run_stage_3f2(prereg: dict, overwrite: bool = False) -> None:
    seeds = prereg["seeds"]
    mq = prereg["mqar_config"]
    ov = ["--overwrite"] if overwrite else []
    for arm, save_s42 in [("3f_mqar_base", True), ("3f_mqar_swa_nope", False), ("3f_mqar_champion", True)]:
        for seed in seeds:
            cmd = [
                sys.executable, str(MQAR_SCRIPT),
                "--run-name", f"{arm}_s{seed}",
                "--arm", arm,
                "--seed", str(seed),
                "--steps", str(mq["steps"]),
                "--eval-every", str(mq["eval_every"]),
                "--batch-size", str(mq["batch_size"]),
                "--lr", str(mq["lr"]),
                "--lr-muon", str(mq["lr_muon"]),
                "--wd", str(mq["wd"]),
                "--dim", str(mq["dim"]),
                "--layers", str(mq["layers"]),
                "--heads", str(mq["heads"]),
                "--kv-heads", str(mq["kv_heads"]),
                "--mlp-hidden", str(mq["mlp_hidden"]),
                "--out-dir", str(OUT_DIR),
                *ov,
            ]
            if save_s42 and seed == 42:
                cmd.append("--save-ckpt")
            run_cmd(cmd)


def run_stage_3f3(prereg: dict, overwrite: bool = False) -> None:
    seeds = prereg["seeds"]
    ov = ["--overwrite"] if overwrite else []
    engram_lr = str(prereg["engram_lr"])
    htpp_common = [
        "--dim", "160", "--layers", "4", "--heads", "4", "--kv-heads", "2", "--mlp-hidden", "448",
        "--batch-size", "32", "--grad-accum", "1", "--eval-every", "1500",
    ]
    # Exact conservative non-head iso-FLOP = 6,029 steps (exceeds total-MAC iso-FLOP 5,945 by +1.4%!)
    for seed in seeds:
        launch_lm(
            f"3f_htpp_dense_isoflop_s{seed}", "3f_htpp_dense_isoflop", seed, 6029,
            htpp_common + ["--arch", "dense", "--attn-gate-mode", "none"] + ov,
        )
    for seed in seeds:
        extra = (
            htpp_common
            + [
                "--arch", "hybrid_swa_nope", "--global-layers", "1,3", "--swa-window", "64",
                "--attn-gate-mode", "global", "--use-direct-ag", "--use-engram",
                "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32",
                "--engram-lr", engram_lr,
            ]
            + ov
        )
        if seed == 42:
            extra.append("--save-ckpt")
        launch_lm(f"3f_htpp_champion_s{seed}", "3f_htpp_champion", seed, 5859, extra)


def _extract_metric(run_json: dict, metric_key: str) -> float:
    if metric_key == "val_ppl":
        return float(run_json["val_ppl"])
    if metric_key == "val_bpb":
        return float(run_json["val_bpb"])
    if metric_key == "engram_off_ppl":
        return float(run_json["engram_ablation"]["engram_off_ppl"])
    if metric_key == "test_ppl":
        return float(run_json["test_eval"]["fp32"]["val_ppl"])
    if metric_key.startswith("ptq:"):
        mode = metric_key.split(":", 1)[1]
        return float(run_json["ptq"][mode]["val_ppl"])
    if metric_key.startswith("mqar_acc:"):
        seq_t = metric_key.split(":", 1)[1]
        return float(run_json["eval"][seq_t]["acc_pct"])
    if metric_key.startswith("mqar_deranged:"):
        seq_t = metric_key.split(":", 1)[1]
        return float(run_json["eval"][seq_t]["key_deranged_acc_pct"])
    raise ValueError(f"Unknown metric_key: {metric_key}")


def summarize_prereg(prereg: dict, sha: str) -> dict:
    seeds = prereg["seeds"]
    print(f"\n=== Machine-Enforced Gate 3F Pre-Registration Summary (SHA-256: {sha[:16]}...) ===", flush=True)

    # 1. Per-arm 3-seed aggregates
    lm_arms = [
        "3f_base", "3f_dense_isoflop", "3f_swa_nope", "3f_swa_nope_g6",
        "3f_engram", "3f_swa_engram", "3f_champion", "3f_champion_large",
        "3f_htpp_dense_isoflop", "3f_htpp_champion",
    ]
    arm_summary: dict = {}
    for arm in lm_arms:
        files = [OUT_DIR / f"{arm}_s{s}.json" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        items = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        fp = [x["val_ppl"] for x in items]
        bpb = [x["val_bpb"] for x in items]
        w4_key = "w4a8_ram8" if "w4a8_ram8" in items[0]["ptq"] else "w4a8"
        w4 = [x["ptq"][w4_key]["val_ppl"] for x in items]
        w4_all = [x["ptq"]["w4a8_all"]["val_ppl"] for x in items] if "w4a8_all" in items[0]["ptq"] else None
        rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items]
        rs1_all = [x["ptq"]["rs1_cq4_all4"]["val_ppl"] for x in items] if "rs1_cq4_all4" in items[0]["ptq"] else None
        e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items]
        e8_all = [x["ptq"]["e8_4bit_all4"]["val_ppl"] for x in items] if "e8_4bit_all4" in items[0]["ptq"] else None
        test_ppl = [x["test_eval"]["fp32"]["val_ppl"] for x in items] if items[0].get("test_eval") else None
        on_off = [x["engram_ablation"]["delta_on_minus_off_ppl"] for x in items] if items[0].get("engram_ablation") else None
        wf_w4 = None
        if items[0].get("weight_fold_eval"):
            wk = "w4a8_all" if "w4a8_all" in items[0]["weight_fold_eval"]["ptq_bias_fp16"] else "w4a8"
            wf_w4 = [x["weight_fold_eval"]["ptq_bias_fp16"][wk]["val_ppl"] for x in items]

        rec = {
            "active_params_m": items[0]["active_params_m"],
            "total_params_m": items[0]["total_params_m"],
            "deployed_bytes": items[0]["deployed_bytes"],
            "steps": items[0]["steps"],
            "total_train_gmacs": items[0]["total_train_gmacs"],
            "kv_4k_fp16_kib": items[0]["accounting"]["state_by_T"]["4096"]["total_state_fp16_kib"],
            "val_ppl_mean": round(float(np.mean(fp)), 3),
            "val_ppl_std": round(float(np.std(fp, ddof=1)), 3),
            "val_bpb_mean": round(float(np.mean(bpb)), 5),
            "w4a8_ram8_mean": round(float(np.mean(w4)), 3),
            "w4a8_all_mean": round(float(np.mean(w4_all)), 3) if w4_all else None,
            "rs1_cq4_mean": round(float(np.mean(rs1)), 3),
            "rs1_cq4_all4_mean": round(float(np.mean(rs1_all)), 3) if rs1_all else None,
            "e8_4bit_mean": round(float(np.mean(e8)), 3),
            "e8_4bit_all4_mean": round(float(np.mean(e8_all)), 3) if e8_all else None,
            "wf_w4a8_mean": round(float(np.mean(wf_w4)), 3) if wf_w4 else None,
            "test_ppl_mean": round(float(np.mean(test_ppl)), 3) if test_ppl else None,
            "test_ppl_std": round(float(np.std(test_ppl, ddof=1)), 3) if test_ppl else None,
            "engram_on_minus_off_mean": round(float(np.mean(on_off)), 3) if on_off else None,
            "train_tok_s_mean": round(float(np.mean([x["train_tok_s"] for x in items])), 0),
            "max_vram_mib": round(max(float(x["peak_vram_mib"]) for x in items), 1),
        }
        arm_summary[arm] = rec
        w4a_s = f"{rec['w4a8_all_mean']:6.3f}" if rec["w4a8_all_mean"] is not None else "   -  "
        t_s = f"{rec['test_ppl_mean']:6.3f}" if rec["test_ppl_mean"] is not None else "   -  "
        print(
            f"  {arm:22s} | val={rec['val_ppl_mean']:6.3f}+/-{rec['val_ppl_std']:.3f} (bpb={rec['val_bpb_mean']:.5f}) "
            f"| W4R8={rec['w4a8_ram8_mean']:6.3f} W4All={w4a_s} RS1={rec['rs1_cq4_mean']:6.3f} E8={rec['e8_4bit_mean']:6.3f} "
            f"| test={t_s} | W4+R4={rec['deployed_bytes']['total_w4_ram4_mib']:5.2f}MiB",
            flush=True,
        )

    # 2. MQAR summary
    mqar_summary: dict = {}
    for arm in ("3f_mqar_base", "3f_mqar_swa_nope", "3f_mqar_champion"):
        files = [OUT_DIR / f"{arm}_s{s}.json" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        items = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        rec = {}
        for T in ("256", "512", "1024"):
            acc = [x["eval"][T]["acc_pct"] for x in items]
            der = [x["eval"][T]["key_deranged_acc_pct"] for x in items]
            der_new = [x["eval"][T]["key_deranged_new_acc_pct"] for x in items]
            rec[f"T{T}"] = {
                "acc_mean": round(float(np.mean(acc)), 2),
                "acc_std": round(float(np.std(acc, ddof=1)), 2),
                "deranged_old_mean": round(float(np.mean(der)), 2),
                "deranged_new_mean": round(float(np.mean(der_new)), 2),
            }
        mqar_summary[arm] = rec
        print(
            f"  {arm:22s} | T256={rec['T256']['acc_mean']:5.2f}% (der={rec['T256']['deranged_old_mean']:4.2f}%) "
            f"| T512={rec['T512']['acc_mean']:5.2f}% (der={rec['T512']['deranged_old_mean']:4.2f}%) "
            f"| T1024={rec['T1024']['acc_mean']:5.2f}% (der={rec['T1024']['deranged_old_mean']:4.2f}%)",
            flush=True,
        )

    # 3. Pre-registered paired hypothesis tests with exact float64 family-wise & pooled Holm-Bonferroni!
    tests_out: list[dict] = []
    for h in prereg["hypotheses"]:
        arm_files = [OUT_DIR / f"{h['arm']}_s{s}.json" for s in seeds]
        base_files = [OUT_DIR / f"{h['base']}_s{s}.json" for s in seeds]
        assert all(f.exists() for f in arm_files + base_files), f"Missing JSONs for {h['id']}: {h['arm']} vs {h['base']}"
        a_vals = [_extract_metric(json.loads(f.read_text()), h["arm_metric"]) for f in arm_files]
        b_vals = [_extract_metric(json.loads(f.read_text()), h["base_metric"]) for f in base_files]
        st = paired_stats_full(a_vals, b_vals)
        tests_out.append({**h, **st})

    # Family-wise Holm
    fams = sorted(set(t["family"] for t in tests_out))
    for fam in fams:
        idxs = [i for i, t in enumerate(tests_out) if t["family"] == fam]
        adj = holm_bonferroni_exact([tests_out[i]["p_value_exact"] for i in idxs])
        for i, ph in zip(idxs, adj):
            tests_out[i]["p_holm_family"] = round(ph, 6)
            tests_out[i]["p_holm_family_exact"] = ph

    # Global pooled Holm across ALL hypotheses
    adj_pool = holm_bonferroni_exact([t["p_value_exact"] for t in tests_out])
    for t, ph in zip(tests_out, adj_pool):
        t["p_holm_pooled"] = round(ph, 6)
        t["p_holm_pooled_exact"] = ph
        t["sig_family"] = bool(t["p_holm_family_exact"] < 0.05)
        t["sig_pooled"] = bool(ph < 0.05)

    print("\n--- Pre-Registered Hypothesis Tests (Exact Float64 Family-Wise & Pooled Holm) ---", flush=True)
    for t in tests_out:
        tag = "SIG_POOL" if t["sig_pooled"] else ("SIG_FAM" if t["sig_family"] else "NS")
        print(
            f"  {t['id']:5s} [{t['family']}] {t['arm']:20s} vs {t['base']:21s} ({t['arm_metric']:12s}) "
            f"| d={t['delta_mean']:+8.3f} | p={t['p_value']:.5f} | ph_fam={t['p_holm_family']:.5f} "
            f"| ph_pool={t['p_holm_pooled']:.5f} [{tag}]",
            flush=True,
        )

    summary = {
        "prereg_sha256": sha,
        "seeds": seeds,
        "n_hypotheses": len(tests_out),
        "n_sig_family": sum(1 for t in tests_out if t["sig_family"]),
        "n_sig_pooled": sum(1 for t in tests_out if t["sig_pooled"]),
        "lm_arms": arm_summary,
        "mqar_arms": mqar_summary,
        "hypotheses": tests_out,
    }
    out_p = OUT_DIR / "summary_gate3f.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 3F summary ({summary['n_sig_family']}/{len(tests_out)} fam-Holm, {summary['n_sig_pooled']}/{len(tests_out)} pooled-Holm) -> {out_p}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["3f1", "3f2", "3f3", "summarize", "analyze", "all"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    prereg, sha = load_verified_prereg()
    if args.stage in ("3f1", "all"):
        run_stage_3f1(prereg, overwrite=args.overwrite)
    if args.stage in ("3f2", "all"):
        run_stage_3f2(prereg, overwrite=args.overwrite)
    if args.stage in ("3f3", "all"):
        run_stage_3f3(prereg, overwrite=args.overwrite)
    if args.stage in ("summarize", "all"):
        summarize_prereg(prereg, sha)
    if args.stage in ("analyze", "all"):
        run_cmd([sys.executable, str(ANALYZE_SCRIPT)])


if __name__ == "__main__":
    main()
