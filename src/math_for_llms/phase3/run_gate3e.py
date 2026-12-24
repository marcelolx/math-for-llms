"""Phase 3 — Gate 3E Machine-Enforced Pre-Registered Orchestrator & Holm-Bonferroni Summarizer.

Enforces Gate 3B+ carry-forward audit guardrails:
  1. Writes `results/phase3_gate3e/gate3e_prereg.json` and records its SHA-256 BEFORE any training runs.
  2. Summarizer loads comparison pairs EXCLUSIVELY from `gate3e_prereg.json` and computes BOTH
     family-wise AND pooled exact float64 Holm-Bonferroni p-values!
  3. Resumable per-stage execution so any interruption never loses completed JSONs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3e"
PREREG_PATH = OUT_DIR / "gate3e_prereg.json"
SUMMARY_PATH = OUT_DIR / "summary_gate3e.json"

SEEDS = [42, 43, 44]

# ---------------------------------------------------------------------------
# Locked Pre-Registration Specification (written & hashed BEFORE training!)
# ---------------------------------------------------------------------------

PREREG_SPEC: dict[str, Any] = {
    "gate": "3E",
    "hardware": "Apple M4 Pro MacBook Pro (MPS, 24 GB unified memory, FP32)",
    "seeds": SEEDS,
    "reasoning_hyperparams": {
        "model": {"dim": 256, "layers": 6, "heads": 4, "kv_heads": 2, "head_dim": 64, "mlp_hidden": 1152, "vocab_size": 256},
        "optimizer_stage1": {"type": "AdamW", "lr": 1e-3, "wd": 0.01, "batch_size": 64},
        "steps_prontoqa_stage1": 1500,
        "steps_modarith_stage1": 1800,
        "optimizer_stage2_stepjepa": {
            "type": "AdamW", "lr": 5e-4, "wd": 0.01, "batch_size": 64, "steps": 1200,
            "curriculum": "forward_coconut_150x4_then_600_pure_S+1_rollout",
            "jepa_weight": 1.5, "sigreg_weight": 0.25, "sadl_weight": 0.10, "halt_weight": 1.0,
            "latent_slots_primary": 4, "latent_slots_ablation_s42": 2,
        },
        "eval_per_step": 300,
    },
    "lm_hyperparams": {
        "model": {"dim": 384, "layers": 6, "heads": 6, "kv_heads": 2, "head_dim": 64, "mlp_hidden": 1024, "vocab_size": 8192, "seq_len": 256},
        "optimizer": {"type": "HybridMuon", "lr": 3e-3, "lr_muon": 0.025, "wd": 0.05},
        "steps": 1500, "batch_size": 16, "grad_accum": 2, "val_tokens": 282624,
    },
    "confirmatory_tests": [
        # Family A — StepJEPA Surgical Causal Test (JEPA+SIGReg vs no_jepa on OOD acc & Frozen Probe!)
        {"id": "HA1", "family": "A_stepjepa_causal", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg", "base": "3e_prontoqa_stepjepa_no_jepa", "metric": "probe_ood", "higher_is_better": True, "desc": "ProntoQA Frozen Probe OOD: StepJEPA(logcosh+SIGReg) vs no_jepa"},
        {"id": "HA2", "family": "A_stepjepa_causal", "arm": "3e_modarith_stepjepa_logcosh_sigreg", "base": "3e_modarith_stepjepa_no_jepa", "metric": "probe_ood", "higher_is_better": True, "desc": "ModArith Frozen Probe OOD: StepJEPA(logcosh+SIGReg) vs no_jepa"},
        {"id": "HA3", "family": "A_stepjepa_causal", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg", "base": "3e_prontoqa_stepjepa_no_jepa", "metric": "ood_acc", "higher_is_better": True, "desc": "ProntoQA Dynamic-Halt OOD Acc: StepJEPA(logcosh+SIGReg) vs no_jepa"},
        {"id": "HA4", "family": "A_stepjepa_causal", "arm": "3e_modarith_stepjepa_logcosh_sigreg", "base": "3e_modarith_stepjepa_no_jepa", "metric": "ood_acc", "higher_is_better": True, "desc": "ModArith Dynamic-Halt OOD Acc: StepJEPA(logcosh+SIGReg) vs no_jepa"},
        {"id": "HA5", "family": "A_stepjepa_causal", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg", "base": "3e_prontoqa_stepjepa_no_jepa", "metric": "id_acc", "higher_is_better": True, "desc": "ProntoQA Dynamic-Halt ID Acc: StepJEPA(logcosh+SIGReg) vs no_jepa"},
        {"id": "HA6", "family": "A_stepjepa_causal", "arm": "3e_modarith_stepjepa_logcosh_sigreg", "base": "3e_modarith_stepjepa_no_jepa", "metric": "id_acc", "higher_is_better": True, "desc": "ModArith Dynamic-Halt ID Acc: StepJEPA(logcosh+SIGReg) vs no_jepa"},

        # Family B — ReJEPA log-cosh vs MSE & +SADL vs SIGReg Ablations
        {"id": "HB1", "family": "B_rejepa_sadl", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg", "base": "3e_prontoqa_stepjepa_mse_sigreg", "metric": "probe_ood", "higher_is_better": True, "desc": "ProntoQA Probe OOD: ReJEPA log-cosh vs MSE"},
        {"id": "HB2", "family": "B_rejepa_sadl", "arm": "3e_modarith_stepjepa_logcosh_sigreg", "base": "3e_modarith_stepjepa_mse_sigreg", "metric": "probe_ood", "higher_is_better": True, "desc": "ModArith Probe OOD: ReJEPA log-cosh vs MSE"},
        {"id": "HB3", "family": "B_rejepa_sadl", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg", "base": "3e_prontoqa_stepjepa_mse_sigreg", "metric": "ood_acc", "higher_is_better": True, "desc": "ProntoQA OOD Acc: ReJEPA log-cosh vs MSE"},
        {"id": "HB4", "family": "B_rejepa_sadl", "arm": "3e_modarith_stepjepa_logcosh_sigreg", "base": "3e_modarith_stepjepa_mse_sigreg", "metric": "ood_acc", "higher_is_better": True, "desc": "ModArith OOD Acc: ReJEPA log-cosh vs MSE"},
        {"id": "HB5", "family": "B_rejepa_sadl", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg_sadl", "base": "3e_prontoqa_stepjepa_logcosh_sigreg", "metric": "probe_ood", "higher_is_better": True, "desc": "ProntoQA Probe OOD: SIGReg+SADL vs SIGReg"},
        {"id": "HB6", "family": "B_rejepa_sadl", "arm": "3e_modarith_stepjepa_logcosh_sigreg_sadl", "base": "3e_modarith_stepjepa_logcosh_sigreg", "metric": "probe_ood", "higher_is_better": True, "desc": "ModArith Probe OOD: SIGReg+SADL vs SIGReg"},
        {"id": "HB7", "family": "B_rejepa_sadl", "arm": "3e_prontoqa_stepjepa_logcosh_sigreg_sadl", "base": "3e_prontoqa_stepjepa_logcosh_sigreg", "metric": "ood_acc", "higher_is_better": True, "desc": "ProntoQA OOD Acc: SIGReg+SADL vs SIGReg"},
        {"id": "HB8", "family": "B_rejepa_sadl", "arm": "3e_modarith_stepjepa_logcosh_sigreg_sadl", "base": "3e_modarith_stepjepa_logcosh_sigreg", "metric": "ood_acc", "higher_is_better": True, "desc": "ModArith OOD Acc: SIGReg+SADL vs SIGReg"},

        # Family C — Clean-Room STRAT (OOD Reasoning vs Explicit CoT & WikiText-103 LM vs MPS Baseline)
        {"id": "HC1", "family": "C_strat", "arm": "3e_prontoqa_strat_pure_cot", "base": "3e_prontoqa_explicit_cot", "metric": "ood_acc", "higher_is_better": True, "desc": "ProntoQA OOD Acc: Pure STRAT vs Explicit CoT"},
        {"id": "HC2", "family": "C_strat", "arm": "3e_prontoqa_strat_alt_cot", "base": "3e_prontoqa_explicit_cot", "metric": "ood_acc", "higher_is_better": True, "desc": "ProntoQA OOD Acc: Alt STRAT vs Explicit CoT"},
        {"id": "HC3", "family": "C_strat", "arm": "3e_modarith_strat_pure_cot", "base": "3e_modarith_explicit_cot", "metric": "id_acc", "higher_is_better": True, "desc": "ModArith ID Acc: Pure STRAT vs Explicit CoT"},
        {"id": "HC4", "family": "C_strat", "arm": "3e_modarith_strat_alt_cot", "base": "3e_modarith_explicit_cot", "metric": "id_acc", "higher_is_better": True, "desc": "ModArith ID Acc: Alt STRAT vs Explicit CoT"},
        {"id": "HC5", "family": "C_strat", "arm": "3e_lm_strat_alt", "base": "3e_lm_mps_baseline", "metric": "val_ppl", "higher_is_better": False, "desc": "WikiText-103 FP32 PPL: Alt STRAT vs MPS Baseline"},
        {"id": "HC6", "family": "C_strat", "arm": "3e_lm_strat_alt", "base": "3e_lm_mps_baseline", "metric": "w4a8_ppl", "higher_is_better": False, "desc": "WikiText-103 W4A8 PPL: Alt STRAT vs MPS Baseline"},
    ],
}


def write_and_hash_prereg() -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if PREREG_PATH.exists():
        raw = PREREG_PATH.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        print(f"[PreReg LOCKED] Existing {PREREG_PATH.name} SHA-256 = {sha}", flush=True)
        return sha
    text = json.dumps(PREREG_SPEC, indent=2) + "\n"
    PREREG_PATH.write_text(text, encoding="utf-8")
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    print(f"[PreReg CREATED] {PREREG_PATH.name} SHA-256 = {sha}", flush=True)
    return sha


def run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def run_stage_lm() -> None:
    for arm in ("lm_mps_baseline", "lm_strat_alt"):
        for s in SEEDS:
            run_name = f"3e_{arm}_s{s}"
            cmd = [
                sys.executable, "-m", "math_for_llms.phase3.train_3e",
                "--mode", "lm",
                "--run-name", run_name,
                "--arm", arm,
                "--seed", str(s),
                "--steps", "1500",
                "--eval-every", "500",
                "--batch-size", "16",
                "--grad-accum", "2",
                "--lr", "3e-3",
                "--lr-muon", "0.025",
                "--wd", "0.05",
                "--out-dir", str(OUT_DIR),
            ]
            if s == 42:
                cmd.append("--save-ckpt")
            run_cmd(cmd)


def run_stage_reasoning_base(task: str) -> None:
    steps = 1500 if task == "prontoqa" else 1800
    for arm in ("direct_no_cot", "explicit_cot", "strat_pure_cot", "strat_alt_cot"):
        for s in SEEDS:
            run_name = f"3e_{task}_{arm}_s{s}"
            cmd = [
                sys.executable, "-m", "math_for_llms.phase3.train_3e",
                "--mode", "reasoning",
                "--task", task,
                "--run-name", run_name,
                "--arm", arm,
                "--seed", str(s),
                "--steps", str(steps),
                "--eval-every", "600",
                "--batch-size", "64",
                "--lr", "1e-3",
                "--wd", "0.01",
                "--eval-per-step", "300",
                "--out-dir", str(OUT_DIR),
            ]
            # Save explicit_cot ckpts (all 3 seeds) as shared Stage-1 backbone for StepJEPA,
            # plus s42 of strat arms for post-run causality/KV audit!
            if arm == "explicit_cot" or (s == 42 and arm.startswith("strat")):
                cmd.append("--save-ckpt")
            run_cmd(cmd)


def run_stage_reasoning_jepa(task: str) -> None:
    arms = [
        ("stepjepa_no_jepa", 4),
        ("stepjepa_mse_sigreg", 4),
        ("stepjepa_logcosh_sigreg", 4),
        ("stepjepa_logcosh_sigreg_sadl", 4),
    ]
    for arm, k_slots in arms:
        for s in SEEDS:
            run_name = f"3e_{task}_{arm}_s{s}"
            init_ckpt = OUT_DIR / "ckpts" / f"3e_{task}_explicit_cot_s{s}.pt"
            assert init_ckpt.exists(), f"Missing Stage-1 backbone checkpoint: {init_ckpt}"
            cmd = [
                sys.executable, "-m", "math_for_llms.phase3.train_3e",
                "--mode", "reasoning",
                "--task", task,
                "--run-name", run_name,
                "--arm", arm,
                "--seed", str(s),
                "--steps", "1200",
                "--eval-every", "400",
                "--batch-size", "64",
                "--lr", "5e-4",
                "--wd", "0.01",
                "--latent-slots", str(k_slots),
                "--jepa-weight", "1.5",
                "--sigreg-weight", "0.25",
                "--sadl-weight", "0.10",
                "--halt-weight", "1.0",
                "--eval-per-step", "300",
                "--init-from-ckpt", str(init_ckpt),
                "--out-dir", str(OUT_DIR),
            ]
            if s == 42 and arm == "stepjepa_logcosh_sigreg":
                cmd.append("--save-ckpt")
            run_cmd(cmd)

    # Quick s42 K=2 latent-slot capacity ablation on Task B (`modarith`)
    if task == "modarith":
        init_ckpt = OUT_DIR / "ckpts" / "3e_modarith_explicit_cot_s42.pt"
        cmd = [
            sys.executable, "-m", "math_for_llms.phase3.train_3e",
            "--mode", "reasoning",
            "--task", "modarith",
            "--run-name", "3e_modarith_stepjepa_logcosh_sigreg_k2_s42",
            "--arm", "stepjepa_logcosh_sigreg",
            "--seed", "42",
            "--steps", "1200",
            "--eval-every", "400",
            "--batch-size", "64",
            "--lr", "5e-4",
            "--wd", "0.01",
            "--latent-slots", "2",
            "--jepa-weight", "1.5",
            "--sigreg-weight", "0.25",
            "--sadl-weight", "0.0",
            "--halt-weight", "1.0",
            "--eval-per-step", "300",
            "--init-from-ckpt", str(init_ckpt),
            "--out-dir", str(OUT_DIR),
        ]
        run_cmd(cmd)


# ---------------------------------------------------------------------------
# Machine-Enforced Pre-Registered Holm-Bonferroni Summarizer
# ---------------------------------------------------------------------------

def extract_metric(d: dict[str, Any], metric: str) -> float:
    if metric == "id_acc":
        return float(d["val_id_fp32"]["accuracy"])
    if metric == "ood_acc":
        return float(d["test_ood_fp32"]["accuracy"])
    if metric == "id_orc_acc":
        return float(d["val_id_fp32"]["oracle_step_accuracy"])
    if metric == "ood_orc_acc":
        return float(d["test_ood_fp32"]["oracle_step_accuracy"])
    if metric == "w4a8_ood_acc":
        return float(d["test_ood_w4a8"]["accuracy"])
    if metric == "probe_id":
        return float(d["frozen_probe"]["z_pool"]["id_overall_acc"])
    if metric == "probe_ood":
        return float(d["frozen_probe"]["z_pool"]["ood_overall_acc"])
    if metric == "val_ppl":
        return float(d["val_ppl"])
    if metric == "w4a8_ppl":
        return float(d["ptq"]["w4a8"]["val_ppl"])
    raise ValueError(f"Unknown metric: {metric}")


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[idx]) * (m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def paired_stats_f64(arm_vals: list[float], base_vals: list[float]) -> dict[str, Any]:
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    diff = a - b
    if np.allclose(diff, 0.0):
        t_stat, p_val = 0.0, 1.0
    else:
        t_stat, p_val = stats.ttest_rel(a, b)
        if np.isnan(p_val):
            t_stat, p_val = 0.0, 1.0
    return {
        "arm_seeds": [round(float(x), 5) for x in a],
        "base_seeds": [round(float(x), 5) for x in b],
        "arm_mean": round(float(a.mean()), 5),
        "arm_std": round(float(a.std(ddof=1)), 5),
        "base_mean": round(float(b.mean()), 5),
        "base_std": round(float(b.std(ddof=1)), 5),
        "delta_mean": round(float(diff.mean()), 5),
        "delta_std": round(float(diff.std(ddof=1)), 5),
        "t_stat": round(float(t_stat), 4),
        "p_raw": float(p_val),
    }


def summarize_from_prereg() -> dict[str, Any]:
    assert PREREG_PATH.exists(), f"Missing {PREREG_PATH}! Run pre-registration first."
    raw = PREREG_PATH.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    prereg = json.loads(raw.decode("utf-8"))
    seeds = prereg["seeds"]

    def load_run(prefix: str, s: int) -> dict[str, Any]:
        p = OUT_DIR / f"{prefix}_s{s}.json"
        assert p.exists(), f"Missing required result JSON: {p}"
        return json.loads(p.read_text(encoding="utf-8"))

    # Aggregate every 3-seed arm summary
    arm_prefixes = sorted({
        t["arm"] for t in prereg["confirmatory_tests"]
    } | {
        t["base"] for t in prereg["confirmatory_tests"]
    } | {
        "3e_prontoqa_direct_no_cot", "3e_modarith_direct_no_cot"
    })
    arm_summaries: dict[str, Any] = {}
    for pref in arm_prefixes:
        runs = [load_run(pref, s) for s in seeds]
        mode = runs[0]["mode"]
        if mode == "lm":
            arm_summaries[pref] = {
                "mode": "lm",
                "params": runs[0]["params"],
                "kv_bytes_per_tok": runs[0]["macs_per_tok"]["kv_bytes_per_tok_fp16"],
                "val_ppl_mean": round(float(np.mean([r["val_ppl"] for r in runs])), 4),
                "val_ppl_std": round(float(np.std([r["val_ppl"] for r in runs], ddof=1)), 4),
                "val_bpb_mean": round(float(np.mean([r["val_bpb"] for r in runs])), 5),
                "w4a8_ppl_mean": round(float(np.mean([r["ptq"]["w4a8"]["val_ppl"] for r in runs])), 4),
                "rs1_ppl_mean": round(float(np.mean([r["ptq"]["rs1_cq4"]["val_ppl"] for r in runs])), 4),
                "e8_ppl_mean": round(float(np.mean([r["ptq"]["e8_4bit"]["val_ppl"] for r in runs])), 4),
                "tok_s_mean": round(float(np.mean([r["train_tok_s"] for r in runs])), 0),
                "dec_mps_b1_ms": round(float(np.mean([r["decode_bench"]["mps_b1"]["ms_per_step"] for r in runs])), 3),
                "dec_mps_b32_toks": round(float(np.mean([r["decode_bench"]["mps_b32"]["tok_per_s"] for r in runs])), 1),
                "dec_cpu_b1_ms": round(float(np.mean([r["decode_bench"]["cpu_b1"]["ms_per_step"] for r in runs])), 3),
            }
        else:
            rec: dict[str, Any] = {
                "mode": "reasoning",
                "task": runs[0]["task"],
                "arm": runs[0]["arm"],
                "params": runs[0]["params"],
                "id_acc_mean": round(float(np.mean([r["val_id_fp32"]["accuracy"] for r in runs])), 4),
                "id_acc_std": round(float(np.std([r["val_id_fp32"]["accuracy"] for r in runs], ddof=1)), 4),
                "ood_acc_mean": round(float(np.mean([r["test_ood_fp32"]["accuracy"] for r in runs])), 4),
                "ood_acc_std": round(float(np.std([r["test_ood_fp32"]["accuracy"] for r in runs], ddof=1)), 4),
                "w4a8_id_acc_mean": round(float(np.mean([r["val_id_w4a8"]["accuracy"] for r in runs])), 4),
                "w4a8_ood_acc_mean": round(float(np.mean([r["test_ood_w4a8"]["accuracy"] for r in runs])), 4),
                "ood_passes_mean": round(float(np.mean([r["test_ood_fp32"]["mean_forward_passes"] for r in runs])), 2),
                "ood_ms_per_ex": round(float(np.mean([r["test_ood_fp32"]["ms_per_example"] for r in runs])), 3),
            }
            if runs[0]["frozen_probe"]:
                rec["id_orc_acc_mean"] = round(float(np.mean([r["val_id_fp32"]["oracle_step_accuracy"] for r in runs])), 4)
                rec["ood_orc_acc_mean"] = round(float(np.mean([r["test_ood_fp32"]["oracle_step_accuracy"] for r in runs])), 4)
                rec["ood_halt_step_mean"] = round(float(np.mean([r["test_ood_fp32"]["mean_halt_step"] for r in runs])), 2)
                rec["probe_id_mean"] = round(float(np.mean([r["frozen_probe"]["z_pool"]["id_overall_acc"] for r in runs])), 4)
                rec["probe_ood_mean"] = round(float(np.mean([r["frozen_probe"]["z_pool"]["ood_overall_acc"] for r in runs])), 4)
                rec["probe_ood_std"] = round(float(np.std([r["frozen_probe"]["z_pool"]["ood_overall_acc"] for r in runs], ddof=1)), 4)
                rec["erank_ood_mean"] = round(float(np.mean([r["test_ood_fp32"]["collapse_z_pooled"]["effective_rank"] for r in runs])), 2)
                rec["dim_std_min_mean"] = round(float(np.mean([r["test_ood_fp32"]["collapse_z_pooled"]["per_dim_std_min"] for r in runs])), 4)
            arm_summaries[pref] = rec

    # Confirmatory paired tests + Family-wise & Pooled Holm-Bonferroni
    tests_out: list[dict[str, Any]] = []
    for t in prereg["confirmatory_tests"]:
        a_vals = [extract_metric(load_run(t["arm"], s), t["metric"]) for s in seeds]
        b_vals = [extract_metric(load_run(t["base"], s), t["metric"]) for s in seeds]
        st = paired_stats_f64(a_vals, b_vals)
        tests_out.append({**t, **st})

    # Pooled Holm across ALL m confirmatory tests
    p_pooled = holm_bonferroni([x["p_raw"] for x in tests_out])
    for x, pp in zip(tests_out, p_pooled):
        x["p_holm_pooled"] = round(pp, 6)

    # Family-wise Holm
    families = sorted({x["family"] for x in tests_out})
    for fam in families:
        idx = [i for i, x in enumerate(tests_out) if x["family"] == fam]
        pf = holm_bonferroni([tests_out[i]["p_raw"] for i in idx])
        for i, pval in zip(idx, pf):
            tests_out[i]["p_holm_family"] = round(pval, 6)

    for x in tests_out:
        x["p_raw"] = round(float(x["p_raw"]), 6)

    summary = {
        "prereg_sha256": sha,
        "n_confirmatory_tests": len(tests_out),
        "arm_summaries": arm_summaries,
        "confirmatory_tests": tests_out,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY WRITTEN] {SUMMARY_PATH} (m={len(tests_out)} tests, sha256={sha[:12]}...)", flush=True)
    for x in tests_out:
        print(
            f"  {x['id']} [{x['family']:17s}] {x['metric']:9s} | arm={x['arm_mean']:.4f} base={x['base_mean']:.4f} "
            f"| d={x['delta_mean']:+.4f} | p={x['p_raw']:.5f} ph_fam={x['p_holm_family']:.5f} ph_pool={x['p_holm_pooled']:.5f}",
            flush=True,
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["prereg", "lm", "prontoqa_base", "prontoqa_jepa", "modarith_base", "modarith_jepa", "summarize", "all"],
    )
    args = p.parse_args()
    write_and_hash_prereg()
    if args.stage == "prereg":
        return
    if args.stage in ("lm", "all"):
        run_stage_lm()
    if args.stage in ("prontoqa_base", "all"):
        run_stage_reasoning_base("prontoqa")
    if args.stage in ("prontoqa_jepa", "all"):
        run_stage_reasoning_jepa("prontoqa")
    if args.stage in ("modarith_base", "all"):
        run_stage_reasoning_base("modarith")
    if args.stage in ("modarith_jepa", "all"):
        run_stage_reasoning_jepa("modarith")
    if args.stage in ("summarize", "all"):
        summarize_from_prereg()


if __name__ == "__main__":
    main()
