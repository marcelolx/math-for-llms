"""Phase 3 — Gate 3E Complete Post-Run Analysis, Integrity Audit, Hop-by-Hop Probe Curves, and Trained-Ckpt Verification.

Emits `results/phase3_gate3e/analysis_gate3e.json` so EVERY single number in `GATE3E_REPORT.md`
and `GATE3E_NOTES_SNIPPET.md` comes directly from a committed reproducible artifact!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3e import Phase3EConfig, Phase3ELM
from math_for_llms.phase3.tasks_3e import audit_benchmarks
from math_for_llms.phase3.verify_3e import (
    verify_causality_and_kv_parity_t256,
    verify_strat_orthogonal_isolation,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3e"
PREREG_PATH = OUT_DIR / "gate3e_prereg.json"
SUMMARY_PATH = OUT_DIR / "summary_gate3e.json"
ANALYSIS_PATH = OUT_DIR / "analysis_gate3e.json"
SEEDS = [42, 43, 44]


def load_json(name: str) -> dict[str, Any]:
    return json.loads((OUT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    print(f"=== Gate 3E Post-Run Analysis on {device} ===\n", flush=True)

    # 1. Global JSON Integrity Check
    jsons = sorted(p for p in OUT_DIR.glob("3e_*.json"))
    n_lm = 0
    n_rsn = 0
    bad_val_toks = []
    max_mem = 0.0
    for p in jsons:
        d = json.loads(p.read_text(encoding="utf-8"))
        max_mem = max(max_mem, float(d.get("peak_mem_mib", 0.0)))
        if d.get("mode") == "lm":
            n_lm += 1
            if d.get("val_tokens") != 282624 or d.get("val_bytes") != 1143021:
                bad_val_toks.append(p.name)
        else:
            n_rsn += 1
    assert not bad_val_toks, f"Bad val_tokens in LM JSONs: {bad_val_toks}"
    print(f"[Integrity PASS] {len(jsons)} run JSONs ({n_lm} LM + {n_rsn} reasoning) | max_mem={max_mem:.1f} MiB", flush=True)

    # 2. Verify saved trained checkpoints: T=256 causality (MPS) & exact KV parity (MPS + CPU)!
    ckpt_dir = OUT_DIR / "ckpts"
    ckpt_checks: dict[str, Any] = {}
    if ckpt_dir.exists():
        for ck_p in sorted(ckpt_dir.glob("*.pt")):
            ck = torch.load(str(ck_p), map_location="cpu", weights_only=True)
            cfg = Phase3EConfig(**ck["config"])
            m_cpu = Phase3ELM(cfg).to("cpu").eval()
            m_cpu.load_state_dict(ck["state_dict"], strict=True)
            # Exact deterministic FP32 CPU causality + KV parity at full T=256!
            v_cpu = verify_causality_and_kv_parity_t256(m_cpu, torch.device("cpu"), ck_p.stem)
            # Also check MPS causality + MPS KV diff (report both absolute & relative!)
            m_mps = m_cpu.to(device).eval()
            g = torch.Generator(device="cpu").manual_seed(12345)
            x1 = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len), generator=g).to(device)
            with torch.no_grad():
                y_par = m_mps(x1)
                y_seq = m_mps.forward_kv_sequential(x1)
                mps_abs = float((y_par - y_seq).abs().max().item())
                mps_rel = float(mps_abs / max(1e-6, float(y_par.abs().max().item())))
            v = {
                "max_prefix_leak_T256": v_cpu["max_prefix_leak_T256"],
                "min_future_diff": v_cpu["min_future_diff"],
                "kv_parity_T256_cpu": v_cpu["kv_parity_T256"],
                "kv_parity_T256_mps_abs": float(f"{mps_abs:.3e}"),
                "kv_parity_T256_mps_rel": float(f"{mps_rel:.3e}"),
            }
            ckpt_checks[ck_p.stem] = v
            print(
                f"  [Ckpt PASS] {ck_p.stem:42s} | leak={v['max_prefix_leak_T256']:.1e} "
                f"kv_cpu={v['kv_parity_T256_cpu']:.2e} kv_mps={mps_abs:.2e} (rel={mps_rel:.2e})",
                flush=True,
            )
    strat_iso = verify_strat_orthogonal_isolation(device)

    # 3. Hop-by-Hop Frozen Linear Probe Retention Curves (Task A & Task B)
    probe_curves: dict[str, Any] = {}
    collapse_tables: dict[str, Any] = {}
    speedup_tables: dict[str, Any] = {}
    w4a8_tables: dict[str, Any] = {}

    for task in ("prontoqa", "modarith"):
        probe_curves[task] = {}
        collapse_tables[task] = {}
        speedup_tables[task] = {}
        w4a8_tables[task] = {}

        cot_runs = [load_json(f"3e_{task}_explicit_cot_s{s}") for s in SEEDS]
        cot_passes = float(np.mean([r["test_ood_fp32"]["mean_forward_passes"] for r in cot_runs]))
        cot_ms = float(np.mean([r["test_ood_fp32"]["ms_per_example"] for r in cot_runs]))

        for arm in (
            "direct_no_cot",
            "explicit_cot",
            "stepjepa_no_jepa",
            "stepjepa_mse_sigreg",
            "stepjepa_logcosh_sigreg",
            "stepjepa_logcosh_sigreg_sadl",
            "strat_pure_cot",
            "strat_alt_cot",
        ):
            runs = [load_json(f"3e_{task}_{arm}_s{s}") for s in SEEDS]
            fp_id = float(np.mean([r["val_id_fp32"]["accuracy"] for r in runs]))
            fp_oo = float(np.mean([r["test_ood_fp32"]["accuracy"] for r in runs]))
            w4_id = float(np.mean([r["val_id_w4a8"]["accuracy"] for r in runs]))
            w4_oo = float(np.mean([r["test_ood_w4a8"]["accuracy"] for r in runs]))
            p_oo = float(np.mean([r["test_ood_fp32"]["mean_forward_passes"] for r in runs]))
            ms_oo = float(np.mean([r["test_ood_fp32"]["ms_per_example"] for r in runs]))

            w4a8_tables[task][arm] = {
                "fp32_id": round(fp_id, 4),
                "w4a8_id": round(w4_id, 4),
                "fp32_ood": round(fp_oo, 4),
                "w4a8_ood": round(w4_oo, 4),
                "w4_ood_delta": round(w4_oo - fp_oo, 4),
                "id_per_step_mean": {
                    k: round(float(np.mean([r["val_id_fp32"]["per_step_acc"][k] for r in runs])), 4)
                    for k in sorted(runs[0]["val_id_fp32"]["per_step_acc"].keys(), key=int)
                },
                "ood_per_step_mean": {
                    k: round(float(np.mean([r["test_ood_fp32"]["per_step_acc"][k] for r in runs])), 4)
                    for k in sorted(runs[0]["test_ood_fp32"]["per_step_acc"].keys(), key=int)
                },
            }
            speedup_tables[task][arm] = {
                "ood_forward_passes": round(p_oo, 2),
                "pass_speedup_vs_cot": round(cot_passes / max(1e-6, p_oo), 2),
                "ood_ms_per_ex": round(ms_oo, 3),
                "wall_speedup_vs_cot": round(cot_ms / max(1e-6, ms_oo), 2),
            }

            if arm.startswith("stepjepa_"):
                # Aggregate per-hop frozen probe accuracy across 3 seeds
                hops = sorted(runs[0]["frozen_probe"]["z_pool"]["ood_per_hop_acc"].keys(), key=int)
                per_hop_mean = {
                    h: round(float(np.mean([r["frozen_probe"]["z_pool"]["ood_per_hop_acc"][h] for r in runs])), 4)
                    for h in hops
                }
                late_key = "ood_late_hops_7_9" if task == "prontoqa" else "ood_late_hops_8_10"
                probe_curves[task][arm] = {
                    "id_overall_mean": round(float(np.mean([r["frozen_probe"]["z_pool"]["id_overall_acc"] for r in runs])), 4),
                    "ood_overall_mean": round(float(np.mean([r["frozen_probe"]["z_pool"]["ood_overall_acc"] for r in runs])), 4),
                    "ood_early_mean": round(float(np.mean([r["frozen_probe"]["z_pool"]["ood_early_hops_1_3"] for r in runs])), 4),
                    "ood_late_mean": round(float(np.mean([r["frozen_probe"]["z_pool"][late_key] for r in runs])), 4),
                    "ood_per_hop_mean": per_hop_mean,
                }
                collapse_tables[task][arm] = {
                    "z_pooled_erank_mean": round(float(np.mean([r["test_ood_fp32"]["collapse_z_pooled"]["effective_rank"] for r in runs])), 2),
                    "z_pooled_std_mean": round(float(np.mean([r["test_ood_fp32"]["collapse_z_pooled"]["per_dim_std_mean"] for r in runs])), 4),
                    "z_pooled_std_min": round(float(np.mean([r["test_ood_fp32"]["collapse_z_pooled"]["per_dim_std_min"] for r in runs])), 4),
                    "z_pooled_dead_frac": round(float(np.mean([r["test_ood_fp32"]["collapse_z_pooled"]["frac_dead_dims_lt_005"] for r in runs])), 4),
                    "z_pred_erank_mean": round(float(np.mean([r["test_ood_fp32"]["collapse_z_pred"]["effective_rank"] for r in runs])), 2),
                }

    # 4. K=2 vs K=4 s42 ablation on Task B (`modarith`)
    k2_ablation = {}
    k2_p = OUT_DIR / "3e_modarith_stepjepa_logcosh_sigreg_k2_s42.json"
    if k2_p.exists():
        d_k2 = json.loads(k2_p.read_text(encoding="utf-8"))
        d_k4 = load_json("3e_modarith_stepjepa_logcosh_sigreg_s42")
        k2_ablation = {
            "k2_id_acc": d_k2["val_id_fp32"]["accuracy"],
            "k4_id_acc": d_k4["val_id_fp32"]["accuracy"],
            "k2_ood_acc": d_k2["test_ood_fp32"]["accuracy"],
            "k4_ood_acc": d_k4["test_ood_fp32"]["accuracy"],
            "k2_probe_id": d_k2["frozen_probe"]["z_pool"]["id_overall_acc"],
            "k4_probe_id": d_k4["frozen_probe"]["z_pool"]["id_overall_acc"],
            "k2_probe_ood": d_k2["frozen_probe"]["z_pool"]["ood_overall_acc"],
            "k4_probe_ood": d_k4["frozen_probe"]["z_pool"]["ood_overall_acc"],
            "k2_erank": d_k2["test_ood_fp32"]["collapse_z_pooled"]["effective_rank"],
            "k4_erank": d_k4["test_ood_fp32"]["collapse_z_pooled"]["effective_rank"],
        }

    # 5. WikiText-103 LM Summary & PTQ Degradation Gaps
    lm_summary: dict[str, Any] = {}
    for arm in ("3e_lm_mps_baseline", "3e_lm_strat_alt"):
        runs = [load_json(f"{arm}_s{s}") for s in SEEDS]
        w4_gaps = [round(r["ptq"]["w4a8"]["val_ppl"] - r["val_ppl"], 4) for r in runs]
        lm_summary[arm] = {
            "params": runs[0]["params"],
            "kv_bytes_per_tok": runs[0]["macs_per_tok"]["kv_bytes_per_tok_fp16"],
            "fp32_seeds": [r["val_ppl"] for r in runs],
            "fp32_mean": round(float(np.mean([r["val_ppl"] for r in runs])), 4),
            "fp32_std": round(float(np.std([r["val_ppl"] for r in runs], ddof=1)), 4),
            "bpb_mean": round(float(np.mean([r["val_bpb"] for r in runs])), 5),
            "w4a8_mean": round(float(np.mean([r["ptq"]["w4a8"]["val_ppl"] for r in runs])), 4),
            "w4a8_gap_seeds": w4_gaps,
            "w4a8_gap_mean": round(float(np.mean(w4_gaps)), 4),
            "rs1_mean": round(float(np.mean([r["ptq"]["rs1_cq4"]["val_ppl"] for r in runs])), 4),
            "e8_mean": round(float(np.mean([r["ptq"]["e8_4bit"]["val_ppl"] for r in runs])), 4),
            "dec_mps_b1_ms": round(float(np.mean([r["decode_bench"]["mps_b1"]["ms_per_step"] for r in runs])), 3),
            "dec_mps_b32_toks": round(float(np.mean([r["decode_bench"]["mps_b32"]["tok_per_s"] for r in runs])), 1),
            "dec_cpu_b1_ms": round(float(np.mean([r["decode_bench"]["cpu_b1"]["ms_per_step"] for r in runs])), 3),
        }

    prereg_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest() if PREREG_PATH.exists() else ""
    analysis = {
        "prereg_sha256": prereg_sha,
        "benchmark_audit": audit_benchmarks(),
        "integrity": {"n_jsons": len(jsons), "n_lm": n_lm, "n_reasoning": n_rsn, "max_mem_mib": max_mem, "strat_data_to_type_leak": strat_iso},
        "trained_ckpt_t256_checks": ckpt_checks,
        "probe_curves": probe_curves,
        "collapse_tables": collapse_tables,
        "speedup_tables": speedup_tables,
        "w4a8_tables": w4a8_tables,
        "k2_vs_k4_s42_ablation": k2_ablation,
        "lm_summary": lm_summary,
    }
    ANALYSIS_PATH.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"\n[ANALYSIS WRITTEN] {ANALYSIS_PATH}", flush=True)


if __name__ == "__main__":
    main()
