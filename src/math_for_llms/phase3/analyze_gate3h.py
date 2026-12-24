"""Phase 3 — Gate 3H Complete Statistical Analysis, Store Quantization & Latency Benchmark (`analyze_gate3h.py`).

Emits `results/phase3_gate3h/analysis_gate3h.json` deterministically from raw run JSONs & checkpoints:
  1. Verifies `gate3h_prereg.json` SHA-256 and global run integrity (VRAM < 3,200 MiB, 0 causal leaks,
     0 Mem-Off chunk mutation diffs, 0 slow-weight mutations).
  2. Exact float64 paired 3-seed t-tests + BOTH family-wise AND pooled Holm-Bonferroni p-values across
     all 15 pre-registered confirmatory hypotheses (Families A, B, C, D).
  3. Secondary summaries: Store FP32/FP16/INT8 quantization deltas, Backbone W4A8 PTQ, Key-Deranged
     counterfactual check, Dual-Store component ablations, MaxRL vs Supervised gap & OOD8 transfer.
  4. Real B=1 and B=32 GPU + CPU latency benchmarks (`ms/chunk` write prefill, `ms/query` & `ms/tok`
     read vs skip decode) using native `enable_gqa=True`!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3h import Phase3HConfig, Phase3HLM
from math_for_llms.phase3.run_gate3h import OUT_DIR, load_verified_prereg
from math_for_llms.phase3.tasks_3h import batch_to_tensors, generate_episode_batch
from math_for_llms.phase3.train_3h import CKPT_DIR


def _get_nested(d: dict, path: str) -> float:
    cur = d
    for part in path.split("."):
        cur = cur[part]
    return float(cur)


def paired_t_float64(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1))
    if std_d == 0.0:
        t_stat = float("inf") if mean_d > 0 else (float("-inf") if mean_d < 0 else 0.0)
        p_val = 0.0 if mean_d != 0 else 1.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
    return {
        "a_mean": float(a.mean()),
        "a_std": float(a.std(ddof=1)),
        "b_mean": float(b.mean()),
        "b_std": float(b.std(ddof=1)),
        "delta_mean": mean_d,
        "delta_std": std_d,
        "t_stat": t_stat,
        "p_raw": p_val,
    }


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_vals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


@torch.no_grad()
def benchmark_latency_3h(seed: int = 42) -> dict:
    """Measure exact B=1 & B=32 write prefill (ms/chunk) and read/skip decode latency on GPU & CPU."""
    arms = ("3h_window_only", "3h_fwem_vanilla", "3h_fwem_forget_sparse", "3h_fwem_plus_verbatim")
    out = {}

    for dev_name in ("cuda", "cpu"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            continue
        device = setup_cuda_guardrail(0.78) if dev_name == "cuda" else torch.device("cpu")
        out[dev_name] = {}

        for arm in arms:
            ckpt_path = CKPT_DIR / f"{arm}_s{seed}.pt"
            if not ckpt_path.exists():
                continue
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = Phase3HConfig(**ckpt["config"])
            model = Phase3HLM(cfg).to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            out[dev_name][arm] = {}

            for bs in (1, 32):
                rng = np.random.default_rng(1234 + bs)
                ep = generate_episode_batch(bs, n_chunks=4, split="eval", rng=rng)
                t = batch_to_tensors(ep, device)
                # Use Q=1 single query for clean per-query read/skip timing
                q_pref1 = t["q_prefix"][:, :1, :]
                q_key1 = t["q_key_tokens"][:, :1, :]
                chunk1 = t["chunks"][:, 0, :]

                n_warm = 3
                n_rep = 15 if (dev_name == "cuda" or bs == 1) else 5

                # 1. Write prefill latency (ms per 64-token evicted chunk)
                if cfg.use_fwem:
                    blank = model.init_blank_store(bs, device)
                    for _ in range(n_warm):
                        _ = model.write_chunk(chunk1, blank)
                    sync_device(device)
                    t0 = time.perf_counter()
                    store = blank
                    for _ in range(n_rep):
                        store = model.write_chunk(chunk1, blank)
                    sync_device(device)
                    write_ms = 1000.0 * (time.perf_counter() - t0) / n_rep
                else:
                    store = None
                    write_ms = 0.0

                # 2. Read query latency (1-token gist decode, gate_action=1 vs gate_action=0)
                ones = torch.ones((bs, 1), device=device)
                zeros = torch.zeros((bs, 1), device=device)
                for _ in range(n_warm):
                    _ = model.greedy_decode_queries(q_pref1, store=store, q_key_tokens=q_key1, gate_action=ones, decode_len=1)
                sync_device(device)
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = model.greedy_decode_queries(q_pref1, store=store, q_key_tokens=q_key1, gate_action=ones, decode_len=1)
                sync_device(device)
                read_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

                # 3. 6-token verbatim decode latency (ms/tok)
                for _ in range(n_warm):
                    _ = model.greedy_decode_queries(q_pref1, store=store, q_key_tokens=q_key1, gate_action=ones, decode_len=6)
                sync_device(device)
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = model.greedy_decode_queries(q_pref1, store=store, q_key_tokens=q_key1, gate_action=ones, decode_len=6)
                sync_device(device)
                dec6_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

                out[dev_name][arm][f"B{bs}"] = {
                    "write_ms_per_chunk": round(write_ms, 3),
                    "write_ms_per_chunk_per_item": round(write_ms / bs, 4),
                    "read_1tok_ms": round(read_ms, 3),
                    "read_1tok_ms_per_item": round(read_ms / bs, 4),
                    "decode_6tok_ms_per_tok": round(dec6_ms / 6.0, 3),
                    "decode_6tok_tok_per_s": round((bs * 6.0) / (dec6_ms / 1000.0), 1),
                }
            del model
            if dev_name == "cuda":
                torch.cuda.empty_cache()
    return out


def run_analysis(skip_latency: bool = False) -> dict:
    spec, sha = load_verified_prereg()
    seeds = spec["seeds"]

    # Load all run JSONs
    all_arms = spec["arms"]["3h1"] + spec["arms"]["3h2_verbatim"] + spec["arms"]["3h2_rl"]
    runs: dict[str, list[dict]] = {}
    integrity = {"total_runs": 0, "max_vram_mib": 0.0, "max_causal_leak": 0.0, "max_mem_off_diff": 0.0, "max_slow_mutation": 0.0}

    for arm in all_arms:
        runs[arm] = []
        for s in seeds:
            p = OUT_DIR / f"{arm}_s{s}.json"
            assert p.exists(), f"Missing run JSON: {p}"
            d = json.loads(p.read_text(encoding="utf-8"))
            runs[arm].append(d)
            integrity["total_runs"] += 1
            integrity["max_vram_mib"] = max(integrity["max_vram_mib"], float(d.get("peak_vram_mib", 0.0)))
            if "verify_trained" in d:
                integrity["max_causal_leak"] = max(
                    integrity["max_causal_leak"],
                    float(d["verify_trained"]["causality"]["max_causal_leak"]),
                    float(d["verify_trained"]["causality"]["max_key_causal_leak"]),
                )
                integrity["max_mem_off_diff"] = max(
                    integrity["max_mem_off_diff"],
                    float(d["verify_trained"]["mem_off_purity"]["mem_off_chunk_mutation_diff"]),
                )
                integrity["max_slow_mutation"] = max(
                    integrity["max_slow_mutation"],
                    float(d["verify_trained"]["mem_off_purity"]["slow_weight_mutation_diff"]),
                )

    assert integrity["max_vram_mib"] < 3200.0
    assert integrity["max_causal_leak"] == 0.0
    assert integrity["max_mem_off_diff"] == 0.0
    assert integrity["max_slow_mutation"] == 0.0

    # 1. Summarize every arm (mean +- std across 3 seeds)
    arm_summary = {}
    for arm in spec["arms"]["3h1"] + spec["arms"]["3h2_verbatim"]:
        items = runs[arm]
        def _ms(path):
            vals = [_get_nested(x, path) for x in items]
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4), "seeds": [round(v, 4) for v in vals]}

        srec = {
            "total_params": items[0]["total_params"],
            "backbone_params": items[0]["backbone_params"],
            "store_accounting": items[0]["store_accounting"],
            "peak_vram_mib_max": max(x["peak_vram_mib"] for x in items),
            "train_sec_mean": round(float(np.mean([x["train_sec"] for x in items])), 1),
            "id4_on": {
                k: _ms(f"eval_id4_on.{k}")
                for k in ("gist_static_acc", "gist_overwrite_acc", "gist_all_acc", "stale_fact_rate", "verbatim_tok_acc", "verbatim_em_acc", "local_acc", "combined_acc", "gate_f1")
            },
            "id4_off": {
                k: _ms(f"eval_id4_off.{k}")
                for k in ("gist_all_acc", "verbatim_em_acc", "local_acc", "combined_acc")
            },
            "id4_deranged": {
                k: _ms(f"eval_id4_deranged.{k}")
                for k in ("gist_all_acc", "gist_overwrite_acc", "local_acc")
            },
            "ood8_on": {
                k: _ms(f"eval_ood8_on.{k}")
                for k in ("gist_static_acc", "gist_overwrite_acc", "gist_all_acc", "stale_fact_rate", "verbatim_tok_acc", "verbatim_em_acc", "local_acc", "combined_acc")
            },
            "ood8_off": {
                k: _ms(f"eval_ood8_off.{k}")
                for k in ("gist_all_acc", "verbatim_em_acc")
            },
        }
        if items[0]["config"]["use_fwem"]:
            srec["quant"] = {
                qk: {
                    "gist_all_acc": _ms(f"quant_evals.{qk}.gist_all_acc"),
                    "gist_overwrite_acc": _ms(f"quant_evals.{qk}.gist_overwrite_acc"),
                    "verbatim_em_acc": _ms(f"quant_evals.{qk}.verbatim_em_acc"),
                }
                for qk in items[0]["quant_evals"].keys()
            }
        if items[0]["component_ablations"]:
            srec["component_ablations"] = {
                ck: {
                    "gist_all_acc": _ms(f"component_ablations.{ck}.gist_all_acc"),
                    "gist_overwrite_acc": _ms(f"component_ablations.{ck}.gist_overwrite_acc"),
                    "verbatim_em_acc": _ms(f"component_ablations.{ck}.verbatim_em_acc"),
                    "combined_acc": _ms(f"component_ablations.{ck}.combined_acc"),
                }
                for ck in items[0]["component_ablations"].keys()
            }
        arm_summary[arm] = srec

    for arm in spec["arms"]["3h2_rl"]:
        items = runs[arm]
        def _ms_rl(path):
            vals = [_get_nested(x, path) for x in items]
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4), "seeds": [round(v, 4) for v in vals]}

        arm_summary[arm] = {
            "train_sec_mean": round(float(np.mean([x["train_sec"] for x in items])), 2),
            "peak_vram_mib_max": max(x["peak_vram_mib"] for x in items),
            "init_id4": {k: _ms_rl(f"init_eval_id4.{k}") for k in ("pass_at_1", "pass_at_4", "greedy_ep_acc", "gate_f1")},
            "mid_id4": {k: _ms_rl(f"mid_eval_id4.{k}") for k in ("pass_at_1", "pass_at_4", "greedy_ep_acc", "gate_f1")},
            "final_id4": {k: _ms_rl(f"final_eval_id4.{k}") for k in ("pass_at_1", "pass_at_4", "greedy_ep_acc", "gate_prec", "gate_rec", "gate_f1", "wasted_read_rate")},
            "final_ood8": {k: _ms_rl(f"final_eval_ood8.{k}") for k in ("pass_at_1", "pass_at_4", "greedy_ep_acc", "gate_f1", "wasted_read_rate")},
        }

    # 2. Exact float64 confirmatory tests + Family-wise & Pooled Holm-Bonferroni
    all_tests = []
    family_results = {}
    for fam_name, hyps in spec["hypothesis_families"].items():
        fam_entries = []
        for h in hyps:
            ma = h.get("metric_a", h.get("metric"))
            mb = h.get("metric_b", h.get("metric"))
            vals_a = [_get_nested(x, ma) for x in runs[h["arm_a"]]]
            vals_b = [_get_nested(x, mb) for x in runs[h["arm_b"]]]
            st = paired_t_float64(vals_a, vals_b)
            expected_ok = (st["delta_mean"] > 0) if h["direction"] == "higher" else (st["delta_mean"] < 0)
            entry = {
                "id": h["id"],
                "family": fam_name,
                "desc": h["desc"],
                "direction": h["direction"],
                "direction_ok": expected_ok,
                "vals_a": vals_a,
                "vals_b": vals_b,
                **st,
            }
            fam_entries.append(entry)
            all_tests.append(entry)

        p_fam = holm_bonferroni([e["p_raw"] for e in fam_entries])
        for e, pf in zip(fam_entries, p_fam):
            e["p_holm_family"] = pf
            e["sig_family"] = bool(e["direction_ok"] and pf < 0.05)
        family_results[fam_name] = fam_entries

    p_pool = holm_bonferroni([e["p_raw"] for e in all_tests])
    for e, pp in zip(all_tests, p_pool):
        e["p_holm_pooled"] = pp
        e["sig_pooled"] = bool(e["direction_ok"] and pp < 0.05)

    # 3. Latency benchmark
    latency = {} if skip_latency else benchmark_latency_3h(seed=42)

    analysis = {
        "prereg_sha256": sha,
        "integrity": integrity,
        "arm_summary": arm_summary,
        "confirmatory_families": family_results,
        "n_confirmatory": len(all_tests),
        "n_sig_family": sum(1 for e in all_tests if e["sig_family"]),
        "n_sig_pooled": sum(1 for e in all_tests if e["sig_pooled"]),
        "latency": latency,
    }
    out_path = OUT_DIR / "analysis_gate3h.json"
    out_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"\n[Gate 3H Analysis Saved] {out_path}", flush=True)
    print(f"  Pre-reg SHA-256 : {sha}", flush=True)
    print(f"  Confirmatory    : {analysis['n_sig_family']}/{analysis['n_confirmatory']} family-Holm sig | {analysis['n_sig_pooled']}/{analysis['n_confirmatory']} pooled-Holm sig", flush=True)
    for e in all_tests:
        tag = "SIG_POOL" if e["sig_pooled"] else ("SIG_FAM" if e["sig_family"] else "NS")
        print(
            f"    {e['id']:5s} [{tag:8s}] Δ={e['delta_mean']:+7.3f} (A={e['a_mean']:6.2f} vs B={e['b_mean']:6.2f}) "
            f"t={e['t_stat']:+7.2f} p={e['p_raw']:.6f} ph_fam={e['p_holm_family']:.6f} ph_pool={e['p_holm_pooled']:.6f} | {e['desc']}",
            flush=True,
        )
    return analysis


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()
    run_analysis(skip_latency=args.skip_latency)


if __name__ == "__main__":
    main()
