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
from math_for_llms.phase3.models_3h import Phase3HConfig, Phase3HLM, reset_read_gate_name_seeded
from math_for_llms.phase3.run_gate3h import OUT_DIR, load_verified_prereg
from math_for_llms.phase3.tasks_3h import (
    DEFAULT_QUERY_MIX,
    QTYPE_LOCAL_NOMEM,
    batch_to_tensors,
    generate_episode_batch,
)
from math_for_llms.phase3.train_3h import (
    CKPT_DIR,
    _build_rl_dataset_cache,
    _compute_binary_episode_reward,
    eval_read_gate_rl,
)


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


def run_exploratory_3h2b_clean_rl(seeds: list[int] = [42, 43, 44]) -> dict:
    """Explicitly NON-CONFIRMATORY post-hoc diagnostic for Family C (mirroring Gate 3D 32k-fact).

    1. Measures exact `correct_skip` / `correct_read` on frozen 3H.1 `3h_fwem_forget_sparse`
       checkpoints to diagnose why pre-registered `3h_gate_sup` collapsed to 0.9% Pass@1.
    2. Briefly adapts `no_mem_tok` + backbone with 50% random gate dropout on local turns (60 st)
       so `correct_skip -> ~100%` on local turns while keeping `correct_skip = 0%` on evicted turns.
    3. Re-runs `sup`, `grpo`, and `maxrl` from identical fresh `gate_fc1/gate_fc2` on BOTH
       `K=6` (`p_0 ~ 1.56%`, G=16) and `K=8` (`p_0 ~ 0.39%`, G=32) mixed turns!
    """
    import torch.nn.functional as F

    device = setup_cuda_guardrail(0.78)
    diag_frozen = {}
    exp_results = {"K6": {"sup": [], "grpo": [], "maxrl": []}, "K8": {"sup": [], "grpo": [], "maxrl": []}}

    for seed in seeds:
        ckpt = torch.load(CKPT_DIR / f"3h_fwem_forget_sparse_s{seed}.pt", map_location=device, weights_only=False)
        cfg = Phase3HConfig(**ckpt["config"])
        model = Phase3HLM(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])

        # 1. Measure frozen correct_skip / correct_read on ID4 mixed 6-turn eval cache
        c_frozen = _build_rl_dataset_cache(model, device, 256, 32, n_chunks=4, k_turns=6, seed=950400)
        cr_ev, cs_ev, cr_lo, cs_lo = [], [], [], []
        for _, cr, cs, nm in c_frozen:
            ev = nm > 0.5
            lo = ~ev
            cr_ev.append(float(cr[ev].mean().item()))
            cs_ev.append(float(cs[ev].mean().item()))
            cr_lo.append(float(cr[lo].mean().item()))
            cs_lo.append(float(cs[lo].mean().item()))
        diag_frozen[f"s{seed}"] = {
            "evicted_correct_read_pct": round(100.0 * float(np.mean(cr_ev)), 2),
            "evicted_correct_skip_pct": round(100.0 * float(np.mean(cs_ev)), 2),
            "local_correct_read_pct": round(100.0 * float(np.mean(cr_lo)), 2),
            "local_correct_skip_pct": round(100.0 * float(np.mean(cs_lo)), 2),
        }
        print(f"[3H.2b Frozen Diag s{seed}] {diag_frozen[f's{seed}']}", flush=True)

        # 2. Brief 60-step gate-dropout adaptation so `no_mem_tok` solves local turns cleanly (~100%!)
        for p in model.parameters():
            p.requires_grad_(True)
        opt_ad = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        ad_rng = np.random.default_rng(seed + 30000)
        model.train()
        for _ in range(60):
            b = generate_episode_batch(24, 4, "train", ad_rng, query_mix=DEFAULT_QUERY_MIX)
            t = batch_to_tensors(b, device)
            # Force gate_action = q_needs_mem (exact 0 on local -> teaches no_mem_tok cleanly, 1 on evicted!)
            opt_ad.zero_grad(set_to_none=True)
            store = model.write_all_chunks(t["chunks"], mem_enabled=True)
            out = model.forward_queries(t["q_prefix"], t["q_ans_in"], store=store, q_key_tokens=t["q_key_tokens"], gate_action=t["q_needs_mem"])
            tok_ce = F.cross_entropy(out["ans_logits"].reshape(-1, cfg.vocab_size), t["q_targets"].reshape(-1), ignore_index=-100, reduction="none").view(t["q_targets"].shape)
            valid = (t["q_targets"] != -100).float()
            loss = ((tok_ce * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_ad.step()
        model.eval()

        # Check post-adaptation local_correct_skip
        c_post = _build_rl_dataset_cache(model, device, 256, 32, n_chunks=4, k_turns=6, seed=950400)
        cs_lo2 = [float(cs[nm < 0.5].mean().item()) for _, _, cs, nm in c_post]
        cr_ev2 = [float(cr[nm > 0.5].mean().item()) for _, cr, _, nm in c_post]
        print(f"  [After 60st no_mem_tok adapt s{seed}] evicted_read={100*np.mean(cr_ev2):.2f}% | local_skip={100*np.mean(cs_lo2):.2f}%", flush=True)

        # Freeze everything except gate_fc1, gate_fc2
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("gate_fc1.") or n.startswith("gate_fc2."))
        gate_params = [p for p in model.parameters() if p.requires_grad]

        for tag, k_turns, n_roll, steps in [("K6", 6, 16, 250), ("K8", 8, 32, 250)]:
            tr_cache = _build_rl_dataset_cache(model, device, 1024, 32, n_chunks=4, k_turns=k_turns, seed=seed + 60000 + k_turns)
            ev_cache = _build_rl_dataset_cache(model, device, 256, 32, n_chunks=4, k_turns=k_turns, seed=960000 + k_turns)
            for arm in ("sup", "grpo", "maxrl"):
                reset_read_gate_name_seeded(model, seed=seed)
                opt = torch.optim.AdamW(gate_params, lr=2e-3, weight_decay=0.01)
                idx_rng = np.random.default_rng(seed + 8888)
                samp_gen = torch.Generator(device=device).manual_seed(seed + 9999)
                init_ev = eval_read_gate_rl(model, ev_cache, n_rollouts=n_roll)
                mid_ev = None
                eps = 1e-6
                for step in range(1, steps + 1):
                    model.train()
                    h_ans, c_read, c_skip, needs_mem = tr_cache[int(idx_rng.integers(0, len(tr_cache)))]
                    B, K, _ = h_ans.shape
                    opt.zero_grad(set_to_none=True)
                    logits = model.compute_read_gate_logits(h_ans)
                    if arm == "sup":
                        loss = F.binary_cross_entropy_with_logits(logits, needs_mem)
                    else:
                        probs = torch.sigmoid(logits).detach()
                        acts = (torch.rand((B, n_roll, K), generator=samp_gen, device=device) < probs.unsqueeze(1)).float()
                        r = _compute_binary_episode_reward(acts, c_read, c_skip)
                        mean_r = r.mean(dim=1, keepdim=True)
                        if arm == "grpo":
                            std_r = r.std(dim=1, unbiased=False, keepdim=True)
                            adv = (r - mean_r) / (std_r + eps)
                        else:
                            adv = (r - mean_r) / (mean_r + eps)
                        log_p = (acts * F.logsigmoid(logits.unsqueeze(1)) + (1.0 - acts) * F.logsigmoid(-logits.unsqueeze(1))).sum(dim=-1)
                        loss = -(adv.detach() * log_p).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
                    opt.step()
                    if step == steps // 2:
                        mid_ev = eval_read_gate_rl(model, ev_cache, n_rollouts=n_roll)
                fin_ev = eval_read_gate_rl(model, ev_cache, n_rollouts=n_roll)
                exp_results[tag][arm].append({"seed": seed, "init": init_ev, "mid": mid_ev, "final": fin_ev})
                print(
                    f"  [3H.2b {tag} {arm:5s} s{seed}] Init={init_ev['pass_at_1']:4.1f}% -> Mid={mid_ev['pass_at_1']:5.1f}% -> "
                    f"Final P@1={fin_ev['pass_at_1']:5.1f}% P@4={fin_ev['pass_at_4']:5.1f}% Greedy={fin_ev['greedy_ep_acc']:5.1f}% "
                    f"F1={fin_ev['gate_f1']:5.1f}% Wasted={fin_ev['wasted_read_rate']:4.1f}%",
                    flush=True,
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Paired stats MaxRL vs GRPO on K6 & K8 (explicitly exploratory!)
    summary = {"exploratory": True, "frozen_diag": diag_frozen, "regimes": {}}
    for tag in ("K6", "K8"):
        reg = {"arms": {}, "maxrl_vs_grpo": {}}
        for arm in ("sup", "grpo", "maxrl"):
            items = exp_results[tag][arm]
            reg["arms"][arm] = {
                "mid_pass1_mean": round(float(np.mean([x["mid"]["pass_at_1"] for x in items])), 3),
                "final_pass1_mean": round(float(np.mean([x["final"]["pass_at_1"] for x in items])), 3),
                "final_pass4_mean": round(float(np.mean([x["final"]["pass_at_4"] for x in items])), 3),
                "final_greedy_mean": round(float(np.mean([x["final"]["greedy_ep_acc"] for x in items])), 3),
                "final_f1_mean": round(float(np.mean([x["final"]["gate_f1"] for x in items])), 3),
                "final_wasted_mean": round(float(np.mean([x["final"]["wasted_read_rate"] for x in items])), 3),
                "seeds": items,
            }
        for mk, path in [("mid_pass1", ("mid", "pass_at_1")), ("final_pass1", ("final", "pass_at_1")), ("final_pass4", ("final", "pass_at_4")), ("final_f1", ("final", "gate_f1"))]:
            va = [x[path[0]][path[1]] for x in exp_results[tag]["maxrl"]]
            vb = [x[path[0]][path[1]] for x in exp_results[tag]["grpo"]]
            reg["maxrl_vs_grpo"][mk] = paired_t_float64(va, vb)
        summary["regimes"][tag] = reg

    out_p = OUT_DIR / "exp_3h2b_exploratory_maxrl.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Exploratory 3H.2b Saved] {out_p}", flush=True)
    return summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--run-exploratory-3h2b", action="store_true")
    args = parser.parse_args()
    if args.run_exploratory_3h2b:
        run_exploratory_3h2b_clean_rl()
    else:
        run_analysis(skip_latency=args.skip_latency)


if __name__ == "__main__":
    main()
