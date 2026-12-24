"""Complete Gate 3D Post-Run Analysis: Integrity, Unbiased Anchored Buckets, Seen-vs-Unseen N-grams, PTQ, Latency & Exploratory 32k-Fact Stress Test.

Emits every report number deterministically into `results/phase3_gate3d/analysis_gate3d.json`:
  1. Global integrity verification across all Gate 3D JSONs (val_tokens, val_bytes, T=256 causality & decode parity)
  2. M4 Pro MPS vs GTX 1650 CUDA anchor parity comparison (`3d_mps_baseline` vs `3a_baseline`, `direct_ag` vs `3bp`)
  3. Unbiased `3d_mps_baseline`-anchored bucket analysis on full 282,624-tok val.bin (3 seeds):
       - Hardest-10% vs Remaining-90% tokens (anchored strictly on `3d_mps_baseline` NLL)
       - Train token frequency buckets (`rare < 500`, `mid 500..4999`, `freq >= 5000`)
       - Exact train 2-gram & 3-gram occurrence buckets (`unseen == 0`, `rare 1..5`, `mid 6..50`, `freq > 50`)
         computed directly over all 40,000,000 tokens of `train.bin`!
       - Same exact seen-vs-unseen N-gram breakdown for `Engram-On - Engram-Off`!
  4. Full 3-seed `Engram-On - Engram-Off` ablation + PTQ gap analysis (`W4A8_ram8 - FP32`, `W4A8_all - FP32`, RS1, E8)
  5. Full 3-seed decode latency/throughput summary (`B=1` & `B=32`, MPS on-device vs real CPU host-RAM offload vs CPU)
  6. Family C secondary metrics (4,096-fact NLL, Engram-Off drop, general WT_PPL crowding-out preservation)
  7. Optional Exploratory 3D.2c (post-hoc 32,768-fact capacity-wall stress test: Dense vs Engram_narrow vs Engram_wide)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import (
    eval_val_full,
    get_peak_vram_mib,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3d import (
    Phase3DConfig,
    Phase3DLM,
    compute_exact_accounting_3d,
    init_model_3d_name_seeded,
)
from math_for_llms.phase3.run_gate3d import (
    OUT_DIR,
    _build_synthetic_facts,
    _eval_facts_heldout,
    _make_mixed_fact_batch,
    load_verified_prereg,
    paired_stats_full,
)
from math_for_llms.phase3.train_3d import (
    cosine_lr_mult,
    make_hybrid_muon_3d,
    verify_causality_and_decode_parity_3d,
)

ROOT = Path(__file__).resolve().parents[3]
GATE3A_DIR = ROOT / "results" / "phase3_gate3a"
GATE3BP_DIR = ROOT / "results" / "phase3_gate3b_plus"


def run_exploratory_32k_facts(seeds: list[int], overwrite: bool = False) -> dict:
    """Post-hoc exploratory capacity-wall stress test: 32,768 unique 3-gram facts (16 facts/seq, 1,500 st).

    Explicitly non-confirmatory (outside gate3d_prereg.json). Designed after pre-registered 4,096-fact
    Family C hit 100.00% ceiling on all 3 arms, to expose the exact capacity wall where dense 2.48M
    4L collapses while HashTrace narrow (65,536x32) separates cleanly from iso-param wide (16,384x128).
    """
    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)
    facts = _build_synthetic_facts(n_facts=32768, table_seed=202632768)

    arms = [
        ("3d_exp_fact32k_dense_4L", False, 0, 0),
        ("3d_exp_fact32k_engram_narrow", True, 65536, 32),
        ("3d_exp_fact32k_engram_wide", True, 16384, 128),
    ]
    steps = 1500
    bs = 32
    facts_per_seq = 16
    results: dict[str, list[dict]] = {a[0]: [] for a in arms}

    for arm_name, use_eng, rows, d_tab in arms:
        for seed in seeds:
            run_name = f"{arm_name}_s{seed}"
            out_file = OUT_DIR / f"{run_name}.json"
            if out_file.exists() and not overwrite:
                d = json.loads(out_file.read_text(encoding="utf-8"))
                results[arm_name].append(d)
                print(f"[Skip existing] {run_name} (acc={d['fact_exact_match_acc']:.2f}%)", flush=True)
                continue

            cfg = Phase3DConfig(
                vocab_size=8192, seq_len=256, dim=160, layers=4, heads=4, kv_heads=2,
                head_dim=40, mlp_hidden=448,
                use_engram=use_eng,
                engram_layers=(1, 2) if use_eng else (),
                engram_orders=(2, 3) if use_eng else (),
                engram_heads=2,
                engram_num_rows=rows if use_eng else 0,
                engram_table_dim=d_tab if use_eng else 0,
                engram_conv_kernel=4,
            )
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = Phase3DLM(cfg).to(device)
            init_model_3d_name_seeded(model, seed)
            acct = compute_exact_accounting_3d(cfg)

            opt = make_hybrid_muon_3d(model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=1e-2, engram_wd=0.0, engram_proj_opt="adamw")
            base_lrs = [g["lr"] for g in opt.param_groups]
            rng = np.random.default_rng(seed + 900)
            warmup = 75
            total_toks = steps * bs * 256

            print(f"\n[Exploratory 32k-Fact: {run_name}] engram={use_eng} rows={rows} d_tab={d_tab} steps={steps}", flush=True)
            sync_device(device)
            t0 = time.perf_counter()
            model.train()
            for step in range(1, steps + 1):
                mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * mult
                opt.zero_grad(set_to_none=True)
                x_np, y_np = _make_mixed_fact_batch(train_arr, facts, bs, 256, facts_per_seq=facts_per_seq, rng=rng)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                loss = F.cross_entropy(model(x).reshape(-1, 8192), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sync_device(device)
            dt = time.perf_counter() - t0

            verify_tr = verify_causality_and_decode_parity_3d(model, device, label=run_name, seq_len=256, check_cpu_offload=True)
            # Evaluate on deterministic 4,096-fact subset (facts[:4096]) for fast exact scoring, and full 32,768?
            # Full 32,768 facts at 16 facts/seq = 2,048 seqs = 64 batches of 32 (~2 seconds on MPS!)
            ev_fp32 = _eval_facts_heldout(model, val_arr, facts, device, facts_per_seq=16, engram_enabled=True, quant_override="none")
            ev_w4r8 = _eval_facts_heldout(model, val_arr, facts, device, facts_per_seq=16, engram_enabled=True, quant_override="w4a8_ram8" if use_eng else "w4a8")
            ev_w4all = _eval_facts_heldout(model, val_arr, facts, device, facts_per_seq=16, engram_enabled=True, quant_override="w4a8_all") if use_eng else None
            ev_off = _eval_facts_heldout(model, val_arr, facts, device, facts_per_seq=16, engram_enabled=False, quant_override="none") if use_eng else None
            ev_wt = eval_val_full(model, val_arr, token_bytes, seq_len=256, batch_size=16, device=device)

            rec = {
                "run_name": run_name,
                "arm": arm_name,
                "exploratory": True,
                "seed": seed,
                "n_facts": 32768,
                "steps": steps,
                "total_tokens": total_toks,
                "config": asdict(cfg),
                "active_params": model.active_param_count(),
                "engram_table_params": model.engram_table_param_count(),
                "accounting": acct,
                "train_sec": round(dt, 1),
                "peak_vram_mib": get_peak_vram_mib(device),
                "verify_trained": verify_tr,
                "fact_exact_match_acc": ev_fp32["fact_exact_match_acc"],
                "fact_nll": ev_fp32["fact_nll"],
                "fact_w4a8_ram8": ev_w4r8,
                "fact_w4a8_all": ev_w4all,
                "fact_engram_off": ev_off,
                "wikitext_val_ppl": ev_wt["val_ppl"],
                "wikitext_val_bpb": ev_wt["val_bpb"],
                "val_tokens": ev_wt["val_tokens"],
                "val_bytes": ev_wt["val_bytes"],
            }
            out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            results[arm_name].append(rec)
            off_s = f" | Off={ev_off['fact_exact_match_acc']:.2f}%" if ev_off else ""
            print(
                f"  [DONE {run_name}] Fact32kAcc={ev_fp32['fact_exact_match_acc']:6.2f}% (NLL={ev_fp32['fact_nll']:.3f}) "
                f"| W4R8={ev_w4r8['fact_exact_match_acc']:6.2f}%{off_s} | WT_PPL={ev_wt['val_ppl']:.3f} ({dt:.1f}s)",
                flush=True,
            )
            del model, opt

    # Summarize 3-seed paired exploratory stats
    summary = {"arms": {}, "paired_exploratory": {}}
    for arm_name, items in results.items():
        if len(items) != len(seeds):
            continue
        summary["arms"][arm_name] = {
            "fact_acc_mean": round(float(np.mean([x["fact_exact_match_acc"] for x in items])), 3),
            "fact_acc_std": round(float(np.std([x["fact_exact_match_acc"] for x in items], ddof=1)), 3),
            "fact_nll_mean": round(float(np.mean([x["fact_nll"] for x in items])), 4),
            "fact_w4a8_ram8_acc_mean": round(float(np.mean([x["fact_w4a8_ram8"]["fact_exact_match_acc"] for x in items])), 3),
            "fact_w4a8_all_acc_mean": round(float(np.mean([x["fact_w4a8_all"]["fact_exact_match_acc"] for x in items])), 3) if items[0].get("fact_w4a8_all") else None,
            "fact_engram_off_acc_mean": round(float(np.mean([x["fact_engram_off"]["fact_exact_match_acc"] for x in items])), 3) if items[0].get("fact_engram_off") else None,
            "wikitext_val_ppl_mean": round(float(np.mean([x["wikitext_val_ppl"] for x in items])), 3),
        }
    if all(len(results[a[0]]) == len(seeds) for a in arms):
        dn = results["3d_exp_fact32k_dense_4L"]
        na = results["3d_exp_fact32k_engram_narrow"]
        wi = results["3d_exp_fact32k_engram_wide"]
        summary["paired_exploratory"] = {
            "narrow_vs_dense_acc": paired_stats_full([x["fact_exact_match_acc"] for x in na], [x["fact_exact_match_acc"] for x in dn]),
            "wide_vs_dense_acc": paired_stats_full([x["fact_exact_match_acc"] for x in wi], [x["fact_exact_match_acc"] for x in dn]),
            "narrow_vs_wide_acc": paired_stats_full([x["fact_exact_match_acc"] for x in na], [x["fact_exact_match_acc"] for x in wi]),
            "narrow_vs_dense_wt_ppl": paired_stats_full([x["wikitext_val_ppl"] for x in na], [x["wikitext_val_ppl"] for x in dn]),
        }
    return summary


def build_val_ngram_train_counts(data_dir: Path, seq_len: int = 256, batch_size: int = 16) -> dict[str, np.ndarray]:
    """Compute exact train.bin counts for every target token, causal 2-gram, and causal 3-gram in val.bin."""
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")

    n_batches = (len(val_arr) - 1) // (batch_size * seq_len)
    n_seqs = n_batches * batch_size
    xs = np.stack([val_arr[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)]).astype(np.int64)
    ys = np.stack([val_arr[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_seqs)]).astype(np.int64)
    assert ys.size == 282624

    unigram_counts = np.bincount(np.asarray(train_arr, dtype=np.int64), minlength=8192)
    val_y_freq = unigram_counts[ys.reshape(-1)]

    PAD = 8192
    V_STRIDE = 8193
    x_pad2 = np.pad(xs, ((0, 0), (1, 0)), constant_values=PAD)
    val_2g = (x_pad2[:, :-1] * V_STRIDE + x_pad2[:, 1:]).reshape(-1)

    x_pad3 = np.pad(xs, ((0, 0), (2, 0)), constant_values=PAD)
    val_3g = ((x_pad3[:, :-2] * V_STRIDE + x_pad3[:, 1:-1]) * V_STRIDE + x_pad3[:, 2:]).reshape(-1)

    u2, inv2 = np.unique(val_2g, return_inverse=True)
    u3, inv3 = np.unique(val_3g, return_inverse=True)
    c2 = np.zeros(len(u2), dtype=np.int64)
    c3 = np.zeros(len(u3), dtype=np.int64)

    chunk = 4_000_000
    tr_len = len(train_arr)
    for s in range(0, tr_len - 2, chunk):
        e = min(tr_len, s + chunk + 2)
        arr = np.asarray(train_arr[s:e], dtype=np.int64)
        k2 = arr[:-1] * V_STRIDE + arr[1:]
        pos2 = np.searchsorted(u2, k2)
        valid2 = (pos2 < len(u2)) & (u2[np.minimum(pos2, len(u2) - 1)] == k2)
        if np.any(valid2):
            c2 += np.bincount(pos2[valid2], minlength=len(u2))
        k3 = (arr[:-2] * V_STRIDE + arr[1:-1]) * V_STRIDE + arr[2:]
        pos3 = np.searchsorted(u3, k3)
        valid3 = (pos3 < len(u3)) & (u3[np.minimum(pos3, len(u3) - 1)] == k3)
        if np.any(valid3):
            c3 += np.bincount(pos3[valid3], minlength=len(u3))

    return {
        "y_unigram_count": val_y_freq,
        "x_2gram_count": c2[inv2],
        "x_3gram_count": c3[inv3],
    }


def _score_bucket_3seed(
    arm_nlls: list[np.ndarray],
    base_nlls: list[np.ndarray],
    masks: list[np.ndarray],
) -> dict[str, float]:
    a_vals = [float(a[m].mean()) for a, m in zip(arm_nlls, masks)]
    b_vals = [float(b[m].mean()) for b, m in zip(base_nlls, masks)]
    st = paired_stats_full(a_vals, b_vals)
    st["frac_tokens"] = round(float(masks[0].mean()), 4)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-fact-hard", action="store_true", help="Run exploratory 32,768-fact capacity-wall stress test")
    ap.add_argument("--overwrite-fact-hard", action="store_true")
    args = ap.parse_args()

    prereg, sha = load_verified_prereg()
    seeds = prereg["seeds"]
    data_dir = resolve_data_dir(None)
    nll_dir = OUT_DIR / "scratch_nlls"

    exp_fact32k = {}
    if args.run_fact_hard or any(OUT_DIR.glob("3d_exp_fact32k_*.json")):
        exp_fact32k = run_exploratory_32k_facts(seeds, overwrite=args.overwrite_fact_hard)

    print("\n=== 1. GLOBAL INTEGRITY CHECK ACROSS ALL GATE 3D JSONs ===", flush=True)
    all_jsons = sorted(p for p in OUT_DIR.glob("3d_*.json"))
    max_leak = 0.0
    max_kv = 0.0
    max_off = 0.0
    max_mem = 0.0
    fam_a_bad = []
    fam_bc_val_toks = set()
    for p in all_jsons:
        d = json.loads(p.read_text(encoding="utf-8"))
        max_mem = max(max_mem, float(d.get("peak_vram_mib", 0.0)))
        vt = d.get("verify_trained", {})
        max_leak = max(max_leak, float(vt.get("max_prefix_leak", 0.0)))
        max_kv = max(max_kv, float(vt.get("max_kv_decode_diff", 0.0)))
        max_off = max(max_off, float(vt.get("max_cpu_offload_decode_diff", 0.0)))
        if p.name.startswith(("3d_htpp_", "3d_fact_")):
            fam_bc_val_toks.add((d.get("val_tokens"), d.get("val_bytes")))
        else:
            if d.get("val_tokens") != 282624 or d.get("val_bytes") != 1143021:
                fam_a_bad.append(p.name)
    assert max_leak == 0.0 and max_kv < 1e-4 and max_off < 1e-4 and not fam_a_bad, (
        f"Integrity failure: leak={max_leak}, kv={max_kv}, off={max_off}, fam_a_bad={fam_a_bad}"
    )
    assert len(fam_bc_val_toks) <= 1, f"Inconsistent Family B/C val tokens: {fam_bc_val_toks}"
    bc_tok, bc_bytes = next(iter(fam_bc_val_toks)) if fam_bc_val_toks else (0, 0)
    integrity = {
        "prereg_sha256": sha,
        "n_run_jsons": len(all_jsons),
        "max_prefix_leak_T256": max_leak,
        "max_kv_decode_diff_T256": max_kv,
        "max_cpu_offload_decode_diff_T256": max_off,
        "max_mps_driver_mem_mib": round(max_mem, 1),
        "family_a_and_exp_all_282624_ok": len(fam_a_bad) == 0,
        "family_bc_val_tokens_bs32": bc_tok,
        "family_bc_val_bytes_bs32": bc_bytes,
        "family_bc_val_note": "bs=32 eval uses floor(283545/8192)=34 full batches = 278,528 tokens (identical across all Family B/C arms; -4,096 tok vs bs=16 69 batches).",
    }
    print(
        f"Checked {len(all_jsons)} JSONs | leak={max_leak:.1e} | kv={max_kv:.2e} | hostRAM_off={max_off:.2e} "
        f"| FamA_282624=OK | FamBC_bs32={bc_tok} (uniform) | max_mem={max_mem:.0f}MiB",
        flush=True,
    )

    print("\n=== 2. M4 PRO MPS vs GTX 1650 CUDA ANCHOR PARITY ===", flush=True)
    mps_vs_cuda = {}
    for label, mps_arm, cuda_dir, cuda_arm in [
        ("6L_baseline", "3d_mps_baseline", GATE3A_DIR, "3a_baseline"),
        ("6L_direct_ag", "3d_mps_direct_ag", GATE3BP_DIR, "3bp_dense_6L_direct_ag"),
    ]:
        m_vals = [json.loads((OUT_DIR / f"{mps_arm}_s{s}.json").read_text())["val_ppl"] for s in seeds]
        c_files = [cuda_dir / f"{cuda_arm}_s{s}.json" for s in seeds]
        if all(f.exists() for f in c_files):
            c_vals = [json.loads(f.read_text())["val_ppl"] for f in c_files]
            st = paired_stats_full(m_vals, c_vals)
            mps_vs_cuda[label] = st
            print(f"  {label:16s} | MPS={st['arm_mean']:.3f}+/-{st['arm_std']:.3f} vs CUDA={st['base_mean']:.3f}+/-{st['base_std']:.3f} | d={st['delta_mean']:+.4f} (p={st['p_value']:.4f})", flush=True)

    print("\n=== 3. UNBIASED BASELINE-ANCHORED BUCKET & SEEN-VS-UNSEEN N-GRAM ANALYSIS (FULL 282,624 val.bin) ===", flush=True)
    counts = build_val_ngram_train_counts(data_dir)
    base_nlls = [np.load(str(nll_dir / f"3d_mps_baseline_s{s}.npy")) for s in seeds]

    # Leave-one-seed-out (cross-seed) unbiased baseline-anchored hard10% masks:
    # For seed i, define top-10% using the mean NLL of the OTHER seeds j != i of 3d_mps_baseline
    # so BOTH baseline[i] and arm[i] are strictly out-of-sample with ZERO regression-to-the-mean bias!
    hard10_masks, rest90_masks = [], []
    for i in range(len(base_nlls)):
        other_mean = np.mean([base_nlls[j] for j in range(len(base_nlls)) if j != i], axis=0)
        k10 = int(0.10 * len(other_mean))
        thresh = np.partition(other_mean, -k10)[-k10]
        m_h = other_mean >= thresh
        hard10_masks.append(m_h)
        rest90_masks.append(~m_h)

    pos_t = np.tile(np.arange(256), 282624 // 256)
    freq_buckets = {
        "tok_rare_lt500": [counts["y_unigram_count"] < 500] * len(seeds),
        "tok_mid_500_4999": [(counts["y_unigram_count"] >= 500) & (counts["y_unigram_count"] < 5000)] * len(seeds),
        "tok_freq_ge5000": [counts["y_unigram_count"] >= 5000] * len(seeds),
        "ng2_unseen_0": [counts["x_2gram_count"] == 0] * len(seeds),
        "ng2_unseen_real_tgt0": [(counts["x_2gram_count"] == 0) & (pos_t > 0)] * len(seeds),
        "ng2_rare_1_5": [(counts["x_2gram_count"] >= 1) & (counts["x_2gram_count"] <= 5)] * len(seeds),
        "ng2_mid_6_50": [(counts["x_2gram_count"] >= 6) & (counts["x_2gram_count"] <= 50)] * len(seeds),
        "ng2_freq_gt50": [counts["x_2gram_count"] > 50] * len(seeds),
        "ng3_unseen_0": [counts["x_3gram_count"] == 0] * len(seeds),
        "ng3_rare_1_5": [(counts["x_3gram_count"] >= 1) & (counts["x_3gram_count"] <= 5)] * len(seeds),
        "ng3_mid_6_50": [(counts["x_3gram_count"] >= 6) & (counts["x_3gram_count"] <= 50)] * len(seeds),
        "ng3_freq_gt50": [counts["x_3gram_count"] > 50] * len(seeds),
    }

    bucket_analysis: dict[str, dict] = {}
    for arm_name in [
        "3d_engram_narrow",
        "3d_engram_wide",
        "3d_engram_large",
        "3d_engram_narrow_plus_ag",
        "3d_mps_direct_ag",
        "3d_dense_iso_active",
    ]:
        files = [nll_dir / f"{arm_name}_s{s}.npy" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        arm_nlls = [np.load(str(f)) for f in files]
        rec = {
            "base_anchored_hard10": _score_bucket_3seed(arm_nlls, base_nlls, hard10_masks),
            "base_anchored_rest90": _score_bucket_3seed(arm_nlls, base_nlls, rest90_masks),
        }
        for bname, bmasks in freq_buckets.items():
            rec[bname] = _score_bucket_3seed(arm_nlls, base_nlls, bmasks)
        bucket_analysis[arm_name] = rec
        print(
            f"  {arm_name:24s} | hard10={rec['base_anchored_hard10']['delta_mean']:+.4f} "
            f"| tokRare={rec['tok_rare_lt500']['delta_mean']:+.4f} "
            f"| 3g_unseen={rec['ng3_unseen_0']['delta_mean']:+.4f} "
            f"| 3g_rare={rec['ng3_rare_1_5']['delta_mean']:+.4f} "
            f"| 3g_freq={rec['ng3_freq_gt50']['delta_mean']:+.4f}",
            flush=True,
        )

    on_off_buckets: dict[str, dict] = {}
    for arm_name in ["3d_engram_narrow", "3d_engram_wide", "3d_engram_large", "3d_engram_narrow_plus_ag"]:
        f_on = [nll_dir / f"{arm_name}_s{s}.npy" for s in seeds]
        f_off = [nll_dir / f"{arm_name}_s{s}_engram_off.npy" for s in seeds]
        if not (all(f.exists() for f in f_on) and all(f.exists() for f in f_off)):
            continue
        n_on = [np.load(str(f)) for f in f_on]
        n_off = [np.load(str(f)) for f in f_off]
        rec = {
            "base_anchored_hard10": _score_bucket_3seed(n_on, n_off, hard10_masks),
            "base_anchored_rest90": _score_bucket_3seed(n_on, n_off, rest90_masks),
        }
        for bname, bmasks in freq_buckets.items():
            rec[bname] = _score_bucket_3seed(n_on, n_off, bmasks)
        on_off_buckets[arm_name] = rec
        print(
            f"  [On-Off] {arm_name:18s} | hard10={rec['base_anchored_hard10']['delta_mean']:+.4f} "
            f"| 3g_unseen={rec['ng3_unseen_0']['delta_mean']:+.4f} "
            f"| 3g_rare={rec['ng3_rare_1_5']['delta_mean']:+.4f} "
            f"| 3g_freq={rec['ng3_freq_gt50']['delta_mean']:+.4f}",
            flush=True,
        )

    print("\n=== 4. PTQ DEGRADATION GAPS & ENGRAM-ON - ENGRAM-OFF 3-SEED STATS ===", flush=True)
    ptq_gaps = {}
    on_off_summary = {}
    for arm_name, meta in prereg["arms"].items():
        if meta["family"] not in ("A", "B"):
            continue
        items = [json.loads((OUT_DIR / f"{arm_name}_s{s}.json").read_text()) for s in seeds if (OUT_DIR / f"{arm_name}_s{s}.json").exists()]
        if len(items) != len(seeds):
            continue
        fp = [x["val_ppl"] for x in items]
        w4r8 = [x["ptq"]["w4a8"]["val_ppl"] for x in items]
        rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items]
        e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items]
        entry = {
            "fp32_mean": round(float(np.mean(fp)), 3),
            "w4a8_ram8_gap_mean": round(float(np.mean(np.array(w4r8) - np.array(fp))), 3),
            "rs1_gap_mean": round(float(np.mean(np.array(rs1) - np.array(fp))), 3),
            "e8_gap_mean": round(float(np.mean(np.array(e8) - np.array(fp))), 3),
        }
        if "w4a8_all" in items[0]["ptq"]:
            w4all = [x["ptq"]["w4a8_all"]["val_ppl"] for x in items]
            entry["w4a8_all_mean"] = round(float(np.mean(w4all)), 3)
            entry["w4a8_all_gap_mean"] = round(float(np.mean(np.array(w4all) - np.array(fp))), 3)
            entry["int4_vs_int8_table_delta"] = round(float(np.mean(np.array(w4all) - np.array(w4r8))), 3)
        ptq_gaps[arm_name] = entry
        if items[0].get("engram_ablation"):
            on_v = [x["engram_ablation"]["engram_on_ppl"] for x in items]
            off_v = [x["engram_ablation"]["engram_off_ppl"] for x in items]
            on_off_summary[arm_name] = paired_stats_full(on_v, off_v)
            print(
                f"  {arm_name:24s} | W4R8_gap={entry['w4a8_ram8_gap_mean']:+.3f} "
                f"| W4All_gap={entry.get('w4a8_all_gap_mean', 0.0):+.3f} "
                f"| On-Off={on_off_summary[arm_name]['delta_mean']:+.3f} (p={on_off_summary[arm_name]['p_value']:.5f})",
                flush=True,
            )

    print("\n=== 5. FAMILY C (4,096-FACT) SECONDARY METRICS (NLL, ENGRAM-OFF DROP, WT_PPL CROWDING-OUT) ===", flush=True)
    fam_c_sec = {}
    fc_dn = [json.loads((OUT_DIR / f"3d_fact_dense_4L_s{s}.json").read_text()) for s in seeds]
    fc_na = [json.loads((OUT_DIR / f"3d_fact_engram_narrow_s{s}.json").read_text()) for s in seeds]
    fc_wi = [json.loads((OUT_DIR / f"3d_fact_engram_wide_s{s}.json").read_text()) for s in seeds]
    fam_c_sec["narrow_vs_dense_fact_nll"] = paired_stats_full([x["fact_nll"] for x in fc_na], [x["fact_nll"] for x in fc_dn])
    fam_c_sec["narrow_vs_dense_wt_ppl"] = paired_stats_full([x["wikitext_val_ppl"] for x in fc_na], [x["wikitext_val_ppl"] for x in fc_dn])
    fam_c_sec["narrow_vs_wide_wt_ppl"] = paired_stats_full([x["wikitext_val_ppl"] for x in fc_na], [x["wikitext_val_ppl"] for x in fc_wi])
    fam_c_sec["narrow_vs_dense_w4r8_acc"] = paired_stats_full(
        [x["fact_w4a8_ram8"]["fact_exact_match_acc"] for x in fc_na],
        [x["fact_w4a8_ram8"]["fact_exact_match_acc"] for x in fc_dn],
    )
    fam_c_sec["narrow_on_minus_off_acc"] = paired_stats_full(
        [x["fact_exact_match_acc"] for x in fc_na],
        [x["fact_engram_off"]["fact_exact_match_acc"] for x in fc_na],
    )
    fam_c_sec["wide_on_minus_off_acc"] = paired_stats_full(
        [x["fact_exact_match_acc"] for x in fc_wi],
        [x["fact_engram_off"]["fact_exact_match_acc"] for x in fc_wi],
    )
    print(f"  4k-Fact narrow vs dense WT_PPL : {fam_c_sec['narrow_vs_dense_wt_ppl']['delta_mean']:+.3f} (p={fam_c_sec['narrow_vs_dense_wt_ppl']['p_value']:.5f})", flush=True)
    print(f"  4k-Fact narrow vs wide  WT_PPL : {fam_c_sec['narrow_vs_wide_wt_ppl']['delta_mean']:+.3f} (p={fam_c_sec['narrow_vs_wide_wt_ppl']['p_value']:.5f})", flush=True)
    print(f"  4k-Fact narrow On-Off acc      : {fam_c_sec['narrow_on_minus_off_acc']['delta_mean']:+.2f}% (Off={fam_c_sec['narrow_on_minus_off_acc']['base_mean']:.2f}%)", flush=True)
    print(f"  4k-Fact wide   On-Off acc      : {fam_c_sec['wide_on_minus_off_acc']['delta_mean']:+.2f}% (Off={fam_c_sec['wide_on_minus_off_acc']['base_mean']:.2f}%)", flush=True)

    print("\n=== 6. DECODE LATENCY & HOST-RAM OVERHEAD SUMMARY (B=1 & B=32) ===", flush=True)
    decode_summary = {}
    for arm_name, meta in prereg["arms"].items():
        if meta["family"] != "A":
            continue
        items = [json.loads((OUT_DIR / f"{arm_name}_s{s}.json").read_text()) for s in seeds if (OUT_DIR / f"{arm_name}_s{s}.json").exists()]
        if not items or not items[0].get("decode_bench"):
            continue
        rec = {}
        for k in ("mps_b1", "mps_hostram_b1", "mps_b32", "mps_hostram_b32", "cpu_b1"):
            vals = [x["decode_bench"][k] for x in items if k in x.get("decode_bench", {})]
            if vals:
                rec[k] = {
                    "n_seeds": len(vals),
                    "ms_per_step_mean": round(float(np.mean([v["ms_per_step"] for v in vals])), 3),
                    "tok_per_s_mean": round(float(np.mean([v["tok_per_s"] for v in vals])), 1),
                }
        decode_summary[arm_name] = rec
        b1 = rec.get("mps_b1", {}).get("ms_per_step_mean", 0.0)
        h1 = rec.get("mps_hostram_b1", {}).get("ms_per_step_mean", 0.0)
        b32 = rec.get("mps_b32", {}).get("tok_per_s_mean", 0.0)
        h32 = rec.get("mps_hostram_b32", {}).get("tok_per_s_mean", 0.0)
        c1 = rec.get("cpu_b1", {}).get("ms_per_step_mean", 0.0)
        print(f"  {arm_name:24s} | B1_MPS={b1:.3f}ms hostRAM={h1:.3f}ms CPU={c1:.3f}ms | B32_MPS={b32:7.1f} hostRAM={h32:7.1f} tok/s", flush=True)

    # Also compute W4A8-FP32 gap paired tests (absolute PPL and relative log(W4/FP32) nats),
    # Engram x direct_ag interaction test, and Family B HTPP N-gram bucket analysis
    gap_tests = {}
    rel_nat_gap_tests = {}
    for label, a_arm, b_arm in [
        ("6L_narrow_vs_base_w4gap", "3d_engram_narrow", "3d_mps_baseline"),
        ("6L_large_vs_base_w4gap", "3d_engram_large", "3d_mps_baseline"),
        ("htpp_engram_vs_isoflop_w4gap", "3d_htpp_engram_narrow", "3d_htpp_dense_4L_isoflop"),
        ("htpp_engram_vs_isotok_w4gap", "3d_htpp_engram_narrow", "3d_htpp_dense_4L_isotok"),
    ]:
        a_g = [json.loads((OUT_DIR / f"{a_arm}_s{s}.json").read_text()) for s in seeds]
        b_g = [json.loads((OUT_DIR / f"{b_arm}_s{s}.json").read_text()) for s in seeds]
        ga = [x["ptq"]["w4a8"]["val_ppl"] - x["val_ppl"] for x in a_g]
        gb = [x["ptq"]["w4a8"]["val_ppl"] - x["val_ppl"] for x in b_g]
        gap_tests[label] = paired_stats_full(ga, gb)
        ra = [float(np.log(x["ptq"]["w4a8"]["val_ppl"] / x["val_ppl"])) for x in a_g]
        rb = [float(np.log(x["ptq"]["w4a8"]["val_ppl"] / x["val_ppl"])) for x in b_g]
        rel_nat_gap_tests[label] = paired_stats_full(ra, rb)

    # Engram x direct_ag interaction: (narrow+ag - narrow) vs (direct_ag - base)
    def _load_metric(arm_n: str, key: str, is_w4: bool = False) -> list[float]:
        return [
            json.loads((OUT_DIR / f"{arm_n}_s{s}.json").read_text())["ptq"]["w4a8"]["val_ppl"]
            if is_w4
            else json.loads((OUT_DIR / f"{arm_n}_s{s}.json").read_text())[key]
            for s in seeds
        ]

    ag_on_eng_fp = [a - b for a, b in zip(_load_metric("3d_engram_narrow_plus_ag", "val_ppl"), _load_metric("3d_engram_narrow", "val_ppl"))]
    ag_on_base_fp = [a - b for a, b in zip(_load_metric("3d_mps_direct_ag", "val_ppl"), _load_metric("3d_mps_baseline", "val_ppl"))]
    ag_on_eng_w4 = [a - b for a, b in zip(_load_metric("3d_engram_narrow_plus_ag", "val_ppl", True), _load_metric("3d_engram_narrow", "val_ppl", True))]
    ag_on_base_w4 = [a - b for a, b in zip(_load_metric("3d_mps_direct_ag", "val_ppl", True), _load_metric("3d_mps_baseline", "val_ppl", True))]
    composition_interaction = {
        "fp32_ppl": paired_stats_full(ag_on_eng_fp, ag_on_base_fp),
        "w4a8_ram8_ppl": paired_stats_full(ag_on_eng_w4, ag_on_base_w4),
    }

    # Family B High-TPP N-gram bucket analysis (first 278,528 tokens matching bs=32 eval)
    htpp_buckets = {}
    hb_files = [nll_dir / f"3d_htpp_dense_4L_isoflop_s{s}.npy" for s in seeds]
    he_files = [nll_dir / f"3d_htpp_engram_narrow_s{s}.npy" for s in seeds]
    if all(f.exists() for f in hb_files) and all(f.exists() for f in he_files):
        hb_nlls = [np.load(str(f)) for f in hb_files]
        he_nlls = [np.load(str(f)) for f in he_files]
        nh = len(hb_nlls[0])
        c2h = counts["x_2gram_count"][:nh]
        c3h = counts["x_3gram_count"][:nh]
        for bname, mask in [
            ("ng2_unseen_0", c2h == 0),
            ("ng2_rare_1_5", (c2h >= 1) & (c2h <= 5)),
            ("ng2_mid_6_50", (c2h >= 6) & (c2h <= 50)),
            ("ng2_freq_gt50", c2h > 50),
            ("ng3_unseen_0", c3h == 0),
            ("ng3_rare_1_5", (c3h >= 1) & (c3h <= 5)),
            ("ng3_mid_6_50", (c3h >= 6) & (c3h <= 50)),
            ("ng3_freq_gt50", c3h > 50),
        ]:
            htpp_buckets[bname] = _score_bucket_3seed(he_nlls, hb_nlls, [mask] * len(seeds))

    analysis = {
        "integrity": integrity,
        "mps_vs_cuda_anchors": mps_vs_cuda,
        "bucket_fractions": {k: round(float(v[0].mean()), 4) for k, v in freq_buckets.items()},
        "baseline_anchored_buckets": bucket_analysis,
        "htpp_isoflop_ngram_buckets": htpp_buckets,
        "engram_on_minus_off_buckets": on_off_buckets,
        "engram_on_minus_off_3seed": on_off_summary,
        "ptq_gaps": ptq_gaps,
        "ptq_gap_paired_tests": gap_tests,
        "ptq_rel_nat_gap_paired_tests": rel_nat_gap_tests,
        "composition_interaction": composition_interaction,
        "family_c_secondary": fam_c_sec,
        "exploratory_32k_fact_stress_test": exp_fact32k,
        "decode_latency_summary": decode_summary,
    }
    (OUT_DIR / "analysis_gate3d.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"\n[Saved] {OUT_DIR / 'analysis_gate3d.json'}", flush=True)


if __name__ == "__main__":
    main()
