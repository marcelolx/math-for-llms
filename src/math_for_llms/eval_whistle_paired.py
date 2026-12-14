"""Suite 3: Unified Native Cactus CPU Benchmark & Paired Cluster-Bootstrap CIs.

Evaluates `v5_soup`, `v6_adamw_ctrl`, and `v6_muon_qat` back-to-back in ONE unified run
with the identical Cactus binary, test manifests, and speaker-sim audio transforms:
  - Full FLEURS pt_br test (909 clips, 346 unique sentences) — Clean & Speaker-Sim
  - Full Common Voice 17 pt test (300 clips) — Clean & Speaker-Sim

Computes exact utterance-level word error counts and 10,000-resample **cluster-level
paired bootstrap 95% confidence intervals** (clustering FLEURS by unique normalized
reference sentence so repeated prompts across speakers are never treated as independent!)
and two-sided paired bootstrap p-values for every pairwise comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import cactus
import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHISTLE_ROOT = Path(r"C:\Users\marce\projects\explorations\whistle-ptbr")
DEFAULT_RUNS_ROOT = Path(r"C:\Users\marce\projects\explorations\math-for-llms\runs")
DEFAULT_OUT = ROOT / "results" / "suite3_paired_bootstrap.json"


def eval_model_utterances(rows: list[dict], cact_path: Path, norm_fn, label: str, ds_name: str) -> dict:
    assert cact_path.exists(), f"Missing .cact file: {cact_path}"
    # Warmup
    if rows:
        cactus.transcribe(rows[0]["wav"], weights=str(cact_path), language="pt")

    refs, hyps, times_ms, utt_stats = [], [], [], []
    tot_audio = sum(r["duration"] for r in rows)
    t_start = time.perf_counter()

    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        out = cactus.transcribe(r["wav"], weights=str(cact_path), language="pt")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hyp = (out.get("text") or "").strip()
        ref_n = norm_fn(r["text"])
        hyp_n = norm_fn(hyp)
        refs.append(ref_n)
        hyps.append(hyp_n)
        times_ms.append(dt_ms)

        m = jiwer.process_words(ref_n, hyp_n)
        edits = int(m.substitutions + m.deletions + m.insertions)
        n_words = int(m.hits + m.substitutions + m.deletions)
        utt_stats.append({
            "idx": i,
            "ref_norm": ref_n,
            "edits": edits,
            "words": n_words,
        })
        if (i + 1) % 150 == 0 or (i + 1) == len(rows):
            print(f"    [{label} | {ds_name}] {i+1}/{len(rows)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    wer_pct = float(jiwer.wer(refs, hyps) * 100.0)
    cer_pct = float(jiwer.cer(refs, hyps) * 100.0)
    tot_wall = sum(times_ms) / 1000.0
    p50_ms = float(sorted(times_ms)[len(times_ms) // 2]) if times_ms else 0.0
    return {
        "model": label,
        "dataset": ds_name,
        "cact": str(cact_path),
        "n_clips": len(rows),
        "n_unique_refs": len({u["ref_norm"] for u in utt_stats}),
        "wer_pct": round(wer_pct, 2),
        "cer_pct": round(cer_pct, 2),
        "rtf": round(tot_wall / max(1e-6, tot_audio), 4),
        "p50_ms": round(p50_ms, 1),
        "size_mb": round(cact_path.stat().st_size / (1024 * 1024), 2),
        "utt_stats": utt_stats,
    }


def paired_cluster_bootstrap(
    utts_a: list[dict],
    utts_b: list[dict],
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Cluster-level paired bootstrap for WER(B) - WER(A) (negative = B improves over A!).
    Groups utterances sharing the same normalized `ref_norm` into one cluster so
    multi-speaker repetitions in FLEURS are resampled together.
    """
    assert len(utts_a) == len(utts_b)
    clusters: dict[str, list[int]] = {}
    for i, u in enumerate(utts_a):
        clusters.setdefault(u["ref_norm"], []).append(i)

    # Pre-aggregate per-cluster (edits_a, edits_b, words)
    c_ea, c_eb, c_w = [], [], []
    for idxs in clusters.values():
        c_ea.append(sum(utts_a[i]["edits"] for i in idxs))
        c_eb.append(sum(utts_b[i]["edits"] for i in idxs))
        c_w.append(sum(utts_a[i]["words"] for i in idxs))
    ea = np.array(c_ea, dtype=np.float64)
    eb = np.array(c_eb, dtype=np.float64)
    w = np.array(c_w, dtype=np.float64)
    n_c = len(w)

    wer_a = 100.0 * ea.sum() / max(1.0, w.sum())
    wer_b = 100.0 * eb.sum() / max(1.0, w.sum())
    obs_diff = wer_b - wer_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    sum_w = np.maximum(1.0, w[idx].sum(axis=1))
    boot_diffs = 100.0 * (eb[idx].sum(axis=1) - ea[idx].sum(axis=1)) / sum_w

    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value (fraction of bootstrap draws crossing 0)
    p_pos = float(np.mean(boot_diffs >= 0.0))
    p_neg = float(np.mean(boot_diffs <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "n_clusters": n_c,
        "wer_a_pct": round(float(wer_a), 2),
        "wer_b_pct": round(float(wer_b), 2),
        "diff_b_minus_a_pp": round(float(obs_diff), 2),
        "ci95_lo_pp": round(float(ci_lo), 2),
        "ci95_hi_pp": round(float(ci_hi), 2),
        "p_value_two_sided": round(float(p_two), 4),
        "significant_at_0.05": bool(ci_lo > 0.0 or ci_hi < 0.0),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--whistle-root", type=str, default=str(DEFAULT_WHISTLE_ROOT))
    p.add_argument("--v5-cact", type=str, default=str(DEFAULT_WHISTLE_ROOT / "exports" / "whistle-ptbr.cact"))
    p.add_argument("--adamw-cact", type=str, default=str(DEFAULT_RUNS_ROOT / "v6_adamw_ctrl" / "whistle-ptbr-v6_adamw_ctrl.cact"))
    p.add_argument("--muon-cact", type=str, default=str(DEFAULT_RUNS_ROOT / "v6_muon_qat" / "whistle-ptbr-v6-muon.cact"))
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--no-utt-stats", action="store_true", help="Omit per-utterance edits/words from saved JSON")
    args = p.parse_args()

    whistle_root = Path(args.whistle_root)
    sys.path.insert(0, str(whistle_root / "src"))
    from whistle_ptbr.benchmark import NORM, _prepare_speaker_sim_rows, load_jsonl

    fleurs_rows = load_jsonl(whistle_root / "data" / "fleurs_test.jsonl")
    cv_rows = load_jsonl(whistle_root / "data" / "cv_test.jsonl")
    fleurs_spk = _prepare_speaker_sim_rows(fleurs_rows, seed=12345)
    cv_spk = _prepare_speaker_sim_rows(cv_rows, seed=12345)

    datasets = [
        ("fleurs_clean", fleurs_rows),
        ("cv17_clean", cv_rows),
        ("fleurs_spk", fleurs_spk),
        ("cv17_spk", cv_spk),
    ]
    models = [
        ("v5_soup", Path(args.v5_cact)),
        ("v6_adamw_ctrl", Path(args.adamw_cact)),
        ("v6_muon_qat", Path(args.muon_cact)),
    ]

    raw: dict[str, dict[str, dict]] = {}
    summary_models: dict[str, dict] = {}

    for m_label, m_path in models:
        print(f"\n=== Unified Cactus Eval: {m_label} ({m_path.name}) ===", flush=True)
        raw[m_label] = {}
        summary_models[m_label] = {"cact": str(m_path)}
        wers = []
        for ds_name, rows in datasets:
            r = eval_model_utterances(rows, m_path, NORM, m_label, ds_name)
            raw[m_label][ds_name] = r
            summary_models[m_label][ds_name] = {k: v for k, v in r.items() if k != "utt_stats"}
            wers.append(r["wer_pct"])
        summary_models[m_label]["mean_4bench_wer"] = round(float(np.mean(wers)), 2)
        summary_models[m_label]["mean_2clean_wer"] = round(float(np.mean(wers[:2])), 2)
        print(
            f"  [{m_label}] FLEURS={wers[0]:.2f}% | CV17={wers[1]:.2f}% | "
            f"FLEURS-Spk={wers[2]:.2f}% | CV17-Spk={wers[3]:.2f}% | 4-Mean={summary_models[m_label]['mean_4bench_wer']:.2f}%",
            flush=True,
        )

    pairs = [
        ("v6_adamw_ctrl_vs_v5_soup", "v5_soup", "v6_adamw_ctrl"),
        ("v6_muon_qat_vs_v5_soup", "v5_soup", "v6_muon_qat"),
        ("v6_muon_qat_vs_v6_adamw_ctrl", "v6_adamw_ctrl", "v6_muon_qat"),
    ]
    comparisons: dict[str, dict] = {}
    print("\n=== Cluster-Level Paired Bootstrap 95% CIs (10,000 resamples) ===", flush=True)
    for cname, ma, mb in pairs:
        comparisons[cname] = {}
        for ds_name, _ in datasets:
            c = paired_cluster_bootstrap(raw[ma][ds_name]["utt_stats"], raw[mb][ds_name]["utt_stats"])
            comparisons[cname][ds_name] = c
            sig = "*" if c["significant_at_0.05"] else "ns"
            print(
                f"  {cname:30s} | {ds_name:12s} | {c['wer_a_pct']:5.2f}% -> {c['wer_b_pct']:5.2f}% "
                f"(d={c['diff_b_minus_a_pp']:+.2f} pp, 95% CI [{c['ci95_lo_pp']:+.2f}, {c['ci95_hi_pp']:+.2f}], p={c['p_value_two_sided']:.4f} {sig})",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"models": summary_models, "paired_bootstrap": comparisons}
    if not args.no_utt_stats:
        payload["utterance_stats"] = {
            m: {ds: raw[m][ds]["utt_stats"] for ds, _ in datasets}
            for m, _ in models
        }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Suite 3 Paired Eval] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
