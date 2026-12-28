"""Phase 5 — Gate 5S Track 5S.1 Step 1.1: Zero-Byte Exact Minimum Bayes Risk (MBR) Decoding
over `K=8` N-Best Lists (`+0 B`, `< 0.1 ms` CPU).

Strictly tunes `(w_neural, w_ilm, len_bonus, tau, gamma)` on `val_clean + val_spk` ONLY
(ZERO blind test peeking!) and evaluates ONCE on all 2,418 blind test clips with
10,000-resample paired cluster bootstraps vs `beam8_lm` (`10.510%`) AND promoted
`5p_v3` ONNX MAP (`9.447%`).
"""

from __future__ import annotations

import gzip
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5n_nbest_metrics import (
    compute_v2_utterance_stats,
    levenshtein_distance,
    normalize_ptbr_eval,
    normalize_ptbr_truecase,
    paired_cluster_bootstrap_v2,
    paired_four_split_macro_bootstrap,
)
from math_for_llms.phase5.gate5n_nbest_rescore import (
    ALL_SPLITS,
    BLIND_SPLITS,
    VAL_SPLITS,
    load_common_vocab,
    select_hyps,
)
from math_for_llms.phase5.gate5p_ptbr_v3 import BUNDLE_SHA, GATE5N_DIR, ensure_nbest_bundle
from math_for_llms.phase5.gate5s_configs import V3_ONNX_REF_WER_4MEAN_PCT

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5s"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
GATE5Q_DIR = ROOT / "results" / "phase5_gate5q"
PREREG_PATH = ROOT / "phase5" / "gate5s_prereg.json"


def compute_pairwise_wer_matrix(texts: list[str]) -> np.ndarray:
    """Compute exact KxK normalized Levenshtein word edit distance matrix D[i, j] = WER(y_i, ref=y_j)."""
    K = len(texts)
    words = [normalize_ptbr_eval(t).split() for t in texts]
    D = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        wi = words[i]
        for j in range(K):
            if i == j:
                continue
            wj = words[j]
            if wi == wj:
                D[i, j] = 0.0
            else:
                D[i, j] = levenshtein_distance(wi, wj) / max(1, len(wj))
    return D


def precompute_mbr_split_cache(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    split: str,
) -> dict[str, Any]:
    """Precompute `(N, K_max)` arrays + `(N, K_max, K_max)` pairwise WER matrices for ultra-fast vectorized MBR."""
    refs = bundle[split]["refs"]
    nbests = bundle[split]["nbests"]
    n_sc = neural_scores[split]
    N = len(refs)
    K_max = max(len(nb) for nb in nbests)

    ac = np.full((N, K_max), -1e9, dtype=np.float64)
    lm4g = np.zeros((N, K_max), dtype=np.float64)
    ilm = np.zeros((N, K_max), dtype=np.float64)
    ntok = np.zeros((N, K_max), dtype=np.float64)
    nlm = np.zeros((N, K_max), dtype=np.float64)
    valid = np.zeros((N, K_max), dtype=np.bool_)
    D_mat = np.zeros((N, K_max, K_max), dtype=np.float64)

    norm_we = np.zeros((N, K_max), dtype=np.int32)
    tc_we = np.zeros((N, K_max), dtype=np.int32)
    tot_norm_w = 0
    tot_tc_w = 0

    for i in range(N):
        ref_n = normalize_ptbr_eval(refs[i]).split()
        ref_t = normalize_ptbr_truecase(refs[i]).split()
        tot_norm_w += len(ref_n)
        tot_tc_w += len(ref_t)
        nb = nbests[i]
        K = len(nb)
        texts = [h["text"] for h in nb]
        D_mat[i, :K, :K] = compute_pairwise_wer_matrix(texts)
        for k in range(K):
            h = nb[k]
            ac[i, k] = float(h["ac"])
            lm4g[i, k] = float(h["lm4g"])
            ilm[i, k] = float(h["ilm"])
            ntok[i, k] = float(h["n_toks"])
            nlm[i, k] = float(n_sc[i][k])
            valid[i, k] = True
            norm_we[i, k] = levenshtein_distance(ref_n, normalize_ptbr_eval(h["text"]).split())
            tc_we[i, k] = levenshtein_distance(ref_t, normalize_ptbr_truecase(h["text"]).split())

    return {
        "N": N,
        "K_max": K_max,
        "ac": ac,
        "lm4g": lm4g,
        "ilm": ilm,
        "ntok": ntok,
        "nlm": nlm,
        "valid": valid,
        "D": D_mat,
        "norm_we": norm_we,
        "tc_we": tc_we,
        "tot_norm_w": tot_norm_w,
        "tot_tc_w": tot_tc_w,
    }


def mbr_select_indices_from_cache(
    cache: dict[str, Any],
    w_neural: float,
    w_ilm: float,
    len_bonus: float,
    tau: float,
    gamma: float = 0.0,
    w_4gram: float = 0.0,
) -> np.ndarray:
    """Vectorized exact MBR / Hybrid-MBR argmin over `(N, K_max)`."""
    S = (
        cache["ac"]
        + w_neural * cache["nlm"]
        + w_4gram * cache["lm4g"]
        - w_ilm * cache["ilm"]
        + len_bonus * cache["ntok"]
    )
    S = np.where(cache["valid"], S, -1e18)
    scaled = tau * S
    m = np.max(scaled, axis=1, keepdims=True)
    ex = np.where(cache["valid"], np.exp(np.clip(scaled - m, -500.0, 0.0)), 0.0)
    p = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-30)  # (N, K)
    # Expected Bayes risk R[i, k] = sum_j D[i, k, j] * p[i, j]
    R = np.einsum("nkj,nj->nk", cache["D"], p)
    if gamma > 0.0:
        R = R - gamma * np.log(np.maximum(p, 1e-12))
    R = np.where(cache["valid"], R, 1e18)
    return np.argmin(R, axis=1)


def select_hyps_mbr(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    split: str,
    cfg: dict[str, Any],
) -> list[str]:
    """Select exact MBR hypothesis strings for `split` using locked config `cfg`."""
    w_n = float(cfg["w_neural"])
    w_4 = float(cfg.get("w_4gram", 0.0))
    w_i = float(cfg["w_ilm"])
    lb = float(cfg["len_bonus"])
    tau = float(cfg["tau"])
    gamma = float(cfg.get("gamma", 0.0))

    out: list[str] = []
    for nb, n_sc in zip(bundle[split]["nbests"], neural_scores[split]):
        K = len(nb)
        if K == 1:
            out.append(nb[0]["text"])
            continue
        texts = [h["text"] for h in nb]
        D = compute_pairwise_wer_matrix(texts)
        S = np.array(
            [
                float(h["ac"]) + w_n * float(s_n) + w_4 * float(h["lm4g"]) - w_i * float(h["ilm"]) + lb * float(h["n_toks"])
                for h, s_n in zip(nb, n_sc)
            ],
            dtype=np.float64,
        )
        scaled = tau * S
        scaled -= float(np.max(scaled))
        p = np.exp(np.clip(scaled, -500.0, 0.0))
        p /= float(np.sum(p))
        R = D @ p
        if gamma > 0.0:
            R = R - gamma * np.log(np.maximum(p, 1e-12))
        out.append(texts[int(np.argmin(R))])
    return out


def tune_mbr_on_val_only(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    mbr_grid: dict[str, Any],
    fixed_map_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Tune MBR strictly on `val_clean + val_spk` ONLY (ZERO blind test access!)."""
    c_clean = precompute_mbr_split_cache(bundle, neural_scores, "val_clean")
    c_spk = precompute_mbr_split_cache(bundle, neural_scores, "val_spk")
    idx_c = np.arange(c_clean["N"])
    idx_s = np.arange(c_spk["N"])

    w_ns = [float(fixed_map_weights["w_neural"])] if fixed_map_weights else [float(x) for x in mbr_grid["w_neural"]]
    w_is = [float(fixed_map_weights["w_ilm"])] if fixed_map_weights else [float(x) for x in mbr_grid["w_ilm"]]
    lbs = [float(fixed_map_weights["len_bonus"])] if fixed_map_weights else [float(x) for x in mbr_grid["len_bonus"]]
    taus = [float(x) for x in mbr_grid["tau"]]
    gammas = [float(x) for x in mbr_grid["gamma_hybrid"]]

    best_pure: dict[str, Any] | None = None
    best_pure_key: tuple[float, ...] = (1e9,)
    best_hybrid: dict[str, Any] | None = None
    best_hybrid_key: tuple[float, ...] = (1e9,)
    n_eval = 0

    for wn in w_ns:
        for wi in w_is:
            for lb in lbs:
                # Precompute base S once per (wn, wi, lb)
                S_c = np.where(c_clean["valid"], c_clean["ac"] + wn * c_clean["nlm"] - wi * c_clean["ilm"] + lb * c_clean["ntok"], -1e18)
                S_s = np.where(c_spk["valid"], c_spk["ac"] + wn * c_spk["nlm"] - wi * c_spk["ilm"] + lb * c_spk["ntok"], -1e18)
                for tau in taus:
                    # Clean posterior + risk
                    sc_c = tau * S_c
                    ex_c = np.where(c_clean["valid"], np.exp(np.clip(sc_c - np.max(sc_c, axis=1, keepdims=True), -500.0, 0.0)), 0.0)
                    p_c = ex_c / np.maximum(ex_c.sum(axis=1, keepdims=True), 1e-30)
                    R_c_base = np.einsum("nkj,nj->nk", c_clean["D"], p_c)
                    lp_c = np.log(np.maximum(p_c, 1e-12))

                    # Spk posterior + risk
                    sc_s = tau * S_s
                    ex_s = np.where(c_spk["valid"], np.exp(np.clip(sc_s - np.max(sc_s, axis=1, keepdims=True), -500.0, 0.0)), 0.0)
                    p_s = ex_s / np.maximum(ex_s.sum(axis=1, keepdims=True), 1e-30)
                    R_s_base = np.einsum("nkj,nj->nk", c_spk["D"], p_s)
                    lp_s = np.log(np.maximum(p_s, 1e-12))

                    for gamma in gammas:
                        n_eval += 1
                        Rc = np.where(c_clean["valid"], R_c_base - gamma * lp_c if gamma > 0.0 else R_c_base, 1e18)
                        Rs = np.where(c_spk["valid"], R_s_base - gamma * lp_s if gamma > 0.0 else R_s_base, 1e18)
                        pick_c = np.argmin(Rc, axis=1)
                        pick_s = np.argmin(Rs, axis=1)

                        wc = 100.0 * float(c_clean["norm_we"][idx_c, pick_c].sum()) / max(1, c_clean["tot_norm_w"])
                        ws = 100.0 * float(c_spk["norm_we"][idx_s, pick_s].sum()) / max(1, c_spk["tot_norm_w"])
                        wm = 0.5 * (wc + ws)
                        tc_c = 100.0 * float(c_clean["tc_we"][idx_c, pick_c].sum()) / max(1, c_clean["tot_tc_w"])
                        tc_s = 100.0 * float(c_spk["tc_we"][idx_s, pick_s].sum()) / max(1, c_spk["tot_tc_w"])
                        tc_m = 0.5 * (tc_c + tc_s)

                        key = (round(wm, 6), round(tc_m, 6), round(gamma, 6), round(abs(wn - 0.5), 6), round(abs(tau - 0.25), 6))
                        rec = {
                            "w_neural": wn,
                            "w_4gram": 0.0,
                            "w_ilm": wi,
                            "len_bonus": lb,
                            "tau": tau,
                            "gamma": gamma,
                            "val_clean_norm_wer": round(wc, 3),
                            "val_spk_norm_wer": round(ws, 3),
                            "val_mean_norm_wer": round(wm, 3),
                            "val_clean_tc_wer": round(tc_c, 3),
                            "val_spk_tc_wer": round(tc_s, 3),
                            "val_mean_tc_wer": round(tc_m, 3),
                        }
                        if gamma == 0.0 and key < best_pure_key:
                            best_pure_key = key
                            best_pure = rec
                        if key < best_hybrid_key:
                            best_hybrid_key = key
                            best_hybrid = rec

    assert best_pure is not None and best_hybrid is not None
    return {
        "n_grid_points": n_eval,
        "best_pure_mbr": best_pure,
        "best_hybrid_mbr": best_hybrid,
    }


def evaluate_mbr_blind_once(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    mbr_cfg: dict[str, Any],
    b8_utts: dict[str, list[dict[str, Any]]],
    v3_utts: dict[str, list[dict[str, Any]]],
    common_vocab: set[str] | None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a locked MBR config ONCE on all 4 blind test splits with 10k paired cluster bootstraps."""
    per_split: dict[str, Any] = {}
    cand_utts: dict[str, list[dict[str, Any]]] = {}
    boot_b8: dict[str, Any] = {}
    boot_v3: dict[str, Any] = {}

    for sp in ALL_SPLITS:
        hyps = select_hyps_mbr(bundle, neural_scores, sp, mbr_cfg)
        summ, utts = compute_v2_utterance_stats(bundle[sp]["refs"], hyps, common_vocab=common_vocab)
        per_split[sp] = summ
        cand_utts[sp] = utts
        if sp in BLIND_SPLITS:
            boot_b8[sp] = {
                m: paired_cluster_bootstrap_v2(b8_utts[sp], utts, metric=m, n_boot=n_boot, seed=boot_seed)
                for m in ("wer", "kp_wer", "tc_wer")
            }
            boot_v3[sp] = {
                m: paired_cluster_bootstrap_v2(v3_utts[sp], utts, metric=m, n_boot=n_boot, seed=boot_seed)
                for m in ("wer", "kp_wer", "tc_wer")
            }

    macro_b8 = {
        m: paired_four_split_macro_bootstrap(b8_utts, cand_utts, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed)
        for m in ("wer", "kp_wer", "tc_wer")
    }
    macro_v3 = {
        m: paired_four_split_macro_bootstrap(v3_utts, cand_utts, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed)
        for m in ("wer", "kp_wer", "tc_wer")
    }

    blind_means = {
        "norm_wer_pct": round(float(np.mean([per_split[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3),
        "kp_wer_pct": round(float(np.mean([per_split[s]["kp_wer_pct"] for s in BLIND_SPLITS])), 3),
        "tc_wer_pct": round(float(np.mean([per_split[s]["tc_wer_pct"] for s in BLIND_SPLITS])), 3),
        "punct_f1_pct": round(float(np.mean([per_split[s]["punct_f1_pct"] for s in BLIND_SPLITS])), 2),
        "case_acc_pct": round(float(np.mean([per_split[s]["case_acc_pct"] for s in BLIND_SPLITS])), 2),
        "proper_noun_err_pct": round(float(np.mean([per_split[s]["proper_noun_err_pct"] for s in BLIND_SPLITS])), 2),
        "oov_err_pct": round(float(np.mean([per_split[s]["oov_err_pct"] for s in BLIND_SPLITS])), 2),
    }

    return {
        "locked_cfg": mbr_cfg,
        "per_split": per_split,
        "blind_4split_means": blind_means,
        "bootstrap_vs_beam8_lm": {"by_split": boot_b8, "four_split_macro": macro_b8},
        "bootstrap_vs_v3_onnx_map": {"by_split": boot_v3, "four_split_macro": macro_v3},
    }


def benchmark_mbr_cpu_overhead(bundle: dict[str, Any], neural_scores: dict[str, list[list[float]]], cfg: dict[str, Any], n_utts: int = 100) -> dict[str, Any]:
    """Measure exact pure-Python/NumPy CPU overhead of 8x8 MBR selection per clip."""
    nbests = [nb for nb in bundle["fleurs_test_clean"]["nbests"] if len(nb) == 8][:n_utts]
    n_scs = [sc for nb, sc in zip(bundle["fleurs_test_clean"]["nbests"], neural_scores["fleurs_test_clean"]) if len(nb) == 8][:n_utts]
    w_n, w_i, lb, tau, gamma = float(cfg["w_neural"]), float(cfg["w_ilm"]), float(cfg["len_bonus"]), float(cfg["tau"]), float(cfg.get("gamma", 0.0))

    times_ms = []
    for nb, n_sc in zip(nbests, n_scs):
        t0 = time.perf_counter()
        texts = [h["text"] for h in nb]
        D = compute_pairwise_wer_matrix(texts)
        S = np.array([float(h["ac"]) + w_n * float(s_n) - w_i * float(h["ilm"]) + lb * float(h["n_toks"]) for h, s_n in zip(nb, n_sc)], dtype=np.float64)
        scaled = tau * S
        scaled -= float(np.max(scaled))
        p = np.exp(np.clip(scaled, -500.0, 0.0))
        p /= float(np.sum(p))
        R = D @ p
        if gamma > 0.0:
            R = R - gamma * np.log(np.maximum(p, 1e-12))
        _ = int(np.argmin(R))
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "n_utts": len(times_ms),
        "median_ms_per_8hyp_clip": round(float(statistics.median(times_ms)), 4),
        "mean_ms_per_8hyp_clip": round(float(np.mean(times_ms)), 4),
        "p95_ms_per_8hyp_clip": round(float(np.percentile(times_ms, 95)), 4),
    }


def run_step11_mbr_v3_onnx() -> dict[str, Any]:
    print("=== Phase 5 — Gate 5S Track 5S.1 Step 1.1: Zero-Byte Exact MBR on Promoted 5p_v3 ONNX ===", flush=True)
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    mbr_grid = prereg["track_5s1"]["step_1_1_mbr_grid"]

    bundle, b_sha = ensure_nbest_bundle()
    assert b_sha == BUNDLE_SHA
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")

    with gzip.open(GATE5Q_DIR / "nbest_scores_onnx_v3_w4a8.json.gz", "rt", encoding="utf-8") as f:
        v3_onnx_scores = json.load(f)

    # Exact reference utterances: beam8_lm & 5p_v3 ONNX MAP (9.447%)
    v3_5p_eval = json.loads((GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json").read_text(encoding="utf-8"))
    locked_5p_map = v3_5p_eval["modes"]["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["locked_weights"]

    b8_utts, v3_utts, v3_wers = {}, {}, {}
    for sp in ALL_SPLITS:
        _, b8_utts[sp] = compute_v2_utterance_stats(bundle[sp]["refs"], [nb[0]["text"] for nb in bundle[sp]["nbests"]], common_vocab=common_vocab)
        hyps_v3 = select_hyps(bundle, v3_onnx_scores, sp, locked_5p_map)
        summ_v3, v3_utts[sp] = compute_v2_utterance_stats(bundle[sp]["refs"], hyps_v3, common_vocab=common_vocab)
        if sp in BLIND_SPLITS:
            v3_wers[sp] = summ_v3["norm_wer_pct"]
    v3_4mean = round(float(np.mean(list(v3_wers.values()))), 3)
    assert abs(v3_4mean - V3_ONNX_REF_WER_4MEAN_PCT) < 1e-3, f"v3 ONNX MAP mismatch: {v3_4mean}"
    print(f"  [Verified Reference] 5p_v3 ONNX MAP 4-split mean WER = {v3_4mean:.3f}% ({v3_wers})", flush=True)

    # 1. Fixed 5p_v3 MAP weights + val-only tau/gamma (ultra-low-DoF zero-overfit MBR!)
    tun_fixed = tune_mbr_on_val_only(bundle, v3_onnx_scores, mbr_grid, fixed_map_weights=locked_5p_map)
    # 2. Full pre-registered val-only grid (w_neural, w_ilm, len_bonus, tau, gamma)
    tun_full = tune_mbr_on_val_only(bundle, v3_onnx_scores, mbr_grid, fixed_map_weights=None)

    print(f"  [Val-Only Fixed-5P Pure MBR]   val={tun_fixed['best_pure_mbr']['val_mean_norm_wer']:.3f}% cfg={tun_fixed['best_pure_mbr']}", flush=True)
    print(f"  [Val-Only Fixed-5P Hybrid MBR] val={tun_fixed['best_hybrid_mbr']['val_mean_norm_wer']:.3f}% cfg={tun_fixed['best_hybrid_mbr']}", flush=True)
    print(f"  [Val-Only Full-Grid Pure MBR]  val={tun_full['best_pure_mbr']['val_mean_norm_wer']:.3f}% cfg={tun_full['best_pure_mbr']}", flush=True)
    print(f"  [Val-Only Full-Grid Hyb MBR]   val={tun_full['best_hybrid_mbr']['val_mean_norm_wer']:.3f}% cfg={tun_full['best_hybrid_mbr']}", flush=True)

    # Evaluate locked configs ONCE on blind 2,418 clips
    ev_fixed_pure = evaluate_mbr_blind_once(bundle, v3_onnx_scores, tun_fixed["best_pure_mbr"], b8_utts, v3_utts, common_vocab)
    ev_fixed_hyb = evaluate_mbr_blind_once(bundle, v3_onnx_scores, tun_fixed["best_hybrid_mbr"], b8_utts, v3_utts, common_vocab)
    ev_full_pure = evaluate_mbr_blind_once(bundle, v3_onnx_scores, tun_full["best_pure_mbr"], b8_utts, v3_utts, common_vocab)
    ev_full_hyb = evaluate_mbr_blind_once(bundle, v3_onnx_scores, tun_full["best_hybrid_mbr"], b8_utts, v3_utts, common_vocab)
    overhead = benchmark_mbr_cpu_overhead(bundle, v3_onnx_scores, tun_full["best_pure_mbr"])

    for label, ev in [
        ("Fixed-5P Pure MBR", ev_fixed_pure),
        ("Fixed-5P Hybrid MBR", ev_fixed_hyb),
        ("Full-Grid Pure MBR", ev_full_pure),
        ("Full-Grid Hybrid MBR", ev_full_hyb),
    ]:
        bm = ev["blind_4split_means"]
        bv = ev["bootstrap_vs_v3_onnx_map"]["four_split_macro"]["wer"]
        ps = ev["per_split"]
        print(
            f"  [BLIND 2,418 | {label:20s}] 4-Mean={bm['norm_wer_pct']:.3f}% "
            f"(Δ vs v3 MAP={bv['diff_b_minus_a']:+.3f}pp, p={bv['p_value_two_sided']:.4f}) | "
            f"fl_c={ps['fleurs_test_clean']['norm_wer_pct']:.2f}% fl_s={ps['fleurs_test_spk']['norm_wer_pct']:.2f}% "
            f"cv_c={ps['cv_test_clean']['norm_wer_pct']:.2f}% cv_s={ps['cv_test_spk']['norm_wer_pct']:.2f}%",
            flush=True,
        )
    print(f"  [CPU MBR 8x8 Overhead] median={overhead['median_ms_per_8hyp_clip']:.4f} ms/clip (p95={overhead['p95_ms_per_8hyp_clip']:.4f} ms)", flush=True)

    rep = {
        "step": "5S.1_step_1_1_zero_byte_mbr_v3_onnx",
        "bundle_sha256": b_sha,
        "extra_bytes": 0,
        "v3_onnx_map_reference": {
            "locked_weights": locked_5p_map,
            "blind_4split_macro_wer_pct": v3_4mean,
            "per_split_norm_wer_pct": v3_wers,
        },
        "mbr_cpu_overhead": overhead,
        "val_tuning_fixed_5p": tun_fixed,
        "val_tuning_full_grid": tun_full,
        "blind_evals": {
            "fixed_5p_pure_mbr": ev_fixed_pure,
            "fixed_5p_hybrid_mbr": ev_fixed_hyb,
            "full_grid_pure_mbr": ev_full_pure,
            "full_grid_hybrid_mbr": ev_full_hyb,
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(OUT_DIR / "track_5s1_step11_mbr_v3_onnx.json", rep)
    return rep


if __name__ == "__main__":
    run_step11_mbr_v3_onnx()
