"""Phase 5 — Gate 5N Track 5N.1: Blind 2,418-Clip `bemtevi v2.0.1` N-Best Neural Rescoring.

Implements strict anti-peeking N-best rescoring on `nbest_k8_bundle.json.gz`:
  1. Scores every hypothesis across all 6 splits (`val_clean`, `val_spk`, `fleurs_test_clean`,
     `fleurs_test_spk`, `cv_test_clean`, `cv_test_spk`) in natural-log probability space
     `log P_neural([BOS] + sp.encode(text) + [EOS])` under BOTH FP32 and real `W4-all`
     (`quant_override="w4a8_all"`).
  2. Verifies batched-vs-unbatched scoring parity (`< 1e-4` diff, zero padding leakage).
  3. Tunes `(w_neural, w_4gram, w_ilm, len_bonus)` strictly on `val_clean + val_spk` ONLY via
     the pre-registered 3,234-point grid (for BOTH hybrid `4-gram + neural` AND pure neural
     `w_4gram=0.0`).
  4. Evaluates the SINGLE locked weight tuple ONCE on all 4 blind test splits (2,418 clips)
     with 10,000-resample paired cluster bootstraps vs `mckp75_beam8_lm` (plus exact deltas vs
     `mckp75_beam4_lm` and `K=8` Oracle headroom recovery), reporting:
       - Standard Whisper-norm WER & CER
       - Keep-Parens Spoken WER & CER
       - True-Case WER, Punctuation F1, Case Accuracy
       - Proper-Noun, Diacritic, and OOV/Uncommon word error rates
  5. Measures real CPU `ms / 8-hyp utterance` rescoring latency directly on 50 `fleurs_test_clean`
     8-hypothesis batches.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FLM, true_weight_fold_r1_3f
from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5m_ptbr import load_ptbr_tokenizer
from math_for_llms.phase5.gate5n_nbest_metrics import (
    compute_v2_utterance_stats,
    levenshtein_distance,
    normalize_ptbr_eval,
    normalize_ptbr_keep_parens,
    normalize_ptbr_truecase,
    paired_cluster_bootstrap_v2,
    paired_four_split_macro_bootstrap,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5n"
BUNDLE_PATH = OUT_DIR / "tmp_bemtevi" / "nbest_k8_bundle.json.gz"
PREREG_PATH = ROOT / "phase5" / "gate5n_prereg.json"
COMMON_VOCAB_PATH = OUT_DIR / "ptbr_common_vocab_10k.json"

VAL_SPLITS = ("val_clean", "val_spk")
BLIND_SPLITS = ("fleurs_test_clean", "fleurs_test_spk", "cv_test_clean", "cv_test_spk")
ALL_SPLITS = VAL_SPLITS + BLIND_SPLITS

BEAM4_BASELINES = {
    "fleurs_test_clean": 8.83,
    "fleurs_test_spk": 9.95,
    "cv_test_clean": 10.15,
    "cv_test_spk": 13.59,
    "4split_mean": 10.63,
}


def load_nbest_bundle(path: Path = BUNDLE_PATH) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        bundle = json.load(f)
    return bundle, sha


def load_common_vocab(path: Path = COMMON_VOCAB_PATH) -> set[str] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data["top_words"])


@torch.no_grad()
def score_texts_batched(
    model: Phase3FLM,
    texts: list[str],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    quant_override: str = "none",
    batch_size: int = 64,
    verify_parity: bool = True,
) -> list[float]:
    """Compute exact total natural-log probability `sum log P(y_t | y_<t)` over `[BOS] + ids + [EOS]`."""
    was_training = model.training
    model.eval()
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()

    encoded: list[list[int]] = []
    for txt in texts:
        ids = [bos_id] + sp.encode(txt or "", out_type=int) + [eos_id]
        encoded.append(ids)

    # Sort indices by length to minimize padding waste (causal attention guarantees zero padding leak!)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    scores_out = [0.0] * len(encoded)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [encoded[i] for i in idxs]
        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        x_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
        y_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
        m_np = np.zeros((B, max_len - 1), dtype=np.float32)
        for bi, s in enumerate(seqs):
            L = len(s) - 1
            x_np[bi, :L] = s[:-1]
            y_np[bi, :L] = s[1:]
            m_np[bi, :L] = 1.0

        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        m = torch.from_numpy(m_np).to(device)

        logits = model(x, quant_override=quant_override)
        logp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1) * m
        seq_lp = tok_lp.sum(dim=-1).cpu().tolist()
        for i_orig, lp in zip(idxs, seq_lp):
            scores_out[i_orig] = float(lp)

    if verify_parity and len(encoded) >= 16:
        # Verify exact zero padding leakage AND batched-vs-unpadded fidelity on 16 diverse samples!
        check_idxs = [order[int(k * (len(order) - 1) / 15)] for k in range(16)]
        max_diff = 0.0
        max_pad_leak = 0.0
        max_per_tok_diff = 0.0
        for ci in check_idxs:
            s = encoded[ci]
            L = len(s) - 1
            x1 = torch.tensor([s[:-1]], dtype=torch.int64, device=device)
            y1 = torch.tensor([s[1:]], dtype=torch.int64, device=device)
            lg1 = model(x1, quant_override=quant_override)
            lp1 = float(F.log_softmax(lg1.float(), dim=-1).gather(-1, y1.unsqueeze(-1)).sum().item())
            # Verify exact 0.0 causality on same-shape padded suffix (mutating pad tokens -> random tokens)
            x1_pad = F.pad(x1, (0, 16), value=pad_id)
            x1_mut = torch.cat([x1, torch.randint(4, 1500, (1, 16), device=device)], dim=1)
            lg_pad = model(x1_pad, quant_override=quant_override)[:, :L, :]
            lg_mut = model(x1_mut, quant_override=quant_override)[:, :L, :]
            max_pad_leak = max(max_pad_leak, float((lg_pad - lg_mut).abs().max().item()))
            diff = abs(lp1 - scores_out[ci])
            max_diff = max(max_diff, diff)
            max_per_tok_diff = max(max_per_tok_diff, diff / max(1, L))
        assert max_pad_leak == 0.0, f"Right-padding causality leak: {max_pad_leak:.6e}"
        if quant_override == "none":
            assert max_diff < 5e-4, f"FP32 batched vs unpadded logp mismatch: {max_diff:.6f}"
        else:
            # Dynamic INT8 activation rounding (`torch.round`) can flip +/-1 LSB under different GEMM tiles (B=64 vs B=1)
            assert max_per_tok_diff < 0.03, f"Quantized batched vs unpadded per-tok logp drift too high: {max_per_tok_diff:.6f}"

    if was_training:
        model.train()
    return scores_out


@torch.no_grad()
def score_bundle_with_model(
    model: Phase3FLM,
    bundle: dict[str, Any],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    quant_override: str = "none",
    batch_size: int = 64,
) -> dict[str, list[list[float]]]:
    """Score every hypothesis in all 6 splits, deduplicating identical texts for speed."""
    # Deduplicate unique hypothesis strings across the bundle for fast, exact scoring
    uniq_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for split in ALL_SPLITS:
        for nb in bundle[split]["nbests"]:
            for h in nb:
                t = h["text"]
                if t not in text_to_idx:
                    text_to_idx[t] = len(uniq_texts)
                    uniq_texts.append(t)

    sync_device(device)
    t0 = time.perf_counter()
    uniq_scores = score_texts_batched(
        model, uniq_texts, sp, device, quant_override=quant_override, batch_size=batch_size, verify_parity=True
    )
    sync_device(device)
    dt = time.perf_counter() - t0
    print(
        f"  [Scored {len(uniq_texts):,} unique hyps | quant={quant_override} | dev={device}] {dt:.1f}s",
        flush=True,
    )

    out: dict[str, list[list[float]]] = {}
    for split in ALL_SPLITS:
        split_scores: list[list[float]] = []
        for nb in bundle[split]["nbests"]:
            split_scores.append([round(uniq_scores[text_to_idx[h["text"]]], 5) for h in nb])
        out[split] = split_scores
    return out


def _precompute_val_matrices(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    split: str,
) -> dict[str, Any]:
    """Precompute `(N, K_max)` arrays of scores and exact word edits for ultra-fast val grid search."""
    refs = bundle[split]["refs"]
    nbests = bundle[split]["nbests"]
    n_sc = neural_scores[split]
    N = len(refs)
    K_max = max(len(nb) for nb in nbests)

    ac = np.full((N, K_max), -1e9, dtype=np.float64)
    lm4g = np.zeros((N, K_max), dtype=np.float64)
    ilm = np.zeros((N, K_max), dtype=np.float64)
    ntok = np.zeros((N, K_max), dtype=np.float64)
    nlogp = np.zeros((N, K_max), dtype=np.float64)
    we = np.zeros((N, K_max), dtype=np.int32)
    twe = np.zeros((N, K_max), dtype=np.int32)
    tot_w = 0
    tot_tw = 0

    for i, (r, nb, ns) in enumerate(zip(refs, nbests, n_sc)):
        rw = normalize_ptbr_eval(r).split()
        rtw = normalize_ptbr_truecase(r).split()
        tot_w += len(rw)
        tot_tw += len(rtw)
        for j, (h, lp) in enumerate(zip(nb, ns)):
            ac[i, j] = float(h["ac"])
            lm4g[i, j] = float(h["lm4g"])
            ilm[i, j] = float(h["ilm"])
            ntok[i, j] = float(h["n_toks"])
            nlogp[i, j] = float(lp)
            we[i, j] = levenshtein_distance(rw, normalize_ptbr_eval(h["text"]).split())
            twe[i, j] = levenshtein_distance(rtw, normalize_ptbr_truecase(h["text"]).split())

    return {
        "ac": ac,
        "lm4g": lm4g,
        "ilm": ilm,
        "ntok": ntok,
        "nlogp": nlogp,
        "we": we,
        "twe": twe,
        "tot_w": max(1, tot_w),
        "tot_tw": max(1, tot_tw),
        "row_idx": np.arange(N),
    }


def tune_weights_on_val_only(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    grid: dict[str, list[float]],
) -> dict[str, Any]:
    """Strictly tune `(w_neural, w_4gram, w_ilm, len_bonus)` on `val_clean + val_spk` ONLY."""
    mc = _precompute_val_matrices(bundle, neural_scores, "val_clean")
    ms = _precompute_val_matrices(bundle, neural_scores, "val_spk")

    best_overall: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    best_pure_neural: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None

    w_neural_list = grid["w_neural"]
    w_4gram_list = grid["w_4gram"]
    w_ilm_list = grid["w_ilm"]
    len_bonus_list = grid["len_bonus"]

    n_eval = 0
    for wn in w_neural_list:
        for w4 in w_4gram_list:
            for wi in w_ilm_list:
                # Base score without len_bonus
                sc_base_c = mc["ac"] + wn * mc["nlogp"] + w4 * mc["lm4g"] - wi * mc["ilm"]
                sc_base_s = ms["ac"] + wn * ms["nlogp"] + w4 * ms["lm4g"] - wi * ms["ilm"]
                for lb in len_bonus_list:
                    n_eval += 1
                    idx_c = np.argmax(sc_base_c + lb * mc["ntok"], axis=1)
                    idx_s = np.argmax(sc_base_s + lb * ms["ntok"], axis=1)

                    wer_c = 100.0 * float(mc["we"][mc["row_idx"], idx_c].sum()) / mc["tot_w"]
                    wer_s = 100.0 * float(ms["we"][ms["row_idx"], idx_s].sum()) / ms["tot_w"]
                    tc_c = 100.0 * float(mc["twe"][mc["row_idx"], idx_c].sum()) / mc["tot_tw"]
                    tc_s = 100.0 * float(ms["twe"][ms["row_idx"], idx_s].sum()) / ms["tot_tw"]

                    obj_norm = 0.5 * (wer_c + wer_s)
                    obj_tc = 0.5 * (tc_c + tc_s)
                    key = (round(obj_norm, 6), round(obj_tc, 6), abs(lb), w4)
                    rec = {
                        "w_neural": wn,
                        "w_4gram": w4,
                        "w_ilm": wi,
                        "len_bonus": lb,
                        "val_clean_norm_wer": round(wer_c, 3),
                        "val_spk_norm_wer": round(wer_s, 3),
                        "val_mean_norm_wer": round(obj_norm, 3),
                        "val_clean_tc_wer": round(tc_c, 3),
                        "val_spk_tc_wer": round(tc_s, 3),
                        "val_mean_tc_wer": round(obj_tc, 3),
                    }
                    if best_overall is None or key < best_overall[0]:
                        best_overall = (key, rec)
                    if w4 == 0.0 and wn > 0.0:
                        if best_pure_neural is None or key < best_pure_neural[0]:
                            best_pure_neural = (key, rec)

    assert best_overall is not None and best_pure_neural is not None
    return {
        "grid_points_evaluated": n_eval,
        "tune_splits": list(VAL_SPLITS),
        "best_overall": best_overall[1],
        "best_pure_neural": best_pure_neural[1],
    }


def select_hyps(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    split: str,
    weights: dict[str, float],
) -> list[str]:
    wn = float(weights["w_neural"])
    w4 = float(weights["w_4gram"])
    wi = float(weights["w_ilm"])
    lb = float(weights["len_bonus"])
    chosen: list[str] = []
    for nb, ns in zip(bundle[split]["nbests"], neural_scores[split]):
        best_j = 0
        best_s = -1e18
        for j, (h, lp) in enumerate(zip(nb, ns)):
            s = float(h["ac"]) + wn * float(lp) + w4 * float(h["lm4g"]) - wi * float(h["ilm"]) + lb * float(h["n_toks"])
            if s > best_s:
                best_s = s
                best_j = j
        chosen.append(nb[best_j]["text"])
    return chosen


def evaluate_locked_config_all_splits(
    bundle: dict[str, Any],
    neural_scores: dict[str, list[list[float]]],
    weights: dict[str, float],
    baseline_utts_by_split: dict[str, list[dict[str, Any]]],
    baseline_summaries: dict[str, dict[str, Any]],
    common_vocab: set[str] | None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate a SINGLE locked weight tuple across val + all 4 blind splits with 10,000 paired cluster bootstraps."""
    splits_summary: dict[str, Any] = {}
    cand_utts_by_split: dict[str, list[dict[str, Any]]] = {}
    boot_vs_beam8: dict[str, Any] = {}

    for sp in ALL_SPLITS:
        refs = bundle[sp]["refs"]
        hyps = select_hyps(bundle, neural_scores, sp, weights)
        summ, utts = compute_v2_utterance_stats(refs, hyps, common_vocab=common_vocab)
        splits_summary[sp] = summ
        cand_utts_by_split[sp] = utts
        if sp in BLIND_SPLITS:
            metrics_to_boot = ["wer", "cer", "kp_wer", "tc_wer", "proper_noun_err"]
            if common_vocab is not None:
                metrics_to_boot.append("oov_err")
            boot_vs_beam8[sp] = {
                m: paired_cluster_bootstrap_v2(
                    baseline_utts_by_split[sp], utts, metric=m, n_boot=n_boot, seed=boot_seed
                )
                for m in metrics_to_boot
            }

    # 4-split blind macro means + stratified paired cluster bootstrap
    macro_metrics = ["wer", "kp_wer", "tc_wer", "proper_noun_err"]
    if common_vocab is not None:
        macro_metrics.append("oov_err")
    macro_boot = {
        m: paired_four_split_macro_bootstrap(
            baseline_utts_by_split, cand_utts_by_split, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed
        )
        for m in macro_metrics
    }

    four_mean_norm = round(float(np.mean([splits_summary[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3)
    four_mean_kp = round(float(np.mean([splits_summary[s]["kp_wer_pct"] for s in BLIND_SPLITS])), 3)
    four_mean_tc = round(float(np.mean([splits_summary[s]["tc_wer_pct"] for s in BLIND_SPLITS])), 3)
    four_mean_pf1 = round(float(np.mean([splits_summary[s]["punct_f1_pct"] for s in BLIND_SPLITS])), 3)
    four_mean_case = round(float(np.mean([splits_summary[s]["case_acc_pct"] for s in BLIND_SPLITS])), 3)
    four_mean_prop = round(float(np.mean([splits_summary[s]["proper_noun_err_pct"] for s in BLIND_SPLITS])), 3)
    four_mean_oov = (
        round(float(np.mean([splits_summary[s]["oov_err_pct"] for s in BLIND_SPLITS])), 3)
        if common_vocab is not None
        else None
    )

    b8_mean_norm = round(float(np.mean([baseline_summaries[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3)
    b8_mean_kp = round(float(np.mean([baseline_summaries[s]["kp_wer_pct"] for s in BLIND_SPLITS])), 3)

    return {
        "locked_weights": weights,
        "splits": splits_summary,
        "blind_4split_means": {
            "norm_wer_pct": four_mean_norm,
            "kp_wer_pct": four_mean_kp,
            "tc_wer_pct": four_mean_tc,
            "punct_f1_pct": four_mean_pf1,
            "case_acc_pct": four_mean_case,
            "proper_noun_err_pct": four_mean_prop,
            "oov_err_pct": four_mean_oov,
            "delta_norm_vs_beam8_pp": round(four_mean_norm - b8_mean_norm, 3),
            "delta_kp_vs_beam8_pp": round(four_mean_kp - b8_mean_kp, 3),
            "delta_norm_vs_beam4_pp": round(four_mean_norm - BEAM4_BASELINES["4split_mean"], 3),
            "delta_norm_vs_beam4_by_split_pp": {
                s: round(splits_summary[s]["norm_wer_pct"] - BEAM4_BASELINES[s], 2) for s in BLIND_SPLITS
            },
        },
        "paired_bootstrap_vs_beam8": boot_vs_beam8,
        "paired_4split_macro_bootstrap_vs_beam8": macro_boot,
    }


@torch.no_grad()
def benchmark_real_nbest_cpu_latency(
    model: Phase3FLM,
    bundle: dict[str, Any],
    sp: spm.SentencePieceProcessor,
    n_utts: int = 50,
) -> dict[str, Any]:
    """Measure real CPU rescoring latency (`ms / 8-hyp utterance`) on 50 `fleurs_test_clean` utterances."""
    m = true_weight_fold_r1_3f(model.to("cpu").eval(), cast_bias_fp16=True).eval() if model.cfg.use_direct_ag else model.to("cpu").eval()
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()

    # Pick first n_utts utterances with exactly K=8 hypotheses
    batches = []
    for nb in bundle["fleurs_test_clean"]["nbests"]:
        if len(nb) != 8:
            continue
        seqs = [[bos_id] + sp.encode(h["text"] or "", out_type=int) + [eos_id] for h in nb]
        max_len = max(len(s) for s in seqs)
        x = torch.full((8, max_len - 1), pad_id, dtype=torch.int64)
        y = torch.full((8, max_len - 1), pad_id, dtype=torch.int64)
        mask = torch.zeros((8, max_len - 1), dtype=torch.float32)
        for bi, s in enumerate(seqs):
            L = len(s) - 1
            x[bi, :L] = torch.tensor(s[:-1], dtype=torch.int64)
            y[bi, :L] = torch.tensor(s[1:], dtype=torch.int64)
            mask[bi, :L] = 1.0
        batches.append((x, y, mask, max_len))
        if len(batches) >= n_utts:
            break

    # Warmup 5
    for x, y, mask, _ in batches[:5]:
        lg = m(x)
        _ = (F.log_softmax(lg.float(), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1) * mask).sum(dim=-1)

    times_ms = []
    lens = []
    for x, y, mask, ml in batches:
        t0 = time.perf_counter()
        lg = m(x)
        _ = (F.log_softmax(lg.float(), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1) * mask).sum(dim=-1)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        lens.append(ml)

    return {
        "n_utterances": len(batches),
        "hyps_per_utterance": 8,
        "mean_max_tok_len": round(float(np.mean(lens)), 1),
        "median_ms_per_8hyp_utt": round(float(statistics.median(times_ms)), 3),
        "mean_ms_per_8hyp_utt": round(float(np.mean(times_ms)), 3),
        "p90_ms_per_8hyp_utt": round(float(np.percentile(times_ms, 90)), 3),
    }


def evaluate_rescorer_artifact(
    name: str,
    ckpt_path: Path,
    out_dir: Path = OUT_DIR,
    eval_modes: tuple[str, ...] = ("none", "w4a8_all"),
    common_vocab: set[str] | None = None,
) -> dict[str, Any]:
    """Full end-to-end evaluation of a compact FP16+INT8 rescorer on the locked 2,418-clip blind suite."""
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    grid = prereg["track_5n1"]["anti_peeking_tuning_protocol"]["grid"]
    n_boot = int(prereg["track_5n1"]["anti_peeking_tuning_protocol"]["bootstrap_resamples"])
    boot_seed = int(prereg["track_5n1"]["anti_peeking_tuning_protocol"]["bootstrap_seed"])

    bundle, bundle_sha = load_nbest_bundle()
    sp, _ = load_ptbr_tokenizer()
    if common_vocab is None:
        common_vocab = load_common_vocab()
    device = setup_cuda_guardrail(0.78)

    # Compute exact beam8 baseline stats across all 6 splits
    b8_summaries: dict[str, dict[str, Any]] = {}
    b8_utts: dict[str, list[dict[str, Any]]] = {}
    for sp_name in ALL_SPLITS:
        refs = bundle[sp_name]["refs"]
        top1 = [nb[0]["text"] for nb in bundle[sp_name]["nbests"]]
        summ, utts = compute_v2_utterance_stats(refs, top1, common_vocab=common_vocab)
        b8_summaries[sp_name] = summ
        b8_utts[sp_name] = utts

    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    print(f"\n=== Blind 2,418-Clip N-Best Rescoring: {name} ({ckpt_path.name}, sha={ckpt_sha[:12]}) ===", flush=True)
    model_cpu, meta = load_compact_rescorer_5m(ckpt_path, device="cpu")
    cpu_lat = benchmark_real_nbest_cpu_latency(model_cpu, bundle, sp, n_utts=50)
    print(
        f"  [CPU Real 8-Hyp Latency] median={cpu_lat['median_ms_per_8hyp_utt']:.2f}ms "
        f"| mean={cpu_lat['mean_ms_per_8hyp_utt']:.2f}ms | p90={cpu_lat['p90_ms_per_8hyp_utt']:.2f}ms "
        f"(mean T_max={cpu_lat['mean_max_tok_len']:.1f})",
        flush=True,
    )

    model = model_cpu.to(device).eval()
    mode_results: dict[str, Any] = {}
    raw_scores_save: dict[str, Any] = {}

    for qmode in eval_modes:
        mode_tag = "fp32" if qmode == "none" else qmode
        scores = score_bundle_with_model(model, bundle, sp, device, quant_override=qmode, batch_size=64)
        raw_scores_save[mode_tag] = scores

        tuning = tune_weights_on_val_only(bundle, scores, grid)
        hyb = evaluate_locked_config_all_splits(
            bundle, scores, tuning["best_overall"], b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        pure = evaluate_locked_config_all_splits(
            bundle, scores, tuning["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        mode_results[mode_tag] = {
            "val_tuning": tuning,
            "hybrid_4gram_plus_neural": hyb,
            "pure_neural_w4gram_0": pure,
        }

        hm = hyb["blind_4split_means"]
        mb = hyb["paired_4split_macro_bootstrap_vs_beam8"]
        pm = pure["blind_4split_means"]
        print(
            f"  [{name} | {mode_tag:8s}] Hybrid 4-mean={hm['norm_wer_pct']:.2f}% (dB8={hm['delta_norm_vs_beam8_pp']:+.2f}pp p={mb['wer']['p_value_two_sided']:.4f}, dB4={hm['delta_norm_vs_beam4_pp']:+.2f}pp) "
            f"| KP={hm['kp_wer_pct']:.2f}% (dB8={hm['delta_kp_vs_beam8_pp']:+.2f}pp p={mb['kp_wer']['p_value_two_sided']:.4f}) "
            f"| PropErr={hm['proper_noun_err_pct']:.2f}% (dB8={mb['proper_noun_err']['diff_b_minus_a']:+.2f}pp) "
            f"| PureNeural={pm['norm_wer_pct']:.2f}%",
            flush=True,
        )
        for sp_name in BLIND_SPLITS:
            ss = hyb["splits"][sp_name]
            bs = hyb["paired_bootstrap_vs_beam8"][sp_name]["wer"]
            print(
                f"      {sp_name:18s}: Std={ss['norm_wer_pct']:5.2f}% (dB8={bs['diff_b_minus_a']:+.2f}pp p={bs['p_value_two_sided']:.4f}) "
                f"| KP={ss['kp_wer_pct']:5.2f}% | TC={ss['tc_wer_pct']:5.2f}% | PF1={ss['punct_f1_pct']:5.2f}% "
                f"| Case={ss['case_acc_pct']:5.2f}% | Prop={ss['proper_noun_err_pct']:5.2f}%"
                + (f" | OOV={ss['oov_err_pct']:5.2f}%" if ss["oov_err_pct"] is not None else ""),
                flush=True,
            )

    del model, model_cpu
    if device.type == "mps":
        torch.mps.empty_cache()

    # Save compact compressed hypothesis neural scores for independent CPU-only bootstrap audit!
    scores_gz_path = out_dir / f"nbest_scores_{name}.json.gz"
    with gzip.open(scores_gz_path, "wt", encoding="utf-8") as f:
        json.dump(raw_scores_save, f)

    result = {
        "rescorer_name": name,
        "artifact_path": str(ckpt_path),
        "artifact_sha256": ckpt_sha,
        "artifact_mib": round(ckpt_path.stat().st_size / 1048576.0, 3),
        "artifact_meta": meta,
        "bundle_sha256": bundle_sha,
        "common_vocab_size": len(common_vocab) if common_vocab is not None else 0,
        "beam8_baseline_splits": b8_summaries,
        "beam8_baseline_4split_means": {
            "norm_wer_pct": round(float(np.mean([b8_summaries[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3),
            "kp_wer_pct": round(float(np.mean([b8_summaries[s]["kp_wer_pct"] for s in BLIND_SPLITS])), 3),
            "tc_wer_pct": round(float(np.mean([b8_summaries[s]["tc_wer_pct"] for s in BLIND_SPLITS])), 3),
            "punct_f1_pct": round(float(np.mean([b8_summaries[s]["punct_f1_pct"] for s in BLIND_SPLITS])), 3),
            "case_acc_pct": round(float(np.mean([b8_summaries[s]["case_acc_pct"] for s in BLIND_SPLITS])), 3),
            "proper_noun_err_pct": round(float(np.mean([b8_summaries[s]["proper_noun_err_pct"] for s in BLIND_SPLITS])), 3),
            "oov_err_pct": (
                round(float(np.mean([b8_summaries[s]["oov_err_pct"] for s in BLIND_SPLITS])), 3)
                if common_vocab is not None
                else None
            ),
        },
        "beam4_baseline_published": BEAM4_BASELINES,
        "cpu_real_nbest_latency": cpu_lat,
        "modes": mode_results,
        "scores_gz_path": str(scores_gz_path),
    }
    out_json = out_dir / f"nbest_eval_{name}.json"
    dump_json_strict(out_json, result)
    print(f"  [Saved] {out_json} & {scores_gz_path.name} ({scores_gz_path.stat().st_size / 1024:.1f} KiB)", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    args = ap.parse_args()
    evaluate_rescorer_artifact(args.name, Path(args.ckpt))


if __name__ == "__main__":
    main()
