"""Phase 5 — Gate 5S Track 5S.1 Steps 1.3 & 1.4:
  - Step 1.3: Discriminative MWER + Ref-CE + Forward-KL Fine-Tuning of `5p_ptbr_15m_100mtok`
    (`2` seeds `42, 43`) on >= 5,000 real leak-free `bemtevi v2` `K=8` N-best speech decodes,
    strict val-only `WiSE-FT` sweep (`lambda in {0.0, 0.25, 0.50, 0.75, 1.0}`), Gate `3G`
    zero-byte `rel_fkl` PTQ (train-only calibration), and real `<= 11.4 MiB` Zero-PyTorch ONNX
    `MatMulNBits` W4A8 + Pure-NumPy INT4 Engram export, evaluated ONCE on blind 2,418 clips
    (BOTH MAP and MBR!) with 10,000-resample paired cluster bootstraps!
  - Step 1.4: Tiny Zero-Cost Multi-Feature N-Best Reranker Diagnostic (`<= 12` weights, `0.1 KiB`),
    fit strictly on leak-free train N-best clips, L2 selected strictly on `val_clean + val_spk`,
    and evaluated ONCE on blind 2,418 clips!
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FLM
from math_for_llms.phase3.train_3f import cosine_lr_mult
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_ptbr import (
    extract_ngrams,
    load_heldout_guard,
    load_ptbr_tokenizer,
    normalize_for_dedup,
)
from math_for_llms.phase5.gate5n_nbest_metrics import (
    compute_v2_utterance_stats,
    levenshtein_distance,
    normalize_ptbr_eval,
    paired_cluster_bootstrap_v2,
    paired_four_split_macro_bootstrap,
)
from math_for_llms.phase5.gate5n_nbest_rescore import (
    ALL_SPLITS,
    BLIND_SPLITS,
    VAL_SPLITS,
    evaluate_locked_config_all_splits,
    load_common_vocab,
    score_bundle_with_model,
    select_hyps,
    tune_weights_on_val_only,
)
from math_for_llms.phase5.gate5p_ptbr_v3 import (
    BUNDLE_PATH,
    BUNDLE_SHA,
    GATE5N_DIR,
    ensure_nbest_bundle,
    score_bundle_with_rel_fkl,
)
from math_for_llms.phase5.gate5q_onnx_export import (
    export_phase3f_to_onnx_w4a8,
    run_zero_pytorch_subprocess_eval,
)
from math_for_llms.phase5.gate5q_onnx_runtime import PureOnnxPTBRRescorer, _log_softmax_np
from math_for_llms.phase5.gate5r_spoken_wise import (
    _paired_bootstrap_vs_ref,
    _score_val_splits_only,
    interpolate_state_dicts_wise_ft,
    load_v3_folded_model,
)
from math_for_llms.phase5.gate5s_configs import (
    SOURCE_V3_CKPT_SHA256,
    V3_ONNX_REF_WER_4MEAN_PCT,
)
from math_for_llms.phase5.gate5s_mbr import (
    compute_pairwise_wer_matrix,
    evaluate_mbr_blind_once,
    tune_mbr_on_val_only,
)
from math_for_llms.phase5.models_5a import (
    forward_phase5a_with_weight_overrides,
    list_phase5a_quant_targets,
    run_rel_fkl_5a,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5s"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
GATE5Q_DIR = ROOT / "results" / "phase5_gate5q"
PREREG_PATH = ROOT / "phase5" / "gate5s_prereg.json"
V4_BUNDLE_DIR = OUT_DIR / "onnx_rescorer_v4"

_PUNCT_CHARS = frozenset(".,?!:;-%")


def _encode_clip_records(recs: list[dict[str, Any]], sp: spm.SentencePieceProcessor) -> list[dict[str, Any]]:
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    out: list[dict[str, Any]] = []
    for r in recs:
        ref_ids = [bos_id] + sp.encode(r["ref"] or "", out_type=int) + [eos_id]
        hyp_ids = [[bos_id] + sp.encode(h["text"] or "", out_type=int) + [eos_id] for h in r["nbest"]]
        ac = [float(h["ac"]) for h in r["nbest"]]
        ilm = [float(h["ilm"]) for h in r["nbest"]]
        ntok = [float(h["n_toks"]) for h in r["nbest"]]
        wers = [float(h["norm_wer"]) for h in r["nbest"]]
        edits = [int(h["norm_edits"]) for h in r["nbest"]]
        out.append({
            "clip_id": r["clip_id"],
            "ref": r["ref"],
            "ref_n_words": int(r["ref_n_words"]),
            "ref_ids": ref_ids,
            "hyp_ids": hyp_ids,
            "nbest": r["nbest"],
            "ac": ac,
            "ilm": ilm,
            "ntok": ntok,
            "wers": wers,
            "edits": edits,
        })
    return out


def _pad_seqs(seqs: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(seqs)
    max_len = max(len(s) for s in seqs)
    x_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
    y_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
    m_np = np.zeros((B, max_len - 1), dtype=np.float32)
    for bi, s in enumerate(seqs):
        L = len(s) - 1
        x_np[bi, :L] = s[:-1]
        y_np[bi, :L] = s[1:]
        m_np[bi, :L] = 1.0
    return (
        torch.from_numpy(x_np).to(device),
        torch.from_numpy(y_np).to(device),
        torch.from_numpy(m_np).to(device),
    )


@torch.no_grad()
def _eval_cml_dev_wer(
    model: Phase3FLM,
    dev_encoded: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    weights: dict[str, float],
    batch_size: int = 64,
) -> float:
    """Evaluate exact WER on disjoint `cml_dev_noisy` using locked weights."""
    model.eval()
    all_seqs: list[list[int]] = []
    spans: list[tuple[int, int]] = []
    for c in dev_encoded:
        s0 = len(all_seqs)
        all_seqs.extend(c["hyp_ids"])
        spans.append((s0, len(all_seqs)))

    order = sorted(range(len(all_seqs)), key=lambda i: len(all_seqs[i]))
    scores = [0.0] * len(all_seqs)
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        x, y, m = _pad_seqs([all_seqs[i] for i in idxs], pad_id, device)
        logits = model(x)
        logp = F.log_softmax(logits.float(), dim=-1)
        seq_lp = (logp.gather(-1, y.unsqueeze(-1)).squeeze(-1) * m).sum(dim=-1).cpu().tolist()
        for i_orig, lp in zip(idxs, seq_lp):
            scores[i_orig] = float(lp)

    wn = float(weights["w_neural"])
    wi = float(weights["w_ilm"])
    lb = float(weights["len_bonus"])
    tot_ed = 0
    tot_w = 0
    for c, (s0, s1) in zip(dev_encoded, spans):
        nlm = scores[s0:s1]
        comb = [c["ac"][k] + wn * nlm[k] - wi * c["ilm"][k] + lb * c["ntok"][k] for k in range(len(nlm))]
        best_k = int(np.argmax(comb))
        tot_ed += c["edits"][best_k]
        tot_w += c["ref_n_words"]
    return round(100.0 * tot_ed / max(1, tot_w), 3)


def _make_mwer_optimizers(model: Phase3FLM, lr_dense: float = 2e-5, lr_engram: float = 2e-5, wd: float = 0.01):
    dense_decay, dense_no_decay, sparse_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules" in name and ".tables." in name:
            sparse_params.append(p)
        elif p.ndim >= 2 and "tok_emb" not in name:
            dense_decay.append(p)
        else:
            dense_no_decay.append(p)
    opt_dense = torch.optim.AdamW(
        [
            {"params": dense_decay, "lr": lr_dense, "weight_decay": wd},
            {"params": dense_no_decay, "lr": lr_dense, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )
    opt_sparse = torch.optim.SparseAdam(sparse_params, lr=lr_engram) if sparse_params else None
    all_dense = dense_decay + dense_no_decay
    return opt_dense, opt_sparse, all_dense


def train_mwer_seed(
    seed: int,
    train_encoded: list[dict[str, Any]],
    dev_encoded: list[dict[str, Any]],
    bundle: dict[str, Any],
    sp: spm.SentencePieceProcessor,
    grid: dict[str, Any],
    device: torch.device,
    epochs: int = 3,
    clips_per_step: int = 16,
    micro_clips: int = 4,
    lr_dense: float = 2e-5,
    lr_engram: float = 2e-5,
    alpha_ce: float = 0.08,
    beta_kl: float = 0.10,
    tau_train: float = 0.25,
    out_dir: Path = OUT_DIR,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train one MWER + Ref-CE + Forward-KL seed starting from exact folded `5p_v3`."""
    print(f"\n[Step 1.3 MWER Seed {seed}] n_clips={len(train_encoded)}, epochs={epochs}, lr={lr_dense}, ce={alpha_ce}, kl={beta_kl}", flush=True)
    pad_id = sp.pad_id()
    model, v3_info = load_v3_folded_model(device)
    assert v3_info["sha256"] == SOURCE_V3_CKPT_SHA256
    m_ref, _ = load_v3_folded_model(device)
    m_ref.eval()
    for p in m_ref.parameters():
        p.requires_grad_(False)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 5900)

    opt_dense, opt_sparse, dense_params = _make_mwer_optimizers(model, lr_dense=lr_dense, lr_engram=lr_engram, wd=0.01)
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    grad_accum = max(1, clips_per_step // micro_clips)
    steps_per_epoch = len(train_encoded) // clips_per_step
    total_steps = epochs * steps_per_epoch
    warmup = max(20, int(0.08 * total_steps))

    # Baseline val metrics at epoch 0
    val_sc0 = _score_val_splits_only(model, bundle, sp, device, quant_override="none", batch_size=64)
    val_t0 = tune_weights_on_val_only(bundle, val_sc0, grid)["best_pure_neural"]
    cml_wer0 = _eval_cml_dev_wer(model, dev_encoded, pad_id, device, val_t0)
    print(f"  [Epoch 0 base v3] VAL(clean+spk)={val_t0['val_mean_norm_wer']:.3f}% (TC={val_t0['val_mean_tc_wer']:.2f}%) | cml_dev_noisy={cml_wer0:.3f}%", flush=True)

    best_val_key = (round(float(val_t0["val_mean_norm_wer"]), 6), round(float(val_t0["val_mean_tc_wer"]), 6))
    best_sd_cpu = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    best_epoch = 0

    history: list[dict[str, Any]] = [{
        "epoch": 0,
        "val_mean_norm_wer": val_t0["val_mean_norm_wer"],
        "val_mean_tc_wer": val_t0["val_mean_tc_wer"],
        "cml_dev_noisy_wer": cml_wer0,
    }]

    t0 = time.perf_counter()
    g_step = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_encoded))
        ep_mwer = ep_ce = ep_kl = 0.0
        n_opt_steps = 0

        for step_i in range(steps_per_epoch):
            mult = cosine_lr_mult(g_step, warmup, total_steps, min_ratio=0.10)
            for g, blr in zip(opt_dense.param_groups, base_d):
                g["lr"] = blr * mult
            if opt_sparse:
                for g, blr in zip(opt_sparse.param_groups, base_s):
                    g["lr"] = blr * mult

            opt_dense.zero_grad(set_to_none=True)
            if opt_sparse:
                opt_sparse.zero_grad(set_to_none=True)

            step_mwer = step_ce = step_kl = 0.0
            for ga in range(grad_accum):
                start_idx = step_i * clips_per_step + ga * micro_clips
                clips = [train_encoded[int(perm[j])] for j in range(start_idx, start_idx + micro_clips)]

                # Pack all K hyps across micro_clips into 1 causal forward pass
                hyp_seqs: list[list[int]] = []
                spans: list[tuple[int, int]] = []
                for c in clips:
                    s0 = len(hyp_seqs)
                    hyp_seqs.extend(c["hyp_ids"])
                    spans.append((s0, len(hyp_seqs)))
                xh, yh, mh = _pad_seqs(hyp_seqs, pad_id, device)

                logits_h = model(xh)
                logp_h = F.log_softmax(logits_h.float(), dim=-1)
                s_lm_all = (logp_h.gather(-1, yh.unsqueeze(-1)).squeeze(-1) * mh).sum(dim=-1)

                # Exact MWER loss per clip
                mwer_losses = []
                for c, (s0, s1) in zip(clips, spans):
                    s_lm_c = s_lm_all[s0:s1]
                    ac_c = torch.tensor(c["ac"], dtype=torch.float32, device=device)
                    ilm_c = torch.tensor(c["ilm"], dtype=torch.float32, device=device)
                    ntok_c = torch.tensor(c["ntok"], dtype=torch.float32, device=device)
                    w_c = torch.tensor(c["wers"], dtype=torch.float32, device=device)

                    S_c = ac_c + 0.50 * s_lm_c - 0.30 * ilm_c + 0.15 * ntok_c
                    P_c = F.softmax(tau_train * S_c, dim=0)
                    mwer_losses.append((P_c * (w_c - w_c.mean())).sum())
                l_mwer = torch.stack(mwer_losses).mean()

                # Forward-KL anchor to frozen v3 on hypotheses
                with torch.no_grad():
                    ref_logp_h = F.log_softmax(m_ref(xh).float(), dim=-1)
                kl_tok = (ref_logp_h.exp() * (ref_logp_h - logp_h)).sum(dim=-1)
                l_kl = (kl_tok * mh).sum() / mh.sum().clamp_min(1.0)

                # Reference CE anchor
                xr, yr, mr = _pad_seqs([c["ref_ids"] for c in clips], pad_id, device)
                logits_r = model(xr)
                logp_r = F.log_softmax(logits_r.float(), dim=-1)
                l_ce = -(logp_r.gather(-1, yr.unsqueeze(-1)).squeeze(-1) * mr).sum() / mr.sum().clamp_min(1.0)

                loss = (l_mwer + alpha_ce * l_ce + beta_kl * l_kl) / grad_accum
                loss.backward()

                step_mwer += float(l_mwer.item()) / grad_accum
                step_ce += float(l_ce.item()) / grad_accum
                step_kl += float(l_kl.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
            opt_dense.step()
            if opt_sparse:
                opt_sparse.step()
            g_step += 1
            ep_mwer += step_mwer
            ep_ce += step_ce
            ep_kl += step_kl
            n_opt_steps += 1

        # End-of-epoch strictly val-only evaluation (+ cml_dev_noisy diagnostic)
        model.eval()
        val_sc = _score_val_splits_only(model, bundle, sp, device, quant_override="none", batch_size=64)
        val_t = tune_weights_on_val_only(bundle, val_sc, grid)["best_pure_neural"]
        cml_wer = _eval_cml_dev_wer(model, dev_encoded, pad_id, device, val_t)
        dt = time.perf_counter() - t0
        rec = {
            "epoch": ep,
            "opt_steps": g_step,
            "mean_l_mwer": round(ep_mwer / max(1, n_opt_steps), 5),
            "mean_l_ce": round(ep_ce / max(1, n_opt_steps), 4),
            "mean_l_kl": round(ep_kl / max(1, n_opt_steps), 5),
            "val_mean_norm_wer": val_t["val_mean_norm_wer"],
            "val_mean_tc_wer": val_t["val_mean_tc_wer"],
            "val_locked_weights": val_t,
            "cml_dev_noisy_wer": cml_wer,
            "elapsed_sec": round(dt, 1),
        }
        history.append(rec)
        print(
            f"  [Epoch {ep}/{epochs} | {dt:.1f}s] mwer={rec['mean_l_mwer']:+.5f} ce={rec['mean_l_ce']:.4f} kl={rec['mean_l_kl']:.5f} "
            f"| VAL(clean+spk)={val_t['val_mean_norm_wer']:.3f}% (TC={val_t['val_mean_tc_wer']:.2f}%) | cml_dev={cml_wer:.3f}%",
            flush=True,
        )
        vkey = (round(float(val_t["val_mean_norm_wer"]), 6), round(float(val_t["val_mean_tc_wer"]), 6))
        if vkey < best_val_key:
            best_val_key = vkey
            best_epoch = ep
            best_sd_cpu = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}

    # Also return final epoch state_dict alongside best-val epoch state_dict
    final_sd_cpu = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    info = {
        "seed": seed,
        "epochs": epochs,
        "clips_per_step": clips_per_step,
        "lr_dense": lr_dense,
        "lr_engram": lr_engram,
        "alpha_ce": alpha_ce,
        "beta_kl": beta_kl,
        "tau_train": tau_train,
        "best_epoch_val_only": best_epoch,
        "best_val_norm_wer": round(best_val_key[0], 3),
        "best_val_tc_wer": round(best_val_key[1], 3),
        "final_epoch_val_norm_wer": history[-1]["val_mean_norm_wer"],
        "final_epoch_cml_dev_wer": history[-1]["cml_dev_noisy_wer"],
        "wall_sec": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    del m_ref
    if device.type == "mps":
        torch.mps.empty_cache()
    return (best_sd_cpu if best_epoch > 0 else final_sd_cpu), final_sd_cpu, info


def _build_train_only_rel_fkl_calib(
    train_recs: list[dict[str, Any]],
    sp: spm.SentencePieceProcessor,
    target_tokens: int = 420000,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build strictly leak-free train-only calibration stream for Gate 3G zero-byte `rel_fkl` PTQ."""
    exact_set, ngram7_set, _ = load_heldout_guard()
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    toks: list[int] = []
    seen_refs: set[str] = set()
    uniq_refs: list[str] = []
    for r in train_recs:
        ref = r["ref"].strip()
        norm = normalize_for_dedup(ref)
        if not norm or norm in seen_refs:
            continue
        assert norm not in exact_set and not any(g in ngram7_set for g in extract_ngrams(norm, 7))
        seen_refs.add(norm)
        uniq_refs.append(ref)

    # Repeat unique leak-free train reference transcripts cleanly (shuffled deterministically) until target_tokens
    rng = np.random.default_rng(202659)
    while len(toks) < target_tokens:
        for idx in rng.permutation(len(uniq_refs)):
            toks.extend([bos_id] + sp.encode(uniq_refs[int(idx)], out_type=int) + [eos_id])
            if len(toks) >= target_tokens:
                break
    arr = np.asarray(toks[:target_tokens], dtype=np.uint16)
    return arr, {"n_unique_train_refs": len(uniq_refs), "total_calib_tokens": int(len(arr)), "exact_hits": 0, "ngram7_hits": 0}


# ---------------------------------------------------------------------------
# Step 1.4: Tiny Zero-Cost Multi-Feature N-Best Linear Reranker (<= 12 features)
# ---------------------------------------------------------------------------
def _score_texts_with_min_tok_onnx(
    rescorer: PureOnnxPTBRRescorer,
    texts: list[str],
    sp: spm.SentencePieceProcessor,
    batch_size: int = 32,
) -> tuple[list[float], list[float]]:
    """Return `(total_logp, min_tok_logp)` for every string using real zero-PyTorch ONNX rescorer."""
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()
    encoded = [[bos_id] + sp.encode(t or "", out_type=int) + [eos_id] for t in texts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    tot_out = [0.0] * len(encoded)
    min_out = [0.0] * len(encoded)

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        seqs = [encoded[i] for i in idxs]
        B = len(seqs)
        max_len = max(len(s) for s in seqs)
        x_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
        y_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
        m_np = np.zeros((B, max_len - 1), dtype=np.float32)
        for bi, s in enumerate(seqs):
            L = len(s) - 1
            x_np[bi, :L] = s[:-1]
            y_np[bi, :L] = s[1:]
            m_np[bi, :L] = 1.0
        logits = rescorer.forward_logits(x_np)
        logp = _log_softmax_np(logits.astype(np.float32))
        tok_lp = logp[np.arange(B)[:, None], np.arange(max_len - 1)[None, :], y_np]
        for bi, i_orig in enumerate(idxs):
            L = len(seqs[bi]) - 1
            valid_lp = tok_lp[bi, :L]
            tot_out[i_orig] = float(valid_lp.sum())
            min_out[i_orig] = float(valid_lp.min()) if L > 0 else 0.0
    return tot_out, min_out


def _extract_12_features_for_clip(
    nbest: list[dict[str, Any]],
    s_lm_v3: list[float],
    s_lm_mwer: list[float],
    min_tok_mwer: list[float],
    tau_mbr: float = 0.25,
) -> np.ndarray:
    """Compute exact 12 interpretable features per hypothesis -> shape (K, 12)."""
    K = len(nbest)
    texts = [h["text"] for h in nbest]
    D = compute_pairwise_wer_matrix(texts)
    ac = np.array([float(h["ac"]) for h in nbest], dtype=np.float64)
    ilm = np.array([float(h["ilm"]) for h in nbest], dtype=np.float64)
    ntok = np.array([max(1.0, float(h["n_toks"])) for h in nbest], dtype=np.float64)
    v3 = np.array(s_lm_v3, dtype=np.float64)
    mw = np.array(s_lm_mwer, dtype=np.float64)
    mtok = np.array(min_tok_mwer, dtype=np.float64)

    # Expected Bayes risk under v3 and mwer posteriors
    def _mbr_risk(lm_arr: np.ndarray) -> np.ndarray:
        S = tau_mbr * (ac + 0.50 * lm_arr - 0.30 * ilm + 0.15 * ntok)
        S -= float(S.max())
        p = np.exp(np.clip(S, -500.0, 0.0))
        p /= float(p.sum())
        return D @ p

    r_v3 = _mbr_risk(v3)
    r_mw = _mbr_risk(mw)
    ac_max = float(ac.max())

    feats = np.zeros((K, 12), dtype=np.float64)
    for k, h in enumerate(nbest):
        txt = h["text"] or ""
        n_words = float(len(normalize_ptbr_eval(txt).split()))
        n_chars = float(len(txt))
        n_punct = float(sum(1 for ch in txt if ch in _PUNCT_CHARS))
        feats[k] = [
            ac[k],
            v3[k],
            mw[k],
            ilm[k],
            mw[k] / ntok[k],
            mtok[k],
            n_words,
            n_chars,
            n_punct / max(1.0, n_chars),
            ac[k] - ac_max,
            r_v3[k],
            r_mw[k],
        ]
    return feats


def run_step14_linear_reranker(
    train_recs: list[dict[str, Any]],
    bundle: dict[str, Any],
    v3_bundle_dir: Path,
    v4_bundle_dir: Path,
    sp: spm.SentencePieceProcessor,
    b8_utts: dict[str, list[dict[str, Any]]],
    v3_utts: dict[str, list[dict[str, Any]]],
    common_vocab: set[str] | None,
    l2_grid: list[float],
) -> dict[str, Any]:
    """Step 1.4: Fit 12-feature L2-regularized MWER linear reranker on train N-best, tune L2 on val, eval ONCE on blind."""
    print("\n=== Step 1.4: Tiny Zero-Cost 12-Feature L2-Regularized N-Best Linear Reranker ===", flush=True)
    feat_names = [
        "s_ac", "s_lm_v3", "s_lm_mwer", "s_ilm", "lm_per_tok", "min_tok_logp",
        "len_words", "len_chars", "punct_ratio", "ac_rank_margin",
        "mbr_expected_wer_v3", "mbr_expected_wer_mwer",
    ]
    r_v3 = PureOnnxPTBRRescorer(v3_bundle_dir, intra_op_num_threads=6)
    r_v4 = PureOnnxPTBRRescorer(v4_bundle_dir, intra_op_num_threads=6)

    # Deduplicate all texts across train_recs + bundle (val + blind) for fast exact ONNX scoring
    uniq: list[str] = []
    t2i: dict[str, int] = {}
    def _reg(t: str) -> None:
        if t not in t2i:
            t2i[t] = len(uniq)
            uniq.append(t)

    for r in train_recs:
        for h in r["nbest"]:
            _reg(h["text"])
    for sp_n in ALL_SPLITS:
        for nb in bundle[sp_n]["nbests"]:
            for h in nb:
                _reg(h["text"])

    t0 = time.perf_counter()
    sc_v3, min_v3 = _score_texts_with_min_tok_onnx(r_v3, uniq, sp, batch_size=64)
    sc_v4, min_v4 = _score_texts_with_min_tok_onnx(r_v4, uniq, sp, batch_size=64)
    print(f"  [Step 1.4 Scored {len(uniq):,} unique texts with v3 & v4 ONNX in {time.perf_counter()-t0:.1f}s]", flush=True)

    # Build train feature matrices (K_c, 12) + WER arrays
    tr_X: list[np.ndarray] = []
    tr_W: list[np.ndarray] = []
    for r in train_recs:
        if len(r["nbest"]) < 2 or r["wer_var"] <= 0.0:
            continue
        idxs = [t2i[h["text"]] for h in r["nbest"]]
        X = _extract_12_features_for_clip(
            r["nbest"],
            [sc_v3[i] for i in idxs],
            [sc_v4[i] for i in idxs],
            [min_v4[i] for i in idxs],
        )
        tr_X.append(X)
        tr_W.append(np.array([float(h["norm_wer"]) for h in r["nbest"]], dtype=np.float64))

    # Standardize features strictly from train distribution!
    all_tr = np.concatenate(tr_X, axis=0)
    mu = all_tr.mean(axis=0)
    sd = np.maximum(all_tr.std(axis=0), 1e-6)
    tr_Xs = [(X - mu) / sd for X in tr_X]

    # Build val & blind standardized feature lists
    split_Xs: dict[str, list[np.ndarray]] = {}
    for sp_n in ALL_SPLITS:
        lst = []
        for nb in bundle[sp_n]["nbests"]:
            idxs = [t2i[h["text"]] for h in nb]
            X = _extract_12_features_for_clip(
                nb, [sc_v3[i] for i in idxs], [sc_v4[i] for i in idxs], [min_v4[i] for i in idxs]
            )
            lst.append((X - mu) / sd)
        split_Xs[sp_n] = lst

    def _fit_and_eval_subset(col_idxs: list[int], tag: str) -> dict[str, Any]:
        sub_tr = [X[:, col_idxs] for X in tr_Xs]
        D_f = len(col_idxs)
        n_c = len(sub_tr)

        def _fit_l2(l2: float) -> np.ndarray:
            def _obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
                loss = 0.5 * l2 * float(np.dot(w, w))
                grad = l2 * w.copy()
                for Xc, wc in zip(sub_tr, tr_W):
                    s = Xc @ w
                    s -= float(s.max())
                    p = np.exp(np.clip(s, -500.0, 0.0))
                    p /= float(p.sum())
                    ew = float(np.dot(p, wc))
                    loss += ew / n_c
                    # d(sum p_k w_k)/ds_j = p_j * (w_j - ew)
                    g_s = (p * (wc - ew)) / n_c
                    grad += Xc.T @ g_s
                return loss, grad

            w0 = np.zeros(D_f, dtype=np.float64)
            res = minimize(_obj_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
            return res.x

        # Strictly select L2 on val_clean + val_spk ONLY!
        val_sweep = []
        best_l2 = None
        best_w = None
        best_vk = (1e9, 1e9)
        for l2 in l2_grid:
            w = _fit_l2(float(l2))
            val_wers = {}
            val_tcs = {}
            for sp_n in VAL_SPLITS:
                hyps = [nb[int(np.argmax(X[:, col_idxs] @ w))]["text"] for nb, X in zip(bundle[sp_n]["nbests"], split_Xs[sp_n])]
                summ, _ = compute_v2_utterance_stats(bundle[sp_n]["refs"], hyps, common_vocab=common_vocab)
                val_wers[sp_n] = summ["norm_wer_pct"]
                val_tcs[sp_n] = summ["tc_wer_pct"]
            vm = round(0.5 * (val_wers["val_clean"] + val_wers["val_spk"]), 3)
            vt = round(0.5 * (val_tcs["val_clean"] + val_tcs["val_spk"]), 3)
            val_sweep.append({"l2": float(l2), "val_mean_norm_wer": vm, "val_mean_tc_wer": vt})
            vk = (vm, vt)
            if vk < best_vk:
                best_vk = vk
                best_l2 = float(l2)
                best_w = w.copy()

        assert best_w is not None and best_l2 is not None
        # Evaluate ONCE on blind 2,418 clips with 10k cluster bootstrap!
        per_split = {}
        cand_utts = {}
        boot_b8, boot_v3 = {}, {}
        for sp_n in ALL_SPLITS:
            hyps = [nb[int(np.argmax(X[:, col_idxs] @ best_w))]["text"] for nb, X in zip(bundle[sp_n]["nbests"], split_Xs[sp_n])]
            summ, utts = compute_v2_utterance_stats(bundle[sp_n]["refs"], hyps, common_vocab=common_vocab)
            per_split[sp_n] = summ
            cand_utts[sp_n] = utts
            if sp_n in BLIND_SPLITS:
                boot_b8[sp_n] = {"wer": paired_cluster_bootstrap_v2(b8_utts[sp_n], utts, metric="wer", n_boot=10000, seed=2026)}
                boot_v3[sp_n] = {"wer": paired_cluster_bootstrap_v2(v3_utts[sp_n], utts, metric="wer", n_boot=10000, seed=2026)}

        macro_b8 = {"wer": paired_four_split_macro_bootstrap(b8_utts, cand_utts, splits=BLIND_SPLITS, metric="wer", n_boot=10000, seed=2026)}
        macro_v3 = {"wer": paired_four_split_macro_bootstrap(v3_utts, cand_utts, splits=BLIND_SPLITS, metric="wer", n_boot=10000, seed=2026)}
        b4 = round(float(np.mean([per_split[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3)
        print(
            f"  [Step 1.4 {tag:18s}] l2*={best_l2} val={best_vk[0]:.3f}% | BLIND 4-Mean={b4:.3f}% "
            f"(Δ vs v3={macro_v3['wer']['diff_b_minus_a']:+.3f}pp, p={macro_v3['wer']['p_value_two_sided']:.4f}) | "
            f"fl_c={per_split['fleurs_test_clean']['norm_wer_pct']:.2f}% fl_s={per_split['fleurs_test_spk']['norm_wer_pct']:.2f}% "
            f"cv_c={per_split['cv_test_clean']['norm_wer_pct']:.2f}% cv_s={per_split['cv_test_spk']['norm_wer_pct']:.2f}%",
            flush=True,
        )
        return {
            "tag": tag,
            "n_features": D_f,
            "feature_names": [feat_names[i] for i in col_idxs],
            "selected_l2_val_only": best_l2,
            "val_l2_sweep": val_sweep,
            "weights_standardized": {feat_names[i]: round(float(best_w[j]), 5) for j, i in enumerate(col_idxs)},
            "feature_mean": {feat_names[i]: round(float(mu[i]), 5) for i in col_idxs},
            "feature_std": {feat_names[i]: round(float(sd[i]), 5) for i in col_idxs},
            "per_split": per_split,
            "blind_4split_macro_wer_pct": b4,
            "bootstrap_vs_beam8_lm": {"by_split": boot_b8, "four_split_macro": macro_b8},
            "bootstrap_vs_v3_onnx_map": {"by_split": boot_v3, "four_split_macro": macro_v3},
        }

    # Variant A: All 12 features (v3 + mwer + structural + MBR risk)
    res_12 = _fit_and_eval_subset(list(range(12)), "12feat_v3_plus_mwer")
    # Variant B: Strictly single-model 10 features (mwer-only, zero v3 ensemble — true 11.35 MiB footprint!)
    res_10_mwer = _fit_and_eval_subset([0, 2, 3, 4, 5, 6, 7, 8, 9, 11], "10feat_mwer_only")
    # Variant C: Strictly single-model 9 features on promoted v3-only (0 extra neural params!)
    res_9_v3 = _fit_and_eval_subset([0, 1, 3, 6, 7, 8, 9, 10], "8feat_v3_only")

    return {
        "n_train_clips_used": len(tr_Xs),
        "variants": {
            "12feat_v3_plus_mwer": res_12,
            "10feat_mwer_only": res_10_mwer,
            "8feat_v3_only": res_9_v3,
        },
    }


def run_track_5s1_mwer_and_reranker() -> dict[str, Any]:
    print("=== Phase 5 — Gate 5S Track 5S.1 Steps 1.3 & 1.4: Discriminative MWER + ONNX Export + Reranker ===", flush=True)
    device = setup_cuda_guardrail(0.78)
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    cfg_mwer = prereg["track_5s1"]["step_1_3_mwer_training"]
    map_grid = cfg_mwer["map_tuning_grid"]
    mbr_grid = prereg["track_5s1"]["step_1_1_mbr_grid"]
    lambdas = [float(x) for x in cfg_mwer["wise_ft_lambdas"]]

    manifest = json.loads((OUT_DIR / "mwer_corpus_manifest.json").read_text(encoding="utf-8"))
    with gzip.open(manifest["tmp_files"]["train_nbest_gz"], "rt", encoding="utf-8") as f:
        train_recs = json.load(f)
    with gzip.open(manifest["tmp_files"]["dev_nbest_gz"], "rt", encoding="utf-8") as f:
        dev_recs = json.load(f)

    sp, tok_path = load_ptbr_tokenizer()
    bundle, b_sha = ensure_nbest_bundle()
    assert b_sha == BUNDLE_SHA
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")

    train_encoded = _encode_clip_records(train_recs, sp)
    dev_encoded = _encode_clip_records(dev_recs, sp)

    # Exact reference utterances (beam8_lm & 5p_v3 ONNX MAP 9.447%)
    v3_5p_eval = json.loads((GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json").read_text(encoding="utf-8"))
    locked_5p_pure = v3_5p_eval["modes"]["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["locked_weights"]
    with gzip.open(GATE5Q_DIR / "nbest_scores_onnx_v3_w4a8.json.gz", "rt", encoding="utf-8") as f:
        v3_onnx_scores = json.load(f)

    b8_summaries, b8_utts, v3_utts = {}, {}, {}
    for sp_n in ALL_SPLITS:
        b8_summaries[sp_n], b8_utts[sp_n] = compute_v2_utterance_stats(
            bundle[sp_n]["refs"], [nb[0]["text"] for nb in bundle[sp_n]["nbests"]], common_vocab=common_vocab
        )
        _, v3_utts[sp_n] = compute_v2_utterance_stats(
            bundle[sp_n]["refs"], select_hyps(bundle, v3_onnx_scores, sp_n, locked_5p_pure), common_vocab=common_vocab
        )

    # 1. Train MWER seeds (42, 43) with checkpoint caching
    tmp_ckpt_dir = OUT_DIR / "tmp_5s1_ckpt"
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_results: dict[str, Any] = {}
    seed_best_sds: dict[int, dict[str, torch.Tensor]] = {}
    seed_final_sds: dict[int, dict[str, torch.Tensor]] = {}
    for sd in cfg_mwer["seeds"]:
        sd_int = int(sd)
        ck_best = tmp_ckpt_dir / f"5s1_mwer_s{sd_int}_best.pt"
        ck_fin = tmp_ckpt_dir / f"5s1_mwer_s{sd_int}_final.pt"
        info_p = OUT_DIR / f"5s1_mwer_train_s{sd_int}.json"
        if ck_best.exists() and ck_fin.exists() and info_p.exists():
            print(f"  [Reuse trained MWER seed {sd_int}] {ck_best}", flush=True)
            best_sd = torch.load(str(ck_best), map_location="cpu", weights_only=True)
            fin_sd = torch.load(str(ck_fin), map_location="cpu", weights_only=True)
            info = json.loads(info_p.read_text(encoding="utf-8"))
        else:
            best_sd, fin_sd, info = train_mwer_seed(
                seed=sd_int,
                train_encoded=train_encoded,
                dev_encoded=dev_encoded,
                bundle=bundle,
                sp=sp,
                grid=map_grid,
                device=device,
                epochs=int(cfg_mwer["epochs"]),
                clips_per_step=int(cfg_mwer["clips_per_step"]),
            )
            torch.save(best_sd, str(ck_best))
            torch.save(fin_sd, str(ck_fin))
            dump_json_strict(info_p, info)
        seed_results[f"s{sd_int}"] = info
        seed_best_sds[sd_int] = best_sd
        seed_final_sds[sd_int] = fin_sd

    # Pick winning seed strictly on val_clean + val_spk ONLY!
    def _seed_key(sd: int) -> tuple[float, float]:
        r = seed_results[f"s{sd}"]
        return (round(float(r["best_val_norm_wer"]), 6), round(float(r["best_val_tc_wer"]), 6))
    win_seed = min([int(s) for s in cfg_mwer["seeds"]], key=_seed_key)
    print(f"\n  [Strict Val-Only Seed Selection] winner=s{win_seed} (val={seed_results[f's{win_seed}']['best_val_norm_wer']:.3f}%)", flush=True)

    # 2. WiSE-FT Sweep on `theta_v3` <-> `theta_mwer(win_seed)` strictly on `val_clean + val_spk` (+ cml_dev_noisy diag!)
    model, _ = load_v3_folded_model(device)
    sd_v3_cpu = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    sd_mwer_cpu = seed_final_sds[win_seed]  # full 3-epoch MWER endpoint so WiSE-FT spans 0..1 cleanly!
    if seed_results[f"s{win_seed}"]["best_val_norm_wer"] < seed_results[f"s{win_seed}"]["final_epoch_val_norm_wer"]:
        sd_mwer_cpu = seed_best_sds[win_seed]

    wise_sweep = []
    print("\n=== [Step 1.3] WiSE-FT Sweep on val_clean + val_spk ONLY (+ cml_dev_noisy diagnostic) ===", flush=True)
    for lam in lambdas:
        sd_lam = interpolate_state_dicts_wise_ft(sd_v3_cpu, sd_mwer_cpu, lam)
        model.load_state_dict(sd_lam)
        model.to(device).eval()
        val_sc = _score_val_splits_only(model, bundle, sp, device, quant_override="none", batch_size=64)
        val_tun = tune_weights_on_val_only(bundle, val_sc, map_grid)
        bp = val_tun["best_pure_neural"]
        cml_w = _eval_cml_dev_wer(model, dev_encoded, sp.pad_id(), device, bp)
        rec = {
            "lambda": lam,
            "val_only_pure_neural": bp,
            "val_only_hybrid": val_tun["best_overall"],
            "cml_dev_noisy_wer": cml_w,
        }
        wise_sweep.append(rec)
        print(
            f"  lambda={lam:4.2f} | VAL(clean+spk) Pure WER={bp['val_mean_norm_wer']:5.3f}% "
            f"(TC={bp['val_mean_tc_wer']:5.2f}%, wn={bp['w_neural']}, wi={bp['w_ilm']}, lb={bp['len_bonus']}) "
            f"| cml_dev_noisy={cml_w:5.3f}%",
            flush=True,
        )

    def _sel_key(r: dict[str, Any]) -> tuple[float, float, float]:
        bp = r["val_only_pure_neural"]
        return (round(float(bp["val_mean_norm_wer"]), 6), round(float(bp["val_mean_tc_wer"]), 6), round(float(r["cml_dev_noisy_wer"]), 6))

    lam_star = float(min(wise_sweep, key=_sel_key)["lambda"])
    lam_pos_star = float(min([r for r in wise_sweep if r["lambda"] > 0.0], key=_sel_key)["lambda"])
    lam_export = lam_star if lam_star > 0.0 else lam_pos_star
    print(f"  [STRICT VAL-ONLY SELECTION] lambda*={lam_star:.2f} | best lambda>0={lam_pos_star:.2f} | exporting lambda={lam_export:.2f}", flush=True)

    # 3. Evaluate FP32 winning lambda (and full lambda=1.0 diagnostic) on blind 2,418 clips
    fp32_evals: dict[str, Any] = {}
    for lam in sorted({lam_export, 1.0}):
        sd_lam = interpolate_state_dicts_wise_ft(sd_v3_cpu, sd_mwer_cpu, lam)
        model.load_state_dict(sd_lam)
        model.to(device).eval()
        sc_fp32 = score_bundle_with_model(model, bundle, sp, device, quant_override="none", batch_size=64)
        sc_gz = OUT_DIR / f"nbest_scores_mwer_lam{int(round(lam*100)):03d}_fp32.json.gz"
        with gzip.open(sc_gz, "wt", encoding="utf-8") as f:
            json.dump(sc_fp32, f)
        tun = tune_weights_on_val_only(bundle, sc_fp32, map_grid)
        ev_map = evaluate_locked_config_all_splits(bundle, sc_fp32, tun["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026)
        boot_v3 = _paired_bootstrap_vs_ref(bundle, sc_fp32, tun["best_pure_neural"], v3_utts, common_vocab, n_boot=10000, boot_seed=2026)
        fp32_evals[f"lam_{lam:.2f}"] = {
            "lambda": lam,
            "val_only_tuning": tun,
            "pure_neural_map": ev_map,
            "bootstrap_vs_v3_onnx_map": boot_v3,
            "scores_gz": str(sc_gz),
        }
        bm = ev_map["blind_4split_means"]
        bv = boot_v3["four_split_macro"]["wer"]
        print(f"  [FP32 MWER lam={lam:.2f} BLIND MAP] 4-Mean={bm['norm_wer_pct']:.3f}% (Δ vs v3={bv['diff_b_minus_a']:+.3f}pp, p={bv['p_value_two_sided']:.4f})", flush=True)

    # 4. Gate 3G Zero-Byte `rel_fkl` PTQ (strictly train-only leak-free calibration!) + Real Zero-PyTorch ONNX W4A8 Export!
    print(f"\n=== [Step 1.3] Gate 3G Zero-Byte rel_fkl PTQ + Zero-PyTorch ONNX W4A8 Export (lam={lam_export:.2f}) ===", flush=True)
    sd_exp = interpolate_state_dicts_wise_ft(sd_v3_cpu, sd_mwer_cpu, lam_export)
    model.load_state_dict(sd_exp)
    model.to(device).eval()

    calib_arr, calib_meta = _build_train_only_rel_fkl_calib(train_recs, sp, target_tokens=450000)
    rf_cfg = cfg_mwer["rel_fkl_ptq"]
    rf_seq = int(rf_cfg["seq_len"])
    rf_steps = int(rf_cfg["steps"])
    rf_bs = int(rf_cfg["batch_size"])
    cal_rng = np.random.default_rng(int(rf_cfg["seed"]))
    max_st = (len(calib_arr) - rf_seq - 2) // rf_seq
    cal_blocks = cal_rng.choice(max_st, size=rf_steps * rf_bs, replace=False)
    cal_seqs = np.stack([calib_arr[int(b) * rf_seq : int(b) * rf_seq + rf_seq].astype(np.int64) for b in cal_blocks], axis=0)
    bits_map = {nm: 4 for nm, _, _ in list_phase5a_quant_targets(model)}
    q_map, s_map, w_rel_fkl, rel_dep = run_rel_fkl_5a(
        model, bits_map, cal_seqs, device, steps=rf_steps, batch_size=rf_bs, lr_mult=1.5e-2, engram_table_mode="int4"
    )
    rf_meta = {"steps": rf_steps, "batch_size": rf_bs, "seq_len": rf_seq, "deployed_bytes": rel_dep}

    onnx_info = export_phase3f_to_onnx_w4a8(
        model, q_map, s_map, out_dir=V4_BUNDLE_DIR, accuracy_level=4, onnx_filename="rescorer_backbone_w4a8.onnx", max_seq_len=256
    )
    assert onnx_info["total_bundle_mib"] <= 11.4, f"ONNX bundle exceeded 11.4 MiB: {onnx_info['total_bundle_mib']}"
    assert onnx_info["engram"]["bin_mib"] <= 4.5 + 1e-9, f"Engram INT4 exceeded 4.5 MiB: {onnx_info['engram']['bin_mib']}"

    # 64 real bemtevi K=8 hypotheses for exact PyTorch rel_fkl W4A8 vs Zero-PyTorch ONNX W4A8 parity
    sample_texts_64: list[str] = []
    for nb in bundle["fleurs_test_clean"]["nbests"]:
        if len(nb) == 8:
            sample_texts_64.extend([h["text"] for h in nb])
            if len(sample_texts_64) >= 64:
                break
    sample_texts_64 = sample_texts_64[:64]

    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    pt_a8_scores_64: list[float] = []
    model_cpu = model.to("cpu").eval()
    w_rel_cpu = {k: v.to("cpu") for k, v in w_rel_fkl.items()}
    with torch.no_grad():
        for txt in sample_texts_64:
            ids = [bos_id] + sp.encode(txt or "", out_type=int) + [eos_id]
            x = torch.tensor([ids[:-1]], dtype=torch.int64)
            y = torch.tensor([ids[1:]], dtype=torch.int64)
            lg_a8 = forward_phase5a_with_weight_overrides(model_cpu, x, w_rel_cpu, a8_active=True, engram_table_mode="int4")
            pt_a8_scores_64.append(float(F.log_softmax(lg_a8.float(), dim=-1).gather(-1, y.unsqueeze(-1)).sum().item()))

    ort_scores_gz = OUT_DIR / "nbest_scores_onnx_v4_mwer_w4a8.json.gz"
    ort_sub = run_zero_pytorch_subprocess_eval(
        V4_BUNDLE_DIR, BUNDLE_PATH, tok_path, "rescorer_backbone_w4a8.onnx", ort_scores_gz, sample_texts_64, (4, 6)
    )
    assert ort_sub["zero_pytorch_verified"] is True and ort_sub["max_pad_leak"] == 0.0

    with gzip.open(ort_scores_gz, "rt", encoding="utf-8") as f:
        v4_onnx_scores = json.load(f)

    diff_64 = np.abs(np.array(ort_sub["sample_scores_64"]) - np.array(pt_a8_scores_64))
    mean_toks_64 = float(np.mean([len(sp.encode(t or "", out_type=int)) + 1 for t in sample_texts_64]))
    parity_64 = {
        "n_hyps": 64,
        "mean_scored_tokens_per_hyp": round(mean_toks_64, 2),
        "mean_abs_diff": round(float(diff_64.mean()), 5),
        "max_abs_diff": round(float(diff_64.max()), 5),
        "mean_abs_diff_per_tok": round(float(diff_64.mean() / mean_toks_64), 6),
    }

    # Evaluate ONNX v4 ONCE on blind 2,418 clips: (a) MAP val-retuned, (b) MAP 5p-locked, (c) MBR Pure, (d) MBR Hybrid!
    tun_onnx_map = tune_weights_on_val_only(bundle, v4_onnx_scores, map_grid)
    ev_onnx_map_retuned = evaluate_locked_config_all_splits(bundle, v4_onnx_scores, tun_onnx_map["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026)
    boot_onnx_map_retuned_v3 = _paired_bootstrap_vs_ref(bundle, v4_onnx_scores, tun_onnx_map["best_pure_neural"], v3_utts, common_vocab, n_boot=10000, boot_seed=2026)

    ev_onnx_map_5plocked = evaluate_locked_config_all_splits(bundle, v4_onnx_scores, locked_5p_pure, b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026)
    boot_onnx_map_5plocked_v3 = _paired_bootstrap_vs_ref(bundle, v4_onnx_scores, locked_5p_pure, v3_utts, common_vocab, n_boot=10000, boot_seed=2026)

    tun_onnx_mbr = tune_mbr_on_val_only(bundle, v4_onnx_scores, mbr_grid, fixed_map_weights=None)
    ev_onnx_mbr_pure = evaluate_mbr_blind_once(bundle, v4_onnx_scores, tun_onnx_mbr["best_pure_mbr"], b8_utts, v3_utts, common_vocab, n_boot=10000, boot_seed=2026)
    ev_onnx_mbr_hyb = evaluate_mbr_blind_once(bundle, v4_onnx_scores, tun_onnx_mbr["best_hybrid_mbr"], b8_utts, v3_utts, common_vocab, n_boot=10000, boot_seed=2026)

    # Check promotion criterion (`H5S.1`)
    cands = [
        ("onnx_v4_map_retuned", ev_onnx_map_retuned["blind_4split_means"]["norm_wer_pct"], boot_onnx_map_retuned_v3["four_split_macro"]["wer"]),
        ("onnx_v4_map_5plocked", ev_onnx_map_5plocked["blind_4split_means"]["norm_wer_pct"], boot_onnx_map_5plocked_v3["four_split_macro"]["wer"]),
        ("onnx_v4_mbr_pure", ev_onnx_mbr_pure["blind_4split_means"]["norm_wer_pct"], ev_onnx_mbr_pure["bootstrap_vs_v3_onnx_map"]["four_split_macro"]["wer"]),
        ("onnx_v4_mbr_hybrid", ev_onnx_mbr_hyb["blind_4split_means"]["norm_wer_pct"], ev_onnx_mbr_hyb["bootstrap_vs_v3_onnx_map"]["four_split_macro"]["wer"]),
    ]
    for name, wer4, bstat in cands:
        print(
            f"  [ONNX v4 {name:22s}] 4-Mean={wer4:.3f}% (Δ vs 5p_v3={bstat['diff_b_minus_a']:+.3f}pp, p={bstat['p_value_two_sided']:.4f})",
            flush=True,
        )

    t4_ms = float(ort_sub["cpu_latency"]["threads_4"]["median_ms_per_8hyp_utt"])
    promoted = any(
        (wer4 < V3_ONNX_REF_WER_4MEAN_PCT) and (float(bstat["p_value_two_sided"]) < 0.05) and (onnx_info["total_bundle_mib"] <= 11.4) and (t4_ms <= 20.0)
        for _, wer4, bstat in cands
    )
    print(f"  [H5S.1 PROMOTION DECISION] promoted={promoted} (size={onnx_info['total_bundle_mib']:.4f} MiB, t4={t4_ms:.2f} ms)", flush=True)

    # 5. Step 1.4: Tiny <= 12-Feature L2-Regularized N-Best Linear Reranker Diagnostic
    reranker_rep = run_step14_linear_reranker(
        train_recs=train_recs,
        bundle=bundle,
        v3_bundle_dir=GATE5Q_DIR / "onnx_rescorer_v3",
        v4_bundle_dir=V4_BUNDLE_DIR,
        sp=sp,
        b8_utts=b8_utts,
        v3_utts=v3_utts,
        common_vocab=common_vocab,
        l2_grid=[float(x) for x in prereg["track_5s1"]["step_1_4_linear_reranker"]["l2_grid"]],
    )

    report = {
        "track": "5S.1",
        "bundle_sha256": b_sha,
        "source_checkpoint_sha256": SOURCE_V3_CKPT_SHA256,
        "mwer_seed_training": seed_results,
        "selected_seed_val_only": win_seed,
        "wise_ft_val_only_sweep": wise_sweep,
        "selected_lambda_val_only": lam_star,
        "best_positive_lambda_val_only": lam_pos_star,
        "exported_lambda": lam_export,
        "fp32_blind_evals": fp32_evals,
        "rel_fkl_calibration": {**rf_meta, **calib_meta},
        "onnx_bundle_w4a8": onnx_info,
        "zero_pytorch_runtime_w4a8": ort_sub,
        "parity_64_hyps": parity_64,
        "onnx_v4_blind_evals": {
            "map_val_retuned": {"tuning": tun_onnx_map, "eval": ev_onnx_map_retuned, "bootstrap_vs_v3": boot_onnx_map_retuned_v3},
            "map_5p_locked": {"locked_weights": locked_5p_pure, "eval": ev_onnx_map_5plocked, "bootstrap_vs_v3": boot_onnx_map_5plocked_v3},
            "mbr_pure": {"tuning": tun_onnx_mbr["best_pure_mbr"], "eval": ev_onnx_mbr_pure},
            "mbr_hybrid": {"tuning": tun_onnx_mbr["best_hybrid_mbr"], "eval": ev_onnx_mbr_hyb},
        },
        "h5s1_promoted": promoted,
        "step_1_4_linear_reranker": reranker_rep,
    }
    dump_json_strict(OUT_DIR / "track_5s1_mwer_onnx_report.json", report)
    print(f"=== Track 5S.1 COMPLETE -> {OUT_DIR / 'track_5s1_mwer_onnx_report.json'} ===", flush=True)
    return report


if __name__ == "__main__":
    run_track_5s1_mwer_and_reranker()
