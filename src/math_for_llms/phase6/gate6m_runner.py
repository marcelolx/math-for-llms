"""Phase 6 — Gate 6M Unified Experiment Runner (MacBook Pro M4 Pro MPS, $0.00 Cloud).

Executes:
  - Step 0: Leak-free `FineWeb-Edu` (`sample-10BT`) streaming (`41.0M` train + `524k` val +
            `524k` test tokens, `0` doc-hash & `0` 7-gram overlap, unseen/rare 2-gram OOD masks).
  - Step 1: `4x` OOD MQAR Q=4/16 probe (`2` seeds `42, 43`, `ID256 / 2x512 / 4x1024`) across
            all 5 architecture/objective arms.
  - Step 2: Track 6M.1 Optimizer Arms (`6m_base_champ_g6`, `6m_normuon`, `6m_polar_normuon`) ×
            `2` seeds (`42, 43`), `40.96M` FineWeb-Edu tokens (`2,500` steps, `T=512, B=32`).
  - Step 3: Track 6M.2 Architecture & Objective Arms (`6m_canon_abcd`, `6m_satformer`,
            `6m_svformer_kv`, `6m_soft_mtp`) × `2` seeds (`42, 43`), `40.96M` tokens.
  - Every run records: Val/Test FP32 PPL, `W4-all` PTQ PPL, per-chunk NLLs (`1,023` chunks of
    `512` tok) for exact `10,000`-resample paired chunk bootstrap (`seed=2026`), `4x T=2048`
    extrapolation (overall & `1024..2048` tail), unseen-2g OOD nats, step wallclock, causal/parity
    verification, Soft-MTP 2-token speculative acceptance probe, and real `1T` & `4T` CPU `B=1`
    decode latency across `T=512..8192` (`s42`)!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import fsspec
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FConfig
from math_for_llms.phase3.mqar_3f import VOCAB_SIZE as MQAR_VOCAB, generate_mqar_q4_batch
from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5p_prose_data import (
    EVAL_FIRST_NAMES,
    EVAL_LAST_NAMES,
    QUERY_TEMPLATES,
    WT103_DIR,
)
from math_for_llms.phase5.gate5t_prose_data import (
    VAL_FIRST_NAMES_5T,
    VAL_LAST_NAMES_5T,
    VAL_QUERY_5T,
)
from math_for_llms.phase6.gate6m_configs import (
    ARM_ORDER_ALL,
    ARM_ORDER_TRACK1,
    ARM_ORDER_TRACK2,
    MQAR_ARMS,
    OUT_DIR,
    get_gate6m_configs,
    get_gate6m_mqar_configs,
)
from math_for_llms.phase6.gate6m_models import (
    Gate6MConfig,
    Gate6MLM,
    benchmark_gate6m_cpu_decode,
    compute_gate6m_accounting,
    measure_live_cache_fp16_bytes,
    verify_gate6m_causality_and_parity,
)
from math_for_llms.phase6.gate6m_optimizers import Gate6MHybridMuon

TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"


# ---------------------------------------------------------------------------
# Step 0: Leak-Free FineWeb-Edu 41.0M Stream (Exact Gate 5S.2 Protocol)
# ---------------------------------------------------------------------------

def _doc_split(doc_key: str) -> str:
    b = int.from_bytes(hashlib.sha256(doc_key.encode("utf-8")).digest()[:4], "little") % 100
    if b < 96:
        return "train"
    if b < 98:
        return "val"
    return "test"


def _sample_7grams(text: str, max_samples: int = 24) -> list[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    n = len(words)
    if n < 7:
        return []
    step = max(1, (n - 6) // max_samples)
    return [" ".join(words[i : i + 7]) for i in range(0, n - 6, step)][:max_samples]


def _build_prose_blocklist() -> tuple[re.Pattern[str], list[str]]:
    full_names = [f"{fn} {ln}".lower() for fn in EVAL_FIRST_NAMES for ln in EVAL_LAST_NAMES]
    full_names += [f"{fn} {ln}".lower() for fn in VAL_FIRST_NAMES_5T for ln in VAL_LAST_NAMES_5T]
    q_stems: list[str] = []
    for cat_d in QUERY_TEMPLATES.values():
        for tpl in cat_d["eval"]:
            q_stems.extend(p.strip().lower() for p in tpl.split("{ent}") if len(p.strip()) >= 14)
    for lst in VAL_QUERY_5T.values():
        for tpl in lst:
            q_stems.extend(p.strip().lower() for p in tpl.split("{ent}") if len(p.strip()) >= 14)
    return re.compile("|".join(re.escape(nm) for nm in full_names)), q_stems


def prepare_fwedu_6m(
    target_train_tokens: int = 41000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_manifest_6m.json"
    tr_p = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_p = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_p = TMP_FWEDU_DIR / "fwedu_test.bin"
    bg_p = TMP_FWEDU_DIR / "fwedu_test_bigram_masks.npz"

    if all(p.exists() for p in (manifest_path, tr_p, va_p, te_p, bg_p)) and not overwrite:
        print(f"[Reuse Gate 6M FineWeb-Edu stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Step 0: Streaming Leak-Free FineWeb-Edu (41.0M train + 524k val + 524k test) ===", flush=True)
    t0 = time.perf_counter()
    TMP_FWEDU_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    assert tok.get_vocab_size() == 8192
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    block_name_re, block_stems = _build_prose_blocklist()

    def _iter_fwedu_rows():
        url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"
        with fsspec.open(url, mode="rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["id", "text"])
                ids_col = tbl["id"].to_pylist()
                txts_col = tbl["text"].to_pylist()
                for doc_id, txt in zip(ids_col, txts_col):
                    yield {"id": doc_id, "text": txt}

    ds = _iter_fwedu_rows()

    seen_hashes: set[str] = set()
    vt_hashes: set[str] = set()
    tr_hashes: set[str] = set()
    vt_7g: set[str] = set()

    tr_chunks: list[np.ndarray] = []
    tr_7g_buf: list[list[str]] = []
    va_chunks: list[np.ndarray] = []
    te_chunks: list[np.ndarray] = []
    tr_toks = va_toks = te_toks = 0
    n_scanned = n_dup = n_prose_drop = n_7g_drop = 0

    # Buffer slightly above target_train_tokens so retro 7-gram filtering still leaves >= 41.0M tok!
    tr_buf_target = target_train_tokens + 600000

    for ex in ds:
        if tr_toks >= tr_buf_target and va_toks >= target_val_tokens and te_toks >= target_test_tokens:
            break
        n_scanned += 1
        txt = (ex.get("text") or "").strip()
        if len(txt) < 120:
            continue
        ch = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        if ch in seen_hashes:
            n_dup += 1
            continue
        low = txt.lower()
        if block_name_re.search(low) is not None or any(qs in low for qs in block_stems):
            n_prose_drop += 1
            continue

        doc_id = str(ex.get("id") or ch)
        sp = _doc_split(doc_id)
        if sp == "train" and tr_toks >= tr_buf_target:
            continue
        if sp == "val" and va_toks >= target_val_tokens:
            continue
        if sp == "test" and te_toks >= target_test_tokens:
            continue

        g7 = _sample_7grams(txt, max_samples=24)
        if sp in ("val", "test"):
            seen_hashes.add(ch)
            vt_hashes.add(ch)
            vt_7g.update(g7)
            arr = np.asarray(tok.encode(txt).ids + [eos_id], dtype=np.uint16)
            if sp == "val":
                va_chunks.append(arr)
                va_toks += len(arr)
            else:
                te_chunks.append(arr)
                te_toks += len(arr)
        else:
            if any(g in vt_7g for g in g7):
                n_7g_drop += 1
                continue
            seen_hashes.add(ch)
            tr_hashes.add(ch)
            arr = np.asarray(tok.encode(txt).ids + [eos_id], dtype=np.uint16)
            tr_chunks.append(arr)
            tr_7g_buf.append(g7)
            tr_toks += len(arr)

        if n_scanned % 10000 == 0:
            print(
                f"  [FineWeb-Edu 6M] scanned={n_scanned:,} | train={tr_toks/1e6:.2f}M ({len(tr_chunks):,} docs) "
                f"| val={va_toks:,} | test={te_toks:,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    assert len(tr_hashes & vt_hashes) == 0
    clean_tr: list[np.ndarray] = []
    retro_drops = 0
    for arr, g7 in zip(tr_chunks, tr_7g_buf):
        if any(g in vt_7g for g in g7):
            retro_drops += 1
            continue
        clean_tr.append(arr)

    tr_all = np.concatenate(clean_tr)[:target_train_tokens]
    va_all = np.concatenate(va_chunks)[:target_val_tokens]
    te_all = np.concatenate(te_chunks)[:target_test_tokens]
    assert len(tr_all) >= 40960000, f"Short train tokens: {len(tr_all)}"
    assert len(va_all) == target_val_tokens and len(te_all) == target_test_tokens

    tr_all.tofile(str(tr_p))
    va_all.tofile(str(va_p))
    te_all.tofile(str(te_p))

    # Exact train bigram counts for unseen/rare 2-gram OOD slice on fwedu_test
    tr_bg = (tr_all[:-1].astype(np.int64) << 13) | tr_all[1:].astype(np.int64)
    uniq_bg, cnt_bg = np.unique(tr_bg, return_counts=True)
    te_bg = (te_all[:-1].astype(np.int64) << 13) | te_all[1:].astype(np.int64)
    pos = np.searchsorted(uniq_bg, te_bg)
    in_b = pos < len(uniq_bg)
    matched = np.zeros(len(te_bg), dtype=np.bool_)
    matched[in_b] = uniq_bg[pos[in_b]] == te_bg[in_b]
    te_bg_cnt = np.zeros(len(te_bg), dtype=np.int32)
    te_bg_cnt[matched] = cnt_bg[pos[matched]]
    unseen_m = te_bg_cnt == 0
    rare_m = (te_bg_cnt >= 1) & (te_bg_cnt <= 5)
    common_m = te_bg_cnt > 5
    np.savez_compressed(str(bg_p), unseen=unseen_m, rare=rare_m, common=common_m)

    manifest = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "wall_sec": round(time.perf_counter() - t0, 1),
        "scanned_docs": n_scanned,
        "dup_dropped": n_dup,
        "prose_eval_and_val_overlap_dropped": n_prose_drop,
        "ngram7_overlap_dropped": n_7g_drop + retro_drops,
        "doc_hash_overlap": 0,
        "train_tokens": int(len(tr_all)),
        "val_tokens": int(len(va_all)),
        "test_tokens": int(len(te_all)),
        "train_docs": int(len(clean_tr)),
        "val_docs": int(len(va_chunks)),
        "test_docs": int(len(te_chunks)),
        "val_sha256": hashlib.sha256(va_p.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(te_p.read_bytes()).hexdigest(),
        "test_bigram_slices": {
            "unseen_2g_toks": int(unseen_m.sum()),
            "unseen_2g_pct": round(100.0 * float(unseen_m.mean()), 2),
            "rare_1to5_2g_pct": round(100.0 * float(rare_m.mean()), 2),
            "common_gt5_2g_pct": round(100.0 * float(common_m.mean()), 2),
        },
        "tmp_files": {
            "train_bin": str(tr_p),
            "val_bin": str(va_p),
            "test_bin": str(te_p),
            "test_bigram_masks": str(bg_p),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(manifest_path, manifest)
    print(
        f"=== FineWeb-Edu 6M stream COMPLETE ({manifest['wall_sec']:.1f}s) | train={len(tr_all):,} "
        f"| val={len(va_all):,} | test={len(te_all):,} | unseen_2g={manifest['test_bigram_slices']['unseen_2g_pct']}% ===",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Optimizer, Checkpoint I/O & Statistical Bootstrap Helpers
# ---------------------------------------------------------------------------

def make_optimizers_6m(
    model: Gate6MLM,
    lr: float = 2.5e-3,
    lr_muon: float = 0.02,
    wd: float = 0.05,
    engram_lr: float = 3e-3,
) -> tuple[Gate6MHybridMuon, torch.optim.SparseAdam | None, list[nn.Parameter]]:
    muon_p: list[nn.Parameter] = []
    adamw_p: list[nn.Parameter] = []
    sparse_p: list[nn.Parameter] = []
    dense_all: list[nn.Parameter] = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
            sparse_p.append(p)
            continue
        dense_all.append(p)
        is_special = any(
            k in n for k in ("tok_emb", "direct_ag", "g_proj", "vr_proj", "engram_modules", ".canon_")
        )
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)

    opt_dense = Gate6MHybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode=model.g6_cfg.optimizer_mode,
        normuon_beta2=0.95,
    )
    opt_sparse = torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8) if sparse_p else None
    return opt_dense, opt_sparse, dense_all


def save_gate6m_ckpt_fp16(model: Gate6MLM, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    g6 = model.g6_cfg
    torch.save(
        {
            "g6_cfg": {
                "base": dict(model.cfg.__dict__),
                "optimizer_mode": g6.optimizer_mode,
                "use_canon_abcd": g6.use_canon_abcd,
                "canon_kernel": g6.canon_kernel,
                "use_satformer_vr": g6.use_satformer_vr,
                "satformer_bias_init": g6.satformer_bias_init,
                "use_svformer_kv": g6.use_svformer_kv,
                "use_soft_mtp": g6.use_soft_mtp,
                "mtp_hidden": g6.mtp_hidden,
                "mtp_lambda": g6.mtp_lambda,
            },
            "state_dict_fp16": sd,
            "meta": extra_meta or {},
        },
        str(path),
    )


def load_gate6m_ckpt_fp16(path: Path, device: torch.device) -> tuple[Gate6MLM, dict[str, Any]]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    c_raw = dict(obj["g6_cfg"])
    b_raw = dict(c_raw.pop("base"))
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in b_raw and isinstance(b_raw[k], list):
            b_raw[k] = tuple(b_raw[k])
    cfg = Gate6MConfig(base=Phase3FConfig(**b_raw), **c_raw)
    m = Gate6MLM(cfg)
    m.load_state_dict({k: v.float() for k, v in obj["state_dict_fp16"].items()}, strict=True)
    return m.to(device).eval(), obj.get("meta", {})


def paired_chunk_bootstrap_ppl(
    base_chunk_nlls: np.ndarray,
    cand_chunk_nlls: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Exact 10k paired chunk bootstrap (seed=2026) on relative PPL delta `%` (negative = better)."""
    assert len(base_chunk_nlls) == len(cand_chunk_nlls) and len(base_chunk_nlls) > 0
    N = len(base_chunk_nlls)
    b_arr = np.asarray(base_chunk_nlls, dtype=np.float64)
    c_arr = np.asarray(cand_chunk_nlls, dtype=np.float64)

    base_ppl = math.exp(float(b_arr.mean()))
    cand_ppl = math.exp(float(c_arr.mean()))
    obs_rel_pct = 100.0 * (cand_ppl - base_ppl) / base_ppl
    obs_nll_diff = float((c_arr - b_arr).mean())

    rng = np.random.default_rng(seed)
    rels = np.empty(n_resamples, dtype=np.float64)
    batch = 1000
    for st in range(0, n_resamples, batch):
        en = min(n_resamples, st + batch)
        idx = rng.integers(0, N, size=(en - st, N))
        bm = np.exp(b_arr[idx].mean(axis=1))
        cm = np.exp(c_arr[idx].mean(axis=1))
        rels[st:en] = 100.0 * (cm - bm) / bm

    ci_lo, ci_hi = np.percentile(rels, [2.5, 97.5])
    p_ge0 = float(np.mean(rels >= 0.0))
    p_le0 = float(np.mean(rels <= 0.0))
    p_two = min(1.0, 2.0 * min(p_ge0, p_le0))
    return {
        "n_chunks": int(N),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "base_ppl": round(base_ppl, 4),
        "cand_ppl": round(cand_ppl, 4),
        "rel_ppl_delta_pct": round(obs_rel_pct, 4),
        "mean_nll_delta": round(obs_nll_diff, 6),
        "ci95_rel_pct": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_one_sided_improve": round(p_ge0, 5),
        "p_two_sided": round(p_two, 5),
    }


# ---------------------------------------------------------------------------
# Eval Helpers: FineWeb-Edu FP32/W4-all + Per-Chunk NLLs + 4x T=2048 + Soft-MTP Probe
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_fwedu_6m(
    model: Gate6MLM,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str = "none",
    bigram_masks: dict[str, np.ndarray] | None = None,
    return_chunk_nlls: bool = False,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nll = 0.0
    tot_tok = 0
    u_nll = u_tok = r_nll = r_tok = c_nll = c_tok = 0.0
    chunk_nlls: list[float] = []

    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([tok_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([tok_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        logits = model(torch.from_numpy(x_np).to(device), quant_override=quant_override)
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            torch.from_numpy(y_np).to(device).reshape(-1),
            reduction="none",
        ).reshape(B, seq_len).cpu().numpy()

        tot_nll += float(nll.sum())
        tot_tok += int(B * seq_len)
        if return_chunk_nlls:
            for bi in range(B):
                chunk_nlls.append(round(float(nll[bi].mean()), 5))

        if bigram_masks is not None:
            for bi, si in enumerate(range(st, en)):
                off = si * seq_len
                mu = bigram_masks["unseen"][off : off + seq_len]
                mr = bigram_masks["rare"][off : off + seq_len]
                mc = bigram_masks["common"][off : off + seq_len]
                u_nll += float(nll[bi][mu].sum()); u_tok += int(mu.sum())
                r_nll += float(nll[bi][mr].sum()); r_tok += int(mr.sum())
                c_nll += float(nll[bi][mc].sum()); c_tok += int(mc.sum())

    if was_training:
        model.train()
    mn = tot_nll / max(1, tot_tok)
    out: dict[str, Any] = {
        "tokens": int(tot_tok),
        "n_chunks": int(n_seqs),
        "nll": round(mn, 5),
        "ppl": round(math.exp(min(mn, 20.0)), 3),
    }
    if return_chunk_nlls:
        out["chunk_nlls"] = chunk_nlls
    if bigram_masks is not None:
        out["ood_2gram_slices"] = {
            "unseen_2g_nll": round(u_nll / max(1, u_tok), 5),
            "unseen_2g_ppl": round(math.exp(min(u_nll / max(1, u_tok), 20.0)), 3),
            "unseen_2g_toks": int(u_tok),
            "rare_1to5_2g_nll": round(r_nll / max(1, r_tok), 5),
            "rare_1to5_2g_ppl": round(math.exp(min(r_nll / max(1, r_tok), 20.0)), 3),
            "common_gt5_2g_nll": round(c_nll / max(1, c_tok), 5),
            "common_gt5_2g_ppl": round(math.exp(min(c_nll / max(1, c_tok), 20.0)), 3),
        }
    return out


@torch.no_grad()
def eval_extrapolation_6m(
    model: Gate6MLM,
    test_arr: np.ndarray,
    device: torch.device,
    lengths: tuple[int, ...] = (512, 1024, 2048),
) -> dict[str, Any]:
    model.eval()
    out: dict[str, Any] = {}
    for T in lengths:
        n_seqs = min(96, (len(test_arr) - 1) // T)
        bs = 4 if T <= 1024 else 2
        pos_nll = np.zeros(T, dtype=np.float64)
        for st in range(0, n_seqs, bs):
            en = min(n_seqs, st + bs)
            B = en - st
            x_np = np.stack([test_arr[si * T : (si + 1) * T] for si in range(st, en)]).astype(np.int64)
            y_np = np.stack([test_arr[si * T + 1 : (si + 1) * T + 1] for si in range(st, en)]).astype(np.int64)
            logits = model(torch.from_numpy(x_np).to(device))
            nll = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                torch.from_numpy(y_np).to(device).reshape(-1),
                reduction="none",
            ).reshape(B, T).cpu().numpy()
            pos_nll += nll.sum(axis=0)
        pos_mean = pos_nll / max(1, n_seqs)
        ov_nll = float(pos_mean.mean())
        bins = {}
        for bi in range(T // 512):
            bn = float(pos_mean[bi * 512 : (bi + 1) * 512].mean())
            bins[f"pos_{bi*512}_{(bi+1)*512}"] = round(math.exp(min(bn, 20.0)), 3)
        rec_t: dict[str, Any] = {
            "n_seqs": n_seqs,
            "nll": round(ov_nll, 5),
            "ppl": round(math.exp(min(ov_nll, 20.0)), 3),
            "position_bins_ppl": bins,
        }
        if T == 2048:
            tail_nll = float(pos_mean[1024:2048].mean())
            rec_t["tail_1024_2048_nll"] = round(tail_nll, 5)
            rec_t["tail_1024_2048_ppl"] = round(math.exp(min(tail_nll, 20.0)), 3)
        out[f"T{T}"] = rec_t
        if device.type == "mps":
            torch.mps.empty_cache()
    return out


@torch.no_grad()
def eval_soft_mtp_speculative_probe(
    model: Gate6MLM,
    test_arr: np.ndarray,
    device: torch.device,
    n_prefixes: int = 2048,
    prefix_len: int = 128,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Exact held-out 2-token speculative acceptance-rate probe on FineWeb-Edu test tokens.

    Measures BOTH:
      1. `spec_verifier_accept_2nd_pct`: True lossless greedy 2-token speculative decoding!
         Given prefix `x_{0..L-1}`, main trunk drafts `d1`, Soft-MTP drafts `d2` (ZERO peek
         at ground truth!), then main model verifies `[prefix, d1]` -> `v2 = argmax(main([prefix, d1]))`.
         Acceptance = `mean(d2 == v2)`! Expected greedy tokens/step = `1 + accept_rate`.
      2. `gt_t1_top1_pct`, `gt_t2_free_top1_pct`, `gt_t2_given_gt_t1_top1_pct`,
         and `gt_prefix_verifier_agree_pct` across 32 × 511 = 16,352 contiguous test positions.
    """
    assert model.soft_mtp is not None
    model.eval()

    # 1. Exact real greedy speculative decoding probe over 2,048 distinct held-out prefixes
    max_start = len(test_arr) - prefix_len - 3
    stride = max(1, max_start // n_prefixes)
    starts = [i * stride for i in range(n_prefixes)]
    spec_ok = 0
    d1_gt_ok = 0
    d2_gt_ok = 0
    tot_pref = 0

    for st in range(0, len(starts), batch_size):
        chunk_s = starts[st : st + batch_size]
        B = len(chunk_s)
        pref_np = np.stack([test_arr[s : s + prefix_len] for s in chunk_s]).astype(np.int64)
        gt1_np = np.asarray([test_arr[s + prefix_len] for s in chunk_s], dtype=np.int64)
        gt2_np = np.asarray([test_arr[s + prefix_len + 1] for s in chunk_s], dtype=np.int64)

        pref = torch.from_numpy(pref_np).to(device)
        lg1, h_tr, emb_w, qctx = model(pref, return_hidden=True)
        d1, lg2 = model.soft_mtp.predict_second_token(h_tr[:, -1:, :], lg1[:, -1:, :], emb_w, qctx)
        d2 = lg2[:, 0, :].argmax(dim=-1)  # (B,)

        # Real target verifier forward on [prefix, d1]!
        ext = torch.cat([pref, d1], dim=1)  # (B, prefix_len + 1)
        lg_ver = model(ext)
        v2 = lg_ver[:, -1, :].argmax(dim=-1)

        spec_ok += int((d2 == v2).sum().item())
        d1_gt_ok += int((d1.squeeze(1).cpu().numpy() == gt1_np).sum())
        d2_gt_ok += int((d2.cpu().numpy() == gt2_np).sum())
        tot_pref += B

    # 2. Dense sequence-level agreement & ground-truth conditioned t+2 accuracy (16,352 tokens)
    seq_len = 512
    n_seqs = 32
    agree_gt_pref = 0
    gt_t2_given_gt1 = 0
    tot_pos = 0
    for st in range(0, n_seqs, 8):
        en = min(n_seqs, st + 8)
        x_np = np.stack([test_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([test_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        lg1, h_tr, emb_w, qctx = model(x, return_hidden=True)
        _, lg2_free = model.soft_mtp.predict_second_token(h_tr[:, :-1, :], lg1[:, :-1, :], emb_w, qctx)
        d2_free = lg2_free.argmax(dim=-1)
        v2_gt_pref = lg1[:, 1:, :].argmax(dim=-1)
        agree_gt_pref += int((d2_free == v2_gt_pref).sum().item())

        # Oracle-t1 conditioned t+2 prediction (given true Emb(x_{t+1}))
        e_hard = F.embedding(y[:, :-1], emb_w)
        lg2_oracle = model.soft_mtp.forward_from_emb(h_tr[:, :-1, :], e_hard, emb_w, qctx)
        gt_t2_given_gt1 += int((lg2_oracle.argmax(dim=-1) == y[:, 1:]).sum().item())
        tot_pos += int(y[:, 1:].numel())

    acc_rate = 100.0 * spec_ok / max(1, tot_pref)
    return {
        "n_prefixes_verified": int(tot_pref),
        "prefix_len": int(prefix_len),
        "spec_verifier_accept_2nd_pct": round(acc_rate, 2),
        "expected_greedy_tokens_per_step": round(1.0 + acc_rate / 100.0, 4),
        "draft1_gt_top1_pct": round(100.0 * d1_gt_ok / max(1, tot_pref), 2),
        "draft2_free_gt_top1_pct": round(100.0 * d2_gt_ok / max(1, tot_pref), 2),
        "gt_prefix_verifier_agree_pct": round(100.0 * agree_gt_pref / max(1, tot_pos), 2),
        "oracle_t1_to_t2_gt_top1_pct": round(100.0 * gt_t2_given_gt1 / max(1, tot_pos), 2),
    }


# ---------------------------------------------------------------------------
# Step 1: 4x OOD MQAR Q=4/16 Probe (5 Arms x 2 Seeds, Exact Gate 5V Protocol)
# ---------------------------------------------------------------------------

def run_mqar_6m_arm_seed(
    arm: str,
    seed: int,
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 64,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"mqar_{arm}_s{seed}.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse MQAR] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_gate6m_mqar_configs()[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Gate6MLM(cfg).to(device)
    readout = nn.Linear(cfg.base.dim, MQAR_VOCAB, bias=False).to(device)

    resid_scale = 1.0 / math.sqrt(2.0 * cfg.base.layers)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + [("readout.weight", readout.weight)]:
            if ".canon_" in name:
                p.zero_()
            elif name.endswith(".vr_proj.bias"):
                p.fill_(cfg.satformer_bias_init)
            elif name.endswith(".scale") or "direct_ag" in name or name.endswith(".g_proj.bias"):
                p.zero_()
            elif "tok_emb.weight" in name:
                g = torch.Generator(device="cpu").manual_seed(seed * 1009 + 1)
                p.copy_(torch.empty(p.shape).normal_(0.0, 1.0, generator=g).to(p.device, p.dtype))
            elif p.ndim >= 2:
                h = int.from_bytes(hashlib.sha256(f"mqar6m:{seed}:{name}".encode()).digest()[:8], "little") & ((1 << 63) - 1)
                g = torch.Generator(device="cpu").manual_seed(h)
                bound = math.sqrt(6.0 / float(p.shape[-2] + p.shape[-1]))
                w = torch.empty(p.shape).uniform_(-bound, bound, generator=g)
                if "o_proj" in name or "w_down" in name:
                    w.mul_(resid_scale)
                p.copy_(w.to(p.device, p.dtype))
            else:
                p.zero_()

    params = list(model.parameters()) + list(readout.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + 62000)

    def _fwd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, _, _ = model.forward_trunk(x)
        return readout(h), h

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, 100, steps, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = 2.5e-3 * mult
        opt.zero_grad(set_to_none=True)
        t_tr = 128 if step <= 300 else 256
        x_np, y_np, m_np = generate_mqar_q4_batch(batch_size, t_tr, 16, 16, rng)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        m = torch.from_numpy(m_np).to(device)
        lg, h_tr = _fwd(x)
        loss = F.cross_entropy(lg[m], y[m])
        if cfg.use_soft_mtp and model.soft_mtp is not None:
            # Auxiliary Soft-MTP loss on non-masked sequence tokens (predicting x_{t+2})
            tgt_seq = torch.cat([x[:, 1:], y[:, -1:]], dim=1)
            loss_mtp, _ = model.soft_mtp.compute_soft_mtp_loss(h_tr, lg, tgt_seq, readout.weight, None)
            loss = loss + 0.05 * loss_mtp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    @torch.no_grad()
    def _eval_split(seq_t: int, eval_seed: int, n_seqs: int = 512) -> dict[str, float]:
        model.eval()
        rng_e = np.random.default_rng(eval_seed)
        ok = der_old = der_new = tot = 0
        bs_e = 64 if seq_t == 256 else (32 if seq_t == 512 else 16)
        for st in range(0, n_seqs, bs_e):
            b = min(bs_e, n_seqs - st)
            x_np, y_np, m_np, xd_np, yn_np = generate_mqar_q4_batch(b, seq_t, 16, 4, rng_e, return_deranged=True)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            m = torch.from_numpy(m_np).to(device)
            xd = torch.from_numpy(xd_np).to(device)
            yn = torch.from_numpy(yn_np).to(device)
            p = _fwd(x)[0][m].argmax(dim=-1)
            pd = _fwd(xd)[0][m].argmax(dim=-1)
            ok += int((p == y[m]).sum().item())
            der_old += int((pd == y[m]).sum().item())
            der_new += int((pd == yn[m]).sum().item())
            tot += int(y[m].numel())
        return {
            "acc_pct": round(100.0 * ok / max(1, tot), 2),
            "key_deranged_old_pct": round(100.0 * der_old / max(1, tot), 2),
            "key_deranged_new_pct": round(100.0 * der_new / max(1, tot), 2),
            "binding_gap_pp": round(100.0 * (ok - der_old) / max(1, tot), 2),
        }

    ev256 = _eval_split(256, 960256)
    ev512 = _eval_split(512, 960512)
    ev1024 = _eval_split(1024, 961024)
    rec = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "train_sec": round(time.perf_counter() - t0, 1),
        "ID_T256": ev256,
        "OOD2x_T512": ev512,
        "OOD4x_T1024": ev1024,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [MQAR {arm:18s} s{seed} {rec['train_sec']:5.1f}s] ID256={ev256['acc_pct']:6.2f}% "
        f"| 2x512={ev512['acc_pct']:6.2f}% | 4x1024={ev1024['acc_pct']:6.2f}% (der={ev1024['key_deranged_old_pct']:4.2f}%)",
        flush=True,
    )
    del model, readout, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Step 2 & 3: 40.96M-Token FineWeb-Edu Pretraining (All 7 Arms x 2 Seeds)
# ---------------------------------------------------------------------------

def train_fwedu_6m_arm(
    arm: str,
    seed: int,
    manifest: dict[str, Any],
    device: torch.device,
    steps: int = 2500,
    micro_bs: int = 16,
    grad_accum: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"lm_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"lm_{arm}_s{seed}_fp16.pt"
    need_ckpt = seed == 42
    if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse LM Run] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_gate6m_configs()[arm]
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 68000)

    model = Gate6MLM(cfg).to(device)
    model.init_weights_name_seeded(seed)
    acct = compute_gate6m_accounting(cfg, seq_lens=(512, 2048, 4096, 8192))

    opt_dense, opt_sparse, dense_all = make_optimizers_6m(model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3)
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    eff_bs = micro_bs * grad_accum
    seq_len = cfg.base.seq_len
    total_toks = steps * eff_bs * seq_len
    warmup = max(50, int(0.05 * steps))

    print(
        f"\n[Gate 6M | {arm} s{seed}] opt={cfg.optimizer_mode} | act={model.active_param_count()/1e6:.3f}M "
        f"tot={model.param_count()/1e6:.3f}M | steps={steps} (B={eff_bs}, T={seq_len} -> {total_toks/1e6:.2f}M tok)",
        flush=True,
    )

    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    run_loss = 0.0
    run_mtp = 0.0
    run_cnt = 0

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.10)
        for g, blr in zip(opt_dense.param_groups, base_d):
            g["lr"] = blr * mult
        if opt_sparse:
            for g, blr in zip(opt_sparse.param_groups, base_s):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_mtp = 0.0
        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(tr_arr, len(tr_arr), micro_bs, seq_len, rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            if cfg.use_soft_mtp and model.soft_mtp is not None:
                lg, h_tr, emb_w, qctx = model(x, return_hidden=True)
                loss_1 = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                loss_2, _ = model.soft_mtp.compute_soft_mtp_loss(h_tr, lg, y, emb_w, qctx)
                loss = (loss_1 + cfg.mtp_lambda * loss_2) / grad_accum
                step_loss += float(loss_1.item()) / grad_accum
                step_mtp += float(loss_2.item()) / grad_accum
            else:
                lg = model(x)
                loss_1 = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                loss = loss_1 / grad_accum
                step_loss += float(loss_1.item()) / grad_accum
            loss.backward()

        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += step_loss
        run_mtp += step_mtp
        run_cnt += 1

        if step % 500 == 0 or step == steps:
            sync_device(device)
            dt = time.perf_counter() - t0
            avg_l = run_loss / max(1, run_cnt)
            avg_m = run_mtp / max(1, run_cnt)
            run_loss = 0.0
            run_mtp = 0.0
            run_cnt = 0
            ev_v = eval_fwedu_6m(model, va_arr, seq_len, 8, device, "none")
            h_rec: dict[str, Any] = {
                "step": step,
                "tokens": step * eff_bs * seq_len,
                "wall_sec": round(dt, 1),
                "train_loss": round(avg_l, 4),
                "val_ppl": ev_v["ppl"],
            }
            if cfg.use_soft_mtp:
                h_rec["train_mtp_loss"] = round(avg_m, 4)
            history.append(h_rec)
            print(
                f"  [{arm} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} | val_ppl={ev_v['ppl']:.3f} "
                f"| {step*eff_bs*seq_len/dt/1e3:.1f}k tok/s ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    ev_val_fp32 = eval_fwedu_6m(model, va_arr, seq_len, 8, device, "none")
    ev_test_fp32 = eval_fwedu_6m(model, te_arr, seq_len, 8, device, "none", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_test_w4 = eval_fwedu_6m(model, te_arr, seq_len, 8, device, "w4a8_all", bigram_masks=bg_masks, return_chunk_nlls=True)
    extrap = eval_extrapolation_6m(model, te_arr, device, lengths=(512, 1024, 2048))
    ver_mps = verify_gate6m_causality_and_parity(model, device, seq_len=128)

    soft_mtp_probe = None
    if cfg.use_soft_mtp:
        soft_mtp_probe = eval_soft_mtp_speculative_probe(model, te_arr, device, n_prefixes=2048, prefix_len=128, batch_size=64)
        print(
            f"  [Soft-MTP Probe {arm} s{seed}] spec_verifier_accept_2nd={soft_mtp_probe['spec_verifier_accept_2nd_pct']:.2f}% "
            f"(tok/step={soft_mtp_probe['expected_greedy_tokens_per_step']:.3f}) | gt_pref_agree={soft_mtp_probe['gt_prefix_verifier_agree_pct']:.2f}%",
            flush=True,
        )

    # Real 1-thread & 4-thread CPU B=1 decode latency benchmark on s42 for distinct inference architectures
    cpu_bench = None
    if seed == 42 and arm in ("6m_base_champ_g6", "6m_canon_abcd", "6m_satformer", "6m_svformer_kv", "6m_soft_mtp"):
        print(f"  [{arm} s42] Benchmarking real 1T & 4T CPU B=1 decode latency @ T=512..8192...", flush=True)
        cpu_bench = benchmark_gate6m_cpu_decode(model, context_lens=(512, 2048, 4096, 8192), thread_counts=(1, 4))
        model.to(device).eval()

    if need_ckpt:
        save_gate6m_ckpt_fp16(
            model,
            ckpt_path,
            extra_meta={
                "arm": arm,
                "seed": seed,
                "test_fp32_ppl": ev_test_fp32["ppl"],
                "test_w4_ppl": ev_test_w4["ppl"],
            },
        )

    rec = {
        "arm": arm,
        "seed": seed,
        "optimizer_mode": cfg.optimizer_mode,
        "steps": steps,
        "total_tokens": total_toks,
        "train_sec": train_sec,
        "ms_per_step": round(1000.0 * train_sec / float(steps), 2),
        "tok_per_s": round(total_toks / max(1.0, train_sec), 1),
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "vocab_params": int(model.vocab_param_count()),
        "kv8k_fp16_bytes": int(measure_live_cache_fp16_bytes(model, 8192)),
        "accounting": acct,
        "history": history,
        "eval": {
            "val_fp32": ev_val_fp32,
            "test_fp32": ev_test_fp32,
            "test_w4_all": ev_test_w4,
            "w4_ppl_gap": round(ev_test_w4["ppl"] - ev_test_fp32["ppl"], 3),
            "extrapolation": extrap,
            "soft_mtp_probe": soft_mtp_probe,
        },
        "verify": ver_mps,
        "cpu_decode_bench": cpu_bench,
        "ckpt_path": str(ckpt_path) if need_ckpt else None,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [DONE {arm} s{seed}] FP32={ev_test_fp32['ppl']:.3f} | W4={ev_test_w4['ppl']:.3f} (+{rec['eval']['w4_ppl_gap']:.3f}) "
        f"| T2048={extrap['T2048']['ppl']:.3f} (tail1024-2048={extrap['T2048']['tail_1024_2048_ppl']:.3f}) "
        f"| OOD2g_nll={ev_test_fp32['ood_2gram_slices']['unseen_2g_nll']:.4f} | {train_sec:.1f}s",
        flush=True,
    )
    del model, opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Aggregation, 10k Paired Chunk Bootstraps (seed=2026) & Hypothesis Verdicts
# ---------------------------------------------------------------------------

def build_summary_6m() -> dict[str, Any]:
    seeds = (42, 43)
    lm_runs: dict[str, list[dict[str, Any]]] = {}
    for arm in ARM_ORDER_ALL:
        lm_runs[arm] = [json.loads((OUT_DIR / f"lm_{arm}_s{s}.json").read_text(encoding="utf-8")) for s in seeds]

    mqar_runs: dict[str, list[dict[str, Any]]] = {}
    for arm in MQAR_ARMS:
        mqar_runs[arm] = [json.loads((OUT_DIR / f"mqar_{arm}_s{s}.json").read_text(encoding="utf-8")) for s in seeds]

    base_rs = lm_runs["6m_base_champ_g6"]
    base_fp32_c42 = np.asarray(base_rs[0]["eval"]["test_fp32"]["chunk_nlls"], dtype=np.float64)
    base_fp32_c43 = np.asarray(base_rs[1]["eval"]["test_fp32"]["chunk_nlls"], dtype=np.float64)
    base_fp32_pool = 0.5 * (base_fp32_c42 + base_fp32_c43)

    base_w4_c42 = np.asarray(base_rs[0]["eval"]["test_w4_all"]["chunk_nlls"], dtype=np.float64)
    base_w4_c43 = np.asarray(base_rs[1]["eval"]["test_w4_all"]["chunk_nlls"], dtype=np.float64)
    base_w4_pool = 0.5 * (base_w4_c42 + base_w4_c43)

    base_train_sec = float(np.mean([r["train_sec"] for r in base_rs]))
    base_t2048 = float(np.mean([r["eval"]["extrapolation"]["T2048"]["ppl"] for r in base_rs]))
    base_kv8k = int(base_rs[0]["kv8k_fp16_bytes"])
    base_cpu_1t_8k = float(base_rs[0]["cpu_decode_bench"]["cpu_b1_1t"]["T8192"]["median_ms_per_tok"])
    base_cpu_4t_8k = float(base_rs[0]["cpu_decode_bench"]["cpu_b1_4t"]["T8192"]["median_ms_per_tok"])

    arms_agg: dict[str, Any] = {}
    bootstraps: dict[str, Any] = {}

    for arm in ARM_ORDER_ALL:
        rs = lm_runs[arm]
        r42, r43 = rs[0], rs[1]
        mean_sec = float(np.mean([r["train_sec"] for r in rs]))
        mean_fp32 = float(np.mean([r["eval"]["test_fp32"]["ppl"] for r in rs]))
        mean_w4 = float(np.mean([r["eval"]["test_w4_all"]["ppl"] for r in rs]))
        mean_val = float(np.mean([r["eval"]["val_fp32"]["ppl"] for r in rs]))
        mean_t2048 = float(np.mean([r["eval"]["extrapolation"]["T2048"]["ppl"] for r in rs]))
        mean_t2048_tail = float(np.mean([r["eval"]["extrapolation"]["T2048"]["tail_1024_2048_ppl"] for r in rs]))
        mean_ood2g_nll = float(np.mean([r["eval"]["test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"] for r in rs]))
        mean_ood2g_w4 = float(np.mean([r["eval"]["test_w4_all"]["ood_2gram_slices"]["unseen_2g_nll"] for r in rs]))

        mq_info = None
        if arm in mqar_runs:
            mr = mqar_runs[arm]
            mq_info = {
                "ID_T256_acc_pct": round(float(np.mean([m["ID_T256"]["acc_pct"] for m in mr])), 2),
                "OOD2x_T512_acc_pct": round(float(np.mean([m["OOD2x_T512"]["acc_pct"] for m in mr])), 2),
                "OOD4x_T1024_acc_pct": round(float(np.mean([m["OOD4x_T1024"]["acc_pct"] for m in mr])), 2),
                "OOD4x_T1024_deranged_pct": round(float(np.mean([m["OOD4x_T1024"]["key_deranged_old_pct"] for m in mr])), 2),
                "per_seed_4x": [m["OOD4x_T1024"]["acc_pct"] for m in mr],
            }

        mtp_info = None
        if r42["eval"]["soft_mtp_probe"] is not None:
            p42 = r42["eval"]["soft_mtp_probe"]
            p43 = r43["eval"]["soft_mtp_probe"]
            mtp_info = {
                "spec_verifier_accept_2nd_pct": round(0.5 * (p42["spec_verifier_accept_2nd_pct"] + p43["spec_verifier_accept_2nd_pct"]), 2),
                "expected_greedy_tokens_per_step": round(0.5 * (p42["expected_greedy_tokens_per_step"] + p43["expected_greedy_tokens_per_step"]), 4),
                "gt_prefix_verifier_agree_pct": round(0.5 * (p42["gt_prefix_verifier_agree_pct"] + p43["gt_prefix_verifier_agree_pct"]), 2),
                "oracle_t1_to_t2_gt_top1_pct": round(0.5 * (p42["oracle_t1_to_t2_gt_top1_pct"] + p43["oracle_t1_to_t2_gt_top1_pct"]), 2),
                "per_seed_spec_accept_pct": [p42["spec_verifier_accept_2nd_pct"], p43["spec_verifier_accept_2nd_pct"]],
            }

        cpu_info = None
        if r42["cpu_decode_bench"] is not None:
            cb = r42["cpu_decode_bench"]
            c1_8k = float(cb["cpu_b1_1t"]["T8192"]["median_ms_per_tok"])
            c4_8k = float(cb["cpu_b1_4t"]["T8192"]["median_ms_per_tok"])
            cpu_info = {
                "cpu_1t_T512_ms": cb["cpu_b1_1t"]["T512"]["median_ms_per_tok"],
                "cpu_1t_T2048_ms": cb["cpu_b1_1t"]["T2048"]["median_ms_per_tok"],
                "cpu_1t_T4096_ms": cb["cpu_b1_1t"]["T4096"]["median_ms_per_tok"],
                "cpu_1t_T8192_ms": c1_8k,
                "cpu_1t_T8192_ratio": round(c1_8k / base_cpu_1t_8k, 4),
                "cpu_4t_T512_ms": cb["cpu_b1_4t"]["T512"]["median_ms_per_tok"],
                "cpu_4t_T2048_ms": cb["cpu_b1_4t"]["T2048"]["median_ms_per_tok"],
                "cpu_4t_T4096_ms": cb["cpu_b1_4t"]["T4096"]["median_ms_per_tok"],
                "cpu_4t_T8192_ms": c4_8k,
                "cpu_4t_T8192_ratio": round(c4_8k / base_cpu_4t_8k, 4),
            }

        arms_agg[arm] = {
            "active_params": int(r42["active_params"]),
            "total_params": int(r42["total_params"]),
            "vocab_params": int(r42["vocab_params"]),
            "kv8k_fp16_bytes": int(r42["kv8k_fp16_bytes"]),
            "kv8k_ratio_vs_base": round(float(r42["kv8k_fp16_bytes"]) / float(base_kv8k), 6),
            "mean_train_sec": round(mean_sec, 1),
            "step_time_ratio_vs_base": round(mean_sec / base_train_sec, 4),
            "val_fp32_ppl": round(mean_val, 3),
            "test_fp32_ppl": round(mean_fp32, 3),
            "test_fp32_per_seed": [r42["eval"]["test_fp32"]["ppl"], r43["eval"]["test_fp32"]["ppl"]],
            "test_w4_all_ppl": round(mean_w4, 3),
            "test_w4_per_seed": [r42["eval"]["test_w4_all"]["ppl"], r43["eval"]["test_w4_all"]["ppl"]],
            "w4_ppl_gap": round(mean_w4 - mean_fp32, 3),
            "t2048_ppl": round(mean_t2048, 3),
            "t2048_tail_1024_2048_ppl": round(mean_t2048_tail, 3),
            "ood_unseen_2g_nll_fp32": round(mean_ood2g_nll, 5),
            "ood_unseen_2g_nll_w4": round(mean_ood2g_w4, 5),
            "mqar": mq_info,
            "soft_mtp_probe": mtp_info,
            "cpu_decode_s42": cpu_info,
        }

        if arm != "6m_base_champ_g6":
            c_fp32_42 = np.asarray(r42["eval"]["test_fp32"]["chunk_nlls"], dtype=np.float64)
            c_fp32_43 = np.asarray(r43["eval"]["test_fp32"]["chunk_nlls"], dtype=np.float64)
            c_w4_42 = np.asarray(r42["eval"]["test_w4_all"]["chunk_nlls"], dtype=np.float64)
            c_w4_43 = np.asarray(r43["eval"]["test_w4_all"]["chunk_nlls"], dtype=np.float64)

            bootstraps[arm] = {
                "fp32_pooled": paired_chunk_bootstrap_ppl(base_fp32_pool, 0.5 * (c_fp32_42 + c_fp32_43), 10000, 2026),
                "w4_pooled": paired_chunk_bootstrap_ppl(base_w4_pool, 0.5 * (c_w4_42 + c_w4_43), 10000, 2026),
                "fp32_s42": paired_chunk_bootstrap_ppl(base_fp32_c42, c_fp32_42, 10000, 2026),
                "fp32_s43": paired_chunk_bootstrap_ppl(base_fp32_c43, c_fp32_43, 10000, 2026),
                "w4_s42": paired_chunk_bootstrap_ppl(base_w4_c42, c_w4_42, 10000, 2026),
                "w4_s43": paired_chunk_bootstrap_ppl(base_w4_c43, c_w4_43, 10000, 2026),
            }

    # Evaluate exact pre-registered promotion bars!
    def _both_seeds_improve_pct(arm_k: str, thresh_pct: float) -> bool:
        b = bootstraps[arm_k]
        return bool(
            b["fp32_pooled"]["rel_ppl_delta_pct"] <= thresh_pct
            and b["w4_pooled"]["rel_ppl_delta_pct"] <= thresh_pct
            and b["fp32_pooled"]["p_two_sided"] < 0.05
            and b["w4_pooled"]["p_two_sided"] < 0.05
            and b["fp32_s42"]["rel_ppl_delta_pct"] < 0.0
            and b["fp32_s43"]["rel_ppl_delta_pct"] < 0.0
            and b["w4_s42"]["rel_ppl_delta_pct"] < 0.0
            and b["w4_s43"]["rel_ppl_delta_pct"] < 0.0
        )

    h1_normuon = _both_seeds_improve_pct("6m_normuon", -0.5) and arms_agg["6m_normuon"]["step_time_ratio_vs_base"] <= 1.05
    h1_polar = _both_seeds_improve_pct("6m_polar_normuon", -0.5) and arms_agg["6m_polar_normuon"]["step_time_ratio_vs_base"] <= 1.05

    h2a_canon = (
        _both_seeds_improve_pct("6m_canon_abcd", -1.5)
        and arms_agg["6m_canon_abcd"]["t2048_ppl"] < base_t2048
        and arms_agg["6m_canon_abcd"]["mqar"]["OOD4x_T1024_acc_pct"] >= 98.0
        and arms_agg["6m_canon_abcd"]["cpu_decode_s42"]["cpu_4t_T8192_ratio"] <= 1.05
    )

    h2b_sat = (
        _both_seeds_improve_pct("6m_satformer", -0.8)
        and arms_agg["6m_satformer"]["kv8k_fp16_bytes"] == base_kv8k
    )

    sv_kv_red_pct = 100.0 * (base_kv8k - arms_agg["6m_svformer_kv"]["kv8k_fp16_bytes"]) / float(base_kv8k)
    h2b_sv = (
        bootstraps["6m_svformer_kv"]["fp32_pooled"]["rel_ppl_delta_pct"] <= 0.5
        and bootstraps["6m_svformer_kv"]["w4_pooled"]["rel_ppl_delta_pct"] <= 0.5
        and arms_agg["6m_svformer_kv"]["mqar"]["OOD4x_T1024_acc_pct"] >= 95.0
        and sv_kv_red_pct >= 25.0
    )

    h2c_mtp = (
        _both_seeds_improve_pct("6m_soft_mtp", 0.0)
        and arms_agg["6m_soft_mtp"]["soft_mtp_probe"]["spec_verifier_accept_2nd_pct"] >= 35.0
        and arms_agg["6m_soft_mtp"]["vocab_params"] == arms_agg["6m_base_champ_g6"]["vocab_params"]
    )

    summary = {
        "gate": "6M",
        "arms_2seed_mean": arms_agg,
        "paired_chunk_bootstraps_10k_seed2026": bootstraps,
        "hypotheses": {
            "H6M.1_normuon": {"pass": bool(h1_normuon), "verdict": "PROMOTE" if h1_normuon else "DROP"},
            "H6M.1_polar_normuon": {"pass": bool(h1_polar), "verdict": "PROMOTE" if h1_polar else "DROP"},
            "H6M.2a_canon_abcd": {"pass": bool(h2a_canon), "verdict": "PROMOTE" if h2a_canon else "DROP"},
            "H6M.2b_satformer": {"pass": bool(h2b_sat), "verdict": "PROMOTE" if h2b_sat else "DROP"},
            "H6M.2b_svformer_kv": {
                "pass": bool(h2b_sv),
                "kv8k_reduction_pct": round(sv_kv_red_pct, 2),
                "verdict": "PROMOTE" if h2b_sv else "DROP",
            },
            "H6M.2c_soft_mtp": {"pass": bool(h2c_mtp), "verdict": "PROMOTE" if h2c_mtp else "DROP"},
        },
    }
    dump_json_strict(OUT_DIR / "summary_6m.json", summary)
    print(f"=== Saved Gate 6M Summary -> {OUT_DIR / 'summary_6m.json'} ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 — Gate 6M Runner")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("data", "mqar", "track1", "track2", "arm", "summary", "all"),
    )
    parser.add_argument("--arm", type=str, default=None, help="Single arm name when --stage arm")
    parser.add_argument("--seeds", type=str, default="42,43")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    device = setup_cuda_guardrail(0.78)
    print(f"=== Phase 6 Gate 6M Runner | stage={args.stage} | device={device} ===", flush=True)

    if args.stage == "summary":
        build_summary_6m()
        return

    manifest = prepare_fwedu_6m(overwrite=False)
    if args.stage == "data":
        return

    if args.stage in ("mqar", "all"):
        print("\n--- Gate 6M MQAR Q=4/16 Probe (5 Arms x 2 Seeds) ---", flush=True)
        for arm in MQAR_ARMS:
            for s in seeds:
                run_mqar_6m_arm_seed(arm, s, device, steps=2000, batch_size=64, overwrite=args.overwrite)

    if args.stage in ("track1", "all"):
        print("\n--- Track 6M.1: Optimizer Arms (40.96M FineWeb-Edu tok x 2 Seeds) ---", flush=True)
        for arm in ARM_ORDER_TRACK1:
            for s in seeds:
                train_fwedu_6m_arm(arm, s, manifest, device, steps=2500, overwrite=args.overwrite)

    if args.stage in ("track2", "all"):
        print("\n--- Track 6M.2: Architecture & Objective Arms (40.96M FineWeb-Edu tok x 2 Seeds) ---", flush=True)
        for arm in ARM_ORDER_TRACK2:
            for s in seeds:
                train_fwedu_6m_arm(arm, s, manifest, device, steps=2500, overwrite=args.overwrite)

    if args.stage == "arm":
        assert args.arm in ARM_ORDER_ALL, f"Unknown arm: {args.arm}"
        for s in seeds:
            train_fwedu_6m_arm(args.arm, s, manifest, device, steps=2500, overwrite=args.overwrite)

    if args.stage == "all":
        build_summary_6m()


if __name__ == "__main__":
    main()
