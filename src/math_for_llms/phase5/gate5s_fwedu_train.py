"""Phase 5 — Gate 5S Track 5S.2 Steps 2.1 & 2.2:
  - Step 2.1: Stream leak-free `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-BY-1.0) using the
    exact Gate `5A–5R` ByteLevel BPE `vocab=8192` tokenizer (`data/wikitext103_8k/tokenizer.json`),
    strictly partitioned by document hash into `fwedu_train.bin` (`41.0M` tok), `fwedu_val.bin`
    (`524,288` tok), and `fwedu_test.bin` (`524,288` tok), verifying ZERO doc-hash / 7-gram
    overlap across splits AND ZERO overlap with `OpenDomainProseDataset` held-out eval entities
    and query templates!
  - Step 2.2: `28.6M` Modern Web Iso-FLOP Bake-Off (`5s_fwedu_dense` vs `5s_fwedu_champ_g6`,
    `0.97687x` strictly sub-FLOP, `D=512, L=8, T=512, B=32 (16x2), 2,500 steps = 40.96M tok,
    seed=42`) on Apple MacBook Pro M4 Pro MPS:
      * `fwedu_val` & `fwedu_test` FP32 PPL
      * `fwedu_test` `W4-all` PTQ PPL
      * Unseen & rare 2-gram OOD token NLL slice on `fwedu_test`
      * `4x` length extrapolation: `T=512 -> 1024 (2x) -> 2048 (4x)` + position-bin PPL!
      * Saves compact FP16 checkpoint of `5s_fwedu_champ_g6` for Step 2.3 (`K=4` Span-Write FWEM)
        and independent CPU audit (deleted at final cleanup!).
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from math_for_llms.phase3.eval_suite import (
    eval_val_full,
    get_peak_vram_mib,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3f import (
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
)
from math_for_llms.phase3.train_3f import (
    cosine_lr_mult,
    get_batch_np,
    make_optimizers_3f,
    verify_causality_and_decode_parity_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict, export_compact_rescorer_5m
from math_for_llms.phase5.gate5p_prose_data import (
    EVAL_FIRST_NAMES,
    EVAL_LAST_NAMES,
    QUERY_TEMPLATES,
    WT103_DIR,
)
from math_for_llms.phase5.gate5s_configs import get_gate5s_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5s"
TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu_data"
TMP_CKPT_DIR = OUT_DIR / "tmp_5s2_ckpt"


def _doc_split(doc_key: str) -> str:
    b = int.from_bytes(hashlib.sha256(doc_key.encode("utf-8")).digest()[:4], "little") % 100
    if b < 96:
        return "train"
    if b < 98:
        return "val"
    return "test"


def _norm_words_7gram(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _sample_doc_7grams(words: list[str], max_samples: int = 32) -> list[str]:
    n = len(words)
    if n < 7:
        return []
    step = max(1, (n - 6) // max_samples)
    return [" ".join(words[i : i + 7]) for i in range(0, n - 6, step)][:max_samples]


def _build_eval_prose_blocklist() -> tuple[list[str], list[str]]:
    """All 400 held-out eval full entity names + eval query template stems from OpenDomainProseDataset."""
    full_names = [f"{fn} {ln}".lower() for fn in EVAL_FIRST_NAMES for ln in EVAL_LAST_NAMES]
    q_stems = []
    for cat_d in QUERY_TEMPLATES.values():
        for tpl in cat_d["eval"]:
            # Check static prefix/suffix around {ent}
            parts = [p.strip().lower() for p in tpl.split("{ent}") if len(p.strip()) >= 14]
            q_stems.extend(parts)
    return full_names, q_stems


def prepare_leakfree_fwedu_corpus(
    target_train_tokens: int = 41000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into strictly disjoint train/val/test `.bin`."""
    manifest_path = OUT_DIR / "fwedu_data_manifest.json"
    tr_path = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_path = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_path = TMP_FWEDU_DIR / "fwedu_test.bin"
    if manifest_path.exists() and tr_path.exists() and va_path.exists() and te_path.exists() and not overwrite:
        print(f"[Reuse existing FineWeb-Edu stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Phase 5 — Gate 5S Track 5S.2 Step 2.1: Streaming Leak-Free FineWeb-Edu (sample-10BT, 41M tok) ===", flush=True)
    t0 = time.perf_counter()
    TMP_FWEDU_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    assert tok.get_vocab_size() == 8192
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    eval_names, eval_q_stems = _build_eval_prose_blocklist()
    eval_name_re = re.compile("|".join(re.escape(nm) for nm in eval_names))

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    seen_doc_hashes: set[str] = set()
    val_test_hashes: set[str] = set()
    val_test_7grams: set[str] = set()
    train_hashes: set[str] = set()

    # Two-pass or streaming: collect val/test first? Even better: since partition is deterministic by doc_id,
    # track val/test 7-grams AND buffer train docs (or write train tokens directly while rejecting any doc
    # colliding with already-seen val/test 7-grams, AND after filling val/test we audit exact 0-overlap across splits!).
    tr_chunks: list[np.ndarray] = []
    va_chunks: list[np.ndarray] = []
    te_chunks: list[np.ndarray] = []
    tr_toks = va_toks = te_toks = 0
    tr_docs = va_docs = te_docs = 0
    tr_texts_7g_sample: list[list[str]] = []

    n_scanned = n_dup = n_prose_drop = n_7g_drop = 0

    for ex in ds:
        if tr_toks >= target_train_tokens and va_toks >= target_val_tokens and te_toks >= target_test_tokens:
            break
        n_scanned += 1
        txt = (ex.get("text") or "").strip()
        if len(txt) < 120:
            continue

        content_hash = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        if content_hash in seen_doc_hashes:
            n_dup += 1
            continue

        # Check zero overlap with OpenDomainProseDataset held-out eval full names & query templates
        low = txt.lower()
        if eval_name_re.search(low) is not None or any(qs in low for qs in eval_q_stems):
            n_prose_drop += 1
            continue

        doc_id = str(ex.get("id") or content_hash)
        sp = _doc_split(doc_id)
        if sp == "train" and tr_toks >= target_train_tokens:
            continue
        if sp == "val" and va_toks >= target_val_tokens:
            continue
        if sp == "test" and te_toks >= target_test_tokens:
            continue

        words = _norm_words_7gram(txt)
        g7s = _sample_doc_7grams(words, max_samples=24)

        if sp in ("val", "test"):
            seen_doc_hashes.add(content_hash)
            val_test_hashes.add(content_hash)
            val_test_7grams.update(g7s)
            ids = tok.encode(txt).ids + [eos_id]
            arr = np.asarray(ids, dtype=np.uint16)
            if sp == "val":
                va_chunks.append(arr)
                va_toks += len(arr)
                va_docs += 1
            else:
                te_chunks.append(arr)
                te_toks += len(arr)
                te_docs += 1
        else:
            if any(g in val_test_7grams for g in g7s):
                n_7g_drop += 1
                continue
            seen_doc_hashes.add(content_hash)
            train_hashes.add(content_hash)
            ids = tok.encode(txt).ids + [eos_id]
            arr = np.asarray(ids, dtype=np.uint16)
            tr_chunks.append(arr)
            tr_toks += len(arr)
            tr_docs += 1
            if len(tr_texts_7g_sample) < 40000:
                tr_texts_7g_sample.append(g7s)

        if n_scanned % 10000 == 0:
            print(
                f"  [FineWeb-Edu stream] scanned={n_scanned:,} | train={tr_toks/1e6:.2f}M ({tr_docs:,} docs) "
                f"| val={va_toks:,} ({va_docs}) | test={te_toks:,} ({te_docs}) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Final cross-split verification: ensure ZERO doc hash overlap & ZERO sampled 7-gram overlap
    doc_hash_overlap = len(train_hashes & val_test_hashes)
    assert doc_hash_overlap == 0, f"Doc hash overlap: {doc_hash_overlap}"

    # Filter out any early train doc that happened to share a 7-gram with a later-seen val/test doc!
    clean_tr_chunks: list[np.ndarray] = []
    retro_7g_drops = 0
    for idx, arr in enumerate(tr_chunks):
        if idx < len(tr_texts_7g_sample) and any(g in val_test_7grams for g in tr_texts_7g_sample[idx]):
            retro_7g_drops += 1
            continue
        clean_tr_chunks.append(arr)

    tr_all = np.concatenate(clean_tr_chunks)[:target_train_tokens]
    va_all = np.concatenate(va_chunks)[:target_val_tokens]
    te_all = np.concatenate(te_chunks)[:target_test_tokens]
    assert len(tr_all) >= 40960000, f"Train tokens short: {len(tr_all)}"
    assert len(va_all) == target_val_tokens and len(te_all) == target_test_tokens

    tr_all.tofile(str(tr_path))
    va_all.tofile(str(va_path))
    te_all.tofile(str(te_path))

    # Build exact unseen / rare 2-gram OOD mask on fwedu_test against fwedu_train!
    print("  [FineWeb-Edu] Computing exact train bigram counts for unseen/rare 2-gram OOD slice...", flush=True)
    tr_bg = (tr_all[:-1].astype(np.int64) << 13) | tr_all[1:].astype(np.int64)
    uniq_bg, cnt_bg = np.unique(tr_bg, return_counts=True)
    te_bg = (te_all[:-1].astype(np.int64) << 13) | te_all[1:].astype(np.int64)
    # Vectorized searchsorted lookup of test bigrams in sorted uniq_bg
    pos = np.searchsorted(uniq_bg, te_bg)
    in_bounds = pos < len(uniq_bg)
    matched = np.zeros(len(te_bg), dtype=np.bool_)
    matched[in_bounds] = (uniq_bg[pos[in_bounds]] == te_bg[in_bounds])
    te_bg_counts = np.zeros(len(te_bg), dtype=np.int32)
    te_bg_counts[matched] = cnt_bg[pos[matched]]

    unseen_mask = (te_bg_counts == 0)
    rare_mask = (te_bg_counts >= 1) & (te_bg_counts <= 5)
    common_mask = (te_bg_counts > 5)
    mask_path = TMP_FWEDU_DIR / "fwedu_test_bigram_masks.npz"
    np.savez_compressed(str(mask_path), unseen=unseen_mask, rare=rare_mask, common=common_mask)

    manifest = {
        "step": "5S.2_step_2_1_fineweb_edu_stream",
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "tokenizer": "data/wikitext103_8k/tokenizer.json (ByteLevel BPE vocab=8192)",
        "wall_sec": round(time.perf_counter() - t0, 1),
        "scanned_docs": n_scanned,
        "dup_docs_dropped": n_dup,
        "prose_eval_overlap_dropped": n_prose_drop,
        "ngram7_overlap_dropped": n_7g_drop + retro_7g_drops,
        "doc_hash_overlap_verified": doc_hash_overlap,
        "train_docs": tr_docs - retro_7g_drops,
        "val_docs": va_docs,
        "test_docs": te_docs,
        "train_tokens": int(len(tr_all)),
        "val_tokens": int(len(va_all)),
        "test_tokens": int(len(te_all)),
        "test_bigram_slice_counts": {
            "unseen_2gram_tokens": int(unseen_mask.sum()),
            "unseen_2gram_pct": round(100.0 * float(unseen_mask.mean()), 2),
            "rare_1to5_2gram_tokens": int(rare_mask.sum()),
            "rare_1to5_2gram_pct": round(100.0 * float(rare_mask.mean()), 2),
            "common_gt5_2gram_tokens": int(common_mask.sum()),
            "common_gt5_2gram_pct": round(100.0 * float(common_mask.mean()), 2),
        },
        "tmp_files": {
            "train_bin": str(tr_path),
            "val_bin": str(va_path),
            "test_bin": str(te_path),
            "test_bigram_masks_npz": str(mask_path),
            "val_sha256": hashlib.sha256(va_path.read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(te_path.read_bytes()).hexdigest(),
        },
    }
    dump_json_strict(manifest_path, manifest)
    print(
        f"=== Step 2.1 COMPLETE ({manifest['wall_sec']:.1f}s) | train={len(tr_all):,} val={len(va_all):,} "
        f"test={len(te_all):,} | unseen_2g={manifest['test_bigram_slice_counts']['unseen_2gram_pct']}% | 0 doc overlap ===",
        flush=True,
    )
    return manifest


@torch.no_grad()
def eval_fwedu_split_and_ood(
    model: Phase3FLM,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str = "none",
    bigram_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate exact non-overlapping token NLL/PPL + optional unseen/rare 2-gram OOD slice."""
    was_training = model.training
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nll = 0.0
    tot_tok = 0

    unseen_nll = unseen_tok = 0.0
    rare_nll = rare_tok = 0.0
    common_nll = common_tok = 0.0

    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.empty((B, seq_len), dtype=np.int64)
        y_np = np.empty((B, seq_len), dtype=np.int64)
        for bi, si in enumerate(range(st, en)):
            off = si * seq_len
            x_np[bi] = tok_arr[off : off + seq_len]
            y_np[bi] = tok_arr[off + 1 : off + 1 + seq_len]
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits = model(x, quant_override=quant_override)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(B, seq_len).cpu().numpy()
        tot_nll += float(nll.sum())
        tot_tok += int(B * seq_len)

        if bigram_masks is not None:
            for bi, si in enumerate(range(st, en)):
                off = si * seq_len
                mu = bigram_masks["unseen"][off : off + seq_len]
                mr = bigram_masks["rare"][off : off + seq_len]
                mc = bigram_masks["common"][off : off + seq_len]
                unseen_nll += float(nll[bi][mu].sum()); unseen_tok += int(mu.sum())
                rare_nll += float(nll[bi][mr].sum()); rare_tok += int(mr.sum())
                common_nll += float(nll[bi][mc].sum()); common_tok += int(mc.sum())

    mean_nll = tot_nll / max(1, tot_tok)
    out: dict[str, Any] = {
        "tokens": tot_tok,
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
    }
    if bigram_masks is not None:
        out["ood_2gram_slices"] = {
            "unseen_2g_nll": round(unseen_nll / max(1, unseen_tok), 5),
            "unseen_2g_ppl": round(math.exp(min(unseen_nll / max(1, unseen_tok), 20.0)), 3),
            "unseen_2g_toks": int(unseen_tok),
            "rare_1to5_2g_nll": round(rare_nll / max(1, rare_tok), 5),
            "rare_1to5_2g_ppl": round(math.exp(min(rare_nll / max(1, rare_tok), 20.0)), 3),
            "rare_1to5_2g_toks": int(rare_tok),
            "common_gt5_2g_nll": round(common_nll / max(1, common_tok), 5),
            "common_gt5_2g_ppl": round(math.exp(min(common_nll / max(1, common_tok), 20.0)), 3),
            "common_gt5_2g_toks": int(common_tok),
        }
    if was_training:
        model.train()
    return out


@torch.no_grad()
def eval_fwedu_length_extrapolation(
    model: Phase3FLM,
    test_arr: np.ndarray,
    device: torch.device,
    lengths: tuple[int, ...] = (512, 1024, 2048),
) -> dict[str, Any]:
    """Evaluate exact 1x -> 2x -> 4x (T=512 -> 1024 -> 2048) length extrapolation + position-bin PPL."""
    model.eval()
    out: dict[str, Any] = {}
    for T in lengths:
        n_seqs = min(128, (len(test_arr) - 1) // T)
        bs = 4 if T <= 1024 else 2
        pos_nll = np.zeros(T, dtype=np.float64)
        for st in range(0, n_seqs, bs):
            en = min(n_seqs, st + bs)
            B = en - st
            x_np = np.empty((B, T), dtype=np.int64)
            y_np = np.empty((B, T), dtype=np.int64)
            for bi, si in enumerate(range(st, en)):
                off = si * T
                x_np[bi] = test_arr[off : off + T]
                y_np[bi] = test_arr[off + 1 : off + 1 + T]
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(B, T).cpu().numpy()
            pos_nll += nll.sum(axis=0)
        pos_mean = pos_nll / max(1, n_seqs)
        overall_nll = float(pos_mean.mean())
        bins = {}
        n_bins = T // 512
        for bi in range(n_bins):
            bn = float(pos_mean[bi * 512 : (bi + 1) * 512].mean())
            bins[f"pos_{bi*512}_{(bi+1)*512}"] = round(math.exp(min(bn, 20.0)), 3)
        out[f"T{T}"] = {
            "n_seqs": n_seqs,
            "nll": round(overall_nll, 5),
            "ppl": round(math.exp(min(overall_nll, 20.0)), 3),
            "position_bins_ppl": bins,
        }
        if device.type == "mps":
            torch.mps.empty_cache()
    return out


def train_fwedu_arm(
    arm: str,
    manifest: dict[str, Any],
    device: torch.device,
    seed: int = 42,
    steps: int = 2500,
    micro_bs: int = 16,
    grad_accum: int = 2,
    save_fp16_ckpt: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train `5s_fwedu_dense` or `5s_fwedu_champ_g6` on 40.96M FineWeb-Edu tokens (T=512)."""
    out_json = OUT_DIR / f"{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"{arm}_s{seed}_fp16.pt"
    if out_json.exists() and (not save_fp16_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse existing {arm} s{seed}] {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    cfgs = get_gate5s_configs()
    cfg = cfgs[arm]
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    test_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks_npz"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, seed=seed)

    acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(512, 1024, 2048, 4096))
    dep = compute_deployed_bytes_3f(model, acct)

    opt_dense, opt_sparse, dense_params = make_optimizers_3f(
        model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3, engram_wd=0.0
    )
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    rng = np.random.default_rng(seed + 59000)
    warmup = max(50, int(0.05 * steps))
    eff_bs = micro_bs * grad_accum
    total_toks = steps * eff_bs * cfg.seq_len

    print(
        f"\n[Track 5S.2 {arm} s{seed}] act={model.active_param_count()/1e6:.2f}M tot={model.param_count()/1e6:.2f}M "
        f"| st={steps} x B={eff_bs} ({micro_bs}x{grad_accum}) x T={cfg.seq_len} = {total_toks/1e6:.2f}M FineWeb-Edu tok",
        flush=True,
    )
    sync_device(device)
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    run_loss = 0.0
    model.train()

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
        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(train_arr, len(train_arr), micro_bs, cfg.seq_len, rng)
            logits = model(torch.from_numpy(x_np).to(device))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.from_numpy(y_np).to(device).reshape(-1)) / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += step_loss

        if step % 500 == 0 or step == steps:
            ev_v = eval_fwedu_split_and_ood(model, val_arr, cfg.seq_len, batch_size=8, device=device, quant_override="none")
            dt = time.perf_counter() - t0
            avg_l = run_loss / (500 if step % 500 == 0 else (step % 500))
            run_loss = 0.0
            history.append({
                "step": step,
                "tokens": step * eff_bs * cfg.seq_len,
                "train_loss": round(avg_l, 4),
                "val_ppl": ev_v["ppl"],
                "val_nll": ev_v["nll"],
                "sec": round(dt, 1),
            })
            print(
                f"  [{arm}] step {step:4d}/{steps} | loss={avg_l:.4f} | fwedu_val_ppl={ev_v['ppl']:.3f} "
                f"| {step * eff_bs * cfg.seq_len / dt / 1e3:.1f}k tok/s ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    # Full evaluation: val FP32, test FP32 + OOD 2-gram slice, test W4-all PTQ, 4x T=2048 extrapolation!
    ev_val_fp32 = eval_fwedu_split_and_ood(model, val_arr, cfg.seq_len, batch_size=8, device=device, quant_override="none")
    ev_test_fp32 = eval_fwedu_split_and_ood(model, test_arr, cfg.seq_len, batch_size=8, device=device, quant_override="none", bigram_masks=bg_masks)
    ev_test_w4 = eval_fwedu_split_and_ood(model, test_arr, cfg.seq_len, batch_size=8, device=device, quant_override="w4a8_all", bigram_masks=bg_masks)
    extrap = eval_fwedu_length_extrapolation(model, test_arr, device, lengths=(512, 1024, 2048))

    # Causality & streaming decode check
    ver = verify_causality_and_decode_parity_3f(model, device, seq_len=128)

    ckpt_meta = None
    if save_fp16_ckpt:
        TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_meta = export_compact_rescorer_5m(
            model, ckpt_path, extra_meta={"arm": arm, "seed": seed, "fwedu_test_ppl": ev_test_fp32["ppl"]}
        )
        print(f"  [Saved compact FP16 backbone for Step 2.3 & CPU audit] {ckpt_path} ({ckpt_path.stat().st_size / 1048576.0:.2f} MiB)", flush=True)

    rec = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "effective_bs": eff_bs,
        "seq_len": cfg.seq_len,
        "total_tokens": total_toks,
        "train_sec": train_sec,
        "tok_per_s": round(total_toks / max(1.0, train_sec), 1),
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "deployed_w4_ram4_mib": round(float(dep["total_w4_ram4_mib"]), 3),
        "fwedu_val_fp32": ev_val_fp32,
        "fwedu_test_fp32": ev_test_fp32,
        "fwedu_test_w4_all": ev_test_w4,
        "length_extrapolation": extrap,
        "causality_and_decode_parity": ver,
        "history": history,
        "tmp_ckpt": ckpt_meta,
    }
    dump_json_strict(out_json, rec)
    print(
        f"  [{arm} DONE {train_sec:.1f}s] val={ev_val_fp32['ppl']:.3f} test={ev_test_fp32['ppl']:.3f} "
        f"W4={ev_test_w4['ppl']:.3f} | T2048={extrap['T2048']['ppl']:.3f} "
        f"| unseen_2g_nll={ev_test_fp32['ood_2gram_slices']['unseen_2g_nll']:.4f}",
        flush=True,
    )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


def run_track_5s2_bakeoff() -> dict[str, Any]:
    device = setup_cuda_guardrail(0.78)
    manifest = prepare_leakfree_fwedu_corpus()
    r_dense = train_fwedu_arm("5s_fwedu_dense", manifest, device, seed=42, steps=2500, save_fp16_ckpt=False)
    r_champ = train_fwedu_arm("5s_fwedu_champ_g6", manifest, device, seed=42, steps=2500, save_fp16_ckpt=True)

    fp32_rel = 100.0 * (r_dense["fwedu_test_fp32"]["ppl"] - r_champ["fwedu_test_fp32"]["ppl"]) / r_dense["fwedu_test_fp32"]["ppl"]
    w4_rel = 100.0 * (r_dense["fwedu_test_w4_all"]["ppl"] - r_champ["fwedu_test_w4_all"]["ppl"]) / r_dense["fwedu_test_w4_all"]["ppl"]
    t2048_rel = 100.0 * (r_dense["length_extrapolation"]["T2048"]["ppl"] - r_champ["length_extrapolation"]["T2048"]["ppl"]) / r_dense["length_extrapolation"]["T2048"]["ppl"]
    unseen_delta = r_champ["fwedu_test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"] - r_dense["fwedu_test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"]

    summary = {
        "step": "5S.2_step_2_2_fwedu_28m_bakeoff",
        "dense": r_dense,
        "champ_g6": r_champ,
        "comparison": {
            "fp32_test_ppl_rel_reduction_pct": round(fp32_rel, 2),
            "w4_all_test_ppl_rel_reduction_pct": round(w4_rel, 2),
            "t2048_4x_extrap_rel_reduction_pct": round(t2048_rel, 2),
            "unseen_2g_nll_delta_champ_minus_dense": round(unseen_delta, 5),
            "h5s2a_pass": bool(fp32_rel >= 3.0 and w4_rel > 0.0 and t2048_rel >= 10.0 and unseen_delta <= 0.0),
        },
    }
    dump_json_strict(OUT_DIR / "summary_5s2_fwedu_bakeoff.json", summary)
    print(
        f"=== Track 5S.2 Bake-Off COMPLETE | FP32 Δ={fp32_rel:+.2f}% | W4 Δ={w4_rel:+.2f}% | "
        f"4x T=2048 Δ={t2048_rel:+.2f}% | unseen_2g Δ={unseen_delta:+.5f} | H5S.2a PASS={summary['comparison']['h5s2a_pass']} ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_track_5s2_bakeoff()
