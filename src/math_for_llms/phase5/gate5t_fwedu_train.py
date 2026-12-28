"""Phase 5 — Gate 5T Track 5T.1 Part A: Stream Leak-Free `FineWeb-Edu` (`40.96M` tok)
& Train Frozen `28.65M` `5t_fwedu_champ_g6` (`s42`, `2,500` steps) on M4 Pro MPS.

Reproduces Gate 5S's `5s_fwedu_champ_g6` (`test_ppl ≈ 30.00`) with zero doc overlap AND zero
overlap with BOTH Gate `5P/5R/5S` held-out eval entities/templates AND Gate `5T` disjoint val
entities/templates, saving a compact FP16+INT8 checkpoint for Track 5T.1 `K=4` FWEM and CPU audit
(deleted cleanly post-audit!).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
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
from math_for_llms.phase5.gate5s_fwedu_train import (
    _doc_split,
    _norm_words_7gram,
    _sample_doc_7grams,
    eval_fwedu_split_and_ood,
)
from math_for_llms.phase5.gate5t_configs import get_gate5t_configs
from math_for_llms.phase5.gate5t_prose_data import (
    VAL_FIRST_NAMES_5T,
    VAL_LAST_NAMES_5T,
    VAL_QUERY_5T,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5t"
TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu_data"
TMP_CKPT_DIR = OUT_DIR / "tmp_5t1_ckpt"


def _build_5t_prose_blocklist() -> tuple[list[str], list[str]]:
    """All 400 eval + 100 val entity names and eval/val query template stems."""
    full_names = [f"{fn} {ln}".lower() for fn in EVAL_FIRST_NAMES for ln in EVAL_LAST_NAMES]
    full_names += [f"{fn} {ln}".lower() for fn in VAL_FIRST_NAMES_5T for ln in VAL_LAST_NAMES_5T]
    q_stems: list[str] = []
    for cat_d in QUERY_TEMPLATES.values():
        for tpl in cat_d["eval"]:
            q_stems.extend(p.strip().lower() for p in tpl.split("{ent}") if len(p.strip()) >= 14)
    for lst in VAL_QUERY_5T.values():
        for tpl in lst:
            q_stems.extend(p.strip().lower() for p in tpl.split("{ent}") if len(p.strip()) >= 14)
    return full_names, q_stems


def prepare_fwedu_corpus_5t(
    target_train_tokens: int = 41000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_data_manifest_5t.json"
    tr_path = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_path = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_path = TMP_FWEDU_DIR / "fwedu_test.bin"
    if manifest_path.exists() and tr_path.exists() and va_path.exists() and te_path.exists() and not overwrite:
        print(f"[Reuse existing Gate 5T FineWeb-Edu stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Phase 5 — Gate 5T Track 5T.1 Part A: Streaming Leak-Free FineWeb-Edu (41M tok) ===", flush=True)
    t0 = time.perf_counter()
    TMP_FWEDU_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    assert tok.get_vocab_size() == 8192
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    block_names, block_stems = _build_5t_prose_blocklist()
    block_name_re = re.compile("|".join(re.escape(nm) for nm in block_names))

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    seen_doc_hashes: set[str] = set()
    val_test_hashes: set[str] = set()
    val_test_7grams: set[str] = set()
    train_hashes: set[str] = set()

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

        low = txt.lower()
        if block_name_re.search(low) is not None or any(qs in low for qs in block_stems):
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
                f"| val={va_toks:,} | test={te_toks:,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    doc_hash_overlap = len(train_hashes & val_test_hashes)
    assert doc_hash_overlap == 0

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
    assert len(tr_all) >= 40960000

    tr_all.tofile(str(tr_path))
    va_all.tofile(str(va_path))
    te_all.tofile(str(te_path))

    manifest = {
        "step": "5T.1_fwedu_stream",
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "tokenizer": "data/wikitext103_8k/tokenizer.json (vocab=8192)",
        "wall_sec": round(time.perf_counter() - t0, 1),
        "scanned_docs": n_scanned,
        "dup_docs_dropped": n_dup,
        "prose_eval_and_val_overlap_dropped": n_prose_drop,
        "ngram7_overlap_dropped": n_7g_drop + retro_7g_drops,
        "doc_hash_overlap_verified": doc_hash_overlap,
        "train_docs": tr_docs - retro_7g_drops,
        "val_docs": va_docs,
        "test_docs": te_docs,
        "train_tokens": int(len(tr_all)),
        "val_tokens": int(len(va_all)),
        "test_tokens": int(len(te_all)),
        "tmp_files": {
            "train_bin": str(tr_path),
            "val_bin": str(va_path),
            "test_bin": str(te_path),
        },
    }
    dump_json_strict(manifest_path, manifest)
    print(
        f"=== FineWeb-Edu Stream COMPLETE ({manifest['wall_sec']:.1f}s) | train={len(tr_all):,} "
        f"val={len(va_all):,} test={len(te_all):,} | 0 doc & 0 eval/val prose overlap ===",
        flush=True,
    )
    return manifest


def train_fwedu_backbone_5t(
    seed: int = 42,
    steps: int = 2500,
    micro_bs: int = 16,
    grad_accum: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_json = OUT_DIR / f"5t_fwedu_champ_g6_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"5t_fwedu_champ_g6_s{seed}_fp16.pt"
    if out_json.exists() and ckpt_path.exists() and not overwrite:
        print(f"[Reuse existing 5t_fwedu_champ_g6] {ckpt_path}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    manifest = prepare_fwedu_corpus_5t(overwrite=False)

    cfg = get_gate5t_configs()["5t_fwedu_champ_g6"]
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    test_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)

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
        f"\n[Track 5T.1 Backbone: 5t_fwedu_champ_g6 s{seed}] act={model.active_param_count()/1e6:.2f}M "
        f"tot={model.param_count()/1e6:.2f}M | st={steps} x B={eff_bs} x T={cfg.seq_len} = {total_toks/1e6:.2f}M tok on {device}",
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
                f"  [5t_fwedu_champ_g6] step {step:4d}/{steps} | loss={avg_l:.4f} | val_ppl={ev_v['ppl']:.3f} "
                f"| {step * eff_bs * cfg.seq_len / dt / 1e3:.1f}k tok/s ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    ev_val = eval_fwedu_split_and_ood(model, val_arr, cfg.seq_len, batch_size=8, device=device, quant_override="none")
    ev_test = eval_fwedu_split_and_ood(model, test_arr, cfg.seq_len, batch_size=8, device=device, quant_override="none")
    ev_test_w4 = eval_fwedu_split_and_ood(model, test_arr, cfg.seq_len, batch_size=8, device=device, quant_override="w4a8_all")
    ver = verify_causality_and_decode_parity_3f(model, device, seq_len=128)

    TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_meta = export_compact_rescorer_5m(
        model, ckpt_path, extra_meta={"arm": "5t_fwedu_champ_g6", "seed": seed, "fwedu_test_ppl": ev_test["ppl"]}
    )

    rec = {
        "arm": "5t_fwedu_champ_g6",
        "seed": seed,
        "steps": steps,
        "total_tokens": total_toks,
        "train_sec": train_sec,
        "tok_per_s": round(total_toks / max(1.0, train_sec), 1),
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "deployed_w4_ram4_mib": round(float(dep["total_w4_ram4_mib"]), 3),
        "fwedu_val_fp32": ev_val,
        "fwedu_test_fp32": ev_test,
        "fwedu_test_w4_all": ev_test_w4,
        "causality_and_decode_parity": ver,
        "history": history,
        "tmp_ckpt": ckpt_meta,
    }
    dump_json_strict(out_json, rec)
    print(
        f"=== 5t_fwedu_champ_g6 DONE ({train_sec:.1f}s) | val_ppl={ev_val['ppl']:.3f} | "
        f"test_ppl={ev_test['ppl']:.3f} (Gate 5S ref: 29.998) | W4_ppl={ev_test_w4['ppl']:.3f} ===",
        flush=True,
    )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


if __name__ == "__main__":
    train_fwedu_backbone_5t(seed=42, steps=2500, overwrite=False)
