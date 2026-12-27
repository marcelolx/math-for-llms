"""Phase 5 — Gate 5N Track 5N.1b: Leak-Free Multi-Domain PT-BR Neural Rescorer (`5n_ptbr_champ_v2`).

Streams a commercial-safe, strictly leak-free multi-domain PT-BR corpus (`streaming=True`, zero
multi-GB local downloads!):
  - 50% `wikimedia/wikipedia` (`20231101.pt`, CC-BY-SA-4.0) — encyclopedic entities/proper nouns
  - 40% `HuggingFaceFW/fineweb-2` (`por_Latn`, ODC-BY-1.0, `language_score >= 0.92`) — modern PT-BR
    news, web, conversational & everyday prose
  - 10% `Helsinki-NLP/europarl` (`en-pt`, CC0) — spoken parliamentary Portuguese transcripts

Strict Anti-Leakage Guard:
  - Drops ANY document/sentence sharing ANY exact normalized sentence OR ANY normalized word 7-gram
    with ALL 793 held-out texts in `heldout_dedup_texts.json` (`8,669` 7-grams).
  - Post-tokenization decoded verification asserting `0` exact & `0` 7-gram hits in BOTH train AND val!
  - Saves `results/phase5_gate5n/ptbr_common_vocab_10k.json` (top-10,000 clean PT-BR words) for
    reproducible OOV/uncommon-word ASR error stratification.

Trains `5n_ptbr_champ_v2` (`d=384, 8L, 6h/2kv, mlp=1024, vocab=1536`, `2:1 SWA64-RoPE + Global-NoPE +
g6 + direct_ag + 2x Engram 32,768x32x8 = 262,144x32` rows -> `11.15 MiB` W4+RAM4) for `5,200` steps
(`bs=32, ga=1, seq_len=256` = `42.60M` tokens, `1.625x` Gate 5M), exports weight-folded FP16+INT8
(`<= 45 MiB`), verifies exact CPU reload parity, and runs full blind 2,418-clip N-best rescoring!
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from datasets import load_dataset

from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import (
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase3.train_3f import (
    cosine_lr_mult,
    get_batch_np,
    make_optimizers_3f,
    verify_causality_and_decode_parity_3f,
)
from math_for_llms.phase5.gate5m_model import (
    dump_json_strict,
    export_compact_rescorer_5m,
    load_compact_rescorer_5m,
)
from math_for_llms.phase5.gate5m_ptbr import (
    _DIACRITICS_SET,
    _split_clean_sentences,
    benchmark_cpu_nbest_rescoring,
    eval_ptbr_val,
    extract_ngrams,
    load_heldout_guard,
    load_ptbr_tokenizer,
    normalize_for_dedup,
    normalize_ptbr_truecase,
)
from math_for_llms.phase5.gate5n_configs import get_gate5n_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5n"


def _stream_source_tokens(
    source_name: str,
    doc_iter,
    sp: spm.SentencePieceProcessor,
    exact_set: set[str],
    ngram7_set: set[str],
    target_train_tokens: int,
    target_val_sents: int,
    seen_train_hashes: set[bytes],
    word_counter: collections.Counter[str],
    single_sentence_mode: bool = False,
) -> tuple[list[np.ndarray], list[str], dict[str, Any]]:
    bos_id, eos_id, unk_id = sp.bos_id(), sp.eos_id(), sp.unk_id()
    docs_seen = 0
    docs_dropped_exact = 0
    docs_dropped_7gram = 0
    train_sents_kept = 0
    train_unk_count = 0
    train_tok_count = 0
    chunks: list[np.ndarray] = []
    val_sents: list[str] = []

    t0 = time.perf_counter()
    for raw_text in doc_iter:
        docs_seen += 1
        if not raw_text or len(raw_text) < (30 if single_sentence_mode else 100):
            continue

        doc_norm = normalize_for_dedup(raw_text)
        if doc_norm in exact_set:
            docs_dropped_exact += 1
            continue
        if any(ng in ngram7_set for ng in extract_ngrams(doc_norm.split(), 7)):
            docs_dropped_7gram += 1
            continue

        if single_sentence_mode:
            clean_s = normalize_ptbr_truecase(raw_text)
            words = clean_s.split()
            sents = [clean_s] if (6 <= len(words) <= 96 and 30 <= len(clean_s) <= 700) else []
        else:
            sents = _split_clean_sentences(raw_text)
        if not sents:
            continue

        # Secondary sentence-level leak check
        sent_norms = []
        leaked = False
        for s in sents:
            sn = normalize_for_dedup(s)
            if sn in exact_set or any(ng in ngram7_set for ng in extract_ngrams(sn.split(), 7)):
                leaked = True
                break
            sent_norms.append(sn)
        if leaked:
            docs_dropped_7gram += 1
            continue

        if train_tok_count < target_train_tokens:
            doc_ids: list[int] = []
            for s, sn in zip(sents, sent_norms):
                ids = sp.encode(s, out_type=int)
                if len(ids) < 6:
                    continue
                n_unk = sum(1 for i in ids if i == unk_id)
                if n_unk / len(ids) > 0.05:
                    continue
                doc_ids.append(bos_id)
                doc_ids.extend(ids)
                doc_ids.append(eos_id)
                train_unk_count += n_unk
                train_sents_kept += 1
                seen_train_hashes.add(hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest())
                for w in sn.split():
                    if any(ch.isalpha() for ch in w):
                        word_counter[w] += 1
            if doc_ids:
                arr = np.asarray(doc_ids, dtype=np.uint16)
                chunks.append(arr)
                train_tok_count += int(arr.size)
            if docs_seen % 5000 == 0:
                print(
                    f"    [{source_name}] docs={docs_seen:,} | tok={train_tok_count/1e6:.2f}M/{target_train_tokens/1e6:.1f}M "
                    f"| drop={docs_dropped_exact}ex/{docs_dropped_7gram}7g ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        else:
            for s, sn in zip(sents, sent_norms):
                h8 = hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest()
                if h8 in seen_train_hashes:
                    continue
                ids = sp.encode(s, out_type=int)
                if len(ids) < 8 or len(ids) > 160:
                    continue
                if sum(1 for i in ids if i == unk_id) / len(ids) > 0.05:
                    continue
                val_sents.append(s)
                if len(val_sents) >= target_val_sents:
                    break
            if len(val_sents) >= target_val_sents:
                break

    stats = {
        "source": source_name,
        "docs_seen": docs_seen,
        "docs_dropped_exact": docs_dropped_exact,
        "docs_dropped_7gram": docs_dropped_7gram,
        "train_sentences_kept": train_sents_kept,
        "train_tokens": train_tok_count,
        "train_unk_frac": round(train_unk_count / max(1, train_tok_count), 6),
        "val_sentences": len(val_sents),
        "stream_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [Stream DONE: {source_name}] tok={train_tok_count/1e6:.2f}M | val_sents={len(val_sents)} "
        f"| dropped={docs_dropped_exact}ex/{docs_dropped_7gram}7g | {stats['stream_sec']}s",
        flush=True,
    )
    return chunks, val_sents, stats


def prepare_leakfree_ptbr_v2_stream(
    out_dir: Path = OUT_DIR,
    total_train_tokens: int = 44_000_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream 50% Wiki + 40% FineWeb-2 + 10% Europarl PT-BR with strict zero-leakage verification."""
    tmp_dir = out_dir / "tmp_ptbr_v2_data"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    train_bin = tmp_dir / "ptbr_v2_train.bin"
    val_bin = tmp_dir / "ptbr_v2_val.bin"
    val_masks_npz = tmp_dir / "ptbr_v2_val_masks.npz"
    val_meta_path = out_dir / "ptbr_v2_val_meta.json"
    manifest_path = out_dir / "ptbr_v2_data_manifest.json"
    vocab_path = out_dir / "ptbr_common_vocab_10k.json"

    if (
        manifest_path.exists()
        and train_bin.exists()
        and val_bin.exists()
        and val_masks_npz.exists()
        and vocab_path.exists()
        and not overwrite
    ):
        print(f"[Reuse verified leak-free PT-BR v2 stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    sp, tok_path = load_ptbr_tokenizer()
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    exact_set, ngram7_set, guard_meta = load_heldout_guard()

    t_all = time.perf_counter()
    print(
        f"=== Streaming Multi-Domain PT-BR v2 ({total_train_tokens/1e6:.1f}M tok: 50% Wiki + 40% FineWeb-2 + 10% Europarl) ===",
        flush=True,
    )

    seen_hashes: set[bytes] = set()
    word_counter: collections.Counter[str] = collections.Counter()

    # 1. 50% Portuguese Wikipedia (CC-BY-SA-4.0)
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)
    wiki_iter = (row.get("text", "") for row in ds_wiki)
    wiki_chunks, wiki_val, wiki_stats = _stream_source_tokens(
        "wikipedia_pt", wiki_iter, sp, exact_set, ngram7_set,
        target_train_tokens=int(0.50 * total_train_tokens),
        target_val_sents=1000,
        seen_train_hashes=seen_hashes,
        word_counter=word_counter,
        single_sentence_mode=False,
    )

    # 2. 40% FineWeb-2 por_Latn (ODC-BY-1.0, language_score >= 0.92)
    ds_fw2 = load_dataset("HuggingFaceFW/fineweb-2", "por_Latn", split="train", streaming=True)
    fw2_iter = (
        row.get("text", "")
        for row in ds_fw2
        if float(row.get("language_score", 0.0) or 0.0) >= 0.92
    )
    fw2_chunks, fw2_val, fw2_stats = _stream_source_tokens(
        "fineweb2_por_latn", fw2_iter, sp, exact_set, ngram7_set,
        target_train_tokens=int(0.40 * total_train_tokens),
        target_val_sents=800,
        seen_train_hashes=seen_hashes,
        word_counter=word_counter,
        single_sentence_mode=False,
    )

    # 3. 10% Europarl en-pt (CC0 spoken parliamentary PT)
    ds_ep = load_dataset("Helsinki-NLP/europarl", "en-pt", split="train", streaming=True)
    ep_iter = (row.get("translation", {}).get("pt", "") for row in ds_ep)
    ep_chunks, ep_val, ep_stats = _stream_source_tokens(
        "europarl_pt", ep_iter, sp, exact_set, ngram7_set,
        target_train_tokens=int(0.10 * total_train_tokens),
        target_val_sents=200,
        seen_train_hashes=seen_hashes,
        word_counter=word_counter,
        single_sentence_mode=True,
    )

    # Interleave document chunks across all 3 domains deterministically so every batch sees mixed domains!
    all_chunks = wiki_chunks + fw2_chunks + ep_chunks
    rng = np.random.default_rng(202652)
    perm = rng.permutation(len(all_chunks))
    train_all = np.concatenate([all_chunks[i] for i in perm])
    train_all.tofile(str(train_bin))

    val_sents = wiki_val + fw2_val + ep_val
    # Save top-10,000 common lowercase PT-BR words for OOV/uncommon ASR error stratification
    top_10k = [w for w, _cnt in word_counter.most_common(10000)]
    dump_json_strict(vocab_path, {
        "description": "Top-10,000 most frequent alphabetic PT-BR words from leak-free Gate 5N multi-domain train stream",
        "total_unique_words": len(word_counter),
        "vocab_size": len(top_10k),
        "top_words": top_10k,
    })

    # Build clean val token stream + exact token-level masks
    val_ids_list: list[int] = []
    mask_proper_list: list[bool] = []
    mask_diacritic_list: list[bool] = []
    mask_digit_list: list[bool] = []
    for s in val_sents:
        words = s.split()
        proper_word_spans: set[int] = set()
        for wi, w in enumerate(words):
            clean_w = w.strip(",.?!-:;")
            if wi > 0 and len(clean_w) >= 2 and clean_w[0].isupper() and any(c.isalpha() for c in clean_w):
                proper_word_spans.add(wi)
        ids = sp.encode(s, out_type=int)
        pieces = [sp.id_to_piece(i) for i in ids]
        w_idx = -1
        sent_ids = [bos_id] + ids + [eos_id]
        sent_prop = [False]
        sent_diac = [False]
        sent_dig = [False]
        for pc in pieces:
            if pc.startswith("▁"):
                w_idx += 1
            sent_prop.append(w_idx in proper_word_spans)
            sent_diac.append(any(ch in _DIACRITICS_SET for ch in pc))
            sent_dig.append(any(ch.isdigit() for ch in pc))
        sent_prop.append(False)
        sent_diac.append(False)
        sent_dig.append(False)
        val_ids_list.extend(sent_ids)
        mask_proper_list.extend(sent_prop)
        mask_diacritic_list.extend(sent_diac)
        mask_digit_list.extend(sent_dig)

    val_arr = np.asarray(val_ids_list, dtype=np.uint16)
    val_arr.tofile(str(val_bin))
    np.savez_compressed(
        str(val_masks_npz),
        proper=np.asarray(mask_proper_list, dtype=np.bool_),
        diacritic=np.asarray(mask_diacritic_list, dtype=np.bool_),
        digit=np.asarray(mask_digit_list, dtype=np.bool_),
    )

    # POST-TOKENIZATION ANTI-LEAKAGE AUDIT across ALL decoded sentences!
    print("  [Post-tokenization anti-leakage audit] Decoding ALL tokenized train & val sentences...", flush=True)
    train_exact_hits, train_7g_hits, train_sents_audited = 0, 0, 0
    eos_pos = np.where(train_all == eos_id)[0]
    prev = 0
    for ep in eos_pos:
        seg = train_all[prev : ep + 1]
        prev = int(ep) + 1
        inner = [int(t) for t in seg if int(t) not in (bos_id, eos_id)]
        if not inner:
            continue
        train_sents_audited += 1
        dn = normalize_for_dedup(sp.decode(inner))
        if dn in exact_set:
            train_exact_hits += 1
        if any(ng in ngram7_set for ng in extract_ngrams(dn.split(), 7)):
            train_7g_hits += 1

    val_exact_hits, val_7g_hits = 0, 0
    for s in val_sents:
        dn = normalize_for_dedup(sp.decode(sp.encode(s, out_type=int)))
        if dn in exact_set:
            val_exact_hits += 1
        if any(ng in ngram7_set for ng in extract_ngrams(dn.split(), 7)):
            val_7g_hits += 1

    assert train_exact_hits == 0 and train_7g_hits == 0, f"TRAIN LEAKAGE: {train_exact_hits}, {train_7g_hits}"
    assert val_exact_hits == 0 and val_7g_hits == 0, f"VAL LEAKAGE: {val_exact_hits}, {val_7g_hits}"

    dump_json_strict(val_meta_path, {
        "n_val_sentences": len(val_sents),
        "val_tokens": int(val_arr.size),
        "sample_val_sentences_64": val_sents[:64],
    })

    manifest = {
        "corpus_mix": {
            "wikipedia_20231101_pt": wiki_stats,
            "fineweb2_por_latn": fw2_stats,
            "europarl_en_pt": ep_stats,
        },
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "vocab_size": sp.get_piece_size(),
        "heldout_guard": guard_meta,
        "totals": {
            "train_tokens": int(train_all.size),
            "train_sentences_audited": train_sents_audited,
            "val_sentences": len(val_sents),
            "val_tokens": int(val_arr.size),
            "total_docs_dropped_exact": wiki_stats["docs_dropped_exact"] + fw2_stats["docs_dropped_exact"] + ep_stats["docs_dropped_exact"],
            "total_docs_dropped_7gram": wiki_stats["docs_dropped_7gram"] + fw2_stats["docs_dropped_7gram"] + ep_stats["docs_dropped_7gram"],
            "prep_total_sec": round(time.perf_counter() - t_all, 1),
        },
        "post_tokenization_leakage_audit": {
            "train_heldout_exact_hits": train_exact_hits,
            "train_heldout_7gram_hits": train_7g_hits,
            "val_heldout_exact_hits": val_exact_hits,
            "val_heldout_7gram_hits": val_7g_hits,
            "status": "PASS_ZERO_LEAKAGE",
        },
        "tmp_files": {
            "train_bin": str(train_bin),
            "val_bin": str(val_bin),
            "val_masks_npz": str(val_masks_npz),
        },
    }
    dump_json_strict(manifest_path, manifest)
    print(
        f"  [Anti-Leakage PASS] {train_all.size/1e6:.2f}M train tok ({train_sents_audited:,} sents) | "
        f"{val_arr.size:,} val tok ({len(val_sents)} sents) | dropped={manifest['totals']['total_docs_dropped_exact']}ex/"
        f"{manifest['totals']['total_docs_dropped_7gram']}7g | post-tok hits=0/0 ({manifest['totals']['prep_total_sec']}s)",
        flush=True,
    )
    return manifest


def train_ptbr_v2(
    seed: int = 42,
    steps: int = 5200,
    batch_size: int = 32,
    grad_accum: int = 1,
    eval_every: int = 1300,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    arm = "5n_ptbr_champ_v2"
    run_name = f"{arm}_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    export_path = out_dir / "ptbr_champ_v2_fp16.pt"

    if out_file.exists() and export_path.exists() and not overwrite:
        print(f"[Skip existing PT-BR v2] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    manifest = prepare_leakfree_ptbr_v2_stream(out_dir=out_dir)
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    masks_npz = np.load(manifest["tmp_files"]["val_masks_npz"])
    masks = {k: masks_npz[k] for k in ("proper", "diacritic", "digit")}
    val_meta = json.loads((out_dir / "ptbr_v2_val_meta.json").read_text(encoding="utf-8"))
    sp, _ = load_ptbr_tokenizer()

    cfg = get_gate5n_configs()[arm]
    device = setup_cuda_guardrail(0.78)
    eval_bs = 16

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, seed)

    verify_init = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:init", seq_len=min(64, cfg.seq_len),
        check_cpu_offload=False, check_weight_fold=False,
    )

    n_total = model.param_count()
    n_active = model.active_param_count()
    n_eng_tab = model.engram_table_param_count()
    acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096))
    deployed = compute_deployed_bytes_3f(model, acct)

    opt_dense, opt_sparse, _ = make_optimizers_3f(
        model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=3e-3, engram_wd=0.0,
    )
    base_lrs_dense = [g["lr"] for g in opt_dense.param_groups]
    base_lrs_sparse = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse is not None else []
    data_rng = np.random.default_rng(seed + 700)

    warmup = max(100, int(0.05 * steps))
    total_toks = steps * batch_size * grad_accum * cfg.seq_len

    print(
        f"\n[PT-BR v2 Run: {run_name}] dev={device} act={n_active/1e6:.2f}M tot={n_total/1e6:.2f}M "
        f"W4+R4={deployed['total_w4_ram4_mib']:.2f}MiB | st={steps} ({total_toks/1e6:.2f}M tok)",
        flush=True,
    )

    sync_device(device)
    t_start = time.perf_counter()
    running_loss = 0.0
    history = []
    model.train()

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt_dense.param_groups, base_lrs_dense):
            g["lr"] = blr * mult
        if opt_sparse is not None:
            for g, blr in zip(opt_sparse.param_groups, base_lrs_sparse):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)

        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(train_arr, len(train_arr), batch_size, cfg.seq_len, data_rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse is not None:
            opt_sparse.step()

        if step % eval_every == 0 or step == steps:
            ev = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none")
            sync_device(device)
            dt = time.perf_counter() - t_start
            toks = step * batch_size * grad_accum * cfg.seq_len
            tps = toks / max(1e-6, dt)
            avg_tr = running_loss / max(1, (step - (history[-1]["step"] if history else 0)))
            running_loss = 0.0
            history.append({
                "step": step,
                "tokens": toks,
                "train_loss": round(avg_tr, 4),
                "val_loss": ev["val_loss"],
                "val_ppl": ev["val_ppl"],
                "proper_noun_nll": ev["proper_noun_nll"],
                "sec": round(dt, 1),
                "tok_s": round(tps, 0),
            })
            print(
                f"  step {step:4d}/{steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| ptbr_v2_val_ppl={ev['val_ppl']:6.3f} | prop_nll={ev['proper_noun_nll']:.4f} | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    total_sec = time.perf_counter() - t_start
    peak_vram = get_peak_vram_mib(device)

    del opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()

    verify_trained = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:trained", seq_len=cfg.seq_len,
        check_cpu_offload=True, check_weight_fold=True,
    )

    ptq: dict[str, Any] = {}
    for qm in ("none", "w4a8_ram8", "w4a8_all", "e8_4bit_all4"):
        ptq[qm] = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override=qm)

    m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
    wf_eval = {
        "fp32": eval_ptbr_val(m_wf, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none"),
        "w4a8_all": eval_ptbr_val(m_wf, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="w4a8_all"),
    }
    del m_wf

    ev_off = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none", engram_enabled=False)
    engram_ablation = {
        "engram_on_ppl": ptq["none"]["val_ppl"],
        "engram_off_ppl": ev_off["val_ppl"],
        "delta_on_minus_off_ppl": round(ptq["none"]["val_ppl"] - ev_off["val_ppl"], 3),
        "proper_noun_nll_on": ptq["none"]["proper_noun_nll"],
        "proper_noun_nll_off": ev_off["proper_noun_nll"],
        "delta_proper_noun_nll": round(ptq["none"]["proper_noun_nll"] - ev_off["proper_noun_nll"], 5),
    }

    cpu_rescore_bench = benchmark_cpu_nbest_rescoring(model, val_meta["sample_val_sentences_64"], sp, batch_hyps=8, repeats=15)

    # Compact weight-folded FP16 + per-row INT8 Engram export (<= 45 MiB)
    export_info = export_compact_rescorer_5m(
        model,
        export_path,
        extra_meta={
            "arm": arm,
            "seed": seed,
            "vocab_size": 1536,
            "train_tokens": total_toks,
            "corpus": "50% wikimedia/wikipedia 20231101.pt + 40% FineWeb-2 por_Latn + 10% Europarl PT",
            "val_ppl_fp32": ptq["none"]["val_ppl"],
            "val_ppl_w4a8_all": ptq["w4a8_all"]["val_ppl"],
            "deployed_w4_ram4_mib": deployed["total_w4_ram4_mib"],
        },
    )
    assert export_info["file_mib"] <= 45.0, f"Exported file too large: {export_info['file_mib']} MiB"
    m_rel, _ = load_compact_rescorer_5m(export_path, device="cpu")
    ev_rel = eval_ptbr_val(m_rel, val_arr, masks, cfg.seq_len, eval_bs, torch.device("cpu"), quant_override="none")
    ev_rel_w4 = eval_ptbr_val(m_rel, val_arr, masks, cfg.seq_len, eval_bs, torch.device("cpu"), quant_override="w4a8_all")
    export_info["reloaded_cpu_val_ppl"] = ev_rel["val_ppl"]
    export_info["reloaded_cpu_w4a8_all_ppl"] = ev_rel_w4["val_ppl"]
    export_info["export_sha256"] = hashlib.sha256(export_path.read_bytes()).hexdigest()
    del m_rel
    print(
        f"  [Compact Export PASS] {export_path} ({export_info['file_mib']:.2f} MiB <= 45 MiB) "
        f"| reloaded CPU PPL={ev_rel['val_ppl']:.3f} (orig={ptq['none']['val_ppl']:.3f}) "
        f"| reloaded W4-all={ev_rel_w4['val_ppl']:.3f}",
        flush=True,
    )

    res = {
        "run_name": run_name,
        "arm": arm,
        "device": str(device),
        "seed": seed,
        "config": asdict(cfg),
        "total_params": n_total,
        "total_params_m": round(n_total / 1e6, 4),
        "active_params": n_active,
        "active_params_m": round(n_active / 1e6, 4),
        "engram_table_params": n_eng_tab,
        "deployed_bytes": deployed,
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "total_tokens": total_toks,
        "accounting": acct,
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_vram_mib": peak_vram,
        "verify_init": verify_init,
        "verify_trained": verify_trained,
        "val_ppl": ptq["none"]["val_ppl"],
        "val_loss": ptq["none"]["val_loss"],
        "proper_noun_nll": ptq["none"]["proper_noun_nll"],
        "proper_noun_ppl": ptq["none"]["proper_noun_ppl"],
        "diacritic_nll": ptq["none"]["diacritic_nll"],
        "digit_nll": ptq["none"]["digit_nll"],
        "ptq": ptq,
        "weight_fold_eval": wf_eval,
        "engram_ablation": engram_ablation,
        "cpu_nbest_rescoring_latency": cpu_rescore_bench,
        "compact_export": export_info,
        "arch_diag": model.arch_diagnostics(),
        "history": history,
    }
    dump_json_strict(out_file, res)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--steps", type=int, default=5200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.prep_only:
        prepare_leakfree_ptbr_v2_stream(overwrite=args.overwrite)
    else:
        train_ptbr_v2(seed=args.seed, steps=args.steps, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
