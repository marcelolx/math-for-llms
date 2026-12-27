"""Phase 5 — Gate 5M Track 5M.2: Commercial-Safe PT-BR `3f_champion + g6` True-Case Neural Rescorer.

Builds a tiny, on-device, leak-free, commercial-safe PT-BR True-Case Neural LM (`vocab=1536` from
`marcelolx/bemtevi/v2/tokenizer/ptbr_truecase_1536.model`) trained on streamed `wikimedia/wikipedia`
(`20231101.pt`, CC-BY-SA-4.0, `streaming=True`, zero multi-GB local download!):
  1. Strict Anti-Leakage Guard against ALL 793 held-out texts in
     `https://raw.githubusercontent.com/marcelolx/bemtevi/main/phase4/heldout_dedup_texts.json`:
     - Drops ANY Wikipedia document that shares ANY exact normalized sentence OR ANY normalized
       word 7-gram with any of the 793 held-out texts!
     - Post-tokenization decoded verification asserting EXACTLY `0` held-out sentences and `0`
       held-out 7-grams in BOTH the training stream and the clean 2,000-sentence held-out PT-BR val split!
  2. Controlled sub-FLOP bake-off (`vocab=1536, seq_len=256, d=384, 8L, 6h/2kv, mlp=1024`,
     `3,200` steps = `26.21M` PT-BR tokens on M4 Pro MPS):
     - `5m_ptbr_dense`: Plain Full-RoPE dense baseline (`13.18M` active, `6.49 MiB` W4).
     - `5m_ptbr_champ_g6`: `3f_champion + g6` (`13.42M` active + `Engram L1-L2 16,384x32x8 = 131,072x32`
       total rows, `2.25 MiB` INT4 RAM -> `8.90 MiB` total W4+RAM4, `0.99587x` sub-FLOP MACs!).
  3. Evaluation on clean held-out PT-BR Wikipedia validation split (2,000 non-overlapping sentences):
     - FP32, `W4+RAM8`, `W4-all`, `wfW4`, `RS1-CQ4`, `E8-4bit`, `Engram-Off`
     - Targeted ASR error-bucket token NLL: **Proper-Noun / Mid-Sentence Capitalized Entity tokens**,
       **Diacritic tokens**, and **Digit/ITN tokens**!
     - Exact **CPU batch log-probability scoring latency (`ms / 8-hyp batch`)** for N-best ASR rescoring!
  4. Compact weight-folded FP16 + INT8-Engram export (`results/phase5_gate5m/ptbr_champ_g6_fp16.pt`,
     `<= 32 MiB`, gitignored) with exact CPU reload verification & `ptbr_rescorer_info.json` metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
import unicodedata
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from math_for_llms.phase3.eval_suite import (
    get_peak_vram_mib,
    setup_cuda_guardrail,
    sync_device,
)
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
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5m"
HELDOUT_URL = "https://raw.githubusercontent.com/marcelolx/bemtevi/main/phase4/heldout_dedup_texts.json"
TOKENIZER_REPO = "marcelolx/bemtevi"
TOKENIZER_FILE = "v2/tokenizer/ptbr_truecase_1536.model"

_NON_ALNUM_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ0-9])")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ALLOWED_TRUECASE_RE = re.compile(r"[^0-9A-Za-zÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇáàâãäéèêëíìîïóòôõöúùûüç\s,.\?!\-%;:]")
_DIACRITICS_SET = set("áàâãäéèêëíìîïóòôõöúùûüçÁÀÂÃÄÉÈÊËÍÌÎÏÓÒÔÕÖÚÙÛÜÇ")


def normalize_for_dedup(text: str) -> str:
    """Exact anti-leakage normalizer matching `heldout_dedup_texts.json` (NFC, lower, alnum+space only)."""
    s = unicodedata.normalize("NFC", text).lower()
    s = s.replace("_", " ")
    s = _NON_ALNUM_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def extract_ngrams(words: list[str], n: int = 7) -> list[str]:
    if len(words) < n:
        return []
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def normalize_ptbr_truecase(text: str) -> str:
    """Clean PT-BR true-case normalization preserving case, diacritics, digits, and supported punctuation."""
    s = unicodedata.normalize("NFC", text)
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = s.replace("“", "").replace("”", "").replace('"', "").replace("'", "").replace("’", "").replace("‘", "")
    s = s.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
    s = _ALLOWED_TRUECASE_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def load_heldout_guard() -> tuple[set[str], set[str], dict[str, Any]]:
    raw = urllib.request.urlopen(HELDOUT_URL, timeout=20).read()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    norms_raw = data["exact_norms"]
    exact_set: set[str] = set()
    ngram7_set: set[str] = set()
    for t in norms_raw:
        nt = normalize_for_dedup(t)
        assert nt == t, f"Dedup normalizer mismatch on heldout entry: {t!r} -> {nt!r}"
        exact_set.add(nt)
        words = nt.split()
        for ng in extract_ngrams(words, 7):
            ngram7_set.add(ng)
    meta = {
        "source_url": HELDOUT_URL,
        "sha256": sha,
        "heldout_exact_count": len(exact_set),
        "heldout_unique_7grams": len(ngram7_set),
    }
    return exact_set, ngram7_set, meta


def load_ptbr_tokenizer() -> tuple[spm.SentencePieceProcessor, Path]:
    tok_path = Path(hf_hub_download(TOKENIZER_REPO, TOKENIZER_FILE))
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    assert sp.get_piece_size() == 1536
    return sp, tok_path


def _split_clean_sentences(doc_text: str) -> list[str]:
    sents: list[str] = []
    for para in doc_text.split("\n"):
        para = para.strip()
        if len(para) < 35:
            continue
        # Skip Wikipedia boilerplate sections
        low = para.lower()
        if low in ("ver também", "referências", "ligações externas", "bibliografia", "notas", "notas e referências"):
            break
        clean_p = normalize_ptbr_truecase(para)
        if len(clean_p) < 35:
            continue
        for s in _SENT_SPLIT_RE.split(clean_p):
            s = s.strip()
            words = s.split()
            if 6 <= len(words) <= 96 and 30 <= len(s) <= 700:
                sents.append(s)
    return sents


def prepare_leakfree_ptbr_stream(
    out_dir: Path = OUT_DIR,
    target_train_tokens: int = 27_000_000,
    n_val_sentences: int = 2000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream CC-BY-SA-4.0 PT Wikipedia, strictly drop any doc matching ANY heldout sentence or 7-gram,
    and materialize compact temporary train memmap (~54 MB) + clean 2,000-sentence heldout val split!
    """
    tmp_dir = out_dir / "tmp_ptbr_data"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    train_bin = tmp_dir / "ptbr_train.bin"
    val_bin = tmp_dir / "ptbr_val.bin"
    val_meta_path = out_dir / "ptbr_val_meta.json"
    val_masks_npz = tmp_dir / "ptbr_val_masks.npz"
    manifest_path = out_dir / "ptbr_data_manifest.json"

    if manifest_path.exists() and train_bin.exists() and val_bin.exists() and val_masks_npz.exists() and not overwrite:
        print(f"[Reuse verified leak-free PT-BR stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    sp, tok_path = load_ptbr_tokenizer()
    bos_id, eos_id, unk_id = sp.bos_id(), sp.eos_id(), sp.unk_id()
    exact_set, ngram7_set, guard_meta = load_heldout_guard()

    print(
        f"=== Streaming PT Wikipedia (20231101.pt, CC-BY-SA-4.0) with Anti-Leakage Guard "
        f"({guard_meta['heldout_exact_count']} texts, {guard_meta['heldout_unique_7grams']} 7-grams) ===",
        flush=True,
    )
    ds = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)

    docs_seen = 0
    docs_dropped_exact = 0
    docs_dropped_7gram = 0
    docs_used_train = 0
    docs_used_val = 0
    train_sents_kept = 0
    val_sents: list[str] = []
    train_chunks: list[np.ndarray] = []
    train_tok_count = 0
    train_unk_count = 0
    seen_train_sent_hashes: set[bytes] = set()

    t0 = time.perf_counter()
    for row in ds:
        docs_seen += 1
        raw_text = row.get("text", "")
        if not raw_text or len(raw_text) < 120:
            continue

        # Document-level anti-leakage check (stricter than sentence-level!)
        doc_norm = normalize_for_dedup(raw_text)
        doc_words = doc_norm.split()
        if doc_norm in exact_set:
            docs_dropped_exact += 1
            continue
        doc_7gs = extract_ngrams(doc_words, 7)
        if any(ng in ngram7_set for ng in doc_7gs):
            docs_dropped_7gram += 1
            continue

        sents = _split_clean_sentences(raw_text)
        if not sents:
            continue

        # Secondary sentence-level exact & 7-gram check
        sent_leak = False
        sent_norms = []
        for s in sents:
            sn = normalize_for_dedup(s)
            if sn in exact_set or any(ng in ngram7_set for ng in extract_ngrams(sn.split(), 7)):
                sent_leak = True
                break
            sent_norms.append(sn)
        if sent_leak:
            docs_dropped_7gram += 1
            continue

        if train_tok_count < target_train_tokens:
            docs_used_train += 1
            doc_ids: list[int] = []
            for s, sn in zip(sents, sent_norms):
                ids = sp.encode(s, out_type=int)
                if len(ids) < 6:
                    continue
                # Skip sentences with excessive <unk> (>5%)
                n_unk = sum(1 for i in ids if i == unk_id)
                if n_unk / len(ids) > 0.05:
                    continue
                doc_ids.append(bos_id)
                doc_ids.extend(ids)
                doc_ids.append(eos_id)
                train_unk_count += n_unk
                train_sents_kept += 1
                seen_train_sent_hashes.add(hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest())
            if doc_ids:
                arr = np.asarray(doc_ids, dtype=np.uint16)
                train_chunks.append(arr)
                train_tok_count += int(arr.size)
            if docs_seen % 5000 == 0:
                print(
                    f"  streamed {docs_seen:,} docs | train_tok={train_tok_count/1e6:.2f}M "
                    f"| dropped={docs_dropped_exact} exact, {docs_dropped_7gram} 7g ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        else:
            # Separate held-out documents -> last 2,000 non-overlapping sentences!
            added_from_doc = False
            for s, sn in zip(sents, sent_norms):
                h8 = hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest()
                if h8 in seen_train_sent_hashes:
                    continue
                ids = sp.encode(s, out_type=int)
                if len(ids) < 8 or len(ids) > 160:
                    continue
                if sum(1 for i in ids if i == unk_id) / len(ids) > 0.05:
                    continue
                val_sents.append(s)
                added_from_doc = True
                if len(val_sents) >= n_val_sentences:
                    break
            if added_from_doc:
                docs_used_val += 1
            if len(val_sents) >= n_val_sentences:
                break

    assert train_tok_count >= target_train_tokens, f"Insufficient train tokens: {train_tok_count}"
    assert len(val_sents) == n_val_sentences, f"Expected {n_val_sentences} val sentences, got {len(val_sents)}"

    # Concatenate train tokens and save compact uint16 binary
    train_all = np.concatenate(train_chunks)
    train_all.tofile(str(train_bin))

    # Build clean val token stream + exact token-level masks (proper noun/entity, diacritic, digit)
    val_ids_list: list[int] = []
    mask_proper_list: list[bool] = []
    mask_diacritic_list: list[bool] = []
    mask_digit_list: list[bool] = []
    val_sent_token_lens: list[int] = []

    for s in val_sents:
        words = s.split()
        # Identify mid-sentence capitalized proper-noun/entity words (idx > 0 and word[0].isupper() and not all caps len=1)
        proper_word_spans: set[int] = set()
        for wi, w in enumerate(words):
            clean_w = w.strip(",.?!-:;")
            if wi > 0 and len(clean_w) >= 2 and clean_w[0].isupper() and any(c.isalpha() for c in clean_w):
                proper_word_spans.add(wi)

        # Tokenize word-aligned? No! Tokenize the EXACT sentence with SentencePiece so tokenization matches
        # inference 100%, then map each piece back to character offset via piece lengths!
        ids = sp.encode(s, out_type=int)
        pieces = [sp.id_to_piece(i) for i in ids]
        # Track word index by counting leading '▁' boundaries
        w_idx = -1
        sent_ids = [bos_id] + ids + [eos_id]
        sent_prop = [False]
        sent_diac = [False]
        sent_dig = [False]
        for pc in pieces:
            if pc.startswith("▁"):
                w_idx += 1
            is_prop = w_idx in proper_word_spans
            is_diac = any(ch in _DIACRITICS_SET for ch in pc)
            is_dig = any(ch.isdigit() for ch in pc)
            sent_prop.append(is_prop)
            sent_diac.append(is_diac)
            sent_dig.append(is_dig)
        sent_prop.append(False)
        sent_diac.append(False)
        sent_dig.append(False)

        val_ids_list.extend(sent_ids)
        mask_proper_list.extend(sent_prop)
        mask_diacritic_list.extend(sent_diac)
        mask_digit_list.extend(sent_dig)
        val_sent_token_lens.append(len(sent_ids))

    val_arr = np.asarray(val_ids_list, dtype=np.uint16)
    val_arr.tofile(str(val_bin))
    np.savez_compressed(
        str(val_masks_npz),
        proper=np.asarray(mask_proper_list, dtype=np.bool_),
        diacritic=np.asarray(mask_diacritic_list, dtype=np.bool_),
        digit=np.asarray(mask_digit_list, dtype=np.bool_),
    )

    # POST-TOKENIZATION ANTI-LEAKAGE AUDIT: decode tokenized train stream (all chunks) + val split
    # and assert EXACTLY 0 held-out exact sentences AND 0 held-out 7-grams!
    print("  [Post-tokenization anti-leakage audit] Decoding tokenized train & val streams...", flush=True)
    train_exact_hits = 0
    train_7g_hits = 0
    # Split train_all by EOS token to audit every decoded training sentence!
    eos_pos = np.where(train_all == eos_id)[0]
    prev = 0
    for ep in eos_pos:
        seg = train_all[prev : ep + 1]
        prev = int(ep) + 1
        # Strip BOS/EOS
        inner = [int(t) for t in seg if int(t) not in (bos_id, eos_id)]
        if not inner:
            continue
        dec = sp.decode(inner)
        dn = normalize_for_dedup(dec)
        if dn in exact_set:
            train_exact_hits += 1
        for ng in extract_ngrams(dn.split(), 7):
            if ng in ngram7_set:
                train_7g_hits += 1
                break

    val_exact_hits = 0
    val_7g_hits = 0
    for s in val_sents:
        dn = normalize_for_dedup(sp.decode(sp.encode(s, out_type=int)))
        if dn in exact_set:
            val_exact_hits += 1
        for ng in extract_ngrams(dn.split(), 7):
            if ng in ngram7_set:
                val_7g_hits += 1
                break

    assert train_exact_hits == 0 and train_7g_hits == 0, f"TRAIN LEAKAGE DETECTED: exact={train_exact_hits}, 7g={train_7g_hits}"
    assert val_exact_hits == 0 and val_7g_hits == 0, f"VAL LEAKAGE DETECTED: exact={val_exact_hits}, 7g={val_7g_hits}"

    # Save 64 representative clean PT-BR val sentences for reproducible CPU 8-hyp N-best batch latency test
    dump_json_strict(val_meta_path, {
        "n_val_sentences": len(val_sents),
        "val_tokens": int(val_arr.size),
        "sample_val_sentences_64": val_sents[:64],
    })

    manifest = {
        "dataset": "wikimedia/wikipedia (20231101.pt, streaming=True, CC-BY-SA-4.0)",
        "tokenizer": f"{TOKENIZER_REPO}/{TOKENIZER_FILE}",
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "vocab_size": sp.get_piece_size(),
        "special_ids": {"pad": sp.pad_id(), "unk": unk_id, "bos": bos_id, "eos": eos_id},
        "heldout_guard": guard_meta,
        "streaming_stats": {
            "docs_seen": docs_seen,
            "docs_dropped_exact": docs_dropped_exact,
            "docs_dropped_7gram": docs_dropped_7gram,
            "docs_used_train": docs_used_train,
            "docs_used_val": docs_used_val,
            "train_sentences_kept": train_sents_kept,
            "train_tokens": int(train_all.size),
            "train_unk_frac": round(train_unk_count / max(1, int(train_all.size)), 6),
            "val_sentences": len(val_sents),
            "val_tokens": int(val_arr.size),
            "val_proper_noun_frac": round(float(np.mean(mask_proper_list)), 4),
            "val_diacritic_frac": round(float(np.mean(mask_diacritic_list)), 4),
            "val_digit_frac": round(float(np.mean(mask_digit_list)), 4),
            "stream_prep_sec": round(time.perf_counter() - t0, 1),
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
        f"  [Anti-Leakage PASS] train={train_all.size/1e6:.2f}M tok ({train_sents_kept:,} sents) "
        f"| val={val_arr.size:,} tok ({len(val_sents)} sents) | dropped={docs_dropped_exact} exact, {docs_dropped_7gram} 7g "
        f"| post-tok hits=0/0 | unk={manifest['streaming_stats']['train_unk_frac']:.4%}",
        flush=True,
    )
    return manifest


@torch.no_grad()
def eval_ptbr_val(
    model: Phase3FLM,
    val_arr: np.ndarray,
    masks: dict[str, np.ndarray],
    seq_len: int,
    eval_bs: int,
    device: torch.device,
    quant_override: str = "none",
    engram_enabled: bool = True,
) -> dict[str, Any]:
    """Evaluate clean held-out PT-BR val PPL + targeted ASR bucket NLLs (proper nouns, diacritics, digits)."""
    was_training = model.training
    model.eval()
    n_batches = (len(val_arr) - 1) // (eval_bs * seq_len)
    n_tok = n_batches * eval_bs * seq_len

    nlls: list[np.ndarray] = []
    for b in range(n_batches):
        base = b * eval_bs * seq_len
        x_np = np.stack([val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(eval_bs)]).astype(np.int64)
        y_np = np.stack([val_arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(eval_bs)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits = model(x, quant_override=quant_override, engram_enabled=engram_enabled)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        nlls.append(ce.cpu().numpy().astype(np.float64))

    if was_training:
        model.train()

    all_nll = np.concatenate(nlls)
    assert all_nll.size == n_tok
    # Align masks to target positions `1 .. n_tok`!
    m_prop = masks["proper"][1 : 1 + n_tok]
    m_diac = masks["diacritic"][1 : 1 + n_tok]
    m_dig = masks["digit"][1 : 1 + n_tok]

    mean_nll = float(all_nll.mean())
    return {
        "val_tokens": int(n_tok),
        "val_loss": round(mean_nll, 5),
        "val_ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "proper_noun_nll": round(float(all_nll[m_prop].mean()), 5) if m_prop.any() else None,
        "proper_noun_ppl": round(math.exp(min(20.0, float(all_nll[m_prop].mean()))), 3) if m_prop.any() else None,
        "proper_noun_tokens": int(m_prop.sum()),
        "diacritic_nll": round(float(all_nll[m_diac].mean()), 5) if m_diac.any() else None,
        "diacritic_tokens": int(m_diac.sum()),
        "digit_nll": round(float(all_nll[m_dig].mean()), 5) if m_dig.any() else None,
        "digit_tokens": int(m_dig.sum()),
    }


@torch.no_grad()
def benchmark_cpu_nbest_rescoring(
    model: Phase3FLM,
    sample_sentences: list[str],
    sp: spm.SentencePieceProcessor,
    batch_hyps: int = 8,
    repeats: int = 15,
) -> dict[str, Any]:
    """Measure exact CPU batch log-probability scoring latency (`ms / 8-hyp batch`) for N-best ASR rescoring."""
    m = true_weight_fold_r1_3f(model.to("cpu").eval(), cast_bias_fp16=True).eval() if model.cfg.use_direct_ag else model.to("cpu").eval()
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()

    results = {}
    for label, target_len in [("8hyp_T32", 32), ("8hyp_T64", 64)]:
        # Build realistic 8-hypothesis batch padded to target_len
        rows = []
        lens = []
        for s in sample_sentences[:batch_hyps]:
            ids = [bos_id] + sp.encode(s, out_type=int)[: target_len - 2] + [eos_id]
            lens.append(len(ids))
            if len(ids) < target_len:
                ids = ids + [pad_id] * (target_len - len(ids))
            rows.append(ids)
        x_in = torch.tensor([r[:-1] for r in rows], dtype=torch.int64)
        y_tg = torch.tensor([r[1:] for r in rows], dtype=torch.int64)
        valid_mask = (y_tg != pad_id).float()

        def _score_batch() -> torch.Tensor:
            logits = m(x_in)
            logp = F.log_softmax(logits.float(), dim=-1)
            tok_lp = logp.gather(-1, y_tg.unsqueeze(-1)).squeeze(-1) * valid_mask
            return tok_lp.sum(dim=-1) / valid_mask.sum(dim=-1).clamp_min(1.0)

        # Warmup
        for _ in range(3):
            scores = _score_batch()
        times_ms = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            scores = _score_batch()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        results[label] = {
            "batch_hyps": batch_hyps,
            "seq_len": target_len,
            "repeats": repeats,
            "median_ms_per_8hyp_batch": round(float(statistics.median(times_ms)), 3),
            "min_ms": round(float(min(times_ms)), 3),
            "p90_ms": round(float(np.percentile(times_ms, 90)), 3),
            "sample_mean_logp": round(float(scores.mean().item()), 4),
        }
    return results


def train_ptbr_arm(
    arm: str,
    seed: int = 42,
    steps: int = 3200,
    batch_size: int = 16,
    grad_accum: int = 2,
    eval_every: int = 800,
    out_dir: Path = OUT_DIR,
    export_compact: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    run_name = f"{arm}_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    export_path = out_dir / "ptbr_champ_g6_fp16.pt"
    if out_file.exists() and (not export_compact or export_path.exists()) and not overwrite:
        print(f"[Skip existing PT-BR] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    manifest = prepare_leakfree_ptbr_stream(out_dir=out_dir)
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    masks_npz = np.load(manifest["tmp_files"]["val_masks_npz"])
    masks = {k: masks_npz[k] for k in ("proper", "diacritic", "digit")}
    val_meta = json.loads((out_dir / "ptbr_val_meta.json").read_text(encoding="utf-8"))
    sp, _ = load_ptbr_tokenizer()

    cfg = get_gate5m_configs()[arm]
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
    data_rng = np.random.default_rng(seed + 500)

    warmup = max(80, int(0.05 * steps))
    total_toks = steps * batch_size * grad_accum * cfg.seq_len

    print(
        f"\n[PT-BR Run: {run_name}] dev={device} act={n_active/1e6:.2f}M tot={n_total/1e6:.2f}M "
        f"W4+R4={deployed['total_w4_ram4_mib']:.2f}MiB | st={steps} ({total_toks/1e6:.2f}M tok) "
        f"| fwdMAC={acct['total_train_fwd_macs']/1e6:.2f}M",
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
                f"| ptbr_val_ppl={ev['val_ppl']:6.3f} | prop_nll={ev['proper_noun_nll']:.4f} | {tps:,.0f} tok/s ({dt:.1f}s)",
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

    # Full clean PT-BR val PTQ suite
    ptq_modes = ("none", "w4a8_ram8", "w4a8_all", "rs1_cq4_all4", "e8_4bit_all4") if cfg.use_engram else ("none", "w4a8", "rs1_cq4", "e8_4bit")
    ptq: dict[str, Any] = {}
    for qm in ptq_modes:
        ptq[qm] = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override=qm)
    if cfg.use_engram and "w4a8_ram8" in ptq:
        ptq["w4a8"] = ptq["w4a8_ram8"]

    # Weight-folded eval
    wf_eval: dict[str, Any] = {}
    if cfg.use_direct_ag:
        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
        wf_eval["fp32"] = eval_ptbr_val(m_wf, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none")
        wf_eval["w4a8_all"] = eval_ptbr_val(m_wf, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="w4a8_all")
        del m_wf

    # Engram-Off ablation
    engram_ablation: dict[str, Any] = {}
    if cfg.use_engram:
        ev_off = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none", engram_enabled=False)
        engram_ablation = {
            "engram_on_ppl": ptq["none"]["val_ppl"],
            "engram_off_ppl": ev_off["val_ppl"],
            "delta_on_minus_off_ppl": round(ptq["none"]["val_ppl"] - ev_off["val_ppl"], 3),
            "proper_noun_nll_on": ptq["none"]["proper_noun_nll"],
            "proper_noun_nll_off": ev_off["proper_noun_nll"],
            "delta_proper_noun_nll": round(ptq["none"]["proper_noun_nll"] - ev_off["proper_noun_nll"], 5),
        }

    # Exact CPU 8-hyp batch log-probability scoring latency
    cpu_rescore_bench = benchmark_cpu_nbest_rescoring(model, val_meta["sample_val_sentences_64"], sp, batch_hyps=8, repeats=15)
    print(
        f"  [CPU 8-hyp Rescoring Latency {run_name}] "
        f"T32={cpu_rescore_bench['8hyp_T32']['median_ms_per_8hyp_batch']:.2f}ms/batch | "
        f"T64={cpu_rescore_bench['8hyp_T64']['median_ms_per_8hyp_batch']:.2f}ms/batch",
        flush=True,
    )

    # Compact weight-folded FP16 + INT8-Engram export & CPU reload verification!
    export_info: dict[str, Any] = {}
    if export_compact:
        export_info = export_compact_rescorer_5m(
            model,
            export_path,
            extra_meta={
                "arm": arm,
                "seed": seed,
                "tokenizer": f"{TOKENIZER_REPO}/{TOKENIZER_FILE}",
                "vocab_size": 1536,
                "special_ids": manifest["special_ids"],
                "val_ppl_fp32": ptq["none"]["val_ppl"],
                "val_ppl_w4a8_all": ptq.get("w4a8_all", ptq["w4a8"])["val_ppl"],
                "deployed_w4_ram4_mib": deployed["total_w4_ram4_mib"],
            },
        )
        assert export_info["file_mib"] <= 32.0, f"Exported file too large: {export_info['file_mib']} MiB"
        # Verify reloaded model directly on CPU!
        m_rel, _ = load_compact_rescorer_5m(export_path, device="cpu")
        ev_rel = eval_ptbr_val(m_rel, val_arr, masks, cfg.seq_len, eval_bs, torch.device("cpu"), quant_override="none")
        ev_rel_w4 = eval_ptbr_val(m_rel, val_arr, masks, cfg.seq_len, eval_bs, torch.device("cpu"), quant_override="w4a8_all")
        export_info["reloaded_cpu_val_ppl"] = ev_rel["val_ppl"]
        export_info["reloaded_cpu_w4a8_all_ppl"] = ev_rel_w4["val_ppl"]
        export_info["export_sha256"] = hashlib.sha256(export_path.read_bytes()).hexdigest()
        del m_rel
        print(
            f"  [Compact Export PASS] {export_path} ({export_info['file_mib']:.2f} MiB <= 32 MiB) "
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

    if export_compact:
        dump_json_strict(out_dir / "ptbr_rescorer_info.json", {
            "artifact_path": str(export_path),
            "hf_uploaded": False,
            "hf_note": "No HF_TOKEN on Mac; saved gitignored at results/phase5_gate5m/ptbr_champ_g6_fp16.pt",
            "anti_leakage_audit": manifest["post_tokenization_leakage_audit"],
            "heldout_guard": manifest["heldout_guard"],
            "model_summary": {
                "arm": arm,
                "active_params_m": res["active_params_m"],
                "total_params_m": res["total_params_m"],
                "deployed_w4_ram4_mib": deployed["total_w4_ram4_mib"],
                "val_ppl_fp32": res["val_ppl"],
                "val_ppl_w4a8_all": ptq["w4a8_all"]["val_ppl"],
                "val_ppl_wf_w4a8_all": wf_eval["w4a8_all"]["val_ppl"],
                "proper_noun_nll": res["proper_noun_nll"],
                "engram_on_minus_off_ppl": engram_ablation["delta_on_minus_off_ppl"],
            },
            "cpu_nbest_rescoring_latency": cpu_rescore_bench,
            "compact_export": export_info,
        })

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["prepare", "dense", "champ", "all"])
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.stage in ("prepare", "all"):
        prepare_leakfree_ptbr_stream(overwrite=args.overwrite)
    if args.stage in ("dense", "all"):
        train_ptbr_arm("5m_ptbr_dense", seed=42, steps=args.steps, export_compact=False, overwrite=args.overwrite)
    if args.stage in ("champ", "all"):
        train_ptbr_arm("5m_ptbr_champ_g6", seed=42, steps=args.steps, export_compact=True, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
