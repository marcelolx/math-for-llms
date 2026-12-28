"""Phase 5 — Gate 5R Track 5R.1: Spoken-Domain `WiSE-FT` Adaptation of `5p_ptbr_15m_100mtok`
(`11.35 MiB` Zero-PyTorch ONNX `MatMulNBits` W4A8 + Pure-NumPy INT4 Engram Bundle).

Closes Gate 5Q's spoken-domain gap (`cv_test_spk`) at ZERO extra bytes or latency:
  1. Streams a strictly leak-free, commercial-safe Spoken/Conversational PT-BR corpus
     (`~14M` train tok + `1,500` val sents + `2M` general PT-BR calibration mix, `streaming=True`,
     ZERO audio downloads, `< 40 MB` on disk):
       - `85%` `HuggingFaceFW/fineweb-2` (`por_Latn`, ODC-BY-1.0) strictly filtered for short
         (`4–24` word), natural spoken/conversational Brazilian Portuguese utterances (pronouns,
         spoken verbs/contractions, dialogue/question/exclamation turns; rejecting URLs, HTML,
         Wikipedia/encyclopedic headers, boilerplate, and PT-PT orthographic markers).
       - `15%` `Helsinki-NLP/europarl` (`en-pt`, CC0) short spoken parliamentary turns (`4–24` words).
     - Enforces post-tokenization **`0` exact & `0` 7-gram held-out overlap** against ALL 793
       `heldout_dedup_texts.json`!
  2. Continued Pretraining + `WiSE-FT` Sweep (`lambda in {0.0, 0.25, 0.50, 0.75, 1.0}`) starting
     from `results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt` (`θ_v3`):
       - Arm A (`5r_spoken_ft`): `θ_ft` (1,500 st × `bs=32 × T=256` = `12.29M` spoken tokens,
         low cosine LR `Muon 0.005 / AdamW 6e-4 / SparseAdam 6e-4`).
       - Arm B (`5r_wise_ft`): `θ(λ) = (1 - λ)·θ_v3 + λ·θ_ft` (interpolating EVERY backbone +
         Engram parameter cleanly, ZERO extra bytes!).
       - Strictly selects `λ*` and rescoring weights `(w_neural, w_ilm, len_bonus)` on
         `val_clean + val_spk` ONLY (NEVER peeking at blind test splits!).
  3. Applies Gate `3G` zero-byte `rel_fkl` PTQ (`409.6k` unique leak-free train tokens, `0` extra
     bytes) to the winning `θ(λ*)` (and `θ(λ_pos*)` diagnostic if `λ* == 0.0`), exports to real
     zero-PyTorch ONNX `MatMulNBits` W4A8 + NumPy INT4 Engram (`<= 11.4 MiB`), verifies in a
     strictly zero-PyTorch subprocess (`assert 'torch' not in sys.modules`), and evaluates on all
     **2,418 blind clips** with **10,000-resample paired cluster bootstraps** vs `5p_ptbr_15m_100mtok`
     ONNX (`9.447%`).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from datasets import load_dataset

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FLM
from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np, make_optimizers_3f
from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5m_ptbr import (
    _DIACRITICS_SET,
    _split_clean_sentences,
    eval_ptbr_val,
    extract_ngrams,
    load_heldout_guard,
    load_ptbr_tokenizer,
    normalize_for_dedup,
    normalize_ptbr_truecase,
)
from math_for_llms.phase5.gate5n_nbest_metrics import (
    compute_v2_utterance_stats,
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
    eval_ptbr_val_with_overrides,
    score_bundle_with_rel_fkl,
)
from math_for_llms.phase5.gate5q_onnx_export import (
    SOURCE_V3_CKPT,
    export_phase3f_to_onnx_w4a8,
    run_zero_pytorch_subprocess_eval,
)
from math_for_llms.phase5.gate5r_configs import (
    SOURCE_V3_CKPT_SHA256,
    V3_ONNX_REF_WER_4MEAN_PCT,
)
from math_for_llms.phase5.models_5a import (
    forward_phase5a_with_weight_overrides,
    list_phase5a_quant_targets,
    run_rel_fkl_5a,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5r"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
GATE5Q_DIR = ROOT / "results" / "phase5_gate5q"
PREREG_PATH = ROOT / "phase5" / "gate5r_prereg.json"
WISE_BUNDLE_DIR = OUT_DIR / "onnx_rescorer_v3_wise"

# Spoken/conversational Brazilian Portuguese lexical cues (designed purely from PT-BR linguistics — NEVER blind test!)
_SPOKEN_PRONOUNS_AND_CUES = frozenset({
    "eu", "você", "vocês", "nós", "gente", "meu", "minha", "meus", "minhas",
    "seu", "sua", "seus", "suas", "nosso", "nossa", "te", "me", "comigo", "contigo",
    "estou", "tô", "está", "tá", "estava", "tava", "estão", "estamos",
    "vou", "vai", "vamos", "vão", "fui", "foi", "tenho", "tem", "tinha", "temos",
    "posso", "pode", "podemos", "quero", "quer", "queremos", "acho", "acha",
    "sei", "sabe", "sabemos", "preciso", "precisa", "precisamos",
    "faço", "faz", "fazer", "falar", "falei", "fala", "disse", "dizer", "digo",
    "olha", "olhar", "ver", "vi", "vejo", "ficar", "ficou", "fico", "gosto", "gosta",
    "adoro", "parece", "lembro", "penso", "acredito", "entendo", "entendi",
    "pra", "pro", "pras", "pros", "né", "aí", "então", "bom", "tipo", "pois",
    "claro", "obrigado", "obrigada", "desculpa", "oi", "olá", "valeu", "beleza",
    "cara", "pessoal", "galera", "aqui", "ali", "lá", "agora", "hoje", "ontem",
    "amanhã", "sempre", "nunca", "talvez", "realmente", "mesmo", "também", "ainda",
    "muito", "pouco", "bem", "melhor", "pior", "tudo", "nada", "ninguém", "alguém",
    "algo", "coisa", "coisas", "jeito", "porque", "quando", "onde", "como", "quem",
    "qual", "isso", "esse", "essa", "este", "esta", "aquilo", "sim", "não",
})

_STRONG_SPOKEN_CUES = frozenset({
    "eu", "você", "vocês", "gente", "meu", "minha", "seu", "sua", "nosso", "nossa",
    "estou", "tô", "tá", "estava", "tava", "vou", "vamos", "tenho", "posso", "quero",
    "acho", "sei", "preciso", "faço", "falei", "fala", "digo", "olha", "vi", "vejo",
    "gosto", "adoro", "lembro", "penso", "acredito", "entendo", "entendi",
    "pra", "pro", "né", "aí", "então", "claro", "obrigado", "obrigada", "desculpa",
    "oi", "olá", "pessoal", "galera", "aqui", "agora", "hoje", "ontem", "amanhã",
    "realmente", "coisa", "coisas", "jeito", "alguém", "ninguém",
})

_PTPT_OR_BOILERPLATE_REJECT = frozenset({
    "facto", "acção", "acções", "óptimo", "óptima", "telemóvel", "autocarro", "comboio",
    "fixe", "vós", "estás", "vais", "tens", "és", "foste", "disseste", "fizeste",
    "cookie", "cookies", "login", "cadastro", "newsletter", "copyright", "cnpj", "cpf",
    "isbn", "issn", "http", "https", "www", "html", "whatsapp", "instagram", "facebook",
    "twitter", "youtube", "tiktok", "clique", "assinatura", "privacidade", "termos",
})

_BAD_CHAR_RE = re.compile(r"[|{}\[\]<>@#\\/*_=+~^`]")
_URL_EMAIL_RE = re.compile(r"(https?://|www\.|\.com\b|\.org\b|\.net\b|\b\S+@\S+\b)", re.IGNORECASE)
_ENCYCLOPEDIC_RE = re.compile(
    r"(\(\d{4}\s*[–-]\s*\d{4}\)|\bnasceu em\b|\bé um município\b|\blocalizado no estado\b|\bpopulação de\b|\bkm²\b|\breferências\b|\bbibliografia\b|\bcategoria:)",
    re.IGNORECASE,
)


def is_spoken_conversational_ptbr(sentence: str, url: str = "") -> tuple[bool, float]:
    """Score & filter natural spoken/conversational PT-BR utterances (4..24 words, truecase)."""
    if not sentence or len(sentence) < 20 or len(sentence) > 220:
        return False, 0.0
    if _BAD_CHAR_RE.search(sentence) or _URL_EMAIL_RE.search(sentence) or _ENCYCLOPEDIC_RE.search(sentence):
        return False, 0.0

    # Reject heavy digit/code/table lines or ALL-CAPS headings
    n_alpha = sum(1 for c in sentence if c.isalpha())
    n_digit = sum(1 for c in sentence if c.isdigit())
    n_upper = sum(1 for c in sentence if c.isupper())
    if n_alpha < 14 or n_digit > max(3, int(0.08 * len(sentence))):
        return False, 0.0
    if n_upper / max(1, n_alpha) > 0.25:
        return False, 0.0

    words_raw = sentence.split()
    n_w = len(words_raw)
    if n_w < 4 or n_w > 24:
        return False, 0.0

    low_words = [re.sub(r"^[^\wÀ-ÿ]+|[^\wÀ-ÿ]+$", "", w.lower()) for w in words_raw]
    low_words = [w for w in low_words if w]
    if len(low_words) < 4:
        return False, 0.0

    # Reject PT-PT orthography/pronouns or web boilerplate
    if any(w in _PTPT_OR_BOILERPLATE_REJECT for w in low_words):
        return False, 0.0

    # Compute spoken/conversational register score
    n_strong = sum(1 for w in low_words if w in _STRONG_SPOKEN_CUES)
    n_soft = sum(1 for w in low_words if w in _SPOKEN_PRONOUNS_AND_CUES)
    has_q_ex = ("?" in sentence) or ("!" in sentence) or sentence.startswith(("—", "–", "-", '"', "“"))
    is_br_url = (".com.br" in url.lower()) or (".br/" in url.lower())

    score = 1.5 * n_strong + 0.5 * n_soft + (1.2 if has_q_ex else 0.0) + (0.6 if is_br_url else 0.0)
    # Require clear spoken/conversational register (>= 2.5 score, AND at least 1 strong cue or question/dialogue)
    ok = (score >= 2.5) and (n_strong >= 1 or has_q_ex)
    return ok, score


def _build_val_masks(val_sents: list[str], sp: spm.SentencePieceProcessor) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    val_ids_list: list[int] = []
    mask_proper_list: list[bool] = []
    mask_diacritic_list: list[bool] = []
    mask_digit_list: list[bool] = []
    for s in val_sents:
        words = s.split()
        proper_word_spans = {
            wi for wi, w in enumerate(words)
            if wi > 0 and len(w.strip(",.?!-:;")) >= 2 and w.strip(",.?!-:;")[0].isupper() and any(c.isalpha() for c in w)
        }
        ids = sp.encode(s, out_type=int)
        pieces = [sp.id_to_piece(i) for i in ids]
        w_idx = -1
        sent_ids = [bos_id] + ids + [eos_id]
        sent_prop, sent_diac, sent_dig = [False], [False], [False]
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
    masks = {
        "proper": np.asarray(mask_proper_list, dtype=np.bool_),
        "diacritic": np.asarray(mask_diacritic_list, dtype=np.bool_),
        "digit": np.asarray(mask_digit_list, dtype=np.bool_),
    }
    return val_arr, masks


def _audit_tokenized_stream_zero_leakage(
    tok_arr: np.ndarray,
    sp: spm.SentencePieceProcessor,
    exact_set: set[str],
    ngram7_set: set[str],
) -> tuple[int, int, int]:
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    ex_hits = g7_hits = n_sents = 0
    eos_pos = np.where(tok_arr == eos_id)[0]
    prev = 0
    for ep in eos_pos:
        seg = tok_arr[prev : ep + 1]
        prev = int(ep) + 1
        inner = [int(t) for t in seg if int(t) not in (bos_id, eos_id)]
        if not inner:
            continue
        n_sents += 1
        dn = normalize_for_dedup(sp.decode(inner))
        if dn in exact_set:
            ex_hits += 1
        if any(ng in ngram7_set for ng in extract_ngrams(dn.split(), 7)):
            g7_hits += 1
    return ex_hits, g7_hits, n_sents


def prepare_leakfree_spoken_ptbr_stream(
    out_dir: Path = OUT_DIR,
    target_train_tokens: int = 14_000_000,
    target_val_sents: int = 1500,
    general_calib_tokens: int = 2_000_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream strictly commercial-safe, leak-free Spoken/Conversational PT-BR corpus (`< 40 MB` on disk)."""
    tmp_dir = out_dir / "tmp_spoken_ptbr_data"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    train_bin = tmp_dir / "spoken_ptbr_train.bin"
    val_bin = tmp_dir / "spoken_ptbr_val.bin"
    val_masks_npz = tmp_dir / "spoken_ptbr_val_masks.npz"
    calib_bin = tmp_dir / "rel_fkl_calib_mix.bin"
    manifest_path = out_dir / "spoken_ptbr_data_manifest.json"
    val_meta_path = out_dir / "spoken_ptbr_val_meta.json"

    if (
        manifest_path.exists()
        and train_bin.exists()
        and val_bin.exists()
        and val_masks_npz.exists()
        and calib_bin.exists()
        and not overwrite
    ):
        print(f"[Reuse verified leak-free Spoken PT-BR stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    sp, tok_path = load_ptbr_tokenizer()
    bos_id, eos_id, unk_id = sp.bos_id(), sp.eos_id(), sp.unk_id()
    exact_set, ngram7_set, guard_meta = load_heldout_guard()

    t_all = time.perf_counter()
    print(
        f"=== Streaming Leak-Free Spoken/Conversational PT-BR ({target_train_tokens/1e6:.1f}M tok: "
        f"85% Spoken FineWeb-2 por_Latn + 15% Short Europarl PT) ===",
        flush=True,
    )

    seen_hashes: set[bytes] = set()
    fw2_target_toks = int(0.85 * target_train_tokens)
    ep_target_toks = int(0.15 * target_train_tokens)
    fw2_target_val = int(0.85 * target_val_sents)
    ep_target_val = target_val_sents - fw2_target_val

    # 1. 85% FineWeb-2 por_Latn (ODC-BY-1.0) strictly filtered for spoken/conversational PT-BR (4..24 words)
    ds_fw2 = load_dataset("HuggingFaceFW/fineweb-2", "por_Latn", split="train", streaming=True)
    fw2_chunks: list[np.ndarray] = []
    fw2_val: list[str] = []
    fw2_tok_cnt = 0
    fw2_docs_seen = fw2_drop_ex = fw2_drop_7g = fw2_sents_kept = 0
    fw2_word_lens: list[int] = []
    fw2_scores: list[float] = []
    t0 = time.perf_counter()

    for row in ds_fw2:
        fw2_docs_seen += 1
        if float(row.get("language_score", 0.0) or 0.0) < 0.94:
            continue
        raw_text = row.get("text", "")
        url = str(row.get("url", "") or "")
        if not raw_text or len(raw_text) < 80:
            continue

        # Fast doc-level leak check
        doc_norm = normalize_for_dedup(raw_text)
        if doc_norm in exact_set:
            fw2_drop_ex += 1
            continue
        if any(ng in ngram7_set for ng in extract_ngrams(doc_norm.split(), 7)):
            fw2_drop_7g += 1
            continue

        sents = _split_clean_sentences(raw_text)
        if not sents:
            continue

        kept_pairs: list[tuple[str, str, float]] = []
        leaked_doc = False
        for s in sents:
            ok, sc = is_spoken_conversational_ptbr(s, url=url)
            if not ok:
                continue
            sn = normalize_for_dedup(s)
            if sn in exact_set or any(ng in ngram7_set for ng in extract_ngrams(sn.split(), 7)):
                leaked_doc = True
                break
            kept_pairs.append((s, sn, sc))
        if leaked_doc:
            fw2_drop_7g += 1
            continue
        if not kept_pairs:
            continue

        if fw2_tok_cnt < fw2_target_toks:
            doc_ids: list[int] = []
            for s, sn, sc in kept_pairs:
                h8 = hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest()
                if h8 in seen_hashes:
                    continue
                ids = sp.encode(s, out_type=int)
                if len(ids) < 6 or len(ids) > 120:
                    continue
                if sum(1 for i in ids if i == unk_id) / len(ids) > 0.03:
                    continue
                seen_hashes.add(h8)
                doc_ids.append(bos_id)
                doc_ids.extend(ids)
                doc_ids.append(eos_id)
                fw2_sents_kept += 1
                fw2_word_lens.append(len(s.split()))
                fw2_scores.append(sc)
            if doc_ids:
                arr = np.asarray(doc_ids, dtype=np.uint16)
                fw2_chunks.append(arr)
                fw2_tok_cnt += int(arr.size)
            if fw2_docs_seen % 5000 == 0:
                print(
                    f"    [fineweb2_spoken_ptbr] docs={fw2_docs_seen:,} | tok={fw2_tok_cnt/1e6:.2f}M/{fw2_target_toks/1e6:.1f}M "
                    f"| sents={fw2_sents_kept:,} | drop={fw2_drop_ex}ex/{fw2_drop_7g}7g ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        else:
            for s, sn, _ in kept_pairs:
                h8 = hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest()
                if h8 in seen_hashes:
                    continue
                ids = sp.encode(s, out_type=int)
                if len(ids) < 6 or len(ids) > 120:
                    continue
                if sum(1 for i in ids if i == unk_id) / len(ids) > 0.03:
                    continue
                seen_hashes.add(h8)
                fw2_val.append(s)
                if len(fw2_val) >= fw2_target_val:
                    break
            if len(fw2_val) >= fw2_target_val:
                break

    fw2_stats = {
        "source": "HuggingFaceFW/fineweb-2 (por_Latn, ODC-BY-1.0, spoken_ptbr_filtered)",
        "docs_seen": fw2_docs_seen,
        "docs_dropped_exact": fw2_drop_ex,
        "docs_dropped_7gram": fw2_drop_7g,
        "train_sentences_kept": fw2_sents_kept,
        "train_tokens": fw2_tok_cnt,
        "mean_word_len": round(float(np.mean(fw2_word_lens)), 2) if fw2_word_lens else 0.0,
        "mean_spoken_score": round(float(np.mean(fw2_scores)), 2) if fw2_scores else 0.0,
        "val_sentences": len(fw2_val),
        "stream_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [Stream DONE: fineweb2_spoken_ptbr] tok={fw2_tok_cnt/1e6:.2f}M | sents={fw2_sents_kept:,} "
        f"| mean_words={fw2_stats['mean_word_len']:.1f} | mean_score={fw2_stats['mean_spoken_score']:.2f} "
        f"| drop={fw2_drop_ex}ex/{fw2_drop_7g}7g ({fw2_stats['stream_sec']}s)",
        flush=True,
    )

    # 2. 15% Short Spoken Parliamentary Turns from Helsinki-NLP/europarl (en-pt, CC0)
    ds_ep = load_dataset("Helsinki-NLP/europarl", "en-pt", split="train", streaming=True)
    ep_chunks: list[np.ndarray] = []
    ep_val: list[str] = []
    ep_tok_cnt = 0
    ep_docs_seen = ep_drop_ex = ep_drop_7g = ep_sents_kept = 0
    t1 = time.perf_counter()

    for row in ds_ep:
        ep_docs_seen += 1
        raw_pt = row.get("translation", {}).get("pt", "")
        if not raw_pt:
            continue
        clean_s = normalize_ptbr_truecase(raw_pt)
        words = clean_s.split()
        if len(words) < 4 or len(words) > 24 or len(clean_s) < 20 or len(clean_s) > 220:
            continue
        low_ws = [re.sub(r"^[^\wÀ-ÿ]+|[^\wÀ-ÿ]+$", "", w.lower()) for w in words]
        if any(w in _PTPT_OR_BOILERPLATE_REJECT for w in low_ws):
            continue

        sn = normalize_for_dedup(clean_s)
        if sn in exact_set:
            ep_drop_ex += 1
            continue
        if any(ng in ngram7_set for ng in extract_ngrams(sn.split(), 7)):
            ep_drop_7g += 1
            continue

        h8 = hashlib.blake2b(sn.encode("utf-8"), digest_size=8).digest()
        if h8 in seen_hashes:
            continue
        ids = sp.encode(clean_s, out_type=int)
        if len(ids) < 6 or len(ids) > 120:
            continue
        if sum(1 for i in ids if i == unk_id) / len(ids) > 0.03:
            continue
        seen_hashes.add(h8)

        if ep_tok_cnt < ep_target_toks:
            arr = np.asarray([bos_id] + ids + [eos_id], dtype=np.uint16)
            ep_chunks.append(arr)
            ep_tok_cnt += int(arr.size)
            ep_sents_kept += 1
        else:
            ep_val.append(clean_s)
            if len(ep_val) >= ep_target_val:
                break

    ep_stats = {
        "source": "Helsinki-NLP/europarl (en-pt, CC0, short_spoken_4_24_words)",
        "docs_seen": ep_docs_seen,
        "docs_dropped_exact": ep_drop_ex,
        "docs_dropped_7gram": ep_drop_7g,
        "train_sentences_kept": ep_sents_kept,
        "train_tokens": ep_tok_cnt,
        "val_sentences": len(ep_val),
        "stream_sec": round(time.perf_counter() - t1, 1),
    }
    print(
        f"  [Stream DONE: europarl_short_spoken] tok={ep_tok_cnt/1e6:.2f}M | sents={ep_sents_kept:,} "
        f"| drop={ep_drop_ex}ex/{ep_drop_7g}7g ({ep_stats['stream_sec']}s)",
        flush=True,
    )

    # Shuffle & write spoken train + val binaries
    all_chunks = fw2_chunks + ep_chunks
    rng = np.random.default_rng(202658)
    perm = rng.permutation(len(all_chunks))
    train_all = np.concatenate([all_chunks[i] for i in perm])
    train_all.tofile(str(train_bin))
    del all_chunks, fw2_chunks, ep_chunks

    val_sents = fw2_val + ep_val
    val_arr, val_masks = _build_val_masks(val_sents, sp)
    val_arr.tofile(str(val_bin))
    np.savez_compressed(str(val_masks_npz), **val_masks)

    # 3. Stream small 2M-token general PT-BR (Wiki) slice for balanced rel_fkl PTQ calibration (50% spoken + 50% general)
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)
    wiki_cal_chunks: list[np.ndarray] = []
    wiki_cal_toks = 0
    wiki_drop_ex = wiki_drop_7g = 0
    for row in ds_wiki:
        raw_t = row.get("text", "")
        if not raw_t or len(raw_t) < 120:
            continue
        dn = normalize_for_dedup(raw_t)
        if dn in exact_set:
            wiki_drop_ex += 1
            continue
        if any(ng in ngram7_set for ng in extract_ngrams(dn.split(), 7)):
            wiki_drop_7g += 1
            continue
        sents = _split_clean_sentences(raw_t)
        doc_ids = []
        leaked = False
        for s in sents:
            sn = normalize_for_dedup(s)
            if sn in exact_set or any(ng in ngram7_set for ng in extract_ngrams(sn.split(), 7)):
                leaked = True
                break
            ids = sp.encode(s, out_type=int)
            if len(ids) >= 6 and sum(1 for i in ids if i == unk_id) / len(ids) <= 0.05:
                doc_ids.append(bos_id)
                doc_ids.extend(ids)
                doc_ids.append(eos_id)
        if leaked:
            wiki_drop_7g += 1
            continue
        if doc_ids:
            arr = np.asarray(doc_ids, dtype=np.uint16)
            wiki_cal_chunks.append(arr)
            wiki_cal_toks += int(arr.size)
            if wiki_cal_toks >= general_calib_tokens // 2:
                break
    wiki_cal_arr = np.concatenate(wiki_cal_chunks)
    spoken_cal_arr = train_all[: general_calib_tokens // 2]
    calib_mix = np.concatenate([spoken_cal_arr, wiki_cal_arr])
    calib_mix.tofile(str(calib_bin))

    # POST-TOKENIZATION ANTI-LEAKAGE AUDIT across ALL decoded sentences in train, val, and calib!
    print("  [Post-tokenization anti-leakage audit] Decoding ALL tokenized spoken train, val & calib sentences...", flush=True)
    tr_ex, tr_7g, tr_sents = _audit_tokenized_stream_zero_leakage(train_all, sp, exact_set, ngram7_set)
    va_ex, va_7g, va_sents = _audit_tokenized_stream_zero_leakage(val_arr, sp, exact_set, ngram7_set)
    ca_ex, ca_7g, ca_sents = _audit_tokenized_stream_zero_leakage(calib_mix, sp, exact_set, ngram7_set)

    assert tr_ex == 0 and tr_7g == 0, f"SPOKEN TRAIN LEAKAGE: {tr_ex}, {tr_7g}"
    assert va_ex == 0 and va_7g == 0, f"SPOKEN VAL LEAKAGE: {va_ex}, {va_7g}"
    assert ca_ex == 0 and ca_7g == 0, f"CALIB MIX LEAKAGE: {ca_ex}, {ca_7g}"

    dump_json_strict(val_meta_path, {
        "n_val_sentences": len(val_sents),
        "val_tokens": int(val_arr.size),
        "sample_val_sentences_64": val_sents[:64],
    })

    manifest = {
        "corpus_mix": {
            "fineweb2_por_latn_spoken_filtered": fw2_stats,
            "europarl_en_pt_short_spoken": ep_stats,
            "wiki_calib_half": {
                "tokens": int(wiki_cal_arr.size),
                "docs_dropped_exact": wiki_drop_ex,
                "docs_dropped_7gram": wiki_drop_7g,
            },
        },
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "vocab_size": sp.get_piece_size(),
        "heldout_guard": guard_meta,
        "totals": {
            "train_tokens": int(train_all.size),
            "train_sentences_audited": tr_sents,
            "val_sentences": len(val_sents),
            "val_tokens": int(val_arr.size),
            "calib_mix_tokens": int(calib_mix.size),
            "calib_sentences_audited": ca_sents,
            "prep_total_sec": round(time.perf_counter() - t_all, 1),
        },
        "post_tokenization_leakage_audit": {
            "train_heldout_exact_hits": tr_ex,
            "train_heldout_7gram_hits": tr_7g,
            "val_heldout_exact_hits": va_ex,
            "val_heldout_7gram_hits": va_7g,
            "calib_heldout_exact_hits": ca_ex,
            "calib_heldout_7gram_hits": ca_7g,
            "status": "PASS_ZERO_LEAKAGE",
        },
        "tmp_files": {
            "train_bin": str(train_bin),
            "val_bin": str(val_bin),
            "val_masks_npz": str(val_masks_npz),
            "calib_bin": str(calib_bin),
        },
    }
    dump_json_strict(manifest_path, manifest)
    print(
        f"  [Anti-Leakage PASS] {train_all.size/1e6:.2f}M spoken train tok ({tr_sents:,} sents) | "
        f"{val_arr.size:,} spoken val tok | {calib_mix.size/1e6:.2f}M calib tok | post-tok hits=0/0/0 ({manifest['totals']['prep_total_sec']}s)",
        flush=True,
    )
    return manifest


def load_v3_folded_model(device: torch.device) -> tuple[Phase3FLM, dict[str, Any]]:
    """Load `ptbr_champ_v3_100m_fp16.pt` with exact SHA-256 check and strip dummy zero `direct_ag`."""
    assert SOURCE_V3_CKPT.exists(), f"Missing source checkpoint: {SOURCE_V3_CKPT}"
    src_sha = hashlib.sha256(SOURCE_V3_CKPT.read_bytes()).hexdigest()
    assert src_sha == SOURCE_V3_CKPT_SHA256, f"Source v3 SHA mismatch: {src_sha}"
    model, src_meta = load_compact_rescorer_5m(SOURCE_V3_CKPT, device=device)
    for blk in model.blocks:
        if blk.direct_ag is not None:
            assert float(blk.direct_ag.abs().max().item()) == 0.0
            blk.direct_ag = None
    return model, {"sha256": src_sha, "meta": src_meta}


@torch.no_grad()
def interpolate_state_dicts_wise_ft(
    sd_base: dict[str, torch.Tensor],
    sd_ft: dict[str, torch.Tensor],
    lam: float,
) -> dict[str, torch.Tensor]:
    """Exact WiSE-FT weight-space linear interpolation `theta(lam) = (1 - lam) * theta_base + lam * theta_ft`."""
    assert set(sd_base.keys()) == set(sd_ft.keys()), "State dict key mismatch in WiSE-FT!"
    out: dict[str, torch.Tensor] = {}
    a = float(1.0 - lam)
    b = float(lam)
    for k in sd_base.keys():
        tb = sd_base[k]
        tf = sd_ft[k]
        if tb.is_floating_point():
            out[k] = (a * tb.float() + b * tf.float()).to(tb.dtype)
        else:
            out[k] = tb.clone()
    return out


def _paired_bootstrap_vs_ref(
    bundle: dict[str, Any],
    cand_scores: dict[str, list[list[float]]],
    cand_weights: dict[str, float],
    ref_utts: dict[str, list[dict[str, Any]]],
    common_vocab: set[str] | None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    cand_utts: dict[str, list[dict[str, Any]]] = {}
    by_split: dict[str, Any] = {}
    metrics = ("wer", "kp_wer", "tc_wer", "proper_noun_err") + (("oov_err",) if common_vocab else ())
    for sp in BLIND_SPLITS:
        hyps = select_hyps(bundle, cand_scores, sp, cand_weights)
        _, cand_utts[sp] = compute_v2_utterance_stats(bundle[sp]["refs"], hyps, common_vocab=common_vocab)
        by_split[sp] = {
            m: paired_cluster_bootstrap_v2(ref_utts[sp], cand_utts[sp], metric=m, n_boot=n_boot, seed=boot_seed)
            for m in metrics
        }
    macro = {
        m: paired_four_split_macro_bootstrap(
            ref_utts, cand_utts, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed
        )
        for m in metrics
    }
    return {"by_split": by_split, "four_split_macro": macro}


def _score_val_splits_only(
    model: Phase3FLM,
    bundle: dict[str, Any],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    quant_override: str = "none",
    batch_size: int = 64,
) -> dict[str, list[list[float]]]:
    """Score ONLY `val_clean` and `val_spk` (ZERO access to blind test splits during lambda* selection!)."""
    model.eval()
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()
    uniq_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for split in VAL_SPLITS:
        for nb in bundle[split]["nbests"]:
            for h in nb:
                t = h["text"]
                if t not in text_to_idx:
                    text_to_idx[t] = len(uniq_texts)
                    uniq_texts.append(t)

    encoded = [[bos_id] + sp.encode(txt or "", out_type=int) + [eos_id] for txt in uniq_texts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    scores_out = [0.0] * len(encoded)
    with torch.no_grad():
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
            seq_lp = (logp.gather(-1, y.unsqueeze(-1)).squeeze(-1) * m).sum(dim=-1).cpu().tolist()
            for i_orig, lp in zip(idxs, seq_lp):
                scores_out[i_orig] = float(lp)

    return {
        split: [[round(scores_out[text_to_idx[h["text"]]], 5) for h in nb] for nb in bundle[split]["nbests"]]
        for split in VAL_SPLITS
    }


def run_track_5r1(
    seed: int = 45,
    steps: int = 1500,
    batch_size: int = 32,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute full Track 5R.1: Spoken PT-BR continued pretraining + WiSE-FT + rel_fkl + Zero-PyTorch ONNX."""
    print("=== Phase 5 — Gate 5R Track 5R.1: Spoken-Domain WiSE-FT 11.35 MiB ONNX Rescorer ===", flush=True)
    device = setup_cuda_guardrail(0.78)
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    grid = prereg["track_5r1"]["single_model_tuning_grid"]
    lambdas = [float(x) for x in prereg["track_5r1"]["wise_ft_lambdas"]]

    # 1. Stream strictly leak-free Spoken/Conversational PT-BR corpus
    manifest = prepare_leakfree_spoken_ptbr_stream(out_dir=out_dir, overwrite=False)
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    masks_npz = np.load(manifest["tmp_files"]["val_masks_npz"])
    masks = {k: masks_npz[k] for k in ("proper", "diacritic", "digit")}
    calib_arr = np.fromfile(manifest["tmp_files"]["calib_bin"], dtype=np.uint16)

    sp, tok_path = load_ptbr_tokenizer()
    bundle, bundle_sha = ensure_nbest_bundle()
    assert bundle_sha == BUNDLE_SHA
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")

    # 2. Load base v3 checkpoint (`theta_v3`) & snapshot exact CPU state_dict
    model, v3_src = load_v3_folded_model(device)
    sd_v3_cpu = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    ev_v3_spoken = eval_ptbr_val(model, val_arr, masks, 256, 16, device, quant_override="none")
    print(f"  [Base theta_v3 on spoken val] spoken_val_ppl={ev_v3_spoken['val_ppl']:.3f}", flush=True)

    # 3. Continued pretraining on Spoken/Conversational PT-BR (`Arm A: 5r_spoken_ft`, `theta_ft`)
    tmp_ckpt_dir = out_dir / "tmp_5r1_ckpt"
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ft_ckpt_path = tmp_ckpt_dir / f"5r1_spoken_ft_s{seed}_fp32.pt"
    ft_train_json = out_dir / f"5r1_spoken_ft_s{seed}.json"

    if ft_ckpt_path.exists() and ft_train_json.exists() and not overwrite:
        print(f"[Reuse trained 5r_spoken_ft] {ft_ckpt_path}", flush=True)
        sd_ft_cpu = torch.load(str(ft_ckpt_path), map_location="cpu", weights_only=True)
        ft_train_info = json.loads(ft_train_json.read_text(encoding="utf-8"))
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        opt_dense, opt_sparse, dense_params = make_optimizers_3f(
            model, lr=6e-4, lr_muon=0.005, wd=0.05, engram_lr=6e-4, engram_wd=0.0
        )
        base_d = [g["lr"] for g in opt_dense.param_groups]
        base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
        rng = np.random.default_rng(seed + 580)
        warmup = max(50, int(0.05 * steps))
        total_toks = steps * batch_size * 256

        print(
            f"\n[Track 5R.1 Arm A: 5r_spoken_ft] Starting from ptbr_champ_v3 | "
            f"st={steps} ({total_toks/1e6:.2f}M spoken tok) | lr_muon=0.005 lr_adamw=6e-4",
            flush=True,
        )
        sync_device(device)
        t0 = time.perf_counter()
        history = []
        run_loss = 0.0
        model.train()

        for step in range(1, steps + 1):
            mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.05)
            for g, blr in zip(opt_dense.param_groups, base_d):
                g["lr"] = blr * mult
            if opt_sparse:
                for g, blr in zip(opt_sparse.param_groups, base_s):
                    g["lr"] = blr * mult

            opt_dense.zero_grad(set_to_none=True)
            if opt_sparse:
                opt_sparse.zero_grad(set_to_none=True)

            x_np, y_np = get_batch_np(train_arr, len(train_arr), batch_size, 256, rng)
            logits = model(torch.from_numpy(x_np).to(device))
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                torch.from_numpy(y_np).to(device).reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
            opt_dense.step()
            if opt_sparse:
                opt_sparse.step()
            run_loss += float(loss.item())

            if step % 375 == 0 or step == steps:
                ev = eval_ptbr_val(model, val_arr, masks, 256, 16, device, quant_override="none")
                dt = time.perf_counter() - t0
                avg_l = run_loss / (375 if step % 375 == 0 else (step % 375))
                run_loss = 0.0
                history.append({
                    "step": step,
                    "tokens": step * batch_size * 256,
                    "train_loss": round(avg_l, 4),
                    "spoken_val_ppl": ev["val_ppl"],
                    "proper_noun_nll": ev["proper_noun_nll"],
                    "sec": round(dt, 1),
                })
                print(
                    f"  step {step:4d}/{steps} | loss={avg_l:.4f} | spoken_val_ppl={ev['val_ppl']:.3f} "
                    f"| prop_nll={ev['proper_noun_nll']:.4f} ({dt:.1f}s)",
                    flush=True,
                )
                model.train()

        sync_device(device)
        train_sec = round(time.perf_counter() - t0, 1)
        model.eval()
        sd_ft_cpu = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
        torch.save(sd_ft_cpu, str(ft_ckpt_path))
        ft_train_info = {
            "arm": "5r_spoken_ft",
            "seed": seed,
            "steps": steps,
            "batch_size": batch_size,
            "seq_len": 256,
            "total_tokens": total_toks,
            "train_sec": train_sec,
            "base_v3_spoken_val": ev_v3_spoken,
            "ft_spoken_val": history[-1],
            "history": history,
        }
        dump_json_strict(ft_train_json, ft_train_info)

    # 4. WiSE-FT Sweep (`lambda in {0.0, 0.25, 0.50, 0.75, 1.0}`) — STRICTLY VAL-ONLY SELECTION!
    print("\n=== [Track 5R.1] WiSE-FT Sweep on Spoken Val + `val_clean + val_spk` ONLY (ZERO Test Peeking!) ===", flush=True)
    wise_sweep: list[dict[str, Any]] = []
    for lam in lambdas:
        sd_lam = interpolate_state_dicts_wise_ft(sd_v3_cpu, sd_ft_cpu, lam)
        model.load_state_dict(sd_lam)
        model.to(device).eval()

        ev_sp_fp32 = eval_ptbr_val(model, val_arr, masks, 256, 16, device, quant_override="none")
        ev_sp_w4 = eval_ptbr_val(model, val_arr, masks, 256, 16, device, quant_override="w4a8_all")
        val_sc = _score_val_splits_only(model, bundle, sp, device, quant_override="none", batch_size=64)
        val_tun = tune_weights_on_val_only(bundle, val_sc, grid)

        bp = val_tun["best_pure_neural"]
        bh = val_tun["best_overall"]
        rec = {
            "lambda": lam,
            "spoken_val_fp32_ppl": ev_sp_fp32["val_ppl"],
            "spoken_val_w4_ppl": ev_sp_w4["val_ppl"],
            "spoken_val_prop_nll": ev_sp_fp32["proper_noun_nll"],
            "val_only_pure_neural": bp,
            "val_only_hybrid": bh,
        }
        wise_sweep.append(rec)
        print(
            f"  lambda={lam:4.2f} | spoken_val_ppl={ev_sp_fp32['val_ppl']:6.3f} (W4={ev_sp_w4['val_ppl']:6.3f}) "
            f"| VAL(clean+spk) Pure WER={bp['val_mean_norm_wer']:5.3f}% (TC={bp['val_mean_tc_wer']:5.2f}%, "
            f"wn={bp['w_neural']}, wi={bp['w_ilm']}, lb={bp['len_bonus']})",
            flush=True,
        )

    # Pre-registered strict val-only selection: lowest val_mean_norm_wer, tie-break val_mean_tc_wer, then spoken_val_fp32_ppl
    def _sel_key(r: dict[str, Any]) -> tuple[float, float, float]:
        bp = r["val_only_pure_neural"]
        return (round(float(bp["val_mean_norm_wer"]), 6), round(float(bp["val_mean_tc_wer"]), 6), round(float(r["spoken_val_fp32_ppl"]), 6))

    winner_rec = min(wise_sweep, key=_sel_key)
    lam_star = float(winner_rec["lambda"])
    pos_recs = [r for r in wise_sweep if r["lambda"] > 0.0]
    winner_pos_rec = min(pos_recs, key=_sel_key)
    lam_pos_star = float(winner_pos_rec["lambda"])
    print(
        f"  [STRICT VAL-ONLY SELECTION] lambda* = {lam_star:.2f} (val_mean_wer={winner_rec['val_only_pure_neural']['val_mean_norm_wer']:.3f}%) "
        f"| best lambda>0 = {lam_pos_star:.2f} (val_mean_wer={winner_pos_rec['val_only_pure_neural']['val_mean_norm_wer']:.3f}%)",
        flush=True,
    )

    # Prepare reference utterances for paired 10,000-resample cluster bootstraps (vs beam8 AND vs 5p_v3 ONNX 9.447%!)
    b8_summaries, b8_utts = {}, {}
    for sp_name in ALL_SPLITS:
        top1 = [nb[0]["text"] for nb in bundle[sp_name]["nbests"]]
        b8_summaries[sp_name], b8_utts[sp_name] = compute_v2_utterance_stats(
            bundle[sp_name]["refs"], top1, common_vocab=common_vocab
        )

    with gzip.open(GATE5Q_DIR / "nbest_scores_onnx_v3_w4a8.json.gz", "rt", encoding="utf-8") as f:
        v3_onnx_scores = json.load(f)
    v3_5p_eval = json.loads((GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json").read_text(encoding="utf-8"))
    locked_5p_pure = v3_5p_eval["modes"]["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["locked_weights"]
    v3_onnx_ref_utts: dict[str, list[dict[str, Any]]] = {}
    v3_onnx_ref_wers: dict[str, float] = {}
    for sp_name in BLIND_SPLITS:
        hyps = select_hyps(bundle, v3_onnx_scores, sp_name, locked_5p_pure)
        summ, utts = compute_v2_utterance_stats(bundle[sp_name]["refs"], hyps, common_vocab=common_vocab)
        v3_onnx_ref_utts[sp_name] = utts
        v3_onnx_ref_wers[sp_name] = summ["norm_wer_pct"]
    v3_onnx_4mean = round(float(np.mean(list(v3_onnx_ref_wers.values()))), 3)
    assert abs(v3_onnx_4mean - V3_ONNX_REF_WER_4MEAN_PCT) < 1e-3, f"Reference ONNX 4-mean mismatch: {v3_onnx_4mean}"

    # 5. Evaluate FP32 + rel_fkl + Zero-PyTorch ONNX on the selected candidate(s) AND Arm A (`lambda=1.0`)!
    #    - Always evaluate Arm A (`lambda=1.0`, full spoken FT) in FP32 on blind splits for complete comparison.
    #    - Run Gate 3G zero-byte `rel_fkl` PTQ + real Zero-PyTorch ONNX W4A8 export on `lam_eval` = `lam_star`
    #      (and if `lam_star == 0.0`, run ONNX export on `lam_pos_star` as diagnostic while honestly reporting `lam_star == 0.0`!).
    eval_lambdas = lambdas
    fp32_blind_evals: dict[str, Any] = {}
    for lam in eval_lambdas:
        sd_lam = interpolate_state_dicts_wise_ft(sd_v3_cpu, sd_ft_cpu, lam)
        model.load_state_dict(sd_lam)
        model.to(device).eval()
        full_sc = score_bundle_with_model(model, bundle, sp, device, quant_override="none", batch_size=64)
        sc_gz = out_dir / f"nbest_scores_wise_lam{int(round(lam*100)):03d}_fp32.json.gz"
        with gzip.open(sc_gz, "wt", encoding="utf-8") as f:
            json.dump(full_sc, f)
        tun = tune_weights_on_val_only(bundle, full_sc, grid)
        ev_pure = evaluate_locked_config_all_splits(
            bundle, full_sc, tun["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
        )
        ev_hyb = evaluate_locked_config_all_splits(
            bundle, full_sc, tun["best_overall"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
        )
        boot_v3 = _paired_bootstrap_vs_ref(
            bundle, full_sc, tun["best_pure_neural"], v3_onnx_ref_utts, common_vocab, n_boot=10000, boot_seed=2026
        )
        fp32_blind_evals[f"lam_{lam:.2f}"] = {
            "lambda": lam,
            "val_only_tuning": tun,
            "pure_neural_w4gram_0": ev_pure,
            "hybrid_best": ev_hyb,
            "paired_bootstrap_vs_v3_onnx": boot_v3,
            "scores_gz": str(sc_gz),
        }
        m = ev_pure["blind_4split_means"]
        b_mac = boot_v3["four_split_macro"]["wer"]
        print(
            f"  [FP32 Blind | lam={lam:.2f}] 4-Mean={m['norm_wer_pct']:.3f}% (vs v3 ONNX: {b_mac['diff_b_minus_a']:+.3f}pp, p={b_mac['p_value_two_sided']:.4f}) "
            f"| KP={m['kp_wer_pct']:.2f}% | cv_c={ev_pure['splits']['cv_test_clean']['norm_wer_pct']:.2f}% "
            f"| cv_s={ev_pure['splits']['cv_test_spk']['norm_wer_pct']:.2f}% "
            f"| fl_c={ev_pure['splits']['fleurs_test_clean']['norm_wer_pct']:.2f}% "
            f"| fl_s={ev_pure['splits']['fleurs_test_spk']['norm_wer_pct']:.2f}%",
            flush=True,
        )

    # 6. Apply Gate 3G Zero-Byte `rel_fkl` PTQ (409.6k unique train tokens, 0 extra bytes) + Zero-PyTorch ONNX W4A8 Export!
    #    Target the val-selected adapted model (`lam_onnx = lam_star if lam_star > 0.0 else lam_pos_star`)
    lam_onnx = lam_star if lam_star > 0.0 else lam_pos_star
    print(f"\n=== [Track 5R.1] Zero-Byte rel_fkl PTQ + Zero-PyTorch ONNX W4A8 Export (lambda={lam_onnx:.2f}) ===", flush=True)
    sd_win = interpolate_state_dicts_wise_ft(sd_v3_cpu, sd_ft_cpu, lam_onnx)
    model.load_state_dict(sd_win)
    model.to(device).eval()

    cal_rng = np.random.default_rng(202658)
    max_st = (len(calib_arr) - 258) // 256
    cal_blocks = cal_rng.choice(max_st, size=1600, replace=False)
    cal_seqs = np.stack([calib_arr[int(b) * 256 : int(b) * 256 + 256].astype(np.int64) for b in cal_blocks], axis=0)
    bits_map = {nm: 4 for nm, _, _ in list_phase5a_quant_targets(model)}
    q_map, s_map, w_rel_fkl, rel_dep = run_rel_fkl_5a(
        model, bits_map, cal_seqs, device, steps=200, batch_size=8, lr_mult=1.5e-2, engram_table_mode="int4"
    )
    ev_rel_spoken = eval_ptbr_val_with_overrides(model, w_rel_fkl, val_arr, masks, 256, 16, device, engram_table_mode="int4")
    print(f"  [5R.1 rel_fkl spoken val] spoken_val_ppl={ev_rel_spoken['val_ppl']:.3f} | prop_nll={ev_rel_spoken['proper_noun_nll']:.5f}", flush=True)

    # Export real binary MatMulNBits W4A8 (`accuracy_level=4`) + pure-NumPy bit-packed INT4 Engram (`<= 11.4 MiB`)
    export_w4a8 = export_phase3f_to_onnx_w4a8(
        model, q_map, s_map, WISE_BUNDLE_DIR, accuracy_level=4, onnx_filename="rescorer_backbone_w4a8.onnx"
    )
    print(
        f"  [5R.1 ONNX Export] onnx={export_w4a8['onnx_mib']:.4f} MiB + engram_int4={export_w4a8['engram']['bin_mib']:.4f} MiB "
        f"= {export_w4a8['total_bundle_mib']:.4f} MiB total (budget <= 11.4 MiB!)",
        flush=True,
    )
    assert export_w4a8["engram"]["bin_mib"] <= 4.5 + 1e-9
    assert export_w4a8["total_bundle_mib"] <= 11.4, f"ONNX bundle exceeded 11.4 MiB: {export_w4a8['total_bundle_mib']}"

    # Parity on 64 real bemtevi K=8 hypotheses (PyTorch rel_fkl W4A8 vs Zero-PyTorch ONNX W4A8)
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

    ort_scores_gz = out_dir / "nbest_scores_onnx_v3_wise_w4a8.json.gz"
    sub_w4a8 = run_zero_pytorch_subprocess_eval(
        WISE_BUNDLE_DIR, BUNDLE_PATH, tok_path, "rescorer_backbone_w4a8.onnx", ort_scores_gz, sample_texts_64, (4, 6)
    )
    assert sub_w4a8["zero_pytorch_verified"] is True
    assert sub_w4a8["max_pad_leak"] == 0.0

    diff_64 = np.abs(np.array(sub_w4a8["sample_scores_64"]) - np.array(pt_a8_scores_64))
    mean_toks_64 = float(np.mean([len(sp.encode(t or "", out_type=int)) + 1 for t in sample_texts_64]))
    parity = {
        "n_hypotheses": 64,
        "mean_scored_tokens_per_hyp": round(mean_toks_64, 2),
        "max_abs_diff_seq_logp": round(float(diff_64.max()), 5),
        "mean_abs_diff_seq_logp": round(float(diff_64.mean()), 5),
        "mean_abs_diff_per_tok_logp": round(float(diff_64.mean() / mean_toks_64), 6),
    }

    # Evaluate Zero-PyTorch ONNX W4A8 blind 2,418-clip WER (val-only tuned!) + 10,000 paired bootstraps vs v3 ONNX (9.447%)!
    with gzip.open(ort_scores_gz, "rt", encoding="utf-8") as f:
        ort_sc = json.load(f)
    tun_ort = tune_weights_on_val_only(bundle, ort_sc, grid)
    ev_ort_pure = evaluate_locked_config_all_splits(
        bundle, ort_sc, tun_ort["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
    )
    ev_ort_hyb = evaluate_locked_config_all_splits(
        bundle, ort_sc, tun_ort["best_overall"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
    )
    boot_ort_vs_v3 = _paired_bootstrap_vs_ref(
        bundle, ort_sc, tun_ort["best_pure_neural"], v3_onnx_ref_utts, common_vocab, n_boot=10000, boot_seed=2026
    )

    # Also evaluate with exact 5P locked weights as a zero-retuning control
    ev_ort_5p_locked = evaluate_locked_config_all_splits(
        bundle, ort_sc, locked_5p_pure, b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
    )
    boot_ort_5p_vs_v3 = _paired_bootstrap_vs_ref(
        bundle, ort_sc, locked_5p_pure, v3_onnx_ref_utts, common_vocab, n_boot=10000, boot_seed=2026
    )

    # Also evaluate PyTorch rel_fkl W4-all full bundle for parity
    pt_rel_sc = score_bundle_with_rel_fkl(model.to(device).eval(), w_rel_fkl, bundle, sp, device, batch_size=64)
    tun_pt_rel = tune_weights_on_val_only(bundle, pt_rel_sc, grid)
    ev_pt_rel_pure = evaluate_locked_config_all_splits(
        bundle, pt_rel_sc, tun_pt_rel["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
    )

    m_ort = ev_ort_pure["blind_4split_means"]
    mac_v3 = boot_ort_vs_v3["four_split_macro"]["wer"]
    promoted = bool(
        lam_star > 0.0
        and m_ort["norm_wer_pct"] < v3_onnx_4mean
        and float(mac_v3["p_value_two_sided"]) < 0.05
    )

    print(
        f"  [5R.1 ZERO-PYTORCH ONNX W4A8 | lam={lam_onnx:.2f}] 4-Mean={m_ort['norm_wer_pct']:.3f}% "
        f"(vs v3 ONNX {v3_onnx_4mean:.3f}%: {mac_v3['diff_b_minus_a']:+.3f}pp, p={mac_v3['p_value_two_sided']:.4f}) "
        f"| KP={m_ort['kp_wer_pct']:.2f}% | cv_c={ev_ort_pure['splits']['cv_test_clean']['norm_wer_pct']:.2f}% "
        f"| cv_s={ev_ort_pure['splits']['cv_test_spk']['norm_wer_pct']:.2f}% "
        f"| fl_c={ev_ort_pure['splits']['fleurs_test_clean']['norm_wer_pct']:.2f}% "
        f"| fl_s={ev_ort_pure['splits']['fleurs_test_spk']['norm_wer_pct']:.2f}% "
        f"| t=6={sub_w4a8['cpu_latency']['threads_6']['median_ms_per_8hyp_utt']:.2f}ms | PROMOTED={promoted}",
        flush=True,
    )

    report = {
        "track": "5R.1",
        "source_checkpoint": str(SOURCE_V3_CKPT),
        "source_checkpoint_sha256": v3_src["sha256"],
        "baseline_v3_onnx_4mean_wer_pct": v3_onnx_4mean,
        "baseline_v3_onnx_by_split_wer_pct": v3_onnx_ref_wers,
        "bundle_sha256": bundle_sha,
        "spoken_corpus_manifest": manifest["totals"],
        "post_tokenization_leakage_audit": manifest["post_tokenization_leakage_audit"],
        "spoken_ft_training": ft_train_info,
        "wise_ft_val_only_sweep": wise_sweep,
        "selected_lambda_val_only": lam_star,
        "selected_lambda_pos_val_only": lam_pos_star,
        "onnx_exported_lambda": lam_onnx,
        "fp32_blind_evals": fp32_blind_evals,
        "rel_fkl_calibration": {
            "spoken_val_metrics": ev_rel_spoken,
            "calib_info": rel_dep,
            "extra_deployed_bytes": 0,
            "pytorch_rel_fkl_blind_4split_means": ev_pt_rel_pure["blind_4split_means"],
        },
        "onnx_bundle_w4a8": export_w4a8,
        "zero_pytorch_runtime_w4a8": {
            "zero_pytorch_verified": sub_w4a8["zero_pytorch_verified"],
            "ort_providers": sub_w4a8["ort_providers"],
            "max_pad_leak": sub_w4a8["max_pad_leak"],
            "n_unique_hyps": sub_w4a8["n_unique_hyps"],
            "full_bundle_score_sec": sub_w4a8["full_bundle_score_sec"],
            "cpu_latency": sub_w4a8["cpu_latency"],
        },
        "parity_64_real_hyps": parity,
        "onnx_w4a8_blind_2418_eval": {
            "val_only_tuning": tun_ort,
            "pure_neural_w4gram_0": ev_ort_pure,
            "hybrid_best": ev_ort_hyb,
            "paired_bootstrap_vs_v3_onnx": boot_ort_vs_v3,
            "using_5p_locked_weights": ev_ort_5p_locked,
            "paired_bootstrap_5p_locked_vs_v3_onnx": boot_ort_5p_vs_v3,
        },
        "scores_gz_path": str(ort_scores_gz),
        "promoted": promoted,
    }
    dump_json_strict(out_dir / "track_5r1_wise_onnx_report.json", report)
    print(f"=== Track 5R.1 DONE -> {out_dir / 'track_5r1_wise_onnx_report.json'} ===", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_track_5r1(seed=args.seed, steps=args.steps, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
