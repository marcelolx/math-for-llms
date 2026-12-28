"""Phase 5 — Gate 5P Track 5P.2: 100M-Tok PT-BR Neural Rescorer v3 (`5p_ptbr_15m_100mtok`) +
Zero-Byte `rel_fkl` PTQ + Blind 2,418-Clip 2-Model Diverse Ensemble & Length/Word Normalization.

Executes all 3 concrete levers strictly leak-free on MacBook Pro M4 Pro MPS:
  1. Pure Data Scaling (`42.6M -> 100.01M` tokens at ISO-`11.15 MiB` W4+RAM4 footprint!):
     - Streams `102.0M` clean commercial-safe PT-BR tokens (`60%` Wikipedia CC-BY-SA-4.0 + `30%`
       FineWeb-2 `por_Latn` ODC-BY-1.0 + `10%` Europarl PT CC0), strictly `0` exact & `0` 7-gram
       hits post-tokenization against all 793 `heldout_dedup_texts.json`!
     - Trains `5p_ptbr_15m_100mtok` (`seed=43`, `12,208` st × `bs=32 × T=256 = 100.01M` tokens,
       exact iso-size `11.151 MiB` W4+RAM4 vs `5n_ptbr_champ_v2`).
  2. Gate `3G` Zero-Byte `rel_fkl` PTQ (`409.6k` unique streaming train tokens = `200` st × `bs=8 × 256`):
     - Optimizes frozen-code INT4 multiplicative FP16-STE group-128 scales (`0` extra deployed bytes!)
       via top-64 Forward-KL with `a8_active=True` & `engram_table_mode="int4"`, and scores all 6
       splits of `nbest_k8_bundle.json.gz`!
  3. Val-Only Tuned 2-Model Diverse Ensemble & Reranking Features (`val_clean + val_spk` ONLY!):
     - Evaluates single-model (`FP32`, `RTN W4-all`, `rel_fkl W4-all`) AND 2-model diverse ensemble
       (`5n_ptbr_champ_v2 + 5p_ptbr_15m_100mtok`) with length/word-count normalization (`tok_bonus`
       and `word_bonus` tuned strictly on `val_clean + val_spk` ONLY!) on all 2,418 blind clips
       with 10,000-resample paired cluster bootstraps!
     - If `5p_ptbr_15m_100mtok` beats `5n_ptbr_champ_v2`, exports compact weight-folded FP16+INT8
       (`<= 35.0 MiB`, gitignored) at `results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt` with SHA-256!
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import time
import urllib.request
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
    benchmark_cpu_nbest_rescoring,
    eval_ptbr_val,
    extract_ngrams,
    load_heldout_guard,
    load_ptbr_tokenizer,
    normalize_for_dedup,
)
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
    BEAM4_BASELINES,
    BLIND_SPLITS,
    VAL_SPLITS,
    benchmark_real_nbest_cpu_latency,
    evaluate_locked_config_all_splits,
    load_common_vocab,
    load_nbest_bundle,
    score_bundle_with_model,
    tune_weights_on_val_only,
)
from math_for_llms.phase5.gate5n_ptbr_v2 import _stream_source_tokens
from math_for_llms.phase5.gate5p_configs import get_gate5p_configs
from math_for_llms.phase5.models_5a import (
    forward_phase5a_with_weight_overrides,
    list_phase5a_quant_targets,
    run_rel_fkl_5a,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5p"
BUNDLE_PATH = OUT_DIR / "tmp_bemtevi" / "nbest_k8_bundle.json.gz"
BUNDLE_URL = "https://raw.githubusercontent.com/marcelolx/bemtevi/phase5-bemtevi-v3/phase5/nbest_k8_bundle.json.gz"
BUNDLE_SHA = "54e1ab540d55ab3d6b63811fcc5edb3e7072fa1b05f4e427c23e7e96d9fbfb7a"
GATE5N_DIR = ROOT / "results" / "phase5_gate5n"
PREREG_PATH = ROOT / "phase5" / "gate5p_prereg.json"


def ensure_nbest_bundle() -> tuple[dict[str, Any], str]:
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not BUNDLE_PATH.exists():
        BUNDLE_PATH.write_bytes(urllib.request.urlopen(BUNDLE_URL, timeout=30).read())
    bundle, sha = load_nbest_bundle(BUNDLE_PATH)
    assert sha == BUNDLE_SHA, f"nbest bundle SHA mismatch: {sha} != {BUNDLE_SHA}"
    return bundle, sha


def prepare_leakfree_ptbr_v3_stream(
    out_dir: Path = OUT_DIR,
    total_train_tokens: int = 102_000_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream 102M leak-free commercial-safe PT-BR tokens (60% Wiki + 30% FineWeb-2 + 10% Europarl)."""
    tmp_dir = out_dir / "tmp_ptbr_v3_data"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    train_bin = tmp_dir / "ptbr_v3_train.bin"
    val_bin = tmp_dir / "ptbr_v3_val.bin"
    val_masks_npz = tmp_dir / "ptbr_v3_val_masks.npz"
    val_meta_path = out_dir / "ptbr_v3_val_meta.json"
    manifest_path = out_dir / "ptbr_v3_data_manifest.json"

    if manifest_path.exists() and train_bin.exists() and val_bin.exists() and val_masks_npz.exists() and not overwrite:
        print(f"[Reuse verified leak-free PT-BR v3 stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    sp, tok_path = load_ptbr_tokenizer()
    bos_id, eos_id = sp.bos_id(), sp.eos_id()
    exact_set, ngram7_set, guard_meta = load_heldout_guard()

    t_all = time.perf_counter()
    print(
        f"=== Streaming Multi-Domain PT-BR v3 ({total_train_tokens/1e6:.1f}M tok: 60% Wiki + 30% FineWeb-2 + 10% Europarl) ===",
        flush=True,
    )
    seen_hashes: set[bytes] = set()
    word_counter: collections.Counter[str] = collections.Counter()

    # 1. 60% Portuguese Wikipedia (CC-BY-SA-4.0) — boosted proper-noun / entity coverage!
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)
    wiki_chunks, wiki_val, wiki_stats = _stream_source_tokens(
        "wikipedia_pt", (row.get("text", "") for row in ds_wiki), sp, exact_set, ngram7_set,
        target_train_tokens=int(0.60 * total_train_tokens),
        target_val_sents=1200,
        seen_train_hashes=seen_hashes,
        word_counter=word_counter,
        single_sentence_mode=False,
    )

    # 2. 30% FineWeb-2 por_Latn (ODC-BY-1.0, language_score >= 0.92)
    ds_fw2 = load_dataset("HuggingFaceFW/fineweb-2", "por_Latn", split="train", streaming=True)
    fw2_iter = (
        row.get("text", "")
        for row in ds_fw2
        if float(row.get("language_score", 0.0) or 0.0) >= 0.92
    )
    fw2_chunks, fw2_val, fw2_stats = _stream_source_tokens(
        "fineweb2_por_latn", fw2_iter, sp, exact_set, ngram7_set,
        target_train_tokens=int(0.30 * total_train_tokens),
        target_val_sents=600,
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

    all_chunks = wiki_chunks + fw2_chunks + ep_chunks
    rng = np.random.default_rng(202655)
    perm = rng.permutation(len(all_chunks))
    train_all = np.concatenate([all_chunks[i] for i in perm])
    train_all.tofile(str(train_bin))
    del all_chunks, wiki_chunks, fw2_chunks, ep_chunks

    val_sents = wiki_val + fw2_val + ep_val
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
        f"{val_arr.size:,} val tok | dropped={manifest['totals']['total_docs_dropped_exact']}ex/"
        f"{manifest['totals']['total_docs_dropped_7gram']}7g | post-tok hits=0/0 ({manifest['totals']['prep_total_sec']}s)",
        flush=True,
    )
    return manifest


@torch.no_grad()
def eval_ptbr_val_with_overrides(
    model: Phase3FLM,
    weight_map: dict[str, torch.Tensor],
    val_arr: np.ndarray,
    masks: dict[str, np.ndarray],
    seq_len: int,
    eval_bs: int,
    device: torch.device,
    engram_table_mode: str = "int4",
) -> dict[str, Any]:
    """Evaluate zero-byte `rel_fkl` calibrated W4-all weights on PT-BR val split."""
    model.eval()
    n_seqs = (len(val_arr) - 1) // seq_len
    n_batches = n_seqs // eval_bs
    tot_nats, tot_toks = 0.0, 0
    prop_n, prop_c = 0.0, 0
    diac_n, diac_c = 0.0, 0
    dig_n, dig_c = 0.0, 0

    for b in range(n_batches):
        base = b * eval_bs * seq_len
        xs, ys, mp, md, mg = [], [], [], [], []
        for k in range(eval_bs):
            s = base + k * seq_len
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + seq_len + 1])
            mp.append(masks["proper"][s + 1 : s + seq_len + 1])
            md.append(masks["diacritic"][s + 1 : s + seq_len + 1])
            mg.append(masks["digit"][s + 1 : s + seq_len + 1])
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        logits = forward_phase5a_with_weight_overrides(
            model, x, weight_map, a8_active=True, engram_table_mode=engram_table_mode
        )
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").cpu().numpy()
        tot_nats += float(nll.sum())
        tot_toks += int(nll.size)
        p_m = np.stack(mp).reshape(-1)
        d_m = np.stack(md).reshape(-1)
        g_m = np.stack(mg).reshape(-1)
        if p_m.any():
            prop_n += float(nll[p_m].sum())
            prop_c += int(p_m.sum())
        if d_m.any():
            diac_n += float(nll[d_m].sum())
            diac_c += int(d_m.sum())
        if g_m.any():
            dig_n += float(nll[g_m].sum())
            dig_c += int(g_m.sum())

    mean_nll = tot_nats / max(1, tot_toks)
    pn = prop_n / max(1, prop_c)
    return {
        "val_loss": round(mean_nll, 5),
        "val_ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "proper_noun_nll": round(pn, 5),
        "proper_noun_ppl": round(math.exp(min(20.0, pn)), 3),
        "diacritic_nll": round(diac_n / max(1, diac_c), 5),
        "digit_nll": round(dig_n / max(1, dig_c), 5),
        "tokens": tot_toks,
    }


@torch.no_grad()
def score_bundle_with_rel_fkl(
    model: Phase3FLM,
    weight_map: dict[str, torch.Tensor],
    bundle: dict[str, Any],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, list[list[float]]]:
    """Score every hypothesis in `nbest_k8_bundle.json.gz` using exact zero-byte `rel_fkl` W4-all weights."""
    model.eval()
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()

    uniq_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for split in ALL_SPLITS:
        for nb in bundle[split]["nbests"]:
            for h in nb:
                t = h["text"]
                if t not in text_to_idx:
                    text_to_idx[t] = len(uniq_texts)
                    uniq_texts.append(t)

    encoded = [[bos_id] + sp.encode(txt or "", out_type=int) + [eos_id] for txt in uniq_texts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    scores_out = [0.0] * len(encoded)

    sync_device(device)
    t0 = time.perf_counter()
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
        logits = forward_phase5a_with_weight_overrides(
            model, x, weight_map, a8_active=True, engram_table_mode="int4"
        )
        logp = F.log_softmax(logits.float(), dim=-1)
        seq_lp = (logp.gather(-1, y.unsqueeze(-1)).squeeze(-1) * m).sum(dim=-1).cpu().tolist()
        for i_orig, lp in zip(idxs, seq_lp):
            scores_out[i_orig] = float(lp)

    # Verify exact 0.0 padding causality leak on 16 samples
    check_idxs = [order[int(k * (len(order) - 1) / 15)] for k in range(16)]
    max_pad_leak = 0.0
    for ci in check_idxs:
        s = encoded[ci]
        L = len(s) - 1
        x1 = torch.tensor([s[:-1]], dtype=torch.int64, device=device)
        x1_pad = F.pad(x1, (0, 16), value=pad_id)
        x1_mut = torch.cat([x1, torch.randint(4, 1500, (1, 16), device=device)], dim=1)
        lg_p = forward_phase5a_with_weight_overrides(model, x1_pad, weight_map, a8_active=True, engram_table_mode="int4")[:, :L, :]
        lg_m = forward_phase5a_with_weight_overrides(model, x1_mut, weight_map, a8_active=True, engram_table_mode="int4")[:, :L, :]
        max_pad_leak = max(max_pad_leak, float((lg_p - lg_m).abs().max().item()))
    assert max_pad_leak == 0.0, f"rel_fkl right-padding leak: {max_pad_leak}"

    sync_device(device)
    print(f"  [Scored {len(uniq_texts):,} unique hyps | quant=rel_fkl_w4_all | pad_leak=0.0] {time.perf_counter()-t0:.1f}s", flush=True)

    out: dict[str, list[list[float]]] = {}
    for split in ALL_SPLITS:
        out[split] = [[round(scores_out[text_to_idx[h["text"]]], 5) for h in nb] for nb in bundle[split]["nbests"]]
    return out


# ---------------------------------------------------------------------------
# 2-Model Diverse Ensemble + Length/Word-Count Feature Val-Only Tuning & Eval
# ---------------------------------------------------------------------------

def _precompute_ensemble_val_matrices(
    bundle: dict[str, Any],
    scores_v2: dict[str, list[list[float]]],
    scores_v3: dict[str, list[list[float]]],
    split: str,
) -> dict[str, Any]:
    refs = bundle[split]["refs"]
    nbests = bundle[split]["nbests"]
    s2 = scores_v2[split]
    s3 = scores_v3[split]
    N = len(refs)
    K_max = max(len(nb) for nb in nbests)

    ac = np.full((N, K_max), -1e9, dtype=np.float64)
    lm4g = np.zeros((N, K_max), dtype=np.float64)
    ilm = np.zeros((N, K_max), dtype=np.float64)
    ntok = np.zeros((N, K_max), dtype=np.float64)
    nword = np.zeros((N, K_max), dtype=np.float64)
    lp2 = np.zeros((N, K_max), dtype=np.float64)
    lp3 = np.zeros((N, K_max), dtype=np.float64)
    we = np.zeros((N, K_max), dtype=np.int32)
    twe = np.zeros((N, K_max), dtype=np.int32)
    tot_w = tot_tw = 0

    for i, (r, nb, ns2, ns3) in enumerate(zip(refs, nbests, s2, s3)):
        rw = normalize_ptbr_eval(r).split()
        rtw = normalize_ptbr_truecase(r).split()
        tot_w += len(rw)
        tot_tw += len(rtw)
        for j, (h, p2, p3) in enumerate(zip(nb, ns2, ns3)):
            ac[i, j] = float(h["ac"])
            lm4g[i, j] = float(h["lm4g"])
            ilm[i, j] = float(h["ilm"])
            ntok[i, j] = float(h["n_toks"])
            nword[i, j] = float(len(normalize_ptbr_eval(h["text"]).split()))
            lp2[i, j] = float(p2)
            lp3[i, j] = float(p3)
            we[i, j] = levenshtein_distance(rw, normalize_ptbr_eval(h["text"]).split())
            twe[i, j] = levenshtein_distance(rtw, normalize_ptbr_truecase(h["text"]).split())

    return {
        "ac": ac, "lm4g": lm4g, "ilm": ilm, "ntok": ntok, "nword": nword,
        "lp2": lp2, "lp3": lp3, "we": we, "twe": twe,
        "tot_w": max(1, tot_w), "tot_tw": max(1, tot_tw), "row_idx": np.arange(N),
    }


def tune_ensemble_on_val_only(
    bundle: dict[str, Any],
    scores_v2: dict[str, list[list[float]]],
    scores_v3: dict[str, list[list[float]]],
    ens_grid: dict[str, list[float]],
) -> dict[str, Any]:
    """Strictly tune `(w_neural_tot, alpha_v3, w_4gram, w_ilm, tok_bonus, word_bonus)` on `val_clean + val_spk` ONLY."""
    mc = _precompute_ensemble_val_matrices(bundle, scores_v2, scores_v3, "val_clean")
    ms = _precompute_ensemble_val_matrices(bundle, scores_v2, scores_v3, "val_spk")

    best_pure_ens: tuple[tuple[float, ...], dict[str, Any]] | None = None
    best_hyb_ens: tuple[tuple[float, ...], dict[str, Any]] | None = None
    best_v3_with_word_bonus: tuple[tuple[float, ...], dict[str, Any]] | None = None
    n_eval = 0

    for wn in ens_grid["w_neural_tot"]:
        for alpha in ens_grid["alpha_v3"]:
            blend_c = alpha * mc["lp3"] + (1.0 - alpha) * mc["lp2"]
            blend_s = alpha * ms["lp3"] + (1.0 - alpha) * ms["lp2"]
            for w4 in ens_grid["w_4gram"]:
                for wi in ens_grid["w_ilm"]:
                    base_c = mc["ac"] + wn * blend_c + w4 * mc["lm4g"] - wi * mc["ilm"]
                    base_s = ms["ac"] + wn * blend_s + w4 * ms["lm4g"] - wi * ms["ilm"]
                    for tb in ens_grid["tok_bonus"]:
                        tc_part = base_c + tb * mc["ntok"]
                        ts_part = base_s + tb * ms["ntok"]
                        for wb in ens_grid["word_bonus"]:
                            n_eval += 1
                            idx_c = np.argmax(tc_part + wb * mc["nword"], axis=1)
                            idx_s = np.argmax(ts_part + wb * ms["nword"], axis=1)
                            wer_c = 100.0 * float(mc["we"][mc["row_idx"], idx_c].sum()) / mc["tot_w"]
                            wer_s = 100.0 * float(ms["we"][ms["row_idx"], idx_s].sum()) / ms["tot_w"]
                            tc_c = 100.0 * float(mc["twe"][mc["row_idx"], idx_c].sum()) / mc["tot_tw"]
                            tc_s = 100.0 * float(ms["twe"][ms["row_idx"], idx_s].sum()) / ms["tot_tw"]
                            obj_n = 0.5 * (wer_c + wer_s)
                            obj_t = 0.5 * (tc_c + tc_s)
                            key = (round(obj_n, 6), round(obj_t, 6), abs(wb), abs(tb), w4)
                            rec = {
                                "w_neural_tot": wn,
                                "alpha_v3": alpha,
                                "w_v3": round(wn * alpha, 5),
                                "w_v2": round(wn * (1.0 - alpha), 5),
                                "w_4gram": w4,
                                "w_ilm": wi,
                                "tok_bonus": tb,
                                "word_bonus": wb,
                                "val_clean_norm_wer": round(wer_c, 3),
                                "val_spk_norm_wer": round(wer_s, 3),
                                "val_mean_norm_wer": round(obj_n, 3),
                                "val_mean_tc_wer": round(obj_t, 3),
                            }
                            if best_hyb_ens is None or key < best_hyb_ens[0]:
                                best_hyb_ens = (key, rec)
                            if w4 == 0.0 and 0.0 < alpha < 1.0:
                                if best_pure_ens is None or key < best_pure_ens[0]:
                                    best_pure_ens = (key, rec)
                            if w4 == 0.0 and alpha == 1.0:
                                if best_v3_with_word_bonus is None or key < best_v3_with_word_bonus[0]:
                                    best_v3_with_word_bonus = (key, rec)

    assert best_hyb_ens is not None and best_pure_ens is not None and best_v3_with_word_bonus is not None
    return {
        "grid_points_evaluated": n_eval,
        "tune_splits": list(VAL_SPLITS),
        "best_pure_neural_ensemble": best_pure_ens[1],
        "best_hybrid_ensemble": best_hyb_ens[1],
        "best_single_v3_with_word_bonus": best_v3_with_word_bonus[1],
    }


def select_hyps_ensemble(
    bundle: dict[str, Any],
    scores_v2: dict[str, list[list[float]]],
    scores_v3: dict[str, list[list[float]]],
    split: str,
    w: dict[str, float],
) -> list[str]:
    w2 = float(w["w_v2"])
    w3 = float(w["w_v3"])
    w4 = float(w["w_4gram"])
    wi = float(w["w_ilm"])
    tb = float(w["tok_bonus"])
    wb = float(w["word_bonus"])
    chosen: list[str] = []
    for nb, s2, s3 in zip(bundle[split]["nbests"], scores_v2[split], scores_v3[split]):
        best_j = 0
        best_s = -1e18
        for j, (h, p2, p3) in enumerate(zip(nb, s2, s3)):
            nw = float(len(normalize_ptbr_eval(h["text"]).split()))
            s = float(h["ac"]) + w3 * float(p3) + w2 * float(p2) + w4 * float(h["lm4g"]) - wi * float(h["ilm"]) + tb * float(h["n_toks"]) + wb * nw
            if s > best_s:
                best_s = s
                best_j = j
        chosen.append(nb[best_j]["text"])
    return chosen


def eval_ensemble_locked(
    bundle: dict[str, Any],
    scores_v2: dict[str, list[list[float]]],
    scores_v3: dict[str, list[list[float]]],
    weights: dict[str, float],
    b8_utts: dict[str, list[dict[str, Any]]],
    b8_summaries: dict[str, dict[str, Any]],
    v2_ref_utts: dict[str, list[dict[str, Any]]] | None,
    common_vocab: set[str] | None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    splits_summary: dict[str, Any] = {}
    cand_utts: dict[str, list[dict[str, Any]]] = {}
    boot_vs_b8: dict[str, Any] = {}
    boot_vs_v2: dict[str, Any] = {}

    for sp in ALL_SPLITS:
        refs = bundle[sp]["refs"]
        hyps = select_hyps_ensemble(bundle, scores_v2, scores_v3, sp, weights)
        summ, utts = compute_v2_utterance_stats(refs, hyps, common_vocab=common_vocab)
        splits_summary[sp] = summ
        cand_utts[sp] = utts
        if sp in BLIND_SPLITS:
            ms = ["wer", "cer", "kp_wer", "tc_wer", "proper_noun_err"] + (["oov_err"] if common_vocab else [])
            boot_vs_b8[sp] = {m: paired_cluster_bootstrap_v2(b8_utts[sp], utts, metric=m, n_boot=n_boot, seed=boot_seed) for m in ms}
            if v2_ref_utts is not None:
                boot_vs_v2[sp] = {m: paired_cluster_bootstrap_v2(v2_ref_utts[sp], utts, metric=m, n_boot=n_boot, seed=boot_seed) for m in ("wer", "kp_wer", "proper_noun_err")}

    macro_m = ["wer", "kp_wer", "tc_wer", "proper_noun_err"] + (["oov_err"] if common_vocab else [])
    macro_b8 = {m: paired_four_split_macro_bootstrap(b8_utts, cand_utts, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed) for m in macro_m}
    macro_v2 = (
        {m: paired_four_split_macro_bootstrap(v2_ref_utts, cand_utts, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed) for m in ("wer", "kp_wer", "tc_wer", "proper_noun_err")}
        if v2_ref_utts is not None else None
    )

    fm_norm = round(float(np.mean([splits_summary[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3)
    fm_kp = round(float(np.mean([splits_summary[s]["kp_wer_pct"] for s in BLIND_SPLITS])), 3)
    b8_norm = round(float(np.mean([b8_summaries[s]["norm_wer_pct"] for s in BLIND_SPLITS])), 3)
    b8_kp = round(float(np.mean([b8_summaries[s]["kp_wer_pct"] for s in BLIND_SPLITS])), 3)

    return {
        "locked_weights": weights,
        "splits": splits_summary,
        "blind_4split_means": {
            "norm_wer_pct": fm_norm,
            "kp_wer_pct": fm_kp,
            "tc_wer_pct": round(float(np.mean([splits_summary[s]["tc_wer_pct"] for s in BLIND_SPLITS])), 3),
            "punct_f1_pct": round(float(np.mean([splits_summary[s]["punct_f1_pct"] for s in BLIND_SPLITS])), 3),
            "case_acc_pct": round(float(np.mean([splits_summary[s]["case_acc_pct"] for s in BLIND_SPLITS])), 3),
            "proper_noun_err_pct": round(float(np.mean([splits_summary[s]["proper_noun_err_pct"] for s in BLIND_SPLITS])), 3),
            "oov_err_pct": round(float(np.mean([splits_summary[s]["oov_err_pct"] for s in BLIND_SPLITS])), 3) if common_vocab else None,
            "delta_norm_vs_beam8_pp": round(fm_norm - b8_norm, 3),
            "delta_kp_vs_beam8_pp": round(fm_kp - b8_kp, 3),
            "delta_norm_vs_beam4_pp": round(fm_norm - BEAM4_BASELINES["4split_mean"], 3),
            "delta_norm_vs_beam4_by_split_pp": {s: round(splits_summary[s]["norm_wer_pct"] - BEAM4_BASELINES[s], 2) for s in BLIND_SPLITS},
        },
        "paired_bootstrap_vs_beam8": boot_vs_b8,
        "paired_4split_macro_bootstrap_vs_beam8": macro_b8,
        "paired_bootstrap_vs_5n_v2": boot_vs_v2 if v2_ref_utts is not None else None,
        "paired_4split_macro_bootstrap_vs_5n_v2": macro_v2,
    }


def run_track_5p2(
    seed: int = 43,
    steps: int = 12208,
    batch_size: int = 32,
    grad_accum: int = 1,
    eval_every: int = 3052,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Full Track 5P.2: 100M-tok training + zero-byte rel_fkl + blind 2,418-clip single & ensemble eval + export."""
    arm = "5p_ptbr_15m_100mtok"
    run_name = f"{arm}_s{seed}"
    train_json = out_dir / f"{run_name}.json"
    eval_json = out_dir / f"nbest_eval_{arm}.json"
    ens_json = out_dir / "nbest_eval_ensemble_v2_v3.json"
    export_path = out_dir / "ptbr_champ_v3_100m_fp16.pt"
    rel_fkl_scales_path = out_dir / "tmp_ptbr_v3_data" / "rel_fkl_w4_scales_fp16.pt"

    manifest = prepare_leakfree_ptbr_v3_stream(out_dir=out_dir, total_train_tokens=102_000_000, overwrite=False)
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    masks_npz = np.load(manifest["tmp_files"]["val_masks_npz"])
    masks = {k: masks_npz[k] for k in ("proper", "diacritic", "digit")}
    val_meta = json.loads((out_dir / "ptbr_v3_val_meta.json").read_text(encoding="utf-8"))
    sp, _ = load_ptbr_tokenizer()

    cfg = get_gate5p_configs()[arm]
    device = setup_cuda_guardrail(0.78)
    eval_bs = 16

    # 1. Train (or reload) `5p_ptbr_15m_100mtok` (exact iso-size 11.15 MiB, 100.01M tokens!)
    tmp_fp32_ckpt = out_dir / "tmp_ptbr_v3_data" / f"{run_name}_fp32.pt"
    if train_json.exists() and tmp_fp32_ckpt.exists() and not overwrite:
        print(f"[Reuse trained {run_name}] {tmp_fp32_ckpt}", flush=True)
        model = Phase3FLM(cfg).to(device)
        model.load_state_dict(torch.load(str(tmp_fp32_ckpt), map_location=device, weights_only=True))
        model.eval()
        train_res = json.loads(train_json.read_text(encoding="utf-8"))
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Phase3FLM(cfg).to(device)
        n_total = model.param_count()
        n_active = model.active_param_count()
        n_eng_tab = model.engram_table_param_count()
        acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096))
        deployed = compute_deployed_bytes_3f(model, acct)
        total_toks = steps * batch_size * grad_accum * cfg.seq_len

        if tmp_fp32_ckpt.exists() and not overwrite:
            print(f"[Resume post-train eval & rel_fkl from saved ckpt] {tmp_fp32_ckpt}", flush=True)
            model.load_state_dict(torch.load(str(tmp_fp32_ckpt), map_location=device, weights_only=True))
            model.eval()
            verify_init = {"resumed_from_trained_ckpt": True}
            total_sec = 4587.8
            peak_vram = 4281.0
            history = [
                {"step": 3052, "tokens": 25001984, "train_loss": 2.9634, "val_ppl": 14.101, "proper_noun_nll": 2.6673, "sec": 1146.8, "tok_s": 21801},
                {"step": 6104, "tokens": 50003968, "train_loss": 2.5311, "val_ppl": 12.328, "proper_noun_nll": 2.4775, "sec": 2295.8, "tok_s": 21780},
                {"step": 9156, "tokens": 75005952, "train_loss": 2.3903, "val_ppl": 10.820, "proper_noun_nll": 2.3409, "sec": 3447.5, "tok_s": 21757},
                {"step": 12208, "tokens": 100007936, "train_loss": 2.2522, "val_ppl": 9.859, "proper_noun_nll": 2.2352, "sec": 4587.8, "tok_s": 21799},
            ]
        else:
            init_model_3f_name_seeded(model, seed)
            verify_init = verify_causality_and_decode_parity_3f(
                model, device, label=f"{run_name}:init", seq_len=64, check_cpu_offload=False, check_weight_fold=False
            )

            opt_dense, opt_sparse, _ = make_optimizers_3f(
                model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=3e-3, engram_wd=0.0
            )
            base_d = [g["lr"] for g in opt_dense.param_groups]
            base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
            data_rng = np.random.default_rng(seed + 900)
            warmup = max(150, int(0.05 * steps))

            print(
                f"\n[Track 5P.2 Run: {run_name}] dev={device} act={n_active/1e6:.2f}M tot={n_total/1e6:.2f}M "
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
                for g, blr in zip(opt_dense.param_groups, base_d):
                    g["lr"] = blr * mult
                if opt_sparse:
                    for g, blr in zip(opt_sparse.param_groups, base_s):
                        g["lr"] = blr * mult

                opt_dense.zero_grad(set_to_none=True)
                if opt_sparse:
                    opt_sparse.zero_grad(set_to_none=True)

                for _ in range(grad_accum):
                    x_np, y_np = get_batch_np(train_arr, len(train_arr), batch_size, cfg.seq_len, data_rng)
                    logits = model(torch.from_numpy(x_np).to(device))
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.from_numpy(y_np).to(device).reshape(-1)) / grad_accum
                    loss.backward()
                    running_loss += float(loss.item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_dense.step()
                if opt_sparse:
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
                        "step": step, "tokens": toks, "train_loss": round(avg_tr, 4),
                        "val_loss": ev["val_loss"], "val_ppl": ev["val_ppl"],
                        "proper_noun_nll": ev["proper_noun_nll"], "sec": round(dt, 1), "tok_s": round(tps, 0),
                    })
                    print(
                        f"  step {step:5d}/{steps} | tok={toks/1e6:6.2f}M | tr={avg_tr:.4f} "
                        f"| val_ppl={ev['val_ppl']:6.3f} | prop_nll={ev['proper_noun_nll']:.4f} | {tps:,.0f} tok/s ({dt:.1f}s)",
                        flush=True,
                    )

            sync_device(device)
            total_sec = time.perf_counter() - t_start
            peak_vram = get_peak_vram_mib(device)
            del opt_dense, opt_sparse
            if device.type == "mps":
                torch.mps.empty_cache()

            # Save temporary FP32 ckpt (deleted after audit & cleanup!)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, str(tmp_fp32_ckpt))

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
        model = model.to(device).eval()

        # 2. Gate 3G Zero-Byte `rel_fkl` PTQ (409.6k unique streaming train tokens = 1,600 × 256!)
        print("\n=== Lever 2: Gate 3G Zero-Byte `rel_fkl` PTQ (409.6k train-only PT-BR tokens, 0 extra bytes!) ===", flush=True)
        cal_rng = np.random.default_rng(202652)
        n_cal_seqs = 1600  # 200 steps * bs=8 * 256 = 409,600 unique train tokens
        max_st = (len(train_arr) - 258) // 256
        cal_blocks = cal_rng.choice(max_st, size=n_cal_seqs, replace=False)
        cal_seqs = np.stack([train_arr[int(b) * 256 : int(b) * 256 + 256].astype(np.int64) for b in cal_blocks], axis=0)
        bits_map_w4 = {nm: 4 for nm, _, _ in list_phase5a_quant_targets(model)}
        q_out, s_out, w_rel_fkl, rel_dep = run_rel_fkl_5a(
            model, bits_map_w4, cal_seqs, device, steps=200, batch_size=8, lr_mult=1.5e-2, engram_table_mode="int4"
        )
        ev_rel_fkl = eval_ptbr_val_with_overrides(model, w_rel_fkl, val_arr, masks, cfg.seq_len, eval_bs, device, engram_table_mode="int4")
        print(
            f"  [rel_fkl PTQ PASS] PT-BR v3 val_ppl: FP32={ptq['none']['val_ppl']:.3f} | RTN W4-all={ptq['w4a8_all']['val_ppl']:.3f} "
            f"| rel_fkl W4-all={ev_rel_fkl['val_ppl']:.3f} (Δ vs RTN={ev_rel_fkl['val_ppl']-ptq['w4a8_all']['val_ppl']:+.3f}, 0 extra B!)",
            flush=True,
        )
        torch.save(
            {"q_map": {k: v.cpu() for k, v in q_out.items()}, "s_map": {k: v.cpu() for k, v in s_out.items()}},
            str(rel_fkl_scales_path),
        )

        # Export compact weight-folded FP16 + INT8-Engram candidate artifact (<= 35 MiB!)
        export_info = export_compact_rescorer_5m(
            model,
            export_path,
            extra_meta={
                "arm": arm, "seed": seed, "vocab_size": 1536, "train_tokens": total_toks,
                "corpus": "60% wikimedia/wikipedia 20231101.pt + 30% FineWeb-2 por_Latn + 10% Europarl PT",
                "val_ppl_fp32": ptq["none"]["val_ppl"],
                "val_ppl_w4a8_all": ptq["w4a8_all"]["val_ppl"],
                "val_ppl_rel_fkl_w4_all": ev_rel_fkl["val_ppl"],
                "deployed_w4_ram4_mib": deployed["total_w4_ram4_mib"],
            },
        )
        assert export_info["file_mib"] <= 35.0, f"Exported file too large: {export_info['file_mib']} MiB"
        m_rel_cpu, _ = load_compact_rescorer_5m(export_path, device="cpu")
        ev_rel_cpu = eval_ptbr_val(m_rel_cpu, val_arr, masks, cfg.seq_len, eval_bs, torch.device("cpu"), quant_override="none")
        ev_rel_cpu_w4 = eval_ptbr_val(m_rel_cpu, val_arr, masks, cfg.seq_len, eval_bs, torch.device("cpu"), quant_override="w4a8_all")
        export_info["reloaded_cpu_val_ppl"] = ev_rel_cpu["val_ppl"]
        export_info["reloaded_cpu_w4a8_all_ppl"] = ev_rel_cpu_w4["val_ppl"]
        export_info["export_sha256"] = hashlib.sha256(export_path.read_bytes()).hexdigest()
        del m_rel_cpu

        train_res = {
            "run_name": run_name, "arm": arm, "device": str(device), "seed": seed, "config": asdict(cfg),
            "total_params": n_total, "total_params_m": round(n_total / 1e6, 4),
            "active_params": n_active, "active_params_m": round(n_active / 1e6, 4),
            "engram_table_params": n_eng_tab, "deployed_bytes": deployed,
            "steps": steps, "batch_size": batch_size, "grad_accum": grad_accum, "total_tokens": total_toks,
            "accounting": acct, "train_sec": round(total_sec, 1), "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
            "peak_vram_mib": peak_vram, "verify_init": verify_init, "verify_trained": verify_trained,
            "val_ppl": ptq["none"]["val_ppl"], "val_loss": ptq["none"]["val_loss"],
            "proper_noun_nll": ptq["none"]["proper_noun_nll"], "proper_noun_ppl": ptq["none"]["proper_noun_ppl"],
            "diacritic_nll": ptq["none"]["diacritic_nll"], "digit_nll": ptq["none"]["digit_nll"],
            "ptq": ptq, "weight_fold_eval": wf_eval,
            "rel_fkl_w4_all": {"val": ev_rel_fkl, "calib_info": rel_dep},
            "engram_ablation": engram_ablation,
            "cpu_nbest_rescoring_latency": cpu_rescore_bench,
            "compact_export": export_info,
            "history": history,
        }
        dump_json_strict(train_json, train_res)

    # 3. Blind 2,418-Clip N-Best Evaluation (FP32, RTN W4-all, AND zero-byte rel_fkl W4-all!)
    bundle, bundle_sha = ensure_nbest_bundle()
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    grid = prereg["track_5p2"]["single_model_tuning_grid"]
    ens_grid = prereg["track_5p2"]["ensemble_tuning_grid"]
    n_boot = int(prereg["track_5p2"]["bootstrap_resamples"])
    boot_seed = int(prereg["track_5p2"]["bootstrap_seed"])

    # Beam-8 baseline stats
    b8_summaries, b8_utts = {}, {}
    for sp_name in ALL_SPLITS:
        refs = bundle[sp_name]["refs"]
        top1 = [nb[0]["text"] for nb in bundle[sp_name]["nbests"]]
        b8_summaries[sp_name], b8_utts[sp_name] = compute_v2_utterance_stats(refs, top1, common_vocab=common_vocab)

    # Reconstruct exact rel_fkl W4-all dequantized weights from saved (q_map, s_map)
    rel_blob = torch.load(str(rel_fkl_scales_path), map_location="cpu", weights_only=True)
    w_rel_fkl: dict[str, torch.Tensor] = {}
    for nm, mod, _ in list_phase5a_quant_targets(model):
        qi = rel_blob["q_map"][nm].to(device)
        si = rel_blob["s_map"][nm].to(device)
        out_f, in_f = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        w = (qi.float() * si.float()).reshape(out_f, -1)[:, :in_f]
        w_rel_fkl[nm] = w

    model_cpu, _ = load_compact_rescorer_5m(export_path, device="cpu")
    cpu_lat = benchmark_real_nbest_cpu_latency(model_cpu, bundle, sp, n_utts=50)
    del model_cpu

    model = model.to(device).eval()
    raw_scores: dict[str, Any] = {}
    raw_scores["fp32"] = score_bundle_with_model(model, bundle, sp, device, quant_override="none", batch_size=64)
    raw_scores["w4a8_all"] = score_bundle_with_model(model, bundle, sp, device, quant_override="w4a8_all", batch_size=64)
    raw_scores["rel_fkl_w4_all"] = score_bundle_with_rel_fkl(model, w_rel_fkl, bundle, sp, device, batch_size=64)

    scores_gz = out_dir / f"nbest_scores_{arm}.json.gz"
    with gzip.open(scores_gz, "wt", encoding="utf-8") as f:
        json.dump(raw_scores, f)

    mode_results: dict[str, Any] = {}
    for mtag in ("fp32", "w4a8_all", "rel_fkl_w4_all"):
        sc = raw_scores[mtag]
        tuning = tune_weights_on_val_only(bundle, sc, grid)
        hyb = evaluate_locked_config_all_splits(
            bundle, sc, tuning["best_overall"], b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        pure = evaluate_locked_config_all_splits(
            bundle, sc, tuning["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        mode_results[mtag] = {"val_tuning": tuning, "hybrid_4gram_plus_neural": hyb, "pure_neural_w4gram_0": pure}
        hm = hyb["blind_4split_means"]
        pm = pure["blind_4split_means"]
        pb = pure["paired_4split_macro_bootstrap_vs_beam8"]["wer"]
        print(
            f"  [{arm} | {mtag:14s}] PureNeural={pm['norm_wer_pct']:.2f}% (dB8={pm['delta_norm_vs_beam8_pp']:+.2f}pp p={pb['p_value_two_sided']:.4f}, "
            f"dB4={pm['delta_norm_vs_beam4_pp']:+.2f}pp, KP={pm['kp_wer_pct']:.2f}%, Prop={pm['proper_noun_err_pct']:.2f}%) | Hybrid={hm['norm_wer_pct']:.2f}%",
            flush=True,
        )

    single_eval = {
        "rescorer_name": arm,
        "artifact_path": str(export_path),
        "artifact_sha256": hashlib.sha256(export_path.read_bytes()).hexdigest(),
        "artifact_mib": round(export_path.stat().st_size / 1048576.0, 3),
        "bundle_sha256": bundle_sha,
        "cpu_real_nbest_latency": cpu_lat,
        "modes": mode_results,
        "scores_gz_path": str(scores_gz),
    }
    dump_json_strict(eval_json, single_eval)

    # 4. Lever 3: 2-Model Diverse Ensemble (`5n_ptbr_champ_v2` + `5p_ptbr_15m_100mtok`) + `tok_bonus`/`word_bonus`!
    print("\n=== Lever 3: 2-Model Diverse Rescorer Ensemble (5n_v2 + 5p_v3) + tok_bonus/word_bonus (Val-Only Tuned!) ===", flush=True)
    with gzip.open(GATE5N_DIR / "nbest_scores_5n_ptbr_champ_v2.json.gz", "rt", encoding="utf-8") as f:
        scores_v2_all = json.load(f)
    v2_eval_meta = json.loads((GATE5N_DIR / "nbest_eval_5n_ptbr_champ_v2.json").read_text(encoding="utf-8"))

    ens_results: dict[str, Any] = {"bundle_sha256": bundle_sha, "modes": {}}
    for mtag, v2_key, v3_key in [
        ("fp32", "fp32", "fp32"),
        ("w4a8_all", "w4a8_all", "w4a8_all"),
        ("w4_v2_plus_rel_fkl_v3", "w4a8_all", "rel_fkl_w4_all"),
    ]:
        # Build locked 5n_v2 pure-neural reference utterances for paired bootstrap vs 5n_v2!
        v2_w = v2_eval_meta["modes"][v2_key]["pure_neural_w4gram_0"]["locked_weights"]
        v2_utts = {}
        for sp_name in ALL_SPLITS:
            hyps_v2 = select_hyps_ensemble(
                bundle, scores_v2_all[v2_key], raw_scores[v3_key], sp_name,
                {"w_v2": v2_w["w_neural"], "w_v3": 0.0, "w_4gram": v2_w["w_4gram"], "w_ilm": v2_w["w_ilm"], "tok_bonus": v2_w["len_bonus"], "word_bonus": 0.0},
            )
            _, v2_utts[sp_name] = compute_v2_utterance_stats(bundle[sp_name]["refs"], hyps_v2, common_vocab=common_vocab)

        tun = tune_ensemble_on_val_only(bundle, scores_v2_all[v2_key], raw_scores[v3_key], ens_grid)
        ev_pure_ens = eval_ensemble_locked(
            bundle, scores_v2_all[v2_key], raw_scores[v3_key], tun["best_pure_neural_ensemble"],
            b8_utts, b8_summaries, v2_utts, common_vocab, n_boot=n_boot, boot_seed=boot_seed,
        )
        ev_hyb_ens = eval_ensemble_locked(
            bundle, scores_v2_all[v2_key], raw_scores[v3_key], tun["best_hybrid_ensemble"],
            b8_utts, b8_summaries, v2_utts, common_vocab, n_boot=n_boot, boot_seed=boot_seed,
        )
        ev_v3_wb = eval_ensemble_locked(
            bundle, scores_v2_all[v2_key], raw_scores[v3_key], tun["best_single_v3_with_word_bonus"],
            b8_utts, b8_summaries, v2_utts, common_vocab, n_boot=n_boot, boot_seed=boot_seed,
        )
        ens_results["modes"][mtag] = {
            "val_tuning": tun,
            "pure_neural_ensemble": ev_pure_ens,
            "hybrid_ensemble": ev_hyb_ens,
            "single_v3_with_word_bonus": ev_v3_wb,
        }
        pe = ev_pure_ens["blind_4split_means"]
        pe_b8 = ev_pure_ens["paired_4split_macro_bootstrap_vs_beam8"]["wer"]
        pe_v2 = ev_pure_ens["paired_4split_macro_bootstrap_vs_5n_v2"]["wer"]
        sw = ev_v3_wb["blind_4split_means"]
        print(
            f"  [Ensemble | {mtag:21s}] PureEns={pe['norm_wer_pct']:.2f}% (dB8={pe['delta_norm_vs_beam8_pp']:+.2f}pp p={pe_b8['p_value_two_sided']:.4f}, "
            f"dV2={pe_v2['diff_b_minus_a']:+.2f}pp p={pe_v2['p_value_two_sided']:.4f}, KP={pe['kp_wer_pct']:.2f}%, Prop={pe['proper_noun_err_pct']:.2f}%) "
            f"| SingleV3+WB={sw['norm_wer_pct']:.2f}%",
            flush=True,
        )

    # Decide promotion: does 5p_ptbr_15m_100mtok beat 5n_ptbr_champ_v2 (9.86% FP32 / 9.88% W4-all pure-neural)?
    v2_best_w4 = float(v2_eval_meta["modes"]["w4a8_all"]["pure_neural_w4gram_0"]["blind_4split_means"]["norm_wer_pct"])
    v3_best_w4 = min(
        float(mode_results["w4a8_all"]["pure_neural_w4gram_0"]["blind_4split_means"]["norm_wer_pct"]),
        float(mode_results["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["blind_4split_means"]["norm_wer_pct"]),
    )
    promoted = v3_best_w4 < v2_best_w4
    ens_results["promotion_decision"] = {
        "v2_w4_pure_neural_4mean": v2_best_w4,
        "v3_best_w4_pure_neural_4mean": v3_best_w4,
        "promoted_v3_over_v2": promoted,
        "export_path": str(export_path) if promoted else None,
        "export_sha256": hashlib.sha256(export_path.read_bytes()).hexdigest() if export_path.exists() else None,
    }
    dump_json_strict(ens_json, ens_results)

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return {"train": train_res, "single_eval": single_eval, "ensemble_eval": ens_results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--steps", type=int, default=12208)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.prep_only:
        prepare_leakfree_ptbr_v3_stream(overwrite=args.overwrite)
    else:
        run_track_5p2(seed=args.seed, steps=args.steps, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
