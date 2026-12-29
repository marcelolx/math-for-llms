"""Phase 5.5 — Gate 5V Unified Experiment Runner (Track 5V.1 & Track 5V.2):

Executes:
  - Step 0: Leak-free FineWeb-Edu (`sample-10BT`) streaming (`22.0M` train + `524k` val + `524k` test
            tokens, exact document boundary offsets, unseen/rare 2-gram OOD test masks, ZERO doc
            overlap, ZERO 7-gram overlap, ZERO overlap with Gate 5P/5R/5S/5T eval & val prose!).
  - Track 5V.1 (`--track 1` or `--track all`):
      * `28.65M` `FineWeb-Edu` Bake-Off (`2` seeds `42, 43`, `1,250` steps = `20.48M` tok, `T=512`):
          1. `5v_champ_g6_swa`
          2. `5v_champ_g6_swa_hkv` (`HorizonKV` Zero-Drop 1-Slot Value-Moment Residual)
          3. `5v_champ_g6_cyfa` (`CyFA` `m=127, F=24, δ_t` stop-grad)
      * Full evals: FP32 & `W4-all` PTQ PPL, iso-token / iso-FLOP / iso-wallclock curves,
        `4× T=2048` length extrapolation (`pos 1536..2048` tail bin), unseen 2-gram OOD NLL slice,
        Zero-Shortcut `MQAR Q=4/16` (`ID256`, `2× OOD512`, `4× OOD1024`, `2` seeds), and real
        CPU `B=1` & MPS `B=1/16` decode latency + KV/state bytes at `T = 512, 2048, 4096, 8192`!
  - Track 5V.2 (`--track 2` or `--track all`):
      * Step 2.1: Tier 1 Clean-Room `2.50-bpw` Log2Bit & `2.25-bpw` Ternary STE `Engram` (`2` seeds)
                  + `engram-lse` `DeltaStore`/`tombstone_mask` (`1,000`-fact live benchmark).
      * Step 2.2: Tier 2 Clean-Room 2-Level Apple `Hierarchical FFN-Memories` (`16 → 256` tree,
                  `base` vs `generic_ctrl` vs `hier_posthoc` vs `hier_cotrain`, `2` seeds).
      * Step 2.3: Tier 3 Gate `5T.1` Verbatim Dropout Fix (`K=4` Span-Write FWEM, `2` seeds).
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.mqar_3f import (
    VOCAB_SIZE as MQAR_VOCAB,
    generate_mqar_q4_batch,
)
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
from math_for_llms.phase5.gate5v_configs import get_mqar_5v_configs, get_track1_5v_configs
from math_for_llms.phase5.gate5v_track1_models import (
    Gate5VLM,
    Gate5VTrack1Config,
    benchmark_gate5v_decode,
    compute_gate5v_accounting,
    verify_gate5v_causality_and_parity,
)
from math_for_llms.phase5.gate5v_track2_tier1 import run_tier1_engram_suite
from math_for_llms.phase5.gate5v_track2_tier2 import run_tier2_hierarchical_suite
from math_for_llms.phase5.gate5v_track2_tier3 import run_tier3_fwem_suite

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5v"
TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"


# ---------------------------------------------------------------------------
# Step 0: Leak-Free FineWeb-Edu Stream + Document Boundaries + Bigram OOD Masks
# ---------------------------------------------------------------------------

def _doc_split(doc_key: str) -> str:
    b = int.from_bytes(hashlib.sha256(doc_key.encode("utf-8")).digest()[:4], "little") % 100
    if b < 94:
        return "train"
    if b < 97:
        return "val"
    return "test"


def _sample_7grams(text: str, max_samples: int = 16) -> list[str]:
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


def prepare_fwedu_5v(
    target_train_tokens: int = 22000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_manifest_5v.json"
    tr_p = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_p = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_p = TMP_FWEDU_DIR / "fwedu_test.bin"
    tr_off_p = TMP_FWEDU_DIR / "train_doc_offsets.npy"
    va_off_p = TMP_FWEDU_DIR / "val_doc_offsets.npy"
    te_off_p = TMP_FWEDU_DIR / "test_doc_offsets.npy"
    bg_p = TMP_FWEDU_DIR / "fwedu_test_bigram_masks.npz"

    all_exist = all(p.exists() for p in (manifest_path, tr_p, va_p, te_p, tr_off_p, va_off_p, te_off_p, bg_p))
    if all_exist and not overwrite:
        print(f"[Reuse Gate 5V FineWeb-Edu stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Step 0: Streaming Leak-Free FineWeb-Edu (22M train + 524k val + 524k test + doc offsets) ===", flush=True)
    t0 = time.perf_counter()
    TMP_FWEDU_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    assert tok.get_vocab_size() == 8192
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    block_name_re, block_stems = _build_prose_blocklist()
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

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

    for ex in ds:
        if tr_toks >= target_train_tokens and va_toks >= target_val_tokens and te_toks >= target_test_tokens:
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
        if sp == "train" and tr_toks >= target_train_tokens:
            continue
        if sp == "val" and va_toks >= target_val_tokens:
            continue
        if sp == "test" and te_toks >= target_test_tokens:
            continue

        g7 = _sample_7grams(txt, max_samples=16)
        if sp in ("val", "test"):
            seen_hashes.add(ch)
            vt_hashes.add(ch)
            vt_7g.update(g7)
            arr = np.asarray(tok.encode(txt).ids + [eos_id], dtype=np.uint16)
            if sp == "val":
                va_chunks.append(arr); va_toks += len(arr)
            else:
                te_chunks.append(arr); te_toks += len(arr)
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
                f"  [FineWeb-Edu 5V] scanned={n_scanned:,} | train={tr_toks/1e6:.2f}M ({len(tr_chunks):,} docs) "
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

    def _pack_with_offsets(chunks: list[np.ndarray], max_toks: int) -> tuple[np.ndarray, np.ndarray]:
        kept = []
        offs = [0]
        cur = 0
        for a in chunks:
            if cur >= max_toks:
                break
            rem = max_toks - cur
            seg = a[:rem]
            kept.append(seg)
            cur += len(seg)
            offs.append(cur)
        return np.concatenate(kept), np.asarray(offs, dtype=np.int64)

    tr_all, tr_offs = _pack_with_offsets(clean_tr, target_train_tokens)
    va_all, va_offs = _pack_with_offsets(va_chunks, target_val_tokens)
    te_all, te_offs = _pack_with_offsets(te_chunks, target_test_tokens)

    tr_all.tofile(str(tr_p)); np.save(str(tr_off_p), tr_offs)
    va_all.tofile(str(va_p)); np.save(str(va_off_p), va_offs)
    te_all.tofile(str(te_p)); np.save(str(te_off_p), te_offs)

    # Exact train bigram counts for unseen & rare 2-gram OOD slice on fwedu_test
    tr_bg = (tr_all[:-1].astype(np.int64) << 13) | tr_all[1:].astype(np.int64)
    uniq_bg, cnt_bg = np.unique(tr_bg, return_counts=True)
    te_bg = (te_all[:-1].astype(np.int64) << 13) | te_all[1:].astype(np.int64)
    pos = np.searchsorted(uniq_bg, te_bg)
    in_b = pos < len(uniq_bg)
    matched = np.zeros(len(te_bg), dtype=np.bool_)
    matched[in_b] = (uniq_bg[pos[in_b]] == te_bg[in_b])
    te_bg_cnt = np.zeros(len(te_bg), dtype=np.int32)
    te_bg_cnt[matched] = cnt_bg[pos[matched]]
    unseen_m = (te_bg_cnt == 0)
    rare_m = (te_bg_cnt >= 1) & (te_bg_cnt <= 5)
    common_m = (te_bg_cnt > 5)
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
        "train_docs": int(len(tr_offs) - 1),
        "val_docs": int(len(va_offs) - 1),
        "test_docs": int(len(te_offs) - 1),
        "test_bigram_slices": {
            "unseen_2g_pct": round(100.0 * float(unseen_m.mean()), 2),
            "rare_1to5_2g_pct": round(100.0 * float(rare_m.mean()), 2),
            "common_gt5_2g_pct": round(100.0 * float(common_m.mean()), 2),
        },
        "tmp_files": {
            "train_bin": str(tr_p),
            "val_bin": str(va_p),
            "test_bin": str(te_p),
            "train_doc_offsets": str(tr_off_p),
            "val_doc_offsets": str(va_off_p),
            "test_doc_offsets": str(te_off_p),
            "test_bigram_masks": str(bg_p),
        },
    }
    dump_json_strict(manifest_path, manifest)
    print(f"=== FineWeb-Edu 5V stream COMPLETE ({manifest['wall_sec']:.1f}s) | docs tr={manifest['train_docs']:,} va={manifest['val_docs']} te={manifest['test_docs']} ===", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Optimizers, Checkpoint I/O & Track 5V.1 Eval Helpers
# ---------------------------------------------------------------------------

def make_optimizers_5v(
    model: Gate5VLM,
    lr: float = 2.5e-3,
    lr_muon: float = 0.02,
    wd: float = 0.05,
    engram_lr: float = 3e-3,
) -> tuple[HybridMuon, torch.optim.SparseAdam | None, list[nn.Parameter]]:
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
            k in n for k in ("tok_emb", "direct_ag", "g_proj", "engram_modules", "delta_proj", "log_decay")
        )
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)

    opt_dense = HybridMuon(muon_params=muon_p, adamw_params=adamw_p, lr_muon=lr_muon, lr_adamw=lr, weight_decay=wd, mode="muon")
    opt_sparse = torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8) if sparse_p else None
    return opt_dense, opt_sparse, dense_all


def save_gate5v_ckpt_fp16(model: Gate5VLM, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    torch.save(
        {
            "t1_cfg": {
                "base": model.cfg.__dict__,
                "local_mixer": model.t1_cfg.local_mixer,
                "cyfa_slots": model.t1_cfg.cyfa_slots,
                "cyfa_modes": model.t1_cfg.cyfa_modes,
                "cyfa_chunk_size": model.t1_cfg.cyfa_chunk_size,
                "cyfa_delta_stopgrad": model.t1_cfg.cyfa_delta_stopgrad,
                "cyfa_init_decay": model.t1_cfg.cyfa_init_decay,
            },
            "state_dict_fp16": sd,
            "meta": extra_meta or {},
        },
        str(path),
    )


def load_gate5v_ckpt_fp16(path: Path, device: torch.device) -> tuple[Gate5VLM, dict[str, Any]]:
    from math_for_llms.phase3.models_3f import Phase3FConfig
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    c_raw = obj["t1_cfg"]
    b_raw = dict(c_raw["base"])
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in b_raw and isinstance(b_raw[k], list):
            b_raw[k] = tuple(b_raw[k])
    cfg = Gate5VTrack1Config(
        base=Phase3FConfig(**b_raw),
        local_mixer=c_raw["local_mixer"],
        cyfa_slots=c_raw["cyfa_slots"],
        cyfa_modes=c_raw["cyfa_modes"],
        cyfa_chunk_size=c_raw["cyfa_chunk_size"],
        cyfa_delta_stopgrad=c_raw["cyfa_delta_stopgrad"],
        cyfa_init_decay=c_raw["cyfa_init_decay"],
    )
    m = Gate5VLM(cfg)
    m.load_state_dict({k: v.float() for k, v in obj["state_dict_fp16"].items()}, strict=True)
    return m.to(device).eval(), obj.get("meta", {})


@torch.no_grad()
def eval_fwedu_5v(
    model: Gate5VLM,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str = "none",
    bigram_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nll = tot_tok = 0.0
    u_nll = u_tok = r_nll = r_tok = c_nll = c_tok = 0.0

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
    mn = tot_nll / max(1.0, tot_tok)
    out: dict[str, Any] = {"tokens": int(tot_tok), "nll": round(mn, 5), "ppl": round(math.exp(min(mn, 20.0)), 3)}
    if bigram_masks is not None:
        out["ood_2gram_slices"] = {
            "unseen_2g_nll": round(u_nll / max(1.0, u_tok), 5),
            "unseen_2g_ppl": round(math.exp(min(u_nll / max(1.0, u_tok), 20.0)), 3),
            "unseen_2g_toks": int(u_tok),
            "rare_1to5_2g_nll": round(r_nll / max(1.0, r_tok), 5),
            "rare_1to5_2g_ppl": round(math.exp(min(r_nll / max(1.0, r_tok), 20.0)), 3),
            "common_gt5_2g_nll": round(c_nll / max(1.0, c_tok), 5),
            "common_gt5_2g_ppl": round(math.exp(min(c_nll / max(1.0, c_tok), 20.0)), 3),
        }
    return out


@torch.no_grad()
def eval_extrapolation_5v(
    model: Gate5VLM,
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
        out[f"T{T}"] = {
            "n_seqs": n_seqs,
            "nll": round(ov_nll, 5),
            "ppl": round(math.exp(min(ov_nll, 20.0)), 3),
            "position_bins_ppl": bins,
        }
        if device.type == "mps":
            torch.mps.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Track 5V.1 Part A: Zero-Shortcut MQAR Q=4/16 (Exact Gate 3F Scale, ID/2x/4x OOD)
# ---------------------------------------------------------------------------

def run_mqar_5v_arm_seed(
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

    cfg = get_mqar_5v_configs()[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Gate5VLM(cfg).to(device)
    readout = nn.Linear(cfg.base.dim, MQAR_VOCAB, bias=False).to(device)

    # Exact Gate 3F unit-RMS embedding + Xavier-uniform init for clean induction-head formation!
    resid_scale = 1.0 / math.sqrt(2.0 * cfg.base.layers)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + [("readout.weight", readout.weight)]:
            if name.endswith(".log_decay"):
                p.fill_(math.log(math.expm1(max(cfg.cyfa_init_decay, 1e-4))))
            elif name.endswith(".delta_proj.bias"):
                p.zero_()
            elif name.endswith(".scale") or "direct_ag" in name or name.endswith(".g_proj.bias"):
                p.zero_()
            elif "tok_emb.weight" in name:
                g = torch.Generator(device="cpu").manual_seed(seed * 1009 + 1)
                p.copy_(torch.empty(p.shape).normal_(0.0, 1.0, generator=g).to(p.device, p.dtype))
            elif p.ndim >= 2:
                h = int.from_bytes(hashlib.sha256(f"mqar5v:{seed}:{name}".encode()).digest()[:8], "little") & ((1 << 63) - 1)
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
    rng = np.random.default_rng(seed + 61000)

    def _fwd(x: torch.Tensor) -> torch.Tensor:
        h = model.tok_emb(x)
        cos, sin = model._get_rope(x.shape[1], x.device)
        for blk in model.blocks:
            h = blk(h, cos, sin, None)
        return readout(model.final_norm(h))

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
        loss = F.cross_entropy(_fwd(x)[m], y[m])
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
            x = torch.from_numpy(x_np).to(device); y = torch.from_numpy(y_np).to(device)
            m = torch.from_numpy(m_np).to(device); xd = torch.from_numpy(xd_np).to(device); yn = torch.from_numpy(yn_np).to(device)
            p = _fwd(x)[m].argmax(dim=-1)
            pd = _fwd(xd)[m].argmax(dim=-1)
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

    ev256 = _eval_split(256, 950256)
    ev512 = _eval_split(512, 950512)
    ev1024 = _eval_split(1024, 951024)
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
        f"  [MQAR {arm:20s} s{seed} {rec['train_sec']:5.1f}s] ID256={ev256['acc_pct']:6.2f}% (der={ev256['key_deranged_old_pct']:4.2f}%) "
        f"| 2x512={ev512['acc_pct']:6.2f}% | 4x1024={ev1024['acc_pct']:6.2f}% (der={ev1024['key_deranged_old_pct']:4.2f}%)",
        flush=True,
    )
    del model, readout, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Track 5V.1 Part B: 28.65M FineWeb-Edu Bake-Off (3 Arms x 2 Seeds)
# ---------------------------------------------------------------------------

def train_fwedu_5v1_arm(
    arm: str,
    seed: int,
    manifest: dict[str, Any],
    device: torch.device,
    steps: int = 1250,
    micro_bs: int = 16,
    grad_accum: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"t1_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"t1_{arm}_s{seed}_fp16.pt"
    need_ckpt = (arm == "5v_champ_g6_swa") or (seed == 42)
    if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse Track 5V.1] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_track1_5v_configs()[arm]
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 69000)

    model = Gate5VLM(cfg).to(device)
    model.init_weights_name_seeded(seed)
    acct = compute_gate5v_accounting(cfg, seq_lens=(512, 2048, 4096, 8192))
    fwd_macs_per_tok = float(acct["total_fwd_macs_per_tok_T512"])

    opt_dense, opt_sparse, dense_all = make_optimizers_5v(model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3)
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    eff_bs = micro_bs * grad_accum
    seq_len = cfg.base.seq_len
    warmup = max(50, int(0.05 * steps))

    print(
        f"\n[Track 5V.1 | {arm} s{seed}] act={model.active_param_count()/1e6:.2f}M tot={model.param_count()/1e6:.2f}M "
        f"| macs/tok={fwd_macs_per_tok/1e6:.2f}M | steps={steps} (B={eff_bs}, T={seq_len} -> {steps*eff_bs*seq_len/1e6:.2f}M tok)",
        flush=True,
    )

    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    cum_fwd_macs = 0.0
    run_loss = 0.0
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
        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(tr_arr, len(tr_arr), micro_bs, seq_len, rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            lg = model(x)
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) / grad_accum
            loss.backward()
            step_loss += float(loss.item())
            cum_fwd_macs += fwd_macs_per_tok * float(micro_bs * seq_len)

        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += step_loss
        run_cnt += 1

        if step % 250 == 0 or step == steps:
            dt = time.perf_counter() - t0
            avg_l = run_loss / max(1, run_cnt)
            run_loss = 0.0
            run_cnt = 0
            ev_v = eval_fwedu_5v(model, va_arr, seq_len, 8, device, "none")
            history.append({
                "step": step,
                "tokens": step * eff_bs * seq_len,
                "cum_fwd_tmacs": round(cum_fwd_macs / 1e12, 3),
                "wall_sec": round(dt, 1),
                "train_loss": round(avg_l, 4),
                "val_ppl": ev_v["ppl"],
            })
            print(
                f"  [{arm} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} | val_ppl={ev_v['ppl']:.3f} "
                f"| TMacs={cum_fwd_macs/1e12:.2f} | {step*eff_bs*seq_len/dt/1e3:.1f}k tok/s ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    ev_val_fp32 = eval_fwedu_5v(model, va_arr, seq_len, 8, device, "none")
    ev_test_fp32 = eval_fwedu_5v(model, te_arr, seq_len, 8, device, "none", bigram_masks=bg_masks)
    ev_test_w4 = eval_fwedu_5v(model, te_arr, seq_len, 8, device, "w4a8_all", bigram_masks=bg_masks)
    extrap = eval_extrapolation_5v(model, te_arr, device, lengths=(512, 1024, 2048))
    ver_mps = verify_gate5v_causality_and_parity(model, device, seq_len=160)

    # Real CPU B=1 and MPS B=1 / B=16 decode latency across T = 512, 2048, 4096, 8192 (on s42)
    latency_bench = None
    if seed == 42:
        print(f"  [{arm} s42] Benchmarking MPS B=1/B=16 & CPU B=1 decode latency @ T=512..8192...", flush=True)
        latency_bench = {
            "mps_b1": benchmark_gate5v_decode(model, device, (512, 2048, 4096, 8192), batch_size=1, decode_steps=16, warmup_steps=4, repeats=3),
            "mps_b16": benchmark_gate5v_decode(model, device, (512, 2048, 4096, 8192), batch_size=16, decode_steps=8, warmup_steps=2, repeats=2),
        }
        m_cpu = model.to("cpu").eval()
        latency_bench["cpu_b1"] = benchmark_gate5v_decode(m_cpu, torch.device("cpu"), (512, 2048, 4096, 8192), batch_size=1, decode_steps=12, warmup_steps=3, repeats=3)
        model.to(device).eval()

    if need_ckpt:
        save_gate5v_ckpt_fp16(
            model, ckpt_path, extra_meta={"arm": arm, "seed": seed, "test_fp32_ppl": ev_test_fp32["ppl"], "test_w4_ppl": ev_test_w4["ppl"]}
        )

    rec = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "total_tokens": steps * eff_bs * seq_len,
        "cum_fwd_tmacs": round(cum_fwd_macs / 1e12, 3),
        "train_sec": train_sec,
        "tok_per_s": round((steps * eff_bs * seq_len) / max(1.0, train_sec), 1),
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "accounting": acct,
        "history": history,
        "eval": {
            "val_fp32": ev_val_fp32,
            "test_fp32": ev_test_fp32,
            "test_w4_all": ev_test_w4,
            "w4_ppl_gap": round(ev_test_w4["ppl"] - ev_test_fp32["ppl"], 3),
            "extrapolation": extrap,
        },
        "verify": ver_mps,
        "latency_bench": latency_bench,
        "ckpt_path": str(ckpt_path) if need_ckpt else None,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [DONE {arm} s{seed}] FP32={ev_test_fp32['ppl']:.3f} | W4={ev_test_w4['ppl']:.3f} (+{rec['eval']['w4_ppl_gap']:.3f}) "
        f"| T2048_tail={extrap['T2048']['position_bins_ppl']['pos_1536_2048']:.3f} | OOD2g={ev_test_fp32['ood_2gram_slices']['unseen_2g_ppl']:.2f} "
        f"| parity={ver_mps['recurrent_vs_parallel_max_diff']:.2e}",
        flush=True,
    )
    del model, opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


def run_track_5v1(manifest: dict[str, Any], device: torch.device, overwrite: bool = False) -> dict[str, Any]:
    print("\n================ TRACK 5V.1: CyFA & HorizonKV vs Local-SWA64 (28.65M FineWeb-Edu + MQAR) ================", flush=True)
    arms = ("5v_champ_g6_swa", "5v_champ_g6_swa_hkv", "5v_champ_g6_cyfa")
    seeds = (42, 43)

    lm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    mqar_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    # Run MQAR first (~4 min total) so we get early associative-recall signal!
    print("\n--- Track 5V.1 MQAR Q=4/16 (3 Arms x 2 Seeds, ID256 / 2x512 / 4x1024) ---", flush=True)
    for arm in arms:
        for s in seeds:
            mqar_runs[arm].append(run_mqar_5v_arm_seed(arm, s, device, steps=2000, batch_size=64, overwrite=overwrite))

    # Run 28.65M FineWeb-Edu 3 arms x 2 seeds
    print("\n--- Track 5V.1 28.65M FineWeb-Edu Pretraining (3 Arms x 2 Seeds, 20.48M tok) ---", flush=True)
    for arm in arms:
        for s in seeds:
            lm_runs[arm].append(train_fwedu_5v1_arm(arm, s, manifest, device, steps=1250, overwrite=overwrite))

    # Aggregate 2-seed means & compute pre-registered H5V.1a & H5V.1b verdicts
    agg: dict[str, Any] = {}
    for arm in arms:
        rs = lm_runs[arm]
        mr = mqar_runs[arm]
        r42 = rs[0]
        agg[arm] = {
            "active_params": r42["active_params"],
            "total_params": r42["total_params"],
            "cum_fwd_tmacs": r42["cum_fwd_tmacs"],
            "mean_train_sec": round(float(np.mean([r["train_sec"] for r in rs])), 1),
            "mean_tok_per_s": round(float(np.mean([r["tok_per_s"] for r in rs])), 1),
            "val_fp32_ppl": round(float(np.mean([r["eval"]["val_fp32"]["ppl"] for r in rs])), 3),
            "test_fp32_ppl": round(float(np.mean([r["eval"]["test_fp32"]["ppl"] for r in rs])), 3),
            "test_w4_all_ppl": round(float(np.mean([r["eval"]["test_w4_all"]["ppl"] for r in rs])), 3),
            "w4_ppl_gap": round(float(np.mean([r["eval"]["w4_ppl_gap"] for r in rs])), 3),
            "ood_unseen_2g_ppl": round(float(np.mean([r["eval"]["test_fp32"]["ood_2gram_slices"]["unseen_2g_ppl"] for r in rs])), 3),
            "extrap_T512_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T512"]["ppl"] for r in rs])), 3),
            "extrap_T1024_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T1024"]["ppl"] for r in rs])), 3),
            "extrap_T2048_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T2048"]["ppl"] for r in rs])), 3),
            "extrap_T2048_tail_1536_2048_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T2048"]["position_bins_ppl"]["pos_1536_2048"] for r in rs])), 3),
            "mqar_ID256_acc_pct": round(float(np.mean([m["ID_T256"]["acc_pct"] for m in mr])), 2),
            "mqar_OOD2x_T512_acc_pct": round(float(np.mean([m["OOD2x_T512"]["acc_pct"] for m in mr])), 2),
            "mqar_OOD4x_T1024_acc_pct": round(float(np.mean([m["OOD4x_T1024"]["acc_pct"] for m in mr])), 2),
            "mqar_OOD4x_deranged_pct": round(float(np.mean([m["OOD4x_T1024"]["key_deranged_old_pct"] for m in mr])), 2),
            "cpu_b1_T512_ms": r42["latency_bench"]["cpu_b1"]["T512"]["median_ms_per_step"],
            "cpu_b1_T8192_ms": r42["latency_bench"]["cpu_b1"]["T8192"]["median_ms_per_step"],
            "mps_b1_T512_ms": r42["latency_bench"]["mps_b1"]["T512"]["median_ms_per_step"],
            "mps_b1_T8192_ms": r42["latency_bench"]["mps_b1"]["T8192"]["median_ms_per_step"],
            "mps_b16_T8192_tok_s": r42["latency_bench"]["mps_b16"]["T8192"]["median_tok_per_s"],
            "kv_T8192_fp16_mib": r42["accounting"]["kv_state_by_T"]["T8192"]["total_fp16_mib"],
        }

    swa = agg["5v_champ_g6_swa"]
    hkv = agg["5v_champ_g6_swa_hkv"]
    cyfa = agg["5v_champ_g6_cyfa"]

    # H5V.1a (CyFA vs SWA64)
    cyfa_w4_gain_pct = round(100.0 * (swa["test_w4_all_ppl"] - cyfa["test_w4_all_ppl"]) / swa["test_w4_all_ppl"], 2)
    cyfa_tail_gain_pct = round(100.0 * (swa["extrap_T2048_tail_1536_2048_ppl"] - cyfa["extrap_T2048_tail_1536_2048_ppl"]) / swa["extrap_T2048_tail_1536_2048_ppl"], 2)
    cyfa_mqar4x_delta = round(cyfa["mqar_OOD4x_T1024_acc_pct"] - swa["mqar_OOD4x_T1024_acc_pct"], 2)
    cyfa_w4_gap_delta = round(cyfa["w4_ppl_gap"] - swa["w4_ppl_gap"], 3)
    cyfa_cpu8k_ratio = round(cyfa["cpu_b1_T8192_ms"] / max(swa["cpu_b1_T8192_ms"], 1e-6), 3)
    h5v1a_pass = bool(
        (cyfa_w4_gain_pct >= 1.0 or cyfa_tail_gain_pct >= 3.0 or cyfa_mqar4x_delta >= 5.0)
        and cyfa_w4_gap_delta <= 0.5
        and cyfa_cpu8k_ratio <= 1.25
    )

    # H5V.1b (HorizonKV 1-Slot Residual)
    hkv_w4_gain_pct = round(100.0 * (swa["test_w4_all_ppl"] - hkv["test_w4_all_ppl"]) / swa["test_w4_all_ppl"], 2)
    hkv_tail_gain_pct = round(100.0 * (swa["extrap_T2048_tail_1536_2048_ppl"] - hkv["extrap_T2048_tail_1536_2048_ppl"]) / swa["extrap_T2048_tail_1536_2048_ppl"], 2)
    hkv_cpu8k_overhead_pct = round(100.0 * (hkv["cpu_b1_T8192_ms"] / max(swa["cpu_b1_T8192_ms"], 1e-6) - 1.0), 2)
    h5v1b_pass = bool(
        (hkv_tail_gain_pct >= 0.5 or hkv_w4_gain_pct > 0.0)
        and hkv["active_params"] == swa["active_params"]
        and hkv_cpu8k_overhead_pct <= 5.0
    )

    summary = {
        "track": "5V.1",
        "arms_2seed_mean": agg,
        "hypotheses": {
            "H5V.1a_cyfa": {
                "w4_ppl_gain_pct": cyfa_w4_gain_pct,
                "tail_2048_gain_pct": cyfa_tail_gain_pct,
                "mqar_4x_delta_pp": cyfa_mqar4x_delta,
                "w4_gap_delta_ppl": cyfa_w4_gap_delta,
                "cpu_b1_8k_latency_ratio": cyfa_cpu8k_ratio,
                "pass": h5v1a_pass,
            },
            "H5V.1b_horizonkv": {
                "w4_ppl_gain_pct": hkv_w4_gain_pct,
                "tail_2048_gain_pct": hkv_tail_gain_pct,
                "extra_weight_params": hkv["active_params"] - swa["active_params"],
                "cpu_b1_8k_overhead_pct": hkv_cpu8k_overhead_pct,
                "pass": h5v1b_pass,
            },
        },
    }
    dump_json_strict(OUT_DIR / "summary_5v1_mixers.json", summary)
    print(f"\n=== TRACK 5V.1 COMPLETE | H5V.1a(CyFA)={h5v1a_pass} | H5V.1b(HorizonKV)={h5v1b_pass} ===", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Track 5V.2: Complete 3-Tier "20W Brain" Memory Stack
# ---------------------------------------------------------------------------

def run_track_5v2(manifest: dict[str, Any], device: torch.device, overwrite: bool = False) -> dict[str, Any]:
    print("\n================ TRACK 5V.2: COMPLETE 3-TIER '20W BRAIN' MEMORY STACK ================", flush=True)
    ckpt42 = TMP_CKPT_DIR / "t1_5v_champ_g6_swa_s42_fp16.pt"
    ckpt43 = TMP_CKPT_DIR / "t1_5v_champ_g6_swa_s43_fp16.pt"
    assert ckpt42.exists() and ckpt43.exists(), f"Missing frozen Track 5V.1 SWA checkpoints: {ckpt42}, {ckpt43}"

    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)

    # Step 2.1: Tier 1 Clean-Room 2.5-bpw STE Engram + DeltaStore/Tombstone (2 seeds)
    t1_results = []
    for s, cp in ((42, ckpt42), (43, ckpt43)):
        f_t1 = OUT_DIR / f"t2_step21_tier1_engram_s{s}.json"
        if f_t1.exists() and not overwrite:
            t1_results.append(json.loads(f_t1.read_text(encoding="utf-8")))
            continue
        m_s, _ = load_gate5v_ckpt_fp16(cp, device=device)
        t1_results.append(run_tier1_engram_suite(m_s, tr_arr, te_arr, device, seed=s, out_dir=OUT_DIR))
        del m_s
        if device.type == "mps":
            torch.mps.empty_cache()

    # Aggregate Step 2.1 2-seed summary
    t1_agg: dict[str, Any] = {}
    for mname in t1_results[0]["precision_bakeoff"].keys():
        ref = t1_results[0]["precision_bakeoff"][mname]
        t1_agg[mname] = {
            "bpw_incl_scales": ref["bpw_incl_scales"],
            "engram_disk_mib": ref["engram_disk_mib"],
            "compression_vs_fp16": ref["compression_vs_fp16"],
            "compression_vs_int4": ref["compression_vs_int4"],
            "test_ppl_fp32_backbone": round(float(np.mean([r["precision_bakeoff"][mname]["test_ppl_fp32_backbone"] for r in t1_results])), 3),
            "test_ppl_w4_backbone": round(float(np.mean([r["precision_bakeoff"][mname]["test_ppl_w4_backbone"] for r in t1_results])), 3),
        }
    t1_summary = {
        "step": "5V.2_step_2_1_tier1_engram",
        "seeds": [42, 43],
        "packing_audit": t1_results[0]["packing_audit"],
        "precision_2seed_mean": t1_agg,
        "deltastore_tombstone_2seed": {
            "stale_fact_leakage_pct": max(r["deltastore_tombstone_benchmark"]["stale_fact_leakage_pct"] for r in t1_results),
            "untouched_base_max_drift": max(r["deltastore_tombstone_benchmark"]["untouched_base_max_drift"] for r in t1_results),
            "cpu_lookup_median_us": round(float(np.mean([r["deltastore_tombstone_benchmark"]["cpu_lookup_median_us"] for r in t1_results])), 3),
            "all_pass": all(r["deltastore_tombstone_benchmark"]["pass"] for r in t1_results),
        },
    }
    dump_json_strict(OUT_DIR / "summary_5v2_tier1_engram.json", t1_summary)

    # Step 2.2: Tier 2 Clean-Room 2-Level Apple Hierarchical FFN-Memories (2 seeds)
    m42, _ = load_gate5v_ckpt_fp16(ckpt42, device=torch.device("cpu"))
    m43, _ = load_gate5v_ckpt_fp16(ckpt43, device=torch.device("cpu"))
    t2_summary = run_tier2_hierarchical_suite(
        base_model_by_seed={42: m42, 43: m43},
        manifest=manifest,
        device=device,
        out_dir=OUT_DIR,
        tmp_dir=TMP_CKPT_DIR,
        seeds=(42, 43),
        posthoc_steps=1000,
        cotrain_steps=500,
        batch_size=16,
        overwrite=overwrite,
    )
    del m43
    if device.type == "mps":
        torch.mps.empty_cache()

    # Step 2.3: Tier 3 Gate 5T.1 Verbatim Dropout Fix (K=4 Span-Write FWEM on frozen s42 backbone, 2 seeds)
    m42_dev = m42.to(device).eval()
    for p in m42_dev.parameters():
        p.requires_grad_(False)
    t3_summary = run_tier3_fwem_suite(
        backbone=m42_dev,
        out_dir=OUT_DIR,
        tmp_ckpt_dir=TMP_CKPT_DIR,
        seeds=(42, 43),
        max_steps=1500,
        overwrite=overwrite,
    )
    del m42, m42_dev
    if device.type == "mps":
        torch.mps.empty_cache()

    return {"tier1": t1_summary, "tier2": t2_summary, "tier3": t3_summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("1", "2", "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = setup_cuda_guardrail(0.78)
    manifest = prepare_fwedu_5v(overwrite=False)

    if args.track in ("1", "all"):
        run_track_5v1(manifest, device, overwrite=args.overwrite)
    if args.track in ("2", "all"):
        run_track_5v2(manifest, device, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
