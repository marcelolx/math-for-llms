"""Phase 6 — Gate 6P Resumable Staged Experiment Runner (MacBook Pro M4 Pro MPS, $0.00 Cloud).

Stages (`--stage`):
  - `unit`   : Pre-train CPU-only unit tests (`unit_tests_6p.json`).
  - `data`   : Stream leak-free FineWeb-Edu (`41.0M` train + `524k` val + `524k` test) verifying
               bit-exact SHA-256 match with Gate 6M/6N (`fwedu_manifest_6p.json`).
  - `mqar`   : `4x` OOD MQAR Q=4/16 probe (`2` seeds `42, 43`) on `6p_core_v4_gdn2` & `6p_mhc_core_v3`.
  - `track1` : Track 6P.1 LM runs (`6p_core_v4_gdn2`, `6p_mhc_core_v3` x 2 seeds, `40.96M` tok) + MQAR.
  - `onnx`   : Zero-PyTorch ONNX `MatMulNBits` W4A8 CPU speed proof for `6p_core_v4_gdn2` (`s42`)
               (`1-tok` & lossless `2-tok Soft-MTP` @ `1T/4T`, `T=512..8192`) vs `6n_core_v3`.
  - `track2` : LLM-Domain `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate` vs matched-param
               Rank-8 `Gradient LoRA` control on trained `6p_core_v4_gdn2` (`s42`) (FP32 & `W4-all`).
  - `track3` : Compact `100M` Full-Duplex Voice-to-Voice (`Core v4` vs matched `Dense Full-RoPE`)
               zero-PyTorch ONNX W4A8 CPU benchmark @ `1m / 5m / 15m` (`1,500 / 7,500 / 22,500` frames).
  - `summary`: Aggregates all results, `10k` paired chunk bootstraps (`seed=2026`), and verdicts.
  - `all`    : Runs every stage in order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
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
from math_for_llms.phase5.gate5p_prose_data import WT103_DIR
from math_for_llms.phase6.gate6m_optimizers import Gate6MHybridMuon
from math_for_llms.phase6.gate6m_runner import (
    _build_prose_blocklist,
    _doc_split,
    _sample_7grams,
    paired_chunk_bootstrap_ppl,
)
from math_for_llms.phase6.gate6n_models import compute_packed_weight_bytes
from math_for_llms.phase6.gate6p_configs import (
    GATE6N_OUT_DIR,
    MQAR_ARMS_6P,
    OUT_DIR,
    TRACK1_ARMS,
    get_gate6p_configs,
    get_gate6p_mqar_configs,
)
from math_for_llms.phase6.gate6p_models import (
    Gate6PConfig,
    Gate6PLM,
    benchmark_gate6p_cpu_decode,
    compute_gate6p_accounting,
    measure_live_cache_fp16_bytes_6p,
    verify_gate6p_causality_and_parity,
    verify_mhc_invariants_6p,
)
from math_for_llms.phase6.gate6p_onnx_export import (
    export_gate6p_onnx_bundle,
    run_zero_pytorch_onnx_benchmark_6p,
    verify_onnx_w4a8_parity_6p,
)
from math_for_llms.phase6.gate6p_rff_betaedit import run_track6p2_rff_betaedit
from math_for_llms.phase6.gate6p_unit_tests import run_all_unit_tests_6p
from math_for_llms.phase6.gate6p_voice_duplex import run_track6p3_voice_duplex_pilot

TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"
TMP_ONNX_DIR = OUT_DIR / "tmp_onnx"

EXPECTED_VAL_SHA256 = "75d42d1e2342e1de0d39dcf96a7af076a82fb8a821b756c4b81cf58789e77e2e"
EXPECTED_TEST_SHA256 = "332b42b26db00654a628c1d2c67db5024528314e1ea9074385bbba1fea33675c"


# ---------------------------------------------------------------------------
# Stage 0: Leak-Free FineWeb-Edu Stream (Bit-Exact Gate 6M/6N Match!)
# ---------------------------------------------------------------------------

def prepare_fwedu_6p(
    target_train_tokens: int = 41000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_manifest_6p.json"
    tr_p = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_p = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_p = TMP_FWEDU_DIR / "fwedu_test.bin"
    bg_p = TMP_FWEDU_DIR / "fwedu_test_bigram_masks.npz"

    if all(p.exists() for p in (manifest_path, tr_p, va_p, te_p, bg_p)) and not overwrite:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert m["val_sha256"] == EXPECTED_VAL_SHA256 and m["test_sha256"] == EXPECTED_TEST_SHA256
        print(f"[Reuse Gate 6P FineWeb-Edu stream] {manifest_path}", flush=True)
        return m

    print("=== Streaming Leak-Free FineWeb-Edu (Exact Gate 6M/6N Protocol) ===", flush=True)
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
                for doc_id, txt in zip(tbl["id"].to_pylist(), tbl["text"].to_pylist()):
                    yield {"id": doc_id, "text": txt}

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
    tr_buf_target = target_train_tokens + 600000

    for ex in _iter_fwedu_rows():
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
                f"  [FineWeb-Edu 6P] scanned={n_scanned:,} | train={tr_toks/1e6:.2f}M "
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
    tr_all.tofile(str(tr_p))
    va_all.tofile(str(va_p))
    te_all.tofile(str(te_p))

    val_sha = hashlib.sha256(va_p.read_bytes()).hexdigest()
    test_sha = hashlib.sha256(te_p.read_bytes()).hexdigest()
    assert val_sha == EXPECTED_VAL_SHA256, f"Val SHA mismatch: {val_sha} != {EXPECTED_VAL_SHA256}"
    assert test_sha == EXPECTED_TEST_SHA256, f"Test SHA mismatch: {test_sha} != {EXPECTED_TEST_SHA256}"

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
        "val_sha256": val_sha,
        "test_sha256": test_sha,
        "matches_gate6m_6n_sha256": True,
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
    print(f"=== FineWeb-Edu 6P stream COMPLETE ({manifest['wall_sec']:.1f}s) | EXACT Gate 6M/6N SHA-256 MATCH ===", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Optimizer, Checkpoint I/O & Eval Helpers
# ---------------------------------------------------------------------------

def make_optimizers_6p(
    model: Gate6PLM,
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
            k in n
            for k in (
                "tok_emb", "direct_ag", "g_proj", "engram_modules", ".canon_",
                ".q_conv", ".k_conv", ".v_conv", "beta_proj", "w_proj", "a_down", "a_up",
                "mhc_attn", "mhc_mlp",
            )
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
        mode=model.g6p_cfg.optimizer_mode,
        normuon_beta2=0.95,
    )
    opt_sparse = torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8) if sparse_p else None
    return opt_dense, opt_sparse, dense_all


def save_gate6p_ckpt_fp16(model: Gate6PLM, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    g = model.g6p_cfg
    torch.save(
        {
            "g6p_cfg": {
                "base": dict(model.cfg.__dict__),
                "optimizer_mode": g.optimizer_mode,
                "use_canon_global_abcd": g.use_canon_global_abcd,
                "use_canon_local_cd": g.use_canon_local_cd,
                "use_canon_local_ab": g.use_canon_local_ab,
                "canon_kernel": g.canon_kernel,
                "use_svformer_kv": g.use_svformer_kv,
                "use_soft_mtp": g.use_soft_mtp,
                "mtp_hidden": g.mtp_hidden,
                "mtp_lambda": g.mtp_lambda,
                "use_gdn2_local": g.use_gdn2_local,
                "gdn2_heads": g.gdn2_heads,
                "gdn2_head_dim": g.gdn2_head_dim,
                "gdn2_decay_rank": g.gdn2_decay_rank,
                "gdn2_chunk_size": g.gdn2_chunk_size,
                "gdn2_conv_kernel": g.gdn2_conv_kernel,
                "use_mhc": g.use_mhc,
                "mhc_streams": g.mhc_streams,
                "mhc_sinkhorn_iters": g.mhc_sinkhorn_iters,
                "mhc_dyn_rank": g.mhc_dyn_rank,
            },
            "state_dict_fp16": sd,
            "meta": extra_meta or {},
        },
        str(path),
    )


def load_gate6p_ckpt_fp16(path: Path, device: torch.device) -> tuple[Gate6PLM, dict[str, Any]]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    c_raw = dict(obj["g6p_cfg"])
    b_raw = dict(c_raw.pop("base"))
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in b_raw and isinstance(b_raw[k], list):
            b_raw[k] = tuple(b_raw[k])
    cfg = Gate6PConfig(base=Phase3FConfig(**b_raw), **c_raw)
    m = Gate6PLM(cfg)
    sd = {k: v.float() for k, v in obj["state_dict_fp16"].items()}
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval(), obj.get("meta", {})


@torch.no_grad()
def eval_fwedu_6p(
    model: Gate6PLM,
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
def eval_extrapolation_6p(
    model: Gate6PLM,
    test_arr: np.ndarray,
    device: torch.device,
    quant_override: str = "none",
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
            logits = model(torch.from_numpy(x_np).to(device), quant_override=quant_override)
            nll = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                torch.from_numpy(y_np).to(device).reshape(-1),
                reduction="none",
            ).reshape(B, T).cpu().numpy()
            pos_nll += nll.sum(axis=0)
        pos_mean = pos_nll / max(1, n_seqs)
        ov_nll = float(pos_mean.mean())
        bins = {f"pos_{bi*512}_{(bi+1)*512}": round(math.exp(min(float(pos_mean[bi*512:(bi+1)*512].mean()), 20.0)), 3) for bi in range(T // 512)}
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
def eval_soft_mtp_probe_6p(
    model: Gate6PLM,
    test_arr: np.ndarray,
    device: torch.device,
    n_prefixes: int = 2048,
    prefix_len: int = 128,
    batch_size: int = 64,
) -> dict[str, Any]:
    assert model.soft_mtp is not None
    model.eval()
    max_start = len(test_arr) - prefix_len - 3
    stride = max(1, max_start // n_prefixes)
    starts = [i * stride for i in range(n_prefixes)]
    spec_ok = d1_gt_ok = d2_gt_ok = tot_pref = 0

    for st in range(0, len(starts), batch_size):
        chunk_s = starts[st : st + batch_size]
        B = len(chunk_s)
        pref_np = np.stack([test_arr[s : s + prefix_len] for s in chunk_s]).astype(np.int64)
        gt1_np = np.asarray([test_arr[s + prefix_len] for s in chunk_s], dtype=np.int64)
        gt2_np = np.asarray([test_arr[s + prefix_len + 1] for s in chunk_s], dtype=np.int64)

        pref = torch.from_numpy(pref_np).to(device)
        lg1, h_tr, emb_w, qctx = model(pref, return_hidden=True)
        d1, lg2 = model.soft_mtp.predict_second_token(h_tr[:, -1:, :], lg1[:, -1:, :], emb_w, qctx)
        d2 = lg2[:, 0, :].argmax(dim=-1)

        ext = torch.cat([pref, d1], dim=1)
        lg_ver = model(ext)
        v2 = lg_ver[:, -1, :].argmax(dim=-1)

        spec_ok += int((d2 == v2).sum().item())
        d1_gt_ok += int((d1.squeeze(1).cpu().numpy() == gt1_np).sum())
        d2_gt_ok += int((d2.cpu().numpy() == gt2_np).sum())
        tot_pref += B

    acc_rate = 100.0 * spec_ok / max(1, tot_pref)
    return {
        "n_prefixes_verified": int(tot_pref),
        "prefix_len": int(prefix_len),
        "spec_verifier_accept_2nd_pct": round(acc_rate, 2),
        "expected_greedy_tokens_per_step": round(1.0 + acc_rate / 100.0, 4),
        "draft1_gt_top1_pct": round(100.0 * d1_gt_ok / max(1, tot_pref), 2),
        "draft2_free_gt_top1_pct": round(100.0 * d2_gt_ok / max(1, tot_pref), 2),
    }


# ---------------------------------------------------------------------------
# Stage 1: 4x OOD MQAR Q=4/16 Probe (`6p_core_v4_gdn2` & `6p_mhc_core_v3`)
# ---------------------------------------------------------------------------

def run_mqar_6p_arm_seed(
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

    cfg = get_gate6p_mqar_configs()[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Gate6PLM(cfg).to(device)
    readout = nn.Linear(cfg.base.dim, MQAR_VOCAB, bias=False).to(device)

    resid_scale = 1.0 / math.sqrt(2.0 * cfg.base.layers)
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + [("readout.weight", readout.weight)]:
            if ".canon_" in name:
                p.zero_()
            elif any(k in name for k in (".q_conv.weight", ".k_conv.weight", ".v_conv.weight")):
                p.zero_(); p[:, 0, -1] = 1.0
            elif name.endswith(".beta_proj.bias"):
                p.fill_(-1.0)
            elif name.endswith(".w_proj.bias"):
                p.fill_(0.5413)
            elif any(k in name for k in (".mhc_attn.", ".mhc_mlp.")):
                if p.ndim >= 2 and ("dyn_down" in name or "dyn_up" in name):
                    h = int.from_bytes(hashlib.sha256(f"mqar6p:{seed}:{name}".encode()).digest()[:8], "little") & ((1 << 63) - 1)
                    g = torch.Generator(device="cpu").manual_seed(h)
                    p.copy_(torch.empty(p.shape).normal_(0.0, 0.02, generator=g).to(p.device, p.dtype))
            elif name.endswith(".scale") or "direct_ag" in name or name.endswith(".g_proj.bias") or name.endswith(".a_up.bias"):
                p.zero_()
            elif "tok_emb.weight" in name:
                g = torch.Generator(device="cpu").manual_seed(seed * 1009 + 1)
                p.copy_(torch.empty(p.shape).normal_(0.0, 1.0, generator=g).to(p.device, p.dtype))
            elif p.ndim >= 2:
                h = int.from_bytes(hashlib.sha256(f"mqar6p:{seed}:{name}".encode()).digest()[:8], "little") & ((1 << 63) - 1)
                g = torch.Generator(device="cpu").manual_seed(h)
                bound = math.sqrt(6.0 / float(p.shape[-2] + p.shape[-1]))
                w = torch.empty(p.shape).uniform_(-bound, bound, generator=g)
                if "o_proj" in name or "w_down" in name:
                    w.mul_(resid_scale)
                p.copy_(w.to(p.device, p.dtype))
            else:
                p.zero_()
        for blk in model.blocks:
            if blk.mhc_attn is not None:
                blk.mhc_attn.reset_mhc_identity_init()
            if blk.mhc_mlp is not None:
                blk.mhc_mlp.reset_mhc_identity_init()

    params = list(model.parameters()) + list(readout.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + 63000)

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
        f"| 2x512={ev512['acc_pct']:6.2f}% | 4x1024={ev1024['acc_pct']:6.2f}%",
        flush=True,
    )
    del model, readout, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Stage 2: Track 6P.1 LM Training (`6p_core_v4_gdn2`, `6p_mhc_core_v3`)
# ---------------------------------------------------------------------------

def train_track1_arm_6p(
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
    need_ckpt = (seed == 42)

    if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse Track 1 Run] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_gate6p_configs()[arm]
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 68000)  # Exact Gate 6N data stream seed!

    model = Gate6PLM(cfg).to(device)
    model.init_weights_name_seeded(seed)
    acct = compute_gate6p_accounting(cfg, seq_lens=(512, 2048, 4096, 8192))
    pw = compute_packed_weight_bytes(model, "w4")  # type: ignore[arg-type]

    opt_dense, opt_sparse, dense_all = make_optimizers_6p(model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3)
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    eff_bs = micro_bs * grad_accum
    seq_len = cfg.base.seq_len
    total_toks = steps * eff_bs * seq_len
    warmup = max(50, int(0.05 * steps))

    print(
        f"\n[Gate 6P Track 1 | {arm} s{seed}] opt={cfg.optimizer_mode} | act={model.active_param_count()/1e6:.3f}M "
        f"tot={model.param_count()/1e6:.3f}M | steps={steps} ({total_toks/1e6:.2f}M tok)",
        flush=True,
    )

    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    run_loss = run_mtp = 0.0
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

        step_loss = step_mtp = 0.0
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
            run_loss = run_mtp = 0.0
            run_cnt = 0
            ev_v = eval_fwedu_6p(model, va_arr, seq_len, 8, device, "none")
            h_rec = {"step": step, "tokens": step * eff_bs * seq_len, "wall_sec": round(dt, 1), "train_loss": round(avg_l, 4), "val_ppl": ev_v["ppl"]}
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

    ev_val_fp32 = eval_fwedu_6p(model, va_arr, seq_len, 8, device, "none")
    ev_test_fp32 = eval_fwedu_6p(model, te_arr, seq_len, 8, device, "none", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_test_w4 = eval_fwedu_6p(model, te_arr, seq_len, 8, device, "w4a8_all", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_test_w4_i8emb = eval_fwedu_6p(model, te_arr, seq_len, 8, device, "w4a8_emb_int8", return_chunk_nlls=True)
    extrap = eval_extrapolation_6p(model, te_arr, device, quant_override="none", lengths=(512, 1024, 2048))
    ver_mps = verify_gate6p_causality_and_parity(model, device, seq_len=128)
    mhc_inv = verify_mhc_invariants_6p(model, device, seq_len=32) if cfg.use_mhc else None

    soft_mtp_probe = None
    if cfg.use_soft_mtp:
        soft_mtp_probe = eval_soft_mtp_probe_6p(model, te_arr, device, n_prefixes=2048, prefix_len=128, batch_size=64)
        print(
            f"  [Soft-MTP Probe {arm} s{seed}] accept={soft_mtp_probe['spec_verifier_accept_2nd_pct']:.2f}% "
            f"({soft_mtp_probe['expected_greedy_tokens_per_step']:.3f} tok/step)",
            flush=True,
        )

    cpu_bench = None
    if seed == 42:
        print(f"  [{arm} s42] Benchmarking real 1T & 4T PyTorch CPU B=1 decode @ T=512..8192...", flush=True)
        cpu_bench = benchmark_gate6p_cpu_decode(model, context_lens=(512, 2048, 4096, 8192), thread_counts=(1, 4))
        model.to(device).eval()

    if need_ckpt:
        save_gate6p_ckpt_fp16(
            model,
            ckpt_path,
            extra_meta={"arm": arm, "seed": seed, "test_fp32_ppl": ev_test_fp32["ppl"], "test_w4_ppl": ev_test_w4["ppl"]},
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
        "kv8k_fp16_bytes": int(measure_live_cache_fp16_bytes_6p(model, 8192)),
        "packed_weights": pw,
        "accounting": acct,
        "history": history,
        "eval": {
            "val_fp32": ev_val_fp32,
            "test_fp32": ev_test_fp32,
            "test_w4_all": ev_test_w4,
            "test_w4_emb_int8": ev_test_w4_i8emb,
            "w4_ppl_gap": round(ev_test_w4["ppl"] - ev_test_fp32["ppl"], 3),
            "extrapolation": extrap,
            "soft_mtp_probe": soft_mtp_probe,
        },
        "verify": ver_mps,
        "mhc_invariants": mhc_inv,
        "cpu_decode_bench": cpu_bench,
        "ckpt_path": str(ckpt_path) if need_ckpt else None,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [DONE {arm} s{seed}] FP32={ev_test_fp32['ppl']:.3f} | W4-all={ev_test_w4['ppl']:.3f} "
        f"| T2048={extrap['T2048']['ppl']:.3f} (tail={extrap['T2048']['tail_1024_2048_ppl']:.3f}) | {train_sec:.1f}s",
        flush=True,
    )
    del model, opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Stage 3: Zero-PyTorch ONNX CPU Speed Proof for Core v4 (`6p_core_v4_gdn2` s42)
# ---------------------------------------------------------------------------

def run_onnx_cpu_proof_6p(manifest: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    out_path = OUT_DIR / "onnx_cpu_proof_6p.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse ONNX CPU Proof 6P] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n=== Stage ONNX: Zero-PyTorch ONNX MatMulNBits W4A8 CPU Proof for Core v4 GDN-2 ===", flush=True)
    cpu = torch.device("cpu")
    v4_ckpt = TMP_CKPT_DIR / "lm_6p_core_v4_gdn2_s42_fp16.pt"
    assert v4_ckpt.exists(), f"Missing trained Core v4 s42 ckpt: {v4_ckpt}"
    m_v4, v4_meta = load_gate6p_ckpt_fp16(v4_ckpt, device=cpu)

    v4_dir = TMP_ONNX_DIR / "core_v4_w4a8"
    v4_acc1_dir = TMP_ONNX_DIR / "core_v4_w4_acc1"
    ref_v4, meta_v4 = export_gate6p_onnx_bundle("core_v4", m_v4, v4_dir, kv_dtype="float16", accuracy_level=4, export_step2_spec=True)
    _, _ = export_gate6p_onnx_bundle("core_v4_acc1", m_v4, v4_acc1_dir, kv_dtype="float16", accuracy_level=1, export_step2_spec=True)

    par_v4 = verify_onnx_w4a8_parity_6p(ref_v4, v4_dir, seq_len=80, seed=202675)
    print(f"  [ONNX Core v4 Parity] {par_v4}", flush=True)
    assert par_v4["pass"]

    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    prefixes = [te_arr[i * 4096 : i * 4096 + 64].astype(int).tolist() for i in range(12)]

    bench_tmp = TMP_ONNX_DIR / "zero_torch_bench_v4.json"
    bench = run_zero_pytorch_onnx_benchmark_6p(
        v4_dir, prefixes, bench_tmp,
        contexts=(512, 2048, 4096, 8192), threads=(1, 4), decode_tokens=48, repeats=3,
    )
    assert not bench["torch_in_sys_modules"] and not bench["torch_in_sys_modules_end"]

    # Exact 100.0% greedy equivalence on W4-FP32act (`accuracy_level=1`) in zero-PyTorch subprocess
    acc1_eq_p = TMP_ONNX_DIR / "acc1_greedy_equiv_v4.json"
    pref8_p = TMP_ONNX_DIR / "pref8_v4.json"
    pref8_p.write_text(json.dumps(prefixes[:8]), encoding="utf-8")
    subprocess.check_call([
        sys.executable, "-c",
        (
            "import json, sys; from pathlib import Path; "
            "from math_for_llms.phase6.gate6p_onnx_runtime import PureOnnxGate6PDecoder, assert_zero_pytorch_loaded; "
            "assert_zero_pytorch_loaded(); "
            f"dec = PureOnnxGate6PDecoder(Path({str(v4_acc1_dir)!r}), intra_op_num_threads=4, load_step2=True); "
            f"prefs = json.loads(Path({str(pref8_p)!r}).read_text()); "
            "r = dec.verify_exact_greedy_equivalence(prefs, gen_tokens=32); "
            "r['torch_in_sys_modules'] = 'torch' in sys.modules; "
            f"Path({str(acc1_eq_p)!r}).write_text(json.dumps(r))"
        ),
    ])
    acc1_eq = json.loads(acc1_eq_p.read_text(encoding="utf-8"))
    print(f"  [Zero-PyTorch ONNX Core v4 W4-FP32act Exact Greedy Equiv] {acc1_eq}", flush=True)
    assert acc1_eq["pass"] and not acc1_eq["torch_in_sys_modules"], f"Core v4 acc1 greedy equiv failed: {acc1_eq}"

    bench["greedy_equivalence_exact_acc1"] = acc1_eq
    bench["greedy_equivalence"] = acc1_eq

    # Direct comparisons vs Gate 6N locked Core v3 ONNX numbers
    v3_onnx = json.loads((GATE6N_OUT_DIR / "onnx_cpu_proof_6n.json").read_text(encoding="utf-8"))
    v3_4t_8k = v3_onnx["zero_pytorch_runtime"]["benchmarks"]["threads_4"]["T8192"]["core_v3_1tok"]["median_ms_per_tok"]
    v3_1t_8k = v3_onnx["zero_pytorch_runtime"]["benchmarks"]["threads_1"]["T8192"]["core_v3_1tok"]["median_ms_per_tok"]
    v4_4t_8k = bench["benchmarks"]["threads_4"]["T8192"]["core_v4_1tok"]["median_ms_per_tok"]
    v4_1t_8k = bench["benchmarks"]["threads_1"]["T8192"]["core_v4_1tok"]["median_ms_per_tok"]

    rec = {
        "core_v4_source": f"trained 6p_core_v4_gdn2 s42 ckpt (FP32={v4_meta.get('test_fp32_ppl')}, W4={v4_meta.get('test_w4_ppl')})",
        "core_v4_export": meta_v4,
        "parity": par_v4,
        "zero_pytorch_runtime": bench,
        "vs_core_v3_8k": {
            "core_v3_4t_8k_1tok_ms": v3_4t_8k,
            "core_v4_4t_8k_1tok_ms": v4_4t_8k,
            "v4_vs_v3_4t_8k_latency_ratio": round(v4_4t_8k / max(1e-9, v3_4t_8k), 4),
            "core_v3_1t_8k_1tok_ms": v3_1t_8k,
            "core_v4_1t_8k_1tok_ms": v4_1t_8k,
            "v4_vs_v3_1t_8k_latency_ratio": round(v4_1t_8k / max(1e-9, v3_1t_8k), 4),
        },
    }
    dump_json_strict(out_path, rec)
    print(f"=== Saved Core v4 ONNX CPU Proof -> {out_path} ===", flush=True)
    return rec


# ---------------------------------------------------------------------------
# Stage 4: Track 6P.2 (RFF-BetaEdit + Rayleigh Gate vs Gradient LoRA)
# ---------------------------------------------------------------------------

def run_stage_track2_6p(manifest: dict[str, Any], device: torch.device, overwrite: bool = False) -> dict[str, Any]:
    out_path = OUT_DIR / "rff_betaedit_6p.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse Track 6P.2] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    v4_ckpt = TMP_CKPT_DIR / "lm_6p_core_v4_gdn2_s42_fp16.pt"
    assert v4_ckpt.exists(), f"Missing trained Core v4 s42 ckpt: {v4_ckpt}"
    model, _ = load_gate6p_ckpt_fp16(v4_ckpt, device=device)
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)

    rec = run_track6p2_rff_betaedit(model, tr_arr=tr_arr, te_arr=te_arr, device=device, out_path=out_path)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Stage 5: Track 6P.3 (100M Full-Duplex Voice-to-Voice CPU Feasibility Pilot)
# ---------------------------------------------------------------------------

def run_stage_track3_6p(overwrite: bool = False) -> dict[str, Any]:
    out_path = OUT_DIR / "voice_duplex_100m_6p.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse Track 6P.3] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    return run_track6p3_voice_duplex_pilot(TMP_ONNX_DIR / "voice_duplex", out_path)


# ---------------------------------------------------------------------------
# Stage 6: Aggregate Summary, 10k Paired Chunk Bootstraps & Pre-Reg Verdicts
# ---------------------------------------------------------------------------

def _pool2(r42: dict[str, Any], r43: dict[str, Any], *keys: str) -> np.ndarray:
    a, b = r42, r43
    for k in keys:
        a = a[k]; b = b[k]
    return 0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64))


def build_summary_6p() -> dict[str, Any]:
    print("\n=== Building Phase 6 Gate 6P Summary & 10k Paired Chunk Bootstraps ===", flush=True)
    v3_rs = [json.loads((GATE6N_OUT_DIR / f"lm_6n_core_v3_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43)]
    gdn_rs = [json.loads((GATE6N_OUT_DIR / f"lm_6n_gdn2_hybrid_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43)]
    v4_rs = [json.loads((OUT_DIR / f"lm_6p_core_v4_gdn2_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43)]
    mhc_rs = [json.loads((OUT_DIR / f"lm_6p_mhc_core_v3_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43)]
    mqar_v4 = [json.loads((OUT_DIR / f"mqar_6p_core_v4_gdn2_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43)]
    mqar_mhc = [json.loads((OUT_DIR / f"mqar_6p_mhc_core_v3_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43)]
    onnx_6p = json.loads((OUT_DIR / "onnx_cpu_proof_6p.json").read_text(encoding="utf-8"))
    rff_6p = json.loads((OUT_DIR / "rff_betaedit_6p.json").read_text(encoding="utf-8"))
    voice_6p = json.loads((OUT_DIR / "voice_duplex_100m_6p.json").read_text(encoding="utf-8"))

    def _mean2(rs: list[dict[str, Any]], fn) -> float:
        return 0.5 * (float(fn(rs[0])) + float(fn(rs[1])))

    # Reference Core v3 2-seed means
    v3_fp_mean = round(_mean2(v3_rs, lambda r: r["eval"]["test_fp32"]["ppl"]), 3)
    v3_w4_mean = round(_mean2(v3_rs, lambda r: r["eval"]["test_w4_all"]["ppl"]), 3)
    v3_t2048_mean = round(_mean2(v3_rs, lambda r: r["eval"]["extrapolation"]["T2048"]["ppl"]), 3)
    v3_pt_4t_8k = float(v3_rs[0]["cpu_decode_bench"]["cpu_b1_4t"]["T8192"]["median_ms_per_tok"])

    # Arm 1: Core v4 GDN-2
    v4_fp = round(_mean2(v4_rs, lambda r: r["eval"]["test_fp32"]["ppl"]), 3)
    v4_w4 = round(_mean2(v4_rs, lambda r: r["eval"]["test_w4_all"]["ppl"]), 3)
    v4_t2048 = round(_mean2(v4_rs, lambda r: r["eval"]["extrapolation"]["T2048"]["ppl"]), 3)
    v4_t2048_tail = round(_mean2(v4_rs, lambda r: r["eval"]["extrapolation"]["T2048"]["tail_1024_2048_ppl"]), 3)
    v4_t2048_delta_pct = round(100.0 * (v4_t2048 - v3_t2048_mean) / v3_t2048_mean, 4)
    v4_mqar = round(_mean2(mqar_v4, lambda r: r["OOD4x_T1024"]["acc_pct"]), 2)
    v4_mtp = round(_mean2(v4_rs, lambda r: r["eval"]["soft_mtp_probe"]["spec_verifier_accept_2nd_pct"]), 2)
    v4_onnx_ratio = float(onnx_6p["vs_core_v3_8k"]["v4_vs_v3_4t_8k_latency_ratio"])

    # Arm 2: DeepSeek mHC on Core v3
    mhc_fp = round(_mean2(mhc_rs, lambda r: r["eval"]["test_fp32"]["ppl"]), 3)
    mhc_w4 = round(_mean2(mhc_rs, lambda r: r["eval"]["test_w4_all"]["ppl"]), 3)
    mhc_t2048 = round(_mean2(mhc_rs, lambda r: r["eval"]["extrapolation"]["T2048"]["ppl"]), 3)
    mhc_t2048_tail = round(_mean2(mhc_rs, lambda r: r["eval"]["extrapolation"]["T2048"]["tail_1024_2048_ppl"]), 3)
    mhc_mqar = round(_mean2(mqar_mhc, lambda r: r["OOD4x_T1024"]["acc_pct"]), 2)
    mhc_mtp = round(_mean2(mhc_rs, lambda r: r["eval"]["soft_mtp_probe"]["spec_verifier_accept_2nd_pct"]), 2)
    mhc_pt_4t_8k = float(mhc_rs[0]["cpu_decode_bench"]["threads_4"]["T8192"]["median_ms_per_tok"])
    mhc_cpu_ratio = round(mhc_pt_4t_8k / max(1e-9, v3_pt_4t_8k), 4)

    # 10k paired chunk bootstraps (seed=2026, N=1,023 chunks)
    bt1 = {
        "core_v4_vs_core_v3_fp32": paired_chunk_bootstrap_ppl(
            _pool2(v3_rs[0], v3_rs[1], "eval", "test_fp32", "chunk_nlls"),
            _pool2(v4_rs[0], v4_rs[1], "eval", "test_fp32", "chunk_nlls"), 10000, 2026,
        ),
        "core_v4_vs_core_v3_w4": paired_chunk_bootstrap_ppl(
            _pool2(v3_rs[0], v3_rs[1], "eval", "test_w4_all", "chunk_nlls"),
            _pool2(v4_rs[0], v4_rs[1], "eval", "test_w4_all", "chunk_nlls"), 10000, 2026,
        ),
        "core_v4_vs_gdn2_hybrid_fp32": paired_chunk_bootstrap_ppl(
            _pool2(gdn_rs[0], gdn_rs[1], "eval", "test_fp32", "chunk_nlls"),
            _pool2(v4_rs[0], v4_rs[1], "eval", "test_fp32", "chunk_nlls"), 10000, 2026,
        ),
        "core_v4_vs_gdn2_hybrid_w4": paired_chunk_bootstrap_ppl(
            _pool2(gdn_rs[0], gdn_rs[1], "eval", "test_w4_all", "chunk_nlls"),
            _pool2(v4_rs[0], v4_rs[1], "eval", "test_w4_all", "chunk_nlls"), 10000, 2026,
        ),
        "mhc_vs_core_v3_fp32": paired_chunk_bootstrap_ppl(
            _pool2(v3_rs[0], v3_rs[1], "eval", "test_fp32", "chunk_nlls"),
            _pool2(mhc_rs[0], mhc_rs[1], "eval", "test_fp32", "chunk_nlls"), 10000, 2026,
        ),
        "mhc_vs_core_v3_w4": paired_chunk_bootstrap_ppl(
            _pool2(v3_rs[0], v3_rs[1], "eval", "test_w4_all", "chunk_nlls"),
            _pool2(mhc_rs[0], mhc_rs[1], "eval", "test_w4_all", "chunk_nlls"), 10000, 2026,
        ),
    }

    # Pre-registered H6P.1a verdict
    v4_fp_ok = bt1["core_v4_vs_core_v3_fp32"]["rel_ppl_delta_pct"] <= -0.75 and bt1["core_v4_vs_core_v3_fp32"]["p_two_sided"] < 0.001
    v4_w4_ok = bt1["core_v4_vs_core_v3_w4"]["rel_ppl_delta_pct"] <= -0.50 and bt1["core_v4_vs_core_v3_w4"]["p_two_sided"] < 0.001
    v4_t2048_ok = v4_t2048_delta_pct <= -2.50
    v4_mqar_ok = v4_mqar >= 99.0
    v4_mtp_ok = v4_mtp >= 48.0
    v4_onnx_ok = v4_onnx_ratio <= 1.15
    if v4_fp_ok and v4_w4_ok and v4_t2048_ok and v4_mqar_ok and v4_mtp_ok and v4_onnx_ok:
        verdict_1a = "PROMOTE"
    elif v4_fp_ok and v4_t2048_ok and v4_mqar_ok:
        verdict_1a = "CONDITIONAL"
    else:
        verdict_1a = "DROP"

    # Pre-registered H6P.1b verdict
    mhc_fp_ok = bt1["mhc_vs_core_v3_fp32"]["rel_ppl_delta_pct"] <= -1.00 and bt1["mhc_vs_core_v3_fp32"]["p_two_sided"] < 0.001
    mhc_w4_ok = bt1["mhc_vs_core_v3_w4"]["rel_ppl_delta_pct"] <= -1.00 and bt1["mhc_vs_core_v3_w4"]["p_two_sided"] < 0.001
    mhc_mqar_ok = mhc_mqar >= 98.0
    mhc_cpu_ok = mhc_cpu_ratio <= 1.12
    if mhc_fp_ok and mhc_w4_ok and mhc_mqar_ok and mhc_cpu_ok:
        verdict_1b = "PROMOTE"
    elif mhc_fp_ok and mhc_w4_ok and mhc_mqar_ok:
        verdict_1b = "CONDITIONAL"
    else:
        verdict_1b = "DROP"

    summary = {
        "gate": "6P",
        "gate6n_anchors": {
            "6n_core_v3": {"test_fp32_ppl": v3_fp_mean, "test_w4_all_ppl": v3_w4_mean, "t2048_ppl": v3_t2048_mean, "pytorch_cpu_4t_8k_ms": v3_pt_4t_8k},
        },
        "track1_2seed_mean": {
            "6p_core_v4_gdn2": {
                "active_params": v4_rs[0]["active_params"],
                "vocab_params": v4_rs[0]["vocab_params"],
                "kv8k_fp16_bytes": v4_rs[0]["kv8k_fp16_bytes"],
                "mean_train_sec": round(_mean2(v4_rs, lambda r: r["train_sec"]), 1),
                "test_fp32_ppl": v4_fp,
                "test_fp32_per_seed": [v4_rs[0]["eval"]["test_fp32"]["ppl"], v4_rs[1]["eval"]["test_fp32"]["ppl"]],
                "test_w4_all_ppl": v4_w4,
                "test_w4_all_per_seed": [v4_rs[0]["eval"]["test_w4_all"]["ppl"], v4_rs[1]["eval"]["test_w4_all"]["ppl"]],
                "t2048_ppl": v4_t2048,
                "t2048_tail_ppl": v4_t2048_tail,
                "t2048_delta_pct_vs_core_v3": v4_t2048_delta_pct,
                "ood_unseen_2g_nll": round(_mean2(v4_rs, lambda r: r["eval"]["test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"]), 5),
                "mqar_4x_acc_pct": v4_mqar,
                "mqar_4x_per_seed": [mqar_v4[0]["OOD4x_T1024"]["acc_pct"], mqar_v4[1]["OOD4x_T1024"]["acc_pct"]],
                "soft_mtp_accept_pct": v4_mtp,
                "pytorch_cpu_4t_8k_ms": v4_rs[0]["cpu_decode_bench"]["threads_4"]["T8192"]["median_ms_per_tok"],
                "onnx_cpu_4t_8k": onnx_6p["zero_pytorch_runtime"]["benchmarks"]["threads_4"]["T8192"],
                "onnx_cpu_1t_8k": onnx_6p["zero_pytorch_runtime"]["benchmarks"]["threads_1"]["T8192"],
                "onnx_v4_vs_v3_4t_8k_ratio": v4_onnx_ratio,
                "onnx_greedy_equiv_acc1_pct": onnx_6p["zero_pytorch_runtime"]["greedy_equivalence_exact_acc1"]["exact_greedy_match_pct"],
            },
            "6p_mhc_core_v3": {
                "active_params": mhc_rs[0]["active_params"],
                "vocab_params": mhc_rs[0]["vocab_params"],
                "kv8k_fp16_bytes": mhc_rs[0]["kv8k_fp16_bytes"],
                "mean_train_sec": round(_mean2(mhc_rs, lambda r: r["train_sec"]), 1),
                "test_fp32_ppl": mhc_fp,
                "test_fp32_per_seed": [mhc_rs[0]["eval"]["test_fp32"]["ppl"], mhc_rs[1]["eval"]["test_fp32"]["ppl"]],
                "test_w4_all_ppl": mhc_w4,
                "test_w4_all_per_seed": [mhc_rs[0]["eval"]["test_w4_all"]["ppl"], mhc_rs[1]["eval"]["test_w4_all"]["ppl"]],
                "t2048_ppl": mhc_t2048,
                "t2048_tail_ppl": mhc_t2048_tail,
                "ood_unseen_2g_nll": round(_mean2(mhc_rs, lambda r: r["eval"]["test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"]), 5),
                "mqar_4x_acc_pct": mhc_mqar,
                "mqar_4x_per_seed": [mqar_mhc[0]["OOD4x_T1024"]["acc_pct"], mqar_mhc[1]["OOD4x_T1024"]["acc_pct"]],
                "soft_mtp_accept_pct": mhc_mtp,
                "pytorch_cpu_4t_8k_ms": mhc_pt_4t_8k,
                "pytorch_cpu_4t_8k_ratio_vs_core_v3": mhc_cpu_ratio,
                "mhc_invariants_s42": mhc_rs[0]["mhc_invariants"],
            },
        },
        "track1_bootstraps_10k_seed2026": bt1,
        "track2_rff_betaedit_summary": {
            "solve_ms": rff_6p["rff_betaedit_solve"]["solve_ms"],
            "rayleigh_separation_ratio": rff_6p["rff_betaedit_solve"]["rayleigh_separation_ratio"],
            "rff_fp32_trigger_pct": rff_6p["arms"]["rff_betaedit_rayleigh"]["fp32"]["edits"]["trigger_top1_pct"],
            "rff_fp32_paraphrase_pct": rff_6p["arms"]["rff_betaedit_rayleigh"]["fp32"]["edits"]["paraphrase_top1_pct"],
            "rff_w4_trigger_pct": rff_6p["arms"]["rff_betaedit_rayleigh"]["w4_all"]["edits"]["trigger_top1_pct"],
            "rff_w4_paraphrase_pct": rff_6p["arms"]["rff_betaedit_rayleigh"]["w4_all"]["edits"]["paraphrase_top1_pct"],
            "lora_fp32_trigger_pct": rff_6p["arms"]["lora_rank8_ctrl"]["fp32"]["edits"]["trigger_top1_pct"],
            "lora_fp32_paraphrase_pct": rff_6p["arms"]["lora_rank8_ctrl"]["fp32"]["edits"]["paraphrase_top1_pct"],
            "drift_summary": rff_6p["drift_summary"],
            "verdict_H6P2": rff_6p["verdict_H6P2"],
        },
        "track3_voice_duplex_summary": {
            "comparison_15min_4t": voice_6p["comparison_15min_4t"],
            "verdict_H6P3": voice_6p["verdict_H6P3"],
        },
        "hypotheses": {
            "H6P.1a_core_v4_gdn2": {
                "verdict": verdict_1a,
                "fp32_ok": v4_fp_ok,
                "w4_ok": v4_w4_ok,
                "t2048_ok": v4_t2048_ok,
                "mqar_ok": v4_mqar_ok,
                "mtp_ok": v4_mtp_ok,
                "onnx_4t_8k_ok": v4_onnx_ok,
            },
            "H6P.1b_mhc_core_v3": {
                "verdict": verdict_1b,
                "fp32_ok": mhc_fp_ok,
                "w4_ok": mhc_w4_ok,
                "mqar_ok": mhc_mqar_ok,
                "cpu_4t_8k_ok": mhc_cpu_ok,
            },
            "H6P.2_rff_betaedit_llm": rff_6p["verdict_H6P2"],
            "H6P.3_voice_duplex_100m": voice_6p["verdict_H6P3"],
        },
    }
    dump_json_strict(OUT_DIR / "summary_6p.json", summary)
    print(
        f"=== Summary 6P Saved | H6P.1a={verdict_1a} | H6P.1b={verdict_1b} "
        f"| H6P.2={rff_6p['verdict_H6P2']['verdict']} | H6P.3={voice_6p['verdict_H6P3']['verdict']} ===",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["unit", "data", "mqar", "track1", "onnx", "track2", "track3", "summary", "all"],
    )
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = setup_cuda_guardrail(0.78)
    print(f"[Gate 6P Runner] stage={args.stage} | device={device}", flush=True)

    if args.stage == "unit" or (args.stage == "all" and (not (OUT_DIR / "unit_tests_6p.json").exists() or args.overwrite)):
        run_all_unit_tests_6p(save_json=True)

    manifest = None
    if args.stage in ("data", "track1", "onnx", "track2", "all"):
        manifest = prepare_fwedu_6p(overwrite=(args.overwrite and args.stage == "data"))

    if args.stage in ("mqar", "track1", "all"):
        for arm in MQAR_ARMS_6P:
            for seed in (42, 43):
                run_mqar_6p_arm_seed(arm, seed, device, overwrite=args.overwrite)

    if args.stage in ("track1", "all"):
        assert manifest is not None
        for arm in TRACK1_ARMS:
            for seed in (42, 43):
                train_track1_arm_6p(arm, seed, manifest, device, overwrite=args.overwrite)

    if args.stage in ("onnx", "all"):
        assert manifest is not None
        run_onnx_cpu_proof_6p(manifest, overwrite=args.overwrite)

    if args.stage in ("track2", "all"):
        assert manifest is not None
        run_stage_track2_6p(manifest, device, overwrite=args.overwrite)

    if args.stage in ("track3", "all"):
        run_stage_track3_6p(overwrite=args.overwrite)

    if args.stage in ("summary", "all"):
        build_summary_6p()


if __name__ == "__main__":
    main()
