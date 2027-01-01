"""Phase 6 — Gate 6N Resumable Staged Experiment Runner (MacBook Pro M4 Pro MPS, $0.00 Cloud).

Stages (`--stage`):
  - `unit`   : Pre-train CPU-only unit tests (`unit_tests_6n.json`).
  - `data`   : Stream leak-free FineWeb-Edu (`41.0M` train + `524k` val + `524k` test) verifying
               bit-exact SHA-256 match with Gate 6M (`fwedu_manifest_6n.json`).
  - `mqar`   : `4x` OOD MQAR Q=4/16 probe (`2` seeds `42, 43`) on `6n_core_v3` & `6n_gdn2_hybrid`.
  - `track1` : Track 6N.1 LM runs (`6n_core_v3`, `6n_gdn2_hybrid` x 2 seeds, `40.96M` tok) + MQAR.
  - `onnx`   : Zero-PyTorch ONNX `MatMulNBits` W4A8 CPU proof (`Core v2` 1-tok vs `Core v3` 1-tok
               vs `Core v3` 2-tok lossless `Soft-MTP` greedy speculative decode @ `T=512..8192`).
  - `track2a`: Iso-Byte `ParetoQ` 2-bit & 1.58-bit QAT (`2x` wide Core v3, `40.96M` tok) vs
               `6n_58m_fp_ctrl` vs `6n_28m_w4_qat` (`40.96M` tok) x 2 seeds.
  - `track2b`: Clean-room `SpinQuant` Cayley orthogonal rotations vs `RS1` Rudin-Shapiro `D*H`
               vs unrotated PTQ under `W4-all` (FP act), `W4A8`, and `W4A4` on `6n_core_v3` (`s42, s43`).
  - `track2` : Runs both `track2a` and `track2b`.
  - `summary`: Aggregates all results, 10k paired chunk bootstraps (`seed=2026`), and pre-reg verdicts.
  - `all`    : Runs every stage in order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from math_for_llms.phase6.gate6n_configs import (
    GATE6M_OUT_DIR,
    MQAR_ARMS_6N,
    OUT_DIR,
    TRACK1_ARMS,
    TRACK2A_ARMS,
    get_gate6n_configs,
    get_gate6n_mqar_configs,
)
from math_for_llms.phase6.gate6n_models import (
    Gate6NConfig,
    Gate6NLM,
    benchmark_gate6n_cpu_decode,
    compute_gate6n_accounting,
    compute_packed_weight_bytes,
    measure_live_cache_fp16_bytes_6n,
    verify_gate6n_causality_and_parity,
)
from math_for_llms.phase6.gate6n_onnx_export import (
    export_gate6n_onnx_bundle,
    run_zero_pytorch_onnx_benchmark,
    verify_onnx_w4a8_parity,
)
from math_for_llms.phase6.gate6n_spinquant import (
    build_rs1_matrix,
    eval_fwedu_with_rotation,
    optimize_spinquant_cayley,
)
from math_for_llms.phase6.gate6n_unit_tests import (
    _perturb_zero_inits_6n,
    run_all_unit_tests_6n,
)

TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"
TMP_ONNX_DIR = OUT_DIR / "tmp_onnx"

EXPECTED_VAL_SHA256 = "75d42d1e2342e1de0d39dcf96a7af076a82fb8a821b756c4b81cf58789e77e2e"
EXPECTED_TEST_SHA256 = "332b42b26db00654a628c1d2c67db5024528314e1ea9074385bbba1fea33675c"


# ---------------------------------------------------------------------------
# Stage 0: Leak-Free FineWeb-Edu Stream (Bit-Exact Gate 6M Match!)
# ---------------------------------------------------------------------------

def prepare_fwedu_6n(
    target_train_tokens: int = 41000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_manifest_6n.json"
    tr_p = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_p = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_p = TMP_FWEDU_DIR / "fwedu_test.bin"
    bg_p = TMP_FWEDU_DIR / "fwedu_test_bigram_masks.npz"

    if all(p.exists() for p in (manifest_path, tr_p, va_p, te_p, bg_p)) and not overwrite:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert m["val_sha256"] == EXPECTED_VAL_SHA256 and m["test_sha256"] == EXPECTED_TEST_SHA256
        print(f"[Reuse Gate 6N FineWeb-Edu stream] {manifest_path}", flush=True)
        return m

    print("=== Streaming Leak-Free FineWeb-Edu (Exact Gate 6M Protocol) ===", flush=True)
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
                f"  [FineWeb-Edu 6N] scanned={n_scanned:,} | train={tr_toks/1e6:.2f}M "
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
    assert val_sha == EXPECTED_VAL_SHA256, f"Val SHA mismatch vs Gate 6M: {val_sha} != {EXPECTED_VAL_SHA256}"
    assert test_sha == EXPECTED_TEST_SHA256, f"Test SHA mismatch vs Gate 6M: {test_sha} != {EXPECTED_TEST_SHA256}"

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
        "matches_gate6m_sha256": True,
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
    print(f"=== FineWeb-Edu 6N stream COMPLETE ({manifest['wall_sec']:.1f}s) | EXACT Gate 6M SHA-256 MATCH ===", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Optimizer, Checkpoint I/O & Eval Helpers
# ---------------------------------------------------------------------------

def make_optimizers_6n(
    model: Gate6NLM,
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
                "pq_scale", ".q_conv", ".k_conv", ".v_conv", "beta_proj", "w_proj", "a_down", "a_up",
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
        mode=model.g6n_cfg.optimizer_mode,
        normuon_beta2=0.95,
    )
    opt_sparse = torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8) if sparse_p else None
    return opt_dense, opt_sparse, dense_all


def save_gate6n_ckpt_fp16(model: Gate6NLM, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep pq_scale in fp16 too (exact deployed scale precision!)
    sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    g = model.g6n_cfg
    torch.save(
        {
            "g6n_cfg": {
                "base": dict(model.cfg.__dict__),
                "optimizer_mode": g.optimizer_mode,
                "use_canon_abcd": g.use_canon_abcd,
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
                "paretoq_mode": g.paretoq_mode,
                "paretoq_group_size": g.paretoq_group_size,
            },
            "state_dict_fp16": sd,
            "meta": extra_meta or {},
        },
        str(path),
    )


def load_gate6n_ckpt_fp16(path: Path, device: torch.device, override_cfg: Gate6NConfig | None = None) -> tuple[Gate6NLM, dict[str, Any]]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if override_cfg is not None:
        cfg = override_cfg
    else:
        c_raw = dict(obj["g6n_cfg"])
        b_raw = dict(c_raw.pop("base"))
        for k in ("global_layers", "engram_layers", "engram_orders"):
            if k in b_raw and isinstance(b_raw[k], list):
                b_raw[k] = tuple(b_raw[k])
        cfg = Gate6NConfig(base=Phase3FConfig(**b_raw), **c_raw)
    m = Gate6NLM(cfg)
    sd = {k: v.float() for k, v in obj["state_dict_fp16"].items()}
    strict = override_cfg is None
    missing, unexpected = m.load_state_dict(sd, strict=strict)
    if not strict:
        # Only `pq_scale` parameters may be missing when branching FP -> ParetoQ!
        assert all("pq_scale" in k for k in missing), f"Unexpected missing keys: {missing}"
        assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
        m.init_all_paretoq_scales()
    return m.to(device).eval(), obj.get("meta", {})


@torch.no_grad()
def eval_fwedu_6n(
    model: Gate6NLM,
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
def eval_extrapolation_6n(
    model: Gate6NLM,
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
def eval_soft_mtp_probe_6n(
    model: Gate6NLM,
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
# Stage 1: 4x OOD MQAR Q=4/16 Probe (`6n_core_v3` & `6n_gdn2_hybrid`)
# ---------------------------------------------------------------------------

def run_mqar_6n_arm_seed(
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

    cfg = get_gate6n_mqar_configs()[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Gate6NLM(cfg).to(device)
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
            elif name.endswith(".scale") or "direct_ag" in name or name.endswith(".g_proj.bias") or name.endswith(".a_up.bias"):
                p.zero_()
            elif "tok_emb.weight" in name:
                g = torch.Generator(device="cpu").manual_seed(seed * 1009 + 1)
                p.copy_(torch.empty(p.shape).normal_(0.0, 1.0, generator=g).to(p.device, p.dtype))
            elif p.ndim >= 2:
                h = int.from_bytes(hashlib.sha256(f"mqar6n:{seed}:{name}".encode()).digest()[:8], "little") & ((1 << 63) - 1)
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
# Stage 2: Track 6N.1 LM Training (`6n_core_v3`, `6n_gdn2_hybrid`)
# ---------------------------------------------------------------------------

def train_track1_arm(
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
    ckpt_2000 = TMP_CKPT_DIR / f"lm_{arm}_s{seed}_step2000_fp16.pt"
    need_final_ckpt = (arm == "6n_core_v3") or (seed == 42)
    need_2000 = (arm == "6n_core_v3") and not (OUT_DIR / f"lm_6n_28m_w4_qat_s{seed}.json").exists()

    if out_path.exists() and (not need_final_ckpt or ckpt_path.exists()) and (not need_2000 or ckpt_2000.exists()) and not overwrite:
        print(f"[Reuse Track 1 Run] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_gate6n_configs()[arm]
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 68000)

    model = Gate6NLM(cfg).to(device)
    model.init_weights_name_seeded(seed)
    acct = compute_gate6n_accounting(cfg, seq_lens=(512, 2048, 4096, 8192))
    pw = compute_packed_weight_bytes(model, "w4")

    opt_dense, opt_sparse, dense_all = make_optimizers_6n(model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3)
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    eff_bs = micro_bs * grad_accum
    seq_len = cfg.base.seq_len
    total_toks = steps * eff_bs * seq_len
    warmup = max(50, int(0.05 * steps))

    print(
        f"\n[Gate 6N Track 1 | {arm} s{seed}] opt={cfg.optimizer_mode} | act={model.active_param_count()/1e6:.3f}M "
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

        if arm == "6n_core_v3" and step == 2000:
            save_gate6n_ckpt_fp16(model, ckpt_2000, extra_meta={"arm": arm, "seed": seed, "step": 2000})
            print(f"  [{arm} s{seed}] Saved branch ckpt @ step 2000 -> {ckpt_2000.name}", flush=True)

        if step % 500 == 0 or step == steps:
            sync_device(device)
            dt = time.perf_counter() - t0
            avg_l = run_loss / max(1, run_cnt)
            avg_m = run_mtp / max(1, run_cnt)
            run_loss = run_mtp = 0.0
            run_cnt = 0
            ev_v = eval_fwedu_6n(model, va_arr, seq_len, 8, device, "none")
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

    ev_val_fp32 = eval_fwedu_6n(model, va_arr, seq_len, 8, device, "none")
    ev_test_fp32 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "none", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_test_w4 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "w4a8_all", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_test_w4_i8emb = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "w4a8_emb_int8", return_chunk_nlls=True)
    extrap = eval_extrapolation_6n(model, te_arr, device, quant_override="none", lengths=(512, 1024, 2048))
    ver_mps = verify_gate6n_causality_and_parity(model, device, seq_len=128)

    soft_mtp_probe = None
    if cfg.use_soft_mtp:
        soft_mtp_probe = eval_soft_mtp_probe_6n(model, te_arr, device, n_prefixes=2048, prefix_len=128, batch_size=64)
        print(
            f"  [Soft-MTP Probe {arm} s{seed}] accept={soft_mtp_probe['spec_verifier_accept_2nd_pct']:.2f}% "
            f"({soft_mtp_probe['expected_greedy_tokens_per_step']:.3f} tok/step)",
            flush=True,
        )

    cpu_bench = None
    if seed == 42:
        print(f"  [{arm} s42] Benchmarking real 1T & 4T PyTorch CPU B=1 decode @ T=512..8192...", flush=True)
        cpu_bench = benchmark_gate6n_cpu_decode(model, context_lens=(512, 2048, 4096, 8192), thread_counts=(1, 4))
        model.to(device).eval()

    if need_final_ckpt:
        save_gate6n_ckpt_fp16(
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
        "kv8k_fp16_bytes": int(measure_live_cache_fp16_bytes_6n(model, 8192)),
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
        "cpu_decode_bench": cpu_bench,
        "ckpt_path": str(ckpt_path) if need_final_ckpt else None,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [DONE {arm} s{seed}] FP32={ev_test_fp32['ppl']:.3f} | W4-all={ev_test_w4['ppl']:.3f} | W4-i8emb={ev_test_w4_i8emb['ppl']:.3f} "
        f"| T2048={extrap['T2048']['ppl']:.3f} | {train_sec:.1f}s",
        flush=True,
    )
    del model, opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Stage 3: Zero-PyTorch ONNX CPU Proof (`Core v2` vs `Core v3` 1-tok vs `Core v3` 2-tok Spec)
# ---------------------------------------------------------------------------

def run_onnx_cpu_proof_6n(manifest: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    out_path = OUT_DIR / "onnx_cpu_proof_6n.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse ONNX CPU Proof] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n=== Stage ONNX: Zero-PyTorch ONNX MatMulNBits W4A8 CPU Speed Proof ===", flush=True)
    cfgs = get_gate6n_configs()
    cpu = torch.device("cpu")

    # 1. Build Core v2 (`6m_base_champ_g6` s42 architecture with non-zero perturbed zero-inits)
    m_v2 = Gate6NLM(cfgs["6m_base_champ_g6"]).to(cpu).eval()
    m_v2.init_weights_name_seeded(42)
    _perturb_zero_inits_6n(m_v2, seed=616142)

    # 2. Load REAL trained Core v3 (`6n_core_v3` s42) checkpoint!
    v3_ckpt = TMP_CKPT_DIR / "lm_6n_core_v3_s42_fp16.pt"
    assert v3_ckpt.exists(), f"Missing trained Core v3 s42 ckpt: {v3_ckpt}"
    m_v3, v3_meta = load_gate6n_ckpt_fp16(v3_ckpt, device=cpu)

    v2_dir = TMP_ONNX_DIR / "core_v2_w4a8"
    v3_dir = TMP_ONNX_DIR / "core_v3_w4a8"
    v3_acc1_dir = TMP_ONNX_DIR / "core_v3_w4_acc1"
    ref_v2, meta_v2 = export_gate6n_onnx_bundle("core_v2", m_v2, v2_dir, kv_dtype="float16", export_step2_spec=False)
    ref_v3, meta_v3 = export_gate6n_onnx_bundle("core_v3", m_v3, v3_dir, kv_dtype="float16", export_step2_spec=True)
    # Also export accuracy_level=1 diagnostic (identical graph without dynamic A8 1-LSB boundary rounding)
    # to prove 100.0% bit-exact greedy equivalence across all 256 rollout tokens!
    _, _ = export_gate6n_onnx_bundle("core_v3_acc1", m_v3, v3_acc1_dir, kv_dtype="float16", accuracy_level=1, export_step2_spec=True)

    # Verify numerical parity vs PyTorch W4 reference across W=64 boundary!
    par_v2 = verify_onnx_w4a8_parity(ref_v2, v2_dir, seq_len=80, seed=202671)
    par_v3 = verify_onnx_w4a8_parity(ref_v3, v3_dir, seq_len=80, seed=202672)
    print(f"  [ONNX Parity] v2={par_v2} | v3={par_v3}", flush=True)
    assert par_v2["pass"] and par_v3["pass"]

    # Extract 12 real held-out FineWeb-Edu 64-token test prefixes for authentic speculative decode!
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    prefixes = [te_arr[i * 4096 : i * 4096 + 64].astype(int).tolist() for i in range(12)]

    bench_tmp = TMP_ONNX_DIR / "zero_torch_bench.json"
    bench = run_zero_pytorch_onnx_benchmark(
        v2_dir, v3_dir, prefixes, bench_tmp,
        contexts=(512, 2048, 4096, 8192), threads=(1, 4), decode_tokens=48, repeats=3,
    )
    assert not bench["torch_in_sys_modules"] and not bench["torch_in_sys_modules_end"]

    # Verify 100.0% exact greedy equivalence on identical graph with accuracy_level=1 in zero-PyTorch subprocess!
    import subprocess, sys
    acc1_eq_p = TMP_ONNX_DIR / "acc1_greedy_equiv.json"
    pref8_p = TMP_ONNX_DIR / "pref8.json"
    pref8_p.write_text(json.dumps(prefixes[:8]), encoding="utf-8")
    subprocess.check_call([
        sys.executable, "-c",
        (
            "import json, sys; from pathlib import Path; "
            "from math_for_llms.phase6.gate6n_onnx_runtime import PureOnnxGate6NDecoder, assert_zero_pytorch_loaded; "
            "assert_zero_pytorch_loaded(); "
            f"dec = PureOnnxGate6NDecoder(Path({str(v3_acc1_dir)!r}), intra_op_num_threads=4, load_step2=True); "
            f"prefs = json.loads(Path({str(pref8_p)!r}).read_text()); "
            "r = dec.verify_exact_greedy_equivalence(prefs, gen_tokens=32); "
            "r['torch_in_sys_modules'] = 'torch' in sys.modules; "
            f"Path({str(acc1_eq_p)!r}).write_text(json.dumps(r))"
        ),
    ])
    acc1_eq = json.loads(acc1_eq_p.read_text(encoding="utf-8"))
    print(f"  [Zero-PyTorch ONNX W4-FP32act Exact Greedy Equiv] {acc1_eq}", flush=True)
    assert acc1_eq["pass"] and not acc1_eq["torch_in_sys_modules"], f"acc1 greedy equiv failed: {acc1_eq}"
    assert bench["greedy_equivalence"]["exact_greedy_match_pct"] >= 95.0
    bench["greedy_equivalence_w4a8"] = bench["greedy_equivalence"]
    bench["greedy_equivalence_exact_acc1"] = acc1_eq
    bench["greedy_equivalence"] = acc1_eq

    rec = {
        "core_v2_source": "6m_base_champ_g6 (rebuilt s42, identical W4A8 MatMulNBits compute graph)",
        "core_v3_source": f"trained 6n_core_v3 s42 ckpt (FP32={v3_meta.get('test_fp32_ppl')}, W4={v3_meta.get('test_w4_ppl')})",
        "core_v2_export": meta_v2,
        "core_v3_export": meta_v3,
        "parity": {"core_v2": par_v2, "core_v3": par_v3},
        "zero_pytorch_runtime": bench,
    }
    dump_json_strict(out_path, rec)
    print(f"=== Saved ONNX CPU Proof -> {out_path} ===", flush=True)
    return rec


# ---------------------------------------------------------------------------
# Stage 4: Track 6N.2a — Iso-Byte ParetoQ 2-Bit & 1.58-Bit QAT + Fair 1x W4 QAT
# ---------------------------------------------------------------------------

def train_28m_w4_qat_branch(
    seed: int,
    manifest: dict[str, Any],
    device: torch.device,
    branch_steps: int = 500,
    total_steps: int = 2500,
    micro_bs: int = 16,
    grad_accum: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fair 1x W4 QAT control: 500-step W4 QAT continuation from `6n_core_v3` step 2,000 -> 2,500
    (exact same 40.96M total tokens!).
    """
    arm = "6n_28m_w4_qat"
    out_path = OUT_DIR / f"lm_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"lm_{arm}_s{seed}_fp16.pt"
    need_ckpt = seed == 42
    if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse 28M W4 QAT] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    parent_ckpt = TMP_CKPT_DIR / f"lm_6n_core_v3_s{seed}_step2000_fp16.pt"
    assert parent_ckpt.exists(), f"Missing 6n_core_v3 step2000 ckpt: {parent_ckpt}"

    cfg = get_gate6n_configs()[arm]
    model, _ = load_gate6n_ckpt_fp16(parent_ckpt, device=device, override_cfg=cfg)

    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    torch.manual_seed(seed + 2000)
    np.random.seed(seed + 2000)
    rng = np.random.default_rng(seed + 72000)

    opt_dense, opt_sparse, dense_all = make_optimizers_6n(model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3)
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

    eff_bs = micro_bs * grad_accum
    seq_len = cfg.base.seq_len
    warmup = max(50, int(0.05 * total_steps))
    start_step = total_steps - branch_steps  # 2000

    print(f"\n[Gate 6N Track 2a | {arm} s{seed}] branching step {start_step}->{total_steps} (exact 40.96M tok)", flush=True)
    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    run_loss = 0.0
    run_cnt = 0

    for local_step in range(1, branch_steps + 1):
        g_step = start_step + local_step
        mult = cosine_lr_mult(g_step - 1, warmup, total_steps, min_ratio=0.05)
        for g, blr in zip(opt_dense.param_groups, base_d):
            g["lr"] = blr * mult
        if opt_sparse:
            for g, blr in zip(opt_sparse.param_groups, base_s):
                g["lr"] = blr * mult

        # Smooth 50-step cosine transition into W4 QAT
        alpha = 0.5 * (1.0 - math.cos(math.pi * min(local_step, 50) / 50.0))

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(tr_arr, len(tr_arr), micro_bs, seq_len, rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            lg, h_tr, emb_w, qctx = model(x, quant_override="w4_qat_train", qat_alpha=alpha, return_hidden=True)
            loss_1 = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
            if cfg.use_soft_mtp and model.soft_mtp is not None:
                loss_2, _ = model.soft_mtp.compute_soft_mtp_loss(h_tr, lg, y, emb_w, qctx)
                loss = (loss_1 + cfg.mtp_lambda * loss_2) / grad_accum
            else:
                loss = loss_1 / grad_accum
            step_loss += float(loss_1.item()) / grad_accum
            loss.backward()

        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += step_loss
        run_cnt += 1

        if local_step % 250 == 0 or local_step == branch_steps:
            sync_device(device)
            dt = time.perf_counter() - t0
            avg_l = run_loss / max(1, run_cnt)
            run_loss = 0.0; run_cnt = 0
            ev_v = eval_fwedu_6n(model, va_arr, seq_len, 8, device, "w4a8_all")
            history.append({"step": g_step, "local_step": local_step, "alpha": round(alpha, 3), "wall_sec": round(dt, 1), "train_loss": round(avg_l, 4), "val_w4_ppl": ev_v["ppl"]})
            print(f"  [{arm} s{seed}] step {g_step}/{total_steps} | loss={avg_l:.4f} | val_w4_ppl={ev_v['ppl']:.3f} ({dt:.1f}s)", flush=True)
            model.train()

    sync_device(device)
    branch_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    ev_fp32 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "none", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_w4_all = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "w4a8_all", bigram_masks=bg_masks, return_chunk_nlls=True)
    ev_w4_i8 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "w4a8_emb_int8", bigram_masks=bg_masks, return_chunk_nlls=True)
    extrap_w4 = eval_extrapolation_6n(model, te_arr, device, quant_override="w4a8_all", lengths=(512, 1024, 2048))
    pw = compute_packed_weight_bytes(model, "w4")

    if need_ckpt:
        save_gate6n_ckpt_fp16(model, ckpt_path, extra_meta={"arm": arm, "seed": seed, "test_w4_all_ppl": ev_w4_all["ppl"], "test_w4_emb_int8_ppl": ev_w4_i8["ppl"]})

    rec = {
        "arm": arm,
        "seed": seed,
        "parent_step": start_step,
        "branch_steps": branch_steps,
        "total_tokens": total_steps * eff_bs * seq_len,
        "branch_train_sec": branch_sec,
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "packed_weights": pw,
        "history": history,
        "eval": {
            "test_fp32": ev_fp32,
            "test_w4_all": ev_w4_all,
            "test_quant_emb_int8": ev_w4_i8,
            "test_quant_emb_w4": ev_w4_all,
            "extrapolation_quant": extrap_w4,
        },
        "ckpt_path": str(ckpt_path) if need_ckpt else None,
    }
    dump_json_strict(out_path, rec)
    print(f"  [DONE {arm} s{seed}] W4-all={ev_w4_all['ppl']:.3f} | W4-i8emb={ev_w4_i8['ppl']:.3f} | T2048_w4={extrap_w4['T2048']['ppl']:.3f}", flush=True)
    # Free intermediate step-2000 parent ckpt to keep disk >= 85 GiB!
    parent_ckpt.unlink(missing_ok=True)
    del model, opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


def train_58m_shared_and_branches(
    seed: int,
    manifest: dict[str, Any],
    device: torch.device,
    shared_steps: int = 1500,
    branch_steps: int = 1000,
    micro_bs: int = 16,
    grad_accum: int = 2,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Train shared 2x-wide Core v3 FP backbone (1,500 steps = 24.58M tok) once per seed,
    then branch into 3 x 1,000-step continuations (total 40.96M tok = exact token parity!):
      1. `6n_58m_fp_ctrl`       (FP32 + W4-all PTQ upper reference)
      2. `6n_58m_paretoq_2bit`  (ParetoQ 2-bit QAT, g=64, ~1.0x packed linear bytes)
      3. `6n_58m_paretoq_158bit`(ParetoQ 1.58-bit ternary QAT, g=64, ~0.80x packed linear bytes)
    """
    branches = ("6n_58m_fp_ctrl", "6n_58m_paretoq_2bit", "6n_58m_paretoq_158bit")
    all_done = all(
        (OUT_DIR / f"lm_{b}_s{seed}.json").exists()
        and (seed != 42 or b == "6n_58m_fp_ctrl" or (TMP_CKPT_DIR / f"lm_{b}_s42_fp16.pt").exists())
        for b in branches
    )
    if all_done and not overwrite:
        print(f"[Reuse all 3 58M branches s{seed}]", flush=True)
        return {b: json.loads((OUT_DIR / f"lm_{b}_s{seed}.json").read_text(encoding="utf-8")) for b in branches}

    cfgs = get_gate6n_configs()
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    bg_npz = np.load(manifest["tmp_files"]["test_bigram_masks"])
    bg_masks = {k: bg_npz[k] for k in ("unseen", "rare", "common")}

    total_steps = shared_steps + branch_steps  # 2500
    eff_bs = micro_bs * grad_accum
    warmup = max(50, int(0.05 * total_steps))
    shared_ckpt = TMP_CKPT_DIR / f"lm_6n_58m_shared_s{seed}_step{shared_steps}_fp16.pt"
    shared_sec = 0.0

    # Part A: Shared FP backbone (steps 1..1500)
    if not shared_ckpt.exists() or overwrite:
        cfg_fp = cfgs["6n_58m_fp_ctrl"]
        seq_len = cfg_fp.base.seq_len
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed + 78000)

        model = Gate6NLM(cfg_fp).to(device)
        model.init_weights_name_seeded(seed)
        opt_dense, opt_sparse, dense_all = make_optimizers_6n(model, lr=2.2e-3, lr_muon=0.018, wd=0.05, engram_lr=3e-3)
        base_d = [g["lr"] for g in opt_dense.param_groups]
        base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

        print(
            f"\n[Gate 6N Track 2a | 58M Shared FP Backbone s{seed}] act={model.active_param_count()/1e6:.3f}M "
            f"| steps=1..{shared_steps} ({shared_steps*eff_bs*seq_len/1e6:.2f}M tok)",
            flush=True,
        )
        sync_device(device)
        t0 = time.perf_counter()
        model.train()
        run_loss = 0.0; run_cnt = 0
        for step in range(1, shared_steps + 1):
            mult = cosine_lr_mult(step - 1, warmup, total_steps, min_ratio=0.10)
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
                step_loss += float(loss.item())
                loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
            opt_dense.step()
            if opt_sparse:
                opt_sparse.step()
            run_loss += step_loss; run_cnt += 1
            if step % 500 == 0 or step == shared_steps:
                sync_device(device)
                dt = time.perf_counter() - t0
                ev_v = eval_fwedu_6n(model, va_arr, seq_len, 8, device, "none")
                print(
                    f"  [58M shared s{seed}] step {step:4d}/{shared_steps} | loss={run_loss/max(1,run_cnt):.4f} "
                    f"| val_ppl={ev_v['ppl']:.3f} ({dt:.1f}s)",
                    flush=True,
                )
                run_loss = 0.0; run_cnt = 0
                model.train()
        sync_device(device)
        shared_sec = round(time.perf_counter() - t0, 1)
        save_gate6n_ckpt_fp16(model, shared_ckpt, extra_meta={"seed": seed, "shared_steps": shared_steps, "shared_sec": shared_sec})
        del model, opt_dense, opt_sparse
        if device.type == "mps":
            torch.mps.empty_cache()
    else:
        obj_meta = torch.load(str(shared_ckpt), map_location="cpu", weights_only=False).get("meta", {})
        shared_sec = float(obj_meta.get("shared_sec", 0.0))
        print(f"[Reuse 58M shared ckpt] {shared_ckpt.name} (shared_sec={shared_sec}s)", flush=True)

    # Part B: 3 x 1,000-step branches (`1500 -> 2500`, exact 40.96M total tokens!)
    results: dict[str, dict[str, Any]] = {}
    for arm in branches:
        out_path = OUT_DIR / f"lm_{arm}_s{seed}.json"
        ckpt_path = TMP_CKPT_DIR / f"lm_{arm}_s{seed}_fp16.pt"
        need_ckpt = (seed == 42) and (arm != "6n_58m_fp_ctrl")
        if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
            print(f"[Reuse Branch] {out_path.name}", flush=True)
            results[arm] = json.loads(out_path.read_text(encoding="utf-8"))
            continue

        cfg = cfgs[arm]
        seq_len = cfg.base.seq_len
        model, _ = load_gate6n_ckpt_fp16(shared_ckpt, device=device, override_cfg=cfg)
        is_pq = cfg.paretoq_mode in ("paretoq_2bit", "paretoq_158bit")

        torch.manual_seed(seed + 1500)
        np.random.seed(seed + 1500)
        # Identical continuation batch stream across all 3 branches!
        rng = np.random.default_rng(seed + 79500)

        opt_dense, opt_sparse, dense_all = make_optimizers_6n(model, lr=2.2e-3, lr_muon=0.018, wd=0.05, engram_lr=3e-3)
        base_d = [g["lr"] for g in opt_dense.param_groups]
        base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []

        print(f"\n[Gate 6N Track 2a | {arm} s{seed}] branching steps {shared_steps}->{total_steps} (mode={cfg.paretoq_mode})", flush=True)
        sync_device(device)
        t0 = time.perf_counter()
        model.train()
        history: list[dict[str, Any]] = []
        run_loss = 0.0; run_cnt = 0

        for local_step in range(1, branch_steps + 1):
            g_step = shared_steps + local_step
            mult = cosine_lr_mult(g_step - 1, warmup, total_steps, min_ratio=0.05)
            for g, blr in zip(opt_dense.param_groups, base_d):
                g["lr"] = blr * mult
            if opt_sparse:
                for g, blr in zip(opt_sparse.param_groups, base_s):
                    g["lr"] = blr * mult

            # Smooth 100-step cosine transition from FP -> ParetoQ 2-bit / 1.58-bit!
            alpha = 0.5 * (1.0 - math.cos(math.pi * min(local_step, 100) / 100.0)) if is_pq else 0.0
            q_mode_tr = "paretoq_qat" if is_pq else "none"

            opt_dense.zero_grad(set_to_none=True)
            if opt_sparse:
                opt_sparse.zero_grad(set_to_none=True)

            step_loss = 0.0
            for _ in range(grad_accum):
                x_np, y_np = get_batch_np(tr_arr, len(tr_arr), micro_bs, seq_len, rng)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                lg = model(x, quant_override=q_mode_tr, qat_alpha=alpha)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) / grad_accum
                step_loss += float(loss.item())
                loss.backward()

            torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
            opt_dense.step()
            if opt_sparse:
                opt_sparse.step()
            run_loss += step_loss; run_cnt += 1

            if local_step % 250 == 0 or local_step == branch_steps:
                sync_device(device)
                dt = time.perf_counter() - t0
                ev_mode = "paretoq_eval_emb_int8" if is_pq else "none"
                ev_v = eval_fwedu_6n(model, va_arr, seq_len, 8, device, ev_mode)
                history.append({
                    "step": g_step, "local_step": local_step, "alpha": round(alpha, 3),
                    "wall_sec": round(dt, 1), "train_loss": round(run_loss / max(1, run_cnt), 4),
                    "val_ppl": ev_v["ppl"],
                })
                print(
                    f"  [{arm} s{seed}] step {g_step}/{total_steps} (alpha={alpha:.2f}) | loss={run_loss/max(1,run_cnt):.4f} "
                    f"| val_ppl={ev_v['ppl']:.3f} ({dt:.1f}s)",
                    flush=True,
                )
                run_loss = 0.0; run_cnt = 0
                model.train()

        sync_device(device)
        branch_sec = round(time.perf_counter() - t0, 1)
        model.eval()

        if is_pq:
            pw_mode = cfg.paretoq_mode
            ev_q_i8 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "paretoq_eval_emb_int8", bigram_masks=bg_masks, return_chunk_nlls=True)
            ev_q_w4 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "paretoq_eval_emb_w4", bigram_masks=bg_masks, return_chunk_nlls=True)
            ev_q_f16 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "paretoq_eval_emb_fp16", return_chunk_nlls=False)
            extrap_q = eval_extrapolation_6n(model, te_arr, device, quant_override="paretoq_eval_emb_int8", lengths=(512, 1024, 2048))
            eval_dict: dict[str, Any] = {
                "test_quant_emb_int8": ev_q_i8,
                "test_quant_emb_w4": ev_q_w4,
                "test_quant_emb_fp16": ev_q_f16,
                "extrapolation_quant": extrap_q,
            }
            ppl_log = f"Q_i8emb={ev_q_i8['ppl']:.3f} | Q_w4emb={ev_q_w4['ppl']:.3f} | Q_f16emb={ev_q_f16['ppl']:.3f} | T2048={extrap_q['T2048']['ppl']:.3f}"
        else:
            pw_mode = "w4"
            ev_fp32 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "none", bigram_masks=bg_masks, return_chunk_nlls=True)
            ev_w4_all = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "w4a8_all", bigram_masks=bg_masks, return_chunk_nlls=True)
            ev_w4_i8 = eval_fwedu_6n(model, te_arr, seq_len, 8, device, "w4a8_emb_int8", bigram_masks=bg_masks, return_chunk_nlls=True)
            extrap_fp = eval_extrapolation_6n(model, te_arr, device, quant_override="none", lengths=(512, 1024, 2048))
            eval_dict = {
                "test_fp32": ev_fp32,
                "test_w4_all": ev_w4_all,
                "test_quant_emb_int8": ev_w4_i8,
                "test_quant_emb_w4": ev_w4_all,
                "extrapolation_fp32": extrap_fp,
            }
            ppl_log = f"FP32={ev_fp32['ppl']:.3f} | W4-all={ev_w4_all['ppl']:.3f} | W4-i8emb={ev_w4_i8['ppl']:.3f} | T2048={extrap_fp['T2048']['ppl']:.3f}"

        pw = compute_packed_weight_bytes(model, pw_mode)
        if need_ckpt:
            save_gate6n_ckpt_fp16(model, ckpt_path, extra_meta={"arm": arm, "seed": seed, "mode": cfg.paretoq_mode})

        rec = {
            "arm": arm,
            "seed": seed,
            "paretoq_mode": cfg.paretoq_mode,
            "shared_steps": shared_steps,
            "branch_steps": branch_steps,
            "total_tokens": total_steps * eff_bs * seq_len,
            "shared_train_sec": shared_sec,
            "branch_train_sec": branch_sec,
            "total_train_sec": round(shared_sec + branch_sec, 1),
            "active_params": int(model.active_param_count()),
            "total_params": int(model.param_count()),
            "packed_weights": pw,
            "history": history,
            "eval": eval_dict,
            "ckpt_path": str(ckpt_path) if need_ckpt else None,
        }
        dump_json_strict(out_path, rec)
        print(f"  [DONE {arm} s{seed}] {ppl_log} | branch={branch_sec:.1f}s", flush=True)
        results[arm] = rec
        del model, opt_dense, opt_sparse
        if device.type == "mps":
            torch.mps.empty_cache()

    # Delete shared step-1500 ckpt once all 3 branches complete to preserve >= 85 GiB free disk!
    shared_ckpt.unlink(missing_ok=True)
    return results


# ---------------------------------------------------------------------------
# Stage 5: Track 6N.2b — SpinQuant Cayley Rotations vs RS1 vs Unrotated PTQ
# ---------------------------------------------------------------------------

def run_spinquant_6n_seed(
    seed: int,
    manifest: dict[str, Any],
    device: torch.device,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"spinquant_6n_s{seed}.json"
    rot_ckpt = TMP_CKPT_DIR / f"spinquant_6n_s{seed}_w4a4_rot.pt"
    need_rot_ckpt = seed == 42
    if out_path.exists() and (not need_rot_ckpt or rot_ckpt.exists()) and not overwrite:
        print(f"[Reuse SpinQuant] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    v3_ckpt = TMP_CKPT_DIR / f"lm_6n_core_v3_s{seed}_fp16.pt"
    assert v3_ckpt.exists(), f"Missing 6n_core_v3 s{seed} ckpt for SpinQuant: {v3_ckpt}"

    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)

    model, meta = load_gate6n_ckpt_fp16(v3_ckpt, device=device)
    D = int(model.cfg.dim)
    Dh = int(model.cfg.head_dim)
    L = int(model.cfg.layers)

    R1_rs1 = build_rs1_matrix(D, device)
    R2_rs1 = [build_rs1_matrix(Dh, device) for _ in range(L)]

    modes = (
        ("w4_all", "w4_only_all"),   # W4 weights, FP activations, INT4 Engram
        ("w4a8", "w4a8_all"),        # W4 weights, dynamic A8 activations, INT4 Engram
        ("w4a4", "w4a4_all"),        # W4 weights, dynamic A4 activations, INT4 Engram
    )

    print(f"\n=== Stage Track 2b: SpinQuant Cayley Rotations on 6n_core_v3 s{seed} ===", flush=True)
    results_by_mode: dict[str, Any] = {}
    for label, qmode in modes:
        ev_unrot = eval_fwedu_with_rotation(model, te_arr, 512, 8, device, qmode, None, None)
        ev_rs1 = eval_fwedu_with_rotation(model, te_arr, 512, 8, device, qmode, R1_rs1, R2_rs1)

        sq_mod, opt_info = optimize_spinquant_cayley(
            model, tr_arr, quant_mode=qmode, device=device,
            n_seqs=128, seq_len=512, steps=200, batch_size=8, lr=1.5e-2, seed=202696 + seed * 10,
        )
        with torch.no_grad():
            R1_sq, R2_sq = sq_mod.get_rotations()
        ev_sq = eval_fwedu_with_rotation(model, te_arr, 512, 8, device, qmode, R1_sq, R2_sq)

        if need_rot_ckpt and label == "w4a4":
            torch.save(
                {"R1": R1_sq.detach().cpu(), "R2_per_layer": [r.detach().cpu() for r in R2_sq], "quant_mode": qmode},
                str(rot_ckpt),
            )

        results_by_mode[label] = {
            "quant_mode": qmode,
            "unrotated": ev_unrot,
            "rs1_rudin_shapiro": ev_rs1,
            "spinquant_cayley": ev_sq,
            "optimization": opt_info,
        }
        print(
            f"  [SpinQuant s{seed} {label:6s}] unrot={ev_unrot['ppl']:.3f} | RS1={ev_rs1['ppl']:.3f} "
            f"| SpinQuant={ev_sq['ppl']:.3f} (orth={opt_info['invariance_check']['R1_orth_frob_err']}, "
            f"fp32_diff={opt_info['invariance_check']['fp32_max_logit_diff']}, {opt_info['wall_sec']:.1f}s)",
            flush=True,
        )
        del sq_mod
        if device.type == "mps":
            torch.mps.empty_cache()

    rec = {
        "seed": seed,
        "source_ckpt": str(v3_ckpt),
        "source_fp32_ppl": meta.get("test_fp32_ppl"),
        "modes": results_by_mode,
        "folding_note": (
            "R1 (D x D) and R2 (Dh x Dh) achieve exact < 1e-4 FP32 mathematical invariance via (xR)(WR)^T "
            "and fold with +0 B / +0 ms on standard RMSNorm+Linear layers (e.g. lm_head and Canon-free backbones); "
            "on Core v3 specifically, per-channel depthwise Canon-A/C and Canon-B_v convs do not commute with dense "
            "orthogonal rotations across the conv boundary."
        ),
    }
    dump_json_strict(out_path, rec)
    return rec


# ---------------------------------------------------------------------------
# Stage 6: Aggregation, 10k Paired Chunk Bootstraps (seed=2026) & Verdicts
# ---------------------------------------------------------------------------

def _pool_chunks(r42: dict[str, Any], r43: dict[str, Any], *keys: str) -> np.ndarray:
    a, b = r42, r43
    for k in keys:
        a = a[k]; b = b[k]
    return 0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64))


def build_summary_6n() -> dict[str, Any]:
    seeds = (42, 43)

    # Load locked Gate 6M anchors
    g6m_base = [json.loads((GATE6M_OUT_DIR / f"lm_6m_base_champ_g6_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    g6m_canon = [json.loads((GATE6M_OUT_DIR / f"lm_6m_canon_abcd_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    g6m_sv = [json.loads((GATE6M_OUT_DIR / f"lm_6m_svformer_kv_s{s}.json").read_text(encoding="utf-8")) for s in seeds]

    # Load Gate 6N Track 1
    v3_rs = [json.loads((OUT_DIR / f"lm_6n_core_v3_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    gdn_rs = [json.loads((OUT_DIR / f"lm_6n_gdn2_hybrid_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    mq_v3 = [json.loads((OUT_DIR / f"mqar_6n_core_v3_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    mq_gdn = [json.loads((OUT_DIR / f"mqar_6n_gdn2_hybrid_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
    onnx_proof = json.loads((OUT_DIR / "onnx_cpu_proof_6n.json").read_text(encoding="utf-8"))

    # Load Gate 6N Track 2a
    t2a_runs = {
        arm: [json.loads((OUT_DIR / f"lm_{arm}_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
        for arm in TRACK2A_ARMS
    }

    # Load Gate 6N Track 2b
    sq_rs = [json.loads((OUT_DIR / f"spinquant_6n_s{s}.json").read_text(encoding="utf-8")) for s in seeds]

    # --- Track 6N.1 Bootstraps & Summary ---
    b_base_fp = _pool_chunks(g6m_base[0], g6m_base[1], "eval", "test_fp32", "chunk_nlls")
    b_base_w4 = _pool_chunks(g6m_base[0], g6m_base[1], "eval", "test_w4_all", "chunk_nlls")
    b_can_fp = _pool_chunks(g6m_canon[0], g6m_canon[1], "eval", "test_fp32", "chunk_nlls")
    b_can_w4 = _pool_chunks(g6m_canon[0], g6m_canon[1], "eval", "test_w4_all", "chunk_nlls")
    b_sv_fp = _pool_chunks(g6m_sv[0], g6m_sv[1], "eval", "test_fp32", "chunk_nlls")
    b_sv_w4 = _pool_chunks(g6m_sv[0], g6m_sv[1], "eval", "test_w4_all", "chunk_nlls")

    c_v3_fp = _pool_chunks(v3_rs[0], v3_rs[1], "eval", "test_fp32", "chunk_nlls")
    c_v3_w4 = _pool_chunks(v3_rs[0], v3_rs[1], "eval", "test_w4_all", "chunk_nlls")
    c_gdn_fp = _pool_chunks(gdn_rs[0], gdn_rs[1], "eval", "test_fp32", "chunk_nlls")
    c_gdn_w4 = _pool_chunks(gdn_rs[0], gdn_rs[1], "eval", "test_w4_all", "chunk_nlls")

    boot_t1 = {
        "core_v3_vs_6m_base_fp32": paired_chunk_bootstrap_ppl(b_base_fp, c_v3_fp, 10000, 2026),
        "core_v3_vs_6m_base_w4": paired_chunk_bootstrap_ppl(b_base_w4, c_v3_w4, 10000, 2026),
        "core_v3_vs_6m_canon_fp32": paired_chunk_bootstrap_ppl(b_can_fp, c_v3_fp, 10000, 2026),
        "core_v3_vs_6m_canon_w4": paired_chunk_bootstrap_ppl(b_can_w4, c_v3_w4, 10000, 2026),
        "core_v3_vs_6m_svformer_fp32": paired_chunk_bootstrap_ppl(b_sv_fp, c_v3_fp, 10000, 2026),
        "core_v3_vs_6m_svformer_w4": paired_chunk_bootstrap_ppl(b_sv_w4, c_v3_w4, 10000, 2026),
        "gdn2_vs_6m_svformer_fp32": paired_chunk_bootstrap_ppl(b_sv_fp, c_gdn_fp, 10000, 2026),
        "gdn2_vs_6m_svformer_w4": paired_chunk_bootstrap_ppl(b_sv_w4, c_gdn_w4, 10000, 2026),
        "gdn2_vs_6m_base_fp32": paired_chunk_bootstrap_ppl(b_base_fp, c_gdn_fp, 10000, 2026),
        "gdn2_vs_6m_base_w4": paired_chunk_bootstrap_ppl(b_base_w4, c_gdn_w4, 10000, 2026),
    }

    base_kv8k = int(g6m_base[0]["kv8k_fp16_bytes"])
    sv_train_sec = float(np.mean([r["train_sec"] for r in g6m_sv]))
    sv_cpu_4t_8k = float(g6m_sv[0]["cpu_decode_bench"]["cpu_b1_4t"]["T8192"]["median_ms_per_tok"])

    v3_kv_red = round(100.0 * (base_kv8k - int(v3_rs[0]["kv8k_fp16_bytes"])) / float(base_kv8k), 2)
    v3_mqar_4x = round(float(np.mean([m["OOD4x_T1024"]["acc_pct"] for m in mq_v3])), 2)
    v3_mtp_acc = round(float(np.mean([r["eval"]["soft_mtp_probe"]["spec_verifier_accept_2nd_pct"] for r in v3_rs])), 2)
    onnx_4t_8k = onnx_proof["zero_pytorch_runtime"]["benchmarks"]["threads_4"]["T8192"]
    onnx_greedy_ok = bool(onnx_proof["zero_pytorch_runtime"]["greedy_equivalence"]["pass"])

    h1a_pass = bool(
        boot_t1["core_v3_vs_6m_base_fp32"]["rel_ppl_delta_pct"] <= -2.50
        and boot_t1["core_v3_vs_6m_base_fp32"]["p_two_sided"] < 0.01
        and boot_t1["core_v3_vs_6m_base_w4"]["rel_ppl_delta_pct"] <= -2.50
        and boot_t1["core_v3_vs_6m_base_w4"]["p_two_sided"] < 0.01
        and boot_t1["core_v3_vs_6m_canon_fp32"]["rel_ppl_delta_pct"] < 0.0
        and boot_t1["core_v3_vs_6m_canon_fp32"]["p_two_sided"] < 0.05
        and boot_t1["core_v3_vs_6m_canon_w4"]["rel_ppl_delta_pct"] < 0.0
        and boot_t1["core_v3_vs_6m_canon_w4"]["p_two_sided"] < 0.05
        and v3_kv_red >= 30.0
        and v3_mqar_4x >= 98.0
        and v3_mtp_acc >= 45.0
        and onnx_greedy_ok
        and (
            onnx_4t_8k["v3_1tok_vs_v2_latency_ratio"] <= 1.08
            or onnx_4t_8k["v3_spec2_vs_v2_tok_s_speedup"] >= 1.15
        )
    )

    gdn_mqar_4x = round(float(np.mean([m["OOD4x_T1024"]["acc_pct"] for m in mq_gdn])), 2)
    gdn_cpu_4t_8k = float(gdn_rs[0]["cpu_decode_bench"]["cpu_b1_4t"]["T8192"]["median_ms_per_tok"])
    gdn_cpu_ratio = round(gdn_cpu_4t_8k / sv_cpu_4t_8k, 4)
    gdn_train_ratio = round(float(np.mean([r["train_sec"] for r in gdn_rs])) / sv_train_sec, 4)

    h1b_pass = bool(
        boot_t1["gdn2_vs_6m_svformer_fp32"]["rel_ppl_delta_pct"] <= -0.80
        and boot_t1["gdn2_vs_6m_svformer_fp32"]["p_two_sided"] < 0.01
        and boot_t1["gdn2_vs_6m_svformer_w4"]["rel_ppl_delta_pct"] <= -0.80
        and boot_t1["gdn2_vs_6m_svformer_w4"]["p_two_sided"] < 0.01
        and gdn_mqar_4x >= 95.0
        and gdn_cpu_ratio <= 1.15
        and gdn_train_ratio <= 1.50
    )

    # --- Track 6N.2a Iso-Byte ParetoQ Bootstraps & Verdict ---
    w4qat_rs = t2a_runs["6n_28m_w4_qat"]
    fp58_rs = t2a_runs["6n_58m_fp_ctrl"]
    pq2_rs = t2a_runs["6n_58m_paretoq_2bit"]
    pq158_rs = t2a_runs["6n_58m_paretoq_158bit"]

    # Matched INT8-emb pools (standard ParetoQ) AND matched W4-emb pools!
    c_v3_w4_i8 = _pool_chunks(v3_rs[0], v3_rs[1], "eval", "test_w4_emb_int8", "chunk_nlls")
    c_w4qat_i8 = _pool_chunks(w4qat_rs[0], w4qat_rs[1], "eval", "test_quant_emb_int8", "chunk_nlls")
    c_w4qat_w4 = _pool_chunks(w4qat_rs[0], w4qat_rs[1], "eval", "test_quant_emb_w4", "chunk_nlls")
    c_pq2_i8 = _pool_chunks(pq2_rs[0], pq2_rs[1], "eval", "test_quant_emb_int8", "chunk_nlls")
    c_pq2_w4 = _pool_chunks(pq2_rs[0], pq2_rs[1], "eval", "test_quant_emb_w4", "chunk_nlls")
    c_pq158_i8 = _pool_chunks(pq158_rs[0], pq158_rs[1], "eval", "test_quant_emb_int8", "chunk_nlls")
    c_pq158_w4 = _pool_chunks(pq158_rs[0], pq158_rs[1], "eval", "test_quant_emb_w4", "chunk_nlls")

    boot_t2a = {
        "pq2bit_vs_28m_w4qat_emb_int8": paired_chunk_bootstrap_ppl(c_w4qat_i8, c_pq2_i8, 10000, 2026),
        "pq2bit_vs_28m_w4qat_emb_w4": paired_chunk_bootstrap_ppl(c_w4qat_w4, c_pq2_w4, 10000, 2026),
        "pq2bit_vs_28m_w4ptq_emb_int8": paired_chunk_bootstrap_ppl(c_v3_w4_i8, c_pq2_i8, 10000, 2026),
        "pq2bit_vs_28m_w4ptq_emb_w4": paired_chunk_bootstrap_ppl(c_v3_w4, c_pq2_w4, 10000, 2026),
        "pq158bit_vs_28m_w4qat_emb_int8": paired_chunk_bootstrap_ppl(c_w4qat_i8, c_pq158_i8, 10000, 2026),
        "pq158bit_vs_28m_w4qat_emb_w4": paired_chunk_bootstrap_ppl(c_w4qat_w4, c_pq158_w4, 10000, 2026),
        "pq158bit_vs_28m_w4ptq_emb_int8": paired_chunk_bootstrap_ppl(c_v3_w4_i8, c_pq158_i8, 10000, 2026),
        "pq158bit_vs_28m_w4ptq_emb_w4": paired_chunk_bootstrap_ppl(c_v3_w4, c_pq158_w4, 10000, 2026),
    }

    w4_lin_b = float(w4qat_rs[0]["packed_weights"]["packed_non_emb_linear_bytes"])
    pq2_rat = round(pq2_rs[0]["packed_weights"]["packed_non_emb_linear_bytes"] / w4_lin_b, 4)
    pq158_rat = round(pq158_rs[0]["packed_weights"]["packed_non_emb_linear_bytes"] / w4_lin_b, 4)

    def _t2a_verdict(b_vs_qat: dict[str, Any], b_vs_ptq: dict[str, Any], byte_rat: float) -> str:
        if byte_rat <= 1.05 and b_vs_qat["rel_ppl_delta_pct"] <= -2.00 and b_vs_qat["p_two_sided"] < 0.001:
            return "PROMOTE"
        if byte_rat <= 1.05 and (
            (b_vs_ptq["rel_ppl_delta_pct"] <= -2.00 and b_vs_ptq["p_two_sided"] < 0.001)
            or (-2.00 < b_vs_qat["rel_ppl_delta_pct"] <= -0.50 and b_vs_qat["p_two_sided"] < 0.01)
        ):
            return "CONDITIONAL"
        return "DROP"

    v_pq2 = _t2a_verdict(boot_t2a["pq2bit_vs_28m_w4qat_emb_int8"], boot_t2a["pq2bit_vs_28m_w4ptq_emb_int8"], pq2_rat)
    v_pq158 = _t2a_verdict(boot_t2a["pq158bit_vs_28m_w4qat_emb_int8"], boot_t2a["pq158bit_vs_28m_w4ptq_emb_int8"], pq158_rat)
    order_rank = {"PROMOTE": 2, "CONDITIONAL": 1, "DROP": 0}
    h2a_verdict = v_pq2 if order_rank[v_pq2] >= order_rank[v_pq158] else v_pq158

    # --- Track 6N.2b SpinQuant Cayley Bootstraps & Verdict ---
    sq_agg: dict[str, Any] = {}
    boot_t2b: dict[str, Any] = {}
    for label in ("w4_all", "w4a8", "w4a4"):
        cu = _pool_chunks(sq_rs[0], sq_rs[1], "modes", label, "unrotated", "chunk_nlls")
        cr = _pool_chunks(sq_rs[0], sq_rs[1], "modes", label, "rs1_rudin_shapiro", "chunk_nlls")
        cs = _pool_chunks(sq_rs[0], sq_rs[1], "modes", label, "spinquant_cayley", "chunk_nlls")
        boot_t2b[f"{label}_sq_vs_unrot"] = paired_chunk_bootstrap_ppl(cu, cs, 10000, 2026)
        boot_t2b[f"{label}_sq_vs_rs1"] = paired_chunk_bootstrap_ppl(cr, cs, 10000, 2026)
        boot_t2b[f"{label}_rs1_vs_unrot"] = paired_chunk_bootstrap_ppl(cu, cr, 10000, 2026)
        sq_agg[label] = {
            "unrotated_ppl": round(float(np.mean([r["modes"][label]["unrotated"]["ppl"] for r in sq_rs])), 3),
            "rs1_ppl": round(float(np.mean([r["modes"][label]["rs1_rudin_shapiro"]["ppl"] for r in sq_rs])), 3),
            "spinquant_ppl": round(float(np.mean([r["modes"][label]["spinquant_cayley"]["ppl"] for r in sq_rs])), 3),
            "max_orth_err": max(
                float(r["modes"][label]["optimization"]["invariance_check"]["R1_orth_frob_err"]) for r in sq_rs
            ),
            "max_fp32_diff": max(
                float(r["modes"][label]["optimization"]["invariance_check"]["fp32_max_logit_diff"]) for r in sq_rs
            ),
        }

    w4_wins = (
        boot_t2b["w4_all_sq_vs_unrot"]["rel_ppl_delta_pct"] <= -0.30
        and boot_t2b["w4_all_sq_vs_rs1"]["rel_ppl_delta_pct"] <= -0.30
        and boot_t2b["w4_all_sq_vs_unrot"]["p_two_sided"] < 0.01
        and boot_t2b["w4_all_sq_vs_rs1"]["p_two_sided"] < 0.01
    )
    w4a4_wins = (
        boot_t2b["w4a4_sq_vs_unrot"]["rel_ppl_delta_pct"] <= -1.50
        and boot_t2b["w4a4_sq_vs_rs1"]["rel_ppl_delta_pct"] <= -1.50
        and boot_t2b["w4a4_sq_vs_unrot"]["p_two_sided"] < 0.01
        and boot_t2b["w4a4_sq_vs_rs1"]["p_two_sided"] < 0.01
    )
    w4_or_w4a8_impr = (
        (boot_t2b["w4_all_sq_vs_rs1"]["rel_ppl_delta_pct"] < 0.0 and boot_t2b["w4_all_sq_vs_rs1"]["p_two_sided"] < 0.05)
        or (boot_t2b["w4a8_sq_vs_rs1"]["rel_ppl_delta_pct"] < 0.0 and boot_t2b["w4a8_sq_vs_rs1"]["p_two_sided"] < 0.05)
    )
    orth_ok = all(sq_agg[k]["max_orth_err"] < 1e-5 and sq_agg[k]["max_fp32_diff"] < 1e-4 for k in sq_agg)
    if orth_ok and (w4_wins or (w4a4_wins and w4_or_w4a8_impr)):
        h2b_verdict = "PROMOTE"
    elif orth_ok and w4a4_wins:
        h2b_verdict = "CONDITIONAL"
    else:
        h2b_verdict = "DROP"

    summary = {
        "gate": "6N",
        "track1_2seed_mean": {
            "6n_core_v3": {
                "active_params": int(v3_rs[0]["active_params"]),
                "vocab_params": int(v3_rs[0]["vocab_params"]),
                "kv8k_fp16_bytes": int(v3_rs[0]["kv8k_fp16_bytes"]),
                "kv8k_reduction_pct_vs_6m_base": v3_kv_red,
                "mean_train_sec": round(float(np.mean([r["train_sec"] for r in v3_rs])), 1),
                "test_fp32_ppl": round(float(np.mean([r["eval"]["test_fp32"]["ppl"] for r in v3_rs])), 3),
                "test_fp32_per_seed": [r["eval"]["test_fp32"]["ppl"] for r in v3_rs],
                "test_w4_all_ppl": round(float(np.mean([r["eval"]["test_w4_all"]["ppl"] for r in v3_rs])), 3),
                "test_w4_all_per_seed": [r["eval"]["test_w4_all"]["ppl"] for r in v3_rs],
                "test_w4_emb_int8_ppl": round(float(np.mean([r["eval"]["test_w4_emb_int8"]["ppl"] for r in v3_rs])), 3),
                "t2048_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T2048"]["ppl"] for r in v3_rs])), 3),
                "t2048_tail_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T2048"]["tail_1024_2048_ppl"] for r in v3_rs])), 3),
                "ood_unseen_2g_nll": round(float(np.mean([r["eval"]["test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"] for r in v3_rs])), 5),
                "mqar_4x_acc_pct": v3_mqar_4x,
                "mqar_4x_per_seed": [m["OOD4x_T1024"]["acc_pct"] for m in mq_v3],
                "soft_mtp_accept_pct": v3_mtp_acc,
                "soft_mtp_tok_per_step": round(1.0 + v3_mtp_acc / 100.0, 4),
                "pytorch_cpu_4t_8k_ms": v3_rs[0]["cpu_decode_bench"]["cpu_b1_4t"]["T8192"]["median_ms_per_tok"],
                "onnx_cpu_4t_8k": onnx_4t_8k,
                "onnx_greedy_equiv_pct": onnx_proof["zero_pytorch_runtime"]["greedy_equivalence"]["exact_greedy_match_pct"],
            },
            "6n_gdn2_hybrid": {
                "active_params": int(gdn_rs[0]["active_params"]),
                "kv8k_fp16_bytes": int(gdn_rs[0]["kv8k_fp16_bytes"]),
                "mean_train_sec": round(float(np.mean([r["train_sec"] for r in gdn_rs])), 1),
                "train_time_ratio_vs_6m_svformer": gdn_train_ratio,
                "test_fp32_ppl": round(float(np.mean([r["eval"]["test_fp32"]["ppl"] for r in gdn_rs])), 3),
                "test_fp32_per_seed": [r["eval"]["test_fp32"]["ppl"] for r in gdn_rs],
                "test_w4_all_ppl": round(float(np.mean([r["eval"]["test_w4_all"]["ppl"] for r in gdn_rs])), 3),
                "test_w4_all_per_seed": [r["eval"]["test_w4_all"]["ppl"] for r in gdn_rs],
                "t2048_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T2048"]["ppl"] for r in gdn_rs])), 3),
                "t2048_tail_ppl": round(float(np.mean([r["eval"]["extrapolation"]["T2048"]["tail_1024_2048_ppl"] for r in gdn_rs])), 3),
                "ood_unseen_2g_nll": round(float(np.mean([r["eval"]["test_fp32"]["ood_2gram_slices"]["unseen_2g_nll"] for r in gdn_rs])), 5),
                "mqar_4x_acc_pct": gdn_mqar_4x,
                "mqar_4x_per_seed": [m["OOD4x_T1024"]["acc_pct"] for m in mq_gdn],
                "pytorch_cpu_4t_8k_ms": gdn_cpu_4t_8k,
                "cpu_4t_8k_ratio_vs_6m_svformer": gdn_cpu_ratio,
            },
        },
        "track1_bootstraps_10k_seed2026": boot_t1,
        "track2a_isobyte_2seed_mean": {
            "6n_28m_w4_qat": {
                "active_params": int(w4qat_rs[0]["active_params"]),
                "packed_non_emb_linear_mib": w4qat_rs[0]["packed_weights"]["packed_non_emb_linear_mib"],
                "ratio_vs_28m_w4_lin": 1.0,
                "total_active_int8_emb_mib": w4qat_rs[0]["packed_weights"]["total_active_int8_emb_mib"],
                "test_quant_emb_int8_ppl": round(float(np.mean([r["eval"]["test_quant_emb_int8"]["ppl"] for r in w4qat_rs])), 3),
                "test_quant_emb_w4_ppl": round(float(np.mean([r["eval"]["test_quant_emb_w4"]["ppl"] for r in w4qat_rs])), 3),
                "t2048_quant_ppl": round(float(np.mean([r["eval"]["extrapolation_quant"]["T2048"]["ppl"] for r in w4qat_rs])), 3),
            },
            "6n_58m_fp_ctrl": {
                "active_params": int(fp58_rs[0]["active_params"]),
                "packed_non_emb_linear_mib": fp58_rs[0]["packed_weights"]["packed_non_emb_linear_mib"],
                "test_fp32_ppl": round(float(np.mean([r["eval"]["test_fp32"]["ppl"] for r in fp58_rs])), 3),
                "test_w4_all_ppl": round(float(np.mean([r["eval"]["test_w4_all"]["ppl"] for r in fp58_rs])), 3),
                "test_quant_emb_int8_ppl": round(float(np.mean([r["eval"]["test_quant_emb_int8"]["ppl"] for r in fp58_rs])), 3),
                "t2048_fp32_ppl": round(float(np.mean([r["eval"]["extrapolation_fp32"]["T2048"]["ppl"] for r in fp58_rs])), 3),
            },
            "6n_58m_paretoq_2bit": {
                "active_params": int(pq2_rs[0]["active_params"]),
                "packed_non_emb_linear_mib": pq2_rs[0]["packed_weights"]["packed_non_emb_linear_mib"],
                "ratio_vs_28m_w4_lin": pq2_rat,
                "total_active_int8_emb_mib": pq2_rs[0]["packed_weights"]["total_active_int8_emb_mib"],
                "test_quant_emb_int8_ppl": round(float(np.mean([r["eval"]["test_quant_emb_int8"]["ppl"] for r in pq2_rs])), 3),
                "test_quant_emb_w4_ppl": round(float(np.mean([r["eval"]["test_quant_emb_w4"]["ppl"] for r in pq2_rs])), 3),
                "test_quant_emb_fp16_ppl": round(float(np.mean([r["eval"]["test_quant_emb_fp16"]["ppl"] for r in pq2_rs])), 3),
                "t2048_quant_ppl": round(float(np.mean([r["eval"]["extrapolation_quant"]["T2048"]["ppl"] for r in pq2_rs])), 3),
                "verdict": v_pq2,
            },
            "6n_58m_paretoq_158bit": {
                "active_params": int(pq158_rs[0]["active_params"]),
                "packed_non_emb_linear_mib": pq158_rs[0]["packed_weights"]["packed_non_emb_linear_mib"],
                "ratio_vs_28m_w4_lin": pq158_rat,
                "total_active_int8_emb_mib": pq158_rs[0]["packed_weights"]["total_active_int8_emb_mib"],
                "test_quant_emb_int8_ppl": round(float(np.mean([r["eval"]["test_quant_emb_int8"]["ppl"] for r in pq158_rs])), 3),
                "test_quant_emb_w4_ppl": round(float(np.mean([r["eval"]["test_quant_emb_w4"]["ppl"] for r in pq158_rs])), 3),
                "test_quant_emb_fp16_ppl": round(float(np.mean([r["eval"]["test_quant_emb_fp16"]["ppl"] for r in pq158_rs])), 3),
                "t2048_quant_ppl": round(float(np.mean([r["eval"]["extrapolation_quant"]["T2048"]["ppl"] for r in pq158_rs])), 3),
                "verdict": v_pq158,
            },
        },
        "track2a_bootstraps_10k_seed2026": boot_t2a,
        "track2b_spinquant_2seed_mean": sq_agg,
        "track2b_bootstraps_10k_seed2026": boot_t2b,
        "hypotheses": {
            "H6N.1a_core_v3": {"pass": h1a_pass, "verdict": "PROMOTE" if h1a_pass else "DROP"},
            "H6N.1b_gdn2_hybrid": {"pass": h1b_pass, "verdict": "PROMOTE" if h1b_pass else "DROP"},
            "H6N.2a_paretoq_isobyte": {"verdict": h2a_verdict, "2bit_verdict": v_pq2, "158bit_verdict": v_pq158},
            "H6N.2b_spinquant_cayley": {"verdict": h2b_verdict, "w4_wins": w4_wins, "w4a4_wins": w4a4_wins},
        },
    }
    dump_json_strict(OUT_DIR / "summary_6n.json", summary)
    print(f"=== Saved Gate 6N Summary -> {OUT_DIR / 'summary_6n.json'} ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 — Gate 6N Resumable Staged Runner")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("unit", "data", "mqar", "track1", "onnx", "track2", "track2a", "track2b", "summary", "all"),
    )
    parser.add_argument("--seeds", type=str, default="42,43")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    device = setup_cuda_guardrail(0.78)
    print(f"=== Phase 6 Gate 6N Runner | stage={args.stage} | device={device} ===", flush=True)

    if args.stage == "unit":
        run_all_unit_tests_6n(save_json=True)
        return
    if args.stage == "summary":
        build_summary_6n()
        return

    if args.stage == "all":
        ut_path = OUT_DIR / "unit_tests_6n.json"
        if not ut_path.exists() or args.overwrite:
            run_all_unit_tests_6n(save_json=True)

    manifest = prepare_fwedu_6n(overwrite=False)
    if args.stage == "data":
        return

    if args.stage in ("mqar", "track1", "all"):
        for arm in MQAR_ARMS_6N:
            for s in seeds:
                run_mqar_6n_arm_seed(arm, s, device, steps=2000, batch_size=64, overwrite=args.overwrite)

    if args.stage in ("track1", "all"):
        for arm in TRACK1_ARMS:
            for s in seeds:
                train_track1_arm(arm, s, manifest, device, steps=2500, overwrite=args.overwrite)

    if args.stage in ("onnx", "all"):
        run_onnx_cpu_proof_6n(manifest, overwrite=args.overwrite)

    if args.stage in ("track2", "track2a", "all"):
        for s in seeds:
            train_28m_w4_qat_branch(s, manifest, device, branch_steps=500, total_steps=2500, overwrite=args.overwrite)
        for s in seeds:
            train_58m_shared_and_branches(s, manifest, device, shared_steps=1500, branch_steps=1000, overwrite=args.overwrite)

    if args.stage in ("track2", "track2b", "all"):
        for s in seeds:
            run_spinquant_6n_seed(s, manifest, device, overwrite=args.overwrite)

    if args.stage == "all":
        build_summary_6n()


if __name__ == "__main__":
    main()
