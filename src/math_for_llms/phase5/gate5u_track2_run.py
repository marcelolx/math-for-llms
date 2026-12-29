"""Phase 5.5 — Gate 5U Track 5U.2 Runner:
  - Leak-free `FineWeb-Edu` (`sample-10BT`) streaming (`20.48M` train + `524k` val + `524k` test tokens)
  - 4 arms x 2 seeds (`42, 43`) + `5u_dory_nodistill_ctrl` (`s42` ablation):
      1. `5u_dense_champ_g6_iso_param` (`8L`, `28.65M` active, `20.48M` tok)
      2. `5u_dense_champ_g6_iso_flop`  (`12L`, `40.74M` active, logged at iso-token `20.48M` AND exact iso-FLOP!)
      3. `5u_dory_elr_champ_g6`        (`4L` shared `champ_g6` x `R_max=4`, ALL 6 Dory 2.0 components)
      4. `5u_dory_polyphase_champ_g6`  (`Dory 2.0` + `Polyphase` `K=4` ellipse + `log-mean-prob` + `λ=0.05` gate)
  - Full evaluations on ALL 4 arms:
      * `FineWeb-Edu` val & test PPL (FP32 & `W4-all` PTQ across `k=1, 2, 3, 4` + iso-token/FLOP/wallclock curves!)
      * Multi-step `Web of Lies` (`L=6, 8, 10, 12`, FP32 & `W4-all`, + Polyphase gate open `%` prose vs reasoning!)
      * Zero-shortcut `MQAR Q=4/16` (`ID T=256` & `2x OOD T=512` with `key_deranged_acc` control!)
      * Real M4 Pro MPS & CPU `B=1` `ms/tok` and active FLOPs/tok for `k=1`, `k=4`, and gated `Polyphase`!
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import replace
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
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
)
from math_for_llms.phase3.mqar_3f import VOCAB_SIZE as MQAR_VOCAB, generate_mqar_q4_batch
from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np, make_optimizers_3f
from math_for_llms.phase5.gate5m_model import benchmark_steady_decode_5m, dump_json_strict
from math_for_llms.phase5.gate5u_configs import compute_track2_iso_flop_steps, get_track2_configs
from math_for_llms.phase5.gate5u_tasks import build_web_of_lies_dataset
from math_for_llms.phase5.gate5u_track2_models import (
    DoryPolyphaseChampG6,
    DoryPolyphaseConfig,
    benchmark_dory_b1_decode,
    compute_dory_flops_per_tok,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5u"
TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"
WT103_DIR = ROOT / "data" / "wikitext103_8k"


# ---------------------------------------------------------------------------
# Step 1: Leak-Free Streaming FineWeb-Edu (22.0M train + 524k val + 524k test)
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


def prepare_fwedu_5u(
    target_train_tokens: int = 22000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_manifest_5u.json"
    tr_p = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_p = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_p = TMP_FWEDU_DIR / "fwedu_test.bin"
    if manifest_path.exists() and tr_p.exists() and va_p.exists() and te_p.exists() and not overwrite:
        print(f"[Reuse Gate 5U FineWeb-Edu stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Track 5U.2 Step 1: Streaming Leak-Free FineWeb-Edu (sample-10BT, 22M train tok) ===", flush=True)
    t0 = time.perf_counter()
    TMP_FWEDU_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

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
    n_scanned = n_dup = n_7g_drop = 0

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
                f"  [FineWeb-Edu 5U] scanned={n_scanned:,} | train={tr_toks/1e6:.2f}M "
                f"| val={va_toks:,} | test={te_toks:,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    assert len(tr_hashes & vt_hashes) == 0
    clean_tr = []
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

    manifest = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "wall_sec": round(time.perf_counter() - t0, 1),
        "scanned_docs": n_scanned,
        "dup_dropped": n_dup,
        "ngram7_overlap_dropped": n_7g_drop + retro_drops,
        "doc_hash_overlap": 0,
        "train_tokens": int(len(tr_all)),
        "val_tokens": int(len(va_all)),
        "test_tokens": int(len(te_all)),
        "tmp_files": {"train_bin": str(tr_p), "val_bin": str(va_p), "test_bin": str(te_p)},
    }
    dump_json_strict(manifest_path, manifest)
    print(f"=== FineWeb-Edu 5U stream complete ({manifest['wall_sec']:.1f}s) ===", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Optimizer Helper for Dory / Polyphase
# ---------------------------------------------------------------------------

def make_optimizers_dory(
    model: DoryPolyphaseChampG6,
    lr: float = 2.5e-3,
    lr_muon: float = 0.02,
    wd: float = 0.05,
    engram_lr: float = 3e-3,
) -> tuple[HybridMuon, torch.optim.SparseAdam | None, list[torch.nn.Parameter]]:
    muon_p: list[torch.nn.Parameter] = []
    adamw_p: list[torch.nn.Parameter] = []
    sparse_p: list[torch.nn.Parameter] = []
    dense_all: list[torch.nn.Parameter] = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and model.cfg.base.engram_sparse:
            sparse_p.append(p)
            continue
        dense_all.append(p)
        is_special = any(
            k in n
            for k in ("tok_emb", "direct_ag", "g_proj", "engram_modules", "cond_", "delta_gate", "poly_")
        )
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)

    opt_dense = HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode="muon",
    )
    opt_sparse = (
        torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8)
        if sparse_p
        else None
    )
    return opt_dense, opt_sparse, dense_all


# ---------------------------------------------------------------------------
# FineWeb-Edu Evaluation Helpers (Dense, Dory k=1..4, Polyphase Soft & Hard)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_fwedu_dense(
    model: Phase3FLM,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str = "none",
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nll = 0.0
    tot_tok = 0
    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([tok_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([tok_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        logits = model(torch.from_numpy(x_np).to(device), quant_override=quant_override)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), torch.from_numpy(y_np).to(device).reshape(-1), reduction="sum")
        tot_nll += float(nll.item())
        tot_tok += int(B * seq_len)
    if was_training:
        model.train()
    mn = tot_nll / max(1, tot_tok)
    return {"tokens": tot_tok, "nll": round(mn, 5), "ppl": round(math.exp(min(mn, 20.0)), 3)}


@torch.no_grad()
def eval_fwedu_dory(
    model: DoryPolyphaseChampG6,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    n_loops: int,
    quant_override: str = "none",
    run_polyphase: bool = False,
    hard_gate_threshold: float | None = None,
    max_seqs: int | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    if max_seqs is not None:
        n_seqs = min(n_seqs, max_seqs)
    tot_nll = 0.0
    tot_nll_base = 0.0
    tot_nll_mix = 0.0
    tot_gate_sum = 0.0
    tot_gate_open = 0.0
    tot_tok = 0
    V = model.cfg.base.vocab_size

    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([tok_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([tok_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        if run_polyphase and model.cfg.use_polyphase:
            out = model(
                x, n_loops=n_loops, quant_override=quant_override,
                return_all_loops=True, run_polyphase=True, hard_gate_threshold=hard_gate_threshold,
            )
            assert isinstance(out, dict)
            nll = F.nll_loss(out["log_probs"].reshape(-1, V), y.reshape(-1), reduction="sum")
            nll_b = F.nll_loss(out["log_p_base"].reshape(-1, V), y.reshape(-1), reduction="sum")
            nll_m = F.nll_loss(out["log_p_mix"].reshape(-1, V), y.reshape(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_nll_base += float(nll_b.item())
            tot_nll_mix += float(nll_m.item())
            g = out["gate"].float()
            tot_gate_sum += float(g.sum().item())
            tot_gate_open += float((g > 0.5).float().sum().item())
        else:
            logits = model(x, n_loops=n_loops, quant_override=quant_override, run_polyphase=False)
            assert isinstance(logits, torch.Tensor)
            nll = F.cross_entropy(logits.float().reshape(-1, V), y.reshape(-1), reduction="sum")
            tot_nll += float(nll.item())
        tot_tok += int(B * seq_len)

    if was_training:
        model.train()
    mn = tot_nll / max(1, tot_tok)
    res: dict[str, Any] = {
        "tokens": tot_tok,
        "n_loops": n_loops,
        "nll": round(mn, 5),
        "ppl": round(math.exp(min(mn, 20.0)), 3),
    }
    if run_polyphase and model.cfg.use_polyphase:
        mb = tot_nll_base / max(1, tot_tok)
        mm = tot_nll_mix / max(1, tot_tok)
        res["base_ppl"] = round(math.exp(min(mb, 20.0)), 3)
        res["pure_poly_ppl"] = round(math.exp(min(mm, 20.0)), 3)
        res["gate_mean"] = round(tot_gate_sum / max(1, tot_tok), 4)
        res["gate_open_pct"] = round(100.0 * tot_gate_open / max(1, tot_tok), 2)
    return res


# ---------------------------------------------------------------------------
# Reasoning Stress Test 1: Multi-Step Web of Lies (L = 6..12) on Pretrained Backbones
# ---------------------------------------------------------------------------

def run_web_of_lies_finetune_and_eval(
    model: Phase3FLM | DoryPolyphaseChampG6,
    arm: str,
    seed: int,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Fine-tune a copy of the pretrained backbone on leak-free Web of Lies (L=6..12) & evaluate FP32 + W4-all."""
    import copy
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    yes_id = tok.encode(" Yes").ids[0]
    no_id = tok.encode(" No").ids[0]
    assert yes_id != no_id

    tr_ds = build_web_of_lies_dataset("train", lengths=(6, 8, 10, 12), n_per_len=800, seed=202680)
    te_ds = build_web_of_lies_dataset("test", lengths=(6, 8, 10, 12), n_per_len=200, seed=202680)

    def _encode_batch(items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_list = [tok.encode(it["prompt"]).ids for it in items]
        max_l = max(len(x) for x in ids_list)
        B = len(items)
        inp = torch.zeros((B, max_l), dtype=torch.long)
        ans_pos = torch.zeros(B, dtype=torch.long)
        ans_tok = torch.zeros(B, dtype=torch.long)
        for i, (ids, it) in enumerate(zip(ids_list, items)):
            inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            ans_pos[i] = len(ids) - 1
            ans_tok[i] = yes_id if it["label"] == 1 else no_id
        return inp.to(device), ans_pos.to(device), ans_tok.to(device)

    ft_model = copy.deepcopy(model).to(device)
    ft_model.train()
    dense_p = [p for n, p in ft_model.named_parameters() if ".tables." not in n]
    opt = torch.optim.AdamW(dense_p, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + 88000)
    is_dory = isinstance(ft_model, DoryPolyphaseChampG6)
    is_poly = is_dory and ft_model.cfg.use_polyphase

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, 30, steps, min_ratio=0.1)
        for g in opt.param_groups:
            g["lr"] = 1.5e-4 * mult
        opt.zero_grad(set_to_none=True)
        idx = rng.integers(0, len(tr_ds), size=batch_size)
        inp, apos, atok = _encode_batch([tr_ds[int(i)] for i in idx])
        B_idx = torch.arange(batch_size, device=device)

        if is_poly:
            out = ft_model(inp, n_loops=ft_model.cfg.poly_seq_r_max, return_all_loops=True, run_polyphase=True)
            assert isinstance(out, dict)
            lp_ans = out["log_probs"][B_idx, apos]  # (B, V)
            lp_mix = out["log_p_mix"][B_idx, apos]
            g_ans = out["gate"][B_idx, apos]
            loss = (
                F.nll_loss(lp_ans, atok)
                + 0.25 * F.nll_loss(lp_mix, atok)
                + ft_model.cfg.poly_gate_lambda * g_ans.float().mean()
            )
        elif is_dory:
            lg = ft_model(inp, n_loops=ft_model.cfg.r_max, run_polyphase=False)
            assert isinstance(lg, torch.Tensor)
            loss = F.cross_entropy(lg[B_idx, apos].float(), atok)
        else:
            lg = ft_model(inp)
            loss = F.cross_entropy(lg[B_idx, apos].float(), atok)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
        opt.step()

    @torch.no_grad()
    def _eval_wol(quant_override: str = "none", n_loops_override: int | None = None) -> dict[str, Any]:
        ft_model.eval()
        by_len: dict[int, list[int]] = {6: [], 8: [], 10: [], 12: []}
        gate_vals: list[float] = []
        gate_opens: list[float] = []
        for st in range(0, len(te_ds), 32):
            chunk = te_ds[st : st + 32]
            inp, apos, atok = _encode_batch(chunk)
            B_c = len(chunk)
            B_idx = torch.arange(B_c, device=device)
            if is_poly:
                out = ft_model(
                    inp,
                    n_loops=ft_model.cfg.poly_seq_r_max if n_loops_override is None else n_loops_override,
                    quant_override=quant_override,
                    return_all_loops=True,
                    run_polyphase=True,
                )
                assert isinstance(out, dict)
                scores = out["log_probs"][B_idx, apos]
                g_ans = out["gate"][B_idx, apos].float()
                gate_vals.extend(g_ans.squeeze(-1).cpu().tolist())
                gate_opens.extend((g_ans.squeeze(-1) > 0.5).float().cpu().tolist())
            elif is_dory:
                k_use = ft_model.cfg.r_max if n_loops_override is None else n_loops_override
                scores = ft_model(inp, n_loops=k_use, quant_override=quant_override, run_polyphase=False)[B_idx, apos]  # type: ignore[index]
            else:
                scores = ft_model(inp, quant_override=quant_override)[B_idx, apos]
            # Compare exact Yes vs No log-prob/logit
            pred_yes = scores[:, yes_id] > scores[:, no_id]
            for it, py in zip(chunk, pred_yes.cpu().tolist()):
                by_len[it["chain_len"]].append(int(bool(py) == (it["label"] == 1)))

        per_len_acc = {f"L{L}": round(100.0 * float(np.mean(v)), 2) for L, v in sorted(by_len.items())}
        overall = round(100.0 * float(np.mean([x for vs in by_len.values() for x in vs])), 2)
        res = {"overall_acc_pct": overall, "by_length_acc_pct": per_len_acc}
        if gate_vals:
            res["reasoning_gate_mean"] = round(float(np.mean(gate_vals)), 4)
            res["reasoning_gate_open_pct"] = round(100.0 * float(np.mean(gate_opens)), 2)
        return res

    ev_fp32 = _eval_wol("none")
    ev_w4 = _eval_wol("w4a8_all")
    out_d: dict[str, Any] = {
        "ft_steps": steps,
        "ft_sec": round(time.perf_counter() - t0, 1),
        "fp32": ev_fp32,
        "w4_all": ev_w4,
    }
    if is_dory and not is_poly:
        out_d["k1_fp32"] = _eval_wol("none", n_loops_override=1)
    del ft_model
    if device.type == "mps":
        torch.mps.empty_cache()
    return out_d


# ---------------------------------------------------------------------------
# Reasoning Stress Test 2: Zero-Shortcut MQAR Q=4/16 (ID T=256 & 2x OOD T=512)
# ---------------------------------------------------------------------------

def run_mqar_5u2_arm(
    arm: str,
    seed: int,
    device: torch.device,
    steps: int = 1500,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"mqar_{arm}_s{seed}.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse Track 5U.2 MQAR] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    # Compact Zoology-style MQAR configs matching Gate 3F (d=192, heads=6, kv_heads=2, mlp=512, V=512)
    if arm == "5u_dense_champ_g6_iso_param":
        cfg_b = Phase3FConfig(
            vocab_size=MQAR_VOCAB, seq_len=256, dim=192, layers=8, heads=6, kv_heads=2, head_dim=32,
            mlp_hidden=512, arch="hybrid_swa_nope", global_layers=(2, 5, 7), swa_window=64,
            attn_gate_mode="all", use_direct_ag=True, use_engram=False,
        )
        model: nn.Module = Phase3FLM(cfg_b).to(device)
        init_model_3f_name_seeded(model, seed=seed)
        is_dory = is_poly = False
    elif arm == "5u_dense_champ_g6_iso_flop":
        cfg_b = Phase3FConfig(
            vocab_size=MQAR_VOCAB, seq_len=256, dim=192, layers=12, heads=6, kv_heads=2, head_dim=32,
            mlp_hidden=512, arch="hybrid_swa_nope", global_layers=(2, 5, 8, 11), swa_window=64,
            attn_gate_mode="all", use_direct_ag=True, use_engram=False,
        )
        model = Phase3FLM(cfg_b).to(device)
        init_model_3f_name_seeded(model, seed=seed)
        is_dory = is_poly = False
    else:
        c4 = Phase3FConfig(
            vocab_size=MQAR_VOCAB, seq_len=256, dim=192, layers=4, heads=6, kv_heads=2, head_dim=32,
            mlp_hidden=512, arch="hybrid_swa_nope", global_layers=(2,), swa_window=64,
            attn_gate_mode="all", use_direct_ag=True, use_engram=False,
        )
        is_poly = (arm == "5u_dory_polyphase_champ_g6")
        dcfg = DoryPolyphaseConfig(
            base=c4, r_max=4, cond_dim=64, use_adaptive_delta=True,
            use_depth_distill=True, depth_distill_weight=0.25, override_k1_prob=0.12,
            use_polyphase=is_poly, poly_k=4, poly_seq_r_max=3, poly_gate_lambda=0.05,
        )
        model = DoryPolyphaseChampG6(dcfg).to(device)
        model.init_weights(seed)
        is_dory = True

    # Untied readout + unit-RMS embedding init (exact Gate 3F mqar_3f.py recipe preventing tied key collapse!)
    readout = nn.Linear(192, MQAR_VOCAB, bias=False).to(device)
    with torch.no_grad():
        g_e = torch.Generator(device="cpu").manual_seed(seed + 4444)
        model.tok_emb.weight.copy_(torch.empty_like(model.tok_emb.weight, device="cpu").normal_(0.0, 1.0, generator=g_e).to(device))

    params = list(model.parameters()) + list(readout.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + 71000)
    t0 = time.perf_counter()
    model.train()

    def _forward_mqar(x: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        if is_dory:
            assert isinstance(model, DoryPolyphaseChampG6)
            if is_poly:
                # Run R sequential Dory rounds -> s, then K=4 Polyphase readout mixture!
                qctx = model.quant_ctx("none")
                B_x, T_x = x.shape
                cos, sin = model._get_rope(T_x, x.device)
                s = model.tok_emb(x)
                k_r = model.cfg.poly_seq_r_max if n_loops is None else n_loops
                for i in range(1, k_r + 1):
                    s = model._run_core_pass(s, float(i) / float(k_r), float(k_r) / float(model.cfg.poly_seq_r_max), cos, sin, qctx)
                K = model.cfg.poly_k
                rms_h = s.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(s.dtype)
                pvecs = model.poly_cos.to(s.dtype).unsqueeze(-1) * model.poly_a.unsqueeze(0) + model.poly_sin.to(s.dtype).unsqueeze(-1) * model.poly_b.unsqueeze(0)
                h_in = (s.unsqueeze(0) + rms_h.unsqueeze(0) * pvecs.view(K, 1, 1, -1)).reshape(K * B_x, T_x, -1)
                h_out = model._run_core_pass(h_in, 1.0, 1.0, cos, sin, qctx)
                lg_k = readout(model.final_norm(h_out)).view(K, B_x, T_x, -1).float()
                return torch.logsumexp(F.log_softmax(lg_k, dim=-1), dim=0) - math.log(float(K))
            else:
                qctx = model.quant_ctx("none")
                B_x, T_x = x.shape
                cos, sin = model._get_rope(T_x, x.device)
                s = model.tok_emb(x)
                k_r = model.cfg.r_max if n_loops is None else n_loops
                for i in range(1, k_r + 1):
                    s = model._run_core_pass(s, float(i) / float(k_r), float(k_r) / float(model.cfg.r_max), cos, sin, qctx)
                return readout(model.final_norm(s))
        else:
            assert isinstance(model, Phase3FLM)
            B_x, T_x = x.shape
            h = model.tok_emb(x)
            cos, sin = model._get_rope(T_x, x.device)
            for blk in model.blocks:
                h = blk(h, cos, sin, None)
            return readout(model.final_norm(h))

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, 75, steps, min_ratio=0.1)
        for g in opt.param_groups:
            g["lr"] = 1.5e-3 * mult
        opt.zero_grad(set_to_none=True)
        t_tr = 128 if step <= 250 else 256
        x_np, y_np, m_np = generate_mqar_q4_batch(batch_size, t_tr, 16, 16, rng)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        m = torch.from_numpy(m_np).to(device)
        out_m = _forward_mqar(x)
        loss = F.nll_loss(out_m[m], y[m]) if is_poly else F.cross_entropy(out_m[m], y[m])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    @torch.no_grad()
    def _eval_mqar(seq_t: int, eval_seed: int, n_seqs: int = 512) -> dict[str, float]:
        model.eval()
        rng_e = np.random.default_rng(eval_seed)
        ok = der_old = der_new = tot = 0
        bs_e = 64 if seq_t == 256 else 32
        for st in range(0, n_seqs, bs_e):
            b = min(bs_e, n_seqs - st)
            x_np, y_np, m_np, xd_np, yn_np = generate_mqar_q4_batch(b, seq_t, 16, 4, rng_e, return_deranged=True)
            x = torch.from_numpy(x_np).to(device); y = torch.from_numpy(y_np).to(device)
            m = torch.from_numpy(m_np).to(device); xd = torch.from_numpy(xd_np).to(device); yn = torch.from_numpy(yn_np).to(device)
            preds = _forward_mqar(x)[m].argmax(dim=-1)
            preds_d = _forward_mqar(xd)[m].argmax(dim=-1)
            ok += int((preds == y[m]).sum().item())
            der_old += int((preds_d == y[m]).sum().item())
            der_new += int((preds_d == yn[m]).sum().item())
            tot += int(y[m].numel())
        return {
            "acc_pct": round(100.0 * ok / max(1, tot), 2),
            "key_deranged_old_pct": round(100.0 * der_old / max(1, tot), 2),
            "key_deranged_new_pct": round(100.0 * der_new / max(1, tot), 2),
        }

    ev256 = _eval_mqar(256, 940256)
    ev512 = _eval_mqar(512, 940512)
    rec = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "train_sec": round(time.perf_counter() - t0, 1),
        "ID_T256": ev256,
        "OOD2x_T512": ev512,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [MQAR {arm} s{seed} {rec['train_sec']:.1f}s] ID256={ev256['acc_pct']:.2f}% (der={ev256['key_deranged_old_pct']:.2f}%) "
        f"| OOD512={ev512['acc_pct']:.2f}% (der={ev512['key_deranged_old_pct']:.2f}%)",
        flush=True,
    )
    del model, readout
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# FineWeb-Edu 28.6M Pretraining Runner (Dense 8L, Dense 12L, Dory 2.0, Polyphase)
# ---------------------------------------------------------------------------

def train_fwedu_5u2_arm(
    arm: str,
    seed: int,
    manifest: dict[str, Any],
    device: torch.device,
    iso_info: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"t2_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"t2_{arm}_s{seed}_fp16.pt"
    need_ckpt = (seed == 42) and (arm in ("5u_dory_elr_champ_g6", "5u_dory_polyphase_champ_g6"))
    if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse Track 5U.2] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfgs = get_track2_configs()
    cfg = cfgs[arm]
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 65000)
    rng_k = np.random.default_rng(seed + 75000)

    is_dense = isinstance(cfg, Phase3FConfig)
    base_steps = int(iso_info["base_steps_iso_token"])  # 1,250 steps = 20.48M tokens
    steps = int(iso_info["steps_12l_exact_iso_flop_vs_dory"]) if arm == "5u_dense_champ_g6_iso_flop" else base_steps

    if is_dense:
        model: Phase3FLM | DoryPolyphaseChampG6 = Phase3FLM(cfg).to(device)
        init_model_3f_name_seeded(model, seed=seed)
        opt_dense, opt_sparse, dense_all = make_optimizers_3f(
            model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3, engram_wd=0.0
        )
        micro_bs, grad_accum = 16, 2
        seq_len = cfg.seq_len
        fwd_macs_base = float(compute_exact_accounting_3f(cfg, eval_seq_lens=(512,))["total_train_fwd_macs"])
    else:
        assert isinstance(cfg, DoryPolyphaseConfig)
        model = DoryPolyphaseChampG6(cfg).to(device)
        model.init_weights(seed)
        opt_dense, opt_sparse, dense_all = make_optimizers_dory(
            model, lr=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3
        )
        micro_bs, grad_accum = (8, 4) if cfg.use_polyphase else (16, 2)
        seq_len = cfg.base.seq_len
        fwd_macs_base = float(compute_dory_flops_per_tok(cfg, n_loops=cfg.r_max, seq_len=512)["total_fwd_macs_per_tok"])

    eff_bs = micro_bs * grad_accum
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
    warmup = max(50, int(0.05 * steps))

    print(
        f"\n[Track 5U.2 | {arm} s{seed}] act={model.active_param_count()/1e6:.2f}M tot={model.param_count()/1e6:.2f}M "
        f"| steps={steps} (B={eff_bs}={micro_bs}x{grad_accum}, T={seq_len} -> {steps*eff_bs*seq_len/1e6:.2f}M tok)",
        flush=True,
    )

    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    cum_train_fwd_macs = 0.0
    iso_token_snapshot: dict[str, Any] | None = None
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
            if is_dense:
                assert isinstance(model, Phase3FLM)
                lg = model(x)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) / grad_accum
                loss.backward()
                step_loss += float(loss.item())
                cum_train_fwd_macs += fwd_macs_base * float(micro_bs * seq_len)
            else:
                assert isinstance(model, DoryPolyphaseChampG6)
                c = model.cfg
                # (2) 12% within-step 1-loop override + (3) delayed mixed-depth!
                u_r = float(rng_k.random())
                if u_r < c.override_k1_prob:
                    k_step = 1
                    is_k1_ov = True
                    do_poly = False
                else:
                    is_k1_ov = False
                    if step <= int(c.delayed_mixed_frac * steps):
                        k_step = c.poly_seq_r_max if c.use_polyphase else c.r_max
                    else:
                        if c.use_polyphase:
                            # Mixed depth R_seq in {1, 2, 3}
                            k_step = int(rng_k.choice([1, 2, 3], p=[0.12, 0.28, 0.60]))
                        elif not c.use_depth_distill and c.override_k1_prob == 0.0:
                            # No-distill / no-override control: fixed R=4 looping (reproducing Gate 3B+!)
                            k_step = c.r_max
                        else:
                            # Dory 2.0 mixed depth k in {1, 2, 3, 4}
                            k_step = int(rng_k.choice([1, 2, 3, 4], p=[0.12, 0.18, 0.20, 0.50]))
                    do_poly = c.use_polyphase and (k_step >= 2)

                tr_out = model.forward_train_step(x, y, n_loops=k_step, is_k1_override=is_k1_ov, run_polyphase=do_poly)
                (tr_out["loss"] / grad_accum).backward()
                step_loss += float(tr_out["loss_main"].item()) / grad_accum
                step_macs = compute_dory_flops_per_tok(c, n_loops=k_step, seq_len=seq_len, poly_open_frac=(1.0 if do_poly else 0.0))["total_fwd_macs_per_tok"]
                cum_train_fwd_macs += step_macs * float(micro_bs * seq_len)

        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += step_loss
        run_cnt += 1

        if step % 250 == 0 or step == base_steps or step == steps:
            dt = time.perf_counter() - t0
            avg_l = run_loss / max(1, run_cnt)
            run_loss = 0.0
            run_cnt = 0
            if is_dense:
                assert isinstance(model, Phase3FLM)
                ev_v = eval_fwedu_dense(model, va_arr, seq_len, batch_size=8, device=device)
                if step == base_steps and steps != base_steps:
                    ev_t_iso = eval_fwedu_dense(model, te_arr, seq_len, batch_size=8, device=device)
                    iso_token_snapshot = {
                        "step": step,
                        "tokens": step * eff_bs * seq_len,
                        "cum_fwd_tmacs": round(cum_train_fwd_macs / 1e12, 3),
                        "wall_sec": round(dt, 1),
                        "val_ppl": ev_v["ppl"],
                        "test_ppl": ev_t_iso["ppl"],
                    }
            else:
                assert isinstance(model, DoryPolyphaseChampG6)
                k_ev = model.cfg.poly_seq_r_max if model.cfg.use_polyphase else model.cfg.r_max
                ev_v = eval_fwedu_dory(
                    model, va_arr, seq_len, batch_size=8, device=device,
                    n_loops=k_ev, run_polyphase=model.cfg.use_polyphase, max_seqs=128,
                )
            history.append({
                "step": step,
                "tokens": step * eff_bs * seq_len,
                "cum_fwd_tmacs": round(cum_train_fwd_macs / 1e12, 3),
                "wall_sec": round(dt, 1),
                "train_loss": round(avg_l, 4),
                "val_ppl": ev_v["ppl"],
                **({"gate_open_pct": ev_v["gate_open_pct"]} if "gate_open_pct" in ev_v else {}),
            })
            g_str = f" | gate_open={ev_v['gate_open_pct']:.1f}%" if "gate_open_pct" in ev_v else ""
            print(
                f"  [{arm} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} | val_ppl={ev_v['ppl']:.3f} "
                f"| TMacs={cum_train_fwd_macs/1e12:.2f}{g_str} ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    # Full held-out evaluations on FineWeb-Edu val & test (FP32 & W4-all, across k=1..4!)
    eval_results: dict[str, Any] = {}
    if is_dense:
        assert isinstance(model, Phase3FLM)
        eval_results["val_fp32"] = eval_fwedu_dense(model, va_arr, seq_len, 8, device, "none")
        eval_results["test_fp32"] = eval_fwedu_dense(model, te_arr, seq_len, 8, device, "none")
        eval_results["test_w4_all"] = eval_fwedu_dense(model, te_arr, seq_len, 8, device, "w4a8_all")
    else:
        assert isinstance(model, DoryPolyphaseChampG6)
        by_k_fp32 = {}
        by_k_w4 = {}
        for k_ev in (1, 2, 3, 4):
            by_k_fp32[f"k{k_ev}"] = eval_fwedu_dory(model, te_arr, seq_len, 8, device, n_loops=k_ev, quant_override="none", run_polyphase=False)
            by_k_w4[f"k{k_ev}"] = eval_fwedu_dory(model, te_arr, seq_len, 8, device, n_loops=k_ev, quant_override="w4a8_all", run_polyphase=False)
        eval_results["test_by_k_fp32"] = by_k_fp32
        eval_results["test_by_k_w4_all"] = by_k_w4
        eval_results["val_k4_fp32"] = eval_fwedu_dory(model, va_arr, seq_len, 8, device, n_loops=(model.cfg.poly_seq_r_max if model.cfg.use_polyphase else 4), quant_override="none", run_polyphase=model.cfg.use_polyphase)
        if model.cfg.use_polyphase:
            eval_results["test_poly_soft_fp32"] = eval_fwedu_dory(model, te_arr, seq_len, 4, device, n_loops=model.cfg.poly_seq_r_max, quant_override="none", run_polyphase=True, hard_gate_threshold=None)
            eval_results["test_poly_hard_fp32"] = eval_fwedu_dory(model, te_arr, seq_len, 4, device, n_loops=model.cfg.poly_seq_r_max, quant_override="none", run_polyphase=True, hard_gate_threshold=0.5)
            eval_results["test_poly_soft_w4_all"] = eval_fwedu_dory(model, te_arr, seq_len, 4, device, n_loops=model.cfg.poly_seq_r_max, quant_override="w4a8_all", run_polyphase=True, hard_gate_threshold=None)
            eval_results["test_poly_hard_w4_all"] = eval_fwedu_dory(model, te_arr, seq_len, 4, device, n_loops=model.cfg.poly_seq_r_max, quant_override="w4a8_all", run_polyphase=True, hard_gate_threshold=0.5)
        # Verify exact 1.0x Last-Loop KV cache streaming + 0.0 causal leak on trained model!
        with torch.no_grad():
            x_kv = torch.from_numpy(te_arr[:64].astype(np.int64)).unsqueeze(0).to(device)
            lg_k1, m_k1 = model.forward_kv_sequential_lastloop(x_kv, n_loops=1)
            lg_k4, m_k4 = model.forward_kv_sequential_lastloop(x_kv, n_loops=4)
            y_te_kv = torch.from_numpy(te_arr[1:65].astype(np.int64)).unsqueeze(0).to(device)
            nll_lastloop_k4 = float(F.cross_entropy(lg_k4.reshape(-1, lg_k4.shape[-1]), y_te_kv.reshape(-1)).item())
            nll_par_k4 = float(F.cross_entropy(model(x_kv, n_loops=4, run_polyphase=False).float().reshape(-1, lg_k4.shape[-1]), y_te_kv.reshape(-1)).item())
            eval_results["lastloop_kv_check"] = {
                "kv_bytes_k1": m_k1["kv_cache_fp16_bytes"],
                "kv_bytes_k4": m_k4["kv_cache_fp16_bytes"],
                "kv_ratio_k4_over_k1": round(m_k4["kv_cache_fp16_bytes"] / m_k1["kv_cache_fp16_bytes"], 4),
                "sample64_par_k4_nll": round(nll_par_k4, 4),
                "sample64_lastloop_kv_k4_nll": round(nll_lastloop_k4, 4),
            }

    # Multi-Step Web of Lies (L = 6..12) Reasoning Stress Test!
    wol_res = None
    if arm != "5u_dory_nodistill_ctrl":
        print(f"  [{arm} s{seed}] Running Web of Lies (L=6..12) fine-tune & eval...", flush=True)
        wol_res = run_web_of_lies_finetune_and_eval(model, arm, seed, device, steps=350, batch_size=16)

    # Real M4 Pro MPS & CPU B=1 Latency Benchmarking (on s42 only to avoid duplicate timing overhead)
    latency_bench = None
    if seed == 42 and arm != "5u_dory_nodistill_ctrl":
        print(f"  [{arm} s42] Benchmarking real M4 Pro MPS & CPU B=1 ms/tok...", flush=True)
        latency_bench = {}
        if is_dense:
            assert isinstance(model, Phase3FLM)
            latency_bench["mps_b1"] = benchmark_steady_decode_5m(model, device, context_len=256, decode_steps=24, batch_size=1, warmup_steps=4, repeats=3)
            model_cpu = model.to("cpu").eval()
            latency_bench["cpu_b1"] = benchmark_steady_decode_5m(model_cpu, torch.device("cpu"), context_len=256, decode_steps=24, batch_size=1, warmup_steps=4, repeats=3)
            model.to(device)
        else:
            assert isinstance(model, DoryPolyphaseChampG6)
            latency_bench["mps_b1_k1"] = benchmark_dory_b1_decode(model, device, n_loops=1, context_len=256, decode_steps=24, repeats=3)
            latency_bench["mps_b1_k4"] = benchmark_dory_b1_decode(model, device, n_loops=4, context_len=256, decode_steps=24, repeats=3)
            if model.cfg.use_polyphase:
                latency_bench["mps_b1_poly_gated"] = benchmark_dory_b1_decode(model, device, n_loops=model.cfg.poly_seq_r_max, context_len=256, decode_steps=24, repeats=3, run_polyphase=True)
            model_cpu = model.to("cpu").eval()
            latency_bench["cpu_b1_k1"] = benchmark_dory_b1_decode(model_cpu, torch.device("cpu"), n_loops=1, context_len=256, decode_steps=24, repeats=3)
            latency_bench["cpu_b1_k4"] = benchmark_dory_b1_decode(model_cpu, torch.device("cpu"), n_loops=4, context_len=256, decode_steps=24, repeats=3)
            if model.cfg.use_polyphase:
                latency_bench["cpu_b1_poly_gated"] = benchmark_dory_b1_decode(model_cpu, torch.device("cpu"), n_loops=model.cfg.poly_seq_r_max, context_len=256, decode_steps=24, repeats=3, run_polyphase=True)
            model.to(device)

    # Save compact FP16 checkpoint for live CPU audit (deleted post-audit!)
    ckpt_info = None
    if need_ckpt:
        TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        sd_fp16 = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
        torch.save({"arm": arm, "seed": seed, "state_dict_fp16": sd_fp16}, str(ckpt_path))
        ckpt_info = {"path": str(ckpt_path), "mib": round(ckpt_path.stat().st_size / 1048576.0, 2)}

    rec = {
        "track": "5U.2",
        "arm": arm,
        "seed": seed,
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "steps": steps,
        "total_tokens": steps * eff_bs * seq_len,
        "cum_train_fwd_tmacs": round(cum_train_fwd_macs / 1e12, 3),
        "train_sec": train_sec,
        "tok_per_s": round((steps * eff_bs * seq_len) / max(1.0, train_sec), 1),
        "iso_token_snapshot": iso_token_snapshot,
        "fwedu_eval": eval_results,
        "web_of_lies": wol_res,
        "latency_bench_b1": latency_bench,
        "history": history,
        "tmp_ckpt": ckpt_info,
    }
    dump_json_strict(out_path, rec)
    print(f"  [DONE Track 5U.2 {arm} s{seed} ({train_sec:.1f}s)] -> {out_path.name}", flush=True)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


def run_track_5u2() -> dict[str, Any]:
    device = setup_cuda_guardrail(0.78)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 5.5 GATE 5U — TRACK 5U.2: DORY 2.0 / ELR + POLYPHASE ON 28.6M CHAMP_G6 ===", flush=True)

    manifest = prepare_fwedu_5u()
    iso_info = compute_track2_iso_flop_steps(base_steps=1250)

    main_arms = (
        "5u_dense_champ_g6_iso_param",
        "5u_dense_champ_g6_iso_flop",
        "5u_dory_elr_champ_g6",
        "5u_dory_polyphase_champ_g6",
    )

    raw_fw: dict[str, dict[str, Any]] = {}
    for arm in main_arms:
        r42 = train_fwedu_5u2_arm(arm, 42, manifest, device, iso_info)
        r43 = train_fwedu_5u2_arm(arm, 43, manifest, device, iso_info)
        raw_fw[arm] = {"s42": r42, "s43": r43}

    # Dedicated no-distill / no-override ablation (s42) verifying Dory 2.0 fixes Gate 3B+ k=1 degradation!
    ctrl_nodistill = train_fwedu_5u2_arm("5u_dory_nodistill_ctrl", 42, manifest, device, iso_info)

    # Zero-shortcut MQAR Q=4/16 (ID T=256 & 2x OOD T=512, 2 seeds 42, 43) across all 4 arms!
    print("\n=== Track 5U.2 Reasoning Stress Test 2: Zero-Shortcut MQAR Q=4/16 (ID & 2x OOD) ===", flush=True)
    mqar_agg: dict[str, Any] = {}
    for arm in main_arms:
        m42 = run_mqar_5u2_arm(arm, 42, device)
        m43 = run_mqar_5u2_arm(arm, 43, device)
        mqar_agg[arm] = {
            "ID256_acc_mean": round(0.5 * (m42["ID_T256"]["acc_pct"] + m43["ID_T256"]["acc_pct"]), 2),
            "ID256_deranged_mean": round(0.5 * (m42["ID_T256"]["key_deranged_old_pct"] + m43["ID_T256"]["key_deranged_old_pct"]), 2),
            "OOD512_acc_mean": round(0.5 * (m42["OOD2x_T512"]["acc_pct"] + m43["OOD2x_T512"]["acc_pct"]), 2),
            "OOD512_deranged_mean": round(0.5 * (m42["OOD2x_T512"]["key_deranged_old_pct"] + m43["OOD2x_T512"]["key_deranged_old_pct"]), 2),
        }

    # Aggregate 2-seed Track 5U.2 headline metrics
    def _m2(a: float, b: float) -> float:
        return round(0.5 * (a + b), 3)

    dense8 = raw_fw["5u_dense_champ_g6_iso_param"]
    dense12 = raw_fw["5u_dense_champ_g6_iso_flop"]
    dory = raw_fw["5u_dory_elr_champ_g6"]
    poly = raw_fw["5u_dory_polyphase_champ_g6"]

    dory_k = {
        f"k{k}_fp32": _m2(dory["s42"]["fwedu_eval"]["test_by_k_fp32"][f"k{k}"]["ppl"], dory["s43"]["fwedu_eval"]["test_by_k_fp32"][f"k{k}"]["ppl"])
        for k in (1, 2, 3, 4)
    }
    dory_k_w4 = {
        f"k{k}_w4": _m2(dory["s42"]["fwedu_eval"]["test_by_k_w4_all"][f"k{k}"]["ppl"], dory["s43"]["fwedu_eval"]["test_by_k_w4_all"][f"k{k}"]["ppl"])
        for k in (1, 2, 3, 4)
    }
    poly_soft_ppl = _m2(poly["s42"]["fwedu_eval"]["test_poly_soft_fp32"]["ppl"], poly["s43"]["fwedu_eval"]["test_poly_soft_fp32"]["ppl"])
    poly_hard_ppl = _m2(poly["s42"]["fwedu_eval"]["test_poly_hard_fp32"]["ppl"], poly["s43"]["fwedu_eval"]["test_poly_hard_fp32"]["ppl"])
    poly_w4_ppl = _m2(poly["s42"]["fwedu_eval"]["test_poly_soft_w4_all"]["ppl"], poly["s43"]["fwedu_eval"]["test_poly_soft_w4_all"]["ppl"])
    poly_prose_gate = round(0.5 * (poly["s42"]["fwedu_eval"]["test_poly_soft_fp32"]["gate_open_pct"] + poly["s43"]["fwedu_eval"]["test_poly_soft_fp32"]["gate_open_pct"]), 2)

    wol_agg = {
        arm: {
            "fp32_acc_mean": round(0.5 * (raw_fw[arm]["s42"]["web_of_lies"]["fp32"]["overall_acc_pct"] + raw_fw[arm]["s43"]["web_of_lies"]["fp32"]["overall_acc_pct"]), 2),
            "w4_acc_mean": round(0.5 * (raw_fw[arm]["s42"]["web_of_lies"]["w4_all"]["overall_acc_pct"] + raw_fw[arm]["s43"]["web_of_lies"]["w4_all"]["overall_acc_pct"]), 2),
            **(
                {"reasoning_gate_open_pct": round(0.5 * (raw_fw[arm]["s42"]["web_of_lies"]["fp32"]["reasoning_gate_open_pct"] + raw_fw[arm]["s43"]["web_of_lies"]["fp32"]["reasoning_gate_open_pct"]), 2)}
                if "reasoning_gate_open_pct" in raw_fw[arm]["s42"]["web_of_lies"]["fp32"]
                else {}
            ),
        }
        for arm in main_arms
    }

    dense8_ppl = _m2(dense8["s42"]["fwedu_eval"]["test_fp32"]["ppl"], dense8["s43"]["fwedu_eval"]["test_fp32"]["ppl"])
    dense8_w4 = _m2(dense8["s42"]["fwedu_eval"]["test_w4_all"]["ppl"], dense8["s43"]["fwedu_eval"]["test_w4_all"]["ppl"])
    dense12_ppl = _m2(dense12["s42"]["fwedu_eval"]["test_fp32"]["ppl"], dense12["s43"]["fwedu_eval"]["test_fp32"]["ppl"])
    dense12_w4 = _m2(dense12["s42"]["fwedu_eval"]["test_w4_all"]["ppl"], dense12["s43"]["fwedu_eval"]["test_w4_all"]["ppl"])
    dense12_isotok_ppl = _m2(dense12["s42"]["iso_token_snapshot"]["test_ppl"], dense12["s43"]["iso_token_snapshot"]["test_ppl"])

    # Pre-registered hypothesis checks
    dory_monotonic = bool(dory_k["k1_fp32"] > dory_k["k2_fp32"] > dory_k["k3_fp32"] > dory_k["k4_fp32"])
    dory_k4_vs_k1_pct = round(100.0 * (dory_k["k1_fp32"] - dory_k["k4_fp32"]) / dory_k["k1_fp32"], 2)
    dory_w4_deg_pct = round(100.0 * (dory_k_w4["k4_w4"] - dory_k["k4_fp32"]) / dory_k["k4_fp32"], 2)
    ctrl_k1_ppl = ctrl_nodistill["fwedu_eval"]["test_by_k_fp32"]["k1"]["ppl"]
    h5u2a_pass = bool(
        dory_monotonic
        and dory_k4_vs_k1_pct >= 4.0
        and dory_k["k1_fp32"] < ctrl_k1_ppl
        and dory_w4_deg_pct <= 3.0
    )

    poly_vs_dory_ppl_pct = round(100.0 * (dory_k["k4_fp32"] - poly_soft_ppl) / dory_k["k4_fp32"], 2)
    poly_vs_dory_wol_pp = round(wol_agg["5u_dory_polyphase_champ_g6"]["fp32_acc_mean"] - wol_agg["5u_dory_elr_champ_g6"]["fp32_acc_mean"], 2)
    h5u2b_pass = bool(
        poly_vs_dory_ppl_pct >= 1.5
        and poly_vs_dory_wol_pp >= 10.0
        and poly_prose_gate < 35.0
    )

    summary = {
        "track": "5U.2",
        "iso_flop_plan": iso_info,
        "fwedu_2seed_mean": {
            "5u_dense_champ_g6_iso_param": {"test_fp32_ppl": dense8_ppl, "test_w4_all_ppl": dense8_w4},
            "5u_dense_champ_g6_iso_flop": {
                "iso_token_test_fp32_ppl": dense12_isotok_ppl,
                "iso_flop_test_fp32_ppl": dense12_ppl,
                "iso_flop_test_w4_all_ppl": dense12_w4,
            },
            "5u_dory_elr_champ_g6": {**dory_k, **dory_k_w4, "k4_vs_k1_gain_pct": dory_k4_vs_k1_pct, "k4_w4_deg_pct": dory_w4_deg_pct},
            "5u_dory_nodistill_ctrl_s42": {
                f"k{k}_fp32": ctrl_nodistill["fwedu_eval"]["test_by_k_fp32"][f"k{k}"]["ppl"] for k in (1, 2, 3, 4)
            },
            "5u_dory_polyphase_champ_g6": {
                "poly_soft_fp32_ppl": poly_soft_ppl,
                "poly_hard_fp32_ppl": poly_hard_ppl,
                "poly_soft_w4_all_ppl": poly_w4_ppl,
                "prose_gate_open_pct": poly_prose_gate,
            },
        },
        "web_of_lies_2seed_mean": wol_agg,
        "mqar_2seed_mean": mqar_agg,
        "latency_s42": {arm: raw_fw[arm]["s42"]["latency_bench_b1"] for arm in main_arms},
        "hypotheses": {
            "H5U.2a_pass": h5u2a_pass,
            "H5U.2a_metrics": {
                "monotonic_k1_to_k4": dory_monotonic,
                "k4_vs_k1_gain_pct": dory_k4_vs_k1_pct,
                "dory_k1_ppl": dory_k["k1_fp32"],
                "nodistill_ctrl_k1_ppl": ctrl_k1_ppl,
                "k4_w4_deg_pct": dory_w4_deg_pct,
            },
            "H5U.2b_pass": h5u2b_pass,
            "H5U.2b_metrics": {
                "poly_vs_dory_ppl_gain_pct": poly_vs_dory_ppl_pct,
                "poly_vs_dory_wol_pp": poly_vs_dory_wol_pp,
                "prose_gate_open_pct": poly_prose_gate,
                "reasoning_gate_open_pct": wol_agg["5u_dory_polyphase_champ_g6"].get("reasoning_gate_open_pct"),
            },
            "H5U.2c_comparison": {
                "poly_vs_8L_iso_param_ppl_pct": round(100.0 * (dense8_ppl - poly_soft_ppl) / dense8_ppl, 2),
                "poly_vs_12L_iso_flop_ppl_pct": round(100.0 * (dense12_ppl - poly_soft_ppl) / dense12_ppl, 2),
                "poly_vs_8L_wol_pp": round(wol_agg["5u_dory_polyphase_champ_g6"]["fp32_acc_mean"] - wol_agg["5u_dense_champ_g6_iso_param"]["fp32_acc_mean"], 2),
                "poly_vs_12L_wol_pp": round(wol_agg["5u_dory_polyphase_champ_g6"]["fp32_acc_mean"] - wol_agg["5u_dense_champ_g6_iso_flop"]["fp32_acc_mean"], 2),
            },
        },
    }
    dump_json_strict(OUT_DIR / "summary_5u2_dory_polyphase.json", summary)
    print(f"\n=== TRACK 5U.2 COMPLETE | H5U.2a={h5u2a_pass} | H5U.2b={h5u2b_pass} ===", flush=True)
    return summary


if __name__ == "__main__":
    run_track_5u2()
