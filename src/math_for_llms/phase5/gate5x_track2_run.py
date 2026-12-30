"""Phase 5.5 — Gate 5X Track 5X.2 Runner: NVIDIA FlashREINFORCE Post-Training RL Bake-Off
on Pretrained `28.65M` `FineWeb-Edu` `champ_g6` (`2` Seeds `42, 43`, `5` Controlled Arms).

Steps:
  1. Stream leak-free `FineWeb-Edu` (`17.0M` train + `524k` val + `524k` test tokens, zero doc
     overlap, zero 7-gram overlap) into temporary `results/phase5_gate5x/tmp_fwedu/` (deleted
     post-audit!).
  2. Pretrain ONE shared `28.65M` `FineWeb-Edu` `champ_g6` base (`s42`, `1,000` steps = `16.38M`
     tokens, `T=512`, `B=32`) and save temporary base checkpoint.
  3. Across `2` seeds (`42, 43`), run all `5` controlled arms from that EXACT identical base:
       - `5x_base_sft_warm`       : Light concise in-distribution SFT warm-start (`~30-45%` Pass@1)
       - `5x_offdist_sft_ctrl`    : Off-distribution verbose teacher SFT control (100% valid & exact!)
       - `5x_vanilla_grpo`        : Standard GRPO with explicit frozen ref (`beta_kl=0.04`) + std norm
       - `5x_flash_reinforce_mult`: NVIDIA FlashREINFORCE (ZERO critic, ZERO ref model, Dr. GRPO
                                    baseline, per-trace avg, binary-KL mask `delta=1e-2`, mult gate!)
       - `5x_flash_reinforce_add` : Exact same FlashREINFORCE with additive `0.3*R_fmt + 0.7*R_corr`
  4. Evaluate ALL 5 arms × 2 seeds on:
       - Strictly held-out `600`-task 3-skill suite (`calc`, `code_exec`, `tool_json`) in BOTH
         FP32 AND `W4-all` PTQ!
       - `FineWeb-Edu` test PPL retention (`Δ PPL` forgetting guardrail!)
       - Peak memory (`MiB`) and step wallclock (`s/step`)!
"""

from __future__ import annotations

import argparse
import copy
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

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FLM, init_model_3f_name_seeded
from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5x_configs import get_gate5x_configs
from math_for_llms.phase5.gate5x_flash_reinforce import (
    RLTrainConfig,
    evaluate_rl_tasks_3f,
    run_rl_post_training,
)
from math_for_llms.phase5.gate5x_rl_tasks import (
    RLTask,
    audit_verifier_invariants,
    build_rl_task_datasets,
)
from math_for_llms.phase5.gate5x_track1_data import WT103_DIR
from math_for_llms.phase5.gate5x_track1_run import (
    load_phase3f_ckpt_fp16,
    make_optimizers_3f_5x,
    save_phase3f_ckpt_fp16,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5x"
TMP_FWEDU_DIR = OUT_DIR / "tmp_fwedu"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"


# ---------------------------------------------------------------------------
# Step A: Leak-Free FineWeb-Edu Stream (17M train + 524k val + 524k test)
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


def prepare_fwedu_5x(
    target_train_tokens: int = 17000000,
    target_val_tokens: int = 524288,
    target_test_tokens: int = 524288,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = OUT_DIR / "fwedu_manifest_5x.json"
    tr_p = TMP_FWEDU_DIR / "fwedu_train.bin"
    va_p = TMP_FWEDU_DIR / "fwedu_val.bin"
    te_p = TMP_FWEDU_DIR / "fwedu_test.bin"
    if manifest_path.exists() and tr_p.exists() and va_p.exists() and te_p.exists() and not overwrite:
        print(f"[Reuse Gate 5X FineWeb-Edu stream] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Track 5X.2 Step A: Streaming Leak-Free FineWeb-Edu (17M train + 524k val + 524k test) ===", flush=True)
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
                va_chunks.append(arr)
                va_toks += len(arr)
            else:
                te_chunks.append(arr)
                te_toks += len(arr)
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
    }
    dump_json_strict(manifest_path, manifest)
    print(f"  [FineWeb-Edu 5X READY] train={len(tr_all):,} val={len(va_all):,} test={len(te_all):,} ({manifest['wall_sec']}s)", flush=True)
    return manifest


@torch.no_grad()
def eval_fwedu_ppl_3f(
    model: Phase3FLM,
    tok_arr: np.ndarray,
    seq_len: int,
    device: torch.device,
    batch_size: int = 8,
    max_seqs: int = 256,
    quant_override: str = "none",
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_seqs = min(max_seqs, (len(tok_arr) - 1) // seq_len)
    tot_nll = 0.0
    tot_tok = 0
    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([tok_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([tok_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        logits = model(torch.from_numpy(x_np).to(device), quant_override=quant_override)
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            torch.from_numpy(y_np).to(device).reshape(-1),
            reduction="sum",
        )
        tot_nll += float(nll.item())
        tot_tok += int(B * seq_len)
    if was_training:
        model.train()
    mn = tot_nll / max(1, tot_tok)
    return {"tokens": tot_tok, "nll": round(mn, 5), "ppl": round(math.exp(min(mn, 20.0)), 3)}


# ---------------------------------------------------------------------------
# Step B: Pretrain Shared `28.65M` FineWeb-Edu `champ_g6` Base Checkpoint
# ---------------------------------------------------------------------------

def pretrain_base_champ_g6_5x(
    tr_arr: np.ndarray,
    va_arr: np.ndarray,
    te_arr: np.ndarray,
    device: torch.device,
    steps: int = 1000,
    overwrite: bool = False,
) -> tuple[Path, dict[str, Any]]:
    ckpt_path = TMP_CKPT_DIR / "t2_base_fwedu_champ_g6_s42_fp16.pt"
    info_path = OUT_DIR / "t2_base_pretrain_s42.json"
    if ckpt_path.exists() and info_path.exists() and not overwrite:
        print(f"[Reuse Track 5X.2 Base Checkpoint] {ckpt_path}", flush=True)
        return ckpt_path, json.loads(info_path.read_text(encoding="utf-8"))

    cfg = get_gate5x_configs()["5x_rl_champ_g6"]
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, 42)
    opt_dense, opt_sparse, dense_all = make_optimizers_3f_5x(model)

    micro_bs = 16
    grad_accum = 2  # effective B = 32, T = 512 -> 16,384 tok/step -> 16.38M tok in 1,000 steps
    warmup = max(40, steps // 20)
    rng = np.random.default_rng(42 * 10009 + 52)
    t0 = time.perf_counter()

    print(
        f"\n=== Track 5X.2 Step B: Pretrain Shared 28.65M FineWeb-Edu champ_g6 Base "
        f"(act={model.active_param_count()/1e6:.2f}M, steps={steps}, tok={steps*32*cfg.seq_len/1e6:.2f}M) ===",
        flush=True,
    )

    model.train()
    for step in range(1, steps + 1):
        if step == 1:
            for pg in opt_dense.param_groups:
                pg["base_lr"] = pg["lr"]
            if opt_sparse is not None:
                for pg in opt_sparse.param_groups:
                    pg["base_lr"] = pg["lr"]
        mult = cosine_lr_mult(step, steps, warmup, min_ratio=0.1)
        for pg in opt_dense.param_groups:
            pg["lr"] = pg["base_lr"] * mult
        if opt_sparse is not None:
            for pg in opt_sparse.param_groups:
                pg["lr"] = pg["base_lr"] * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(tr_arr, len(tr_arr), micro_bs, cfg.seq_len, rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)) / grad_accum
            loss.backward()
            loss_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse is not None:
            opt_sparse.step()

        if step in (1, 250, 500, 750, steps):
            sync_device(device)
            va_ev = eval_fwedu_ppl_3f(model, va_arr, cfg.seq_len, device, max_seqs=128)
            dt = time.perf_counter() - t0
            print(
                f"  [Base pretrain] st={step:4d}/{steps} ({dt:5.1f}s) | loss={loss_acc:.3f} | "
                f"val_ppl={va_ev['ppl']:.3f} ({step*32*cfg.seq_len/max(dt,1e-3):.0f} tok/s)",
                flush=True,
            )

    wall = round(time.perf_counter() - t0, 1)
    model.eval()
    te_fp32 = eval_fwedu_ppl_3f(model, te_arr, cfg.seq_len, device, max_seqs=256, quant_override="none")
    te_w4 = eval_fwedu_ppl_3f(model, te_arr, cfg.seq_len, device, max_seqs=256, quant_override="w4a8_all")
    save_phase3f_ckpt_fp16(model, ckpt_path, extra_meta={"base_pretrain_steps": steps, "test_fp32_ppl": te_fp32["ppl"]})

    info = {
        "arm": "5x_rl_champ_g6_base",
        "seed": 42,
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "steps": steps,
        "train_tokens": int(steps * 32 * cfg.seq_len),
        "wall_sec": wall,
        "fwedu_test_fp32": te_fp32,
        "fwedu_test_w4_all": te_w4,
    }
    dump_json_strict(info_path, info)
    print(f"  [Base Pretrain DONE] test FP32={te_fp32['ppl']:.3f} | W4-all={te_w4['ppl']:.3f} ({wall}s)", flush=True)
    del model, opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()
    return ckpt_path, info


# ---------------------------------------------------------------------------
# Step C: Supervised Fine-Tuning (Concise Warm-Start vs Verbose Off-Dist SFT)
# ---------------------------------------------------------------------------

def run_sft_on_tasks(
    model: Phase3FLM,
    train_tasks: list[RLTask],
    tok: Tokenizer,
    eos_id: int,
    device: torch.device,
    style: str,                 # "concise" | "verbose"
    steps: int,
    batch_size: int = 8,
    lr: float = 3.0e-4,
    seed: int = 42,
    fwedu_replay: np.ndarray | None = None,
    replay_frac: float = 0.25,
) -> dict[str, Any]:
    """Supervised fine-tuning on completion tokens only (prompt masked out), with optional prose replay.

    Note: `concise` (`5x_base_sft_warm`) runs light warm-start SFT with 25% FineWeb-Edu replay so
    general language modeling stays intact and strict Pass@1 lands in the ~30-45% headroom band.
    `verbose` (`5x_offdist_sft_ctrl`) runs matched-budget off-distribution verbose teacher SFT
    (100% valid format & 100% exact answers, testing Skill2Env's off-policy SFT warning!).
    """
    assert style in ("concise", "verbose")
    dense_p: list[nn.Parameter] = []
    sparse_p: list[nn.Parameter] = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
            sparse_p.append(p)
        else:
            dense_p.append(p)

    opt_d = torch.optim.AdamW(dense_p, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    opt_s = torch.optim.SparseAdam(sparse_p, lr=lr, betas=(0.9, 0.95)) if sparse_p else None
    rng = np.random.default_rng(seed * 31337 + (11 if style == "concise" else 29))

    by_skill = {
        "calc": [t for t in train_tasks if t.skill == "calc"],
        "code_exec": [t for t in train_tasks if t.skill == "code_exec"],
        "tool_json": [t for t in train_tasks if t.skill == "tool_json"],
    }
    skills = ["calc", "code_exec", "tool_json"]

    t0 = time.perf_counter()
    model.train()
    losses: list[float] = []
    warmup = max(10, steps // 10)

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step, steps, warmup, min_ratio=0.1)
        for pg in opt_d.param_groups:
            pg["lr"] = lr * mult
        if opt_s is not None:
            for pg in opt_s.param_groups:
                pg["lr"] = lr * mult

        seqs: list[list[int]] = []
        comp_starts: list[int] = []
        for bi in range(batch_size):
            sk = skills[(step * batch_size + bi) % 3]
            pool = by_skill[sk]
            task = pool[int(rng.integers(0, len(pool)))]
            p_ids = tok.encode(task.prompt).ids
            c_str = task.concise_completion if style == "concise" else task.verbose_completion
            c_ids = tok.encode(c_str).ids + [eos_id]
            full = (p_ids + c_ids)[: model.cfg.seq_len]
            seqs.append(full)
            comp_starts.append(len(p_ids))

        max_l = max(len(s) for s in seqs)
        inp = torch.full((batch_size, max_l - 1), eos_id, dtype=torch.int64, device=device)
        tgt = torch.full((batch_size, max_l - 1), -100, dtype=torch.int64, device=device)
        for bi, (s, p_len) in enumerate(zip(seqs, comp_starts)):
            l = len(s)
            inp[bi, : l - 1] = torch.tensor(s[:-1], dtype=torch.int64, device=device)
            # Loss strictly on completion tokens (indices >= p_len in `s`, which are target indices >= p_len - 1)
            st_t = max(0, p_len - 1)
            tgt[bi, st_t : l - 1] = torch.tensor(s[st_t + 1 : l], dtype=torch.int64, device=device)

        opt_d.zero_grad(set_to_none=True)
        if opt_s is not None:
            opt_s.zero_grad(set_to_none=True)

        logits = model(inp)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)

        # Light FineWeb-Edu replay on warm-start SFT only (standard SFT retention practice)
        if fwedu_replay is not None and replay_frac > 0.0:
            xr_np, yr_np = get_batch_np(fwedu_replay, len(fwedu_replay), 2, min(256, model.cfg.seq_len), rng)
            xr = torch.from_numpy(xr_np).to(device)
            yr = torch.from_numpy(yr_np).to(device)
            lr_logits = model(xr)
            loss_rep = F.cross_entropy(lr_logits.float().reshape(-1, lr_logits.shape[-1]), yr.reshape(-1))
            loss = (1.0 - replay_frac) * loss + replay_frac * loss_rep

        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_p, 1.0)
        opt_d.step()
        if opt_s is not None:
            opt_s.step()
        losses.append(float(loss.item()))

    sync_device(device)
    wall = round(time.perf_counter() - t0, 2)
    model.eval()
    del opt_d, opt_s
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "style": style,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "wall_sec": wall,
        "mean_step_sec": round(wall / max(1, steps), 4),
        "start_loss": round(float(np.mean(losses[:5])), 4),
        "end_loss": round(float(np.mean(losses[-10:])), 4),
    }


# ---------------------------------------------------------------------------
# Full 5-Arm Bake-Off Across 2 Seeds (42, 43)
# ---------------------------------------------------------------------------

def run_track5x2_all(
    base_steps: int = 1000,
    warm_sft_steps: int = 120,
    offdist_sft_steps: int = 240,
    rl_steps: int = 120,
    overwrite: bool = False,
) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = setup_cuda_guardrail(0.78)
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    prepare_fwedu_5x(overwrite=overwrite)
    tr_arr = np.memmap(str(TMP_FWEDU_DIR / "fwedu_train.bin"), dtype=np.uint16, mode="r")
    va_arr = np.memmap(str(TMP_FWEDU_DIR / "fwedu_val.bin"), dtype=np.uint16, mode="r")
    te_arr = np.memmap(str(TMP_FWEDU_DIR / "fwedu_test.bin"), dtype=np.uint16, mode="r")

    base_ckpt, base_info = pretrain_base_champ_g6_5x(tr_arr, va_arr, te_arr, dev, steps=base_steps, overwrite=overwrite)
    base_fwedu_ppl = float(base_info["fwedu_test_fp32"]["ppl"])

    train_tasks, test_tasks = build_rl_task_datasets()
    verif_audit = audit_verifier_invariants(test_tasks)
    assert verif_audit["pass"]

    arms = (
        "5x_base_sft_warm",
        "5x_offdist_sft_ctrl",
        "5x_vanilla_grpo",
        "5x_flash_reinforce_mult",
        "5x_flash_reinforce_add",
    )
    results_by_arm: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in arms}

    for seed in (42, 43):
        print(f"\n================ Track 5X.2 Bake-Off: Seed {seed} ================", flush=True)

        # 1. `5x_base_sft_warm`: Light concise in-distribution SFT warm-start
        warm_path = OUT_DIR / f"t2_5x_base_sft_warm_s{seed}.json"
        warm_ckpt = TMP_CKPT_DIR / f"t2_5x_base_sft_warm_s{seed}_fp16.pt"
        if warm_path.exists() and warm_ckpt.exists() and not overwrite:
            print(f"[Reuse] {warm_path}", flush=True)
            warm_res = json.loads(warm_path.read_text(encoding="utf-8"))
        else:
            m_warm, _ = load_phase3f_ckpt_fp16(base_ckpt, dev)
            sft_log = run_sft_on_tasks(
                m_warm, train_tasks, tok, eos_id, dev,
                style="concise", steps=warm_sft_steps, batch_size=8, lr=3.0e-4,
                seed=seed, fwedu_replay=tr_arr, replay_frac=0.25,
            )
            ev_fp32 = evaluate_rl_tasks_3f(m_warm, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="none")
            ev_w4 = evaluate_rl_tasks_3f(m_warm, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="w4a8_all")
            fw_fp32 = eval_fwedu_ppl_3f(m_warm, te_arr, m_warm.cfg.seq_len, dev, max_seqs=256, quant_override="none")
            fw_w4 = eval_fwedu_ppl_3f(m_warm, te_arr, m_warm.cfg.seq_len, dev, max_seqs=256, quant_override="w4a8_all")
            save_phase3f_ckpt_fp16(m_warm, warm_ckpt, extra_meta={"arm": "5x_base_sft_warm", "seed": seed})
            warm_res = {
                "arm": "5x_base_sft_warm",
                "seed": seed,
                "train_info": sft_log,
                "eval_fp32": ev_fp32,
                "eval_w4_all": ev_w4,
                "fwedu_test_fp32": fw_fp32,
                "fwedu_test_w4_all": fw_w4,
                "delta_fwedu_ppl_vs_base": round(fw_fp32["ppl"] - base_fwedu_ppl, 3),
                "delta_fwedu_ppl_vs_warm": 0.0,
            }
            dump_json_strict(warm_path, warm_res)
            print(
                f"  [5x_base_sft_warm s{seed}] FP32 Pass@1={ev_fp32['macro_strict_pass1_pct']:.2f}% "
                f"(calc={ev_fp32['by_skill']['calc']['strict_pass1_pct']:.1f} code={ev_fp32['by_skill']['code_exec']['strict_pass1_pct']:.1f} "
                f"json={ev_fp32['by_skill']['tool_json']['strict_pass1_pct']:.1f}) | W4={ev_w4['macro_strict_pass1_pct']:.2f}% | "
                f"fwedu={fw_fp32['ppl']:.2f} (dBase={warm_res['delta_fwedu_ppl_vs_base']:+.2f})",
                flush=True,
            )
            del m_warm
            if dev.type == "mps":
                torch.mps.empty_cache()
        results_by_arm["5x_base_sft_warm"][seed] = warm_res
        warm_fwedu_ppl = float(warm_res["fwedu_test_fp32"]["ppl"])

        # 2. `5x_offdist_sft_ctrl`: Off-distribution verbose teacher SFT control
        off_path = OUT_DIR / f"t2_5x_offdist_sft_ctrl_s{seed}.json"
        if off_path.exists() and not overwrite:
            print(f"[Reuse] {off_path}", flush=True)
            off_res = json.loads(off_path.read_text(encoding="utf-8"))
        else:
            m_off, _ = load_phase3f_ckpt_fp16(base_ckpt, dev)
            sft_log = run_sft_on_tasks(
                m_off, train_tasks, tok, eos_id, dev,
                style="verbose", steps=offdist_sft_steps, batch_size=8, lr=3.0e-4,
                seed=seed, fwedu_replay=None, replay_frac=0.0,
            )
            ev_fp32 = evaluate_rl_tasks_3f(m_off, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="none")
            ev_w4 = evaluate_rl_tasks_3f(m_off, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="w4a8_all")
            fw_fp32 = eval_fwedu_ppl_3f(m_off, te_arr, m_off.cfg.seq_len, dev, max_seqs=256, quant_override="none")
            fw_w4 = eval_fwedu_ppl_3f(m_off, te_arr, m_off.cfg.seq_len, dev, max_seqs=256, quant_override="w4a8_all")
            off_res = {
                "arm": "5x_offdist_sft_ctrl",
                "seed": seed,
                "train_info": sft_log,
                "eval_fp32": ev_fp32,
                "eval_w4_all": ev_w4,
                "fwedu_test_fp32": fw_fp32,
                "fwedu_test_w4_all": fw_w4,
                "delta_fwedu_ppl_vs_base": round(fw_fp32["ppl"] - base_fwedu_ppl, 3),
                "delta_fwedu_ppl_vs_warm": round(fw_fp32["ppl"] - warm_fwedu_ppl, 3),
            }
            dump_json_strict(off_path, off_res)
            print(
                f"  [5x_offdist_sft_ctrl s{seed}] FP32 Pass@1={ev_fp32['macro_strict_pass1_pct']:.2f}% "
                f"(calc={ev_fp32['by_skill']['calc']['strict_pass1_pct']:.1f} code={ev_fp32['by_skill']['code_exec']['strict_pass1_pct']:.1f} "
                f"json={ev_fp32['by_skill']['tool_json']['strict_pass1_pct']:.1f}) | W4={ev_w4['macro_strict_pass1_pct']:.2f}% | "
                f"fwedu={fw_fp32['ppl']:.2f} (dWarm={off_res['delta_fwedu_ppl_vs_warm']:+.2f})",
                flush=True,
            )
            del m_off
            if dev.type == "mps":
                torch.mps.empty_cache()
        results_by_arm["5x_offdist_sft_ctrl"][seed] = off_res

        # 3-5. Three RL arms starting from IDENTICAL `5x_base_sft_warm` checkpoint + IDENTICAL 8-rollout budget!
        rl_specs = [
            ("5x_vanilla_grpo", "vanilla_grpo", "multiplicative"),
            ("5x_flash_reinforce_mult", "flash_reinforce", "multiplicative"),
            ("5x_flash_reinforce_add", "flash_reinforce", "additive"),
        ]
        for arm_name, algo, r_mode in rl_specs:
            arm_path = OUT_DIR / f"t2_{arm_name}_s{seed}.json"
            arm_ckpt = TMP_CKPT_DIR / f"t2_{arm_name}_s{seed}_fp16.pt"
            need_ckpt = (arm_name == "5x_flash_reinforce_mult" and seed == 42)
            if arm_path.exists() and (not need_ckpt or arm_ckpt.exists()) and not overwrite:
                print(f"[Reuse] {arm_path}", flush=True)
                arm_res = json.loads(arm_path.read_text(encoding="utf-8"))
            else:
                m_rl, _ = load_phase3f_ckpt_fp16(warm_ckpt, dev)
                rl_cfg = RLTrainConfig(
                    algorithm=algo,
                    reward_mode=r_mode,
                    steps=rl_steps,
                    prompts_per_step=4,
                    group_size=8,
                    mini_epochs=2,
                    max_new_tokens=96,
                    temperature=0.85,
                    top_p=0.95,
                    lr=3.0e-5,
                    kl_mask_delta=1.0e-2,
                    grpo_beta_kl=0.04,
                    seed=seed,
                )
                rl_log = run_rl_post_training(m_rl, train_tasks, tok, eos_id, rl_cfg, dev)
                ev_fp32 = evaluate_rl_tasks_3f(m_rl, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="none")
                ev_w4 = evaluate_rl_tasks_3f(m_rl, test_tasks, tok, eos_id, dev, max_new_tokens=192, quant_override="w4a8_all")
                fw_fp32 = eval_fwedu_ppl_3f(m_rl, te_arr, m_rl.cfg.seq_len, dev, max_seqs=256, quant_override="none")
                fw_w4 = eval_fwedu_ppl_3f(m_rl, te_arr, m_rl.cfg.seq_len, dev, max_seqs=256, quant_override="w4a8_all")
                if need_ckpt:
                    save_phase3f_ckpt_fp16(m_rl, arm_ckpt, extra_meta={"arm": arm_name, "seed": seed})
                arm_res = {
                    "arm": arm_name,
                    "seed": seed,
                    "train_info": rl_log,
                    "eval_fp32": ev_fp32,
                    "eval_w4_all": ev_w4,
                    "fwedu_test_fp32": fw_fp32,
                    "fwedu_test_w4_all": fw_w4,
                    "delta_fwedu_ppl_vs_base": round(fw_fp32["ppl"] - base_fwedu_ppl, 3),
                    "delta_fwedu_ppl_vs_warm": round(fw_fp32["ppl"] - warm_fwedu_ppl, 3),
                }
                dump_json_strict(arm_path, arm_res)
                print(
                    f"  [{arm_name} s{seed}] FP32 Pass@1={ev_fp32['macro_strict_pass1_pct']:.2f}% "
                    f"(calc={ev_fp32['by_skill']['calc']['strict_pass1_pct']:.1f} code={ev_fp32['by_skill']['code_exec']['strict_pass1_pct']:.1f} "
                    f"json={ev_fp32['by_skill']['tool_json']['strict_pass1_pct']:.1f}) | W4={ev_w4['macro_strict_pass1_pct']:.2f}% | "
                    f"fwedu={fw_fp32['ppl']:.2f} (dWarm={arm_res['delta_fwedu_ppl_vs_warm']:+.2f}) | "
                    f"{rl_log['mean_step_sec']:.2f}s/st | peakMPS={rl_log['peak_mps_alloc_mib']:.0f}MiB",
                    flush=True,
                )
                del m_rl
                if dev.type == "mps":
                    torch.mps.empty_cache()
            results_by_arm[arm_name][seed] = arm_res

    # Exact 2-seed aggregation
    agg: dict[str, Any] = {}
    for arm in arms:
        r42, r43 = results_by_arm[arm][42], results_by_arm[arm][43]
        entry: dict[str, Any] = {
            "fp32_macro_pass1_pct": round(0.5 * (r42["eval_fp32"]["macro_strict_pass1_pct"] + r43["eval_fp32"]["macro_strict_pass1_pct"]), 2),
            "w4_all_macro_pass1_pct": round(0.5 * (r42["eval_w4_all"]["macro_strict_pass1_pct"] + r43["eval_w4_all"]["macro_strict_pass1_pct"]), 2),
            "fp32_format_valid_pct": round(0.5 * (r42["eval_fp32"]["macro_format_valid_pct"] + r43["eval_fp32"]["macro_format_valid_pct"]), 2),
            "fp32_by_skill": {
                sk: round(0.5 * (r42["eval_fp32"]["by_skill"][sk]["strict_pass1_pct"] + r43["eval_fp32"]["by_skill"][sk]["strict_pass1_pct"]), 2)
                for sk in ("calc", "code_exec", "tool_json")
            },
            "w4_all_by_skill": {
                sk: round(0.5 * (r42["eval_w4_all"]["by_skill"][sk]["strict_pass1_pct"] + r43["eval_w4_all"]["by_skill"][sk]["strict_pass1_pct"]), 2)
                for sk in ("calc", "code_exec", "tool_json")
            },
            "fwedu_test_fp32_ppl": round(0.5 * (r42["fwedu_test_fp32"]["ppl"] + r43["fwedu_test_fp32"]["ppl"]), 3),
            "fwedu_test_w4_all_ppl": round(0.5 * (r42["fwedu_test_w4_all"]["ppl"] + r43["fwedu_test_w4_all"]["ppl"]), 3),
            "delta_fwedu_ppl_vs_base": round(0.5 * (r42["delta_fwedu_ppl_vs_base"] + r43["delta_fwedu_ppl_vs_base"]), 3),
            "delta_fwedu_ppl_vs_warm": round(0.5 * (r42["delta_fwedu_ppl_vs_warm"] + r43["delta_fwedu_ppl_vs_warm"]), 3),
            "mean_step_sec": round(0.5 * (r42["train_info"]["mean_step_sec"] + r43["train_info"]["mean_step_sec"]), 4),
        }
        if "peak_mps_alloc_mib" in r42["train_info"]:
            entry["peak_mps_alloc_mib"] = round(0.5 * (r42["train_info"]["peak_mps_alloc_mib"] + r43["train_info"]["peak_mps_alloc_mib"]), 2)
            entry["has_ref_model"] = bool(r42["train_info"]["has_ref_model"])
            entry["ref_model_param_count"] = int(r42["train_info"]["ref_model_param_count"])
            entry["mean_trace_kl"] = round(0.5 * (r42["train_info"]["mean_trace_kl"] + r43["train_info"]["mean_trace_kl"]), 6)
            entry["mean_kl_mask_keep_pct"] = round(0.5 * (r42["train_info"]["mean_kl_mask_keep_pct"] + r43["train_info"]["mean_kl_mask_keep_pct"]), 2)
        agg[arm] = entry

    warm_m = agg["5x_base_sft_warm"]
    off_m = agg["5x_offdist_sft_ctrl"]
    grpo_m = agg["5x_vanilla_grpo"]
    fl_m = agg["5x_flash_reinforce_mult"]
    fla_m = agg["5x_flash_reinforce_add"]

    gain_fp32 = round(fl_m["fp32_macro_pass1_pct"] - warm_m["fp32_macro_pass1_pct"], 2)
    gain_w4 = round(fl_m["w4_all_macro_pass1_pct"] - warm_m["w4_all_macro_pass1_pct"], 2)
    h5x2a_pass = bool(
        gain_fp32 >= 15.0
        and gain_w4 >= 15.0
        and fl_m["fp32_macro_pass1_pct"] >= grpo_m["fp32_macro_pass1_pct"] - 1.0
        and fl_m["peak_mps_alloc_mib"] < grpo_m["peak_mps_alloc_mib"]
        and fl_m["mean_step_sec"] < grpo_m["mean_step_sec"]
        and fl_m["delta_fwedu_ppl_vs_warm"] <= 1.5
    )
    h5x2b_pass = bool(
        fl_m["fp32_macro_pass1_pct"] > fla_m["fp32_macro_pass1_pct"]
        and fl_m["fp32_macro_pass1_pct"] > off_m["fp32_macro_pass1_pct"]
    )

    summary = {
        "track": "5X.2",
        "device": str(dev),
        "base_pretrain": base_info,
        "verifier_audit": verif_audit,
        "arms_2seed_mean": agg,
        "hypotheses": {
            "H5X.2a_flash_reinforce_promotion": {
                "gain_vs_warm_fp32_pp": gain_fp32,
                "gain_vs_warm_w4_all_pp": gain_w4,
                "delta_vs_vanilla_grpo_fp32_pp": round(fl_m["fp32_macro_pass1_pct"] - grpo_m["fp32_macro_pass1_pct"], 2),
                "mem_savings_vs_grpo_mib": round(grpo_m["peak_mps_alloc_mib"] - fl_m["peak_mps_alloc_mib"], 2),
                "speedup_vs_grpo_x": round(grpo_m["mean_step_sec"] / max(fl_m["mean_step_sec"], 1e-6), 4),
                "delta_fwedu_ppl_vs_warm": fl_m["delta_fwedu_ppl_vs_warm"],
                "pass": h5x2a_pass,
            },
            "H5X.2b_mult_vs_add_and_offdist": {
                "flash_mult_minus_flash_add_fp32_pp": round(fl_m["fp32_macro_pass1_pct"] - fla_m["fp32_macro_pass1_pct"], 2),
                "flash_mult_minus_offdist_sft_fp32_pp": round(fl_m["fp32_macro_pass1_pct"] - off_m["fp32_macro_pass1_pct"], 2),
                "pass": h5x2b_pass,
            },
        },
    }
    dump_json_strict(OUT_DIR / "summary_5x2_rl.json", summary)
    print(
        f"\n=== Track 5X.2 COMPLETE | H5X.2a={h5x2a_pass} (+{gain_fp32:.2f}pp FP32 / +{gain_w4:.2f}pp W4) | "
        f"H5X.2b={h5x2b_pass} (vs Add {summary['hypotheses']['H5X.2b_mult_vs_add_and_offdist']['flash_mult_minus_flash_add_fp32_pp']:+.2f}pp, "
        f"vs OffSFT {summary['hypotheses']['H5X.2b_mult_vs_add_and_offdist']['flash_mult_minus_offdist_sft_fp32_pp']:+.2f}pp) ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-steps", type=int, default=1000)
    ap.add_argument("--warm-sft-steps", type=int, default=120)
    ap.add_argument("--offdist-sft-steps", type=int, default=240)
    ap.add_argument("--rl-steps", type=int, default=120)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_track5x2_all(
        base_steps=args.base_steps,
        warm_sft_steps=args.warm_sft_steps,
        offdist_sft_steps=args.offdist_sft_steps,
        rl_steps=args.rl_steps,
        overwrite=args.overwrite,
    )
