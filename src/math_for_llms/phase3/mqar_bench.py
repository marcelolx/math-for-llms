"""Experiment 3C.2 — Deterministic Leak-Free Multi-Query Associative Recall (MQAR) & Length Extrapolation Benchmark.

Tests true long-range associative recall and length extrapolation (`T = 256 -> 512 -> 1024`) across
all 4 Gate 3C token-mixer architectures (3 seeds `42, 43, 44`, compact `6L, d=192, heads=6, kv_heads=2`):
  1. `mqar_dense_rope`         : 6L Full RoPE GQA
  2. `mqar_hybrid_swa_nope`    : 4 Local-SWA-RoPE (W=64) + 2 Global-NoPE Gated Attention
  3. `mqar_parattt_pure`       : 6L Pure FP32 ParaTTT (N=2) (+ mandatory TTT-On vs TTT-Off!)
  4. `mqar_hybrid_parattt_nope`: 4 ParaTTT (N=2) + 2 Global-NoPE Gated Attention (+ mandatory TTT-On vs TTT-Off!)

Disjoint Vocabulary (V = 512):
  - 0         : PAD / unused
  - 1..128    : Distractor tokens (128 distinct noise tokens)
  - 129..320  : Key tokens (192 distinct keys; K distinct keys sampled without replacement per sequence)
  - 321..511  : Value tokens (191 distinct values; K values sampled independently per sequence!)

Sequence Layout (strictly causal next-token prediction, ZERO label leak):
  - Length `T`, `K` key-value pairs (`K in [8, 16]` during training at `T=256`; `K=16` on all fixed test sets).
  - First `prefix_end = int(0.70 * T)` positions hold `K` non-overlapping `[key_i, val_i]` pairs at random
    even-aligned slots, surrounded by random distractor tokens.
  - Final `2 * K` positions (`T - 2*K .. T - 1`) hold all `K` queries in a random permutation:
    `[k_p1, v_p1, k_p2, v_p2, ..., k_pK, v_pK]`.
  - Loss and exact-match top-1 accuracy are computed ONLY at the query-answer positions where the model
    reads `k_pj` (at position `t`) and predicts `v_pj` (as target `y[t] = x[t+1]`)!
  - Note: random chance among the 191 values is `0.52%`, and guessing among the 16 in-context values is `6.25%`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail
from math_for_llms.phase3.models_3c import (
    Phase3CConfig,
    Phase3CLM,
    compute_exact_macs_and_state_3c,
    init_model_3c_name_seeded,
)
from math_for_llms.phase3.train_3c import cosine_lr_mult, make_hybrid_muon_3c

VOCAB_SIZE = 512
DIST_LO, DIST_HI = 1, 129      # 128 distractors
KEY_LO, KEY_HI = 129, 321      # 192 keys
VAL_LO, VAL_HI = 321, 512      # 191 values


def generate_mqar_batch(
    batch_size: int,
    seq_len: int,
    n_pairs_min: int,
    n_pairs_max: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly causal MQAR `(x, y, query_mask)` where `query_mask` marks exact value targets.

    For sequence `seq` of length `seq_len + 1`, `x = seq[:-1]`, `y = seq[1:]`, and `query_mask[t] == True`
    iff `x[t]` is a query key `k_pj` and `y[t]` is its unique ground-truth value `v_pj` written earlier!
    """
    full_len = seq_len + 1
    seq = rng.integers(DIST_LO, DIST_HI, size=(batch_size, full_len), dtype=np.int64)
    qmask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    key_pool = np.arange(KEY_LO, KEY_HI, dtype=np.int64)
    val_pool = np.arange(VAL_LO, VAL_HI, dtype=np.int64)

    for b in range(batch_size):
        K = int(rng.integers(n_pairs_min, n_pairs_max + 1)) if n_pairs_max > n_pairs_min else int(n_pairs_min)
        keys = rng.choice(key_pool, size=K, replace=False)
        vals = rng.choice(val_pool, size=K, replace=True)

        # Place K non-overlapping [key, val] pairs in the first 70% of the sequence (2-token slots)
        q_start = full_len - 2 * K
        prefix_slots = min(int(0.70 * seq_len), q_start) // 2
        assert prefix_slots >= K, f"Not enough prefix slots ({prefix_slots}) for K={K} at T={seq_len}"
        chosen_slots = np.sort(rng.choice(prefix_slots, size=K, replace=False))
        for i, sl in enumerate(chosen_slots):
            pos = int(sl) * 2
            seq[b, pos] = keys[i]
            seq[b, pos + 1] = vals[i]

        # Place permuted queries [k_p1, v_p1, ..., k_pK, v_pK] at the end
        perm = rng.permutation(K)
        for j, idx in enumerate(perm):
            qpos = q_start + 2 * j
            seq[b, qpos] = keys[idx]
            seq[b, qpos + 1] = vals[idx]
            qmask[b, qpos] = True  # x[qpos] == keys[idx], y[qpos] == vals[idx]

    x = seq[:, :-1]
    y = seq[:, 1:]
    return x, y, qmask


@torch.no_grad()
def eval_mqar_split(
    model: Phase3CLM,
    seq_len: int,
    n_pairs: int,
    n_seqs: int,
    eval_bs: int,
    device: torch.device,
    eval_seed: int,
    ttt_off: bool = False,
) -> dict[str, float]:
    """Deterministic exact-match top-1 accuracy & query NLL on `n_seqs` held-out MQAR sequences."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(eval_seed)
    tot_correct = 0
    tot_queries = 0
    tot_nll = 0.0

    for start in range(0, n_seqs, eval_bs):
        bs = min(eval_bs, n_seqs - start)
        x_np, y_np, m_np = generate_mqar_batch(bs, seq_len, n_pairs, n_pairs, rng)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        m = torch.from_numpy(m_np).to(device)

        logits = model(x, ttt_off=ttt_off)
        q_logits = logits[m]  # (Q, V)
        q_targets = y[m]      # (Q,)
        preds = q_logits.argmax(dim=-1)
        tot_correct += int((preds == q_targets).sum().item())
        tot_queries += int(q_targets.numel())
        tot_nll += float(F.cross_entropy(q_logits, q_targets, reduction="sum").item())

    if was_training:
        model.train()

    acc = 100.0 * tot_correct / max(1, tot_queries)
    nll = tot_nll / max(1, tot_queries)
    return {
        "seq_len": int(seq_len),
        "n_pairs": int(n_pairs),
        "n_queries": int(tot_queries),
        "acc_pct": round(acc, 3),
        "query_nll": round(nll, 4),
    }


def run_mqar_single(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.run_name}.json"
    if out_file.exists() and not args.overwrite:
        print(f"[Skip existing MQAR] {args.run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    cfg = Phase3CConfig(
        vocab_size=VOCAB_SIZE,
        seq_len=args.seq_len,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.dim // args.heads,
        mlp_hidden=args.mlp_hidden,
        arch=args.arch,
        swa_window=args.swa_window,
        ttt_heads=args.ttt_heads,
        ttt_head_dim=args.ttt_head_dim,
        ttt_mlp_dim=args.ttt_mlp_dim,
        ttt_chunk_size=args.ttt_chunk_size,
        ttt_picard_iters=args.ttt_picard_iters,
        ttt_picard_damping=args.ttt_picard_damping,
        ttt_eta_max=args.ttt_eta_max,
        ttt_output_gate=args.ttt_output_gate,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3CLM(cfg).to(device)
    init_model_3c_name_seeded(model, args.seed)
    opt = make_hybrid_muon_3c(model, lr=args.lr, lr_muon=args.lr_muon, wd=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    train_rng = np.random.default_rng(args.seed + 50000)

    n_params = model.param_count()
    macs = compute_exact_macs_and_state_3c(cfg)
    warmup = max(50, int(0.05 * args.steps))

    print(
        f"\n[MQAR Run: {args.run_name}] arch={args.arch} seed={args.seed} | params={n_params/1e6:.3f}M "
        f"| steps={args.steps} bs={args.batch_size} ms={args.micro_split} T_train={args.seq_len}",
        flush=True,
    )

    assert args.batch_size % args.micro_split == 0
    mbs = args.batch_size // args.micro_split

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    model.train()
    history = []
    running_loss = 0.0
    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        x_np, y_np, m_np = generate_mqar_batch(args.batch_size, args.seq_len, 8, 16, train_rng)
        step_loss = 0.0
        for mi in range(args.micro_split):
            s0, s1 = mi * mbs, (mi + 1) * mbs
            x = torch.from_numpy(x_np[s0:s1]).to(device)
            y = torch.from_numpy(y_np[s0:s1]).to(device)
            m = torch.from_numpy(m_np[s0:s1]).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits[m], y[m]) / args.micro_split
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss += step_loss

        if step % args.eval_every == 0 or step == args.steps:
            ev256 = eval_mqar_split(model, 256, 16, 128, 32, device, eval_seed=900256, ttt_off=False)
            dt = time.perf_counter() - t0
            avg_l = running_loss / max(1, (step - (history[-1]["step"] if history else 0)))
            running_loss = 0.0
            history.append({"step": step, "train_nll": round(avg_l, 4), "val256_acc": ev256["acc_pct"], "sec": round(dt, 1)})
            print(f"  step {step:4d}/{args.steps} | tr_nll={avg_l:.4f} | val256_acc={ev256['acc_pct']:6.2f}% ({dt:.1f}s)", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_sec = time.perf_counter() - t0
    peak_vram = get_peak_vram_mib(device)
    assert peak_vram < 3200.0, f"VRAM guardrail breached in MQAR: {peak_vram} MiB"

    # Save checkpoint
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.run_name}.pt"
    torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    # Full held-out evaluation across T = 256, 512, 1024 (512 sequences = 8,192 queries per length!)
    eval_on = {}
    eval_off = {}
    has_ttt = any(blk.ttt is not None for blk in model.blocks)
    for seq_t, eval_seed, ebs in [(256, 910256, 32), (512, 910512, 16), (1024, 911024, 8)]:
        eval_on[str(seq_t)] = eval_mqar_split(model, seq_t, 16, 512, ebs, device, eval_seed=eval_seed, ttt_off=False)
        if has_ttt:
            eval_off[str(seq_t)] = eval_mqar_split(model, seq_t, 16, 512, ebs, device, eval_seed=eval_seed, ttt_off=True)

    ttt_delta = {}
    if has_ttt:
        for seq_t in ("256", "512", "1024"):
            ttt_delta[seq_t] = round(eval_on[seq_t]["acc_pct"] - eval_off[seq_t]["acc_pct"], 3)

    res = {
        "run_name": args.run_name,
        "arch": args.arch,
        "seed": args.seed,
        "config": asdict(cfg),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "train_sec": round(total_sec, 1),
        "peak_vram_mib": peak_vram,
        "macs_and_state": macs,
        "eval_on": eval_on,
        "eval_off": eval_off,
        "ttt_on_minus_off_acc_pp": ttt_delta,
        "ckpt_path": str(ckpt_path),
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE MQAR {args.run_name}] T256={eval_on['256']['acc_pct']:6.2f}% "
        f"| T512={eval_on['512']['acc_pct']:6.2f}% | T1024={eval_on['1024']['acc_pct']:6.2f}% | VRAM={peak_vram:.0f} MiB"
    )
    if ttt_delta:
        msg += f" | TTT-Off(256/512/1024)={eval_off['256']['acc_pct']:.1f}/{eval_off['512']['acc_pct']:.1f}/{eval_off['1024']['acc_pct']:.1f}%"
    print(msg, flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arch", type=str, required=True, choices=["dense", "hybrid_swa_nope", "parattt_pure", "hybrid_parattt_nope"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-split", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--swa-window", type=int, default=64)
    p.add_argument("--ttt-heads", type=int, default=4)
    p.add_argument("--ttt-head-dim", type=int, default=32)
    p.add_argument("--ttt-mlp-dim", type=int, default=64)
    p.add_argument("--ttt-chunk-size", type=int, default=64)
    p.add_argument("--ttt-picard-iters", type=int, default=2)
    p.add_argument("--ttt-picard-damping", type=float, default=0.8)
    p.add_argument("--ttt-eta-max", type=float, default=0.5)
    p.add_argument("--ttt-output-gate", type=str, default="headwise", choices=["headwise", "elementwise"])
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_mqar_single(args)


if __name__ == "__main__":
    main()
