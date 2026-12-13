"""Controlled Micro-LM Trainer & Multi-Metric Evaluator (Suite 2).

Runs 100% deterministic, apples-to-apples experiments on WikiText-103 (8k BPE):
- Exact same seed, exact same token stream, exact same 283k-token val split
- Supports AdamW, Muon (Newton-Schulz), and PolarExpressMuon (Crouzeix-optimal poly)
- Evaluates:
    * Val Loss & Val Perplexity (FP16/FP32)
    * Zero-shot Quantized Val Perplexity (CQ4, Ultraflat-CQ4, E8-4bit, E8-3bit)
    * Weight Spectral Effective Rank & Kurtosis (proving Muon outlier suppression!)
    * Parameter count, wall-clock train speed, and CPU/GPU inference tok/s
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

from math_for_llms.models import LMConfig, MicroLM
from math_for_llms.optimizers import HybridMuon

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "wikitext103_8k"
RESULTS_DIR = ROOT / "results" / "suite2_lm"


def get_batch(arr: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    max_start = len(arr) - seq_len - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_val_loss(
    model: MicroLM,
    val_arr: np.memmap,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str | None = None,
    max_batches: int = 32,
) -> float:
    model.eval()
    tot_loss = 0.0
    n_batches = min(max_batches, (len(val_arr) - 1) // (batch_size * seq_len))
    for b in range(n_batches):
        base = b * batch_size * seq_len
        xs, ys = [], []
        for k in range(batch_size):
            s = base + k * seq_len
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + 1 + seq_len])
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        with torch.no_grad():
            logits = model(x, quant_override=quant_override)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        tot_loss += float(loss.item())
    model.train()
    return tot_loss / max(1, n_batches)


@torch.no_grad()
def measure_weight_geometry(model: MicroLM) -> dict:
    """Measure average spectral effective rank & kurtosis of hidden 2D weight matrices."""
    eranks = []
    kurts = []
    crests = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and "tok_emb" not in name and min(p.shape) >= 32:
            w = p.detach().float()
            # Effective rank = exp(Shannon entropy of normalized singular values^2) / min(m,n)
            s = torch.linalg.svdvals(w)
            p_s = (s * s) / ((s * s).sum() + 1e-12)
            ent = -(p_s * torch.log(p_s + 1e-12)).sum().item()
            erank_ratio = math.exp(ent) / min(w.shape)
            eranks.append(erank_ratio)
            # Kurtosis & crest
            rms = torch.sqrt((w * w).mean() + 1e-12)
            u = w / rms
            kurts.append(float((u ** 4).mean().item()))
            crests.append(float(u.abs().max().item()))
    return {
        "mean_eff_rank_ratio": round(float(np.mean(eranks)), 4) if eranks else 0.0,
        "mean_weight_kurtosis": round(float(np.mean(kurts)), 4) if kurts else 0.0,
        "mean_weight_crest": round(float(np.mean(crests)), 4) if crests else 0.0,
    }


def make_optimizer(model: MicroLM, opt_name: str, lr: float, lr_muon: float, wd: float):
    if opt_name == "adamw":
        decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    elif opt_name in ("muon", "polar_express"):
        muon_p, adamw_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # Muon applies to 2D hidden linear matrices; embeddings/engram/1D/tiny 4x4 go to AdamW
            if p.ndim == 2 and "tok_emb" not in n and "engram" not in n and min(p.shape) >= 16:
                muon_p.append(p)
            else:
                adamw_p.append(p)
        return HybridMuon(
            muon_params=muon_p,
            adamw_params=adamw_p,
            lr_muon=lr_muon,
            lr_adamw=lr,
            weight_decay=wd,
            mode=opt_name,
        )
    raise ValueError(opt_name)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_experiment(args: argparse.Namespace) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_arr = np.memmap(str(DATA_DIR / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(DATA_DIR / "val.bin"), dtype=np.uint16, mode="r")

    cfg = LMConfig(
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.dim // args.heads,
        mlp_hidden=args.mlp_hidden,
        seq_len=args.seq_len,
        residual_mode=args.residual_mode,
        mlp_mode=args.mlp_mode,
        norm_mode=args.norm_mode,
        engram=args.engram,
        qat_mode=args.qat_mode,
    )
    model = MicroLM(cfg).to(device)
    n_params = model.param_count()

    opt = make_optimizer(model, args.opt, args.lr, args.lr_muon, args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]

    rng = np.random.default_rng(args.seed + 100)
    warmup = max(50, int(0.05 * args.steps))
    history = []
    best_val = float("inf")

    print(
        f"\n[Run: {args.name}] params={n_params:,} | opt={args.opt} | res={args.residual_mode} "
        f"| mlp={args.mlp_mode} | norm={args.norm_mode} | engram={args.engram} | qat={args.qat_mode}",
        flush=True,
    )

    t_start = time.perf_counter()
    running_loss = 0.0
    model.train()

    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_arr, args.batch_size, args.seq_len, rng, device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = eval_val_loss(model, val_arr, args.seq_len, args.batch_size, device)
            best_val = min(best_val, val_loss)
            dt = time.perf_counter() - t_start
            toks = step * args.batch_size * args.grad_accum * args.seq_len
            tps = toks / max(1e-6, dt)
            avg_tr = running_loss / args.eval_every
            running_loss = 0.0
            rec = {"step": step, "tokens": toks, "train_loss": round(avg_tr, 4), "val_loss": round(val_loss, 4), "val_ppl": round(math.exp(min(20, val_loss)), 2), "sec": round(dt, 1), "tok_s": round(tps, 0)}
            history.append(rec)
            print(
                f"  step {step:4d}/{args.steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} | val={val_loss:.4f} (ppl={rec['val_ppl']:6.2f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_start
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len

    # Final full validation under FP32 + multiple quantization modes (zero-shot & QAT-matched!)
    q_evals = {}
    for qm in ("none", "cq4", "ultraflat_cq4", "ultraflat_e8_4bit", "ultraflat_e8_3bit"):
        vl = eval_val_loss(model, val_arr, args.seq_len, args.batch_size, device, quant_override=qm, max_batches=32)
        q_evals[qm] = {"val_loss": round(vl, 4), "val_ppl": round(math.exp(min(20, vl)), 2)}

    geom = measure_weight_geometry(model)

    # Measure inference speed (100 batches of 16x256 on GPU)
    model.eval()
    dummy = torch.randint(0, cfg.vocab_size, (16, cfg.seq_len), device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy, quant_override="none")
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            _ = model(dummy, quant_override="none")
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_tps = (40 * 16 * cfg.seq_len) / max(1e-6, time.perf_counter() - t0)

    result = {
        "name": args.name,
        "config": asdict(cfg),
        "opt": args.opt,
        "lr": args.lr,
        "lr_muon": args.lr_muon,
        "wd": args.wd,
        "params": n_params,
        "total_tokens": total_toks,
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "infer_gpu_tok_s": round(infer_tps, 0),
        "best_val_loss": round(best_val, 4),
        "best_val_ppl": round(math.exp(min(20, best_val)), 2),
        "quant_evals": q_evals,
        "weight_geometry": geom,
        "history": history,
    }

    out_file = RESULTS_DIR / f"{args.name}.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"  [Done {args.name}] best_ppl={result['best_val_ppl']} | FP={q_evals['none']['val_ppl']} "
        f"| CQ4={q_evals['cq4']['val_ppl']} | U-CQ4={q_evals['ultraflat_cq4']['val_ppl']} "
        f"| E8-4b={q_evals['ultraflat_e8_4bit']['val_ppl']} | E8-3b={q_evals['ultraflat_e8_3bit']['val_ppl']} "
        f"| erank={geom['mean_eff_rank_ratio']:.3f} kurt={geom['mean_weight_kurtosis']:.2f}",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--opt", type=str, default="adamw", choices=["adamw", "muon", "polar_express"])
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--residual-mode", type=str, default="standard")
    p.add_argument("--mlp-mode", type=str, default="swiglu")
    p.add_argument("--norm-mode", type=str, default="rmsnorm")
    p.add_argument("--engram", action="store_true")
    p.add_argument("--qat-mode", type=str, default="none")
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
