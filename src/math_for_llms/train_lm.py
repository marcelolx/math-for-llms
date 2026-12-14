"""Controlled Micro-LM Trainer & Multi-Metric Evaluator (Suite 2, Revised).

Runs 100% deterministic, apples-to-apples experiments on WikiText-103 (8k BPE):
- Exact same seed, exact same token stream, FULL 282,624-token val split (69 batches)
- Supports AdamW, HybridMuon (Newton-Schulz), and custom 5-stage polynomial (`staged_poly`)
- Properly supports nGPT (`hyperspherical`): per-step unit-sphere weight projection + wd=0
- Evaluates:
    * Full-split FP32 Val Loss & Perplexity (282,624 tokens)
    * Zero-shot Quantized Val Perplexity across:
        - `cq4` (plain Sylvester H_128)
        - `rs1_cq4` (single-stage Rudin-Shapiro D*H_128: 1 WHT, 0 extra multiplies)
        - `rand1_cq4` (single-stage random +-1 sign D_rand*H_128 control)
        - `r2_cq4` (2-stage RHT D1*H*D2*H)
        - `e8_4bit` / `e8_3bit` (R1 + fixed-rate E8 with exact Suite 1 betas)
    * Optional per-tensor DC-clipping breakdown (`tok_emb_only` vs `attn_only`)
    * Multi-lane symmetry & manifold diagnostics (`lane_divergence`, `max_manifold_err`)
    * Weight Spectral Effective Rank, Kurtosis, & optional checkpoint saving (`--save-ckpt`)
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
DEFAULT_DATA_DIR = ROOT / "data" / "wikitext103_8k"
FALLBACK_DATA_DIR = Path(r"C:\Users\marce\projects\explorations\math-for-llms\data\wikitext103_8k")
DEFAULT_RESULTS_DIR = ROOT / "results" / "suite2_v2"


def resolve_data_dir(user_dir: str | None) -> Path:
    if user_dir:
        return Path(user_dir)
    if (DEFAULT_DATA_DIR / "train.bin").exists():
        return DEFAULT_DATA_DIR
    if (FALLBACK_DATA_DIR / "train.bin").exists():
        return FALLBACK_DATA_DIR
    return DEFAULT_DATA_DIR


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
    quant_scope: str = "all",
    max_batches: int = 0,
) -> tuple[float, int]:
    """Evaluate validation cross-entropy. `max_batches=0` evaluates the entire val split."""
    model.eval()
    tot_loss = 0.0
    total_avail = (len(val_arr) - 1) // (batch_size * seq_len)
    n_batches = total_avail if max_batches <= 0 else min(max_batches, total_avail)
    for b in range(n_batches):
        base = b * batch_size * seq_len
        xs, ys = [], []
        for k in range(batch_size):
            s = base + k * seq_len
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + 1 + seq_len])
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        logits = model(x, quant_override=quant_override, quant_scope=quant_scope)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        tot_loss += float(loss.item())
    model.train()
    n_tokens = n_batches * batch_size * seq_len
    return tot_loss / max(1, n_batches), n_tokens


@torch.no_grad()
def measure_weight_geometry(model: MicroLM) -> dict:
    """Measure average spectral effective rank & kurtosis of hidden 2D weight matrices."""
    eranks, kurts, crests = [], [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and "tok_emb" not in name and min(p.shape) >= 32:
            w = p.detach().float()
            s = torch.linalg.svdvals(w)
            p_s = (s * s) / ((s * s).sum() + 1e-12)
            ent = -(p_s * torch.log(p_s + 1e-12)).sum().item()
            eranks.append(math.exp(ent) / min(w.shape))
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
    # nGPT disables weight decay per Loshchilov et al. (2024)
    eff_wd = 0.0 if model.cfg.norm_mode == "hyperspherical" else wd

    if opt_name == "adamw":
        decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": eff_wd}, {"params": nodecay, "weight_decay": 0.0}],
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    elif opt_name in ("muon", "staged_poly", "polar_express"):
        muon_p, adamw_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            # Muon applies to 2D hidden linear matrices; embeddings/1D/tiny 4x4/rank-8 cond go to AdamW
            # Note: Kronecker factors (16x16, 24x24) have min>=16 so they enter Muon when mlp_mode=hadamard.
            if p.ndim == 2 and "tok_emb" not in n and "engram" not in n and min(p.shape) >= 16:
                muon_p.append(p)
            else:
                adamw_p.append(p)
        return HybridMuon(
            muon_params=muon_p,
            adamw_params=adamw_p,
            lr_muon=lr_muon,
            lr_adamw=lr,
            weight_decay=eff_wd,
            mode=opt_name,
        )
    raise ValueError(opt_name)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_experiment(args: argparse.Namespace) -> dict:
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")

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

    eff_wd = 0.0 if cfg.norm_mode == "hyperspherical" else args.wd
    print(
        f"\n[Run: {args.name}] seed={args.seed} | params={n_params:,} | opt={args.opt} "
        f"(lr={args.lr}, lr_muon={args.lr_muon}, wd={eff_wd}) | res={args.residual_mode} "
        f"| mlp={args.mlp_mode} | norm={args.norm_mode} | qat={args.qat_mode}",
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
        if cfg.norm_mode == "hyperspherical":
            model.renormalize_ngpt_weights_()

        if step % args.eval_every == 0 or step == args.steps:
            # Use 32 batches for intermediate evals, FULL split at final step
            mb = 0 if step == args.steps else 32
            val_loss, n_val_toks = eval_val_loss(model, val_arr, args.seq_len, args.batch_size, device, max_batches=mb)
            best_val = min(best_val, val_loss)
            dt = time.perf_counter() - t_start
            toks = step * args.batch_size * args.grad_accum * args.seq_len
            tps = toks / max(1e-6, dt)
            avg_tr = running_loss / args.eval_every
            running_loss = 0.0
            rec = {
                "step": step,
                "tokens": toks,
                "val_tokens": n_val_toks,
                "train_loss": round(avg_tr, 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(math.exp(min(20, val_loss)), 2),
                "sec": round(dt, 1),
                "tok_s": round(tps, 0),
            }
            history.append(rec)
            print(
                f"  step {step:4d}/{args.steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| val={val_loss:.4f} (ppl={rec['val_ppl']:6.2f}, {n_val_toks//1000}k tok) "
                f"| {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_start
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len

    # Save checkpoint if requested (fixes B4!)
    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = results_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    # Final FULL-SPLIT validation under FP32 + all quantization modes (282,624 tokens!)
    q_modes = ("none", "cq4", "rs1_cq4", "rand1_cq4", "r2_cq4", "e8_4bit", "e8_3bit")
    if args.skip_quant_eval:
        q_modes = ("none",)
    q_evals = {}
    val_tokens_full = 0
    for qm in q_modes:
        vl, n_toks = eval_val_loss(model, val_arr, args.seq_len, args.batch_size, device, quant_override=qm, max_batches=0)
        val_tokens_full = n_toks
        q_evals[qm] = {"val_loss": round(vl, 4), "val_ppl": round(math.exp(min(20, vl)), 2)}

    # Optional per-tensor DC-clipping breakdown (automatic for hadamard MLP or --dc-breakdown!)
    dc_breakdown = {}
    if (args.dc_breakdown or cfg.mlp_mode == "hadamard") and not args.skip_quant_eval:
        for scope in ("tok_emb_only", "attn_only"):
            dc_breakdown[scope] = {}
            for qm in ("cq4", "rs1_cq4", "rand1_cq4", "r2_cq4"):
                vl, _ = eval_val_loss(
                    model, val_arr, args.seq_len, args.batch_size, device,
                    quant_override=qm, quant_scope=scope, max_batches=0,
                )
                dc_breakdown[scope][qm] = {"val_loss": round(vl, 4), "val_ppl": round(math.exp(min(20, vl)), 2)}

    geom = measure_weight_geometry(model)

    # Lane diagnostics for multi-lane runs
    lane_diag = {}
    if model.lane_in_scale is not None:
        sample_x = torch.from_numpy(
            np.stack([val_arr[k * cfg.seq_len : (k + 1) * cfg.seq_len] for k in range(8)]).astype(np.int64)
        ).to(device)
        lane_diag = model.measure_lane_diagnostics(sample_x)

    result = {
        "name": args.name,
        "seed": args.seed,
        "config": asdict(cfg),
        "opt": args.opt,
        "lr": args.lr,
        "lr_muon": args.lr_muon,
        "wd": eff_wd,
        "params": n_params,
        "total_tokens": total_toks,
        "val_tokens_full": val_tokens_full,
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "final_val_loss": q_evals["none"]["val_loss"],
        "final_val_ppl": q_evals["none"]["val_ppl"],
        "best_val_loss": round(best_val, 4),
        "best_val_ppl": round(math.exp(min(20, best_val)), 2),
        "quant_evals": q_evals,
        "dc_breakdown": dc_breakdown,
        "weight_geometry": geom,
        "lane_diagnostics": lane_diag,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }

    out_file = results_dir / f"{args.name}.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = f"  [Done {args.name}] FP={q_evals['none']['val_ppl']}"
    if "cq4" in q_evals:
        summary += (
            f" | CQ4(H)={q_evals['cq4']['val_ppl']} | RS1(D*H)={q_evals['rs1_cq4']['val_ppl']}"
            f" | Rand1={q_evals['rand1_cq4']['val_ppl']} | R2={q_evals['r2_cq4']['val_ppl']}"
            f" | E8-4b={q_evals['e8_4bit']['val_ppl']} | E8-3b={q_evals['e8_3bit']['val_ppl']}"
        )
    if lane_diag:
        summary += f" | lane_div={lane_diag['mean_lane_divergence']:.3f} err={lane_diag['max_manifold_err']}"
    print(summary, flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--opt", type=str, default="adamw", choices=["adamw", "muon", "staged_poly", "polar_express"])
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
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--residual-mode", type=str, default="standard")
    p.add_argument("--mlp-mode", type=str, default="swiglu")
    p.add_argument("--norm-mode", type=str, default="rmsnorm")
    p.add_argument("--engram", action="store_true")
    p.add_argument("--qat-mode", type=str, default="none")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--dc-breakdown", action="store_true")
    p.add_argument("--skip-quant-eval", action="store_true")
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
