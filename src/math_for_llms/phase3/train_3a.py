"""Phase 3 — Gate 3A Unified Trainer (Baseline, Latent Feedback, x0/resid, Block AttnRes, Combo).

Guarantees:
- Exact Suite 2 `11_muon_qk_std` baseline config & hyperparameters (`wd=0.05, lr=3e-3, lr_muon=0.025,
  batch=16 x accum=2, warmup=max(50, int(0.05*steps)), min_ratio=0.1, grad_clip=1.0`)
- Bit-identical per-parameter name-seeded initialization across all Gate 3A arms
- Separate RNG streams for data batching (`seed + 100`) and Latent Feedback dropout (`seed + 7777`)
  so feedback Bernoulli draws NEVER perturb the data stream!
- Strict GTX 1650 VRAM cap (`set_per_process_memory_fraction(0.78, device=0)`)
- Full 282,624-token `val.bin` evaluation reporting FP32 `val_ppl`, `val_bpb`, and zero-shot
  `W4A8` + `RS1-CQ4` + `E8-4bit` PTQ!
- Supports optional fixed-unique-token pool (`--unique-tokens`) for multi-epoch data-constrained
  & high-TPP (`U/N >= 75-100`) crossover experiments!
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

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import (
    eval_val_full,
    evaluate_all_ptq,
    get_peak_vram_mib,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
)
from math_for_llms.phase3.models_3a import (
    Phase3Config,
    Phase3LM,
    compute_exact_macs_per_token,
    init_model_name_seeded,
    verify_strict_causality,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon(model: Phase3LM, lr: float, lr_muon: float, wd: float) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Exact Suite 2 rule: 2D hidden linear matrices -> Muon; tok_emb & 1D -> AdamW.
        # When feedback_norm_match=True, keep fb_proj in AdamW alongside tok_emb to prevent
        # Muon spectral-norm inflation on the embedding-level feedback injection.
        if p.ndim == 2 and "tok_emb" not in n and min(p.shape) >= 16 and not (model.cfg.feedback_norm_match and "fb_proj" in n):
            muon_p.append(p)
        else:
            adamw_p.append(p)
    return HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode="muon",
    )


def get_batch(arr: np.ndarray, max_len: int, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    max_start = max_len - seq_len - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def build_arm_config(
    arm: str,
    dim: int = 384,
    layers: int = 6,
    heads: int = 6,
    kv_heads: int = 2,
    mlp_hidden: int = 1024,
    seq_len: int = 256,
    feedback_drop_prob: float = 0.15,
    feedback_norm_match: bool = False,
) -> Phase3Config:
    base = dict(
        dim=dim,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=dim // heads,
        mlp_hidden=mlp_hidden,
        seq_len=seq_len,
        feedback_drop_prob=feedback_drop_prob,
        feedback_norm_match=feedback_norm_match,
    )
    if arm == "baseline":
        return Phase3Config(**base)
    if arm == "x0_resid":
        return Phase3Config(**base, use_x0_resid=True)
    if arm == "block_attnres":
        return Phase3Config(**base, use_block_attnres=True)
    if arm == "latent_feedback":
        return Phase3Config(**base, use_latent_feedback=True)
    if arm == "feedback_attnres":
        return Phase3Config(**base, use_block_attnres=True, use_latent_feedback=True)
    raise ValueError(f"Unknown arm: {arm}")


@torch.no_grad()
def eval_sequential_subset(
    model: Phase3LM,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    device: torch.device,
    n_seqs: int = 128,
) -> dict[str, float]:
    """Verify exact 1x-decode sequential recurrent Latent Feedback vs 2-pass / 3-pass prefill on 128 seqs (32,768 tok)."""
    model.eval()
    seq_len = model.cfg.seq_len
    xs = [val_arr[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)]
    ys = [val_arr[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_seqs)]
    x_np = np.stack(xs).astype(np.int64)
    y_np = np.stack(ys).astype(np.int64)
    tot_bytes = int(token_bytes[y_np].sum())
    tot_toks = int(y_np.size)

    def score(fn):
        tot_nats = 0.0
        bs = 64
        for s in range(0, n_seqs, bs):
            xb = torch.from_numpy(x_np[s : s + bs]).to(device)
            yb = torch.from_numpy(y_np[s : s + bs]).to(device)
            logits = fn(xb)
            tot_nats += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum").item())
        nats = tot_nats / tot_toks
        return {"ppl": round(math.exp(min(20.0, nats)), 3), "bpb": round(tot_nats / (tot_bytes * math.log(2.0)), 5)}

    out = {
        "n_tokens": tot_toks,
        "pass1_no_fb": score(lambda xb: model(xb, feedback_passes=1)),
        "pass2_parallel": score(lambda xb: model(xb, feedback_passes=2)),
        "pass3_parallel": score(lambda xb: model(xb, feedback_passes=3)),
        "exact_seq_decode": score(lambda xb: model.forward_latent_feedback_sequential(xb)),
    }
    return out


def run_single(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.run_name}.json"
    if out_file.exists() and not args.overwrite:
        print(f"[Skip existing] {args.run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(args.data_dir)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)

    train_pool_len = len(train_arr) if args.unique_tokens <= 0 else min(len(train_arr), args.unique_tokens)

    cfg = build_arm_config(
        arm=args.arm,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        mlp_hidden=args.mlp_hidden,
        seq_len=args.seq_len,
        feedback_drop_prob=args.fb_drop_prob,
        feedback_norm_match=args.fb_norm_match,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3LM(cfg).to(device)
    init_model_name_seeded(model, args.seed)
    verify_strict_causality(model, device, label=args.run_name)

    n_params = model.param_count()
    n_non_emb = model.non_emb_param_count()
    macs = compute_exact_macs_per_token(cfg)

    opt = make_hybrid_muon(model, lr=args.lr, lr_muon=args.lr_muon, wd=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]

    data_rng = np.random.default_rng(args.seed + 100)
    fb_rng = np.random.default_rng(args.seed + 7777)

    warmup = max(50, int(0.05 * args.steps))
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
    unique_tpp_total = train_pool_len / max(1, n_params)
    unique_tpp_non_emb = train_pool_len / max(1, n_non_emb)
    epochs_equiv = total_toks / max(1, train_pool_len)

    print(
        f"\n[Run: {args.run_name}] arm={args.arm} seed={args.seed} | params={n_params/1e6:.3f}M (non_emb={n_non_emb/1e6:.3f}M) "
        f"| steps={args.steps} ({total_toks/1e6:.2f}M tok, pool={train_pool_len/1e6:.2f}M, eq_epochs={epochs_equiv:.2f}, U/N_ne={unique_tpp_non_emb:.1f}) "
        f"| train_MACs/tok={macs['train_macs_per_tok']/1e6:.2f}M",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    running_loss = 0.0
    fb_active_count = 0
    fb_total_count = 0
    history = []
    model.train()

    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_batch(train_arr, train_pool_len, args.batch_size, args.seq_len, data_rng, device)
            if cfg.use_latent_feedback:
                do_fb = bool(fb_rng.random() >= cfg.feedback_drop_prob)
                fb_active_count += int(do_fb)
                fb_total_count += 1
                logits = model(x, feedback_active=do_fb)
            else:
                logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            mb = 0 if step == args.steps else 24
            fkw = {"feedback_passes": 2} if cfg.use_latent_feedback else None
            ev = eval_val_full(model, val_arr, token_bytes, args.seq_len, args.batch_size, device, max_batches=mb, forward_kwargs=fkw)
            dt = time.perf_counter() - t_start
            toks = step * args.batch_size * args.grad_accum * args.seq_len
            tps = toks / max(1e-6, dt)
            avg_tr = running_loss / max(1, (step - (history[-1]["step"] if history else 0)))
            running_loss = 0.0
            rec = {
                "step": step,
                "tokens": toks,
                "train_loss": round(avg_tr, 4),
                "val_loss": ev["val_loss"],
                "val_ppl": ev["val_ppl"],
                "val_bpb": ev["val_bpb"],
                "sec": round(dt, 1),
                "tok_s": round(tps, 0),
            }
            history.append(rec)
            print(
                f"  step {step:4d}/{args.steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| val_ppl={ev['val_ppl']:6.3f} (bpb={ev['val_bpb']:.5f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_sec = time.perf_counter() - t_start
    peak_vram = get_peak_vram_mib(device)
    assert peak_vram < 3200.0, f"VRAM guardrail breached: {peak_vram} MiB >= 3200 MiB!"

    # Save checkpoint if requested
    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    # Full 282,624-token evaluation: FP32 + W4A8 + RS1-CQ4 + E8-4bit
    eval_fkw = {"feedback_passes": 2} if cfg.use_latent_feedback else None
    ptq_modes = ("none",) if args.skip_ptq else ("none", "w4a8", "rs1_cq4", "e8_4bit")
    ptq = evaluate_all_ptq(
        model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=args.batch_size,
        device=device, modes=ptq_modes, forward_kwargs=eval_fkw,
    )

    # Extra Latent Feedback multi-pass & exact sequential decode check
    fb_eval = {}
    if cfg.use_latent_feedback:
        ev_p1 = eval_val_full(model, val_arr, token_bytes, args.seq_len, args.batch_size, device, forward_kwargs={"feedback_passes": 1})
        ev_p3 = eval_val_full(model, val_arr, token_bytes, args.seq_len, args.batch_size, device, forward_kwargs={"feedback_passes": 3})
        fb_eval = {
            "empirical_fb_rate": round(fb_active_count / max(1, fb_total_count), 4),
            "full_pass1_no_fb": ev_p1,
            "full_pass2_train_matched": ptq["none"],
            "full_pass3_two_rounds": ev_p3,
        }
        if not args.skip_seq_check:
            fb_eval["subset_seq_verify"] = eval_sequential_subset(model, val_arr, token_bytes, device, n_seqs=128)

    # Architecture-specific diagnostics (learned lambdas / Block AttnRes query norms)
    arch_diag = {}
    if model.resid_lambdas is not None:
        arch_diag["resid_lambdas"] = [round(float(v), 4) for v in model.resid_lambdas.detach().cpu().tolist()]
        arch_diag["x0_lambdas"] = [round(float(v), 4) for v in model.x0_lambdas.detach().cpu().tolist()]
    if model.attnres_q_mlp is not None:
        arch_diag["attnres_q_attn_norms"] = [round(float(q.detach().norm().item()), 4) for q in model.attnres_q_attn]
        arch_diag["attnres_q_mlp_norms"] = [round(float(q.detach().norm().item()), 4) for q in model.attnres_q_mlp]
        arch_diag["attnres_q_final_norm"] = round(float(model.attnres_q_final.detach().norm().item()), 4)
    if model.fb_proj is not None:
        w = model.fb_proj.weight.detach().float()
        arch_diag["fb_proj_fro_norm"] = round(float(w.norm().item()), 4)
        arch_diag["fb_proj_rms"] = round(float(w.pow(2).mean().sqrt().item()), 5)

    res = {
        "run_name": args.run_name,
        "arm": args.arm,
        "seed": args.seed,
        "config": asdict(cfg),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "active_params_m": round(n_params / 1e6, 4),
        "non_emb_params": n_non_emb,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "total_tokens": total_toks,
        "unique_token_pool": train_pool_len,
        "equiv_epochs": round(epochs_equiv, 3),
        "unique_tpp_total": round(unique_tpp_total, 3),
        "unique_tpp_non_emb": round(unique_tpp_non_emb, 3),
        "macs_per_tok": macs,
        "total_train_gmacs": round(macs["train_macs_per_tok"] * total_toks / 1e9, 2),
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_vram_mib": peak_vram,
        "val_loss": ptq["none"]["val_loss"],
        "val_ppl": ptq["none"]["val_ppl"],
        "val_bpb": ptq["none"]["val_bpb"],
        "val_tokens": ptq["none"]["val_tokens"],
        "val_bytes": ptq["none"]["val_bytes"],
        "ptq": ptq,
        "fb_eval": fb_eval,
        "arch_diag": arch_diag,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE {args.run_name}] FP32={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | {res['train_tok_s']:,.0f} tok/s | VRAM={peak_vram:.0f} MiB"
    )
    if "w4a8" in ptq:
        msg += (
            f" | W4A8={ptq['w4a8']['val_ppl']:.3f} | RS1={ptq['rs1_cq4']['val_ppl']:.3f}"
            f" | E8={ptq['e8_4bit']['val_ppl']:.3f}"
        )
    if fb_eval:
        msg += f" | p1={fb_eval['full_pass1_no_fb']['val_ppl']:.3f} p3={fb_eval['full_pass3_two_rounds']['val_ppl']:.3f}"
    print(msg, flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arm", type=str, required=True, choices=["baseline", "x0_resid", "block_attnres", "latent_feedback", "feedback_attnres"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--fb-drop-prob", type=float, default=0.15)
    p.add_argument("--fb-norm-match", action="store_true")
    p.add_argument("--unique-tokens", type=int, default=0, help="0 = full 40M pool; >0 restricts unique train tokens")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--skip-ptq", action="store_true")
    p.add_argument("--skip-seq-check", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_single(args)


if __name__ == "__main__":
    main()
