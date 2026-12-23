"""Phase 3 — Gate 3B Unified Trainer (Controls, LOOM, AdaLN-Zero, InfiLoop).

Enforces all Gate 3A/3B guardrails:
- Exact Suite 2 / Gate 3A hyperparameters (`wd=0.05, lr=3e-3, lr_muon=0.025, batch=16x2,
  warmup=max(50, int(0.05*steps)), min_ratio=0.1, grad_clip=1.0`)
- Exact name-seeded init parity on all shared Transformer layers (`blocks.0..L-1`, `tok_emb`, `final_norm`)
- Exact data stream parity (`data_rng = np.random.default_rng(seed + 100)`); optional `--micro-split`
  preserves 100% identical 32-sequence batches per step with zero recomputation FLOPs
- Strict GTX 1650 VRAM cap (`set_per_process_memory_fraction(0.78, device=0)` -> < 3200 MiB)
- Full 282,624-token `val.bin` evaluation: FP32 + zero-shot W4A8 / RS1-CQ4 / E8-4bit PTQ
- Per-loop hidden-state RMS norms & per-loop PPL/BPB progression (`r = 1..R`)
- Zero-shot test-time extrapolation (`R_eval` sweep) for looped models
- Post-training KV-cached sequential decode parity check (`max_diff < 1e-4`) + GPU/CPU decode latency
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
from math_for_llms.phase3.models_3b import (
    Phase3BConfig,
    Phase3BLoopLM,
    benchmark_kv_decode_latency,
    compute_exact_macs_per_token_3b,
    init_model_3b_name_seeded,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon_3b(model: Phase3BLoopLM, lr: float, lr_muon: float, wd: float) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # 2D Transformer core linear matrices -> Muon; tok_emb, 1D/0D scalars, and tiny AdaLN -> AdamW.
        if p.ndim == 2 and "tok_emb" not in n and "adaln" not in n and min(p.shape) >= 16:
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


def get_batch_np(arr: np.ndarray, max_len: int, batch_size: int, seq_len: int, rng: np.random.Generator):
    max_start = max_len - seq_len - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return x, y


def build_3b_config(
    arm: str,
    dim: int = 384,
    layers: int = 6,
    loops: int = 1,
    heads: int = 6,
    kv_heads: int = 2,
    mlp_hidden: int = 1024,
    seq_len: int = 256,
    use_adaln: bool = False,
    adaln_dim: int = 32,
    x0_inj_init: float = 0.1,
    infiloop_beta_init: float = 0.55,
    grad_checkpoint: bool = False,
) -> Phase3BConfig:
    base = dict(
        dim=dim,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=dim // heads,
        mlp_hidden=mlp_hidden,
        seq_len=seq_len,
        grad_checkpoint=grad_checkpoint,
    )
    if arm == "dense":
        return Phase3BConfig(**base, loops=1, loop_mode="none", use_adaln=use_adaln, adaln_dim=adaln_dim)
    if arm == "emb_gain":
        return Phase3BConfig(**base, loops=1, loop_mode="none", use_emb_gain=True)
    if arm == "loom":
        return Phase3BConfig(
            **base,
            loops=loops,
            loop_mode="loom",
            use_adaln=use_adaln,
            adaln_dim=adaln_dim,
            x0_inj_init=x0_inj_init,
        )
    if arm in ("infiloop", "infiloop_pure"):
        return Phase3BConfig(
            **base,
            loops=loops,
            loop_mode=arm,
            use_adaln=use_adaln,
            adaln_dim=adaln_dim,
            x0_inj_init=x0_inj_init,
            infiloop_beta_init=infiloop_beta_init,
        )
    raise ValueError(f"Unknown Gate 3B arm: {arm}")


@torch.no_grad()
def verify_trained_causality_and_kv_parity(
    model: Phase3BLoopLM,
    device: torch.device,
    label: str = "",
) -> dict[str, float]:
    """Verify ZERO causal prefix leak and exact parallel == KV-cached sequential decode parity."""
    was_training = model.training
    model.eval()
    T = min(32, model.cfg.seq_len)
    split = T // 2
    g = torch.Generator(device="cpu").manual_seed(20263)
    x1 = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)
    x2 = x1.clone()
    x2[:, split:] = torch.randint(1, model.cfg.vocab_size, (2, T - split), generator=g).to(device)

    y1 = model(x1)
    y2 = model(x2)
    max_leak = float((y1[:, :split, :] - y2[:, :split, :]).abs().max().item())
    max_future = float((y1[:, split:, :] - y2[:, split:, :]).abs().max().item())

    y1_kv = model.forward_kv_sequential(x1)
    max_kv_diff = float((y1 - y1_kv).abs().max().item())

    if was_training:
        model.train()

    assert max_leak < 1e-4, f"CAUSALITY VIOLATION in {label}: max_leak={max_leak}"
    assert max_future > 1e-3, f"Model ignored mutated future tokens in {label}: diff={max_future}"
    assert max_kv_diff < 1e-4, f"KV DECODE MISMATCH in {label}: max_kv_diff={max_kv_diff}"
    return {
        "max_prefix_leak": float(f"{max_leak:.3e}"),
        "future_diff": round(max_future, 4),
        "max_kv_decode_diff": float(f"{max_kv_diff:.3e}"),
    }


@torch.no_grad()
def eval_loop_progression(
    model: Phase3BLoopLM,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    eval_loops: int,
    max_batches: int = 0,
) -> list[dict]:
    """Evaluate per-loop val_ppl, val_bpb, hidden-state RMS, delta RMS, and InfiLoop gamma."""
    was_training = model.training
    model.eval()

    total_avail = (len(val_arr) - 1) // (batch_size * seq_len)
    n_batches = total_avail if max_batches <= 0 else min(max_batches, total_avail)

    tot_nats = [0.0] * eval_loops
    sum_h_rms = [0.0] * eval_loops
    sum_d_rms = [0.0] * eval_loops
    sum_g_mean = [0.0] * eval_loops
    sum_g_std = [0.0] * eval_loops
    tot_tokens = 0
    tot_bytes = 0

    for b in range(n_batches):
        base = b * batch_size * seq_len
        xs, ys = [], []
        for k in range(batch_size):
            s = base + k * seq_len
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + 1 + seq_len])
        x_np = np.stack(xs).astype(np.int64)
        y_np = np.stack(ys).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits_list, diag = model.forward_with_loop_diagnostics(x, eval_loops=eval_loops)
        for r in range(eval_loops):
            loss_sum = F.cross_entropy(logits_list[r].reshape(-1, logits_list[r].shape[-1]), y.reshape(-1), reduction="sum")
            tot_nats[r] += float(loss_sum.item())
            sum_h_rms[r] += diag["per_loop_h_rms"][r]
            if diag["per_loop_delta_rms"]:
                sum_d_rms[r] += diag["per_loop_delta_rms"][r]
            if diag["per_loop_gamma"]:
                sum_g_mean[r] += diag["per_loop_gamma"][r]["mean"]
                sum_g_std[r] += diag["per_loop_gamma"][r]["std"]
        tot_tokens += int(y_np.size)
        tot_bytes += int(token_bytes[y_np].sum())

    if was_training:
        model.train()

    rows = []
    for r in range(eval_loops):
        mean_nats = tot_nats[r] / max(1, tot_tokens)
        row = {
            "loop": r + 1,
            "val_loss": round(mean_nats, 5),
            "val_ppl": round(math.exp(min(20.0, mean_nats)), 3),
            "val_bpb": round(tot_nats[r] / max(1.0, tot_bytes * math.log(2.0)), 5),
            "h_rms": round(sum_h_rms[r] / max(1, n_batches), 4),
            "delta_rms": round(sum_d_rms[r] / max(1, n_batches), 4),
        }
        if model.cfg.loop_mode in ("infiloop", "infiloop_pure"):
            row["gamma_mean"] = round(sum_g_mean[r] / max(1, n_batches), 4)
            row["gamma_std"] = round(sum_g_std[r] / max(1, n_batches), 4)
        rows.append(row)
    return rows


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
    train_pool_len = len(train_arr)

    cfg = build_3b_config(
        arm=args.arm,
        dim=args.dim,
        layers=args.layers,
        loops=args.loops,
        heads=args.heads,
        kv_heads=args.kv_heads,
        mlp_hidden=args.mlp_hidden,
        seq_len=args.seq_len,
        use_adaln=args.use_adaln,
        adaln_dim=args.adaln_dim,
        x0_inj_init=args.x0_inj_init,
        infiloop_beta_init=args.infiloop_beta_init,
        grad_checkpoint=args.grad_checkpoint,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3BLoopLM(cfg).to(device)
    init_model_3b_name_seeded(model, args.seed)
    init_verify = verify_trained_causality_and_kv_parity(model, device, label=f"{args.run_name}:init")

    n_params = model.param_count()
    n_non_emb = model.non_emb_param_count()
    macs = compute_exact_macs_per_token_3b(cfg)
    w4_mib = round((n_params * 4.125 / 8.0) / (1024.0 * 1024.0), 2)

    opt = make_hybrid_muon_3b(model, lr=args.lr, lr_muon=args.lr_muon, wd=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]

    # Exact Gate 3A data RNG stream!
    data_rng = np.random.default_rng(args.seed + 100)

    warmup = max(50, int(0.05 * args.steps))
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
    assert args.batch_size % args.micro_split == 0, "batch_size must be divisible by micro_split"
    micro_bs = args.batch_size // args.micro_split
    total_micro = args.grad_accum * args.micro_split

    print(
        f"\n[Run: {args.run_name}] arm={args.arm} L={cfg.layers} R={cfg.loops} (eff={cfg.layers*cfg.loops}L) "
        f"adaln={cfg.use_adaln} seed={args.seed} | params={n_params/1e6:.3f}M (non_emb={n_non_emb/1e6:.3f}M, W4={w4_mib:.2f}MiB) "
        f"| blk_MACs={macs['blocks_fwd_macs']/1e6:.2f}M tot_MACs={macs['total_fwd_macs']/1e6:.2f}M "
        f"| micro_split={args.micro_split} grad_ckpt={cfg.grad_checkpoint}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    running_loss = 0.0
    history = []
    model.train()

    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x_np, y_np = get_batch_np(train_arr, train_pool_len, args.batch_size, args.seq_len, data_rng)
            for ms in range(args.micro_split):
                s0 = ms * micro_bs
                s1 = s0 + micro_bs
                x = torch.from_numpy(x_np[s0:s1]).to(device, non_blocking=True)
                y = torch.from_numpy(y_np[s0:s1]).to(device, non_blocking=True)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / total_micro
                loss.backward()
                running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            mb = 0 if step == args.steps else 24
            ev = eval_val_full(model, val_arr, token_bytes, args.seq_len, micro_bs, device, max_batches=mb)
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

    # Post-training causality & KV-decode parity check (guaranteed NON-ZERO learned weights!)
    post_verify = verify_trained_causality_and_kv_parity(model, device, label=f"{args.run_name}:trained")

    # Save checkpoint if requested
    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    # Full 282,624-token evaluation: FP32 + W4A8 + RS1-CQ4 + E8-4bit
    ptq_modes = ("none",) if args.skip_ptq else ("none", "w4a8", "rs1_cq4", "e8_4bit")
    ptq = evaluate_all_ptq(
        model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=micro_bs,
        device=device, modes=ptq_modes,
    )

    # Per-loop progression + test-time R_eval extrapolation for looped models
    loop_prog = []
    if cfg.loop_mode in ("loom", "infiloop", "infiloop_pure"):
        max_r_eval = args.eval_max_loops if args.eval_max_loops > 0 else max(cfg.loops, 8)
        loop_prog = eval_loop_progression(
            model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=micro_bs,
            device=device, eval_loops=max_r_eval, max_batches=0,
        )

    # Real single-token KV-cached decode latency benchmark (GPU + optional CPU on seed 42)
    decode_lat_gpu = benchmark_kv_decode_latency(model, device, seq_len=64, warmup_toks=8)
    decode_lat_cpu = None
    if args.bench_cpu_decode:
        model_cpu = Phase3BLoopLM(cfg).to(torch.device("cpu"))
        model_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        decode_lat_cpu = benchmark_kv_decode_latency(model_cpu, torch.device("cpu"), seq_len=32, warmup_toks=4)
        del model_cpu

    res = {
        "run_name": args.run_name,
        "arm": args.arm,
        "seed": args.seed,
        "config": asdict(cfg),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "active_params_m": round(n_params / 1e6, 4),
        "non_emb_params": n_non_emb,
        "w4_weight_mib": w4_mib,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "micro_split": args.micro_split,
        "total_tokens": total_toks,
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
        "loop_progression": loop_prog,
        "arch_diag": model.arch_diagnostics(),
        "verify_init": init_verify,
        "verify_trained": post_verify,
        "decode_lat_gpu": decode_lat_gpu,
        "decode_lat_cpu": decode_lat_cpu,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE {args.run_name}] FP32={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | {res['train_tok_s']:,.0f} tok/s | VRAM={peak_vram:.0f} MiB | kv_diff={post_verify['max_kv_decode_diff']:.2e}"
    )
    if "w4a8" in ptq:
        msg += (
            f" | W4A8={ptq['w4a8']['val_ppl']:.3f} | RS1={ptq['rs1_cq4']['val_ppl']:.3f}"
            f" | E8={ptq['e8_4bit']['val_ppl']:.3f}"
        )
    print(msg, flush=True)
    if loop_prog:
        p_str = " ".join(f"R{r['loop']}={r['val_ppl']:.2f}(rms={r['h_rms']:.2f})" for r in loop_prog)
        print(f"    [Loop prog] {p_str}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arm", type=str, required=True, choices=["dense", "emb_gain", "loom", "infiloop", "infiloop_pure"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--micro-split", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--loops", type=int, default=1)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--use-adaln", action="store_true")
    p.add_argument("--adaln-dim", type=int, default=32)
    p.add_argument("--x0-inj-init", type=float, default=0.1)
    p.add_argument("--infiloop-beta-init", type=float, default=0.55)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--eval-max-loops", type=int, default=0)
    p.add_argument("--bench-cpu-decode", action="store_true")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--skip-ptq", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_single(args)


if __name__ == "__main__":
    main()
