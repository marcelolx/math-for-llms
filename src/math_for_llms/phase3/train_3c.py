"""Phase 3 — Gate 3C WikiText-103 Unified Trainer & Full TTT-On/Off + PTQ Evaluator.

Guarantees:
  - Exact Suite 2 / Gate 3A/3B+ training recipe (`HybridMuon lr_m=0.025, lr=3e-3, wd=0.05, bs=16 x ga=2 = 8192 tok/step`)
  - Exact data RNG parity (`np.random.default_rng(seed + 100)`); `micro_split` slices the exact same `(16, 256)` batch
  - Bit-identical name-seeded init parity on all shared tensors vs Gate 3A (`0` mismatches verified on every run)
  - Strict GTX 1650 VRAM cap (< 3200 MiB via `set_per_process_memory_fraction(0.78, device=0)`)
  - Post-training `T=256` causality (`0.00` leak across mid-chunk & boundary splits), chunked-streaming parity (`<1e-4`),
    and exact `N=2` Picard vs `N=inf` sequential TTT-MLP gap (logit rel-L2 AND 8,192-tok val PPL diff!)
  - Full 282,624-token `val.bin` evaluation across FP32, W4A8, RS1-CQ4, E8-4bit
  - Mandatory `TTT-On − TTT-Off` full `val.bin` evaluation (both FP32 and W4A8!) on every ParaTTT checkpoint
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
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM, init_model_name_seeded
from math_for_llms.phase3.models_3c import (
    Phase3CConfig,
    Phase3CLM,
    compute_exact_macs_and_state_3c,
    init_model_3c_name_seeded,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon_3c(model: Phase3CLM, lr: float, lr_muon: float, wd: float) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # 2D Transformer projection matrices (q/k/v/o + SwiGLU) -> Muon;
        # tok_emb, 1D/3D params (W1_0, W2_0, norms, direct_ag), and scalar/headwise gates/ctrl -> AdamW.
        is_special = (
            ("tok_emb" in n)
            or ("direct_ag" in n)
            or ("W1_0" in n)
            or ("W2_0" in n)
            or ("lr_proj" in n)
            or ("decay_proj" in n)
            or ("g_proj" in n)
        )
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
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


@torch.no_grad()
def verify_init_parity_vs_3a(model: Phase3CLM, seed: int) -> dict[str, int]:
    """Verify 0 mismatches on all shared tensors against Gate 3A `Phase3LM` on CPU."""
    m3a = Phase3LM(
        Phase3Config(
            vocab_size=model.cfg.vocab_size,
            seq_len=model.cfg.seq_len,
            dim=model.cfg.dim,
            layers=model.cfg.layers,
            heads=model.cfg.heads,
            kv_heads=model.cfg.kv_heads,
            head_dim=model.cfg.head_dim,
            mlp_hidden=model.cfg.mlp_hidden,
            rope_theta=model.cfg.rope_theta,
        )
    )
    init_model_name_seeded(m3a, seed)
    sd3a = m3a.state_dict()
    sd3c = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    shared = [k for k in sd3a if k in sd3c]
    mismatches = [k for k in shared if not torch.equal(sd3a[k], sd3c[k])]
    assert len(mismatches) == 0, f"INIT PARITY FAILED: {mismatches}"
    return {"shared_tensors": len(shared), "mismatches": 0}


@torch.no_grad()
def verify_trained_causality_and_parity(
    model: Phase3CLM,
    val_arr: np.memmap,
    device: torch.device,
    label: str,
) -> dict:
    """Verify full T=256 causality (mid-chunk + boundary splits), chunk-stream parity, and exact sequential gap."""
    was_training = model.training
    model.eval()
    T = model.cfg.seq_len
    C = model.cfg.ttt_chunk_size
    splits = sorted(set([1, 7, C, 2 * C, T // 2, T - 15]))
    splits = [s for s in splits if 0 < s < T]

    g = torch.Generator(device="cpu").manual_seed(20263)
    x1 = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)
    y1 = model(x1)

    max_leak = 0.0
    min_future = float("inf")
    for sp in splits:
        x2 = x1.clone()
        x2[:, sp:] = torch.randint(1, model.cfg.vocab_size, (2, T - sp), generator=g).to(device)
        y2 = model(x2)
        leak = float((y1[:, :sp, :] - y2[:, :sp, :]).abs().max().item())
        fut = float((y1[:, sp:, :] - y2[:, sp:, :]).abs().max().item())
        max_leak = max(max_leak, leak)
        min_future = min(min_future, fut)

    assert max_leak < 1e-4, f"CAUSALITY LEAK in {label}: {max_leak}"
    assert min_future > 1e-3, f"Model ignored mutated future tokens in {label}: {min_future}"

    y_chunk = model.forward_stream_chunked_parattt(x1)
    chunk_diff = float((y1 - y_chunk).abs().max().item())
    assert chunk_diff < 1e-4, f"CHUNK STREAM PARITY FAILED in {label}: {chunk_diff}"

    y_seq = model.forward_stream_sequential(x1)
    seq_max_diff = float((y1 - y_seq).abs().max().item())
    seq_rel_l2_pct = float((y1 - y_seq).float().norm().item() / max(1e-12, y_seq.float().norm().item())) * 100.0

    # Also measure exact sequential vs N=2 chunked val PPL on 32 validation sequences (8,192 tok)
    n_seqs = 32
    xs = np.stack([val_arr[i * T : (i + 1) * T] for i in range(n_seqs)]).astype(np.int64)
    ys = np.stack([val_arr[i * T + 1 : (i + 1) * T + 1] for i in range(n_seqs)]).astype(np.int64)
    x_sub = torch.from_numpy(xs).to(device)
    y_sub = torch.from_numpy(ys).to(device)
    logits_par = model(x_sub)
    logits_seq = model.forward_stream_sequential(x_sub)
    nll_par = float(F.cross_entropy(logits_par.reshape(-1, logits_par.shape[-1]), y_sub.reshape(-1)).item())
    nll_seq = float(F.cross_entropy(logits_seq.reshape(-1, logits_seq.shape[-1]), y_sub.reshape(-1)).item())
    ppl_par = math.exp(min(20.0, nll_par))
    ppl_seq = math.exp(min(20.0, nll_seq))

    if was_training:
        model.train()

    return {
        "T": T,
        "splits": splits,
        "max_prefix_leak": float(f"{max_leak:.3e}"),
        "min_future_diff": round(min_future, 4),
        "chunk_stream_max_diff": float(f"{chunk_diff:.3e}"),
        "exact_seq_max_diff": float(f"{seq_max_diff:.3e}"),
        "exact_seq_rel_l2_pct": round(seq_rel_l2_pct, 4),
        "val_subset_8k_par_ppl": round(ppl_par, 4),
        "val_subset_8k_seq_ppl": round(ppl_seq, 4),
        "val_subset_8k_seq_minus_par_ppl": round(ppl_seq - ppl_par, 4),
    }


@torch.no_grad()
def collect_ttt_diagnostics(model: Phase3CLM, val_arr: np.memmap, device: torch.device) -> dict:
    """Measure per-layer learned eta_t, alpha_t, and fast-weight state norms on 16 val sequences."""
    model.eval()
    has_ttt = any(blk.ttt is not None for blk in model.blocks)
    if not has_ttt:
        return {}
    T = model.cfg.seq_len
    xs = np.stack([val_arr[i * T : (i + 1) * T] for i in range(16)]).astype(np.int64)
    x = torch.from_numpy(xs).to(device)
    qctx = model.quant_ctx("none")
    h = F.embedding(x, model.tok_emb.weight)
    cos, sin = model._get_rope(T, device)

    layer_stats = {}
    for l, blk in enumerate(model.blocks):
        h_n1 = blk.norm1(h)
        if blk.direct_ag is not None:
            h_n1 = h_n1 * (1.0 + blk.direct_ag[1].view(1, 1, -1)) + blk.direct_ag[0].view(1, 1, -1)
        if blk.ttt is not None:
            q, k, v, eta, log_alpha, gate = blk.ttt._project_inputs(h_n1, qctx, ttt_off=False)
            alpha = torch.exp(log_alpha)
            _, st = blk.ttt(h_n1, quant_ctx=qctx, ttt_off=False)
            s1_rel = float(st["S1"].norm().item() / max(1e-12, blk.ttt.W1_0.norm().item() * math.sqrt(x.shape[0])))
            s2_rel = float(st["S2"].norm().item() / max(1e-12, blk.ttt.W2_0.norm().item() * math.sqrt(x.shape[0])))
            layer_stats[f"L{l}"] = {
                "eta_mean": round(float(eta.mean().item()), 5),
                "eta_std": round(float(eta.std().item()), 5),
                "eta_max": round(float(eta.max().item()), 5),
                "alpha_mean": round(float(alpha.mean().item()), 5),
                "alpha_min": round(float(alpha.min().item()), 5),
                "gate_mean": round(float(gate.mean().item()), 4),
                "S1_to_W1_ratio": round(s1_rel, 4),
                "S2_to_W2_ratio": round(s2_rel, 4),
            }
        h = blk(h, cos, sin, qctx, ttt_off=False)
    return layer_stats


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

    cfg = Phase3CConfig(
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.dim // args.heads,
        mlp_hidden=args.mlp_hidden,
        seq_len=args.seq_len,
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
        use_direct_ag=args.use_direct_ag,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3CLM(cfg).to(device)
    init_model_3c_name_seeded(model, args.seed)
    init_parity = verify_init_parity_vs_3a(model, args.seed)

    n_params = model.param_count()
    n_non_emb = model.non_emb_param_count()
    macs = compute_exact_macs_and_state_3c(cfg)

    opt = make_hybrid_muon_3c(model, lr=args.lr, lr_muon=args.lr_muon, wd=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    data_rng = np.random.default_rng(args.seed + 100)

    assert args.batch_size % args.micro_split == 0
    mbs = args.batch_size // args.micro_split
    total_micros = args.grad_accum * args.micro_split
    warmup = max(50, int(0.05 * args.steps))
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
    train_pool_len = len(train_arr)

    print(
        f"\n[Run: {args.run_name}] arch={args.arch} ag={args.use_direct_ag} seed={args.seed} "
        f"| params={n_params/1e6:.3f}M (ne={n_non_emb/1e6:.3f}M, init_shared={init_parity['shared_tensors']}) "
        f"| steps={args.steps} ({total_toks/1e6:.2f}M tok) | trMAC={macs['train_macs_per_tok']/1e6:.2f}M | ms={args.micro_split}",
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
            x_full, y_full = get_batch_np(train_arr, train_pool_len, args.batch_size, args.seq_len, data_rng)
            for ms_i in range(args.micro_split):
                s0 = ms_i * mbs
                s1 = s0 + mbs
                x = torch.from_numpy(x_full[s0:s1]).to(device, non_blocking=True)
                y = torch.from_numpy(y_full[s0:s1]).to(device, non_blocking=True)
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / total_micros
                loss.backward()
                running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            mb = 0 if step == args.steps else 24
            ev = eval_val_full(model, val_arr, token_bytes, args.seq_len, mbs, device, max_batches=mb)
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

    # Save checkpoint
    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    # Post-training causality, chunked-streaming parity, and exact sequential TTT-MLP gap at full T=256
    verify_post = verify_trained_causality_and_parity(model, val_arr, device, label=args.run_name)

    # Full 282,624-token evaluation: FP32 + W4A8 + RS1-CQ4 + E8-4bit
    eval_bs = min(16, mbs if args.arch.startswith("parattt") or "parattt" in args.arch else 16)
    ptq = evaluate_all_ptq(
        model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
        device=device, modes=("none", "w4a8", "rs1_cq4", "e8_4bit"),
    )

    # Mandatory TTT-On vs TTT-Off evaluation on the EXACT SAME checkpoint (both FP32 and W4A8!)
    has_ttt = any(blk.ttt is not None for blk in model.blocks)
    ttt_ablation = {}
    ttt_diag = {}
    if has_ttt:
        ev_off_fp32 = eval_val_full(
            model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
            device=device, quant_override="none", forward_kwargs={"ttt_off": True},
        )
        ev_off_w4a8 = eval_val_full(
            model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
            device=device, quant_override="w4a8", forward_kwargs={"ttt_off": True},
        )
        ttt_ablation = {
            "ttt_on_fp32": ptq["none"],
            "ttt_off_fp32": ev_off_fp32,
            "delta_on_minus_off_fp32_ppl": round(ptq["none"]["val_ppl"] - ev_off_fp32["val_ppl"], 3),
            "delta_on_minus_off_fp32_bpb": round(ptq["none"]["val_bpb"] - ev_off_fp32["val_bpb"], 5),
            "ttt_on_w4a8": ptq["w4a8"],
            "ttt_off_w4a8": ev_off_w4a8,
            "delta_on_minus_off_w4a8_ppl": round(ptq["w4a8"]["val_ppl"] - ev_off_w4a8["val_ppl"], 3),
            "delta_on_minus_off_w4a8_bpb": round(ptq["w4a8"]["val_bpb"] - ev_off_w4a8["val_bpb"], 5),
        }
        ttt_diag = collect_ttt_diagnostics(model, val_arr, device)

    res = {
        "run_name": args.run_name,
        "arch": args.arch,
        "seed": args.seed,
        "config": asdict(cfg),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "active_params_m": round(n_params / 1e6, 4),
        "non_emb_params": n_non_emb,
        "w4_weight_mib": round(n_params * 4.125 / 8.0 / (1024.0 * 1024.0), 3),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "micro_split": args.micro_split,
        "total_tokens": total_toks,
        "macs_and_state": macs,
        "total_train_gmacs": round(macs["train_macs_per_tok"] * total_toks / 1e9, 2),
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_vram_mib": peak_vram,
        "init_parity": init_parity,
        "verify_post_train": verify_post,
        "val_loss": ptq["none"]["val_loss"],
        "val_ppl": ptq["none"]["val_ppl"],
        "val_bpb": ptq["none"]["val_bpb"],
        "val_tokens": ptq["none"]["val_tokens"],
        "val_bytes": ptq["none"]["val_bytes"],
        "ptq": ptq,
        "w4a8_minus_fp32_ppl": round(ptq["w4a8"]["val_ppl"] - ptq["none"]["val_ppl"], 3),
        "ttt_ablation": ttt_ablation,
        "ttt_diag": ttt_diag,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE {args.run_name}] FP32={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | W4A8={ptq['w4a8']['val_ppl']:.3f} RS1={ptq['rs1_cq4']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
        f" | {res['train_tok_s']:,.0f} tok/s | VRAM={peak_vram:.0f} MiB"
    )
    if ttt_ablation:
        msg += (
            f" | TTT-Off={ttt_ablation['ttt_off_fp32']['val_ppl']:.3f}"
            f" (ΔFP32={ttt_ablation['delta_on_minus_off_fp32_ppl']:+.3f},"
            f" ΔW4A8={ttt_ablation['delta_on_minus_off_w4a8_ppl']:+.3f})"
        )
    print(msg, flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=["dense", "hybrid_swa_nope", "parattt_pure", "hybrid_parattt_nope", "hybrid_parattt_nope_swa"],
    )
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
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--swa-window", type=int, default=64)
    p.add_argument("--ttt-heads", type=int, default=4)
    p.add_argument("--ttt-head-dim", type=int, default=64)
    p.add_argument("--ttt-mlp-dim", type=int, default=64)
    p.add_argument("--ttt-chunk-size", type=int, default=64)
    p.add_argument("--ttt-picard-iters", type=int, default=2)
    p.add_argument("--ttt-picard-damping", type=float, default=0.8)
    p.add_argument("--ttt-eta-max", type=float, default=0.5)
    p.add_argument("--ttt-output-gate", type=str, default="headwise", choices=["headwise", "elementwise"])
    p.add_argument("--use-direct-ag", action="store_true")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_single(args)


if __name__ == "__main__":
    main()
