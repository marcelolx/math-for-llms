"""Phase 3 — Gate 3D Unified Trainer & Edge Evaluator (DeepSeek Engram + HashTrace).

Enforces every Phase 3 + Gate 3D scientific guardrail:
  - Same-hardware M4 Pro MPS execution (zero CUDA-vs-MPS confounds)
  - Bit-identical name-seeded init parity on shared backbone tensors vs Phase3LM / Phase3BPlusLM
  - Exact data RNG stream `np.random.default_rng(seed + 100)` identical to Gate 3A / 3B / 3B+
  - Optimizer routing: 2D backbone matrices -> HybridMuon (lr=0.025, wd=0.05); tok_emb + 1D +
    direct_ag -> AdamW (lr=3e-3, wd=0.05); Engram embedding tables -> AdamW (lr=engram_lr,
    wd=engram_wd); Engram projections W_k/W_v -> configurable (`--engram-proj-opt adamw|muon`)
  - Post-training verification at FULL T=256:
      * 0.00 causal prefix leak across splits {1, 3, 17, 128, 255}
      * < 1e-4 streaming KV + N-gram ring-buffer + conv-state decode parity (on-device AND CPU offload)
  - Full 282,624-token val.bin evaluation:
      * FP32 (`none`), `w4a8_ram8` (W4A8 backbone + INT8 Engram RAM), `w4a8_all` (W4A8 backbone +
        INT4 Engram RAM), `rs1_cq4`, `e8_4bit`
      * Mandatory `Engram-On - Engram-Off` ablation on every Engram checkpoint
      * Per-token val NLL export (compact float32 .npy) for unbiased bucket/N-gram analysis
  - Decode latency & throughput at B=1 and B=32 (MPS on-device, real CPU host-RAM offload, full CPU)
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
    sync_device,
)
from math_for_llms.phase3.models_3d import (
    Phase3DConfig,
    Phase3DLM,
    benchmark_decode_3d,
    compute_exact_accounting_3d,
    init_model_3d_name_seeded,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon_3d(
    model: Phase3DLM,
    lr: float = 3e-3,
    lr_muon: float = 0.025,
    wd: float = 0.05,
    engram_lr: float = 3e-3,
    engram_wd: float = 0.0,
    engram_proj_opt: str = "adamw",
) -> HybridMuon:
    """Route backbone 2D -> Muon, tok_emb/1D/direct_ag -> AdamW(wd), Engram tables -> AdamW(engram_wd)."""
    muon_p: list[torch.nn.Parameter] = []
    adamw_base_p: list[torch.nn.Parameter] = []
    adamw_engram_tab_p: list[torch.nn.Parameter] = []
    adamw_engram_proj_p: list[torch.nn.Parameter] = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n:
            if ".tables." in n:
                adamw_engram_tab_p.append(p)
            elif engram_proj_opt == "muon" and p.ndim == 2 and min(p.shape) >= 16:
                muon_p.append(p)
            else:
                adamw_engram_proj_p.append(p)
        else:
            is_special = ("tok_emb" in n) or ("direct_ag" in n)
            if p.ndim == 2 and not is_special and min(p.shape) >= 16:
                muon_p.append(p)
            else:
                adamw_base_p.append(p)

    opt = HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_base_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode="muon",
    )
    if adamw_engram_tab_p:
        opt.add_param_group({
            "params": adamw_engram_tab_p,
            "is_muon": False,
            "lr": engram_lr,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": engram_wd,
        })
    if adamw_engram_proj_p:
        opt.add_param_group({
            "params": adamw_engram_proj_p,
            "is_muon": False,
            "lr": lr,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": wd,
        })
    return opt


def get_batch_np(arr: np.ndarray, max_len: int, batch_size: int, seq_len: int, rng: np.random.Generator):
    max_start = max_len - seq_len - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return x, y


@torch.no_grad()
def verify_causality_and_decode_parity_3d(
    model: Phase3DLM,
    device: torch.device,
    label: str = "",
    seq_len: int | None = None,
    check_cpu_offload: bool = True,
) -> dict[str, float]:
    """Verify 0.00 causal prefix leak at full T=256 across multiple splits AND <1e-4 streaming decode parity."""
    was_training = model.training
    model.eval()
    T = model.cfg.seq_len if seq_len is None else min(seq_len, model.cfg.seq_len)
    splits = [s for s in (1, 3, 17, T // 2, T - 1) if 0 < s < T]

    g = torch.Generator(device="cpu").manual_seed(202634)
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

    y1_kv = model.forward_kv_sequential(x1, cpu_offload_tables=False)
    max_kv_diff = float((y1 - y1_kv).abs().max().item())

    max_offload_diff = 0.0
    if check_cpu_offload and model.cfg.use_engram:
        y1_off = model.forward_kv_sequential(x1, cpu_offload_tables=True)
        max_offload_diff = float((y1 - y1_off).abs().max().item())

    if was_training:
        model.train()

    assert max_leak == 0.0 or max_leak < 1e-6, f"CAUSALITY VIOLATION in {label}: max_leak={max_leak}"
    assert min_future > 1e-3, f"Model ignored mutated future tokens in {label}: min_future={min_future}"
    assert max_kv_diff < 1e-4, f"STREAMING DECODE MISMATCH in {label}: max_kv_diff={max_kv_diff}"
    if check_cpu_offload and model.cfg.use_engram:
        assert max_offload_diff < 1e-4, f"CPU OFFLOAD DECODE MISMATCH in {label}: {max_offload_diff}"

    return {
        "seq_len": T,
        "splits_checked": len(splits),
        "max_prefix_leak": float(f"{max_leak:.3e}"),
        "min_future_diff": round(min_future, 4),
        "max_kv_decode_diff": float(f"{max_kv_diff:.3e}"),
        "max_cpu_offload_decode_diff": float(f"{max_offload_diff:.3e}"),
    }


@torch.no_grad()
def eval_val_per_token_nll(
    model: Phase3DLM,
    val_arr: np.memmap,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    engram_enabled: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute exact per-token NLL (282,624 tokens) and mean Engram gate stats on full val.bin."""
    was_training = model.training
    model.eval()
    n_batches = (len(val_arr) - 1) // (batch_size * seq_len)
    chunks: list[np.ndarray] = []
    gate_sums: dict[int, float] = {}
    gate_sq_sums: dict[int, float] = {}
    tot_toks = 0

    want_gates = model.cfg.use_engram and engram_enabled
    for b in range(n_batches):
        base = b * batch_size * seq_len
        x_np = np.stack([val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]).astype(np.int64)
        y_np = np.stack([val_arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        if want_gates:
            logits, gates = model(x, engram_enabled=True, return_gates=True)
            for l_idx, g in gates.items():
                gf = g.float()
                gate_sums[l_idx] = gate_sums.get(l_idx, 0.0) + float(gf.sum().item())
                gate_sq_sums[l_idx] = gate_sq_sums.get(l_idx, 0.0) + float(gf.pow(2).sum().item())
        else:
            logits = model(x, engram_enabled=engram_enabled)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        chunks.append(nll.cpu().numpy().astype(np.float32))
        tot_toks += int(y.numel())

    if was_training:
        model.train()

    gate_stats = {}
    for l_idx, s_val in sorted(gate_sums.items()):
        mu = s_val / max(1, tot_toks)
        var = max(0.0, gate_sq_sums[l_idx] / max(1, tot_toks) - mu * mu)
        gate_stats[f"L{l_idx}_gate_mean"] = round(mu, 4)
        gate_stats[f"L{l_idx}_gate_std"] = round(math.sqrt(var), 4)
    return np.concatenate(chunks), gate_stats


def build_cfg_from_args(args: argparse.Namespace) -> Phase3DConfig:
    eng_layers = tuple(int(v) for v in args.engram_layers.split(",") if v.strip()) if args.use_engram else ()
    eng_orders = tuple(int(v) for v in args.engram_orders.split(",") if v.strip()) if args.use_engram else ()
    return Phase3DConfig(
        vocab_size=8192,
        seq_len=args.seq_len,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.dim // args.heads,
        mlp_hidden=args.mlp_hidden,
        use_direct_ag=args.use_direct_ag,
        use_engram=args.use_engram,
        engram_layers=eng_layers,
        engram_orders=eng_orders,
        engram_heads=args.engram_heads,
        engram_num_rows=args.engram_num_rows,
        engram_table_dim=args.engram_table_dim,
        engram_conv_kernel=args.engram_conv_kernel,
        engram_zero_init_scale=(not args.no_zero_init_scale),
    )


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

    cfg = build_cfg_from_args(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3DLM(cfg).to(device)
    init_model_3d_name_seeded(model, args.seed)
    verify_init = verify_causality_and_decode_parity_3d(
        model, device, label=f"{args.run_name}:init", seq_len=min(64, cfg.seq_len), check_cpu_offload=False
    )

    n_total = model.param_count()
    n_active = model.active_param_count()
    n_non_emb_active = model.non_emb_active_param_count()
    n_eng_tab = model.engram_table_param_count()
    n_eng_proj = model.engram_proj_param_count()
    acct = compute_exact_accounting_3d(cfg)

    opt = make_hybrid_muon_3d(
        model,
        lr=args.lr,
        lr_muon=args.lr_muon,
        wd=args.wd,
        engram_lr=args.engram_lr,
        engram_wd=args.engram_wd,
        engram_proj_opt=args.engram_proj_opt,
    )
    base_lrs = [g["lr"] for g in opt.param_groups]
    data_rng = np.random.default_rng(args.seed + 100)

    warmup = max(50, int(0.05 * args.steps))
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
    epochs_equiv = total_toks / max(1, train_pool_len)

    print(
        f"\n[Run: {args.run_name}] dev={device} seed={args.seed} "
        f"| active={n_active/1e6:.3f}M (eng_proj={n_eng_proj/1e3:.1f}k) ext_tab={n_eng_tab/1e6:.3f}M "
        f"(INT8={acct['engram_table_mib_int8']:.2f}MiB INT4={acct['engram_table_mib_int4']:.2f}MiB) "
        f"| steps={args.steps} ({total_toks/1e6:.2f}M tok, eq_ep={epochs_equiv:.2f}) "
        f"| fwd_MACs={acct['total_fwd_macs']/1e6:.2f}M (+{acct['engram_mac_overhead_pct']:.2f}%)",
        flush=True,
    )

    sync_device(device)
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
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            mb = 0 if step == args.steps else 24
            ev = eval_val_full(model, val_arr, token_bytes, args.seq_len, args.batch_size, device, max_batches=mb)
            sync_device(device)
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

    sync_device(device)
    total_sec = time.perf_counter() - t_start
    peak_vram = get_peak_vram_mib(device)

    # Post-training full T=256 causality & streaming decode parity (including CPU host-RAM offload!)
    verify_trained = verify_causality_and_decode_parity_3d(
        model, device, label=f"{args.run_name}:trained", seq_len=cfg.seq_len, check_cpu_offload=True
    )

    # Full 282,624-token PTQ evaluation
    if args.skip_ptq:
        ptq_modes: tuple[str, ...] = ("none",)
    elif cfg.use_engram:
        ptq_modes = ("none", "w4a8_ram8", "w4a8_all", "rs1_cq4", "e8_4bit")
    else:
        ptq_modes = ("none", "w4a8", "rs1_cq4", "e8_4bit")

    ptq = evaluate_all_ptq(
        model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=args.batch_size,
        device=device, modes=ptq_modes,
    )
    # Alias w4a8 -> w4a8_ram8 for uniform summary access on Engram arms
    if cfg.use_engram and "w4a8_ram8" in ptq and "w4a8" not in ptq:
        ptq["w4a8"] = ptq["w4a8_ram8"]

    # Mandatory Engram-On vs Engram-Off ablation + per-token NLL export (compact 1.13 MB .npy)
    engram_ablation = {}
    gate_stats = {}
    nll_dir = out_dir / "scratch_nlls"
    if args.save_nlls:
        nll_dir.mkdir(parents=True, exist_ok=True)
        nll_on, gate_stats = eval_val_per_token_nll(model, val_arr, args.seq_len, args.batch_size, device, engram_enabled=True)
        np.save(str(nll_dir / f"{args.run_name}.npy"), nll_on)

    if cfg.use_engram:
        ev_off = eval_val_full(
            model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=args.batch_size,
            device=device, quant_override="none", forward_kwargs={"engram_enabled": False},
        )
        engram_ablation = {
            "engram_on_ppl": ptq["none"]["val_ppl"],
            "engram_on_bpb": ptq["none"]["val_bpb"],
            "engram_off_ppl": ev_off["val_ppl"],
            "engram_off_bpb": ev_off["val_bpb"],
            "delta_on_minus_off_ppl": round(ptq["none"]["val_ppl"] - ev_off["val_ppl"], 3),
            "delta_on_minus_off_bpb": round(ptq["none"]["val_bpb"] - ev_off["val_bpb"], 5),
        }
        if args.save_nlls:
            nll_off, _ = eval_val_per_token_nll(model, val_arr, args.seq_len, args.batch_size, device, engram_enabled=False)
            np.save(str(nll_dir / f"{args.run_name}_engram_off.npy"), nll_off)

    # Decode latency benchmarks (B=1 & B=32 on MPS, real CPU host-RAM offload, and full CPU if requested)
    decode_bench: dict = {}
    if not args.skip_decode_bench:
        decode_bench["mps_b1"] = benchmark_decode_3d(model, device, batch_size=1, seq_len=64, warmup_toks=8, repeats=3, cpu_offload_tables=False)
        decode_bench["mps_b32"] = benchmark_decode_3d(model, device, batch_size=32, seq_len=32, warmup_toks=4, repeats=3, cpu_offload_tables=False)
        if cfg.use_engram:
            decode_bench["mps_hostram_b1"] = benchmark_decode_3d(model, device, batch_size=1, seq_len=64, warmup_toks=8, repeats=3, cpu_offload_tables=True)
            decode_bench["mps_hostram_b32"] = benchmark_decode_3d(model, device, batch_size=32, seq_len=32, warmup_toks=4, repeats=3, cpu_offload_tables=True)
        if args.bench_cpu_decode:
            model_cpu = model.to("cpu").eval()
            decode_bench["cpu_b1"] = benchmark_decode_3d(model_cpu, torch.device("cpu"), batch_size=1, seq_len=64, warmup_toks=8, repeats=3, cpu_offload_tables=False)
            model.to(device)

    # Save checkpoint ONLY if explicitly requested (disk hygiene < 1.5 GB!)
    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    arch_diag = model.arch_diagnostics()
    if gate_stats:
        arch_diag["val_gates"] = gate_stats

    res = {
        "run_name": args.run_name,
        "arm": args.arm,
        "device": str(device),
        "seed": args.seed,
        "config": asdict(cfg),
        "optimizer": {
            "lr": args.lr,
            "lr_muon": args.lr_muon,
            "wd": args.wd,
            "engram_lr": args.engram_lr,
            "engram_wd": args.engram_wd,
            "engram_proj_opt": args.engram_proj_opt,
        },
        "total_params": n_total,
        "total_params_m": round(n_total / 1e6, 4),
        "active_params": n_active,
        "active_params_m": round(n_active / 1e6, 4),
        "non_emb_active_params": n_non_emb_active,
        "engram_table_params": n_eng_tab,
        "engram_table_params_m": round(n_eng_tab / 1e6, 4),
        "engram_proj_params": n_eng_proj,
        "backbone_w4_mib": round(n_active * 4.125 / 8.0 / 1048576.0, 3),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "total_tokens": total_toks,
        "unique_token_pool": train_pool_len,
        "equiv_epochs": round(epochs_equiv, 3),
        "accounting": acct,
        "total_train_gmacs": round(acct["train_macs_per_tok"] * total_toks / 1e9, 2),
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_vram_mib": peak_vram,
        "verify_init": verify_init,
        "verify_trained": verify_trained,
        "val_loss": ptq["none"]["val_loss"],
        "val_ppl": ptq["none"]["val_ppl"],
        "val_bpb": ptq["none"]["val_bpb"],
        "val_tokens": ptq["none"]["val_tokens"],
        "val_bytes": ptq["none"]["val_bytes"],
        "ptq": ptq,
        "engram_ablation": engram_ablation,
        "decode_bench": decode_bench,
        "arch_diag": arch_diag,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE {args.run_name}] FP32={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | {res['train_tok_s']:,.0f} tok/s | mem={peak_vram:.0f}MiB"
    )
    if "w4a8_ram8" in ptq:
        msg += f" | W4+RAM8={ptq['w4a8_ram8']['val_ppl']:.3f} W4All={ptq['w4a8_all']['val_ppl']:.3f} RS1={ptq['rs1_cq4']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
    elif "w4a8" in ptq:
        msg += f" | W4A8={ptq['w4a8']['val_ppl']:.3f} RS1={ptq['rs1_cq4']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
    if engram_ablation:
        msg += f" | EngOn-Off={engram_ablation['delta_on_minus_off_ppl']:+.3f}"
    if decode_bench.get("mps_b1"):
        msg += f" | decB1={decode_bench['mps_b1']['ms_per_step']:.2f}ms"
    if decode_bench.get("mps_hostram_b1"):
        msg += f" (hostRAM={decode_bench['mps_hostram_b1']['ms_per_step']:.2f}ms)"
    print(msg, flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arm", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--engram-lr", type=float, default=3e-3)
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--engram-proj-opt", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--use-direct-ag", action="store_true")
    p.add_argument("--use-engram", action="store_true")
    p.add_argument("--engram-layers", type=str, default="1,2")
    p.add_argument("--engram-orders", type=str, default="2,3")
    p.add_argument("--engram-heads", type=int, default=2)
    p.add_argument("--engram-num-rows", type=int, default=65536)
    p.add_argument("--engram-table-dim", type=int, default=32)
    p.add_argument("--engram-conv-kernel", type=int, default=4)
    p.add_argument("--no-zero-init-scale", action="store_true")
    p.add_argument("--unique-tokens", type=int, default=0)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--save-nlls", action="store_true")
    p.add_argument("--skip-ptq", action="store_true")
    p.add_argument("--skip-decode-bench", action="store_true")
    p.add_argument("--bench-cpu-decode", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_single(args)


if __name__ == "__main__":
    main()
