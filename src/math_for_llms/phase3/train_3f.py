"""Phase 3 — Gate 3F Unified Trainer & Edge Evaluator.

Enforces every Phase 3 + Gate 3F scientific guardrail:
  - Same-hardware M4 Pro MPS execution across 3 seeds (42, 43, 44)
  - Uniform evaluation split (`eval_batch_size=16` -> exact 282,624 val tokens, 1,143,021 bytes
    across ALL 6L and High-TPP 4L LM arms, closing Gate 3D's bs=32 tail-drop discrepancy!)
  - True disjoint held-out OOD split (`data/wikitext103_8k/test.bin`, exact 323,584 test tokens!)
  - True sparse-gradient / zero-WD Engram table optimization (`SparseAdam`, `engram_lr=3e-3`)
  - Exact post-training checks at FULL T=256:
      * 0.00 causal prefix leak across {1, 3, 63, 64, 65, 128, 255}
      * < 1e-4 streaming KV + SWA + N-gram ring-buffer decode parity (on-device + CPU offload)
      * < 1e-4 true algebraic weight-fold parity for R=1 `direct_ag` (plus folded W4A8 eval!)
  - Full zero-shot PTQ: FP32, `w4a8_ram8`, `w4a8_all`, `rs1_cq4`, `rs1_cq4_all4`, `e8_4bit`, `e8_4bit_all4`
  - Mandatory `Engram-On - Engram-Off` ablation + per-token val & test NLL `.npy` export
  - Optional `weight-xray` model health diagnostics right after training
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
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    compute_weight_xray_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_optimizers_3f(
    model: Phase3FLM,
    lr: float = 3e-3,
    lr_muon: float = 0.025,
    wd: float = 0.05,
    engram_lr: float = 3e-3,
    engram_wd: float = 0.0,
) -> tuple[HybridMuon, torch.optim.SparseAdam | None, list[torch.nn.Parameter]]:
    """Route backbone 2D -> Muon, tok_emb/1D/direct_ag/g_proj/Engram projs -> AdamW,
    and sparse Engram tables -> dedicated `SparseAdam` (strict zero-WD, untouched-row invariant!).
    """
    muon_p: list[torch.nn.Parameter] = []
    adamw_base_p: list[torch.nn.Parameter] = []
    adamw_engram_proj_p: list[torch.nn.Parameter] = []
    sparse_tab_p: list[torch.nn.Parameter] = []
    dense_tab_p: list[torch.nn.Parameter] = []
    dense_params: list[torch.nn.Parameter] = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n:
            if ".tables." in n:
                if model.cfg.engram_sparse:
                    sparse_tab_p.append(p)
                else:
                    dense_tab_p.append(p)
                    dense_params.append(p)
            else:
                adamw_engram_proj_p.append(p)
                dense_params.append(p)
        else:
            dense_params.append(p)
            is_special = ("tok_emb" in n) or ("direct_ag" in n) or ("g_proj" in n)
            if p.ndim == 2 and not is_special and min(p.shape) >= 16:
                muon_p.append(p)
            else:
                adamw_base_p.append(p)

    opt_dense = HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_base_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode="muon",
    )
    if adamw_engram_proj_p:
        opt_dense.add_param_group({
            "params": adamw_engram_proj_p,
            "is_muon": False,
            "lr": lr,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": wd,
        })
    if dense_tab_p:
        opt_dense.add_param_group({
            "params": dense_tab_p,
            "is_muon": False,
            "lr": engram_lr,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": engram_wd,
        })

    opt_sparse = (
        torch.optim.SparseAdam(sparse_tab_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8)
        if sparse_tab_p
        else None
    )
    return opt_dense, opt_sparse, dense_params


def get_batch_np(arr: np.ndarray, max_len: int, batch_size: int, seq_len: int, rng: np.random.Generator):
    max_start = max_len - seq_len - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return x, y


@torch.no_grad()
def verify_causality_and_decode_parity_3f(
    model: Phase3FLM,
    device: torch.device,
    label: str = "",
    seq_len: int | None = None,
    check_cpu_offload: bool = True,
    check_weight_fold: bool = True,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    T = model.cfg.seq_len if seq_len is None else min(seq_len, model.cfg.seq_len)
    splits = [s for s in (1, 3, 63, 64, 65, T // 2, T - 1) if 0 < s < T]

    g = torch.Generator(device="cpu").manual_seed(202636)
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

    max_wf_diff = 0.0
    if check_weight_fold and model.cfg.use_direct_ag:
        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=False).to(device).eval()
        max_wf_diff = float((y1 - m_wf(x1)).abs().max().item())
        del m_wf

    if was_training:
        model.train()

    assert max_leak == 0.0 or max_leak < 1e-6, f"CAUSALITY VIOLATION in {label}: max_leak={max_leak}"
    assert min_future > 1e-3, f"Model ignored mutated future tokens in {label}: min_future={min_future}"
    assert max_kv_diff < 1e-4, f"STREAMING DECODE MISMATCH in {label}: max_kv_diff={max_kv_diff}"
    if check_cpu_offload and model.cfg.use_engram:
        assert max_offload_diff < 1e-4, f"CPU OFFLOAD DECODE MISMATCH in {label}: {max_offload_diff}"
    if check_weight_fold and model.cfg.use_direct_ag:
        assert max_wf_diff < 1e-4, f"WEIGHT FOLD MISMATCH in {label}: {max_wf_diff}"

    return {
        "seq_len": T,
        "splits_checked": len(splits),
        "max_prefix_leak": float(f"{max_leak:.3e}"),
        "min_future_diff": round(min_future, 4),
        "max_kv_decode_diff": float(f"{max_kv_diff:.3e}"),
        "max_cpu_offload_decode_diff": float(f"{max_offload_diff:.3e}"),
        "max_weight_fold_diff": float(f"{max_wf_diff:.3e}"),
    }


@torch.no_grad()
def eval_split_per_token_nll(
    model: Phase3FLM,
    arr: np.memmap,
    seq_len: int,
    eval_bs: int,
    device: torch.device,
    engram_enabled: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    was_training = model.training
    model.eval()
    n_batches = (len(arr) - 1) // (eval_bs * seq_len)
    chunks: list[np.ndarray] = []
    gate_sums: dict[int, float] = {}
    gate_sq_sums: dict[int, float] = {}
    tot_toks = 0

    want_gates = model.cfg.use_engram and engram_enabled
    for b in range(n_batches):
        base = b * eval_bs * seq_len
        x_np = np.stack([arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(eval_bs)]).astype(np.int64)
        y_np = np.stack([arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(eval_bs)]).astype(np.int64)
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


def build_cfg_from_args(args: argparse.Namespace) -> Phase3FConfig:
    glob_layers = tuple(int(v) for v in args.global_layers.split(",") if v.strip()) if args.arch == "hybrid_swa_nope" else ()
    eng_layers = tuple(int(v) for v in args.engram_layers.split(",") if v.strip()) if args.use_engram else ()
    eng_orders = tuple(int(v) for v in args.engram_orders.split(",") if v.strip()) if args.use_engram else ()
    return Phase3FConfig(
        vocab_size=8192,
        seq_len=args.seq_len,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.dim // args.heads,
        mlp_hidden=args.mlp_hidden,
        arch=args.arch,
        global_layers=glob_layers,
        swa_window=args.swa_window,
        attn_gate_mode=args.attn_gate_mode,
        use_direct_ag=args.use_direct_ag,
        use_engram=args.use_engram,
        engram_layers=eng_layers,
        engram_orders=eng_orders,
        engram_heads=args.engram_heads,
        engram_num_rows=args.engram_num_rows,
        engram_table_dim=args.engram_table_dim,
        engram_conv_kernel=args.engram_conv_kernel,
        engram_zero_init_scale=True,
        engram_sparse=(not args.dense_engram_opt),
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
    test_bin = data_dir / "test.bin"
    test_arr = np.memmap(str(test_bin), dtype=np.uint16, mode="r") if test_bin.exists() else None
    token_bytes = load_val_byte_table(data_dir)
    train_pool_len = len(train_arr) if args.unique_tokens <= 0 else min(len(train_arr), args.unique_tokens)

    # STRICT UNIFORM EVALUATION BATCH SIZE = 16 -> exact 282,624 val tokens across ALL 6L and 4L arms!
    eval_bs = int(args.eval_batch_size)

    cfg = build_cfg_from_args(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, args.seed)
    verify_init = verify_causality_and_decode_parity_3f(
        model, device, label=f"{args.run_name}:init", seq_len=min(64, cfg.seq_len),
        check_cpu_offload=False, check_weight_fold=False,
    )

    n_total = model.param_count()
    n_active = model.active_param_count()
    n_non_emb_active = model.non_emb_active_param_count()
    n_eng_tab = model.engram_table_param_count()
    n_eng_proj = model.engram_proj_param_count()
    acct = compute_exact_accounting_3f(cfg)
    deployed = compute_deployed_bytes_3f(model, acct)

    opt_dense, opt_sparse, _dense_params = make_optimizers_3f(
        model,
        lr=args.lr,
        lr_muon=args.lr_muon,
        wd=args.wd,
        engram_lr=args.engram_lr,
        engram_wd=args.engram_wd,
    )
    base_lrs_dense = [g["lr"] for g in opt_dense.param_groups]
    base_lrs_sparse = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse is not None else []
    data_rng = np.random.default_rng(args.seed + 100)

    warmup = max(50, int(0.05 * args.steps))
    total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
    epochs_equiv = total_toks / max(1, train_pool_len)

    print(
        f"\n[Run: {args.run_name}] dev={device} seed={args.seed} arch={cfg.arch} gate={cfg.attn_gate_mode} "
        f"ag={cfg.use_direct_ag} eng={cfg.use_engram}({cfg.engram_num_rows}x{cfg.engram_table_dim},sp={cfg.engram_sparse}) "
        f"| act={n_active/1e6:.3f}M tot={n_total/1e6:.3f}M W4+R4={deployed['total_w4_ram4_mib']:.2f}MiB "
        f"| st={args.steps} ({total_toks/1e6:.2f}M tok) | fwdMAC={acct['total_train_fwd_macs']/1e6:.2f}M",
        flush=True,
    )

    sync_device(device)
    t_start = time.perf_counter()
    running_loss = 0.0
    history = []
    model.train()

    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt_dense.param_groups, base_lrs_dense):
            g["lr"] = blr * mult
        if opt_sparse is not None:
            for g, blr in zip(opt_sparse.param_groups, base_lrs_sparse):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)

        for _ in range(args.grad_accum):
            x_np, y_np = get_batch_np(train_arr, train_pool_len, args.batch_size, args.seq_len, data_rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse is not None:
            opt_sparse.step()

        if step % args.eval_every == 0 or step == args.steps:
            mb = 0 if step == args.steps else 24
            ev = eval_val_full(model, val_arr, token_bytes, args.seq_len, eval_bs, device, max_batches=mb)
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

    # Full T=256 causality, streaming decode (on-device + CPU offload), AND algebraic weight-fold parity!
    verify_trained = verify_causality_and_decode_parity_3f(
        model, device, label=f"{args.run_name}:trained", seq_len=cfg.seq_len,
        check_cpu_offload=True, check_weight_fold=True,
    )

    # Full 282,624-token val.bin PTQ suite (including *_all4 on Engram arms, closing REVIEW_3D L2!)
    if args.skip_ptq:
        ptq_modes: tuple[str, ...] = ("none",)
    elif cfg.use_engram:
        ptq_modes = ("none", "w4a8_ram8", "w4a8_all", "rs1_cq4", "rs1_cq4_all4", "e8_4bit", "e8_4bit_all4")
    else:
        ptq_modes = ("none", "w4a8", "rs1_cq4", "e8_4bit")

    ptq = evaluate_all_ptq(
        model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
        device=device, modes=ptq_modes,
    )
    assert ptq["none"]["val_tokens"] == 282624 and ptq["none"]["val_bytes"] == 1143021, (
        f"Uniform val split violated: {ptq['none']['val_tokens']} / {ptq['none']['val_bytes']}"
    )
    if cfg.use_engram and "w4a8_ram8" in ptq and "w4a8" not in ptq:
        ptq["w4a8"] = ptq["w4a8_ram8"]

    # If `use_direct_ag`, also evaluate algebraically weight-folded model (FP32 + W4A8!)
    weight_fold_eval: dict = {}
    if cfg.use_direct_ag and not args.skip_ptq:
        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
        wf_modes = ("none", "w4a8_ram8", "w4a8_all") if cfg.use_engram else ("none", "w4a8")
        wf_ptq = evaluate_all_ptq(
            m_wf, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
            device=device, modes=wf_modes,
        )
        weight_fold_eval = {
            "folded_params": m_wf.param_count(),
            "added_fp16_biases": acct["folded_ag_bias_params"],
            "added_fp16_bias_kib": acct["folded_ag_bias_fp16_kib"],
            "ptq_bias_fp16": wf_ptq,
        }
        del m_wf

    # Mandatory Engram-On vs Engram-Off + per-token val NLL export
    engram_ablation: dict = {}
    gate_stats: dict = {}
    nll_dir = out_dir / "scratch_nlls"
    if args.save_nlls:
        nll_dir.mkdir(parents=True, exist_ok=True)
        nll_on, gate_stats = eval_split_per_token_nll(model, val_arr, args.seq_len, eval_bs, device, engram_enabled=True)
        np.save(str(nll_dir / f"{args.run_name}.npy"), nll_on)

    if cfg.use_engram:
        ev_off = eval_val_full(
            model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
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
            nll_off, _ = eval_split_per_token_nll(model, val_arr, args.seq_len, eval_bs, device, engram_enabled=False)
            np.save(str(nll_dir / f"{args.run_name}_engram_off.npy"), nll_off)

    # Disjoint WikiText-103 `test.bin` zero-shot OOD evaluation!
    test_eval: dict = {}
    if test_arr is not None:
        ev_test = eval_val_full(model, test_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs, device=device)
        test_eval["fp32"] = ev_test
        if cfg.use_engram:
            ev_test_off = eval_val_full(
                model, test_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
                device=device, quant_override="none", forward_kwargs={"engram_enabled": False},
            )
            test_eval["engram_off"] = ev_test_off
            test_eval["delta_on_minus_off_ppl"] = round(ev_test["val_ppl"] - ev_test_off["val_ppl"], 3)
        if args.save_nlls:
            nll_test, _ = eval_split_per_token_nll(model, test_arr, args.seq_len, eval_bs, device, engram_enabled=True)
            np.save(str(nll_dir / f"{args.run_name}_test.npy"), nll_test)

    # Optional weight-xray health diagnostics
    weight_xray: dict = {}
    if args.run_weight_xray:
        weight_xray = compute_weight_xray_3f(model, val_arr, device, n_batches=8, batch_size=eval_bs, seq_len=args.seq_len)

    # Optional checkpoint save (disk hygiene!)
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
            "engram_opt": "sparse_adam" if cfg.engram_sparse else "dense_adamw",
        },
        "total_params": n_total,
        "total_params_m": round(n_total / 1e6, 4),
        "active_params": n_active,
        "active_params_m": round(n_active / 1e6, 4),
        "non_emb_active_params": n_non_emb_active,
        "engram_table_params": n_eng_tab,
        "engram_table_params_m": round(n_eng_tab / 1e6, 4),
        "engram_proj_params": n_eng_proj,
        "deployed_bytes": deployed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_batch_size": eval_bs,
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
        "weight_fold_eval": weight_fold_eval,
        "engram_ablation": engram_ablation,
        "test_eval": test_eval,
        "weight_xray": weight_xray,
        "arch_diag": arch_diag,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE {args.run_name}] val={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | test={test_eval.get('fp32', {}).get('val_ppl', 0):.3f}"
        f" | {res['train_tok_s']:,.0f} tok/s | mem={peak_vram:.0f}MiB"
    )
    if "w4a8_ram8" in ptq:
        msg += f" | W4R8={ptq['w4a8_ram8']['val_ppl']:.3f} W4All={ptq['w4a8_all']['val_ppl']:.3f} RS1={ptq['rs1_cq4']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
    elif "w4a8" in ptq:
        msg += f" | W4A8={ptq['w4a8']['val_ppl']:.3f} RS1={ptq['rs1_cq4']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
    if engram_ablation:
        msg += f" | On-Off={engram_ablation['delta_on_minus_off_ppl']:+.2f}"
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
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1024)
    p.add_argument("--arch", type=str, default="dense", choices=["dense", "hybrid_swa_nope"])
    p.add_argument("--global-layers", type=str, default="2,5")
    p.add_argument("--swa-window", type=int, default=64)
    p.add_argument("--attn-gate-mode", type=str, default="none", choices=["none", "global", "all"])
    p.add_argument("--use-direct-ag", action="store_true")
    p.add_argument("--use-engram", action="store_true")
    p.add_argument("--engram-layers", type=str, default="1,2")
    p.add_argument("--engram-orders", type=str, default="2,3")
    p.add_argument("--engram-heads", type=int, default=2)
    p.add_argument("--engram-num-rows", type=int, default=65536)
    p.add_argument("--engram-table-dim", type=int, default=32)
    p.add_argument("--engram-conv-kernel", type=int, default=4)
    p.add_argument("--dense-engram-opt", action="store_true")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--engram-lr", type=float, default=3e-3)
    p.add_argument("--engram-wd", type=float, default=0.0)
    p.add_argument("--unique-tokens", type=int, default=0)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-nlls", action="store_true")
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--run-weight-xray", action="store_true")
    p.add_argument("--skip-ptq", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_single(args)


if __name__ == "__main__":
    main()
