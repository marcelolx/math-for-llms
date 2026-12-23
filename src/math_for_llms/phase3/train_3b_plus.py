"""Phase 3 — Gate 3B+ Unified Trainer & Deployed/Folded Evaluator.

Supports all Gate 3B+ experiments:
  - 3B+.0: R=1 Folded Affine+Gate (`dense` + `use_adaln` vs `use_direct_ag`), folded export verification
  - 3B+.1: OmegaLoop `CLR` vs `SRP` (batched-B*R decode) + Iso-Train-FLOP `6L` dense
  - 3B+.2: U-MoLT / MoLT-KV (`3x2+3`, 1:1 loop loss, detach_loop_feedback=True)
  - 3B+.3: Final-Loop Mixtures (`flm` vs `loom` seq R=3) + hardest-10% NLL, win-rate, oracle PPL
  - 3B+.4: High-TPP Data-Saturated Stress Test (`dim=160, 4L`, 48M–72M tok)

All runs enforce GTX 1650 VRAM cap (<3200 MiB), exact name-seeded init parity, exact data RNG parity,
post-training causality + KV-cached decode parity (<1e-4), folded export parity (<1e-5), and
full 282,624-token FP32 + W4A8 + RS1-CQ4 + E8-4bit PTQ on the deployed graph.
"""

from __future__ import annotations

import argparse
import copy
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
from math_for_llms.phase3.models_3b_plus import (
    Phase3BPlusConfig,
    Phase3BPlusLM,
    benchmark_kv_decode_latency_3b_plus,
    compute_exact_macs_per_token_3b_plus,
    init_model_3b_plus_name_seeded,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon_3b_plus(model: Phase3BPlusLM, lr: float, lr_muon: float, wd: float) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # 2D Transformer core & mem_kv linear matrices -> Muon;
        # tok_emb, 1D/0D params, AdaLN, direct_ag, and FLM delta/gate -> AdamW.
        is_special = ("tok_emb" in n) or ("adaln" in n) or ("direct_ag" in n) or ("flm_" in n)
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
def verify_causality_and_kv_parity_3b_plus(
    model: Phase3BPlusLM,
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
def verify_folded_export(
    model: Phase3BPlusLM,
    device: torch.device,
    label: str = "",
) -> tuple[Phase3BPlusLM, dict[str, float]]:
    """Fold AdaLN-Zero into static constants and verify bit-exact parity (<1e-5)."""
    was_training = model.training
    model.eval()
    folded_fp32 = model.fold_adaln_to_static(cast_fp16=False).to(device).eval()
    folded_fp16 = model.fold_adaln_to_static(cast_fp16=True).to(device).eval()

    T = min(32, model.cfg.seq_len)
    g = torch.Generator(device="cpu").manual_seed(77777)
    x = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)

    y_orig = model(x)
    y_f32 = folded_fp32(x)
    y_f32_kv = folded_fp32.forward_kv_sequential(x)
    y_f16 = folded_fp16(x)

    diff_f32 = float((y_orig - y_f32).abs().max().item())
    diff_f32_kv = float((y_orig - y_f32_kv).abs().max().item())
    diff_f16 = float((y_orig - y_f16).abs().max().item())

    assert diff_f32 < 1e-5, f"FOLDED FP32 MISMATCH in {label}: {diff_f32}"
    assert diff_f32_kv < 1e-4, f"FOLDED KV MISMATCH in {label}: {diff_f32_kv}"

    if was_training:
        model.train()

    return folded_fp32, {
        "max_fold_diff_fp32": float(f"{diff_f32:.3e}"),
        "max_fold_kv_diff_fp32": float(f"{diff_f32_kv:.3e}"),
        "max_fold_diff_fp16": float(f"{diff_f16:.3e}"),
        "folded_consts": folded_fp32.folded_const_count(),
        "folded_fp16_kb": round(folded_fp32.folded_const_count() * 2.0 / 1024.0, 2),
    }


@torch.no_grad()
def eval_umolt_loop1_vs_loop2(
    model: Phase3BPlusLM,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate Loop 1 (no MoLT-KV) vs Loop 2 (with MoLT-KV) on full val.bin."""
    model.eval()
    n_batches = (len(val_arr) - 1) // (batch_size * seq_len)
    tot_n1, tot_n2, tot_toks, tot_bytes = 0.0, 0.0, 0, 0
    for b in range(n_batches):
        base = b * batch_size * seq_len
        x_np = np.stack([val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]).astype(np.int64)
        y_np = np.stack([val_arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits2, aux = model(x, return_aux=True)
        logits1 = aux["logits_loop1"]
        tot_n1 += float(F.cross_entropy(logits1.reshape(-1, logits1.shape[-1]), y.reshape(-1), reduction="sum").item())
        tot_n2 += float(F.cross_entropy(logits2.reshape(-1, logits2.shape[-1]), y.reshape(-1), reduction="sum").item())
        tot_toks += int(y_np.size)
        tot_bytes += int(token_bytes[y_np].sum())
    l1 = tot_n1 / max(1, tot_toks)
    l2 = tot_n2 / max(1, tot_toks)
    return {
        "loop1_ppl": round(math.exp(min(20.0, l1)), 3),
        "loop1_bpb": round(tot_n1 / max(1.0, tot_bytes * math.log(2.0)), 5),
        "loop2_ppl": round(math.exp(min(20.0, l2)), 3),
        "loop2_bpb": round(tot_n2 / max(1.0, tot_bytes * math.log(2.0)), 5),
        "delta_loop2_minus_loop1_ppl": round(math.exp(min(20.0, l2)) - math.exp(min(20.0, l1)), 3),
    }


@torch.no_grad()
def eval_flm_diagnostics(
    model: Phase3BPlusLM,
    val_arr: np.memmap,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute Final-Loop Mixture diagnostics on full val.bin: branch PPLs, win-rate, oracle PPL, gate stats, hardest-10% NLL."""
    model.eval()
    n_batches = (len(val_arr) - 1) // (batch_size * seq_len)
    all_nll_mix = []
    tot_n0, tot_n1, tot_oracle, tot_mix = 0.0, 0.0, 0.0, 0.0
    wins_b1 = 0
    pi1_sum, pi1_sq_sum = 0.0, 0.0
    tot_toks = 0

    for b in range(n_batches):
        base = b * batch_size * seq_len
        x_np = np.stack([val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]).astype(np.int64)
        y_np = np.stack([val_arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        log_p_mix, aux = model(x, return_aux=True)
        log_p0 = aux["log_p0"]
        log_p1 = aux["log_p1"]
        pi1 = aux["log_pi"][..., 1].exp()

        y_flat = y.reshape(-1)
        V = log_p0.shape[-1]
        nll0 = F.nll_loss(log_p0.reshape(-1, V), y_flat, reduction="none")
        nll1 = F.nll_loss(log_p1.reshape(-1, V), y_flat, reduction="none")
        nllm = F.nll_loss(log_p_mix.float().reshape(-1, V), y_flat, reduction="none")
        nll_ora = torch.minimum(nll0, nll1)

        tot_n0 += float(nll0.sum().item())
        tot_n1 += float(nll1.sum().item())
        tot_mix += float(nllm.sum().item())
        tot_oracle += float(nll_ora.sum().item())
        wins_b1 += int((nll1 < nll0).sum().item())
        pi1_sum += float(pi1.sum().item())
        pi1_sq_sum += float(pi1.pow(2).sum().item())
        tot_toks += int(y_flat.numel())
        all_nll_mix.append(nllm.cpu().numpy())

    nll_cat = np.concatenate(all_nll_mix)
    k10 = max(1, int(0.10 * len(nll_cat)))
    hard10_own = float(np.partition(nll_cat, -k10)[-k10:].mean())
    pi1_mean = pi1_sum / max(1, tot_toks)
    pi1_var = max(0.0, pi1_sq_sum / max(1, tot_toks) - pi1_mean * pi1_mean)

    return {
        "branch0_ppl": round(math.exp(min(20.0, tot_n0 / max(1, tot_toks))), 3),
        "branch1_ppl": round(math.exp(min(20.0, tot_n1 / max(1, tot_toks))), 3),
        "mix_ppl": round(math.exp(min(20.0, tot_mix / max(1, tot_toks))), 3),
        "hindsight_oracle_ppl": round(math.exp(min(20.0, tot_oracle / max(1, tot_toks))), 3),
        "oracle_gap_pct": round(100.0 * (math.exp(tot_oracle / tot_toks) - math.exp(tot_mix / tot_toks)) / math.exp(tot_mix / tot_toks), 2),
        "offset_branch_win_rate": round(wins_b1 / max(1, tot_toks), 4),
        "gate_pi1_mean": round(pi1_mean, 4),
        "gate_pi1_std": round(math.sqrt(pi1_var), 4),
        "hardest10_own_nll": round(hard10_own, 4),
    }


@torch.no_grad()
def eval_loop_depth_sweep(
    model: Phase3BPlusLM,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    depths: list[int],
) -> list[dict]:
    rows = []
    for r in depths:
        ev = eval_val_full(
            model, val_arr, token_bytes, seq_len=seq_len, batch_size=batch_size,
            device=device, quant_override="none", max_batches=0, forward_kwargs={"eval_loops": r},
        )
        rows.append({"loops": r, "val_ppl": ev["val_ppl"], "val_bpb": ev["val_bpb"], "val_loss": ev["val_loss"]})
    return rows


def build_cfg_from_args(args: argparse.Namespace) -> Phase3BPlusConfig:
    return Phase3BPlusConfig(
        vocab_size=8192,
        seq_len=args.seq_len,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.dim // args.heads,
        mlp_hidden=args.mlp_hidden,
        arch=args.arch,
        loops=args.loops,
        prelude_layers=args.prelude_layers,
        coda_layers=args.coda_layers,
        srp_shift_first=(not args.srp_no_shift_first),
        umolt_enc_layers=args.umolt_enc_layers,
        use_adaln=args.use_adaln,
        adaln_dim=args.adaln_dim,
        use_direct_ag=args.use_direct_ag,
        x0_inj_init=args.x0_inj_init,
        flm_base=args.flm_base,
        flm_delta_dim=args.flm_delta_dim,
        grad_checkpoint=args.grad_checkpoint,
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
    train_pool_len = len(train_arr)

    cfg = build_cfg_from_args(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = Phase3BPlusLM(cfg).to(device)
    init_model_3b_plus_name_seeded(model, args.seed)

    if args.eval_only_ckpt:
        ckpt = torch.load(args.eval_only_ckpt, map_location=device, weights_only=True)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        init_verify = {"skipped_eval_only": True}
        history = []
        total_sec = 0.0
        peak_vram = 0.0
        ckpt_path = Path(args.eval_only_ckpt)
        total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
        micro_bs = args.batch_size // args.micro_split
        print(f"\n[Eval-Only: {args.run_name}] loaded {args.eval_only_ckpt}", flush=True)
    else:
        init_verify = verify_causality_and_kv_parity_3b_plus(model, device, label=f"{args.run_name}:init")
        n_params_tr = model.param_count()
        n_non_emb_tr = model.non_emb_param_count()
        macs_tr = compute_exact_macs_per_token_3b_plus(cfg, folded=False)
        w4_mib_tr = round((n_params_tr * 4.125 / 8.0) / (1024.0 * 1024.0), 2)

        opt = make_hybrid_muon_3b_plus(model, lr=args.lr, lr_muon=args.lr_muon, wd=args.wd)
        base_lrs = [g["lr"] for g in opt.param_groups]
        data_rng = np.random.default_rng(args.seed + 100)

        warmup = max(50, int(0.05 * args.steps))
        total_toks = args.steps * args.batch_size * args.grad_accum * args.seq_len
        assert args.batch_size % args.micro_split == 0
        micro_bs = args.batch_size // args.micro_split
        total_micro = args.grad_accum * args.micro_split

        print(
            f"\n[Run: {args.run_name}] arch={cfg.arch} L={cfg.layers} R={cfg.loops} (eff={macs_tr['effective_layers']:.0f}L) "
            f"adaln={cfg.use_adaln} direct_ag={cfg.use_direct_ag} seed={args.seed} steps={args.steps} "
            f"| params={n_params_tr/1e6:.3f}M (ne={n_non_emb_tr/1e6:.3f}M, W4={w4_mib_tr:.2f}MiB) "
            f"| blk_MACs={macs_tr['blocks_fwd_macs']/1e6:.2f}M tr_MACs={macs_tr['train_macs_per_tok']/1e6:.2f}M "
            f"| ms={args.micro_split} ckpt={cfg.grad_checkpoint}",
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
                    if cfg.arch == "umolt":
                        logits2, aux = model(x, return_aux=True)
                        l1 = F.cross_entropy(aux["logits_loop1"].reshape(-1, logits2.shape[-1]), y.reshape(-1))
                        l2 = F.cross_entropy(logits2.reshape(-1, logits2.shape[-1]), y.reshape(-1))
                        loss = 0.5 * (l1 + l2) / total_micro
                    elif cfg.arch == "flm":
                        log_p_mix = model(x)
                        loss = F.nll_loss(log_p_mix.reshape(-1, log_p_mix.shape[-1]), y.reshape(-1)) / total_micro
                    else:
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
                    f"  step {step:5d}/{args.steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                    f"| val_ppl={ev['val_ppl']:6.3f} (bpb={ev['val_bpb']:.5f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_sec = time.perf_counter() - t_start
        peak_vram = get_peak_vram_mib(device)
        assert peak_vram < 3200.0, f"VRAM guardrail breached: {peak_vram} MiB >= 3200 MiB!"

        ckpt_path = None
        if args.save_ckpt:
            ckpt_dir = out_dir / "ckpts"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"{args.run_name}.pt"
            torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    # Post-training causality & KV-decode parity check (non-zero trained weights!)
    post_verify = verify_causality_and_kv_parity_3b_plus(model, device, label=f"{args.run_name}:trained")

    # Fold AdaLN-Zero into static constants for deployed inference & PTQ!
    fold_verify = None
    eval_model = model
    is_folded = False
    if cfg.use_adaln:
        eval_model, fold_verify = verify_folded_export(model, device, label=args.run_name)
        is_folded = True

    n_params_train = model.param_count()
    n_params_deploy = eval_model.param_count()
    n_non_emb_deploy = eval_model.non_emb_param_count()
    folded_consts = eval_model.folded_const_count()
    # Deployed W4 weight bytes + FP16 folded constants (exact honest disk accounting!)
    w4_mib_deploy = round((n_params_deploy * 4.125 / 8.0 + folded_consts * 2.0) / (1024.0 * 1024.0), 3)
    macs_deploy = compute_exact_macs_per_token_3b_plus(cfg, folded=is_folded)
    macs_train = compute_exact_macs_per_token_3b_plus(cfg, folded=False)

    ptq_modes = ("none",) if args.skip_ptq else ("none", "w4a8", "rs1_cq4", "e8_4bit")
    eval_bs = min(16, micro_bs)
    ptq = evaluate_all_ptq(
        eval_model, val_arr, token_bytes, seq_len=args.seq_len, batch_size=eval_bs,
        device=device, modes=ptq_modes,
    )

    extra_diag: dict = {}
    if cfg.arch == "umolt":
        extra_diag["umolt_loops"] = eval_umolt_loop1_vs_loop2(eval_model, val_arr, token_bytes, args.seq_len, micro_bs, device)
    elif cfg.arch == "flm":
        extra_diag["flm"] = eval_flm_diagnostics(eval_model, val_arr, args.seq_len, micro_bs, device)
    elif cfg.arch in ("clr", "srp") and not args.skip_depth_sweep:
        depths = sorted(set([1, 2, cfg.loops, 4]))
        extra_diag["depth_sweep"] = eval_loop_depth_sweep(eval_model, val_arr, token_bytes, args.seq_len, micro_bs, device, depths)

    decode_lat_gpu = benchmark_kv_decode_latency_3b_plus(eval_model, device, seq_len=64, warmup_toks=8, repeats=3)
    decode_lat_cpu = None
    if args.bench_cpu_decode:
        cpu_model = copy.deepcopy(eval_model).to(torch.device("cpu")).eval()
        decode_lat_cpu = benchmark_kv_decode_latency_3b_plus(cpu_model, torch.device("cpu"), seq_len=32, warmup_toks=4, repeats=3)
        del cpu_model

    res = {
        "run_name": args.run_name,
        "arch": cfg.arch,
        "seed": args.seed,
        "config": asdict(cfg),
        "params_train": n_params_train,
        "params_deploy": n_params_deploy,
        "params_m": round(n_params_deploy / 1e6, 4),
        "params_train_m": round(n_params_train / 1e6, 4),
        "non_emb_params": n_non_emb_deploy,
        "folded_consts": folded_consts,
        "w4_weight_mib": w4_mib_deploy,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "micro_split": args.micro_split,
        "total_tokens": total_toks,
        "macs_per_tok": macs_deploy,
        "train_macs_per_tok": macs_train["train_macs_per_tok"],
        "total_train_gmacs": round(macs_train["train_macs_per_tok"] * total_toks / 1e9, 2),
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0) if total_sec > 0 else 0.0,
        "peak_vram_mib": peak_vram,
        "val_loss": ptq["none"]["val_loss"],
        "val_ppl": ptq["none"]["val_ppl"],
        "val_bpb": ptq["none"]["val_bpb"],
        "val_tokens": ptq["none"]["val_tokens"],
        "val_bytes": ptq["none"]["val_bytes"],
        "ptq": ptq,
        "arch_diag": eval_model.arch_diagnostics(),
        "extra_diag": extra_diag,
        "verify_init": init_verify,
        "verify_trained": post_verify,
        "verify_folded": fold_verify,
        "decode_lat_gpu": decode_lat_gpu,
        "decode_lat_cpu": decode_lat_cpu,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    msg = (
        f"  [DONE {args.run_name}] FP32={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | {res['train_tok_s']:,.0f} tok/s | VRAM={peak_vram:.0f}MiB | kv_diff={post_verify['max_kv_decode_diff']:.2e}"
        f" | decGPU={decode_lat_gpu['ms_per_tok']:.2f}ms"
    )
    if decode_lat_cpu:
        msg += f" decCPU={decode_lat_cpu['ms_per_tok']:.2f}ms"
    if "w4a8" in ptq:
        msg += f" | W4A8={ptq['w4a8']['val_ppl']:.3f} RS1={ptq['rs1_cq4']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
    if fold_verify:
        msg += f" | fold_f32={fold_verify['max_fold_diff_fp32']:.2e} fold_f16={fold_verify['max_fold_diff_fp16']:.2e}"
    print(msg, flush=True)
    if extra_diag:
        print(f"    [Extra diag] {json.dumps(extra_diag)}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arch", type=str, required=True, choices=["dense", "clr", "srp", "umolt", "loom", "flm"])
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
    p.add_argument("--prelude-layers", type=int, default=1)
    p.add_argument("--coda-layers", type=int, default=1)
    p.add_argument("--srp-no-shift-first", action="store_true")
    p.add_argument("--umolt-enc-layers", type=int, default=3)
    p.add_argument("--use-adaln", action="store_true")
    p.add_argument("--adaln-dim", type=int, default=32)
    p.add_argument("--use-direct-ag", action="store_true")
    p.add_argument("--x0-inj-init", type=float, default=0.1)
    p.add_argument("--flm-base", type=str, default="loom")
    p.add_argument("--flm-delta-dim", type=int, default=96)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--bench-cpu-decode", action="store_true")
    p.add_argument("--skip-ptq", action="store_true")
    p.add_argument("--skip-depth-sweep", action="store_true")
    p.add_argument("--eval-only-ckpt", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_single(args)


if __name__ == "__main__":
    main()
