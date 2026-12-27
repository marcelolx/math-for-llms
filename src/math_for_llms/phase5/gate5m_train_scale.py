"""Phase 5 — Gate 5M Track 5M.1 Trainer & In-Memory Verifier/Benchmarker.

Trains and evaluates the controlled iso-FLOP scaling curve on WikiText-103 (`val.bin` 282,624 tok +
disjoint `test.bin` 323,584 tok):
  - Small  (12.81M active): `5m_small_champ` (1 anchor seed 42, verifies Gate 3F 40.899 +/- 0.15 PPL)
  - Medium (28.32M / 28.65M active): `5m_med_dense` vs `5m_med_champ_g6` (2 seeds 42, 43; 1,500 st)
  - Large  (58.34M / 58.81M active): `5m_lrg_dense` vs `5m_lrg_champ_g6` (2 seeds 42, 43; 1,500 st)

Runs causality, streaming decode, algebraic weight-fold, Multi-Stream (arXiv:2605.12460)
continuous-patch prefill->decode, and 4K/8K B=1 & B=16 decode benchmarks IN-MEMORY so bulky FP32
checkpoints never bloat disk space (strict < 500 MB Mac disk hygiene!).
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
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase3.train_3f import (
    cosine_lr_mult,
    eval_split_per_token_nll,
    get_batch_np,
    make_optimizers_3f,
    verify_causality_and_decode_parity_3f,
)
from math_for_llms.phase5.gate5m_model import (
    benchmark_steady_decode_5m,
    dump_json_strict,
    verify_multimodal_prefill_to_decode,
)
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5m"


def run_latency_4k_8k(model: Phase3FLM, device: torch.device, label: str, fold_first: bool = False) -> dict:
    """True-median (repeats=5) 4K & 8K B=1 / B=16 steady-state decode benchmark on MPS & CPU."""
    m = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval() if (fold_first and model.cfg.use_direct_ag) else model.to(device).eval()
    seq_lens = (256, 1024, 4096, 8192)
    batch_sizes = (1, 16)
    acct = compute_exact_accounting_3f(m.cfg, eval_seq_lens=seq_lens)
    rec: dict = {
        "label": label,
        "folded": bool(fold_first and model.cfg.use_direct_ag),
        "state_by_T": acct["state_by_T"],
        "mps": {},
        "mps_hostram_int8": {},
        "cpu": {},
    }

    print(f"\n  [Latency 4K/8K: {label}] (true median, repeats=5, B=1 & B=16)", flush=True)
    for B in batch_sizes:
        for T in seq_lens:
            key = f"B{B}_T{T}"
            steps = 12 if B == 1 else 6
            rec["mps"][key] = benchmark_steady_decode_5m(
                m, device, context_len=T, decode_steps=steps, batch_size=B,
                warmup_steps=3, repeats=5, hostram_mode="none",
            )
            if len(m.engram_modules) > 0 and T in (4096, 8192):
                rec["mps_hostram_int8"][key] = benchmark_steady_decode_5m(
                    m, device, context_len=T, decode_steps=steps, batch_size=B,
                    warmup_steps=3, repeats=5, hostram_mode="int8",
                )

    # Also measure CPU B=1 & B=16 at 4K and 8K (true median, repeats=5 for B=1, repeats=3 for B=16)
    cpu_dev = torch.device("cpu")
    m_cpu = m.to(cpu_dev).eval()
    for B in batch_sizes:
        for T in (4096, 8192):
            key = f"B{B}_T{T}"
            steps = 6 if B == 1 else 3
            reps = 5 if B == 1 else 3
            rec["cpu"][key] = benchmark_steady_decode_5m(
                m_cpu, cpu_dev, context_len=T, decode_steps=steps, batch_size=B,
                warmup_steps=2, repeats=reps, hostram_mode="none",
            )
    if fold_first and model.cfg.use_direct_ag:
        del m_cpu, m
    else:
        m_cpu.to(device)
    if device.type == "mps":
        torch.mps.empty_cache()

    sm = rec["mps"]
    sc = rec["cpu"]
    print(
        f"    MPS B=1  ms/tok: 256={sm['B1_T256']['ms_per_step']:5.2f} 1k={sm['B1_T1024']['ms_per_step']:5.2f} "
        f"4k={sm['B1_T4096']['ms_per_step']:5.2f} 8k={sm['B1_T8192']['ms_per_step']:5.2f}\n"
        f"    MPS B=16 tok/s : 256={sm['B16_T256']['tok_per_s']:7.1f} 1k={sm['B16_T1024']['tok_per_s']:7.1f} "
        f"4k={sm['B16_T4096']['tok_per_s']:7.1f} 8k={sm['B16_T8192']['tok_per_s']:7.1f}\n"
        f"    CPU B=1  ms/tok: 4k={sc['B1_T4096']['ms_per_step']:5.2f} 8k={sc['B1_T8192']['ms_per_step']:5.2f} "
        f"| CPU B=16 tok/s: 4k={sc['B16_T4096']['tok_per_s']:7.1f} 8k={sc['B16_T8192']['tok_per_s']:7.1f}",
        flush=True,
    )
    if rec["mps_hostram_int8"]:
        si = rec["mps_hostram_int8"]
        print(
            f"    HostRAM-INT8 B1/B16 @4k: {si['B1_T4096']['ms_per_step']:5.2f}ms / {si['B16_T4096']['tok_per_s']:7.1f}tok/s "
            f"| @8k: {si['B1_T8192']['ms_per_step']:5.2f}ms / {si['B16_T8192']['tok_per_s']:7.1f}tok/s",
            flush=True,
        )
    return rec


def run_scale_arm(
    arm: str,
    seed: int,
    steps: int = 1500,
    batch_size: int = 16,
    grad_accum: int = 2,
    eval_every: int = 500,
    out_dir: Path = OUT_DIR,
    save_nlls: bool = True,
    run_multimodal: bool = False,
    run_latency: bool = False,
    save_fp16_audit_ckpt: bool = False,
    overwrite: bool = False,
) -> dict:
    run_name = f"{arm}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists() and not overwrite:
        print(f"[Skip existing] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    cfgs = get_gate5m_configs()
    assert arm in cfgs, f"Unknown arm: {arm}"
    cfg = cfgs[arm]

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)
    eval_bs = 16

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, seed)

    verify_init = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:init", seq_len=min(64, cfg.seq_len),
        check_cpu_offload=False, check_weight_fold=False,
    )

    n_total = model.param_count()
    n_active = model.active_param_count()
    n_eng_tab = model.engram_table_param_count()
    acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
    deployed = compute_deployed_bytes_3f(model, acct)

    opt_dense, opt_sparse, _ = make_optimizers_3f(
        model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=3e-3, engram_wd=0.0,
    )
    base_lrs_dense = [g["lr"] for g in opt_dense.param_groups]
    base_lrs_sparse = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse is not None else []
    data_rng = np.random.default_rng(seed + 100)

    warmup = max(50, int(0.05 * steps))
    total_toks = steps * batch_size * grad_accum * cfg.seq_len

    print(
        f"\n[Run: {run_name}] dev={device} seed={seed} d={cfg.dim} L={cfg.layers} arch={cfg.arch} "
        f"gate={cfg.attn_gate_mode} ag={cfg.use_direct_ag} eng={cfg.use_engram}({cfg.engram_num_rows}x{cfg.engram_table_dim}) "
        f"| act={n_active/1e6:.2f}M tot={n_total/1e6:.2f}M W4+R4={deployed['total_w4_ram4_mib']:.2f}MiB "
        f"| st={steps} ({total_toks/1e6:.2f}M tok) | fwdMAC={acct['total_train_fwd_macs']/1e6:.2f}M",
        flush=True,
    )

    sync_device(device)
    t_start = time.perf_counter()
    running_loss = 0.0
    history = []
    model.train()

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt_dense.param_groups, base_lrs_dense):
            g["lr"] = blr * mult
        if opt_sparse is not None:
            for g, blr in zip(opt_sparse.param_groups, base_lrs_sparse):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)

        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(train_arr, len(train_arr), batch_size, cfg.seq_len, data_rng)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse is not None:
            opt_sparse.step()

        if step % eval_every == 0 or step == steps:
            mb = 0 if step == steps else 24
            ev = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=mb)
            sync_device(device)
            dt = time.perf_counter() - t_start
            toks = step * batch_size * grad_accum * cfg.seq_len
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
                f"  step {step:4d}/{steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| val_ppl={ev['val_ppl']:6.3f} (bpb={ev['val_bpb']:.5f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    total_sec = time.perf_counter() - t_start
    peak_vram = get_peak_vram_mib(device)

    # Free optimizer states immediately before evaluation/benchmarks to minimize MPS peak RAM!
    del opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()

    # Full T=256 causality, streaming decode (on-device + CPU offload), and algebraic weight-fold parity
    verify_trained = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:trained", seq_len=cfg.seq_len,
        check_cpu_offload=True, check_weight_fold=True,
    )

    # Full 282,624-token val.bin PTQ suite
    if cfg.use_engram:
        ptq_modes: tuple[str, ...] = ("none", "w4a8_ram8", "w4a8_all", "rs1_cq4", "rs1_cq4_all4", "e8_4bit", "e8_4bit_all4")
    else:
        ptq_modes = ("none", "w4a8", "rs1_cq4", "e8_4bit")
    ptq = evaluate_all_ptq(model, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device, modes=ptq_modes)
    assert ptq["none"]["val_tokens"] == 282624 and ptq["none"]["val_bytes"] == 1143021
    if cfg.use_engram and "w4a8_ram8" in ptq and "w4a8" not in ptq:
        ptq["w4a8"] = ptq["w4a8_ram8"]

    # Algebraically weight-folded FP16-bias W4 eval
    weight_fold_eval: dict = {}
    if cfg.use_direct_ag:
        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
        wf_modes = ("none", "w4a8_ram8", "w4a8_all") if cfg.use_engram else ("none", "w4a8")
        wf_ptq = evaluate_all_ptq(m_wf, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device, modes=wf_modes)
        weight_fold_eval = {
            "folded_params": m_wf.param_count(),
            "added_fp16_biases": acct["folded_ag_bias_params"],
            "added_fp16_bias_kib": acct["folded_ag_bias_fp16_kib"],
            "ptq_bias_fp16": wf_ptq,
        }
        del m_wf
        if device.type == "mps":
            torch.mps.empty_cache()

    # Per-token NLLs + Engram-Off ablation
    engram_ablation: dict = {}
    gate_stats: dict = {}
    nll_dir = out_dir / "scratch_nlls"
    if save_nlls:
        nll_dir.mkdir(parents=True, exist_ok=True)
        nll_on, gate_stats = eval_split_per_token_nll(model, val_arr, cfg.seq_len, eval_bs, device, engram_enabled=True)
        np.save(str(nll_dir / f"{run_name}.npy"), nll_on)

    if cfg.use_engram:
        ev_off = eval_val_full(
            model, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs,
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

    # Disjoint WikiText-103 test.bin zero-shot OOD evaluation
    ev_test = eval_val_full(model, test_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device)
    test_eval: dict = {"fp32": ev_test}
    if cfg.use_engram:
        ev_test_off = eval_val_full(
            model, test_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs,
            device=device, quant_override="none", forward_kwargs={"engram_enabled": False},
        )
        test_eval["engram_off"] = ev_test_off
        test_eval["delta_on_minus_off_ppl"] = round(ev_test["val_ppl"] - ev_test_off["val_ppl"], 3)
    if save_nlls:
        nll_test, _ = eval_split_per_token_nll(model, test_arr, cfg.seq_len, eval_bs, device, engram_enabled=True)
        np.save(str(nll_dir / f"{run_name}_test.npy"), nll_test)

    # Track 5M.1.2: Multi-Stream (arXiv:2605.12460) continuous-patch prefill -> decode verification
    multimodal_check: dict = {}
    if run_multimodal:
        multimodal_check = verify_multimodal_prefill_to_decode(model, device, P=64, T_txt=32, B=2, seed=202651)
        print(
            f"  [Multi-Stream Trained PASS {run_name}] leak={multimodal_check['boundary_causality_leak']:.1e} "
            f"| patch_eng_leak={multimodal_check['patch_engram_leak']:.1e} "
            f"| conv_bleed={multimodal_check['interleaved_conv1d_patch_bleed']:.1e} "
            f"| step_stream={multimodal_check['step_stream_max_diff_all']:.2e} "
            f"| chunk_dec={multimodal_check['chunk_decode_max_diff']:.2e}",
            flush=True,
        )

    # 4K & 8K B=1 / B=16 steady-state decode latency benchmark (folded if direct_ag)
    latency_4k_8k: dict = {}
    if run_latency:
        latency_4k_8k = run_latency_4k_8k(model, device, label=run_name, fold_first=cfg.use_direct_ag)

    # Optional compact FP16 audit checkpoint (deleted right after CPU audit!)
    audit_ckpt_path = None
    if save_fp16_audit_ckpt:
        ckpt_dir = out_dir / "tmp_audit_ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        audit_ckpt_path = ckpt_dir / f"{run_name}_fp16.pt"
        sd16 = {k: v.detach().to("cpu", dtype=torch.float16) for k, v in model.state_dict().items()}
        torch.save({"config": asdict(cfg), "state_dict_fp16": sd16}, str(audit_ckpt_path))
        print(f"  [Audit FP16 ckpt saved] {audit_ckpt_path} ({audit_ckpt_path.stat().st_size / 1048576:.1f} MiB)", flush=True)

    arch_diag = model.arch_diagnostics()
    if gate_stats:
        arch_diag["val_gates"] = gate_stats

    res = {
        "run_name": run_name,
        "arm": arm,
        "device": str(device),
        "seed": seed,
        "config": asdict(cfg),
        "total_params": n_total,
        "total_params_m": round(n_total / 1e6, 4),
        "active_params": n_active,
        "active_params_m": round(n_active / 1e6, 4),
        "engram_table_params": n_eng_tab,
        "engram_table_to_active_ratio": round(n_eng_tab / max(1, n_active), 3),
        "deployed_bytes": deployed,
        "steps": steps,
        "batch_size": batch_size,
        "eval_batch_size": eval_bs,
        "grad_accum": grad_accum,
        "total_tokens": total_toks,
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
        "multimodal_prefill_to_decode": multimodal_check,
        "latency_4k_8k": latency_4k_8k,
        "arch_diag": arch_diag,
        "history": history,
    }
    dump_json_strict(out_file, res)

    msg = (
        f"  [DONE {run_name}] val={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f})"
        f" | test={ev_test['val_ppl']:.3f} | {res['train_tok_s']:,.0f} tok/s | mem={peak_vram:.0f}MiB"
    )
    if "w4a8_all" in ptq:
        msg += f" | W4All={ptq['w4a8_all']['val_ppl']:.3f} E8All={ptq['e8_4bit_all4']['val_ppl']:.3f}"
    else:
        msg += f" | W4A8={ptq['w4a8']['val_ppl']:.3f} E8={ptq['e8_4bit']['val_ppl']:.3f}"
    if engram_ablation:
        msg += f" | On-Off={engram_ablation['delta_on_minus_off_ppl']:+.2f}"
    print(msg, flush=True)

    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--no-nlls", action="store_true")
    ap.add_argument("--run-multimodal", action="store_true")
    ap.add_argument("--run-latency", action="store_true")
    ap.add_argument("--save-fp16-audit-ckpt", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_scale_arm(
        arm=args.arm,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_every=args.eval_every,
        out_dir=Path(args.out_dir),
        save_nlls=(not args.no_nlls),
        run_multimodal=args.run_multimodal,
        run_latency=args.run_latency,
        save_fp16_audit_ckpt=args.save_fp16_audit_ckpt,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
