"""Phase 5 — Gate 5P Track 5P.3: 100M Active Scaling Anchor (`5p_100m_dense` vs `5p_100m_champ_g6`) +
Fused INT4-HostRAM Latency + Exact 4-Point Power-Law Scaling Curve (`12.8M -> 28.6M -> 58.8M -> 94.2M`).

Trains on WikiText-103 (`1,500` st × `bs=8 × ga=4 × T=256 = 12.29M` tok, exact iso-batch & iso-token
vs Gate 5M `12.8M / 28.6M / 58.8M`, `1` seed `s42`, strictly sub-FLOP `0.99611x <= 1.0x`):
  - `5p_100m_dense`: `d=768, 12L, 12h/2kv, mlp=2560` (`93.61M` active, `46.06 MiB` W4, `48.0 MiB` 8K KV)
  - `5p_100m_champ_g6`: Same `d=768, 12L` + `2:1 SWA64-RoPE + Global-NoPE(2,5,8,11) + all-layer g6 +
    folded direct_ag + Fused INT4-HostRAM Engram 262,144×32` (`94.18M` active / `161.29M` total,
    `tab/act = 0.71x`, `82.47 MiB` W4+RAM4, `16.26 MiB` 8K KV = `2.95x` smaller!)

Measures IN-MEMORY (zero bulky FP32 checkpoint bloat!):
  - `val.bin` & disjoint `test.bin` FP32, `W4-all`, `wfW4`, `E8-4bit` (`e8_4bit_all4`) PPL & BPB
  - Unseen-2g / Rare-2g / Unseen-3g OOD NLL breakdown (matching Gate 5M Table 2.3!)
  - `Engram On - Off` ablation
  - Exact 4K & 8K KV cache bytes
  - Fused Engram (`on_device_fp32` + `hostram_int8_packed` + bit-packed `hostram_int4_packed`)
    parity (`< 1e-5`) and steady-state decode latency on **CPU `B=1` & MPS `B=16` `@4K/@8K`**!
  - Exact **4-point power-law scaling curve** (`12.8M, 28.6M, 58.8M, 94.2M`) projecting `300M` & `500M`!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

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
from math_for_llms.phase5.gate5m_model import benchmark_steady_decode_5m, dump_json_strict
from math_for_llms.phase5.gate5n_fused_engram import (
    FusedPhase3FDecoder,
    verify_fused_engram_parity,
)
from math_for_llms.phase5.gate5p_configs import get_gate5p_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5p"
GATE5M_DIR = ROOT / "results" / "phase5_gate5m"
GATE5A_DIR = ROOT / "results" / "phase5_gate5a"
GATE3F_DIR = ROOT / "results" / "phase3_gate3f"


def _compute_ood_ngram_breakdown(
    train_arr: np.ndarray,
    split_arr: np.ndarray,
    nll_dense: np.ndarray,
    nll_champ: np.ndarray,
    seq_len: int = 256,
    eval_bs: int = 16,
) -> dict[str, Any]:
    """Compute exact unseen-2g / rare-2g / mid-2g / freq-2g / unseen-3g / seen-3g NLL deltas (champ - dense)."""
    n_seqs = (len(split_arr) - 1) // seq_len
    n_batches = n_seqs // eval_bs
    n_tok = n_batches * eval_bs * seq_len

    # Build train bigram & trigram counts (hash-packed uint64 for fast exact lookup)
    tr = train_arr.astype(np.uint64)
    bg_tr = (tr[:-1] << 16) | tr[1:]
    tg_tr = (tr[:-2] << 32) | (tr[1:-1] << 16) | tr[2:]
    bg_u, bg_c = np.unique(bg_tr, return_counts=True)
    tg_u = np.unique(tg_tr)

    # Extract exact target contexts matching eval_split_per_token_nll
    xs, ys = [], []
    for b in range(n_batches):
        base = b * eval_bs * seq_len
        for k in range(eval_bs):
            s = base + k * seq_len
            xs.append(split_arr[s : s + seq_len])
            ys.append(split_arr[s + 1 : s + seq_len + 1])
    x_mat = np.stack(xs, axis=0).astype(np.uint64)  # (N_seq, T)
    y_mat = np.stack(ys, axis=0).astype(np.uint64)  # (N_seq, T)

    bg_eval = (x_mat << 16) | y_mat  # (N_seq, T) — valid for all t >= 0 (x[t] -> y[t])
    # For t >= 1, trigram is (x[t-1], x[t], y[t])
    x_prev = np.zeros_like(x_mat)
    x_prev[:, 1:] = x_mat[:, :-1]
    tg_eval = (x_prev << 32) | (x_mat << 16) | y_mat

    pos_ge1 = np.zeros_like(x_mat, dtype=np.bool_)
    pos_ge1[:, 1:] = True
    pos_ge2 = np.zeros_like(x_mat, dtype=np.bool_)
    pos_ge2[:, 2:] = True

    bg_flat = bg_eval.reshape(-1)
    tg_flat = tg_eval.reshape(-1)
    idx_bg = np.searchsorted(bg_u, bg_flat)
    in_bg = (idx_bg < len(bg_u)) & (bg_u[np.minimum(idx_bg, len(bg_u) - 1)] == bg_flat)
    cnt_bg = np.where(in_bg, bg_c[np.minimum(idx_bg, len(bg_u) - 1)], 0)

    idx_tg = np.searchsorted(tg_u, tg_flat)
    in_tg = (idx_tg < len(tg_u)) & (tg_u[np.minimum(idx_tg, len(tg_u) - 1)] == tg_flat)

    d_nll = (nll_champ[:n_tok] - nll_dense[:n_tok]).astype(np.float64)
    m_ge1 = pos_ge1.reshape(-1)
    m_ge2 = pos_ge2.reshape(-1)

    buckets = {
        "ng2_unseen_t_gt_0": m_ge1 & (cnt_bg == 0),
        "ng2_rare_1_5": m_ge1 & (cnt_bg >= 1) & (cnt_bg <= 5),
        "ng2_mid_6_50": m_ge1 & (cnt_bg >= 6) & (cnt_bg <= 50),
        "ng2_freq_gt_50": m_ge1 & (cnt_bg > 50),
        "ng3_unseen": m_ge2 & (~in_tg),
        "ng3_seen": m_ge2 & in_tg,
    }
    out: dict[str, Any] = {}
    for k, m in buckets.items():
        cnt = int(m.sum())
        out[k] = {
            "count": cnt,
            "frac_pct": round(100.0 * cnt / max(1, n_tok), 2),
            "dense_nll": round(float(nll_dense[:n_tok][m].mean()), 5) if cnt else 0.0,
            "champ_nll": round(float(nll_champ[:n_tok][m].mean()), 5) if cnt else 0.0,
            "delta_champ_minus_dense": round(float(d_nll[m].mean()), 5) if cnt else 0.0,
        }
    return out


def run_100m_latency_suite(model: Phase3FLM, device: torch.device, arm: str) -> dict[str, Any]:
    """Measure eager & Fused CPU B=1 and MPS B=16 @4K/@8K latency (including bit-packed HostRAM-INT4!)."""
    is_champ = len(model.engram_modules) > 0
    m_eval = true_weight_fold_r1_3f(model, cast_bias_fp16=True).eval() if model.cfg.use_direct_ag else model.eval()
    rec: dict[str, Any] = {"arm": arm, "folded": bool(model.cfg.use_direct_ag), "mps": {}, "cpu": {}}

    # Dense: measure eager baseline on MPS (B=1, B=16 @4K, 8K) and CPU (B=1 @4K, 8K)
    if not is_champ:
        m_mps = m_eval.to(device).eval()
        for B in (1, 16):
            for T in (4096, 8192):
                steps = 8 if B == 1 else 4
                rec["mps"][f"dense_B{B}_T{T}"] = benchmark_steady_decode_5m(
                    m_mps, device, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=2, repeats=5
                )
        m_cpu = m_mps.to("cpu").eval()
        for T in (4096, 8192):
            rec["cpu"][f"dense_B1_T{T}"] = benchmark_steady_decode_5m(
                m_cpu, torch.device("cpu"), context_len=T, decode_steps=5, batch_size=1, warmup_steps=2, repeats=5
            )
        del m_cpu
        if device.type == "mps":
            torch.mps.empty_cache()
        return rec

    # Champ_g6: verify fused parity (<1e-5) on CPU + benchmark Fused FP32 & Bit-Packed HostRAM-INT4!
    m_cpu = m_eval.to("cpu").eval()
    parity_cpu = verify_fused_engram_parity(m_cpu, torch.device("cpu"), T=96, B=1)
    rec["fused_parity_cpu"] = parity_cpu

    # CPU B=1 @4K & @8K: Fused FP32 + Bit-Packed HostRAM-INT4
    for mode_name, fuse_blk, stor in [
        ("fused_full_fp32", True, "on_device_fp32"),
        ("fused_full_hostram_int4", True, "hostram_int4_packed"),
    ]:
        dec_cpu = FusedPhase3FDecoder(m_cpu, torch.device("cpu"), storage_mode=stor, fuse_blocks=fuse_blk)
        for T in (4096, 8192):
            rec["cpu"][f"{mode_name}_B1_T{T}"] = dec_cpu.benchmark_steady_decode(
                context_len=T, decode_steps=5, batch_size=1, warmup_steps=2, repeats=5
            )
        del dec_cpu

    # MPS B=1 & B=16 @4K & @8K: Fused FP32 + Bit-Packed HostRAM-INT4
    m_mps = m_cpu.to(device).eval()
    for mode_name, fuse_blk, stor in [
        ("fused_full_fp32", True, "on_device_fp32"),
        ("fused_full_hostram_int4", True, "hostram_int4_packed"),
    ]:
        dec_mps = FusedPhase3FDecoder(m_mps, device, storage_mode=stor, fuse_blocks=fuse_blk)
        for B in (1, 16):
            for T in (4096, 8192):
                steps = 8 if B == 1 else 4
                rec["mps"][f"{mode_name}_B{B}_T{T}"] = dec_mps.benchmark_steady_decode(
                    context_len=T, decode_steps=steps, batch_size=B, warmup_steps=2, repeats=5
                )
        del dec_mps
        if device.type == "mps":
            torch.mps.empty_cache()

    del m_mps
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


def train_100m_arm(
    arm: str,
    seed: int = 42,
    steps: int = 1500,
    batch_size: int = 8,
    grad_accum: int = 4,
    eval_every: int = 500,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    run_name = f"{arm}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_name}.json"
    nll_val_p = out_dir / "tmp_100m_nlls" / f"{run_name}_val_nll.npy"
    nll_test_p = out_dir / "tmp_100m_nlls" / f"{run_name}_test_nll.npy"

    if out_file.exists() and nll_val_p.exists() and nll_test_p.exists() and not overwrite:
        print(f"[Skip existing 100M] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    cfg = get_gate5p_configs()[arm]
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
        model, device, label=f"{run_name}:init", seq_len=64, check_cpu_offload=False, check_weight_fold=False
    )

    n_total = model.param_count()
    n_active = model.active_param_count()
    n_eng_tab = model.engram_table_param_count()
    acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
    deployed = compute_deployed_bytes_3f(model, acct)

    opt_dense, opt_sparse, _ = make_optimizers_3f(
        model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=3e-3, engram_wd=0.0
    )
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
    data_rng = np.random.default_rng(seed + 100)
    warmup = max(50, int(0.05 * steps))
    total_toks = steps * batch_size * grad_accum * cfg.seq_len

    print(
        f"\n[Track 5P.3 100M Run: {run_name}] dev={device} act={n_active/1e6:.2f}M tot={n_total/1e6:.2f}M "
        f"W4+R4={deployed['total_w4_ram4_mib']:.2f}MiB | st={steps} ({total_toks/1e6:.2f}M tok) "
        f"| fwdMAC={acct['total_train_fwd_macs']/1e6:.2f}M",
        flush=True,
    )

    sync_device(device)
    t_start = time.perf_counter()
    running_loss = 0.0
    history = []
    model.train()

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt_dense.param_groups, base_d):
            g["lr"] = blr * mult
        if opt_sparse:
            for g, blr in zip(opt_sparse.param_groups, base_s):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)

        for _ in range(grad_accum):
            x_np, y_np = get_batch_np(train_arr, len(train_arr), batch_size, cfg.seq_len, data_rng)
            logits = model(torch.from_numpy(x_np).to(device))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), torch.from_numpy(y_np).to(device).reshape(-1)) / grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse:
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
            history.append({
                "step": step, "tokens": toks, "train_loss": round(avg_tr, 4),
                "val_loss": ev["val_loss"], "val_ppl": ev["val_ppl"], "val_bpb": ev["val_bpb"],
                "sec": round(dt, 1), "tok_s": round(tps, 0),
            })
            print(
                f"  step {step:4d}/{steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| val_ppl={ev['val_ppl']:6.3f} (bpb={ev['val_bpb']:.5f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    total_sec = time.perf_counter() - t_start
    peak_vram = get_peak_vram_mib(device)

    del opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()

    verify_trained = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:trained", seq_len=cfg.seq_len,
        check_cpu_offload=(len(model.engram_modules) > 0), check_weight_fold=cfg.use_direct_ag,
    )

    # Full uniform eval on val.bin & disjoint test.bin (FP32, W4-all, E8-4bit)
    ev_val = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="none")
    ev_val_w4 = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="w4a8_all")
    ev_val_e8 = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="e8_4bit_all4")

    ev_test = eval_val_full(model, test_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="none")
    ev_test_w4 = eval_val_full(model, test_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="w4a8_all")
    ev_test_e8 = eval_val_full(model, test_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="e8_4bit_all4")

    wf_eval = None
    engram_ablation = None
    if cfg.use_direct_ag:
        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
        wf_eval = {
            "val_fp32": eval_val_full(m_wf, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="none"),
            "val_w4a8_all": eval_val_full(m_wf, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=0, quant_override="w4a8_all"),
        }
        del m_wf
    if len(model.engram_modules) > 0:
        ev_off = eval_val_full(
            model, val_arr, token_bytes, cfg.seq_len, eval_bs, device,
            max_batches=0, quant_override="none", forward_kwargs={"engram_enabled": False},
        )
        engram_ablation = {
            "engram_on_ppl": ev_val["val_ppl"],
            "engram_off_ppl": ev_off["val_ppl"],
            "delta_on_minus_off_ppl": round(ev_val["val_ppl"] - ev_off["val_ppl"], 3),
        }

    # Save per-token NLLs for OOD unseen-2g / rare-2g breakdown!
    nll_val, gate_val = eval_split_per_token_nll(model, val_arr, cfg.seq_len, eval_bs, device)
    nll_test, gate_test = eval_split_per_token_nll(model, test_arr, cfg.seq_len, eval_bs, device)
    nll_val_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(nll_val_p), nll_val.astype(np.float32))
    np.save(str(nll_test_p), nll_test.astype(np.float32))

    # Latency benchmark (Fused CPU B=1 & MPS B=16 @4K/@8K, including bit-packed HostRAM-INT4!)
    latency_rec = run_100m_latency_suite(model, device, arm)

    res = {
        "run_name": run_name, "arm": arm, "device": str(device), "seed": seed, "config": asdict(cfg),
        "total_params": n_total, "total_params_m": round(n_total / 1e6, 4),
        "active_params": n_active, "active_params_m": round(n_active / 1e6, 4),
        "engram_table_params": n_eng_tab, "deployed_bytes": deployed,
        "steps": steps, "batch_size": batch_size, "grad_accum": grad_accum, "total_tokens": total_toks,
        "accounting": acct, "train_sec": round(total_sec, 1), "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_vram_mib": peak_vram, "verify_init": verify_init, "verify_trained": verify_trained,
        "val_fp32": ev_val, "val_w4a8_all": ev_val_w4, "val_e8_4bit_all4": ev_val_e8,
        "test_fp32": ev_test, "test_w4a8_all": ev_test_w4, "test_e8_4bit_all4": ev_test_e8,
        "weight_fold_eval": wf_eval,
        "engram_ablation": engram_ablation,
        "latency_4k_8k": latency_rec,
        "history": history,
    }
    dump_json_strict(out_file, res)
    print(
        f"  [DONE {run_name}] val={ev_val['val_ppl']:.3f} (W4={ev_val_w4['val_ppl']:.3f}, E8={ev_val_e8['val_ppl']:.3f}) "
        f"| test={ev_test['val_ppl']:.3f} (W4={ev_test_w4['val_ppl']:.3f}, E8={ev_test_e8['val_ppl']:.3f}) | VRAM={peak_vram:.0f} MiB",
        flush=True,
    )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def fit_4point_power_law(dense_100m: dict[str, Any], champ_100m: dict[str, Any]) -> dict[str, Any]:
    """Fit exact 4-point power-law scaling curves (`12.8M, 28.6M, 58.8M, 94.2M`) & project 300M/500M."""
    # Gather exact audited anchors from Gate 3F, Gate 5A, Gate 5M, and Gate 5P!
    # Dense 4 points: 3f_base (12.59M, 3-seed mean), 5m_med_dense (28.32M, 2-seed), 5m_lrg_dense (58.34M, 2-seed), 5p_100m_dense (93.61M, s42)
    g3f_base = [json.loads((GATE3F_DIR / f"3f_base_s{s}.json").read_text()) for s in (42, 43, 44)]
    g5a_g6 = [json.loads((GATE5A_DIR / f"5a_champ_g6_s{s}.json").read_text()) for s in (42, 43, 44)]
    g5m_med_d = [json.loads((GATE5M_DIR / f"5m_med_dense_s{s}.json").read_text()) for s in (42, 43)]
    g5m_med_c = [json.loads((GATE5M_DIR / f"5m_med_champ_g6_s{s}.json").read_text()) for s in (42, 43)]
    g5m_lrg_d = [json.loads((GATE5M_DIR / f"5m_lrg_dense_s{s}.json").read_text()) for s in (42, 43)]
    g5m_lrg_c = [json.loads((GATE5M_DIR / f"5m_lrg_champ_g6_s{s}.json").read_text()) for s in (42, 43)]

    def _mean(xs):
        return float(np.mean(xs))

    def _w4_ppl(r: dict[str, Any]) -> float:
        ptq = r["ptq"]
        return float(ptq["w4a8_all"]["val_ppl"] if "w4a8_all" in ptq else ptq["w4a8"]["val_ppl"])

    def _test_ppl(r: dict[str, Any]) -> float:
        return float(r["test_eval"]["fp32"]["val_ppl"])

    dense_pts = [
        {"tier": "12.6M (3f_base)", "active_m": round(g3f_base[0]["active_params"] / 1e6, 3),
         "val_ppl": round(_mean([r["val_ppl"] for r in g3f_base]), 3),
         "val_loss": round(_mean([r["val_loss"] for r in g3f_base]), 5),
         "w4_ppl": round(_mean([_w4_ppl(r) for r in g3f_base]), 3),
         "test_ppl": round(_mean([_test_ppl(r) for r in g3f_base]), 3)},
        {"tier": "28.3M (5m_med_dense)", "active_m": round(g5m_med_d[0]["active_params_m"], 3),
         "val_ppl": round(_mean([r["val_ppl"] for r in g5m_med_d]), 3),
         "val_loss": round(_mean([r["val_loss"] for r in g5m_med_d]), 5),
         "w4_ppl": round(_mean([_w4_ppl(r) for r in g5m_med_d]), 3),
         "test_ppl": round(_mean([_test_ppl(r) for r in g5m_med_d]), 3)},
        {"tier": "58.3M (5m_lrg_dense)", "active_m": round(g5m_lrg_d[0]["active_params_m"], 3),
         "val_ppl": round(_mean([r["val_ppl"] for r in g5m_lrg_d]), 3),
         "val_loss": round(_mean([r["val_loss"] for r in g5m_lrg_d]), 5),
         "w4_ppl": round(_mean([_w4_ppl(r) for r in g5m_lrg_d]), 3),
         "test_ppl": round(_mean([_test_ppl(r) for r in g5m_lrg_d]), 3)},
        {"tier": "93.6M (5p_100m_dense)", "active_m": round(dense_100m["active_params_m"], 3),
         "val_ppl": dense_100m["val_fp32"]["val_ppl"],
         "val_loss": dense_100m["val_fp32"]["val_loss"],
         "w4_ppl": dense_100m["val_w4a8_all"]["val_ppl"],
         "test_ppl": dense_100m["test_fp32"]["val_ppl"]},
    ]

    champ_pts = [
        {"tier": "12.8M (5a_champ_g6)", "active_m": round(g5a_g6[0]["active_params"] / 1e6, 3),
         "val_ppl": round(_mean([r["val_ppl"] for r in g5a_g6]), 3),
         "val_loss": round(_mean([r["val_loss"] for r in g5a_g6]), 5),
         "w4_ppl": round(_mean([_w4_ppl(r) for r in g5a_g6]), 3),
         "test_ppl": round(_mean([_test_ppl(r) for r in g5a_g6]), 3)},
        {"tier": "28.6M (5m_med_champ_g6)", "active_m": round(g5m_med_c[0]["active_params_m"], 3),
         "val_ppl": round(_mean([r["val_ppl"] for r in g5m_med_c]), 3),
         "val_loss": round(_mean([r["val_loss"] for r in g5m_med_c]), 5),
         "w4_ppl": round(_mean([_w4_ppl(r) for r in g5m_med_c]), 3),
         "test_ppl": round(_mean([_test_ppl(r) for r in g5m_med_c]), 3)},
        {"tier": "58.8M (5m_lrg_champ_g6)", "active_m": round(g5m_lrg_c[0]["active_params_m"], 3),
         "val_ppl": round(_mean([r["val_ppl"] for r in g5m_lrg_c]), 3),
         "val_loss": round(_mean([r["val_loss"] for r in g5m_lrg_c]), 5),
         "w4_ppl": round(_mean([_w4_ppl(r) for r in g5m_lrg_c]), 3),
         "test_ppl": round(_mean([_test_ppl(r) for r in g5m_lrg_c]), 3)},
        {"tier": "94.2M (5p_100m_champ_g6)", "active_m": round(champ_100m["active_params_m"], 3),
         "val_ppl": champ_100m["val_fp32"]["val_ppl"],
         "val_loss": champ_100m["val_fp32"]["val_loss"],
         "w4_ppl": champ_100m["val_w4a8_all"]["val_ppl"],
         "test_ppl": champ_100m["test_fp32"]["val_ppl"]},
    ]

    # Fit exact log-log power law: log(PPL) = a - b * log(N_M)  <=>  PPL(N) = C * N^{-b}
    # AND Chinchilla-style shifted power law on NLL: L(N) = L_inf + A * N^{-alpha} (profiled over L_inf grid)
    def _fit_family(pts: list[dict[str, Any]], key: str = "val_ppl") -> dict[str, Any]:
        ns = np.array([p["active_m"] for p in pts], dtype=np.float64)
        ys = np.array([p[key] for p in pts], dtype=np.float64)
        lx, ly = np.log(ns), np.log(ys)
        slope, intercept = np.polyfit(lx, ly, 1)
        b = -float(slope)
        c_coef = float(math.exp(intercept))
        pred = c_coef * (ns ** (-b))
        ss_res = float(np.sum((ly - (intercept + slope * lx)) ** 2))
        ss_tot = float(np.sum((ly - ly.mean()) ** 2))
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        max_abs_err = float(np.max(np.abs(pred - ys)))

        # Also fit L(N) = L_inf + A * N^{-alpha} via fine grid over L_inf in [2.5, min(L)-0.05]
        ls = np.log(ys)
        best_sh = (1e18, 0.0, 0.0, 0.0)
        for l_inf in np.linspace(2.2, float(ls.min()) - 0.05, 400):
            z = np.log(ls - l_inf)
            sl, ic = np.polyfit(lx, z, 1)
            if sl >= -0.01:
                continue
            l_pred = l_inf + np.exp(ic + sl * lx)
            err = float(np.sum((l_pred - ls) ** 2))
            if err < best_sh[0]:
                best_sh = (err, float(l_inf), float(math.exp(ic)), -float(sl))

        _, l_inf_b, a_sh, alpha_sh = best_sh
        proj = {}
        for target_m in (150.0, 300.0, 500.0):
            ppl_ll = c_coef * (target_m ** (-b))
            nll_sh = l_inf_b + a_sh * (target_m ** (-alpha_sh))
            proj[f"{int(target_m)}M"] = {
                "loglog_ppl": round(ppl_ll, 3),
                "shifted_nll_ppl": round(math.exp(nll_sh), 3),
            }
        return {
            "loglog_C": round(c_coef, 4),
            "loglog_exponent_b": round(b, 5),
            "loglog_r2": round(r2, 6),
            "loglog_max_abs_ppl_err": round(max_abs_err, 3),
            "shifted_L_inf": round(l_inf_b, 4),
            "shifted_A": round(a_sh, 4),
            "shifted_alpha": round(alpha_sh, 5),
            "projections_fixed_12p3m_tok": proj,
        }

    fit_dense_val = _fit_family(dense_pts, "val_ppl")
    fit_champ_val = _fit_family(champ_pts, "val_ppl")
    fit_dense_w4 = _fit_family(dense_pts, "w4_ppl")
    fit_champ_w4 = _fit_family(champ_pts, "w4_ppl")

    # Compute exact active-parameter equivalence multiplier: what Dense N_eq matches Champ(N)?
    # C_d * N_eq^{-b_d} = PPL_champ(N)  =>  N_eq = (C_d / PPL_champ)^{1 / b_d}
    equiv_mults = {}
    cd, bd = fit_dense_val["loglog_C"], fit_dense_val["loglog_exponent_b"]
    for p in champ_pts:
        n_eq = (cd / p["val_ppl"]) ** (1.0 / bd)
        equiv_mults[p["tier"]] = {
            "champ_active_m": p["active_m"],
            "dense_equiv_active_m": round(n_eq, 2),
            "active_param_multiplier": round(n_eq / p["active_m"], 2),
        }
    for tm in (300.0, 500.0):
        ppl_c = fit_champ_val["projections_fixed_12p3m_tok"][f"{int(tm)}M"]["loglog_ppl"]
        n_eq = (cd / ppl_c) ** (1.0 / bd)
        equiv_mults[f"projected_{int(tm)}M"] = {
            "champ_active_m": tm,
            "dense_equiv_active_m": round(n_eq, 1),
            "active_param_multiplier": round(n_eq / tm, 2),
        }

    return {
        "dense_points": dense_pts,
        "champ_g6_points": champ_pts,
        "fits": {
            "dense_fp32_val": fit_dense_val,
            "champ_g6_fp32_val": fit_champ_val,
            "dense_w4_all_val": fit_dense_w4,
            "champ_g6_w4_all_val": fit_champ_w4,
        },
        "active_parameter_equivalence": equiv_mults,
    }


def run_track_5p3(seed: int = 42, steps: int = 1500, overwrite: bool = False) -> dict[str, Any]:
    r_dense = train_100m_arm("5p_100m_dense", seed=seed, steps=steps, overwrite=overwrite)
    r_champ = train_100m_arm("5p_100m_champ_g6", seed=seed, steps=steps, overwrite=overwrite)

    # OOD N-gram breakdown on both val.bin & test.bin!
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    nll_d_v = np.load(str(OUT_DIR / "tmp_100m_nlls" / f"5p_100m_dense_s{seed}_val_nll.npy"))
    nll_c_v = np.load(str(OUT_DIR / "tmp_100m_nlls" / f"5p_100m_champ_g6_s{seed}_val_nll.npy"))
    nll_d_t = np.load(str(OUT_DIR / "tmp_100m_nlls" / f"5p_100m_dense_s{seed}_test_nll.npy"))
    nll_c_t = np.load(str(OUT_DIR / "tmp_100m_nlls" / f"5p_100m_champ_g6_s{seed}_test_nll.npy"))

    ood_val = _compute_ood_ngram_breakdown(train_arr, val_arr, nll_d_v, nll_c_v)
    ood_test = _compute_ood_ngram_breakdown(train_arr, test_arr, nll_d_t, nll_c_t)
    scaling_law = fit_4point_power_law(r_dense, r_champ)

    summary = {
        "seed": seed,
        "steps": steps,
        "dense_100m": {
            "active_params_m": r_dense["active_params_m"],
            "val_ppl": r_dense["val_fp32"]["val_ppl"],
            "val_w4_ppl": r_dense["val_w4a8_all"]["val_ppl"],
            "val_e8_ppl": r_dense["val_e8_4bit_all4"]["val_ppl"],
            "test_ppl": r_dense["test_fp32"]["val_ppl"],
            "test_w4_ppl": r_dense["test_w4a8_all"]["val_ppl"],
            "test_e8_ppl": r_dense["test_e8_4bit_all4"]["val_ppl"],
            "kv_8k_fp16_kib": r_dense["accounting"]["state_by_T"]["8192"]["total_state_fp16_kib"],
            "deployed_w4_mib": r_dense["deployed_bytes"]["total_w4_ram4_mib"],
        },
        "champ_g6_100m": {
            "active_params_m": r_champ["active_params_m"],
            "total_params_m": r_champ["total_params_m"],
            "val_ppl": r_champ["val_fp32"]["val_ppl"],
            "val_w4_ppl": r_champ["val_w4a8_all"]["val_ppl"],
            "val_wf_w4_ppl": r_champ["weight_fold_eval"]["val_w4a8_all"]["val_ppl"],
            "val_e8_ppl": r_champ["val_e8_4bit_all4"]["val_ppl"],
            "test_ppl": r_champ["test_fp32"]["val_ppl"],
            "test_w4_ppl": r_champ["test_w4a8_all"]["val_ppl"],
            "test_e8_ppl": r_champ["test_e8_4bit_all4"]["val_ppl"],
            "engram_on_minus_off_ppl": r_champ["engram_ablation"]["delta_on_minus_off_ppl"],
            "kv_8k_fp16_kib": r_champ["accounting"]["state_by_T"]["8192"]["total_state_fp16_kib"],
            "deployed_w4_ram4_mib": r_champ["deployed_bytes"]["total_w4_ram4_mib"],
        },
        "deltas_champ_minus_dense": {
            "val_ppl": round(r_champ["val_fp32"]["val_ppl"] - r_dense["val_fp32"]["val_ppl"], 3),
            "val_ppl_rel_pct": round(100.0 * (r_champ["val_fp32"]["val_ppl"] / r_dense["val_fp32"]["val_ppl"] - 1.0), 2),
            "val_w4_ppl": round(r_champ["val_w4a8_all"]["val_ppl"] - r_dense["val_w4a8_all"]["val_ppl"], 3),
            "val_e8_ppl": round(r_champ["val_e8_4bit_all4"]["val_ppl"] - r_dense["val_e8_4bit_all4"]["val_ppl"], 3),
            "test_ppl": round(r_champ["test_fp32"]["val_ppl"] - r_dense["test_fp32"]["val_ppl"], 3),
            "test_w4_ppl": round(r_champ["test_w4a8_all"]["val_ppl"] - r_dense["test_w4a8_all"]["val_ppl"], 3),
            "test_e8_ppl": round(r_champ["test_e8_4bit_all4"]["val_ppl"] - r_dense["test_e8_4bit_all4"]["val_ppl"], 3),
            "kv_8k_reduction_x": round(
                r_dense["accounting"]["state_by_T"]["8192"]["total_state_fp16_kib"]
                / r_champ["accounting"]["state_by_T"]["8192"]["total_state_fp16_kib"],
                2,
            ),
        },
        "ood_ngram_val": ood_val,
        "ood_ngram_test": ood_test,
        "latency_comparison": {
            "dense": r_dense["latency_4k_8k"],
            "champ_g6": r_champ["latency_4k_8k"],
        },
        "four_point_scaling_law": scaling_law,
    }
    dump_json_strict(OUT_DIR / "summary_5p3_100m_scaling.json", summary)
    print("\n=== Track 5P.3 100M Summary & 4-Point Power Law SAVED ===", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_track_5p3(seed=args.seed, steps=args.steps, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
