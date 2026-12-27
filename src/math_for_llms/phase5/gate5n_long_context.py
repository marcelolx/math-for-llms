"""Phase 5 — Gate 5N Track 5N.2a: Long-Context (`T=1024 -> 2048/4096/8192`) `28.6M` Training,
Extrapolation & Zero-Shortcut Passkey / Needle-in-a-Haystack Retrieval.

Trains controlled 2-seed (`42, 43`) iso-token (`12.29M` tok) bake-off directly at `seq_len=1024`
on WikiText-103:
  - `5n_lc_dense`: `28.32M` Full-RoPE baseline (`8L d=512 8h/2kv mlp=1536`)
  - `5n_lc_champ_g6`: `28.65M` active `2:1 SWA(W=128)-RoPE + Global-NoPE(2,5,7) + all-layer g6 +
    direct_ag + Engram L1-L2 131k x 32` (`0.94749x` strictly sub-FLOP at `T=1024`, `2.53x/2.60x`
    smaller 4K/8K KV!).

Evaluates BOTH on:
  1. Standard `T=1024` `val.bin` & disjoint `test.bin` (FP32, `W4-all`, `wfW4`, `Engram-Off`).
  2. True Long-Document Extrapolation at `T=2048 (2x)`, `T=4096 (4x)`, and `T=8192 (8x)` on
     contiguous `val.bin` and `test.bin` chunks + per-position-bin NLL (`0-1K, 1-2K, 2-4K, 4-8K`).
  3. Zero-Shortcut Passkey / Needle-in-a-Haystack Retrieval + Natural Span-Copy Induction at
     `T=1024` (ID), `T=2048 (2x)`, and `T=4096 (4x)` across 5 depths (`10%, 30%, 50%, 70%, 90%`)
     with exact **key-deranged control**!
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
    get_batch_np,
    make_optimizers_3f,
    verify_causality_and_decode_parity_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5n_configs import get_gate5n_configs

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5n"


@torch.no_grad()
def eval_long_context_extrapolation(
    model: Phase3FLM,
    arr: np.ndarray,
    token_bytes: np.ndarray,
    lengths: tuple[int, ...] = (1024, 2048, 4096, 8192),
    device: torch.device = torch.device("mps"),
    max_tokens_per_len: int = 278528,
) -> dict[str, Any]:
    """Evaluate contiguous non-overlapping chunks at T=1024, 2048, 4096, 8192 + position-bin NLL."""
    was_training = model.training
    model.eval()
    results: dict[str, Any] = {}

    for T in lengths:
        # Use uniform bs=1 for T>=2048 to stay lean on unified RAM; bs=4 for T=1024
        bs = 4 if T == 1024 else 1
        usable = min(len(arr) - 1, max_tokens_per_len)
        n_batches = usable // (bs * T)
        total_loss = 0.0
        total_toks = 0
        total_bytes = 0
        pos_nll_sum = np.zeros(T, dtype=np.float64)
        pos_cnt = 0

        for b in range(n_batches):
            base = b * bs * T
            x_np = np.stack([arr[base + k * T : base + (k + 1) * T] for k in range(bs)]).astype(np.int64)
            y_np = np.stack([arr[base + k * T + 1 : base + (k + 1) * T + 1] for k in range(bs)]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
            ce_bt = ce.view(bs, T)
            total_loss += float(ce_bt.sum().item())
            total_toks += bs * T
            total_bytes += int(token_bytes[y_np].sum())
            pos_nll_sum += ce_bt.sum(dim=0).cpu().numpy().astype(np.float64)
            pos_cnt += bs

        mean_loss = total_loss / max(1, total_toks)
        ppl = math.exp(min(30.0, mean_loss))
        bpb = (total_loss / math.log(2.0)) / max(1, total_bytes)

        # Position-binned PPL (1K intervals: 0-1K, 1-2K, 2-4K, 4-8K)
        pos_nll = pos_nll_sum / max(1, pos_cnt)
        bins: dict[str, float] = {}
        edges = [(0, 1024, "0_1k"), (1024, 2048, "1k_2k"), (2048, 4096, "2k_4k"), (4096, 8192, "4k_8k")]
        for lo, hi, lbl in edges:
            if hi <= T:
                ml = float(pos_nll[lo:hi].mean())
                bins[lbl] = round(math.exp(min(30.0, ml)), 3)

        results[f"T{T}"] = {
            "seq_len": T,
            "eval_tokens": total_toks,
            "eval_bytes": total_bytes,
            "loss": round(mean_loss, 5),
            "ppl": round(ppl, 3),
            "bpb": round(bpb, 5),
            "pos_bin_ppl": bins,
        }
        if device.type == "mps":
            torch.mps.empty_cache()

    if was_training:
        model.train()
    return results


@torch.no_grad()
def eval_niah_passkey_zero_shortcut(
    model: Phase3FLM,
    test_arr: np.ndarray,
    device: torch.device,
    context_lengths: tuple[int, ...] = (1024, 2048, 4096),
    depths: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
    trials_per_depth: int = 16,
    seed: int = 202658,
) -> dict[str, Any]:
    """Zero-Shortcut Passkey KV Retrieval & Natural Span-Copy Induction with Key-Deranged Control.

    At every context length `T in {1024, 2048, 4096}` and depth `d in {0.1, 0.3, 0.5, 0.7, 0.9}`:
      - Mode 1 (`passkey_kv`): Inserts `[K_match(4), V_passkey(4)]` (all absent from haystack!) at
        `pos_needle`, queries `K_match -> V_passkey` at end of context. Deranged control replaces
        ONLY `K_match` at `pos_needle` with `K_deranged` (keeping `V_passkey` in haystack!).
      - Mode 2 (`natural_span_copy`): Inserts natural WikiText span `[K_nat(8), V_nat(8)]` at
        `pos_needle`, queries `K_nat -> V_nat` at end. Deranged control replaces ONLY `K_nat` at
        `pos_needle` with unrelated `K_other` (keeping `V_nat` in haystack!).

    Only true long-range key->value associative retrieval yields positive `gain_nats = deranged_nll - matched_nll`
    and matched top-1 accuracy > deranged top-1 accuracy!
    """
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    n_test = len(test_arr)

    def _eval_pair_batch(
        seqs_match: list[np.ndarray],
        seqs_derang: list[np.ndarray],
        target_len: int,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
        """Score matched vs deranged pairs at the final `target_len` tokens (bs=1 for safe MPS RAM)."""
        m_nlls, d_nlls = [], []
        m_t1s, d_t1s = [], []
        m_t5s, d_t5s = [], []
        for sm, sd in zip(seqs_match, seqs_derang):
            for seq, nll_l, t1_l, t5_l in ((sm, m_nlls, m_t1s, m_t5s), (sd, d_nlls, d_t1s, d_t5s)):
                x = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0).to(device)
                y = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0).to(device)
                logits = model(x)
                # Inspect ONLY the final `target_len` target positions!
                lg_v = logits[0, -target_len:, :].float()
                y_v = y[0, -target_len:]
                ce = F.cross_entropy(lg_v, y_v, reduction="mean")
                top5 = torch.topk(lg_v, k=5, dim=-1).indices
                t1 = float((top5[:, 0] == y_v).float().mean().item())
                t5 = float((top5 == y_v.unsqueeze(-1)).any(dim=-1).float().mean().item())
                nll_l.append(float(ce.item()))
                t1_l.append(t1)
                t5_l.append(t5)
        return m_nlls, d_nlls, m_t1s, d_t1s, m_t5s, d_t5s

    out: dict[str, Any] = {}
    for T in context_lengths:
        out_T: dict[str, Any] = {"passkey_kv": {"by_depth": {}}, "natural_span_copy": {"by_depth": {}}}

        for mode_name, k_len, v_len in (("passkey_kv", 4, 4), ("natural_span_copy", 8, 8)):
            all_m_nll, all_d_nll = [], []
            all_m_t1, all_d_t1 = [], []
            all_m_t5, all_d_t5 = [], []
            lr_m_nll, lr_d_nll, lr_m_t1, lr_d_t1 = [], [], [], []  # strictly long-range (dist > 128!)

            for d in depths:
                pos_needle = int(d * (T - 64))
                pos_needle = max(16, min(pos_needle, T - 2 * (k_len + v_len) - 16))
                dist_to_query = (T - (k_len + v_len)) - pos_needle

                seqs_m, seqs_d = [], []
                for tr in range(trials_per_depth):
                    start = int(rng.integers(0, n_test - T - 256))
                    hay = test_arr[start : start + T].copy()

                    if mode_name == "passkey_kv":
                        # Sample 12 rare tokens strictly absent from this haystack!
                        hay_set = set(hay.tolist())
                        picked: list[int] = []
                        while len(picked) < 3 * k_len:
                            cand = int(rng.integers(2000, 8000))
                            if cand not in hay_set and cand not in picked:
                                picked.append(cand)
                        k_match = np.asarray(picked[:k_len], dtype=np.uint16)
                        k_derang = np.asarray(picked[k_len : 2 * k_len], dtype=np.uint16)
                        v_val = np.asarray(picked[2 * k_len : 2 * k_len + v_len], dtype=np.uint16)
                    else:
                        # Natural disjoint spans from elsewhere in test.bin
                        span_pos = (start + T + 512 + tr * 97) % (n_test - 64)
                        span_other = (span_pos + 10007) % (n_test - 64)
                        k_match = test_arr[span_pos : span_pos + k_len].copy()
                        v_val = test_arr[span_pos + k_len : span_pos + k_len + v_len].copy()
                        k_derang = test_arr[span_other : span_other + k_len].copy()

                    sm = hay.copy()
                    sm[pos_needle : pos_needle + k_len] = k_match
                    sm[pos_needle + k_len : pos_needle + k_len + v_len] = v_val
                    sm[T - (k_len + v_len) : T - v_len] = k_match
                    sm[T - v_len : T] = v_val

                    sd = sm.copy()
                    sd[pos_needle : pos_needle + k_len] = k_derang  # ONLY derange the key at the needle!

                    seqs_m.append(sm)
                    seqs_d.append(sd)

                mn, dn, mt1, dt1, mt5, dt5 = _eval_pair_batch(seqs_m, seqs_d, target_len=v_len)
                m_mean = float(np.mean(mn))
                d_mean = float(np.mean(dn))
                out_T[mode_name]["by_depth"][f"d{int(d*100):02d}"] = {
                    "depth": d,
                    "needle_to_query_dist": int(dist_to_query),
                    "outside_swa128": bool(dist_to_query > 128),
                    "matched_nll": round(m_mean, 4),
                    "deranged_nll": round(d_mean, 4),
                    "retrieval_gain_nats": round(d_mean - m_mean, 4),
                    "matched_top1_pct": round(100.0 * float(np.mean(mt1)), 2),
                    "deranged_top1_pct": round(100.0 * float(np.mean(dt1)), 2),
                    "matched_top5_pct": round(100.0 * float(np.mean(mt5)), 2),
                    "deranged_top5_pct": round(100.0 * float(np.mean(dt5)), 2),
                }
                all_m_nll.extend(mn)
                all_d_nll.extend(dn)
                all_m_t1.extend(mt1)
                all_d_t1.extend(dt1)
                all_m_t5.extend(mt5)
                all_d_t5.extend(dt5)
                if dist_to_query > 128:
                    lr_m_nll.extend(mn)
                    lr_d_nll.extend(dn)
                    lr_m_t1.extend(mt1)
                    lr_d_t1.extend(dt1)

            out_T[mode_name]["overall"] = {
                "matched_nll": round(float(np.mean(all_m_nll)), 4),
                "deranged_nll": round(float(np.mean(all_d_nll)), 4),
                "retrieval_gain_nats": round(float(np.mean(all_d_nll) - np.mean(all_m_nll)), 4),
                "matched_top1_pct": round(100.0 * float(np.mean(all_m_t1)), 2),
                "deranged_top1_pct": round(100.0 * float(np.mean(all_d_t1)), 2),
                "matched_top5_pct": round(100.0 * float(np.mean(all_m_t5)), 2),
                "deranged_top5_pct": round(100.0 * float(np.mean(all_d_t5)), 2),
            }
            out_T[mode_name]["long_range_gt_128"] = {
                "matched_nll": round(float(np.mean(lr_m_nll)), 4),
                "deranged_nll": round(float(np.mean(lr_d_nll)), 4),
                "retrieval_gain_nats": round(float(np.mean(lr_d_nll) - np.mean(lr_m_nll)), 4),
                "matched_top1_pct": round(100.0 * float(np.mean(lr_m_t1)), 2),
                "deranged_top1_pct": round(100.0 * float(np.mean(lr_d_t1)), 2),
            }

        out[f"T{T}"] = out_T
        if device.type == "mps":
            torch.mps.empty_cache()

    if was_training:
        model.train()
    return out


def run_long_context_arm(
    arm: str,
    seed: int,
    steps: int = 1500,
    batch_size: int = 4,
    grad_accum: int = 2,
    eval_every: int = 500,
    out_dir: Path = OUT_DIR,
    save_fp16_audit_ckpt: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    run_name = f"{arm}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists() and not overwrite:
        print(f"[Skip existing LC] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    cfg = get_gate5n_configs()[arm]
    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)
    eval_bs = 4

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, seed)

    verify_init = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:init", seq_len=128,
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
    data_rng = np.random.default_rng(seed + 1024)

    warmup = max(50, int(0.05 * steps))
    total_toks = steps * batch_size * grad_accum * cfg.seq_len

    print(
        f"\n[LC Run: {run_name}] dev={device} T={cfg.seq_len} W={cfg.swa_window} arch={cfg.arch} "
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
            mb = 0 if step == steps else 16
            ev = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, eval_bs, device, max_batches=mb)
            sync_device(device)
            dt = time.perf_counter() - t_start
            toks = step * batch_size * grad_accum * cfg.seq_len
            tps = toks / max(1e-6, dt)
            avg_tr = running_loss / max(1, (step - (history[-1]["step"] if history else 0)))
            running_loss = 0.0
            history.append({
                "step": step,
                "tokens": toks,
                "train_loss": round(avg_tr, 4),
                "val_loss": ev["val_loss"],
                "val_ppl": ev["val_ppl"],
                "val_bpb": ev["val_bpb"],
                "sec": round(dt, 1),
                "tok_s": round(tps, 0),
            })
            print(
                f"  step {step:4d}/{steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| T1024 val_ppl={ev['val_ppl']:6.3f} (bpb={ev['val_bpb']:.5f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    total_sec = time.perf_counter() - t_start
    peak_vram = get_peak_vram_mib(device)

    del opt_dense, opt_sparse
    if device.type == "mps":
        torch.mps.empty_cache()

    # Causality at T=1024 + sequential decode parity across 3 SWA(128) wraps (T=384) + weight fold
    verify_trained = verify_causality_and_decode_parity_3f(
        model, device, label=f"{run_name}:trained", seq_len=384,
        check_cpu_offload=True, check_weight_fold=True,
    )

    # Standard T=1024 val.bin & test.bin PTQ suite
    ptq_modes = ("none", "w4a8_ram8", "w4a8_all", "e8_4bit_all4") if cfg.use_engram else ("none", "w4a8", "e8_4bit")
    ptq_val = evaluate_all_ptq(model, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device, modes=ptq_modes)
    ptq_test = evaluate_all_ptq(model, test_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device, modes=("none", "w4a8_all" if cfg.use_engram else "w4a8"))

    wf_eval: dict[str, Any] = {}
    if cfg.use_direct_ag:
        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
        wf_eval = evaluate_all_ptq(m_wf, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device, modes=("none", "w4a8_all"))
        del m_wf
        if device.type == "mps":
            torch.mps.empty_cache()

    engram_ablation: dict[str, Any] = {}
    if cfg.use_engram:
        ev_off = eval_val_full(model, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=eval_bs, device=device, forward_kwargs={"engram_enabled": False})
        engram_ablation = {
            "engram_on_ppl": ptq_val["none"]["val_ppl"],
            "engram_off_ppl": ev_off["val_ppl"],
            "delta_on_minus_off_ppl": round(ptq_val["none"]["val_ppl"] - ev_off["val_ppl"], 3),
        }

    # Long-Context Extrapolation T=1024 -> 2048 -> 4096 -> 8192 on BOTH val.bin and test.bin!
    print(f"  [Extrapolation T=1024->8192 {run_name}] Evaluating val.bin & test.bin...", flush=True)
    extrap_val = eval_long_context_extrapolation(model, val_arr, token_bytes, lengths=(1024, 2048, 4096, 8192), device=device)
    extrap_test = eval_long_context_extrapolation(model, test_arr, token_bytes, lengths=(1024, 2048, 4096, 8192), device=device)
    print(
        f"    val  PPL: 1K={extrap_val['T1024']['ppl']:.3f} | 2K={extrap_val['T2048']['ppl']:.3f} "
        f"| 4K={extrap_val['T4096']['ppl']:.3f} | 8K={extrap_val['T8192']['ppl']:.3f}\n"
        f"    test PPL: 1K={extrap_test['T1024']['ppl']:.3f} | 2K={extrap_test['T2048']['ppl']:.3f} "
        f"| 4K={extrap_test['T4096']['ppl']:.3f} | 8K={extrap_test['T8192']['ppl']:.3f}",
        flush=True,
    )

    # Zero-Shortcut Passkey / NIAH Retrieval + Natural Span-Copy Induction at T=1024 / 2048 / 4096!
    print(f"  [Zero-Shortcut Passkey / NIAH {run_name}] Evaluating T=1024, 2048, 4096...", flush=True)
    niah = eval_niah_passkey_zero_shortcut(
        model, test_arr, device=device, context_lengths=(1024, 2048, 4096),
        depths=(0.1, 0.3, 0.5, 0.7, 0.9), trials_per_depth=16, seed=202658,
    )
    for Tk in ("T1024", "T2048", "T4096"):
        pk = niah[Tk]["passkey_kv"]["long_range_gt_128"]
        ns = niah[Tk]["natural_span_copy"]["long_range_gt_128"]
        print(
            f"    {Tk} (dist>128): Passkey gain={pk['retrieval_gain_nats']:+.3f} nats (top1 {pk['matched_top1_pct']:.1f}% vs {pk['deranged_top1_pct']:.1f}%) "
            f"| SpanCopy gain={ns['retrieval_gain_nats']:+.3f} nats (top1 {ns['matched_top1_pct']:.1f}% vs {ns['deranged_top1_pct']:.1f}%)",
            flush=True,
        )

    if save_fp16_audit_ckpt:
        ckpt_dir = out_dir / "tmp_audit_ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        audit_ckpt = ckpt_dir / f"{run_name}_fp16.pt"
        sd16 = {k: v.detach().to("cpu", dtype=torch.float16) for k, v in model.state_dict().items()}
        torch.save({"config": asdict(cfg), "state_dict_fp16": sd16}, str(audit_ckpt))
        print(f"  [Audit/Kernel FP16 ckpt saved] {audit_ckpt} ({audit_ckpt.stat().st_size / 1048576:.1f} MiB)", flush=True)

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
        "deployed_bytes": deployed,
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "total_tokens": total_toks,
        "accounting": acct,
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_vram_mib": peak_vram,
        "verify_init": verify_init,
        "verify_trained": verify_trained,
        "val_ppl_T1024": ptq_val["none"]["val_ppl"],
        "test_ppl_T1024": ptq_test["none"]["val_ppl"],
        "ptq_val_T1024": ptq_val,
        "ptq_test_T1024": ptq_test,
        "weight_fold_eval_T1024": wf_eval,
        "engram_ablation_T1024": engram_ablation,
        "extrapolation_val": extrap_val,
        "extrapolation_test": extrap_test,
        "niah_zero_shortcut": niah,
        "arch_diag": model.arch_diagnostics(),
        "history": history,
    }
    dump_json_strict(out_file, res)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--save-fp16-audit-ckpt", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_long_context_arm(
        arm=args.arm,
        seed=args.seed,
        steps=args.steps,
        save_fp16_audit_ckpt=args.save_fp16_audit_ckpt,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
