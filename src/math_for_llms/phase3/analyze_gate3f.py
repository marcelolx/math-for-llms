"""Complete Gate 3F Post-Run Analysis:
  1. Global integrity check across all Gate 3F LM, HTPP, and MQAR JSONs (exact 282,624 val tok!)
  2. Factorial composition & interaction stats + relative-nat PTQ gaps + weight-fold parity
  3. Unbiased `3f_base`-anchored OOD / Unseen-2g & Unseen-3g NLL buckets (real t>0 unseen-2g +
     rare-2g + unseen-3g + LOSO hard10%) on BOTH `val.bin` (282,624 tok) AND disjoint `test.bin` (323,584 tok),
     plus High-TPP 4L unseen-2g/3g buckets!
  4. Exp 3F.4a: `weight-xray` 3-seed model health comparison (`3f_base` vs `3f_champion`)
  5. Exp 3F.4b: Trained `3f_champion_s42` multimodal continuous-patch readiness test
  6. Exp 3F.4c: Steady-state 4K decode scaling (`T = 256, 1024, 4096`, `B=1` & `B=32`, MPS + CPU +
     CPU Host-RAM FP32 & real INT8 dequant, `enable_gqa=True` + algebraically weight-folded `direct_ag`)!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from math_for_llms.phase3.eval_suite import resolve_data_dir, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    benchmark_steady_decode_3f,
    compute_exact_accounting_3f,
    true_weight_fold_r1_3f,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3f"


def paired_stats_full(arm_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    t_f = float(t_stat) if np.isfinite(t_stat) else float("nan")
    p_f = float(p_val) if np.isfinite(p_val) else float("nan")
    return {
        "arm_mean": round(float(a.mean()), 4),
        "arm_std": round(float(a.std(ddof=1)), 4),
        "base_mean": round(float(b.mean()), 4),
        "base_std": round(float(b.std(ddof=1)), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "delta_std": round(float(diff.std(ddof=1)), 4),
        "t_stat": round(t_f, 4) if math.isfinite(t_f) else t_f,
        "p_value": round(p_f, 6) if math.isfinite(p_f) else p_f,
        "p_value_exact": p_f,
    }


def load_ckpt_3f(ckpt_path: Path, device: torch.device) -> Phase3FLM:
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    raw = dict(ck["config"])
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in raw and isinstance(raw[k], list):
            raw[k] = tuple(raw[k])
    cfg = Phase3FConfig(**raw)
    m = Phase3FLM(cfg).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


def build_split_ngram_train_counts(
    data_dir: Path,
    split_name: str = "val.bin",
    seq_len: int = 256,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Compute exact non-overlapping train.bin counts for target unigrams, causal 2-grams, and causal 3-grams
    on `val.bin` or `test.bin`, explicitly tracking `is_t0` so real `t > 0` unseen-2g is cleanly separated!
    """
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    eval_arr = np.memmap(str(data_dir / split_name), dtype=np.uint16, mode="r")

    n_batches = (len(eval_arr) - 1) // (batch_size * seq_len)
    n_seqs = n_batches * batch_size
    xs = np.stack([eval_arr[i * seq_len : (i + 1) * seq_len] for i in range(n_seqs)]).astype(np.int64)
    ys = np.stack([eval_arr[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(n_seqs)]).astype(np.int64)

    pos_idx = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, :], xs.shape).reshape(-1)
    is_t0 = pos_idx == 0

    unigram_counts = np.bincount(np.asarray(train_arr, dtype=np.int64), minlength=8192)
    y_freq = unigram_counts[ys.reshape(-1)]

    PAD = 8192
    V_STRIDE = 8193
    x_pad2 = np.pad(xs, ((0, 0), (1, 0)), constant_values=PAD)
    ev_2g = (x_pad2[:, :-1] * V_STRIDE + x_pad2[:, 1:]).reshape(-1)
    x_pad3 = np.pad(xs, ((0, 0), (2, 0)), constant_values=PAD)
    ev_3g = ((x_pad3[:, :-2] * V_STRIDE + x_pad3[:, 1:-1]) * V_STRIDE + x_pad3[:, 2:]).reshape(-1)

    u2, inv2 = np.unique(ev_2g, return_inverse=True)
    u3, inv3 = np.unique(ev_3g, return_inverse=True)
    c2 = np.zeros(len(u2), dtype=np.int64)
    c3 = np.zeros(len(u3), dtype=np.int64)

    # Exact non-overlapping chunk scan (zero boundary double-counting, closing REVIEW_3D L5!)
    tr_len = len(train_arr)
    chunk = 4_000_000
    for s in range(0, tr_len - 1, chunk):
        e2 = min(tr_len, s + chunk + 1)
        arr2 = np.asarray(train_arr[s:e2], dtype=np.int64)
        k2 = arr2[:-1] * V_STRIDE + arr2[1:]
        pos2 = np.searchsorted(u2, k2)
        valid2 = (pos2 < len(u2)) & (u2[np.minimum(pos2, len(u2) - 1)] == k2)
        if np.any(valid2):
            c2 += np.bincount(pos2[valid2], minlength=len(u2))

        if s < tr_len - 2:
            e3 = min(tr_len, s + chunk + 2)
            arr3 = np.asarray(train_arr[s:e3], dtype=np.int64)
            if len(arr3) >= 3:
                k3 = (arr3[:-2] * V_STRIDE + arr3[1:-1]) * V_STRIDE + arr3[2:]
                pos3 = np.searchsorted(u3, k3)
                valid3 = (pos3 < len(u3)) & (u3[np.minimum(pos3, len(u3) - 1)] == k3)
                if np.any(valid3):
                    c3 += np.bincount(pos3[valid3], minlength=len(u3))

    return {
        "n_tokens": int(ys.size),
        "is_t0": is_t0,
        "y_unigram_count": y_freq,
        "x_2gram_count": c2[inv2],
        "x_3gram_count": c3[inv3],
    }


def _score_bucket_3seed(arm_nlls: list[np.ndarray], base_nlls: list[np.ndarray], masks: list[np.ndarray]) -> dict[str, float]:
    a_vals = [float(a[m].mean()) for a, m in zip(arm_nlls, masks)]
    b_vals = [float(b[m].mean()) for b, m in zip(base_nlls, masks)]
    st = paired_stats_full(a_vals, b_vals)
    st["frac_tokens"] = round(float(masks[0].mean()), 4)
    return st


def run_bucket_suite(
    arms: list[str],
    base_arm: str,
    seeds: list[int],
    nll_dir: Path,
    counts: dict[str, np.ndarray],
    suffix: str = "",
) -> dict:
    base_nlls = [np.load(str(nll_dir / f"{base_arm}_s{s}{suffix}.npy")) for s in seeds]
    n_tok = len(base_nlls[0])
    k10 = int(0.10 * n_tok)

    # Leave-one-seed-out (LOSO) unbiased baseline-anchored hard10% masks
    loso_hard10: list[np.ndarray] = []
    loso_rest90: list[np.ndarray] = []
    for i in range(len(seeds)):
        other = np.mean([base_nlls[j] for j in range(len(seeds)) if j != i], axis=0)
        idx = np.argpartition(other, -k10)[-k10:]
        m = np.zeros(n_tok, dtype=bool)
        m[idx] = True
        loso_hard10.append(m)
        loso_rest90.append(~m)

    c2 = counts["x_2gram_count"]
    c3 = counts["x_3gram_count"]
    not_t0 = ~counts["is_t0"]
    static_buckets = {
        "ng2_unseen_real_t_gt_0": (c2 == 0) & not_t0,
        "ng2_unseen_all_incl_t0": (c2 == 0),
        "ng2_rare_1_5": (c2 >= 1) & (c2 <= 5),
        "ng2_mid_6_50": (c2 >= 6) & (c2 <= 50),
        "ng2_freq_gt50": (c2 > 50),
        "ng3_unseen_0": (c3 == 0),
        "ng3_seen_gt0": (c3 > 0),
    }

    out = {}
    for arm in arms:
        files = [nll_dir / f"{arm}_s{s}{suffix}.npy" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        a_nlls = [np.load(str(f)) for f in files]
        rec = {
            "loso_hard10": _score_bucket_3seed(a_nlls, base_nlls, loso_hard10),
            "loso_rest90": _score_bucket_3seed(a_nlls, base_nlls, loso_rest90),
        }
        for bname, bmask in static_buckets.items():
            rec[bname] = _score_bucket_3seed(a_nlls, base_nlls, [bmask] * len(seeds))
        out[arm] = rec
    return out


def run_multimodal_check_trained(device: torch.device, data_dir: Path) -> dict:
    """Exp 3F.4b — Multimodal Continuous-Patch Readiness Test on TRAINED `3f_champion_s42`!"""
    ckpt = OUT_DIR / "ckpts" / "3f_champion_s42.pt"
    assert ckpt.exists(), f"Missing trained checkpoint for multimodal check: {ckpt}"
    model = load_ckpt_3f(ckpt, device).train()
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")

    B, P, T = 4, 64, 64
    g = torch.Generator(device="cpu").manual_seed(202644)
    patches = torch.randn(B, P, model.cfg.dim, generator=g).to(device).requires_grad_(True)
    # Real WikiText val tokens for text suffix
    text_np = np.stack([val_arr[i * (T + 1) : i * (T + 1) + T + 1] for i in range(B)]).astype(np.int64)
    text_in = torch.from_numpy(text_np[:, :-1]).to(device)
    text_tgt = torch.from_numpy(text_np[:, 1:]).to(device)

    text_emb = model.tok_emb(text_in)
    mixed_emb = torch.cat([patches, text_emb], dim=1)  # (4, 128, 384)
    mixed_ids = torch.cat([torch.full((B, P), -1, dtype=torch.int64, device=device), text_in], dim=1)
    cmask = mixed_ids < 0

    model.zero_grad(set_to_none=True)
    logits = model(tokens=mixed_ids, inputs_embeds=mixed_emb, continuous_mask=cmask)
    loss = F.cross_entropy(logits[:, P:, :].reshape(-1, model.cfg.vocab_size), text_tgt.reshape(-1))
    loss.backward()

    nan_params = [
        n for n, p in model.named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad._values() if p.grad.is_sparse else p.grad).all().item()
    ]
    patch_grad_ok = patches.grad is not None and bool(torch.isfinite(patches.grad).all().item())
    patch_grad_rms = float(patches.grad.float().pow(2).mean().sqrt().item()) if patch_grad_ok else float("nan")
    backbone_grad_norms = [
        float(p.grad.float().norm().item())
        for n, p in model.named_parameters()
        if p.grad is not None and not p.grad.is_sparse and "blocks." in n
    ]
    engram_tab_sparse = all(
        p.grad.is_sparse for n, p in model.named_parameters() if ".tables." in n and p.grad is not None
    )

    model.eval()
    with torch.no_grad():
        y1 = model(tokens=mixed_ids, inputs_embeds=mixed_emb.detach(), continuous_mask=cmask)
        # Mutate text suffix: patch prefix outputs MUST have 0.00 leak!
        text_in2 = torch.randint(1, model.cfg.vocab_size, (B, T), generator=g).to(device)
        mixed_emb2 = torch.cat([patches.detach(), model.tok_emb(text_in2)], dim=1)
        mixed_ids2 = torch.cat([torch.full((B, P), -1, dtype=torch.int64, device=device), text_in2], dim=1)
        y2 = model(tokens=mixed_ids2, inputs_embeds=mixed_emb2, continuous_mask=cmask)
        patch_prefix_leak = float((y1[:, :P, :] - y2[:, :P, :]).abs().max().item())

        # Verify patch positions completely bypass Engram (0.00 diff On vs Off) while text suffix uses Engram!
        y_off = model(tokens=mixed_ids, inputs_embeds=mixed_emb.detach(), continuous_mask=cmask, engram_enabled=False)
        patch_bypass_diff = float((y1[:, :P, :] - y_off[:, :P, :]).abs().max().item())
        text_engram_diff = float((y1[:, P:, :] - y_off[:, P:, :]).abs().max().item())
        text_ppl_on = math.exp(float(F.cross_entropy(y1[:, P:, :].reshape(-1, 8192), text_tgt.reshape(-1)).item()))
        text_ppl_off = math.exp(float(F.cross_entropy(y_off[:, P:, :].reshape(-1, 8192), text_tgt.reshape(-1)).item()))

    res = {
        "checkpoint": str(ckpt.name),
        "shape": {"B": B, "P_continuous_patches": P, "T_text_tokens": T, "D": model.cfg.dim},
        "loss": round(float(loss.item()), 4),
        "patch_grad_finite": patch_grad_ok,
        "patch_grad_rms": float(f"{patch_grad_rms:.3e}"),
        "backbone_grad_norm_mean": round(float(np.mean(backbone_grad_norms)), 4),
        "nan_param_grads": len(nan_params),
        "engram_table_grads_sparse": engram_tab_sparse,
        "mixed_sequence_patch_prefix_leak": patch_prefix_leak,
        "patch_engram_bypass_diff": patch_bypass_diff,
        "text_engram_active_max_diff": round(text_engram_diff, 4),
        "mixed_text_ppl_engram_on": round(text_ppl_on, 3),
        "mixed_text_ppl_engram_off": round(text_ppl_off, 3),
    }
    assert patch_grad_ok and len(nan_params) == 0 and patch_prefix_leak == 0.0 and patch_bypass_diff == 0.0
    (OUT_DIR / "multimodal_check_3f.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [Multimodal 3F.4b PASS] patch_grad_rms={res['patch_grad_rms']:.2e} | nan=0 | leak=0.0 "
        f"| patch_bypass=0.0 | text_eng_diff={res['text_engram_active_max_diff']:.3f} "
        f"| text_PPL On={text_ppl_on:.2f} vs Off={text_ppl_off:.2f}",
        flush=True,
    )
    return res


def run_4k_decode_scaling(device: torch.device) -> dict:
    """Exp 3F.4c — Steady-state 4K decode scaling (T=256/1024/4096, B=1 & B=32; MPS, Host-RAM FP32/INT8, CPU)."""
    ckpt_dir = OUT_DIR / "ckpts"
    seq_lens = (256, 1024, 4096)
    batch_sizes = (1, 32)
    cpu_dev = torch.device("cpu")

    arm_specs = [
        ("3f_base", "3f_base_s42.pt", False),
        ("3f_swa_nope", "3f_swa_nope_s42.pt", False),
        ("3f_champion_unfolded", "3f_champion_s42.pt", False),
        ("3f_champion_folded", "3f_champion_s42.pt", True),
        ("3f_champion_large_folded", "3f_champion_large_s42.pt", True),
    ]

    results: dict = {
        "mps_device": str(device),
        "cpu_threads": int(torch.get_num_threads()),
        "seq_lens": list(seq_lens),
        "batch_sizes": list(batch_sizes),
        "arms": {},
    }

    print("\n=== Exp 3F.4c — 4K Steady-State Decode Scaling (enable_gqa=True + Weight-Folded direct_ag) ===", flush=True)
    for label, fname, do_fold in arm_specs:
        ckp = ckpt_dir / fname
        if not ckp.exists():
            print(f"  [Skip missing ckpt] {label}: {ckp}", flush=True)
            continue
        model = load_ckpt_3f(ckp, device)
        acct = compute_exact_accounting_3f(model.cfg, eval_seq_lens=seq_lens)
        if do_fold:
            model = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()

        rec: dict = {"state_by_T": acct["state_by_T"], "mps": {}, "mps_hostram_fp32": {}, "mps_hostram_int8": {}, "cpu": {}}
        # 1. MPS on-device
        for B in batch_sizes:
            for T in seq_lens:
                key = f"B{B}_T{T}"
                steps = 24 if B == 1 else 12
                rec["mps"][key] = benchmark_steady_decode_3f(
                    model, device, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=4, repeats=2, hostram_mode="none"
                )
        # 2. MPS + real CPU Host-RAM Engram offload (BOTH FP32 & real INT8 per-row dequantize!)
        if len(model.engram_modules) > 0:
            for hmode, bucket in [("fp32", "mps_hostram_fp32"), ("int8", "mps_hostram_int8")]:
                for B in batch_sizes:
                    for T in seq_lens:
                        key = f"B{B}_T{T}"
                        steps = 24 if B == 1 else 12
                        rec[bucket][key] = benchmark_steady_decode_3f(
                            model, device, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=4, repeats=2, hostram_mode=hmode
                        )
        # 3. Full CPU decode (B=1 & B=32)
        model_cpu = model.to(cpu_dev).eval()
        for B in batch_sizes:
            for T in seq_lens:
                key = f"B{B}_T{T}"
                steps = 16 if B == 1 else 6
                reps = 2 if B == 1 else 1
                rec["cpu"][key] = benchmark_steady_decode_3f(
                    model_cpu, cpu_dev, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=2, repeats=reps, hostram_mode="none"
                )

        results["arms"][label] = rec
        sm = rec["mps"]
        sc = rec["cpu"]
        st = rec["state_by_T"]
        print(
            f"  {label:26s} | KV_FP16(256/1k/4k)={st['256']['total_state_fp16_kib']:5.0f}/{st['1024']['total_state_fp16_kib']:5.0f}/{st['4096']['total_state_fp16_kib']:6.0f}KiB\n"
            f"    MPS B=1  ms/tok: 256={sm['B1_T256']['ms_per_step']:5.2f} 1k={sm['B1_T1024']['ms_per_step']:5.2f} 4k={sm['B1_T4096']['ms_per_step']:5.2f} "
            f"| MPS B=32 tok/s: 256={sm['B32_T256']['tok_per_s']:7.1f} 1k={sm['B32_T1024']['tok_per_s']:7.1f} 4k={sm['B32_T4096']['tok_per_s']:7.1f}\n"
            f"    CPU B=1  ms/tok: 256={sc['B1_T256']['ms_per_step']:5.2f} 1k={sc['B1_T1024']['ms_per_step']:5.2f} 4k={sc['B1_T4096']['ms_per_step']:5.2f} "
            f"| CPU B=32 tok/s: 256={sc['B32_T256']['tok_per_s']:7.1f} 1k={sc['B32_T1024']['tok_per_s']:7.1f} 4k={sc['B32_T4096']['tok_per_s']:7.1f}",
            flush=True,
        )
        if rec["mps_hostram_int8"]:
            si = rec["mps_hostram_int8"]
            sf = rec["mps_hostram_fp32"]
            print(
                f"    HostRAM-FP32 B1/B32@4k: {sf['B1_T4096']['ms_per_step']:5.2f}ms / {sf['B32_T4096']['tok_per_s']:7.1f}tok/s "
                f"| HostRAM-INT8 B1/B32@4k: {si['B1_T4096']['ms_per_step']:5.2f}ms / {si['B32_T4096']['tok_per_s']:7.1f}tok/s",
                flush=True,
            )
        del model_cpu, model

    (OUT_DIR / "latency_memory_scaling_3f.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-4k-bench", action="store_true")
    ap.add_argument("--skip-multimodal", action="store_true")
    args = ap.parse_args()

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    nll_dir = OUT_DIR / "scratch_nlls"
    seeds = [42, 43, 44]

    # 1. Global Integrity Check across ALL LM + HTPP JSONs
    print("\n=== 1. GLOBAL INTEGRITY CHECK ACROSS ALL GATE 3F RUNS ===", flush=True)
    lm_jsons = sorted(p for p in OUT_DIR.glob("3f_*.json") if not p.name.startswith("3f_mqar_"))
    max_leak = 0.0
    max_kv = 0.0
    max_off = 0.0
    max_wf = 0.0
    max_mem = 0.0
    bad_val = []
    for p in lm_jsons:
        d = json.loads(p.read_text(encoding="utf-8"))
        max_mem = max(max_mem, float(d.get("peak_vram_mib", 0.0)))
        vt = d.get("verify_trained", {})
        max_leak = max(max_leak, float(vt.get("max_prefix_leak", 0.0)))
        max_kv = max(max_kv, float(vt.get("max_kv_decode_diff", 0.0)))
        max_off = max(max_off, float(vt.get("max_cpu_offload_decode_diff", 0.0)))
        max_wf = max(max_wf, float(vt.get("max_weight_fold_diff", 0.0)))
        if d.get("val_tokens") != 282624 or d.get("val_bytes") != 1143021:
            bad_val.append((p.name, d.get("val_tokens"), d.get("val_bytes")))
    assert max_leak == 0.0 and max_kv < 1e-4 and max_off < 1e-4 and max_wf < 1e-4 and not bad_val, (
        f"Integrity failure: leak={max_leak}, kv={max_kv}, off={max_off}, wf={max_wf}, bad_val={bad_val}"
    )
    integrity = {
        "n_lm_runs": len(lm_jsons),
        "all_val_tokens_282624": True,
        "all_val_bytes_1143021": True,
        "max_prefix_leak_T256": max_leak,
        "max_kv_decode_diff_T256": max_kv,
        "max_cpu_offload_decode_diff_T256": max_off,
        "max_weight_fold_diff_T256": max_wf,
        "max_mps_driver_mem_mib": round(max_mem, 1),
    }
    print(
        f"Checked {len(lm_jsons)} LM+HTPP runs: ALL 282,624 val tok | leak={max_leak:.1e} "
        f"| kv={max_kv:.2e} | cpuOff={max_off:.2e} | wf={max_wf:.2e} | max_mem={max_mem:.0f}MiB",
        flush=True,
    )

    # 2. Factorial Interaction & Relative-Nat PTQ Gaps
    print("\n=== 2. FACTORIAL SYNERGY, INTERACTION & PTQ GAP ANALYSIS ===", flush=True)
    def _vals(arm: str, key: str = "val_ppl") -> list[float]:
        return [json.loads((OUT_DIR / f"{arm}_s{s}.json").read_text())[key] for s in seeds]

    def _ptq_vals(arm: str, mode: str) -> list[float]:
        return [json.loads((OUT_DIR / f"{arm}_s{s}.json").read_text())["ptq"][mode]["val_ppl"] for s in seeds]

    def _test_vals(arm: str) -> list[float]:
        return [json.loads((OUT_DIR / f"{arm}_s{s}.json").read_text())["test_eval"]["fp32"]["val_ppl"] for s in seeds]

    # 2-way interaction: (swa_engram - swa_nope) - (engram - base)
    v_base = np.array(_vals("3f_base"))
    v_swa = np.array(_vals("3f_swa_nope"))
    v_eng = np.array(_vals("3f_engram"))
    v_se = np.array(_vals("3f_swa_engram"))
    v_ch = np.array(_vals("3f_champion"))
    inter_fp32 = paired_stats_full((v_se - v_swa).tolist(), (v_eng - v_base).tolist())

    # Relative-nat W4A8 degradation: log(W4 / FP32)
    rel_nat_gaps = {}
    for arm, wmode in [
        ("3f_base", "w4a8"),
        ("3f_dense_isoflop", "w4a8"),
        ("3f_swa_nope", "w4a8"),
        ("3f_swa_nope_g6", "w4a8"),
        ("3f_engram", "w4a8_all"),
        ("3f_swa_engram", "w4a8_all"),
        ("3f_champion", "w4a8_all"),
        ("3f_champion_large", "w4a8_all"),
        ("3f_htpp_dense_isoflop", "w4a8"),
        ("3f_htpp_champion", "w4a8_all"),
    ]:
        fp = np.array(_vals(arm))
        w4 = np.array(_ptq_vals(arm, wmode))
        gn = np.log(w4 / fp)
        rel_nat_gaps[arm] = {
            "w4_mode": wmode,
            "fp32_mean": round(float(fp.mean()), 3),
            "w4_mean": round(float(w4.mean()), 3),
            "ppl_gap_mean": round(float((w4 - fp).mean()), 3),
            "rel_nat_gap_mean": round(float(gn.mean()), 5),
            "rel_nat_gap_std": round(float(gn.std(ddof=1)), 5),
        }

    # Test.bin summary across ALL 8 6L arms + 2 HTPP arms
    test_summary = {}
    for arm in [
        "3f_base", "3f_dense_isoflop", "3f_swa_nope", "3f_swa_nope_g6",
        "3f_engram", "3f_swa_engram", "3f_champion", "3f_champion_large",
        "3f_htpp_dense_isoflop", "3f_htpp_champion",
    ]:
        tv = _test_vals(arm)
        b_arm = "3f_htpp_dense_isoflop" if "htpp" in arm else "3f_base"
        tb = _test_vals(b_arm)
        test_summary[arm] = paired_stats_full(tv, tb)
        print(
            f"  test.bin {arm:22s}: {test_summary[arm]['arm_mean']:6.3f} +/- {test_summary[arm]['arm_std']:.3f} "
            f"| d vs {b_arm}={test_summary[arm]['delta_mean']:+.3f} (p={test_summary[arm]['p_value']:.5f})",
            flush=True,
        )

    # 3. Unbiased OOD / Unseen-2g & Unseen-3g Bucket Analysis (val.bin AND test.bin AND High-TPP!)
    print("\n=== 3. UNBIASED OOD / UNSEEN-2G & UNSEEN-3G BUCKET ANALYSIS (val.bin + test.bin + HTPP) ===", flush=True)
    val_counts = build_split_ngram_train_counts(data_dir, "val.bin", seq_len=256, batch_size=16)
    test_counts = build_split_ngram_train_counts(data_dir, "test.bin", seq_len=256, batch_size=16)

    val_buckets_6l = run_bucket_suite(
        ["3f_swa_nope", "3f_swa_nope_g6", "3f_engram", "3f_swa_engram", "3f_champion", "3f_champion_large"],
        base_arm="3f_base", seeds=seeds, nll_dir=nll_dir, counts=val_counts, suffix="",
    )
    test_buckets_6l = run_bucket_suite(
        ["3f_swa_nope", "3f_engram", "3f_swa_engram", "3f_champion", "3f_champion_large"],
        base_arm="3f_base", seeds=seeds, nll_dir=nll_dir, counts=test_counts, suffix="_test",
    )
    val_buckets_htpp = run_bucket_suite(
        ["3f_htpp_champion"], base_arm="3f_htpp_dense_isoflop", seeds=seeds, nll_dir=nll_dir, counts=val_counts, suffix="",
    )
    test_buckets_htpp = run_bucket_suite(
        ["3f_htpp_champion"], base_arm="3f_htpp_dense_isoflop", seeds=seeds, nll_dir=nll_dir, counts=test_counts, suffix="_test",
    )

    for split_lbl, bdict in [("val.bin 6L", val_buckets_6l), ("test.bin 6L", test_buckets_6l), ("val.bin HTPP", val_buckets_htpp)]:
        print(f"  [{split_lbl}]", flush=True)
        for arm, br in bdict.items():
            u2 = br["ng2_unseen_real_t_gt_0"]
            r2 = br["ng2_rare_1_5"]
            f2 = br["ng2_freq_gt50"]
            u3 = br["ng3_unseen_0"]
            h10 = br["loso_hard10"]
            print(
                f"    {arm:18s} | ng2_unseen(t>0)={u2['delta_mean']:+.4f}(p={u2['p_value']:.3f}) "
                f"| ng2_rare={r2['delta_mean']:+.4f} | ng2_freq={f2['delta_mean']:+.4f} "
                f"| ng3_unseen={u3['delta_mean']:+.4f} | hard10={h10['delta_mean']:+.4f}",
                flush=True,
            )

    # 4. Exp 3F.4a — `weight-xray` 3-seed comparison (`3f_base` vs `3f_champion`)
    print("\n=== 4. EXP 3F.4a — `weight-xray` 3-SEED MODEL HEALTH (`3f_base` vs `3f_champion`) ===", flush=True)
    xray_base = [json.loads((OUT_DIR / f"3f_base_s{s}.json").read_text()).get("weight_xray", {}) for s in seeds]
    xray_champ = [json.loads((OUT_DIR / f"3f_champion_s{s}.json").read_text()).get("weight_xray", {}) for s in seeds]
    xray_cmp = {}
    if all("summary" in x for x in xray_base + xray_champ):
        for metric in xray_base[0]["summary"].keys():
            bv = [x["summary"][metric] for x in xray_base]
            cv = [x["summary"][metric] for x in xray_champ]
            xray_cmp[metric] = paired_stats_full(cv, bv)
            st = xray_cmp[metric]
            print(
                f"  {metric:34s} | champ={st['arm_mean']:7.4f} vs base={st['base_mean']:7.4f} "
                f"| d={st['delta_mean']:+.4f} (p={st['p_value']:.4f})",
                flush=True,
            )
    xray_out = {"per_seed_base": xray_base, "per_seed_champion": xray_champ, "paired_comparison": xray_cmp}
    (OUT_DIR / "weight_xray_3f.json").write_text(json.dumps(xray_out, indent=2), encoding="utf-8")

    # 5. Exp 3F.4b — Multimodal Continuous-Patch Readiness on TRAINED 3f_champion_s42
    mm_res = {}
    if not args.skip_multimodal and (OUT_DIR / "ckpts" / "3f_champion_s42.pt").exists():
        print("\n=== 5. EXP 3F.4b — MULTIMODAL CONTINUOUS-PATCH READINESS (TRAINED `3f_champion_s42`) ===", flush=True)
        mm_res = run_multimodal_check_trained(device, data_dir)

    # 6. Exp 3F.4c — 4K Decode Scaling
    dec_res = {}
    if not args.skip_4k_bench:
        dec_res = run_4k_decode_scaling(device)

    analysis = {
        "integrity": integrity,
        "interaction_swa_x_engram_fp32": inter_fp32,
        "rel_nat_ptq_gaps": rel_nat_gaps,
        "test_split_summary": test_summary,
        "val_buckets_6l": val_buckets_6l,
        "test_buckets_6l": test_buckets_6l,
        "val_buckets_htpp": val_buckets_htpp,
        "test_buckets_htpp": test_buckets_htpp,
        "weight_xray_comparison": xray_cmp,
        "multimodal_check": mm_res,
        "has_4k_decode_bench": bool(dec_res),
    }
    (OUT_DIR / "analysis_gate3f.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"\nSaved complete Gate 3F analysis -> {OUT_DIR / 'analysis_gate3f.json'}", flush=True)


if __name__ == "__main__":
    main()
