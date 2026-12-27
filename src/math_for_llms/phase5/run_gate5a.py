"""Master Orchestrator & Machine-Enforced Pre-Registration Runner for Phase 5 — Gate 5A.

Enforces `phase5/gate5a_prereg.json` (git-committed BEFORE GPU training & SHA-256 verified!):
  - Stage `5a1`       : 3-arm x 3-seed `g6` x Triple-Stack bake-off (`5a_champ_g2`, `5a_champ_g6`, `5a_champ_g6_noag`)
                        -> deterministically locks `5a_winner` by lowest 3-seed W4-all val PPL
  - Stage `5a2`       : Full Gate 3G compression frontier on `5a_winner` (`backbone + Engram INT4`, 3 seeds,
                        strict stride-1 zero-overlap `train.bin` calibration, `val.bin` + `test.bin` + full 69b top-1)
  - Stage `5a3`       : Clean-room `Catalyzed Finetuning` (`arXiv:2612.34081`) + `CatBranch-Merge` (`W0+dW+B_cat A_cat`)
                        vs `Direct Full FT` vs `WiSE-FT` vs `Sequential Control` vs `Freeze-Slow FT` (3 seeds)
  - Stage `5a4`       : Unified "20W Brain" Prototype (`frozen 5a_winner` + `0.38 MiB` INT8 `Forget-Sparse FWEM`
                        + `5 KiB` non-oracle gate-conditioned Verbatim, 3 seeds + intra-chunk + W4-all+INT8 + latency)
  - Stage `summarize` : Exact float64 paired t-tests + family-wise & pooled Holm-Bonferroni (`NaN -> 1.0` safe)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from math_for_llms.phase3.eval_suite import (
    eval_val_full,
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
    true_weight_fold_r1_3f,
)
from math_for_llms.phase3.tasks_3h import (
    BOS_ID,
    CHUNK_LEN,
    CODE_LEN,
    DEFAULT_QUERY_MIX,
    ENT_START,
    FACT_TAG,
    QTYPE_GIST_OVERWRITE,
    QTYPE_GIST_STATIC,
    QTYPE_LOCAL_NOMEM,
    QTYPE_VERBATIM_CODE,
    Q_FACT,
    REL_CITY,
    SEP_ID,
    CITY_START,
    batch_to_tensors,
    derange_chunk_entities,
    generate_episode_batch,
)
from math_for_llms.phase3.train_3f import make_optimizers_3f
from math_for_llms.phase5.models_5a import (
    EPI_TOK_OFFSET,
    UnifiedBrain5A,
    UnifiedBrain5AConfig,
    allocate_mckp_248_5a,
    apply_weight_merge_5a,
    attach_catalyst_branches_5a,
    build_5a1_config,
    build_rtn_state_5a,
    eval_phase5a_weight_map,
    generate_structured_domain_corpus,
    list_phase5a_quant_targets,
    load_ckpt_5a,
    merge_catalyst_branches_5a,
    run_blockwise_gsq_5a,
    run_e8_rel_fkl_5a,
    run_rel_fkl_5a,
    sample_train_calib_sequences_strict,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5a"
PREREG_PATH = ROOT / "phase5" / "gate5a_prereg.json"
LOCKED_PREREG_SHA256 = "0a02038d341edb4aba737c06a10afb9212e36c0ed305e0940955103efdcfd4a7"
TRAIN_3F_SCRIPT = ROOT / "src" / "math_for_llms" / "phase3" / "train_3f.py"


def prereg_sha256(path: Path = PREREG_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_prereg(path: Path = PREREG_PATH) -> tuple[dict, str]:
    sha = prereg_sha256(path)
    if LOCKED_PREREG_SHA256 != "PENDING_PREREG_COMMIT":
        assert sha == LOCKED_PREREG_SHA256, (
            f"PREREG SHA-256 MISMATCH! expected={LOCKED_PREREG_SHA256}, actual={sha}."
        )
    return json.loads(path.read_text(encoding="utf-8")), sha


def paired_stats_full(arm_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    t_f = float(t_stat) if np.isfinite(t_stat) else (float("inf") if diff.mean() > 0 else (float("-inf") if diff.mean() < 0 else float("nan")))
    p_f = float(p_val) if np.isfinite(p_val) else (0.0 if (np.all(diff == diff[0]) and diff[0] != 0.0) else float("nan"))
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


def holm_bonferroni_exact(p_values: list[float]) -> list[float]:
    m = len(p_values)
    safe = [1.0 if (p is None or not math.isfinite(p)) else float(p) for p in p_values]
    order = sorted(range(m), key=lambda i: safe[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, safe[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


# ===========================================================================
# STAGE 5A.1 — `g6` All-Layer Post-SDPA Gating x `3f_champion` Triple-Stack
# ===========================================================================

def select_5a1_winner(prereg: dict) -> dict[str, Any]:
    """Deterministically lock `5a_winner` per pre-registered rule (lowest 3-seed W4-all val PPL)."""
    seeds = prereg["seeds"]
    arms = prereg["subgate_5a1"]["arms"]
    scores = []
    for arm in arms:
        items = [json.loads((OUT_DIR / f"{arm}_s{s}.json").read_text(encoding="utf-8")) for s in seeds]
        w4_mean = float(np.mean([x["ptq"]["w4a8_all"]["val_ppl"] for x in items]))
        fp_mean = float(np.mean([x["val_ppl"] for x in items]))
        scores.append({"arm": arm, "w4a8_all_mean": round(w4_mean, 4), "val_ppl_mean": round(fp_mean, 4)})
    # Sort by W4-all; tie-break by FP32 if within 0.02 PPL
    best = min(scores, key=lambda r: r["w4a8_all_mean"])
    near_ties = [r for r in scores if abs(r["w4a8_all_mean"] - best["w4a8_all_mean"]) <= 0.02]
    winner = min(near_ties, key=lambda r: r["val_ppl_mean"])
    out = {"winner_arm": winner["arm"], "candidates": scores}
    (OUT_DIR / "5a1_winner.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_stage_5a1(prereg: dict, overwrite: bool = False) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = prereg["seeds"]
    cfg_1 = prereg["subgate_5a1"]
    ov = ["--overwrite"] if overwrite else []

    arm_flags = {
        "5a_champ_g2": ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "global", "--use-direct-ag", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32"],
        "5a_champ_g6": ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "all", "--use-direct-ag", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32"],
        "5a_champ_g6_noag": ["--arch", "hybrid_swa_nope", "--global-layers", "2,5", "--swa-window", "64", "--attn-gate-mode", "all", "--use-engram", "--engram-layers", "1,2", "--engram-num-rows", "65536", "--engram-table-dim", "32"],
    }

    for arm in cfg_1["arms"]:
        for seed in seeds:
            run_name = f"{arm}_s{seed}"
            cmd = [
                sys.executable, str(TRAIN_3F_SCRIPT),
                "--run-name", run_name,
                "--arm", arm,
                "--seed", str(seed),
                "--steps", str(cfg_1["steps"]),
                "--batch-size", str(cfg_1["batch_size"]),
                "--grad-accum", str(cfg_1["grad_accum"]),
                "--eval-batch-size", "16",
                "--lr", str(cfg_1["lr"]),
                "--lr-muon", str(cfg_1["lr_muon"]),
                "--wd", str(cfg_1["wd"]),
                "--engram-lr", str(cfg_1["engram_lr"]),
                "--engram-wd", str(cfg_1["engram_wd"]),
                "--out-dir", str(OUT_DIR),
                "--save-nlls",
                "--save-ckpt",
                *arm_flags[arm],
                *ov,
            ]
            print("\n>>> " + " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

            # Assert VRAM and uniform split guardrails immediately
            rec = json.loads((OUT_DIR / f"{run_name}.json").read_text(encoding="utf-8"))
            assert rec["peak_vram_mib"] < 3200.0, f"{run_name} VRAM {rec['peak_vram_mib']} >= 3200 MiB"
            assert rec["val_tokens"] == 282624 and rec["val_bytes"] == 1143021
            assert rec["test_eval"]["fp32"]["val_tokens"] == 323584

    win = select_5a1_winner(prereg)
    print(f"\n[5A.1 LOCKED WINNER] {json.dumps(win)}", flush=True)
    return win


# ===========================================================================
# STAGE 5A.2 — Gate 3G Compression Frontier on `5a_winner` (`backbone + Engram INT4`)
# ===========================================================================

def run_stage_5a2(prereg: dict, overwrite: bool = False) -> dict[str, Any]:
    win_info = json.loads((OUT_DIR / "5a1_winner.json").read_text(encoding="utf-8"))
    winner_arm = win_info["winner_arm"]
    seeds = prereg["seeds"]
    cfg2 = prereg["subgate_5a2"]

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    tok_bytes = load_val_byte_table(data_dir)

    calib_file = OUT_DIR / "5a2_calib_info.json"
    stream_seqs, calib_info = sample_train_calib_sequences_strict(
        train_arr, val_arr, test_arr,
        n_seqs=cfg2["calibration_seqs"],
        seq_len=256,
        seed=cfg2["calibration_seed"],
    )
    calib_file.write_text(json.dumps(calib_info, indent=2), encoding="utf-8")
    print(f"\n=== Stage 5A.2 — Compression Frontier on `{winner_arm}` | calib={json.dumps(calib_info)} ===", flush=True)

    all_out: dict[str, Any] = {}
    for seed in seeds:
        out_f = OUT_DIR / f"5a2_{winner_arm}_s{seed}.json"
        if out_f.exists() and not overwrite:
            print(f"[Skip existing] {out_f.name}", flush=True)
            all_out[f"s{seed}"] = json.loads(out_f.read_text(encoding="utf-8"))
            continue

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        ckpt = OUT_DIR / "ckpts" / f"{winner_arm}_s{seed}.pt"
        model = load_ckpt_5a(ckpt, device)
        names = [t[0] for t in list_phase5a_quant_targets(model)]
        bits4 = {n: 4 for n in names}
        bits3 = {n: 3 for n in names}
        bits2 = {n: 2 for n in names}
        lrs = cfg2["rel_fkl_lrs"]
        arms_res: dict[str, Any] = {}

        def _eval_and_store(tag: str, w_map: dict[str, torch.Tensor], meta: dict[str, Any]) -> None:
            ev_val = eval_phase5a_weight_map(
                model, w_map, val_arr, tok_bytes, device, seq_len=256, batch_size=16,
                engram_table_mode="int4", compute_top1_vs_fp32=True,
            )
            ev_test = eval_phase5a_weight_map(
                model, w_map, test_arr, tok_bytes, device, seq_len=256, batch_size=16,
                engram_table_mode="int4", compute_top1_vs_fp32=False,
            )
            assert ev_val["tokens"] == 282624 and ev_test["tokens"] == 323584
            arms_res[tag] = {"val": ev_val, "test": ev_test, "meta": meta}
            print(
                f"  [5A.2 s{seed} | {tag:20s}] val={ev_val['ppl']:6.3f} (top1={ev_val['top1_agree_pct']:5.2f}%) "
                f"| test={ev_test['ppl']:6.3f} | bb={meta['backbone_mib']:5.3f} tot={meta['total_deployed_mib']:6.3f}MiB",
                flush=True,
            )

        # 1. RTN baselines (4b, 3b, 2b + Engram INT4)
        for b, bmap in ((4, bits4), (3, bits3), (2, bits2)):
            _, _, w_rtn, dep_rtn = build_rtn_state_5a(model, bmap, engram_table_bits=4)
            _eval_and_store(f"rtn_w{b}_all", w_rtn, dep_rtn)
            del w_rtn

        # 2. Plain scalar Zero-Byte Multiplicative Row-Scale Forward-KL (4b, 3b, 2b)
        for b, bmap in ((4, bits4), (3, bits3), (2, bits2)):
            _, _, w_rs, dep_rs = run_rel_fkl_5a(
                model, bmap, stream_seqs, device,
                steps=cfg2["rel_fkl_steps"], batch_size=cfg2["rel_fkl_batch_size"],
                lr_mult=lrs[str(b)], engram_table_mode="int4",
            )
            _eval_and_store(f"rel_fkl_w{b}", w_rs, dep_rs)
            del w_rs
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 3. Orthogonal Calibrated E8 Lattice + rel_fkl (4b, 3b, 2b)
        for b in (4, 3, 2):
            w_e8, dep_e8 = run_e8_rel_fkl_5a(
                model, bits=b, stream_seqs=stream_seqs, device=device,
                steps=cfg2["rel_fkl_steps"], batch_size=cfg2["rel_fkl_batch_size"],
                lr_mult=lrs[str(b)], engram_table_mode="int4",
            )
            _eval_and_store(f"e8_{b}bit_rel_fkl", w_e8, dep_e8)
            del w_e8
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 4. 2-Stage Blockwise GSQ + rel_fkl (3b and 2b plain scalar INT)
        for b, bmap in ((3, bits3), (2, bits2)):
            q_lw, s_lw, _, dep_lw = run_blockwise_gsq_5a(
                model, bmap, stream_seqs, device,
                steps_per_block=cfg2["blockwise_gsq_steps_per_block"],
                n_seqs=cfg2["blockwise_gsq_seqs"],
                engram_table_mode="int4",
                seed=seed,
            )
            _, _, w_2s, dep_2s = run_rel_fkl_5a(
                model, bmap, stream_seqs, device,
                steps=cfg2["rel_fkl_steps"], batch_size=cfg2["rel_fkl_batch_size"],
                lr_mult=lrs[str(b)], engram_table_mode="int4",
                init_q_map=q_lw, init_s_map=s_lw,
            )
            dep_2s["lw_gsq_code_flip_pct"] = dep_lw["code_flip_pct"]
            dep_2s["lw_gsq_sec"] = dep_lw["lw_gsq_sec"]
            _eval_and_store(f"gsq2s_rel_fkl_w{b}", w_2s, dep_2s)
            del q_lw, s_lw, w_2s
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 5. Exact DP MCKP strictly over ORT-native {2, 4, 8}-bit + rel_fkl at 13.50 MiB (4.50 bb) & 12.50 MiB (3.50 bb)
        for tag_m, bb_mib, lr_key in (
            ("mckp_1350_rel_fkl", 4.5, "mix_1350"),
            ("mckp_1250_rel_fkl", 3.5, "mix_1250"),
        ):
            alloc, alloc_sum = allocate_mckp_248_5a(model, stream_seqs, device, backbone_budget_mib=bb_mib, engram_table_mode="int4")
            _, _, w_mk, dep_mk = run_rel_fkl_5a(
                model, alloc.bits_map, stream_seqs, device,
                steps=cfg2["rel_fkl_steps"], batch_size=cfg2["rel_fkl_batch_size"],
                lr_mult=lrs[lr_key], engram_table_mode="int4",
            )
            dep_mk["allocation"] = alloc_sum
            _eval_and_store(tag_m, w_mk, dep_mk)
            del w_mk
            if device.type == "cuda":
                torch.cuda.empty_cache()

        peak_vram = get_peak_vram_mib(device)
        assert peak_vram < 3200.0, f"5A.2 s{seed} peak_vram={peak_vram} >= 3200 MiB"
        rec = {
            "winner_arm": winner_arm,
            "seed": seed,
            "calib_info": calib_info,
            "peak_vram_mib": peak_vram,
            "arms": arms_res,
        }
        out_f.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        all_out[f"s{seed}"] = rec
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return all_out


# ===========================================================================
# STAGE 5A.3 — Clean-Room `Catalyzed Finetuning` (`arXiv:2612.34081`) vs Direct FT vs Freeze-Slow
# ===========================================================================

@torch.no_grad()
def _eval_array_ppl(
    model: Phase3FLM,
    arr: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    batch_size: int = 16,
    quant_override: str = "none",
) -> dict[str, float | int]:
    model.eval()
    n_b = (len(arr) - 1) // (batch_size * seq_len)
    tot_nats = 0.0
    tot_tok = 0
    for b in range(n_b):
        base = b * batch_size * seq_len
        xs = [arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]
        ys = [arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        logits = model(x, quant_override=quant_override)
        tot_nats += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item())
        tot_tok += int(y.numel())
    mn = tot_nats / max(1, tot_tok)
    return {"loss": round(mn, 5), "ppl": round(math.exp(min(20.0, mn)), 3), "tokens": tot_tok}


def _make_adapt_optimizers(
    model: Phase3FLM,
    lr: float,
    engram_lr: float,
    wd: float,
    freeze_slow: bool = False,
    catbranch_slow_lr: float | None = None,
    catbranch_branch_lr: float | None = None,
) -> tuple[torch.optim.AdamW | None, torch.optim.SparseAdam | None]:
    dense_groups: list[dict[str, Any]] = []
    sparse_p: list[torch.nn.Parameter] = []

    if freeze_slow:
        adapt_p = []
        for n, p in model.named_parameters():
            is_fast = (
                "engram_modules." in n
                or "norm" in n
                or "direct_ag" in n
                or "g_proj" in n
            )
            p.requires_grad_(is_fast)
            if not is_fast:
                continue
            if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
                sparse_p.append(p)
            else:
                adapt_p.append(p)
        if adapt_p:
            dense_groups.append({"params": adapt_p, "lr": lr, "weight_decay": wd})
    elif catbranch_slow_lr is not None and catbranch_branch_lr is not None:
        slow_p, branch_p, eng_proj_p = [], [], []
        for n, p in model.named_parameters():
            p.requires_grad_(True)
            if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
                sparse_p.append(p)
            elif "A_cat" in n or "B_cat" in n:
                branch_p.append(p)
            elif "engram_modules." in n:
                eng_proj_p.append(p)
            else:
                slow_p.append(p)
        dense_groups.append({"params": slow_p, "lr": catbranch_slow_lr, "weight_decay": wd})
        dense_groups.append({"params": branch_p, "lr": catbranch_branch_lr, "weight_decay": 0.0})
        if eng_proj_p:
            dense_groups.append({"params": eng_proj_p, "lr": lr, "weight_decay": wd})
    else:
        dense_p = []
        for n, p in model.named_parameters():
            p.requires_grad_(True)
            if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
                sparse_p.append(p)
            else:
                dense_p.append(p)
        dense_groups.append({"params": dense_p, "lr": lr, "weight_decay": wd})

    opt_d = torch.optim.AdamW(dense_groups, betas=(0.9, 0.95), eps=1e-8) if dense_groups else None
    opt_s = torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8) if sparse_p else None
    return opt_d, opt_s


def _finetune_steps(
    model: Phase3FLM,
    arr: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    opt_d: torch.optim.AdamW | None,
    opt_s: torch.optim.SparseAdam | None,
    device: torch.device,
    rng_seed: int,
) -> float:
    model.train()
    rng = np.random.default_rng(rng_seed)
    max_start = len(arr) - seq_len - 1
    base_lrs_d = [g["lr"] for g in opt_d.param_groups] if opt_d is not None else []
    base_lrs_s = [g["lr"] for g in opt_s.param_groups] if opt_s is not None else []
    warmup = max(10, int(0.1 * steps))
    t0 = time.perf_counter()

    for step in range(steps):
        mult = cosine_lr_mult(step, warmup, steps, min_ratio=0.1)
        if opt_d is not None:
            for g, blr in zip(opt_d.param_groups, base_lrs_d):
                g["lr"] = blr * mult
            opt_d.zero_grad(set_to_none=True)
        if opt_s is not None:
            for g, blr in zip(opt_s.param_groups, base_lrs_s):
                g["lr"] = blr * mult
            opt_s.zero_grad(set_to_none=True)

        ix = rng.integers(0, max_start, size=(batch_size,))
        x = torch.from_numpy(np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        assert torch.isfinite(loss), f"Non-finite loss in 5A.3 step {step}!"
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if opt_d is not None:
            opt_d.step()
        if opt_s is not None:
            opt_s.step()

    sync_device(device)
    model.eval()
    return round(time.perf_counter() - t0, 2)


def run_stage_5a3(prereg: dict, overwrite: bool = False) -> dict[str, Any]:
    win_info = json.loads((OUT_DIR / "5a1_winner.json").read_text(encoding="utf-8"))
    winner_arm = win_info["winner_arm"]
    seeds = prereg["seeds"]
    cfg3 = prereg["subgate_5a3"]

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    # Disjoint tail [30M..40M] of train.bin for catalyst general pretraining corpus D_pre
    pre_catalyst_arr = np.asarray(train_arr[30_000_000:40_000_000], dtype=np.uint16)
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    tok_bytes = load_val_byte_table(data_dir)

    dom = generate_structured_domain_corpus(
        data_dir / "tokenizer.json",
        n_train_tokens=1_800_000,
        n_val_tokens=131_072,
        n_test_tokens=131_072,
        seed=202653,
    )
    print(
        f"\n=== Stage 5A.3 — Catalyzed Finetuning (2612.34081) & CatBranch-Merge on `{winner_arm}` "
        f"| dom_tr={len(dom['train']):,} dom_va={len(dom['val']):,} dom_te={len(dom['test']):,} ===",
        flush=True,
    )

    all_out: dict[str, Any] = {}
    for seed in seeds:
        out_f = OUT_DIR / f"5a3_{winner_arm}_s{seed}.json"
        if out_f.exists() and not overwrite:
            print(f"[Skip existing] {out_f.name}", flush=True)
            all_out[f"s{seed}"] = json.loads(out_f.read_text(encoding="utf-8"))
            continue

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        ckpt = OUT_DIR / "ckpts" / f"{winner_arm}_s{seed}.pt"
        base_model = load_ckpt_5a(ckpt, device)
        sd_post = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

        def _eval_full_model(m: Phase3FLM, base_val_ppl: float | None = None, do_w4: bool = True) -> dict[str, Any]:
            ev_dv = _eval_array_ppl(m, dom["val"], device, quant_override="none")
            ev_dt = _eval_array_ppl(m, dom["test"], device, quant_override="none")
            ev_v = eval_val_full(m, val_arr, tok_bytes, seq_len=256, batch_size=16, device=device, quant_override="none")
            ev_t = eval_val_full(m, test_arr, tok_bytes, seq_len=256, batch_size=16, device=device, quant_override="none")
            rec_e: dict[str, Any] = {
                "domain_val_ppl": ev_dv["ppl"],
                "domain_test_ppl": ev_dt["ppl"],
                "val_ppl": ev_v["val_ppl"],
                "val_bpb": ev_v["val_bpb"],
                "test_ppl": ev_t["val_ppl"],
                "val_forgetting_delta": round(ev_v["val_ppl"] - base_val_ppl, 4) if base_val_ppl is not None else 0.0,
            }
            if do_w4:
                ev_dt_w4 = _eval_array_ppl(m, dom["test"], device, quant_override="w4a8_all")
                ev_v_w4 = eval_val_full(m, val_arr, tok_bytes, seq_len=256, batch_size=16, device=device, quant_override="w4a8_all")
                rec_e["domain_test_w4_ppl"] = ev_dt_w4["ppl"]
                rec_e["val_w4_ppl"] = ev_v_w4["val_ppl"]
            return rec_e

        base_eval = _eval_full_model(base_model, base_val_ppl=None, do_w4=True)
        base_val = base_eval["val_ppl"]
        print(
            f"  [5A.3 s{seed} | base_zero_shot       ] dom_te={base_eval['domain_test_ppl']:7.2f} "
            f"| val={base_eval['val_ppl']:6.3f} | test={base_eval['test_ppl']:6.3f}",
            flush=True,
        )

        arms_res: dict[str, Any] = {"base_zero_shot": base_eval}
        eval_m = copy.deepcopy(base_model)

        # 1. Direct Full FT + WiSE-FT Pareto Curve
        m_ft = copy.deepcopy(base_model)
        od, os_ = _make_adapt_optimizers(m_ft, cfg3["adapt_lr"], cfg3["adapt_engram_lr"], cfg3["adapt_wd"])
        sec_ft = _finetune_steps(m_ft, dom["train"], cfg3["adapt_steps"], cfg3["adapt_batch_size"], 256, od, os_, device, seed + 3001)
        sd_ft = {k: v.detach().cpu().clone() for k, v in m_ft.state_dict().items()}
        del m_ft, od, os_

        for lam in cfg3["merge_lambdas"]:
            sd_m = apply_weight_merge_5a(sd_post, sd_ft, sd_post, lam=lam)
            eval_m.load_state_dict(sd_m, strict=True)
            tag = "5a3_direct_ft" if lam == 1.0 else f"5a3_wise_ft_lam{int(round(lam*100)):03d}"
            ev = _eval_full_model(eval_m, base_val_ppl=base_val, do_w4=(lam in (0.5, 1.0)))
            ev["train_sec"] = sec_ft
            ev["lambda"] = lam
            arms_res[tag] = ev
            if lam == 1.0:
                arms_res["5a3_wise_ft_lam100"] = ev
            print(
                f"  [5A.3 s{seed} | {tag:25s}] dom_te={ev['domain_test_ppl']:6.3f} "
                f"| val={ev['val_ppl']:6.3f} (d={ev['val_forgetting_delta']:+6.3f}) | test={ev['test_ppl']:6.3f}",
                flush=True,
            )

        # 2. Freeze-Slow FT (adapt ONLY Engram + norms/direct_ag/g_proj)
        m_fs = copy.deepcopy(base_model)
        od, os_ = _make_adapt_optimizers(m_fs, cfg3["adapt_lr"], cfg3["adapt_engram_lr"], cfg3["adapt_wd"], freeze_slow=True)
        sec_fs = _finetune_steps(m_fs, dom["train"], cfg3["adapt_steps"], cfg3["adapt_batch_size"], 256, od, os_, device, seed + 3001)
        ev_fs = _eval_full_model(m_fs, base_val_ppl=base_val, do_w4=True)
        ev_fs["train_sec"] = sec_fs
        ev_fs["trainable_params"] = sum(p.numel() for p in m_fs.parameters() if p.requires_grad)
        arms_res["5a3_freeze_slow"] = ev_fs
        print(
            f"  [5A.3 s{seed} | {'5a3_freeze_slow':25s}] dom_te={ev_fs['domain_test_ppl']:6.3f} "
            f"| val={ev_fs['val_ppl']:6.3f} (d={ev_fs['val_forgetting_delta']:+6.3f}) | test={ev_fs['test_ppl']:6.3f}",
            flush=True,
        )
        del m_fs, od, os_

        # 3. Faithful `Catalyzed Finetuning` (`arXiv:2612.34081`) + Mandatory Sequential Control
        # Step 1: Catalyst step on fresh generic pretraining slice D_pre -> theta_sim
        m_sim = copy.deepcopy(base_model)
        od, os_ = _make_adapt_optimizers(m_sim, cfg3["catalyzed_pre_lr"], cfg3["catalyzed_pre_lr"], cfg3["adapt_wd"])
        sec_pre = _finetune_steps(m_sim, pre_catalyst_arr, cfg3["catalyzed_pre_steps"], cfg3["adapt_batch_size"], 256, od, os_, device, seed + 3100)
        sd_sim = {k: v.detach().cpu().clone() for k, v in m_sim.state_dict().items()}
        del od, os_
        # Step 2: Task step on D_new starting from theta_sim -> theta_sim_ft (exact same seed/steps as Direct FT!)
        od, os_ = _make_adapt_optimizers(m_sim, cfg3["adapt_lr"], cfg3["adapt_engram_lr"], cfg3["adapt_wd"])
        sec_task = _finetune_steps(m_sim, dom["train"], cfg3["adapt_steps"], cfg3["adapt_batch_size"], 256, od, os_, device, seed + 3001)
        sd_sim_ft = {k: v.detach().cpu().clone() for k, v in m_sim.state_dict().items()}
        del m_sim, od, os_

        # Step 3: Transplant ONLY task delta `theta_post + lam * (theta_sim_ft - theta_sim)` + Sequential Control!
        for lam in cfg3["merge_lambdas"]:
            l_tag = f"lam{int(round(lam*100)):03d}"
            sd_cat = apply_weight_merge_5a(sd_post, sd_sim_ft, sd_sim, lam=lam)
            eval_m.load_state_dict(sd_cat, strict=True)
            ev_c = _eval_full_model(eval_m, base_val_ppl=base_val, do_w4=(lam in (0.5, 1.0)))
            ev_c["catalyst_sec"] = sec_pre
            ev_c["task_sec"] = sec_task
            ev_c["lambda"] = lam
            arms_res[f"5a3_catalyzed_2612_{l_tag}"] = ev_c
            print(
                f"  [5A.3 s{seed} | {'5a3_catalyzed_2612_'+l_tag:25s}] dom_te={ev_c['domain_test_ppl']:6.3f} "
                f"| val={ev_c['val_ppl']:6.3f} (d={ev_c['val_forgetting_delta']:+6.3f}) | test={ev_c['test_ppl']:6.3f}",
                flush=True,
            )

            # Mandatory Sequential Control: keep catalyst update `theta_post + lam * (theta_sim_ft - theta_post)`!
            sd_seq = apply_weight_merge_5a(sd_post, sd_sim_ft, sd_post, lam=lam)
            eval_m.load_state_dict(sd_seq, strict=True)
            ev_sq = _eval_full_model(eval_m, base_val_ppl=base_val, do_w4=(lam == 0.5))
            ev_sq["lambda"] = lam
            arms_res[f"5a3_seq_ctrl_{l_tag}"] = ev_sq
            print(
                f"  [5A.3 s{seed} | {'5a3_seq_ctrl_'+l_tag:25s}] dom_te={ev_sq['domain_test_ppl']:6.3f} "
                f"| val={ev_sq['val_ppl']:6.3f} (d={ev_sq['val_forgetting_delta']:+6.3f}) | test={ev_sq['test_ppl']:6.3f}",
                flush=True,
            )

        # 4. Temporary Zero-Init Low-Rank Catalyst Branch (`W_eff = W_0 + dW + B_cat A_cat` -> Algebraically Merged!)
        m_cb = attach_catalyst_branches_5a(base_model, rank=cfg3["catbranch_rank"], alpha=cfg3["catbranch_alpha"], seed=seed)
        od, os_ = _make_adapt_optimizers(
            m_cb, cfg3["adapt_lr"], cfg3["adapt_engram_lr"], cfg3["adapt_wd"],
            catbranch_slow_lr=cfg3["catbranch_slow_lr"],
            catbranch_branch_lr=cfg3["catbranch_branch_lr"],
        )
        sec_cb = _finetune_steps(m_cb, dom["train"], cfg3["adapt_steps"], cfg3["adapt_batch_size"], 256, od, os_, device, seed + 3001)

        # Verify exact < 1e-5 algebraic merge parity BEFORE discarding temporary branches!
        m_cb.eval()
        m_cb_merged = merge_catalyst_branches_5a(m_cb).to(device).eval()
        with torch.no_grad():
            x_chk = torch.from_numpy(dom["val"][:512].reshape(2, 256).astype(np.int64)).to(device)
            merge_parity = float((m_cb(x_chk) - m_cb_merged(x_chk)).abs().max().item())
        assert merge_parity < 1e-5, f"CatBranch algebraic merge parity failed: {merge_parity}"
        assert m_cb_merged.param_count() == base_model.param_count()
        sd_cb = {k: v.detach().cpu().clone() for k, v in m_cb_merged.state_dict().items()}
        del m_cb, m_cb_merged, od, os_

        for lam in cfg3["merge_lambdas"]:
            l_tag = f"lam{int(round(lam*100)):03d}"
            sd_m = apply_weight_merge_5a(sd_post, sd_cb, sd_post, lam=lam)
            eval_m.load_state_dict(sd_m, strict=True)
            ev_cb = _eval_full_model(eval_m, base_val_ppl=base_val, do_w4=(lam in (0.5, 1.0)))
            ev_cb["train_sec"] = sec_cb
            ev_cb["lambda"] = lam
            ev_cb["algebraic_merge_parity_diff"] = float(f"{merge_parity:.3e}")
            ev_cb["extra_inference_params"] = 0
            arms_res[f"5a3_catbranch_merge_{l_tag}"] = ev_cb
            print(
                f"  [5A.3 s{seed} | {'5a3_catbranch_merge_'+l_tag:25s}] dom_te={ev_cb['domain_test_ppl']:6.3f} "
                f"| val={ev_cb['val_ppl']:6.3f} (d={ev_cb['val_forgetting_delta']:+6.3f}) | merge_diff={merge_parity:.2e}",
                flush=True,
            )

        peak_vram = get_peak_vram_mib(device)
        assert peak_vram < 3200.0, f"5A.3 s{seed} peak_vram={peak_vram} >= 3200 MiB"
        rec = {
            "winner_arm": winner_arm,
            "seed": seed,
            "peak_vram_mib": peak_vram,
            "catbranch_merge_parity_diff": float(f"{merge_parity:.3e}"),
            "arms": arms_res,
        }
        out_f.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        all_out[f"s{seed}"] = rec
        del base_model, eval_m, sd_post, sd_ft, sd_sim, sd_sim_ft, sd_cb
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return all_out


# ===========================================================================
# STAGE 5A.4 — Unified "20W Brain": Frozen `5a_winner` + `Forget-Sparse FWEM` (`0.38 MiB` INT8) + `5 KiB` Verbatim
# ===========================================================================

@torch.no_grad()
def _eval_unified_episodic(
    brain: UnifiedBrain5A,
    n_chunks: int,
    device: torch.device,
    n_episodes: int = 256,
    batch_size: int = 32,
    eval_seed: int | None = None,
    mem_enabled: bool = True,
    derange_entities: bool = False,
    store_precision: str = "fp32",
    per_chunk_quant: bool = True,
    quant_override: str = "none",
    disable_fwem_read: bool = False,
    disable_verbatim: bool = False,
    force_gate_action: float | None = None,
    key_mode: str = "full",
    use_res_highway: bool = True,
) -> dict[str, float]:
    brain.eval()
    rng = np.random.default_rng(eval_seed if eval_seed is not None else (950000 + n_chunks * 100))
    n_batches = n_episodes // batch_size

    stat_ok, stat_tot = 0, 0
    ovw_ok, ovw_stale, ovw_tot = 0, 0, 0
    verb_tok_ok, verb_tok_tot = 0, 0
    verb_em_ok, verb_em_tot = 0, 0
    loc_ok, loc_tot = 0, 0
    tp, fp, tn, fn = 0, 0, 0, 0

    qctx = brain.backbone.quant_ctx(quant_override)
    off = brain.mem_cfg.tok_offset

    for _ in range(n_batches):
        b = generate_episode_batch(batch_size, n_chunks, "eval", rng, query_mix=DEFAULT_QUERY_MIX)
        if derange_entities:
            b.chunks = derange_chunk_entities(b.chunks)
        t = batch_to_tensors(b, device)
        chunks_g = t["chunks"] + off
        q_pref_g = t["q_prefix"] + off
        tgts_g = torch.where(t["q_targets"] == -100, t["q_targets"], t["q_targets"] + off)
        stale_g = torch.where(t["q_stale_target"] == -1, t["q_stale_target"], t["q_stale_target"] + off)

        store = brain.write_all_chunks(
            chunks_g, mem_enabled=mem_enabled, qctx=qctx,
            store_precision=store_precision, per_chunk_quant=per_chunk_quant, key_mode=key_mode,
        )
        ga = torch.full((batch_size, q_pref_g.shape[1]), force_gate_action, device=device) if force_gate_action is not None else None
        out = brain.greedy_decode_queries(
            q_pref_g, store=store, gate_action=ga, use_hard_gate=True,
            disable_fwem_read=disable_fwem_read, disable_verbatim=disable_verbatim,
            quant_override=quant_override, decode_len=CODE_LEN,
            key_mode=key_mode, use_res_highway=use_res_highway,
        )
        preds = out["preds"]
        g_act = out["gate_action"]
        qt = t["q_type"]
        needs = t["q_needs_mem"]

        m_st = qt == QTYPE_GIST_STATIC
        if m_st.any():
            stat_ok += int((preds[m_st, 0] == tgts_g[m_st, 0]).sum().item())
            stat_tot += int(m_st.sum().item())

        m_ov = qt == QTYPE_GIST_OVERWRITE
        if m_ov.any():
            ovw_ok += int((preds[m_ov, 0] == tgts_g[m_ov, 0]).sum().item())
            ovw_stale += int((preds[m_ov, 0] == stale_g[m_ov]).sum().item())
            ovw_tot += int(m_ov.sum().item())

        m_vb = qt == QTYPE_VERBATIM_CODE
        if m_vb.any():
            eq = preds[m_vb] == tgts_g[m_vb]
            verb_tok_ok += int(eq.sum().item())
            verb_tok_tot += int(eq.numel())
            verb_em_ok += int(eq.all(dim=-1).sum().item())
            verb_em_tot += int(m_vb.sum().item())

        m_lo = qt == QTYPE_LOCAL_NOMEM
        if m_lo.any():
            loc_ok += int((preds[m_lo, 0] == tgts_g[m_lo, 0]).sum().item())
            loc_tot += int(m_lo.sum().item())

        m_gf = m_st | m_ov | m_lo
        if m_gf.any():
            ga_b = g_act[m_gf] >= 0.5
            gn_b = needs[m_gf] >= 0.5
            tp += int((ga_b & gn_b).sum().item())
            fp += int((ga_b & (~gn_b)).sum().item())
            tn += int(((~ga_b) & (~gn_b)).sum().item())
            fn += int(((~ga_b) & gn_b).sum().item())

    stat_acc = 100.0 * stat_ok / max(1, stat_tot)
    ovw_acc = 100.0 * ovw_ok / max(1, ovw_tot)
    gist_all = 100.0 * (stat_ok + ovw_ok) / max(1, stat_tot + ovw_tot)
    stale_rate = 100.0 * ovw_stale / max(1, ovw_tot)
    verb_tok = 100.0 * verb_tok_ok / max(1, verb_tok_tot)
    verb_em = 100.0 * verb_em_ok / max(1, verb_em_tot)
    loc_acc = 100.0 * loc_ok / max(1, loc_tot)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {
        "n_episodes": n_batches * batch_size,
        "n_chunks": n_chunks,
        "gist_static_acc": round(stat_acc, 4),
        "gist_overwrite_acc": round(ovw_acc, 4),
        "gist_all_acc": round(gist_all, 4),
        "stale_fact_rate": round(stale_rate, 4),
        "verbatim_tok_acc": round(verb_tok, 4),
        "verbatim_em_acc": round(verb_em, 4),
        "local_acc": round(loc_acc, 4),
        "gate_f1": round(100.0 * f1, 4),
    }


@torch.no_grad()
def _eval_intra_chunk_overwrite_stress(
    brain: UnifiedBrain5A,
    device: torch.device,
    n_episodes: int = 64,
    store_precision: str = "int8",
) -> dict[str, float]:
    """Direct stress test of `REVIEW_3H H3` fix: overwrite a fact WITHIN THE SAME 64-token chunk!"""
    brain.eval()
    rng = np.random.default_rng(202699)
    off = brain.mem_cfg.tok_offset
    chunks = rng.integers(256, 512, size=(n_episodes, 1, CHUNK_LEN), dtype=np.int64)
    q_pref = np.zeros((n_episodes, 1, 9), dtype=np.int64)
    new_vals = np.zeros(n_episodes, dtype=np.int64)
    old_vals = np.zeros(n_episodes, dtype=np.int64)

    for b in range(n_episodes):
        e = int(rng.integers(ENT_START, ENT_START + 128))
        le = ENT_START + ((e - ENT_START + 7) % 128)
        vs = rng.choice(np.arange(CITY_START, CITY_START + 32), size=3, replace=False)
        old_v, new_v, loc_v = int(vs[0]), int(vs[1]), int(vs[2])
        chunks[b, 0, 4:8] = [FACT_TAG, e, REL_CITY, old_v]
        chunks[b, 0, 36:40] = [FACT_TAG, e, REL_CITY, new_v]
        q_pref[b, 0] = [BOS_ID, FACT_TAG, le, REL_CITY, loc_v, SEP_ID, Q_FACT, e, REL_CITY]
        old_vals[b] = old_v + off
        new_vals[b] = new_v + off

    c_t = torch.from_numpy(chunks + off).to(device)
    q_t = torch.from_numpy(q_pref + off).to(device)
    st = brain.write_all_chunks(c_t, mem_enabled=True, store_precision=store_precision, per_chunk_quant=True)
    out = brain.greedy_decode_queries(q_t, store=st, decode_len=1)
    preds = out["preds"][:, 0, 0].cpu().numpy()
    return {
        "n_episodes": n_episodes,
        "store_precision": store_precision,
        "intra_new_acc": round(100.0 * float((preds == new_vals).mean()), 4),
        "intra_stale_rate": round(100.0 * float((preds == old_vals).mean()), 4),
    }


@torch.no_grad()
def _benchmark_unified_latency(brain: UnifiedBrain5A, device: torch.device) -> dict[str, Any]:
    """True median (`repeats=9`) GPU & CPU latency: `write_chunk` (`ms/chunk`) + `read` vs `short-circuit skip`!"""
    out: dict[str, Any] = {}
    rng = np.random.default_rng(77754)
    ep = generate_episode_batch(16, 2, "eval", rng)

    for dev_tag, dev in (("gpu", device), ("cpu", torch.device("cpu"))):
        m = brain if dev_tag == "gpu" else copy.deepcopy(brain).to("cpu").eval()
        dev_res: dict[str, Any] = {}
        for bs in (1, 16):
            c_t = torch.from_numpy(ep.chunks[:bs, 0, :] + m.mem_cfg.tok_offset).to(dev)
            q_t = torch.from_numpy(ep.q_prefix[:bs, :1, :] + m.mem_cfg.tok_offset).to(dev)
            st0 = m.init_blank_store(bs, dev)

            # Warmup + median write_chunk (INT8)
            for _ in range(3):
                _ = m.write_chunk(c_t, st0, store_precision="int8")
            times_wr = []
            for _ in range(9):
                sync_device(dev)
                t0 = time.perf_counter()
                st_w = m.write_chunk(c_t, st0, store_precision="int8")
                sync_device(dev)
                times_wr.append((time.perf_counter() - t0) * 1000.0)
            times_wr.sort()
            med_wr = times_wr[len(times_wr) // 2]

            # Warmup + median read (gate=1) vs true short-circuit skip (gate=0)
            ones = torch.ones((bs, 1), device=dev)
            zeros = torch.zeros((bs, 1), device=dev)
            for _ in range(3):
                _ = m.greedy_decode_queries(q_t, store=st_w, gate_action=ones, decode_len=1)
                _ = m.greedy_decode_queries(q_t, store=st_w, gate_action=zeros, decode_len=1, allow_short_circuit=True)
            t_read, t_skip = [], []
            for _ in range(9):
                sync_device(dev)
                t0 = time.perf_counter()
                _ = m.greedy_decode_queries(q_t, store=st_w, gate_action=ones, decode_len=1)
                sync_device(dev)
                t_read.append((time.perf_counter() - t0) * 1000.0)

                sync_device(dev)
                t0 = time.perf_counter()
                _ = m.greedy_decode_queries(q_t, store=st_w, gate_action=zeros, decode_len=1, allow_short_circuit=True)
                sync_device(dev)
                t_skip.append((time.perf_counter() - t0) * 1000.0)
            t_read.sort()
            t_skip.sort()
            med_r = t_read[len(t_read) // 2]
            med_s = t_skip[len(t_skip) // 2]
            dev_res[f"B{bs}"] = {
                "write_ms_per_chunk": round(med_wr, 3),
                "write_ms_per_item": round(med_wr / bs, 3),
                "read_ms_per_step": round(med_r, 3),
                "skip_shortcircuit_ms_per_step": round(med_s, 3),
                "skip_speedup_x": round(med_r / max(1e-6, med_s), 2),
            }
        out[dev_tag] = dev_res
        if dev_tag == "cpu":
            del m
    return out


def run_stage_5a4(prereg: dict, overwrite: bool = False) -> dict[str, Any]:
    win_info = json.loads((OUT_DIR / "5a1_winner.json").read_text(encoding="utf-8"))
    winner_arm = win_info["winner_arm"]
    seeds = prereg["seeds"]
    cfg4 = prereg["subgate_5a4"]

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    tok_bytes = load_val_byte_table(data_dir)
    print(f"\n=== Stage 5A.4 — Unified '20W Brain' Prototype on frozen `{winner_arm}` ===", flush=True)

    all_out: dict[str, Any] = {}
    for seed in seeds:
        out_f = OUT_DIR / f"5a4_unified_{winner_arm}_s{seed}.json"
        if out_f.exists() and not overwrite:
            print(f"[Skip existing] {out_f.name}", flush=True)
            all_out[f"s{seed}"] = json.loads(out_f.read_text(encoding="utf-8"))
            continue

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        ckpt = OUT_DIR / "ckpts" / f"{winner_arm}_s{seed}.pt"
        backbone = load_ckpt_5a(ckpt, device)
        bb_ref_val = eval_val_full(backbone, val_arr, tok_bytes, seq_len=256, batch_size=16, device=device)
        bb_sd_before = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}

        mem_cfg = UnifiedBrain5AConfig(
            store_neurons=cfg4["store_neurons"],
            store_dim=cfg4["store_dim"],
            store_banks=cfg4["store_banks"],
            topk_neurons=cfg4["topk_neurons"],
            verbatim_slots=cfg4["verbatim_slots"],
        )
        brain = UnifiedBrain5A(backbone, mem_cfg).to(device)
        brain.init_fwem_adapter_seeded(seed=seed)

        adapter_params = [p for n, p in brain.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        assert all(not p.requires_grad for p in brain.backbone.parameters())
        opt = torch.optim.AdamW(adapter_params, lr=cfg4["lr"], betas=(0.9, 0.95), weight_decay=cfg4["wd"])
        warmup = max(30, int(0.08 * cfg4["steps"]))
        data_rng = np.random.default_rng(seed + 4000)
        off = brain.mem_cfg.tok_offset

        sync_device(device)
        t0 = time.perf_counter()
        history = []
        brain.train()
        brain.backbone.eval()

        for step in range(1, cfg4["steps"] + 1):
            mult = cosine_lr_mult(step - 1, warmup, cfg4["steps"], min_ratio=0.1)
            for pg in opt.param_groups:
                pg["lr"] = cfg4["lr"] * mult

            b = generate_episode_batch(cfg4["batch_size"], n_chunks=4, split="train", rng=data_rng, query_mix=DEFAULT_QUERY_MIX)
            t_full = batch_to_tensors(b, device)

            # Exact gradient-equivalent micro-batching (micro_b=6 x 4 = exact batch_size=24!) to stay
            # strictly < 3,200 MiB VRAM on GTX 1650 while preserving identical per-step gradients!
            opt.zero_grad(set_to_none=True)
            B_tot = int(cfg4["batch_size"])
            micro_b = 6
            n_micro = B_tot // micro_b
            assert B_tot % micro_b == 0
            ce_accum = 0.0
            gate_accum = 0.0
            for mb in range(n_micro):
                s0, s1 = mb * micro_b, (mb + 1) * micro_b
                chunks_g = t_full["chunks"][s0:s1] + off
                q_pref_g = t_full["q_prefix"][s0:s1] + off
                q_ans_g = t_full["q_ans_in"][s0:s1] + off
                q_tgt_raw = t_full["q_targets"][s0:s1]
                q_tgt_g = torch.where(q_tgt_raw == -100, q_tgt_raw, q_tgt_raw + off)
                needs_mb = t_full["q_needs_mem"][s0:s1]

                store = brain.write_all_chunks(chunks_g, mem_enabled=True)
                # Teacher-force exact gate_action during training so local turns train the short-circuit skip path!
                out = brain.forward_queries(q_pref_g, q_ans_g, store=store, gate_action=needs_mb)

                tok_ce = F.cross_entropy(
                    out["ans_logits"].reshape(-1, brain.backbone.cfg.vocab_size),
                    q_tgt_g.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(q_tgt_g.shape)
                valid = (q_tgt_g != -100).float()
                ce_mb = ((tok_ce * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).mean()
                gate_mb = F.binary_cross_entropy_with_logits(out["gate_logits"], needs_mb)
                loss_mb = (ce_mb + 0.5 * gate_mb) / float(n_micro)
                assert torch.isfinite(loss_mb), f"5A.4 s{seed} non-finite loss at step {step}!"
                loss_mb.backward()
                ce_accum += float(ce_mb.item()) / float(n_micro)
                gate_accum += float(gate_mb.item()) / float(n_micro)

            torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
            opt.step()

            if step in (150, 300, 450, cfg4["steps"]):
                history.append({"step": step, "ce_loss": round(ce_accum, 4), "gate_loss": round(gate_accum, 4)})
                print(
                    f"  [5A.4 s{seed} st={step:3d}/{cfg4['steps']} {time.perf_counter()-t0:5.1f}s] "
                    f"ce={ce_accum:.4f} gate={gate_accum:.4f}",
                    flush=True,
                )

        sync_device(device)
        train_sec = round(time.perf_counter() - t0, 1)
        peak_vram = get_peak_vram_mib(device)
        assert peak_vram < 3200.0, f"5A.4 s{seed} VRAM {peak_vram} >= 3200 MiB"

        # 1. Verify exact 0.00% interference on val.bin LM PPL & 0.00e+00 backbone slow-weight mutation!
        brain.eval()
        bb_mut = max(float((v.detach().cpu() - bb_sd_before[k]).abs().max().item()) for k, v in brain.backbone.state_dict().items())
        with torch.no_grad():
            x_v = torch.from_numpy(val_arr[:512].reshape(2, 256).astype(np.int64)).to(device)
            lm_parity_diff = float((brain.backbone(x_v) - brain.forward_lm(x_v, memory_enabled=False)).abs().max().item())
        lm_val_check = eval_val_full(
            brain.backbone, val_arr, tok_bytes, seq_len=256, batch_size=16, device=device, quant_override="none"
        )
        assert bb_mut == 0.0 and lm_parity_diff == 0.0 and lm_val_check["val_ppl"] == bb_ref_val["val_ppl"]

        # 2. Full Episodic Suite (ID4, OOD8, Mem-Off, Key-Deranged, INT8 FWEM, W4-all + INT8 FWEM, Intra-Chunk, Gate-0 Verbatim)
        n_ep = cfg4["n_eval_episodes"]
        evals = {
            "id4_on": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=True),
            "id4_off": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=False),
            "id4_deranged": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=True, derange_entities=True),
            "id4_int8_fwem": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=True, store_precision="int8"),
            "id4_w4_int8": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=True, store_precision="int8", quant_override="w4a8_all"),
            "ood8_on": _eval_unified_episodic(brain, 8, device, n_episodes=n_ep, mem_enabled=True),
            "ood8_off": _eval_unified_episodic(brain, 8, device, n_episodes=n_ep, mem_enabled=False),
            "ood8_int8_fwem": _eval_unified_episodic(brain, 8, device, n_episodes=n_ep, mem_enabled=True, store_precision="int8"),
            "ood8_w4_int8": _eval_unified_episodic(brain, 8, device, n_episodes=n_ep, mem_enabled=True, store_precision="int8", quant_override="w4a8_all"),
            "id4_fwem_only": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=True, disable_verbatim=True),
            "id4_verbatim_only": _eval_unified_episodic(brain, 4, device, n_episodes=n_ep, mem_enabled=True, disable_fwem_read=True),
            "id4_gate0_forced": _eval_unified_episodic(brain, 4, device, n_episodes=64, mem_enabled=True, force_gate_action=0.0),
            "intra_chunk_overwrite_int8": _eval_intra_chunk_overwrite_stress(brain, device, n_episodes=cfg4["intra_chunk_stress_episodes"], store_precision="int8"),
        }

        # Transparent REVIEW_3H H1 ablation + GPU/CPU Latency benchmark on s42
        h1_ablation = {}
        latency = {}
        if seed == 42:
            h1_ablation = {
                "id4_h_only_key": _eval_unified_episodic(brain, 4, device, n_episodes=64, mem_enabled=True, key_mode="h_only"),
                "id4_x0_only_key": _eval_unified_episodic(brain, 4, device, n_episodes=64, mem_enabled=True, key_mode="x0_only"),
                "id4_no_res_highway": _eval_unified_episodic(brain, 4, device, n_episodes=64, mem_enabled=True, use_res_highway=False),
            }
            latency = _benchmark_unified_latency(brain, device)

        rec = {
            "winner_arm": winner_arm,
            "seed": seed,
            "train_sec": train_sec,
            "peak_vram_mib": peak_vram,
            "adapter_params": brain.adapter_param_count(),
            "store_accounting": brain.store_bytes_accounting(),
            "lm_interference": {
                "backbone_slow_weight_mutation_diff": bb_mut,
                "lm_mem_off_logit_diff": lm_parity_diff,
                "val_ppl_before": bb_ref_val["val_ppl"],
                "val_ppl_after": lm_val_check["val_ppl"],
                "val_ppl_delta": round(lm_val_check["val_ppl"] - bb_ref_val["val_ppl"], 6),
            },
            "history": history,
            "evals": evals,
            "h1_ablation_s42": h1_ablation,
            "latency_s42": latency,
        }
        # Save compact adapter-only state_dict for independent CPU audit verification!
        ckpt_dir = OUT_DIR / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        adapter_sd = {k: v.detach().cpu() for k, v in brain.state_dict().items() if not k.startswith("backbone.")}
        torch.save({"winner_arm": winner_arm, "seed": seed, "mem_cfg": asdict(mem_cfg), "adapter_state_dict": adapter_sd}, str(ckpt_dir / f"5a4_adapter_{winner_arm}_s{seed}.pt"))

        out_f.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        all_out[f"s{seed}"] = rec
        print(
            f"  [DONE 5A.4 s{seed}] LM_diff=0.0 | ID4: Gist={evals['id4_on']['gist_all_acc']:.1f}% "
            f"(Off={evals['id4_off']['gist_all_acc']:.1f}%, Der={evals['id4_deranged']['gist_all_acc']:.1f}%) "
            f"VerbEM={evals['id4_on']['verbatim_em_acc']:.1f}% (g0={evals['id4_gate0_forced']['verbatim_em_acc']:.1f}%) "
            f"Loc={evals['id4_on']['local_acc']:.1f}% F1={evals['id4_on']['gate_f1']:.1f}% | "
            f"OOD8 W4+I8: Gist={evals['ood8_w4_int8']['gist_all_acc']:.1f}% Ovw={evals['ood8_w4_int8']['gist_overwrite_acc']:.1f}% "
            f"Stale={evals['ood8_w4_int8']['stale_fact_rate']:.1f}% VerbEM={evals['ood8_w4_int8']['verbatim_em_acc']:.1f}% "
            f"Loc={evals['ood8_w4_int8']['local_acc']:.1f}% | IntraOvw={evals['intra_chunk_overwrite_int8']['intra_new_acc']:.1f}%",
            flush=True,
        )
        del brain, backbone, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return all_out


# ===========================================================================
# MACHINE-ENFORCED PRE-REGISTRATION SUMMARIZER (Exact float64 Family & Pooled Holm)
# ===========================================================================

def _extract_5a_metric(stage: str, arm: str, metric: str, seed: int, winner_arm: str) -> float:
    if stage == "5a1":
        d = json.loads((OUT_DIR / f"{arm}_s{seed}.json").read_text(encoding="utf-8"))
        if metric == "val_ppl":
            return float(d["val_ppl"])
        if metric == "test_ppl":
            return float(d["test_eval"]["fp32"]["val_ppl"])
        if metric.startswith("ptq:"):
            return float(d["ptq"][metric.split(":", 1)[1]]["val_ppl"])
        raise ValueError(metric)
    if stage == "5a2":
        d = json.loads((OUT_DIR / f"5a2_{winner_arm}_s{seed}.json").read_text(encoding="utf-8"))
        if metric == "val_ppl":
            return float(d["arms"][arm]["val"]["ppl"])
        if metric == "test_ppl":
            return float(d["arms"][arm]["test"]["ppl"])
        raise ValueError(metric)
    if stage == "5a3":
        d = json.loads((OUT_DIR / f"5a3_{winner_arm}_s{seed}.json").read_text(encoding="utf-8"))
        return float(d["arms"][arm][metric])
    if stage == "5a4":
        d = json.loads((OUT_DIR / f"5a4_unified_{winner_arm}_s{seed}.json").read_text(encoding="utf-8"))
        return float(d["evals"][arm][metric])
    raise ValueError(stage)


def summarize_prereg(prereg: dict, sha: str) -> dict[str, Any]:
    seeds = prereg["seeds"]
    win_info = json.loads((OUT_DIR / "5a1_winner.json").read_text(encoding="utf-8"))
    winner_arm = win_info["winner_arm"]
    print(f"\n=== Machine-Enforced Gate 5A Pre-Registration Summary (SHA-256: {sha[:16]}... | winner={winner_arm}) ===", flush=True)

    tests_out: list[dict[str, Any]] = []
    for h in prereg["hypotheses"]:
        a_vals = [_extract_5a_metric(h["stage"], h["arm"], h["metric"], s, winner_arm) for s in seeds]
        b_vals = [_extract_5a_metric(h["stage"], h["base"], h["metric"], s, winner_arm) for s in seeds]
        st = paired_stats_full(a_vals, b_vals)
        # Check directional consistency for one-sided hypotheses
        dir_ok = True
        if h["direction"] == "lower":
            dir_ok = st["delta_mean"] < 0.0
        elif h["direction"] == "higher":
            dir_ok = st["delta_mean"] > 0.0
        tests_out.append({**h, **st, "direction_ok": dir_ok})

    fams = sorted(set(t["family"] for t in tests_out))
    for fam in fams:
        idxs = [i for i, t in enumerate(tests_out) if t["family"] == fam]
        adj = holm_bonferroni_exact([tests_out[i]["p_value_exact"] for i in idxs])
        for i, ph in zip(idxs, adj):
            tests_out[i]["p_holm_family"] = round(ph, 6)
            tests_out[i]["p_holm_family_exact"] = ph

    adj_pool = holm_bonferroni_exact([t["p_value_exact"] for t in tests_out])
    for t, ph in zip(tests_out, adj_pool):
        t["p_holm_pooled"] = round(ph, 6)
        t["p_holm_pooled_exact"] = ph
        t["sig_family"] = bool(t["direction_ok"] and t["p_holm_family_exact"] < 0.05)
        t["sig_pooled"] = bool(t["direction_ok"] and ph < 0.05)

    for t in tests_out:
        tag = "SIG_POOL" if t["sig_pooled"] else ("SIG_FAM" if t["sig_family"] else "NS")
        print(
            f"  {t['id']:4s} [{t['family']:7s}] {t['arm']:25s} vs {t['base']:22s} ({t['metric']:18s}) "
            f"| d={t['delta_mean']:+8.3f} | p={t['p_value']:.5f} | ph_f={t['p_holm_family']:.5f} "
            f"| ph_p={t['p_holm_pooled']:.5f} [{tag}]",
            flush=True,
        )

    summary = {
        "prereg_sha256": sha,
        "winner_5a1": win_info,
        "seeds": seeds,
        "n_hypotheses": len(tests_out),
        "n_sig_family": sum(1 for t in tests_out if t["sig_family"]),
        "n_sig_pooled": sum(1 for t in tests_out if t["sig_pooled"]),
        "hypotheses": tests_out,
    }
    out_p = OUT_DIR / "summary_gate5a.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nSaved Gate 5A summary ({summary['n_sig_family']}/{len(tests_out)} fam-Holm, "
        f"{summary['n_sig_pooled']}/{len(tests_out)} pooled-Holm) -> {out_p}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True, choices=["5a1", "5a2", "5a3", "5a4", "summarize", "all"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    prereg, sha = load_verified_prereg()
    if args.stage in ("5a1", "all"):
        run_stage_5a1(prereg, overwrite=args.overwrite)
    if args.stage in ("5a2", "all"):
        run_stage_5a2(prereg, overwrite=args.overwrite)
    if args.stage in ("5a3", "all"):
        run_stage_5a3(prereg, overwrite=args.overwrite)
    if args.stage in ("5a4", "all"):
        run_stage_5a4(prereg, overwrite=args.overwrite)
    if args.stage in ("summarize", "all"):
        summarize_prereg(prereg, sha)


if __name__ == "__main__":
    main()
