"""Phase 5.5 — Gate 5X Track 5X.1 Runner: Clean-Room Goodfire K-FAC Curvature Spectrum Audit.

Trains matched `12.8M` `champ_g6 + Engram` (`5x_kfac_champ_g6`) vs `12.6M` `Dense` (`5x_kfac_dense`)
across `2` seeds (`42, 43`) on the controlled 4-axis mixed curriculum (WikiText-103 prose,
ProntoQA + Mod53 held-out logic, held-out Open-Book QA, 4,000 static Closed-Book facts).

Then runs:
  1. Clean-room `2.50-bpw` Log2Bit STE polish (100 steps, backbone frozen, `rel_fkl`) on `champ_g6`'s
     Engram tables so we test BOTH FP32 Engram AND deployed Tier-1 `2.50-bpw` Engram!
  2. Exact label-free Monte Carlo K-FAC (`A_l = E[a a^T]`, `G_l = E[g g^T]`, ZERO labels!) across
     all core transformer linear layers (`q/k/v/o/g_proj`, `w_gate/up/down`).
  3. Exact Kronecker eigenbasis projection (`U_G^T W U_A`) ablating bottom `{0%, 25%, 50%, 75%}`
     low-curvature directions and measuring exact retention across all 4 axes + `W4-all` PTQ.
  4. Saves temporary `s42` FP16 checkpoints in `results/phase5_gate5x/tmp_ckpts/` for independent
     CPU-only audit (deleted cleanly post-audit!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FConfig, Phase3FLM, init_model_3f_name_seeded
from math_for_llms.phase3.train_3f import cosine_lr_mult
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5v_track2_tier1 import (
    LOG2BIT_LEVELS,
    pack_log2bit_numpy,
    quantize_log2bit_ste,
    unpack_log2bit_rows_numpy,
)
from math_for_llms.phase5.gate5x_configs import get_gate5x_configs
from math_for_llms.phase5.gate5x_kfac import (
    build_kfac_pruned_model,
    estimate_label_free_kfac,
)
from math_for_llms.phase5.gate5x_track1_data import (
    WT103_DIR,
    Track5X1Pools,
    build_fixed_eval_sets,
    build_track5x1_pools,
    sample_mixed_train_batch,
    verify_track5x1_disjointness,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5x"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"


def make_optimizers_3f_5x(
    model: Phase3FLM,
    lr: float = 2.5e-3,
    lr_muon: float = 0.02,
    wd: float = 0.05,
    engram_lr: float = 3e-3,
) -> tuple[HybridMuon, torch.optim.SparseAdam | None, list[nn.Parameter]]:
    muon_p: list[nn.Parameter] = []
    adamw_p: list[nn.Parameter] = []
    sparse_p: list[nn.Parameter] = []
    dense_all: list[nn.Parameter] = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and model.cfg.engram_sparse:
            sparse_p.append(p)
            continue
        dense_all.append(p)
        is_special = any(k in n for k in ("tok_emb", "direct_ag", "g_proj", "engram_modules"))
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)

    opt_dense = HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode="muon",
    )
    opt_sparse = torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8) if sparse_p else None
    return opt_dense, opt_sparse, dense_all


def save_phase3f_ckpt_fp16(model: Phase3FLM, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    torch.save({"cfg": dict(model.cfg.__dict__), "state_dict_fp16": sd, "meta": extra_meta or {}}, str(path))


def load_phase3f_ckpt_fp16(path: Path, device: torch.device) -> tuple[Phase3FLM, dict[str, Any]]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    c_raw = dict(obj["cfg"])
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in c_raw and isinstance(c_raw[k], list):
            c_raw[k] = tuple(c_raw[k])
    cfg = Phase3FConfig(**c_raw)
    m = Phase3FLM(cfg)
    m.load_state_dict({k: v.float() for k, v in obj["state_dict_fp16"].items()}, strict=True)
    return m.to(device).eval(), obj.get("meta", {})


# ---------------------------------------------------------------------------
# Exact 4-Axis Evaluation (Logic, Open-Book QA, Closed-Book Facts, WT103 Val)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_exact_match_set(
    model: Phase3FLM,
    items: list[tuple[list[int], list[int]]],
    device: torch.device,
    batch_size: int = 32,
    quant_override: str = "none",
) -> float:
    """Exact greedy teacher-forced multi-token answer accuracy (`100.0 * exact_hits / N`).

    For every `(prompt_ids, answer_ids)`, checks that `argmax(logits)` at every answer position
    matches `answer_ids` identically (exact match for 1-token OR multi-token answers!).
    """
    was_training = model.training
    model.eval()
    hits = 0
    total = len(items)

    # Group by sequence length `(len(prompt) + len(answer))` for zero-pad fast batching
    by_len: dict[int, list[tuple[list[int], list[int]]]] = {}
    for p_ids, a_ids in items:
        by_len.setdefault(len(p_ids) + len(a_ids), []).append((p_ids, a_ids))

    for seq_l, bucket in by_len.items():
        for st in range(0, len(bucket), batch_size):
            chunk = bucket[st : st + batch_size]
            B = len(chunk)
            inp = torch.empty((B, seq_l - 1), dtype=torch.int64)
            for bi, (p_ids, a_ids) in enumerate(chunk):
                full = p_ids + a_ids
                inp[bi] = torch.tensor(full[:-1], dtype=torch.int64)
            logits = model(inp.to(device), quant_override=quant_override)
            preds = torch.argmax(logits, dim=-1).cpu()
            for bi, (p_ids, a_ids) in enumerate(chunk):
                p_len = len(p_ids)
                a_len = len(a_ids)
                pred_ans = preds[bi, p_len - 1 : p_len - 1 + a_len].tolist()
                if pred_ans == a_ids:
                    hits += 1

    if was_training:
        model.train()
    return round(100.0 * hits / max(1, total), 2)


@torch.no_grad()
def eval_wt103_val(
    model: Phase3FLM,
    wt_val: np.ndarray,
    seq_len: int,
    device: torch.device,
    batch_size: int = 32,
    quant_override: str = "none",
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_seqs = min(512, (len(wt_val) - 1) // seq_len)
    tot_nll = 0.0
    tot_tok = 0
    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([wt_val[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([wt_val[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        logits = model(torch.from_numpy(x_np).to(device), quant_override=quant_override)
        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            torch.from_numpy(y_np).to(device).reshape(-1),
            reduction="sum",
        )
        tot_nll += float(nll.item())
        tot_tok += int(B * seq_len)
    if was_training:
        model.train()
    mn = tot_nll / max(1, tot_tok)
    return {"tokens": tot_tok, "nll": round(mn, 5), "ppl": round(math.exp(min(mn, 20.0)), 3)}


def evaluate_all_4_axes(
    model: Phase3FLM,
    eval_sets: dict[str, list[tuple[list[int], list[int]]]],
    wt_val: np.ndarray,
    device: torch.device,
    eval_w4: bool = True,
) -> dict[str, Any]:
    pq = eval_exact_match_set(model, eval_sets["prontoqa_test"], device)
    m53 = eval_exact_match_set(model, eval_sets["mod53_test"], device)
    ob = eval_exact_match_set(model, eval_sets["openbook_test"], device)
    cb = eval_exact_match_set(model, eval_sets["closedbook_mem"], device)
    logic_mean = round(0.5 * (pq + m53), 2)
    logic_ob_mean = round((pq + m53 + ob) / 3.0, 2)
    wt_fp32 = eval_wt103_val(model, wt_val, model.cfg.seq_len, device, quant_override="none")
    out: dict[str, Any] = {
        "prontoqa_test_acc": pq,
        "mod53_test_acc": m53,
        "logic_mean_acc": logic_mean,
        "openbook_test_acc": ob,
        "logic_openbook_mean_acc": logic_ob_mean,
        "closedbook_mem_acc": cb,
        "wt103_val_fp32_ppl": wt_fp32["ppl"],
        "wt103_val_fp32_nll": wt_fp32["nll"],
    }
    if eval_w4:
        wt_w4 = eval_wt103_val(model, wt_val, model.cfg.seq_len, device, quant_override="w4a8_all")
        out["wt103_val_w4_all_ppl"] = wt_w4["ppl"]
        out["wt103_val_w4_all_nll"] = wt_w4["nll"]
    return out


# ---------------------------------------------------------------------------
# Clean-Room 2.50-bpw Log2Bit STE Engram Polish (Backbone 100% Frozen!)
# ---------------------------------------------------------------------------

def apply_log2bit_2p5bpw_engram_polish(
    base_model: Phase3FLM,
    pools: Track5X1Pools,
    wt_train: np.ndarray,
    device: torch.device,
    steps: int = 100,
    seed: int = 42,
) -> tuple[Phase3FLM, dict[str, Any]]:
    """Compress `base_model`'s Engram tables to exact `2.50-bpw` Log2Bit via short STE polish.

    Backbone weights are 100% frozen; only Engram tables are updated via `rel_fkl` against the
    frozen FP32 teacher, then bit-packed via `pack_log2bit_numpy` and reloaded into the model
    so evaluation uses the EXACT bit-packed `2.50-bpw` weights!
    """
    teacher = copy.deepcopy(base_model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(base_model).to(device).eval()
    for n, p in student.named_parameters():
        if "engram_modules." in n and ".tables." in n:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    # Temporarily disable sparse flag on student tables for dense STE polish
    table_params: list[nn.Parameter] = []
    for mod in student.engram_modules.values():
        for tab in mod.tables:
            tab.sparse = False
            table_params.append(tab.weight)

    opt = torch.optim.Adam(table_params, lr=2.5e-3, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed + 55100)

    # Patch embedding forward with STE during polish
    orig_forwards = []
    for mod in student.engram_modules.values():
        for tab in mod.tables:
            orig_forwards.append((tab, tab.forward))

            def _make_ste_fwd(t_mod):
                def _ste_fwd(idx):
                    wq = quantize_log2bit_ste(t_mod.weight)
                    return F.embedding(idx, wq)
                return _ste_fwd

            tab.forward = _make_ste_fwd(tab)  # type: ignore[method-assign]

    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        xs_np, _ = sample_mixed_train_batch(pools, wt_train, rng, seq_len=student.cfg.seq_len, batch_size=32)
        x = torch.from_numpy(xs_np).to(device)
        with torch.no_grad():
            t_logits = teacher(x).float()
            t_probs = F.softmax(t_logits, dim=-1)
        s_logits = student(x).float()
        loss = F.kl_div(F.log_softmax(s_logits, dim=-1), t_probs, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Restore original forwards and hard-pack/unpack exact 2.50-bpw weights!
    for tab, orig_f in orig_forwards:
        tab.forward = orig_f  # type: ignore[method-assign]
        tab.sparse = student.cfg.engram_sparse

    total_bytes = 0
    total_weights = 0
    with torch.no_grad():
        for mod in student.engram_modules.values():
            for tab in mod.tables:
                w_np = tab.weight.detach().cpu().float().numpy()
                packed, scales = pack_log2bit_numpy(w_np, levels=LOG2BIT_LEVELS)
                total_bytes += int(packed.nbytes + scales.nbytes)
                total_weights += int(w_np.size)
                all_idx = np.arange(w_np.shape[0], dtype=np.int64)
                w_deq = unpack_log2bit_rows_numpy(packed, scales, all_idx, levels=LOG2BIT_LEVELS)
                tab.weight.copy_(torch.from_numpy(w_deq).to(device=tab.weight.device, dtype=tab.weight.dtype))

    exact_bpw = 8.0 * total_bytes / max(1, total_weights)
    student.eval()
    del teacher, opt
    if device.type == "mps":
        torch.mps.empty_cache()

    return student, {
        "ste_steps": steps,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "exact_bpw_incl_scales": round(exact_bpw, 4),
        "packed_mib": round(total_bytes / (1024.0 * 1024.0), 3),
    }


# ---------------------------------------------------------------------------
# Train & Audit One Model Arm × Seed
# ---------------------------------------------------------------------------

def run_track5x1_arm_seed(
    arm: str,
    seed: int,
    pools: Track5X1Pools,
    wt_train: np.ndarray,
    wt_val: np.ndarray,
    eval_sets: dict[str, list[tuple[list[int], list[int]]]],
    calib_batches: list[torch.Tensor],
    device: torch.device,
    steps: int = 2400,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"t1_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"t1_{arm}_s{seed}_fp16.pt"
    ckpt_2p5_path = TMP_CKPT_DIR / f"t1_{arm}_2p5bpw_s{seed}_fp16.pt"
    if out_path.exists() and not overwrite and (seed != 42 or ckpt_path.exists()):
        print(f"[Reuse Track 5X.1] {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfgs = get_gate5x_configs()
    cfg = cfgs[arm]
    model = Phase3FLM(cfg).to(device)
    init_model_3f_name_seeded(model, seed)
    opt_dense, opt_sparse, dense_all = make_optimizers_3f_5x(model)

    rng = np.random.default_rng(seed * 10007 + 51)
    warmup = max(50, steps // 20)
    t0 = time.perf_counter()
    print(
        f"\n=== Track 5X.1 Train: {arm} s{seed} (act={model.active_param_count()/1e6:.2f}M, "
        f"tot={model.param_count()/1e6:.2f}M, steps={steps}) ===",
        flush=True,
    )

    model.train()
    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step, steps, warmup, min_ratio=0.1)
        for pg in opt_dense.param_groups:
            pg["lr"] = pg["base_lr"] * mult if "base_lr" in pg else pg["lr"]
        if step == 1:
            for pg in opt_dense.param_groups:
                pg["base_lr"] = pg["lr"]
            if opt_sparse is not None:
                for pg in opt_sparse.param_groups:
                    pg["base_lr"] = pg["lr"]
        if opt_sparse is not None:
            for pg in opt_sparse.param_groups:
                pg["lr"] = pg["base_lr"] * mult

        xs_np, ys_np = sample_mixed_train_batch(pools, wt_train, rng, seq_len=cfg.seq_len, batch_size=32)
        x = torch.from_numpy(xs_np).to(device)
        y = torch.from_numpy(ys_np).to(device)

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse is not None:
            opt_sparse.step()

        if step in (1, 600, 1200, 1800, steps):
            sync_device(device)
            dt = time.perf_counter() - t0
            ev_q = evaluate_all_4_axes(model, eval_sets, wt_val, device, eval_w4=False)
            print(
                f"  [{arm} s{seed}] st={step:4d}/{steps} ({dt:5.1f}s) | loss={float(loss.item()):.3f} | "
                f"PQ={ev_q['prontoqa_test_acc']:5.1f}% Mod53={ev_q['mod53_test_acc']:5.1f}% "
                f"OB={ev_q['openbook_test_acc']:5.1f}% CB={ev_q['closedbook_mem_acc']:5.1f}% | "
                f"WT_val={ev_q['wt103_val_fp32_ppl']:.2f}",
                flush=True,
            )

    train_wall = round(time.perf_counter() - t0, 1)
    model.eval()
    if seed == 42:
        save_phase3f_ckpt_fp16(model, ckpt_path, extra_meta={"arm": arm, "seed": seed})

    # Clean-room label-free K-FAC estimation (ZERO labels!)
    t_kf = time.perf_counter()
    spectra, kfac_diag = estimate_label_free_kfac(model, calib_batches, device=device, mc_samples=1, seed=202658 + seed)
    assert kfac_diag["frobenius_identity_check"]["pass"], f"K-FAC Frobenius check failed: {kfac_diag['frobenius_identity_check']}"
    kfac_wall = round(time.perf_counter() - t_kf, 1)
    print(
        f"  [K-FAC {arm} s{seed}] {kfac_diag['num_core_layers']} layers, "
        f"erank={kfac_diag['mean_erank_frac']:.4f}, top10_mass={kfac_diag['mean_top10pct_curv_mass']:.4f}, "
        f"fro_err={kfac_diag['frobenius_identity_check']['max_rel_fro_err']:.2e} ({kfac_wall:.1f}s)",
        flush=True,
    )

    # Sweep low-curvature pruning fractions: 0%, 25%, 50%, 75%
    pruning_sweep: dict[str, Any] = {}
    base_metrics: dict[str, Any] | None = None
    for p_frac in (0.0, 0.25, 0.50, 0.75):
        tag = f"prune_{int(round(p_frac * 100)):02d}"
        if p_frac == 0.0:
            m_eval = model
            p_stats = {"prune_bottom_frac": 0.0, "top_kept_pct": 100.0, "mean_kept_dim_frac": 1.0, "mean_kept_weight_energy_frac": 1.0, "mean_kept_curvature_mass_frac": 1.0, "max_rel_fro_err": 0.0}
        else:
            m_eval, p_stats = build_kfac_pruned_model(model, spectra, prune_bottom_frac=p_frac)
        m_eval = m_eval.to(device).eval()
        ax = evaluate_all_4_axes(m_eval, eval_sets, wt_val, device, eval_w4=True)
        if p_frac == 0.0:
            base_metrics = ax
        assert base_metrics is not None
        # Relative retention (% of unpruned 0% baseline accuracy)
        ret = {
            "prontoqa_ret_pct": round(100.0 * ax["prontoqa_test_acc"] / max(base_metrics["prontoqa_test_acc"], 1e-6), 2),
            "mod53_ret_pct": round(100.0 * ax["mod53_test_acc"] / max(base_metrics["mod53_test_acc"], 1e-6), 2),
            "logic_mean_ret_pct": round(100.0 * ax["logic_mean_acc"] / max(base_metrics["logic_mean_acc"], 1e-6), 2),
            "openbook_ret_pct": round(100.0 * ax["openbook_test_acc"] / max(base_metrics["openbook_test_acc"], 1e-6), 2),
            "logic_openbook_ret_pct": round(100.0 * ax["logic_openbook_mean_acc"] / max(base_metrics["logic_openbook_mean_acc"], 1e-6), 2),
            "closedbook_ret_pct": round(100.0 * ax["closedbook_mem_acc"] / max(base_metrics["closedbook_mem_acc"], 1e-6), 2),
        }
        ret["gap_logic_ob_minus_cb_pp"] = round(ret["logic_openbook_ret_pct"] - ret["closedbook_ret_pct"], 2)
        pruning_sweep[tag] = {"prune_stats": p_stats, "metrics": ax, "retention": ret}
        print(
            f"    [{arm} s{seed} {tag}] PQ={ax['prontoqa_test_acc']:5.1f}% Mod53={ax['mod53_test_acc']:5.1f}% "
            f"OB={ax['openbook_test_acc']:5.1f}% CB={ax['closedbook_mem_acc']:5.1f}% | "
            f"ret(Logic+OB={ret['logic_openbook_ret_pct']:5.1f}%, CB={ret['closedbook_ret_pct']:5.1f}%, "
            f"gap={ret['gap_logic_ob_minus_cb_pp']:+6.2f}pp) | WT={ax['wt103_val_fp32_ppl']:.2f}/{ax['wt103_val_w4_all_ppl']:.2f}",
            flush=True,
        )
        if p_frac > 0.0:
            del m_eval

    # Also test Tier-1 2.50-bpw Log2Bit STE Engram on `5x_kfac_champ_g6` (at 0% and 50% core pruning!)
    engram_2p5_audit: dict[str, Any] | None = None
    if cfg.use_engram:
        m_2p5, pol_info = apply_log2bit_2p5bpw_engram_polish(model, pools, wt_train, device=device, steps=100, seed=seed)
        if seed == 42:
            save_phase3f_ckpt_fp16(m_2p5, ckpt_2p5_path, extra_meta={"arm": f"{arm}_2p5bpw", "seed": seed, **pol_info})
        ax_0 = evaluate_all_4_axes(m_2p5, eval_sets, wt_val, device, eval_w4=True)
        m_2p5_p50, _ = build_kfac_pruned_model(m_2p5, spectra, prune_bottom_frac=0.50)
        m_2p5_p50 = m_2p5_p50.to(device).eval()
        ax_50 = evaluate_all_4_axes(m_2p5_p50, eval_sets, wt_val, device, eval_w4=True)
        engram_2p5_audit = {
            "polish_info": pol_info,
            "prune_00": ax_0,
            "prune_50": ax_50,
            "prune_50_retention": {
                "logic_openbook_ret_pct": round(100.0 * ax_50["logic_openbook_mean_acc"] / max(ax_0["logic_openbook_mean_acc"], 1e-6), 2),
                "closedbook_ret_pct": round(100.0 * ax_50["closedbook_mem_acc"] / max(ax_0["closedbook_mem_acc"], 1e-6), 2),
            },
        }
        print(
            f"    [{arm} s{seed} Tier-1 2.50-bpw Engram ({pol_info['packed_mib']}MiB)] "
            f"p00 CB={ax_0['closedbook_mem_acc']:5.1f}% -> p50 CB={ax_50['closedbook_mem_acc']:5.1f}% "
            f"(ret={engram_2p5_audit['prune_50_retention']['closedbook_ret_pct']:5.1f}%), "
            f"Logic+OB ret={engram_2p5_audit['prune_50_retention']['logic_openbook_ret_pct']:5.1f}%",
            flush=True,
        )
        del m_2p5, m_2p5_p50

    res = {
        "arm": arm,
        "seed": seed,
        "active_params": int(model.active_param_count()),
        "total_params": int(model.param_count()),
        "steps": steps,
        "train_wall_sec": train_wall,
        "kfac_wall_sec": kfac_wall,
        "kfac_diagnostics": {k: v for k, v in kfac_diag.items() if k != "layers"},
        "pruning_sweep": pruning_sweep,
        "tier1_2p5bpw_engram": engram_2p5_audit,
    }
    dump_json_strict(out_path, res)
    del model, opt_dense, opt_sparse, spectra
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def run_track5x1_all(steps: int = 2400, overwrite: bool = False) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = setup_cuda_guardrail(0.78)
    pools = build_track5x1_pools()
    disj = verify_track5x1_disjointness(pools)
    wt_train = np.memmap(str(WT103_DIR / "train.bin"), dtype=np.uint16, mode="r")
    wt_val = np.memmap(str(WT103_DIR / "val.bin"), dtype=np.uint16, mode="r")
    eval_sets = build_fixed_eval_sets(pools)

    # Fixed unlabeled calibration batches drawn from training mixture (16 x 16 x 256 = 65,536 tokens; ZERO labels!)
    calib_rng = np.random.default_rng(2026580)
    calib_batches: list[torch.Tensor] = []
    for _ in range(8):
        xs_np, _ = sample_mixed_train_batch(pools, wt_train, calib_rng, seq_len=256, batch_size=32)
        calib_batches.append(torch.from_numpy(xs_np[:16].copy()))
        calib_batches.append(torch.from_numpy(xs_np[16:].copy()))

    runs: dict[str, dict[int, dict[str, Any]]] = {"5x_kfac_dense": {}, "5x_kfac_champ_g6": {}}
    for arm in ("5x_kfac_dense", "5x_kfac_champ_g6"):
        for seed in (42, 43):
            runs[arm][seed] = run_track5x1_arm_seed(
                arm=arm,
                seed=seed,
                pools=pools,
                wt_train=wt_train,
                wt_val=wt_val,
                eval_sets=eval_sets,
                calib_batches=calib_batches,
                device=dev,
                steps=steps,
                overwrite=overwrite,
            )

    # Exact 2-seed aggregation
    agg: dict[str, Any] = {}
    for arm in ("5x_kfac_dense", "5x_kfac_champ_g6"):
        r42, r43 = runs[arm][42], runs[arm][43]
        sweep_agg: dict[str, Any] = {}
        for tag in ("prune_00", "prune_25", "prune_50", "prune_75"):
            m42, m43 = r42["pruning_sweep"][tag]["metrics"], r43["pruning_sweep"][tag]["metrics"]
            rt42, rt43 = r42["pruning_sweep"][tag]["retention"], r43["pruning_sweep"][tag]["retention"]
            sweep_agg[tag] = {
                "metrics": {k: round(0.5 * (m42[k] + m43[k]), 3) for k in m42},
                "retention": {k: round(0.5 * (rt42[k] + rt43[k]), 2) for k in rt42},
            }
        entry: dict[str, Any] = {
            "active_params": r42["active_params"],
            "total_params": r42["total_params"],
            "mean_train_wall_sec": round(0.5 * (r42["train_wall_sec"] + r43["train_wall_sec"]), 1),
            "mean_erank_frac": round(0.5 * (r42["kfac_diagnostics"]["mean_erank_frac"] + r43["kfac_diagnostics"]["mean_erank_frac"]), 5),
            "mean_top10pct_curv_mass": round(0.5 * (r42["kfac_diagnostics"]["mean_top10pct_curv_mass"] + r43["kfac_diagnostics"]["mean_top10pct_curv_mass"]), 5),
            "pruning_sweep_2seed_mean": sweep_agg,
        }
        if r42["tier1_2p5bpw_engram"] is not None:
            e42, e43 = r42["tier1_2p5bpw_engram"], r43["tier1_2p5bpw_engram"]
            entry["tier1_2p5bpw_engram_2seed_mean"] = {
                "exact_bpw_incl_scales": e42["polish_info"]["exact_bpw_incl_scales"],
                "packed_mib": e42["polish_info"]["packed_mib"],
                "prune_00_cb_acc": round(0.5 * (e42["prune_00"]["closedbook_mem_acc"] + e43["prune_00"]["closedbook_mem_acc"]), 2),
                "prune_50_cb_acc": round(0.5 * (e42["prune_50"]["closedbook_mem_acc"] + e43["prune_50"]["closedbook_mem_acc"]), 2),
                "prune_50_cb_ret_pct": round(0.5 * (e42["prune_50_retention"]["closedbook_ret_pct"] + e43["prune_50_retention"]["closedbook_ret_pct"]), 2),
                "prune_50_logic_ob_ret_pct": round(0.5 * (e42["prune_50_retention"]["logic_openbook_ret_pct"] + e43["prune_50_retention"]["logic_openbook_ret_pct"]), 2),
            }
        agg[arm] = entry

    d50 = agg["5x_kfac_dense"]["pruning_sweep_2seed_mean"]["prune_50"]["retention"]
    c50 = agg["5x_kfac_champ_g6"]["pruning_sweep_2seed_mean"]["prune_50"]["retention"]
    cb_advantage_pp = round(c50["closedbook_ret_pct"] - d50["closedbook_ret_pct"], 2)

    h5x1_pass = bool(
        d50["logic_openbook_ret_pct"] >= 90.0
        and d50["gap_logic_ob_minus_cb_pp"] >= 35.0
        and c50["closedbook_ret_pct"] >= 80.0
        and cb_advantage_pp >= 30.0
    )

    summary = {
        "track": "5X.1",
        "device": str(dev),
        "disjointness_audit": disj,
        "arms_2seed_mean": agg,
        "hypothesis_H5X1": {
            "dense_p50_logic_ob_ret_pct": d50["logic_openbook_ret_pct"],
            "dense_p50_cb_ret_pct": d50["closedbook_ret_pct"],
            "dense_p50_gap_pp": d50["gap_logic_ob_minus_cb_pp"],
            "champ_g6_p50_logic_ob_ret_pct": c50["logic_openbook_ret_pct"],
            "champ_g6_p50_cb_ret_pct": c50["closedbook_ret_pct"],
            "champ_minus_dense_p50_cb_ret_pp": cb_advantage_pp,
            "pass": h5x1_pass,
        },
    }
    dump_json_strict(OUT_DIR / "summary_5x1_kfac.json", summary)
    print(f"\n=== Track 5X.1 COMPLETE | H5X.1 pass={h5x1_pass} | dense_gap={d50['gap_logic_ob_minus_cb_pp']:+.2f}pp | champ-dense CB={cb_advantage_pp:+.2f}pp ===", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_track5x1_all(steps=args.steps, overwrite=args.overwrite)
