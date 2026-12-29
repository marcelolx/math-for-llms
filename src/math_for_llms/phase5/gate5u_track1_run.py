"""Phase 5.5 — Gate 5U Track 5U.1 Runner:
  - Test 1: Branching Deduction Suite (`5-Hop ProntoQA` + `Forking Mazes`, 800 held-out test each,
    4 matched `~12.8M`-tier `champ_g6` arms x 2 seeds `42, 43`: `5u_ntp`, `5u_mse_sigreg`,
    `5u_let_vmf`, `5u_lld_clean`) with FP32 & `W4-all` PTQ, centered `_batch_center_tokens()` eRank,
    and LLD Shannon reverse waterfilling ratio (`rms_branch / rms_filler`).
  - Test 2: `WikiText-103` `12.8M` Language Modeling Check (`s42`, `1,500` steps):
    `5u_ntp_wt`, `5u_let_vmf_wt_k1024`, `5u_let_vmf_wt_k4096`, `5u_lld_wt` (FP32 & `W4-all`,
    exact NTP-equivalent NLL/PPL + exact Theorem 2 ELBO NLL + centered eRank).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5u_configs import get_track1_configs
from math_for_llms.phase5.gate5u_tasks import (
    ARROW_ID,
    EQ_ID,
    MZ_NODE_BASE,
    PQ_ENT_BASE,
    TRUE_ID,
    FALSE_ID,
    ForkingMazeSample,
    ProntoQASample,
    build_deduction_datasets,
    collate_deduction_batch,
    compute_centered_erank,
    verify_deduction_zero_overlap,
)
from math_for_llms.phase5.gate5u_track1_models import Gate5UTrack1LM

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5u"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"
WT103_DIR = ROOT / "data" / "wikitext103_8k"


def make_track1_optimizers(
    model: Gate5UTrack1LM,
    lr_adamw: float = 2e-3,
    lr_muon: float = 0.02,
    wd: float = 0.02,
    engram_lr: float = 3e-3,
) -> tuple[HybridMuon, torch.optim.SparseAdam | None, list[torch.nn.Parameter]]:
    muon_p: list[torch.nn.Parameter] = []
    adamw_p: list[torch.nn.Parameter] = []
    sparse_p: list[torch.nn.Parameter] = []
    dense_all: list[torch.nn.Parameter] = []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and model.backbone.cfg.engram_sparse:
            sparse_p.append(p)
            continue
        dense_all.append(p)
        is_special = any(
            k in n
            for k in (
                "tok_emb",
                "lat_emb",
                "codes",
                "direct_ag",
                "g_proj",
                "engram_modules",
                "dec_proj",
                "mse_dec",
                "let_head",
            )
        )
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)

    opt_dense = HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr_adamw,
        weight_decay=wd,
        mode="muon",
    )
    opt_sparse = (
        torch.optim.SparseAdam(sparse_p, lr=engram_lr, betas=(0.9, 0.95), eps=1e-8)
        if sparse_p
        else None
    )
    return opt_dense, opt_sparse, dense_all


# ---------------------------------------------------------------------------
# Test 1 Evaluation: 5-Hop ProntoQA + Branching Forking Mazes
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_prontoqa_split(
    model: Gate5UTrack1LM,
    samples: list[ProntoQASample],
    device: torch.device,
    batch_size: int = 64,
    quant_override: str | None = None,
    let_readout: str = "mixture",
    mse_rollout: str = "continuous",
) -> dict[str, Any]:
    """Evaluate 5-hop ProntoQA final answer accuracy & exact full 5-hop chain validity."""
    model.eval()
    n = len(samples)
    ans_correct = 0
    chain_exact = 0
    hop_correct = 0
    hop_total = 0

    for st in range(0, n, batch_size):
        chunk = samples[st : st + batch_size]
        # All 5-hop ProntoQA prompts have exact uniform length (69 tokens)!
        p_tensor = torch.tensor([s.prompt for s in chunk], dtype=torch.long, device=device)
        gen = model.generate_trace(
            p_tensor,
            max_new_tokens=12,
            quant_override=quant_override,
            sample_mode="greedy",
            let_readout=let_readout,
            mse_rollout=mse_rollout,
            seed=7000 + st,
        ).cpu().tolist()

        for s, seq in zip(chunk, gen):
            # Trace format: [E1, ->, E2, ->, E3, ->, E4, ->, E5, =, ANS, EOS]
            # Answer is at index 10 (also accept first TRUE/FALSE token if shifted by 1)
            pred_ans = seq[10]
            if pred_ans not in (TRUE_ID, FALSE_ID):
                for tok in seq:
                    if tok in (TRUE_ID, FALSE_ID):
                        pred_ans = tok
                        break
            if pred_ans == s.answer_token:
                ans_correct += 1
            # Exact full 5-hop chain + answer check
            expected_hops = [PQ_ENT_BASE + s.main_chain[k] for k in range(1, 6)]
            pred_hops = [seq[0], seq[2], seq[4], seq[6], seq[8]]
            matched_hops = sum(int(a == b) for a, b in zip(pred_hops, expected_hops))
            hop_correct += matched_hops
            hop_total += 5
            if pred_hops == expected_hops and seq[10] == s.answer_token:
                chain_exact += 1

    return {
        "n_samples": n,
        "final_ans_acc_pct": round(100.0 * ans_correct / max(1, n), 2),
        "full_chain_valid_pct": round(100.0 * chain_exact / max(1, n), 2),
        "per_hop_entity_acc_pct": round(100.0 * hop_correct / max(1, hop_total), 2),
    }


@torch.no_grad()
def eval_forking_mazes_split(
    model: Gate5UTrack1LM,
    samples: list[ForkingMazeSample],
    device: torch.device,
    batch_size: int = 64,
    quant_override: str | None = None,
    let_readout: str = "mixture",
    mse_rollout: str = "continuous",
    sample_mode: str = "sample",
    eval_diversity: bool = True,
) -> dict[str, Any]:
    """Evaluate Branching Forking Mazes goal reachability, valid-edge rate, and multi-modal branch diversity."""
    model.eval()
    n = len(samples)
    goal_ok = 0
    valid_edges = 0
    total_edges = 0

    for st in range(0, n, batch_size):
        chunk = samples[st : st + batch_size]
        p_tensor = torch.tensor([s.prompt for s in chunk], dtype=torch.long, device=device)
        gen = model.generate_trace(
            p_tensor,
            max_new_tokens=8,
            quant_override=quant_override,
            sample_mode=sample_mode,
            let_readout=let_readout,
            mse_rollout=mse_rollout,
            seed=8000 + st,
        ).cpu().tolist()

        for s, seq in zip(chunk, gen):
            # Trace format: [n1, ->, m1, ->, n2, ->, goal, EOS]
            pred_nodes = [seq[0] - MZ_NODE_BASE, seq[2] - MZ_NODE_BASE, seq[4] - MZ_NODE_BASE, seq[6] - MZ_NODE_BASE]
            cur = s.start_node
            all_valid = True
            for nxt in pred_nodes:
                total_edges += 1
                if nxt in s.valid_adj.get(cur, set()):
                    valid_edges += 1
                else:
                    all_valid = False
                cur = nxt
            if all_valid and pred_nodes[-1] == s.goal_node:
                goal_ok += 1

    res: dict[str, Any] = {
        "n_samples": n,
        "goal_reach_pct": round(100.0 * goal_ok / max(1, n), 2),
        "valid_edge_rate_pct": round(100.0 * valid_edges / max(1, total_edges), 2),
    }

    # Measure multi-modal mode coverage across 4 independent samples on first 200 test mazes!
    if eval_diversity:
        sub = samples[:200]
        p_sub = torch.tensor([s.prompt for s in sub], dtype=torch.long, device=device)
        paths_per_maze: list[set[tuple[int, ...]]] = [set() for _ in range(len(sub))]
        for k_rep in range(4):
            for st in range(0, len(sub), batch_size):
                en = min(len(sub), st + batch_size)
                gen = model.generate_trace(
                    p_sub[st:en],
                    max_new_tokens=8,
                    quant_override=quant_override,
                    sample_mode="sample",
                    let_readout=let_readout,
                    mse_rollout=mse_rollout,
                    seed=9500 + k_rep * 1000 + st,
                ).cpu().tolist()
                for idx_local, seq in enumerate(gen):
                    s = sub[st + idx_local]
                    pnodes = [seq[0] - MZ_NODE_BASE, seq[2] - MZ_NODE_BASE, seq[4] - MZ_NODE_BASE, seq[6] - MZ_NODE_BASE]
                    cur = s.start_node
                    ok = True
                    for nxt in pnodes:
                        if nxt not in s.valid_adj.get(cur, set()):
                            ok = False
                            break
                        cur = nxt
                    if ok and pnodes[-1] == s.goal_node:
                        paths_per_maze[st + idx_local].add(tuple(pnodes))
        multi_mode = sum(1 for ps in paths_per_maze if len(ps) >= 2)
        mean_modes = float(np.mean([len(ps) for ps in paths_per_maze]))
        res["multimodal_ge2_paths_pct"] = round(100.0 * multi_mode / max(1, len(sub)), 2)
        res["mean_distinct_valid_paths_4samp"] = round(mean_modes, 3)

    return res


@torch.no_grad()
def eval_deduction_erank_and_waterfilling(
    model: Gate5UTrack1LM,
    pq_test: list[ProntoQASample],
    mz_test: list[ForkingMazeSample],
    device: torch.device,
) -> dict[str, Any]:
    """Compute mandatory LatentLab `_batch_center_tokens()` eRank AND LLD Shannon reverse waterfilling ratio."""
    model.eval()
    # Use 128 ProntoQA + 128 Forking Mazes (same-length batches per task for exact per-position batch centering!)
    out: dict[str, Any] = {}
    for tname, sub in (("prontoqa", pq_test[:128]), ("forking_mazes", mz_test[:128])):
        batch = collate_deduction_batch(sub, device)
        fw = model.forward_loss(batch["input_ids"], batch["targets"], return_hidden=True)
        h_seq = fw["hidden"]  # (B, S, D)
        er_h = compute_centered_erank(h_seq)
        t_rec: dict[str, Any] = {"backbone_erank": er_h}
        if model.arm == "5u_lld_clean":
            er_lat = compute_centered_erank(fw["lat_seq"])
            t_rec["lld_latent_erank"] = er_lat
            # Exact Shannon reverse waterfilling: rms_branch / rms_filler on trace positions!
            rms_all = fw["lat_rms_per_tok"]  # aligned with valid (targets >= 0) == trace_mask!
            valid = batch["targets"] >= 0
            f_mask = batch["filler_mask"][valid]
            b_mask = batch["branch_mask"][valid]
            rms_filler = float(rms_all[f_mask].mean().item())
            rms_branch = float(rms_all[b_mask].mean().item())
            t_rec["waterfilling"] = {
                "rms_branch": round(rms_branch, 4),
                "rms_filler": round(rms_filler, 4),
                "rms_branch_over_filler": round(rms_branch / max(1e-6, rms_filler), 3),
                "l_ce_nats": round(float(fw["l_ce"].item()), 4),
                "l_diff_nats": round(float(fw["l_diff"].item()), 4),
                "l_prior_nats": round(float(fw["l_prior"].item()), 4),
                "elbo_nats": round(float(fw["nll"].item()), 4),
            }
        out[tname] = t_rec
    return out


def run_test1_single(
    arm: str,
    seed: int,
    ds: dict[str, Any],
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 48,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"t1_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"t1_{arm}_s{seed}_fp16.pt"
    need_ckpt = (seed == 42) and (arm in ("5u_lld_clean", "5u_let_vmf"))
    if out_path.exists() and (not need_ckpt or ckpt_path.exists()) and not overwrite:
        print(f"[Reuse Track 5U.1 Test 1] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_track1_configs()[arm]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Gate5UTrack1LM(cfg).to(device)
    model.init_weights(seed)

    opt_dense, opt_sparse, dense_all = make_track1_optimizers(model, lr_adamw=2e-3, lr_muon=0.02, wd=0.02)
    base_lr = [g["lr"] for g in opt_dense.param_groups]
    warmup = max(50, int(0.05 * steps))

    pq_tr, pq_va, pq_te = ds["prontoqa"]["train"], ds["prontoqa"]["val"], ds["prontoqa"]["test"]
    mz_tr, mz_va, mz_te = ds["forking_mazes"]["train"], ds["forking_mazes"]["val"], ds["forking_mazes"]["test"]
    rng = np.random.default_rng(seed + 51000)

    print(
        f"\n[Track 5U.1 Test 1 | {arm} s{seed}] act={model.active_param_count()/1e6:.2f}M "
        f"| steps={steps} bs={batch_size} (50/50 ProntoQA + Forking Mazes)",
        flush=True,
    )
    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    run_loss = 0.0
    half_b = batch_size // 2

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.05)
        for g, blr in zip(opt_dense.param_groups, base_lr):
            g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)

        pq_idx = rng.integers(0, len(pq_tr), size=half_b)
        mz_idx = rng.integers(0, len(mz_tr), size=batch_size - half_b)
        batch_samples = [pq_tr[int(i)] for i in pq_idx] + [mz_tr[int(i)] for i in mz_idx]
        batch = collate_deduction_batch(batch_samples, device)

        fw = model.forward_loss(batch["input_ids"], batch["targets"])
        fw["loss"].backward()
        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += float(fw["loss"].item())

        if step % 500 == 0 or step == steps:
            dt = time.perf_counter() - t0
            avg_l = run_loss / 500.0
            run_loss = 0.0
            pq_v = eval_prontoqa_split(model, pq_va[:128], device, batch_size=64)
            mz_v = eval_forking_mazes_split(model, mz_va[:128], device, batch_size=64, eval_diversity=False)
            history.append({
                "step": step,
                "train_loss": round(avg_l, 4),
                "val_pq_ans_acc": pq_v["final_ans_acc_pct"],
                "val_mz_goal_reach": mz_v["goal_reach_pct"],
                "sec": round(dt, 1),
            })
            print(
                f"  [{arm} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} "
                f"| val_PQ={pq_v['final_ans_acc_pct']:5.1f}% | val_MZ={mz_v['goal_reach_pct']:5.1f}% ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    # Full 800-sample held-out test evaluations (FP32 & W4-all PTQ!)
    pq_fp32 = eval_prontoqa_split(model, pq_te, device, batch_size=64, quant_override=None)
    pq_w4 = eval_prontoqa_split(model, pq_te, device, batch_size=64, quant_override="w4a8_all")
    mz_fp32 = eval_forking_mazes_split(model, mz_te, device, batch_size=64, quant_override=None, eval_diversity=True)
    mz_w4 = eval_forking_mazes_split(model, mz_te, device, batch_size=64, quant_override="w4a8_all", eval_diversity=False)

    extra_evals: dict[str, Any] = {}
    if arm == "5u_let_vmf":
        # Report tied readout alongside native vMF mixture readout!
        extra_evals["tied_readout_pq_fp32"] = eval_prontoqa_split(model, pq_te, device, batch_size=64, let_readout="tied")
        extra_evals["tied_readout_mz_fp32"] = eval_forking_mazes_split(model, mz_te, device, batch_size=64, let_readout="tied", eval_diversity=False)
    elif arm == "5u_mse_sigreg":
        # Also report nearest-token rollout alongside continuous Gate 3E rollout!
        extra_evals["nearest_tok_pq_fp32"] = eval_prontoqa_split(model, pq_te, device, batch_size=64, mse_rollout="nearest_token")
        extra_evals["nearest_tok_mz_fp32"] = eval_forking_mazes_split(model, mz_te, device, batch_size=64, mse_rollout="nearest_token", eval_diversity=False)

    erank_wf = eval_deduction_erank_and_waterfilling(model, pq_te, mz_te, device)

    ckpt_info = None
    if need_ckpt:
        TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        sd_fp16 = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
        torch.save({"arm": arm, "seed": seed, "state_dict_fp16": sd_fp16}, str(ckpt_path))
        ckpt_info = {"path": str(ckpt_path), "mib": round(ckpt_path.stat().st_size / 1048576.0, 2)}

    rec = {
        "test": "5U.1_test1_branching_deduction",
        "arm": arm,
        "seed": seed,
        "active_params": model.active_param_count(),
        "steps": steps,
        "batch_size": batch_size,
        "train_sec": train_sec,
        "prontoqa_test_fp32": pq_fp32,
        "prontoqa_test_w4_all": pq_w4,
        "forking_mazes_test_fp32": mz_fp32,
        "forking_mazes_test_w4_all": mz_w4,
        "extra_evals": extra_evals,
        "erank_and_waterfilling": erank_wf,
        "history": history,
        "tmp_ckpt": ckpt_info,
    }
    dump_json_strict(out_path, rec)
    wf_str = ""
    if arm == "5u_lld_clean":
        r_pq = erank_wf["prontoqa"]["waterfilling"]["rms_branch_over_filler"]
        r_mz = erank_wf["forking_mazes"]["waterfilling"]["rms_branch_over_filler"]
        wf_str = f" | WF(PQ={r_pq:.2f}x, MZ={r_mz:.2f}x)"
    print(
        f"  [DONE {arm} s{seed} {train_sec:.1f}s] PQ={pq_fp32['final_ans_acc_pct']:.2f}% (W4={pq_w4['final_ans_acc_pct']:.2f}%) "
        f"| MZ_goal={mz_fp32['goal_reach_pct']:.2f}% (W4={mz_w4['goal_reach_pct']:.2f}%, edge={mz_fp32['valid_edge_rate_pct']:.2f}%) "
        f"| c_eRank(PQ)={erank_wf['prontoqa']['backbone_erank']['centered_erank']:.1f}{wf_str}",
        flush=True,
    )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Test 2: WikiText-103 12.8M LM Check (s42, 1,500 steps)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_wt103_split(
    model: Gate5UTrack1LM,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str | None = None,
    n_mc_s: int = 8,
    collect_erank: bool = False,
) -> dict[str, Any]:
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nll = 0.0
    tot_nll_tied = 0.0
    tot_l_ce = 0.0
    tot_l_diff = 0.0
    tot_l_prior = 0.0
    tot_batches = 0
    erank_chunks: list[torch.Tensor] = []

    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.empty((B, seq_len), dtype=np.int64)
        y_np = np.empty((B, seq_len), dtype=np.int64)
        for bi, si in enumerate(range(st, en)):
            off = si * seq_len
            x_np[bi] = tok_arr[off : off + seq_len]
            y_np[bi] = tok_arr[off + 1 : off + 1 + seq_len]
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        want_h = collect_erank and len(erank_chunks) < 4 and B == batch_size
        fw = model.forward_loss(x, y, quant_override=quant_override, n_mc_s=n_mc_s, return_hidden=want_h)
        tot_nll += float(fw["nll"].item()) * B
        if "nll_tied" in fw:
            tot_nll_tied += float(fw["nll_tied"].item()) * B
        if "l_ce" in fw:
            tot_l_ce += float(fw["l_ce"].item()) * B
            tot_l_diff += float(fw["l_diff"].item()) * B
            tot_l_prior += float(fw["l_prior"].item()) * B
        tot_batches += B
        if want_h:
            erank_chunks.append(fw["hidden"].cpu())

    mean_nll = tot_nll / max(1, tot_batches)
    out: dict[str, Any] = {
        "n_seqs": n_seqs,
        "tokens": int(n_seqs * seq_len),
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
    }
    if model.arm == "5u_let_vmf":
        mt = tot_nll_tied / max(1, tot_batches)
        out["tied_nll"] = round(mt, 5)
        out["tied_ppl"] = round(math.exp(min(mt, 20.0)), 3)
    if model.arm == "5u_lld_clean":
        out["elbo_breakdown"] = {
            "l_ce": round(tot_l_ce / max(1, tot_batches), 5),
            "l_diff": round(tot_l_diff / max(1, tot_batches), 5),
            "l_prior": round(tot_l_prior / max(1, tot_batches), 5),
        }
    if collect_erank and erank_chunks:
        h_cat = torch.cat(erank_chunks, dim=0)  # (N_B, S, D)
        out["centered_erank"] = compute_centered_erank(h_cat)
    return out


def run_test2_wt103_single(
    arm_key: str,
    device: torch.device,
    seed: int = 42,
    steps: int = 1500,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"t2_{arm_key}_s{seed}.json"
    if out_path.exists() and not overwrite:
        print(f"[Reuse Track 5U.1 Test 2] {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    cfg = get_track1_configs()[arm_key]
    tr_arr = np.memmap(str(WT103_DIR / "train.bin"), dtype=np.uint16, mode="r")
    va_arr = np.fromfile(str(WT103_DIR / "val.bin"), dtype=np.uint16)
    te_arr = np.fromfile(str(WT103_DIR / "test.bin"), dtype=np.uint16)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Gate5UTrack1LM(cfg).to(device)
    model.init_weights(seed)

    opt_dense, opt_sparse, dense_all = make_track1_optimizers(
        model, lr_adamw=2.5e-3, lr_muon=0.02, wd=0.05, engram_lr=3e-3
    )
    base_d = [g["lr"] for g in opt_dense.param_groups]
    base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
    warmup = max(50, int(0.05 * steps))
    rng = np.random.default_rng(seed + 52000)

    print(
        f"\n[Track 5U.1 Test 2 WT-103 | {arm_key} s{seed}] act={model.active_param_count()/1e6:.2f}M "
        f"| steps={steps} bs={batch_size} T={cfg.backbone.seq_len}",
        flush=True,
    )
    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history = []
    run_loss = 0.0

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.10)
        for g, blr in zip(opt_dense.param_groups, base_d):
            g["lr"] = blr * mult
        if opt_sparse:
            for g, blr in zip(opt_sparse.param_groups, base_s):
                g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)

        x_np, y_np = get_batch_np(tr_arr, len(tr_arr), batch_size, cfg.backbone.seq_len, rng)
        fw = model.forward_loss(torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device))
        fw["loss"].backward()
        torch.nn.utils.clip_grad_norm_(dense_all, 1.0)
        opt_dense.step()
        if opt_sparse:
            opt_sparse.step()
        run_loss += float(fw["nll"].item())

        if step % 500 == 0 or step == steps:
            dt = time.perf_counter() - t0
            avg_l = run_loss / 500.0
            run_loss = 0.0
            ev_v = eval_wt103_split(model, va_arr, cfg.backbone.seq_len, 16, device, n_mc_s=4)
            history.append({
                "step": step,
                "tokens": step * batch_size * cfg.backbone.seq_len,
                "train_nll": round(avg_l, 4),
                "val_nll": ev_v["nll"],
                "val_ppl": ev_v["ppl"],
                "sec": round(dt, 1),
            })
            print(
                f"  [{arm_key}] step {step:4d}/{steps} | tr_nll={avg_l:.4f} | val_ppl={ev_v['ppl']:.3f} ({dt:.1f}s)",
                flush=True,
            )
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    ev_val = eval_wt103_split(model, va_arr, cfg.backbone.seq_len, 16, device, quant_override=None, n_mc_s=8)
    ev_test = eval_wt103_split(model, te_arr, cfg.backbone.seq_len, 16, device, quant_override=None, n_mc_s=8, collect_erank=True)
    ev_test_w4 = eval_wt103_split(model, te_arr, cfg.backbone.seq_len, 16, device, quant_override="w4a8_all", n_mc_s=8)

    rec = {
        "test": "5U.1_test2_wikitext103_lm",
        "arm_key": arm_key,
        "arm": cfg.arm,
        "seed": seed,
        "active_params": model.active_param_count(),
        "steps": steps,
        "total_tokens": steps * batch_size * cfg.backbone.seq_len,
        "train_sec": train_sec,
        "tok_per_s": round((steps * batch_size * cfg.backbone.seq_len) / max(1.0, train_sec), 1),
        "val_fp32": ev_val,
        "test_fp32": ev_test,
        "test_w4_all": ev_test_w4,
        "history": history,
    }
    dump_json_strict(out_path, rec)
    print(
        f"  [DONE WT-103 {arm_key} {train_sec:.1f}s] test_ppl={ev_test['ppl']:.3f} (NLL={ev_test['nll']:.4f}) "
        f"| W4={ev_test_w4['ppl']:.3f} | c_eRank={ev_test['centered_erank']['centered_erank']:.1f}",
        flush=True,
    )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return rec


def run_track_5u1() -> dict[str, Any]:
    device = setup_cuda_guardrail(0.78)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 5.5 GATE 5U — TRACK 5U.1: PROBABILISTIC LATENTS (LeT vs Clean-Room LLD) ===", flush=True)
    ds = build_deduction_datasets()
    ov = verify_deduction_zero_overlap(ds)
    assert ov["all_zero_overlap"]

    # Test 1: 4 arms x 2 seeds (42, 43)
    t1_arms = ("5u_ntp", "5u_mse_sigreg", "5u_let_vmf", "5u_lld_clean")
    t1_raw: dict[str, dict[str, Any]] = {}
    t1_agg: dict[str, Any] = {}
    for arm in t1_arms:
        r42 = run_test1_single(arm, 42, ds, device, steps=2000, batch_size=48)
        r43 = run_test1_single(arm, 43, ds, device, steps=2000, batch_size=48)
        t1_raw[arm] = {"s42": r42, "s43": r43}
        agg_entry: dict[str, Any] = {
            "pq_ans_acc_fp32_mean": round(0.5 * (r42["prontoqa_test_fp32"]["final_ans_acc_pct"] + r43["prontoqa_test_fp32"]["final_ans_acc_pct"]), 2),
            "pq_chain_valid_fp32_mean": round(0.5 * (r42["prontoqa_test_fp32"]["full_chain_valid_pct"] + r43["prontoqa_test_fp32"]["full_chain_valid_pct"]), 2),
            "pq_ans_acc_w4_mean": round(0.5 * (r42["prontoqa_test_w4_all"]["final_ans_acc_pct"] + r43["prontoqa_test_w4_all"]["final_ans_acc_pct"]), 2),
            "mz_goal_reach_fp32_mean": round(0.5 * (r42["forking_mazes_test_fp32"]["goal_reach_pct"] + r43["forking_mazes_test_fp32"]["goal_reach_pct"]), 2),
            "mz_valid_edge_fp32_mean": round(0.5 * (r42["forking_mazes_test_fp32"]["valid_edge_rate_pct"] + r43["forking_mazes_test_fp32"]["valid_edge_rate_pct"]), 2),
            "mz_goal_reach_w4_mean": round(0.5 * (r42["forking_mazes_test_w4_all"]["goal_reach_pct"] + r43["forking_mazes_test_w4_all"]["goal_reach_pct"]), 2),
            "mz_multimodal_ge2_mean": round(0.5 * (r42["forking_mazes_test_fp32"]["multimodal_ge2_paths_pct"] + r43["forking_mazes_test_fp32"]["multimodal_ge2_paths_pct"]), 2),
            "centered_erank_pq_mean": round(0.5 * (r42["erank_and_waterfilling"]["prontoqa"]["backbone_erank"]["centered_erank"] + r43["erank_and_waterfilling"]["prontoqa"]["backbone_erank"]["centered_erank"]), 2),
            "centered_erank_mz_mean": round(0.5 * (r42["erank_and_waterfilling"]["forking_mazes"]["backbone_erank"]["centered_erank"] + r43["erank_and_waterfilling"]["forking_mazes"]["backbone_erank"]["centered_erank"]), 2),
            "train_sec_mean": round(0.5 * (r42["train_sec"] + r43["train_sec"]), 1),
        }
        if arm == "5u_lld_clean":
            agg_entry["waterfilling_ratio_pq_mean"] = round(
                0.5 * (r42["erank_and_waterfilling"]["prontoqa"]["waterfilling"]["rms_branch_over_filler"]
                       + r43["erank_and_waterfilling"]["prontoqa"]["waterfilling"]["rms_branch_over_filler"]), 3
            )
            agg_entry["waterfilling_ratio_mz_mean"] = round(
                0.5 * (r42["erank_and_waterfilling"]["forking_mazes"]["waterfilling"]["rms_branch_over_filler"]
                       + r43["erank_and_waterfilling"]["forking_mazes"]["waterfilling"]["rms_branch_over_filler"]), 3
            )
        t1_agg[arm] = agg_entry

    # Test 2: WikiText-103 12.8M LM check (s42, 1,500 steps)
    t2_res: dict[str, Any] = {}
    for arm_key in ("5u_ntp_wt", "5u_let_vmf_wt_k1024", "5u_let_vmf_wt_k4096", "5u_lld_wt"):
        t2_res[arm_key] = run_test2_wt103_single(arm_key, device, seed=42, steps=1500, batch_size=32)

    # Evaluate pre-registered hypotheses H5U.1a & H5U.1b
    lld_a = t1_agg["5u_lld_clean"]
    mse_a = t1_agg["5u_mse_sigreg"]
    let_a = t1_agg["5u_let_vmf"]
    wt_ntp_nll = t2_res["5u_ntp_wt"]["test_fp32"]["nll"]
    wt_let_best_nll = min(
        t2_res["5u_let_vmf_wt_k1024"]["test_fp32"]["nll"],
        t2_res["5u_let_vmf_wt_k4096"]["test_fp32"]["nll"],
    )
    wt_let_rel_nll_pct = round(100.0 * (wt_let_best_nll - wt_ntp_nll) / wt_ntp_nll, 2)

    h5u1a_pass = bool(
        lld_a["pq_ans_acc_fp32_mean"] >= 90.0
        and (lld_a["mz_goal_reach_fp32_mean"] - mse_a["mz_goal_reach_fp32_mean"]) >= 30.0
        and max(lld_a["waterfilling_ratio_pq_mean"], lld_a["waterfilling_ratio_mz_mean"]) >= 2.0
    )
    h5u1b_pass = bool(
        (let_a["mz_goal_reach_fp32_mean"] - mse_a["mz_goal_reach_fp32_mean"]) >= 25.0
        and wt_let_rel_nll_pct <= 3.0
    )

    summary = {
        "track": "5U.1",
        "zero_overlap_audit": ov,
        "test1_2seed_mean": t1_agg,
        "test2_wikitext103_s42": {
            k: {
                "test_nll": v["test_fp32"]["nll"],
                "test_ppl": v["test_fp32"]["ppl"],
                "test_w4_ppl": v["test_w4_all"]["ppl"],
                "centered_erank": v["test_fp32"]["centered_erank"]["centered_erank"],
                "train_sec": v["train_sec"],
                "tok_per_s": v["tok_per_s"],
                **({"tied_ppl": v["test_fp32"]["tied_ppl"]} if "tied_ppl" in v["test_fp32"] else {}),
                **({"elbo_breakdown": v["test_fp32"]["elbo_breakdown"]} if "elbo_breakdown" in v["test_fp32"] else {}),
            }
            for k, v in t2_res.items()
        },
        "hypotheses": {
            "H5U.1a_pass": h5u1a_pass,
            "H5U.1a_metrics": {
                "lld_pq_acc": lld_a["pq_ans_acc_fp32_mean"],
                "lld_minus_mse_mz_pp": round(lld_a["mz_goal_reach_fp32_mean"] - mse_a["mz_goal_reach_fp32_mean"], 2),
                "lld_wf_pq": lld_a["waterfilling_ratio_pq_mean"],
                "lld_wf_mz": lld_a["waterfilling_ratio_mz_mean"],
            },
            "H5U.1b_pass": h5u1b_pass,
            "H5U.1b_metrics": {
                "let_minus_mse_mz_pp": round(let_a["mz_goal_reach_fp32_mean"] - mse_a["mz_goal_reach_fp32_mean"], 2),
                "let_best_wt103_nll_rel_vs_ntp_pct": wt_let_rel_nll_pct,
            },
        },
    }
    dump_json_strict(OUT_DIR / "summary_5u1_probabilistic_latents.json", summary)
    print(
        f"\n=== TRACK 5U.1 COMPLETE | H5U.1a={h5u1a_pass} | H5U.1b={h5u1b_pass} "
        f"| -> {OUT_DIR / 'summary_5u1_probabilistic_latents.json'} ===",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_track_5u1()
