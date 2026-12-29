"""Phase 5.5 — Gate 5U Track 5U.1 Runner:
  - Test 1: Branching Deduction Suite (`5-Hop ProntoQA` + `Forking Mazes`, 800 held-out test each,
    4 matched `~12.8M`-tier `champ_g6` arms x 2 seeds `42, 43`: `5u_ntp`, `5u_mse_sigreg`,
    `5u_let_vmf`, `5u_lld_clean`, trained cleanly per task on fresh online leak-free streams!)
    with FP32 & `W4-all` PTQ, centered `_batch_center_tokens()` eRank, and LLD Shannon reverse
    waterfilling ratio (`rms_branch / rms_filler`).
  - Test 2: `WikiText-103` `12.8M` Language Modeling Check (`s42`, `1,500` steps):
    `5u_ntp_wt`, `5u_let_vmf_wt_k1024`, `5u_let_vmf_wt_k4096`, `5u_lld_wt` (FP32 & `W4-all`,
    exact NTP-equivalent NLL/PPL + exact Theorem 2 ELBO NLL + centered eRank).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.train_3e import trapezoid_lr_mult
from math_for_llms.phase3.train_3f import cosine_lr_mult, get_batch_np
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5u_configs import get_track1_configs
from math_for_llms.phase5.gate5u_tasks import (
    FALSE_ID,
    MZ_NODE_BASE,
    PQ_ENT_BASE,
    TRUE_ID,
    ForkingMazeSample,
    ProntoQASample,
    build_deduction_datasets,
    collate_deduction_batch,
    compute_centered_erank,
    generate_forking_maze,
    generate_prontoqa_5hop,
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
                "prior_proj",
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
        p_tensor = torch.tensor([s.prompt for s in chunk], dtype=torch.long, device=device)
        gen = model.generate_trace(
            p_tensor,
            max_new_tokens=9,
            quant_override=quant_override,
            sample_mode="greedy",
            let_readout=let_readout,
            mse_rollout=mse_rollout,
            seed=7000 + st,
        ).cpu().tolist()

        for s, seq in zip(chunk, gen):
            pred_ans = seq[5]
            if pred_ans not in (TRUE_ID, FALSE_ID):
                for tok in seq:
                    if tok in (TRUE_ID, FALSE_ID):
                        pred_ans = tok
                        break
            if pred_ans == s.answer_token:
                ans_correct += 1
            expected_hops = [PQ_ENT_BASE + s.main_chain[k] for k in range(1, 6)]
            pred_hops = seq[:5]
            matched_hops = sum(int(a == b) for a, b in zip(pred_hops, expected_hops))
            hop_correct += matched_hops
            hop_total += 5
            if pred_hops == expected_hops and seq[5] == s.answer_token:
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
            max_new_tokens=9,
            quant_override=quant_override,
            sample_mode=sample_mode,
            let_readout=let_readout,
            mse_rollout=mse_rollout,
            seed=8000 + st,
        ).cpu().tolist()

        for s, seq in zip(chunk, gen):
            pred_nodes = [seq[k] - MZ_NODE_BASE for k in range(6)]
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

    if eval_diversity:
        sub = samples[:200]
        p_sub = torch.tensor([s.prompt for s in sub], dtype=torch.long, device=device)
        paths_per_maze: list[set[tuple[int, ...]]] = [set() for _ in range(len(sub))]
        for k_rep in range(4):
            for st in range(0, len(sub), batch_size):
                en = min(len(sub), st + batch_size)
                gen = model.generate_trace(
                    p_sub[st:en],
                    max_new_tokens=9,
                    quant_override=quant_override,
                    sample_mode="sample",
                    let_readout=let_readout,
                    mse_rollout=mse_rollout,
                    seed=9500 + k_rep * 1000 + st,
                ).cpu().tolist()
                for idx_local, seq in enumerate(gen):
                    s = sub[st + idx_local]
                    pnodes = [seq[k] - MZ_NODE_BASE for k in range(6)]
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
def eval_single_task_erank_and_wf(
    model: Gate5UTrack1LM,
    samples: list[ProntoQASample] | list[ForkingMazeSample],
    device: torch.device,
) -> dict[str, Any]:
    """Compute mandatory LatentLab `_batch_center_tokens()` eRank AND LLD Shannon reverse waterfilling."""
    model.eval()
    batch = collate_deduction_batch(samples[:128], device)
    fw = model.forward_loss(batch["input_ids"], batch["targets"], n_mc_s=4, return_hidden=True)
    out: dict[str, Any] = {"backbone_erank": compute_centered_erank(fw["hidden"])}
    if model.arm == "5u_lld_clean":
        out["lld_latent_erank"] = compute_centered_erank(fw["lat_seq"])
        rms_all = fw["lat_rms_per_tok"]
        valid = batch["targets"] >= 0
        f_mask = batch["filler_mask"][valid]
        b_mask = batch["branch_mask"][valid]
        rms_filler = float(rms_all[f_mask].mean().item())
        rms_branch = float(rms_all[b_mask].mean().item())
        out["waterfilling"] = {
            "rms_branch": round(rms_branch, 4),
            "rms_filler": round(rms_filler, 4),
            "rms_branch_over_filler": round(rms_branch / max(1e-6, rms_filler), 3),
            "l_ce_nats": round(float(fw["l_ce"].item()), 4),
            "l_diff_nats": round(float(fw["l_diff"].item()), 4),
            "l_prior_nats": round(float(fw["l_prior"].item()), 4),
            "elbo_nats": round(float(fw["nll"].item()), 4),
        }
    return out


def run_test1_task_arm(
    task: str,           # "pq" | "mz"
    arm: str,
    seed: int,
    ds: dict[str, Any],
    device: torch.device,
    steps: int = 1500,
    batch_size: int = 48,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"t1_{task}_{arm}_s{seed}.json"
    ckpt_path = TMP_CKPT_DIR / f"t1_{task}_{arm}_s{seed}_fp16.pt"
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
    decay_start = int(0.75 * steps)

    tkey = "prontoqa" if task == "pq" else "forking_mazes"
    val_ds = ds[tkey]["val"]
    test_ds = ds[tkey]["test"]
    rng = np.random.default_rng(seed + (51000 if task == "pq" else 53000))

    print(
        f"\n[Track 5U.1 Test 1 | {task.upper()} | {arm} s{seed}] act={model.active_param_count()/1e6:.2f}M "
        f"| steps={steps} bs={batch_size}",
        flush=True,
    )
    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history: list[dict[str, Any]] = []
    run_loss = 0.0

    for step in range(1, steps + 1):
        mult = trapezoid_lr_mult(step - 1, warmup, decay_start, steps, min_ratio=0.10)
        for g, blr in zip(opt_dense.param_groups, base_lr):
            g["lr"] = blr * mult

        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)

        if task == "pq":
            batch_samples = [generate_prontoqa_5hop(rng, "train") for _ in range(batch_size)]
        else:
            batch_samples = [generate_forking_maze(rng, "train") for _ in range(batch_size)]
        batch = collate_deduction_batch(batch_samples, device)

        fw = model.forward_loss(
            batch["input_ids"],
            batch["targets"],
            n_mc_s=(4 if arm == "5u_lld_clean" else 1),
        )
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
            if task == "pq":
                ev_v = eval_prontoqa_split(model, val_ds[:128], device, batch_size=64)
                metric_v = ev_v["final_ans_acc_pct"]
                m_str = f"val_PQ={metric_v:5.1f}% (hop={ev_v['per_hop_entity_acc_pct']:5.1f}%)"
            else:
                ev_v = eval_forking_mazes_split(model, val_ds[:128], device, batch_size=64, eval_diversity=False)
                metric_v = ev_v["goal_reach_pct"]
                m_str = f"val_MZ={metric_v:5.1f}% (edge={ev_v['valid_edge_rate_pct']:5.1f}%)"
            history.append({"step": step, "train_loss": round(avg_l, 4), "val_metric": metric_v, "sec": round(dt, 1)})
            print(f"  [{task} {arm} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} | {m_str} ({dt:.1f}s)", flush=True)
            model.train()

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    model.eval()

    extra_evals: dict[str, Any] = {}
    if task == "pq":
        test_fp32 = eval_prontoqa_split(model, test_ds, device, batch_size=64, quant_override=None)
        test_w4 = eval_prontoqa_split(model, test_ds, device, batch_size=64, quant_override="w4a8_all")
        if arm == "5u_let_vmf":
            extra_evals["tied_readout_fp32"] = eval_prontoqa_split(model, test_ds, device, batch_size=64, let_readout="tied")
        elif arm == "5u_mse_sigreg":
            extra_evals["nearest_tok_fp32"] = eval_prontoqa_split(model, test_ds, device, batch_size=64, mse_rollout="nearest_token")
    else:
        test_fp32 = eval_forking_mazes_split(model, test_ds, device, batch_size=64, quant_override=None, eval_diversity=True)
        test_w4 = eval_forking_mazes_split(model, test_ds, device, batch_size=64, quant_override="w4a8_all", eval_diversity=False)
        if arm == "5u_let_vmf":
            extra_evals["tied_readout_fp32"] = eval_forking_mazes_split(model, test_ds, device, batch_size=64, let_readout="tied", eval_diversity=False)
        elif arm == "5u_mse_sigreg":
            extra_evals["nearest_tok_fp32"] = eval_forking_mazes_split(model, test_ds, device, batch_size=64, mse_rollout="nearest_token", eval_diversity=False)

    erank_wf = eval_single_task_erank_and_wf(model, test_ds, device)

    ckpt_info = None
    if need_ckpt:
        TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        sd_fp16 = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
        torch.save({"task": task, "arm": arm, "seed": seed, "state_dict_fp16": sd_fp16}, str(ckpt_path))
        ckpt_info = {"path": str(ckpt_path), "mib": round(ckpt_path.stat().st_size / 1048576.0, 2)}

    rec = {
        "test": "5U.1_test1_branching_deduction",
        "task": task,
        "arm": arm,
        "seed": seed,
        "active_params": model.active_param_count(),
        "steps": steps,
        "batch_size": batch_size,
        "train_sec": train_sec,
        "test_fp32": test_fp32,
        "test_w4_all": test_w4,
        "extra_evals": extra_evals,
        "erank_and_waterfilling": erank_wf,
        "history": history,
        "tmp_ckpt": ckpt_info,
    }
    dump_json_strict(out_path, rec)
    wf_s = f" | WF={erank_wf['waterfilling']['rms_branch_over_filler']:.2f}x" if "waterfilling" in erank_wf else ""
    if task == "pq":
        print(
            f"  [DONE PQ {arm} s{seed} {train_sec:.1f}s] ans={test_fp32['final_ans_acc_pct']:.2f}% "
            f"(chain={test_fp32['full_chain_valid_pct']:.2f}%, W4={test_w4['final_ans_acc_pct']:.2f}%) "
            f"| c_eRank={erank_wf['backbone_erank']['centered_erank']:.1f}{wf_s}",
            flush=True,
        )
    else:
        print(
            f"  [DONE MZ {arm} s{seed} {train_sec:.1f}s] goal={test_fp32['goal_reach_pct']:.2f}% "
            f"(edge={test_fp32['valid_edge_rate_pct']:.2f}%, multi={test_fp32['multimodal_ge2_paths_pct']:.1f}%, W4={test_w4['goal_reach_pct']:.2f}%) "
            f"| c_eRank={erank_wf['backbone_erank']['centered_erank']:.1f}{wf_s}",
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
        x_np = np.stack([tok_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([tok_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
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
        out["centered_erank"] = compute_centered_erank(torch.cat(erank_chunks, dim=0))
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
        fw = model.forward_loss(torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device), n_mc_s=1)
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

    # Test 1: 4 arms x 2 seeds (42, 43) cleanly per task (ProntoQA 1,500 steps + Forking Mazes 1,500 steps)
    t1_arms = ("5u_ntp", "5u_mse_sigreg", "5u_let_vmf", "5u_lld_clean")
    t1_agg: dict[str, Any] = {}
    for arm in t1_arms:
        pq42 = run_test1_task_arm("pq", arm, 42, ds, device, steps=1500, batch_size=48)
        pq43 = run_test1_task_arm("pq", arm, 43, ds, device, steps=1500, batch_size=48)
        mz42 = run_test1_task_arm("mz", arm, 42, ds, device, steps=1500, batch_size=48)
        mz43 = run_test1_task_arm("mz", arm, 43, ds, device, steps=1500, batch_size=48)

        agg_entry: dict[str, Any] = {
            "pq_ans_acc_fp32_mean": round(0.5 * (pq42["test_fp32"]["final_ans_acc_pct"] + pq43["test_fp32"]["final_ans_acc_pct"]), 2),
            "pq_chain_valid_fp32_mean": round(0.5 * (pq42["test_fp32"]["full_chain_valid_pct"] + pq43["test_fp32"]["full_chain_valid_pct"]), 2),
            "pq_ans_acc_w4_mean": round(0.5 * (pq42["test_w4_all"]["final_ans_acc_pct"] + pq43["test_w4_all"]["final_ans_acc_pct"]), 2),
            "mz_goal_reach_fp32_mean": round(0.5 * (mz42["test_fp32"]["goal_reach_pct"] + mz43["test_fp32"]["goal_reach_pct"]), 2),
            "mz_valid_edge_fp32_mean": round(0.5 * (mz42["test_fp32"]["valid_edge_rate_pct"] + mz43["test_fp32"]["valid_edge_rate_pct"]), 2),
            "mz_goal_reach_w4_mean": round(0.5 * (mz42["test_w4_all"]["goal_reach_pct"] + mz43["test_w4_all"]["goal_reach_pct"]), 2),
            "mz_multimodal_ge2_mean": round(0.5 * (mz42["test_fp32"]["multimodal_ge2_paths_pct"] + mz43["test_fp32"]["multimodal_ge2_paths_pct"]), 2),
            "centered_erank_pq_mean": round(0.5 * (pq42["erank_and_waterfilling"]["backbone_erank"]["centered_erank"] + pq43["erank_and_waterfilling"]["backbone_erank"]["centered_erank"]), 2),
            "centered_erank_mz_mean": round(0.5 * (mz42["erank_and_waterfilling"]["backbone_erank"]["centered_erank"] + mz43["erank_and_waterfilling"]["backbone_erank"]["centered_erank"]), 2),
            "pq_train_sec_mean": round(0.5 * (pq42["train_sec"] + pq43["train_sec"]), 1),
            "mz_train_sec_mean": round(0.5 * (mz42["train_sec"] + mz43["train_sec"]), 1),
        }
        if arm == "5u_lld_clean":
            agg_entry["waterfilling_ratio_pq_mean"] = round(
                0.5 * (pq42["erank_and_waterfilling"]["waterfilling"]["rms_branch_over_filler"]
                       + pq43["erank_and_waterfilling"]["waterfilling"]["rms_branch_over_filler"]), 3
            )
            agg_entry["waterfilling_ratio_mz_mean"] = round(
                0.5 * (mz42["erank_and_waterfilling"]["waterfilling"]["rms_branch_over_filler"]
                       + mz43["erank_and_waterfilling"]["waterfilling"]["rms_branch_over_filler"]), 3
            )
        t1_agg[arm] = agg_entry

    # Test 2: WikiText-103 12.8M LM check (s42, 1,500 steps)
    t2_res: dict[str, Any] = {}
    for arm_key in ("5u_ntp_wt", "5u_let_vmf_wt_k1024", "5u_let_vmf_wt_k4096", "5u_lld_wt"):
        t2_res[arm_key] = run_test2_wt103_single(arm_key, device, seed=42, steps=1500, batch_size=32)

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
