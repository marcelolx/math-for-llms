"""Phase 3 — Gate 3H Unified Trainer & Evaluator (`train_3h.py`).

Implements:
  1. Experiment 3H.1 + 3H.2d (`train_episodic_arm`):
     Trains `3h_window_only`, `3h_fwem_vanilla`, `3h_fwem_forget_sparse`, and
     `3h_fwem_plus_verbatim` with HybridMuon, per-parameter name-seeded init parity,
     and identical episode RNG streams across arms per seed.
  2. Comprehensive Held-Out Evaluation (`eval_episodic_model`):
     - Autoregressive greedy decoding (NO teacher forcing!) on 4-chunk ID & 8-chunk OOD
     - Mandatory `Mem-On` vs `Mem-Off` guardrail (`arXiv:2612.20740`) on exact same weights
     - Key-deranged counterfactual (`derange_chunk_entities`, closing Gate 3C H1!)
     - External store quantization (`FP32` 1.500 MiB / `FP16` 0.750 MiB / `INT8` 0.378 MiB)
       evaluated BOTH per-chunk persistent AND post-write
     - Backbone zero-shot `W4A8` PTQ (with FP32 store and INT8 store)
     - Component ablations for `3h_fwem_plus_verbatim` (`fwem_only`, `verbatim_only`)
  3. Experiment 3H.2 (`train_read_gate_rl`):
     Starting from each seed's trained `3h_fwem_forget_sparse` checkpoint with freshly
     name-seeded re-initialized `gate_fc1/gate_fc2` (backbone+writer+reader frozen),
     trains `3h_gate_sup` (supervised BCE), `3h_gate_grpo` (`(r-mean)/(std+eps)`), and
     `3h_gate_maxrl` (`(r-mean)/(mean+eps)`, exact 1-line MaxRL `arXiv:2602.02710`)
     on 6-turn mixed evicted+local episodes with strictly nonnegative binary reward
     `r in {0, 1}` (all 6 answers exact-match AND zero wasted memory reads).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3h import (
    Phase3HConfig,
    Phase3HLM,
    build_arm_config_3h,
    init_model_3h_name_seeded,
    reset_read_gate_name_seeded,
)
from math_for_llms.phase3.tasks_3h import (
    CODE_LEN,
    DEFAULT_QUERY_MIX,
    QTYPE_GIST_OVERWRITE,
    QTYPE_GIST_STATIC,
    QTYPE_LOCAL_NOMEM,
    QTYPE_VERBATIM_CODE,
    batch_to_tensors,
    derange_chunk_entities,
    generate_episode_batch,
    generate_mixed_rl_episode_batch,
)
from math_for_llms.phase3.verify_3h import verify_mem_off_purity, verify_strict_causality_3h

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3h"
CKPT_DIR = OUT_DIR / "checkpoints"


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon_3h(model: Phase3HLM, lr_muon: float = 0.015, lr_adamw: float = 2.5e-3, wd: float = 0.01) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "tok_emb" not in n and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)
    return HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr_adamw,
        weight_decay=wd,
        mode="muon",
    )


@torch.no_grad()
def eval_episodic_split(
    model: Phase3HLM,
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
) -> dict[str, float]:
    """Deterministic autoregressive greedy evaluation on fixed held-out episodes."""
    was_training = model.training
    model.eval()

    rng = np.random.default_rng(eval_seed if eval_seed is not None else (900000 + n_chunks * 100))
    n_batches = n_episodes // batch_size

    stat_ok, stat_tot = 0, 0
    ovw_ok, ovw_stale, ovw_tot = 0, 0, 0
    verb_tok_ok, verb_tok_tot = 0, 0
    verb_em_ok, verb_em_tot = 0, 0
    loc_ok, loc_tot = 0, 0
    tp, fp, tn, fn = 0, 0, 0, 0
    fgt_vals, wg_vals = [], []

    qctx = model.quant_ctx(quant_override)

    for _ in range(n_batches):
        b = generate_episode_batch(batch_size, n_chunks, "eval", rng, query_mix=DEFAULT_QUERY_MIX)
        if derange_entities:
            b.chunks = derange_chunk_entities(b.chunks)
        t = batch_to_tensors(b, device)

        store = model.write_all_chunks(
            t["chunks"],
            mem_enabled=mem_enabled,
            qctx=qctx,
            store_precision=store_precision,
            per_chunk_quant=per_chunk_quant,
        )
        if store is not None and mem_enabled:
            fgt_vals.append(store.forget_mean)
            wg_vals.append(store.write_gate_mean)

        out = model.greedy_decode_queries(
            t["q_prefix"],
            store=store,
            q_key_tokens=t["q_key_tokens"],
            use_hard_gate=True,
            disable_fwem_read=disable_fwem_read,
            disable_verbatim=disable_verbatim,
            quant_override=quant_override,
            decode_len=CODE_LEN,
        )
        preds = out["preds"]          # (B, Q, 6)
        g_act = out["gate_action"]    # (B, Q)

        qt = t["q_type"]
        tgts = t["q_targets"]
        stale = t["q_stale_target"]
        needs = t["q_needs_mem"]

        # Gist static
        m_st = qt == QTYPE_GIST_STATIC
        if m_st.any():
            stat_ok += int((preds[m_st, 0] == tgts[m_st, 0]).sum().item())
            stat_tot += int(m_st.sum().item())

        # Gist overwrite + stale-fact rate
        m_ov = qt == QTYPE_GIST_OVERWRITE
        if m_ov.any():
            ovw_ok += int((preds[m_ov, 0] == tgts[m_ov, 0]).sum().item())
            ovw_stale += int((preds[m_ov, 0] == stale[m_ov]).sum().item())
            ovw_tot += int(m_ov.sum().item())

        # Verbatim 6-token code (per-token & strict all-6 exact match!)
        m_vb = qt == QTYPE_VERBATIM_CODE
        if m_vb.any():
            eq_mat = preds[m_vb] == tgts[m_vb]  # (N, 6)
            verb_tok_ok += int(eq_mat.sum().item())
            verb_tok_tot += int(eq_mat.numel())
            verb_em_ok += int(eq_mat.all(dim=-1).sum().item())
            verb_em_tot += int(m_vb.sum().item())

        # Local in-window
        m_lo = qt == QTYPE_LOCAL_NOMEM
        if m_lo.any():
            loc_ok += int((preds[m_lo, 0] == tgts[m_lo, 0]).sum().item())
            loc_tot += int(m_lo.sum().item())

        # Read gate confusion matrix on Q_FACT queries (gist_static, gist_overwrite, local)
        m_gf = m_st | m_ov | m_lo
        if m_gf.any():
            ga = g_act[m_gf] >= 0.5
            gn = needs[m_gf] >= 0.5
            tp += int((ga & gn).sum().item())
            fp += int((ga & (~gn)).sum().item())
            tn += int(((~ga) & (~gn)).sum().item())
            fn += int(((~ga) & gn).sum().item())

    if was_training:
        model.train()

    stat_acc = 100.0 * stat_ok / max(1, stat_tot)
    ovw_acc = 100.0 * ovw_ok / max(1, ovw_tot)
    gist_all_acc = 100.0 * (stat_ok + ovw_ok) / max(1, stat_tot + ovw_tot)
    stale_rate = 100.0 * ovw_stale / max(1, ovw_tot)
    verb_tok_acc = 100.0 * verb_tok_ok / max(1, verb_tok_tot)
    verb_em_acc = 100.0 * verb_em_ok / max(1, verb_em_tot)
    loc_acc = 100.0 * loc_ok / max(1, loc_tot)
    combined_acc = 0.5 * (gist_all_acc + verb_em_acc)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    g_acc = (tp + tn) / max(1, tp + fp + tn + fn)

    return {
        "n_episodes": n_batches * batch_size,
        "n_chunks": n_chunks,
        "gist_static_acc": round(stat_acc, 4),
        "gist_overwrite_acc": round(ovw_acc, 4),
        "gist_all_acc": round(gist_all_acc, 4),
        "stale_fact_rate": round(stale_rate, 4),
        "verbatim_tok_acc": round(verb_tok_acc, 4),
        "verbatim_em_acc": round(verb_em_acc, 4),
        "local_acc": round(loc_acc, 4),
        "combined_acc": round(combined_acc, 4),
        "gate_acc": round(100.0 * g_acc, 4),
        "gate_prec": round(100.0 * prec, 4),
        "gate_rec": round(100.0 * rec, 4),
        "gate_f1": round(100.0 * f1, 4),
        "forget_mean": round(float(np.mean(fgt_vals)), 4) if fgt_vals else 0.0,
        "write_gate_mean": round(float(np.mean(wg_vals)), 4) if wg_vals else 0.0,
    }


def train_episodic_arm(
    arm: str,
    seed: int,
    steps: int = 600,
    batch_size: int = 24,
    lr_muon: float = 0.015,
    lr_adamw: float = 2.5e-3,
    wd: float = 0.01,
    n_eval_episodes: int = 256,
    overwrite: bool = False,
) -> dict:
    """Train one Gate 3H episodic arm (`3h_window_only`, `3h_fwem_vanilla`, `3h_fwem_forget_sparse`, `3h_fwem_plus_verbatim`)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    run_name = f"{arm}_s{seed}"
    out_file = OUT_DIR / f"{run_name}.json"
    ckpt_file = CKPT_DIR / f"{run_name}.pt"

    if out_file.exists() and ckpt_file.exists() and not overwrite:
        print(f"[Skip existing] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = build_arm_config_3h(arm)
    model = Phase3HLM(cfg).to(device)
    init_model_3h_name_seeded(model, seed)

    opt = make_hybrid_muon_3h(model, lr_muon=lr_muon, lr_adamw=lr_adamw, wd=wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warmup = max(30, int(0.07 * steps))
    data_rng = np.random.default_rng(seed + 1000)

    print(
        f"\n[Train 3H.1] {run_name} | params={model.param_count()/1e6:.3f}M "
        f"| store={model.store_bytes_accounting()['fp32_mib']:.3f}MiB | steps={steps} bs={batch_size}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync_device(device)
    t0 = time.perf_counter()
    history = []
    model.train()

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        b = generate_episode_batch(batch_size, n_chunks=4, split="train", rng=data_rng, query_mix=DEFAULT_QUERY_MIX)
        t = batch_to_tensors(b, device)

        opt.zero_grad(set_to_none=True)
        store = model.write_all_chunks(t["chunks"], mem_enabled=True)
        out = model.forward_queries(t["q_prefix"], t["q_ans_in"], store=store, q_key_tokens=t["q_key_tokens"])

        # Equal per-query CE weighting (1.0 per query regardless of 1-tok gist vs 6-tok verbatim code!)
        tok_ce = F.cross_entropy(
            out["ans_logits"].reshape(-1, cfg.vocab_size),
            t["q_targets"].reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(t["q_targets"].shape)
        valid = (t["q_targets"] != -100).float()
        per_q_ce = (tok_ce * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)
        ce_loss = per_q_ce.mean()

        if cfg.use_fwem:
            gate_loss = F.binary_cross_entropy_with_logits(out["gate_logits"], t["q_needs_mem"])
            loss = ce_loss + 0.25 * gate_loss
        else:
            gate_loss = torch.tensor(0.0, device=device)
            loss = ce_loss

        assert torch.isfinite(loss), f"[{run_name}] Non-finite loss at step {step}!"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (150, 300, 450, steps):
            history.append({"step": step, "ce_loss": round(float(ce_loss.item()), 4), "gate_loss": round(float(gate_loss.item()), 4)})
            print(
                f"  [{run_name} st={step:3d}/{steps} {time.perf_counter()-t0:5.1f}s] "
                f"ce={ce_loss.item():.4f} gate={gate_loss.item():.4f}",
                flush=True,
            )

    sync_device(device)
    train_sec = time.perf_counter() - t0
    peak_vram = get_peak_vram_mib(device)
    assert peak_vram < 3200.0, f"[{run_name}] Peak VRAM {peak_vram} >= 3200 MiB!"

    # Post-train integrity verification
    verify_tr = {
        "causality": verify_strict_causality_3h(model, device, run_name),
        "mem_off_purity": verify_mem_off_purity(model, device, run_name),
    }

    # Comprehensive held-out evaluation (ID 4-chunk & OOD 8-chunk)
    eval_id4_on = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True)
    eval_id4_off = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=False)
    eval_id4_der = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, derange_entities=True)

    eval_ood8_on = eval_episodic_split(model, 8, device, n_episodes=n_eval_episodes, mem_enabled=True)
    eval_ood8_off = eval_episodic_split(model, 8, device, n_episodes=n_eval_episodes, mem_enabled=False)

    # Store precision quantization & Backbone W4A8 PTQ
    quant_evals = {}
    if cfg.use_fwem:
        quant_evals["id4_store_fp16_perchunk"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, store_precision="fp16", per_chunk_quant=True)
        quant_evals["id4_store_int8_perchunk"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, store_precision="int8", per_chunk_quant=True)
        quant_evals["id4_store_int8_postwrite"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, store_precision="int8", per_chunk_quant=False)
        quant_evals["ood8_store_int8_perchunk"] = eval_episodic_split(model, 8, device, n_episodes=n_eval_episodes, mem_enabled=True, store_precision="int8", per_chunk_quant=True)
        quant_evals["id4_backbone_w4a8_fp32store"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, quant_override="w4a8", store_precision="fp32")
        quant_evals["id4_backbone_w4a8_int8store"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, quant_override="w4a8", store_precision="int8")
    else:
        quant_evals["id4_backbone_w4a8"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=False, quant_override="w4a8")

    # Component ablations for Dual Verbatim arm
    component_ablations = {}
    if cfg.use_verbatim_store:
        component_ablations["id4_fwem_only"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, disable_verbatim=True)
        component_ablations["id4_verbatim_only"] = eval_episodic_split(model, 4, device, n_episodes=n_eval_episodes, mem_enabled=True, disable_fwem_read=True)
        component_ablations["ood8_fwem_only"] = eval_episodic_split(model, 8, device, n_episodes=n_eval_episodes, mem_enabled=True, disable_verbatim=True)
        component_ablations["ood8_verbatim_only"] = eval_episodic_split(model, 8, device, n_episodes=n_eval_episodes, mem_enabled=True, disable_fwem_read=True)

    # Save checkpoint
    torch.save({"config": asdict(cfg), "state_dict": model.state_dict(), "seed": seed, "arm": arm}, ckpt_file)

    rec = {
        "run_name": run_name,
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "lr_muon": lr_muon,
        "lr_adamw": lr_adamw,
        "weight_decay": wd,
        "config": asdict(cfg),
        "total_params": model.param_count(),
        "backbone_params": model.backbone_param_count(),
        "store_accounting": model.store_bytes_accounting(),
        "train_sec": round(train_sec, 1),
        "peak_vram_mib": peak_vram,
        "history": history,
        "verify_trained": verify_tr,
        "eval_id4_on": eval_id4_on,
        "eval_id4_off": eval_id4_off,
        "eval_id4_deranged": eval_id4_der,
        "eval_ood8_on": eval_ood8_on,
        "eval_ood8_off": eval_ood8_off,
        "quant_evals": quant_evals,
        "component_ablations": component_ablations,
    }
    out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    print(
        f"  [DONE {run_name}] ID4: Gist={eval_id4_on['gist_all_acc']:.1f}% (St={eval_id4_on['gist_static_acc']:.1f}%, "
        f"Ovw={eval_id4_on['gist_overwrite_acc']:.1f}%, Stale={eval_id4_on['stale_fact_rate']:.1f}%) | "
        f"Off={eval_id4_off['gist_all_acc']:.1f}% | Der={eval_id4_der['gist_all_acc']:.1f}% | "
        f"VerbEM={eval_id4_on['verbatim_em_acc']:.1f}% | Loc={eval_id4_on['local_acc']:.1f}% || "
        f"OOD8: Gist={eval_ood8_on['gist_all_acc']:.1f}% (Ovw={eval_ood8_on['gist_overwrite_acc']:.1f}%) "
        f"VerbEM={eval_ood8_on['verbatim_em_acc']:.1f}% | VRAM={peak_vram}MiB ({train_sec:.1f}s)",
        flush=True,
    )
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# Experiment 3H.2: MaxRL vs GRPO vs Supervised Read-Gate RL (Upgrade B)
# ---------------------------------------------------------------------------

def _unbiased_pass_at_k(n_total: int, n_correct: int, k: int) -> float:
    """Exact unbiased Pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n_total - n_correct < k:
        return 1.0
    num = 1.0
    for i in range(k):
        num *= float(n_total - n_correct - i) / float(n_total - i)
    return 1.0 - num


@torch.no_grad()
def _extract_rl_turn_outcomes(
    model: Phase3HLM,
    batch_tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(h_ans, correct_read, correct_skip)` for a K-turn mixed RL episode batch.

    Returns:
      h_ans        : (B, K, D) query prefix hidden states at final token
      correct_read : (B, K) float32 binary {0, 1} exact match when action a=1 (read store)
      correct_skip : (B, K) float32 binary {0, 1} exact match when action a=0 (skip store)
    """
    B, K, Lp = batch_tensors["q_prefix"].shape
    device = batch_tensors["q_prefix"].device
    store = model.write_all_chunks(batch_tensors["chunks"], mem_enabled=True)
    ones = torch.ones((B, K), device=device)
    zeros = torch.zeros((B, K), device=device)

    out_read = model.forward_queries(
        batch_tensors["q_prefix"],
        batch_tensors["q_ans_in"],
        store=store,
        q_key_tokens=batch_tensors["q_key_tokens"],
        gate_action=ones,
    )
    out_skip = model.forward_queries(
        batch_tensors["q_prefix"],
        batch_tensors["q_ans_in"],
        store=store,
        q_key_tokens=batch_tensors["q_key_tokens"],
        gate_action=zeros,
    )
    tgt = batch_tensors["q_targets"][..., 0]
    pred_read = out_read["ans_logits"][:, :, 0, :].argmax(dim=-1)
    pred_skip = out_skip["ans_logits"][:, :, 0, :].argmax(dim=-1)
    correct_read = (pred_read == tgt).float()
    correct_skip = (pred_skip == tgt).float()
    return out_read["h_ans"].detach(), correct_read, correct_skip


def _compute_binary_episode_reward(
    actions: torch.Tensor,
    correct_read: torch.Tensor,
    correct_skip: torch.Tensor,
) -> torch.Tensor:
    """Strictly nonnegative binary episode reward `r in {0, 1}` (label-free self-verifiable!).

    `actions`: (B, G, K) binary {0, 1}
    `correct_read`, `correct_skip`: (B, K) binary {0, 1}

    `r = 1.0` iff ALL K turns produce the exact-match answer AND the policy performs ZERO
    unnecessary memory reads on turns already solvable locally (`sum(a_t * correct_skip_t) == 0`).
    """
    cr = correct_read.unsqueeze(1)   # (B, 1, K)
    cs = correct_skip.unsqueeze(1)   # (B, 1, K)
    turn_ok = actions * cr + (1.0 - actions) * cs
    all_ok = (turn_ok > 0.5).all(dim=-1)
    no_wasted_read = (actions * cs).sum(dim=-1) < 0.5
    return (all_ok & no_wasted_read).float()


@torch.no_grad()
def eval_read_gate_rl(
    model: Phase3HLM,
    eval_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    n_rollouts: int = 16,
    eval_sample_seed: int = 77777,
) -> dict[str, float]:
    """Evaluate Pass@1, Pass@4, greedy exact episode acc, Gate F1, and wasted read rate."""
    model.eval()
    g = torch.Generator(device=eval_cache[0][0].device)
    g.manual_seed(eval_sample_seed)

    pass1_list = []
    pass4_list = []
    greedy_ep_ok = 0
    total_eps = 0
    tp, fp, tn, fn = 0, 0, 0, 0
    wasted_reads, local_turns = 0, 0

    for h_ans, c_read, c_skip, needs_mem in eval_cache:
        B, K, _ = h_ans.shape
        logits = model.compute_read_gate_logits(h_ans)  # (B, K)
        probs = torch.sigmoid(logits)

        # Sample G rollouts for unbiased Pass@1 and Pass@4
        u = torch.rand((B, n_rollouts, K), generator=g, device=h_ans.device)
        acts = (u < probs.unsqueeze(1)).float()
        rews = _compute_binary_episode_reward(acts, c_read, c_skip)  # (B, G)
        c_counts = rews.sum(dim=1).cpu().numpy().astype(int)
        for c in c_counts:
            pass1_list.append(float(c) / float(n_rollouts))
            pass4_list.append(_unbiased_pass_at_k(n_rollouts, int(c), 4))

        # Greedy episode accuracy & Gate F1
        g_act = (probs >= 0.5).float()
        g_rew = _compute_binary_episode_reward(g_act.unsqueeze(1), c_read, c_skip).squeeze(1)
        greedy_ep_ok += int((g_rew > 0.5).sum().item())
        total_eps += B

        ga = g_act >= 0.5
        gn = needs_mem >= 0.5
        tp += int((ga & gn).sum().item())
        fp += int((ga & (~gn)).sum().item())
        tn += int(((~ga) & (~gn)).sum().item())
        fn += int(((~ga) & gn).sum().item())
        wasted_reads += int((ga & (c_skip > 0.5)).sum().item())
        local_turns += int((c_skip > 0.5).sum().item())

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {
        "n_episodes": total_eps,
        "pass_at_1": round(100.0 * float(np.mean(pass1_list)), 4),
        "pass_at_4": round(100.0 * float(np.mean(pass4_list)), 4),
        "greedy_ep_acc": round(100.0 * greedy_ep_ok / max(1, total_eps), 4),
        "gate_prec": round(100.0 * prec, 4),
        "gate_rec": round(100.0 * rec, 4),
        "gate_f1": round(100.0 * f1, 4),
        "wasted_read_rate": round(100.0 * wasted_reads / max(1, local_turns), 4),
    }


def _build_rl_dataset_cache(
    model: Phase3HLM,
    device: torch.device,
    n_episodes: int,
    batch_size: int,
    n_chunks: int,
    k_turns: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pre-extract `(h_ans, correct_read, correct_skip, needs_mem)` from frozen 3H.1 backbone+store."""
    model.eval()
    rng = np.random.default_rng(seed)
    cache = []
    n_batches = n_episodes // batch_size
    for _ in range(n_batches):
        b = generate_mixed_rl_episode_batch(batch_size, n_chunks, "eval", rng, k_turns=k_turns)
        t = batch_to_tensors(b, device)
        h_ans, c_read, c_skip = _extract_rl_turn_outcomes(model, t)
        cache.append((h_ans, c_read, c_skip, t["q_needs_mem"]))
    return cache


def train_read_gate_rl_arms(
    base_arm: str,
    seed: int,
    steps: int = 200,
    batch_size: int = 32,
    k_turns: int = 6,
    n_rollouts: int = 16,
    lr: float = 2e-3,
    n_train_pool: int = 1024,
    n_eval_episodes: int = 256,
    overwrite: bool = False,
) -> dict[str, dict]:
    """Run all 3 read-gate arms (`3h_gate_sup`, `3h_gate_grpo`, `3h_gate_maxrl`) on exact shared seed & cache."""
    device = setup_cuda_guardrail(0.78)
    ckpt_path = CKPT_DIR / f"{base_arm}_s{seed}.pt"
    assert ckpt_path.exists(), f"Base checkpoint missing: {ckpt_path}"

    arms = ("3h_gate_sup", "3h_gate_grpo", "3h_gate_maxrl")
    if all((OUT_DIR / f"{a}_s{seed}.json").exists() for a in arms) and not overwrite:
        print(f"[Skip existing 3H.2 RL seed={seed}]", flush=True)
        return {a: json.loads((OUT_DIR / f"{a}_s{seed}.json").read_text(encoding="utf-8")) for a in arms}

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Phase3HConfig(**ckpt["config"])
    model = Phase3HLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Pre-extract deterministic train & held-out eval feature caches (shared identically across all 3 arms!)
    print(f"\n[3H.2 Cache seed={seed}] Extracting {n_train_pool} train + {n_eval_episodes} eval {k_turns}-turn mixed episodes from {base_arm}_s{seed}...", flush=True)
    t_c = time.perf_counter()
    train_cache = _build_rl_dataset_cache(model, device, n_train_pool, batch_size, n_chunks=4, k_turns=k_turns, seed=seed + 50000)
    eval_cache_id4 = _build_rl_dataset_cache(model, device, n_eval_episodes, batch_size, n_chunks=4, k_turns=k_turns, seed=950400)
    eval_cache_ood8 = _build_rl_dataset_cache(model, device, n_eval_episodes, batch_size, n_chunks=8, k_turns=k_turns, seed=950800)
    print(f"  Cache ready in {time.perf_counter()-t_c:.1f}s!", flush=True)

    # Freeze everything EXCEPT gate_fc1 and gate_fc2
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("gate_fc1.") or n.startswith("gate_fc2."))
    gate_params = [p for p in model.parameters() if p.requires_grad]

    results = {}
    mid_step = steps // 2

    for arm in arms:
        run_name = f"{arm}_s{seed}"
        out_file = OUT_DIR / f"{run_name}.json"

        # Exact identical fresh random read-gate init across all 3 arms!
        reset_read_gate_name_seeded(model, seed=seed)
        opt = torch.optim.AdamW(gate_params, lr=lr, weight_decay=0.01)
        idx_rng = np.random.default_rng(seed + 8888)
        samp_gen = torch.Generator(device=device)
        samp_gen.manual_seed(seed + 9999)

        init_eval = eval_read_gate_rl(model, eval_cache_id4, n_rollouts=n_rollouts)
        curve = [{"step": 0, **init_eval}]
        mid_eval = None

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync_device(device)
        t0 = time.perf_counter()
        nonzero_prompt_fracs = []
        eps = 1e-6

        for step in range(1, steps + 1):
            model.train()
            b_idx = int(idx_rng.integers(0, len(train_cache)))
            h_ans, c_read, c_skip, needs_mem = train_cache[b_idx]
            B, K, _ = h_ans.shape

            opt.zero_grad(set_to_none=True)
            logits = model.compute_read_gate_logits(h_ans)  # (B, K)

            if arm == "3h_gate_sup":
                loss = F.binary_cross_entropy_with_logits(logits, needs_mem)
            else:
                probs = torch.sigmoid(logits).detach()
                u = torch.rand((B, n_rollouts, K), generator=samp_gen, device=device)
                acts = (u < probs.unsqueeze(1)).float()  # (B, G, K)
                r = _compute_binary_episode_reward(acts, c_read, c_skip)  # (B, G) strictly in {0.0, 1.0}
                mean_r = r.mean(dim=1, keepdim=True)
                nonzero_prompt_fracs.append(float((mean_r > 0.0).float().mean().item()))

                if arm == "3h_gate_grpo":
                    std_r = r.std(dim=1, unbiased=False, keepdim=True)
                    adv = (r - mean_r) / (std_r + eps)
                elif arm == "3h_gate_maxrl":
                    # Exact 1-line MaxRL (arXiv:2602.02710) on strictly nonnegative r in {0, 1}!
                    adv = (r - mean_r) / (mean_r + eps)
                else:
                    raise ValueError(arm)

                log_p_turn = acts * F.logsigmoid(logits.unsqueeze(1)) + (1.0 - acts) * F.logsigmoid(-logits.unsqueeze(1))
                log_p_ep = log_p_turn.sum(dim=-1)  # (B, G)
                loss = -(adv.detach() * log_p_ep).mean()

            assert torch.isfinite(loss), f"[{run_name}] Non-finite loss at step {step}!"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
            opt.step()

            if step in (steps // 4, mid_step, (3 * steps) // 4, steps):
                ev = eval_read_gate_rl(model, eval_cache_id4, n_rollouts=n_rollouts)
                curve.append({"step": step, **ev})
                if step == mid_step:
                    mid_eval = ev

        sync_device(device)
        train_sec = time.perf_counter() - t0
        final_id4 = curve[-1]
        final_ood8 = eval_read_gate_rl(model, eval_cache_ood8, n_rollouts=n_rollouts)
        peak_vram = get_peak_vram_mib(device)

        # Save RL-tuned gate checkpoint
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict(), "seed": seed, "arm": arm}, CKPT_DIR / f"{run_name}.pt")

        rec = {
            "run_name": run_name,
            "arm": arm,
            "base_arm": base_arm,
            "seed": seed,
            "steps": steps,
            "mid_step": mid_step,
            "batch_size": batch_size,
            "k_turns": k_turns,
            "n_rollouts": n_rollouts,
            "lr": lr,
            "train_sec": round(train_sec, 2),
            "peak_vram_mib": peak_vram,
            "mean_active_prompt_frac": round(float(np.mean(nonzero_prompt_fracs)), 4) if nonzero_prompt_fracs else 1.0,
            "init_eval_id4": init_eval,
            "mid_eval_id4": mid_eval,
            "final_eval_id4": final_id4,
            "final_eval_ood8": final_ood8,
            "learning_curve_id4": curve,
        }
        out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results[arm] = rec
        print(
            f"  [DONE {run_name:16s}] Init P@1={init_eval['pass_at_1']:4.1f}% -> "
            f"Mid({mid_step}) P@1={mid_eval['pass_at_1']:5.1f}% -> "
            f"Final ID4: P@1={final_id4['pass_at_1']:5.1f}% P@4={final_id4['pass_at_4']:5.1f}% "
            f"Greedy={final_id4['greedy_ep_acc']:5.1f}% F1={final_id4['gate_f1']:5.1f}% "
            f"Wasted={final_id4['wasted_read_rate']:4.1f}% | OOD8 P@1={final_ood8['pass_at_1']:5.1f}% ({train_sec:.2f}s)",
            flush=True,
        )

    del model, train_cache, eval_cache_id4, eval_cache_ood8
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results
