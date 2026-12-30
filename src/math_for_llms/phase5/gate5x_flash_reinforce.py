"""Phase 5.5 — Gate 5X Track 5X.2: Clean PyTorch/MPS Implementation of NVIDIA FlashREINFORCE
(arXiv:2612.31936, Apache-2.0) + Matched Vanilla GRPO Baseline & Batched KV-Cached Rollout Engine.

Attribution:
  Implements NVIDIA Skill2Env FlashREINFORCE (arXiv:2612.31936, Apache-2.0 license) Eq. 2:
    - Critic-free (zero value network)
    - Reference-model-free (zero frozen reference model in memory -> ref_model = None)
    - Dr. GRPO zero-std-bias group baseline: A_i = R_i - mean_j(R_j)
    - Per-trace token averaging: (1 / |y_i|) * sum_t (...)  (eliminates length bias)
    - Trace-level binary-KL ratio mask (delta = 1e-2):
        D_i = (1 / |y_i|) * sum_t (exp(log_pi_new - log_pi_old) - 1 - (log_pi_new - log_pi_old))
        m_i = 1[D_i <= delta]   (detached binary mask suppressing drifted off-policy traces)
    - Strict multiplicative verifier gating: R_i = R_format(y_i) * R_correct(y_i)

Also provides:
  - Exact batched KV-cached rollout engine for `Phase3FLM` (`champ_g6` with 2:1 SWA64-RoPE +
    Global-NoPE + all-layer g6 + direct_ag + Engram L1-L2), supporting single-prompt `B=1 -> G`
    KV broadcast for fast on-policy sampling and length-bucketed greedy evaluation (FP32 & W4-all).
  - Matched Vanilla GRPO baseline (explicit frozen reference model `beta_kl = 0.04` + group-std
    normalization + token-concatenated averaging) for controlled memory, wallclock, and quality
    comparison.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    get_peak_vram_mib,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3f import Phase3FLM
from math_for_llms.phase5.gate5x_rl_tasks import RLTask, verify_completion


# ---------------------------------------------------------------------------
# Fast Exact KV-Cached Batched Generator for `Phase3FLM` (Supports FP32 & W4-all)
# ---------------------------------------------------------------------------

def _init_3f_decode_state(
    model: Phase3FLM,
    batch_size: int,
    max_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    caches = [blk.attn.init_cache(batch_size, max_len, device, dtype) for blk in model.blocks]
    max_n = max(model.cfg.engram_orders) if model.cfg.use_engram else 1
    tok_hist = (
        torch.full((batch_size, max_n - 1), model.cfg.vocab_size, dtype=torch.int64, device=device)
        if (model.cfg.use_engram and max_n > 1)
        else None
    )
    conv_bufs = (
        {
            key: torch.zeros(batch_size, model.cfg.dim, mod.conv_kernel - 1, device=device, dtype=dtype)
            for key, mod in model.engram_modules.items()
        }
        if model.cfg.use_engram
        else {}
    )
    cos, sin = model._get_rope(max_len, device)
    return {
        "pos": 0,
        "max_len": max_len,
        "caches": caches,
        "tok_hist": tok_hist,
        "conv_bufs": conv_bufs,
        "cos": cos,
        "sin": sin,
        "max_n": max_n,
    }


def _broadcast_3f_decode_state(state: dict[str, Any], g: int) -> dict[str, Any]:
    """Expand a `B=1` prefilled KV + Engram decode state to `B=g` independent rollout copies."""
    new_caches = []
    for c in state["caches"]:
        new_caches.append(
            {
                "k": c["k"].expand(g, -1, -1, -1).contiguous().clone(),
                "v": c["v"].expand(g, -1, -1, -1).contiguous().clone(),
                "len": int(c["len"]),
                "cap": int(c["cap"]),
            }
        )
    tok_hist = (
        state["tok_hist"].expand(g, -1).contiguous().clone()
        if state["tok_hist"] is not None
        else None
    )
    conv_bufs = {
        k: v.expand(g, -1, -1).contiguous().clone()
        for k, v in state["conv_bufs"].items()
    }
    return {
        "pos": int(state["pos"]),
        "max_len": int(state["max_len"]),
        "caches": new_caches,
        "tok_hist": tok_hist,
        "conv_bufs": conv_bufs,
        "cos": state["cos"],
        "sin": state["sin"],
        "max_n": int(state["max_n"]),
    }


@torch.no_grad()
def _forward_3f_step(
    model: Phase3FLM,
    tok_step: torch.Tensor,  # (B, 1) int64
    state: dict[str, Any],
    qctx: dict[str, Any],
    emb_w: torch.Tensor,
) -> torch.Tensor:
    """Single-token exact KV + SWA + Engram step returning `(B, V)` logits."""
    pos = int(state["pos"])
    u = F.embedding(tok_step, emb_w)
    if model.cfg.use_engram:
        max_n = int(state["max_n"])
        if max_n > 1:
            win = torch.cat([state["tok_hist"], tok_step], dim=1)
            state["tok_hist"] = win[:, 1:]
        else:
            win = tok_step
    else:
        win = None

    cos = state["cos"]
    sin = state["sin"]
    for l, blk in enumerate(model.blocks):
        key = str(l)
        if model.cfg.use_engram and key in model.engram_modules:
            u, state["conv_bufs"][key] = model.engram_modules[key].forward_step(
                u,
                win,  # type: ignore[arg-type]
                state["conv_bufs"][key],
                quant_ctx=qctx,
            )
        u = blk.forward_step(u, pos, cos, sin, state["caches"][l], qctx)

    state["pos"] = pos + 1
    ht = model.final_norm(u)
    if qctx["mode"] == "w4a8":
        ht = quantize_a8_per_token(ht)
    return F.linear(ht, emb_w)[:, 0, :]


@torch.no_grad()
def sample_group_rollouts_3f(
    model: Phase3FLM,
    prompt_ids: list[int],
    eos_id: int,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    rng_cpu: torch.Generator,
    quant_override: str = "none",
) -> tuple[list[list[int]], list[list[float]]]:
    """Generate `group_size` independent rollouts for one prompt via `B=1 -> G` KV broadcast.

    Returns `(completion_token_lists, behavior_logprob_lists)` where each behavior log-prob
    matches the exact model log-softmax at sampling time (before temperature/top-p distortion,
    or exact policy log-prob `log pi_old(y_t | x, y_<t)` for KL importance ratio!).
    """
    was_training = model.training
    model.eval()
    qctx = model.quant_ctx(quant_override)
    emb_w = model.tok_emb.weight
    if qctx["mode"] != "none":
        emb_w = apply_phase3_weight_quant(emb_w, qctx)

    p_len = len(prompt_ids)
    max_len = min(model.cfg.seq_len, p_len + max_new_tokens + 2)
    eff_max_new = max(1, max_len - p_len)

    # 1. Prefill prompt ONCE at B=1
    state1 = _init_3f_decode_state(model, 1, max_len, device, dtype=emb_w.dtype)
    p_tensor = torch.tensor(prompt_ids, dtype=torch.int64, device=device).unsqueeze(0)
    last_logits1 = None
    for t in range(p_len):
        last_logits1 = _forward_3f_step(model, p_tensor[:, t : t + 1], state1, qctx, emb_w)
    assert last_logits1 is not None

    # 2. Broadcast KV + Engram state to B = group_size
    state_g = _broadcast_3f_decode_state(state1, group_size)
    logits = last_logits1.expand(group_size, -1).contiguous()

    finished = torch.zeros(group_size, dtype=torch.bool, device="cpu")
    comp_tokens: list[list[int]] = [[] for _ in range(group_size)]
    comp_logprobs: list[list[float]] = [[] for _ in range(group_size)]

    inv_temp = 1.0 / max(temperature, 1e-4)

    for _step in range(eff_max_new):
        logits_f = logits.float().cpu()
        raw_log_probs = F.log_softmax(logits_f, dim=-1)

        # Sample on CPU with deterministic generator (100% reproducible across runs!)
        if temperature <= 1e-4:
            nxt_cpu = torch.argmax(logits_f, dim=-1)
        else:
            scaled = logits_f * inv_temp
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                probs_sorted = F.softmax(sorted_logits, dim=-1)
                picked_pos = torch.multinomial(probs_sorted, num_samples=1, generator=rng_cpu).squeeze(-1)
                nxt_cpu = sorted_idx.gather(1, picked_pos.unsqueeze(1)).squeeze(1)
            else:
                probs = F.softmax(scaled, dim=-1)
                nxt_cpu = torch.multinomial(probs, num_samples=1, generator=rng_cpu).squeeze(-1)

        chosen_lp = raw_log_probs.gather(1, nxt_cpu.unsqueeze(1)).squeeze(1)

        for gi in range(group_size):
            if not bool(finished[gi]):
                tid = int(nxt_cpu[gi].item())
                lp = float(chosen_lp[gi].item())
                comp_tokens[gi].append(tid)
                comp_logprobs[gi].append(lp)
                if tid == eos_id:
                    finished[gi] = True

        if bool(finished.all()):
            break

        nxt_dev = nxt_cpu.to(device=device, dtype=torch.int64).unsqueeze(1)
        logits = _forward_3f_step(model, nxt_dev, state_g, qctx, emb_w)

    if was_training:
        model.train()
    return comp_tokens, comp_logprobs


@torch.no_grad()
def greedy_generate_batch_equal_len_3f(
    model: Phase3FLM,
    prompts_ids: list[list[int]],
    eos_id: int,
    max_new_tokens: int,
    device: torch.device,
    quant_override: str = "none",
) -> list[list[int]]:
    """Exact greedy decode for a batch of prompts sharing the EXACT same prompt length."""
    B = len(prompts_ids)
    assert B >= 1
    p_len = len(prompts_ids[0])
    assert all(len(p) == p_len for p in prompts_ids)

    was_training = model.training
    model.eval()
    qctx = model.quant_ctx(quant_override)
    emb_w = model.tok_emb.weight
    if qctx["mode"] != "none":
        emb_w = apply_phase3_weight_quant(emb_w, qctx)

    max_len = min(model.cfg.seq_len, p_len + max_new_tokens + 2)
    eff_max_new = max(1, max_len - p_len)

    state = _init_3f_decode_state(model, B, max_len, device, dtype=emb_w.dtype)
    p_tensor = torch.tensor(prompts_ids, dtype=torch.int64, device=device)
    logits = None
    for t in range(p_len):
        logits = _forward_3f_step(model, p_tensor[:, t : t + 1], state, qctx, emb_w)
    assert logits is not None

    finished = [False] * B
    outs: list[list[int]] = [[] for _ in range(B)]

    for _ in range(eff_max_new):
        nxt = torch.argmax(logits.float(), dim=-1)
        nxt_cpu = nxt.cpu().tolist()
        all_done = True
        for bi, tid in enumerate(nxt_cpu):
            if not finished[bi]:
                outs[bi].append(int(tid))
                if int(tid) == eos_id:
                    finished[bi] = True
                else:
                    all_done = False
        if all_done:
            break
        logits = _forward_3f_step(model, nxt.to(dtype=torch.int64).unsqueeze(1), state, qctx, emb_w)

    if was_training:
        model.train()
    return outs


@torch.no_grad()
def evaluate_rl_tasks_3f(
    model: Phase3FLM,
    tasks: list[RLTask],
    tok: Tokenizer,
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 128,
    max_batch: int = 24,
    quant_override: str = "none",
) -> dict[str, Any]:
    """Evaluate strict held-out End-to-End Pass@1 (`R_format * R_correct`) across all 3 skills.

    Buckets prompts by exact token length for fast zero-padding KV-cached greedy decoding!
    """
    # Group task indices by prompt length
    by_len: dict[int, list[tuple[int, list[int]]]] = {}
    for idx, t in enumerate(tasks):
        pids = tok.encode(t.prompt).ids
        by_len.setdefault(len(pids), []).append((idx, pids))

    completions: list[str] = [""] * len(tasks)
    comp_lens: list[int] = [0] * len(tasks)

    for _plen, items in by_len.items():
        for st in range(0, len(items), max_batch):
            chunk = items[st : st + max_batch]
            pids_batch = [p for _, p in chunk]
            gen_batch = greedy_generate_batch_equal_len_3f(
                model,
                pids_batch,
                eos_id=eos_id,
                max_new_tokens=max_new_tokens,
                device=device,
                quant_override=quant_override,
            )
            for (orig_idx, _), g_ids in zip(chunk, gen_batch):
                # Strip trailing EOS
                if g_ids and g_ids[-1] == eos_id:
                    g_ids = g_ids[:-1]
                completions[orig_idx] = tok.decode(g_ids)
                comp_lens[orig_idx] = len(g_ids)

    by_skill: dict[str, list[dict[str, float]]] = {"calc": [], "code_exec": [], "tool_json": []}
    for task, comp in zip(tasks, completions):
        res = verify_completion(task, comp)
        by_skill[task.skill].append(res)

    skill_metrics: dict[str, Any] = {}
    strict_vals: list[float] = []
    fmt_vals: list[float] = []
    corr_vals: list[float] = []

    for sk in ("calc", "code_exec", "tool_json"):
        rows = by_skill[sk]
        n = max(1, len(rows))
        p_strict = 100.0 * sum(r["r_mult"] for r in rows) / n
        p_fmt = 100.0 * sum(r["r_format"] for r in rows) / n
        p_corr = 100.0 * sum(r["r_correct"] for r in rows) / n
        strict_vals.append(p_strict)
        fmt_vals.append(p_fmt)
        corr_vals.append(p_corr)
        skill_metrics[sk] = {
            "n": len(rows),
            "strict_pass1_pct": round(p_strict, 2),
            "format_valid_pct": round(p_fmt, 2),
            "answer_correct_pct": round(p_corr, 2),
        }

    return {
        "quant_override": quant_override,
        "n_tasks": len(tasks),
        "macro_strict_pass1_pct": round(float(np.mean(strict_vals)), 2),
        "macro_format_valid_pct": round(float(np.mean(fmt_vals)), 2),
        "macro_answer_correct_pct": round(float(np.mean(corr_vals)), 2),
        "mean_completion_tokens": round(float(np.mean(comp_lens)), 2),
        "by_skill": skill_metrics,
    }


# ---------------------------------------------------------------------------
# RL Trainer: NVIDIA FlashREINFORCE (Eq. 2) vs Vanilla GRPO (with Frozen Ref)
# ---------------------------------------------------------------------------

@dataclass
class RLTrainConfig:
    algorithm: str              # "flash_reinforce" | "vanilla_grpo"
    reward_mode: str            # "multiplicative" | "additive"
    steps: int = 120
    prompts_per_step: int = 4
    group_size: int = 8
    mini_epochs: int = 2        # 2 policy epochs per rollout batch -> exercises binary-KL mask!
    max_new_tokens: int = 64
    temperature: float = 0.85
    top_p: float = 0.95
    lr: float = 3.0e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # FlashREINFORCE Eq. 2 trace-level binary-KL threshold delta = 1e-2
    kl_mask_delta: float = 1.0e-2
    # Vanilla GRPO explicit frozen ref model KL weight beta = 0.04
    grpo_beta_kl: float = 0.04
    grpo_clip_eps: float = 0.2
    warmup_steps: int = 0
    seed: int = 42


def _compute_completion_logprobs(
    model: Phase3FLM,
    seqs: torch.Tensor,         # (N, L_max) int64
    comp_mask: torch.Tensor,    # (N, L_max - 1) float32 (1.0 on completion target positions)
) -> torch.Tensor:
    """Compute per-position log-probabilities `log pi(y_t | x, y_<t)` of shape `(N, L_max - 1)`."""
    logits = model(seqs[:, :-1])  # (N, L_max - 1, V)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = seqs[:, 1:].unsqueeze(-1)
    tok_lp = log_probs.gather(2, targets).squeeze(-1)  # (N, L_max - 1)
    return tok_lp * comp_mask


def run_rl_post_training(
    policy: Phase3FLM,
    train_tasks: list[RLTask],
    tok: Tokenizer,
    eos_id: int,
    cfg: RLTrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Run controlled on-policy RL (`NVIDIA FlashREINFORCE` OR `Vanilla GRPO`) on `policy`.

    Crucially:
      - `FlashREINFORCE`: `ref_model = None`, ZERO critic, ZERO ref model in memory!
      - `Vanilla GRPO`  : `ref_model = copy.deepcopy(policy).eval()` kept in memory on `device`!
    Tracks exact wallclock `s/step`, peak memory (`MiB`), trace KL, binary-KL mask pass rate,
    and training reward trajectories.
    """
    assert cfg.algorithm in ("flash_reinforce", "vanilla_grpo")
    assert cfg.reward_mode in ("multiplicative", "additive")

    # Reference model allocation: STRICTLY None for FlashREINFORCE, frozen copy for Vanilla GRPO!
    ref_model: Phase3FLM | None = None
    ref_model_param_count = 0
    if cfg.algorithm == "vanilla_grpo":
        ref_model = copy.deepcopy(policy).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model_param_count = int(ref_model.param_count())

    # Optimizer: AdamW on dense backbone + SparseAdam on sparse Engram tables (standard for Phase3FLM)
    dense_params: list[nn.Parameter] = []
    sparse_params: list[nn.Parameter] = []
    for n, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if "engram_modules." in n and ".tables." in n and policy.cfg.engram_sparse:
            sparse_params.append(p)
        else:
            dense_params.append(p)

    opt_dense = torch.optim.AdamW(dense_params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    opt_sparse = (
        torch.optim.SparseAdam(sparse_params, lr=cfg.lr, betas=(0.9, 0.95))
        if sparse_params
        else None
    )

    rng_np = np.random.default_rng(cfg.seed + 7000)
    rng_torch = torch.Generator(device="cpu").manual_seed(cfg.seed + 9000)

    # Stratify training tasks by skill so every step has balanced skill coverage
    by_skill = {
        "calc": [t for t in train_tasks if t.skill == "calc"],
        "code_exec": [t for t in train_tasks if t.skill == "code_exec"],
        "tool_json": [t for t in train_tasks if t.skill == "tool_json"],
    }
    skill_cycle = ["calc", "code_exec", "tool_json"]

    # Track peak process RSS & MPS driver allocated memory
    import resource

    def _rss_mib() -> float:
        # On macOS, ru_maxrss is in bytes!
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)

    def _mps_alloc_mib() -> float:
        if device.type == "mps" and hasattr(torch, "mps"):
            cur = getattr(torch.mps, "current_allocated_memory", None)
            if cur is not None:
                return float(cur()) / (1024.0 * 1024.0)
        return get_peak_vram_mib(device)

    sync_device(device)
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    base_mps_mib = _mps_alloc_mib()
    peak_mps_mib = base_mps_mib

    step_times: list[float] = []
    hist_strict_r: list[float] = []
    hist_used_r: list[float] = []
    hist_fmt_r: list[float] = []
    hist_kl: list[float] = []
    hist_kl_mask_keep: list[float] = []

    t_start = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        t_st = time.perf_counter()
        if cfg.warmup_steps > 0:
            lr_mult = min(1.0, float(step) / float(cfg.warmup_steps))
            for pg in opt_dense.param_groups:
                pg["lr"] = cfg.lr * lr_mult
            if opt_sparse is not None:
                for pg in opt_sparse.param_groups:
                    pg["lr"] = cfg.lr * lr_mult

        # Sample `prompts_per_step` balanced tasks across the 3 skills
        step_tasks: list[RLTask] = []
        for pi in range(cfg.prompts_per_step):
            sk = skill_cycle[(step * cfg.prompts_per_step + pi) % 3]
            pool = by_skill[sk]
            step_tasks.append(pool[int(rng_np.integers(0, len(pool)))])

        # 1. On-policy rollout generation (`G = 8` rollouts per prompt!)
        all_seqs: list[list[int]] = []
        all_prompt_lens: list[int] = []
        all_old_lps: list[list[float]] = []
        all_advs: list[float] = []
        step_strict_vals: list[float] = []
        step_used_vals: list[float] = []
        step_fmt_vals: list[float] = []

        for task in step_tasks:
            p_ids = tok.encode(task.prompt).ids
            comps_ids, comps_lps = sample_group_rollouts_3f(
                policy,
                prompt_ids=p_ids,
                eos_id=eos_id,
                group_size=cfg.group_size,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                device=device,
                rng_cpu=rng_torch,
                quant_override="none",
            )

            group_rewards: list[float] = []
            for g_ids in comps_ids:
                clean_ids = g_ids[:-1] if (g_ids and g_ids[-1] == eos_id) else g_ids
                comp_str = tok.decode(clean_ids)
                v = verify_completion(task, comp_str)
                r_used = v["r_mult"] if cfg.reward_mode == "multiplicative" else v["r_add"]
                group_rewards.append(float(r_used))
                step_strict_vals.append(float(v["r_mult"]))
                step_used_vals.append(float(r_used))
                step_fmt_vals.append(float(v["r_format"]))

            r_arr = np.asarray(group_rewards, dtype=np.float64)
            r_mean = float(r_arr.mean())
            if cfg.algorithm == "flash_reinforce":
                # Dr. GRPO zero-std-bias group baseline: A_i = R_i - mean(R)
                advs = (r_arr - r_mean).tolist()
            else:
                # Standard GRPO std-normalized advantage: A_i = (R_i - mean(R)) / (std(R) + 1e-4)
                r_std = float(r_arr.std())
                advs = ((r_arr - r_mean) / (r_std + 1e-4)).tolist()

            for g_ids, g_lps, adv in zip(comps_ids, comps_lps, advs):
                if len(g_ids) == 0:
                    continue
                seq = p_ids + g_ids
                if len(seq) > policy.cfg.seq_len:
                    trim = len(seq) - policy.cfg.seq_len
                    seq = seq[:-trim]
                    g_lps = g_lps[:-trim]
                if len(g_lps) == 0:
                    continue
                all_seqs.append(seq)
                all_prompt_lens.append(len(p_ids))
                all_old_lps.append(g_lps)
                all_advs.append(float(adv))

        # Pack variable-length rollouts into padded batch tensors
        n_roll = len(all_seqs)
        max_l = max(len(s) for s in all_seqs)
        seq_t = torch.full((n_roll, max_l), eos_id, dtype=torch.int64, device=device)
        comp_mask = torch.zeros((n_roll, max_l - 1), dtype=torch.float32, device=device)
        old_lp_t = torch.zeros((n_roll, max_l - 1), dtype=torch.float32, device=device)
        adv_t = torch.tensor(all_advs, dtype=torch.float32, device=device)

        for i, (s, pl, olp) in enumerate(zip(all_seqs, all_prompt_lens, all_old_lps)):
            seq_t[i, : len(s)] = torch.tensor(s, dtype=torch.int64, device=device)
            c_len = len(olp)
            # Completion tokens sit at seq indices [pl : pl + c_len], which are targets at [pl - 1 : pl - 1 + c_len]
            st_pos = pl - 1
            comp_mask[i, st_pos : st_pos + c_len] = 1.0
            old_lp_t[i, st_pos : st_pos + c_len] = torch.tensor(olp, dtype=torch.float32, device=device)

        comp_lengths = comp_mask.sum(dim=1).clamp(min=1.0)  # (N,)

        # Precompute frozen reference log-probs ONLY for Vanilla GRPO
        ref_lp_t: torch.Tensor | None = None
        if ref_model is not None:
            with torch.no_grad():
                ref_lp_t = _compute_completion_logprobs(ref_model, seq_t, comp_mask)

        # 2. Policy optimization (`mini_epochs` updates per rollout batch)
        policy.train()
        step_kls: list[float] = []
        step_mask_keeps: list[float] = []

        # Skip gradient update cleanly if all advantages in batch are identically 0 (e.g. 0% or 100% uniform group)
        has_signal = bool(adv_t.abs().max().item() > 1e-8)

        if has_signal:
            for _ep in range(cfg.mini_epochs):
                opt_dense.zero_grad(set_to_none=True)
                if opt_sparse is not None:
                    opt_sparse.zero_grad(set_to_none=True)

                new_lp_t = _compute_completion_logprobs(policy, seq_t, comp_mask)
                log_ratio = (new_lp_t - old_lp_t) * comp_mask
                log_ratio_clamped = log_ratio.clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio_clamped)

                if cfg.algorithm == "flash_reinforce":
                    # NVIDIA FlashREINFORCE (Eq. 2):
                    #   - Trace-level non-negative Schulman k3 KL between old rollout policy & current policy
                    #   - Binary trace mask m_i = 1[D_i <= delta] (delta = 1e-2)
                    #   - Per-trace token averaging (1 / |y_i|)
                    with torch.no_grad():
                        tok_kl = (torch.exp(-log_ratio_clamped) - 1.0 + log_ratio_clamped) * comp_mask
                        trace_kl = tok_kl.sum(dim=1) / comp_lengths  # (N,)
                        bin_mask = (trace_kl <= cfg.kl_mask_delta).float()  # (N,)
                        step_kls.append(float(trace_kl.mean().item()))
                        step_mask_keeps.append(float(bin_mask.mean().item()))

                    # Per-trace averaged importance-weighted policy gradient masked by binary KL gate
                    # Note: on mini-epoch 0, ratio == 1.0 with grad == grad(log pi_new)!
                    per_trace_obj = (ratio * comp_mask).sum(dim=1) / comp_lengths
                    loss = -(bin_mask * adv_t * per_trace_obj).mean()
                else:
                    # Standard Vanilla GRPO:
                    #   - Token-concatenated averaging (length-biased!)
                    #   - Clipped PPO surrogate + explicit frozen ref-model KL penalty beta_kl
                    assert ref_lp_t is not None
                    ratio_clip = torch.clamp(ratio, 1.0 - cfg.grpo_clip_eps, 1.0 + cfg.grpo_clip_eps)
                    adv_tok = adv_t.unsqueeze(1)
                    surr = torch.minimum(ratio * adv_tok, ratio_clip * adv_tok)
                    # Schulman k3 KL against explicit frozen reference model
                    log_ref_diff = (ref_lp_t - new_lp_t).clamp(-10.0, 10.0)
                    kl_ref = (torch.exp(log_ref_diff) - 1.0 - log_ref_diff) * comp_mask
                    with torch.no_grad():
                        step_kls.append(float((kl_ref.sum() / comp_mask.sum().clamp(min=1.0)).item()))
                        step_mask_keeps.append(1.0)
                    tok_loss = -(surr - cfg.grpo_beta_kl * kl_ref) * comp_mask
                    loss = tok_loss.sum() / comp_mask.sum().clamp(min=1.0)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(dense_params, cfg.grad_clip)
                opt_dense.step()
                if opt_sparse is not None:
                    opt_sparse.step()

                peak_mps_mib = max(peak_mps_mib, _mps_alloc_mib())
        else:
            step_kls.append(0.0)
            step_mask_keeps.append(1.0)

        sync_device(device)
        dt = time.perf_counter() - t_st
        step_times.append(dt)
        hist_strict_r.append(float(np.mean(step_strict_vals)))
        hist_used_r.append(float(np.mean(step_used_vals)))
        hist_fmt_r.append(float(np.mean(step_fmt_vals)))
        hist_kl.append(float(np.mean(step_kls)))
        hist_kl_mask_keep.append(float(np.mean(step_mask_keeps)))

        if step == 1 or step % 20 == 0 or step == cfg.steps:
            recent = slice(max(0, step - 20), step)
            print(
                f"  [{cfg.algorithm}/{cfg.reward_mode} s{cfg.seed}] st={step:3d}/{cfg.steps} | "
                f"strictR={100*np.mean(hist_strict_r[recent]):5.1f}% "
                f"usedR={100*np.mean(hist_used_r[recent]):5.1f}% "
                f"fmt={100*np.mean(hist_fmt_r[recent]):5.1f}% | "
                f"kl={np.mean(hist_kl[recent]):.4f} keep={100*np.mean(hist_kl_mask_keep[recent]):5.1f}% | "
                f"{dt:.2f}s/st | mps={peak_mps_mib:.0f}MiB",
                flush=True,
            )

    total_wall = time.perf_counter() - t_start
    del ref_model, opt_dense, opt_sparse
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    return {
        "algorithm": cfg.algorithm,
        "reward_mode": cfg.reward_mode,
        "has_critic": False,
        "has_ref_model": bool(cfg.algorithm == "vanilla_grpo"),
        "ref_model_param_count": ref_model_param_count,
        "steps": cfg.steps,
        "prompts_per_step": cfg.prompts_per_step,
        "group_size": cfg.group_size,
        "total_rollouts": cfg.steps * cfg.prompts_per_step * cfg.group_size,
        "mini_epochs": cfg.mini_epochs,
        "kl_mask_delta": cfg.kl_mask_delta if cfg.algorithm == "flash_reinforce" else None,
        "grpo_beta_kl": cfg.grpo_beta_kl if cfg.algorithm == "vanilla_grpo" else None,
        "total_wall_sec": round(total_wall, 2),
        "mean_step_sec": round(float(np.mean(step_times)), 4),
        "median_step_sec": round(float(np.median(step_times)), 4),
        "base_mps_alloc_mib": round(base_mps_mib, 2),
        "peak_mps_alloc_mib": round(peak_mps_mib, 2),
        "peak_process_rss_mib": round(_rss_mib(), 2),
        "first20_strict_reward_pct": round(100.0 * float(np.mean(hist_strict_r[:20])), 2),
        "last20_strict_reward_pct": round(100.0 * float(np.mean(hist_strict_r[-20:])), 2),
        "last20_used_reward_pct": round(100.0 * float(np.mean(hist_used_r[-20:])), 2),
        "last20_format_pct": round(100.0 * float(np.mean(hist_fmt_r[-20:])), 2),
        "mean_trace_kl": round(float(np.mean(hist_kl)), 6),
        "mean_kl_mask_keep_pct": round(100.0 * float(np.mean(hist_kl_mask_keep)), 2),
    }
