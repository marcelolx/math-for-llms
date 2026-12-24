"""Phase 3 — Gate 3E Unified Trainer & Evaluator (Tasks A/B Reasoning + WikiText-103 LM).

Provides:
  1. Reasoning Training & Full Evaluation (`run_reasoning_arm`):
     - Arms: `direct_no_cot`, `explicit_cot`, `stepjepa_no_jepa`, `stepjepa_mse_sigreg`,
       `stepjepa_logcosh_sigreg`, `stepjepa_logcosh_sigreg_sadl`,
       `strat_pure_cot`, `strat_alt_cot`
     - Real KV-cached autoregressive greedy CoT decoding (zero teacher forcing at test time)
     - Pure zero-explicit-token StepJEPA adaptive-halting rollout (`p_halt > 0.5`)
     - Leak-free frozen linear probe trained ONLY on ID hops (train pool) and evaluated
       hop-by-hop across OOD hops `1..9` (Task A) and `1..10` (Task B)
     - Latent collapse metrics (effective rank, per-dim std, dead-dim fraction)
     - Zero-shot W4A8 PTQ accuracy on both ID and OOD splits
     - Exact inference forward-pass count & MPS wall-clock latency
  2. WikiText-103 LM Training & Evaluation (`run_lm_arm`):
     - `3e_lm_mps_baseline` (`layer_mode="standard"`, bit-identical init to Gate 3A `3a_baseline`)
     - `3e_lm_strat_alt` (`layer_mode="strat_alt"`, exact iso-param, -25% KV cache)
     - Full 282,624-token `val.bin` FP32 + W4A8 + RS1-CQ4 + E8-4bit PTQ + B=1 & B=32 decode latency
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
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import (
    eval_val_full,
    evaluate_all_ptq,
    get_peak_vram_mib,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3e import (
    Phase3EConfig,
    Phase3ELM,
    benchmark_kv_decode_3e,
    compute_exact_macs_3e,
    compute_latent_collapse_metrics,
    init_model_3e_name_seeded,
    make_ema_copy,
    update_ema,
)
from math_for_llms.phase3.tasks_3e import (
    EOT_ID,
    EOS_ID,
    MODULUS,
    N_ENT,
    PAD_ID,
    STEP_LEN,
    VOCAB_SIZE,
    ReasoningSample,
    build_eval_dataset,
    collate_cot,
    collate_direct,
    collate_stepjepa,
    get_step_range,
    sample_train_batch,
)


def cosine_lr_mult(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def trapezoid_lr_mult(step: int, warmup: int, decay_start: int, total: int, min_ratio: float = 0.15) -> float:
    """Warmup -> flat plateau -> cosine decay (keeps healthy LR during pure-rollout Stage 2!)."""
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    if step < decay_start:
        return 1.0
    prog = float(step - decay_start) / float(max(1, total - decay_start))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def make_hybrid_muon_3e(model: Phase3ELM, lr: float, lr_muon: float, wd: float) -> HybridMuon:
    muon_p, adamw_p = [], []
    adamw_substrings = ("tok_emb", "latent_", "jepa_pred_", "halt_head")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 16 and not any(s in n for s in adamw_substrings):
            muon_p.append(p)
        else:
            adamw_p.append(p)
    return HybridMuon(
        muon_params=muon_p,
        adamw_params=adamw_p,
        lr_muon=lr_muon,
        lr_adamw=lr,
        weight_decay=wd,
        mode="muon",
    )


def build_reasoning_config(
    arm: str,
    latent_slots: int = 4,
    dim: int = 256,
    layers: int = 6,
    heads: int = 4,
    kv_heads: int = 2,
    mlp_hidden: int = 1152,
    jepa_weight: float = 1.0,
    sigreg_weight: float = 0.1,
    sadl_weight: float = 0.05,
    teacher_aux_weight: float = 0.5,
    halt_weight: float = 0.5,
) -> Phase3EConfig:
    base = dict(
        vocab_size=VOCAB_SIZE,
        seq_len=256,
        dim=dim,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=dim // heads,
        mlp_hidden=mlp_hidden,
        max_rope_len=384,
    )
    if arm in ("direct_no_cot", "explicit_cot"):
        return Phase3EConfig(**base, layer_mode="standard", use_stepjepa=False)
    if arm == "strat_pure_cot":
        return Phase3EConfig(**base, layer_mode="strat_pure", use_stepjepa=False)
    if arm == "strat_alt_cot":
        return Phase3EConfig(**base, layer_mode="strat_alt", use_stepjepa=False)
    if arm == "stepjepa_no_jepa":
        return Phase3EConfig(
            **base,
            layer_mode="standard",
            use_stepjepa=True,
            latent_slots=latent_slots,
            jepa_loss_type="none",
            jepa_weight=0.0,
            sigreg_weight=0.0,
            sadl_weight=0.0,
            teacher_aux_weight=teacher_aux_weight,
            halt_weight=halt_weight,
        )
    if arm == "stepjepa_mse_sigreg":
        return Phase3EConfig(
            **base,
            layer_mode="standard",
            use_stepjepa=True,
            latent_slots=latent_slots,
            jepa_loss_type="mse",
            jepa_weight=jepa_weight,
            sigreg_weight=sigreg_weight,
            sadl_weight=0.0,
            teacher_aux_weight=teacher_aux_weight,
            halt_weight=halt_weight,
        )
    if arm == "stepjepa_logcosh_sigreg":
        return Phase3EConfig(
            **base,
            layer_mode="standard",
            use_stepjepa=True,
            latent_slots=latent_slots,
            jepa_loss_type="logcosh",
            jepa_weight=jepa_weight,
            sigreg_weight=sigreg_weight,
            sadl_weight=0.0,
            teacher_aux_weight=teacher_aux_weight,
            halt_weight=halt_weight,
        )
    if arm == "stepjepa_logcosh_sigreg_sadl":
        return Phase3EConfig(
            **base,
            layer_mode="standard",
            use_stepjepa=True,
            latent_slots=latent_slots,
            jepa_loss_type="logcosh",
            jepa_weight=jepa_weight,
            sigreg_weight=sigreg_weight,
            sadl_weight=sadl_weight,
            teacher_aux_weight=teacher_aux_weight,
            halt_weight=halt_weight,
        )
    raise ValueError(f"Unknown reasoning arm: {arm}")


# ---------------------------------------------------------------------------
# Reasoning Evaluators: Direct, Autoregressive KV-Cached CoT, & StepJEPA
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_direct_dataset(
    model: Phase3ELM,
    samples: list[ReasoningSample],
    device: torch.device,
    batch_size: int = 128,
    quant_override: str = "none",
) -> dict[str, Any]:
    model.eval()
    correct_by_step: dict[int, list[int]] = {}
    sync_device(device)
    t0 = time.perf_counter()
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        batch = collate_direct(chunk, device)
        logits = model(batch["input_ids"], quant_override=quant_override)
        B_idx = torch.arange(len(chunk), device=device)
        preds = logits[B_idx, batch["ans_pos"]].argmax(dim=-1).cpu().tolist()
        for s, p in zip(chunk, preds):
            correct_by_step.setdefault(s.n_steps, []).append(int(p == s.answer_token))
    sync_device(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    all_c = [v for vals in correct_by_step.values() for v in vals]
    return {
        "accuracy": round(float(np.mean(all_c)), 4),
        "per_step_acc": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(correct_by_step.items())},
        "mean_forward_passes": 1.0,
        "ms_per_example": round(dt_ms / max(1, len(samples)), 3),
    }


@torch.no_grad()
def eval_cot_dataset(
    model: Phase3ELM,
    samples: list[ReasoningSample],
    device: torch.device,
    batch_size: int = 128,
    max_gen: int = 52,
    quant_override: str = "none",
) -> dict[str, Any]:
    """Exact greedy KV-cached autoregressive CoT decoding (ZERO teacher forcing!)."""
    model.eval()
    qctx = model.quant_ctx(quant_override)
    emb_w = model._get_emb_w(qctx)
    correct_by_step: dict[int, list[int]] = {}
    fwd_passes_all: list[int] = []
    eot_reached = 0

    sync_device(device)
    t0 = time.perf_counter()
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        B = len(chunk)
        P_max = max(len(s.prompt) for s in chunk)
        prompt_ids = torch.full((B, P_max), PAD_ID, dtype=torch.long)
        prompt_mask = torch.zeros((B, P_max), dtype=torch.bool)
        prompt_pos = torch.zeros((B, P_max), dtype=torch.long)
        for bi, s in enumerate(chunk):
            pl = len(s.prompt)
            pad_l = P_max - pl
            prompt_ids[bi, pad_l:] = torch.tensor(s.prompt, dtype=torch.long)
            prompt_mask[bi, pad_l:] = True
            prompt_pos[bi, pad_l:] = torch.arange(pl, dtype=torch.long)

        prompt_ids = prompt_ids.to(device)
        prompt_mask = prompt_mask.to(device)
        prompt_pos = prompt_pos.to(device)
        prompt_len_true = prompt_mask.long().sum(dim=1)

        # Prefill prompt (pass #1)
        p_embeds = F.embedding(prompt_ids, emb_w)
        p_mask = model._build_prefill_mask(prompt_mask)
        h_pref, kv_caches = model.forward_embeds_cached(p_embeds, qctx, prompt_pos, p_mask, None)
        next_tok = model._project_logits(h_pref[:, -1, :], emb_w, qctx).argmax(dim=-1)  # (B,)

        saw_eot = (next_tok == EOT_ID)
        done = torch.zeros(B, device=device, dtype=torch.bool)
        pred_ans = torch.full((B,), -1, device=device, dtype=torch.long)
        passes = torch.ones(B, device=device, dtype=torch.long)  # 1 for prefill

        for step in range(max_gen):
            if done.all():
                break
            passes = passes + (~done).long()
            cur_emb = F.embedding(next_tok.unsqueeze(1), emb_w)
            cur_pos = (prompt_len_true + step).unsqueeze(1)
            cur_mask = model._build_step_mask(prompt_mask, past_latent_len=step, chunk_len=1)
            h_cur, kv_caches = model.forward_embeds_cached(cur_emb, qctx, cur_pos, cur_mask, kv_caches)
            gen_tok = model._project_logits(h_cur[:, 0, :], emb_w, qctx).argmax(dim=-1)

            # Samples that just fed EOT now predict answer token!
            ans_now = saw_eot & (~done)
            if ans_now.any():
                pred_ans[ans_now] = gen_tok[ans_now]
                done[ans_now] = True

            saw_eot = saw_eot | (gen_tok == EOT_ID)
            next_tok = gen_tok

        eot_reached += int(done.sum().item())
        preds_cpu = pred_ans.cpu().tolist()
        passes_cpu = passes.cpu().tolist()
        for s, p, fp in zip(chunk, preds_cpu, passes_cpu):
            correct_by_step.setdefault(s.n_steps, []).append(int(p == s.answer_token))
            fwd_passes_all.append(int(fp))

    sync_device(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    all_c = [v for vals in correct_by_step.values() for v in vals]
    return {
        "accuracy": round(float(np.mean(all_c)), 4),
        "per_step_acc": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(correct_by_step.items())},
        "eot_completion_rate": round(eot_reached / max(1, len(samples)), 4),
        "mean_forward_passes": round(float(np.mean(fwd_passes_all)), 2),
        "ms_per_example": round(dt_ms / max(1, len(samples)), 3),
    }


@torch.no_grad()
def eval_stepjepa_dataset(
    model: Phase3ELM,
    samples: list[ReasoningSample],
    device: torch.device,
    batch_size: int = 128,
    max_steps: int = 12,
    quant_override: str = "none",
    collect_latents: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Pure zero-explicit-token StepJEPA evaluation with dynamic halting + latent collection."""
    model.eval()
    dyn_by_step: dict[int, list[int]] = {}
    orc_by_step: dict[int, list[int]] = {}
    halt_steps_all: list[int] = []
    halt_exact_all: list[int] = []
    fwd_passes_all: list[int] = []

    z_pool_list: list[torch.Tensor] = []
    z_pred_list: list[torch.Tensor] = []
    z_hop_list: list[int] = []
    z_tgt_list: list[int] = []
    z_aux_list: list[int] = []

    sync_device(device)
    t0 = time.perf_counter()
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        B = len(chunk)
        P_max = max(len(s.prompt) for s in chunk)
        prompt_ids = torch.full((B, P_max), PAD_ID, dtype=torch.long)
        prompt_mask = torch.zeros((B, P_max), dtype=torch.bool)
        prompt_pos = torch.zeros((B, P_max), dtype=torch.long)
        true_s = torch.zeros(B, dtype=torch.long)
        for bi, s in enumerate(chunk):
            pl = len(s.prompt)
            pad_l = P_max - pl
            prompt_ids[bi, pad_l:] = torch.tensor(s.prompt, dtype=torch.long)
            prompt_mask[bi, pad_l:] = True
            prompt_pos[bi, pad_l:] = torch.arange(pl, dtype=torch.long)
            true_s[bi] = s.n_steps

        out = model.forward_stepjepa_eval(
            prompt_ids.to(device),
            prompt_mask.to(device),
            prompt_pos.to(device),
            true_s.to(device),
            eot_id=EOT_ID,
            max_steps=max_steps,
            quant_override=quant_override,
        )
        for bi, s in enumerate(chunk):
            dp = int(out["dyn_pred"][bi].item())
            op = int(out["oracle_pred"][bi].item())
            hs = int(out["halt_step"][bi].item())
            fp = int(out["forward_passes"][bi].item())
            dyn_by_step.setdefault(s.n_steps, []).append(int(dp == s.answer_token))
            orc_by_step.setdefault(s.n_steps, []).append(int(op == s.answer_token))
            halt_steps_all.append(hs)
            halt_exact_all.append(int(hs == (s.n_steps + 1)))
            fwd_passes_all.append(fp)

            if collect_latents:
                for k in range(s.n_steps):
                    z_pool_list.append(out["z_pooled_steps"][bi, k])
                    z_pred_list.append(out["z_pred_steps"][bi, k])
                    z_hop_list.append(k + 1)
                    z_tgt_list.append(s.probe_targets[k])
                    z_aux_list.append(s.probe_targets_aux[k])

    sync_device(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    all_dyn = [v for vals in dyn_by_step.values() for v in vals]
    all_orc = [v for vals in orc_by_step.values() for v in vals]

    metrics = {
        "accuracy": round(float(np.mean(all_dyn)), 4),
        "oracle_step_accuracy": round(float(np.mean(all_orc)), 4),
        "per_step_acc": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(dyn_by_step.items())},
        "per_step_oracle_acc": {str(k): round(float(np.mean(v)), 4) for k, v in sorted(orc_by_step.items())},
        "mean_halt_step": round(float(np.mean(halt_steps_all)), 2),
        "true_mean_readout_step": round(float(np.mean([s.n_steps + 1 for s in samples])), 2),
        "halt_exact_rate": round(float(np.mean(halt_exact_all)), 4),
        "mean_forward_passes": round(float(np.mean(fwd_passes_all)), 2),
        "ms_per_example": round(dt_ms / max(1, len(samples)), 3),
    }

    lat_bundle = None
    if collect_latents:
        z_pool = torch.stack(z_pool_list, dim=0)
        z_pred = torch.stack(z_pred_list, dim=0)
        metrics["collapse_z_pooled"] = compute_latent_collapse_metrics(z_pool)
        metrics["collapse_z_pred"] = compute_latent_collapse_metrics(z_pred)
        lat_bundle = {
            "z_pool": z_pool,
            "z_pred": z_pred,
            "hop": np.asarray(z_hop_list, dtype=np.int64),
            "tgt": np.asarray(z_tgt_list, dtype=np.int64),
            "aux": np.asarray(z_aux_list, dtype=np.int64),
        }
    return metrics, lat_bundle


def fit_and_eval_frozen_probe(
    task: str,
    train_lat: dict[str, Any],
    id_lat: dict[str, Any],
    ood_lat: dict[str, Any],
    feat_key: str = "z_pool",
    seed: int = 42,
) -> dict[str, Any]:
    """Leak-free frozen linear probe trained ONLY on ID hops (train pool), tested on ID & OOD hops!

    Uses standardized frozen features + L2-regularized linear classifier (AdamW, 350 steps on CPU/MPS).
    """
    torch.manual_seed(seed + 9001)
    X_tr = train_lat[feat_key].float()
    X_id = id_lat[feat_key].float()
    X_oo = ood_lat[feat_key].float()
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
    X_tr = (X_tr - mu) / sd
    X_id = (X_id - mu) / sd
    X_oo = (X_oo - mu) / sd

    def train_linear(y_tr_np: np.ndarray, n_classes: int) -> nn.Linear:
        clf = nn.Linear(X_tr.shape[1], n_classes)
        opt = torch.optim.AdamW(clf.parameters(), lr=3e-2, weight_decay=1e-2)
        y_t = torch.from_numpy(y_tr_np).long()
        N = X_tr.shape[0]
        bs = min(512, N)
        g = torch.Generator().manual_seed(seed + 9002)
        for _ in range(300):
            idx = torch.randint(0, N, (bs,), generator=g)
            opt.zero_grad()
            loss = F.cross_entropy(clf(X_tr[idx]), y_t[idx])
            loss.backward()
            opt.step()
        clf.eval()
        return clf

    if task == "modarith":
        clf = train_linear(train_lat["tgt"], MODULUS)
        with torch.no_grad():
            p_id = clf(X_id).argmax(dim=-1).numpy()
            p_oo = clf(X_oo).argmax(dim=-1).numpy()
        id_ok = (p_id == id_lat["tgt"])
        oo_ok = (p_oo == ood_lat["tgt"])
        hop_acc_ood = {}
        for h in sorted(set(ood_lat["hop"].tolist())):
            m = (ood_lat["hop"] == h)
            hop_acc_ood[str(h)] = round(float(oo_ok[m].mean()), 4)
        early_m = ood_lat["hop"] <= 3
        late_m = ood_lat["hop"] >= 8
        return {
            "n_classes": MODULUS,
            "chance": round(1.0 / MODULUS, 4),
            "id_overall_acc": round(float(id_ok.mean()), 4),
            "ood_overall_acc": round(float(oo_ok.mean()), 4),
            "ood_early_hops_1_3": round(float(oo_ok[early_m].mean()), 4),
            "ood_late_hops_8_10": round(float(oo_ok[late_m].mean()), 4),
            "ood_per_hop_acc": hop_acc_ood,
        }

    # Task A (prontoqa): 64-way exact active-node linear probe across hops k=1..9!
    clf_ent = train_linear(train_lat["tgt"], N_ENT)
    with torch.no_grad():
        id_ok = (clf_ent(X_id).argmax(dim=-1).numpy() == id_lat["tgt"])
        oo_ok = (clf_ent(X_oo).argmax(dim=-1).numpy() == ood_lat["tgt"])
    hop_acc_ood = {}
    for h in sorted(set(ood_lat["hop"].tolist())):
        m = (ood_lat["hop"] == h)
        hop_acc_ood[str(h)] = round(float(oo_ok[m].mean()), 4)
    early_m = ood_lat["hop"] <= 3
    late_m = ood_lat["hop"] >= 7
    return {
        "n_classes": N_ENT,
        "chance": round(1.0 / N_ENT, 4),
        "id_overall_acc": round(float(id_ok.mean()), 4),
        "ood_overall_acc": round(float(oo_ok.mean()), 4),
        "ood_early_hops_1_3": round(float(oo_ok[early_m].mean()), 4),
        "ood_late_hops_7_9": round(float(oo_ok[late_m].mean()), 4),
        "ood_per_hop_acc": hop_acc_ood,
    }


# ---------------------------------------------------------------------------
# Reasoning Training Runner
# ---------------------------------------------------------------------------

def run_reasoning_arm(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.run_name}.json"
    if out_file.exists() and not args.overwrite:
        print(f"[Skip existing] {args.run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    cfg = build_reasoning_config(
        arm=args.arm,
        latent_slots=args.latent_slots,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        mlp_hidden=args.mlp_hidden,
        jepa_weight=args.jepa_weight,
        sigreg_weight=args.sigreg_weight,
        sadl_weight=args.sadl_weight,
        teacher_aux_weight=args.teacher_aux_weight,
        halt_weight=args.halt_weight,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = Phase3ELM(cfg).to(device)
    init_model_3e_name_seeded(model, args.seed)

    teacher_model = None
    if cfg.use_stepjepa:
        if args.init_from_ckpt:
            ck = torch.load(str(args.init_from_ckpt), map_location=device, weights_only=True)
            model.load_state_dict(ck["state_dict"], strict=False)
            with torch.no_grad():
                emb_rms = float(model.tok_emb.weight.float().pow(2).mean().sqrt().item())
                model.latent_in_scale.fill_(emb_rms)
        if cfg.jepa_loss_type != "none":
            teacher_model = make_ema_copy(model).to(device)

    # AdamW cleanly snaps algorithmic induction & mod-97 grokking on V=256 reasoning tasks
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    data_rng = np.random.default_rng(args.seed + (200 if cfg.use_stepjepa else 100))
    warmup = max(40, int(0.06 * args.steps))

    val_id = build_eval_dataset(args.task, "val_id", n_per_step=args.eval_per_step, seed=20260)
    test_ood = build_eval_dataset(args.task, "test_ood", n_per_step=args.eval_per_step, seed=20260)
    probe_tr = build_eval_dataset(args.task, "train", n_per_step=args.eval_per_step, seed=30360) if cfg.use_stepjepa else []

    n_params = model.param_count()
    macs = compute_exact_macs_3e(cfg)
    print(
        f"\n[Run 3E Reasoning: {args.run_name}] task={args.task} arm={args.arm} seed={args.seed} "
        f"| params={n_params/1e6:.3f}M | K={cfg.latent_slots} | steps={args.steps} B={args.batch_size}"
        + (f" | init_ckpt={Path(args.init_from_ckpt).name}" if args.init_from_ckpt else ""),
        flush=True,
    )

    sync_device(device)
    t_start = time.perf_counter()
    history = []
    acc_loss = 0.0
    acc_jepa = 0.0
    acc_sig = 0.0
    acc_cnt = 0
    model.train()

    for step in range(1, args.steps + 1):
        if cfg.use_stepjepa:
            mult = trapezoid_lr_mult(step - 1, warmup=40, decay_start=int(0.78 * args.steps), total=args.steps, min_ratio=0.15)
        else:
            mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        samples = sample_train_batch(args.task, args.batch_size, data_rng)
        opt.zero_grad(set_to_none=True)

        if args.arm == "direct_no_cot":
            batch = collate_direct(samples, device)
            logits = model(batch["input_ids"])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch["targets"].reshape(-1), ignore_index=-100)
            loss.backward()
            acc_loss += float(loss.item())
        elif args.arm in ("explicit_cot", "strat_pure_cot", "strat_alt_cot"):
            batch = collate_cot(samples, device)
            logits = model(batch["input_ids"])
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), batch["targets"].reshape(-1), ignore_index=-100)
            loss.backward()
            acc_loss += float(loss.item())
        else:
            # Progressive Forward Coconut + StepJEPA curriculum: 1->2->3->4->ALL (pure S+1 rollout + halt!)
            stage_len = max(100, args.steps // 8)  # 150 steps per stage for 1200-step Stage 2
            if step <= stage_len:
                n_lat = 1
            elif step <= 2 * stage_len:
                n_lat = 2
            elif step <= 3 * stage_len:
                n_lat = 3
            elif step <= 4 * stage_len:
                n_lat = 4
            else:
                n_lat = 12
            train_halt = step > 4 * stage_len
            batch = collate_stepjepa(samples, device)
            out_l = model.forward_stepjepa_train(
                batch,
                teacher_model,
                n_latent_steps=n_lat,
                train_halt=train_halt,
                samples=samples,
                eot_id=EOT_ID,
                eos_id=EOS_ID,
                step_len=STEP_LEN,
            )
            out_l["loss"].backward()
            acc_loss += float(out_l["loss_ans"].item())
            acc_jepa += float(out_l["loss_jepa"].item())
            acc_sig += float(out_l["loss_sigreg"].item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc_cnt += 1

        if step % args.eval_every == 0 or step == args.steps:
            dt = time.perf_counter() - t_start
            # Quick midpoint eval on subset (full eval happens right after loop)
            sub_id = val_id[:240]
            sub_oo = test_ood[:240]
            if args.arm == "direct_no_cot":
                e_id = eval_direct_dataset(model, sub_id, device)["accuracy"]
                e_oo = eval_direct_dataset(model, sub_oo, device)["accuracy"]
            elif args.arm in ("explicit_cot", "strat_pure_cot", "strat_alt_cot"):
                e_id = eval_cot_dataset(model, sub_id, device)["accuracy"]
                e_oo = eval_cot_dataset(model, sub_oo, device)["accuracy"]
            else:
                e_id = eval_stepjepa_dataset(model, sub_id, device)[0]["accuracy"]
                e_oo = eval_stepjepa_dataset(model, sub_oo, device)[0]["accuracy"]
            model.train()
            rec = {
                "step": step,
                "loss": round(acc_loss / max(1, acc_cnt), 4),
                "jepa": round(acc_jepa / max(1, acc_cnt), 4),
                "sigreg": round(acc_sig / max(1, acc_cnt), 4),
                "sub_id_acc": e_id,
                "sub_ood_acc": e_oo,
                "sec": round(dt, 1),
            }
            history.append(rec)
            print(
                f"  step {step:4d}/{args.steps} | loss={rec['loss']:.4f} jepa={rec['jepa']:.4f} "
                f"| sub_ID={e_id*100:5.1f}% sub_OOD={e_oo*100:5.1f}% ({dt:.1f}s)",
                flush=True,
            )
            acc_loss = acc_jepa = acc_sig = 0.0
            acc_cnt = 0

    sync_device(device)
    train_sec = time.perf_counter() - t_start
    peak_mem = get_peak_vram_mib(device)

    # Full Evaluation: FP32 + zero-shot W4A8 PTQ + Frozen Linear Probe (for StepJEPA)
    probe_res: dict[str, Any] = {}
    if args.arm == "direct_no_cot":
        ev_id = eval_direct_dataset(model, val_id, device, quant_override="none")
        ev_oo = eval_direct_dataset(model, test_ood, device, quant_override="none")
        w4_id = eval_direct_dataset(model, val_id, device, quant_override="w4a8")
        w4_oo = eval_direct_dataset(model, test_ood, device, quant_override="w4a8")
    elif args.arm in ("explicit_cot", "strat_pure_cot", "strat_alt_cot"):
        ev_id = eval_cot_dataset(model, val_id, device, quant_override="none")
        ev_oo = eval_cot_dataset(model, test_ood, device, quant_override="none")
        w4_id = eval_cot_dataset(model, val_id, device, quant_override="w4a8")
        w4_oo = eval_cot_dataset(model, test_ood, device, quant_override="w4a8")
    else:
        ev_id, lat_id = eval_stepjepa_dataset(model, val_id, device, quant_override="none", collect_latents=True)
        ev_oo, lat_oo = eval_stepjepa_dataset(model, test_ood, device, quant_override="none", collect_latents=True)
        _, lat_tr = eval_stepjepa_dataset(model, probe_tr, device, quant_override="none", collect_latents=True)
        w4_id, _ = eval_stepjepa_dataset(model, val_id, device, quant_override="w4a8", collect_latents=False)
        w4_oo, _ = eval_stepjepa_dataset(model, test_ood, device, quant_override="w4a8", collect_latents=False)
        assert lat_tr is not None and lat_id is not None and lat_oo is not None
        probe_res = {
            "z_pool": fit_and_eval_frozen_probe(args.task, lat_tr, lat_id, lat_oo, feat_key="z_pool", seed=args.seed),
            "z_pred": fit_and_eval_frozen_probe(args.task, lat_tr, lat_id, lat_oo, feat_key="z_pred", seed=args.seed),
        }

    # Optional temporary checkpoint save (caller deletes after audit to keep disk <1.5 GB)
    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    res = {
        "mode": "reasoning",
        "run_name": args.run_name,
        "task": args.task,
        "arm": args.arm,
        "seed": args.seed,
        "config": asdict(cfg),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "non_emb_params": model.non_emb_param_count(),
        "macs_per_tok": macs,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "train_sec": round(train_sec, 1),
        "peak_mem_mib": peak_mem,
        "val_id_fp32": ev_id,
        "test_ood_fp32": ev_oo,
        "val_id_w4a8": w4_id,
        "test_ood_w4a8": w4_oo,
        "frozen_probe": probe_res,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")

    probe_s = ""
    if probe_res:
        probe_s = f" | probe_OOD={probe_res['z_pool']['ood_overall_acc']*100:5.1f}% | erank={ev_oo['collapse_z_pooled']['effective_rank']:.1f}"
    print(
        f"  [DONE {args.run_name}] ID={ev_id['accuracy']*100:5.1f}% OOD={ev_oo['accuracy']*100:5.1f}% "
        f"| W4A8_OOD={w4_oo['accuracy']*100:5.1f}% | passes={ev_oo['mean_forward_passes']:.1f} "
        f"| {ev_oo['ms_per_example']:.2f}ms/ex{probe_s} | tr={train_sec:.1f}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# WikiText-103 LM Runner (Exact Gate 3A/3D Protocol for 3E.2b)
# ---------------------------------------------------------------------------

def get_lm_batch(arr: np.ndarray, max_len: int, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    max_start = max_len - seq_len - 1
    ix = rng.integers(0, max_start, size=(batch_size,))
    x = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
    y = np.stack([arr[i + 1 : i + 1 + seq_len] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def run_lm_arm(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.run_name}.json"
    if out_file.exists() and not args.overwrite:
        print(f"[Skip existing] {args.run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(args.data_dir)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)

    layer_mode = "standard" if args.arm == "lm_mps_baseline" else "strat_alt"
    cfg = Phase3EConfig(
        vocab_size=8192,
        seq_len=256,
        dim=384,
        layers=6,
        heads=6,
        kv_heads=2,
        head_dim=64,
        mlp_hidden=1024,
        layer_mode=layer_mode,
        use_stepjepa=False,
        max_rope_len=256,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = Phase3ELM(cfg).to(device)
    init_model_3e_name_seeded(model, args.seed)

    opt = make_hybrid_muon_3e(model, lr=args.lr, lr_muon=args.lr_muon, wd=args.wd)
    base_lrs = [g["lr"] for g in opt.param_groups]
    data_rng = np.random.default_rng(args.seed + 100)
    warmup = max(50, int(0.05 * args.steps))
    total_toks = args.steps * args.batch_size * args.grad_accum * cfg.seq_len
    n_params = model.param_count()
    macs = compute_exact_macs_3e(cfg)

    print(
        f"\n[Run 3E LM: {args.run_name}] mode={layer_mode} seed={args.seed} | params={n_params/1e6:.4f}M "
        f"| kv={int(macs['kv_bytes_per_tok_fp16'])}B/tok | steps={args.steps} ({total_toks/1e6:.2f}M tok)",
        flush=True,
    )

    sync_device(device)
    t_start = time.perf_counter()
    running_loss = 0.0
    history = []
    model.train()

    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, y = get_lm_batch(train_arr, len(train_arr), args.batch_size, cfg.seq_len, data_rng, device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1)) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            mb = 0 if step == args.steps else 24
            ev = eval_val_full(model, val_arr, token_bytes, cfg.seq_len, args.batch_size, device, max_batches=mb)
            dt = time.perf_counter() - t_start
            toks = step * args.batch_size * args.grad_accum * cfg.seq_len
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
                f"  step {step:4d}/{args.steps} | tok={toks/1e6:5.2f}M | tr={avg_tr:.4f} "
                f"| val_ppl={ev['val_ppl']:6.3f} (bpb={ev['val_bpb']:.5f}) | {tps:,.0f} tok/s ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    total_sec = time.perf_counter() - t_start
    peak_mem = get_peak_vram_mib(device)

    # Full 282,624-tok FP32 + W4A8 + RS1-CQ4 + E8-4bit PTQ
    ptq = evaluate_all_ptq(
        model, val_arr, token_bytes, seq_len=cfg.seq_len, batch_size=args.batch_size,
        device=device, modes=("none", "w4a8", "rs1_cq4", "e8_4bit"),
    )

    # Decode latency on MPS (B=1 & B=32) and CPU (B=1)
    dec_mps_b1 = benchmark_kv_decode_3e(model, device, batch_size=1, seq_len=64, repeats=3)
    dec_mps_b32 = benchmark_kv_decode_3e(model, device, batch_size=32, seq_len=32, repeats=3)
    model_cpu = model.to("cpu").eval()
    dec_cpu_b1 = benchmark_kv_decode_3e(model_cpu, torch.device("cpu"), batch_size=1, seq_len=64, repeats=3)

    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model_cpu.state_dict()}, str(ckpt_path))

    res = {
        "mode": "lm",
        "run_name": args.run_name,
        "arm": args.arm,
        "layer_mode": layer_mode,
        "seed": args.seed,
        "config": asdict(cfg),
        "params": n_params,
        "params_m": round(n_params / 1e6, 4),
        "active_params_m": round(n_params / 1e6, 4),
        "non_emb_params": model_cpu.non_emb_param_count(),
        "macs_per_tok": macs,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "total_tokens": total_toks,
        "train_sec": round(total_sec, 1),
        "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
        "peak_mem_mib": peak_mem,
        "val_loss": ptq["none"]["val_loss"],
        "val_ppl": ptq["none"]["val_ppl"],
        "val_bpb": ptq["none"]["val_bpb"],
        "val_tokens": ptq["none"]["val_tokens"],
        "val_bytes": ptq["none"]["val_bytes"],
        "ptq": ptq,
        "decode_bench": {
            "mps_b1": dec_mps_b1,
            "mps_b32": dec_mps_b32,
            "cpu_b1": dec_cpu_b1,
        },
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [DONE {args.run_name}] FP32={ptq['none']['val_ppl']:.3f} (bpb={ptq['none']['val_bpb']:.5f}) "
        f"| W4A8={ptq['w4a8']['val_ppl']:.3f} | RS1={ptq['rs1_cq4']['val_ppl']:.3f} | E8={ptq['e8_4bit']['val_ppl']:.3f} "
        f"| dec_B1={dec_mps_b1['ms_per_step']:.2f}ms dec_B32={dec_mps_b32['tok_per_s']:.0f}tok/s CPU={dec_cpu_b1['ms_per_step']:.2f}ms",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, required=True, choices=["reasoning", "lm"])
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arm", type=str, required=True)
    p.add_argument("--task", type=str, default="modarith", choices=["prontoqa", "modarith"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=1152)
    p.add_argument("--latent-slots", type=int, default=4)
    p.add_argument("--jepa-weight", type=float, default=1.0)
    p.add_argument("--sigreg-weight", type=float, default=0.1)
    p.add_argument("--sadl-weight", type=float, default=0.05)
    p.add_argument("--teacher-aux-weight", type=float, default=0.5)
    p.add_argument("--halt-weight", type=float, default=0.5)
    p.add_argument("--eval-per-step", type=int, default=300)
    p.add_argument("--init-from-ckpt", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.mode == "reasoning":
        run_reasoning_arm(args)
    else:
        run_lm_arm(args)


if __name__ == "__main__":
    main()
