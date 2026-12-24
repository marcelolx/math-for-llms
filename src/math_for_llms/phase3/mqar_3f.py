"""Experiment 3F.2 — Fixed True Associative Recall (`MQAR Q=4/16` + Mandatory `key_deranged_acc` Control).

Directly closes Gate 3C `REVIEW_3C.md` H1 (where querying all K=16 pairs with teacher-forced answers
allowed a 1-hop key-blind value-multiset elimination shortcut capped at 22.88%):
  - Stores K = 16 distinct [key_i, val_i] pairs (distinct keys & distinct values from disjoint ranges
    `129..192` and `321..384`, filler `0`).
  - Query suffix NEVER reveals previous query answers in `x` (input positions after each query key
    hold `0`, eliminating any process-of-elimination shortcut!).
  - Held-out evaluation strictly queries ONLY Q = 4 randomly chosen keys out of K = 16 stored pairs
    in the final 30% of the sequence (`T = 256 (ID), 512 (2x), 1024 (4x)`).
      * Vocabulary random chance = 1/64 = 1.56% (or 1/512 = 0.20% full vocab)
      * In-context 16-value key-blind chance = 6.25%
      * Mandatory `key_deranged_acc` control (cyclically shifting all K=16 prefix keys `keys[i] -> keys[(i+1)%K]`):
          - `key_deranged_acc_pct` (against original unbound target): must drop to ~0% (<= 7%)!
          - `key_deranged_new_acc_pct` (against newly bound target): tracks dynamic k->v binding!
  - Compares 3 arms x 3 seeds (42, 43, 44) at `d=192, 6L, heads=6, kv_heads=2, mlp_hidden=512`:
      1. `3f_mqar_base`     : 6L Full-RoPE GQA
      2. `3f_mqar_swa_nope` : 2:1 Local-SWA64-RoPE + Global-NoPE Gated Attn
      3. `3f_mqar_champion` : 2:1 SWA64-RoPE + Global-NoPE Gated + Engram + R=1 direct_ag
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_exact_accounting_3f,
)
from math_for_llms.phase3.train_3f import cosine_lr_mult

VOCAB_SIZE = 512
KEY_LO, N_KEYS = 129, 64       # 64 distinct keys [129..192]
VAL_LO, N_VALS = 321, 64       # 64 distinct values [321..384]


def generate_mqar_q4_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    n_queries: int,
    rng: np.random.Generator,
    return_deranged: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate zero-shortcut Zoology-style MQAR batch (`K` pairs in prefix, `Q` queries in final 30%,
    with query answers NEVER teacher-forced into `x` so elimination shortcuts are mathematically impossible!).
    """
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    x_der = np.zeros((batch_size, seq_len), dtype=np.int64) if return_deranged else None
    y = np.zeros((batch_size, seq_len), dtype=np.int64)
    y_new = np.zeros((batch_size, seq_len), dtype=np.int64) if return_deranged else None
    qmask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    key_pool = np.arange(KEY_LO, KEY_LO + N_KEYS, dtype=np.int64)
    val_pool = np.arange(VAL_LO, VAL_LO + N_VALS, dtype=np.int64)
    q_lo = max(2 * n_pairs, int(0.70 * seq_len))
    assert seq_len - 1 - q_lo >= n_queries, f"Not enough query slots at T={seq_len}, K={n_pairs}, Q={n_queries}"

    for b in range(batch_size):
        keys = rng.choice(key_pool, size=n_pairs, replace=False)
        vals = rng.choice(val_pool, size=n_pairs, replace=False)
        for i in range(n_pairs):
            x[b, 2 * i] = keys[i]
            x[b, 2 * i + 1] = vals[i]
            if x_der is not None:
                x_der[b, 2 * i] = keys[(i + 1) % n_pairs]
                x_der[b, 2 * i + 1] = vals[i]

        q_positions = np.sort(rng.choice(np.arange(q_lo, seq_len - 1), size=n_queries, replace=False))
        q_indices = rng.choice(n_pairs, size=n_queries, replace=False)
        for qpos, idx in zip(q_positions, q_indices):
            x[b, qpos] = keys[idx]
            y[b, qpos] = vals[idx]
            qmask[b, qpos] = True
            if x_der is not None and y_new is not None:
                x_der[b, qpos] = keys[idx]
                y_new[b, qpos] = vals[(idx - 1) % n_pairs]

    if return_deranged:
        assert x_der is not None and y_new is not None
        return x, y, qmask, x_der, y_new
    return x, y, qmask


class MQARWrapper3F(nn.Module):
    """Wraps `Phase3FLM` backbone with an untied linear readout head (standard Zoology MQAR setup
    preventing tied-embedding key collapse) and unit-RMS token embeddings for fast induction-head formation.
    """

    def __init__(self, cfg: Phase3FConfig):
        super().__init__()
        self.backbone = Phase3FLM(cfg)
        self.cfg = cfg
        self.readout = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor, engram_enabled: bool = True) -> torch.Tensor:
        B, T = tokens.shape
        dev = tokens.device
        h = self.backbone.tok_emb(tokens)
        cos, sin = self.backbone._get_rope(T, dev)
        for l, blk in enumerate(self.backbone.blocks):
            key = str(l)
            if engram_enabled and key in self.backbone.engram_modules:
                h = self.backbone.engram_modules[key](h, tokens, None, return_gate=False)
            h = blk(h, cos, sin, None)
        return self.readout(self.backbone.final_norm(h))


def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"mqar:{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_mqar_name_seeded(model: MQARWrapper3F, seed: int) -> None:
    resid_scale = 1.0 / math.sqrt(2.0 * model.cfg.layers)
    for name, p in model.named_parameters():
        if name.endswith(".scale") or "direct_ag" in name or "conv_weight" in name or "gate_bias" in name or name.endswith(".g_proj.bias"):
            p.zero_()
        elif "out_scale" in name:
            p.zero_()
        elif "tok_emb.weight" in name:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 1.0, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            bound = math.sqrt(6.0 / float(p.shape[-2] + p.shape[-1]))
            w = torch.empty(p.shape, dtype=torch.float32).uniform_(-bound, bound, generator=g)
            if "o_proj" in name or "w_down" in name:
                w.mul_(resid_scale)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


@torch.no_grad()
def eval_mqar_q4_split(
    model: MQARWrapper3F,
    seq_len: int,
    n_pairs: int,
    n_queries: int,
    n_seqs: int,
    eval_bs: int,
    device: torch.device,
    eval_seed: int,
    engram_enabled: bool = True,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(eval_seed)
    tot_correct = 0
    tot_der_old = 0
    tot_der_new = 0
    tot_queries = 0
    tot_nll = 0.0

    for start in range(0, n_seqs, eval_bs):
        bs = min(eval_bs, n_seqs - start)
        x_np, y_np, m_np, x_der_np, y_new_np = generate_mqar_q4_batch(
            bs, seq_len, n_pairs, n_queries, rng, return_deranged=True
        )
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        m = torch.from_numpy(m_np).to(device)
        x_der = torch.from_numpy(x_der_np).to(device)
        y_new = torch.from_numpy(y_new_np).to(device)

        logits = model(x, engram_enabled=engram_enabled)
        q_logits = logits[m]
        q_targets = y[m]
        preds = q_logits.argmax(dim=-1)
        tot_correct += int((preds == q_targets).sum().item())
        tot_queries += int(q_targets.numel())
        tot_nll += float(F.cross_entropy(q_logits, q_targets, reduction="sum").item())

        logits_der = model(x_der, engram_enabled=engram_enabled)
        preds_der = logits_der[m].argmax(dim=-1)
        tot_der_old += int((preds_der == q_targets).sum().item())
        tot_der_new += int((preds_der == y_new[m]).sum().item())

    if was_training:
        model.train()

    acc = 100.0 * tot_correct / max(1, tot_queries)
    der_old = 100.0 * tot_der_old / max(1, tot_queries)
    der_new = 100.0 * tot_der_new / max(1, tot_queries)
    return {
        "seq_len": int(seq_len),
        "n_pairs": int(n_pairs),
        "n_queries": int(n_queries),
        "total_queries": int(tot_queries),
        "acc_pct": round(acc, 3),
        "key_deranged_acc_pct": round(der_old, 3),
        "key_deranged_new_acc_pct": round(der_new, 3),
        "binding_gap_pp": round(acc - der_old, 3),
        "query_nll": round(tot_nll / max(1, tot_queries), 4),
    }


def build_mqar_cfg(arm: str, args: argparse.Namespace) -> Phase3FConfig:
    if arm == "3f_mqar_base":
        return Phase3FConfig(
            vocab_size=VOCAB_SIZE, seq_len=args.seq_len, dim=args.dim, layers=args.layers,
            heads=args.heads, kv_heads=args.kv_heads, head_dim=args.dim // args.heads,
            mlp_hidden=args.mlp_hidden, arch="dense", attn_gate_mode="none",
            use_direct_ag=False, use_engram=False,
        )
    if arm == "3f_mqar_swa_nope":
        return Phase3FConfig(
            vocab_size=VOCAB_SIZE, seq_len=args.seq_len, dim=args.dim, layers=args.layers,
            heads=args.heads, kv_heads=args.kv_heads, head_dim=args.dim // args.heads,
            mlp_hidden=args.mlp_hidden, arch="hybrid_swa_nope", global_layers=(2, 5),
            swa_window=args.swa_window, attn_gate_mode="global",
            use_direct_ag=False, use_engram=False,
        )
    if arm == "3f_mqar_champion":
        return Phase3FConfig(
            vocab_size=VOCAB_SIZE, seq_len=args.seq_len, dim=args.dim, layers=args.layers,
            heads=args.heads, kv_heads=args.kv_heads, head_dim=args.dim // args.heads,
            mlp_hidden=args.mlp_hidden, arch="hybrid_swa_nope", global_layers=(2, 5),
            swa_window=args.swa_window, attn_gate_mode="global",
            use_direct_ag=True, use_engram=True, engram_layers=(1, 2),
            engram_orders=(2, 3), engram_heads=2, engram_num_rows=4096,
            engram_table_dim=16, engram_conv_kernel=4, engram_sparse=True,
        )
    raise ValueError(f"Unknown MQAR arm: {arm}")


def run_mqar_single(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.run_name}.json"
    if out_file.exists() and not args.overwrite:
        print(f"[Skip existing MQAR] {args.run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    cfg = build_mqar_cfg(args.arm, args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = MQARWrapper3F(cfg).to(device)
    init_mqar_name_seeded(model, args.seed)

    dense_p = [p for n, p in model.named_parameters() if ".tables." not in n]
    sparse_p = [p for n, p in model.named_parameters() if ".tables." in n]
    opt_dense = torch.optim.AdamW(dense_p, lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    opt_sparse = torch.optim.SparseAdam(sparse_p, lr=args.lr, betas=(0.9, 0.95)) if sparse_p else None
    train_rng = np.random.default_rng(args.seed + 60000)

    acct = compute_exact_accounting_3f(cfg)
    warmup = max(50, int(0.05 * args.steps))
    print(
        f"\n[MQAR Q=4/16: {args.run_name}] arm={args.arm} seed={args.seed} "
        f"| act={(model.backbone.active_param_count() + model.readout.weight.numel())/1e6:.3f}M "
        f"| steps={args.steps} bs={args.batch_size}",
        flush=True,
    )

    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    history = []
    running_loss = 0.0

    for step in range(1, args.steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, args.steps, min_ratio=0.1)
        for g in opt_dense.param_groups:
            g["lr"] = args.lr * mult
        if opt_sparse is not None:
            for g in opt_sparse.param_groups:
                g["lr"] = args.lr * mult

        # 300-step T=128 warmup then full T=256 (all zero-shortcut answer-masked K=16, Q=16!)
        t_tr = 128 if step <= 300 else args.seq_len
        opt_dense.zero_grad(set_to_none=True)
        if opt_sparse is not None:
            opt_sparse.zero_grad(set_to_none=True)

        x_np, y_np, m_np = generate_mqar_q4_batch(args.batch_size, t_tr, 16, 16, train_rng)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        m = torch.from_numpy(m_np).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits[m], y[m])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_dense.step()
        if opt_sparse is not None:
            opt_sparse.step()
        running_loss += float(loss.item())

        if step % args.eval_every == 0 or step == args.steps:
            ev256 = eval_mqar_q4_split(model, 256, 16, 4, 256, 64, device, eval_seed=920256)
            sync_device(device)
            dt = time.perf_counter() - t0
            avg_l = running_loss / max(1, (step - (history[-1]["step"] if history else 0)))
            running_loss = 0.0
            history.append({
                "step": step,
                "train_nll": round(avg_l, 4),
                "val256_acc": ev256["acc_pct"],
                "val256_deranged": ev256["key_deranged_acc_pct"],
                "sec": round(dt, 1),
            })
            print(
                f"  step {step:4d}/{args.steps} | tr_nll={avg_l:.4f} "
                f"| ID256={ev256['acc_pct']:6.2f}% (der_old={ev256['key_deranged_acc_pct']:5.2f}% der_new={ev256['key_deranged_new_acc_pct']:6.2f}%) ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    total_sec = time.perf_counter() - t0
    peak_vram = get_peak_vram_mib(device)

    # Full held-out evaluation strictly at K=16, Q=4 across T = 256 (ID), 512 (2x), 1024 (4x) (1,024 seqs = 4,096 queries!)
    eval_res = {}
    eval_engram_off = {}
    for seq_t, eval_seed, ebs in [(256, 930256, 64), (512, 930512, 32), (1024, 931024, 16)]:
        eval_res[str(seq_t)] = eval_mqar_q4_split(model, seq_t, 16, 4, 1024, ebs, device, eval_seed=eval_seed, engram_enabled=True)
        if cfg.use_engram:
            eval_engram_off[str(seq_t)] = eval_mqar_q4_split(model, seq_t, 16, 4, 1024, ebs, device, eval_seed=eval_seed, engram_enabled=False)

    ckpt_path = None
    if args.save_ckpt:
        ckpt_dir = out_dir / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{args.run_name}.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict()}, str(ckpt_path))

    res = {
        "run_name": args.run_name,
        "arm": args.arm,
        "seed": args.seed,
        "config": asdict(cfg),
        "active_params": model.backbone.active_param_count() + model.readout.weight.numel(),
        "total_params": sum(p.numel() for p in model.parameters()),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "train_sec": round(total_sec, 1),
        "peak_vram_mib": peak_vram,
        "accounting": acct,
        "eval": eval_res,
        "eval_engram_off": eval_engram_off,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "history": history,
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [DONE MQAR {args.run_name}] T256={eval_res['256']['acc_pct']:6.2f}% (der={eval_res['256']['key_deranged_acc_pct']:4.2f}%) "
        f"| T512={eval_res['512']['acc_pct']:6.2f}% (der={eval_res['512']['key_deranged_acc_pct']:4.2f}%) "
        f"| T1024={eval_res['1024']['acc_pct']:6.2f}% (der={eval_res['1024']['key_deranged_acc_pct']:4.2f}%)",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--arm", type=str, required=True, choices=["3f_mqar_base", "3f_mqar_swa_nope", "3f_mqar_champion"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-muon", type=float, default=0.025)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--mlp-hidden", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--swa-window", type=int, default=64)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    run_mqar_single(args)


if __name__ == "__main__":
    main()
