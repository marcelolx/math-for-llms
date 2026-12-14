"""Suite 3: Controlled Whistle PT-BR Continuation Trainer (Muon vs AdamW+EMA Control).

Runs a matched 2,800-step CQ W4A8 QAT continuation from `v5_soup` (0.35*v4 + 0.65*v5)
with matched data, schedule, EMA, and selection:
  - Dataset (`train_v4.jsonl`, 272,839 clips, `seed=1337`, `LengthBucketBatchSampler`)
  - Batch size 8 x grad_accum 4 (effective batch 32), `parakeet_cool` + SpecAugment
  - Cosine LR schedule (`max_steps=2800`, warmup 168, min_ratio 0.05)
  - CPU EMA (`decay=0.998` every 5 steps -> ~32.6% `v5_soup` weight remaining at step 2800)
  - Evaluation & selection (`val.jsonl`, `eval_every=700`)

Note: `--opt adamw` uses `betas=(0.9, 0.98)` at `lr=3.5e-5` (single untuned LR),
while HybridMuon's AdamW subgroup uses `betas=(0.9, 0.95)`.

Supports `--opt adamw` (continuation control) and `--opt muon` (HybridMuon), and logs
BOTH live (non-EMA) and EMA `val_loss` at every eval so EMA vs optimizer contributions
are completely disentangled!
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CACTUS_TELEMETRY", "0")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from math_for_llms.optimizers import HybridMuon

DEFAULT_WHISTLE_ROOT = Path(r"C:\Users\marce\projects\explorations\whistle-ptbr")
DEFAULT_RUNS_ROOT = Path(r"C:\Users\marce\projects\explorations\math-for-llms\runs")


def load_v5_soup_sd(whistle_root: Path) -> dict[str, torch.Tensor]:
    p4 = whistle_root / "runs" / "v4_parakeet" / "best_full.pt"
    p5 = whistle_root / "runs" / "v5_cooldown" / "last_full.pt"
    sd4 = torch.load(p4, map_location="cpu", weights_only=True)
    sd5 = torch.load(p5, map_location="cpu", weights_only=True)
    return {
        k: (0.35 * sd4[k].float() + 0.65 * sd5[k].float() if sd4[k].is_floating_point() else sd4[k].clone())
        for k in sd4
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, default="v6_adamw_ctrl")
    p.add_argument("--opt", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--whistle-root", type=str, default=str(DEFAULT_WHISTLE_ROOT))
    p.add_argument("--runs-root", type=str, default=str(DEFAULT_RUNS_ROOT))
    p.add_argument("--max-steps", type=int, default=2800)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-muon", type=float, default=1.2e-3)
    p.add_argument("--lr-adamw", type=float, default=3.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--eval-every", type=int, default=700)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    whistle_root = Path(args.whistle_root)
    sys.path.insert(0, str(whistle_root / "src"))
    from cactus.model import whistle_finetune as wf
    from whistle_ptbr.train_cuda import (
        LengthBucketBatchSampler,
        WhistleDataset,
        collate_whistle,
        evaluate_val,
    )
    from whistle_ptbr.whistle_torch import WhistleTorchLoRA

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    run_dir = Path(args.runs_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    base_params, base_cfg = wf.load_base(wf.DEFAULT_BASE)
    tokens_list = wf.read_tokens(str(whistle_root / "pt_tokens.txt"))
    pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens_list)
    languages = tuple(base_cfg.languages) + ("pt",)
    tokenizer = wf.WhistleTokenizer(pieces, languages)
    tuned_cfg = replace(base_cfg, text=tokenizer.text, languages=languages)
    init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tokenizer)

    train_ds = WhistleDataset(whistle_root / "data" / "train_v4.jsonl", tokenizer, tuned_cfg, default_lang="pt", augment_mode="parakeet_cool")
    val_ds = WhistleDataset(whistle_root / "data" / "val.jsonl", tokenizer, tuned_cfg, default_lang="pt", augment_mode="none")
    train_sampler = LengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_sampler = LengthBucketBatchSampler(val_ds.lengths, batch_size=args.batch_size, shuffle=False)
    collate = functools.partial(collate_whistle, pad_id=tuned_cfg.pad)

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=2, pin_memory=True, collate_fn=collate)

    model = WhistleTorchLoRA(
        base_params=base_params, base_cfg=base_cfg, tuned_cfg=tuned_cfg,
        lora_paths=[], lora_rank=16, lora_alpha=32.0,
        init_rows=init_rows, n_new_pieces=len(pieces),
        seed=args.seed, use_checkpoint=True, full_finetune=True,
    ).to(device)
    model.spec_augment = True

    soup_sd = load_v5_soup_sd(whistle_root)
    model.load_state_dict(soup_sd, strict=True)
    val0 = evaluate_val(model, val_loader, device, pad_id=tuned_cfg.pad, use_amp=False)
    print(f"[{args.tag} | opt={args.opt}] Step 0 v5_soup val_loss={val0:.4f}", flush=True)
    metrics_path.write_text(json.dumps({"step": 0, "val_loss_ema": val0, "val_loss_live": val0}) + "\n", encoding="utf-8")

    if args.opt == "adamw":
        decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
            lr=args.lr_adamw, betas=(0.9, 0.98), eps=1e-8,
        )
    else:
        muon_params, adamw_params = [], []
        for path, key in model._full_key_map.items():
            param = model.full_params[key]
            if path.endswith("/embedding") or "engram" in path:
                adamw_params.append(param)
            elif param.ndim in (2, 3) and min(param.shape[-2], param.shape[-1]) >= 16:
                muon_params.append(param)
            else:
                adamw_params.append(param)
        adamw_params.append(model.vocab_rows)
        optimizer = HybridMuon(
            muon_params=muon_params, adamw_params=adamw_params,
            lr_muon=args.lr_muon, lr_adamw=args.lr_adamw,
            weight_decay=args.weight_decay, mode="muon",
        )

    base_lrs = [g["lr"] for g in optimizer.param_groups]
    warmup = max(100, int(0.06 * args.max_steps))
    ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    best_val_ema = val0
    opt_step = 0
    micro = 0
    tr_loss_acc = 0.0
    t_start = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_iter = iter(train_loader)

    while opt_step < args.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_sampler.set_epoch(opt_step)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        wav, wlen, tokens, _ = batch
        wav, wlen, tokens = wav.to(device, non_blocking=True), wlen.to(device, non_blocking=True), tokens.to(device, non_blocking=True)
        logits = model(wav, wlen, tokens[:, :-1], quant=True)
        targets = tokens[:, 1:]
        mask = targets != tuned_cfg.pad
        mask[:, :1] = False
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        loss = (loss.reshape_as(targets) * mask.float()).sum() / torch.clamp(mask.float().sum(), min=1.0)
        (loss / args.grad_accum).backward()
        tr_loss_acc += float(loss.item())
        micro += 1

        if micro % args.grad_accum == 0:
            if opt_step < warmup:
                mult = float(opt_step + 1) / float(warmup)
            else:
                prog = float(opt_step - warmup) / float(max(1, args.max_steps - warmup))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * mult

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % 5 == 0:
                d = args.ema_decay
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_sd[k].mul_(d).add_(v.detach().cpu(), alpha=1.0 - d)

            if opt_step % 100 == 0:
                avg_l = tr_loss_acc / (100 * args.grad_accum)
                tr_loss_acc = 0.0
                el = time.time() - t_start
                print(
                    f"  [{args.tag}] step {opt_step:4d}/{args.max_steps} | tr={avg_l:.4f} "
                    f"| lr={optimizer.param_groups[0]['lr']:.2e} | {opt_step/el:.2f} step/s ({el/60:.1f}m)",
                    flush=True,
                )

            if opt_step % args.eval_every == 0 or opt_step == args.max_steps:
                v_live = evaluate_val(model, val_loader, device, pad_id=tuned_cfg.pad, use_amp=False)
                live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_sd, strict=True)
                v_ema = evaluate_val(model, val_loader, device, pad_id=tuned_cfg.pad, use_amp=False)
                v5_frac = args.ema_decay ** (opt_step // 5)
                print(
                    f"  [EVAL step {opt_step}] live={v_live:.4f} | ema={v_ema:.4f} (d={v_ema-val0:+.4f}, v5_wt={v5_frac*100:.1f}%)",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": opt_step, "val_loss_live": v_live, "val_loss_ema": v_ema, "v5_ema_weight": round(v5_frac, 4)}) + "\n")
                torch.save(ema_sd, run_dir / "last_ema.pt")
                torch.save(live_sd, run_dir / "last_live.pt")
                if v_ema < best_val_ema:
                    best_val_ema = v_ema
                    torch.save(ema_sd, run_dir / "best_loss_ema.pt")
                model.load_state_dict(live_sd, strict=True)
                model.train()

    # Export best EMA checkpoint to native .cact
    best_pt = run_dir / "best_loss_ema.pt" if (run_dir / "best_loss_ema.pt").exists() else (run_dir / "last_ema.pt")
    best_sd = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(best_sd, strict=True)
    out_cact = run_dir / f"whistle-ptbr-{args.tag}.cact"
    info = wf.build(model.export_full_params(), base_cfg, tokenizer, str(out_cact))
    sha = hashlib.sha256(out_cact.read_bytes()).hexdigest().upper()
    print(f"[Suite 3 Export] {out_cact} ({info['bytes']/(1024*1024):.2f} MiB, SHA256={sha[:16]}...)", flush=True)


if __name__ == "__main__":
    main()
