"""Master orchestrator & statistical summarizer for Phase 3 — Gate 3A."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from math_for_llms.phase3.eval_suite import paired_stats
from math_for_llms.phase3.models_3a import compute_exact_macs_per_token
from math_for_llms.phase3.train_3a import build_arm_config

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3a"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_3a.py"
RECIRC_SCRIPT = Path(__file__).resolve().parent / "recirculation.py"


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def launch_train(run_name: str, arm: str, seed: int, steps: int, out_dir: Path, extra: list[str] | None = None) -> None:
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--run-name", run_name,
        "--arm", arm,
        "--seed", str(seed),
        "--steps", str(steps),
        "--out-dir", str(out_dir),
        *(extra or []),
    ]
    run_cmd(cmd)


def summarize(out_dir: Path, seeds: list[int]) -> dict:
    def load_family(prefix: str) -> list[dict] | None:
        items = []
        for s in seeds:
            f = out_dir / f"{prefix}_s{s}.json"
            if not f.exists():
                return None
            items.append(json.loads(f.read_text(encoding="utf-8")))
        return items

    base = load_family("3a_baseline")
    families = [
        "3a_baseline",
        "3a_feedback_iso_flop",
        "3a_feedback_iso_step",
        "3a_feedback_norm_iso_flop",
        "3a_feedback_norm_iso_step",
        "3a_x0_resid",
        "3a_block_attnres",
        "3a_feedback_attnres_iso_flop",
        "3a_feedback_attnres_iso_step",
        "3a_base_4ep_3m",
        "3a_feedback_4ep_3m_iso_flop",
        "3a_feedback_4ep_3m_iso_step",
        "3a_tpp100_base",
        "3a_tpp100_fb_iso_flop",
        "3a_tpp100_fb_iso_step",
    ]

    summary = {}
    print("\n================ PHASE 3 GATE 3A SUMMARY ================", flush=True)
    for fam in families:
        items = load_family(fam)
        if not items:
            continue
        ppls = [x["val_ppl"] for x in items]
        bpbs = [x["val_bpb"] for x in items]
        w4 = [x["ptq"]["w4a8"]["val_ppl"] for x in items] if "w4a8" in items[0]["ptq"] else []
        rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items] if "rs1_cq4" in items[0]["ptq"] else []
        e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items] if "e8_4bit" in items[0]["ptq"] else []
        tps = [x["train_tok_s"] for x in items]
        vram = [x["peak_vram_mib"] for x in items]

        # Choose matched baseline family for paired t-test
        ref_items = base
        if fam.startswith("3a_feedback_4ep_3m"):
            ref_items = load_family("3a_base_4ep_3m")
        elif fam.startswith("3a_tpp100_fb"):
            ref_items = load_family("3a_tpp100_base")

        p_ppl = paired_stats(ppls, [x["val_ppl"] for x in ref_items]) if (ref_items and fam not in ("3a_baseline", "3a_base_4ep_3m", "3a_tpp100_base")) else None
        p_bpb = paired_stats(bpbs, [x["val_bpb"] for x in ref_items]) if (ref_items and fam not in ("3a_baseline", "3a_base_4ep_3m", "3a_tpp100_base")) else None

        entry = {
            "arm": items[0]["arm"],
            "params_m": items[0]["params_m"],
            "active_params_m": items[0]["active_params_m"],
            "steps": items[0]["steps"],
            "total_train_gmacs": items[0]["total_train_gmacs"],
            "val_ppl_mean": round(float(np.mean(ppls)), 3),
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 3),
            "val_bpb_mean": round(float(np.mean(bpbs)), 5),
            "val_bpb_std": round(float(np.std(bpbs, ddof=1)), 5),
            "w4a8_ppl_mean": round(float(np.mean(w4)), 3) if w4 else None,
            "rs1_cq4_ppl_mean": round(float(np.mean(rs1)), 3) if rs1 else None,
            "e8_4bit_ppl_mean": round(float(np.mean(e8)), 3) if e8 else None,
            "tok_s_mean": round(float(np.mean(tps)), 0),
            "peak_vram_max": round(float(max(vram)), 1),
            "paired_ppl_vs_ref": p_ppl,
            "paired_bpb_vs_ref": p_bpb,
        }
        summary[fam] = entry

        line = (
            f"{fam:30s} | {entry['params_m']:6.3f}M | st={entry['steps']:4d} | "
            f"PPL={entry['val_ppl_mean']:6.3f}+/-{entry['val_ppl_std']:.3f} | "
            f"BPB={entry['val_bpb_mean']:.5f}"
        )
        if w4:
            line += f" | W4A8={entry['w4a8_ppl_mean']:6.3f} RS1={entry['rs1_cq4_ppl_mean']:6.3f} E8={entry['e8_4bit_ppl_mean']:6.3f}"
        if p_ppl:
            line += f" | dPPL={p_ppl['delta_mean']:+.3f} (p={p_ppl['p_value']:.4f})"
        line += f" | {entry['tok_s_mean']:,.0f} tok/s | {entry['peak_vram_max']:.0f} MiB"
        print(line, flush=True)

    (out_dir / "summary_gate3a.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["baseline", "3a1", "3a2", "3a2_norm", "3a2_tpp", "3a2_tpp100", "3a3", "summarize"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "baseline":
        for seed in args.seeds:
            launch_train(f"3a_baseline_s{seed}", "baseline", seed, 1500, out_dir, extra=["--save-ckpt"])

    elif args.stage == "3a1":
        run_cmd([
            sys.executable, str(RECIRC_SCRIPT),
            "--ckpt-dir", str(out_dir / "ckpts"),
            "--out-dir", str(out_dir),
            "--seeds", *[str(s) for s in args.seeds],
        ])

    elif args.stage == "3a2":
        # Locked 12.59M iso-FLOP (1224 steps = 1.000x baseline MACs) and iso-step (1500 steps)
        for seed in args.seeds:
            launch_train(f"3a_feedback_iso_flop_s{seed}", "latent_feedback", seed, 1224, out_dir)
        for seed in args.seeds:
            launch_train(f"3a_feedback_iso_step_s{seed}", "latent_feedback", seed, 1500, out_dir)

    elif args.stage == "3a2_norm":
        # Scale-matched Latent Feedback (fixes 20x tied-embedding RMS mismatch + AdamW on fb_proj)
        for seed in args.seeds:
            launch_train(f"3a_feedback_norm_iso_flop_s{seed}", "latent_feedback", seed, 1224, out_dir, extra=["--fb-norm-match"])
        for seed in args.seeds:
            launch_train(f"3a_feedback_norm_iso_step_s{seed}", "latent_feedback", seed, 1500, out_dir, extra=["--fb-norm-match"])

    elif args.stage == "3a2_tpp":
        # 1) Data-constrained 4-epoch regime on locked 12.59M (U = 3,072,000 unique tok x 4 epochs = 12.29M tok)
        for seed in args.seeds:
            launch_train(f"3a_base_4ep_3m_s{seed}", "baseline", seed, 1500, out_dir, extra=["--unique-tokens", "3072000", "--skip-ptq"])
            launch_train(f"3a_feedback_4ep_3m_iso_flop_s{seed}", "latent_feedback", seed, 1224, out_dir, extra=["--fb-norm-match", "--unique-tokens", "3072000", "--skip-ptq", "--skip-seq-check"])
            launch_train(f"3a_feedback_4ep_3m_iso_step_s{seed}", "latent_feedback", seed, 1500, out_dir, extra=["--fb-norm-match", "--unique-tokens", "3072000", "--skip-ptq", "--skip-seq-check"])

        # 2) High-TPP U/N_ne = 100 crossover probe (dim=96, layers=2, heads=3, kv_heads=1, mlp_hidden=256)
        #    non_emb = 197,376 params -> U = 20,000,000 unique tok => U/N_ne = 101.3 TPP! 2 epochs = 40M tok (4883 steps @ batch=32x256)
        b_macs = compute_exact_macs_per_token(build_arm_config("baseline", dim=96, layers=2, heads=3, kv_heads=1, mlp_hidden=256))["train_macs_per_tok"]
        f_macs = compute_exact_macs_per_token(build_arm_config("latent_feedback", dim=96, layers=2, heads=3, kv_heads=1, mlp_hidden=256))["train_macs_per_tok"]
        tpp_base_steps = 4883
        tpp_iso_steps = int(round(tpp_base_steps / (f_macs / b_macs)))
        tiny_flags = [
            "--dim", "96", "--layers", "2", "--heads", "3", "--kv-heads", "1", "--mlp-hidden", "256",
            "--batch-size", "32", "--grad-accum", "1", "--eval-every", "1600",
            "--unique-tokens", "20000000", "--skip-ptq", "--skip-seq-check",
        ]
        for seed in args.seeds:
            launch_train(f"3a_tpp100_base_s{seed}", "baseline", seed, tpp_base_steps, out_dir, extra=tiny_flags)
            launch_train(f"3a_tpp100_fb_iso_flop_s{seed}", "latent_feedback", seed, tpp_iso_steps, out_dir, extra=["--fb-norm-match", *tiny_flags])
            launch_train(f"3a_tpp100_fb_iso_step_s{seed}", "latent_feedback", seed, tpp_base_steps, out_dir, extra=["--fb-norm-match", *tiny_flags])

    elif args.stage == "3a2_tpp100":
        # High-TPP U/N_ne = 101.4 crossover probe (dim=96, layers=2, heads=3, kv_heads=1, mlp_hidden=256)
        # non_emb = 197,216 params -> U = 20,000,000 unique tok => U/N_ne = 101.4 TPP! 2 epochs = 40M tok (4883 steps @ 8192 tok/step)
        b_macs = compute_exact_macs_per_token(build_arm_config("baseline", dim=96, layers=2, heads=3, kv_heads=1, mlp_hidden=256))["train_macs_per_tok"]
        f_macs = compute_exact_macs_per_token(build_arm_config("latent_feedback", dim=96, layers=2, heads=3, kv_heads=1, mlp_hidden=256, feedback_norm_match=True))["train_macs_per_tok"]
        tpp_base_steps = 4883
        tpp_iso_steps = int(round(tpp_base_steps / (f_macs / b_macs)))
        tiny_flags = [
            "--dim", "96", "--layers", "2", "--heads", "3", "--kv-heads", "1", "--mlp-hidden", "256",
            "--batch-size", "32", "--grad-accum", "1", "--eval-every", "1600",
            "--unique-tokens", "20000000", "--skip-ptq", "--skip-seq-check",
        ]
        for seed in args.seeds:
            launch_train(f"3a_tpp100_base_s{seed}", "baseline", seed, tpp_base_steps, out_dir, extra=tiny_flags)
            launch_train(f"3a_tpp100_fb_iso_flop_s{seed}", "latent_feedback", seed, tpp_iso_steps, out_dir, extra=["--fb-norm-match", *tiny_flags])
            launch_train(f"3a_tpp100_fb_iso_step_s{seed}", "latent_feedback", seed, tpp_base_steps, out_dir, extra=["--fb-norm-match", *tiny_flags])

    elif args.stage == "3a3":
        for seed in args.seeds:
            launch_train(f"3a_x0_resid_s{seed}", "x0_resid", seed, 1500, out_dir)
        for seed in args.seeds:
            launch_train(f"3a_block_attnres_s{seed}", "block_attnres", seed, 1500, out_dir)
        for seed in args.seeds:
            launch_train(f"3a_feedback_attnres_iso_flop_s{seed}", "feedback_attnres", seed, 1220, out_dir, extra=["--fb-norm-match"])
        for seed in args.seeds:
            launch_train(f"3a_feedback_attnres_iso_step_s{seed}", "feedback_attnres", seed, 1500, out_dir, extra=["--fb-norm-match"])

    summarize(out_dir, args.seeds)


if __name__ == "__main__":
    main()
