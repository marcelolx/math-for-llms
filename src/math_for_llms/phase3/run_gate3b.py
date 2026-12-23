"""Master orchestrator & Holm-Bonferroni statistical summarizer for Phase 3 — Gate 3B."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from math_for_llms.phase3.eval_suite import paired_stats

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3b"
GATE3A_DIR = ROOT / "results" / "phase3_gate3a"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_3b.py"


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def launch_train(
    run_name: str,
    arm: str,
    seed: int,
    steps: int,
    out_dir: Path,
    extra: list[str] | None = None,
) -> None:
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--run-name", run_name,
        "--arm", arm,
        "--seed", str(seed),
        "--steps", str(steps),
        "--out-dir", str(out_dir),
        "--save-ckpt",
        *(extra or []),
    ]
    run_cmd(cmd)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values for pre-registered comparisons."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        p_adj = min(1.0, p * (m - idx))
        running_max = max(running_max, p_adj)
        adj[name] = round(running_max, 5)
    return adj


def summarize(out_dir: Path, seeds: list[int]) -> dict:
    def load_family(prefix: str, folder: Path = out_dir) -> list[dict] | None:
        items = []
        for s in seeds:
            f = folder / f"{prefix}_s{s}.json"
            if not f.exists():
                return None
            items.append(json.loads(f.read_text(encoding="utf-8")))
        return items

    base_6l = load_family("3a_baseline", GATE3A_DIR)
    x0_6l = load_family("3a_x0_resid", GATE3A_DIR)

    families = [
        ("3a_baseline", GATE3A_DIR),
        ("3a_x0_resid", GATE3A_DIR),
        ("3b_emb_gain", out_dir),
        ("3b_dense_3L", out_dir),
        ("3b_dense_12L", out_dir),
        ("3b_loom_3Lx2", out_dir),
        ("3b_loom_3Lx2_adaln", out_dir),
        ("3b_loom_3Lx4", out_dir),
        ("3b_loom_3Lx4_adaln", out_dir),
        ("3b_loom_6Lx2", out_dir),
        ("3b_loom_6Lx2_adaln", out_dir),
        ("3b_infiloop_3Lx4", out_dir),
        ("3b_infiloop_pure_3Lx4", out_dir),
        ("3b_infiloop_pure_3Lx4_adaln", out_dir),
        ("3b_infiloop_3Lx6", out_dir),
        ("3b_loom_3Lx6", out_dir),
        ("3b_infiloop_6Lx2", out_dir),
    ]

    loaded: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    print("\n================ PHASE 3 GATE 3B SUMMARY ================", flush=True)
    for fam, folder in families:
        items = load_family(fam, folder)
        if not items:
            continue
        loaded[fam] = items
        ppls = [x["val_ppl"] for x in items]
        bpbs = [x["val_bpb"] for x in items]
        w4 = [x["ptq"]["w4a8"]["val_ppl"] for x in items] if "w4a8" in items[0]["ptq"] else []
        rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items] if "rs1_cq4" in items[0]["ptq"] else []
        e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items] if "e8_4bit" in items[0]["ptq"] else []
        tps = [x["train_tok_s"] for x in items]
        vram = [x["peak_vram_mib"] for x in items]
        macs = items[0]["macs_per_tok"]
        blk_m = macs["blocks_fwd_macs"] / 1e6
        tot_m = (macs.get("total_fwd_macs", macs.get("base_fwd_macs", 0.0))) / 1e6
        dec_gpu = [x["decode_lat_gpu"]["ms_per_tok"] for x in items if x.get("decode_lat_gpu")]
        dec_cpu = [x["decode_lat_cpu"]["ms_per_tok"] for x in items if x.get("decode_lat_cpu")]

        entry = {
            "arm": items[0]["arm"],
            "params_m": items[0]["params_m"],
            "non_emb_m": round(items[0]["non_emb_params"] / 1e6, 4),
            "w4_mib": round(items[0].get("w4_weight_mib", items[0]["params"] * 4.125 / 8 / 1048576), 2),
            "steps": items[0]["steps"],
            "blocks_fwd_mmacs": round(blk_m, 2),
            "total_fwd_mmacs": round(tot_m, 2),
            "val_ppl_mean": round(float(np.mean(ppls)), 3),
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 3),
            "val_bpb_mean": round(float(np.mean(bpbs)), 5),
            "val_bpb_std": round(float(np.std(bpbs, ddof=1)), 5),
            "w4a8_ppl_mean": round(float(np.mean(w4)), 3) if w4 else None,
            "rs1_cq4_ppl_mean": round(float(np.mean(rs1)), 3) if rs1 else None,
            "e8_4bit_ppl_mean": round(float(np.mean(e8)), 3) if e8 else None,
            "tok_s_mean": round(float(np.mean(tps)), 0),
            "peak_vram_max": round(float(max(vram)), 1),
            "decode_gpu_ms_tok": round(float(np.mean(dec_gpu)), 3) if dec_gpu else None,
            "decode_cpu_ms_tok": round(float(np.mean(dec_cpu)), 3) if dec_cpu else None,
        }
        summary[fam] = entry

        line = (
            f"{fam:24s} | {entry['params_m']:6.3f}M (ne={entry['non_emb_m']:5.2f}M) | "
            f"blk={blk_m:5.2f}M tot={tot_m:5.2f}M | "
            f"PPL={entry['val_ppl_mean']:6.3f}+/-{entry['val_ppl_std']:.3f} | BPB={entry['val_bpb_mean']:.5f}"
        )
        if w4:
            line += f" | W4A8={entry['w4a8_ppl_mean']:6.3f} RS1={entry['rs1_cq4_ppl_mean']:6.3f} E8={entry['e8_4bit_ppl_mean']:6.3f}"
        line += f" | {entry['tok_s_mean']:,.0f} tok/s | {entry['peak_vram_max']:.0f}MiB"
        if dec_gpu:
            line += f" | decGPU={entry['decode_gpu_ms_tok']:.2f}ms"
        print(line, flush=True)

    # Pre-registered paired comparisons + Holm-Bonferroni correction
    prereg_pairs = [
        ("H0.1_emb_gain_vs_6L", "3b_emb_gain", "3a_baseline"),
        ("H0.2_x0_resid_vs_emb_gain", "3a_x0_resid", "3b_emb_gain"),
        ("H1.1_loom_3Lx2_vs_3L", "3b_loom_3Lx2", "3b_dense_3L"),
        ("H1.2_adaln_3Lx2_vs_loom_3Lx2", "3b_loom_3Lx2_adaln", "3b_loom_3Lx2"),
        ("H1.3_loom_3Lx4_vs_loom_3Lx2", "3b_loom_3Lx4", "3b_loom_3Lx2"),
        ("H1.3b_adaln_3Lx4_vs_adaln_3Lx2", "3b_loom_3Lx4_adaln", "3b_loom_3Lx2_adaln"),
        ("H1.3c_adaln_3Lx4_vs_loom_3Lx4", "3b_loom_3Lx4_adaln", "3b_loom_3Lx4"),
        ("H1.4_loom_6Lx2_vs_6L", "3b_loom_6Lx2", "3a_baseline"),
        ("H1.4b_adaln_6Lx2_vs_6L", "3b_loom_6Lx2_adaln", "3a_baseline"),
        ("H1.4c_adaln_6Lx2_vs_loom_6Lx2", "3b_loom_6Lx2_adaln", "3b_loom_6Lx2"),
        ("H2.1_infiloop_3Lx4_vs_loom_3Lx4", "3b_infiloop_3Lx4", "3b_loom_3Lx4"),
        ("H2.1b_infiloop_pure_3Lx4_vs_loom_3Lx4", "3b_infiloop_pure_3Lx4", "3b_loom_3Lx4"),
        ("H2.1c_infiloop_pure_adaln_vs_loom_adaln", "3b_infiloop_pure_3Lx4_adaln", "3b_loom_3Lx4_adaln"),
        ("H2.2_infiloop_3Lx6_vs_infiloop_3Lx4", "3b_infiloop_3Lx6", "3b_infiloop_3Lx4"),
        ("H2.3_infiloop_3Lx6_vs_loom_3Lx6", "3b_infiloop_3Lx6", "3b_loom_3Lx6"),
        ("H2.4_infiloop_6Lx2_vs_loom_6Lx2", "3b_infiloop_6Lx2", "3b_loom_6Lx2"),
    ]
    comparisons: dict[str, dict] = {}
    raw_p_ppl: dict[str, float] = {}
    raw_p_w4: dict[str, float] = {}

    for label, arm_a, arm_b in prereg_pairs:
        if arm_a in loaded and arm_b in loaded:
            st_ppl = paired_stats([x["val_ppl"] for x in loaded[arm_a]], [x["val_ppl"] for x in loaded[arm_b]])
            st_bpb = paired_stats([x["val_bpb"] for x in loaded[arm_a]], [x["val_bpb"] for x in loaded[arm_b]])
            st_w4 = paired_stats(
                [x["ptq"]["w4a8"]["val_ppl"] for x in loaded[arm_a]],
                [x["ptq"]["w4a8"]["val_ppl"] for x in loaded[arm_b]],
            )
            comparisons[label] = {"arm": arm_a, "ref": arm_b, "fp32_ppl": st_ppl, "fp32_bpb": st_bpb, "w4a8_ppl": st_w4}
            raw_p_ppl[label] = st_ppl["p_value"]
            raw_p_w4[label] = st_w4["p_value"]

    if comparisons:
        adj_ppl = holm_bonferroni(raw_p_ppl)
        adj_w4 = holm_bonferroni(raw_p_w4)
        print("\n=== PRE-REGISTERED PAIRED COMPARISONS (Holm-Bonferroni Adjusted) ===", flush=True)
        for label, rec in comparisons.items():
            rec["fp32_ppl"]["p_holm"] = adj_ppl[label]
            rec["w4a8_ppl"]["p_holm"] = adj_w4[label]
            sp = rec["fp32_ppl"]
            sw = rec["w4a8_ppl"]
            print(
                f"  {label:38s} | dPPL={sp['delta_mean']:+7.3f} (p={sp['p_value']:.5f}, p_holm={sp['p_holm']:.5f}) "
                f"| dW4A8={sw['delta_mean']:+7.3f} (p={sw['p_value']:.5f}, p_holm={sw['p_holm']:.5f})",
                flush=True,
            )

    # Also summarize loop progression / test-time extrapolation across seeds
    loop_extrap: dict[str, list[dict]] = {}
    for fam, items in loaded.items():
        if items[0].get("loop_progression"):
            n_r = len(items[0]["loop_progression"])
            agg = []
            for r in range(n_r):
                ppls = [x["loop_progression"][r]["val_ppl"] for x in items]
                hrms = [x["loop_progression"][r]["h_rms"] for x in items]
                row = {
                    "loop": r + 1,
                    "val_ppl_mean": round(float(np.mean(ppls)), 3),
                    "val_ppl_std": round(float(np.std(ppls, ddof=1)), 3),
                    "h_rms_mean": round(float(np.mean(hrms)), 3),
                }
                if "gamma_mean" in items[0]["loop_progression"][r]:
                    row["gamma_mean"] = round(float(np.mean([x["loop_progression"][r]["gamma_mean"] for x in items])), 4)
                agg.append(row)
            loop_extrap[fam] = agg
            p_str = " ".join(f"R{row['loop']}={row['val_ppl_mean']:.2f}" for row in agg)
            print(f"  [Extrap {fam:20s}] {p_str}", flush=True)

    full_out = {"arms": summary, "comparisons": comparisons, "loop_extrapolation": loop_extrap}
    (out_dir / "summary_gate3b.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    return full_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["3b0", "3b1_3lx2", "3b1_deep", "3b1_adaln_deep", "3b2_3lx4", "3b2_infiloop_pure", "3b2_3lx6", "3b2_6lx2", "summarize"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    p.add_argument("--ms-deep", type=int, default=2, help="micro_split for 12-eff-layer models")
    p.add_argument("--ms-18l", type=int, default=2, help="micro_split for 18-eff-layer models")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "3b0":
        # Controls: emb_gain (6L), dense_3L (3L), dense_12L (12L)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(f"3b_emb_gain_s{seed}", "emb_gain", seed, 1500, out_dir, extra=["--layers", "6", *cpu_flag])
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(f"3b_dense_3L_s{seed}", "dense", seed, 1500, out_dir, extra=["--layers", "3", *cpu_flag])
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_dense_12L_s{seed}", "dense", seed, 1500, out_dir,
                extra=["--layers", "12", "--micro-split", str(args.ms_deep), *cpu_flag],
            )

    elif args.stage == "3b1_3lx2":
        # Iso-block-FLOP vs 6L baseline + AdaLN-Zero ablation at 3Lx2
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_3Lx2_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "2", "--eval-max-loops", "6", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_3Lx2_adaln_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "2", "--use-adaln", "--eval-max-loops", "6", *cpu_flag],
            )

    elif args.stage == "3b1_deep":
        # 12-effective-layer LOOM ladder: 3Lx4 (iso-block-FLOP vs 12L) & 6Lx2 (iso-param vs 6L, iso-block-FLOP vs 12L)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_3Lx4_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "4", "--micro-split", str(args.ms_deep), "--eval-max-loops", "8", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_6Lx2_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--micro-split", str(args.ms_deep), "--eval-max-loops", "6", *cpu_flag],
            )

    elif args.stage == "3b1_adaln_deep":
        # AdaLN-Zero at 12 effective layers: 3Lx4+AdaLN (breaks R=2 barrier?) and 6Lx2+AdaLN (closes gap to 12L dense?)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_3Lx4_adaln_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "4", "--use-adaln", "--micro-split", str(args.ms_deep), "--eval-max-loops", "8", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_6Lx2_adaln_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--use-adaln", "--micro-split", str(args.ms_deep), "--eval-max-loops", "6", *cpu_flag],
            )

    elif args.stage == "3b2_infiloop_pure":
        # Exact bounded convex AttnRes-style InfiLoop (z_cand = delta_r) at 3Lx4 (without & with AdaLN-Zero!)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_infiloop_pure_3Lx4_s{seed}", "infiloop_pure", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "4", "--micro-split", str(args.ms_deep), "--eval-max-loops", "8", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_infiloop_pure_3Lx4_adaln_s{seed}", "infiloop_pure", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "4", "--use-adaln", "--micro-split", str(args.ms_deep), "--eval-max-loops", "8", *cpu_flag],
            )

    elif args.stage == "3b2_3lx4":
        # InfiLoop at 3Lx4 (direct head-to-head vs 3b_loom_3Lx4)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_infiloop_3Lx4_s{seed}", "infiloop", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "4", "--micro-split", str(args.ms_deep), "--eval-max-loops", "8", *cpu_flag],
            )

    elif args.stage == "3b2_3lx6":
        # Scaling beyond R=4 to R=6 (18 effective layers!): InfiLoop vs LOOM
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_infiloop_3Lx6_s{seed}", "infiloop", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "6", "--micro-split", str(args.ms_18l), "--eval-max-loops", "8", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_loom_3Lx6_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "6", "--micro-split", str(args.ms_18l), "--eval-max-loops", "8", *cpu_flag],
            )

    elif args.stage == "3b2_6lx2":
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch_train(
                f"3b_infiloop_6Lx2_s{seed}", "infiloop", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--micro-split", str(args.ms_deep), "--eval-max-loops", "6", *cpu_flag],
            )

    summarize(out_dir, args.seeds)


if __name__ == "__main__":
    main()
