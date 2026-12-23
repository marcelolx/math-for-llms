"""Master Orchestrator & Pre-Registered Holm-Bonferroni Summarizer for Phase 3 — Gate 3B+.

Pre-registered hypothesis families (frozen prior to training):
  Family A (Main 12.59M / d=384, 3 seeds 42/43/44, 11 pre-registered comparisons):
    H0.1: 3bp_dense_6L_adaln (folded) vs 3a_baseline
    H0.2: 3bp_dense_6L_direct_ag      vs 3a_baseline
    H0.3: 3bp_dense_6L_adaln (folded) vs 3bp_dense_6L_direct_ag
    H1.1: 3bp_clr_1_4x2_1             vs 3a_baseline
    H1.2: 3bp_srp_1_4x2_1             vs 3a_baseline
    H1.3: 3bp_srp_1_4x2_1             vs 3bp_clr_1_4x2_1
    H1.4: 3bp_srp_1_4x4_1             vs 3bp_srp_1_4x2_1
    H1.5: 3bp_srp_1_4x2_1             vs 3bp_dense_6L_iso_10L
    H2.1: 3bp_umolt_3x2_3             vs 3a_baseline
    H2.2: 3bp_umolt_3x2_3             vs 3bp_dense_6L_iso_10L
    H3.1: 3bp_flm_3Lx2_adaln          vs 3bp_seq_3Lx3_adaln

  Family B (High-TPP 2.48M / d=160, 4L, 3 seeds 42/43/44, 4 pre-registered comparisons):
    H4.1: 3bp_htpp_loom_4Lx2_adaln    vs 3bp_htpp_dense_4L_isotok
    H4.2: 3bp_htpp_srp_1_2x3_1        vs 3bp_htpp_dense_4L_isotok
    H4.3: 3bp_htpp_loom_4Lx2_adaln    vs 3bp_htpp_dense_4L_isoflop
    H4.4: 3bp_htpp_srp_1_2x3_1        vs 3bp_htpp_dense_4L_isoflop
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3b_plus"
GATE3A_DIR = ROOT / "results" / "phase3_gate3a"
GATE3B_DIR = ROOT / "results" / "phase3_gate3b"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_3b_plus.py"


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def launch(
    run_name: str,
    arch: str,
    seed: int,
    steps: int,
    out_dir: Path,
    extra: list[str] | None = None,
) -> None:
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--run-name", run_name,
        "--arch", arch,
        "--seed", str(seed),
        "--steps", str(steps),
        "--out-dir", str(out_dir),
        "--save-ckpt",
        *(extra or []),
    ]
    run_cmd(cmd)


def paired_stats_full(arm_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    """Full-precision paired stats (no rounding before Holm-Bonferroni!)."""
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    return {
        "arm_mean": round(float(a.mean()), 4),
        "arm_std": round(float(a.std(ddof=1)), 4),
        "base_mean": round(float(b.mean()), 4),
        "base_std": round(float(b.std(ddof=1)), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "delta_std": round(float(diff.std(ddof=1)), 4),
        "t_stat": round(float(t_stat), 4),
        "p_value_raw": float(p_val),
        "p_value": round(float(p_val), 5),
    }


def holm_bonferroni_exact(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni on unrounded float64 p-values."""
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

    families = [
        ("3a_baseline", GATE3A_DIR),
        ("3a_x0_resid", GATE3A_DIR),
        ("3bp_dense_6L_adaln", out_dir),
        ("3bp_dense_6L_direct_ag", out_dir),
        ("3bp_dense_6L_iso_10L", out_dir),
        ("3bp_clr_1_4x2_1", out_dir),
        ("3bp_srp_1_4x2_1", out_dir),
        ("3bp_srp_k1u_1_4x2_1", out_dir),
        ("3bp_srp_k1u_1_4x4_1", out_dir),
        ("3bp_umolt_3x2_3", out_dir),
        ("3bp_seq_3Lx3_adaln", out_dir),
        ("3bp_flm_3Lx2_adaln", out_dir),
        ("3bp_htpp_dense_4L_isotok", out_dir),
        ("3bp_htpp_dense_4L_isoflop", out_dir),
        ("3bp_htpp_loom_4Lx2_adaln", out_dir),
        ("3bp_htpp_srp_1_2x3_1", out_dir),
        ("3bp_htpp_umolt_2x2_2", out_dir),
    ]

    loaded: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    print("\n================ PHASE 3 GATE 3B+ SUMMARY ================", flush=True)
    for fam, folder in families:
        items = load_family(fam, folder)
        if not items:
            continue
        loaded[fam] = items
        ppls = [x["val_ppl"] for x in items]
        bpbs = [x["val_bpb"] for x in items]
        w4 = [x["ptq"]["w4a8"]["val_ppl"] for x in items] if "w4a8" in items[0].get("ptq", {}) else []
        rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items] if "rs1_cq4" in items[0].get("ptq", {}) else []
        e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items] if "e8_4bit" in items[0].get("ptq", {}) else []
        tps = [x["train_tok_s"] for x in items if x.get("train_tok_s", 0) > 0]
        vram = [x["peak_vram_mib"] for x in items if x.get("peak_vram_mib", 0) > 0]
        macs = items[0]["macs_per_tok"]
        blk_m = macs["blocks_fwd_macs"] / 1e6
        tot_m = (macs.get("total_fwd_macs", macs.get("base_fwd_macs", 0.0))) / 1e6
        dec_gpu = [x["decode_lat_gpu"]["ms_per_tok"] for x in items if x.get("decode_lat_gpu")]
        dec_cpu = [x["decode_lat_cpu"]["ms_per_tok"] for x in items if x.get("decode_lat_cpu")]
        kv_b = int(macs.get("kv_bytes_per_tok_fp16", 0))

        entry = {
            "arch": items[0].get("arch", items[0].get("arm", "dense")),
            "params_m": items[0]["params_m"],
            "non_emb_m": round(items[0]["non_emb_params"] / 1e6, 4),
            "w4_mib": round(items[0].get("w4_weight_mib", items[0]["params"] * 4.125 / 8 / 1048576), 3) if "params" in items[0] else items[0].get("w4_weight_mib"),
            "steps": items[0]["steps"],
            "blocks_fwd_mmacs": round(blk_m, 2),
            "total_fwd_mmacs": round(tot_m, 2),
            "kv_bytes_per_tok": kv_b,
            "val_ppl_mean": round(float(np.mean(ppls)), 3),
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 3),
            "val_bpb_mean": round(float(np.mean(bpbs)), 5),
            "val_bpb_std": round(float(np.std(bpbs, ddof=1)), 5),
            "w4a8_ppl_mean": round(float(np.mean(w4)), 3) if w4 else None,
            "rs1_cq4_ppl_mean": round(float(np.mean(rs1)), 3) if rs1 else None,
            "e8_4bit_ppl_mean": round(float(np.mean(e8)), 3) if e8 else None,
            "tok_s_mean": round(float(np.mean(tps)), 0) if tps else None,
            "peak_vram_max": round(float(max(vram)), 1) if vram else None,
            "decode_gpu_ms_tok": round(float(np.mean(dec_gpu)), 3) if dec_gpu else None,
            "decode_cpu_ms_tok": round(float(np.mean(dec_cpu)), 3) if dec_cpu else None,
        }
        summary[fam] = entry

        line = (
            f"{fam:26s} | {entry['params_m']:6.3f}M | blk={blk_m:5.2f}M tot={tot_m:5.2f}M | "
            f"PPL={entry['val_ppl_mean']:6.3f}+/-{entry['val_ppl_std']:.3f} | BPB={entry['val_bpb_mean']:.5f}"
        )
        if w4:
            line += f" | W4A8={entry['w4a8_ppl_mean']:6.3f} RS1={entry['rs1_cq4_ppl_mean']:6.3f} E8={entry['e8_4bit_ppl_mean']:6.3f}"
        if dec_gpu:
            line += f" | decGPU={entry['decode_gpu_ms_tok']:.2f}ms"
        if dec_cpu:
            line += f" decCPU={entry['decode_cpu_ms_tok']:.2f}ms"
        print(line, flush=True)

    family_a_pairs = [
        ("H0.1_dense_adaln_vs_6L", "3bp_dense_6L_adaln", "3a_baseline"),
        ("H0.2_dense_direct_ag_vs_6L", "3bp_dense_6L_direct_ag", "3a_baseline"),
        ("H0.3_dense_adaln_vs_direct_ag", "3bp_dense_6L_adaln", "3bp_dense_6L_direct_ag"),
        ("H1.1_clr_1_4x2_1_vs_6L", "3bp_clr_1_4x2_1", "3a_baseline"),
        ("H1.2_srp_k1u_R2_vs_6L", "3bp_srp_k1u_1_4x2_1", "3a_baseline"),
        ("H1.3_srp_k1u_R2_vs_clr", "3bp_srp_k1u_1_4x2_1", "3bp_clr_1_4x2_1"),
        ("H1.4_srp_k1u_R4_vs_srp_R2", "3bp_srp_k1u_1_4x4_1", "3bp_srp_k1u_1_4x2_1"),
        ("H1.5_srp_k1u_R2_vs_iso10L", "3bp_srp_k1u_1_4x2_1", "3bp_dense_6L_iso_10L"),
        ("H1.5b_clr_R2_vs_iso10L", "3bp_clr_1_4x2_1", "3bp_dense_6L_iso_10L"),
        ("H2.1_umolt_vs_6L", "3bp_umolt_3x2_3", "3a_baseline"),
        ("H2.2_umolt_vs_iso10L", "3bp_umolt_3x2_3", "3bp_dense_6L_iso_10L"),
        ("H3.1_flm_R2_vs_seq_R3", "3bp_flm_3Lx2_adaln", "3bp_seq_3Lx3_adaln"),
    ]
    family_b_pairs = [
        ("H4.1_htpp_loom_vs_isotok", "3bp_htpp_loom_4Lx2_adaln", "3bp_htpp_dense_4L_isotok"),
        ("H4.2_htpp_srp_vs_isotok", "3bp_htpp_srp_1_2x3_1", "3bp_htpp_dense_4L_isotok"),
        ("H4.3_htpp_loom_vs_isoflop", "3bp_htpp_loom_4Lx2_adaln", "3bp_htpp_dense_4L_isoflop"),
        ("H4.4_htpp_srp_vs_isoflop", "3bp_htpp_srp_1_2x3_1", "3bp_htpp_dense_4L_isoflop"),
    ]

    def _run_family(title: str, pairs: list[tuple[str, str, str]]) -> dict:
        comps: dict[str, dict] = {}
        raw_p_ppl: dict[str, float] = {}
        raw_p_w4: dict[str, float] = {}
        for label, a_name, b_name in pairs:
            if a_name in loaded and b_name in loaded:
                sp = paired_stats_full([x["val_ppl"] for x in loaded[a_name]], [x["val_ppl"] for x in loaded[b_name]])
                sb = paired_stats_full([x["val_bpb"] for x in loaded[a_name]], [x["val_bpb"] for x in loaded[b_name]])
                entry = {"arm": a_name, "ref": b_name, "fp32_ppl": sp, "fp32_bpb": sb}
                raw_p_ppl[label] = sp["p_value_raw"]
                if "w4a8" in loaded[a_name][0].get("ptq", {}) and "w4a8" in loaded[b_name][0].get("ptq", {}):
                    sw = paired_stats_full(
                        [x["ptq"]["w4a8"]["val_ppl"] for x in loaded[a_name]],
                        [x["ptq"]["w4a8"]["val_ppl"] for x in loaded[b_name]],
                    )
                    entry["w4a8_ppl"] = sw
                    raw_p_w4[label] = sw["p_value_raw"]
                comps[label] = entry
        if comps:
            adj_ppl = holm_bonferroni_exact(raw_p_ppl)
            adj_w4 = holm_bonferroni_exact(raw_p_w4) if raw_p_w4 else {}
            print(f"\n=== {title} (m={len(comps)}, exact float64 Holm-Bonferroni) ===", flush=True)
            for label, rec in comps.items():
                rec["fp32_ppl"]["p_holm"] = adj_ppl[label]
                sp = rec["fp32_ppl"]
                msg = f"  {label:32s} | dPPL={sp['delta_mean']:+7.3f} (p={sp['p_value']:.5f}, ph={sp['p_holm']:.5f})"
                if label in adj_w4:
                    rec["w4a8_ppl"]["p_holm"] = adj_w4[label]
                    sw = rec["w4a8_ppl"]
                    msg += f" | dW4A8={sw['delta_mean']:+7.3f} (p={sw['p_value']:.5f}, ph={sw['p_holm']:.5f})"
                print(msg, flush=True)
        return comps

    comps_a = _run_family("FAMILY A — MAIN SCALE (d=384)", family_a_pairs)
    comps_b = _run_family("FAMILY B — HIGH-TPP (d=160, 4L)", family_b_pairs)

    # Also compute pooled Holm across A+B combined
    pooled_raw = {k: v["fp32_ppl"]["p_value_raw"] for k, v in {**comps_a, **comps_b}.items()}
    pooled_holm = holm_bonferroni_exact(pooled_raw) if pooled_raw else {}

    # Single-seed controls summary (if present)
    singles = {}
    for fname in [
        "3bp_baseline_ref_s42",
        "3bp_dense_6L_adaln_2642st_s42",
        "3bp_dense_6L_direct_ag_2642st_s42",
        "3bp_htpp_umolt_2x2_2_s42",
    ]:
        p = out_dir / f"{fname}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            singles[fname] = {
                "steps": d["steps"],
                "val_ppl": d["val_ppl"],
                "val_bpb": d["val_bpb"],
                "w4a8_ppl": d["ptq"]["w4a8"]["val_ppl"] if "w4a8" in d.get("ptq", {}) else None,
                "rs1_ppl": d["ptq"]["rs1_cq4"]["val_ppl"] if "rs1_cq4" in d.get("ptq", {}) else None,
                "e8_ppl": d["ptq"]["e8_4bit"]["val_ppl"] if "e8_4bit" in d.get("ptq", {}) else None,
                "decode_gpu_ms": d["decode_lat_gpu"]["ms_per_tok"] if d.get("decode_lat_gpu") else None,
                "decode_cpu_ms": d["decode_lat_cpu"]["ms_per_tok"] if d.get("decode_lat_cpu") else None,
            }

    full_out = {
        "arms": summary,
        "comparisons_family_a": comps_a,
        "comparisons_family_b": comps_b,
        "pooled_holm_fp32": pooled_holm,
        "single_seed_controls": singles,
    }
    (out_dir / "summary_gate3b_plus.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    return full_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["3bp0", "3bp0_persist", "3bp1_core", "3bp1_srp_k1u", "3bp2_umolt", "3bp3_flm", "3bp4_htpp", "summarize"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--persist-winner", type=str, default="adaln", choices=["adaln", "direct_ag"])
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "3bp0":
        # Tracked decode latency provenance on frozen 3a_baseline_s42 (if ckpt exists) + folded eval on 3b_dense_6L_adaln_s42
        base_ckpt = GATE3A_DIR / "ckpts" / "3a_baseline_s42.pt"
        if base_ckpt.exists():
            launch(
                "3bp_baseline_ref_s42", "dense", 42, 1500, out_dir,
                extra=["--layers", "6", "--loops", "1", "--eval-only-ckpt", str(base_ckpt), "--bench-cpu-decode"],
            )
        adaln_s42_ckpt = GATE3B_DIR / "ckpts" / "3b_dense_6L_adaln_s42.pt"
        if adaln_s42_ckpt.exists():
            launch(
                "3bp_dense_6L_adaln_s42", "dense", 42, 1500, out_dir,
                extra=["--layers", "6", "--loops", "1", "--use-adaln", "--eval-only-ckpt", str(adaln_s42_ckpt), "--bench-cpu-decode"],
            )
        for seed in args.seeds:
            if seed == 42 and adaln_s42_ckpt.exists():
                continue
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_dense_6L_adaln_s{seed}", "dense", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "1", "--use-adaln", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_dense_6L_direct_ag_s{seed}", "dense", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "1", "--use-direct-ag", *cpu_flag],
            )

    elif args.stage == "3bp0_persist":
        flag = ["--use-adaln"] if args.persist_winner == "adaln" else ["--use-direct-ag"]
        name = f"3bp_dense_6L_{args.persist_winner}_2642st_s42"
        launch(name, "dense", 42, 2642, out_dir, extra=["--layers", "6", "--loops", "1", "--eval-every", "800", *flag, "--bench-cpu-decode"])

    elif args.stage == "3bp1_core":
        # CLR R=2 (1+4x2+1), SRP R=2 (1+4x2+1), and exact Iso-Train-FLOP 6L dense (2261 steps)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_clr_1_4x2_1_s{seed}", "clr", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--micro-split", "2", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_srp_1_4x2_1_s{seed}", "srp", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--micro-split", "2", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_dense_6L_iso_10L_s{seed}", "dense", seed, 2261, out_dir,
                extra=["--layers", "6", "--loops", "1", "--eval-every", "750", *cpu_flag],
            )

    elif args.stage == "3bp1_srp_k1u":
        # Exact OmegaLoop SRP (unshifted k=1, shifted k>=2): R=2 (s42 already done -> skips) + R=4 (18 eff layers)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_srp_k1u_1_4x2_1_s{seed}", "srp", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--micro-split", "2", "--srp-no-shift-first", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_srp_k1u_1_4x4_1_s{seed}", "srp", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "4", "--micro-split", "2", "--srp-no-shift-first", *cpu_flag],
            )

    elif args.stage == "3bp2_umolt":
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_umolt_3x2_3_s{seed}", "umolt", seed, 1500, out_dir,
                extra=["--layers", "6", "--loops", "2", "--umolt-enc-layers", "3", "--micro-split", "2", *cpu_flag],
            )

    elif args.stage == "3bp3_flm":
        # Matched-block head-to-head on 3L+AdaLN core: Sequential R=3 (9L) vs Final-Loop Mixture R=2 (9L, 2 parallel final branches)
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_seq_3Lx3_adaln_s{seed}", "loom", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "3", "--use-adaln", "--micro-split", "2", *cpu_flag],
            )
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(
                f"3bp_flm_3Lx2_adaln_s{seed}", "flm", seed, 1500, out_dir,
                extra=["--layers", "3", "--loops", "2", "--use-adaln", "--flm-base", "loom", "--micro-split", "2", *cpu_flag],
            )

    elif args.stage == "3bp4_htpp":
        # High-TPP data-saturated stress test (dim=160, heads=4, kv_heads=2, mlp_hidden=448, 4L, ~1.17M non-emb)
        # 5,859 steps @ B=32, T=256 = 48.00M tok (~41.1 non-emb TPP); iso-train-FLOP 4L dense = 8,811 steps (72.18M tok, ~61.7 TPP)
        htpp_common = [
            "--dim", "160", "--layers", "4", "--heads", "4", "--kv-heads", "2", "--mlp-hidden", "448",
            "--batch-size", "32", "--grad-accum", "1", "--eval-every", "2000", "--skip-depth-sweep",
        ]
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(f"3bp_htpp_dense_4L_isotok_s{seed}", "dense", seed, 5859, out_dir, extra=[*htpp_common, "--loops", "1", *cpu_flag])
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(f"3bp_htpp_dense_4L_isoflop_s{seed}", "dense", seed, 8811, out_dir, extra=[*htpp_common, "--loops", "1", *cpu_flag])
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(f"3bp_htpp_loom_4Lx2_adaln_s{seed}", "loom", seed, 5859, out_dir, extra=[*htpp_common, "--loops", "2", "--use-adaln", *cpu_flag])
        for seed in args.seeds:
            cpu_flag = ["--bench-cpu-decode"] if seed == args.seeds[0] else []
            launch(f"3bp_htpp_srp_1_2x3_1_s{seed}", "srp", seed, 5859, out_dir, extra=[*htpp_common, "--loops", "3", "--prelude-layers", "1", "--coda-layers", "1", "--srp-no-shift-first", *cpu_flag])
        # U-MoLT 2x2+2 on seed 42 (ms=2 for <2.0 GB VRAM headroom!)
        launch(f"3bp_htpp_umolt_2x2_2_s{args.seeds[0]}", "umolt", args.seeds[0], 5859, out_dir, extra=[*htpp_common, "--loops", "2", "--umolt-enc-layers", "2", "--micro-split", "2", "--bench-cpu-decode"])

    summarize(out_dir, args.seeds)


if __name__ == "__main__":
    main()
