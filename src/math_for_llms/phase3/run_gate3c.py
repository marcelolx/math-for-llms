"""Master Orchestrator for Phase 3 — Gate 3C (`ParaTTT` FP32 + `2:1 Local-RoPE / Global-NoPE` + MQAR).

Reads exact locked hyperparameters from `results/phase3_gate3c/gate3c_prereg.json` and executes:
  - Stage `lm_swa`    : `3c_hybrid_swa_nope` + `3c_hybrid_swa_nope_ag` (3 seeds each, 1,500 st)
  - Stage `lm_iso`    : `3c_iso_train_flop_base` (3 seeds, exact 1,733 st matching `3c_parattt_pure` train GMACs)
  - Stage `lm_hybrid` : `3c_hybrid_parattt_nope` (3 seeds, 1,500 st, C=64, N=2, ms=2)
  - Stage `lm_pure`   : `3c_parattt_pure` (3 seeds, 1,500 st, C=64, N=2, ms=2)
  - Stage `mqar`      : 4 architectures x 3 seeds (`dense`, `hybrid_swa_nope`, `parattt_pure`, `hybrid_parattt_nope`)
  - Stage `latency`   : Real B=1 & B=32 decode latency/throughput + memory scaling at T=256/1024/4096 (GPU & CPU)
  - Stage `summarize` : Machine-enforced `summarize_gate3c.py` -> `analysis_gate3c.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GATE3C_DIR = ROOT / "results" / "phase3_gate3c"
MQAR_DIR = GATE3C_DIR / "mqar"
PREREG_PATH = GATE3C_DIR / "gate3c_prereg.json"

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_3c.py"
MQAR_SCRIPT = Path(__file__).resolve().parent / "mqar_bench.py"
LAT_SCRIPT = Path(__file__).resolve().parent / "bench_latency_3c.py"
SUM_SCRIPT = Path(__file__).resolve().parent / "summarize_gate3c.py"


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def launch_lm(run_name: str, arch: str, seed: int, steps: int, micro_split: int, extra: list[str] | None = None) -> None:
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--run-name", run_name,
        "--arch", arch,
        "--seed", str(seed),
        "--steps", str(steps),
        "--micro-split", str(micro_split),
        "--ttt-heads", "4",
        "--ttt-head-dim", "64",
        "--ttt-mlp-dim", "64",
        "--ttt-chunk-size", "64",
        "--ttt-picard-iters", "2",
        "--ttt-picard-damping", "0.8",
        "--ttt-eta-max", "0.5",
        "--ttt-output-gate", "headwise",
        "--out-dir", str(GATE3C_DIR),
        "--save-ckpt",
        *(extra or []),
    ]
    run_cmd(cmd)


def launch_mqar(run_name: str, arch: str, seed: int, steps: int, micro_split: int) -> None:
    cmd = [
        sys.executable, str(MQAR_SCRIPT),
        "--run-name", run_name,
        "--arch", arch,
        "--seed", str(seed),
        "--steps", str(steps),
        "--batch-size", "32",
        "--micro-split", str(micro_split),
        "--dim", "192",
        "--layers", "6",
        "--heads", "6",
        "--kv-heads", "2",
        "--mlp-hidden", "512",
        "--seq-len", "256",
        "--swa-window", "64",
        "--ttt-heads", "4",
        "--ttt-head-dim", "32",
        "--ttt-mlp-dim", "64",
        "--ttt-chunk-size", "64",
        "--ttt-picard-iters", "2",
        "--ttt-picard-damping", "0.8",
        "--ttt-eta-max", "0.5",
        "--out-dir", str(MQAR_DIR),
    ]
    run_cmd(cmd)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "lm_all", "lm_swa", "lm_iso", "lm_hybrid", "lm_pure", "mqar", "latency", "summarize"],
    )
    args = p.parse_args()

    assert PREREG_PATH.exists(), f"Pre-registration missing: {PREREG_PATH}"
    prereg_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    seeds = prereg["seeds"]
    lm_cfg = prereg["locked_config"]["lm_backbone"]
    mq_cfg = prereg["locked_config"]["mqar_backbone"]
    print(f"=== Gate 3C Orchestrator | stage={args.stage} | prereg SHA-256={prereg_sha} ===", flush=True)

    st = args.stage
    if st in ("all", "lm_all", "lm_swa"):
        for s in seeds:
            launch_lm(f"3c_hybrid_swa_nope_s{s}", "hybrid_swa_nope", s, lm_cfg["steps_iso_tok"], micro_split=1)
        for s in seeds:
            launch_lm(f"3c_hybrid_swa_nope_ag_s{s}", "hybrid_swa_nope", s, lm_cfg["steps_iso_tok"], micro_split=1, extra=["--use-direct-ag"])

    if st in ("all", "lm_all", "lm_iso"):
        for s in seeds:
            launch_lm(f"3c_iso_train_flop_base_s{s}", "dense", s, lm_cfg["steps_iso_flop_parattt"], micro_split=1)

    if st in ("all", "lm_all", "lm_hybrid"):
        for s in seeds:
            launch_lm(f"3c_hybrid_parattt_nope_s{s}", "hybrid_parattt_nope", s, lm_cfg["steps_iso_tok"], micro_split=2)

    if st in ("all", "lm_all", "lm_pure"):
        for s in seeds:
            launch_lm(f"3c_parattt_pure_s{s}", "parattt_pure", s, lm_cfg["steps_iso_tok"], micro_split=2)

    if st in ("all", "mqar"):
        mq_arms = [
            ("mqar_dense_rope", "dense", 1),
            ("mqar_hybrid_swa_nope", "hybrid_swa_nope", 1),
            ("mqar_hybrid_parattt_nope", "hybrid_parattt_nope", 2),
            ("mqar_parattt_pure", "parattt_pure", 2),
        ]
        for prefix, arch, ms in mq_arms:
            for s in seeds:
                launch_mqar(f"{prefix}_s{s}", arch, s, mq_cfg["steps"], micro_split=ms)

    if st in ("all", "latency"):
        run_cmd([sys.executable, str(LAT_SCRIPT)])

    if st in ("all", "summarize"):
        run_cmd([sys.executable, str(SUM_SCRIPT)])


if __name__ == "__main__":
    main()
