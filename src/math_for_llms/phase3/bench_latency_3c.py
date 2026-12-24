"""Gate 3C Real Decode Throughput (`B=1` & `B=32`) and Memory Scaling Benchmark (`T = 256, 1024, 4096`).

Benchmarks all 4 core 12.6M architectures across 3 trained seeds (`42, 43, 44`) on BOTH GPU (GTX 1650)
and CPU:
  - `3a_baseline` (6L Full RoPE GQA)
  - `3c_hybrid_swa_nope` (4 Local-SWA-RoPE W=64 + 2 Global-NoPE Gated Attn)
  - `3c_parattt_pure` (6L Pure FP32 ParaTTT N=2 — O(1) fixed state!)
  - `3c_hybrid_parattt_nope` (4 ParaTTT N=2 + 2 Global-NoPE Gated Attn)

Reports exact KV + fast-weight state bytes (FP16 & FP32) AND real steady-state decode `ms/step`,
effective `ms/tok`, and aggregate `tok/s` at `B=1` and `B=32` across `T in {256, 1024, 4096}`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3c import (
    Phase3CConfig,
    Phase3CLM,
    benchmark_decode_throughput_3c,
    compute_exact_macs_and_state_3c,
)

ROOT = Path(__file__).resolve().parents[3]
GATE3A_CKPTS = ROOT / "results" / "phase3_gate3a" / "ckpts"
GATE3C_DIR = ROOT / "results" / "phase3_gate3c"
GATE3C_CKPTS = GATE3C_DIR / "ckpts"


def _load_model(ckpt_path: Path, arch_override: str | None = None) -> Phase3CLM:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    raw_cfg = ck["config"]
    if arch_override == "dense":
        cfg = Phase3CConfig(
            vocab_size=raw_cfg["vocab_size"],
            seq_len=raw_cfg["seq_len"],
            dim=raw_cfg["dim"],
            layers=raw_cfg["layers"],
            heads=raw_cfg["heads"],
            kv_heads=raw_cfg["kv_heads"],
            head_dim=raw_cfg["head_dim"],
            mlp_hidden=raw_cfg["mlp_hidden"],
            rope_theta=raw_cfg["rope_theta"],
            arch="dense",
        )
    else:
        cfg_dict = dict(raw_cfg)
        if "global_layers" in cfg_dict and isinstance(cfg_dict["global_layers"], list):
            cfg_dict["global_layers"] = tuple(cfg_dict["global_layers"])
        cfg = Phase3CConfig(**cfg_dict)
    m = Phase3CLM(cfg)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


def main() -> None:
    gpu_dev = setup_cuda_guardrail(0.78)
    cpu_dev = torch.device("cpu")
    seeds = [42, 43, 44]

    arm_specs = [
        ("3a_baseline", GATE3A_CKPTS, "dense"),
        ("3c_hybrid_swa_nope", GATE3C_CKPTS, None),
        ("3c_parattt_pure", GATE3C_CKPTS, None),
        ("3c_hybrid_parattt_nope", GATE3C_CKPTS, None),
    ]

    seq_lens = (256, 1024, 4096)
    batch_sizes = (1, 32)
    results: dict = {
        "gpu_device": str(gpu_dev),
        "cpu_threads": int(torch.get_num_threads()),
        "seeds": seeds,
        "seq_lens": list(seq_lens),
        "batch_sizes": list(batch_sizes),
        "arms": {},
    }

    print(f"=== Gate 3C Latency, Throughput (B=1 & B=32) & Memory Scaling (T=256/1024/4096) ===", flush=True)
    print(f"GPU: {gpu_dev} | CPU threads: {torch.get_num_threads()}\n", flush=True)

    for arm_name, ckpt_dir, arch_ov in arm_specs:
        arm_out: dict = {"per_seed": {}, "summary": {}}
        first_cfg = None
        for s in seeds:
            ckpt = ckpt_dir / f"{arm_name}_s{s}.pt"
            assert ckpt.exists(), f"Missing checkpoint for latency bench: {ckpt}"
            model = _load_model(ckpt, arch_override=arch_ov)
            if first_cfg is None:
                first_cfg = model.cfg
                arm_out["macs_and_state"] = compute_exact_macs_and_state_3c(first_cfg, eval_seq_lens=seq_lens)

            seed_rec: dict = {"gpu": {}, "cpu": {}}

            # GPU benchmark
            model_gpu = model.to(gpu_dev).eval()
            for B in batch_sizes:
                for T in seq_lens:
                    key = f"B{B}_T{T}"
                    torch.cuda.empty_cache()
                    steps = 32 if B == 1 else 16
                    seed_rec["gpu"][key] = benchmark_decode_throughput_3c(
                        model_gpu, gpu_dev, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=4, repeats=2
                    )
            model_cpu = model_gpu.to(cpu_dev).eval()
            torch.cuda.empty_cache()

            # CPU benchmark (keep decode_steps compact at B=32 so 3 seeds finish cleanly in ~2-3 min)
            for B in batch_sizes:
                for T in seq_lens:
                    key = f"B{B}_T{T}"
                    steps = 16 if B == 1 else 4
                    reps = 2 if B == 1 else 1
                    seed_rec["cpu"][key] = benchmark_decode_throughput_3c(
                        model_cpu, cpu_dev, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=2, repeats=reps
                    )

            arm_out["per_seed"][str(s)] = seed_rec
            del model_cpu, model_gpu

        # Aggregate 3-seed means & SDs
        for dev_key in ("gpu", "cpu"):
            arm_out["summary"][dev_key] = {}
            for B in batch_sizes:
                for T in seq_lens:
                    key = f"B{B}_T{T}"
                    ms_steps = [arm_out["per_seed"][str(s)][dev_key][key]["ms_per_step"] for s in seeds]
                    ms_effs = [arm_out["per_seed"][str(s)][dev_key][key]["ms_per_tok_eff"] for s in seeds]
                    tpss = [arm_out["per_seed"][str(s)][dev_key][key]["tok_per_s"] for s in seeds]
                    arm_out["summary"][dev_key][key] = {
                        "ms_per_step_mean": round(float(np.mean(ms_steps)), 3),
                        "ms_per_step_std": round(float(np.std(ms_steps, ddof=1)), 3),
                        "ms_per_tok_eff_mean": round(float(np.mean(ms_effs)), 4),
                        "tok_per_s_mean": round(float(np.mean(tpss)), 1),
                        "tok_per_s_std": round(float(np.std(tpss, ddof=1)), 1),
                    }

        results["arms"][arm_name] = arm_out
        sg = arm_out["summary"]["gpu"]
        sc = arm_out["summary"]["cpu"]
        st = arm_out["macs_and_state"]["state_by_T"]
        print(
            f"{arm_name:24s} | State(FP16 KiB) 256/1k/4k = {st['256']['total_state_fp16_kib']:5.0f}/{st['1024']['total_state_fp16_kib']:5.0f}/{st['4096']['total_state_fp16_kib']:6.0f}\n"
            f"  GPU B=1  (ms/tok): T256={sg['B1_T256']['ms_per_step_mean']:6.2f}  T1k={sg['B1_T1024']['ms_per_step_mean']:6.2f}  T4k={sg['B1_T4096']['ms_per_step_mean']:6.2f}\n"
            f"  GPU B=32 (tok/s ): T256={sg['B32_T256']['tok_per_s_mean']:6.1f}  T1k={sg['B32_T1024']['tok_per_s_mean']:6.1f}  T4k={sg['B32_T4096']['tok_per_s_mean']:6.1f}\n"
            f"  CPU B=1  (ms/tok): T256={sc['B1_T256']['ms_per_step_mean']:6.2f}  T1k={sc['B1_T1024']['ms_per_step_mean']:6.2f}  T4k={sc['B1_T4096']['ms_per_step_mean']:6.2f}\n"
            f"  CPU B=32 (tok/s ): T256={sc['B32_T256']['tok_per_s_mean']:6.1f}  T1k={sc['B32_T1024']['tok_per_s_mean']:6.1f}  T4k={sc['B32_T4096']['tok_per_s_mean']:6.1f}",
            flush=True,
        )

    out_path = GATE3C_DIR / "latency_memory_scaling.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved latency & memory scaling results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
