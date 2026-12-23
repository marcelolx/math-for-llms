"""Quick 5-second device throughput & memory probe for Phase 3 Micro-LM (CUDA / MPS / CPU)."""

from __future__ import annotations

import time
import torch

from math_for_llms.phase3.eval_suite import (
    get_peak_vram_mib,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM, init_model_name_seeded
from math_for_llms.phase3.train_3a import make_hybrid_muon


def bench_config(dev: torch.device, batch: int, accum: int, n_steps: int = 15) -> None:
    cfg = Phase3Config()
    m = Phase3LM(cfg)
    init_model_name_seeded(m, 42)
    m = m.to(dev)
    opt = make_hybrid_muon(m, lr=3e-3, lr_muon=0.025, wd=0.05)

    x = torch.randint(0, 8192, (batch, 256), device=dev)
    y = torch.randint(0, 8192, (batch, 256), device=dev)

    # Warmup
    for _ in range(3):
        opt.zero_grad()
        for _ in range(accum):
            logits = m(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            (loss / accum).backward()
        opt.step()
    sync_device(dev)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        opt.zero_grad()
        for _ in range(accum):
            logits = m(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            (loss / accum).backward()
        opt.step()
    sync_device(dev)
    dt = time.perf_counter() - t0

    tok_step = batch * accum * 256
    tok_s = (n_steps * tok_step) / dt
    ms_step = (dt / n_steps) * 1000.0
    est_1500_min = (1500 * dt / n_steps) / 60.0
    mem = get_peak_vram_mib(dev)
    print(
        f"[Bench] 12.59M 6L FP32 (B={batch}x{accum}, T=256, HybridMuon): "
        f"{tok_s:,.0f} tok/s | {ms_step:.1f} ms/step | est 1500st={est_1500_min:.1f} min | mem={mem:.1f} MiB",
        flush=True,
    )


def main() -> None:
    dev = setup_cuda_guardrail()
    print(f"[Bench] device={dev} torch={torch.__version__}", flush=True)
    bench_config(dev, batch=16, accum=2, n_steps=15)
    bench_config(dev, batch=32, accum=1, n_steps=15)


if __name__ == "__main__":
    main()
