"""Quick 5-second device throughput & memory probe for Phase 3 Micro-LM (CUDA / MPS / CPU)."""

from __future__ import annotations

import time
import torch

from math_for_llms.optimizers import Muon
from math_for_llms.phase3.eval_suite import (
    get_peak_vram_mib,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3AConfig, Phase3ALM, init_model_name_seeded


def main() -> None:
    dev = setup_cuda_guardrail()
    print(f"[Bench] device={dev} torch={torch.__version__}", flush=True)
    cfg = Phase3AConfig(arch="baseline")
    m = Phase3ALM(cfg)
    init_model_name_seeded(m, 42)
    m = m.to(dev)
    mu_p = [
        p for n, p in m.named_parameters()
        if p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n
    ]
    ad_p = [
        p for n, p in m.named_parameters()
        if not (p.ndim == 2 and "tok_emb" not in n and "lm_head" not in n)
    ]
    o1 = Muon(mu_p, lr=0.025, weight_decay=0.05)
    o2 = torch.optim.AdamW(ad_p, lr=3e-3, weight_decay=0.01)

    x = torch.randint(0, 8192, (32, 256), device=dev)
    y = torch.randint(0, 8192, (32, 256), device=dev)

    # Warmup
    for _ in range(3):
        o1.zero_grad(set_to_none=True)
        o2.zero_grad(set_to_none=True)
        _, loss, _ = m(x, y)
        loss.backward()
        o1.step()
        o2.step()
    sync_device(dev)

    n_steps = 20
    t0 = time.perf_counter()
    for _ in range(n_steps):
        o1.zero_grad(set_to_none=True)
        o2.zero_grad(set_to_none=True)
        _, loss, _ = m(x, y)
        loss.backward()
        o1.step()
        o2.step()
    sync_device(dev)
    dt = time.perf_counter() - t0

    tok_s = (n_steps * 32 * 256) / dt
    ms_step = (dt / n_steps) * 1000.0
    est_1500_min = (1500 * dt / n_steps) / 60.0
    mem = get_peak_vram_mib(dev)
    print(
        f"[Bench] 12.59M 6L FP32 (B=32,T=256,Muon+AdamW): "
        f"{tok_s:,.0f} tok/s | {ms_step:.1f} ms/step | est 1500st={est_1500_min:.1f} min | mem={mem:.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
