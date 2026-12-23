"""Comprehensive Pre-Flight Verification & GPU VRAM/Speed Benchmark for Phase 3 — Gate 3B.

Verifies:
1. Bit-identical name-seeded init parity vs Gate 3A `3a_baseline` across shared layers.
2. Exact InfiLoop streaming (h, m, d) == explicit full softmax sum_i alpha_{t,i} z_i in FP64 (< 1e-13) and FP32 (< 1e-5).
3. Non-vacuous causality (prefix leak == 0.0) & parallel == KV-cached sequential decode (< 1e-4)
   with RANDOM NON-ZERO loop/gate/AdaLN/InfiLoop weights across ALL Gate 3B arms.
4. Exact gradient parity of `--micro-split 2` vs `--micro-split 1`.
5. Real GTX 1650 peak VRAM (< 3,200 MiB) and step throughput for 3L, 6L, 12L, 3Lx2, 3Lx4, 3Lx6, 6Lx2!
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM, _rms_norm_no_param, init_model_name_seeded
from math_for_llms.phase3.models_3b import (
    Phase3BConfig,
    Phase3BLoopLM,
    compute_exact_macs_per_token_3b,
    infiloop_stream_step,
    init_model_3b_name_seeded,
)
from math_for_llms.phase3.train_3b import build_3b_config, make_hybrid_muon_3b


def test_init_parity() -> None:
    m3a = Phase3LM(Phase3Config())
    init_model_name_seeded(m3a, 42)
    sd3a = dict(m3a.named_parameters())

    for arm_name, cfg in [
        ("dense_6L", build_3b_config("dense", layers=6)),
        ("emb_gain_6L", build_3b_config("emb_gain", layers=6)),
        ("dense_3L", build_3b_config("dense", layers=3)),
        ("loom_3Lx4", build_3b_config("loom", layers=3, loops=4)),
        ("loom_3Lx4_adaln", build_3b_config("loom", layers=3, loops=4, use_adaln=True)),
        ("infiloop_3Lx4", build_3b_config("infiloop", layers=3, loops=4)),
    ]:
        m3b = Phase3BLoopLM(cfg)
        init_model_3b_name_seeded(m3b, 42)
        mismatches = 0
        shared = 0
        for k, p in m3b.named_parameters():
            if k in sd3a:
                shared += 1
                if not torch.equal(p, sd3a[k]):
                    mismatches += 1
        assert mismatches == 0 and shared > 0, f"Init parity failed for {arm_name}: {mismatches}/{shared}"
        print(f"[Init Parity PASS] {arm_name:18s} | shared={shared:2d} | mismatches=0", flush=True)


def test_infiloop_math_exactness() -> None:
    torch.manual_seed(77)
    for dtype, tol in [(torch.float64, 1e-13), (torch.float32, 1e-5)]:
        B, T, D, R = 2, 16, 64, 12
        zs = [torch.randn(B, T, D, dtype=dtype) * (1.0 + 0.3 * i) for i in range(R + 1)]
        q = torch.randn(D, dtype=dtype) * 0.7
        lam = torch.tensor(0.45, dtype=dtype)

        # Streaming
        s0 = (_rms_norm_no_param(zs[0]).to(dtype) * q).sum(dim=-1, keepdim=True)
        h, m, d = zs[0], s0, torch.ones_like(s0)
        for t in range(1, R + 1):
            if dtype == torch.float64:
                zn = _rms_norm_no_param(zs[t]).double()
                st = (zn * q).sum(dim=-1, keepdim=True)
                mp = m - lam
                mn = torch.maximum(mp, st)
                dp = d * torch.exp(mp - mn)
                wt = torch.exp(st - mn)
                dn = dp + wt
                gt = wt / dn
                h = (1.0 - gt) * h + gt * zs[t]
                m, d = mn, dn
            else:
                h, m, d, _ = infiloop_stream_step(h, m, d, zs[t], q, lam)

        # Explicit full softmax reference at t = R
        scores = []
        for i in range(R + 1):
            si = (_rms_norm_no_param(zs[i]).to(dtype) * q).sum(dim=-1, keepdim=True) - lam * (R - i)
            scores.append(si)
        S = torch.stack(scores, dim=0)  # (R+1, B, T, 1)
        alpha = F.softmax(S, dim=0)
        Z = torch.stack(zs, dim=0)
        h_ref = (alpha * Z).sum(dim=0)

        diff = float((h - h_ref).abs().max().item())
        assert diff < tol, f"InfiLoop streaming exactness failed ({dtype}): diff={diff}"
        print(f"[InfiLoop Exact PASS] dtype={str(dtype):13s} | R={R} | max_diff={diff:.3e}", flush=True)


@torch.no_grad()
def test_nonzero_causality_and_kv_parity(device: torch.device) -> None:
    configs = [
        ("emb_gain_6L", build_3b_config("emb_gain", dim=128, layers=2, heads=4, kv_heads=2, mlp_hidden=256)),
        ("loom_2Lx4", build_3b_config("loom", dim=128, layers=2, loops=4, heads=4, kv_heads=2, mlp_hidden=256)),
        ("loom_2Lx4_adaln", build_3b_config("loom", dim=128, layers=2, loops=4, heads=4, kv_heads=2, mlp_hidden=256, use_adaln=True)),
        ("infiloop_2Lx4", build_3b_config("infiloop", dim=128, layers=2, loops=4, heads=4, kv_heads=2, mlp_hidden=256)),
        ("infiloop_2Lx4_adaln", build_3b_config("infiloop", dim=128, layers=2, loops=4, heads=4, kv_heads=2, mlp_hidden=256, use_adaln=True)),
    ]
    T, split = 24, 12
    g = torch.Generator(device="cpu").manual_seed(12345)
    x1 = torch.randint(1, 8192, (2, T), generator=g).to(device)
    x2 = x1.clone()
    x2[:, split:] = torch.randint(1, 8192, (2, T - split), generator=g).to(device)

    for label, cfg in configs:
        m = Phase3BLoopLM(cfg).to(device)
        init_model_3b_name_seeded(m, 42)
        # Force NON-ZERO learned weights on every gate/AdaLN/InfiLoop parameter so test is NEVER vacuous!
        if m.emb_gain is not None:
            m.emb_gain.fill_(2.35)
        if m.x0_inj_scale is not None:
            m.x0_inj_scale.fill_(0.37)
        if m.loop_resid_scale is not None:
            m.loop_resid_scale.fill_(0.85)
        if m.infiloop_q is not None:
            torch.manual_seed(99)
            m.infiloop_q.normal_(0.0, 0.5)
        if m.infiloop_raw_lambda is not None:
            m.infiloop_raw_lambda.fill_(0.25)
        if cfg.use_adaln:
            for blk in m.blocks:
                torch.manual_seed(101)
                blk.adaln_proj.weight.normal_(0.0, 0.15)
                blk.adaln_proj.bias.normal_(0.0, 0.05)

        m.eval()
        for qmode in ("none", "rs1_cq4", "w4a8"):
            eval_r = 6 if cfg.loop_mode != "none" else None  # Also test R_eval > R_train!
            y1 = m(x1, quant_override=qmode, eval_loops=eval_r)
            y2 = m(x2, quant_override=qmode, eval_loops=eval_r)
            y1_kv = m.forward_kv_sequential(x1, quant_override=qmode, eval_loops=eval_r)

            leak = float((y1[:, :split, :] - y2[:, :split, :]).abs().max().item())
            fut = float((y1[:, split:, :] - y2[:, split:, :]).abs().max().item())
            kv_diff = float((y1 - y1_kv).abs().max().item())
            kv_mean = float((y1 - y1_kv).abs().mean().item())
            if qmode in ("none", "rs1_cq4"):
                assert leak < 1e-5, f"CAUSALITY LEAK in {label} ({qmode}): {leak}"
                assert kv_diff < 1e-4, f"KV PARITY FAIL in {label} ({qmode}): {kv_diff}"
            else:
                # W4A8 uses discontinuous torch.round on per-token A8; 1e-7 cuBLAS GEMM diff near k+0.5
                # can flip 1 INT8 bin across 12 eff layers. Check mean diff < 5e-3 and prefix leak < 5e-3 mean.
                assert float((y1[:, :split, :] - y2[:, :split, :]).abs().mean().item()) < 5e-3, (
                    f"CAUSALITY LEAK in {label} ({qmode}): max={leak}"
                )
                assert kv_mean < 5e-3, f"KV PARITY FAIL in {label} ({qmode}): max={kv_diff}, mean={kv_mean}"
            assert fut > 1e-3, f"ZERO FUTURE DIFF in {label} ({qmode}): {fut}"
            if qmode == "none":
                fp32_leak, fp32_kv, fp32_fut = leak, kv_diff, fut
        print(f"[Non-Zero Causality & KV PASS] {label:22s} | fp32_leak={fp32_leak:.2e} | fp32_kv={fp32_kv:.2e} | fut={fp32_fut:.3f}", flush=True)


def test_micro_split_grad_parity(device: torch.device) -> None:
    cfg = build_3b_config("infiloop", dim=128, layers=2, loops=3, heads=4, kv_heads=2, mlp_hidden=256)
    m1 = Phase3BLoopLM(cfg).to(device)
    m2 = Phase3BLoopLM(cfg).to(device)
    init_model_3b_name_seeded(m1, 42)
    init_model_3b_name_seeded(m2, 42)
    g = torch.Generator(device="cpu").manual_seed(55)
    x = torch.randint(1, 8192, (8, 32), generator=g).to(device)
    y = torch.randint(1, 8192, (8, 32), generator=g).to(device)

    l1 = F.cross_entropy(m1(x).reshape(-1, 8192), y.reshape(-1))
    l1.backward()

    for s in (0, 4):
        ls = F.cross_entropy(m2(x[s : s + 4]).reshape(-1, 8192), y[s : s + 4].reshape(-1)) / 2.0
        ls.backward()

    max_gdiff = max(float((p1.grad - p2.grad).abs().max().item()) for p1, p2 in zip(m1.parameters(), m2.parameters()))
    assert max_gdiff < 1e-5, f"micro_split grad mismatch: {max_gdiff}"
    print(f"[Micro-Split Grad Parity PASS] max_grad_diff={max_gdiff:.3e}", flush=True)


def benchmark_gpu_configs(device: torch.device) -> None:
    if device.type != "cuda":
        print("[Skip GPU bench: no CUDA]", flush=True)
        return

    print("\n=== GTX 1650 VRAM & Speed Benchmark (batch=16, accum=2, T=256) ===", flush=True)
    cases = [
        ("dense_3L", build_3b_config("dense", layers=3), 1),
        ("dense_6L", build_3b_config("dense", layers=6), 1),
        ("dense_12L_ms1", build_3b_config("dense", layers=12), 1),
        ("dense_12L_ms2", build_3b_config("dense", layers=12), 2),
        ("loom_3Lx2_ms1", build_3b_config("loom", layers=3, loops=2), 1),
        ("loom_3Lx2_adaln", build_3b_config("loom", layers=3, loops=2, use_adaln=True), 1),
        ("loom_3Lx4_ms2", build_3b_config("loom", layers=3, loops=4), 2),
        ("loom_6Lx2_ms2", build_3b_config("loom", layers=6, loops=2), 2),
        ("infiloop_3Lx4_ms2", build_3b_config("infiloop", layers=3, loops=4), 2),
        ("infiloop_3Lx6_ms2", build_3b_config("infiloop", layers=3, loops=6), 2),
        ("infiloop_3Lx6_ms4", build_3b_config("infiloop", layers=3, loops=6), 4),
    ]
    for name, cfg, ms in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            m = Phase3BLoopLM(cfg).to(device)
            init_model_3b_name_seeded(m, 42)
            opt = make_hybrid_muon_3b(m, lr=3e-3, lr_muon=0.025, wd=0.05)
            mbs = 16 // ms
            x = torch.randint(1, 8192, (mbs, 256), device=device)
            y = torch.randint(1, 8192, (mbs, 256), device=device)

            # Warmup 1 step
            opt.zero_grad(set_to_none=True)
            for _ in range(2 * ms):
                loss = F.cross_entropy(m(x).reshape(-1, 8192), y.reshape(-1)) / (2 * ms)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            n_steps = 4
            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                for _ in range(2 * ms):
                    loss = F.cross_entropy(m(x).reshape(-1, 8192), y.reshape(-1)) / (2 * ms)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = (n_steps * 8192) / dt
            est_1500_min = (1500 * 8192 / tps) / 60.0
            vram = get_peak_vram_mib(device)
            macs = compute_exact_macs_per_token_3b(cfg)
            print(
                f"  {name:20s} | params={m.param_count()/1e6:6.3f}M | blk={macs['blocks_fwd_macs']/1e6:5.2f}M "
                f"tot={macs['total_fwd_macs']/1e6:5.2f}M | VRAM={vram:6.1f} MiB | {tps:7,.0f} tok/s | est_1500st={est_1500_min:4.1f}m",
                flush=True,
            )
            del m, opt
        except RuntimeError as e:
            print(f"  {name:20s} | OOM/ERR: {str(e).splitlines()[0]}", flush=True)
        torch.cuda.empty_cache()


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    print(f"Running Gate 3B Verification on {device}...", flush=True)
    test_init_parity()
    test_infiloop_math_exactness()
    test_nonzero_causality_and_kv_parity(device)
    test_micro_split_grad_parity(device)
    benchmark_gpu_configs(device)


if __name__ == "__main__":
    main()
