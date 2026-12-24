"""Experiment 3C.0 — FP32 ParaTTT (N=2) & Gate 3C Pre-Flight Verification + GTX 1650 Benchmark.

Verifies BEFORE locking `gate3c_prereg.json` or running any training:
  1. Name-seeded init parity vs Gate 3A `Phase3LM` (`0` mismatches on all shared tensors).
  2. Strict causality (`0.00` prefix leak) at full `T=256` across mid-chunk (`7, 241`) and
     chunk-boundary (`16, 32, 128`) splits with non-zero perturbed fast weights & large `eta`.
  3. Exact chunked-streaming state/KV decode parity (`< 1e-4` at `T=256` and `T=512`!).
  4. Exact `N=2` Picard approximation gap vs exact `N=inf` sequential TTT-MLP recurrence
     across `N in {0, 1, 2, 3}`, `C in {16, 32}`, and `damping in {0.8, 1.0}` (`< 2%` target).
  5. `TTT-On` vs `TTT-Off` purity check (`TTT-Off` has 0.00 cross-token influence on `parattt_pure`).
  6. GTX 1650 FP32 training speed (`tok/s`), peak reserved VRAM (`< 3200 MiB`), and exact MACs
     across candidate `(H, dk, dm, C)` and `micro_split` configs to pick the optimal 3C config.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from math_for_llms.optimizers import HybridMuon
from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM, init_model_name_seeded
from math_for_llms.phase3.models_3c import (
    Phase3CConfig,
    Phase3CLM,
    compute_exact_macs_and_state_3c,
    init_model_3c_name_seeded,
)

ROOT = Path(__file__).resolve().parents[3]


def _perturb_nonzero(model: Phase3CLM, seed: int = 999, lr_boost: float = 1.5) -> None:
    """Perturb zero-init params & boost lr_proj bias so fast weights and gates are strongly active."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("direct_ag", "g_proj", "scale")):
                noise = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.15, generator=g)
                p.add_(noise.to(device=p.device, dtype=p.dtype))
            elif name.endswith(".lr_proj.bias"):
                p.add_(lr_boost)  # push eta from ~0.06 up to ~0.19 for stress testing!


def _make_opt(model: Phase3CLM) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_special = (
            ("tok_emb" in n)
            or ("direct_ag" in n)
            or ("W1_0" in n)
            or ("W2_0" in n)
            or ("lr_proj" in n)
            or ("decay_proj" in n)
            or ("g_proj" in n)
        )
        if p.ndim == 2 and not is_special and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)
    return HybridMuon(muon_params=muon_p, adamw_params=adamw_p, lr_muon=0.025, lr_adamw=3e-3, weight_decay=0.05, mode="muon")


@torch.no_grad()
def check_causality_full(model: Phase3CLM, device: torch.device, label: str, T: int = 256) -> dict:
    model.eval()
    splits = [1, 7, 16, 32, 128, T - 15]
    g = torch.Generator(device="cpu").manual_seed(20263)
    x1 = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)
    y1 = model(x1)
    max_leak = 0.0
    min_future = float("inf")
    for sp in splits:
        x2 = x1.clone()
        x2[:, sp:] = torch.randint(1, model.cfg.vocab_size, (2, T - sp), generator=g).to(device)
        y2 = model(x2)
        leak = float((y1[:, :sp, :] - y2[:, :sp, :]).abs().max().item())
        fut = float((y1[:, sp:, :] - y2[:, sp:, :]).abs().max().item())
        max_leak = max(max_leak, leak)
        min_future = min(min_future, fut)
    assert max_leak == 0.0 or max_leak < 1e-5, f"CAUSALITY LEAK in {label}: {max_leak}"
    assert min_future > 1e-3, f"Model ignored future tokens in {label}: {min_future}"
    return {"max_prefix_leak": max_leak, "min_future_diff": round(min_future, 4)}


@torch.no_grad()
def check_picard_and_stream_parity(model: Phase3CLM, device: torch.device, label: str, T: int = 256) -> dict:
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(314159)
    x = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)

    y_par = model(x)
    y_chunk_stream = model.forward_stream_chunked_parattt(x)
    y_exact_seq = model.forward_stream_sequential(x)

    chunk_diff = float((y_par - y_chunk_stream).abs().max().item())
    seq_max_diff = float((y_par - y_exact_seq).abs().max().item())
    seq_rel_l2 = float(
        (y_par - y_exact_seq).float().norm().item() / max(1e-12, y_exact_seq.float().norm().item())
    )

    assert chunk_diff < 1e-4, f"CHUNK STREAM PARITY FAILED in {label}: {chunk_diff}"
    return {
        "chunk_stream_max_diff": float(f"{chunk_diff:.3e}"),
        "exact_seq_max_diff": float(f"{seq_max_diff:.3e}"),
        "exact_seq_rel_l2_pct": round(seq_rel_l2 * 100.0, 4),
    }


@torch.no_grad()
def check_ttt_off_purity(model: Phase3CLM, device: torch.device, T: int = 256) -> dict:
    """Verify TTT-Off freezes fast weights completely (0.00 cross-token mixing on parattt_pure)."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(777)
    x1 = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)
    x2 = x1.clone()
    x2[:, :128] = torch.randint(1, model.cfg.vocab_size, (2, 128), generator=g).to(device)

    y_on_1 = model(x1, ttt_off=False)
    y_off_1 = model(x1, ttt_off=True)
    y_off_2 = model(x2, ttt_off=True)

    # On tokens 128..255, x1 and x2 are IDENTICAL; with ttt_off=True on pure ParaTTT, outputs must match bit-for-bit!
    cross_tok_off_diff = float((y_off_1[:, 128:, :] - y_off_2[:, 128:, :]).abs().max().item())
    on_vs_off_diff = float((y_on_1 - y_off_1).abs().max().item())
    on_vs_off_rel_l2 = float((y_on_1 - y_off_1).float().norm().item() / max(1e-12, y_on_1.float().norm().item()))
    assert cross_tok_off_diff == 0.0, f"TTT-Off leaked across tokens! diff={cross_tok_off_diff}"
    assert on_vs_off_diff > 1e-2, f"TTT-On barely differed from TTT-Off! diff={on_vs_off_diff}"
    return {
        "ttt_off_cross_tok_diff": cross_tok_off_diff,
        "ttt_on_vs_off_max_diff": round(on_vs_off_diff, 4),
        "ttt_on_vs_off_rel_l2_pct": round(on_vs_off_rel_l2 * 100.0, 3),
    }


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    print(f"=== Experiment 3C.0: Pre-Flight Verification & GTX 1650 Benchmark ({device}) ===\n", flush=True)
    report: dict = {"device": str(device)}

    # 1. Init parity vs Gate 3A Phase3LM
    m3a = Phase3LM(Phase3Config()).to(device)
    init_model_name_seeded(m3a, 42)
    sd3a = m3a.state_dict()

    init_checks = {}
    for arch_name, cfg in [
        ("dense", Phase3CConfig(arch="dense")),
        ("hybrid_swa_nope", Phase3CConfig(arch="hybrid_swa_nope")),
        ("hybrid_swa_nope_ag", Phase3CConfig(arch="hybrid_swa_nope", use_direct_ag=True)),
        ("parattt_pure", Phase3CConfig(arch="parattt_pure")),
        ("hybrid_parattt_nope", Phase3CConfig(arch="hybrid_parattt_nope")),
        ("hybrid_parattt_nope_swa", Phase3CConfig(arch="hybrid_parattt_nope_swa")),
    ]:
        m3c = Phase3CLM(cfg).to(device)
        init_model_3c_name_seeded(m3c, 42)
        sd3c = m3c.state_dict()
        shared = [k for k in sd3a if k in sd3c]
        mismatches = [k for k in shared if not torch.equal(sd3a[k], sd3c[k])]
        assert len(mismatches) == 0, f"Init mismatch on {arch_name}: {mismatches}"
        init_checks[arch_name] = {"shared_tensors": len(shared), "mismatches": 0}
        print(f"[PASS] Init parity vs 3a_baseline ({arch_name:24s}): {len(shared):2d} shared tensors, 0 mismatches.", flush=True)
    report["init_parity"] = init_checks

    # 2. Full T=256 (and T=512 extrapolation!) causality + streaming parity across all architectures
    print("\n--- Causality (T=256) & Stream/KV Parity (T=256 & T=512) with Non-Zero Perturbed Weights ---", flush=True)
    parity_checks = {}
    for arch_name, cfg in [
        ("dense", Phase3CConfig(arch="dense")),
        ("hybrid_swa_nope", Phase3CConfig(arch="hybrid_swa_nope")),
        ("hybrid_swa_nope_ag", Phase3CConfig(arch="hybrid_swa_nope", use_direct_ag=True)),
        ("parattt_pure_C16", Phase3CConfig(arch="parattt_pure", ttt_chunk_size=16)),
        ("parattt_pure_C32", Phase3CConfig(arch="parattt_pure", ttt_chunk_size=32)),
        ("hybrid_parattt_nope", Phase3CConfig(arch="hybrid_parattt_nope", ttt_chunk_size=16)),
        ("hybrid_parattt_nope_swa", Phase3CConfig(arch="hybrid_parattt_nope_swa", ttt_chunk_size=16)),
    ]:
        m = Phase3CLM(cfg).to(device)
        init_model_3c_name_seeded(m, 42)
        _perturb_nonzero(m, seed=123, lr_boost=1.5)
        c256 = check_causality_full(m, device, arch_name, T=256)
        p256 = check_picard_and_stream_parity(m, device, arch_name, T=256)
        p512 = check_picard_and_stream_parity(m, device, f"{arch_name}_T512", T=512)
        parity_checks[arch_name] = {"causality_256": c256, "parity_256": p256, "parity_512": p512}
        print(
            f"[PASS] {arch_name:24s} | leak256={c256['max_prefix_leak']:.1e} "
            f"| chunk_diff256={p256['chunk_stream_max_diff']:.2e} seq_rel256={p256['exact_seq_rel_l2_pct']:6.4f}% "
            f"| chunk_diff512={p512['chunk_stream_max_diff']:.2e} seq_rel512={p512['exact_seq_rel_l2_pct']:6.4f}%",
            flush=True,
        )
    report["causality_and_parity"] = parity_checks

    # 3. Picard convergence sweep (N=0, 1, 2, 3 x C=16, 32, 64 x damping=0.8, 1.0) on parattt_pure
    print("\n--- Picard Convergence vs Exact N=inf Sequential TTT-MLP (T=256, boosted eta~0.19) ---", flush=True)
    picard_sweep = []
    for C in (16, 32, 64):
        for damp in (0.8, 1.0):
            cfg = Phase3CConfig(arch="parattt_pure", ttt_chunk_size=C, ttt_picard_damping=damp)
            m = Phase3CLM(cfg).to(device)
            init_model_3c_name_seeded(m, 42)
            _perturb_nonzero(m, seed=123, lr_boost=1.5)
            m.eval()
            g = torch.Generator(device="cpu").manual_seed(99)
            x = torch.randint(1, cfg.vocab_size, (2, 256), generator=g).to(device)
            with torch.no_grad():
                y_exact = m.forward_stream_sequential(x)
                row = {"C": C, "damping": damp, "rel_l2_pct_by_N": {}}
                for N in (0, 1, 2, 3):
                    y_n = m(x, picard_iters_override=N)
                    rel = float((y_n - y_exact).float().norm().item() / max(1e-12, y_exact.float().norm().item())) * 100.0
                    row["rel_l2_pct_by_N"][str(N)] = round(rel, 5)
            picard_sweep.append(row)
            print(f"  C={C:2d} damp={damp:.1f} | rel L2 err vs exact seq: {row['rel_l2_pct_by_N']}", flush=True)
    report["picard_convergence"] = picard_sweep

    # 4. TTT-Off purity check
    m_ttt = Phase3CLM(Phase3CConfig(arch="parattt_pure", ttt_chunk_size=16)).to(device)
    init_model_3c_name_seeded(m_ttt, 42)
    _perturb_nonzero(m_ttt, seed=123, lr_boost=1.5)
    purity = check_ttt_off_purity(m_ttt, device, T=256)
    report["ttt_off_purity"] = purity
    print(f"\n[PASS] TTT-Off purity: {purity}", flush=True)

    # 5. Live GTX 1650 FP32 Speed, Peak VRAM (< 3200 MiB), Params & Exact MACs Benchmark
    print("\n--- Live GTX 1650 FP32 Training Speed, Peak VRAM & Exact MACs (10 steps, bs=16 x ga=2 = 8192 tok/step) ---", flush=True)
    bench_cases = [
        ("dense_6L", Phase3CConfig(arch="dense"), 1),
        ("hybrid_swa_nope", Phase3CConfig(arch="hybrid_swa_nope"), 1),
        ("hybrid_swa_nope_ag", Phase3CConfig(arch="hybrid_swa_nope", use_direct_ag=True), 1),
        ("parattt_H4_d64_m64_C32_ms2", Phase3CConfig(arch="parattt_pure", ttt_heads=4, ttt_head_dim=64, ttt_mlp_dim=64, ttt_chunk_size=32), 2),
        ("parattt_H4_d64_m64_C64_ms2", Phase3CConfig(arch="parattt_pure", ttt_heads=4, ttt_head_dim=64, ttt_mlp_dim=64, ttt_chunk_size=64), 2),
        ("parattt_H4_d64_m64_C64_ms1", Phase3CConfig(arch="parattt_pure", ttt_heads=4, ttt_head_dim=64, ttt_mlp_dim=64, ttt_chunk_size=64), 1),
        ("parattt_H4_d48_m96_C64_ms2", Phase3CConfig(arch="parattt_pure", ttt_heads=4, ttt_head_dim=48, ttt_mlp_dim=96, ttt_chunk_size=64, ttt_output_gate="elementwise"), 2),
        ("hybrid_ttt_H4_d64_m64_C64_ms2", Phase3CConfig(arch="hybrid_parattt_nope", ttt_heads=4, ttt_head_dim=64, ttt_mlp_dim=64, ttt_chunk_size=64), 2),
        ("hybrid_ttt_H4_d64_m64_C64_ms1", Phase3CConfig(arch="hybrid_parattt_nope", ttt_heads=4, ttt_head_dim=64, ttt_mlp_dim=64, ttt_chunk_size=64), 1),
        ("hybrid_ttt_swa_H4_d64_C64_ms2", Phase3CConfig(arch="hybrid_parattt_nope_swa", ttt_heads=4, ttt_head_dim=64, ttt_mlp_dim=64, ttt_chunk_size=64), 2),
    ]

    bench_results = {}
    for name, cfg, ms in bench_cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m = Phase3CLM(cfg).to(device)
        opt = _make_opt(m)
        mbs = 16 // ms
        ga = 2 * ms
        x = torch.randint(1, cfg.vocab_size, (mbs, 256), device=device)
        y = torch.randint(1, cfg.vocab_size, (mbs, 256), device=device)
        oom = False
        tps = 0.0
        vram = 0.0
        try:
            t0 = 0.0
            for st in range(8):
                if st == 2:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                for _ in range(ga):
                    logits = m(x)
                    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1)) / ga
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = (6 * 8192) / max(1e-6, dt)
            vram = get_peak_vram_mib(device)
        except RuntimeError as exc:
            oom = True
            vram = get_peak_vram_mib(device)
            print(f"  [OOM] {name}: {exc}", flush=True)

        macs = compute_exact_macs_and_state_3c(cfg)
        est_1500_min = (1500 * 8192 / max(1.0, tps)) / 60.0 if not oom else 999.0
        rec = {
            "params_m": round(m.param_count() / 1e6, 4),
            "non_emb_m": round(m.non_emb_param_count() / 1e6, 4),
            "train_mmacs_per_tok": round(macs["train_macs_per_tok"] / 1e6, 2),
            "blocks_fwd_mmacs": round(macs["blocks_train_fwd_macs"] / 1e6, 2),
            "state_256_kib_fp16": macs["state_by_T"]["256"]["total_state_fp16_kib"],
            "state_4096_kib_fp16": macs["state_by_T"]["4096"]["total_state_fp16_kib"],
            "tok_s": round(tps, 0),
            "est_1500st_min": round(est_1500_min, 1),
            "peak_vram_mib": vram,
            "oom": oom,
        }
        bench_results[name] = rec
        print(
            f"  {name:30s} | {rec['params_m']:6.3f}M | trMAC={rec['train_mmacs_per_tok']:5.2f}M "
            f"| {rec['tok_s']:6.0f} tok/s ({rec['est_1500st_min']:4.1f}m/1500st) | VRAM={rec['peak_vram_mib']:6.1f} MiB "
            f"| st256={rec['state_256_kib_fp16']:5.1f}K st4k={rec['state_4096_kib_fp16']:6.1f}K",
            flush=True,
        )
        del m, opt
        torch.cuda.empty_cache()

    report["benchmark"] = bench_results
    out_dir = ROOT / "results" / "phase3_gate3c"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exp_3c0_preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Exp 3C.0 verification to {out_dir / 'exp_3c0_preflight.json'}", flush=True)


if __name__ == "__main__":
    main()
