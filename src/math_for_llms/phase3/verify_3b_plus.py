"""Comprehensive Gate 3B+ Pre-Flight Verification & GTX 1650 Speed/VRAM Benchmark.

Verifies BEFORE running any GPU training:
  1. Name-seeded init parity vs Gate 3B / Gate 3A (`0` mismatches on all shared tensors)
  2. Strict causality (`0.00` prefix leak) & parallel == KV-cached sequential decode parity (<1e-4)
     with NON-ZERO perturbed loop/gate/memory/FLM/AdaLN weights across EVERY Gate 3B+ architecture
  3. Bit-exact AdaLN folding (<1e-5) on `dense+adaln` and `loom+adaln`
  4. Real checkpoint load parity (`3b_dense_6L_adaln_s42.pt` -> `Phase3BPlusLM` diff == 0.0)
  5. Exact MACs, iso-train-FLOP step calculations, VRAM ceiling (<3200 MiB), and throughput estimates
     on GTX 1650 across all Gate 3B+ configurations (including `SRP R=4` and High-TPP `dim=160, 4L`)!
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail
from math_for_llms.phase3.models_3b import Phase3BConfig, Phase3BLoopLM, init_model_3b_name_seeded
from math_for_llms.phase3.models_3b_plus import (
    Phase3BPlusConfig,
    Phase3BPlusLM,
    benchmark_kv_decode_latency_3b_plus,
    compute_exact_macs_per_token_3b_plus,
    init_model_3b_plus_name_seeded,
)
from math_for_llms.phase3.train_3b_plus import (
    make_hybrid_muon_3b_plus,
    verify_causality_and_kv_parity_3b_plus,
    verify_folded_export,
)

ROOT = Path(__file__).resolve().parents[3]


def _perturb_nonzero(model: Phase3BPlusLM, seed: int = 999) -> None:
    """Perturb zero-init params so causality & KV-decode tests exercise non-trivial active weights!"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("adaln_proj", "direct_ag", "flm_gate", "scale", "x0_inj", "loop_resid")):
                noise = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.15, generator=g)
                p.add_(noise.to(device=p.device, dtype=p.dtype))


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    print(f"=== Gate 3B+ Pre-Flight Verification on {device} ===\n", flush=True)

    # 1. Name-seeded init parity vs Gate 3B Phase3BLoopLM
    m3b = Phase3BLoopLM(Phase3BConfig(layers=6, loops=1, loop_mode="none", use_adaln=True)).to(device)
    init_model_3b_name_seeded(m3b, 42)
    m3bp = Phase3BPlusLM(Phase3BPlusConfig(layers=6, loops=1, arch="dense", use_adaln=True)).to(device)
    init_model_3b_plus_name_seeded(m3bp, 42)
    sd3b = m3b.state_dict()
    sd3bp = m3bp.state_dict()
    shared = [k for k in sd3b if k in sd3bp]
    mismatches = [k for k in shared if not torch.equal(sd3b[k], sd3bp[k])]
    assert len(mismatches) == 0, f"Init mismatches: {mismatches}"
    print(f"[PASS] Init parity vs Gate 3B: {len(shared)} shared tensors, 0 mismatches.", flush=True)

    # 2. Cross-codebase checkpoint load check on real 3b_dense_6L_adaln_s42.pt
    ckpt_p = ROOT / "results" / "phase3_gate3b" / "ckpts" / "3b_dense_6L_adaln_s42.pt"
    if ckpt_p.exists():
        ck = torch.load(str(ckpt_p), map_location=device, weights_only=True)
        m3b.load_state_dict(ck["state_dict"], strict=True)
        m3bp.load_state_dict(ck["state_dict"], strict=True)
        m3b.eval()
        m3bp.eval()
        x = torch.randint(1, 8192, (2, 32), device=device)
        with torch.no_grad():
            diff = float((m3b(x) - m3bp(x)).abs().max().item())
        assert diff == 0.0, f"Cross-codebase logit diff = {diff}"
        folded, fstat = verify_folded_export(m3bp, device, label="real_3b_dense_6L_adaln_s42")
        print(f"[PASS] Real ckpt 3b_dense_6L_adaln_s42 parity diff={diff} | folded={fstat}", flush=True)

    # 3. Causality + KV-decode parity + Folding on EVERY Gate 3B+ architecture with NON-ZERO weights
    configs = [
        ("dense_6L_adaln", Phase3BPlusConfig(arch="dense", layers=6, loops=1, use_adaln=True)),
        ("dense_6L_direct_ag", Phase3BPlusConfig(arch="dense", layers=6, loops=1, use_direct_ag=True)),
        ("clr_1_4x2_1", Phase3BPlusConfig(arch="clr", layers=6, loops=2, prelude_layers=1, coda_layers=1)),
        ("srp_1_4x2_1", Phase3BPlusConfig(arch="srp", layers=6, loops=2, prelude_layers=1, coda_layers=1)),
        ("srp_1_4x4_1", Phase3BPlusConfig(arch="srp", layers=6, loops=4, prelude_layers=1, coda_layers=1)),
        ("umolt_3x2_3", Phase3BPlusConfig(arch="umolt", layers=6, loops=2, umolt_enc_layers=3)),
        ("loom_3Lx3_adaln", Phase3BPlusConfig(arch="loom", layers=3, loops=3, use_adaln=True)),
        ("flm_3Lx2_adaln", Phase3BPlusConfig(arch="flm", layers=3, loops=2, use_adaln=True, flm_base="loom")),
        ("htpp_dense_4L", Phase3BPlusConfig(arch="dense", dim=160, layers=4, loops=1, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448)),
        ("htpp_loom_4Lx2", Phase3BPlusConfig(arch="loom", dim=160, layers=4, loops=2, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, use_adaln=True)),
        ("htpp_srp_1_2x3_1", Phase3BPlusConfig(arch="srp", dim=160, layers=4, loops=3, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, prelude_layers=1, coda_layers=1)),
        ("htpp_umolt_2x2_2", Phase3BPlusConfig(arch="umolt", dim=160, layers=4, loops=2, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, umolt_enc_layers=2)),
    ]

    print("\n--- Non-Zero Causality, KV-Decode Parity & Exact MACs ---", flush=True)
    for name, cfg in configs:
        m = Phase3BPlusLM(cfg).to(device)
        init_model_3b_plus_name_seeded(m, 42)
        _perturb_nonzero(m, seed=123)
        v = verify_causality_and_kv_parity_3b_plus(m, device, label=name)
        fold_str = ""
        if cfg.use_adaln:
            fm, fs = verify_folded_export(m, device, label=name)
            fold_str = f" | fold={fs['max_fold_diff_fp32']:.2e}"
        macs = compute_exact_macs_per_token_3b_plus(cfg, folded=cfg.use_adaln)
        print(
            f"[PASS] {name:18s} | params={m.param_count()/1e6:6.3f}M (ne={m.non_emb_param_count()/1e6:5.3f}M) "
            f"| eff={macs['effective_layers']:4.0f}L | blk={macs['blocks_fwd_macs']/1e6:5.2f}M "
            f"| tr={macs['train_macs_per_tok']/1e6:5.2f}M | kv={int(macs['kv_bytes_per_tok_fp16']):5d}B "
            f"| leak={v['max_prefix_leak']:.1e} kv_diff={v['max_kv_decode_diff']:.2e}{fold_str}",
            flush=True,
        )

    # 4. Exact Iso-Train-FLOP step calculations
    m_6l = compute_exact_macs_per_token_3b_plus(Phase3BPlusConfig(arch="dense", layers=6, loops=1))
    m_10l = compute_exact_macs_per_token_3b_plus(Phase3BPlusConfig(arch="clr", layers=6, loops=2))
    iso_10l_steps = round(1500 * m_10l["train_macs_per_tok"] / m_6l["train_macs_per_tok"])

    m_h4l = compute_exact_macs_per_token_3b_plus(Phase3BPlusConfig(arch="dense", dim=160, layers=4, loops=1, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448))
    m_h8l = compute_exact_macs_per_token_3b_plus(Phase3BPlusConfig(arch="srp", dim=160, layers=4, loops=3, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, prelude_layers=1, coda_layers=1))
    iso_htpp_steps = round(5859 * m_h8l["train_macs_per_tok"] / m_h4l["train_macs_per_tok"])
    print(f"\n[Exact Iso-Train-FLOP] 6L matching 1500st of 1+4x2+1 (10L): {iso_10l_steps} steps", flush=True)
    print(f"[Exact Iso-Train-FLOP] 4L d160 matching 5859st of 8L eff:   {iso_htpp_steps} steps", flush=True)

    # 5. Live GTX 1650 Decode Latency Preview (6L vs CLR R=2 vs SRP R=2 vs SRP R=4) + Train VRAM/Speed Dry Run
    print("\n--- Live Decode Latency Preview (GPU seq=64) ---", flush=True)
    for name, cfg in [
        ("dense_6L", Phase3BPlusConfig(arch="dense", layers=6, loops=1)),
        ("clr_1_4x2_1", Phase3BPlusConfig(arch="clr", layers=6, loops=2)),
        ("srp_1_4x2_1", Phase3BPlusConfig(arch="srp", layers=6, loops=2)),
        ("srp_1_4x4_1", Phase3BPlusConfig(arch="srp", layers=6, loops=4)),
        ("umolt_3x2_3", Phase3BPlusConfig(arch="umolt", layers=6, loops=2, umolt_enc_layers=3)),
        ("loom_3Lx3_folded", Phase3BPlusConfig(arch="loom", layers=3, loops=3, use_adaln=True)),
        ("flm_3Lx2_folded", Phase3BPlusConfig(arch="flm", layers=3, loops=2, use_adaln=True)),
    ]:
        m = Phase3BPlusLM(cfg).to(device).eval()
        if cfg.use_adaln:
            m = m.fold_adaln_to_static().to(device).eval()
        lat = benchmark_kv_decode_latency_3b_plus(m, device, seq_len=64, warmup_toks=8, repeats=3)
        print(f"  {name:18s} | {lat['ms_per_tok']:6.3f} ms/tok ({lat['tok_per_s']:6.1f} tok/s)", flush=True)

    print("\n--- Live GTX 1650 Train Speed & Peak VRAM Dry Run (10 steps) ---", flush=True)
    bench_cases = [
        ("srp_1_4x4_1_ms4", Phase3BPlusConfig(arch="srp", layers=6, loops=4), 16, 2, 4),
        ("clr_1_4x2_1_ms2", Phase3BPlusConfig(arch="clr", layers=6, loops=2), 16, 2, 2),
        ("umolt_3x2_3_ms2", Phase3BPlusConfig(arch="umolt", layers=6, loops=2, umolt_enc_layers=3), 16, 2, 2),
        ("flm_3Lx2_ms2", Phase3BPlusConfig(arch="flm", layers=3, loops=2, use_adaln=True), 16, 2, 2),
        ("htpp_dense_4L", Phase3BPlusConfig(arch="dense", dim=160, layers=4, loops=1, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448), 32, 1, 1),
        ("htpp_srp_1_2x3_1", Phase3BPlusConfig(arch="srp", dim=160, layers=4, loops=3, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, prelude_layers=1, coda_layers=1), 32, 1, 1),
        ("htpp_loom_4Lx2", Phase3BPlusConfig(arch="loom", dim=160, layers=4, loops=2, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, use_adaln=True), 32, 1, 1),
        ("htpp_umolt_2x2_2", Phase3BPlusConfig(arch="umolt", dim=160, layers=4, loops=2, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, umolt_enc_layers=2), 32, 1, 1),
    ]
    for name, cfg, bs, ga, ms in bench_cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m = Phase3BPlusLM(cfg).to(device)
        opt = make_hybrid_muon_3b_plus(m, lr=3e-3, lr_muon=0.025, wd=0.05)
        mbs = bs // ms
        x = torch.randint(1, 8192, (mbs, 256), device=device)
        y = torch.randint(1, 8192, (mbs, 256), device=device)
        # 2 warmup + 8 timed steps
        t0 = 0.0
        for st in range(10):
            if st == 2:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for _ in range(ga * ms):
                if cfg.arch == "umolt":
                    out, aux = m(x, return_aux=True)
                    loss = 0.5 * (F.cross_entropy(out.reshape(-1, 8192), y.reshape(-1)) + F.cross_entropy(aux["logits_loop1"].reshape(-1, 8192), y.reshape(-1))) / (ga * ms)
                elif cfg.arch == "flm":
                    out = m(x)
                    loss = F.nll_loss(out.reshape(-1, 8192), y.reshape(-1)) / (ga * ms)
                else:
                    out = m(x)
                    loss = F.cross_entropy(out.reshape(-1, 8192), y.reshape(-1)) / (ga * ms)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = (8 * bs * ga * 256) / max(1e-6, dt)
        vram = get_peak_vram_mib(device)
        assert vram < 3200.0, f"VRAM breach on {name}: {vram} MiB"
        min_1500 = (1500 * bs * ga * 256 / tps) / 60.0
        min_5859 = (5859 * bs * ga * 256 / tps) / 60.0
        eta = f"1500st={min_1500:.1f}m" if cfg.dim == 384 else f"5859st={min_5859:.1f}m"
        print(f"  {name:18s} | {tps:7,.0f} tok/s | VRAM={vram:6.1f} MiB | {eta}", flush=True)
        del m, opt


if __name__ == "__main__":
    main()
