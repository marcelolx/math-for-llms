"""Gate 3D Pre-Flight Verification, MPS Speed/Memory Probe & Engram Optimizer Pilot.

Verifies BEFORE locking `gate3d_prereg.json` or running any confirmatory training:
  1. Bit-identical init parity vs `Phase3LM` (68/68 shared tensors) and `Phase3BPlusLM` `direct_ag` (74/74)
  2. Exact CPU == MPS bit-identity of causal N-gram hash indices + collision uniformity check
  3. Exact bit-identity of row-local INT8/INT4 quantization on retrieved rows vs full-table quantization
  4. Strict 0.00 causal prefix leak at FULL T=256 (splits {1,3,17,128,255}) & <1e-4 streaming KV+N-gram+conv
     decode parity (both on-device MPS AND real CPU host-RAM table offload) with NON-ZERO weights
  5. Exact active MACs, external table bytes, and iso-train-FLOP step calculations
  6. MPS training throughput/memory benchmark across all Gate 3D arms (6L + High-TPP 4L d=160)
  7. Quick 200-step pre-flight optimizer check (`engram_wd=0.0` vs `0.01`, `engram_proj_opt=adamw` vs `muon`)
     to pick the cleanest training recipe BEFORE locking `gate3d_prereg.json`!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import (
    eval_val_full,
    get_peak_vram_mib,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM, init_model_name_seeded
from math_for_llms.phase3.models_3b_plus import (
    Phase3BPlusConfig,
    Phase3BPlusLM,
    init_model_3b_plus_name_seeded,
)
from math_for_llms.phase3.models_3d import (
    Phase3DConfig,
    Phase3DLM,
    _hash_primes_for_slot,
    benchmark_decode_3d,
    compute_causal_ngram_indices,
    compute_exact_accounting_3d,
    init_model_3d_name_seeded,
    quantize_row_sym_int,
)
from math_for_llms.phase3.train_3d import (
    cosine_lr_mult,
    get_batch_np,
    make_hybrid_muon_3d,
    verify_causality_and_decode_parity_3d,
)


def _perturb_nonzero_3d(model: Phase3DLM, seed: int = 999) -> None:
    """Perturb zero-init params so causality & streaming decode tests exercise non-trivial active weights!"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("direct_ag", "conv_weight", "out_scale", "gate_bias", ".scale")):
                noise = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.2, generator=g)
                p.add_(noise.to(device=p.device, dtype=p.dtype))


def run_unit_checks(device: torch.device) -> None:
    print(f"=== 1. Gate 3D Init Parity, Hash Parity & Quantization Checks on {device} ===", flush=True)

    # 1a. Init parity vs Gate 3A Phase3LM
    m3a = Phase3LM(Phase3Config()).to(device)
    init_model_name_seeded(m3a, 42)
    m3d_base = Phase3DLM(Phase3DConfig()).to(device)
    init_model_3d_name_seeded(m3d_base, 42)
    sd3a, sd3d = m3a.state_dict(), m3d_base.state_dict()
    shared_3a = [k for k in sd3a if k in sd3d]
    mis_3a = [k for k in shared_3a if not torch.equal(sd3a[k], sd3d[k])]
    assert len(mis_3a) == 0, f"3A init mismatches: {mis_3a}"
    print(f"[PASS] Init parity vs Phase3LM (3A): {len(shared_3a)}/{len(sd3a)} shared tensors, 0 mismatches.", flush=True)

    # 1b. Init parity vs Gate 3B+ Phase3BPlusLM (direct_ag)
    m3bp = Phase3BPlusLM(Phase3BPlusConfig(arch="dense", use_direct_ag=True)).to(device)
    init_model_3b_plus_name_seeded(m3bp, 42)
    m3d_ag = Phase3DLM(Phase3DConfig(use_direct_ag=True, use_engram=True)).to(device)
    init_model_3d_name_seeded(m3d_ag, 42)
    sd3bp, sd3dag = m3bp.state_dict(), m3d_ag.state_dict()
    shared_3bp = [k for k in sd3bp if k in sd3dag]
    mis_3bp = [k for k in shared_3bp if not torch.equal(sd3bp[k], sd3dag[k])]
    assert len(mis_3bp) == 0, f"3B+ init mismatches: {mis_3bp}"
    print(f"[PASS] Init parity vs Phase3BPlusLM (direct_ag): {len(shared_3bp)}/{len(sd3bp)} shared tensors, 0 mismatches.", flush=True)

    # 1c. Step-0 exact baseline parity (zero-init out_scale => Engram step-0 == baseline bit-for-bit!)
    x0 = torch.randint(1, 8192, (2, 64), device=device)
    m3d_eng = Phase3DLM(Phase3DConfig(use_engram=True)).to(device)
    init_model_3d_name_seeded(m3d_eng, 42)
    m3d_base.eval()
    m3d_eng.eval()
    with torch.no_grad():
        diff_step0 = float((m3d_base(x0) - m3d_eng(x0)).abs().max().item())
    assert diff_step0 == 0.0, f"Step-0 Engram != baseline: diff={diff_step0}"
    print(f"[PASS] Step-0 zero-init parity (Engram vs Baseline): max_diff={diff_step0:.1e}", flush=True)

    # 1d. CPU == MPS hash index bit-identity & uniformity
    g = torch.Generator(device="cpu").manual_seed(777)
    tok_cpu = torch.randint(0, 8192, (8, 256), generator=g, dtype=torch.int64)
    tok_dev = tok_cpu.to(device)
    for order in (2, 3, 4):
        mults, off = _hash_primes_for_slot(1, order, 0)
        idx_cpu = compute_causal_ngram_indices(tok_cpu, order, mults, off, 65536, 8192)
        idx_dev = compute_causal_ngram_indices(tok_dev, order, mults, off, 65536, 8192).cpu()
        assert torch.equal(idx_cpu, idx_dev), f"Hash CPU!=MPS mismatch for order={order}"
        n_uniq = int(torch.unique(idx_cpu).numel())
        print(f"[PASS] Hash CPU=={device.type} exact (order={order}): unique={n_uniq}/{idx_cpu.numel()} in [0, 65535]", flush=True)

    # 1e. Row-local INT8/INT4 retrieved quant == full-table quant bit-identity
    tab = torch.randn(4096, 32, device=device) * 0.05
    idx = torch.randint(0, 4096, (4, 64), device=device)
    for bits in (8, 4):
        q_full = F.embedding(idx, quantize_row_sym_int(tab, bits=bits))
        q_local = quantize_row_sym_int(F.embedding(idx, tab), bits=bits)
        assert torch.equal(q_full, q_local), f"Row-local INT{bits} != full-table INT{bits}"
    print("[PASS] Row-local INT8 & INT4 retrieved quantization == full-table quantization (bit-exact).", flush=True)

    # 2. Full T=256 causality + streaming KV+N-gram+conv decode parity (on-device + CPU offload) with NON-ZERO weights
    print("\n=== 2. Non-Zero Full T=256 Causality, Streaming Decode Parity & Exact Accounting ===", flush=True)
    arms = [
        ("mps_baseline", Phase3DConfig()),
        ("mps_direct_ag", Phase3DConfig(use_direct_ag=True)),
        ("engram_narrow", Phase3DConfig(use_engram=True, engram_num_rows=65536, engram_table_dim=32)),
        ("engram_wide", Phase3DConfig(use_engram=True, engram_num_rows=16384, engram_table_dim=128)),
        ("engram_large", Phase3DConfig(use_engram=True, engram_num_rows=262144, engram_table_dim=32)),
        ("engram_narrow_ag", Phase3DConfig(use_direct_ag=True, use_engram=True, engram_num_rows=65536, engram_table_dim=32)),
        ("htpp_dense_4L", Phase3DConfig(dim=160, layers=4, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448)),
        ("htpp_engram_nar", Phase3DConfig(dim=160, layers=4, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, use_engram=True, engram_num_rows=65536, engram_table_dim=32)),
    ]

    accts = {}
    for name, cfg in arms:
        m = Phase3DLM(cfg).to(device)
        init_model_3d_name_seeded(m, 42)
        _perturb_nonzero_3d(m, seed=123)
        v = verify_causality_and_decode_parity_3d(m, device, label=name, seq_len=256, check_cpu_offload=True)
        ac = compute_exact_accounting_3d(cfg)
        accts[name] = ac
        print(
            f"[PASS] {name:16s} | act={m.active_param_count()/1e6:6.3f}M tab={m.engram_table_param_count()/1e6:6.3f}M "
            f"(I8={ac['engram_table_mib_int8']:5.2f}M I4={ac['engram_table_mib_int4']:5.2f}M) "
            f"| fwd={ac['total_fwd_macs']/1e6:5.2f}M (+{ac['engram_mac_overhead_pct']:4.2f}%) "
            f"| leak={v['max_prefix_leak']:.1e} kv={v['max_kv_decode_diff']:.2e} off={v['max_cpu_offload_decode_diff']:.2e}",
            flush=True,
        )
        del m

    # Exact iso-train-FLOP steps
    iso_narrow_st = round(1500 * accts["engram_narrow"]["train_macs_per_tok"] / accts["mps_baseline"]["train_macs_per_tok"])
    iso_wide_st = round(1500 * accts["engram_wide"]["train_macs_per_tok"] / accts["mps_baseline"]["train_macs_per_tok"])
    iso_htpp_st = round(5859 * accts["htpp_engram_nar"]["train_macs_per_tok"] / accts["htpp_dense_4L"]["train_macs_per_tok"])
    print(f"\n[Exact Iso-Train-FLOP Steps]", flush=True)
    print(f"  6L dense matching 1500st of engram_narrow/large : {iso_narrow_st} steps (+{iso_narrow_st - 1500})", flush=True)
    print(f"  6L dense matching 1500st of engram_wide         : {iso_wide_st} steps (+{iso_wide_st - 1500})", flush=True)
    print(f"  4L d160 dense matching 5859st of htpp_engram    : {iso_htpp_st} steps (+{iso_htpp_st - 5859})", flush=True)


def run_speed_and_opt_pilot(device: torch.device, pilot_steps: int = 200) -> None:
    print("\n=== 3. Live M4 Pro MPS Speed, Memory & Host-RAM Decode Preview ===", flush=True)
    bench_arms = [
        ("mps_baseline", Phase3DConfig(), 16, 2, 1500),
        ("engram_narrow", Phase3DConfig(use_engram=True, engram_num_rows=65536, engram_table_dim=32), 16, 2, 1500),
        ("engram_wide", Phase3DConfig(use_engram=True, engram_num_rows=16384, engram_table_dim=128), 16, 2, 1500),
        ("engram_large", Phase3DConfig(use_engram=True, engram_num_rows=262144, engram_table_dim=32), 16, 2, 1500),
        ("htpp_dense_4L_b32", Phase3DConfig(dim=160, layers=4, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448), 32, 1, 5859),
        ("htpp_engram_b32", Phase3DConfig(dim=160, layers=4, heads=4, kv_heads=2, head_dim=40, mlp_hidden=448, use_engram=True, engram_num_rows=65536, engram_table_dim=32), 32, 1, 5859),
    ]
    for name, cfg, bs, ga, target_st in bench_arms:
        m = Phase3DLM(cfg).to(device)
        init_model_3d_name_seeded(m, 42)
        opt = make_hybrid_muon_3d(m, engram_wd=0.0, engram_proj_opt="adamw")
        x = torch.randint(1, 8192, (bs, 256), device=device)
        y = torch.randint(1, 8192, (bs, 256), device=device)
        t0 = 0.0
        for st in range(10):
            if st == 2:
                sync_device(device)
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for _ in range(ga):
                out = m(x)
                loss = F.cross_entropy(out.reshape(-1, 8192), y.reshape(-1)) / ga
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sync_device(device)
        dt = time.perf_counter() - t0
        tps = (8 * bs * ga * 256) / max(1e-6, dt)
        eta_m = (target_st * bs * ga * 256 / tps) / 60.0
        mem = get_peak_vram_mib(device)

        dec_str = ""
        if name in ("mps_baseline", "engram_narrow", "engram_large"):
            d1 = benchmark_decode_3d(m, device, batch_size=1, seq_len=32, warmup_toks=4, repeats=3, cpu_offload_tables=False)
            dec_str = f" | decB1={d1['ms_per_step']:.2f}ms"
            if cfg.use_engram:
                dh = benchmark_decode_3d(m, device, batch_size=1, seq_len=32, warmup_toks=4, repeats=3, cpu_offload_tables=True)
                dec_str += f" hostRAM={dh['ms_per_step']:.2f}ms"
        print(f"  {name:18s} | {tps:7,.0f} tok/s | {target_st}st={eta_m:4.1f}m | mem={mem:6.0f}MiB{dec_str}", flush=True)
        del m, opt

    if pilot_steps <= 0:
        return

    print(f"\n=== 4. Pre-Flight Optimizer Pilot ({pilot_steps} steps, s42, 32-batch val subset) ===", flush=True)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)

    pilot_cases = [
        ("base_ref", Phase3DConfig(), 0.0, 3e-3, "adamw"),
        ("eng_wd0_adamw_lr3e3", Phase3DConfig(use_engram=True, engram_num_rows=65536, engram_table_dim=32), 0.0, 3e-3, "adamw"),
        ("eng_wd001_adamw_lr3e3", Phase3DConfig(use_engram=True, engram_num_rows=65536, engram_table_dim=32), 0.01, 3e-3, "adamw"),
        ("eng_wd0_muonproj_lr3e3", Phase3DConfig(use_engram=True, engram_num_rows=65536, engram_table_dim=32), 0.0, 3e-3, "muon"),
        ("eng_wd0_adamw_lr1e2", Phase3DConfig(use_engram=True, engram_num_rows=65536, engram_table_dim=32), 0.0, 1e-2, "adamw"),
    ]
    for label, cfg, e_wd, e_lr, proj_opt in pilot_cases:
        torch.manual_seed(42)
        m = Phase3DLM(cfg).to(device)
        init_model_3d_name_seeded(m, 42)
        opt = make_hybrid_muon_3d(m, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=e_lr, engram_wd=e_wd, engram_proj_opt=proj_opt)
        base_lrs = [g["lr"] for g in opt.param_groups]
        rng = np.random.default_rng(142)
        m.train()
        for step in range(1, pilot_steps + 1):
            mult = cosine_lr_mult(step - 1, 25, pilot_steps, min_ratio=0.1)
            for g, blr in zip(opt.param_groups, base_lrs):
                g["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)
            for _ in range(2):
                x_np, y_np = get_batch_np(train_arr, len(train_arr), 16, 256, rng)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                loss = F.cross_entropy(m(x).reshape(-1, 8192), y.reshape(-1)) / 2.0
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        ev = eval_val_full(m, val_arr, token_bytes, seq_len=256, batch_size=16, device=device, max_batches=32)
        off_str = ""
        if cfg.use_engram:
            ev_off = eval_val_full(m, val_arr, token_bytes, seq_len=256, batch_size=16, device=device, max_batches=32, forward_kwargs={"engram_enabled": False})
            diag = m.arch_diagnostics()["engram"]["L1"]
            off_str = f" | off={ev_off['val_ppl']:6.2f} (d={ev['val_ppl']-ev_off['val_ppl']:+.2f}) | s_rms={diag['out_scale_rms']:.4f}"
        print(f"  {label:24s} | val_ppl={ev['val_ppl']:6.2f} (bpb={ev['val_bpb']:.4f}){off_str}", flush=True)
        del m, opt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-steps", type=int, default=200)
    args = p.parse_args()
    device = setup_cuda_guardrail(0.78)
    run_unit_checks(device)
    run_speed_and_opt_pilot(device, pilot_steps=args.pilot_steps)


if __name__ == "__main__":
    main()
