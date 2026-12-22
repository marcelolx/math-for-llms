"""Automated verification suite for Gate 3A harness, parity, causality, FLOPs, and VRAM."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import (
    evaluate_all_ptq,
    get_peak_vram_mib,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
)
from math_for_llms.phase3.models_3a import (
    Phase3Config,
    Phase3LM,
    compute_exact_macs_per_token,
    init_model_name_seeded,
    verify_strict_causality,
)
from math_for_llms.phase3.recirculation import forward_recirculation
from math_for_llms.phase3.train_3a import build_arm_config, make_hybrid_muon


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)

    # 1. Exact Suite 2 checkpoint parity check
    s2_ckpt_path = Path(r"C:\Users\marce\projects\math-for-llms\results\suite2_v2\ckpts\11_muon_qk_std_s42.pt")
    ckpt = torch.load(str(s2_ckpt_path), map_location="cpu", weights_only=False)
    base_model = Phase3LM(Phase3Config()).to(device)
    base_model.load_state_dict(ckpt["state_dict"], strict=True)
    assert base_model.param_count() == 12_588_672, f"Param mismatch: {base_model.param_count()}"
    ptq = evaluate_all_ptq(base_model, val_arr, token_bytes, seq_len=256, batch_size=16, device=device)
    print("[1. Suite 2 Checkpoint Parity]", ptq, flush=True)
    assert abs(ptq["none"]["val_ppl"] - 43.38) < 0.02, f"FP32 mismatch: {ptq['none']}"
    assert abs(ptq["rs1_cq4"]["val_ppl"] - 44.61) < 0.02, f"RS1 mismatch: {ptq['rs1_cq4']}"
    assert abs(ptq["e8_4bit"]["val_ppl"] - 44.32) < 0.02, f"E8 mismatch: {ptq['e8_4bit']}"

    # 2. Name-seeded init parity & strict causality across all 5 arms
    arms = ["baseline", "x0_resid", "block_attnres", "latent_feedback", "feedback_attnres"]
    models = {}
    for arm in arms:
        cfg = build_arm_config(arm)
        m = Phase3LM(cfg).to(device)
        init_model_name_seeded(m, seed=42)
        verify_strict_causality(m, device, label=arm)
        models[arm] = m

    ref_sd = models["baseline"].state_dict()
    for arm in arms[1:]:
        sd = models[arm].state_dict()
        for k, v in ref_sd.items():
            diff = float((sd[k] - v).abs().max().item())
            assert diff == 0.0, f"Init parity FAILED for {arm}:{k} (diff={diff})"
    print("[2. Name-Seeded Init Parity PASS] All 5 arms bit-identical on all 12,588,672 shared params!", flush=True)

    # 3. Verify sequential latent feedback decode causality & exact step-0/1 match
    for arm in ("latent_feedback", "feedback_attnres"):
        m = models[arm].eval()
        x1 = torch.randint(1, m.cfg.vocab_size, (2, 16), device=device)
        x2 = x1.clone()
        x2[:, 8:] = torch.randint(1, m.cfg.vocab_size, (2, 8), device=device)
        with torch.no_grad():
            y1 = m.forward_latent_feedback_sequential(x1)
            y2 = m.forward_latent_feedback_sequential(x2)
            leak = float((y1[:, :8, :] - y2[:, :8, :]).abs().max().item())
            assert leak < 1e-4, f"Seq FB leak in {arm}: {leak}"
            # Also verify t=0 and t=1 match 2-pass parallel prefill!
            yp = m(x1, feedback_passes=2)
            err_t01 = float((y1[:, :2, :] - yp[:, :2, :]).abs().max().item())
            assert err_t01 < 1e-4, f"Seq vs 2-pass t=0,1 mismatch in {arm}: {err_t01}"
            print(f"[3. Seq FB Check PASS] {arm:18s} | leak={leak:.2e} | t=0..1_vs_2pass={err_t01:.2e}", flush=True)

    # 4. Verify Recirculation alpha=0.0 exact equivalence & causality
    x_r = torch.randint(1, base_model.cfg.vocab_size, (2, 24), device=device)
    with torch.no_grad():
        y_ref = base_model(x_r)
        y_kv0, y_sf0 = forward_recirculation(base_model, x_r, src_layer=5, dst_layer=1, alpha=0.0)
        err_r0 = float((y_ref - y_kv0).abs().max().item())
        assert err_r0 < 1e-4, f"Recirculation alpha=0 mismatch: {err_r0}"
    print(f"[4. Recirculation alpha=0 PASS] max_err={err_r0:.2e}", flush=True)

    # 5. Exact MACs/token & iso-FLOP step counts
    base_macs = compute_exact_macs_per_token(build_arm_config("baseline"))["train_macs_per_tok"]
    print("\n[5. Exact Parameter & FLOP Table (1,500-step baseline anchor)]")
    for arm in arms:
        cfg = build_arm_config(arm)
        m = models[arm]
        macs = compute_exact_macs_per_token(cfg)
        ratio = macs["train_macs_per_tok"] / base_macs
        iso_steps = int(round(1500.0 / ratio))
        print(
            f"  {arm:18s} | params={m.param_count():,} ({m.param_count()/1e6:.4f}M) "
            f"| train_MACs/tok={macs['train_macs_per_tok']/1e6:.3f}M | ratio={ratio:.4f}x | iso_FLOP_steps={iso_steps}",
            flush=True,
        )

    # 6. Peak VRAM smoke test on heaviest arm (feedback_attnres)
    torch.cuda.reset_peak_memory_stats(device)
    heavy = models["feedback_attnres"].train()
    opt = make_hybrid_muon(heavy, lr=3e-3, lr_muon=0.025, wd=0.05)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            xb = torch.randint(0, 8192, (16, 256), device=device)
            yb = torch.randint(0, 8192, (16, 256), device=device)
            loss = F.cross_entropy(heavy(xb, feedback_active=True).reshape(-1, 8192), yb.reshape(-1)) / 2.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(heavy.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    vram_heavy = get_peak_vram_mib(device)
    print(f"\n[6. Heaviest Arm VRAM PASS] feedback_attnres peak reserved = {vram_heavy:.1f} MiB (< 3200 MiB)", flush=True)
    assert vram_heavy < 3200.0

    # 7. Benchmark tiny high-TPP (U/N~93) model throughput on GTX 1650
    tiny_cfg = build_arm_config("latent_feedback", dim=96, layers=4, heads=3, kv_heads=1, mlp_hidden=256, seq_len=256)
    tiny_base_cfg = build_arm_config("baseline", dim=96, layers=4, heads=3, kv_heads=1, mlp_hidden=256, seq_len=256)
    tiny_m = Phase3LM(tiny_cfg).to(device).train()
    tiny_opt = make_hybrid_muon(tiny_m, lr=3e-3, lr_muon=0.025, wd=0.05)
    t0 = time.perf_counter()
    for _ in range(20):
        tiny_opt.zero_grad(set_to_none=True)
        xb = torch.randint(0, 8192, (32, 256), device=device)
        yb = torch.randint(0, 8192, (32, 256), device=device)
        loss = F.cross_entropy(tiny_m(xb, feedback_active=True).reshape(-1, 8192), yb.reshape(-1))
        loss.backward()
        tiny_opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tps_tiny = (20 * 32 * 256) / dt
    r_tiny = compute_exact_macs_per_token(tiny_cfg)["train_macs_per_tok"] / compute_exact_macs_per_token(tiny_base_cfg)["train_macs_per_tok"]
    print(
        f"[7. High-TPP Tiny Probe] params={tiny_m.param_count()/1e6:.3f}M (non_emb={tiny_m.non_emb_param_count()/1e6:.3f}M, "
        f"40M/non_emb={40e6/tiny_m.non_emb_param_count():.1f} TPP) | fb_speed={tps_tiny:,.0f} tok/s | mac_ratio={r_tiny:.4f}x",
        flush=True,
    )


if __name__ == "__main__":
    main()
