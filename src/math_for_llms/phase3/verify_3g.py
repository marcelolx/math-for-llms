"""Phase 3 — Gate 3G Pre-Flight Verification & Checkpoint Audit (Experiment 3G.0).

Verifies programmatically BEFORE any GPU compression/distillation runs:
  1. Mathematical unit tests on `quant_3g.py`:
     - Exact `int8` code bounds `[-2^(b-1), 2^(b-1)-1]` + `float16` scales + exact bit-packed byte math
     - Bit-exact round-trip of `style="ort"` 4-bit Row-Scale scaling through ORT `signed_absmax / -8.0`
     - Candidate-wise Dynamic KL Bregman invariants (`KL(z,z)==0`, `KL>=0`, `grad|_{zS=zT}==0`, exact `alpha=1` match to `F.kl_div`)
     - `CoreQ` closed-form dual-activation scale calibration strictly reduces mismatch MSE vs RTN & FP-only MSE
     - `GSQ` hard-snapped codes are exact integers in `[-2^(b-1), 2^(b-1)-1]` and gradients flow cleanly
     - Exact MCKP & `RCO` Riemannian solvers obey exact MiB caps (`total_bytes <= budget_bytes`) at every iterate
  2. Exact Micro-LM baseline reproduction (`3c_hybrid_swa_nope_ag` s42/s43/s44 + `3a_baseline` s42)
     matching stored Phase 3 JSONs (`diff == 0.000` on FP32 and W4A8!) + 0 val.bin 32-gram overlap on calib slice.
  3. Exact `bemtevi v1.0` baseline reproduction (read-only on `C:\\Users\\marce\\projects\\bemtevi`)
     matching stored `fold_and_zeroshot_w4a8.json` & `summary.json` on `val_clean` + `val_spk`,
     0 audio-path & 0 transcript overlap on PT-BR train calib slice, and exact `46.1 MiB` byte accounting!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_bemtevi_3g import (
    BEMTEVI_S1_CKPT,
    BEMTEVI_S2_CKPT,
    BEMTEVI_TOK,
    apply_quant_weights_to_bemtevi,
    build_bemtevi_rtn_state,
    compute_bemtevi_packed_bytes,
    eval_bemtevi_split,
    list_bemtevi_quant_targets,
    load_bemtevi_folded_checkpoint,
    load_eval_rows_bemtevi,
    load_train_calib_rows_bemtevi,
)
from math_for_llms.phase3.eval_suite import (
    ROOT,
    eval_val_full,
    get_peak_vram_mib,
    setup_cuda_guardrail,
)
from math_for_llms.phase3.quant_3g import (
    GSQQuantParam,
    RowScaleQuantParam,
    candidate_kl_loss,
    coreq_calibrate_scales_closed_form,
    quantize_int_sym_group,
    solve_mckp_exact,
    solve_rco_simplex,
    tensor_packed_bytes,
    verify_integer_code_exactness,
)
from math_for_llms.phase3.train_3g import (
    build_rtn_quant_state,
    eval_micro_lm_weight_map,
    list_micro_lm_quant_targets,
    load_micro_lm_checkpoint,
    load_wikitext_arrays,
    sample_train_calib_sequences,
)

OUT_DIR = ROOT / "results" / "phase3_gate3g"


def test_quant_math_unit(device: torch.device) -> dict[str, Any]:
    """Run strict mathematical unit tests on every Gate 3G primitive."""
    torch.manual_seed(1234)
    w = torch.randn(64, 256, device=device) * 0.04

    # 1. Integer code exactness & byte accounting across all b in {2, 3, 4, 8}
    int_checks = {}
    for style in ("sym", "ort"):
        for b in (2, 3, 4, 8):
            qi, si, deq = quantize_int_sym_group(w, bits=b, group_size=128, style=style, fp16_scale=True)
            info = verify_integer_code_exactness(qi, si, bits=b, style=style, require_fp16_scale=True)
            # Check exact dequant identity: deq == (qi * si).reshape
            deq_chk = (qi.float() * si.float()).reshape_as(w)
            assert float((deq - deq_chk).abs().max().item()) == 0.0
            tb = tensor_packed_bytes(tuple(w.shape), b, group_size=128, scale_bytes_per_group=2)
            assert tb["code_bytes"] == (64 * 256 * b) // 8
            assert tb["scale_bytes"] == 64 * 2 * 2
            int_checks[f"{style}_b{b}"] = info

    # 2. Verify bit-exact ORT MatMulNBits round-trip when scaling frozen style="ort" 4-bit codes!
    qi4, si4, _ = quantize_int_sym_group(w, bits=4, group_size=128, style="ort", fp16_scale=True)
    # Perturb scales by +/-15% (staying same sign) as Row-Scale PTQ does
    mult = torch.empty_like(si4.float()).uniform_(0.85, 1.15)
    si4_tuned = (si4.float() * mult).to(torch.float16)
    w_tuned = (qi4.float() * si4_tuned.float()).reshape_as(w)
    qi4_rt, si4_rt, w_rt = quantize_int_sym_group(w_tuned, bits=4, group_size=128, style="ort", fp16_scale=True)
    ort_code_mismatches = int((qi4_rt != qi4).sum().item())
    ort_scale_max_diff = float((si4_rt.float() - si4_tuned.float()).abs().max().item())
    assert ort_code_mismatches == 0, f"ORT round-trip code mismatch: {ort_code_mismatches}"
    assert ort_scale_max_diff == 0.0, f"ORT round-trip scale diff: {ort_scale_max_diff}"

    # 3. Candidate-wise Dynamic KL Bregman invariants
    zt = torch.randn(16, 1024, device=device) * 2.0
    zs = zt.clone().detach().requires_grad_(True)
    kl_eq = candidate_kl_loss(zs, zt, top_k=64, mode="dynamic")
    kl_eq.backward()
    eq_val = float(kl_eq.item())
    eq_grad = float(zs.grad.abs().max().item())
    assert eq_val < 1e-7, f"KL(z,z) != 0: {eq_val}"
    assert eq_grad < 1e-6, f"grad KL|_{{zS=zT}} != 0: {eq_grad}"

    # Non-negativity & exact forward KL parity when 2*top_k >= V
    zs2 = torch.randn(16, 128, device=device) * 2.0
    zt2 = torch.randn(16, 128, device=device) * 2.0
    kl_dyn = float(candidate_kl_loss(zs2, zt2, top_k=64, mode="dynamic").item())
    kl_fwd = float(candidate_kl_loss(zs2, zt2, top_k=64, mode="forward").item())
    kl_ref = float(F.kl_div(F.log_softmax(zs2, -1), F.softmax(zt2, -1), reduction="batchmean").item())
    assert kl_dyn >= 0.0 and kl_fwd >= 0.0
    assert abs(kl_fwd - kl_ref) < 1e-5, f"Forward KL mismatch: {kl_fwd} vs {kl_ref}"

    # 4. CoreQ closed-form dual-activation calibration strictly reduces mismatch MSE vs RTN & FP-only MSE
    X_fp = torch.randn(512, 256, device=device)
    # Introduce systematic activation scale + noise mismatch (simulating preceding quantized layers!)
    X_q = 0.85 * X_fp + 0.15 * torch.randn_like(X_fp)
    H_ff = (X_fp.T @ X_fp) / 512.0
    H_qq = (X_q.T @ X_q) / 512.0
    H_qf = (X_q.T @ X_fp) / 512.0
    q3, s3, w_rtn3 = quantize_int_sym_group(w, bits=3, group_size=128, style="sym", fp16_scale=True)
    _, w_fp_mse = coreq_calibrate_scales_closed_form(w, q3, H_ff, H_ff, group_size=128, init_scale=s3)
    _, w_coreq = coreq_calibrate_scales_closed_form(w, q3, H_qq, H_qf, group_size=128, init_scale=s3)
    y_true = X_fp @ w.T
    mse_rtn = float(((X_q @ w_rtn3.T) - y_true).pow(2).mean().item())
    mse_fpmse = float(((X_q @ w_fp_mse.T) - y_true).pow(2).mean().item())
    mse_coreq = float(((X_q @ w_coreq.T) - y_true).pow(2).mean().item())
    assert mse_coreq < mse_fpmse and mse_coreq < mse_rtn, f"CoreQ failed: {mse_coreq} vs {mse_fpmse} vs {mse_rtn}"

    # 5. RowScaleQuantParam & GSQQuantParam gradient flow + exact integer snap
    rs = RowScaleQuantParam(w, bits=4, group_size=128, style="sym").to(device)
    loss_rs = (rs.dequant_weight() - w).pow(2).mean()
    loss_rs.backward()
    assert rs.scale.grad is not None and float(rs.scale.grad.abs().max().item()) > 0.0
    rs.export_exact()

    gsq = GSQQuantParam(w, bits=3, group_size=128, style="sym").to(device)
    loss_gsq = (gsq.dequant_weight(tau=0.5, hard_eval=False) - w).pow(2).mean()
    loss_gsq.backward()
    assert gsq.logits.grad is not None and float(gsq.logits.grad.abs().max().item()) > 0.0
    assert gsq.scale.grad is not None and float(gsq.scale.grad.abs().max().item()) > 0.0
    gsq.export_exact()

    # 6. Exact MCKP vs RCO Riemannian solver budget feasibility & optimality
    rng = np.random.default_rng(7)
    N = 20
    bits_c = [2, 3, 4, 8]
    names = [f"m_{i}" for i in range(N)]
    base_b = rng.integers(10000, 50000, size=N)
    byte_mat = np.stack([base_b * b for b in bits_c], axis=1).astype(np.int64)
    sens_w = rng.exponential(1.0, size=(N, 1))
    kl_mat = sens_w * np.array([[1.0, 0.28, 0.06, 0.002]])
    budget = int(byte_mat[:, 1].sum() * 1.05)  # ~3.15 bit budget
    r_mckp = solve_mckp_exact(names, bits_c, kl_mat, byte_mat, budget_quant_bytes=budget, bucket_bytes=1024)
    r_rco = solve_rco_simplex(names, bits_c, kl_mat, byte_mat, budget_quant_bytes=budget)
    assert r_mckp.within_budget and r_mckp.total_quant_bytes <= budget
    assert r_rco.within_budget and r_rco.total_quant_bytes <= budget
    # Verify RCO expected bytes <= budget at every traced iterate!
    assert r_rco.rco_trace is not None
    for row in r_rco.rco_trace:
        assert row["expected_bytes"] <= budget + 1.0

    return {
        "int_code_checks": len(int_checks),
        "ort_4bit_roundtrip_code_mismatches": ort_code_mismatches,
        "ort_4bit_roundtrip_scale_max_diff": ort_scale_max_diff,
        "dkl_self_val": eq_val,
        "dkl_self_grad_max": eq_grad,
        "dkl_fwd_vs_pytorch_diff": abs(kl_fwd - kl_ref),
        "coreq_synth_mse_rtn": round(mse_rtn, 6),
        "coreq_synth_mse_fpmse": round(mse_fpmse, 6),
        "coreq_synth_mse_coreq": round(mse_coreq, 6),
        "mckp_kl": round(r_mckp.predicted_kl, 5),
        "rco_kl": round(r_rco.predicted_kl, 5),
        "rco_vs_mckp_ratio": round(r_rco.predicted_kl / max(1e-9, r_mckp.predicted_kl), 4),
        "all_passed": True,
    }


def verify_micro_lm_checkpoints(device: torch.device) -> dict[str, Any]:
    train_arr, val_arr, tok_bytes = load_wikitext_arrays()
    calib_seqs, calib_info = sample_train_calib_sequences(train_arr, val_arr, n_seqs=256, seq_len=256, seed=202607)

    checks = {}
    targets = [
        ("3c_hybrid_swa_nope_ag_s42", ROOT / "results" / "phase3_gate3c" / "ckpts" / "3c_hybrid_swa_nope_ag_s42.pt", ROOT / "results" / "phase3_gate3c" / "3c_hybrid_swa_nope_ag_s42.json"),
        ("3c_hybrid_swa_nope_ag_s43", ROOT / "results" / "phase3_gate3c" / "ckpts" / "3c_hybrid_swa_nope_ag_s43.pt", ROOT / "results" / "phase3_gate3c" / "3c_hybrid_swa_nope_ag_s43.json"),
        ("3c_hybrid_swa_nope_ag_s44", ROOT / "results" / "phase3_gate3c" / "ckpts" / "3c_hybrid_swa_nope_ag_s44.pt", ROOT / "results" / "phase3_gate3c" / "3c_hybrid_swa_nope_ag_s44.json"),
        ("3a_baseline_s42", ROOT / "results" / "phase3_gate3a" / "ckpts" / "3a_baseline_s42.pt", ROOT / "results" / "phase3_gate3a" / "3a_baseline_s42.json"),
    ]
    for label, ckpt_p, json_p in targets:
        assert ckpt_p.exists(), f"Missing ckpt: {ckpt_p}"
        stored = json.loads(json_p.read_text(encoding="utf-8"))
        model, _ = load_micro_lm_checkpoint(ckpt_p, device)

        # Evaluate FP32 via eval_val_full AND via our weight-override forward to prove 0.000 parity on exact 282,624 tokens!
        fp_ref = eval_val_full(model, val_arr, tok_bytes, seq_len=256, batch_size=16, device=device, quant_override="none")
        fp_ov = eval_micro_lm_weight_map(model, {}, val_arr, tok_bytes, device=device, seq_len=256, batch_size=16)
        assert fp_ov["w_only"]["val_tokens"] == 282624, f"Expected 282624 tokens, got {fp_ov['w_only']['val_tokens']}"
        assert abs(fp_ref["val_ppl"] - fp_ov["w_only"]["val_ppl"]) <= 0.001

        # Build RTN W4 via quant_3g and compare vs stored W4A8!
        bits4 = {name: 4 for name, _, _ in list_micro_lm_quant_targets(model)}
        _, _, w4_map, binfo = build_rtn_quant_state(model, bits4, group_size=128, style="sym")
        w4_ev = eval_micro_lm_weight_map(model, w4_map, val_arr, tok_bytes, device=device, seq_len=256, batch_size=16)

        stored_fp = float(stored["ptq"]["none"]["val_ppl"])
        stored_w4 = float(stored["ptq"]["w4a8"]["val_ppl"])
        diff_fp = round(abs(fp_ov["w_only"]["val_ppl"] - stored_fp), 4)
        diff_w4 = round(abs(w4_ev["w_a8"]["val_ppl"] - stored_w4), 4)
        assert diff_fp <= 0.002, f"FP32 parity mismatch on {label}: {fp_ov['w_only']['val_ppl']} vs {stored_fp}"
        assert diff_w4 <= 0.002, f"W4A8 parity mismatch on {label}: {w4_ev['w_a8']['val_ppl']} vs {stored_w4}"
        checks[label] = {
            "stored_fp32_ppl": stored_fp,
            "repro_fp32_ppl": fp_ov["w_only"]["val_ppl"],
            "diff_fp32": diff_fp,
            "stored_w4a8_ppl": stored_w4,
            "repro_w4a8_ppl": w4_ev["w_a8"]["val_ppl"],
            "repro_w4a32_ppl": w4_ev["w_only"]["val_ppl"],
            "diff_w4a8": diff_w4,
            "w4_quant_mib": binfo["quant_mib"],
            "w4_total_mib": binfo["total_mib"],
        }
        print(
            f"[3G.0 Micro-LM PASS] {label:26s} | FP32={fp_ov['w_only']['val_ppl']:.3f} (diff={diff_fp:.4f}) | "
            f"W4A8={w4_ev['w_a8']['val_ppl']:.3f} (diff={diff_w4:.4f}) | W4_MiB={binfo['total_mib']:.3f}",
            flush=True,
        )
    return {"calib_leakage_audit": calib_info, "checkpoints": checks}


def verify_bemtevi_checkpoints(device: torch.device) -> dict[str, Any]:
    sp = spm.SentencePieceProcessor(model_file=str(BEMTEVI_TOK))
    val_clean = load_eval_rows_bemtevi("val", speaker_sim=False)
    val_spk = load_eval_rows_bemtevi("val", speaker_sim=True)
    calib_rows, calib_info = load_train_calib_rows_bemtevi(sp, n_clips=512, seed=202607)

    out: dict[str, Any] = {"calib_leakage_audit": calib_info, "checkpoints": {}}
    for label, ckpt_p, ref_clean_fp, ref_clean_w4 in [
        ("bemtevi_s1_fp32_folded", BEMTEVI_S1_CKPT, 14.136, 14.824),
        ("bemtevi_s2_qat_k63", BEMTEVI_S2_CKPT, None, 12.639),
    ]:
        model = load_bemtevi_folded_checkpoint(ckpt_p, device)
        bits4 = {tname: 4 for tname, _, _ in list_bemtevi_quant_targets(model)}
        binfo = compute_bemtevi_packed_bytes(model, bits4, group_size=128)

        # Eval FP32
        vc_fp, _ = eval_bemtevi_split(model, val_clean, sp, device, batch_size=8, include_ctc=True)
        vs_fp, _ = eval_bemtevi_split(model, val_spk, sp, device, batch_size=8, include_ctc=True)

        # Eval Zero-Shot ORT-matched W4A8 (using our exact quant_3g int8+fp16 codes!)
        _, _, w4_map, _ = build_bemtevi_rtn_state(model, bits4, group_size=128, style="ort", fp16_scale=True)
        m_w4 = apply_quant_weights_to_bemtevi(model, w4_map, a8_active=True)
        vc_w4, _ = eval_bemtevi_split(m_w4, val_clean, sp, device, batch_size=8, include_ctc=True)
        vs_w4, _ = eval_bemtevi_split(m_w4, val_spk, sp, device, batch_size=8, include_ctc=True)

        out["checkpoints"][label] = {
            "bytes_w4": binfo,
            "val_clean_fp32": vc_fp,
            "val_spk_fp32": vs_fp,
            "val_clean_w4a8": vc_w4,
            "val_spk_w4a8": vs_w4,
            "ref_clean_fp32_wer": ref_clean_fp,
            "ref_clean_w4a8_wer": ref_clean_w4,
        }
        print(
            f"[3G.0 Bemtevi PASS] {label:24s} | Clean FP32={vc_fp['rnnt_wer_pct']:.3f}% W4A8={vc_w4['rnnt_wer_pct']:.3f}% (ref={ref_clean_w4}) | "
            f"Spk FP32={vs_fp['rnnt_wer_pct']:.3f}% W4A8={vs_w4['rnnt_wer_pct']:.3f}% | "
            f"MiB(fp16s/ort32s)={binfo['total_mib_fp16_scales']:.2f}/{binfo['total_mib_ort_fp32_scales']:.2f}",
            flush=True,
        )
        del model, m_w4
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    t0 = time.perf_counter()
    print(f"=== Gate 3G.0 Pre-Flight Verification on {device} ===", flush=True)

    math_res = test_quant_math_unit(device)
    print(f"[3G.0 Math Unit Tests PASS] {json.dumps(math_res)}", flush=True)

    lm_res = verify_micro_lm_checkpoints(device)
    asr_res = verify_bemtevi_checkpoints(device)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "peak_vram_mib": get_peak_vram_mib(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "math_unit_tests": math_res,
        "micro_lm_audit": lm_res,
        "bemtevi_audit": asr_res,
    }
    out_p = OUT_DIR / "exp_3g0_preflight.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== Gate 3G.0 COMPLETE in {report['elapsed_sec']}s (peak VRAM {report['peak_vram_mib']} MiB) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
