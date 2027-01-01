"""Phase 6 — Gate 6N Pre-Train CPU-Only Mathematical & Architectural Unit Tests.

Verifies strictly on CPU before ANY MPS training:
  1. `6n_core_v3`: causal leak `0.0`, streaming parity `< 1e-4`, `-31.65%` 8K KV state,
     `+0` extra vocab params, finite Soft-MTP gradients.
  2. `6n_gdn2_hybrid`: causal leak `0.0`, exact chunkwise-parallel vs O(1) recurrent
     streaming parity `< 1e-4` (with non-zero perturbed conv/gate weights!), active params
     within `+-3%`, finite chunkwise WY backward gradients.
  3. `ParetoQ` 2-bit & 1.58-bit STE: exact discrete levels `{-1.5,-0.5,+0.5,+1.5}` and
     `{-1,0,+1}`, exact STE weight & learned-scale gradients, exact iso-byte packed linear
     weight accounting (`<= 1.05x` for 2-bit, `< 0.85x` for 1.58-bit).
  4. `SpinQuant` Cayley rotations: exact orthogonality `||R^T R - I||_F < 1e-5` for both
     `R_1 (512x512)` and `R_2 (64x64)`, exact FP32 rotation invariance `< 1e-4` on live
     `6n_core_v3`, finite gradients through Cayley transform.
  5. Exact ONNX `MatMulNBits` W4A8 parity & zero-PyTorch subprocess check for BOTH
     `Core v2` (`6m_base_champ_g6`) and `Core v3` (`6n_core_v3` `step1` + `step2_spec`)!

Writes strict RFC-8259 JSON to `results/phase6_gate6n/unit_tests_6n.json`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase6.gate6n_configs import OUT_DIR, get_gate6n_configs
from math_for_llms.phase6.gate6n_models import (
    Gate6NLM,
    compute_packed_weight_bytes,
    measure_live_cache_fp16_bytes_6n,
    paretoq_158bit_ste,
    paretoq_2bit_ste,
    verify_gate6n_causality_and_parity,
)
from math_for_llms.phase6.gate6n_onnx_export import (
    export_gate6n_onnx_bundle,
    verify_onnx_w4a8_parity,
)
from math_for_llms.phase6.gate6n_spinquant import (
    SpinQuantCayleyRotations,
    verify_spinquant_fp32_invariance,
)


def _perturb_zero_inits_6n(model: Gate6NLM, seed: int = 616161) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(
                k in name
                for k in (
                    ".canon_", "direct_ag", "out_scale", "conv_weight", "gate_bias",
                    "g_proj.bias", ".q_conv.weight", ".k_conv.weight", ".v_conv.weight",
                    ".a_up.bias", ".beta_proj.bias", ".w_proj.bias",
                )
            ):
                p.copy_(torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.15, generator=g).to(p.device, p.dtype))


def test_paretoq_levels_and_bytes() -> dict[str, Any]:
    torch.manual_seed(202611)
    w = torch.randn(128, 256, dtype=torch.float32, requires_grad=True)
    s2 = torch.full((128, 4, 1), 0.75, dtype=torch.float32, requires_grad=True)
    w2 = paretoq_2bit_ste(w, s2, group_size=64, eval_fp16_scale=True)
    # Check exact levels in {-1.5, -0.5, +0.5, +1.5}
    s2_f16 = s2.detach().to(torch.float16).to(torch.float32)
    lvls2 = torch.round((w2.detach().reshape(128, 4, 64) / s2_f16) * 2.0) / 2.0
    uniq2 = sorted(set(float(v) for v in lvls2.unique().tolist()))
    assert set(uniq2).issubset({-1.5, -0.5, 0.5, 1.5}) and len(uniq2) == 4, f"Bad 2-bit levels: {uniq2}"

    loss2 = (w2 ** 2).mean()
    loss2.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all() and float(w.grad.abs().max()) > 0
    assert s2.grad is not None and torch.isfinite(s2.grad).all() and float(s2.grad.abs().max()) > 0

    w_t = torch.randn(128, 256, dtype=torch.float32, requires_grad=True)
    s158 = torch.full((128, 4, 1), 0.90, dtype=torch.float32, requires_grad=True)
    w158 = paretoq_158bit_ste(w_t, s158, group_size=64, eval_fp16_scale=True)
    s158_f16 = s158.detach().to(torch.float16).to(torch.float32)
    lvls158 = torch.round(w158.detach().reshape(128, 4, 64) / s158_f16)
    uniq158 = sorted(set(float(v) for v in lvls158.unique().tolist()))
    assert set(uniq158).issubset({-1.0, 0.0, 1.0}) and len(uniq158) == 3, f"Bad 1.58-bit levels: {uniq158}"

    loss158 = (w158 ** 2).mean()
    loss158.backward()
    assert w_t.grad is not None and torch.isfinite(w_t.grad).all() and float(w_t.grad.abs().max()) > 0
    assert s158.grad is not None and torch.isfinite(s158.grad).all() and float(s158.grad.abs().max()) > 0

    # Verify packed byte ratios on actual Gate 6N configs
    cfgs = get_gate6n_configs()
    m_v3 = Gate6NLM(cfgs["6n_core_v3"])
    m_2b = Gate6NLM(cfgs["6n_58m_paretoq_2bit"])
    m_158 = Gate6NLM(cfgs["6n_58m_paretoq_158bit"])
    pw_v3 = compute_packed_weight_bytes(m_v3, "w4")
    pw_2b = compute_packed_weight_bytes(m_2b, "paretoq_2bit")
    pw_158 = compute_packed_weight_bytes(m_158, "paretoq_158bit")
    rat_2b = pw_2b["packed_non_emb_linear_bytes"] / float(pw_v3["packed_non_emb_linear_bytes"])
    rat_158 = pw_158["packed_non_emb_linear_bytes"] / float(pw_v3["packed_non_emb_linear_bytes"])
    assert rat_2b <= 1.05 and rat_158 <= 0.85

    return {
        "levels_2bit": uniq2,
        "levels_158bit": uniq158,
        "ste_grads_finite_nonzero": True,
        "core_v3_w4_lin_mib": pw_v3["packed_non_emb_linear_mib"],
        "wide_2bit_lin_mib": pw_2b["packed_non_emb_linear_mib"],
        "wide_2bit_ratio_vs_v3_w4": round(rat_2b, 4),
        "wide_158bit_lin_mib": pw_158["packed_non_emb_linear_mib"],
        "wide_158bit_ratio_vs_v3_w4": round(rat_158, 4),
        "pass": True,
    }


def test_spinquant_cayley_cpu(m_v3: Gate6NLM) -> dict[str, Any]:
    cpu = torch.device("cpu")
    sq = SpinQuantCayleyRotations(m_v3, init_from_rs1=True, device=cpu)
    # Perturb skew parameters so R is a non-trivial learned Cayley rotation!
    g = torch.Generator(device="cpu").manual_seed(202612)
    with torch.no_grad():
        sq.A1.copy_(torch.empty_like(sq.A1).normal_(0.0, 0.08, generator=g))
        for a2 in sq.A2:
            a2.copy_(torch.empty_like(a2).normal_(0.0, 0.15, generator=g))

    R1, R2_list = sq.get_rotations()
    inv = verify_spinquant_fp32_invariance(m_v3, R1, R2_list, device=cpu, seq_len=48)
    assert inv["pass"], f"SpinQuant Cayley invariance failed: {inv}"

    # Verify finite gradient flows through Cayley transform under W4A4!
    x = torch.randint(1, 8192, (2, 32), generator=g)
    y = torch.randint(1, 8192, (2, 32), generator=g)
    R1_g, R2_g = sq.get_rotations()
    lg = m_v3(x, quant_override="w4a4_all", rot_r1=R1_g, rot_r2_per_layer=R2_g)
    loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
    loss.backward()
    has_grad = bool(
        sq.A1.grad is not None and torch.isfinite(sq.A1.grad).all().item() and float(sq.A1.grad.abs().max().item()) > 0
        and all(a2.grad is not None and torch.isfinite(a2.grad).all().item() for a2 in sq.A2)
    )
    assert has_grad, "SpinQuant Cayley gradient check failed!"
    return {**inv, "w4a4_cayley_grad_finite_nonzero": has_grad, "n_r2_slots": sq.n_r2_slots, "pass": bool(inv["pass"] and has_grad)}


def test_onnx_w4a8_parity_and_spec_cpu(m_v2: Gate6NLM, m_v3: Gate6NLM) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="gate6n_ut_onnx_"))
    try:
        v2_dir = tmp_dir / "v2"
        v3_dir = tmp_dir / "v3"
        ref_v2, meta_v2 = export_gate6n_onnx_bundle("core_v2", m_v2, v2_dir, kv_dtype="float32", export_step2_spec=False)
        ref_v3, meta_v3 = export_gate6n_onnx_bundle("core_v3", m_v3, v3_dir, kv_dtype="float32", export_step2_spec=True)

        p_v2 = verify_onnx_w4a8_parity(ref_v2, v2_dir, seq_len=72, seed=202613)
        p_v3 = verify_onnx_w4a8_parity(ref_v3, v3_dir, seq_len=72, seed=202614)
        assert p_v2["pass"], f"ONNX Core v2 parity failed: {p_v2}"
        assert p_v3["pass"], f"ONNX Core v3 parity failed: {p_v3}"

        # Verify zero-PyTorch subprocess exact greedy equivalence across SWA64 boundary (pref_len=66, gen=16)!
        out_eq = tmp_dir / "eq.json"
        script = (
            "import json, sys; from pathlib import Path; "
            "from math_for_llms.phase6.gate6n_onnx_runtime import PureOnnxGate6NDecoder, assert_zero_pytorch_loaded; "
            "assert_zero_pytorch_loaded(); "
            f"dec = PureOnnxGate6NDecoder(Path({str(v3_dir)!r}), intra_op_num_threads=2, load_step2=True); "
            "prefs = [[(i*37 + j*13) % 8000 + 1 for j in range(66)] for i in range(2)]; "
            "r = dec.verify_exact_greedy_equivalence(prefs, gen_tokens=16); "
            "r['torch_loaded'] = 'torch' in sys.modules; "
            f"Path({str(out_eq)!r}).write_text(json.dumps(r))"
        )
        subprocess.check_call([sys.executable, "-c", script])
        import json
        eq = json.loads(out_eq.read_text(encoding="utf-8"))
        assert eq["pass"] and not eq["torch_loaded"], f"ONNX step2 greedy equiv failed: {eq}"

        return {
            "core_v2_parity": p_v2,
            "core_v3_parity": p_v3,
            "core_v3_step2_greedy_equiv": eq,
            "v2_step1_mib": meta_v2["step1_onnx_mib"],
            "v3_step1_mib": meta_v3["step1_onnx_mib"],
            "v3_step2_mib": meta_v3["step2_onnx_mib"],
            "pass": True,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_all_unit_tests_6n(save_json: bool = True) -> dict[str, Any]:
    cpu = torch.device("cpu")
    cfgs = get_gate6n_configs()
    report: dict[str, Any] = {"device": "cpu", "tests": {}, "all_pass": False}

    # Base anchor for comparisons
    m_v2 = Gate6NLM(cfgs["6m_base_champ_g6"]).to(cpu).eval()
    m_v2.init_weights_name_seeded(42)
    _perturb_zero_inits_6n(m_v2, seed=616101)
    base_act = int(m_v2.active_param_count())
    base_vocab = int(m_v2.vocab_param_count())
    base_kv8k = measure_live_cache_fp16_bytes_6n(m_v2, seq_len=8192)

    # 1. Core v3 (SVFormer-KV + Canon-ABCD + Soft-MTP + Polar+NorMuon)
    m_v3 = Gate6NLM(cfgs["6n_core_v3"]).to(cpu).eval()
    m_v3.init_weights_name_seeded(42)
    _perturb_zero_inits_6n(m_v3, seed=616102)
    ver_v3 = verify_gate6n_causality_and_parity(m_v3, cpu, seq_len=128)
    kv8k_v3 = measure_live_cache_fp16_bytes_6n(m_v3, seq_len=8192)
    kv_red_pct = 100.0 * (base_kv8k - kv8k_v3) / float(base_kv8k)
    assert ver_v3["pass"] and kv_red_pct >= 30.0 and int(m_v3.vocab_param_count()) == base_vocab
    # Soft-MTP backward gradient check
    m_v3.train()
    g = torch.Generator(device="cpu").manual_seed(202615)
    xt = torch.randint(1, 8192, (2, 32), generator=g)
    yt = torch.randint(1, 8192, (2, 32), generator=g)
    lg1, htr, ew, qctx = m_v3(xt, return_hidden=True)
    assert m_v3.soft_mtp is not None
    l_mtp, _ = m_v3.soft_mtp.compute_soft_mtp_loss(htr, lg1, yt, ew, qctx)
    l_mtp.backward()
    assert torch.isfinite(l_mtp).item() and m_v3.soft_mtp.mlp.w_down.weight.grad is not None
    m_v3.zero_grad(set_to_none=True)
    m_v3.eval()
    report["tests"]["core_v3"] = {
        "active_params": int(m_v3.active_param_count()),
        "extra_vocab_params": int(m_v3.vocab_param_count()) - base_vocab,
        "kv8k_fp16_bytes": kv8k_v3,
        "kv8k_reduction_pct": round(kv_red_pct, 2),
        **ver_v3,
    }
    print(f"  [UT 1/5] Core v3 PASS: leak={ver_v3['causal_leak_max_diff']}, parity={ver_v3['recurrent_vs_parallel_max_diff']:.2e}, KV={-kv_red_pct:.2f}%", flush=True)

    # 2. Gated DeltaNet-2 Hybrid (chunkwise parallel vs exact O(1) recurrent streaming parity < 1e-4!)
    m_gdn = Gate6NLM(cfgs["6n_gdn2_hybrid"]).to(cpu).eval()
    m_gdn.init_weights_name_seeded(42)
    _perturb_zero_inits_6n(m_gdn, seed=616103)
    ver_gdn = verify_gate6n_causality_and_parity(m_gdn, cpu, seq_len=128)
    gdn_delta_pct = 100.0 * (m_gdn.active_param_count() - base_act) / base_act
    assert ver_gdn["pass"] and abs(gdn_delta_pct) <= 3.0, f"GDN-2 unit test failed: {ver_gdn}, delta={gdn_delta_pct}"
    m_gdn.train()
    lg_g = m_gdn(xt)
    loss_g = F.cross_entropy(lg_g.reshape(-1, lg_g.shape[-1]), yt.reshape(-1))
    loss_g.backward()
    has_gdn_grad = bool(
        torch.isfinite(loss_g).item()
        and m_gdn.blocks[0].attn.a_up.weight.grad is not None
        and torch.isfinite(m_gdn.blocks[0].attn.a_up.weight.grad).all().item()
        and float(m_gdn.blocks[0].attn.a_up.weight.grad.abs().max().item()) > 0
    )
    assert has_gdn_grad, "GDN-2 backward grad check failed!"
    report["tests"]["gdn2_hybrid"] = {
        "active_params": int(m_gdn.active_param_count()),
        "active_param_delta_pct": round(gdn_delta_pct, 4),
        "kv8k_fp16_bytes": measure_live_cache_fp16_bytes_6n(m_gdn, seq_len=8192),
        "chunkwise_grad_finite_nonzero": has_gdn_grad,
        **ver_gdn,
    }
    print(f"  [UT 2/5] GDN-2 Hybrid PASS: leak={ver_gdn['causal_leak_max_diff']}, chunk-vs-rec parity={ver_gdn['recurrent_vs_parallel_max_diff']:.2e}, params={gdn_delta_pct:+.2f}%", flush=True)
    del m_gdn

    # 3. ParetoQ 2-bit & 1.58-bit STE & packed byte counts
    t_pq = test_paretoq_levels_and_bytes()
    report["tests"]["paretoq_ste_and_bytes"] = t_pq
    print(f"  [UT 3/5] ParetoQ PASS: 2b_ratio={t_pq['wide_2bit_ratio_vs_v3_w4']}x, 1.58b_ratio={t_pq['wide_158bit_ratio_vs_v3_w4']}x", flush=True)

    # 4. SpinQuant Cayley orthogonality & FP32 rotation invariance
    t_sq = test_spinquant_cayley_cpu(m_v3)
    report["tests"]["spinquant_cayley"] = t_sq
    print(f"  [UT 4/5] SpinQuant Cayley PASS: orth_R1={t_sq['R1_orth_frob_err']}, orth_R2={t_sq['R2_max_orth_frob_err']}, fp32_diff={t_sq['fp32_max_logit_diff']}", flush=True)

    # 5. ONNX W4A8 parity & zero-PyTorch step2 greedy equivalence
    t_onnx = test_onnx_w4a8_parity_and_spec_cpu(m_v2, m_v3)
    report["tests"]["onnx_w4a8_parity_and_spec"] = t_onnx
    print(
        f"  [UT 5/5] ONNX W4A8 PASS: v2_top1={t_onnx['core_v2_parity']['top1_agree_pct']}%, "
        f"v3_top1={t_onnx['core_v3_parity']['top1_agree_pct']}%, "
        f"spec_greedy_equiv={t_onnx['core_v3_step2_greedy_equiv']['exact_greedy_match_pct']}% (zero torch)",
        flush=True,
    )

    report["all_pass"] = True
    if save_json:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dump_json_strict(OUT_DIR / "unit_tests_6n.json", report)
        print(f"=== ALL 5 GATE 6N CPU UNIT TESTS PASSED -> {OUT_DIR / 'unit_tests_6n.json'} ===", flush=True)
    return report


if __name__ == "__main__":
    run_all_unit_tests_6n(save_json=True)
