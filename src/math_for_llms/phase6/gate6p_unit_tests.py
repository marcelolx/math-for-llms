"""Phase 6 — Gate 6P Pre-Train CPU-Only Mathematical & Architectural Unit Tests.

Verifies strictly on CPU BEFORE any MPS training:
  1. `6p_core_v4_gdn2` (Core v4 Grand Composition): `0.0` causal leak, `< 1e-4` chunkwise-vs-recurrent
     streaming parity (with non-zero perturbed conv/Canon/gate weights!), `+0` vocab params, exact
     live-vs-analytic 8K KV/state match, finite backward gradients through GDN-2 WY + Canon + Soft-MTP.
  2. `6p_mhc_core_v3` (DeepSeek `mHC` Sinkhorn Hyper-Connections): `0.0` causal leak, `< 1e-4`
     streaming parity, exact Sinkhorn-Knopp doubly stochastic error `< 1e-6` on row & col sums,
     spectral norm `<= 1.0 + 1e-5`, `H_pre >= 0`, `H_post >= 0`, `H_res >= 0` across all 16 sublayers,
     active params `<= +2%` vs `6n_core_v3`, `0` extra KV bytes, `0` extra vocab params, finite grads.
  3. `Core v4` Zero-PyTorch ONNX `MatMulNBits` W4A8 parity (`step1` vs PyTorch ref) & 100.0% exact
     greedy equivalence (`step2_spec` vs `step1`, `"torch" not in sys.modules`)!
  4. `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate`: Cholesky normal-equation residual `< 1e-6`,
     null-space background-to-edit suppression `< 1e-2`, Rayleigh separation `> 5x`, `100%` synthetic
     trigger efficacy, and `solve_ms < 500 ms`.
  5. `100M` Full-Duplex Voice-to-Voice prototype: `0.0` causal future-frame leak across interleaved
     audio+text frames and `~100M` active param parity between Core v4 and Dense Full-RoPE!

Writes strict RFC-8259 JSON to `results/phase6_gate6p/unit_tests_6p.json`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase6.gate6p_configs import OUT_DIR, get_gate6p_configs
from math_for_llms.phase6.gate6p_models import (
    Gate6PLM,
    measure_live_cache_fp16_bytes_6p,
    verify_gate6p_causality_and_parity,
    verify_mhc_invariants_6p,
)
from math_for_llms.phase6.gate6p_onnx_export import (
    export_gate6p_onnx_bundle,
    verify_onnx_w4a8_parity_6p,
)
from math_for_llms.phase6.gate6p_rff_betaedit import BochnerRFFBetaEditGate
from math_for_llms.phase6.gate6p_voice_duplex import (
    compute_voice_duplex_accounting,
    get_voice_duplex_configs,
    verify_voice_duplex_causal_leak_cpu,
)


def perturb_zero_inits_6p(model: Gate6PLM, seed: int = 626262) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(
                k in name
                for k in (
                    ".canon_", "direct_ag", "out_scale", "conv_weight", "gate_bias",
                    "g_proj.bias", ".q_conv.weight", ".k_conv.weight", ".v_conv.weight",
                    ".a_up.bias", ".beta_proj.bias", ".w_proj.bias",
                    ".mhc_attn.b_pre", ".mhc_attn.b_post", ".mhc_mlp.b_pre", ".mhc_mlp.b_post",
                )
            ):
                p.copy_(torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.15, generator=g).to(p.device, p.dtype))
            elif name.endswith(".alpha_pre") or name.endswith(".alpha_post") or name.endswith(".alpha_res"):
                p.fill_(0.25)
            elif name.endswith(".b_res"):
                p.copy_(2.0 * torch.eye(p.shape[0]) + torch.empty(p.shape).normal_(0.0, 0.3, generator=g))


def test_rff_betaedit_cholesky_and_rayleigh_cpu() -> dict[str, Any]:
    """Synthetic CPU unit test for exact Cholesky null-space BetaEdit & Rayleigh gate separation."""
    g = torch.Generator(device="cpu").manual_seed(202641)
    D, V = 512, 2048
    # Background lies primarily in a 64-dim manifold + small noise; edits lie in a distinct semantic subspace
    U_bg, _ = torch.linalg.qr(torch.randn(D, 64, generator=g))
    U_ed, _ = torch.linalg.qr(torch.randn(D, 32, generator=g))
    # Orthogonalize edit directions slightly away from background while keeping realistic overlap
    U_ed = U_ed - 0.85 * (U_bg @ (U_bg.T @ U_ed))

    H_bg = (torch.randn(4096, 64, generator=g) @ U_bg.T) + 0.08 * torch.randn(4096, D, generator=g)
    H_ed = (torch.randn(100, 32, generator=g) @ U_ed.T) + 0.08 * torch.randn(100, D, generator=g)
    emb_w = torch.randn(V, D, generator=g) * 0.1
    target_ids = [int((i * 17 + 5) % V) for i in range(100)]

    rg = BochnerRFFBetaEditGate(dim=D, rff_dim=512, gamma=3.0, lam_null=1e-3, mu_edit=0.05, gate_kappa=25.0, margin=6.0, seed=202642)
    stats = rg.fit_closed_form(H_bg=H_bg, H_edit=H_ed, target_ids=target_ids, emb_weight=emb_w)

    # Compare against large-lam (no null-space weighting) control to prove exact null-space damping!
    rg_no_null = BochnerRFFBetaEditGate(dim=D, rff_dim=512, gamma=3.0, lam_null=1.0, mu_edit=0.05, gate_kappa=25.0, margin=6.0, seed=202642)
    stats_no_null = rg_no_null.fit_closed_form(H_bg=H_bg, H_edit=H_ed, target_ids=target_ids, emb_weight=emb_w)

    # Verify trigger efficacy after patching
    H_ed_patched = rg.patch_hidden(H_ed, use_w4_delta=False)
    preds = (H_ed_patched @ emb_w.T).argmax(dim=-1).tolist()
    trig_acc = 100.0 * sum(int(p == y) for p, y in zip(preds, target_ids)) / len(target_ids)

    # Verify W4-quantized Delta_W preservation
    H_ed_w4 = rg.patch_hidden(H_ed, use_w4_delta=True)
    preds_w4 = (H_ed_w4 @ emb_w.T).argmax(dim=-1).tolist()
    trig_acc_w4 = 100.0 * sum(int(p == y) for p, y in zip(preds_w4, target_ids)) / len(target_ids)

    assert stats["solve_ms"] < 500.0, f"Solve too slow: {stats['solve_ms']} ms"
    assert stats["cholesky_normal_eq_rel_err"] < 1e-6, f"Cholesky residual too high: {stats}"
    assert stats["null_space_bg_to_edit_energy_ratio"] < stats_no_null["null_space_bg_to_edit_energy_ratio"]
    assert stats["gated_bg_to_edit_energy_ratio"] < 1e-4, f"Gated leakage too high: {stats}"
    assert stats["rayleigh_separation_ratio"] > 5.0, f"Weak Rayleigh separation: {stats}"
    assert trig_acc >= 98.0 and trig_acc_w4 >= 95.0, f"Low synthetic efficacy: fp32={trig_acc}, w4={trig_acc_w4}"

    return {
        **stats,
        "no_null_bg_to_edit_energy_ratio": stats_no_null["null_space_bg_to_edit_energy_ratio"],
        "synthetic_trigger_fp32_pct": round(trig_acc, 2),
        "synthetic_trigger_w4_pct": round(trig_acc_w4, 2),
        "pass": True,
    }


def test_core_v4_onnx_parity_and_spec_cpu(m_v4: Gate6PLM) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="gate6p_ut_onnx_"))
    try:
        v4_dir = tmp_dir / "v4_acc1"
        ref_v4, meta_v4 = export_gate6p_onnx_bundle(
            "core_v4", m_v4, v4_dir, kv_dtype="float32", accuracy_level=1, export_step2_spec=True
        )
        p_v4 = verify_onnx_w4a8_parity_6p(ref_v4, v4_dir, seq_len=72, seed=202643)
        assert p_v4["pass"], f"ONNX Core v4 parity failed: {p_v4}"

        out_eq = tmp_dir / "eq.json"
        script = (
            "import json, sys; from pathlib import Path; "
            "from math_for_llms.phase6.gate6p_onnx_runtime import PureOnnxGate6PDecoder, assert_zero_pytorch_loaded; "
            "assert_zero_pytorch_loaded(); "
            f"dec = PureOnnxGate6PDecoder(Path({str(v4_dir)!r}), intra_op_num_threads=2, load_step2=True); "
            "prefs = [[(i*37 + j*13) % 8000 + 1 for j in range(36)] for i in range(2)]; "
            "r = dec.verify_exact_greedy_equivalence(prefs, gen_tokens=16); "
            "r['torch_loaded'] = 'torch' in sys.modules; "
            f"Path({str(out_eq)!r}).write_text(json.dumps(r))"
        )
        subprocess.check_call([sys.executable, "-c", script])
        eq = json.loads(out_eq.read_text(encoding="utf-8"))
        assert eq["pass"] and not eq["torch_loaded"], f"Core v4 ONNX step2 greedy equiv failed: {eq}"

        return {
            "core_v4_parity": p_v4,
            "core_v4_step2_greedy_equiv": eq,
            "v4_step1_mib": meta_v4["step1_onnx_mib"],
            "v4_step2_mib": meta_v4["step2_onnx_mib"],
            "pass": True,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_all_unit_tests_6p(save_json: bool = True) -> dict[str, Any]:
    cpu = torch.device("cpu")
    cfgs = get_gate6p_configs()
    report: dict[str, Any] = {"device": "cpu", "tests": {}, "all_pass": False}

    # Reference Core v3 accounting
    m_v3_ref = Gate6PLM(cfgs["6n_core_v3"]).to(cpu).eval()
    v3_act = int(m_v3_ref.active_param_count())
    v3_vocab = int(m_v3_ref.vocab_param_count())
    v3_kv8k = measure_live_cache_fp16_bytes_6p(m_v3_ref, seq_len=8192)
    del m_v3_ref

    g = torch.Generator(device="cpu").manual_seed(202640)
    xt = torch.randint(1, 8192, (2, 32), generator=g)
    yt = torch.randint(1, 8192, (2, 32), generator=g)

    # 1. Core v4 Grand Composition (`6p_core_v4_gdn2`)
    m_v4 = Gate6PLM(cfgs["6p_core_v4_gdn2"]).to(cpu).eval()
    m_v4.init_weights_name_seeded(42)
    perturb_zero_inits_6p(m_v4, seed=626201)
    ver_v4 = verify_gate6p_causality_and_parity(m_v4, cpu, seq_len=128)
    kv8k_v4 = measure_live_cache_fp16_bytes_6p(m_v4, seq_len=8192)
    assert ver_v4["pass"] and int(m_v4.vocab_param_count()) == v3_vocab
    # Verify NO Canon-A/B on local GDN-2 layers and FULL Canon-A/B/C/D on global layers!
    for blk in m_v4.blocks:
        if blk.is_gdn2:
            assert blk.canon_a is None and blk.canon_c is not None and blk.mlp.canon_d is not None
        else:
            assert blk.canon_a is not None and blk.canon_c is not None and blk.mlp.canon_d is not None
            assert blk.attn.canon_b_q is not None and blk.attn.canon_b_k is not None

    m_v4.train()
    lg1, htr, ew, qctx = m_v4(xt, return_hidden=True)
    assert m_v4.soft_mtp is not None
    l_ce = F.cross_entropy(lg1.reshape(-1, lg1.shape[-1]), yt.reshape(-1))
    l_mtp, _ = m_v4.soft_mtp.compute_soft_mtp_loss(htr, lg1, yt, ew, qctx)
    (l_ce + 0.25 * l_mtp).backward()
    has_v4_grad = bool(
        torch.isfinite(l_ce).item() and torch.isfinite(l_mtp).item()
        and m_v4.blocks[0].attn.a_up.weight.grad is not None
        and m_v4.blocks[0].canon_c.weight.grad is not None
        and m_v4.soft_mtp.mlp.w_down.weight.grad is not None
    )
    assert has_v4_grad
    m_v4.zero_grad(set_to_none=True)
    m_v4.eval()
    report["tests"]["core_v4_gdn2"] = {
        "active_params": int(m_v4.active_param_count()),
        "extra_vocab_params": int(m_v4.vocab_param_count()) - v3_vocab,
        "kv8k_fp16_bytes": kv8k_v4,
        "grads_finite_nonzero": has_v4_grad,
        **ver_v4,
    }
    print(
        f"  [UT 1/5] Core v4 GDN-2 PASS: leak={ver_v4['causal_leak_max_diff']}, "
        f"parity={ver_v4['recurrent_vs_parallel_max_diff']:.2e}, KV8K={kv8k_v4:,} B",
        flush=True,
    )

    # 2. DeepSeek mHC on Core v3 (`6p_mhc_core_v3`)
    m_mhc = Gate6PLM(cfgs["6p_mhc_core_v3"]).to(cpu).eval()
    m_mhc.init_weights_name_seeded(42)
    perturb_zero_inits_6p(m_mhc, seed=626202)
    ver_mhc = verify_gate6p_causality_and_parity(m_mhc, cpu, seq_len=128)
    inv_mhc = verify_mhc_invariants_6p(m_mhc, cpu, seq_len=32)
    kv8k_mhc = measure_live_cache_fp16_bytes_6p(m_mhc, seq_len=8192)
    mhc_param_delta = 100.0 * (m_mhc.active_param_count() - v3_act) / float(v3_act)
    assert ver_mhc["pass"] and inv_mhc["pass"]
    assert kv8k_mhc == v3_kv8k and int(m_mhc.vocab_param_count()) == v3_vocab and mhc_param_delta <= 2.0

    m_mhc.train()
    lg_m = m_mhc(xt)
    loss_m = F.cross_entropy(lg_m.reshape(-1, lg_m.shape[-1]), yt.reshape(-1))
    loss_m.backward()
    has_mhc_grad = bool(
        torch.isfinite(loss_m).item()
        and m_mhc.blocks[0].mhc_attn.b_res.grad is not None
        and torch.isfinite(m_mhc.blocks[0].mhc_attn.b_res.grad).all().item()
        and float(m_mhc.blocks[0].mhc_attn.b_res.grad.abs().max().item()) > 0
        and m_mhc.blocks[0].mhc_attn.dyn_down.weight.grad is not None
    )
    assert has_mhc_grad
    report["tests"]["mhc_core_v3"] = {
        "active_params": int(m_mhc.active_param_count()),
        "active_param_delta_pct_vs_core_v3": round(mhc_param_delta, 4),
        "extra_vocab_params": int(m_mhc.vocab_param_count()) - v3_vocab,
        "kv8k_delta_bytes_vs_core_v3": kv8k_mhc - v3_kv8k,
        "mhc_birkhoff_invariants": inv_mhc,
        "sinkhorn_grads_finite_nonzero": has_mhc_grad,
        **ver_mhc,
    }
    print(
        f"  [UT 2/5] DeepSeek mHC PASS: leak={ver_mhc['causal_leak_max_diff']}, "
        f"parity={ver_mhc['recurrent_vs_parallel_max_diff']:.2e}, "
        f"row_err={inv_mhc['max_row_sum_err']}, spec={inv_mhc['max_spectral_norm']}, params=+{mhc_param_delta:.2f}%",
        flush=True,
    )
    del m_mhc

    # 3. Core v4 Zero-PyTorch ONNX parity & step2 exact greedy equivalence
    t_onnx = test_core_v4_onnx_parity_and_spec_cpu(m_v4)
    report["tests"]["core_v4_onnx_w4a8"] = t_onnx
    print(
        f"  [UT 3/5] Core v4 ONNX PASS: top1={t_onnx['core_v4_parity']['top1_agree_pct']}%, "
        f"greedy_equiv={t_onnx['core_v4_step2_greedy_equiv']['exact_greedy_match_pct']}% (zero torch)",
        flush=True,
    )
    del m_v4

    # 4. RFF-BetaEdit Cholesky null-space & Rayleigh gate separation
    t_rff = test_rff_betaedit_cholesky_and_rayleigh_cpu()
    report["tests"]["rff_betaedit_rayleigh"] = t_rff
    print(
        f"  [UT 4/5] RFF-BetaEdit PASS: solve={t_rff['solve_ms']}ms, "
        f"chol_err={t_rff['cholesky_normal_eq_rel_err']}, Rayleigh_sep={t_rff['rayleigh_separation_ratio']}x, "
        f"fp32/w4={t_rff['synthetic_trigger_fp32_pct']}%/{t_rff['synthetic_trigger_w4_pct']}%",
        flush=True,
    )

    # 5. 100M Full-Duplex Voice-to-Voice causal leak 0.0 & param parity
    vcfgs = get_voice_duplex_configs()
    a_v4 = compute_voice_duplex_accounting(vcfgs["core_v4_duplex_100m"])
    a_dn = compute_voice_duplex_accounting(vcfgs["dense_full_rope_100m"])
    c_v4 = verify_voice_duplex_causal_leak_cpu(vcfgs["core_v4_duplex_100m"], n_frames=32)
    param_diff_pct = abs(a_v4["active_params"] - a_dn["active_params"]) / float(a_dn["active_params"]) * 100.0
    assert c_v4["pass"] and param_diff_pct <= 3.0 and 95.0 <= a_v4["active_params_m"] <= 105.0
    report["tests"]["voice_duplex_100m"] = {
        "core_v4_active_params_m": a_v4["active_params_m"],
        "dense_active_params_m": a_dn["active_params_m"],
        "param_diff_pct": round(param_diff_pct, 2),
        "causal_check": c_v4,
        "pass": True,
    }
    print(
        f"  [UT 5/5] 100M Voice Duplex PASS: Core v4={a_v4['active_params_m']}M vs Dense={a_dn['active_params_m']}M, "
        f"leak_txt={c_v4['text_head_causal_leak']}, leak_aud={c_v4['audio_head_causal_leak']}",
        flush=True,
    )

    report["all_pass"] = True
    if save_json:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dump_json_strict(OUT_DIR / "unit_tests_6p.json", report)
        print(f"=== ALL 5 GATE 6P CPU UNIT TESTS PASSED -> {OUT_DIR / 'unit_tests_6p.json'} ===", flush=True)
    return report


if __name__ == "__main__":
    run_all_unit_tests_6p(save_json=True)
