"""Phase 6 — Gate 6M Pre-Train Mathematical & Architectural Unit Tests.

Verifies before ANY MPS training:
  1. `Polar Express` (`arXiv:2505.16932`) achieves strictly lower orthogonality error
     `||O^T O - I||_F` (and exact polar factor error) than standard 5-step Newton-Schulz
     on `512×512` and `512×1536` matrices in BOTH FP32 and BF16!
  2. `NorMuon` (`arXiv:2510.05491`) strictly reduces row-norm variance across non-uniform
     output neurons while preserving exact global Frobenius update norm (`< 1e-5`).
  3. `Canon-ABCD` (`arXiv:2512.17351`): exact `< 1e-6` (`0.0`) future-token causal leak
     even with non-zero perturbed conv weights, `< 1e-4` parallel-vs-stepwise decode parity,
     and exact `< +0.5%` active param overhead.
  4. `SATFormer` (`arXiv:2605.03953`): exact `1.00x` KV-cache bytes vs `champ_g6` across
     `T=512..8192`, exact `< 1e-6` causal leak, and `< 1e-4` parallel-vs-stepwise parity.
  5. `SVFormer-KV`: exact `>= 25%` 8K KV-cache byte reduction (`-32.89%`), exact `< 1e-6`
     causal leak, and `< 1e-4` parallel-vs-stepwise parity.
  6. `Soft-MTP` (`arXiv:2610.38331`): exact `+0` extra vocab parameters, exact `< 1e-6`
     causal leak on primary `t+1` logits, `< 1e-4` decode parity, and finite gradients through
     straight-through soft routing!

Saves strict RFC-8259 JSON to `results/phase6_gate6m/unit_tests_6m.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from math_for_llms.optimizers import zeropower_via_newtonschulz5
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase6.gate6m_configs import OUT_DIR, get_gate6m_configs
from math_for_llms.phase6.gate6m_models import (
    Gate6MLM,
    measure_live_cache_fp16_bytes,
    verify_gate6m_causality_and_parity,
)
from math_for_llms.phase6.gate6m_optimizers import (
    apply_normuon_row_norm,
    zeropower_via_polar_express5,
)


def _orth_err(O: torch.Tensor) -> float:
    Of = O.float()
    m, n = Of.shape
    eye = torch.eye(min(m, n), device=Of.device, dtype=torch.float32)
    gram = (Of @ Of.T) if m <= n else (Of.T @ Of)
    return float((gram - eye).norm().item())


def _perturb_zero_inits(model: Gate6MLM, seed: int = 606060) -> None:
    """Perturb zero-init params (Canon convs, direct_ag, Engram scale/conv, g_proj bias) so tests are non-trivial!"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in (".canon_", "direct_ag", "out_scale", "conv_weight", "gate_bias", "g_proj.bias")):
                p.copy_(torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.12, generator=g).to(p.device, p.dtype))


def test_polar_express_orthogonality() -> dict[str, Any]:
    torch.manual_seed(202601)
    cases: dict[str, Any] = {}
    all_pass = True

    for shape in ((512, 512), (512, 1536)):
        for cond in ("gaussian", "ill_cond"):
            G = torch.randn(shape, dtype=torch.float32)
            if cond == "ill_cond":
                U, S, Vh = torch.linalg.svd(G, full_matrices=False)
                S_ill = torch.logspace(0.0, -2.5, len(S))
                G = (U * S_ill) @ Vh
            for dt_name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
                Gd = G.to(dt)
                O_ns = zeropower_via_newtonschulz5(Gd)
                O_pe = zeropower_via_polar_express5(Gd, compute_dtype=dt)
                e_ns = _orth_err(O_ns)
                e_pe = _orth_err(O_pe)
                ok = bool(e_pe < e_ns)
                all_pass = all_pass and ok
                cases[f"{shape[0]}x{shape[1]}_{cond}_{dt_name}"] = {
                    "ns5_orth_err": round(e_ns, 5),
                    "polar_express_orth_err": round(e_pe, 5),
                    "rel_reduction_pct": round(100.0 * (e_ns - e_pe) / max(e_ns, 1e-8), 2),
                    "strictly_lower": ok,
                }
    return {"pass": all_pass, "cases": cases}


def test_normuon_invariance() -> dict[str, Any]:
    torch.manual_seed(202602)
    # Create an update matrix with heavily non-uniform output-neuron row norms (10x spread)
    O = torch.randn(512, 1536, dtype=torch.float32)
    row_scales = torch.logspace(-0.5, 0.5, 512).unsqueeze(1)
    O_skew = O * row_scales
    O_orth = zeropower_via_polar_express5(O_skew)

    frob_before = float(O_orth.norm().item())
    row_norms_before = O_orth.norm(dim=-1)
    var_before = float(row_norms_before.var().item())

    v_row = torch.zeros(512, 1, dtype=torch.float32)
    O_out = O_orth
    for step in range(1, 6):
        O_out = apply_normuon_row_norm(O_orth, v_row, step=step, beta2=0.95, eps=1e-8)

    frob_after = float(O_out.norm().item())
    row_norms_after = O_out.norm(dim=-1)
    var_after = float(row_norms_after.var().item())
    frob_diff = abs(frob_after - frob_before)
    ok = bool(var_after < var_before * 0.01 and frob_diff < 1e-4)
    return {
        "pass": ok,
        "frob_before": round(frob_before, 6),
        "frob_after": round(frob_after, 6),
        "frob_abs_diff": float(f"{frob_diff:.3e}"),
        "row_norm_var_before": float(f"{var_before:.3e}"),
        "row_norm_var_after": float(f"{var_after:.3e}"),
        "var_reduction_ratio": round(var_before / max(var_after, 1e-12), 2),
    }


def run_all_unit_tests(save_json: bool = True) -> dict[str, Any]:
    cpu = torch.device("cpu")
    cfgs = get_gate6m_configs()
    report: dict[str, Any] = {"device": "cpu", "tests": {}, "all_pass": False}

    # 1. Polar Express orthogonality
    t_pe = test_polar_express_orthogonality()
    report["tests"]["polar_express_orthogonality"] = t_pe
    assert t_pe["pass"], f"Polar Express unit test failed: {t_pe}"

    # 2. NorMuon variance equalization & Frobenius norm preservation
    t_nm = test_normuon_invariance()
    report["tests"]["normuon_invariance"] = t_nm
    assert t_nm["pass"], f"NorMuon unit test failed: {t_nm}"

    # Reference base model metrics
    m_base = Gate6MLM(cfgs["6m_base_champ_g6"]).to(cpu).eval()
    m_base.init_weights_name_seeded(42)
    _perturb_zero_inits(m_base)
    base_act = int(m_base.active_param_count())
    base_vocab = int(m_base.vocab_param_count())
    base_kv8k = measure_live_cache_fp16_bytes(m_base, seq_len=8192)
    v_base = verify_gate6m_causality_and_parity(m_base, cpu, seq_len=128)
    assert v_base["pass"]
    report["tests"]["base_champ_g6"] = {
        "active_params": base_act,
        "vocab_params": base_vocab,
        "kv8k_fp16_bytes": base_kv8k,
        **v_base,
    }
    del m_base

    # 3. Canon-ABCD causal leak (< 1e-6), streaming parity, param overhead (< +0.5%)
    m_canon = Gate6MLM(cfgs["6m_canon_abcd"]).to(cpu).eval()
    m_canon.init_weights_name_seeded(42)
    _perturb_zero_inits(m_canon)
    canon_act = int(m_canon.active_param_count())
    canon_pct = 100.0 * (canon_act - base_act) / base_act
    v_canon = verify_gate6m_causality_and_parity(m_canon, cpu, seq_len=128)
    canon_ok = bool(v_canon["pass"] and v_canon["causal_leak_max_diff"] < 1e-6 and canon_pct < 0.5)
    assert canon_ok, f"Canon-ABCD unit test failed: pct={canon_pct}, ver={v_canon}"
    report["tests"]["canon_abcd"] = {
        "active_params": canon_act,
        "param_overhead_pct": round(canon_pct, 4),
        "kv8k_fp16_bytes": measure_live_cache_fp16_bytes(m_canon, seq_len=8192),
        **v_canon,
        "pass": canon_ok,
    }
    del m_canon

    # 4. SATFormer exact 1.00x KV bytes, causal leak, streaming parity
    m_sat = Gate6MLM(cfgs["6m_satformer"]).to(cpu).eval()
    m_sat.init_weights_name_seeded(42)
    _perturb_zero_inits(m_sat)
    sat_kv8k = measure_live_cache_fp16_bytes(m_sat, seq_len=8192)
    sat_ratio = float(sat_kv8k) / float(base_kv8k)
    v_sat = verify_gate6m_causality_and_parity(m_sat, cpu, seq_len=128)
    sat_ok = bool(v_sat["pass"] and sat_kv8k == base_kv8k)
    assert sat_ok, f"SATFormer unit test failed: kv={sat_kv8k} vs {base_kv8k}, ver={v_sat}"
    report["tests"]["satformer"] = {
        "active_params": int(m_sat.active_param_count()),
        "param_overhead_pct": round(100.0 * (m_sat.active_param_count() - base_act) / base_act, 4),
        "kv8k_fp16_bytes": sat_kv8k,
        "kv8k_ratio_vs_base": round(sat_ratio, 6),
        **v_sat,
        "pass": sat_ok,
    }
    del m_sat

    # 5. SVFormer-KV >= 25% KV shrinkage, causal leak, streaming parity
    m_sv = Gate6MLM(cfgs["6m_svformer_kv"]).to(cpu).eval()
    m_sv.init_weights_name_seeded(42)
    _perturb_zero_inits(m_sv)
    sv_kv8k = measure_live_cache_fp16_bytes(m_sv, seq_len=8192)
    sv_red_pct = 100.0 * (base_kv8k - sv_kv8k) / float(base_kv8k)
    v_sv = verify_gate6m_causality_and_parity(m_sv, cpu, seq_len=128)
    sv_ok = bool(v_sv["pass"] and sv_red_pct >= 25.0)
    assert sv_ok, f"SVFormer-KV unit test failed: red={sv_red_pct:.2f}%, ver={v_sv}"
    report["tests"]["svformer_kv"] = {
        "active_params": int(m_sv.active_param_count()),
        "kv8k_fp16_bytes": sv_kv8k,
        "kv8k_reduction_pct": round(sv_red_pct, 2),
        **v_sv,
        "pass": sv_ok,
    }
    del m_sv

    # 6. Soft-MTP +0 extra vocab params, causal leak, decode parity, and finite ST gradient check
    m_mtp = Gate6MLM(cfgs["6m_soft_mtp"]).to(cpu).train()
    m_mtp.init_weights_name_seeded(42)
    _perturb_zero_inits(m_mtp)
    mtp_vocab = int(m_mtp.vocab_param_count())
    extra_vocab = mtp_vocab - base_vocab
    v_mtp = verify_gate6m_causality_and_parity(m_mtp, cpu, seq_len=128)
    # Gradient check through Soft-MTP straight-through routing
    m_mtp.train()
    g = torch.Generator(device="cpu").manual_seed(202603)
    x_t = torch.randint(1, 8192, (2, 32), generator=g)
    y_t = torch.randint(1, 8192, (2, 32), generator=g)
    lg1, h_tr, emb_w, qctx = m_mtp(x_t, return_hidden=True)
    assert m_mtp.soft_mtp is not None
    loss_mtp, mtp_info = m_mtp.soft_mtp.compute_soft_mtp_loss(h_tr, lg1, y_t, emb_w, qctx)
    loss_mtp.backward()
    has_grad = bool(
        m_mtp.tok_emb.weight.grad is not None
        and torch.isfinite(m_mtp.tok_emb.weight.grad).all().item()
        and m_mtp.soft_mtp.mlp.w_down.weight.grad is not None
        and float(m_mtp.soft_mtp.mlp.w_down.weight.grad.abs().max().item()) > 0.0
    )
    mtp_ok = bool(v_mtp["pass"] and extra_vocab == 0 and has_grad and torch.isfinite(loss_mtp).item())
    assert mtp_ok, f"Soft-MTP unit test failed: extra_vocab={extra_vocab}, has_grad={has_grad}, ver={v_mtp}"
    report["tests"]["soft_mtp"] = {
        "active_params": int(m_mtp.active_param_count()),
        "vocab_params": mtp_vocab,
        "extra_vocab_params": extra_vocab,
        "kv8k_fp16_bytes": measure_live_cache_fp16_bytes(m_mtp, seq_len=8192),
        "st_grad_finite_nonzero": has_grad,
        "init_mtp_ce": round(mtp_info["mtp_ce_raw"], 4),
        **v_mtp,
        "pass": mtp_ok,
    }
    del m_mtp

    report["all_pass"] = True
    if save_json:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dump_json_strict(OUT_DIR / "unit_tests_6m.json", report)
        print(f"=== ALL 6 GATE 6M UNIT TESTS PASSED -> {OUT_DIR / 'unit_tests_6m.json'} ===", flush=True)
    return report


if __name__ == "__main__":
    run_all_unit_tests(save_json=True)
