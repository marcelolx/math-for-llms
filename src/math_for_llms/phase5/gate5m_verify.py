"""Phase 5 — Gate 5M Pre-Flight Verification Suite.

Verifies ALL Gate 5M invariants BEFORE locking pre-registration & starting MPS training:
  1. Exact accounting table (active params, total params, Engram table/active ratio <= 3.0x,
     strictly sub-FLOP train MACs both with & without lm_head, W4+R4 MiB, 4K & 8K KV bytes)
     for Small (12.8M), Medium (28.6M), Large (58.8M), and PT-BR (13.4M).
  2. Live non-zero `5m_lrg_champ_g6` (`58.81M` active, `12L`, `g6` all-12-layer gating, `direct_ag`,
     `Engram 131k x 32`) checks on MPS:
     - 0.00e+00 causality leak at T=256
     - < 3e-5 streaming KV+SWA+N-gram decode parity at T=256 and T=512 (8 wraps)
     - < 3e-5 algebraic weight-fold parity (`true_weight_fold_r1_3f` folding all 12 `g_proj` biases!)
     - Multi-Stream (`arXiv:2605.12460`) continuous-patch prefill (`P=64`) -> discrete text decode (`T=32`):
       * 0.00e+00 lookahead causality leak across continuous->discrete boundary
       * 0.00e+00 Engram leakage/contamination on continuous patches (lookup AND Conv1d(k=4))
       * < 3e-5 exact streaming KV+SWA+N-gram parity (both step-by-step AND chunked prefill->decode!)
  3. Exact `SparseAdam` untouched-row invariance (`0.00e+00` delta) on `5m_med_champ_g6`.
  4. Compact rescorer export/reload round-trip on `5m_ptbr_champ_g6`: verifies file size <= 32 MiB
     and reload logit fidelity!
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase5.gate5m_model import (
    dump_json_strict,
    export_compact_rescorer_5m,
    load_compact_rescorer_5m,
    verify_multimodal_prefill_to_decode,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5m"


def get_gate5m_configs() -> dict[str, Phase3FConfig]:
    return {
        "5m_small_champ": Phase3FConfig(
            vocab_size=8192, seq_len=256, dim=384, layers=6, heads=6, kv_heads=2, head_dim=64,
            mlp_hidden=1024, arch="hybrid_swa_nope", global_layers=(2, 5), swa_window=64,
            attn_gate_mode="global", use_direct_ag=True, use_engram=True,
            engram_layers=(1, 2), engram_orders=(2, 3), engram_heads=2,
            engram_num_rows=65536, engram_table_dim=32, engram_conv_kernel=4,
            engram_zero_init_scale=True, engram_sparse=True,
        ),
        "5m_med_dense": Phase3FConfig(
            vocab_size=8192, seq_len=256, dim=512, layers=8, heads=8, kv_heads=2, head_dim=64,
            mlp_hidden=1536, arch="dense", global_layers=(), swa_window=64,
            attn_gate_mode="none", use_direct_ag=False, use_engram=False,
        ),
        "5m_med_champ_g6": Phase3FConfig(
            vocab_size=8192, seq_len=256, dim=512, layers=8, heads=8, kv_heads=2, head_dim=64,
            mlp_hidden=1536, arch="hybrid_swa_nope", global_layers=(2, 5, 7), swa_window=64,
            attn_gate_mode="all", use_direct_ag=True, use_engram=True,
            engram_layers=(1, 2), engram_orders=(2, 3), engram_heads=2,
            engram_num_rows=131072, engram_table_dim=32, engram_conv_kernel=4,
            engram_zero_init_scale=True, engram_sparse=True,
        ),
        "5m_lrg_dense": Phase3FConfig(
            vocab_size=8192, seq_len=256, dim=640, layers=12, heads=10, kv_heads=2, head_dim=64,
            mlp_hidden=1792, arch="dense", global_layers=(), swa_window=64,
            attn_gate_mode="none", use_direct_ag=False, use_engram=False,
        ),
        "5m_lrg_champ_g6": Phase3FConfig(
            vocab_size=8192, seq_len=256, dim=640, layers=12, heads=10, kv_heads=2, head_dim=64,
            mlp_hidden=1792, arch="hybrid_swa_nope", global_layers=(2, 5, 8, 11), swa_window=64,
            attn_gate_mode="all", use_direct_ag=True, use_engram=True,
            engram_layers=(1, 2), engram_orders=(2, 3), engram_heads=2,
            engram_num_rows=131072, engram_table_dim=32, engram_conv_kernel=4,
            engram_zero_init_scale=True, engram_sparse=True,
        ),
        "5m_ptbr_dense": Phase3FConfig(
            vocab_size=1536, seq_len=256, dim=384, layers=8, heads=6, kv_heads=2, head_dim=64,
            mlp_hidden=1024, arch="dense", global_layers=(), swa_window=64,
            attn_gate_mode="none", use_direct_ag=False, use_engram=False,
        ),
        "5m_ptbr_champ_g6": Phase3FConfig(
            vocab_size=1536, seq_len=256, dim=384, layers=8, heads=6, kv_heads=2, head_dim=64,
            mlp_hidden=1024, arch="hybrid_swa_nope", global_layers=(2, 5, 7), swa_window=64,
            attn_gate_mode="all", use_direct_ag=True, use_engram=True,
            engram_layers=(1, 2), engram_orders=(2, 3), engram_heads=2,
            engram_num_rows=16384, engram_table_dim=32, engram_conv_kernel=4,
            engram_zero_init_scale=True, engram_sparse=True,
        ),
    }


def _perturb_zero_init(model: Phase3FLM, seed: int = 514159) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("out_scale", "conv_weight", "direct_ag", "gate_bias", "g_proj.bias")):
                w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.12, generator=g)
                p.copy_(w.to(device=p.device, dtype=p.dtype))


def run_preflight() -> dict:
    dev = setup_cuda_guardrail(0.78)
    print(f"=== Gate 5M Pre-Flight Verification (device={dev}) ===", flush=True)
    cfgs = get_gate5m_configs()
    report: dict = {"device": str(dev), "accounting": {}, "checks": {}}

    # 1. Exact accounting + sub-FLOP + <=3x ratio checks
    macs_by_name: dict[str, dict] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
        d = compute_deployed_bytes_3f(m, a)
        tab_rat = m.engram_table_param_count() / max(1, m.active_param_count())
        assert tab_rat <= 3.0, f"Engram table/active ratio exceeded 3.0x on {name}: {tab_rat:.2f}x"
        macs_by_name[name] = a
        report["accounting"][name] = {
            "active_params": m.active_param_count(),
            "active_params_m": round(m.active_param_count() / 1e6, 4),
            "total_params": m.param_count(),
            "total_params_m": round(m.param_count() / 1e6, 4),
            "engram_table_params": m.engram_table_param_count(),
            "engram_table_to_active_ratio": round(tab_rat, 3),
            "total_train_fwd_macs": a["total_train_fwd_macs"],
            "total_train_fwd_no_head_macs": a["total_train_fwd_no_head_macs"],
            "kv_4k_fp16_kib": a["state_by_T"]["4096"]["total_state_fp16_kib"],
            "kv_8k_fp16_kib": a["state_by_T"]["8192"]["total_state_fp16_kib"],
            **d,
        }
        print(
            f"  [Acct] {name:16s} | act={m.active_param_count()/1e6:5.2f}M tot={m.param_count()/1e6:5.2f}M "
            f"(tab/act={tab_rat:.2f}x) | W4+R4={d['total_w4_ram4_mib']:5.2f}MiB | 4K={a['state_by_T']['4096']['total_state_fp16_kib']:7.1f}KiB "
            f"8K={a['state_by_T']['8192']['total_state_fp16_kib']:7.1f}KiB",
            flush=True,
        )

    for dense_k, champ_k in [
        ("5m_med_dense", "5m_med_champ_g6"),
        ("5m_lrg_dense", "5m_lrg_champ_g6"),
        ("5m_ptbr_dense", "5m_ptbr_champ_g6"),
    ]:
        r_tot = macs_by_name[champ_k]["total_train_fwd_macs"] / macs_by_name[dense_k]["total_train_fwd_macs"]
        r_noh = macs_by_name[champ_k]["total_train_fwd_no_head_macs"] / macs_by_name[dense_k]["total_train_fwd_no_head_macs"]
        assert r_tot <= 1.0 and r_noh <= 1.0, f"{champ_k} is NOT sub-FLOP vs {dense_k}: {r_tot:.5f}, {r_noh:.5f}"
        report["accounting"][champ_k]["mac_ratio_vs_dense"] = round(r_tot, 5)
        report["accounting"][champ_k]["mac_no_head_ratio_vs_dense"] = round(r_noh, 5)
        print(f"  [Iso-FLOP] {champ_k} / {dense_k}: tot={r_tot:.5f}, noHead={r_noh:.5f} (SUB-FLOP PASS)", flush=True)

    # 2. Live non-zero 5m_lrg_champ_g6 (58.8M active, 12L g6 + direct_ag + Engram 131k x 32) verification
    m_lrg = Phase3FLM(cfgs["5m_lrg_champ_g6"]).to(dev).eval()
    init_model_3f_name_seeded(m_lrg, 42)
    _perturb_zero_init(m_lrg, seed=514159)

    g = torch.Generator(device="cpu").manual_seed(202650)
    x_256 = torch.randint(1, 8192, (2, 256), generator=g).to(dev)
    with torch.no_grad():
        y_256 = m_lrg(x_256)
        max_leak = 0.0
        for sp in (1, 3, 63, 64, 65, 128, 255):
            x_mut = x_256.clone()
            x_mut[:, sp:] = torch.randint(1, 8192, (2, 256 - sp), generator=g).to(dev)
            max_leak = max(max_leak, float((y_256[:, :sp, :] - m_lrg(x_mut)[:, :sp, :]).abs().max().item()))
        diff_kv256 = float((y_256 - m_lrg.forward_kv_sequential(x_256)).abs().max().item())

        x_512 = torch.randint(1, 8192, (1, 512), generator=g).to(dev)
        diff_kv512 = float((m_lrg(x_512) - m_lrg.forward_kv_sequential(x_512)).abs().max().item())

        # Weight fold all 12 layers including all 12 g_proj biases!
        m_wf = true_weight_fold_r1_3f(m_lrg, cast_bias_fp16=False).to(dev).eval()
        diff_wf32 = float((y_256 - m_wf(x_256)).abs().max().item())
        assert all(b.direct_ag is None for b in m_wf.blocks)
        del m_wf

    assert max_leak == 0.0 and diff_kv256 < 3e-5 and diff_kv512 < 3e-5 and diff_wf32 < 3e-5
    report["checks"]["lrg_champ_g6_core"] = {
        "max_prefix_leak_T256": max_leak,
        "kv_decode_diff_T256": float(f"{diff_kv256:.3e}"),
        "kv_decode_diff_T512_8wraps": float(f"{diff_kv512:.3e}"),
        "weight_fold_f32_diff_T256": float(f"{diff_wf32:.3e}"),
    }
    print(
        f"  [Lrg Core PASS] leak={max_leak:.1e} | kv256={diff_kv256:.2e} | kv512={diff_kv512:.2e} | fold32={diff_wf32:.2e}",
        flush=True,
    )

    # 3. Multi-Stream (arXiv:2605.12460) continuous-patch prefill -> decode verification on 5m_lrg_champ_g6!
    mm_res = verify_multimodal_prefill_to_decode(m_lrg, dev, P=64, T_txt=32, B=2, seed=202651)
    report["checks"]["lrg_multimodal_prefill_to_decode"] = mm_res
    print(
        f"  [Multi-Stream PASS] boundary_leak={mm_res['boundary_causality_leak']:.1e} "
        f"| patch_eng_leak={mm_res['patch_engram_leak']:.1e} | conv_bleed={mm_res['interleaved_conv1d_patch_bleed']:.1e} "
        f"| step_stream={mm_res['step_stream_max_diff_all']:.2e} | chunk_dec={mm_res['chunk_decode_max_diff']:.2e}",
        flush=True,
    )
    del m_lrg
    if dev.type == "mps":
        torch.mps.empty_cache()

    # 4. SparseAdam untouched-row invariance check on 5m_med_champ_g6
    m_sp = Phase3FLM(cfgs["5m_med_champ_g6"]).to(dev).train()
    init_model_3f_name_seeded(m_sp, 42)
    _perturb_zero_init(m_sp, seed=514159)
    tab0 = m_sp.engram_modules["1"].tables[0]
    w0 = tab0.weight.detach().clone()
    opt_sp = torch.optim.SparseAdam([p for n, p in m_sp.named_parameters() if ".tables." in n], lr=3e-3, betas=(0.9, 0.95))
    x_tiny = torch.randint(1, 8192, (2, 16), device=dev)
    m_sp(x_tiny).pow(2).mean().backward()
    touched = tab0.weight.grad.coalesce().indices()[0].unique()
    opt_sp.step()
    deltas = (tab0.weight.detach() - w0).abs().amax(dim=-1)
    untouched_mask = torch.ones(tab0.num_embeddings, dtype=torch.bool, device=dev)
    untouched_mask[touched] = False
    max_untouched = float(deltas[untouched_mask].max().item())
    max_touched = float(deltas[touched].max().item())
    assert max_untouched == 0.0 and max_touched > 0.0
    report["checks"]["sparse_adam_invariance"] = {
        "touched_rows": int(touched.numel()),
        "untouched_rows": int(untouched_mask.sum().item()),
        "max_untouched_delta": max_untouched,
        "max_touched_delta": float(f"{max_touched:.3e}"),
    }
    print(f"  [SparseAdam PASS] touched={touched.numel()} | untouched={int(untouched_mask.sum().item())} (delta=0.0)", flush=True)
    del m_sp, opt_sp, w0, deltas
    if dev.type == "mps":
        torch.mps.empty_cache()

    # 5. Compact PT-BR rescorer export/reload round-trip check
    m_pt = Phase3FLM(cfgs["5m_ptbr_champ_g6"]).eval()
    init_model_3f_name_seeded(m_pt, 42)
    _perturb_zero_init(m_pt, seed=514159)
    with tempfile.TemporaryDirectory() as td:
        exp_p = Path(td) / "test_ptbr_fp16.pt"
        exp_info = export_compact_rescorer_5m(m_pt, exp_p, extra_meta={"test": True})
        assert exp_info["file_mib"] <= 32.0, f"Export too large: {exp_info['file_mib']} MiB"
        m_rel, _meta = load_compact_rescorer_5m(exp_p, device="cpu")
        x_pt = torch.randint(1, 1536, (2, 64), generator=g)
        with torch.no_grad():
            diff_rel = float((m_pt(x_pt) - m_rel(x_pt)).abs().max().item())
        assert diff_rel < 0.05, f"Reload logit diff unexpectedly large: {diff_rel}"
    report["checks"]["ptbr_compact_export_roundtrip"] = {
        "file_mib": exp_info["file_mib"],
        "max_logit_diff_fp16_int8_vs_fp32": round(diff_rel, 5),
    }
    print(f"  [PT-BR Export PASS] file_mib={exp_info['file_mib']:.2f} MiB (<=32 MiB) | reload_diff={diff_rel:.5f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(OUT_DIR / "gate5m_preflight.json", report)
    print(f"\nALL Gate 5M Pre-Flight checks PASSED! -> {OUT_DIR / 'gate5m_preflight.json'}", flush=True)
    return report


if __name__ == "__main__":
    run_preflight()
