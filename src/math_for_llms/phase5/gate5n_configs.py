"""Phase 5 — Gate 5N Model Configurations & Pre-Flight Invariant Verification.

Defines exact configurations for:
  - Track 5N.1b: `5n_ptbr_champ_v2` (`d=384, 8L, 6h/2kv, mlp=1024, vocab=1536`, `2:1 SWA64-RoPE +
    Global-NoPE + g6 + direct_ag + 2x Engram 32,768x32x8 = 262,144x32` rows -> `11.15 MiB` W4+R4,
    `~33.9 MiB <= 45 MiB` weight-folded FP16+INT8 export).
  - Track 5N.2a: Long-Context `T=1024` `28.6M` controlled bake-off (`2 seeds: 42, 43`, `12.29M` tok):
      * `5n_lc_dense`: Full-RoPE `d=512, 8L, 8h/2kv, mlp=1536, seq_len=1024` (`28.32M` active)
      * `5n_lc_champ_g6`: `2:1 SWA(W=128)-RoPE + Global-NoPE(2,5,7) + all-layer g6 + direct_ag +
        Engram L1-L2 131,072x32` (`28.65M` active, strictly sub-FLOP at `T=1024`!).
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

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
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5n"


def get_gate5n_configs() -> dict[str, Phase3FConfig]:
    return {
        "5n_ptbr_champ_v2": Phase3FConfig(
            vocab_size=1536,
            seq_len=256,
            dim=384,
            layers=8,
            heads=6,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=1024,
            arch="hybrid_swa_nope",
            global_layers=(2, 5, 7),
            swa_window=64,
            attn_gate_mode="all",
            use_direct_ag=True,
            use_engram=True,
            engram_layers=(1, 2),
            engram_orders=(2, 3),
            engram_heads=2,
            engram_num_rows=32768,  # 8 tables x 32,768 = 262,144 x 32 total rows (2x Gate 5M!)
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
        "5n_lc_dense": Phase3FConfig(
            vocab_size=8192,
            seq_len=1024,
            dim=512,
            layers=8,
            heads=8,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=1536,
            arch="dense",
            global_layers=(),
            swa_window=128,
            attn_gate_mode="none",
            use_direct_ag=False,
            use_engram=False,
        ),
        "5n_lc_champ_g6": Phase3FConfig(
            vocab_size=8192,
            seq_len=1024,
            dim=512,
            layers=8,
            heads=8,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=1536,
            arch="hybrid_swa_nope",
            global_layers=(2, 5, 7),
            swa_window=128,
            attn_gate_mode="all",
            use_direct_ag=True,
            use_engram=True,
            engram_layers=(1, 2),
            engram_orders=(2, 3),
            engram_heads=2,
            engram_num_rows=131072,
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
    }


def _perturb_zero_init(model: Phase3FLM, seed: int = 514160) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("out_scale", "conv_weight", "direct_ag", "gate_bias", "g_proj.bias")):
                w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.12, generator=g)
                p.copy_(w.to(device=p.device, dtype=p.dtype))


def run_preflight() -> dict[str, Any]:
    dev = setup_cuda_guardrail(0.78)
    print(f"=== Gate 5N Pre-Flight Verification (device={dev}) ===", flush=True)
    cfgs = get_gate5n_configs()
    report: dict[str, Any] = {"device": str(dev), "accounting": {}, "checks": {}}

    macs_by_name: dict[str, dict[str, Any]] = {}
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
            "kv_1k_fp16_kib": a["state_by_T"]["1024"]["total_state_fp16_kib"],
            "kv_4k_fp16_kib": a["state_by_T"]["4096"]["total_state_fp16_kib"],
            "kv_8k_fp16_kib": a["state_by_T"]["8192"]["total_state_fp16_kib"],
            **d,
        }
        print(
            f"  [Acct] {name:18s} | act={m.active_param_count()/1e6:5.2f}M tot={m.param_count()/1e6:5.2f}M "
            f"(tab/act={tab_rat:.2f}x) | W4+R4={d['total_w4_ram4_mib']:5.2f}MiB "
            f"| 4K={a['state_by_T']['4096']['total_state_fp16_kib']:7.1f}KiB 8K={a['state_by_T']['8192']['total_state_fp16_kib']:7.1f}KiB",
            flush=True,
        )

    # Verify T=1024 sub-FLOP ratio for 5n_lc_champ_g6 vs 5n_lc_dense
    r_tot = macs_by_name["5n_lc_champ_g6"]["total_train_fwd_macs"] / macs_by_name["5n_lc_dense"]["total_train_fwd_macs"]
    r_noh = macs_by_name["5n_lc_champ_g6"]["total_train_fwd_no_head_macs"] / macs_by_name["5n_lc_dense"]["total_train_fwd_no_head_macs"]
    assert r_tot <= 1.0 and r_noh <= 1.0, f"5n_lc_champ_g6 NOT sub-FLOP: {r_tot:.5f}, {r_noh:.5f}"
    report["accounting"]["5n_lc_champ_g6"]["mac_ratio_vs_dense"] = round(r_tot, 5)
    report["accounting"]["5n_lc_champ_g6"]["mac_no_head_ratio_vs_dense"] = round(r_noh, 5)
    print(f"  [Iso-FLOP T=1024] 5n_lc_champ_g6 / 5n_lc_dense: tot={r_tot:.5f}, noHead={r_noh:.5f} (SUB-FLOP PASS)", flush=True)

    # Causality + SWA(W=128) wrap parity + Weight-Fold check on 5n_lc_champ_g6 at T=1024 & T=2048
    m_lc = Phase3FLM(cfgs["5n_lc_champ_g6"]).to(dev).eval()
    init_model_3f_name_seeded(m_lc, 42)
    _perturb_zero_init(m_lc, seed=514160)
    g = torch.Generator(device="cpu").manual_seed(202655)
    x_1024 = torch.randint(1, 8192, (1, 1024), generator=g).to(dev)
    with torch.no_grad():
        y_1024 = m_lc(x_1024)
        max_leak = 0.0
        for sp in (1, 127, 128, 129, 512, 1023):
            xm = x_1024.clone()
            xm[:, sp:] = torch.randint(1, 8192, (1, 1024 - sp), generator=g).to(dev)
            max_leak = max(max_leak, float((y_1024[:, :sp, :] - m_lc(xm)[:, :sp, :]).abs().max().item()))
        # Verify T=384 (3 full SWA W=128 wraps!) sequential KV parity
        x_384 = x_1024[:, :384]
        kv_diff_384 = float((m_lc(x_384) - m_lc.forward_kv_sequential(x_384)).abs().max().item())
        # Verify dynamic RoPE extension at T=2048 (2x) works cleanly and is strictly causal
        x_2048 = torch.randint(1, 8192, (1, 2048), generator=g).to(dev)
        y_2048 = m_lc(x_2048)
        xm_2048 = x_2048.clone()
        xm_2048[:, 1500:] = torch.randint(1, 8192, (1, 548), generator=g).to(dev)
        leak_2048 = float((y_2048[:, :1500, :] - m_lc(xm_2048)[:, :1500, :]).abs().max().item())
        m_wf = true_weight_fold_r1_3f(m_lc, cast_bias_fp16=False).to(dev).eval()
        wf_diff = float((y_1024 - m_wf(x_1024)).abs().max().item())
        del m_wf
    assert max_leak == 0.0 and leak_2048 == 0.0 and kv_diff_384 < 3e-5 and wf_diff < 3e-5
    report["checks"]["lc_champ_g6_T1024_core"] = {
        "max_prefix_leak_T1024": max_leak,
        "max_prefix_leak_T2048_extrap": leak_2048,
        "kv_decode_diff_T384_3wraps": float(f"{kv_diff_384:.3e}"),
        "weight_fold_f32_diff_T1024": float(f"{wf_diff:.3e}"),
    }
    print(
        f"  [LC Core PASS] leak1024={max_leak:.1e} | leak2048={leak_2048:.1e} | kv384={kv_diff_384:.2e} | fold={wf_diff:.2e}",
        flush=True,
    )
    del m_lc
    if dev.type == "mps":
        torch.mps.empty_cache()

    # Compact export round-trip check for 5n_ptbr_champ_v2 (<= 45 MiB cap!)
    m_v2 = Phase3FLM(cfgs["5n_ptbr_champ_v2"]).eval()
    init_model_3f_name_seeded(m_v2, 42)
    _perturb_zero_init(m_v2, seed=514161)
    with tempfile.TemporaryDirectory() as td:
        exp_p = Path(td) / "test_ptbr_v2.pt"
        exp_info = export_compact_rescorer_5m(m_v2, exp_p, extra_meta={"test": True})
        assert exp_info["file_mib"] <= 45.0, f"Export too large: {exp_info['file_mib']} MiB"
        m_rel, _ = load_compact_rescorer_5m(exp_p, device="cpu")
        x_pt = torch.randint(1, 1536, (2, 64), generator=g)
        with torch.no_grad():
            diff_rel = float((m_v2(x_pt) - m_rel(x_pt)).abs().max().item())
        assert diff_rel < 0.05
    report["checks"]["ptbr_v2_compact_export_roundtrip"] = {
        "file_mib": exp_info["file_mib"],
        "max_logit_diff_fp16_int8_vs_fp32": round(diff_rel, 5),
    }
    print(f"  [PT-BR v2 Export PASS] file_mib={exp_info['file_mib']:.2f} MiB (<=45 MiB) | reload_diff={diff_rel:.5f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(OUT_DIR / "gate5n_preflight.json", report)
    print(f"\nALL Gate 5N Pre-Flight checks PASSED! -> {OUT_DIR / 'gate5n_preflight.json'}", flush=True)
    return report


if __name__ == "__main__":
    run_preflight()
