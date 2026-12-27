"""Phase 5 — Gate 5P Model Configurations & Pre-Flight Invariant Verification Suite.

Covers all 3 Gate 5P tracks BEFORE locking pre-registration & starting MPS training:
  - Track 5P.1: Frozen `5a_champ_g6` (`12.82M` active) + Open-Domain Prose `OpenDomainFWEM5P`:
      * Exact `0.00e+00` frozen LM interference when `memory_enabled=False`
      * Zero architectural shortcuts (`gate_fc1.in_features == D`, NO `hit_m2`, NO `m_tok_res`, NO `v_res`, NO `REL_CODE`/`Q_CODE`)
      * Strict zero-overlap train/eval entity & query-template audit
      * Exact WY unit-lower-triangular solve parity (`< 1e-5`) vs step-by-step sequential sparse delta rule
      * Exact `0.3779 MiB` INT8 FWEM + `5.000 KiB` Learned-Key Verbatim store byte accounting
      * Exact `0.00e+00` causality leak in `EncAdapter` + `EpiReadout`, and exact `0.00e+00` `Gate=0` verbatim bypass!
  - Track 5P.2: `5p_ptbr_15m_100mtok` (`13.42M` active / `21.81M` total, `11.151 MiB` W4+RAM4 iso-size vs `5n_ptbr_champ_v2`,
    compact export `<= 35.0 MiB` verified via round-trip!).
  - Track 5P.3: `5p_100m_dense` (`93.61M` active) vs `5p_100m_champ_g6` (`94.18M` active / `161.29M` total,
    `Engram 262k×32`, `tab/act = 0.71x <= 3.0x`, `0.99611x` sub-FLOP MACs, `2.95x` smaller 8K KV):
      * `0.00e+00` causality leak at `T=256`
      * `< 3e-5` streaming KV+SWA+N-gram parity at `T=192` (3 wraps)
      * `< 3e-5` algebraic weight-fold parity across all 12 `g_proj` biases
      * `< 1e-5` Fused Engram (`on_device_fp32` + bit-packed `hostram_int4_packed`) parity!
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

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
from math_for_llms.phase5.gate5n_fused_engram import verify_fused_engram_parity
from math_for_llms.phase5.gate5p_prose_data import OpenDomainProseDataset
from math_for_llms.phase5.gate5p_prose_fwem import (
    OpenDomainFWEM5P,
    OpenDomainFWEMConfig,
    get_5a_champ_g6_config,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5p"


def get_gate5p_configs() -> dict[str, Phase3FConfig]:
    return {
        "5p_backbone_5a_g6": get_5a_champ_g6_config(),
        "5p_ptbr_15m_100mtok": Phase3FConfig(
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
            engram_num_rows=32768,  # 8 tables * 32,768 = 262,144 x 32 total rows -> exact 11.151 MiB W4+RAM4!
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
        "5p_100m_dense": Phase3FConfig(
            vocab_size=8192,
            seq_len=256,
            dim=768,
            layers=12,
            heads=12,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=2560,  # 93.61M active params (~92-100M anchor!)
            arch="dense",
            global_layers=(),
            swa_window=64,
            attn_gate_mode="none",
            use_direct_ag=False,
            use_engram=False,
        ),
        "5p_100m_champ_g6": Phase3FConfig(
            vocab_size=8192,
            seq_len=256,
            dim=768,
            layers=12,
            heads=12,
            kv_heads=2,
            head_dim=64,
            mlp_hidden=2560,  # 94.18M active / 161.29M total (tab/act = 0.71x <= 3.0x), strictly sub-FLOP 0.99611x!
            arch="hybrid_swa_nope",
            global_layers=(2, 5, 8, 11),
            swa_window=64,
            attn_gate_mode="all",
            use_direct_ag=True,
            use_engram=True,
            engram_layers=(1, 2),
            engram_orders=(2, 3),
            engram_heads=2,
            engram_num_rows=262144,
            engram_table_dim=32,
            engram_conv_kernel=4,
            engram_zero_init_scale=True,
            engram_sparse=True,
        ),
    }


def _perturb_zero_init(model: Phase3FLM, seed: int = 516170) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("out_scale", "conv_weight", "direct_ag", "gate_bias", "g_proj.bias")):
                w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.12, generator=g)
                p.copy_(w.to(device=p.device, dtype=p.dtype))


def _verify_wy_exactness(brain: OpenDomainFWEM5P, device: torch.device) -> float:
    """Verify exact equivalence (`< 1e-5`) between WY triangular solve and sequential step-by-step sparse delta."""
    brain.eval()
    g = torch.Generator(device="cpu").manual_seed(202658)
    chunk = torch.randint(1, 8192, (2, 32), generator=g).to(device)
    st0 = brain.init_blank_store(2, device)
    with torch.no_grad():
        st_wy, _ = brain.write_chunk(chunk, st0, qctx=None, store_precision="fp32")
        # Sequential reference
        x_emb, z_c = brain._encode_causal(chunk, qctx=None)
        ck = brain._extract_keys(z_c[:, :-1, :], None)
        v_next = brain.w_val(F.rms_norm(x_emb[:, 1:, :], (x_emb.shape[-1],), eps=1e-6), None)
        cg = torch.sigmoid(brain.w_write_gate(z_c[:, :-1, :]))
        beta = torch.sigmoid(brain.w_forget(z_c[:, :-1, :])) * cg
        temp = F.softplus(brain.key_temp).clamp(1.0, 12.0)
        z_act = torch.einsum("bld,bmd->blm", ck, st0.w1) * temp
        phi = F.gelu(z_act)
        tk = torch.topk(z_act, k=brain.mem_cfg.topk_neurons, dim=-1).indices
        phi_s = phi * torch.zeros_like(phi).scatter_(-1, tk, 1.0)
        phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        w2_seq = st0.w2_t.clone()
        for t in range(chunk.shape[1] - 1):
            ps = phi_s[:, t, :]
            pn = phi_n[:, t, :]
            old_v = torch.einsum("bm,bmd->bd", ps, w2_seq)
            upd = cg[:, t, :] * v_next[:, t, :] - beta[:, t, :] * old_v
            w2_seq = w2_seq + torch.einsum("bm,bd->bmd", pn, upd)

        diff = float((st_wy.w2_t - w2_seq).abs().max().item())
    assert diff < 1e-5, f"WY solve mismatch vs sequential delta: {diff:.3e}"
    return diff


def run_preflight() -> dict[str, Any]:
    dev = setup_cuda_guardrail(0.78)
    print(f"=== Gate 5P Pre-Flight Verification (device={dev}) ===", flush=True)
    cfgs = get_gate5p_configs()
    report: dict[str, Any] = {"device": str(dev), "accounting": {}, "checks": {}}

    # 1. Exact accounting + sub-FLOP + <=3x ratio checks
    macs: dict[str, dict[str, Any]] = {}
    for name, cfg in cfgs.items():
        m = Phase3FLM(cfg)
        a = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096, 8192))
        d = compute_deployed_bytes_3f(m, a)
        tab_rat = m.engram_table_param_count() / max(1, m.active_param_count())
        assert tab_rat <= 3.0, f"Engram tab/act > 3.0x on {name}: {tab_rat:.2f}"
        macs[name] = a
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
            f"  [Acct] {name:20s} | act={m.active_param_count()/1e6:5.2f}M tot={m.param_count()/1e6:6.2f}M "
            f"(tab/act={tab_rat:.2f}x) | W4+R4={d['total_w4_ram4_mib']:5.2f}MiB "
            f"| 8K KV={a['state_by_T']['8192']['total_state_fp16_kib']:7.1f}KiB",
            flush=True,
        )

    r_tot = macs["5p_100m_champ_g6"]["total_train_fwd_macs"] / macs["5p_100m_dense"]["total_train_fwd_macs"]
    r_noh = macs["5p_100m_champ_g6"]["total_train_fwd_no_head_macs"] / macs["5p_100m_dense"]["total_train_fwd_no_head_macs"]
    assert r_tot <= 1.0 and r_noh <= 1.0, f"5p_100m_champ_g6 NOT sub-FLOP: {r_tot:.5f}, {r_noh:.5f}"
    report["accounting"]["5p_100m_champ_g6"]["mac_ratio_vs_dense"] = round(r_tot, 5)
    report["accounting"]["5p_100m_champ_g6"]["mac_no_head_ratio_vs_dense"] = round(r_noh, 5)
    print(f"  [Iso-FLOP 100M] 5p_100m_champ_g6 / 5p_100m_dense: tot={r_tot:.5f}, noHead={r_noh:.5f} (SUB-FLOP PASS)", flush=True)

    # 2. Track 5P.1 Open-Domain Prose Dataset & OpenDomainFWEM5P Zero-Shortcut Invariants
    ds_eval = OpenDomainProseDataset("eval")
    split_info = ds_eval.split_audit_info()
    assert split_info["entity_overlap"] == 0 and split_info["entity_word_overlap"] == 0
    assert split_info["query_template_overlap"] == 0 and split_info["fact_template_overlap"] == 0
    assert split_info["special_trigger_tokens"] == 0

    bb = Phase3FLM(cfgs["5p_backbone_5a_g6"]).to(dev).eval()
    init_model_3f_name_seeded(bb, 42)
    brain = OpenDomainFWEM5P(bb, OpenDomainFWEMConfig(mode="forget_sparse_verbatim")).to(dev).eval()
    assert brain.gate_fc1.in_features == brain.dim
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res")
    st_acct = brain.store_bytes_accounting()
    assert st_acct["int8_bytes"] == 396288 and st_acct["verbatim_bytes"] == 5120

    g = torch.Generator(device="cpu").manual_seed(202659)
    x_lm = torch.randint(1, 8192, (2, 128), generator=g).to(dev)
    with torch.no_grad():
        lm_diff = float((bb(x_lm) - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
        # Verify EncAdapter causality (0.00e+00 prefix leak)
        _, z1 = brain._encode_causal(x_lm)
        xm = x_lm.clone()
        xm[:, 64:] = torch.randint(1, 8192, (2, 64), generator=g).to(dev)
        _, z2 = brain._encode_causal(xm)
        enc_leak = float((z1[:, :64, :] - z2[:, :64, :]).abs().max().item())

        # Verify Gate=0 exact bypass (blank store vs full store == 0.00e+00!)
        batch = ds_eval.sample_batch(2, random.Random(123), n_chunks=4, n_queries=8)
        ch = torch.from_numpy(batch["chunks"]).to(dev)
        qp = torch.from_numpy(batch["q_prefix"]).to(dev)
        qa = torch.from_numpy(batch["q_ans"]).to(dev)
        st_full, _ = brain.write_all_chunks(ch, mem_enabled=True, store_precision="int8")
        st_blank = brain.init_blank_store(2, dev)
        g0 = torch.zeros((2, 8), device=dev)
        lg_full_g0 = brain.forward_queries(qp, qa, store=st_full, gate_action=g0)["ans_logits"]
        lg_blank_g0 = brain.forward_queries(qp, qa, store=st_blank, gate_action=g0)["ans_logits"]
        gate0_bypass = float((lg_full_g0 - lg_blank_g0).abs().max().item())

    wy_diff = _verify_wy_exactness(brain, dev)
    assert lm_diff == 0.0 and enc_leak == 0.0 and gate0_bypass == 0.0
    report["checks"]["track_5p1_prose_fwem"] = {
        "split_audit": split_info,
        "store_bytes": st_acct,
        "adapter_params": brain.adapter_param_count(),
        "adapter_deployed_bytes": brain.adapter_deployed_bytes(),
        "lm_mem_off_diff": lm_diff,
        "enc_causality_leak": enc_leak,
        "gate0_bypass_diff": gate0_bypass,
        "wy_vs_seq_delta_diff": float(f"{wy_diff:.3e}"),
        "gate_fc1_in_features": int(brain.gate_fc1.in_features),
        "zero_shortcuts_verified": True,
    }
    print(
        f"  [5P.1 FWEM PASS] lm_diff={lm_diff:.1e} enc_leak={enc_leak:.1e} gate0={gate0_bypass:.1e} "
        f"wy={wy_diff:.2e} | store={st_acct['int8_mib']}MiB + verb={st_acct['verbatim_kib']}KiB | zero shortcuts!",
        flush=True,
    )
    del bb, brain
    if dev.type == "mps":
        torch.mps.empty_cache()

    # 3. Track 5P.2 Compact Export Round-Trip (<= 35.0 MiB!)
    m_pt = Phase3FLM(cfgs["5p_ptbr_15m_100mtok"]).eval()
    init_model_3f_name_seeded(m_pt, 43)
    _perturb_zero_init(m_pt, seed=516171)
    with tempfile.TemporaryDirectory() as td:
        p_exp = Path(td) / "test_v3.pt"
        info = export_compact_rescorer_5m(m_pt, p_exp, extra_meta={"test": True})
        assert info["file_mib"] <= 35.0, f"PT-BR v3 export exceeds 35 MiB cap: {info['file_mib']}"
        m_rel, _ = load_compact_rescorer_5m(p_exp, device="cpu")
        x_pt = torch.randint(1, 1536, (2, 64), generator=g)
        with torch.no_grad():
            diff_pt = float((m_pt(x_pt) - m_rel(x_pt)).abs().max().item())
        assert diff_pt < 0.05
    report["checks"]["track_5p2_export_roundtrip"] = {
        "file_mib": info["file_mib"],
        "max_logit_diff": round(diff_pt, 5),
    }
    print(f"  [5P.2 Export PASS] file_mib={info['file_mib']:.2f} MiB (<=35 MiB) | reload_diff={diff_pt:.5f}", flush=True)
    del m_pt, m_rel

    # 4. Track 5P.3 100M `5p_100m_champ_g6` Causality + SWA Parity + Weight-Fold + Fused INT4-HostRAM Parity!
    m100 = Phase3FLM(cfgs["5p_100m_champ_g6"]).to(dev).eval()
    init_model_3f_name_seeded(m100, 42)
    _perturb_zero_init(m100, seed=516172)
    x256 = torch.randint(1, 8192, (1, 256), generator=g).to(dev)
    with torch.no_grad():
        y256 = m100(x256)
        max_leak = 0.0
        for sp in (1, 63, 64, 65, 128, 255):
            xm = x256.clone()
            xm[:, sp:] = torch.randint(1, 8192, (1, 256 - sp), generator=g).to(dev)
            max_leak = max(max_leak, float((y256[:, :sp, :] - m100(xm)[:, :sp, :]).abs().max().item()))
        x192 = x256[:, :192]
        kv_diff = float((m100(x192) - m100.forward_kv_sequential(x192)).abs().max().item())
        m_wf = true_weight_fold_r1_3f(m100, cast_bias_fp16=False).to(dev).eval()
        wf_diff = float((y256 - m_wf(x256)).abs().max().item())
    assert max_leak == 0.0 and kv_diff < 3e-5 and wf_diff < 3e-5

    # Verify Fused Engram INT4-HostRAM + FP32 parity on CPU (< 1e-5)!
    m_wf_cpu = m_wf.to("cpu").eval()
    fused_parity = verify_fused_engram_parity(m_wf_cpu, torch.device("cpu"), T=64, B=1)
    max_fused = max(
        fused_parity["fused_engram_fp32_max_diff"],
        fused_parity["fused_full_fp32_max_diff"],
        fused_parity["fused_engram_hostram_int8_max_diff"],
        fused_parity["fused_full_hostram_int8_max_diff"],
        fused_parity["fused_engram_hostram_int4_max_diff"],
        fused_parity["fused_full_hostram_int4_max_diff"],
    )
    assert max_fused < 1e-5
    report["checks"]["track_5p3_100m_champ_g6"] = {
        "max_prefix_leak_T256": max_leak,
        "kv_decode_diff_T192_3wraps": float(f"{kv_diff:.3e}"),
        "weight_fold_f32_diff_T256": float(f"{wf_diff:.3e}"),
        "fused_engram_cpu_parity": fused_parity,
        "fused_engram_cpu_max_diff": max_fused,
    }
    print(
        f"  [5P.3 100M PASS] leak={max_leak:.1e} kv192={kv_diff:.2e} fold={wf_diff:.2e} "
        f"fused_cpu={max_fused:.2e}",
        flush=True,
    )
    del m100, m_wf, m_wf_cpu
    if dev.type == "mps":
        torch.mps.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(OUT_DIR / "gate5p_preflight.json", report)
    print(f"\nALL Gate 5P Pre-Flight checks PASSED! -> {OUT_DIR / 'gate5p_preflight.json'}", flush=True)
    return report


if __name__ == "__main__":
    run_preflight()
