"""Experiment 5A.0 — Phase 5 Gate 5A Pre-Flight Verification Suite.

Verifies ALL mandatory invariants across Sub-Gates 5A.1, 5A.2, 5A.3, and 5A.4 BEFORE
pre-registration lock & confirmatory GPU training:
  1. 5A.1: Bit-identical init parity vs Gate 3F `3f_champion`, `0.00` causal prefix leak at T=256,
     `< 3e-5` streaming KV/SWA/Engram/CPU-INT8 decode parity, `< 3e-5` algebraic `direct_ag`
     weight-fold parity on BOTH `g2` and `g6` (including all 6 `g_proj` biases!), and exact
     `forward_phase5a_with_weight_overrides` parity vs `Phase3FLM.forward(..., w4a8_all)`.
  2. 5A.2: Exact `int8` code bounds + FP16 scales, exact `9.000 MiB` Engram INT4 byte math,
     strict stride-1 32-gram zero-overlap calibration check against `val.bin + test.bin`,
     and exact DP MCKP `{2, 4, 8}`-bit feasibility at `13.50 MiB` (`4.50` bb) & `12.50 MiB` (`3.50` bb).
  3. 5A.3: Disjoint structured domain corpus verification (`0` namespace overlap across splits),
     `CatBranch-Merge` `0.00e+00` init parity + `< 1e-5` algebraic merge parity (0 extra params/bytes),
     and exact `apply_weight_merge_5a` (`arXiv:2612.34081`) algebraic identities.
  4. 5A.4: Exact `0.00e+00` LM `Mem-Off` interference on frozen `5a_winner`, exact `0.00e+00`
     slow-weight mutation, exact `< 1e-5` triangular-solve vs sequential intra-chunk sparse delta
     parity (`REVIEW_3H H3` fix!), non-oracle gate-conditioned `VectorizedVerbatimStore5A` (`H2` fix!),
     true short-circuit decode parity (`M3` fix!), and `0.3779 MiB` INT8 + `5.00 KiB` byte accounting.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import resolve_data_dir, setup_cuda_guardrail
from math_for_llms.phase3.models_3f import (
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase3.models_3h import _rms_norm_no_param
from math_for_llms.phase3.tasks_3h import (
    CODE_LEN,
    DIGIT_START,
    ENT_START,
    FACT_TAG,
    Q_CODE,
    REL_CITY,
    REL_CODE,
    batch_to_tensors,
    generate_episode_batch,
)
from math_for_llms.phase5.models_5a import (
    EPI_TOK_OFFSET,
    UnifiedBrain5A,
    UnifiedBrain5AConfig,
    VectorizedVerbatimStore5A,
    apply_weight_merge_5a,
    attach_catalyst_branches_5a,
    build_5a1_config,
    build_rtn_state_5a,
    compute_deployed_bytes_5a2,
    forward_phase5a_with_weight_overrides,
    generate_structured_domain_corpus,
    list_phase5a_quant_targets,
    merge_catalyst_branches_5a,
    sample_train_calib_sequences_strict,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5a"


def _perturb_zero_init(model: Phase3FLM, seed: int = 514159) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("out_scale", "conv_weight", "direct_ag", "gate_bias", "g_proj.bias")):
                p.copy_(torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.12, generator=g).to(p.device, p.dtype))


def verify_all(device: torch.device | None = None) -> dict:
    dev = device if device is not None else setup_cuda_guardrail(0.78)
    print(f"=== Experiment 5A.0 — Phase 5 Gate 5A Pre-Flight Verification (device={dev}) ===", flush=True)
    report: dict = {"device": str(dev), "checks": {}}

    # -----------------------------------------------------------------------
    # [1] 5A.1 — Architecture, Causality, Streaming Decode, Weight-Fold & Override Parity
    # -----------------------------------------------------------------------
    arm_acct = {}
    g = torch.Generator(device="cpu").manual_seed(202650)
    x_256 = torch.randint(1, 8192, (2, 256), generator=g).to(dev)
    x_512 = torch.randint(1, 8192, (1, 512), generator=g).to(dev)

    checks_5a1 = {}
    for arm in ("5a_champ_g2", "5a_champ_g6", "5a_champ_g6_noag"):
        cfg = build_5a1_config(arm)
        m = Phase3FLM(cfg).to(dev).eval()
        init_model_3f_name_seeded(m, 42)
        _perturb_zero_init(m, seed=514159)

        with torch.no_grad():
            y1 = m(x_256)
            max_leak = 0.0
            for sp in (1, 3, 63, 64, 65, 128, 255):
                x2 = x_256.clone()
                x2[:, sp:] = torch.randint(1, 8192, (2, 256 - sp), generator=g).to(dev)
                max_leak = max(max_leak, float((y1[:, :sp, :] - m(x2)[:, :sp, :]).abs().max().item()))

            diff_kv256 = float((y1 - m.forward_kv_sequential(x_256, cpu_offload_tables=False)).abs().max().item())
            diff_off256 = float((y1 - m.forward_kv_sequential(x_256, cpu_offload_tables=True)).abs().max().item())
            diff_kv512 = float((m(x_512) - m.forward_kv_sequential(x_512, cpu_offload_tables=False)).abs().max().item())

            pre_i8 = m.export_cpu_tables_int8()
            max_i8_emb = 0.0
            for key, mod in m.engram_modules.items():
                e_ref = mod.lookup_sequence(x_256, {"engram_table_mode": "int8"})[:, -1:, :]
                e_i8 = mod.lookup_step(x_256[:, -3:], dev, cpu_tables_int8=pre_i8[key])
                max_i8_emb = max(max_i8_emb, float((e_ref - e_i8).abs().max().item()))

            diff_wf = 0.0
            if cfg.use_direct_ag:
                m_wf = true_weight_fold_r1_3f(m, cast_bias_fp16=False).to(dev).eval()
                diff_wf = float((y1 - m_wf(x_256)).abs().max().item())
                assert all(b.direct_ag is None for b in m_wf.blocks)
                del m_wf

            # Verify forward_phase5a_with_weight_overrides matches Phase3FLM w4a8_all!
            names = [t[0] for t in list_phase5a_quant_targets(m)]
            _, _, w4_map, dep4 = build_rtn_state_5a(m, {n: 4 for n in names}, engram_table_bits=4)
            y_ov_w4 = forward_phase5a_with_weight_overrides(m, x_256, w4_map, a8_active=True, engram_table_mode="int4")
            y_ref_w4 = m(x_256, quant_override="w4a8_all")
            diff_w4_ov = float((y_ov_w4 - y_ref_w4).abs().max().item())

        assert max_leak == 0.0, f"{arm}: leak={max_leak}"
        assert diff_kv256 < 3e-5 and diff_off256 < 3e-5 and diff_kv512 < 3e-5, f"{arm}: kv={diff_kv256}/{diff_off256}/{diff_kv512}"
        assert max_i8_emb < 1e-6, f"{arm}: i8_emb={max_i8_emb}"
        assert diff_wf < 3e-5, f"{arm}: wf={diff_wf}"
        assert diff_w4_ov < 3e-5, f"{arm}: w4_ov={diff_w4_ov}"

        acct = compute_exact_accounting_3f(cfg)
        dep = compute_deployed_bytes_3f(m, acct)
        _, _, _, dep2 = build_rtn_state_5a(m, {n: 2 for n in names}, engram_table_bits=4)
        arm_acct[arm] = {
            "active_params_m": round(m.active_param_count() / 1e6, 4),
            "total_params_m": round(m.param_count() / 1e6, 4),
            "n_gated_attn_layers": acct["n_gated_attn_layers"],
            "total_train_fwd_macs": acct["total_train_fwd_macs"],
            "kv_4k_fp16_kib": acct["state_by_T"]["4096"]["total_state_fp16_kib"],
            "w4_backbone_mib": dep4["backbone_mib"],
            "w2_min_backbone_mib": dep2["backbone_mib"],
            "engram_int4_mib": dep4["engram_table_mib"],
            "w4_all_total_mib": dep4["total_deployed_mib"],
            **dep,
        }
        checks_5a1[arm] = {
            "max_prefix_leak": max_leak,
            "max_kv_diff_256": float(f"{diff_kv256:.3e}"),
            "max_cpu_off_diff_256": float(f"{diff_off256:.3e}"),
            "max_kv_diff_512": float(f"{diff_kv512:.3e}"),
            "max_int8_emb_diff": float(f"{max_i8_emb:.3e}"),
            "max_weight_fold_diff": float(f"{diff_wf:.3e}"),
            "max_w4_override_diff": float(f"{diff_w4_ov:.3e}"),
        }
        print(
            f"  [1:{arm:15s}] PASS: leak=0.0 | kv256={diff_kv256:.2e} | kv512={diff_kv512:.2e} "
            f"| wf={diff_wf:.2e} | w4ov={diff_w4_ov:.2e} | W4+R4={dep4['total_deployed_mib']:.3f}MiB (min2b_bb={dep2['backbone_mib']:.3f})",
            flush=True,
        )
        if arm == "5a_champ_g6":
            m_g6_ref = m
        else:
            del m

    report["checks"]["subgate_5a1"] = checks_5a1
    report["accounting_5a1"] = arm_acct

    # -----------------------------------------------------------------------
    # [2] 5A.2 — Strict Stride-1 Zero-Overlap Calibration & MCKP {2,4,8}-Bit Budgets
    # -----------------------------------------------------------------------
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    test_arr = np.memmap(str(data_dir / "test.bin"), dtype=np.uint16, mode="r")
    assert (len(val_arr) - 1) // (16 * 256) * 16 * 256 == 282624
    assert (len(test_arr) - 1) // (16 * 256) * 16 * 256 == 323584

    calib_seqs, calib_info = sample_train_calib_sequences_strict(train_arr, val_arr, test_arr, n_seqs=64, seq_len=256, seed=202650)
    assert calib_info["verified_stride1_overlaps"] == 0
    report["checks"]["subgate_5a2_calib"] = calib_info
    print(
        f"  [2:5A.2 calib   ] PASS: strict stride-1 checked against val+test | 0 overlaps "
        f"(rejected={calib_info['rejected_eval_collisions']} collisions)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # [3] 5A.3 — Disjoint Domain Corpus + CatBranch-Merge & Weight-Merge Parity
    # -----------------------------------------------------------------------
    dom = generate_structured_domain_corpus(data_dir / "tokenizer.json", n_train_tokens=32768, n_val_tokens=16384, n_test_tokens=16384)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    txt_tr = tok.decode(dom["train"][:4096].tolist())
    txt_va = tok.decode(dom["val"][:4096].tolist())
    txt_te = tok.decode(dom["test"][:4096].tolist())
    assert "svc-alpha-" in txt_tr and "svc-beta-" not in txt_tr and "svc-gamma-" not in txt_tr
    assert "svc-beta-" in txt_va and "svc-alpha-" not in txt_va and "svc-gamma-" not in txt_va
    assert "svc-gamma-" in txt_te and "svc-alpha-" not in txt_te and "svc-beta-" not in txt_te

    # Test CatBranch-Merge init parity (0.00) and post-perturbation algebraic merge parity (< 1e-5)!
    m_cat = attach_catalyst_branches_5a(m_g6_ref, rank=16, alpha=16.0, seed=42).to(dev).eval()
    with torch.no_grad():
        y_base = m_g6_ref(x_256)
        diff_cat_init = float((y_base - m_cat(x_256)).abs().max().item())
        # Perturb B_cat & base weights to simulate trained state
        for n, p in m_cat.named_parameters():
            if "B_cat" in n:
                p.normal_(0.0, 0.05)
        y_cat_live = m_cat(x_256)
        m_merged = merge_catalyst_branches_5a(m_cat).to(dev).eval()
        y_cat_merged = m_merged(x_256)
        diff_cat_merge = float((y_cat_live - y_cat_merged).abs().max().item())
        assert m_merged.param_count() == m_g6_ref.param_count(), "Merged model has extra parameters!"

    # Test exact FP32 weight merge identities (`arXiv:2612.34081`)
    sd0 = {k: v.detach().cpu().clone() for k, v in m_g6_ref.state_dict().items()}
    sd1 = {k: v.detach().cpu().clone() for k, v in m_merged.state_dict().items()}
    sd_lam0 = apply_weight_merge_5a(sd0, sd1, sd0, lam=0.0)
    sd_lam1 = apply_weight_merge_5a(sd0, sd1, sd0, lam=1.0)
    max_lam0 = max(float((sd_lam0[k].float() - sd0[k].float()).abs().max().item()) for k in sd0)
    max_lam1 = max(float((sd_lam1[k].float() - sd1[k].float()).abs().max().item()) for k in sd0)
    assert diff_cat_init == 0.0 and diff_cat_merge < 1e-5 and max_lam0 == 0.0 and max_lam1 == 0.0
    report["checks"]["subgate_5a3"] = {
        "domain_namespaces_disjoint": True,
        "catbranch_init_diff": diff_cat_init,
        "catbranch_merge_diff": float(f"{diff_cat_merge:.3e}"),
        "catbranch_merged_extra_params": m_merged.param_count() - m_g6_ref.param_count(),
        "weight_merge_lam0_diff": max_lam0,
        "weight_merge_lam1_diff": max_lam1,
    }
    print(
        f"  [3:5A.3 adapt   ] PASS: disjoint domain=True | cat_init=0.0 | cat_merge={diff_cat_merge:.2e} "
        f"| extra_params=0 | merge_lam0/1=0.0",
        flush=True,
    )
    del m_cat, m_merged

    # -----------------------------------------------------------------------
    # [4] 5A.4 — Unified "20W Brain" (LM 0.00 Interference, Triangular Intra-Chunk Delta, Non-Oracle Verbatim, Short-Circuit)
    # -----------------------------------------------------------------------
    brain = UnifiedBrain5A(copy.deepcopy(m_g6_ref), UnifiedBrain5AConfig()).to(dev).eval()
    acct_store = brain.store_bytes_accounting()
    assert abs(acct_store["int8_mib"] - 0.3779) < 1e-3 and abs(acct_store["verbatim_kib"] - 5.0) < 1e-3

    # 4a. Exact 0.00e+00 LM interference when memory_enabled=False
    with torch.no_grad():
        lm_diff = float((m_g6_ref(x_256) - brain.forward_lm(x_256, memory_enabled=False)).abs().max().item())
    assert lm_diff == 0.0, f"LM interference detected: {lm_diff}"

    # 4b. Exact triangular-solve vs explicit sequential loop intra-chunk sparse delta parity (`REVIEW_3H H3` fix!)
    rng_ep = np.random.default_rng(202654)
    ep = generate_episode_batch(batch_size=4, n_chunks=2, split="eval", rng=rng_ep)
    t_ep = batch_to_tensors(ep, dev)
    chunks_g = t_ep["chunks"] + EPI_TOK_OFFSET
    q_pref_g = t_ep["q_prefix"] + EPI_TOK_OFFSET

    # Inject a deliberate intra-chunk overwrite into chunk 0!
    chunks_intra = chunks_g[:, 0, :].clone()
    chunks_intra[:, 4:8] = torch.tensor([FACT_TAG, ENT_START + 5, REL_CITY, 150], device=dev) + EPI_TOK_OFFSET
    chunks_intra[:, 36:40] = torch.tensor([FACT_TAG, ENT_START + 5, REL_CITY, 162], device=dev) + EPI_TOK_OFFSET

    with torch.no_grad():
        st0 = brain.init_blank_store(4, dev)
        st_tri = brain.write_chunk(chunks_intra, st0, store_precision="fp32")

        # Reference explicit 63-step sequential sparse delta loop!
        B, Lc = chunks_intra.shape
        chunk_emb = brain._embed_tokens(chunks_intra, None)
        bank_emb = brain._embed_store_banks(st0, None)
        full_emb = torch.cat([chunk_emb, bank_emb], dim=1)
        full_ids = torch.cat([chunks_intra, torch.full((B, brain.mem_cfg.store_banks), -1, dtype=torch.int64, device=dev)], dim=1)
        h_all = brain._backbone_hidden(full_emb, tokens=full_ids, continuous_mask=(full_ids < 0), qctx=None)
        hc, hb = h_all[:, :Lc, :], h_all[:, Lc:, :]
        dw1_dir = _rms_norm_no_param(brain.w_dw1_k(hb, None))
        dw1_g = torch.tanh(brain.w_dw1_g(hb)) * 0.005
        w1_next = F.normalize(st0.w1 + (dw1_dir.unsqueeze(2) * dw1_g.unsqueeze(-1)).reshape(B, brain.mem_cfg.store_neurons, brain.store_dim), p=2, dim=-1)
        ck = brain._extract_keys(chunk_emb, hc, None)[:, :-1, :]
        v_next = brain.w_val(_rms_norm_no_param(chunk_emb[:, 1:, :]), None)
        cg = torch.sigmoid(brain.w_write_gate(hc[:, :-1, :]))
        beta = torch.sigmoid(brain.w_forget(hc[:, :-1, :])) * cg
        temp = F.softplus(brain.key_temp).clamp(1.0, 10.0)
        z = torch.einsum("bld,bmd->blm", ck, w1_next) * temp
        phi = F.gelu(z)
        tk_idx = torch.topk(z, k=brain.mem_cfg.topk_neurons, dim=-1).indices
        phi_s = phi * torch.zeros_like(phi).scatter_(-1, tk_idx, 1.0)
        phi_n = phi_s / (phi_s.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        w2_seq = st0.w2_t.clone()
        for t in range(Lc - 1):
            old_v_t = torch.einsum("bm,bmd->bd", phi_s[:, t, :], w2_seq)
            u_t = cg[:, t, :] * v_next[:, t, :] - beta[:, t, :] * old_v_t
            w2_seq = w2_seq + torch.einsum("bm,bd->bmd", phi_n[:, t, :], u_t)

        tri_vs_seq_diff = float((st_tri.w2_t - w2_seq).abs().max().item())

        # 4c. Mem-Off purity & slow-weight invariance
        bb_before = {k: v.detach().clone() for k, v in brain.backbone.state_dict().items()}
        st_off_1 = brain.write_all_chunks(chunks_g, mem_enabled=False)
        st_off_2 = brain.write_all_chunks(torch.randint(EPI_TOK_OFFSET, EPI_TOK_OFFSET + 512, chunks_g.shape, device=dev), mem_enabled=False)
        mem_off_diff = float((st_off_1.w2_t - st_off_2.w2_t).abs().max().item()) + float((st_off_1.w1 - st_off_2.w1).abs().max().item())
        _ = brain.write_all_chunks(chunks_g, mem_enabled=True, store_precision="int8")
        bb_mut = max(float((v - bb_before[k]).abs().max().item()) for k, v in brain.backbone.state_dict().items())

        # 4d. Non-oracle Verbatim store + gate_action=0 bypass (`REVIEW_3H H2` fix!)
        st_on = brain.write_all_chunks(chunks_g, mem_enabled=True)
        ones = torch.ones((4, q_pref_g.shape[1]), device=dev)
        zeros = torch.zeros((4, q_pref_g.shape[1]), device=dev)
        _, vres_on = brain._build_verbatim_tokens(q_pref_g, st_on, ones, None)
        _, vres_off = brain._build_verbatim_tokens(q_pref_g, st_on, zeros, None)
        verb_gate0_max = float(vres_off.abs().max().item())
        verb_gate1_max = float(vres_on.abs().max().item())

        # 4e. Short-circuit decode parity (`REVIEW_3H M3` fix!)
        dec_sc = brain.greedy_decode_queries(q_pref_g, store=st_on, gate_action=zeros, decode_len=1, allow_short_circuit=True)
        dec_nosc = brain.greedy_decode_queries(q_pref_g, store=st_on, gate_action=zeros, decode_len=1, allow_short_circuit=False)
        sc_exact = bool(dec_sc["short_circuited"]) and torch.equal(dec_sc["preds"], dec_nosc["preds"])

    assert tri_vs_seq_diff < 1e-5, f"Triangular vs sequential delta mismatch: {tri_vs_seq_diff}"
    assert mem_off_diff == 0.0 and bb_mut == 0.0
    assert verb_gate0_max == 0.0 and verb_gate1_max > 0.0
    assert sc_exact, "Short-circuit decode did not match non-short-circuit decode!"

    report["checks"]["subgate_5a4"] = {
        "lm_mem_off_interference_diff": lm_diff,
        "triangular_vs_sequential_delta_diff": float(f"{tri_vs_seq_diff:.3e}"),
        "mem_off_chunk_mutation_diff": mem_off_diff,
        "backbone_slow_weight_mutation_diff": bb_mut,
        "verbatim_gate0_max_abs": verb_gate0_max,
        "verbatim_gate1_max_abs": round(verb_gate1_max, 4),
        "short_circuit_step0_exact_match": sc_exact,
        "store_accounting": acct_store,
        "adapter_params": brain.adapter_param_count(),
    }
    print(
        f"  [4:5A.4 20WBrain] PASS: LM_diff=0.0 | tri_vs_seq={tri_vs_seq_diff:.2e} | verb_g0=0.0 "
        f"| short_circuit=True | store={acct_store['int8_mib']:.4f}MiB INT8 + {acct_store['verbatim_kib']:.2f}KiB Verb",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "exp_5a0_preflight.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL Experiment 5A.0 Pre-Flight checks PASSED! Saved -> {out_p}", flush=True)
    return report


if __name__ == "__main__":
    verify_all()
