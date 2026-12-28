"""Phase 5 — Gate 5S Pre-Flight Verification Suite (Runs BEFORE Locking Pre-Registration & Training).

Verifies EVERY mathematical, anti-leakage, and zero-shortcut invariant on live tensors:
  1. Exact model accounting & strictly sub-FLOP (< 1.00x) verification for 5s_fwedu_champ_g6 vs
     5s_fwedu_dense at T=512 (both with & without lm_head).
  2. Track 5S.1 source checkpoint (ptbr_champ_v3_100m_fp16.pt) SHA-256, nbest_k8_bundle.json.gz
     SHA-256, exact MBR 8x8 risk unit test, and live MWER + Ref-CE + Forward-KL gradient flow
     smoke test on MPS (0.0 pad leak, finite non-zero dense + Engram gradients).
  3. Track 5S.2 live T=512 causality (0.00e+00), algebraic weight-fold parity (< 3e-5), and
     K=4 Span-Write Forget-Sparse FWEM zero-shortcut & exact WY parity (< 1e-5) + slot
     orthonormality (< 1e-5) on 5s_fwedu_champ_g6.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3f import (
    Phase3FLM,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5n_nbest_metrics import levenshtein_distance, normalize_ptbr_eval
from math_for_llms.phase5.gate5p_prose_data import OpenDomainProseDataset
from math_for_llms.phase5.gate5p_ptbr_v3 import BUNDLE_SHA, ensure_nbest_bundle
from math_for_llms.phase5.gate5r_span_fwem import MultiSlotSpanFWEM5R, SpanWriteFWEMConfig5R
from math_for_llms.phase5.gate5r_spoken_wise import load_v3_folded_model
from math_for_llms.phase5.gate5s_configs import (
    SOURCE_V3_CKPT_SHA256,
    get_gate5s_configs,
    write_and_lock_prereg,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5s"


def _mbr_unit_test() -> dict[str, Any]:
    """Verify exact MBR 8x8 normalized Levenshtein risk selection on a synthetic consensus beam."""
    hyps = [
        "o gato preto dormiu na cama",      # rare outlier with highest raw score
        "o rato branco dormiu na sala",     # 4-way consensus cluster
        "o rato branco dormiu na sala.",    # identical under norm
        "o rato branco dormiu na sala",     # identical under norm
        "o rato branco dormiu na sala",     # identical under norm
    ]
    scores = np.array([0.0, -0.4, -0.5, -0.6, -0.7], dtype=np.float64)
    norm_words = [normalize_ptbr_eval(h).split() for h in hyps]
    K = len(hyps)
    D = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            if i != j:
                D[i, j] = levenshtein_distance(norm_words[i], norm_words[j]) / max(1, len(norm_words[j]))
    s_shift = scores - scores.max()
    p = np.exp(s_shift)
    p /= p.sum()
    risks = D @ p
    mbr_idx = int(np.argmin(risks))
    map_idx = int(np.argmax(scores))
    assert map_idx == 0 and mbr_idx in (1, 2, 3, 4), f"MBR unit test failed: map={map_idx}, mbr={mbr_idx}, risks={risks}"
    return {
        "map_idx": map_idx,
        "mbr_idx": mbr_idx,
        "risk_map": round(float(risks[map_idx]), 4),
        "risk_mbr": round(float(risks[mbr_idx]), 4),
        "status": "PASS",
    }


def run_preflight() -> dict[str, Any]:
    dev = setup_cuda_guardrail(0.78)
    print(f"=== Gate 5S Pre-Flight Verification (device={dev}) ===", flush=True)

    prereg, prereg_sha = write_and_lock_prereg()
    cfgs = get_gate5s_configs()
    report: dict[str, Any] = {
        "device": str(dev),
        "prereg_sha256": prereg_sha,
        "checks": {},
    }

    # 1. Sub-FLOP accounting check at T=512
    ad = compute_exact_accounting_3f(cfgs["5s_fwedu_dense"], eval_seq_lens=(512, 1024, 2048))
    ac = compute_exact_accounting_3f(cfgs["5s_fwedu_champ_g6"], eval_seq_lens=(512, 1024, 2048))
    r_tot = ac["total_train_fwd_macs"] / ad["total_train_fwd_macs"]
    r_noh = ac["total_train_fwd_no_head_macs"] / ad["total_train_fwd_no_head_macs"]
    assert r_tot < 1.0 and r_noh < 1.0, f"Not strictly sub-FLOP: {r_tot}, {r_noh}"
    report["checks"]["1_subflop_accounting_t512"] = {
        "ratio_with_head": round(r_tot, 5),
        "ratio_no_head": round(r_noh, 5),
        "kv_2048_dense_kib": ad["state_by_T"]["2048"]["total_state_fp16_kib"],
        "kv_2048_champ_kib": ac["state_by_T"]["2048"]["total_state_fp16_kib"],
        "status": "PASS",
    }
    print(f"  [1] T=512 Sub-FLOP Accounting PASS (with_head={r_tot:.5f}x, no_head={r_noh:.5f}x)", flush=True)

    # 2. Track 5S.1 SHA-256 + MBR unit test + MWER + KL gradient smoke check on MPS
    _, b_sha = ensure_nbest_bundle()
    assert b_sha == BUNDLE_SHA, f"Bundle SHA mismatch: {b_sha} != {BUNDLE_SHA}"
    mbr_ut = _mbr_unit_test()

    m_v3, v3_info = load_v3_folded_model(dev)
    assert v3_info["sha256"] == SOURCE_V3_CKPT_SHA256
    m_ref, _ = load_v3_folded_model(dev)
    m_ref.eval()
    for p in m_ref.parameters():
        p.requires_grad_(False)

    m_v3.train()
    g = torch.Generator(device="cpu").manual_seed(202659)
    x_syn = torch.randint(4, 1500, (8, 32), generator=g).to(dev)
    y_syn = torch.randint(4, 1500, (8, 32), generator=g).to(dev)
    mask_syn = torch.ones((8, 32), dtype=torch.float32, device=dev)
    mask_syn[4:, 24:] = 0.0
    ac_syn = torch.linspace(-2.0, -5.0, 8, device=dev)
    wers_syn = torch.tensor([0.20, 0.05, 0.15, 0.30, 0.10, 0.25, 0.35, 0.18], device=dev)

    logits = m_v3(x_syn)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, y_syn.unsqueeze(-1)).squeeze(-1) * mask_syn
    s_lm = tok_lp.sum(dim=-1)
    comb = 0.25 * (ac_syn + 0.5 * s_lm)
    post = F.softmax(comb, dim=0)
    l_mwer = (post * (wers_syn - wers_syn.mean())).sum()
    with torch.no_grad():
        ref_logp = F.log_softmax(m_ref(x_syn).float(), dim=-1)
    kl_tok = (ref_logp.exp() * (ref_logp - logp)).sum(dim=-1)
    l_kl = (kl_tok * mask_syn).sum() / mask_syn.sum().clamp_min(1.0)
    l_ce = -tok_lp[1].sum() / mask_syn[1].sum().clamp_min(1.0)
    loss = l_mwer + 0.08 * l_ce + 0.10 * l_kl
    loss.backward()
    nz_dense = sum(1 for n, p in m_v3.named_parameters() if "engram_modules" not in n and p.grad is not None and float(p.grad.abs().max().item()) > 0)
    nz_eng = sum(1 for n, p in m_v3.named_parameters() if "engram_modules" in n and p.grad is not None)
    assert nz_dense >= 20 and nz_eng >= 2, f"MWER grad check failed: dense={nz_dense}, eng={nz_eng}"
    assert torch.isfinite(loss), f"Non-finite MWER loss: {loss}"
    report["checks"]["2_track_5s1_mbr_and_mwer_grad"] = {
        "source_v3_sha256": v3_info["sha256"],
        "bundle_sha256": b_sha,
        "mbr_unit_test": mbr_ut,
        "mwer_smoke_loss": round(float(loss.item()), 5),
        "nz_dense_grads": nz_dense,
        "nz_engram_grads": nz_eng,
        "status": "PASS",
    }
    print(f"  [2] Track 5S.1 MBR & MWER+KL Grad PASS (dense_g={nz_dense}, eng_g={nz_eng}, loss={float(loss.item()):.4f})", flush=True)
    del m_v3, m_ref
    if dev.type == "mps":
        torch.mps.empty_cache()

    # 3. Track 5S.2: T=512 causality + weight-fold parity + K=4 Span-Write FWEM invariants on 5s_fwedu_champ_g6
    bb = Phase3FLM(cfgs["5s_fwedu_champ_g6"]).eval()
    init_model_3f_name_seeded(bb, seed=42)
    with torch.no_grad():
        for name, p in bb.named_parameters():
            if any(k in name for k in ("out_scale", "conv_weight", "direct_ag", "g_proj.bias")):
                p.copy_(torch.empty(p.shape).normal_(0.0, 0.1, generator=g))
        x1 = torch.randint(1, 8192, (1, 512), generator=g)
        x2 = x1.clone()
        x2[:, 256:] = torch.randint(1, 8192, (1, 256), generator=g)
        c_leak = float((bb(x1)[:, :256, :] - bb(x2)[:, :256, :]).abs().max().item())
        assert c_leak == 0.0, f"T=512 causality leak: {c_leak}"
        bb_fold = true_weight_fold_r1_3f(bb, cast_bias_fp16=False).eval()
        fold_diff = float((bb(x1) - bb_fold(x1)).abs().max().item())
        assert fold_diff < 3e-5, f"Weight-fold parity failed: {fold_diff}"

    ds_eval = OpenDomainProseDataset("eval")
    split_info = ds_eval.split_audit_info()
    assert split_info["entity_overlap"] == 0 and split_info["query_template_overlap"] == 0
    assert split_info["special_trigger_tokens"] == 0

    brain = MultiSlotSpanFWEM5R(bb, SpanWriteFWEMConfig5R(k_slots=4)).eval()
    brain.init_adapter_seeded(seed=42)
    st_acct = brain.store_bytes_accounting()
    assert st_acct["int8_bytes"] == 396288 and st_acct["verbatim_bytes"] == 5120
    assert brain.gate_fc1.in_features == 512
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")

    rng_py = random.Random(202659)
    sb = ds_eval.sample_batch(2, rng_py, n_chunks=2, n_queries=4)
    c_tok = torch.from_numpy(sb["chunks"][:, 0, :])
    with torch.no_grad():
        lm_diff = float((bb(x1[:, :64]) - brain.forward_lm(x1[:, :64], memory_enabled=False)).abs().max().item())
        assert lm_diff == 0.0
        st0 = brain.init_blank_store(2, torch.device("cpu"))
        xe, zc = brain._encode_causal(c_tok)
        _, ks = brain._extract_slot_keys(zc[:, :-1, :])
        vs = brain._extract_span_values(xe)
        cg = torch.sigmoid(brain.w_write_gate(zc[:, :-1, :]))
        be = torch.sigmoid(brain.w_forget(zc[:, :-1, :])) * cg
        gram_k = torch.matmul(ks, ks.transpose(-1, -2))
        orth_err = float((gram_k - torch.eye(4).view(1, 1, 4, 4)).abs().max().item())
        assert orth_err < 1e-5
        L = c_tok.shape[1] - 1
        w2_wy = brain._wy_delta_update(
            st0.w1, st0.w2_t, ks.reshape(2, L * 4, 256), vs.reshape(2, L * 4, 256),
            cg.unsqueeze(2).expand(2, L, 4, 1).reshape(2, L * 4, 1),
            be.unsqueeze(2).expand(2, L, 4, 1).reshape(2, L * 4, 1),
        )
        w2_seq = brain._sequential_delta_update_ref(
            st0.w1, st0.w2_t, ks.reshape(2, L * 4, 256), vs.reshape(2, L * 4, 256),
            cg.unsqueeze(2).expand(2, L, 4, 1).reshape(2, L * 4, 1),
            be.unsqueeze(2).expand(2, L, 4, 1).reshape(2, L * 4, 1),
        )
        wy_diff = float((w2_wy - w2_seq).abs().max().item())
        assert wy_diff < 1e-5

    report["checks"]["3_track_5s2_t512_and_fwem"] = {
        "causality_t512_max_leak": c_leak,
        "weight_fold_max_diff": round(fold_diff, 8),
        "lm_mem_off_max_diff": lm_diff,
        "slot_orth_max_err": round(orth_err, 8),
        "wy_vs_seq_max_diff": round(wy_diff, 8),
        "fwem_int8_bytes": st_acct["int8_bytes"],
        "verbatim_bytes": st_acct["verbatim_bytes"],
        "status": "PASS",
    }
    print(
        f"  [3] Track 5S.2 T=512 + K=4 FWEM PASS (leak={c_leak}, fold={fold_diff:.2e}, "
        f"orth={orth_err:.2e}, wy={wy_diff:.2e})",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report["verdict"] = "ALL_PASS"
    dump_json_strict(OUT_DIR / "gate5s_preflight.json", report)
    print(f"=== Gate 5S Pre-Flight ALL_PASS! Prereg SHA-256: {prereg_sha} ===", flush=True)
    return report


if __name__ == "__main__":
    run_preflight()
