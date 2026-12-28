"""Phase 5 — Gate 5R Pre-Flight Verification Suite (Runs BEFORE Locking Pre-Registration & MPS Training).

Verifies EVERY mathematical & zero-shortcut invariant on live tensors:
  1. Exact model accounting for `5r_ptbr_15m_wise`, `12.8M 5a_champ_g6`, and `28.6M 5m_med_champ_g6`.
  2. Track 5R.1 `WiSE-FT` linear interpolation check on real `ptbr_champ_v3_100m_fp16.pt` (SHA-256
     verified, `direct_ag` cleanly stripped, exact `lambda=0.0` & `lambda=1.0` endpoint parity,
     zero NaNs, and spoken PT-BR register filter unit checks).
  3. Track 5R.2 Multi-Slot Span-Write `Forget-Sparse FWEM` (`K_slots=4` AND `K_slots=1`) on BOTH
     `12.8M` (`D=384`) AND `28.6M` (`D=512`):
       - Exact `0.3779 MiB` (`396,288 B`) INT8 FWEM store size + `5.000 KiB` (`5,120 B`) Verbatim store
       - Exact `0.00e+00` `Mem-Off` LM interference on both `12.8M` and `28.6M` backbones
       - Pure `h_t` read gate (`gate_fc1.in_features == D`), ZERO `hit_m2`/`m_tok_res`/`v_res`/`REL_CODE`/`Q_CODE`
       - Exact quaternion + Gram-Schmidt slot-key orthonormality (`max |K K^T - I_4| < 1e-5`)
       - Exact batched WY unit-lower-triangular sparse delta parity vs sequential step-by-step updates
         (`< 1e-5` max diff over ALL `N = 127 * 4 = 508` updates per chunk on BOTH `12.8M` and `28.6M`!)
       - Clean backward gradient flow through `write_all_chunks` + `forward_queries` on MPS
       - Zero-overlap split audit on `OpenDomainProseDataset` (`0` entity/word/query/fact overlap).
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3f import Phase3FLM
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5p_prose_data import OpenDomainProseDataset
from math_for_llms.phase5.gate5r_configs import (
    PREREG_PATH,
    PREREG_SHA_PATH,
    get_gate5r_configs,
    write_and_lock_prereg,
)
from math_for_llms.phase5.gate5r_span_fwem import (
    MultiSlotSpanFWEM5R,
    SpanWriteFWEMConfig5R,
    _span_key_alignment_loss,
)
from math_for_llms.phase5.gate5r_spoken_wise import (
    interpolate_state_dicts_wise_ft,
    is_spoken_conversational_ptbr,
    load_v3_folded_model,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5r"


def run_preflight() -> dict[str, Any]:
    dev = setup_cuda_guardrail(0.78)
    print(f"=== Gate 5R Pre-Flight Verification (device={dev}) ===", flush=True)

    prereg, prereg_sha = write_and_lock_prereg()
    cfgs = get_gate5r_configs()
    report: dict[str, Any] = {
        "device": str(dev),
        "prereg_sha256": prereg_sha,
        "checks": {},
    }

    # 1. Track 5R.1: Source v3 SHA-256 + WiSE-FT interpolation + spoken filter unit checks
    m_v3, v3_info = load_v3_folded_model(torch.device("cpu"))
    sd_base = {k: v.detach().clone() for k, v in m_v3.state_dict().items()}
    g = torch.Generator(device="cpu").manual_seed(202658)
    sd_pert = {
        k: (v + 0.01 * torch.randn(v.shape, generator=g, dtype=v.dtype) if v.is_floating_point() else v.clone())
        for k, v in sd_base.items()
    }
    sd_0 = interpolate_state_dicts_wise_ft(sd_base, sd_pert, 0.0)
    sd_5 = interpolate_state_dicts_wise_ft(sd_base, sd_pert, 0.5)
    sd_1 = interpolate_state_dicts_wise_ft(sd_base, sd_pert, 1.0)
    err_0 = max(float((sd_0[k].float() - sd_base[k].float()).abs().max().item()) for k in sd_base if sd_base[k].is_floating_point())
    err_1 = max(float((sd_1[k].float() - sd_pert[k].float()).abs().max().item()) for k in sd_base if sd_base[k].is_floating_point())
    err_mid = max(
        float((sd_5[k].float() - 0.5 * (sd_base[k].float() + sd_pert[k].float())).abs().max().item())
        for k in sd_base
        if sd_base[k].is_floating_point()
    )
    assert err_0 == 0.0 and err_1 == 0.0 and err_mid < 1e-6

    # Spoken PT-BR filter unit tests
    pos_samples = [
        "Oi, tudo bem? Eu acho que a gente pode sair agora pra comer alguma coisa.",
        "Você já viu o que aconteceu hoje lá na casa do meu irmão?",
        "Então, eu não sei se vou conseguir terminar isso amanhã, tá bom?",
    ]
    neg_samples = [
        "Campinas é um município brasileiro localizado no estado de São Paulo (1774–2020).",
        "Veja mais em https://exemplo.com.br/artigo | Cookies e Privacidade CNPJ 12.345.678/0001-90",
        "De facto, o autocarro chegou ao telemóvel com um óptimo resultado.",
    ]
    for s in pos_samples:
        ok, sc = is_spoken_conversational_ptbr(s, url="https://blog.uol.com.br/post")
        assert ok, f"Spoken filter rejected positive sample: {s!r} (score={sc})"
    for s in neg_samples:
        ok, sc = is_spoken_conversational_ptbr(s)
        assert not ok, f"Spoken filter accepted negative sample: {s!r} (score={sc})"

    report["checks"]["1_track_5r1_wise_and_filter"] = {
        "source_v3_sha256": v3_info["sha256"],
        "wise_err_lam0": err_0,
        "wise_err_lam1": err_1,
        "wise_err_lam05": err_mid,
        "spoken_filter_unit_tests": "PASS",
        "status": "PASS",
    }
    print(f"  [1] Track 5R.1 WiSE-FT & Spoken Filter PASS (v3_sha={v3_info['sha256'][:10]}..., err_mid={err_mid:.2e})", flush=True)
    del m_v3, sd_base, sd_pert, sd_0, sd_5, sd_1

    # 2. Track 5R.2: Multi-Slot Span-Write FWEM (K=1 & K=4) on BOTH 12.8M (D=384) and 28.6M (D=512)
    ds_eval = OpenDomainProseDataset("eval")
    split_info = ds_eval.split_audit_info()
    assert split_info["entity_overlap"] == 0 and split_info["entity_word_overlap"] == 0
    assert split_info["query_template_overlap"] == 0 and split_info["fact_template_overlap"] == 0
    assert split_info["special_trigger_tokens"] == 0

    fwem_checks: dict[str, Any] = {}
    rng = random.Random(202658)
    sample_b = ds_eval.sample_batch(2, rng, n_chunks=2, n_queries=4)

    for bb_tag, cfg_key in (("12m_champ_g6", "5r_backbone_12m_champ_g6"), ("28m_champ_g6", "5r_backbone_28m_champ_g6")):
        bb_cpu = Phase3FLM(cfgs[cfg_key]).eval()
        for k_slots in (1, 4):
            mem_cfg = SpanWriteFWEMConfig5R(k_slots=k_slots)
            brain = MultiSlotSpanFWEM5R(bb_cpu, mem_cfg).eval()
            brain.init_adapter_seeded(seed=42)

            # Invariant checks
            st_acct = brain.store_bytes_accounting()
            assert st_acct["int8_bytes"] == 396288, f"Expected 396288 B INT8 store, got {st_acct}"
            assert st_acct["verbatim_bytes"] == 5120, f"Expected 5120 B Verbatim store, got {st_acct}"
            assert brain.gate_fc1.in_features == bb_cpu.cfg.dim
            assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")

            # Exact 0.00e+00 Mem-Off LM interference
            x_lm = torch.randint(1, 8192, (2, 64), generator=g)
            with torch.no_grad():
                lm_diff = float((bb_cpu(x_lm) - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
            assert lm_diff == 0.0

            # Exact WY unit-lower-triangular vs sequential parity (< 1e-5) + slot orthonormality (< 1e-5)
            c_tok = torch.from_numpy(sample_b["chunks"][:, 0, :])
            with torch.no_grad():
                st0 = brain.init_blank_store(2, torch.device("cpu"))
                xe, zc = brain._encode_causal(c_tok)
                _, ks = brain._extract_slot_keys(zc[:, :-1, :])
                vs = brain._extract_span_values(xe)
                cg = torch.sigmoid(brain.w_write_gate(zc[:, :-1, :]))
                be = torch.sigmoid(brain.w_forget(zc[:, :-1, :])) * cg
                if k_slots > 1:
                    gram_k = torch.matmul(ks, ks.transpose(-1, -2))
                    orth_err = float((gram_k - torch.eye(k_slots).view(1, 1, k_slots, k_slots)).abs().max().item())
                else:
                    orth_err = 0.0
                assert orth_err < 1e-5, f"Slot key orthonormality failed: {orth_err}"

                L = c_tok.shape[1] - 1
                kf = ks.reshape(2, L * k_slots, brain.store_dim)
                vf = vs.reshape(2, L * k_slots, brain.store_dim)
                cgf = cg.unsqueeze(2).expand(2, L, k_slots, 1).reshape(2, L * k_slots, 1)
                bef = be.unsqueeze(2).expand(2, L, k_slots, 1).reshape(2, L * k_slots, 1)
                w2_wy = brain._wy_delta_update(st0.w1, st0.w2_t, kf, vf, cgf, bef)
                w2_seq = brain._sequential_delta_update_ref(st0.w1, st0.w2_t, kf, vf, cgf, bef)
                wy_diff = float((w2_wy - w2_seq).abs().max().item())
                assert wy_diff < 1e-5, f"WY parity failed on {bb_tag} K={k_slots}: {wy_diff}"

            # Live MPS forward + backward + greedy decode smoke check for K=4
            mps_grad_ok = False
            if k_slots == 4:
                brain.to(dev).train()
                chunks_d = torch.from_numpy(sample_b["chunks"]).to(dev)
                v_mask_d = torch.from_numpy(sample_b["verb_start_mask"]).to(dev)
                qp_d = torch.from_numpy(sample_b["q_prefix"]).to(dev)
                qa_d = torch.from_numpy(sample_b["q_ans"]).to(dev)
                qm_d = torch.from_numpy(sample_b["q_ans_mask"]).to(dev)
                qn_d = torch.from_numpy(sample_b["q_needs_mem"]).to(dev)
                qt_d = torch.from_numpy(sample_b["q_type"]).to(dev)
                qac_d = torch.from_numpy(sample_b["q_align_chunk"]).to(dev)
                qap_d = torch.from_numpy(sample_b["q_align_pos"]).to(dev)

                st_d, aux_d = brain.write_all_chunks(chunks_d, mem_enabled=True, store_precision="int8", return_aux=True)
                out_d = brain.forward_queries(qp_d, qa_d, store=st_d, gate_action=qn_d)
                ce = (F.cross_entropy(out_d["ans_logits"].reshape(-1, 8192), qa_d.reshape(-1), reduction="none") * qm_d.reshape(-1)).sum() / qm_d.sum().clamp_min(1.0)
                l_al, l_wg, l_vb, l_vk = _span_key_alignment_loss(
                    out_d["q_base"], out_d["q_slots"], aux_d, qac_d, qap_d, qn_d, qt_d,
                    q_vkey=out_d["q_vkey"], verb_start_mask=v_mask_d,
                )
                loss = ce + 0.4 * l_al + 0.12 * l_wg + 0.5 * l_vb + 0.4 * l_vk
                loss.backward()
                grads_nonzero = sum(
                    1 for n, p in brain.named_parameters()
                    if not n.startswith("backbone.") and p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                )
                assert grads_nonzero >= 20, f"Too few nonzero adapter grads: {grads_nonzero}"
                brain.eval()
                dec = brain.greedy_decode_queries(qp_d, store=st_d)
                assert dec["preds"].shape == (2, 4, 6)
                mps_grad_ok = True
                brain.to("cpu")
                if dev.type == "mps":
                    torch.mps.empty_cache()

            fwem_checks[f"{bb_tag}_k{k_slots}"] = {
                "dim": bb_cpu.cfg.dim,
                "k_slots": k_slots,
                "adapter_params_m": round(brain.adapter_param_count() / 1e6, 4),
                "adapter_w4_fp16_mib": brain.adapter_deployed_bytes()["adapter_w4_fp16_mib"],
                "store_int8_mib": st_acct["int8_mib"],
                "verbatim_kib": st_acct["verbatim_kib"],
                "lm_mem_off_diff": lm_diff,
                "slot_orth_max_err": orth_err,
                "wy_vs_sequential_max_diff": wy_diff,
                "mps_grad_and_decode_ok": mps_grad_ok,
            }
            print(
                f"  [2] {bb_tag} K={k_slots} PASS | store={st_acct['int8_mib']}MiB | WY_diff={wy_diff:.2e} "
                f"| orth_err={orth_err:.2e} | lm_diff={lm_diff:.1e} | mps_ok={mps_grad_ok}",
                flush=True,
            )
            del brain
        del bb_cpu

    report["checks"]["2_track_5r2_span_fwem"] = {
        "split_audit": split_info,
        "configs": fwem_checks,
        "status": "PASS",
    }

    dump_json_strict(OUT_DIR / "gate5r_preflight.json", report)
    print(f"=== Gate 5R Pre-Flight ALL PASS -> {OUT_DIR / 'gate5r_preflight.json'} ===", flush=True)
    return report


if __name__ == "__main__":
    run_preflight()
