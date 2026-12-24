"""Phase 3 — Gate 3G End-to-End Orchestrator (`3G.1` Micro-LM 3-Seed Frontier + `3G.2` bemtevi v1.0 ASR).

Enforces:
  - Pre-registration lock (`results/phase3_gate3g/gate3g_prereg.json` must exist & hash logged)
  - Strictly < 3.2 GB peak VRAM (`mem_frac=0.78`) in pure FP32 on GTX 1650
  - Strictly read-only access to `C:\\Users\\marce\\projects\\bemtevi`
  - Resumable per-seed / per-stage JSON saving (skips already-completed JSONs unless `--force`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch

from math_for_llms.phase3.eval_bemtevi_3g import (
    BEMTEVI_S1_CKPT,
    BEMTEVI_S2_CKPT,
    BEMTEVI_TOK,
    allocate_mixed_precision_bemtevi,
    apply_quant_weights_to_bemtevi,
    build_bemtevi_rtn_state,
    eval_bemtevi_split,
    export_bemtevi_onnx_w4a8_verify,
    list_bemtevi_quant_targets,
    load_bemtevi_folded_checkpoint,
    load_eval_rows_bemtevi,
    load_train_calib_rows_bemtevi,
    measure_kl_sensitivity_bemtevi,
    paired_cluster_bootstrap_asr,
    run_blockwise_gsq_bemtevi,
    run_coreq_bemtevi,
    run_row_scale_kl_bemtevi,
)
from math_for_llms.phase3.eval_suite import ROOT, get_peak_vram_mib, setup_cuda_guardrail
from math_for_llms.phase3.train_3g import (
    allocate_mixed_precision_micro_lm,
    build_lattice_weight_map,
    build_rtn_quant_state,
    eval_micro_lm_weight_map,
    list_micro_lm_quant_targets,
    load_micro_lm_checkpoint,
    load_wikitext_arrays,
    measure_kl_sensitivity_micro_lm,
    run_coreq_micro_lm,
    run_gsq_micro_lm,
    run_row_scale_kl_micro_lm,
    sample_train_calib_sequences,
)

OUT_DIR = ROOT / "results" / "phase3_gate3g"
PREREG_PATH = OUT_DIR / "gate3g_prereg.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_micro_lm_seed(
    arch_tag: str,
    seed: int,
    ckpt_path: Path,
    calib_seqs: np.ndarray,
    val_arr: np.memmap,
    tok_bytes: np.ndarray,
    device: torch.device,
    full_suite: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    out_p = OUT_DIR / f"3g1_{arch_tag}_s{seed}.json"
    if out_p.exists() and not force:
        print(f"[SKIP] {out_p.name} already exists.", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    model, _ = load_micro_lm_checkpoint(ckpt_path, device)
    targets = list_micro_lm_quant_targets(model)
    names = [t[0] for t in targets]

    arms: dict[str, Any] = {}

    def _record(arm_name: str, w_map: dict[str, torch.Tensor], meta: dict[str, Any]) -> None:
        ev = eval_micro_lm_weight_map(model, w_map, val_arr, tok_bytes, device=device, seq_len=256, batch_size=16)
        assert ev["w_a8"]["val_tokens"] == 282624
        arms[arm_name] = {
            "eval": ev,
            "meta": meta,
        }
        print(
            f"  [{arch_tag} s{seed} | {arm_name:18s}] W*A8={ev['w_a8']['val_ppl']:7.3f} (bpb={ev['w_a8']['val_bpb']:.5f}) | "
            f"W*A32={ev['w_only']['val_ppl']:7.3f} | MiB={meta.get('total_mib', 0.0):.3f} | bpw={meta.get('effective_quant_bpw', 0.0):.3f}",
            flush=True,
        )

    # 0. FP32 Anchor
    fp_ev = eval_micro_lm_weight_map(model, {}, val_arr, tok_bytes, device=device, seq_len=256, batch_size=16)
    arms["fp32"] = {"eval": fp_ev, "meta": {"total_mib": round(sum(p.numel() for p in model.parameters()) * 4 / (1024**2), 3), "effective_quant_bpw": 32.0}}
    print(f"  [{arch_tag} s{seed} | {'fp32':18s}] FP32={fp_ev['w_only']['val_ppl']:7.3f} (A8-only={fp_ev['w_a8']['val_ppl']:.3f})", flush=True)

    # 1. 4-bit Tier (~4.125 bpw, 6.23 MiB)
    bits4 = {n: 4 for n in names}
    q4_rtn, s4_rtn, w4_rtn, b4_rtn = build_rtn_quant_state(model, bits4, group_size=128, style="sym")
    _record("rtn_w4", w4_rtn, b4_rtn)
    del w4_rtn

    if full_suite:
        w_rs1_4, b_rs1_4 = build_lattice_weight_map(model, "rs1_cq", 4, device)
        _record("rs1_cq4", w_rs1_4, b_rs1_4)
        del w_rs1_4
        w_e8_4, b_e8_4 = build_lattice_weight_map(model, "e8", 4, device)
        _record("e8_4bit", w_e8_4, b_e8_4)
        del w_e8_4

        # Standard FP-MSE scale calibration control vs CoreQ mismatch-corrected dual-activation calibration
        _, _, w4_fpmse, b4_fpmse = run_coreq_micro_lm(model, bits4, calib_seqs, device, mismatch_corrected=False, n_calib_seqs=64, batch_size=16)
        _record("fpmse_w4", w4_fpmse, b4_fpmse)
        del w4_fpmse

        q4_cq, s4_cq, w4_cq, b4_cq = run_coreq_micro_lm(model, bits4, calib_seqs, device, mismatch_corrected=True, n_calib_seqs=64, batch_size=16)
        _record("coreq_w4", w4_cq, b4_cq)
        del w4_cq

        # Row-Scale-Only Forward-KL control vs Dynamic-KL (Right On Q)
        _, _, w4_fkl, b4_fkl = run_row_scale_kl_micro_lm(
            model, bits4, calib_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr=2e-3,
            init_q_map=q4_rtn, init_s_map=s4_rtn, seed=seed,
        )
        _record("rs_fkl_w4", w4_fkl, b4_fkl)
        del w4_fkl

    _, _, w4_dkl, b4_dkl = run_row_scale_kl_micro_lm(
        model, bits4, calib_seqs, device, kl_mode="dynamic", steps=200, batch_size=8, lr=2e-3,
        init_q_map=q4_rtn, init_s_map=s4_rtn, seed=seed,
    )
    _record("rs_dkl_w4", w4_dkl, b4_dkl)
    del w4_dkl, q4_rtn, s4_rtn

    if full_suite:
        _, _, w4_cq_dkl, b4_cq_dkl = run_row_scale_kl_micro_lm(
            model, bits4, calib_seqs, device, kl_mode="dynamic", steps=200, batch_size=8, lr=2e-3,
            init_q_map=q4_cq, init_s_map=s4_cq, seed=seed,
        )
        _record("coreq_rs_dkl_w4", w4_cq_dkl, b4_cq_dkl)
        del w4_cq_dkl, q4_cq, s4_cq

    # 2. 3-bit Tier (~3.125 bpw, 4.74 MiB)
    bits3 = {n: 3 for n in names}
    q3_rtn, s3_rtn, w3_rtn, b3_rtn = build_rtn_quant_state(model, bits3, group_size=128, style="sym")
    _record("rtn_w3", w3_rtn, b3_rtn)
    del w3_rtn

    if full_suite:
        w_rs1_3, b_rs1_3 = build_lattice_weight_map(model, "rs1_cq", 3, device)
        _record("rs1_cq3", w_rs1_3, b_rs1_3)
        del w_rs1_3
        w_e8_3, b_e8_3 = build_lattice_weight_map(model, "e8", 3, device)
        _record("e8_3bit", w_e8_3, b_e8_3)
        del w_e8_3

        _, _, w3_dkl, b3_dkl = run_row_scale_kl_micro_lm(
            model, bits3, calib_seqs, device, kl_mode="dynamic", steps=200, batch_size=8, lr=2e-3,
            init_q_map=q3_rtn, init_s_map=s3_rtn, seed=seed,
        )
        _record("rs_dkl_w3", w3_dkl, b3_dkl)
        del w3_dkl
    del q3_rtn, s3_rtn
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _, _, w3_gsq, b3_gsq = run_gsq_micro_lm(
        model, bits3, calib_seqs, device, kl_mode="dynamic", steps=300, batch_size=8,
        lr_logits=8e-2, lr_scales=2e-3, seed=seed,
    )
    _record("gsq_dkl_w3", w3_gsq, b3_gsq)
    del w3_gsq
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. 2-bit Tier (~2.125 bpw, 3.25 MiB)
    if full_suite:
        bits2 = {n: 2 for n in names}
        q2_rtn, s2_rtn, w2_rtn, b2_rtn = build_rtn_quant_state(model, bits2, group_size=128, style="sym")
        _record("rtn_w2", w2_rtn, b2_rtn)
        del w2_rtn

        w_rs1_2, b_rs1_2 = build_lattice_weight_map(model, "rs1_cq", 2, device)
        _record("rs1_cq2", w_rs1_2, b_rs1_2)
        del w_rs1_2
        w_e8_2, b_e8_2 = build_lattice_weight_map(model, "e8", 2, device)
        _record("e8_2bit", w_e8_2, b_e8_2)
        del w_e8_2

        _, _, w2_dkl, b2_dkl = run_row_scale_kl_micro_lm(
            model, bits2, calib_seqs, device, kl_mode="dynamic", steps=200, batch_size=8, lr=2e-3,
            init_q_map=q2_rtn, init_s_map=s2_rtn, seed=seed,
        )
        _record("rs_dkl_w2", w2_dkl, b2_dkl)
        del w2_dkl, q2_rtn, s2_rtn
        if device.type == "cuda":
            torch.cuda.empty_cache()

        _, _, w2_gsq, b2_gsq = run_gsq_micro_lm(
            model, bits2, calib_seqs, device, kl_mode="dynamic", steps=300, batch_size=8,
            lr_logits=8e-2, lr_scales=2e-3, seed=seed,
        )
        _record("gsq_dkl_w2", w2_gsq, b2_gsq)
        del w2_gsq
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Exact-MiB Mixed-Precision Frontier (4.50 MiB & 3.50 MiB)
    sens = measure_kl_sensitivity_micro_lm(model, calib_seqs, device, bit_choices=(2, 3, 4, 8), n_seqs=24, batch_size=8)

    alloc_450_mckp = allocate_mixed_precision_micro_lm(sens, budget_total_mib=4.50, solver="mckp")
    _, _, w_m450_rtn, b_m450_rtn = build_rtn_quant_state(model, alloc_450_mckp.bits_map, group_size=128, style="sym")
    b_m450_rtn["allocation"] = {
        "solver": "mckp",
        "budget_mib": 4.50,
        "predicted_kl": round(alloc_450_mckp.predicted_kl, 5),
        "bit_counts": {str(b): sum(1 for v in alloc_450_mckp.bits_map.values() if v == b) for b in (2, 3, 4, 8)},
        "bits_map": alloc_450_mckp.bits_map,
    }
    _record("mix_450_rtn", w_m450_rtn, b_m450_rtn)
    del w_m450_rtn
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _, _, w_m450_gsq, b_m450_gsq = run_gsq_micro_lm(
        model, alloc_450_mckp.bits_map, calib_seqs, device, kl_mode="dynamic", steps=300, batch_size=8,
        lr_logits=8e-2, lr_scales=2e-3, seed=seed,
    )
    b_m450_gsq["allocation"] = b_m450_rtn["allocation"]
    _record("mix_450_gsq_dkl", w_m450_gsq, b_m450_gsq)
    del w_m450_gsq
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if full_suite:
        # Compare RCO Riemannian solver head-to-head against Exact MCKP at 4.50 MiB
        alloc_450_rco = allocate_mixed_precision_micro_lm(sens, budget_total_mib=4.50, solver="rco")
        _, _, w_m450_rco, b_m450_rco = run_gsq_micro_lm(
            model, alloc_450_rco.bits_map, calib_seqs, device, kl_mode="dynamic", steps=300, batch_size=8,
            lr_logits=8e-2, lr_scales=2e-3, seed=seed,
        )
        b_m450_rco["allocation"] = {
            "solver": "rco",
            "budget_mib": 4.50,
            "predicted_kl": round(alloc_450_rco.predicted_kl, 5),
            "bit_counts": {str(b): sum(1 for v in alloc_450_rco.bits_map.values() if v == b) for b in (2, 3, 4, 8)},
            "bits_map": alloc_450_rco.bits_map,
            "rco_trace": alloc_450_rco.rco_trace,
        }
        _record("mix_450_rco_dkl", w_m450_rco, b_m450_rco)
        del w_m450_rco
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Exact <= 3.50 MiB mixed-precision cap (~2.30 bpw, -43.8% smaller than W4A8 6.23 MiB!)
        cap_low_mib = 3.50
        alloc_low = allocate_mixed_precision_micro_lm(sens, budget_total_mib=cap_low_mib, solver="mckp")
        _, _, w_mlow_gsq, b_mlow_gsq = run_gsq_micro_lm(
            model, alloc_low.bits_map, calib_seqs, device, kl_mode="dynamic", steps=300, batch_size=8,
            lr_logits=8e-2, lr_scales=2e-3, seed=seed,
        )
        b_mlow_gsq["allocation"] = {
            "solver": "mckp",
            "budget_mib": cap_low_mib,
            "predicted_kl": round(alloc_low.predicted_kl, 5),
            "bit_counts": {str(b): sum(1 for v in alloc_low.bits_map.values() if v == b) for b in (2, 3, 4, 8)},
            "bits_map": alloc_low.bits_map,
        }
        _record("mix_350_gsq_dkl", w_mlow_gsq, b_mlow_gsq)
        del w_mlow_gsq
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "arch": arch_tag,
        "seed": seed,
        "ckpt_path": str(ckpt_path),
        "prereg_sha256": _sha256(PREREG_PATH) if PREREG_PATH.exists() else "",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mib": get_peak_vram_mib(device),
        "sensitivity_summary": {
            "profile_sec": sens["profile_sec"],
            "names": sens["names"],
            "bit_choices": sens["bit_choices"],
            "kl_matrix": np.round(sens["kl_matrix"], 6).tolist(),
            "byte_matrix": sens["byte_matrix"].tolist(),
        },
        "arms": arms,
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[SAVED] {out_p.name} ({payload['elapsed_sec']}s, peak_vram={payload['peak_vram_mib']} MiB)", flush=True)
    return payload


def run_bemtevi_experiments(device: torch.device, force: bool = False) -> dict[str, Any]:
    out_p = OUT_DIR / "3g2_bemtevi_asr.json"
    if out_p.exists() and not force:
        print(f"[SKIP] {out_p.name} already exists.", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    sp = spm.SentencePieceProcessor(model_file=str(BEMTEVI_TOK))
    val_clean = load_eval_rows_bemtevi("val", speaker_sim=False)
    val_spk = load_eval_rows_bemtevi("val", speaker_sim=True)
    calib_rows, calib_info = load_train_calib_rows_bemtevi(sp, n_clips=512, seed=202607)

    results: dict[str, Any] = {
        "calib_info": calib_info,
        "prereg_sha256": _sha256(PREREG_PATH) if PREREG_PATH.exists() else "",
        "part_a_s1_fp32": {},
        "part_a_s2_qat": {},
        "part_b_s2_mixed32": {},
        "part_c_2418_bootstrap": {},
    }

    def _eval_val_pair(mod: nn.Module, label: str) -> tuple[dict[str, Any], list[dict], list[dict]]:
        vc, uc = eval_bemtevi_split(mod, val_clean, sp, device, batch_size=8, include_ctc=True)
        vs, us = eval_bemtevi_split(mod, val_spk, sp, device, batch_size=8, include_ctc=True)
        mean_wer = round(0.5 * (vc["rnnt_wer_pct"] + vs["rnnt_wer_pct"]), 3)
        print(
            f"  [bemtevi | {label:26s}] Clean={vc['rnnt_wer_pct']:5.2f}% (CER {vc['rnnt_cer_pct']:4.2f}%, CTC {vc['ctc_wer_pct']:5.2f}%) | "
            f"Spk={vs['rnnt_wer_pct']:5.2f}% (CER {vs['rnnt_cer_pct']:4.2f}%) | Mean={mean_wer:5.2f}%",
            flush=True,
        )
        return {"val_clean": vc, "val_spk": vs, "mean_val_rnnt_wer_pct": mean_wer}, uc, us

    # Helper that keeps at most ONE 81M bemtevi model on GPU at a time (<2.5 GB VRAM!)
    def _eval_quant_wmap_val(base_mod: nn.Module, w_map: dict[str, torch.Tensor], label: str) -> tuple[dict[str, Any], list[dict], list[dict]]:
        base_mod.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        m_eval = apply_quant_weights_to_bemtevi(base_mod, w_map, a8_active=True, target_device=device)
        res, uc, us = _eval_val_pair(m_eval, label)
        del m_eval
        if device.type == "cuda":
            torch.cuda.empty_cache()
        base_mod.to(device)
        return res, uc, us

    # -----------------------------------------------------------------------
    # Part A1: Stage 1 FP32 (`p2_81m_s1_fp32` folded k=63) Zero-Byte 46.11 MiB PTQ Test
    # -----------------------------------------------------------------------
    print("\n=== 3G.2 Part A1: bemtevi Stage 1 FP32 (folded k=63) Zero-Byte W4A8 PTQ ===", flush=True)
    m_s1 = load_bemtevi_folded_checkpoint(BEMTEVI_S1_CKPT, device)
    bits4_s1 = {tname: 4 for tname, _, _ in list_bemtevi_quant_targets(m_s1)}

    ev_s1_fp, uc_s1_fp, us_s1_fp = _eval_val_pair(m_s1, "s1_fp32")
    results["part_a_s1_fp32"]["fp32"] = ev_s1_fp

    q4_s1, s4_s1, w4_s1, b4_s1 = build_bemtevi_rtn_state(m_s1, bits4_s1, style="ort", fp16_scale=True)
    ev_s1_rtn, uc_s1_rtn, us_s1_rtn = _eval_quant_wmap_val(m_s1, w4_s1, "s1_rtn_w4a8")
    results["part_a_s1_fp32"]["rtn_w4a8"] = {**ev_s1_rtn, "bytes": b4_s1}

    q4_s1_cq, s4_s1_cq, w4_s1_cq, b4_s1_cq = run_coreq_bemtevi(m_s1, bits4_s1, calib_rows, device, mismatch_corrected=True, n_clips=64)
    ev_s1_cq, uc_s1_cq, us_s1_cq = _eval_quant_wmap_val(m_s1, w4_s1_cq, "s1_coreq_w4a8")
    results["part_a_s1_fp32"]["coreq_w4a8"] = {**ev_s1_cq, "bytes": b4_s1_cq}

    _, _, w4_s1_dkl, b4_s1_dkl = run_row_scale_kl_bemtevi(
        m_s1, bits4_s1, calib_rows, device, kl_mode="dynamic", steps=120, batch_size=4, lr=5e-3,
        init_q_map=q4_s1, init_s_map=s4_s1, seed=42,
    )
    ev_s1_dkl, uc_s1_dkl, us_s1_dkl = _eval_quant_wmap_val(m_s1, w4_s1_dkl, "s1_rs_dkl_w4a8")
    results["part_a_s1_fp32"]["rs_dkl_w4a8"] = {
        **ev_s1_dkl,
        "bytes": b4_s1_dkl,
        "bootstrap_vs_rtn_clean": paired_cluster_bootstrap_asr(uc_s1_rtn, uc_s1_dkl, metric="wer"),
        "bootstrap_vs_rtn_spk": paired_cluster_bootstrap_asr(us_s1_rtn, us_s1_dkl, metric="wer"),
    }
    del m_s1, q4_s1, s4_s1, w4_s1, q4_s1_cq, s4_s1_cq, w4_s1_cq, w4_s1_dkl
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Part A2: Shipped bemtevi v1.0 (`p2_81m_s2_qat_k63`) Zero-Byte 46.11 MiB Upgrade
    # -----------------------------------------------------------------------
    print("\n=== 3G.2 Part A2: bemtevi v1.0 Stage 2 QAT (`p2_81m_s2_qat_k63`) Zero-Byte W4A8 Upgrade ===", flush=True)
    m_s2 = load_bemtevi_folded_checkpoint(BEMTEVI_S2_CKPT, device)
    bits4_s2 = {tname: 4 for tname, _, _ in list_bemtevi_quant_targets(m_s2)}

    ev_s2_fp, _, _ = _eval_val_pair(m_s2, "s2_fp32")
    results["part_a_s2_qat"]["fp32"] = ev_s2_fp

    q4_s2, s4_s2, w4_s2, b4_s2 = build_bemtevi_rtn_state(m_s2, bits4_s2, style="ort", fp16_scale=True)
    w4_s2_cpu = {k: v.cpu() for k, v in w4_s2.items()}
    ev_s2_rtn, uc_s2_rtn, us_s2_rtn = _eval_quant_wmap_val(m_s2, w4_s2_cpu, "s2_rtn_w4a8")
    results["part_a_s2_qat"]["rtn_w4a8"] = {**ev_s2_rtn, "bytes": b4_s2}

    _, _, w4_s2_cq, b4_s2_cq = run_coreq_bemtevi(m_s2, bits4_s2, calib_rows, device, mismatch_corrected=True, n_clips=64)
    ev_s2_cq, _, _ = _eval_quant_wmap_val(m_s2, {k: v.cpu() for k, v in w4_s2_cq.items()}, "s2_coreq_w4a8")
    results["part_a_s2_qat"]["coreq_w4a8"] = {**ev_s2_cq, "bytes": b4_s2_cq}
    del w4_s2_cq

    q4_s2_dkl, s4_s2_dkl, w4_s2_dkl, b4_s2_dkl = run_row_scale_kl_bemtevi(
        m_s2, bits4_s2, calib_rows, device, kl_mode="dynamic", steps=120, batch_size=4, lr=5e-3,
        init_q_map=q4_s2, init_s_map=s4_s2, seed=42,
    )
    w4_s2_dkl_cpu = {k: v.cpu() for k, v in w4_s2_dkl.items()}
    del w4_s2, w4_s2_dkl
    ev_s2_dkl, uc_s2_dkl, us_s2_dkl = _eval_quant_wmap_val(m_s2, w4_s2_dkl_cpu, "s2_rs_dkl_w4a8")
    # Real ORT MatMulNBits bit-exact round-trip verification across all 79.4M weights!
    m_s2_dkl_cpu = apply_quant_weights_to_bemtevi(m_s2.cpu(), w4_s2_dkl_cpu, a8_active=False, target_device=torch.device("cpu"))
    onnx_verify = export_bemtevi_onnx_w4a8_verify(m_s2_dkl_cpu, OUT_DIR / "onnx_verify_s2_rs_dkl", q_map=q4_s2_dkl, s_map=s4_s2_dkl)
    del m_s2_dkl_cpu, q4_s2_dkl, s4_s2_dkl
    m_s2.to(device)
    print(f"  [ORT VERIFY] {json.dumps(onnx_verify)}", flush=True)
    results["part_a_s2_qat"]["rs_dkl_w4a8"] = {
        **ev_s2_dkl,
        "bytes": b4_s2_dkl,
        "onnx_verify": onnx_verify,
        "bootstrap_vs_rtn_clean": paired_cluster_bootstrap_asr(uc_s2_rtn, uc_s2_dkl, metric="wer"),
        "bootstrap_vs_rtn_spk": paired_cluster_bootstrap_asr(us_s2_rtn, us_s2_dkl, metric="wer"),
    }

    # -----------------------------------------------------------------------
    # Part B: Exact-MiB <=32.0 MiB Mixed-Precision Frontier on bemtevi v1.0
    # -----------------------------------------------------------------------
    print("\n=== 3G.2 Part B: bemtevi v1.0 Exact <=32.0 MiB Mixed-Precision Frontier ===", flush=True)
    bits3_s2 = {tname: 3 for tname, _, _ in list_bemtevi_quant_targets(m_s2)}
    q3_s2, s3_s2, w3_s2, b3_s2 = build_bemtevi_rtn_state(m_s2, bits3_s2, style="ort", fp16_scale=True)
    ev_s2_w3, uc_s2_w3, us_s2_w3 = _eval_quant_wmap_val(m_s2, {k: v.cpu() for k, v in w3_s2.items()}, "s2_unif_w3a8")
    results["part_b_s2_mixed32"]["unif_w3a8_rtn"] = {**ev_s2_w3, "bytes": b3_s2}
    del q3_s2, s3_s2, w3_s2

    # Sensitivity profile across 56 module groups -> Exact MCKP & RCO for <=32.0 MiB!
    sens_b = measure_kl_sensitivity_bemtevi(m_s2, calib_rows, device, bit_choices=(2, 3, 4, 8), n_clips=16, batch_size=4)
    alloc32_mckp, tbits32_mckp = allocate_mixed_precision_bemtevi(sens_b, budget_total_mib=32.0, solver="mckp")
    alloc32_rco, _ = allocate_mixed_precision_bemtevi(sens_b, budget_total_mib=32.0, solver="rco")
    results["part_b_s2_mixed32"]["sensitivity_and_alloc"] = {
        "profile_sec": sens_b["profile_sec"],
        "mckp_predicted_kl": round(alloc32_mckp.predicted_kl, 5),
        "mckp_total_mib_fp16s": round(alloc32_mckp.total_model_bytes / (1024**2), 3),
        "mckp_bit_counts": {str(b): sum(1 for v in alloc32_mckp.bits_map.values() if v == b) for b in (2, 3, 4, 8)},
        "mckp_bits_map": alloc32_mckp.bits_map,
        "rco_predicted_kl": round(alloc32_rco.predicted_kl, 5),
        "rco_total_mib_fp16s": round(alloc32_rco.total_model_bytes / (1024**2), 3),
        "rco_bit_counts": {str(b): sum(1 for v in alloc32_rco.bits_map.values() if v == b) for b in (2, 3, 4, 8)},
        "rco_trace": alloc32_rco.rco_trace,
    }
    print(
        f"  [bemtevi Alloc <=32.0 MiB] MCKP={alloc32_mckp.total_model_bytes/(1024**2):.2f} MiB (KL={alloc32_mckp.predicted_kl:.4f}, "
        f"counts={results['part_b_s2_mixed32']['sensitivity_and_alloc']['mckp_bit_counts']}) | "
        f"RCO={alloc32_rco.total_model_bytes/(1024**2):.2f} MiB (KL={alloc32_rco.predicted_kl:.4f})",
        flush=True,
    )

    # 1. Mixed 32 MiB RTN
    qm_rtn, sm_rtn, wm_rtn, bm_rtn = build_bemtevi_rtn_state(m_s2, tbits32_mckp, style="ort", fp16_scale=True)
    ev_m32_rtn, _, _ = _eval_quant_wmap_val(m_s2, {k: v.cpu() for k, v in wm_rtn.items()}, "s2_mix32_rtn")
    results["part_b_s2_mixed32"]["mix32_rtn"] = {**ev_m32_rtn, "bytes": bm_rtn}
    del qm_rtn, sm_rtn, wm_rtn

    # 2. Mixed 32 MiB Row-Scale Dynamic-KL (from RTN init — avoids CoreQ ASR noise!)
    qm_rs0, sm_rs0, _, _ = build_bemtevi_rtn_state(m_s2, tbits32_mckp, style="ort", fp16_scale=True)
    _, _, wm_rs_dkl, bm_rs_dkl = run_row_scale_kl_bemtevi(
        m_s2, tbits32_mckp, calib_rows, device, kl_mode="dynamic", steps=120, batch_size=4, lr=1.0e-2,
        init_q_map=qm_rs0, init_s_map=sm_rs0, seed=42,
    )
    wm_rs_dkl_cpu = {k: v.cpu() for k, v in wm_rs_dkl.items()}
    del qm_rs0, sm_rs0, wm_rs_dkl
    ev_m32_rs, uc_m32_rs, us_m32_rs = _eval_quant_wmap_val(m_s2, wm_rs_dkl_cpu, "s2_mix32_rs_dkl")
    results["part_b_s2_mixed32"]["mix32_coreq_rs_dkl"] = {
        **ev_m32_rs,
        "bytes": bm_rs_dkl,
        "bootstrap_vs_w3_clean": paired_cluster_bootstrap_asr(uc_s2_w3, uc_m32_rs, metric="wer"),
        "bootstrap_vs_w3_spk": paired_cluster_bootstrap_asr(us_s2_w3, us_m32_rs, metric="wer"),
    }

    # 3. Mixed 32 MiB Blockwise GSQ + Row-Scale Dynamic-KL
    qm_gsq, sm_gsq, wm_gsq_raw, bm_gsq_raw = run_blockwise_gsq_bemtevi(
        m_s2, tbits32_mckp, calib_rows, device, steps_per_block=80, n_clips=64, batch_size=8, seed=42
    )
    _, _, wm_gsq_dkl, bm_gsq_dkl = run_row_scale_kl_bemtevi(
        m_s2, tbits32_mckp, calib_rows, device, kl_mode="dynamic", steps=120, batch_size=4, lr=1.0e-2,
        init_q_map=qm_gsq, init_s_map=sm_gsq, seed=42,
    )
    wm_gsq_dkl_cpu = {k: v.cpu() for k, v in wm_gsq_dkl.items()}
    del qm_gsq, sm_gsq, wm_gsq_raw, wm_gsq_dkl
    bm_gsq_dkl["gsq_stage"] = {
        "gsq_sec": bm_gsq_raw["gsq_sec"],
        "code_flip_pct": bm_gsq_raw["code_flip_pct"],
    }
    ev_m32_gsq, uc_m32_gsq, us_m32_gsq = _eval_quant_wmap_val(m_s2, wm_gsq_dkl_cpu, "s2_mix32_gsq_dkl")
    results["part_b_s2_mixed32"]["mix32_gsq_dkl"] = {
        **ev_m32_gsq,
        "bytes": bm_gsq_dkl,
        "bootstrap_vs_w3_clean": paired_cluster_bootstrap_asr(uc_s2_w3, uc_m32_gsq, metric="wer"),
        "bootstrap_vs_w3_spk": paired_cluster_bootstrap_asr(us_s2_w3, us_m32_gsq, metric="wer"),
        "bootstrap_vs_w4_clean": paired_cluster_bootstrap_asr(uc_s2_rtn, uc_m32_gsq, metric="wer"),
        "bootstrap_vs_w4_spk": paired_cluster_bootstrap_asr(us_s2_rtn, us_m32_gsq, metric="wer"),
    }

    # Pick the better <=32 MiB arm (GSQ+DKL vs CoreQ+RS-DKL) for full 2,418-clip test
    best32_name, best32_wmap = (
        ("mix32_gsq_dkl", wm_gsq_dkl_cpu)
        if ev_m32_gsq["mean_val_rnnt_wer_pct"] <= ev_m32_rs["mean_val_rnnt_wer_pct"]
        else ("mix32_coreq_rs_dkl", wm_rs_dkl_cpu)
    )

    # -----------------------------------------------------------------------
    # Part C: Full 2,418-Clip FLEURS + CV17 (Clean + Spk) + 10,000-Resample Paired Cluster Bootstrap
    # -----------------------------------------------------------------------
    print(f"\n=== 3G.2 Part C: Full 2,418-Clip FLEURS+CV17 Bootstrap (base W4A8 vs rs_dkl_w4a8 vs {best32_name}) ===", flush=True)
    m_s2.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eval_splits = [
        ("fleurs_clean", load_eval_rows_bemtevi("fleurs_test", speaker_sim=False)),
        ("cv17_clean", load_eval_rows_bemtevi("cv_test", speaker_sim=False)),
        ("fleurs_spk", load_eval_rows_bemtevi("fleurs_test", speaker_sim=True)),
        ("cv17_spk", load_eval_rows_bemtevi("cv_test", speaker_sim=True)),
    ]

    full_specs = [
        ("s2_rtn_w4a8_46mib", w4_s2_cpu),
        ("s2_rs_dkl_w4a8_46mib", w4_s2_dkl_cpu),
        (f"s2_{best32_name}_32mib", best32_wmap),
    ]
    full_sums: dict[str, dict[str, Any]] = {}
    full_utts: dict[str, dict[str, list[dict]]] = {}
    for mlabel, wmap_cpu in full_specs:
        mod = apply_quant_weights_to_bemtevi(m_s2, wmap_cpu, a8_active=True, target_device=device)
        full_sums[mlabel] = {}
        full_utts[mlabel] = {}
        wers = []
        for sname, srows in eval_splits:
            sr, su = eval_bemtevi_split(mod, srows, sp, device, batch_size=8, include_ctc=False)
            full_sums[mlabel][sname] = sr
            full_utts[mlabel][sname] = su
            wers.append(sr["rnnt_wer_pct"])
        full_sums[mlabel]["mean_4bench_wer"] = round(float(np.mean(wers)), 3)
        full_sums[mlabel]["mean_2clean_wer"] = round(float(np.mean(wers[:2])), 3)
        print(
            f"  [2418 | {mlabel:24s}] FLEURS={wers[0]:5.2f}% | CV17={wers[1]:5.2f}% | "
            f"FL-Spk={wers[2]:5.2f}% | CV-Spk={wers[3]:5.2f}% | 4-Mean={full_sums[mlabel]['mean_4bench_wer']:5.2f}%",
            flush=True,
        )
        del mod
        if device.type == "cuda":
            torch.cuda.empty_cache()

    boot_2418: dict[str, dict[str, Any]] = {}
    base_key = "s2_rtn_w4a8_46mib"
    for cand_key in ("s2_rs_dkl_w4a8_46mib", f"s2_{best32_name}_32mib"):
        boot_2418[f"{cand_key}_vs_{base_key}"] = {}
        for sname, _ in eval_splits:
            c_wer = paired_cluster_bootstrap_asr(full_utts[base_key][sname], full_utts[cand_key][sname], metric="wer", n_boot=10000)
            c_cer = paired_cluster_bootstrap_asr(full_utts[base_key][sname], full_utts[cand_key][sname], metric="cer", n_boot=10000)
            boot_2418[f"{cand_key}_vs_{base_key}"][sname] = {"wer": c_wer, "cer": c_cer}
            sig = "*" if c_wer["significant_at_0.05"] else "ns"
            print(
                f"  [Boot10k] {cand_key:24s} vs W4A8 | {sname:12s}: {c_wer['val_a_pct']:5.2f}% -> {c_wer['val_b_pct']:5.2f}% "
                f"(d={c_wer['diff_b_minus_a_pp']:+.2f}pp, CI[{c_wer['ci95_lo_pp']:+.2f},{c_wer['ci95_hi_pp']:+.2f}], p={c_wer['p_value_two_sided']:.4f} {sig})",
                flush=True,
            )

    results["part_c_2418_bootstrap"] = {
        "best_32mib_arm": best32_name,
        "summaries": full_sums,
        "paired_cluster_bootstrap_10k": boot_2418,
    }
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    results["peak_vram_mib"] = get_peak_vram_mib(device)

    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    del m_s2, w4_s2_cpu, w4_s2_dkl_cpu, wm_rs_dkl_cpu, wm_gsq_dkl_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[SAVED] {out_p.name} ({results['elapsed_sec']}s, peak_vram={results['peak_vram_mib']} MiB)", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=str, default="all", choices=["all", "3g1", "3g2"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    assert PREREG_PATH.exists(), f"Pre-registration file missing! Commit {PREREG_PATH} BEFORE running GPU experiments."
    device = setup_cuda_guardrail(0.78)
    print(f"=== Gate 3G Runner on {device} | prereg SHA-256: {_sha256(PREREG_PATH)[:16]}... ===", flush=True)

    if args.only in ("all", "3g1"):
        train_arr, val_arr, tok_bytes = load_wikitext_arrays()
        calib_seqs, calib_info = sample_train_calib_sequences(train_arr, val_arr, n_seqs=256, seq_len=256, seed=202607)
        print(f"[3G.1 Calib] {json.dumps(calib_info)}", flush=True)
        for seed in (42, 43, 44):
            ckpt = ROOT / "results" / "phase3_gate3c" / "ckpts" / f"3c_hybrid_swa_nope_ag_s{seed}.pt"
            run_micro_lm_seed("3c_hybrid_swa_nope_ag", seed, ckpt, calib_seqs, val_arr, tok_bytes, device, full_suite=True, force=args.force)
        # 1-seed cross-architecture generalization check on 3a_baseline s42
        ckpt_3a = ROOT / "results" / "phase3_gate3a" / "ckpts" / "3a_baseline_s42.pt"
        run_micro_lm_seed("3a_baseline", 42, ckpt_3a, calib_seqs, val_arr, tok_bytes, device, full_suite=False, force=args.force)

    if args.only in ("all", "3g2"):
        run_bemtevi_experiments(device, force=args.force)

    print(f"=== Gate 3G Run Complete (peak VRAM {get_peak_vram_mib(device)} MiB) ===", flush=True)


if __name__ == "__main__":
    main()
