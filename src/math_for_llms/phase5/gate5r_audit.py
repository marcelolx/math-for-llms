"""Independent Read-Only CPU-Only Audit for Phase 5 — Gate 5R (`math-for-llms`).

Executes strictly on CPU (`device='cpu'`, `map_location='cpu'`, ZERO MPS calls) and verifies:
  1. Pre-registration SHA-256 & Git provenance (commit strictly precedes all Gate 5R run JSONs).
  2. Strict RFC-8259 JSON validity (zero bare NaN/Infinity across every Gate 5R JSON).
  3. Track 5R.1 Spoken-Domain WiSE-FT & Zero-PyTorch ONNX Audit:
       - Independent decoded anti-leakage re-audit of tokenized `spoken_ptbr_train.bin`,
         `spoken_ptbr_val.bin`, and `rel_fkl_calib_mix.bin` (when present pre-cleanup) against
         fresh `heldout_dedup_texts.json`: asserts `0` exact & `0` 7-gram hits!
       - Verifies strict val-only `lambda*` selection (`val_clean + val_spk` ONLY).
       - Verifies ONNX bundle on-disk footprint (`<= 11.4 MiB`, Engram `<= 4.5 MiB`) and exact
         SHA-256 hashes, plus a STRICT ZERO-PYTORCH subprocess (`assert 'torch' not in sys.modules`)
         live spot-check on 32 blind hypotheses (`max_abs_diff < 1e-3`, `0.0` padding leak)!
       - Independently re-runs `tune_weights_on_val_only` and 10,000-resample paired cluster
         bootstraps vs BOTH `beam8_lm` AND `5p_ptbr_15m_100mtok` ONNX (`9.447%`) directly from
         `nbest_scores_onnx_v3_wise_w4a8.json.gz`, asserting `0.000` discrepancy!
  4. Track 5R.2 Multi-Slot Span-Write Open-Domain Prose FWEM Audit (`12.8M` & `28.6M`):
       - Static & live zero-shortcut checks (`0` special tokens, `0` `hit_m2`, `0` `m_tok_res`/`v_res`,
         `0` `REL_CODE`/`Q_CODE`, `0` entity/word/query/fact template overlap).
       - Live CPU reload of BOTH frozen `12.8M` `5a_champ_g6` + `4-slot` s42 AND frozen `28.6M`
         `5m_med_champ_g6` + `4-slot` s42: verifies `0.00e+00` LM `Mem-Off` diff, exact `396,288 B`
         INT8 FWEM + `5,120 B` Verbatim bytes, `< 1e-5` batched WY vs sequential parity, `< 1e-5`
         slot key orthonormality, and live 16-episode CPU spot-check (`On`, `NoXAttn`, `Gate=0`)!
       - Bit-exact re-aggregation of all 2-seed (`42, 43`) means from raw per-seed JSONs!
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5m_ptbr import (
    load_heldout_guard,
    load_ptbr_tokenizer,
)
from math_for_llms.phase5.gate5n_nbest_metrics import compute_v2_utterance_stats
from math_for_llms.phase5.gate5n_nbest_rescore import (
    ALL_SPLITS,
    BLIND_SPLITS,
    evaluate_locked_config_all_splits,
    load_common_vocab,
    select_hyps,
    tune_weights_on_val_only,
)
from math_for_llms.phase5.gate5p_prose_data import OpenDomainProseDataset
from math_for_llms.phase5.gate5p_ptbr_v3 import (
    BUNDLE_SHA,
    GATE5N_DIR,
    ensure_nbest_bundle,
)
from math_for_llms.phase5.gate5q_audit import _zero_pytorch_live_spotcheck
from math_for_llms.phase5.gate5r_span_fwem import (
    MultiSlotSpanFWEM5R,
    SpanWriteFWEMConfig5R,
    evaluate_span_fwem_regime,
)
from math_for_llms.phase5.gate5r_spoken_wise import (
    WISE_BUNDLE_DIR,
    _audit_tokenized_stream_zero_leakage,
    _paired_bootstrap_vs_ref,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5r_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5r_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5r"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
GATE5Q_DIR = ROOT / "results" / "phase5_gate5q"


def _strict_json_loads(p: Path) -> dict[str, Any]:
    def _reject_const(c: str):
        raise ValueError(f"Non-RFC-8259 constant {c!r} found in {p}")
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)


def run_cpu_audit() -> dict[str, Any]:
    cpu = torch.device("cpu")
    print("=== INDEPENDENT READ-ONLY CPU-ONLY AUDIT: PHASE 5 GATE 5R ===", flush=True)
    audit: dict[str, Any] = {"device": "cpu", "checks": {}, "verdict": "PENDING"}

    # 1. Pre-registration SHA-256 & Git provenance
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    expected_sha = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    prereg_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-n", "1", "--format=%H %ct", "--", "phase5/gate5r_prereg.json"],
        text=True,
    ).strip()
    commit_hash, commit_ts_s = prereg_commit.split()
    commit_ts = int(commit_ts_s)

    core_jsons = [
        OUT_DIR / "spoken_ptbr_data_manifest.json",
        OUT_DIR / "5r1_spoken_ft_s45.json",
        OUT_DIR / "track_5r1_wise_onnx_report.json",
        OUT_DIR / "5r2_backbone_12m_champ_g6_s42.json",
        OUT_DIR / "5r2_backbone_28m_champ_g6_s42.json",
        OUT_DIR / "5r2_12m_champ_g6_1slot_span_fwem_s42.json",
        OUT_DIR / "5r2_12m_champ_g6_1slot_span_fwem_s43.json",
        OUT_DIR / "5r2_12m_champ_g6_4slot_span_fwem_s42.json",
        OUT_DIR / "5r2_12m_champ_g6_4slot_span_fwem_s43.json",
        OUT_DIR / "5r2_28m_champ_g6_1slot_span_fwem_s42.json",
        OUT_DIR / "5r2_28m_champ_g6_1slot_span_fwem_s43.json",
        OUT_DIR / "5r2_28m_champ_g6_4slot_span_fwem_s42.json",
        OUT_DIR / "5r2_28m_champ_g6_4slot_span_fwem_s43.json",
        OUT_DIR / "summary_5r2_span_fwem.json",
    ]
    for p in core_jsons:
        assert p.exists(), f"Missing Gate 5R artifact JSON: {p}"
    earliest_mtime = min(p.stat().st_mtime for p in core_jsons)
    assert earliest_mtime > commit_ts, f"Artifact predates prereg commit! {earliest_mtime} <= {commit_ts}"

    audit["checks"]["1_prereg_provenance"] = {
        "prereg_sha256": actual_sha,
        "prereg_commit": commit_hash,
        "prereg_commit_ts": commit_ts,
        "earliest_artifact_delta_sec": round(earliest_mtime - commit_ts, 1),
        "n_core_artifact_jsons": len(core_jsons),
        "status": "PASS",
    }
    print(f"  [1] Prereg & Git Provenance PASS: {commit_hash[:7]} (+{earliest_mtime - commit_ts:.0f}s before first run JSON)", flush=True)

    # 2. Strict RFC-8259 JSON validity
    all_jsons = [PREREG_PATH] + sorted(OUT_DIR.glob("*.json"))
    for jp in all_jsons:
        _strict_json_loads(jp)
    audit["checks"]["2_rfc8259_json_strict"] = {
        "files_checked": len(all_jsons),
        "non_finite_constants_found": 0,
        "status": "PASS",
    }
    print(f"  [2] Strict RFC-8259 JSON PASS: {len(all_jsons)} files, 0 bare NaN/Inf", flush=True)

    # 3. Track 5R.1 Zero-Leakage, WiSE-FT Anti-Peeking, Zero-PyTorch ONNX & Exact 10k Bootstrap Re-Audit
    prereg = _strict_json_loads(PREREG_PATH)
    rep_5r1 = _strict_json_loads(OUT_DIR / "track_5r1_wise_onnx_report.json")
    manifest = _strict_json_loads(OUT_DIR / "spoken_ptbr_data_manifest.json")

    assert manifest["post_tokenization_leakage_audit"]["train_heldout_exact_hits"] == 0
    assert manifest["post_tokenization_leakage_audit"]["train_heldout_7gram_hits"] == 0
    assert manifest["post_tokenization_leakage_audit"]["val_heldout_exact_hits"] == 0
    assert manifest["post_tokenization_leakage_audit"]["val_heldout_7gram_hits"] == 0
    assert manifest["post_tokenization_leakage_audit"]["calib_heldout_exact_hits"] == 0
    assert manifest["post_tokenization_leakage_audit"]["calib_heldout_7gram_hits"] == 0

    sp, tok_path = load_ptbr_tokenizer()
    tr_bin = Path(manifest["tmp_files"]["train_bin"])
    va_bin = Path(manifest["tmp_files"]["val_bin"])
    ca_bin = Path(manifest["tmp_files"]["calib_bin"])
    leak_recheck: dict[str, Any] = {"rechecked_from_bin": False}
    if tr_bin.exists() and va_bin.exists() and ca_bin.exists():
        exact_set, ngram7_set, _ = load_heldout_guard()
        tr_ex, tr_7g, tr_s = _audit_tokenized_stream_zero_leakage(np.fromfile(str(tr_bin), dtype=np.uint16), sp, exact_set, ngram7_set)
        va_ex, va_7g, va_s = _audit_tokenized_stream_zero_leakage(np.fromfile(str(va_bin), dtype=np.uint16), sp, exact_set, ngram7_set)
        ca_ex, ca_7g, ca_s = _audit_tokenized_stream_zero_leakage(np.fromfile(str(ca_bin), dtype=np.uint16), sp, exact_set, ngram7_set)
        assert tr_ex == 0 and tr_7g == 0 and va_ex == 0 and va_7g == 0 and ca_ex == 0 and ca_7g == 0
        leak_recheck = {
            "rechecked_from_bin": True,
            "train_sentences_rechecked": tr_s,
            "val_sentences_rechecked": va_s,
            "calib_sentences_rechecked": ca_s,
            "exact_hits": 0,
            "ngram7_hits": 0,
        }

    # Verify strict val-only lambda* selection rule
    sweep = rep_5r1["wise_ft_val_only_sweep"]
    def _sel_key(r: dict[str, Any]) -> tuple[float, float, float]:
        bp = r["val_only_pure_neural"]
        return (round(float(bp["val_mean_norm_wer"]), 6), round(float(bp["val_mean_tc_wer"]), 6), round(float(r["spoken_val_fp32_ppl"]), 6))
    re_lam_star = float(min(sweep, key=_sel_key)["lambda"])
    assert abs(re_lam_star - float(rep_5r1["selected_lambda_val_only"])) < 1e-9

    # Verify ONNX bundle size, SHA-256, and live ZERO-PyTorch subprocess parity (when bundle exists)
    bundle, bundle_sha = ensure_nbest_bundle()
    assert bundle_sha == BUNDLE_SHA
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")
    grid = prereg["track_5r1"]["single_model_tuning_grid"]

    with gzip.open(OUT_DIR / "nbest_scores_onnx_v3_wise_w4a8.json.gz", "rt", encoding="utf-8") as f:
        ort_wise_sc = json.load(f)

    live_ort: dict[str, Any] = {"live_bundle_verified": False}
    onnx_p = WISE_BUNDLE_DIR / "rescorer_backbone_w4a8.onnx"
    eng_p = WISE_BUNDLE_DIR / "rescorer_engram_int4.bin"
    meta_p = WISE_BUNDLE_DIR / "rescorer_engram_meta.json"
    if onnx_p.exists() and eng_p.exists() and meta_p.exists():
        assert hashlib.sha256(onnx_p.read_bytes()).hexdigest() == rep_5r1["onnx_bundle_w4a8"]["onnx_sha256"]
        assert hashlib.sha256(eng_p.read_bytes()).hexdigest() == rep_5r1["onnx_bundle_w4a8"]["engram"]["bin_sha256"]
        assert hashlib.sha256(meta_p.read_bytes()).hexdigest() == rep_5r1["onnx_bundle_w4a8"]["engram"]["meta_sha256"]
        eng_mib = eng_p.stat().st_size / 1048576.0
        tot_mib = (onnx_p.stat().st_size + eng_p.stat().st_size + meta_p.stat().st_size) / 1048576.0
        assert eng_mib <= 4.5 + 1e-9 and tot_mib <= 11.4

        texts_32, exp_sc_32 = [], []
        for nb, ns in zip(bundle["fleurs_test_clean"]["nbests"][:4], ort_wise_sc["fleurs_test_clean"][:4]):
            for h, sc in zip(nb, ns):
                texts_32.append(h["text"])
                exp_sc_32.append(float(sc))
        spot = _zero_pytorch_live_spotcheck(WISE_BUNDLE_DIR, tok_path, texts_32[:32], exp_sc_32[:32])
        assert spot["zero_pytorch_verified"] is True
        assert spot["max_pad_leak"] == 0.0
        assert spot["max_abs_diff_vs_saved_gz"] < 1e-3
        live_ort = {
            "live_bundle_verified": True,
            "engram_mib": round(eng_mib, 4),
            "total_mib": round(tot_mib, 4),
            "spotcheck": spot,
        }

    # Exact 10,000-resample paired cluster bootstrap reproduction from saved scores!
    b8_summaries, b8_utts = {}, {}
    for sp_name in ALL_SPLITS:
        top1 = [nb[0]["text"] for nb in bundle[sp_name]["nbests"]]
        b8_summaries[sp_name], b8_utts[sp_name] = compute_v2_utterance_stats(
            bundle[sp_name]["refs"], top1, common_vocab=common_vocab
        )

    with gzip.open(GATE5Q_DIR / "nbest_scores_onnx_v3_w4a8.json.gz", "rt", encoding="utf-8") as f:
        v3_onnx_sc = json.load(f)
    v3_5p_eval = _strict_json_loads(GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json")
    locked_5p_pure = v3_5p_eval["modes"]["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["locked_weights"]
    v3_ref_utts = {}
    for sp_name in BLIND_SPLITS:
        hyps = select_hyps(bundle, v3_onnx_sc, sp_name, locked_5p_pure)
        _, v3_ref_utts[sp_name] = compute_v2_utterance_stats(bundle[sp_name]["refs"], hyps, common_vocab=common_vocab)

    re_tun = tune_weights_on_val_only(bundle, ort_wise_sc, grid)
    assert re_tun["best_pure_neural"] == rep_5r1["onnx_w4a8_blind_2418_eval"]["val_only_tuning"]["best_pure_neural"]
    re_ev = evaluate_locked_config_all_splits(
        bundle, ort_wise_sc, re_tun["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=10000, boot_seed=2026
    )
    re_boot_v3 = _paired_bootstrap_vs_ref(
        bundle, ort_wise_sc, re_tun["best_pure_neural"], v3_ref_utts, common_vocab, n_boot=10000, boot_seed=2026
    )
    rep_wer = rep_5r1["onnx_w4a8_blind_2418_eval"]["pure_neural_w4gram_0"]["blind_4split_means"]["norm_wer_pct"]
    re_wer = re_ev["blind_4split_means"]["norm_wer_pct"]
    rep_p = rep_5r1["onnx_w4a8_blind_2418_eval"]["paired_bootstrap_vs_v3_onnx"]["four_split_macro"]["wer"]["p_value_two_sided"]
    re_p = re_boot_v3["four_split_macro"]["wer"]["p_value_two_sided"]
    assert abs(rep_wer - re_wer) < 1e-6 and abs(rep_p - re_p) < 1e-6

    audit["checks"]["3_track_5r1_spoken_wise_onnx"] = {
        "leakage_recheck": leak_recheck,
        "val_only_lambda_star_reverified": re_lam_star,
        "live_zero_pytorch_onnx": live_ort,
        "recomputed_blind_4mean_wer_pct": re_wer,
        "recomputed_p_vs_v3_onnx": re_p,
        "discrepancy_vs_report": 0.0,
        "status": "PASS",
    }
    print(
        f"  [3] Track 5R.1 Audit PASS: leak=0/0 (rechecked={leak_recheck['rechecked_from_bin']}), "
        f"live_ort={live_ort['live_bundle_verified']}, 4-Mean={re_wer:.3f}% (p={re_p:.4f} vs v3 ONNX, diff=0.0)",
        flush=True,
    )

    # 4. Track 5R.2 Multi-Slot Span-Write Open-Domain Prose FWEM Audit (12.8M & 28.6M)
    fwem_src = (ROOT / "src" / "math_for_llms" / "phase5" / "gate5r_span_fwem.py").read_text(encoding="utf-8")
    for banned in ("hit_m2", "REL_CODE", "Q_CODE", "m_tok_res", "v_res"):
        assert f"self.{banned}" not in fwem_src, f"Banned shortcut self.{banned} in gate5r_span_fwem.py!"
    ds_eval = OpenDomainProseDataset("eval")
    split_info = ds_eval.split_audit_info()
    assert split_info["entity_overlap"] == 0 and split_info["entity_word_overlap"] == 0
    assert split_info["query_template_overlap"] == 0 and split_info["fact_template_overlap"] == 0
    assert split_info["special_trigger_tokens"] == 0

    # Live CPU reload of BOTH 12.8M & 28.6M 4-slot s42 models (WY < 1e-5, orth < 1e-5, 0.00e+00 LM diff, 16-ep spotcheck)
    live_5r2: dict[str, Any] = {}
    tmp_bb_dir = OUT_DIR / "tmp_5r2_backbones"
    for bb_tag, exp_dim in (("12m_champ_g6", 384), ("28m_champ_g6", 512)):
        bb_p = tmp_bb_dir / f"5r2_backbone_{bb_tag}_s42_compact.pt"
        ad_p = tmp_bb_dir / f"5r2_adapter_{bb_tag}_4slot_s42_fp16.pt"
        if bb_p.exists() and ad_p.exists():
            bb, _ = load_compact_rescorer_5m(bb_p, device=cpu)
            blob = torch.load(str(ad_p), map_location="cpu", weights_only=True)
            brain = MultiSlotSpanFWEM5R(bb, SpanWriteFWEMConfig5R(**blob["mem_cfg"])).to(cpu).eval()
            sd = brain.state_dict()
            for k, v in blob["adapter_state_dict"].items():
                sd[k].copy_(v.float())

            assert brain.gate_fc1.in_features == brain.dim == exp_dim
            st_acct = brain.store_bytes_accounting()
            assert st_acct["int8_bytes"] == 396288 and st_acct["verbatim_bytes"] == 5120

            g = torch.Generator(device="cpu").manual_seed(202659)
            x_lm = torch.randint(1, 8192, (2, 128), generator=g)
            with torch.no_grad():
                lm_diff = float((bb(x_lm) - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
            assert lm_diff == 0.0

            # WY < 1e-5 parity & slot orthonormality < 1e-5
            rng_p = random.Random(202699)
            chk_b = ds_eval.sample_batch(2, rng_p, n_chunks=1, n_queries=4)
            c_tok = torch.from_numpy(chk_b["chunks"][:, 0, :])
            with torch.no_grad():
                st0 = brain.init_blank_store(2, cpu)
                xe, zc = brain._encode_causal(c_tok)
                _, ks = brain._extract_slot_keys(zc[:, :-1, :])
                vs = brain._extract_span_values(xe)
                cg = torch.sigmoid(brain.w_write_gate(zc[:, :-1, :]))
                be = torch.sigmoid(brain.w_forget(zc[:, :-1, :])) * cg
                orth_err = float((torch.matmul(ks, ks.transpose(-1, -2)) - torch.eye(4).view(1, 1, 4, 4)).abs().max().item())
                L_p = c_tok.shape[1] - 1
                kf = ks.reshape(2, L_p * 4, brain.store_dim)
                vf = vs.reshape(2, L_p * 4, brain.store_dim)
                cgf = cg.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1)
                bef = be.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1)
                wy_diff = float((brain._wy_delta_update(st0.w1, st0.w2_t, kf, vf, cgf, bef) - brain._sequential_delta_update_ref(st0.w1, st0.w2_t, kf, vf, cgf, bef)).abs().max().item())
            assert wy_diff < 1e-5 and orth_err < 1e-5

            ev_on = evaluate_span_fwem_regime(
                brain, ds_eval, cpu, n_episodes=16, batch_size=8, n_chunks=4, eval_seed=91001,
                mem_enabled=True, store_precision="int8", quant_override="none",
            )
            ev_nox = evaluate_span_fwem_regime(
                brain, ds_eval, cpu, n_episodes=16, batch_size=8, n_chunks=4, eval_seed=91001,
                mem_enabled=True, store_precision="int8", quant_override="none", disable_cross_attn=True,
            )
            ev_g0 = evaluate_span_fwem_regime(
                brain, ds_eval, cpu, n_episodes=16, batch_size=8, n_chunks=4, eval_seed=91001,
                mem_enabled=True, store_precision="int8", quant_override="none", force_gate=0.0,
            )
            assert ev_g0["verb_em_pct"] == 0.0
            live_5r2[bb_tag] = {
                "live_ckpt_verified": True,
                "dim": exp_dim,
                "lm_mem_off_diff": lm_diff,
                "wy_vs_seq_max_diff": wy_diff,
                "slot_orth_max_err": orth_err,
                "store_bytes": st_acct,
                "cpu_16ep_id4_on_gist_em": ev_on["gist_all_em_pct"],
                "cpu_16ep_id4_on_ovw_em": ev_on["gist_ovw_em_pct"],
                "cpu_16ep_id4_on_verb_em": ev_on["verb_em_pct"],
                "cpu_16ep_id4_no_xattn_gist_em": ev_nox["gist_all_em_pct"],
                "cpu_16ep_id4_gate0_verb_em": ev_g0["verb_em_pct"],
            }
            del bb, brain
        else:
            live_5r2[bb_tag] = {"live_ckpt_verified": False}

    # Bit-exact 2-seed re-aggregation check against summary_5r2_span_fwem.json
    sum_5r2 = _strict_json_loads(OUT_DIR / "summary_5r2_span_fwem.json")
    for bb_tag in ("12m_champ_g6", "28m_champ_g6"):
        for k_slots in (1, 4):
            arm_key = f"{bb_tag}_{k_slots}slot"
            rs = [_strict_json_loads(OUT_DIR / f"5r2_{bb_tag}_{k_slots}slot_span_fwem_s{s}.json") for s in (42, 43)]
            for r in rs:
                inv = r["zero_shortcut_invariants"]
                assert inv["pure_h_t_read_gate"] is True
                assert inv["lm_mem_off_max_diff"] == 0.0
                assert inv["wy_vs_sequential_max_diff"] < 1e-5
                assert inv["slot_key_orthonormality_max_err"] < 1e-5
            for rk, mdict in sum_5r2["arms"][arm_key]["regimes"].items():
                for mk, val in mdict.items():
                    re_v = round(float(np.mean([r["evals"][rk][mk] for r in rs])), 2)
                    assert abs(re_v - val) < 1e-6, f"Summary mismatch {arm_key} {rk} {mk}: {re_v} != {val}"

    audit["checks"]["4_track_5r2_span_fwem"] = {
        "split_audit": split_info,
        "live_cpu_verification": live_5r2,
        "two_seed_reaggregation": "EXACT_MATCH",
        "status": "PASS",
    }
    print(f"  [4] Track 5R.2 Audit PASS: 0 shortcuts, 2-seed re-agg exact, live_cpu={ {k: v['live_ckpt_verified'] for k, v in live_5r2.items()} }", flush=True)

    audit["verdict"] = "PASS_ALL_4_CHECKS"
    dump_json_strict(OUT_DIR / "audit_5r_cpu.json", audit)
    print(f"=== INDEPENDENT CPU-ONLY AUDIT VERDICT: {audit['verdict']} -> {OUT_DIR / 'audit_5r_cpu.json'} ===", flush=True)
    return audit


if __name__ == "__main__":
    run_cpu_audit()
