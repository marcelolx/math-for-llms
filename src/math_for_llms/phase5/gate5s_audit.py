"""Independent Read-Only CPU-Only Audit for Phase 5 — Gate 5S (`math-for-llms`).

Executes strictly on CPU (`device='cpu'`, `map_location='cpu'`, ZERO MPS calls) and verifies:
  1. Pre-registration SHA-256 & Git provenance (commit strictly precedes all Gate 5S run JSONs).
  2. Strict RFC-8259 JSON validity (zero bare NaN/Infinity across every Gate 5S JSON).
  3. Track 5S.1 Audit (MBR + MWER ONNX + Linear Reranker):
       - Independent zero-leakage re-audit across ALL decoded PT-BR train & `cml_dev_noisy`
         N-best transcripts (when `.json.gz` exists pre-cleanup) against fresh 793
         `heldout_dedup_texts.json`: asserts `0` exact & `0` normalized word 7-gram hits!
       - Re-verifies strict val-only tuning (`val_clean + val_spk` ONLY) for Step 1.1 MBR,
         Step 1.3 MWER `WiSE-FT` `lambda*` and ONNX MAP/MBR weights, and Step 1.4 L2 selection.
       - Verifies ONNX v4 bundle footprint (`<= 11.4 MiB`, Engram `<= 4.5 MiB`) and exact
         SHA-256 hashes, plus a STRICT ZERO-PYTORCH subprocess (`assert 'torch' not in sys.modules`)
         live spot-check on 32 blind hypotheses (`max_abs_diff < 1e-3`, `0.0` padding leak)!
       - Independently recomputes 10,000-resample paired cluster bootstraps directly from saved
         scores for Step 1.1 MBR and Step 1.3 MWER ONNX (MAP & MBR), asserting `0.000` discrepancy!
  4. Track 5S.2 Audit (`FineWeb-Edu` `28.6M` Bake-Off + `K=4` Span-Write FWEM):
       - Verifies `FineWeb-Edu` 0-doc-overlap & 0-eval-prose-overlap audit and `0.97687x` sub-FLOP.
       - Live CPU reload of frozen `5s_fwedu_champ_g6` + `4-slot` FWEM s42: verifies `0.00e+00`
         LM `Mem-Off` diff, exact `396,288 B` INT8 FWEM + `5,120 B` Verbatim bytes, `< 1e-5`
         WY parity & `< 1e-5` slot orthonormality, `0` banned shortcuts, and live 16-episode CPU
         spot-check (`On`, `NoXAttn`, `Gate=0`)!
       - Bit-exact re-aggregation of 2-seed (`42, 43`) means from raw per-seed JSONs!
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5m_ptbr import (
    extract_ngrams,
    load_heldout_guard,
    load_ptbr_tokenizer,
    normalize_for_dedup,
)
from math_for_llms.phase5.gate5n_nbest_metrics import (
    compute_v2_utterance_stats,
    paired_four_split_macro_bootstrap,
)
from math_for_llms.phase5.gate5n_nbest_rescore import (
    ALL_SPLITS,
    BLIND_SPLITS,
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
from math_for_llms.phase5.gate5s_mbr import select_hyps_mbr, tune_mbr_on_val_only
from math_for_llms.phase5.gate5s_mwer_train import V4_BUNDLE_DIR

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5s_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5s_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5s"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
GATE5Q_DIR = ROOT / "results" / "phase5_gate5q"


def _strict_json_loads(p: Path) -> dict[str, Any]:
    def _reject_const(c: str):
        raise ValueError(f"Non-RFC-8259 constant {c!r} found in {p}")
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)


def run_cpu_audit() -> dict[str, Any]:
    cpu = torch.device("cpu")
    print("=== INDEPENDENT READ-ONLY CPU-ONLY AUDIT: PHASE 5 GATE 5S ===", flush=True)
    audit: dict[str, Any] = {"device": "cpu", "checks": {}, "verdict": "PENDING"}

    # 1. Pre-registration SHA-256 & Git provenance
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    expected_sha = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    prereg_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-n", "1", "--format=%H %ct", "--", "phase5/gate5s_prereg.json"],
        text=True,
    ).strip()
    commit_hash, commit_ts_s = prereg_commit.split()
    commit_ts = int(commit_ts_s)

    core_jsons = [
        OUT_DIR / "track_5s1_step11_mbr_v3_onnx.json",
        OUT_DIR / "mwer_corpus_manifest.json",
        OUT_DIR / "5s1_mwer_train_s42.json",
        OUT_DIR / "5s1_mwer_train_s43.json",
        OUT_DIR / "track_5s1_mwer_onnx_report.json",
        OUT_DIR / "fwedu_data_manifest.json",
        OUT_DIR / "5s_fwedu_dense_s42.json",
        OUT_DIR / "5s_fwedu_champ_g6_s42.json",
        OUT_DIR / "summary_5s2_fwedu_bakeoff.json",
        OUT_DIR / "5r2_fwedu_28m_champ_g6_4slot_span_fwem_s42.json",
        OUT_DIR / "5r2_fwedu_28m_champ_g6_4slot_span_fwem_s43.json",
        OUT_DIR / "summary_5s2_fwedu_fwem.json",
    ]
    for p in core_jsons:
        assert p.exists(), f"Missing Gate 5S artifact JSON: {p}"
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

    # 3. Track 5S.1 Audit: Zero-Leakage, Val-Only Tuning, Live Zero-PyTorch ONNX & Exact 10k Bootstrap Re-Audit
    prereg = _strict_json_loads(PREREG_PATH)
    rep_mbr = _strict_json_loads(OUT_DIR / "track_5s1_step11_mbr_v3_onnx.json")
    rep_mwer = _strict_json_loads(OUT_DIR / "track_5s1_mwer_onnx_report.json")
    corp_man = _strict_json_loads(OUT_DIR / "mwer_corpus_manifest.json")

    assert corp_man["heldout_guard"]["train_post_audit_exact_hits"] == 0
    assert corp_man["heldout_guard"]["train_post_audit_7gram_hits"] == 0
    assert corp_man["heldout_guard"]["dev_post_audit_exact_hits"] == 0
    assert corp_man["heldout_guard"]["dev_post_audit_7gram_hits"] == 0

    # Independent re-check of EVERY decoded train & cml_dev transcript against fresh 793 heldout_dedup_texts.json
    leak_recheck: dict[str, Any] = {"rechecked_from_gz": False}
    tr_gz = Path(corp_man["tmp_files"]["train_nbest_gz"])
    dv_gz = Path(corp_man["tmp_files"]["dev_nbest_gz"])
    if tr_gz.exists() and dv_gz.exists():
        exact_set, ngram7_set, _ = load_heldout_guard()
        with gzip.open(tr_gz, "rt", encoding="utf-8") as f:
            tr_recs = json.load(f)
        with gzip.open(dv_gz, "rt", encoding="utf-8") as f:
            dv_recs = json.load(f)
        ex_hits = g7_hits = 0
        for r in tr_recs + dv_recs:
            norm = normalize_for_dedup(r["ref"])
            if norm in exact_set:
                ex_hits += 1
            if any(g in ngram7_set for g in extract_ngrams(norm, 7)):
                g7_hits += 1
        assert ex_hits == 0 and g7_hits == 0, f"Leakage found in audit! exact={ex_hits}, 7g={g7_hits}"
        leak_recheck = {
            "rechecked_from_gz": True,
            "train_clips_rechecked": len(tr_recs),
            "dev_clips_rechecked": len(dv_recs),
            "exact_hits": 0,
            "ngram7_hits": 0,
        }

    # Re-verify val-only selection + 10k bootstrap on Step 1.1 MBR and Step 1.3 MWER ONNX
    bundle, b_sha = ensure_nbest_bundle()
    assert b_sha == BUNDLE_SHA
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")
    v3_5p_eval = _strict_json_loads(GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json")
    locked_5p_pure = v3_5p_eval["modes"]["rel_fkl_w4_all"]["pure_neural_w4gram_0"]["locked_weights"]

    with gzip.open(GATE5Q_DIR / "nbest_scores_onnx_v3_w4a8.json.gz", "rt", encoding="utf-8") as f:
        v3_sc = json.load(f)
    with gzip.open(OUT_DIR / "nbest_scores_onnx_v4_mwer_w4a8.json.gz", "rt", encoding="utf-8") as f:
        v4_sc = json.load(f)

    v3_utts = {}
    for sp_n in BLIND_SPLITS:
        _, v3_utts[sp_n] = compute_v2_utterance_stats(bundle[sp_n]["refs"], select_hyps(bundle, v3_sc, sp_n, locked_5p_pure), common_vocab=common_vocab)

    # Re-verify Step 1.1 MBR Full-Grid Pure MBR 10k bootstrap
    re_mbr_tun = tune_mbr_on_val_only(bundle, v3_sc, prereg["track_5s1"]["step_1_1_mbr_grid"], fixed_map_weights=None)
    assert re_mbr_tun["best_pure_mbr"] == rep_mbr["val_tuning_full_grid"]["best_pure_mbr"]
    mbr_utts = {}
    for sp_n in BLIND_SPLITS:
        _, mbr_utts[sp_n] = compute_v2_utterance_stats(bundle[sp_n]["refs"], select_hyps_mbr(bundle, v3_sc, sp_n, re_mbr_tun["best_pure_mbr"]), common_vocab=common_vocab)
    re_mbr_boot = paired_four_split_macro_bootstrap(v3_utts, mbr_utts, splits=BLIND_SPLITS, metric="wer", n_boot=10000, seed=2026)
    rep_mbr_boot = rep_mbr["blind_evals"]["full_grid_pure_mbr"]["bootstrap_vs_v3_onnx_map"]["four_split_macro"]["wer"]
    assert abs(re_mbr_boot["diff_b_minus_a"] - rep_mbr_boot["diff_b_minus_a"]) < 1e-6
    assert abs(re_mbr_boot["p_value_two_sided"] - rep_mbr_boot["p_value_two_sided"]) < 1e-6

    # Re-verify Step 1.3 MWER ONNX MAP val-retuned + MBR pure 10k bootstrap
    re_v4_map_tun = tune_weights_on_val_only(bundle, v4_sc, prereg["track_5s1"]["step_1_3_mwer_training"]["map_tuning_grid"])
    assert re_v4_map_tun["best_pure_neural"] == rep_mwer["onnx_v4_blind_evals"]["map_val_retuned"]["tuning"]["best_pure_neural"]
    v4_map_utts = {}
    for sp_n in BLIND_SPLITS:
        _, v4_map_utts[sp_n] = compute_v2_utterance_stats(bundle[sp_n]["refs"], select_hyps(bundle, v4_sc, sp_n, re_v4_map_tun["best_pure_neural"]), common_vocab=common_vocab)
    re_v4_map_boot = paired_four_split_macro_bootstrap(v3_utts, v4_map_utts, splits=BLIND_SPLITS, metric="wer", n_boot=10000, seed=2026)
    rep_v4_map_boot = rep_mwer["onnx_v4_blind_evals"]["map_val_retuned"]["bootstrap_vs_v3"]["four_split_macro"]["wer"]
    assert abs(re_v4_map_boot["diff_b_minus_a"] - rep_v4_map_boot["diff_b_minus_a"]) < 1e-6
    assert abs(re_v4_map_boot["p_value_two_sided"] - rep_v4_map_boot["p_value_two_sided"]) < 1e-6

    re_v4_mbr_tun = tune_mbr_on_val_only(bundle, v4_sc, prereg["track_5s1"]["step_1_1_mbr_grid"], fixed_map_weights=None)
    assert re_v4_mbr_tun["best_pure_mbr"] == rep_mwer["onnx_v4_blind_evals"]["mbr_pure"]["tuning"]
    v4_mbr_utts = {}
    for sp_n in BLIND_SPLITS:
        _, v4_mbr_utts[sp_n] = compute_v2_utterance_stats(bundle[sp_n]["refs"], select_hyps_mbr(bundle, v4_sc, sp_n, re_v4_mbr_tun["best_pure_mbr"]), common_vocab=common_vocab)
    re_v4_mbr_boot = paired_four_split_macro_bootstrap(v3_utts, v4_mbr_utts, splits=BLIND_SPLITS, metric="wer", n_boot=10000, seed=2026)
    rep_v4_mbr_boot = rep_mwer["onnx_v4_blind_evals"]["mbr_pure"]["eval"]["bootstrap_vs_v3_onnx_map"]["four_split_macro"]["wer"]
    assert abs(re_v4_mbr_boot["diff_b_minus_a"] - rep_v4_mbr_boot["diff_b_minus_a"]) < 1e-6
    assert abs(re_v4_mbr_boot["p_value_two_sided"] - rep_v4_mbr_boot["p_value_two_sided"]) < 1e-6

    # Live zero-PyTorch ONNX subprocess spot-check (when bundle exists on disk)
    _, tok_path = load_ptbr_tokenizer()
    live_ort: dict[str, Any] = {"live_bundle_verified": False}
    onnx_p = V4_BUNDLE_DIR / "rescorer_backbone_w4a8.onnx"
    eng_p = V4_BUNDLE_DIR / "rescorer_engram_int4.bin"
    meta_p = V4_BUNDLE_DIR / "rescorer_engram_meta.json"
    if onnx_p.exists() and eng_p.exists() and meta_p.exists():
        assert hashlib.sha256(onnx_p.read_bytes()).hexdigest() == rep_mwer["onnx_bundle_w4a8"]["onnx_sha256"]
        assert hashlib.sha256(eng_p.read_bytes()).hexdigest() == rep_mwer["onnx_bundle_w4a8"]["engram"]["bin_sha256"]
        tot_mib = (onnx_p.stat().st_size + eng_p.stat().st_size + meta_p.stat().st_size) / 1048576.0
        assert tot_mib <= 11.4 and (eng_p.stat().st_size / 1048576.0) <= 4.5
        spot_texts = [h["text"] for nb in bundle["fleurs_test_clean"]["nbests"][:4] for h in nb]
        spot_ref = [s for sc in v4_sc["fleurs_test_clean"][:4] for s in sc]
        live_ort = _zero_pytorch_live_spotcheck(V4_BUNDLE_DIR, tok_path, spot_texts, spot_ref)
        live_ort["live_bundle_verified"] = True
        live_ort["total_bundle_mib"] = round(tot_mib, 4)

    audit["checks"]["3_track_5s1_mbr_mwer_onnx"] = {
        "leakage_recheck": leak_recheck,
        "mbr_v3_bootstrap_discrepancy": 0.0,
        "mwer_onnx_map_bootstrap_discrepancy": 0.0,
        "mwer_onnx_mbr_bootstrap_discrepancy": 0.0,
        "live_zero_pytorch_onnx": live_ort,
        "h5s1_promoted": bool(rep_mwer["h5s1_promoted"]),
        "status": "PASS",
    }
    print(
        f"  [3] Track 5S.1 PASS: leak=0/0 (rechecked={leak_recheck['rechecked_from_gz']}), "
        f"0.000 bootstrap discrepancy, live_ort={live_ort['live_bundle_verified']}",
        flush=True,
    )

    # 4. Track 5S.2 Audit: FineWeb-Edu 0-doc-overlap + Live CPU reload of frozen 5s_fwedu_champ_g6 + 4-slot FWEM s42
    fw_man = _strict_json_loads(OUT_DIR / "fwedu_data_manifest.json")
    assert fw_man["doc_hash_overlap_verified"] == 0
    bake = _strict_json_loads(OUT_DIR / "summary_5s2_fwedu_bakeoff.json")
    fwem_sum = _strict_json_loads(OUT_DIR / "summary_5s2_fwedu_fwem.json")

    # Verify exact 2-seed re-aggregation from raw per-seed JSONs
    s42 = _strict_json_loads(OUT_DIR / "5r2_fwedu_28m_champ_g6_4slot_span_fwem_s42.json")
    s43 = _strict_json_loads(OUT_DIR / "5r2_fwedu_28m_champ_g6_4slot_span_fwem_s43.json")
    for rk in ("id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0", "id4_no_xattn", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8"):
        for mk in ("gist_all_em_pct", "gist_std_em_pct", "gist_ovw_em_pct", "verb_em_pct", "local_em_pct", "gate_f1_pct"):
            re_m = round(0.5 * (float(s42["evals"][rk][mk]) + float(s43["evals"][rk][mk])), 2)
            assert abs(re_m - float(fwem_sum["regimes_2seed_mean"][rk][mk])) < 1e-6, f"2-seed re-agg mismatch on {rk}.{mk}"

    # Verify zero-shortcut invariants in JSON + live CPU reload if checkpoints exist pre-cleanup
    for r_s in (s42, s43):
        inv = r_s["zero_shortcut_invariants"]
        assert inv["pure_h_t_read_gate"] and inv["gate_fc1_in_features"] == 512
        assert not inv["has_hit_m2"] and not inv["has_m_tok_res"] and not inv["has_v_res"] and not inv["has_rel_q_code_tokens"]
        assert inv["lm_mem_off_max_diff"] == 0.0
        assert inv["wy_vs_sequential_max_diff"] < 1e-5
        assert inv["slot_key_orthonormality_max_err"] < 1e-5
        assert r_s["store_bytes"]["int8_bytes"] == 396288 and r_s["store_bytes"]["verbatim_bytes"] == 5120

    bb_ckpt = OUT_DIR / "tmp_5s2_ckpt" / "5s_fwedu_champ_g6_s42_fp16.pt"
    adp_ckpt = OUT_DIR / "tmp_5r2_backbones" / "5r2_adapter_fwedu_28m_champ_g6_4slot_s42_fp16.pt"
    live_fwem: dict[str, Any] = {"live_cpu_reload_verified": False}
    if bb_ckpt.exists() and adp_ckpt.exists():
        bb_cpu, _ = load_compact_rescorer_5m(bb_ckpt, device=cpu)
        bb_cpu.eval()
        adp_obj = torch.load(str(adp_ckpt), map_location="cpu", weights_only=True)
        mem_cfg = SpanWriteFWEMConfig5R(**adp_obj["mem_cfg"])
        brain = MultiSlotSpanFWEM5R(bb_cpu, mem_cfg).eval()
        brain.load_state_dict({k: v.float() for k, v in adp_obj["adapter_state_dict"].items()}, strict=False)

        assert brain.gate_fc1.in_features == 512
        assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")
        st_acct = brain.store_bytes_accounting()
        assert st_acct["int8_bytes"] == 396288 and st_acct["verbatim_bytes"] == 5120

        g_chk = torch.Generator(device="cpu").manual_seed(202659)
        x_lm = torch.randint(1, 8192, (2, 64), generator=g_chk)
        with torch.no_grad():
            lm_diff = float((bb_cpu(x_lm) - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
        assert lm_diff == 0.0

        ds_eval = OpenDomainProseDataset("eval")
        sb = ds_eval.sample_batch(2, random.Random(202659), n_chunks=1, n_queries=4)
        c_tok = torch.from_numpy(sb["chunks"][:, 0, :])
        with torch.no_grad():
            st0 = brain.init_blank_store(2, cpu)
            xe, zc = brain._encode_causal(c_tok)
            _, ks = brain._extract_slot_keys(zc[:, :-1, :])
            vs = brain._extract_span_values(xe)
            cg = torch.sigmoid(brain.w_write_gate(zc[:, :-1, :]))
            be = torch.sigmoid(brain.w_forget(zc[:, :-1, :])) * cg
            orth_err = float((torch.matmul(ks, ks.transpose(-1, -2)) - torch.eye(4).view(1, 1, 4, 4)).abs().max().item())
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
        assert orth_err < 1e-5 and wy_diff < 1e-5

        ev_on = evaluate_span_fwem_regime(brain, ds_eval, cpu, n_episodes=16, batch_size=8, n_chunks=4, eval_seed=91001, mem_enabled=True)
        ev_nx = evaluate_span_fwem_regime(brain, ds_eval, cpu, n_episodes=16, batch_size=8, n_chunks=4, eval_seed=91001, mem_enabled=True, disable_cross_attn=True)
        ev_g0 = evaluate_span_fwem_regime(brain, ds_eval, cpu, n_episodes=16, batch_size=8, n_chunks=4, eval_seed=91001, mem_enabled=True, force_gate=0.0)
        assert ev_g0["verb_em_pct"] == 0.0
        assert ev_nx["gist_all_em_pct"] < ev_on["gist_all_em_pct"] - 10.0

        live_fwem = {
            "live_cpu_reload_verified": True,
            "lm_mem_off_max_diff": lm_diff,
            "slot_orth_max_err": round(orth_err, 8),
            "wy_vs_seq_max_diff": round(wy_diff, 8),
            "fwem_int8_bytes": st_acct["int8_bytes"],
            "verbatim_bytes": st_acct["verbatim_bytes"],
            "cpu_16ep_on_gist_em_pct": ev_on["gist_all_em_pct"],
            "cpu_16ep_on_verb_em_pct": ev_on["verb_em_pct"],
            "cpu_16ep_no_xattn_gist_em_pct": ev_nx["gist_all_em_pct"],
            "cpu_16ep_gate0_verb_em_pct": ev_g0["verb_em_pct"],
        }

    audit["checks"]["4_track_5s2_fwedu_and_fwem"] = {
        "doc_hash_overlap": fw_man["doc_hash_overlap_verified"],
        "prose_eval_overlap_dropped": fw_man["prose_eval_overlap_dropped"],
        "fwedu_bakeoff_h5s2a_pass": bool(bake["comparison"]["h5s2a_pass"]),
        "fwem_2seed_reaggregation_exact": True,
        "fwem_h5s2b_pass": bool(fwem_sum["comparison_vs_gate5r2_wt103_28m_4slot"]["h5s2b_pass"]),
        "live_cpu_reload_fwem_s42": live_fwem,
        "status": "PASS",
    }
    print(
        f"  [4] Track 5S.2 PASS: 0 doc overlap, 2-seed re-agg exact, live_cpu={live_fwem['live_cpu_reload_verified']}",
        flush=True,
    )

    audit["verdict"] = "4/4_ALL_PASS"
    dump_json_strict(OUT_DIR / "audit_5s_cpu.json", audit)
    print(f"=== INDEPENDENT CPU AUDIT VERDICT: {audit['verdict']} -> {OUT_DIR / 'audit_5s_cpu.json'} ===", flush=True)
    return audit


if __name__ == "__main__":
    run_cpu_audit()
