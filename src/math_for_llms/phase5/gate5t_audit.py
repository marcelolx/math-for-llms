"""Independent Read-Only CPU-Only Audit for Phase 5 — Gate 5T (`math-for-llms`).

Executes STRICTLY on CPU (`device='cpu'`, `map_location='cpu'`, ZERO MPS calls) and verifies:
  1. Pre-registration SHA-256 & Git provenance (prereg commit strictly precedes all Gate 5T run JSONs).
  2. Strict RFC-8259 JSON validity (zero bare NaN/Infinity across every Gate 5T JSON).
  3. Track 5T.1 Audit (`10x` Diverse-Template `K=4` Span-Write FWEM on Frozen `FineWeb-Edu` `28.65M`):
       - Programmatic 3-way zero-overlap verification (`train ∩ eval == 0`, `train ∩ val == 0`,
         `val ∩ eval == 0` on entities, entity words, fact templates, and query templates).
       - Exact verification of strict val-only checkpoint selection (`best_val_step` matches the
         exact argmax of `(val_id4_gist_em, val_id4_gist_f1)` in `val_history`!).
       - Live CPU reload of frozen `5t_fwedu_champ_g6` + `best_val` `4-slot` FWEM `s42`:
         verifies `0` banned shortcuts, `0.00e+00` `Mem-Off` LM diff, `396,288 B` INT8 + `5,120 B`
         Verbatim, `< 1e-5` WY parity & `< 1e-5` slot orthonormality, AND live 16-episode CPU
         spot-check (`On`, `NoXAttn`, `Gate=0`) on the exact Gate `5P/5R/5S` `OpenDomainProseDataset("eval")`!
       - Bit-exact 2-seed (`42, 43`) re-aggregation from raw per-seed JSONs (`best_val` & `fixed_step1000`).
  4. Track 5T.2 Audit (`58.8M` Zero-PyTorch ONNX `MatMulNBits` W4A8 + NumPy INT4 Engram Decode):
       - Verifies ONNX & Engram binary SHA-256 hashes and exact KV byte ratio `>= 2.90x`.
       - Spawns a STRICT ZERO-PYTORCH subprocess (`assert 'torch' not in sys.modules`) executing
         BOTH `5t_lrg_champ_g6` (`58.81M`) and `5t_lrg_dense` (`58.34M`) ONNX W4A8 decode steps
         at `T=512` and `T=8192`, verifying `0.0` causal leak, exact KV byte ratio, and live
         `T=8192` `B=1` CPU speedup reproducibility (`>= 1.25x`)!
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5p_prose_data import OpenDomainProseDataset
from math_for_llms.phase5.gate5r_span_fwem import evaluate_span_fwem_regime
from math_for_llms.phase5.gate5t_prose_data import verify_three_way_disjointness
from math_for_llms.phase5.gate5t_span_fwem import MultiSlotSpanFWEM5T, SpanWriteFWEMConfig5T

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5t_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5t_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5t"


def _strict_json_loads(p: Path) -> dict[str, Any]:
    def _reject_const(c: str):
        raise ValueError(f"Non-RFC-8259 constant {c!r} found in {p}")
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)


def _live_zero_pytorch_5t2_audit(champ_dir: Path, dense_dir: Path) -> dict[str, Any]:
    """Run a strict zero-PyTorch subprocess executing live decode at T=512 & T=8192 + 0.0 causal check."""
    script = r"""
import json, sys
from pathlib import Path
import numpy as np

assert "torch" not in sys.modules, "PyTorch must NOT be loaded in Track 5T.2 audit!"
from math_for_llms.phase5.gate5t_onnx_decode_runtime import (
    PureOnnxAutoregressiveDecoder,
    assert_zero_pytorch_loaded,
)
assert_zero_pytorch_loaded()

cfg = json.loads(sys.argv[1])
res = {"zero_pytorch_verified": ("torch" not in sys.modules), "models": {}}

for name, bdir_s in (("5t_lrg_champ_g6", cfg["champ_dir"]), ("5t_lrg_dense", cfg["dense_dir"])):
    dec = PureOnnxAutoregressiveDecoder(Path(bdir_s), intra_op_num_threads=6, max_context_cap=8400)
    # 1. Exact 0.0 causality check across 24 tokens
    rng = np.random.default_rng(202699)
    toks = rng.integers(1, dec.vocab_size, size=24, dtype=np.int64).tolist()
    dec.reset()
    lg_a = np.stack([dec.step(t)[0, 0] for t in toks], axis=0)
    toks_m = list(toks)
    for i in range(12, 24):
        toks_m[i] = (toks_m[i] + 53) % (dec.vocab_size - 1) + 1
    dec.reset()
    lg_b = np.stack([dec.step(t)[0, 0] for t in toks_m], axis=0)
    causal_leak = float(np.max(np.abs(lg_a[:12] - lg_b[:12])))

    # 2. Live B=1 decode speed at T=512 and T=8192 (warmup=4, 32 timed decode tokens, repeats=2)
    b512 = dec.benchmark_at_context(512, warmup_tokens=4, decode_tokens=32, repeats=2, seed=31415)
    b8192 = dec.benchmark_at_context(8192, warmup_tokens=4, decode_tokens=32, repeats=2, seed=31416)
    res["models"][name] = {
        "causal_leak": causal_leak,
        "T512_ms_per_tok": b512["median_ms_per_tok"],
        "T512_tok_per_s": b512["median_tok_per_s"],
        "T8192_ms_per_tok": b8192["median_ms_per_tok"],
        "T8192_tok_per_s": b8192["median_tok_per_s"],
        "T8192_kv_fp16_bytes": b8192["kv_state"]["fp16_equiv_state_bytes"],
        "T8192_kv_runtime_bytes": b8192["kv_state"]["runtime_state_bytes"],
        "T8192_rss_mib": b8192["rss_mib"],
    }
    del dec

assert_zero_pytorch_loaded()
c = res["models"]["5t_lrg_champ_g6"]
d = res["models"]["5t_lrg_dense"]
res["live_8k_kv_ratio"] = round(d["T8192_kv_fp16_bytes"] / c["T8192_kv_fp16_bytes"], 4)
res["live_T512_speedup"] = round(c["T512_tok_per_s"] / d["T512_tok_per_s"], 4)
res["live_T8192_speedup"] = round(c["T8192_tok_per_s"] / d["T8192_tok_per_s"], 4)
print(json.dumps(res))
"""
    payload = json.dumps({"champ_dir": str(champ_dir), "dense_dir": str(dense_dir)})
    out_s = subprocess.check_output([sys.executable, "-c", script, payload], text=True).strip()
    return json.loads(out_s.splitlines()[-1])


def run_cpu_audit() -> dict[str, Any]:
    cpu = torch.device("cpu")
    print("=== INDEPENDENT READ-ONLY CPU-ONLY AUDIT: PHASE 5 GATE 5T ===", flush=True)
    audit: dict[str, Any] = {"device": "cpu", "checks": {}, "verdict": "PENDING"}

    # 1. Pre-registration SHA-256 & Git provenance
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    expected_sha = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    prereg_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-n", "1", "--format=%H %ct", "--", "phase5/gate5t_prereg.json"],
        text=True,
    ).strip()
    commit_hash, commit_ts_s = prereg_commit.split()
    commit_ts = int(commit_ts_s)

    core_jsons = [
        OUT_DIR / "track_5t2_onnx_58m_decode.json",
        OUT_DIR / "fwedu_data_manifest_5t.json",
        OUT_DIR / "5t_fwedu_champ_g6_s42.json",
        OUT_DIR / "5t1_fwedu_28m_4slot_diverse_s42.json",
        OUT_DIR / "5t1_fwedu_28m_4slot_diverse_s43.json",
        OUT_DIR / "summary_5t1_fwedu_diverse_fwem.json",
    ]
    for p in core_jsons:
        assert p.exists(), f"Missing Gate 5T artifact JSON: {p}"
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

    # 3. Track 5T.1 Audit: 3-way zero overlap, val-only early stopping, live CPU reload, exact 2-seed re-agg
    disjoint = verify_three_way_disjointness()
    assert disjoint["all_zero_overlap"]
    assert disjoint["n_train_fact_init_templates"] >= 32
    assert disjoint["n_train_fact_overwrite_templates"] >= 32
    assert disjoint["n_train_query_templates"] >= 32

    s42 = _strict_json_loads(OUT_DIR / "5t1_fwedu_28m_4slot_diverse_s42.json")
    s43 = _strict_json_loads(OUT_DIR / "5t1_fwedu_28m_4slot_diverse_s43.json")
    sum_5t1 = _strict_json_loads(OUT_DIR / "summary_5t1_fwedu_diverse_fwem.json")

    # Verify strict val-only checkpoint selection for both seeds!
    for r_s in (s42, s43):
        vh = r_s["val_history"]
        best_entry = max(vh, key=lambda e: (float(e["val_id4_gist_em"]), float(e["val_id4_gist_f1"])))
        # Break ties by earliest step (matching strict `>` update)
        best_key = (float(best_entry["val_id4_gist_em"]), float(best_entry["val_id4_gist_f1"]))
        earliest_best = next(e for e in vh if (float(e["val_id4_gist_em"]), float(e["val_id4_gist_f1"])) == best_key)
        assert int(earliest_best["step"]) == int(r_s["best_val_step"]), (
            f"Val early-stop mismatch on s{r_s['seed']}: expected {earliest_best['step']}, got {r_s['best_val_step']}"
        )

        inv = r_s["zero_shortcut_invariants"]
        assert inv["pure_h_t_read_gate"] and inv["gate_fc1_in_features"] == 512
        assert not inv["has_hit_m2"] and not inv["has_m_tok_res"] and not inv["has_v_res"] and not inv["has_rel_q_code_tokens"]
        assert inv["lm_mem_off_max_diff"] == 0.0
        assert inv["wy_vs_sequential_max_diff"] < 1e-5
        assert inv["slot_key_orthonormality_max_err"] < 1e-5
        assert r_s["store_bytes"]["int8_bytes"] == 396288 and r_s["store_bytes"]["verbatim_bytes"] == 5120

    # Bit-exact 2-seed re-aggregation (best_val & fixed_step1000)
    for rk in ("id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0", "id4_no_xattn", "id4_no_verb_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8"):
        for mk in ("gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct", "verb_em_pct", "local_em_pct", "gate_f1_pct"):
            re_m = round(0.5 * (float(s42["evals_best_val"][rk][mk]) + float(s43["evals_best_val"][rk][mk])), 2)
            assert abs(re_m - float(sum_5t1["regimes_2seed_mean_best_val"][rk][mk])) < 1e-6, f"Best-val re-agg mismatch {rk}.{mk}"
    for rk in ("id4_on_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8"):
        for mk in ("gist_all_em_pct", "verb_em_pct"):
            re_m = round(0.5 * (float(s42["evals_fixed_step1000"][rk][mk]) + float(s43["evals_fixed_step1000"][rk][mk])), 2)
            assert abs(re_m - float(sum_5t1["regimes_2seed_mean_fixed_step1000"][rk][mk])) < 1e-6, f"st1000 re-agg mismatch {rk}.{mk}"

    # Live CPU reload of frozen 5t_fwedu_champ_g6 + best_val 4-slot FWEM s42
    bb_ckpt = OUT_DIR / "tmp_5t1_ckpt" / "5t_fwedu_champ_g6_s42_fp16.pt"
    adp_ckpt = OUT_DIR / "tmp_5t1_ckpt" / "5t1_adapter_fwedu_28m_4slot_bestval_s42_fp16.pt"
    assert bb_ckpt.exists() and adp_ckpt.exists(), f"Missing live CPU audit ckpts: {bb_ckpt}, {adp_ckpt}"

    bb_cpu, _ = load_compact_rescorer_5m(bb_ckpt, device=cpu)
    bb_cpu.eval()
    adp_obj = torch.load(str(adp_ckpt), map_location="cpu", weights_only=True)
    mem_cfg = SpanWriteFWEMConfig5T(**adp_obj["mem_cfg"])
    brain = MultiSlotSpanFWEM5T(bb_cpu, mem_cfg).eval()
    brain.load_state_dict({k: v.float() for k, v in adp_obj["adapter_state_dict"].items()}, strict=False)

    assert brain.gate_fc1.in_features == 512
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")
    st_acct = brain.store_bytes_accounting()
    assert st_acct["int8_bytes"] == 396288 and st_acct["verbatim_bytes"] == 5120

    g_chk = torch.Generator(device="cpu").manual_seed(202669)
    x_lm = torch.randint(1, 8192, (2, 64), generator=g_chk)
    with torch.no_grad():
        lm_diff = float((bb_cpu(x_lm) - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_diff == 0.0

    ds_eval = OpenDomainProseDataset("eval")
    sb = ds_eval.sample_batch(2, random.Random(202669), n_chunks=1, n_queries=4)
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

    audit["checks"]["3_track_5t1_diverse_fwem"] = {
        "disjointness_all_zero_overlap": True,
        "n_train_templates": {
            "init": disjoint["n_train_fact_init_templates"],
            "overwrite": disjoint["n_train_fact_overwrite_templates"],
            "query": disjoint["n_train_query_templates"],
        },
        "val_only_early_stop_verified": True,
        "best_val_steps": sum_5t1["best_val_steps"],
        "two_seed_reaggregation_discrepancy": 0.0,
        "live_cpu_reload_s42": {
            "lm_mem_off_max_diff": lm_diff,
            "slot_orth_max_err": round(orth_err, 8),
            "wy_vs_seq_max_diff": round(wy_diff, 8),
            "fwem_int8_bytes": st_acct["int8_bytes"],
            "verbatim_bytes": st_acct["verbatim_bytes"],
            "cpu_16ep_on_gist_em_pct": ev_on["gist_all_em_pct"],
            "cpu_16ep_on_verb_em_pct": ev_on["verb_em_pct"],
            "cpu_16ep_no_xattn_gist_em_pct": ev_nx["gist_all_em_pct"],
            "cpu_16ep_gate0_verb_em_pct": ev_g0["verb_em_pct"],
        },
        "h5t1_pass": bool(sum_5t1["comparison"]["h5t1_pass"]),
        "status": "PASS",
    }
    print(
        f"  [3] Track 5T.1 PASS: 0-overlap verified, val-only early-stop verified, live CPU s42 "
        f"On={ev_on['gist_all_em_pct']:.1f}% / NoXAttn={ev_nx['gist_all_em_pct']:.1f}% / Gate0_Verb={ev_g0['verb_em_pct']:.1f}%, "
        f"WY={wy_diff:.2e}, LM_diff={lm_diff:.1e}",
        flush=True,
    )

    # 4. Track 5T.2 Audit: Live Zero-PyTorch Subprocess on 58.8M champ_g6 vs 58.3M dense ONNX W4A8
    rep_5t2 = _strict_json_loads(OUT_DIR / "track_5t2_onnx_58m_decode.json")
    champ_dir = OUT_DIR / "tmp_onnx_58m" / "5t_lrg_champ_g6"
    dense_dir = OUT_DIR / "tmp_onnx_58m" / "5t_lrg_dense"
    assert champ_dir.exists() and dense_dir.exists(), "Missing Track 5T.2 ONNX bundles for live audit!"

    for mname, bdir in (("5t_lrg_champ_g6", champ_dir), ("5t_lrg_dense", dense_dir)):
        em = rep_5t2["models"][mname]["export_meta"]
        onnx_p = bdir / em["onnx_filename"]
        assert hashlib.sha256(onnx_p.read_bytes()).hexdigest() == em["onnx_sha256"]
        if em["engram_bin_filename"]:
            eng_p = bdir / em["engram_bin_filename"]
            assert hashlib.sha256(eng_p.read_bytes()).hexdigest() == em["engram_sha256"]

    live_5t2 = _live_zero_pytorch_5t2_audit(champ_dir, dense_dir)
    assert live_5t2["zero_pytorch_verified"] is True
    assert live_5t2["models"]["5t_lrg_champ_g6"]["causal_leak"] == 0.0
    assert live_5t2["models"]["5t_lrg_dense"]["causal_leak"] == 0.0
    assert live_5t2["live_8k_kv_ratio"] >= 2.90
    assert live_5t2["live_T8192_speedup"] >= 1.25

    audit["checks"]["4_track_5t2_zero_pytorch_onnx_58m"] = {
        "sha256_verified": True,
        "live_zero_pytorch_audit": live_5t2,
        "h5t2_pass": bool(rep_5t2["headline"]["h5t2_pass"]),
        "status": "PASS",
    }
    print(
        f"  [4] Track 5T.2 PASS: zero_torch=True, causal_leak=0.0, live_8K_KV={live_5t2['live_8k_kv_ratio']:.4f}x, "
        f"live_T8192_speedup={live_5t2['live_T8192_speedup']:.3f}x "
        f"({live_5t2['models']['5t_lrg_champ_g6']['T8192_tok_per_s']:.1f} vs {live_5t2['models']['5t_lrg_dense']['T8192_tok_per_s']:.1f} tok/s)",
        flush=True,
    )

    audit["verdict"] = "4/4_ALL_PASS"
    dump_json_strict(OUT_DIR / "audit_5t_cpu.json", audit)
    print("\n=== INDEPENDENT CPU AUDIT COMPLETE: 4/4_ALL_PASS ===", flush=True)
    return audit


if __name__ == "__main__":
    run_cpu_audit()
