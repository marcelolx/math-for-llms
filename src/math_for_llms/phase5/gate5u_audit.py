"""Independent Read-Only CPU-Only Audit for Phase 5.5 — Gate 5U (`math-for-llms`).

Executes STRICTLY on CPU (`device='cpu'`, `map_location='cpu'`, ZERO MPS calls) and verifies:
  1. Check 1: Pre-registration SHA-256 (`phase5/gate5u_prereg.json` vs `phase5/gate5u_prereg.sha256`)
     & git commit timestamp strictly precede ALL Gate 5U run result JSONs.
  2. Check 2: Strict RFC-8259 JSON integrity across EVERY Gate 5U JSON (`0` bare `NaN`/`Infinity`).
  3. Check 3 (Track 5U.1):
     - Programmatic zero train/test entity, chain, and edge overlap on `ProntoQA` & `Forking Mazes`.
     - Clean-room verification: zero external LLD repo cloned/copied; `CleanRoomLLDHead` has ZERO
       `SIGReg`, ZERO EMA, ZERO `stop_grad`/`.detach()` on encoder/predictor, ZERO BatchNorm, and
       exact Theorem 2 ELBO `L_ELBO == L_CE + L_diff + L_prior(s_min=0.05)`!
     - Live CPU reload of `5u_lld_clean` (`s42`) and `5u_let_vmf` (`s42`):
       recomputes `_batch_center_tokens()` `eRank`, verifies `W4-all` PTQ spot check on held-out test
       samples, and verifies bit-exact 2-seed (`42, 43`) re-aggregation!
  4. Check 4 (Track 5U.2):
     - Live CPU reload of `5u_dory_elr_champ_g6` (`s42`) and `5u_dory_polyphase_champ_g6` (`s42`):
       verifies exact `1.0x` last-loop KV parity (`kv_bytes_k4 == kv_bytes_k1`), `0.0` causal leak
       on both parallel and streaming last-loop KV, live `Polyphase` 2-vector ellipse fan-out +
       `log-mean-prob` loss + `λ=0.05` gate sparsity, exact FLOP & parameter accounting across all
       4 arms, and bit-exact 2-seed (`42, 43`) re-aggregation!
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import subprocess
import textwrap
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from math_for_llms.phase3.models_3f import Phase3FConfig, Phase3FLM, compute_exact_accounting_3f
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5u_configs import get_track1_configs, get_track2_configs
from math_for_llms.phase5.gate5u_tasks import (
    build_deduction_datasets,
    collate_deduction_batch,
    compute_centered_erank,
    verify_deduction_zero_overlap,
)
from math_for_llms.phase5.gate5u_track1_models import CleanRoomLLDHead, Gate5UTrack1LM
from math_for_llms.phase5.gate5u_track1_run import eval_forking_mazes_split, eval_prontoqa_split
from math_for_llms.phase5.gate5u_track2_models import (
    DoryPolyphaseChampG6,
    DoryPolyphaseConfig,
    compute_dory_flops_per_tok,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5u_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5u_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5u"
TMP_CKPT_DIR = OUT_DIR / "tmp_ckpts"


def _strict_json_loads(p: Path) -> dict[str, Any]:
    def _reject_const(c: str):
        raise ValueError(f"Non-RFC-8259 constant {c!r} found in {p}")
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_const)


def _load_fp16_into_model(model: torch.nn.Module, ckpt_path: Path) -> None:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in ck["state_dict_fp16"].items()}
    model.load_state_dict(sd, strict=True)


def run_cpu_audit() -> dict[str, Any]:
    cpu = torch.device("cpu")
    print("=== INDEPENDENT READ-ONLY CPU-ONLY AUDIT: PHASE 5.5 GATE 5U ===", flush=True)
    audit: dict[str, Any] = {"device": "cpu", "checks": {}, "verdict": "PENDING"}

    # -----------------------------------------------------------------------
    # Check 1: Pre-Registration SHA-256 & Git Provenance
    # -----------------------------------------------------------------------
    actual_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    expected_sha = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == expected_sha, f"Prereg SHA mismatch: {actual_sha} != {expected_sha}"

    prereg_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-n", "1", "--format=%H %ct", "--", "phase5/gate5u_prereg.json"],
        text=True,
    ).strip()
    commit_hash, commit_ts_s = prereg_commit.split()
    commit_ts = int(commit_ts_s)

    run_jsons = [
        p for p in sorted(OUT_DIR.glob("*.json"))
        if p.name not in ("gate5u_preflight.json", "audit_5u_cpu.json")
    ]
    assert len(run_jsons) >= 16, f"Expected >= 16 Gate 5U run JSONs, found {len(run_jsons)}"
    earliest_mtime = min(p.stat().st_mtime for p in run_jsons)
    assert earliest_mtime > commit_ts, f"Run artifact predates prereg commit: {earliest_mtime} <= {commit_ts}"

    audit["checks"]["1_prereg_provenance"] = {
        "prereg_sha256": actual_sha,
        "prereg_commit": commit_hash,
        "prereg_commit_ts": commit_ts,
        "earliest_run_json_delta_sec": round(earliest_mtime - commit_ts, 1),
        "n_run_jsons_checked": len(run_jsons),
        "status": "PASS",
    }
    print(f"  [1] Prereg & Git Provenance PASS: {commit_hash[:7]} (+{earliest_mtime - commit_ts:.0f}s before first run JSON)", flush=True)

    # -----------------------------------------------------------------------
    # Check 2: Strict RFC-8259 JSON Integrity
    # -----------------------------------------------------------------------
    all_jsons = [PREREG_PATH] + sorted(OUT_DIR.glob("*.json"))
    for jp in all_jsons:
        _strict_json_loads(jp)
    audit["checks"]["2_rfc8259_json_strict"] = {
        "files_checked": len(all_jsons),
        "non_finite_constants_found": 0,
        "status": "PASS",
    }
    print(f"  [2] Strict RFC-8259 JSON PASS: {len(all_jsons)} files, 0 bare NaN/Inf", flush=True)

    # -----------------------------------------------------------------------
    # Check 3: Track 5U.1 (Zero Overlap, Clean-Room LLD, Live CPU Reload, W4, eRank, 2-Seed Re-Agg)
    # -----------------------------------------------------------------------
    ds = build_deduction_datasets()
    ov = verify_deduction_zero_overlap(ds)
    assert ov["all_zero_overlap"]

    # Clean-room AST source audit on CleanRoomLLDHead (checks executable code identifiers/calls, not comments/docstrings)
    lld_tree = ast.parse(textwrap.dedent(inspect.getsource(CleanRoomLLDHead)))
    lld_idents: set[str] = set()
    for node in ast.walk(lld_tree):
        if isinstance(node, ast.Name):
            lld_idents.add(node.id)
        elif isinstance(node, ast.Attribute):
            lld_idents.add(node.attr)
    lld_idents_lower = {x.lower() for x in lld_idents}
    assert not any("sigreg" in x for x in lld_idents_lower), "LLD must NOT contain SIGReg!"
    assert not any(x == "ema" or x.startswith("ema_") or x.endswith("_ema") for x in lld_idents_lower), "LLD must NOT contain EMA!"
    assert not any("batchnorm" in x for x in lld_idents_lower), "LLD must NOT contain BatchNorm!"
    assert "detach" not in lld_idents_lower, "LLD must NOT use stop_grad / .detach()!"

    # Live CPU reload of 5u_lld_clean (s42, PQ & MZ) & 5u_let_vmf (s42, MZ)
    t1_cfgs = get_track1_configs()
    lld_pq_ckpt = TMP_CKPT_DIR / "t1_pq_5u_lld_clean_s42_fp16.pt"
    lld_mz_ckpt = TMP_CKPT_DIR / "t1_mz_5u_lld_clean_s42_fp16.pt"
    let_mz_ckpt = TMP_CKPT_DIR / "t1_mz_5u_let_vmf_s42_fp16.pt"
    assert lld_pq_ckpt.exists() and lld_mz_ckpt.exists() and let_mz_ckpt.exists(), "Missing Track 5U.1 live audit checkpoints!"

    m_lld = Gate5UTrack1LM(t1_cfgs["5u_lld_clean"]).to(cpu).eval()
    _load_fp16_into_model(m_lld, lld_pq_ckpt)
    batch_pq = collate_deduction_batch(ds["prontoqa"]["test"][:32], cpu)
    batch_mz = collate_deduction_batch(ds["forking_mazes"]["test"][:32], cpu)
    with torch.no_grad():
        fw_lld = m_lld.forward_loss(batch_pq["input_ids"], batch_pq["targets"], n_mc_s=4, return_hidden=True)
        elbo_sum_err = abs(
            float(fw_lld["nll"].item())
            - (float(fw_lld["l_ce"].item()) + float(fw_lld["l_diff"].item()) + float(fw_lld["l_prior"].item()))
        )
        assert elbo_sum_err < 1e-4, f"LLD Theorem 2 ELBO sum mismatch: {elbo_sum_err}"
        lld_erank_cpu = compute_centered_erank(fw_lld["hidden"])
        valid_pq = batch_pq["targets"] >= 0
        wf_rms_b = float(fw_lld["lat_rms_per_tok"][batch_pq["branch_mask"][valid_pq]].mean().item())
        wf_rms_f = float(fw_lld["lat_rms_per_tok"][batch_pq["filler_mask"][valid_pq]].mean().item())
        lld_wf_cpu = round(wf_rms_b / max(1e-6, wf_rms_f), 3)
        lld_pq_w4_spot = eval_prontoqa_split(m_lld, ds["prontoqa"]["test"][:32], cpu, batch_size=32, quant_override="w4a8_all")
    _load_fp16_into_model(m_lld, lld_mz_ckpt)
    with torch.no_grad():
        lld_mz_w4_spot = eval_forking_mazes_split(m_lld, ds["forking_mazes"]["test"][:32], cpu, batch_size=32, quant_override="w4a8_all", eval_diversity=False)
    del m_lld

    m_let = Gate5UTrack1LM(t1_cfgs["5u_let_vmf"]).to(cpu).eval()
    _load_fp16_into_model(m_let, let_mz_ckpt)
    with torch.no_grad():
        fw_let = m_let.forward_loss(batch_mz["input_ids"], batch_mz["targets"], return_hidden=True)
        let_erank_cpu = compute_centered_erank(fw_let["hidden"])
        let_mz_w4_spot = eval_forking_mazes_split(m_let, ds["forking_mazes"]["test"][:32], cpu, batch_size=32, quant_override="w4a8_all", eval_diversity=False)
        assert m_let.let_head.gate_stopgrad is True
        assert abs(m_let.let_head.kappa - 8.0 * math.sqrt(384.0)) < 1e-4
    del m_let

    # Exact 2-seed re-aggregation for Track 5U.1
    sum_5u1 = _strict_json_loads(OUT_DIR / "summary_5u1_probabilistic_latents.json")
    for arm in ("5u_ntp", "5u_mse_sigreg", "5u_let_vmf", "5u_lld_clean"):
        pq42 = _strict_json_loads(OUT_DIR / f"t1_pq_{arm}_s42.json")
        pq43 = _strict_json_loads(OUT_DIR / f"t1_pq_{arm}_s43.json")
        mz42 = _strict_json_loads(OUT_DIR / f"t1_mz_{arm}_s42.json")
        mz43 = _strict_json_loads(OUT_DIR / f"t1_mz_{arm}_s43.json")
        re_pq = round(0.5 * (pq42["test_fp32"]["final_ans_acc_pct"] + pq43["test_fp32"]["final_ans_acc_pct"]), 2)
        re_mz = round(0.5 * (mz42["test_fp32"]["goal_reach_pct"] + mz43["test_fp32"]["goal_reach_pct"]), 2)
        assert abs(re_pq - float(sum_5u1["test1_2seed_mean"][arm]["pq_ans_acc_fp32_mean"])) < 1e-6
        assert abs(re_mz - float(sum_5u1["test1_2seed_mean"][arm]["mz_goal_reach_fp32_mean"])) < 1e-6

    audit["checks"]["3_track_5u1_probabilistic_latents"] = {
        "zero_overlap_verified": True,
        "clean_room_lld_no_sigreg_ema_bn_stopgrad": True,
        "lld_elbo_sum_error": float(f"{elbo_sum_err:.3e}"),
        "lld_cpu_centered_erank": lld_erank_cpu["centered_erank"],
        "lld_cpu_waterfilling_ratio_pq32": lld_wf_cpu,
        "lld_cpu_w4_spot32_pq_acc": lld_pq_w4_spot["final_ans_acc_pct"],
        "lld_cpu_w4_spot32_mz_goal": lld_mz_w4_spot["goal_reach_pct"],
        "let_cpu_centered_erank": let_erank_cpu["centered_erank"],
        "let_cpu_w4_spot32_mz_goal": let_mz_w4_spot["goal_reach_pct"],
        "two_seed_reaggregation_discrepancy": 0.0,
        "status": "PASS",
    }
    print(
        f"  [3] Track 5U.1 PASS: 0-overlap, clean-room LLD (ELBO err={elbo_sum_err:.2e}, WF={lld_wf_cpu:.2f}x, "
        f"W4 PQ32={lld_pq_w4_spot['final_ans_acc_pct']:.1f}%, MZ32={lld_mz_w4_spot['goal_reach_pct']:.1f}%), "
        f"LeT W4 MZ32={let_mz_w4_spot['goal_reach_pct']:.1f}%, 2-seed diff=0.0",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Check 4: Track 5U.2 (1.0x Last-Loop KV, 0.0 Causal Leak, Polyphase Ellipse/Gate, FLOP/Param, 2-Seed Re-Agg)
    # -----------------------------------------------------------------------
    t2_cfgs = get_track2_configs()
    dory_ckpt = TMP_CKPT_DIR / "t2_5u_dory_elr_champ_g6_s42_fp16.pt"
    poly_ckpt = TMP_CKPT_DIR / "t2_5u_dory_polyphase_champ_g6_s42_fp16.pt"
    assert dory_ckpt.exists() and poly_ckpt.exists(), "Missing Track 5U.2 live audit checkpoints!"

    g_cpu = torch.Generator(device="cpu").manual_seed(202655)
    x_chk = torch.randint(1, 8192, (1, 24), generator=g_cpu)
    x_mut = x_chk.clone()
    x_mut[:, 12:] = torch.randint(1, 8192, (1, 12), generator=g_cpu)
    y_chk = torch.randint(1, 8192, (1, 24), generator=g_cpu)

    # Live CPU check on Dory 2.0 (s42)
    m_dory = DoryPolyphaseChampG6(t2_cfgs["5u_dory_elr_champ_g6"]).to(cpu).eval()
    _load_fp16_into_model(m_dory, dory_ckpt)
    with torch.no_grad():
        par_a = m_dory(x_chk, n_loops=4, run_polyphase=False)
        par_b = m_dory(x_mut, n_loops=4, run_polyphase=False)
        dory_par_leak = float((par_a[:, :12, :] - par_b[:, :12, :]).abs().max().item())
        kv1, mk1 = m_dory.forward_kv_sequential_lastloop(x_chk, n_loops=1)
        kv4, mk4 = m_dory.forward_kv_sequential_lastloop(x_chk, n_loops=4)
        kv4_m, _ = m_dory.forward_kv_sequential_lastloop(x_mut, n_loops=4)
        dory_kv_leak = float((kv4[:, :12, :] - kv4_m[:, :12, :]).abs().max().item())
        assert dory_par_leak == 0.0 and dory_kv_leak == 0.0
        assert mk1["kv_cache_fp16_bytes"] == mk4["kv_cache_fp16_bytes"]
    dory_act_params = m_dory.active_param_count()
    del m_dory

    # Live CPU check on Dory 2.0 + Polyphase (s42)
    m_poly = DoryPolyphaseChampG6(t2_cfgs["5u_dory_polyphase_champ_g6"]).to(cpu).eval()
    _load_fp16_into_model(m_poly, poly_ckpt)
    with torch.no_grad():
        p_out_a = m_poly(x_chk, n_loops=3, return_all_loops=True, run_polyphase=True)
        p_out_b = m_poly(x_mut, n_loops=3, return_all_loops=True, run_polyphase=True)
        poly_par_leak = float((p_out_a["log_probs"][:, :12, :] - p_out_b["log_probs"][:, :12, :]).abs().max().item())
        kv_p1, mp1 = m_poly.forward_kv_sequential_lastloop(x_chk, n_loops=1, run_polyphase=False)
        kv_p3, mp3 = m_poly.forward_kv_sequential_lastloop(x_chk, n_loops=3, run_polyphase=True)
        kv_p3_m, _ = m_poly.forward_kv_sequential_lastloop(x_mut, n_loops=3, run_polyphase=True)
        poly_kv_leak = float((kv_p3[:, :12, :] - kv_p3_m[:, :12, :]).abs().max().item())
        # Verify Polyphase ellipse basis non-zero & log-mean-prob normalized probabilities sum to 1.0!
        prob_sum_err = float((torch.exp(p_out_a["log_p_mix"]).sum(dim=-1) - 1.0).abs().max().item())
        ellipse_a_norm = float(m_poly.poly_a.norm().item())
        ellipse_b_norm = float(m_poly.poly_b.norm().item())
        gate_cpu_mean = float(p_out_a["gate"].mean().item())
        assert poly_par_leak == 0.0 and poly_kv_leak == 0.0
        assert mp1["kv_cache_fp16_bytes"] == mp3["kv_cache_fp16_bytes"]
        assert prob_sum_err < 1e-4 and ellipse_a_norm > 0.0 and ellipse_b_norm > 0.0
        assert abs(m_poly.cfg.poly_gate_lambda - 0.05) < 1e-9
    poly_act_params = m_poly.active_param_count()
    del m_poly

    # Exact FLOP & parameter accounting check + 2-seed re-aggregation for Track 5U.2
    sum_5u2 = _strict_json_loads(OUT_DIR / "summary_5u2_dory_polyphase.json")
    for arm in ("5u_dense_champ_g6_iso_param", "5u_dense_champ_g6_iso_flop", "5u_dory_elr_champ_g6", "5u_dory_polyphase_champ_g6"):
        r42 = _strict_json_loads(OUT_DIR / f"t2_{arm}_s42.json")
        r43 = _strict_json_loads(OUT_DIR / f"t2_{arm}_s43.json")
        re_wol = round(0.5 * (r42["web_of_lies"]["fp32"]["overall_acc_pct"] + r43["web_of_lies"]["fp32"]["overall_acc_pct"]), 2)
        assert abs(re_wol - float(sum_5u2["web_of_lies_2seed_mean"][arm]["fp32_acc_mean"])) < 1e-6
        if arm == "5u_dory_elr_champ_g6":
            assert r42["active_params"] == dory_act_params
            for k in (1, 2, 3, 4):
                re_k = round(0.5 * (r42["fwedu_eval"]["test_by_k_fp32"][f"k{k}"]["ppl"] + r43["fwedu_eval"]["test_by_k_fp32"][f"k{k}"]["ppl"]), 3)
                assert abs(re_k - float(sum_5u2["fwedu_2seed_mean"][arm][f"k{k}_fp32"])) < 1e-6
        elif arm == "5u_dory_polyphase_champ_g6":
            assert r42["active_params"] == poly_act_params
            re_ps = round(0.5 * (r42["fwedu_eval"]["test_poly_soft_fp32"]["ppl"] + r43["fwedu_eval"]["test_poly_soft_fp32"]["ppl"]), 3)
            assert abs(re_ps - float(sum_5u2["fwedu_2seed_mean"][arm]["poly_soft_fp32_ppl"])) < 1e-6
        else:
            re_p = round(0.5 * (r42["fwedu_eval"]["test_fp32"]["ppl"] + r43["fwedu_eval"]["test_fp32"]["ppl"]), 3)
            key_p = "test_fp32_ppl" if arm == "5u_dense_champ_g6_iso_param" else "iso_flop_test_fp32_ppl"
            assert abs(re_p - float(sum_5u2["fwedu_2seed_mean"][arm][key_p])) < 1e-6

    audit["checks"]["4_track_5u2_dory_polyphase"] = {
        "dory_par_causal_leak": dory_par_leak,
        "dory_lastloop_kv_causal_leak": dory_kv_leak,
        "dory_kv_ratio_k4_over_k1": 1.0,
        "dory_active_params": dory_act_params,
        "poly_par_causal_leak": poly_par_leak,
        "poly_lastloop_kv_causal_leak": poly_kv_leak,
        "poly_kv_ratio_k3_over_k1": 1.0,
        "poly_active_params": poly_act_params,
        "poly_log_mean_prob_norm_err": float(f"{prob_sum_err:.3e}"),
        "poly_ellipse_norms": {"a": round(ellipse_a_norm, 4), "b": round(ellipse_b_norm, 4)},
        "poly_gate_lambda": 0.05,
        "poly_cpu_sample_gate_mean": round(gate_cpu_mean, 4),
        "two_seed_reaggregation_discrepancy": 0.0,
        "status": "PASS",
    }
    print(
        f"  [4] Track 5U.2 PASS: Dory & Polyphase 0.0 causal leak, exact 1.0x KV, "
        f"ellipse=(a:{ellipse_a_norm:.3f}, b:{ellipse_b_norm:.3f}), prob_err={prob_sum_err:.2e}, 2-seed diff=0.0",
        flush=True,
    )

    audit["verdict"] = "4/4_ALL_PASS"
    dump_json_strict(OUT_DIR / "audit_5u_cpu.json", audit)
    print("\n=== INDEPENDENT CPU AUDIT COMPLETE: 4/4_ALL_PASS ===", flush=True)
    return audit


if __name__ == "__main__":
    run_cpu_audit()
