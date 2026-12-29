"""Phase 5.5 — Gate 5U Configurations, Pre-Registration Builder & Pre-Flight Verification.

Covers BOTH Wave 3 tracks on Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, $0.00 cloud):
  - Track 5U.1: Probabilistic Latent Objectives (`LeT` vMF MixtureHead vs Clean-Room `LLD`
    Theorem 2 ELBO vs Gate 3E `MSE + SIGReg` control vs `NTP`) on `~12.8M`-tier `champ_g6`:
      * Test 1: Leak-free Branching Deduction Suite (`5-Hop ProntoQA` + `Forking Mazes`,
        800 held-out test instances each, 2 seeds `42, 43`, centered `_batch_center_tokens()` eRank,
        LLD Shannon reverse waterfilling ratio, `W4-all` PTQ).
      * Test 2: `WikiText-103` `12.8M` LM check (`s42`, `1,500` steps: `5u_ntp_wt` vs
        `5u_let_vmf_wt` `K=1024 & K=4096` vs `5u_lld_wt` `s_min=0.05`).
  - Track 5U.2: Next-Gen Looped Reasoning Core (`NVIDIA Dory 2.0 / ELR` + `Polyphase`) on
    `28.6M` `champ_g6` (`FineWeb-Edu` `sample-10BT` `20.48M` tokens, `T=512`, 2 seeds `42, 43`,
    reporting BOTH iso-token AND iso-FLOP / iso-wallclock curves per `Teutonic` `#76`):
      * 4 arms: `5u_dense_champ_g6_iso_param` (`8L`, `28.65M`), `5u_dense_champ_g6_iso_flop`
        (`12L`, `40.74M`, exact iso-FLOP step match + iso-token logged!), `5u_dory_elr_champ_g6`
        (`4L` shared `champ_g6` × `R_max=4`, `~17.1M` active unique params = `~0.60x`, ALL 6 Dory 2.0
        components + dedicated `5u_dory_nodistill_ctrl` ablation!), `5u_dory_polyphase_champ_g6`
        (`Dory 2.0` + `Polyphase` `K=4` 2-vector ellipse + `log-mean-prob` + `λ=0.05` sparsity gate).
      * Evaluations: `FineWeb-Edu` val/test FP32 & `W4-all` across `k=1..4`, multi-step `Web of Lies`
        (`L=6..12`), zero-shortcut `MQAR Q=4/16` (`ID` & `2x OOD`), and real M4 Pro MPS & CPU `B=1`
        `ms/tok` & active FLOPs/tok!
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from math_for_llms.phase3.models_3f import (
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs
from math_for_llms.phase5.gate5u_tasks import (
    DEDUCE_VOCAB,
    build_deduction_datasets,
    compute_centered_erank,
    verify_deduction_zero_overlap,
)
from math_for_llms.phase5.gate5u_track1_models import Gate5UTrack1Config, Gate5UTrack1LM
from math_for_llms.phase5.gate5u_track2_models import (
    DoryPolyphaseChampG6,
    DoryPolyphaseConfig,
    compute_dory_flops_per_tok,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5u_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5u_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5u"


# ---------------------------------------------------------------------------
# Exact Track 5U.1 Configurations (~12.8M-tier champ_g6)
# ---------------------------------------------------------------------------

def get_track1_deduce_backbone() -> Phase3FConfig:
    """~12.8M-tier `champ_g6` (`8L, D=384, mlp=1024, V=256`, `12.82M` active) for Branching Deduction."""
    return Phase3FConfig(
        vocab_size=DEDUCE_VOCAB,
        seq_len=160,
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
        use_engram=False,
    )


def get_track1_wt103_backbone() -> Phase3FConfig:
    """Exact Gate 5M `12.82M` active `champ_g6` (`6L, D=384, mlp=1024, V=8192, T=256, Engram`)."""
    m5 = get_gate5m_configs()["5m_small_champ"]
    return replace(m5, attn_gate_mode="all")


def get_track1_configs() -> dict[str, Gate5UTrack1Config]:
    bb_ded = get_track1_deduce_backbone()
    bb_wt = get_track1_wt103_backbone()
    return {
        # Test 1: Branching Deduction Suite (ProntoQA 5-Hop + Forking Mazes)
        "5u_ntp": Gate5UTrack1Config(arm="5u_ntp", backbone=bb_ded),
        "5u_mse_sigreg": Gate5UTrack1Config(arm="5u_mse_sigreg", backbone=bb_ded, sigreg_weight=0.1),
        "5u_let_vmf": Gate5UTrack1Config(
            arm="5u_let_vmf", backbone=bb_ded, let_num_codes=1024, let_gate_stopgrad=True
        ),
        "5u_lld_clean": Gate5UTrack1Config(
            arm="5u_lld_clean",
            backbone=bb_ded,
            lld_latent_dim=16,
            lld_s_min=0.05,
            lld_s_max=64.0,
            lld_denoiser_hidden=384,
            lld_denoiser_blocks=2,
            lld_sample_steps=20,
        ),
        # Test 2: WikiText-103 12.8M LM Check (s42, 1,500 steps)
        "5u_ntp_wt": Gate5UTrack1Config(arm="5u_ntp", backbone=bb_wt),
        "5u_let_vmf_wt_k1024": Gate5UTrack1Config(
            arm="5u_let_vmf", backbone=bb_wt, let_num_codes=1024, let_gate_stopgrad=True
        ),
        "5u_let_vmf_wt_k4096": Gate5UTrack1Config(
            arm="5u_let_vmf", backbone=bb_wt, let_num_codes=4096, let_gate_stopgrad=True
        ),
        "5u_lld_wt": Gate5UTrack1Config(
            arm="5u_lld_clean",
            backbone=bb_wt,
            lld_latent_dim=32,
            lld_s_min=0.05,
            lld_s_max=64.0,
            lld_denoiser_hidden=384,
            lld_denoiser_blocks=2,
            lld_sample_steps=20,
        ),
    }


# ---------------------------------------------------------------------------
# Exact Track 5U.2 Configurations (28.6M champ_g6 + Dory 2.0 + Polyphase)
# ---------------------------------------------------------------------------

def get_track2_configs() -> dict[str, Any]:
    c8 = replace(get_gate5m_configs()["5m_med_champ_g6"], seq_len=512)
    c12 = replace(c8, layers=12, global_layers=(2, 5, 8, 11))
    c4_core = replace(c8, layers=4, global_layers=(2,), engram_layers=(1, 2))

    dory_cfg = DoryPolyphaseConfig(
        base=c4_core,
        r_max=4,
        cond_dim=64,
        use_adaptive_delta=True,
        use_depth_distill=True,
        depth_distill_weight=0.5,
        override_k1_prob=0.12,
        delayed_mixed_frac=0.25,
        use_polyphase=False,
    )
    dory_nodistill_cfg = replace(
        dory_cfg,
        use_depth_distill=False,
        depth_distill_weight=0.0,
        override_k1_prob=0.0,
        delayed_mixed_frac=0.0,
    )
    poly_cfg = DoryPolyphaseConfig(
        base=c4_core,
        r_max=4,
        cond_dim=64,
        use_adaptive_delta=True,
        use_depth_distill=True,
        depth_distill_weight=0.5,
        override_k1_prob=0.12,
        delayed_mixed_frac=0.25,
        use_polyphase=True,
        poly_k=4,
        poly_seq_r_max=3,
        poly_gate_lambda=0.05,
        poly_ellipse_init_std=0.05,
    )
    return {
        "5u_dense_champ_g6_iso_param": c8,
        "5u_dense_champ_g6_iso_flop": c12,
        "5u_dory_elr_champ_g6": dory_cfg,
        "5u_dory_nodistill_ctrl": dory_nodistill_cfg,
        "5u_dory_polyphase_champ_g6": poly_cfg,
    }


def compute_track2_iso_flop_steps(base_steps: int = 1250) -> dict[str, Any]:
    """Compute exact training FLOPs/tok for Dory 2.0 & exact iso-FLOP step count for 12L dense."""
    cfgs = get_track2_configs()
    a8 = compute_exact_accounting_3f(cfgs["5u_dense_champ_g6_iso_param"], eval_seq_lens=(512,))
    a12 = compute_exact_accounting_3f(cfgs["5u_dense_champ_g6_iso_flop"], eval_seq_lens=(512,))
    dory_c: DoryPolyphaseConfig = cfgs["5u_dory_elr_champ_g6"]
    poly_c: DoryPolyphaseConfig = cfgs["5u_dory_polyphase_champ_g6"]

    # Expected training MACs/tok of Dory 2.0 (25% warmup: 88% k=4 + 12% k=1; 75% mixed: 12% k1, 18% k2, 20% k3, 50% k4)
    f_d = {k: compute_dory_flops_per_tok(dory_c, n_loops=k, seq_len=512)["total_fwd_macs_per_tok"] for k in (1, 2, 3, 4)}
    dory_avg_train_macs = 0.25 * (0.88 * f_d[4] + 0.12 * f_d[1]) + 0.75 * (
        0.12 * f_d[1] + 0.18 * f_d[2] + 0.20 * f_d[3] + 0.50 * f_d[4]
    )
    # Exact iso-FLOP step count for 12L dense matching Dory 2.0's total training FLOPs at base_steps=1250
    steps_12l_iso_flop = int(round(base_steps * dory_avg_train_macs / float(a12["total_train_fwd_macs"])))

    # Polyphase inference MACs at 25% gate open rate (example) and full 100% training
    f_p_base = compute_dory_flops_per_tok(poly_c, n_loops=3, seq_len=512, poly_open_frac=0.0)["total_fwd_macs_per_tok"]
    f_p_g25 = compute_dory_flops_per_tok(poly_c, n_loops=3, seq_len=512, poly_open_frac=0.25)["total_fwd_macs_per_tok"]
    f_p_full = compute_dory_flops_per_tok(poly_c, n_loops=3, seq_len=512, poly_open_frac=1.0)["total_fwd_macs_per_tok"]

    return {
        "base_steps_iso_token": base_steps,
        "tokens_iso_token": base_steps * 32 * 512,
        "8L_fwd_macs_per_tok": round(float(a8["total_train_fwd_macs"]), 1),
        "12L_fwd_macs_per_tok": round(float(a12["total_train_fwd_macs"]), 1),
        "dory_fwd_macs_by_k": {f"k{k}": round(v, 1) for k, v in f_d.items()},
        "dory_avg_train_fwd_macs_per_tok": round(dory_avg_train_macs, 1),
        "steps_12l_exact_iso_flop_vs_dory": steps_12l_iso_flop,
        "tokens_12l_iso_flop": steps_12l_iso_flop * 32 * 512,
        "polyphase_r3_fwd_macs_g0": round(f_p_base, 1),
        "polyphase_r3_fwd_macs_g25": round(f_p_g25, 1),
        "polyphase_r3_fwd_macs_g100": round(f_p_full, 1),
    }


def build_gate5u_prereg() -> dict[str, Any]:
    t1_cfgs = get_track1_configs()
    t2_cfgs = get_track2_configs()
    iso_info = compute_track2_iso_flop_steps(base_steps=1250)

    t1_acct = {}
    for name, c in t1_cfgs.items():
        m = Gate5UTrack1LM(c)
        t1_acct[name] = {
            "arm": c.arm,
            "dim": c.backbone.dim,
            "layers": c.backbone.layers,
            "vocab_size": c.backbone.vocab_size,
            "seq_len": c.backbone.seq_len,
            "active_params": m.active_param_count(),
            "let_num_codes": c.let_num_codes if c.arm == "5u_let_vmf" else None,
            "lld_s_min": c.lld_s_min if c.arm == "5u_lld_clean" else None,
            "lld_latent_dim": c.lld_latent_dim if c.arm == "5u_lld_clean" else None,
        }
        del m

    t2_acct = {}
    for name, c in t2_cfgs.items():
        if isinstance(c, Phase3FConfig):
            m = Phase3FLM(c)
            a = compute_exact_accounting_3f(c, eval_seq_lens=(512, 1024, 4096))
            d = compute_deployed_bytes_3f(m, a)
            t2_acct[name] = {
                "type": "dense_champ_g6",
                "layers": c.layers,
                "active_params": int(m.active_param_count()),
                "total_params": int(m.param_count()),
                "deployed_w4_ram4_mib": round(float(d["total_w4_ram4_mib"]), 3),
                "fwd_macs_per_tok_T512": round(float(a["total_train_fwd_macs"]), 1),
            }
            del m
        else:
            m = DoryPolyphaseChampG6(c)
            f4 = compute_dory_flops_per_tok(c, n_loops=c.r_max, seq_len=512)
            f1 = compute_dory_flops_per_tok(c, n_loops=1, seq_len=512)
            t2_acct[name] = {
                "type": "dory_polyphase" if c.use_polyphase else "dory_elr",
                "unique_core_layers": c.base.layers,
                "r_max": c.r_max,
                "active_params": int(m.active_param_count()),
                "total_params": int(m.param_count()),
                "active_param_ratio_vs_8L": round(m.active_param_count() / 28655170.0, 4),
                "fwd_macs_per_tok_k1": round(f1["total_fwd_macs_per_tok"], 1),
                "fwd_macs_per_tok_k4": round(f4["total_fwd_macs_per_tok"], 1),
                "use_polyphase": c.use_polyphase,
                "poly_k": c.poly_k if c.use_polyphase else 0,
                "poly_gate_lambda": c.poly_gate_lambda if c.use_polyphase else 0.0,
            }
            del m

    return {
        "gate": "5U",
        "title": (
            "Phase 5.5 Gate 5U: Wave 3 Probabilistic Latents (LeT vMF vs Clean-Room LLD Theorem 2 ELBO) "
            "& Next-Gen Looped Reasoning Core (Clean-Room NVIDIA Dory 2.0 / ELR + Polyphase) on champ_g6"
        ),
        "branch": "phase5-gate5u",
        "base_commit": "3a0825d",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, 14-core CPU, $0.00 cloud)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "min_free_disk_gib": 85,
            "max_committed_results_mb": 5.0,
            "clean_room_lld_no_external_repo": True,
            "clean_room_dory_no_external_repo": True,
            "teutonic_iso_token_and_iso_flop_and_w4": True,
            "latentlab_batch_center_tokens_erank": True,
        },
        "track1_accounting": t1_acct,
        "track2_accounting": t2_acct,
        "track2_iso_flop_plan": iso_info,
        "track_5u1": {
            "test_1_branching_deduction": {
                "datasets": {
                    "prontoqa_5hop": "Online leak-free train stream / 400 val / 800 held-out test chains; cryptographic SHA-256 70/15/15 disjoint directed edges (0% edge & chain overlap, 100% atomic entity coverage); mirror distractor chain -> 50.0% trivial baseline",
                    "forking_mazes": "Online leak-free train stream / 400 val / 800 held-out test 6-hop diamond-fork mazes (4 deterministic hops + 2 binary forks = 4 valid paths + 4 isolated distractor edges); SHA-256 70/15/15 0% directed edge overlap",
                },
                "arms": ["5u_ntp", "5u_mse_sigreg", "5u_let_vmf", "5u_lld_clean"],
                "seeds": [42, 43],
                "steps_per_task_run": 1500,
                "batch_size": 48,
                "optimizer": "HybridMuon(lr_muon=0.02, lr_adamw=2e-3, wd=0.02, trapezoid LR)",
                "metrics": [
                    "prontoqa_final_ans_acc_fp32_and_w4",
                    "prontoqa_full_chain_valid_fp32_and_w4",
                    "forking_mazes_goal_reach_fp32_and_w4",
                    "forking_mazes_valid_edge_rate_fp32_and_w4",
                    "forking_mazes_mode_coverage_4samples",
                    "centered_batch_center_tokens_erank_and_raw_erank",
                    "lld_shannon_reverse_waterfilling_rms_branch_over_filler",
                ],
            },
            "test_2_wikitext103_lm": {
                "arms": ["5u_ntp_wt", "5u_let_vmf_wt_k1024", "5u_let_vmf_wt_k4096", "5u_lld_wt"],
                "seed": 42,
                "steps": 1500,
                "batch_size": 32,
                "seq_len": 256,
                "metrics": ["val_test_nll_ppl_fp32", "test_w4_all_ppl", "centered_erank", "lld_elbo_breakdown"],
            },
        },
        "track_5u2": {
            "pretraining_fineweb_edu": {
                "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, streaming=True)",
                "train_tokens_iso_token": 20480000,
                "val_tokens": 524288,
                "test_tokens": 524288,
                "seq_len": 512,
                "effective_batch_size": 32,
                "seeds": [42, 43],
                "arms": [
                    "5u_dense_champ_g6_iso_param",
                    "5u_dense_champ_g6_iso_flop",
                    "5u_dory_elr_champ_g6",
                    "5u_dory_polyphase_champ_g6",
                ],
                "ablation_control": "5u_dory_nodistill_ctrl (s42, no depth-distillation, no 12% k=1 override)",
                "evals": [
                    "fwedu_val_test_fp32_and_w4_all_across_k1_k2_k3_k4",
                    "iso_token_iso_flop_iso_wallclock_curves",
                    "polyphase_gate_open_pct_fwedu_vs_web_of_lies",
                    "web_of_lies_L6_to_L12_accuracy_and_w4",
                    "mqar_q4_16_ID_and_2x_OOD_with_key_deranged_control",
                    "real_m4pro_mps_and_cpu_b1_ms_per_tok_and_flops",
                ],
            },
        },
        "hypotheses": [
            {
                "id": "H5U.1a",
                "track": "5U.1",
                "desc": (
                    "Clean-room 5u_lld_clean (Theorem 2 parameter-free ELBO: L_CE + L_diff + L_prior(s_min=0.05), "
                    "ZERO SIGReg/EMA/stop_grad/beta-KL) breaks Gate 3E's 50.0% wall on 5-hop ProntoQA (>= 90% test acc) "
                    "AND beats 5u_mse_sigreg by >= +30 pp on Forking Mazes, with measurable Shannon reverse waterfilling "
                    "(rms_branch / rms_filler >= 2.0x)."
                ),
            },
            {
                "id": "H5U.1b",
                "track": "5U.1",
                "desc": (
                    "Clean-room 5u_let_vmf (vMF MixtureHead, kappa=8*sqrt(D), gate_stopgrad=True, unit-RMS embed_output_norm) "
                    "beats 5u_mse_sigreg decisively on Forking Mazes (>= +25 pp) AND achieves competitive WikiText-103 LM NLL "
                    "(within <= 3% of NTP or beating NTP) with healthy centered eRank."
                ),
            },
            {
                "id": "H5U.2a",
                "track": "5U.2",
                "desc": (
                    "5u_dory_elr_champ_g6 shows strictly monotonic k=1 -> k=4 improvement on FineWeb-Edu test PPL "
                    "(k=4 beats k=1 by >= 4% AND k=1 beats no-distill/no-override control) with exact 1.0x last-loop KV cache "
                    "and <= 3% W4-all degradation."
                ),
            },
            {
                "id": "H5U.2b",
                "track": "5U.2",
                "desc": (
                    "5u_dory_polyphase_champ_g6 beats 5u_dory_elr_champ_g6 on FineWeb-Edu test PPL (>= 1.5%) AND "
                    "Web of Lies accuracy (>= +10 pp), while the lambda=0.05 per-token gate opens sparsely "
                    "(< 35% of general prose tokens, lighting up selectively on harder/reasoning tokens)."
                ),
            },
            {
                "id": "H5U.2c",
                "track": "5U.2",
                "desc": (
                    "Honest iso-param (8L) AND iso-FLOP (12L) comparison of 5u_dory_polyphase_champ_g6 on FineWeb-Edu "
                    "test PPL, W4-all, Web of Lies, MQAR, and B=1 latency — promote ONLY if beating iso-param decisively "
                    "AND competitive/winning on reasoning or Pareto size-vs-quality."
                ),
            },
        ],
    }


def run_preflight_verification() -> dict[str, Any]:
    """Verify every Gate 5U mathematical & systems invariant BEFORE training."""
    print("=== Phase 5.5 Gate 5U Pre-Flight Verification ===", flush=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    report: dict[str, Any] = {"device": str(dev), "checks": {}}

    # 1. Deduction datasets zero-overlap verification
    ds_small = build_deduction_datasets(
        n_train_pq=300, n_val_pq=100, n_test_pq=200, n_train_mz=300, n_val_mz=100, n_test_mz=200
    )
    ov = verify_deduction_zero_overlap(ds_small)
    assert ov["all_zero_overlap"]
    report["checks"]["1_deduction_zero_overlap"] = ov
    print("  [1] Deduction datasets zero-overlap PASS (0 entity / 0 edge / 0 chain overlap)", flush=True)

    # 2. LatentLab (#69) _batch_center_tokens eRank guardrail test
    g = torch.Generator(device="cpu").manual_seed(2026)
    pos_only = torch.randn(1, 32, 64, generator=g).expand(16, 32, 64).clone()
    er_pos = compute_centered_erank(pos_only)
    assert er_pos["centered_erank"] == 0.0 and er_pos["raw_erank"] > 10.0, f"LatentLab check failed: {er_pos}"
    report["checks"]["2_latentlab_batch_center_guardrail"] = er_pos
    print(
        f"  [2] LatentLab guardrail PASS: pure positional embeddings -> raw_eRank={er_pos['raw_erank']:.2f}, "
        f"centered_eRank={er_pos['centered_erank']:.2f}",
        flush=True,
    )

    # 3. Track 5U.1 all 4 arms forward/backward + LLD exact s_min=0 prior check + LeT factorized exactness
    t1_cfgs = get_track1_configs()
    x_d = torch.randint(1, DEDUCE_VOCAB, (4, 32), device=dev)
    y_d = torch.randint(1, DEDUCE_VOCAB, (4, 32), device=dev)
    t1_chk = {}
    for arm_name in ("5u_ntp", "5u_mse_sigreg", "5u_let_vmf", "5u_lld_clean"):
        m = Gate5UTrack1LM(t1_cfgs[arm_name]).to(dev)
        m.init_weights(42)
        out = m.forward_loss(x_d, y_d, return_hidden=True)
        out["loss"].backward()
        assert torch.isfinite(out["loss"]).item(), f"Non-finite loss in {arm_name}"
        # Verify W4-all PTQ eval executes cleanly
        with torch.no_grad():
            out_w4 = m.forward_loss(x_d, y_d, quant_override="w4a8_all")
            assert torch.isfinite(out_w4["loss"]).item()
        t1_chk[arm_name] = {
            "active_params": m.active_param_count(),
            "init_loss": round(float(out["loss"].item()), 4),
            "init_w4_loss": round(float(out_w4["loss"].item()), 4),
        }
        if arm_name == "5u_let_vmf":
            # Verify exact O(N*K + K*V) factorized native mixture readout matches brute-force 3D logsumexp!
            with torch.no_grad():
                mu = m.let_head.unit_codes()
                emb_u = torch.nn.functional.rms_norm(m.backbone.tok_emb.weight, (m.backbone.cfg.dim,))
                h_t = torch.randn(2, 4, m.backbone.cfg.dim, device=dev)
                lq = m.let_head.router_log_probs(h_t, mu)
                lp_fast = m.let_head.native_mixture_log_probs(lq, mu, emb_u)
                e_bar = torch.nn.functional.normalize(emb_u.float(), dim=-1)
                kr = torch.clamp(m.let_head.readout_log_kappa.float().exp(), min=1.0, max=m.let_head.kappa)
                M = kr * (mu @ e_bar.T)  # (K, V)
                lp_brute = torch.log_softmax(
                    torch.logsumexp(lq.unsqueeze(-1) + M.view(1, 1, mu.shape[0], -1), dim=2)
                    + m.let_head.vocab_bias.float().view(1, 1, -1),
                    dim=-1,
                )
                fac_diff = float((lp_fast - lp_brute).abs().max().item())
                assert fac_diff < 1e-4, f"LeT factorized mismatch: {fac_diff}"
                t1_chk[arm_name]["factorized_vs_brute_max_diff"] = float(f"{fac_diff:.3e}")
                t1_chk[arm_name]["kappa"] = round(m.let_head.kappa, 3)
        if arm_name == "5u_lld_clean":
            # Verify LLD has ZERO stop_grad/EMA/SIGReg/BN & exact prior formula
            assert not any(isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)) for mod in m.modules())
            assert not hasattr(m, "ema") and not hasattr(m, "teacher")
            t1_chk[arm_name]["prior_const_nats"] = round(m.lld_head.prior_const_nats, 5)
            t1_chk[arm_name]["s_min"] = m.lld_head.s_min
            t1_chk[arm_name]["s_max"] = m.lld_head.s_max
        del m
    if dev.type == "mps":
        torch.mps.empty_cache()
    report["checks"]["3_track1_models_forward_backward_w4"] = t1_chk
    print(f"  [3] Track 5U.1 all 4 arms PASS (incl. LeT factorized exactness & LLD zero-BN/EMA)", flush=True)

    # 4. Track 5U.2 Dory 2.0 & Polyphase causality leak == 0.0, exact 1.0x KV parity, backward pass
    t2_cfgs = get_track2_configs()
    x_2 = torch.randint(1, 8192, (2, 32), device=dev)
    y_2 = torch.randint(1, 8192, (2, 32), device=dev)
    t2_chk = {}
    for arm_name in ("5u_dory_elr_champ_g6", "5u_dory_polyphase_champ_g6"):
        m = DoryPolyphaseChampG6(t2_cfgs[arm_name]).to(dev)
        m.init_weights(42)
        # Perturb zero-init params so causality & KV checks are non-trivial!
        with torch.no_grad():
            for n, p in m.named_parameters():
                if any(k in n for k in ("cond_to_ag", "direct_ag", "out_scale", "conv_weight", "delta_gate.weight")):
                    p.normal_(0.0, 0.05)

        tr = m.forward_train_step(
            x_2, y_2,
            n_loops=3 if m.cfg.use_polyphase else 4,
            is_k1_override=False,
            run_polyphase=m.cfg.use_polyphase,
        )
        tr["loss"].backward()
        assert torch.isfinite(tr["loss"]).item()
        m.zero_grad(set_to_none=True)
        m.eval()

        with torch.no_grad():
            # Parallel causality check (0.00 leak at split=16)
            y_a = m(x_2, n_loops=3 if m.cfg.use_polyphase else 4, run_polyphase=m.cfg.use_polyphase)
            x_mut = x_2.clone()
            x_mut[:, 16:] = torch.randint(1, 8192, (2, 16), device=dev)
            y_b = m(x_mut, n_loops=3 if m.cfg.use_polyphase else 4, run_polyphase=m.cfg.use_polyphase)
            par_leak = float((y_a[:, :16, :] - y_b[:, :16, :]).abs().max().item())

            # Exact 1.0x Last-Loop KV cache check: k=1 KV bytes == k=4 KV bytes AND 0.00 causal leak!
            lg_k1, meta_k1 = m.forward_kv_sequential_lastloop(x_2[:1, :24], n_loops=1)
            lg_k4, meta_k4 = m.forward_kv_sequential_lastloop(x_2[:1, :24], n_loops=4)
            lg_k4_m, _ = m.forward_kv_sequential_lastloop(x_mut[:1, :24], n_loops=4)
            kv_leak = float((lg_k4[:, :16, :] - lg_k4_m[:, :16, :]).abs().max().item())
            # Exact k=1 streaming vs parallel parity (< 3e-5)!
            par_k1 = m(x_2[:1, :24], n_loops=1, run_polyphase=False)
            k1_stream_diff = float((par_k1.float() - lg_k1.float()).abs().max().item())

            assert par_leak == 0.0 and kv_leak == 0.0, f"Causality leak in {arm_name}: par={par_leak}, kv={kv_leak}"
            assert meta_k1["kv_cache_fp16_bytes"] == meta_k4["kv_cache_fp16_bytes"], "Last-loop KV not 1.0x!"
            assert k1_stream_diff < 3e-5, f"k=1 streaming mismatch: {k1_stream_diff}"

        t2_chk[arm_name] = {
            "active_params": m.active_param_count(),
            "par_causal_leak": par_leak,
            "kv_lastloop_causal_leak": kv_leak,
            "kv_bytes_k1": meta_k1["kv_cache_fp16_bytes"],
            "kv_bytes_k4": meta_k4["kv_cache_fp16_bytes"],
            "kv_ratio_k4_over_k1": round(meta_k4["kv_cache_fp16_bytes"] / meta_k1["kv_cache_fp16_bytes"], 4),
            "k1_stream_vs_parallel_max_diff": float(f"{k1_stream_diff:.3e}"),
        }
        del m
    if dev.type == "mps":
        torch.mps.empty_cache()
    report["checks"]["4_track2_dory_polyphase_invariants"] = t2_chk
    print("  [4] Track 5U.2 Dory 2.0 & Polyphase PASS (0.0 leak, exact 1.000x KV k=1==k=4, <3e-5 k=1 parity)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_strict(OUT_DIR / "gate5u_preflight.json", report)
    print(f"=== ALL Gate 5U Pre-Flight Checks PASSED -> {OUT_DIR / 'gate5u_preflight.json'} ===", flush=True)
    return report


def write_and_lock_prereg() -> tuple[dict[str, Any], str]:
    prereg = build_gate5u_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  gate5u_prereg.json\n", encoding="utf-8")
    return prereg, sha


if __name__ == "__main__":
    prereg, sha = write_and_lock_prereg()
    print(f"Locked {PREREG_PATH} (SHA-256: {sha})", flush=True)
    run_preflight_verification()
