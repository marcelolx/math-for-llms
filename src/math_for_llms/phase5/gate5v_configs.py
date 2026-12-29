"""Phase 5.5 — Gate 5V Configurations & Pre-Registration Builder.

Locks `phase5/gate5v_prereg.json` and `phase5/gate5v_prereg.sha256` strictly BEFORE any
training or evaluation on Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, $0.00 cloud).
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

from math_for_llms.phase3.models_3f import Phase3FConfig
from math_for_llms.phase3.mqar_3f import VOCAB_SIZE as MQAR_VOCAB
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs
from math_for_llms.phase5.gate5v_track1_models import (
    Gate5VLM,
    Gate5VTrack1Config,
    compute_gate5v_accounting,
)
from math_for_llms.phase5.gate5v_track2_tier2 import (
    ATTACH_LAYERS,
    D_GENERIC,
    D_L1,
    D_L2,
    N_L1,
    N_L2_PER_L1,
    N_L2_TOTAL,
    PREFIX_LEN,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase5" / "gate5v_prereg.json"
PREREG_SHA_PATH = ROOT / "phase5" / "gate5v_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase5_gate5v"


def get_track1_5v_configs() -> dict[str, Gate5VTrack1Config]:
    """Exact 28.65M `champ_g6` (`8L, D=512, 8h/2kv, mlp=1536, T=512, 131k×32 Engram`) 3-arm suite."""
    base = replace(get_gate5m_configs()["5m_med_champ_g6"], seq_len=512)
    return {
        "5v_champ_g6_swa": Gate5VTrack1Config(base=base, local_mixer="swa"),
        "5v_champ_g6_swa_hkv": Gate5VTrack1Config(base=base, local_mixer="swa_hkv"),
        "5v_champ_g6_cyfa": Gate5VTrack1Config(
            base=base,
            local_mixer="cyfa",
            cyfa_slots=127,
            cyfa_modes=24,
            cyfa_chunk_size=64,
            cyfa_delta_stopgrad=True,
            cyfa_init_decay=0.015,
        ),
    }


def get_mqar_5v_configs() -> dict[str, Gate5VTrack1Config]:
    """Exact Gate 3F Zoology MQAR (`d=192, 6L, 6h/2kv, mlp=512, global=(2,5)`) 3-arm suite."""
    base_mqar = Phase3FConfig(
        vocab_size=MQAR_VOCAB,
        seq_len=256,
        dim=192,
        layers=6,
        heads=6,
        kv_heads=2,
        head_dim=32,
        mlp_hidden=512,
        arch="hybrid_swa_nope",
        global_layers=(2, 5),
        swa_window=64,
        attn_gate_mode="all",
        use_direct_ag=True,
        use_engram=False,
    )
    return {
        "5v_champ_g6_swa": Gate5VTrack1Config(base=base_mqar, local_mixer="swa"),
        "5v_champ_g6_swa_hkv": Gate5VTrack1Config(base=base_mqar, local_mixer="swa_hkv"),
        "5v_champ_g6_cyfa": Gate5VTrack1Config(
            base=base_mqar,
            local_mixer="cyfa",
            cyfa_slots=127,
            cyfa_modes=24,
            cyfa_chunk_size=64,
            cyfa_delta_stopgrad=True,
            cyfa_init_decay=0.015,
        ),
    }


def build_gate5v_prereg() -> dict[str, Any]:
    t1_cfgs = get_track1_5v_configs()
    t1_acct: dict[str, Any] = {}
    for name, c in t1_cfgs.items():
        m = Gate5VLM(c)
        a = compute_gate5v_accounting(c, seq_lens=(512, 2048, 4096, 8192))
        t1_acct[name] = {
            "local_mixer": c.local_mixer,
            "active_params": int(m.active_param_count()),
            "total_params": int(m.param_count()),
            "backbone_fwd_macs_per_tok_T512": a["backbone_fwd_macs_per_tok_T512"],
            "total_fwd_macs_per_tok_T512": a["total_fwd_macs_per_tok_T512"],
            "kv_state_by_T": a["kv_state_by_T"],
            "cyfa_spec": (
                {
                    "m_slots": c.cyfa_slots,
                    "n_modes": c.cyfa_modes,
                    "chunk_size": c.cyfa_chunk_size,
                    "delta_stopgrad": c.cyfa_delta_stopgrad,
                    "init_decay": c.cyfa_init_decay,
                }
                if c.local_mixer == "cyfa"
                else None
            ),
        }
        del m

    return {
        "gate": "5V",
        "title": (
            "Phase 5.5 Gate 5V: Wave 3 CyFA Recurrent Mixer & HorizonKV 1-Slot Residual Bake-Off + "
            "Complete 3-Tier '20W Brain' Memory Stack (2.5-bpw STE Engram + DeltaStore/Tombstone + "
            "Clean-Room Apple Hierarchical FFN-Memories + Gate 5T.1 Verbatim FWEM Fix)"
        ),
        "branch": "phase5-gate5v",
        "base_commit": "71d04c4",
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, 14-core CPU, $0.00 cloud)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "min_free_disk_gib": 85,
            "max_committed_results_mb": 5.0,
            "clean_room_hydrastream_2p5bpw": True,
            "clean_room_apple_hierarchical_ffn": True,
            "teutonic_iso_token_iso_flop_iso_wallclock_and_w4": True,
            "fwem_zero_shortcuts": True,
        },
        "track_5v1_accounting": t1_acct,
        "track_5v1_protocol": {
            "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, streaming=True, 0 doc & 0 7-gram & 0 prose-eval/val overlap)",
            "train_tokens": 20480000,
            "val_tokens": 524288,
            "test_tokens": 524288,
            "seq_len": 512,
            "steps": 1250,
            "effective_batch_size": 32,
            "seeds": [42, 43],
            "arms": ["5v_champ_g6_swa", "5v_champ_g6_swa_hkv", "5v_champ_g6_cyfa"],
            "optimizer": "HybridMuon(lr_muon=0.02, lr_adamw=2.5e-3, wd=0.05) + SparseAdam(engram_lr=3e-3, wd=0.0)",
            "evals": [
                "fwedu_val_test_fp32_and_w4_all_ptq",
                "iso_token_iso_flop_iso_wallclock_curves",
                "length_extrapolation_T512_T1024_T2048_with_pos1536_2048_tail",
                "unseen_and_rare_2gram_ood_nll_slice",
                "zero_shortcut_mqar_q4_16_ID256_OOD512_OOD1024_2seeds",
                "real_cpu_b1_and_mps_b1_b16_decode_latency_T512_T2048_T4096_T8192",
            ],
            "hypotheses": {
                "H5V.1a": (
                    "5v_champ_g6_cyfa beats 5v_champ_g6_swa on FineWeb-Edu W4-all test PPL (>= 1.0%) "
                    "OR 4x T=2048 tail PPL (>= 3.0%) OR 4x OOD MQAR (>= +5 pp) WITHOUT widening "
                    "W4-all gap by > +0.5 PPL or slowing CPU B=1 @8K by > 1.25x"
                ),
                "H5V.1b": (
                    "5v_champ_g6_swa_hkv improves 4x T=2048 tail PPL (>= 0.5%) OR W4-all test PPL "
                    "at ~0 extra params and <= 5% CPU B=1 latency overhead"
                ),
            },
        },
        "track_5v2_protocol": {
            "step_2_1_tier1_engram": {
                "backbone": "Frozen 28.65M 5v_champ_g6_swa (2 seeds: 42, 43)",
                "clean_room_log2bit_bpw_max": 2.50,
                "clean_room_ternary_bpw_max": 2.25,
                "ste_polish_steps": 200,
                "precisions_compared": [
                    "fp16_16bpw (64.00 MiB)",
                    "int4_4p5bpw (18.00 MiB)",
                    "log2bit_2p5bpw_ptq (10.00 MiB)",
                    "log2bit_2p5bpw_ste200 (10.00 MiB)",
                    "ternary_2p25bpw_ptq (9.00 MiB)",
                    "ternary_2p25bpw_ste200 (9.00 MiB)",
                    "unif_int2_2p5bpw_ptq (10.00 MiB)",
                ],
                "deltastore_tombstone_suite": {
                    "n_facts": 1000,
                    "insert": 200,
                    "update": 100,
                    "delete_tombstone": 100,
                    "untouched": 600,
                    "targets": {"stale_leak_pct": 0.0, "untouched_drift": 0.0, "cpu_lookup_us_lt": 20.0},
                },
            },
            "step_2_2_tier2_hierarchical_ffn": {
                "paper_clean_room": "Apple Pretraining with Hierarchical Memories (arXiv:2510.02375v3, 100% clean-room)",
                "tree": {"l1": N_L1, "l2_per_l1": N_L2_PER_L1, "l2_total": N_L2_TOTAL, "fit_strictly_on": "fwedu_train"},
                "routing": f"Once per document/session strictly from causal prefix [0:{PREFIX_LEN}]; memory masked OFF for t < {PREFIX_LEN} -> 0.0 causal leak",
                "attach_layers": list(ATTACH_LAYERS),
                "widths": {"d_l1": D_L1, "d_l2": D_L2, "d_generic_ctrl": D_GENERIC},
                "active_mem_params_per_session": 2 * 512 * (D_L1 + D_L2) * len(ATTACH_LAYERS),
                "arms": ["5v_tier2_base", "5v_tier2_generic_ctrl", "5v_tier2_hier_posthoc", "5v_tier2_hier_cotrain"],
                "seeds": [42, 43],
                "posthoc_steps": 1000,
                "cotrain_steps": 500,
                "hypothesis_H5V.2a": (
                    "5v_tier2_hier_posthoc (or cotrain) beats BOTH 5v_tier2_base AND iso-active-param "
                    "5v_tier2_generic_ctrl on fwedu_test FP32 & W4-all PPL (>= 2.0% over generic ctrl) "
                    "at 0.0 causal leak and < 15% active param overhead"
                ),
            },
            "step_2_3_tier3_fwem_verbfix": {
                "backbone": "Frozen 28.65M FineWeb-Edu 5v_champ_g6_swa (s42)",
                "seeds": [42, 43],
                "max_steps": 1500,
                "val_every": 100,
                "fixes": [
                    "w_verb_key and w_verb_write read dropout-free enc_norm(z) (z_clean); adapter_dropout=0.15 only on Gist path",
                    "best_val_step selected on disjoint DiverseProseDataset5T('val') via 0.7 * val_id4_gist_em + 0.3 * val_id4_verb_em",
                ],
                "eval_split": "Exact untouched Gate 5P/5R/5S/5T OpenDomainProseDataset('eval')",
                "hypothesis_H5V.2b": (
                    "Simultaneously achieves >= 60.0% ID4 & >= 50.0% OOD8 Gist EM AND "
                    ">= 94.0% ID4 & >= 88.0% OOD8 Verbatim EM with 0.00e+00 LM diff, < 1e-5 WY parity, and 0 shortcuts"
                ),
            },
        },
    }


def lock_gate5v_prereg() -> dict[str, Any]:
    prereg = build_gate5v_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  phase5/gate5v_prereg.json\n", encoding="utf-8")
    print(f"[Locked Gate 5V Pre-Reg] {PREREG_PATH} | SHA-256={sha}", flush=True)
    return {"prereg_path": str(PREREG_PATH), "sha256": sha}


if __name__ == "__main__":
    lock_gate5v_prereg()
