"""Phase 5 — Gate 5S Track 5S.2 Step 2.3: Zero-Shortcut Open-Domain Multi-Token Prose
`K=4` Span-Write `Forget-Sparse FWEM` on Frozen `FineWeb-Edu` `28.6M` `champ_g6` (`2` Seeds `42, 43`).

Attaches the EXACT Gate `5R.2` `MultiSlotSpanFWEM5R(k_slots=4)` (`0.3779 MiB` INT8 store +
`5.000 KiB` Verbatim store, ZERO shortcuts, exact batched WY delta rule) onto the frozen
`FineWeb-Edu`-pretrained `28.6M` `5s_fwedu_champ_g6` backbone and evaluates on the exact
Gate `5P.1`/`5R.2` `OpenDomainProseDataset` (400 unseen entities / unseen templates, `64`
episodes/regime), comparing directly head-to-head against Gate `5R.2`'s `WikiText-103`
`28.6M` `4-slot` baseline (`36.52%` ID4 / `29.49%` OOD8 Gist All EM)!
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5r_span_fwem import train_and_eval_span_arm
from math_for_llms.phase5.gate5s_configs import GATE5R2_28M_4SLOT_REF

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5s"
TMP_CKPT_DIR = OUT_DIR / "tmp_5s2_ckpt"


def run_step23_fwedu_fwem(
    steps: int = 1000,
    seeds: tuple[int, ...] = (42, 43),
    overwrite: bool = False,
) -> dict[str, Any]:
    print("=== Phase 5 — Gate 5S Track 5S.2 Step 2.3: K=4 Span-Write FWEM on Frozen FineWeb-Edu 28.6M champ_g6 ===", flush=True)
    device = setup_cuda_guardrail(0.78)
    ckpt_path = TMP_CKPT_DIR / "5s_fwedu_champ_g6_s42_fp16.pt"
    assert ckpt_path.exists(), f"Missing trained FineWeb-Edu backbone checkpoint: {ckpt_path}"

    backbone, bb_meta = load_compact_rescorer_5m(ckpt_path, device=device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    # Ensure `tmp_5r2_backbones` subfolder exists inside OUT_DIR so `train_and_eval_span_arm` saves s42 audit adapter cleanly!
    (OUT_DIR / "tmp_5r2_backbones").mkdir(parents=True, exist_ok=True)

    rs: list[dict[str, Any]] = []
    for seed in seeds:
        r = train_and_eval_span_arm(
            bb_tag="fwedu_28m_champ_g6",
            k_slots=4,
            seed=seed,
            backbone=backbone,
            steps=steps,
            batch_size=8,
            lr=1.0e-3,
            out_dir=OUT_DIR,
            overwrite=overwrite,
        )
        rs.append(r)

    regimes = (
        "id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0",
        "id4_no_xattn", "id4_no_verb_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8",
    )
    metric_keys = (
        "gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct",
        "gist_ovw_f1_pct", "gist_ovw_stale_pct", "verb_em_pct", "verb_f1_pct",
        "local_em_pct", "gate_f1_pct",
    )

    agg_regimes: dict[str, Any] = {}
    for rk in regimes:
        agg_regimes[rk] = {
            mk: round(float(np.mean([r["evals"][rk][mk] for r in rs])), 2)
            for mk in metric_keys
        }

    id4_gist = agg_regimes["id4_on_i8"]["gist_all_em_pct"]
    ood8_gist = agg_regimes["ood8_on_i8"]["gist_all_em_pct"]
    delta_id4 = round(id4_gist - GATE5R2_28M_4SLOT_REF["id4_gist_all_em"], 2)
    delta_ood8 = round(ood8_gist - GATE5R2_28M_4SLOT_REF["ood8_gist_all_em"], 2)

    summary = {
        "step": "5S.2_step_2_3_fwedu_28m_4slot_fwem",
        "backbone": "5s_fwedu_champ_g6 (28.65M active, FineWeb-Edu 40.96M tok, frozen)",
        "backbone_meta": bb_meta,
        "k_slots": 4,
        "seeds": list(seeds),
        "steps": steps,
        "adapter_params": rs[0]["adapter_params"],
        "adapter_deployed_bytes": rs[0]["adapter_deployed_bytes"],
        "store_bytes": rs[0]["store_bytes"],
        "max_wy_parity_diff": max(r["zero_shortcut_invariants"]["wy_vs_sequential_max_diff"] for r in rs),
        "max_slot_orth_err": max(r["zero_shortcut_invariants"]["slot_key_orthonormality_max_err"] for r in rs),
        "max_lm_mem_off_diff": max(r["zero_shortcut_invariants"]["lm_mem_off_max_diff"] for r in rs),
        "regimes_2seed_mean": agg_regimes,
        "per_seed_files": [str(OUT_DIR / f"5r2_fwedu_28m_champ_g6_4slot_span_fwem_s{s}.json") for s in seeds],
        "comparison_vs_gate5r2_wt103_28m_4slot": {
            "wt103_ref": GATE5R2_28M_4SLOT_REF,
            "id4_gist_all_em_delta_pp": delta_id4,
            "id4_gist_std_em_delta_pp": round(agg_regimes["id4_on_i8"]["gist_std_em_pct"] - GATE5R2_28M_4SLOT_REF["id4_gist_std_em"], 2),
            "id4_verb_em_delta_pp": round(agg_regimes["id4_on_i8"]["verb_em_pct"] - GATE5R2_28M_4SLOT_REF["id4_verb_em"], 2),
            "ood8_gist_all_em_delta_pp": delta_ood8,
            "ood8_w4_i8_gist_all_em_delta_pp": round(agg_regimes["ood8_w4_i8"]["gist_all_em_pct"] - GATE5R2_28M_4SLOT_REF["ood8_w4_i8_gist_all_em"], 2),
            "ood8_verb_em_delta_pp": round(agg_regimes["ood8_on_i8"]["verb_em_pct"] - GATE5R2_28M_4SLOT_REF["ood8_verb_em"], 2),
            "h5s2b_pass": bool(delta_id4 > 0.0 and delta_ood8 > 0.0),
        },
    }
    dump_json_strict(OUT_DIR / "summary_5s2_fwedu_fwem.json", summary)
    print(
        f"=== Step 2.3 COMPLETE | FineWeb-Edu 28.6M 4-Slot (2-seed mean): "
        f"ID4 Gist={id4_gist:.2f}% ({delta_id4:+.2f}pp vs WT103), Std={agg_regimes['id4_on_i8']['gist_std_em_pct']:.2f}%, "
        f"Verb={agg_regimes['id4_on_i8']['verb_em_pct']:.2f}% | "
        f"OOD8 Gist={ood8_gist:.2f}% ({delta_ood8:+.2f}pp vs WT103), W4+I8={agg_regimes['ood8_w4_i8']['gist_all_em_pct']:.2f}%, "
        f"Verb={agg_regimes['ood8_on_i8']['verb_em_pct']:.2f}% | H5S.2b PASS={summary['comparison_vs_gate5r2_wt103_28m_4slot']['h5s2b_pass']} ===",
        flush=True,
    )
    del backbone
    if device.type == "mps":
        torch.mps.empty_cache()
    return summary


if __name__ == "__main__":
    run_step23_fwedu_fwem()
