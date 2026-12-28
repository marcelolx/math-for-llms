"""Phase 5 — Gate 5Q Track 5Q.2: 28.6M-Tier PT-BR Neural Rescorer v4 (`5q_ptbr_28m_100mtok`) +
Zero-Byte `rel_fkl` PTQ + Blind 2,418-Clip Eval, Paired Bootstraps vs `5p_ptbr_15m_100mtok` (`9.45%`),
2-Model Ensemble (`5p_15m + 5q_28m`), and Conditional ONNX W4A8 Export.

Architecture:
  - `d=512, 8L, 8h/2kv, head_dim=64, mlp=1536`, `2:1 SWA64-RoPE + Global-NoPE(2,5,7) + all-layer g6
    + folded direct_ag + Engram L1-L2 262k x 32` (`25.241M` active / `33.630M` total at `vocab=1536`,
    exact `28.6M` WikiText-8k architecture tier, **`16.984 MiB` W4+RAM4**!).
  - Exact same `102.00M` leak-free commercial-safe PT-BR token stream (`60%` Wiki + `30%` FineWeb-2
    + `10%` Europarl, `0` exact & `0` 7-gram held-out hits verified post-tokenization!).
  - Gate `3G` zero-byte `rel_fkl` PTQ (`409.6k` unique train-only PT-BR tokens, `0` extra bytes).
  - Strict val-only tuning (`val_clean + val_spk` ONLY) & 10,000 paired cluster bootstraps vs
    BOTH `beam8_lm` AND `5p_ptbr_15m_100mtok` (`9.45%` `rel_fkl W4-all` / `9.47%` FP32)!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import get_peak_vram_mib, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import (
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase3.train_3f import (
    cosine_lr_mult,
    get_batch_np,
    make_optimizers_3f,
    verify_causality_and_decode_parity_3f,
)
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_ptbr import (
    benchmark_cpu_nbest_rescoring,
    eval_ptbr_val,
    load_ptbr_tokenizer,
)
from math_for_llms.phase5.gate5n_nbest_metrics import (
    compute_v2_utterance_stats,
    paired_cluster_bootstrap_v2,
    paired_four_split_macro_bootstrap,
)
from math_for_llms.phase5.gate5n_nbest_rescore import (
    ALL_SPLITS,
    BLIND_SPLITS,
    benchmark_real_nbest_cpu_latency,
    evaluate_locked_config_all_splits,
    load_common_vocab,
    score_bundle_with_model,
    select_hyps,
    tune_weights_on_val_only,
)
from math_for_llms.phase5.gate5p_ptbr_v3 import (
    BUNDLE_SHA,
    GATE5N_DIR,
    ensure_nbest_bundle,
    eval_ensemble_locked,
    eval_ptbr_val_with_overrides,
    prepare_leakfree_ptbr_v3_stream,
    score_bundle_with_rel_fkl,
    select_hyps_ensemble,
    tune_ensemble_on_val_only,
)
from math_for_llms.phase5.gate5q_configs import get_gate5q_configs
from math_for_llms.phase5.gate5q_onnx_export import (
    export_phase3f_to_onnx_w4a8,
    run_zero_pytorch_subprocess_eval,
)
from math_for_llms.phase5.models_5a import list_phase5a_quant_targets, run_rel_fkl_5a

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5q"
GATE5P_DIR = ROOT / "results" / "phase5_gate5p"
PREREG_PATH = ROOT / "phase5" / "gate5q_prereg.json"


def _paired_bootstrap_vs_v3(
    bundle: dict[str, Any],
    cand_scores: dict[str, list[list[float]]],
    cand_weights: dict[str, float],
    v3_ref_utts: dict[str, list[dict[str, Any]]],
    common_vocab: set[str] | None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    cand_utts: dict[str, list[dict[str, Any]]] = {}
    by_split: dict[str, Any] = {}
    metrics = ("wer", "kp_wer", "tc_wer", "proper_noun_err") + (("oov_err",) if common_vocab else ())
    for sp in BLIND_SPLITS:
        hyps = select_hyps(bundle, cand_scores, sp, cand_weights)
        _, cand_utts[sp] = compute_v2_utterance_stats(bundle[sp]["refs"], hyps, common_vocab=common_vocab)
        by_split[sp] = {
            m: paired_cluster_bootstrap_v2(v3_ref_utts[sp], cand_utts[sp], metric=m, n_boot=n_boot, seed=boot_seed)
            for m in metrics
        }
    macro = {
        m: paired_four_split_macro_bootstrap(
            v3_ref_utts, cand_utts, splits=BLIND_SPLITS, metric=m, n_boot=n_boot, seed=boot_seed
        )
        for m in metrics
    }
    return {"by_split": by_split, "four_split_macro": macro}


def run_track_5q2(
    seed: int = 44,
    steps: int = 12208,
    batch_size: int = 32,
    grad_accum: int = 1,
    eval_every: int = 3052,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train & evaluate `5q_ptbr_28m_100mtok` (25.24M active, 16.98 MiB W4+RAM4) on 100.01M PT-BR tokens."""
    arm = "5q_ptbr_28m_100mtok"
    run_name = f"{arm}_s{seed}"
    train_json = out_dir / f"{run_name}.json"
    eval_json = out_dir / f"nbest_eval_{arm}.json"
    ens_json = out_dir / "nbest_eval_ensemble_v3_v4.json"
    tmp_dir = out_dir / "tmp_ptbr_v4_ckpt"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_fp32_ckpt = tmp_dir / f"{run_name}_fp32.pt"
    rel_fkl_scales_path = tmp_dir / "rel_fkl_w4_scales_fp16.pt"

    manifest = prepare_leakfree_ptbr_v3_stream(out_dir=out_dir, total_train_tokens=102_000_000, overwrite=False)
    train_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    val_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    masks_npz = np.load(manifest["tmp_files"]["val_masks_npz"])
    masks = {k: masks_npz[k] for k in ("proper", "diacritic", "digit")}
    val_meta = json.loads((out_dir / "ptbr_v3_val_meta.json").read_text(encoding="utf-8"))
    sp, tok_path = load_ptbr_tokenizer()

    cfg = get_gate5q_configs()[arm]
    device = setup_cuda_guardrail(0.78)
    eval_bs = 16

    # 1. Train (or reload) `5q_ptbr_28m_100mtok`
    if train_json.exists() and tmp_fp32_ckpt.exists() and rel_fkl_scales_path.exists() and not overwrite:
        print(f"[Reuse trained {run_name}] {tmp_fp32_ckpt}", flush=True)
        model = Phase3FLM(cfg).to(device)
        model.load_state_dict(torch.load(str(tmp_fp32_ckpt), map_location=device, weights_only=True))
        model.eval()
        train_res = json.loads(train_json.read_text(encoding="utf-8"))
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = Phase3FLM(cfg).to(device)
        n_total = model.param_count()
        n_active = model.active_param_count()
        n_eng_tab = model.engram_table_param_count()
        acct = compute_exact_accounting_3f(cfg, eval_seq_lens=(256, 1024, 4096))
        deployed = compute_deployed_bytes_3f(model, acct)
        total_toks = steps * batch_size * grad_accum * cfg.seq_len

        init_model_3f_name_seeded(model, seed)
        verify_init = verify_causality_and_decode_parity_3f(
            model, device, label=f"{run_name}:init", seq_len=64, check_cpu_offload=False, check_weight_fold=False
        )

        opt_dense, opt_sparse, _ = make_optimizers_3f(
            model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=3e-3, engram_wd=0.0
        )
        base_d = [g["lr"] for g in opt_dense.param_groups]
        base_s = [g["lr"] for g in opt_sparse.param_groups] if opt_sparse else []
        data_rng = np.random.default_rng(seed + 900)
        warmup = max(150, int(0.05 * steps))

        print(
            f"\n[Track 5Q.2 Run: {run_name}] dev={device} act={n_active/1e6:.2f}M tot={n_total/1e6:.2f}M "
            f"W4+R4={deployed['total_w4_ram4_mib']:.2f}MiB | st={steps} ({total_toks/1e6:.2f}M tok)",
            flush=True,
        )
        sync_device(device)
        t_start = time.perf_counter()
        running_loss = 0.0
        history = []
        model.train()

        for step in range(1, steps + 1):
            mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
            for g, blr in zip(opt_dense.param_groups, base_d):
                g["lr"] = blr * mult
            if opt_sparse:
                for g, blr in zip(opt_sparse.param_groups, base_s):
                    g["lr"] = blr * mult

            opt_dense.zero_grad(set_to_none=True)
            if opt_sparse:
                opt_sparse.zero_grad(set_to_none=True)

            for _ in range(grad_accum):
                x_np, y_np = get_batch_np(train_arr, len(train_arr), batch_size, cfg.seq_len, data_rng)
                logits = model(torch.from_numpy(x_np).to(device))
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    torch.from_numpy(y_np).to(device).reshape(-1),
                ) / grad_accum
                loss.backward()
                running_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_dense.step()
            if opt_sparse:
                opt_sparse.step()

            if step % eval_every == 0 or step == steps:
                ev = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none")
                sync_device(device)
                dt = time.perf_counter() - t_start
                toks = step * batch_size * grad_accum * cfg.seq_len
                tps = toks / max(1e-6, dt)
                avg_tr = running_loss / max(1, (step - (history[-1]["step"] if history else 0)))
                running_loss = 0.0
                history.append({
                    "step": step,
                    "tokens": toks,
                    "train_loss": round(avg_tr, 4),
                    "val_loss": ev["val_loss"],
                    "val_ppl": ev["val_ppl"],
                    "proper_noun_nll": ev["proper_noun_nll"],
                    "sec": round(dt, 1),
                    "tok_s": round(tps, 0),
                })
                print(
                    f"  step {step:5d}/{steps} | tok={toks/1e6:6.2f}M | tr={avg_tr:.4f} "
                    f"| val_ppl={ev['val_ppl']:6.3f} | prop_nll={ev['proper_noun_nll']:.4f} | {tps:,.0f} tok/s ({dt:.1f}s)",
                    flush=True,
                )

        sync_device(device)
        total_sec = time.perf_counter() - t_start
        peak_vram = get_peak_vram_mib(device)
        del opt_dense, opt_sparse
        if device.type == "mps":
            torch.mps.empty_cache()

        # Save temp FP32 ckpt (deleted in final cleanup!)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, str(tmp_fp32_ckpt))

        verify_trained = verify_causality_and_decode_parity_3f(
            model, device, label=f"{run_name}:trained", seq_len=cfg.seq_len,
            check_cpu_offload=True, check_weight_fold=True,
        )

        ptq: dict[str, Any] = {}
        for qm in ("none", "w4a8_ram8", "w4a8_all", "e8_4bit_all4"):
            ptq[qm] = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override=qm)

        m_wf = true_weight_fold_r1_3f(model, cast_bias_fp16=True).to(device).eval()
        wf_eval = {
            "fp32": eval_ptbr_val(m_wf, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none"),
            "w4a8_all": eval_ptbr_val(m_wf, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="w4a8_all"),
        }

        ev_off = eval_ptbr_val(model, val_arr, masks, cfg.seq_len, eval_bs, device, quant_override="none", engram_enabled=False)
        engram_ablation = {
            "engram_on_ppl": ptq["none"]["val_ppl"],
            "engram_off_ppl": ev_off["val_ppl"],
            "delta_on_minus_off_ppl": round(ptq["none"]["val_ppl"] - ev_off["val_ppl"], 3),
            "proper_noun_nll_on": ptq["none"]["proper_noun_nll"],
            "proper_noun_nll_off": ev_off["proper_noun_nll"],
            "delta_proper_noun_nll": round(ptq["none"]["proper_noun_nll"] - ev_off["proper_noun_nll"], 5),
        }

        cpu_rescore_bench = benchmark_cpu_nbest_rescoring(m_wf, val_meta["sample_val_sentences_64"], sp, batch_hyps=8, repeats=15)
        m_wf = m_wf.to(device).eval()

        # 2. Gate 3G Zero-Byte `rel_fkl` PTQ on weight-folded `m_wf` (so ONNX export is 100% direct!)
        print("\n=== Track 5Q.2: Gate 3G Zero-Byte `rel_fkl` PTQ (409.6k train-only PT-BR tokens, 0 extra bytes!) ===", flush=True)
        cal_rng = np.random.default_rng(202652)
        max_st = (len(train_arr) - 258) // 256
        cal_blocks = cal_rng.choice(max_st, size=1600, replace=False)
        cal_seqs = np.stack([train_arr[int(b) * 256 : int(b) * 256 + 256].astype(np.int64) for b in cal_blocks], axis=0)
        bits_map_w4 = {nm: 4 for nm, _, _ in list_phase5a_quant_targets(m_wf)}
        q_out, s_out, w_rel_fkl, rel_dep = run_rel_fkl_5a(
            m_wf, bits_map_w4, cal_seqs, device, steps=200, batch_size=8, lr_mult=1.5e-2, engram_table_mode="int4"
        )
        ev_rel_fkl = eval_ptbr_val_with_overrides(m_wf, w_rel_fkl, val_arr, masks, cfg.seq_len, eval_bs, device, engram_table_mode="int4")
        print(
            f"  [rel_fkl PTQ PASS] PT-BR v4 val_ppl: FP32={ptq['none']['val_ppl']:.3f} | RTN W4-all={ptq['w4a8_all']['val_ppl']:.3f} "
            f"| rel_fkl W4-all={ev_rel_fkl['val_ppl']:.3f} (prop_ppl={ev_rel_fkl['proper_noun_ppl']:.3f})",
            flush=True,
        )
        torch.save(
            {"q_map": {k: v.cpu() for k, v in q_out.items()}, "s_map": {k: v.cpu() for k, v in s_out.items()}},
            str(rel_fkl_scales_path),
        )
        del m_wf

        train_res = {
            "run_name": run_name,
            "arm": arm,
            "device": str(device),
            "seed": seed,
            "config": asdict(cfg),
            "total_params": n_total,
            "total_params_m": round(n_total / 1e6, 4),
            "active_params": n_active,
            "active_params_m": round(n_active / 1e6, 4),
            "engram_table_params": n_eng_tab,
            "deployed_bytes": deployed,
            "steps": steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "total_tokens": total_toks,
            "accounting": acct,
            "train_sec": round(total_sec, 1),
            "train_tok_s": round(total_toks / max(1e-6, total_sec), 0),
            "peak_vram_mib": peak_vram,
            "verify_init": verify_init,
            "verify_trained": verify_trained,
            "val_ppl": ptq["none"]["val_ppl"],
            "val_loss": ptq["none"]["val_loss"],
            "proper_noun_nll": ptq["none"]["proper_noun_nll"],
            "proper_noun_ppl": ptq["none"]["proper_noun_ppl"],
            "diacritic_nll": ptq["none"]["diacritic_nll"],
            "digit_nll": ptq["none"]["digit_nll"],
            "ptq": ptq,
            "weight_fold_eval": wf_eval,
            "rel_fkl_w4_all": {"val": ev_rel_fkl, "calib_info": rel_dep},
            "engram_ablation": engram_ablation,
            "cpu_nbest_rescoring_latency": cpu_rescore_bench,
            "history": history,
        }
        dump_json_strict(train_json, train_res)

    # 3. Blind 2,418-Clip N-Best Evaluation + 10,000 Paired Cluster Bootstraps vs beam8 AND vs 5p_ptbr_15m_100mtok!
    bundle, bundle_sha = ensure_nbest_bundle()
    assert bundle_sha == BUNDLE_SHA
    common_vocab = load_common_vocab(GATE5N_DIR / "ptbr_common_vocab_10k.json")
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    grid = prereg["track_5q2"]["single_model_tuning_grid"]
    ens_grid = prereg["track_5q2"]["ensemble_tuning_grid"]
    n_boot = int(prereg["track_5q2"]["bootstrap_resamples"])
    boot_seed = int(prereg["track_5q2"]["bootstrap_seed"])

    b8_summaries, b8_utts = {}, {}
    for sp_name in ALL_SPLITS:
        top1 = [nb[0]["text"] for nb in bundle[sp_name]["nbests"]]
        b8_summaries[sp_name], b8_utts[sp_name] = compute_v2_utterance_stats(
            bundle[sp_name]["refs"], top1, common_vocab=common_vocab
        )

    # Load 5p_ptbr_15m_100mtok (v3) scores and locked pure-neural reference utterances for paired bootstrap!
    with gzip.open(GATE5P_DIR / "nbest_scores_5p_ptbr_15m_100mtok.json.gz", "rt", encoding="utf-8") as f:
        scores_v3_all = json.load(f)
    v3_eval_meta = json.loads((GATE5P_DIR / "nbest_eval_5p_ptbr_15m_100mtok.json").read_text(encoding="utf-8"))
    v3_ref_utts_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for v3_mode in ("fp32", "rel_fkl_w4_all"):
        w_v3 = v3_eval_meta["modes"][v3_mode]["pure_neural_w4gram_0"]["locked_weights"]
        u_map = {}
        for sp_name in ALL_SPLITS:
            hyps_v3 = select_hyps(bundle, scores_v3_all[v3_mode], sp_name, w_v3)
            _, u_map[sp_name] = compute_v2_utterance_stats(bundle[sp_name]["refs"], hyps_v3, common_vocab=common_vocab)
        v3_ref_utts_by_mode[v3_mode] = u_map

    # Reconstruct weight-folded model + rel_fkl W4-all weights
    m_wf = true_weight_fold_r1_3f(model.to("cpu").eval(), cast_bias_fp16=True).eval()
    cpu_lat = benchmark_real_nbest_cpu_latency(m_wf, bundle, sp, n_utts=50)
    m_wf = m_wf.to(device).eval()

    rel_blob = torch.load(str(rel_fkl_scales_path), map_location="cpu", weights_only=True)
    w_rel_fkl: dict[str, torch.Tensor] = {}
    for nm, mod, _ in list_phase5a_quant_targets(m_wf):
        qi = rel_blob["q_map"][nm].to(device)
        si = rel_blob["s_map"][nm].to(device)
        out_f, in_f = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        w_rel_fkl[nm] = (qi.float() * si.float()).reshape(out_f, -1)[:, :in_f]

    raw_scores: dict[str, Any] = {}
    raw_scores["fp32"] = score_bundle_with_model(m_wf, bundle, sp, device, quant_override="none", batch_size=64)
    raw_scores["w4a8_all"] = score_bundle_with_model(m_wf, bundle, sp, device, quant_override="w4a8_all", batch_size=64)
    raw_scores["rel_fkl_w4_all"] = score_bundle_with_rel_fkl(m_wf, w_rel_fkl, bundle, sp, device, batch_size=64)

    scores_gz = out_dir / f"nbest_scores_{arm}.json.gz"
    with gzip.open(scores_gz, "wt", encoding="utf-8") as f:
        json.dump(raw_scores, f)

    mode_results: dict[str, Any] = {}
    for mtag in ("fp32", "w4a8_all", "rel_fkl_w4_all"):
        sc = raw_scores[mtag]
        tuning = tune_weights_on_val_only(bundle, sc, grid)
        hyb = evaluate_locked_config_all_splits(
            bundle, sc, tuning["best_overall"], b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        pure = evaluate_locked_config_all_splits(
            bundle, sc, tuning["best_pure_neural"], b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        v3_ref_key = "fp32" if mtag == "fp32" else "rel_fkl_w4_all"
        vs_v3 = _paired_bootstrap_vs_v3(
            bundle, sc, tuning["best_pure_neural"], v3_ref_utts_by_mode[v3_ref_key], common_vocab, n_boot=n_boot, boot_seed=boot_seed
        )
        mode_results[mtag] = {
            "val_tuning": tuning,
            "hybrid_4gram_plus_neural": hyb,
            "pure_neural_w4gram_0": pure,
            "paired_bootstrap_vs_5p_v3": vs_v3,
        }
        pm = pure["blind_4split_means"]
        pb8 = pure["paired_4split_macro_bootstrap_vs_beam8"]["wer"]
        pv3 = vs_v3["four_split_macro"]["wer"]
        print(
            f"  [{arm} | {mtag:14s}] PureNeural={pm['norm_wer_pct']:.2f}% (dB8={pm['delta_norm_vs_beam8_pp']:+.2f}pp p={pb8['p_value_two_sided']:.4f}, "
            f"dV3={pv3['diff_b_minus_a']:+.2f}pp p={pv3['p_value_two_sided']:.4f}, KP={pm['kp_wer_pct']:.2f}%, "
            f"CV17c={pure['splits']['cv_test_clean']['norm_wer_pct']:.2f}%, Prop={pm['proper_noun_err_pct']:.2f}%)",
            flush=True,
        )

    # 4. 2-Model Ensemble (`5p_15m` + `5q_28m`) strictly tuned on `val_clean + val_spk` ONLY!
    print("\n=== Track 5Q.2: 2-Model Ensemble (5p_15m + 5q_28m, Val-Only Tuned!) ===", flush=True)
    ens_results: dict[str, Any] = {"bundle_sha256": bundle_sha, "modes": {}}
    # Note: tune_ensemble_on_val_only takes (scores_v2, scores_v3) with alpha_v3 -> here v2=5p_15m, v3=5q_28m!
    ens_grid_compat = dict(ens_grid)
    ens_grid_compat["alpha_v3"] = ens_grid_compat.pop("alpha_v4")
    for mtag, k15, k28, ref_k in [
        ("fp32", "fp32", "fp32", "fp32"),
        ("rel_fkl_w4_all", "rel_fkl_w4_all", "rel_fkl_w4_all", "rel_fkl_w4_all"),
    ]:
        tun = tune_ensemble_on_val_only(bundle, scores_v3_all[k15], raw_scores[k28], ens_grid_compat)
        ev_pure_ens = eval_ensemble_locked(
            bundle, scores_v3_all[k15], raw_scores[k28], tun["best_pure_neural_ensemble"],
            b8_utts, b8_summaries, v3_ref_utts_by_mode[ref_k], common_vocab, n_boot=n_boot, boot_seed=boot_seed,
        )
        ev_hyb_ens = eval_ensemble_locked(
            bundle, scores_v3_all[k15], raw_scores[k28], tun["best_hybrid_ensemble"],
            b8_utts, b8_summaries, v3_ref_utts_by_mode[ref_k], common_vocab, n_boot=n_boot, boot_seed=boot_seed,
        )
        ens_results["modes"][mtag] = {
            "val_tuning": tun,
            "pure_neural_ensemble": ev_pure_ens,
            "hybrid_ensemble": ev_hyb_ens,
        }
        pe = ev_pure_ens["blind_4split_means"]
        pv3 = ev_pure_ens["paired_4split_macro_bootstrap_vs_5n_v2"]["wer"]  # compares against passed ref_utts (= 5p_v3!)
        print(
            f"  [Ensemble 15M+28M | {mtag:14s}] PureEns={pe['norm_wer_pct']:.2f}% "
            f"(dV3={pv3['diff_b_minus_a']:+.2f}pp p={pv3['p_value_two_sided']:.4f}, KP={pe['kp_wer_pct']:.2f}%, Prop={pe['proper_noun_err_pct']:.2f}%)",
            flush=True,
        )
    dump_json_strict(ens_json, ens_results)

    # 5. Conditional ONNX W4A8 + INT4 Engram Export (`~17 MiB`, gitignored) if p < 0.05 vs 5p_v3!
    rel_vs_v3 = mode_results["rel_fkl_w4_all"]["paired_bootstrap_vs_5p_v3"]["four_split_macro"]["wer"]
    significantly_beats_v3 = (rel_vs_v3["diff_b_minus_a"] < 0.0) and (rel_vs_v3["p_value_two_sided"] < 0.05)
    onnx_v4_info: dict[str, Any] = {
        "significantly_beats_v3_p_lt_0_05": bool(significantly_beats_v3),
        "diff_vs_v3_pp": rel_vs_v3["diff_b_minus_a"],
        "p_value_vs_v3": rel_vs_v3["p_value_two_sided"],
        "exported": False,
    }
    if significantly_beats_v3:
        print("\n=== Track 5Q.2 PROMOTION: Exporting compact ONNX W4A8 + INT4 Engram bundle for 5q_ptbr_28m_100mtok! ===", flush=True)
        v4_bundle_dir = out_dir / "onnx_rescorer_v4"
        exp_v4 = export_phase3f_to_onnx_w4a8(
            m_wf, rel_blob["q_map"], rel_blob["s_map"], v4_bundle_dir, accuracy_level=4, onnx_filename="rescorer_backbone_w4a8.onnx"
        )
        bundle_path = GATE5P_DIR / "tmp_bemtevi" / "nbest_k8_bundle.json.gz"
        sample_64 = [h["text"] for nb in bundle["fleurs_test_clean"]["nbests"][:8] for h in nb][:64]
        v4_ort_gz = out_dir / "nbest_scores_onnx_v4_w4a8.json.gz"
        sub_v4 = run_zero_pytorch_subprocess_eval(
            v4_bundle_dir, bundle_path, tok_path, "rescorer_backbone_w4a8.onnx", v4_ort_gz, sample_64, (4, 6)
        )
        with gzip.open(v4_ort_gz, "rt", encoding="utf-8") as f:
            v4_ort_sc = json.load(f)
        ev_v4_ort = evaluate_locked_config_all_splits(
            bundle, v4_ort_sc, mode_results["rel_fkl_w4_all"]["val_tuning"]["best_pure_neural"],
            b8_utts, b8_summaries, common_vocab, n_boot=n_boot, boot_seed=boot_seed,
        )
        onnx_v4_info.update({
            "exported": True,
            "bundle": exp_v4,
            "zero_pytorch_verified": sub_v4["zero_pytorch_verified"],
            "max_pad_leak": sub_v4["max_pad_leak"],
            "cpu_latency": sub_v4["cpu_latency"],
            "blind_4split_means_onnx_w4a8": ev_v4_ort["blind_4split_means"],
        })
        print(
            f"  [5Q.2 ONNX v4] total={exp_v4['total_bundle_mib']:.3f} MiB | blind 4-mean={ev_v4_ort['blind_4split_means']['norm_wer_pct']:.2f}% "
            f"| CPU t4={sub_v4['cpu_latency']['threads_4']['median_ms_per_8hyp_utt']:.2f}ms, t6={sub_v4['cpu_latency']['threads_6']['median_ms_per_8hyp_utt']:.2f}ms",
            flush=True,
        )

    single_eval = {
        "rescorer_name": arm,
        "bundle_sha256": bundle_sha,
        "cpu_real_nbest_latency_pytorch": cpu_lat,
        "modes": mode_results,
        "scores_gz_path": str(scores_gz),
        "promotion_onnx_v4": onnx_v4_info,
    }
    dump_json_strict(eval_json, single_eval)

    del model, m_wf
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"=== Track 5Q.2 DONE -> {eval_json} ===", flush=True)
    return {"train": train_res, "single_eval": single_eval, "ensemble_eval": ens_results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=44)
    ap.add_argument("--steps", type=int, default=12208)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_track_5q2(seed=args.seed, steps=args.steps, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
