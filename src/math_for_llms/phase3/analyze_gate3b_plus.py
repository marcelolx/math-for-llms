"""Complete Gate 3B+ Post-Run Analysis, 3-Seed True Weight Folding, Unbiased FLM Hardest-10% NLL, and B=1 vs B=32 SRP Throughput."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import (
    evaluate_all_ptq,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
)
from math_for_llms.phase3.models_3b_plus import (
    Phase3BPlusConfig,
    Phase3BPlusLM,
    benchmark_kv_decode_latency_3b_plus,
)
from math_for_llms.phase3.run_gate3b_plus import paired_stats_full

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3b_plus"
GATE3A_DIR = ROOT / "results" / "phase3_gate3a"
GATE3B_DIR = ROOT / "results" / "phase3_gate3b"


@torch.no_grad()
def true_weight_fold_r1(model: Phase3BPlusLM, cast_bias_fp16: bool = False) -> Phase3BPlusLM:
    """Fold R=1 AdaLN/Direct-AG algebraically into weights/norms/biases -> ZERO extra elementwise ops!

    Adds 16,128 FP bias params (6 * (640 + 2048) = 31.5 KB FP16) to q/k/v and w_gate/w_up.
    """
    m = model.fold_adaln_to_static(cast_fp16=False) if model.cfg.use_adaln else copy.deepcopy(model)
    for blk in m.blocks:
        if blk.folded_ag is not None:
            mods = blk.folded_ag[0]
            blk.folded_ag = None
        elif blk.direct_ag is not None:
            mods = blk.direct_ag.detach()
            blk.direct_ag = None
        else:
            continue
        sh1, sc1, g1, sh2, sc2, g2 = [mods[i].float() for i in range(6)]
        blk.norm1.scale.copy_(((1.0 + blk.norm1.scale.float()) * (1.0 + sc1) - 1.0).to(blk.norm1.scale.dtype))
        for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj):
            b = F.linear(sh1, lin.weight.float())
            if cast_bias_fp16:
                b = b.to(torch.float16).to(lin.weight.dtype)
            else:
                b = b.to(lin.weight.dtype)
            lin.bias = nn.Parameter(b)
        blk.attn.o_proj.weight.copy_(((1.0 + g1)[:, None] * blk.attn.o_proj.weight.float()).to(blk.attn.o_proj.weight.dtype))
        blk.norm2.scale.copy_(((1.0 + blk.norm2.scale.float()) * (1.0 + sc2) - 1.0).to(blk.norm2.scale.dtype))
        for lin in (blk.mlp.w_gate, blk.mlp.w_up):
            b = F.linear(sh2, lin.weight.float())
            if cast_bias_fp16:
                b = b.to(torch.float16).to(lin.weight.dtype)
            else:
                b = b.to(lin.weight.dtype)
            lin.bias = nn.Parameter(b)
        blk.mlp.w_down.weight.copy_(((1.0 + g2)[:, None] * blk.mlp.w_down.weight.float()).to(blk.mlp.w_down.weight.dtype))
    m.cfg.use_adaln = False
    m.cfg.use_direct_ag = False
    return m


def load_ckpt_model(ckpt_path: Path, device: torch.device) -> Phase3BPlusLM:
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    cfg = Phase3BPlusConfig(**ck["config"])
    m = Phase3BPlusLM(cfg).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


@torch.no_grad()
def get_per_token_nll(model: Phase3BPlusLM, val_arr: np.memmap, seq_len: int, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    n_batches = (len(val_arr) - 1) // (batch_size * seq_len)
    chunks = []
    for b in range(n_batches):
        base = b * batch_size * seq_len
        x_np = np.stack([val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]).astype(np.int64)
        y_np = np.stack([val_arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits = model(x)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        chunks.append(nll.cpu().numpy())
    return np.concatenate(chunks)


@torch.no_grad()
def bench_batched_decode_gpu(model: Phase3BPlusLM, device: torch.device, batch_size: int, seq_len: int = 32) -> dict[str, float]:
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(4242)
    tokens = torch.randint(1, model.cfg.vocab_size, (batch_size, seq_len), generator=g).to(device)
    _ = model.forward_kv_sequential(tokens[:, :4])
    torch.cuda.synchronize(device)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = model.forward_kv_sequential(tokens)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    med_ms = times[1]
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "ms_per_step": round(med_ms / seq_len, 3),
        "tok_per_s": round((batch_size * seq_len) / (med_ms / 1000.0), 1),
    }


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)

    print("=== 1. GLOBAL INTEGRITY CHECK ACROSS ALL GATE 3B+ JSONs ===", flush=True)
    jsons = sorted(p for p in OUT_DIR.glob("3bp_*.json"))
    n_trained = 0
    max_vram = 0.0
    max_leak = 0.0
    max_kv = 0.0
    bad_val_toks = []
    for p in jsons:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d.get("verify_init", {}).get("skipped_eval_only"):
            n_trained += 1
        max_vram = max(max_vram, float(d.get("peak_vram_mib", 0.0)))
        vt = d.get("verify_trained", {})
        max_leak = max(max_leak, float(vt.get("max_prefix_leak", 0.0)))
        max_kv = max(max_kv, float(vt.get("max_kv_decode_diff", 0.0)))
        if d.get("val_tokens") != 282624 or d.get("val_bytes") != 1143021:
            bad_val_toks.append(p.name)
    print(f"Checked {len(jsons)} JSONs ({n_trained} trained + {len(jsons)-n_trained} eval-only) | max_vram={max_vram:.1f} MiB | max_leak={max_leak:.2e} | max_kv={max_kv:.2e}", flush=True)
    assert max_vram < 3200.0 and max_leak == 0.0 and max_kv < 1e-4 and not bad_val_toks

    print("\n=== 2. 3-SEED W4A8-FP32 DEGRADATION CHECK (R=1 Affine+Gate, verifying Claude H2) ===", flush=True)
    w4_gaps = {}
    for fam, folder in [("3a_baseline", GATE3A_DIR), ("3bp_dense_6L_adaln", OUT_DIR), ("3bp_dense_6L_direct_ag", OUT_DIR)]:
        gaps = []
        for s in (42, 43, 44):
            d = json.loads((folder / f"{fam}_s{s}.json").read_text(encoding="utf-8"))
            gaps.append(round(d["ptq"]["w4a8"]["val_ppl"] - d["val_ppl"], 4))
        w4_gaps[fam] = gaps
        print(f"  {fam:24s} | W4A8-FP32 per-seed={gaps} | mean={np.mean(gaps):.4f}", flush=True)

    print("\n=== 3. 3-SEED TRUE WEIGHT FOLDING CHECK (s42/s43/s44, B=4 T=128) ===", flush=True)
    wf_rows = {}
    x_big = torch.randint(1, 8192, (4, 128), device=device)
    for s in (42, 43, 44):
        ckpt_p = (GATE3B_DIR / "ckpts" / "3b_dense_6L_adaln_s42.pt") if s == 42 else (OUT_DIR / "ckpts" / f"3bp_dense_6L_adaln_s{s}.pt")
        m_orig = Phase3BPlusLM(Phase3BPlusConfig(arch="dense", layers=6, loops=1, use_adaln=True)).to(device).eval()
        ck = torch.load(str(ckpt_p), map_location=device, weights_only=True)
        m_orig.load_state_dict(ck["state_dict"], strict=True)
        m_wf = true_weight_fold_r1(m_orig, cast_bias_fp16=False).to(device).eval()
        m_wf16 = true_weight_fold_r1(m_orig, cast_bias_fp16=True).to(device).eval()
        with torch.no_grad():
            d32 = float((m_orig(x_big) - m_wf(x_big)).abs().max().item())
            d16 = float((m_orig(x_big) - m_wf16(x_big)).abs().max().item())
        ptq_wf = evaluate_all_ptq(m_wf, val_arr, token_bytes, seq_len=256, batch_size=16, device=device, modes=("none", "w4a8"))
        wf_rows[f"s{s}"] = {
            "params_wf": m_wf.param_count(),
            "added_fp_biases": m_wf.param_count() - 12588672,
            "diff_f32_4x128": float(f"{d32:.3e}"),
            "diff_bias_fp16_4x128": float(f"{d16:.3e}"),
            "fp32_ppl": ptq_wf["none"]["val_ppl"],
            "w4a8_ppl": ptq_wf["w4a8"]["val_ppl"],
        }
        print(f"  adaln s{s} weight-fold: params={m_wf.param_count()} (+{m_wf.param_count()-12588672} biases) | diff32={d32:.2e} diff16={d16:.2e} | FP32={ptq_wf['none']['val_ppl']:.3f} W4A8={ptq_wf['w4a8']['val_ppl']:.3f}", flush=True)

    # Compare 3-seed weight-fold W4A8 vs 3a_baseline W4A8
    wf_w4_vals = [wf_rows[f"s{s}"]["w4a8_ppl"] for s in (42, 43, 44)]
    base_w4_vals = [json.loads((GATE3A_DIR / f"3a_baseline_s{s}.json").read_text())["ptq"]["w4a8"]["val_ppl"] for s in (42, 43, 44)]
    wf_w4_st = paired_stats_full(wf_w4_vals, base_w4_vals)
    print(f"  3-seed Weight-Folded AdaLN W4A8 vs Baseline: {wf_w4_st['arm_mean']:.3f} vs {wf_w4_st['base_mean']:.3f} | dW4A8={wf_w4_st['delta_mean']:+.3f} (p={wf_w4_st['p_value']:.5f})", flush=True)

    print("\n=== 4. EXP 3B+.3 FLM HARDEST-10% NLL (UNBIASED 3a_base, OWN, SEQ-ANCHOR, FLM-ANCHOR) ===", flush=True)
    b_seq, b_flm, own_seq, own_flm, s_seq, s_flm, f_seq, f_flm = [], [], [], [], [], [], [], []
    flm_stats_keys = ["branch0_ppl", "branch1_ppl", "mix_ppl", "hindsight_oracle_ppl", "oracle_gap_pct", "offset_branch_win_rate", "gate_pi1_mean", "gate_pi1_std", "hardest10_own_nll"]
    flm_agg = {k: [] for k in flm_stats_keys}
    for s in (42, 43, 44):
        mb = Phase3BPlusLM(Phase3BPlusConfig(arch="dense", layers=6, loops=1)).to(device).eval()
        mb.load_state_dict(torch.load(str(GATE3A_DIR / f"ckpts/3a_baseline_s{s}.pt"), map_location=device, weights_only=True)["state_dict"], strict=True)
        nb = get_per_token_nll(mb, val_arr, 256, 16, device)
        ms = load_ckpt_model(OUT_DIR / "ckpts" / f"3bp_seq_3Lx3_adaln_s{s}.pt", device)
        mf = load_ckpt_model(OUT_DIR / "ckpts" / f"3bp_flm_3Lx2_adaln_s{s}.pt", device)
        ns = get_per_token_nll(ms, val_arr, 256, 16, device)
        nf = get_per_token_nll(mf, val_arr, 256, 16, device)
        k10 = int(0.10 * len(nb))
        idx_b = np.argpartition(nb, -k10)[-k10:]
        idx_s = np.argpartition(ns, -k10)[-k10:]
        idx_f = np.argpartition(nf, -k10)[-k10:]
        b_seq.append(float(ns[idx_b].mean())); b_flm.append(float(nf[idx_b].mean()))
        own_seq.append(float(ns[idx_s].mean())); own_flm.append(float(nf[idx_f].mean()))
        s_seq.append(float(ns[idx_s].mean())); s_flm.append(float(nf[idx_s].mean()))
        f_seq.append(float(ns[idx_f].mean())); f_flm.append(float(nf[idx_f].mean()))
        d_flm = json.loads((OUT_DIR / f"3bp_flm_3Lx2_adaln_s{s}.json").read_text(encoding="utf-8"))
        for k in flm_stats_keys:
            flm_agg[k].append(d_flm["extra_diag"]["flm"][k])

    flm_h10_base = paired_stats_full(b_flm, b_seq)
    flm_h10_own = paired_stats_full(own_flm, own_seq)
    flm_h10_seq = paired_stats_full(s_flm, s_seq)
    flm_h10_rev = paired_stats_full(f_flm, f_seq)
    print(f"  Unbiased 3a_base-anchored: FLM={flm_h10_base['arm_mean']:.4f} vs Seq={flm_h10_base['base_mean']:.4f} | d={flm_h10_base['delta_mean']:+.4f} (p={flm_h10_base['p_value']:.5f})", flush=True)
    print(f"  Own top-10%              : FLM={flm_h10_own['arm_mean']:.4f} vs Seq={flm_h10_own['base_mean']:.4f} | d={flm_h10_own['delta_mean']:+.4f} (p={flm_h10_own['p_value']:.5f})", flush=True)
    print(f"  Symmetric reg-to-mean    : seq-anchor d={flm_h10_seq['delta_mean']:+.4f} vs flm-anchor d={flm_h10_rev['delta_mean']:+.4f}", flush=True)

    print("\n=== 5. BATCHED DECODE THROUGHPUT BENCHMARK: B=1 vs B=32 (verifying Claude M4!) ===", flush=True)
    b_bench = {}
    for name, cfg in [
        ("dense_6L", Phase3BPlusConfig(arch="dense", layers=6, loops=1)),
        ("clr_1_4x2_1", Phase3BPlusConfig(arch="clr", layers=6, loops=2)),
        ("srp_k1u_1_4x2_1", Phase3BPlusConfig(arch="srp", layers=6, loops=2, srp_shift_first=False)),
        ("srp_k1u_1_4x4_1", Phase3BPlusConfig(arch="srp", layers=6, loops=4, srp_shift_first=False)),
    ]:
        m = Phase3BPlusLM(cfg).to(device).eval()
        r1 = bench_batched_decode_gpu(m, device, batch_size=1, seq_len=32)
        r32 = bench_batched_decode_gpu(m, device, batch_size=32, seq_len=32)
        b_bench[name] = {"B1": r1, "B32": r32}
        print(f"  {name:18s} | B=1: {r1['ms_per_step']:6.3f} ms/step ({r1['tok_per_s']:6.1f} tok/s) | B=32: {r32['ms_per_step']:6.3f} ms/step ({r32['tok_per_s']:7.1f} tok/s)", flush=True)

    # Save complete reproducible analysis JSON
    analysis = {
        "integrity": {"n_jsons": len(jsons), "n_trained": n_trained, "n_eval_only": len(jsons) - n_trained, "max_vram_mib": max_vram, "max_leak": max_leak, "max_kv_diff": max_kv},
        "r1_w4a8_degradation_gaps": w4_gaps,
        "weight_fold_3seed": wf_rows,
        "weight_fold_w4a8_vs_baseline": wf_w4_st,
        "flm_hardest10_unbiased_3abase": flm_h10_base,
        "flm_hardest10_own": flm_h10_own,
        "flm_hardest10_seq_anchor_biased": flm_h10_seq,
        "flm_hardest10_flm_anchor_biased": flm_h10_rev,
        "flm_3seed_diag": {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4)} for k, v in flm_agg.items()},
        "srp_batched_decode_b1_vs_b32": b_bench,
    }
    (OUT_DIR / "analysis_gate3b_plus.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print("\nUpdated analysis_gate3b_plus.json cleanly!", flush=True)


if __name__ == "__main__":
    main()
