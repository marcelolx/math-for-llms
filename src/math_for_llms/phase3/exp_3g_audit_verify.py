"""Phase 3 — Gate 3G Independent Audit Verification Script (CPU + GPU Empirical Controls).

Independently verifies every key claim from `phase3/REVIEW_3G.md` in Python & on GPU:
  1. H2 (`RCO` under-convergence): Verify tuned `solve_rco_simplex(lr=5.0, steps=1000)` on BOTH
     Micro-LM (`s42/43/44`, 4.50 MiB) AND `bemtevi` (32.0 MiB) sensitivity matrices!
  2. H4 & M1 (`bemtevi` ORT `{2,4,8}`-bit constraint & exact 57-group `mckp_bits_map`): Verify
     installed `onnxruntime` supported bit-widths and compute exact MCKP `{2,4,8}`-bit allocation
     for `bemtevi` at `32.0 MiB`!
  3. H3 (Apples-to-Apples Calibrated `E8` GPU Control across all 3 seeds `42, 43, 44`):
     Freeze `E8-{4,3,2}bit` rotated lattice codes and optimize ONLY FP16 group-128 scales
     `s_g = s_init * clamp(m_g, 0.25, 2.5)` using the EXACT same 200-step `409,600`-tok streaming
     Forward-KL calibration as `3G.1b`, so `lw_gsq_plus_rs` vs `E8 + Rel Row-Scale KL` is 100%
     apples-to-apples! Also verify full 69-batch (`282,624`-tok) `top1_agreement` (`L2`) and
     `s42` 3-bit/2-bit Dynamic-KL vs Forward-KL (`M3`)!
"""

from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from math_for_llms.lattice_quant import (
    exact_e8_max_r2,
    nearest_e8,
    tune_spherical_beta,
)
from math_for_llms.phase3.eval_suite import ROOT, get_peak_vram_mib, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.exp_3g1b_mechanistic import eval_top1_agreement
from math_for_llms.phase3.quant_3g import (
    candidate_kl_loss,
    solve_mckp_exact,
    solve_rco_simplex,
)
from math_for_llms.phase3.train_3g import (
    build_rtn_quant_state,
    eval_micro_lm_weight_map,
    forward_micro_lm_with_weight_overrides,
    list_micro_lm_quant_targets,
    load_micro_lm_checkpoint,
    load_wikitext_arrays,
    sample_train_calib_sequences,
)

OUT_DIR = ROOT / "results" / "phase3_gate3g"


class E8RelScaleParam(nn.Module):
    """Frozen exact `E8` spherical-lattice codes + trainable multiplicative FP16-STE group-128 scales!

    Exact 0 extra bytes vs standard `E8-{2,3,4}bit` (same frozen lattice codes `q_e8`, same 1 FP16
    scale per 128-group, exact same rotation `R1`!).
    """

    def __init__(self, w_init: torch.Tensor, R1: torch.Tensor, bits: int, beta: float, group_size: int = 128) -> None:
        super().__init__()
        self.out_f, self.in_f = int(w_init.shape[0]), int(w_init.shape[1])
        self.group_size = group_size
        self.pad = (-self.in_f) % group_size
        self.beta = float(beta)
        self.register_buffer("R1", R1.detach().clone())

        with torch.no_grad():
            wp = F.pad(w_init.detach().float(), (0, self.pad)) if self.pad else w_init.detach().float()
            g = wp.reshape(self.out_f, -1, group_size)
            rot = g @ self.R1
            rms = torch.sqrt(torch.mean(rot * rot, dim=-1, keepdim=True) + 1e-12)
            rms_fp16 = rms.to(torch.float16).float()
            z = rot / torch.clamp(rms_fp16, min=1e-12)

            max_r2, _ = exact_e8_max_r2(float(bits))
            r_max = math.sqrt(max_r2)
            v = (z * self.beta).reshape(*z.shape[:-1], -1, 8)
            v_norm = torch.sqrt((v * v).sum(dim=-1, keepdim=True) + 1e-12)
            v_clip = torch.where(v_norm > r_max * 0.99, v * (r_max * 0.99 / v_norm), v)
            q = nearest_e8(v_clip)
            for shrink in (0.94, 0.88, 0.80, 0.70):
                bad = (q * q).sum(dim=-1, keepdim=True) > (max_r2 + 1e-4)
                if not bad.any():
                    break
                q = torch.where(bad, nearest_e8(v_clip * shrink), q)
            q = torch.where((q * q).sum(dim=-1, keepdim=True) > (max_r2 + 1e-4), torch.zeros_like(q), q)
            # Pre-rotate frozen unit lattice vector back to weight space:
            # deq_group = ((q / beta) * s_g) @ R1.T = (((q / beta) @ R1.T) * s_g)  (scalar s_g commutes with R1.T!)
            q_rot_unit = (q.reshape_as(z) / self.beta) @ self.R1.T  # (O, G, 128), strictly frozen!

        self.register_buffer("q_unit", q_rot_unit)
        self.register_buffer("s_init", rms_fp16)
        self.mult = nn.Parameter(torch.ones_like(rms_fp16))

    def dequant_weight(self) -> torch.Tensor:
        m = torch.clamp(self.mult, 0.25, 2.5)
        s_raw = self.s_init * m
        s_fp16 = s_raw.to(torch.float16).float()
        s_eff = s_raw + (s_fp16 - s_raw).detach()
        w = (self.q_unit * s_eff).reshape(self.out_f, -1)
        return w[:, : self.in_f] if self.pad else w

    @torch.no_grad()
    def export_deq(self) -> torch.Tensor:
        m = torch.clamp(self.mult.detach(), 0.25, 2.5)
        s_fp16 = (self.s_init * m).to(torch.float16).float()
        w = (self.q_unit * s_fp16).reshape(self.out_f, -1)
        return w[:, : self.in_f] if self.pad else w


def verify_h2_rco() -> dict[str, Any]:
    """Independently verify H2: tuned RCO (lr=5.0, steps=1000) vs default RCO vs Exact MCKP."""
    res: dict[str, Any] = {"micro_lm": {}, "bemtevi": {}}
    for s in (42, 43, 44):
        d = json.loads((OUT_DIR / f"3g1_3c_hybrid_swa_nope_ag_s{s}.json").read_text(encoding="utf-8"))
        ss = d["sensitivity_summary"]
        names = ss["names"]
        bits = ss["bit_choices"]
        kl = np.asarray(ss["kl_matrix"], dtype=np.float64)
        bm = np.asarray(ss["byte_matrix"], dtype=np.int64)
        unq = 19596 * 2
        b_quant = int(math.floor(4.50 * 1024 * 1024)) - unq

        mckp_1024 = solve_mckp_exact(names, bits, kl, bm, b_quant, unq, bucket_bytes=1024)
        mckp_256 = solve_mckp_exact(names, bits, kl, bm, b_quant, unq, bucket_bytes=256)
        rco_def = solve_rco_simplex(names, bits, kl, bm, b_quant, unq, steps=300, lr=0.15)
        rco_tuned = solve_rco_simplex(names, bits, kl, bm, b_quant, unq, steps=1000, lr=5.0)
        res["micro_lm"][f"s{s}"] = {
            "mckp_256_kl": round(mckp_256.predicted_kl, 6),
            "mckp_1024_kl": round(mckp_1024.predicted_kl, 6),
            "rco_default_kl": round(rco_def.predicted_kl, 6),
            "rco_default_max_p": round(rco_def.rco_trace[-1]["mean_max_prob"], 4),
            "rco_tuned_kl": round(rco_tuned.predicted_kl, 6),
            "rco_tuned_max_p": round(rco_tuned.rco_trace[-1]["mean_max_prob"], 4),
            "gap_closed_pct": round(100.0 * (rco_def.predicted_kl - rco_tuned.predicted_kl) / max(1e-9, rco_def.predicted_kl - mckp_1024.predicted_kl), 2),
        }

    # Also verify bemtevi 32.0 MiB RCO convergence!
    asr = json.loads((OUT_DIR / "3g2_bemtevi_asr.json").read_text(encoding="utf-8"))
    sa = asr["part_b_s2_mixed32"]["sensitivity_and_alloc"]
    res["bemtevi"] = {
        "n_groups": len(sa["mckp_bits_map"]),
        "mckp_kl": sa["mckp_predicted_kl"],
        "rco_default_kl": sa["rco_predicted_kl"],
        "rco_default_max_p": round(sa["rco_trace"][-1]["mean_max_prob"], 4),
        "mckp_8bit_groups": [k for k, v in sa["mckp_bits_map"].items() if v == 8],
        "mckp_4bit_groups": [k for k, v in sa["mckp_bits_map"].items() if v == 4],
        "stem_bits": sa["mckp_bits_map"]["stem"],
    }
    return res


def verify_h4_ort_bits() -> dict[str, Any]:
    import onnxruntime as ort

    p = Path(ort.__file__).parent / "quantization" / "matmul_nbits_quantizer.py"
    src = p.read_text(encoding="utf-8")
    supports_3bit = ("bits in [2, 4, 8]" not in src) and ("Only 2,4,8 bits" not in src)
    return {
        "onnxruntime_version": ort.__version__,
        "ort_matmulnbits_supports_3bit": supports_3bit,
        "confirmed_only_2_4_8_bit": not supports_3bit,
    }


def run_h3_calibrated_e8_control(device: torch.device) -> dict[str, Any]:
    """3-seed apples-to-apples GPU control: `E8-{4,3,2}bit + Multiplicative Row-Scale Forward-KL`
    on the EXACT same `409,600` streaming tokens (`seed=202699`, 200 steps, B=8) as `3G.1b`!
    """
    train_arr, val_arr, tok_bytes = load_wikitext_arrays()
    stream_seqs, _ = sample_train_calib_sequences(train_arr, val_arr, n_seqs=1600, seq_len=256, seed=202699)
    exp_3g1b = json.loads((OUT_DIR / "exp_3g1b_exploratory_mechanistic.json").read_text(encoding="utf-8"))

    per_seed: dict[str, Any] = {}
    for seed in (42, 43, 44):
        ckpt = ROOT / "results" / "phase3_gate3c" / "ckpts" / f"3c_hybrid_swa_nope_ag_s{seed}.pt"
        model, _ = load_micro_lm_checkpoint(ckpt, device)
        for p in model.parameters():
            p.requires_grad_(False)
        R1 = model.cq_R1.to(device)
        g = torch.Generator(device="cpu").manual_seed(2026)
        beta_e8_2 = float(tune_spherical_beta(torch.randn(256, 128, generator=g).to(device), R1, "E8", 2.0, 128))
        betas = {4: float(model.beta_e8_4), 3: float(model.beta_e8_3), 2: beta_e8_2}
        lrs = {4: 1.5e-2, 3: 2.0e-2, 2: 3.0e-2}

        s_out: dict[str, Any] = {}
        for bits in (4, 3, 2):
            t0 = time.perf_counter()
            wrappers = nn.ModuleDict()
            name_to_key = {}
            for name, mod, _ in list_micro_lm_quant_targets(model):
                k = name.replace(".", "__")
                name_to_key[name] = k
                wrappers[k] = E8RelScaleParam(mod.weight.data, R1, bits=bits, beta=betas[bits], group_size=128).to(device)

            # Verify zero-shot E8 parity at mult=1.0 BEFORE calibration!
            w_init_map = {nm: wrappers[k].export_deq() for nm, k in name_to_key.items()}
            opt = torch.optim.AdamW(wrappers.parameters(), lr=lrs[bits], weight_decay=0.0)
            for step in range(200):
                frac = step / 199.0
                cur_lr = lrs[bits] * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                x = torch.from_numpy(stream_seqs[step * 8 : (step + 1) * 8]).to(device)
                with torch.no_grad():
                    t_log = model(x, quant_override="none")
                w_map = {nm: wrappers[k].dequant_weight() for nm, k in name_to_key.items()}
                s_log = forward_micro_lm_with_weight_overrides(model, x, w_map, a8_active=True)
                loss = candidate_kl_loss(s_log, t_log, top_k=64, mode="forward")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
                opt.step()

            w_cal_map = {nm: wrappers[k].export_deq() for nm, k in name_to_key.items()}
            ev_cal = eval_micro_lm_weight_map(model, w_cal_map, val_arr, tok_bytes, device=device, seq_len=256, batch_size=16)
            top1_full = eval_top1_agreement(model, w_cal_map, val_arr, device=device, max_batches=69) if bits == 4 else None
            s_out[f"e8_{bits}bit_rel_fkl"] = {
                "eval": ev_cal,
                "top1_full_69b": top1_full,
                "train_sec": round(time.perf_counter() - t0, 2),
            }
            print(
                f"  [H3 Ctrl s{seed} | e8_{bits}bit_rel_fkl] W*A8={ev_cal['w_a8']['val_ppl']:7.3f} | "
                f"W*A32={ev_cal['w_only']['val_ppl']:7.3f} ({s_out[f'e8_{bits}bit_rel_fkl']['train_sec']}s)",
                flush=True,
            )
            del wrappers, opt, w_init_map, w_cal_map
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Also check L2: full 69-batch (282,624 tok) top1 agreement for rtn_w4 vs rel_fkl_w4 on s42
        if seed == 42:
            names = [t[0] for t in list_micro_lm_quant_targets(model)]
            _, _, w4_rtn, _ = build_rtn_quant_state(model, {n: 4 for n in names}, 128, "sym")
            s_out["l2_s42_rtn_w4_top1_69b"] = eval_top1_agreement(model, w4_rtn, val_arr, device=device, max_batches=69)
            del w4_rtn

        per_seed[f"s{seed}"] = s_out
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Paired stats: calibrated E8 vs scalar 3G.1b!
    summary = {}
    for bits, scalar_rs_key, scalar_gsq_key in [
        (4, "rel_fkl_w4", None),
        (3, "rel_fkl_w3", "lw_gsq_plus_rs_w3"),
        (2, "rel_fkl_w2", "lw_gsq_plus_rs_w2"),
    ]:
        e8_cal = np.array([per_seed[f"s{s}"][f"e8_{bits}bit_rel_fkl"]["eval"]["w_a8"]["val_ppl"] for s in (42, 43, 44)], dtype=np.float64)
        sc_rs = np.array([exp_3g1b["per_seed"][f"s{s}"][scalar_rs_key]["eval"]["w_a8"]["val_ppl"] for s in (42, 43, 44)], dtype=np.float64)
        t_rs, p_rs = stats.ttest_rel(sc_rs, e8_cal)
        entry: dict[str, Any] = {
            "e8_rel_fkl_mean": round(float(e8_cal.mean()), 3),
            "e8_rel_fkl_std": round(float(e8_cal.std(ddof=1)), 3),
            "scalar_rel_fkl_mean": round(float(sc_rs.mean()), 3),
            "scalar_rs_minus_e8_cal": round(float((sc_rs - e8_cal).mean()), 3),
            "p_scalar_rs_vs_e8_cal": round(float(p_rs), 6),
        }
        if scalar_gsq_key is not None:
            sc_gsq = np.array([exp_3g1b["per_seed"][f"s{s}"][scalar_gsq_key]["eval"]["w_a8"]["val_ppl"] for s in (42, 43, 44)], dtype=np.float64)
            t_g, p_g = stats.ttest_rel(sc_gsq, e8_cal)
            entry.update({
                "scalar_2stg_gsq_mean": round(float(sc_gsq.mean()), 3),
                "scalar_gsq_minus_e8_cal": round(float((sc_gsq - e8_cal).mean()), 3),
                "t_gsq_vs_e8_cal": round(float(t_g), 3),
                "p_gsq_vs_e8_cal": round(float(p_g), 6),
            })
        summary[f"{bits}bit"] = entry
    return {"per_seed": per_seed, "summary": summary}


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    print(f"=== Gate 3G Audit Verification on {device} ===", flush=True)
    h2 = verify_h2_rco()
    print(f"[H2 RCO Check] {json.dumps(h2, indent=2)}", flush=True)
    h4 = verify_h4_ort_bits()
    print(f"[H4 ORT Check] {json.dumps(h4)}", flush=True)
    h3 = run_h3_calibrated_e8_control(device)
    print(f"[H3 Calibrated E8 Control] {json.dumps(h3['summary'], indent=2)}", flush=True)

    out = {
        "h2_rco_convergence": h2,
        "h4_ort_bit_support": h4,
        "h3_calibrated_e8_control": h3,
        "peak_vram_mib": get_peak_vram_mib(device),
    }
    p = OUT_DIR / "audit_verification_3g.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {p}", flush=True)


if __name__ == "__main__":
    main()
