"""Suite 1: Strictly Fixed-Rate Quantization Geometry Benchmark on Gaussian & Real Whistle PT-BR.

Revised after independent peer review:
- A2 Hexagonal uses EXACT nearest-codeword lookup in the exact 16 / 64 / 256 codebook
  (ZERO bit-budget overflow; strictly <= 2^(2b) codewords).
- Includes fair non-strawman baselines at EVERY bit-width:
    * Full-range asymmetric Uniform-INT4/3/2 (uses all 2^b levels, +0.25 bpw min+scale)
    * 1D Gaussian Lloyd-Max 4/3/2-bit (+0.125 bpw FP16 scale)
- Compares rotations head-to-head on BOTH Gaussian and Whistle PT-BR weights:
    * Plain Sylvester Hadamard H_128
    * Single-stage Rudin-Shapiro R1 = diag(s_RS) @ H_128 (1 WHT, 0 extra multiplies)
    * Single-stage Random-Sign R_rand = diag(s_rand) @ H_128 (QuIP#/QuaRot family)
    * 2-stage deterministic RHT R2 = D1*H*D2*H
- Evaluates end-to-end ASR teacher-forced NLL on the FULL 385-clip FLEURS-val split
  (`val.jsonl`, zero overlap with `fleurs_test.jsonl`), weight-only quantization with FP activations.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    LLOYD_MAX_16,
    double_rht_matrix,
    exact_a2_codebook,
    exact_d4_max_r2,
    exact_e8_max_r2,
    quantize_cq_scalar,
    quantize_lloyd_max_1d,
    quantize_spherical_lattice,
    quantize_uniform,
    random_sign_hadamard,
    single_rs_hadamard,
    tune_spherical_beta,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHISTLE_ROOT = Path(r"C:\Users\marce\projects\explorations\whistle-ptbr")
DEFAULT_OUT = ROOT / "results" / "suite1_whistle_quant_fixedrate.json"


def snr_db(x: torch.Tensor, q: torch.Tensor) -> float:
    sig = float((x.float() ** 2).sum().item())
    err = float(((x.float() - q.float()) ** 2).sum().item())
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


def load_v5_soup_state(whistle_root: Path) -> dict[str, torch.Tensor]:
    p4 = whistle_root / "runs" / "v4_parakeet" / "best_full.pt"
    p5 = whistle_root / "runs" / "v5_cooldown" / "last_full.pt"
    sd4 = torch.load(p4, map_location="cpu", weights_only=True)
    sd5 = torch.load(p5, map_location="cpu", weights_only=True)
    return {
        k: (0.35 * sd4[k].float() + 0.65 * sd5[k].float() if sd4[k].is_floating_point() else sd4[k].clone())
        for k in sd4
    }


def extract_quant_tensors(sd: dict[str, torch.Tensor], is_quant_fn, red2_fn) -> list[tuple[str, torch.Tensor, bool]]:
    out = []
    for k, v in sd.items():
        if not k.startswith("full_params."):
            continue
        path = k[len("full_params."):].replace("__", "/")
        if is_quant_fn(path, v.ndim):
            red2 = red2_fn(path)
            t = v.transpose(-1, -2).contiguous() if red2 else v.contiguous()
            out.append((path, t.float(), red2))
    if "vocab_rows" in sd:
        out.append(("vocab_rows_ptbr", sd["vocab_rows"].float().contiguous(), False))
    return out


def eval_weight_quantizer(tensors, quant_fn, device: torch.device) -> dict:
    tot_sig, tot_err, tot_elems, tot_bits = 0.0, 0.0, 0, 0.0
    t0 = time.perf_counter()
    for _, t_cpu, _ in tensors:
        w = t_cpu.to(device)
        q, bpw = quant_fn(w)
        tot_sig += float((w * w).sum().item())
        tot_err += float(((w - q) ** 2).sum().item())
        n = w.numel()
        tot_elems += n
        tot_bits += bpw * n
    dt = time.perf_counter() - t0
    snr = 10.0 * math.log10(max(tot_sig, 1e-12) / max(tot_err, 1e-12))
    avg_bpw = tot_bits / tot_elems
    est_mb = (tot_elems * avg_bpw / 8.0) / (1024 * 1024)
    return {
        "total_weights": tot_elems,
        "fixed_bpw": round(avg_bpw, 4),
        "snr_db": round(snr, 4),
        "rel_rmse_pct": round(100.0 * math.sqrt(tot_err / max(tot_sig, 1e-12)), 4),
        "est_quant_weights_mib": round(est_mb, 2),
        "eval_sec": round(dt, 2),
    }


@torch.no_grad()
def eval_val_nll(model, base_sd, quant_fn, batches, device: torch.device, is_quant_fn, red2_fn) -> float:
    model.load_state_dict(base_sd, strict=True)
    if quant_fn is not None:
        for k, param in model.named_parameters():
            if k == "vocab_rows":
                q, _ = quant_fn(param.data)
                param.data.copy_(q)
            elif k.startswith("full_params."):
                path = k[len("full_params."):].replace("__", "/")
                if is_quant_fn(path, param.ndim):
                    red2 = red2_fn(path)
                    if red2:
                        q, _ = quant_fn(param.data.transpose(-1, -2).contiguous())
                        param.data.copy_(q.transpose(-1, -2))
                    else:
                        q, _ = quant_fn(param.data)
                        param.data.copy_(q)
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for wav, wav_len, tokens in batches:
        wav, wav_len, tokens = wav.to(device), wav_len.to(device), tokens.to(device)
        logits = model(wav, wav_len, tokens[:, :-1], quant=False)
        targets = tokens[:, 1:]
        mask = targets != 0
        mask[:, :1] = False
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        tot_loss += float((loss.reshape_as(targets) * mask.float()).sum().item())
        tot_tok += int(mask.sum().item())
    return tot_loss / max(1, tot_tok)


def load_val_batches(whistle_root: Path, tok, tuned_cfg, split_file: str = "val.jsonl", batch_size: int = 8):
    manifest = whistle_root / "data" / split_file
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    batches = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        wavs, wlens, toks = [], [], []
        for r in chunk:
            ap = Path(r["audio"])
            if not ap.is_absolute():
                c1 = whistle_root / "data" / ap
                c2 = whistle_root / ap
                ap = c1 if c1.exists() else c2
            audio, _ = sf.read(str(ap), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=-1)
            audio = audio[: 16000 * 25]
            wavs.append(torch.from_numpy(audio))
            wlens.append(len(audio))
            ids = [tuned_cfg.bos, tuned_cfg.tag("pt"), *tok.encode(r["text"]), tuned_cfg.eos]
            toks.append(torch.tensor(ids, dtype=torch.long))
        max_w = max(wlens)
        max_t = max(len(t) for t in toks)
        W = torch.zeros((len(chunk), max_w), dtype=torch.float32)
        T = torch.zeros((len(chunk), max_t), dtype=torch.long)
        for j, (w, t) in enumerate(zip(wavs, toks)):
            W[j, : len(w)] = w
            T[j, : len(t)] = t
        batches.append((W, torch.tensor(wlens, dtype=torch.long), T))
    print(f"[Suite 1] Loaded {len(rows)} clips from {split_file} ({len(batches)} batches)", flush=True)
    return batches, len(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--whistle-root", type=str, default=str(DEFAULT_WHISTLE_ROOT))
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--gaussian-only", action="store_true")
    args = p.parse_args()

    whistle_root = Path(args.whistle_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build Sylvester H_128
    from math_for_llms.models import _hadamard_matrix
    H = torch.from_numpy(_hadamard_matrix(128)).to(device)
    R1 = single_rs_hadamard(H)
    R_rand = random_sign_hadamard(H, seed=2026)
    R2 = double_rht_matrix(H)

    print("=== Exact Fixed-Rate Lattice Shell Capacities (ZERO Bit-Budget Overflow!) ===", flush=True)
    shell_meta = {}
    for b in (2.0, 3.0, 4.0):
        a2_n = exact_a2_codebook(b, device).shape[0]
        r2_d4, cnt_d4 = exact_d4_max_r2(b)
        r2_e8, cnt_e8 = exact_e8_max_r2(b)
        shell_meta[f"{int(b)}bit"] = {
            "A2_points": a2_n, "A2_cap": int(2 ** (2 * b)),
            "D4_max_r2": r2_d4, "D4_points": cnt_d4, "D4_cap": int(2 ** (4 * b)),
            "E8_max_r2": r2_e8, "E8_points": cnt_e8, "E8_cap": int(2 ** (8 * b)),
        }
        print(
            f"  {int(b)}-bit | A2: {a2_n}/{int(2**(2*b))} | D4: r2<={int(r2_d4):3d} ({cnt_d4:,}/{int(2**(4*b)):,}) "
            f"| E8: r2<={int(r2_e8):3d} ({cnt_e8:,}/{int(2**(8*b)):,})",
            flush=True,
        )

    # Calibrate betas strictly on isotropic Gaussian (zero overfitting to Whistle!)
    torch.manual_seed(42)
    gauss_cal = torch.randn((512, 128), device=device)
    betas = {}
    for lat in ("A2", "D4", "E8"):
        for b in (2.0, 3.0, 4.0):
            betas[(lat, b)] = round(tune_spherical_beta(gauss_cal, R1, lat, b), 4)
    print(f"  Calibrated betas: {betas}", flush=True)

    # Part A: Pure Isotropic Gaussian (4096 x 128) + DC-offset Stress Test (offset = 1.0 * rms)
    print("\n=== PART A: Isotropic Gaussian (4096x128) & DC-Offset Stress Test ===", flush=True)
    gauss_big = torch.randn((4096, 128), device=device)
    gauss_dc = torch.randn((2048, 128), device=device) + 1.0  # 1.0 * rms DC offset

    gauss_specs = [
        ("Uniform-INT4 (asym, 4.250 bpw)",   lambda w: quantize_uniform(w, bits=4)),
        ("1D Lloyd-Max 4b (Plain H)",        lambda w: quantize_lloyd_max_1d(w, H, bits=4)),
        ("1D Lloyd-Max 4b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1, bits=4)),
        ("1D Lloyd-Max 4b (Rand1 D_r*H)",    lambda w: quantize_lloyd_max_1d(w, R_rand, bits=4)),
        ("1D Lloyd-Max 4b (R2 double-RHT)",  lambda w: quantize_lloyd_max_1d(w, R2, bits=4)),
        ("A2 Hexagonal 4b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1, "A2", 4.0, betas[("A2", 4.0)])),
        ("D4 Lattice 4b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "D4", 4.0, betas[("D4", 4.0)])),
        ("E8 Lattice 4b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "E8", 4.0, betas[("E8", 4.0)])),
        ("Uniform-INT3 (asym, 3.250 bpw)",   lambda w: quantize_uniform(w, bits=3)),
        ("1D Lloyd-Max 3b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1, bits=3)),
        ("A2 Hexagonal 3b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1, "A2", 3.0, betas[("A2", 3.0)])),
        ("D4 Lattice 3b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "D4", 3.0, betas[("D4", 3.0)])),
        ("E8 Lattice 3b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "E8", 3.0, betas[("E8", 3.0)])),
        ("Uniform-INT2 (asym, 2.250 bpw)",   lambda w: quantize_uniform(w, bits=2)),
        ("1D Lloyd-Max 2b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1, bits=2)),
        ("A2 Hexagonal 2b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1, "A2", 2.0, betas[("A2", 2.0)])),
        ("D4 Lattice 2b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "D4", 2.0, betas[("D4", 2.0)])),
        ("E8 Lattice 2b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "E8", 2.0, betas[("E8", 2.0)])),
    ]
    gauss_results = []
    for name, qfn in gauss_specs:
        q, bpw = qfn(gauss_big)
        q_dc, _ = qfn(gauss_dc)
        s_iso = snr_db(gauss_big, q)
        s_dc = snr_db(gauss_dc, q_dc)
        gauss_results.append({
            "method": name, "fixed_bpw": round(bpw, 4),
            "iso_snr_db": round(s_iso, 3), "dc1_snr_db": round(s_dc, 3),
        })
        print(f"  {name:34s} | bpw={bpw:.3f} | Iso SNR={s_iso:6.2f} dB | DC+1.0 SNR={s_dc:6.2f} dB", flush=True)

    whistle_results = []
    val_clips = 0
    if not args.gaussian_only and (whistle_root / "src").exists():
        sys.path.insert(0, str(whistle_root / "src"))
        from cactus.model import whistle_finetune as wf
        from whistle_ptbr.whistle_torch import WhistleTorchLoRA, _is_quant_key, _reduces_second_last_key

        print("\n=== PART B & C: Real Whistle PT-BR v5_soup (54.9M weights) + FULL FLEURS-val (385 clips, weight-only) ===", flush=True)
        sd = load_v5_soup_state(whistle_root)
        # Note: Whistle v5_soup was CQ4-QAT trained with plain H_128!
        H_w = sd["cq_H"].float().to(device)
        cb_w = sd["cq_cb"].float().to(device)
        R1_w = single_rs_hadamard(H_w)
        R_rand_w = random_sign_hadamard(H_w, seed=2026)
        R2_w = double_rht_matrix(H_w)
        tensors = extract_quant_tensors(sd, _is_quant_key, _reduces_second_last_key)

        base_params, base_cfg = wf.load_base(wf.DEFAULT_BASE)
        tokens_list = wf.read_tokens(str(whistle_root / "pt_tokens.txt"))
        pieces = wf.token_pieces(wf.WhistleTokenizer().sp, tokens_list)
        languages = tuple(base_cfg.languages) + ("pt",)
        tok = wf.WhistleTokenizer(pieces, languages)
        tuned_cfg = replace(base_cfg, text=tok.text, languages=languages)
        init_rows = wf.initial_rows(base_params["embedding"]["embedding"], base_cfg, tok)

        model = WhistleTorchLoRA(
            base_params=base_params, base_cfg=base_cfg, tuned_cfg=tuned_cfg,
            lora_paths=[], lora_rank=16, lora_alpha=32.0,
            init_rows=init_rows, n_new_pieces=len(pieces), full_finetune=True,
        ).to(device)
        val_batches, val_clips = load_val_batches(whistle_root, tok, tuned_cfg, split_file="val.jsonl", batch_size=8)

        fp32_nll = eval_val_nll(model, sd, None, val_batches, device, _is_quant_key, _reduces_second_last_key)
        print(f"  {'FP32 Unquantized (Oracle)':34s} | bpw=32.00 | SNR=   inf dB | val NLL={fp32_nll:.5f} (d=+0.00000)", flush=True)
        whistle_results.append({
            "method": "FP32 Unquantized (Oracle)", "fixed_bpw": 32.0, "snr_db": None,
            "val_nll": round(fp32_nll, 5), "delta_nll": 0.0, "est_quant_weights_mib": 209.49,
        })

        whistle_specs = [
            ("Uniform-INT4 (asym, 4.250 bpw)",   lambda w: quantize_uniform(w, bits=4)),
            ("Whistle-CQ4 (Plain H, QAT-match)", lambda w: quantize_cq_scalar(w, cb_w, H_w)),
            ("1D Lloyd-Max 4b (RS1 D*H)",        lambda w: quantize_cq_scalar(w, cb_w, R1_w)),
            ("1D Lloyd-Max 4b (Rand1 D_r*H)",    lambda w: quantize_cq_scalar(w, cb_w, R_rand_w)),
            ("1D Lloyd-Max 4b (R2 double-RHT)",  lambda w: quantize_cq_scalar(w, cb_w, R2_w)),
            ("A2 Hexagonal 4b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1_w, "A2", 4.0, betas[("A2", 4.0)])),
            ("D4 Lattice 4b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1_w, "D4", 4.0, betas[("D4", 4.0)])),
            ("E8 Lattice 4b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1_w, "E8", 4.0, betas[("E8", 4.0)])),
            ("Uniform-INT3 (asym, 3.250 bpw)",   lambda w: quantize_uniform(w, bits=3)),
            ("1D Lloyd-Max 3b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1_w, bits=3)),
            ("A2 Hexagonal 3b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1_w, "A2", 3.0, betas[("A2", 3.0)])),
            ("D4 Lattice 3b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1_w, "D4", 3.0, betas[("D4", 3.0)])),
            ("E8 Lattice 3b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1_w, "E8", 3.0, betas[("E8", 3.0)])),
            ("Uniform-INT2 (asym, 2.250 bpw)",   lambda w: quantize_uniform(w, bits=2)),
            ("1D Lloyd-Max 2b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1_w, bits=2)),
            ("A2 Hexagonal 2b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1_w, "A2", 2.0, betas[("A2", 2.0)])),
            ("D4 Lattice 2b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1_w, "D4", 2.0, betas[("D4", 2.0)])),
            ("E8 Lattice 2b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1_w, "E8", 2.0, betas[("E8", 2.0)])),
        ]
        for name, qfn in whistle_specs:
            wres = eval_weight_quantizer(tensors, qfn, device)
            nll = eval_val_nll(model, sd, qfn, val_batches, device, _is_quant_key, _reduces_second_last_key)
            delta = nll - fp32_nll
            wres["method"] = name
            wres["val_nll"] = round(nll, 5)
            wres["delta_nll"] = round(delta, 5)
            whistle_results.append(wres)
            print(
                f"  {name:34s} | bpw={wres['fixed_bpw']:.3f} | SNR={wres['snr_db']:6.2f} dB "
                f"| est={wres['est_quant_weights_mib']:5.2f} MiB | val NLL={nll:.5f} (d={delta:+.5f})",
                flush=True,
            )

    payload = {
        "protocol": {
            "val_split": "val.jsonl (FLEURS-val, zero overlap with fleurs_test.jsonl)",
            "val_clips": val_clips,
            "activations": "FP32 (weight-only quantization comparison)",
            "a2_fixed_rate_verified": "Exact nearest-codeword in exact 16/64/256 codebook (zero overflow)",
        },
        "shell_capacities": shell_meta,
        "betas": {f"{k[0]}_{k[1]}": v for k, v in betas.items()},
        "gaussian_fixed_rate": gauss_results,
        "whistle_fixed_rate": whistle_results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Suite 1] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
