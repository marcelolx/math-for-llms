# Math for Small LLMs: Peer-Reviewed Experimental Report

> **Interactive Blog & Charts:** [marcelolx.github.io/math-for-llms](https://marcelolx.github.io/math-for-llms/)  
> **All code & raw JSON results live in this repository:** [`src/math_for_llms/`](src/math_for_llms/) and [`results/`](results/).  
> **Hardware:** Single NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing TU117, pure FP32) + Intel i7-7700K CPU.

---

## Executive Summary (After Independent Peer Review & Controlled Revisions)

We benchmarked quantization geometry, optimizer preconditioning, residual stream mixers, and hyperspherical normalization across three controlled suites:
1. **Suite 1 — Fixed-Rate Quantization Geometry** on isotropic Gaussian, a `DC+1.0` stress test, and all **54.9M** quantized weights of `whistle-ptbr` (evaluated on the full **385-clip FLEURS-val** split `val.jsonl`, zero overlap with `fleurs_test.jsonl`, weight-only quantization with FP32 activations).
2. **Suite 2 v2 — 43 Controlled Micro-LM Runs** (`12.59M` dense SwiGLU and `5.57M` `WhistleHadamardMLP`, WikiText-103 8k BPE, `12.29M` training tokens / 1,500 steps each, evaluated on the **full 282,624-token `val.bin` split**, 3 seeds on all primary comparisons).
3. **Suite 3 — Controlled ASR Transfer on `whistle-ptbr`** (28.10 MiB on-device `.cact`), comparing 2,800 steps of **Hybrid Muon** against an **AdamW+EMA continuation control** with matched data, schedule, EMA, and selection from `v5_soup`, evaluated back-to-back in a single unified `cactus.transcribe()` CPU run with **10,000-resample cluster-level paired bootstrap 95% CIs**.

### Five Verified Findings (Including Honest Negative Results)

| # | Finding | Quantitative Result | Reproducible Artifact |
|---|---|---|---|
| **1** | **Hybrid Muon beats the strongest AdamW in our 3-LR sweep by −21.8% on Micro-LMs** | `12.59M` SwiGLU (3 seeds): untuned AdamW `74.98` → best swept AdamW (`lr=3e-3` + `QK-Norm` + `1/√(2L)`) **`55.64 ± 3.21`** → **Muon + QK-Norm `43.52 ± 0.24 PPL`** (−21.8%, 13× lower seed std). *(Note: `lr=1.5e-3` + `QK-Norm` + `1/√(2L)` was not separately swept.)* | [`results/suite2_v2/summary_v2.json`](results/suite2_v2/summary_v2.json) |
| **2** | **Hybrid Muon transfers to Whistle PT-BR (`p = 0.0018` vs matched AdamW+EMA; `17.33%` after full epoch)** | Unified native Cactus eval: `v5_soup` `19.01%` → matched-protocol `v6_adamw_ctrl` `19.03%` (`+0.01 pp, p=0.914` ns) → `v6_muon_qat` `18.54%` (**−0.49 pp vs AdamW**, CI `[−0.80, −0.17]`, **`p = 0.0018`** on 346 FLEURS clusters) → full 622h epoch **`v7_muon_full` `17.33%`** (**−1.68 pp** vs `v5_soup`, **`p < 0.0001`**; FLEURS Spk `22.04%`, **−1.89 pp**, **`p < 0.0001`**; 4-bench mean `22.63%`). | [`results/suite3_paired_bootstrap.json`](results/suite3_paired_bootstrap.json), [`results/suite3_v7_paired_bootstrap.json`](results/suite3_v7_paired_bootstrap.json) |
| **3** | **Single-stage Rudin-Shapiro `D·H` eliminates 90% of plain-`H` CQ4 DC-clipping collapse at zero extra multiplies** | 3-seed `5.57M` `HadamardMLP` + Muon (`FP 55.92 ± 0.75`): plain `H` spikes to **`74.48 PPL`** (`+18.56`), of which **87.3%** comes from tied `tok_emb` alone (`72.12`). Single-stage `RS1 = diag(s_RS)·H` (1 WHT) drops it to **`57.79`** (matching/edging random signs `57.82` and 2-stage `R2` `57.82`), with a provable DC Walsh bound `0.125 < 0.2415` Lloyd-Max max (random signs exceed `0.2415` 58% of the time). | [`results/suite2_v2/summary_v2.json`](results/suite2_v2/summary_v2.json) |
| **4** | **Strictly fixed-rate $E_8$ achieves the highest weight SNR at 2/3/4-bit, best 2/3-bit Whistle NLL, and best 4-bit zero-shot PTQ on 100% of Micro-LMs** | Whistle 54.9M weights (`385` FLEURS-val clips, `RS1` rotation): at **2-bit** (`2.125 bpw`), $E_8$ achieves `10.17 dB` / `0.968 NLL` vs 1D Lloyd-Max `9.33 dB` / `1.166` and exact 16-pt $A_2$ `9.36 dB` / `1.429`; at **3-bit** (`3.125 bpw`), `15.71 dB` / `0.441` vs 1D Lloyd-Max `14.63 dB` / `0.461`; at **4-bit**, $E_8$ has the top weight SNR (`21.18 dB`) and beats 1D Lloyd-Max on every evaluated Micro-LM (`+0.82 dB` Gaussian SNR), though $D_4$ (`0.39455`) and asymmetric Uniform-INT4 (`0.39699`) edge $E_8$ (`0.39718`) on zero-shot 4-bit Whistle NLL. *Caveats: matched plain-H CQ4 still beats zero-shot $E_8$ on already-CQ4-QAT Whistle weights; $2^{32}$ ball indexing for 4-bit $E_8$ is not implemented here.* | [`results/suite1_whistle_quant_fixedrate.json`](results/suite1_whistle_quant_fixedrate.json) |
| **5** | **Honest negative/nuanced results: True 4-lane mHC hurts at 12.6M scale; fixed `nGPT` (core components) is competitive with tuned AdamW** | Once lane symmetry is broken (`div = 0.39–0.83`), **both** 4-lane Sinkhorn (`84.89 ± 3.73` AdamW; `44.54 ± 0.41` Muon) and Cayley $SO(4)$ (`114.56 ± 42.66` AdamW; `45.03 ± 1.22` Muon) underperform simple 1-lane residuals (`64.21 ± 1.95` / `43.52 ± 0.24`) at ~35% lower throughput. Conversely, fixing our earlier `nGPT` bugs (core components: `√d_k` temperature, per-step unit-sphere weight projection, `wd=0`) improved `nGPT+AdamW` to **`52.44 PPL`** (single seed; within 1 std of tuned AdamW `55.64 ± 3.21`, whose best seed hit `53.35`). | [`results/suite2_v2/summary_v2.json`](results/suite2_v2/summary_v2.json) |

---

## Peer-Review Audit Log (What Independent Review Caught & How We Fixed It)

Before finalizing this report, we commissioned an independent skeptical peer review (read-only CPU brute-force verification + code audit). It confirmed our lattice decoders ($A_2$, $D_4$, $E_8$ exact `0.0` excess distance vs. brute force), $D_4$/$E_8$ theta-series counts, and zero Whistle train/test leakage (`train ∩ fleurs_test = 0`), while catching **three critical bugs and three methodological gaps** — all now fixed and rerun:

1. **Retracted Cayley 4-Lane Gain (Degeneracy Bug):** In v1, identical lane copies + zero `skew`/`pre_w`/`post_w` initialization kept Cayley's skew gradient identically `0.0`, making our v1 4-lane Cayley run bit-for-bit identical to a 1-lane residual scaled by `0.5×`. In v2 ([`models.py`](src/math_for_llms/models.py)), we broke symmetry via dynamic input-dependent gating + non-zero `0.15·randn` skew init + distinct lane views, logged `lane_diagnostics`, and added explicit `standard_half` (`0.5×`) and `standard_scaled` (`1/√(2L)`) controls. Result: **both Sinkhorn and Cayley mHC underperform 1-lane residuals at 12.6M scale.**
2. **Corrected Plain-`H` Spike Mechanism & Single-Stage `D·H` Verification:** In v1, we misattributed the plain-`H` CQ4 spike on `WhistleHadamardMLP` to "Kronecker weight coherence" and tested 2-stage `R2` while showing single-stage `D·H` in our snippet. In reality, `WhistleHadamardMLP` factors are **not quantized**; instead, identity-initialized Kronecker factors + SiLU induce a residual DC component that tied `tok_emb` and attention projections absorb, which Sylvester $H_{128}$ concentrates into a single coefficient clipped at Lloyd-Max's `0.2415` ceiling. In v2, we tested **single-stage `RS1 = D·H`**, random-sign `Rand1`, and `R2` directly, plus per-tensor quantization (`tok_emb_only` vs `attn_only`), proving **87.3%** of the spike comes from `tok_emb` and single-stage `D·H` removes **90.0%** of it.
3. **Fixed $A_2$ Bit-Budget Overflow:** In v1, `exact_a2_codebook` split a boundary shell so `quantize_spherical_lattice` accepted 19 codepoints (`2.124 bpw`) at 2-bit instead of 16, unfairly inflating $A_2$ above $E_8$. In v2 ([`lattice_quant.py`](src/math_for_llms/lattice_quant.py)), $A_2$ uses exact nearest-codeword lookup over the exact `16 / 64 / 256` codebook (verified zero overflow; note the partial outer shell is filled by `atan2` angle order, leaving a slight centroid asymmetry at 2-bit) alongside fair asymmetric `Uniform` and 1D Lloyd-Max 2/3/4-bit baselines. Result: **$E_8$ has the highest weight SNR at every bit-width (`2/3/4-bit`) and best Whistle NLL at 2- and 3-bit.**
4. **Added Suite 3 AdamW+EMA Continuation Control & Paired Bootstrap CIs:** v1 lacked an AdamW continuation control from `v5_soup` and statistical CIs, and left the EMA's `0.998^560 ≈ 32.6%` `v5_soup` weight unstated. Suite 3 now runs the exact 2,800-step `v6_adamw_ctrl` control and evaluates all three models back-to-back with 10,000-resample cluster-level paired bootstrap 95% CIs.
5. **Fixed Untuned AdamW, `nGPT` Bugs, Full Val Split & Prior-Art Citations:** Suite 2 v2 runs a full AdamW LR × branch-scale sweep (`55.64 ± 3.21` tuned AdamW vs `74.98` naive), fixes `nGPT`'s 8× SDPA temperature cancellation and adds per-step weight normalization (`wd=0`), evaluates the **full 282,624-token `val.bin`**, saves champion checkpoints, renames our custom 5-stage polynomial from `polar_express` to `staged_poly`, and cites all prior art below.

---

## Suite 1: Strictly Fixed-Rate Quantization Geometry

Reproduce Gaussian + DC stress test in ~2s: `python -m math_for_llms.eval_lattice_gaussian`  
Full Whistle PT-BR script: [`src/math_for_llms/eval_whistle_quant.py`](src/math_for_llms/eval_whistle_quant.py) → [`results/suite1_whistle_quant_fixedrate.json`](results/suite1_whistle_quant_fixedrate.json)

### Exact Fixed-Rate Codebook Capacities (Zero Entropy Coding, Zero Overflow)

| Rate | $A_2$ Exact Codebook ($\le 2^{2b}$) | $D_4$ Complete Shell ($\le 2^{4b}$) | $E_8$ Complete Shell via $E_4$ Theta Series ($\le 2^{8b}$) |
|---:|---|---|---|
| **2-bit** | `16 / 16` | $r^2 \le 8$: `169 / 256` | $r^2 \le 10$: `56,881 / 65,536` |
| **3-bit** | `64 / 64` | $r^2 \le 40$: `3,961 / 4,096` | $r^2 \le 44$: `16,702,321 / 16,777,216` |
| **4-bit** | `256 / 256` | $r^2 \le 160$: `63,121 / 65,536` | $r^2 \le 178$: `4,158,269,521 / 4,294,967,296` |

### Results: Isotropic Gaussian (`524k` weights), DC+1.0 Stress Test, and Whistle PT-BR (`54.9M` weights, Full 385-Clip FLEURS-val, Weight-Only FP32 Activations)

| Method (Group-128 Scale) | Exact bpw | Est. Weight MiB | Gaussian Iso SNR | Gaussian DC+1.0 SNR | Whistle Weight SNR | FLEURS-val NLL (385 clips) | $\Delta$ NLL vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 Unquantized (Oracle) | 32.000 | 209.49 | $\infty$ | $\infty$ | $\infty$ | `0.38144` | `0.00000` |
| **Whistle-CQ4 (Plain $H$, QAT-matched\*)** | 4.125 | 27.00 | 20.33 dB | **6.48 dB** | 20.55 dB | `0.37335` | `-0.00809`\* |
| Uniform-INT4 (asymmetric, min+scale) | 4.250 | 27.82 | 20.02 dB | 23.01 dB | 20.09 dB | `0.39699` | `+0.01555` |
| 1D Lloyd-Max 4-bit (`RS1 = D·H`) | 4.125 | 27.00 | 20.33 dB | **20.60 dB** | 20.32 dB | `0.39931` | `+0.01787` |
| 1D Lloyd-Max 4-bit (`Rand1 = D_r·H`) | 4.125 | 27.00 | 20.31 dB | 20.23 dB | 20.31 dB | `0.39964` | `+0.01820` |
| 1D Lloyd-Max 4-bit (`R2 = D1·H·D2·H`) | 4.125 | 27.00 | 20.33 dB | 20.28 dB | 20.21 dB | `0.40036` | `+0.01892` |
| $A_2$ Hexagonal 4-bit (`RS1`, exact 256 pts) | 4.125 | 27.00 | 20.02 dB | 20.66 dB | 20.04 dB | `0.40494` | `+0.02350` |
| $D_4$ Lattice 4-bit (`RS1`) | 4.125 | 27.00 | 20.43 dB | 20.76 dB | 20.42 dB | `0.39455` | `+0.01311` |
| **$E_8$ Lattice 4-bit (`RS1`)** | **4.125** | **27.00** | **21.15 dB** | **21.36 dB** | **21.18 dB** | `0.39718` | `+0.01574` |
| Uniform-INT3 (asymmetric) | 3.250 | 21.28 | 13.42 dB | 16.39 dB | 13.46 dB | `0.49516` | `+0.11372` |
| 1D Lloyd-Max 3-bit (`RS1`) | 3.125 | 20.46 | 14.71 dB | 15.01 dB | 14.63 dB | `0.46087` | `+0.07943` |
| $A_2$ Hexagonal 3-bit (`RS1`, exact 64 pts) | 3.125 | 20.46 | 14.71 dB | 15.29 dB | 14.69 dB | `0.46714` | `+0.08570` |
| $D_4$ Lattice 3-bit (`RS1`) | 3.125 | 20.46 | 15.05 dB | 15.38 dB | 15.05 dB | `0.45161` | `+0.07017` |
| **$E_8$ Lattice 3-bit (`RS1`)** | **3.125** | **20.46** | **15.71 dB** | **15.93 dB** | **15.71 dB** | **`0.44052`** | **`+0.05909`** |
| Uniform-INT2 (asymmetric) | 2.250 | 14.73 | 6.03 dB | 9.01 dB | 6.06 dB | `5.36342` | `+4.98198` |
| 1D Lloyd-Max 2-bit (`RS1`) | 2.125 | 13.91 | 9.37 dB | 9.69 dB | 9.33 dB | `1.16573` | `+0.78430` |
| $A_2$ Hexagonal 2-bit (`RS1`, exact 16 pts) | 2.125 | 13.91 | 9.37 dB | 9.91 dB | 9.36 dB | `1.42917` | `+1.04773` |
| $D_4$ Lattice 2-bit (`RS1`) | 2.125 | 13.91 | 9.05 dB | 9.42 dB | 9.09 dB | `1.42620` | `+1.04476` |
| **$E_8$ Lattice 2-bit (`RS1`)** | **2.125** | **13.91** | **10.14 dB** | **10.39 dB** | **10.17 dB** | **`0.96808`** | **`+0.58665`** |

*\*Note:* `v5_soup` was trained with plain-$H$ CQ4 QAT, so matched plain-$H$ CQ4 sits slightly below FP32 (`0.37335` vs `0.38144`), whereas all rotated quantizers (`RS1`/`Rand1`/`R2`/$A_2$/$D_4$/$E_8$) are evaluated **zero-shot** on weights never trained with those bases.  
**Hardware practicality caveat:** Conway-Sloane nearest-point decoding for $D_4$/$E_8$ is $O(1)$ per vector (with a small radial contraction fallback for rare vectors outside the spherical boundary), but fixed-rate integer indexing/unranking inside a $4.16 \times 10^9$-point 4-bit $E_8$ ball is **not** $O(1)$ and is **not** implemented in this repo; practical hardware codecs use leader/Voronoi enumeration (Conway & Sloane; Rault & Guillemot) or small LUT shells such as **QuIP# E8P** at 2-bit. Estimated MiB values above reflect theoretical fixed-rate bit budgets for the 54.9M quantized weights (excluding unquantized norms/biases).

---

## Suite 2 v2: 43 Controlled Micro-LM Runs (WikiText-103 8k BPE)

Reproduce all 43 runs: `python -m math_for_llms.run_suite2_v2 --steps 1500`  
Protocol: `dim=384`, `layers=6`, `heads=6`, `kv_heads=2`, `seq_len=256`, `batch=16 × accum=2` (`8,192 tok/step`), `1,500 steps = 12.29M tokens`, pure FP32, evaluated on the **full `282,624`-token `val.bin` split** (69 batches).

### 2A. Fair Tuned AdamW Sweep vs. Muon & Fixed `nGPT` (`12.59M` Dense SwiGLU)

| Family | Seeds | Opt / Recipe | Residual | Norm | Val PPL (FP32) | `CQ4 (H)` | `RS1 (D·H)` | `E8-4b` | `E8-3b` | Train tok/s\* |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| `01_adamw_lr1.5e3_std` | 1 | AdamW `1.5e-3` | `1.0×` | RMSNorm | `74.98` | `76.19` | `76.17` | `76.10` | `78.59` | 18,961 |
| `02_adamw_lr3e3_std` | 1 | AdamW `3.0e-3` | `1.0×` | RMSNorm | `80.60` | — | — | — | — | 18,531 |
| `03_adamw_lr6e3_std` | 1 | AdamW `6.0e-3` | `1.0×` | RMSNorm | `124.72` | — | — | — | — | 19,424 |
| `04_adamw_lr3e3_half` | 3 | AdamW `3.0e-3` | `0.5×` | RMSNorm | `64.21 ± 1.95` | — | — | — | — | 19,459 |
| `06_adamw_lr3e3_scaled` | 3 | AdamW `3.0e-3` | `1/√(2L)` | RMSNorm | `61.19 ± 1.70` | — | — | — | — | 19,581 |
| `06b_adamw_lr1.5e3_scaled` | 1 | AdamW `1.5e-3` | `1/√(2L)` | RMSNorm | `57.11` | — | — | — | — | 19,581 |
| `06c_adamw_lr3e3_qk_scaled` | 3 | **Tuned AdamW** `3.0e-3` | `1/√(2L)` | QK-Norm | **`55.64 ± 3.21`** | `56.52` | `56.52` | `56.36` | `58.31` | 18,276 |
| `18_ngpt_fixed_adamw` | 1 | **Fixed nGPT** + AdamW `3e-3, wd=0` | Spherical | nGPT | **`52.44`** | `53.18` | `53.18` | `53.07` | `54.82` | 15,883 |
| `19_ngpt_fixed_muon` | 1 | Fixed nGPT + Muon `0.025, wd=0` | Spherical | nGPT | `45.84` | `46.83` | `46.84` | `46.63` | `49.12` | 14,042 |
| `15_muon_lr0.015_qk` | 1 | Muon `0.015` | `1.0×` | QK-Norm | `43.42` | — | — | — | — | 16,104 |
| `17_staged_poly_qk` | 1 | Custom `staged_poly` `0.025` | `1.0×` | QK-Norm | `43.51` | — | — | — | — | 16,100 |
| **`11_muon_qk_std`** | **3** | **Muon `0.025` + QK-Norm** | **`1.0×`** | **QK-Norm** | **`43.52 ± 0.24`** | `44.69` | `44.74` | **`44.51`** | `47.13` | 16,099 |
| `16_muon_lr0.040_qk` | 1 | Muon `0.040` | `1.0×` | QK-Norm | `44.12` | — | — | — | — | 16,096 |

*\*Throughput numbers are indicative single-GPU measurements on GTX 1650 (FP32).* Note on optimizer parameterization: `HybridMuon` uses Keller Jordan's `max(1, m/n)**0.5` update scaling with decoupled `wd=0.05` on `lr_muon=0.025` (stronger per-step decay than AdamW's `0.05 * 3e-3`). Note on naive QAT: in preliminary v1 tests, naive straight-through $E_8$ QAT degraded FP and quantized perplexity (`57.59` vs `55.73` zero-shot at 3-bit; `53.51` vs `52.81` at 4-bit), so zero-shot PTQ with calibrated Suite 1 betas (`3.1708` / `1.7198`) is strictly preferred here.

### 2B. True Symmetry-Broken 4-Lane Manifold Mixers (Negative Finding at 12.6M Scale, 3 Seeds Each)

| Family | Seeds | Optimizer | Residual Mixer | Lane Div | Max Manifold Err | Val PPL (FP32) | Train tok/s |
|---|---:|---|---|---:|---:|---:|---:|
| `04_adamw_lr3e3_half` | 3 | AdamW `3e-3` | 1-lane `0.5×` control | — | — | **`64.21 ± 1.95`** | 19,459 |
| `09_mhc_adamw_sinkhorn` | 3 | AdamW `3e-3` | 4-lane Sinkhorn mHC | `0.392` | `2.1e-5` | `84.89 ± 3.73` (+20.7) | 12,102 |
| `10_mhc_adamw_cayley` | 3 | AdamW `3e-3` | 4-lane Cayley $SO(4)$ | `0.732` | `2.4e-7` | `114.56 ± 42.66` (+50.4) | 12,466 |
| `11_muon_qk_std` | 3 | Muon + QK | 1-lane `1.0×` control | — | — | **`43.52 ± 0.24`** | 16,099 |
| `12_muon_qk_half` | 3 | Muon + QK | 1-lane `0.5×` control | — | — | `43.70 ± 0.23` | 16,007 |
| `13_mhc_muon_sinkhorn` | 3 | Muon + QK | 4-lane Sinkhorn mHC | `0.501` | `7.5e-4` | `44.54 ± 0.41` (+1.02) | 10,582 |
| `14_mhc_muon_cayley` | 3 | Muon + QK | 4-lane Cayley $SO(4)$ | `0.833` | `2.4e-7` | `45.03 ± 1.22` (+1.51) | 10,920 |

**Takeaway:** Once lane symmetry is genuinely broken, 4-lane mixing degrades perplexity and costs ~35% throughput under both AdamW and Muon at 12.6M scale / 12.3M tokens.

### 2C. Compact `5.57M` `WhistleHadamardMLP` & Per-Tensor DC-Clipping Breakdown

In `WhistleHadamardMLP`, the small `16×16` and `24×24` Kronecker factors are **not quantized** (only `tok_emb` [3.15M, tied with LM head] and `q/k/v/o_proj` [2.36M] are quantized; note also that the `16×16`/`24×24` factors enter Muon because `min(shape) >= 16`). Identity-initialized Kronecker factors + positive-mean SiLU inject a strong DC component into the residual stream, which tied `tok_emb` and attention projections learn to match. Plain Sylvester $H_{128}$ concentrates the all-ones vector $\mathbf{1}$ into a single entry (`1.0`), clipping at Lloyd-Max's `0.2415` max tick:

| Model (`5.57M`, `HadamardMLP`) | Scope Quantized | FP32 | Plain `CQ4 (H)` | **Single-Stage `RS1 (D·H)`** | `Rand1 (D_r·H)` | `R2 (2-stage)` | `E8-4b (RS1)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`21_compact_had_muon` (3 seeds)** | **All quantized tensors** | `55.92 ± 0.75` | **`74.48`** (`+18.56`) | **`57.79`** (`+1.87`) | `57.82` | `57.82` | **`57.43`** |
| `21_compact_had_muon` (3 seeds) | `tok_emb_only` (tied head) | `55.92 ± 0.75` | **`72.12`** (`+16.20`, **87.3%**) | **`56.72`** (`+0.80`) | `56.79` | `56.73` | — |
| `21_compact_had_muon` (3 seeds) | `attn_only` (`q/k/v/o_proj`) | `55.92 ± 0.75` | `57.36` (`+1.44`) | `56.96` (`+1.04`) | `56.93` | `57.00` | — |
| `20_compact_had_adamw` (1 seed) | All quantized tensors | `71.45` | `80.33` (`+8.88`) | `72.86` (`+1.41`) | `72.83` | `72.87` | `72.56` |
| `20_compact_had_adamw` (1 seed) | `tok_emb_only` | `71.45` | `79.91` (`+8.46`, **95.3%**) | `72.32` (`+0.87`) | `72.32` | `72.42` | — |

**Why prefer Rudin-Shapiro pre-WHT sign flips over random $\pm 1$ signs?** Both are 1-WHT, 0-extra-multiply randomized Hadamard transforms (QuIP#/QuaRot family), but for $n=128$, random $\pm 1$ sign draws produce a maximum DC Walsh coefficient exceeding Lloyd-Max's `0.2415` ceiling **more than half (~56–58%) of the time**, whereas Rudin-Shapiro's quadratic Boolean plateaued Walsh spectrum deterministically guarantees $\max_j |(\mathbf{1}^\top D_{\mathrm{RS}} H_{128})_j| = \max_j |(H_{128} D_{\mathrm{RS}} \mathbf{1})_j| = 1/8 = 0.125 < 0.2415$ (in row-vector convention `w @ (s[:, None] * H_128)`, flipping signs **before** the normalized WHT) with zero RNG state!

---

## Suite 3: Controlled ASR Transfer to `whistle-ptbr` (Unified Cactus CPU Eval + Paired Bootstrap CIs)

Scripts: [`src/math_for_llms/whistle_control_train.py`](src/math_for_llms/whistle_control_train.py) and [`src/math_for_llms/eval_whistle_paired.py`](src/math_for_llms/eval_whistle_paired.py) → [`results/suite3_paired_bootstrap.json`](results/suite3_paired_bootstrap.json).

Starting from the exact same `v5_soup` checkpoint (`val_loss = 0.36693`), we ran **2,800 steps** of full CQ W4A8 QAT with matched data, schedule, EMA, and selection (`train_v4.jsonl`, 272,839 clips, `seed=1337`, `batch=8 × accum=4`, `parakeet_cool` + SpecAugment, cosine LR annealing to `0.05×` at step 2,800, CPU EMA `decay=0.998` updated every 5 steps) under two optimizers:
- **`v6_adamw_ctrl`** (AdamW+EMA continuation control, `lr=3.5e-5`, `betas=(0.9, 0.98)`)
- **`v6_muon_qat`** (Hybrid Muon `lr_muon=1.2e-3` on 30.4M 2D/3D hidden kernels + AdamW `3.5e-5`, `betas=(0.9, 0.95)` on embeddings/engram/1D; produced by the equivalent original training script with identical data/schedule/EMA/grouping)

*Control caveats & EMA composition:* (1) The AdamW continuation control used `betas=(0.9, 0.98)` (vs `(0.9, 0.95)` in HybridMuon's AdamW subgroup) and a single untuned AdamW LR (`3.5e-5`). (2) Because EMA starts at `v5_soup` with `0.998` decay every 5 steps (560 updates), **both** `v6_adamw_ctrl` and `v6_muon_qat` retain $0.998^{560} \approx 32.6\%$ `v5_soup` weight plus $67.4\%$ of their respective training trajectories.

### Validation-Loss Trajectory (`val.jsonl`, 385 FLEURS-val clips)

| Step | `v5_soup` EMA Wt | `v6_adamw_ctrl` EMA `val_loss` | `v6_muon_qat` EMA `val_loss` | Muon / AdamW Drop Ratio |
|---:|---:|---:|---:|---:|
| 0 | 100.0% | `0.36693` | `0.36693` | — |
| 700 | 75.6% | `0.36570` (`-0.00124`) | `0.36443` (`-0.00251`) | 2.0× |
| 1,400 | 57.1% | `0.36422` (`-0.00271`) | `0.36041` (`-0.00652`) | 2.4× |
| 2,100 | 43.1% | `0.36388` (`-0.00305`) | `0.35637` (`-0.01056`) | 3.5× |
| **2,800** | **32.6%** | `0.36292` (`-0.00401`, live `0.36108`) | **`0.35336`** (**`-0.01357`**) | **3.4×** |

### Unified Native `cactus.transcribe()` CPU Evaluation (2,418 Total Clips, Identical Build & Seed)

| Model (`28.10 MiB` `.cact`, RTF `0.049`, p50 `576–578 ms`) | FLEURS Clean (909 clips / 346 sents) | CV17 Clean (300 clips) | FLEURS Speaker-Sim (transform of FLEURS) | CV17 Speaker-Sim (transform of CV17) | 4-Bench Mean |
|---|---:|---:|---:|---:|---:|
| `v5_soup` (baseline) | `19.01%` | `22.49%` | `23.93%` | `29.15%` | `23.65%` |
| `v6_adamw_ctrl` (+2,800 steps AdamW+EMA) | `19.03%` | `22.70%` | `24.00%` | `29.15%` | `23.72%` |
| `v6_muon_qat` (+2,800 steps Hybrid Muon+EMA) | `18.54%` | `22.33%` | `23.39%` | **`28.79%`** | `23.26%` |
| **`v7_muon_full` (+1 full 622h epoch Hybrid Muon\*)** | **`17.33%`** | **`22.02%`** | **`22.04%`** | `29.15%` | **`22.63%`** |

*\*`v7_muon_full` note:* Full 1-epoch (`8,527` steps, `lr_muon=9e-4`, `ema=0.9988/5` → ~12.9% `v6` / ~87.1% new full-epoch trajectory, `val_loss 0.3534 → 0.3315`) continuation from `v6_muon_qat`, evaluated in a unified 2,418-clip run (`results/suite3_v7_paired_bootstrap.json`, including per-utterance stats) without an 8,527-step AdamW counterpart.

### Cluster-Level Paired Bootstrap 95% CIs (10,000 Resamples; FLEURS Clustered by 346 Unique Sentences)

| Comparison | Dataset | $\Delta$ WER | 95% Paired Bootstrap CI | Two-Sided $p$ | Significant ($p < 0.05$)? |
|---|---|---:|---:|---:|---|
| `v6_adamw_ctrl` vs `v5_soup` | FLEURS Clean | `+0.01 pp` | `[-0.20, +0.23]` | `0.9140` | No (null effect) |
| `v6_adamw_ctrl` vs `v5_soup` | FLEURS Speaker-Sim | `+0.07 pp` | `[-0.17, +0.29]` | `0.5794` | No (null effect) |
| `v6_adamw_ctrl` vs `v5_soup` | CV17 Clean | `+0.21 pp` | `[-0.60, +1.04]` | `0.6556` | No (null effect) |
| **`v6_muon_qat` vs `v6_adamw_ctrl`** | **FLEURS Clean** | **`-0.49 pp`** | **`[-0.80, -0.17]`** | **`0.0018`** | **Yes ($p < 0.002$)** |
| **`v6_muon_qat` vs `v6_adamw_ctrl`** | **FLEURS Speaker-Sim** | **`-0.61 pp`** | **`[-0.98, -0.25]`** | **`0.0020`** | **Yes ($p = 0.002$)** |
| `v6_muon_qat` vs `v6_adamw_ctrl` | CV17 Clean | `-0.36 pp` | `[-1.53, +0.83]` | `0.5786` | No (within 300-clip noise) |
| **`v7_muon_full` vs `v6_muon_qat`** | **FLEURS Clean** | **`-1.21 pp`** | **`[-1.54, -0.88]`** | **`<0.0001`** | **Yes (0/10k crossed 0)** |
| **`v7_muon_full` vs `v6_muon_qat`** | **FLEURS Speaker-Sim** | **`-1.35 pp`** | **`[-1.72, -0.98]`** | **`<0.0001`** | **Yes (0/10k crossed 0)** |
| **`v7_muon_full` vs `v5_soup`** | **FLEURS Clean** | **`-1.68 pp`** | **`[-2.12, -1.25]`** | **`<0.0001`** | **Yes (0/10k crossed 0)** |
| **`v7_muon_full` vs `v5_soup`** | **FLEURS Speaker-Sim** | **`-1.89 pp`** | **`[-2.34, -1.45]`** | **`<0.0001`** | **Yes (0/10k crossed 0)** |
| `v7_muon_full` vs `v5_soup` | CV17 Clean | `-0.47 pp` | `[-1.92, +1.05]` | `0.5582` | No (within 300-clip noise) |

*Note on independent test sets & statistics:* The Speaker-Sim sets are acoustic transforms of the same FLEURS and CV17 clips, so there are **2 independent test datasets** (4 evaluation conditions). Reported $p$-values are two-sided bootstrap CI-inversion $p$-values; both significant FLEURS results survive Bonferroni correction across the 4 Muon-vs-AdamW tests ($0.0018 \times 4 = 0.0072$, $0.0020 \times 4 = 0.0080$). On the larger FLEURS benchmark (346 unique sentence clusters), Hybrid Muon significantly outperforms both `v5_soup` ($p = 0.0044$) and the AdamW+EMA continuation control ($p = 0.0018$), while AdamW+EMA shows zero gain (`+0.01 pp, p = 0.914`). On CV17 (300 clips), Hybrid Muon is directionally better (`-0.36 pp`) within the wider 300-clip confidence interval.

---

## Prior Art & References

- **Muon:** K. Jordan et al., *Muon: An optimizer for hidden layers in neural networks* (2024).
- **Moonlight:** J. Liu et al., *Muon is Scalable for LLM Training* (2025).
- **Polar Express:** N. Amsel et al., *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm* (2025).
- **Randomized Hadamard & $E_8$ LLM Quantization:** A. Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* (ICML 2024); S. Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (2024); Z. Liu et al., *SpinQuant: LLM Quantization with Learned Rotations* (2024).
- **Lattice Decoders & Theta Series:** J. H. Conway & N. J. A. Sloane, *Sphere Packings, Lattices and Groups* (Springer); P. Rault & C. Guillemot, *Indexing algorithms for $Z_n$, $A_n$, $D_n$, and $D_n^{++}$ lattice vector quantizers* (IEEE TMM 2001).
- **nGPT:** I. Loshchilov et al., *nGPT: Normalized Transformer with Representation Learning on the Hypersphere* (2024).
- **Multi-Lane Residuals:** D. Zhu et al., *Hyper-Connections* (2024); DeepSeek-AI, *Manifold-Constrained Hyper-Connections (mHC)* (2025).
- **QK-Norm:** M. Dehghani et al., *Scaling Vision Transformers to 22 Billion Parameters* (2023).
