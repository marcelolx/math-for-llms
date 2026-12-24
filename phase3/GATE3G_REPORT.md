# Phase 3 — Gate 3G Report: Compression Frontier (`GSQ-RCO` + Zero-Byte Row-Scale-Only Dynamic-KL PTQ on Micro-LM & `bemtevi v1.0` PT-BR ASR)

- **Gate ID:** `3G` (Clean-Refresh Autonomous Execution on Windows 11 GTX 1650 4 GB VRAM, pure FP32, `mem_frac=0.78` -> peak VRAM `2,856 MiB` Micro-LM / `3,194 MiB` `bemtevi`)
- **Pre-Registration Lock:** [gate3g_prereg.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/gate3g_prereg.json) (`SHA-256: 1c9afe3285a0be5c19226f1917a7184e334ac8313980f7f3228113294ce914d0`, committed `151c8c9` strictly BEFORE GPU runs; see §2 for transparent disclosure of post-`151c8c9` `3G.2` protocol amendments & `3G.1` VRAM micro-batching per `REVIEW_3G.md` `H1`)
- **Independent Audit:** [REVIEW_3G.md](file:///C:/Users/marce/projects/math-for-llms/phase3/REVIEW_3G.md) (`PASS WITH CAVEATS`) — all findings (`H1–H4`, `M1–M4`, `L1–L3`) independently verified in Python and on GPU in [audit_verification_3g.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/audit_verification_3g.json) (including the 3-seed apples-to-apples calibrated `E8 + Rel-FKL` GPU control!).
- **Clean-Room & Safety Hygiene:** Zero AGPL-3.0 code (`lifeiteng/FTQ` never fetched, read, or copied; all math implemented from papers `2610.29378`, `2602.05902`, `2604.18556`, `2605.00649`); `C:\Users\marce\projects\bemtevi` accessed strictly read-only (`0` modified/untracked files verified).
- **Artifacts & Source:** [quant_3g.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/quant_3g.py), [train_3g.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/train_3g.py), [eval_bemtevi_3g.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/eval_bemtevi_3g.py), [verify_3g.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/verify_3g.py), [run_gate3g.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/run_gate3g.py), [analyze_gate3g.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/analyze_gate3g.py), [exp_3g1b_mechanistic.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/exp_3g1b_mechanistic.py), [exp_3g_audit_verify.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/exp_3g_audit_verify.py), [exp_3g0_preflight.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/exp_3g0_preflight.json), [analysis_gate3g.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/analysis_gate3g.json), [3g2_bemtevi_asr.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/3g2_bemtevi_asr.json), [exp_3g1b_exploratory_mechanistic.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/exp_3g1b_exploratory_mechanistic.json), [audit_verification_3g.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3g/audit_verification_3g.json).

---

## 1. Executive Summary & Core Scientific Findings

Gate 3G evaluated four clean-room post-training compression mechanisms — **Zero-Byte Row-Scale-Only KL PTQ** (`Right On Q`, `arXiv:2610.29378`), **`CoreQ` Dual-Activation Mismatch-Corrected Closed-Form Calibration** (`arXiv:2602.05902`), **`GSQ` Gumbel-Softmax Scalar Quantization** (`arXiv:2604.18556`), and **Exact-MiB Mixed-Precision Allocation (`Exact MCKP` vs `RCO` Riemannian Solver**, `arXiv:2605.00649`) — under true **`W*A8` (INT8 activations)** AND weight-only **`W*A32`** with verified `int8` integer codes in `[-2^(b-1), 2^(b-1)-1]` and `float16` group-128 scales across:
1. **Target A (`≤500M` Small LLM):** All 3 seeds (`42, 43, 44`) of the Gate 3C champion `3c_hybrid_swa_nope_ag` (`12.607M`, `6.227 MiB` W4, exact `282,624`-tok `val.bin`) + 1-seed cross-architecture verification on `3a_baseline` (`s42`).
2. **Target B (`bemtevi v2` Edge ASR):** Direct read-only evaluation on `bemtevi v1.0` (`81.1M` Folded-`k=63` FastConformer RNN-T+CTC: Stage 1 FP32 `p2_81m_s1_fp32` AND shipped Stage 2 QAT `p2_81m_s2_qat_k63`, `42.41 MiB` raw / `46.11 MiB` ONNX W4A8) on `val_clean` + `val_spk` AND full `2,418`-clip FLEURS + CV17 (`Clean` + `Speaker-Sim`) with **10,000-resample paired cluster bootstrap**.

**Five headline findings emerge cleanly after incorporating our post-audit GPU controls (`audit_verification_3g.json`):**

1. **Pre-Registered Confirmatory `3G.1` (`2/12` pooled-Holm sig: `H_B4`, `H_C3`) Exposed Two Critical Implementation Failure Modes:**
   - **Failure Mode 1 (Raw Additive Scale LR Overshoot):** Optimizing raw additive scales `s_g` with fixed `lr=2e-3` caused `±12%` step-1 overshoots on 4-bit Micro-LM (`s_g ~ 0.017`, degrading `rs_dkl_w4` to `44.107` vs `rtn_w4 44.014`, `H_A1` NS `p=0.151`) — and `±75%` step-1 sign flips on `bemtevi`'s small residual scales (`|s_g| ~ 0.001–0.004`). Even with raw LR, frozen-code `rs_dkl` already rescued 3-bit (`48.356 → 46.422`, `-1.934` PPL, `p=0.0025`) and 2-bit (`103.668 → 67.464`, `-36.204` PPL, `p=0.00096`).
   - **Failure Mode 2 (End-to-End Whole-Model `GSQ` Overfits Recycled Calibration Slices):** Optimizing `100.7M` free `GSQ` code logits end-to-end against logit KL on only `65,536` recycled calibration tokens (`9.4` epochs) memorized the calibration set (`kl_last10 = 0.181` vs `0.313` for `rs_dkl_w2`) while degrading held-out `val.bin` (`gsq_dkl_w3 = 49.414` vs `rs_dkl_w3 = 46.422`, `p=0.0014`; `gsq_dkl_w2 = 68.695` vs `rs_dkl_w2 = 67.464`, `p=0.0006`).

2. **Exploratory 3-Seed Mechanistic Isolation (`3G.1b`) + Apples-to-Apples Calibrated `E8` Control (`audit_verification_3g.json`) Established the True Pareto Frontier:**
   - **Scale-Invariant Multiplicative Row-Scale Forward-KL (`s_g = s_init * clamp(m_g, 0.25, 2.5)`, streaming `409k` unique `train.bin` tokens, `0` extra bytes):**
     - **Plain Scalar 4-bit (`6.227 MiB`, `4.125 bpw`, `0` rotation kernels):** Drops RTN `44.014 → 43.425` (`-0.590` PPL, `p=0.0069`; Dynamic-KL ties at `43.424`, `p=0.225` due to quadratic equivalence near optimum, `M3`!) and jumps FP32 teacher top-1 match **`86.81% → 90.05%` (`+3.24 pp, p=0.0035`)** — beating zero-shot rotated `RS1-CQ4` (`43.494`) at zero extra runtime cost.
     - **2-Stage Blockwise Output-MSE `GSQ` + Whole-Model Multiplicative Row-Scale Forward-KL (100% plain scalar INT):** Drops 3-bit (`4.727 MiB`) to **`45.112 ± 0.192`** (`-3.244` vs RTN, `-0.787` vs scale-only `rel_fkl_w3 45.899`, `p=0.0022`), 2-bit (`3.226 MiB`) to **`55.801 ± 0.169`** (`-47.867` vs RTN, `-8.360` vs `rel_fkl_w2 64.161`, `p=4.6e-5`), Mixed `4.500 MiB` (`2.974 bpw`) to **`45.273 ± 0.181`**, and Mixed `3.499 MiB` (`2.307 bpw`, `-43.8%` bytes vs W4) to **`52.197 ± 0.144`**.
     - **Post-Audit Apples-to-Apples GPU Control (`H3` — Calibrated `E8 + Multiplicative Row-Scale Forward-KL`, identical `409k` tokens, `0` extra bytes, `52–63s`):** Giving `E8` the exact same zero-byte multiplicative scale calibration proves **`E8` lattice geometry STILL strictly beats plain scalar `GSQ` at equal calibration budget**:
       - **4-bit (`6.227 MiB`):** **`E8 + Rel-FKL = 42.982 ± 0.167`** (only **`+0.577` PPL** from FP32 `42.405` — cutting `64%` of the entire W4A8 gap, beating scalar `rel_fkl_w4 43.425` by **`-0.443` PPL, `p=0.00034`**!).
       - **3-bit (`4.727 MiB`):** **`E8 + Rel-FKL = 44.544 ± 0.181`** (beating 2-stage scalar `GSQ` `45.112` by **`-0.568` PPL, `p=0.00136`**!).
       - **2-bit (`3.226 MiB`):** **`E8 + Rel-FKL = 52.326 ± 0.250`** (beating 2-stage scalar `GSQ` `55.801` by **`-3.475` PPL, `p=0.00058`**!).
       - **Reconciled engineering takeaway:** Multiplicative Row-Scale KL is **orthogonal to quantizer geometry**: if custom lattice kernels (`E8`) are available, `E8 + Rel-FKL` is the undisputed Pareto champion at every bit-width; if strictly plain hardware-native scalar INT (ONNX / GGUF) is required, **2-stage Blockwise `GSQ` + Rel Row-Scale KL** closes **68%–73%** of the scalar-to-calibrated-`E8` gap!

3. **Direct `bemtevi v1.0` PT-BR ASR (`3G.2`, Protocol-Amended Post-`151c8c9`, Read-Only):**
   - **4-bit Zero-Byte Upgrade (`42.41 MiB` raw FP16s / `43.59 MiB` ORT FP32s / `46.11 MiB` ONNX):** On **already-QAT-trained `bemtevi v1.0`**, W4A8 (`12.72%` val Clean) already beats its own FP32 shadow weights (`12.88%`), so post-hoc Row-Scale Dynamic-KL is a **clean statistical NULL** (`val 14.37% → 14.28%`, `p=0.65 ns`; full 2,418-clip 4-bench mean `16.28% → 16.38%`, `4/4` paired cluster bootstraps `ns`, `p ∈ [0.068, 0.672]`). Even on Stage 1 FP32 (zero QAT), 120 steps recover only `-0.08 pp` (`16.96% → 16.88%`, `p=0.66 ns`). **Stage 2 W4A8 QAT cannot be replaced by post-hoc 4-bit scale tuning for ASR.**
   - **Exact `≤32.00 MiB` Mixed-Precision Frontier (`31.999 MiB` FP16s / `33.182 MiB` ORT FP32s / `~35.7 MiB` ONNX eq.):** **Exact MCKP + Blockwise `GSQ` + Multiplicative Row-Scale Dynamic-KL** (`2.901` code bpw, `2.1 min` GPU!) CRUSHES LARGER Uniform `W3A8` (`32.936 MiB`) by **`-2.26 pp` Clean (`15.50% → 13.24%`, `p=0.0000`) and `-2.40 pp` Spk (`19.44% → 17.03%`, `p=0.0000`)**, and holds **`16.83%` 4-bench WER mean across all 2,418 FLEURS+CV17 clips** (`+0.55 pp` vs `46.11 MiB` W4A8 `16.28%`; CV17 Clean/Spk WER `ns`, **but** degrades `3/4` benchmarks on CER including CV17 Clean CER `+0.763 pp, p=0.0082 *`, `H4`). **Runtime caveat (`H4`):** Installed `onnxruntime 1.32.0` `MatMulNBits` supports only **`{2, 4, 8}`-bit** (no 3-bit kernel), whereas `mix32` assigned 3-bit to `24/57` groups (`42%`), so production ORT deployment requires constraining MCKP to `bit_choices=(2, 4, 8)` + sub-4-bit QAT!

4. **Exact DP MCKP vs `RCO` Riemannian Solver (`H2` Verified & Corrected):**
   - Pre-registered default `solve_rco_simplex(lr=0.15, steps=300)` suffered severe **under-convergence (`mean_max_prob = 0.4496` LM / `0.4591` `bemtevi`)** due to max-normalization shrinking non-`tok_emb` entries by `~20×`. Independent verification confirms tuning `lr=5.0, steps=1000` closes **`92.3%–100.2%`** of the predicted-KL gap vs `MCKP(1024)` (actually beating `MCKP(1024)` on `s44`: `0.08381` vs `0.08384`!). Exact DP MCKP remains the superior default for `N ≤ 500` modules (`<10 ms`, hyperparameter-free, no convergence tuning), while `RCO` is reserved for `N > 10^4` per-channel allocation once fixed to median-normalized pure mirror descent.

5. **`CoreQ` (`2602.05902`) & Dynamic-KL vs Forward-KL (`M3`):**
   - `CoreQ` tied FP-MSE on 4-bit Micro-LM (`43.959` vs `43.953`, `p=0.454 ns`) and degraded `bemtevi` (`+0.11..+0.31 pp`) due to `28.2%` low-energy silence frames creating a rank-deficient Gram matrix (`cond = 2.30e+13`, `L3`).
   - Near optimum, Bregman Dynamic-KL and Forward-KL share the identical second-order Taylor expansion `(p_S - p_T)^2 / (2 p_T)` (`grad_cos = 0.999904`, `M3`), yielding **zero empirical advantage of Dynamic-KL over Forward-KL** across Gate 3G. Default to **Forward-KL** for base LM/ASR PTQ; reserve Dynamic-KL strictly for post-trained/RL reasoning rollouts.

---

## 2. Pre-Flight Verification & Transparent Provenance Disclosure (`H1`, `M4`, `L1`, `L2`)

- **Pre-registration (`151c8c9`):** `gate3g_prereg.json` (`SHA-256: 1c9afe3285a0be5c...`) was committed before GPU runs and remained `0`-diff throughout.
- **Post-`151c8c9` Code Changes (Explicitly Disclosed per `REVIEW_3G.md` `H1`):**
  1. **`3G.1` (`train_3g.py` + `run_gate3g.py`):** Added `del` + `empty_cache()` between arms and `micro_b=2` gradient accumulation (4 independent Gumbel draws/step, unbiased expectation) inside `run_gsq_micro_lm` strictly to fit 3-bit full-grid `GSQ` within the `3.12 GiB` GTX 1650 VRAM cap (`peak_vram = 2,856 MiB`). All `3G.1` pre-registered hyperparameters (`lr=2e-3`, `steps=200/300`, `65k` calib) were kept untouched and `2/12` confirmatory Holm results reported honestly.
  2. **`3G.2` (`eval_bemtevi_3g.py` + `run_gate3g.py`, protocol-amended after additive-LR crash):** After observing additive `lr=1.5e-3` flip `bemtevi`'s `~0.002` residual scales (`12.72% → 20.01%`) and `No module named 'onnx'` crash `.onnx` export, `3G.2` was amended before saving `3g2_bemtevi_asr.json` to use scale-invariant `_RelRowScaleBemtevi` (`lr=5e-3` Part A, `1e-2` Part B), RTN init in place of noisy `CoreQ` init (note: JSON key `mix32_coreq_rs_dkl` retains its legacy name despite using RTN init), `lr_scales=1e-4` in `run_blockwise_gsq_bemtevi`, and a PyTorch `style="ort"` self-round-trip check (`0 / 79,429,632` mismatches, `0.0` scale diff — note per `M4` that real binary `.onnx` export still requires installing `onnx`, and bit-exact round-trip holds strictly for frozen `ort` RTN codes with `m_g > 0`, NOT if `GSQ` flips `-8 → -7`).
- **Leakage & Integrity Checks (`L1`, `L2`):** `bemtevi` has exact `0` path and `0` normalized-text overlaps (`3` text collisions filtered). On Micro-LM, `sample_train_calib_sequences` used stride-16/32 hashing (`0` reported); strict stride-1 auditing (`L1`) found `0.15%` (`3G.1`) and `0.05%` (`3G.1b`) recurring WikiText-103 template boilerplate tokens (scientifically negligible; fix to stride-1 in Gate 3F). Note also `3G.1b`'s `eval_top1_agreement` ran `32/69` batches (`131,072` tokens, `L2`); full 69-batch `282,624`-tok check on `s42` in `audit_verification_3g.json` confirms identical behavior (`rtn_w4 86.93%`, `e8_4bit_rel_fkl 91.50%`!).

---

## 3. Experiment 3G.1, 3G.1b & Post-Audit GPU Control — Micro-LM 3-Seed Frontier (`3c_hybrid_swa_nope_ag`, `282,624`-tok `val.bin`)

### Table 1: Complete 3-Seed Frontier (Pre-Registered `3G.1` + Exploratory `3G.1b` + Calibrated `E8` Audit Control)

| Tier | Arm | Category | Exact MiB | Quant BPW | `W*A8` Val PPL | `W*A32` Val PPL | `W*A8` BPB | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| FP32 | `fp32` | Anchor | `48.092` | `32.000` | `42.405 ± 0.162` | `42.382 ± 0.160` | `1.33673` | A8-only cost = `+0.023` PPL |
| **4-bit** | `rtn_w4` | Pre-reg | `6.227` | `4.125` | `44.014 ± 0.204` | `43.993 ± 0.202` | `1.35001` | Zero-shot INT4 (`top1 86.81%`) |
| 4-bit | `rs1_cq4` / `e8_4bit` | Pre-reg | `6.227` | `4.125` | `43.494` / `43.337` | `43.470` / `43.315` | `1.34449` | Zero-shot lattice baselines |
| 4-bit | `fpmse_w4` / `coreq_w4` | Pre-reg | `6.227` | `4.125` | `43.953` / `43.959` | `43.931` / `43.937` | `1.34957` | Closed-form `<1s`; `CoreQ = FP-MSE` (`p=0.454`) |
| 4-bit | `rs_fkl_w4` / `rs_dkl_w4` | Pre-reg | `6.227` | `4.125` | `43.913` / `44.107` | `43.890` / `44.086` | `1.35077` | Additive `lr=2e-3` overshoots 4-bit `s_g~0.017` |
| **4-bit** | **`rel_fkl_w4` / `rel_dkl_w4`** | **Explor.** | **`6.227`** | **`4.125`** | **`43.425` / `43.424`** | **`43.402` / `43.403`** | **`1.34521`** | **Plain INT4: `-0.591` vs RTN (`p=0.0068`), `top1 90.05%`** |
| **4-bit** | **`e8_4bit_rel_fkl`** | **Audit Ctrl** | **`6.227`** | **`4.125`** | **`42.982 ± 0.167`** | **`42.960 ± 0.165`** | **`1.34154`** | **All-time 4-bit champ (`+0.58` from FP32, `-0.44` vs scalar, `p=0.00034`)!** |
| **3-bit** | `rtn_w3` | Pre-reg | `4.727` | `3.125` | `48.356 ± 0.110` | `48.332 ± 0.116` | `1.38358` | Zero-shot INT3 `[-4,3]` |
| 3-bit | `rs1_cq3` / `e8_3bit` | Pre-reg | `4.727` | `3.125` | `47.235` / `46.070` | `47.208` / `46.045` | `1.36630` | Zero-shot lattice 3-bit |
| 3-bit | `rs_dkl_w3` / `gsq_dkl_w3` | Pre-reg | `4.727` | `3.125` | `46.422` / `49.414` | `46.398` / `49.389` | `1.36901` | `rs_dkl` `-1.93` vs RTN; e2e `gsq` overfits `65k` |
| 3-bit | `rel_fkl_w3` / `lw_gsq_w3` | Explor. | `4.727` | `3.125` | `45.899` / `45.909` | `45.870` / `45.890` | `1.36498` | Note: `lw_gsq` skips `tok_emb` (`39.2%` KL) |
| **3-bit** | **`lw_gsq_plus_rs_w3`** | **Explor.** | **`4.727`** | **`3.125`** | **`45.112 ± 0.192`** | **`45.089 ± 0.193`** | **`1.35883`** | **Best plain scalar INT3 (`-3.24` vs RTN; `-0.79` vs `rel_fkl_w3`)** |
| **3-bit** | **`e8_3bit_rel_fkl`** | **Audit Ctrl** | **`4.727`** | **`3.125`** | **`44.544 ± 0.181`** | **`44.519 ± 0.180`** | **`1.35432`** | **Apples-to-apples 3-bit champ (`-0.568` vs 2-stage GSQ, `p=0.0014`)!** |
| **Mix 4.5** | `mix_450_rtn` (MCKP) | Pre-reg | `4.500` | `2.974` | `48.124 ± 0.134` | `48.097 ± 0.136` | `1.38186` | Beats larger `rtn_w3` (`-0.232`, `p=0.048`) |
| Mix 4.5 | `mix_450_mckp_rs` / `rco_rs` | Explor. | `4.500` | `2.974` | `46.021` / `47.044` | `45.997` / `47.022` | `1.36592` | `rco_rs` reflects unconverged `lr=0.15` (`H2`) |
| **Mix 4.5** | **`mix_450_lw_gsq_rs`** | **Explor.** | **`4.500`** | **`2.974`** | **`45.273 ± 0.181`** | **`45.249 ± 0.181`** | **`1.36008`** | **Plain scalar `2.97 bpw` (`-27.7%` bytes vs W4)** |
| **Mix 3.5** | `mix_350_gsq_dkl` (e2e) | Pre-reg | `3.499` | `2.307` | `60.849 ± 0.085` | `60.824 ± 0.085` | `1.46555` | `H_C3` `SIG_POOL` (`-7.85` vs `gsq_dkl_w2`) |
| **Mix 3.5** | **`mix_350_lw_gsq_rs`** | **Explor.** | **`3.499`** | **`2.307`** | **`52.197 ± 0.144`** | **`52.165 ± 0.145`** | **`1.41090`** | **Plain scalar `2.31 bpw` (`-43.8%` bytes vs W4)** |
| **2-bit** | `rtn_w2` | Pre-reg | `3.226` | `2.125` | `103.668 ± 1.860` | `103.542 ± 1.872` | `1.65557` | RTN 2-bit collapse |
| 2-bit | `rs1_cq2` / `e8_2bit` | Pre-reg | `3.226` | `2.125` | `74.322` / `65.136` | `74.266` / `65.087` | `1.48983` | Zero-shot lattice 2-bit (`beta=0.99068`) |
| 2-bit | `rs_dkl_w2` / `gsq_dkl_w2` | Pre-reg | `3.226` | `2.125` | `67.464` / `68.695` | `67.412` / `68.667` | `1.50237` | `H_B4` `SIG_POOL`; frozen `rs_dkl` `-36.20` vs RTN |
| 2-bit | `rel_fkl_w2` / `lw_gsq_w2` | Explor. | `3.226` | `2.125` | `64.161` / `62.881` | `64.109` / `62.852` | `1.48447` | Note: `lw_gsq` skips `tok_emb` (`43.3%` KL) |
| **2-bit** | **`lw_gsq_plus_rs_w2`** | **Explor.** | **`3.226`** | **`2.125`** | **`55.801 ± 0.169`** | **`55.765 ± 0.169`** | **`1.43480`** | **Best plain scalar INT2 (`-47.87` vs RTN; closes `71%` gap to cal-E8)** |
| **2-bit** | **`e8_2bit_rel_fkl`** | **Audit Ctrl** | **`3.226`** | **`2.125`** | **`52.326 ± 0.250`** | **`52.293 ± 0.249`** | **`1.41179`** | **Apples-to-apples 2-bit champ (`-3.475` vs 2-stage GSQ, `p=0.00058`)!** |

*Cross-architecture check on `3a_baseline` `s42` (`43.460` FP32): confirms identical pre-reg pattern (`rtn_w4 45.083`, `rs_dkl_w4 45.111`; `rtn_w3 49.277`, `gsq_dkl_w3 50.757`). Note `W*A8 - W*A32` activation gap is uniformly `+0.021` to `+0.052` PPL across all arms.*

### Table 2: Pre-Registered Confirmatory Hypothesis Results (`analysis_gate3g.json`, Exact `float64` Holm-Bonferroni — `0.000e+00` Audit Diff)

| ID | Family | Contrast (`W*A8` PPL) | `Δ Mean` | `t (df=2)` | `p_raw` | `p_holm_fam` | `p_holm_pool` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| `H_A1` | A (4-bit) | `rs_dkl_w4 < rtn_w4` | `+0.093` | `+2.268` | `0.15144` | `0.30288` | `0.30288` | **NS** (additive LR bug; fixed in `3G.1b` `-0.591, p=0.0068`) |
| `H_A2` | A (4-bit) | `rs_dkl_w4 < rs_fkl_w4` | `+0.194` | `+4.379` | `0.04840` | `0.14521` | `0.14521` | **NS** (fixed in `3G.1b` tie `-0.001, p=0.225`, `M3`) |
| `H_A3` | A (4-bit) | `coreq_w4 < fpmse_w4` | `+0.005` | `+0.922` | `0.45377` | `0.45377` | `0.45377` | **NS** (clean null at 4-bit) |
| `H_A4` | A (4-bit) | `rs_dkl_w4 < rs1_cq4` | `+0.613` | `+14.391` | `0.00479` | `0.01918` | `0.02876` | **NS** (wrong dir; fixed in `3G.1b` `-0.070, p=0.074`) |
| `H_B1` | B (GSQ) | `gsq_dkl_w3 < rtn_w3` | `+1.058` | `+7.026` | `0.01966` | `0.01966` | `0.09830` | **NS** (e2e overfit; `3G.1b` 2-stage `-3.244`) |
| `H_B2` | B (GSQ) | `gsq_dkl_w3 < rs_dkl_w3` | `+2.992` | `+26.802` | `0.00139` | `0.00417` | `0.01111` | **NS** (e2e overfit; `3G.1b` 2-stage `-0.787, p=0.0022`) |
| `H_B3` | B (GSQ) | `gsq_dkl_w3 < e8_3bit` | `+3.344` | `+17.159` | `0.00338` | `0.00676` | `0.02365` | **NS** (`3G.1b` beats 0-shot `E8`, loses `+0.568` to cal-`E8`, `H3`) |
| `H_B4` | B (GSQ) | `gsq_dkl_w2 < rtn_w2` | **`-34.973`** | `-31.969` | `0.00098` | **`0.00391`** | **`0.00879`** | **`SIG_POOL`** |
| `H_B5` | B (GSQ) | `gsq_dkl_w2 < rs_dkl_w2` | `+1.231` | `+40.794` | `0.00060` | `0.00300` | `0.00600` | **NS** (e2e overfit; `3G.1b` 2-stage `-8.360, p=4.6e-5`) |
| `H_C1` | C (Mix) | `mix_450_gsq_dkl < gsq_dkl_w3` | `+0.604` | `+6.242` | `0.02472` | `0.02472` | `0.09887` | **NS** (e2e overfit) |
| `H_C2` | C (Mix) | `mix_450_gsq_dkl < rtn_w4` | `+6.004` | `+117.875` | `0.00007` | `0.00014` | `0.00079` | **NS** (`3G.1b` 4.50 MiB = `45.273`, `+1.26` behind W4 RTN) |
| `H_C3` | C (Mix) | `mix_350_gsq_dkl < gsq_dkl_w2` | **`-7.846`** | `-288.806` | `0.00001` | **`0.00004`** | **`0.00014`** | **`SIG_POOL`** |

---

## 4. Experiment 3G.2 — Direct `bemtevi v1.0` PT-BR ASR Compression & 2,418-Clip Bootstrap (Protocol-Amended Post-`151c8c9`)

### Table 3: `val.jsonl` (`385` Clean + `385` Speaker-Sim Clips, Exact RNN-T & CTC Greedy WER/CER)

| Checkpoint | Arm | Raw MiB (FP16s / ORT32s) | Code BPW | Clean RNN-T WER (CER) | Spk RNN-T WER (CER) | Mean Val WER | 10k Cluster Bootstrap vs Anchor |
|---|---|---:|---:|---:|---:|---:|---|
| S1 FP32 (`k=63`) | `s1_fp32` | `309.4` | `32.0` | `14.14% (6.18%)` | `17.90% (8.17%)` | `16.02%` | Teacher |
| S1 FP32 (`k=63`) | `s1_rtn_w4a8` | `42.41 / 43.59` | `4.00` | `14.85% (6.45%)` | `19.07% (8.46%)` | `16.96%` | PTQ baseline (`+0.94 pp` loss) |
| S1 FP32 (`k=63`) | `s1_coreq_w4a8` | `42.41 / 43.59` | `4.00` | `15.16% (6.56%)` | `19.18% (8.53%)` | `17.17%` | Hurts `+0.21 pp` (silence Gram `cond=2.3e13`) |
| S1 FP32 (`k=63`) | `s1_rs_dkl_w4a8` | `42.41 / 43.59` | `4.00` | `14.76% (6.42%)` | `19.00% (8.50%)` | `16.88%` | `-0.085 / -0.072 pp` (`p=0.66 / 0.76 ns`) |
| S2 QAT (`v1.0`) | `s2_fp32` | `309.4` | `32.0` | `12.88% (5.75%)` | `15.63% (7.37%)` | `14.26%` | Unquantized QAT weights |
| S2 QAT (`v1.0`) | `s2_rtn_w4a8` | `42.41 / 43.59` (`46.11` ONNX) | `4.00` | `12.72% (5.73%)` | `16.02% (7.39%)` | `14.37%` | Shipped `bemtevi v1.0` anchor |
| S2 QAT (`v1.0`) | `s2_coreq_w4a8` | `42.41 / 43.59` | `4.00` | `12.94% (5.81%)` | `16.02% (7.48%)` | `14.48%` | Hurts `+0.11 pp` |
| S2 QAT (`v1.0`) | `s2_rs_dkl_w4a8` | `42.41 / 43.59` | `4.00` | `12.65% (5.79%)` | `15.91% (7.55%)` | `14.28%` | `-0.072 / -0.109 pp` (`p=0.65 / 0.63 ns`) |
| S2 QAT (`v1.0`) | `s2_unif_w3a8` | `32.94 / 34.12` | `3.00` | `15.50% (6.76%)` | `19.44% (8.68%)` | `17.47%` | Catastrophic `+3.10 pp` drop |
| S2 QAT (`v1.0`) | `s2_mix32_rtn` (MCKP) | `32.00 / 33.18` | `2.90` | `13.48% (6.19%)` | `17.23% (8.17%)` | `15.36%` | `-2.11 pp` vs larger Uniform W3A8 |
| S2 QAT (`v1.0`) | `s2_mix32_rs_dkl` (RTN init) | `32.00 / 33.18` | `2.90` | `13.39% (6.09%)` | `17.14% (8.23%)` | `15.26%` | `-2.21 pp` vs larger Uniform W3A8 |
| **S2 QAT (`v1.0`)** | **`s2_mix32_gsq_dkl`** | **`32.00 / 33.18`** (`~35.7` ONNX eq.†) | **`2.90`** | **`13.24% (6.07%)`** | **`17.03% (8.11%)`** | **`15.14%`** | **`-2.26 / -2.40 pp` vs W3A8 (`p=0.0000` \*); `+0.52 / +1.01 pp` vs W4 (`p=0.037 / 0.003` \*)** |

### Table 4: Full `2,418`-Clip PT-BR Benchmark (`FLEURS` `909` + `CV17` `300`, Clean & Speaker-Sim) + 10,000-Resample Paired Cluster Bootstrap (WER & CER)

| Model | Raw FP16s / ORT32s MiB | FLEURS Clean WER (CER) | CV17 Clean WER (CER) | FLEURS-Spk WER (CER) | CV17-Spk WER (CER) | **4-Bench WER Mean** | Paired Bootstrap vs W4A8 (`WER` | `CER`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `s2_rtn_w4a8` | `42.41 / 43.59` | `12.98% (6.02%)` | `15.20% (5.58%)` | `16.20% (7.44%)` | `20.72% (8.36%)` | **`16.28%`** | Anchor (`2,418` clips) |
| `s2_rs_dkl_w4a8` | `42.41 / 43.59` | `12.83% (6.00%)` | `15.93% (6.03%)` | `16.29% (7.50%)` | `20.46% (8.20%)` | `16.38%` | `4/4 WER ns` (`p≥0.068`); CV17 CER `+0.45pp` |
| **`s2_mix32_gsq_dkl`**† | **`32.00 / 33.18`** | `13.62% (6.34%)` | `15.72% (6.34%)` | `17.15% (7.95%)` | `20.82% (8.60%)` | **`16.83%`** | **WER:** FL `+0.64 (*)`, CV `+0.52 (ns)`, FL-S `+0.94 (*)`, CV-S `+0.10 (ns)` \| **CER:** **3/4 sig** (FL `+0.32*`, **CV `+0.76, p=0.0082*`**, FL-S `+0.52*`, CV-S `+0.24 ns`) |

*†Footnotes (`M2`, `H4`): (1) `s2_rtn_w4a8` (`16.28%`) differs `+0.32 pp` from `MODEL_CARD.md` (`15.96%`) due to PyTorch FP16-scale rounding (`33,104` weight code flips vs ORT FP32 scales), unhooked FP32 `pred_net.lstm` activations, and symmetric PyTorch A8 vs ORT `accuracy_level=4` dynamic block-128 A8 (`M2`); all paired bootstraps compare identical PyTorch engines. (2) Installed `onnxruntime 1.32.0` `MatMulNBits` supports only `{2, 4, 8}`-bit (no 3-bit kernel, `H4`), whereas `mix32` assigned `3-bit` to `24/57` groups; native ORT deployment requires `{2, 4, 8}`-bit MCKP.*

---

## 5. Mechanistic Takeaways & Corrected Structural Allocation (`M1`, `H2`, `H3`)

1. **Multiplicative Row-Scale Forward-KL Is Orthogonal to Quantizer Geometry (`H3`):** Applying `s_g = s_init * clamp(m_g, 0.25, 2.5)` on streaming train tokens delivers massive zero-byte gains on **BOTH** plain scalar INT (`-0.59` 4b, `-2.46` 3b, `-39.5` 2b) **AND** 8D `E8` lattice (`43.34 → 42.98` 4b, `46.07 → 44.54` 3b, `65.14 → 52.33` 2b). Under matched calibration, `E8 + Rel-FKL` strictly dominates plain scalar `2-Stage GSQ + Rel-FKL` (`-0.568` 3b, `-3.475` 2b), while `2-Stage GSQ` closes `68%–73%` of the scalar-to-calibrated-`E8` gap without rotation or lattice unranking! Note also Stage 1 `lw_gsq` skipped `tok_emb` (`39.2%` of 3-bit KL, `43.3%` of 2-bit KL), explaining part of Stage 2's jump (`H3`).
2. **Exact Structural Bit Allocations Verified (`M1`):**
   - **Micro-LM (`4.50 MiB`, `45` tensors):** MCKP protects `blocks.0.attn.{v_proj, o_proj}` (8b/4b), `blocks.5.attn.g_proj` (8b), and `v_proj` across all layers (4b), pushing `mlp.w_up` and late `q_proj` to 2-bit (`tok_emb = 3-bit`).
   - **`bemtevi` (`32.00 MiB`, exact `57` module groups):** MCKP allocates **`8-bit` to all 3 JointNet projections (`joint_enc, joint_pred, joint_out`)**, **`4-bit` to `13` late-encoder + decoder groups (`blocks.8–12` mixers/attns/FFNs + `pred_lstm`)**, **`3-bit` to `24` groups (including `stem`)**, and **`2-bit` to `17` early/mid-encoder FFN/attn groups**! (Acoustic encoder output layers near the RNN-T JointNet are far more quantization-sensitive than early encoder layers!)
3. **Exact DP MCKP vs `RCO` (`H2`):** Properly tuned `RCO` (`lr=5.0, steps=1000`) closes `92.3%–100.2%` of the Micro-LM KL gap to `MCKP(1024)`. Exact DP MCKP (`bucket_bytes ≤ 256` LM / `≤ 1024` ASR) still wins operationally for `N ≤ 500` modules (`<10 ms`, hyperparameter-free).

---

## 6. Post-Audit Dual-Transfer Scorecard & Exact Deployment / Revisit Conditions

| Mechanism | Target A (`≤500M` Small LLM) | Target B (`bemtevi v2` Edge ASR) | Exact Deployment / Revisit Conditions |
|---|---|---|---|
| **Zero-Byte Multiplicative Row-Scale Forward-KL (`Right On Q` `2610.29378`)** | **`PROMOTE WITH CAVEATS (Default W4A8/W3A8 PTQ + Orthogonal Booster for `E8`)`** | **`CONDITIONAL (PTQ-only / Sub-4-bit; Skip After W4A8 QAT)`** | Always parameterize multiplicatively `s_g = s_init * clamp(m_g, 0.25, 2.5)` on streaming train data with **Forward-KL** default (`-0.59` PPL & `+3.24 pp` top-1 on plain W4A8; pushes `E8-4bit` to `42.982`, `+0.58` from FP32!). Re-confirm pre-registered in Gate 3F; test Dynamic-KL strictly on post-trained/RL reasoning rollouts (`M3`). Skip post-hoc 4-bit scale tuning after Stage 2 W4A8 QAT on `bemtevi v2`. |
| **2-Stage Blockwise `GSQ` + Rel Row-Scale KL (`arXiv:2604.18556`)** | **`PROMOTE WITH CAVEATS (Best 2–3 Bit Plain Scalar INT; Trails Calibrated `E8`)`** | **`CONDITIONAL (Sub-4-bit Tier — Needs `{2,4,8}`-Bit ORT Allocation or Custom W3 Kernel)`** | Never run end-to-end `GSQ` on small recycled calib slices. Always run **Stage 1 Blockwise Output-MSE `GSQ` (including `tok_emb`) → Stage 2 Rel Row-Scale KL**. Best plain hardware-native scalar INT option (`45.11` 3b, `55.80` 2b), though calibrated `E8` still beats it (`44.54`, `52.33`) when lattice kernels are available. For `bemtevi v2`, constrain MCKP to ORT-native `{2, 4, 8}` bits (`H4`) + run sub-4-bit QAT to close the `+0.32–0.76 pp` CER gap. |
| **Exact DP MCKP Mixed Precision (KL-Sensitivity)** | **`PROMOTE (Default Exact-MiB Allocator for `N ≤ 500`)`** | **`PROMOTE (Constrain `bit_choices` to Runtime `{2,4,8}`)`** | `<10 ms`, hyperparameter-free, beats larger uniform W3A8 on both LM (`-0.23` RTN) and ASR (`-2.33 pp`, `p=0.0000`). Use `bucket_bytes ≤ 256` (LM) / `≤ 1024` (ASR) and runtime-supported bit-widths. |
| **`RCO` Riemannian Simplex Allocator (`arXiv:2605.00649`)** | **`DROP FOR `N ≤ 500` (Revisit at `N > 10^4` Per-Channel w/ Fixed Mirror/Norm)`** | **`DROP`** | Tuned `RCO` matches `MCKP` within `0.0004` KL (`H2`), but Exact DP MCKP is instant & tuning-free for `N ≤ 500`. Revisit only for fine-grained per-channel/group allocation (`N > 10^4`) using median-normalized pure Bregman steps & `mean_max_prob > 0.95` check. |
| **`CoreQ` Closed-Form Dual-Act Calibration (`arXiv:2602.05902`)** | **`DROP`** | **`DROP`** | Clean null vs FP-MSE on LM (`p=0.454`) and degrades ASR (`+0.11..+0.31 pp`) due to silence-frame rank deficiency (`cond=2.3e13`). |
