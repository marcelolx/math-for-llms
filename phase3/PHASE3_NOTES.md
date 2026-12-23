# Phase 3 Factual Notes (`math-for-llms`)

*Keep this file strictly ≤60 lines of crisp, verified facts for clean-refresh handoffs between Gates 3A–3F.*

## Environment & Locked Baseline Anchors
- **Repo:** `C:\Users\marce\projects\math-for-llms` (`src/math_for_llms/phase3/`; `results/phase3_gate3{a,b,b_plus}/`).
- **Python:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (`torch 2.14.1+cu126`, GTX 1650 4 GB pure FP32, `mem_frac=0.78` -> `<3.2 GB`, Win 11 PS 5.1).
- **Locked Dense Anchors (3 seeds `42,43,44`, `1,500` st = `12.29M` tok, exact `282,624`-tok / `1,143,021`-byte `val.bin`):**
  - `3b_dense_3L` (`7.867M`, `3.87MiB`): FP32 **`47.866±0.064`** | `W4A8=49.923` | `decGPU=4.18ms`.
  - `3a_baseline` (`6L`, `12.589M`, `6.19MiB`): FP32 **`43.565±0.092`** (`1.34636` BPB) | `W4A8=45.203` | `RS1=44.759` | `E8=44.522` | `decGPU=8.03–8.31ms`, `decCPU=6.40–6.96ms`.
  - `3b_dense_12L` (`12L`, `22.031M`, `10.83MiB`): FP32 **`40.620±0.201`** | `W4A8=41.987` | `decGPU=16.98ms`.

## Gates 3A & 3B Summary (DONE — Audits `REVIEW.md`, `REVIEW_3B.md`: `PASS WITH CAVEATS`)
- **3A:** `Recirculation`/`Latent FB`/`Block AttnRes`/`FB+AttnRes` = `DROP`; `x0_resid` (`43.438±0.054`, Holm-null vs `emb_gain`) = weak `CONDITIONAL`.
- **3B:** `emb_gain` (`43.567`) = `DROP`; `InfiLoop` (`2610.11570`, paper-closest `50.420`; post-hoc `z=δ+AdaLN` Holm-null `0.171/0.544`) = `DROP (revisit w/ deep sup)`; `LOOM+AdaLN` (`6Lx2=42.020`, `-1.545` iso-tok `ph=0.0236`, loses `-4.93` to iso-FLOP `6L` `36.852` at ~1 TPP) = `CONDITIONAL`.

## Gate 3B+ Factual Summary (DONE — Audit `REVIEW_3B_PLUS.md`: `PASS WITH CAVEATS`; details: `GATE3B_PLUS_REPORT.md`)
- **Verified harness (`PASS`):** `0` init mismatches (68/82 shared tensors), `43` trained + `2` eval-only JSONs all `282,624` val tok, `max_vram=2498 MiB`, `0.00` causal leak on 13 trained ckpts (`T=96`), KV parity `≤2.86e-5`, all 16 Holm stats reproduced exactly.
- **3B+.0 `R=1` Folded Affine+Gate:** `direct_ag` (`+13.8k` params) = **`43.355±0.069`** (`Δ=-0.210, p=0.0053, ph_A=0.0475`, pooled `m=16` `0.058`; W4A8 gap widens `+0.103` on 3/3 seeds -> `W4A8 Δ=-0.107, ph=0.077`). `adaln_r1` (const-fold `27KB` FP16, `s42` reused from 3B) = **`43.256±0.186`** (`Δ=-0.309, p=0.058, ph_A=0.288`; persists `36.530` vs `36.852` on `s42` at `2,642` st). Algebraic weight-fold adds `+16,128` unquantized FP biases (`31.5KB` FP16, `diff ≤2.1e-5` at `4×128`), hits `1.00×` lat (`8.01ms` GPU / `6.70ms` CPU), 3-seed W4A8 `44.862` (`Δ=-0.341, p=0.121`).
- **3B+.1 `OmegaLoop` (`1+4×R+1`, `12.59M`):** Iso-FLOP `6L` (`2,261` st) hits **`38.445±0.038`**, crushing `CLR R=2` (`43.181`, `+4.74, ph=0.0002`), post-hoc unshifted-`k=1` `SRP R=2` (`43.830`, `+5.39, ph=0.0008`), & `SRP R=4` (`44.222`). Shifted-`k=1` `SRP` = `45.125`. Batched `B=R` SRP decode stays flat at `B=1` (`8.70→8.86ms` GPU) and `B=32` (`3,521` vs `3,520 tok/s` vs `CLR 2,250`), though current-token serial depth is only `6L`.
- **3B+.2 `U-MoLT` (`3×2+3`):** `MoLT-KV` L2 beats L1 (`-0.313, p=0.0006`), but full model is null vs `6L` (`43.466, p=0.473`), loses `+5.02` to iso-FLOP `6L` (with `1.36×` more train GMACs!), and loses High-TPP (`45.128` vs `43.777` s42).
- **3B+.3 `Final-Loop Mixtures` (`3L×2+FLM` vs `3L×3`):** Ties PPL (`45.513` vs `45.430, p=0.759`) & unbiased `3a_base`-anchored top-10% NLL (`9.321` vs `9.323, p=0.822`) at **`+17.7%` extra train/infer FLOPs (`2× lm_head`)** (`1.39×` GPU / `1.26×` CPU vs `R=3`, `0` extra KV).
- **3B+.4 High-TPP (`d=160, 4L`, `41–62` ne-TPP / `19.4` tot-TPP, `lm_head=49.6%`):** Iso-tok `4L` `45.704` (`W4A8=50.863`); iso-FLOP `4L` (`8,811` st, `1.80` passes) **`43.934`** (`W4A8=50.203`). `LOOM 4L×2+AdaLN` (`44.136`, `-1.57` vs iso-tok `ph=0.0032`) loses FP32 `3/3` to iso-FLOP (`+0.202, p=0.123`) with a **non-significant** W4A8 edge (`49.076, Δ=-1.127, p=0.091, ph=0.273`; W4 gap tracks tokens + AdaLN confound). `SRP 1+2×3+1` (`44.225`, `-1.48` iso-tok `ph=0.0116`, `+0.291` vs iso-FLOP `ph=0.069`) runs `5.99ms` GPU / `4.15ms` CPU.
- **Carry-Forward Guardrails for Gate 3C:** Commit machine-enforced `gate3c_prereg.json` (SHA-256 here) with pooled Holm; include `adaln_r1`/`direct_ag` in dense controls; verify causality/KV/state parity at `T=256`; benchmark decode at `B=1` & `B=32`.

## Gate Status & Dual-Transfer Scorecard
*(Target A = Small LLM ≤500M; Target B = Edge ASR `bemtevi v2` 80–120M ONNX W4A8)*
- **Gate 3A/3B:** `Recirc`/`LatentFB`/`AttnRes`/`emb_gain`/`InfiLoop` = `DROP`/`DROP`; `x0_resid` = weak `COND`/`COND`; `LOOM+AdaLN` = **`CONDITIONAL (weak)` / `CONDITIONAL (weak)`** (not W4A8-validated).
- **Gate 3B+ (`DONE` — audited `PASS WITH CAVEATS`, H1/H2/M1–M4 resolved):**
  - `R=1 Folded Affine+Gate`: Target A = **`PROMOTE (low-risk default)`** | Target B = **`CONDITIONAL`** (untested on W4A8 ASR; `direct_ag` widens W4 gap `+0.10`; weight-fold adds `16.1k` FP biases)
  - `OmegaLoop CLR`: Target A = **`DROP`** | Target B = **`DROP`**
  - `OmegaLoop SRP (k1u)`: Target A = **`CONDITIONAL (weak)`** (post-hoc arm; loses 3/3 FP32 to iso-FLOP even at High-TPP; `2×` KV) | Target B = **`DROP`**
  - `U-MoLT / MoLT-KV`: Target A = **`DROP`** | Target B = **`DROP`**
  - `Final-Loop Mixtures`: Target A = **`DROP (revisit)`** (ties only at `+17.7%` train/infer FLOPs) | Target B = **`DROP`**
- **Next Gates:** **3C** (`ParaTTT` FP32 + `3:1 NoPE` + MQAR) → **3D** (`Engram`) → **3E** (`StepJEPA`+`STRAT`) → **3F** (Composition) → **3G** (`GSQ-RCO`+Row-Scale KL) → **3H** (`FWEM-Mini`).
