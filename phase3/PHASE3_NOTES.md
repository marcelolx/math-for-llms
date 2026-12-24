# Phase 3 Factual Notes (`math-for-llms`)

*Keep this file strictly ≤60 lines of crisp, verified facts for clean-refresh handoffs between Gates 3A–3H.*

## Environment & Locked Baseline Anchors
- **Repo:** `C:\Users\marce\projects\math-for-llms` (`src/math_for_llms/phase3/`; `results/phase3_gate3{a..h}/`).
- **Python (Win CUDA):** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (`torch 2.14.1+cu126`, GTX 1650 4 GB pure FP32, `mem_frac=0.78` -> `<3.2 GB`). **(Mac MPS):** `/Users/marcelolx/projects/math-for-llms/.venv/bin/python` (`torch 2.16.0`, M4 Pro 24 GB; matches CUDA within `0.016` PPL!).
- **Locked Dense Anchors (3 seeds `42,43,44`, `1,500` st = `12.29M` tok, exact `282,624`-tok / `1,143,021`-byte `val.bin`):**
  - `3b_dense_3L` (`7.867M`): FP32 `47.866±0.064` | `W4A8=49.923`.
  - `3a_baseline` (`6L`, `12.589M`): FP32 **`43.565±0.092`** (`1.34636` BPB) | `W4A8=45.203` (`+1.638`) | `RS1=44.759` | `E8=44.522` | MPS anchor `3d_mps_baseline = 43.549±0.077`.
  - `3b_dense_12L` (`12L`, `22.031M`): FP32 `40.620±0.201` | `W4A8=41.987`.

## Gates 3A–3B+ Summary (DONE — Audits `REVIEW.md`, `REVIEW_3B.md`, `REVIEW_3B_PLUS.md`: `PASS WITH CAVEATS`)
- **3A/3B:** `Recirc`/`LatentFB`/`AttnRes`/`emb_gain`/`InfiLoop` = `DROP`; `x0_resid` (`43.438`) & `LOOM+AdaLN` (`6Lx2=42.020`, loses iso-FLOP at 1 TPP; HTPP W4 NS `ph=0.273`) = weak `CONDITIONAL`.
- **3B+:** **`R=1` Folded Affine+Gate** (`direct_ag` `43.355`, `ph_A=0.0475`, M4 rep `43.357, ph_all=0.0069`; `adaln_r1` `43.256`, weight-fold `+16.1k` FP biases, `1.00×` lat) = **`PROMOTE (Target A)` / `CONDITIONAL (Target B)`**. `CLR`/`U-MoLT`/`FLM` = `DROP`; `SRP (k1u)` = weak `CONDITIONAL / DROP`.

## Gate 3C Summary (DONE — Audit `REVIEW_3C.md`: `PASS WITH CAVEATS`; `prereg SHA-256: b116063e16b9...`)
- **`3c_hybrid_swa_nope`** (`4` SWA64-RoPE `[0,1,3,4]` + `2` Global-NoPE Gated `[2,5]`, `12.593M`, `-1.6%` MACs): **`42.567±0.137`** (**`Δ=-0.998, ph_pool=0.0169` SIG_POOL!**) | **`W4A8=44.163` (`Δ=-1.040, ph=0.0009`)** | `2.91×` smaller 4K KV (`4224 KiB`), `2.65×` GPU / `2.17×` CPU `B=32` speedup @4K. Composes w/ `direct_ag` -> **`42.382±0.160`** (`W4A8=44.014`, `RS1=43.470`, `E8=43.315`).
- **`ParaTTT (N=2)`:** Passes `TTT-On−Off` (`Δ=-219..-245`, `ph_pool≤0.0125`) & flat `384 KiB` state, but loses short LM & widens W4A8 gap `+0.87–0.88` -> weak `CONDITIONAL (≥12K)` / `DROP`.

## Gate 3D Summary (DONE on M4 Pro MPS — Audit `REVIEW_3D.md`: `PASS WITH CAVEATS`; `prereg SHA-256: 700cfc2d01b5...`)
- **All 11/11 LM pre-reg hypotheses pass pooled Holm (`ph_lm≤0.015`, `ph_all≤0.044`):**
  - **`3d_engram_narrow`** (`65,536×32`, `12.79M` active, `15.29 MiB` W4+RAM4): **`41.739±0.065`** (**`-1.486` vs iso-FLOP `43.225`, `ph_all=0.0069`**), beats iso-byte `wide` (`42.284`) by `-0.545` (`ph_lm=0.0146`), scales to **`40.939`** (`262k×32`), composes w/ `direct_ag` (**`41.518`**), crushes High-TPP `4L` by **`-5.64` FP32 / `-7.52` W4R8**, & jumps 32k facts `9.36%→99.97%` (~0% unified-RAM overhead). Caveats: unseen-2g OOD regress `+0.022..+0.101` nats; sparse Adam in 3F.

## Gate 3E Summary (DONE on M4 Pro MPS — Audit `REVIEW_3E.md`: `PASS WITH CAVEATS`; `prereg SHA-256: c25861f906a4...`)
- **0/20 pooled Holm sig (0 mechanisms promoted to 3F; `55` runs, `0.00e+00` FP64 KV & trained STRAT Data→Type leak, ZERO GPL):**
- **Clean-room `STRAT`:** `3e_lm_strat_alt` (`12.59M`, `-25%` KV) loses 3/3 seeds on WikiText FP32 (`44.202` vs `43.558`, `+0.644, p=0.0090, ph_C=0.045`), W4A8 (`46.016, +0.784`), and MPS decode (`1.46ms` B1, `-14.8%` B32); pure `STRAT` collapses ProntoQA (`49.8%` OOD) & adds `76` ModArith errors -> **`DROP`**.
- **`StepJEPA` + `ReJEPA` + `SIGReg`/`SADL`:** `ReJEPA log-cosh` null/worse vs MSE (`p=0.18–0.83`) -> **`DROP`**; all 4 `StepJEPA` arms failed ID (`50.0%` ProntoQA) due to Stage-2 `S+1`/detached-halt confounds -> **`DROP` (fix ID first)**; `MSE+SIGReg` (`erank 3.6→11.3`) & `+SADL` (`52.9%` OOD probe, up to `80%`, `s42` collapse) -> weak **`CONDITIONAL (research tool)`**.

## Gate 3G Summary (DONE on Win GTX 1650 — Audit `REVIEW_3G.md`: `PASS WITH CAVEATS`; `prereg SHA-256: 1c9afe3285a0...`, `151c8c9`)
- **Clean-room (`0` AGPL, `bemtevi` read-only `0` diffs, exact `int8`+`fp16` scales, `peak_vram≤3,194 MiB`, `0.000e+00` stat diff):**
- **Pre-reg `3G.1` (`2/12` pooled-Holm sig: `H_B4`, `H_C3`):** Additive `lr=2e-3` overshot 4-bit scales (`44.107` vs RTN `44.014`); end-to-end `GSQ` overfit recycled `65k` tok (`49.414` 3b vs frozen `rs_dkl_w3 46.422`; `rs_dkl_w2` cut `103.67→67.46`).
- **Exploratory `3G.1b` + Post-Audit Calibrated `E8` Control (`409k` streaming tok, mult `s_g=s_init*clamp(m_g)`, Forward-KL default per `M3`):**
  - **4-bit (`6.227 MiB`, 0 extra B):** Plain scalar **`rel_fkl_w4=43.425`** (`-0.590` vs RTN, `p=0.0069`; `top1 86.81%→90.05%`); orthogonal **`e8_4bit_rel_fkl=42.982`** (`+0.577` from FP32, `-0.443` vs scalar, `p=0.00034`!).
  - **3-bit (`4.727 MiB`) & 2-bit (`3.226 MiB`):** 2-stage Blockwise `GSQ` + Rel-FKL hits **`45.112`** (3b) & **`55.801`** (2b) in plain scalar INT (closing `68–73%` gap to cal-`E8`), while apples-to-apples **`e8+rel_fkl`** still wins (**`44.544`** 3b `p=0.0014`, **`52.326`** 2b `p=0.00058`, `H3`!). Mixed MCKP: `4.50 MiB = 45.273`, `3.50 MiB = 52.197`.
  - **`H2` (`RCO`):** Default `lr=0.15` under-converged (`max_p=0.45`); tuned `lr=5.0,st=1000` closes `92–100%` KL gap, but Exact DP MCKP stays default (`<10ms`, tuning-free for `N≤500`). `CoreQ` = null/hurts (`cond=2.3e13`).
- **`bemtevi v1.0` (`3G.2`, protocol-amended post-`151c8c9`, `H1`):** Post-QAT 4-bit Row-Scale KL = **NULL** (`2,418`-clip `16.38%` vs `16.28%`, `4/4 ns`). **MCKP `32.00 MiB` (`57` grp: `8b=JointNet`, `4b=L8–12+LSTM`) + Blockwise `GSQ` + Rel-DKL** crushes larger `W3A8` (`-2.26/-2.40 pp, p=0.0`) & hits `16.83%` 4-bench WER (`+0.55 pp`), **but** degrades `3/4` CER (CV17 `+0.76*`) & ORT `1.32.0` lacks 3-bit `MatMulNBits` (`H4` -> use `{2,4,8}`-bit + QAT in `v2`!).

## Gate 3H Summary (DONE on Win GTX 1650 — Audit `REVIEW_3H.md`: `PASS WITH CAVEATS`; `prereg SHA-256: 8da85c24f654...`)
- **10/15 family-Holm (`8/15` pooled) sig (`0.378 MiB` INT8 lossless):** **`Forget-Sparse FWEM`** (`98.86%` OOD8 Gist, `+26.76pp` vs Vanilla, `0%` inter-chunk stale) + **`5 KiB` Verbatim** (`100%` VerbEM, `99.84%/99.64%` Gist) -> **`PROMOTE (w/ H1–H3 Phase 5 caveats)`** | `DROP`. `MaxRL` Read-Gate = weak **`CONDITIONAL`** (`0/4` confirmatory; `n=1` exploratory seed).

## Gate Status & Dual-Transfer Scorecard (`Target A ≤500M LLM` | `Target B bemtevi v2 ASR W4A8`)
- **3A–3B+ (`DONE`):** **`R=1 Folded Affine+Gate`** = **`PROMOTE`** | `CONDITIONAL`; rest = weak `COND` / `DROP`.
- **3C (`DONE`):** **`2:1 Local-SWA-RoPE + Global-NoPE Gated Attn`** = **`PROMOTE`** | `CONDITIONAL`; `ParaTTT` = weak `COND`/`DROP`.
- **3D (`DONE`):** **`DeepSeek Engram` + `HashTrace` + `direct_ag`** = **`PROMOTE (RAM/OOD caveats)`** | `CONDITIONAL (weak dec)`.
- **3E (`DONE`):** `StepJEPA` / `ReJEPA` / `STRAT` = `DROP` | `DROP`; `SIGReg+SADL` = weak `COND (research)` | `DROP`. (0 promoted to 3F.)
- **3G (`DONE`):** **`Zero-Byte Mult. Row-Scale FKL`** (`+E8` orthogonal!) = **`PROMOTE (w/ caveats)`** | `CONDITIONAL (PTQ/sub-4b)`; **`2-Stage Blockwise GSQ`** = **`PROMOTE (plain scalar 2–3b)`** | **`CONDITIONAL ({2,4,8}-bit ORT)`**; **`Exact DP MCKP`** = **`PROMOTE`** | **`PROMOTE ({2,4,8}-bit)`**; `RCO` (`N≤500`) / `CoreQ` = `DROP`.
- **3H (`DONE`):** **`Forget-Sparse FWEM` + `5 KiB` Verbatim** = **`PROMOTE (H1–H3 caveats)`** | `DROP`; `MaxRL` = weak `COND` | `DROP`.
- **Active (Final Gate 9/9):** **3F** (`RUNNING` on MacBook Pro M4 Pro `gate-3f` — Grand Composition Bake-Off combining `3B+`, `3C`, `3D`!).
