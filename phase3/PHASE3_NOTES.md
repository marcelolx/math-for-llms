# Phase 3 Factual Notes (`math-for-llms`)

*Keep this file strictly ≤60 lines of crisp, verified facts for clean-refresh handoffs between Gates 3A–3H.*

## Environment & Locked Baseline Anchors
- **Repo:** `C:\Users\marce\projects\math-for-llms` (`src/math_for_llms/phase3/`; `results/phase3_gate3{a,b,b_plus,c,d}/`).
- **Python (Win CUDA):** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (`torch 2.14.1+cu126`, GTX 1650 4 GB pure FP32, `mem_frac=0.78` -> `<3.2 GB`). **(Mac MPS):** `/Users/marcelolx/projects/math-for-llms/.venv/bin/python` (`torch 2.16.0`, M4 Pro 24 GB; matches CUDA within `0.016` PPL!).
- **Locked Dense Anchors (3 seeds `42,43,44`, `1,500` st = `12.29M` tok, exact `282,624`-tok / `1,143,021`-byte `val.bin`):**
  - `3b_dense_3L` (`7.867M`): FP32 `47.866±0.064` | `W4A8=49.923`.
  - `3a_baseline` (`6L`, `12.589M`): FP32 **`43.565±0.092`** (`1.34636` BPB) | `W4A8=45.203` (`+1.638`) | `RS1=44.759` | `E8=44.522` | MPS anchor `3d_mps_baseline = 43.549±0.077`.
  - `3b_dense_12L` (`12L`, `22.031M`): FP32 `40.620±0.201` | `W4A8=41.987`.

## Gates 3A–3B+ Summary (DONE — Audits `REVIEW.md`, `REVIEW_3B.md`, `REVIEW_3B_PLUS.md`: `PASS WITH CAVEATS`)
- **3A/3B:** `Recirc`/`LatentFB`/`AttnRes`/`emb_gain`/`InfiLoop` = `DROP`; `x0_resid` (`43.438`) & `LOOM+AdaLN` (`6Lx2=42.020`, loses iso-FLOP at 1 TPP; HTPP W4 NS `ph=0.273`) = weak `CONDITIONAL`.
- **3B+:** **`R=1` Folded Affine+Gate** (`direct_ag` `43.355`, `ph_A=0.0475`, M4 rep `43.357, ph_all=0.0069`; `adaln_r1` `43.256`, weight-fold `+16.1k` FP biases, `1.00×` lat) = **`PROMOTE (Target A)` / `CONDITIONAL (Target B)`**. `CLR`/`U-MoLT`/`FLM` = `DROP`; `SRP (k1u)` = weak `CONDITIONAL / DROP`.

## Gate 3C Summary (DONE — Audit `REVIEW_3C.md`: `PASS WITH CAVEATS`; `prereg SHA-256: b116063e16b9...`)
- **`3c_hybrid_swa_nope`** (`4` SWA64-RoPE `[0,1,3,4]` + `2` Global-NoPE Gated `[2,5]`, `12.593M`, `-1.6%` MACs): **`42.567±0.137`** (**`Δ=-0.998, ph_pool=0.0169` SIG_POOL!**) | **`W4A8=44.163` (`Δ=-1.040, ph=0.0009`, gap `+1.596`)** | `RS1=43.787` | `E8=43.490` | `2.91×` smaller 4K KV (`4224 KiB`), `2.65×` GPU / `2.17×` CPU `B=32` speedup @4K (`enable_gqa=True`). Composes w/ `direct_ag` -> **`42.382±0.160`** (`W4=44.014`, `-1.082` vs `dense_ag`, `ph=0.025`).
- **`ParaTTT (N=2)` (unit-L2 `q/k` + NLMS stabilized):** Passes all 4 `TTT-On − Off` guardrails (`Δ=-219` to `-245` PPL, `ph_pool≤0.0125`) & holds flat `384 KiB` state + `18.19–18.49%` 4× token-set tracking (vs `0.44%` RoPE; H1 caveat: key-blind elimination shortcut -> fix MQAR `Q=4/16` + deranged ctrl in 3F), **but** loses short LM (`hybrid 43.853`, `pure 47.939` vs iso-FLOP `41.516`) & widens W4A8 gap `+0.87–0.88` (`ph≤0.041`).

## Gate 3D Summary (DONE on M4 Pro MPS — Audit `REVIEW_3D.md`: `PASS WITH CAVEATS`; `prereg SHA-256: 700cfc2d01b5...`)
- **All 11/11 LM pre-reg hypotheses pass pooled Holm (`ph_lm≤0.015`, `ph_all≤0.044`):**
  - **`3d_engram_narrow`** (`L1–L2`, `2g+3g`, `65,536×32`, `12.79M` active, `15.29 MiB` W4+RAM4): **`41.739±0.065`** (**`-1.486` vs iso-FLOP `43.225`, `ph_all=0.0069`**), `W4+RAM8=43.061` / `W4-all=43.074`, `On-Off=-13.425`.
  - **`HashTrace` law confirmed:** `narrow` beats iso-table-byte `wide` (`16,384×128`, `42.284`) by **`-0.545` PPL (`ph_lm=0.0146`)** w/ `4×` fewer active proj params.
  - **`3d_engram_large`** (`262,144×32`, `42.29 MiB` W4+RAM4, `0` extra FLOPs): **`40.939±0.107`** (`W4+RAM8=42.141`, `On-Off=-18.479`, 89% of `6L→12L` gap).
  - **Additive w/ `direct_ag`:** `3d_engram_narrow_plus_ag` = **`41.518±0.069`** (`-0.221` over `narrow`, `ph_all=0.023`; `W4+RAM8=42.813`).
  - **High-TPP `4L` (`48M` tok):** `engram_narrow` hits **`39.736±0.071`** (`W4+RAM8=43.057`), **crushing iso-FLOP `4L` (`45.375`/`50.581`) by `-5.639` FP32 (`ph_all=0.00051`) & `-7.523` W4+RAM8** while cutting relative W4 nat gap (`p=0.048`). 32k facts: **`99.97%` vs `9.36%` dense** (`Off=0.04%`). Unified-RAM overhead ~0% (`1.84ms` vs `1.80ms` MPS).
  - **Caveats for 3F:** Unseen-2g OOD regresses `+0.022..+0.101` nats -> track OOD & sparse Adam (`engram_lr=3e-3` hit `41.490` on s42!) in 3F; eager gather needs fused kernel.

## Gate 3H Summary (DONE on Win GTX 1650 — Audit `REVIEW_3H.md`: `PASS WITH CAVEATS`; `prereg SHA-256: 8da85c24f654...`, commit `5ea07ca`)
- **10/15 family-Holm (`8/15` pooled) sig (`peak_vram≤2,756 MiB`, `0` leaks, `0.0%` `Mem-Off`, `0.5–0.9%` key-deranged):**
  - **Core `FWEM` (`5.49M`, `1.50 MiB` FP32 -> `0.378 MiB` INT8 per-chunk lossless `Δ≤0.03pp`, 0 test-time grads):** Vanilla hits `99.25%` ID4 (`On-Off=+99.25, ph_pool=2.5e-5`; `M1`: `W1` recency drift) **but collapses to `72.10%` on 2× OOD8** & **`0.00%`** 6-tok VerbEM.
  - **Upgrade A (`3h_fwem_forget_sparse`, top-24/768 + delta forget `β`):** Holds **`98.86%` OOD8 Gist (`+26.76pp, ph_pool=0.0499`)**, **`98.96%` OOD8 Ovw (`+24.09pp, ph_fam=0.041`)**, **`0.00%` ID4 stale (`3/3` seeds)**, `W4A8+INT8=99.12%`, `10.7ms/chunk` GPU `B=1`.
  - **Upgrade C (`3h_fwem_plus_verbatim`, `+5 KiB` 256-slot eviction hash):** **`99.84%` ID4 / `99.64%` OOD8 Gist + `100.00%` VerbEM** (`768/768` vs `0/768`, `W4A8+INT8=99.80%/100%`, `100%` orthogonal ablation).
  - **Upgrade B (`MaxRL` Read-Gate RL):** Pre-reg Fam-C `0/4` NS (`M2`: both RL arms always-read `F1=66.7%`, `Sup=0.92%` under `<no_mem>` shift); clean `MaxRL>GRPO` edge on `n=1` exploratory seed (`s43`, `+15.7pp P@4`) + anti-collapse -> weak **`CONDITIONAL`**.
  - **Phase 5 Audit Caveats (`H1–H3, M3–M4`):** Remove `x0`-bigram/`step_0` bypass (`h_ctx_only=3.5%`), add intra-chunk delta updates (`51.6%` new/`48.4%` stale), short-circuit `gate=0` + `<no_mem>` dropout (fixes OOD8 local drop `-6pp`), & replace oracle `q_key_tokens`.

## Gate Status & Dual-Transfer Scorecard (`Target A ≤500M LLM` | `Target B bemtevi v2 ASR W4A8`)
- **3A/3B/3B+ (`DONE`):** **`R=1 Folded Affine+Gate`** = **`PROMOTE`** | `CONDITIONAL`; `x0_resid`/`LOOM+AdaLN`/`SRP` = weak `COND`; rest = `DROP`.
- **3C (`DONE`):** **`2:1 Local-SWA-RoPE + Global-NoPE Gated Attn`** = **`PROMOTE (strong default)`** | `CONDITIONAL`; `ParaTTT+NoPE` = weak `COND (≥12K)` | `DROP`; Pure `ParaTTT` = `DROP (revisit ≥16K)` | `DROP`.
- **3D (`DONE`):** **`DeepSeek Engram` + `HashTrace` + `direct_ag`** = **`PROMOTE (RAM & OOD caveats)`** | `CONDITIONAL (weak decoder; DROP encoder)`.
- **3H (`DONE`):** **`Forget-Sparse FWEM` (`0.38 MiB` INT8) + `5 KiB` Verbatim** = **`PROMOTE (w/ H1–H3 Phase 5 caveats)`** | `DROP`; **`MaxRL` Read-Gate** = weak **`CONDITIONAL`** | `DROP`.
- **Active Now:** **3E** (`StepJEPA`+`ReJEPA`+`STRAT`, `RUNNING` on MacBook Pro M4 Pro `gate-3e`).
- **Next Up:** **3F** (Composition Bake-Off: `2:1 SWA+NoPE` + `Engram narrow` + `R=1 direct_ag` + `3E` winners + `Q=4/16` MQAR + OOD!) → **3G** (`GSQ-RCO` + Row-Scale Dynamic-KL PTQ).
