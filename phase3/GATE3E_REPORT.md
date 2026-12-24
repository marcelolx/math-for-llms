# Phase 3 — Gate 3E Technical Report: `StepJEPA` + `ReJEPA` + `SIGReg`/`SADL` & Clean-Room `STRAT`

**Branch:** `gate-3e` (zero-conflict dedicated Gate 3E artifacts; shared `results.tsv` / `PHASE3_NOTES.md` / `PHASE3_TASK.md` untouched)  
**Hardware:** Apple M4 Pro MacBook Pro (24 GB unified memory, PyTorch `2.16.0` MPS FP32, `caffeinate -is`)  
**Pre-Registration:** [`results/phase3_gate3e/gate3e_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3e/gate3e_prereg.json)  
**Pre-Registration SHA-256 (locked BEFORE training):** `c25861f906a429056612803687be8119440cd9005c86ad945903db9fb9e45b93`  
**Machine-Generated Artifacts:** [`summary_gate3e.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3e/summary_gate3e.json), [`analysis_gate3e.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3e/analysis_gate3e.json), [`results_3e.tsv`](file:///Users/marcelolx/projects/math-for-llms/phase3/results_3e.tsv), [`REVIEW_3E.md`](file:///Users/marcelolx/projects/math-for-llms/phase3/REVIEW_3E.md)  
**Independent CPU Audit Verdict:** **`PASS WITH CAVEATS`** ([`REVIEW_3E.md`](file:///Users/marcelolx/projects/math-for-llms/phase3/REVIEW_3E.md); all auditor claims H1, H2, M1–M4, L1–L5 were independently reproduced in Python before finalizing this report).  
**License Compliance:** **100% Clean-Room.** ZERO GPL code from `Mondego/strat` was fetched, read, or copied; the orthogonal `Data`/`Type` split in [`models_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/models_3e.py) was implemented purely from first-principles mathematics.

---

## 1. Executive Verdict (Post-Audit)

Gate 3E evaluated two orthogonal families of non-standard Transformer structure across **55 3-seed runs** (`49` synthetic OOD reasoning runs across 2 benchmarks + `6` WikiText-103 LM runs on the full immutable `282,624`-token `val.bin`). **All Gate 3F `DROP` decisions stand (zero Gate 3E mechanisms promote to Gate 3F)**, and **0 of 20** pre-registered confirmatory tests clear the primary pooled `m=20` Holm-Bonferroni threshold (`p_holm_pool < 0.05`). Two independently verified experimental confounds (**H1** on ModArith stopping and **H2** on StepJEPA Stage-2 ID convergence) restrict how the synthetic reasoning failures may be interpreted and are documented transparently below:

1. **Clean-Room `STRAT` Orthogonal `Data`/`Type` Split (`arXiv:2609.32927`) — `DROP` for both Target A & Target B (Cleanest, Most Decisive Finding):**
   - **WikiText-103 LM (`12.59M` `6L`, 3 seeds, full `282,624` val tok):** Our M4 Pro MPS baseline (`43.558 ± 0.064` PPL, `1.34630` BPB) reproduces both Gate 3D M4 Pro (`43.549 ± 0.077`) and Gate 3A Windows GTX 1650 (`43.565 ± 0.092`) within `0.009` PPL. Iso-parameter `3e_lm_strat_alt` (odd `[1,3,5]` STRAT + even `[0,2,4]` standard, `-25%` KV cache) **loses on 3/3 seeds** across every quality, PTQ, and GPU-speed metric: FP32 (`44.202, Δ=+0.644, p_raw=0.0090, p_holm_fam=0.0451, p_holm_pool=0.1714`), W4A8 (`46.016, Δ=+0.784, p_raw=0.0067, p_holm_fam=0.0400, p_holm_pool=0.1333`; W4A8 gap widens `+0.141` PPL on 3/3 seeds, `p=0.0124`), RS1-CQ4 (`+0.733, p=0.0072`), E8-4bit (`+0.717, p=0.0083`), MPS `B=1` decode at `T=64` (`1.459 vs 1.267 ms`, `1.15×`, `p=0.0016`), and MPS `B=32` decode at `T=32` (`17,500 vs 20,548 tok/s`, `-14.8%`, `p=0.0120`; CPU `B=1` `+7.2%` is non-significant, `p=0.1686`).
   - **OOD Reasoning:** Pure 6L `STRAT` (`-50%` KV) **collapses** on ProntoQA (`47.2% ID / 49.8% OOD`, `Δ=-24.4pp` vs Explicit CoT, `p_raw=0.0541`) because strict `Data` isolation starves 64-entity induction-head copying. Alternating `STRAT` (`-25%` KV) averages `82.9% ID / 72.0% OOD` (`p=0.8853`), driven by high seed variance: `s42 = 98.3% ID / 72.2% OOD`, `s43 = 50.3% ID / 49.7% OOD` (failed to grok within 1,500 steps), and **`s44 = 100.0% ID / 94.2% OOD`** (the single highest ProntoQA OOD seed in Gate 3E, beating all 3 standard CoT seeds `85.4 / 66.4 / 70.6%`). On ModArith, `HC3`/`HC4` (`25.8%`/`25.9%` ID) are **confounded by H1** (below): step-level inspection reveals `strat_pure_cot_s42` actually made **`76` step-level arithmetic errors** across 350 examples (`step_exact = 0.910–1.000` ID) vs **`0` errors** on both `explicit_cot` and `strat_alt_cot_s42` — meaning Pure STRAT degrades mod-97 arithmetic too.

2. **`StepJEPA` (`arXiv:2611.40377`) + `ReJEPA log-cosh` (`arXiv:2611.31910`) + `SIGReg` (`2603.19312`) / `SADL` (`2611.21596`) — `DROP` for deployment; `SIGReg+SADL` = `CONDITIONAL (unverified / high-variance research tool)`:**
   - **Critical Audit Caveat (H2 — Stage-2 ID Convergence Failure):** All four `StepJEPA` arms (including `stepjepa_no_jepa`) failed to converge even **in-distribution** (`49.9–50.9%` ProntoQA ID, `loss@1200 = 0.698–0.703 ≈ ln 2`; ModArith `1.9–2.6%` ID, `loss` rising from `3.53–3.78` at step 800 to `3.70–4.43` at step 1,200), even on `+SADL` seeds `s43/s44` where the frozen 64-way entity probe reached `94.3% / 95.1%` ID (`69.5% / 80.0%` OOD)! Independent verification confirmed three Stage-2 setup confounds: (1) the frozen Stage-1 ProntoQA teacher already predicts `TRUE/FALSE` at **`100.0%`** directly from step `S-1` slot 3, yet Stage-2 appended an unsupervised `S+1`-th readout pass (`latent_in_scale ≈ 0.044`); (2) detached `halt_head` + `homogeneous_steps=True` forced input-independent constant halting (`5.00 / 4.00 / 4.00` across both ID & OOD on `+SADL`); (3) only 600 pure-rollout steps ran with `loss_ans` backpropagated through `6 × (S+1)` layers. Therefore, while `StepJEPA` is clearly **`DROP`** for Gate 3F, Gate 3E **does NOT cleanly prove** that StepJEPA fails *solely* due to `6.6M` scale or OOD continuous drift.
   - **Representation & Anti-Collapse Findings (`0/14` StepJEPA tests clear `p_raw < 0.05`):**
     - **`MSE + SIGReg` (without SADL)** is the only arm that beats `no_jepa` cleanly on 3/3 seeds (ProntoQA `probeOOD: 15.7/12.4/13.1%` vs `3.0/2.8/3.2%`, post-hoc `p=0.0080`; `erank: 8.68/12.11/13.07` vs `3.55/2.36/4.99`, `p=0.0298`; ModArith `erank: 15.32/19.35/16.30` vs `4.15/5.16/6.19`, `p=0.0105`, hop-1 97-way probe `49.48%`).
     - **`+SADL` vs `SIGReg` alone:** Directionally huge on 2/3 ProntoQA seeds (`s43 = 69.5% OOD / erank 31.76`, `s44 = 80.0% OOD / erank 36.56`, late-hop 7–9 mean `33.76%`), **but `s42` still collapsed (`erank = 4.92`, `9.4%` OOD probe)**, keeping `HB5 p_raw=0.1469, p_holm=1.0`, while ModArith `+SADL` is strictly null (`p=0.9157`). Thus `SIGReg+SADL` is rated **`CONDITIONAL (unverified / high-variance research tool)`**, not a proven anti-collapse cure.
     - **`ReJEPA log-cosh` vs `MSE`:** Strictly null/slightly worse across all 4 tests (`HB1–4 p=0.1841–0.8252`); `MSE+SIGReg` beat `logcosh+SIGReg` on hop-1 probe on both tasks.
     - **`K=2` vs `K=4` slot ablation (`n=1`, s42 ModArith exploratory):** Halving slots dropped the s42 97-way probe from `9.98% / 5.33%` to `1.69% / 1.53%` despite `erank=17.81` (single-seed exploratory signal only, on a seed with chance task accuracy).

---

## 2. Harness Verification, Independent Audit & Benchmark Integrity

All pre-flight checks in [`verify_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/verify_3e.py) and post-training checks in [`analyze_gate3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/analyze_gate3e.py) were independently audited on CPU in [`REVIEW_3E.md`](file:///Users/marcelolx/projects/math-for-llms/phase3/REVIEW_3E.md) and cross-verified in Python:

| Check | Scope | Result | Status |
|---|---|---|---|
| Bit-identical init & forward parity vs Gate 3A `Phase3LM` | `68/68` tensors (`seed=42`) | `0` mismatches, logit diff `0.000e+00` | PASS |
| Clean-room `STRAT` `Data → Type` orthogonal isolation | All STRAT layers of 4 **trained** `.pt` ckpts (`lm_strat_alt`, `prontoqa_strat_{pure,alt}`, `modarith_strat_pure`) | value leak **`0.00e+00`**, grad leak **`0.00e+00`** | PASS |
| Strict causal prefix leak at full `T=256` | All 7 pre-flight archs + all 14 trained ckpts (`splits {1, 17, 37, 128, 255}`) | **`0.0e+00`** on every split | PASS |
| Parallel vs KV-cached sequential decode parity at `T=256` | 14 trained ckpts (CPU FP32 + MPS FP32) + **CPU FP64** on sharp-logit, STRAT & StepJEPA ckpts | FP32: LM `≤2.00e-5`, Rsn `≤1.25e-4` CPU (`rel ≤8.68e-6`); **FP64: `0.000e+00`** (proves pure FP32 rounding, zero KV bug) | PASS |
| Trained `StepJEPA` left-pad rollout parity | Both trained `stepjepa_logcosh_sigreg_s42` ckpts with **0–21 artificial pad tokens** (fixing L3) | max diff `4.77e-7` (ProntoQA) / `1.64e-5` (ModArith), `0/8` argmax mismatches | PASS |
| ProntoQA benchmark leakage & baselines | `E0..E63` Latin-square `(u+v)%8` (`2,509 / 512 / 1,008` edges) | **`0%` edge overlap**, fixed 70-tok prompt, majority `50.0%`, copy `48.2–49.6%` | PASS |
| ModArith benchmark leakage & stopping audit | `V0..V11` `(t+d1)%6` triples + step-level CoT decode audit | **`0%` `(V_t, V_d1)` overlap**, **`100%` `(V_t, V_d2)` overlap** (M3), **confounded `<EOT>` batch-`S` memorization** (H1) | **CAVEAT (H1, M3)** |
| WikiText-103 `val.bin` & raw JSON integrity | All 55 `3e_*.json` (6 LM + 49 reasoning) | **0 NaNs/Infs**, `6/6` LM JSONs = exact `282,624` val tokens / `1,143,021` val bytes, **0 Holm math discrepancies** | PASS |
| Programmatic TSV export (`phase3/results_3e.tsv`) | All 19 rows regenerated directly from raw `3e_*.json` | Fixes L1 (replaces hand-typed `vram_mib` estimates with exact JSON mean `peak_mem_mib`) | FIXED |

---

## 3. Experiment 3E.1 — `StepJEPA` + `ReJEPA` + `SIGReg`/`SADL` Results (3 Seeds `42, 43, 44`)

All reasoning arms share `d=256, 6L, heads=4, kv_heads=2, head_dim=64, mlp_hidden=1152, V=256` (`6.558M` base; `6.593M` = **`+0.54%`** for `StepJEPA K=4`). All 4 `StepJEPA` arms warm-start from the seed-matched `3e_*_explicit_cot` Stage-1 checkpoint and run the 1,200-step forward Coconut+StepJEPA curriculum (`150×4` progressive step replacement + `600` pure zero-explicit-token `S+1` rollout + detached halting head).

### 3.1 Task A — ProntoQA Multi-Hop Syllogistic Proofs (`ID: 3–5 hops`, `OOD: 7–9 hops`, 64-way Probe Chance = `1.56%`)

| Arm | ID Acc (FP32) | OOD Acc (FP32) | OOD Acc (W4A8) | Oracle-Step OOD | OOD Fwd Passes (vs CoT) | OOD ms/ex | Halt Step ID / OOD (True=9.0) | Frozen Probe ID / OOD | Late Hops 7–9 Probe | Latent `erank` (OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct_no_cot` | 50.00% | 50.00% | 50.00% | — | 1.00 (`35.2×`) | 0.41 | — | — | — | — |
| `explicit_cot` | **98.97%** | **74.15%** | **74.89%** | — | 35.21 (`1.00×`) | 2.30 | — | — | — | — |
| `stepjepa_no_jepa` | 49.89% | 50.11% | 49.96% | 49.96% | 5.37 (`6.55×`) | 1.19 | 4.38 / 4.37 | 3.47% / 3.00% | 3.13% | 3.63 |
| `stepjepa_mse_sigreg` | 50.93% | 50.45% | 50.22% | 50.82% | 5.06 (`6.96×`) | 1.20 | 4.12 / 4.06 | 27.14% / 13.75% | 2.83% | 11.29 |
| `stepjepa_logcosh_sigreg` | 50.85% | 50.11% | 49.89% | 50.63% | 5.18 (`6.79×`) | 1.22 | 4.15 / 4.18 | 9.71% / 6.35% | 3.47% | 9.52 |
| `stepjepa_logcosh_sigreg_sadl` | 50.00% | 49.93% | 49.89% | 49.44% | 5.33 (`6.60×`) | 1.19 | 4.33 / 4.33 (`5/4/4`) | **69.12% / 52.95%** | **33.76%** | **24.41** |

**Per-Seed Breakdown & Hop-by-Hop OOD Frozen Linear Probe Curve (64-way entity readout, trained ONLY on ID hops 1–5):**
- `stepjepa_no_jepa`: `2.7% → 2.9% → 3.6% → 3.1% → 3.3% → 2.2% → 3.1% → 2.8% → 4.0%` (`erank = 3.55 / 2.36 / 4.99`).
- `stepjepa_mse_sigreg`: `63.7% → 21.6% → 8.8% → 4.0% → 3.6% → 2.7% → 3.0% → 2.5% → 3.1%` (beats `no_jepa` 3/3 seeds: `probeOOD = 15.7% / 12.4% / 13.1%`, post-hoc `p=0.0080`; `erank = 8.68 / 12.11 / 13.07`, `p=0.0298`).
- `stepjepa_logcosh_sigreg`: `19.5% → 8.9% → 5.0% → 4.1% → 3.2% → 3.3% → 3.4% → 3.7% → 3.3%` (`probeOOD = 3.1% / 3.0% / 12.9%`; `erank = 5.79 / 7.08 / 15.70`).
- `stepjepa_logcosh_sigreg_sadl`: `80.7% → 65.1% → 61.2% → 56.8% → 53.5% → 38.7% → 37.7% → 32.0% → 25.4%`, **with bimodal seed variance**: `s42` collapsed (`probeID=17.9%, probeOOD=9.4%, erank=4.92`), whereas `s43` (`94.3% ID / 69.5% OOD, erank=31.76`) and `s44` (`95.1% ID / 80.0% OOD, erank=36.56`) maintained high linear entity decodability while still outputting chance `50.0%` ID/OOD answers (`loss@1200 = 0.700 / 0.700 / 0.703`, H2).

### 3.2 Task B — ModArith Signed Modular Arithmetic (`M=97`, `{+, -, r-}`, `ID: 3–6`, `OOD: 8–10`, 97-way Probe Chance = `1.03%`) — **CONFOUNDED BY H1**

| Arm | ID Acc (FP32) | OOD Acc (FP32) | OOD Acc (W4A8) | Oracle-Step OOD | OOD Fwd Passes (vs CoT) | OOD ms/ex | Halt Step ID / OOD (True=10.0) | Frozen Probe ID / OOD | Hop-1 / Hops 8–10 Probe | Latent `erank` (OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct_no_cot` | 1.06% | 0.89% | 0.85% | — | 1.00 (`23.0×`) | 0.41 | — | — | — | — |
| `explicit_cot` *(H1 confounded)* | **25.78%** | **2.22%** | **2.26%** | — | 23.01 (`1.00×`) | 1.17 | — | — | — | — |
| `stepjepa_no_jepa` | 2.61% | 1.30% | 1.78% | 1.96% | 4.89 (`4.71×`) | 1.17 | 3.87 / 3.89 | 6.02% / 4.14% | 10.70% / 1.83% | 5.17 |
| `stepjepa_mse_sigreg` | 1.92% | 1.33% | 1.19% | 1.45% | 5.41 (`4.25×`) | 1.18 | 4.41 / 4.41 | **13.11% / 7.15%** | **49.48%** / 1.07% | 16.99 |
| `stepjepa_logcosh_sigreg` | 2.31% | 1.41% | 1.71% | 1.37% | 5.74 (`4.01×`) | 1.15 | 4.73 / 4.74 | 10.49% / 5.85% | 39.04% / 1.05% | 15.20 |
| `stepjepa_logcosh_sigreg_sadl` | 2.61% | 1.22% | 1.22% | 1.56% | 5.57 (`4.13×`) | 1.12 | 4.57 / 4.57 | 9.90% / 6.03% | 34.55% / 1.55% | **17.25** |
| `k2_ablation (s42 only, n=1)` | 2.50% | 1.33% | 1.44% | — | 5.79 | 0.99 | — | 1.69% / 1.53% | (vs K=4 s42: 9.98% / 5.33%) | 17.81 |

**Verified H1 Root-Cause Diagnostic on ModArith `explicit_cot` (`25.78% ID / 2.22% OOD`):**
- Independent step-level CPU evaluation of all three `3e_modarith_explicit_cot` checkpoints (`s42, s43, s44`; 50 ex/step × 7 steps × 3 seeds = **1,050 ID & OOD examples**) revealed **`0` arithmetic errors and `0` operator/operand errors (`100.0%` exact non-commutative mod-97 arithmetic on every generated step!)**.
- The `~25.8%` ID / `2.2%` OOD exact-match score is a pure **`<EOT>` stopping confound**: `generate_modarith_sample` fixed `n_pre = 1` leading distractor followed by `S` contiguous target updates, while `sample_train_batch` defaulted to `homogeneous_steps=True` (all 64 examples in a batch share the same `S`). Replaying `np.random.default_rng(seed + 100)` confirmed each seed memorized the step count of its **final 1–2 training batches**:
  - `s42` (final batch `S=6`): generated literally **`6.00 [6–6]`** steps on every example → `100.0%` on `S=6`, `0–2%` on `S=3,4,5`, and `100%` exact arithmetic on the first 6 steps of OOD `S=8,9,10` before halting blindly at step 6!
  - `s43` (final batch `S=4`): generated **`4.12–4.22`** steps → `72.0%` on `S=4`, `0–2%` on `S=3,6`.
  - `s44` (final two batches `S=5, 6`): generated **`5.42–5.62`** steps → `52.0%` on `S=5`, `58.0%` on `S=6`, `0–2%` on `S=3,4`.
- **Consequence:** ModArith has **no valid OOD CoT baseline** (`HA4`/`HB4`/`HB8`), and `HC3`/`HC4` are **invalid as a "STRAT ties CoT" claim** because `3e_modarith_strat_pure_cot_s42` actually committed **`76` step-level arithmetic errors** across 350 examples (`step_exact = 0.910–1.000` ID) vs **`0` errors** on `explicit_cot_s42` and `strat_alt_cot_s42`.
- **Hop-1→Hop-2 probe cliff caveat (L5):** While `MSE+SIGReg` reaches `49.48%` 97-way probe at hop 1 before dropping to `2.67%` at hop 2, hop 1 reads clean discrete prompt tokens (`u_0 = latent_init`) whereas hop 2 is the first continuous feedback transition (`u_1 = final_norm(z_0) * 0.042 + latent_slot`), so this cliff conflates nonlinear mod-97 drift with the continuous feedback interface.

---

## 4. Experiment 3E.2 — Clean-Room `STRAT` Results (OOD Reasoning + WikiText-103 LM)

### 4.1 Synthetic OOD Reasoning (`6.56M` `6L`, 3 Seeds `42, 43, 44`)

| Task | Arm | KV Bytes/tok | ID Acc (FP32) | OOD Acc (FP32) | ID Acc (W4A8) | OOD Acc (W4A8) | OOD ms/ex | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ProntoQA | `explicit_cot` (Standard) | 3,072 B | **98.97%** | **74.15%** | **98.48%** | **74.89%** | 2.30 | Seeds OOD: `85.4 / 66.4 / 70.6%` |
| ProntoQA | `strat_pure_cot` (All 6L STRAT) | 1,536 B (`-50%`) | 47.19% | 49.78% | 49.15% | 51.37% | 1.14 | Collapses 3/3 seeds (`Δ=-24.4pp`) |
| ProntoQA | `strat_alt_cot` (Odd `[1,3,5]` STRAT) | 2,304 B (`-25%`) | 82.89% | 72.04% | 82.63% | 70.63% | 1.73 | Per-seed: `98.3/72.2%`, `50.3/49.7%` (ungrokked), **`100.0/94.2%`** |
| ModArith *(H1)* | `explicit_cot` (Standard) | 3,072 B | 25.78% | 2.22% | 24.78% | 2.26% | 1.17 | `0` arith errs / 1,050 ex (`<EOT>` H1 confound) |
| ModArith *(H1)* | `strat_pure_cot` (All 6L STRAT) | 1,536 B (`-50%`) | 25.75% | 2.29% | 23.36% | 2.00% | 1.00 | **`76` step arith errs on `s42`** (masked by H1!) |
| ModArith *(H1)* | `strat_alt_cot` (Odd `[1,3,5]` STRAT) | 2,304 B (`-25%`) | 25.89% | 2.48% | 26.03% | 2.30% | 1.09 | `0` arith errs on `s42` (`<EOT>` H1 confound) |

### 4.2 WikiText-103 Language Modeling (`12.59M` `6L`, `1,500` st = `12.29M` tok, Full `282,624`-tok `val.bin`, 3 Seeds)

| Arm | Params | KV/tok | FP32 PPL (mean±sd) | `val_bpb` | W4A8 PPL (gap) | RS1-CQ4 | E8-4bit | Train tok/s | Decode MPS B=1 (`T=64`) | Decode MPS B=32 (`T=32`) | Decode CPU B=1 (`T=64`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3e_lm_mps_baseline` | 12.589M | 3,072 B | **43.558 ± 0.064** | **1.34630** | **45.232** (`+1.674`) | **44.725** | **44.518** | 29,245 | **1.267 ms** | **20,548 tok/s** | **1.277 ms** |
| `3e_lm_strat_alt` | 12.588M | 2,304 B | 44.202 ± 0.107 | 1.35153 | 46.016 (`+1.815`) | 45.458 | 45.235 | 29,982 | 1.459 ms (`1.15×`) | 17,500 tok/s (`-14.8%`) | 1.369 ms (`1.07×`) |
| **Delta (`STRAT - Base`)** | **-0.005%** | **-25%** | **`+0.644`** (`p=0.0090`) | **`+0.00523`** | **`+0.784`** (`p=0.0067`; gap `+0.141`, `p=0.0124`) | **`+0.733`** (`p=0.0072`) | **`+0.717`** (`p=0.0083`) | `+2.5%` | **`+0.192 ms`** (`p=0.0016`) | **`-3,048 tok/s`** (`p=0.0120`) | `+0.092 ms` (`p=0.1686`, NS) |

*(Note M4: `MPS B=32` throughput was benchmarked at `T=32`, where kernel-launch overhead from splitting SwiGLU into `gate_proj + mlp_type + mlp_data` dominates the `-25%` KV savings despite `-1.47%` fewer block MACs and `+2.5%` faster training.)*

---

## 5. Complete Pre-Registered Confirmatory Statistical Table (`m = 20`, Exact Float64 Paired t + Holm-Bonferroni)

All 20 pairs were loaded strictly from [`gate3e_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3e/gate3e_prereg.json) (`SHA-256: c25861f906a4...`). Per Gate 3B+ carry-forward rules, **pooled Holm (`m=20`) is primary** (**0/20** significant at `α=0.05`); Family-C Holm clears `0.05` for `HC5`/`HC6` alongside consistent 3/3 seed losses across every LM metric.

| ID | Family | Metric | Arm Mean | Base Mean | Delta | `t` | `p_raw` | `p_holm_fam` | `p_holm_pool` | Outcome & Audit Note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| HA1 | A (`StepJEPA`) | `probe_ood` (ProntoQA) | 0.0635 | 0.0300 | +0.0335 | 1.06 | 0.4014 | 1.0000 | 1.0000 | Null |
| HA2 | A (`StepJEPA`) | `probe_ood` (ModArith) | 0.0585 | 0.0414 | +0.0171 | 0.50 | 0.6658 | 1.0000 | 1.0000 | Null |
| HA3 | A (`StepJEPA`) | `ood_acc` (ProntoQA) | 0.5011 | 0.5011 | +0.0000 | 0.00 | 1.0000 | 1.0000 | 1.0000 | Null (H2: ID failed) |
| HA4 | A (`StepJEPA`) | `ood_acc` (ModArith) | 0.0141 | 0.0130 | +0.0011 | 0.65 | 0.5799 | 1.0000 | 1.0000 | Null (H1/H2 confounded) |
| HA5 | A (`StepJEPA`) | `id_acc` (ProntoQA) | 0.5085 | 0.4989 | +0.0096 | 1.52 | 0.2670 | 1.0000 | 1.0000 | Null (H2: ID failed) |
| HA6 | A (`StepJEPA`) | `id_acc` (ModArith) | 0.0231 | 0.0261 | -0.0030 | -0.99 | 0.4271 | 1.0000 | 1.0000 | Null (H2: ID failed) |
| HB1 | B (`ReJEPA/SADL`) | `probe_ood` (ProntoQA, lc vs mse) | 0.0635 | 0.1375 | -0.0740 | -2.00 | 0.1841 | 1.0000 | 1.0000 | Null (MSE higher 3/3) |
| HB2 | B (`ReJEPA/SADL`) | `probe_ood` (ModArith, lc vs mse) | 0.0585 | 0.0715 | -0.0129 | -1.54 | 0.2630 | 1.0000 | 1.0000 | Null (MSE higher) |
| HB3 | B (`ReJEPA/SADL`) | `ood_acc` (ProntoQA, lc vs mse) | 0.5011 | 0.5045 | -0.0034 | -0.41 | 0.7203 | 1.0000 | 1.0000 | Null (H2) |
| HB4 | B (`ReJEPA/SADL`) | `ood_acc` (ModArith, lc vs mse) | 0.0141 | 0.0133 | +0.0007 | 0.25 | 0.8252 | 1.0000 | 1.0000 | Null (H1/H2) |
| HB5 | B (`ReJEPA/SADL`) | `probe_ood` (ProntoQA, +SADL) | 0.5295 | 0.0635 | **+0.4660** | 2.31 | 0.1469 | 1.0000 | 1.0000 | NS (`s42` collapsed `erank=4.92`; M1) |
| HB6 | B (`ReJEPA/SADL`) | `probe_ood` (ModArith, +SADL) | 0.0603 | 0.0585 | +0.0018 | 0.12 | 0.9157 | 1.0000 | 1.0000 | Null |
| HB7 | B (`ReJEPA/SADL`) | `ood_acc` (ProntoQA, +SADL) | 0.4993 | 0.5011 | -0.0018 | -0.26 | 0.8192 | 1.0000 | 1.0000 | Null (H2) |
| HB8 | B (`ReJEPA/SADL`) | `ood_acc` (ModArith, +SADL) | 0.0122 | 0.0141 | -0.0019 | -0.77 | 0.5238 | 1.0000 | 1.0000 | Null (H1/H2) |
| HC1 | C (`STRAT`) | `ood_acc` (ProntoQA, pure vs CoT) | 0.4978 | 0.7415 | **-0.2437** | -4.12 | 0.0541 | 0.2163 | 0.9731 | Pure STRAT collapses 3/3 |
| HC2 | C (`STRAT`) | `ood_acc` (ProntoQA, alt vs CoT) | 0.7204 | 0.7415 | -0.0211 | -0.16 | 0.8853 | 1.0000 | 1.0000 | Null (`s43` ungrokked, `s44=94.2%`; M2) |
| HC3 | C (`STRAT`) | `id_acc` (ModArith, pure vs CoT) | 0.2575 | 0.2578 | -0.0003 | -0.03 | 0.9787 | 1.0000 | 1.0000 | **Confounded (H1):** `76` arith errs on `s42` |
| HC4 | C (`STRAT`) | `id_acc` (ModArith, alt vs CoT) | 0.2589 | 0.2578 | +0.0011 | 0.39 | 0.7372 | 1.0000 | 1.0000 | **Confounded (H1):** `<EOT>` floor |
| HC5 | C (`STRAT`) | `val_ppl` (WT103, alt vs base) | 44.2017 | 43.5580 | **+0.6437** | 10.46 | **0.0090** | **0.0451** | 0.1714 | **STRAT loses 3/3** (Fam-C sig; pooled NS) |
| HC6 | C (`STRAT`) | `w4a8_ppl` (WT103, alt vs base) | 46.0163 | 45.2320 | **+0.7843** | 12.19 | **0.0067** | **0.0400** | 0.1333 | **STRAT loses 3/3** (Fam-C sig; pooled NS) |

---

## 6. Mechanistic Takeaways & Exact Revisit Conditions (Post-Audit)

1. **`StepJEPA` + `SIGReg`/`SADL`:**
   - **What Gate 3E actually established:** (a) JEPA + `SIGReg` reliably lifts latent effective rank (`MSE+SIGReg` beats `no_jepa` 3/3 seeds on both tasks), and `+SADL` can push 64-way entity decodability to `80%` OOD (`95%` ID) on favorable seeds (`s43/s44`), though with high variance (`s42` collapsed to `erank=4.92`); (b) under our Stage-2 design (extra unsupervised `S+1` readout pass, detached `halt_head` + `homogeneous_steps=True`, 600 pure-rollout steps), end-to-end answer accuracy stayed at chance even **in-distribution** (`50.0%` ProntoQA ID, `loss≈0.700`), confirming the `2612.26987` warning that strong linear probes do not guarantee working end-to-end readout, while **not** cleanly isolating `6.6M` scale as the sole cause.
   - **Exact Revisit Condition:** Revisit **ONLY** after fixing Stage-2 ID convergence (mandatory gate: `>90%` ID accuracy on `stepjepa_no_jepa` before comparing JEPA objectives), specifically: (i) read `ans_tok` directly from step `S-1` aligned with the Stage-1 teacher rather than an extra `S+1` pass, (ii) disable `homogeneous_steps=True` so batches mix step counts `S` for both CoT and halting, (iii) allow halting/readout gradients to flow cleanly or decouple them, and (iv) test hybrid discrete-latent snapping or larger pretrained backbones (`≥500M`).
2. **`ReJEPA log-cosh` (vs `MSE`):**
   - Strictly null/slightly worse on batch-standardized `O(1)` targets (`p=0.184–0.825`), where residuals stay inside the quadratic regime `|e| < 1` and `log-cosh` provides weaker pull on moderate `|e| ≈ 1–2` step errors.
   - **Exact Revisit Condition:** Unnormalized raw-feature JEPA targets or heavy-tailed real-world speech/video frames where genuine `|e| > 5` outliers destabilize `MSE`.
3. **Clean-Room `STRAT` (`Data`/`Type` Split):**
   - Restricting `Q, K, V` to `h_type` (`D/2`) halves attention/KV capacity per STRAT layer and blocks payload-based induction copying, costing `+0.644` FP32 PPL, `+0.784` W4A8 PPL (and `+0.141` wider W4A8 gap, `p=0.0124`), collapsing pure 6L STRAT on ProntoQA (`-24.4pp`) and degrading ModArith (`76` step errors on `s42`), while splitting SwiGLU into 3 smaller modules slows MPS decode by `15%` at `B=1 (T=64)` and `B=32 (T=32)`.
   - **Exact Revisit Condition:** Long-context memory-bound serving (`T ≥ 32k` where `-25%` KV bandwidth dominates kernel launches) with fused `mlp_type`/`mlp_data` kernels, or explicitly schema-typed neuro-symbolic tasks. *(Note: `strat_alt_cot` ProntoQA `s44 = 100.0% ID / 94.2% OOD` shows alternating STRAT can grok strongly on symbolic graphs when given stable optimization, but its 3/3 WikiText-103 LM regression rules it out for general small LMs and ASR.)*

---

## 7. Gate 3E Dual-Transfer Scorecard (Audit-Aligned)

| Mechanism | Target A: General/Code/Chat/Multimodal Small LLM (`≤500M`) | Target B: Edge ASR (`bemtevi v2`, `80–120M` ONNX W4A8) | Evidence & Rationale |
|---|---|---|---|
| **`StepJEPA` (`K=4`, Forward Curriculum + Halting)** | **`DROP` (revisit only after fixing Stage-2 ID convergence)** | **`DROP`** | Failed even ID (`49.9–50.9%` ProntoQA, `loss≈0.700`, constant `halt=5/4/4` on `+SADL`) due to Stage-2 `S+1`/detached-halt/600-step confounds (H2); do not promote an unworking latent-CoT head. ASR is single-pass acoustic-to-text. |
| **`ReJEPA log-cosh` (vs `MSE`)** | **`DROP`** | **`DROP`** | Strictly null/slightly worse vs `MSE` across all 4 tests (`p=0.184–0.825`); `MSE+SIGReg` beat `logcosh+SIGReg` on hop-1 probe on both tasks. |
| **`SIGReg` + `SADL` Anti-Collapse** | **`CONDITIONAL` (unverified / high-variance research tool)** | **`DROP` (revisit for SSL speech pretraining)** | `HB5` non-significant (`p_raw=0.147, p_holm=1.0`), `s42` still collapsed (`erank=4.92, 9.4%` probe), and ModArith probe is null (`p=0.916`); `MSE+SIGReg` without SADL was more consistent (3/3 vs `no_jepa`, `p=0.0080`). |
| **Clean-Room `STRAT` (`Data`/`Type` Split, Pure & Alt)** | **`DROP`** | **`DROP`** | Loses 3/3 seeds on WikiText-103 FP32 (`+0.644`), W4A8 (`+0.784`, gap `+0.141`), RS1/E8, and MPS decode (`1.15×` B=1@T=64, `-14.8%` B=32@T=32); pure STRAT collapses ProntoQA (`-24.4pp`) and adds `76` step arithmetic errors on ModArith `s42` (H1, M2). |

**Gate 3F Carry-Forward Takeaway:** **ZERO** mechanisms from Gate 3E promote into the Gate 3F Micro-LM composition bake-off. Standard full-dimensional QK-Norm GQA dominates clean-room `STRAT` on quality, W4A8 quantization stability, and short-to-medium context decode throughput.
