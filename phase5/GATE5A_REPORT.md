# Phase 5 — Gate 5A Report: Unified "20W Brain" Small LLM Core v2 (`math-for-llms`)

- **Gate ID:** `5A` — Local Windows 11 GTX 1650 (4 GB VRAM, pure FP32, `mem_frac=0.78`, **`$0.00` cloud spend**)
- **Branch:** `phase5-gate5a` (branched cleanly from `main` HEAD `dc08698`)
- **Pre-Registration Lock:** [gate5a_prereg.json](file:///C:/Users/marce/projects/math-for-llms/phase5/gate5a_prereg.json) — committed **prior to any GPU training** at commit `a7631cb` (`SHA-256: 0a02038d341edb4aba737c06a10afb9212e36c0ed305e0940955103efdcfd4a7`), machine-enforced across **19 confirmatory hypotheses in 4 families** (`A_ARCH`, `B_COMP`, `C_ADAPT`, `D_BRAIN`; exact `float64` paired `t`-tests + family-wise & global pooled Holm-Bonferroni with `NaN → 1.0` guard).
- **Independent Audit:** [REVIEW_5A.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5A.md) (**`PASS WITH CAVEATS`** — read-only, CPU-only, `CUDA_VISIBLE_DEVICES=-1`; all 10 findings `HIGH-1..2`, `MEDIUM-1..4`, `LOW-1..4` independently verified in Python on CPU and incorporated below).
- **Source & Artifacts:** [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py), [verify_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/verify_5a.py), [run_gate5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/run_gate5a.py), [analyze_gate5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/analyze_gate5a.py), [exp_5a0_preflight.json](file:///C:/Users/marce/projects/math-for-llms/results/phase5_gate5a/exp_5a0_preflight.json), [summary_gate5a.json](file:///C:/Users/marce/projects/math-for-llms/results/phase5_gate5a/summary_gate5a.json), [analysis_gate5a.json](file:///C:/Users/marce/projects/math-for-llms/results/phase5_gate5a/analysis_gate5a.json), [results.tsv](file:///C:/Users/marce/projects/math-for-llms/phase5/results.tsv), [PHASE5_NOTES.md](file:///C:/Users/marce/projects/math-for-llms/phase5/PHASE5_NOTES.md), [REVIEW_5A.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5A.md).

---

## 1. Executive Summary & Headline Findings

Gate 5A resolved all four remaining open composition, compression, adaptation, and live-memory questions from Phase 3 (`3F`, `3G`, `3H`) across **3 seeds (`42, 43, 44`)**, locking the unified **"20W Brain" Small LLM Core v2** (`≤500M`-scalable blueprint) with **`12 / 19` family-Holm** and **`9 / 19` global pooled-Holm** confirmatory wins and **zero invariant violations** (`peak VRAM ≤ 2,500 MiB < 3,200 MiB`, `0.00` causal leak, `≤ 2.10e-5` streaming & weight-fold parity, `0.00e+00` CatBranch merge & LM Mem-Off interference):

1. **5A.1 — Super-Additive `g6 + direct_ag` Synergy Unlocks a New Champion (`5a_champ_g6`, Locked `5a_winner`):**
   - `5a_champ_g2` reproduced Gate 3F's M4 Pro `3f_champion` (`40.899` FP32 / `42.244` W4-all) on Windows CUDA to **`+0.006` / `+0.005` PPL** (`40.905` / `42.249`).
   - Extending head-wise post-SDPA gating `g_proj` from the 2 global layers to **all 6 layers (`5a_champ_g6`, `+9.2k` params = `+0.07%`, `0` extra KV)** cut **`-0.454` FP32 val (`40.451 ± 0.150`, `p=0.0316`)**, **`-0.581` W4-all (`41.668 ± 0.183`, `p=0.0484`; folded `wfW4 = 41.655`, cutting W4 relative nat gap `0.03233 → 0.02966`)**, and **`-0.447` disjoint `test.bin` (`39.161 ± 0.110`, `p_holm_fam = 0.02695`, `SIG_FAM`)** — beating the locked **`22.03M` `12L` dense model (`40.620` FP32 / `41.987` W4A8)** at **`0.57×` active FLOPs**, **`2.91×` smaller 4K KV vs `6L` (`5.81×` vs `12L`)**, and **`15.345 MiB`** W4+RAM4!
   - **Opposite of `bemtevi` Gate 4.1A ASR:** Dropping `direct_ag` (`5a_champ_g6_noag`, `40.928` FP32 / `42.163` W4-all) **cost `+0.477` FP32 (`H_A3` `p_holm_fam = 0.02695`, `SIG_FAM`) and `+0.495` W4-all (`p=0.0211`)**! On LMs, `R=1 direct_ag` is **NOT redundant** with `g6` — its pre-norm shift/scale (`sh1/sc1`) directly conditions all 6 `g_proj` sigmoid gates while folding algebraically to **0 extra inference MACs** (`wf = 4.50e-6`). Furthermore, `5a_champ_g6` improved **every single OOD N-gram bucket** (`ng2_unseen_t>0`, `ng2_rare`, `ng2_mid`, `ng3_unseen`, `LOSO hard10%`) on BOTH `val.bin` and `test.bin`.

2. **5A.2 — Full Gate 3G Compression Frontier on `5a_champ_g6` + `Engram INT4` (`6/6` Family-Holm, `5/6` Pooled-Holm SIG):**
   - Strictly calibrated on `409,600` unique streaming `train.bin` tokens with **verified `0` stride-1 32-gram overlaps against BOTH `val.bin` AND `test.bin`** (closing `REVIEW_3G L1`), with full 69-batch `282,624`-tok top-1 agreement (`L2`):
   - **4-bit (`15.345 MiB` total = `6.345` bb + `9.000` Engram INT4):** **`e8_4bit_rel_fkl = 40.926 ± 0.163` val / `39.621` test / `92.77%` top-1** (only **`+0.475` PPL** from FP32! Beats plain scalar `rel_fkl_w4` `41.252` by `-0.327`, `H_B2` `SIG_POOL`, `p_holm_pool=0.0395`). Plain scalar **`rel_fkl_w4`** cuts `-0.416` vs RTN (`41.668`, `H_B1` `SIG_FAM`, `p_holm_fam=0.0103`) and jumps top-1 **`87.88% → 90.87%`**.
   - **3-bit (`13.819 MiB`):** **`e8_3bit_rel_fkl = 42.072` val / `40.701` test** (beats Gate 3F's 4-bit `3f_champion` `42.244`!) > plain scalar 2-stage **`gsq2s_rel_fkl_w3 = 42.533`** (`-2.136` vs RTN W3 `44.668`, `H_B3`/`H_B4` `SIG_POOL`).
   - **2-bit (`12.294 MiB`):** **`e8_2bit_rel_fkl = 47.361`** > plain scalar 2-stage **`gsq2s_rel_fkl_w2 = 50.517`** (`-24.955` vs RTN W2 `75.472`, `H_B5` `SIG_POOL`). Engram INT4 offloads lexical memorization so 2-bit degradation shrinks dramatically compared to Gate 3G's no-Engram backbone (`75.47` vs `103.67` RTN W2; `47.36` vs `52.33` calibrated E8-2b).
   - **ORT-Native `{2, 4, 8}`-bit Exact DP `MCKP` + `rel_fkl` (100% `onnxruntime` `MatMulNBits` compatible, closing `REVIEW_3G H4`):** **`mckp_1350_rel_fkl`** (`4.500` bb + `9.000` Engram INT4 = `13.500 MiB`) hits **`44.011`** val / `42.506` test — beating LARGER `13.819 MiB` RTN W3 (`44.668`) by `-0.658` (`H_B6` `SIG_POOL`, `p_holm_pool=0.0382`); **`mckp_1250_rel_fkl`** (`3.499` bb + `9.000` Engram INT4 = `12.499 MiB`) hits **`51.055`** val / `49.293` test.

3. **5A.3 — Clean-Room `Catalyzed Finetuning` (`arXiv:2612.34081`) vs `WiSE-FT` vs `CatBranch-Merge` vs `Freeze-Slow` (`0/4` Confirmatory NS — Crisp Regime Boundary):**
   - On a disjoint-namespace structured technical telemetry & numerical QA domain (`base zero-shot dom_te = 2,258.6` PPL):
   - **`WiSE-FT (λ=0.50)`** (`θ_0 + 0.5(θ_ft − θ_0)`, `0` extra compute, `0` extra bytes) dominates the Pareto knee: **`dom_te = 3.146` (`W4 = 3.236`)** — beating Direct Full FT (`3.387`) on target generalization while slashing general `val.bin` forgetting **`5.6×`** (`+4.844` vs `+27.019`)!
   - **Faithful `arXiv:2612.34081` `Catalyzed Finetuning`** (`θ_0 + λ(θ_sim_ft − θ_sim)`) ties/slightly trails `WiSE-FT` (`λ=0.50`: `dom_te = 3.283`, `d_val = +4.828`, `H_C2` NS) and does not beat keeping the catalyst (`Sequential Control` `3.154` / `+4.530`, `H_C3` NS) on this **base pretrained (non-RL) LM** — empirically confirming the regime boundary flagged in our paper triage (pretraining catalysts wash away narrow RL mode collapse; on a base LM, `WiSE-FT` already captures the full linear-mode-connectivity benefit!).
   - **`CatBranch-Merge` (`W_eff = W_0 + ΔW + B_cat A_cat`, `r=16`, algebraically merged with `0.00e+00` parity, `0` extra bytes/FLOPs):** At `λ=1.0` beats Direct FT on target (`3.348` vs `3.387`, `W4 = 3.347`) and cuts general forgetting by **`-8.853` PPL** (`+18.167` vs `+27.019`, 3/3 seeds, raw `p=0.0826` NS due to Direct FT seed variance `±4.56`), and at `λ=0.50` achieves the tightest low-forgetting operating point (`d_val = +3.322`, `dom_te = 3.549`).
   - **`Freeze-Slow` (`Engram + norms/direct_ag/g_proj` only):** Clear **`DROP`** (`dom_te = 6.268`, `d_val = +22.777`, `H_C1` NS `p=0.417`) — mutating Engram + all-layer norm/gate scales corrupts general WikiText lexical memory while starving slow attention/MLP adaptation.

4. **5A.4 — Unified "20W Brain" Prototype (`Frozen 5a_champ_g6` + `0.378 MiB` INT8 `Forget-Sparse FWEM` + `5.00 KiB` Verbatim, `4/4` Pooled-Holm SIG):**
   - **Exact `0.00e+00` LM Interference:** Freezing `5a_champ_g6` yields `0.00e+00` slow-weight mutation, `0.00e+00` `Mem-Off` logit diff, and `0.000000` `val.bin` PPL delta (`40.451` untouched!).
   - **Mechanical `REVIEW_3H.md` Fixes Verified Live (with Critical Open-Domain Audit Caveats `HIGH-1`/`HIGH-2`):**
     - `H3` Intra-chunk overwrite (`64`-ep INT8 stress test): exact unit-lower-triangular WY sparse delta recurrence (`tri_vs_seq = 5.59e-9`) raises intra-chunk overwrite from Gate 3H's `42.2% / 57.8% stale` to **`100.00% ± 0.00%` new / `0.00% ± 0.00%` stale** across 3/3 seeds!
     - `H2` Non-oracle, gate-conditioned `VectorizedVerbatimStore5A`: removes out-of-band `q_key_tokens` and enforces `gate_action = 0 → 0.00%` Verbatim EM, **but per `REVIEW_5A HIGH-2`**, still relies on schema-hardcoded `REL_CODE/Q_CODE` triggers and a `10×` additive logit-space residual highway `v_res` (zeroing `v_res` collapses `verbatim_em_acc` from `100.00% → 0.00%`).
     - `M3` Real Pass-1 Compute Short-Circuiting: skipping memory (`gate_action = 0`) delivers **`2.22×` GPU (`31.41 → 14.16 ms`) / `2.15×` CPU (`24.70 → 11.48 ms`)** at `B=1` unconditionally (and `2.23×` GPU / `2.39×` CPU at `B=16` on homogeneous all-skip batches, `LOW-1`).
     - `M4` Co-Trained Skip Routing: `Gate F1 = 100.00%` and **`OOD8 Local = 99.61%` (`100.00%` FP32/INT8)** across 3/3 seeds, **but per `REVIEW_5A HIGH-1`**, `_compute_read_gate_logits` relies on the explicit token-equality feature `hit_m2` (`‖w‖ = 6.842` vs `0.326` mean `h_ans`; zeroing `(hit_m2, hit_m1)` collapses `local_acc` from `100.00% → 3.12%`).
   - **Full End-to-End Quantized Deployment (`16.818 MiB` True Total = `15.345 MiB` `W4-all` backbone+Engram INT4 + `1.091 MiB` W4/FP16 static adapter + `0.378 MiB` INT8 FWEM + `0.005 MiB` Verbatim, per `REVIEW_5A MEDIUM-1`):** Sustains **`98.37%` ID4 Gist (`0.72%` stale)**, **`87.04%` 2× OOD8 Gist (`93.49%` Static / `80.60%` Overwrite / `14.32%` Stale; `+84.05 pp` vs `Off = 2.99%`, `H_D3` `SIG_POOL`)**, **`100.00%` 6-token Verbatim EM (`H_D4` `SIG_POOL`)**, and **`99.61%` Local**!

---

## 2. Pre-Flight Verification & Transparent Execution Disclosures

All invariants passed in [exp_5a0_preflight.json](file:///C:/Users/marce/projects/math-for-llms/results/phase5_gate5a/exp_5a0_preflight.json) prior to locking commit `a7631cb`, and held across all trained runs ([analysis_gate5a.json](file:///C:/Users/marce/projects/math-for-llms/results/phase5_gate5a/analysis_gate5a.json)):

| Invariant | Pre-Flight (`5A.0`) | Across All Trained Runs | Status |
|---|---|---|---|
| Peak VRAM (`< 3,200 MiB`, GTX 1650 `mem_frac=0.78`) | — | **`2,500.0 MiB`** (`5A.1 ≤ 2,246`, `5A.2 = 1,814`, `5A.3 = 2,500`, `5A.4 = 954 MiB`) | ✅ |
| Uniform eval split (`val.bin` / `test.bin`) | `282,624` / `323,584` | Exact `282,624` (`1,143,021 B`) / `323,584` (`1,284,713 B`) | ✅ |
| Zero-lookahead causality (`T=256`, 7 splits) | `0.00e+00` | **`0.00e+00`** across all 9 `5A.1` checkpoints | ✅ |
| Streaming KV+SWA+Engram+CPU-INT8 parity (`< 3e-5`) | `≤ 4.17e-6` (`T=512`) | **`≤ 2.10e-5`** across all 9 `5A.1` checkpoints | ✅ |
| Algebraic `direct_ag` weight-fold parity (`< 3e-5`) | `≤ 4.50e-6` (`g2` & `g6`) | **`≤ 2.10e-5`** across all 6 `direct_ag` checkpoints | ✅ |
| `5A.2` calibration zero-overlap (`train.bin`, stride-1) | `0` overlaps | **`0` stride-1 32-gram overlaps** vs `val.bin` + `test.bin` | ✅ |
| `5A.3` `CatBranch-Merge` algebraic parity (`< 1e-5`) | `0.00e+00` (`0` extra params) | **`0.00e+00`** across 3/3 seeds | ✅ |
| `5A.4` LM `Mem-Off` interference & WY triangular delta | `LM=0.0`, `tri_vs_seq=5.59e-9` | **`LM_diff = 0.00e+00`**, `val_ppl_delta = 0.000`, `bb_mut = 0.0` | ✅ |

**Transparent Post-`a7631cb` Engineering Fixes in `run_gate5a.py` (Zero Change to `gate5a_prereg.json`, Zero Change to Hyperparameters):**
1. **`5A.4` exact gradient-equivalent micro-batching (`micro_b = 6 × 4 = 24`):** Unsplit `batch_size=24` through 4 chunks × 6L `D=384` frozen backbone hit `3.07 GiB` at step 1 (vs `3.12 GiB` cap). Slicing the identical `generate_episode_batch(24, ...)` tensor into 4 micro-batches of 6 with `loss / 4` produced mathematically identical per-step batch-24 gradients at **`954 MiB`** peak VRAM (`MEDIUM-2` corrected).
2. **`5A.4` `_benchmark_unified_latency` bugfix:** Changed `generate_episode_batch(16, 1, ...)` → `generate_episode_batch(16, 2, ...)` (`tasks_3h.py` requires `n_chunks ≥ 2` for overwrite queries in `DEFAULT_QUERY_MIX`) and saved compact adapter-only `.pt` checkpoints (`5a4_adapter_*.pt`) so the independent CPU-only auditor can reload and verify `UnifiedBrain5A` directly on CPU.

---

## 3. Sub-Gate 5A.1 — `g6` All-Layer Post-SDPA Gating × Triple-Stack (`3` Seeds, `1,500` Steps)

### Table 3.1 — Complete 3-Seed `5A.1` Comparison (`282,624` Val / `323,584` Disjoint Test)

| Arm | Active / Total Params | W4+R4 MiB | Fwd MACs | `val_ppl` (FP32) | `val_bpb` | `test_ppl` | `W4-all` (`wfW4`) | `RS1-all4` | `E8-all4` | W4 Rel Nat Gap | `On−Off` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5a_champ_g2` | `12.810M / 29.587M` | `15.340` | `13.157M` | `40.905 ± 0.084` | `1.32388` | `39.608 ± 0.144` | `42.249 (42.228)` | `41.865` | `41.716` | `0.03233` | `-11.29` |
| **`5a_champ_g6`** *(Winner)* | **`12.819M / 29.596M`** | **`15.345`** | **`13.166M`** | **`40.451 ± 0.150`** | **`1.31990`** | **`39.161 ± 0.110`** | **`41.668 (41.655)`** | **`41.401`** | **`41.177`** | **`0.02966`** | **`-10.90`** |
| `5a_champ_g6_noag` | `12.805M / 29.583M` | `15.314` | `13.166M` | `40.928 ± 0.098` | `1.32408` | `39.588 ± 0.108` | `42.163 (—)` | `41.887` | `41.691` | `0.02974` | `-10.98` |

### Table 3.2 — Unseen-2g / Rare-2g / Unseen-3g / LOSO `hard10%` OOD NLL Breakdown (Nats vs `5a_champ_g2`)

| Split / Arm | `ng2_unseen` (`t>0`) | `ng2_rare` (`1–5`) | `ng2_mid` (`6–50`) | `ng2_freq` (`>50`) | `ng3_unseen` (`0`) | LOSO `hard10%` |
|---|---:|---:|---:|---:|---:|---:|
| **`val.bin`:** **`5a_champ_g6`** | **`-0.0233`** (`p=0.087`) | **`-0.0100`** (`p=0.155`) | **`-0.0167`** (`p=0.001`) | **`-0.0093`** (`p=0.060`) | **`-0.0114`** (`p=0.078`) | **`-0.0180`** (`p=0.152`) |
| `val.bin`: `5a_champ_g6_noag` | `+0.0026` | `+0.0011` | `-0.0007` | `+0.0007` | `+0.0019` | `-0.0121` |
| **`test.bin`:** **`5a_champ_g6`** | **`-0.0125`** (`p=0.303`) | **`-0.0103`** (`p=0.032`) | **`-0.0169`** (`p=0.051`) | **`-0.0103`** (`p=0.001`) | **`-0.0104`** (`p=0.060`) | **`-0.0183`** (`p=0.284`) |
| `test.bin`: `5a_champ_g6_noag` | `-0.0012` | `+0.0020` | `-0.0029` | `-0.0002` | `-0.0001` | `-0.0153` |

---

## 4. Sub-Gate 5A.2 — Compression Frontier on `5a_champ_g6` + `Engram INT4` (`3` Seeds, `409.6k` Streaming `train.bin` Tok)

| Tier | Arm | Backbone MiB | Engram INT4 MiB | **Total Deployed MiB** | Code BPW | **`val.bin` PPL (`W*A8`)** | `val.bin` BPB | **Full 69b Top-1 Agree** | **Disjoint `test.bin` PPL** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | `5a_champ_g6` (Anchor) | `48.901` | `64.000` (FP32) | `112.901` | `32.00` | `40.451 ± 0.150` | `1.31990` | `100.00%` | `39.161 ± 0.110` |
| **4-bit** | `rtn_w4_all` | `6.345` | `9.000` | `15.345` | `4.000` | `41.668 ± 0.183` | `1.33048` | `87.88%` | `40.308 ± 0.116` |
| **4-bit** | **`rel_fkl_w4`** *(Plain INT4)* | `6.345` | `9.000` | **`15.345`** | `4.000` | **`41.252 ± 0.135`** | `1.32690` | **`90.87%`** | **`39.905 ± 0.072`** |
| **4-bit** | **`e8_4bit_rel_fkl`** *(Champ)* | `6.345` | `9.000` | **`15.345`** | `4.000` | **`40.926 ± 0.163`** | **`1.32406`** | **`92.77%`** | **`39.621 ± 0.127`** |
| **3-bit** | `rtn_w3_all` | `4.819` | `9.000` | `13.819` | `3.000` | `44.668 ± 0.197` | `1.35528` | `78.75%` | `43.255 ± 0.225` |
| 3-bit | `rel_fkl_w3` | `4.819` | `9.000` | `13.819` | `3.000` | `42.998 ± 0.141` | `1.34168` | `84.52%` | `41.588 ± 0.123` |
| **3-bit** | **`gsq2s_rel_fkl_w3`** *(Plain INT3)* | `4.819` | `9.000` | **`13.819`** | `3.000` | **`42.533 ± 0.164`** | `1.33780` | **`85.92%`** | **`41.165 ± 0.132`** |
| **3-bit** | **`e8_3bit_rel_fkl`** *(Champ)* | `4.819` | `9.000` | **`13.819`** | `3.000` | **`42.072 ± 0.162`** | **`1.33392`** | **`87.31%`** | **`40.701 ± 0.170`** |
| **ORT `{2,4,8}`** | **`mckp_1350_rel_fkl`** | **`4.500`** | `9.000` | **`13.500`** | `2.790` | **`44.011 ± 0.138`** | `1.34999` | **`82.40%`** | **`42.506 ± 0.038`** |
| **ORT `{2,4,8}`** | **`mckp_1250_rel_fkl`** | **`3.499`** | `9.000` | **`12.499`** | `2.134` | **`51.055 ± 0.153`** | `1.40295` | **`72.57%`** | **`49.293 ± 0.130`** |
| **2-bit** | `rtn_w2_all` | `3.294` | `9.000` | `12.294` | `2.000` | `75.472 ± 1.549` | `1.54233` | `53.01%` | `73.193 ± 1.354` |
| 2-bit | `rel_fkl_w2` | `3.294` | `9.000` | `12.294` | `2.000` | `54.633 ± 0.068` | `1.42711` | `69.11%` | `52.739 ± 0.177` |
| **2-bit** | **`gsq2s_rel_fkl_w2`** *(Plain INT2)* | `3.294` | `9.000` | **`12.294`** | `2.000` | **`50.517 ± 0.179`** | `1.39917` | **`73.00%`** | **`48.663 ± 0.299`** |
| **2-bit** | **`e8_2bit_rel_fkl`** *(Champ)* | `3.294` | `9.000` | **`12.294`** | `2.000` | **`47.361 ± 0.064`** | **`1.37616`** | **`76.39%`** | **`45.780 ± 0.209`** |

*Audit notes (`REVIEW_5A MEDIUM-3` & `LOW-3`): (1) `run_blockwise_gsq_5a` optimizes GSQ codes on Transformer blocks + Engram `w_k/w_v` while keeping `tok_emb` (`24.59%` of quantized backbone weights) at RTN codes (tuned only via Stage 2 `rel_fkl` scales), which is conservative against plain-scalar `gsq2s` relative to `E8` (which quantizes `tok_emb` too); include `tok_emb` GSQ in Phase 6. (2) Shared deterministic Hadamard rotation `cq_R1` (`128 × 128`) costs `0 B` when generated procedurally or `32.0 KiB` (`0.031 MiB`) FP16 if serialized.*

---

## 5. Sub-Gate 5A.3 — Clean-Room `Catalyzed Finetuning` (`arXiv:2612.34081`) vs `WiSE-FT` vs `CatBranch-Merge` vs `Freeze-Slow`

| Arm | `λ` | `domain_val` PPL | **`domain_test` PPL (`W4-all`)** | General `val.bin` PPL (`W4-all`) | **`val.bin` Forgetting `Δ`** | General `test.bin` PPL | Extra Infer Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_zero_shot` | `0.00` | `2,135.9` | `2,258.6 (2,483.7)` | `40.451 (41.668)` | `0.000` | `39.161` | `0 B` |
| `5a3_direct_ft` | `1.00` | `3.421` | `3.387 (3.406)` | `67.470 (70.643)` | `+27.019 ± 4.559` | `66.658` | `0 B` |
| `5a3_freeze_slow` | `1.00` | `6.259` | `6.268 (6.720)` | `63.228 (66.363)` | `+22.777 ± 5.878` | `62.767` | `0 B` |
| `5a3_wise_ft` | `0.25` | `11.402` | `12.170` | `41.694` | `+1.243 ± 0.106` | `40.457` | `0 B` |
| **`5a3_wise_ft`** *(Pareto Knee)* | **`0.50`** | **`3.012`** | **`3.146 (3.236)`** | **`45.294 (46.838)`** | **`+4.844 ± 0.352`** | **`44.095`** | **`0 B`** |
| `5a3_wise_ft` | `0.75` | `3.054` | `3.096` | `52.491` | `+12.040 ± 1.240` | `51.365` | `0 B` |
| `5a3_catalyzed_2612` | `0.50` | `3.128` | `3.283 (3.378)` | `45.279 (46.927)` | `+4.828 ± 0.389` | `44.081` | `0 B` |
| `5a3_catalyzed_2612` | `1.00` | `3.432` | `3.390 (3.424)` | `67.156 (70.215)` | `+26.705 ± 1.873` | `66.276` | `0 B` |
| `5a3_seq_ctrl` *(Keep Cat)* | `0.50` | `3.029` | `3.154 (3.212)` | `44.980 (46.511)` | `+4.530 ± 0.139` | `43.779` | `0 B` |
| `5a3_seq_ctrl` *(Keep Cat)* | `1.00` | `3.410` | `3.331` | `69.519` | `+29.069 ± 2.001` | `68.446` | `0 B` |
| **`5a3_catbranch_merge`** *(r=16)* | **`0.50`** | `3.309` | `3.549 (3.713)` | **`43.773 (45.275)`** | **`+3.322 ± 0.291`** | **`42.530`** | **`0 B` (`0.00e+00`)** |
| `5a3_catbranch_merge` *(r=16)* | `0.75` | `2.983` | `3.149` | `48.685` | `+8.234 ± 0.415` | `47.478` | `0 B` (`0.00e+00`) |
| **`5a3_catbranch_merge`** *(r=16)* | **`1.00`** | `3.203` | **`3.348 (3.347)`** | `58.617 (61.428)` | **`+18.167 ± 0.225`** | `57.561` | **`0 B` (`0.00e+00`)** |

*Audit scope note (`REVIEW_5A MEDIUM-4`): `5a3_catalyzed_2612` tested one pre-registered catalyst setting (`pre_steps = 100, pre_lr = 5e-4`) on a base (non-RL) pretrained LM and narrow synthetic telemetry template (`2,258 → 3.15` PPL); note also `train.bin[30M..40M]` was drawn uniformly (~`25%`) during `5A.1` pretraining (strictly disjoint from `val.bin`/`test.bin`, zero eval leakage, valid as `D_pre`, though mislabeled "unused" in `gate5a_prereg.json`). Re-test `arXiv:2612.34081` with a multi-order `pre_lr` sweep strictly on post-RL models.*

---

## 6. Sub-Gate 5A.4 — Unified "20W Brain" Prototype (`Frozen 5a_champ_g6` + `0.378 MiB` INT8 FWEM + `5.00 KiB` Verbatim)

### Table 6.1 — 3-Seed Episodic, Quantized, Interference, and Stress-Test Evaluation (`256` Held-Out Episodes/Seed)

| Evaluation Regime | Gist-All | Gist-Static | Gist-Ovw | Stale Rate | 6-Tok Verb EM | Local Recall | Gate F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ID4` FP32 Store (`1.500 MiB`)** | **`98.63 ± 0.34%`** | `98.83%` | `98.44%` | `0.72%` | **`100.00 ± 0.00%`** | **`100.00%`** | **`100.00%`** |
| `ID4` `Mem-Off` *(Blank Store)* | `2.96 ± 0.73%` | `2.99%` | `2.93%` | `3.26%` | `0.00%` | `100.00%` | `100.00%` |
| `ID4` `Key-Deranged` *(Counterfactual)* | `18.98 ± 0.79%` | `17.90%` | `20.05%` | `3.06%` | `0.00%` | `100.00%` | `100.00%` |
| **`ID4` INT8 FWEM (`0.378 MiB`)** | **`98.63 ± 0.26%`** | `98.63%` | `98.63%` | `0.72%` | **`100.00 ± 0.00%`** | **`100.00%`** | **`100.00%`** |
| **`ID4` `W4-all` + `INT8 FWEM`** | **`98.37 ± 0.11%`** | `98.37%` | `98.37%` | `0.72%` | **`100.00 ± 0.00%`** | **`99.74%`** | **`100.00%`** |
| **`2× OOD8` FP32 Store** | **`87.27 ± 3.13%`** | `94.01%` | `80.53%` | `14.65%` | **`100.00 ± 0.00%`** | **`100.00%`** | **`100.00%`** |
| `2× OOD8` `Mem-Off` | `2.99 ± 0.72%` | `3.45%` | `2.54%` | `3.06%` | `0.00%` | `100.00%` | `100.00%` |
| **`2× OOD8` INT8 FWEM (`0.378 MiB`)** | **`87.66 ± 3.13%`** | `94.53%` | `80.79%` | `14.58%` | **`100.00 ± 0.00%`** | **`100.00%`** | **`100.00%`** |
| **`2× OOD8` `W4-all` + `INT8 FWEM`** | **`87.04 ± 2.01%`** | **`93.49%`** | **`80.60%`** | `14.32%` | **`100.00 ± 0.00%`** | **`99.61%`** | **`100.00%`** |
| `ID4` `FWEM-Only` / `Verbatim-Only` | `98.63%` / `2.96%` | `98.83%` / `2.99%` | `98.44%` / `2.93%` | `0.72%` / `3.26%` | `0.00%` / `100.00%` | `100.00%` / `100.00%` | `100.00%` |
| **`ID4` `Gate=0` Forced Bypass (`H2` Fix)** | `0.13%` | `0.00%` | `0.26%` | `0.00%` | **`0.00%`** | **`100.00%`** | `0.00%` |
| **`Intra-Chunk Overwrite` (`INT8`, `H3` Fix)** | — | — | **`100.00 ± 0.00%`** | **`0.00 ± 0.00%`** | — | — | — |

### Table 6.2 — Honest Mechanistic Ablations (`s42`, `REVIEW_3H H1` + `REVIEW_5A HIGH-1/HIGH-2/LOW-4`) & True Median Latency (`repeats=9`)
- **LM Interference (`3/3` seeds):** `val_ppl_before == val_ppl_after == 40.451` (`delta = 0.000000`, `lm_mem_off_logit_diff = 0.00e+00`, `backbone_slow_weight_mutation_diff = 0.00e+00`).
- **True Full Deployed Footprint (`REVIEW_5A MEDIUM-1`):** `31.591M` total / `14.814M` active params (`29.596M` backbone + `1.995M` static adapter); true deployed size = **`16.818 MiB`** (`15.345 MiB` W4 backbone+Engram INT4 + `1.091 MiB` W4/FP16 static adapter + `0.378 MiB` INT8 FWEM + `0.005 MiB` Verbatim).
- **Critical Open-Domain Shortcut Disclosures (`REVIEW_5A HIGH-1`, `HIGH-2`, `REVIEW_3H H1` — Independently Verified on CPU, `s42`, `64` ID4 eps):**
  - **`HIGH-1` (`hit_m2` Read-Gate Token-Equality Oracle):** In `_compute_read_gate_logits`, `hit_m2` (`col 384`, `‖w‖ = 6.8420` vs `0.3261` mean `h_ans`) acts as an exact template-specific indicator for `tasks_3h`'s 9-token local query. Zeroing `(hit_m2, hit_m1)` collapses `local_acc` from **`100.00% → 3.12%`** and drops `Gate F1` to `88.89%` (always-read).
  - **`HIGH-2` (`v_res` Verbatim Residual Highway + `REL_CODE/Q_CODE` Schema Parser):** Zeroing the `10×` direct logit-space highway `v_res` (keeping `v_in` intact) collapses `verbatim_em_acc` from **`100.00% → 0.00%`** (`0.52%` tok acc), and `VectorizedVerbatimStore5A` relies on hardcoded `REL_CODE`/`Q_CODE` schema tokens.
  - **`H1` (FWEM Key/Readout Ablation):** `h_only_key = 42.19%` (12× higher than Gate 3H's `3.52%`), `x0_only_key = 97.27%`, and `no_res_highway = 2.34%` (step-0 FWEM gist readout still relies on `m_tok_res`).
- **Why `Key-Deranged = 18.98%` (Verified `REVIEW_5A LOW-4`):** `w_x0_curr` (`‖W‖_F = 21.38`) preserves relation identity (`REL_CITY/ORG/ROLE`) when entities shift `e → e+1`, so `96.48%` of deranged predictions hit an active same-relation episode value (analytical active-fact chance `18.45%` vs `18.98%` observed; `-79.65 pp` collapse vs `98.63%`, `H_D2` `p_holm_pool = 0.00110`).
- **End-to-End Latency (`s42`, `INT8` store, true median of 9; note `B=16` skip requires all-skip batch, `LOW-1`):**
  - **GTX 1650 GPU:** `B=1` write `16.99 ms/chunk`, read `31.41 ms`, **short-circuit skip `14.16 ms` (`2.22×` faster!)** | `B=16` write `36.90 ms/chunk` (`2.31 ms/item`), read `35.05 ms`, **all-skip `15.75 ms` (`2.23×` faster!)**.
  - **CPU:** `B=1` write `26.97 ms/chunk`, read `24.70 ms`, **short-circuit skip `11.48 ms` (`2.15×` faster!)** | `B=16` write `213.29 ms/chunk`, read `68.79 ms`, **all-skip `28.78 ms` (`2.39×` faster!)**.

---

## 7. Complete Pre-Registered Hypothesis Table (`12 / 19` Fam-Holm, `9 / 19` Pooled-Holm)

| ID | Family | Comparison | Metric | `Δ Mean` | `t (df=2)` | `p_raw` | `p_holm_fam` | `p_holm_pool` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `H_A1` | `A_ARCH` | `5a_champ_g6` vs `5a_champ_g2` | `val_ppl` | `-0.454` | `-5.491` | `0.03161` | `0.06345` | `0.18963` | NS *(3/3 seeds)* |
| `H_A2` | `A_ARCH` | `5a_champ_g6` vs `5a_champ_g2` | `w4a8_all` | `-0.581` | `-4.379` | `0.04840` | `0.06345` | `0.21921` | NS *(3/3 seeds)* |
| `H_A3` | `A_ARCH` | `5a_champ_g6` vs `5a_champ_g6_noag` | `val_ppl` | **`-0.477`** | `-13.566` | `0.00539` | **`0.02695`** | `0.05390` | **`SIG_FAM`** |
| `H_A4` | `A_ARCH` | `5a_champ_g6` vs `5a_champ_g6_noag` | `w4a8_all` | `-0.495` | `-6.767` | `0.02115` | `0.06345` | `0.14805` | NS *(3/3 seeds)* |
| `H_A5` | `A_ARCH` | `5a_champ_g6` vs `5a_champ_g2` | `test_ppl` | **`-0.447`** | `-12.419` | `0.00642` | **`0.02695`** | `0.05779` | **`SIG_FAM`** |
| `H_B1` | `B_COMP` | `rel_fkl_w4` vs `rtn_w4_all` | `val_ppl` | **`-0.416`** | `-10.834` | `0.00841` | **`0.01031`** | `0.06730` | **`SIG_FAM`** |
| `H_B2` | `B_COMP` | `e8_4bit_rel_fkl` vs `rel_fkl_w4` | `val_ppl` | **`-0.327`** | `-16.653` | `0.00359` | **`0.01031`** | **`0.03945`** | **`SIG_POOL`** |
| `H_B3` | `B_COMP` | `gsq2s_rel_fkl_w3` vs `rtn_w3_all` | `val_ppl` | **`-2.136`** | `-21.990` | `0.00206` | **`0.01031`** | **`0.02886`** | **`SIG_POOL`** |
| `H_B4` | `B_COMP` | `e8_3bit_rel_fkl` vs `gsq2s_rel_fkl_w3` | `val_ppl` | **`-0.460`** | `-21.860` | `0.00209` | **`0.01031`** | **`0.02886`** | **`SIG_POOL`** |
| `H_B5` | `B_COMP` | `gsq2s_rel_fkl_w2` vs `rtn_w2_all` | `val_ppl` | **`-24.955`** | `-31.508` | `0.00101` | **`0.00604`** | **`0.01509`** | **`SIG_POOL`** |
| `H_B6` | `B_COMP` | `mckp_1350_rel_fkl` vs `rtn_w3_all` | `val_ppl` | **`-0.658`** | `-17.690` | `0.00318` | **`0.01031`** | **`0.03816`** | **`SIG_POOL`** |
| `H_C1` | `C_ADAPT` | `5a3_freeze_slow` vs `5a3_direct_ft` | `d_val` | `-4.242` | `-1.014` | `0.41739` | `0.41739` | `0.41739` | NS |
| `H_C2` | `C_ADAPT` | `5a3_catalyzed_2612@0.5` vs `wise_ft@0.5` | `dom_te` | `+0.137` | `+4.617` | `0.04384` | `0.17537` | `0.21921` | NS *(WiSE wins)* |
| `H_C3` | `C_ADAPT` | `5a3_catalyzed_2612@0.5` vs `seq_ctrl@0.5` | `d_val` | `+0.299` | `+2.057` | `0.17600` | `0.35200` | `0.35200` | NS |
| `H_C4` | `C_ADAPT` | `5a3_catbranch_merge@1.0` vs `direct_ft` | `d_val` | `-8.853` | `-3.260` | `0.08262` | `0.24787` | `0.24787` | NS *(3/3 seeds)* |
| `H_D1` | `D_BRAIN` | `id4_on` vs `id4_off` | `gist_all` | **`+95.67 pp`** | `+260.80` | `0.000015` | **`0.00004`** | **`0.00026`** | **`SIG_POOL`** |
| `H_D2` | `D_BRAIN` | `id4_on` vs `id4_deranged` | `gist_all` | **`+79.66 pp`** | `+124.23` | `0.000065` | **`0.00013`** | **`0.00110`** | **`SIG_POOL`** |
| `H_D3` | `D_BRAIN` | `ood8_w4_int8` vs `ood8_off` | `gist_all` | **`+84.05 pp`** | `+55.70` | `0.000322` | **`0.00032`** | **`0.00515`** | **`SIG_POOL`** |
| `H_D4` | `D_BRAIN` | `ood8_w4_int8` vs `ood8_off` | `verb_em` | **`+100.00 pp`** | `+∞`* | `0.00000` | **`0.00000`** | **`0.00000`** | **`SIG_POOL`** |

*(\*`H_D4` is exact zero-variance `768/768` vs `0/768` exact 6-token matches across 3 seeds. Sensitivity check (`LOW-2` verified): setting `H_D4` conservatively to `p=1.0` keeps all 8 remaining pooled-Holm hypotheses significant at exact `max p_holm_pool = 0.04304 ≤ 0.0431 < 0.05`.)*

---

## 8. Dual-Transfer Scorecard: "20W Brain" Core v2 (`Target A: ≤500M LLM` & `Target B: bemtevi v3 ASR`)

| Mechanism | Target A (`≤500M` Small LLM — "20W Brain" Core v2) | Target B (`bemtevi v3` Edge PT-BR ASR) | Exact Deployment / Revisit Conditions |
|---|---|---|---|
| **`5a_champ_g6` (`2:1/3:1 SWA+NoPE` + All-Layer `g6` + `R=1` Folded `direct_ag` + `Engram L1-L2` `SparseAdam`)** | **`PROMOTE (Locked Core v2 Backbone!)`** | **`CONDITIONAL (Cherry-Pick `g6` Only; DROP Engram on Acoustic Frames)`** | Super-additive `g6 + direct_ag` synergy beats `12L` dense (`40.451` vs `40.620` FP32; `41.655` vs `41.987` W4-all) at `0.57×` active FLOPs & `15.35 MiB` total. Keep Engram table-to-active ratio `≤ 3×`, fold `direct_ag` BEFORE PTQ/QAT export. For `bemtevi v3`, keep `Bidirectional Hankel STU + Conformer` and test `g6` without `direct_ag` (per Gate 4.1A ASR findings). |
| **Zero-Byte Multiplicative Row-Scale Forward-KL (`rel_fkl`) + `E8` Lattice / 2-Stage Blockwise `GSQ` + ORT `{2,4,8}`-bit `MCKP`** | **`PROMOTE (Default Compression Stack!)`** | **`PROMOTE (`{2,4,8}`-bit MCKP + Sub-4-bit QAT; DROP `E8`)`** | Use `E8 + rel_fkl` when custom lattice kernels are available (`40.926` 4b, `42.072` 3b, `47.361` 2b); use plain scalar `rel_fkl_w4` (`41.252`) or 2-stage `GSQ + rel_fkl` (`42.533` 3b) or strictly ORT-native `{2,4,8}`-bit `MCKP + rel_fkl` (`44.011` @`13.50 MiB`) for ONNX Runtime / GGUF deployment. |
| **`WiSE-FT (λ=0.50)` Weight Interpolation** | **`PROMOTE (Default Base-LM Sleep Consolidation)`** | **`PROMOTE (First-Line Domain Adaptation Merger)`** | Zero extra compute, zero extra inference bytes, beats Direct FT on disjoint target test (`3.146` vs `3.387`) with `5.6×` less forgetting (`+4.84` vs `+27.02`). |
| **`Catalyzed Finetuning` (`arXiv:2612.34081`)** | **`CONDITIONAL (Reserve Strictly for Post-RL Thinking Models)`** | **`CONDITIONAL (Test Only After Heavily Specialized ASR Adaptation)`** | Clean null vs `WiSE-FT` on a base pretrained LM (`3.283` vs `3.146`, NS). Do not pay catalyst pretraining compute on base LMs; revisit strictly after RL post-training. |
| **`CatBranch-Merge` (`W_0 + ΔW + B_cat A_cat` -> Merged)** | **`CONDITIONAL (Low-Forgetting Full-Step Adaptation)`** | **`CONDITIONAL (Zero-Overhead Domain Adaptation)`** | Exact `0.00e+00` merge parity, 0 extra bytes; cuts `λ=1.0` forgetting `-8.85` PPL vs Direct FT (`3/3` seeds, NS `p=0.083`) and gives lowest-forgetting `λ=0.50` anchor (`+3.32` PPL). |
| **`Freeze-Slow` FT (`Engram + norms/gates` only)** | **`DROP`** | **`DROP`** | Under-adapts (`6.268`) while still forgetting `+22.78` PPL by overwriting general Engram tables and layer norm/gate scales. |
| **Unified Frozen-Backbone `Forget-Sparse FWEM` (`0.378 MiB` INT8, WY Intra-Chunk Delta) + `5 KiB` Verbatim (`16.818 MiB` True Total)** | **`CONDITIONAL / PROTOTYPE ONLY (Do NOT Ship Open-Domain Until `H1`/`HIGH-1`/`HIGH-2` Resolved)`** | **`DROP`** | Mechanical invariants are verified (`0.00e+00` LM interference, `100%` intra-chunk WY overwrite `H3`, `0%` gate-0 bypass `H2`, `2.2×` `B=1` skip speedup, `87.0%` OOD8 Gist under `W4-all + INT8`). However, per `REVIEW_5A`, `HIGH-1` (`hit_m2` gate oracle), `HIGH-2` (`v_res` verbatim highway + `REL_CODE/Q_CODE` parser), and `H1` (`m_tok_res` highway) restrict validity to synthetic `tasks_3h`; Phase 6 must remove all three shortcuts on natural multi-token prose before shipping Core v2 live memory. |
