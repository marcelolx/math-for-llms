# Independent Adversarial Audit — Phase 3, Gate 3E (`math-for-llms`)

**Auditor scope:** read-only, CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.device("cpu")`, `map_location="cpu"`). I wrote nothing inside the repository except this file; all scratch audit scripts live in `/tmp/audit_3e_*.py`. I independently re-derived every SHA-256 hash, parameter count, KV byte count, causality check, FP32/FP64 KV-decode parity check, trained-checkpoint `STRAT` isolation check, StepJEPA math/left-pad check, benchmark leakage check, and all 20 Holm-Bonferroni paired tests directly from raw code, checkpoints (`results/phase3_gate3e/ckpts/*.pt`), and raw per-run JSONs (`results/phase3_gate3e/3e_*.json`).

---

## Overall Verdict: **PASS WITH CAVEATS**

The **harness, license compliance, checkpoint math, and statistical arithmetic are 100% sound**, and every **Gate 3F `DROP` decision stands** (zero mechanisms promote into Gate 3F; the WikiText-103 `STRAT` regression on quality, W4A8 gap, and decode speed is solid across 3/3 seeds). **However, two severe experimental confounds undermine the scientific interpretation of the synthetic reasoning experiments and must be recorded before citing Gate 3E as mechanistic proof:**
1. **`ModArith` (`Task B`) is broken by `homogeneous_steps=True` + fixed-offset contiguous updates (H1):** `explicit_cot` actually achieved **`100.0%` exact mod-97 arithmetic (`0` errors across all 3 seeds on ID & OOD!)**; its `25.8%` ID / `2.2%` OOD score is a pure `<EOT>` step-count memorization artifact (`1/4` of ID steps, tracking the *final* training batch's `S`), which masks `29` real arithmetic errors in `strat_pure_cot_s42` (`HC3`) and breaks the ModArith OOD ceiling.
2. **`StepJEPA` failed even IN-DISTRIBUTION (`50.0%` ProntoQA ID, `loss_ans = 0.700 ≈ ln 2`, even on seeds with `94–95%` entity probe accuracy), driven by Stage-2 readout/curriculum defects rather than a clean OOD-only or `6.6M` scale limit (H2):** An unsupervised redundant `S+1` readout pass, detached `halt_head` + homogeneous-`S` batches (producing literally constant `5.00 / 4.00 / 4.00` halting), and short 600-step pure rollout prevented even `stepjepa_no_jepa` from solving 3-hop ID proofs.

No numerical discrepancy exists in `summary_gate3e.json` or the 20 Holm-corrected statistics (aside from hand-typed placeholder `vram_mib` values in `phase3/results_3e.tsv`, L1).

---

## 1. Independently Verified Checks

| # | Check | Method (CPU, independent script) | Result | Status |
|---|---|---|---|---|
| 1a | Git branch & clean isolation | `git branch`, `git diff origin/main --stat` | Branch `gate-3e`; **0 edits** to tracked files (`phase3/results.tsv`, `PHASE3_NOTES.md`, `PHASE3_TASK.md` untouched) | ✅ |
| 1b | Clean-room `STRAT` license audit | Full inspection + pattern grep across all `*3e*.py` | **ZERO** copied/imported GPL code from `Mondego/strat`; orthogonal `Data`/`Type` split written purely from scratch | ✅ |
| 1c | Pre-reg SHA-256 lock | SHA-256 of `results/phase3_gate3e/gate3e_prereg.json` vs all artifacts | `c25861f906a429056612803687be8119440cd9005c86ad945903db9fb9e45b93` — exact match in `summary_gate3e.json`, `analysis_gate3e.json`, `GATE3E_REPORT.md`, `GATE3E_NOTES_SNIPPET.md` | ✅ |
| 1d | Raw JSON & `val.bin` integrity | All 55 `3e_*.json` (6 LM + 49 reasoning) | **0 NaNs/Infs**, **0 hyperparam mismatches vs prereg**, exact seeds (`42,43,44` × 18 arms + `s42` `K=2`), `6/6` LM JSONs + all PTQ sub-dicts = exact `282,624` val tok / `1,143,021` val bytes | ✅ |
| 1e | All 20 Holm-Bonferroni stats | Independently re-derived paired `t`, `Δ`, `p_raw`, family Holm, pooled `m=20` Holm in FP64 from raw `3e_*.json` | **0 discrepancies** across all 20 tests (`HA1–HA6`, `HB1–HB8`, `HC1–HC6`) vs `summary_gate3e.json`, `GATE3E_REPORT.md`, `GATE3E_NOTES_SNIPPET.md` | ✅ |
| 2a | Init parity vs Gate 3A `Phase3LM` | `Phase3LM`+`init_model_name_seeded` vs `Phase3ELM(standard)`+`init_model_3e_name_seeded` (`seed=42`, `T=256`) | **68/68** shared tensors bit-identical; forward logit diff = **`0.000e+00`** | ✅ |
| 2b | Param, extra-%, & KV byte accounting | Independent parameter & FP16 KV sum across all 7 configs | LM base `12,588,672` (`3,072 B/tok`), LM `strat_alt` `12,588,096` (`-576` RMSNorm scales only, exact 0 linear diff, `2,304 B/tok = -25%`); Rsn base `6,557,696`, `StepJEPA K=4` `6,593,025` (**`+35,329` = `+0.5387%`**) | ✅ |
| 2c | Causal prefix leak (`T=256`) | All **14** saved trained `.pt` checkpoints, splits `{1, 17, 37, 128, 255}` | **`0.0e+00`** on every split across all 14 ckpts; future diff `0.92–18.05` (all live) | ✅ |
| 2d | Parallel vs KV-sequential parity (`T=256`) | All 14 trained ckpts on CPU FP32 + **CPU FP64** on all ckpts >5e-5, all STRAT, & all StepJEPA (10 ckpts) | FP32: LM `≤2.00e-5`, Rsn `≤1.25e-4` (`rel ≤8.68e-6`); **FP64: `0.00e+00` on all 10 tested ckpts** (proves pure FP32 rounding, zero KV bug) | ✅ |
| 2e | Trained `STRAT` `Data → Type` isolation | All STRAT layers of 4 **trained** `.pt` ckpts (`lm_strat_alt`, `prontoqa_strat_{pure,alt}`, `modarith_strat_pure`) | Value leak **`0.0e+00`**, gradient leak `d(h_type_out)/d(h_data_in)` **`0.0e+00`** (while `data_diff = 37–48`, `grad_T->T = 1.8–76.4`) | ✅ |
| 2f | StepJEPA math (`ReJEPA`, `SIGReg`, `SADL`) | Independent FP64 formula check + Gaussian/collapsed/rank-1 inputs | `log-cosh` vs `log(cosh(e))` diff **`6.94e-17`** (`|e|≤20`), overflow-safe at `|e|=50`; `SIGReg`: `N(0,I)=0.0023` vs collapsed `0.404`; `SADL`: iso `0.0036` vs dup `0.508` / rank-1 `1.672` | ✅ |
| 2g | Trained StepJEPA left-pad rollout parity | Both trained `stepjepa_logcosh_sigreg_s42` ckpts with **artificially varied prompt lengths** (0–21 pad tokens) | Max diff **`4.77e-7`** (ProntoQA) / **`1.64e-5`** (ModArith); **0/8 argmax mismatches** (note `verify_3e.py` tested 0-pad batches, L3) | ✅ |
| 3a | Benchmark zero-leakage & baselines | `tasks_3e.py` + actual generated eval prompts (`2,509 / 512 / 1,008` ProntoQA edges; ModArith triples) | ProntoQA: **0** edge overlap, fixed 70-tok prompt, maj `50.0%`, copy `48.2–49.6%` ✅. ModArith: `(t,d1)` 0 overlap, **but `(t,d2)` 100% overlap** (M3) & **fatal stopping confound** (H1) | ❌ (H1, M3) |
| 3b | `phase3/results_3e.tsv` cross-check | All 19 rows vs raw JSONs | Metrics match to printed precision; **`vram_mib` disagrees on 16/19 rows** (hand-typed estimates vs actual `peak_mem_mib`) | ⚠️ (L1) |

---

## 2. Ranked Findings

### HIGH

**H1 — `ModArith` (`Task B`) is severely confounded by `homogeneous_steps=True` + fixed-offset contiguous updates: `explicit_cot` achieved `100.0%` exact mod-97 arithmetic (`0` errors!), and its `25.8%` ID / `2.2%` OOD accuracy is a pure `<EOT>` batch-memorization artifact that invalidates `HC3`/`HC4` and breaks the ModArith OOD ceiling.**
- **Empirical CPU proof across all 3 saved `3e_modarith_explicit_cot` checkpoints (`s42, s43, s44`; 50 ex/step × 7 steps × 3 seeds = 1,050 examples):**
  - **ZERO (`0`) arithmetic errors** and **ZERO (`0`) operator/operand errors** occurred across all 1,050 ID & OOD examples! Every single generated step is **100.0% exact non-commutative mod-97 arithmetic**.
  - Instead, each seed emits a nearly constant number of steps dictated directly by the `S` value of its **final 1–2 training batches** (verified by replaying `np.random.default_rng(seed + 100)` through 1,800 steps):
    - **Seed 42** (`final batch S = 6`): generates **6.00 steps** on every single example (`min=6.0, max=6.0`) → `100.0%` on `S=6`, `0.0%` on `S=3` and `S=5` (`50/50` late `<EOT>`), `4.0%` on `S=4` (random mod-97 collisions), and **100% exact arithmetic on the first 6 steps of OOD `S=8/9/10`** (`75.0% / 66.7% / 60.0%` step-exact) before halting blindly at step 6!
    - **Seed 43** (`final batch S = 4`): generates **4.08–4.30 steps** across all `S` → `76.0%` on `S=4`, `2.0%` on `S=3` and `S=6`.
    - **Seed 44** (`last two batches S = 5, 6`): generates **5.46–5.68 steps** across all `S` → `62.0%` on `S=6`, `32.0%` on `S=5`, `2.0%` on `S=3,4`.
- **Root cause in code:** `generate_modarith_sample` ([`tasks_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/tasks_3e.py#L259-L273)) hard-codes `n_pre = 1` leading distractor followed by `S` contiguous target updates, while `sample_train_batch` ([`tasks_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/tasks_3e.py#L311-L324)) defaults to `homogeneous_steps=True` (all 64 examples in a batch share the exact same `S`). Consequently, the model executes updates by pure positional offset (`1 + k`) without ever attending to `V_t`, and predicts `<EOT>` from the most recent batch's constant step count — yielding `~1/4 = 25.8%` ID accuracy (`0.259 / 0.256 / 0.258`). `GATE3E_REPORT.md` §3.2 misdiagnoses this as *"step-count-dependent `<EOT>` stopping jitter on shorter `S=3`"*.
- **Direct impact on Gate 3E claims:**
  1. **`HC3` & `HC4` ("Pure/Alt STRAT tie Explicit CoT on ModArith at 25.8%/25.9%") are confounded:** On CPU, `3e_modarith_strat_pure_cot_s42` actually makes **29 arithmetic errors** across 350 examples (`91.3–96.7%` ID step-exact vs **`100.0%` / `0` errors** for `explicit_cot_s42` and `strat_alt_cot_s42`). Pure STRAT *does* hurt mod-97 arithmetic; the `~25.8%` stopping-step floor hid it.
  2. **The Stage-1 frozen teacher for ModArith `StepJEPA` never learned to read `V_t` for termination**, and `ModArith` has **no valid OOD CoT baseline (`2.2%`)** for `HA4`/`HB4`/`HB8`.
- **Fix:** Caveat `ModArith` explicitly as confounded for `HC3`/`HC4` and OOD CoT comparisons (do not cite it as a "clean STRAT arithmetic tie"). To fix `ModArith` in any future gate: randomize `n_pre` / interleave distractors so the model MUST match `V == V_t`, and set `homogeneous_steps=False` for CoT training.

**H2 — `StepJEPA` failed even IN-DISTRIBUTION (`50.0%` ProntoQA ID, `loss_ans = 0.700 ≈ ln 2`, even on seeds with `94–95%` entity probe accuracy), driven by Stage-2 readout/curriculum defects that confound the mechanistic "continuous drift at 6.6M" narrative.**
- **What the raw data actually shows:** `GATE3E_REPORT.md` §1 and §6.1 frame StepJEPA as *"ZERO end-to-end OOD reasoning accuracy transfers at 6.6M scale"* and a *"textbook validation of `2612.26987`"* where continuous superposition drift breaks OOD readout. Yet **all four StepJEPA arms (including `stepjepa_no_jepa`!) remain at pure chance even on IN-DISTRIBUTION 3–5 hop proofs and even with ORACLE step counts:**
  - ProntoQA `val_id`: `49.89%` (`no_jepa`), `50.93%` (`mse+sigreg`), `50.85%` (`logcosh+sigreg`), **`50.00% ± 0.00%`** (`+SADL`, oracle ID `49.63%`). Final training `loss_ans` at step 1,200 is **`0.699–0.703`** (literally `ln(2) = 0.693` uniform coin flip!) — even on `+SADL` seeds `s43` and `s44` where the frozen 64-way entity probe reached **`94.3%` and `95.1%` ID** (`69.5%` / `80.0%` OOD)!
  - ModArith `val_id`: `1.92%–2.61%`, with `loss_ans` actually **rising** from `3.53–3.65` at step 800 to **`3.98–4.31`** at step 1,200 (approaching `ln(97) = 4.575`).
- **Three concrete Stage-2 design confounds verified in [`models_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/models_3e.py#L698-L775) & [`train_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/train_3e.py#L625-L654):**
  1. **Unsupervised redundant `S+1` readout pass:** On CPU, the frozen Stage-1 ProntoQA teacher (`explicit_cot_s42`) already predicts `TRUE/FALSE` with **`100.0%` accuracy** directly from step `S-1` slot 3 (`step_token_pos[:, S-1, 3]`) — no `S+1`-th step exists in the teacher! Yet `forward_stepjepa_train` appends an extra unsupervised `S+1`-th latent pass (`u_ro = final_norm(z_{S-1}) * latent_in_scale + latent_slot`, with `latent_in_scale ≈ 0.044`), asking the Stage-1 `lm_head` to decode `TRUE/FALSE` from an out-of-distribution extra pass while steps `1..600` (`n_lat < S`) trained `z[:, -1, :]` to predict the next *entity* token instead. On `3e_prontoqa_stepjepa_logcosh_sigreg_s42`, even a supervised binary linear probe trained on `z_s[:, -1, :]` at `s=3` (readout pass of `S=3`) reaches only **`60.0%`**.
  2. **Detached `halt_head` + `homogeneous_steps=True` forces blind positional halting:** `predict_halt_logit(..., detach_latent=True)` prevents halting gradients from shaping `z_s`, and homogeneous-`S` batches make halting a constant per-batch step index. On ProntoQA `+SADL`, `mean_halt_step` is literally **`5.00 / 4.00 / 4.00`** across seeds on **both ID and OOD** (zero input dependence!). On `logcosh_sigreg_s42`, `p_halt` rises to `0.87–0.90` at `s=4–5` and then *falls back* to `0.11–0.20` at `s=6–7` (pure RoPE position memorization).
  3. **Severe gradient starvation of `loss_ans`:** Only **600 steps** of pure rollout run (`steps 601..1200`), with a single answer token backpropagated through `6 × (S+1) = 24–42` sequential transformer layers (scaled by `~0.044` per hop), dominated by `S × 4` JEPA/SIGReg/SADL targets (`jepa_weight=1.5`). On `s42` ProntoQA `S=4`, `latent_init` gradient norm from `loss_ans` alone is `4×` smaller than the full loss (`0.00417` vs `0.01634`).
- **Fix:** The Gate 3F `DROP` stands (do not promote an unworking latent-CoT head), **but** downgrade the report's claim from "proves `StepJEPA` fails OOD at 6.6M scale" to *"failed to converge even ID under this Stage-2 `S+1`/detached-halt/600-step setup"*. Any revisit must first verify `>90%` ID accuracy on `stepjepa_no_jepa` (reading `ans` directly from step `S-1`, mixing `S` within batches, and decoupling readout/halting).

---

### MEDIUM

**M1 — `SIGReg + SADL` anti-collapse `CONDITIONAL` verdict rests on a non-significant, 2/3-seed effect (`HB5 p_raw = 0.147, p_holm = 1.0`) where seed 42 still collapsed (`erank = 4.92`, `9.4%` probe).**
- **0 of 14** pre-registered StepJEPA tests (`HA1–HA6, HB1–HB8`) reach even raw `p < 0.05`.
- On ProntoQA `+SADL`, per-seed OOD probe is `s42 = 9.43%` (`erank = 4.92`, hop 1→2 collapses `48.7% → 7.6%`), `s43 = 69.46%` (`erank = 31.76`), `s44 = 79.96%` (`erank = 36.56`). That gives `HB5 p_raw = 0.1469` (`p_holm = 1.0`), and even post-hoc vs `no_jepa`, `+SADL` is `p = 0.151` (`probe`) and `p = 0.166` (`erank`). On ModArith, `+SADL` is strictly null (`6.03% vs 5.85%, p = 0.916`) and has *lower* hop-1 probe (`34.6%`) than `MSE+SIGReg` (`49.5%`) and `logcosh+SIGReg` (`39.0%`).
- Ironically, **`MSE + SIGReg` (without SADL)** is the only arm that beats `no_jepa` cleanly on 3/3 seeds (`ProntoQA probe: 15.7/12.4/13.1% vs 3.0/2.8/3.2%`, post-hoc `p = 0.0080`; `erank: p = 0.0298`; `ModArith erank: p = 0.0105`), yet Family A pre-registered `logcosh+SIGReg` (not `MSE+SIGReg`) vs `no_jepa`.
- **Fix:** Replace "unambiguously cures latent collapse" for `+SADL` with an explicit note of the `s42` collapse (`erank = 4.92`), and label `SIGReg+SADL` **`CONDITIONAL (unverified / high-variance research tool)`**.

**M2 — `STRAT` LM losses (`HC5/HC6`) clear Family-C Holm (`0.045 / 0.040`) but NOT pooled `m=20` Holm (`0.171 / 0.133`), and ProntoQA `strat_alt_cot`'s variance is a 1/3 grokking failure (`s44 = 100.0% ID / 94.2% OOD`!).**
- Per Gate 3B+ carry-forward rules (`REVIEW_3B_PLUS.md` §4), pooled Holm across all `m=20` confirmatory tests is primary: **0/20 tests clear pooled `p_holm < 0.05`**.
- The **`STRAT` `DROP` verdict still holds strongly**, because `3e_lm_strat_alt` loses **3/3 seeds** on every quality, PTQ, and GPU-speed metric (`FP32 +0.644`, `W4A8 +0.784`, `W4A8 gap +0.141 [p=0.0124]`, `RS1 +0.733 [p=0.0072]`, `E8 +0.717 [p=0.0083]`, `MPS B=1 1.15× [p=0.0016]`, `MPS B=32 -14.8% [p=0.0120]`), and pure STRAT collapses 3/3 on ProntoQA (`-24.4pp`).
- Still, for balance: on ProntoQA, `strat_alt_cot` per-seed results are `s42 = 98.3% ID / 72.2% OOD`, `s43 = 50.3% ID / 49.7% OOD` (failed to grok within 1,500 steps), and **`s44 = 100.0% ID / 94.2% OOD` — the single highest OOD reasoning score in Gate 3E**, beating all 3 `explicit_cot` seeds (`85.4 / 66.4 / 70.6%`). The report hides this behind "SD=22.3pp".

**M3 — ModArith `(t, d2)` variable pairs have `100%` train/val/OOD overlap, and `tasks_3e.py` docstrings contradict the implemented benchmark.**
- `_build_modarith_triples()` ([`tasks_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/tasks_3e.py#L125-L138)) partitions only `(target, d1)` via `(t + d1) % 6`; `d2` spans all remaining 10 variables, so **`128/128` (`100%`) of val_id and `132/132` (`100%`) of test_ood `(t, d2)` pairs appear in `train`**. Calling this "0% var-pair overlap" without qualifying "`(V_t, V_d1)` only" is imprecise.
- Module docstring & inline comments in [`tasks_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/tasks_3e.py#L16-L24) describe an outdated ModArith design (`E0..E63`, `(u+v)%8`, 20 rules, `[op_k, a_k, s_k, r_k]`, "57-tok"/"63-token" prompt) that disagrees with the actual code (`V0..V11`, `(t+d1)%6`, 12 updates, `[op_k, N_{a_k}, =, N_{s_k}]`, 66-tok prompt).

**M4 — `LM` decode throughput (`B=32`) was measured at `T=32` only (kernel-launch bound), and `CPU B=1` slowdown is non-significant.**
- `train_3e.py` benchmarks `mps_b32` at **`seq_len=32`** (half of `B=1`'s `seq_len=64`). At `T=32`, `-25%` KV cache savings (`2,304` vs `3,072 B/tok`) cannot amortize the 3× kernel launches from splitting SwiGLU into `gate_proj + mlp_type + mlp_data` (even though `lm_strat_alt` has `-1.47%` fewer block MACs: `9.880M` vs `10.027M` and `+2.5%` faster training `tok/s`). The report's revisit condition (`T ≥ 32k` + fused kernels) is appropriate, but quote `T=32` explicitly in the table.
- `CPU B=1` decode (`1.369 vs 1.277 ms`, `+7.2%`) has paired `p = 0.169` (not significant), unlike MPS `B=1` (`p = 0.0016`) and `B=32` (`p = 0.0120`).

---

### LOW

- **L1 — `phase3/results_3e.tsv` `vram_mib` column contains hand-typed estimates disagreeing with raw JSONs on 16/19 rows.** Actual `peak_mem_mib` is `2088.7` (`lm_baseline`, TSV says `3500`), `2114.7` (`lm_strat_alt`, TSV `3500`), `2003.7–2067.7` (`stepjepa_no_jepa`, TSV `3300`), **`3683.7`** (`stepjepa_*_sigreg`, TSV `3300`), and **`3323.7`** (`strat_alt_cot`, TSV `2800`). Generate TSV rows programmatically from JSONs.
- **L2 — Dead/unused config fields & imports.** `Phase3EConfig.teacher_aux_weight = 0.5`, `ema_decay = 0.99`, and `update_ema` imported in [`train_3e.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase3/train_3e.py#L53) are never used (`teacher_model` is a frozen Stage-1 snapshot; `verify_3e.py` docstring mentions non-existent `teacher_aux` loss).
- **L3 — `verify_3e.py`'s left-pad StepJEPA parity test tested zero padding.** Because ModArith prompts are fixed-length (66 tokens), `verify_left_pad_stepjepa_parity` had `prompt_mask = all True` (zero pad tokens!). *(Verified clean independently on CPU with 0–21 artificial pad tokens on both trained StepJEPA checkpoints: `≤1.64e-5`, `0/8` argmax mismatches.)*
- **L4 — `analyze_gate3e.py` verified `STRAT` `Data → Type` isolation on a fresh random block, not on trained checkpoints.** *(Verified clean independently on CPU across all STRAT layers of 4 trained checkpoints: `0.0e+00` value & gradient leak.)*
- **L5 — Minor framing slips:**
  - `ModArith` `K=2` vs `K=4` ablation is `n=1` (`s42` only) on a seed where `K=4` itself had `5.33%` OOD probe and chance task accuracy; avoid stating it "proves" `K=2` bottlenecks symbolic capacity generally.
  - `ModArith` hop-1→hop-2 probe cliff (`49.5% → 2.7%`) conflates nonlinear arithmetic drift with the **first continuous feedback transition** (`u_0 = latent_init` reads clean discrete prompt tokens `[BOT, N_{s0}]`, whereas `u_1 = final_norm(z_0) * 0.044 + latent_slot` is the first continuous loop step).

---

## 3. Auditor Dual-Transfer Scorecard

| Mechanism | Report A (`≤500M` LLM) | **Auditor A** | Report B (`bemtevi v2` W4A8 ASR) | **Auditor B** | Auditor rationale |
|---|---|---|---|---|---|
| **`StepJEPA` (`K=4`, Forward Curriculum + Halting)** | `DROP` (revisit ≥1B / discrete-hybrid) | **`DROP` (revisit only after fixing Stage-2 ID convergence)** | `DROP` | **`DROP`** ✓ | Gate 3F `DROP` is clear, but Stage-2 failed even ID (`50.0%` ProntoQA, `loss_ans=0.700`) due to `S+1` readout/detached-halt/600-step confounds (H2), so failure is not cleanly isolated to `6.6M` scale. |
| **`ReJEPA log-cosh` (vs `MSE`)** | `DROP` | **`DROP`** ✓ | `DROP` | **`DROP`** ✓ | Null/slightly worse vs `MSE` across all 4 tests (`p=0.184–0.825`); `MSE+SIGReg` beat `logcosh+SIGReg` on hop-1 probe on both tasks. |
| **`SIGReg` + `SADL` Anti-Collapse** | `CONDITIONAL` (research/SSL tool only) | **`CONDITIONAL (unverified / high-variance research tool)`** | `DROP` (revisit SSL speech) | **`DROP`** ✓ | `HB5` is non-significant (`p_raw=0.147, p_holm=1.0`); `s42` still collapsed (`erank=4.92, 9.4%` probe), and ModArith probe is null (`p=0.916`) (M1). |
| **Clean-Room `STRAT` (`Data`/`Type` Split, Pure & Alt)** | `DROP` | **`DROP`** ✓ | `DROP` | **`DROP`** ✓ | Loses 3/3 seeds on WikiText-103 FP32 (`+0.644`), W4A8 (`+0.784`, gap `+0.141`), RS1/E8, and MPS decode (`1.15×` B=1, `-14.8%` B=32); pure STRAT collapses ProntoQA (`-24.4pp`) and adds 29 arithmetic errors on ModArith `s42` (H1, M2). |

---

## 4. Three Structural Recommendations for Gate 3F & Any Future Reasoning Benchmarks

1. **Before running Gate 3F, enforce programmatic TSV export and keep pooled Holm primary:**
   - Generate `results*.tsv` directly from raw JSONs (never hand-type `vram_mib` or summary metrics, eliminating L1).
   - Report pooled Holm across all `m` pre-registered confirmatory tests as the primary significance bar, and keep `STRAT` / `StepJEPA` / `ReJEPA` **out** of the Gate 3F Micro-LM composition bake-off.
2. **Fix synthetic reasoning benchmark & batching discipline before any future CoT/latent-reasoning gate:**
   - Never train CoT or halting models with `homogeneous_steps=True` (H1, H2): mixing step counts within every batch is mandatory so `<EOT>` / `p_halt` cannot memorize batch-level step counts.
   - Never hard-code fixed distractor offsets (`n_pre = 1` + contiguous target block): randomize distractor positions and log **step-level arithmetic accuracy** separately from **`<EOT>` stopping accuracy** so 100%-arithmetic stopping bugs are immediately visible.
   - Enforce a **Stage-2 ID convergence gate** (`>90%` ID accuracy on `no_jepa` / baseline latent CoT) before attributing OOD failures to scale or continuous drift, and read the final answer at step `S-1` (aligned with the teacher) rather than an unsupervised `S+1` pass.
3. **Audit real artifacts, not synthetic substitutes:**
   - Run `STRAT` isolation checks on **trained** checkpoints (L4), test left-pad parity on **actually variable-length** prompts (L3), and benchmark `B=32` decode at realistic context lengths (`T ≥ 256`, M4).
