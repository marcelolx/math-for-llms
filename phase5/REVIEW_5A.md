# Independent Read-Only CPU-Only Adversarial Audit — Phase 5, Gate 5A (`math-for-llms`)

- **Audit Scope:** Full read-only CPU-only adversarial audit (`CUDA_VISIBLE_DEVICES=-1`, `assert not torch.cuda.is_available()`, `map_location="cpu"`) of Phase 5 Gate 5A (`5A.1`, `5A.2`, `5A.3`, `5A.4`) on branch `phase5-gate5a` (`base_commit dc08698`, pre-registration lock `a7631cb`).
- **Artifacts Audited:** [gate5a_prereg.json](file:///C:/Users/marce/projects/math-for-llms/phase5/gate5a_prereg.json), [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py), [run_gate5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/run_gate5a.py), [verify_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/verify_5a.py), [analyze_gate5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/analyze_gate5a.py), [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md), [PHASE5_NOTES.md](file:///C:/Users/marce/projects/math-for-llms/phase5/PHASE5_NOTES.md), [results.tsv](file:///C:/Users/marce/projects/math-for-llms/phase5/results.tsv), all raw per-seed JSONs in `results/phase5_gate5a/`, and trained checkpoints `5a_champ_g6_s42.pt` + `5a4_adapter_5a_champ_g6_s42.pt`.

---

## 1. Executive Verdict: **`PASS WITH CAVEATS`**

**Summary Justification:**
- **Core scientific rigor, pre-registration integrity, statistics, and Sub-Gates `5A.1` / `5A.2` / `5A.3` PASS cleanly.** The pre-registration SHA-256 (`0a02038d341edb4aba737c06a10afb9212e36c0ed305e0940955103efdcfd4a7`) is bit-exact across disk, code, JSONs, and reports; all training artifacts strictly post-date commit `a7631cb`; the two post-`a7631cb` diffs in `run_gate5a.py` match §2 disclosure with zero hyperparameter or hypothesis drift; all 19 `float64` paired `t`-tests and family/pooled Holm-Bonferroni corrections (`12/19` fam, `9/19` pooled) reproduce to `0.000e+00` max discrepancy; `5A.1` checkpoint causality (`0.00e+00`), streaming decode (`1.049e-5`), `direct_ag` weight-fold (`1.144e-5`, including all 6 `g_proj` biases), and deployed `15.3445 MiB` byte accounting are verified from scratch on CPU; `5A.2` calibration has verified `0` stride-1 32-gram overlap against BOTH `val.bin` and `test.bin` and 100% ORT `{2,4,8}`-bit MCKP compliance; and `5A.3` has `0` namespace leaks and `0.00e+00` `CatBranch-Merge` parity.
- **Why `PASS WITH CAVEATS` (2 `HIGH`, 4 `MEDIUM`, 4 `LOW` findings):**
  1. **Two `HIGH` architectural shortcuts in `5A.4` (`UnifiedBrain5A`)** undermine open-domain interpretation of `Gate F1 = 100%` / `Local = 99.6–100%` (`M4`) and `Verbatim EM = 100%` (`H_D4`): (a) `_compute_read_gate_logits` relies on a hardcoded exact-token-equality feature (`hit_m2`, weight norm `6.842` vs `0.326` mean `h_ans`), and zeroing it collapses `local_acc` from `100.00% → 3.12%` (chance); (b) `Verbatim` uses an undisclosed `10×`-stronger additive logit-space residual highway (`v_res`) paired with a schema-hardcoded `(REL_CODE / Q_CODE)` parser, and zeroing `v_res` collapses `verbatim_em_acc` from `100.00% → 0.00%` (`0.52%` tok acc).
  2. **Two `MEDIUM` reporting/accounting bugs** must be fixed in `GATE5A_REPORT.md` & `results.tsv`: (a) `5A.4`'s `15.728 MiB` deployed footprint omits the `1,994,702` static adapter weights (`1.091 MiB` at W4+FP16 → true total **`16.818 MiB`**), and `results.tsv` under-reports `5A.4` params by `94,702` (`31.497M / 14.720M` vs actual `31.591M / 14.814M`); (b) per-stage peak VRAMs for `5A.2`, `5A.3`, and `5A.4` are scrambled in both `GATE5A_REPORT.md` §2 and `results.tsv` (actual maxes: `5A.2 = 1,814`, `5A.3 = 2,500`, `5A.4 = 954 MiB` vs reported `2,500 / 2,178 / 2,354 MiB`).
  3. **Two `MEDIUM` methodological nuances:** `5A.2` `run_blockwise_gsq_5a` skips `tok_emb` (`24.59%` of quantized backbone weights left at RTN codes), and `5A.3` `Catalyzed Finetuning` (`arXiv:2612.34081`) ran a single fixed `pre_lr = 5e-4` / `100`-step configuration on a base (non-RL) LM and mislabeled `train.bin[30M..40M]` as "unused" (`~25%` of `5A.1` draws sampled that range).

---

## 2. Verified Checks Summary Table (All 7 Checks Executed on CPU)

| # | Audit Check | Independent CPU Measurement | Verdict |
|---|---|---|---|
| **1** | **Pre-Registration SHA-256 & Git Provenance** | Disk SHA-256 = `0a02038d341edb4aba737c06a10afb9212e36c0ed305e0940955103efdcfd4a7` matches `run_gate5a.py`, `summary_gate5a.json`, `analysis_gate5a.json`, `GATE5A_REPORT.md`, `PHASE5_NOTES.md`. Commit `a7631cb` (`09:55:43 -0300`) strictly precedes all 9 `5A.1` `.pt`/`.json` (`10:13:35–12:29:33`), `5A.2` (`12:29:53–13:13:52`), `5A.3` (`13:24:52–13:46:03`), and `5A.4` (`14:11:27–14:34:56`). Only `run_gate5a.py` modified post-`a7631cb` (`+46/-24`), matching §2 disclosure (`micro_b = 6×4` exact grad accum + latency `n_chunks=2` fix + adapter `.pt` export). | **PASS** |
| **2** | **Exact `float64` Statistical Reproduction** | Recomputed all 19 paired `t`-tests, family-wise Holm (`A=5, B=6, C=4, D=4`), and global pooled Holm (`m=19`) from raw per-seed JSONs: max exact diff vs `summary_gate5a.json` & `analysis_gate5a.json` is **`0.000e+00`** (`p`, `p_holm_fam`, `p_holm_pool`). Counts match (`12/19` fam, `9/19` pooled). `H_D4=1.0` sensitivity keeps all 8 remaining pooled-Holm hypotheses significant with exact `max p_holm_pool = 0.043037 < 0.05` (minor report typo: `≤ 0.042` → `≤ 0.0431`, see `LOW-2`). | **PASS** *(minor typo)* |
| **3** | **5A.1 Trained Checkpoint CPU Verification (`5a_champ_g6_s42.pt`)** | `max_prefix_leak = 0.000e+00` (`min_future_diff = 14.1385`) across 7 splits at `T=256`; streaming KV/SWA/Engram parity `1.049e-5` (on-device & CPU-offload, `< 3e-5`); algebraic `direct_ag` weight-fold parity `1.144e-5` (`< 3e-5`) with all 6 `g_proj` biases updated (`Δ = [3.173, 0.728, 0.100, 0.218, 0.424, 0.158]`); `w4a8_all` override parity `0.000e+00`; manual byte accounting = `6,652,708 B (6.3445 MiB)` bb + `9,437,184 B (9.0000 MiB)` Engram INT4 = `16,089,892 B (15.3445 MiB ≈ 15.345 MiB)` exact. | **PASS** |
| **4** | **5A.2 Compression & Calibration Integrity** | Re-ran `sample_train_calib_sequences_strict(n_seqs=1600, seed=202650)` on CPU: exact match to `5a2_calib_info.json` with **`0`** stride-1 32-gram overlaps vs `val.bin + test.bin`. All 3 seeds of `mckp_1350_rel_fkl` (`4.4995 + 9.0000 = 13.4995 MiB`, bits `{2:30, 4:17, 8:6}`) and `mckp_1250_rel_fkl` (`3.4991 + 9.0000 = 12.4991 MiB`, bits `{2:39, 4:12, 8:2}`) strictly satisfy ORT `{2,4,8}`-bit compliance. **Caveat:** `run_blockwise_gsq_5a` skips `tok_emb` (`24.59%` of quantized backbone weights, `MEDIUM-3`). | **PASS WITH CAVEATS** |
| **5** | **5A.3 Continual Adaptation & `2612.34081` Faithfulness** | Regenerated full `1.8M / 131k / 131k` structured telemetry corpus on CPU: **`0` namespace leaks** across `train` (`svc-alpha-*`), `val` (`svc-beta-*`), `test` (`svc-gamma-*`). `CatBranch-Merge` parity = `0.00e+00` across 3/3 seeds (`0` extra params). `apply_weight_merge_5a` implements exact `θ_post + λ(θ_sim_ft − θ_sim)` (`2612.34081`) and `θ_post + λ(θ_sim_ft − θ_post)` (`Seq Ctrl`). **Caveats:** single fixed `pre_lr = 5e-4`, base non-RL LM + narrow synthetic template, and `train.bin[30M..40M]` had `~25%` overlap with `5A.1` uniform draws (`MEDIUM-4`). | **PASS WITH CAVEATS** |
| **6** | **5A.4 Unified "20W Brain" CPU Verification (`s42`)** | Exact `0.000e+00` LM `Mem-Off` logit diff & slow-weight mutation verified on CPU. 64-ep CPU re-eval reproduces all regimes (`id4_on = 97.66%`, `id4_off = 2.34%`, `id4_der = 21.09%`, `id4_w4_i8 = 98.05%`, `ood8_w4_i8 = 84.77%`, `gate0 = 0.39% Gist / 0.00% VerbEM`, `intra_ovw_i8 = 100.00% / 0.00% stale`, `h_only = 42.19%`, `x0_only = 97.27%`, `no_res_hw = 2.34%`). **Major caveats:** hardcoded `hit_m2` gate oracle (`HIGH-1`), undisclosed `v_res` verbatim highway + `Q_CODE/REL_CODE` parser (`HIGH-2`), omitted `1.091 MiB` adapter bytes (`MEDIUM-1`), and batch-wide short-circuit condition (`LOW-1`). | **PASS WITH CAVEATS** |
| **7** | **Report & Tables Cross-Check** | Core PPL, BPB, top-1, OOD N-gram, `5A.3`, and `5A.4` accuracy/latency numbers in `GATE5A_REPORT.md` & `PHASE5_NOTES.md` match `analysis_gate5a.json` and raw JSONs cleanly. **Bugs found:** scrambled per-stage peak VRAMs for `5A.2/5A.3/5A.4` (`MEDIUM-2`), omitted `5A.4` adapter bytes & `94k` param error in `results.tsv` (`MEDIUM-1`), and `≤ 0.042` vs `0.04304` typo (`LOW-2`). | **PASS WITH CAVEATS** |

---

## 3. Ranked Adversarial Findings

### HIGH Severity

#### `HIGH-1` — `5A.4` Read Gate Relies on a Hardcoded Token-Equality Oracle (`hit_m2`), Not Contextual Novelty
- **Location:** [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1627-L1641) (`UnifiedBrain5A._compute_read_gate_logits`), [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md#L32), [PHASE5_NOTES.md](file:///C:/Users/marce/projects/math-for-llms/phase5/PHASE5_NOTES.md#L22).
- **Root Cause:** `_compute_read_gate_logits` computes `hit_m2 = (pref_ctx == pref_flat[:, -2:-1]).any()` and `hit_m1 = (pref_ctx == pref_flat[:, -1:]).any()` over `q_prefix[:, :-2]`, concatenating them to `h_ans` before `gate_fc1`. In `tasks_3h.py`, every local query has `q_prefix[-2] == q_prefix[2]` (`hit_m2 == 1`), whereas every evicted gist/verbatim query has `hit_m2 == 0`. Thus `hit_m2` is an exact deterministic indicator of `1 - q_needs_mem` tailored specifically to the `tasks_3h` 9-token prompt template.
- **CPU Empirical Proof (`s42`, 64 ID4 episodes):**
  - Weight column L2 norms in `gate_fc1.weight`: `mean(h_ans[0:384]) = 0.3261`, `max(h_ans) = 0.4838`, **`hit_m2 (col 384) = 6.8420`** (**`21.0×` mean**, **`14.1×` max**), `hit_m1 (col 385) = 0.4721`.
  - Zeroing `(hit_m2, hit_m1)` at inference (keeping `h_ans` untouched): **`local_acc` collapses `100.00% → 3.12%`** (exact `1/32` chance) and **`Gate F1` drops `100.00% → 88.89%`** (predicts `gate = 1` on `100%` of queries: `recall = 100%`, `precision = 4/5 = 80%`, `0%` true-negative local skip rate).
- **Consequence & Fix:** `M4` (`Gate F1 = 100%`, `OOD8 Local = 99.61%`) is not learned contextual novelty detection on frozen `h_ans`. Disclose this explicitly in `GATE5A_REPORT.md` §6 and `PHASE5_NOTES.md`; for Phase 6 open-domain prose, replace `(hit_m2, hit_m1)` with an attention-entropy / top-1 logit-margin / learned key-similarity uncertainty signal that works across arbitrary multi-token entities and coreference.

#### `HIGH-2` — `5A.4` Verbatim 100% EM Uses an Undisclosed Additive Residual Highway (`v_res`) + Schema-Hardcoded `(REL_CODE / Q_CODE)` Parser
- **Location:** [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1348-L1431) (`VectorizedVerbatimStore5A`), [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1665-L1684) (`_build_verbatim_tokens`), [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1732-L1735), [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1806-L1809).
- **Root Cause:**
  1. `GATE5A_REPORT.md` §6 honestly discloses that FWEM Gist relies on the step-0 residual highway `m_tok_res` (`no_res_highway = 2.34%`), but **does not disclose** that Verbatim uses an identical `10×`-stronger direct residual highway `v_res = hit_f * proj_emb` added directly to `h_pred[:, 0..5, :]` after `_epi_readout` and immediately before `_lm_logits` (while `v_in` injected into the backbone is scaled by `0.1×`).
  2. `VectorizedVerbatimStore5A` hardcodes exact synthetic schema tokens `REL_CODE` (eviction-time trigger) and `q_prefix[..., -2] == Q_CODE` / `q_prefix[..., -1]` (query-time trigger) with fixed `CODE_LEN = 6`.
- **CPU Empirical Proof (`s42`, 64 ID4 episodes):**
  - Zeroing `v_res` while keeping `v_in` intact collapses **`verbatim_em_acc` from `100.00% → 0.00%`** and **`verbatim_tok_acc` from `100.00% → 0.52%`** (while `gist_all = 97.66%` and `local = 100.00%` stay unaffected).
- **Consequence & Fix:** While `REVIEW_3H H2` (no out-of-band `q_key_tokens`, `gate=0 → 0.00%`) is genuinely fixed mechanically, `H_D4` (`100.00%` Verbatim EM) is a schema-hardcoded key-value lookup bypassing the Transformer through `v_res`. Disclose `v_res` alongside `m_tok_res` in `GATE5A_REPORT.md` §6, and replace hardcoded `REL_CODE/Q_CODE` triggers with a learned salience/span-boundary indexer + attention-only readout (no `m_tok_res`/`v_res`) in Phase 6.

---

### MEDIUM Severity

#### `MEDIUM-1` — `5A.4` Deployed Footprint Omits `1.091 MiB` Static Adapter Weights & `results.tsv` Under-Reports `5A.4` Parameters by `94,702`
- **Location:** [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md#L33), [results.tsv](file:///C:/Users/marce/projects/math-for-llms/phase5/results.tsv#L19), [5a4_unified_5a_champ_g6_s42.json](file:///C:/Users/marce/projects/math-for-llms/results/phase5_gate5a/5a4_unified_5a_champ_g6_s42.json#L6).
- **Exact CPU Verification:**
  - `5a_champ_g6`: `29,596,326` total (`12,819,110` active); deployed W4+Engram INT4 = `16,089,892 B` (`15.3445 MiB`).
  - `UnifiedBrain5A` adapter: **`1,994,702` params** (`1,916,928` in `Phase3QuantLinear` + `77,774` in plain `nn.Linear`/1D/buffers).
  - Exact adapter storage: **`1,143,964 B` (`1.0910 MiB`)** packed at W4+FP16 (matching `w4a8_all` evaluation), or `3.8046 MiB` FP16 / `7.6092 MiB` FP32.
  - **True full deployed footprint** (`backbone W4 + Engram INT4 + adapter W4/FP16 + INT8 FWEM + 5 KiB Verbatim`): `15.3445 + 1.0910 + 0.3779 + 0.0049 =` **`16.818 MiB`** (reported as `15.728 MiB`, omitting the adapter).
  - **True `UnifiedBrain5A` parameter counts:** `31,591,028` (**`31.591M`**) total / `14,813,812` (**`14.814M`**) active — `results.tsv` line 19 reports `31.497M / 14.720M` (`-94,702` params error).

#### `MEDIUM-2` — Scrambled Per-Stage Peak VRAM Figures in `GATE5A_REPORT.md` & `phase5/results.tsv`
- **Location:** [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md#L44), [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md#L56), [results.tsv](file:///C:/Users/marce/projects/math-for-llms/phase5/results.tsv#L5-L19).
- **Exact Raw JSON Comparison:**
  - `5A.1`: `g2 = 2,226`, `g6 = 2,246`, `g6_noag = 1,980 MiB` → Reported `≤ 2,246 MiB` (**Correct**).
  - `5A.2`: Raw JSONs = `[1810.0, 1814.0, 1814.0]` (**`max = 1,814 MiB`**) → Misreported as **`2,500 MiB`** in `GATE5A_REPORT.md` §2 and all 9 `5A.2` rows of `results.tsv`.
  - `5A.3`: Raw JSONs = `[2380.0, 2500.0, 2500.0]` (**`max = 2,500 MiB`**) → Misreported as **`2,178 MiB`** in `GATE5A_REPORT.md` §2 and all 5 `5A.3` rows of `results.tsv`.
  - `5A.4`: Raw JSONs = `[954.0, 950.0, 950.0]` (**`max = 954 MiB`**) → Misreported as **`2,354 MiB`** in `GATE5A_REPORT.md` §2 (table AND bullet 1!) and `results.tsv` line 19.
- **Impact:** Overall maximum (`2,500.0 MiB < 3,200 MiB`) is still valid and satisfies the GTX 1650 memory guardrail with 700 MiB margin, but per-stage attribution in the report and TSV must be corrected.

#### `MEDIUM-3` — `5A.2` `run_blockwise_gsq_5a` Skips `tok_emb` (`24.59%` of Quantized Backbone Weights)
- **Location:** [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L774-L868) (`run_blockwise_gsq_5a`).
- **Root Cause:** `run_blockwise_gsq_5a` initializes `tok_emb` via RTN (`build_rtn_state_5a`) and optimizes GSQ discrete codes only for `blocks.0..5` and `engram_modules.{1,2}.{w_k,w_v}`. `tok_emb` (`3,145,728 / 12,793,344 = 24.59%` of quantized 2D active weights, also tied to `lm_head`) never receives GSQ code optimization (only group-scale tuning in Stage 2 `rel_fkl`), whereas `e8_3bit_rel_fkl` and `e8_2bit_rel_fkl` apply E8 lattice quantization to `tok_emb` as well.
- **Impact:** Partially handicaps plain-scalar `gsq2s_rel_fkl_w3` (`42.533`) and `gsq2s_rel_fkl_w2` (`50.517`) relative to `e8_{3,2}bit_rel_fkl` (`42.072` / `47.361`). Note this is conservative against `gsq2s`, which still clears `H_B3` and `H_B5` at `SIG_POOL`.

#### `MEDIUM-4` — `5A.3` `Catalyzed Finetuning` (`arXiv:2612.34081`) Scope & Single-Point Catalyst Hyperparameter Limits
- **Location:** [run_gate5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/run_gate5a.py#L583-L685), [gate5a_prereg.json](file:///C:/Users/marce/projects/math-for-llms/phase5/gate5a_prereg.json#L43-L57).
- **Findings:**
  1. Only one catalyst setting (`catalyzed_pre_steps = 100`, `catalyzed_pre_lr = 0.0005`, no `pre_lr` sweep) was tested.
  2. `5a_champ_g6` is a `12.8M`-active base pretrained (non-RL) LM, and `generate_structured_domain_corpus` collapses from `2,258.6` to `3.15` PPL (a narrow synthetic template despite verified `0` namespace leakage). Thus the null result (`H_C2`/`H_C3` NS vs `WiSE-FT`) establishes a regime boundary for base LMs at this single `pre_lr`, not a refutation of `arXiv:2612.34081` on post-RL models.
  3. **Minor provenance label error:** `gate5a_prereg.json` describes `train.bin[30M..40M]` as `"Unused tail of train.bin [30M..40M]"`, whereas `train_3f.py` (`unique_tokens = 0`) sampled uniformly across all `40,000,000` tokens of `train.bin`, placing **`25.31% / 24.74% / 24.97%`** (`11,874–12,147 / 48,000` draws) of `5A.1` pretraining batches in `[30M..40M]`. It remains strictly disjoint from `val.bin`/`test.bin` and valid as general pretraining data `D_pre`, so there is zero eval leakage — only an inaccurate description.

---

### LOW Severity

#### `LOW-1` — `5A.4` Short-Circuit Speedup (`M3`) Triggers Only on Homogeneous All-Skip Batches
- **Location:** [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1770) (`allow_short_circuit and bool((g_mult < 0.5).all().item())`), [run_gate5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/run_gate5a.py#L906-L927).
- **Finding:** `B=1` skip speedup (`2.22×` GPU / `2.15×` CPU) is unconditionally real, but `B=16` skip speedup (`2.23×` GPU / `2.39×` CPU) only occurs when all 16 queries skip memory simultaneously; mixed `B=16` batches with ≥1 memory-needing query execute Pass-2 for the full batch unless dynamic sub-batch compaction is added.

#### `LOW-2` — `GATE5A_REPORT.md` §7 `H_D4` Sensitivity Bound Minor Rounding Slip
- **Location:** [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md#L179).
- **Finding:** Setting `H_D4` conservatively to `p = 1.0` keeps all 8 remaining pooled-Holm hypotheses significant, with exact `max p_holm_pool = 0.043037` (`H_B2`: `0.003586403 × 12`), slightly above the footnote's printed `≤ 0.042` (update to `≤ 0.0431`).

#### `LOW-3` — `5A.2` `E8` Shared Rotation Matrix `cq_R1` Serialization Note
- **Location:** [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L649-L711), [models_3f.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3f.py#L519).
- **Finding:** `cq_R1` (`128 × 128`, deterministic structured Hadamard) adds `0 B` if generated procedurally at load time or `32.0 KiB` (`0.031 MiB`) FP16 shared across all layers if stored on disk. `E8RelScaleParam5A` enforces exact per-block spherical radius caps via `exact_e8_max_r2(bits)`.

#### `LOW-4` — `5A.4` Quantitative Verification of `Key-Deranged ≈ 19%` Superposition Mechanism
- **Location:** [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md#L151), [models_5a.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase5/models_5a.py#L1509-L1529).
- **CPU Verification (`s42`, 64 ID4 eps, 256 gist queries):** `w_x0_curr` (`‖W‖_F = 21.38`) carries nearly equal norm to `w_x0_prev` (`‖W‖_F = 25.38`). Under entity derangement (relation token preserved), **`96.48%`** of predictions hit a value written for the same relation in that episode: `REL_CITY` (`8` active entities → `15.67%`), `REL_ORG` (`4` active entities → `26.23%`), `REL_ROLE` (`4` active entities → `27.87%`), matching the active-fact uniform chance `0.523/8 + 0.238/4 + 0.238/4 = 18.45%` (vs `18.98%` 3-seed mean). This quantitatively confirms `GATE5A_REPORT.md`'s explanation while flagging that unseen-entity queries hallucinate an episode-plausible same-relation value rather than abstaining.

---

## 4. Required Remediation Checklist (Before Merging `phase5-gate5a`)

1. **Fix `GATE5A_REPORT.md` & `phase5/results.tsv` accounting bugs:**
   - Correct per-stage peak VRAMs (`5A.2 = 1,814 MiB`, `5A.3 = 2,500 MiB`, `5A.4 = 954 MiB`; overall max unchanged at `2,500.0 MiB`).
   - Correct `5A.4` full deployed footprint to **`16.818 MiB`** (`15.345` backbone+Engram + `1.091` W4/FP16 adapter + `0.378` INT8 FWEM + `0.005` Verbatim) and `results.tsv` line 19 params to **`31.591M / 14.814M`**.
   - Fix §7 footnote `H_D4=1.0` sensitivity bound from `≤ 0.042` → `≤ 0.0431` (`0.04304`).
2. **Add explicit disclosures in `GATE5A_REPORT.md` & `PHASE5_NOTES.md`:**
   - Disclose `HIGH-1` (`hit_m2` token-equality read-gate shortcut; zeroing drops `local_acc` to `3.12%`) and `HIGH-2` (`v_res` verbatim residual highway; zeroing drops `verbatim_em_acc` to `0.00%`, plus `REL_CODE/Q_CODE` schema parsing).
   - Note `MEDIUM-3` (`gsq2s` skips `tok_emb`), `MEDIUM-4` (single `pre_lr = 5e-4`, base non-RL LM + synthetic template, and `[30M..40M]` `25%` overlap with `5A.1` training draws), and `LOW-1` (all-skip batch requirement for `B=16` short-circuit).

---

## 5. Independent Dual-Transfer Scorecard

| Mechanism | Target A (`≤500M` Small LLM — "20W Brain" Core v2) | Target B (`bemtevi v3` Edge PT-BR ASR) | Independent Auditor Conditions & Evidence |
|---|---|---|---|
| **`5a_champ_g6` (`2:1 SWA+NoPE` + All-Layer `g6` + Folded `R=1 direct_ag` + `Engram L1–L2` `SparseAdam`)** | **`PROMOTE`** | **`CONDITIONAL` (`g6` Only; DROP Engram & `direct_ag`)** | Independently verified on CPU (`0.00` leak, `1.05e-5` KV, `1.14e-5` weight-fold across all 6 `g_proj` biases, `15.345 MiB` exact). `H_A3` & `H_A5` `SIG_FAM` (`p_holm_fam = 0.02695`) prove super-additive `g6 + direct_ag` synergy on LMs. For `bemtevi v3`, keep `Bidirectional Hankel STU + Conformer` and test `g6` without `direct_ag` (per Gate 4.1A ASR findings) and without discrete-token Engram. |
| **Zero-Byte `rel_fkl` + `E8` Lattice / 2-Stage `GSQ` + ORT `{2,4,8}`-bit `MCKP`** | **`PROMOTE`** | **`PROMOTE` (`{2,4,8}`-bit MCKP + `rel_fkl`; DROP `E8`)** | `6/6` fam-Holm, `5/6` pooled-Holm (`0` stride-1 overlap vs `val+test`, exact ORT `{2,4,8}` compliance across 3/3 seeds). Use `E8 + rel_fkl` (`40.926` 4b / `42.072` 3b / `47.361` 2b) when custom lattice kernels exist; use plain scalar `rel_fkl_w4` (`41.252`) or ORT `{2,4,8}`-bit `MCKP` (`44.011` @`13.50 MiB`) for ONNX Runtime/GGUF. Include `tok_emb` in `gsq2s` for future sub-4-bit scalar runs (`MEDIUM-3`). |
| **`WiSE-FT (λ=0.50)` Weight Interpolation** | **`PROMOTE`** | **`PROMOTE`** | Zero extra compute/bytes; beats Direct FT on disjoint `domain_test` (`3.146` vs `3.387`) while cutting forgetting `5.6×` (`+4.844` vs `+27.019`). Strongest default consolidation anchor on base models. |
| **`Catalyzed Finetuning` (`arXiv:2612.34081`)** | **`CONDITIONAL` (Post-RL Only; Sweep `pre_lr`)** | **`CONDITIONAL` (Post-Specialized ASR Only)** | Clean null vs `WiSE-FT` on a base non-RL LM (`H_C2`/`H_C3` NS), but tested at only one `pre_lr = 5e-4` on a synthetic template (`MEDIUM-4`). Do not pay catalyst compute on base LMs; re-test with a `pre_lr` sweep strictly on post-RL checkpoints. |
| **`CatBranch-Merge` (`W_0 + ΔW + B_cat A_cat → Merged`)** | **`CONDITIONAL`** | **`CONDITIONAL`** | Exact `0.00e+00` merge parity, `0` extra bytes. Cuts `λ=1.0` forgetting `-8.85` PPL vs Direct FT (3/3 seeds, NS `p=0.083`) and gives lowest-forgetting `λ=0.50` point (`+3.32` PPL), but trails `WiSE-FT (λ=0.50)` on target PPL (`3.549` vs `3.146`). |
| **`Freeze-Slow` FT (`Engram + norms/gates` only)** | **`DROP`** | **`DROP`** | Clear failure (`dom_te = 6.268`, `d_val = +22.777`, `H_C1` NS `p=0.417`). Mutating Engram tables + norm/gate scales destroys general retention without sufficient target capacity. |
| **Unified Frozen-Backbone `Forget-Sparse FWEM` (`0.378 MiB` INT8) + `5 KiB` Verbatim (`16.818 MiB` True Total)** | **`CONDITIONAL / PROTOTYPE ONLY` (Do NOT Ship Open-Domain Until `H1`/`HIGH-1`/`HIGH-2` Resolved)** | **`DROP`** | Mechanical invariants are real (`0.00e+00` LM interference, `100%` intra-chunk WY overwrite `H3`, `0%` `Gate=0` bypass `H2`, `87.0%` OOD8 Gist under `W4-all + INT8`). However, `HIGH-1` (`hit_m2` gate oracle), `HIGH-2` (`v_res` verbatim highway + `REL_CODE/Q_CODE` parser), and `H1` (`m_tok_res` highway, `no_res_highway = 2.34%`) restrict current validity strictly to the synthetic `tasks_3h` schema. Phase 6 must remove `hit_m2`, `m_tok_res`, `v_res`, and hardcoded token triggers on natural multi-token prose before promotion to production Core v2. |
