# Independent Adversarial Read-Only CPU-Only Audit — Phase 3, Gate 3G (`GSQ-RCO` + Zero-Byte Row-Scale-Only Dynamic-KL PTQ)

You are an independent, adversarial, **strictly read-only, CPU-only** auditor reviewing Phase 3 — Gate 3G in `C:\Users\marce\projects\math-for-llms`.

## Hard Audit Constraints
1. **CPU-ONLY:** Always set `$env:CUDA_VISIBLE_DEVICES="-1"` and `map_location="cpu"` in any Python verification script you run (never touch the GPU).
2. **READ-ONLY EXCEPT YOUR REVIEW FILE:** Do NOT modify any code, JSON, checkpoint, or `bemtevi` file. Write ONLY `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3G.md`.
3. **NEVER touch `C:\Users\marce\projects\Delevo` or `C:\Users\marce\projects\whistle-ptbr`.** Strictly read-only on `C:\Users\marce\projects\bemtevi`.
4. **Python venv:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe`.

## Files to Audit
- Code: `src/math_for_llms/phase3/{quant_3g,train_3g,eval_bemtevi_3g,verify_3g,run_gate3g,analyze_gate3g,exp_3g1b_mechanistic}.py`
- Pre-reg & provenance: `results/phase3_gate3g/gate3g_prereg.json` (verify SHA-256 & git commit timestamp vs run JSONs + `git diff 151c8c9`)
- Raw JSONs: `results/phase3_gate3g/{exp_3g0_preflight,3g1_3c_hybrid_swa_nope_ag_s42,3g1_3c_hybrid_swa_nope_ag_s43,3g1_3c_hybrid_swa_nope_ag_s44,3g1_3a_baseline_s42,3g2_bemtevi_asr,analysis_gate3g,exp_3g1b_exploratory_mechanistic}.json`
- Deliverables: `phase3/GATE3G_REPORT.md`, `phase3/PHASE3_NOTES.md`, `phase3/results.tsv`

## Mandatory Adversarial Checks (Independently Run in Python on CPU)
1. **Pre-registration provenance & git audit:** Verify `gate3g_prereg.json` SHA-256 matches `analysis_gate3g.json`, `GATE3G_REPORT.md`, `PHASE3_NOTES.md`, and git commit `151c8c9`; inspect `git diff 151c8c9` to flag every code change made after pre-reg commit (e.g. `run_gate3g.py` memory/LR changes, `eval_bemtevi_3g.py` multiplicative scale fix, `exp_3g1b_mechanistic.py` exploratory script). Verify `C:\Users\marce\projects\bemtevi` has `0` modified/untracked files!
2. **Zero AGPL / Clean-Room check:** Confirm no code or imports from `lifeiteng/FTQ` exist anywhere in Gate 3G.
3. **Zero Eval Leakage check:** Independently verify on CPU that `sample_train_calib_sequences` (both `3G.1` seed `202607` and `3G.1b` seed `202699`) has `0` 32-gram overlap with `val.bin`, and `load_train_calib_rows_bemtevi` has `0` audio path and `0` normalized-text overlap with `val.jsonl`, `fleurs_test.jsonl`, `cv_test.jsonl`.
4. **Integer-code exactness & packed byte accounting:** Independently verify on CPU:
   - `quantize_int_sym_group`, `RowScaleQuantParam`, `RelRowScaleQuantParam`, `GSQQuantParam` produce exact `int8` codes in `[-2^(b-1), 2^(b-1)-1]` and exact `float16` scales with zero floating-point cheats.
   - Check the ORT `MatMulNBits` 4-bit bit-exact round-trip claim (including edge cases like near-zero groups or scale clipping!).
   - Recompute packed `MiB` / `bpw` formulas for both Micro-LM (`6.227 / 4.727 / 4.500 / 3.499 / 3.226 MiB`) and `bemtevi` (`42.405 / 32.936 / 31.999 MiB`) from raw tensor shapes! Check if `tok_emb` / `ctc_head` / `unquant_bytes` accounting has any discrepancies or edge cases.
5. **Exact `float64` statistical reproduction:** Independently recompute ALL 12 confirmatory paired `t`-tests, family-wise Holm (`m=4,5,3`), and pooled Holm (`m=12`) from the 3 raw `3g1_*_s*.json` files, PLUS all exploratory `3G.1b` paired `t`-tests and `bemtevi` bootstrap summaries; report exact max numerical discrepancy vs `analysis_gate3g.json` and `GATE3G_REPORT.md`!
6. **Math & Methodology Audit (Hunt for Bugs, Confounds & Overclaims!):**
   - Audit `candidate_kl_loss` Bregman forward/reverse/dynamic KL math (including tail bucket handling, gradient at `p_S = p_T`, and why `rel_dkl_w4 == rel_fkl_w4`).
   - Audit `coreq_calibrate_scales_closed_form` (`H_qq`, `H_qf`, `max_scale_ratio`, silence-frame hypothesis on `bemtevi`).
   - Audit `solve_mckp_exact` vs `solve_rco_simplex` (is `RCO` losing because of an implementation weakness in `solve_rco_simplex` — e.g. lr/steps/rounding — or is it a genuine solver gap? Verify directly in Python on CPU!).
   - Audit `3G.1b` exploratory claims (e.g., `lw_gsq_plus_rs_w3` / `w2` vs `E8-3bit` / `E8-2bit` — is `E8` uncalibrated zero-shot while `lw_gsq_plus_rs` used `409k` calibration tokens? Flag any apples-to-oranges comparison clearly!).
   - Audit `bemtevi` `3G.2` (`eval_bemtevi_3g.py`: check `apply_quant_weights_to_bemtevi` A8 hook on LSTM vs `QATLinear`, check why `s2_rtn_w4a8` got `16.28%` vs `MODEL_CARD.md` `15.96%`, check `mix32_gsq_dkl` runtime feasibility!).

## Required Output Format for `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3G.md`
Follow the exact structure of `phase3/REVIEW_3H.md`:
1. Executive Summary & Overall Verdict (`PASS`, `PASS WITH CAVEATS`, or `FAIL`)
2. Independently Verified Checks Table (CPU-Only)
3. Ranked Findings (`HIGH`, `MEDIUM`, `LOW`) with exact file/line links and CPU verification numbers
4. Independent Auditor Dual-Transfer Scorecard (`Report` vs `Auditor` for Target A & Target B)
5. Concrete Recommendations for Gate 3F / Phase 4-5 Deployment.

When finished writing `phase3/REVIEW_3G.md`, send `worker_done` back to your coordinator with a crisp 3-sentence summary.
