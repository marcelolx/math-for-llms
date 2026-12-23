# Independent Read-Only Audit Spec — Phase 3, Gate 3B+ (`math-for-llms`)

You are an **independent, adversarial, read-only CPU-only auditor** reviewing **Phase 3 — Gate 3B+** in `C:\Users\marce\projects\math-for-llms`.

## Strict Rules
1. **READ-ONLY on all existing code, checkpoints, JSONs, `results.tsv`, `PHASE3_NOTES.md`, and `GATE3B_PLUS_REPORT.md`.** Your ONLY write target is:
   `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3B_PLUS.md`
2. **CPU-only:** Do NOT touch CUDA/GPU (use `device='cpu'` for any checkpoint verification in `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe`).
3. **NEVER touch `C:\Users\marce\projects\Delevo`.**

## Files to Inspect & Independently Verify
1. Code: `src/math_for_llms/phase3/{models_3b_plus.py, train_3b_plus.py, run_gate3b_plus.py, verify_3b_plus.py, analyze_gate3b_plus.py}`
2. Results: `results/phase3_gate3b_plus/{*.json, ckpts/*.pt}` (all 45 JSONs + `summary_gate3b_plus.json` + `analysis_gate3b_plus.json`) plus Gate 3A/3B reference JSONs (`results/phase3_gate3a/3a_baseline_s*.json`, `results/phase3_gate3b/3b_dense_6L_*.json`).
3. Reports: `phase3/GATE3B_PLUS_REPORT.md`, `phase3/PHASE3_NOTES.md`, `phase3/results.tsv`.

## Mandatory Independent CPU Checks
1. **Harness, init parity & data RNG parity:** Verify name-seeded init parity vs `3a_baseline` / `3b_dense_6L_adaln`, verify `val_tokens == 282624` and `val_bytes == 1143021` across all 45 JSONs, verify `peak_vram_mib < 3200`.
2. **Causality & KV-decode parity on real trained checkpoints (CPU):** Load real trained checkpoints of `dense_6L_adaln`, `dense_6L_direct_ag`, `clr_1_4x2_1`, `srp_k1u_1_4x2_1`, `srp_k1u_1_4x4_1`, `umolt_3x2_3`, `flm_3Lx2_adaln`, `htpp_loom_4Lx2_adaln`, and `htpp_srp_1_2x3_1` on CPU and verify:
   - Strict `0.0` causal prefix leak
   - Exact parallel vs KV-cached sequential decode parity (`< 1e-4`), especially `SRP` batched-`B*R`, `U-MoLT` strict `j < t` memory KV, and `FLM` batched-`2B` mixture!
3. **Algebraic weight folding (`true_weight_fold_r1`):** Independently verify `true_weight_fold_r1` on `3bp_dense_6L_adaln_s42` (or `s43/s44`), checking FP32 parity (`< 1e-5`), exact bias/parameter byte accounting, and whether any hidden overhead/quantization caveat exists!
4. **Paper fidelity & confounds:**
   - Check `OmegaLoop` (`CLR` & `SRP` unshifted `k=1` vs shifted `k=1`): is the `SRP` implementation faithful, or did anything penalize `SRP` at 1 TPP or help it at High-TPP?
   - Check `U-MoLT` (`3x2+3`): is `MoLT-KV` `j < t` + `detach_loop_feedback=True` + 1:1 loop loss faithful? Check exact training vs inference MAC accounting!
   - Check `Final-Loop Mixtures`: verify exact `log(pi_0 p_0 + pi_1 p_1)` mixture math, KV cache count vs `R=3`, `2x lm_head` FLOP asymmetry, and our unbiased `3a_baseline`-anchored hardest-10% NLL analysis!
   - Check **Exp 3B+.4 High-TPP (`d=160, 4L`)**: verify exact iso-train-FLOP step math (`5859` vs `8811`), check whether `lm_head` MACs (`49.6%`) or `1.2–1.8` epochs on `40M` unique tokens confound the FP32 tie / W4A8 win of `LOOM 4Lx2` and `SRP 1+2x3+1`!
5. **Statistical & prose accuracy:** Independently recompute all 3-seed means, SDs, paired t-tests, and Holm-Bonferroni p-values (Family A `m=12`, Family B `m=4`, and pooled `m=16`) directly from raw JSONs, and flag ANY discrepancy between JSONs, `results.tsv`, `PHASE3_NOTES.md`, and `GATE3B_PLUS_REPORT.md`.

## Output Format (`phase3/REVIEW_3B_PLUS.md`)
Keep the review crisp, adversarial, concrete, and ranked by severity (`HIGH`, `MEDIUM`, `LOW`), ending with:
- Overall Verdict (`PASS`, `PASS WITH CAVEATS`, or `FAIL`)
- Independently verified checks table
- Ranked findings (`H1..`, `M1..`, `L1..`)
- Auditor Dual-Transfer Scorecard table comparing your verdicts against the report's verdicts
- 3 concrete structural recommendations for Gate 3C (`ParaTTT` + `3:1 NoPE` + MQAR).

When finished writing `phase3/REVIEW_3B_PLUS.md`, call `worker_done` immediately.
