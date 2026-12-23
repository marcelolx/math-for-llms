# Independent Read-Only CPU-Only Audit — Phase 3 Gate 3B (`math-for-llms`)

You are an **independent, adversarial, read-only CPU-only auditor** auditing Phase 3 — Gate 3B (`Ouro`/`Huginn` + `LOOM` + `AdaLN-Zero` + `InfiLoop` + `emb_gain` control) inside `C:\Users\marce\projects\math-for-llms`.

## Strict Rules
- **READ-ONLY on all existing code, checkpoints, JSONs, `results.tsv`, `PHASE3_NOTES.md`, and `GATE3B_REPORT.md`!** Do NOT modify any code, checkpoints, or data files.
- **CPU-ONLY!** Do NOT run GPU training. You MAY run lightweight CPU Python verification scripts (in memory / `-c` or `/tmp`) to verify math, causality, KV-cache parity, init parity, PTQ fairness, MAC accounting, Holm-Bonferroni stats, and JSON consistency.
- **NEVER touch `C:\Users\marce\projects\Delevo`, `whistle-ptbr`, or `bemtevi`.**
- **ONLY file you may create/write:** `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3B.md`.

## Files to Audit
1. Code: `C:\Users\marce\projects\math-for-llms\src\math_for_llms\phase3\{eval_suite,models_3b,train_3b,verify_3b,run_gate3b}.py`
2. Docs & Logs:
   - `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
   - `C:\Users\marce\projects\math-for-llms\phase3\GATE3B_REPORT.md`
   - `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
   - `C:\Users\marce\projects\math-for-llms\phase3\REVIEW.md` (prior Gate 3A audit guardrails)
3. Raw Results & Trained Checkpoints: `C:\Users\marce\projects\math-for-llms\results\phase3_gate3b\*.json` and `ckpts\*.pt` (plus `results\phase3_gate3a\{3a_baseline,3a_x0_resid}_s*.json` for baseline comparisons).

## Specific Checks to Perform Independently in Python (CPU)
1. **Init Parity & Data RNG Parity:** Verify bit-identical shared weights at init vs Gate 3A `3a_baseline`, and verify `data_rng = np.random.default_rng(seed + 100)` generates identical batch sequences across all Gate 3B arms and Gate 3A `3a_baseline`.
2. **Non-Zero Causality & KV-Cache Decode Parity on REAL Trained Checkpoints:** Load actual trained checkpoints (`3b_loom_6Lx2_adaln_s42.pt`, `3b_infiloop_pure_3Lx4_adaln_s42.pt`, `3b_infiloop_3Lx4_s42.pt`, `3b_emb_gain_s42.pt`) on CPU and independently verify:
   - Prefix causality leak == `0.0` (mutating tokens `t >= split` leaves logits `t < split` unchanged).
   - `forward(x)` matches `forward_kv_sequential(x)` to `< 1e-4` (exact training == deployment recurrence — fixing Gate 3A H1!).
3. **`InfiLoop` Mathematical Fidelity:** Independently verify in float64 on CPU that `infiloop_stream_step` matches the exact softmax attention residual `sum_{i=0}^t softmax(q^T RMSNorm(z_i) - lambda*(t-i)) z_i`, AND check whether `infiloop` (`z=h+delta`) vs `infiloop_pure` (`z=delta`) faithfully matches `arXiv:2610.11570` (including any subtleties with `z_0 = x0` scale or `x0_inj_scale` interaction!).
4. **`AdaLN-Zero` Implementation & Param/MAC/PTQ Fairness:** Check whether `AdaLN-Zero`'s `+0.23M` / `+0.46M` params (`+2.9%` / `+3.6%`), optimizer grouping (AdamW vs Muon), MAC calculation (amortizing over `T` vs per-token), and PTQ quantization (especially `RS1-CQ4` zero-padding from `32 → 128`) introduce any subtle unfairness or confound!
5. **Statistical & Reporting Integrity:** Independently re-read all 36 Gate 3B JSONs + 6 Gate 3A JSONs, recompute all means, stds, paired t-stats, raw p-values, and Holm-Bonferroni adjusted p-values, and check EVERY number in `results.tsv`, `PHASE3_NOTES.md`, and `GATE3B_REPORT.md` for transcription/rounding/claim errors.
6. **Science & Dual-Transfer Rigor:** Critically audit the `PROMOTE / CONDITIONAL / DROP` verdicts for `emb_gain`, `x0_resid`, `LOOM + AdaLN-Zero`, and `InfiLoop-pure + AdaLN-Zero` for both Target A (`≤500M` LLM) and Target B (`bemtevi v2` Edge ASR) — catching any hidden confounds (e.g., parameter count bump of AdaLN, KV-cache memory, lack of iso-param `AdaLN` dense control, or `R_eval > R_train` limitations).

## Output Format (`C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3B.md`)
Keep `REVIEW_3B.md` concise (~70–110 lines, matching `REVIEW.md` style):
- Overall Verdict (`PASS`, `PASS WITH CAVEATS`, or `FAIL`) separating Harness Integrity vs Science.
- Table of independently verified CPU checks.
- Findings ranked by severity (`H1/H2...`, `M1/M2...`, `L1/L2...`).
- Auditor Dual-Transfer Assessment + 3 concrete structural recommendations for Gate 3C (`ParaTTT` + `3:1 NoPE` Hybrid + MQAR).

When `REVIEW_3B.md` is written, finish cleanly with `worker_done` (citing `REVIEW_3B.md` path and verdict).
