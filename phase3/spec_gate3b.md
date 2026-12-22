# Phase 3 — Gate 3B Worker Spec (`Ouro`/`Huginn` + `LOOM` + `InfiLoop` + `AdaLN-Zero` Looped Depth)

You are an autonomous **clean-refresh research & training worker** executing **Phase 3 — Gate 3B ONLY** inside `C:\Users\marce\projects\math-for-llms` (following `MasterZhou1/autoresearch-scaling` clean-refresh discipline).

## Start Immediately by Reading ONLY These 4 Files
1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md`
2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
4. `C:\Users\marce\projects\math-for-llms\phase3\REVIEW.md`

*(Inspect `src/math_for_llms/phase3/{eval_suite.py, models_3a.py, train_3a.py}` and `C:\Users\marce\projects\explorations\whistle-ptbr\RESEARCH_TRIAGE.md` items `#9`, `#12`, `#13`, `#41` as needed for exact implementation details. Do NOT dig through unrelated old chat logs.)*

## Mandatory Carry-Forward Guardrails from Gate 3A (`REVIEW.md`)
1. **Exact training = deployment recurrence:** For every looped architecture, training forward pass MUST match KV-cached inference decode bit-for-bit (verify max logit diff `< 1e-4` AND zero causal prefix leak with **non-zero** loop/gate weights!).
2. **Both iso-param AND block-FLOP-matched deeper dense controls:**
   - Remember Gate 3A's H2 lesson: always separate **compute efficiency** (vs. a deeper unshared dense model with the same block FLOPs!) from **parameter/disk-byte efficiency** (matching a 2× deeper dense model at **1× disk bytes** — huge for `45 MiB` edge ASR / `≤500M` edge LLMs!).
   - Report exact MACs/token **both WITH and WITHOUT `lm_head`**, plus real measured wall-clock `tok/s` and single-token KV-cached decode latency!
3. **1-Scalar Embedding-Gain Control Arm (Resolves Gate 3A `x0_resid` M2 & protects loop input re-injection!):**
   - Run `3b_emb_gain` (`12.59M`, baseline + 1 learned scalar `g_emb` multiplying `tok_emb` output, init `1.0`, on AdamW) across 3 seeds (`42, 43, 44`) to test whether `3a_x0_resid`'s `-0.127 PPL` gain was simply fixing the tied-embedding scale (`~0.02` RMS).
   - Apply the same scale awareness to `LOOM` / `Huginn` input re-injection so injected `x0` never swamps or vanishes against loop hidden states!
4. **Statistical Rigor:** Pre-register primary comparisons across **3 seeds (`42, 43, 44`)**, apply **Holm-Bonferroni** correction, and evaluate **FP32 `val_ppl` + `val_bpb` + zero-shot `W4A8`, `RS1-CQ4`, `E8-4bit` PTQ** on the full `282,624`-token `val.bin`!

## Scope of Gate 3B (Execute Autonomously End-to-End)
Keep total GTX 1650 runtime clean and focused (~2.5–4 hours total, `< 3.2 GB` peak reserved VRAM):

1. **Experiment 3B.0 — Controls (3 seeds `42, 43, 44`, 1,500 steps = 12.29M tokens):**
   - Reuse locked `3a_baseline` (`6L`, `12.589M`, `43.565 ± 0.092 PPL`, `W4A8=45.203`).
   - **`3b_emb_gain` (`6L`, `12.589M` + 1 param):** 1-scalar learned embedding-gain control (resolves `3a_x0_resid` `CONDITIONAL` status!).
   - **`3b_dense_12L` (`12L`, `~22.03M`, unshared, 1,500 steps):** **2× block-FLOP-matched deeper dense reference** (same block compute as `6L × R=2` or `3L × R=4`!).
   - **`3b_dense_3L` (`3L`, `~7.87M`, unshared, 1,500 steps):** Same-param unlooped baseline for `3L × R` looped core comparisons!
   - *(Also record `3b_dense_12L_iso_flop` at matched total MACs to `6L` if useful, or compare `3L×2` directly against `6L×1` at exact matched block FLOPs AND exact matched `1,500` steps — `3L×2` vs `6L×1` is a crystal-clear, 100% confound-free iso-block-FLOP test!)*

2. **Experiment 3B.1 — Iso-Block-FLOP Parameter-Efficiency Ladder (`3L` Shared Core × `R=2` & `R=4` vs `6L` & `12L` Dense):**
   - Architecture (`Ouro`/`Huginn` + `LOOM` `arXiv:2610.01153`): Prelude (or embedding + learned gain) → shared `3L` core looped `R` times with **LOOM variance scaling** + **scale-matched input re-injection** + **Looping Residual** + optional **`AdaLN-Zero` loop-step conditioning (`#41`)** (compare with vs without `AdaLN-Zero`!).
   - Test across 3 seeds (`42, 43, 44`), 1,500 steps:
     - **`3b_loom_3Lx2`** (`~7.9M` params, `6` effective layers — exact iso-block-FLOP vs `3a_baseline` `6L`, `12.59M` -> **37% fewer params / ~48% fewer non-emb weights**!)
     - **`3b_loom_3Lx4`** (`~7.9M` params, `12` effective layers — exact iso-block-FLOP vs `3b_dense_12L` `~22.0M` -> **64% fewer total params / 75% fewer non-emb weights**!)
     - **`3b_loom_6Lx2`** (`~12.6M` params, `12` effective layers — exact iso-param vs `3a_baseline` `6L`, exact iso-block-FLOP vs `3b_dense_12L`!)
   - Track per-loop hidden-state RMS norms & per-loop logit/PPL progression (`r = 1, 2, ..., R`) to verify stability beyond `R=2`!

3. **Experiment 3B.2 — `InfiLoop` Loop-Native Attention Residuals (`arXiv:2610.11570`, HIGH #12):**
   - Replace `LOOM`'s standard additive/fixed residual across loops with **`InfiLoop`'s constant-memory streaming loop-native attention residual** (content-based gating + learned temporal decay deciding what past loop states to retain vs overwrite).
   - Test on **`3b_infiloop_3Lx4`** (and **`3b_infiloop_3Lx6`** or **`3b_infiloop_6Lx2`** on 3 seeds) — checking:
     1. Does `InfiLoop` beat `LOOM` at `R=4` (and avoid "latent overthinking" when extending to `R=6` or test-time `R_eval > R_train`)?
     2. Does `InfiLoop` survive **W4A8 / RS1-CQ4 / E8-4bit PTQ** cleanly without loop-amplified quantization error?
     3. What is the exact **edge trade-off** (disk bytes vs PPL vs CPU/GPU decode latency)?

4. **Independent Read-Only Claude Audit + Logging + Report:**
   - Append ALL completed Gate 3B runs to `C:\Users\marce\projects\math-for-llms\phase3\results.tsv` (never overwrite history).
   - Update `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md` with Gate 3B's concise factual results and **Dual-Transfer Scorecard** for:
     - `emb_gain` (and final verdict on `3a_x0_resid`!)
     - `LOOM` (`Ouro`/`Huginn` + variance scaling + input re-injection + `AdaLN-Zero`)
     - `InfiLoop` (loop-native content-gated + decay residuals)
     explicitly grading **Target A (General/Code/Chat/Multimodal Small LLM ≤500M)** AND **Target B (Edge ASR `bemtevi v2` 80M–120M ONNX W4A8)**!
   - Dispatch an independent read-only CPU-only Claude auditor (`orca orchestration worker-start --environment local --spec-file ... --worktree current --agent claude --keep-open --json`) writing `phase3/REVIEW_3B.md` (keep `REVIEW.md` from 3A or save as `REVIEW_3B.md`!); independently verify every bug/math claim Claude raises in Python before finalizing!
   - Report back cleanly via `worker_done` with exact 3-seed FP32/W4A8/RS1/E8 numbers, Holm-adjusted p-values, Claude audit verdict, and Dual-Transfer Scorecard.

## Hard Constraints
- **NEVER touch `C:\Users\marce\projects\Delevo`.**
- **NEVER touch `whistle-ptbr` or `bemtevi` published repos.**
- **GTX 1650 (4 GB VRAM, pure FP32):** Strictly `< 3.2 GB` peak reserved VRAM (`set_per_process_memory_fraction(0.78, device=0)`). Use gradient checkpointing ONLY if needed on `12L`/`3Lx6` (log clearly if used!). Windows PowerShell 5.1 (`;` not `&&`, no heredocs `<<`).
- **Python venv:** `C:\Users\marce\projects\explorations\whistle-ptbr\.venv\Scripts\python.exe` (`$env:PYTHONPATH="C:\Users\marce\projects\math-for-llms\src"`).
