# Phase 3 — Gate 3G Worker Spec (`GSQ-RCO` + Zero-Byte Row-Scale-Only Dynamic-KL PTQ on Micro-LM & `bemtevi v1.0` PT-BR ASR)

You are an autonomous **clean-refresh research & training worker** executing **Phase 3 — Gate 3G ONLY** inside `C:\Users\marce\projects\math-for-llms` (following `MasterZhou1/autoresearch-scaling` clean-refresh discipline).

## CRITICAL Safety, License & Parallel-Execution Rules
1. **READ-ONLY ACCESS TO `C:\Users\marce\projects\bemtevi`:** You may read `bemtevi`'s existing FP32/QAT checkpoints (`C:\Users\marce\projects\bemtevi\phase2\runs_p2\p2_81m_s1_fp32\best_ema.pt`, `p2_81m_s2_qat_k63\best_ema.pt`) and PT-BR manifests/val audio **STRICTLY READ-ONLY** — NEVER modify, overwrite, or write any file inside `C:\Users\marce\projects\bemtevi`! Write ALL Gate 3G code, scratch artifacts, and evaluation JSONs strictly inside `C:\Users\marce\projects\math-for-llms` (`src/math_for_llms/phase3/{quant_3g,train_3g,eval_bemtevi_3g,verify_3g,run_gate3g,analyze_gate3g}.py`, `results/phase3_gate3g/`).
2. **STRICT CLEAN-ROOM LICENSE RULE (NO AGPL CODE):** `lifeiteng/FTQ` is `AGPL-3.0-only`. **NEVER fetch, read, vendor, or copy any code from `lifeiteng/FTQ`!** Implement all math cleanly from scratch from the papers (`Right On Q` `2610.29378`, `CoreQ` `2602.05902`, `GSQ` `2604.18556`, `RCO` `2605.00649`).
3. **NEVER touch `C:\Users\marce\projects\Delevo` or `C:\Users\marce\projects\whistle-ptbr`.**
4. **Parallel-Execution Note:** Gate 3E is running concurrently on the MacBook Pro on branch `gate-3e`. Work cleanly on Windows `main` using Gate 3G-only files, committing `gate3g_prereg.json` before GPU runs and updating `phase3/results.tsv` + `phase3/PHASE3_NOTES.md` (≤60 lines) at the end.

## Start Immediately by Reading ONLY These 4 Files
1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md`
2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
4. `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3H.md`

*(Also read `C:\Users\marce\projects\research-hub\RESEARCH_TRIAGE.md` entries `#23 GSQ-RCO` and `#28 Row-Scale Dynamic-KL PTQ`, plus read-only inspection of `C:\Users\marce\projects\bemtevi\phase2\archive_scripts\model_p2.py` / `export_and_eval_p2.py` to load `bemtevi v1.0`'s folded `k=63` FP32/QAT weights accurately!)*

## Exact Clean-Room Paper Methods to Benchmark
1. **Zero-Byte Row-Scale-Only Dynamic-KL PTQ (`Right On Q` `2610.29378` + `CoreQ` `2602.05902` — 100% ONNX `MatMulNBits` W4A8 Compatible!):**
   - **Step 1 (Freeze Discrete INT Codes):** Take an already-quantized `W4` (or `W3`/`W2`) model (exact group-size `128` signed symmetric INT4/INT3/INT2 codes `q_g` frozen!).
   - **Step 2 (Tune ONLY FP16/FP32 Per-Group Scales `s_g`, `0` extra inference bytes!):** Optimize ONLY the per-group scale parameters `s_g` (`W_deq = q_g * s_g`) for ~100–300 fast FP32 steps using **Candidate-wise Dynamic KL Distillation** against the frozen FP32 teacher logits on a **strictly train-only calibration slice** (ZERO val/test leakage!):
     - Take the union of top-`K` (`K=64`) token indices from teacher `p_T` and student `p_S` plus 1 residual tail bucket (`1 - sum(topK)`).
     - Compute candidate-wise Dynamic KL blending forward KL `KL(p_T || p_S)` and reverse KL `KL(p_S || p_T)` weighted by `p_T / (p_T + p_S)` (or compare cleanly: Plain RTN W4A8 vs `Forward-KL Row-Scale` vs **`Dynamic-KL Row-Scale`**!).
   - **Step 3 (`CoreQ` Mismatch-Corrected Calibration Control):** Compare standard FP-activation MSE calibration vs `CoreQ` dual-activation (FP + partially-quantized preceding layers) closed-form scale/grid calibration!
2. **`GSQ` (Gumbel-Softmax Scalar Quantization, `arXiv:2604.18556`) + `RCO` / KL-Knapsack Exact-MiB Mixed Precision (`arXiv:2605.00649`):**
   - **`GSQ` (100% plain group-wise scalar INT compatible!):** Jointly learn discrete scalar code assignments (via straight-through Gumbel-Softmax with temperature annealing `τ: 1.0 → 0.05` over candidate grid points `{-(2^{b-1}-1), ..., +(2^{b-1}-1)}` or ternary `{-1, 0, +1}`) AND per-group scales `s_g` (`group_size=128`) under layerwise / end-to-end Dynamic-KL loss! Compare at **2-bit, 3-bit, and 4-bit** against our existing **RTN W4A8**, **`RS1-CQ4`**, and **`E8-4bit`** benchmarks!
   - **`RCO` / Exact-Budget KL-Sensitivity Mixed-Precision Allocation (`2.5–3.0 bpw` exact MiB cap!):**
     - Measure per-layer / per-module Dynamic-KL sensitivity at `b ∈ {2, 3, 4, 8}` bits in 1 fast pass.
     - Solve the **exact-MiB Multiple-Choice Knapsack** (and compare against `RCO` tangent-projected budget allocation!) to hit exact byte targets:
       - **Micro-LM (`3c_hybrid_swa_nope_ag`, `12.6M`, `6.19 MiB` W4):** exact **`4.50 MiB` (~3.0 bpw)** and **`3.20 MiB` (~2.1 bpw)** targets vs uniform 3-bit / uniform 2-bit / `RS1-CQ4` / `E8-4bit`!
       - **`bemtevi v1.0` (`81M`, `46.11 MiB` ONNX W4A8):** exact **`46.11 MiB` (W4A8 Zero-Byte Row-Scale Dynamic-KL upgrade!)** AND **`32.0 MiB` (~2.8 bpw mixed-precision `GSQ + KL-Knapsack`)** targets!

## Mandatory Scientific Guardrails
1. **Machine-Enforced Pre-Registration Committed BEFORE Training/Calibration:** Write and git-commit `results/phase3_gate3g/gate3g_prereg.json` listing every primary arm, calibration budget, and hypothesis family BEFORE running GPU experiments; log its SHA-256 hash in `PHASE3_NOTES.md` and `GATE3G_REPORT.md`; compute BOTH family-wise AND pooled exact float64 Holm-Bonferroni p-values!
2. **ZERO Eval Leakage:** Calibration data MUST come strictly from **`train.bin`** (for Micro-LM, never touching `val.bin`!) and strictly from **train manifests** (for `bemtevi v1.0`, never touching `val.jsonl`, FLEURS, or CV17!). Verify `0` overlap programmatically!
3. **Exact Packed Byte Accounting & Hardware Realism:** Report exact bit-packed weight + scale + overhead bytes (`bpw` and `MiB`), verify **integer-code exactness** (codes are true integers in `[-2^{b-1}, 2^{b-1}-1]` with FP16 group-128 scales, zero floating-point cheats!), and test BOTH weight-only AND **true W*A8 (INT8 activations)**!
4. **3-Seed Statistical Rigor on Micro-LM + Paired Bootstrap on `bemtevi v1.0`:**
   - Run Micro-LM compression across ALL 3 saved checkpoints (`s42, s43, s44`) of **`3c_hybrid_swa_nope_ag`** (and verify on `3a_baseline` `s42` if saved — check `results/phase3_gate3c/ckpts/` and `results/phase3_gate3a/ckpts/`!).
   - On `bemtevi v1.0`, evaluate **exact CTC + RNN-T greedy WER/CER** on `val.jsonl` (clean + speaker-sim) AND run **10,000-resample paired cluster bootstrap** on FLEURS/CV17 if audio/manifests are locally present (verify exact reproduction of shipped `bemtevi v1.0` FP32/W4A8 baseline first!).

## Scope of Gate 3G (Execute Autonomously End-to-End, ~2–3.5 Hours on GTX 1650!)

### Experiment 3G.0 — Pre-Flight Verification & Checkpoint Audit
- Verify saved checkpoints exist (`3c_hybrid_swa_nope_ag` s42/s43/s44, `3a_baseline`, and `bemtevi v1.0` `p2_81m_s1_fp32/best_ema.pt` + `p2_81m_s2_qat_k63/best_ema.pt`), confirm exact baseline FP32 & W4A8 numbers match stored JSONs (`diff == 0.0`), verify integer-code bit-packing exactness & zero calib/eval leakage, and git-commit `gate3g_prereg.json`!

### Experiment 3G.1 — Micro-LM Compression Frontier (`3c_hybrid_swa_nope_ag`, 3 Seeds `42, 43, 44`, Full `282,624`-tok `val.bin`)
Compare at **4-bit (`~4.125 bpw`)**, **3-bit (`~3.125 bpw`)**, and **2-bit / mixed (`~2.2–2.5 bpw`)** under BOTH weight-only AND **W*A8**:
1. **Baselines:** Zero-shot RTN `W4A8` (`44.014`), RTN `W3A8`, RTN `W2A8`, `RS1-CQ4` (`43.470`), `E8-4bit` (`43.315`), `RS1-CQ3` / `E8-3bit` / `E8-2bit`.
2. **Zero-Byte Row-Scale-Only Dynamic-KL PTQ (`Right On Q`):** Freeze RTN INT4/INT3/INT2 codes, tune ONLY FP16 group-128 scales on strictly train-only calibration slices (~2–5 min FP32!) — compare **Forward-KL** vs **Dynamic-KL** vs **`CoreQ` mismatch-corrected init**!
3. **`GSQ` (Gumbel-Softmax Scalar Grid + Scale Learning):** Learn discrete INT3 & INT2 scalar grids + group-128 scales (plain ONNX/GGUF compatible!) and compare directly against `E8` lattice & `RS1-CQ` at 3-bit and 2-bit!
4. **Exact-MiB `RCO` / KL-Knapsack Mixed Precision (`3.0 bpw` & `2.25 bpw` exact caps):** Compare uniform 3-bit/2-bit vs per-layer KL-sensitivity Knapsack + `GSQ` + Row-Scale Dynamic-KL at exact matched MiB!

### Experiment 3G.2 — Direct `bemtevi v1.0` PT-BR ASR Compression Test (Read-Only on `C:\Users\marce\projects\bemtevi`)
1. **Zero-Byte `46.11 MiB` Upgrade Test:** Take `bemtevi v1.0`'s folded `k=63` checkpoint (`p2_81m_s1_fp32` AND `p2_81m_s2_qat_k63`), freeze exact ORT-matched W4A8 INT4 codes, and run **Row-Scale-Only Dynamic-KL distillation** (teacher = FP32 `bemtevi` CTC/RNN-T logits on a strictly train-only PT-BR slice!) — check whether it cuts W4A8 quantization loss at **exact `0` extra bytes**!
2. **Exact-MiB `~32 MiB` Mixed-Precision Frontier (`46.11 MiB → ~30–34 MiB`):** Measure per-block KL sensitivity across the 13 Conformer/STU layers + LSTM decoder + Joint, allocate mixed `{2, 3, 4}`-bit per block via exact-MiB Knapsack + `GSQ` + Row-Scale Dynamic-KL, and score exact WER/CER vs `46.11 MiB` W4A8 baseline!

### Independent Read-Only Audit + Deliverables
1. Dispatch a fresh clean-context read-only CPU-only **`antigravity`** auditor (`orca orchestration worker-start --environment local --spec-file ... --worktree current --agent antigravity --keep-open --json`) writing `phase3/REVIEW_3G.md`.
2. **Independently verify every bug/math/control claim the auditor raises in Python / on GPU before finalizing!**
3. Append completed Gate 3G runs to `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`, update `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md` (strictly ≤60 lines!), and write detailed `C:\Users\marce\projects\math-for-llms\phase3\GATE3G_REPORT.md` with Dual-Transfer Scorecard (`Target A ≤500M LLM` | `Target B bemtevi v2 Edge ASR`) and exact deployment/revisit rules.
4. Commit all Gate 3G files cleanly on `main` (never leaving uncommitted files!) and report back via `worker_done`!

## Hard Constraints
- **NEVER touch `C:\Users\marce\projects\Delevo` or `C:\Users\marce\projects\whistle-ptbr`.**
- **STRICTLY READ-ONLY on `C:\Users\marce\projects\bemtevi`** (never modify or write any file there!).
- **NEVER copy AGPL-3.0 code (`lifeiteng/FTQ`).**
- **GTX 1650 (4 GB VRAM, pure FP32):** Strictly `< 3.2 GB` peak reserved VRAM (`torch.cuda.set_per_process_memory_fraction(0.78, device=0)`). Windows PowerShell 5.1 (`;` not `&&`, no heredocs `<<`).
- **Python venv:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (native editable install; `torch 2.14.1+cu126`, CUDA verified).

Placement: this machine (local), the user named it.
