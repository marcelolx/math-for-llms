# Phase 3 — Gate 3A Worker Spec (`Recirculation` + `Latent Feedback` / `LoRM` + `Block AttnRes`)

You are an autonomous **clean-refresh research & training worker** executing **Phase 3 — Gate 3A ONLY** inside `C:\Users\marce\projects\math-for-llms` (following `MasterZhou1/autoresearch-scaling` clean-refresh discipline).

## Start Immediately by Reading ONLY These 3 Files
1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md`
2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`

*(Do NOT dig through unrelated old chat logs. Only inspect `src/math_for_llms/{models.py, optimizers.py, run_suite2_v2.py, lattice_quant.py, prepare_wikitext.py}` and `C:\Users\marce\projects\explorations\whistle-ptbr\RESEARCH_TRIAGE.md` items `#1`, `#10`, `#19` as needed for implementation.)*

## Scope of Gate 3A (Execute Autonomously End-to-End)
1. **Verify Baseline & Build Shared Phase 3 Harness (`src/math_for_llms/phase3/`):**
   - Lock the exact Suite 2 `11_muon_qk_std` Micro-LM baseline (`12.59M` dense SwiGLU, `dim=384, layers=6, heads=6, kv_heads=2, seq_len=256, 8k BPE`, Hybrid Muon `lr=0.025, wd=0.05` + AdamW `lr=3e-3`, `batch=16 × accum=2`, full `282,624`-token `val.bin`).
   - Implement a clean, reusable **Phase 3 evaluation module** reporting: `val_ppl`, `val_bpb` (bits-per-byte), exact `params_m` / `active_params_m`, `tok/s`, peak reserved VRAM (`< 3.2 GB`, enforce `torch.cuda.set_per_process_memory_fraction(0.78, device=0)`!), and zero-shot **`W4A8` (per-128-block INT4 weight + INT8 activation) + `RS1-CQ4` + `E8-4bit` PTQ**!
   - Use deterministic per-parameter name-seeded init parity across all arms and **3 seeds (`42, 43, 44`)**.
   - First reproduce baseline `11_muon_qk_std` (3 seeds, save checkpoints cleanly so 3A.1 can test zero-retraining `Recirculation` directly on the frozen checkpoints!) and verify `val_ppl ≈ 43.52 ± 0.24`.
2. **Experiment 3A.1 — Zero-Retraining `Recirculation` (`arXiv:2608.17981`, HIGH #10):**
   - Hook the 10-line norm-matched Recirculation update (`s -> d`, `alpha in [0.05, 0.25]`) onto the **frozen** baseline checkpoints (ZERO retraining!).
   - Sweep `(s, d, alpha)` on `val.bin` across all 3 seeds; report exact `val_ppl`, `val_bpb`, and decode/prefill overhead.
3. **Experiment 3A.2 — Trained 4-Line `Latent Feedback` (`LoRM`, `arXiv:2611.20404`, HIGH #19):**
   - Implement the exact 4-line `Latent Feedback` (`p=0.15`, `W ~ N(0, 0.02)`, `s[t-1] -> x[t]` with `rms_norm` + `no_grad` feedback pass, 1× decode cost + 1 cached vector, 0 extra KV cache).
   - Compare **both equal-step AND equal-FLOP** (account for feedback forward cost vs extra steps of plain baseline!) across 3 seeds, checking `U/N` unique tokens-per-parameter crossover honestly (remember the paper notes the winning zone is `U/N >= 75–100` unique TPP, and check whether 1,500 steps / 12.29M tokens or multi-epoch regime is needed!).
4. **Experiment 3A.3 — `Block AttnRes` (`arXiv:2603.15031`) vs `nanochat` `x0/resid_lambdas` (`HIGH #1`) vs `Latent Feedback + Block AttnRes` (`LoRM/works/attnres_feedback`):**
   - Test 3 clean arms × 3 seeds at matched steps + matched FLOPs:
     - `3a_x0_resid`: baseline + `nanochat` `resid_lambdas` + `x0_lambdas`
     - `3a_block_attnres`: baseline + Kimi `Block AttnRes` (depth-wise attention over block outputs)
     - `3a_feedback_attnres`: baseline + `Latent Feedback` + `Block AttnRes`
   - Evaluate FP32 `val_ppl` / `val_bpb`, `W4A8` / `RS1-CQ4` / `E8-4bit` PTQ, wall-clock `tok/s`, and peak VRAM.
5. **Independent Read-Only Claude Audit + Logging + Report:**
   - Append ALL completed Gate 3A runs to `C:\Users\marce\projects\math-for-llms\phase3\results.tsv` (never overwrite history).
   - Update `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md` with Gate 3A's factual results and a clear **Dual-Transfer Scorecard**:
     - **Target A (General / Coding / Chat / Multimodal Small LLMs ≤500M):** `PROMOTE` / `CONDITIONAL` / `DROP` + why
     - **Target B (Edge ASR `bemtevi v2`, 80M–120M ONNX W4A8):** `PROMOTE` / `CONDITIONAL` / `DROP` + why
   - Dispatch an independent read-only CPU-only Claude auditor (`orca orchestration worker-start --environment local --spec-file ... --worktree current --agent claude --json`) to audit Gate 3A's math, causality, pairing, FLOP accounting, and results; independently verify any bug/math claim Claude raises in Python before finalizing!
   - When completely finished, report back cleanly via `worker_done` with the concise summary, exact 3-seed numbers, W4A8 PTQ numbers, Claude audit verdict, and Dual-Transfer Scorecard.

## Hard Constraints
- **NEVER touch `C:\Users\marce\projects\Delevo`.**
- **NEVER touch `whistle-ptbr` or `bemtevi` published repos.**
- **GTX 1650 (4 GB VRAM, pure FP32):** Strictly `< 3.2 GB` peak reserved VRAM (`set_per_process_memory_fraction(0.78, device=0)`). Windows PowerShell 5.1 (`;` not `&&`, no heredocs `<<`).
- **Python venv:** `C:\Users\marce\projects\explorations\whistle-ptbr\.venv\Scripts\python.exe` (`$env:PYTHONPATH="C:\Users\marce\projects\math-for-llms\src"`).
