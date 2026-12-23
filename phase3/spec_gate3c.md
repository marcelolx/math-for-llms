# Phase 3 — Gate 3C Worker Spec (`ParaTTT` FP32 + `3:1 Local-RoPE / Global-NoPE` + `TTT-On − TTT-Off` + MQAR Long-Context)

You are an autonomous **clean-refresh research & training worker** executing **Phase 3 — Gate 3C ONLY** inside `C:\Users\marce\projects\math-for-llms` (following `MasterZhou1/autoresearch-scaling` clean-refresh discipline).

## Start Immediately by Reading ONLY These 4 Files
1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md`
2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
4. `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3B_PLUS.md`

*(Inspect `src/math_for_llms/phase3/{eval_suite.py, models_3a.py, train_3a.py}` and `C:\Users\marce\projects\research-hub\RESEARCH_TRIAGE.md` entries `#15 ParaTTT (2610.38255)`, `Testo-3B`, `Muse-Glimmer`, and `arXiv:2612.20740` as needed for exact paper formulas. Do NOT dig through unrelated old chat logs.)*

## Mandatory Carry-Forward Guardrails from Gates 3A–3B+
1. **Machine-enforced pre-registration BEFORE training:** Write and save `results/phase3_gate3c/gate3c_prereg.json` listing every primary arm, control, and hypothesis family BEFORE running any GPU training, log its SHA-256 hash in `PHASE3_NOTES.md` and `GATE3C_REPORT.md`, and compute BOTH family-wise AND pooled exact float64 Holm-Bonferroni p-values! Label any later exploratory fix explicitly as post-hoc.
2. **Exact causality & state/KV decode parity at full `T=256`:**
   - Every architecture (including `ParaTTT (N=2)` Picard chunked refinement and `3:1` hybrids!) MUST be verified for **`0.00` causal prefix leak at `T=256`** with non-zero weights, AND verified **parallel/chunked forward vs exact sequential step-by-step streaming state/KV decode** (`max logit diff` logged honestly; note if `N=2` Picard chunking introduces small bounded approximation error vs exact sequential TTT-MLP recurrence, measure and report BOTH exact chunked-decode parity AND exact sequential-TTT vs `N=2` Picard error!).
3. **Mandatory `TTT-On − TTT-Off` guardrail (`arXiv:2612.20740`):**
   - Implement `ParaTTT` strictly as a **dedicated fast-weight token-mixer module** (NEVER retrofit onto pretrained FFN `down_proj`!).
   - On EVERY trained `ParaTTT` and `3:1 ParaTTT + NoPE` checkpoint, evaluate the **exact same weights twice** — with fast-weight TTT updates **ENABLED (`TTT-On`)** vs **FROZEN at initial `W_0` (`TTT-Off`)** — on BOTH `val.bin` (`val_ppl` / `val_bpb`) AND MQAR (`256 / 512 / 1024`), proving empirically whether the fast-weight memory actually contributes vs riding on static projections / global attention!
4. **Honest compute, memory & decode accounting:**
   - Report exact **param count**, **active MACs/token (with & without `lm_head`)**, **total training GMACs**, **state + KV cache bytes per token & total state size at `T=256 / 1024 / 4096`**, **measured `tok/s`**, **peak reserved VRAM (`< 3.2 GB`)**, **decode throughput at BOTH `B=1` AND `B=32`** (GPU & CPU `ms/tok` and `tok/s`), and **zero-shot `W4A8` + `RS1-CQ4` + `E8-4bit` PTQ** across **3 seeds (`42, 43, 44`)**!
   - Include a **`3:1 Local-RoPE + Global-NoPE` Gated Attention** control (`Muse-Glimmer` / `Testo-3B` layout) AND verify whether Gate `3B+`'s promoted `R=1` Folded Affine+Gate (`direct_ag`) composes cleanly if tested.

## Scope of Gate 3C (Execute Autonomously End-to-End)
Keep GTX 1650 runtime clean and focused (~3.5–5.5 hours total, strictly `< 3.2 GB` peak reserved VRAM):

### Experiment 3C.0 — FP32 `ParaTTT (N=2)` Verification & GTX 1650 Speed/VRAM Benchmark
- Implement clean pure-PyTorch FP32 **`ParaTTT (N=2)`** (2-layer MLP fast-weight memory with Picard `N=2` parallel chunk refinement, Q/K/V RMSNorm, learned per-token learning rate `η_t` and forget/decay gate if in paper, chunk size `C=16` or `32` chosen for best GTX 1650 FP32 speed & `<3.2 GB` VRAM!).
- Verify BEFORE any full training run:
  1. `0.00` causal prefix leak at `T=256` with non-zero fast weights and non-zero `η`.
  2. Exact chunked-streaming state decode parity (`< 1e-4`), plus measure `N=2` Picard approximation gap vs exact `N=∞` sequential TTT-MLP recurrence (`< 2%` target!).
  3. Benchmark GTX 1650 FP32 `tok/s` and peak VRAM (`< 3.2 GB`), calibrating chunk size `C` and fast-weight hidden width so training runs cleanly at a reasonable budget (e.g., `~15–30 min` per `1,500`-step run, matching our `12.59M` parameter budget!).

### Experiment 3C.1 — WikiText-103 Language Modeling Bake-Off (3 Seeds `42, 43, 44`, `1,500` Steps = `12.29M` Tokens, Full `282,624`-tok `val.bin`)
Parameter-matched (`~12.6M`, `6L`, `d=384`, `heads=6`, `kv_heads=2`, `HybridMuon` + `QK-Norm`, name-seeded init parity on shared tensors):
1. **Locked Reference:** `3a_baseline` (`6L` Full RoPE Attention, `43.565 ± 0.092 PPL`, `W4A8 = 45.203`).
2. **`3c_hybrid_swa_nope` (`Muse-Glimmer` / `Testo-3B` Control):** `4` Local-SWA-RoPE layers (`window=64`) + `2` Global-NoPE Gated Attention layers (exact `2:1` / `3:1`-style layout on 6L, e.g. layers `[0,1,2,4]` SWA-RoPE + layers `[3,5]` Global-NoPE Gated Attention, or `[0,1,3,4]` SWA-RoPE + `[2,5]` Global-NoPE — pick the cleanest symmetric 6L split and document clearly!). Zero extra params, ~3× smaller KV cache at long contexts!
3. **`3c_parattt_pure` (`6L` Pure `ParaTTT N=2`):** All 6 token-mixers are dedicated FP32 `ParaTTT (N=2)` fast-weight MLP layers + Q/K/V RMSNorm (`O(1)` fixed state memory, zero KV cache!).
4. **`3c_hybrid_parattt_nope` (`ParaTTT` + `Global-NoPE Gated Attn` Hybrid):** `4` `ParaTTT (N=2)` layers + `2` Global-NoPE Gated Attention layers (exact same layer positions as `3c_hybrid_swa_nope`, isolating `ParaTTT` fast weights vs `SWA` local window!).
5. *(Optional quick 1-arm check if runtime allows — or 3-seed if fast:)* **`3c_hybrid_parattt_nope_swa`** (adding lightweight local SWA + Q/K/V RMSNorm per `ParaTTT` author bonus ablation!) AND/OR **`3c_iso_train_flop_base`** if any `ParaTTT` arm has notably higher training FLOPs than `3a_baseline`!
6. **Mandatory `TTT-On − TTT-Off` ablation** on every `3c_parattt_pure` and `3c_hybrid_parattt_nope` checkpoint (`val_ppl`, `val_bpb`), plus **zero-shot `W4A8` / `RS1-CQ4` / `E8-4bit` PTQ** (checking explicitly whether W4A8 quantization of static `Q/K/V/O/W_0` breaks fast-weight updates!).

### Experiment 3C.2 — Synthetic Long-Range Associative Recall (MQAR) & Length Extrapolation (`T = 256 → 512 → 1024`)
Standard WikiText-103 (`T=256`) cannot separate short-window mixers from true long-context memory! Build a clean, deterministic, leak-free **Multi-Query Associative Recall (MQAR) + Needle-in-Haystack** benchmark (`src/math_for_llms/phase3/mqar_bench.py`) trained at `T=256` (`8–16` key-value pairs scattered across random distractor tokens, queried near the end) and evaluated at:
- **In-distribution `T=256`** (`16` KV pairs)
- **Length extrapolation `T=512` & `T=1024`** (testing whether `NoPE` + `ParaTTT` extrapolate past training context where standard `RoPE` collapses!)
Run all 4 architectures across **3 seeds (`42, 43, 44`)** (compact fast training, e.g., `d=192` or `d=256`, `6L`, `~1,000–1,500` steps -> ~2–4 min/run on GTX 1650!):
1. Full RoPE Attention
2. `2:1` / `3:1` Local-SWA-RoPE + Global-NoPE Gated Attention (`Muse-Glimmer` control)
3. Pure `ParaTTT (N=2)` (+ mandatory **`TTT-On − TTT-Off`** accuracy delta!)
4. `ParaTTT (N=2)` + Global-NoPE Gated Attention (+ mandatory **`TTT-On − TTT-Off`** accuracy delta!)

Also benchmark **real memory & decode latency scaling across `T = 256, 1024, 4096`** (`B=1` and `B=32`) to locate the exact context-length crossover on GTX 1650 and CPU!

### Independent Read-Only Claude Audit + Deliverables
1. Append ALL completed Gate 3C runs to `C:\Users\marce\projects\math-for-llms\phase3\results.tsv` (never overwrite history).
2. Update `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md` (strictly ≤60 lines!) with `gate3c_prereg.json` SHA-256, concise Gate 3C findings, and the **Dual-Transfer Scorecard** for **Target A (`≤500M` General/Code/Chat/Multimodal LLM)** AND **Target B (`bemtevi v2` Edge ASR)** covering:
   - `3:1 / 2:1 Local-SWA-RoPE + Global-NoPE Gated Attention` (`Muse-Glimmer` / `Testo-3B`)
   - Pure `ParaTTT (N=2)`
   - `ParaTTT + Global-NoPE Gated Attention` Hybrid
3. Write a detailed, human-readable **`C:\Users\marce\projects\math-for-llms\phase3\GATE3C_REPORT.md`** covering all WikiText-103, MQAR (`256/512/1024`), `TTT-On − TTT-Off`, W4A8/RS1/E8 PTQ, latency/memory crossover results, mechanistic analysis, and exact revisit conditions.
4. Dispatch an independent read-only CPU-only Claude auditor (`orca orchestration worker-start --environment local --spec-file ... --worktree current --agent claude --keep-open --json`) writing `phase3/REVIEW_3C.md`. **Independently verify every bug/math/control claim Claude raises in Python (and on GPU if warranted) before finalizing!** Do NOT defer research direction blindly to Claude — test empirically.
5. Report back cleanly via `worker_done` with exact 3-seed numbers, Holm-adjusted p-values, `TTT-On − TTT-Off` deltas, MQAR extrapolation results, Claude audit verdict, and Dual-Transfer Scorecard.

## Hard Constraints
- **NEVER touch `C:\Users\marce\projects\Delevo`.**
- **NEVER touch `whistle-ptbr` or `bemtevi` published repos.**
- **GTX 1650 (4 GB VRAM, pure FP32):** Strictly `< 3.2 GB` peak reserved VRAM (`torch.cuda.set_per_process_memory_fraction(0.78, device=0)`). Windows PowerShell 5.1 (`;` not `&&`, no heredocs `<<`).
- **Python venv:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (native editable install; `torch 2.14.1+cu126`, CUDA verified).

Placement: this machine (local), the user named it.
