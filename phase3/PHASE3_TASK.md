# Phase 3 Task Spec — `math-for-llms` Small-LLM Breakthrough Ladder (Gates 3A–3F)

> **Clean-Refresh Operational Discipline (`MasterZhou1/autoresearch-scaling`):**
> Run **ONE gate per fresh clean session** (`3A`, `3B`, `3C`, `3D`, `3E`, `3F`). Each fresh session starts by reading ONLY:
> 1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md` (this file)
> 2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
> 3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
> 4. `C:\Users\marce\projects\math-for-llms\phase3\REVIEW.md` (if present from prior gate's independent Claude audit)
>
> **Do NOT `/compact` a stalled session** — log factual state to `PHASE3_NOTES.md` and `results.tsv`, request a read-only Claude audit, and start the next gate in a brand-new clean session!

---

## 1. Mission & Dual-Transfer Goal

Discover and rigorously validate genuine small-model architectural breakthroughs on a local **4 GB NVIDIA GTX 1650** (pure FP32) inside `C:\Users\marce\projects\math-for-llms` that transfer to **BOTH**:
1. **Target A — General / Coding / Chat / Multimodal Small LLMs (`≤500M` parameters, on-device):**
   - Language modeling efficiency (`val_bpb` bits-per-byte & `val_ppl` on immutable `val.bin`)
   - Long-range associative recall / context retrieval (chat, coding, tool-use)
   - OOD multi-step reasoning & symbolic logic (math, coding, planning)
   - Multimodal patch/latent readiness (compatibility with vision/audio encoders)
   - Edge deployment: W4A8 / RS1-CQ4 quantization stability, KV/state memory, decode latency
2. **Target B — Edge ASR (`bemtevi v2`, `80M–120M` ONNX W4A8, 6k–20k h cloud run in Phase 4):**
   - Bidirectional or sliding-window acoustic encoder compatibility
   - Causal RNN-T / speech-to-speech decoder compatibility
   - Strict on-device size (`~45–60 MiB`) & CPU RTF preservation

**Every gate MUST end with:**
1. A **Dual-Transfer Scorecard** in `PHASE3_NOTES.md` (kept concise, ≤60 lines total for clean-refresh handoffs) explicitly grading each tested mechanism for **Target A (General/Code/Chat/Multimodal LLM ≤500M)** AND **Target B (Edge ASR `bemtevi v2`)**: `PROMOTE`, `CONDITIONAL`, or `DROP`, backed by 3-seed paired stats.
2. A dedicated detailed **Gate Report** (`phase3/GATE<ID>_REPORT.md`, e.g., `GATE3A_REPORT.md`, `GATE3B_REPORT.md`) capturing the full human-readable analysis that doesn't fit in the ≤60-line notes: what we observed across all arms/controls, *why* each mechanism succeeded or failed (mechanics, scale/compute/quantization interactions), **exact conditions under which dropped ideas could be revisited later** (e.g., larger scale, different TPP, different hardware/serving regime), and concrete architectural takeaways for both `≤500M` Small LLMs and `bemtevi v2`.

---

## 2. Hard Rules & Environment Guardrails

1. **NEVER touch `C:\Users\marce\projects\Delevo`.**
2. **NEVER overwrite published `whistle-ptbr` (`v7.0`/`v10.0`) or `bemtevi` (`v1.0`) artifacts or push externally without explicit user approval.**
3. **Hardware & VRAM:** Windows 11, PowerShell 5.1 (`;` not `&&`, no heredocs `<<`), NVIDIA GTX 1650 (4 GB VRAM, pure FP32 faster than FP16 AMP). Always enforce `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` (`< 3.2 GB` reserved VRAM) to prevent silent Windows WDDM shared-RAM spill!
4. **Python Venv:** `C:\Users\marce\projects\explorations\whistle-ptbr\.venv\Scripts\python.exe` with `$env:PYTHONPATH="C:\Users\marce\projects\math-for-llms\src"` (contains `torch 2.14+cu126`, `numpy`, `scipy`, `onnxruntime`, `sentencepiece`).
5. **Immutable Eval & Fair Pairing:**
   - Locked LM baseline: Suite 2 `11_muon_qk_std` (`12.59M` SwiGLU, `dim=384, layers=6, heads=6, kv_heads=2, seq_len=256, 8k BPE`, Hybrid Muon `lr=0.025, wd=0.05` + AdamW `lr=3e-3`, `1,500 steps = 12.29M tokens`, evaluated on the **full `282,624`-token `val.bin`** -> `43.52 ± 0.24 PPL`).
   - Report **both `val_bpb` (bits-per-byte) and `val_ppl`**, **exact param count**, **active FLOPs/wall-clock**, **peak reserved VRAM (MiB)**, and **zero-shot `W4A8` + `RS1-CQ4` + `E8-4bit` PTQ** on every winning arm across **3 seeds (`42, 43, 44`)** with per-parameter name-seeded init parity!
   - **Never copy GPL code** (specifically `Mondego/strat` in Gate 3E is GPL-3.0 — implement the orthogonal `Data`/`Type` math cleanly from scratch from the paper!).
6. **Independent Read-Only Claude Audit Protocol (User Guardrail):**
   - At the end of each gate, launch a read-only CPU-only Claude audit via `orca orchestration worker-start --environment local --spec-file ... --worktree current --agent claude --json`.
   - **Treat Claude as a sharp adversarial bug-finder, NEVER an unquestioned authority on research direction:** independently verify every math/bug claim in Python, and evaluate strategic proposals critically against first principles and empirical GPU tests.
7. **History Logging:** Append every completed run to `phase3/results.tsv` (never overwrite history).

---

## 3. Gate-by-Gate Plan (1 Fresh Session Per Gate)

### Gate 3A — Feedback & Depth Residuals (`HIGH #10`, `HIGH #19`, `HIGH #1`)
- **Papers:** `Recirculation` (`arXiv:2608.17981`), `Latent Feedback` / `LoRM` (`arXiv:2611.20404`), `Block AttnRes` (`arXiv:2603.15031`), `nanochat` `x0_lambdas`/`resid_lambdas` control.
- **Experiments:**
  1. **3A.1 (10 min, ZERO retraining):** Hook 10-line norm-matched `Recirculation` onto a frozen `11_muon_qk_std` baseline checkpoint; sweep `(s, d, α ∈ [0.05, 0.25])` on full `val.bin`.
  2. **3A.2 (3 seeds, equal-FLOP & equal-epoch):** 4-line trained `Latent Feedback` (`p=0.15`, `W ~ N(0, 0.02)`, `s[t-1] → x[t]`) over 2–4 epochs (ensure `U/N ≥ 100` unique TPP, or explicitly test crossover vs extra plain epochs!).
  3. **3A.3 (3 seeds, iso-step & iso-FLOP):** `Block AttnRes` alone vs `nanochat` `x0/resid_lambdas` vs **`Latent Feedback + Block AttnRes`** (`LoRM/works/attnres_feedback` recipe) + W4A8/RS1-CQ4 PTQ.
- **Pass criteria:** Statistically significant `val_bpb` / `val_ppl` win (`p < 0.05`, 3 seeds) at matched FLOPs or matched params without hurting W4A8 quantization.

### Gate 3B — Looped Depth Beyond `R=2` (`HIGH #9`, `HIGH #12`, `HIGH #13`, `MED #41`)
- **Papers:** `Ouro` (`2510.25741`) / `Huginn` (`2502.05171`), `LOOM` (`2610.01153`), `InfiLoop` (`2610.11570`), `AdaLN-Zero` loop-step conditioning (`#41`).
- **Experiments (iso-param `~12.6M` or iso-depth-core `3L×R` vs `6L×1`, 3 seeds):**
  1. `R=1` baseline vs `R=2, 4, 6` using `LOOM` variance scaling + input re-injection + Looping Residual (+ optional `AdaLN-Zero` step conditioning).
  2. Swap additive loop residuals for **`InfiLoop`** constant-memory content-gated + temporal-decay attention residuals; check whether `R=4, 6, 8` avoids "latent overthinking" and retains W4A8/RS1-CQ4 stability.
  3. Measure both **iso-param** and **iso-FLOP** `val_bpb` + inference latency overhead.

### Gate 3C — Hybrid Long-Context Token Mixer (`HIGH #15`, `MED #23`)
- **Papers:** `ParaTTT` (`2610.38255`, FP32 plain-PyTorch reference `naive_picard_parattt`), `Pleias Testo-3B` (`3:1` recurrent + `NoPE` Gated Attention).
- **Experiments (3 seeds):**
  1. Implement clean FP32 `ParaTTT (N=2)` Picard refinement layer and benchmark GTX 1650 step speed & VRAM first!
  2. Compare: (a) Full RoPE Attention baseline, (b) Pure `ParaTTT (N=2)`, (c) **`3:1 ParaTTT + NoPE Gated Attention`** (+ Q/K/V RMSNorm + optional SWA).
  3. Score on **BOTH** `val_bpb`/`val_ppl` **AND** a clean synthetic **multi-query associative recall (MQAR) / needle-in-haystack** benchmark (`seq_len=256 → 1024` extrapolation!) where `NoPE` + fixed-size `ParaTTT` state shines.

### Gate 3D — External Conditional Memory (`HIGH #11`, `MED #22`)
- **Papers:** `DeepSeek Engram` (`2601.07372`), `HashTrace` (`4× rows × ¼× width` sizing).
- **Experiments (3 seeds):**
  1. Add deterministic $O(1)$ hashed 2/3/4-gram `Engram` tables + gated residual into layers 1–2.
  2. Verify `HashTrace` sizing ablation (`more rows × narrower dim` vs `fewer rows × wider dim` at iso-table-bytes) and measure **iso-active-param `val_bpb`**, **rare-token NLL**, and **CPU host-RAM lookup overhead**.

### Gate 3E — Latent Reasoning & Geometric Structure (`HIGH #8`, `HIGH #16`, `HIGH #3/#4`, `MED #34`)
- **Papers:** `StepJEPA` (`2611.40377` + `SIGReg` `2603.19312` + `SADL` `2611.21596` + `#34` fixed-target guardrail), `STRAT` (`2609.32927` — **clean-room PyTorch from paper math ONLY, zero GPL code!**).
- **Experiments (3 seeds — dedicated OOD reasoning benchmarks, NOT WikiText PPL alone!):**
  1. **3E.1 (`StepJEPA`):** Build a clean synthetic multi-step reasoning benchmark (ProntoQA-style proofs + 3–6 step arithmetic tested OOD at 8–10 steps). Train `~12–19M` scratch models comparing: Explicit CoT vs `StepJEPA (K=2, 4)` with **`SIGReg` alone vs `SIGReg + SADL`** (testing the `#3` reproducibility caveat honestly!) + adaptive halting head.
  2. **3E.2 (`STRAT`):** Clean-room ~15-line learned-type orthogonal `Data`/`Type` split tested on (a) synthetic arithmetic/logic OOD generalization vs plain Transformer, and (b) alternating-layer hybrid on WikiText `val_bpb` (checking whether content-lookup degrades).

### Gate 3F — Composition Bake-Off (Winner-Takes-All)
- Combine **ONLY** the statistically verified `PROMOTE` winners from Gates 3A–3E (`p < 0.05` across 3 seeds) into one unified next-gen Micro-LM.
- Run a 3-seed head-to-head against the locked `11_muon_qk_std` baseline across: `val_bpb`/`val_ppl`, MQAR long-range recall, OOD multi-step reasoning, W4A8/RS1-CQ4/E8-4bit PTQ, and CPU latency — producing the final Phase 4 (`bemtevi v2`) & Phase 5 (`≤500M` General/Code/Multimodal LLM) architectural blueprint!
