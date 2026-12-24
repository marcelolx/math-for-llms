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
4. **Python Venv:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (editable install of `math-for-llms` with `torch 2.14.1+cu126`, `numpy`, `scipy`, `datasets`, `tokenizers`, `sentencepiece`, `onnxruntime`, `huggingface-hub`).
5. **Immutable Eval & Fair Pairing:**
   - Locked LM baseline: Suite 2 `11_muon_qk_std` (`12.59M` SwiGLU, `dim=384, layers=6, heads=6, kv_heads=2, seq_len=256, 8k BPE`, Hybrid Muon `lr=0.025, wd=0.05` + AdamW `lr=3e-3`, `1,500 steps = 12.29M tokens`, evaluated on the **full `282,624`-token `val.bin`** -> `43.52 ± 0.24 PPL`).
   - Report **both `val_bpb` (bits-per-byte) and `val_ppl`**, **exact param count**, **active FLOPs/wall-clock**, **peak reserved VRAM (MiB)**, and **zero-shot `W4A8` + `RS1-CQ4` + `E8-4bit` PTQ** on every winning arm across **3 seeds (`42, 43, 44`)** with per-parameter name-seeded init parity!
   - **Never copy GPL code** (specifically `Mondego/strat` in Gate 3E is GPL-3.0 — implement the orthogonal `Data`/`Type` math cleanly from scratch from the paper!).
6. **Independent Read-Only Claude Audit Protocol (User Guardrail):**
   - At the end of each gate, launch a read-only CPU-only Claude audit via `orca orchestration worker-start --environment local --spec-file ... --worktree current --agent claude --json`.
   - **Treat Claude as a sharp adversarial bug-finder, NEVER an unquestioned authority on research direction:** independently verify every math/bug claim in Python, and evaluate strategic proposals critically against first principles and empirical GPU tests.
7. **History Logging:** Append every completed run to `phase3/results.tsv` (never overwrite history).

---

## 3. Gate-by-Gate Plan (1 Fresh Session Per Gate, `--keep-open`)

*(Paper references use canonical names + `arXiv` IDs; full entries live in `C:\Users\marce\projects\research-hub\RESEARCH_TRIAGE.md`. Utility guardrails across all gates: `zipsr-adamw` FP32 `chunked_linear_cross_entropy` / `fp32_master` 4-bit AdamW are available if VRAM tightens on large tables — skip `bf16` on GTX 1650; never SVD/low-rank `W_lm`; AudioCraft-style EMA grad-norm `Balancer` concept can replace manual multi-loss `λ` tuning if needed; `SpidR 2.0`/`DeFormer`/`Spatial-Omni` weights are `CC-BY-NC-4.0` — never use weights.)*

### Gate 3A — Feedback & Depth Residuals (**DONE** — Audited `PASS WITH CAVEATS`)
- `Recirculation` (`2608.17981`), `Latent Feedback` (`2611.20404`), `Block AttnRes` (`2603.15031`), `FB+AttnRes` → **DROP / DROP**; `nanochat x0_resid` → **CONDITIONAL** (confirmed real vs 1-scalar `emb_gain` in 3B.0). See `GATE3A_REPORT.md` & `REVIEW.md`.

### Gate 3B — Looped Depth Beyond `R=2` (**DONE** — Audited `PASS WITH CAVEATS`)
- **Papers:** `Ouro` (`2510.25741`) / `Huginn` (`2502.05171`), `LOOM` (`2610.01153`), `InfiLoop` (`2610.11570`), `AdaLN-Zero` loop-step conditioning.
- **Outcome:** `emb_gain` clean null (`+0.002`, `p=0.947`, refuting 3A M2); `LOOM + AdaLN-Zero` (`6L×2`, `42.020`, `-1.545` PPL, `p_holm=0.0236`) wins iso-token 9/9 seeds at 1× disk bytes **but** loses `-4.93` PPL to iso-train-FLOP `6L` (`36.852`) at ~1 TPP → **`CONDITIONAL`** (data-saturated / disk-capped only); `InfiLoop` → **`DROP (revisit w/ deep supervision)`**; surprise **`R=1` folded per-layer affine+gate** (`-0.381` PPL on s42, `0` folded MACs, `~27 KB` FP16) → flagged for 3-seed confirmation in Gate `3B+`/`3F`. See `GATE3B_REPORT.md` & `REVIEW_3B.md`.

### Gate 3B+ — Memory-KV, `CLR`/`SRP`, Parallel Final Loop & `R=1` Folded Affine+Gate (**DONE** — Audited `PASS WITH CAVEATS`)
- **Outcome:** **`R=1` Folded Per-Layer Affine+Gate** (`direct_ag` `43.355`, `p=0.0053`, Family-A Holm `0.0475`; `adaln_r1` `43.256`, persists `36.530` vs `36.852` at 2,642 st; algebraic weight-fold `1.00×` lat, `+31.5 KB` FP16 biases) → **`PROMOTE (low-risk default)`** for Target A / `CONDITIONAL` for Target B! `OmegaLoop CLR`, `U-MoLT/MoLT-KV`, and `Final-Loop Mixtures` → **`DROP`**; High-TPP (`41–62` ne-TPP) narrows `LOOM 4L×2+AdaLN` (`44.136`) and flat-`B=32` `SRP` (`44.225`) to `+0.20/+0.29` behind iso-FLOP dense (`43.934`, W4A8 NS `ph=0.273`) → weak `CONDITIONAL`. See `GATE3B_PLUS_REPORT.md` & `REVIEW_3B_PLUS.md`.

### Gate 3C — Hybrid Long-Context Token Mixer (**DONE** — Audited `PASS WITH CAVEATS`)
- **Outcome:** **`2:1 Local-SWA-RoPE (W=64) + Global-NoPE Gated Attention`** (`42.567 ± 0.137`, **`-0.998` FP32 `p_holm_pool=0.0169`**, **`-1.040` W4A8 `p_holm=0.0009`**, `-1.6%` MACs, `2.91×` smaller 4K KV, `2.65×` GPU / `2.17×` CPU `B=32` speedup @4K, composes w/ `direct_ag` → `42.382`) → **`PROMOTE (strong default)`** for Target A / `CONDITIONAL` for Target B! NLMS-stabilized `ParaTTT (N=2)` passed all 4 `TTT-On − Off` guardrails (`-219` to `-245` PPL) & flat `384 KiB` state, but lost short LM and widened W4A8 gap `+0.87–0.88` → `CONDITIONAL (≥12K)` / `DROP`. See `GATE3C_REPORT.md` & `REVIEW_3C.md`.

### Gate 3D — External Conditional Memory (`Engram`) (**DONE** — Audited `PASS WITH CAVEATS`)
- **Outcome (M4 Pro MPS, 11/11 LM hypotheses pooled-Holm sig `ph_lm≤0.015`):** **`DeepSeek Engram` (`L1–L2`, `2g+3g`) + `HashTrace` tall-narrow sizing (`65,536×32`)** hit **`41.739 ± 0.065`** (`-1.486` vs iso-FLOP `43.225`, `W4+RAM8=43.061`, `W4-all=43.074`, `On-Off=-13.43`), beat iso-byte `wide` by `-0.545` (`ph=0.0146`), scaled to `40.939` (`262k×32`, `0` extra FLOPs), composed additively w/ `direct_ag` (`41.518`), crushed High-TPP `4L` iso-FLOP by **`-5.64` FP32 / `-7.52` W4A8** (`ph=0.00051`), and jumped 32k facts `9.36% → 99.97%` at ~0% unified-RAM overhead → **`PROMOTE` (Target A, w/ RAM & OOD caveats)** / `CONDITIONAL (weak decoder)` (Target B). See `GATE3D_REPORT.md` & `REVIEW_3D.md`.

### Gate 3E — Latent Reasoning & Geometry (**DONE** — Audited `PASS WITH CAVEATS`, 0 Promoted)
- **Outcome (55 runs on M4 Pro MPS, `gate-3e` merged into `main`, zero GPL):** `STRAT` alt lost 3/3 seeds on WikiText-103 (`44.202` vs `43.558`, `+0.644, p=0.0090`; W4A8 `+0.784`) & pure `STRAT` collapsed ProntoQA (`49.8%` OOD); `ReJEPA log-cosh` was null/slightly worse vs MSE (`p=0.18–0.83`); all 4 `StepJEPA` arms failed ID (`50.0%` ProntoQA) due to Stage-2 `S+1`/detached-halt confounds while `MSE+SIGReg` & `+SADL` proved real register retention (`+SADL` `52.9%` OOD probe, up to `80%`, `erank 24.4`). → **`DROP`** `StepJEPA`/`ReJEPA`/`STRAT`, weak **`CONDITIONAL`** `SIGReg+SADL`. See `GATE3E_REPORT.md` & `REVIEW_3E.md`.

### Gate 3F — Composition Bake-Off (**DONE** — Audited `PASS WITH CAVEATS`, **PHASE 3 COMPLETE 9/9!**)
- **Outcome (39 confirmatory runs on M4 Pro MPS, `gate-3f` merged into `main`, `18/21` global pooled Holm `ph_pool≤0.0192`):** Sub-FLOP (`0.9988×` MACs, `15.34 MiB` W4+R4, `2.91×` smaller 4K KV) **`3f_champion`** (`2:1 SWA64-RoPE + Global-NoPE` + `DeepSeek Engram 65k×32 SparseAdam` + `R=1 Weight-Folded direct_ag`) hit **`40.899 ± 0.081` val** (`-2.328` vs iso-FLOP `43.227`, `ph=0.00048`), **`39.586` disjoint `test.bin`** (`-2.461`, `ph=0.0086`), **`42.244` W4-all** (`-2.638`, `wfW4=42.228`, `E8=41.697`), reversed standalone Engram unseen-2g/rare-2g OOD regressions into net gains (`-0.013/-0.020`), hit **`100.00%` ID/2× & `99.80%` 4× OOD `Q=4/16` MQAR** (`0.00%` key-deranged), crushed High-TPP `4L` iso-FLOP by **`-5.292` FP32 / `-7.426` W4-all** (`40.175` vs `45.467`), showed `0%` dead SwiGLU & `0.0` multimodal patch leak/bypass, and ran **`1.60×` MPS / `1.49×` CPU faster @4K `B=32`** (`3f_champion_large` matched `22M 12L` dense W4 `41.990` vs `41.987` at `0.57×` FLOPs & `5.81×` smaller KV; `3f_swa_nope_g6` cut W4 `-0.527` to `43.702`). See `GATE3F_REPORT.md` & `REVIEW_3F.md`.

### Gate 3G — Compression Frontier (`GSQ-RCO` + Row-Scale Dynamic-KL PTQ, **DONE** — Audited `PASS WITH CAVEATS`)
- **Outcome (GTX 1650 clean-room, zero AGPL, read-only `bemtevi v1.0`):** Pre-reg `3G.1` (`2/12` pooled-Holm sig) exposed raw additive-LR overshoot & recycled-`65k` e2e `GSQ` overfitting; 3-seed exploratory `3G.1b` + post-audit calibrated `E8` GPU control proved **Zero-Byte Multiplicative Row-Scale Forward-KL** cuts plain W4A8 to **`43.425`** (`-0.590, p=0.0069`) and orthogonally boosts **`E8 + Rel-FKL`** to **`42.982` (4b) / `44.544` (3b) / `52.326` (2b)** (strictly beating scalar `p≤0.0014`); **2-Stage Blockwise `GSQ` + Rel-FKL** hits **`45.112` (3b) / `55.801` (2b)** in plain scalar INT; **Exact DP MCKP** (`32.00 MiB`) crushes larger `W3A8` on `bemtevi` (`-2.33 pp, p=0.0000`, `16.83%` 2,418-clip 4-bench mean; post-QAT 4-bit Row-Scale KL = NULL; ORT `1.32.0` needs `{2,4,8}`-bit MCKP). → **`PROMOTE`** Mult Row-Scale FKL (`w/ caveats`), 2-Stage Blockwise GSQ (`plain scalar`), & Exact DP MCKP (`{2,4,8}`-bit for ORT); **`DROP`** `CoreQ` & `RCO` (`N≤500`). See `GATE3G_REPORT.md` & `REVIEW_3G.md`.

### Gate 3H — Live Memory Pilot (`FWEM-Mini`, **DONE** — Audited `PASS WITH CAVEATS`)
- **Outcome (GTX 1650, 10/15 family-Holm, 8/15 pooled-Holm sig):** Core `FWEM` (`1.50 MiB` FP32 → `0.378 MiB` lossless per-chunk INT8, `Δ≤0.03 pp`) hit `99.25%` ID4 Gist (`0.00%` Mem-Off, `0.59%` key-deranged); **Upgrade A (`Forget-Sparse`)** crushed additive Vanilla by **`+26.76 pp` on 2× OOD8 Gist (`98.86%` vs `72.10%`, `ph_pool=0.0499`)** & `+24.09 pp` on OOD8 Overwrites; **Upgrade C (`+5 KiB` Verbatim Hash)** jumped 6-tok Verbatim EM **`0.00% → 100.00%`** (`99.84%` ID4 / `99.64%` OOD8 Gist) → **`PROMOTE WITH CAVEATS`** (Target A) / **`DROP`** (Target B). `MaxRL` Read-Gate = weak `CONDITIONAL`. See `GATE3H_REPORT.md` & `REVIEW_3H.md`.
