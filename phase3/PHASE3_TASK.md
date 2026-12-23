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

### Gate 3B+ — Memory-KV, `CLR`/`SRP`, Parallel Final Loop & `R=1` Folded Affine+Gate *(NEXT UP)*
- **Papers:** `OmegaLoop` (`arXiv:2612.35519`: 2-line `CLR`, 3-line `SRP` Shift-Residual Parallel, FLOPs-aligned `SLT`), `U-MoLT` / `MoLT-KV` (`arXiv:2611.34923`, `hustvl/MoLT` eager FP32), `Final-Loop Mixtures` (`arXiv:2612.04683`), plus 3-seed confirmation of our Gate 3B bonus **`R=1` Folded Per-Layer Affine+Gate** (`dense_6L_adaln` `-0.381` PPL @ 0 MACs!).
- **Experiments (3 seeds, matched train-FLOPs & matched tokens across BOTH low-TPP and high-TPP data-saturated regimes, exact KV-cached sequential decode primary!):**
  1. **3-Seed Confirmation of `R=1` Folded Per-Layer Affine+Gate (`0` folded MACs):** Confirm `dense_6L_adaln` (`R=1`) across seeds `42/43/44` vs `3a_baseline` and `3a_x0_resid` (including W4A8/RS1/E8 PTQ & exact folded export check).
  2. **`OmegaLoop` `CLR` vs `SRP`:** Compare 2-line bare `CLR` (`s_k = s_{k-1} + core(rms_norm(s_{k-1}))`) vs 3-line **`SRP`** (`s_hat_k[t] = learned_rmsnorm(bare_rms(h_in[t]) + bare_rms(s_{k-1}[t-1]))`, `s_k[t] = s_{k-1}[t] + core(s_hat_k)[t]`, verifying flat `<1%` decode latency `k=2→4` AND exact sequential KV parity per Gate 3A H1!). Test in BOTH standard `1,500`-step (~1 TPP) and a clean iso-train-FLOP high-TPP regime!
  3. **`MoLT-KV` / `U-MoLT`:** Test passing Memory KV from `z^{r-1}` at `j < t` + U-shaped encoder-loop / 1-pass decoder (measuring both token efficiency and honest FLOP efficiency!).
  4. **`Final-Loop Mixtures`:** Test the ~10-line parallel final loop (`h` and `h + δ(h)` mixed via learned 2-way logit gate, 0 extra KV cache) on top of the best 3B/3B+ arm.

### Gate 3C — Hybrid Long-Context Token Mixer
- **Papers:** `ParaTTT` (`arXiv:2610.38255`, FP32 `naive_picard_parattt`), `Pleias Testo-3B` (`3:1` + `NoPE`), `Muse-Glimmer-30B` (`3:1 Local-RoPE + Global-NoPE` + Gated Attention), and **`arXiv:2612.20740` TTT Guardrail**.
- **Experiments (3 seeds):**
  1. Implement clean FP32 `ParaTTT (N=2)` Picard refinement layer as a **dedicated** fast-weight module (never retrofit onto pretrained `mlp.down_proj` per `2612.20740`) and benchmark GTX 1650 speed & VRAM first!
  2. Compare: (a) Full RoPE Attention baseline, (b) `3:1 Local-RoPE + Global-NoPE` Gated Attention control (`Muse-Glimmer` layout), (c) Pure `ParaTTT (N=2)`, (d) **`3:1 ParaTTT + NoPE Gated Attention`** (+ Q/K/V RMSNorm + optional SWA).
  3. Score on **BOTH** `val_bpb`/`val_ppl` **AND** a synthetic **multi-query associative recall (MQAR) / needle-in-haystack** benchmark (`seq_len=256 → 1024` extrapolation), AND **mandatory `TTT-On − TTT-Off` delta on the exact same checkpoint** (proving fast weights actively contribute!).

### Gate 3D — External Conditional Memory (`Engram`)
- **Papers:** `DeepSeek Engram` (`arXiv:2601.07372`), `HashTrace` (`4× rows × ¼× width` sizing).
- **Experiments (3 seeds):**
  1. Add deterministic $O(1)$ hashed 2/3/4-gram `Engram` tables + gated residual into layers 1–2.
  2. Verify `HashTrace` sizing ablation (`more rows × narrower dim` vs `fewer rows × wider dim` at iso-table-bytes) and measure **iso-active-param `val_bpb`**, **rare-token NLL**, and **CPU host-RAM lookup overhead**.

### Gate 3E — Latent Reasoning & Geometric Structure
- **Papers:** `StepJEPA` (`arXiv:2611.40377`) + `SIGReg` (`2603.19312`) / `SADL` (`2611.21596`) + **`ReJEPA` (`arXiv:2611.31910`)** + `STRAT` (`arXiv:2609.32927` — **clean-room PyTorch from paper math ONLY, zero GPL code!**) + `2612.26987` / `predictive-representations` guardrails.
- **Experiments (3 seeds — dedicated OOD reasoning benchmarks, NOT WikiText PPL alone!):**
  1. **3E.1 (`StepJEPA` + `ReJEPA`):** Build a clean synthetic multi-step reasoning benchmark (ProntoQA-style proofs + 3–6 step arithmetic tested OOD at 8–10 steps). Train `~12–19M` scratch models comparing: Explicit CoT vs `StepJEPA (K=2, 4)` with **`SIGReg` alone vs `SIGReg + SADL`** AND **1-line `ReJEPA` overflow-safe `log-cosh` (`(e.abs() + F.softplus(-2.0 * e.abs()) - math.log(2.0)).mean()`) vs MSE** + adaptive halting head. Never rank JEPA encoders by self-prediction loss alone — always score by downstream OOD task accuracy & frozen probe!
  2. **3E.2 (`STRAT`):** Clean-room ~15-line learned-type orthogonal `Data`/`Type` split tested on (a) synthetic arithmetic/logic OOD generalization vs plain Transformer, and (b) alternating-layer hybrid on WikiText `val_bpb`.

### Gate 3F — Composition Bake-Off (Winner-Takes-All)
- Combine **ONLY** the statistically verified `PROMOTE` winners from Gates `3A–3E` (and `3B+` if run; `p < 0.05`, Holm-corrected) into one unified next-gen Micro-LM.
- Run a 3-seed head-to-head against the locked `11_muon_qk_std` baseline across: `val_bpb`/`val_ppl`, MQAR long-range recall, OOD multi-step reasoning, multimodal-patch compatibility, W4A8/RS1-CQ4/E8-4bit PTQ, and CPU latency.

### Gate 3G — Compression Frontier (`GSQ-RCO` + Row-Scale Dynamic-KL PTQ, ~45–90 min)
- **Papers:** `GSQ` (`arXiv:2604.18556`, `IST-DASLab/GSQ`) + `RCO` (`arXiv:2605.00649`) + **Row-Scale-Only Dynamic-KL PTQ** (`Right On Q` `2610.29378`, `CoreQ` `2602.05902`, `AYOT` `2608.01078`). *(⚠️ License guardrail: `lifeiteng/FTQ` is `AGPL-3.0-only` — NEVER vendor/link; clean-room math only!)*
- **Experiments:**
  1. **Zero-Byte Row-Scale-Only Dynamic-KL PTQ (~2–5 min FP32, 100% ONNX W4A8 compatible):** Freeze INT4/INT2 codes and tune ONLY per-row/per-group scales using candidate-wise Dynamic KL (top-64 union + tail bucket) + `CoreQ` mismatch-corrected Hessian on the Gate `3F` winner AND `bemtevi v1.0` (`val.jsonl`).
  2. **Mixed-Precision 2–3 Bit Frontier (`GSQ` + `RCO` / KL-Knapsack):** Test Gumbel-Softmax discrete scalar grid learning (`GSQ`, plain group-wise INT / ONNX compatible!) + exact-MiB Riemannian / KL-sensitivity Knapsack bit allocation (`RCO`, 2–3 bit average) against `W4A8` / `RS1-CQ4` / `E8-4bit` on the Gate `3F` winner and `bemtevi v1.0` (`46.1 MiB → ~28–35 MiB`?).

### Gate 3H — Live Memory Pilot (`FWEM-Mini`, Optional Side-Gate / Phase 5 Kickoff, ~45–60 min)
- **Papers:** `FWEM` (`arXiv:2612.27029`, Apache-2.0) + `MaxRL` (`arXiv:2602.02710`) + `2612.20740` guardrail.
- **Scope (explicitly decoupled from Phase 4 `bemtevi v2`):**
  1. Pilot MIT's blank external 2-layer MLP fast-weight store (`d=384, 512 neurons ≈ 1.5 MiB`, trained with `Muon`, zero test-time gradients) with **mandatory `Mem-On − Mem-Off` evaluation** on multi-chunk gist + verbatim-ID recall.
  2. Test our 3 upgrade hypotheses cleanly: (a) sparse/forget-gated store (`W ← α·W + dW`), (b) `MaxRL` (`adv = (r - mean)/(mean + eps)`, nonnegative `r`) for `<memory>` read-gate RL, and (c) pairing with `Engram` for verbatim IDs.
