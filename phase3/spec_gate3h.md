# Phase 3 — Gate 3H Worker Spec (`FWEM-Mini` Live External Fast-Weight Memory + `MaxRL` Read-Gate Pilot)

You are an autonomous **clean-refresh research & training worker** executing **Phase 3 — Gate 3H ONLY** inside `C:\Users\marce\projects\math-for-llms` (following `MasterZhou1/autoresearch-scaling` clean-refresh discipline).

## CRITICAL Parallel-Execution Note (Gate 3E Is Running Concurrently on MacBook Pro Branch `gate-3e`!)
- Work strictly on **`main`** inside `C:\Users\marce\projects\math-for-llms` using Gate 3H-only code & result files (`src/math_for_llms/phase3/{tasks_3h,models_3h,train_3h,verify_3h,run_gate3h,analyze_gate3h}.py`, `results/phase3_gate3h/`, `phase3/GATE3H_REPORT.md`, `phase3/REVIEW_3H.md`), appending to `phase3/results.tsv` and updating `phase3/PHASE3_NOTES.md` (strictly ≤60 lines) at the end.

## Start Immediately by Reading ONLY These 4 Files
1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md`
2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
4. `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3C.md`

*(Also read `C:\Users\marce\projects\research-hub\RESEARCH_TRIAGE.md` entries `#25 FWEM (2612.27029)` and `#21 MaxRL (2602.02710)` for exact architecture & advantage math!)*

## Exact Paper Specs & Our 3 Novel Research Upgrades
1. **MIT `FWEM` (`arXiv:2612.27029`, Apache-2.0 — Zero Test-Time Gradients, Trained with `Muon`!):**
   - **External blank 2-layer MLP store (`store`):** $y = x + W_2 \operatorname{GELU}(W_1 \operatorname{RMSNorm}(x))$, where `W1 ∈ R^{M × D}` is initialized fixed random orthonormal/unit-norm and `W2 ∈ R^{D × M}` starts at **exact zero (`W2 = 0`)** per episode (obeying `arXiv:2612.20740`: NEVER mutates pretrained slow weights!). At `D=256, M=512` (or `D=384, M=512`), the entire episodic fast-weight store is only **`~1.0–1.5 MiB` FP32**!
   - **Write path (`writer`, zero test-time backprop!):** When an earlier context chunk is **evicted** from the short sliding window (`window_len`, e.g., `64–128` tokens), embed the store's `M` neurons `(W1[i], W2[:, i])` (or compact compressed bank tokens `B_mem`, e.g., `32–64` bank tokens representing grouped neuron slices so GTX 1650 prefill stays blazing fast!) as **"neuron tokens"**, run `[evicted_chunk, neuron_tokens]` through the LM's own forward pass, and a tiny FWP write head emits `(dW1, dW2)` → `W ← W + dW`!
   - **Read path (`reader`, memory-as-a-modality):** At decode/query steps, a lightweight learned read gate `p_mem = sigmoid(gate(h_t))` decides when to emit/inject a continuous **`<memory>` token** `norm(W_out(store.read(W_query(h_t)))) * scale` back into the LM stream (allowing multi-step or selective episodic recall from evicted chunks!).
2. **Our 3 Concrete Research Upgrades to Test Against Vanilla `FWEM-Mini`:**
   - **Upgrade A — Sparse / Forget-Gated Store (`W ← α · W + mask_topk ⊙ dW`):** Vanilla `FWEM` suffers **additive interference** (`W ← W + dW`) across multiple evicted chunks (admitted by MIT authors!). Test learned per-neuron/per-bucket forget gate `α ∈ (0, 1)` + top-`k` sparse write masking across `4–8` sequential evicted chunks (including **fact updates / overwrites**, e.g., *"Ana moved from Curitiba to Recife"*!).
   - **Upgrade B — `MaxRL` (`arXiv:2602.02710`) Read-Gate RL vs. Supervised Gate / GRPO:** Replace brittle supervised read-gate labels with 1-line **`MaxRL` advantage** `adv = (r - mean) / (mean + eps)` (strictly nonnegative `r ∈ {0, 1}` exact-match reward, NEVER negative!) training the `<memory>` read-gate policy (`p_mem`) vs uniform GRPO `(r - mean)/(std + eps)` and supervised gating!
   - **Upgrade C — Dual Episodic (`FWEM`) + Verbatim (`Engram`/Exact-Key) Pairing:** MIT authors noted vanilla `FWEM` captures **gist/semantic facts** well but fails **verbatim IDs** (e.g., 6-digit codes / UUIDs). Measure BOTH **gist/entity-attribute recall** AND **verbatim 6-token ID recall** cleanly, testing whether pairing `FWEM` with a lightweight exact-key verbatim hash slot solves both!

## Mandatory Scientific Guardrails
1. **Machine-Enforced Pre-Registration BEFORE Training:** Write and git-ready `results/phase3_gate3h/gate3h_prereg.json` listing all primary arms, controls, and hypothesis families BEFORE training; log its SHA-256 hash in `PHASE3_NOTES.md` and `GATE3H_REPORT.md`; compute BOTH family-wise AND pooled exact float64 Holm-Bonferroni p-values!
2. **Mandatory `Mem-On − Mem-Off` Guardrail (`arXiv:2612.20740`):** On EVERY trained `FWEM` checkpoint, evaluate the **exact same weights twice** — with evicted-chunk store writes **ENABLED (`Mem-On`)** vs **RESET TO BLANK `W2 = 0` (`Mem-Off`)** — proving empirically that accuracy comes strictly from the external episodic memory store and NOT from window leakage or memorization!
3. **Zero Window Leakage & Strict Eviction Parity:** Verify programmatically that the query/answer window has **ZERO token overlap** with the evicted fact chunks (`0.00` window leak) and that `Mem-Off` drops to near-chance on unseen episodic entities (freshly generated entity-attribute pairs per eval episode — zero train/eval entity memorization!).
4. **GTX 1650 Hygiene (`< 3.2 GB` VRAM):** Pure FP32, `torch.cuda.set_per_process_memory_fraction(0.78, device=0)`, exact `B=1` & `B=32` write+read latency overhead, store bytes (`FP32` / `FP16` / `INT8` store quantization test!).

## Scope of Gate 3H (Execute Autonomously End-to-End, ~2–3.5 Hours on GTX 1650!)

### Experiment 3H.0 — Multi-Chunk Evicted-Memory Benchmark & Pre-Flight Verification (`tasks_3h.py`)
Build a clean, leak-free, multi-chunk episodic memory benchmark where every episode generates **fresh random unseen entity-attribute bindings** (zero train/eval leakage!):
- **Multi-chunk stream:** `N_chunks = 4` (ID) and **`N_chunks = 8` (2× OOD stress test + fact updates/overwrites!)** evicted chunks of length `64–128` tokens containing:
  1. **Gist / Entity-Attribute Facts** (*"entity_412 works_at org_89 in city_27"*, including **updated facts** in later chunks testing forgetting/overwrite!)
  2. **Verbatim Multi-Token Codes** (*"code for entity_412 is 7 3 9 2 4 1"*)
- Followed by a completely separated query window containing ONLY the question (zero access to evicted chunks except via the `~1.5 MiB` `FWEM` external store!).
- Verify `0.00` causal/window leak, exact `Mem-Off == blank store`, lock `gate3h_prereg.json` (SHA-256).

### Experiment 3H.1 — Core `FWEM-Mini` vs. Sparse/Forget-Gated `FWEM` (3 Seeds `42, 43, 44`, `~6M` `HybridMuon` Backbone)
1. **`3h_window_only`** (no external store — verifies true chance / window-only floor!)
2. **`3h_fwem_vanilla`** (MIT additive store `W ← W + dW`, zero test-time grads, supervised read gate, `~1.5 MiB` store)
3. **`3h_fwem_forget_sparse`** (**Upgrade A:** learned forget gate `α` + top-`k` sparse write `W ← α·W + mask_k ⊙ dW` — tested on BOTH 4-chunk ID, 8-chunk OOD interference, AND **fact-overwrite accuracy**!)
4. **Store Precision & Ablations:** Evaluate **`Mem-On − Mem-Off`** on every checkpoint, **INT8/FP16 store quantization** (`1.5 MiB → 0.38 MiB`!), and **write prefill + read decode latency** (`ms/chunk`, `ms/tok`).

### Experiment 3H.2 — `MaxRL` Read-Gate RL & Dual Verbatim Pairing (3 Seeds `42, 43, 44`)
Starting from the best `3H.1` `FWEM` checkpoint (backbone + writer frozen or jointly tuned, testing read-gate policy on mixed memory-needed + memory-not-needed prompts with a read-cost penalty or sparse-read objective):
1. **`3h_gate_sup`** (supervised read-gate baseline)
2. **`3h_gate_grpo`** (standard GRPO `(r - mean)/(std + eps)` on binary `{0, 1}` reward)
3. **`3h_gate_maxrl`** (**Upgrade B:** 1-line **`MaxRL`** `(r - mean)/(mean + eps)` on nonnegative `r ∈ {0, 1}` — measuring `Pass@1`, `Pass@4`, read-gate precision/recall, and training efficiency vs GRPO!)
4. **`3h_fwem_plus_verbatim`** (**Upgrade C:** pairing `FWEM` episodic gist store with a tiny exact-key verbatim hash table for 6-token codes — comparing gist acc + verbatim acc side-by-side vs `FWEM`-only!).

### Independent Read-Only Audit + Deliverables
1. Dispatch a fresh clean-context read-only CPU-only **`antigravity`** auditor (`orca orchestration worker-start --environment local --spec-file ... --worktree current --agent antigravity --keep-open --json` — use Antigravity/Gemini Carbon directly so it never blocks on interactive Claude auth!) writing `phase3/REVIEW_3H.md`.
2. **Independently verify every bug/math/control claim the auditor raises in Python / on GPU before finalizing!**
3. Append completed Gate 3H runs to `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`, update `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md` (strictly ≤60 lines!), and write detailed `C:\Users\marce\projects\math-for-llms\phase3\GATE3H_REPORT.md` with Dual-Transfer Scorecard (`Target A ≤500M "20W Brain" Small LLM` | `Target B Edge ASR bemtevi v2`) and exact revisit/Phase 5 scaling conditions.
4. Report back cleanly via `worker_done` with exact 3-seed ID/OOD/overwrite accuracy, `Mem-On − Mem-Off` deltas, `MaxRL` vs GRPO deltas, verbatim pairing results, latency/memory stats, audit verdict, and Dual-Transfer Scorecard!

## Hard Constraints
- **NEVER touch `C:\Users\marce\projects\Delevo`.**
- **NEVER touch `whistle-ptbr` or `bemtevi` published repos.**
- **GTX 1650 (4 GB VRAM, pure FP32):** Strictly `< 3.2 GB` peak reserved VRAM (`torch.cuda.set_per_process_memory_fraction(0.78, device=0)`). Windows PowerShell 5.1 (`;` not `&&`, no heredocs `<<`).
- **Python venv:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (native editable install; `torch 2.14.1+cu126`, CUDA verified).

Placement: this machine (local), the user named it.
