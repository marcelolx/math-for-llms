# Phase 5 — Gate 5A Worker Spec (`math-for-llms`: "20W Brain" Unified Core v2)

## Mission
Execute **Phase 5 — Gate 5A** strictly locally on Windows GTX 1650 (`$0.00` cloud spend) in `C:\Users\marce\projects\math-for-llms` on branch `phase5-gate5a` (created from `main` HEAD `dc08698`).

Resolve all remaining architectural, compression, adaptation, and live-memory composition questions from Phase 3 (`3F`, `3G`, `3H`) to lock the unified **"20W Brain" Small LLM Core v2** (`≤500M`-scalable blueprint) with full pre-registration, 3-seed statistical rigor, and an independent read-only CPU-only adversarial audit.

## Hard Invariants & Hardware Discipline
1. **Local GPU Only (`$0.00` cloud):** GTX 1650 4 GB VRAM, pure FP32 (`torch.cuda.set_per_process_memory_fraction(0.78, device=0)`, peak VRAM strictly `< 3,200 MiB`, NEVER set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64`). Never touch `C:\Users\marce\projects\Delevo` or any cloud APIs.
2. **Pre-Registration Before GPU Training:** Commit `phase5/gate5a_prereg.json` + SHA-256 on branch `phase5-gate5a` BEFORE running any confirmatory GPU training.
3. **Immutable Evaluation & Zero Leakage:**
   - Exact `282,624`-token `val.bin` and `323,584`-token disjoint `test.bin` (same anchors as Gate 3F).
   - Zero lookahead causality (`0.00` leak at `T=256`), `< 3e-5` streaming KV/SWA/Engram/INT8 host-RAM decode parity, `< 3e-5` algebraic `direct_ag` weight-fold & `Catalyzed` merge parity.
   - All `3G` calibration strictly on `train.bin` (`409k` streaming tokens, ZERO `val.bin`/`test.bin` calibration).
   - 3 seeds (`42, 43, 44`) for every confirmatory arm; paired t-tests + Holm-Bonferroni (`p_holm_family` and `p_holm_pool`).

## Confirmatory Experiments (4 Sub-Gates)

### 5A.1 — `g6` All-Layer Post-SDPA Gating × `3f_champion` Triple-Stack (`3` seeds × `1,500` st = `12.29M` tok)
Resolve Gate 3F's explicit open question (`3f_swa_nope_g6` cut W4A8 `-0.527`, does all-layer `g6` compose with `Engram` + `direct_ag`?):
- `5a_champ_g2`: Exact CUDA reproduction of `3f_champion` (`arch="hybrid_swa_nope"`, `attn_gate_mode="global"`, `use_direct_ag=True`, `use_engram=True`, `engram_sparse=True`, `65536x32`).
- `5a_champ_g6`: All-layer post-SDPA gated attention (`attn_gate_mode="all"`) + `use_direct_ag=True` + `use_engram=True`.
- `5a_champ_g6_noag`: `attn_gate_mode="all"` + `use_direct_ag=False` + `use_engram=True` (tests whether `direct_ag` remains additive on top of `g6` + `Engram`, or is redundant as in `bemtevi` Gate 4.1A!).
- Evaluate every checkpoint on FP32 `val.bin` & `test.bin`, `W4-all` (`backbone W4 + Engram INT4`), `wfW4` (weight-folded), `E8-4bit`, `Engram-Off`, unseen-2g/rare-2g OOD breakdown, and exact active/total deployed MiB + MACs.
- Lock the winning `5A.1` backbone (`5a_winner`) for `5A.2`, `5A.3`, and `5A.4`.

### 5A.2 — Gate `3G` Compression Frontier on `5a_winner` (`3` seeds, strictly `train.bin` calibration)
Apply our proven Gate `3G` compression stack directly to the `5a_winner` checkpoints (`backbone + Engram INT4`):
- **RTN baselines:** `W4-all` (`backbone 4b + Engram INT4`), `W3-all`, `W2-all`.
- **Zero-Byte Multiplicative Row-Scale Forward-KL (`rel_fkl`, `409k` streaming `train.bin` tok):**
  - Plain scalar `rel_fkl_w4` + `Engram INT4`
  - Orthogonal **`e8_4bit_rel_fkl`**, **`e8_3bit_rel_fkl`**, **`e8_2bit_rel_fkl`** + `Engram INT4`
  - **2-Stage Blockwise `GSQ + rel_fkl`** (`3b` and `2b` scalar INT) + `Engram INT4`
  - **Exact DP `MCKP` `{2,4,8}`-bit** + `rel_fkl` at two deployed budgets: `~13.5 MiB` total (backbone ~`4.5 MiB` + Engram INT4) and `~12.0 MiB` total (backbone ~`3.5 MiB` + Engram INT4).
- Measure BOTH `val.bin` AND disjoint `test.bin` PPL + exact deployed MiB + top-1 agreement vs FP32 teacher.

### 5A.3 — Clean-Room `Catalyzed Finetuning` (`arXiv:2612.34081`, Apache-2.0) vs Direct FT vs Freeze-Slow (`3` seeds)
Build a clean-room continual/domain adaptation benchmark on `5a_winner` (e.g., held-out domain split: structured technical/numerical/Q&A text or disjoint high-perplexity WikiText-103 domain slice vs general `val.bin` retention):
- **Direct Full FT** (adapt all linear weights with AdamW/Muon)
- **Freeze-Slow FT** (adapt only `Engram` + `norm`/gates, freeze attention/MLP slow weights)
- **`Catalyzed Finetuning` (`2612.34081`):** Attach temporary zero-initialized catalyst residual/low-rank branches (`W_eff = W_0 + ΔW + B_cat A_cat`), train jointly on the target domain, then **algebraically merge** (`W_merged = W_0 + ΔW + B_cat A_cat`, verified `< 1e-5` parity, **0 extra inference bytes/FLOPs**!)
- Measure: target-domain adaptation PPL (and W4A8 post-adapt PPL), general `val.bin` retention/forgetting delta, and exact Pareto frontier across matched training budgets!

### 5A.4 — Unified "20W Brain" Prototype: `5a_winner` + `Forget-Sparse FWEM` (`0.38 MiB` INT8) + `5 KiB` Verbatim (`3` seeds)
Compose Gate `3H`'s promoted `Forget-Sparse FWEM` (`0.378 MiB` per-chunk INT8 store + `5 KiB` verbatim eviction hash) directly onto the frozen `5a_winner` (`2:1 SWA+NoPE + Engram + g6/direct_ag`) backbone:
- Verify **0.00% interference** on `val.bin` LM PPL when `<memory>` is off (`Mem-Off` parity `0.00e+00`).
- Verify `ID4` Gist, `2× OOD8` Gist, `OOD8` Overwrite, stale rate, 6-token Verbatim EM, `Mem-On − Mem-Off`, `key-deranged` control, AND **`W4-all + INT8 FWEM`** full quantized end-to-end deployed accuracy + latency (`ms/chunk` GPU/CPU)!

## Required Deliverables & Audit Closure
1. Code in `src/math_for_llms/phase5/` (`models_5a.py`, `run_gate5a.py`, `analyze_gate5a.py`, `verify_5a.py`), results in `results/phase5_gate5a/`, summary rows in `phase5/results.tsv`, concise `phase5/PHASE5_NOTES.md`, and full report `phase5/GATE5A_REPORT.md` (with Dual-Transfer Scorecard for Target A `≤500M` LLM & Target B `bemtevi v3` ASR).
2. **Independent Read-Only CPU-Only Audit (`phase5/REVIEW_5A.md`):** Dispatch a clean-context read-only CPU-only auditor (use `antigravity` or a read-only audit check — NEVER touch GPU during audit!), independently verify EVERY auditor finding in Python, fix all real bugs/caveats, and update `GATE5A_REPORT.md` & `PHASE5_NOTES.md`.
3. Clean up bulky temporary `.pt` checkpoints after verification (keep compact JSON metrics/reports/plots only), commit everything cleanly on `phase5-gate5a`, push `origin phase5-gate5a`, and report back via `worker_done`!

Placement: this machine (local), set up on this machine.
