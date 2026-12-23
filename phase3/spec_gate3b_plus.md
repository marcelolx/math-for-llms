# Phase 3 — Gate 3B+ Worker Spec (`R=1` Folded Affine+Gate + `OmegaLoop CLR`/`SRP` + `U-MoLT`/`MoLT-KV` + `Final-Loop Mixtures`)

You are an autonomous **clean-refresh research & training worker** executing **Phase 3 — Gate 3B+ ONLY** inside `C:\Users\marce\projects\math-for-llms` (following `MasterZhou1/autoresearch-scaling` clean-refresh discipline).

## Start Immediately by Reading ONLY These 4 Files
1. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_TASK.md`
2. `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md`
3. `C:\Users\marce\projects\math-for-llms\phase3\results.tsv`
4. `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3B.md`

*(Inspect `src/math_for_llms/phase3/{eval_suite.py, models_3b.py, train_3b.py}` and `C:\Users\marce\projects\research-hub\RESEARCH_TRIAGE.md` entries `#22 U-MoLT`, `#24 Final-Loop Mixtures`, and `#27 OmegaLoop` as needed for exact paper details. Do NOT dig through unrelated old chat logs.)*

## Mandatory Carry-Forward Guardrails from Gates 3A & 3B
1. **Exact training = deployment recurrence:** Every architecture MUST have a verified KV-cached sequential decode path matching parallel forward pass (`max logit diff < 1e-4`, `0.00` causal prefix leak with **non-zero** loop/gate/memory weights).
2. **Iso-train-FLOP AND Iso-token controls:** Gate 3B proved `6L` trained to iso-train-FLOP (`2,642` steps) crushed `6L×2+AdaLN` by `-4.93` PPL at ~1 TPP. Therefore **every** looped arm in Gate 3B+ MUST be compared against:
   - Locked `1,500`-step (`12.29M` tok) `3a_baseline` (`43.565 ± 0.092`), AND
   - Exact **iso-train-FLOP** unlooped dense control (matched total training GMACs), AND
   - A targeted **High-TPP (data-saturated, `~50+` non-emb TPP)** iso-train-FLOP check on a compact `dim=160` model so we test looping where data saturation actually happens!
3. **Exact folding & hardware realism:** Whenever a mechanism folds into static constants at inference (`R=1` per-layer affine+gate, fixed-`R` AdaLN), verify **bit-exact folded inference** (`max diff < 1e-5`) and measure real wall-clock GPU + CPU decode latency (`ms/tok`), KV bytes/token, and zero-shot `W4A8` + `RS1-CQ4` + `E8-4bit` PTQ on the **folded/deployed** graph!
4. **Statistical rigor:** Pre-register primary comparisons across **3 seeds (`42, 43, 44`)**, apply **Holm-Bonferroni** family correction across the pre-registered family, and report exact `val_bpb`, `val_ppl`, W4A8/RS1/E8 PTQ, params, MACs (with & without `lm_head`), peak VRAM, and decode latency.

## Scope of Gate 3B+ (Execute Autonomously End-to-End)
Keep GTX 1650 runtime disciplined (~3–5 hours total, strictly `< 3.2 GB` peak reserved VRAM):

### Experiment 3B+.0 — 3-Seed Confirmation of Surprise `0`-MAC Discovery (`R=1` Folded Per-Layer Affine+Gate)
In Gate 3B, `3b_dense_6L_adaln_s42` (`R=1` unlooped!) cut `-0.381` PPL (`43.460 → 43.079`, `W4A8 -0.369`) while folding to `13,824` FP16 constants (`~27 KB`, **`0` extra inference MACs**!). Confirm rigorously across 3 seeds (`42, 43, 44`, `1,500` steps = `12.29M` tok):
1. **`3bp_dense_6L_adaln` (`s42/s43/s44`):** Reuse `s42` from Gate 3B + run `s43/s44` (exact Gate 3B `R=1` `adaln_proj` MLP folded at inference to static per-layer `(shift1, scale1, gate1, shift2, scale2, gate2)`).
2. **`3bp_dense_6L_direct_ag` (`s42/s43/s44`):** **Direct minimal parameterization** — NO `adaln_proj` MLP at all, just the raw `6` learnable `D`-dim vectors per layer (`+13,824` params = `+0.11%`, zero-init gates/shifts/scales, routed to AdamW!). This cleanly separates whether the win comes from the `0`-MAC `(shift, scale, gate)` parameterization itself or from `adaln_proj`'s overparameterized training dynamics!
3. **High-step persistence check (s42, `2,642` steps):** Run whichever `R=1` affine+gate variant wins on `s42` at `2,642` steps vs `3b_dense_6L_iso_train_flop_s42` (`36.852` PPL) to verify the `0`-MAC gain does NOT vanish with more training tokens!
4. Verify **exact folded export** (`max diff < 1e-5`, exact `1.00×` decode latency, W4A8/RS1/E8 PTQ on folded weights).

### Experiment 3B+.1 — `OmegaLoop` (`arXiv:2612.35519`): `CLR` vs `SRP` (Shift-Residual Parallel Decoding)
Use exact `12.59M`-param `6L` budget (`1L prelude + 4L shared core + 1L coda`, matching `3a_baseline` disk bytes!). Compare across 3 seeds (`42, 43, 44`, `1,500` steps):
1. **`3bp_clr_1_4x2_1` (`CLR`, `R=2`, `10` eff layers):** `s_0 = prelude(x)`, `s_k = s_{k-1} + core(rms_norm_shared(s_{k-1}))` for `k=1..R`, `y = coda(s_R)` (pure 2-line pre-norm identity residual, NO gates / NO loop embeds / NO `h_in` reinjection!).
2. **`3bp_srp_1_4x2_1` (`SRP`, `R=2`, `10` eff layers) & `3bp_srp_1_4x4_1` (`SRP`, `R=4`, `18` eff layers):**
   - Exact 3-line formula: `s_hat_k[t] = rms_norm_learn(bare_rms(h_in[t]) + bare_rms(s_{k-1}[t-1]))`, `s_k[t] = s_{k-1}[t] + core(s_hat_k)[t]` (with `s_{k-1}[-1] = 0` strictly causal!).
   - **Mandatory decode benchmark:** Implement the true **batched-loop `B=R` single-call KV-cached sequential decoder** for `SRP` (since `s_{0..R-1}[t-1]` are all known at step `t`!) and verify: (a) bit-exact parity (`< 1e-4`) vs parallel training forward, (b) `0.00` causal prefix leak, and (c) real measured GPU & CPU decode latency (`ms/tok`) of `SRP R=2` and `SRP R=4` vs sequential `CLR R=2` and `6L` baseline!
3. **Exact Iso-Train-FLOP Dense Control (`3bp_dense_6L_iso_10L`, 3 seeds):** Train plain `6L` for the exact training GMACs of `1+4×2+1` (~`2,200–2,350` steps; compute exact GMAC ratio analytically!) so we have a 3-seed iso-train-FLOP anchor!

### Experiment 3B+.2 — `U-MoLT` / `MoLT-KV` (`arXiv:2611.34923`, Eager FP32 PyTorch)
Implement clean eager FP32 `U-MoLT` matching `6L` unique parameters (`12.59M`):
- **`3bp_umolt_3x2_3` (`3L` looped encoder × `R=2` + `3L` single-pass decoder, `9` eff layers, 3 seeds, `1,500` steps):**
  - Encoder restarts loop `r=2` from raw embeddings (`h_0`) and reads **Memory KV (`MoLT-KV`)** projected from loop `r=1` at **strictly earlier positions `j < t`** (joint softmax over current-loop sequence KV and previous-loop `j < t` Memory KV, `detach_loop_feedback=True`, 1:1 loop loss).
  - Verify `0.00` causal prefix leak, exact KV-cached decode parity (`< 1e-4`), W4A8/RS1/E8 PTQ, decode latency, and compare against `6L` baseline, `CLR`, `SRP`, and iso-train-FLOP `6L`!

### Experiment 3B+.3 — `Final-Loop Mixtures` (`arXiv:2612.04683`, ~10 Lines: Branch Wider vs Loop Deeper)
Take the strongest `R=2` looped architecture from 3B/3B+ (e.g., `3bp_clr_1_4x2_1` or `3b_loom_3Lx2_adaln` — pick the cleanest `R=2` base where adding a 3rd loop is fast) and run a 3-seed matched-FLOP head-to-head:
1. **`3bp_seq_R3`:** Sequential `R=3` loop (3 passes of core).
2. **`3bp_flm_R2` (`Final-Loop Mixture`):** Run loop `1` normally (`h`), then run the final loop **twice in parallel** on `h → p_0` and `h + δ(h) → p_1` (tiny learned residual offset `δ(h)`), mixing logits/probs with a token-dependent learned 2-way gate `π_0(h) p_0 + π_1(h) p_1` (exact same core FLOPs as `R=3`, **0 extra KV cache**!).
3. Log: full `val_ppl` / `val_bpb`, **hardest-10% token NLL**, offset-branch win-rate, hindsight oracle PPL, W4A8/RS1/E8 PTQ, and batched decode latency vs sequential `R=3`!

### Experiment 3B+.4 — High-TPP Data-Saturated Iso-Train-FLOP Stress Test (Compact `dim=160, 4L`)
Gate 3B left one huge open question: *Do `LOOM+AdaLN`, `OmegaLoop SRP`, or `U-MoLT` actually beat iso-train-FLOP dense once you leave the `1` TPP under-trained regime and enter a data-saturated (`≥40–60` non-emb TPP) disk-byte-capped regime?*
- Run a fast, clean 3-seed (or 3-seed core + s42) micro-regime at **`dim=160, heads=4, kv_heads=2, 4L`** (`~1.2M` non-emb / `~2.5M` total params, trains at `>50k tok/s` on GTX 1650 -> ~4–6 min per run!):
  - Target `~48M` tokens (`5,859` steps at `B=32, T=256` -> **`~40` non-emb TPP**) for the looped arms (`LOOM+AdaLN`, `SRP`, `U-MoLT`), and exact **iso-train-FLOP** steps for unlooped `4L` dense (`~9,000–10,000` steps -> **`~65–70` non-emb TPP**), plus an **iso-token `4L` dense** anchor (`5,859` steps)!
  - This directly tests whether looping wins on byte-capped data-rich small LLMs / ASR encoders!

### Independent Read-Only Claude Audit + Deliverables
1. Append ALL completed Gate 3B+ runs to `C:\Users\marce\projects\math-for-llms\phase3\results.tsv` (never overwrite history).
2. Update `C:\Users\marce\projects\math-for-llms\phase3\PHASE3_NOTES.md` (keep strictly ≤60 lines!) with concise Gate 3B+ results and the **Dual-Transfer Scorecard** for **Target A (`≤500M` General/Code/Chat/Multimodal LLM)** AND **Target B (`bemtevi v2` Edge ASR)** covering:
   - `R=1` Folded Per-Layer Affine+Gate (`0` folded MACs!)
   - `OmegaLoop CLR` & `SRP` (Shift-Residual Parallel)
   - `U-MoLT` / `MoLT-KV`
   - `Final-Loop Mixtures`
3. Write a detailed, human-readable **`C:\Users\marce\projects\math-for-llms\phase3\GATE3B_PLUS_REPORT.md`** covering all results, mechanisms, why each succeeded/failed, exact revisit conditions, and concrete transfer recommendations for `≤500M` LLMs and `bemtevi v2`.
4. Dispatch an independent read-only CPU-only Claude auditor (`orca orchestration worker-start --environment local --spec-file ... --worktree current --agent claude --keep-open --json`) writing `phase3/REVIEW_3B_PLUS.md`. **Independently verify every bug/math/control claim Claude raises in Python (and on GPU if warranted) before finalizing!** Do NOT defer research direction blindly to Claude — test empirically.
5. Report back cleanly via `worker_done` with exact 3-seed FP32/W4A8/RS1/E8 numbers, Holm-adjusted p-values, High-TPP findings, Claude audit verdict, and Dual-Transfer Scorecard.

## Hard Constraints
- **NEVER touch `C:\Users\marce\projects\Delevo`.**
- **NEVER touch `whistle-ptbr` or `bemtevi` published repos.**
- **GTX 1650 (4 GB VRAM, pure FP32):** Strictly `< 3.2 GB` peak reserved VRAM (`torch.cuda.set_per_process_memory_fraction(0.78, device=0)`). Windows PowerShell 5.1 (`;` not `&&`, no heredocs `<<`).
- **Python venv:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (native editable install; `torch 2.14.1+cu126`, CUDA verified).

Placement: this machine (local), the user named it.
