# Gate 3B — Independent Read-Only Audit (CPU-only)

Auditor: Claude (Orca worker `task_561139068759`), 2026-12-22. No code, checkpoints, JSONs, `results.tsv`, `PHASE3_NOTES.md` or `GATE3B_REPORT.md` were modified.
Scope: `phase3/{eval_suite,models_3b,train_3b,verify_3b,run_gate3b}.py`, all 36 `results/phase3_gate3b/*.json` + 6 Gate 3A JSONs (`3a_baseline`, `3a_x0_resid`), real CPU-loaded checkpoints, and the arXiv:2610.11570 text (§3, Eq. 1–5).

## Verdict: **PASS WITH CAVEATS** (the harness is sound; two PROMOTE verdicts are overstated)
- **Harness integrity: PASS.** Init parity, data-RNG parity, causality, FP32 KV-decode parity, the stats and the MAC arithmetic all reproduce.
  Every Holm-adjusted p-value in the report matches my recomputation to within ±5e-5, because the code rounds p before applying Holm.
- **Science: CONDITIONAL.** `LOOM(6L×2)+AdaLN` is a real, replicated iso-param win. But it was measured at **~1 token/param** with **no iso-param, iso-train-FLOP 6L control** (H1).
  The `InfiLoop-pure+AdaLN` PROMOTE is not supported: the arm was added post hoc, fails Holm, extrapolates worse than LOOM, and deviates from the paper (H2).

## Independently verified (CPU, real checkpoints + float64 + JSON re-reads)
| Check | Result |
|---|---|
| Name-seeded init parity vs `3a_baseline` (10 arm configs × seeds 42/43/44) | **0 mismatches** on 35/68 shared tensors. Extras are only `emb_gain`, `x0_inj_scale`, `loop_resid_scale`, `infiloop_{q,raw_lambda}`, `adaln_*`, and blocks ≥ 6 for 12L |
| Cross-codebase baseline equivalence | `3a_baseline_s42.pt` loaded into `Phase3BLoopLM(dense,6L)` gives a max logit diff of **0.0** vs `Phase3LM`, in FP32, W4A8 and RS1. Pairing 3B arms against 3A JSONs is valid |
| Data RNG | Both trainers call the same `get_batch` with `default_rng(seed+100)`. Nothing else draws from it (no `fb_rng` in 3B). All 42 JSONs have 1500 steps, 12,288,000 train tokens, 282,624 val tokens and 1,143,021 val bytes |
| Causality on trained ckpts (`6Lx2_adaln`, `infiloop_pure_adaln`, `infiloop`, `emb_gain`, `3Lx4_adaln`, `6Lx2`) | prefix leak = **0.0** at splits 1/17/40 (T=48); future diff 16–22 logits |
| `forward` vs `forward_kv_sequential` (FP32) | max 1.1–1.6e-5 (also at `R_eval=R+2`). All 36 JSONs ≤ **3.195e-5** |
| Same check under W4A8 | **not exact**: max 0.17–0.30 logits, mean ~0.02, PPL ±0.1%, for **all** arms including dense (L1). RS1 is exact (1e-5) |
| InfiLoop streaming vs explicit softmax `Σ softmax(qᵀRMSNorm(z_i) − λ(t−i)) z_i` | Exact up to fp32 precision. With float64 inputs the shipped fn gives 8.8e-6, because it hard-casts to `.float()` (L2). Algebra check: `z=h+δ` ⇒ `h+γδ` holds to 4e-16 |
| AdaLN params | 3L: 3·(32·2304+2304)+1056 = **229,152**; 6L: **457,248**. Functionally a per-(loop, layer) constant table of only **R·L·6·D = 27,648** values (M1) |
| MACs | 6L block = 10,027,008; lm_head = 3,145,728; KV = 3072/6144 B/tok. AdaLN cost amortized over T is right for prefill, but the decode path recomputes `adaln_proj` per token: **+884,736 MACs/tok (+4.4%)** on 6L×2 (L4) |
| Derived ratios | 52.5%, 73.4%, 49.5%, 23.8%, 25.8%, 40.8%, 47.6%, 9/9 seeds, pooled −1.339: all reproduce |

## Findings ranked by severity

**H1 — The LOOM+AdaLN "PROMOTE" lacks the decision-relevant control and lives in an extreme under-training regime.** (HIGH for promotion)
- All arms train 12.29M tokens. That is **~0.98 TPP** for 12.6M params and ~0.25 epoch of the pool.
- `6L×2` uses **1.76×** the train MACs of `6L`: 3·23.20M vs 3·13.17M per token. The comparison that decides between them at fixed disk bytes is therefore missing: a `6L` trained ~2,640 steps, which matches params and training compute and costs half the inference.
- The report concedes that unshared `12L` beats every looped arm at matched block MACs (40.62 vs 42.02). So H1.4/H1.4b show "more compute per token helps at 1 TPP", not yet "looping is the best use of a fixed byte + train budget".
- Loop gains measured at 1 TPP may shrink at the 20–100+ TPP regime of a ≤500M LLM. → **CONDITIONAL**, not PROMOTE.

**H2 — The `InfiLoop-pure + AdaLN` PROMOTE (Target A, "R ≥ 4 / test-time scaling") is not supported.** (HIGH)
1. *Post hoc:* `infiloop_pure` is absent from `spec_gate3b.md`. It was added after `infiloop` failed, and it replaced the specified 3L×6 / 6L×2 arms. So H2.1b/H2.1c are not pre-registered.
2. *Stats:* Δ −0.532 has raw p = 0.0244 but **Holm 0.171**. On W4A8 the gap is Δ −0.424 with p = 0.136, **Holm 0.544**. Its W4A8/FP32 ratio of **1.047** is the worst of all arms (LOOM+AdaLN: 1.044).
3. *Extrapolation is worse, not better:* R = 8 gives **78.30** vs **55.82** for `loom_3Lx4_adaln`. The flat `h_rms` follows by construction from a convex mixture, and `final_norm` removes scale anyway, so it is not evidence of quality.
4. *Fidelity:* In arXiv:2610.11570 (Eq. 1–2) the candidate z_i is the **full block output state** (carry-last h_t = z_t), z_0 = h_0, and training uses TRM-style deep supervision. The paper-closest arm is `infiloop` (z = h+δ, though it omits the injected x0 term), and it **lost by +3.05** (Holm 0.059).
   `z = δ` is a Block-AttnRes hybrid. Calling it "exact AttnRes-style … InfiLoop" is a mislabel. Fixed-R final-loop training also cannot test the paper's test-time-iteration claim.
5. It also has the slowest decode, 20.47 ms/tok on GPU. → **DROP / REVISIT** with deep supervision and the paper's candidate.

**M1 — "AdaLN-Zero sinusoidal step conditioning" is functionally a per-(loop, layer) affine+gate table, and its dominant learned effect is gating off loop-0 / layer-0 attention.**
- The condition depends only on r, so for fixed R every `(shift, scale, gate)×2` is a constant.
- In all three AdaLN ckpts (s42), loop-0 L0 has `g1 ≈ −0.87…−0.93`, so attention is scaled by `1+g1 ≈ 0.07–0.13`. Loop-1 mods on 6L×2 are small (|g| ≤ 0.09).
- Consequences:
  - (a) The "+0.23M/+0.46M (+2.9/3.6%)" is not inference capacity. It folds into 27,648 constants (~54 KB FP16), with exactly 0 MACs and no PTQ exposure.
  - (b) The mechanism ("the core specializes per iteration") is untested against cheaper per-loop gates/biases. No `dense 6L + per-layer gate/shift` control exists, which is the R = 1 AdaLN analogue. So H1.4b's −1.545 mixes looping with gating that the dense baseline was never offered.
  - (c) The sinusoid only matters for R_eval > R_train, and there it fails (55–112 PPL).

**M2 — The x0_resid "confirmed multi-layer skip" claim is unsupported.**
`emb_gain` is a clean null (+0.002, p = 0.947; seeds −0.009/−0.030/+0.044), which refutes the 1-scalar M2 hypothesis.
But H0.2 (`x0_resid` vs `emb_gain`) has **p = 0.095, Holm 0.378**, so x0_resid is not distinguishable from the null control either. CONDITIONAL is fine; the word "confirming" is not.

**M3 — Prose and TSV numbers labeled "3-seed means" are seed-42 values or mismatched.**
| Item | Report | Actual (3-seed mean) |
|---|---|---|
| LOOM+AdaLN 3L×4 `h_rms` | "3.26 → 18.93", "9.39 → 18.93", TSV "3.3 → 18.9" (all s42) | 3.82 → 22.01 (R4 = 10.98) |
| `infiloop` `h_rms` | "10.8 → 24.0" | 10.10 → 23.01 |
| `infiloop` γ₁ | 0.079 | 0.071 |
| `infiloop_pure` `h_rms` | "5.30 → 5.99" | 5.35 → 5.94 |
| `pure+AdaLN` `h_rms` | "4.24 → 4.50 across R = 1..8" | R1 = 5.04, min 4.26 |
| 6L×2+AdaLN `h_rms` | "12.78 → 50.92" | 12.85 → 51.43 |

Other errors:
- The "flat vs drift" contrast compares R4..8 against R1..8.
- The `3a_baseline` decode latencies (8.33 / 6.96 ms) appear in no JSON, so their provenance is untracked.
- "+385 params" is actually +384 net (q + λ − `loop_resid_scale`).
- "Bit-exact" should read "≤3.2e-5, FP32 only".

**M4 — "Byte/VRAM-bound" overstates the edge benefit.** Looping saves weight bytes, not KV: at iso-param, 6L×2 stores **2×** the KV of 6L (6144 vs 3072 B/tok).
Against 12L the KV is identical (12 layers), so the 4.41 MiB W4 saving is a fixed constant. KV grows with context: one sequence's 12-layer KV equals that saving at ≈ **750 tokens** (6144 B/tok FP16).
At ≤500M scale with long contexts or batched serving, KV dominates and the relative saving shrinks. "Disk-bound" is accurate; "VRAM-bound" is not.

**L1 — W4A8 parallel ≠ W4A8 KV decode.** INT8 per-token rounding flips give max 0.24–0.30 logits and PPL ±0.1%, unbiased, in all arms including dense. Reported W4A8 numbers come from the parallel path.
**L2 — The FP64 InfiLoop test in `verify_3b` checks a re-implemented copy.** The shipped `infiloop_stream_step` upcasts only to fp32. The "9.3e-15 FP64" figure therefore does not describe production code, though fp32-level exactness holds.
**L3 — AdaLN PTQ padding (32→128).** Under RS1, `adaln_proj` has relative error 0.100 vs 0.048 under W4; `q_proj` is 0.096 vs 0.118.
Keeping AdaLN in FP improves RS1 PPL by 0.9% / 0.6% (3L×2 / 6L×2, s42 subset), while W4A8 stays within ±0.3%. The bias runs *against* AdaLN arms, so it is conservative.
RS1/E8 are weight-only (FP32 activations) and should not be read side by side with W4A8. `w4_mib` also under-counts the padded RS1 storage.
**L4 — The decode benchmark recomputes `adaln_proj` per token per block.** This adds +4.4% MACs and +8% measured latency (18.98 vs 17.52 ms), versus the "~0%" claimed. It is an implementation artifact that folding removes.
**L5 — Throughput is noisy across sessions.** `emb_gain` runs at 13,391 tok/s, 16% below the identical-arch `3a_baseline` (15,895), so tok/s deltas under ~15% carry no meaning.
All JSONs record `micro_split = 1`, although `run_gate3b` defaults to 2 for deep arms; this is harmless.
In `pure+AdaLN`, `x0_inj_scale` stays at its init (0.101), so re-injection is effectively unused.

## Auditor Dual-Transfer Assessment
| Mechanism | Report (A / B) | Auditor (A / B) | Why |
|---|---|---|---|
| `emb_gain` | DROP / DROP | **DROP / DROP** | Clean null |
| `x0_resid` | COND / COND | **COND / COND (weak)** | Holm-null in both gates; needs ≥5 seeds in 3F or drop |
| `LOOM + AdaLN` (6L×2) | PROMOTE / COND | **COND / COND** | H1 (no iso-train-FLOP 6L control, 1 TPP), M1 (gating confound), M4 (2× KV). For B: bidirectional audio encoder untested and 2× encoder MACs vs RTF; fold AdaLN to constants for ONNX |
| `InfiLoop-pure + AdaLN` | PROMOTE / DROP | **DROP (revisit) / DROP** | H2: post hoc, Holm 0.17/0.54, worst W4A8 ratio, worse R > R_train, not the paper's candidate |

## Three structural recommendations for Gate 3C (ParaTTT + 3:1 NoPE Hybrid + MQAR)
1. **Use a compute-and-data-matched control lattice before any PROMOTE.**
   - For every arm, add a same-params baseline at **matched train MACs** (step-scaled) and one at **matched decode MACs**.
   - Run ≥2 TPP levels (e.g. ~1 and ≥10 TPP), since 1-TPP results favor compute-heavy arms.
   - ParaTTT's inner-loop updates are extra test-time compute and need the same iso-decode-FLOP control that 12L gave here.
2. **Score the deployed recurrence and its memory as primary.**
   - Chunked-parallel TTT must match per-token sequential TTT (< 1e-4, non-zero fast weights). Evaluate W4A8 on the decode path.
   - Report fast-weight **state bytes and KV bytes per token** at long context next to weight MiB, for 3:1 NoPE vs all-RoPE and for TTT state vs KV.
   - Test NoPE at T_eval > T_train = 256. Run MQAR under a fixed state/KV budget.
3. **Pre-register one Holm family and control the cheap confounds.**
   - Freeze the arm list before running; any post-hoc arm goes in a separately labeled exploratory family. Use ≥5 seeds when |Δ| < 1%, and quote only 3-seed means in prose.
   - Add "baseline + per-layer gates/biases" and iso-param controls for any added projections (ParaTTT inner-lr/gate nets, NoPE placement). Choose which layers are NoPE by a pre-registered rule.
   - Fold or keep in FP16 any sequence-independent tiny projections, with their bytes counted, instead of padding 32→128 for RS1.
