# Independent Adversarial Audit — Phase 3, Gate 3B+ (`math-for-llms`)

**Auditor scope:** read-only, CPU-only (`CUDA_VISIBLE_DEVICES=""`, `map_location='cpu'`). I wrote nothing except this file; my scratch scripts live outside the repo. I re-derived every number below from the raw JSONs and checkpoints. I did not trust the summary JSON, the analysis JSON or the prose.

---

## Overall Verdict: **PASS WITH CAVEATS**

The harness is sound. Causality, KV-decode parity, init parity, val-set integrity, MAC accounting, iso-FLOP step math and every 3-seed statistic reproduce exactly. **Two transfer verdicts are over-claimed, though, and should be downgraded before Gate 3F inherits them:**
1. **The High-TPP "LOOM beats iso-FLOP dense on all 4-bit PTQ" result is not statistically supported, and the mechanism given for it is contradicted by the report's own control arms** (H1).
2. **The `R=1` affine+gate `PROMOTE` for Target B (W4A8 ASR) rests on fragile statistics, an incomplete account of the extra deployed bytes, and a W4A8 degradation that gets *worse* with `direct_ag`** (H2).

No numerical discrepancy exists between the JSONs, `summary_gate3b_plus.json`, `results.tsv`, `PHASE3_NOTES.md` and `GATE3B_PLUS_REPORT.md`. Every issue is about interpretation, protocol or confounds, not arithmetic.

---

## 1. Independently Verified Checks

| # | Check | Method (CPU, independent script) | Result | Status |
|---|---|---|---|---|
| 1a | Init parity vs `3a_baseline` | `Phase3LM`+`init_model_name_seeded` vs `Phase3BPlusLM`+`init_model_3b_plus_name_seeded` (seed 42) for dense / adaln / direct_ag / clr / srp / umolt | 68/68 shared params bit-identical for **all 6 archs** | ✅ |
| 1b | Init parity vs `3b_dense_6L_adaln` | `Phase3BLoopLM` vs `Phase3BPlusLM` | 82/82 shared tensors identical; 0 orphan keys | ✅ |
| 1c | Cross-codebase ckpt load | `3b_dense_6L_adaln_s42.pt` in 3B class vs 3B+ class | logit diff **0.0** | ✅ |
| 1d | Data RNG parity | `train_3a.get_batch` vs `train_3b_plus.get_batch_np`, both `default_rng(seed+100)`; `micro_split` does not consume RNG | identical streams | ✅ |
| 1e | `val_tokens`/`val_bytes` | all 45 JSONs | 45/45 = `282,624` / `1,143,021` | ✅ |
| 1f | `peak_vram_mib < 3200` | all 45 JSONs | max **2,498.0** (`htpp_loom`). 2 eval-only JSONs record `0.0` (not measured) | ✅ (see L3) |
| 2a | Causal prefix leak (trained ckpts) | 13 ckpts (all 9 required + `srp_1_4x2_1` shifted, `seq_3Lx3`, `htpp_isoflop`, `htpp_umolt`), B=2, T=96, splits at {1, 17, 48, 95} | **0.00e+00 at every split**; future diff 12–30 (model is live) | ✅ |
| 2b | Parallel vs KV-sequential decode | same 13 ckpts, T=96 (3× the harness's T=32) | max **2.86e-5** (`htpp_dense_isoflop`); SRP B·R batched ≤1.62e-5; U-MoLT `j<t` mem-KV 1.24e-5; FLM 2B batched 1.34e-5 | ✅ (<1e-4) |
| 2c | SRP prefix-recompute parity | `m(x[:, :t+1])[:, -1]` vs full forward, every 19th t | ≤1.34e-5 (R=2, R=4, HTPP R=3, shifted) | ✅ |
| 2d | FLM mixture math | `logsumexp_V(log_p_mix)` and a manual `log(π0·p0 + π1·p1)` rebuilt from aux outputs | \|lse\| ≤ 8.7e-6; manual vs model **1.9e-6** | ✅ |
| 2e | AdaLN const-fold (FP32) | `fold_adaln_to_static` on `adaln_s43`, `flm`, `seq`, `htpp_loom` | parallel diff **0.0**, KV ≤2.19e-5 | ✅ |
| 3a | `true_weight_fold_r1` FP32 parity | `3b_dense_6L_adaln_s42` (= `3bp_..._s42`), `3bp_adaln_s43`, `3bp_direct_ag_s42`, B=4, T=128 | 1.10e-5 / 1.34e-5 / 1.76e-5 (report: 6.68e-6 at B=2, T=32) | ⚠️ (L2) |
| 3b | Weight-fold byte accounting | parameter count after folding | **+16,128 FP bias params** (q/k/v 640 + w_gate/w_up 2,048 per layer × 6), 12,604,800 total. This is not "13,824 consts" | ❌ (H2) |
| 3c | Weight-fold vs const-fold PTQ | same ckpt, 16 val batches (32.8k tok) | FP32 identical. W4A8 −0.048 / −0.040 / −0.020, RS1 −0.045 / −0.026 / −0.006 (weight-fold better) | ⚠️ (H2) |
| 4a | Iso-train-FLOP steps | MACs recomputed by hand | 6L↔10L: 1500×59.572/39.518 = **2261.2** ✓. HTPP: 5859×11.922/7.926 = **8811.2** ✓. `lm_head` frac 0.4961 ✓ | ✅ |
| 4b | U-MoLT train/infer MACs | by hand | train fwd 26.93M = 2.045× dense ✓; infer blocks 15.63M ✓; KV 6,144 B ✓; HTPP 16.25M train MAC, 1.363× isoflop GMAC ✓ | ✅ |
| 4c | FLM MACs / KV | by hand | KV 9 layers = 4,608 B = seq R=3 ✓; total 21.41 vs 18.19M (+17.7%) ✓; **train GMAC 789.2 vs 670.5 (+17.7%)** | ✅ (M3) |
| 4d | FLM hardest-10% NLL, 3 anchors | full val per-token NLL, 3a_baseline / seq / flm × 3 seeds | base-anchored **9.3212 vs 9.3234, p=0.8217** ✓; seq-anchored −0.2989 (p=0.0010) ✓; flm-anchored **+0.3032 (p=0.0003)** ✓ | ✅ (but see M3) |
| 5 | Means, SDs, paired t, Holm (A m=12, B m=4, pooled m=16), FP32 + W4A8 | recomputed from raw JSONs with my own Holm | **All 16 Δ, raw p and Holm p match** the report and summary JSON to the printed precision | ✅ |
| 5b | Train pool size | `len(train.bin)` | **40,000,000** tokens → 1.20 passes (isotok, LOOM, SRP) vs **1.80 passes** (isoflop) | ✅ (M5) |

---

## 2. Ranked Findings

### HIGH

**H1 — The Exp 3B+.4 "LOOM beats iso-FLOP dense on ALL THREE 4-bit PTQ schemes" headline and the "looping = quantization-friendly regularizer" mechanism are not supported.**
- **The significance tests fail.** The pre-registered W4A8 test for H4.3 gives Δ = −1.127, **raw p = 0.091, Holm p = 0.273**. RS1 gives Δ = −0.395, p = 0.228. Only E8 reaches raw p = 0.038, and that test is unadjusted and not pre-registered. In FP32, LOOM **loses to iso-FLOP dense on 3/3 seeds** (+0.202). Per-seed W4A8 for iso-FLOP dense is noisy (50.549 / 49.646 / 50.414, SD 0.48).
- **The report's own arms contradict the mechanism.** The W4A8−FP32 gaps are: iso-tok dense **5.159**, LOOM **4.940**, SRP **5.629**, iso-FLOP dense **6.269**.
  - The gap tracks *training tokens*, not weight sharing. The unlooped iso-tok dense model reduces the gap by −1.110 vs iso-FLOP (p = 0.097), almost the same as LOOM's −1.329 (p = 0.092).
  - SRP is also weight-shared looping, yet its gap is **+0.47 larger** than unlooped iso-tok dense.
  - The parsimonious reading is "shorter training gives a less quantization-fragile checkpoint". That is available to dense models for free (fewer steps, QAT, or picking an earlier checkpoint).
- **AdaLN confounds the comparison.** `htpp_loom_4Lx2_adaln` carries per-loop folded AdaLN affine+gate constants. The dense controls do not. At d=384, `R=1` AdaLN alone moved W4A8 by −0.281. No `dense_4L + adaln_r1` iso-FLOP control exists, so looping and affine+gate cannot be separated.
- **Fix:** downgrade the `PHASE3_NOTES.md` line "LOOM+AdaLN … now High-TPP + W4A8 validated!" to "FP32 tie (loses 3/3 seeds), W4A8 directional and not significant". Remove "BEATS … ALL THREE PTQ schemes" and the regularizer mechanism from §1.2 and §4.2 of the report.

**H2 — `R=1` folded affine+gate `PROMOTE / PROMOTE` is over-stated, and wrong for Target B as evidenced.**
- **The statistics are fragile.** Only `direct_ag` clears Holm, at **p_holm = 0.0475 within Family A (m=12)**. Under the pooled m=16 correction, which the report computes but shows only for Family B, H0.2 becomes **0.058, not significant**. `adaln` has p_holm = 0.288. **Neither W4A8 effect survives Holm** (0.077 / 0.883).
- **W4A8 degradation gets worse with `direct_ag`, which matters for Target B.** The W4A8−FP32 gap is 1.741 for `direct_ag` vs 1.638 for the baseline, i.e. **+0.103 PPL worse on 3/3 seeds** (+0.080 / +0.090 / +0.140). The W4A8 gain (−0.107) is half the FP32 gain (−0.210). For a W4A8-first ASR target this is a regression signal, not a "free win".
- **The weight-fold byte accounting is incomplete.** `true_weight_fold_r1` creates **16,128 new FP biases** (+0.128% params, 31.5 KB FP16 / 63 KB FP32). They are **excluded from W4 quantization and from A8 activation quantization**: `Phase3QuantLinear` passes `self.bias` straight to `F.linear`, and the shift no longer passes through `quantize_a8_per_token`. The report says "13,824 static constants = 27 KB" and "0 extra" for this export. That is only true for the const-fold, which is **not** latency-neutral (9.22–9.51 ms vs 8.03–8.21 ms GPU, about 1.15×).
- **The claim that folding "improves W4A8 further" is mostly the seed's own gain.** "44.653 vs 45.083, Δ = −0.430" compares the weight-folded s42 to the *baseline* s42. On the *same* checkpoint, const-fold W4A8 = 44.712, so **folding itself contributes only −0.059**. My 32.8k-token CPU subset reproduces −0.02 to −0.05 on 3 ckpts. That gain comes from keeping the shift path in high precision, not from the algebra. s42 is also the best seed: −0.381 vs −0.392 / −0.154.
- **Fix:** Target A `PROMOTE` (cheap default) is acceptable. Target B should be **`CONDITIONAL`** until it is validated on a W4A8 ASR encoder, with the biases quantized or explicitly budgeted.

### MEDIUM

**M1 — "Pre-registered" families were edited after results were known.** The frozen docstring of `run_gate3b_plus.py` lists **11** Family-A tests:
- H1.2–H1.5 were on the *shifted* `3bp_srp_1_4x2_1`.
- H1.4 was on `3bp_srp_1_4x4_1`, a shifted R=4 arm that was **never run**.

The summarizer instead tests the `srp_k1u_*` variants, chosen after the shifted arm lost by +1.94, and adds **H1.5b**. `stage 3bp1_srp_k1u` notes "s42 already done", so the variant was explored before the stage ran. The verdicts are directionally robust because the shifted variant is strictly worse. Still, the "pre-registered" label in the report header and §3 is inaccurate, and the SRP `CONDITIONAL` verdict rests on a post-hoc arm.

**M2 — `3bp_dense_6L_adaln_s42` has mixed provenance.** It is an **eval-only re-score of the Gate 3B checkpoint** `3b_dense_6L_adaln_s42.pt`: `verify_init` skipped, `train_sec = 0`, `peak_vram = 0`. s43 and s44 were trained by `train_3b_plus.py`. I confirmed identical init and identical logits across the two model classes. The schedule, warmup and clip are the same in `train_3a` and `train_3b_plus`. However, the H0.1 / H0.3 paired tests still mix two training codebases, and s42 is the best seed. `true_weight_fold_r1` (`analyze_gate3b_plus.py:137`) also runs on that 3B ckpt, so "verified on `3bp_dense_6L_adaln_s42`" means verified on a Gate 3B artifact.

**M3 — Final-Loop Mixtures: the "exact tie" was bought with +17.7% FLOPs, and the oracle headroom is not real headroom.**
- **Not iso-compute.** FLM used **789.2 vs 670.5 train GMAC (+17.7%)** and **+17.7% inference MACs** (2× `lm_head`) to *tie* seq R=3 (+0.083, FLM wins 1/3 seeds). The comparison is iso-block, not iso-compute.
- **The "−17.1% oracle" is not achievable.** It is `exp(mean(min(nll0, nll1)))`, a hindsight min-of-two that **selects using the target token**. No causal router can reach it, and any two noisy predictors show such a gap. "Mixture beats both branches (45.5 vs 51.4 / 49.6)" is also trivial, because neither branch was trained to stand alone.
- **The anchored-NLL result is not reproducible from the repo.** I reproduced the 3a-anchored hardest-10% claim exactly (9.3212 vs 9.3234, p = 0.822; reverse anchor +0.303). But **no committed code or artifact produces it**: `analysis_gate3b_plus.json` stores only the biased seq-anchored −0.299 (p = 0.001).
- **The latency comparator is arguably wrong.** FLM runs 2 serial stages, like R=2. Against Gate 3B `loom_3Lx2_adaln` (45.737, 9.64 ms GPU; cross-gate, unpaired), FLM is about −0.22 PPL at about +7% latency, not a 1.39× speedup at equal quality.
- **My verdict:** Target A **DROP (revisit)**, not `CONDITIONAL`.

**M4 — SRP depth and latency claims are B=1, launch-bound measurements.**
- **"Effective layers" overstates depth.** For k≥2, loop k at token t sees only `s_{k-1}[t-1]` (verified in both `forward` and `forward_kv_sequential`). The *serial depth on the current token's own state* is therefore prelude + 1 core pass + coda: 6 layers for `1+4×R+1`, and **4 layers for HTPP `1+2×3+1`, the same as dense 4L**. "18 eff layers for +1.8% latency" and "2.08× faster than LOOM" reflect that SRP has the same serial depth as dense, measured at batch=1 in eager PyTorch, where the GTX 1650 and CPU are kernel-launch bound.
- **Throughput would not be flat.** Serving throughput at large batch would scale with the R× core MACs.
- **CPU latency is single-seed.**
- **HTPP SRP also loses FP32 to iso-FLOP dense on 3/3 seeds** (+0.291, raw p = 0.035, Holm 0.069).

**M5 — The HTPP regime does not transfer cleanly to ≤500M models.**
- **The head dominates.** At d=160 / V=8192, `lm_head` is **49.6%** of dense MACs and the embedding is **53% of params**. Total-param TPP is **19.4**, not 41–62.
- **Looping is unusually cheap here.** Looping doubles only the non-head half, so 8 effective layers cost **1.50×** FLOPs here vs about **1.8–1.95×** in a ≤500M LM (head ≈5–20%). That makes the iso-FLOP bar unusually lenient for looped arms.
- **Data repetition is untested.** Iso-FLOP dense sees **1.80 vs 1.20 passes** over the 40M-token pool (random-offset sampling with replacement). That is mild for FP32, but whether repetition inflates W4 fragility (part of H1's gap) is untested.

### LOW

- **L1 — KV parity is quoted at T=32 only.** "≤1.91e-5" holds at T=32. At T=96 I measure up to **2.86e-5**. That is still well under 1e-4, but quote a bound at T=`seq_len`.
- **L2 — Weight-fold FP32 diff depends on input size.** 6.68e-6 was measured at (2, 32). At (4, 128) I get 1.10–1.76e-5, which breaks the stated "< 1e-5" FP32 bar. Val PPL is identical to 3 decimals, so this is FP rounding (biases computed as `W @ sh`), not an algebra bug.
- **L3 — Integrity aggregates include 2 eval-only JSONs.** `baseline_ref_s42` and `adaln_s42` have `peak_vram = 0` and skipped init checks. "0 init mismatches across 45 JSONs" therefore really covers 43.
- **L4 — Some prose cites raw p as if significant.** "SRP loses to CLR (p = 0.0066)" has Holm 0.053. "direct_ag W4A8 p = 0.0086" has Holm 0.077. "SRP loses to 6L (p = 0.014)" has Holm 0.098.
- **L5 — "Exact same depth-rebalancing profile across all 3 seeds" is too strong.** The 3-seed means (+16–22% g1 at L3–L5, −6–13% g2 at L0–L2) are correct. But the per-seed g1 peak moves between layers: adaln L4 / L3 / L5 (0.399 / 0.306 / 0.252), direct_ag L4 / L3 / L3≈L5.
- **L6 — "CLR beaten on all PTQ metrics by R=1 AdaLN" is a tie.** The differences are 0.003–0.037 PPL, unpaired, and CLR wins FP32. The real DROP reasons are the iso-FLOP loss (+4.74) and 1.7× latency, and those stand.
- **L7 — Disk is counted in FP16 but PTQ is evaluated with FP32 constants.** The FP16 fold diff is 1.18e-3 logits. This is negligible, but evaluate what you ship.
- **L8 — U-MoLT details.** The "iso-FLOP" control (`iso_10L`, 732 GMAC) actually gives U-MoLT **1.36× more** training compute (993 GMAC), which strengthens the DROP. Memory KV for *all* encoder layers is projected from the single final `z1`, not from per-layer loop-1 states, so I cannot verify fidelity against the paper. `0.5·(l1+l2)` halves the weight on the deployed loss. The Loop 2 − Loop 1 gain (−0.313, p = 0.0006) reproduces.
- **L9 — The 2,642-step persistence check is n=1 and cross-gate.** It compares a 3B+ s42 arm against the Gate 3B s42 control, with no test. "−0.87% retained" is s42 vs s42; the 3-seed relative gain at 1,500 steps is −0.71%.

---

## 3. Auditor Dual-Transfer Scorecard

| Mechanism | Report A | **Auditor A** | Report B | **Auditor B** | Auditor rationale |
|---|---|---|---|---|---|
| `R=1` folded affine+gate (`direct_ag` / `adaln_r1`) | PROMOTE | **PROMOTE (low-risk default)** | PROMOTE | **CONDITIONAL** | FP32 Holm-sig only at m=12 (pooled 0.058). W4A8 not Holm-sig. `direct_ag` widens the W4A8 gap +0.10 (3/3). Weight-fold adds 16k unquantized FP biases (H2) |
| LOOM + AdaLN (High-TPP) | CONDITIONAL ("validated") | **CONDITIONAL (weak, not validated)** | CONDITIONAL | **CONDITIONAL (weak)** | FP32 loses 3/3 to iso-FLOP. W4A8 win p_holm = 0.27. The W4 gap tracks tokens, and AdaLN is confounded (H1) |
| OmegaLoop SRP (k=1 unshifted) | CONDITIONAL | **CONDITIONAL (weak)** | DROP | **DROP** ✓ | Loses FP32 3/3 to iso-FLOP at HTPP. Latency edge is B=1 only. Post-hoc arm (M1, M4) |
| OmegaLoop CLR | DROP | **DROP** ✓ | DROP | **DROP** ✓ | +4.74 vs iso-FLOP (Holm 2e-4), 1.7× latency |
| U-MoLT / MoLT-KV | DROP | **DROP** ✓ | DROP | **DROP** ✓ | Null vs 6L. Loses with 1.36× more compute than its "iso-FLOP" control (L8) |
| Final-Loop Mixtures | CONDITIONAL | **DROP (revisit)** | DROP | **DROP** ✓ | Ties seq R=3 at +17.7% train and inference MACs. The oracle uses the target. Only ≈−0.2 PPL vs R=2 at the same 2-stage latency (M3) |

---

## 4. Three Structural Recommendations for Gate 3C (`ParaTTT` + `3:1 NoPE` + MQAR)

1. **Make pre-registration machine-enforced, and make every claim come from an artifact.**
   - Commit a `gate3c_prereg.json` (arms, seeds, comparison pairs, families, primary metric) and record its SHA-256 in `PHASE3_NOTES.md` *before* the first training launch.
   - The summarizer should load pairs **only** from that file, refuse to run on any mismatch, and report one **pooled Holm across all confirmatory tests** (family-wise views only as secondary).
   - Every number in the report must be emitted by committed code into `analysis_gate3c.json`. That includes anchored NLLs, MQAR accuracies and latency tables. Gate 3B+ broke this rule (M3).

2. **Use the right baselines and controls.**
   - Compare ParaTTT and 3:1 NoPE against **(a)** iso-token and **(b)** iso-train-FLOP dense, **both with the promoted `adaln_r1`/`direct_ag` default**. Without that, gains on top of the new default cannot be told apart from rediscovering affine+gate (H1's AdaLN confound).
   - Count ParaTTT inner-loop update FLOPs in *both* train and inference MACs.
   - Report the PTQ gap (W4A8−FP32) with an iso-token dense control. Never claim a PTQ win without Holm significance.
   - For MQAR, fix the key/value counts and sequence lengths in advance. Report exact-match recall at T = train length and at 2× and 4× extrapolation, which is the reason to test NoPE.

3. **Harden causality, parity and latency testing for the stateful mechanisms.**
   - ParaTTT's fast-weight updates are the most likely place for a leak. Run prefix-leak tests at **many split points, including mid-chunk and on chunk boundaries**, with T = `seq_len` (256) and beyond.
   - Check that a chunk's inner gradient never uses targets at positions ≥ t.
   - Check KV and fast-weight-state decode parity at T = 256, not 32.
   - For the 3:1 NoPE interleave, check parity across positions beyond the RoPE training range.
   - Benchmark decode at **B=1 and B=32/64** (throughput, not only launch-bound latency), on GPU and CPU, across 3 seeds. This avoids SRP-style "flat latency" artifacts (M4).
