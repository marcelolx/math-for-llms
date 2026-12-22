# Gate 3A — Independent Read-Only Audit (CPU-only)

Auditor: Claude (Orca worker `task_9f7b8a868a2c`), 2026-12-21. No code, checkpoints or result JSONs were modified.
Scope: `phase3/{eval_suite,models_3a,recirculation,train_3a,run_gate3a}.py` plus all `results/phase3_gate3a/*.json`.

## Verdict: **PASS WITH CAVEATS** (the harness is sound; the headline wins are not)
- **Harness integrity: PASS.** I found no leakage, no init or RNG pairing bug, correct bpb, fair PTQ, and correct iso-FLOP arithmetic.
- **Science: no mechanism earns a clean PROMOTE at 12.59M matched FLOPs.** The two "wins" (feedback_attnres iso-step and tpp100 feedback) are explained by extra compute or by confounds (see H1–H3).
  `x0_resid` is the only matched-FLOP/params win, and it is marginal (M2).

## Independently verified (CPU, float64 tiny models + JSON re-reads)
| Check | Result |
|---|---|
| Name-seeded init parity (6 arm configs, seed 42) | 0 mismatched shared tensors; extras only `resid/x0_lambdas`, `attnres_q_*` (12), `fb_proj` |
| RNG streams | `data_rng=seed+100`, `fb_rng=seed+7777`: Bernoulli draws never touch data; iso-FLOP arms see the same batch prefix |
| Causality with **non-zero** `fb_proj` + `attnres_q_*` (the built-in test is vacuous at zero-init) | prefix leak = 0.0 for pass2, pass3, the training path and `forward_latent_feedback_sequential`, in all FB/AttnRes arms; `shift(s)` gives 0 at t=0 |
| `val_bpb` bytes | table sum 1,143,021 = exact UTF-8 length of decoded 282,624 val tokens; EOS appears 0 times |
| MAC ratios / iso steps | FB 1.2252 → **1224.3**; FB+AttnRes 1.2292 → **1220.3**; tiny FB 1.0750 → **4542.1**; SDPA `T·H·Dh` (=2·½·T) is correct to <0.4% of attn |
| `lm_head` excluded from no_grad pass | yes (`blocks_fwd + 3·(base_fwd+D²)`) |
| PTQ fairness | `tok_emb`/tied head and `fb_proj` (W4 + A8 input) are quantized; 1-D `lambdas`/`attnres_q` stay FP (2.3k params). W4A8/FP32 ratio: base 1.038, fb_norm 1.040, fb_attnres 1.038, attnres 1.035, so no arm is advantaged |
| Recirculation formula & ordering | `α·(‖z_d‖/‖z_s‖)·z_s + (1−α)·z_d`; depth convention (0 = emb, L = last block out); slot t is overwritten for layers ≥ d before t+1 reads it; layers < d are unchanged (identical inputs). α=0 reproduces the parallel logits |
| Block AttnRes | `b0=x0`, `b_{l+1}=Δattn+Δmlp`, MLP input attends `[b0..bl, Δattn]`, zero-init queries, parameter-free RMSNorm keys: matches the paper |

## Findings ranked by severity

**H1 — Latent-Feedback "exact 1× sequential decode" is NOT the trained function.** (HIGH; confirmed numerically)
Training and the reported `val_ppl` use pass 2, where `s` comes from a *feedback-free* pass. `forward_latent_feedback_sequential` instead feeds `s[t-1]` from a *feedback-injected* pass.
I verified that seq-decode equals the parallel **pass-(T+1) fixed point** (max diff 3e-16) and differs from pass2 by up to 1.0 logit.
- A train-matched KV-cached decode needs **two KV streams** (a feedback-free stack and a feedback stack). That costs **1.77×** decode MACs at 12.59M and 1.25× for the tiny model, not the 1.011× in `infer_decode_macs_per_tok`, which is mislabeled.
- Impact on feedback_attnres iso-step (32k subset, 3 seeds): pass2 40.374 → pass3 41.041 → seq 40.947, so the deployable 1× decode is **+1.42%** worse.
  Scaling the full-val pass2 PPL of 42.949 by 1.0142 gives **≈43.56**, about equal to the baseline 43.565. **The −0.616 win disappears at the claimed decode cost.**
- For feedback_norm arms the gap is negligible (40.81 vs 40.81), because `fb_proj_rms ≈ 0.02` keeps the recurrence contractive.

**H2 — The tpp100 "crossover" (−6.89 PPL, p=0.005 iso-FLOP) is confounded and does not show a U/N effect.** (HIGH)
- `lm_head` is **76%** of forward MACs at dim=96 (24% at dim=384). The no_grad feedback pass skips `lm_head`, so "iso-FLOP" removes only 7% of steps while roughly **doubling block compute** (2 → ~4 effective layers).
  A 2-layer, dim-96 model is severely depth-starved, so the most likely cause is depth/compute, not TPP.
- U/N_total = **20.3** (80% of params are the tied embedding). The U/N_ne = 101.4 figure is baseline-only: the FB arm has 206,432 non-emb params (+4.7% from `fb_proj`) → **96.9**.
- There are no same-shape controls: no 3–4 layer dim-96 baseline at equal FLOPs, and no tiny model at low U/N. Shape, depth, TPP and epochs (2.0 vs 1.86) all change together.
  The paper's U/N ≥ 75–100 zone is therefore **not tested**.

**H3 — The feedback_attnres iso-step win is bought with compute.** (HIGH for promotion decisions)
It uses 1.229× train MACs and 0.54× tok/s (8.6k vs 15.9k). At iso-FLOP it **loses +2.73 PPL (p=0.002)**. No 1843-step baseline (same FLOPs as iso-step) was run.
feedback_norm: iso-step +0.22 (p=0.17, null), iso-FLOP +3.95 (p=0.001). **Latent Feedback fails at 12.59M / U/N≈4.**

**M1 — The naive-feedback failure (74.71 ± 6.0 PPL) comes from a scale mismatch, not the method.**
`rms_norm(s)` has unit RMS. With W ~ N(0, 0.02) plus Muon, the injection RMS is about 0.75, against tied N(0, 0.02)-scale embeddings, so x is swamped. Evidence: pass2 ≈ pass1, and seq-decode blows up to 98–119 PPL.
The fix bundles **three** changes (detached-RMS match, zero-init, AdamW on `fb_proj`) with no ablation, so the cause can't be attributed to any one of them.

**M2 — Multiple comparisons and tiny effects.** About 11 paired t-tests at df=2 with no correction. `x0_resid`: −0.127 PPL (−0.29%), p=0.042, with all three seeds negative (−0.08/−0.14/−0.17).
It does not survive Holm/Bonferroni. Its layer-0 `resid_lambdas[0]` and `x0_lambdas[0]` are collinear (h = x0), and their sum is 4.60 on s42. In effect this is a learned **embedding gain**, the same tied-embedding scale issue as M1. → CONDITIONAL at most.

**M3 — Block AttnRes: null and slow.** −0.086 PPL with p=0.57; seed deltas +0.15/−0.11/−0.30; 0.63× tok/s from Python stack/einsum overhead.
The implementation uses one layer per block, which is the "Full AttnRes" limit, not the paper's coarse N-block setting, so the memory/throughput argument is untested. → DROP for now.

**L1 — Recirculation: null to harmful.** Best kv_refresh `s3_d1_a0.05` gives −0.002 PPL (p=0.32); self_recirc is worse at every confirmed config (+0.03 to +0.62).
The (s,d,α) selection used seed-42's first 276 sequences, which are part of the 3-seed confirmation set (selection-on-test). That bias favors Recirculation, so the null result is robust.
The 504× prefill figure is a Python serial-loop artifact. The decode B=2 benchmark uses random KV and ignores layer < d ordering, so its numbers are not meaningful. → DROP.

**L2 — Feedback dropout is drawn per microbatch** (4,096 tokens), not per sequence or token, so a whole optimizer step can be all-feedback or no-feedback. Empirical rate is 0.85. This may deviate from the paper's per-sample p.

**L3 — `verify_strict_causality` has blind spots.** It runs only at init, where `fb_proj` and `attnres_q` are zero (so it checks nothing for norm arms). It never exercises the sequential decode or pass ≥ 3. My non-zero tests (above) cover these gaps.

**L4 — FLOP-matched ≠ time-matched.** The 3× backward factor is a heuristic. Wall-clock ratios: FB 0.85×, AttnRes 0.63×, FB+AttnRes 0.54×.

## Dual-transfer implication (auditor view)
- Recirculation: **DROP**.
- Latent Feedback: **DROP** at ≤ 12.59M dense. It can only be revisited with H1 fixed and an H2-style controlled TPP design.
- Block AttnRes: **DROP / revisit** in its coarse-block form.
- x0/resid_lambdas: **CONDITIONAL**, pending an embedding-gain control.

## Three structural recommendations for Gate 3B (Ouro / Huginn / LOOM / InfiLoop)
1. **Make inference recurrence = training recurrence, and score the decode path as primary.**
   For every looped or feedback arm, report KV-cached sequential decode PPL and true decode MACs (including any second KV stream) as the headline metric. Parallel K-pass is diagnostic only.
   Train with the recurrence you will deploy (truncated-BPTT over the sequential state, or stochastic K with a fixed-point/consistency term). H1 shows a pass2-trained model is evaluated as a pass-∞ model at decode.
2. **Use block-compute-matched dense controls, not just total-FLOP matching.**
   Each loop arm needs (a) a same-params baseline and (b) a deeper unshared baseline with equal *block* FLOPs (lm_head excluded). Report MACs with and without lm_head.
   At small width, lm_head dominates, so "iso-FLOP" quietly gives looped models extra depth (H2). Ouro/Huginn gains must beat "just add layers".
3. **Use factorial designs for known confounds before claiming crossovers.**
   (a) Add a 1-parameter learned embedding-gain / untied-head control arm, since the tied-embedding scale drives M1 and M2 and will bite injection-style loop residuals such as LOOM/InfiLoop. (b) Test TPP with a fixed shape and only U varied (2×2: low/high U × loop on/off).
   (c) Pre-register comparisons and apply Holm correction. Use ≥ 5 seeds when |Δ| < 0.5%.
