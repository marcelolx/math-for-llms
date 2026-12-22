# Phase 3 — Gate 3A Detailed Report & Scale-Revisit Playbook

**Scope:** `Recirculation` (`arXiv:2608.17981`), `Latent Feedback` / `LoRM` (`arXiv:2611.20404`), `Block AttnRes` (`arXiv:2603.15031`), `Feedback + Block AttnRes`, and `nanochat` `x0/resid_lambdas` (`HIGH #1`).  
**Companion files:** [PHASE3_NOTES.md](PHASE3_NOTES.md) (compact clean-refresh summary), [results.tsv](results.tsv) (all raw runs), [REVIEW.md](REVIEW.md) (independent read-only Claude audit: `PASS WITH CAVEATS`).  
**Code & raw JSONs:** `src/math_for_llms/phase3/{eval_suite,models_3a,recirculation,train_3a,run_gate3a,verify_3a}.py`, `results/phase3_gate3a/`.

---

## 1. Executive Takeaway: Why Gate 3A Showed No Clean Matched-FLOP Breakthrough at `6L / 12.6M`

Gate 3A's null/negative results do **not** mean the underlying papers are fake — they cleanly expose **three physical regime mismatches** between our `6L / 12.59M / 12.29M-token (U/N ≈ 1.3)` Micro-LM testbed and the regimes where these methods operate, plus **two real engineering/mathematical caveats** we discovered and verified:

1. **Depth mismatch (`L = 6` vs `24L–48L+`):** Depth-rescue mechanisms (`Recirculation`, `Block AttnRes`, and much of `x0_lambdas`) solve PreNorm residual drift and deep-layer basis redundancy that barely exist in a 6-layer QK-Norm + Hybrid Muon stack.
2. **Training-horizon mismatch (`U/N ≈ 1.3` TPP vs `100–400+` TPP):** Our locked 1,500-step run is strongly **token-undertrained** (`12.29M` tokens for `9.44M` non-embedding params). Any mechanism that spends extra training FLOPs per token (`Latent Feedback`: `1.225×` MACs/step) sacrifices `18%` fewer fresh tokens at iso-FLOP — and in an undertrained regime, raw unique token count dominates over extra per-token recurrence.
3. **Evaluation mismatch (`T=256` WikiText PPL vs long-horizon reasoning/state tracking):** Short-window WikiText perplexity rewards local syntax/lexical capacity rather than multi-step belief tracking (where `Recirculation` reported `+21%` GSM8K on Gemma 3).
4. **Two real architectural traps uncovered:**
   - **Tied-embedding scale mismatch (`20×` blowup):** Our tied `N(0, 0.02)` embeddings have `RMS = 0.02–0.07`, whereas `rms_norm(s)` has `RMS = 1.0`. Unscaled `W ~ N(0, 0.02)` injections drown out token `t`, and `x0_resid`'s layer-0 lambdas (`resid[0] + x0[0] ≈ 4.60`) largely act as a learned embedding gain.
   - **Latent Feedback train-vs-decode mismatch (Claude H1):** Training uses 2-pass parallel feedback (`s` from a *feedback-free* pass), whereas `1×` sequential KV-cached decode feeds `s[t-1]` from a *feedback-conditioned* pass — mathematically identical to the parallel `pass-(T+1)` fixed point (verified to `5.55e-17` in float64). When feedback weights grow strong enough to help (`Feedback + Block AttnRes`), this distribution shift erases the gain at `1×` decode.

---

## 2. Locked 3-Seed Results (`42, 43, 44`, Full `282,624`-tok / `1,143,021`-byte `val.bin`)

| Arm | Params | Steps | FP32 PPL | Val BPB | W4A8 PPL | RS1-CQ4 | E8-4bit | ΔPPL vs Ref (paired `p`) | tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `3a_baseline` | 12.589M | 1500 | `43.565 ± 0.092` | `1.34636` | `45.203` | `44.759` | `44.522` | Baseline | 15,895 | 1740 MiB |
| `3a1_recirc` (`s=3,d=1,α=0.05`) | 12.589M | 0 | `43.563 ± 0.094` | `1.34635` | — | — | — | `-0.002 (p=0.317)` | — | 3176 MiB |
| `3a1_recirc` (`s=5,d=1,α=0.15`) | 12.589M | 0 | `43.814 ± 0.101` | `1.34839` | — | — | — | `+0.249 (p=0.005)` KV / `+0.616` self | — | 3176 MiB |
| `3a2_feedback_naive` (`iso_flop`) | 12.736M | 1224 | `89.882 ± 9.133` | `1.60347` | `109.945` | `103.670` | `99.922` | `+46.317 (p=0.013)` | 13,578 | 1774 MiB |
| `3a2_feedback_naive` (`iso_step`) | 12.736M | 1500 | `74.705 ± 6.002` | `1.53797` | `95.265` | `85.199` | `83.359` | `+31.140 (p=0.012)` | 13,516 | 1774 MiB |
| `3a2_feedback_norm` (`iso_flop`) | 12.736M | 1224 | `47.517 ± 0.169` | `1.37733` | `49.177` | `48.774` | `48.493` | `+3.952 (p=0.0014)` | 13,513 | 1774 MiB |
| `3a2_feedback_norm` (`iso_step`) | 12.736M | 1500 | `43.782 ± 0.115` | `1.34813` | `45.543` | `44.944` | `44.765` | `+0.217 (p=0.166)` | 13,496 | 1774 MiB |
| `3a3_x0_resid` | 12.589M | 1500 | `43.438 ± 0.054` | `1.34532` | `45.078` | `44.635` | `44.421` | **`-0.127 (p=0.0419)`**; W4A8 `-0.125 (p=0.0043)` | 15,812 | 1780 MiB |
| `3a3_block_attnres` | 12.593M | 1500 | `43.479 ± 0.153` | `1.34565` | `45.001` | `44.612` | `44.348` | `-0.086 (p=0.568)` | 10,029 | 2436 MiB |
| `3a3_feedback_attnres` (`iso_flop`) | 12.741M | 1220 | `46.294 ± 0.117` | `1.36803` | `47.874` | `47.476` | `47.194` | `+2.729 (p=0.0019)` | 8,603 | 2480 MiB |
| `3a3_feedback_attnres` (`iso_step`) | 12.741M | 1500 | `42.949 ± 0.069` | `1.34128` | `44.573` | `44.050` | `43.878` | `-0.616 (p=0.0161)`* (`pass2` only!) | 8,633 | 2480 MiB |
| `3a2_tpp100_base` (`d=96, 2L, 2ep`) | 0.984M | 4883 | `83.897 ± 0.301` | `1.57973` | — | — | — | Ref (`U=20M, U/N_ne=101.4`) | 119,068 | 1474 MiB |
| `3a2_tpp100_fb` (`iso_flop`) | 0.993M | 4542 | `77.009 ± 1.120` | `1.54916` | — | — | — | `-6.888 (p=0.0053)`** (confounded!) | 108,953 | 1474 MiB |
| `3a2_tpp100_4L_ctrl` (`d=96, 4L, s42`) | 1.181M | 4542 | `63.530` | `1.48056` | — | — | — | **Block-FLOP-matched 4L crushes 2L+FB (`78.24` on s42)** | 104,987 | 1474 MiB |

*\*32k-token sequential decode check (3 seeds):* `3a_baseline = 40.918 ± 0.419`; `3a_feedback_norm = 40.826 (p2) → 40.808 (p3) → 40.811 (seq)` (contractive, no gap); `3a_feedback_attnres = 40.374 (p2) → 41.041 (p3) → 40.947 (seq)` (`Δseq = +0.029, p=0.85` — pass-2 win vanishes at `1×` decode!).  
*\*\*Low-step same-shape control on `d=96, 2L` (s42, 300 steps):* `base = 243.232`, `fb = 247.628` (`+4.40` worse), confirming a real horizon crossover at fixed 2L shape, while `4L` dense (`63.530` PPL at `3.83M` vs `3.33M` train MACs) confirms Claude's H2 finding that `76.2%` `lm_head` MACs let `2L+FB` double block depth at only `7.5%` total-MAC cost.

---

## 3. Mechanistic Root-Cause Analysis by Mechanism

### A. Zero-Retraining `Recirculation` (`arXiv:2608.17981`)
- **What we observed:** Across 55 `(s, d, α ∈ [0.05, 0.25])` configs on frozen `3a_baseline` checkpoints, best KV-refresh `(s=3, d=1, α=0.05)` gave `-0.002` PPL (`p=0.317`, noise). Every `α ≥ 0.10` degraded PPL monotonically (`s=5, d=1, α=0.15`: `+0.249` KV, `+0.616` self). Self-recirculation degraded every tested config.
- **Why it failed here:**
  1. **Shallow 6L representation geometry:** In a 6-layer model, each layer induces a large representational rotation. Without a learned projection `W`, blending `z_s` directly into `z_d` pushes `z_d` off-manifold for frozen downstream weights. By contrast, in 24–48L pretrained models (Gemma 3 1B/4B/12B), middle-to-deep residual streams have high cross-layer cosine alignment, making small norm-matched blends on-manifold.
  2. **No latent reasoning state in WikiText `T=256`:** Recirculation's gains in DeepMind's paper concentrate on multi-step state tracking / reasoning (GSM8K, belief updates), not short-context next-token syntax on a 12.6M LM.
  3. **Prefill penalty:** Serial token-by-token prefill destroys parallel prompt throughput (only decoding can hide the refresh pass via `B=2` batching).
- **When to revisit (Future `1B+` / `24L+` models):** **YES — cheap 10-minute zero-retraining inference test on any frozen `≥1B` (`≥24L`) pretrained/reasoning model** (especially on GSM8K / code / state-tracking / long CoT, where prompts are short relative to generated tokens). Do **not** build it into `≤12L` small LMs or bidirectional ASR encoders.

### B. `Block AttnRes` (`arXiv:2603.15031`)
- **What we observed:** `43.479 ± 0.153` vs `43.565 ± 0.092` (`Δ = -0.086`, `p = 0.568`), `W4A8 = 45.001` (`-0.202`, `p = 0.264`), at `0.63×` training throughput (`10,029` vs `15,895 tok/s`) and `+40%` VRAM (`2436` vs `1740 MiB`).
- **Why it failed here:**
  1. **No PreNorm magnitude snowballing at `L = 6`:** AttnRes fixes variance growth and late-layer dilution over dozens of PreNorm blocks. With only 6 layers + QK-RMSNorm + Hybrid Muon, standard additive residuals already have healthy signal-to-noise across all 6 layers.
  2. **Eager-PyTorch memory overhead at `S = 1` layer/block:** Partitioning 6 layers into 6 blocks (1 layer/block = Full AttnRes limit) stacks up to 7 `(B, T, D)` tensors per sublayer (`12` depth-attentions per forward pass), paying heavy memory-bandwidth overhead for negligible FLOP work.
- **When to revisit (Future `300M–1B+` / `≥24L` models):** **YES — only at `≥24L` depth with true coarse blocking (`N = 6–8` blocks of 3–4 layers each) and `torch.compile` / fused kernels**, where residual snowballing actually bites and memory overhead is amortized across `S = 3–4` layers per block. Skip for `6L–12L` edge models and `bemtevi v2` ONNX ASR.

### C. `Latent Feedback` (`LoRM`, `arXiv:2611.20404`) & `Feedback + Block AttnRes`
- **What we observed:**
  1. **Naive 4-line recipe (`W ~ N(0, 0.02)` + Muon):** Catastrophic failure (`74.71` iso-step, `89.88` iso-FLOP). Root cause: `RMS(tok_emb) = 0.02 → 0.07` vs `RMS(W(rms_norm(s))) = 0.39 → 0.75` (`11×–20×` louder than token `t`), confirmed by 300-step ablation (`fb_zero_frozen = 110.82` exact baseline parity; scale-matched recovered `275.3 → 117.1`).
  2. **Scale-matched fix (`x + rms(x).detach() * W(rms_norm(shift(s)))`, zero-init, AdamW):** Fully stable, contractive (`p2 = 40.826 → p3 = 40.808 → seq = 40.811`), clean PTQ, **but still lost** at `12.59M / U/N ≈ 1.3`: `+3.952` PPL iso-FLOP (`p=0.0014`), `+0.217` iso-step (`p=0.166`).
  3. **High-TPP `d=96, 2L` probe (`U = 20M`, `2 epochs`):** Beat same-shape 2L baseline by `-6.888` PPL (`p=0.0053`, flipping from `+4.40` loss at 300 steps), **but** Claude H2 showed `lm_head = 76.2%` of MACs at `d=96`, and our GPU control proved a block-FLOP-matched `4L` dense baseline (`63.53` PPL) crushes `2L+FB` (`78.24` PPL).
  4. **`Feedback + Block AttnRes`:** Genuine architectural synergy under 2-pass eval (`42.949` vs `43.565`, `-0.616` PPL, `p=0.0161`; `W4A8 = 44.573`) because every layer attends directly to `b_0 = x + fb` — **but** loses `+2.729` iso-FLOP (`p=0.0019`) and **loses the entire win under `1×` sequential decode** (`40.947` vs `40.918` on 32k subset, `p=0.85`) because `1×` decode evaluates the `pass-(T+1)` fixed point while training only saw `pass-2` (Claude H1, verified to `5.55e-17`).
- **When to revisit (Future `100M–1B+` heavily overtrained edge LLMs):** **ONLY IF ALL 4 CONDITIONS HOLD:**
  1. Training is truly **overtrained / data-constrained (`U/N ≥ 100–400` unique TPP, `2–4` epochs)** at fixed width (`d ≥ 512`, so `lm_head` is `< 25%` of MACs) AND verified against a block-FLOP-matched deeper dense control.
  2. **Scale-matched or untied/unit-RMS embeddings** so `W(rms_norm(s))` never drowns out `tok_emb`.
  3. **Train-matched recurrence (fixes H1):** Train with multi-pass / stochastic-K fixed-point rollouts or truncated BPTT so `1×` sequential decode matches training (or explicitly budget `1.77×` two-KV-stream decode).
  4. **Causal LLM only** (incompatible with bidirectional ASR encoders).

### D. `nanochat` `x0_lambdas` + `resid_lambdas` (`HIGH #1`)
- **What we observed:** Only matched-FLOP/param win across all of Gate 3A: `43.438 ± 0.054` vs `43.565 ± 0.092` (`Δ = -0.127`, `p = 0.0419`), **`W4A8 = 45.078` (`Δ = -0.125`, `p = 0.0043`)**, 3/3 seeds beat baseline on FP32, W4A8, RS1-CQ4, and E8-4bit, with `+12` params and `0%` FLOP/speed overhead (`15,812` vs `15,895 tok/s`).
- **Why `CONDITIONAL` instead of `PROMOTE`:**
  1. Fails Holm/Bonferroni multiple-comparison correction across Gate 3A's ~11 tests.
  2. **Collinear layer-0 embedding gain (Claude M2):** Because `h == x0` entering layer 0, `resid_lambdas[0]` and `x0_lambdas[0]` move identically (`2.80 + 1.80 = 4.60×` on all 3 seeds!), acting as a learned `4.6×` input-embedding multiplier on our `std=0.02` tied embeddings. Layers 1–5 do learn a consistent non-trivial pattern (`x0_lambdas[1..5] ≈ [+0.68, +0.43, +0.22, -0.05, -0.32]`), including negative subtraction right before `lm_head`.
- **Action:** Carry into Gate 3B/3F as a zero-cost candidate **explicitly paired against a 1-scalar `emb_scale` control arm** to separate pure embedding gain from true multi-layer `x0` skip value. Works identically for both causal LLMs (`≤500M` and `1B+`) and bidirectional ASR encoders (`bemtevi v2`).

---

## 4. Scale-Conditional Revisit Matrix (Now vs. Future `1B+` Cloud Runs)

| Mechanism | Target A (`≤500M` / `6L` Gate 3A) | Target B (`bemtevi v2` ASR) | Future `1B+` (`≥24L`, `≥100` TPP) Revisit? | Exact Trigger to Revisit |
|---|---|---|---|---|
| `Recirculation` (`2608.17981`) | **DROP** | **DROP** | **YES (inference-only)** | Frozen `≥1B` (`≥24L`) reasoning/chat model; test zero-training on GSM8K/state-tracking |
| `Block AttnRes` (`2603.15031`) | **DROP** | **DROP** | **YES (coarse blocks)** | `≥24L` depth, `N=6–8` coarse blocks (3–4L/block), fused/`torch.compile` kernels |
| `Latent Feedback` (`2611.20404`) | **DROP** | **DROP** | **MAYBE (needs H1 fix)** | True `U/N ≥ 100` multi-epoch run (`d ≥ 512`), norm-matched emb, fixed-point train recurrence, beat deeper dense ctrl |
| `nanochat x0/resid_lambdas` | **CONDITIONAL** | **CONDITIONAL** | **YES (zero-cost default)** | Verify beats 1-scalar `emb_scale` control + survives Holm correction (`≥5` seeds if `|Δ| < 0.5%`) |

---

## 5. Carry-Forward Experimental Guardrails (Adopted for Gates 3B–3F)

1. **Sequential decode = primary metric for any recurrent/looped model:** Never headline parallel `K`-pass PPL when deployment uses `1×` sequential KV-cached decode; verify `max|seq - train_fn|`.
2. **Always include block-FLOP-matched deeper dense controls** (reporting MACs both with and without `lm_head`) alongside iso-param baselines — especially critical for Gate 3B (`Ouro`/`Huginn`/`LOOM`/`InfiLoop`).
3. **Control for tied-embedding scale (`1`-scalar `emb_scale` arm)** whenever testing residual/input-injection architectures (`LOOM`, `InfiLoop`, `x0_resid`).
4. **Use fixed-shape 2×2 designs for TPP claims** (vary only `U` at fixed width/depth) and apply Holm correction across multi-arm gates.
