# Independent Adversarial Audit — Phase 3, Gate 3D (`math-for-llms`)

**Auditor scope:** read-only, CPU-only (`PYTORCH_ENABLE_MPS_FALLBACK=0`, `device='cpu'`, `map_location='cpu'`). I wrote nothing inside the repo except this file; all scratch scripts live in `/tmp/audit_3d/`. I re-derived every check below independently from `models_3d.py`, `train_3d.py`, `run_gate3d.py`, `analyze_gate3d.py`, `gate3d_prereg.json`, the 50 raw `3d_*.json` files, the 2 real trained checkpoints in `ckpts/`, and `scratch_nlls/`. I did not trust `summary_gate3d.json`, `analysis_gate3d.json`, or the prose.

---

## Overall Verdict: **PASS WITH CAVEATS**

The Gate 3D harness, pre-registration discipline, causality, streaming decode parity, row-local quantization, MAC/iso-FLOP math, and all 13 pre-registered `summary_gate3d.json` statistics reproduce **exactly** (0 mismatches across 39 confirmatory runs and all Holm p-values). This is a major methodological upgrade over Gate 3B+, and the core Target A signal for `DeepSeek Engram` + `HashTrace` is genuinely strong and statistically robust.

**Several interpretation, accounting, and generalization caveats must qualify the transfer claims before Gate 3F builds on them:**
1. **Total deployed bytes (`2.5×`–`6.9×` baseline, up to `6.9×` `12L` dense) are obscured by "active-param" framing, and the High-TPP `4L` vs `6L`/`12L` headline is an apples-to-oranges comparison** (`19.34M` total params, `3.9×` training tokens, `49.6%` `lm_head` MAC share, and `278,528` vs `282,624` val tokens) (H1).
2. **Engram degrades `11.3%` of validation tokens (`ng2_unseen_0` + omitted `ng2_rare_1_5`), worsens on real unseen 2-grams as tables grow (`large` `p=0.043`; High-TPP `+0.101` nats, `p=0.011`), and delivers zero gain on unseen 3-grams at High-TPP** — exposing a real OOD generalization risk and disproving the report's collision-only explanation (H2).
3. **`engram_lr=1e-2` (locked from a 200-step pilot) is suboptimal at 1,500 steps (`3e-3` beats it by `-0.223` PPL on `s42`), eager decode overhead is `1.45×`–`1.65×` with FP32 unified-memory benchmarks that omit INT4/INT8 dequant and PCIe transfer, "super-additivity" with `direct_ag` is not statistically significant (`p=0.282`), and `GATE3D_REPORT.md` / `results_3d.tsv` contain concrete numeric errors** (`"53% lower"` NLL instead of `34.7%` lower; 6/18 wrong `vram_mib` rows in `results_3d.tsv`) (M1–M4, L1).

---

## 1. Independently Verified Checks

| # | Check | Method (CPU-only, independent scripts) | Result | Status |
|---|---|---|---|---|
| 1a | Pre-registration SHA-256 & lock timing | Recomputed SHA-256 of `gate3d_prereg.json`; cross-checked all 5 files + file mtimes | `700cfc2d01b5...8831e` exact match in report, summary, analysis, `run_gate3d.py` (prefix12 in snippet); locked `558s` before first run (`3d_mps_baseline_s42`) | ✅ |
| 1b | Confirmatory pair & config integrity | Diffed all 13 prereg pairs vs `summary_gate3d.json`; verified all 39 confirmatory run JSON configs & optimizer recipes | **13/13** exact ordered pair match; **0** config or optimizer mismatches | ✅ |
| 2a | Init parity vs 3A (`Phase3LM`) & 3B+ (`direct_ag`) | CPU seed 42 `state_dict` & step-0 logit comparison | `68/68` vs 3A (`0` mis, logit diff `0.0e+00`); `74/74` vs 3B+ (`0` mis, with & without Engram) | ✅ |
| 2b | Step-0 `out_scale=0` parity | `direct_ag`, `narrow`, `wide`, `narrow+ag` vs baseline on `(2, 256)` CPU | **`0.000e+00`** max logit diff for all 4 configs | ✅ |
| 2c | Optimizer routing (`make_hybrid_muon_3d`) | Inspected all param groups & `HybridMuon.step()` effective WD (`ndim >= 2`) | 42 backbone 2D -> Muon (`0.025, wd=0.05`); `tok_emb`+`direct_ag`(2D)+1D -> AdamW (`3e-3`); 8 tables -> AdamW (`1e-2, wd=0.0`, **dense grads!**); `w_k`/`w_v`/`conv_weight`(3D) -> AdamW (`3e-3, wd=0.05`); 1D scales/biases -> `wd=0.0` | ✅ (see M2) |
| 3a | Trained ckpt strict causality (`T=256`) | `3d_mps_baseline_s42.pt` & `3d_engram_narrow_s42.pt` on CPU, splits `{1,2,3,4,5,17,64,128,255}` + single-tok boundary perturbations at `t=1,2,3,4` | **`0.000e+00`** max prefix leak at every split & boundary; future diff `7.21–24.86` (model live) | ✅ |
| 3b | Trained ckpt streaming decode parity (`T=256`) | Parallel vs `forward_kv_sequential` (normal & `cpu_offload_tables=True`) on CPU | FP32: `1.72e-5` (base), **`1.62e-5`** (narrow, both normal & offload; `0.0e+00` between them). W4A8: `0.17–0.36` max logit diff due to `round()` jitter (top-1 match `100.0%` narrow, `99.2%` base) | ✅ (see L4) |
| 3c | Row-local INT8 & INT4 table quant parity | All 8 real trained tables in `3d_engram_narrow_s42.pt` on real `val.bin` tokens | **16/16** (`8 tabs × {INT8, INT4}`) bit-identical (`torch.equal == True`); table SNR `45.9 dB` (INT8) / `20.7–20.8 dB` (INT4) | ✅ |
| 3d | Trained ckpt `On−Off` & `.npy` provenance | 16-batch (`65,536`-tok) CPU `val.bin` subset vs `scratch_nlls/*.npy` | Max NLL diff `≤2.38e-5`; subset `On−Off = -11.833` PPL (`37.703` vs `49.535`), `W4R8 = 38.929`, `W4All = 38.938` (`+0.008`) | ✅ |
| 3e | `_finalize_hash31` collision distribution | All `116,151` unique `val.bin` 2-grams & `209,838` unique 3-grams across `M ∈ {16k, 65k, 262k}` | Matches Poisson occupancy within `0.16%`; `chi2_p = 0.11–0.92` (uniform). `1,344,637` trained 2-grams fill `99.39%–100%` of rows -> **`99.52%` unseen val 2-grams still collide even at `M=262k`** | ✅ (see H2) |
| 4a | From-scratch params, MACs, bytes & iso-FLOP | Recomputed by hand in Python (no imports from `models_3d.py`) | Params (incl. `q_norm`/`k_norm`), MACs (`+1.522%`, `+5.999%`, `+3.161%`), iso-steps (`1523`, `1590`, `6044`), RAM (`17/9`, `16.25/8.25`, `68/36 MiB`), KV (`3072 B/tok`) & state (`4616 B/seq`) match exactly. Note non-head HTPP MAC overhead is **`+6.27%`** (`6,227` st) | ✅ (see H1, L5) |
| 4b | `val_tokens`/`val_bytes` across 50 JSONs | Direct scan of all 50 raw `3d_*.json` + Family A `.npy` tail check | 32 runs (Fam A + exp) = `282,624 / 1,143,021`; 18 runs (Fam B + C, `bs=32`) = `278,528 / 1,126,737` (dropped `4,096` tail shifts PPL **`-0.030` to `-0.041`**) | ⚠️ (see H1, L5) |
| 5a | All 3-seed means, SDs, paired t & Holm | Re-derived directly from 50 raw JSONs (FP32, BPB, `W4A8+RAM8`, `W4A8-all`, Fam C, 32k facts) | **0 mismatches** vs `summary_gate3d.json` & `analysis_gate3d.json` (including `W4A8-all` Holm: 10/11 sig, `H1.4` `0.0548`, `H0.1` `0.240`). Note `NaN` sort fragility in `holm_bonferroni_exact` | ✅ (see L3) |
| 5b | Report / TSV / Snippet numeric audit | Line-by-line diff against raw JSONs | **2 concrete errors:** `"53% lower fact NLL"` in report & TSV should be **`34.7%` lower** (M4); **6/18 `vram_mib` values** in `results_3d.tsv` do not match raw JSONs (L1) | ❌ (M4, L1) |
| 6 | LOSO `hard10%` & seen-vs-unseen N-grams | Rebuilt exact non-overlapping `train.bin` counts & LOSO masks from `scratch_nlls/*.npy` | LOSO `hard10%` matches exactly (`-0.0496, p=0.0075`), but reverse-anchor is `+0.0089 (p=0.148)`. `ng2_rare_1_5` (`+0.0110, p=0.016`) omitted from §4.1; HTPP `ng2_unseen_0` is **`+0.1008 (p=0.011)`** | ⚠️ (see H2, L5) |

---

## 2. Ranked Findings

### HIGH

**H1 — Total deployed footprint (`2.5×`–`6.9×` baseline) is buried behind "active params", and the High-TPP `4L` vs `6L`/`12L` comparison is apples-to-oranges.**
- **Total bytes vs dense baselines:** Counting real deployed storage (`backbone_w4` + external table RAM with FP16 scales):
  - `3d_engram_narrow` (`29.57M` total = `2.35×` baseline) requires **`23.29 MiB` (`W4+RAM8`) or `15.29 MiB` (`W4+RAM4`)** — **`2.47×`–`3.76×` the `6.19 MiB` `6L` baseline**, and **`1.41×`–`2.15×` larger than the `10.83 MiB` `12L` dense model (`22.03M`)**.
  - `3d_engram_large` (`79.90M` total = `6.35×` baseline, `3.63×` `12L` dense) requires **`74.29 MiB` (`W4+RAM8`) or `42.29 MiB` (`W4+RAM4`)** — **`3.90×`–`6.86×` the total bytes of `12L` dense** to capture `89.1%` of the `6L → 12L` FP32 gap. That is an explicit **RAM/storage-for-FLOPs trade**, not a parameter-free gain. On memory- or bundle-capped edge devices (mobile phones, `bemtevi v2`'s `45–60 MiB` ONNX cap), `narrow` INT4 (`9.0 MiB`) already eats `15–20%` of the entire package budget.
- **High-TPP `4L` vs `6L`/`12L` headline over-claim:** §1 bullet 5 states `3d_htpp_engram_narrow` (`39.736`) beats `12.59M` `6L` (`43.549`) and `22.03M` `12L` dense (`40.620`) "at `~1/5×`–`1/9×` the active compute". Three major confounds make that comparison invalid:
  1. **Total parameters are `7.8×` larger than `4L` dense and nearly equal to `12L` dense:** `3d_htpp_engram_narrow` has **`19.34M` total params** (`10.26 MiB` W4+RAM4 / `18.26 MiB` W4+RAM8 vs `1.22 MiB` for `4L` dense and `10.83 MiB` for `12L` dense).
  2. **`3.9×` more training tokens:** Family B trained on **`48.0M` tokens (`1.20` passes)** vs `12.29M` tokens (`0.31` passes) for `6L` and `12L` dense.
  3. **`lm_head` dominates `49.61%` of `4L d=160` MACs** (exact same Gate 3B+ M5 confound). Excluding `lm_head`, Engram adds **`+6.27%` active MACs (`6,227` iso-steps)** rather than `+3.16%` (`6,044` steps), making the iso-FLOP bar ~2× more lenient than at ≤500M scale where `lm_head` is 5–20%. On top of this, `bs=32` eval dropped the final `4,096` val tokens (`278,528` vs `282,624`), shifting PPL down by **`-0.030` to `-0.041`**.
- **Fix:** Always report **total deployed MiB (`backbone + ext RAM`)** alongside active params in headline tables; strike the `htpp_engram_narrow` vs `6L`/`12L` dense comparison from §1 and `results_3d.tsv`; note the `lm_head = 49.6%` non-head MAC ratio (`+6.27%`).

**H2 — Unseen and rare 2-grams degrade (`11.3%` of `val.bin`), worsen with larger tables and High-TPP, and contradict the report's collision-only explanation.**
- **Omitted regression bucket (`ng2_rare_1_5`):** §4.1 jumps from `2g_unseen` directly to `2g_freq >50`, omitting `ng2_rare_1_5` (`6.80%` of `val.bin`), where `3d_engram_narrow` **significantly degrades NLL (`+0.0110` nats, `p = 0.0162`)**. Combined with `ng2_unseen_0` (`4.47%`), **`11.27%` of validation tokens get worse**.
- **`t=0` PAD contamination masked true unseen-2g harm:** `build_val_ngram_train_counts` prepends `PAD=8192` at `t=0`, classifying all `1,104` `t=0` positions (`0.39%`) as `ng2_unseen_0`. On true `t > 0` unseen 2-grams (`11,527` tokens, `4.08%`), `engram_narrow` degrades `+0.0224` (`p = 0.084`) and **`3d_engram_large` degrades `+0.0418` nats (`p = 0.0425`, statistically significant)**.
- **High-TPP amplifies the unseen-2g regression `5×` and shows zero gain on unseen 3-grams:** Independently auditing Family B's `scratch_nlls` (absent from `analysis_gate3d.json`) shows `3d_htpp_engram_narrow` vs `isoflop` degrades **`ng2_unseen_0` by `+0.1008` nats (`+10.6%` PPL, `p = 0.0112`)** and `ng2_rare_1_5` by `+0.0265` (`p = 0.0579`), while achieving **`+0.0004` nats (`p = 0.914`) — literally zero gain — on the `27.97%` of tokens with unseen 3-grams**.
- **Mechanism is sharper offloaded rows, not merely "more collisions":** If collisions alone caused `ng2_unseen` harm, `4×` more rows (`large`) should reduce it; instead, `large` **doubles** the penalty (`+0.0418` vs `+0.0224` `narrow` vs `+0.0060` `wide`). Our `train.bin` hash audit explains why: 1,500 training steps cover **`1,344,637` unique 2-grams**, so even at `M = 262,144`, **`99.52%` of unseen val 2-grams still collide with a trained row** (avg `5.22` trained 2-grams/bucket vs `20.57` `narrow` vs `82.26` `wide`). In `large`, rows are sharper and the backbone offloads more capacity (`On−Off = -18.48`, `gate_mean = 0.70`), so an unseen 2-gram landing on a sharp wrong-2-gram vector hurts *more* than landing on a washed-out 82-way average (`wide`, `gate_mean = 0.48`).
- **Generalization risk:** WikiText-103 `val.bin` is strictly in-domain (`72.7%` freq 2-grams, `72.0%` seen 3-grams). On OOD text, code, or novel phrasing where unseen N-grams dominate, Engram's net gain will compress substantially and could regress on rare-bigram tokens unless gating or table regularization improves.
- **Fix:** Add `ng2_rare_1_5` and the Family B bucket table to §4.1; correct the `large` `ng2_unseen` explanation; make an OOD perplexity / domain-shift evaluation mandatory in Gate 3F.

---

### MEDIUM

**M1 — `engram_lr = 1e-2` was locked from an under-converged 200-step pilot and may partially confound `HashTrace` (`narrow` vs `wide`).**
- At 1,500 steps (`s42`), exploratory `engram_lr = 3e-3` beats pre-registered `1e-2` by **`-0.223` PPL FP32** (`41.490` vs `41.713`) and `-0.163` W4+RAM8 (`42.855` vs `43.018`), with `3.3×` smaller table RMS (`0.066` vs `0.218`) and stronger `On−Off` (`-14.82` vs `-13.03`) — and was already ahead at step 500 (`74.44` vs `75.71`).
- **Confound on `H1.4` (`narrow` vs `wide`):** `wide` receives `4×` more hits per row (`82.3` vs `20.6` trained 2-grams/row) across `4×` wider vectors (`d_tab = 128`), making it more vulnerable to an oversized table LR: `wide`'s `L1_tab_rms` hit `0.249` while the model actively suppressed it (`gate_bias = -0.242`, `gate_mean = 0.48` vs `0.65`, `out_scale_rms = 0.573` vs `0.871`). `H1.4` also misses Holm under `W4A8+RAM8` (`p_holm_lm = 0.0538`) and `W4A8-all` (`0.0548`). While collision reduction strongly favors `narrow`, `wide` was never re-checked at `lr = 3e-3`. Note also that on `s42`, `lr = 3e-3` worsens `ng2_unseen_real` (`+0.0370` vs `+0.0165`), trading slightly higher unseen-2g penalty for stronger overall fit.

**M2 — Decode latency (`1.45×`–`1.65×` B=1, `-30%` to `-36%` B=32), FP32 unified-memory offload benchmarks, and dense AdamW table training limit deployment conclusions.**
- **Significant wall-clock slowdown:** `engram_narrow` slows B=1 MPS by **`1.45×`** (`1.802` vs `1.242 ms`), B=1 CPU by **`1.18×`** (`1.504` vs `1.276 ms`), and cuts B=32 throughput **`-30%`** (`15.2k` vs `21.7k tok/s`). Adding `direct_ag` (`narrow_plus_ag`) degrades B=1 MPS to **`1.65×` (`2.048 ms`)** and B=32 by **`-36%` (`13.9k tok/s`)**, and **`cpu_b1` was never benchmarked for `narrow_plus_ag`**.
- **Offload benchmark omits quantization AND PCIe:** `benchmark_decode_3d` runs with `quant_override=None` (FP32 CPU tables), skipping INT8/INT4 per-row dequantization cost on CPU. Worse, Apple M4 Pro uses **unified memory**, so "CPU host-RAM offload" measures same-DRAM transfer, not PCIe latency; `models_3d.py` does **not** implement the async Layer-0 prefetch pipeline needed on discrete GPUs (e.g., GTX 1650).
- **Dense AdamW over 67M table params during training:** `nn.Embedding` uses default `sparse=False`, so `HybridMuon.step()` executes **dense AdamW over all `16.78M`–`67.11M` table weights every step** — decaying second moments `v` on untouched rare-N-gram rows, slowing `large` training `-17%`, and pushing MPS driver memory to **`3,225`–`3,337 MiB`** (above the GTX 1650 `3,200 MiB` budget).

**M3 — "Super-additive composition" (`Engram + direct_ag`) is not statistically supported (`p = 0.282`), and standalone `direct_ag` still widens the W4A8 gap.**
- Testing the 3-seed interaction `[(narrow+ag − narrow) − (direct_ag − base)]` directly gives **`-0.029 ± 0.034` PPL (`t = -1.46, p = 0.282`) in FP32** and **`-0.130 ± 0.174` PPL (`t = -1.30, p = 0.325`) in W4A8+RAM8** (sub-additive on `s43`: `+0.019`). The composition is cleanly **additive** (`H1.8` genuinely passes Holm on both FP32 `p_holm_all = 0.0230` and W4A8+RAM8 `p_holm_lm = 0.0413`), not super-additive.
- Standalone `3d_mps_direct_ag` fails W4A8 Holm (`p_holm_lm = 0.240`) and widens `W4A8 − FP32` (`+1.697` vs `+1.623`, `+0.074`), replicating Gate 3B+ H2.

**M4 — Synthetic Entity-Fact Recall (`Family C` & post-hoc `32k`) is structurally tailored to Engram's exact 3-gram key, contains an inverted percentage error, and has non-significant `narrow` vs `wide` accuracy/WT-PPL.**
- **Task tautology:** Every fact `(e1, e2, rel) -> val` is evaluated right after seeing the exact static 3-gram `(e1, e2, rel)` — literally Engram's exact `order=3` lookup key with zero paraphrase or context distance — while comparing `2.48M` dense (`1.17M` non-emb params = `~35` params/fact at 32k) against `19.34M` total-param Engram (`262,144` 3-gram slots). It verifies mechanical table offloading, not factual reasoning.
- **Concrete percentage-direction error:** `GATE3D_REPORT.md` (§1 bullet 6) and `results_3d.tsv` (line 18) both claim `3d_exp_fact32k_engram_narrow` has **`"53% lower fact NLL"`** than `wide` (`0.0618` vs `0.0945`). That is inverted: `0.0618` is **`34.7%` lower** than `0.0945` (`wide` is `+53.1%` *higher* than `narrow`).
- **Non-significant `narrow` vs `wide` differences at 32k:** Paired 3-seed tests between `narrow` and `wide` at 32k fail significance on FP32 accuracy (`+0.039%`, `p = 0.114`), W4A8 accuracy (`+0.302%`, `p = 0.127`), and WikiText PPL (`-71.1`, `p = 0.506`, massive SDs `104–131` because 25% of every sequence is overwritten with random facts; note `_make_mixed_fact_batch`'s docstring also inaccurately says "Mix 80% real WikiText-103"). Only exploratory fact NLL (`p = 0.0116`, unadjusted) separates them.

---

### LOW

- **L1 — 6/18 `vram_mib` entries in `results_3d.tsv` are wrong.** All 6 Family C and 32k-fact rows list `2170 / 2274 / 2274 / 2171 / 3337 / 3337`, whereas the raw JSON maxima are **`2196 / 2202 / 2202 / 2179 / 2186 / 3218`**. Note also that `torch.mps.driver_allocated_memory()` logs *end-of-run* allocation rather than peak (explaining `3d_htpp_engram_narrow_s44 = 2280.8` vs `3336.8 MiB` on s42/s43).
- **L2 — `RS1-CQ4` and `E8-4bit` keep Engram tables in INT8, not 4-bit.** `models_3d.py:quant_ctx()` maps `rs1_cq4` and `e8_4bit` to `engram_table_mode="int8"` (`rs1_cq4_all4` / `e8_4bit_all4` exist in code but were never run). On a 32.8k-tok CPU subset of `3d_engram_narrow_s42`, `rs1_cq4_all4 − rs1_cq4 = +0.024` PPL. Footnote Table 3.1 accordingly.
- **L3 — `holm_bonferroni_exact` (`run_gate3d.py`) has undefined `NaN` sorting behavior.** Python's `sorted()` only preserved correct Holm multipliers because `H3.1`/`H3.2` (`p = NaN`) were placed *last* in `gate3d_prereg.json`; placing a `NaN` test earlier corrupts every subsequent Holm multiplier. Map `NaN → 1.0` explicitly before sorting.
- **L4 — `W4A8` parallel vs streaming decode differs by `0.17–0.36` max logit due to `round()` discontinuity.** Not an Engram bug (`3d_mps_baseline_s42` shows `0.170` max / `0.015` mean diff; `3d_engram_narrow_s42` shows `0.214–0.357` max / `0.0054` mean diff, `100.0%` top-1 argmax match) — caused by `1e-5` FP32 matmul differences flipping `quantize_a8_per_token` integer boundaries.
- **L5 — Relative-nat PTQ gap & minor accounting details.**
  - Checking relative `log(W4 / FP32)` nat degradation removes the exponential PPL-scale bias: at `6L`, `narrow` vs `baseline` is `-0.0054` nats (`p = 0.093`, ns) and `large` vs `baseline` is `-0.0077` (`p = 0.069`, ns; only vs `iso_active` is significant at `p = 0.016`/`0.021`). At High-TPP `4L`, however, the **relative nat gap genuinely shrinks** (`0.0803` vs `0.1075` iso-tok, **`p = 0.00064`**; vs `0.1086` iso-FLOP, `p = 0.0481`; `W4A8-all` vs iso-FLOP is borderline `p = 0.0561`).
  - `build_val_ngram_train_counts` (`analyze_gate3d.py:206`) double-counts 9 chunk-boundary 2-grams across `40M` `train.bin` tokens (0.0000 effect on means).
  - `backbone_w4_mib` prices all `active_params` at `4.125 bpw`, omitting `+0.017` to `+0.036 MiB` of unquantized FP16 1D/`conv`/`direct_ag` params; `engram_state_bytes_per_seq_fp16` counts `tok_hist` as `int32` (`4 B`) while `forward_kv_sequential` allocates `int64`.
  - Reverse-anchoring LOSO `hard10%` on `engram_narrow` gives `+0.0089` (`p = 0.148`), confirming gains track N-gram frequency rather than generic token difficulty.
  - The `3D` vs `3B+` High-TPP `dense_4L_isotok` difference (`45.652` vs `45.704`, `-0.052`) is mostly explained by the `-0.04` tail shift from `278,528` vs `282,624` val tokens.

---

## 3. Auditor Dual-Transfer Scorecard

| Mechanism | Report A | **Auditor A** | Report B | **Auditor B** | Auditor rationale |
|---|---|---|---|---|---|
| `DeepSeek Engram` (L1–L2, `2g+3g`, INT4/INT8 RAM) | PROMOTE (Flagship Default) | **PROMOTE (with RAM-budget & OOD caveats)** | CONDITIONAL (Decoder-only; DROP Encoder) | **CONDITIONAL (weak, Decoder-only; DROP Encoder)** | Real, pre-reg Holm-sig iso-FLOP & W4-all win (`-1.49` to `-2.29` at 6L, `-5.64` HTPP) and real High-TPP W4 nat-gap drop (`p=0.0006`). Downgraded from unqualified hype due to `2.5×`–`6.9×` total bytes (H1), `ng2_unseen/rare` degradation (H2), and `1.45×` eager latency / unified-memory benchmark (M2). |
| `HashTrace` Tall-Narrow Sizing (`4× rows × ¼× width`) | PROMOTE (Mandatory) | **PROMOTE (verify at `lr=3e-3`)** | CONDITIONAL | **CONDITIONAL** ✓ | Beats iso-table-param `wide` (`-0.545`, `ph_all=0.0437`) with `4×` fewer active proj params & `-4.5%` MACs; misses Holm on W4A8 (`0.0538`) and `wide` was un-tuned at `lr=3e-3` (M1). |
| `Engram + R=1 direct_ag` Composition | PROMOTE (Default Pair) | **PROMOTE (additive, not super-additive)** | CONDITIONAL | **CONDITIONAL** ✓ | Beats `narrow` on FP32 (`ph_all=0.023`) & W4A8+RAM8 (`ph_lm=0.041`) and halves `ng2_unseen` penalty, but interaction is ns (`p=0.282`), eager B=1 is `1.65×`, and `cpu_b1` was unmeasured (M2, M3). |
| `Engram Wide` (`16,384×128`) | DROP | **DROP** ✓ | DROP | **DROP** ✓ | Strictly dominated by `narrow` on PPL, active FLOPs, and fact NLL. |

---

## 4. Concrete Recommendations for Gate 3F (Composition & Scale)

1. **Report total deployed bytes & evaluate out-of-domain generalization (fixes H1 & H2):**
   - Put `Total Deployed MiB (W4 Backbone + INT4/INT8 Ext RAM)` in every headline table, and include an **iso-total-byte dense reference** (e.g., `12L` or wider `6L` matching `narrow`'s `15.3 MiB` W4+RAM4) alongside the iso-active-FLOP control.
   - Add an **out-of-domain / unseen-N-gram stress benchmark** (e.g., held-out domain or synthetic entity-paraphrase / novel-bigram eval) and track `ng2_unseen_0` + `ng2_rare_1_5` alongside overall PPL. Test Engram dropout or gate-bias/L1 regularization to suppress unseen-2g collision noise without losing seen-3g memorization.
2. **Re-tune `engram_lr` (`3e-3` vs `1e-2`) and switch tables to true sparse updates (fixes M1 & M2):**
   - Run a 3-seed `engram_lr = 3e-3` sweep at full step count (including a `wide` sanity check) before locking Gate 3F defaults.
   - Replace dense AdamW on `nn.Embedding` with sparse updates (or row-masked momentum/Adagrad/SparseAdam) so scaling to `262k+` rows does not waste `>1 GB` of optimizer state or decay second moments on rare N-grams.
3. **Measure what ships — quantized tables, fused ops, and uniform `val_tokens` (fixes M2, L1–L5):**
   - Benchmark real **INT4/INT8 dequantized** host-RAM lookup (and CPU `B=1` for `narrow+ag`) and implement an async Layer-0 CPU-prefetch prototype if targeting discrete GPUs.
   - Fix `results_3d.tsv` (6 `vram_mib` rows and `"34.7% lower"` fact NLL), fix `holm_bonferroni_exact` to map `NaN → 1.0` before sorting, run `rs1_cq4_all4` / `e8_4bit_all4`, and lock evaluation `batch_size=16` (`282,624` val tokens) uniformly across all families so cross-family comparisons have zero tail-drop bias.
