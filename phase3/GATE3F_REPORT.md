# Phase 3 — Gate 3F Report & Final Verified Architecture Blueprint (`math-for-llms`)

**Hardware:** Apple M4 Pro MacBook Pro (MPS, 24 GB unified memory, `torch 2.16.0`)  
**Branch:** `gate-3f` (zero conflicts with concurrent Gate 3G on Windows)  
**Pre-Registration:** [`gate3f_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3f/gate3f_prereg.json) — committed **prior to training** at git commit `6d02278980653d6c33e8cd39b2ab8e62cc218551` (`SHA-256: c645a76e0ad3f7602561f45b22c6f65974140b6db063b45275d08410e197ec54`), machine-enforced across **21 hypotheses in 4 families** (exact float64 family-wise & global pooled Holm-Bonferroni, with explicit `NaN → 1.0` guard).  
**Independent Audit:** Completed — [`REVIEW_3F.md`](file:///Users/marcelolx/projects/math-for-llms/phase3/REVIEW_3F.md) (**`PASS WITH CAVEATS`**; all core mathematical, git-provenance, weight-fold, causality, streaming, INT8 host-RAM, uniform-split, and exact float64 Holm invariants reproduced independently on CPU; `H1`, `M1–M3`, `L1–L2` verified and incorporated below).

---

## 1. Executive Summary — Grand Composition Bake-Off Verdict

Gate 3F composed the **three independently promoted orthogonal winners** of Phase 3 (`Gates 3A–3E`; Gate `3E` promoted 0 mechanisms) — **`2:1 Local-SWA64-RoPE + Global-NoPE Gated Attention`** (Gate 3C), **`DeepSeek Engram (L1–L2, 2g+3g) + HashTrace Tall-Narrow`** with **`SparseAdam (lr=3e-3, wd=0.0)`** (Gate 3D), and **`R=1` Algebraically Weight-Folded Per-Layer Affine+Gate (`direct_ag`)** (Gate 3B+) — into one unified next-generation Micro-LM (`Phase3FLM`) and validated it across **39 confirmatory runs** (`3` seeds `42, 43, 44`, uniform **`282,624` val / `323,584` disjoint `test.bin` tokens** across all `6L` and `4L` arms):

1. **18 / 21 pre-registered hypotheses pass BOTH family-wise AND global pooled Holm-Bonferroni (`p_holm_pooled ≤ 0.0192`)** with `0.00` causal prefix leak at `T=256`, `≤ 2.77e-5` streaming KV+SWA+N-gram+host-RAM decode parity, and `≤ 2.62e-5` algebraic weight-fold parity (`direct_ag` folded into `RMSNorm`, `q/k/v/g_proj/w_gate/w_up` biases, and `o_proj/w_down`).
2. **Sub-FLOP Flagship Triple-Stack Champion (`3f_champion`, `12.81M` active / `29.59M` total = `15.34 MiB` W4+RAM4, `0.9988×` base train MACs, `2.91×` smaller 4K KV):**
   - Cuts **`-2.677` FP32 PPL vs `3f_base`** (`40.899 ± 0.081` vs `43.576 ± 0.056`) and **`-2.328` FP32 PPL vs conservative `1,523`-step iso-FLOP dense** (`43.227 ± 0.101`, `p_holm_pooled = 0.00048`), despite using **`-1.631%` FEWER active training MACs** than `3f_dense_isoflop`!
   - Generalizes cleanly zero-shot to disjoint WikiText-103 **`test.bin` (`323,584` tok)**: **`39.586 ± 0.117` vs `42.046 ± 0.039`** (`-2.461` PPL, `p_holm_pooled = 0.0086`).
   - Dominates every zero-shot PTQ regime: **`W4+RAM8 = 42.223`**, **`W4-all` (INT4 tables) = `42.244`** (`-2.638` vs iso-FLOP dense `44.882`, `p_holm_pooled = 0.0086`; weight-folded FP16-bias `wfW4 = 42.228`), **`RS1-CQ4 = 41.867` (`all4 = 41.885`)**, **`E8-4bit = 41.697` (`all4 = 41.715`)** — shrinking relative W4A8 nat degradation from `0.03755` down to `0.03235`!
   - **`3f_champion_large` (`262k×32`, `42.34 MiB` W4+RAM4, `0` extra active FLOPs)** reaches **`40.722 ± 0.055` val / `39.364` test / `41.990` W4+RAM8 (`42.008` W4-all)** — matching locked **`22.03M` `12L` dense W4A8 (`41.987`)** at **`0.57×` active FLOPs**, **`0.58×` active params**, and **`5.81×` smaller 4K KV vs `12L`** (`2.91×` vs `6L`; explicit RAM-for-FLOPs trade at `3.91×` `12L` dense W4 bytes).
3. **Composition Cures Gate 3D's Unseen-2g / Rare-2g OOD Regression (`REVIEW_3D` H2):** Standalone `3f_engram` still degrades real `t > 0` unseen-2g (`+0.0203` val / `+0.0227` test, `p=0.021`) and rare-2g (`+0.0169` / `+0.0234`). Composing `2:1 SWA+NoPE` + `Engram` + `direct_ag` **completely reverses both buckets into net gains** on BOTH `val.bin` (`-0.0132` unseen-2g, `-0.0161` rare-2g, `-0.0327` unseen-3g) AND disjoint `test.bin` (`-0.0200` unseen-2g, `-0.0182` rare-2g, `-0.0342` unseen-3g)!
4. **Gate 3C `REVIEW_3C` M1 Bonus Discovery (`3f_swa_nope_g6`):** Extending the tiny head-wise sigmoid gate `g_proj` from the 2 global layers `[2, 5]` to **all 6 layers `[0..5]`** (`+9.2k` params = `+0.07%`, `0` extra KV) saves an additional **`-0.312` FP32 PPL** (`42.273` vs `42.585`, raw `p=0.0437`, NS Holm `0.131`) AND **`-0.527` W4A8 PPL** (`43.702` vs `44.229`, cutting W4A8 relative nat gap from `0.03787` to `0.03323`). *Audit caveat (`M1`):* `g6` was not yet trained combined with Engram+`direct_ag` (where Engram alone already achieves `0.03207` W4A8 nat gap), so run a 3-seed `3f_champion_g6` verification before locking `g6` over `g2` in Phase 4!
5. **Fixed Zero-Shortcut `Q=4/16` Associative Recall (`MQAR`, Closing `REVIEW_3C` H1):** `3f_mqar_champion` achieves **`100.00%` ID (`T=256`), `100.00%` 2× (`T=512`), and `99.80 ± 0.09%` 4× OOD (`T=1024`, `p_holm_pooled = 5.7e-5`)** with **`0.00%` `key_deranged_old` and `99.78–100.00%` `key_deranged_new`** (`Engram-Off = 99.80%`, proving zero interference between static Engram memory and dynamic in-context associative recall!). *Audit caveat (`H1`):* Because `3f_mqar_base` (`6L` Full-RoPE) did not exit the `1/16` plateau (`6.41%`) ID at `T=256` within 2,000 steps under `AdamW(1e-3)` (with unused `--lr-muon` CLI flag), `H3.2`/`H3.3` reflect combined induction-head sample efficiency + 4× extrapolation rather than pure ID-matched OOD extrapolation.
6. **High-TPP `4L` Data-Saturated Win (`48M` tok, Exact Uniform `282,624` Val Tok):** `3f_htpp_champion` (`40.175 ± 0.255` val, `39.481` test, `43.511` W4-all) crushes conservative non-head-iso-FLOP `6,029`-step `4L` dense (`45.467` / `43.927` / `50.937`) by **`-5.292` FP32 (`p_holm_pooled = 0.0030`)**, **`-7.426` W4-all (`p_holm_pooled = 0.0063`)**, and **`-4.446` test (`p = 0.00023`)** while cutting relative W4 nat degradation from `0.1136` to `0.0798`. *(Honest caveat: at `2.57M` active params + `16.78M` table, `ng2_unseen` still regresses `+0.1240` val / `+0.1297` test nats, `p = 0.003`.)*
7. **Healthy Model Diagnostics, Multimodal Readiness & 4K Decode Trade-offs:** `weight-xray` shows `0.00%` dead SwiGLU units, slightly higher singular-value effective rank (`0.8905` vs `0.8896`, `p=0.028`), and lower mean residual kurtosis (`4.35` vs `8.18`, NS `p=0.219`). Multimodal `[B=4, P=64, D=384]` continuous patches + text tokens pass prefill forward/backward with `0` NaNs, `0.0` causal leak, `0.0` Engram patch bypass, and clean patch gradients (`5.70e-5`; streaming multimodal decode remains Phase 4 work per `M3`). With native `enable_gqa=True` and algebraically weight-folded `direct_ag`, **`3f_champion_folded` decodes `1.60×` FASTER on MPS (`11,007` vs `6,867` tok/s) and `1.49×` FASTER on CPU (`4,824` vs `3,240` tok/s) than `3f_base` at batched `T=4096, B=32`** (`HostRAM-INT8 = 8,858 tok/s`, `1.29×` faster), while **eager single-user `B=1` and short-context `T=256` pay a `1.16×–1.65×` Python dispatch tax** (`1.73` vs `1.19ms` MPS `B=1 @4K`) until Engram gather+conv ops are fused in C++/Metal/ONNX (`M2`).

---

## 2. Pre-Flight Verification & Scientific Integrity (Experiment 3F.0)

All invariants were locked and verified in [`exp_3f0_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3f/exp_3f0_preflight.json) and re-verified on every single trained checkpoint (`30/30` LM+HTPP runs in [`analysis_gate3f.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase3_gate3f/analysis_gate3f.json)):

| Invariant | Pre-Flight (`3F.0`) | Across All 30 Trained Runs | Status |
|---|---|---|---|
| Shared-tensor init parity vs `3A` / `3C` / `3D` | `68/68` (`0.00e+00`) / `72/72` (`0.00e+00`) / `98/98` | `0` mismatches | ✅ |
| Strict causality (`T=256`, splits `{1,3,63,64,65,128,255}`) | `0.00e+00` leak (live non-zero weights) | `max_prefix_leak = 0.00e+00` | ✅ |
| Streaming KV+SWA+N-gram+Conv1d parity (`T=256` / `T=512`) | `2.44e-6` (`T=256`) / `2.41e-6` (`T=512`, 8 wraps) | `max_kv_diff = 2.77e-5` (`< 1e-4`) | ✅ |
| CPU host-RAM offload parity (FP32 & INT8 per-row dequant) | `2.44e-6` FP32 / `0.00e+00` INT8 emb diff | `max_cpu_off_diff = 2.77e-5` | ✅ |
| Algebraic weight-fold parity (`R=1 direct_ag` incl. `g_proj`) | `3.52e-6` FP32 / `6.02e-4` FP16 bias | `max_wf_diff = 2.62e-5` (`< 1e-4`) | ✅ |
| `SparseAdam` untouched-row invariance (`wd=0.0`) | `65,504` untouched rows `max_delta = 0.00e+00` | Used on all Engram runs | ✅ |
| Uniform evaluation split (`eval_batch_size=16`) | `282,624` val / `323,584` test tok | **30/30** exact `282,624` / `1,143,021 B` | ✅ |

---

## 3. Experiment 3F.1 — Full 8-Arm 3-Seed Composition Factorial Bake-Off (`6L, d=384`)

All arms ran on Apple M4 Pro MPS across seeds `42, 43, 44` (`1,500` steps = `12.29M` tokens; `3f_dense_isoflop` ran `1,523` steps = `12.48M` tokens, matching `3f_engram` exactly and giving dense **`+1.658%` MORE train FLOPs** than `3f_champion` and `3f_champion_large`).

### Table 3.1 — Complete 3-Seed LM, PTQ, Disjoint `test.bin`, and Honest Deployed-Footprint Summary

| Arm | Active / Total Params | Deployed W4+R4 / W4+R8 | Train GMACs | 4K KV (FP16) | `val_ppl` (FP32) | `val_bpb` | `W4+RAM8` | `W4-all` (INT4 tab) | `RS1-CQ4` (`all4`) | `E8-4bit` (`all4`) | Disjoint `test.bin` | `On−Off` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `3f_base` | `12.59M / 12.59M` | `6.20 / 6.20 MiB` | `485.6k` | `12,288 KiB` | `43.576 ± 0.056` | `1.34645` | `45.234` | — | `44.783` | `44.558` | `42.046 ± 0.039` | — |
| `3f_dense_isoflop` (`1523`st) | `12.59M / 12.59M` | `6.20 / 6.20 MiB` | `493.0k` | `12,288 KiB` | `43.227 ± 0.101` | `1.34358` | `44.882` | — | `44.385` | `44.186` | `41.828 ± 0.065` | — |
| `3f_swa_nope` (`g2`) | `12.59M / 12.59M` | `6.20 / 6.20 MiB` | `477.6k` | `4,224 KiB` | `42.585 ± 0.125` | `1.33824` | `44.229` | — | `43.778` | `43.555` | `41.061 ± 0.097` | — |
| `3f_swa_nope_g6` (`all 6L`) | `12.60M / 12.60M` | `6.21 / 6.21 MiB` | `478.0k` | `4,224 KiB` | `42.273 ± 0.145` | `1.33562` | `43.702` | — | `43.349` | `43.128` | `40.819 ± 0.214` | — |
| `3f_engram` (`65k×32`) | `12.79M / 29.57M` | `15.31 / 23.31 MiB` | `493.0k` | `12,293 KiB` | `41.919 ± 0.112` | `1.33262` | `43.266` | `43.285` | `42.955` (`42.974`) | `42.741` (`42.760`) | `40.554 ± 0.031` | `-11.95` |
| `3f_swa_engram` | `12.80M / 29.57M` | `15.31 / 23.31 MiB` | `485.0k` | `4,229 KiB` | `41.070 ± 0.108` | `1.32532` | `42.389` | `42.408` | `42.038` (`42.056`) | `41.840` (`41.857`) | `39.674 ± 0.076` | `-11.30` |
| **`3f_champion`** | **`12.81M / 29.59M`** | **`15.34 / 23.34 MiB`** | **`485.0k`** | **`4,229 KiB`** | **`40.899 ± 0.081`** | **`1.32384`** | **`42.223`** | **`42.244`** | **`41.867` (`41.885`)** | **`41.697` (`41.715`)** | **`39.586 ± 0.117`** | **`-11.38`** |
| **`3f_champion_large`** | **`12.81M / 79.92M`** | **`42.34 / 74.34 MiB`** | **`485.0k`** | **`4,229 KiB`** | **`40.722 ± 0.055`** | **`1.32228`** | **`41.990`** | **`42.008`** | **`41.717` (`41.732`)** | **`41.515` (`41.531`)** | **`39.364 ± 0.088`** | **`-13.41`** |
| *Ref: `3b_dense_12L` (CUDA)* | *`22.03M / 22.03M`* | *`10.83 MiB`* | *`855.2k`* | *`24,576 KiB`* | *`40.620 ± 0.201`* | *`1.32138`* | *`41.987`* | — | *`41.574`* | *`41.368`* | — | — |

*(Weight-folded FP16-bias `direct_ag` W4-all matches unfolded cleanly: `3f_champion = 42.228` vs `42.244`, `3f_champion_large = 42.000` vs `42.008`, `3f_htpp_champion = 43.416` vs `43.511` — folding actually slightly improves W4A8 by eliminating post-norm residual amplification!)*

### Table 3.2 — All 21 Pre-Registered Hypothesis Tests (Exact Float64 Family-Wise & Global Pooled Holm)

| ID | Family | Comparison | Metric | Δ Mean | Raw `p` | `p_holm_fam` | `p_holm_pool` | Verdict |
|---|---|---|---|---|---|---|---|---|
| `H1.1` | `A_LM_6L` | `3f_swa_nope` vs `3f_base` | `val_ppl` | **`-0.991`** | `0.00186` | `0.00928` | **`0.01114`** | **SIG_POOL** |
| `H1.2` | `A_LM_6L` | `3f_swa_nope_g6` vs `3f_swa_nope` | `val_ppl` | `-0.312` | `0.04366` | `0.13098` | `0.13098` | NS *(W4 `-0.527`)* |
| `H1.3` | `A_LM_6L` | `3f_engram` vs `3f_dense_isoflop` | `val_ppl` | **`-1.308`** | `0.00131` | `0.00789` | **`0.00920`** | **SIG_POOL** |
| `H1.4` | `A_LM_6L` | `3f_swa_engram` vs `3f_swa_nope` | `val_ppl` | **`-1.515`** | `0.00454` | `0.01816` | **`0.01920`** | **SIG_POOL** |
| `H1.5` | `A_LM_6L` | `3f_swa_engram` vs `3f_engram` | `val_ppl` | **`-0.849`** | `0.00001` | `0.00014` | **`0.00022`** | **SIG_POOL** |
| `H1.6` | `A_LM_6L` | `3f_champion` vs `3f_swa_engram` | `val_ppl` | `-0.171` | `0.05045` | `0.13098` | `0.13098` | NS *(3/3 seeds)* |
| `H1.7` | `A_LM_6L` | **`3f_champion` vs `3f_dense_isoflop`** | `val_ppl` | **`-2.328`** | `0.00003` | `0.00028` | **`0.00048`** | **SIG_POOL** |
| `H1.8` | `A_LM_6L` | `3f_champion_large` vs `3f_champion` | `val_ppl` | `-0.177` | `0.08705` | `0.13098` | `0.13098` | NS *(under-hit 262k)* |
| `H1.9` | `A_LM_6L` | `3f_champion_large` vs `3f_dense_isoflop` | `val_ppl` | **`-2.505`** | `0.00066` | `0.00529` | **`0.00794`** | **SIG_POOL** |
| `H1.10` | `A_LM_6L` | `3f_champion` `On` vs `Off` | `val_ppl` | **`-11.376`** | `0.00040` | `0.00364` | **`0.00607`** | **SIG_POOL** |
| `H1.11` | `A_LM_6L` | **`3f_champion` vs `3f_base` (`test.bin`)** | `test_ppl` | **`-2.461`** | `0.00095` | `0.00663` | **`0.00862`** | **SIG_POOL** |
| `H2.1` | `B_PTQ_6L` | `3f_champion` vs `3f_dense_isoflop` | `w4a8_ram8` | **`-2.658`** | `0.00078` | `0.00314` | **`0.00862`** | **SIG_POOL** |
| `H2.2` | `B_PTQ_6L` | `3f_champion` vs `3f_dense_isoflop` | `w4a8_all` | **`-2.638`** | `0.00082` | `0.00314` | **`0.00862`** | **SIG_POOL** |
| `H2.3` | `B_PTQ_6L` | `3f_champion_large` vs `3f_dense_isoflop` | `w4a8_all` | **`-2.874`** | `0.00080` | `0.00314` | **`0.00862`** | **SIG_POOL** |
| `H2.4` | `B_PTQ_6L` | `3f_swa_nope` vs `3f_base` | `w4a8` | **`-1.005`** | `0.00384` | `0.00384` | **`0.01920`** | **SIG_POOL** |
| `H3.1` | `C_MQAR` | `3f_mqar_champion` `Normal` vs `Deranged` | `acc@256` | **`+100.00 pp`** | `0.00000*` | `0.00000` | **`0.00000`** | **SIG_POOL** |
| `H3.2` | `C_MQAR` | `3f_mqar_swa_nope` vs `3f_mqar_base` | `acc@1024` | **`+93.12 pp`** | `0.00001` | `0.00001` | **`0.00021`** | **SIG_POOL** |
| `H3.3` | `C_MQAR` | `3f_mqar_champion` vs `3f_mqar_base` | `acc@1024` | **`+93.42 pp`** | `0.000003` | `0.000006` | **`0.00006`** | **SIG_POOL** |
| `H4.1` | `D_HTPP_4L` | **`3f_htpp_champion` vs `dense_isoflop`** | `val_ppl` | **`-5.292`** | `0.00019` | `0.00057` | **`0.00302`** | **SIG_POOL** |
| `H4.2` | `D_HTPP_4L` | **`3f_htpp_champion` vs `dense_isoflop`** | `w4a8_all` | **`-7.426`** | `0.00045` | `0.00090` | **`0.00632`** | **SIG_POOL** |
| `H4.3` | `D_HTPP_4L` | `3f_htpp_champion` `On` vs `Off` | `val_ppl` | **`-41.190`** | `0.00045` | `0.00090` | **`0.00632`** | **SIG_POOL** |

*(\*`H3.1` is exact zero-variance `100.00 ± 0.00%` vs `0.00 ± 0.00%` across all 3 seeds = `12,288/12,288` vs `0/12,288` queries; exact binomial/McNemar `p < 1e-300`, paired `t = +∞`. Audit sensitivity check `L2`: even setting `H3.1` conservatively to `p = 1.0`, all 17 remaining significant hypotheses still pass global pooled Holm at `p_holm_pooled ≤ 0.0230 < 0.05`.)*

### Key Mechanistic Insights from the 3F.1 Factorial
1. **Clean Additivity (`p_interaction = 0.071`):** `SWA+NoPE` alone gives `-0.991` PPL, `Engram` alone gives `-1.657` PPL vs `3f_base`; combined `3f_swa_engram` gives **`-2.506` PPL** (`94.6%` of the linear sum `-2.648`, with only a small non-significant `+0.142` overlap `p = 0.071`, because both improve local syntax slightly while operating on orthogonal axes: local-vs-global attention routing vs O(1) N-gram lexical memory!). Adding `R=1 direct_ag` adds another `-0.171` PPL across 3/3 seeds (`40.899`, raw `p=0.0505`, NS Holm `0.131`) at **0 extra folded inference MACs**.
2. **Why `SparseAdam (lr=3e-3)` Shrunk the `large` vs `narrow` Gap at `12.29M` Tokens (`H1.8` NS):** In Gate 3D (`dense AdamW, lr=1e-2`), `large (262k×32)` beat `narrow (65k×32)` by `-0.80` PPL. Under `SparseAdam (lr=3e-3)` in Gate 3F, `3f_champion_large` (`40.722`) beat `3f_champion` (`40.899`) by only `-0.177` PPL (`p = 0.087`). Why? Over `12.29M` tokens, `262k` buckets receive `4×` fewer raw lookups/row (`46.9` vs `187.5` lookups/row; `36–43` vs `140–164` unique `SparseAdam` step-updates/row, and `~5.2` vs `~20.6` unique 2-grams/bucket); without dense AdamW's step-decay of `v`, `SparseAdam` at `lr=3e-3` takes smaller conservative steps on lightly visited rows — which simultaneously **eliminated** Gate 3D's `large` unseen-2g penalty (`-0.0142` val / `-0.0288` test vs Gate 3D's `+0.0418` penalty!) while leaving `262k` rows under-saturated at `12M` tokens. **Takeaway:** Use `narrow (65k×32)` for `< 100M`-token runs and reserve `262k–1M` rows (`CONDITIONAL`) for `≥ 1B`-token Phase 4 runs!
3. **Why All-Layer `g_proj` (`3f_swa_nope_g6`) Crushed W4A8 (`-0.527` PPL):** Adding head-wise sigmoid output gating to the 4 SWA layers `[0,1,3,4]` (`+9.2k` params) dropped W4A8 from `44.229 → 43.702` (raw `p=0.0315`, post-hoc) and cut the relative W4 nat gap from `0.03787 → 0.03323` (`-12.3%` quantization loss). Because standalone `3f_engram` already cuts W4A8 nat gap to `0.03207`, verify in a 3-seed `3f_champion_g6` run whether `g6`'s W4A8 gain stacks on top of Engram before locking `g6` over `g2` (`M1`).

---

## 4. Unbiased OOD / Unseen-2g & Unseen-3g Analysis (Closing `REVIEW_3D` H2)

Table 4.1 reports exact 3-seed paired NLL deltas (nats/tok vs `3f_base` for `6L`, vs `3f_htpp_dense_isoflop` for `4L`) on **real `t > 0` unseen 2-grams (`4.08%`)**, **rare 2-grams (`1–5`, `6.80%`)**, **frequent 2-grams (`>50`, `72.65%`)**, **unseen 3-grams (`27.96%`)**, and **LOSO unbiased `hard10%`** across BOTH `val.bin` (`282,624` tok) and disjoint **`test.bin` (`323,584` tok)** (with exact zero-overlap chunk counting):

| Split / Arm | `ng2_unseen` (`t>0`) | `ng2_rare` (`1–5`) | `ng2_freq` (`>50`) | `ng3_unseen` (`0`) | LOSO `hard10%` |
|---|---|---|---|---|---|
| **`val.bin` (`6L`, vs `3f_base`)** | | | | | |
| `3f_swa_nope` | **`-0.0239`** (`p=0.031`) | **`-0.0239`** (`p=0.023`) | `-0.0215` | `-0.0245` | `-0.0088` |
| `3f_swa_nope_g6` | **`-0.0303`** (`p=0.070`) | **`-0.0244`** (`p=0.020`) | `-0.0284` | `-0.0337` | `-0.0258` |
| `3f_engram` *(standalone)* | `+0.0203` (`p=0.081`) ⚠️ | `+0.0169` (`p=0.128`) ⚠️ | `-0.0464` | `-0.0039` | `-0.0495` |
| `3f_swa_engram` | `+0.0018` (`p=0.806`) | **`-0.0108`** | `-0.0641` | `-0.0262` | `-0.0600` |
| **`3f_champion`** | **`-0.0132`** (`p=0.069`) ✅ | **`-0.0161`** (`p=0.140`) ✅ | **`-0.0675`** | **`-0.0327`** (`p=0.003`) | **`-0.0570`** (`p=0.003`) |
| **`3f_champion_large`** | **`-0.0142`** (`p=0.098`) ✅ | **`-0.0188`** ✅ | **`-0.0721`** | **`-0.0340`** | **`-0.0626`** |
| **Disjoint `test.bin` (`6L`, vs `3f_base`)** | | | | | |
| `3f_swa_nope` | **`-0.0382`** (`p=0.004`) | **`-0.0287`** | `-0.0204` | `-0.0257` | `-0.0200` |
| `3f_engram` *(standalone)* | `+0.0227` (`p=0.021`) ⚠️ | `+0.0234` ⚠️ | `-0.0436` | `-0.0031` | `-0.0459` |
| `3f_swa_engram` | **`-0.0176`** (`p=0.023`) ✅ | **`-0.0106`** ✅ | `-0.0608` | `-0.0316` | `-0.0687` |
| **`3f_champion`** | **`-0.0200`** (`p=0.141`) ✅ | **`-0.0182`** ✅ | **`-0.0623`** | **`-0.0342`** | **`-0.0701`** |
| **`3f_champion_large`** | **`-0.0288`** (`p=0.167`) ✅ | **`-0.0222`** ✅ | **`-0.0687`** | **`-0.0363`** | **`-0.0728`** |
| **`val.bin` High-TPP (`4L`, vs `isoflop`)** | | | | | |
| `3f_htpp_champion` | `+0.1240` (`p=0.003`) ⚠️ | `+0.0256` ⚠️ | **`-0.1410`** | `+0.0096` | **`-0.1358`** |
| **`test.bin` High-TPP (`4L`, vs `isoflop`)** | | | | | |
| `3f_htpp_champion` | `+0.1297` (`p=0.003`) ⚠️ | `+0.0394` ⚠️ | **`-0.1238`** | `+0.0150` (`p=0.001`) ⚠️ | **`-0.1166`** |

**Interpretation:** Composing `2:1 SWA+NoPE` + `direct_ag` onto `Engram` completely solves standalone Engram's `ng2_unseen` / `ng2_rare` regression at `6L` (`12.8M` active) on BOTH `val.bin` AND disjoint `test.bin`! However, when the active backbone is severely undersized (`4L d=160 = 2.57M` active vs `16.78M` table = `6.5×` table-to-backbone ratio in High-TPP), Engram carries so much of the model (`On−Off = -41.2 PPL`) that unseen 2-gram collisions still degrade `ng2_unseen` by `+0.124` nats. **Architectural Rule:** Keep Engram table-to-active-backbone ratio moderate (`~1×–3×` active params, e.g., `200M–600M` INT4 table on a `300M–500M` backbone) and pair it with `SWA+NoPE` + `SparseAdam` so OOD unseen-N-gram buckets remain strictly net-positive!

---

## 5. Experiment 3F.2 — Fixed Zero-Shortcut `Q=4/16` Associative Recall (`MQAR`)

Directly fixes Gate 3C `REVIEW_3C` H1: `K=16` distinct `[key, val]` pairs in prefix, query answers **masked with `0`** in `x` (eliminating any elimination shortcut), held-out evaluation strictly on **`Q=4/16`** at `T = 256 (ID), 512 (2×), 1024 (4×)` (`1,024` seqs = `4,096` queries/length) + mandatory cyclic `key_deranged_acc`:

| Arm (`d=192, 6L`, 3 seeds) | `T=256` (ID) | `der_old` / `der_new` @256 | `T=512` (2×) | `T=1024` (4×) | `der_old` / `der_new` @1024 | `Engram-Off` @1024 |
|---|---|---|---|---|---|---|
| `3f_mqar_base` (Full-RoPE) | `6.41 ± 1.15%` | `6.35% / 6.73%` | `6.38 ± 1.14%` | `6.37 ± 0.35%` | `6.29% / 6.27%` | — |
| `3f_mqar_swa_nope` (`2:1`) | **`100.00 ± 0.00%`** | **`0.00% / 100.00%`** | **`100.00 ± 0.00%`** | **`99.50 ± 0.54%`** | **`0.00% / 99.58%`** | — |
| **`3f_mqar_champion`** | **`100.00 ± 0.00%`** | **`0.00% / 100.00%`** | **`100.00 ± 0.00%`** | **`99.80 ± 0.09%`** | **`0.00% / 99.78%`** | **`99.80%`** |

**Honest Interpretation:** Both `3f_mqar_swa_nope` and `3f_mqar_champion` achieve **100.00% true `k → v` associative binding** (`0.00%` old-target accuracy under cyclic key derangement; `99.78–100.00%` tracking of the newly bound values!) and extrapolate cleanly to **4× context length (`T=1024`, `99.80%`)** with `0.00 pp` interference from Engram (`EngOff = 99.80%`). Note honestly that `3f_mqar_base` (`6L` Full-RoPE) did not exit the `1/16 = 6.25%` plateau within `2,000` steps — demonstrating a **massive induction-head sample-efficiency advantage** of separating local relative position (`SWA-RoPE` previous-token heads) from position-invariant long-range retrieval (`Global-NoPE Gated` matching heads), in addition to `4×` zero-degradation length extrapolation.

---

## 6. Experiment 3F.3 — High-TPP Data-Saturated Champion (`4L d=160`, `48M` Tok, Exact `282,624` Val Tok)

Closing Gate 3D's `bs=32` (`278,528` tok) discrepancy and `lm_head = 49.6%` non-head MAC critique (`REVIEW_3D` H1), `3f_htpp_dense_isoflop` ran **`6,029` steps** (exact conservative non-head iso-FLOP, `+1.4%` above total-MAC iso-FLOP `5,945` st) and BOTH arms evaluated on the exact **`282,624`-token `val.bin`** (`eval_batch_size=16`) and **`323,584`-token `test.bin`**:

- **`3f_htpp_dense_isoflop`** (`2.48M`, `1.22 MiB` W4): `val = 45.467 ± 0.139` (`1.36160` bpb) | `W4A8 = 50.937` (`0.1136` nat gap) | `RS1 = 49.108` | `E8 = 48.424` | `test = 43.927`.
- **`3f_htpp_champion`** (`2.57M` act / `19.35M` tot = `10.28 MiB` W4+R4, `4L` `1:1 SWA+NoPE [1,3]` + `Engram 65k×32` + `direct_ag`): **`val = 40.175 ± 0.255`** (`1.31745` bpb, **`-5.292` PPL, `p_holm_pooled = 0.0030`**) | **`W4+RAM8 = 43.443`**, **`W4-all = 43.511` (`-7.426` PPL, `p_holm_pooled = 0.0063`, `wfW4 = 43.416`, W4 nat gap cut `0.1136 → 0.0798`)** | **`RS1 = 42.541` (`all4 = 42.613`)** | **`E8 = 42.042` (`all4 = 42.109`)** | **`test = 39.481` (`-4.446` PPL, `p = 0.00023`)** | `On−Off = -41.19`.

---

## 7. Experiment 3F.4 — `weight-xray` Health, Multimodal Readiness & 4K Steady-State Decode Scaling

### 7.1 `weight-xray` 3-Seed Model Health (`3f_base` vs `3f_champion`, `32,768` Val Tokens/Seed)
- **Dead SwiGLU Neurons:** `0.0000` strict dead (`max < 0.05`) and `0.0000` rare-fire (`< 0.1%` tokens) on BOTH `3f_base` and `3f_champion` across all 6 layers & 3 seeds.
- **Singular-Value Effective Rank Ratio:** `3f_champion = 0.8905` vs `3f_base = 0.8896` (`+0.0009`, `p = 0.0276`) — slightly richer full-rank weight spectra across all 42 attention/MLP matrices (`min_erank_ratio = 0.7807`).
- **Activation Outlier Kurtosis & `max/p99`:** `3f_champion` shows lower mean residual kurtosis (`4.350` vs `8.184`, NS `p = 0.219` with per-seed `3f_base = [10.22, 10.87, 3.46]` vs `3f_champion = [6.24, 3.35, 3.46]`; peak kurtosis `6.652` vs `11.859`) and comparable `max/p99` (`1.680` vs `1.617`, peak `1.855` vs `1.902`). Crucially, the factorial W4A8 nat-gap table shows **Engram alone** (`3f_engram = 0.03207` vs `3f_base = 0.03733`, `3f_swa_nope = 0.03787`) accounts for virtually the entire `-13.3%` zero-shot W4A8 nat-gap reduction on `3f_champion` (`0.03235`) by offloading sharp lexical memorization out of quantized backbone weights.
- **Depth RMS Balance:** `rms_last / rms_first = 3.309` (`3f_champion`) vs `2.981` (`3f_base`, `p = 0.0146`) — healthy, bounded residual growth across depth.

### 7.2 Multimodal Continuous-Patch Readiness (Trained `3f_champion_s42`)
Feeding `[B=4, P=64, D=384]` continuous vision/audio patch embeddings prepended to `[B=4, T=64]` real `val.bin` text tokens (`token_ids = -1` on patches, `continuous_mask = True`) into trained `3f_champion_s42`:
- **Forward + Backward Health:** `0` NaN/Inf gradients across all parameters; clean finite gradients flow into the continuous patch embeddings (`patch_grad_rms = 5.70e-5`) and backbone (`backbone_grad_norm_mean = 0.1478`), while Engram table gradients remain strictly sparse (`True`).
- **Exact Bypass & Causality (Prefill):** `mixed_sequence_patch_prefix_leak = 0.00e+00`, `patch_engram_bypass_diff = 0.00e+00` (Engram contributes literally `0.0` to continuous patch positions and `0.0` into the Conv1d history from patches), while Engram stays fully active on the text suffix (`text_engram_active_max_diff = 11.871`, dropping suffix PPL from `31.15 → 26.99`!). *(Audit note `M3`: streaming prefill-to-decode multimodal support in `forward_kv_sequential` is scheduled for Phase 4 runtime implementation.)*

### 7.3 Steady-State 4K Decode Scaling (`enable_gqa=True` + Weight-Folded `direct_ag`, `s42` Checkpoints)

| Arm (`s42`) | 4K KV+State (FP16) | MPS `B=1` `256/1k/4k` (ms/tok) | MPS `B=32` `256/1k/4k` (tok/s) | CPU `B=1` `256/1k/4k` (ms/tok) | CPU `B=32` `256/1k/4k` (tok/s) | HostRAM-INT8 `B=1 / B=32` @4K |
|---|---|---|---|---|---|---|
| `3f_base` | `12,288 KiB` (`1.00×`) | `1.22 / 1.20 / 1.19` | `21,253 / 14,041 / 6,867` | `1.38 / 1.40 / 1.64` | `10,061 / 6,880 / 3,240` | — |
| `3f_swa_nope` | **`4,224 KiB` (`2.91×↓`)** | **`1.06 / 1.09 / 1.13`** | **`23,078 / 19,814 / 13,163` (`1.92×`)** | **`1.27 / 1.28 / 1.34`** | **`11,135 / 9,796 / 5,392` (`1.66×`)** | — |
| `3f_champion_unfolded` | `4,229 KiB` (`2.91×↓`) | `1.88 / 1.85 / 2.11` | `13,296 / 13,080 / 10,604` (`1.54×`) | `1.91 / 1.99 / 1.88` | `8,138 / 6,976 / 4,730` (`1.46×`) | `2.01ms / 9,688` |
| **`3f_champion_folded`** | **`4,229 KiB` (`2.91×↓`)** | **`1.75 / 1.72 / 1.73`** | **`12,908 / 12,736 / 11,007` (`1.60×`)** | `3.30* / 2.09 / 1.90` | **`8,181 / 7,029 / 4,824` (`1.49×`)** | **`1.80ms / 8,858` (`1.29×`)** |
| **`3f_champion_large_folded`** | **`4,229 KiB` (`2.91×↓`)** | **`1.74 / 1.75 / 1.74`** | **`12,902 / 13,291 / 11,263` (`1.64×`)** | **`1.76 / 1.78 / 1.75`** | **`8,294 / 7,058 / 4,767` (`1.47×`)** | **`1.82ms / 9,020` (`1.31×`)** |

*(\*`3f_champion_folded` CPU `B=1 T=256` had a `3.30ms` spike because `benchmark_steady_decode_3f` selects `times[len//2]` = max at `repeats=2` per `REVIEW_3F` `M2`; use `repeats ≥ 5` true median in Phase 4. Note M4 Pro uses unified memory; discrete GPUs require async Layer-0 CPU prefetch over PCIe for `HostRAM-INT8`.)*  
**Takeaway:** Algebraic weight-folding removes `direct_ag` completely (`-18%` `B=1` MPS latency @4K: `2.11 → 1.73ms`), and at batched long-context `T=4096 B=32`, **`3f_champion_folded` is `1.60×` FASTER on MPS and `1.49×` FASTER on CPU than `3f_base`** even while carrying `16.78M`–`67.11M` external Engram parameters! However, at single-user `B=1` and short `T=256`, eager Python Engram dispatch adds `~+0.55 ms/step` (`1.46×` slower MPS `B=1 @4K`, `1.65×` slower MPS `B=32 @256`), whereas `3f_swa_nope` alone beats `3f_base` in *every* `(B, T)` cell — making C++/Metal/ONNX fusion of Engram lookup+`w_k/w_v`+`Conv1d` a priority for Phase 4 single-user edge serving (`M2`).

---

## 8. Final Phase 3 Verified Architecture Blueprint (Audit-Aligned: Target A & Target B)

### Target A — `≤500M` General / Coding / Chat / Multimodal "20W Brain" Small LLM
Lock the **Phase 3 Verified Champion Stack (`3f_champion`, `PROMOTE`)** for Phase 4 pretraining & Gate 3G compression transfer:
1. **Token Mixer (Gate 3C `PROMOTE` + 3F M1 Upgrade):** **`3:1` (at `12L–24L`) or `2:1` (at `6L`) Local-SWA-RoPE (`W=64–256`) + Global-NoPE Gated Attention (`g2` verified; run a 3-seed `3f_champion_g6` check before locking all-layer `g6` over `g2` per `REVIEW_3F` `M1`)** — delivers `2.91×–3.43×` smaller 4K KV, `1.6×–1.9×` faster batched 4K decode, and `99.80%` 4× OOD zero-shortcut associative recall.
2. **External Conditional Memory (Gate 3D `PROMOTE` w/ Ratio & Kernel Guardrails):** **`DeepSeek Engram` (`L1–L2`, `2g+3g`, `H=2` heads/order) + `HashTrace` Tall-Narrow (`d_tab = 32`, table-to-active-backbone ratio strictly capped at `~1×–3×`, `large` row counts `CONDITIONAL` on `≥ 1B` token runs)** trained with **`SparseAdam` (`wd=0.0`)**, deployed as per-row **INT4 host-RAM tables** (`+0.018–0.021` PPL vs INT8!), with mandatory **`continuous_mask` (`token_ids = -1`) bypass** (extended to streaming `forward_kv_sequential` in Phase 4) and fused C++/Metal/ONNX lookup kernel for `B=1` latency (`M2`, `M3`).
3. **Training-Time Depth Conditioning (Gate 3B+ `PROMOTE` Zero-Cost Add-On):** **`R=1` Per-Layer `direct_ag`**, **algebraically weight-folded BEFORE PTQ/QAT export** into `RMSNorm` scales, `q/k/v/g_proj/w_gate/w_up` FP16 biases, and `o_proj/w_down` weights (`1.00×` inference latency, `0` extra MACs, slightly improves W4-all).
4. **Live Episodic Memory Add-On (Gate 3H `PROMOTE w/ Caveats`, Phase 5):** **`Forget-Sparse FWEM` (`0.38 MiB` INT8) + `5 KiB` Verbatim Hash** for cross-session long-term recall (incorporating `REVIEW_3H` H1–H3 fixes).
5. **Dropped Mechanisms (Do NOT Carry Into Phase 4):** `Recirculation`, `Latent Feedback`, `Block AttnRes`, `InfiLoop`, `CLR`, `U-MoLT`, `FLM`, `Engram Wide`, `Pure ParaTTT` (revisit `ParaTTT+NoPE` only at `≥ 12K` context with QAT), `STRAT` alt, `ReJEPA log-cosh`, `StepJEPA` (Stage-2 confound).

### Target B — `bemtevi v2` (`80M–120M` Cloud-Scale PT-BR Edge ASR, Strict `45–60 MiB` ONNX W4A8)
1. **Acoustic Encoder:** **KEEP Phase 1.6A `Bidirectional Hankel STU + Conformer`** (`-1.04 pp` CER proven on PT-BR speech). **`DROP` the full Gate 3F triple stack as a bundle** (`DROP` Engram on continuous acoustic frames; `DROP` FWEM).
2. **Cherry-Picked `CONDITIONAL` Upgrades to Test Directly on Speech in Phase 4:**
   - **All-layer head-wise sigmoid attention gating (`g6`, `+0.07%` params, `0` KV/latency cost):** Top ASR W4A8 candidate (`-0.527` W4A8 PPL in 3F.1) to protect `bemtevi v2`'s strict ONNX W4A8 accuracy.
   - **`R=1` Weight-Folded `direct_ag`:** Free at export (`+~100 KB` FP16 biases at 100M scale); test folded W4A8 parity directly on `bemtevi v2` Conformer blocks.
   - **Local-SWA + Global-NoPE / Decoder-Only Engram:** `CONDITIONAL` only for long-form `≥30s` encoders or if the `45–60 MiB` ONNX bundle can spare `8–10 MiB` INT4 RAM on the RNN-T text predictor for PT-BR proper-noun WER without unseen-2g regression.
