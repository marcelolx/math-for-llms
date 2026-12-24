# Phase 3 — Gate 3D Detailed Report (`DeepSeek Engram` + `HashTrace` External Conditional Memory)

**Hardware & Isolation:** Apple MacBook Pro M4 Pro (`mps`, 24 GB unified memory, pure FP32, `torch 2.16.0`), branch `gate-3d`, zero shared-file conflicts with concurrent Gate 3C.  
**Pre-Registration:** Machine-enforced via [`results/phase3_gate3d/gate3d_prereg.json`](../results/phase3_gate3d/gate3d_prereg.json) **locked BEFORE any confirmatory training**.  
**Locked SHA-256:** `700cfc2d01b507af0bdfd5deaca7c285249d03ba8198652d8eb7d4b37848831e`  
**Independent Audit:** [`REVIEW_3D.md`](REVIEW_3D.md) — **`PASS WITH CAVEATS`** (0 mismatches across all 13 pre-registered stats, T=256 causality/streaming decode, and row-local quantization; all H1/H2/M1–M4/L1–L5 audit findings independently verified in Python and resolved below).  
**Artifacts:** [`summary_gate3d.json`](../results/phase3_gate3d/summary_gate3d.json), [`analysis_gate3d.json`](../results/phase3_gate3d/analysis_gate3d.json), [`results_3d.tsv`](results_3d.tsv), [`GATE3D_NOTES_SNIPPET.md`](GATE3D_NOTES_SNIPPET.md), [`REVIEW_3D.md`](REVIEW_3D.md).

---

## 1. Executive Summary

Gate 3D validates **`DeepSeek Engram` (`arXiv:2601.07372`) + `HashTrace` tall-narrow sizing (`4× rows × ¼× width`)** as the **strongest active-FLOP-to-PPL breakthrough of Phase 3** for `≤500M` Small LLMs (Target A), representing an explicit, controllable **host-RAM/storage-for-FLOPs trade** (`+1.52%` active MACs, `1×` KV cache, `2.5×`–`6.8×` total deployed bytes):

1. **11/11 Pre-Registered LM Confirmatory Hypotheses Pass Exact Pooled Holm-Bonferroni (`p_holm_lm ≤ 0.0146`, `p_holm_all ≤ 0.0437`):**
   - **`3d_engram_narrow`** (`12.791M` active / `29.57M` total = **`15.29 MiB` W4+RAM4** or **`23.29 MiB` W4+RAM8**, `2.47×`–`3.76×` the `6.19 MiB` baseline) hits **`41.739 ± 0.065` FP32 PPL** (`1.33108` BPB), beating same-hardware `3d_mps_baseline` (`43.549`) by **`-1.810` PPL (`p_holm_all = 0.0069`)** and exact iso-train-FLOP `3d_dense_iso_active` (`1,523` st, `43.225`) by **`-1.486` PPL (`p_holm_all = 0.0069`)**.
   - **Zero-shot 4-bit PTQ remains rock-solid:** `W4A8-backbone + INT8-Engram-RAM` hits **`43.061`** (`-2.111` vs baseline, `-1.916` vs iso-FLOP, `p_holm_lm = 0.0139`), and quantizing the Engram tables themselves to **per-row INT4 (`W4A8-all` = `9.0 MiB` RAM)** costs only **`+0.013` PPL (`43.074`)**.
2. **`HashTrace` `4× rows × ¼× width` Sizing Law Confirmed (`H1.4`):**
   - At exact iso-table-parameters (`16,777,216` params = `32.0 MiB` FP16), `3d_engram_narrow` (`65,536 × 32`) beats `3d_engram_wide` (`16,384 × 128`, `42.284`) by **`-0.545` PPL (`p_holm_lm = 0.0146`, `p_holm_all = 0.0437`; W4A8+RAM8 `p_holm_lm = 0.0538`)** — *despite* `narrow` having **`4×` fewer active projection parameters (`203k` vs `793k`) and `4.5%` fewer active MACs**. *(Caveat M1: `wide` was only tested at pre-registered `engram_lr = 1e-2`; re-verify at `3e-3` in Gate 3F.)*
3. **Host-RAM Capacity Scaling (`3d_engram_large`) — Explicit RAM-for-FLOPs Trade:**
   - Scaling rows `4×` (`262,144 × 32` = `79.90M` total = **`42.29 MiB` W4+RAM4 / `74.29 MiB` W4+RAM8**, `3.90×`–`6.86×` the total bytes of `12L` dense) at **identical active FLOPs** cuts another `-0.800` PPL (`p_holm_all = 0.0069`) to **`40.939 ± 0.107` FP32 / `42.141` W4+RAM8 / `42.159` W4-All** — closing **89.1% of the `6L → 12L` (`2×` FLOP / `2×` KV) dense FP32 gap** (`40.620` / `41.987` W4A8) at `1.015×` active FLOPs and `1×` KV cache, when extra host RAM is cheap.
4. **Clean Additive Composition with Gate 3B+ Promoted `R=1 direct_ag` (`H1.7`, `H1.8`):**
   - `3d_engram_narrow_plus_ag` hits **`41.518 ± 0.069` FP32 / `42.813` W4+RAM8** (`-2.031` total vs baseline), beating `3d_engram_narrow` significantly on **both FP32 (`-0.221`, `p_holm_all = 0.0230`) and `W4A8+RAM8` (`-0.248`, `p_holm_lm = 0.0413`)**. The interaction term (`-0.029 ± 0.034` FP32, `p = 0.282`) is **not significant**, so the gains compose **additively** (not super-additively).
5. **High-TPP (`d=160, 4L`, `48M` tok = `1.20` passes) Gain & Real Relative-Nat PTQ Protection (`H2.1`, `H2.2`):**
   - `3d_htpp_engram_narrow` (`2.564M` active / `19.34M` total = **`10.26 MiB` W4+RAM4**) hits **`39.736 ± 0.071` FP32 / `43.057` W4+RAM8 / `43.140` W4-All**, crushing exact iso-train-FLOP `4L` dense (`45.375` / `50.581`) by **`-5.639` PPL FP32 (`p_holm_all = 0.00051`) and `-7.523` PPL W4+RAM8 (`p_holm_lm = 0.0104`)** — while genuinely cutting the **relative nat W4A8 degradation `log(W4/FP32)`** from `0.1075` (iso-tok) / `0.1086` (iso-FLOP) down to **`0.0803` (`p = 0.00064` vs iso-tok; `p = 0.0481` vs iso-FLOP)**. *(Note H1: High-TPP `4L` trained on `3.9×` more tokens than `6L`/`12L`, has `19.34M` total params, and `lm_head = 49.6%` of dense MACs -> `+6.27%` non-head MAC overhead, so it is strictly compared against its own `4L` `48M`-tok dense controls, NOT against `12.29M`-tok `6L`/`12L`.)*
6. **Key Caveats Confirmed by Independent Audit (`REVIEW_3D.md`):**
   - **OOD / Unseen 2-gram Regression (`H2`):** Gains concentrate heavily on seen 2/3-grams, while `11.27%` of `val.bin` (`ng2_unseen_0` + `ng2_rare_1_5`) degrades — reaching `+0.0418` nats (`p = 0.0425`) on true `t > 0` unseen 2-grams for `large` and **`+0.1008` nats (`p = 0.0112`)** at High-TPP (where unseen 3-grams are flat `+0.0004`, `p = 0.914`). Mandatory OOD evaluation & gate/dropout regularization are required in Gate 3F.
   - **Pre-Reg Family C (`4k` facts) & Exploratory `32k` Facts:** Pre-registered `4,096` facts hit `100.00%` ceiling on all 3 arms (`p = nan`, null on accuracy) while proving `94%` table offloading (`Off = 6.08%`) and `-8.76` general WT_PPL preservation (`p = 0.00182`). Post-hoc `32,768` facts expose the dense capacity wall (`9.36%` dense vs **`99.97%` `narrow`**, `Off = 0.04%`), with `narrow` achieving **`34.7%` lower fact NLL** than `wide` (`0.0618` vs `0.0945`; `wide` is `+53.1%` higher).

---

## 2. Verification, Pre-Registration & Cross-Hardware Parity

| Check | Scope | Result | Status |
|---|---|---|---|
| Pre-registration lock | `gate3d_prereg.json` locked 558s before first run | SHA-256 `700cfc2d01b5...8831e` verified by `run_gate3d.py` & `REVIEW_3D.md` | ✅ |
| Init parity vs Gate 3A (`Phase3LM`) | Seed 42 shared tensors | `68/68` shared tensors bit-identical (`0` mismatches) | ✅ |
| Init parity vs Gate 3B+ (`direct_ag`) | Seed 42 shared tensors | `74/74` shared tensors bit-identical (`0` mismatches) | ✅ |
| Step-0 Engram parity | Zero-init `out_scale` & `conv_weight` | `max_diff = 0.0e+00` vs dense baseline | ✅ |
| Causal hash parity & uniformity | Orders `2, 3, 4` CPU vs MPS + `val.bin` `chi2` | Exact bit-identity; Poisson match within `0.16%` (`chi2_p = 0.11–0.92`) | ✅ |
| Row-local table quant parity | All 8 trained tables (`INT8` & `INT4`) | `16/16` bit-identical (`torch.equal == True`) vs full-table quant | ✅ |
| Non-zero T=256 causal leak | All 50 runs + CPU audit at `t=1,2,3,4` boundaries | **`0.0e+00` max prefix leak** | ✅ |
| T=256 streaming decode parity | Parallel vs KV+N-gram-ring+conv (MPS & CPU host-RAM) | Max **`3.43e-5`** (MPS) / **`3.24e-5`** (host-RAM) / **`1.62e-5`** (CPU audit) | ✅ |
| Val split integrity | Family A + Exploratory (32 runs, `bs=16`) | All `282,624` val tokens / `1,143,021` bytes | ✅ |
| Val split integrity (note) | Family B + C (`bs=32`, 18 runs) | Uniform `278,528` val tokens (`-4,096` tail -> `-0.03` to `-0.04` PPL shift; identical across all paired B/C arms) | ⚠️ Noted |
| MPS ↔ CUDA anchor parity | `6L_baseline` & `6L_direct_ag` | Base: `43.549` vs `43.565` (`p=0.211`); AG: `43.357` vs `43.355` (`p=0.754`) | ✅ |

**Optimizer Recipe & Tuning Finding:** Before locking `gate3d_prereg.json`, a 200-step `s42` pilot picked `engram_wd = 0.0` + `W_k/W_v` in AdamW (`wd = 0.05`) + `engram_lr = 1e-2` (DeepSeek Engram §2.4 sparse-table LR rule). Our exploratory `1,500`-step `s42` sensitivity control (`3d_engram_narrow_lr3e3_s42`) later reached **`41.490` FP32 / `42.855` W4+RAM8** (`-0.223` PPL better than pre-registered `1e-2`'s `41.713` on `s42`, `3.3×` smaller table RMS, stronger `On-Off = -14.821`) — showing `1e-2` was under-converged at 200 steps and oversized at 1,500 steps. Gate 3F should switch to `engram_lr = 3e-3` (re-checking `wide` as well) and **true sparse table updates** (instead of dense AdamW over all `16.8M`–`67.1M` rows).

---

## 3. Complete 3-Seed Results & Honest Total-Byte Edge Accounting

### 3.1 Main Scale (`6L`, `d=384`, `1,500` st = `12.29M` tok) & High-TPP (`4L`, `d=160`, `48.0M` tok)

| Arm (3 seeds `42,43,44`) | Active / Total Params | Total Deployed MiB (W4+RAM4 / W4+RAM8) | Active Fwd MACs (no-hd / +hd) | FP32 `val_ppl` | `val_bpb` | `W4A8+RAM8` | `W4A8-all` (INT4 tab) | `RS1-CQ4`\* | `E8-4bit`\* | `Engram On−Off` | Train `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3d_mps_baseline` (`1,500` st) | `12.59M / 12.59M` | `6.19 / 6.19 MiB` (`1.00×`) | `10.03 / 13.17M` | `43.549 ± 0.077` | `1.34622` | `45.172` | — | `44.737` | `44.512` | — | `29,442` |
| `3d_mps_direct_ag` (`1,500` st) | `12.60M / 12.60M` | `6.20 / 6.20 MiB` (`1.00×`) | `10.03 / 13.17M` | `43.357 ± 0.070` | `1.34465` | `45.054` | — | `44.562` | `44.314` | — | `28,363` |
| `3d_dense_iso_active` (`1,523` st) | `12.59M / 12.59M` | `6.19 / 6.19 MiB` (`1.00×`) | `10.03 / 13.17M` | `43.225 ± 0.080` | `1.34356` | `44.977` | — | `44.425` | `44.182` | — | `29,376` |
| **`3d_engram_narrow`** (`65536×32`) | `12.79M / 29.57M` | **`15.29 / 23.29 MiB` (`2.47×/3.76×`)** | `10.23 / 13.37M` (`+1.52%`) | **`41.739 ± 0.065`** | **`1.33108`** | **`43.061`** | **`43.074`** | `42.688` | `42.509` | **`-13.425`** | `26,668` |
| `3d_engram_wide` (`16384×128`) | `13.38M / 30.16M` | `14.83 / 22.83 MiB` (`2.40×/3.69×`) | `10.82 / 13.96M` (`+6.00%`) | `42.284 ± 0.052` | `1.33570` | `43.714` | `43.719` | `43.275` | `43.091` | `-10.624` | `25,680` |
| **`3d_engram_large`** (`262144×32`) | `12.79M / 79.90M` | **`42.29 / 74.29 MiB` (`6.83×/12.0×`)** | `10.23 / 13.37M` (`+1.52%`) | **`40.939 ± 0.107`** | **`1.32418`** | **`42.141`** | **`42.159`** | `41.868` | `41.664` | **`-18.479`** | `24,419` |
| **`3d_engram_narrow_plus_ag`** | `12.81M / 29.58M` | `15.30 / 23.30 MiB` (`2.47×/3.76×`) | `10.23 / 13.37M` (`+1.52%`) | **`41.518 ± 0.069`** | **`1.32919`** | **`42.813`** | **`42.824`** | `42.455` | `42.262` | **`-13.680`** | `25,567` |
| *Ref: Locked CUDA `12L` (`12.29M` tok)* | *`22.03M / 22.03M`* | *`10.83 / 10.83 MiB` (`1.75×`)* | *`20.05 / 23.20M`* (`1.76×`) | *`40.620 ± 0.201`* | *`1.32138`* | *`41.987`* | — | *`41.574`* | *`41.368`* | — | — |
| `3d_htpp_dense_4L_isotok` (`5,859` st) | `2.48M / 2.48M` | `1.22 / 1.22 MiB` | `1.33 / 2.64M` | `45.652 ± 0.119` | `1.36271` | `50.836` | — | `49.446` | `48.672` | — | `98,905` |
| `3d_htpp_dense_4L_isoflop` (`6,044` st) | `2.48M / 2.48M` | `1.22 / 1.22 MiB` | `1.33 / 2.64M` | `45.375 ± 0.127` | `1.36054` | `50.581` | — | `49.054` | `48.313` | — | `98,258` |
| **`3d_htpp_engram_narrow`** (`5,859` st) | `2.56M / 19.34M` | **`10.26 / 18.26 MiB` (`8.4×/15.0×`)** | `1.42 / 2.73M` (`+3.16%` tot / `+6.27%` no-hd) | **`39.736 ± 0.071`** | **`1.31321`** | **`43.057`** | **`43.140`** | `42.110` | `41.590` | **`-43.459`** | `83,424` |

*\*Footnotes:* (1) `RS1-CQ4` and `E8-4bit` quantize backbone + `W_k/W_v` via lattice 4-bit while keeping Engram tables in per-row INT8 (`rs1_cq4_all4 − rs1_cq4 = +0.024` PPL on `s42` audit subset). (2) `Total Deployed MiB` includes exact per-row FP16 table scales (`1.00 MiB` for `narrow`, `0.25 MiB` for `wide`, `4.00 MiB` for `large`); unquantized 1D norms/conv/`direct_ag` add `+0.017`–`+0.036 MiB`. (3) KV cache is `1×` (`3,072 B/tok` FP16 at `6L`), plus `O(1)` streaming Engram state (`4,616 B/seq` FP16 conv + `int32` ring buffer). (4) Exploratory `s42`: `3d_engram_narrow_lr3e3_s42 = 41.490` (`W4+RAM8 = 42.855`); `3d_dense_iso_wide_s42` (`1,590` st) `= 42.571` (`W4A8 = 44.176`).

### 3.2 Machine-Enforced Pre-Registered Confirmatory Hypothesis Table (Exact Float64 Holm-Bonferroni)

| ID | Family | Comparison | Primary `Δ` | Raw `p` | `p_holm` (Fam) | `p_holm` (LM `m=11`) | `p_holm` (All `m=13`) | `W4A8+RAM8 Δ` (`p_holm_lm`) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `H0.1` | A | `direct_ag` vs `baseline` | `-0.192` PPL | `0.00084` | **`0.00536`** | **`0.00536`** | **`0.00690`** | `-0.118` (`0.2402`) | ✅ SIG (FP32) |
| `H1.1` | A | `engram_narrow` vs `baseline` | `-1.810` PPL | `0.00077` | **`0.00536`** | **`0.00536`** | **`0.00690`** | **`-2.111` (`0.0194`)** | ✅ SIG (Both) |
| `H1.2` | A | `engram_narrow` vs `iso_active` | `-1.486` PPL | `0.00077` | **`0.00536`** | **`0.00536`** | **`0.00690`** | **`-1.916` (`0.0139`)** | ✅ SIG (Both) |
| `H1.3` | A | `engram_wide` vs `baseline` | `-1.265` PPL | `0.00170` | **`0.00536`** | **`0.00536`** | **`0.00851`** | **`-1.457` (`0.0277`)** | ✅ SIG (Both) |
| `H1.4` | A | `narrow` vs `wide` (`HashTrace`) | **`-0.545`** PPL | `0.01457` | **`0.01457`** | **`0.01457`** | **`0.04372`** | `-0.653` (`0.0538`) | ✅ SIG (FP32) |
| `H1.5` | A | `engram_large` vs `narrow` | `-0.800` PPL | `0.00094` | **`0.00536`** | **`0.00536`** | **`0.00690`** | **`-0.920` (`0.0099`)** | ✅ SIG (Both) |
| `H1.6` | A | `engram_large` vs `iso_active` | `-2.286` PPL | `0.00061` | **`0.00489`** | **`0.00489`** | **`0.00611`** | **`-2.836` (`0.0128`)** | ✅ SIG (Both) |
| `H1.7` | A | `narrow+ag` vs `direct_ag` | `-1.839` PPL | `0.00041` | **`0.00373`** | **`0.00373`** | **`0.00455`** | **`-2.241` (`0.0104`)** | ✅ SIG (Both) |
| `H1.8` | A | `narrow+ag` vs `narrow` | `-0.221` PPL | `0.00574` | **`0.01149`** | **`0.01149`** | **`0.02297`** | **`-0.248` (`0.0413`)** | ✅ SIG (Both) |
| `H2.1` | B | `htpp_engram` vs `htpp_isotok` | **`-5.916`** PPL | `0.00005` | **`0.00008`** | **`0.00047`** | **`0.00056`** | **`-7.779` (`0.0004`)** | ✅ SIG (Both) |
| `H2.2` | B | `htpp_engram` vs `htpp_isoflop` | **`-5.639`** PPL | `0.00004` | **`0.00008`** | **`0.00043`** | **`0.00051`** | **`-7.523` (`0.0104`)** | ✅ SIG (Both) |
| `H3.1` | C | `fact4k_narrow` vs `fact4k_dense` | `+0.000%` | `NaN` | `1.00000` | — | `1.00000` | — | ⚪ Ceiling Null (`100%` vs `100%`) |
| `H3.2` | C | `fact4k_narrow` vs `fact4k_wide` | `+0.000%` | `NaN` | `1.00000` | — | `1.00000` | — | ⚪ Ceiling Null (`100%` vs `100%`) |

---

## 4. Mechanistic Analysis: Gains, OOD Regression, PTQ, Facts & Latency

### 4.1 Seen-vs-Unseen N-gram & Cross-Seed Hardest-10% Buckets (`val.bin`, 3 Seeds)

`hard10%` uses leave-one-seed-out `3d_mps_baseline` anchoring; all N-gram buckets come strictly from `train.bin` (`40M` tok) counts:

| Arm (Δ NLL vs control, nats/tok) | `hard10%` (10.0%) | `2g_unseen (t>0)` (4.1%) | `2g_rare 1..5` (6.8%) | `2g_freq >50` (72.7%) | `3g_unseen` (28.0%) | `3g_rare 1..5` (20.9%) | `3g_mid 6..50` (25.7%) | `3g_freq >50` (25.4%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3d_mps_direct_ag` (vs `base`) | `+0.0068` | `-0.006` | `-0.0032` | `-0.0041` | `-0.0068` | `-0.0014` | `-0.0029` | `-0.0037` |
| `3d_dense_iso_active` (vs `base`) | `-0.0026` | `-0.009` | `-0.0056` | `-0.0074` | `-0.0097` | `-0.0049` | `-0.0074` | `-0.0058` |
| `3d_engram_wide` (vs `base`) | `-0.0334` | `+0.006` | `+0.0004` | `-0.0353` | `-0.0066` | `-0.0193` | `-0.0440` | `-0.0484` |
| **`3d_engram_narrow`** (vs `base`) | **`-0.0496`** | `+0.0224` (`p=0.084`) | **`+0.0110` (`p=0.016`)** | **`-0.0491`** | `-0.0060` | **`-0.0258`** | **`-0.0716`** | **`-0.0668`** |
| **`3d_engram_large`** (vs `base`) | **`-0.0725`** | **`+0.0418` (`p=0.043`)** | `+0.0045` | **`-0.0663`** | `-0.0100` | **`-0.0473`** | **`-0.1117`** | **`-0.0802`** |
| **`3d_engram_narrow_plus_ag`** (vs `base`) | **`-0.0566`** | `+0.010` | `+0.0055` | **`-0.0539`** | **`-0.0145`** | **`-0.0304`** | **`-0.0771`** | **`-0.0688`** |
| **`3d_htpp_engram_narrow`** (vs `isoflop`) | — | **`+0.1008` (`p=0.011`)**\* | `+0.0265` (`p=0.058`) | **`-0.1670`** | **`+0.0004` (`p=0.914`)** | **`-0.1306`** | **`-0.2528`** | **`-0.1865`** |

*\*HTPP `2g_unseen` row includes `t=0` (`4.5%` of `278,528` val tokens).*

**Key Mechanistic Insights (Corrected per `REVIEW_3D.md` H2):**
1. **Huge Seen-N-gram Offloading:** Engram gains scale `11×` from unseen 3-grams (`-0.0060`) to seen 3-grams (`-0.0716 / -0.0668`), and `4×` more rows (`large`) nearly doubles rare 3-gram gain (`-0.0258 → -0.0473`, `p = 0.00059`).
2. **Real OOD Generalization Trade-Off (`11.3%` Unseen/Rare 2-Grams):** Contrary to a naive collision-only story, **larger tables and High-TPP amplify unseen-2-gram regression** (`+0.0224` `narrow` → `+0.0418` `large` `p=0.043` → **`+0.1008` HTPP `p=0.011`**), while HTPP shows **zero gain on unseen 3-grams (`+0.0004`)**. Why? `1.34M` unique trained 2-grams saturate `99.52%` of buckets even at `M=262k`, so an unseen 2-gram lands on a *sharper*, higher-confidence wrong-2-gram row (`large` `gate_mean=0.70`, `On-Off=-18.48`) rather than a washed-out 82-way average (`wide` `gate_mean=0.48`). Adding `direct_ag` halves the unseen-2g penalty (`+0.010`) and unlocks `-0.0145` on unseen 3-grams (`p=0.025`), and Gate 3F must benchmark **true out-of-domain text/code** and test Engram dropout / gate regularization!

### 4.2 PTQ Robustness (`W4A8 − FP32` Absolute PPL & Relative Nat `log(W4/FP32)` Gaps)

| Arm | FP32 PPL | `W4A8+RAM8` Abs Gap | Relative Nat Gap `log(W4/FP32)` | `INT4 − INT8` Table Δ | Rel Nat Gap vs Control (`p`) |
|---|---:|---:|---:|---:|---|
| `3d_mps_baseline` (`6L`) | `43.549` | `+1.623` | `0.0366` | — | ref |
| `3d_engram_narrow` (`6L`) | `41.739` | `+1.322` | `0.0312` | `+0.013` | `-0.0054` (`p = 0.093`, ns vs base) |
| `3d_engram_large` (`6L`) | `40.939` | `+1.202` | `0.0289` | `+0.018` | `-0.0077` (`p = 0.069`, ns vs base) |
| `3d_htpp_dense_4L_isotok` (`4L`) | `45.652` | `+5.184` | `0.1075` | — | ref (iso-tok) |
| `3d_htpp_dense_4L_isoflop` (`4L`) | `45.375` | `+5.206` | `0.1086` | — | ref (iso-FLOP) |
| **`3d_htpp_engram_narrow`** (`4L`) | **`39.736`** | **`+3.322`** | **`0.0803`** | **`+0.082`** | **`-0.0273` vs isoTok (`p=0.00064`), `-0.0284` vs isoFLOP (`p=0.0481`)** |

At `6L`, part of the absolute PPL gap reduction is scale-driven (relative nat gap vs baseline is directional, `p = 0.069–0.093`), whereas at **High-TPP `4L`** — at exact matched `48M` tokens — Engram **significantly cuts true relative nat quantization loss** (`0.0803` vs `0.1075`, `p = 0.00064`), and quantizing tables to INT4 adds only `+0.013`–`+0.082` PPL!

### 4.3 Synthetic Entity-Fact Associative Table Recall (Pre-Reg 4k + Exploratory 32k)

| Experiment & Arm (3 seeds `42,43,44`) | Fact Exact-Match (FP32) | Fact `W4A8+RAM8` | Fact `W4A8-all` | Fact NLL | `Engram-Off` Acc | Pure WikiText `val_ppl` |
|---|---:|---:|---:|---:|---:|---:|
| **Pre-Reg Family C (`4,096` facts, `1k` st):** | | | | | | |
| `3d_fact_dense_4L` | `100.00%` | `99.52%` | — | `0.1398` | — | `122.202 ± 5.10` |
| `3d_fact_engram_narrow` (`16,384×32`) | `100.00%` | **`99.98%`** | `99.98%` | **`0.0944`** | **`6.08%`** | **`113.447 ± 5.36`** (`-8.76, p=0.0018`) |
| `3d_fact_engram_wide` (`4,096×128`) | `100.00%` | `99.98%` | `99.98%` | `0.0953` | `12.93%` | `119.440 ± 12.17` |
| **Exploratory Post-Hoc (`32,768` facts, `1.5k` st):** | | | | | | |
| `3d_exp_fact32k_dense_4L` | **`9.36% ± 9.34`** | `5.82%` | — | `6.6063` | — | `267.845 ± 131.1` |
| **`3d_exp_fact32k_engram_narrow`** (`65,536×32`) | **`99.97% ± 0.02`** | **`99.94%`** | **`99.94%`** | **`0.0618`** | **`0.04%`** | **`236.345 ± 103.7`** |
| `3d_exp_fact32k_engram_wide` (`16,384×128`) | `99.93% ± 0.02` | `99.64%` | `99.62%` | `0.0945` | `0.15%` | `307.397 ± 158.7` |

*Scope note (M4):* Because `(e1, e2, rel) -> val` directly matches Engram's `order=3` lookup key, this benchmark verifies **mechanical static-table offloading** rather than paraphrase/reasoning recall. On `32k` facts, `narrow` breaks the dense memorization wall (`99.97%` vs `9.36%`, `p = 0.0035`; `Off = 0.04%`) and achieves **`34.7%` lower fact NLL** than `wide` (`0.0618` vs `0.0945`, `p = 0.0116`; `wide` is `+53.1%` higher), while `narrow` vs `wide` differences on 32k accuracy (`p = 0.114`), W4A8 accuracy (`p = 0.127`), and noisy WT_PPL (`p = 0.506`) are non-significant.

### 4.4 Decode Latency & Host-RAM Offload Overhead (3 Seeds, `B=1` & `B=32`, FP32 Unified Memory)

| Arm (`6L`, `d=384`) | `B=1` MPS (`ms/tok`) | `B=1` CPU Host-RAM (`ms/tok`) | `B=1` Full CPU (`ms/tok`) | `B=32` MPS (`tok/s`) | `B=32` CPU Host-RAM (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `3d_mps_baseline` | `1.242` | — | `1.276` | `21,691` | — |
| `3d_mps_direct_ag` | `1.389` | — | `1.351` | `18,958` | — |
| `3d_engram_narrow` (`17 MiB` I8) | `1.802` (`1.45×`) | `1.835` (`+1.8%` vs MPS) | `1.504` (`1.18×`) | `15,178` (`0.70×`) | `15,409` (`+1.5%` vs MPS) |
| `3d_engram_wide` (`16.25 MiB` I8) | `1.817` (`1.46×`) | `1.898` (`+4.5%` vs MPS) | `1.582` (`1.24×`) | `15,032` (`0.69×`) | `14,565` (`-3.1%` vs MPS) |
| **`3d_engram_large`** (`68 MiB` I8) | `1.813` (`1.46×`) | **`1.804` (`-0.5%` vs MPS)** | `1.579` (`1.24×`) | `15,483` (`0.71×`) | `14,920` (`-3.6%` vs MPS) |
| `3d_engram_narrow_plus_ag` | `2.048` (`1.65×`) | `2.051` (`+0.1%` vs MPS) | *(not benchmarked)* | `13,896` (`0.64×`) | `13,057` (`-6.0%` vs MPS) |

**Deployment Caveats (M2):** (1) Eager PyTorch pays substantial kernel-launch overhead (`1.45×`–`1.65×` B=1 MPS, `1.18×` CPU, `-30%` to `-36%` B=32) despite only `+1.52%` MACs -> production requires a fused hash+gather+conv kernel. (2) These benchmarks ran FP32 tables on unified-memory Apple Silicon without INT4/INT8 CPU dequantization or discrete-GPU PCIe transfer; discrete GPUs require async Layer-0 CPU prefetch (not yet implemented in `models_3d.py`).

---

## 5. Dual-Transfer Scorecard (Audit-Aligned) & Revisit Conditions

| Mechanism | Target A (`≤500M` Small LLM) | Target B (`bemtevi v2` Edge ASR W4A8) | Evidence & Rationale |
|---|---|---|---|
| **`DeepSeek Engram`** (L1–L2, `2g+3g`, INT4/INT8 RAM) | **`PROMOTE` (with RAM-budget & OOD caveats)** | **`CONDITIONAL` (weak, Decoder-only; `DROP` Acoustic Encoder)** | **Target A:** `-1.49` to `-2.29` PPL (`6L`) & `-5.64` FP32 / `-7.52` W4A8 (`4L` HTPP) vs iso-FLOP dense (`p_holm_all ≤ 0.0069`), `+0.013` INT4 table cost, real High-TPP W4 relative-nat gap reduction (`p=0.00064`). **Caveats:** `2.5×`–`6.8×` total deployed bytes, `11.3%` unseen/rare 2-gram regression, `1.45×` eager latency. **Target B:** Acoustic Mel frames have no discrete N-grams (`DROP`); RNN-T decoder could use `4–9 MiB` INT4 for rare PT-BR entities, but `9 MiB` is `15–20%` of `bemtevi v2`'s strict `45–60 MiB` ONNX bundle and needs ONNX custom-op + CPU RTF validation. |
| **`HashTrace` Tall-Narrow Sizing** (`4× rows × ¼× width`) | **`PROMOTE` (re-check `wide` at `lr=3e-3` in 3F)** | **`CONDITIONAL` (if Engram used in decoder)** | Beats exact iso-table-param `wide` by `-0.545` PPL (`p_holm_lm=0.0146`, `p_holm_all=0.0437`; W4 `0.0538`) with `4×` fewer active proj params & `-4.5%` MACs. |
| **`Engram + R=1 direct_ag` Composition** | **`PROMOTE` (additive default pair)** | **`CONDITIONAL`** | Cleanly **additive** (`interaction p=0.282`), Holm-sig over `narrow` on FP32 (`ph_all=0.0230`) & `W4+RAM8` (`ph_lm=0.0413`), halves `2g_unseen` penalty. |
| `Engram Wide` (`16,384×128`) | **`DROP`** | **`DROP`** | Strictly dominated by `narrow` on PPL, active FLOPs, and fact NLL. |

**Exact Revisit & Gate 3F Carry-Forward Conditions:**
- **Gate 3F (`Target A`):** Carry forward **`Engram_narrow` + `R=1 direct_ag`** with: (1) `engram_lr = 3e-3` + **true sparse table updates** (plus a `wide` check at `3e-3`), (2) mandatory **out-of-domain / novel-bigram eval** + Engram dropout/gate regularization to mitigate `ng2_unseen` regression, (3) **iso-total-byte dense reference** alongside iso-active-FLOP controls, (4) uniform `bs=16` (`282,624`-tok) eval across all families, and (5) quantized-table + fused-op decode benchmarking!
- **Target B (`bemtevi v2`):** Revisit Engram ONLY if Phase 4 error analysis shows ≥0.3pp CER lost on recurring PT-BR proper nouns/acronyms AND `4–9 MiB` INT4 fits inside the `≤60 MiB` ONNX package with fused ONNX int64-hash+gather preserving CPU RTF.
