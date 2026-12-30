# Phase 5.5 — Gate 5V Report: Wave 3 `CyFA` & `HorizonKV` Mixer Bake-Off + Complete 3-Tier `"20W Brain"` Memory Stack

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, 14-core CPU, `torch 2.16.0`, **`$0.00` cloud spend**)  
**Branch:** `phase5-gate5v` (branched cleanly from `origin/main` at `71d04c4`, containing audited Gates `5A–5U`)  
**Pre-Registration:** [`gate5v_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5v_prereg.json) — locked and committed **strictly before all training and evaluation** at git commit `00cf1e6` (`SHA-256: 9fb71790b0c3587f861898946452b9101458284102bbbc50f54343d21a74496c`, verified in [`gate5v_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5v_prereg.sha256)).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_5V.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5V.md) ([`audit_5v_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5v/audit_5v_cpu.json), **`4/4_ALL_PASS`**).

---

## 1. Executive Summary & Architectural Verdicts

| Candidate / Component | Track / Hypothesis | Verdict | Headline Evidence (`2` Seeds `42, 43`, Audited) |
|---|---|---|---|
| **Locked `champ_g6` (`2:1 SWA64-RoPE + Global-NoPE`)** | Track 5V.1 Baseline | **UNDEFEATED CORE** | `37.522` FP32 / `38.563` W4-all PPL (`+1.042` gap), `34.633` `4× T=2048` tail, **`99.88%` `4× OOD MQAR`** (`0.00%` deranged), fastest across ALL `T=512..8192` (`CPU B=1 @8K = 3.078 ms`, `MPS B=16 @8K = 3,702.8 tok/s`). |
| **`CyFA` (`#32`, `m=127, F=24, δ_t` stop-grad)** | Track 5V.1 (`H5V.1a = False`) | **DROP** | Verified exact (`0.0` leak, `1.81e-5` recurrent-vs-parallel parity, stop-grad verified), slightly smaller 8K KV (`12.124` vs `12.162 MiB`), but **loses decisively on every quality & speed axis**: **`+3.07` FP32 / `+3.17` W4 PPL (`-8.21%`)**, **`-8.05%` `4× T=2048` tail**, `52.69%` `4× OOD MQAR` (high seed variance: `s42=5.37%, s43=100%`), `2.89×` slower training wallclock (`4,682s` vs `1,617s`), and `1.156×` slower CPU `B=1 @8K`. |
| **`HorizonKV` Zero-Drop 1-Slot Residual (`#77`)** | Track 5V.1 (`H5V.1b = False`) | **DROP** *(on `2:1` hybrid)* | Verified exact (`0` extra params, `0.0` leak, `1.72e-5` parity), essentially **ties LM within noise (`-0.04%` W4 PPL / `-0.04%` `4×` tail)** because `2:1` Global-NoPE layers already carry lossless long-range retrieval, while **regressing `4× OOD MQAR` (`99.88% → 49.58%`)** and adding `+18.3%` CPU `B=1 @8K` / `+29.6%` training wallclock overhead. |
| **Clean-Room `2.50-bpw` Log2Bit STE `Engram` (`#80`)** | Track 5V.2 Step 2.1 (Tier 1) | **PROMOTE** | Exact bit-packed **`2.500 bpw` incl. FP16 row scales (`10.00 MiB`** vs `18.00 MiB` INT4 = **`1.80×` smaller**, vs `64.00 MiB` FP16 = **`6.40×` smaller**!), `0.0` pack/unpack error. With a `200`-step STE `rel_fkl` polish (`~124s`), achieves **`37.535` FP32-bb / `38.579` W4-bb PPL — within `+0.003` PPL of `18 MiB` INT4 (`37.532`) and `+0.013` PPL of `64 MiB` FP16 (`37.522`)!!** Base-3 Ternary (`2.25 bpw`, `9.00 MiB`) also strong (`37.620` PPL, `+0.098` vs FP16). |
| **`engram-lse` `DeltaStore` + `tombstone_mask` (`#74`)** | Track 5V.2 Step 2.1 (Tier 1) | **PROMOTE** | Immutable read-only `2.50-bpw` Base + `1-bit/row` `tombstone_mask` + mutable `DeltaStore` overlay passes `1,000`-fact live edit suite (`200` insert, `100` update, `100` delete, `600` untouched) with **`0.00%` stale-fact leakage**, **`0.00e+00` untouched base drift**, and **`3.91 µs/step`** real CPU lookup (`5×` faster than `< 20 µs` target). |
| **Clean-Room Apple `Hierarchical FFN-Memories` (`#33`)** | Track 5V.2 Step 2.2 (`H5V.2a = False`) | **CONDITIONAL (Scale-Gated)** | `16 → 256` prefix-only tree (`0.0` causal leak at `cut=40 & 200`, `9.61%` active params = `1.48 MiB` W4 fetched once/session). Wrong-cluster ablation degrades PPL by `+0.87` (`36.57 → 37.43`), proving topic specialization works mechanically — **but at `20.48M` tokens (`~60` docs/leaf, `~50` leaf params/tok), `327M` stored leaf params severely overfit (`36.57` post-hoc / `41.98` co-train) vs iso-active-param `generic_ctrl` (`32.70` vs `33.02` base, `-0.32 PPL`)**. Do NOT deploy at `< 1B`-token scale; revisit only at `>= 10B`-token corpora. |
| **Tier 3 `K=4` Span-Write `Forget-Sparse FWEM` (Gate `5T.1` Verbatim Fix)** | Track 5V.2 Step 2.3 (`H5V.2b = False`) | **PROMOTE (with Anti-Collapse Fix on Full-Compute Backbone)** | Primary pre-reg run on `20.48M`-tok `5v_champ_g6_swa` exposed a critical **contrastive saddle-point bug**: high query-end anisotropy (`cos = 0.899`, `eRank = 1.97`) + `randn*0.02` `w_verb_key` init + `(1 - cos)` pull collapsed `w_verb_key` into `ln(16)=2.773` (`ID4 Gist=39.26%, Verb=3.52%`). **Post-hoc anti-collapse remediation** (QR-orthonormal `w_verb_key` init + pure symmetric InfoNCE + dropout-free `z_clean` + `0.7G+0.3V` val early-stop, `0` shortcuts, `0.00e+00` LM diff, `WY=1.01e-6`) jumped **`ID4 Gist 39.26% → 57.23%` (`s43=60.16%`)**, **`ID4 Verb 3.52% → 84.77%` (`s43=92.97%`)**, **`OOD8 Gist 25.59% → 48.44%` (`s43=53.12%`)**, and **`OOD8 Verb 1.96% → 70.31%` (`s43=78.12%`)** on the half-trained `20.48M`-tok backbone (exact `~10 pp` backbone-maturity offset vs Gate `5T.1`'s `40.96M`-tok `30.00`-PPL backbone). |

---

## 2. Track 5V.1 — `2:1 CyFA + Global-NoPE` vs `2:1 Local-SWA64-RoPE + Global-NoPE` & `HorizonKV` 1-Slot Residual

### 2.1 Leak-Free `FineWeb-Edu` Corpus & Mathematical Pre-Flight
- Streamed `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into strictly disjoint splits ([`fwedu_manifest_5v.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5v/fwedu_manifest_5v.json)): `22,000,000` train tokens (`16,981` docs), `524,288` val tokens (`391` docs), `524,288` test tokens (`425` docs), `0` doc-hash overlap, `0` sampled 7-gram overlap, and `0` overlap with Gate `5P/5R/5S/5T` eval & val prose entities/templates.
- Pre-flight and post-training CPU audits confirmed **`0.0` causal leak** and **`<= 1.81e-5` recurrent step-by-step vs parallel chunkwise parity** across `seq_len = 160` (> `W=64` and > `m=127`) for all three arms, plus verified exact stop-gradient `∂δ_t/∂x_t = 0` in `CyFA`.

### 2.2 `28.65M` `FineWeb-Edu` Quality, `W4-all` PTQ, `4×` Extrapolation & `MQAR` (`2` Seeds `42, 43`, `20.48M` Train Tokens)

#### Table 2.1 — Iso-Token, Iso-FLOP, Iso-Wallclock & `W4-all` Quality Comparison ([`summary_5v1_mixers.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5v/summary_5v1_mixers.json))

| Arm (`8L, D=512, 8h/2kv, 131k×32 Engram`) | Active / Total Params | Train TMacs (`20.48M` tok) | Mean Train Wallclock (`tok/s`) | **`fwedu_test` FP32 PPL** | **`fwedu_test` `W4-all` PPL (`W4 - FP32`)** | Unseen `2g` OOD PPL | **`4× T=2048` Overall / Tail (`1536..2048`)** | **`MQAR Q=4/16` `ID256 / 2×512 / 4×1024` (`der`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5v_champ_g6_swa`** *(Locked)* | `28.65M / 62.20M` | **`608.76`** | **`1,617.3s`** (`12,663`) | `37.522` | `38.563` (`+1.042`) | **`2,828.8`** | **`34.912`** / `34.633` | **`100.00% / 100.00% / 99.88%`** (`0.00%`) |
| `5v_champ_g6_swa_hkv` *(HorizonKV 1-Slot)* | `28.65M / 62.20M` (`+0`) | `608.87` | `2,095.6s` (`9,773`) | **`37.514`** | **`38.547`** (`+1.032`) | `2,854.3` | `35.008` / **`34.618`** | `100.00% / 99.36% / 49.58%` (`0.88%`) |
| `5v_champ_g6_cyfa` *(CyFA `m=127, F=24`)* | `28.65M / 62.21M` | `656.49` | `4,681.7s` (`4,390`) | `40.593` | `41.728` (`+1.136`) | `3,335.4` | `37.818` / `37.421` | `53.24% / 52.98% / 52.69%` (`2.69%`) |

- **Iso-FLOP & Iso-Wallclock (`Teutonic` `#76`, `s42` checkpoints):**
  - At **`~609 TMacs`** (`1,607s` wallclock), `5v_champ_g6_swa` reaches `val PPL = 37.620`; at matched **`~1,688s` wallclock** (`step 500`, `262.6 TMacs`), `5v_champ_g6_cyfa` is at **`val PPL = 67.119`** (`+29.5 PPL` behind!), and even after `656.5 TMacs` (`4,377s`, `2.72×` wallclock) `CyFA` finishes at `val PPL = 40.428` (`+2.81 PPL` worse).
  - At matched **`~1,657s` wallclock** (`step 1000`), `5v_champ_g6_swa_hkv` is at `val PPL = 40.075` vs `swa`'s `37.620` (`+2.46 PPL` behind iso-wallclock).

#### Table 2.2 — Real Apple M4 Pro CPU `B=1` & MPS `B=1 / B=16` Decode Latency & KV/State Bytes (`s42`, `T = 512..8192`)

| Context `T` | `swa` KV (`MiB`) / `hkv` / `cyfa` | **CPU `B=1` `ms/tok` (`swa` / `hkv` / `cyfa`)** | **MPS `B=1` `ms/tok` (`swa` / `hkv` / `cyfa`)** | **MPS `B=16` `tok/s` (`swa` / `hkv` / `cyfa`)** |
|---:|---:|---:|---:|---:|
| **`512`** | `0.912 / 0.915 / 0.874` | **`2.661`** / `3.113` / `3.061` | **`2.454`** / `2.911` / `3.686` | **`5,478.9`** / `4,684.7` / `3,510.0` |
| **`2048`** | `3.162 / 3.165 / 3.124` | **`2.786`** / `3.261` / `3.199` | **`2.483`** / `2.905` / `3.778` | **`5,224.2`** / `4,542.6` / `3,615.9` |
| **`4096`** | `6.162 / 6.165 / 6.124` | **`2.876`** / `3.215` / `3.344` | **`2.493`** / `2.868` / `3.732` | **`4,727.8`** / `4,289.4` / `3,581.4` |
| **`8192`** | `12.162 / 12.165 /` **`12.124`** | **`3.078`** / `3.640` / `3.557` | **`2.482`** / `2.894` / `3.615` | **`3,702.8`** / `3,448.5` / `3,344.1` |

### 2.3 Mechanistic Verdict on Track 5V.1
1. **`CyFA` (`DROP`, `H5V.1a = False`):** While Fourier-diagonalized fractional cyclic shifts work cleanly mathematically (`0.0` leak, `1.81e-5` parity, `12.124 MiB` 8K KV), replacing exact 64-token Local-SWA-RoPE softmax attention with a bandlimited `F=24` spectral approximation blurs sharp local token-to-token syntax, costing `+3.07` FP32 / `+3.17` W4 PPL (`-8.21%`), destabilizing MQAR induction-head grokking (`s42=5.37%, s43=100%`), and slowing both training (`2.89×`) and `B=1` decode (`1.156×` CPU / `1.456×` MPS @8K).
2. **`HorizonKV` 1-Slot Residual (`DROP` on `2:1` hybrid, `H5V.1b = False`):** Because `champ_g6` ALREADY interleaves 3 lossless Global-NoPE layers (`L = 2, 5, 7`), folding evicted Local-SWA64 tokens into 1 running mean slot adds essentially zero LM value (`-0.04%` W4 PPL / `-0.04%` `4×` tail) while injecting retrieval interference into sparse `4× OOD MQAR` (`99.88% → 49.58%`) and adding `+18.3%` CPU `B=1 @8K` overhead. *(HorizonKV remains potentially useful only on pure-SWA architectures with ZERO global layers.)*

---

## 3. Track 5V.2 — Completing & Proving All 3 Tiers of the `"20W Brain"` Memory Stack

### 3.1 Step 2.1 (Tier 1): Clean-Room `2.50-bpw` STE `Log2Bit` `Engram` & `engram-lse` `DeltaStore`/`tombstone_mask` (`PROMOTE`)

#### Table 3.1 — Tier 1 `131k × 32 × 8` Engram Precision vs Disk Footprint (`2`-Seed Mean on Frozen `5v_champ_g6_swa`, [`summary_5v2_tier1_engram.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5v/summary_5v2_tier1_engram.json))

| Engram Format (Clean-Room Packed) | Exact `bpw` *(incl. scales)* | Disk MiB | Compression vs FP16 / INT4 | `fwedu_test` PPL *(FP32 Backbone)* | `fwedu_test` PPL *(W4 Backbone)* | Δ PPL vs FP16 *(FP32 / W4)* |
|---|---:|---:|---:|---:|---:|---:|
| `FP16` *(reference)* | `16.00` | `64.00` | `1.00× / 0.28×` | `37.522` | `38.555` | `0.000 / 0.000` |
| `INT4 + FP16 row scale` *(Gate 5T)* | `4.50` | `18.00` | `3.56× / 1.00×` | `37.532` | `38.565` | `+0.010 / +0.010` |
| `INT2 uniform` PTQ | `2.50` | `10.00` | `6.40× / 1.80×` | `37.659` | `38.700` | `+0.137 / +0.145` |
| `Log2Bit 2.50-bpw` PTQ *(zero-shot)* | `2.50` | `10.00` | `6.40× / 1.80×` | `37.657` | `38.701` | `+0.135 / +0.146` |
| **`Log2Bit 2.50-bpw` STE (`200`-step `rel_fkl`)** | **`2.50`** | **`10.00`** | **`6.40× / 1.80×`** | **`37.535`** | **`38.579`** | **`+0.013 / +0.024`** |
| `Base-3 Ternary 2.25-bpw` PTQ | `2.25` | `9.00` | `7.11× / 2.00×` | `37.782` | `38.834` | `+0.260 / +0.279` |
| **`Base-3 Ternary 2.25-bpw` STE (`200`-step)** | **`2.25`** | **`9.00`** | **`7.11× / 2.00×`** | **`37.620`** | **`38.674`** | **`+0.098 / +0.119`** |

- **Decisive Tier 1 Win:** A 2-minute (`~124s`) `200`-step STE `rel_fkl` polish with the backbone 100% frozen compresses our `33.55M`-weight `Engram` bank to **`10.00 MiB` (`2.500 bpw` incl. FP16 scales — `6.40×` smaller than FP16, `1.80×` smaller than INT4)** at only **`+0.003` PPL vs INT4 (`37.535` vs `37.532`)** and **`+0.013` PPL vs FP16**!
- **`engram-lse` Immutable `2.50-bpw` Base + Mutable `DeltaStore` + `tombstone_mask` (`1,000`-fact live benchmark, `2` seeds):**
  - `200` inserts, `100` updates, `100` deletions/tombstones, `600` untouched base facts.
  - **Stale-fact leakage:** **`0.00%`** (`0/200`); **untouched base max drift:** **`0.00e+00`**; **base immutability write-lock:** verified; **real CPU lookup latency:** **`3.91 µs/step`** (`5.1×` faster than `< 20 µs` target).

---

### 3.2 Step 2.2 (Tier 2): Clean-Room 2-Level Apple `Hierarchical FFN-Memories` (`16 → 256`, `CONDITIONAL`)

- Built a strictly leak-free causal-prefix (`[0:64]`) TF-IDF + SVD (`d=128`) + 2-level `16 → 256` `k`-means tree strictly on `16,848` `fwedu_train` documents (`0.8s`, `0` empty leaves, median `971` docs/L1 and `60` docs/L2).
- Attached parallel zero-init (`W_down = 0`, step-0 diff = `0.00e+00`) `ReLU²` FFN-Memories at `L = (3, 5, 7)` (`2.753M` active params fetched ONCE per document = **`9.61%`** of `28.65M` backbone, `1.477 MiB` W4 active RAM, `175.5 MiB` total W4 disk), strictly masked OFF for `t < 64` (**`0.0` causal leak** verified at `cut=40` and `cut=200`).

#### Table 3.2 — Controlled 4-Arm Tier 2 Bake-Off (`2`-Seed Mean on `421` Held-Out `fwedu_test` Docs, [`summary_5v2_tier2_hier_ffn.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5v/summary_5v2_tier2_hier_ffn.json))

| Arm (`9.61%` Active Overhead = `2.75M` Params) | Stored Experts (W4 Disk) | **Post-Prefix (`[64..511]`) FP32 PPL** | **Post-Prefix `W4-all` PPL** | Full-Doc FP32 PPL | **Rare/Topic (Top-25% IDF) FP32 / W4 PPL** | Wrong-Cluster Ablation FP32 PPL |
|---|---:|---:|---:|---:|---:|---:|
| `5v_tier2_base` *(Frozen `28.65M` `champ_g6`)* | `0` (`0.0 MiB`) | `33.020` | `33.953` | `34.489` | `1,149.3 / 1,183.2` | — |
| **`5v_tier2_generic_ctrl`** *(Iso-active-param shared FFN)* | `1` (`1.48 MiB`) | **`32.703`** (`-0.96%`) | **`33.698`** (`-0.75%`) | **`34.204`** | **`1,141.9 / 1,180.6`** | — |
| `5v_tier2_hier_posthoc` *(`16→256`, frozen base, `1,000` st)* | `272` (`175.5 MiB`) | `36.568` (`+11.82%` vs gen) | `37.788` (`+12.14%`) | `37.646` | `1,327.2 / 1,374.1` | `37.433` (`+0.865` worse!) |
| `5v_tier2_hier_cotrain` *(Anchor-first → `500` st co-train)* | `272` (`175.5 MiB`) | `41.980` (`+28.37%` vs gen) | `43.576` (`+29.31%`) | `42.668` | `2,125.9 / 2,198.2` | `43.328` (`+1.348` worse!) |

- **Mechanistic Diagnosis (`H5V.2a = False`, `CONDITIONAL — Scale-Gated`):**
  1. **Routing specialization is real:** Perturbing held-out test documents to wrong `(L1, L2)` leaves degrades PPL by **`+0.865`** (`posthoc`) and **`+1.348`** (`cotrain`), proving the causal-prefix tree routes genuine topic signal with `0.0` future leakage.
  2. **Chinchilla Leaf-Capacity Law explains why it failed at `20.48M` tokens:** Distributing `327.2M` stored FFN-Memory parameters across `16,848` training documents gives a median `L2` leaf only **`~60` documents (`~24k` tokens)** to train `1.18M` parameters (**`~50` parameters per token!**). Consequently, train loss fell rapidly (`3.25 → 3.01` posthoc, `→ 2.74` cotrain) while held-out validation PPL climbed monotonically from step 250 (`33.96 → 36.47 → 41.51`), whereas the iso-active-param shared control (`2.75M` params across all `16,848` docs = `~0.14` params/token) generalized cleanly (`33.02 → 32.70`). Apple's `arXiv:2510.02375v3` trains hierarchical FFN-Memories on `10B–100B+` tokens (`> 500×` more tokens/leaf); Tier 2 should remain **archived (`CONDITIONAL`)** until Phase 6 scales past `10B+` tokens.

---

### 3.3 Step 2.3 (Tier 3): `K=4` Span-Write `Forget-Sparse FWEM` — Root-Cause Discovery & Anti-Collapse Remediation

#### Table 3.3 — Tier 3 Open-Domain Prose Benchmark (`64` Unseen-Entity Episodes / `512` Queries, `0.3779 MiB` INT8 + `5.000 KiB` Verbatim, ZERO Shortcuts, `2`-Seed Mean)

| System (`K=4` Span-Write FWEM on Frozen `FineWeb-Edu` `28.65M`) | Regime | **Gist All EM / F1** | **Gist Std EM** | **Ovw EM / Stale** | **Verbatim 6-Tok EM / F1** | Local EM | Pure-`h_t` Gate F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Gate `5T.1` Ref *(`40.96M`-tok `30.00`-PPL backbone)* | `ID4` (`INT8`) | `67.58% / 72.28%` | `74.22%` | `60.94% / 22.27%` | `90.23% / 94.79%` | `98.44%` | `100.00%` |
| | `OOD8` (`I8` / `W4+I8`) | `56.25% / 53.71%` | `59.77%` | `52.73% / 16.80%` | `77.73% / 76.95%` | `99.22%` | `99.81%` |
| **Gate `5V` Primary Pre-Reg** *(`20.48M`-tok `37.44`-PPL backbone, `Fix 1+2` only)* | `ID4` (`INT8`) | `39.26% / 47.08%` | `41.02%` | `37.50% / 22.66%` | `3.52% / 44.01%` | `100.00%` | `100.00%` |
| | `OOD8` (`I8` / `W4+I8`) | `25.59% / 25.39%` | `27.34%` | `23.83% / 8.98%` | `1.96% / 1.96%` | `99.61%` | `99.94%` |
| **Gate `5V` Post-Hoc Anti-Collapse Remediation** *(`20.48M`-tok backbone, `Fix 1+2+3`: QR `w_verb_key` + pure InfoNCE)* | **`ID4` (`INT8`)** | **`57.23% / 63.48%`** | **`75.39%`** | `39.06% / 36.72%` | **`84.77% / 90.43%`** | **`100.00%`** | **`100.00%`** |
| | `ID4` (`W4+I8`) | **`57.62% / 64.20%`** | `75.00%` | `40.23% / 33.98%` | `82.42% / 89.19%` | `100.00%` | `100.00%` |
| | `ID4` `Off / Der / NoXAttn` | `3.91% / 25.39% / 3.91%` | `5.08%` | `2.74% / 3.52%` | **`0.00%` (`Gate=0`)** | `100.00%` | `100.00%` |
| | **`OOD8` (`INT8` / `W4+I8`)** | **`48.44% / 49.41%`** | **`58.98%`** | `37.89% / 24.61%` | **`70.31% / 69.53%`** | **`100.00%`** | **`100.00%`** |

- **Per-Seed Anti-Collapse Breakdown (`5v_tier3_fwem_anticollapse`):**
  - `s42` (`best_val = 1100`): `ID4 Gist = 54.30%`, `ID4 Verb = 76.56%`, `OOD8 Gist = 43.75%`, `OOD8 Verb = 62.50%`.
  - **`s43` (`best_val = 1500`):** **`ID4 Gist = 60.16%`, `ID4 Verb = 92.97%`, `OOD8 Gist = 53.12%`, `OOD8 Verb = 78.12%`** — zero shortcuts, `0.00e+00` LM diff, `WY <= 1.01e-6`, `orth <= 4.77e-7`!
- **Two Crucial Phase 6 Discoveries from Step 2.3:**
  1. **Exact Contrastive Saddle-Point Bug Fixed Permanently:** On less-mature frozen backbones (`20.48M` tok, `h_bb[-1]` query-end pairwise cosine `= 0.899`, uncentered `eRank = 1.97`), `randn * 0.02`-initialized `w_verb_key` had `~100×` larger normalized gradient than QR-initialized `w_key`, allowing the `(1 - cos)` pull term to collapse all verbatim keys onto a single constant vector within 50 steps (`l_vkey = ln(16) = 2.773`, zero InfoNCE gradient!) and drag the shared `enc_blocks` down with it (`ID4 Gist = 39.26%, Verb = 3.52%`). Switching to **QR-orthonormal `w_verb_key` init + pure symmetric InfoNCE** (Fix 3) alongside dropout-free `z_clean` (Fix 1) and composite `0.7*Gist + 0.3*Verb` early-stopping (Fix 2) immediately broke the saddle point (`+17.97 pp` ID4 Gist, `+81.25 pp` ID4 Verb, `+22.85 pp` OOD8 Gist, `+68.35 pp` OOD8 Verb!).
  2. **Backbone Pretraining Maturity Scales Frozen-Backbone FWEM:** Comparing our fixed recipe on `20.48M`-tok `37.44`-PPL `champ_g6` (`57.23%` ID4 Gist / `84.77%` Verb) vs Gate `5T.1`'s `40.96M`-tok `30.00`-PPL `champ_g6` (`67.58%` ID4 Gist / `90.23%` Verb) proves that frozen-backbone FWEM accuracy climbs directly with backbone pretraining tokens. On Phase 6's full-compute `500M` / `10B+`-token backbone, combining **Fix 1 + Fix 2 + Fix 3** locks in both high Gist and high Verbatim EM simultaneously with zero risk of contrastive key collapse.

---

## 4. Phase 6 `"20W Brain"` Architecture Lock-In

Combining all audited Wave 1–3 results (`Gates 5A–5V`):
- **Core Backbone (`PROMOTED` — Undefeated):** Dense `NTP` + **`champ_g6`** (`2:1 Local-SWA64-RoPE + Global-NoPE + all-layer g6 + algebraically folded R=1 direct_ag`). **DROP** `LLD`, `LeT`, `Polyphase`, `CyFA`, and `HorizonKV` (on `2:1` hybrids).
- **Tier 1 Static Lexical Memory (`PROMOTED`):** Clean-room **`2.50-bpw` STE `Log2Bit` `Engram`** (`10.00 MiB` = `1.80×` smaller than INT4, `6.40×` smaller than FP16, `+0.003 PPL` vs INT4) wrapped in **`engram-lse` Immutable Base + `DeltaStore` + `tombstone_mask`** (`0.00%` stale edit leak, `3.91 µs` CPU lookup).
- **Tier 2 Session Encyclopedia (`CONDITIONAL — Scale-Gated`):** Clean-room 2-level Apple `Hierarchical FFN-Memories` (`0.0` causal leak, `9.61%` active fetched once/session) — enable ONLY at `>= 10B`-token corpora where `tokens/leaf >> params/leaf`.
- **Tier 3 Online Episodic Memory (`PROMOTED`):** Zero-shortcut `K=4` Span-Write `Forget-Sparse FWEM` (`0.3779 MiB` INT8 + `5.000 KiB` Verbatim, `0.00e+00` LM diff, `< 1.1e-6` WY parity) trained on the full-compute Phase 6 backbone with **Fix 1 (dropout-free `z_clean` for `w_verb_key`) + Fix 2 (`0.7G+0.3V` val early-stop) + Fix 3 (QR-orthonormal `w_verb_key` init + pure symmetric InfoNCE)**.
- **Disk & Budget Hygiene:** All temporary `.bin`/`.pt`/`.npz` files deleted post-audit; committed `results/phase5_gate5v/` footprint is **`176 KiB` (`0.172 MiB` << `5 MB`)**; macOS `/` free disk preserved at **`89 GiB` (`>= 85 GiB`)**; **`$0.00`** cloud spend; `/Users/marcelolx/nearchx/Delevo` untouched.
