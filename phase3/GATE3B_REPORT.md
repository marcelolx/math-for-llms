# Phase 3 — Gate 3B Detailed Report & Looped-Depth Engineering Playbook

**Scope:** 1-scalar `emb_gain` control (resolving Gate 3A M2), `Ouro`/`Huginn` + `LOOM` (`arXiv:2610.01153`), `AdaLN-Zero` sinusoidal loop-step conditioning (`#41`), and `InfiLoop` constant-memory streaming loop-native attention residuals (`arXiv:2610.11570`), benchmarked against iso-parameter (`3L`, `6L`), block-FLOP-matched deeper unshared dense (`12L`), and audit-driven **iso-train-FLOP `6L` (`2,642` steps)** & **`R=1` `dense_6L_adaln`** controls.  
**Companion files:** [PHASE3_NOTES.md](PHASE3_NOTES.md) (compact clean-refresh summary), [results.tsv](results.tsv) (all raw runs), [REVIEW_3B.md](REVIEW_3B.md) (independent read-only Claude audit: `PASS WITH CAVEATS`).  
**Code & raw JSONs:** `src/math_for_llms/phase3/{models_3b,train_3b,verify_3b,run_gate3b}.py`, `results/phase3_gate3b/` (38 trained checkpoints + full JSON diagnostics).

---

## 1. Executive Takeaway: Real Iso-Token Parameter-Efficiency Gains — Bounded Decisively by Training-Compute & Data Regimes

Gate 3B's 3-seed study plus independent Claude audit (`REVIEW_3B.md`) and two targeted post-audit GPU controls (`3b_dense_6L_iso_train_flop_s42` and `3b_dense_6L_adaln_s42`) established **four crisp, empirically verified conclusions**:

1. **`LOOM + AdaLN-Zero` delivers a real, replicated iso-token / iso-disk-byte gain — BUT loses decisively to iso-train-FLOP `6L` in the ~1 TPP under-trained regime (Claude H1 confirmed on GPU):**
   - At fixed `1,500` steps (`12.29M` tokens, `~0.98` TPP), **`3b_loom_6Lx2_adaln`** (`13.05M`, `6.42 MiB` W4, folding `AdaLN` to `27,648` constants) hits **`42.020 ± 0.211` PPL (`1.33348` BPB)** — beating `3a_baseline` (`43.565`) by **`-1.545` PPL (`p_holm = 0.0236`)** and **`W4A8 = 43.590` (`-1.613`, `p_holm = 0.0274`)**, recovering **`52.5%`** of the `6L → 12L` (`43.565 → 40.620`) unshared dense gain at `40.8%` fewer total / `47.6%` fewer non-emb params.
   - **However, testing Claude H1 directly on GPU (seed 42):** training plain unlooped `6L` (`12.59M`, `6.19 MiB` W4) for **`2,642` steps (`21.64M` tokens = exact `855.2` GMACs matched to `6L×2`)** hits **`36.852` PPL (`W4A8 = 38.569`)** — crushing `3b_loom_6Lx2_adaln_s42` (`41.778`) by **`-4.926` PPL** AND `3b_dense_12L_s42` (`40.623`) by **`-3.771` PPL**, at **half the decode latency (`8.33 ms` vs `18.98 ms`) and half the KV cache (`6` vs `12` layers)**!
   - **Takeaway:** Looping is **strictly a data-saturated / disk-byte-capped strategy**, never a compute-efficiency win when fresh tokens remain available. Verdict: **`CONDITIONAL`** (not `PROMOTE`).
2. **Decomposing `AdaLN-Zero` via Claude M1 (`3b_dense_6L_adaln_s42` GPU control) uncovered TWO distinct mechanisms — including a `0`-MAC dense bonus candidate for Gate 3F:**
   - Across all 3 looped configs (`3Lx2`, `3Lx4`, `6Lx2`), `AdaLN-Zero` won **`9/9` seeds** (pooled `-1.339` PPL) and broke the `R=2` barrier (`3Lx4+AdaLN = 45.241` vs `3Lx2+AdaLN = 45.737`, whereas plain `LOOM` stalled `46.842 → 47.367`).
   - Inspecting learned weights confirmed Claude M1's observation: on looped models, `AdaLN-Zero` scales `r=0, L0` attention down to `0.07–0.13×` (`g1 = -0.87..-0.93`) where tiny `x0` (`RMS ≈ 0.07`) enters `L0`, then progressively re-opens `L0` attention on later loops (`0.07× → 0.58× → 1.06× → 1.20×` on `3Lx4`).
   - Testing the **`R=1` unlooped dense control (`3b_dense_6L_adaln_s42`)** on GPU revealed: (a) unlooped `6L` does **NOT** gate off `L0` (`g1 = -0.01`), proving the `r=0` L0 suppression is genuinely loop-specific; **AND** (b) per-layer zero-init affine+gate alone cuts **`-0.381` PPL (`43.460 → 43.079`, `W4A8 -0.369`)** at `R=1` while folding to `13,824` static constants (`~27 KB` FP16, `0` inference MACs)! Thus ~half of `6Lx2+AdaLN`'s `-0.785` PPL gain over `6Lx2` comes from dense per-layer affine/gating and ~half from loop specialization — flagging folded per-layer `(shift, scale, gate)` as an exciting `0`-MAC candidate for **Gate 3F**!
3. **`InfiLoop` (`arXiv:2610.11570`) is `DROP (revisit w/ deep supervision)` under fixed-`R` final-loop LM training (Claude H2 confirmed):**
   - The paper-closest residual-proposal arm (`3b_infiloop_3Lx4`, `z_cand = h + delta_r`, no AdaLN) failed badly (`50.420 ± 0.880`, `+3.053` vs `loom_3Lx4`, `p = 0.0059`, `p_holm = 0.0594`) because `z = h + δ` collapses to unbounded `h + γδ` (`h_rms` `10.10 → 23.01`) and `γ_1 = 0.071` starved Loop 1.
   - Our post-hoc Block-AttnRes hybrid (`infiloop_pure`, bounded candidate `z_cand = delta_r`) flattened `h_rms` (`5.35 → 5.94`), failed without AdaLN (`49.603`), and beat `LOOM+AdaLN` on 3/3 seeds when paired with AdaLN (`44.709 ± 0.350`, `Δ = -0.532`, raw `p = 0.0244`) — **but** as Claude H2 rightly noted, this exploratory arm fails Holm correction (`p_holm = 0.171` FP32, `0.544` W4A8), has the highest W4A8 ratio (`1.047×`), extrapolates **worse** than `LOOM+AdaLN` at `R=8` (`78.30` vs `55.82`), and departs from `arXiv:2610.11570`'s full-state candidate + TRM deep supervision.
4. **1-Scalar `emb_gain` Control Refutes Gate 3A M2 (`p = 0.947`, Clean Null), While Leaving `x0_resid` Weakly `CONDITIONAL`:**
   - `3b_emb_gain` learned `emb_gain = 2.58–2.63` across 3 seeds yet yielded `43.567 ± 0.103` (`Δ = +0.002`, `p = 0.947`; `W4A8 +0.042`). This refutes the 1-scalar embedding-gain explanation for `3a_x0_resid`, but `x0_resid` vs `emb_gain` is still Holm-null (`Δ = -0.129`, `p = 0.0945`, `p_holm = 0.378` — Claude M2), so `x0_resid` remains a weak `CONDITIONAL` candidate (and was outperformed 5× on s42 by `dense_6L_adaln`).

---

## 2. Locked Results (`42, 43, 44`, Full `282,624`-tok / `1,143,021`-byte `val.bin`, 1,500 st = 12.29M tok unless noted)

| Arm | Params (Non-Emb) | W4 MiB | Blk / Tot MMACs | FP32 PPL | Val BPB | W4A8 PPL | RS1-CQ4 | E8-4bit | Train tok/s | Peak VRAM | Decode GPU / CPU (ms/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3b_dense_3L` *(iso-param ref)* | 7.867M (4.72M) | 3.87 | 5.01 / 8.16 | `47.866 ± 0.064` | `1.37995` | `49.923` | `49.387` | `49.055` | 26,296 | 1158 MiB | 4.18 / 3.90 |
| `3a_baseline` *(6L locked)* | 12.589M (9.44M) | 6.19 | 10.03 / 13.17 | `43.565 ± 0.092` | `1.34636` | `45.203` | `44.759` | `44.522` | 15,895 | 1740 MiB | 8.33* / 6.96* |
| `3a_x0_resid` *(6L +12p)* | 12.589M (9.44M) | 6.19 | 10.03 / 13.17 | `43.438 ± 0.054` | `1.34532` | `45.078` | `44.635` | `44.421` | 15,812 | 1780 MiB | — |
| `3b_emb_gain` *(6L +1p ctrl)* | 12.589M (9.44M) | 6.19 | 10.03 / 13.17 | `43.567 ± 0.103` | `1.34637` | `45.245` | `44.713` | `44.527` | 13,391 | 1760 MiB | 8.42 / 7.14 |
| `3b_dense_12L` *(2× block-FLOP)* | 22.031M (18.89M) | 10.83 | 20.05 / 23.20 | `40.620 ± 0.201` | `1.32138` | `41.987` | `41.574` | `41.368` | 6,592 | 2792 MiB | 16.98 / 13.29 |
| `3b_loom_3Lx2` *(no AdaLN)* | 7.867M (4.72M) | 3.87 | 10.03 / 13.17 | `46.842 ± 0.544` | `1.37221` | `49.031` | `48.412` | `48.125` | 15,795 | 1760 MiB | 8.35 / 6.72 |
| `3b_loom_3Lx2_adaln` | 8.097M (4.95M) | 3.98† | 10.03 / 13.17 | `45.737 ± 0.365` | `1.36370` | `47.734` | `47.899` | `46.923` | 16,220 | 1926 MiB | 9.64‡ / 7.49‡ |
| `3b_loom_3Lx4` *(no AdaLN)* | 7.867M (4.72M) | 3.87 | 20.05 / 23.20 | `47.367 ± 1.022` | `1.37615` | `49.682` | `49.102` | `48.715` | 9,693 | 2628 MiB | 16.68 / 12.56 |
| `3b_loom_3Lx4_adaln` | 8.097M (4.95M) | 3.98† | 20.06 / 23.20 | `45.241 ± 0.380` | `1.35981` | `47.225` | `46.770` | `46.363` | 9,228 | 2952 MiB | 18.67‡ / 15.30‡ |
| `3b_loom_6Lx2` *(no AdaLN)* | 12.589M (9.44M) | 6.19 | 20.05 / 23.20 | `42.805 ± 0.124` | `1.34008` | `44.517` | `44.044` | `43.774` | 8,233 | 2652 MiB | 17.52 / 12.82 |
| `3b_loom_6Lx2_adaln` | 13.046M (9.90M) | 6.42† | 20.06 / 23.20 | `42.020 ± 0.211` | `1.33348` | `43.590` | `43.260` | `42.877` | 8,966 | 3002 MiB | 18.98‡ / 14.15‡ |
| `3b_infiloop_3Lx4` *(z=h+δ)* | 7.868M (4.72M) | 3.87 | 20.06 / 23.20 | `50.420 ± 0.880` | `1.39846` | `52.589` | `51.938` | `51.643` | 7,483 | 2688 MiB | 18.09 / 14.11 |
| `3b_infiloop_pure_3Lx4` *(post-hoc z=δ)* | 7.868M (4.72M) | 3.87 | 20.06 / 23.20 | `49.603 ± 0.670` | `1.39263` | `51.721` | `51.189` | `50.875` | 9,491 | 2688 MiB | 17.88 / 14.24 |
| `3b_infiloop_pure_3Lx4_adaln` *(post-hoc)* | 8.097M (4.95M) | 3.98† | 20.06 / 23.20 | `44.709 ± 0.350` | `1.35560` | `46.800` | `46.211` | `45.930` | 9,074 | 3034 MiB | 20.47‡ / 15.92‡ |
| **Audit Ctrl (s42): `3b_dense_6L_adaln`** | 13.046M (9.90M) | 6.42† | 10.03 / 13.17 | `43.079` *(s42)* | `1.34235` | `44.714` | `44.221` | `44.017` | 15,562 | 1906 MiB | — |
| **Audit Ctrl (s42): `3b_dense_6L_2642st`** | 12.589M (9.44M) | 6.19 | 10.03 / 13.17 | **`36.852`** *(s42, 2642st)* | **`1.28666`** | **`38.569`** | **`38.047`** | **`37.790`** | 16,085 | 1740 MiB | 8.33* / 6.96* |

*Notes:*  
- `*` Measured directly on saved `3a_baseline_s42.pt` via `benchmark_kv_decode_latency` (separate CPU/GPU check, not stored inside Gate 3A's JSON).  
- `†` At fixed `R`, `AdaLN-Zero` folds into `R·L·6·D` FP16 constants (`27,648` values = `54 KB` on `6L×2`/`3L×4`, `13,824` = `27 KB` on `6L` `R=1`), so deployed W4+FP16 size is `6.24 MiB` (not `6.42 MiB`) and `0` inference MACs.  
- `‡` Unfolded decode benchmark recomputes `adaln_proj` per token (`+4.4%` MACs / `+8%` latency — Claude L4), which folding eliminates completely.  
- KV-cache footprint: `6`-eff-layer arms (`6L`, `3L×2`) store `6` KV layers (`3,072 B/tok` FP16); `12`-eff-layer arms (`12L`, `3L×4`, `6L×2`) store `12` KV layers (`6,144 B/tok` FP16). Thus `6L×2` saves `4.41 MiB` of disk weights vs `12L`, while matching `12L`'s `2×` KV cache (which equals `4.41 MiB` at `~750` tokens for a single sequence — Claude M4).  
- FP32 KV-cached sequential decode parity: `≤ 3.195e-5` max logit diff across all 36 trained checkpoints (`0.00` causal prefix leak); note per Claude L1 that W4A8 parallel vs decode has `~0.1%` unbiased PPL jitter from INT8 per-token rounding flips across all arms including dense, while RS1-CQ4 is exact (`≤ 1e-5`). Note also RS1/E8 are weight-only (FP32 activations), whereas W4A8 quantizes both weights and activations.

---

## 3. Paired Comparisons & Holm-Bonferroni Family Adjustment (`m = 13` tests, `df = 2`)

| Test ID | Family | Comparison | FP32 ΔPPL | Paired `t` | Raw `p` | **Holm `p`** | W4A8 ΔPPL | W4A8 Raw `p` | **W4A8 Holm `p`** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `H0.1` | Pre-reg | `3b_emb_gain` vs `3a_baseline` | `+0.002` | `+0.08` | `0.94655` | `0.94655` | `+0.042` | `0.48239` | `0.54380` |
| `H0.2` | Pre-reg | `3a_x0_resid` vs `3b_emb_gain` | `-0.129` | `-3.02` | `0.09453` | `0.37812` | `-0.167` | `0.09372` | `0.46860` |
| `H1.1` | Pre-reg | `3b_loom_3Lx2` vs `3b_dense_3L` | `-1.025` | `-2.94` | `0.09906` | `0.37812` | `-0.892` | `0.15604` | `0.54380` |
| `H1.2` | Pre-reg | `3b_loom_3Lx2_adaln` vs `3b_loom_3Lx2` | `-1.105` | `-10.69` | `0.00864` | `0.07776` | `-1.297` | `0.01475` | `0.11925` |
| `H1.3` | Pre-reg | `3b_loom_3Lx4` vs `3b_loom_3Lx2` | `+0.525` | `+1.52` | `0.26699` | `0.53398` | `+0.651` | `0.21915` | `0.54380` |
| `H1.3b` | Exploratory | `3b_loom_3Lx4_adaln` vs `3b_loom_3Lx2_adaln` | `-0.496` | `-4.63` | `0.04364` | `0.21820` | `-0.509` | `0.06357` | `0.38142` |
| `H1.3c` | Exploratory | `3b_loom_3Lx4_adaln` vs `3b_loom_3Lx4` | `-2.126` | `-5.74` | `0.02905` | `0.17430` | `-2.458` | `0.02519` | `0.17633` |
| **`H1.4`** | Pre-reg | **`3b_loom_6Lx2` vs `3a_baseline`** | **`-0.760`** | **`-40.57`** | **`0.00061`** | **`0.00793`** | **`-0.686`** | **`0.00120`** | **`0.01560`** |
| **`H1.4b`** | Exploratory | **`3b_loom_6Lx2_adaln` vs `3a_baseline`** | **`-1.545`** | **`-22.51`** | **`0.00197`** | **`0.02364`** | **`-1.613`** | **`0.00228`** | **`0.02736`** |
| **`H1.4c`** | Exploratory | **`3b_loom_6Lx2_adaln` vs `3b_loom_6Lx2`** | **`-0.785`** | **`-15.54`** | **`0.00411`** | **`0.04521`** | **`-0.927`** | **`0.00366`** | **`0.04026`** |
| `H2.1` | Pre-reg | `3b_infiloop_3Lx4` vs `3b_loom_3Lx4` | `+3.053` | `+12.91` | `0.00594` | `0.05940` | `+2.907` | `0.00655` | `0.06550` |
| `H2.1b` | Post-hoc | `3b_infiloop_pure_3Lx4` vs `3b_loom_3Lx4` | `+2.236` | `+9.09` | `0.01190` | `0.09520` | `+2.039` | `0.01325` | `0.11925` |
| `H2.1c` | Post-hoc | `3b_infiloop_pure_3Lx4_adaln` vs `3b_loom_3Lx4_adaln` | `-0.532` | `-6.29` | `0.02439` | `0.17073` | `-0.424` | `0.13595` | `0.54380` |

*(Note on net parameter diff: `infiloop_pure_3Lx4_adaln` adds `+384` net params vs `loom_3Lx4_adaln`: `+384` `infiloop_q` + `1` `infiloop_raw_lambda` − `1` `loop_resid_scale`.)*

---

## 4. Per-Loop Progression & Zero-Shot `R_eval > R_train` Extrapolation (Exact 3-Seed Means)

| Arm (`R_train`) | `R=1` | `R=2` | `R=3` | `R=4` | `R=5` | `R=6` | `R=7` | `R=8` | 3-Seed `h_rms` (`R=1 → R_train → R_max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `3b_loom_3Lx2` (`2`) | 120.93 | **46.84** | 50.33 | 56.98 | 64.50 | 72.19 | — | — | `2.20 → 4.88 → 16.51` (linear drift) |
| `3b_loom_3Lx2_adaln` (`2`) | 72.84 | **45.74** | 55.59 | 75.25 | 94.08 | 111.25 | — | — | `4.27 → 7.65 → 26.60` (linear drift) |
| `3b_loom_3Lx4` (`4`) | 729.61 | 88.51 | 50.63 | **47.37** | 48.46 | 50.83 | 53.71 | 56.84 | `1.09 → 4.82 → 10.95` (linear drift) |
| `3b_loom_3Lx4_adaln` (`4`) | 154.93 | 74.76 | 49.69 | **45.24** | 46.52 | 49.11 | 52.20 | 55.82 | `3.82 → 10.98 → 22.01` (linear drift) |
| `3b_loom_6Lx2` (`2`) | 82.91 | **42.80** | 46.32 | 53.21 | 61.25 | 69.68 | — | — | `3.06 → 6.53 → 23.11` (linear drift) |
| `3b_loom_6Lx2_adaln` (`2`) | 66.57 | **42.02** | 54.17 | 77.80 | 96.89 | 111.87 | — | — | `7.19 → 12.85 → 51.43` (linear drift) |
| `3b_infiloop_3Lx4` (`4`) | 7.69e6 | 1687.3 | 175.36 | **50.42** | 51.77 | 55.68 | 60.85 | 66.20 | `1.38 → 10.10 → 23.01` (`γ₁=0.071`) |
| `3b_infiloop_pure_3Lx4` (`4`) | 4.69e7 | 5770.9 | 374.19 | **49.60** | 52.74 | 59.55 | 68.54 | 79.20 | `2.02 → 5.35 → 5.94` (bounded; `γ₁=0.118`) |
| `3b_infiloop_pure_3Lx4_adaln` (`4`) | 98.35 | 63.44 | 48.45 | **44.71** | 46.74 | 53.26 | 63.84 | 78.30 | `5.04 → 4.26 → 4.50` (bounded; `γ=0.647→0.248→0.161`) |

**Key Extrapolation Takeaway:** Bounded `h_rms` is automatic for any convex combination and does **not** prevent OOD PPL drift (`78.30` vs `55.82` at `R=8`, worse than `LOOM+AdaLN`), because fixed-`R_train` final-loop cross-entropy leaves `AdaLN(r ≥ R_train)` out-of-distribution and never trains `final_norm` for intermediate/extended loops. Test-time compute scaling requires **stochastic `R_train` / TRM deep supervision** across loops.

---

## 5. Dual-Transfer Scorecard & Scale-Revisit Matrix (Post-Audit Calibrated)

| Mechanism | Target A (`≤500M` Edge LLM) | Target B (`bemtevi v2` Edge ASR) | Exact Revisit / Deployment Conditions |
|---|---|---|---|
| **`emb_gain` (1-scalar)** | **`DROP`** | **`DROP`** | Clean null (`+0.002` PPL, `p=0.947`). Refutes Gate 3A M2. |
| **`nanochat x0_resid`** *(Gate 3A)* | **`CONDITIONAL`** *(weak)* | **`CONDITIONAL`** *(weak)* | M2 refuted, but Holm-null vs `emb_gain` (`p_holm=0.378`). Needs ≥5 seeds in Gate 3F or replace with folded per-layer affine/gate. |
| **`LOOM + AdaLN-Zero`** (`6L×2`/`3L×R`) | **`CONDITIONAL`** | **`CONDITIONAL`** | Real iso-token byte win (`-1.545` PPL, `p_holm=0.0236`; `52.5%` of `6L→12L` at `1×` disk bytes), **but** crushed `-4.93` PPL by iso-train-FLOP `6L` at ~1 TPP and doubles KV cache & decode latency. Revisit **only** in a **data-saturated `100–400+` TPP** regime under a strict disk-byte ceiling (and fold `AdaLN` to `R·L·6·D` FP16 constants = `0` MACs, no RS1 padding!). For `bemtevi v2`, test bidirectional encoder looping only if `45–60 MiB` cap binds AND `2×` encoder MACs fits CPU RTF. |
| **Bonus: Folded Per-Layer Affine+Gate (`R=1`)** | **`EXPLORATORY → 3F`** | **`EXPLORATORY → 3F`** | Discovered via Claude M1 control (`dense_6L_adaln_s42`: **`-0.381` PPL**, `W4A8 -0.369`, `0` folded inference MACs, `~27 KB` FP16!). Validate across 3–5 seeds in Gate 3F against `x0_resid`. |
| **`InfiLoop` (`2610.11570`)** | **`DROP (revisit)`** | **`DROP`** | Paper-closest `z=h+δ` lost `+3.05`; post-hoc `z=δ+AdaLN` is Holm-null (`0.171`/`0.544`), worst W4A8 ratio (`1.047×`), and worse `R=8` extrap (`78.30` vs `55.82`). Revisit **only** with true TRM deep / stochastic-`R` supervision for `R ≥ 4` reasoning models (Gate 3E+). |
