# Phase 3 — Gate 3B+ Technical Report (Post-Audit Final)
**Scope:** `R=1` Folded Per-Layer Affine+Gate, `OmegaLoop` (`CLR` & `SRP` Shift-Residual Parallel, `arXiv:2612.35519`), `U-MoLT` / `MoLT-KV` (`arXiv:2611.34923`), `Final-Loop Mixtures` (`arXiv:2612.04683`), and the High-TPP (`41–62` non-emb TPP / `19.4` total TPP) Iso-Train-FLOP Stress Test.

**Independent Audit Status:** Audited read-only CPU-only by Claude (`phase3/REVIEW_3B_PLUS.md`: **`PASS WITH CAVEATS`**). All harness checks (68/82 shared init tensors bit-identical, data-RNG parity, `43` trained + `2` eval-only JSONs all on exact `282,624`-tok / `1,143,021`-byte `val.bin`, `max_vram=2,498.0 MiB < 3,200`, `0.00e+00` causal prefix leak across 13 trained checkpoints at `T=96`, KV parity `≤2.86e-5`, all MACs and all 16 Holm-Bonferroni stats) reproduced cleanly. Every substantive audit caveat (`H1`, `H2`, `M1–M5`, `L1–L9`) was independently verified in Python / on GPU (`analyze_gate3b_plus.py`) and incorporated below.

---

## 1. Executive Summary — Five Decisive Findings (Post-Audit)

1. **`R=1` Folded Per-Layer Affine+Gate (`direct_ag` & `adaln_r1`) — `PROMOTE (low-risk default)` for Target A / `CONDITIONAL` for Target B:**
   - Minimal **`3bp_dense_6L_direct_ag`** (`+13,824` raw zero-init params = `+0.11%`, no MLP) cuts **`-0.210` PPL** (`43.565 → 43.355 ± 0.069`, `p = 0.00527`, **Family-A Holm `p = 0.0475`**, pooled `m=16` Holm `0.058`; wins `3/3` seeds). However, it widens the `W4A8 − FP32` gap by **`+0.103` PPL on 3/3 seeds** (`1.741` vs `1.638`), leaving `W4A8 Δ = -0.107` (`p = 0.00857`, Holm `0.077`).
   - **`3bp_dense_6L_adaln`** (`s42` reused from verified Gate 3B checkpoint with `0.0` cross-codebase logit diff; `s43/s44` trained fresh; const-folds `0.00e+00` FP32 to `13,824` constants = `27.0 KB` FP16) cuts **`-0.309` PPL** (`43.256 ± 0.186`, `p = 0.0576`, Family-A Holm `0.288`; `-0.71%` 3-seed relative gain; `W4A8 − FP32 = 1.666` vs `1.638` baseline). On a single-seed cross-gate persistence check (`s42`, `2,642` st = `21.64M` tok), `adaln_r1` retains `-0.322` PPL (`36.530` vs `36.852`, `-0.87%`).
   - **Two distinct export modes (honest byte & latency accounting):**
     - *Static-constant folding (`fold_adaln_to_static`):* exact `0.0` FP32 diff (`1.18e-3` FP16), `+13,824` constants (`27.0 KB` FP16), `0` linear MACs, **but** eager elementwise ops add `~1.15×` B=1 GPU latency (`9.37` vs `8.21 ms`).
     - *True algebraic weight folding (`true_weight_fold_r1`, verified across all 3 seeds at `B=4, T=128`):* folds `scale` into `RMSNorm.scale`, `gate` into `o_proj`/`w_down` rows, and `shift` into **`+16,128` unquantized FP linear biases** (`31.5 KB` FP16 / `63 KB` FP32, `12,604,800` total params). FP32 diff `1.81–2.10e-5` (FP16-bias diff `0.78–1.33e-3`), exact **`1.00×` wall-clock latency** (`8.01` vs `8.21 ms` GPU; `6.70` vs `6.67 ms` CPU), and 3-seed W4A8 = **`44.862`** vs baseline `45.203` (`Δ = -0.341, p = 0.121`, NS; `~-0.06` vs const-fold comes from keeping biases in FP).
   - **Depth-rebalancing trend:** Across 3 seeds, both variants boost deep attention (`L3–L5` mean `g1 = +16% to +22%` for `adaln`, `+9% to +10%` for `direct_ag`, with per-seed peak moving among `L3/L4/L5`) and dampen early MLP (`L0–L2` mean `g2 = -6% to -13%` / `-5% to -8%`). Because Target B (`bemtevi v2` W4A8 ASR) is untested and `direct_ag` widens the W4A8 gap, Target B is **`CONDITIONAL`**.

2. **High-TPP Stress Test (`Exp 3B+.4`, `d=160, 4L`, `41–62` non-emb TPP / `19.4` total TPP) — Gap Narrows Dramatically, But Iso-Train-FLOP Dense Still Wins FP32:**
   - At ~1 TPP (`d=384, 6L`), iso-train-FLOP dense (`2,261` st = `38.445`) crushes every looped arm (`CLR`: `+4.74`, `U-MoLT`: `+5.02`, `SRP`: `+5.39`, all Holm `≤0.005`).
   - At **`41–62` non-emb TPP** (`1.17M` non-emb / `2.48M` total, `1.22 MiB` W4, `48M–72M` tok = `1.20` vs `1.80` passes on `40M`-tok `train.bin`, `lm_head = 49.6%` of dense MACs):
     - **`LOOM 4L×2 + AdaLN`** (`48M` tok) beats iso-token `4L` dense by **`-1.568` PPL** (`44.136` vs `45.704`, **Holm `p = 0.00324`**, pooled `0.0105`), shrinking the gap to iso-train-FLOP `4L` dense (`43.934`) from `+4.93` (1 TPP) to **`+0.202` PPL** — **but still loses FP32 on 3/3 seeds** (`p = 0.123`).
     - **Post-audit W4A8 honesty (H1):** `LOOM 4L×2` has lower mean W4A8 (`49.076` vs `50.203`, `Δ = -1.127`), **but this is NOT statistically significant (`p = 0.091, Holm p = 0.273`; RS1 `p = 0.228`)**. Moreover, comparing `W4A8 − FP32` gaps across all 4 arms (`iso-tok dense 5.159`, `LOOM 4.940`, `SRP 5.629`, `iso-FLOP dense 6.269`) shows the W4A8 gap tracks **training token count (`48M` vs `72.2M`)** rather than weight sharing per se (unlooped `iso-tok` reduces the gap almost as much as `LOOM`, while looped `SRP` widens it!), and `LOOM` is further confounded by `AdaLN`. Thus `LOOM+AdaLN` remains **`CONDITIONAL (weak, not W4A8-validated)`**.
     - **`OmegaLoop SRP` (`1+2×3+1`, unshifted `k=1`, post-hoc arm)** flips from losing at 1 TPP to beating iso-token dense by **`-1.479` PPL (`44.225 ± 0.041`, Holm `p = 0.0116`, pooled `0.0464`)**, though it still loses FP32 `3/3` to iso-FLOP dense (`+0.291, p = 0.035, Holm 0.069`; W4A8 `49.854` vs `50.203, p = 0.459`).

3. **`OmegaLoop CLR` vs `SRP` (`Exp 3B+.1`) — Batched Decode Stays Flat Even at `B=32`, But `SRP` Loses Quality at 1 TPP:**
   - **Critical bug discovery (`M1` protocol note):** The originally pre-registered `3bp_srp_1_4x2_1` shifted loop `k=1` (`srp_shift_first=True`), gratuitously diluting prelude `s_0[t]` with `50%` `s_0[t-1]` and degrading PPL to **`45.125 ± 0.077`** (`+1.944` vs `CLR`). Unshifting `k=1` (`srp_k1u_*`, **post-hoc corrected** — keeping `k=1` on clean `s_0[t]` and shifting `k ≥ 2`) rescued **`-1.295` PPL** (`43.830 ± 0.045`), yet STILL lost to `CLR` (`+0.649, p = 0.0066, Holm 0.053`), `6L` baseline (`+0.265, p = 0.014, Holm 0.098`), and iso-FLOP `6L` (`+5.386, Holm 0.0008`), and degraded further at `R=4` (`44.222 ± 0.463`).
   - **Batched decode verified at BOTH `B=1` AND `B=32` (M4 check):** Because `SRP` keeps current-token serial depth at `6L` (`1+4+1`), batched-`B*R` execution cuts `B=1` GPU latency from `13.85 ms` (`CLR`) to `8.70 ms` (`R=2`) / `8.86 ms` (`R=4`), **and empirically stays flat even at `B=32` on GTX 1650**: `dense 6L = 3,772 tok/s`, `CLR R=2 = 2,250 tok/s`, **`SRP R=2 = 3,521 tok/s`**, **`SRP R=4 = 3,520 tok/s`** (`1.57×` higher throughput than `CLR` because `B=32×4=128` is still bandwidth-bound at `D=384`; compute-bound serving at much larger batches will eventually scale with `R×` MACs).
   - `CLR` (`43.181`, `+4.74` vs iso-FLOP `6L`, `1.67×` latency) -> **`DROP` / `DROP`**. `SRP (k1u)` -> **`CONDITIONAL (weak)` / `DROP`**.

4. **`U-MoLT` / `MoLT-KV` (`Exp 3B+.2`) — Clean `DROP` / `DROP`:**
   - Loop 2 (`MoLT-KV`, projecting memory KV from detached final `z1` at strictly `j < t`) cleanly beats Loop 1 on 3/3 seeds (`43.779 → 43.466`, `Δ = -0.313, p = 0.00059`).
   - Yet the full model is null vs `6L` (`Δ = -0.099, p = 0.473`), loses `+5.021` PPL to `iso_10L` (`Holm 0.005`) despite consuming **`1.36×` MORE training compute than `iso_10L`** (`993` vs `732` GMACs due to 1:1 decoder+`lm_head` loop loss!), pays `2×` KV (`6144 B/tok`) & `1.75×` decode latency (`14.57 ms`), and loses High-TPP (`45.128` vs `43.777` s42) despite `1.36×` higher train GMACs.

5. **`Final-Loop Mixtures` (`Exp 3B+.3`) — Downgraded Post-Audit to `DROP (revisit)` / `DROP`:**
   - Matches `3bp_seq_3Lx3_adaln` on `9L` blocks and `0` extra KV (`4,608 B/tok`), cutting GPU decode latency `1.39×` (`10.36` vs `14.36 ms`) and CPU `1.26×` (`9.03` vs `11.38 ms`) vs `R=3`.
   - **However (M3):** Because both branches run `lm_head`, FLM consumes **`+17.7%` MORE total training & inference FLOPs** (`789.2` vs `670.5` train GMACs; `21.41M` vs `18.19M` infer MACs/tok) only to **tie** `seq_R3` (`45.513 ± 0.758` vs `45.430 ± 0.453, p = 0.759`; W4A8 `p = 0.899`; unbiased `3a_baseline`-anchored top-10% NLL `9.3212` vs `9.3234, p = 0.822` — now saved reproducibly in `analysis_gate3b_plus.json`). Against 2-stage `3b_loom_3Lx2_adaln` (`45.737`, `9.64 ms`), FLM buys only `~-0.22` PPL at `+7%` latency. Note also that the hindsight min-of-two oracle (`37.76` PPL, `-17.1%`) peeks at the ground-truth target token and is an upper bound on branch disagreement, not causally achievable router headroom.

---

## 2. Full Results Tables (3-Seed Means ± SD, Exact `282,624`-Token `val.bin`)

### Table 2A — Main Scale (`d=384`, `1,500` st = `12.29M` tok unless noted)

| Run ID | Deploy Params | Eff L (Serial L) | Blk / Tot MACs (M) | KV (B/tok) | FP32 PPL | Val BPB | W4A8 PPL | RS1-CQ4 | E8-4bit | Dec GPU (ms) | Dec CPU (ms, s42) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3a_baseline` *(ref)* | 12.589M | 6 (6) | 10.03 / 13.17 | 3,072 | 43.565 ± 0.092 | 1.34636 | 45.203 | 44.759 | 44.522 | 8.03* | 6.40* | 1,740 |
| `3bp_dense_6L_adaln` *(const-fold)* | 12.589M (+27KB) | 6 (6) | 10.03 / 13.17 | 3,072 | **43.256 ± 0.186** | **1.34381** | 44.922 / **44.862†** | 44.394 | 44.175 | 9.37 / **8.01†** | 7.34 / **6.70†** | 1,906 |
| `3bp_dense_6L_direct_ag` | 12.602M | 6 (6) | 10.03 / 13.17 | 3,072 | **43.355 ± 0.069** | **1.34463** | 45.096 | 44.550 | 44.316 | 9.63 | 7.95 | 1,900 |
| `3bp_dense_6L_iso_10L` *(2,261 st)* | 12.589M | 6 (6) | 10.03 / 13.17 | 3,072 | **38.445 ± 0.038** | **1.30176** | **40.260** | **39.622** | **39.419** | 8.31 | 6.96 | 1,740 |
| `3bp_clr_1_4x2_1` | 12.589M | 10 (10) | 16.71 / 19.86 | 5,120 | 43.181 ± 0.048 | 1.34320 | 44.950 | 44.397 | 44.212 | 13.85 | 11.40 | 1,232 |
| `3bp_srp_1_4x2_1` *(orig shift k=1)* | 12.589M | 10 (6) | 16.71 / 19.86 | 5,120 | 45.125 ± 0.077 | 1.35891 | 47.024 | 46.377 | 46.154 | 8.64 | 8.00 | 1,252 |
| `3bp_srp_k1u_1_4x2_1` *(post-hoc)* | 12.589M | 10 (6) | 16.71 / 19.86 | 5,120 | 43.830 ± 0.045 | 1.34853 | 45.622 | 45.036 | 44.813 | 8.70 | 7.69 | 1,252 |
| `3bp_srp_k1u_1_4x4_1` *(post-hoc)* | 12.589M | 18 (6) | 30.08 / 33.23 | 9,216 | 44.222 ± 0.463 | 1.35168 | 45.969 | 45.408 | 45.228 | 8.86 | 7.89 | 1,870 |
| `3bp_umolt_3x2_3` | 12.885M | 9 (12 tr) | 15.63 / 18.78 | 6,144 | 43.466 ± 0.211 | 1.34554 | 45.074 | 44.639 | 44.340 | 14.57 | 11.09 | 1,564 |
| `3bp_seq_3Lx3_adaln` *(folded)* | 7.867M (+40KB) | 9 (9) | 15.04 / 18.19 | 4,608 | 45.430 ± 0.453 | 1.36130 | 47.430 | 46.771 | 46.512 | 14.36 | 11.38 | 1,254 |
| `3bp_flm_3Lx2_adaln` *(folded)* | 7.942M (+27KB) | 9 (6) | 15.12 / 21.41 | 4,608 | 45.513 ± 0.758 | 1.36193 | 47.471 | 46.909 | 46.633 | 10.36 | 9.03 | 1,748 |
| *s42 Persistence (2,642 st, n=1):* `3b_iso` vs `adaln_r1` | 12.589M | 6 (6) | 10.03 / 13.17 | 3,072 | `36.852` vs `36.530` | `1.28666` vs `1.28353` | `38.569` vs `38.252` | `38.047` vs `37.641` | `37.790` vs `37.454` | 9.31 | 7.37 | 1,906 |

*\*`3bp_baseline_ref_s42` eval-only ref (`8.03 ms` GPU / `6.40 ms` CPU; `8.21` / `6.67 ms` in paired benchmark).*
*†True algebraic weight-folded export (`true_weight_fold_r1`, `+16,128` FP biases = `31.5 KB` FP16, `12.605M` total params, `diff32 ≤2.10e-5` at `4×128`): 3-seed W4A8 = `44.862` (`Δ=-0.341, p=0.121`), `s42` latency `8.01 ms` GPU / `6.70 ms` CPU.*

### Table 2B — High-TPP Stress Test (`d=160, 4L, 1.17M` non-emb / `2.48M` total, `1.22 MiB` W4, `lm_head=49.6%`)

| Run ID | Steps (Tok / ne-TPP / Passes) | Eff L (Serial L) | Blk / Tot MACs (M) | KV (B/tok) | FP32 PPL | Val BPB | W4A8 PPL (Gap) | RS1-CQ4 | E8-4bit | Dec GPU (ms) | Dec CPU (ms, s42) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3bp_htpp_dense_4L_isotok` | 5,859 (`48.0M` / `41.1` / `1.20×`) | 4 (4) | 1.33 / 2.64 | 1,280 | 45.704 ± 0.161 | 1.36345 | 50.863 (`+5.16`) | 49.301 | 48.618 | 5.42 | 3.92 |
| `3bp_htpp_dense_4L_isoflop` | 8,811 (`72.2M` / `61.7` / `1.80×`) | 4 (4) | 1.33 / 2.64 | 1,280 | **43.934 ± 0.136** | **1.34937** | 50.203 (`+6.27`) | 48.155 | 47.263 | 5.59 | 4.31 |
| `3bp_htpp_loom_4Lx2_adaln` | 5,859 (`48.0M` / `41.1` / `1.20×`) | 8 (8) | 2.66 / 3.97 | 2,560 | 44.136 ± 0.108 | 1.35100 | 49.076 (`+4.94`) | 47.760 | 46.837 | 12.44 | 8.51 |
| `3bp_htpp_srp_1_2x3_1` *(k1u)* | 5,859 (`48.0M` / `41.1` / `1.20×`) | 8 (4) | 2.66 / 3.97 | 2,560 | 44.225 ± 0.041 | 1.35172 | 49.854 (`+5.63`) | 48.060 | 47.257 | 5.99 | 4.15 |
| `3bp_htpp_umolt_2x2_2` *(s42)* | 5,859 (`48.0M` / `41.1` / `1.20×`) | 6 (8+2h tr) | 2.13 / 3.44 | 2,560 | 45.128 | 1.35894 | 50.390 (`+5.26`) | 48.802 | 48.080 | 9.43 | 5.79 |

---

## 3. Paired Comparisons (Exact Float64 Holm-Bonferroni: Family A, Family B & Pooled `m=16`)

*(Protocol note per Audit M1: `H1.2–H1.5` were updated post-hoc to evaluate unshifted-`k=1` `srp_k1u_*` after the originally pre-registered shifted-`k=1` `srp_1_4x2_1` failed at `+1.944` vs `CLR`; `H1.5b` was added alongside. Both family-wise and pooled `m=16` Holm p-values are shown below.)*

| Comparison | Status | Δ FP32 PPL | Raw `p` | Fam Holm `p` | Pooled `m=16` Holm | Δ W4A8 PPL | W4A8 Raw `p` | W4A8 Fam Holm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `H0.1`: `dense_6L_adaln` vs `6L` | Pre-reg (s42 from 3B) | `-0.309` | `0.05762` | `0.28809` | `0.34571` | `-0.281` | `0.16398` | `0.88252` |
| `H0.2`: `dense_6L_direct_ag` vs `6L` | Pre-reg | **`-0.210`** | **`0.00527`** | **`0.04745`** | `0.05799` | `-0.107` | `0.00857` | `0.07713` |
| `H0.3`: `dense_6L_adaln` vs `direct_ag` | Pre-reg | `-0.099` | `0.38292` | `1.00000` | `1.00000` | `-0.174` | `0.29093` | `0.88252` |
| `H1.1`: `clr_1_4x2_1` vs `6L` | Pre-reg | `-0.384` | `0.04144` | `0.24865` | `0.29009` | `-0.252` | `0.14709` | `0.88252` |
| `H1.2`: `srp_k1u_R2` vs `6L` | Post-hoc fix | `+0.265` | `0.01403` | `0.09820` | `0.12625` | `+0.419` | `0.05543` | `0.38798` |
| `H1.3`: `srp_k1u_R2` vs `clr_R2` | Post-hoc fix | `+0.649` | `0.00664` | `0.05315` | `0.06643` | `+0.672` | `0.02841` | `0.22729` |
| `H1.4`: `srp_k1u_R4` vs `srp_k1u_R2` | Post-hoc fix | `+0.392` | `0.28661` | `1.00000` | `1.00000` | `+0.347` | `0.42143` | `0.88252` |
| `H1.5`: `srp_k1u_R2` vs `iso10L 6L` | Post-hoc fix | **`+5.386`** | **`0.00007`** | **`0.00081`** | **`0.00110`** | **`+5.362`** | **`0.00036`** | **`0.00362`** |
| `H1.5b`: `clr_R2` vs `iso10L 6L` | Added ctrl | **`+4.737`** | **`0.00002`** | **`0.00021`** | **`0.00028`** | **`+4.690`** | **`0.00009`** | **`0.00111`** |
| `H2.1`: `umolt_3x2_3` vs `6L` | Pre-reg | `-0.099` | `0.47279` | `1.00000` | `1.00000` | `-0.129` | `0.16063` | `0.88252` |
| `H2.2`: `umolt_3x2_3` vs `iso10L 6L` | Pre-reg (`1.36×` FLOP) | **`+5.021`** | **`0.00050`** | **`0.00497`** | **`0.00696`** | **`+4.814`** | **`0.00024`** | **`0.00268`** |
| `H3.1`: `flm_R2` vs `seq_R3` | Pre-reg (`+17.7%` FLOP) | `+0.083` | `0.75931` | `1.00000` | `1.00000` | `+0.042` | `0.89921` | `0.89921` |
| `H4.1`: `htpp_loom_4Lx2` vs `isotok 4L` | Fam B Pre-reg | **`-1.568`** | **`0.00081`** | **`0.00324`** | **`0.01052`** | **`-1.787`** | **`0.00353`** | **`0.01411`** |
| `H4.2`: `htpp_srp_1_2x3_1` vs `isotok 4L` | Fam B (k1u) | **`-1.479`** | **`0.00387`** | **`0.01160`** | **`0.04640`** | `-1.008` | `0.10575` | `0.27347` |
| `H4.3`: `htpp_loom_4Lx2` vs `isoflop 4L` | Fam B Pre-reg | `+0.202` | `0.12300` | `0.12300` | `0.61502` | `-1.127` | `0.09116` | `0.27347` |
| `H4.4`: `htpp_srp_1_2x3_1` vs `isoflop 4L` | Fam B (k1u) | `+0.291` | `0.03450` | `0.06901` | `0.27603` | `-0.349` | `0.45894` | `0.45894` |

---

## 4. Mechanistic Analysis, Caveats & Exact Revisit Conditions

- **Why `R=1` Folded Affine+Gate helps (`direct_ag` & `adaln_r1`):** Rebalances residual branch gain across depth (boosting deep attention, dampening early MLP) under Pre-Norm + Hybrid Muon and folds algebraically into static norm scales, linear biases (`+16,128` FP biases = `31.5 KB` FP16), and output matrix rows (`0` extra MACs, `1.00×` latency). Must be tested directly on a W4A8 ASR encoder before promoting to Target B.
- **Why High-TPP narrows the looping gap — and honest caveats (M5):** Leaving the ~1 TPP under-trained regime (`12.29M` tok) for `41–62` non-emb TPP (`48M–72M` tok) compresses `LOOM 4L×2` vs iso-FLOP dense from `+4.93` down to `+0.202` PPL (still losing 3/3 FP32). Two scale caveats temper transfer to `≤500M` LLMs: (a) at `d=160 / V=8192`, `lm_head` is `49.6%` of dense MACs so `8L` looping costs only `1.50×` train FLOPs vs `1.8–1.95×` at `≤500M`, and (b) `iso-FLOP dense` saw `1.80` vs `1.20` passes over the `40M`-token pool.
- **Revisit conditions:**
  - `LOOM+AdaLN` & `SRP (k1u)` (`CONDITIONAL (weak)`): revisit ONLY at `≥100+` total TPP under strict disk-byte caps with an `adaln_r1`-matched dense control, explicitly accounting for `2×` KV cache and compute-bound batch serving.
  - `OmegaLoop CLR` (`DROP`): superseded at `≤500M` dense scale; revisit only on `≥4B` MoEs using `SLT` + `ASD`.
  - `U-MoLT / MoLT-KV` (`DROP`): revisit only if training FLOPs are unconstrained and loop-1 decoder loss is amortized (`<0.2` weight) on long-context retrieval tasks.
  - `Final-Loop Mixtures` (`DROP (revisit)`): revisit only on `R≥3` looped models where `lm_head` is `<5%` of total MACs and a stronger non-trivial router is developed.

---

## 5. Post-Audit Resolution & Dual-Transfer Scorecard

All findings from `REVIEW_3B_PLUS.md` were independently verified (`analyze_gate3b_plus.py`):
- **Accepted & downgraded:** `H1` (High-TPP `LOOM` W4A8 not significant, gap tracks tokens + AdaLN confound -> `CONDITIONAL (weak)`), `H2` (`R=1` Target B downgraded to `CONDITIONAL`, `+16,128` FP biases & `direct_ag` `+0.103` W4A8 gap documented), `M1` (post-hoc `srp_k1u` & `H1.5b` explicitly labeled), `M2` (`adaln_s42` 3B provenance & 3-seed weight-fold documented), `M3` (`FLM` downgraded to `DROP (revisit)`, unbiased 3a-anchored NLL committed to `analysis_gate3b_plus.json`), `M5` & `L1–L9`.
- **Empirical GPU test on `M4` (`B=1` vs `B=32` decode throughput):** Tested `B=32, T=32` on GTX 1650 — `SRP R=2` (`3,521 tok/s`) and `SRP R=4` (`3,520 tok/s`) stayed flat even at `B=32` vs `CLR R=2` (`2,250 tok/s`) and `6L` dense (`3,772 tok/s`), confirming flat throughput across bandwidth-bound edge batches (`B ≤ 32`) while acknowledging Claude's valid point that current-token serial depth is `6L` and truly compute-bound batches (`B ≫ 32`) will scale with `R×` MACs.

| Mechanism | Target A (`≤500M` Small LLM) | Target B (`bemtevi v2` Edge ASR W4A8) | Actionable Takeaway |
|---|---|---|---|
| **`R=1` Folded Affine+Gate** (`direct_ag` / `adaln_r1`) | **`PROMOTE (low-risk default)`** | **`CONDITIONAL`** | Adopt as default baseline control in Gate 3C/3F (`1.00×` algebraic weight-fold, `+31.5 KB` FP16 biases); validate directly on W4A8 ASR encoder in Phase 4 before promoting to Target B. |
| **`LOOM + AdaLN-Zero`** | **`CONDITIONAL (weak)`** | **`CONDITIONAL (weak)`** | High-TPP narrows FP32 gap (`+4.93 → +0.202`, loses 3/3); W4A8 edge (`-1.13`) is NS (`ph=0.273`) & confounded by tokens/AdaLN. |
| **`OmegaLoop SRP` (`k=1` unshifted)** | **`CONDITIONAL (weak)`** | **`DROP`** | Flat `B=1` & `B=32` GPU throughput (`3,520 tok/s` at `R=4`), but post-hoc arm, loses 3/3 FP32 to iso-FLOP even at High-TPP, `2×` KV. |
| **`OmegaLoop CLR`** | **`DROP`** | **`DROP`** | Crushed `+4.74` by iso-FLOP `6L` (`ph=0.0002`), `1.67×` latency. |
| **`U-MoLT` / `MoLT-KV`** | **`DROP`** | **`DROP`** | Null vs `6L`, loses both 1 TPP & High-TPP despite `1.36×` higher train GMACs, `2×` KV. |
| **`Final-Loop Mixtures`** | **`DROP (revisit)`** | **`DROP`** | Ties `seq_R3` only at `+17.7%` extra train/infer FLOPs (`2× lm_head`); revisit only if `lm_head` is tiny and routing improves. |
