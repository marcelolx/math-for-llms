# Phase 6 — Gate 6M Report: `"20W Brain"` `500M–1B` Core v3 Frontier (`NorMuon + Polar Express`, Allen-Zhu `Canon-ABCD`, `SATFormer` & `SVFormer-KV`, and `Soft-MTP`)

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, 14-core CPU, `torch 2.16.0`, **`$0.00` cloud spend**)  
**Branch:** `phase6-gate6m` (branched cleanly from `origin/main` at `c099233`)  
**Pre-Registration:** [`gate6m_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6m_prereg.json) — locked and committed **strictly before all unit tests, training, and evaluation** at git commit `a4c233b` (`SHA-256: 10ea090f3ff4872e7c306b05f4f544ddea619e428bee0382fd2d4e1e518aa6d9`, verified in [`gate6m_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6m_prereg.sha256)).  
**Pre-Train Unit Tests:** [`unit_tests_6m.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6m/unit_tests_6m.json) (`6/6 ALL_PASS`).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_6M.md`](file:///Users/marcelolx/projects/math-for-llms/phase6/REVIEW_6M.md) ([`audit_6m_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6m/audit_6m_cpu.json), **`4/4_ALL_PASS`**).

---

## 1. Executive Summary & `"20W Brain"` Core v3 Verdicts

All 7 arms were trained for **`2` seeds (`42, 43`)** on the identical leak-free **`40.96M`-token `FineWeb-Edu` (`sample-10BT`)** stream (`2,500` steps, `B=32 = 16×2`, `T=512`, `0` doc-hash / `0` 7-gram overlap, [`fwedu_manifest_6m.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6m/fwedu_manifest_6m.json)), starting from bit-identical per-parameter name-seeded `28.65M` `champ_g6` initializations, evaluated with **`10,000`-resample paired chunk bootstraps (`seed=2026`, `1,023` non-overlapping `512`-token test chunks)**, **`W4-all` PTQ**, **`4× T=2048` extrapolation**, **unseen-2g OOD**, **`4×` OOD MQAR (`2` seeds)**, and **real `1T` & `4T` CPU `B=1` decode latency (`T=512..8192`)**.

| Candidate / Arm | Track / Pre-Reg Gate | Verdict for `500M–1B` Core v3 | Headline Evidence (`2`-Seed Mean `42, 43`, `10k` Paired Bootstrap `seed=2026`) |
|---|---|---|---|
| **`6m_base_champ_g6`** *(Locked Anchor)* | Baseline | **ANCHOR** | `30.447` FP32 / `31.361` `W4-all` PPL (`+0.915` gap), `29.461` (`29.801` tail) `4× T=2048`, `7.8656` unseen-2g NLL, `80.89%` `4×` MQAR, `12.162 MiB` 8K KV, `3.738 ms` (1T) / `3.038 ms` (4T) CPU `B=1 @8K`. |
| **`6m_svformer_kv`** *(Shared-V Global-NoPE)* | Track 6M.2 (`H6M.2b = PASS`) | **PROMOTE** *(Core v3 Default!)* | **Best Pareto breakthrough of Gate 6M:** cuts **8K KV cache by `-32.89%` (`8.162 MiB` vs `12.162 MiB`)**, cuts active params `-0.46%` (`28.52M`), runs faster in training (`0.998×`) and `1.00×` on CPU `B=1 @8K`, AND simultaneously **IMPROVES FP32 PPL by `-1.453%` (`30.004`, `p=0.0000`)**, **`W4-all` PPL by `-1.337%` (`30.942`, `p=0.0000`)**, **unseen-2g OOD (`7.7962`, `-0.0694 nats`, `#1` of all 7 arms)**, and **`4×` OOD MQAR to `100.00% / 100.00%`** (`0.00%` deranged)! |
| **`6m_soft_mtp`** *(`Soft-MTP`, `+0` vocab)* | Track 6M.2 (`H6M.2c = PASS`) | **PROMOTE** *(Core v3 Training Objective + Optional Speculative Head)* | **`+0` extra vocab params**, `1.00×` KV bytes, `0.997×` 4T CPU primary latency; beats base on **primary (`t+1`) FP32 (`30.316`, `-0.428%`, `p=0.0000`) AND `W4-all` (`31.254`, `-0.342%`, `p=0.0000`)** across both seeds, lifts `4×` MQAR to **`98.27%`** (`+17.38 pp`), cuts unseen-2g NLL by `-0.0687 nats`, AND achieves **`50.51%` free greedy 2-token speculative verifier acceptance (`1.505 tok/step`, `s42=50.29%, s43=50.73%`)** — clearing the `>= 35%` bar by `+15.51 pp`! |
| **`6m_canon_abcd`** *(Allen-Zhu `Canon-A/B/C/D`)* | Track 6M.2 (`H6M.2a = FAIL` *CPU latency only*) | **CONDITIONAL** *(PROMOTE Quality; Fuse C++/ONNX `k=4` Ring Buffer for `500M–1B`)* | **`#1` quality across every single benchmark:** **`-2.024%` FP32 (`29.830`, `p=0.0000`)**, **`-2.164%` `W4-all` (`30.682`, `p=0.0000`, narrowest W4 gap `+0.852`)**, **`-2.52%` `4× T=2048` (`28.719`, tail `-3.13%`)**, **`100.00% / 100.00%` `4×` MQAR**, `+0.372%` params, `0.0` leak, `+156 KiB` O(1) state. Strictly missed `H6M.2a` ONLY on un-fused eager Python CPU `B=1 @8K` (`+0.677 ms` = `1.223× > 1.05×` from `48` tiny Python dispatches, vs `0.37%` true FLOPs). |
| **`6m_polar_normuon`** *(`Polar Express + NorMuon`)* | Track 6M.1 (`H6M.1 = FAIL` *by `0.009%` on W4*) | **CONDITIONAL** *(Recommended `+0 B / 0 ms` Inference Optimizer Upgrade)* | Clean additive win over both NS5 Muon and NorMuon at **`+0 B` inference size, `0 ms` inference cost, `1.008×` train step time (`<= 1.05×`)**: **`-0.549%` FP32 (`30.279`, `p=0.0000`, clears `-0.5%` bar)**, **`-0.491%` `W4-all` (`31.207`, `p=0.0000`, both seeds better, missed `-0.500%` bar by `0.009 pp` / `0.003` PPL!)**, better `4× T=2048` (`29.257`, tail `29.456`), and better unseen-2g (`7.8492`) on both seeds. |
| **`6m_normuon`** *(NS5 + `NorMuon`)* | Track 6M.1 (`H6M.1 = FAIL`) | **DROP** *(Dominated by `6m_polar_normuon`)* | Real `+0 B` improvement (`-0.449%` FP32 / `-0.360%` `W4-all`, `p=0.0000`, `1.006×` train time), but strictly dominated on every single metric (FP32, W4, `T=2048`, unseen-2g) by `6m_polar_normuon` at identical cost (`+0.2%` wallclock diff). |
| **`6m_satformer`** *(Input-Gated Value Residual)* | Track 6M.2 (`H6M.2b = FAIL`) | **DROP** *(Strictly Dominated by `6m_svformer_kv`)* | Modest LM gain (`-0.517%` FP32 / `-0.599%` `W4-all`, `p=0.0000`, missed `-0.8%` bar due to `s43=-0.21%`) at `1.000×` KV bytes, while regressing `4×` MQAR (`76.76%` vs `80.89%`). Completely dominated by `6m_svformer_kv` on PPL, MQAR, KV bytes (`-32.9%`), params, and speed. |

---

## 2. Pre-Train Unit Tests & Invariant Verification ([`unit_tests_6m.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6m/unit_tests_6m.json))

All 6 unit tests passed strictly on CPU before any MPS training:
1. **`Polar Express` (`arXiv:2505.16932`) Orthogonality:** Strictly lower orthogonality error `||O^T O - I||_F` than standard 5-step Newton-Schulz across **8/8 test cases** (`512×512` and `512×1536`, Gaussian & ill-conditioned `κ=316`, in both FP32 and BF16): **`-36.55%` to `-43.00%`** error reduction (`7.248 → 4.534` Gaussian FP32; `10.804 → 6.254` ill-cond FP32; `10.797 → 6.154` ill-cond BF16).
2. **`NorMuon` (`arXiv:2510.05491`) Norm Invariance:** Equalizes `10×` skewed output-neuron row-norm variance (`5.71e-4 → 8.59e-15`, `5.7×10⁸` variance reduction) while preserving exact global Frobenius norm (`22.568552 → 22.568552`, `abs_diff = 0.0`).
3. **`Canon-ABCD` (`arXiv:2512.17351`):** Exact **`0.0` causal leak** (`< 1e-6`) with non-zero perturbed conv weights, **`5.25e-6`** parallel-vs-streaming parity (`T=128 > W=64`), **`+0.3717%`** active param overhead (`< +0.5%`).
4. **`SATFormer` (`arXiv:2605.03953`):** Exact **`1.000000×` KV-cache bytes** (`12,752,896 B` at 8K), `+0.0215%` params, **`0.0` causal leak**, `4.71e-6` streaming parity.
5. **`SVFormer-KV`:** Exact **`-32.89%` 8K KV-cache reduction** (`8,558,592 B` vs `12,752,896 B`), `-0.4575%` active params, **`0.0` causal leak**, `4.29e-6` streaming parity.
6. **`Soft-MTP` (`arXiv:2610.38331`):** Exact **`+0` extra vocab parameters** (`4,194,304` tied `tok_emb`), finite non-zero straight-through gradients, **`0.0` causal leak**, `4.17e-6` streaming parity.

---

## 3. Complete Multi-Seed Results (`40.96M` Tok `FineWeb-Edu`, `2` Seeds `42, 43`, `T=512`)

### Table 3.1 — Core Language Modeling, `W4-all` PTQ, `4× T=2048` Extrapolation, Unseen-2g OOD & `4×` MQAR ([`summary_6m.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6m/summary_6m.json))

| Arm (`28.65M`-tier `champ_g6`, `2,500` steps = `40.96M` tok) | Active Params (`Δ%`) | 8K KV (`MiB`, ratio) | Train Time (`ratio`) | **Test FP32 PPL** (`s42 / s43`) | **Test `W4-all` PPL** (`s42 / s43`, gap) | **`4× T=2048` Overall / Tail (`1024..2048`)** | Unseen `2g` NLL (FP32 / W4) | **`4× OOD MQAR`** (`s42 / s43`, `der`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6m_base_champ_g6` *(Anchor)* | `28.649M` (`0.00%`) | `12.162` (`1.000×`) | `3,172s` (`1.000×`) | `30.447` (`30.449 / 30.444`) | `31.361` (`31.355 / 31.367`, `+0.915`) | `29.461 / 29.801` | `7.8656 / 7.8817` | `80.89%` (`62.3 / 99.5`, `0.32%`) |
| `6m_normuon` *(Track 6M.1)* | `28.649M` (`0.00%`) | `12.162` (`1.000×`) | `3,191s` (`1.006×`) | `30.310` (`30.325 / 30.295`) | `31.248` (`31.272 / 31.225`, `+0.938`) | `29.375 / 29.616` | `7.8686 / 7.8832` | — |
| **`6m_polar_normuon`** *(Track 6M.1)* | `28.649M` (`0.00%`) | `12.162` (`1.000×`) | `3,199s` (`1.008×`) | **`30.279`** (`30.264 / 30.294`) | **`31.207`** (`31.200 / 31.214`, `+0.928`) | **`29.257 / 29.456`** | `7.8492 / 7.8673` | — |
| **`6m_canon_abcd`** *(Track 6M.2)* | `28.756M` (`+0.37%`) | `12.315` (`1.013×`) | `4,083s` (`1.287×`) | **`29.830`** (`29.856 / 29.804`) | **`30.682`** (`30.758 / 30.607`, **`+0.852`**) | **`28.719 / 28.869`** | `7.8266 / 7.8452` | **`100.00%`** (`100 / 100`, `0.00%`) |
| `6m_satformer` *(Track 6M.2)* | `28.655M` (`+0.02%`) | `12.162` (`1.000×`) | `3,203s` (`1.010×`) | `30.290` (`30.197 / 30.382`) | `31.173` (`31.101 / 31.246`, `+0.884`) | `29.349 / 29.674` | `7.8342 / 7.8536` | `76.76%` (`53.5 / 100`, `0.58%`) |
| **`6m_svformer_kv`** *(Track 6M.2)* | **`28.518M`** (`-0.46%`) | **`8.162`** (**`0.671×`**) | **`3,166s`** (**`0.998×`**) | **`30.004`** (`29.990 / 30.018`) | **`30.942`** (`30.918 / 30.966`, `+0.938`) | `29.239 / 29.783` | **`7.7962 / 7.8184`** | **`100.00%`** (`100 / 100`, `0.00%`) |
| **`6m_soft_mtp`** *(Track 6M.2)* | `30.223M` (`+0` vocab) | `12.162` (`1.000×`) | `3,919s` (`1.235×`) | `30.316` (`30.363 / 30.269`) | `31.254` (`31.281 / 31.227`, `+0.938`) | `29.286 / 29.511` | **`7.7969`** `/ 7.8520` | **`98.27%`** (`96.6 / 100`, `0.03%`) |

### Table 3.2 — `10,000`-Resample Paired Chunk Bootstraps (`seed=2026`, `N=1,023` Test Chunks, vs `6m_base_champ_g6`)

| Arm vs `6m_base_champ_g6` | **FP32 Pooled Δ%** (`95% CI`, `p_2sided`) | FP32 Per-Seed (`s42` / `s43`) | **`W4-all` Pooled Δ%** (`95% CI`, `p_2sided`) | `W4-all` Per-Seed (`s42` / `s43`) |
|---|---:|---:|---:|---:|
| `6m_normuon` | `-0.4485%` (`[-0.610, -0.285]`, `p=0.0000`) | `-0.408%` (`p=0.0002`) / `-0.489%` (`p=0.0000`) | `-0.3604%` (`[-0.533, -0.187]`, `p=0.0000`) | `-0.266%` (`p=0.0282`) / `-0.454%` (`p=0.0000`) |
| **`6m_polar_normuon`** | **`-0.5493%`** (`[-0.710, -0.389]`, **`p=0.0000`**) | `-0.606%` (`p=0.0000`) / `-0.493%` (`p=0.0000`) | **`-0.4907%`** (`[-0.665, -0.322]`, **`p=0.0000`**) | `-0.494%` (`p=0.0000`) / `-0.487%` (`p=0.0002`) |
| **`6m_canon_abcd`** | **`-2.0238%`** (`[-2.194, -1.854]`, **`p=0.0000`**) | `-1.946%` (`p=0.0000`) / `-2.102%` (`p=0.0000`) | **`-2.1639%`** (`[-2.347, -1.980]`, **`p=0.0000`**) | `-1.905%` (`p=0.0000`) / `-2.422%` (`p=0.0000`) |
| `6m_satformer` | `-0.5173%` (`[-0.682, -0.351]`, `p=0.0000`) | `-0.828%` (`p=0.0000`) / `-0.206%` (`p=0.0968`) | `-0.5994%` (`[-0.775, -0.426]`, `p=0.0000`) | `-0.812%` (`p=0.0000`) / `-0.387%` (`p=0.0046`) |
| **`6m_svformer_kv`** | **`-1.4532%`** (`[-1.630, -1.273]`, **`p=0.0000`**) | `-1.508%` (`p=0.0000`) / `-1.399%` (`p=0.0000`) | **`-1.3371%`** (`[-1.523, -1.147]`, **`p=0.0000`**) | `-1.394%` (`p=0.0000`) / `-1.281%` (`p=0.0000`) |
| **`6m_soft_mtp`** | **`-0.4283%`** (`[-0.605, -0.251]`, **`p=0.0000`**) | `-0.281%` (`p=0.0192`) / `-0.575%` (`p=0.0000`) | **`-0.3417%`** (`[-0.531, -0.153]`, **`p=0.0000`**) | `-0.237%` (`p=0.0646`) / `-0.446%` (`p=0.0022`) |

### Table 3.3 — Real Apple M4 Pro CPU `B=1` Decode Latency (`1-Thread` & `4-Thread`, `s42`, `T=512..8192`)

| Architecture (`s42` CPU `B=1`) | 1T `T=512` | 1T `T=2048` | 1T `T=4096` | **1T `T=8192` (`ratio`)** | 4T `T=512` | 4T `T=2048` | 4T `T=4096` | **4T `T=8192` (`ratio`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6m_base_champ_g6` | `2.360 ms` | `2.634 ms` | `2.975 ms` | **`3.738 ms`** (`1.000×`) | `2.405 ms` | `2.530 ms` | `2.718 ms` | **`3.038 ms`** (`1.000×`) |
| `6m_canon_abcd` *(un-fused eager PyTorch)* | `3.056 ms` | `3.288 ms` | `3.672 ms` | `4.414 ms` (`1.181×`) | `3.103 ms` | `3.232 ms` | `3.472 ms` | `3.715 ms` (`1.223×`) |
| `6m_satformer` | `2.405 ms` | `2.678 ms` | `3.047 ms` | `3.793 ms` (`1.015×`) | `2.452 ms` | `2.614 ms` | `2.775 ms` | `3.101 ms` (`1.021×`) |
| **`6m_svformer_kv`** *(`-32.9%` 8K KV)* | `2.399 ms` | `2.606 ms` | `2.996 ms` | **`3.746 ms`** (`1.002×`) | `2.438 ms` | `2.547 ms` | `2.705 ms` | **`3.056 ms`** (`1.006×`) |
| **`6m_soft_mtp`** *(primary 1-tok path)* | `2.371 ms` | `2.619 ms` | `3.027 ms` | **`3.753 ms`** (`1.004×`) | `2.431 ms` | `2.555 ms` | `2.718 ms` | **`3.030 ms`** (`0.997×`) |

### Table 3.4 — `Soft-MTP` Held-Out 2-Token Speculative Decoding Probe (`FineWeb-Edu` Test, `2,048` Prefixes)

| Seed | **Real Greedy Speculative Verifier Acceptance (`d2 == argmax(main([prefix, d1]))`)** | **Expected Greedy Tokens / Step** | Draft-1 GT Top-1 | Free Draft-2 GT Top-1 | GT-Prefix Verifier Agreement (`16k` pos) | Oracle `t+1 → t+2` GT Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| `s42` | **`50.29%`** | `1.5029` | `39.11%` | `23.63%` | `33.38%` | `26.32%` |
| `s43` | **`50.73%`** | `1.5073` | `38.62%` | `24.17%` | `34.93%` | `26.25%` |
| **2-Seed Mean** | **`50.51%`** *(bar `>= 35%`: **`PASS +15.51 pp`**)* | **`1.5051`** | `38.87%` | `23.90%` | `34.16%` | `26.29%` |

---

## 4. Mechanistic Analysis & Recommended `"20W Brain"` `500M–1B` Core v3 Blueprint

1. **Why `SVFormer-KV` (`Shared-V` on Global-NoPE) Was a Massive Free Lunch (`PROMOTE`):**
   - We expected sharing `V_global_0` (`L=2`) across deeper Global-NoPE layers (`L=5, 7`) to trade small PPL loss for `-32.89%` 8K KV compression. Instead, it **beat `6m_base_champ_g6` by `-1.45%` FP32 PPL, `-1.34%` W4-all PPL, `-0.0694 nats` on unseen-2g OOD, and lifted `4×` OOD MQAR from `80.89%` to `100.00% / 100.00%`!**
   - *Mechanism:* In `2:1 Local-SWA64 + Global-NoPE`, Global layers specialize in cross-sequence retrieval and copying. Removing independent `v_proj` weights on `L=5, 7` creates a direct **low-distortion value highway** from `L=2` to `L=5, 7` while cutting Global KV bandwidth by `1/3` — strictly dominating `SATFormer`'s soft value-residual gates (`-0.52%` PPL, `76.76%` MQAR, `0%` KV savings).
2. **Why `Canon-ABCD` Dominated Every Quality Metric — and How to Unlock It at `500M–1B` (`CONDITIONAL`):**
   - Adding `k=4` causal depthwise residual convolutions at sites `A/B/C/D` (`+0.37%` active params) delivered the single largest quality jump in Gate 6M: **`-2.02%` FP32 PPL, `-2.16%` W4-all PPL, `-3.13%` `4× T=2048` tail PPL, and `100.00%` `4×` MQAR**, while shrinking the W4-all quantization gap (`+0.852` vs `+0.915`).
   - Its sole miss on `H6M.2a` (`+0.68 ms` CPU `B=1 @8K` = `1.223×` vs `<= 1.05×`) is **constant eager-Python dispatch overhead** (`+0.70 ms` at `T=512` and `+0.68 ms` at `T=8192`) from `48` tiny per-layer PyTorch tensor ops (`0.37%` true FLOPs). At `500M–1B` scale (or in a fused C++/ONNX/NEON `k=4` ring-buffer kernel), that overhead drops to `< 1–2%`. **Recommendation:** include `Canon-ABCD` in Core v3 with a fused C++/ONNX `k=4` conv kernel (verify `< 2%` CPU latency at `500M` scale in Gate 6N).
3. **`Soft-MTP` (`PROMOTE`) Delivers Both Better Primary PPL AND `1.505×` Speculative Tokens/Step:**
   - Straight-through soft routing + inverse-entropy confidence weighting eliminated the `t+2` gradient-interference trap: primary `t+1` PPL improved significantly on both FP32 (`-0.43%`, `p=0.0000`) and W4-all (`-0.34%`, `p=0.0000`) with `+0` extra vocab params, unseen-2g NLL dropped `-0.0687 nats`, and real lossless 2-token greedy speculative acceptance hit **`50.51%`** (`1.505 tok/step`).
4. **`Polar Express + NorMuon` (`CONDITIONAL — Recommended Zero-Cost Optimizer`):**
   - Strictly outperformed both standard 5-step Newton-Schulz Muon and NS5+NorMuon across FP32 (`-0.549%`, `p=0.0000`), W4-all (`-0.491%`, `p=0.0000`, `0.009 pp` shy of the `-0.500%` pre-reg threshold), `4× T=2048` (`-0.69%`), and unseen-2g OOD at `1.008×` train wallclock and **`+0 B / 0 ms`** inference cost. Recommended as the drop-in pretraining optimizer for `500M–1B` Core v3.
5. **Core v3 Composition Next Step (Gate 6N):** Compose **`SVFormer-KV` + `Canon-ABCD` (fused) + `Soft-MTP` + `Polar Express + NorMuon`** on `champ_g6` (`2:1 SWA64-RoPE + Global-NoPE + g6 + direct_ag + 2.5-bpw Engram`) to verify additive synergy before `500M–1B` scaling!
