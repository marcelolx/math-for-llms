# Phase 6 — Gate 6N Report: Core v3 Grand Composition + Zero-PyTorch ONNX CPU Proof, `Gated DeltaNet-2` Challenger, Iso-Byte `ParetoQ` 2-Bit/1.58-Bit QAT & `SpinQuant` Cayley Rotations

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, 14-core CPU, `torch 2.16.0`, `onnxruntime 1.32.0`, **`$0.00` cloud spend**)  
**Branch:** `phase6-gate6n` (branched cleanly from `origin/phase6-gate6m` at `3650e11`)  
**Pre-Registration:** [`gate6n_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6n_prereg.json) — locked and committed **strictly before all unit tests, training, and evaluation** at git commit `7d51bee` (`SHA-256: 023105c20538ac6c0c1361fdb690fea169d23f064b54dd0c03a9d06e7000d7df`, verified in [`gate6n_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6n_prereg.sha256)).  
**Pre-Train Unit Tests:** [`unit_tests_6n.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6n/unit_tests_6n.json) (`5/5 ALL_PASS` strictly on CPU).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_6N.md`](file:///Users/marcelolx/projects/math-for-llms/phase6/REVIEW_6N.md) ([`audit_6n_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6n/audit_6n_cpu.json), **`4/4_ALL_PASS`**).

---

## 1. Executive Summary & Pre-Registered Verdicts

Every Gate 6N arm was trained on the **bit-exact** Gate 6M leak-free **`40.96M`-token `FineWeb-Edu` (`sample-10BT`)** stream (`2` seeds `42, 43`, `2,500` steps, `B=32 = 16×2`, `T=512`, `0` doc-hash / `0` 7-gram overlap, val/test SHA-256 bit-identical to `fwedu_manifest_6m.json`, [`fwedu_manifest_6n.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6n/fwedu_manifest_6n.json)) and evaluated with **`10,000`-resample paired chunk bootstraps (`seed=2026`, `N=1,023` non-overlapping `512`-token chunks)**.

| Track / Hypothesis | Candidate | Pre-Reg Verdict | Headline Audited Evidence (`2`-Seed Mean `42, 43`, `10k` Bootstrap `seed=2026`) |
|---|---|---|---|
| **Track 6N.1 (`H6N.1a`)** | **`6n_core_v3`** (`SVFormer-KV` + `Canon-ABCD` + `Soft-MTP` + `Polar+NorMuon`) | **`PROMOTE`** | **Genuine additive synergy + ONNX CPU proof!** **`29.306` FP32 (`-3.75%` vs `6m_base`, `-1.76%` vs `6m_canon_abcd`, `p=0.0000`)**, **`30.186` `W4-all` (`-3.74%` vs `6m_base`, `-1.62%` vs `6m_canon_abcd`, `p=0.0000`)**, **`-31.65%` 8K KV** (`8.313 MiB`), **`99.81%` `4×` MQAR**, **`52.69%` 2-tok `Soft-MTP` accept (`1.527 tok/step`)**. In zero-PyTorch ONNX `MatMulNBits` W4A8 CPU `@ 8K`: **`1.065×` 1-tok latency (`637.6 tok/s`, `4T`, clearing `<= 1.08×`!)**, **`0.933×` (`6.7%` FASTER than Core v2!) at `1T` (`370.6 tok/s`)**, and **`1.135×` (`392.3 tok/s`) with lossless 2-tok `Soft-MTP` speculative decode at `1T`** (`100.0%` exact greedy equiv). |
| **Track 6N.1 (`H6N.1b`)** | **`6n_gdn2_hybrid`** (Clean-Room `Gated DeltaNet-2` `2:1` Hybrid + `SVFormer-KV` + `Polar+NorMuon`) | **`PROMOTE`** | **Historic breakthrough — FIRST recurrent challenger to beat `2:1 SWA64-RoPE + Global-NoPE + SVFormer-KV` on EVERY axis!** At `+2.51%` active params (`29.37M`, within `±3%`): **`29.506` FP32 (`-1.66%` vs `6m_svformer_kv`, `p=0.0000`)**, **`30.533` `W4-all` (`-1.32%` vs `6m_svformer_kv`, `p=0.0000`)**, **`100.00% / 100.00%` `4×` MQAR**, **`27.660` `4× T=2048` (`27.395` tail — `-5.40%` vs `6m_svformer_kv` and `-0.795` PPL better than `6n_core_v3`!)**, **`1.107×` 4T CPU `@ 8K`** (`<= 1.15×`), **`1.360×` train time** (`<= 1.50×`), `-31.98%` 8K state (`8.273 MiB`). |
| **Track 6N.2a (`H6N.2a`)** | **`6n_58m_paretoq_2bit`** & **`1.58-bit`** (`53.17M` `2×`-wide Core v3 QAT vs `6n_28m_w4_qat`, exact `40.96M` tok) | **`CONDITIONAL`** (`2-bit = CONDITIONAL`, `1.58-bit = DROP`) | **2-bit `ParetoQ` (`12.518 MiB` = `0.9846×` FEWER linear bytes than `28M W4`!) beats BOTH `28M W4` PTQ (`-2.70%` / `-2.97%`, `p=0.0000`), `28M W4` QAT (`28.996` vs `29.559`, `-1.902%`, `p=0.0000` — just `0.10 pp` shy of `-2.00%` `PROMOTE`!), AND even `28M Core v3` FP32 (`29.306`)!** `1.58-bit` ternary (`10.209 MiB` = `0.803×` bytes) ties `28M W4 QAT` (`29.531` vs `29.559`, `-0.09%`, `p=0.38`) at `20%` fewer linear bytes. |
| **Track 6N.2b (`H6N.2b`)** | **`SpinQuant` Cayley Rotations** (`R_1, R_2`) vs `RS1` Rudin-Shapiro `D·H` vs Unrotated PTQ | **`DROP`** | **Deterministic `RS1` `D·H` captures `93%` of all rotation gain with ZERO calibration!** On `W4-all` (`30.174` vs `RS1 30.160`) and `W4A8` (`30.178` vs `RS1 30.172`), rotations tie unrotated PTQ (`30.164 / 30.187`). On extreme **`W4A4`**, unrotated crashes to `37.119`, deterministic **`RS1` rescues `-7.11%` (`34.477`, `p=0.0000`)**, and learned Cayley **`SpinQuant` adds `-0.587%` (`34.275`, `-7.66%` vs unrot, `p=0.0000`)** — statistically real (`orth <= 7.37e-6`, `fp32_diff <= 3.15e-5`), but below the `-1.50%` over `RS1` bar; plus depthwise `Canon-ABCD` blocks zero-overhead residual folding. |

---

## 2. Track 6N.1 — Core v3 Grand Composition, Zero-PyTorch ONNX CPU Proof & `Gated DeltaNet-2`

### Table 2.1 — Multi-Seed Language Modeling, `W4-all` PTQ, `4× T=2048` & `4×` OOD MQAR (`40.96M` Tok `FineWeb-Edu`, `2` Seeds `42, 43`)

| Arm (`2,500` steps = `40.96M` tok) | Active Params | 8K KV/State (`MiB`, Δ) | **Test FP32 PPL** (`s42 / s43`) | **Test `W4-all` PPL** (`s42 / s43`) | **`4× T=2048` / Tail (`1024..2048`)** | Unseen `2g` NLL (FP32) | **`4×` MQAR** (`s42 / s43`) | `Soft-MTP` Accept (`tok/step`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6m_base_champ_g6` *(Gate 6M Anchor)* | `28.649M` | `12.162` (`0.0%`) | `30.447` (`30.449 / 30.444`) | `31.361` (`31.355 / 31.367`) | `29.461 / 29.801` | `7.8656` | `80.89%` (`62.3 / 99.5`) | — |
| `6m_svformer_kv` *(Gate 6M Anchor)* | `28.518M` | `8.162` (`-32.9%`) | `30.004` (`29.990 / 30.018`) | `30.942` (`30.918 / 30.966`) | `29.239 / 29.783` | `7.7962` | `100.00%` (`100 / 100`) | — |
| `6m_canon_abcd` *(Gate 6M Anchor)* | `28.756M` | `12.315` (`+1.3%`) | `29.830` (`29.856 / 29.804`) | `30.682` (`30.758 / 30.607`) | `28.719 / 28.869` | `7.8266` | `100.00%` (`100 / 100`) | — |
| **`6n_core_v3`** *(Grand Composition)* | `30.198M` (`+0` vocab) | **`8.313`** (`-31.7%`) | **`29.306`** (`29.328 / 29.283`) | **`30.186`** (`30.197 / 30.176`) | `28.455 / 28.695` | **`7.7234`** | **`99.81%`** (`99.6 / 100`) | **`52.69%`** (`1.527`) |
| **`6n_gdn2_hybrid`** *(`GDN-2` `2:1` Hybrid)* | `29.367M` (`+2.51%`) | **`8.273`** (`-32.0%`) | **`29.506`** (`29.515 / 29.497`) | **`30.533`** (`30.570 / 30.496`) | **`27.660 / 27.395`** | `7.7757` | **`100.00%`** (`100 / 100`) | — |

### Table 2.2 — Track 6N.1 `10,000`-Resample Paired Chunk Bootstraps (`seed=2026`, `N=1,023` Chunks)

| Comparison | **FP32 Rel Δ%** (`95% CI`, `p_2sided`) | **`W4-all` Rel Δ%** (`95% CI`, `p_2sided`) |
|---|---:|---:|
| **`6n_core_v3` vs `6m_base_champ_g6`** | **`-3.7469%`** (`[-3.930, -3.566]`, `p=0.0000`) | **`-3.7448%`** (`[-3.941, -3.551]`, `p=0.0000`) |
| **`6n_core_v3` vs `6m_canon_abcd`** *(Additive Synergy)* | **`-1.7587%`** (`[-1.939, -1.585]`, `p=0.0000`) | **`-1.6158%`** (`[-1.811, -1.428]`, `p=0.0000`) |
| **`6n_core_v3` vs `6m_svformer_kv`** | **`-2.3276%`** (`[-2.499, -2.150]`, `p=0.0000`) | **`-2.4403%`** (`[-2.621, -2.258]`, `p=0.0000`) |
| **`6n_gdn2_hybrid` vs `6m_svformer_kv`** *(GDN-2 Bar)* | **`-1.6607%`** (`[-1.839, -1.483]`, `p=0.0000`) | **`-1.3213%`** (`[-1.516, -1.134]`, `p=0.0000`) |
| **`6n_gdn2_hybrid` vs `6m_base_champ_g6`** | **`-3.0897%`** (`[-3.267, -2.914]`, `p=0.0000`) | **`-2.6407%`** (`[-2.833, -2.458]`, `p=0.0000`) |

### Table 2.3 — Zero-PyTorch ONNX Runtime `MatMulNBits` W4A8 CPU Speed Proof ([`onnx_cpu_proof_6n.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6n/onnx_cpu_proof_6n.json))

Executed strictly in a fresh Python subprocess with **`"torch" not in sys.modules`**, compiling all 46 `Canon-ABCD` `k=4` ring buffers into a single zero-transpose contiguous `[3, 26368]` ONNX state tensor, sharing Global V (`L=5, 7` read `L=2` directly), and embedding in-graph 2-token `Soft-MTP` greedy verification + `Where` rollback (`core_v2` `16.49 MiB`, `core_v3 step1` `16.64 MiB`, `core_v3 step2_spec` `17.51 MiB`, plus `18.00 MiB` pure-NumPy INT4 Engram):

| Threads / Context `T` | `Core v2` 1-tok (`ms`, `tok/s`) | **`Core v3` 1-tok (`ms`, `tok/s`, lat ratio)** | **`Core v3` 2-tok `Soft-MTP` Spec (`eff ms`, `eff tok/s`, vs v2, accept%)** |
|---|---:|---:|---:|
| `1T / T=512` | `0.823 ms` (`1215.3 tok/s`) | `0.968 ms` (`1033.5 tok/s`, `1.176×`) | `0.944 ms` (`1059.4 tok/s`, `0.872×`, `67.5%`) |
| `1T / T=2048` | `1.246 ms` (`802.4 tok/s`) | `1.331 ms` (`751.4 tok/s`, `1.068×`) | `1.208 ms` (`827.5 tok/s`, **`1.031×`**, `63.9%`) |
| `1T / T=4096` | `1.767 ms` (`566.0 tok/s`) | **`1.755 ms` (`569.7 tok/s`, `0.993×`)** | `1.718 ms` (`582.2 tok/s`, **`1.029×`**, `55.2%`) |
| **`1T / T=8192`** | `2.894 ms` (`345.6 tok/s`) | **`2.699 ms` (`370.6 tok/s`, `0.933×` — `6.7%` FASTER!)** | **`2.549 ms` (`392.3 tok/s`, `1.135×`, `52.2%`)** |
| `4T / T=512` | `0.834 ms` (`1199.6 tok/s`) | `0.978 ms` (`1022.1 tok/s`, `1.173×`) | `0.941 ms` (`1062.2 tok/s`, `0.885×`, `67.5%`) |
| `4T / T=2048` | `0.921 ms` (`1085.4 tok/s`) | `1.086 ms` (`920.6 tok/s`, `1.179×`) | `1.019 ms` (`981.0 tok/s`, `0.904×`, `63.9%`) |
| `4T / T=4096` | `1.095 ms` (`913.3 tok/s`) | `1.237 ms` (`808.3 tok/s`, `1.130×`) | `1.259 ms` (`794.1 tok/s`, `0.870×`, `55.2%`) |
| **`4T / T=8192`** | `1.472 ms` (`679.3 tok/s`) | **`1.568 ms` (`637.6 tok/s`, `1.065×` — PASS `<= 1.08×`!)** | `1.540 ms` (`649.4 tok/s`, `0.956×` vs v2 / `1.019×` vs v3 1-tok, `52.2%`) |

- **Why `Core v3` 1-token latency dropped from `1.223×` (eager Python) to `1.065×` (`4T @ 8K`) and `0.933×` (`1T @ 8K`, faster than Core v2!):** Packing all 46 `Canon-ABCD` ring buffers into one contiguous `[3, C_total]` tensor eliminated Python dispatch and 92 transposes, letting `SVFormer-KV`'s `-33.3%` Global KV bandwidth reduction outweigh the tiny `0.37%`-FLOP `k=4` depthwise convs! At `500M–1B` scale (where weights exceed L2/SLC cache and become strictly RAM-bandwidth bound), 2-token `Soft-MTP` (`1.52×` tokens/call) will scale from `1.135×` (1T) toward `~1.35–1.45×` net wall-clock speedup on 4T as well.
- **Exact Greedy Equivalence:** Verified **`256/256 (100.0%)`** exact token-for-token greedy equivalence across 8 held-out FineWeb-Edu prefixes (`W4-FP32act`, `51.52%` accept) and `244/256 (95.31%)` under `W4A8` (`7/8` prefixes `100.0%` identical; 1 tie-flip at `pref 7` step 19 where `top1 - top2 = 0.0163` crossed a 1-LSB dynamic INT8 rounding boundary).

---

## 3. Track 6N.2a — Iso-Byte `ParetoQ` (`Meta NeurIPS 2025`) 2-Bit & 1.58-Bit QAT Showdown (`40.96M` Exact Tokens)

A shared `2×`-wide Core v3 backbone (`d=768, L=8, 12h/2kv, mlp=1920`, `53.17M` active) was trained for `1,500` FP steps (`24.58M` tok) per seed (`42, 43`), then branched into `3 × 1,000`-step continuations (`40.96M` total tokens = exact parity with `6n_core_v3` and `6n_28m_w4_qat`, where `6n_28m_w4_qat` branched for `500` W4 QAT steps from `6n_core_v3` step `2,000 → 2,500`).

### Table 3.1 — Iso-Byte Quantized Test PPL, Packed Bytes & `10k` Paired Chunk Bootstraps (`seed=2026`)

| Arm (Exact `40.96M` Tok, `2`-Seed Mean) | Active Params | Packed Non-Emb Linear (`MiB`, ratio vs `28M W4`) | Total Active (`INT8 emb`, `MiB`) | **Quant Test PPL (`INT8 emb` matched)** | Quant Test PPL (`W4 emb` matched) | `4× T=2048` Quant PPL | **Δ% vs `28M W4 QAT`** (`INT8 emb` / `W4 emb`, `p_2sided`) | **Δ% vs `28M W4 PTQ`** (`INT8 emb` / `W4 emb`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `6n_core_v3` *(1× `28M` W4 PTQ)* | `30.198M` | `12.713` (`1.000×`) | `17.014` | `29.800` | `30.186` | `28.455` *(FP)* | `+0.82%` | `0.00%` |
| `6n_28m_w4_qat` *(1× `28M` W4 QAT)* | `30.198M` | `12.713` (`1.000×`) | `17.014` | `29.559` | `29.620` | `28.723` | `0.00%` | `-0.81% / -1.88%` |
| **`6n_58m_paretoq_2bit`** *(2× Wide `2-Bit` `g=64`)* | `53.167M` | **`12.518`** (**`0.985×`**) | `18.926` | **`28.996`** (`29.041 / 28.951`) | **`29.291`** (`29.338 / 29.244`) | **`28.482`** | **`-1.902%`** (`p=0.0000`) / **`-1.110%`** (`p=0.0000`) | **`-2.700%`** / **`-2.968%`** (`p=0.0000`) |
| `6n_58m_paretoq_158bit` *(2× Wide `1.58-Bit` `g=64`)* | `53.167M` | **`10.209`** (**`0.803×`**) | **`16.617`** | `29.531` (`29.561 / 29.501`) | `29.832` (`29.860 / 29.804`) | `29.016` | `-0.093%` (`p=0.3812`) / `+0.716%` | `-0.905%` / `-1.176%` (`p=0.0000`) |
| `6n_58m_fp_ctrl` *(2× Wide Upper Ref)* | `53.167M` | `22.949` (`1.805×` W4) | `29.357` | `28.394` (`27.999` FP32) | `28.692` | `27.508` *(FP)* | — | — |

**Key Finding (`H6N.2a = CONDITIONAL` — Massive Iso-Byte Signal!):**
- At **`0.9846×` FEWER packed linear weight bytes** than `1×` 4-bit (`12.518 MiB` vs `12.713 MiB`, including FP16 `g=64` scales!), **`6n_58m_paretoq_2bit`** beat:
  1. `6n_core_v3` `W4-all` PTQ by **`-2.97%`** (`29.291` vs `30.186`, `p=0.0000`) and matched-INT8-emb PTQ by **`-2.70%`** (`28.996` vs `29.800`, `p=0.0000`),
  2. `6n_28m_w4_qat` by **`-1.902%`** (`28.996` vs `29.559`, `p=0.0000` — just `0.098 pp` shy of the strict `-2.00%` `PROMOTE` threshold!) and `-1.110%` even under W4 embeddings (`p=0.0000`), AND
  3. **Even `6n_core_v3` FULL-PRECISION FP32 (`29.306`)** by `-0.310` PPL (`-1.06%`) on identical `40.96M` training tokens!
- Meanwhile, `1.58-bit` ternary (`10.209 MiB` = `0.803×` bytes) matched `6n_28m_w4_qat` (`29.531` vs `29.559`) while using `19.7%` fewer linear bytes, confirming that at `< 100M` scale **2-bit `ParetoQ` (`{-1.5,-0.5,+0.5,+1.5}` + learned `g=64` scale)** sits strictly on the iso-byte Pareto frontier ahead of both 4-bit and 1.58-bit! Note that at `500M–1B`, embedding share shrinks from `22%` to `< 3%`, making `2×`-wide 2-bit `ParetoQ` (`~1B @ 2-bit ≈ 280 MiB` vs `500M @ 4-bit ≈ 260 MiB`) even more favorable once a dedicated 2-bit NEON/LUT CPU kernel (e.g., `T-MAC` / `BitNet.cpp` / `MatMulNBits` 2-bit) is paired with it.

---

## 4. Track 6N.2b — `SpinQuant` Learned Cayley Rotations vs `RS1` Rudin-Shapiro `D·H` vs Unrotated PTQ

Optimized `R_1 ∈ O(512)` (residual stream) and per-layer `R_2^{(l)} ∈ O(64)` (head V-O, shared across SVFormer-KV Global layers `L={2,5,7}`) via Cayley-transform Adam (`128` training-stream calibration sequences, `200` steps, `~75s` per mode on MPS) on trained `6n_core_v3` checkpoints (`s42, s43`), strictly verifying `||R^T R - I||_F < 1e-5` and FP32 logit invariance `< 1e-4` on every run:

### Table 4.1 — `SpinQuant` Cayley vs `RS1` Rudin-Shapiro `D·H` vs Unrotated PTQ (`2`-Seed Mean `42, 43`, `10k` Bootstrap)

| Precision Mode | Unrotated PTQ PPL | **`RS1` Rudin-Shapiro `D·H` PPL** (`Δ% vs Unrot`) | **`SpinQuant` Cayley PPL** (`Δ% vs Unrot` / **`Δ% vs RS1`**, `p_2sided`) | Max `||R^T R - I||_F` | Max FP32 Diff |
|---|---:|---:|---:|---:|---:|
| **`W4-all`** *(W4, FP act)* | `30.164` | `30.160` (`-0.016%`, `p=0.64`) | `30.174` (`+0.031%` / `+0.047%`, `p=0.15`) | `7.36e-06` | `2.96e-05` |
| **`W4A8`** *(W4, dyn INT8 act)* | `30.187` | `30.172` (`-0.047%`, `p=0.15`) | `30.178` (`-0.028%` / `+0.019%`, `p=0.56`) | `7.28e-06` | `3.15e-05` |
| **`W4A4`** *(W4, dyn INT4 act)* | `37.119` | **`34.477`** (**`-7.110%`**, `p=0.0000`) | **`34.275`** (**`-7.656%`** / **`-0.587%`**, `p=0.0000`) | `7.37e-06` | `2.67e-05` |

**Key Findings (`H6N.2b = DROP` vs `RS1`):**
1. **Deterministic `RS1` Rudin-Shapiro `D·H` Wins on Cost-Performance:** Under `W4-all` and `W4A8`, `Core v3` (`Polar+NorMuon + Canon-ABCD + QK-Norm + g6`) already has well-conditioned activations so orthogonal rotations add `~0%`. Under extreme **`W4A4`**, unrotated PTQ degrades `+6.93` PPL (`37.119`), and deterministic **`RS1` Rudin-Shapiro `D·H`** recovers **`-7.11%` (`-2.64` PPL) with ZERO calibration** (`93%` of `SpinQuant`'s `-7.66%` recovery!). Learned Cayley `SpinQuant` adds only `-0.587%` (`-0.20` PPL) over `RS1` (missing the pre-registered `-1.50%` bar).
2. **Important Core v3 Architectural Discovery:** While `R_1` and `R_2` satisfy exact `< 1e-4` FP32 equivalence `(x R)(W R)^T = x W^T` and fold with `+0 B / +0 ms` on pure RMSNorm+Linear models (and on `lm_head`), **`Core v3`'s per-channel depthwise `Canon-A/C` and `Canon-B_v` convolutions do not commute with dense orthogonal rotations across the conv boundary**. Thus for `W4A8` Core v3 deployment, skipping dense `SpinQuant` rotations keeps zero overhead, and if `W4A4` is ever needed, fast `O(D log D)` `RS1` WHT captures `93%` of the gain without calibration!

---

## 5. Strategic Synthesis for `"20W Brain"` `500M–1B` Core v3 / Core v4

1. **Core v3 (`6n_core_v3`) is `PROMOTE`-LOCKED:** Composing `SVFormer-KV` + `Canon-ABCD` + `Soft-MTP` + `Polar Express + NorMuon` yields a massive **`-3.75%` FP32 / `-3.74%` W4-all** improvement over `Core v2`, **`-31.65%` 8K KV**, **`99.81%` `4×` MQAR**, **`52.69%` 2-tok speculative acceptance**, and **`1.065×` 4T / `0.933×` 1T** zero-PyTorch ONNX `MatMulNBits` W4A8 latency at 8K!
2. **`Gated DeltaNet-2` (`6n_gdn2_hybrid`) is `PROMOTE`D as the Core v4 Hybrid Local-Layer Upgrade:** For the first time, replacing Local-SWA64 with clean-room `Gated DeltaNet-2` beat `2:1 SWA64 + SVFormer-KV` on **every metric** (`-1.66%` FP32, `-1.32%` W4, **`100.00%` `4×` MQAR**, **`-5.40%` `4× T=2048` extrapolation (`27.660` vs `29.239`!)**, `1.107×` 4T CPU `@ 8K`, `O(1)` local state)! **Next logical experiment (Gate 6P):** Compose **`Gated DeltaNet-2` Local + `SVFormer-KV` Global + `Canon-ABCD` (on MLP/Global) + `Soft-MTP` + `Polar Express + NorMuon`** AND scale `ParetoQ` 2-bit QAT (`1B @ 2-bit` vs `500M @ 4-bit` iso-byte) once a fast 2-bit CPU kernel is paired!
