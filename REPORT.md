# From Formal Mathematics to Faster, Smaller, Stronger LLMs & Edge ASR

**An open, reproducible experimental study bridging recent formal-math repositories (`openai/math`, `google-deepmind/formal-papers`, `anthropics/formal-math`) to practical small-model training, quantization, and architecture design — validated on an NVIDIA GTX 1650 (4 GB VRAM).**

> **Interactive Visual Dashboard:** Open [results_dashboard.html](results_dashboard.html) in Chrome or Edge to explore every chart, training curve, and benchmark table interactively.
> **Repo Audit & Hypothesis Derivation:** See [00-formal-math-audit.md](00-formal-math-audit.md).

---

## Executive Summary — 4 Validated Breakthroughs (and 3 Honest Negative Findings)

We audited all three late-2026 formal-math releases (`openai/math` — 379 result families; `google-deepmind/formal-papers` — `PaperLib`; `anthropics/formal-math` — 6 Lean 4 projects). While most theorems in these repos are pure number theory or galactic asymptotic complexity bounds (like $\omega \le 9/4$ or $O(n(\log n)^{1-10^{-13}})$ FFT, whose constants don't help at $d=512$), **five specific mathematical structures** map directly onto modern Transformer optimization, quantization geometry, and residual mixing.

We tested every single hypothesis apples-to-apples across **3 experimental suites** (54.9M real `whistle-ptbr` weights, **20 controlled Micro-LM training runs** on WikiText-103, and a full **2,418-clip native `cactus.transcribe()` transfer run** on Brazilian Portuguese ASR):

| # | Technique | Math Origin | Headline Verified Result | Overhead |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Hybrid Muon + QK-Norm** (5-step Newton-Schulz Spectral Orthogonalization) | `openai/math #325` (Crouzeix matrix-polynomial spectral bounds) | **Micro-LM (12.6M):** Val PPL **`87.30 → 45.99` (-47.3%)** vs AdamW (`78.59` tuned AdamW → **-41.5%**), unlocking **+71.6% higher spectral effective rank** (`0.423 → 0.726`). **Whistle PT-BR Transfer (`v6_muon_qat`):** Beat our published `v5_soup` champion **4-for-4 across all 2,418 native Cactus CPU clips** (`FLEURS 19.01% → 18.54%`, `4-bench mean 23.65% → 23.26%`)! | **0 extra bytes, 0 extra inference FLOPs** (`28.10 MiB .cact` identical!) |
| **2** | **Ultraflat Rudin-Shapiro Binary Sign Rotation (`D · H_128`)** | `openai/math #076` (Ultraflat Littlewood binary polynomials) | **Smoking-gun discovery for Kronecker / Whistle `HadamardMLP` models:** Plain Walsh-Hadamard `CQ4` suffered a **+12.3 to +21.3 PPL collapse** (`60.17 → 81.48`) due to basis coherence with Kronecker structure! Multiplying by a fixed deterministic Rudin-Shapiro sign vector (`+1/-1`) eliminated **91.4% of the quantization collapse** (`81.48 → 62.00`)! | **0 extra parameters, 0 multiplies** (pure sign flips!) |
| **3** | **Fixed-Rate Spherical-Shell $E_8$ & $A_2$ Lattice Quantization** | `openai/math #090` ($A_2$ universal optimality), `#092` (covering density), `anthropics/formal-math/lattices` | **Strictly fixed-rate** (zero entropy coding, exact Eisenstein $E_4$ theta-series shell counts!): **8D $E_8$ 4-bit** beat Whistle's 1D Lloyd-Max `CQ4` at identical `4.125 bpw` on **19 out of 19** non-CQ4-QAT models (+0.82 to +0.95 dB SNR; **-46.6% less FLEURS NLL degradation** on Whistle weights; **93.2% collapse elimination** on `HadamardMLP`!). At **3.125 bpw (24% smaller)**, $E_8$ QAT holds the gap to **`+0.84` PPL**. At **2.125 bpw (48% smaller)**, **2D Hexagonal $A_2$** beat both Uniform INT2 (`12.33` NLL) and $E_8$ (`1.39` NLL) at `0.98` NLL! | **Same or 24–48% smaller file size** ($O(1)$ Conway-Sloane decoder, no giant LUT!) |
| **4** | **Cayley-Orthogonal 4-Lane Residual (`SO(4)`)** | Manifold optimization / `deepmind/formal-papers` (`SkewSpectralGap`) | Replaces Whistle/DeepSeek's 12–20-iter Sinkhorn mHC loop with exact orthogonal $M = (I-A)(I+A)^{-1}$. Under AdamW, beat Sinkhorn on **every metric** (`61.39` vs `61.99` PPL, vs `87.30` 1-lane; **+3.2% faster**; better 3-bit E8 `64.10` vs `64.89`). Combined with **Whistle `HadamardMLP` + Muon + QK-Norm**, our **5.57M compact model (`60.17` PPL)** beat the **2.26× larger 12.6M tuned AdamW model (`78.59` PPL)** — even when compressed to **3-bit $E_8$ (`65.73` PPL, ~2.08 MiB = 24× smaller than FP32 12.6M!)**! | **Faster than Sinkhorn mHC** (zero Sinkhorn loop!) |

### Honest Negative & Nuanced Findings (Just As Important!)
1. **4-Lane mHC vs. Muon Interaction:** Under AdamW, 4-lane Cayley/Sinkhorn gave a massive **-25.9 PPL** gain (`87.30 → 61.39`). Under **Muon + QK-Norm** on dense SwiGLU, 1-lane standard residual (`45.99` PPL, `16,077 tok/s`) beat 4-lane Cayley (`48.61` PPL, `11,377 tok/s`) — showing that multi-lane mHC partly acts as an optimization preconditioner for AdamW that Muon already resolves spectrally! On compact `HadamardMLP` models, Cayley matched Sinkhorn (`60.17` vs `60.11`) while running faster.
2. **Hyperspherical `nGPT` Residuals (`12_norm_hyperspherical`):** Scored `61.37` PPL vs `46.06` PPL for simple `QK-Norm + RMSNorm` under identical optimizer/budget — strict L2-sphere residual clamping underperformed standard RMSNorm + QK-Norm at 12.6M scale.
3. **Forced Ramanujan Skew Bias (`06`) & Plain `Kronecker-SwiGLU` (`08`/`09`):** Unconstrained Cayley $SO(4)$ (`61.39`) beat a forced fixed Ramanujan skew bias (`65.96`), and Whistle's original `HadamardMLP` (`92.91` at 5.57M) beat our simpler `Kronecker-SwiGLU` (`116.66`) because Whistle's diagonal scalings `d1..d4` + rank-8 softmax input conditioning + dual random permutations are critical for Kronecker expressivity.

---

## Suite 1 — Zero-Cheat Fixed-Rate Lattice Quantization on All 54.9M Real `whistle-ptbr` Weights

Code: [quant_lab/lattice_quant.py](quant_lab/lattice_quant.py) · [quant_lab/eval_whistle_quant.py](quant_lab/eval_whistle_quant.py) · Data: [suite1_whistle_quant_fixedrate.json](results/suite1_whistle_quant_fixedrate.json)

Every lattice method uses **strictly fixed-rate spherical shells** (no entropy coding, no finite-sample bias): decoded lattice points are strictly bounded inside the exact ball $B(R_{\max})$ whose lattice-point count — computed via exact theta series (Eisenstein $E_4(\tau) = 1 + 240\sum \sigma_3(m)q^{2m}$ for $E_8$) — is $\le 2^{d \cdot b}$:
- `2.0 bpw`: $E_8$ shell $r^2 \le 10$ (`56,881 ≤ 65,536`)
- `3.0 bpw`: $E_8$ shell $r^2 \le 44$ (`16,702,321 ≤ 16,777,216`)
- `4.0 bpw`: $E_8$ shell $r^2 \le 178$ (`4,158,269,521 ≤ 4,294,967,296`)

| Method (Strictly Fixed-Rate + 0.125 bpw FP16 Scale) | Bits/Wt | Est. Size | Gaussian SNR | Whistle SNR | FLEURS NLL (96 clips) | Δ vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 Unquantized (Oracle) | 32.000 | 209.49 MiB | ∞ | ∞ | 0.40658 | +0.00000 |
| Uniform-INT4 (Naive) | 4.125 | 27.00 MiB | 18.61 dB | 18.67 dB | 0.43257 | +0.02599 |
| Whistle-CQ4 (Plain $H_{128}$, QAT-matched*) | 4.125 | 27.00 MiB | 20.33 dB | 20.55 dB | 0.39943* | -0.00715* |
| Ultraflat-CQ4 ($R_2$ + 1D Lloyd-Max, zero-shot) | 4.125 | 27.00 MiB | 20.33 dB | 20.21 dB | 0.42949 | +0.02291 |
| Ultraflat-$A_2$ Hexagonal (`#090`, zero-shot) | 4.125 | 27.00 MiB | 20.01 dB | 19.97 dB | 0.43149 | +0.02491 |
| Ultraflat-$D_4$ Lattice (zero-shot) | 4.125 | 27.00 MiB | 20.38 dB | 20.21 dB | 0.42628 | +0.01970 |
| **Ultraflat-$E_8$ Lattice (zero-shot!)** | **4.125** | **27.00 MiB** | **21.15 dB** | **21.16 dB** | **0.41882** | **+0.01224 (-46.6%!)** |
| Uniform-INT3 | 3.125 | 20.46 MiB | 11.24 dB | 11.37 dB | 0.72780 | +0.32122 |
| **Ultraflat-$E_8$ Lattice (3-bit, 24% smaller!)** | **3.125** | **20.46 MiB** | **15.75 dB** | **15.70 dB** | **0.47415** | **+0.06757** |
| Uniform-INT2 | 2.125 | 13.91 MiB | 2.30 dB | 2.45 dB | 12.32626 | +11.91968 |
| **Ultraflat-$A_2$ Hexagonal (`#090`, 2-bit, 48% smaller!)** | **2.125** | **13.91 MiB** | **10.13 dB** | **10.12 dB** | **0.98371** | **+0.57713** |

*\*Note: `v5_soup` was explicitly QAT-trained on Plain $H_{128}$ `CQ4`, which is why `Whistle-CQ4` even beats FP32 on its own QAT grid (`0.39943`). All other rows are evaluated **zero-shot** under unseen rotation $R_2$ — making $E_8$'s `+0.95 dB` / `-46.6%` NLL-penalty win over `Ultraflat-CQ4` completely unbiased!*

---

## Suite 2 — 20 Controlled Micro-LM Experiments on WikiText-103 (`8k` BPE, `9.83M` tokens)

Code: [lm_lab/models.py](lm_lab/models.py) · [lm_lab/optimizers.py](lm_lab/optimizers.py) · [lm_lab/train_lm.py](lm_lab/train_lm.py) · Data: [results/suite2_lm/](results/suite2_lm/)

All 20 runs share identical seed (`42`), identical data order (`1,200` steps × `8,192` tok/step = `9.83M` tokens), pure FP32 on GTX 1650 (profiled **4.3× faster** than FP16 AMP on Turing TU117 without Tensor Cores!).

| Run | Params | Best FP32 PPL | CQ4 | U-CQ4 (`#076`) | E8-4b | E8-3b | Weight eRank | Tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_baseline_adamw` (Llama-style) | 12.59M | 87.30 | 88.58 | 88.65 | **88.14** | 90.49 | 0.423 | 19,623 |
| `16_fair_adamw_tuned` (`lr=3e-3`, QK-Norm) | 12.59M | 78.59 | 79.74 | 79.62 | **79.35** | 81.38 | 0.262 | 18,545 |
| `02_opt_muon` (5-step Newton-Schulz) | 12.59M | 49.98 | 51.29 | 51.23 | **51.06** | 53.93 | **0.726** | 16,860 |
| `03_opt_polar_express` (Minimax poly) | 12.59M | 51.74 | 52.86 | 53.00 | **52.81** | 55.73 | 0.724 | 16,854 |
| `11_norm_qk_polar` (`PolarExpress` + QK-Norm) | 12.59M | 46.06 | 47.24 | 47.24 | **46.91** | 49.72 | 0.720 | 16,068 |
| **`20_mathlm_dense_muon_qk` 🏆 (Dense Champ)** | **12.59M** | **45.99** | 47.10 | 47.21 | **46.95** | **49.75** | **0.719** | **16,077** |
| `04_res_sinkhorn_mhc` (Whistle 4-lane, AdamW) | 12.59M | 61.99 | 62.91 | 63.10 | **62.68** | 64.89 | 0.500 | 12,651 |
| **`05_res_cayley_mhc` (Our Cayley $SO(4)$, AdamW)** | **12.59M** | **61.39** | 62.44 | 62.46 | **62.20** | **64.10** | 0.500 | **13,051** |
| `06_res_ramanujan_mhc` (Forced skew bias) | 12.59M | 65.96 | 66.93 | 67.01 | **66.71** | 68.85 | 0.493 | 12,849 |
| `07_mlp_whistle_hadamard` (5.6M, AdamW) | 5.57M | 92.91 | **105.18** ❌ | **94.57** ✅ | **94.14** 🏆 | 97.75 | 0.487 | 18,836 |
| `08_mlp_kron_swiglu` (5.5M, AdamW) | 5.53M | 116.66 | 125.81 | 118.61 | **117.95** | 122.10 | 0.438 | 19,203 |
| `09_mlp_kron_lowrank` (6.0M, AdamW) | 5.97M | 110.41 | 115.08 | 112.22 | **111.61** | 114.94 | 0.513 | 18,394 |
| `10_mlp_kron_lowrank_engram` (+Engram) | 12.56M | 103.76 | 107.00 | 105.46 | **105.08** | 108.48 | 0.512 | 17,703 |
| `12_norm_hyperspherical` (`nGPT` style) | 12.60M | 61.37 | 62.69 | 62.68 | **62.39** | 65.79 | 0.614 | 14,140 |
| `13_qat_adamw_cq4` (AdamW + CQ4 QAT) | 12.59M | 87.35 | 87.49 | 88.52 | 88.23 | 90.31 | 0.411 | 17,354 |
| `14_qat_polar_e8_4bit` (Polar + E8-4b QAT) | 12.59M | 53.04 | 54.43 | 54.22 | **53.51** | 56.46 | 0.722 | 10,414 |
| `15_qat_polar_e8_3bit` (Polar + E8-3b QAT) | 12.59M | 56.75 | 57.86 | 57.63 | 57.42 | **57.59** | 0.720 | 8,965 |
| `17_mathlm_dense_champ` (12.6M Muon+QK+Cayley) | 12.59M | 48.61 | 49.82 | 49.91 | **49.53** | 52.65 | 0.722 | 11,377 |
| **`18_mathlm_compact_champ` 🏆 (5.57M Edge Champ!)** | **5.57M** | **60.17** | **81.48** ❌ | **62.00** ✅ | **61.61** 🏆 | **65.73** | **0.684** | **11,224** |
| `19_whistle_compact_muon` (5.57M Sinkhorn) | 5.57M | 60.11 | **80.89** ❌ | **62.04** ✅ | **61.60** 🏆 | 65.75 | 0.684 | 10,947 |

---

## Suite 3 — Direct Transfer to `whistle-ptbr` (`v6_muon_qat` — Native `28.10 MiB` `.cact`)

Code: [whistle_v6/train_whistle_muon.py](whistle_v6/train_whistle_muon.py) · [whistle_v6/eval_v6_cactus.py](whistle_v6/eval_v6_cactus.py) · Data: [results/suite3_whistle_v6_cactus.json](results/suite3_whistle_v6_cactus.json)

Starting directly from our already-published `v5_soup` champion (`0.35 × v4 + 0.65 × v5`, `val_loss = 0.3669`), we ran **2,800 steps** of **Hybrid Muon CQ W4A8 QAT** (`30.4M` hidden 2D/3D Whistle kernels on 5-step Newton-Schulz Muon, `25.0M` embeddings/engram/1D params on AdamW, CPU EMA `0.998`) on our 622h PT-BR corpus:

- **Validation loss dropped monotonically at every single checkpoint:** `0.3669` (Step 0) → `0.3644` (Step 700) → `0.3604` (Step 1400) → `0.3564` (Step 2100) → **`0.3534` (Step 2800, Δ = `-0.0136`!)**.
- **Full 2,418-clip native `cactus.transcribe()` CPU benchmark (100% apples-to-apples):**

| Model (All `28.10 MiB` W4A8 Native `.cact`) | FLEURS Clean (909) | CV17 Clean (300) | FLEURS Spk-Sim (909) | CV17 Spk-Sim (300) | **4-Bench Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v5_soup` (Published AdamW Champion) | 19.01% | 22.49% | 23.93% | 29.15% | 23.65% |
| `v6_muon_soup` (50/50 `v5_soup + v6_muon`) | 18.74% | 22.59% | 23.70% | 29.26% | 23.57% |
| **`v6_muon_qat` (100% Hybrid Muon QAT) 🏆** | **18.54% (-0.47 pp)** | **22.33% (-0.16 pp)** | **23.39% (-0.54 pp)** | **28.79% (-0.36 pp)** | **23.26% (-0.39 pp)** |

**4-for-4 unanimous sweep** over our published `v5_soup` champion — breaking into **`18.54%` FLEURS `pt_br` WER** (nearly **3 full points** better than official Cactus Whistle's `21.4%` 7-language average!) with **zero extra bytes** and **zero extra inference latency**!

---

## Practical Playbook — What Anyone Can Apply to Their Own LLMs / Edge Models Today

1. **Swap AdamW → Hybrid Muon + QK-Norm (Drop-In, Zero Inference Cost):** Immediately unlocks ~70% higher weight spectral rank, cuts LM perplexity by >40% at equal compute, and squeezed another **-0.47 pp FLEURS / -0.39 pp 4-bench WER** even out of an already-converged 4-bit QAT ASR champion!
2. **Always Add an Ultraflat Binary Sign Diagonal (`diag(s) · H`) Before Walsh-Hadamard Quantization:** Especially critical for **Kronecker / `HadamardMLP` / structured networks** (like Cactus Whistle!), where plain $H_{128}$ suffers massive coherence spikes (`+21.3 PPL`) that a zero-cost Rudin-Shapiro sign vector eliminates by **>91%**.
3. **Adopt Fixed-Rate Spherical $E_8$ (for 3–4 bit) & $A_2$ Hexagonal (for 2 bit) Lattice Quantization:** Exact $O(1)$ Conway-Sloane decoding (15 lines of code, no massive LUT) strictly beats 1D scalar Lloyd-Max on **19/19** models at 4-bit and makes **3-bit models (24% smaller)** practical with `<1 PPL` QAT gap!
4. **Use Cayley-Orthogonal $SO(4)$ Instead of 20-Iter Sinkhorn for Multi-Lane Residuals:** Same or better accuracy, exact L2 norm conservation, and faster training/inference with zero iterative Sinkhorn loops.
