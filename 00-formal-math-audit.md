# Formal Math Repositories → Practical LLM & Whistle Improvements: Research Audit

**Goal:** Audit the recent formal-math repositories from OpenAI (`openai/math`), Google DeepMind (`google-deepmind/formal-papers`), and Anthropic (`anthropics/formal-math`) with strict scientific honesty, identify which mathematical structures genuinely translate into practical improvements for small/edge models (`whistle-ptbr` and general micro-LLMs), and test every single hypothesis experimentally on our NVIDIA GTX 1650.

---

## 1. Honest Audit of the Three Repositories

We inspected the complete catalogs of all three repositories locally via sparse checkout (`refs/`):

| Repository | Scale | Primary Content | Direct Practical ML Transfer? |
| :--- | :--- | :--- | :--- |
| **`openai/math`** | 748 manuscripts / 379 result families (223k files) | Frontier pure math & TCS (Quasi-RH, BSD, Hodge, Geometric Langlands, $\omega \le 9/4$, sub-$n\log n$ FFT, Ramanujan graphs, Crouzeix, Littlewood polynomials, $A_2$ lattice optimality, spin glasses, optimal transport) | **Selective & High-Value:** Asymptotic TCS bounds like $\omega \le 9/4$ (`#107`) and $O(n(\log n)^{1-10^{-13}})$ FFT (`#130`) have galactic constants unusable at $d=512$. **However, 5 specific structural theorems map directly to practical LLM optimization, compression, and architecture!** |
| **`google-deepmind/formal-papers`** | 84k files (`PaperLib` shared Lean 4 library + ~25k formalized papers) | Broad reusable Lean 4 formalizations (`EuclideanSpectral`, `SkewSpectralGap`, `Entropy`, `Hypermatrix`, `Tropical`, etc.) | **Foundational library:** Serves as formal verification infrastructure rather than new ML algorithms; spectral gap & Euclidean Jordan frame structures reinforce Bridges 1 & 2 below. |
| **`anthropics/formal-math`** | 6 self-contained Lean 4 projects (`zeta23`, `3sum-apsp`, `eth`, `vp-vnp`, `lattices`, `isp-hilbert-spaces`) | Complexity separations (`VP ≠ VNP`, `ETH` refutation, sub-cubic `3SUM/APSP`), quantum lattice algorithms, Hilbert space invariant subspace counterexample | **Indirect / Conceptual:** Quantum lattice algorithms (`lattices/`) and min-plus matrix bounds (`3sum-apsp`) are asymptotic/quantum, while lattice geometry directly reinforces our practical **Lattice Vector Quantization** experiments (`A2`, `D4`, `E8`). |

---

## 2. Five Concrete Mathematical Bridges to Test Experimentally

Instead of hand-waving, we distill **5 specific, mathematically grounded techniques** tied directly to theorems in these repositories and test every single one apples-to-apples:

### Bridge 1 — Optimal Matrix-Polynomial Orthogonalization (Muon & Chebyshev Polar Express)
- **Math anchor:** `openai/math #325` (*Complete Crouzeix Conjecture:* $\|P(A)\| \le 2 \sup_{z \in W(A)} |P(z)|$, bounding matrix polynomials over the numerical range).
- **ML translation:** **Muon** (MomentUm Orthogonalized by Newton-Schulz) and **Polar-Express** (minimax/Chebyshev-optimal degree-5 odd matrix polynomials $P_k(G)$) project 2D gradient updates onto the nearest orthogonal matrix so all singular values equalize near 1.
- **Hypothesis:**
  1. Faster convergence and strictly lower validation loss than AdamW on a general micro-LM at equal compute.
  2. **Novel QAT hypothesis:** Orthogonalized matrix updates keep weight singular-value spectra flatter (fewer extreme outliers), making **4-bit CQ W4A8 Quantization-Aware Training** converge better — and directly transferring to **`whistle-ptbr` with ZERO inference overhead (still 28.10 MiB `.cact`)!**

### Bridge 2 — Ultraflat Binary Sign Rotations + Optimal Lattice Vector Quantization (`A2`, `D4`, `E8`)
- **Math anchors:**
  - `openai/math #076` (*Ultraflat real Littlewood polynomials:* binary `{-1, +1}` sequences with nearly constant Fourier magnitude $\approx \sqrt{N}$ — zero spectral spikes!)
  - `openai/math #090` (*Triangular / Hexagonal $A_2$ lattice universal optimality* in 2D) & `#092` (*Optimal convex-body lattice covering density*)
  - `openai/math #234` (*Orthogonally invariant Ising spin glasses:* Haar orthogonal rotations produce outlier-free isotropic distributions) & `anthropics/formal-math/lattices/`
- **Audit of Whistle's current CQ W4A8 (`whistle_torch.py:72`):**
  1. Whistle uses a **plain deterministic Walsh-Hadamard transform** $H_{128}$ with **no binary sign diagonal** $D \in \{-1, +1\}^{128}$! Coherent weight blocks (aligned with a Walsh basis row, e.g. DC/smooth rows) can *spike* under plain $H_{128}$ instead of flattening! Multiplying by a fixed **Ultraflat Rudin-Shapiro / Littlewood binary sign vector** $D$ (`H @ diag(s)`) costs **0 extra parameters and ~0 compute**!
  2. Whistle quantizes **each weight independently (1D scalar Lloyd-Max, 4 bits/weight)**. Quantizing blocks jointly on mathematically optimal lattices — **2D Hexagonal $A_2$** (universally optimal per `#090`), **4D $D_4$**, and **8D $E_8$** (Conway-Sloane exact $O(1)$ nearest-lattice-point decoder, no huge LUT!) — gives a fundamental sphere-packing/covering gain, either **slashing distortion at 4-bit** or **matching 4-bit quality at 3-bit / 2.5-bit (~25–38% smaller model!)**.

### Bridge 3 — Cayley-Orthogonal & Ramanujan Spectral-Gap Residual Mixing
- **Math anchors:** `openai/math #178` (*Deterministic nonbipartite Ramanujan graphs in every fixed degree*, achieving optimal spectral gap $|\lambda_2| \le 2\sqrt{d-1}$) & `deepmind/formal-papers` (`SkewSpectralGap`).
- **Audit of Whistle's current 4-lane mHC (`whistle_torch.py:119`):**
  - Whistle runs **20 iterations of logsumexp Sinkhorn** per sub-layer to keep its `4×4` lane mixer doubly-stochastic (convex averaging). Convex averaging guarantees no explosion, **but strictly shrinks variance** (all non-trivial eigenvalues $|\lambda_i| < 1$).
  - **Cayley-Orthogonal 4-Lane Mixing** ($M = (I - A)(I + A)^{-1}$ for skew-symmetric $A$) is **exact orthogonal** (every eigenvalue has $|\lambda_i| = 1$, exact L2 norm preservation, **zero Sinkhorn loop — 1 small `4×4` solve instead of 20 logsumexps!**).
  - **Ramanujan Expander Mixing** initializes/structures sparse cross-channel / multi-lane mixing with optimal Alon–Boppana spectral gap.

### Bridge 4 — Structured Tensor-Network MLPs (`Kronecker-SwiGLU` vs `HadamardMLP` vs `Dense SwiGLU`)
- **Math anchors:** `openai/math #265` (*Area laws and tensor networks*) & `#379` (*Euclidean tensor geometry*).
- **Audit of Whistle's `HadamardMLP` (`whistle_torch.py:195`):** Uses 3 Kronecker stages (`16×16 ⊗ 32×32`) + plain SiLU + random permutations.
- **Hypothesis:** Upgrading Whistle's Kronecker MLP with **SwiGLU gating** and/or **Butterfly/Ramanujan permutations** (and testing Low-Rank + Kronecker) can achieve strictly better perplexity-per-parameter than BOTH standard SwiGLU and Whistle's original `HadamardMLP`!

### Bridge 5 — Hyperspherical Geometry & QK-Norm (`nGPT` + Log-Sobolev Concentration)
- **Math anchors:** `openai/math #093` (*Dimension-free Log-Sobolev inequality for subgaussian log-concave measures*) & `#222` (*Spherical perceptrons*).
- **Hypothesis:** Normalizing `Q`, `K` (`QK-Norm`) and keeping weights/residuals on the unit hypersphere matches the exact spherical geometry of CQ quantization (`unit = rot / norm` on $S^{127}$!) and accelerates convergence + improves quantization stability.

---

## 3. Experimental Plan (Two Tracks)

1. **Suite 1 — Quantization Geometry on Real `whistle-ptbr` Weights (`quant_lab/`):**
   - Measure exact reconstruction MSE, layer-wise outlier suppression, AND real **end-to-end FLEURS PT-BR WER** of `whistle-ptbr` (`v5_soup`) under:
     - Uniform INT4 vs Whistle CQ-W4 vs **Ultraflat-Sign CQ-W4** vs **Hexagonal $A_2$ Lattice** vs **$D_4$ Lattice** vs **$E_8$ Lattice** (at 4-bit, 3-bit, and 2-bit!).
2. **Suite 2 — Controlled General Micro-LM Lab (`lm_lab/`):**
   - Train identical ~10M-parameter Transformers on **WikiText-103** (same seed, same token budget, exact same eval set) to test every single hypothesis in isolation (Suites B & C: Optimizers, Architectures, Quantization-Aware Training), then combine the proven winners into **`MathLM`**.
3. **Suite 3 — Direct Transfer to `whistle-ptbr` (`whistle_v6/`):**
   - Apply the winning zero-overhead techniques (e.g., **Muon / Polar-Express QAT** + any winning spectral regularizer) directly onto our 622h PT-BR training pipeline and benchmark on all 4 official `whistle-ptbr` test suites via `cactus.transcribe()` to see if we can beat our published **`19.01%` FLEURS / `22.86%` 4-bench mean**!
