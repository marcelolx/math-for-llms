# Audit of 2026 Formal-Math Repositories & Prior-Art Mapping for Small LLMs

This document records our initial survey of three public formal-mathematics repositories and explains honestly how they relate to existing machine-learning prior art and the three controlled experimental suites in this repository.

> **Attribution note (revised after independent peer review):** We did **not** reuse or verify Lean proof terms from these repositories. Their results served only as **thematic inspiration** for selecting established and experimental mathematical primitives to benchmark empirically. Every implemented algorithm traces primarily to the classical mathematics and ML prior art cited below.

---

## 1. Repositories Surveyed

| Repository | Scope |
|---|---|
| `openai/math` | Large collection of mathematical problems and solutions (e.g., #076 ultraflat Littlewood polynomials, #090 triangular-lattice energy optimality, #092 covering density, #093 log-Sobolev, #178 Ramanujan graphs, #234 spin glasses, #325 Crouzeix conjecture). |
| `google-deepmind/formal-papers` | Lean formalizations of classical and contemporary papers (e.g., spectral gap bounds, sphere packing, analytic number theory). |
| `anthropics/formal-math` | Lean formalizations including quantum lattice algorithms (`lattices/`). |

---

## 2. Thematic Inspiration vs. Actual Mathematical & ML Prior Art

| Implemented Technique | Thematic Inspiration (Repos) | Actual Mathematical & ML Prior Art | What We Tested Empirically |
|---|---|---|---|
| **Hybrid Muon** (5-step Newton-Schulz orthogonalized updates + AdamW on embeddings/1D) | `openai/math` #325 (matrix functional calculus; note Crouzeix applies to non-normal matrices, whereas Muon acts on normal $X^\top X$ where the spectral theorem is already exact) | **Muon** (Jordan et al., 2024); **Moonlight** (Liu et al., 2025); **Polar Express** (Amsel et al., 2025) | Suite 2 (tuned AdamW vs Muon, 3 seeds) & Suite 3 (Whistle PT-BR QAT vs matched AdamW+EMA control). |
| **Single-stage Rudin-Shapiro Hadamard** ($R_1 = \mathrm{diag}(s_{\mathrm{RS}}) H_{128}$) | `openai/math` #076 (flat/ultraflat $\pm 1$ polynomials; note RS is *flat* with crest $\le \sqrt{2}$, not ultraflat, and its key quantization property is its plateaued **Walsh** spectrum from the 1950s) | **QuIP#** (Tseng et al., 2024), **QuaRot** (Ashkboos et al., 2024), **SpinQuant** (Liu et al., 2024); Rudin (1959) / Shapiro (1951) | Suite 1 (Gaussian DC+1.0 stress test & Whistle PT-BR) & Suite 2 (per-tensor DC-clipping ablation on `HadamardMLP`). |
| **Strictly Fixed-Rate Spherical Lattice Quantization** ($A_2$, $D_4$, $E_8$) | `openai/math` #090 (energy optimality, distinct from quantization), `anthropics/formal-math/lattices/` (thematically related) | **Conway & Sloane** (*Sphere Packings, Lattices and Groups*: $O(1)$ decoders & theta series $N_{D_4}$, $N_{E_8}=240\sigma_3$); **QuIP# E8P** (Tseng et al., 2024); Fejes Tóth / Newman ($A_2$ quantizer) | Suite 1 (2/3/4-bit exact fixed-rate vs fair 1D Lloyd-Max & asymmetric Uniform) & Suite 2 (zero-shot PTQ across all trained Micro-LMs). |
| **Symmetry-Broken 4-Lane Residual Mixers** (Sinkhorn doubly-stochastic & Cayley $SO(4)$) | `google-deepmind/formal-papers` (spectral gap / norm stability); classical Cayley transform (1846) | **Hyper-Connections** (Zhu et al., 2024); **DeepSeek mHC** (manifold-constrained hyper-connections) | Suite 2 (3-seed comparison vs explicit 1-lane `0.5x` and `1/sqrt(2L)` controls under both AdamW and Muon). |
| **Hyperspherical Transformer (`nGPT`)** | `openai/math` #093 (sphere concentration) | **nGPT** (Loshchilov et al., 2024): unit-sphere hidden states, $\sqrt{d_k}$ cosine attention temperature, per-step weight normalization, $wd=0$ | Suite 2 (corrected nGPT implementation under AdamW & Muon). |
| **QK-RMSNorm** | Stability under larger step sizes | **QK-Norm** (Dehghani et al., 2023) | Suite 2 (paired with both tuned AdamW and Muon). |

---

## 3. Target Deployment Model (Whistle PT-BR)

For end-to-end ASR transfer (Suite 3), we target our open-source 28.10 MiB on-device Brazilian Portuguese ASR model (`marcelolx/whistle-ptbr`, starting from `v5_soup`: `19.01%` FLEURS Clean, `22.49%` CV17 Clean, `23.93%` FLEURS Speaker-Sim, `29.15%` CV17 Speaker-Sim; **23.65%** 4-benchmark mean across all 2,418 full-test clips in native `cactus.transcribe()`).
