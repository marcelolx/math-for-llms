# Math for LLMs — Turning Formal Mathematics Into Faster, Smaller, Stronger Models

[![Interactive Blog Post](https://img.shields.io/badge/Blog%20Post-GitHub%20Pages-22c55e?style=flat-square)](https://marcelolx.github.io/math-for-llms/)
[![Whistle PT-BR v6](https://img.shields.io/badge/Hugging%20Face-whistle--ptbr%20v6-yellow?style=flat-square)](https://huggingface.co/marcelolx/whistle-ptbr)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

> **Read the interactive blog post with live charts & code snippets:** **[marcelolx.github.io/math-for-llms](https://marcelolx.github.io/math-for-llms/)**
> **Full Technical Report:** [REPORT.md](REPORT.md) · **Formal Math Repo Audit:** [00-formal-math-audit.md](00-formal-math-audit.md)

We audited the late-2026 formal-math releases from OpenAI ([`openai/math`](https://github.com/openai/math)), Google DeepMind ([`google-deepmind/formal-papers`](https://github.com/google-deepmind/formal-papers)), and Anthropic ([`anthropics/formal-math`](https://github.com/anthropics/formal-math)) to ask one practical engineering question:

**Which mathematical structures actually make small LLMs and edge ASR models measurably better, smaller, or faster — when tested honestly on a single 4 GB consumer GPU (NVIDIA GTX 1650)?**

---

## Headline Results (4 Validated Breakthroughs)

| # | Technique | Math Origin | Verified Result | Inference Overhead |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Hybrid Muon + QK-Norm** (5-step Newton-Schulz Spectral Orthogonalization) | `openai/math #325` (Crouzeix matrix-polynomial bounds) | **12.6M Micro-LM (WikiText-103):** Val PPL **`87.30 → 45.99` (-47.3%)** vs AdamW (`78.59` tuned AdamW → **-41.5%**), +71.6% spectral effective rank.<br>**Whistle PT-BR Transfer (`v6_muon_qat`):** Swept our published `v5_soup` **4-for-4 across all 2,418 native Cactus CPU clips** (`FLEURS 19.01% → 18.54%`, `4-bench mean 23.65% → 23.26%`)! | **0 extra bytes, 0 extra FLOPs** |
| **2** | **Ultraflat Rudin-Shapiro Binary Sign Rotation (`D · H_128`)** | `openai/math #076` (Ultraflat Littlewood binary polynomials) | **Kronecker / `HadamardMLP` Quantization Rescue:** Plain Walsh-Hadamard `CQ4` suffered a **+21.31 PPL collapse** (`60.17 → 81.48`) due to basis coherence with Kronecker layers. Adding a deterministic Rudin-Shapiro sign vector (`+1/-1`) eliminated **91.4% of the collapse** (`81.48 → 62.00`)! | **0 extra params, 0 multiplies** (pure sign flips!) |
| **3** | **Fixed-Rate Spherical $E_8$ & $A_2$ Lattice Quantization** | `openai/math #090` ($A_2$ optimality), `#092`, `anthropics/formal-math/lattices`, Eisenstein $E_4$ | **Zero entropy coding, exact $O(1)$ Conway-Sloane decoding:** Fixed-rate **8D $E_8$ 4-bit** beat 1D Lloyd-Max `CQ4` at identical `4.125 bpw` on **19/19** non-CQ4-QAT models (+0.82 dB SNR; **-46.6% less FLEURS NLL penalty** on Whistle weights; **93.2%** collapse cut on `HadamardMLP`). **3-bit $E_8$ QAT** (`24%` smaller) held the gap to `+0.84` PPL. **2-bit Hexagonal $A_2$** (`48%` smaller) beat both INT2 (`12.33` NLL) and $E_8$ (`1.39` NLL) at `0.98` NLL! | **Same or 24–48% smaller model** |
| **4** | **Cayley-Orthogonal $SO(4)$ 4-Lane Residual** | `deepmind/formal-papers` (`SkewSpectralGap`) / orthogonal manifolds | Replaces iterative Sinkhorn mHC (`12–20` loops) with exact orthogonal $M = (I-A)(I+A)^{-1}$. Under AdamW, beat Sinkhorn on every metric (`61.39` vs `61.99` PPL, faster, better 3-bit E8). Combined with `HadamardMLP` + Muon + QK-Norm, our **5.57M compact model (`60.17` PPL)** crushed the **2.26× larger 12.6M tuned AdamW model (`78.59` PPL)** — even at **3-bit $E_8$ (`65.73` PPL, ~2.08 MiB = 24× smaller!)**. | **Faster than Sinkhorn mHC** |

---

## Reproducing Everything From Scratch

```bash
git clone https://github.com/marcelolx/math-for-llms.git
cd math-for-llms
uv sync   # or: pip install -e .
```

### 1. Prepare WikiText-103 (`40M` train / `283k` val tokens, `8,192`-vocab BPE)
```bash
PYTHONPATH=src python -m math_for_llms.prepare_wikitext
```

### 2. Run the Controlled 20-Experiment Micro-LM Benchmark Suite
```bash
# Runs all 15 core ablations (Optimizers, Residuals, MLPs, Norms, E8 QAT)
PYTHONPATH=src python -m math_for_llms.run_suite2

# Runs Tuned AdamW Fairness Control + Dense & Compact MathLM Champions
PYTHONPATH=src python -m math_for_llms.run_champions
```

### 3. Run Standalone Fixed-Rate Lattice Quantization Benchmark (`A2`, `D4`, `E8` vs 1D Lloyd-Max)
```bash
PYTHONPATH=src python -m math_for_llms.eval_lattice_gaussian
```

### 4. Rebuild the Interactive GitHub Pages Blog Post From JSON Results
```bash
python docs/build_blog.py
```

---

## Repository Structure

```text
math-for-llms/
├── docs/
│   ├── index.html                   # Live GitHub Pages interactive blog post
│   ├── build_blog.py                # Generates docs/index.html directly from results/*.json
│   └── .nojekyll
├── src/math_for_llms/
│   ├── lattice_quant.py             # Rudin-Shapiro RHT + exact O(1) A2/D4/E8 Conway-Sloane quantizers
│   ├── optimizers.py                # HybridMuon (Newton-Schulz) & PolarExpressMuon
│   ├── models.py                    # Modular Micro-LM (Cayley SO(4), Sinkhorn, HadamardMLP, QK-Norm, E8-QAT)
│   ├── prepare_wikitext.py          # WikiText-103 8k BPE dataset builder
│   ├── train_lm.py                  # Deterministic trainer + multi-quantization & spectral rank evaluator
│   ├── run_suite2.py                # 15 core controlled ablations
│   ├── run_champions.py             # Tuned AdamW control + Dense & Compact MathLM champions
│   └── eval_lattice_gaussian.py     # Fast standalone Gaussian packing-gain verifier (A2 / D4 / E8)
├── results/
│   ├── suite1_whistle_quant_fixedrate.json
│   ├── suite2_lm/                   # All 20 controlled Micro-LM experiment JSON logs
│   └── suite3_whistle_v6_cactus.json
├── 00-formal-math-audit.md          # Honest audit of openai/math, deepmind/formal-papers, anthropic/formal-math
├── REPORT.md                        # Full technical report
└── pyproject.toml
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
