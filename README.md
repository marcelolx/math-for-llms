# Math for Small LLMs

**An open, peer-reviewed empirical catalogue of what actually works — and what fails — when building ultra-efficient small LLMs (`≤500M` "20W Brain") and on-device speech models.**

- **Interactive Research Blog (Charts & Searchable Catalogue):** [marcelolx.github.io/math-for-llms](https://marcelolx.github.io/math-for-llms/)
- **Full Technical Report (Suites 1–3):** [REPORT.md](REPORT.md) · **Prior-Art Audit:** [00-formal-math-audit.md](00-formal-math-audit.md)
- **Production Edge PT-BR ASR (`bemtevi v2.0.1`):** [github.com/marcelolx/bemtevi](https://github.com/marcelolx/bemtevi) · [huggingface.co/marcelolx/bemtevi](https://huggingface.co/marcelolx/bemtevi)

Every single experiment in this repository is **SHA-256 pre-registered before training**, evaluated across **multiple seeds** with zero-shot quantization checks (`W4A8` / `E8`) and **10,000-resample paired cluster bootstraps / Holm-Bonferroni correction**, and independently verified by a **read-only CPU-only audit** (`REVIEW_*.md`). All **20 gates** (`Suites 1–3`, `Phase 3 3A–3H`, `Phase 5 & Wave 3 5A–5X`) ran strictly on local consumer hardware (**NVIDIA GTX 1650 4 GB + Apple M4 Pro 24 GB**) at **`$0.00` cloud spend**.

---

## The Locked "20W Brain" Core v2 Blueprint

After testing ~40 architectures, mixers, quantizers, memory mechanisms, and post-training recipes head-to-head, here is the clean, undefeated stack that survived every audit:

| Layer | Locked Winner | Audited Proof |
|---|---|---|
| **Backbone (`champ_g6`)** | **`2:1 Local-SWA64-RoPE + Global-NoPE`** + all-layer post-SDPA gating (**`g6`**) + algebraically folded **`R=1 direct_ag`** | Scales `12.8M → 94.2M` at **`1.64×–2.36×` dense-equivalent efficiency** (`28.6M` beats `58.3M` dense at `0.49×` params), **`2.95×` smaller 8K KV**, beats dense on **`FineWeb-Edu`** (`-3.81%` FP32 / `-4.64%` W4 / `-10.40%` 4× `T=2048`), **Python code** (`-4.56%` W4 / `-11.8%` 4×), and **`99.88%` 4× OOD MQAR**. |
| **Zero-PyTorch CPU Runtime** | ONNX **`MatMulNBits` W4A8** + pure-NumPy bit-packed INT4 HostRAM Engram (`"torch" not in sys.modules`) | **`58.8M champ_g6`** (`50.76 MiB` disk) runs **`934 → 498.7 tok/s`** on M4 Pro CPU `B=1` across `T=512..8192` (**`1.991×` faster than dense at 8K**, **`61.7 MiB` lower live RSS**, `0.0` causal leak). |
| **Tier 1 Static Lexical Memory** | Clean-room **`2.50-bpw` Log2Bit STE `Engram`** + `engram-lse` **`DeltaStore` + `tombstone_mask`** | Compresses `33.6M` lexical rows to **`10.00 MiB`** (`6.40×` smaller than FP16, `1.80×` smaller than INT4) at **`+0.003 PPL` vs INT4**; **`0.00%` stale edit leak** at **`3.91 µs`** CPU lookup. |
| **Tier 3 Online Episodic Memory** | Zero-shortcut **`K=4` Span-Write `Forget-Sparse FWEM`** (`0.378 MiB` INT8 + `5 KiB` Verbatim, QR anti-collapse init) | **`0.00e+00` LM interference**, `< 1.2e-6` WY parity, up to **`67.58%` ID4 / `56.25%` OOD8** open-domain unseen-entity Gist EM and **`95.7%` ID4 / `90.6%` OOD8** Verbatim EM. |
| **Compression & Curvature Audit** | Zero-byte **Multiplicative Row-Scale Forward-KL** + **`E8`** / ORT `{2,4,8}`-bit **MCKP** + Clean-Room **`K-FAC`** | **`E8 + Rel-FKL`** hits `40.93` PPL at 4-bit (`+0.48` from FP32); label-free **`K-FAC`** proves `champ_g6 + Engram` keeps **`99.3%` Closed-Book facts & `96.3%` Logic** even after pruning `50%` of low-curvature core weights (vs Dense collapsing `93.4% → 29.7%`!). |
| **Real-World ASR Transfer** | **`11.35 MiB`** Zero-PyTorch ONNX W4A8 PT-BR `champ_g6` neural rescorer (`5p_ptbr_15m_100mtok`) | Drops blind 2,418-clip **`bemtevi v2`** 4-split mean WER from `11.55%` (greedy) / `10.63%` (4-gram) to **`9.45%` pure-neural** at **`12.65 ms` CPU** (`p < 2e-4`; FLEURS Clean `8.25%` / `6.24%` Spoken KP, CV17 Clean `8.54%`). |

---

## Honest Negatives (What We Tested & Dropped)

Publishing negative results is half the point of this repository. Every mechanism below was implemented cleanly, pre-registered, audited on CPU, and **dropped** (or strictly scoped as conditional) because it lost head-to-head against our simpler locked stack:

- **Dropped in Suites 1–2 & Phase 3:** Non-degenerate 4-lane Sinkhorn/Cayley `mHC` (`+1.0–1.5 PPL`, 35% slower), `Recirculation` / `Latent Feedback` / `Block AttnRes`, `InfiLoop` / `CLR` / `U-MoLT` / `Final-Loop Mixtures`, `ParaTTT` (short-context), `STRAT` / `ReJEPA log-cosh` / `StepJEPA`, `CoreQ` & `RCO`.
- **Dropped in Wave 3 (`5U`, `5V`):** Clean-room `LLD` (`2.5×` waterfilling works, but `406 PPL` WT-103), `LeT` `vMF` for text LM (`89.5%` maze diversity works, but `91.6 PPL` WT-103), `Polyphase` (`+0.025 PPL` at `3.13×` FLOPs, gate shuts to `0.00%`), `CyFA` (`+3.07 PPL`, `52.7%` 4× MQAR, `2.89×` slower), and `HorizonKV` 1-slot residual on `2:1` hybrids (`4×` MQAR `99.9% → 49.6%`).
- **Conditional (Specific Regimes Only):** `NVIDIA Dory 2.0 / ELR` (cures `k=1` collapse `60×` for `0.62×`-param elastic edge fallback, but trails dense `champ_g6`), Apple `Hierarchical FFN-Memories` (real routing & `0.0` prefix leak, but needs `≥10B`-token corpora), `Catalyzed Finetuning` (post-RL only; `WiSE-FT λ=0.50` wins on base LMs), and `NVIDIA FlashREINFORCE` (`-245 MiB` zero-ref memory, `0.0 pp` W4 drop, `88×` less forgetting than off-dist SFT; scale LR `~3×` at `300M+`).

---

## Complete Audited Gate Index

### Suites 1–3 — Foundations (GTX 1650, Peer-Reviewed v2)
1. **Hybrid Muon + QK-Norm** beats best swept AdamW by **`-21.8%`** (`43.52 ± 0.24` vs `55.64 ± 3.21` PPL, 13× lower std) and transfers to `28.10 MiB` `whistle-ptbr` ASR (`19.03% → 18.54%`, `p = 0.0018`; 1 full epoch **`17.33%`** FLEURS).
2. **Single-stage Rudin-Shapiro `D·H`** eliminates **90%** of plain-`H` CQ4 DC-clipping collapse (`74.48 → 57.79` PPL) at zero extra multiplies.
3. **Strictly fixed-rate `E8` lattice** leads weight SNR at every bit-width (`10.17 / 15.71 / 21.18 dB` at 2/3/4-bit) and 2/3-bit Whistle NLL.

### Phase 3 — Small-LLM Breakthrough Ladder (9/9 Audited Gates)
[Gate 3A](phase3/GATE3A_REPORT.md) (Depth residuals) ·
[Gate 3B](phase3/GATE3B_REPORT.md) & [Gate 3B+](phase3/GATE3B_PLUS_REPORT.md) (`R=1` folded `direct_ag`) ·
[Gate 3C](phase3/GATE3C_REPORT.md) (`2:1 SWA-RoPE + Global-NoPE`) ·
[Gate 3D](phase3/GATE3D_REPORT.md) (`DeepSeek Engram` tall-narrow) ·
[Gate 3E](phase3/GATE3E_REPORT.md) (Latent reasoning nulls) ·
**[Gate 3F Finale](phase3/GATE3F_REPORT.md)** (18/21 Holm sub-FLOP triple stack) ·
[Gate 3G](phase3/GATE3G_REPORT.md) (Row-scale FKL + `E8` + Exact DP MCKP) ·
[Gate 3H](phase3/GATE3H_REPORT.md) (`Forget-Sparse FWEM` + `5 KiB` Verbatim) ·
[Ledger (`results.tsv`)](phase3/results.tsv)

### Phase 5 & Wave 3 — "20W Brain" Core v2 & Edge Proof (11/11 Audited Gates)
[Phase 5 Summary Notes](phase5/PHASE5_NOTES.md) ·
[5A](phase5/GATE5A_REPORT.md) (Core v2 `g6`, `WiSE-FT`, compression) ·
[5M](phase5/GATE5M_REPORT.md) (`12.8M→58.8M` scaling, `Multi-Stream`) ·
[5N](phase5/GATE5N_REPORT.md) (`9.88%` PT-BR rescorer, `8K` extrap, fused INT4 kernel) ·
[5P](phase5/GATE5P_REPORT.md) (`9.45%` PT-BR v3, `100M` 4-point power law, zero-shortcut FWEM) ·
[5Q](phase5/GATE5Q_REPORT.md) (`11.35 MiB` zero-PyTorch ONNX rescorer, Python code transfer) ·
[5R](phase5/GATE5R_REPORT.md) (`K=4` Span-Write FWEM, spoken `WiSE-FT` diagnostic) ·
[5S](phase5/GATE5S_REPORT.md) (`FineWeb-Edu` pass, `9.36%` MWER+MBR floor) ·
[5T](phase5/GATE5T_REPORT.md) (`498.7 tok/s` 58.8M ONNX CPU @8K, `67.6%` ID4 FWEM) ·
[5U](phase5/GATE5U_REPORT.md) (`LLD`, `LeT`, `Dory 2.0`, `Polyphase`) ·
[5V](phase5/GATE5V_REPORT.md) (`2.50-bpw` Engram, `DeltaStore`, `CyFA`, `HorizonKV`, Apple FFN-Mem) ·
**[5X Finale](phase5/GATE5X_REPORT.md)** (Clean-room `K-FAC` `99.3%` decoupling, `FlashREINFORCE`)

---

## Quick Reproduction

```bash
git clone https://github.com/marcelolx/math-for-llms.git && cd math-for-llms
pip install -e .

# 1. Suite 1 (2-second standalone Gaussian + DC fixed-rate lattice benchmark, CPU or GPU)
python -m math_for_llms.eval_lattice_gaussian

# 2. Suite 2 v2 (Prepare WikiText-103 8k BPE + run controlled Micro-LM experiments)
python -m math_for_llms.prepare_wikitext
python -m math_for_llms.run_suite2_v2 --steps 1500

# 3. Rebuild the interactive editorial blog directly from verified JSON logs in results/
python docs/build_blog.py
```

## Repository Structure

```text
math-for-llms/
├── README.md                  # Executive summary & locked "20W Brain" Core v2 blueprint
├── REPORT.md                  # Peer-reviewed technical report (Suites 1–3)
├── 00-formal-math-audit.md    # Formal math & prior-art attribution audit
├── docs/
│   ├── build_blog.py          # Editorial HTML + Plotly generator (reads verified JSONs)
│   └── index.html             # Live GitHub Pages interactive catalogue
├── phase3/                    # Pre-reg locks, reports & independent audits (Gates 3A–3H)
├── phase5/                    # Pre-reg locks, reports & independent audits (Gates 5A–5X)
├── results/                   # Compact verified JSON outputs (Suites 1–3, Phase 3, Phase 5)
└── src/math_for_llms/         # Clean-room PyTorch, ONNX, K-FAC, FWEM & RL implementations
```
