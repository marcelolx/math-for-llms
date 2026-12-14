# Math for Small LLMs

**Peer-reviewed, fully reproducible empirical study of optimization, quantization geometry, residual-stream mixers, and hyperspherical normalization for small LLMs and on-device ASR (`whistle-ptbr`).**

- **Interactive Blog & Charts:** [marcelolx.github.io/math-for-llms](https://marcelolx.github.io/math-for-llms/)
- **Full Technical Report:** [REPORT.md](REPORT.md)
- **Thematic Audit & Prior Art:** [00-formal-math-audit.md](00-formal-math-audit.md)
- **On-Device ASR Model (`whistle-ptbr` v6):** [marcelolx/whistle-ptbr](https://huggingface.co/marcelolx/whistle-ptbr)

---

## Headline Verified Findings (Post-Peer-Review v2)

All experiments run deterministically on a single **NVIDIA GTX 1650 (4 GB VRAM)** with full validation splits, 3-seed error bars on primary comparisons, and a matched continuation control + cluster-level paired bootstrap 95% CIs on ASR:

1. **Hybrid Muon beats the strongest AdamW in our 3-LR sweep by −21.8% on 12.6M Micro-LMs:**
   - Untuned AdamW (`lr=1.5e-3`): `74.98 PPL`
   - Best swept AdamW (`lr=3e-3` + `QK-Norm` + GPT-2 `1/√(2L)` residual scaling, 3 seeds): **`55.64 ± 3.21 PPL`** *(note: `lr=1.5e-3` + `QK-Norm` + `1/√(2L)` was not separately swept)*
   - **Muon + QK-Norm (3 seeds):** **`43.52 ± 0.24 PPL`** (**−21.8%**, 13× lower seed std).
2. **Hybrid Muon transfers to 28.10 MiB `whistle-ptbr` ASR with $p = 0.0018$ vs. an AdamW+EMA continuation control (matched data, schedule, EMA, and selection):**
   - Starting from `v5_soup` (`19.01%` FLEURS Clean, `val_loss 0.3669`) and running 2,800 CQ W4A8 QAT steps (`seed=1337`, same `0.998/5` CPU EMA retaining ~32.6% `v5_soup` weight; note AdamW control used single untuned `lr=3.5e-5`, `betas=(0.9, 0.98)` vs `(0.9, 0.95)` in HybridMuon's AdamW subgroup):
   - **`v6_adamw_ctrl`**: `val_loss 0.3629`, FLEURS **`19.03%`** (`+0.01 pp, p = 0.914` ns — null effect).
   - **`v6_muon_qat`**: `val_loss 0.3534` (**3.4× larger drop**), FLEURS **`18.54%`** (**−0.49 pp vs AdamW**, 95% cluster-bootstrap CI `[−0.80, −0.17]`, **`p = 0.0018`** across 346 unique sentences; `−0.61 pp, p = 0.0020` on FLEURS Speaker-Sim; CV17 `-0.36 pp`, within 300-clip noise).
   - **`v7_muon_full`** (1 full 622h epoch continuation, `8,527` steps, `ema=0.9988/5`, no 8.5k AdamW counterpart): `val_loss 0.3315`, FLEURS **`17.33%`** (**−1.68 pp** vs `v5_soup`, CI `[−2.12, −1.25]`, **`p < 0.0001`**), FLEURS Speaker-Sim **`22.04%`** (**−1.89 pp**, **`p < 0.0001`**), CV17 **`22.02%`**, 4-bench mean **`22.63%`**.
3. **Single-stage Rudin-Shapiro `D·H` eliminates 90% of plain-`H` CQ4 DC-clipping collapse at 0 extra multiplies:**
   - On 3-seed `5.57M` `WhistleHadamardMLP` + Muon (`FP 55.92 ± 0.75`), plain Sylvester $H_{128}$ spikes to **`74.48 PPL`** (`+18.56`), with per-tensor ablation proving **87.3%** comes from tied `tok_emb` alone (`72.12`).
   - Single-stage `RS1 = diag(s_RS) @ H_128` (1 WHT, randomized-Hadamard family of QuIP#/QuaRot) drops it to **`57.79 PPL`**, deterministically guaranteeing a max DC Walsh coefficient of `0.125 < 0.2415` (whereas random $\pm 1$ signs exceed Lloyd-Max's `0.2415` ceiling **58%** of the time).
4. **Strictly fixed-rate $E_8$ achieves the highest weight SNR at every bit-width (`2/3/4-bit`) and best 2/3-bit Whistle NLL:**
   - Verified zero bit-budget overflow (`A2`: `16/64/256`; `D4`: `169/3,961/63,121`; `E8`: `56,881 / 16.70M / 4.16B`).
   - On all 54.9M Whistle weights + 385 FLEURS-val clips (`RS1` rotation, weight-only): $E_8$ wins at **2-bit** (`10.17 dB` / `0.968 NLL` vs 1D Lloyd-Max `9.33 dB` / `1.166` and $A_2$ `9.36 dB` / `1.429`), **3-bit** (`15.71 dB` / `0.441` vs `14.63 dB` / `0.461`), and leads weight SNR at **4-bit** (`21.18 dB` vs `20.32 dB`, winning zero-shot PTQ on 100% of evaluated Micro-LMs; at 4-bit Whistle NLL, $D_4$ `0.39455` and asymmetric Uniform-INT4 `0.39699` edge $E_8$ `0.39718`).
5. **Honest negative & revised findings:**
   - **True symmetry-broken 4-lane mHC (Sinkhorn & Cayley $SO(4)$) hurts at 12.6M scale** (`84.89 ± 3.73` and `114.56 ± 42.66` under AdamW vs `64.21 ± 1.95` 1-lane `0.5×`; `44.54` and `45.03` under Muon vs `43.52` 1-lane, ~35% slower).
   - **Fixed `nGPT` (core components: `√d_k` temperature, per-step weight normalization, `wd=0`)** reached **`52.44 PPL`** under AdamW (single seed; within 1 std of tuned AdamW `55.64 ± 3.21`, whose best seed hit `53.35`).

---

## Quick Reproduction

```bash
pip install -e .

# 1. Suite 1 (2-second standalone Gaussian + DC+1.0 fixed-rate lattice benchmark, CPU or GPU)
python -m math_for_llms.eval_lattice_gaussian

#    Full Whistle PT-BR 54.9M weights + 385-clip FLEURS-val benchmark (requires whistle-ptbr data/ckpts)
python -m math_for_llms.eval_whistle_quant --whistle-root /path/to/whistle-ptbr

# 2. Suite 2 v2 (Prepare WikiText-103 8k BPE + run all 43 controlled Micro-LM experiments)
python -m math_for_llms.prepare_wikitext
python -m math_for_llms.run_suite2_v2 --steps 1500

# 3. Suite 3 (Whistle PT-BR AdamW+EMA control vs Hybrid Muon + unified Cactus paired bootstrap CIs)
#    (Note: the released v6_muon_qat .cact came from the equivalent original script with identical data/schedule/EMA/grouping)
python -m math_for_llms.whistle_control_train --tag v6_adamw_ctrl --opt adamw --max-steps 2800
python -m math_for_llms.whistle_control_train --tag v6_muon_qat  --opt muon  --max-steps 2800
python -m math_for_llms.eval_whistle_paired
```

## Repository Structure

```text
math-for-llms/
├── 00-formal-math-audit.md           # Survey & prior-art attribution mapping
├── REPORT.md                         # Full peer-reviewed technical report + audit log
├── docs/
│   ├── build_blog.py                 # Generator for the interactive Plotly blog
│   └── index.html                    # GitHub Pages interactive research blog
├── results/
│   ├── suite1_whistle_quant_fixedrate.json
│   ├── suite2_v2/                    # All 43 v2 run JSONs + summary_v2.json
│   └── suite3_paired_bootstrap.json  # Unified Cactus eval + 10k cluster bootstrap CIs
└── src/math_for_llms/
    ├── lattice_quant.py              # Exact A2/D4/E8, Lloyd-Max 2/3/4b, RS1/Rand1/R2
    ├── optimizers.py                 # HybridMuon (5-step Newton-Schulz) & staged_poly
    ├── models.py                     # MicroLM (symmetry-broken mHC, fixed nGPT, HadamardMLP)
    ├── train_lm.py                   # Full-split val evaluator, per-tensor DC breakdown, ckpts
    ├── eval_lattice_gaussian.py      # Standalone 2s Suite 1 benchmark
    ├── eval_whistle_quant.py         # Full Suite 1 Whistle PT-BR benchmark
    ├── run_suite2_v2.py              # 43-run Suite 2 v2 orchestrator
    ├── whistle_control_train.py      # Suite 3 matched AdamW/Muon QAT continuation trainer
    └── eval_whistle_paired.py        # Suite 3 unified Cactus CPU eval + paired bootstrap
```
