# Math for Small LLMs

**Peer-reviewed, fully reproducible empirical study of optimization, quantization geometry, residual-stream mixers, and hyperspherical normalization for small LLMs and on-device ASR (`whistle-ptbr`).**

- **Interactive Blog & Charts:** [marcelolx.github.io/math-for-llms](https://marcelolx.github.io/math-for-llms/)
- **Full Technical Report (Suites 1–3):** [REPORT.md](REPORT.md)
- **Phase 3 Audited Gate Reports (COMPLETE 9/9):** [Gate 3A](phase3/GATE3A_REPORT.md) · [Gate 3B](phase3/GATE3B_REPORT.md) · [Gate 3B+](phase3/GATE3B_PLUS_REPORT.md) · [Gate 3C](phase3/GATE3C_REPORT.md) · [Gate 3D](phase3/GATE3D_REPORT.md) · [Gate 3E](phase3/GATE3E_REPORT.md) · **[Gate 3F Finale](phase3/GATE3F_REPORT.md)** · [Gate 3G](phase3/GATE3G_REPORT.md) · [Gate 3H](phase3/GATE3H_REPORT.md) · [results.tsv](phase3/results.tsv)
- **Phase 5 & 5.5 Audited Gate Reports ("20W Brain" Core v2 + Wave 3 + `bemtevi` Edge Rescorer, `$0.00` Cloud):** [Phase 5 Notes](phase5/PHASE5_NOTES.md) · [Gate 5A](phase5/GATE5A_REPORT.md) · [Gate 5M](phase5/GATE5M_REPORT.md) · [Gate 5N](phase5/GATE5N_REPORT.md) · [Gate 5P](phase5/GATE5P_REPORT.md) · [Gate 5Q](phase5/GATE5Q_REPORT.md) · [Gate 5R](phase5/GATE5R_REPORT.md) · [Gate 5S](phase5/GATE5S_REPORT.md) · [Gate 5T](phase5/GATE5T_REPORT.md) · [Gate 5U](phase5/GATE5U_REPORT.md) · **[Gate 5V (Wave 3)](phase5/GATE5V_REPORT.md)**
- **Thematic Audit & Prior Art:** [00-formal-math-audit.md](00-formal-math-audit.md)
- **On-Device PT-BR ASR Models:** [Bem-te-vi 81M (`marcelolx/bemtevi`)](https://huggingface.co/marcelolx/bemtevi) · [Whistle PT-BR v7/v10 (`marcelolx/whistle-ptbr`)](https://huggingface.co/marcelolx/whistle-ptbr)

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

## Phase 3 — Small-LLM Breakthrough Ladder (COMPLETE — All 9 Gates `3A–3H` Audited!)

Starting from our locked `12.59M` Hybrid Muon + QK-Norm baseline (`43.565 ± 0.092 PPL`, `1.34636 BPB`, `W4A8 45.203`), every Phase 3 gate executes in a fresh clean-refresh session across **3 seeds (`42, 43, 44`)**, Holm-Bonferroni family correction, zero-shot `W4A8`/`RS1-CQ4`/`E8-4bit` PTQ, and an independent read-only CPU audit with empirical GPU verification:

- **Gate 3A ([Report](phase3/GATE3A_REPORT.md)):** `Recirculation`, `Latent Feedback`, `Block AttnRes`, and `FB+AttnRes` all **DROPPED** (null or lose iso-FLOP / 1× sequential decode). `nanochat x0_resid` (`+12` params, `43.438 ± 0.054`) remains weak `CONDITIONAL`.
- **Gate 3B ([Report](phase3/GATE3B_REPORT.md)):** `emb_gain` (`43.567`, `p = 0.947`) cleanly refuted Gate 3A's embedding-gain hypothesis; `InfiLoop` (`2610.11570`) **DROPPED** without deep supervision; `LOOM + AdaLN-Zero` (`6L×2 = 42.020`, `p_holm = 0.0236` iso-token) loses `-4.93 PPL` to iso-train-FLOP `6L` dense (`36.852`) at ~1 TPP.
- **Gate 3B+ ([Report](phase3/GATE3B_PLUS_REPORT.md)):**
  - **`R=1` Folded Per-Layer Affine+Gate — `PROMOTE (low-risk default)` for ≤500M LLMs:** Minimal `direct_ag` (`+13.8k` params, no MLP) reaches **`43.355 ± 0.069 PPL`** (`-0.210`, `p = 0.0053`, Family-A Holm `0.0475`); `adaln_r1` reaches **`43.256 ± 0.186`** and persists at 2,642 steps (`36.530` vs `36.852`, `-0.87%`). Algebraic weight folding achieves **`1.00×` decode latency** (`8.01 ms` GPU / `6.70 ms` CPU, `+31.5 KB` FP16 biases, `44.862` W4A8).
  - **High-TPP (`41–62` non-emb TPP):** Data saturation narrows `LOOM 4L×2+AdaLN` (`44.136`) and flat-latency batched `OmegaLoop SRP` (`44.225`, `3,520 tok/s` at `B=32`) to `+0.20 / +0.29 PPL` behind iso-train-FLOP dense (`43.934`, W4A8 diff NS `p_holm = 0.273`). `CLR`, `U-MoLT`, and `Final-Loop Mixtures` (`+17.7%` FLOPs) are **DROPPED**.
- **Gate 3C ([Report](phase3/GATE3C_REPORT.md)):**
  - **`2:1 Local-SWA-RoPE (W=64) + Global-NoPE Gated Attention` — `PROMOTE (strong default)` for ≤500M LLMs:** Reaches **`42.567 ± 0.137 PPL`** (**`-0.998` FP32 `p_holm_pool = 0.0169`**, **`-1.040` W4A8 `p_holm = 0.0009`**) at **`-1.6%` fewer training MACs**, **`2.91×` smaller 4K KV**, and **`2.65×` GPU / `2.17×` CPU `B=32` speedup @4K**, composing cleanly with `R=1 direct_ag` (`42.382`).
  - **NLMS-stabilized `ParaTTT (N=2)`:** Passes all 4 `TTT-On − TTT-Off` guardrails (`-219` to `-245` PPL, `p_holm ≤ 0.0125`) and flat `384 KiB` `O(1)` state, but loses short-context LM and widens W4A8 gap `+0.87–0.88` (`CONDITIONAL ≥12K` / `DROP`).
- **Gate 3D ([Report](phase3/GATE3D_REPORT.md)):**
  - **`DeepSeek Engram` + `HashTrace` Tall-Narrow — `PROMOTE` for ≤500M LLMs (11/11 LM hypotheses pooled-Holm sig `p_holm ≤ 0.015`):** `engram_narrow` (`65,536×32`, `15.29 MiB` W4+RAM4) reaches **`41.739 ± 0.065 PPL`** (`-1.486` vs iso-FLOP `43.225`, `W4+RAM8 43.061`, `On-Off -13.43`), beating iso-byte `wide` (`16,384×128`) by **`-0.545 PPL` (`p_holm = 0.0146`)**; `engram_large` (`262,144×32`, `0` extra FLOPs) reaches **`40.939`** (`W4+RAM8 42.141`, 89% of `6L→12L` dense gap); composes additively with `direct_ag` (`41.518`); **High-TPP `4L` crushes iso-FLOP dense by `-5.64` FP32 / `-7.52` W4A8 (`p_holm = 0.00051`)**; 32k static facts jump **`9.36% → 99.97%`** with ~0% unified-RAM latency delta.
- **Gate 3E ([Report](phase3/GATE3E_REPORT.md)):**
  - **Honest negative across 55 M4 Pro runs (0/20 pooled Holm sig, zero GPL):** Iso-param alternating clean-room `STRAT` (`-25%` KV, `0.00e+00` trained Data→Type leak) loses 3/3 WikiText-103 seeds (`44.202` vs `43.558`, `+0.644, p=0.0090`; W4A8 `+0.784`; MPS decode `1.15×` slower) and pure `STRAT` collapses ProntoQA (`49.8%`); `ReJEPA log-cosh` ties/trails MSE (`p=0.18–0.83`); `StepJEPA` fails ID (`50.0%` ProntoQA) under Stage-2 readout/halt confounds while `MSE+SIGReg` & `+SADL` prove real latent register retention (`erank 3.6→11.3/24.4`, up to `80%` OOD probe on uncollapsed seeds). Zero Gate 3E mechanisms advance to Gate 3F.
- **Gate 3G ([Report](phase3/GATE3G_REPORT.md)):**
  - **Zero-Byte Multiplicative Row-Scale Forward-KL + 2-Stage Blockwise `GSQ` + Exact DP `MCKP` — `PROMOTE` (clean-room, zero AGPL, read-only `bemtevi v1.0`):** Pre-reg `3G.1` (`2/12` pooled Holm) exposed raw additive-LR overshoot & `65k` e2e `GSQ` overfitting; 3-seed `3G.1b` + calibrated `E8` audit control proved multiplicative Row-Scale FKL (`0` extra B) drops plain W4A8 to **`43.425`** (`-0.590, p=0.0069`, `top1 90.05%`) and orthogonally boosts **`E8 + Rel-FKL`** to **`42.982` (4b, `+0.58` from FP32) / `44.544` (3b) / `52.326` (2b)** (`p≤0.0014` vs scalar), while 2-stage scalar `GSQ + Rel-FKL` hits **`45.112` (3b) / `55.801` (2b)** (closing `68–73%` of gap to calibrated `E8`). On `bemtevi v1.0` (`2,418`-clip 10k cluster bootstrap), post-QAT 4-bit Row-Scale KL is **NULL** (`16.38%` vs `16.28%`, `4/4 ns`), while **Exact DP MCKP `32.00 MiB`** beats larger uniform `W3A8` by **`-2.33 pp` (`p=0.0000`)** and holds `16.83%` 4-bench WER (constrain to ORT-native `{2,4,8}`-bit + sub-4b QAT in `v2`). `CoreQ` & `RCO` (`N≤500`) **DROPPED**.
- **Gate 3H ([Report](phase3/GATE3H_REPORT.md)):**
  - **`Forget-Sparse FWEM` (`0.378 MiB` lossless INT8 store) + `5 KiB` Verbatim Hash — `PROMOTE WITH CAVEATS` for ≤500M "20W Brain" LLMs (10/15 family-Holm, 8/15 pooled-Holm sig):** Vanilla MIT `FWEM` (`99.25%` ID4, `0.00%` Mem-Off) collapses to `72.10%` on 2× OOD8 chunks and `0.00%` on 6-token verbatim codes; our top-24/768 Forget-Sparse upgrade lifts OOD8 Gist to **`98.86%` (`+26.76 pp`, `p_holm = 0.0499`)** & OOD8 Overwrites to **`98.96%` (`+24.09 pp`)** at `0.378 MiB` per-chunk INT8 (`W4A8+INT8 = 99.12%–99.80%`), and a `5 KiB` eviction hash jumps Verbatim EM **`0.00% → 100.00%`** (`99.84%` ID4 / `99.64%` OOD8 Gist). `MaxRL` Read-Gate = weak `CONDITIONAL`.
- **Gate 3F Finale ([Report](phase3/GATE3F_REPORT.md)):**
  - **Grand Composition Champion (`3f_champion`: `2:1 SWA64-RoPE + Global-NoPE` + `DeepSeek Engram 65k×32 SparseAdam` + `R=1 Weight-Folded direct_ag`) — 18/21 Global Pooled Holm (`p_holm ≤ 0.0192`):** At **sub-FLOP `0.9988×` base MACs** (`15.34 MiB` W4+R4, `2.91×` smaller 4K KV), `3f_champion` hits **`40.899 ± 0.081` val** (`-2.328` vs iso-FLOP `43.227`, `ph = 0.00048`), **`39.586` disjoint `test.bin`** (`-2.461`, `ph = 0.0086`), and **`42.244` W4-all** (`-2.638`, `wfW4 = 42.228`, `E8 = 41.697`), **reversing standalone Engram's unseen-2g/rare-2g OOD regressions into net gains (`-0.013/-0.020`)**! Fixed zero-shortcut `Q=4/16` MQAR hits **`100.00%` ID/2× & `99.80%` 4× OOD** (`0.00%` key-deranged); High-TPP `4L` crushes iso-FLOP by **`-5.292` FP32 / `-7.426` W4-all** (`40.175` vs `45.467`); `weight-xray` shows `0%` dead SwiGLU & `0.0` multimodal patch leak/bypass; and folded `3f_champion` runs **`1.60×` MPS / `1.49×` CPU faster @4K `B=32`** (`3f_champion_large` matches `22M 12L` dense W4 `41.990` vs `41.987` at `0.57×` FLOPs & `5.81×` smaller KV; all-6L gated `3f_swa_nope_g6` cuts W4 `-0.527` to `43.702`).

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
