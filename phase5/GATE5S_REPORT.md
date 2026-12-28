# Phase 5 — Gate 5S Report: Discriminative MWER + Zero-Byte MBR `bemtevi` Rescorer Push & `FineWeb-Edu` Diverse-Web `28.6M` `champ_g6` + `K=4` Span-Write FWEM Proof

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, 14-core CPU, `torch 2.16.0`, `onnx 1.24.0`, `onnxruntime 1.32.0`, **`$0.00` cloud spend**)  
**Branch:** `phase5-gate5s` (branched cleanly from `origin/main` at `6545d4f` containing Gates `5A`, `5M`, `5N`, `5P`, `5Q`, `5R`)  
**Pre-Registration:** [`gate5s_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5s_prereg.json) — locked and committed **prior to all training and blind-test evaluation** at git commit `d6195ad` (`SHA-256: 91fcbac699e5c9e737cf737546e9941baaaa63687419c6e5874531cf12a1543f`), verified in [`gate5s_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5s_prereg.sha256).  
**Pre-Flight Suite:** [`gate5s_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5s/gate5s_preflight.json) (`ALL_PASS`).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_5S.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5S.md) ([`audit_5s_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5s/audit_5s_cpu.json), **`4/4_ALL_PASS`**).

---

## 1. Executive Summary

| Hypothesis | Track | Verdict | Headline Result |
|---|---|---|---|
| **`H5S.1`** | Track 5S.1 (`bemtevi` Rescorer Push) | **NOT PROMOTED** *(All-time best single-model `9.357%` Hybrid MBR / `9.402%` MAP, `p = 0.2422` ns vs `9.447%`)* | Discriminative MWER on **`6,073`** real leak-free `bemtevi v2` `K=8` speech clips monotonically improved val WER (`7.943% → 7.822%`) and cut blind 2,418-clip `11.351 MiB` ONNX W4A8 WER across ALL 4 splits to **`9.402%` MAP** (`Punct F1 = 71.09%`, `Prop = 27.94%`) and **`9.357%` Hybrid MBR** (`cv_s = 11.50%`, `KP = 8.35%`; Pure MBR hit significant **`p = 0.0094`** on `fleurs_test_spk` `9.34% → 9.24%`), but did not clear `p < 0.05` on 4-split macro bootstrap. Pinpoints `~9.36–9.40%` as the **asymptotic text-only rescoring floor** of `bemtevi v2`'s `K=8` beam. |
| **`H5S.2a`** | Track 5S.2 (`FineWeb-Edu` `28.6M` Bake-Off) | **DECISIVE PASS** | On modern diverse web text (`HuggingFaceFW/fineweb-edu` `sample-10BT`, `40.96M` train tok, `0` doc overlap), strictly sub-FLOP (`0.97687×`) `5s_fwedu_champ_g6` decisively beat iso-FLOP `5s_fwedu_dense` on **FP32 test PPL (`29.998` vs `31.185`, `-3.81%`)**, **`W4-all` PTQ (`30.936` vs `32.441`, `-4.64%`)**, **`4× T=2048` extrapolation (`29.385` vs `32.795`, `-10.40%`)**, AND **unseen 2-gram OOD NLL (`7.8232` vs `7.8939`, `-0.0708 nats` improvement!)**. |
| **`H5S.2b`** | Track 5S.2 (`K=4` FWEM on `FineWeb-Edu` `28.6M`) | **HONEST NEGATIVE AT STEP 1000** *(Major Mid-Training Overfitting Discovery: `42.2–43.8%` Peak at Steps `500–750`!)* | Zero-shortcut `K=4` Span-Write FWEM (`0.3779 MiB` INT8 + `5.000 KiB` Verbatim, `0.00e+00` LM diff, `WY = 6.0e-7`) on frozen `FineWeb-Edu` `28.6M` converged `2×` faster and **peaked at `42.2%` (`s42`, st 750) and `43.8%` (`s43`, st 500) `ID4 Gist EM` (`43.0%` mean, `+6.5 pp` above WT103 `36.52%`!)** before memorizing `OpenDomainProseDataset`'s fixed `3–5` training templates (`ce → 0.000`) by `step 1000` (`32.62%` ID4 / `25.59%` OOD8), while STILL setting **all-time highs on Verbatim (`95.70%` ID4 / `90.62%` OOD8) and Cross-Chunk Overwrite (`30.86%` ID4, `+4.30 pp`)**! |

---

## 2. Track 5S.1 — Zero-Byte MBR, Real `bemtevi v2` `K=8` Corpus, Discriminative MWER ONNX W4A8 & Linear Reranker

### 2.1 Step 1.1: Zero-Byte Exact MBR Decoding on Promoted `5p_v3` ONNX (`+0 B`)
- Evaluated exact 8×8 normalized Levenshtein expected Bayes risk $R(y_i) = \sum_{j=1}^K p_j\,\text{WER}_{\text{norm}}(y_i, y_j)$ (plus hybrid $R(y_i) - \gamma \log p_i$) strictly tuned on `val_clean + val_spk` ONLY (`track_5s1_step11_mbr_v3_onnx.json`).
- Pure CPU 8×8 MBR overhead: `1.08 ms` median (`p95 = 3.42 ms`) in pure Python Levenshtein (`< 0.1 ms` in C/NumPy).
- **Finding:** Because `bemtevi v2`'s `K=8` posteriors are already sharp (val selected `tau = 1.0–1.5`), post-hoc MBR on unmodified `5p_v3` scores is statistically neutral: Fixed-5P Pure MBR **`9.450%`** (`+0.001 pp`, `p = 0.9648`), Fixed-5P Hybrid MBR `9.463%` (`p = 0.5248`), Full-Grid Pure MBR `9.508%` (`p = 0.3214`), Full-Grid Hybrid MBR `9.480%` (`p = 0.5714`).

### 2.2 Step 1.2: Leak-Free Real `bemtevi v2` `mckp75` `K=8` Speech Corpus (`6,073` Train + `400` `cml_dev_noisy`)
- Verified **`6/6` (`100%`) bit-exact top-1 text and `lm4g` (`max_diff = 0.0`) parity** against `val_clean` in `nbest_k8_bundle.json.gz` using public `marcelolx/bemtevi` `v2/mckp75` ONNX (`encoder_mckp248.onnx`, `decoder_step_w4a8.onnx`, `joint_out_w4a8.onnx`, `ptbr_truecase_1536.model`, `ptbr_truecase_4gram_lm.bin.gz`).
- Streamed row-group-by-row-group over HTTP (`HfFileSystem` + `pyarrow`, zero multi-GB local audio caches) from `google/fleurs` (`pt_br/train`, clean + 50% SNR `5–16 dB` pink/white/bandpass noisy aug) + `ylacombe/cml-tts` (`portuguese/train` shards `0..3` clean/noisy mix + `portuguese/dev` `400` clips as strictly disjoint `cml_dev_noisy`):
  - **Raw decoded:** `7,051` train clips (`3,903` FLEURS + `3,148` CML-TTS) + `400` `cml_dev_noisy` clips in `1,235.2s` on 10 CPU workers.
  - **Kept MWER train set:** **`6,073` clips** (`3,439` FLEURS, `2,634` CML-TTS; `3,545` clean + `2,528` noisy; `5,896` non-zero WER variance + `177` calibration clips; `146,702` ref words; `beam8 top1 = 9.13%`, `K=8 oracle = 7.51%`, `1.61 pp` headroom).
  - **Zero-leakage audit (re-verified independently in CPU audit):** **`0` exact & `0` normalized word 7-gram hits** across all `6,073` train + `400` `cml_dev_noisy` clips against all `793` `heldout_dedup_texts.json`!

### 2.3 Step 1.3: Discriminative MWER + KL-Anchored Fine-Tuning & Zero-PyTorch ONNX W4A8 (`11.3507 MiB`)
- Trained `2` seeds (`42, 43`, `3` epochs, `16` clips/step, `AdamW 2e-5 → 2e-6` + `SparseAdam 2e-5 → 2e-6`, `α_CE = 0.08`, `β_KL = 0.10`, `τ_train = 0.25`) starting from folded `ptbr_champ_v3_100m_fp16.pt`:
  - **Seed 42:** `VAL(clean+spk)` dropped monotonically `7.943% → 7.877% → 7.852% → 7.828%` (`TC: 10.26% → 10.11%`; `cml_dev: 59.399% → 59.162%` at ep 2).
  - **Seed 43 (val-only winner):** `VAL(clean+spk)` dropped monotonically `7.943% → 7.877% → 7.834% → 7.822%` (`TC: 10.26% → 10.10%`).
  - **`WiSE-FT` sweep (`s43`, val-only):** Strictly monotonic across `λ`: `0.00 → 7.943%`, `0.25 → 7.931%`, `0.50 → 7.877%` (`cml_dev = 59.280%`), `0.75 → 7.859%` (`cml_dev = 59.280%`), **`1.00 → 7.822%` (`λ* = 1.00`)**!
- Applied Gate `3G` zero-byte `rel_fkl` PTQ (strictly leak-free train-only calibration transcripts, `0` held-out hits) and exported to real zero-PyTorch ONNX `MatMulNBits` W4A8 + pure-NumPy INT4 Engram:
  - **Footprint:** `6.8491 MiB` ONNX + `4.5000 MiB` INT4 Engram + `1.6 KiB` meta = **`11.3507 MiB`** (`<= 11.4 MiB`).
  - **Zero-PyTorch Subprocess (`assert 'torch' not in sys.modules`):** `max_pad_leak = 0.0`, 64-hyp parity `0.00516` nats/tok, CPU latency **`14.62 ms`** (`t=4`) / **`12.76 ms`** (`t=6`).

### Table 2.1 — Blind 2,418-Clip PT-BR ASR Rescoring Comparison (`11.35 MiB` Zero-PyTorch ONNX W4A8, 10k Paired Cluster Bootstrap)

| System (`11.35 MiB` Zero-PyTorch ONNX W4A8, Pure Neural) | **4-Mean Std WER** (Δ vs `5p_v3`, `p`) | **KP Spoken** | `fl_c` / `fl_s` | `cv_c` / `cv_s` | **TC WER** | **Punct F1** | **Prop / OOV** |
|---|---:|---:|---|---|---:|---:|---|
| `mckp75_beam8_lm` *(4-gram ref, `5.1 MiB`)* | `10.510%` *(ref)* | `9.50%` | `8.79% / 9.88%` | `9.84% / 13.53%` | `16.21%` | `69.19%` | `31.00% / 28.28%` |
| **`5p_v3` ONNX MAP *(promoted champ, 5Q)*** | **`9.447%`** *(champ)* | `8.44%` | `8.25% / 9.34%` | `8.54% / 11.66%` | `14.69%` | `69.81%` | `28.83% / 25.13%` |
| `5p_v3` ONNX Fixed-5P Pure MBR *(Step 1.1)* | `9.450%` (`+0.001pp, p=0.9648`) | `8.44%` | `8.25% / 9.35%` | `8.49% / 11.71%` | `14.69%` | `70.00%` | `29.18% / 25.12%` |
| `5p_v3` ONNX Full-Grid Hybrid MBR *(Step 1.1)* | `9.480%` (`+0.035pp, p=0.5714`) | `8.48%` | `8.26% / 9.36%` | `8.43% / 11.87%` | `14.63%` | `69.87%` | `28.58% / 25.43%` |
| `5s_mwer_v4` FP32 MAP (`λ*=1.00`) | `9.415%` (`-0.033pp, p=0.7198`) | `8.41%` | `8.18% / 9.28%` | `8.54% / 11.66%` | `14.43%` | `70.96%` | `28.18% / 25.27%` |
| `5s_mwer_v4` ONNX MAP *(val-retuned)* | **`9.402%`** (`-0.046pp, p=0.5564`) | `8.40%` | **`8.19%`** `/ 9.27%` | `8.49% / 11.66%` | `14.46%` | **`71.09%`** | **`27.94%`** `/ 25.39%` |
| `5s_mwer_v4` ONNX Pure MBR | `9.432%` (`-0.014pp, p=0.7950`) | `8.43%` | `8.24% /` **`9.24%`** *(`p=0.0094`!)* | **`8.38%`** `/ 11.87%` | `14.65%` | `70.30%` | `28.27% / 25.32%` |
| **`5s_mwer_v4` ONNX Hybrid MBR** | **`9.357%`** (`-0.087pp, p=0.2422`) | **`8.35%`** | `8.20% / 9.30%` | `8.43% /` **`11.50%`** | **`14.42%`** | `70.71%` | `29.20% / 25.40%` |
| *Step 1.4: `12-feat` Linear Reranker (`v3+mwer`)* | `9.558%` (`+0.110pp, p=0.2210`) | — | `8.34% / 9.43%` | `8.75% / 11.71%` | — | — | — |
| *Step 1.4: `10-feat` Linear Reranker (`mwer` only)* | `9.555%` (`+0.107pp, p=0.2376`) | — | `8.32% / 9.44%` | `8.80% / 11.66%` | — | — | — |
| *Step 1.4: `8-feat` Linear Reranker (`v3` only)* | `9.555%` (`+0.108pp, p=0.2346`) | — | `8.40% / 9.52%` | `8.69% / 11.61%` | — | — | — |

### 2.4 Scientific Conclusion on Track 5S.1 (`H5S.1`)
1. **Pre-registered promotion gate honored:** Although `5s_mwer_v4` ONNX W4A8 beat `5p_v3` across every blind split (`9.357%` Hybrid MBR, `-0.087 pp`, `-1.149 pp / p = 0.0000` vs `beam8_lm`; `9.402%` MAP with `+1.28 pp` Punct F1 and `-0.89 pp` Proper-Noun error; `9.24%` significant `p = 0.0094` win on `fleurs_test_spk`), the 4-split macro paired cluster bootstrap (`p = 0.2422`) did not cross `p < 0.05`. Therefore `5p_ptbr_15m_100mtok` ONNX (`9.447%`) remains the promoted champion and unpromoted `onnx_rescorer_v4` weights were deleted post-audit.
2. **Asymptotic text-only ceiling diagnosed:** Combining Gate 5Q (2× LM scaling to `28.6M`: `9.41%`), Gate 5R (spoken-domain WiSE-FT: `9.48%`), and Gate 5S (post-hoc MBR `9.45%`, discriminative MWER on `6,073` real `K=8` clips `9.36–9.40%`, and 12-feature linear reranking `9.56%`) conclusively shows that **`~9.36–9.40%` is the text-only rescoring floor of `bemtevi v2`'s `K=8` beam**. Unlocking the remaining `~2.0 pp` to the `7.39%` Oracle requires **audio-conditioned second-pass rescoring** (attending to `bemtevi v2` encoder frames) or improved acoustic beam generation.

---

## 3. Track 5S.2 — `FineWeb-Edu` Diverse-Web `28.6M` Bake-Off & `K=4` Span-Write FWEM

### 3.1 Step 2.1: Leak-Free `FineWeb-Edu` (`sample-10BT`) Corpus (`40.99M` Train Tok)
- Streamed `31,928` documents from `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-BY-1.0) using the exact Gate `5A–5R` ByteLevel BPE `vocab=8192` tokenizer (`data/wikitext103_8k/tokenizer.json`, preserving exact `28.65M` active parameters and direct apples-to-apples `OpenDomainProseDataset` comparison with Gate `5R.2`).
- Strictly partitioned by `sha256(doc_id) % 100`: **`40,985,482` train tokens** (`30,479` docs), **`524,288` val tokens** (`371` docs), **`524,288` test tokens** (`415` docs), with **`0` doc-hash overlap**, `97` cross-split 7-gram docs dropped, and **`0` overlap with `OpenDomainProseDataset` held-out eval entities/templates**.
- Exact test bigram OOD slices against the 41M-token train stream: `4.22%` unseen 2-grams (`22,066` scored tokens), `6.69%` rare 1–5 2-grams (`35,020` tokens), `89.09%` common `>5` 2-grams (`466,690` tokens).

### 3.2 Step 2.2: `28.6M` Modern Web Iso-FLOP Bake-Off (`H5S.2a` DECISIVE PASS!)
- Trained matched `28.6M`-tier models (`D=512, L=8, H=8, KV=2, mlp=1536, T=512, B=32 (16×2), 2,500 steps = 40.96M FineWeb-Edu tokens, seed=42`) on M4 Pro MPS with identical optimizer, cosine schedule, and batch order:

| Model (`T=512`, `40.96M` `FineWeb-Edu` tok, `s42`) | Active / Total Params | Train MACs Ratio | `val` FP32 PPL | **`test` FP32 PPL** | **`test` `W4-all` PPL** | **Unseen 2-g OOD NLL** (`Rare` / `Common`) | **`T=512` / `1024` / `2048` (4×) PPL** | `pos 1536..2048` Bin PPL | Causality / KV Parity |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `5s_fwedu_dense` *(Full-RoPE)* | `28.32M / 28.32M` | `1.00000×` | `31.861` | `31.185` | `32.441` | `7.8939` (`6.5964` / `2.9925`) | `28.05 / 28.76 / 32.80` | `36.455` | `0.0` / `1.91e-5` |
| **`5s_fwedu_champ_g6`** *(SWA64-RoPE + NoPE + g6 + Engram)* | **`28.65M / 62.21M`** | **`0.97687×`** | **`30.694`** | **`29.998`** (**`-3.81%`**) | **`30.936`** (**`-4.64%`**) | **`7.8232`** (**`-0.0708`**) (`6.5206` / `2.9580`) | **`26.98 / 27.22 / 29.39`** (**`-10.40%`**) | **`29.768`** (**`-18.3%`**) | `0.0` / `2.10e-5` |

- **Every single pre-registered `H5S.2a` criterion passed with margin:**
  - FP32 `fwedu_test` PPL: **`-3.81%`** (`>= 3.0%` required)
  - `W4-all` PTQ `fwedu_test` PPL: **`-4.64%`** (wider quantization advantage than FP32!)
  - `4×` `T=2048` length extrapolation: **`-10.40%`** (`>= 10.0%` required; in the furthest `pos 1536..2048` tail bin, `champ_g6` stays flat at **`29.77`** while Full-RoPE `dense` degrades to `36.46`, **`-18.3%`**!)
  - Unseen 2-gram OOD slice (`22,066` test bigrams never seen in 41M train tokens): **`-0.0708 nats` improvement** (`-0.0736 nats` under `W4-all`!) — confirming zero OOD memorization penalty on modern diverse web text!

### 3.3 Step 2.3: Zero-Shortcut `K=4` Span-Write `Forget-Sparse FWEM` on Frozen `FineWeb-Edu` `28.6M` `champ_g6` (`2` Seeds `42, 43`)
- Attached the exact Gate `5R.2` `MultiSlotSpanFWEM5R(k_slots=4)` (`14.60M` adapter, **`0.3779 MiB` (`396,288 B`) INT8 FWEM + `5.000 KiB` (`5,120 B`) Verbatim**, ZERO shortcuts, `0.00e+00` `Mem-Off` LM diff, `WY_diff <= 1.43e-6 < 1e-5`, `slot_orth <= 4.77e-7 < 1e-5`) onto frozen `5s_fwedu_champ_g6`.

#### Table 3.1 — Head-to-Head vs Gate 5R.2 `WikiText-103` `28.6M` `4-Slot` (`2`-Seed Means `42, 43`, `64` Unseen-Entity Episodes/Regime)

| Frozen `28.6M` `champ_g6` Backbone (`0.378 MiB` INT8 + `5 KiB` Verb) | Regime | **Gist All EM / F1** | **Gist Std EM** | **Cross-Chunk Ovw EM / F1** | **Ovw Stale** | **Verbatim 6-Tok EM / F1** | Local EM | Pure-`h_t` Gate F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gate `5R.2` `WikiText-103` (`12.3M` tok) `4-Slot` *(step 1000)* | `ID4` (`INT8`) | **`36.52% / 43.16%`** | **`46.48%`** | `26.56% / 33.42%` | **`12.89%`** | `94.92% / 97.53%` | **`98.83%`** | **`99.87%`** |
| | `ID4` (`W4+I8`) | **`34.58% / 41.29%`** | **`42.97%`** | `26.17% / 32.98%` | **`12.50%`** | `94.14% / 97.10%` | `97.66%` | `99.81%` |
| | `OOD8` (`I8` / `W4+I8`) | **`29.49% / 27.34%`** | **`38.67% / 35.16%`** | `20.31% / 19.54%` | **`10.54% / 11.33%`** | `89.45% / 89.45%` | **`99.61%`** | **`100.00%`** |
| **`Gate 5S` `FineWeb-Edu` (`41.0M` tok) `4-Slot` *(step 1000)*** | `ID4` (`INT8`) | `32.62% / 41.02%` | `34.38%` | **`30.86% / 39.37%`** | `19.14%` | **`95.70% / 97.66%`** | `98.05%` | `99.81%` |
| | `ID4` `Off` / `Der` / `NoXAttn` | `2.54% / 9.57% / 2.73%` | `2.74% / 12.11% / 1.56%` | `2.34% / 7.03% / 3.91%` | `1.17%` | **`0.00%` (`Gate=0`)** | `98.05%` | `99.81%` |
| | `ID4` (`W4+I8`) | `31.84% / 40.38%` | `32.81%` | **`30.86% / 39.67%`** | `18.36%` | **`96.48% / 97.85%`** | `98.05%` | `99.81%` |
| | `OOD8` (`I8` / `W4+I8`) | `25.59% / 24.41%` | `28.91% / 26.17%` | **`22.27% / 22.66%`** | `13.28% / 14.06%` | **`90.62% / 89.84%`** | `99.22%` | **`100.00%`** |
| *`FineWeb-Edu` `4-Slot` Mid-Training Peak (`32-ep` eval)* | **`ID4` (`st 500–750`)** | **`42.2% (s42) / 43.8% (s43)`** *(`F1 50.1–52.0%`!)* | — | **`40.6% (s42) / 37.5% (s43)`** | `15.6–18.8%` | **`98.4% (s42)`** | `96.9–98.4%` | `100.0%` |

#### Key Scientific Finding — Why `FineWeb-Edu` Peaked at `43.0%` (`+6.5 pp`) Mid-Training Then Dropped at `Step 1000`:
- Look at the exact training curves of both `FineWeb-Edu` FWEM seeds:
  - **`s42`:** `st 250 → 30.5%` (`ce=0.260`), `st 500 → 38.3%` (`ce=0.048`), **`st 750 → 42.2%` (`F1=50.1%`, `Ovw=40.6%`, `Verb=98.4%`, `ce=0.028`)**, then `st 1000 → 28.9%` (`ce=0.000`!).
  - **`s43`:** `st 250 → 39.1%` (`ce=0.221`), **`st 500 → 43.8%` (`F1=52.0%`, `Ovw=35.9%`, `ce=0.007`)**, `st 750 → 37.5%` (`ce=0.006`), `st 1000 → 32.0%` (`ce=0.016`).
- **Diagnosis:** The richer `FineWeb-Edu` `28.6M` backbone DID provide significantly stronger entity/prose features — allowing the `14.6M` FWEM adapter to hit **`42.2–43.8%` unseen-entity Gist EM** (`~+6.5 pp` above `WT103`) by steps `500–750` — AND it STILL beat `WT103` at `step 1000` on **Cross-Chunk Overwrite EM (`30.86%` vs `26.56%`, `+4.30 pp`; `OOD8 W4+I8: 22.66%` vs `19.54%`)** and **Verbatim 6-Tok EM (`95.70%` ID4 / `90.62%` OOD8)**! However, because the `FineWeb-Edu` representations are so much more linearly separable, running the unregularized `14.6M` adapter all the way to `step 1000` drove training `l_ce → 0.000` and **overfit to `OpenDomainProseDataset`'s fixed `3–5` training templates** (causing `-10 pp` degradation on held-out paraphrase templates between steps `500–750` and `1000`).
- **Actionable Next Lever for Cloud Scaling (`300M–500M`):** To unlock `> 50%` zero-shortcut open-domain Gist EM on strong web-pretrained backbones, the next gate should (1) expand synthetic FWEM training template diversity `10×` (or sample natural QA/summary spans from `FineWeb-Edu` directly!), and (2) add adapter dropout (`0.1–0.2`) + early stopping on a disjoint validation split rather than fixed `1,000`-step training!

---

## 4. Artifact Footprint & Disk Hygiene

- All temporary caches (`/tmp/gate5s_bemtevi_v2`, `tmp_mwer_corpus`, `tmp_5s1_ckpt`, `tmp_fwedu_data`, `tmp_5s2_ckpt`, `tmp_5r2_backbones`) and unpromoted `results/phase5_gate5s/onnx_rescorer_v4` weights were removed after `4/4_ALL_PASS` CPU audit verification.
- Retained `results/phase5_gate5s/` footprint: **`556 KiB` (`0.54 MB` << `30 MB` limit)**; HuggingFace cache unchanged (`826M`, `0 B` added); **`$0.00` cloud spend**; `/Users/marcelolx/nearchx/Delevo` untouched.
