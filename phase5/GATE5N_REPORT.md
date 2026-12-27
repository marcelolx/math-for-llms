# Phase 5 — Gate 5N Report: Blind 2,418-Clip `bemtevi v2.0.1` Neural Rescoring, Long-Context `T=1024 → 8192` `champ_g6` Extrapolation & Zero-Shortcut Passkey/NIAH, and Fused `Engram` Decode Kernel

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `torch 2.16.0`, `$0.00` cloud spend)  
**Branch:** `phase5-gate5n` (branched cleanly from `origin/phase5-gate5m`, zero overlap with Windows `phase5-gate5a`)  
**Pre-Registration:** [`gate5n_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5n_prereg.json) — locked and committed **prior to MPS training & blind rescoring** at git commit `0b861a1` (`SHA-256: 5bff0e26954bcae84a255392eccc32eafdc085dae363b5cef8e8b17bcfc26706`), verified in [`gate5n_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5n_prereg.sha256).  
**Pre-Flight Suite:** [`gate5n_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5n/gate5n_preflight.json).  
**Independent CPU-Only Audit:** [`REVIEW_5N.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5N.md) ([`audit_5n_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5n/audit_5n_cpu.json), **7/7 checks PASS**).

---

## 1. Executive Summary — All 5 Pre-Registered Gate 5N Hypotheses Pass

1. **`H5N.1` PASS — Already-Trained `8.90 MiB` `5m_ptbr_champ_g6` Delivers Highly Significant Blind ASR WER Reductions (Zero Encoder Retraining!):**
   - Strictly tuning `(w_neural, w_4gram, w_ilm, len_bonus)` on `val_clean + val_spk` ONLY and evaluating the single locked weight tuple on all **2,418 blind clips** (`nbest_k8_bundle.json.gz`, 10,000-resample paired cluster bootstraps):
   - **Real quantized `W4-all` (`8.90 MiB` total W4+RAM4!):** cuts blind 4-split mean Std WER from `10.51%` (`mckp75_beam8_lm`) / `10.63%` (`mckp75_beam4_lm`) to **`10.01%`** (**`-0.50 pp` vs `beam8`, `p = 0.0000`, 95% CI `[-0.76, -0.25]`**; **`-0.62 pp` vs `beam4`**), Keep-Parens Spoken WER to **`9.00%`** (`-0.50 pp, p = 0.0000`, **`6.37%`** on FLEURS Clean!), **`cv_test_clean` to `9.16%`** (`-0.68 pp` vs `beam8`, `p = 0.0090`; `-0.99 pp` vs `beam4`), **Proper-Noun error rate by `-2.56 pp`** (`28.43%` vs `31.00%`, `p = 0.0000`), and **OOV/Uncommon word error rate by `-1.68 pp`** (`26.60%` vs `28.28%`, `p = 0.0002`) — with **zero accuracy loss vs FP32 (`10.03%`)** at **`19.87 ms` median CPU latency per 8-hyp utterance**!
2. **`H5N.2` PASS — Multi-Domain Leak-Free `5n_ptbr_champ_v2` (`11.15 MiB` W4+RAM4) Breaks the Sub-10% Blind 4-Split Barrier & Sub-9% CV17 Clean (`9.86%` FP32 / `9.88%` Real `W4-all` Pure Neural!):**
   - Streamed **`44.00M` clean PT-BR tokens** (`50%` Wikipedia CC-BY-SA-4.0 + `40%` FineWeb-2 `por_Latn` ODC-BY-1.0 + `10%` Europarl PT CC0, `0` exact & `0` 7-gram held-out hits across all `855,595` train + `2,000` val sentences), upgraded Engram `2×` (`262,144×32` rows → `11.15 MiB` W4+RAM4, `On − Off = -28.21` PPL!), and trained for `42.60M` tokens (`1.63×` Gate 5M).
   - Beats `5m_ptbr_champ_g6` in **BOTH FP32 (`9.93%` hybrid, `p = 0.0000` — individually significant `p < 0.04` on ALL 4 blind splits!)** AND **real `W4-all` (`9.98%` hybrid, `p = 0.0000`)** at **`18.60 ms` CPU median / 8-hyp utterance**!
   - **Standout Pure-Neural Discovery (`w_4gram = 0.0`, ZERO 4-gram LM required!):** Dropping the 4-gram LM completely (`w_4gram = 0.0`, tuned strictly on val) pushes `5n_ptbr_champ_v2` even further to **`9.86%` FP32** (`-0.65 pp` vs `beam8`, `p = 0.0000`, `-0.77 pp` vs `beam4`) and **`9.88%` real `W4-all` (`11.15 MiB` TOTAL!)** (`-0.63 pp` vs `beam8`, `p = 0.0000`, **`-0.75 pp` vs `beam4`**), pushing **`cv_test_clean` to `8.90%`** (**`-0.94 pp` vs `beam8`, `p = 0.0036`; `-1.25 pp` vs `beam4` `10.15%`!**), **`fleurs_test_clean` to `8.41%` Std / `6.38%` Spoken**, and boosting Punctuation F1 to `70.12%` (`+0.93 pp`).
   - **Promoted Compact Export:** Saved at `results/phase5_gate5n/ptbr_champ_v2_fp16.pt` (**`34.156 MiB <= 45 MiB`**, gitignored, `SHA-256: da7cc99844f6963763082d36042f247c13cbfc7c0a889463c77c3ac0a0ec4cf4`, exact `0.000` CPU reload PPL drift `11.887`).
3. **`H5N.3` PASS — Long-Context `T=1024 → 8192` (`28.6M`, 2 Seeds, `0.947×` Sub-FLOP): Advantage Nearly Doubles at `1K` and Holds Smoothly to `8×` While Full-RoPE Explodes!**
   - At `T=1024`, `5n_lc_champ_g6` (`28.65M` active, `2:1 SWA(W=128)-RoPE + Global-NoPE + g6 + direct_ag + Engram 131k×32`, `0.94749×` sub-FLOP MACs, `2.53×/2.60×` smaller 4K/8K KV) cuts **`-4.533` FP32 val PPL (`34.373` vs `38.906`, `-11.65%`)**, **`-4.329` test PPL (`33.016` vs `37.345`)**, and **`-4.837` `W4-all` val PPL (`35.190` vs `40.027`; `wfW4 = 35.183`)** — nearly **2× wider** than Gate 5M's `-6.47%` gap at `T=256`!
   - **Extrapolating `1× → 2× → 4× → 8×` (`T=1024 → 8192`):** Full-RoPE `5n_lc_dense` explodes from `38.83 → 60.24` val PPL (`4K–8K` tail **`85.69`** val / **`87.23`** test), while **`5n_lc_champ_g6` stays strictly BETTER at `8×` than at `1×`**: `34.30 → 33.00 → 32.54 → 33.08` val PPL (`4K–8K` tail **`33.17`**, **`-52.52` PPL below dense!**) and `33.10 → 31.80 → 31.29 → 31.38` test PPL (`4K–8K` tail **`32.08`**, **`-55.15` PPL below dense!**).
4. **`H5N.4` PASS — Zero-Shortcut Passkey / NIAH & Natural Span-Copy Extrapolation (`T=1024 / 2048 / 4096`):**
   - Strictly outside the SWA window (`distance > 128`, with exact key-deranged control proving zero shortcut), `5n_lc_champ_g6` achieves **`1.81×`** stronger Passkey retrieval gain at `1K` (`+2.320` vs `+1.282` nats), **`3.86×`** stronger at `2K` (`+2.275` vs `+0.590` nats, `10.5%` vs `1.9%` top-1), and **`7.71×`** stronger at `4K` (`+1.403` vs `+0.182` nats, `1.9%` vs `0.0%` top-1 — Dense completely collapses!) — plus **`7.16×`** stronger Natural Span-Copy induction gain at `4K` (`+0.315` vs `+0.044` nats, `43.7%` vs `30.6%` top-1)!
5. **`H5N.5` PASS — Vectorized/Fused `Engram` Decode Kernel Eliminates ~90% of MPS `B=1` Dispatch Tax with Exact `< 1e-5` Parity:**
   - Cross-layer unified packed table bank (`on_device_fp32`, `hostram_int8_packed`, and true bit-packed **`hostram_int4_packed`**) + single vectorized hash/gather + fused `w_kv` + zero-cat `Conv1d` + optional block `qkvg`/`w_gu` fusion achieves **`0.00e+00` bit-identical CPU parity** (`4.77e-6` MPS parity) across all 6 modes on trained `28.6M` `5n_lc_champ_g6`.
   - Cuts MPS `B=1` @8K decode from `2.18 ms` (eager) → `1.81 ms` (`fused_engram`, `1.20×`) → **`1.66 ms` (`fused_full`, `1.31–1.36×` faster than eager, within `0.06 ms` / `4%` of dense `1.60 ms`!)**; beats dense on **CPU `B=1`** at `1K/4K/8K` (`1.02×` / `1.17×` / **`1.20×`** faster, with bit-packed `HostRAM-INT4` hitting **`2.34 ms` @4K / `2.62 ms` @8K**); and reaches **`1.77×` MPS (`4,255 tok/s`) / `1.82×` CPU** speedup over dense at `B=16` @8K!

---

## 2. Track 5N.1 — Blind 2,418-Clip `bemtevi v2.0.1` N-Best Neural Rescoring

### 2.1 Anti-Peeking Protocol & Leak-Free Multi-Domain Corpus (`5n_ptbr_champ_v2`)

- **Locked N-Best Bundle:** `nbest_k8_bundle.json.gz` (`SHA-256: 54e1ab54...`, `val_clean` 385, `val_spk` 385, `fleurs_test_clean` 909, `fleurs_test_spk` 909, `cv_test_clean` 300, `cv_test_spk` 300; `2,418` blind clips).
- **Strict Val-Only Weight Tuning:** For every model & precision mode, the pre-registered 3,234-point grid over `(w_neural, w_4gram, w_ilm, len_bonus)` was searched strictly on `val_clean + val_spk` ONLY (`min 0.5*(val_clean_norm + val_spk_norm)`, tie-break `tc_wer`) and locked before touching any blind test split. Verified bit-identical during independent CPU audit ([`audit_5n_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5n/audit_5n_cpu.json)).
- **`5n_ptbr_champ_v2` Training & Anti-Leakage:** Streamed **`44.00M` clean tokens** (`50%` `wikimedia/wikipedia 20231101.pt` CC-BY-SA-4.0 `22.00M`, `40%` `HuggingFaceFW/fineweb-2 por_Latn` ODC-BY-1.0 `17.60M`, `10%` `Helsinki-NLP/europarl en-pt` CC0 `4.40M`), dropped `18` documents overlapping `heldout_dedup_texts.json` (`793` texts / `8,669` 7-grams), and verified **`0` exact & `0` 7-gram hits post-tokenization** across all `855,595` train + `2,000` multi-domain val sentences. Trained `5,200` steps (`42.60M` tokens, `bs=32, ga=1, T=256`, `1,958s` on M4 Pro MPS): `val_ppl = 11.887` (`W4-all = 12.132`, `wfW4 = 12.128`, `E8-4bit = 12.057`, `Engram On − Off = -28.213` PPL, `proper_noun_nll On − Off = -1.467` nats).

### Table 2.1 — Blind 2,418-Clip 4-Split Macro Summary (10,000-Resample Paired Cluster Bootstraps vs `mckp75_beam8_lm`)

| System (Locked Val-Tuned Weights) | Rescorer W4+R4 | CPU `8-hyp` Median | **4-Mean Std WER** (Δ vs B8, `p` / Δ vs B4) | **4-Mean KP Spoken** (Δ vs B8, `p`) | **4-Mean TC WER** | Punct F1 / Case | **Proper-Noun Err** (Δ vs B8) | **OOV-10k Err** (Δ vs B8) |
|---|---:|---:|---|---|---|---|---|---|
| `mckp75_beam4_lm` (v2.0.1 prod, 4-gram) | `5.1 MiB` | — | `10.63%` *(ref)* | — | — | — | — | — |
| `mckp75_beam8_lm` (top-1 of K=8, 4-gram) | `5.1 MiB` | — | `10.51%` *(ref)* | `9.50%` | `15.58%` | `69.19% / 98.10%` | `31.00%` | `28.28%` |
| `5m_ptbr_champ_g6` FP32 (Hybrid=Pure, `w4g=0`) | `8.90 MiB` | `19.87 ms` | `10.03%` (`-0.48pp, p=0.0004` / `-0.60pp`) | `9.02%` (`-0.48pp, p=0.0004`) | `15.05%` | `70.00% / 98.11%` | `29.54%` (`-1.46pp`) | `27.18%` (`-1.09pp, p=0.020`) |
| **`5m_ptbr_champ_g6` Real `W4-all` (Hybrid)** | **`8.90 MiB`** | `19.87 ms` | **`10.01%`** (`-0.50pp, p=0.0000` / `-0.62pp`) | **`9.00%`** (`-0.50pp, p=0.0000`) | `15.24%` | `69.28% / 98.03%` | **`28.43%`** (`-2.56pp, p=0.0000`) | **`26.60%`** (`-1.68pp, p=0.0002`) |
| `5m_ptbr_champ_g6` Real `W4-all` (Pure `w4g=0`) | `8.90 MiB` | `19.87 ms` | `10.06%` (`-0.45pp, p=0.0002` / `-0.57pp`) | `9.05%` (`-0.45pp, p=0.0004`) | `15.09%` | `69.80% / 98.10%` | `28.93%` (`-2.06pp, p=0.008`) | `27.07%` (`-1.21pp, p=0.002`) |
| **`5n_ptbr_champ_v2` FP32 (Hybrid)** | `11.15 MiB` | `18.60 ms` | **`9.93%`** (`-0.58pp, p=0.0000` / `-0.70pp`) | **`8.92%`** (`-0.58pp, p=0.0000`) | `14.99%` | `69.72% / 98.12%` | `29.64%` (`-1.35pp`) | `26.73%` (`-1.55pp, p=0.006`) |
| **`5n_ptbr_champ_v2` Real `W4-all` (Hybrid)** | **`11.15 MiB`** | `18.60 ms` | **`9.98%`** (`-0.53pp, p=0.0000` / `-0.65pp`) | **`8.97%`** (`-0.53pp, p=0.0000`) | `15.00%` | `69.69% / 98.18%` | `29.81%` (`-1.19pp`) | `26.84%` (`-1.43pp, p=0.012`) |
| **`5n_ptbr_champ_v2` FP32 (Pure Neural `w4g=0`)** | `11.15 MiB` | `18.60 ms` | **`9.86%`** (`-0.65pp, p=0.0000` / **`-0.77pp`**) | **`8.85%`** (`-0.65pp, p=0.0000`) | **`14.77%`** | `70.08% / 98.17%` | `30.02%` (`-0.98pp`) | `26.95%` (`-1.33pp, p=0.016`) |
| **`5n_ptbr_champ_v2` Real `W4-all` (Pure `w4g=0`)** | **`11.15 MiB`** | **`18.60 ms`** | **`9.88%`** (`-0.63pp, p=0.0000` / **`-0.75pp`**) | **`8.87%`** (`-0.63pp, p=0.0000`) | **`14.89%`** | **`70.12% / 98.17%`** | `30.06%` (`-0.94pp`) | `26.83%` (`-1.44pp, p=0.014`) |
| *Ceiling: `K=8` Oracle* | — | — | *`7.39%` (`-3.12pp` headroom)* | *`6.39%`* | *`12.94%`* | — | — | — |

### Table 2.2 — Per-Split Blind 2,418-Clip Breakdown (Std WER / CER / KP Spoken WER / TC WER / Punct F1)

| Blind Split (`N` clips) | `beam4_lm` Std | `beam8_lm` Std (KP / TC / PF1) | `5m_g6` Real `W4-all` Hybrid | `5n_v2` Real `W4-all` Hybrid | **`5n_v2` Real `W4-all` Pure Neural (`w4g=0`)** | **`5n_v2` FP32 Pure Neural (`w4g=0`)** |
|---|---:|---|---|---|---|---|
| `fleurs_test_clean` (909) | `8.83%` | `8.79%` (`6.76 / 11.46 / 76.14`) | **`8.40%`** (`p=0.0000`, KP **`6.37%`**, CER `4.48`) | `8.42%` (`p=0.0000`, KP `6.39%`, TC `11.08`) | **`8.41%`** (`p=0.0000`, KP **`6.38%`**, TC `11.08`, PF1 `76.46`) | **`8.39%`** (`p=0.0000`, KP **`6.36%`**, TC **`11.02`**) |
| `fleurs_test_spk` (909) | `9.95%` | `9.88%` (`7.87 / 12.57 / 75.01`) | `9.56%` (`p=0.0000`, KP `7.55%`, CER `4.95`) | `9.53%` (`p=0.0040`, KP `7.52%`, TC `12.06`) | **`9.46%`** (`p=0.0000`, KP **`7.45%`**, TC `11.98`, PF1 `75.51`) | **`9.45%`** (`p=0.0000`, KP **`7.43%`**, TC **`11.94`**) |
| `cv_test_clean` (300) | `10.15%` | `9.84%` (`9.84 / 17.25 / 66.34`) | `9.16%` (`p=0.0090`, `-0.99pp` vs B4, Prop `22.5%`) | `9.06%` (`p=0.0212`, `-1.09pp` vs B4, Case `98.69`) | **`8.90%`** (`p=0.0036`, **`-1.25pp` vs B4**, TC `16.25`, PF1 `67.44`) | **`8.95%`** (`p=0.0148`, `-1.20pp` vs B4, TC **`16.09`**) |
| `cv_test_spk` (300) | `13.59%` | `13.53%` (`13.53 / 21.03 / 59.26`) | `12.91%` (`p=0.1446`, `-0.68pp` vs B4) | `12.91%` (`p=0.1172`, `-0.68pp` vs B4) | **`12.75%`** (`p=0.0904`, **`-0.84pp` vs B4**, TC `20.24`, PF1 **`61.08`**) | **`12.65%`** (`p=0.0154`, **`-0.94pp` vs B4**, TC **`20.03`**) |

**Key Rescoring Insights:**
1. **Zero W4 Quantization Penalty on Blind ASR:** Real `W4-all` (`8.90 MiB` `5m` and `11.15 MiB` `5n_v2`) matches FP32 within `0.02–0.05 pp` on blind 4-split WER (`9.88%` vs `9.86%` pure-neural; `10.01%` vs `10.03%` on `5m`)!
2. **Pure Neural (`w_4gram = 0.0`) Outperforms Hybrid on `5n_ptbr_champ_v2`:** Once trained on `42.6M` multi-domain tokens (`50%` Wiki + `40%` FineWeb-2 + `10%` Europarl), `5n_ptbr_champ_v2` renders the `5.1 MiB` 4-gram KenLM redundant (`9.88%` W4-all pure-neural vs `9.98%` hybrid — saving `5.1 MiB` and keeping total `bemtevi v2.0.1 MCKP75 + 5n_v2 W4-all` at **`54.5 MiB`** with **`6.38%` spoken FLEURS** and **`8.90%` CV17 Clean**!).
3. **Domain Specialization Trade-off (Transparent Finding):** Wikipedia-only `5m_ptbr_champ_g6` (`8.90 MiB`) delivered a stronger Proper-Noun error drop (`-2.56 pp`, `p = 0.0000`, `28.43%` vs `31.00%`) than multi-domain `5n_ptbr_champ_v2` (`-0.94` to `-1.35 pp`), whereas adding FineWeb-2 + Europarl gave `5n_ptbr_champ_v2` a larger overall Std/Spoken/TC/Punctuation/CV17 gain (`9.86%/9.88%` vs `10.01%/10.03%`). Future `v3` rescorers can upsample entity-rich Wikipedia sentences or use a `70%` Wiki + `30%` conversational mix to capture both simultaneously!

---

## 3. Track 5N.2a — Long-Context `T=1024 → 8192` (`28.6M`, 2 Seeds, `0.947×` Sub-FLOP) & Zero-Shortcut Passkey / NIAH

Trained `5n_lc_dense` (`28.32M`, Full-RoPE) vs `5n_lc_champ_g6` (`28.65M` active / `62.20M` total, `2:1 SWA(W=128)-RoPE + Global-NoPE(2,5,7) + all-layer g6 + direct_ag + Engram 131k×32`, `0.94749×` total / `0.93971×` no-head MACs, `6.32 MiB` vs `16.0 MiB` 4K KV = `2.53×↓`, `12.32 MiB` vs `32.0 MiB` 8K KV = `2.60×↓`) directly at `seq_len=1024` (`1,500` steps × `bs=4 × ga=2 = 12.29M` tokens, 2 seeds `42, 43`).

### Table 3.1 — `T=1024` In-Distribution & `T=1024 → 8192` (`8×`) Contiguous Extrapolation (2-Seed Means)

| Arm (`28.6M`, `s42, s43`) | Train MACs | 4K / 8K KV | `T=1K` val FP32 (`W4-all` / `wfW4`) | `T=1K` test FP32 (`W4-all`) | **`val` Extrap `1K → 2K → 4K → 8K`** | **`test` Extrap `1K → 2K → 4K → 8K`** | **`T=8K` Pos-Bins `val` (`0-1K / 1-2K / 2-4K / 4-8K`)** | **`T=8K` Pos-Bins `test` (`0-1K / 1-2K / 2-4K / 4-8K`)** |
|---|---|---|---|---|---|---|---|---|
| `5n_lc_dense` (Full-RoPE) | `1.000×` | `16.0 / 32.0 MiB` | `38.906` (`40.027` / `—`) | `37.345` (`38.418`) | `38.83 → 38.33 → 41.64 →` **`60.24`** | `37.38 → 36.76 → 39.66 →` **`58.35`** | `40.33 / 39.35 / 45.05 /` **`85.69`** | `36.61 / 33.78 / 43.34 /` **`87.23`** |
| **`5n_lc_champ_g6`** | **`0.947×`** | **`6.32 / 12.32 MiB`** | **`34.373`** (**`35.190` / `35.183`**) | **`33.016`** (**`33.792`**) | **`34.30 → 33.00 → 32.54 → 33.08`** | **`33.10 → 31.80 → 31.29 → 31.38`** | `35.89 / 33.06 / 31.61 /` **`33.17`** | `32.22 / 28.37 / 31.15 /` **`32.08`** |
| **Δ (`champ − dense`)** | **`-5.25%`** | **`2.53×/2.60×↓`** | **`-4.533` (`-11.65%`)** | **`-4.329` (`-11.59%`)** | **`-27.16` PPL at `8K` (`-45.1%`)** | **`-26.97` PPL at `8K` (`-46.2%`)** | **`-52.52` PPL in `4K–8K` tail!** | **`-55.15` PPL in `4K–8K` tail!** |

*(Individual seeds tightly consistent: `5n_lc_champ_g6` val `T1K = 34.395, 34.350`, `T8K = 33.032, 33.134`, `Engram On − Off = -8.354` PPL; `5n_lc_dense` val `T1K = 39.054, 38.758`, `T8K = 58.434, 62.049`.)*

### Table 3.2 — Zero-Shortcut Passkey / NIAH Retrieval & Natural Span-Copy Induction (Strictly Long-Range `dist > 128`, Outside SWA Window; 2-Seed Means)

| Context Length (Extrapolation) | Arm | Passkey Gain `Deranged − Matched` (nats) | Passkey Top-1 (Matched vs Deranged) | Natural Span-Copy Gain (nats) | Span-Copy Top-1 (Matched vs Deranged) |
|---|---|---:|---|---:|---|
| **`T=1024` (`1×` ID)** | `5n_lc_dense` | `+1.282` (`+1.271, +1.294`) | `3.8%` vs `1.9%` | `+0.181` | `40.8%` vs `38.6%` |
| | **`5n_lc_champ_g6`** | **`+2.320`** (`+2.433, +2.207`, **`1.81×`**) | **`14.1%` vs `7.5%`** | **`+0.419`** (**`2.31×`**) | **`51.9%` vs `45.2%`** |
| **`T=2048` (`2×`)** | `5n_lc_dense` | `+0.590` (`+0.622, +0.557`) | `1.9%` vs `0.8%` | `+0.065` | `34.0%` vs `33.7%` |
| | **`5n_lc_champ_g6`** | **`+2.275`** (`+2.305, +2.245`, **`3.86×`**) | **`10.5%` vs `5.3%`** | **`+0.326`** (**`5.02×`**) | **`48.5%` vs `43.4%`** |
| **`T=4096` (`4×`)** | `5n_lc_dense` | `+0.182` (`+0.164, +0.200`) | `0.0%` vs `0.0%` *(collapsed)* | `+0.044` | `30.6%` vs `30.2%` |
| | **`5n_lc_champ_g6`** | **`+1.403`** (`+1.440, +1.367`, **`7.71×`**) | **`1.9%` vs `0.5%`** | **`+0.315`** (**`7.16×`**) | **`43.7%` vs `40.3%`** |

---

## 4. Track 5N.2b — Vectorized/Fused `Engram` Decode Kernel (`< 1e-5` Parity)

Implemented in [`gate5n_fused_engram.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_fused_engram.py) and benchmarked on the trained, weight-folded `28.65M` `5n_lc_champ_g6_s42` (`true median, repeats=5`, [`fused_engram_benchmark.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5n/fused_engram_benchmark.json)):

- **Verified `< 1e-5` Parity vs Reference `Phase3FLM.forward_kv_sequential()`:**
  - Trained `28.65M` CPU (`B=2, T=160`): **`0.00e+00`** (bit-identical!) across all 6 combinations (`fused_engram` & `fused_full` × `on_device_fp32`, `hostram_int8_packed`, bit-packed `hostram_int4_packed`).
  - Trained `28.65M` MPS (`B=2, T=160`): **`4.77e-06 < 1e-5`** across all 6 combinations.
  - Promoted `13.42M` `5n_ptbr_champ_v2` CPU (`B=1, T=96`): **`0.00e+00`** (`fused_engram`) / **`3.82e-06`** (`fused_full`).

### Table 4.1 — Steady-State Decode Latency (`ms/step`, Trained `28.65M`, True Median `repeats=5`)

| Device / Batch / Context | `dense` | `champ_g6` Eager FP32 | `fused_engram` FP32 (`vs eager`) | **`fused_full` FP32 (`vs eager` / `vs dense`)** | `eager` HostRAM-INT8 | **`fused_full` HostRAM-INT8 (`vs eager I8`)** | **`fused_full` Bit-Packed HostRAM-INT4** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MPS `B=1` `T=256`** | `1.59` | `2.21` | `1.80` (`1.23×`) | **`1.68`** (`1.32×` / `0.95×`) | `2.23` | `1.79` (`1.25×`) | `1.78` |
| **MPS `B=1` `T=1024`** | `1.56` | `2.25` | `1.81` (`1.25×`) | **`1.66`** (`1.36×` / `0.94×`) | `2.24` | `1.85` (`1.21×`) | `1.79` |
| **MPS `B=1` `T=4096`** | `1.57` | `2.21` | `1.80` (`1.23×`) | **`1.66`** (`1.33×` / `0.94×`) | `2.24` | `1.79` (`1.25×`) | `1.83` |
| **MPS `B=1` `T=8192`** | `1.60` | `2.18` | `1.81` (`1.20×`) | **`1.66`** (`1.31×` / `0.96×`) | `2.20` | `1.79` (`1.22×`) | **`1.78`** |
| **MPS `B=16` `T=1024`** | `2.69` | `3.38` | `2.95` (`1.15×`) | **`2.25`** (`1.50×` / **`1.20×`**) | `3.31` | `2.52` (`1.31×`) | `2.46` |
| **MPS `B=16` `T=4096`** | `4.27` | `3.33` | `3.04` (`1.09×`) | **`2.84`** (`1.17×` / **`1.50×`**) | `3.61` | `3.06` (`1.18×`) | `3.07` |
| **MPS `B=16` `T=8192`** | `6.66` | `4.21` | `3.96` (`1.06×`) | **`3.76`** (`1.12×` / **`1.77×`**) | `4.56` | `4.03` (`1.13×`) | **`4.01`** (`1.66× vs dense`) |
| **CPU `B=1` `T=256`** | `2.09` | `2.46` | `2.29` (`1.08×`) | **`2.20`** (`1.12×` / `0.95×`) | `2.48` | `2.24` (`1.11×`) | `2.19` |
| **CPU `B=1` `T=1024`** | `2.35` | `2.56` | `2.50` (`1.02×`) | **`2.31`** (`1.11×` / **`1.02×`**) | `2.58` | `2.38` (`1.08×`) | `2.37` |
| **CPU `B=1` `T=4096`** | `2.74` | `2.83` | `2.58` (`1.10×`) | **`2.48`** (`1.14×` / **`1.10×`**) | `2.78` | `2.35` (`1.18×`) | **`2.34`** (**`1.17× vs dense`**) |
| **CPU `B=1` `T=8192`** | `3.14` | `2.94` | `2.77` (`1.06×`) | **`2.65`** (`1.11×` / **`1.18×`**) | `3.00` | `2.65` (`1.13×`) | **`2.62`** (**`1.20× vs dense`**) |
| **CPU `B=16` `T=4096`** | `10.23` | `7.87` | **`7.45`** (`1.06×` / **`1.37×`**) | `8.08` (`0.97×` / `1.27×`) | `7.48` | `7.89` (`0.95×`) | `7.83` |
| **CPU `B=16` `T=8192`** | `20.16` | `11.61` | **`11.05`** (`1.05×` / **`1.82×`**) | `11.42` (`1.02×` / **`1.76×`**) | `11.57` | `11.90` (`0.97×`) | `11.71` |

*(Honest note: on CPU `B=16` @4K/8K, `fused_engram` alone (`7.45 / 11.05 ms`) slightly beats `fused_full` (`8.08 / 11.42 ms`) because Apple Accelerate already saturates multi-threaded CPU GEMM at `B=16`, making `fused_engram` the optimal CPU `B=16` mode while `fused_full` dominates MPS `B=1`/`B=16` and CPU `B=1`!)*

---

## 5. Honest Caveats & Production Promotion

1. **Promoted On-Device PT-BR Neural Rescorer:** [`ptbr_champ_v2_fp16.pt`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5n/ptbr_champ_v2_fp16.pt) (`34.156 MiB <= 45 MiB`, gitignored, `SHA-256: da7cc99844f6963763082d36042f247c13cbfc7c0a889463c77c3ac0a0ec4cf4`; deployed `W4-all = 11.15 MiB` total W4+RAM4) is promoted over `5m_ptbr_champ_g6` (`8.90 MiB`) after beating it on blind 2,418-clip 4-split WER in BOTH FP32 and real `W4-all` (`9.86%/9.88%` pure-neural, `9.93%/9.98%` hybrid vs `10.03%/10.01%`) at `18.60 ms` CPU median / 8-hyp utterance.
2. **Paired Bootstrap Reference Scope:** Exact per-utterance paired cluster bootstraps (`n_boot = 10,000`) run against `mckp75_beam8_lm` (`10.51%` 4-mean — the stronger baseline contained per-utterance inside `nbest_k8_bundle.json.gz`), while `mckp75_beam4_lm` (`10.63%` 4-mean) is compared via exact published aggregate deltas (`-0.75 pp` to `-0.77 pp` 4-mean).
3. **Seed Count:** Track 5N.2a ran 2 seeds (`42, 43`, tightly consistent `≤ 0.05` PPL spread on `5n_lc_champ_g6`), and `5n_ptbr_champ_v2` ran 1 seed (`42`).
4. **Remaining `K=8` Oracle Headroom:** `5n_ptbr_champ_v2` captures `~21%` (`-0.65 pp` of `-3.12 pp` vs `beam8`) of the `K=8` Oracle ceiling with zero acoustic retraining; closing the remaining `-2.47 pp` acoustic/noise gap is the exact target of `bemtevi v3` (`Speech-JEPA`, `AdaJEPA`, `TDT`, `40ms` stem).
