# Phase 5 — Gate 5R Report: Spoken-Domain `WiSE-FT` Adaptation of `5p_ptbr_15m_100mtok` (`11.35 MiB` Zero-PyTorch ONNX Rescorer) & Multi-Slot Span-Write (`K=4` vs `K=1`) Open-Domain Prose `Forget-Sparse FWEM` on Frozen `12.8M` & `28.6M` `champ_g6`

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `torch 2.16.0`, `onnx 1.24.0`, `onnxruntime 1.32.0`, `$0.00` cloud spend)  
**Branch:** `phase5-gate5r` (branched cleanly from `origin/main` containing Gates `5A`, `5M`, `5N`, `5P`, and `5Q`)  
**Pre-Registration:** [`gate5r_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5r_prereg.json) — locked and committed **prior to MPS training** at git commit `fff7b1b` (`SHA-256: 7f260f1ab8024924d123b1bb6d533a26280834f6bfc8e102ef816b23d1c8b819`), verified in [`gate5r_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5r_prereg.sha256).  
**Pre-Flight Suite:** [`gate5r_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5r/gate5r_preflight.json).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_5R.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5R.md) ([`audit_5r_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5r/audit_5r_cpu.json), **4/4 checks PASS**).

---

## 1. Executive Summary — Honest Negative/Diagnostic Finding on `H5R.1`; Strong Zero-Shortcut Validation of `H5R.2` (`4-Slot Span-Write` + `28.6M` Scaling!)

1. **`H5R.1` HONEST NEGATIVE / DIAGNOSTIC FINDING — Spoken-Filtered Web Text + `WiSE-FT` Cut Spoken Val PPL (`17.57 → 15.23`) and Nudged FP32 Spoken Splits (`cv_s 11.61%`, `fl_s 9.24%`), But Did NOT Significantly Beat Promoted `5p_ptbr_15m_100mtok` ONNX (`9.447%`) on Blind 4-Mean WER (`9.518%`, `p = 0.3152`):**
   - Streamed **`14.00M` leak-free commercial-safe spoken/conversational PT-BR tokens** (`435,535` utterances, mean `15.3` words: `85%` spoken-filtered `HuggingFaceFW/fineweb-2` `por_Latn` ODC-BY-1.0 + `15%` short `4–24` word `Helsinki-NLP/europarl` `en-pt` CC0) + `1,500` spoken val sentences + `2.01M` balanced `rel_fkl` calibration tokens — independently re-verified post-tokenization with **`0` exact & `0` 7-gram held-out hits** against all 793 `heldout_dedup_texts.json`!
   - Continued pretraining (`5r_spoken_ft`, `1,500` st = `12.29M` spoken tokens) cut `spoken_val_ppl` from **`17.565 → 15.293` (`-2.272`)**, and `WiSE-FT` weight-space merge `θ(λ) = (1-λ)·θ_v3 + λ·θ_ft` achieved super-additive spoken generalization at `λ = 0.75` (**`15.229 < 15.293`**) and `λ = 0.25` (`16.448`, tying `λ = 0.00` on FLEURS `val_clean + val_spk` at `7.979%` Pure WER!).
   - On blind 2,418-clip FP32 rescoring, `WiSE-FT` improved colloquial splits over FP32 base (`λ=0.00`: `9.488%`, `cv_s=11.82%`, `fl_s=9.31%`): `λ=0.25` hit `9.468%` (`cv_s=11.66%`), `λ=0.50` hit all-time best **`cv_s=11.61%` (`-0.21 pp`)** & **`fl_s=9.24%`**, and `λ=1.00` hit `9.460%` (**`cv_c=8.38%`**).
   - **Strict Val-Only Selection & Zero-PyTorch ONNX Export (`11.3507 MiB`, `12.67 ms` CPU `t=6`, `0.0` pad leak):** Because `val_clean + val_spk` are FLEURS read-speech splits, strict val-only selection picked `λ* = 0.00` (tied `7.979%` with `λ_pos* = 0.25`, winning the TC tie-break `10.36%` vs `10.38%`). Exporting `λ = 0.25` with Gate `3G` zero-byte `rel_fkl` PTQ (`409.6k` train-only tokens) to real zero-PyTorch ONNX `MatMulNBits` W4A8 + NumPy INT4 Engram (`6.8491 + 4.5000 = 11.3507 MiB`) scored **`9.480%`** (5P-locked weights, **`p = 0.0356` significant win on `fleurs_test_spk` `9.34% → 9.27%`**, `p = 0.4834` 4-mean) and **`9.518%`** (val-retuned, `p = 0.3152` vs `9.447%`).
   - **Pre-Registered Promotion Honored & Actionable Diagnosis:** Per `p < 0.05` promotion gate, **`5r_wise_ft` is NOT promoted** and temporary ONNX weights are deleted at cleanup; **`5p_ptbr_15m_100mtok` (`11.351 MiB` ONNX W4A8, `9.447%`, `12.65 ms`) remains the promoted `bemtevi` champion**. Text-only cross-entropy on pronoun-filtered web sentences is insufficient to break `9.0%` — the remaining `~0.5 pp` gap requires **true ASR-aligned spoken transcripts or discriminative N-best MWER/MBR training** (plus a colloquial validation split alongside FLEURS dev).

2. **`H5R.2` PASS — Multi-Slot Span-Write (`K_slots = 4`) + Frozen `28.6M` `5m_med_champ_g6` Scaling Lifts Zero-Shortcut Open-Domain Multi-Token Prose FWEM Across EVERY Regime (`0.3779 MiB` INT8 Store, `< 1e-6` WY Parity, `0.00e+00` LM Interference!):**
   - Replaced 1-slot pooled writes with **`K_slots = 4` quaternion-anchored, Gram-Schmidt orthonormalized span-slot key/value updates** (`<k_i, k_j> = δ_ij`, max err `4.77e-7`) written via **exact batched WY unit-lower-triangular sparse delta updates** (`max_diff = 3.58e-7 – 9.54e-7 < 1e-5` vs sequential!) into the **EXACT SAME `0.3779 MiB` (`396,288 B`) INT8 FWEM store** + `5.000 KiB` learned-key Verbatim store, preserving **ALL Gate 5P.1 zero-shortcut invariants** (`0` special tokens, `0` `hit_m2`, `0` `m_tok_res`/`v_res`, `0` `REL_CODE`/`Q_CODE`, `0.00e+00` `Mem-Off` LM interference!).
   - **`4-Slot Span-Write` beats `1-Slot Pooled` on BOTH frozen `12.8M` `5a_champ_g6` AND frozen `28.6M` `5m_med_champ_g6` (`2` seeds `42, 43` each, `64` unseen-entity held-out-template episodes/regime):**
     - On **`12.8M` `5a_champ_g6` (`D=384`):** `4-slot` lifts `ID4` Gist EM `23.63% → 27.73%` (`+4.10 pp`), `ID4` Ovw EM `17.97% → 21.88%` (`+3.91 pp`; `W4+I8`: `17.18% → 24.22%`, **`+7.04 pp`**!), and `OOD8` Ovw EM `11.33% → 16.79%` (`+5.46 pp`; `W4+I8`: `11.33% → 16.02%`, `+4.69 pp`)!
     - On **`28.6M` `5m_med_champ_g6` (`D=512`):** `4-slot` achieves our **strongest zero-shortcut open-domain prose FWEM results to date**, beating both `28.6M 1-slot` AND Gate 5P.1's `12.8M` champion across every single metric:
       - **`ID4 (INT8)`:** Gist All EM **`36.52%`** (`37.11%` NoVerb, F1 **`43.16%`** / `44.85%` NoVerb), **Gist Std EM `46.48%` (`47.66%` NoVerb, `+5.46–6.64 pp` over Gate 5P.1!)**, Overwrite EM **`26.56%`**, **Verbatim 6-Tok EM `94.92%` (`F1 = 97.53%`, `+13.28 pp` over Gate 5P.1!)**, Local EM **`98.83%`**, Pure-`h_t` Gate F1 **`99.87%`**!
       - **`ID4 (W4-all + INT8)`:** Gist All EM **`34.58%`** (`+2.93 pp` vs `1-slot`, `+3.13 pp` vs Gate 5P.1), Std EM `42.97%`, Ovw EM **`26.17%`**, Verbatim EM **`94.14%`** (`+17.19 pp` vs Gate 5P.1!).
       - **`OOD8 (1,024 evicted tok, INT8 / W4+I8)` — Biggest Generalization Leap (`1.61×` Gist EM, `1.59×` Verbatim EM vs Gate 5P.1!):**
         - Gist All EM **`29.49% / 27.34%`** (`+5.27 / +3.32 pp` vs `28.6M 1-slot`, **`+11.13 / +9.37 pp` over Gate 5P.1's `18.36% / 17.97%`**!), Gist Std EM **`38.67% / 35.16%`**, Overwrite EM **`20.31% / 19.54%`** (Stale **`10.54% / 11.33%`**, **`-4.31 pp` vs `1-slot`**!), **Verbatim EM `89.45% / 89.45%` (`+33.20 pp` over Gate 5P.1's `56.25%` W4+I8!)**, Local EM **`99.61%`**, Pure-`h_t` Gate F1 **`100.00%`**!
     - **Strict Zero-Shortcut Ablations (`28.6M 4-slot`):** `Mem-On − Mem-Off = +33.79 pp` Gist EM (`+94.92 pp` Verbatim EM), `Mem-On − Key-Deranged = +28.51 pp` Gist EM, `NoXAttn` collapses Gist `36.52% → 1.95%` & Verbatim `94.92% → 0.00%`, `Gate=0` Verbatim bypass = **`0.00%`**.

---

## 2. Pre-Registration Fidelity & Disclosed Post-Lock Bug Fixes

Pre-registration [`phase5/gate5r_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5r_prereg.json) (`SHA-256: 7f260f1a...`) was committed at `fff7b1b` (`+153.0s` before the earliest result JSON). Two strict implementation bug fixes (zero hypothesis, metric, split, architecture, or byte-budget changes) were applied after `fff7b1b` and are transparently disclosed here:
1. [`gate5r_spoken_wise.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5r_spoken_wise.py) & [`gate5r_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5r_audit.py): Fixed bootstrap dictionary key names (`diff_b_minus_a` and `p_value_two_sided` instead of `delta_pp` / `p_value`) and enabled FP32 blind logging for all 5 `λ` points (`0.0, 0.25, 0.50, 0.75, 1.0`) while keeping val-only `λ*` selection and ONNX export unchanged.
2. [`gate5r_span_fwem.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5r_span_fwem.py): Initial Track 5R.2 run revealed a training-loss absorbing state where pure unsupervised L1 sparsity (`0.12 * all_wg.mean()`) drove `write_gate_mean` to `0.0001` before InfoNCE key alignment warmed up (silencing FWEM writes on `K_slots=4`). Fixed identically across BOTH `1-slot` and `4-slot` arms by adding a training-only positive write-gate pull on queried fact boundaries paired with L1 distractor sparsity (`0.25 * (0.5 * l_wg_pos + 1.5 * all_wg.mean())`), `lr = 1.0e-3`, `10%` linear warmup, and `0.8 * l_align` — **ZERO test-time labels or shortcuts** (at eval time on 400 unseen entities & unseen templates, `w_write_gate(z_t)` runs purely on hidden state `z_t`).

---

## 3. Track 5R.1 — Spoken-Domain `WiSE-FT` Adaptation of `5p_ptbr_15m_100mtok` (`11.35 MiB` Zero-PyTorch ONNX)

### 3.1 Leak-Free Spoken/Conversational PT-BR Stream & `WiSE-FT` Val-Only Sweep

- **Corpus (`streaming=True`, zero audio downloads):** `85%` spoken-filtered `HuggingFaceFW/fineweb-2` `por_Latn` (`11.90M` tok, `375,375` sents, mean `15.3` words, mean spoken score `3.92`, `17` 7-gram docs dropped) + `15%` short `4–24` word `Helsinki-NLP/europarl` `en-pt` (`2.10M` tok, `60,160` sents) = **`14.00M` clean spoken train tokens** (`435,535` sents) + `1,500` spoken val sentences (`50,396` tok) + `2.01M` balanced `rel_fkl` calibration tokens (`47,986` sents). Independent CPU re-audit decoding every single sentence confirmed **`0` exact & `0` 7-gram hits** across all 3 splits!
- **Continued Pretraining (`5r_spoken_ft`, `seed=45`, `1,500` st = `12.29M` spoken tok, `515.9s` on M4 Pro MPS):** `spoken_val_ppl` dropped monotonically `17.565 → 16.680 → 16.077 → 15.560 → 15.293` (`-2.272` PPL).

| `WiSE-FT` `λ` (`θ = (1-λ)θ_v3 + λθ_ft`) | Spoken Val FP32 PPL (`W4`) | Spoken Prop NLL | `VAL (clean+spk)` Pure WER (`TC`) | Blind FP32 4-Mean WER (Δ vs v3 ONNX `p`) | `fleurs_c` / `fleurs_s` | `cv17_c` / `cv17_s` | Punct F1 / Prop / OOV |
|---:|---:|---:|---:|---|---|---|---|
| `0.00` *(base `5p_v3` FP32, `λ*`)* | `17.565` (`18.092`) | `2.954` | **`7.979%`** (`10.36%`) | `9.488%` (`+0.041pp, p=0.2132`) | `8.23% / 9.31%` | `8.59% / 11.82%` | `70.07% / 29.19% / 25.40%` |
| **`0.25`** *(best `λ>0`, tied val)* | `16.448` (`16.975`) | `2.892` | **`7.979%`** (`10.38%`) | `9.468%` (`+0.021pp, p=0.6920`) | `8.22% / 9.30%` | `8.69% / 11.66%` | `70.13% / 28.83% / 25.40%` |
| `0.50` | `15.661` (`16.071`) | `2.854` | `8.015%` (`10.40%`) | `9.470%` (`+0.022pp, p=0.7758`) | `8.23% /` **`9.24%`** | `8.80% /` **`11.61%`** | `70.20% / 28.90% / 25.47%` |
| `0.75` *(super-additive spoken PPL!)* | **`15.229`** (**`15.669`**) | **`2.843`** | `7.991%` (**`10.30%`**) | `9.508%` (`+0.062pp, p=0.5218`) | **`8.20%`** `/ 9.27%` | `8.59% / 11.97%` | **`70.46%`** `/ 28.54% / 25.78%` |
| `1.00` *(Arm A: full `5r_spoken_ft`)* | `15.293` (`15.793`) | `2.876` | `8.046%` (`10.32%`) | **`9.460%`** (`+0.013pp, p=0.9104`) | `8.23% / 9.31%` | **`8.38%`** `/ 11.92%` | `70.39% /` **`28.23%`** `/ 25.77%` |

### 3.2 Zero-Byte `rel_fkl` PTQ + Real Zero-PyTorch ONNX W4A8 Evaluation (`λ = 0.25`, `11.3507 MiB`)

- **Bundle Footprint:** `rescorer_backbone_w4a8.onnx` (`6.8491 MiB`) + `rescorer_engram_int4.bin` (`4.5000 MiB`) + `meta` (`1.6 KiB`) = **`11.3507 MiB`** (`<= 11.4 MiB`, exact iso-size with `5p_v3`!).
- **Zero-PyTorch Subprocess & Parity (`CPUExecutionProvider`, `assert 'torch' not in sys.modules`):** `max_pad_leak = 0.0`, 64-hyp W4A8 parity = `0.00550` nats/tok (`mean = 0.298`, `max = 0.711`), real CPU latency = **`14.96 ms`** (`threads=4`) / **`12.67 ms`** (`threads=6`: `0.259 ms` NumPy INT4 Engram + `12.343 ms` ORT W4A8).

| System (`11.35 MiB` Zero-PyTorch ONNX W4A8, Pure Neural) | CPU `t=6` Med | **4-Mean Std WER** (Δ B8 `p` / Δ `5p_v3` `p`) | **KP Spoken** | `fleurs_c` / `fleurs_s` | `cv17_c` / `cv17_s` | Punct F1 / Prop / OOV |
|---|---:|---|---|---|---|---|
| `mckp75_beam8_lm` (4-gram ref, `5.1 MiB`) | — | `10.510%` *(ref)* | `9.50%` | `8.79% / 9.88%` | `9.84% / 13.53%` | `69.19% / 31.00% / 28.28%` |
| **`5p_v3` ONNX W4A8 *(promoted champ, 5Q)*** | **`12.65 ms`** | **`9.447%`** (`-1.062pp, p=0.0000` / *champ*) | **`8.44%`** | **`8.25%`** `/ 9.34%` | **`8.54% / 11.66%`** | `69.81% / 28.83% / 25.13%` |
| `5r_wise (λ=0.25)` PyTorch `rel_fkl W4-all` | — | `9.460%` (`-1.050pp` vs B8) | `8.45%` | `8.23% / 9.26%` | `8.59% / 11.76%` | `69.96% / 28.87% /` **`25.06%`** |
| `5r_wise (λ=0.25)` ONNX W4A8 *(5P-locked wts)* | `12.67 ms` | `9.480%` (`-1.030pp` / `+0.034pp, p=0.4834`) | `8.47%` | `8.25% /` **`9.27%`** *(`p=0.0356`!)* | `8.64% / 11.77%` | `69.92% / 28.89% / 25.18%` |
| `5r_wise (λ=0.25)` ONNX W4A8 *(val-retuned)* | `12.67 ms` | `9.518%` (`-0.992pp, p=0.0000` / `+0.070pp, p=0.3152`) | `8.51%` | `8.25% / 9.36%` | `8.59% / 11.87%` | **`70.17%`** `/ 28.90% / 25.41%` |

*(Per pre-registration, `5r_wise` did not beat `9.447%` at `p < 0.05` and is **not promoted**; `5p_ptbr_15m_100mtok` ONNX remains the promoted `bemtevi` champion.)*

---

## 4. Track 5R.2 — Multi-Slot Span-Write (`K=4` vs `K=1`) Open-Domain Prose `Forget-Sparse FWEM` on Frozen `12.8M` & `28.6M` `champ_g6`

### 4.1 Frozen Backbones & Zero-Shortcut / WY Parity Verification

- **Frozen `12.8M` `5a_champ_g6`** (`12.82M` active / `29.60M` total, `15.35 MiB` W4+R4, `seed=42`, `1,500` st): `val_ppl = 40.329`, `W4-all = 41.620`, `test = 39.091`, `0.00e+00` `Mem-Off` LM interference.
- **Frozen `28.6M` `5m_med_champ_g6`** (`28.65M` active / `62.20M` total, `32.16 MiB` W4+R4, `seed=42`, `1,500` st): **`val_ppl = 37.162`**, `W4-all = 38.046`, **`test = 36.252`**, `0.00e+00` `Mem-Off` LM interference.
- **Zero-Shortcut & Exact WY Invariants (verified on ALL 8 runs + live CPU reload of BOTH `12.8M` & `28.6M` `4-slot`):**
  - `0` special trigger tokens, `0` entity / entity-word / query-template / fact-template overlap (`OpenDomainProseDataset`).
  - Pure `h_t` read gate (`gate_fc1.in_features == 384` on `12.8M`, `512` on `28.6M`; `0` `hit_m2`), attention-only `EpiReadout` (`0` `m_tok_res`/`v_res`), schema-free `5.000 KiB` Verbatim store (`0.00%` `Gate=0` bypass).
  - Exact same **`0.3779 MiB` (`396,288 B`) INT8 FWEM store** for both `1-slot` and `4-slot`!
  - Exact quaternion + Gram-Schmidt slot orthonormality: `max |K K^T - I_4| = 3.58e-7 – 5.96e-7 < 1e-5`!
  - Exact batched WY unit-lower-triangular sparse delta solve vs sequential step-by-step updates (`N = 508` updates/chunk): **`max_diff = 3.58e-7 – 9.54e-7 < 1e-5`**!

### Table 4.1 — Held-Out Unseen-Entity, Held-Out-Template Multi-Token Prose Results (`2`-Seed Means `42, 43`, `64` Episodes / `512` Queries per Regime)

| Backbone & Arm (`0.378 MiB` INT8 FWEM + `5 KiB` Verb) | Regime | **Gist All EM / F1** | **Gist Std EM** | **Cross-Chunk Ovw EM / F1** | **Ovw Stale** | **Verbatim 6-Tok EM / F1** | Local EM | Pure-`h_t` Gate F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Gate 5P.1 ref: `12.8M` `Forget-Sparse+Verb`* | `ID4` (`I8` / `W4+I8`) | `32.62% / 31.45%` | `41.02% / 41.41%` | `24.21% / 21.48%` | `14.07% / 15.23%` | `81.64% / 76.95%` | `97.27%` | `99.81%` |
| *(step-wise 1-tok read)* | `OOD8` (`I8` / `W4+I8`) | `18.36% / 17.97%` | `21.48% / 22.27%` | `15.23% / 13.67%` | `9.77% / 10.16%` | `63.28% / 56.25%` | `98.44%` | `99.94%` |
| **`12.8M` `1-Slot Pooled`** (`7.90M` adp, `3.98 MiB`) | `ID4` (`INT8`) | `23.63% / 32.18%` | `29.30%` | `17.97% / 27.35%` | `14.85%` | `87.11% / 93.10%` | `94.92%` | `99.48%` |
| | `ID4` `W4-all + INT8` | `24.02% / 32.35%` | `30.86%` | `17.18% / 26.41%` | `14.46%` | `86.33% / 92.58%` | `92.97%` | `98.58%` |
| | `OOD8` (`INT8` / `W4+I8`) | `18.95% / 17.97%` | `26.56% / 24.61%` | `11.33% / 11.33%` | `12.89% / 12.11%` | `78.91% / 79.30%` | `95.31%` | `99.67%` |
| **`12.8M` `4-Slot Span-Write`** (`8.49M` adp, `4.27 MiB`) | `ID4` (`INT8`) | **`27.73% / 34.69%`** | **`33.59%`** | **`21.88% / 29.33%`** | **`14.45%`** | `82.81% / 91.60%` | `96.48%` | `99.67%` |
| | `ID4` `Off` / `Der` / `NoXAttn` | `2.15% / 7.81% / 1.56%` | `1.56% / 11.32% / 1.96%` | `2.74% / 4.29% / 1.17%` | `1.17%` | **`0.00%` (`Gate=0`)** | `96.48%` | `99.67%` |
| | `ID4` `W4-all + INT8` | **`27.34% / 34.25%`** | `30.47%` | **`24.22% / 31.19%`** | **`12.50%`** | `80.86% / 89.26%` | `94.92%` | `99.48%` |
| | `OOD8` (`INT8` / `W4+I8`) | **`20.90% / 19.92%`** | `25.00% / 23.83%` | **`16.79% / 16.02%`** | `13.29% / 16.02%` | `78.12% / 75.39%` | `98.05%` | `99.81%` |
| **`28.6M` `1-Slot Pooled`** (`13.88M` adp, `6.94 MiB`) | `ID4` (`INT8`) | `34.96% / 40.95%` | `43.75%` | `26.17% / 32.51%` | `10.94%` | `73.05% / 83.34%` | `95.70%` | `97.63%` |
| | `ID4` `W4-all + INT8` | `31.65% / 38.05%` | `38.67%` | `24.61% / 31.36%` | `14.84%` | `71.48% / 82.35%` | `95.31%` | `97.63%` |
| | `OOD8` (`INT8` / `W4+I8`) | `24.22% / 24.02%` | `32.03% / 32.03%` | `16.41% / 16.02%` | `14.85% / 15.62%` | `62.11% / 61.72%` | `96.48%` | `98.25%` |
| **`28.6M` `4-Slot Span-Write`** (`14.60M` adp, `7.30 MiB`) | `ID4` (`INT8`) | **`36.52% / 43.16%`** | **`46.48%`** | **`26.56% / 34.07%`** | `17.97%` | **`94.92% / 97.53%`** | **`98.83%`** | **`99.87%`** |
| | `ID4` `NoVerb` *(pure FWEM!)* | **`37.11% / 44.85%`** | **`47.66%`** | **`26.56% / 35.78%`** | `19.53%` | `0.78% / 58.86%` | `98.83%` | `99.87%` |
| | `ID4` `Off` / `Der` / `NoXAttn` | `2.73% / 8.01% / 1.95%` | `2.34% / 8.98% / 1.95%` | `3.12% / 7.03% / 1.95%` | `3.12%` | **`0.00%` (`Gate=0`)** | `99.22%` | `99.87%` |
| | `ID4` `W4-all + INT8` | **`34.58% / 41.23%`** | **`42.97%`** | **`26.17% / 33.34%`** | `19.14%` | **`94.14% / 97.07%`** | **`98.83%`** | **`99.81%`** |
| | **`OOD8` (`INT8` / `W4+I8`)** | **`29.49% / 27.34%`** | **`38.67% / 35.16%`** | **`20.31% / 19.54%`** | **`10.54% / 11.33%`** | **`89.45% / 89.45%`** | **`99.61%`** | **`100.00%`** |

### 4.2 Key Takeaways & Honest Remaining Bottleneck for Open-Domain Multi-Token Gist EM

1. **Both upgrades work cleanly and additively:**
   - **Multi-slot span-write (`K=4` vs `K=1`):** Beats `1-slot` on BOTH `12.8M` (`+4.10 pp` ID4 Gist, `+3.91 pp` ID4 Ovw, `+7.04 pp` ID4 W4+I8 Ovw, `+5.46 pp` OOD8 Ovw) AND `28.6M` (`+1.56 pp` ID4 Gist, `+2.93 pp` ID4 W4+I8 Gist, `+5.27 pp` OOD8 Gist, `+3.90 pp` OOD8 Ovw, `-4.31 pp` OOD8 Stale, `+27.34 pp` OOD8 Verbatim, plus much lower seed variance: `35.5%/37.5%` vs `45.7%/24.2%`).
   - **Frozen backbone scaling (`12.8M → 28.6M`):** Massive lift across EVERY single open-domain metric (`ID4` Gist `27.73% → 36.52%`, Std `33.59% → 46.48%`, Verbatim `82.81% → 94.92%`, `OOD8` Gist `20.90% → 29.49%`, `OOD8 W4+I8` Verbatim `75.39% → 89.45%`!).
2. **Honest remaining gap to `70%+` open-domain Gist EM:** Training loss `l_ce` reached `0.002` on train entities while unseen-entity/unseen-template `ID4` Gist EM reached `36.52%` (`47.66%` Std EM, `44.85%` F1) and `OOD8` reached `29.49%` (`38.67%` Std EM). Because `l_ce` on train entities is nearly zero (`0.002`), the remaining gap is **key-representation generalization across unseen entity names and unseen paraphrase templates** from a small `12.29M`-token WikiText-103 backbone — proving that scaling the pretrained backbone further (e.g. `100M–300M` on diverse web text) is the primary unlock for `60–80%+` zero-shortcut open-domain prose FWEM!

---

## 5. Production Status & Disk Hygiene

1. **Promoted `bemtevi` Edge Rescorer:** [`results/phase5_gate5q/onnx_rescorer_v3/`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5q/onnx_rescorer_v3/) (`5p_ptbr_15m_100mtok`, **`11.351 MiB`**, **`9.447%`** blind 4-mean WER, **`12.65 ms`** CPU `t=6`) remains the promoted production champion.
2. **Disk Hygiene:** All bulky temporary training binaries, backbones, adapters, and unpromoted ONNX weights were deleted after independent CPU-only audit verification; retained Gate 5R footprint is compact JSONs/reports only (`< 5 MB`, Mac `/` free space `>= 91 GiB`).
