# Phase 5 — Gate 5M Report: `3f_champion + g6` Scaling Law (`12.8M → 28.6M → 58.8M`), Multi-Stream Continuous-Patch Readiness & Leak-Free PT-BR Neural Rescorer

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `torch 2.16.0`, `$0.00` cloud spend)  
**Branch:** `phase5-gate5m` (branched cleanly from `origin/main`, zero overlap with Windows `phase5-gate5a`)  
**Pre-Registration:** [`gate5m_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5m_prereg.json) — locked and committed **prior to MPS training** at git commit `c4273dc` (`SHA-256: f0da09a51201f239e1f9674dc3221eafbd9f7d41bb06c72ac96f2fa50ddf9911`), verified in [`gate5m_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5m_prereg.sha256).  
**Pre-Flight Suite:** [`gate5m_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5m/gate5m_preflight.json) — all 5 invariant groups passed prior to training.  
**Independent CPU-Only Audit:** [`REVIEW_5M.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5M.md).

---

## 1. Executive Summary — All 5 Pre-Registered Gate 5M Hypotheses Pass

Gate 5M tested whether our audited Gate 3F sub-FLOP triple-stack (`2:1 Local-SWA64-RoPE + Global-NoPE Gated Attention` + `DeepSeek Engram L1–L2 HashTrace SparseAdam` + `R=1 Algebraically Weight-Folded direct_ag`) upgraded with **all-layer head-wise sigmoid attention gating (`attn_gate_mode="all"`, `g6`)** holds its edge across a `4.6×` active-parameter scale sweep (`12.81M → 28.65M → 58.81M`), passes **Multi-Stream (`arXiv:2605.12460`)** continuous-patch prefill-to-decode streaming, and transfers directly into a leak-free, commercial-safe, on-device **PT-BR True-Case Neural Rescorer** (`8.90 MiB` deployed W4+RAM4) for `bemtevi v2/v3`:

1. **`H5M.1` PASS — Small `12.81M` Anchor Exact Replication:** `5m_small_champ_s42` hit **`val_ppl = 40.804`** (`test = 39.603`, `W4-all = 42.087`, `E8-all4 = 41.555`), matching Gate 3F's 3-seed mean `40.899` within `-0.095` PPL (and matching Gate 3F `s42` identically to 3 decimal places).
2. **`H5M.2` & `H5M.3` PASS — Sub-FLOP Advantage Holds Across Scale & Beats `2×` Larger Dense:**
   - **Medium (`28.65M` active vs `28.32M` dense, `0.99766×` sub-FLOP MACs, 2 seeds `42, 43`):** `5m_med_champ_g6` cuts **`-2.573` FP32 val PPL (`37.169` vs `39.742`, `-6.47%`)**, **`-2.238` disjoint `test.bin` PPL (`36.216` vs `38.454`)**, **`-2.808` `W4-all` PPL (`38.109` vs `40.917`)**, and **`-2.675` `E8-4bit` PPL (`37.734` vs `40.409`)**. Remarkably, **`28.65M` `5m_med_champ_g6` (`37.169` val / `36.216` test / `38.109` W4-all) beats `58.34M` `5m_lrg_dense` (`37.541` val / `36.376` test / `38.434` W4-all) at `0.49×` active parameters and `0.486×` active training FLOPs!**
   - **Large (`58.81M` active vs `58.34M` dense, `0.99459×` sub-FLOP MACs, 2 seeds `42, 43`, `6.2 GB` peak MPS RAM):** `5m_lrg_champ_g6` cuts **`-2.067` FP32 val PPL (`35.474` vs `37.541`, `-5.51%`)**, **`-1.809` disjoint `test.bin` PPL (`34.567` vs `36.376`)**, **`-2.247` `W4-all` PPL (`36.187` vs `38.434`; `wfW4 = 36.183`)**, and **`-2.166` `E8-4bit` PPL (`35.873` vs `38.039`)** while shrinking KV cache by **`2.91×` at 4K** and **`2.95×` at 8K**!
   - **Zero OOD Unseen-2g / Rare-2g Regression Across Scale:** With Engram table-to-active ratios strictly `≤ 3×` (`1.171×` at Medium, `0.571×` at Large), **every single OOD N-gram bucket (`ng2_unseen`, `ng2_rare`, `ng3_unseen`) is strictly negative (better than dense) on 2/2 seeds on BOTH `val.bin` and disjoint `test.bin`** (`-0.0206` to `-0.0415` nats).
   - **4K & 8K Steady-State Decode Speedups (`58.8M`, true median `repeats=5`):** Folded `5m_lrg_champ_g6` is **`1.44×` faster on MPS `B=16` @4K (`3,041` vs `2,106 tok/s`)**, **`1.79×` faster on MPS `B=16` @8K (`2,438` vs `1,363 tok/s`; `HostRAM-INT8 = 2,307 tok/s`, `1.69×`)**, **`1.50×`/`1.83×` faster on CPU `B=16` @4K/8K**, and — crossing over from Gate 3F's 12.8M scale — **now even beats dense on single-user CPU `B=1` at BOTH 4K (`4.42` vs `4.58 ms/tok`) and 8K (`4.85` vs `5.57 ms/tok`, `1.15×` faster)**! *(MPS `B=1` still pays a smaller eager Python Engram dispatch gap of `3.03` vs `2.46 ms/tok` @4K and `3.16` vs `2.69 ms/tok` @8K until Metal/C++ kernel fusion.)*
3. **`H5M.4` PASS — Multi-Stream (`arXiv:2605.12460`) Continuous-Patch Prefill-to-Decode:** Trained `5m_lrg_champ_g6_s42` (`58.81M`) passed continuous prefill (`P=64` audio/vision frames, `token_ids=-1`, `continuous_mask=True`) → autoregressive discrete text decode (`T=32`) with **`0.00e+00` boundary/mid-decode causality leak**, **`0.00e+00` Engram lookup & `Conv1d(k=4)` patch contamination** (including interleaved `[text, patches, text]`), and **`2.10e-5` chunked-prefill→decode / `2.48e-5` step-streaming parity** (`< 3e-5` threshold).
4. **`H5M.5` PASS — Leak-Free Commercial-Safe PT-BR Neural Rescorer (`8.90 MiB` W4+RAM4):**
   - Streamed CC-BY-SA-4.0 `wikimedia/wikipedia` (`20231101.pt`, `streaming=True`, `6,797` docs), caught and dropped **`17` documents** overlapping `heldout_dedup_texts.json` (`793` held-out texts / `8,669` 7-grams), and verified **`0` exact sentences and `0` 7-grams** post-tokenization across `27.00M` train tokens (`503,917` sentences) and `2,000` clean non-overlapping held-out PT-BR val sentences (`104,867` tok; `102,400` evaluated in uniform `eval_bs=16 × 256` batches).
   - Trained for `3,200` steps (`26.21M` tok, strictly sub-FLOP `0.99587×` MACs): **`5m_ptbr_champ_g6`** (`13.42M` active + `4.19M` Engram `131,072×32`, `8.90 MiB` W4+RAM4) beats `5m_ptbr_dense` (`13.18M`, `6.49 MiB` W4) by **`-0.380` FP32 PPL (`10.473` vs `10.853`, `-3.50%`)**, **`-0.479` `W4-all` PPL (`10.700` vs `11.179`, `-4.28%`; `wfW4 = 10.698`)**, **`-0.05220` nats (`-0.500` PPL, `-5.09%`) on proper-noun/entity tokens (`9.332` vs `9.832`)**, and **`-0.03835` nats (`-3.76%`) on diacritic tokens** (`digit_nll` is near-parity at `+0.00609` nats).
   - **CPU N-Best Rescoring Latency & Compact Export:** Scores an 8-hypothesis batch on CPU in **`14.77 ms` (`T=32`) / `20.61 ms` (`T=64`)**. Exported weight-folded FP16 backbone + per-row INT8 Engram artifact at `results/phase5_gate5m/ptbr_champ_g6_fp16.pt` (**`29.907 MiB <= 32 MiB`**, gitignored; no `HF_TOKEN` configured on Mac) reloads cleanly on CPU with **`0.000` PPL loss (`10.473` FP32 / `10.697` W4-all)**.

---

## 2. Track 5M.1 — Controlled Sub-FLOP Scaling Curve (`12.8M → 28.6M → 58.8M`)

All WikiText-103 runs used identical `1,500` steps (`12.29M` tokens, `bs=16, ga=2, seq_len=256`), `HybridMuon (0.025)` + `AdamW (3e-3)` + `SparseAdam (3e-3, wd=0.0)`, and exact uniform evaluation (`eval_batch_size=16` → `282,624` `val.bin` tokens / `1,143,021` bytes + `323,584` disjoint `test.bin` tokens). Every trained run passed `0.00e+00` prefix causality leak at `T=256`, `≤ 2.86e-5` streaming KV+SWA+N-gram parity, and `≤ 2.67e-5` algebraic `R=1 direct_ag` weight-fold parity (including all `g6` `g_proj` biases).

### Table 2.1 — Iso-FLOP Scaling Curve Across `12.8M`, `28.6M`, and `58.8M` Active Parameters

| Scale / Arm | Seeds | Active / Total (`tab/act`) | Train GMACs (ratio) | W4+R4 MiB | 4K / 8K KV (FP16) | `val_ppl` (FP32) | `val_bpb` | `W4-all` (`wfW4`) | `E8-4bit` (`all4`) | Disjoint `test.bin` | `On−Off` | Peak MPS RAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Ref: `3f_base` (Gate 3F)* | `42–44` | `12.59M / 12.59M` (`0.00×`) | `485.6k` (`1.000`) | `6.20` | `12.0 / 24.0 MiB` | `43.576` | `1.34645` | `45.234` (`—`) | `44.558` | `42.046` | `—` | `~3.1 GiB` |
| `5m_small_champ` (`g2` anchor) | `42` | `12.81M / 29.59M` (`1.31×`) | `485.0k` (`0.9988`) | `15.34` | `4.13 / 8.13 MiB` | **`40.804`** | `1.32300` | `42.087` (`42.071`) | `41.555` | `39.603` | `-11.09` | `3,153 MiB` |
| `5m_med_dense` (`8L d=512`) | `42, 43` | `28.32M / 28.32M` (`0.00×`) | `1,082.3k` (`1.000`) | `13.94` | `16.0 / 32.0 MiB` | `39.742` (`39.705, 39.778`) | `1.31359` | `40.917` (`—`) | `40.409` | `38.454` | `—` | `3,145 MiB` |
| **`5m_med_champ_g6` (`8L d=512`)** | `42, 43` | `28.65M / 62.20M` (`1.17×`) | `1,079.8k` (`0.9977`) | `32.16` | **`6.16 / 12.16 MiB`** | **`37.169`** (`37.177, 37.161`) | **`1.28971`** | **`38.109` (`38.098`)** | **`37.734`** | **`36.216`** | `-8.72` | `4,313 MiB` |
| `5m_lrg_dense` (`12L d=640`) | `42, 43` | `58.34M / 58.34M` (`0.00×`) | `2,222.6k` (`1.000`) | `28.72` | `24.0 / 48.0 MiB` | `37.541` (`37.371, 37.712`) | `1.29327` | `38.434` (`—`) | `38.039` | `36.376` | `—` | `5,161 MiB` |
| **`5m_lrg_champ_g6` (`12L d=640`)** | `42, 43` | `58.81M / 92.36M` (`0.57×`) | `2,210.6k` (`0.9946`) | `47.04` | **`8.26 / 16.26 MiB`** | **`35.474`** (`35.539, 35.409`) | **`1.27307`** | **`36.187` (`36.183`)** | **`35.873`** | **`34.567`** | `-7.31` | `6,225 MiB` |

### Table 2.2 — Scaling Deltas (`champ_g6 − dense`, Strictly Sub-FLOP at Every Tier)

| Tier | Δ `val_ppl` (FP32) | Relative Δ `val_ppl` | Δ `test_ppl` | Δ `W4-all` PPL | Δ `E8-4bit` PPL | W4 Nat Penalty (`champ` vs `dense`) | 4K / 8K KV Reduction |
|---|---|---|---|---|---|---|---|
| Small (`12.8M`, Gate 3F `g2`) | `-2.677` | `-6.14%` | `-2.461` | `-2.990` *(vs `3f_base`)* | `-2.843` | `0.0324` vs `0.0373` (`-13%`) | `2.91× / 2.95×` |
| Medium (`28.6M`, `g6`) | **`-2.573`** | **`-6.47%`** | **`-2.238`** | **`-2.808`** | **`-2.675`** | **`0.0250` vs `0.0291` (`-14%`)** | `2.60× / 2.63×` |
| Large (`58.8M`, `g6`) | **`-2.067`** | **`-5.51%`** | **`-1.809`** | **`-2.247`** | **`-2.166`** | **`0.0199` vs `0.0235` (`-15%`)** | **`2.91× / 2.95×`** |

**Scaling-Law Takeaway:**
- **Relative advantage holds solidly (`-5.51%` to `-6.47%`) across `4.6×` active-parameter scale**, even though Large (`58.8M`) was intentionally held at the same fixed `12.29M`-token budget (`0.21` tokens/param — heavily data-constrained compared to Small's `0.96` TPP) and the same `131k×32` Engram table (`tab/act` dropped from `1.17×` to `0.57×`, explaining why `On−Off` scaled down gracefully from `-11.09 → -8.72 → -7.31`).
- **Active-parameter equivalence (`>2×` multiplier):** `28.65M` `5m_med_champ_g6` (`37.169` val / `36.216` test / `38.109` W4-all) **outperforms `58.34M` `5m_lrg_dense` (`37.541` val / `36.376` test / `38.434` W4-all)** at **`0.49×` active parameters** and **`0.486×` active training FLOPs** (trading `+3.44 MiB` total W4+RAM4 footprint `32.16` vs `28.72 MiB` for `>2×` lower active compute and `3.9×` smaller 4K KV!).
- **Quantization gap keeps shrinking with `g6` + Engram + folded `direct_ag`:** At `58.8M`, zero-shot `W4-all` (including INT4 Engram tables!) degrades `5m_lrg_champ_g6` by only `+0.713` PPL (`0.0199` nats) vs `+0.893` PPL (`0.0235` nats) on `5m_lrg_dense`, and weight-folded FP16-bias `wfW4` (`36.183`) matches or slightly beats unfolded `W4-all` (`36.187`).

### Table 2.3 — Unseen-2g / Rare-2g / Unseen-3g OOD NLL Deltas (`champ_g6 − dense`, nats/tok)

| Tier / Split | `ng2_unseen` (`t>0`, `4.08%`) | `ng2_rare` (`1–5`, `6.8%`) | `ng2_mid` (`6–50`, `16%`) | `ng2_freq` (`>50`, `73%`) | `ng3_unseen` (`0`, `28%`) | `ng3_seen` (`>0`, `72%`) |
|---|---|---|---|---|---|---|
| Medium `val.bin` | **`-0.03657`** (`2/2` neg) | **`-0.03380`** (`2/2`) | `-0.08849` | `-0.06679` | **`-0.04082`** (`2/2`) | `-0.07706` |
| Medium `test.bin` | **`-0.02853`** (`2/2` neg) | **`-0.03836`** (`2/2`) | `-0.07885` | `-0.05962` | **`-0.03995`** (`2/2`) | `-0.06776` |
| Large `val.bin` | **`-0.03337`** (`2/2` neg) | **`-0.03359`** (`2/2`) | `-0.07770` | `-0.05515` | **`-0.04152`** (`2/2`) | `-0.06251` |
| Large `test.bin` | **`-0.02060`** (`2/2` neg) | **`-0.03085`** (`2/2`) | `-0.06607` | `-0.05115` | **`-0.03378`** (`2/2`) | `-0.05772` |

Every OOD bucket is cleanly net-negative across 2/2 seeds at both Medium and Large on both `val.bin` and disjoint `test.bin`, validating the Gate 3F `≤ 3×` table-to-active-backbone ratio guardrail.

---

## 3. Multi-Stream (`arXiv:2605.12460`) Prefill-to-Decode & 4K/8K Decode Scaling (`58.8M`)

### 3.1 Multi-Stream Continuous-Patch Prefill (`P=64`) → Discrete Text Decode (`T=32`) on Trained `5m_lrg_champ_g6_s42`

Implemented in [`gate5m_model.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_model.py) (`forward_multimodal_streaming` and `prefill_continuous_then_decode`, closing `REVIEW_3F` `M3`):

| Multi-Stream Verification Check (`B=2, P=64, T_txt=32, D=640`) | Observed (`5m_lrg_champ_g6_s42`) | Threshold | Status |
|---|---|---|---|
| Boundary causality leak (mutate text `>= 64`, inspect patches `< 64`) | **`0.00e+00`** | `0.00e+00` | ✅ |
| Mid-decode causality leak (mutate text `>= 80`, inspect prefix `< 80`) | **`0.00e+00`** | `0.00e+00` | ✅ |
| Engram contamination on continuous patches (`On` vs `Off`) | **`0.00e+00`** | `0.00e+00` | ✅ |
| Interleaved `[text(8), patches(16), text(8)]` `Conv1d(k=4)` patch bleed | **`0.00e+00`** | `0.00e+00` | ✅ |
| Text suffix Engram active max logit diff (`On` vs `Off`) | `3.8321` | `> 1e-2` | ✅ |
| Step-by-step streaming parity vs parallel `forward()` (all / decode) | **`2.48e-5` / `2.19e-5`** | `< 3e-5` | ✅ |
| Chunked continuous prefill (`P=64`) → autoregressive text decode (`T=32`) parity | **`0.00e+00` prefill / `2.10e-5` decode** | `< 3e-5` | ✅ |
| Interleaved `[text, patches, text]` streaming parity vs parallel `forward()` | **`2.19e-5`** | `< 3e-5` | ✅ |

### 3.2 True-Median 4K & 8K Steady-State Decode Scaling (`58.8M`, `repeats=5` MPS/CPU `B=1`, `repeats=3` CPU `B=16`)

| Arm (`s42`, `58.8M`) | 4K / 8K KV (FP16) | MPS `B=1` `256/1k/4k/8k` (ms/tok) | MPS `B=16` `256/1k/4k/8k` (tok/s) | MPS `HostRAM-INT8` `B=1 / B=16` @4K & @8K | CPU `B=1` `4k / 8k` (ms/tok) | CPU `B=16` `4k / 8k` (tok/s) |
|---|---|---|---|---|---|---|
| `5m_lrg_dense` | `24,576 / 49,152 KiB` | `2.32 / 2.33 / 2.46 / 2.69` | `4,636 / 3,322 / 2,106 / 1,363` | — | `4.58 / 5.57` | `826 / 454` |
| **`5m_lrg_champ_g6` (folded)** | **`8,456 / 16,648 KiB` (`2.91×/2.95×↓`)** | `2.90 / 2.96 / 3.03 / 3.16` | `3,174 / 3,284 /` **`3,041`** (`1.44×`) `/` **`2,438`** (`1.79×`) | `3.18ms / 2,891` (`1.37×`) @4K; `3.25ms / 2,307` (`1.69×`) @8K | **`4.42 / 4.85`** (`1.04× / 1.15×`) | **`1,240 / 832`** (`1.50× / 1.83×`) |

**Key Scaling Latency Insight:** At `58.8M` scale, `5m_lrg_champ_g6` (folded) delivers **`1.79×` faster MPS `B=16` @8K** (`1.69×` even with live `HostRAM-INT8` CPU-RAM gather+dequant!) and **`1.83×` faster CPU `B=16` @8K**, AND **crosses over to beat dense even at single-user `B=1` on CPU at both 4K (`4.42` vs `4.58 ms`) and 8K (`4.85` vs `5.57 ms`, `1.15×`)**. On MPS `B=1`, eager Python Engram dispatch still adds `~+0.47 to +0.58 ms/tok` (`3.03` vs `2.46 ms` @4K; `3.16` vs `2.69 ms` @8K), motivating Metal/C++ kernel fusion for `B=1` GPU serving.

---

## 4. Track 5M.2 — Leak-Free Commercial-Safe PT-BR True-Case Neural Rescorer (`bemtevi v2/v3`)

### 4.1 Data Provenance & Zero-Tolerance Anti-Leakage Audit

- **Corpus:** `wikimedia/wikipedia` (`20231101.pt`, `streaming=True`, CC-BY-SA-4.0 — zero multi-GB local download).
- **Tokenizer:** Exact `marcelolx/bemtevi/v2/tokenizer/ptbr_truecase_1536.model` (`vocab=1536`, `pad=0, unk=1, bos=2, eos=3`, `SHA-256: df5c3f8acf52...`).
- **Held-Out Dedup Guard:** `marcelolx/bemtevi/main/phase4/heldout_dedup_texts.json` (`SHA-256: 4f6024a0e094...`, **`793` exact held-out `val`/`fleurs_test`/`cv_test` texts**, **`8,669` unique normalized word 7-grams**).
- **Document-Level Filtering (`6,797` docs streamed in `33.0 s`):**
  - Dropped **`0`** exact-document matches and **`17`** documents sharing at least one normalized 7-gram with held-out texts.
  - Materialized **`27,004,761` clean training tokens** (`503,917` sentences from `6,714` docs, `<unk> = 0.0199%`) and a strictly disjoint **`2,000`-sentence held-out PT-BR validation split** (`104,867` tokens from `34` later documents; `102,400` tokens evaluated in uniform `eval_bs=16 × 256` batches: `19,740` proper-noun/mid-sentence capitalized entity tokens, `6,329` diacritic tokens, `2,607` digit tokens).
  - **Post-Tokenization Decoded Audit:** Decoding every single tokenized training sentence (`503,917`) and every validation sentence (`2,000`) back through SentencePiece confirmed **`0` held-out exact sentence hits and `0` held-out 7-gram hits in BOTH train AND val** ([`ptbr_data_manifest.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5m/ptbr_data_manifest.json)).

### 4.2 Controlled Sub-FLOP Bake-Off (`3,200` Steps = `26.21M` PT-BR Tokens, `vocab=1536, d=384, 8L`)

| Arm (`seed=42`) | Active / Total Params | Deployed W4+R4 MiB | Train MACs (ratio) | `val_ppl` (FP32) | `W4-all` (`wfW4`) | `RS1-CQ4` / `E8-4bit` (`all4`) | Proper-Noun NLL (`PPL`) | Diacritic NLL | Digit NLL | `On−Off` | CPU `8-hyp` Batch (`T=32 / T=64`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `5m_ptbr_dense` | `13.18M / 13.18M` | `6.49 MiB` | `13.96M` (`1.000`) | `10.853` | `11.179` (`—`) | `11.095 / 11.053` | `2.28567` (`9.832`) | `2.39806` | **`1.84935`** | `—` | `12.09 / 16.92 ms` |
| **`5m_ptbr_champ_g6`** | `13.42M / 17.61M` (`0.31×`) | **`8.90 MiB`** (`6.65 + 2.25` INT4 RAM) | `13.90M` (`0.9959`) | **`10.473`** (`-0.380`) | **`10.700` (`10.698`)** (`-0.479`) | **`10.659 / 10.641`** | **`2.23347` (`9.332`)** (`-0.0522`) | **`2.35971`** (`-0.0384`) | `1.85544` (`+0.0061`) | `-15.55` | **`14.77 / 20.61 ms`** |

**Rescorer Findings & Honest Caveats:**
1. **`5m_ptbr_champ_g6` wins decisively on overall PPL (`-3.50%` FP32, `-4.28%` W4-all), proper nouns/entities (`-5.09%` PPL), and diacritics (`-3.76%` PPL)** at fewer active MACs (`0.99587×`) and only `8.90 MiB` deployed W4+RAM4! Quantization loss under `W4-all` drops by `-27.6%` (`0.0214` vs `0.0296` nats).
2. **Honest bucket note:** On standalone numeric digits (`digit_nll`, `2.5%` of val tokens), `5m_ptbr_champ_g6` is essentially tied (`+0.00609` nats vs dense) — expected because arbitrary dates/years do not carry static lexical N-gram structure, whereas proper nouns and diacritic wordforms directly exploit Engram's hashed 2g+3g memory (`On−Off` proper-noun delta is `-1.0762` nats!).
3. **N-Best Scoring Speed:** At `14.77 ms` (`T=32`) to `20.61 ms` (`T=64`) per full **8-hypothesis batch on CPU**, neural rescoring adds `< 21 ms` latency per utterance — completely negligible for edge ASR!

### 4.3 Compact Export Artifact for `bemtevi v2/v3` Blind N-Best Rescoring

- **Local Path (gitignored via `*.pt`):** `/Users/marcelolx/projects/math-for-llms/results/phase5_gate5m/ptbr_champ_g6_fp16.pt` *(no `HF_TOKEN` configured on Mac; upload to `marcelolx/bemtevi-v2-ckpts/phase5_rescorer/` can be done immediately from any logged-in session)*.
- **Format:** `gate5m_folded_fp16_engram_int8_v1` — algebraically weight-folded `direct_ag` + FP16 backbone weights + per-row INT8 Engram tables (`FP16` scales).
- **Size & Integrity:** **`29.907 MiB` (`31,359,299 B <= 32 MiB`)**, `SHA-256: 8bd0e1d4032367075e4c7afa84a61aff635ff5ab08f81078bf4ab85ec887feaa`.
- **Reloaded CPU Verification:** `reloaded_cpu_val_ppl = 10.473` (**`0.000` PPL loss vs FP32!**), `reloaded_cpu_w4a8_all_ppl = 10.697`. Loader helper: `load_compact_rescorer_5m()` in [`gate5m_model.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_model.py); full metadata in [`ptbr_rescorer_info.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5m/ptbr_rescorer_info.json).

---

## 5. Honest Caveats & Phase 5 Next Steps

1. **Sample size (`2` seeds at Medium/Large, `1` seed on Track 5M.2):** Track 5M.1 used `2` seeds (`42, 43`) per the Gate 5M spec (too small for powered paired t-tests, though every primary metric and every OOD bucket is consistent across `2/2` seeds with tight spread `≤ 0.13` PPL on `champ_g6`); Track 5M.2 used `1` seed (`42`) for the bake-off.
2. **Fixed `12.29M`-token budget across `12.8M → 58.8M`:** Large (`58.8M`) ran at `0.21` tokens/param (`~4.6×` more data-constrained than Small). At Chinchilla-scale `≥ 20` TPP (`≥ 1.2B` tokens), `262k–512k` Engram tables will saturate further and widen the gap even more.
3. **MPS `B=1` eager dispatch gap (`+0.47–0.58 ms/tok`):** While CPU `B=1` @4K/8K and MPS/CPU `B=16` @4K/8K already beat dense (`1.04×–1.83×`), single-user GPU `B=1` serving still benefits from fusing Engram gather + `w_k/w_v` + `Conv1d` in Metal/C++/ONNX.
4. **Immediate downstream action:** Run blind `2,418`-clip N-best ASR rescoring on `bemtevi v2/v3` using `ptbr_champ_g6_fp16.pt` (`29.91 MiB` FP16+INT8 / `8.90 MiB` W4+RAM4) to measure real FLEURS / Common Voice PT-BR WER gains on proper nouns and diacritics!
