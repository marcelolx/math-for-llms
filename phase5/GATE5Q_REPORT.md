# Phase 5 — Gate 5Q Report: Zero-PyTorch ONNX Runtime CPU Deployment Proof (`11.35 MiB`, `9.45%` Blind WER, `12.65 ms`), `28.6M`-Tier PT-BR Rescorer Scaling Investigation, and Real Permissive Python Code Transfer Proof (`champ_g6` vs Iso-FLOP Dense)

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `torch 2.16.0`, `onnx 1.24.0`, `onnxruntime 1.32.0`, `$0.00` cloud spend)  
**Branch:** `phase5-gate5q` (branched cleanly from `origin/main` containing Gates `5A`, `5M`, `5N`, and `5P`)  
**Pre-Registration:** [`gate5q_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5q_prereg.json) — locked and committed **prior to MPS training** at git commit `d7b825c` (`SHA-256: b08b86a2e848a7bb32f74b7856df5409bca2e424e66b8128a64c296b80a37305`), verified in [`gate5q_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5q_prereg.sha256).  
**Pre-Flight Suite:** [`gate5q_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5q/gate5q_preflight.json).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_5Q.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5Q.md) ([`audit_5q_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5q/audit_5q_cpu.json), **5/5 checks PASS**).

---

## 1. Executive Summary — Hypotheses `H5Q.1` & `H5Q.3` PASS; Honest Diagnostic Rejection of `H5Q.2`

1. **`H5Q.1` PASS — Shippable Zero-PyTorch ONNX Runtime CPU Deployment of `5p_ptbr_15m_100mtok` (`11.351 MiB` Total, `9.447%` Blind WER, `12.65 ms` CPU!):**
   - Exported `results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt` with Gate `3G` zero-byte `rel_fkl` group-128 scales folded cleanly into a real binary `com.microsoft::MatMulNBits` W4A8 ONNX graph (`rescorer_backbone_w4a8.onnx`, **`6.849 MiB`**; single shared packed-INT4 `tok_emb` reused for input embedding unpack AND tied `lm_head`, fused QKVG / Gate+Up / Engram-KV) + pure-NumPy bit-packed INT4 HostRAM Engram table (`rescorer_engram_int4.bin`, **exact `4.500 MiB`** `<= 4.5 MiB`) = **`11.351 MiB` total** (`<= 12.0 MiB`!).
   - Verified in a **strictly zero-PyTorch Python subprocess** (`assert 'torch' not in sys.modules`, `CPUExecutionProvider`):
     - **Log-probability parity (64 real `bemtevi` `K=8` hyps, mean `54.2` tok):** exact W4-FP32act (`acc=1`) vs PyTorch W4-FP32act = **`7.06e-5` nats/tok** (`max = 0.0086` seq logp, proving exact algebraic parity of ONNX graph + NumPy INT4 Engram!); hardware W4A8 (`acc=4`) vs PyTorch `rel_fkl W4-all` = **`0.00369` nats/tok** (`mean = 0.2001`, `max = 0.6379`), with **`0.0` right-padding causality leak**.
     - **Exact Blind 2,418-Clip WER Reproduction (Pure NumPy + ORT CPU, ZERO 4-gram KenLM):** **`9.447%`** 4-split macro mean (**`-1.062 pp` vs `beam8_lm`, `p = 0.0000`**, **`-1.183 pp` vs `beam4_lm`**, **within `-0.006 pp` of Gate 5P's `9.453%`!**), **`8.44%` KP Spoken**, **`8.54%` CV17 Clean (`-1.61 pp` vs `beam4`)**, **`11.66%` CV17 Spoken (`-1.93 pp` vs `beam4`)**, **`28.83%` Proper-Noun Err**, **`25.13%` OOV-10k Err**!
     - **Real CPU Latency (`fleurs_test_clean`, 50 real 8-hyp utterances, mean `54.5` max tok):** **`14.27 ms`** median at `threads=4` (`0.27 ms` NumPy INT4 Engram + `13.92 ms` ORT W4A8) and **`12.65 ms`** median at `threads=6` (`0.26 ms` Engram + `12.33 ms` ORT W4A8) — **`1.50×` faster than PyTorch CPU FP32 (`18.97 ms`)**!
   - Compact bundle retained (gitignored) at `results/phase5_gate5q/onnx_rescorer_v3/` with SHA-256 recorded in [`onnx_rescorer_report.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5q/onnx_rescorer_report.json).

2. **`H5Q.2` HONEST NEGATIVE FINDING — Scaling to `28.6M`-Tier (`5q_ptbr_28m_100mtok`, `16.98 MiB`) Sharpened Formal Written PT-BR PPL (`9.86 → 9.48`) & Punct F1 (`70.54%`), But Regressed Colloquial Spoken `cv_test_spk` (`11.66% → 12.23%`, 4-Mean `9.69%`, `p = 0.0124`):**
   - Trained `5q_ptbr_28m_100mtok` (`d=512, 8L, 8h/2kv, mlp=1536`, `262k×32` Engram → `25.241M` active / `33.630M` total at `vocab=1536`, `16.984 MiB` W4+RAM4) on the **exact same `102.00M` leak-free PT-BR token stream** (`0` exact & `0` 7-gram held-out hits across all `1,961,933` train + `2,000` val sentences).
   - Written-domain PT-BR LM quality improved markedly: FP32 `val_ppl` **`9.481`** (vs `5p_v3` `9.859`, `-0.378`), `rel_fkl W4-all` **`9.632`** (vs `10.034`, `-0.402`), `proper_noun_ppl` **`8.976`** (vs `9.348`), FLEURS-domain `val_clean + val_spk` WER **`7.86%–7.87%`** (vs `7.97%–8.00%`), and blind Punctuation F1 **`70.54%`** (vs `69.91%`).
   - **However**, on blind 2,418-clip spoken ASR rescoring, `5q_ptbr_28m_100mtok` scored **`9.65%` FP32 / `9.65%` RTN W4 / `9.69%` `rel_fkl W4-all`** (`+0.19` to `+0.23 pp` worse than `5p_v3`, `p = 0.0124–0.0442`), with **virtually the entire regression concentrated on colloquial `cv_test_spk` (`12.23%` vs `11.66%`, `+0.57 pp`)**, while FLEURS remained nearly tied (`8.31%` vs `8.24%`, `9.35%` vs `9.32%`).
   - **2-Model Ensemble (`5p_15m + 5q_28m`):** `9.49%` FP32 (all-time best `28.46%` Proper-Noun Err, `70.75%` Punct F1, `14.53%` TC WER) / `9.51%` `rel_fkl W4-all` (`p = 0.337` vs `5p_v3`).
   - **Actionable Discovery:** Doubling parameters on a 90% formal-written corpus (`60%` Wikipedia + `30%` FineWeb-2) sharpens formal-prose likelihoods and over-penalizes casual spoken Portuguese. **`5p_ptbr_15m_100mtok` (`11.35 MiB` ONNX W4A8, `9.45%`, `12.65 ms`) remains the promoted `bemtevi` champion**, and the clear next lever to push below `9.0%` 4-mean / `8.0%` CV17 is **spoken-domain PT-BR transcript diversity**, not larger capacity on Wikipedia. Per pre-registration, `5q_ptbr_28m_100mtok` is **not promoted**.

3. **`H5Q.3` PASS — "20W Brain" Core v2 (`champ_g6`) Transfers Cleanly to Real Permissive Python Code (`0.9718×` Sub-FLOP, `-4.22%` to `-4.56%` `code_test` PPL, `-11.8%` at `4×` Long-File Extrapolation!):**
   - Streamed strictly permissive Python code from `codeparrot/codeparrot-clean` (`MIT` / `Apache-2.0` / `BSD-2-Clause` / `BSD-3-Clause` ONLY, `autogenerated=False`, global content-hash dedup, deterministic repo-level split: **`0` repo overlap & `0` file-hash overlap** across `15.00M` train / `262,037` `code_val` / `261,434` `code_test` tokens), with a clean `8192`-vocab ByteLevel BPE trained strictly on train files only.
   - Across `2` seeds (`42, 43`, `1,500` st = `12.29M` tok, `seq_len=512`), sub-FLOP **`5q_code_champ_g6`** (`12.82M` active, `0.97182×` total MACs / `0.96347×` non-head MACs) **beats `5q_code_dense` (`12.59M` Full-RoPE) on EVERY quantization regime, EVERY token category, and EVERY context length**:
     - Disjoint `code_test` (`T=512`): FP32 **`9.171`** vs `9.575` (**`-4.22%`**, BPB `0.9203` vs `0.9382`), RTN `W4-all` **`9.484`** vs `9.937` (**`-4.56%`** — quantized `champ_g6` beats Dense FP32!), `rel_fkl W4-all` **`9.369`** vs `9.792` (**`-4.32%`**), `E8-4bit` **`9.349`** vs `9.777` (**`-4.38%`**).
     - **Python `tokenize`-Aligned NLL Breakdown (`champ_g6 − dense`):** Gains concentrate **21× more heavily on `identifier` (`-0.05878` nats/tok) and `literal_comment` (`-0.05732`)** than `keyword` (`-0.00277`), with `Engram-On − Engram-Off = -2.042` test PPL (`-0.2029` nats on `identifier`, `-0.2626` on `literal_comment`).
     - **`T=512 → 1024 (2×) → 2048 (4×)` Long-File Python Extrapolation:** Full-RoPE `5q_code_dense` degrades beyond `2×` (`8.870 → 8.974`, `1024–2048` bin `8.784`), whereas `2:1 SWA64-RoPE + Global-NoPE` `5q_code_champ_g6` improves monotonically (`8.290 →` **`7.917`**, `1024–2048` bin **`7.320`**, **`-1.057` PPL / `-11.8%` overall** and **`-1.464` PPL / `-16.7%` in the `1024–2048` tail!**).

---

## 2. Track 5Q.1 — Real Zero-PyTorch ONNX Runtime CPU Deployment (`5p_ptbr_15m_100mtok`)

### 2.1 Bundle Layout, Sizes & SHA-256 Provenance (`results/phase5_gate5q/onnx_rescorer_v3/`, gitignored)

| Artifact | Format | Exact Bytes | Size (MiB) | SHA-256 |
|---|---|---:|---:|---|
| `rescorer_backbone_w4a8.onnx` | Binary `com.microsoft::MatMulNBits` W4A8 (`block_size=128`, `acc=4`, shared packed `tok_emb`) | `7,181,781` | **`6.8491`** | `bbc6fdca1ba8d52a9730e18697281037fcf144afa7231d42bfcadb58a862d1b6` |
| `rescorer_engram_int4.bin` | Bit-packed INT4 (`262,144 × 16 B` nibbles + `262,144 × 2 B` FP16 scales) | `4,718,592` | **`4.5000`** *(≤ 4.5)* | `70a15f899d6660a596f615b7fea5b146e451a15e67c580a9b50588faf885d154` |
| `rescorer_engram_meta.json` | Hash multipliers, offsets, layout metadata | `1,605` | `0.0015` | `edf029fd8f2aae94cd925b90ee1fe17a6f212d30cfa96e7d69d68fc3687e7d19` |
| **Total Deployable Bundle** | **Zero-PyTorch Pure NumPy + ORT CPU** | **`11,901,978`** | **`11.3507`** *(≤ 12.0)* | Verified in [`onnx_rescorer_report.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5q/onnx_rescorer_report.json) |

### 2.2 Parity, Blind 2,418-Clip WER Reproduction, and Real CPU Latency (Zero PyTorch)

- **Log-Probability Parity (64 real `bemtevi` `K=8` hyps, mean `54.17` scored tokens/hyp):**
  - `ONNX W4-FP32act (acc=1)` vs `PyTorch rel_fkl W4-FP32act`: `max_abs_diff = 0.008606` seq logp, `mean_abs_diff = 0.003827` (**`7.06e-5` nats/tok**) — proves exact graph & bit-packed Engram equivalence.
  - `ONNX W4A8 (acc=4)` vs `PyTorch rel_fkl W4-all (A8)`: `max_abs_diff = 0.63791` seq logp, `mean_abs_diff = 0.20012` (**`0.00369` nats/tok**).
  - Right-padding causality leak: **`0.0`** across all 16 tested hypotheses.
  - Subprocess isolation check: `assert "torch" not in sys.modules` → **`True`** (`CPUExecutionProvider`).

| Runtime / Precision | Deployed MiB | CPU `t=4` Median (`p90`) | CPU `t=6` Median (`p90`) | **4-Mean Std WER** (Δ B8 `p` / Δ B4) | **KP Spoken** | `fleurs_c` / `fleurs_s` | `cv17_c` / `cv17_s` | Prop / OOV Err |
|---|---:|---:|---:|---|---|---|---|---|
| `5p_v3` PyTorch `rel_fkl W4-all` *(5P ref)* | `11.15` *(est)* | `18.97 ms` *(FP32)* | — | `9.453%` (`-1.06pp, p=0.0000` / `-1.18pp`) | `8.45%` | `8.24% / 9.32%` | `8.59% / 11.66%` | `28.81% / 25.09%` |
| **`5p_v3` Zero-PyTorch ONNX W4A8 (`acc=4`)** | **`11.351`** | **`14.27 ms`** (`20.94`) | **`12.65 ms`** (`18.22`) | **`9.447%`** (`-1.06pp, p=0.0000` / **`-1.18pp`**) | **`8.44%`** | **`8.25% / 9.34%`** | **`8.54% / 11.66%`** | `28.83% / 25.13%` |
| `5p_v3` Zero-PyTorch ONNX W4-FP32act (`acc=1`) | `11.351` | `32.28 ms` (`47.88`) | `23.88 ms` (`34.63`) | `9.470%` (`-1.04pp, p=0.0000` / `-1.16pp`) | `8.46%` | `8.25% / 9.34%` | `8.64% / 11.66%` | `28.81% / 25.11%` |

*(Latency breakdown for `ONNX W4A8` at `threads=6`: `0.257 ms` pure-NumPy bit-packed INT4 Engram gather+dequant + `12.332 ms` ORT `MatMulNBits` W4A8 backbone = **`12.654 ms`** total end-to-end including SentencePiece tokenization and log-softmax!)*

---

## 3. Track 5Q.2 — `28.6M`-Tier PT-BR Rescorer Scaling Investigation (`5q_ptbr_28m_100mtok`)

### 3.1 Clean PT-BR Validation PPL & PTQ Comparison (`100.01M` Leak-Free Tokens)

| Model (`100.01M` tok, exact same stream, `0/0` held-out hits) | Active / Total (`vocab=1536`) | W4+R4 MiB | FP32 `val_ppl` (`prop_ppl`) | RTN `W4-all` (`prop_ppl`) | **`rel_fkl W4-all`** (`prop_ppl`) | `E8-4bit` | `Engram On − Off` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `5p_ptbr_15m_100mtok` (`d=384, 8L`, s43) | `13.42M / 21.81M` | `11.151` | `9.859` (`9.348`) | `10.112` | `10.034` | `10.025` | `-26.57` PPL |
| **`5q_ptbr_28m_100mtok`** (`d=512, 8L`, s44) | `25.24M / 33.63M` | `16.984` | **`9.481`** (**`8.976`**) | **`9.715`** (`9.187`) | **`9.632`** (**`9.145`**) | **`9.626`** | **`-30.02`** PPL |

### 3.2 Blind 2,418-Clip ASR Rescoring & Paired 10,000-Resample Cluster Bootstraps vs `5p_v3`

| System (`val_clean + val_spk` Tuned Only) | Deployed W4+R4 | Val Mean WER | CPU `8-hyp` Med | **4-Mean Std WER** (Δ B8 / Δ `5p_v3` `p`) | **KP Spoken** | `fleurs_c` / `fleurs_s` | `cv17_c` / `cv17_s` | TC WER / Punct F1 | Prop / OOV Err |
|---|---:|---:|---:|---|---|---|---|---|---|
| `mckp75_beam8_lm` (4-gram ref) | `5.1 MiB` | — | — | `10.51%` *(ref)* | `9.50%` | `8.79% / 9.88%` | `9.84% / 13.53%` | `15.58% / 69.19%` | `31.00% / 28.28%` |
| **`5p_v3` `rel_fkl W4-all` Pure (ONNX)** | **`11.35 MiB`** | `8.00%` | **`12.65 ms`** | **`9.45%`** (`-1.06pp` / *champ*) | **`8.44%`** | **`8.25% / 9.34%`** | **`8.54% / 11.66%`** | `14.69% / 69.81%` | `28.83% / 25.13%` |
| `5q_28m` FP32 Pure | `16.98 MiB` | **`7.86%`** | `23.66 ms` *(PT)* | `9.65%` (`-0.86pp` / `+0.19pp, p=0.0442`) | `8.65%` | `8.27% / 9.31%` | `8.80% / 12.23%` | `14.74% / 70.25%` | `29.39% / 26.08%` |
| `5q_28m` RTN `W4-all` Pure | `16.98 MiB` | **`7.86%`** | `23.66 ms` *(PT)* | `9.65%` (`-0.86pp` / `+0.20pp, p=0.0364`) | `8.64%` | `8.35% / 9.37%` | `8.59% / 12.29%` | `14.74% / 70.43%` | `30.35% / 25.83%` |
| `5q_28m` `rel_fkl W4-all` Pure | `16.98 MiB` | `7.87%` | `23.66 ms` *(PT)* | `9.69%` (`-0.83pp` / `+0.23pp, p=0.0124`) | `8.68%` | `8.31% / 9.35%` | `8.85% / 12.23%` | `14.74% / 70.54%` | `30.39% / 26.13%` |
| `Ensemble (5p_15m + 5q_28m)` FP32 Pure | `28.14 MiB` | `7.87%` | `~42.6 ms` | `9.50%` (`-1.02pp` / `+0.03pp, p=0.7638`) | `8.49%` | `8.26% / 9.36%` | `8.54% / 11.82%` | **`14.53% / 70.75%`** | **`28.46%`** `/ 25.54%` |
| `Ensemble (5p_15m + 5q_28m)` `rel_fkl` Pure | `28.14 MiB` | `7.89%` | `~42.6 ms` | `9.51%` (`-1.00pp` / `+0.06pp, p=0.3372`) | `8.50%` | `8.28% / 9.41%` | `8.64% / 11.71%` | **`14.51%`** `/ 70.55%` | `28.83% / 25.51%` |

**Diagnosis:** Scaling capacity `1.88×` on the same 90% formal-written corpus (`60%` Wikipedia + `30%` FineWeb-2) improved written PPL (`9.86 → 9.48`), FLEURS-like val WER (`8.00% → 7.87%`), and blind Punctuation F1 (`69.91% → 70.54%`), while causing slight formal-prose over-sharpening on colloquial `cv_test_spk` (`11.66% → 12.23%`). Per pre-registration (`p < 0.05` improvement gate), `5q_ptbr_28m_100mtok` is **not promoted**.

---

## 4. Track 5Q.3 — Real Permissive Python Code Transfer Proof (`champ_g6` vs Iso-FLOP Dense)

### 4.1 Strictly Permissive, Zero-Overlap Python Dataset (`codeparrot/codeparrot-clean`, `streaming=True`)

- **Licenses kept:** `apache-2.0` (`2,707` files), `mit` (`2,204`), `bsd-3-clause` (`2,050`), `bsd-2-clause` (`209`); `5,418` non-permissive files skipped; `0` autogenerated files.
- **Zero-overlap repo-level partition:** `code_train` (`6,895` files / `5,594` repos / `15.00M` tok), `code_val` (`138` files / `110` repos / `262,037` tok), `code_test` (`137` files / `115` repos / `261,434` tok) — verified **`0` repo overlap & `0` file-hash overlap** across all 3 split pairs.
- **Tokenizer:** Clean `8192`-vocab ByteLevel BPE trained strictly on `code_train[:3500]` only (`SHA-256: 2ef3de6a...`).

### 4.2 Controlled 2-Seed (`42, 43`) `T=512` Quantization & Transfer Results (`12.29M` tok/run)

| Arm (`d=384, 6L, T=512`, 2-seed mean) | Active / Total | Train MAC Ratio | W4+R4 MiB | Split | **FP32 PPL** (`bpb`) | **`W4-all`** (`wfW4`) | **`rel_fkl W4`** (0 extra B) | **`E8-4bit`** | `Engram On − Off` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `5q_code_dense` (Full-RoPE) | `12.59M / 12.59M` | `1.0000` | `6.20` | `code_val` | `9.931` | `10.325` | `10.163` | `10.143` | — |
| | | | | `code_test` | `9.575` (`0.9382`) | `9.937` | `9.792` | `9.777` | — |
| **`5q_code_champ_g6`** (`2:1 SWA64+NoPE + g6 + direct_ag + Engram`) | `12.82M / 29.60M` | **`0.9718`** *(sub-FLOP!)* | `15.35` | `code_val` | **`9.594`** (`-3.39%`) | **`9.913`** (`9.907`, `-3.99%`) | **`9.791`** (`-3.67%`) | **`9.792`** (`-3.46%`) | **`-2.134` PPL** |
| | | | | `code_test` | **`9.171`** (`0.9203`, **`-4.22%`**) | **`9.484`** (`9.478`, **`-4.56%`**) | **`9.369`** (**`-4.32%`**) | **`9.349`** (**`-4.38%`**) | **`-2.042` PPL** |

*(Per-seed `code_test` FP32: Dense `9.663 / 9.487` vs `champ_g6` **`9.275 / 9.066`**; both quantized `champ_g6` `W4-all`, `rel_fkl W4`, and `E8-4bit` beat full-precision `5q_code_dense` FP32 on BOTH `code_val` and `code_test`!)*

### 4.3 Python `tokenize`-Aligned Category NLL Breakdown & `T=512 → 2048` (`4×`) Long-File Extrapolation (`code_test`)

| Python Token Category (`code_test` tokens) | `5q_code_dense` NLL | **`5q_code_champ_g6` NLL** | **`champ − dense` Δ NLL** | **`Engram On − Off` Δ NLL** |
|---|---:|---:|---:|---:|
| **`identifier`** (`78,793` tok) | `2.51518` | **`2.45640`** | **`-0.05878`** *(21× keyword Δ!)* | **`-0.20290`** |
| **`literal_comment`** (`104,880` tok) | `2.99404` | **`2.93672`** | **`-0.05732`** | **`-0.26255`** |
| `indent_ws` (`20,301` tok) | `1.04628` | **`1.03646`** | `-0.00982` | `-0.12148` |
| `operator_punct` (`49,267` tok) | `0.89352` | **`0.88536`** | `-0.00816` | `-0.11466` |
| `keyword` (`8,072` tok) | `1.59420` | **`1.59143`** | `-0.00277` | `-0.10646` |

| Long-File Extrapolation (`code_test`, 2-seed mean) | `T=512` (1× ID) | `T=1024` (2×) (`0–512` / `512–1024`) | **`T=2048` (4×)** (`0–512` / `512–1024` / **`1024–2048`**) |
|---|---:|---|---|
| `5q_code_dense` (Full-RoPE) | `9.516` | `8.870` (`9.562` / `8.229`) | `8.974` *(degrades!)* (`10.097` / `8.327` / **`8.784`**) |
| **`5q_code_champ_g6`** (`2:1 SWA64-RoPE + Global-NoPE`) | **`9.120`** (`-0.396`) | **`8.290`** (`-0.580`, `9.150` / **`7.511`**) | **`7.917`** (**`-1.057`, `-11.8%`!**, `9.629` / `7.614` / **`7.320`, `-16.7%`!**) |

---

## 5. Production Takeaways & Disk Hygiene

1. **Ready-to-Ship Zero-PyTorch Edge Artifact for `bemtevi`:** `results/phase5_gate5q/onnx_rescorer_v3/` (`rescorer_backbone_w4a8.onnx` `6.849 MiB` + `rescorer_engram_int4.bin` `4.500 MiB` = **`11.351 MiB` total**, gitignored) reproduces **`9.447%`** blind 4-split WER in pure NumPy + ONNX Runtime CPU at **`12.65 ms`** median per 8-hyp utterance (`threads=6`) with zero PyTorch dependency.
2. **Next Lever for `< 9.0%` PT-BR WER:** Track 5Q.2 proves the bottleneck is **not** backbone width on formal Wikipedia prose — future PT-BR v4 work should keep the lean `11.35 MiB` architecture and add **spoken-domain conversational PT-BR transcripts** (podcasts, subtitles, conversational corpora).
3. **"20W Brain" Core v2 Generalizes Beyond Prose:** Track 5Q.3 proves sub-FLOP `champ_g6` transfers directly to permissive Python code with stronger quantization resilience, targeted `identifier`/`literal` Engram lookup gains, and monotonic `4×` long-file extrapolation (`-11.8%` vs Full-RoPE Dense at `T=2048`).
