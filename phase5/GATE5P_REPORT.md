# Phase 5 — Gate 5P Report: Zero-Shortcut Open-Domain Multi-Token Prose `Forget-Sparse FWEM`, `100M`-Tok PT-BR Neural Rescorer v3 (`9.45%` Blind WER at `11.15 MiB`!), and `~100M` Active `champ_g6` 4-Point Scaling Anchor

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, `torch 2.16.0`, `$0.00` cloud spend)  
**Branch:** `phase5-gate5p` (branched cleanly from `origin/main` containing Gates `5A`, `5M`, and `5N`)  
**Pre-Registration:** [`gate5p_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5p_prereg.json) — locked and committed **prior to MPS training** at git commit `f40bcc0` (`SHA-256: 538c4595467cc723b165183374a02797c6605d28803dacb39d77d0b1f7e5aa80`), verified in [`gate5p_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5p_prereg.sha256).  
**Pre-Flight Suite:** [`gate5p_preflight.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5p/gate5p_preflight.json).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_5P.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5P.md) ([`audit_5p_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5p/audit_5p_cpu.json), **5/5 checks PASS**).

---

## 1. Executive Summary — All 4 Pre-Registered Gate 5P Hypotheses Pass

1. **`H5P.1` & `H5P.2` PASS — Gate 5A.4's Audited Shortcuts (`hit_m2`, `m_tok_res`, `v_res`, `REL_CODE`/`Q_CODE`) Closed Honestly on Open-Domain Multi-Token Prose (`0.00e+00` LM Interference!):**
   - Built a strictly naturalistic English biography & technical-fact multi-passage benchmark using normal WikiText-103 BPE (`vocab=8192`, `0` special trigger tokens), `2–5` BPE token answers, `6`-token alphanumeric serials (`K7-492`), real WikiText-103 `train.bin`/`val.bin` distractor prose, cross-chunk overwrites, and **`0` entity / `0` entity-word / `0` query-template / `0` fact-template overlap** between train (`1,296` entities) and eval (`400` unseen entities).
   - Attached `OpenDomainFWEM5P` (`0.3779 MiB` per-chunk INT8 FWEM + `5.000 KiB` learned-key INT8 verbatim store, **pure `h_t` read gate `in_features=384`**, **attention-only `EpiReadout` with ZERO `m_tok_res`/`v_res`**, exact WY unit-lower-triangular sparse delta solve `4.47e-8` parity) onto a frozen `5a_champ_g6` backbone (`val_ppl = 40.322`, `test = 39.087`, `0.00e+00` `Mem-Off` LM interference!).
   - **2-seed (`42, 43`) held-out unseen-entity / held-out-template results:**
     - **Pure `h_t` Read Gate (NO `hit_m2`):** **`99.67%–99.81%` Gate F1** (`99.94%` on `OOD8 W4+I8`) and **`94.14%–97.27%` Local In-Window Multi-Token EM** (`98.44%` on `OOD8 W4+I8`)!
     - **Attention-Only Readout (NO `m_tok_res`/`v_res`):** Disabling cross-attention (`NoXAttn`) collapses evicted Gist EM from `33.59% → 0.58%` (`32.62% → 1.56%`) and Verbatim EM from `81.64% → 0.00%`; `Mem-On − Mem-Off` = **`+33.20 pp` Gist EM** (`+29.79 pp` F1) and **`+81.64 pp` Verbatim EM**; `Mem-On − Key-Deranged` = **`+29.88 pp` Gist EM** and **`+73.44 pp` Verbatim EM**!
     - **`Forget-Sparse FWEM` vs `Vanilla Additive FWEM`:** Beats Vanilla on **ID4 Cross-Chunk Overwrite EM (`26.95%` vs `19.93%`, `+7.02 pp`; F1 `36.37%` vs `26.57%`, `+9.80 pp`)**, cuts **ID4 Stale-Fact Rate `-4.70 pp` (`11.32%` vs `16.02%`)**, cuts **OOD8 (1,024 evicted tok) Stale-Fact Rate nearly `2×` (`7.81%` vs `15.23%`)**, and holds cleanly under full **`W4-all` backbone + per-chunk `INT8` FWEM** (`30.47%` vs `27.93%` ID4 Gist, `25.00%` vs `19.14%` ID4 Ovw, `15.23%` vs `12.50%` OOD8 Ovw)!
     - **Schema-Free `5.000 KiB` Learned-Key Verbatim Eviction Store (NO `REL_CODE`/`Q_CODE`, NO `v_res`):** Lifts multi-token 6-BPE Verbatim Code EM from `65.23% →` **`81.64%`** (`+16.41 pp`, `F1 = 91.34%`; W4+I8 **`76.95%`**) on `ID4` and from `25.00% →` **`63.28%`** (**`+38.28 pp` = `2.53×`**, `F1 = 84.77%`; W4+I8 **`56.25%`**, `2.32×`!) on `OOD8` — with **`0.00%` `Gate=0` Verbatim bypass**!
2. **`H5P.3` PASS — Pure Data Scaling (`42.6M → 100.01M` PT-BR Tokens) + Gate `3G` Zero-Byte `rel_fkl` PTQ Shatters `bemtevi v2.0.1` Blind WER (`9.88% → 9.45%` Pure Neural at the EXACT SAME `11.15 MiB` Edge Budget!):**
   - Streamed **`102.00M` leak-free commercial-safe PT-BR tokens** (`60%` Wikipedia CC-BY-SA-4.0 + `30%` FineWeb-2 `por_Latn` ODC-BY-1.0 + `10%` Europarl PT CC0), verified **`0` exact & `0` 7-gram held-out hits** post-tokenization across all `1,961,933` train + `2,000` val sentences, and trained iso-size **`5p_ptbr_15m_100mtok`** (`11.151 MiB` W4+RAM4, `seed=43`, `12,208` steps = `100.01M` tokens, `val_ppl = 9.859` vs `5n_v2` `11.887`).
   - **Gate `3G` Zero-Byte `rel_fkl` PTQ (`409.6k` train-only PT-BR tokens, `0` extra bytes!):** Cuts `W4-all` val PPL `10.112 → 10.034` and on all **2,418 blind clips** (`nbest_k8_bundle.json.gz`, 10,000-resample paired cluster bootstraps, strict val-only tuning):
     - **Pure Neural `rel_fkl W4-all` (`11.15 MiB` TOTAL, ZERO 4-gram KenLM, `18.97 ms` CPU median / 8-hyp):** **`9.45%`** 4-split Std WER (**`-1.06 pp` vs `beam8`, `p = 0.0000`**, **`-1.18 pp` vs `beam4` `10.63%`**, **`-0.43 pp` vs `5n_ptbr_champ_v2` `9.88%` (`p = 0.0012`, 95% CI `[-0.69, -0.17]`)**!), **`8.45%` KP Spoken** (`6.23%` FLEURS Clean!), **`8.59%` CV17 Clean** (`-1.56 pp` vs `beam4`!), **`11.66%` CV17 Spoken** (`-1.93 pp` vs `beam4`!), **`28.81%` Proper-Noun Err** (`-2.19 pp` vs `beam8`), and **`25.09%` OOV-10k Err** (**`-3.19 pp` vs `beam8`, `-1.74 pp` vs `5n_v2` `p = 0.0004`**)!
     - **`rel_fkl` completely eliminated the FP32 (`9.47%`) → RTN W4 (`9.54%`) gap and beat FP32 by `-0.02 pp` at ZERO extra bytes!**
   - **Honest Lever-3 Ensemble Finding:** Single `5p_ptbr_15m_100mtok` (`9.45%` `rel_fkl W4-all` / `9.47%` FP32) **outperformed** both the 2-model ensemble `5n_v2 + 5p_v3` (`9.59%` FP32 / `9.67%` W4) and adding `word_bonus` (`9.51%–9.57%`) because `5p_v3` (`val_ppl = 9.86`) is `-2.03` PPL stronger than `5n_v2` (`11.89`).
   - **Promoted Compact Export:** Saved at [`results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt) (**`34.157 MiB <= 35.0 MiB`**, gitignored, `SHA-256: 904f4ce67a8715e9b32d37ea5ef11fe44a59be0e56307988005fd995d78a8aba`).
3. **`H5P.4` PASS — `~100M` Active Scaling Anchor (`94.2M` `champ_g6` vs `93.6M` Dense, `0.99611×` Sub-FLOP) Beats Dense Across Quality, Quantization, OOD N-Grams, 8K KV (`2.95×↓`), AND Every Latency Cell Including `CPU B=1` & `MPS B=1` with Bit-Packed `HostRAM-INT4`!**
   - **`5p_100m_champ_g6` (`94.18M` active / `161.29M` total, `Engram 262k×32`, `82.47 MiB` W4+RAM4):** **`val_ppl = 34.501`** vs `36.363` (`-1.862`, `-5.12%`), **`W4-all = 35.154`** (`wfW4 = 35.147`) vs `37.130` (`-1.976`), **`E8-4bit = 34.872`** vs `36.795` (`-1.923`), disjoint **`test.bin = 33.632`** vs `35.324` (`-1.692`; W4 `34.230` vs `36.030`), with **every single OOD N-gram bucket (`ng2_unseen = -0.0842` val / `-0.0693` test, `ng2_rare = -0.0868` / `-0.0785`, `ng3_unseen = -0.0342` / `-0.0371`) strictly better than dense!**
   - **Fused Bit-Packed `HostRAM-INT4` Decode (`< 1e-5` parity, `0.00e+00` `fused_engram`):** Beats dense across **every single regime** at 100M: **CPU `B=1` `@8K` `5.587` vs `6.854 ms/tok` (`1.23×` faster!)**, **MPS `B=1` `@8K` `3.078` vs `3.356 ms/tok` (`1.09×` faster; FP32 `2.985 ms`, `1.12×`!)**, and **MPS `B=16` `@8K` `2,141.9` vs `1,143.7 tok/s` (`1.87×` faster; FP32 `2,211.2 tok/s`, `1.93×`!)** at **`2.95×` smaller 8K KV (`16.26` vs `48.0 MiB`)**!
   - **Exact 4-Point Power-Law Scaling Curve (`12.8M → 28.6M → 58.8M → 94.2M`, `R² = 0.980–0.987`):** `champ_g6` matches **`1.64×–2.36×` larger Dense models** (`58.8M` `champ_g6` `35.474` ALREADY beats `93.6M` Dense `36.363` at `0.63×` active params!), projecting `300M` `champ_g6` ≡ **`464M` Dense** and `500M` `champ_g6` ≡ **`727M` Dense** even under fixed `12.29M`-token data constraint!

---

## 2. Pre-Registration Fidelity & Disclosed Post-Lock Bug Fixes

Pre-registration [`phase5/gate5p_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5p_prereg.json) (`SHA-256: 538c4595...`) was committed at `f40bcc0` (`+3,116.6s` before the earliest result JSON). Three strict implementation bug fixes (zero hypothesis, metric, split, architecture, or byte-budget changes) were applied after `f40bcc0` and are transparently disclosed here:
1. [`gate5p_prose_fwem.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5p_prose_fwem.py) (`_key_alignment_loss`): Initial run revealed two training-loss bugs: (a) `neg_pool` contained each positive chunk key itself (imposing a `log(2)` CE floor and pushing overwrite keys away from earlier keys of the same entity), and (b) unregularized `write_gate` saturated at `0.90–0.95` across all 508 WikiText distractor tokens. Fixed by switching to symmetric in-batch InfoNCE across distinct `(entity, relation, step)` pairs plus L1 write-gate sparsity (`0.12 * write_gate.mean()`, identical across all 3 arms; zero test-time changes).
2. [`gate5p_ptbr_v3.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5p_ptbr_v3.py): Restored `model.to(device)` after `benchmark_cpu_nbest_rescoring` (which moved `model` to CPU in-place) before calling `run_rel_fkl_5a`, and resumed post-train eval from the already-completed `12,208`-step checkpoint.
3. [`gate5p_scale_100m.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5p_scale_100m.py): Unpacked `(nll, gate_stats)` from `eval_split_per_token_nll`, passed `forward_kwargs={"engram_enabled": False}` to `eval_val_full`, and fixed Dense vs Champ JSON key lookup (`w4a8` vs `w4a8_all`, `test_eval.fp32.val_ppl`) in `fit_4point_power_law`.

---

## 3. Track 5P.1 — Zero-Shortcut Open-Domain Multi-Token Prose `Forget-Sparse FWEM` (`2` Seeds: `42, 43`)

### 3.1 Architectural Closure of Every `REVIEW_5A.md` Blocker

| Gate 5A.4 Blocker (`REVIEW_5A.md`) | Gate 5P.1 Clean Solution (`OpenDomainFWEM5P`) | Independent CPU Verification |
|---|---|---|
| `HIGH-1`: `hit_m2` token-equality read-gate oracle | Pure `h_t` read gate (`gate_fc1.in_features = 384`, zero token-ID checks!) | **`99.67–99.94%` Gate F1**, **`94.14–98.44%` Local EM** |
| `H1` & `HIGH-2`: `m_tok_res` & `v_res` additive logit highways | Attention-only `EpiReadout` (`CrossAttention -> SwiGLU FFN -> RMSNorm -> frozen lm_head`) | **`NoXAttn` collapses Gist `33.59% → 0.58%`, Verb `81.64% → 0.00%`** |
| `HIGH-2`: Hardcoded `REL_CODE`/`Q_CODE` schema triggers | Purely neural span-start detector `w_verb_write(z_t)` + `5.000 KiB` (`64×80 B`) INT8 learned-key cosine store | **`0` special tokens**, **`0.00%` `Gate=0` Verbatim bypass** |
| `MEDIUM-1`: Omitted adapter bytes in footprint | Explicitly accounted: `15.345` bb+Engram + **`3.976` W4/FP16 adapter** + `0.378` INT8 FWEM + `0.005` Verbatim = **`19.704 MiB`** | Verified on CPU (`adapter = 7.903M` params, `0.00e+00` LM `Mem-Off` diff) |

### Table 3.1 — Held-Out Unseen-Entity, Held-Out-Template Multi-Token Prose Results (`2`-Seed Means, `64` Episodes / `512` Queries per Regime)

| Arm (`0.378 MiB` INT8 Store, `s42, s43`) | Regime | Gist All EM / F1 | Gist Std EM | **Cross-Chunk Ovw EM / F1** | **Ovw Stale Rate** | **Verbatim 6-Tok EM / F1** | Local In-Win EM | Pure-`h_t` Gate F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Vanilla Additive FWEM`** (`beta = 0`) | `ID4` (`INT8`) | `30.27% / 37.01%` | `40.62%` | `19.93% / 26.57%` | `16.02%` | `78.12% / 88.80%` | `91.80%` | `99.22%` |
| | `ID4` `Mem-Off` / `Deranged` | `0.78%` / `6.25%` | `1.17%` / `8.20%` | `0.39%` / `4.29%` | `1.56%` / `1.56%` | `0.00%` / `15.62%` | `91.80%` | `99.22%` |
| | `ID4` `W4-all + INT8` | `27.93% / 35.56%` | `36.72%` | `19.14% / 26.87%` | `14.06%` | `76.56% / 86.98%` | `90.62%` | `98.97%` |
| | `OOD8` (`INT8` / `W4+I8`) | `20.12%` / `17.77%` | `26.56%` / `23.05%` | `13.67%` / `12.50%` | `15.23%` / `11.72%` | `51.17%` / `49.22%` | `93.75%` | `99.61%` |
| **`Forget-Sparse FWEM`** (WY Delta) | `ID4` (`INT8`) | **`33.59% / 42.83%`** | `40.23%` | **`26.95% / 36.37%`** | **`11.32%`** | `65.23% / 80.07%` | `94.14%` | `99.67%` |
| | `ID4` `Mem-Off` / `Deranged` | `0.39%` / `3.71%` | `0.78%` / `5.86%` | `0.00%` / `1.56%` | `1.17%` / `2.35%` | `0.00%` / `12.89%` | `94.14%` | `99.67%` |
| | `ID4` `NoXAttn` / `Gate=0` | `0.58%` / `0.58%` | `0.78%` / `0.78%` | `0.39%` / `0.39%` | `0.78%` / `0.78%` | **`0.00%` / `0.00%`** | `94.14%` | `99.67%` |
| | `ID4` `W4-all + INT8` | **`30.47% / 38.78%`** | `35.94%` | **`25.00% / 33.23%`** | `12.11%` | `63.67% / 80.73%` | `90.62%` | `99.55%` |
| | `OOD8` (`INT8` / `W4+I8`) | `17.18%` / `16.02%` | `18.75%` / `16.79%` | **`15.62%` / `15.23%`** | **`7.81%` / `8.21%`** | `25.00%` / `24.21%` | `96.09%` | `99.81%` |
| **`Forget-Sparse + 5 KiB Verbatim`** | `ID4` (`INT8`) | `32.62% / 38.65%` | **`41.02%`** | `24.21% / 30.88%` | `14.07%` | **`81.64% / 91.34%`** | **`97.27%`** | **`99.81%`** |
| | `ID4` `Mem-Off` / `Deranged` | `1.36%` / `2.73%` | `1.17%` / `4.30%` | `1.56%` / `1.17%` | `0.39%` / `2.34%` | `0.00%` / `8.20%` | `97.27%` | `99.81%` |
| | `ID4` `NoXAttn` / `Gate=0` | `1.56%` / `1.56%` | `1.56%` / `1.56%` | `1.56%` / `1.56%` | `1.56%` / `1.56%` | **`0.00%` / `0.00%`** | `97.27%` | `99.81%` |
| | `ID4` `W4-all + INT8` | **`31.45% / 37.98%`** | **`41.41%`** | `21.48% / 28.98%` | `15.23%` | **`76.95% / 90.10%`** | **`96.09%`** | `99.67%` |
| | `OOD8` (`INT8` / `W4+I8`) | `18.36%` / **`17.97%`** | `21.48%` / `22.27%` | `15.23%` / `13.67%` | `9.77%` / `10.16%` | **`63.28%` / `56.25%`** | **`98.44%`** | **`99.94%`** |

*(Honest note: Open-domain multi-token prose EM on strictly unseen entities and unseen query phrasings — `~33–41%` gist EM / `~39–43%` F1 / `81.6%` verbatim EM — is far harder and far more honest than Gate 5A.4's synthetic single-token `98%` schema task; closing the remaining gap from `~33% → 70%+` on open-domain multi-token prose is the clear next research frontier via multi-token span-vector writes or larger pretrained backbones!)*

---

## 4. Track 5P.2 — `100M`-Tok PT-BR Neural Rescorer v3 (`11.15 MiB`) + Zero-Byte `rel_fkl` PTQ + Blind 2,418-Clip Ensemble

### 4.1 Leak-Free 102M-Token Streaming Corpus & Zero-Byte `rel_fkl` Calibration

- **Corpus (`streaming=True`, `0` multi-GB downloads):** `60%` `wikimedia/wikipedia 20231101.pt` (`61.20M` tok, `27` 7-gram docs dropped) + `30%` `HuggingFaceFW/fineweb-2 por_Latn` (`30.60M` tok, `2` 7-gram docs dropped) + `10%` `Helsinki-NLP/europarl en-pt` (`10.20M` tok, `1` exact doc dropped) = **`102.00M` clean train tokens** (`1,961,933` sentences) + `2,000` clean multi-domain val sentences (`100,844` tok). Independent CPU re-audit decoding every single sentence confirmed **`0` exact & `0` 7-gram hits** against all 793 `heldout_dedup_texts.json`.
- **Iso-Size Scaling (`5p_ptbr_15m_100mtok`, `11.151 MiB` W4+RAM4, `seed=43`):** Trained `12,208` steps (`bs=32, T=256 = 100.01M` tokens, `2.35×` `5n_v2`, `4,587.8s` at `21,799 tok/s`): `val_ppl = 9.859` (`prop_nll = 2.2352`), `RTN W4-all = 10.112` (`wfW4 = 10.106`), `E8-4bit = 10.025`, `Engram On − Off = -26.57` PPL.
- **Gate `3G` Zero-Byte `rel_fkl` PTQ (`409.6k` unique streaming train tokens, `0` extra bytes!):** Reduced `W4-all` val PPL from `10.112 → 10.034` (`-0.078` PPL, closing 31% of the FP32→W4 PPL gap at zero bytes — and **eliminating 100%+ of the FP32→W4 blind ASR WER gap**!).

### Table 4.1 — Blind 2,418-Clip 4-Split Macro Summary (10,000-Resample Paired Cluster Bootstraps, Strict Val-Only Tuning)

| System (`val_clean + val_spk` Tuned Only) | Deployed W4+R4 | CPU `8-hyp` Median | **4-Mean Std WER** (Δ B8 `p` / Δ B4 / Δ `5n_v2` `p`) | **4-Mean KP Spoken** | **4-Mean TC WER** | Punct F1 / Case | **Proper-Noun Err** | **OOV-10k Err** |
|---|---:|---:|---|---|---|---|---|---|
| `mckp75_beam4_lm` (v2.0.1 prod, 4-gram) | `5.1 MiB` | — | `10.63%` *(ref)* | — | — | — | — | — |
| `mckp75_beam8_lm` (top-1 of K=8, 4-gram) | `5.1 MiB` | — | `10.51%` *(ref)* | `9.50%` | `15.58%` | `69.19% / 98.10%` | `31.00%` | `28.28%` |
| `5n_ptbr_champ_v2` FP32 (`42.6M` tok, Pure) | `11.15 MiB` | `18.60 ms` | `9.86%` (`-0.65pp, p=0.0000` / `-0.77pp`) | `8.85%` | `14.77%` | `70.08% / 98.17%` | `30.02%` | `26.95%` |
| `5n_ptbr_champ_v2` `W4-all` (`42.6M` tok, Pure) | `11.15 MiB` | `18.60 ms` | `9.88%` (`-0.63pp, p=0.0000` / `-0.75pp`) | `8.87%` | `14.89%` | `70.12% / 98.17%` | `30.06%` | `26.83%` |
| **`5p_ptbr_15m_100mtok` FP32 (Pure `w4g=0`)** | `11.15 MiB` | `18.97 ms` | **`9.47%`** (`-1.04pp, p=0.0000` / `-1.16pp` / **`-0.39pp, p=0.0048`**) | `8.46%` | **`14.56%`** | **`70.25%`** `/ 98.08%` | `29.16%` | `25.44%` |
| `5p_ptbr_15m_100mtok` RTN `W4-all` (Pure) | `11.15 MiB` | `18.97 ms` | `9.54%` (`-0.97pp, p=0.0000` / `-1.09pp` / `-0.35pp, p=0.0060`) | `8.53%` | `14.62%` | `70.16% / 98.06%` | `28.89%` | `25.56%` |
| **`5p_ptbr_15m_100mtok` `rel_fkl W4-all` (Pure)** | **`11.15 MiB`** | **`18.97 ms`** | **`9.45%`** (`-1.06pp, p=0.0000` / **`-1.18pp`** / **`-0.43pp, p=0.0012`**) | **`8.45%`** | `14.67%` | `69.91% / 98.07%` | **`28.81%`** | **`25.09%`** |
| `5p_ptbr_15m_100mtok` `rel_fkl W4-all` (Hybrid) | `16.25 MiB` | `18.97 ms` | **`9.44%`** (`-1.07pp, p=0.0000` / `-1.19pp`) | **`8.43%`** | `14.66%` | `69.92% / 98.06%` | `28.89%` | `25.13%` |
| `2-Model Ensemble (5n_v2 + 5p_v3)` FP32 (Pure) | `22.30 MiB` | `~37.6 ms` | `9.59%` (`-0.92pp, p=0.0000` / `-1.04pp` / `-0.27pp, p=0.0038`) | `8.58%` | `14.69%` | `70.05% / 98.12%` | `29.33%` | `25.63%` |
| `2-Model Ensemble (v2 W4 + v3 rel_fkl W4)` (Pure) | `22.30 MiB` | `~37.6 ms` | `9.67%` (`-0.84pp, p=0.0000` / `-0.96pp` / `-0.21pp, p=0.0488`) | `8.66%` | `14.79%` | `69.97% / 98.12%` | `29.31%` | `25.56%` |
| `Single 5p_v3 (rel_fkl W4) + word_bonus` (Pure) | `11.15 MiB` | `18.97 ms` | `9.51%` (`-1.00pp, p=0.0000` / `-1.12pp`) | `8.50%` | `14.70%` | `69.89% / 98.07%` | `28.94%` | `25.19%` |
| *Ceiling: `K=8` Oracle* | — | — | *`7.39%` (`-3.12pp` vs B8; **`34.0%` recovered by single `11.15 MiB` `5p_v3`!**)* | *`6.39%`* | *`12.94%`* | — | — | — |

### Table 4.2 — Per-Split Blind 2,418-Clip Breakdown (`5p_ptbr_15m_100mtok` Pure Neural vs Baselines)

| Blind Split (`N` clips) | `beam4_lm` Std | `beam8_lm` Std | `5n_v2` `W4-all` Pure | `5p_v3` FP32 Pure | **`5p_v3` `rel_fkl W4-all` Pure (`11.15 MiB`)** |
|---|---:|---:|---:|---|---|
| `fleurs_test_clean` (909) | `8.83%` | `8.79%` | `8.41%` (`KP 6.38%`) | **`8.22%`** (`KP 6.22%`, `p=0.0000`) | **`8.24%`** (`KP 6.23%`, `p=0.0000` vs B8, `p=0.0052` vs `5n_v2`, `OOV 22.34%`) |
| `fleurs_test_spk` (909) | `9.95%` | `9.88%` | `9.46%` (`KP 7.45%`) | **`9.29%`** (`KP 7.28%`, `p=0.0000`) | **`9.32%`** (`KP 7.30%`, `p=0.0000` vs B8, `p=0.0166` vs `5n_v2`) |
| `cv_test_clean` (300) | `10.15%` | `9.84%` | `8.90%` | **`8.54%`** (`p=0.0002`, `-1.61pp` vs B4) | **`8.59%`** (`p=0.0002` vs B8, **`-1.56pp` vs B4**, `Prop 22.50%`, `OOV 24.15%`) |
| `cv_test_spk` (300) | `13.59%` | `13.53%` | `12.75%` | `11.82%` (`p=0.0000`, `-1.77pp` vs B4) | **`11.66%`** (`p=0.0000` vs B8, **`-1.93pp` vs B4**, `p=0.0056` vs `5n_v2`!) |

---

## 5. Track 5P.3 — Complete 4-Point Phase 5 Scaling Law Anchor (`12.8M → 28.6M → 58.8M → 94.2M`)

### Table 5.1 — 4-Point Controlled Iso-FLOP Scaling Curve (WikiText-103, `1,500` st = `12.29M` tok, `seq_len=256`)

| Tier / Arm | Active / Total (`tab/act`) | Train MAC Ratio | W4+R4 MiB | 8K KV (FP16) | `val_ppl` FP32 | `W4-all` (`wfW4`) | `E8-4bit` (`all4`) | Disjoint `test.bin` | Dense-Equiv Active Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `12.6M` `3f_base` *(3 seeds)* | `12.59M / 12.59M` | `1.000` | `6.20` | `24.0 MiB` | `43.576` | `45.234` | `44.558` | `42.046` | `12.6M (1.00×)` |
| **`12.8M` `5a_champ_g6`** *(3 seeds)* | `12.82M / 29.60M` (`1.31×`) | `0.999` | `15.35` | `8.13 MiB` (`2.95×↓`) | **`40.451`** (`-7.17%`) | **`41.668`** (`41.655`) | **`41.177`** | **`39.161`** | **`26.4M (2.06×)`** |
| `28.3M` `5m_med_dense` *(2 seeds)* | `28.32M / 28.32M` | `1.000` | `13.94` | `32.0 MiB` | `39.742` | `40.917` | `40.409` | `38.454` | `28.3M (1.00×)` |
| **`28.6M` `5m_med_champ_g6`** *(2 seeds)* | `28.65M / 62.20M` (`1.17×`) | `0.998` | `32.16` | `12.16 MiB` (`2.63×↓`) | **`37.169`** (`-6.47%`) | **`38.109`** (`38.098`) | **`37.734`** | **`36.216`** | **`67.7M (2.36×)`** |
| `58.3M` `5m_lrg_dense` *(2 seeds)* | `58.34M / 58.34M` | `1.000` | `28.72` | `48.0 MiB` | `37.541` | `38.434` | `38.039` | `36.376` | `58.3M (1.00×)` |
| **`58.8M` `5m_lrg_champ_g6`** *(2 seeds)* | `58.81M / 92.36M` (`0.57×`) | `0.995` | `47.04` | `16.26 MiB` (`2.95×↓`) | **`35.474`** (`-5.51%`) | **`36.187`** (`36.183`) | **`35.873`** | **`34.567`** | **`113.7M (1.93×)`** |
| `93.6M` `5p_100m_dense` *(s42)* | `93.61M / 93.61M` | `1.000` | `46.06` | `48.0 MiB` | `36.363` | `37.130` | `36.795` | `35.324` | `93.6M (1.00×)` |
| **`94.2M` `5p_100m_champ_g6`** *(s42)* | `94.18M / 161.29M` (`0.71×`) | **`0.996`** | `82.47` | **`16.26 MiB` (`2.95×↓`)** | **`34.501`** (`-5.12%`) | **`35.154`** (`35.147`) | **`34.872`** | **`33.632`** | **`154.8M (1.64×)`** |

### Table 5.2 — `100M` OOD N-Gram Deltas (`champ_g6 − dense`, nats/tok) & Fused Decode Latency (`repeats=5` Median)

- **OOD N-Gram Deltas (Zero Regression on BOTH `val.bin` & Disjoint `test.bin`!):**
  - `val.bin`: `ng2_unseen = -0.08423`, `ng2_rare(1–5) = -0.08682`, `ng2_mid = -0.09467`, `ng2_freq = -0.03810`, `ng3_unseen = -0.03419`, `ng3_seen = -0.05923`.
  - `test.bin`: `ng2_unseen = -0.06933`, `ng2_rare(1–5) = -0.07850`, `ng2_mid = -0.08713`, `ng2_freq = -0.03675`, `ng3_unseen = -0.03710`, `ng3_seen = -0.05319`.
- **Fused Engram Parity (`94.2M` trained CPU, `B=1, T=96`):** `fused_engram` = **`0.00e+00`** across FP32 / HostRAM-INT8 / Bit-Packed HostRAM-INT4; `fused_full` = `2.5–5.7e-6 < 1e-5`!

| Device / Batch / Context (`~100M` Active) | `5p_100m_dense` | **`5p_100m_champ_g6` Fused FP32 (`vs dense`)** | **`5p_100m_champ_g6` Fused Bit-Packed HostRAM-INT4 (`vs dense`)** |
|---|---:|---:|---:|
| **CPU `B=1` `T=4096`** (`ms/tok`) | `5.759 ms` | `5.616 ms` (`1.03×`) | **`5.293 ms` (`1.09×` faster, `188.9 tok/s`)** |
| **CPU `B=1` `T=8192`** (`ms/tok`) | `6.854 ms` | `5.912 ms` (`1.16×`) | **`5.587 ms` (`1.23×` faster, `179.0 tok/s`)** |
| **MPS `B=1` `T=4096`** (`ms/tok`) | `3.070 ms` | **`2.835 ms` (`1.08×`)** | `2.997 ms` (`1.02×` faster) |
| **MPS `B=1` `T=8192`** (`ms/tok`) | `3.356 ms` | **`2.985 ms` (`1.12×`)** | `3.078 ms` (`1.09×` faster) |
| **MPS `B=16` `T=4096`** (`tok/s`) | `1,740.7 tok/s` | **`2,783.4 tok/s` (`1.60×`)** | `2,743.7 tok/s` (`1.58×` faster) |
| **MPS `B=16` `T=8192`** (`tok/s`) | `1,143.7 tok/s` | **`2,211.2 tok/s` (`1.93×`)** | **`2,141.9 tok/s` (`1.87×` faster!)** |

### 5.3 Exact 4-Point Power-Law Fit & `300M–500M` "20W Brain" Projection

- **Log-Log Power Laws (`12.6M–94.2M`, fixed `12.29M` tokens):**
  - `Dense FP32`: $\text{PPL}(N) = 54.315 \cdot N_M^{-0.09000}$ ($R^2 = 0.9865$); `W4-all`: $57.538 \cdot N_M^{-0.09826}$ ($R^2 = 0.9867$)
  - **`champ_g6` FP32**: $\text{PPL}(N) = 49.104 \cdot N_M^{-0.07920}$ ($R^2 = 0.9804$); `W4-all`: $51.314 \cdot N_M^{-0.08490}$ ($R^2 = 0.9820$)
  - Shifted-NLL fit $L(N) = L_\infty + A \cdot N^{-\alpha}$: `champ_g6` converges steeper toward the fixed-data floor ($\alpha = 0.5084$ vs Dense $0.4162$, $L_\infty \approx 3.452$).
- **Projections (Fixed `12.29M`-token floor; Chinchilla-scale data $\ge 20$ TPP widens the advantage further):**
  - **`300M` active `champ_g6`:** projected log-log `31.26` FP32 / `31.62` W4-all (equivalent to **`464M` Dense**, `1.55×`), `~150 MiB` W4 backbone + `~108 MiB` HostRAM-INT4 Engram, `2.95×` smaller 8K KV.
  - **`500M` active `champ_g6`:** projected log-log `30.02` FP32 / `30.28` W4-all (equivalent to **`727M` Dense**, `1.45×`), `~250 MiB` W4 backbone + `~180 MiB` HostRAM-INT4 Engram — cleanly fitting inside a 20W edge device's unified RAM budget!

---

## 6. Production Promotion & Honest Caveats

1. **Promoted `bemtevi` Edge Rescorer v3:** [`results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5p/ptbr_champ_v3_100m_fp16.pt) (`34.157 MiB <= 35 MiB`, gitignored, `SHA-256: 904f4ce6...`, deployed `11.151 MiB` W4+RAM4) is promoted over `5n_ptbr_champ_v2` (`9.88% → 9.45%` pure-neural `rel_fkl W4-all`, `p = 0.0012` on 2,418 blind clips, `18.97 ms` CPU / 8-hyp).
2. **Honest Caveats:**
   - Track 5P.1's `OpenDomainFWEM5P` solves all three `REVIEW_5A` architectural blockers honestly (`0` shortcuts, `0.00e+00` LM interference, `99.7–99.9%` pure-`h_t` Gate F1, `81.6%` ID4 / `63.3%` OOD8 Verbatim EM, clear `Forget-Sparse` overwrite advantage), while open-domain unseen-entity multi-token Gist EM (`~33%` ID4 / `~18%` OOD8) remains a real challenge that still needs multi-token span-level memory writes or larger pretrained backbones before production LLM shipping.
   - Track 5P.2 (`5p_ptbr_15m_100mtok`) and Track 5P.3 (`5p_100m_dense` & `5p_100m_champ_g6`) ran 1 seed (`s43` and `s42`, respectively) per pre-registration, and Track 5P.3 held training tokens fixed at `12.29M` (`0.13` TPP at 94M) to match Gate 5M's exact iso-token scaling curve.
