# Phase 5 Research Notes (`math-for-llms`)

## Gate 5A — Unified "20W Brain" Core v2 (`phase5-gate5a`, GTX 1650 Local, `$0.00` Cloud)

- **Pre-registration Lock:** [gate5a_prereg.json](file:///C:/Users/marce/projects/math-for-llms/phase5/gate5a_prereg.json) (`SHA-256: 0a02038d341edb4aba737c06a10afb9212e36c0ed305e0940955103efdcfd4a7`, committed `a7631cb` strictly before GPU training).
- **Full Report:** [GATE5A_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5A_REPORT.md) | **Summary Table:** [results.tsv](file:///C:/Users/marce/projects/math-for-llms/phase5/results.tsv) | **Audit:** [REVIEW_5A.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5A.md) (**`PASS WITH CAVEATS`** — CPU-only read-only audit; all findings independently verified & integrated).
- **Confirmatory Scorecard:** **`12 / 19` family-wise Holm-significant**, **`9 / 19` global pooled Holm-significant** across 4 sub-gates × 3 seeds (`42, 43, 44`), exact `282,624` val / `323,584` test tokens, max VRAM `2,500 MiB` (`5A.1 ≤ 2,246`, `5A.2 = 1,814`, `5A.3 = 2,500`, `5A.4 = 954 MiB`, all `< 3,200 MiB`), `0.00` causal leak, `≤ 2.10e-5` streaming KV/SWA/Engram & weight-fold parity, `0.00e+00` CatBranch merge & LM Mem-Off interference.

### Key Conclusions Locked for "20W Brain" Core v2 (`≤500M` Small LLM)
1. **5A.1 Architecture Winner (`5a_champ_g6` — `PROMOTE`):** Extending head-wise post-SDPA gating `g_proj` to all 6 layers (`g6`) **super-additively synergizes** with `R=1` weight-folded `direct_ag` + `Engram (65k×32, SparseAdam)` + `2:1 SWA64-RoPE + Global-NoPE`: **`40.451` FP32 val / `39.161` test / `41.668` W4-all (`41.655` folded)** — beating `5a_champ_g2` (`-0.454` FP32, `-0.581` W4-all, `-0.447` test `p_holm_fam=0.027`) AND beating `5a_champ_g6_noag` (`-0.477` FP32 `p_holm_fam=0.027`, `-0.495` W4-all). Unlike `bemtevi` Gate 4.1A on speech, `direct_ag` is **NOT redundant** with `g6` on LMs; it pre-conditions all 6 `g_proj` gates and improves every OOD N-gram bucket (`ng2_unseen`, `ng2_rare`, `ng3_unseen`, `LOSO hard10%`). `5a_champ_g6` beats `12L` dense (`40.620` FP32 / `41.987` W4A8) at `0.57×` active FLOPs and `15.35 MiB` total W4+RAM4!
2. **5A.2 Compression Frontier (`6/6` Family-Holm, `5/6` Pooled-Holm — `PROMOTE`):** Strictly `train.bin` (`409.6k` streaming tokens, **0 stride-1 overlaps against `val.bin` + `test.bin`**):
   - **`e8_4bit_rel_fkl` (`15.345 MiB`):** **`40.926` val / `39.621` test / `92.77%` top-1** (`+0.475` from FP32!).
   - **Plain scalar `rel_fkl_w4` (`15.345 MiB`):** **`41.252` val / `39.905` test / `90.87%` top-1** (`-0.416` vs RTN `41.668`, `p_holm_fam=0.0103`).
   - **3-bit (`13.819 MiB`):** `e8_3bit_rel_fkl = 42.072` (beats Gate 3F 4-bit `3f_champion`!) > plain scalar `gsq2s_rel_fkl_w3 = 42.533` (`-2.136` vs RTN W3).
   - **2-bit (`12.294 MiB`):** `e8_2bit_rel_fkl = 47.361` > plain scalar `gsq2s_rel_fkl_w2 = 50.517` (`-24.96` vs RTN W2 `75.472`).
   - **ORT-native `{2,4,8}`-bit Exact DP MCKP + `rel_fkl`:** `13.500 MiB` (`4.50` bb) hits **`44.011`** (beats larger `13.819 MiB` RTN W3 `44.668`, `p_holm_pool=0.038`); `12.499 MiB` (`3.50` bb) hits **`51.055`**.
3. **5A.3 Continual Adaptation (`0/4` Confirmatory NS — Sharp Regime Boundary):**
   - **`WiSE-FT (λ=0.50)` (`PROMOTE`):** Best zero-extra-cost Pareto point on a base pretrained LM — **`dom_te = 3.146`** (beats Direct FT `3.387`) with **`5.6×` less forgetting (`+4.844` vs `+27.019`)**.
   - **Faithful `arXiv:2612.34081` `Catalyzed Finetuning` (`CONDITIONAL` — post-RL only):** Ties/slightly trails `WiSE-FT` on a base (non-RL) LM (`dom_te = 3.283`, `d_val = +4.828`, `H_C2`/`H_C3` NS), confirming catalyst pretraining is specifically for washing away narrow RL/post-training collapse rather than base LMs.
   - **`CatBranch-Merge` (`W_0 + ΔW + B_cat A_cat` -> merged, `0.00e+00` diff, `0` extra bytes, `CONDITIONAL`):** Cuts `λ=1.0` forgetting by `-8.85` PPL (`+18.167` vs `+27.019`, `3/3` seeds, NS `p=0.083`) and gives the tightest retention point at `λ=0.50` (`d_val = +3.322`, `dom_te = 3.549`).
   - **`Freeze-Slow` (`DROP`):** Under-adapts (`6.268`) while still forgetting `+22.78` PPL because mutating Engram + norm/gate scales corrupts general lexical memory.
4. **5A.4 Unified "20W Brain" Prototype (`4/4` Pooled-Holm SIG — Post-Audit `CONDITIONAL / PROTOTYPE ONLY`):**
   - Composing `Forget-Sparse FWEM` (`0.378 MiB` INT8) + `5.00 KiB` Verbatim (`1.091 MiB` W4/FP16 static adapter → **`16.818 MiB` true deployed total**, `31.591M / 14.814M` active params) onto **100% frozen `5a_champ_g6`** gives **exact `0.00e+00` `val.bin` LM interference**, `ID4 Gist = 98.63%` (`Off = 2.96%`, `Der = 18.98%`), `ID4 W4+INT8 = 98.37%`, **`2× OOD8 W4-all + INT8 FWEM` = `87.04%` Gist / `100.00%` Verbatim EM / `99.61%` Local / `100.00%` Gate F1**, `100.0%` intra-chunk overwrite via exact triangular WY delta (`H3`), `0.0%` gate-0 verbatim bypass (`H2`), and `2.15×–2.22×` real `B=1` short-circuit skip speedup (`M3`).
   - **Audit-verified caveats carried to Phase 6 (`REVIEW_5A HIGH-1`, `HIGH-2`, `H1`):** Do NOT ship open-domain until removing (a) `hit_m2` token-equality read-gate shortcut (zeroing drops `local_acc` to `3.12%`, `HIGH-1`), (b) `v_res` additive verbatim highway + hardcoded `REL_CODE/Q_CODE` parser (zeroing `v_res` drops `verbatim_em_acc` to `0.00%`, `HIGH-2`), and (c) step-0 `m_tok_res` highway (`no_res_highway = 2.34%`, `H1`) on natural multi-token prose. Also note `gsq2s` skipped `tok_emb` (`24.59%`, `MEDIUM-3`) and `5A.3` tested one `pre_lr = 5e-4` on a base non-RL LM (`MEDIUM-4`). *(All three FWEM shortcuts were subsequently eliminated and independently CPU-audited in Gates `5P.1`, `5R.2`, and `5S.2` below!)*

---

## Gate 5M — Scaling Curve (`12.8M → 58.8M`), Multi-Stream Continuous Patching & Leak-Free PT-BR Rescorer v1 (`phase5-gate5m`, MacBook Pro M4 Pro MPS, `$0.00` Cloud)

- **Reports:** [GATE5M_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5M_REPORT.md) | [REVIEW_5M.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5M.md) (**`7/7 PASS`**, CPU-only audit).
- **Scaling (`12.8M → 28.6M → 58.8M`, 2 seeds):** Strictly sub-FLOP `28.6M` `med_champ_g6` (`37.169` val / `38.109` W4-all) beat `58.3M` `lrg_dense` (`37.541 / 38.434`) at **`0.49×` active params**; `58.8M` `lrg_champ_g6` hit **`35.474` val / `34.567` test / `36.187` W4-all**, `2.95×` smaller 8K KV, **`1.79×` faster MPS `B=16 @8K`**, zero unseen-2g OOD regression (`2/2` seeds), and `0.0` causal leak / `2.10e-5` `Multi-Stream` continuous-patch prefill-to-decode parity.
- **PT-BR Rescorer v1 (`5m_ptbr_champ_g6`, `8.90 MiB` W4+R4):** `0` held-out 7-grams across `503,917` train + `2,000` val sentences; beat dense on clean PT-BR val PPL (`10.473` vs `10.853`, W4 `10.700` vs `11.179`) and proper nouns (`9.332` vs `9.832`) at `14.8–20.6 ms`/8-hyp CPU.

---

## Gate 5N — Sub-10% Blind PT-BR Neural Rescorer v2 (`9.88%`), `T=1024 → 8K` Long-Context Extrapolation & Fused INT4 HostRAM Engram (`phase5-gate5n`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5N_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5N_REPORT.md) | [REVIEW_5N.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5N.md) (**`7/7 PASS`**, `5/5` hypotheses passed).
- **Blind 2,418-Clip `bemtevi v2.0.1` Rescoring:** Leak-free `11.15 MiB` W4+R4 `5n_ptbr_champ_v2` (`42.6M` Wiki+FineWeb-2+Europarl PT-BR tokens, `262k×32` Engram, `18.6 ms` CPU/8-hyp) broke **sub-10% 4-split mean WER (`9.88%` pure-neural `w_4gram=0`, `p < 2e-4`, `-0.75 pp` vs `beam4_lm`; `CV17 Clean = 8.90%`, `FLEURS Spoken = 6.38%`)**.
- **`T=1024 → 8K` Extrapolation (`28.6M`, 2 seeds, `0.947×` sub-FLOP):** `5n_lc_champ_g6` beat dense by **`-4.53` val PPL (`-11.7%`)**, extrapolated smoothly to **8K (`33.08` vs `60.24`; `4K–8K` tail `33.17` vs `85.69`)** with `7.7×` stronger 4K Passkey retrieval gain.
- **Fused Bit-Packed INT4 HostRAM Engram Kernel:** `0.00e+00` CPU / `4.77e-6` MPS parity, **`1.31×` faster MPS `B=1 @8K`**, and **up to `1.20×` faster than dense on CPU `B=1` across `1K–8K`**.

---

## Gate 5P — Zero-Shortcut Open-Domain Prose FWEM, `9.45%` 100M-Tok PT-BR Rescorer v3 & `100M` 4-Point Scaling Anchor (`phase5-gate5p`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5P_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5P_REPORT.md) | [REVIEW_5P.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5P.md) (**`5/5 PASS`**).
- **Track 5P.1 (Zero-Shortcut Open-Domain Prose FWEM):** Closed ALL Gate `5A.4` shortcuts (`0` special tokens, `0` `hit_m2`, `0` `m_tok_res`/`v_res`, `0` `REL_CODE`/`Q_CODE`, `0.00e+00` LM diff): `99.7–99.9%` pure-`h_t` Gate F1, `94–98%` Local EM, `Forget-Sparse` `+7.0 pp` ID4 Overwrite EM & `2×` lower OOD8 stale rate, `81.6%` ID4 / `63.3%` OOD8 schema-free `5 KiB` Verbatim EM.
- **Track 5P.2 (Promoted PT-BR Rescorer v3 — `9.45%` Pure Neural):** Iso-size `11.15 MiB` `5p_ptbr_15m_100mtok` (`100M` leak-free PT-BR tok) + Gate `3G` zero-byte `rel_fkl` W4-all cut blind 2,418-clip 4-mean WER from **`9.88% → 9.45%` (`p = 0.0012` vs `5n_v2`, `-1.18 pp` vs `v2.0.1 beam4_lm`; `FLEURS Clean = 8.24%` / `6.23%` Spoken KP, `FLEURS-Spk = 9.32%`, `CV17 Clean = 8.59%`, `CV17-Spk = 11.66%`)**, recovering `34.0%` of the entire `K=8` Oracle ceiling!
- **Track 5P.3 (`100M`-Tier 4-Point Power-Law Anchor):** `94.2M` `champ_g6` beat `93.6M` dense (**`34.501` vs `36.363` val**, **`35.154` vs `37.130` W4-all**, all OOD N-grams negative, `2.95×` smaller 8K KV, **`1.23×` faster CPU `B=1` & `1.87×` faster MPS `B=16 @8K`**), projecting **`300M / 500M` `champ_g6` ≡ `464M / 727M` Dense**!

---

## Gate 5Q — Zero-PyTorch ONNX W4A8 Edge Rescorer (`11.35 MiB`, `9.45%`, `12.65 ms`), `28.6M` PT-BR Study & Python Code Transfer (`phase5-gate5q`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5Q_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5Q_REPORT.md) | [REVIEW_5Q.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5Q.md) (**`5/5 PASS`**).
- **Track 5Q.1 (Promoted Production Edge Bundle):** Exported `5p_ptbr_15m_100mtok` to a **`11.351 MiB` zero-PyTorch bundle** (`6.849 MiB` ONNX `MatMulNBits` W4A8 + `4.500 MiB` pure-NumPy bit-packed INT4 Engram, `assert 'torch' not in sys.modules`), reproducing **`9.447%`** blind 2,418-clip WER at **`12.65 ms` (`t=6`) / `14.27 ms` (`t=4`) CPU** per 8-hyp batch!
- **Track 5Q.2 (Honest Negative — Written-Domain Over-Scaling):** Scaling PT-BR rescorer to `25.24M` (`16.98 MiB`) improved written PPL (`9.86 → 9.48`) & Punct F1 (`70.54%`) but regressed colloquial `cv_test_spk` (`11.66% → 12.23%`, 4-mean `9.69%`, `p = 0.0124` — not promoted).
- **Track 5Q.3 (Python Code Transfer `PASS`):** Sub-FLOP `5q_code_champ_g6` (`0.9718×` MACs, 0/0/0 file overlap, 2 seeds) beat dense by **`-4.22%` FP32 / `-4.56%` W4 test PPL**, `-0.059 nats` on identifiers, and **`-11.8%` at `4×` `T=2048` extrapolation**.

---

## Gate 5R — Spoken-Domain `WiSE-FT` Diagnostic & `K=4` Multi-Slot Span-Write Prose FWEM (`12.8M` & `28.6M`) (`phase5-gate5r`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5R_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5R_REPORT.md) | [REVIEW_5R.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5R.md) (**`4/4 PASS`**).
- **Track 5R.1 (Honest Diagnostic):** `14.0M` leak-free spoken PT-BR `WiSE-FT` cut spoken val PPL `17.57 → 15.23` (`λ=0.75`) and hit `p = 0.0356` win on `fleurs_test_spk` (`9.27%`), but ONNX `λ=0.25` scored `9.480%` (5P-locked) / `9.518%` (val-retuned, `p = 0.3152` vs `9.447%`) — not promoted.
- **Track 5R.2 (`K=4` Span-Write FWEM `PASS`):** Orthonormal `K=4` quaternion/Gram-Schmidt span writes via exact batched WY updates (`< 1e-6` parity, exact same `0.3779 MiB` INT8 store, `0.00e+00` LM diff, `0` shortcuts) beat `K=1` on BOTH `12.8M` & `28.6M`, lifting frozen `28.6M` `champ_g6` to **`36.52%` ID4 Gist EM (`46.48%` Std, `94.92%` Verb)** and **`29.49%` OOD8 Gist EM (`27.34%` W4+I8, `89.45%` OOD8 W4+I8 Verb, `100.0%` pure-`h_t` Gate F1)**.

---

## Gate 5S — Discriminative MWER + MBR `bemtevi` Push & `FineWeb-Edu` Diverse-Web `28.6M` Bake-Off + FWEM (`phase5-gate5s`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5S_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5S_REPORT.md) | [REVIEW_5S.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5S.md) (**`4/4 PASS`**).
- **Track 5S.1 (`bemtevi` Text-Only Ceiling Proved):** Decoded **`6,073`** leak-free real `bemtevi v2` `K=8` speech clips (`0` held-out hits) and ran Discriminative MWER + KL-anchored fine-tuning + zero-byte MBR decoding. Reached our **all-time best single-model `11.351 MiB` ONNX W4A8 blind WER (`9.357%` Hybrid MBR, `cv_s = 11.50%`, `KP Spoken = 8.35%`; MAP `9.402%` with `71.09%` Punct F1 & `27.94%` Prop err; Pure MBR `p = 0.0094` on `fleurs_test_spk = 9.24%`)**, `-0.087 pp` vs `9.447%` (`p = 0.2422` ns — honestly not promoted). Conclusively establishes **`~9.36–9.45%`** as the **text-only rescoring floor** of `bemtevi v2`'s `K=8` beam (`5p_v3` remains promoted).
- **Track 5S.2 (`FineWeb-Edu` `41M` Tok Bake-Off `H5S.2a` DECISIVE PASS):** On modern diverse web text (`HuggingFaceFW/fineweb-edu` `sample-10BT`, `0` doc overlap), sub-FLOP `5s_fwedu_champ_g6` (`0.97687×` MACs) beat iso-FLOP `5s_fwedu_dense` across EVERY metric: **FP32 test PPL `29.998` vs `31.185` (`-3.81%`)**, **`W4-all` `30.936` vs `32.441` (`-4.64%`)**, **`4×` `T=2048` extrapolation `29.385` vs `32.795` (`-10.40%`; tail `-18.3%`)**, and **unseen 2-gram OOD NLL `-0.0708 nats`**!
- **Track 5S.2 (`K=4` FWEM Overfitting Diagnosis):** On frozen `FineWeb-Edu` `28.6M`, `K=4` FWEM converged `2×` faster and **peaked at `42.2%–43.8%` ID4 Gist EM at steps `500–750` (`+6.5 pp` above `WT103` `36.52%`)**, setting all-time highs on Verbatim (`95.70%` ID4 / `90.62%` OOD8) and Overwrite (`30.86%` ID4) before overfitting the small `3–5` training template pool by step `1000` (`32.62%` ID4 / `25.59%` OOD8) — pinpointing `10×` template diversity + adapter dropout/early stopping (Gate `5T`) as the direct unlock.

---

## Gate 5T — Zero-Shortcut Open-Domain FWEM `10×` Template Fix (`67.58%` ID4 / `56.25%` OOD8 Gist EM) & `58.8M` Zero-PyTorch ONNX W4A8 CPU Decode Engine (`498.7 tok/s`, `1.99×` @ `8K`) (`phase5-gate5t`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5T_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5T_REPORT.md) | [REVIEW_5T.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5T.md) (**`4/4 PASS`**, `84 KiB` retained footprint).
- **Track 5T.1 (Gist Stretch Shattered — `67.58%` ID4 / `56.25%` OOD8):** Expanding ONLY the training template pool `~8–10×` (`112/84/112` templates, `0/0/0` 3-way overlap across train/val/eval) + `dropout=0.15` + `wd=0.02` + disjoint-val early stopping on frozen `FineWeb-Edu` `28.65M` `champ_g6` (`test_ppl = 30.001`) nearly **DOUBLED** zero-shortcut open-domain prose Gist EM on the exact untouched Gate `5P/5R/5S` held-out test set: **`67.58%` ID4 Gist EM (`F1 72.28%`, `Std 74.22%`, `Ovw 60.94%`, `+31.06 pp` vs WT103, `NoVerb = 67.58%`)** and **`56.25%` OOD8 (`W4+I8 53.71%`, `+26.76 pp` vs WT103)**, with `100.0%` pure-`h_t` Gate F1, `0.00e+00` LM diff, `0.3779 MiB` INT8 store, and `WY <= 1.19e-6`. Strict pre-registered `H5T.1` flagged partial pass solely because `enc_norm` dropout before `w_verb_key` + Gist-only val selection lowered 2-seed Verbatim EM to `90.23%` ID4 (`s42 94.53%`) / `77.73%` OOD8 vs the `94% / 88%` guardrail (clean Phase 6 fix: exclude the 64-dim Verbatim cosine key head from `enc_norm` dropout + use composite Gist+Verbatim val early stopping).
- **Track 5T.2 (`H5T.2` DECISIVE PASS — `498.7 tok/s` Zero-PyTorch ONNX W4A8 CPU Engine at `8K`!):** Self-contained zero-PyTorch (`"torch" not in sys.modules`) ONNX `MatMulNBits` W4A8 + pure-NumPy bit-packed INT4 HostRAM Engram (`8.4 µs/tok`) engine for **`58.81M` `champ_g6` (`50.76 MiB` disk)** beat `58.34M` `dense` at EVERY context length `T = 512..8192` on M4 Pro CPU `B=1` (`934.3 → 809.7 → 658.9 → 498.7 tok/s`, **`1.133× → 1.496× → 1.739× → 1.991×` speedup**), with **`2.9525×` smaller 8K KV cache**, **`61.7 MiB` LOWER live process RSS (`208.8 vs 270.5 MiB` @8K)**, `0.0` causal leak, and verified W4 parity (`max_diff = 2.46e-3`, `cos = 0.9987`).

---

## Gate 5U (Wave 3) — Probabilistic Latents (`LeT` vs Clean-Room `LLD`) & Next-Gen Looped Core (`Dory 2.0` + `Polyphase`) (`phase5-gate5u`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5U_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5U_REPORT.md) | [REVIEW_5U.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5U.md) (**`4/4 PASS`**, `180 KiB` retained footprint).
- **Track 5U.1 (`LeT` & Clean-Room `LLD` — `DROP` for text LM; mechanistic proofs confirmed):** Clean-room `LLD` (`arXiv:2612.34917`) confirmed **automatic Shannon reverse waterfilling (`2.41×` PQ / `2.54×` MZ, `88.7%` latent eRank, zero `SIGReg`/EMA/stop_grad)**, and `LeT` (`vMF MixtureHead`) solved `MSE+SIGReg` mode collapse on `Forking Mazes` (**`91.75%` goal / `89.5%` multimodal** vs `0.0%` for `MSE+SIGReg`), **yet standard discrete `NTP` swept every benchmark (`100.0%` PQ, `95.25%` MZ, `39.351` WT-103 PPL vs `91.62` `LeT K=4096` and `406.04` `LLD`)**.
- **Track 5U.2 (`Dory 2.0` `CONDITIONAL`, `Polyphase` `DROP` — Dense `champ_g6` Undefeated!):** Clean-room `NVIDIA Dory 2.0 / ELR` (`4L×R4`, `0.62×` params) cured `k=1` collapse (`40.178` vs `2420.16` no-distill PPL, monotonic `40.178→39.386`, `1.000×` KV, `2.92%` W4 deg) yet still trailed `8L` iso-param (`37.111`) and `12L` iso-FLOP (`35.032`) dense `champ_g6` (and audited a `k>1` last-loop KV mismatch); **`Polyphase`** gained only `0.025 PPL` (`~0.0006 nats`) at `3.13×` train FLOPs, causing its `λ=0.05` gate to rationally shut to `0.00%` open (`DROP`). Dense `champ_g6` + `NTP` remains undefeated!

---

## Gate 5V (Wave 3) — `CyFA` & `HorizonKV` Mixer Bake-Off + Complete 3-Tier `"20W Brain"` Memory Stack (`phase5-gate5v`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5V_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5V_REPORT.md) | [REVIEW_5V.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5V.md) (**`4/4 PASS`**, `176 KiB` retained footprint).
- **Track 5V.1 (`2:1 SWA64-RoPE + Global-NoPE` Undefeated; `CyFA` & `HorizonKV` `DROP`):** Locked `5v_champ_g6_swa` (`37.522` FP32 / `38.563` W4 PPL, `34.633` 4× tail, **`99.88%` 4× OOD MQAR**, `3.078 ms` CPU `B=1 @8K`) decisively beat **`CyFA`** (`40.593 / 41.728` PPL, `52.69%` 4× MQAR, `2.89×` slower train — **`DROP`**) and **`HorizonKV` 1-Slot Residual** (`37.514` tie on PPL, regressed `4× OOD MQAR` `99.88% → 49.58%`, `+18.3%` CPU 8K overhead — **`DROP`** on `2:1` hybrids).
- **Track 5V.2 — Tier 1 (`PROMOTE`), Tier 2 (`CONDITIONAL` Scale-Gated), Tier 3 (`PROMOTE` w/ Anti-Collapse Fix):**
  - **Tier 1 (`PROMOTE`):** Clean-room **`2.50-bpw` Log2Bit STE `Engram`** compresses the `33.55M`-weight `Engram` bank to **`10.00 MiB`** (**`1.80×` smaller than INT4, `6.40×` smaller than FP16!**) at **`37.535` FP32 / `38.579` W4 PPL (`+0.003` vs INT4!!)**; **`engram-lse` `DeltaStore` + `tombstone_mask`** hit **`0.00%` stale edit leak**, **`0.00e+00` untouched drift**, and **`3.91 µs`** CPU lookup!
  - **Tier 2 (`CONDITIONAL` — `>=10B` tok scale-gated):** Clean-room `16→256` Apple `Hierarchical FFN-Memories` verified `0.0` causal prefix leak and `+0.87` wrong-cluster penalty (real routing!), but `327M` leaf params overfit `16,848` local docs (`36.57` posthoc vs `32.70` generic ctrl).
  - **Tier 3 (`PROMOTE`):** Diagnosed and permanently cured contrastive `w_verb_key` saddle collapse via QR-orthonormal `w_verb_key` init + pure symmetric InfoNCE + dropout-free `z_clean` + `0.7G+0.3V` val early-stop (`57.23%` ID4 Gist / `84.77%` Verb on half-trained `20.48M`-tok backbone; `s43: 60.16% / 92.97%`, `0.0` LM diff, `WY = 1.01e-6`).

---

## Gate 5X (Wave 3 Finale) — Clean-Room Goodfire `K-FAC` Curvature Spectrum Audit & `NVIDIA FlashREINFORCE` Post-Training RL (`phase5-gate5x`, MacBook Pro M4 Pro, `$0.00` Cloud)

- **Reports:** [GATE5X_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase5/GATE5X_REPORT.md) | [REVIEW_5X.md](file:///C:/Users/marce/projects/math-for-llms/phase5/REVIEW_5X.md) (**`4/4 PASS`**, `152 KiB` retained footprint).
- **Track 5X.1 (`Clean-Room Goodfire K-FAC` — `H5X.1 PASS`, `PROMOTE`!):** Label-free Kronecker-Factored curvature pruning (`Frobenius err <= 3.36e-16`) cleanly reproduced Goodfire's spectral separation on `12.6M` `Dense` at `50%` low-curvature pruning (`92.81%` Logic+OB retained vs `4,000`-fact Closed-Book collapsing `93.4% → 29.7%`, `+61.01 pp` gap) — AND proved **`champ_g6 + Engram`** decouples factual memory from core reasoning curvature: under the exact same `50%` core pruning, `champ_g6` retained **`96.31%` Logic+OB AND `99.30%` Closed-Book (`+67.50 pp` vs Dense; `98.79%` retained even under packed `5.00 MiB` `2.50-bpw` Tier-1 Engram!)**.
- **Track 5X.2 (`NVIDIA FlashREINFORCE` — `CONDITIONAL`, Phase 6 Scale & LR-Calibration Gated):** Zero-critic, zero-ref-model (`ref_params = 0`) PyTorch/MPS engine saved **`-244.9 MiB` (`-22.2%`)** peak MPS memory, ran `1.04×` faster/step, delivered **`+23.75 pp` `tool_json` lift**, **`0.00 pp` `W4-all` PTQ loss**, **`88×` less `FineWeb-Edu` forgetting** than off-dist verbose SFT (`+0.65` vs `+57.02 PPL`), and **`12×` less forgetting** than additive partial-credit reward hacking (`+2.33` vs `+27.91 PPL`). At matched `lr = 2e-5` on `28.65M`, Dr. GRPO's per-trace averaging had `200×` smaller step KL than `Vanilla GRPO` (`38.08%` vs `44.00%` Pass@1); ready for Phase 6 (`300M–500M`) with `~3×` higher LR + warmup.
