# Independent Read-Only CPU-Only Audit: Phase 5 — Gate 5S (`REVIEW_5S.md`)

**Audit Script:** [`src/math_for_llms/phase5/gate5s_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5s_audit.py)  
**Machine-Readable Audit Output:** [`results/phase5_gate5s/audit_5s_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5s/audit_5s_cpu.json)  
**Execution Device:** Strictly `CPU` (`CPUExecutionProvider`, zero MPS/CUDA calls, zero training or file mutation outside `audit_5s_cpu.json`).  
**Verdict:** **`4/4_ALL_PASS`** (0 blockers, 0 discrepancies).

---

## 1. Summary of 4 Independent CPU Verification Checks

| # | Audit Check | Independent Verification Method | Result |
|---|---|---|---|
| **1** | **Pre-Registration & Git Provenance** | Recomputed SHA-256 of [`phase5/gate5s_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5s_prereg.json) vs [`phase5/gate5s_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5s_prereg.sha256); verified git commit timestamp strictly precedes all 12 Gate 5S core run JSONs. | **PASS** (`d6195ad`, `SHA-256: 91fcbac6...`, `+469.2s` before earliest artifact JSON) |
| **2** | **Strict RFC-8259 JSON Integrity** | Parsed all 14 Gate 5S JSON files with `parse_constant` rejecting bare `NaN`/`Infinity`/`-Infinity`. | **PASS** (`14/14` valid, `0` non-finite constants) |
| **3** | **Track 5S.1 Zero-Leakage, Val-Only Tuning, Live Zero-PyTorch ONNX & 10,000-Bootstrap Re-Audit** | Independently re-checked ALL `6,073` decoded PT-BR train clips + `400` `cml_dev_noisy` clips directly from `.json.gz` against fresh 793 `heldout_dedup_texts.json`; re-ran strict val-only tuning (`val_clean + val_spk` ONLY) for Step 1.1 MBR and Step 1.3 MWER ONNX (MAP & MBR); verified ONNX v4 bundle SHA-256 & byte budgets (`<= 4.5 MiB` Engram, `<= 11.4 MiB` total); executed a **strict zero-PyTorch subprocess** (`assert 'torch' not in sys.modules`, `CPUExecutionProvider`) on 32 blind hypotheses + 8 causality probes; and independently recomputed 10,000-resample paired cluster bootstraps vs `5p_v3` ONNX (`9.447%`). | **PASS** (`0` exact & `0` 7-gram hits across `6,473` clips; `0.000` bootstrap discrepancy across MBR, MWER MAP, and MWER MBR; `11.3507 MiB`, `max_pad_leak = 0.0`, live zero-PyTorch max diff `1.7e-5` / mean `5.0e-6`; `h5s1_promoted = False` honored) |
| **4** | **Track 5S.2 `FineWeb-Edu` 0-Overlap, Zero-Shortcut Live CPU Reload (`K=4` FWEM s42) & 2-Seed Re-Aggregation** | Verified `FineWeb-Edu` `0` doc-hash overlap & `0` `OpenDomainProseDataset` eval overlap + `H5S.2a = True`; verified bit-exact 2-seed (`42, 43`) re-aggregation across all 9 regimes from raw per-seed JSONs; performed **live CPU reload of frozen `5s_fwedu_champ_g6` + `4-slot` FWEM s42** verifying `gate_fc1.in_features == 512`, `0` banned shortcuts (`hit_m2`, `m_tok_res`, `v_res`, `REL_CODE`, `Q_CODE`), exact `396,288 B` (`0.3779 MiB`) INT8 FWEM + `5,120 B` (`5.000 KiB`) Verbatim accounting, `0.00e+00` `Mem-Off` LM diff, `< 1e-5` slot orthonormality & WY parity, and live 16-episode CPU spot-check (`On`, `NoXAttn`, `Gate=0`). | **PASS** (`doc_hash_overlap = 0`, `lm_mem_off_max_diff = 0.0`, `slot_orth = 3.6e-7`, `wy_diff = 6.0e-7`, `396,288 B` + `5,120 B`; CPU 16-ep `On = 34.38% Gist / 100.0% Verb`, `NoXAttn = 3.12%`, `Gate=0 Verb = 0.0%`; 2-seed re-agg `EXACT_MATCH`) |

---

## 2. Key Audit Verifications & Honest Assessment

### 2.1 Track 5S.1 (`bemtevi` MBR + Discriminative MWER ONNX + Linear Reranker)
- **Zero held-out leakage across all 6,473 decoded speech clips:** Independent re-verification of every transcript in `mwer_train_nbest_k8.json.gz` (`6,073` clips) and `cml_dev_noisy_nbest_k8.json.gz` (`400` clips) confirmed `0` exact and `0` normalized 7-gram collisions with all 793 `heldout_dedup_texts.json`.
- **Zero blind-test peeking & strict promotion gate honored:** Every hyperparameter (`w_neural`, `w_ilm`, `len_bonus`, `tau`, `gamma`, seed selection, `WiSE-FT` `λ*`, and reranker `l2*`) was selected strictly on `val_clean + val_spk`. While Discriminative MWER + Hybrid MBR achieved our lowest single-model `11.35 MiB` blind 2,418-clip WER (**`9.357%`**, `-0.087 pp` vs `9.447%`, `p = 0.2422`; MAP **`9.402%`**, `-0.046 pp`, `p = 0.5564`; Pure MBR significant `-0.098 pp`, `p = 0.0094` on `fleurs_test_spk`), the 4-split macro paired cluster bootstrap did not reach `p < 0.05`. Per pre-registration, `h5s1_promoted = False`, unpromoted `onnx_rescorer_v4` weights were deleted at cleanup, and `5p_ptbr_15m_100mtok` ONNX (`9.447%`, `11.351 MiB`) remains the officially promoted champion.

### 2.2 Track 5S.2 (`FineWeb-Edu` `28.6M` Bake-Off & `K=4` Span-Write FWEM)
- **`H5S.2a` verified PASS:** Strictly sub-FLOP (`0.97687×`) `5s_fwedu_champ_g6` beats iso-FLOP `5s_fwedu_dense` on `FineWeb-Edu` FP32 test PPL (`29.998` vs `31.185`, `-3.81%`), `W4-all` PTQ (`30.936` vs `32.441`, `-4.64%`), `4× T=2048` extrapolation (`29.385` vs `32.795`, `-10.40%`), and unseen 2-gram OOD NLL (`7.8232` vs `7.8939`, `-0.0708 nats`), with `0.0` causality leak and `0` doc-hash overlap.
- **`H5S.2b` honestly audited (`False` at fixed `step 1000`, with exact mid-training diagnosis):** Live CPU reload verified all zero-shortcut invariants (`lm_diff = 0.0`, `wy_diff = 6.0e-7`, `orth = 3.6e-7`, `396,288 B` INT8 + `5,120 B` Verbatim, `NoXAttn = 3.12%`, `Gate=0 Verb = 0.0%`). Raw per-seed training trajectories confirm that the stronger `FineWeb-Edu` backbone converged `2×` faster (`ID4 Gist EM` peaking at **`42.2%`** on `s42` step 750 and **`43.8%`** on `s43` step 500 — **`43.0%` mean, `+6.5 pp` above Gate 5R.2's `36.52%`**) before overfitting (`ce -> 0.000`) to `OpenDomainProseDataset`'s fixed `3–5` training templates by `step 1000` (`32.62%` ID4 / `25.59%` OOD8), while still setting new all-time highs on Verbatim (`95.70%` ID4 / `90.62%` OOD8) and Cross-Chunk Overwrite (`30.86%` ID4, `+4.30 pp`).

---

## 3. Final Sign-Off

All 4 independent read-only CPU-only checks in [`gate5s_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5s_audit.py) **PASSED** with `0.0` numerical discrepancy. All temporary audio/token caches, `/tmp/gate5s_bemtevi_v2`, `.pt` checkpoints, and unpromoted `onnx_rescorer_v4` weights were deleted post-audit, leaving `results/phase5_gate5s/` at **`556 KiB` (`0.54 MB` << `30 MB` budget)**.
