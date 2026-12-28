# Independent Read-Only CPU-Only Audit: Phase 5 — Gate 5R (`REVIEW_5R.md`)

**Audit Script:** [`src/math_for_llms/phase5/gate5r_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5r_audit.py)  
**Machine-Readable Audit Output:** [`results/phase5_gate5r/audit_5r_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5r/audit_5r_cpu.json)  
**Execution Device:** Strictly `CPU` (`CPUExecutionProvider`, zero MPS/CUDA calls, zero training or file mutation outside `audit_5r_cpu.json`).  
**Verdict:** **`PASS_ALL_4_CHECKS`** (0 blockers, 0 discrepancies).

---

## 1. Summary of 4 Independent CPU Verification Checks

| # | Audit Check | Independent Verification Method | Result |
|---|---|---|---|
| **1** | **Pre-Registration & Git Provenance** | Recomputed SHA-256 of [`phase5/gate5r_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5r_prereg.json) vs [`phase5/gate5r_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5r_prereg.sha256), verified git commit timestamp strictly precedes all 14 Gate 5R core run JSONs. | **PASS** (`fff7b1b`, `SHA-256: 7f260f1a...`, `+153.0s` before earliest artifact JSON) |
| **2** | **Strict RFC-8259 JSON Integrity** | Parsed all 17 Gate 5R JSON files with `parse_constant` rejecting `NaN`/`Infinity`/`-Infinity`. | **PASS** (`17/17` valid, `0` non-finite constants) |
| **3** | **Track 5R.1 Zero-Leakage, Anti-Peeking, Zero-PyTorch ONNX & 10,000-Bootstrap Re-Audit** | Independently decoded ALL `435,535` tokenized spoken train sentences + `1,500` val sentences + `47,986` `rel_fkl` calibration sentences directly from `spoken_ptbr_train.bin`, `spoken_ptbr_val.bin`, and `rel_fkl_calib_mix.bin` against fresh `heldout_dedup_texts.json`; re-verified val-only `λ*` selection (`val_clean + val_spk` ONLY); verified exact ONNX bundle SHA-256 & byte budgets (`<= 4.5 MiB` Engram, `<= 11.4 MiB` total); ran a **strict zero-PyTorch subprocess** (`assert 'torch' not in sys.modules`) on 32 blind hypotheses + 8 causality probes; and independently re-ran `tune_weights_on_val_only` + 10,000-resample paired cluster bootstraps vs BOTH `beam8_lm` AND `5p_v3` ONNX (`9.447%`) directly from `nbest_scores_onnx_v3_wise_w4a8.json.gz`. | **PASS** (`0` exact & `0` 7-gram hits across `485,021` decoded sentences; `λ* = 0.00` re-verified; `6.8491 + 4.5000 = 11.3507 MiB`; live zero-PyTorch diff `2.3e-5` max / `6.0e-6` mean, `max_pad_leak = 0.0`; recomputed blind 4-mean **`9.518%`**, `p = 0.3152` vs `9.447%`, **`0.0`** discrepancy) |
| **4** | **Track 5R.2 Zero-Shortcut, WY `< 1e-5` Parity & 2-Seed Re-Aggregation Audit (`12.8M` & `28.6M`)** | Static scan of [`gate5r_span_fwem.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5r_span_fwem.py) confirming ZERO banned Gate 5A.4 shortcuts (`hit_m2`, `REL_CODE`, `Q_CODE`, `m_tok_res`, `v_res`); split audit confirming `0` entity/word/query/fact template overlap; **live CPU reload of BOTH frozen `12.8M` `5a_champ_g6` + `4-slot` s42 AND frozen `28.6M` `5m_med_champ_g6` + `4-slot` s42** verifying `gate_fc1.in_features == D`, exact `396,288 B` (`0.3779 MiB`) INT8 FWEM + `5,120 B` (`5.000 KiB`) Verbatim accounting, `0.00e+00` LM `Mem-Off` diff, `< 1e-5` batched WY vs sequential parity, `< 1e-5` slot orthonormality, and live 16-episode CPU spot-checks (`On`, `NoXAttn`, `Gate=0`); plus bit-exact 2-seed re-aggregation from raw per-seed JSONs. | **PASS** (`12.8M`: `lm_diff=0.0`, `WY=7.15e-7`, `orth=5.96e-7`, `NoXAttn=4.69%`, `Gate=0 Verb=0.0%`; `28.6M`: `lm_diff=0.0`, `WY=3.58e-7`, `orth=4.77e-7`, `NoXAttn=1.56%`, `Gate=0 Verb=0.0%`; 2-seed means `EXACT_MATCH`) |

---

## 2. Detailed Audit Findings & Honest Assessment

### 2.1 Track 5R.1 Spoken-Domain `WiSE-FT` Integrity
- **Zero leakage across all 485,021 tokenized sentences:** Re-decoding every EOS-delimited sequence in `spoken_ptbr_train.bin`, `spoken_ptbr_val.bin`, and `rel_fkl_calib_mix.bin` confirmed `0` exact and `0` normalized 7-gram collisions with all 793 `heldout_dedup_texts.json`.
- **Zero blind-test peeking & pre-registered non-promotion honored:** Independent re-evaluation confirmed `λ* = 0.00` (tied `7.979%` with `λ = 0.25` on `val_clean + val_spk`, winning TC tie-break `10.36%` vs `10.38%`). Exporting the best `λ > 0` (`λ = 0.25`) cleanly to zero-PyTorch ONNX W4A8 (`11.3507 MiB`, `12.67 ms` CPU `t=6`, `"torch" not in sys.modules`) yielded `9.518%` val-retuned (`p = 0.3152`) and `9.480%` 5P-locked (`p = 0.4834`, with a genuine `-0.073 pp`, `p = 0.0356` win on `fleurs_test_spk`). Because the pre-registered `p < 0.05` 4-split macro promotion gate was not met, the unpromoted ONNX bundle is properly discarded at cleanup and `5p_ptbr_15m_100mtok` (`9.447%`) remains the sole promoted champion.

### 2.2 Track 5R.2 Zero-Shortcut Multi-Slot Span-Write FWEM Integrity
- **Exact WY delta parity & slot orthonormality verified live on CPU:** On BOTH trained `12.8M` (`D=384`) and `28.6M` (`D=512`) `4-slot` checkpoints, batched WY unit-lower-triangular updates over all `N = 127 × 4 = 508` chunk updates matched step-by-step sequential sparse delta updates to **`7.15e-7`** (`12.8M`) and **`3.58e-7`** (`28.6M`) — over an order of magnitude tighter than the `< 1e-5` requirement — with slot key orthonormality error `< 6.0e-7`.
- **Zero shortcuts & zero LM interference verified live on CPU:** Both `12.8M` and `28.6M` backbones showed exact `0.00e+00` `Mem-Off` LM diff, pure `h_t` read gates (`in_features = 384 / 512`), `0.00%` `Gate=0` Verbatim bypass, and near-zero `NoXAttn` Gist EM (`4.69%` / `1.56%` on 16-ep CPU spot-check; `1.56%` / `1.95%` on full 64-ep 2-seed eval).
- **Disclosed post-lock training fix audited:** The training-only anti-collapse write-gate loss (`0.5 * l_wg_pos + 1.5 * all_wg.mean()`) and `lr=1e-3` / `10%` warmup fix disclosed in [`GATE5R_REPORT.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/GATE5R_REPORT.md) was applied identically across BOTH `1-slot` and `4-slot` arms and uses ZERO test-time labels or schema triggers (at eval time on 400 unseen entities and unseen templates, `w_write_gate(z_t)` operates strictly on hidden state `z_t`).

---

## 3. Final Sign-Off

All 4 independent read-only CPU-only checks in [`gate5r_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5r_audit.py) **PASSED** with `0.0` numerical discrepancy. Ready for final temp-checkpoint cleanup, Mac disk verification (`>= 90 GiB` free, `< 30 MB` retained footprint), commit, and push to `origin phase5-gate5r`.
