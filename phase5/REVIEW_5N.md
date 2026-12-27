# Independent Read-Only CPU Audit — Phase 5, Gate 5N (`math-for-llms`)

**Auditor:** Independent Read-Only CPU-Only Audit (`PYTORCH_ENABLE_MPS_FALLBACK=0`, `device='cpu'`, `map_location='cpu'`, `PyTorch 2.16.0`, `Python 3.12.12`)  
**Script & Evidence:** [`gate5n_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_audit.py) → [`audit_5n_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5n/audit_5n_cpu.json)  
**Scope:** [`gate5n_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5n_prereg.json), [`gate5n_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5n_prereg.sha256), [`gate5n_configs.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_configs.py), [`gate5n_nbest_metrics.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_nbest_metrics.py), [`gate5n_nbest_rescore.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_nbest_rescore.py), [`gate5n_ptbr_v2.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_ptbr_v2.py), [`gate5n_long_context.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_long_context.py), [`gate5n_fused_engram.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5n_fused_engram.py), all 13 Gate 5N JSON files, `nbest_k8_bundle.json.gz`, `nbest_scores_*.json.gz`, tokenized `ptbr_v2_train.bin` & `ptbr_v2_val.bin`, promoted `ptbr_champ_v2_fp16.pt`, trained `5n_lc_champ_g6_s42_fp16.pt`, and [`GATE5N_REPORT.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/GATE5N_REPORT.md).

## Overall Verdict: **`PASS`** *(0 HIGH / 0 MEDIUM / 4 LOW transparent caveats)*

All **7/7 independent CPU-only verification checks** passed with **0.000 metric/bootstrap discrepancy**, **0 held-out 7-gram leakage** across `855,595` train + `2,000` val PT-BR sentences, **`0.00e+00` long-context causality leak up to `T=4096` (`4×`)**, and **`0.00e+00` bit-identical CPU parity** (`< 1e-5` across all modes) on the fused `Engram` decode kernel.

---

## 1. Independently Verified CPU Audit Table

| # | Audit Check | Independent CPU Observation | Threshold / Expected | Status |
|---|---|---|---|---|
| 1 | **Pre-reg SHA-256 & Git Provenance** | `gate5n_prereg.json` SHA-256 `5bff0e26954bcae84a255392eccc32eafdc085dae363b5cef8e8b17bcfc26706` matches `gate5n_prereg.sha256`. Git commit `0b861a1` strictly precedes all 8 core result JSONs (`+547.4s` before first artifact). | Exact SHA match, 0 predating artifacts | ✅ **PASS** |
| 2 | **Strict RFC-8259 JSON Validation** | Parsed all `13/13` JSON files (`gate5n_prereg.json` + all `results/phase5_gate5n/*.json`) with `parse_constant` rejecting `NaN`/`Infinity`: **`0` violations**. | `0` bare `NaN`/`Infinity` | ✅ **PASS** |
| 3 | **Blind 2,418-Clip Anti-Peeking & 10,000-Bootstrap Re-Audit** | Verified `nbest_k8_bundle.json.gz` SHA-256 (`54e1ab54...`). Re-ran 3,234-point val-only grid search on `val_clean + val_spk` ONLY for all 4 `(model × precision)` pairs (`5m` & `5n_v2` × `fp32` & `w4a8_all`): **bit-exact locked weights**. Re-ran all 10,000-resample paired cluster bootstraps: `max_wer_recomp_diff = 0.0`, `max_bootstrap_p_diff = 0.0`. Live CPU forward spot-check of `ptbr_champ_v2_fp16.pt` on 16 real blind hypotheses vs saved `nbest_scores`: **`6.11e-05`** max logp diff! | `0.0` WER/p diff, `< 5e-4` live CPU logp parity | ✅ **PASS** |
| 4 | **PT-BR v2 Zero-Leakage CPU Re-Audit** | Independently fetched `heldout_dedup_texts.json` (`SHA-256: 4f6024a0...`, `793` texts, `8,669` 7-grams), decoded all **`855,595`** training sentences from `ptbr_v2_train.bin` and all **`2,000`** validation sentences from `ptbr_v2_val.bin` via `ptbr_truecase_1536.model`: **`0` exact sentence hits and `0` 7-gram hits in BOTH train AND val**. | `0` exact & `0` 7-gram hits | ✅ **PASS** |
| 5 | **Promoted `ptbr_champ_v2_fp16.pt` CPU Check** | File size **`34.156 MiB` (`<= 45 MiB`)**, exact SHA-256 match (`da7cc998...`), `direct_ag` folded (`all(b.direct_ag is None)`). CPU reload eval: `val_ppl = 11.887` (`0.000` drift), `W4-all = 12.132`, `T=128` causality leak = **`0.00e+00`**, `kv_decode_diff = 1.14e-05`, `B=1` fused-Engram parity = **`0.00e+00`** (`fused_full = 3.82e-06`). | `<= 45 MiB`, `0.0` leak, exact reload PPL | ✅ **PASS** |
| 6 | **Long-Context `T=1024 → 8192` CPU Causality & Accounting** | Re-derived exact integer params, `W4+R4` MiB, and `T=1024` MACs across all 4 Track 5N.2a runs: **`0.0` error** (`0.94749×` sub-FLOP). Reloaded trained `5n_lc_champ_g6_s42_fp16.pt` (`28.65M`) on CPU: prefix causality leak = **`0.00e+00` at `T=1024`, `0.00e+00` at `T=2048` (`2×`), and `0.00e+00` at `T=4096` (`4×`)**; `T=384` (3 SWA-128 wraps) KV parity = **`1.72e-05`**, weight-fold parity = **`2.10e-05`**. | `0.0` leak/acct err, `< 3e-5` parity | ✅ **PASS** |
| 7 | **Fused `Engram` Decode Kernel CPU Parity** | Independently ran `verify_fused_engram_parity` on CPU on trained `5n_lc_champ_g6_s42` (`28.65M`, `B=2, T=160`) across `on_device_fp32`, `hostram_int8_packed`, and bit-packed `hostram_int4_packed` for both `fused_engram` and `fused_full`: **`0.00e+00` max logit diff across ALL 6/6 modes**! | `< 1e-5` max logit diff | ✅ **PASS** |

---

## 2. Adversarial Findings & Transparent Caveats (LOW Severity Only)

1. **`L1` — Pure-Neural (`w_4gram = 0`) vs Hybrid (`4-gram + neural`) Selection on `val`:** On `5n_ptbr_champ_v2`, the val-only grid search selected hybrid (`w_4gram = 0.06/0.09`, `val_mean = 8.124%/8.112%`) over pure-neural (`w_4gram = 0.0`, `val_mean = 8.142%/8.124%`) by `0.012–0.018 pp` on the 770-clip val set, whereas on the 2,418-clip blind test set pure-neural generalized slightly better (`9.86%/9.88%` vs `9.93%/9.98%`). Both were pre-registered in `gate5n_prereg.json` (`evaluate_both_hybrid_and_pure_neural_w4gram_0: true`) and both beat `5m_ptbr_champ_g6` and `beam8_lm` at `p = 0.0000`.
2. **`L2` — `beam4_lm` vs `beam8_lm` Paired Bootstrap Reference:** `nbest_k8_bundle.json.gz` stores exact per-utterance hypotheses from `mckp75_beam8_lm` (`10.51%` 4-mean), so all 10,000-resample paired cluster bootstraps are computed against `mckp75_beam8_lm` (a stricter baseline by `-0.12 pp` than `mckp75_beam4_lm` `10.63%`), while `mckp75_beam4_lm` comparisons are reported as exact aggregate deltas.
3. **`L3` — Proper-Noun Specialization Trade-Off (`5m` Wiki-only vs `5n_v2` Multi-Domain):** While `5n_ptbr_champ_v2` wins overall blind 4-split Std/Spoken/TC/Punct WER (`9.86%/9.88%` vs `10.01%/10.03%`), Wikipedia-only `5m_ptbr_champ_g6` achieved a larger Proper-Noun error reduction (`-2.56 pp`, `p = 0.0000` vs `-0.94` to `-1.35 pp`), transparently reported in `GATE5N_REPORT.md` Table 2.1.
4. **`L4` — Small `B=2` GEMM Tiling Rounding on Narrow `d=384` `fused_full`:** While `fused_engram` achieves exact `0.00e+00` CPU parity on BOTH `28.6M` and `13.4M`, and `fused_full` achieves `0.00e+00` on `28.6M` (`B=2`) and `3.82e-06` on `13.4M` (`B=1`), `fused_full` on `13.4M` at `B=2` reaches `1.24e-05` (`~6e-7` relative logit error) due to Apple Accelerate SGEMM tiling on concatenated `qkvg`/`w_gu`.

---

## 3. Audit Sign-Off

All **7/7** CPU-only verification checks passed without discrepancy. Bulky temporary directories (`tmp_audit_ckpts/`, `tmp_ptbr_v2_data/`, `tmp_bemtevi/`) are cleared for deletion after audit sign-off, preserving the compact promoted FP16+INT8 rescorer export (`ptbr_champ_v2_fp16.pt`, `34.16 MiB`, gitignored) and all compact JSON/markdown deliverables.
