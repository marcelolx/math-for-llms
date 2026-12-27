# Independent Read-Only CPU Audit — Phase 5, Gate 5M (`math-for-llms`)

**Auditor:** Independent Read-Only CPU-Only Audit (`PYTORCH_ENABLE_MPS_FALLBACK=0`, `device='cpu'`, `map_location='cpu'`, `PyTorch 2.16.0`, `Python 3.12.12`)  
**Script & Evidence:** [`gate5m_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_audit.py) → [`audit_5m_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5m/audit_5m_cpu.json)  
**Scope:** [`gate5m_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5m_prereg.json), [`gate5m_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5m_prereg.sha256), [`gate5m_model.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_model.py), [`gate5m_verify.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_verify.py), [`gate5m_train_scale.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_train_scale.py), [`gate5m_ptbr.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_ptbr.py), [`gate5m_run.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5m_run.py), all `11` run JSONs, `18` `scratch_nlls/*.npy` arrays, trained `5m_lrg_champ_g6_s42_fp16.pt` (`58.81M`), tokenized PT-BR `train.bin` & `val.bin`, exported `ptbr_champ_g6_fp16.pt`, and [`GATE5M_REPORT.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/GATE5M_REPORT.md).

## Overall Verdict: **`PASS`** *(0 HIGH / 0 MEDIUM / 4 LOW scope & hygiene notes)*

Every mathematical, causal, multimodal streaming, weight-folding, anti-leakage, byte-accounting, and compact-export invariant reproduced cleanly on CPU with **zero failures across all 7 independent audit checks**. All Gate 3F audit action items carried into Gate 5M (`REVIEW_3F` `M1` all-layer `g6` tested inside the full triple stack, `M2` true-median `repeats=5` benchmark, `M3` streaming Multi-Stream continuous-patch prefill-to-decode, and `L2` strict RFC-8259 JSON serialization) are verified closed.

---

## 1. Independently Verified CPU Audit Table

| # | Audit Check | Independent CPU Observation | Threshold / Expected | Status |
|---|---|---|---|---|
| 1 | **Pre-reg SHA-256 & Git Provenance** | `gate5m_prereg.json` SHA-256 `f0da09a51201f239e1f9674dc3221eafbd9f7d41bb06c72ac96f2fa50ddf9911` matches `gate5m_prereg.sha256` & `summary_gate5m.json`. Git commit `c4273dc` strictly precedes all `11` run JSONs (`+518s` before first artifact). | Exact SHA match, 0 predating artifacts | ✅ **PASS** |
| 2 | **Strict RFC-8259 JSON Validation** | Parsed all `17/17` JSON files (`gate5m_prereg.json` + all `results/phase5_gate5m/*.json`) with `parse_constant` rejecting `NaN`/`Infinity`: **`0` violations**. | `0` bare `NaN`/`Infinity` | ✅ **PASS** |
| 3 | **Uniform Splits & Exact Accounting** | `9/9` Track 5M.1 runs exact `282,624` val tokens / `1,143,021` val bytes / `323,584` test tokens. Re-derived `total_params`, `active_params`, `total_w4_ram4_mib`, `total_train_fwd_macs`, and 4K/8K KV bytes match `0.0` error across all 9 runs; all 3 `champ_g6` tiers strictly sub-FLOP (`0.99766`, `0.99459`, `0.99587`) and `tab/act ≤ 1.31× ≤ 3.0×`. | `0.0` accounting error, exact uniform splits | ✅ **PASS** |
| 4 | **Independent OOD N-Gram Bucket Recalculation** | Recomputed from `18` `scratch_nlls/*.npy` arrays: max mean-NLL diff vs run JSON = `4.96e-6`; max `ng2_unseen` delta diff vs `summary_gate5m.json` = `4.58e-6`. Every Medium & Large `ng2_unseen` (`t>0`) delta is strictly `< 0.0` across `2/2` seeds on BOTH `val.bin` and `test.bin`. | `< 1e-4` diff, 0 OOD regression | ✅ **PASS** |
| 5 | **Trained `58.8M` (`5m_lrg_champ_g6_s42`) CPU Verification** | Reloaded `5m_lrg_champ_g6_s42_fp16.pt` on CPU (`fresh seed 99951`): `T=256` causality leak = **`0.00e+00`**, `kv256 = 1.62e-5`, `kv512 (8 SWA wraps) = 2.77e-5`, `true_weight_fold_r1_3f` (all 12 `g_proj` biases folded) = **`2.48e-5`**. Multi-Stream (`P=64 → T=32`): `boundary_leak = 0.00e+00`, `mid_decode_leak = 0.00e+00`, `patch_engram_leak = 0.00e+00`, `interleaved_conv1d_patch_bleed = 0.00e+00`, `step_stream = 1.72e-5`, `chunk_decode = 1.33e-5`. | `0.0` leak/bleed, `< 3e-5` parity | ✅ **PASS** |
| 6 | **PT-BR Zero-Leakage CPU Re-Audit** | Independently fetched `heldout_dedup_texts.json` (`SHA-256: 4f6024a0e094...`, `793` texts, `8,669` 7-grams), decoded all **`503,917`** training sentences from `ptbr_train.bin` and all **`2,000`** validation sentences from `ptbr_val.bin` via `ptbr_truecase_1536.model`: **`0` exact sentence hits and `0` 7-gram hits in BOTH train AND val**. | `0` exact & `0` 7-gram hits | ✅ **PASS** |
| 7 | **Exported PT-BR Rescorer (`ptbr_champ_g6_fp16.pt`) CPU Check** | File size **`29.907 MiB` (`<= 32 MiB`)**, exact SHA-256 match, `direct_ag` cleanly folded (`all(b.direct_ag is None)`). CPU eval on `102,400` val tokens: `val_ppl = 10.473` (exact match to FP32!), `W4-all = 10.697`, `proper_noun_nll = 2.2335`, `causality_leak = 0.00e+00`, `kv_decode_diff = 1.72e-5`, CPU `8-hyp` median latency = `15.16 ms` (`T=32`) / `21.16 ms` (`T=64`). | `<= 32 MiB`, `0.0` leak, exact reload PPL | ✅ **PASS** |

---

## 2. Adversarial Findings & Transparent Caveats (LOW Severity Only)

1. **`L1` — Minor `~0.005M` Rounding Delta in `gate5m_prereg.json` Active-Param Text Annotations:** `gate5m_prereg.json` listed hand-rounded `active_params_m` estimates (`28.3203` vs actual `28.3213`, `58.3386` vs actual `58.3446`, `28.6531` vs `28.6490`, `58.8104` vs `58.8055`). The exact integer parameter counts were simultaneously committed in `gate5m_preflight.json` at commit `c4273dc`, and `GATE5M_REPORT.md` uses the exact verified JSON values throughout.
2. **`L2` — Small Seed Count (`2` Seeds Track 5M.1, `1` Seed Track 5M.2):** Per the Gate 5M spec, Medium/Large scaling used `2` seeds (`42, 43`) and PT-BR used `1` seed (`42`). Consequently, formal paired t-tests are underpowered; conclusions rest on `2/2` directional consistency across every primary & OOD metric (with tight `≤ 0.13` PPL spread on `champ_g6`) building on Gate 3F's 3-seed Holm-significant (`p_holm_pooled ≤ 0.0086`) foundation.
3. **`L3` — Wikipedia PT-BR Validation Proxy vs Blind ASR WER:** Track 5M.2 verifies clean held-out PT-BR Wikipedia perplexity (`-3.50%` FP32, `-4.28%` W4-all, `-5.09%` proper-noun PPL, `-3.76%` diacritic PPL, flat `+0.006` nats on digits) and `14.8–21.2 ms` CPU 8-hyp batch latency, but real downstream FLEURS / Common Voice WER reduction on `bemtevi v2/v3` requires running blind 2,418-clip N-best rescoring on Windows using `ptbr_champ_g6_fp16.pt`.
4. **`L4` — MPS `B=1` Eager Dispatch Gap Persists at `58.8M`:** While folded `5m_lrg_champ_g6` beats dense at CPU `B=1` @4K/8K (`1.04×`/`1.15×`) and MPS/CPU `B=16` @4K/8K (`1.44×–1.83×`), eager Python Engram dispatch still adds `+0.47–0.58 ms/tok` at MPS `B=1` (`3.03` vs `2.46 ms` @4K; `3.16` vs `2.69 ms` @8K) until fused into a Metal/C++ kernel.

---

## 3. Audit Sign-Off

All `7/7` CPU-only verification checks passed without discrepancy. `GATE5M_REPORT.md` matches all raw JSONs and independent CPU measurements cleanly. Temporary bulky files (`tmp_audit_ckpts/`, `tmp_ptbr_data/`, `scratch_nlls/`) are cleared for deletion after audit sign-off.
