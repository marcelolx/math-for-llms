# Independent Read-Only CPU-Only Audit: Phase 5 — Gate 5Q (`REVIEW_5Q.md`)

**Audit Script:** [`src/math_for_llms/phase5/gate5q_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5q_audit.py)  
**Machine-Readable Audit Output:** [`results/phase5_gate5q/audit_5q_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5q/audit_5q_cpu.json)  
**Execution Device:** Strictly `CPU` (`CPUExecutionProvider`, zero MPS/CUDA calls, zero training or file mutation outside `audit_5q_cpu.json`).  
**Verdict:** **`ALL_5_CHECKS_PASS`** (0 blockers, 0 discrepancies).

---

## 1. Summary of 5 Independent CPU Verification Checks

| # | Audit Check | Independent Verification Method | Result |
|---|---|---|---|
| **1** | **Pre-Registration & Git Provenance** | Recomputed SHA-256 of [`phase5/gate5q_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5q_prereg.json) vs [`phase5/gate5q_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5q_prereg.sha256), verified git commit timestamp strictly precedes all 10 Gate 5Q run JSONs. | **PASS** (`d7b825c`, `SHA-256: b08b86a2...`, `+499.0s` before earliest artifact JSON) |
| **2** | **Strict RFC-8259 JSON Integrity** | Parsed all 14 Gate 5Q JSON files with `parse_constant` rejecting `NaN`/`Infinity`/`-Infinity`. | **PASS** (`14/14` valid, `0` non-finite constants) |
| **3** | **Track 5Q.1 Zero-PyTorch ONNX Parity & Blind WER** | Verified static zero-`torch` imports in [`gate5q_onnx_runtime.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5q_onnx_runtime.py), exact SHA-256 & byte budgets (`<= 4.5 MiB` Engram, `<= 12.0 MiB` total), ran fresh zero-PyTorch subprocess (`assert 'torch' not in sys.modules`) on 32 blind hypotheses + 8 causality probes, and independently recomputed blind 2,418-clip 4-split WER + 10,000-resample paired cluster bootstraps from `nbest_scores_onnx_v3_w4a8.json.gz`. | **PASS** (`6.8491 + 4.5000 = 11.3507 MiB`, live zero-PyTorch diff `8.9e-5` max / `9.0e-6` mean, `max_pad_leak = 0.0`, recomputed blind 4-mean **`9.447%`**, `0.0` pp discrepancy vs report) |
| **4** | **Track 5Q.2 Zero-Leakage & 10,000-Bootstrap Re-Audit** | Independently decoded ALL `1,961,933` tokenized PT-BR train sentences + `2,000` val sentences directly from `ptbr_v3_train.bin` / `ptbr_v3_val.bin` against fresh `heldout_dedup_texts.json`; re-ran exact val-only tuning grid (`val_clean + val_spk` ONLY) and all 10,000-resample paired cluster bootstraps vs `beam8` AND vs `5p_v3` for single-model (`fp32`, `w4a8_all`, `rel_fkl_w4_all`) & 2-model ensemble (`5p_15m + 5q_28m`). | **PASS** (`0` exact & `0` 7-gram hits across `1,961,933` train + `2,000` val sentences; bit-exact locked weights; **`0.0`** discrepancy across all WERs & bootstrap p-values) |
| **5** | **Track 5Q.3 Permissive Python Code Zero-Overlap & Sub-FLOP Audit** | Verified strictly permissive license set (`apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `mit` only), `0` repo overlap & `0` file-hash overlap across all 3 split pairs, `>= 200k` eval tokens (`262,037` val / `261,434` test), independent MAC ratio recomputation, and bit-exact re-aggregation of 2-seed means from raw per-seed JSONs. | **PASS** (`0/0/0` repo & file overlap, `MAC = 0.97182x` strictly sub-FLOP, seed means bit-exact) |

---

## 2. Detailed Audit Findings & Honest Assessment

### 2.1 Zero-PyTorch ONNX Runtime CPU Proof (Track 5Q.1)
- **No hidden PyTorch dependency:** [`gate5q_onnx_runtime.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5q_onnx_runtime.py) imports only stdlib, `numpy`, `onnxruntime`, and `sentencepiece`. Both the Track 5Q.1 evaluation subprocess and the independent Track 5Q.1 audit subprocess verified `"torch" not in sys.modules` before and after loading `PureOnnxPTBRRescorer` and executing `CPUExecutionProvider`.
- **Exact algebraic graph equivalence + honest W4A8 delta:** The diagnostic `accuracy_level=1` (`W4-FP32act`) ONNX graph matches PyTorch `rel_fkl` `W4-FP32act` to `7.06e-5` nats/tok (`max = 0.0086` over ~54-token utterances), confirming zero bugs in packed-INT4 `tok_emb` unpack, fused QKVG / Gate+Up / Engram-KV `MatMulNBits`, RoPE, SWA64/Global-NoPE masks, `g6` gates, causal `Conv1d(k=4)`, and NumPy bit-packed INT4 Engram hashing. The production `accuracy_level=4` (`W4A8`) graph uses ORT MLAS hardware dynamic INT8 activation quantization (`0.00369` nats/tok mean diff vs PyTorch dynamic A8) and reproduces **`9.447%`** blind 4-split WER (`-0.006 pp` vs Gate 5P's `9.453%`) at **`12.65 ms`** (`threads=6`) / **`14.27 ms`** (`threads=4`).

### 2.2 Negative Result Integrity on Track 5Q.2 (`H5Q.2`)
- **Zero cherry-picking or post-hoc retuning:** Independent re-execution of `tune_weights_on_val_only` confirmed that `5q_ptbr_28m_100mtok` selected its weights strictly on `val_clean + val_spk` (where it genuinely improved over `5p_v3`: `7.87%` vs `8.00%` `rel_fkl`), and then honestly regressed on blind `cv_test_spk` (`12.23%` vs `11.66%`), yielding `9.685%` vs `9.452%` (`+0.233 pp`, `p = 0.0124`).
- **Pre-registered promotion gate honored:** Because `5q_ptbr_28m_100mtok` did not achieve `p < 0.05` improvement over `5p_ptbr_15m_100mtok`, no v4 artifact was promoted and `5p_ptbr_15m_100mtok`'s `11.351 MiB` ONNX W4A8 bundle remains the sole promoted rescorer.
- **Note on architecture naming:** In [`gate5q_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5q_prereg.json) and [`GATE5Q_REPORT.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/GATE5Q_REPORT.md), `5q_ptbr_28m_100mtok` uses the exact `28.6M` WikiText-8k architecture dimensions (`d=512, 8L, 8h/2kv, mlp=1536`), which at `vocab=1536` has `25,241,154` active parameters (`33,629,762` total, `16.984 MiB` W4+RAM4) — transparently documented alongside `5p_ptbr_15m_100mtok`'s `13,419,954` active parameters at `vocab=1536`.

### 2.3 Python Code Transfer Audit (Track 5Q.3)
- **Strict contamination guard:** All 7,170 kept files across train/val/test carry strictly permissive licenses (`apache-2.0`, `mit`, `bsd-3-clause`, `bsd-2-clause`), zero autogenerated files, zero duplicate content hashes, and zero overlapping repositories across train/val/test (`0/0/0`).
- **Caveat noted for completeness:** Track 5Q.3 ran 2 seeds (`42, 43`, matching pre-registration) at `12.8M` active (`12.29M` tokens). Both seeds individually show identical direction across every metric (`code_val`, `code_test`, FP32, `W4-all`, `rel_fkl W4`, `E8-4bit`, and `T=512 → 1024 → 2048` extrapolation).

---

## 3. Final Sign-Off

All 5 independent read-only CPU-only checks in [`gate5q_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5q_audit.py) **PASSED** with `0.0` numerical discrepancy. Ready for final temp-checkpoint cleanup, disk-space verification (`>= 90 GiB` free, `< 55 MB` retained footprint), commit, and push to `origin phase5-gate5q`.
