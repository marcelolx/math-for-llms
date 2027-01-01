# Independent Read-Only CPU-Only Audit — Phase 6 Gate 6N (`math-for-llms`)

**Audit Script:** [`gate6n_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase6/gate6n_audit.py)  
**Machine-Readable Audit Output:** [`audit_6n_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6n/audit_6n_cpu.json)  
**Execution Device:** Strictly CPU (`device='cpu'`, `map_location='cpu'`, MPS/CUDA disabled)  
**Verdict:** **`4/4_ALL_PASS`**

---

## Check 1 — Pre-Registration SHA-256 & Git Chronology (`PASS`)
- **Pre-Registration File:** [`gate6n_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6n_prereg.json)
- **Verified SHA-256:** `023105c20538ac6c0c1361fdb690fea169d23f064b54dd0c03a9d06e7000d7df` (exact match to [`gate6n_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6n_prereg.sha256))
- **Pre-Reg Git Commit:** `7d51bee7f5c5af4a929e0cf7c1261741276607c7` (commit timestamp `1798793046`)
- **Strict Temporal Ordering:** All `22` core Gate 6N artifact JSONs (`unit_tests_6n.json`, `fwedu_manifest_6n.json`, `onnx_cpu_proof_6n.json`, `summary_6n.json`, `2` `spinquant_6n_s*.json`, `12` `lm_*_s*.json`, `4` `mqar_*_s*.json`) strictly post-date commit `7d51bee` (earliest JSON mtime `+71.2s` after commit).
- **Data Stream Integrity:** `fwedu_manifest_6n.json` verified bit-exact SHA-256 match to Gate 6M on both validation (`75d42d1e...`) and test (`332b42b2...`) splits (`0` doc-hash / `0` 7-gram overlap, `N=1,023` non-overlapping `512`-token test chunks).

---

## Check 2 — Strict RFC-8259 JSON Integrity (`PASS`)
- **Files Checked:** `23` JSON files (`phase6/gate6n_prereg.json` + all `22` JSONs in `results/phase6_gate6n/`).
- **Non-Finite Constants (`NaN`, `Infinity`, `-Infinity`):** `0`.

---

## Check 3 — Live CPU Reload, Causality, Parity, ParetoQ Levels, SpinQuant Orthogonality & Zero-PyTorch ONNX (`PASS`)
- **Live CPU Reload of Trained `s42` FP16 Track 6N.1 Checkpoints (`seq_len = 128 > W = 64`):**

| Arm (`s42` Live CPU Reload) | Active Params (`Δ% vs 28.65M`) | Vocab Params | 8K KV/State (`Bytes`, Δ vs Base) | Causal Leak (`cut=64`) | Streaming/Recurrent vs Parallel Max Diff |
|---|---:|---:|---:|---:|---:|
| **`6n_core_v3`** | `30,197,826` (`+0` vocab) | `4,194,304` (`+0`) | **`8,716,800` (`-31.65%`)** | **`0.0`** | `1.907e-05` (`< 1e-4`) |
| **`6n_gdn2_hybrid`** | `29,366,964` (`+2.51%`, within `±3%`) | `4,194,304` (`+0`) | **`8,675,072` (`-31.98%`)** | **`0.0`** | `2.098e-05` (`< 1e-4`) |

- **Live CPU Reload of Trained `s42` `ParetoQ` Checkpoints (Exact Discrete Levels & Iso-Byte Packing):**
  - `6n_58m_paretoq_2bit` (`53,166,946` active): exact quantized weight levels **`[-1.5, -0.5, 0.5, 1.5]`**, packed non-emb linear = **`12.5178 MiB`** (**`0.9846×`** vs `6n_core_v3` W4 `12.7134 MiB`, `<= 1.05×`!).
  - `6n_58m_paretoq_158bit` (`53,166,946` active): exact quantized weight levels **`[-1.0, 0.0, 1.0]`**, packed non-emb linear = **`10.2088 MiB`** (**`0.8030×`** vs `6n_core_v3` W4 `12.7134 MiB`).
- **Live CPU Reload of Trained `s42` `SpinQuant` W4A4 Cayley Rotations on `6n_core_v3`:**
  - `||R_1^T R_1 - I||_F = 7.369e-06` (`< 1e-5`), `max_l ||R_2^T R_2 - I||_F = 1.313e-06` (`< 1e-5`).
  - Live CPU FP32 rotation invariance: `max_abs_logit_diff = 2.766e-05` (`< 1e-4`), `mean_abs_logit_diff = 2.585e-06`.
- **Zero-PyTorch ONNX CPU Proof Verification (`onnx_cpu_proof_6n.json`):**
  - Verified `torch_in_sys_modules == False` at process start and end (`onnxruntime 1.32.0`, `CPUExecutionProvider`).
  - Exact token-for-token greedy equivalence verified `256/256 (100.0%)` on the identical compiled `step2` graph (`accuracy_level=1`, `51.52%` accept) and `244/256 (95.31%)` under `W4A8` (`accuracy_level=4`, `7/8` prefixes `100%` bit-exact; 1 single tie-flip on a `0.0163` logit margin due to non-associative FP32 attention sum crossing an INT8 `0.5` rounding boundary).

---

## Check 4 — Bit-Exact Summary & `10k` Paired Chunk Bootstrap Recomputation (`PASS`)
- Recomputed every 2-seed mean across Track 6N.1, Track 6N.2a, and Track 6N.2b directly from raw per-seed JSONs: **max discrepancy = `0.0`**.
- Recomputed every `10,000`-resample paired chunk bootstrap (`seed=2026`, `N=1,023` chunks) directly from saved `chunk_nlls` arrays: **max discrepancy = `0.0`**.
- Verified all 4 pre-registered hypothesis gates:
  - `H6N.1a_core_v3` = **`PROMOTE`** (`pass = True`)
  - `H6N.1b_gdn2_hybrid` = **`PROMOTE`** (`pass = True`)
  - `H6N.2a_paretoq_isobyte` = **`CONDITIONAL`** (`2-bit = CONDITIONAL`, `1.58-bit = DROP`)
  - `H6N.2b_spinquant_cayley` = **`DROP`** (`w4_wins = False`, `w4a4_wins = False` vs `RS1`)

---

## Disk & Hygiene Verification
- All temporary checkpoints (`results/phase6_gate6n/tmp_ckpts/`), temporary ONNX bundles (`results/phase6_gate6n/tmp_onnx/`), and temporary `FineWeb-Edu` shards (`results/phase6_gate6n/tmp_fwedu/`) deleted cleanly post-audit.
- Committed `results/phase6_gate6n/` footprint: **`< 1.5 MB`** (strictly compact RFC-8259 JSONs only).
- macOS `/` free disk space: **`>= 85 GiB`** maintained throughout (`~90 GiB` free); **`$0.00`** cloud spend; `/Users/marcelolx/nearchx/Delevo` and `main` untouched.
