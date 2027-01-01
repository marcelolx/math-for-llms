# Independent Read-Only CPU-Only Audit — Phase 6 Gate 6M (`math-for-llms`)

**Audit Script:** [`gate6m_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase6/gate6m_audit.py)  
**Machine-Readable Audit Output:** [`audit_6m_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6m/audit_6m_cpu.json)  
**Execution Device:** Strictly CPU (`device='cpu'`, `map_location='cpu'`, MPS/CUDA disabled)  
**Verdict:** **`4/4_ALL_PASS`**

---

## Check 1 — Pre-Registration SHA-256 & Git Chronology (`PASS`)
- **Pre-Registration File:** [`gate6m_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6m_prereg.json)
- **Verified SHA-256:** `10ea090f3ff4872e7c306b05f4f544ddea619e428bee0382fd2d4e1e518aa6d9` (exact match to [`gate6m_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6m_prereg.sha256))
- **Pre-Reg Git Commit:** `a4c233bbc612a5fc7635878cdf6254cac9b2c469` (commit timestamp `1798739188`)
- **Strict Temporal Ordering:** All `27` core Gate 6M artifact JSONs (`unit_tests_6m.json`, `fwedu_manifest_6m.json`, `summary_6m.json`, `14` `lm_*_s*.json`, `10` `mqar_*_s*.json`) strictly post-date commit `a4c233b` (earliest JSON mtime `+22.6s` after commit).

---

## Check 2 — Strict RFC-8259 JSON Integrity (`PASS`)
- **Files Checked:** `28` JSON files (`phase6/gate6m_prereg.json` + all `27` JSONs in `results/phase6_gate6m/`).
- **Non-Finite Constants (`NaN`, `Infinity`, `-Infinity`):** `0`.

---

## Check 3 — Live CPU Optimizer Math, Checkpoint Reload, Causality, Parity & KV/Param Invariants (`PASS`)
- **Live CPU Optimizer Verification:**
  - `Polar Express` (`arXiv:2505.16932`): strictly lower `||O^T O - I||_F` than standard 5-step Newton-Schulz on all 8/8 `512×512` & `512×1536` Gaussian/ill-conditioned FP32 & BF16 cases (`True`).
  - `NorMuon` (`arXiv:2510.05491`): exact Frobenius norm preservation (`0.0` drift) and row-norm variance equalization (`True`).
- **Live CPU Reload of Trained `s42` FP16 Checkpoints (`seq_len = 128 > W = 64`):**

| Arm (`s42` Live CPU Reload) | Active Params | Vocab Params | 8K KV (`Bytes`, ratio) | Causal Leak (`cut=64`) | Streaming vs Parallel Max Diff |
|---|---:|---:|---:|---:|---:|
| `6m_base_champ_g6` | `28,649,026` | `4,194,304` | `12,752,896` (`1.0000×`) | **`0.0`** | `1.717e-05` (`< 1e-4`) |
| `6m_normuon` | `28,649,026` | `4,194,304` | `12,752,896` (`1.0000×`) | **`0.0`** | `1.669e-05` (`< 1e-4`) |
| `6m_polar_normuon` | `28,649,026` | `4,194,304` | `12,752,896` (`1.0000×`) | **`0.0`** | `1.526e-05` (`< 1e-4`) |
| `6m_canon_abcd` | `28,755,522` (`+0.37% < 0.5%`) | `4,194,304` | `12,912,640` (`1.0125×`) | **`0.0`** | `2.193e-05` (`< 1e-4`) |
| `6m_satformer` | `28,655,182` (`+0.02%`) | `4,194,304` | **`12,752,896` (`1.0000×`)** | **`0.0`** | `1.907e-05` (`< 1e-4`) |
| `6m_svformer_kv` | `28,517,954` (`-0.46%`) | `4,194,304` | **`8,558,592` (`0.6711×`, `-32.89%`)** | **`0.0`** | `2.098e-05` (`< 1e-4`) |
| `6m_soft_mtp` | `30,223,426` | **`4,194,304` (`+0`)** | `12,752,896` (`1.0000×`) | **`0.0`** | `1.907e-05` (`< 1e-4`) |

---

## Check 4 — Bit-Exact Summary & `10k` Paired Chunk Bootstrap Recomputation (`PASS`)
- Recomputed every 2-seed FP32 PPL, `W4-all` PTQ PPL, `4× T=2048` PPL, and `4×` OOD MQAR average directly from raw per-seed JSONs: **max discrepancy = `0.0`**.
- Recomputed every `10,000`-resample paired chunk bootstrap (`seed=2026`, `N=1,023` chunks) for both FP32 and `W4-all` directly from saved `chunk_nlls` arrays: **max discrepancy = `0.0`**.
- Verified all 6 pre-registered hypothesis gates: `H6M.2b_svformer_kv = PASS (PROMOTE)`, `H6M.2c_soft_mtp = PASS (PROMOTE)`, `H6M.1_normuon = FAIL`, `H6M.1_polar_normuon = FAIL`, `H6M.2a_canon_abcd = FAIL`, `H6M.2b_satformer = FAIL`.

---

## Disk & Hygiene Verification
- Temporary checkpoints (`results/phase6_gate6m/tmp_ckpts/`) and temporary `FineWeb-Edu` shards (`results/phase6_gate6m/tmp_fwedu/`) deleted cleanly post-audit.
- Committed `results/phase6_gate6m/` footprint: **`< 1.0 MB`** (strictly RFC-8259 JSONs only).
- macOS `/` free disk space: **`>= 85 GiB`** preserved; **`$0.00`** cloud spend; `/Users/marcelolx/nearchx/Delevo` untouched.
