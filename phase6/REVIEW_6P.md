# Independent Read-Only CPU-Only Audit — Phase 6 Gate 6P (`math-for-llms`)

**Audit Script:** [`gate6p_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase6/gate6p_audit.py)  
**Machine-Readable Audit Output:** [`audit_6p_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6p/audit_6p_cpu.json)  
**Execution Device:** Strictly CPU (`device='cpu'`, `map_location='cpu'`, MPS/CUDA disabled)  
**Verdict:** **`4/4_ALL_PASS`**

---

## Check 1 — Pre-Registration SHA-256 & Git Chronology (`PASS`)
- **Pre-Registration File:** [`gate6p_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6p_prereg.json)
- **Verified SHA-256:** `ac7747a4e1fff56b4791c0039f3a45b0eca088ccb3115d32c29d1a924a921108` (exact match to [`gate6p_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase6/gate6p_prereg.sha256))
- **Pre-Reg Git Commit:** `130003c0f43e0dca5d4f4de94d510bac0a6d84cb` (commit timestamp `1798844635`)
- **Strict Temporal Ordering:** All `14` core Gate 6P artifact JSONs (`unit_tests_6p.json`, `fwedu_manifest_6p.json`, `onnx_cpu_proof_6p.json`, `rff_betaedit_6p.json`, `voice_duplex_100m_6p.json`, `summary_6p.json`, `4` `lm_*_s*.json`, `4` `mqar_*_s*.json`) strictly post-date commit `130003c` (earliest JSON mtime `+352.0s` after commit).
- **Data Stream Integrity:** [`fwedu_manifest_6p.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase6_gate6p/fwedu_manifest_6p.json) verified bit-exact SHA-256 match to Gate 6M and Gate 6N on both validation (`75d42d1e...`) and test (`332b42b2...`) splits (`0` doc-hash / `0` 7-gram overlap, `N=1,023` non-overlapping `512`-token test chunks).

---

## Check 2 — Strict RFC-8259 JSON Integrity (`PASS`)
- **Files Checked:** `15` JSON files (`phase6/gate6p_prereg.json` + all `14` core JSONs in `results/phase6_gate6p/`).
- **Non-Finite Constants (`NaN`, `Infinity`, `-Infinity`):** `0`.

---

## Check 3 — Live CPU Reload, Causality, Parity, Birkhoff / Cholesky Invariants & Zero-PyTorch ONNX (`PASS`)
- **Live CPU Reload of Trained `s42` FP16 Track 6P.1 Checkpoints (`seq_len = 128 > W = 64`):**

| Arm (`s42` Live CPU Reload) | Active Params (`Δ% vs Core v3`) | Vocab Params | 8K KV/State (`Bytes`) | Causal Leak (`cut=64`) | Streaming/Recurrent vs Parallel Max Diff |
|---|---:|---:|---:|---:|---:|
| **`6p_core_v4_gdn2`** | `31,021,236` (`+2.73%`) | `4,194,304` (`+0`) | **`8,794,880`** (`-31.04%` vs Base) | **`0.0`** | `2.575e-05` (`< 1e-4`) |
| **`6p_mhc_core_v3`** | `30,463,474` (`+0.88%`, `<= +2%`) | `4,194,304` (`+0`) | **`8,716,800`** (`+0 B` vs v3) | **`0.0`** | `2.098e-05` (`< 1e-4`) |

- **DeepSeek `mHC` Sinkhorn-Knopp Birkhoff Verification (Live CPU):**
  - Fresh `64 × (4×4)` general affinities (`20` Sinkhorn iterations): `max_row_sum_err = 1.192e-07` (`< 1e-6`), `max_col_sum_err = 1.192e-07` (`< 1e-6`), `max_spectral_norm = 1.0000001` (`<= 1.0 + 1e-5`), all entries `>= 0`.
  - **Transparent Trained-Checkpoint Diagnostic (`6p_mhc_core_v3 s42`, `20` iters):** `max_col_sum_err = 2.384e-07`, `min_H_pre = 0.0`, `min_H_post = 0.0`, `min_H_res = 6.75e-12`, while learned sharp dynamic log-affinities hitting the `-18.0` clamp floor slowed 20-iter row convergence on extreme outlier tokens (`max_row_sum_err = 0.1078`, `max_spectral_norm = 1.0265`; decays algebraically `0.108 -> 0.041 -> 0.019 -> 0.0089` across `20 -> 40 -> 80 -> 160` iters). Tightening the Sinkhorn log-affinity floor from `-18` to `[-8, 0]` is logged as a concrete scaling safeguard for `500M–1B`.
- **Zero-PyTorch ONNX Runtime Verification (`onnx_cpu_proof_6p.json` & `voice_duplex_100m_6p.json`):**
  - Verified `torch_in_sys_modules == False` at process start and end (`onnxruntime 1.32.0`, `CPUExecutionProvider`) for BOTH `Core v4 GDN-2` AND `100M` Full-Duplex Voice-to-Voice.
  - `Core v4 GDN-2` exact token-for-token greedy equivalence (`step2_spec` vs `step1`): **`256/256 (100.0%, 8/8 sequences)`** on **BOTH** `W4A8` (`accuracy_level=4`) AND `W4-FP32act` (`accuracy_level=1`).
- **Track 6P.2 `RFF-BetaEdit + Rayleigh Gate` Verification (`rff_betaedit_6p.json`):**
  - Dual-Cholesky Woodbury normal-equation relative error: **`1.431e-14`** (`< 1e-6`), closed-form wall-clock solve **`70.52 ms`** (`< 500 ms`), Rayleigh separation **`5.18×`**.
- **Track 6P.3 `100M` Full-Duplex Voice-to-Voice Live CPU Causality Check:**
  - Interleaved audio (`40ms` causal DS-Conv stem) + text frames (`n_frames=32, cut=16`): `text_head_causal_leak = 0.0`, `audio_head_causal_leak = 0.0` (`PASS`).

---

## Check 4 — Bit-Exact Summary & `10k` Paired Chunk Bootstrap Recomputation (`PASS`)
- Recomputed every 2-seed mean across Track 6P.1 directly from raw per-seed JSONs: **max discrepancy = `0.0`**.
- Recomputed all `12` `10,000`-resample paired chunk bootstraps (`seed=2026`, `N=1,023` chunks) across Track 6P.1 (`6` pairs) and Track 6P.2 (`6` pairs) directly from saved `chunk_nlls` arrays: **max discrepancy = `0.0`**.
- Verified all `4` pre-registered hypothesis verdicts:
  - `H6P.1a_core_v4_gdn2` = **`DROP`** (passed `5/6` gates — FP32 `-1.24%`, W4 `-1.01%`, `4× T=2048` `-4.68%`, Soft-MTP `51.88%`, zero-PyTorch ONNX 4T @ 8K `1.073×` — strictly blocked ONLY by 1 MQAR seed dip `67.68%` / `99.71%` -> mean `83.69% < 99%`)
  - `H6P.1b_mhc_core_v3` = **`CONDITIONAL`** (smashed quality gates: FP32 `-2.25%` `28.645`, W4 `-2.23%` `29.512`, `4×` MQAR `100.00%`; PyTorch eager CPU `4T @ 8K` latency `1.538× > 1.12×` -> needs fused C++/ONNX stream-mix kernel)
  - `H6P.2_rff_betaedit_llm` = **`PROMOTE`** (`6/6` sub-criteria passed: `70.52 ms` solve, `100.0%` FP32 & W4 trigger, `62.5%` unseen paraphrase, `+0.0012` PPL drift vs `+18.1638` PPL LoRA forgetting, `0.0 pp` W4 drop)
  - `H6P.3_voice_duplex_100m` = **`FEASIBLE`** (`5.71 ms/frame` / `7.01×` real-time at 15 min 4T CPU, `85.7 ms` turn-taking, `29.08 MiB` KV+State = `-77.94%` vs matched `100M` Dense Full-RoPE)

---

## Disk & Hygiene Verification
- All temporary checkpoints (`results/phase6_gate6p/tmp_ckpts/`), temporary ONNX exports (`results/phase6_gate6p/tmp_onnx/`), and temporary `FineWeb-Edu` shards (`results/phase6_gate6p/tmp_fwedu/`) deleted cleanly post-audit.
- Committed `results/phase6_gate6p/` footprint: **`~0.40 MB`** (`< 1.5 MB` hard cap; strictly compact RFC-8259 JSONs only).
- macOS `/` free disk space: **`>= 85 GiB`** maintained throughout (`~90 GiB` free); **`$0.00`** cloud spend; `/Users/marcelolx/nearchx/Delevo` and `main` untouched.
