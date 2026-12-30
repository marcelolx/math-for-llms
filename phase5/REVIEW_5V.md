# Independent Read-Only CPU-Only Audit — Phase 5.5 Gate 5V (`math-for-llms`)

**Audit Script:** [`gate5v_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5v_audit.py)  
**Machine-Readable Audit Output:** [`audit_5v_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5v/audit_5v_cpu.json)  
**Execution Device:** Strictly CPU (`device='cpu'`, `map_location='cpu'`, ZERO MPS/CUDA calls)  
**Verdict:** **`4/4_ALL_PASS`**

---

## Check 1 — Pre-Registration SHA-256 & Git Provenance (`PASS`)
- **Pre-Registration File:** [`gate5v_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5v_prereg.json)
- **Verified SHA-256:** `9fb71790b0c3587f861898946452b9101458284102bbbc50f54343d21a74496c` (matches [`gate5v_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5v_prereg.sha256))
- **Pre-Reg Git Commit:** `00cf1e69723f9a92ca4757399a31fde6d7baec6a` (commit timestamp `1798580395`)
- **Strict Temporal Ordering:** All `17` core Gate 5V artifact JSONs strictly post-date commit `00cf1e6` (earliest JSON mtime `+83.4s` after commit).
- **Clean-Room & License Hygiene Verified:**
  - `CyFA` (`arXiv:2609.36259v2`, MIT), `HorizonKV` (MIT), and `engram-lse` (`Apache-2.0`) implemented cleanly in pure PyTorch/NumPy with zero CUDA/Triton dependency.
  - `2.50-bpw` `Log2Bit` & `2.25-bpw` Base-3 Ternary `Engram` implemented 100% clean-room from first-principles Gaussian Lloyd-Max / base-3 quantization math (zero HydraStream code copied).
  - 2-level `16 → 256` `Hierarchical FFN-Memories` implemented 100% clean-room from paper algorithmic principles (zero Apple Sample Code copied).

---

## Check 2 — Strict RFC-8259 JSON Integrity (`PASS`)
- **Files Checked:** `27` JSON files (`phase5/gate5v_prereg.json` + all `26` JSONs in `results/phase5_gate5v/`).
- **Non-Finite Constants (`NaN`, `Infinity`, `-Infinity`):** `0`.

---

## Check 3 — Track 5V.1 Live CPU Reload, Causality, Parity & 2-Seed Re-Aggregation (`PASS`)
Live CPU reload of trained `s42` FP16 checkpoints across all 3 Track 5V.1 arms (`seq_len = 160`, exceeding both `W = 64` SWA eviction and `m = 127` cyclic shift):

| Arm (`s42` Live CPU Reload) | Active Params | Causal Leak (`cut=80`) | Recurrent vs Parallel Max Diff | CyFA `δ_t` Stop-Grad (`dδ/dx = 0`) | 2-Seed Re-Agg Discrepancy |
|---|---:|---:|---:|:---:|---:|
| `5v_champ_g6_swa` | `28,649,026` | **`0.0`** | `1.812e-05` (`< 1e-4`) | — | `0.0` |
| `5v_champ_g6_swa_hkv` | `28,649,026` (`+0`) | **`0.0`** | `1.717e-05` (`< 1e-4`) | — | `0.0` |
| `5v_champ_g6_cyfa` | `28,654,166` | **`0.0`** | `1.812e-05` (`< 1e-4`) | **Verified (`True`)** | `0.0` |

- Bit-exact 2-seed (`42, 43`) re-aggregation confirmed (`0.0` discrepancy) for FineWeb-Edu FP32/W4 PPL and `4× OOD` MQAR across all 3 arms.
- Pre-registered hypothesis flags audited: `H5V.1a (CyFA) = False`, `H5V.1b (HorizonKV) = False`.

---

## Check 4 — Track 5V.2 Complete 3-Tier Memory Stack Live CPU Audit (`PASS`)

### 4.1 Tier 1 — Clean-Room `2.50-bpw` Log2Bit / `2.25-bpw` Ternary Packing & `engram-lse` `DeltaStore`/`tombstone_mask`
- Executed live on CPU using trained `5v_champ_g6_swa` `s42` Engram table 0 (`131,072 × 32`):
  - **Log2Bit exact bit-budget (incl. FP16 per-row scales):** **`2.500 bpw`** (`1,310,720 B` per table = `10.000 MiB` total for 8 tables), pack/unpack max error = **`0.0`**.
  - **Base-3 Ternary exact bit-budget (incl. FP16 scales):** **`2.250 bpw`** (`1,179,648 B` per table = `9.000 MiB` total), pack/unpack max error = **`0.0`**.
  - **`engram-lse` `DeltaStore` + `tombstone_mask` (`1,000`-fact live benchmark: `200` insert, `100` update, `100` delete/tombstone, `600` untouched):**
    - Base array write-protection (`flags.writeable = False`): verified.
    - Stale-fact leakage: **`0.00%`**.
    - Untouched base N-gram max drift: **`0.00e+00`**.
    - Live CPU lookup latency: **`3.909 µs/step`** (`<< 20 µs` target).

### 4.2 Tier 2 — Clean-Room 2-Level Apple `Hierarchical FFN-Memories` (`16 → 256`)
- Live CPU reload of `tier2_prefix_router.npz` + `tier2_hier_posthoc_s42_audit.pt` on frozen `5v_champ_g6_swa` `s42`:
  - **Prefix-only causal leak (`cut=40` inside prefix):** **`0.0`**.
  - **Post-prefix causal leak (`cut=200`):** **`0.0`**, with exact route invariance (`True`).
  - **Active FFN-Memory overhead:** `2,752,512` active params = **`9.61%`** of `28.65M` backbone (`< 15%` limit, fetched once per document/session).
  - **Bit-exact 2-seed re-aggregation discrepancy:** `0.0`. Pre-registered `H5V.2a = False`.

### 4.3 Tier 3 — `K=4` Span-Write `Forget-Sparse FWEM` (`0.3779 MiB` INT8 + `5.000 KiB` Verbatim, ZERO Shortcuts)
- **3-way zero dataset overlap (`train`/`val`/`eval`):** programmatically verified (`0/0/0`).
- **Strict disjoint-val composite early-stop (`0.7 * gist + 0.3 * verb`):** verified bit-exact argmax against `val_history` on both seeds `42, 43`.
- **Live CPU reload of frozen `5v_champ_g6_swa` `s42` + primary `5v_tier3_adapter_bestval_s42_fp16.pt`:**
  - `gate_fc1.in_features == 512`, `0` banned shortcuts (`hit_m2`, `m_tok_res`, `v_res`, `REL_CODE`/`Q_CODE`).
  - `Mem-Off` LM max diff: **`0.00e+00`**; FWEM INT8 bytes: **`396,288 B`** (`0.3779 MiB`); Verbatim bytes: **`5,120 B`** (`5.000 KiB`).
  - Slot orthonormality max error: **`4.80e-07`** (`< 1e-5`); WY vs sequential max diff: **`1.19e-06`** (`< 1e-5`).
  - Live 16-episode CPU spot-check: `On Gist = 43.75%`, `On Verb = 9.38%`, `NoXAttn Gist = 4.69%`, `Gate=0 Verb = 0.00%`.
  - Pre-registered `H5V.2b = False` (2-seed re-aggregation discrepancy `0.0`).
- **Live CPU reload of clearly labeled post-hoc anti-collapse remediation `5v_tier3_anticollapse_bestval_s42_fp16.pt`:**
  - `Mem-Off` LM max diff: **`0.00e+00`**.
  - Live 16-episode CPU spot-check: `On Gist = 56.25%`, `On Verb = 78.12%`, `NoXAttn Gist = 6.25%`, `Gate=0 Verb = 0.00%` (2-seed re-aggregation discrepancy `0.0`).

---

## Disk & Hygiene Verification
- Temporary caches (`results/phase5_gate5v/tmp_fwedu/`, `results/phase5_gate5v/tmp_ckpts/`) deleted cleanly post-audit.
- Committed `results/phase5_gate5v/` footprint: **`176 KiB` (`0.172 MiB` << `5 MB` limit)**.
- macOS `/` free disk space: **`89 GiB`** (`>= 85 GiB` budget preserved); **`$0.00`** cloud spend; `/Users/marcelolx/nearchx/Delevo` untouched.
