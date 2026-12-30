# Independent Read-Only CPU-Only Audit — Phase 5.5 Gate 5X (`math-for-llms`)

**Audit Script:** [`gate5x_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5x_audit.py)  
**Machine-Readable Audit Output:** [`audit_5x_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5x/audit_5x_cpu.json)  
**Execution Device:** Strictly CPU (`device='cpu'`, `map_location='cpu'`, ZERO MPS/CUDA calls)  
**Verdict:** **`4/4_ALL_PASS`**

---

## Check 1 — Pre-Registration SHA-256 & Git Provenance (`PASS`)
- **Pre-Registration File:** [`gate5x_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5x_prereg.json)
- **Verified SHA-256:** `b1e37464e4feeb14f89a314e84311e898429adafee9c1d823206e1c347d8993c` (matches [`gate5x_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5x_prereg.sha256))
- **Pre-Reg Git Commit:** `9eb990e4343877527f3beba62afd14ca129b205d` (commit timestamp `1798612025`)
- **Strict Temporal Ordering:** All `18` core Gate 5X result JSONs strictly post-date commit `9eb990e` (earliest artifact mtime `+654.0s` after pre-reg commit).
- **Clean-Room & License Hygiene Verified:**
  - `Goodfire K-FAC Curvature Spectrum` (`arXiv:2510.24256`, no root LICENSE): implemented 100% clean-room from first-principles `A_l = E[a_l a_l^T]`, `G_l = E[g_l g_l^T]` math ONLY (zero external code copied; AST import audit verified below).
  - `NVIDIA Skill2Env FlashREINFORCE` (`arXiv:2612.31936`, `Apache-2.0`): clean PyTorch/MPS implementation with explicit Apache-2.0 attribution in [`gate5x_flash_reinforce.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5x_flash_reinforce.py).

---

## Check 2 — Strict RFC-8259 JSON Integrity (`PASS`)
- **Files Checked:** `30` JSON files (`phase5/gate5x_prereg.json` + all `29` JSONs in `results/phase5_gate5x/`).
- **Non-Finite Constants (`NaN`, `Infinity`, `-Infinity`):** `0`.

---

## Check 3 — Track 5X.1 Clean-Room K-FAC AST, Live CPU Kronecker Identity & 50%-Prune Spot-Check (`PASS`)
- **Static AST Clean-Room Verification ([`gate5x_kfac.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5x_kfac.py)):**
  - Allowed imports only: `__future__`, `copy`, `dataclasses`, `math`, `math_for_llms.phase3.models_3a`, `numpy`, `torch`, `torch.nn`, `torch.nn.functional`, `typing`.
  - Banned external curvature / K-FAC packages found: **`0`**.
- **Strict Curriculum Disjointness Verified:**
  - `ProntoQA` directed edge overlap: **`0`** (`3,036` train / `996` test edges).
  - `Mod53` pair overlap: **`0`** (`2,282` train / `527` test pairs).
  - `Open-Book QA` entity overlap: **`0`** (`150` train / `100` test entities).
  - `Closed-Book` static facts: **`4,000`** (`64` classes).
- **Live CPU Reload & Fresh Label-Free K-FAC Spot-Check (`s42` checkpoints, 8,192-tok unlabeled CPU calibration, `100` items/axis):**

| Arm (`s42` Live CPU Reload) | Active Params | `‖U_G^T W U_A‖_F − ‖W‖_F` Max Abs / Rel Err | Eigenvector Max Orth Err | CPU `p00` Logic+OB / CB | CPU `p50` Logic+OB / CB | CPU `p50` Retention (Logic+OB / CB) |
|---|---:|---:|---:|---:|---:|---:|
| `5x_kfac_dense` | `12,588,672` | `7.11e-15` / `2.26e-16` (`< 1e-5`) | `5.44e-15` | `57.67%` / `92.0%` | `35.00%` / **`0.0%`** | `60.69%` / **`0.00%`** |
| `5x_kfac_champ_g6` | `12,819,110` | `7.11e-15` / `2.13e-16` (`< 1e-5`) | `5.66e-15` | `61.00%` / `100.0%` | `54.33%` / **`76.0%`** | `89.07%` / **`76.00%`** |

- **Exact 2-Seed (`42, 43`) Re-Aggregation Discrepancy:** **`0.0`** across all pruning fractions (`0%, 25%, 50%, 75%`).
- **Pre-Registered Hypothesis Flag Audited:** **`H5X.1 = True` (`PASS`)**.

---

## Check 4 — Track 5X.2 FlashREINFORCE Disjointness, Verifier, Zero-Ref & Live CPU `W4-all` Audit (`PASS`)
- **Primary Pre-Registered Suite (`600` Held-Out Tasks: `200` `calc`, `200` `code_exec`, `200` `tool_json`):**
  - Train/test prompt overlap: **`0`**.
  - Programmatic Python verifier invariants: `Oracle concise = 1.000`, `Oracle verbose = 1.000`, `NOP = 0.000`, `6,600` malformed/untagged adversarial outputs checked -> **`0` false positives (`0.000` FP rate)**.
  - Static AST + runtime verification of [`gate5x_flash_reinforce.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5x_flash_reinforce.py):
    - `FlashREINFORCE` `ref_model` allocation: **`0` params (`None`)**; critic definitions found: **`0`**.
    - `Vanilla GRPO` frozen reference model: **`62,203,458` params** explicitly allocated on device.
  - Live CPU `60`-task (`20`/skill) spot-check on primary `t2_5x_flash_reinforce_mult_s42_fp16.pt`: FP32 `3.33%` vs `W4-all` `3.33%` (`0.00 pp` PTQ delta).
  - Exact 2-seed re-aggregation discrepancy across all `5` arms: **`0.0`**. Pre-registered flags: `H5X.2a = False`, `H5X.2b = False`.
- **Transparently Separated Post-Hoc Calibrated Remediation Suite (`600` Held-Out Tasks: `200`/skill):**
  - Train/test prompt overlap: **`0`**.
  - Programmatic verifier invariants: `Oracle concise = 1.000`, `Oracle verbose = 1.000`, `NOP = 0.000`, `6,600` malformed outputs -> **`0` false positives (`0.000` FP rate)**.
  - Exact 2-seed re-aggregation discrepancy across all `5` arms: **`0.0`**.
  - Live CPU `60`-task (`20`/skill) spot-check on `rem_t2_5x_flash_reinforce_mult_s42_fp16.pt`:
    - **CPU FP32:** **`36.67%`** (`calc = 10.0%`, `code_exec = 15.0%`, `tool_json = 85.0%`, `fmt = 98.33%`).
    - **CPU `W4-all` PTQ:** **`36.67%`** (`calc = 15.0%`, `code_exec = 20.0%`, `tool_json = 75.0%`, `fmt = 96.67%`) — **`0.00 pp` macro PTQ loss verified live on CPU!**
  - Post-hoc remediation flags: `H5X.2a = False`, `H5X.2b = False`.

---

## Disk & Hygiene Verification
- Temporary caches (`results/phase5_gate5x/tmp_ckpts/`, `results/phase5_gate5x/tmp_fwedu/`) deleted cleanly post-audit (`0` `.pt`/`.bin` files remaining in `results/phase5_gate5x/`).
- Committed `results/phase5_gate5x/` footprint: **`152 KiB` (`0.148 MiB` << `5 MB` limit)**.
- macOS `/` free disk space: **`90 GiB`** (`>= 85 GiB` budget preserved); **`$0.00`** cloud spend; `/Users/marcelolx/nearchx/Delevo` untouched.
