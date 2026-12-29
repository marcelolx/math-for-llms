# Independent Read-Only CPU-Only Audit: Phase 5.5 — Gate 5U (`REVIEW_5U.md`)

**Audit Script:** [`src/math_for_llms/phase5/gate5u_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5u_audit.py)  
**Machine-Readable Audit Output:** [`results/phase5_gate5u/audit_5u_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5u/audit_5u_cpu.json)  
**Execution Device:** Strictly `CPU` (`device='cpu'`, `map_location='cpu'`, zero MPS/CUDA calls, zero training or file mutation outside `audit_5u_cpu.json`).  
**Verdict:** **`4/4_ALL_PASS`** (`0` blockers, `0.0` re-aggregation discrepancy across both tracks).

---

## 1. Summary of 4 Independent CPU Verification Checks

| # | Audit Check | Independent Verification Method | Result |
|---|---|---|---|
| **1** | **Pre-Registration & Git Provenance** | Recomputed SHA-256 of [`phase5/gate5u_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5u_prereg.json) vs [`phase5/gate5u_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5u_prereg.sha256); verified git commit timestamp (`19278cc`) strictly precedes all `40` Gate 5U run result JSONs. | **PASS** (`19278cc`, `SHA-256: 985f60ec...`, earliest run JSON `+224.8s` after commit) |
| **2** | **Strict RFC-8259 JSON Integrity** | Parsed all `42` Gate 5U JSON files (`gate5u_prereg.json` + `41` JSONs under `results/phase5_gate5u/`) with `parse_constant` rejecting bare `NaN`/`Infinity`/`-Infinity`. | **PASS** (`42/42` valid, `0` non-finite constants) |
| **3** | **Track 5U.1 Zero-Overlap, Clean-Room AST Audit, Live CPU Reload (`s42`) & 2-Seed Re-Aggregation** | Independently re-ran `verify_deduction_zero_overlap()` on `ProntoQA` & `Forking Mazes` (`0` entity/edge/chain overlap); ran Python AST identifier/attribute audit on `CleanRoomLLDHead` confirming ZERO `SIGReg`, ZERO EMA, ZERO `BatchNorm`, and ZERO `.detach()`/`stop_grad`; live CPU reload of trained `5u_lld_clean` (`s42` PQ & MZ) and `5u_let_vmf` (`s42` MZ) checkpoints verifying exact Theorem 2 ELBO identity (`L_ELBO == L_CE + L_diff + L_prior`), LatentLab `_batch_center_tokens()` `eRank`, Shannon reverse waterfilling ratio, `W4-all` PTQ 32-sample spot-checks, `LeT` `gate_stopgrad=True` & `κ = 8√384`, and bit-exact 2-seed (`42, 43`) re-aggregation against `summary_5u1_probabilistic_latents.json`. | **PASS** (`all_zero_overlap = True`, `clean_room_lld = True`, `ELBO err = 1.55e-07`, `LLD CPU c_eRank = 59.21`, `LLD CPU WF = 2.387×`, `LLD W4 PQ32 = 56.25% / MZ32 = 0.0%`, `LeT CPU c_eRank = 50.55`, `LeT W4 MZ32 = 93.75%`, `2-seed diff = 0.0`) |
| **4** | **Track 5U.2 Live CPU Reload (`s42`), Exact `1.0×` Last-Loop KV, `0.0` Causal Leak, Polyphase Invariants & 2-Seed Re-Aggregation** | Live CPU reload of trained `5u_dory_elr_champ_g6` (`s42`) and `5u_dory_polyphase_champ_g6` (`s42`) checkpoints verifying `0.0` causal leak on both parallel and streaming last-loop KV passes, exact `1.000×` KV parity (`kv_bytes_k4 == kv_bytes_k1` and `kv_bytes_k3 == kv_bytes_k1`), non-zero learned 2-vector Polyphase ellipse `(a, b)`, exact `log-mean-prob` normalization (`sum(exp(log_p_mix)) == 1.0`), `λ = 0.05` sparsity gate, exact active parameter counts (`17,885,794` / `17,887,331`), and bit-exact 2-seed (`42, 43`) re-aggregation across all 4 arms against `summary_5u2_dory_polyphase.json`. | **PASS** (`dory_par_leak = 0.0`, `dory_kv_leak = 0.0`, `dory_kv_ratio = 1.0`, `poly_par_leak = 0.0`, `poly_kv_leak = 0.0`, `poly_kv_ratio = 1.0`, `ellipse_norms = (a: 1.4177, b: 1.4474)`, `prob_err = 1.48e-05`, `λ = 0.05`, `2-seed diff = 0.0`) |

---

## 2. Audit Patch Note & Scientific Integrity Verification

1. **Audit Script Clean-Room AST Fix (`gate5u_audit.py`):** During the initial audit run, the raw string check `assert "sigreg" not in inspect.getsource(CleanRoomLLDHead).lower()` tripped on `CleanRoomLLDHead`'s own docstring stating `"Strictly ZERO β-KL, ZERO stop_grad, ZERO EMA, ZERO SIGReg, ZERO BatchNorm!"`. We upgraded Check 3 in [`gate5u_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5u_audit.py) to parse `CleanRoomLLDHead` with Python's `ast` module and inspect all executable `ast.Name` and `ast.Attribute` identifiers (excluding docstrings/comments). Zero model weights, training code, or pre-registration files (`phase5/gate5u_prereg.json` locked at `19278cc`) were touched.
2. **Honest Negative-Result Reporting Confirmed:** Every pre-registered hypothesis (`H5U.1a`, `H5U.1b`, `H5U.2a`, `H5U.2b`) evaluated strictly and transparently to **`False`** against the locked thresholds in `gate5u_prereg.json`, while positive mechanistic findings (LLD automatic `2.41×–2.54×` Shannon reverse waterfilling without SIGReg/EMA/stop_grad; LeT `89.5%` multimodal branch recovery vs `0.0%` for MSE+SIGReg; Dory 2.0 `k=1` collapse cure from `2420.16 → 40.18 PPL` with monotonic `k=1→4` scaling and `2.92%` W4 degradation) were independently reproduced on CPU.
3. **Key Subtle Diagnostic Flagged by Audit:**
   - **Dory 2.0 Last-Loop KV Train/Eval Mismatch:** While streaming `lastloop_kv` has exact `1.000×` KV bytes (`131,072 B`) and `0.0` causal leak, on trained checkpoints `sample64_lastloop_kv_k4_nll` (`3.795–3.832`) diverged from parallel `sample64_par_k4_nll` (`2.678–2.834`) because parallel pretraining computes per-loop keys/values while last-loop KV reuses final-loop past keys/values across all loops. Any future conditional deployment of Dory 2.0 at `k > 1` must train with last-loop KV consistency.
   - **Polyphase Gate Rational Collapse (`0.00%` open):** Live CPU check confirmed `poly_ellipse_norms = (a: 1.4177, b: 1.4474)` were non-degenerate and `log-mean-prob` probabilities normalized to `1.48e-05`, yet `poly_cpu_sample_gate_mean = 0.0` (`0.00%` open on both FineWeb-Edu and Web of Lies) because pure Polyphase only reduced NLL by `~0.0006 nats/tok` (`0.025 PPL`) — `~80×` below the `λ = 0.05` sparsity penalty.

---

## 3. Final Sign-Off & Disk Hygiene

All 4 independent read-only CPU-only checks in [`gate5u_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5u_audit.py) **PASSED (`4/4_ALL_PASS`)**. Post-audit cleanup deleted `results/phase5_gate5u/tmp_ckpts/` and `results/phase5_gate5u/tmp_fwedu/`, leaving `results/phase5_gate5u/` at **`180 KiB` (`0.176 MiB` << `5 MB` limit)** and macOS `/` free disk at **`89 GiB` (`>= 85 GiB` budget; `$0.00` cloud spend; `/Users/marcelolx/nearchx/Delevo` untouched)**.
