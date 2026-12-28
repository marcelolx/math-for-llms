# Independent Read-Only CPU-Only Audit: Phase 5 — Gate 5T (`REVIEW_5T.md`)

**Audit Script:** [`src/math_for_llms/phase5/gate5t_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5t_audit.py)  
**Machine-Readable Audit Output:** [`results/phase5_gate5t/audit_5t_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5t/audit_5t_cpu.json)  
**Execution Device:** Strictly `CPU` (`CPUExecutionProvider`, zero MPS/CUDA calls, zero training or file mutation outside `audit_5t_cpu.json`).  
**Verdict:** **`4/4_ALL_PASS`** (0 blockers, 0 discrepancies).

---

## 1. Summary of 4 Independent CPU Verification Checks

| # | Audit Check | Independent Verification Method | Result |
|---|---|---|---|
| **1** | **Pre-Registration & Git Provenance** | Recomputed SHA-256 of [`phase5/gate5t_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5t_prereg.json) vs [`phase5/gate5t_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5t_prereg.sha256); verified git commit timestamp strictly precedes all 6 Gate 5T core run JSONs. | **PASS** (`84d59ad`, `SHA-256: c857d134...`, `+297.0s` before earliest artifact JSON) |
| **2** | **Strict RFC-8259 JSON Integrity** | Parsed all 7 Gate 5T JSON files (`gate5t_prereg.json` + 6 results JSONs) with `parse_constant` rejecting bare `NaN`/`Infinity`/`-Infinity`. | **PASS** (`7/7` valid, `0` non-finite constants) |
| **3** | **Track 5T.1 3-Way Zero Overlap, Val-Only Early Stopping, Live CPU Reload (`s42`) & 2-Seed Re-Aggregation** | Independently re-ran `verify_three_way_disjointness()` asserting `0` overlap across all 12 pairs (`train ∩ eval`, `train ∩ val`, `val ∩ eval` on entities, entity words, fact templates, and query templates); verified `best_val_step` (`s42=900`, `s43=1100`) matches the exact argmax of `(val_id4_gist_em, val_id4_gist_f1)` in `val_history` (zero test peeking); verified bit-exact 2-seed re-aggregation across all 9 `best_val` regimes + 4 `fixed_step1000` regimes; performed **live CPU reload of frozen `5t_fwedu_champ_g6` (`28.65M`) + `best_val` `4-slot` FWEM `s42`** verifying `0` banned shortcuts (`gate_fc1.in_features == 512`, no `hit_m2`, `m_tok_res`, `v_res`, `REL_CODE`, `Q_CODE`), exact `0.00e+00` `Mem-Off` LM diff, `396,288 B` INT8 + `5,120 B` Verbatim, `< 1e-5` WY parity & slot orthonormality, and live 16-episode CPU spot-check (`On`, `NoXAttn`, `Gate=0`) on the exact Gate `5P/5R/5S` `OpenDomainProseDataset("eval")`. | **PASS** (`all_zero_overlap = True`, `112/84/112` train templates, `0.0` re-agg discrepancy, `lm_mem_off_max_diff = 0.0`, `slot_orth = 4.8e-7`, `wy_diff = 9.5e-7`, `396,288 B` + `5,120 B`; live CPU 16-ep `On = 59.38% Gist / 93.75% Verb`, `NoXAttn = 1.56%`, `Gate=0 Verb = 0.0%`) |
| **4** | **Track 5T.2 Live Zero-PyTorch Subprocess (`58.8M` `champ_g6` vs `58.3M` `dense` ONNX W4A8)** | Verified exact SHA-256 hashes of `.onnx` and `engram_int4.bin` files against `track_5t2_onnx_58m_decode.json`; spawned a **strict zero-PyTorch subprocess** (`assert 'torch' not in sys.modules`, `CPUExecutionProvider`) executing both `5t_lrg_champ_g6` and `5t_lrg_dense` at `T=512` and `T=8192` + 24-token causality probes. | **PASS** (`zero_pytorch_verified = True`, `causal_leak = 0.0` on both, live 8K KV ratio = `2.9525×`, live `T=8192` speedup = **`1.9559×`** (`489.85` vs `250.45 tok/s`), live `T=512` speedup = `1.0754×`) |

---

## 2. Key Audit Verifications & Honest Assessment

### 2.1 Track 5T.1 (`H5T.1` — `10×` Template Diversity + Dropout + Disjoint Val Early Stopping)
- **Zero-shortcut & zero-overlap integrity confirmed:** All 12 cross-split overlap counts (`train/val/eval` entities, entity words, fact templates, query templates) are strictly `0`, and held-out evaluation runs exclusively on the untouched Gate `5P.1/5R.2/5S.2` `OpenDomainProseDataset("eval")`. Live CPU reload confirmed `0.00e+00` `Mem-Off` LM diff, `9.5e-7` WY parity, `4.8e-7` slot orthonormality, `NoXAttn` collapse (`59.38% → 1.56%`), and `Gate=0` Verbatim collapse (`93.75% → 0.00%`).
- **Pre-registered Gist breakthrough vs Verbatim retention guardrail (`h5t1_pass = False` honored strictly):**
  - On **Gist EM**, the `10×` template + dropout + val early-stop fix produced a massive breakthrough, shattering both target (`46.5% / 35.5%`) and stretch (`55.0% / 42.0%`) thresholds by `+12.6 to +21.1 pp`: **`67.58%` ID4 Gist EM** (`+31.06 pp` vs WT103 `36.52%`, `+34.96 pp` vs Gate 5S `32.62%`) and **`56.25%` OOD8 Gist EM** (`+26.76 pp` vs WT103 `29.49%`; `W4+I8: 53.71%`), with Cross-Chunk Overwrite EM more than doubling (`26.56% → 60.94%` ID4).
  - Strictly enforcing the pre-registered Verbatim guardrail (`>= 94.0%` ID4 / `>= 88.0%` OOD8), the 2-seed mean reached `90.23%` ID4 (`s42 = 94.53%`, `s43 = 85.94%`) and `77.73%` OOD8 (`s42 = 84.38%`, `s43 = 71.09%`), so `h5t1_pass` is honestly recorded as **`False` (Partial Pass: Gist Stretch Shattered / Verbatim Dropout Trade-Off Diagnosed)**. The root cause is transparent from `val_history`: applying `adapter_dropout=0.15` to `enc_norm(z)` right before the 64-dim cosine Verbatim key head (`w_verb_key`, `cos_thresh=0.55`) plus selecting `best_val_step` solely on `val_gist_em` stopped `s43` while its Verbatim head was still converging (`72.6%` at step 1100 vs `77.4%` at step 1300).

### 2.2 Track 5T.2 (`H5T.2` — `58.8M` Zero-PyTorch ONNX W4A8 + NumPy INT4 Engram Autoregressive CPU Decode)
- **`H5T.2` DECISIVE PASS confirmed live:** Both models passed exact W4 graph/SWA-wrap parity (`max_abs_logit_diff = 2.46e-3` on `5t_lrg_champ_g6` / `2.88e-4` on `5t_lrg_dense`, `100.0%` top-1 agreement across 32 tokens and 76-token SWA64 wrap-arounds), deployed W4A8 (`accuracy_level=4`) cosine similarity `0.9987–0.9997`, `0.0` causal leak, exact **`2.9525×`** smaller 8K KV state (`>= 2.90×`), and **`1.988×–1.991×`** faster `T=8192` `B=1` CPU `tok/s` (`>= 1.25×` target; live audit reproduced **`1.956×`** at `489.9` vs `250.4 tok/s`, with lower process RSS `179.6 MiB` vs `250.7 MiB`!).

---

## 3. Final Sign-Off

All 4 independent read-only CPU-only checks in [`gate5t_audit.py`](file:///Users/marcelolx/projects/math-for-llms/src/math_for_llms/phase5/gate5t_audit.py) **PASSED** with `0.0` discrepancy. All temporary token caches (`tmp_fwedu_data`), `.pt` checkpoints (`tmp_5t1_ckpt`), and `.onnx`/`.bin` bundles (`tmp_onnx_58m`) were deleted post-audit, leaving `results/phase5_gate5t/` at **`84 KiB` (`0.082 MB` << `5 MB` budget)** and macOS `/` free space at `88 GiB` (`+1 GiB` vs start; `$0.00` cloud spend; `/Users/marcelolx/nearchx/Delevo` untouched).
