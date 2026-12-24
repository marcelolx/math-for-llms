# Independent Read-Only Audit Spec — Phase 3, Gate 3H (`math-for-llms`)

You are an **independent, adversarial, read-only CPU-only auditor** reviewing **Phase 3 — Gate 3H (`FWEM-Mini` + Sparse/Forget Store + `MaxRL` Read-Gate + Dual Verbatim Pairing)** in `C:\Users\marce\projects\math-for-llms`.

## Strict Rules
1. **READ-ONLY on all existing code, checkpoints, JSONs, `results.tsv`, `PHASE3_NOTES.md`, and `GATE3H_REPORT.md`.** Your ONLY write target is:
   `C:\Users\marce\projects\math-for-llms\phase3\REVIEW_3H.md`
2. **CPU-only:** Do NOT touch CUDA/GPU (`CUDA_VISIBLE_DEVICES="-1"`, `map_location="cpu"` for all checkpoint verification using `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe`). Put any temporary audit scripts in your own scratch folder outside the repo.
3. **NEVER touch `C:\Users\marce\projects\Delevo`.**

## Files to Inspect & Independently Verify
1. Code: `src/math_for_llms/phase3/{tasks_3h.py, models_3h.py, verify_3h.py, train_3h.py, run_gate3h.py, analyze_gate3h.py, exp_3h2c_window_gate.py}`
2. Pre-registration & Results: `results/phase3_gate3h/{gate3h_prereg.json, exp_3h0_preflight.json, analysis_gate3h.json, exp_3h2b_exploratory_maxrl.json, exp_3h2c_exploratory_window_gate_rl.json, 3h_*_s*.json, checkpoints/*.pt}`
3. Reports & Logs: `phase3/GATE3H_REPORT.md`, `phase3/PHASE3_NOTES.md`, `phase3/results.tsv`, and git commit `5ea07ca` timestamp provenance.

## Mandatory Independent Adversarial CPU Checks
1. **Pre-registration & Git Provenance:** Verify `gate3h_prereg.json` SHA-256 (`8da85c24f654cc2d19986e83c95f1da035fefb44416c563ae0ad57fc3a00afdb`) matches `analysis_gate3h.json`, `GATE3H_REPORT.md`, and `PHASE3_NOTES.md`; check git history (`5ea07ca`) vs checkpoint timestamps to verify pre-registration preceded training and was never modified afterward.
2. **Zero Window Leakage & Benchmark Validity:** Independently audit `tasks_3h.py` (`generate_episode_batch`, `generate_mixed_rl_episode_batch`, `derange_chunk_entities`). Check for ANY subtle shortcut:
   - Can any query target appear in `q_prefix`?
   - Are initial facts and later-chunk overwrites truly identical in syntax (`[FACT_TAG, e, rel, v]`)?
   - Does `Q_FACT` truly avoid tag shortcuts between evicted and local turns?
   - Could a model cheat on `3h_fwem_vanilla` ID4 overwrites (98.83%) via anything unintended (e.g., bank occupancy / RoPE position / chunk count)?
3. **Trained Checkpoint CPU Verification (load real `.pt` checkpoints on CPU!):**
   - Verify strict causality (`0.0` future leak in BOTH backbone blocks AND `_extract_keys`!) on trained `3h_fwem_vanilla_s42`, `3h_fwem_forget_sparse_s42`, `3h_fwem_plus_verbatim_s42`.
   - Verify exact `Mem-Off` purity (`W2 = 0`, empty verbatim store, `0.0` diff under random chunk mutation) AND zero slow-weight mutation during episodic writes (`torch.no_grad()`).
   - Independently re-evaluate a subset (e.g. `64` episodes) of ID4, OOD8, `Mem-Off`, `Key-Deranged`, `INT8 per-chunk store`, and Dual-Store component ablations on CPU from the saved `.pt` checkpoints and confirm they match the saved JSONs!
   - Inspect `3h_fwem_forget_sparse` vs `3h_fwem_vanilla` mechanics closely: does `models_3h.py` faithfully implement MIT `FWEM` (`arXiv:2612.27029`), or are there architectural departures (e.g., shift-by-1 causal FWP outer-product `dW2` + `x0`-bigram key extractor vs pure MIT neuron-token writer; `REL_CODE` deterministic extractor in `VerbatimHashStore`) that should be explicitly caveated as limitations for open-domain transfer?
4. **Exact Float64 Statistical Reproduction:** Recompute all 15 confirmatory paired t-tests, family-wise Holm (`m=4,4,4,3`), and pooled Holm (`m=15`) p-values directly from the 21 raw `3h_*_s*.json` files in float64 and flag ANY discrepancy vs `analysis_gate3h.json`, `GATE3H_REPORT.md`, `PHASE3_NOTES.md`, or `results.tsv`.
5. **Family C (`MaxRL` vs `GRPO` vs `Supervised`) Critical Audit:** Audit both pre-registered `3H.2` AND non-confirmatory `3H.2b`/`3H.2c` — check exact `MaxRL` formula `(r - mean)/(mean + eps)` on binary `r in {0,1}`, unbiased `Pass@4` math, whether `3H.2b/3H.2c` are clearly separated from confirmatory results, and whether `CONDITIONAL` is the right verdict for `MaxRL`.
6. **Latency & Quantization Check:** Check `benchmark_latency_3h` in `analyze_gate3h.py` for fairness (`enable_gqa=True`, Pass-1 + Pass-2 recomputation overhead, INT8 per-neuron byte count `396,288 B = 0.3779 MiB`).

## Output Format (`phase3/REVIEW_3H.md`)
Keep the review sharp, adversarial, concrete, and ranked by severity (`HIGH`, `MEDIUM`, `LOW`), ending with:
- Overall Verdict (`PASS`, `PASS WITH CAVEATS`, or `FAIL`)
- Independently verified checks table
- Ranked findings (`H1..`, `M1..`, `L1..`)
- Auditor Dual-Transfer Scorecard table comparing your verdicts against `GATE3H_REPORT.md`
- 3 concrete recommendations for Phase 5 live-memory scaling on pretrained `≤500M` Small LLMs.

When finished writing `phase3/REVIEW_3H.md`, call `worker_done` immediately.
