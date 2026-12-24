# Independent Adversarial Audit — Phase 3, Gate 3H (`FWEM-Mini` + Sparse/Forget Store + `MaxRL` Read-Gate + Dual Verbatim)

- **Auditor Mode:** Read-only, CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, `map_location="cpu"`, `torch.cuda.is_available() == False`)
- **Audit Target:** `C:\Users\marce\projects\math-for-llms` — Gate 3H code ([tasks_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/tasks_3h.py), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py), [verify_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/verify_3h.py), [train_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/train_3h.py), [run_gate3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/run_gate3h.py), [analyze_gate3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/analyze_gate3h.py), [exp_3h2c_window_gate.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/exp_3h2c_window_gate.py)), pre-registration ([gate3h_prereg.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3h/gate3h_prereg.json)), 21 raw run JSONs, trained `.pt` checkpoints, [GATE3H_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase3/GATE3H_REPORT.md), [PHASE3_NOTES.md](file:///C:/Users/marce/projects/math-for-llms/phase3/PHASE3_NOTES.md), and [results.tsv](file:///C:/Users/marce/projects/math-for-llms/phase3/results.tsv)
- **Overall Verdict:** **`PASS WITH CAVEATS`**

---

## 1. Executive Summary & Overall Verdict

Gate 3H's **experimental hygiene, pre-registration provenance, leak-free evaluation integrity, and statistical arithmetic are rock-solid**: the pre-registration lock preceded training, zero confirmatory code changed afterward, CPU verification of saved `.pt` checkpoints confirms exact `0.0` causality leaks / `0.0` `Mem-Off` chunk-mutation diffs / `0.0` slow-weight mutations / `0.0000` decimal reproduction on 256-episode ID4 & OOD8 splits, and all 15 confirmatory paired `t`-tests plus family-wise and pooled Holm-Bonferroni p-values reproduce in `float64` with `0.000e+00` discrepancy.

However, independent CPU mechanistic ablations on the trained checkpoints expose **three high-severity transfer caveats and four medium-severity gaps** that materially qualify how Gate 3H transfers to open-domain pretrained `≤500M` Small LLMs (Phase 5):

1. **The trained FWEM store is a surface `x0`-bigram fast-weight lookup bypassing the 6 Transformer layers on read (`H1`):** Ablating `w_h_ctx` to zero on trained `3h_fwem_forget_sparse_s42` keeps ID4 Gist-All at **`100.00%`**, whereas ablating the raw `x0`-bigram `(x0_{t-1}, x0_t)` collapses accuracy to **`3.52%`**. On read, zeroing `<memory>` token injection leaves accuracy at **`99.22%–100.00%`**, while zeroing the step-0 residual highway `m_tok_res` collapses `vanilla_s42` to **`21.48%`** and `plus_verbatim_s42` to **`25.39%`**.
2. **`VerbatimHashStore` (Upgrade C) receives an out-of-band oracle query key (`q_key_tokens`) and ignores `gate_action = 0` (`H2`):** `REL_CODE (8)` never appears in `q_prefix`, yet `tasks_3h.py` passes `[REL_CODE, e]` directly into `forward_queries`/`greedy_decode_queries`, and forcing `gate_action = 0` still yields `100.00%` Verbatim EM.
3. **Upgrade A's chunk-parallel delta rule fails on intra-chunk overwrites (`H3`):** Because `old_v` reads from the chunk-start snapshot `store.w2_t`, overwriting a fact within the same 64-token chunk collapses `3h_fwem_forget_sparse_s42` to **`42.19%` new / `57.81%` stale** (vs `100.00% / 0.00%` across chunks).
4. **Report mechanistic error (`M1`), pre-registered `MaxRL` entropy-only `Pass@4` (`M2`), unshort-circuited read gate (`M3`), and unreported OOD8 local-recall drop (`M4`).**

---

## 2. Independently Verified Checks Table (CPU-Only)

| # | Audit Check | Scope & Method (CPU-Only) | Independent Result | Status |
|---|---|---|---|---|
| 1 | **Pre-registration SHA-256 & git provenance** | Disk SHA-256 of `gate3h_prereg.json` vs `analysis_gate3h.json`, `GATE3H_REPORT.md`, `PHASE3_NOTES.md`, commit `5ea07ca` (`03:47:37 -0300`), checkpoint timestamps (`03:49:00`–`04:41:51`), `git diff 5ea07ca` | Exact SHA-256 `8da85c24f654cc2d19986e83c95f1da035fefb44416c563ae0ad57fc3a00afdb`; `0` diffs on `gate3h_prereg.json` and all confirmatory source files (`tasks_3h`, `models_3h`, `verify_3h`, `train_3h`, `run_gate3h`). Only exploratory `3H.2b/3H.2c` code added post-`5ea07ca`. | **PASS** |
| 2 | **Zero window leakage & tag symmetry** | `512` episodes each on ID4, OOD8, RL6 (`9,216` queries total) via `tasks_3h.py` | `0 / 9,216` leaks; `Q_FACT` (`9`) identical for evicted vs local turns; `[FACT_TAG, e, rel, v]` identical for initial vs overwrite. *(Subtle caveat: chunk-0 vs chunk-`≥1` filler density `32` vs `24` and prior-in-chunk entity co-occurrence `66.3%` vs `9.5%`; `M1`.)* | **PASS (with note)** |
| 3 | **Trained `.pt` strict causality & `Mem-Off` purity** | Loaded `3h_window_only_s42`, `3h_fwem_vanilla_s42`, `3h_fwem_forget_sparse_s42`, `3h_fwem_plus_verbatim_s42` on CPU (`map_location="cpu"`) | `max_causal_leak = 0.0e+00`, `max_key_causal_leak = 0.0e+00`, `mem_off_chunk_mutation_diff = 0.0e+00`, `blank_store_w2_max = 0.0e+00`, `slow_weight_mutation_diff = 0.0e+00` on all 4 trained checkpoints. | **PASS** |
| 4 | **Trained `.pt` CPU re-evaluation vs saved JSONs** | `64`-ep CPU eval across ID4, OOD8, `Mem-Off`, `Key-Deranged`, `INT8 per-chunk`, Dual ablations on all 3 FWEM arms (`s42`) + full `256`-ep exact check on `3h_fwem_forget_sparse_s42` | `256`-ep CPU matches saved JSON to **`0.0000` diff** across all 6 metrics on both ID4 (`100.00%`, stale `0.00%`) & OOD8 (`99.3164%`, stale `0.3906%`). All `64`-ep checks (`Mem-Off = 0.0%`, `Deranged = 0.78–1.17%`, `INT8-pc = 99.22–100%`, `FWEM-Only`/`Verb-Only` `100%/0%`) match saved JSONs within sampling noise. | **PASS** |
| 5 | **Exact `float64` statistical reproduction** | Recomputed all 15 confirmatory paired `t`-tests, family Holm (`m=4,4,4,3`), pooled Holm (`m=15`) from 21 raw `3h_*_s*.json` files + exploratory `3H.2b`/`3H.2c` JSONs | **`0.000e+00` max discrepancy** vs `analysis_gate3h.json`, `GATE3H_REPORT.md`, `PHASE3_NOTES.md`, `results.tsv`. `H_B2` exact integer-count sensitivity (`/1024`): `p_holm_pool = 0.049861 < 0.05` (confirmed). | **PASS** |
| 6 | **`MaxRL` / `GRPO` / `Pass@4` math & RL checkpoints** | Verified `_unbiased_pass_at_k` vs `math.comb` for all `c ∈ [0..32]`; audited `(r-mean)/(mean+eps)` on binary `r ∈ {0,1}`; inspected gate probs on all 9 saved 3H.2 RL `.pt` checkpoints on CPU | `Pass@4` exact (`< 1e-12`); `MaxRL` formula exact and zero-success safe; exploratory `3H.2b/3H.2c` clearly labeled non-confirmatory. *(Major caveats on pre-reg entropy-only `Pass@4` and `n=1` clean exploratory seed; `M2`.)* | **PASS WITH CAVEATS** |
| 7 | **Latency & INT8 / Verbatim byte accounting** | Audited `benchmark_latency_3h`, `GQA3H(enable_gqa=True)`, `quantize_store_tensor`, `VerbatimHashStore`, and packed storage math | Native `enable_gqa=True` verified; packed INT8 `= 2*768*256 + 2*768*2 = 396,288 B = 0.3779 MiB` and packed Verbatim `= 256*(8+12) = 5,120 B = 5.00 KiB` exact. *(Caveats: unshort-circuited `gate_action=0`, unused `zeros` timing var, `.item()` sync loop, fake-quant runtime VRAM; `M3`, `L2`.)* | **PASS WITH CAVEATS** |

---

## 3. Ranked Findings (`HIGH`, `MEDIUM`, `LOW`)

### HIGH Severity

#### `H1` — Major Architectural Departures from MIT `FWEM` (`arXiv:2612.27029`): Surface `x0`-Bigram Key Lookup + Step-0 Residual Highway Bypass
- **Where:** [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L345-L355), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L397-L423), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L540-L558), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L769-L781)
- **What we found (CPU checkpoint ablations on `64` ID4 episodes):**
  1. **Zero reliance on contextual Transformer hidden states `h_t` in `_extract_keys`:** On trained `3h_fwem_forget_sparse_s42`, zeroing `w_h_ctx` (`x0_bigram_only`) keeps ID4 Gist-All at **`100.00%`**, whereas zeroing `(w_x0_prev, w_x0_curr)` (`h_ctx_only`) collapses ID4 Gist-All to **`3.52%`** (chance). Because `tasks_3h.py` places the exact surface bigram `(e, rel)` immediately before `v` in chunks (`[FACT_TAG, e, rel, v]`) and at the end of `q_prefix` (`[..., Q_FACT, e, rel]`), the store functions as a **surface 2-gram associative map `(x0_{t-1}, x0_t) → x0_{t+1}`**, not contextual episodic memory.
  2. **Read path bypasses the 6 Transformer layers via the step-0 residual highway `m_tok_res`:**

     | Trained Checkpoint (`s42`) | Full (`Res + <mem>`) | `ResHighway-Only` (`m_tok_in → no_mem`) | `<mem>Tok-Only` (`m_tok_res = 0`) |
     |---|---:|---:|---:|
     | `3h_fwem_vanilla_s42` | `99.22%` | **`99.22%`** | `21.48%` |
     | `3h_fwem_forget_sparse_s42` | `100.00%` | **`100.00%`** | `84.77%` |
     | `3h_fwem_plus_verbatim_s42` | `100.00%` | **`100.00%`** | `25.39%` |

     Combined with orthogonal init `w_out.weight = w_val.weight.T` (`models_3h.py:777`), `m_tok_res` injects `w_out(w_val(rms_norm(emb(v))))` directly into `h_pred[:, 0, :]` right before tied `tok_emb.weight` `lm_logits` — which works **only for single-token answers (`step_i == 0`)** and partially explains why pure FWEM cannot decode 6-token codes (`step_i = 1..5` have no `m_tok_res` highway, and shift-by-1 FWP collides across `16×16` digit bigrams).
  3. **Non-MIT `W2` write path:** Only `W1` uses neuron-bank tokens (`hb → dw1`, bounded `±0.005`); `W2` uses a causal FWP outer-product (`phi_n^T @ v_next`), departing from pure MIT `FWEM` neuron-token writing.
- **Why it matters:** While Gate 3H cleanly proves that **sparse top-`k` + delta-erasure (`Upgrade A`) vastly outperforms dense additive outer-product writes at 2× OOD8 and under INT8 store quantization**, the `99.8%` absolute accuracy cannot be extrapolated to open-domain prose (`LongHealth` / `BABILong`), where entity-relation cues are paraphrased and answers span multiple tokens.

#### `H2` — `VerbatimHashStore` (Upgrade C) Uses Out-of-Band Oracle Query Keys (`q_key_tokens`) and Bypasses `gate_action = 0`
- **Where:** [tasks_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/tasks_3h.py#L217-L222), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L222-L256), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L515-L525), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L546-L551), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L608-L611)
- **What we found:**
  1. Verbatim queries have `q_prefix = [BOS, FACT_TAG, le, REL_CITY, lv, SEP, PAD, Q_CODE, e]` (`Q_CODE = 10`; verified `REL_CODE = 8` **never appears** in `q_prefix`), yet `tasks_3h.py` passes an out-of-band oracle key tuple `q_key_tokens = [REL_CODE, e]` directly to `forward_queries` and `greedy_decode_queries`. On the write side, `VerbatimHashStore.write_evicted_chunk` hardcodes `chunk_tokens == REL_CODE` to extract the 6-token code.
  2. `_build_verbatim_tokens` ignores `gate_action` (`g_mult`). Verified on CPU: forcing `gate_action = 0` (skip all memory) on `3h_fwem_plus_verbatim_s42` drops Gist to `1.56%`, while **Verbatim EM remains `100.00%`**.
- **Why it matters:** This does *not* leak target digits (`Mem-Off = 0.00%`, `Deranged VerbEM = 0.00%` confirmed on CPU), and the **dual-store architectural principle** (continuous INT8 MLP store for semantic/gist + tiny exact-key slot for high-entropy verbatim IDs) is genuinely validated. However, the `100.00%` score assumes oracle write/read key extraction; real-text deployment requires replacing `REL_CODE`/`q_key_tokens` with a non-oracle span/key extractor gated by `gate_action`.

#### `H3` — Upgrade A (`3h_fwem_forget_sparse`) Chunk-Parallel Delta Rule Fails on Intra-Chunk Overwrites
- **Where:** [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L406-L416), [tasks_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/tasks_3h.py#L186-L195)
- **What we found:** In `write_chunk`, `old_v = torch.einsum("blm,bmd->bld", phi_s, store.w2_t)` reads from the **pre-chunk snapshot** `store.w2_t` rather than sequentially across positions within the chunk. `tasks_3h.py` masks this because overwrites strictly sample `earlier_ents` from earlier chunks (`< c`) with `replace=False`.
- **CPU Stress Test (`3h_fwem_forget_sparse_s42`, `64` episodes):**
  - **Inter-chunk overwrite** (`v_old` in chunk 0, `v_new` in chunk 1): **`100.00%` new_v / `0.00%` stale**.
  - **Intra-chunk overwrite** (`v_old` at pos `4..7`, `v_new` at pos `36..39` of the *same* 64-token chunk): collapses to **`42.19%` new_v / `57.81%` stale old_v** (nearly 50/50 additive collision!).
- **Why it matters:** In open-domain dialogue or document chunks (`64–256` tokens), users frequently correct a fact within the same evicted chunk. Phase 5 needs either intra-chunk sequential delta updates (or chunkwise WY/Householder delta formulation) over sparse write positions.

---

### MEDIUM Severity

#### `M1` — Incorrect Causal Explanation of `3h_fwem_vanilla` ID4 Overwrites in `GATE3H_REPORT.md` §4 (Falsified on CPU)
- **Where:** [GATE3H_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase3/GATE3H_REPORT.md#L117), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L387-L401)
- **What we found:** `GATE3H_REPORT.md` §4 asserts that `3h_fwem_vanilla` reached `98.83%` on ID4 overwrites because *"`w_write_gate` could slightly up-weight later chunks using bank occupancy signals (`occ` embedded via `w_enc_2`)"*.
  - **Mathematical falsification on CPU:** `write_chunk` passes `torch.cat([chunk_emb, bank_emb], dim=1)` into strictly causal `forward_blocks`. Thus `hc = h_all[:, :Lc]` and `cg = sigmoid(w_write_gate(hc[:, :-1]))` **cannot attend to `bank_emb` at all**: `Max |hc(blank) - hc(rand_W2)| = 0.000e+00`, `Max |cg(blank) - cg(rand_W2)| = 0.000e+00`. Empirically, `cg` is flat across all 4 chunks (`0.9968–0.9969` on both fresh and overwrite writes), and forcing constant `cg = 0.8` leaves Vanilla overwrite accuracy unchanged (`98.44%`).
  - **Actual mechanism discovered on CPU:** `hb = h_all[:, Lc:]` *does* attend to `bank_emb` and drifts `W1` monotonically away from `W1_init` across chunks (`cos(W1_c, W1_0) = 0.9968 → 0.9906 → 0.9782 → 0.9601`, driving `mean(z)` from `-0.17 → -2.09`). This creates an **implicit GELU exponential recency decay**: for an identical key `k`, self-retrieval gain `<hm(k, W1_final), phi_n(k, W1_c)>` ramps `0.3497 (c=0) → 0.5258 (c=1) → 0.7487 (c=2) → 0.9947 (c=3)` (`2.84×` recency bias, while `||dw2_c||_F` grows `3.03 → 7.74`). That same unbounded `W1` drift explains why Vanilla collapses `-27.15 pp` on 8-chunk OOD8.
  - *Benchmark structure note:* In `tasks_3h.py`, chunk `0` always has `4` `FACT_TAG`s / `32` fillers vs `6` `FACT_TAG`s / `24` fillers in chunks `≥1`, and causal prior-in-chunk entity co-occurrence is `66.31%` (fresh) vs `9.51%` (overwrite). Vanilla's `cg` did not exploit this (`0.9969` vs `0.9968`), but future benchmarks should equalize chunk density.

#### `M2` — Family C (`MaxRL` vs `GRPO` vs `Supervised`): Pre-Registered `+7.2 pp` `Pass@4` Was Entropy Under-Convergence, Not Gating, and Clean Signal Is Exploratory `n=1`
- **Where:** [train_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/train_3h.py#L465-L670), [GATE3H_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase3/GATE3H_REPORT.md#L121-L137), [exp_3h2c_exploratory_window_gate_rl.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3h/exp_3h2c_exploratory_window_gate_rl.json)
- **What we found:**
  1. During 3H.1, **`8/9` FWEM runs collapsed to trivial always-read gating (`gate_f1 = 88.89%`)**. Only `3h_fwem_forget_sparse_s43` learned gating (`98.05%` F1), which simultaneously caused its `local_acc = 27.73%` failure and uniquely imprinted `is_local` into its frozen representations.
  2. **CPU inspection of saved pre-registered 3H.2 `.pt` checkpoints** proves **neither `GRPO` nor `MaxRL` learned contextual gating** (`F1 = 66.67%`, `wasted_read_rate = 100.0%`, identical `Greedy = 47.53%` on all 3 seeds):
     - `3h_gate_grpo`: `p(evicted) = 1.0000`, `p(local) = 1.0000` on all 3 seeds (always-read).
     - `3h_gate_maxrl`: `p = 1.0000` on `s44`; on `s42`, **`p(local) = 0.9601 > p(evicted) = 0.9292`** (inverted sign!); on `s43`, `p(evicted) = 0.9941`, `p(local) = 0.8792`.
     - Thus, `MaxRL`'s pre-registered `+7.19 pp` `Pass@4` (`NS, p = 0.218`) was purely **unconverged exploration entropy below `p = 1.0`** (trading `-5.93 pp` `Pass@1` for occasional lucky `a = 0` draws on `cs = 1` local turns), not learned discrimination.
  3. **Overstated blind-spot excuse on `s42` in Exploratory `3H.2c`:** On `K8 s42`, Supervised BCE with `WindowAttentiveGate` reached **`83.73%` F1** (`7.13%` wasted reads, `36.04%` `Pass@4`), proving novelty *was* extractable from `s42`'s frozen `h_pref`; yet both `GRPO` (`56.59%` F1) and `MaxRL` (`57.57%` F1) failed to discover it from sparse binary rewards (`p_0 = 0.4%`). Clean `MaxRL > GRPO` gains therefore rest on **a single exploratory seed (`s43`)** plus anti-collapse behavior across seeds.
  4. **Unarchived intermediate run reference:** `GATE3H_REPORT.md` §5 cites `"s43 K6 in 3H.2c v1"`, which was overwritten on disk (`exp_3h2c_exploratory_window_gate_rl.json` mtime is 3 min after creation) and cannot be independently audited.
- **Verdict impact:** `CONDITIONAL` is appropriate for `MaxRL`, but must be explicitly qualified as **weak (`0/4` confirmatory; `n=1` clean exploratory seed)** rather than validated.

#### `M3` — Read Gate Saves `0%` Compute/Latency in `models_3h.py`, Skip-Decode Unbenchmarked, and `.item()` Sync Bottleneck in `VerbatimHashStore`
- **Where:** [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L242-L255), [models_3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/models_3h.py#L597-L618), [analyze_gate3h.py](file:///C:/Users/marce/projects/math-for-llms/src/math_for_llms/phase3/analyze_gate3h.py#L135-L147)
- **What we found:**
  1. `analyze_gate3h.py:136` creates `zeros = torch.zeros((bs, 1), device=device)` (promising `"read vs skip decode"` in its docstring) but **never benchmarks `gate_action=zeros`**.
  2. In `greedy_decode_queries`, setting `gate_action = 0` **does not short-circuit anything**: it still executes `_read_store_token` (dense `W1`/`W2` matmuls), `_build_verbatim_tokens`, AND a full second 6-layer Transformer forward pass over `[pref_emb, no_mem_tok]` without KV-cache reuse. Thus even a perfect read gate saves **0 ms and 0 FLOPs** in the current code (causing the `~2.25×` 1-token read latency `15.81` vs `7.01 ms` GPU `B=1`).
  3. `VerbatimHashStore.write_evicted_chunk` runs a Python `for` loop with per-entry `.item()` CUDA-CPU synchronizations, causing `3h_fwem_plus_verbatim`'s `+40.4%` GPU `B=32` write slowdown (`45.87` vs `32.67 ms` for `forget_sparse`).

#### `M4` — OOD8 Local-Recall Interference (`-5.7 pp` to `-6.4 pp`) Omitted from Report Table 1
- **Where:** [GATE3H_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase3/GATE3H_REPORT.md#L59-L65), [analysis_gate3h.json](file:///C:/Users/marce/projects/math-for-llms/results/phase3_gate3h/analysis_gate3h.json)
- **What we found:** Table 1 reports `ID4 Local` (`99.09%` on `plus_verbatim`, `75.52%` on `forget_sparse`) but omits `OOD8 Local`, where in-window recall drops to **`93.36%`** (`-5.73 pp`) on `3h_fwem_plus_verbatim` and **`69.14%`** (`-6.38 pp`; `s42` drops `98.83% → 91.80%`, `-7.03 pp`) on `3h_fwem_forget_sparse`. Because the read gate is stuck at always-read (`a = 1`), injecting an 8-chunk store readout (`m_tok_res`) on local queries noticeably degrades local accuracy — reinforcing that co-trained read gating + `<no_mem>` dropout is mandatory before scaling.

---

### LOW Severity

#### `L1` — Razor-Thin Pooled-Holm Margin on `H_B2` (`p_holm_pool = 0.04986`) & `0.00%` vs `3.125%` Floor Explanation
- `H_B2` (`OOD8 Gist-All`, `+26.76 pp`, `t = +12.61, df = 2`) clears pooled Holm (`m=15`) by `0.00014` (`0.049861 < 0.05`, confirmed on exact `/1024` counts), while `H_B3` and `H_B4` pass family Holm (`0.0407`) but miss pooled Holm (`0.0949`). Use `n=5` paired seeds in Phase 5 confirmatory gates for clean pooled power.
- `Mem-Off` (`0.00%`) and `window_only` (`0.07%`) sit below uniform `3.125%` (`1/32`) chance because models copy in-window `lv` on `100.00%` of evicted queries (verified on CPU), and `tasks_3h.py` explicitly excludes `{tgt, stale}` from `lv`. Harmless, but worth noting explicitly.

#### `L2` — Simulated Fake-Quantization Runtime Footprint & Minor KV-Ratio Typo in Report §3
- `quantize_store_tensor` (`models_3h.py:92-104`) simulates INT8 via round-and-dequantize in FP32, and `VerbatimHashStore` stores runtime `vals` as `torch.int64` (`14.0 KiB` runtime vs `5.00 KiB` packed `uint16` accounting). Packed byte math (`396,288 B = 0.3779 MiB` INT8; `5,120 B = 5.00 KiB` verbatim) is exact, but real VRAM savings require packed INT8/uint16 buffers.
- [GATE3H_REPORT.md](file:///C:/Users/marce/projects/math-for-llms/phase3/GATE3H_REPORT.md#L77) states `0.378 MiB` is *"6.5× smaller than Gate 3C's 4K KV cache!"* — Gate 3C's hybrid 4K KV (`4,224 KiB = 4.125 MiB`) is actually **`10.9×`** larger (dense 4K KV `12.0 MiB` is `31.7×` larger).

#### `L3` — Zero-Variance Degenerate `t = +∞, p = 0.0` on `H_D1`/`H_D2`
- `H_D1`/`H_D2` compare `100.0% ± 0.0%` vs `0.0% ± 0.0%` (`std_d = 0.0`), producing `t = +∞, p = 0.0`. While directionally indisputable (`768/768` vs `0/768` exact matches across 3 seeds), noting exact episode counts alongside `p = 0.0` is cleaner than relying solely on a degenerate `df=2` `t`-test.

---

## 4. Auditor Dual-Transfer Scorecard (`GATE3H_REPORT.md` vs Independent Auditor)

| Mechanism | Report Target A (`≤500M` LLM) | **Auditor Target A (`≤500M` LLM)** | Report Target B (`bemtevi v2` ASR) | **Auditor Target B (`bemtevi v2` ASR)** | Auditor Justification |
|---|---|---|---|---|---|
| **Core `FWEM` (`W2=0`, 0 test-time grads, `0.378 MiB` INT8)** | `PROMOTE (Phase 5 Live Memory)` | **`PROMOTE WITH CAVEATS (Phase 5 — Remove `x0`/Step-0 Shortcuts)`** | `DROP` | **`DROP`** | `4/4` pooled-Holm sig, `0.0%` `Mem-Off`, lossless INT8 (`-0.03 pp`), zero slow-weight mutation. Caveat `H1`: current `99.3%` relies 100% on `x0`-bigram + `step_0` highway; must prove contextual `h_t` + `<memory>` modality transfer on natural prose. |
| **Upgrade A: Forget-Gated Top-`k` Sparse `FWEM`** | `PROMOTE (Default FWEM Update Rule)` | **`PROMOTE WITH CAVEATS (Default Update; Fix Intra-Chunk Delta)`** | `DROP` | **`DROP`** | Strongly beats additive Vanilla on 2× OOD8 (`+26.76 pp`, `p_holm_pool = 0.0499`) and kills inter-chunk stale facts (`0.00%`, `3/3` seeds) at `0.378 MiB` INT8. Caveat `H3`: must fix intra-chunk overwrite blindness (`42.2%` new / `57.8%` stale) and `M4` OOD8 local interference. |
| **Upgrade B: `MaxRL` Read-Gate RL (`arXiv:2602.02710`)** | `CONDITIONAL (Phase 5 w/ Co-Trained Gate + Dropout)` | **`CONDITIONAL (Weak — `0/4` Confirmatory; `n=1` Exploratory Seed)`** | `DROP` | **`DROP`** | Pre-registered Family C was `0/4` NS with both RL arms learning trivial always-read (`F1 = 66.7%`, `M2`). Clean `MaxRL > GRPO` advantage appears on only `1/3` seeds (`s43`) in post-hoc exploratory runs; must be re-tested with `<no_mem>` dropout, early features, and true compute short-circuiting (`M3`). |
| **Upgrade C: Dual `FWEM` + `5 KiB` Verbatim Slot** | `PROMOTE (Dual Episodic + Verbatim Architecture)` | **`PROMOTE (Architecture Principle; Conditional on Non-Oracle Key Extractor)`** | `DROP` | **`DROP`** | `3/3` pooled-Holm sig (`768/768` vs `0/768` exact matches) with exact orthogonal ablation proof. Caveat `H2`: downgrade from drop-in promotion because current implementation relies on oracle `q_key_tokens`, hardcoded `REL_CODE`, unconditioned `gate_action`, and `.item()` CPU-GPU syncs (`M3`). |

---

## 5. Three Concrete Recommendations for Phase 5 Live-Memory Scaling (`≤500M` Pretrained Small LLMs)

1. **Eliminate the `x0`-Bigram & Step-0 Residual Highway Shortcuts (`H1`) and Add Intra-Chunk Delta Recurrence (`H3`):**
   - When attaching `Forget-Sparse FWEM` to the Phase 3F pretrained `≤500M` backbone (`2:1 SWA+NoPE` + `Engram` + `direct_ag`), drive episodic keys from **contextual Transformer hidden states `h_t`** (removing or heavily dropout-regularizing raw `x0`-bigram bypasses) and route reads strictly through **multi-token `<memory>` modality tokens** (removing the `step_0`-only `m_tok_res` logit shortcut) so multi-token open-domain answers (`LongHealth` / `BABILong` paraphrases) work end-to-end.
   - Replace the chunk-snapshot `old_v = phi_s @ store.w2_t` with a **sequential/chunkwise-WY sparse delta update** over high-gate write positions (`cg > τ`) so same-chunk self-corrections erase stale values cleanly (`100%` instead of `42%`).

2. **Co-Train the Read Gate with `30%–50%` `<no_mem>` Dropout, Early-Layer Novelty Features, and True Compute Short-Circuiting (`M2`, `M3`, `M4`):**
   - During `FWEM` continual pretraining, randomly drop memory reads (`gate_action = 0` on `30%–50%` of local/no-memory turns) so `<no_mem>` never suffers distribution shift and OOD local recall stays at `~100%` (fixing `M4`).
   - Implement **Pass-1 KV-cache reuse + true conditional short-circuiting** so `gate_action == 0` skips `_read_store_token`, skips verbatim lookup, and decodes directly from Pass 1's cached KV state — turning read-gate accuracy into real wall-clock and FLOP savings before re-running a clean `n=5`-seed `MaxRL` vs `GRPO` vs `Supervised` confirmatory gate.

3. **Replace Oracle `REL_CODE` / `q_key_tokens` with a Vectorized, Gate-Conditioned Open-Domain Verbatim Index (`H2`, `M3`, `L2`):**
   - Replace `tasks_3h.py`'s out-of-band `q_key_tokens` and hardcoded `REL_CODE` trigger with a **self-contained, gate-conditioned eviction indexer** (e.g., lightweight regex/tokenizer span detector or learned boundary head indexing high-entropy digit/UUID/URL/code spans by surrounding entity-token hashes at eviction time, and parsing query spans directly from `q_prefix`).
   - Vectorize open-addressed probing on-device (eliminating `.item()` CUDA-CPU sync loops) and pack the persistent store as real **`INT8 + FP16-scale` (`0.378 MiB` at micro; `~4–12 MiB` at `≤500M`) + `uint16` verbatim buffers** to realize the projected edge VRAM savings.
