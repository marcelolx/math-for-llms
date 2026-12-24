# Phase 3 Factual Notes (`math-for-llms`)

*Keep this file strictly ≤60 lines of crisp, verified facts for clean-refresh handoffs between Gates 3A–3F.*

## Environment & Locked Baseline Anchors
- **Repo:** `C:\Users\marce\projects\math-for-llms` (`src/math_for_llms/phase3/`; `results/phase3_gate3{a,b,b_plus,c}/`).
- **Python:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (`torch 2.14.1+cu126`, GTX 1650 4 GB pure FP32, `mem_frac=0.78` -> `<3.2 GB`, Win 11 PS 5.1).
- **Locked Dense Anchors (3 seeds `42,43,44`, `1,500` st = `12.29M` tok, exact `282,624`-tok / `1,143,021`-byte `val.bin`):**
  - `3b_dense_3L` (`7.867M`): FP32 `47.866±0.064` | `W4A8=49.923`.
  - `3a_baseline` (`6L`, `12.589M`): FP32 **`43.565±0.092`** (`1.34636` BPB) | `W4A8=45.203` (`+1.638`) | `RS1=44.759` | `E8=44.522` | `enable_gqa` GPU `B=32`: `4142/2378/704 tok/s (256/1k/4k)`.
  - `3b_dense_12L` (`12L`, `22.031M`): FP32 `40.620±0.201` | `W4A8=41.987`.

## Gates 3A–3B+ Summary (DONE — Audits `REVIEW.md`, `REVIEW_3B.md`, `REVIEW_3B_PLUS.md`: `PASS WITH CAVEATS`)
- **3A/3B:** `Recirc`/`LatentFB`/`AttnRes`/`emb_gain`/`InfiLoop` = `DROP`; `x0_resid` (`43.438`) & `LOOM+AdaLN` (`6Lx2=42.020`, loses iso-FLOP at 1 TPP; HTPP W4 NS `ph=0.273`) = weak `CONDITIONAL`.
- **3B+:** **`R=1` Folded Affine+Gate** (`direct_ag` `43.355`, `ph_A=0.0475, ph_16=0.058`, W4 gap `+0.103`; `adaln_r1` `43.256`, weight-fold `+16.1k` FP biases, `1.00×` lat) = **`PROMOTE (Target A)` / `CONDITIONAL (Target B)`**. `CLR`/`U-MoLT`/`FLM` = `DROP`; `SRP (k1u)` = weak `CONDITIONAL / DROP`.

## Gate 3C Factual Summary (DONE — Audit `REVIEW_3C.md`: `PASS WITH CAVEATS`; details: `GATE3C_REPORT.md`)
- **Pre-reg SHA-256 (`results/phase3_gate3c/gate3c_prereg.json`):** `b116063e16b9a2184c03dddf18e32805206106eb80b7ac0c35c29a5a4b679938`.
- **Verified harness (`PASS`):** `15` LM + `12` MQAR runs, all LM `282,624` val tok / `1,143,021` bytes, `max_vram=2256 MiB`, `0` init mismatches, `0.00` causal leak (`T=256`, 11 splits), chunk/KV parity `≤2.19e-5` (`T=256/512/1024`), 1-tok TTT-MLP verified to `1.42e-14` (FP64), all 35 Holm p-values verified to `≤1.1e-16`. Raw `ParaTTT` NaN'd at st 352; fixed w/ unit-L2 `q/k` + NLMS `eta2=eta/(1+||phi||^2)` & `eta1=eta/(1+||dz||^2)` (`eff_eta ≈ 0.15–0.26`, 0 NaNs; FP16 state `384 KiB` verified `Δ=-0.0002` PPL).
- **3C.1 WikiText-103 (`1,500` st; iso-FLOP `3c_iso_train_flop_base` `1,733` st = `41.516±0.192`):**
  - **`3c_hybrid_swa_nope`** (`4` SWA64-RoPE `[0,1,3,4]` + `2` Global-NoPE Gated `[2,5]`, `12.593M`, `-1.6%` MACs): **`42.567±0.137`** (**`Δ=-0.998, ph_fam=0.0090, ph_pool=0.0169` SIG_POOL!**) | **`W4A8=44.163` (`Δ=-1.040, ph=0.0009`, gap `+1.596`)** | `RS1=43.787` | `E8=43.490` (bundled `g_proj` active `std=0.35–0.39`, M1).
  - **`3c_hybrid_swa_nope_ag`** (+`direct_ag`, `12.607M`): **`42.382±0.160`** (`-0.185` vs `swa_nope` `p=0.076`; **`-0.973` vs `dense_ag` `ph_fam=0.0353`, W4 `-1.082, ph=0.0246`**).
  - **`3c_hybrid_parattt_nope`** (`12.743M`): `43.853±0.157` (`+0.288` vs base, `+1.286` vs `swa_nope`, `+2.337` vs iso-FLOP `ph_fam=0.0395`), `W4A8=46.361` (**gap `+2.508`, `+0.870` wider `ph_gap=0.041`**).
  - **`3c_parattt_pure`** (`12.814M`, flat `384 KiB` state): `47.939±0.835` (`+4.374` vs base, `+6.423` vs iso-FLOP `ph_fam=0.0395`), `W4A8=50.461` (**gap `+2.522`, `+0.884` wider `ph_gap=0.023`**).
- **Mandatory `TTT-On − TTT-Off` (`2612.20740` — ALL 4 POOLED-HOLM SIG!):** `parattt_pure` FP32 `-235.0` (`ph_pool=0.0125`), W4A8 `-244.6` (`ph_pool=0.0121`); `hybrid_parattt_nope` FP32 `-219.2` (`ph_pool=0.0069`), W4A8 `-231.9` (`ph_pool=0.0125`).
- **3C.2 MQAR Audit Caveat (`H1` verified):** All 4 models hit the `22.88%` key-blind value-elimination ceiling (`0.00–0.12 pp` change under full prefix key derangement; `j15=99.6–100%`). Thus 3C.2 measures **4× OOD token-set tracking** (`dense_rope` `22.4→8.1→0.44%`, `swa_nope` `21.6→15.0→6.43%`, `parattt_pure` **`18.3→18.5→18.19%` `ph_pool=0.0317`**, `hybrid_ttt` `22.6→21.6→18.49%`), NOT `k→v` binding; fix `mqar_bench.py` (`Q=4/16` + deranged control) before Gate 3F.
- **Latency/Memory (`H2` fixed w/ `enable_gqa=True`, `256/1K/4K`):** `swa_nope` (`384/1152/4224 KiB`, `2.91×` smaller KV) hits GPU `B=32` **`4440/4350/1868 tok/s`** (`2.65×` base `704` @4K) & CPU `B=1` `6.12/6.12/6.87ms`, `B=32` **`3038/2516/1162 tok/s`** (`2.17×` base `535` @4K). `parattt_pure` (`384 KiB` flat, `2027` GPU / `1175` CPU `B=32`) beats base `2.88×` GPU / `2.20×` CPU @4K, ties `swa_nope` @4K (true FP16-KV crossover `~8–12K`).
- **Carry-Forward Guardrails (3D/3F):** Git-commit `prereg.json` before training; include `Engram-On − Engram-Off` + CPU gather latency in 3D; test `g_proj` on all 6L + fixed `Q=4/16` MQAR in 3F.

## Gate Status & Dual-Transfer Scorecard
*(Target A = Small LLM ≤500M; Target B = Edge ASR `bemtevi v2` 80–120M ONNX W4A8)*
- **3A/3B/3B+:** **`R=1 Folded Affine+Gate`** = `PROMOTE` / `CONDITIONAL`; `x0_resid`, `LOOM+AdaLN`, `SRP (k1u)` = weak `CONDITIONAL` / `COND/DROP`; `Recirc`/`LatentFB`/`AttnRes`/`emb_gain`/`InfiLoop`/`CLR`/`U-MoLT`/`FLM` = `DROP` / `DROP`.
- **Gate 3C (`DONE` — audited `PASS WITH CAVEATS`, H1/H2/M1–M3 verified & resolved):**
  - **`2:1 Local-SWA-RoPE + Global-NoPE Gated Attn`**: Target A = **`PROMOTE (strong default)`** | Target B = **`CONDITIONAL`** (`-1.00 FP32 / -1.04 W4A8`, `2.9×` smaller KV, `2.2×–2.7×` faster @4K w/ `enable_gqa`, composes w/ `direct_ag`; Target B downgraded per M1 pending speech test)
  - **`2:1 ParaTTT (N=2) + Global-NoPE Gated Attn`**: Target A = **`CONDITIONAL (weak, ≥12K)`** | Target B = **`DROP`** (proven `TTT-Effect`, loses `+1.29/+2.20 W4` vs `SWA+NoPE`, widens W4 gap `+0.87`, H1/H2 caveats)
  - **Pure `ParaTTT (N=2)` (`O(1)` state)**: Target A = **`DROP (revisit ≥16K O(1)-RAM)`** | Target B = **`DROP`** (flat `384 KiB` FP16-safe state, loses `+4.37/+6.42` LM PPL & widens W4 gap `+0.88`)
- **Next Gates:** **3D** (`Engram`) → **3E** (`StepJEPA`+`STRAT`) → **3F** (Composition: `2:1 SWA-RoPE/Global-NoPE + R=1 direct_ag` + all-6L gate ablation + 3D/3E winners!) → **3G** (`GSQ-RCO`+Row-Scale KL) → **3H** (`FWEM-Mini`).
