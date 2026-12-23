# Phase 3 Factual Notes (`math-for-llms`)

*Keep this file strictly ≤60 lines of crisp, verified facts for clean-refresh handoffs between Gates 3A–3F.*

## Environment & Locked Baseline Anchors
- **Repo:** `C:\Users\marce\projects\math-for-llms` (`src/math_for_llms/phase3/`; `results/phase3_gate3a/`, `results/phase3_gate3b/`).
- **Python:** `C:\Users\marce\projects\math-for-llms\.venv\Scripts\python.exe` (native editable install; `torch 2.14.1+cu126`).
- **Hardware:** GTX 1650 (4 GB VRAM, pure FP32; ALWAYS `set_per_process_memory_fraction(0.78, device=0)` -> `< 3.2 GB`), Win 11 PS 5.1.
- **Locked Dense Anchors (3 seeds `42,43,44`, 1,500 st = 12.29M tok, 282,624-tok / 1,143,021-byte `val.bin`):**
  - `3b_dense_3L` (`7.867M`, `W4=3.87MiB`, `blk=5.01M`): **FP32 `47.866±0.064`** (`1.37995` BPB) | `W4A8=49.923` | `decGPU=4.18ms`.
  - `3a_baseline` (`6L`, `12.589M`, `W4=6.19MiB`, `blk=10.03M`): **FP32 `43.565±0.092`** (`1.34636` BPB) | `W4A8=45.203` | `RS1=44.759` | `E8=44.522` | `decGPU=8.33ms`.
  - `3b_dense_12L` (`12L`, `22.031M`, `W4=10.83MiB`, `blk=20.05M`): **FP32 `40.620±0.201`** (`1.32138` BPB) | `W4A8=41.987` | `RS1=41.574` | `E8=41.368` | `decGPU=16.98ms`.

## Gate 3A Factual Summary (DONE — Audit `REVIEW.md`: `PASS WITH CAVEATS`; details: `GATE3A_REPORT.md`)
- `Recirculation` (`2608.17981`), `Latent Feedback` (`2611.20404`), `Block AttnRes` (`2603.15031`), `FB+AttnRes`: all **`DROP`** at 6L/12.59M.
- `nanochat x0_resid` (`+12` params, `0%` overhead): `43.438±0.054` (`Δ=-0.127, p=0.042`), `W4A8=45.078` (`p=0.0043`). Gate 3B `emb_gain` is null (`43.567, p=0.947`), refuting M2, but `x0_resid` vs `emb_gain` is Holm-null (`p=0.095, p_holm=0.378`) -> weak `CONDITIONAL`.

## Gate 3B Factual Summary (DONE — Audit `REVIEW_3B.md`: `PASS WITH CAVEATS`; details: `GATE3B_REPORT.md`)
- **Harness verified (`PASS`):** `0` init mismatches, cross-codebase logit diff `0.0`, causality leak `0.00`, FP32 KV-decode parity `≤3.195e-5` across all 36 trained ckpts, peak VRAM `≤3034 MiB`, Holm p-values reproduced to `±5e-5`.
- **3B.0 Controls:** `3b_emb_gain` (`g≈2.60`) = `43.567±0.103` (`Δ=+0.002, p=0.947`, null).
- **3B.1 `LOOM` + `AdaLN-Zero` Ladder (1,500 st = 12.29M tok, ~1 TPP):**
  - Plain `LOOM` stalls past `R=2`: `3Lx2=46.842±0.544` → `3Lx4=47.367±1.022`; `6Lx2=42.805±0.124` (`-0.760` vs `6L`, `p_holm=0.0079`).
  - `AdaLN-Zero` (folds to `27,648` per-(loop,layer) constants, `0` folded MACs) wins `9/9` seeds: `3Lx2=45.737±0.365` (`-1.105`), `3Lx4=45.241±0.380` (`-2.126`, breaks `R=2`), **`6Lx2=42.020±0.211`** (`-1.545` vs `6L`, **`p_holm=0.0236`**; `W4A8=43.590, p_holm=0.0274`; recovers `52.5%` of `6L→12L` gap at `41%` fewer params).
  - **Audit GPU Controls (s42) — Decisive Boundaries:** (1) **H1 iso-train-FLOP `6L` (`2,642` st = `21.64M` tok, `855.2` GMACs)** hit **`36.852` PPL** (`W4A8=38.569`), crushing `6Lx2+AdaLN` (`41.778`) by `-4.93` PPL at `1×` disk bytes, `0.5×` latency & `0.5×` KV! (2) **M1 `R=1` `dense_6L_adaln` (`1,500` st)** hit **`43.079`** (`-0.381` vs `43.460` base, `L0 g1=-0.01`, `0` folded MACs — promising `3F` candidate!), showing ~half of `6Lx2+AdaLN`'s `-0.785` gain is dense LayerScale/affine and half is loop-specific (`r=0 L0 g1=-0.92`).
- **3B.2 `InfiLoop` (`2610.11570`, `3Lx4`):** Paper-closest residual proposal (`z=h+δ`) failed (`50.420`, `γ1=0.071`). Post-hoc bounded AttnRes hybrid (`z=δ`) flattened `h_rms` (`5.35→5.94`), failed alone (`49.603`), and hit `44.709±0.350` with `AdaLN` (`-0.532` vs `LOOM+AdaLN`, `p=0.0244`, **Holm `0.171`**, W4A8 **Holm `0.544`**, worse `R=8` extrap `78.30` vs `55.82`) -> `DROP (revisit w/ deep supervision)`.
- **Carry-Forward Guardrails for Gate 3C:** Include iso-train-FLOP + iso-decode-FLOP controls, test ≥2 TPP regimes, report fast-weight/KV bytes per token, evaluate W4A8 on decode path, freeze pre-registered Holm family.

## Gate Status & Dual-Transfer Scorecard
*(Target A = General/Code/Chat/Multimodal Small LLM ≤500M; Target B = Edge ASR `bemtevi v2` 80M–120M ONNX W4A8)*
- **Gate 3A** (`DONE`): `Recirculation` / `Latent Feedback` / `Block AttnRes` / `FB+AttnRes` = **`DROP` / `DROP`**; `x0_resid` = **`CONDITIONAL` / `CONDITIONAL`** (weak, Holm-null).
- **Gate 3B** (`DONE` — audit `PASS WITH CAVEATS`, H1 & M1 verified on GPU):
  - `emb_gain`: Target A = **`DROP`** | Target B = **`DROP`** (clean null `+0.002`)
  - `LOOM + AdaLN-Zero`: Target A = **`CONDITIONAL`** | Target B = **`CONDITIONAL`** (iso-token win at `1×` disk bytes, but loses `-4.93` PPL to iso-train-FLOP `6L` at ~1 TPP & pays `2×` KV/latency; revisit only at `100+` TPP / strict disk cap; bonus `R=1` folded per-layer affine/gate `-0.381` PPL on s42 -> test in 3F!)
  - `InfiLoop` (`2610.11570`): Target A = **`DROP (revisit)`** | Target B = **`DROP`** (paper-closest lost `+3.05`; post-hoc `z=δ+AdaLN` Holm-null `0.171/0.544` & worse `R=8`; revisit only w/ deep supervision)
- **Gate 3B+** (`OmegaLoop CLR`/`SRP` + `U-MoLT`/`MoLT-KV` + `Final-Loop Mixtures` + 3-seed `R=1` Folded Affine+Gate): `PENDING` — **NEXT UP!**
- **Gate 3C** (`ParaTTT` FP32 + `3:1 NoPE` Hybrid + `Muse-Glimmer` + MQAR Recall): `PENDING`
- **Gate 3D** (`DeepSeek Engram` + `HashTrace` sizing): `PENDING`
- **Gate 3E** (`StepJEPA` `SIGReg` vs `+SADL` + clean-room `STRAT` OOD Reasoning): `PENDING`
- **Gate 3F** (Winner Composition Bake-Off + folded per-layer affine/gate test): `PENDING`
