# Phase 3 Factual Notes (`math-for-llms`)

*Keep this file strictly ≤60 lines of crisp, verified facts for clean-refresh handoffs between Gates 3A–3F.*

## Environment & Locked Baseline Anchors
- **Repo:** `C:\Users\marce\projects\math-for-llms` (Phase 3 harness in `src/math_for_llms/phase3/`; Gate 3A results in `results/phase3_gate3a/`).
- **Python:** `C:\Users\marce\projects\explorations\whistle-ptbr\.venv\Scripts\python.exe` (`$env:PYTHONPATH="C:\Users\marce\projects\math-for-llms\src"`).
- **Hardware:** GTX 1650 (4 GB VRAM, pure FP32; ALWAYS set `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` -> `< 3.2 GB`), Win 11 PowerShell 5.1.
- **Locked Baseline (`3a_baseline`, name-seeded Suite 2 `11_muon_qk_std`, 3 seeds `42,43,44`, 1,500 steps = 12.29M tok, 282,624-tok / 1,143,021-byte `val.bin`):**
  - `12.589M` SwiGLU (`d=384, 6L, 6H, 2KVH, T=256, 8k BPE`), Hybrid Muon (`lr=0.025, wd=0.05`) + AdamW (`lr=3e-3`), `batch=16×2`:
  - **FP32 = `43.565 ± 0.092` PPL (`1.34636` BPB)** | **W4A8 = `45.203`** | **RS1-CQ4 = `44.759`** | **E8-4bit = `44.522`** | `15,895 tok/s` | `1740 MiB`.
- **Triage Reference:** `C:\Users\marce\projects\explorations\whistle-ptbr\RESEARCH_TRIAGE.md`.

## Gate 3A Factual Summary (DONE — Audit `REVIEW.md`: `PASS WITH CAVEATS`; full analysis & `1B+` revisit matrix: `GATE3A_REPORT.md`)
- **Harness verified (`PASS`):** 0 init-parity mismatches across 6 arm configs, separate `data_rng`/`fb_rng`, `0.00` causal prefix leak (incl. non-zero `fb_proj`/`attnres_q`), exact `val_bpb` bytes (`1,143,021`), fair PTQ, verified iso-FLOP MAC ratios (`1.225x -> 1224`, `1.229x -> 1220`).
- **3A.1 Zero-Retraining `Recirculation` (`2608.17981`):** Best `(s=3,d=1,α=0.05)` = `43.563 ± 0.094` (`Δ=-0.002`, `p=0.317`, null); `α=0.15` hurts (`+0.249` KV / `+0.616` self); serial prefill.
- **3A.2 `Latent Feedback` (`LoRM`, `2611.20404`):**
  - Naive `W~N(0,0.02)` + Muon blew up (`74.71` iso-step / `89.88` iso-FLOP) due to 20× RMS mismatch vs tied `tok_emb` (`0.02–0.07`).
  - Scale-matched fix (`x + rms(x).detach() * W(rms_norm(shift(s)))`, zero-init, AdamW) restored contractive decode (`40.81` seq vs `40.83` p2) but still lost at `12.59M` low-TPP (`+3.952` iso-FLOP `p=0.0014`, `+0.217` iso-step `p=0.166`).
  - High-TPP probe (`d=96, 2L, U=20M, 2ep`): FB beat 2L baseline (`77.01` vs `83.90`, `p=0.0053`; lost `+4.40` at 300st), **BUT** Claude H2 verified on GPU: `lm_head=76.2%` MACs at `d=96`, so a block-FLOP-matched `4L` dense control crushed both (`63.53` PPL!).
- **3A.3 Depth Residuals (`x0_resid` vs `Block AttnRes` vs `Feedback + Block AttnRes`):**
  - `3a_x0_resid` (`+12` params, `0%` overhead, `15,812 tok/s`): **`43.438 ± 0.054` (`Δ=-0.127, p=0.0419`)**, **`W4A8=45.078` (`Δ=-0.125, p=0.0043`)**, 3/3 seeds beat baseline. Caveat (Claude M2): layer-0 `resid[0]+x0[0]≈4.60` acts as embedding gain; fails Holm correction.
  - `3a_block_attnres`: `43.479 ± 0.153` (`Δ=-0.086, p=0.568`, null), `10,029 tok/s` (`0.63x`), `2436 MiB`.
  - `3a_feedback_attnres`: wins only at `1.23x` train FLOPs under 2-pass eval (`42.949`, `Δ=-0.616, p=0.0161`, `W4A8=44.573`), loses `+2.729` iso-FLOP (`p=0.0019`), and per Claude H1 (`max|seq - pass(T+1)| = 5.55e-17`) the 1× sequential decode erases the win (`40.947` vs `40.918` on 32k subset, `p=0.85`).
- **Carry-Forward Guardrails for Gate 3B (from `REVIEW.md`):** (1) Score KV-cached sequential decode as primary metric; train with deployment recurrence. (2) Include block-FLOP-matched deeper dense controls alongside iso-param baselines. (3) Add a 1-scalar embedding-gain control arm + Holm correction.

## Gate Status & Dual-Transfer Scorecard
*(Target A = General/Code/Chat/Multimodal Small LLM ≤500M; Target B = Edge ASR `bemtevi v2` 80M–120M ONNX W4A8)*
- **Gate 3A** (`DONE` — audit `PASS WITH CAVEATS`):
  - `Recirculation` (`2608.17981`): Target A = **`DROP`** | Target B = **`DROP`** (null/harmful at 6L, serial prefill)
  - `Latent Feedback` (`2611.20404`): Target A = **`DROP`** | Target B = **`DROP`** (loses iso-FLOP at 12.59M; H1 pass2/seq mismatch; H2 4L control beats tiny FB)
  - `Block AttnRes` (`2603.15031`) & `FB+AttnRes`: Target A = **`DROP`** | Target B = **`DROP`** (null alone, 0.63x speed; combo fails iso-FLOP & 1× seq-decode)
  - `nanochat x0/resid_lambdas` (`#1`): Target A = **`CONDITIONAL`** | Target B = **`CONDITIONAL`** (`-0.127` PPL `p=0.042`, `W4A8 -0.125` `p=0.0043`, `0%` cost; verify vs 1-scalar emb-gain ctrl)
- **Gate 3B** (`Ouro`/`Huginn` + `LOOM` + `InfiLoop` + `AdaLN-Zero`): `PENDING` — **NEXT UP!**
- **Gate 3C** (`ParaTTT` FP32 + `3:1 NoPE` Hybrid + MQAR Recall): `PENDING`
- **Gate 3D** (`DeepSeek Engram` + `HashTrace` sizing): `PENDING`
- **Gate 3E** (`StepJEPA` `SIGReg` vs `+SADL` + clean-room `STRAT` OOD Reasoning): `PENDING`
- **Gate 3F** (Winner Composition Bake-Off): `PENDING`
