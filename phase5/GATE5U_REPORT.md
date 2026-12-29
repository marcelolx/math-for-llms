# Phase 5.5 — Gate 5U Report: Wave 3 Probabilistic Latents (`LeT` vMF vs Clean-Room `LLD` Theorem 2 ELBO) & Next-Gen Looped Reasoning Core (`NVIDIA Dory 2.0 / ELR` + `Polyphase`) on `champ_g6`

**Hardware:** Apple MacBook Pro M4 Pro (`MPS`, 24 GB unified RAM, 14-core CPU, `torch 2.16.0`, **`$0.00` cloud spend**)  
**Branch:** `phase5-gate5u` (branched cleanly from `origin/main` at `3a0825d`)  
**Pre-Registration:** [`gate5u_prereg.json`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5u_prereg.json) — locked and committed **prior to all training** at git commit `19278cc` (`SHA-256: 985f60ec259512efdab25d8763767346c7e8e44afe7bc184cf9fe1218f5107e9`), verified in [`gate5u_prereg.sha256`](file:///Users/marcelolx/projects/math-for-llms/phase5/gate5u_prereg.sha256).  
**Independent Read-Only CPU-Only Audit:** [`REVIEW_5U.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5U.md) ([`audit_5u_cpu.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5u/audit_5u_cpu.json), **`4/4_ALL_PASS`**).  
**Clean-Room Hygiene:** `LLD` (`arXiv:2612.34917`) and `Dory 2.0` (`arXiv:2610.12582`) implemented 100% clean-room from first-principles mathematics (zero external LLD/Dory repositories cloned or copied; AST-verified in CPU audit).

---

## 1. Executive Summary & Architecture Promotion Verdicts

| Candidate Wave 3 Mechanism | Track | Pre-Reg Hypothesis | Hypothesis Result | Final Verdict | Core Evidence & Rationale |
|---|---|---|---|---|---|
| **Clean-Room `LLD`** (`5u_lld_clean`, Theorem 2 parameter-free ELBO) | 5U.1 | `H5U.1a` | **FAIL** (`False`) | **DROP** *(Retain Mechanistic Finding)* | Confirmed **automatic Shannon reverse waterfilling (`2.41×` PQ / `2.54×` MZ `>= 2.0×`)** and healthy latent rank (`14.2/16 = 88.7%` eRank, `0.0%` dead dims, `L_CE = 0.004 nats`) with **ZERO `SIGReg`/EMA/stop_grad/β-KL**. However, log-SNR I-MMSE gradient dilution starved multi-hop autoregressive conditioning: **`51.25%` ProntoQA** (`0.0%` chain), **`0.00%` Forking Mazes**, and **`406.035 PPL` WikiText-103** vs `39.351 PPL` NTP. |
| **Clean-Room `LeT`** (`5u_let_vmf`, `vMF MixtureHead`, `κ=8√D`) | 5U.1 | `H5U.1b` | **FAIL** (`False`) | **DROP** | Decisively solved point-regression mode collapse on Forking Mazes (**`91.75%` goal reach, `89.5%` multimodal `>=2` distinct paths** vs `0.0%` for `MSE+SIGReg`, `W4=91.69%`). However, high-`κ` continuous directional loss starved 5-hop ProntoQA (**`50.0%` / `0.0%` chain**), and the codebook readout bottlenecked WikiText-103 (**`114.41 PPL` at `K=1024`, `91.62 PPL` at `K=4096`**, `+23.0%` NLL worse than `39.35 PPL` NTP at `2.55×` wallclock). |
| **Clean-Room `NVIDIA Dory 2.0 / ELR`** (`5u_dory_elr_champ_g6`, `4L×R_max=4`) | 5U.2 | `H5U.2a` | **FAIL** (`False` — 3/4 sub-criteria passed) | **CONDITIONAL** *(Ultra-Compact Edge Fallback Only; Do Not Replace Dense `champ_g6`)* | **Cured Gate 3B+'s `k=1` collapse by `60×`** (`40.178` vs `2420.162 PPL` no-distill control), achieved **strictly monotonic `k=1→4` scaling** (`40.178 → 39.450 → 39.391 → 39.386`), **`1.000×` last-loop KV** (`50%` of 8L KV, `0.0` leak), and **`2.92%` W4-all degradation** (`<=3.0%`). Missed `k=4 vs k=1 >= 4%` (`1.97%` gain) because depth distillation tightened `k=1` while costing `-1.62 PPL` at `k=4` vs fixed-loop `nodistill_ctrl` (`37.762 PPL`). Trailed BOTH `8L` iso-param (`37.111 PPL`, `-6.1%`) and `12L` iso-FLOP (`35.032 PPL`, `-12.4%`) dense `champ_g6` at higher training FLOPs (`1.52×` vs `8L`). |
| **Clean-Room `Polyphase`** (`5u_dory_polyphase_champ_g6`, `K=4` ellipse + `λ=0.05` gate) | 5U.2 | `H5U.2b`, `H5U.2c` | **FAIL** (`False`) | **DROP** | Pure `K=4` ellipse mixture improved FineWeb-Edu PPL by only **`0.025 PPL` (`~0.0006 nats/tok`)** over `base` (`39.335 → 39.310` `s42`, `39.279 → 39.254` `s43`), **`~80×` smaller than the `λ=0.05` gate penalty** — causing the learned per-token gate to rationally shut off to **`0.00%` open** on BOTH prose and Web of Lies! Meanwhile training compute ballooned **`2.06×` vs Dory / `3.13×` vs `8L` dense** (`1,905` TMacs, `3.05×` slower wallclock) with **`-5.92%` vs `8L`** and **`-12.20%` vs `12L` iso-FLOP** PPL. |

> **Bottom Line for Phase 6:** Standard discrete **`NTP`** on dense **`champ_g6`** (`2:1 SWA64-RoPE + Global-NoPE + g6 + direct_ag + HostRAM INT4 Engram`) remains **undefeated** on iso-param, iso-FLOP, iso-wallclock, `W4-all` PTQ, and `B=1` latency. Drop `LeT`, `LLD`, and `Polyphase`; keep `Dory 2.0 / ELR` strictly as an optional `CONDITIONAL` recipe only if a future `0.62×`-param / `0.50×`-KV anytime-depth edge tier is explicitly needed (and only after training with last-loop KV consistency).

---

## 2. Track 5U.1 — Probabilistic Latent Objectives (`LeT` vMF vs Clean-Room `LLD` Theorem 2 ELBO vs `MSE+SIGReg` vs `NTP`)

### 2.1 Test 1: Leak-Free Branching Deduction Suite (`5-Hop ProntoQA` & `Forking Mazes`, `~12.8M` `champ_g6`, 2 Seeds `42, 43`)

All 4 arms were trained cleanly per task (`1,500` steps, `B=48`, `HybridMuon`, trapezoid LR) on fresh online streams with cryptographic SHA-256 `70/15/15` disjoint directed edges (`0` train/val/test edge or chain overlap, `100%` atomic entity coverage, `800` held-out test instances per task; [`summary_5u1_probabilistic_latents.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5u/summary_5u1_probabilistic_latents.json)).

#### Table 2.1 — Track 5U.1 Test 1: 2-Seed (`42, 43`) Mean Held-Out Performance, Multimodal Diversity, Centered eRank & LLD Waterfilling

| Arm (`~12.8M` `champ_g6`) | Active Params | **PQ Ans Acc (FP32 / W4)** | **PQ Full Chain** | **MZ Goal Reach (FP32 / W4)** | **MZ Valid Edge** | **MZ Multi-Modal (`>=2` Paths / 4 Samp)** | **Centered `eRank` (PQ / MZ)** | **LLD Waterfilling (`rms_b / rms_f`)** | Train Time (PQ / MZ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5u_ntp`** *(Baseline)* | `12.73M` | **`100.00% / 100.00%`** | **`100.00%`** | **`95.25% / 95.06%`** | **`98.07%`** | **`94.00%`** (`2.44` paths) | **`63.93 / 78.67`** | — | `202.9s / 187.1s` |
| `5u_mse_sigreg` *(Gate 3E Ctrl)* | `13.12M` | `100.00% / 100.00%` | `100.00%` | `91.12% / 90.87%` | `97.38%` | **`0.00%`** *(Collapsed!)* | `30.19 / 32.05` *(Low)* | — | `200.6s / 189.1s` |
| `5u_let_vmf` *(Clean-Room LeT)* | `13.27M` | `50.00% / 50.00%` | `0.00%` | `91.75% / 91.69%` | `96.78%` | **`89.50%`** (`2.37` paths) | `35.01 / 55.11` | — | `209.9s / 194.8s` |
| `5u_lld_clean` *(Clean-Room LLD)* | `12.84M` | `51.25% / 51.06%` | `0.00%` | `0.00% / 0.00%` | `6.20%` | `0.00%` | `63.79 / 70.22` | **`2.413× / 2.542×`** | `204.8s / 190.4s` |

- **Per-Seed Consistency:**
  - `5u_ntp`: PQ `100.0% / 100.0%`, MZ `95.25% / 95.25%` (`multi = 95.5% / 92.5%`).
  - `5u_mse_sigreg`: PQ `100.0% / 100.0%`, MZ `92.62% / 89.62%` (`multi = 0.0% / 0.0%`; nearest-token rollout `99.0%` on `s42`, confirming deterministic single-mode mastery with zero branching diversity).
  - `5u_let_vmf`: PQ `50.00% / 50.00%` (`s42` tied readout `48.25%`), MZ `91.75% / 91.75%` (`multi = 90.5% / 88.5%`; `s42` tied readout `92.50%`).
  - `5u_lld_clean`: PQ `52.00% / 50.50%` (`WF = 2.379× / 2.447×`), MZ `0.00% / 0.00%` (`valid_edge = 5.50% / 6.90%`, `WF = 2.479× / 2.605×`).

### 2.2 Test 2: `WikiText-103` `12.8M` Language Modeling Check (`s42`, `1,500` Steps, `12.29M` Tokens, `T=256`, `V=8192`)

#### Table 2.2 — Track 5U.1 Test 2: `WikiText-103` `12.8M` `champ_g6` LM Comparison (`s42`)

| Arm (`WikiText-103`, `V=8192`) | Active Params | **Test NLL** | **Test FP32 PPL** | **Test `W4-all` PPL** (`Δ%`) | Tied Aux PPL | **Centered `eRank`** | Train Sec (`tok/s`) | ELBO / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`5u_ntp_wt`** *(Baseline)* | `12.82M` | **`3.6725`** | **`39.351`** | **`40.518`** (`+2.97%`) | — | **`143.51`** | **`476.3s`** (`25,799`) | Clean sweep |
| `5u_let_vmf_wt_k1024` | `13.37M` | `4.7398` | `114.408` | `118.549` (`+3.62%`) | `54.283` | `128.79` | `700.2s` (`17,549`) | `+29.06%` NLL vs NTP |
| `5u_let_vmf_wt_k4096` | `14.55M` | `4.5176` | `91.616` | `95.879` (`+4.65%`) | `54.482` | `142.60` | `1,213.5s` (`10,126`) | `+23.01%` NLL vs NTP (`2.55×` slower) |
| `5u_lld_wt` (`d_lat=32`) | `16.52M` | `6.0064` | `406.035` | `414.892` (`+2.18%`) | — | `103.35` | `547.0s` (`22,464`) | `L_CE=0.757`, `L_diff=5.037`, `L_prior=0.213` |

### 2.3 Mechanistic Diagnosis of Track 5U.1
1. **`LLD` Theorem 2 ELBO (`H5U.1a = False`, `DROP`):** The mathematical elegance of Theorem 2 is real and verified: without ANY collapse-prevention hacks (no SIGReg, no EMA, no `stop_grad`, no BatchNorm, no `β`-KL), `CleanRoomLLDHead` learned a near-full-rank latent space (`14.22/16` PQ, `14.17/16` MZ, `0.0%` dead dims), near-exact discrete decodability (`L_CE = 0.0039–0.0050 nats`), and automatic **Shannon reverse waterfilling (`2.41×–2.54×` higher latent RMS on branching/entity tokens than predictable filler tokens)**. The fatal bottleneck is **I-MMSE credit assignment into the causal prior field `ℓ_θ(h_dec<t)`**: over `γ ∈ [0.05, 64.0]`, the Gaussian observation term `sqrt(γ(1+γ))(Z_γ · E)` swamps `ℓ_θ` at high SNR while the `γ` Jacobian suppresses gradients at low SNR, leaving `L_diff` at `1.91–2.54 nats` on deduction and `5.04 nats` on WT-103.
2. **`LeT` `vMF MixtureHead` (`H5U.1b = False`, `DROP`):** `LeT` validated its core probabilistic claim on branching mazes — recovering **`89.5%` multimodal diversity** (nearly matching NTP's `94.0%`, vs `0.0%` for `MSE+SIGReg`) with minimal W4 degradation (`91.75% → 91.69%`). However, on exact 5-hop induction (`ProntoQA`), the large `κ = 8√384 = 156.8` continuous directional penalty overwhelmed optimization (`50.0%`), and on natural language (`V=8192`), projecting through `K=1024–4096` shared hyperspherical codes lost `+0.85–1.07 nats/tok` (`91.6–114.4` vs `39.35 PPL`) while slowing training by `1.47×–2.55×`. Even its tied auxiliary readout paid a `+15 PPL` tax (`54.3` vs `39.35`).

---

## 3. Track 5U.2 — Next-Gen Looped Reasoning Core (`NVIDIA Dory 2.0 / ELR` + `Polyphase` on `28.6M` `champ_g6`)

### 3.1 Leak-Free `FineWeb-Edu` Stream & Accounting
- Streamed `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `streaming=True`, `32.6s`, `18,177` docs scanned, `1` exact dup dropped, `67` 7-gram overlaps dropped, `0` doc-hash overlap: `21,962,701` train / `524,288` val / `524,288` test tokens; [`fwedu_manifest_5u.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5u/fwedu_manifest_5u.json)).
- Trained all 4 pre-registered arms across **2 seeds (`42, 43`)** plus the dedicated `5u_dory_nodistill_ctrl` (`s42`) ablation at `T=512`, `B_eff=32`, reporting **BOTH iso-token (`1,250` steps = `20.48M` tokens) AND exact iso-FLOP (`12L` at `1,402` steps = `22.97M` tokens = `969.96` TMacs matching Dory's `925.3` TMacs)** ([`summary_5u2_dory_polyphase.json`](file:///Users/marcelolx/projects/math-for-llms/results/phase5_gate5u/summary_5u2_dory_polyphase.json)).

### 3.2 `FineWeb-Edu` Perplexity, Elastic Depth (`k=1→4`), `W4-all` PTQ & Iso-FLOP / Iso-Wallclock Comparison

#### Table 3.1 — Track 5U.2: 2-Seed (`42, 43`) Mean `FineWeb-Edu` Test PPL (FP32 & `W4-all`), Compute & Wallclock

| Arm (`champ_g6`, `T=512`) | Active / Total Params | Steps (Tokens) | Train Fwd TMacs | Train Wallclock (`tok/s`) | **Iso-Token Test FP32 PPL** | **Final Test FP32 PPL** | **Final Test `W4-all` PPL (`Δ%`)** | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`5u_dense_champ_g6_iso_param`** (`8L`) | `28.65M / 62.20M` | `1,250` (`20.48M`) | **`608.36`** | **`1,633.7s`** (`12,537`) | `37.111` | `37.111` | `38.086` (`+2.63%`) | Pareto winner on iso-param & wallclock |
| **`5u_dense_champ_g6_iso_flop`** (`12L`) | `40.74M / 74.30M` | `1,402` (`22.97M`) | `969.96` | `2,688.0s` (`8,546`) | **`35.903`** | **`35.032`** | **`35.957`** (`+2.64%`) | Best overall PPL at matched Dory FLOPs & wallclock! |
| `5u_dory_elr_champ_g6` (`4L×R4`) | **`17.89M / 51.44M`** (`0.62×`) | `1,250` (`20.48M`) | `925.29` | `2,708.3s` (`7,562`) | `39.386` (`k=4`) | `39.386` (`k=4`) | `40.538` (`+2.92%`) | `k1→k4`: `40.178 → 39.450 → 39.391 → 39.386` |
| `5u_dory_nodistill_ctrl` (`s42`, fixed `R=4`) | `17.89M / 51.44M` (`0.62×`) | `1,250` (`20.48M`) | `1,182.54` | `3,120.2s` (`6,564`) | `37.762` (`k=4`) | `37.762` (`k=4`) | `38.938` (`+3.11%`) | `k1=2420.16`, `k2=1076.35`, `k3=75.96`, `k4=37.76` |
| `5u_dory_polyphase_champ_g6` (`4L×R3+K4`) | `17.89M / 51.44M` (`0.62×`) | `1,250` (`20.48M`) | `1,905.00` (`3.13×`) | `4,992.5s` (`4,102`) | `39.307` (`soft/hard`) | `39.307` (`soft/hard`) | `40.496` (`+3.02%`) | `gate_open=0.00%`; `pure_poly=39.282` (`-0.025 PPL`) |

#### Table 3.2 — Elastic-Depth `k = 1 → 4` Scaling & Self-Teaching Depth Distillation Ablation (`FineWeb-Edu` Test PPL)

| Loop Arm | `k = 1` (FP32 / W4) | `k = 2` (FP32 / W4) | `k = 3` (FP32 / W4) | `k = 4` (FP32 / W4) | Monotonic? | `k=4` vs `k=1` Gain |
|---|---|---|---|---|:---:|---:|
| **`5u_dory_elr_champ_g6`** *(2-seed mean)* | **`40.178` / `41.353`** | **`39.450` / `40.603`** | **`39.391` / `40.540`** | **`39.386` / `40.538`** | **YES** | `+1.97%` *(target `>=4%`)* |
| `5u_dory_nodistill_ctrl` *(s42, Gate 3B+ repro)* | `2420.162` / `2590.410` | `1076.350` / `1178.375` | `75.962` / `78.777` | `37.762` / `38.938` | YES *(catastrophic `k<4`)* | `+98.44%` |
| `5u_dory_polyphase_champ_g6` *(no-poly sweep)* | `40.007` / `41.224` | `39.333` / `40.524` | `39.307` / `40.497` | `171.694` / `177.354` *(OOD `R>3`!)* | `k=1..3` only | — |

### 3.3 Reasoning Stress Tests (`Web of Lies` `L=6..12` & Zero-Shortcut `MQAR Q=4/16`) & Real M4 Pro `B=1` Latency

#### Table 3.3 — Track 5U.2 Reasoning Benchmarks (2-Seed Mean) & Real M4 Pro `B=1` Decode Latency (`T=256`, `s42`)

| Arm | **Web of Lies `L=6..12` (FP32 / W4)** | Polyphase Reasoning Gate Open | **MQAR `ID T=256` (Acc / Deranged)** | **MQAR `OOD T=512` (Acc / Deranged)** | **MPS `B=1` `ms/tok` (`tok/s`)** | **CPU `B=1` `ms/tok` (`tok/s`)** | Active KV Cache |
|---|---:|---:|---:|---:|---|---|---|
| `5u_dense_champ_g6_iso_param` (`8L`) | `48.75% / 49.37%` | — | `5.88% / 5.96%` | `6.51% / 6.56%` | `2.450 ms` (`408.2`) | `2.571 ms` (`389.0`) | `1.00×` (`8L`) |
| `5u_dense_champ_g6_iso_flop` (`12L`) | `50.50% / 50.25%` | — | `5.73% / 6.05%` | `6.15% / 6.13%` | `3.385 ms` (`295.4`) | `3.669 ms` (`272.6`) | `1.50×` (`12L`) |
| `5u_dory_elr_champ_g6` (`4L×R4`) | `50.56% / 49.12%` *(k1: `48.88%`)* | — | `5.69% / 5.54%` | `5.66% / 5.90%` | `k1: 1.662` (`601.8`) / `k4: 4.662` (`214.5`) | `k1: 1.522` (`657.2`) / `k4: 5.004` (`199.8`) | **`0.50×`** (`4L` exact `1.0×` last-loop) |
| `5u_dory_polyphase_champ_g6` | `48.69% / 49.12%` | **`0.00%`** | `5.84% / 5.67%` | `5.52% / 5.64%` | `k1: 1.629` (`614.0`) / `poly: 3.873` (`258.2`) | `k1: 1.533` (`652.2`) / `poly: 3.932` (`254.3`) | **`0.50×`** (`4L` exact `1.0×` last-loop) |

### 3.4 Mechanistic Diagnosis of Track 5U.2
1. **Dory 2.0 / ELR (`H5U.2a = False`, `CONDITIONAL`):**
   - **Genuine win:** Combining Adaptive-Delta updates, zero-init `(τ, κ)` `direct_ag` conditioning, `12%` `k=1` override, delayed mixed-depth, and self-teaching Depth Distillation (`weight=0.5`) completely eliminated Gate 3B+'s `k=1` catastrophe (`2420.16 → 40.18 PPL`, a `60×` improvement!) while achieving strictly monotonic `k=1 → k=4` scaling (`40.178 → 39.450 → 39.391 → 39.386`), exact `1.000×` last-loop KV (`50%` of 8L KV), and `2.92%` W4 degradation.
   - **Honest iso-param / iso-FLOP trade-off:** At `20.48M` tokens, depth distillation pulls `k=1` so close to `k=4` (`1.97%` spread vs `>=4%` target) while imposing a `-1.62 PPL` capacity tax on `k=4` (`39.386` vs `37.762` fixed-`R=4` control). Against dense `champ_g6`, Dory 2.0 uses `0.624×` active parameters and runs `1.47×–1.69×` faster at `k=1`, **but at `k=4` it is `1.90×–1.95×` slower than `8L` dense (`4.66–5.00` vs `2.45–2.57 ms/tok`), costs `1.52×` more training FLOPs (`925` vs `608` TMacs), and loses by `-2.28 PPL` vs `8L` (`37.111`) and `-4.35 PPL` vs `12L` iso-FLOP (`35.032`)**. Furthermore, parallel training vs last-loop KV streaming introduces a `k>1` NLL gap (`2.68–2.83` vs `3.79–3.83` on 64-tok probes) that must be closed with last-loop-consistent training if `k>1` streaming is ever deployed.
2. **Polyphase (`H5U.2b = False`, `H5U.2c = Do Not Promote`, `DROP`):**
   - At `28.6M` scale, branching `h^(R)` along a learned 2-vector ellipse (`||a|| = 1.418`, `||b|| = 1.447`) for `K=4` parallel passes and taking the exact `log-mean-prob` mixture yielded only **`-0.025 PPL` (`~0.0006 nats/tok`)** over the single-point base head (`39.335 → 39.310` `s42`, `39.279 → 39.254` `s43`). Because `0.0006 << λ = 0.05`, the Appendix E sparsity gate rationally collapsed to `0.00%` open on both prose and Web of Lies, rendering the `3.13×` training FLOP overhead (`1,905` TMacs, `4,992s` wallclock) pure deadweight.
3. **Reasoning Benchmarks (`Web of Lies` & `MQAR`):** Neither looping (`Dory 2.0`) nor parallel mixture branching (`Polyphase`) broke the `~50%` multi-step parity wall on `Web of Lies` (`L=6..12`, 350 FT steps) or the `1/16 = 6.25%` random-value floor on 1,500-step `MQAR Q=4/16` (`V=512`, where `acc ≈ key_deranged_old_pct`, verifying zero shortcuts). Notably, `12L` dense (`50.50%`) matched `Dory 2.0` (`50.56%`) on Web of Lies while crushing it on FineWeb-Edu (`35.03` vs `39.39 PPL`).

---

## 4. Artifact Footprint, Hygiene & Phase 6 Recommendation

- **Independent CPU Audit:** [`REVIEW_5U.md`](file:///Users/marcelolx/projects/math-for-llms/phase5/REVIEW_5U.md) — **`4/4_ALL_PASS`** (`19278cc` pre-reg provenance, `42/42` strict RFC-8259 JSONs, clean-room AST verified, live CPU reload of `5u_lld_clean`, `5u_let_vmf`, `5u_dory_elr_champ_g6`, and `5u_dory_polyphase_champ_g6`, `0.0` 2-seed re-aggregation discrepancy).
- **Disk & Budget Compliance:** All temporary token caches (`tmp_fwedu/`) and FP16 checkpoints (`tmp_ckpts/`) deleted post-audit; retained `results/phase5_gate5u/` is **`180 KiB` (`0.176 MiB` << `5 MB` limit)**; macOS `/` free disk preserved at **`89 GiB` (`>= 85 GiB` budget)**; **`$0.00` cloud spend**; `/Users/marcelolx/nearchx/Delevo` untouched.
- **Phase 6 Architectural Decision:** Keep **standard discrete `NTP`** + **dense `champ_g6`** (`2:1 SWA64-RoPE + Global-NoPE + all-layer g6 + direct_ag + HostRAM INT4 Engram` + Gate `5T.1` `K=4` Span-Write FWEM) as the undisputed Phase 6 foundation. **DROP `LLD`, `LeT`, and `Polyphase`**; archive **`Dory 2.0 / ELR`** strictly as **`CONDITIONAL`** for future memory-starved elastic-depth edge tiers.
