"""Phase 6 — Gate 6N Sub-Track 6N.2b: Clean-Room `SpinQuant` (`ICLR 2025`) Learned Orthogonal
Cayley Rotations vs Deterministic `RS1` Rudin-Shapiro `D·H` vs Unrotated PTQ.

Implements:
  - Exact Cayley orthogonal parameterization `R = R_init @ (I + A)^{-1} (I - A)` where
    `A = U - U^T` is skew-symmetric (`A = -A^T`), guaranteeing `||R^T R - I||_F < 1e-5`
    at every optimization step!
  - `R_1 in O(D)` (`512 x 512`) residual-stream rotation + per-layer `R_2^{(l)} in O(d_head)`
    (`64 x 64`) head V-O rotation (sharing one `R_2^{(global)}` across SVFormer-KV Global
    layers `L={2,5,7}` and independent `R_2^{(l)}` for Local layers `L={0,1,3,4,6}`).
  - Exact FP32 mathematical invariance verification (`< 1e-4` max abs logit diff).
  - Calibration on `128` training-stream sequences (`200` Adam steps, `< 10 min` MPS) under:
      1. `w4_only_all`: W4 weights (`g=128`), FP activations, INT4 Engram tables
      2. `w4a8_all`   : W4 weights (`g=128`), dynamic per-token INT8 activations, INT4 Engram
      3. `w4a4_all`   : W4 weights (`g=128`), dynamic per-token INT4 activations, INT4 Engram
  - Full `N=1,023` FineWeb-Edu test chunk evaluation (saving `chunk_nlls` for exact 10k
    paired chunk bootstraps with `seed=2026`).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import single_rs_hadamard
from math_for_llms.models import _hadamard_matrix
from math_for_llms.phase3.eval_suite import sync_device
from math_for_llms.phase6.gate6n_models import Gate6NLM


def build_rs1_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Exact deterministic `RS1` Rudin-Shapiro `D·H_n` orthogonal matrix (`n` power of 2)."""
    H = torch.from_numpy(_hadamard_matrix(n)).to(device=device, dtype=torch.float32)
    return single_rs_hadamard(H)


def cayley_from_skew_param(A_raw: torch.Tensor, R_init: torch.Tensor) -> torch.Tensor:
    """Compute exact orthogonal `R = R_init @ (I + A)^{-1} (I - A)` with `A = 0.5 * (A_raw - A_raw^T)`,
    followed by 2 differentiable Newton-Schulz polish steps so FP32 `||R^T R - I||_F < 1e-5` even at 512x512!
    """
    A = 0.5 * (A_raw - A_raw.transpose(-1, -2))
    n = A.shape[-1]
    eye = torch.eye(n, device=A.device, dtype=A.dtype)
    C = torch.linalg.solve(eye + A, eye - A)
    R = R_init @ C
    for _ in range(2):
        R = R @ (1.5 * eye - 0.5 * (R.transpose(-1, -2) @ R))
    return R


def orth_frob_error(R: torch.Tensor) -> float:
    Rf = R.detach().float()
    eye = torch.eye(Rf.shape[-1], device=Rf.device, dtype=torch.float32)
    return float((Rf.T @ Rf - eye).norm().item())


class SpinQuantCayleyRotations(nn.Module):
    """Learnable SpinQuant Cayley rotations `R_1 (D x D)` + per-layer `R_2 (Dh x Dh)`."""

    def __init__(self, model: Gate6NLM, init_from_rs1: bool = True, device: torch.device | None = None):
        super().__init__()
        dev = device if device is not None else next(model.parameters()).device
        D = int(model.cfg.dim)
        Dh = int(model.cfg.head_dim)
        L = int(model.cfg.layers)
        self.layers = L
        self.first_global = model.first_global_layer
        self.global_layers = set(model.cfg.global_layers) if model.cfg.arch == "hybrid_swa_nope" else set(range(L))
        self.share_global_v = bool(model.g6n_cfg.use_svformer_kv)

        R1_0 = build_rs1_matrix(D, dev) if init_from_rs1 else torch.eye(D, device=dev, dtype=torch.float32)
        R2_0 = build_rs1_matrix(Dh, dev) if init_from_rs1 else torch.eye(Dh, device=dev, dtype=torch.float32)
        self.register_buffer("R1_init", R1_0)
        self.register_buffer("R2_init", R2_0)

        self.A1 = nn.Parameter(torch.zeros(D, D, device=dev, dtype=torch.float32))

        # Distinct R2 slots: 1 shared slot for SVFormer Global-NoPE layers, 1 per Local layer
        self.layer_to_r2_slot: list[int] = []
        n_slots = 0
        global_slot: int | None = None
        for l in range(L):
            if self.share_global_v and (l in self.global_layers):
                if global_slot is None:
                    global_slot = n_slots
                    n_slots += 1
                self.layer_to_r2_slot.append(global_slot)
            else:
                self.layer_to_r2_slot.append(n_slots)
                n_slots += 1
        self.n_r2_slots = n_slots
        self.A2 = nn.ParameterList([
            nn.Parameter(torch.zeros(Dh, Dh, device=dev, dtype=torch.float32)) for _ in range(n_slots)
        ])

    def get_rotations(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        R1 = cayley_from_skew_param(self.A1, self.R1_init)
        R2_slots = [cayley_from_skew_param(a2, self.R2_init) for a2 in self.A2]
        R2_per_layer = [R2_slots[slot] for slot in self.layer_to_r2_slot]
        return R1, R2_per_layer

    @torch.no_grad()
    def max_orth_error(self) -> dict[str, float]:
        R1, R2_list = self.get_rotations()
        e1 = orth_frob_error(R1)
        e2 = max(orth_frob_error(r) for r in R2_list)
        return {"R1_orth_frob_err": e1, "R2_max_orth_frob_err": e2, "max_orth_frob_err": max(e1, e2)}


@torch.no_grad()
def verify_spinquant_fp32_invariance(
    model: Gate6NLM,
    R1: torch.Tensor,
    R2_per_layer: list[torch.Tensor],
    device: torch.device,
    seq_len: int = 64,
    seed: int = 202695,
) -> dict[str, Any]:
    """Verify exact `< 1e-4` FP32 invariance under orthogonal `(R_1, R_2)` AND `< 1e-5` orthogonality."""
    was_train = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(1, model.cfg.vocab_size, (2, seq_len), generator=g).to(device)

    lg_base = model(x, quant_override="none")
    lg_rot = model(x, quant_override="none", rot_r1=R1, rot_r2_per_layer=R2_per_layer)
    max_diff = float((lg_base - lg_rot).abs().max().item())
    mean_diff = float((lg_base - lg_rot).abs().mean().item())
    e1 = orth_frob_error(R1)
    e2 = max(orth_frob_error(r) for r in R2_per_layer)
    if was_train:
        model.train()
    return {
        "R1_orth_frob_err": float(f"{e1:.3e}"),
        "R2_max_orth_frob_err": float(f"{e2:.3e}"),
        "fp32_max_logit_diff": float(f"{max_diff:.3e}"),
        "fp32_mean_logit_diff": float(f"{mean_diff:.3e}"),
        "pass": bool(max(e1, e2) < 1e-5 and max_diff < 1e-4),
    }


def optimize_spinquant_cayley(
    model: Gate6NLM,
    calib_tokens: np.ndarray,
    quant_mode: str,
    device: torch.device,
    n_seqs: int = 128,
    seq_len: int = 512,
    steps: int = 200,
    batch_size: int = 8,
    lr: float = 1.5e-2,
    seed: int = 202696,
) -> tuple[SpinQuantCayleyRotations, dict[str, Any]]:
    """Optimize `(R_1, R_2)` via Cayley-transform Adam on `128` training-stream calibration
    sequences (`200` steps) with frozen model weights!
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Extract exact deterministic 128 calibration sequences from training stream
    rng = np.random.default_rng(seed)
    max_off = len(calib_tokens) - seq_len - 2
    offs = rng.integers(0, max_off, size=n_seqs)
    cal_x = np.stack([calib_tokens[o : o + seq_len] for o in offs]).astype(np.int64)
    cal_y = np.stack([calib_tokens[o + 1 : o + seq_len + 1] for o in offs]).astype(np.int64)

    sq = SpinQuantCayleyRotations(model, init_from_rs1=True, device=device)
    opt = torch.optim.Adam(sq.parameters(), lr=lr, betas=(0.9, 0.95))

    t0 = time.perf_counter()
    init_loss = None
    final_loss = None
    loss_hist: list[float] = []

    for step in range(1, steps + 1):
        # Cosine decay 1.0 -> 0.1
        mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        idx = rng.integers(0, n_seqs, size=batch_size)
        xb = torch.from_numpy(cal_x[idx]).to(device)
        yb = torch.from_numpy(cal_y[idx]).to(device)

        opt.zero_grad(set_to_none=True)
        R1, R2_list = sq.get_rotations()
        lg = model(xb, quant_override=quant_mode, rot_r1=R1, rot_r2_per_layer=R2_list)
        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sq.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        if step == 1:
            init_loss = lv
        if step % 50 == 0 or step == steps:
            loss_hist.append(round(lv, 5))
        final_loss = lv

    sync_device(device)
    wall_sec = round(time.perf_counter() - t0, 2)
    with torch.no_grad():
        R1_f, R2_f = sq.get_rotations()
        inv_chk = verify_spinquant_fp32_invariance(model, R1_f, R2_f, device=device, seq_len=64)
        assert inv_chk["pass"], f"SpinQuant Cayley invariance failed after opt ({quant_mode}): {inv_chk}"

    return sq, {
        "quant_mode": quant_mode,
        "n_calib_seqs": n_seqs,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "wall_sec": wall_sec,
        "init_batch_loss": round(float(init_loss or 0.0), 5),
        "final_batch_loss": round(float(final_loss or 0.0), 5),
        "loss_checkpoints": loss_hist,
        "invariance_check": inv_chk,
    }


@torch.no_grad()
def eval_fwedu_with_rotation(
    model: Gate6NLM,
    tok_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_mode: str,
    rot_r1: torch.Tensor | None = None,
    rot_r2_per_layer: list[torch.Tensor | None] | None = None,
) -> dict[str, Any]:
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nll = 0.0
    tot_tok = 0
    chunk_nlls: list[float] = []

    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([tok_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([tok_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        lg = model(
            torch.from_numpy(x_np).to(device),
            quant_override=quant_mode,
            rot_r1=rot_r1,
            rot_r2_per_layer=rot_r2_per_layer,
        )
        nll = F.cross_entropy(
            lg.float().reshape(-1, lg.shape[-1]),
            torch.from_numpy(y_np).to(device).reshape(-1),
            reduction="none",
        ).reshape(B, seq_len).cpu().numpy()
        tot_nll += float(nll.sum())
        tot_tok += int(B * seq_len)
        for bi in range(B):
            chunk_nlls.append(round(float(nll[bi].mean()), 5))

    mn = tot_nll / max(1, tot_tok)
    return {
        "tokens": int(tot_tok),
        "n_chunks": int(n_seqs),
        "nll": round(mn, 5),
        "ppl": round(math.exp(min(mn, 20.0)), 3),
        "chunk_nlls": chunk_nlls,
    }
