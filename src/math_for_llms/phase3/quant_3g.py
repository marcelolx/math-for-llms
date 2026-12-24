"""Phase 3 — Gate 3G Clean-Room Compression Primitives (ZERO AGPL code).

Implements cleanly from first principles (papers only):
  1. Exact integer-code group-wise symmetric scalar quantization (`b in {2, 3, 4, 8}`,
     `group_size=128`, true `int8` codes in `[-2^(b-1), 2^(b-1)-1]` + true `float16` scales)
     with exact bit-packed byte accounting and zero floating-point cheats.
  2. Candidate-wise Dynamic KL Distillation (`Right On Q`, arXiv:2610.29378):
     union of top-K (K=64) teacher + student indices + 1 residual tail bucket, using the
     strictly non-negative, zero-gradient-at-optimum Bregman forward/reverse KL blend
     weighted by `alpha_i = sg(p_T / (p_T + p_S + eps))`.
  3. Zero-Byte Row-Scale-Only Dynamic-KL wrappers (`Right On Q`, arXiv:2610.29378):
     freezes discrete `int8` codes and optimizes ONLY FP16-STE group-128 scales `s_g`
     (exact 0 extra inference bytes, 100% ONNX `MatMulNBits` compatible).
  4. `CoreQ` Dual-Activation Mismatch-Corrected Closed-Form Calibration (arXiv:2602.05902):
     solves the exact global cross-group `G x G` linear system
       `(Q_r H_qq Q_r^T + damp*I) s_r* = Q_r H_qf w_r`
     per output row `r` (and provides the matched FP-only control `H_qq = H_qf = H_ff`).
  5. `GSQ` (Gumbel-Softmax Scalar Quantization, arXiv:2604.18556):
     jointly learns discrete scalar code assignments over exact integer grids via
     Straight-Through Gumbel-Softmax (temperature annealing `tau: 1.0 -> 0.05`) and
     FP16-STE group-128 scales `s_g`, snapping strictly to `int8` codes at eval.
  6. Exact Multiple-Choice Knapsack (`solve_mckp_exact`) AND `RCO` Riemannian Constrained
     Optimization (`solve_rco_simplex`, arXiv:2605.00649) with exact closed-form tangent
     projection, binary-search simplex retraction, and momentum transport enforcing
     exact MiB budgets at every iterate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact Integer Grids, Quantizers, Verification & Packed Byte Accounting
# ---------------------------------------------------------------------------

def int_grid_bounds(bits: int, style: str = "sym") -> tuple[int, int]:
    """Return exact integer code bounds `(qmin, qmax)` strictly inside `[-2^(b-1), 2^(b-1)-1]`."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")
    if style == "ort":
        # Exact ONNX Runtime MatMulNBits signed two's complement range [-2^(b-1), 2^(b-1)-1]
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if style == "sym":
        # Micro-LM parity: b=4 matches eval_suite.py [-7, 7] bit-exact;
        # b=8 uses [-127, 127]; b=3 uses full signed [-4, 3]; b=2 uses full signed [-2, 1].
        if bits == 4:
            return -7, 7
        if bits == 8:
            return -127, 127
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if style == "ternary":
        if bits != 2:
            raise ValueError("ternary style is only valid for bits=2")
        return -1, 1
    raise ValueError(f"Unknown grid style: {style}")


def int_grid_values(bits: int, style: str = "sym", device: torch.device | None = None) -> torch.Tensor:
    qmin, qmax = int_grid_bounds(bits, style)
    return torch.arange(qmin, qmax + 1, dtype=torch.float32, device=device)


def pad_to_group(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, int]:
    in_f = w.shape[-1]
    pad = (-in_f) % group_size
    if pad > 0:
        return F.pad(w, (0, pad)), pad
    return w, 0


@torch.no_grad()
def quantize_int_sym_group(
    w: torch.Tensor,
    bits: int,
    group_size: int = 128,
    style: str = "sym",
    fp16_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D weight `(O, I)` to exact `int8` codes + `float16` (or `float32`) group scales.

    Returns:
        q_int : (O, G, group_size) torch.int8 strictly in `[qmin, qmax] subset [-2^(b-1), 2^(b-1)-1]`
        scale : (O, G, 1) torch.float16 if `fp16_scale` else torch.float32
        deq   : (O, I) dequantized weight matching `w.dtype`
    """
    assert w.ndim == 2, f"Expected 2D weight, got {tuple(w.shape)}"
    out_f, in_f = w.shape
    wp, pad = pad_to_group(w.float(), group_size)
    n_groups = wp.shape[1] // group_size
    wg = wp.view(out_f, n_groups, group_size)
    qmin, qmax = int_grid_bounds(bits, style)

    if style == "ort":
        # Exact ORT MatMulNBits(is_symmetric=True) signed-absmax scaling: scale = smax / qmin
        idx = wg.abs().argmax(dim=-1, keepdim=True)
        smax = torch.gather(wg, -1, idx)
        scale = smax / float(qmin)
        scale = torch.where(scale.abs() < 1e-8, torch.full_like(scale, 1e-8), scale)
        if fp16_scale:
            scale_s = scale.to(torch.float16)
            # Guard FP16 underflow to 0 on tiny weights while preserving sign
            zero_mask = scale_s == 0
            if zero_mask.any():
                tiny = torch.where(scale >= 0, torch.full_like(scale, 1e-7), torch.full_like(scale, -1e-7))
                scale_s = torch.where(zero_mask, tiny.to(torch.float16), scale_s)
            scale_f = scale_s.float()
        else:
            scale_s = scale
            scale_f = scale
        q_float = torch.clamp(torch.round(wg / scale_f), float(qmin), float(qmax))
    elif style == "sym" and bits in (4, 8):
        # Exact eval_suite.py parity: scale = amax / qmax, FP16 rounded & clamped >= 1e-7
        amax = wg.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 1e-12, amax / float(qmax), torch.ones_like(amax))
        if fp16_scale:
            scale_s = torch.clamp(scale.to(torch.float16).float(), min=1e-7).to(torch.float16)
            scale_f = torch.clamp(scale_s.float(), min=1e-7)
        else:
            scale_s = torch.clamp(scale, min=1e-7)
            scale_f = scale_s
        q_float = torch.clamp(torch.round(wg / scale_f), float(qmin), float(qmax))
    elif style == "ternary":
        # Optimal symmetric ternary threshold: scale = 1.5 * mean(|w|) clipped to positive FP16
        abs_mean = wg.abs().mean(dim=-1, keepdim=True)
        scale = torch.where(abs_mean > 1e-12, 1.5 * abs_mean, torch.ones_like(abs_mean))
        if fp16_scale:
            scale_s = torch.clamp(scale.to(torch.float16).float(), min=1e-7).to(torch.float16)
            scale_f = torch.clamp(scale_s.float(), min=1e-7)
        else:
            scale_s = torch.clamp(scale, min=1e-7)
            scale_f = scale_s
        q_float = torch.clamp(torch.round(wg / scale_f), -1.0, 1.0)
    else:
        # Signed 2-bit [-2, 1] or 3-bit [-4, 3]: signed-absmax scaling uses all 2^b states cleanly!
        idx = wg.abs().argmax(dim=-1, keepdim=True)
        smax = torch.gather(wg, -1, idx)
        scale = smax / float(qmin)
        # For low-bit RTN, clip-search over {0.75, 0.85, 1.0} minimizes MSE? No, keep pure RTN uncalibrated!
        scale = torch.where(scale.abs() < 1e-7, torch.full_like(scale, 1e-7), scale)
        if fp16_scale:
            scale_s = scale.to(torch.float16)
            zero_mask = scale_s == 0
            if zero_mask.any():
                tiny = torch.where(scale >= 0, torch.full_like(scale, 1e-7), torch.full_like(scale, -1e-7))
                scale_s = torch.where(zero_mask, tiny.to(torch.float16), scale_s)
            scale_f = scale_s.float()
        else:
            scale_s = scale
            scale_f = scale
        q_float = torch.clamp(torch.round(wg / scale_f), float(qmin), float(qmax))

    q_int = q_float.to(torch.int8)
    deq = (q_int.float() * scale_f).reshape(out_f, wp.shape[1])
    if pad > 0:
        deq = deq[:, :in_f]
    return q_int, scale_s, deq.to(w.dtype)


def verify_integer_code_exactness(
    q_int: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    style: str = "sym",
    require_fp16_scale: bool = True,
) -> dict[str, Any]:
    """Programmatically assert true integer codes inside `[-2^(b-1), 2^(b-1)-1]` and FP16 scales."""
    assert q_int.dtype == torch.int8, f"Codes must be int8, got {q_int.dtype}"
    if require_fp16_scale:
        assert scale.dtype == torch.float16, f"Scales must be float16, got {scale.dtype}"
    lo_hard, hi_hard = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    qmin, qmax = int_grid_bounds(bits, style)
    actual_min = int(q_int.min().item())
    actual_max = int(q_int.max().item())
    assert actual_min >= lo_hard and actual_max <= hi_hard, (
        f"Integer code out of {bits}-bit range [{lo_hard}, {hi_hard}]: [{actual_min}, {actual_max}]"
    )
    assert actual_min >= qmin and actual_max <= qmax, (
        f"Integer code out of {style} {bits}-bit bounds [{qmin}, {qmax}]: [{actual_min}, {actual_max}]"
    )
    assert torch.isfinite(scale.float()).all(), "Non-finite scale detected!"
    return {
        "bits": bits,
        "qmin": actual_min,
        "qmax": actual_max,
        "n_codes": int(q_int.numel()),
        "n_scales": int(scale.numel()),
        "scale_dtype": str(scale.dtype),
    }


def tensor_packed_bytes(
    shape: tuple[int, ...],
    bits: int,
    group_size: int = 128,
    scale_bytes_per_group: int = 2,
) -> dict[str, int]:
    """Exact packed storage bytes for a 2D weight matrix quantized to `bits` with group-128 scales."""
    assert len(shape) == 2
    out_f, in_f = int(shape[0]), int(shape[1])
    n_weights = out_f * in_f
    n_groups = out_f * math.ceil(in_f / group_size)
    code_bytes = math.ceil(n_weights * bits / 8)
    scale_bytes = n_groups * scale_bytes_per_group
    return {
        "n_weights": n_weights,
        "n_groups": n_groups,
        "code_bytes": code_bytes,
        "scale_bytes": scale_bytes,
        "total_bytes": code_bytes + scale_bytes,
    }


def compute_model_packed_bytes(
    quant_specs: dict[str, tuple[tuple[int, int], int]],
    unquant_params: int,
    group_size: int = 128,
    scale_bytes_per_group: int = 2,
    unquant_bytes_per_param: int = 2,
) -> dict[str, float | int]:
    """Exact bit-packed byte & bpw accounting across quantized matrices + unquantized params."""
    tot_w = 0
    tot_code_b = 0
    tot_scale_b = 0
    weighted_bits = 0.0
    for _, (shape, bits) in quant_specs.items():
        tb = tensor_packed_bytes(shape, bits, group_size=group_size, scale_bytes_per_group=scale_bytes_per_group)
        tot_w += tb["n_weights"]
        tot_code_b += tb["code_bytes"]
        tot_scale_b += tb["scale_bytes"]
        weighted_bits += tb["n_weights"] * float(bits)
    unquant_b = int(unquant_params) * int(unquant_bytes_per_param)
    quant_b = tot_code_b + tot_scale_b
    total_b = quant_b + unquant_b
    all_params = tot_w + int(unquant_params)
    return {
        "quant_params": tot_w,
        "unquant_params": int(unquant_params),
        "total_params": all_params,
        "code_bytes": tot_code_b,
        "scale_bytes": tot_scale_b,
        "quant_bytes": quant_b,
        "unquant_bytes": unquant_b,
        "total_bytes": total_b,
        "quant_mib": round(quant_b / (1024.0 * 1024.0), 4),
        "total_mib": round(total_b / (1024.0 * 1024.0), 4),
        "avg_code_bpw": round(weighted_bits / max(1, tot_w), 4),
        "effective_quant_bpw": round(8.0 * quant_b / max(1, tot_w), 4),
        "effective_total_bpw": round(8.0 * total_b / max(1, all_params), 4),
    }


# ---------------------------------------------------------------------------
# 2. Candidate-Wise Dynamic KL Loss (Right On Q, arXiv:2610.29378)
# ---------------------------------------------------------------------------

def candidate_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    top_k: int = 64,
    mode: str = "dynamic",
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Candidate-wise Forward / Reverse / Dynamic KL on top-K teacher U top-K student + tail bucket.

    Uses the exact Bregman pointwise KL terms:
        d_fwd(p_T, p_S) = p_T * (log p_T - log p_S) - p_T + p_S >= 0
        d_rev(p_T, p_S) = p_S * (log p_S - log p_T) - p_S + p_T >= 0
    so that for ANY candidate-wise weight alpha_i in [0, 1]:
        - Every term is strictly >= 0 (0 iff p_S == p_T)
        - Gradient wrt student logits is identically 0 at p_S == p_T (unbiased optimum!)
        - `mode="forward"` (alpha=1) equals exact KL(p_T || p_S) on the candidate+tail distribution
        - `mode="reverse"` (alpha=0) equals exact KL(p_S || p_T)
        - `mode="dynamic"` uses `alpha_i = sg(p_T / (p_T + p_S + eps))` (`Right On Q` 2610.29378)

    Args:
        student_logits: (..., V) float tensor
        teacher_logits: (..., V) float tensor (detached internally)
        top_k: number of top candidates from teacher and student each (union <= 2*top_k)
        mode: "dynamic" | "forward" | "reverse"
        mask: optional boolean/float mask of shape (...) selecting valid positions
    """
    V = student_logits.shape[-1]
    zs = student_logits.reshape(-1, V).float()
    zt = teacher_logits.detach().reshape(-1, V).float()
    if mask is not None:
        m = mask.reshape(-1).bool()
        if not m.any():
            return zs.sum() * 0.0
        zs = zs[m]
        zt = zt[m]

    log_ps = F.log_softmax(zs, dim=-1)
    log_pt = F.log_softmax(zt, dim=-1)
    ps = torch.exp(log_ps)
    pt = torch.exp(log_pt)

    k = min(int(top_k), V)
    if 2 * k >= V:
        # Full vocab directly (faster and exact when V <= 2*top_k, e.g. tiny vocabs)
        p_t_u, log_pt_u = pt, log_pt
        p_s_u, log_ps_u = ps, log_ps
        valid = torch.ones_like(p_t_u)
    else:
        with torch.no_grad():
            idx_t = torch.topk(pt, k=k, dim=-1, sorted=False).indices  # (N, k)
            idx_s = torch.topk(ps, k=k, dim=-1, sorted=False).indices  # (N, k)
            # Deduplicate idx_s against idx_t cleanly in vectorized GPU ops (zero Python loops!)
            dup = (idx_s.unsqueeze(-1) == idx_t.unsqueeze(-2)).any(dim=-1)  # (N, k)
            idx_u = torch.cat([idx_t, idx_s], dim=-1)  # (N, 2k)
            valid = torch.cat([torch.ones_like(dup, dtype=torch.bool), ~dup], dim=-1)  # (N, 2k)
            valid_f = valid.float()

        p_t_c = torch.gather(pt, -1, idx_u) * valid_f
        p_s_c = torch.gather(ps, -1, idx_u) * valid_f
        log_pt_c = torch.gather(log_pt, -1, idx_u)
        log_ps_c = torch.gather(log_ps, -1, idx_u)

        # Residual tail bucket: exact 1 - sum(union)
        pt_tail = torch.clamp(1.0 - p_t_c.sum(dim=-1, keepdim=True), min=eps)
        ps_tail = torch.clamp(1.0 - p_s_c.sum(dim=-1, keepdim=True), min=eps)
        p_t_u = torch.cat([p_t_c, pt_tail], dim=-1)
        p_s_u = torch.cat([p_s_c, ps_tail], dim=-1)
        log_pt_u = torch.cat([log_pt_c, torch.log(pt_tail)], dim=-1)
        log_ps_u = torch.cat([log_ps_c, torch.log(ps_tail)], dim=-1)
        valid = torch.cat([valid_f, torch.ones((zs.shape[0], 1), device=zs.device, dtype=torch.float32)], dim=-1)

    # Strictly non-negative Bregman pointwise forward & reverse KL
    d_fwd = p_t_u * (log_pt_u - log_ps_u) - p_t_u + p_s_u
    d_rev = p_s_u * (log_ps_u - log_pt_u) - p_s_u + p_t_u
    d_fwd = torch.clamp(d_fwd, min=0.0) * valid
    d_rev = torch.clamp(d_rev, min=0.0) * valid

    if mode == "forward":
        per_pos = d_fwd.sum(dim=-1)
    elif mode == "reverse":
        per_pos = d_rev.sum(dim=-1)
    elif mode == "dynamic":
        with torch.no_grad():
            alpha = p_t_u / (p_t_u + p_s_u + eps)
        per_pos = (alpha * d_fwd + (1.0 - alpha) * d_rev).sum(dim=-1)
    else:
        raise ValueError(f"Unknown KL mode: {mode}")

    return per_pos.mean()


# ---------------------------------------------------------------------------
# 3. CoreQ Dual-Activation Mismatch-Corrected Closed-Form Calibration (2602.05902)
# ---------------------------------------------------------------------------

@torch.no_grad()
def coreq_calibrate_scales_closed_form(
    w: torch.Tensor,
    q_int: torch.Tensor,
    h_qq: torch.Tensor,
    h_qf: torch.Tensor,
    group_size: int = 128,
    damp_ratio: float = 1e-2,
    fp16_scale: bool = True,
    max_scale_ratio: float = 2.5,
    init_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve exact cross-group `G x G` mismatch-corrected scale system per output row `r`:

        min_{s_r}  || (Q_r^T s_r) X_q - w_r X_fp ||_2^2
        => (Q_r H_qq Q_r^T + damp*I) s_r* = Q_r H_qf w_r

    where `Q_r in R^{G x I}` places `q_{r,g}` on block `g` (`G = ceil(I / group_size)`).
    When `h_qq == h_qf == H_ff`, this reduces to exact FP-activation MSE scale calibration!
    """
    assert w.ndim == 2
    out_f, in_f = w.shape
    device = w.device
    wp, pad = pad_to_group(w.float(), group_size)
    in_pad = wp.shape[1]
    n_groups = in_pad // group_size
    qf = q_int.float().to(device)  # (O, G, g)

    # Pad H_qq and H_qf if in_f was padded to group_size
    if pad > 0:
        Hqq = torch.zeros((in_pad, in_pad), dtype=torch.float32, device=device)
        Hqf = torch.zeros((in_pad, in_pad), dtype=torch.float32, device=device)
        Hqq[:in_f, :in_f] = h_qq.float().to(device)
        Hqf[:in_f, :in_f] = h_qf.float().to(device)
    else:
        Hqq = h_qq.float().to(device)
        Hqf = h_qf.float().to(device)

    # Symmetrize & damp H_qq for numerical stability
    Hqq = 0.5 * (Hqq + Hqq.T)
    diag_mean = float(torch.diagonal(Hqq).mean().item())
    damp = max(1e-6, damp_ratio * max(diag_mean, 1e-6))
    Hqq = Hqq + damp * torch.eye(in_pad, device=device, dtype=torch.float32)

    # Reshape Hqq to (G, g, G, g) and compute A[r, g1, g2] = q[r, g1]^T Hqq[g1, g2] q[r, g2]
    # Vectorized in chunks over O to stay tiny in VRAM!
    Hqq_4d = Hqq.view(n_groups, group_size, n_groups, group_size)
    # RHS: b[r, g] = q[r, g]^T (Hqf @ w_r)_g
    rhs_full = (wp @ Hqf.T).view(out_f, n_groups, group_size)  # (O, G, g)
    rhs = (qf * rhs_full).sum(dim=-1)  # (O, G)

    s_star = torch.empty((out_f, n_groups), dtype=torch.float32, device=device)
    eye_g = torch.eye(n_groups, device=device, dtype=torch.float32).unsqueeze(0)
    chunk = 512
    for start in range(0, out_f, chunk):
        end = min(out_f, start + chunk)
        qc = qf[start:end]  # (C, G, g)
        # First contract: M[c, g1, g2, j] = sum_i qc[c, g1, i] * Hqq_4d[g1, i, g2, j]
        M = torch.einsum("cgi,gidj->cgdj", qc, Hqq_4d)
        # Second contract: A[c, g1, g2] = sum_j M[c, g1, g2, j] * qc[c, g2, j]
        A = torch.einsum("cgdj,cdj->cgd", M, qc)
        # Mild Tikhonov regularization for zero-code groups
        a_diag = torch.diagonal(A, dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).unsqueeze(-1)
        A_reg = A + torch.clamp(a_diag * 1e-4, min=1e-7) * eye_g
        sol = torch.linalg.solve(A_reg, rhs[start:end].unsqueeze(-1)).squeeze(-1)
        s_star[start:end] = sol

    # Clamp wild ratios relative to init_scale if provided (prevents rare rank-deficient blowup)
    s_out = s_star.unsqueeze(-1)  # (O, G, 1)
    if init_scale is not None:
        s0 = init_scale.float().to(device)
        lo = torch.minimum(s0 * (1.0 / max_scale_ratio), s0 * max_scale_ratio)
        hi = torch.maximum(s0 * (1.0 / max_scale_ratio), s0 * max_scale_ratio)
        # Allow sign flip only if init_scale was near-zero; otherwise keep same sign band
        s_out = torch.where(s0.abs() > 1e-6, torch.clamp(s_out, min=lo, max=hi), s_out)

    if fp16_scale:
        scale_s = s_out.to(torch.float16)
        scale_f = scale_s.float()
    else:
        scale_s = s_out
        scale_f = s_out

    deq = (qf * scale_f).reshape(out_f, in_pad)
    if pad > 0:
        deq = deq[:, :in_f]
    return scale_s, deq.to(w.dtype)


# ---------------------------------------------------------------------------
# 4. Zero-Byte Row-Scale-Only Wrapper (Right On Q, arXiv:2610.29378)
# ---------------------------------------------------------------------------

class RowScaleQuantParam(nn.Module):
    """Holds FROZEN exact `int8` codes and trainable FP16-STE per-group scales `s_g` (0 extra bytes!)."""

    def __init__(
        self,
        w_init: torch.Tensor,
        bits: int,
        group_size: int = 128,
        style: str = "sym",
        q_int_override: torch.Tensor | None = None,
        scale_override: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        assert w_init.ndim == 2
        self.out_features, self.in_features = int(w_init.shape[0]), int(w_init.shape[1])
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.style = style
        self.pad = (-self.in_features) % self.group_size

        if q_int_override is not None and scale_override is not None:
            q_int = q_int_override.detach().clone().to(torch.int8)
            s_init = scale_override.detach().clone().to(torch.float16)
        else:
            q_int, s_init, _ = quantize_int_sym_group(w_init.detach(), bits=bits, group_size=group_size, style=style, fp16_scale=True)

        verify_integer_code_exactness(q_int, s_init, bits=bits, style=style, require_fp16_scale=True)
        self.register_buffer("q_int", q_int)  # Strictly frozen int8!
        self.scale = nn.Parameter(s_init.float().clone())

    def dequant_weight(self) -> torch.Tensor:
        # STE through exact FP16 rounding so training targets deployed FP16 scales directly!
        s_fp16 = self.scale.to(torch.float16).float()
        s_eff = self.scale + (s_fp16 - self.scale).detach()
        w = (self.q_int.float() * s_eff).reshape(self.out_features, -1)
        if self.pad > 0:
            w = w[:, : self.in_features]
        return w

    @torch.no_grad()
    def export_exact(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_fp16 = self.scale.detach().to(torch.float16)
        verify_integer_code_exactness(self.q_int, s_fp16, bits=self.bits, style=self.style, require_fp16_scale=True)
        w = (self.q_int.float() * s_fp16.float()).reshape(self.out_features, -1)
        if self.pad > 0:
            w = w[:, : self.in_features]
        return self.q_int.clone(), s_fp16.clone(), w.clone()


# ---------------------------------------------------------------------------
# 5. GSQ: Gumbel-Softmax Scalar Quantization (arXiv:2604.18556)
# ---------------------------------------------------------------------------

class GSQQuantParam(nn.Module):
    """Clean-room Gumbel-Softmax Scalar Quantization (`GSQ`, arXiv:2604.18556).

    Jointly learns:
      - Discrete scalar code logits over exact integer grid `G_b subset [-2^(b-1), 2^(b-1)-1]`
      - Per-group FP16-STE scales `s_g` (`group_size=128`)

    For `b in {2, 3}`, optimizes over the FULL `2^b`-point integer grid (`M=4` or `M=8`).
    For `b in {4, 8}`, optimizes over a local 4-candidate integer window around the RTN code
    (strictly clamped to `[qmin, qmax]`) to stay strictly <3.2 GB VRAM on GTX 1650!
    """

    def __init__(
        self,
        w_init: torch.Tensor,
        bits: int,
        group_size: int = 128,
        style: str = "sym",
        init_scale_override: torch.Tensor | None = None,
        init_sharpness: float = 4.0,
    ) -> None:
        super().__init__()
        assert w_init.ndim == 2
        self.out_features, self.in_features = int(w_init.shape[0]), int(w_init.shape[1])
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.style = style
        self.pad = (-self.in_features) % self.group_size
        qmin, qmax = int_grid_bounds(bits, style)
        self.qmin, self.qmax = qmin, qmax

        q_rtn, s_rtn, _ = quantize_int_sym_group(w_init.detach(), bits=bits, group_size=group_size, style=style, fp16_scale=True)
        s_init = init_scale_override.detach().to(torch.float16) if init_scale_override is not None else s_rtn
        self.scale = nn.Parameter(s_init.float().clone())

        wp, _ = pad_to_group(w_init.detach().float(), group_size)
        n_groups = wp.shape[1] // group_size
        wg = wp.view(self.out_features, n_groups, group_size)
        s_safe = torch.where(s_init.float().abs() < 1e-7, torch.full_like(s_init.float(), 1e-7), s_init.float())
        w_norm = torch.clamp(wg / s_safe, float(qmin) - 0.5, float(qmax) + 0.5)

        if bits in (2, 3):
            # Full exact integer grid!
            grid = int_grid_values(bits, style, device=w_init.device)  # (M,)
            self.register_buffer("full_grid", grid)
            self.register_buffer("cand_base", torch.empty(0, dtype=torch.int8))
            self.use_full_grid = True
            # Initialize logits proportional to negative squared distance to each grid integer
            dists = (w_norm.unsqueeze(-1) - grid.view(1, 1, 1, -1)).pow(2)
            logits_init = -init_sharpness * dists
        else:
            # Local 4-integer window [base, base+1, base+2, base+3] strictly inside [qmin, qmax]
            base = torch.clamp(q_rtn.to(torch.int32) - 1, min=qmin, max=qmax - 3).to(torch.int8)
            self.register_buffer("full_grid", torch.arange(4, dtype=torch.float32, device=w_init.device))
            self.register_buffer("cand_base", base)
            self.use_full_grid = False
            cands = base.float().unsqueeze(-1) + self.full_grid.view(1, 1, 1, 4)
            dists = (w_norm.unsqueeze(-1) - cands).pow(2)
            logits_init = -init_sharpness * dists

        self.logits = nn.Parameter(logits_init)

    def dequant_weight(self, tau: float = 0.5, hard_eval: bool = False, use_gumbel: bool = True) -> torch.Tensor:
        if hard_eval:
            idx = self.logits.argmax(dim=-1)
            if self.use_full_grid:
                q_vals = self.full_grid[idx]
            else:
                q_vals = self.cand_base.float() + idx.float()
        else:
            if use_gumbel:
                # Straight-through Gumbel-Softmax
                probs = F.gumbel_softmax(self.logits, tau=max(1e-3, float(tau)), hard=True, dim=-1)
            else:
                # Deterministic straight-through tempered softmax (final cool-down steps)
                soft = F.softmax(self.logits / max(1e-3, float(tau)), dim=-1)
                idx = soft.argmax(dim=-1, keepdim=True)
                hard = torch.zeros_like(soft).scatter_(-1, idx, 1.0)
                probs = hard - soft.detach() + soft
            if self.use_full_grid:
                q_vals = torch.einsum("ogim,m->ogi", probs, self.full_grid)
            else:
                offset = torch.einsum("ogim,m->ogi", probs, self.full_grid)
                q_vals = self.cand_base.float() + offset

        s_fp16 = self.scale.to(torch.float16).float()
        s_eff = self.scale + (s_fp16 - self.scale).detach()
        w = (q_vals * s_eff).reshape(self.out_features, -1)
        if self.pad > 0:
            w = w[:, : self.in_features]
        return w

    @torch.no_grad()
    def export_exact(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self.logits.detach().argmax(dim=-1)
        if self.use_full_grid:
            q_int = torch.round(self.full_grid[idx]).to(torch.int8)
        else:
            q_int = (self.cand_base.to(torch.int32) + idx.to(torch.int32)).to(torch.int8)
        s_fp16 = self.scale.detach().to(torch.float16)
        verify_integer_code_exactness(q_int, s_fp16, bits=self.bits, style=self.style, require_fp16_scale=True)
        w = (q_int.float() * s_fp16.float()).reshape(self.out_features, -1)
        if self.pad > 0:
            w = w[:, : self.in_features]
        return q_int.clone(), s_fp16.clone(), w.clone()


# ---------------------------------------------------------------------------
# 6. Exact Multiple-Choice Knapsack (MCKP) & RCO Riemannian Solver (2605.00649)
# ---------------------------------------------------------------------------

@dataclass
class AllocationResult:
    method: str
    bits_map: dict[str, int]
    predicted_kl: float
    total_quant_bytes: int
    total_model_bytes: int
    budget_bytes: int
    within_budget: bool
    rco_trace: list[dict[str, float]] | None = None


def solve_mckp_exact(
    names: list[str],
    bit_choices: list[int],
    kl_matrix: np.ndarray,
    byte_matrix: np.ndarray,
    budget_quant_bytes: int,
    unquant_bytes: int = 0,
    bucket_bytes: int = 1024,
) -> AllocationResult:
    """Provably optimal Multiple-Choice Knapsack (DP over exact ceiling-discretized byte buckets).

    Because every item cost is rounded UP to `ceil(c / bucket_bytes)`, ANY feasible DP solution
    strictly obeys `sum_i byte_matrix[i, k_i] <= budget_quant_bytes`!
    """
    N, K = kl_matrix.shape
    assert len(names) == N and len(bit_choices) == K
    min_possible = int(byte_matrix.min(axis=1).sum())
    if min_possible > budget_quant_bytes:
        raise ValueError(f"Infeasible budget {budget_quant_bytes} < min possible {min_possible}")

    # Discretize costs by ceiling so feasibility is strictly guaranteed; check exact slack after DP
    B = int(budget_quant_bytes // bucket_bytes)
    costs = np.ceil(byte_matrix / float(bucket_bytes)).astype(np.int64)
    # If ceiling rounding made min cost slightly exceed B, halve bucket_bytes automatically
    while int(costs.min(axis=1).sum()) > B and bucket_bytes > 1:
        bucket_bytes = max(1, bucket_bytes // 2)
        B = int(budget_quant_bytes // bucket_bytes)
        costs = np.ceil(byte_matrix / float(bucket_bytes)).astype(np.int64)

    INF = 1e30
    dp = np.full(B + 1, INF, dtype=np.float64)
    dp[0] = 0.0
    backptr = np.full((N, B + 1), -1, dtype=np.int32)

    for i in range(N):
        new_dp = np.full(B + 1, INF, dtype=np.float64)
        for k in range(K):
            c = int(costs[i, k])
            v = float(kl_matrix[i, k])
            if c > B:
                continue
            cand = dp[: B + 1 - c] + v
            target = new_dp[c:]
            better = cand < target
            if np.any(better):
                idx_b = np.nonzero(better)[0] + c
                new_dp[idx_b] = cand[better]
                backptr[i, idx_b] = k
        dp = new_dp

    best_b = int(np.argmin(dp))
    assert dp[best_b] < INF * 0.5, "MCKP DP found no feasible solution"

    chosen_k = [0] * N
    cur_b = best_b
    for i in range(N - 1, -1, -1):
        k = int(backptr[i, cur_b])
        assert k >= 0
        chosen_k[i] = k
        cur_b -= int(costs[i, k])

    # Greedy exact-byte polish: if ceiling rounding left unused exact bytes, greedily upgrade any module
    # that fits strictly inside `budget_quant_bytes` and lowers KL!
    cur_bytes = int(sum(byte_matrix[i, chosen_k[i]] for i in range(N)))
    while True:
        best_gain = 0.0
        best_move = None
        for i in range(N):
            k0 = chosen_k[i]
            for k1 in range(K):
                if k1 == k0:
                    continue
                delta_b = int(byte_matrix[i, k1] - byte_matrix[i, k0])
                if cur_bytes + delta_b <= budget_quant_bytes:
                    gain = float(kl_matrix[i, k0] - kl_matrix[i, k1])
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_move = (i, k1, delta_b)
        if best_move is None:
            break
        i_m, k_m, db = best_move
        chosen_k[i_m] = k_m
        cur_bytes += db

    bits_map = {names[i]: int(bit_choices[chosen_k[i]]) for i in range(N)}
    tot_kl = float(sum(kl_matrix[i, chosen_k[i]] for i in range(N)))
    assert cur_bytes <= budget_quant_bytes
    return AllocationResult(
        method="exact_mckp",
        bits_map=bits_map,
        predicted_kl=tot_kl,
        total_quant_bytes=cur_bytes,
        total_model_bytes=cur_bytes + int(unquant_bytes),
        budget_bytes=int(budget_quant_bytes) + int(unquant_bytes),
        within_budget=True,
    )


def _retract_simplex_budget(
    log_p: np.ndarray,
    cost_norm: np.ndarray,
    budget_norm: float,
) -> np.ndarray:
    """Exact closed-form binary-search Bregman retraction onto `{P in Delta^N : <P, C> <= B}`.

    Finds the unique Lagrange multiplier `lambda >= 0` such that
        P_i(lambda) = softmax(log_p_i - lambda * cost_norm_i)
    satisfies `sum_i <P_i(lambda), cost_norm_i> <= budget_norm` (exact equality whenever
    the unconstrained softmax exceeds `budget_norm`)!
    """
    def _eval(lam: float) -> tuple[np.ndarray, float]:
        z = log_p - lam * cost_norm
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-30)
        return p, float((p * cost_norm).sum())

    p0, c0 = _eval(0.0)
    if c0 <= budget_norm:
        return p0

    lo, hi = 0.0, 1.0
    for _ in range(60):
        _, c_hi = _eval(hi)
        if c_hi <= budget_norm:
            break
        hi *= 2.0

    for _ in range(64):
        mid = 0.5 * (lo + hi)
        _, c_mid = _eval(mid)
        if c_mid > budget_norm:
            lo = mid
        else:
            hi = mid
    p_sol, _ = _eval(hi)
    return p_sol


def _project_tangent_simplex_budget(
    v: np.ndarray,
    cost_norm: np.ndarray,
    on_boundary: bool = True,
) -> np.ndarray:
    """Closed-form orthogonal projection of `v in R^{N x K}` onto the tangent space:
        T = { u : sum_k u_{i,k} = 0  for all i,  and  <u, cost_norm> = 0 }.
    """
    # Step 1: project each row onto zero-sum simplex tangent plane
    u = v - v.mean(axis=1, keepdims=True)
    if not on_boundary:
        return u
    # Step 2: project out the row-centered cost vector `c_tilde` (orthogonal to row-1s!)
    c_tilde = cost_norm - cost_norm.mean(axis=1, keepdims=True)
    denom = float((c_tilde * c_tilde).sum())
    if denom > 1e-18:
        coeff = float((u * c_tilde).sum()) / denom
        u = u - coeff * c_tilde
    return u


def solve_rco_simplex(
    names: list[str],
    bit_choices: list[int],
    kl_matrix: np.ndarray,
    byte_matrix: np.ndarray,
    budget_quant_bytes: int,
    unquant_bytes: int = 0,
    steps: int = 300,
    lr: float = 0.15,
    beta_mom: float = 0.85,
    entropy_start: float = 0.15,
    entropy_end: float = 1e-4,
) -> AllocationResult:
    """Clean-room `RCO` (Riemannian Constrained Optimization, arXiv:2605.00649).

    Optimizes continuous assignment probabilities `P in Delta^{N x K}` strictly on the
    budget-constrained product simplex using:
      1. Closed-form tangent projection onto `{u : u 1 = 0, <u, C> = 0}`
      2. Momentum transport onto the new tangent space at every step
      3. Exact binary-search Bregman retraction guaranteeing `<P_t, C> <= B` at EVERY iterate!
      4. Annealing entropy regularization `gamma: entropy_start -> entropy_end` + exact budget-safe
         discrete rounding at termination.
    """
    N, K = kl_matrix.shape
    c_scale = max(1.0, float(byte_matrix.max()))
    l_scale = max(1e-9, float(kl_matrix.max() - kl_matrix.min()))
    C = byte_matrix.astype(np.float64) / c_scale
    L = (kl_matrix.astype(np.float64) - kl_matrix.min()) / l_scale
    B_norm = float(budget_quant_bytes) / c_scale

    # Feasibility check
    min_possible = int(byte_matrix.min(axis=1).sum())
    if min_possible > budget_quant_bytes:
        raise ValueError(f"Infeasible budget {budget_quant_bytes} < min possible {min_possible}")

    # Initialize on the exact budget-feasible manifold
    P = _retract_simplex_budget(np.zeros((N, K), dtype=np.float64), C, B_norm)
    mom = np.zeros_like(P)
    trace: list[dict[str, float]] = []

    for t in range(steps):
        frac = t / max(1, steps - 1)
        gamma = entropy_start * ((entropy_end / max(1e-9, entropy_start)) ** frac)
        # Gradient of f(P) = <P, L> + gamma * sum P log P
        grad = L + gamma * (np.log(np.maximum(P, 1e-12)) + 1.0)
        on_bd = float((P * C).sum()) >= B_norm - 1e-7
        g_tan = _project_tangent_simplex_budget(grad, C, on_boundary=on_bd)
        # Transport momentum to current tangent space
        mom = beta_mom * _project_tangent_simplex_budget(mom, C, on_boundary=on_bd) + (1.0 - beta_mom) * g_tan
        # Mirror / exponential step + exact binary-search retraction onto budget manifold
        log_p_next = np.log(np.maximum(P, 1e-12)) - lr * mom
        P = _retract_simplex_budget(log_p_next, C, B_norm)
        if t in (0, steps // 4, steps // 2, (3 * steps) // 4, steps - 1):
            trace.append({
                "step": float(t),
                "expected_kl": float((P * kl_matrix).sum()),
                "expected_bytes": float((P * byte_matrix).sum()),
                "budget_quant_bytes": float(budget_quant_bytes),
                "mean_max_prob": float(P.max(axis=1).mean()),
            })

    # Discrete rounding with strict exact-byte feasibility enforcement
    chosen_k = list(np.argmax(P, axis=1).astype(int))
    cur_bytes = int(sum(byte_matrix[i, chosen_k[i]] for i in range(N)))
    # If discrete argmax slightly exceeds budget due to rounding, step down minimum KL-per-byte modules
    while cur_bytes > budget_quant_bytes:
        best_ratio = float("inf")
        best_move = None
        for i in range(N):
            k0 = chosen_k[i]
            for k1 in range(K):
                db = int(byte_matrix[i, k0] - byte_matrix[i, k1])
                if db > 0:
                    dkl = max(0.0, float(kl_matrix[i, k1] - kl_matrix[i, k0]))
                    ratio = dkl / float(db)
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_move = (i, k1, -db)
        assert best_move is not None, "Could not repair RCO discrete budget!"
        i_m, k_m, delta_b = best_move
        chosen_k[i_m] = k_m
        cur_bytes += delta_b

    # Greedily spend any leftover slack on highest KL reduction per byte
    while True:
        best_gain = 0.0
        best_move = None
        for i in range(N):
            k0 = chosen_k[i]
            for k1 in range(K):
                if k1 == k0:
                    continue
                delta_b = int(byte_matrix[i, k1] - byte_matrix[i, k0])
                if cur_bytes + delta_b <= budget_quant_bytes:
                    gain = float(kl_matrix[i, k0] - kl_matrix[i, k1])
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_move = (i, k1, delta_b)
        if best_move is None:
            break
        i_m, k_m, db = best_move
        chosen_k[i_m] = k_m
        cur_bytes += db

    bits_map = {names[i]: int(bit_choices[chosen_k[i]]) for i in range(N)}
    tot_kl = float(sum(kl_matrix[i, chosen_k[i]] for i in range(N)))
    assert cur_bytes <= budget_quant_bytes
    return AllocationResult(
        method="rco_riemannian",
        bits_map=bits_map,
        predicted_kl=tot_kl,
        total_quant_bytes=cur_bytes,
        total_model_bytes=cur_bytes + int(unquant_bytes),
        budget_bytes=int(budget_quant_bytes) + int(unquant_bytes),
        within_budget=True,
        rco_trace=trace,
    )
