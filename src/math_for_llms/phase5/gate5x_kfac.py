"""Phase 5.5 — Gate 5X Track 5X.1: 100% Clean-Room Label-Free K-FAC Curvature Spectrum Engine.

Mathematical Reference (first-principles Kronecker-Factored Approximate Curvature):
  - Martens & Grosse (2015), "Optimizing Neural Networks with Kronecker-factored Approximate Curvature"
  - Goodfire (2025), "K-FAC Curvature Spectrum" (arXiv:2510.24256)

Clean-Room Statement:
  Implemented 100% from scratch using only standard PyTorch (`torch`, `torch.nn`, `torch.linalg`)
  from first-principles equations `A_l = E[a_l a_l^T]`, `G_l = E[g_l g_l^T]`, Monte Carlo
  label-free Fisher sampling `y_tilde ~ softmax(logits)`, and exact Kronecker eigendecomposition
  `A_l = U_A diag(lam_A) U_A^T`, `G_l = U_G diag(lam_G) U_G^T`. Zero external K-FAC code copied
  or imported.

Core Identities:
  For each core transformer linear layer `l` with weight `W_l in R^{d_out x d_in}` computing
  `s_l = W_l a_l (+ b_l)`:
    1. True Fisher (label-free): sample `y_tilde ~ p_theta(. | x)` from the model's OWN output
       distribution (ZERO ground-truth labels!) and backpropagate `sum_n -log p_theta(y_tilde_n)`.
       Then `g_{l,n} = d(-log p_theta(y_tilde_n)) / ds_{l,n}` is the exact per-token score gradient.
    2. Empirical Kronecker factors accumulated in FP64:
         A_l = (1 / N) sum_n a_{l,n} a_{l,n}^T   (symmetric PSD, d_in x d_in)
         G_l = (1 / N) sum_n g_{l,n} g_{l,n}^T   (symmetric PSD, d_out x d_out)
    3. Kronecker eigenbasis coordinates:
         W_tilde_l = U_G^T W_l U_A
       Exact orthogonal invariance: `||W_tilde_l||_F == ||W_l||_F` (< 1e-5 in FP32, < 1e-12 in FP64).
    4. Curvature eigenvalue of eigen-coordinate (i, j):
         kappa_{l,i,j} = max(lam_G[i], 0) * max(lam_A[j], 0)
    5. Top-p% high-curvature projection (ablating bottom (1 - p) low-curvature directions):
         M_{l,i,j} = 1[kappa_{l,i,j} >= quantile_{1-p}(kappa_l)]
         W_l^(p)   = U_G (M_l * W_tilde_l) U_A^T
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.phase3.models_3a import Phase3QuantLinear

# Exact set of core transformer linear layer suffixes audited by K-FAC
CORE_LINEAR_SUFFIXES = (
    ".attn.q_proj",
    ".attn.k_proj",
    ".attn.v_proj",
    ".attn.o_proj",
    ".attn.g_proj",
    ".mlp.w_gate",
    ".mlp.w_up",
    ".mlp.w_down",
)


def iter_core_linear_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Return ordered list of all core transformer linear layers (`q/k/v/o/g_proj`, `w_gate/up/down`).

    Excludes `tok_emb`, `RMSNorm`, and external conditional memory (`engram_modules`).
    """
    layers: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, (Phase3QuantLinear, nn.Linear)) and any(
            name.endswith(sfx) for sfx in CORE_LINEAR_SUFFIXES
        ):
            layers.append((name, mod))
    return layers


@dataclass
class KFACLayerSpectrum:
    """Exact FP64 Kronecker eigenbasis for one core linear layer."""

    name: str
    out_features: int
    in_features: int
    lam_a: torch.Tensor        # (d_in,) float64 >= 0 ascending
    u_a: torch.Tensor          # (d_in, d_in) float64 orthonormal columns
    lam_g: torch.Tensor        # (d_out,) float64 >= 0 ascending
    u_g: torch.Tensor          # (d_out, d_out) float64 orthonormal columns
    n_tokens: int

    def curvature_grid(self) -> torch.Tensor:
        """Outer product curvature eigenvalues `kappa[i, j] = lam_g[i] * lam_a[j]` of shape (d_out, d_in)."""
        return torch.outer(self.lam_g.clamp(min=0.0), self.lam_a.clamp(min=0.0))

    def project_weight(
        self,
        weight: torch.Tensor,
        prune_bottom_frac: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Project `weight` onto top `(1 - prune_bottom_frac)` high-curvature K-FAC eigenspace.

        Returns `(projected_weight_same_dtype_device, diagnostics)`.
        """
        assert 0.0 <= prune_bottom_frac < 1.0, f"Invalid prune_bottom_frac={prune_bottom_frac}"
        w64 = weight.detach().cpu().to(dtype=torch.float64)
        w_tilde = self.u_g.T @ w64 @ self.u_a

        orig_norm = float(torch.linalg.norm(w64, ord="fro").item())
        rot_norm = float(torch.linalg.norm(w_tilde, ord="fro").item())
        rel_frob_err = abs(rot_norm - orig_norm) / max(orig_norm, 1e-12)

        if prune_bottom_frac <= 0.0:
            w_proj = self.u_g @ w_tilde @ self.u_a.T
            kept_frac = 1.0
            kept_energy = 1.0
            kept_curv_mass = 1.0
        else:
            kappa = self.curvature_grid().reshape(-1)
            n_total = kappa.numel()
            n_prune = int(round(n_total * prune_bottom_frac))
            n_prune = max(0, min(n_total - 1, n_prune))
            if n_prune == 0:
                mask = torch.ones_like(w_tilde)
            else:
                # Exact order-statistic threshold keeping top (n_total - n_prune) curvature directions
                order = torch.argsort(kappa, descending=False)
                mask_flat = torch.ones(n_total, dtype=torch.float64)
                mask_flat[order[:n_prune]] = 0.0
                mask = mask_flat.reshape(self.out_features, self.in_features)

            w_masked = w_tilde * mask
            w_proj = self.u_g @ w_masked @ self.u_a.T
            kept_frac = float(mask.mean().item())
            tot_e = float(w_tilde.pow(2).sum().item())
            kept_e = float(w_masked.pow(2).sum().item())
            kept_energy = kept_e / max(tot_e, 1e-12)
            tot_c = float(kappa.sum().item())
            kept_c = float((kappa * mask.reshape(-1)).sum().item())
            kept_curv_mass = kept_c / max(tot_c, 1e-12)

        return (
            w_proj.to(device=weight.device, dtype=weight.dtype),
            {
                "orig_fro_norm": orig_norm,
                "rot_fro_norm": rot_norm,
                "rel_fro_err": rel_frob_err,
                "kept_dim_frac": kept_frac,
                "kept_weight_energy_frac": kept_energy,
                "kept_curvature_mass_frac": kept_curv_mass,
            },
        )


def verify_kronecker_frobenius_identity(
    model: nn.Module,
    spectra: dict[str, KFACLayerSpectrum],
) -> dict[str, Any]:
    """Verify exact orthogonal invariance `||U_G^T W U_A||_F == ||W||_F` across all core layers."""
    max_abs_err = 0.0
    max_rel_err = 0.0
    max_orth_err = 0.0
    n_checked = 0
    for name, mod in iter_core_linear_layers(model):
        spec = spectra[name]
        w64 = mod.weight.detach().cpu().to(dtype=torch.float64)
        w_tilde = spec.u_g.T @ w64 @ spec.u_a
        f_orig = float(torch.linalg.norm(w64, ord="fro").item())
        f_rot = float(torch.linalg.norm(w_tilde, ord="fro").item())
        abs_err = abs(f_rot - f_orig)
        rel_err = abs_err / max(f_orig, 1e-12)

        # Also verify U_A^T U_A == I and U_G^T U_G == I
        eye_a = torch.eye(spec.in_features, dtype=torch.float64)
        eye_g = torch.eye(spec.out_features, dtype=torch.float64)
        orth_a = float((spec.u_a.T @ spec.u_a - eye_a).abs().max().item())
        orth_g = float((spec.u_g.T @ spec.u_g - eye_g).abs().max().item())

        max_abs_err = max(max_abs_err, abs_err)
        max_rel_err = max(max_rel_err, rel_err)
        max_orth_err = max(max_orth_err, orth_a, orth_g)
        n_checked += 1

    return {
        "layers_checked": n_checked,
        "max_abs_fro_err": max_abs_err,
        "max_rel_fro_err": max_rel_err,
        "max_eigenvector_orth_err": max_orth_err,
        "pass": bool(n_checked > 0 and max_abs_err < 1e-5 and max_rel_err < 1e-5 and max_orth_err < 1e-6),
    }


def estimate_label_free_kfac(
    model: nn.Module,
    unlabeled_batches: list[torch.Tensor],
    device: torch.device,
    mc_samples: int = 1,
    seed: int = 202658,
) -> tuple[dict[str, KFACLayerSpectrum], dict[str, Any]]:
    """Compute exact label-free K-FAC Kronecker factors `A_l = E[a a^T]`, `G_l = E[g g^T]`.

    Uses ONLY unlabeled token sequences `x` (ZERO ground-truth labels):
      1. Forward pass `logits = model(x)`
      2. Sample `y_tilde ~ Categorical(softmax(logits))` from the model's OWN output distribution
      3. Backpropagate `loss = sum_{b,t} CE(logits_{b,t}, y_tilde_{b,t})` (reduction='sum' so each
         token's gradient `g_{l,n}` is the exact un-averaged per-token Fisher score gradient!)
      4. Accumulate `A_l += a_l^T a_l` and `G_l += g_l^T g_l` on CPU in FP64
      5. Compute exact symmetric FP64 eigendecompositions `eigh(A_l / N)` and `eigh(G_l / N)`.
    """
    was_training = model.training
    model.eval()
    core_layers = iter_core_linear_layers(model)
    assert len(core_layers) > 0, "No core linear layers found for K-FAC"

    accum_a: dict[str, torch.Tensor] = {}
    accum_g: dict[str, torch.Tensor] = {}
    tok_counts: dict[str, int] = {}

    for name, mod in core_layers:
        d_out, d_in = mod.weight.shape
        accum_a[name] = torch.zeros((d_in, d_in), dtype=torch.float64, device="cpu")
        accum_g[name] = torch.zeros((d_out, d_out), dtype=torch.float64, device="cpu")
        tok_counts[name] = 0

    hooks: list[Any] = []

    def _make_fwd_hook(layer_name: str):
        def _fwd_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            a = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).cpu().to(dtype=torch.float64)
            accum_a[layer_name] += a.T @ a
            tok_counts[layer_name] += int(a.shape[0])
        return _fwd_hook

    def _make_bwd_hook(layer_name: str):
        def _bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
            g = grad_out[0].detach().reshape(-1, grad_out[0].shape[-1]).cpu().to(dtype=torch.float64)
            accum_g[layer_name] += g.T @ g
        return _bwd_hook

    for name, mod in core_layers:
        hooks.append(mod.register_forward_hook(_make_fwd_hook(name)))
        hooks.append(mod.register_full_backward_hook(_make_bwd_hook(name)))

    rng_cpu = torch.Generator(device="cpu").manual_seed(seed)
    total_seq_tokens = 0

    try:
        for batch_x in unlabeled_batches:
            x_dev = batch_x.to(device=device, dtype=torch.long)
            B, T = x_dev.shape
            for _ in range(mc_samples):
                model.zero_grad(set_to_none=True)
                logits = model(x_dev)  # (B, T, V)
                with torch.no_grad():
                    # Sample strictly from the model's OWN output distribution (ZERO labels!)
                    probs = F.softmax(logits.detach().float().cpu(), dim=-1).reshape(-1, logits.shape[-1])
                    y_tilde = torch.multinomial(probs, num_samples=1, generator=rng_cpu).reshape(B, T).to(device)
                # reduction='sum' -> exact un-averaged per-token Fisher score gradients!
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y_tilde.reshape(-1),
                    reduction="sum",
                )
                loss.backward()
                total_seq_tokens += int(B * T)
            model.zero_grad(set_to_none=True)
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    # Exact FP64 symmetric eigendecomposition on CPU
    spectra: dict[str, KFACLayerSpectrum] = {}
    layer_stats: dict[str, Any] = {}
    all_eranks: list[float] = []
    all_top10_mass: list[float] = []

    for name, mod in core_layers:
        n = max(1, tok_counts[name])
        a_mat = 0.5 * (accum_a[name] + accum_a[name].T) / float(n)
        g_mat = 0.5 * (accum_g[name] + accum_g[name].T) / float(n)
        lam_a, u_a = torch.linalg.eigh(a_mat)
        lam_g, u_g = torch.linalg.eigh(g_mat)
        lam_a = lam_a.clamp(min=0.0)
        lam_g = lam_g.clamp(min=0.0)
        spec = KFACLayerSpectrum(
            name=name,
            out_features=int(mod.weight.shape[0]),
            in_features=int(mod.weight.shape[1]),
            lam_a=lam_a,
            u_a=u_a,
            lam_g=lam_g,
            u_g=u_g,
            n_tokens=n,
        )
        spectra[name] = spec

        # Spectral concentration diagnostics (effective rank & top-10% curvature mass)
        kappa = spec.curvature_grid().reshape(-1)
        k_sum = float(kappa.sum().item())
        if k_sum > 0.0:
            p_k = (kappa / k_sum).clamp(min=1e-30)
            ent = float(-(p_k * p_k.log()).sum().item())
            erank = math.exp(ent)
            erank_frac = erank / float(kappa.numel())
            k_sorted, _ = torch.sort(kappa, descending=True)
            top10 = max(1, int(round(0.10 * kappa.numel())))
            top10_mass = float(k_sorted[:top10].sum().item() / k_sum)
            top50 = max(1, int(round(0.50 * kappa.numel())))
            top50_mass = float(k_sorted[:top50].sum().item() / k_sum)
        else:
            erank, erank_frac, top10_mass, top50_mass = 0.0, 0.0, 0.0, 0.0

        all_eranks.append(erank_frac)
        all_top10_mass.append(top10_mass)
        layer_stats[name] = {
            "shape": [spec.out_features, spec.in_features],
            "trace_a": round(float(lam_a.sum().item()), 6),
            "trace_g": round(float(lam_g.sum().item()), 6),
            "trace_kappa": round(k_sum, 6),
            "erank_frac": round(erank_frac, 5),
            "top10pct_curv_mass": round(top10_mass, 5),
            "top50pct_curv_mass": round(top50_mass, 5),
        }

    frob_check = verify_kronecker_frobenius_identity(model, spectra)
    summary = {
        "label_free_mc_sampling": True,
        "mc_samples_per_batch": mc_samples,
        "calibration_tokens": total_seq_tokens,
        "num_core_layers": len(core_layers),
        "mean_erank_frac": round(float(np.mean(all_eranks)), 5),
        "mean_top10pct_curv_mass": round(float(np.mean(all_top10_mass)), 5),
        "frobenius_identity_check": frob_check,
        "layers": layer_stats,
    }
    return spectra, summary


def build_kfac_pruned_model(
    base_model: nn.Module,
    spectra: dict[str, KFACLayerSpectrum],
    prune_bottom_frac: float,
) -> tuple[nn.Module, dict[str, Any]]:
    """Return a deep copy of `base_model` with core weights projected onto top `(1-p)` K-FAC eigenspace.

    Note: `tok_emb`, `RMSNorm`, and external `engram_modules` are untouched!
    """
    pruned = copy.deepcopy(base_model)
    max_rel_err = 0.0
    kept_dims: list[float] = []
    kept_energies: list[float] = []
    kept_curv: list[float] = []

    with torch.no_grad():
        for name, mod in iter_core_linear_layers(pruned):
            spec = spectra[name]
            w_new, diag = spec.project_weight(mod.weight, prune_bottom_frac=prune_bottom_frac)
            mod.weight.copy_(w_new)
            max_rel_err = max(max_rel_err, diag["rel_fro_err"])
            kept_dims.append(diag["kept_dim_frac"])
            kept_energies.append(diag["kept_weight_energy_frac"])
            kept_curv.append(diag["kept_curvature_mass_frac"])

    stats = {
        "prune_bottom_frac": round(float(prune_bottom_frac), 4),
        "top_kept_pct": round(100.0 * (1.0 - float(prune_bottom_frac)), 2),
        "mean_kept_dim_frac": round(float(np.mean(kept_dims)), 5),
        "mean_kept_weight_energy_frac": round(float(np.mean(kept_energies)), 5),
        "mean_kept_curvature_mass_frac": round(float(np.mean(kept_curv)), 5),
        "max_rel_fro_err": max_rel_err,
    }
    return pruned, stats
