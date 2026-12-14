"""Spectral-orthogonalized optimizers (Muon + custom 5-stage polynomial schedule)
and standard AdamW baseline.

Prior art:
- Muon (MomentUm Orthogonalized by Newton-Schulz): Keller Jordan et al. (2024).
- Moonlight Muon scaling at LLM scale: Liu et al. (2025).
- Polar Express minimax polynomial orthogonalization: Amsel et al. (2025).
  (Note: `staged_poly` below is a custom experimental 5-stage quintic schedule,
  NOT the published Polar Express coefficients.)
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Standard Muon 5-step Newton-Schulz quintic orthogonalization (Jordan et al. 2024)."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


# Custom experimental 5-stage odd quintic schedule (distinct from Amsel et al. Polar Express)
_CUSTOM_STAGED_POLY_COEFFS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def zeropower_via_staged_poly(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Custom 5-stage odd quintic orthogonalization schedule (experimental comparison to Muon)."""
    assert G.ndim >= 2
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + eps)
    for a, b, c in _CUSTOM_STAGED_POLY_COEFFS:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class HybridMuon(Optimizer):
    """Hybrid Muon (2D/3D hidden matrices) + decoupled AdamW (1D, embeddings, head).

    Uses Keller Jordan's aspect-ratio scaling `rms_scale = max(1.0, m / n) ** 0.5`.
    Note: decoupled weight decay applies `p *= (1 - lr_muon * wd)` on Muon groups
    and `p *= (1 - lr_adamw * wd)` on AdamW groups.
    """

    def __init__(
        self,
        muon_params: list[torch.nn.Parameter],
        adamw_params: list[torch.nn.Parameter],
        lr_muon: float = 0.02,
        lr_adamw: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        mode: str = "muon",  # "muon" or "staged_poly"
    ) -> None:
        self.mode = mode
        groups = [
            {"params": muon_params, "is_muon": True, "lr": lr_muon, "momentum": momentum, "nesterov": nesterov, "weight_decay": weight_decay},
            {"params": adamw_params, "is_muon": False, "lr": lr_adamw, "betas": betas, "eps": eps, "weight_decay": weight_decay},
        ]
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["is_muon"]:
                beta = group["momentum"]
                nesterov = group["nesterov"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(g)
                    buf = state["buf"]
                    buf.mul_(beta).add_(g)
                    u = g.add(buf, alpha=beta) if nesterov else buf

                    if u.ndim in (2, 3):
                        orth = zeropower_via_staged_poly(u) if self.mode in ("staged_poly", "polar_express") else zeropower_via_newtonschulz5(u)
                        rms_scale = max(1.0, u.shape[-2] / u.shape[-1]) ** 0.5
                    else:
                        orth = u / (u.norm() + 1e-7)
                        rms_scale = 1.0

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)
            else:
                b1, b2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(g)
                        state["v"] = torch.zeros_like(g)
                    state["step"] += 1
                    t = state["step"]
                    m, v = state["m"], state["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    if wd != 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss
