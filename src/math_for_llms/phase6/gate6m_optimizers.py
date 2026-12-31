"""Phase 6 — Gate 6M Track 6M.1 Clean-Room Optimizers:
  - Standard 5-step Newton-Schulz Hybrid Muon (`mode="muon"`)
  - Clean-Room `NorMuon` (`arXiv:2510.05491`, `mode="normuon"`):
      Post-orthogonalization neuron-wise second-order EMA normalization (`beta2=0.95`)
      normalizing each output row `O / (sqrt(v_hat_row) + 1e-8)` and rescaling to
      preserve global Frobenius norm `||O||_F` so LR is matched identically to Muon.
  - Clean-Room `Polar Express` (`arXiv:2505.16932`) + `NorMuon` (`mode="polar_normuon"`):
      Amsel et al. (2025) minimax-optimal 5-step odd quintic polynomial matrix sign
      iteration (with 1.01 numerical safety cushion) followed by NorMuon row normalization.

Zero inference cost (+0 B, 0 ms inference overhead).
"""

from __future__ import annotations

import torch
from torch.optim import Optimizer

from math_for_llms.optimizers import zeropower_via_newtonschulz5

# Amsel et al. (2025) "The Polar Express: Optimal Matrix Sign Methods and Their
# Application to the Muon Algorithm" (arXiv:2505.16932), 5-step minimax-optimal
# odd quintic coefficients for singular values in [1e-3, 1].
POLAR_EXPRESS_5STEP_RAW: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def zeropower_via_polar_express5(
    G: torch.Tensor,
    eps: float = 1e-7,
    safety: float = 1.01,
    compute_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    """Clean-room 5-step Polar Express (arXiv:2505.16932) matrix sign orthogonalization.

    Applies the 1.01 numerical safety cushion `p_t(x / safety)` on steps 0..3 and
    initial `1.02 * ||X||_F` spectral upper bound so iterates stay strictly inside
    the stability basin in both FP32 and BF16.
    """
    assert G.ndim >= 2
    dt = compute_dtype if compute_dtype is not None else G.dtype
    X = G.to(dt)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + eps)
    n_steps = len(POLAR_EXPRESS_5STEP_RAW)
    for idx, (a, b, c) in enumerate(POLAR_EXPRESS_5STEP_RAW):
        if safety != 1.0 and idx < n_steps - 1:
            a = a / safety
            b = b / (safety ** 3)
            c = c / (safety ** 5)
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(G.dtype)


def apply_normuon_row_norm(
    O: torch.Tensor,
    v_row: torch.Tensor,
    step: int,
    beta2: float = 0.95,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Clean-room NorMuon (arXiv:2510.05491) post-orthogonalization neuron-wise normalization.

    Updates `v_row` IN PLACE with per-output-neuron (row-wise) mean squared magnitude
    `v_row = beta2 * v_row + (1 - beta2) * mean_col(O^2)`, divides each row by
    `sqrt(v_hat) + eps` (with exact bias correction `1 - beta2^step`), and rescales
    globally so `||O_out||_F == ||O||_F` (exact LR parity with standard Muon).
    """
    Of = O.float()
    row_sq_mean = Of.pow(2).mean(dim=-1, keepdim=True)
    v_row.mul_(beta2).add_(row_sq_mean, alpha=1.0 - beta2)
    v_hat = v_row / (1.0 - (beta2 ** step))

    frob_orig = Of.norm(dim=(-2, -1), keepdim=True)
    O_norm = Of / (v_hat.sqrt() + eps)
    frob_new = O_norm.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    O_scaled = O_norm * (frob_orig / frob_new)
    return O_scaled.to(O.dtype)


class Gate6MHybridMuon(Optimizer):
    """Unified Hybrid Muon / NorMuon / Polar-Express+NorMuon optimizer for Gate 6M.

    Modes:
      - `"muon"`          : Standard 5-step Newton-Schulz Hybrid Muon (exact Gate 5S/5V baseline)
      - `"normuon"`       : 5-step Newton-Schulz + NorMuon neuron-wise EMA norm (`beta2=0.95`)
      - `"polar_normuon"` : 5-step Polar Express + NorMuon neuron-wise EMA norm (`beta2=0.95`)

    Uses identical AdamW group for embeddings, norms, gates, biases, convs, and scalars,
    and identical Keller Jordan aspect-ratio scaling `max(1.0, m / n) ** 0.5` + decoupled WD.
    """

    def __init__(
        self,
        muon_params: list[torch.nn.Parameter],
        adamw_params: list[torch.nn.Parameter],
        lr_muon: float = 0.02,
        lr_adamw: float = 2.5e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        mode: str = "muon",
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-8,
    ) -> None:
        if mode not in ("muon", "normuon", "polar_normuon"):
            raise ValueError(f"Unknown Gate6MHybridMuon mode: {mode}")
        self.mode = mode
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_eps = float(normuon_eps)
        groups = [
            {
                "params": muon_params,
                "is_muon": True,
                "lr": lr_muon,
                "momentum": momentum,
                "nesterov": nesterov,
                "weight_decay": weight_decay,
            },
            {
                "params": adamw_params,
                "is_muon": False,
                "lr": lr_adamw,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
            },
        ]
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_polar = self.mode == "polar_normuon"
        use_normuon = self.mode in ("normuon", "polar_normuon")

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
                        state["step"] = 0
                        if use_normuon and g.ndim >= 2:
                            state["v_row"] = torch.zeros(
                                (*g.shape[:-1], 1), device=g.device, dtype=torch.float32
                            )
                    state["step"] += 1
                    buf = state["buf"]
                    buf.mul_(beta).add_(g)
                    u = g.add(buf, alpha=beta) if nesterov else buf

                    if u.ndim in (2, 3):
                        if use_polar:
                            orth = zeropower_via_polar_express5(u)
                        else:
                            orth = zeropower_via_newtonschulz5(u)
                        if use_normuon:
                            orth = apply_normuon_row_norm(
                                orth,
                                state["v_row"],
                                step=int(state["step"]),
                                beta2=self.normuon_beta2,
                                eps=self.normuon_eps,
                            )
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
