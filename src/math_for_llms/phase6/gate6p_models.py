"""Phase 6 — Gate 6P Unified Models:
  1. `6p_core_v4_gdn2` (Core v4 Grand Composition):
       - 5 Local layers (`L in {0, 1, 3, 4, 6}`): Clean-room `Gated DeltaNet-2`
         (`arXiv:2605.22791`, internal `k=4` causal Q/K/V convs) + `Canon-C` (pre-MLP)
         & `Canon-D` (inside SwiGLU) + `g6` + `direct_ag` (NO redundant Canon-A/B!).
       - 3 Global-NoPE layers (`L in {2, 5, 7}`): Full `SVFormer-KV` (shared Layer-2 Global V)
         + full `Canon-A/B/C/D` + `g6` + `direct_ag`.
       - Objective & Optimizer: `Soft-MTP` (`+0` vocab params) + `Polar Express + NorMuon`.
  2. `6p_mhc_core_v3` (Clean-Room DeepSeek `mHC`: Manifold-Constrained Hyper-Connections):
       - Expands the residual pathway of `6n_core_v3` into `n=4` parallel streams
         (`X in R^{B x T x 4 x D}`) around BOTH attention and MLP sublayers.
       - Projects the dynamic+static `4x4` cross-stream mixing matrix `H_res` onto the
         Birkhoff polytope via `20`-iteration FP32 Sinkhorn-Knopp (exact doubly stochastic:
         row sums = col sums = `1.0` within `< 1e-6`, spectral norm `<= 1.0 + 1e-5`).
       - Non-negative `H_pre = sigmoid(...) >= 0` (4 streams -> 1 sublayer input) and
         `H_post = 2 * sigmoid(...) >= 0` (1 sublayer output -> 4 streams), initialized
         near exact identity (`H_res ~ I_4`, `H_pre ~ 0.25`, `H_post ~ 1.0`).
       - Active params within `+1%` (`< +2%`) of `6n_core_v3`, zero extra KV cache bytes,
         zero extra vocab params!
"""

from __future__ import annotations

import hashlib
import math
import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    LLOYD_MAX_16,
    double_rht_matrix,
    random_sign_hadamard,
    single_rs_hadamard,
)
from math_for_llms.models import RMSNorm, _hadamard_matrix
from math_for_llms.phase3.eval_suite import quantize_a8_per_token, quantize_w4_sym_block
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FConfig,
    _layer_attn_spec,
)
from math_for_llms.phase6.gate6m_models import CausalCanonConv1d
from math_for_llms.phase6.gate6n_models import (
    Gate6NConfig,
    Gate6NGQA,
    Gate6NQuantLinear,
    Gate6NSoftMTPHead,
    Gate6NSwiGLU,
    GatedDeltaNet2Layer,
    quantize_a4_per_token,
    quantize_a8_per_token_ste,
    quantize_w8_per_row,
)


@dataclass
class Gate6PConfig:
    base: Phase3FConfig
    optimizer_mode: str = "polar_normuon"
    # Canon placement:
    # - `use_canon_global_abcd`: Canon-A/B/C/D on Global-NoPE layers (and Local SWA if not GDN-2)
    # - `use_canon_local_cd`: Canon-C (pre-MLP) & Canon-D (SwiGLU) on GDN-2 Local layers (no double QKV conv!)
    use_canon_global_abcd: bool = True
    use_canon_local_cd: bool = True
    use_canon_local_ab: bool = False
    canon_kernel: int = 4
    use_svformer_kv: bool = True
    use_soft_mtp: bool = True
    mtp_hidden: int = 1024
    mtp_lambda: float = 0.25
    # Local GDN-2
    use_gdn2_local: bool = False
    gdn2_heads: int = 6
    gdn2_head_dim: int = 64
    gdn2_decay_rank: int = 32
    gdn2_chunk_size: int = 16
    gdn2_conv_kernel: int = 4
    # DeepSeek mHC (Manifold-Constrained Hyper-Connections)
    use_mhc: bool = False
    mhc_streams: int = 4
    mhc_sinkhorn_iters: int = 20
    mhc_dyn_rank: int = 8

    def to_gate6n_compat(self, is_global: bool) -> Gate6NConfig:
        use_canon_b = bool(self.use_canon_global_abcd if is_global else self.use_canon_local_ab)
        return Gate6NConfig(
            base=self.base,
            optimizer_mode=self.optimizer_mode,
            use_canon_abcd=use_canon_b,
            canon_kernel=self.canon_kernel,
            use_svformer_kv=self.use_svformer_kv,
            use_soft_mtp=self.use_soft_mtp,
            mtp_hidden=self.mtp_hidden,
            mtp_lambda=self.mtp_lambda,
            use_gdn2_local=self.use_gdn2_local,
            gdn2_heads=self.gdn2_heads,
            gdn2_head_dim=self.gdn2_head_dim,
            gdn2_decay_rank=self.gdn2_decay_rank,
            gdn2_chunk_size=self.gdn2_chunk_size,
            gdn2_conv_kernel=self.gdn2_conv_kernel,
            paretoq_mode="none",
        )


# ---------------------------------------------------------------------------
# 1. Clean-Room DeepSeek mHC (Manifold-Constrained Hyper-Connections)
# ---------------------------------------------------------------------------

def sinkhorn_knopp_birkhoff(logits: torch.Tensor, n_iters: int = 20) -> torch.Tensor:
    """Project arbitrary `(..., n, n)` log-affinities onto the Birkhoff polytope of
    doubly stochastic matrices via `n_iters` FP32 Sinkhorn-Knopp normalizations.

    Guarantees:
      - Strictly non-negative entries `P >= 0`
      - Exact row sums = `1.0` and col sums = `1.0` (error `< 1e-6` for `n=4, n_iters=20`)
      - Spectral norm `||P||_2 <= 1.0 + 1e-5` (exact Birkhoff-von Neumann contraction!)
    """
    m = logits.float()
    # Subtract per-matrix max for overflow-free exp while clamping lower tail for conditioning
    m = (m - m.amax(dim=(-2, -1), keepdim=True)).clamp(min=-18.0, max=0.0)
    P = torch.exp(m)
    for _ in range(int(n_iters)):
        P = P / P.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        P = P / P.sum(dim=-2, keepdim=True).clamp(min=1e-12)
    return P


class ManifoldConstrainedHyperConnection(nn.Module):
    """Clean-room DeepSeek `mHC` (`n=4` residual streams) wrapping one sublayer (Attn or MLP).

    Given multi-stream residual state `X in R^{B x T x n x D}`:
      1. Compute RMS-normalized flattened stream vector `x_flat in R^{B x T x (n*D)}`.
      2. Low-rank dynamic projection `x_flat -> r -> (n + n + n^2)` (keeps active params
         within `+0.88%` across all 16 sublayers and CPU decode latency tiny!).
      3. Manifold-constrained coefficients:
           - `H_pre  = sigmoid(alpha_pre * dyn_pre + b_pre)` in `(0, 1)^n` (>= 0)
           - `H_post = 2 * sigmoid(alpha_post * dyn_post + b_post)` in `(0, 2)^n` (>= 0)
           - `H_res  = sinkhorn_knopp(alpha_res * dyn_res + b_res, n_iters=20)` in Birkhoff polytope!
      4. Sublayer input:  `h_in  = sum_i H_pre[i] * X[..., i, :]`  (`R^{B x T x D}`)
      5. Residual update: `X_out = H_res @ X + H_post[:, :, None] * y_sub[:, :, None, :]`

    Identity-preserving init:
      `b_res = 5.0 * I_n` -> `H_res ~ I_n` (diag 0.980, off-diag 0.0066),
      `b_pre = -log(n - 1)` -> `H_pre = 1/n`,
      `b_post = 0.0` -> `H_post = 1.0`,
      `alpha_* = 0.01`.
    """

    def __init__(
        self,
        dim: int,
        n_streams: int = 4,
        dyn_rank: int = 8,
        sinkhorn_iters: int = 20,
    ):
        super().__init__()
        self.dim = int(dim)
        self.n_streams = int(n_streams)
        self.dyn_rank = int(dyn_rank)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.n_out = self.n_streams + self.n_streams + self.n_streams * self.n_streams

        # Low-rank dynamic projection: (n*D) -> r -> (2n + n^2)
        # Note: n*D = 2048 (divisible by 128 -> cleanly W4-quantizable via Gate6NQuantLinear!)
        self.dyn_down = Gate6NQuantLinear(self.n_streams * self.dim, self.dyn_rank, bias=False, tag="mhc_gate")
        self.dyn_up = nn.Linear(self.dyn_rank, self.n_out, bias=False)

        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))

        self.b_pre = nn.Parameter(torch.full((self.n_streams,), -math.log(float(self.n_streams - 1))))
        self.b_post = nn.Parameter(torch.zeros(self.n_streams))
        self.b_res = nn.Parameter(5.0 * torch.eye(self.n_streams))

    @torch.no_grad()
    def reset_mhc_identity_init(self) -> None:
        self.alpha_pre.fill_(0.01)
        self.alpha_post.fill_(0.01)
        self.alpha_res.fill_(0.01)
        self.b_pre.fill_(-math.log(float(self.n_streams - 1)))
        self.b_post.zero_()
        self.b_res.copy_(5.0 * torch.eye(self.n_streams, device=self.b_res.device, dtype=self.b_res.dtype))

    def compute_mappings(
        self,
        X: torch.Tensor,
        quant_ctx: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, n, D = X.shape
        x_flat = X.reshape(B, T, n * D)
        rms = torch.rsqrt(x_flat.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(X.dtype)
        x_norm = x_flat * rms

        z = self.dyn_down(x_norm, quant_ctx)
        w_up = self.dyn_up.weight
        if quant_ctx is not None and quant_ctx.get("mode", "none") != "none":
            w_up = w_up.to(torch.float16).to(z.dtype)
        dyn = F.linear(z, w_up).float()

        d_pre = dyn[..., :n]
        d_post = dyn[..., n : 2 * n]
        d_res = dyn[..., 2 * n :].reshape(B, T, n, n)

        H_pre = torch.sigmoid(self.alpha_pre.float() * d_pre + self.b_pre.float())            # (B, T, n) in (0, 1)
        H_post = 2.0 * torch.sigmoid(self.alpha_post.float() * d_post + self.b_post.float())  # (B, T, n) in (0, 2)
        H_res = sinkhorn_knopp_birkhoff(
            self.alpha_res.float() * d_res + self.b_res.float(),
            n_iters=self.sinkhorn_iters,
        )  # (B, T, n, n) doubly stochastic
        return H_pre, H_post, H_res

    def aggregate_input(
        self,
        X: torch.Tensor,
        H_pre: torch.Tensor,
    ) -> torch.Tensor:
        # X: (B, T, n, D), H_pre: (B, T, n) -> h_in: (B, T, D)
        return (X * H_pre.to(X.dtype).unsqueeze(-1)).sum(dim=-2)

    def combine_output(
        self,
        X: torch.Tensor,
        y_sub: torch.Tensor,
        H_post: torch.Tensor,
        H_res: torch.Tensor,
    ) -> torch.Tensor:
        # H_res @ X + H_post[..., None] * y_sub[..., None, :]
        X_mix = torch.matmul(H_res.to(X.dtype), X)
        return X_mix + H_post.to(X.dtype).unsqueeze(-1) * y_sub.unsqueeze(-2)


# ---------------------------------------------------------------------------
# 2. Unified Gate 6P Block & Gate6PLM
# ---------------------------------------------------------------------------

class Gate6PBlock(nn.Module):
    def __init__(self, cfg: Gate6PConfig, layer_idx: int, is_first_of_type: bool, is_global: bool):
        super().__init__()
        bcfg = cfg.base
        self.layer_idx = layer_idx
        self.is_global = is_global
        self.is_first_of_type = is_first_of_type
        self.is_gdn2 = bool(cfg.use_gdn2_local and not is_global)
        self.use_mhc = bool(cfg.use_mhc)
        use_rope, window, use_gate = _layer_attn_spec(bcfg, layer_idx)
        g6n_compat = cfg.to_gate6n_compat(is_global=is_global)

        self.norm1 = RMSNorm(bcfg.dim)
        self.norm2 = RMSNorm(bcfg.dim)

        if self.is_gdn2:
            self.attn: Gate6NGQA | GatedDeltaNet2Layer = GatedDeltaNet2Layer(
                g6n_compat, layer_idx=layer_idx, use_attn_gate=use_gate
            )
            use_ca = bool(cfg.use_canon_local_ab)
            use_cc = bool(cfg.use_canon_local_cd)
            use_cd = bool(cfg.use_canon_local_cd)
        else:
            self.attn = Gate6NGQA(
                g6n_compat,
                layer_idx=layer_idx,
                use_rope=use_rope,
                window_size=window,
                use_attn_gate=use_gate,
                is_first_of_type=is_first_of_type,
                is_global=is_global,
            )
            use_ca = bool(cfg.use_canon_global_abcd if is_global else cfg.use_canon_local_ab)
            use_cc = bool(cfg.use_canon_global_abcd if is_global else cfg.use_canon_local_cd)
            use_cd = bool(cfg.use_canon_global_abcd if is_global else cfg.use_canon_local_cd)

        self.mlp = Gate6NSwiGLU(
            bcfg.dim,
            bcfg.mlp_hidden,
            use_canon_d=use_cd,
            canon_kernel=cfg.canon_kernel,
            paretoq_mode="none",
        )
        self.canon_a: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.dim, cfg.canon_kernel) if use_ca else None
        self.canon_c: CausalCanonConv1d | None = CausalCanonConv1d(bcfg.dim, cfg.canon_kernel) if use_cc else None
        self.direct_ag: nn.Parameter | None = nn.Parameter(torch.zeros(6, bcfg.dim)) if bcfg.use_direct_ag else None

        if self.use_mhc:
            self.mhc_attn: ManifoldConstrainedHyperConnection | None = ManifoldConstrainedHyperConnection(
                dim=bcfg.dim,
                n_streams=cfg.mhc_streams,
                dyn_rank=cfg.mhc_dyn_rank,
                sinkhorn_iters=cfg.mhc_sinkhorn_iters,
            )
            self.mhc_mlp: ManifoldConstrainedHyperConnection | None = ManifoldConstrainedHyperConnection(
                dim=bcfg.dim,
                n_streams=cfg.mhc_streams,
                dyn_rank=cfg.mhc_dyn_rank,
                sinkhorn_iters=cfg.mhc_sinkhorn_iters,
            )
        else:
            self.mhc_attn = None
            self.mhc_mlp = None

    def init_cache(self, B: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
        c = self.attn.init_cache(B, max_len, device, dtype)
        if self.canon_a is not None:
            c["canon_a"] = self.canon_a.init_buf(B, device, dtype)
        if self.canon_c is not None:
            c["canon_c"] = self.canon_c.init_buf(B, device, dtype)
        if self.mlp.canon_d is not None:
            c["canon_d"] = self.mlp.canon_d.init_buf(B, device, dtype)
        return c

    def _run_attn_sublayer(
        self,
        h_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict[str, Any] | None,
        v_ref: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.direct_ag is None:
            h1 = self.norm1(h_in)
            if self.canon_a is not None:
                h1 = self.canon_a(h1, quant_ctx)
            return self.attn(h1, cos, sin, quant_ctx, v_ref=v_ref)
        sh1 = self.direct_ag[0].view(1, 1, -1)
        sc1 = self.direct_ag[1].view(1, 1, -1)
        g1 = self.direct_ag[2].view(1, 1, -1)
        h1 = self.norm1(h_in) * (1.0 + sc1) + sh1
        if self.canon_a is not None:
            h1 = self.canon_a(h1, quant_ctx)
        a_out, v_first = self.attn(h1, cos, sin, quant_ctx, v_ref=v_ref)
        return (1.0 + g1) * a_out, v_first

    def _run_mlp_sublayer(
        self,
        h_in: torch.Tensor,
        quant_ctx: dict[str, Any] | None,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            h2 = self.norm2(h_in)
            if self.canon_c is not None:
                h2 = self.canon_c(h2, quant_ctx)
            return self.mlp(h2, quant_ctx)
        sh2 = self.direct_ag[3].view(1, 1, -1)
        sc2 = self.direct_ag[4].view(1, 1, -1)
        g2 = self.direct_ag[5].view(1, 1, -1)
        h2 = self.norm2(h_in) * (1.0 + sc2) + sh2
        if self.canon_c is not None:
            h2 = self.canon_c(h2, quant_ctx)
        return (1.0 + g2) * self.mlp(h2, quant_ctx)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict[str, Any] | None,
        v_ref: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.use_mhc:
            a_out, v_first = self._run_attn_sublayer(x, cos, sin, quant_ctx, v_ref=v_ref)
            x = x + a_out
            m_out = self._run_mlp_sublayer(x, quant_ctx)
            x = x + m_out
            return x, v_first

        assert self.mhc_attn is not None and self.mhc_mlp is not None
        # x has shape (B, T, n, D)
        hp1, ho1, hr1 = self.mhc_attn.compute_mappings(x, quant_ctx)
        h_in1 = self.mhc_attn.aggregate_input(x, hp1)
        a_out, v_first = self._run_attn_sublayer(h_in1, cos, sin, quant_ctx, v_ref=v_ref)
        x = self.mhc_attn.combine_output(x, a_out, ho1, hr1)

        hp2, ho2, hr2 = self.mhc_mlp.compute_mappings(x, quant_ctx)
        h_in2 = self.mhc_mlp.aggregate_input(x, hp2)
        m_out = self._run_mlp_sublayer(h_in2, quant_ctx)
        x = self.mhc_mlp.combine_output(x, m_out, ho2, hr2)
        return x, v_first

    def _run_attn_step(
        self,
        h_in: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict[str, Any] | None,
        v_ref_step: torch.Tensor | None,
        shared_global_v_cache: dict[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.direct_ag is None:
            h1 = self.norm1(h_in)
            if self.canon_a is not None:
                h1, cache["canon_a"] = self.canon_a.forward_step(h1, cache["canon_a"], quant_ctx)
            return self.attn.forward_step(
                h1, pos, cos, sin, cache, quant_ctx,
                v_ref_step=v_ref_step, shared_global_v_cache=shared_global_v_cache,
            )
        sh1 = self.direct_ag[0].view(1, 1, -1)
        sc1 = self.direct_ag[1].view(1, 1, -1)
        g1 = self.direct_ag[2].view(1, 1, -1)
        h1 = self.norm1(h_in) * (1.0 + sc1) + sh1
        if self.canon_a is not None:
            h1, cache["canon_a"] = self.canon_a.forward_step(h1, cache["canon_a"], quant_ctx)
        a_out, v_first = self.attn.forward_step(
            h1, pos, cos, sin, cache, quant_ctx,
            v_ref_step=v_ref_step, shared_global_v_cache=shared_global_v_cache,
        )
        return (1.0 + g1) * a_out, v_first

    def _run_mlp_step(
        self,
        h_in: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict[str, Any] | None,
    ) -> torch.Tensor:
        if self.direct_ag is None:
            h2 = self.norm2(h_in)
            if self.canon_c is not None:
                h2, cache["canon_c"] = self.canon_c.forward_step(h2, cache["canon_c"], quant_ctx)
            m_out, cache["canon_d"] = self.mlp.forward_step(h2, cache.get("canon_d"), quant_ctx)
            return m_out
        sh2 = self.direct_ag[3].view(1, 1, -1)
        sc2 = self.direct_ag[4].view(1, 1, -1)
        g2 = self.direct_ag[5].view(1, 1, -1)
        h2 = self.norm2(h_in) * (1.0 + sc2) + sh2
        if self.canon_c is not None:
            h2, cache["canon_c"] = self.canon_c.forward_step(h2, cache["canon_c"], quant_ctx)
        m_out, cache["canon_d"] = self.mlp.forward_step(h2, cache.get("canon_d"), quant_ctx)
        return (1.0 + g2) * m_out

    def forward_step(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, Any],
        quant_ctx: dict[str, Any] | None = None,
        v_ref_step: torch.Tensor | None = None,
        shared_global_v_cache: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.use_mhc:
            a_out, v_first = self._run_attn_step(
                x_step, pos, cos, sin, cache, quant_ctx, v_ref_step, shared_global_v_cache
            )
            x_step = x_step + a_out
            m_out = self._run_mlp_step(x_step, cache, quant_ctx)
            x_step = x_step + m_out
            return x_step, v_first

        assert self.mhc_attn is not None and self.mhc_mlp is not None
        hp1, ho1, hr1 = self.mhc_attn.compute_mappings(x_step, quant_ctx)
        h_in1 = self.mhc_attn.aggregate_input(x_step, hp1)
        a_out, v_first = self._run_attn_step(
            h_in1, pos, cos, sin, cache, quant_ctx, v_ref_step, shared_global_v_cache
        )
        x_step = self.mhc_attn.combine_output(x_step, a_out, ho1, hr1)

        hp2, ho2, hr2 = self.mhc_mlp.compute_mappings(x_step, quant_ctx)
        h_in2 = self.mhc_mlp.aggregate_input(x_step, hp2)
        m_out = self._run_mlp_step(h_in2, cache, quant_ctx)
        x_step = self.mhc_mlp.combine_output(x_step, m_out, ho2, hr2)
        return x_step, v_first


class Gate6PLM(nn.Module):
    def __init__(self, cfg: Gate6PConfig):
        super().__init__()
        self.g6p_cfg = cfg
        self.cfg = cfg.base
        bcfg = cfg.base

        self.tok_emb = nn.Embedding(bcfg.vocab_size, bcfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.first_local_layer: int | None = None
        self.first_global_layer: int | None = None
        blocks = []
        for i in range(bcfg.layers):
            is_global = (bcfg.arch == "dense") or (i in bcfg.global_layers)
            if is_global:
                is_first = self.first_global_layer is None
                if is_first:
                    self.first_global_layer = i
            else:
                is_first = self.first_local_layer is None
                if is_first:
                    self.first_local_layer = i
            blocks.append(Gate6PBlock(cfg, i, is_first_of_type=is_first, is_global=is_global))
        self.blocks = nn.ModuleList(blocks)

        if bcfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule3F(bcfg, layer_idx=l) for l in bcfg.engram_layers
            })
            for em in self.engram_modules.values():
                d_e = em.w_k.in_features
                d_m = em.w_k.out_features
                em.w_k = Gate6NQuantLinear(d_e, d_m, bias=False, tag="engram", paretoq_mode="none")
                em.w_v = Gate6NQuantLinear(d_e, d_m, bias=False, tag="engram", paretoq_mode="none")
        else:
            self.engram_modules = nn.ModuleDict()

        self.final_norm = RMSNorm(bcfg.dim)
        self.soft_mtp: Gate6NSoftMTPHead | None = (
            Gate6NSoftMTPHead(bcfg.dim, hidden=cfg.mtp_hidden, paretoq_mode="none")
            if cfg.use_soft_mtp
            else None
        )

        freqs = 1.0 / (bcfg.rope_theta ** (torch.arange(0, bcfg.head_dim, 2, dtype=torch.float32) / bcfg.head_dim))
        self.register_buffer("rope_inv_freq", freqs, persistent=False)
        t = torch.arange(bcfg.seq_len, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        self.register_buffer("rope_cos", torch.cos(ang), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang), persistent=False)

        H = torch.from_numpy(_hadamard_matrix(128))
        self.register_buffer("cq_H", H, persistent=False)
        self.register_buffer("cq_R1", single_rs_hadamard(H), persistent=False)
        self.register_buffer("cq_R_rand", random_sign_hadamard(H, seed=2026), persistent=False)
        self.register_buffer("cq_R2", double_rht_matrix(H), persistent=False)
        self.register_buffer("cq_cb", LLOYD_MAX_16.clone() / math.sqrt(128.0), persistent=False)
        self.beta_e8_4 = 3.1708
        self.beta_e8_3 = 1.7198

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[0] and self.rope_cos.device == device:
            return self.rope_cos, self.rope_sin
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        ang = torch.outer(t, self.rope_inv_freq.to(device))
        return torch.cos(ang), torch.sin(ang)

    def quant_ctx(self, override_mode: str | None = None) -> dict[str, Any]:
        raw = override_mode if override_mode is not None else "none"
        emb_mode = "none"
        if raw == "none":
            bb_mode, tab_mode = "none", "none"
        elif raw in ("w4a8", "w4a8_ram8"):
            bb_mode, tab_mode, emb_mode = "w4a8", "int8", "w4"
        elif raw == "w4a8_all":
            bb_mode, tab_mode, emb_mode = "w4a8", "int4", "w4"
        elif raw == "w4_only_all":
            bb_mode, tab_mode, emb_mode = "w4_only", "int4", "w4"
        elif raw == "w4a4_all":
            bb_mode, tab_mode, emb_mode = "w4a4", "int4", "w4"
        elif raw == "w4a8_emb_int8":
            bb_mode, tab_mode, emb_mode = "w4a8", "int4", "int8"
        else:
            bb_mode, tab_mode, emb_mode = raw, "none", "w4"
        return {
            "mode": bb_mode,
            "engram_table_mode": tab_mode,
            "emb_mode": emb_mode,
            "paretoq_eval": False,
            "qat_alpha": 1.0,
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def engram_table_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "engram_modules." in n and ".tables." in n)

    def active_param_count(self) -> int:
        return self.param_count() - self.engram_table_param_count()

    def vocab_param_count(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if ("tok_emb" in n) or ("lm_head" in n) or (p.ndim == 2 and self.cfg.vocab_size in p.shape and "engram" not in n)
        )

    @torch.no_grad()
    def init_weights_name_seeded(self, seed: int) -> None:
        resid_scale = 1.0 / math.sqrt(2.0 * self.cfg.layers)
        for name, p in self.named_parameters():
            if ".canon_" in name:
                p.zero_()
                continue
            if any(k in name for k in (".q_conv.weight", ".k_conv.weight", ".v_conv.weight")):
                p.zero_()
                p[:, 0, -1] = 1.0
                continue
            if name.endswith(".beta_proj.bias"):
                p.fill_(-1.0)
                continue
            if name.endswith(".w_proj.bias"):
                p.fill_(0.5413)
                continue
            if name.endswith(".a_up.bias"):
                p.zero_()
                continue
            if any(k in name for k in (".mhc_attn.", ".mhc_mlp.")):
                if p.ndim >= 2 and ("dyn_down" in name or "dyn_up" in name):
                    digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
                    s = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
                    g = torch.Generator(device="cpu").manual_seed(s)
                    w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=g)
                    p.copy_(w.to(device=p.device, dtype=p.dtype))
                continue
            if (
                name.endswith(".scale")
                or "direct_ag" in name
                or "conv_weight" in name
                or "gate_bias" in name
                or name.endswith(".g_proj.bias")
            ):
                p.zero_()
                continue
            if "out_scale" in name:
                p.zero_() if self.cfg.engram_zero_init_scale else p.fill_(1.0)
                continue
            if p.ndim >= 2:
                digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
                s = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
                g = torch.Generator(device="cpu").manual_seed(s)
                w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.02, generator=g)
                if "o_proj" in name or "w_down" in name:
                    w.mul_(resid_scale)
                p.copy_(w.to(device=p.device, dtype=p.dtype))
            else:
                p.zero_()

        for blk in self.blocks:
            if blk.mhc_attn is not None:
                blk.mhc_attn.reset_mhc_identity_init()
            if blk.mhc_mlp is not None:
                blk.mhc_mlp.reset_mhc_identity_init()

    def _effective_emb_weight(self, qctx: dict[str, Any]) -> torch.Tensor:
        emb_w = self.tok_emb.weight
        em = qctx.get("emb_mode", "none")
        if em == "none":
            return emb_w
        if em == "fp16":
            q = emb_w.to(torch.float16).to(emb_w.dtype)
            return emb_w + (q - emb_w).detach()
        if em == "int8":
            return quantize_w8_per_row(emb_w)
        if em == "w4":
            q = quantize_w4_sym_block(emb_w, group_size=128)
            return emb_w + (q - emb_w).detach()
        return emb_w

    def forward_trunk(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        qctx = self.quant_ctx(quant_override)
        B, T = tokens.shape
        emb_w = self._effective_emb_weight(qctx)
        h = F.embedding(tokens, emb_w)
        cos, sin = self._get_rope(T, tokens.device)

        if self.g6p_cfg.use_mhc:
            n = self.g6p_cfg.mhc_streams
            state = h.unsqueeze(-2).expand(B, T, n, self.cfg.dim).contiguous()
        else:
            state = h

        v_local_0: torch.Tensor | None = None
        v_global_0: torch.Tensor | None = None

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                if self.g6p_cfg.use_mhc:
                    h_mean = state.mean(dim=-2)
                    h_eng = self.engram_modules[key](h_mean, tokens, qctx, return_gate=False, continuous_mask=None)
                    state = state + (h_eng - h_mean).unsqueeze(-2)
                else:
                    state = self.engram_modules[key](state, tokens, qctx, return_gate=False, continuous_mask=None)
            v_ref = v_global_0 if blk.is_global else v_local_0
            state, v_first = blk(state, cos, sin, qctx, v_ref=v_ref)
            if v_first is not None:
                if blk.is_global:
                    v_global_0 = v_first
                else:
                    v_local_0 = v_first

        h_out = state.mean(dim=-2) if self.g6p_cfg.use_mhc else state
        h_out = self.final_norm(h_out)
        return h_out, emb_w, qctx

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        h, emb_w, qctx = self.forward_trunk(tokens, quant_override=quant_override, engram_enabled=engram_enabled)
        mode = qctx["mode"]
        h_head = h
        if mode == "w4a8":
            h_head = quantize_a8_per_token_ste(h_head)
        elif mode == "w4a4":
            h_head = quantize_a4_per_token(h_head)
        logits = F.linear(h_head, emb_w)
        if return_hidden:
            return logits, h, emb_w, qctx
        return logits

    def init_decode_state(
        self, B: int, max_len: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> dict[str, Any]:
        max_order = max(self.cfg.engram_orders) if self.cfg.use_engram else 1
        engram_conv = {}
        for key, em in self.engram_modules.items():
            engram_conv[key] = (
                torch.zeros(B, self.cfg.dim, em.conv_kernel - 1, device=device, dtype=dtype)
                if em.conv_kernel > 1
                else None
            )
        return {
            "layer_caches": [blk.init_cache(B, max_len, device, dtype) for blk in self.blocks],
            "engram_conv": engram_conv,
            "tok_window": torch.full((B, max_order), self.cfg.vocab_size, device=device, dtype=torch.long),
            "pos": 0,
            "max_len": max_len,
        }

    @torch.no_grad()
    def forward_decode_step(
        self,
        tok_step: torch.Tensor,
        state: dict[str, Any],
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qctx = self.quant_ctx(quant_override)
        pos = int(state["pos"])
        emb_w = self._effective_emb_weight(qctx)
        h = F.embedding(tok_step, emb_w)
        cos, sin = self._get_rope(max(pos + 2, self.cfg.seq_len), tok_step.device)

        win = state["tok_window"]
        win = torch.cat([win[:, 1:], tok_step], dim=1) if win.shape[1] > 1 else tok_step.clone()
        state["tok_window"] = win

        if self.g6p_cfg.use_mhc:
            n = self.g6p_cfg.mhc_streams
            cur = h.unsqueeze(-2).expand(tok_step.shape[0], 1, n, self.cfg.dim).contiguous()
        else:
            cur = h

        v_local_0_step: torch.Tensor | None = None
        v_global_0_step: torch.Tensor | None = None
        first_g_cache = state["layer_caches"][self.first_global_layer] if self.first_global_layer is not None else None

        for l, blk in enumerate(self.blocks):
            key = str(l)
            if engram_enabled and key in self.engram_modules:
                if self.g6p_cfg.use_mhc:
                    h_mean = cur.mean(dim=-2)
                    h_eng, new_buf = self.engram_modules[key].forward_step(h_mean, win, state["engram_conv"][key], qctx)
                    state["engram_conv"][key] = new_buf
                    cur = cur + (h_eng - h_mean).unsqueeze(-2)
                else:
                    cur, new_buf = self.engram_modules[key].forward_step(cur, win, state["engram_conv"][key], qctx)
                    state["engram_conv"][key] = new_buf
            v_ref_step = v_global_0_step if blk.is_global else v_local_0_step
            cur, v_first = blk.forward_step(
                cur, pos, cos, sin, state["layer_caches"][l], qctx,
                v_ref_step=v_ref_step,
                shared_global_v_cache=first_g_cache if blk.attn.share_v_from_first_global else None,
            )
            if v_first is not None:
                if blk.is_global:
                    v_global_0_step = v_first
                else:
                    v_local_0_step = v_first

        state["pos"] = pos + 1
        h_out = cur.mean(dim=-2) if self.g6p_cfg.use_mhc else cur
        h_out = self.final_norm(h_out)
        h_head = quantize_a8_per_token(h_out) if qctx["mode"] == "w4a8" else h_out
        logits = F.linear(h_head, emb_w)
        if return_hidden:
            return logits, h_out, emb_w
        return logits


# ---------------------------------------------------------------------------
# 3. Exact Accounting, Verification & CPU Decode Benchmark Helpers
# ---------------------------------------------------------------------------

def compute_gate6p_accounting(
    cfg: Gate6PConfig,
    seq_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
) -> dict[str, Any]:
    b = cfg.base
    D, L, H, Hkv, Dh = b.dim, b.layers, b.heads, b.kv_heads, b.head_dim
    n_global = len(b.global_layers) if b.arch == "hybrid_swa_nope" else L
    n_local = L - n_global

    n_global_k = n_global
    n_global_v = 1 if (cfg.use_svformer_kv and n_global > 0) else n_global

    canon_buf_bytes = 0
    k_m1 = cfg.canon_kernel - 1
    for i in range(L):
        is_g = (b.arch == "dense") or (i in b.global_layers)
        is_gdn2 = cfg.use_gdn2_local and not is_g
        is_shared_v = cfg.use_svformer_kv and is_g and (i != b.global_layers[0])
        ch = 0
        if is_g and cfg.use_canon_global_abcd:
            ch += D + (H * Dh) + (Hkv * Dh) + (0 if is_shared_v else (Hkv * Dh)) + D + b.mlp_hidden
        elif not is_g:
            if not is_gdn2 and cfg.use_canon_local_ab:
                ch += D + (H * Dh) + (Hkv * Dh) + (Hkv * Dh)
            elif is_gdn2 and cfg.use_canon_local_ab:
                ch += D
            if cfg.use_canon_local_cd:
                ch += D + b.mlp_hidden
        canon_buf_bytes += k_m1 * ch * 2

    gdn2_state_bytes = 0
    if cfg.use_gdn2_local:
        per_l_S = cfg.gdn2_heads * cfg.gdn2_head_dim * cfg.gdn2_head_dim * 2
        per_l_conv = 3 * (cfg.gdn2_heads * cfg.gdn2_head_dim) * (cfg.gdn2_conv_kernel - 1) * 2
        gdn2_state_bytes = n_local * (per_l_S + per_l_conv)

    eng_state = len(b.engram_layers) * D * (b.engram_conv_kernel - 1) * 2 if b.use_engram else 0

    kv_by_T: dict[str, Any] = {}
    for T in seq_lens:
        global_kv = (n_global_k + n_global_v) * Hkv * T * Dh * 2
        local_kv = 0 if cfg.use_gdn2_local else (n_local * 2 * Hkv * min(T, b.swa_window) * Dh * 2)
        tot_b = global_kv + local_kv + gdn2_state_bytes + eng_state + canon_buf_bytes
        kv_by_T[f"T{T}"] = {
            "global_kv_bytes": int(global_kv),
            "local_kv_bytes": int(local_kv),
            "gdn2_state_bytes": int(gdn2_state_bytes),
            "engram_conv_bytes": int(eng_state),
            "canon_buf_bytes": int(canon_buf_bytes),
            "total_fp16_bytes": int(tot_b),
            "total_fp16_mib": round(tot_b / 1048576.0, 4),
        }
    return {
        "n_global_layers": n_global,
        "n_local_layers": n_local,
        "n_global_k_caches": n_global_k,
        "n_global_v_caches": n_global_v,
        "mhc_streams": cfg.mhc_streams if cfg.use_mhc else 1,
        "kv_state_by_T": kv_by_T,
    }


def measure_live_cache_fp16_bytes_6p(model: Gate6PLM, seq_len: int) -> int:
    st = model.init_decode_state(1, max_len=seq_len, device=torch.device("cpu"), dtype=torch.float16)
    tot = 0
    for lc in st["layer_caches"]:
        for key in (
            "k", "v", "canon_a", "canon_b_q", "canon_b_k", "canon_b_v", "canon_c", "canon_d",
            "gdn2_S", "gdn2_q_conv", "gdn2_k_conv", "gdn2_v_conv",
        ):
            t = lc.get(key)
            if isinstance(t, torch.Tensor):
                tot += t.numel() * t.element_size()
    for t in st["engram_conv"].values():
        if isinstance(t, torch.Tensor):
            tot += t.numel() * t.element_size()
    return int(tot)


@torch.no_grad()
def verify_mhc_invariants_6p(
    model: Gate6PLM,
    device: torch.device,
    seq_len: int = 32,
    seed: int = 202695,
) -> dict[str, Any]:
    """Verify exact DeepSeek mHC Birkhoff-polytope invariants across EVERY sublayer of a live model:
      - `max(|row_sum(H_res) - 1|, |col_sum(H_res) - 1|) < 1e-6`
      - `||H_res||_2 <= 1.0 + 1e-5`
      - `H_pre >= 0`, `H_post >= 0`, `H_res >= 0`
    """
    assert model.g6p_cfg.use_mhc, "Model does not use mHC!"
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(1, model.cfg.vocab_size, (2, seq_len), generator=g).to(device)
    qctx = model.quant_ctx("none")
    emb_w = model._effective_emb_weight(qctx)
    h = F.embedding(x, emb_w)
    cos, sin = model._get_rope(seq_len, device)
    n = model.g6p_cfg.mhc_streams
    cur = h.unsqueeze(-2).expand(2, seq_len, n, model.cfg.dim).contiguous()

    max_row_err = 0.0
    max_col_err = 0.0
    max_spec_norm = 0.0
    min_h_pre = float("inf")
    min_h_post = float("inf")
    min_h_res = float("inf")
    n_checked = 0

    v_local_0 = None
    v_global_0 = None
    for l, blk in enumerate(model.blocks):
        key = str(l)
        if key in model.engram_modules:
            hm = cur.mean(dim=-2)
            he = model.engram_modules[key](hm, x, qctx, return_gate=False, continuous_mask=None)
            cur = cur + (he - hm).unsqueeze(-2)
        assert blk.mhc_attn is not None and blk.mhc_mlp is not None

        for mhc_mod, is_attn in ((blk.mhc_attn, True), (blk.mhc_mlp, False)):
            hp, ho, hr = mhc_mod.compute_mappings(cur, qctx)
            row_err = float((hr.sum(dim=-1) - 1.0).abs().max().item())
            col_err = float((hr.sum(dim=-2) - 1.0).abs().max().item())
            svals = torch.linalg.svdvals(hr.cpu().float())
            spec = float(svals.max().item())
            max_row_err = max(max_row_err, row_err)
            max_col_err = max(max_col_err, col_err)
            max_spec_norm = max(max_spec_norm, spec)
            min_h_pre = min(min_h_pre, float(hp.min().item()))
            min_h_post = min(min_h_post, float(ho.min().item()))
            min_h_res = min(min_h_res, float(hr.min().item()))
            n_checked += 1

            h_in = mhc_mod.aggregate_input(cur, hp)
            if is_attn:
                v_ref = v_global_0 if blk.is_global else v_local_0
                y_sub, v_first = blk._run_attn_sublayer(h_in, cos, sin, qctx, v_ref=v_ref)
                if v_first is not None:
                    if blk.is_global:
                        v_global_0 = v_first
                    else:
                        v_local_0 = v_first
            else:
                y_sub = blk._run_mlp_sublayer(h_in, qctx)
            cur = mhc_mod.combine_output(cur, y_sub, ho, hr)

    if was_training:
        model.train()
    ok = bool(
        max_row_err < 1e-6
        and max_col_err < 1e-6
        and max_spec_norm <= 1.0 + 1e-5
        and min_h_pre >= 0.0
        and min_h_post >= 0.0
        and min_h_res >= 0.0
    )
    return {
        "n_mhc_sublayers_checked": n_checked,
        "max_row_sum_err": float(f"{max_row_err:.3e}"),
        "max_col_sum_err": float(f"{max_col_err:.3e}"),
        "max_spectral_norm": round(max_spec_norm, 7),
        "min_H_pre": round(min_h_pre, 6),
        "min_H_post": round(min_h_post, 6),
        "min_H_res": float(f"{min_h_res:.3e}"),
        "pass": ok,
    }


@torch.no_grad()
def verify_gate6p_causality_and_parity(
    model: Gate6PLM,
    device: torch.device,
    seq_len: int = 128,
    seed: int = 202691,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    V = model.cfg.vocab_size
    x = torch.randint(1, V, (2, seq_len), generator=g).to(device)
    cut = seq_len // 2
    x_mod = x.clone()
    x_mod[:, cut:] = (x_mod[:, cut:] + 41) % (V - 1) + 1

    lg_a = model(x)
    lg_b = model(x_mod)
    causal_leak = float((lg_a[:, :cut] - lg_b[:, :cut]).abs().max().item())

    x1 = x[:1]
    st = model.init_decode_state(1, max_len=seq_len + 8, device=device, dtype=torch.float32)
    step_out = [model.forward_decode_step(x1[:, t : t + 1], st) for t in range(seq_len)]
    lg_step = torch.cat(step_out, dim=1)
    parity_max = float((lg_a[:1] - lg_step).abs().max().item())
    parity_mean = float((lg_a[:1] - lg_step).abs().mean().item())

    if was_training:
        model.train()
    return {
        "seq_len_tested": seq_len,
        "cut_pos": cut,
        "causal_leak_max_diff": causal_leak,
        "recurrent_vs_parallel_max_diff": round(parity_max, 8),
        "recurrent_vs_parallel_mean_diff": round(parity_mean, 8),
        "pass": bool(causal_leak < 1e-6 and parity_max < 1e-4),
    }


@torch.no_grad()
def benchmark_gate6p_cpu_decode(
    model: Gate6PLM,
    context_lens: tuple[int, ...] = (512, 2048, 4096, 8192),
    thread_counts: tuple[int, ...] = (1, 4),
    decode_steps: int = 12,
    warmup_steps: int = 3,
    repeats: int = 3,
) -> dict[str, Any]:
    orig_threads = torch.get_num_threads()
    m_cpu = model.to("cpu").eval()
    V = m_cpu.cfg.vocab_size
    g = torch.Generator(device="cpu").manual_seed(202668)
    out: dict[str, Any] = {}

    for nt in thread_counts:
        torch.set_num_threads(nt)
        t_rec: dict[str, Any] = {}
        for ctx_len in context_lens:
            rep_ms: list[float] = []
            for _ in range(repeats):
                st = m_cpu.init_decode_state(1, max_len=ctx_len + warmup_steps + decode_steps + 4, device=torch.device("cpu"), dtype=torch.float32)
                for lc in st["layer_caches"]:
                    cap = int(lc["cap"])
                    if lc["k"] is not None:
                        fill = min(cap, ctx_len)
                        lc["k"][:, :, :fill, :].normal_(0.0, 0.1, generator=g)
                        if lc["v"] is not None:
                            lc["v"][:, :, :fill, :].normal_(0.0, 0.1, generator=g)
                        lc["len"] = fill
                    if "gdn2_S" in lc:
                        lc["gdn2_S"].normal_(0.0, 0.05, generator=g)
                st["pos"] = ctx_len
                tok = torch.randint(1, V, (1, 1), generator=g)
                for _ in range(warmup_steps):
                    lg = m_cpu.forward_decode_step(tok, st)
                    tok = lg[:, -1:, :].argmax(dim=-1)
                t0 = time.perf_counter()
                for _ in range(decode_steps):
                    lg = m_cpu.forward_decode_step(tok, st)
                    tok = lg[:, -1:, :].argmax(dim=-1)
                rep_ms.append((time.perf_counter() - t0) * 1000.0 / decode_steps)
            med = float(statistics.median(rep_ms))
            t_rec[f"T{ctx_len}"] = {
                "median_ms_per_tok": round(med, 3),
                "median_tok_per_s": round(1000.0 / max(1e-9, med), 2),
                "all_repeats_ms": [round(x, 3) for x in rep_ms],
            }
        out[f"threads_{nt}"] = t_rec
    torch.set_num_threads(orig_threads)
    return out
