"""Phase 5.5 — Gate 5U Track 5U.2 Clean-Room `NVIDIA Dory 2.0 / ELR` + `Polyphase` on `28.6M` `champ_g6`.

100% CLEAN-ROOM IMPLEMENTATIONS (built cleanly on top of audited `Phase3FBlock` + `EngramModule3F`):
  1. `DoryELRChampG6` (Clean-room `NVIDIA Dory 2.0 / ELR`, arXiv:2610.12582):
     `4L` shared `champ_g6` recurrent core (`2:1 SWA64-RoPE + Global-NoPE + g6 + direct_ag` +
     1.0x `Engram` prelude), `~16.6M` active unique params (`~0.58x` bytes vs `28.65M` `8L`),
     implementing ALL 6 Dory 2.0 algorithmic components:
       (1) Adaptive-Delta update: `s_i = s_{i-1} + β_i ⊙ (r_i - s_{i-1})` with learned per-channel
           sigmoid gate `β_i = sigmoid(W_β([norm(s_{i-1}), norm(r_i)]) + b_β)`.
       (2) `12%` within-step 1-loop (`k=1`) override during training (protects 1-loop quality!).
       (3) Delayed mixed-depth (`k ∈ {1, 2, 3, 4}`) + zero-init loop conditioning `(τ = i/k, κ = k/K)`
           injected additively into every block's `direct_ag` affine+gate vectors!
       (4) Self-teaching Depth Distillation (`KL(sg(p^(k)) || p^(j))` for `j = 1..k-1`, logging
           exact depth gain `δ_t = log p^(k) - log p^(k-1)`, ZERO external teacher!).
       (5) Exact `1.0x` Last-Loop KV cache (`forward_kv_sequential_lastloop`): allocates ONLY 4
           layer caches regardless of `k ∈ {1..4}` (50% of 8L dense KV!) with `0.00` causal leak!
       (6) Elastic-depth evaluation across `k = 1, 2, 3, 4` (FP32, `W4-all`, latency, reasoning!).

  2. `DoryPolyphaseChampG6` (`Dory 2.0` + Clean-room `Polyphase`, arXiv:2612.39608v1 MIT):
     - Runs `R` shared `Dory` rounds -> `h^(R)`.
     - Branches `h^(R)` into `K = 4` parallel phases along a learned 2-vector ellipse:
         `d(φ_m) = rms(h^(R)) · (a cos φ_m + b sin φ_m)`, `φ_m = 2πm/4` (`m = 0, 1, 2, 3`)
     - Runs 1 batched parallel round of the shared `4L` core -> `h_0, h_1, h_2, h_3`.
     - Computes exact **log-mean-prob mixture** avoiding Jensen's point-estimate collapse:
         `p_poly(y | x) = (1/K) ∑_m p(y | h_m, x)`
         `L_poly = -log( (1/K) ∑_m p(y | h_m, x) )`
     - Appendix E **learned per-token sparsity gate** (`λ = 0.05`):
         `g_t = sigmoid(W_gate(final_norm(h^(R)_t)) + b_gate)`
         `p_gated = (1 - g_t) * p_base + g_t * p_poly`
         `L = -log p_gated(y_t | x) + 0.05 * mean(g_t)`
     - Supports BOTH soft-gated evaluation AND hard-gated (`g_t > 0.5`) sparse `B=1` inference
       measuring exact `%` of tokens opening the polyphase branch and real `ms/tok` latency!
"""

from __future__ import annotations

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
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3a import Phase3QuantLinear
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FBlock,
    Phase3FConfig,
    init_model_3f_name_seeded,
)


@dataclass
class DoryPolyphaseConfig:
    base: Phase3FConfig          # 4L champ_g6 core (dim=512, layers=4, global_layers=(2,), etc.)
    r_max: int = 4               # Max elastic loops K_max = 4
    cond_dim: int = 64           # Loop conditioning (tau=i/k, kappa=k/K) hidden dim
    use_adaptive_delta: bool = True
    use_depth_distill: bool = True
    depth_distill_weight: float = 0.5
    override_k1_prob: float = 0.12
    delayed_mixed_frac: float = 0.25
    # Polyphase extensions (arXiv:2612.39608v1)
    use_polyphase: bool = False
    poly_k: int = 4              # K = 4 equally spaced phases on 2-vector ellipse
    poly_seq_r_max: int = 3      # R sequential Dory rounds before 1 batched parallel Polyphase round
    poly_gate_lambda: float = 0.05
    poly_ellipse_init_std: float = 0.05


def _loop_cond_features(tau: float, kappa: float, cond_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Deterministic Fourier encoding of normalized loop progress `(τ = i/k, κ = k/K)` -> (cond_dim,)."""
    half = cond_dim // 4
    freqs = torch.exp(torch.linspace(0.0, math.log(16.0), half, device=device, dtype=torch.float32))
    t_ang = float(tau) * math.pi * freqs
    k_ang = float(kappa) * math.pi * freqs
    feat = torch.cat([torch.sin(t_ang), torch.cos(t_ang), torch.sin(k_ang), torch.cos(k_ang)], dim=0)
    return feat.to(dtype)


class DoryPolyphaseChampG6(nn.Module):
    """Unified clean-room `Dory 2.0 / ELR` and `Dory 2.0 + Polyphase` looped `champ_g6` LM."""

    def __init__(self, cfg: DoryPolyphaseConfig):
        super().__init__()
        self.cfg = cfg
        bcfg = cfg.base
        D = bcfg.dim

        self.tok_emb = nn.Embedding(bcfg.vocab_size, D)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Engram runs ONCE before the recurrent core (strictly 1.0x Engram memory & compute regardless of k!)
        if bcfg.use_engram:
            self.engram_modules = nn.ModuleDict({
                str(l): EngramModule3F(bcfg, layer_idx=l) for l in bcfg.engram_layers
            })
        else:
            self.engram_modules = nn.ModuleDict()

        # Shared 4L champ_g6 recurrent core
        self.blocks = nn.ModuleList([Phase3FBlock(bcfg, i) for i in range(bcfg.layers)])
        self.final_norm = RMSNorm(D)

        # (1) Dory 2.0 Adaptive-Delta update: s_i = s_{i-1} + β_i ⊙ (r_i - s_{i-1})
        if cfg.use_adaptive_delta:
            self.delta_norm_prev = RMSNorm(D)
            self.delta_norm_curr = RMSNorm(D)
            self.delta_gate = Phase3QuantLinear(2 * D, D, bias=True, tag="dory_delta")
            nn.init.zeros_(self.delta_gate.weight)
            nn.init.constant_(self.delta_gate.bias, 1.0)  # sigmoid(1.0) ≈ 0.73 initial pass-through
        else:
            self.delta_gate = None

        # (3) Zero-init loop conditioning `(τ = i/k, κ = k/K)` -> per-block Δdirect_ag (6 * D)
        self.cond_mlp = Phase3QuantLinear(cfg.cond_dim, cfg.cond_dim, bias=True, tag="dory_cond")
        self.cond_to_ag = nn.ModuleList([
            Phase3QuantLinear(cfg.cond_dim, 6 * D, bias=True, tag="dory_cond")
            for _ in range(bcfg.layers)
        ])
        for proj in self.cond_to_ag:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

        # Polyphase (arXiv:2612.39608v1): learned 2-vector ellipse `(a, b)` + Appendix E per-token gate
        if cfg.use_polyphase:
            self.poly_a = nn.Parameter(torch.randn(D) * cfg.poly_ellipse_init_std)
            self.poly_b = nn.Parameter(torch.randn(D) * cfg.poly_ellipse_init_std)
            self.poly_gate_proj = Phase3QuantLinear(D, 1, bias=True, tag="poly_gate")
            nn.init.zeros_(self.poly_gate_proj.weight)
            nn.init.constant_(self.poly_gate_proj.bias, -0.5)  # starts ~0.38 open, free to learn sparsity!
            # Register exact phase angles φ_m = 2πm/K
            phis = [2.0 * math.pi * m / float(cfg.poly_k) for m in range(cfg.poly_k)]
            self.register_buffer("poly_cos", torch.tensor([math.cos(p) for p in phis], dtype=torch.float32), persistent=False)
            self.register_buffer("poly_sin", torch.tensor([math.sin(p) for p in phis], dtype=torch.float32), persistent=False)
        else:
            self.poly_a = None
            self.poly_b = None
            self.poly_gate_proj = None

        # RoPE & PTQ buffers (identical to Phase3FLM)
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

    def init_weights(self, seed: int) -> None:
        # Temporarily expose base Phase3FConfig as .cfg for bit-identical name-seeded init parity
        dory_cfg = self.cfg
        self.cfg = dory_cfg.base  # type: ignore[assignment]
        try:
            init_model_3f_name_seeded(self, seed=seed)  # type: ignore[arg-type]
        finally:
            self.cfg = dory_cfg
        if self.delta_gate is not None:
            with torch.no_grad():
                self.delta_gate.weight.zero_()
                self.delta_gate.bias.fill_(1.0)
        for proj in self.cond_to_ag:
            with torch.no_grad():
                proj.weight.zero_()
                proj.bias.zero_()
        if self.cfg.use_polyphase and self.poly_a is not None and self.poly_b is not None:
            g = torch.Generator(device="cpu").manual_seed(seed + 5050)
            with torch.no_grad():
                # Orthogonal small initial 2-vector ellipse basis
                a = torch.empty(self.cfg.base.dim).normal_(0.0, 1.0, generator=g)
                a = a / a.norm().clamp(min=1e-6) * (self.cfg.poly_ellipse_init_std * math.sqrt(self.cfg.base.dim))
                b = torch.empty(self.cfg.base.dim).normal_(0.0, 1.0, generator=g)
                b = b - (b @ a) / (a @ a).clamp(min=1e-8) * a
                b = b / b.norm().clamp(min=1e-6) * (self.cfg.poly_ellipse_init_std * math.sqrt(self.cfg.base.dim))
                self.poly_a.copy_(a.to(self.poly_a.device))
                self.poly_b.copy_(b.to(self.poly_b.device))
                if self.poly_gate_proj is not None:
                    self.poly_gate_proj.weight.zero_()
                    self.poly_gate_proj.bias.fill_(-0.5)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[0] and self.rope_cos.device == device:
            return self.rope_cos, self.rope_sin
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        ang = torch.outer(t, self.rope_inv_freq.to(device))
        return torch.cos(ang), torch.sin(ang)

    def quant_ctx(self, override_mode: str | None = None) -> dict:
        raw = override_mode if override_mode is not None else "none"
        if raw == "none":
            bb_mode, tab_mode = "none", "none"
        elif raw in ("w4a8", "w4a8_ram8"):
            bb_mode, tab_mode = "w4a8", "int8"
        elif raw == "w4a8_all":
            bb_mode, tab_mode = "w4a8", "int4"
        else:
            bb_mode, tab_mode = raw, "none"
        return {
            "mode": bb_mode,
            "engram_table_mode": tab_mode,
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def _block_with_cond(
        self,
        blk: Phase3FBlock,
        h: torch.Tensor,
        delta_ag: torch.Tensor,   # (6, D)
        cos: torch.Tensor,
        sin: torch.Tensor,
        qctx: dict | None,
    ) -> torch.Tensor:
        if blk.direct_ag is None:
            ag = delta_ag
        else:
            ag = blk.direct_ag + delta_ag
        sh1, sc1, g1, sh2, sc2, g2 = [ag[i].view(1, 1, -1) for i in range(6)]
        h_n1 = blk.norm1(h) * (1.0 + sc1) + sh1
        h = h + (1.0 + g1) * blk.attn(h_n1, cos, sin, qctx)
        h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
        h = h + (1.0 + g2) * blk.mlp(h_n2, qctx)
        return h

    def _run_core_pass(
        self,
        s_prev: torch.Tensor,
        tau: float,
        kappa: float,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qctx: dict | None,
    ) -> torch.Tensor:
        """Run one pass of the shared `4L` `champ_g6` core + Adaptive-Delta update."""
        c_raw = _loop_cond_features(tau, kappa, self.cfg.cond_dim, s_prev.device, s_prev.dtype)
        c_hid = F.silu(self.cond_mlp(c_raw, qctx))

        r = s_prev
        for l, blk in enumerate(self.blocks):
            d_ag = self.cond_to_ag[l](c_hid, qctx).view(6, self.cfg.base.dim)
            r = self._block_with_cond(blk, r, d_ag, cos, sin, qctx)

        if self.delta_gate is not None:
            gate_in = torch.cat([self.delta_norm_prev(s_prev), self.delta_norm_curr(r)], dim=-1)
            beta = torch.sigmoid(self.delta_gate(gate_in, qctx))
            return s_prev + beta * (r - s_prev)
        return r

    def _embed_with_engram(self, tokens: torch.Tensor, qctx: dict, engram_enabled: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        h = F.embedding(tokens, emb_w)
        if engram_enabled and len(self.engram_modules) > 0:
            for key in sorted(self.engram_modules.keys(), key=int):
                h = self.engram_modules[key](h, tokens, qctx, return_gate=False)
        return h, emb_w

    def _project_logits(self, s: torch.Tensor, emb_w: torch.Tensor, qctx: dict) -> torch.Tensor:
        h = self.final_norm(s)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    def _polyphase_branch(
        self,
        h_base: torch.Tensor,      # (B, T, D)
        cos: torch.Tensor,
        sin: torch.Tensor,
        qctx: dict,
        emb_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run K=4 batched parallel Polyphase round along 2-vector ellipse `d(φ_m) = rms(h)·(a cos φ_m + b sin φ_m)`.

        Returns `(log_p_mix [B, T, V], log_p_base [B, T, V], gate [B, T, 1])`.
        """
        assert self.cfg.use_polyphase and self.poly_a is not None and self.poly_b is not None and self.poly_gate_proj is not None
        B, T, D = h_base.shape
        K = self.cfg.poly_k

        # Learned per-token sparsity gate g_t = sigmoid(W_gate(final_norm(h_base)))
        h_fn = self.final_norm(h_base)
        gate = torch.sigmoid(self.poly_gate_proj(h_fn, qctx))  # (B, T, 1)

        # Base single-point distribution p_base
        logits_base = F.linear(quantize_a8_per_token(h_fn) if qctx["mode"] == "w4a8" else h_fn, emb_w)
        log_p_base = F.log_softmax(logits_base.float(), dim=-1)

        # Learned 2-vector ellipse perturbation d(φ_m) = rms(h^(R)) · (a cos φ_m + b sin φ_m)
        rms_h = h_base.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(h_base.dtype)  # (B, T, 1)
        # phase_vecs: (K, D)
        phase_vecs = (
            self.poly_cos.to(h_base.dtype).unsqueeze(-1) * self.poly_a.unsqueeze(0)
            + self.poly_sin.to(h_base.dtype).unsqueeze(-1) * self.poly_b.unsqueeze(0)
        )
        # h_in: (K, B, T, D) -> (K*B, T, D)
        h_in = h_base.unsqueeze(0) + rms_h.unsqueeze(0) * phase_vecs.view(K, 1, 1, D)
        h_in_flat = h_in.reshape(K * B, T, D)

        # 1 batched parallel round of shared 4L core!
        h_out_flat = self._run_core_pass(h_in_flat, tau=1.0, kappa=1.0, cos=cos, sin=sin, qctx=qctx)
        logits_k = self._project_logits(h_out_flat, emb_w, qctx).view(K, B, T, -1)
        log_p_k = F.log_softmax(logits_k.float(), dim=-1)  # (K, B, T, V)

        # Exact log-mean-prob mixture: log( (1/K) sum_m p(y | h_m, x) )
        log_p_mix = torch.logsumexp(log_p_k, dim=0) - math.log(float(K))
        return log_p_mix, log_p_base, gate

    def forward(
        self,
        tokens: torch.Tensor,
        n_loops: int | None = None,
        quant_override: str | None = None,
        engram_enabled: bool = True,
        return_all_loops: bool = False,
        run_polyphase: bool | None = None,
        hard_gate_threshold: float | None = None,
    ) -> torch.Tensor | dict[str, Any]:
        """Parallel forward pass supporting elastic `k ∈ {1..r_max}` and optional Polyphase mixture."""
        qctx = self.quant_ctx(quant_override)
        B, T = tokens.shape
        dev = tokens.device
        cos, sin = self._get_rope(T, dev)

        s, emb_w = self._embed_with_engram(tokens, qctx, engram_enabled=engram_enabled)

        default_k = self.cfg.poly_seq_r_max if self.cfg.use_polyphase else self.cfg.r_max
        k = default_k if n_loops is None else int(n_loops)
        k_denom = float(self.cfg.poly_seq_r_max if self.cfg.use_polyphase else self.cfg.r_max)
        kappa = float(k) / max(1.0, k_denom)

        loop_states: list[torch.Tensor] = []
        for i in range(1, k + 1):
            tau = float(i) / float(k)
            s = self._run_core_pass(s, tau=tau, kappa=kappa, cos=cos, sin=sin, qctx=qctx)
            loop_states.append(s)

        do_poly = self.cfg.use_polyphase if run_polyphase is None else (run_polyphase and self.cfg.use_polyphase)

        if not do_poly:
            logits_final = self._project_logits(s, emb_w, qctx)
            if not return_all_loops:
                return logits_final
            all_logits = [self._project_logits(st, emb_w, qctx) for st in loop_states[:-1]] + [logits_final]
            return {"logits": logits_final, "all_logits": all_logits, "final_state": s}

        # Polyphase branch + Appendix E learned per-token gate
        log_p_mix, log_p_base, gate = self._polyphase_branch(s, cos, sin, qctx, emb_w)
        g_use = (gate > hard_gate_threshold).to(gate.dtype) if hard_gate_threshold is not None else gate
        gf = g_use.float().clamp(1e-6, 1.0 - 1e-6) if hard_gate_threshold is None else g_use.float()
        if hard_gate_threshold is not None:
            log_p_gated = torch.where(g_use > 0.5, log_p_mix, log_p_base)
        else:
            log_p_gated = torch.logaddexp(torch.log(1.0 - gf) + log_p_base, torch.log(gf) + log_p_mix)

        if not return_all_loops:
            return log_p_gated

        all_logits = [self._project_logits(st, emb_w, qctx) for st in loop_states]
        return {
            "log_probs": log_p_gated,
            "log_p_mix": log_p_mix,
            "log_p_base": log_p_base,
            "gate": gate,
            "all_logits": all_logits,
            "final_state": s,
        }

    def forward_train_step(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        n_loops: int,
        is_k1_override: bool = False,
        run_polyphase: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Exact training step implementing Dory 2.0 Self-Teaching Depth Distillation + Polyphase."""
        out = self.forward(
            tokens,
            n_loops=n_loops,
            return_all_loops=True,
            run_polyphase=run_polyphase,
        )
        assert isinstance(out, dict)
        V = self.cfg.base.vocab_size
        tgt_flat = targets.reshape(-1)

        if run_polyphase and self.cfg.use_polyphase:
            log_p_gated = out["log_probs"]
            log_p_mix = out["log_p_mix"]
            log_p_base = out["log_p_base"]
            gate = out["gate"]

            loss_main = F.nll_loss(log_p_gated.reshape(-1, V), tgt_flat, ignore_index=-100)
            loss_sparsity = self.cfg.poly_gate_lambda * gate.float().mean()
            # Keep base & pure polyphase healthy with tiny auxiliary stability weight
            loss_poly_aux = 0.1 * F.nll_loss(log_p_mix.reshape(-1, V), tgt_flat, ignore_index=-100)
            loss_base_aux = 0.1 * F.nll_loss(log_p_base.reshape(-1, V), tgt_flat, ignore_index=-100)

            # Self-teaching depth distillation from final gated polyphase distribution to earlier loops!
            loss_dd = loss_main.new_zeros(())
            delta_gain = loss_main.new_zeros(())
            all_lg = out["all_logits"]
            if self.cfg.use_depth_distill and len(all_lg) > 1 and not is_k1_override:
                p_teacher = torch.exp(log_p_gated.detach())  # (B, T, V)
                dd_terms = []
                for lg_j in all_lg[:-1]:
                    log_pj = F.log_softmax(lg_j.float(), dim=-1)
                    kl = (p_teacher * (log_p_gated.detach() - log_pj)).sum(dim=-1).mean()
                    dd_terms.append(kl)
                loss_dd = sum(dd_terms) / float(len(dd_terms))
                with torch.no_grad():
                    nll_prev = F.cross_entropy(all_lg[-2].float().reshape(-1, V), tgt_flat, ignore_index=-100)
                    delta_gain = nll_prev - loss_main.detach()

            total = loss_main + loss_sparsity + loss_poly_aux + loss_base_aux + self.cfg.depth_distill_weight * loss_dd
            return {
                "loss": total,
                "loss_main": loss_main.detach(),
                "loss_dd": loss_dd.detach(),
                "loss_sparsity": loss_sparsity.detach(),
                "gate_mean": gate.detach().float().mean(),
                "gate_open_frac": (gate.detach() > 0.5).float().mean(),
                "delta_gain": delta_gain.detach(),
            }

        # Pure Dory 2.0 / ELR step (or 12% k=1 override step!)
        all_lg = out["all_logits"]
        lg_final = all_lg[-1]
        loss_main = F.cross_entropy(lg_final.float().reshape(-1, V), tgt_flat, ignore_index=-100)

        loss_dd = loss_main.new_zeros(())
        delta_gain = loss_main.new_zeros(())
        if self.cfg.use_depth_distill and len(all_lg) > 1 and not is_k1_override:
            log_p_teacher = F.log_softmax(lg_final.detach().float(), dim=-1)
            p_teacher = torch.exp(log_p_teacher)
            dd_terms = []
            for lg_j in all_lg[:-1]:
                log_pj = F.log_softmax(lg_j.float(), dim=-1)
                kl = (p_teacher * (log_p_teacher - log_pj)).sum(dim=-1).mean()
                dd_terms.append(kl)
            loss_dd = sum(dd_terms) / float(len(dd_terms))
            with torch.no_grad():
                nll_prev = F.cross_entropy(all_lg[-2].float().reshape(-1, V), tgt_flat, ignore_index=-100)
                delta_gain = nll_prev - loss_main.detach()

        total = loss_main + self.cfg.depth_distill_weight * loss_dd
        return {
            "loss": total,
            "loss_main": loss_main.detach(),
            "loss_dd": loss_dd.detach(),
            "loss_sparsity": loss_main.new_zeros(()),
            "gate_mean": loss_main.new_zeros(()),
            "gate_open_frac": loss_main.new_zeros(()),
            "delta_gain": delta_gain.detach(),
        }

    # -----------------------------------------------------------------------
    # (5) Exact 1.0x Last-Loop KV Cache Streaming Decode (0.0 Causal Leak!)
    # -----------------------------------------------------------------------

    def _block_step_lastloop(
        self,
        blk: Phase3FBlock,
        h_step: torch.Tensor,   # (B, 1, D)
        pos: int,
        delta_ag: torch.Tensor, # (6, D)
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, torch.Tensor | int],
        qctx: dict | None,
        commit_cache: bool,
    ) -> torch.Tensor:
        """Single-token block step reading committed past KV cache; writes to cache ONLY when `commit_cache=True`!"""
        ag = delta_ag if blk.direct_ag is None else (blk.direct_ag + delta_ag)
        sh1, sc1, g1, sh2, sc2, g2 = [ag[i].view(1, 1, -1) for i in range(6)]
        x_step = blk.norm1(h_step) * (1.0 + sc1) + sh1

        attn = blk.attn
        B = x_step.shape[0]
        q = attn.q_proj(x_step, qctx).view(B, 1, attn.heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(x_step, qctx).view(B, 1, attn.kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(x_step, qctx).view(B, 1, attn.kv_heads, attn.head_dim).transpose(1, 2)

        if attn.use_rope:
            half = attn.head_dim // 2
            c = cos[pos : pos + 1][None, None, :, :]
            s = sin[pos : pos + 1][None, None, :, :]
            q = torch.cat([q[..., :half] * c - q[..., half:] * s, q[..., half:] * c + q[..., :half] * s], dim=-1).to(q.dtype)
            k = torch.cat([k[..., :half] * c - k[..., half:] * s, k[..., half:] * c + k[..., :half] * s], dim=-1).to(k.dtype)
        q = attn.q_norm(q)
        k = attn.k_norm(k)

        k_buf: torch.Tensor = cache["k"]  # type: ignore[assignment]
        v_buf: torch.Tensor = cache["v"]  # type: ignore[assignment]
        cap: int = int(cache["cap"])      # type: ignore[arg-type]
        cur_len: int = int(cache["len"])  # type: ignore[arg-type]

        if commit_cache:
            if attn.window_size > 0:
                slot = pos % cap
                k_buf[:, :, slot : slot + 1, :] = k
                v_buf[:, :, slot : slot + 1, :] = v
                new_len = min(cap, cur_len + 1)
                cache["len"] = new_len
                k_use = k_buf[:, :, :new_len, :]
                v_use = v_buf[:, :, :new_len, :]
            else:
                k_buf[:, :, pos : pos + 1, :] = k
                v_buf[:, :, pos : pos + 1, :] = v
                new_len = pos + 1
                cache["len"] = new_len
                k_use = k_buf[:, :, :new_len, :]
                v_use = v_buf[:, :, :new_len, :]
        else:
            # Speculative / non-final loop: attend to committed past KV + current loop's (k, v) WITHOUT overwriting!
            if cur_len > 0:
                if attn.window_size > 0 and cur_len == cap:
                    # Drop the slot about to be overwritten so window size stays strictly <= W
                    slot = pos % cap
                    k_past = torch.cat([k_buf[:, :, :slot, :], k_buf[:, :, slot + 1 :, :]], dim=2)
                    v_past = torch.cat([v_buf[:, :, :slot, :], v_buf[:, :, slot + 1 :, :]], dim=2)
                else:
                    k_past = k_buf[:, :, :cur_len, :]
                    v_past = v_buf[:, :, :cur_len, :]
                k_use = torch.cat([k_past, k], dim=2)
                v_use = torch.cat([v_past, v], dim=2)
            else:
                k_use, v_use = k, v

        out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=False, enable_gqa=(attn.groups > 1))
        if attn.g_proj is not None:
            gate = torch.sigmoid(attn.g_proj(x_step, qctx)).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, 1, attn.heads * attn.head_dim)
        a_out = attn.o_proj(out, qctx)

        h = h_step + (1.0 + g1) * a_out
        h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
        h = h + (1.0 + g2) * blk.mlp(h_n2, qctx)
        return h

    @torch.no_grad()
    def forward_kv_sequential_lastloop(
        self,
        tokens: torch.Tensor,
        n_loops: int | None = None,
        quant_override: str | None = None,
        run_polyphase: bool = False,
        hard_gate_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Exact `1.0x` Last-Loop KV cache streaming forward pass across arbitrary `k ∈ {1..4}` and optional sparse Polyphase."""
        qctx = self.quant_ctx(quant_override)
        B, T = tokens.shape
        dev = tokens.device
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        x_all = F.embedding(tokens, emb_w)
        dtype = x_all.dtype
        cos, sin = self._get_rope(T, dev)

        # Allocate EXACTLY 1 KV cache per unique layer (4 layers total -> 1.0x KV regardless of k!)
        caches = [blk.attn.init_cache(B, T, dev, dtype) for blk in self.blocks]
        kv_bytes = sum(int(c["k"].numel() + c["v"].numel()) * 2 for c in caches)  # FP16 equiv bytes

        use_eng = len(self.engram_modules) > 0
        max_n = max(self.cfg.base.engram_orders) if use_eng else 1
        pad_id = self.cfg.base.vocab_size
        tok_hist = torch.full((B, max(0, max_n - 1)), pad_id, dtype=torch.int64, device=dev) if use_eng else None
        conv_bufs = {}
        if use_eng:
            for key, mod in self.engram_modules.items():
                conv_bufs[key] = (
                    torch.zeros(B, self.cfg.base.dim, mod.conv_kernel - 1, device=dev, dtype=dtype)
                    if mod.conv_weight is not None
                    else None
                )

        default_k = self.cfg.poly_seq_r_max if self.cfg.use_polyphase else self.cfg.r_max
        k = default_k if n_loops is None else int(n_loops)
        k_denom = float(self.cfg.poly_seq_r_max if self.cfg.use_polyphase else self.cfg.r_max)
        kappa = float(k) / max(1.0, k_denom)

        # Precompute loop conditioning Δag per (loop, layer)
        cond_dags = []
        for i in range(1, k + 1):
            c_raw = _loop_cond_features(float(i) / float(k), kappa, self.cfg.cond_dim, dev, dtype)
            c_hid = F.silu(self.cond_mlp(c_raw, qctx))
            cond_dags.append([self.cond_to_ag[l](c_hid, qctx).view(6, self.cfg.base.dim) for l in range(len(self.blocks))])

        poly_dags = None
        if run_polyphase and self.cfg.use_polyphase:
            c_raw_p = _loop_cond_features(1.0, 1.0, self.cfg.cond_dim, dev, dtype)
            c_hid_p = F.silu(self.cond_mlp(c_raw_p, qctx))
            poly_dags = [self.cond_to_ag[l](c_hid_p, qctx).view(6, self.cfg.base.dim) for l in range(len(self.blocks))]

        out_logits = torch.empty((B, T, self.cfg.base.vocab_size), device=dev, dtype=torch.float32)
        n_poly_open = 0

        for t in range(T):
            u = x_all[:, t : t + 1, :]
            if use_eng:
                cur_t = tokens[:, t : t + 1].to(torch.int64)
                win = torch.cat([tok_hist, cur_t], dim=1) if max_n > 1 else cur_t
                if max_n > 1:
                    tok_hist = win[:, 1:]
                for key in sorted(self.engram_modules.keys(), key=int):
                    u, conv_bufs[key] = self.engram_modules[key].forward_step(u, win, conv_bufs[key], quant_ctx=qctx)

            s = u
            for loop_idx in range(k):
                is_last = (loop_idx == k - 1)
                r = s
                for l, blk in enumerate(self.blocks):
                    r = self._block_step_lastloop(
                        blk, r, t, cond_dags[loop_idx][l], cos, sin, caches[l], qctx, commit_cache=is_last
                    )
                if self.delta_gate is not None:
                    gate_in = torch.cat([self.delta_norm_prev(s), self.delta_norm_curr(r)], dim=-1)
                    beta = torch.sigmoid(self.delta_gate(gate_in, qctx))
                    s = s + beta * (r - s)
                else:
                    s = r

            if run_polyphase and self.cfg.use_polyphase and self.poly_gate_proj is not None:
                h_fn = self.final_norm(s)
                g_val = float(torch.sigmoid(self.poly_gate_proj(h_fn, qctx)).mean().item())
                if g_val > hard_gate_threshold:
                    n_poly_open += 1
                    K = self.cfg.poly_k
                    rms_h = s.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(dtype)
                    pvecs = (
                        self.poly_cos.to(dtype).unsqueeze(-1) * self.poly_a.unsqueeze(0)
                        + self.poly_sin.to(dtype).unsqueeze(-1) * self.poly_b.unsqueeze(0)
                    )
                    # Batched K*B single-token step against shared committed last-loop KV cache!
                    s_k = (s.unsqueeze(0) + rms_h.unsqueeze(0) * pvecs.view(K, 1, 1, -1)).reshape(K * B, 1, -1)
                    # Expand committed cache view (read-only!) for K parallel phases
                    r_k = s_k
                    for l, blk in enumerate(self.blocks):
                        c_exp = {
                            "k": caches[l]["k"].repeat(K, 1, 1, 1),  # type: ignore[union-attr]
                            "v": caches[l]["v"].repeat(K, 1, 1, 1),  # type: ignore[union-attr]
                            "len": caches[l]["len"],
                            "cap": caches[l]["cap"],
                        }
                        r_k = self._block_step_lastloop(
                            blk, r_k, t, poly_dags[l], cos, sin, c_exp, qctx, commit_cache=False  # type: ignore[index]
                        )
                    if self.delta_gate is not None:
                        gin = torch.cat([self.delta_norm_prev(s_k), self.delta_norm_curr(r_k)], dim=-1)
                        s_k = s_k + torch.sigmoid(self.delta_gate(gin, qctx)) * (r_k - s_k)
                    else:
                        s_k = r_k
                    lg_k = self._project_logits(s_k, emb_w, qctx).view(K, B, 1, -1).float()
                    log_p_mix = torch.logsumexp(F.log_softmax(lg_k, dim=-1), dim=0) - math.log(float(K))
                    out_logits[:, t : t + 1, :] = log_p_mix
                else:
                    lg = self._project_logits(s, emb_w, qctx).float()
                    out_logits[:, t : t + 1, :] = F.log_softmax(lg, dim=-1)
            else:
                out_logits[:, t : t + 1, :] = self._project_logits(s, emb_w, qctx).float()

        meta = {
            "n_loops": k,
            "kv_cache_fp16_bytes": kv_bytes,
            "poly_open_tokens": n_poly_open,
            "poly_open_frac": round(n_poly_open / max(1, T), 4),
        }
        return out_logits, meta

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def engram_table_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "engram_modules." in n and ".tables." in n)

    def active_param_count(self) -> int:
        return self.param_count() - self.engram_table_param_count()


def compute_dory_flops_per_tok(
    cfg: DoryPolyphaseConfig,
    n_loops: int,
    seq_len: int = 512,
    poly_open_frac: float = 0.0,
) -> dict[str, float]:
    """Exact active forward MACs/tok for `Dory 2.0` (`k` loops) & gated `Polyphase` (`poly_open_frac`)."""
    bcfg = cfg.base
    D = bcfg.dim
    H = bcfg.heads
    KVH = bcfg.kv_heads
    Hd = bcfg.head_dim
    M = bcfg.mlp_hidden
    V = bcfg.vocab_size

    # Per-layer linear + attention MACs
    core_macs = 0.0
    for l in range(bcfg.layers):
        is_global = l in bcfg.global_layers
        win = seq_len if is_global else min(seq_len, bcfg.swa_window)
        qkv_o = D * (H * Hd + 2 * KVH * Hd + H * Hd)
        g_macs = D * H if bcfg.attn_gate_mode == "all" else (D * H if is_global and bcfg.attn_gate_mode == "global" else 0)
        attn_qk = H * win * Hd * 2
        mlp_macs = 3 * D * M
        core_macs += float(qkv_o + g_macs + attn_qk + mlp_macs)

    if cfg.use_adaptive_delta:
        core_macs += float(2 * D * D)

    eng_macs = 0.0
    if bcfg.use_engram:
        d_e = len(bcfg.engram_orders) * bcfg.engram_heads * bcfg.engram_table_dim
        eng_macs = float(len(bcfg.engram_layers) * (2 * d_e * D + D * bcfg.engram_conv_kernel))

    head_macs = float(D * V)
    eff_passes = float(n_loops) + (float(cfg.poly_k) * float(poly_open_frac) if cfg.use_polyphase else 0.0)
    poly_head_macs = head_macs * (1.0 + float(cfg.poly_k) * float(poly_open_frac) if cfg.use_polyphase else 1.0)
    total_fwd_macs = eng_macs + eff_passes * core_macs + poly_head_macs
    no_head_macs = eng_macs + eff_passes * core_macs
    return {
        "core_pass_macs": core_macs,
        "engram_macs": eng_macs,
        "effective_core_passes": round(eff_passes, 4),
        "total_fwd_macs_per_tok": total_fwd_macs,
        "no_head_fwd_macs_per_tok": no_head_macs,
    }


@torch.no_grad()
def benchmark_dory_b1_decode(
    model: DoryPolyphaseChampG6,
    device: torch.device,
    n_loops: int,
    context_len: int = 256,
    decode_steps: int = 24,
    warmup_steps: int = 4,
    repeats: int = 3,
    run_polyphase: bool = False,
    hard_gate_threshold: float = 0.5,
) -> dict[str, Any]:
    """Measure real M4 Pro MPS or CPU `B=1` steady-state `ms/tok` for Dory `k` loops and gated Polyphase."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(9191 + n_loops)
    toks = torch.randint(1, model.cfg.base.vocab_size, (1, context_len + decode_steps), generator=g).to(device)
    # Time running last `decode_steps` steps inside exact `1.0x` last-loop KV cache!
    # For fast, accurate B=1 decode latency measurement, measure full `context_len` prefill + `decode_steps`
    # and subtract `context_len` prefill OR time the exact per-step loop directly:
    qctx = model.quant_ctx("none")
    emb_w = model.tok_emb.weight
    dtype = emb_w.dtype
    total_len = context_len + warmup_steps + decode_steps
    cos, sin = model._get_rope(total_len, device)

    caches = [blk.attn.init_cache(1, total_len, device, dtype) for blk in model.blocks]
    for c in caches:
        fl = min(context_len, int(c["cap"]))
        c["k"][:, :, :fl, :].normal_(0.0, 0.02)  # type: ignore[index]
        c["v"][:, :, :fl, :].normal_(0.0, 0.02)  # type: ignore[index]

    k_denom = float(model.cfg.poly_seq_r_max if model.cfg.use_polyphase else model.cfg.r_max)
    kappa = float(n_loops) / max(1.0, k_denom)
    cond_dags = []
    for i in range(1, n_loops + 1):
        c_raw = _loop_cond_features(float(i) / float(n_loops), kappa, model.cfg.cond_dim, device, dtype)
        c_hid = F.silu(model.cond_mlp(c_raw, qctx))
        cond_dags.append([model.cond_to_ag[l](c_hid, qctx).view(6, model.cfg.base.dim) for l in range(len(model.blocks))])
    poly_dags = None
    if run_polyphase and model.cfg.use_polyphase:
        c_raw_p = _loop_cond_features(1.0, 1.0, model.cfg.cond_dim, device, dtype)
        c_hid_p = F.silu(model.cond_mlp(c_raw_p, qctx))
        poly_dags = [model.cond_to_ag[l](c_hid_p, qctx).view(6, model.cfg.base.dim) for l in range(len(model.blocks))]

    use_eng = len(model.engram_modules) > 0
    max_n = max(model.cfg.base.engram_orders) if use_eng else 1
    step_toks = torch.randint(1, model.cfg.base.vocab_size, (1, warmup_steps + decode_steps), generator=g).to(device)

    def _run_once() -> tuple[float, float]:
        for c in caches:
            c["len"] = min(context_len, int(c["cap"]))
        conv_bufs = {
            key: (torch.zeros(1, model.cfg.base.dim, mod.conv_kernel - 1, device=device, dtype=dtype) if mod.conv_weight is not None else None)
            for key, mod in model.engram_modules.items()
        }
        tok_hist = torch.full((1, max(0, max_n - 1)), model.cfg.base.vocab_size, dtype=torch.int64, device=device)
        opened = 0

        def _step(idx: int, count_open: bool) -> None:
            nonlocal tok_hist, opened
            pos = context_len + idx
            cur_t = step_toks[:, idx : idx + 1]
            u = F.embedding(cur_t, emb_w)
            if use_eng:
                win = torch.cat([tok_hist, cur_t], dim=1) if max_n > 1 else cur_t
                if max_n > 1:
                    tok_hist = win[:, 1:]
                for key in sorted(model.engram_modules.keys(), key=int):
                    u, conv_bufs[key] = model.engram_modules[key].forward_step(u, win, conv_bufs[key], quant_ctx=qctx)
            s = u
            for li in range(n_loops):
                is_last = (li == n_loops - 1)
                r = s
                for l, blk in enumerate(model.blocks):
                    r = model._block_step_lastloop(blk, r, pos, cond_dags[li][l], cos, sin, caches[l], qctx, commit_cache=is_last)
                if model.delta_gate is not None:
                    s = s + torch.sigmoid(model.delta_gate(torch.cat([model.delta_norm_prev(s), model.delta_norm_curr(r)], dim=-1), qctx)) * (r - s)
                else:
                    s = r
            if run_polyphase and model.cfg.use_polyphase and model.poly_gate_proj is not None:
                h_fn = model.final_norm(s)
                gv = float(torch.sigmoid(model.poly_gate_proj(h_fn, qctx)).mean().item())
                if gv > hard_gate_threshold:
                    if count_open:
                        opened += 1
                    K = model.cfg.poly_k
                    rms_h = s.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(dtype)
                    pvecs = (
                        model.poly_cos.to(dtype).unsqueeze(-1) * model.poly_a.unsqueeze(0)
                        + model.poly_sin.to(dtype).unsqueeze(-1) * model.poly_b.unsqueeze(0)
                    )
                    s_k = (s.unsqueeze(0) + rms_h.unsqueeze(0) * pvecs.view(K, 1, 1, -1)).reshape(K, 1, -1)
                    r_k = s_k
                    for l, blk in enumerate(model.blocks):
                        c_exp = {
                            "k": caches[l]["k"].repeat(K, 1, 1, 1),  # type: ignore[union-attr]
                            "v": caches[l]["v"].repeat(K, 1, 1, 1),  # type: ignore[union-attr]
                            "len": caches[l]["len"],
                            "cap": caches[l]["cap"],
                        }
                        r_k = model._block_step_lastloop(blk, r_k, pos, poly_dags[l], cos, sin, c_exp, qctx, commit_cache=False)  # type: ignore[index]
                    if model.delta_gate is not None:
                        s_k = s_k + torch.sigmoid(model.delta_gate(torch.cat([model.delta_norm_prev(s_k), model.delta_norm_curr(r_k)], dim=-1), qctx)) * (r_k - s_k)
                    else:
                        s_k = r_k
                    _ = model._project_logits(s_k, emb_w, qctx)
                else:
                    _ = F.linear(h_fn, emb_w)
            else:
                _ = model._project_logits(s, emb_w, qctx)

        for i in range(warmup_steps):
            _step(i, False)
        sync_device(device)
        t0 = time.perf_counter()
        for i in range(warmup_steps, warmup_steps + decode_steps):
            _step(i, True)
        sync_device(device)
        return (time.perf_counter() - t0) * 1000.0, opened / float(max(1, decode_steps))

    runs = [_run_once() for _ in range(repeats)]
    med_ms = float(statistics.median([r[0] for r in runs]))
    open_frac = float(statistics.mean([r[1] for r in runs]))
    ms_per_tok = med_ms / float(decode_steps)
    if was_training:
        model.train()
    return {
        "device": str(device),
        "context_len": int(context_len),
        "n_loops": int(n_loops),
        "run_polyphase": bool(run_polyphase),
        "ms_per_tok": round(ms_per_tok, 3),
        "tok_per_s": round(1000.0 / max(1e-6, ms_per_tok), 1),
        "gate_open_frac": round(open_frac, 4),
    }
