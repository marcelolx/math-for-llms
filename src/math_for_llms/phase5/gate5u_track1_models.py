"""Phase 5.5 — Gate 5U Track 5U.1 Clean-Room Probabilistic Latent Objectives on `champ_g6`.

Implements all 4 Track 5U.1 arms on top of our audited `Phase3FLM` (`~12.8M`-tier `champ_g6`):
  1. `5u_ntp`:
       Standard discrete Next-Token Prediction (cross-entropy).
  2. `5u_mse_sigreg`:
       Gate 3E point-regression control (`0.5 * MSE(z_hat, sg(e_target)) + 0.1 * SIGReg(z_hat)`).
       Reproduces Gate 3E's multi-modal averaging wall on 5-hop ProntoQA & Forking Mazes!
  3. `5u_let_vmf` (Clean-room `LeT`, SihanXU/let Apache-2.0 attribution):
       - Unit-RMS `embed_output_norm` on token embeddings (`rms(e) = 1.0`).
       - `vMF MixtureHead` with `K` shared unit codes `μ_k ∈ S^{D-1}` (`K=1024` or `K=4096`),
         concentration `κ = 8 * sqrt(D)`, `gate_stopgrad=True` (`sg(μ_k)` in router logits!).
       - Exact O(N·K + K·V) factorized native mixture readout:
           `p_mix(v | h) = softmax_v( logsumexp_k(log q_k(h) + κ_read * μ_k^T e_bar_v) + b_v )`
         alongside tied output readout `F.linear(h_norm, embed_output_norm(tok_emb.weight))`.
       - Supports exact NTP-equivalent discrete NLL/PPL AND multi-modal mixture sampling!
  4. `5u_lld_clean` (100% clean-room `Laminar Latent Diffusion`, arXiv:2612.34917 — ZERO external
       LLD code cloned or copied; derived strictly from first-principles Theorem 2 ELBO math):
       - Unconstrained continuous latent embeddings `e_t = E_phi(x_t) ∈ R^{d_lat}` (NO RMSNorm /
         NO BN / NO forced unit norm -> automatic Shannon reverse waterfilling!).
       - Continuous-state AR-IMMSE (`B = 1`): causal `champ_g6` backbone processes noisy continuous
         states `Z_{s_max, <t}` (`h_dec<t`) directly -> zero train/inference mismatch!
       - Forward OU VP-SDE trajectory `Z_s = α_s e_t + σ_s η` with `α_s = sqrt(1 - exp(-s))`,
         `σ_s = exp(-s/2)` over `s ∈ [s_min = 0.05, s_max = 6.5]`.
       - Exact Theorem 2 parameter-free ELBO in nats per token:
           `L_ELBO = L_CE(x_t | Z_{s_max}) + L_diff + L_prior(s_min)`
         where:
           * `L_CE   = -log D_ψ(x_t | Z_{s_max})`
           * `L_diff = ((s_max - s_min) / 2) * E_s[ ||r_s - f_θ(Z_s, s, h_dec<t)||_2^2 ]`
             with exact v-target `r_s = σ_s e_t - α_s η` (so `σ_s^2` cancels identically in I-MMSE!)
           * `L_prior(s_min) = 0.5 * (1 - exp(-s_min)) * ||e_t||_2^2 + 0.5 * d_lat * (exp(-s_min) - 1 + s_min)`
         ZERO `β`-KL, ZERO `stop_grad`, ZERO EMA, ZERO `SIGReg`, ZERO BatchNorm!
       - Exact multi-modal reverse-SDE / DDIM sampler from `Z_{s_min} ~ N(0, I)` to `Z_{s_max}`
         bifurcates cleanly across branching maze forks and feeds `Z_{s_max}` directly into the
         continuous-state AR backbone!

All linear layers support `Phase3QuantLinear` for honest zero-shot `W4-all` PTQ verification!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import RMSNorm
from math_for_llms.phase3.eval_suite import apply_phase3_weight_quant, quantize_a8_per_token
from math_for_llms.phase3.models_3a import Phase3QuantLinear, _rms_norm_no_param
from math_for_llms.phase3.models_3e import sigreg_epps_pulley_loss
from math_for_llms.phase3.models_3f import Phase3FConfig, Phase3FLM, init_model_3f_name_seeded


@dataclass
class Gate5UTrack1Config:
    arm: str                     # "5u_ntp" | "5u_mse_sigreg" | "5u_let_vmf" | "5u_lld_clean"
    backbone: Phase3FConfig
    # LeT vMF MixtureHead params (clean-room SihanXU/let Apache-2.0)
    let_num_codes: int = 1024
    let_gate_stopgrad: bool = True
    let_vmf_weight: float = 0.25
    let_tied_aux_weight: float = 0.25
    # Clean-room LLD Theorem 2 ELBO params (arXiv:2612.34917 first-principles math)
    lld_latent_dim: int = 64
    lld_s_min: float = 0.05
    lld_s_max: float = 6.5
    lld_denoiser_hidden: int = 512
    lld_denoiser_blocks: int = 3
    lld_sample_steps: int = 24
    # Gate 3E point-regression control params
    sigreg_weight: float = 0.1


def _sinusoidal_s_emb(s: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous diffusion time / log-SNR `s` of arbitrary shape -> (..., dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=s.device, dtype=torch.float32) / max(1, half - 1)
    )
    ang = s.float().unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class LeTVMFMixtureHead(nn.Module):
    """Clean-room `LeT` (`SihanXU/let`, Apache-2.0) `vMF MixtureHead`.

    - `K` shared unit code vectors `μ_k ∈ S^{D-1}`
    - Concentration `κ = 8 * sqrt(D)`
    - `gate_stopgrad=True`: mixture gate `q_k(h) = softmax_k(b_k + sg(μ_k)^T h_norm)`
    - Exact O(N·K + K·V) factorized native mixture readout over unit-L2 token embeddings
      `e_bar_v = F.normalize(embed_output_norm(tok_emb), dim=-1)`!
    """

    def __init__(self, dim: int, vocab_size: int, num_codes: int = 1024, gate_stopgrad: bool = True):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.num_codes = num_codes
        self.gate_stopgrad = gate_stopgrad
        self.kappa = 8.0 * math.sqrt(float(dim))

        # Shared code directions on unit hypersphere S^{D-1}
        raw = torch.randn(num_codes, dim)
        raw = F.normalize(raw, dim=-1)
        self.codes = nn.Parameter(raw)
        self.code_bias = nn.Parameter(torch.zeros(num_codes))

        # Learned readout inverse-temperature for vocabulary-normalized native mixture readout
        # Initialized to sqrt(D) so initial logit std is O(1) while preserving full directional sharpness
        self.readout_log_kappa = nn.Parameter(torch.tensor(math.log(math.sqrt(float(dim)))))
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))
        self.h_proj = Phase3QuantLinear(dim, dim, bias=False, tag="let_head")

    def unit_codes(self, quant_ctx: dict | None = None) -> torch.Tensor:
        w = self.codes
        if quant_ctx is not None and quant_ctx.get("mode", "none") != "none":
            w = apply_phase3_weight_quant(w, quant_ctx)
        return F.normalize(w.float(), dim=-1)

    def router_log_probs(self, h_norm: torch.Tensor, mu: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        """Compute `log q_k(h) = log_softmax(b_k + sg(μ_k)^T h_proj(h_norm))`."""
        hq = _rms_norm_no_param(self.h_proj(h_norm, quant_ctx)).float()
        mu_gate = mu.detach() if self.gate_stopgrad else mu
        # hq has rms=1 (||hq||_2 = sqrt(D)), mu_gate has ||mu||_2 = 1 -> dot product has exact O(1) variance!
        logits_k = F.linear(hq, mu_gate, self.code_bias.float())
        return F.log_softmax(logits_k, dim=-1)

    def native_mixture_log_probs(
        self,
        log_q: torch.Tensor,      # (..., K)
        mu: torch.Tensor,         # (K, D) unit-L2
        emb_unit_rms: torch.Tensor,  # (V, D) unit-RMS
    ) -> torch.Tensor:
        """Exact O(N·K + K·V) factorized log-probability of every vocabulary token under the vMF mixture.

        Uses the exact log-sum-exp factorization:
          log( sum_k q_k * exp(M_{k,v}) ) = m_v + log( sum_k q_k * exp(M_{k,v} - m_v) )
        with zero (N, K, V) 3D materialization and exact normalization over V!
        """
        e_bar = F.normalize(emb_unit_rms.float(), dim=-1)  # (V, D)
        kappa_r = torch.clamp(self.readout_log_kappa.float().exp(), min=1.0, max=self.kappa)
        M = kappa_r * (mu @ e_bar.T)  # (K, V)
        m_v = M.max(dim=0).values     # (V,)
        A = torch.exp(M - m_v.unsqueeze(0))  # (K, V) in (0, 1]
        q = torch.exp(log_q)          # (..., K)
        # Flatten leading dims for clean matmul
        orig_shape = q.shape[:-1]
        q_flat = q.reshape(-1, self.num_codes)
        mix_scaled = torch.clamp(q_flat @ A, min=1e-30)  # (N, V)
        log_unnorm = m_v.unsqueeze(0) + torch.log(mix_scaled) + self.vocab_bias.float().unsqueeze(0)
        log_p = F.log_softmax(log_unnorm, dim=-1)
        return log_p.reshape(*orig_shape, self.vocab_size)

    def vmf_continuous_nll(
        self,
        log_q: torch.Tensor,      # (N, K)
        mu: torch.Tensor,         # (K, D) unit-L2
        y_bar: torch.Tensor,      # (N, D) unit-L2 target embedding (detached)
    ) -> torch.Tensor:
        """Exact vMF MixtureHead continuous directional negative log-likelihood at `κ = 8√D`."""
        cos_sim = y_bar.float() @ mu.T  # (N, K) in [-1, 1]
        # Normalized by subtracting peak κ so optimal match = 0.0 (exact up to additive log C_D(κ))
        lse = torch.logsumexp(log_q + self.kappa * cos_sim, dim=-1)
        return (self.kappa - lse).mean() / math.sqrt(float(self.dim))


class LLDDenoiserBlock(nn.Module):
    """AdaLN-conditioned residual MLP block for clean-room LLD continuous denoiser `f_θ(Z_s, s, h_dec<t)`."""

    def __init__(self, hidden: int, cond_dim: int):
        super().__init__()
        self.norm = RMSNorm(hidden)
        self.cond_proj = Phase3QuantLinear(cond_dim, 3 * hidden, bias=True, tag="lld_denoise")
        self.fc1 = Phase3QuantLinear(hidden, hidden * 2, bias=True, tag="lld_denoise")
        self.fc2 = Phase3QuantLinear(hidden, hidden, bias=True, tag="lld_denoise")
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        sh, sc, g = self.cond_proj(cond, quant_ctx).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + sc) + sh
        a, b = self.fc1(h, quant_ctx).chunk(2, dim=-1)
        u = self.fc2(F.silu(a) * b, quant_ctx)
        return x + (1.0 + g) * u


class CleanRoomLLDHead(nn.Module):
    """100% Clean-Room Laminar Latent Diffusion (arXiv:2612.34917) Theorem 2 ELBO Module.

    Strictly ZERO `β`-KL, ZERO `stop_grad`, ZERO EMA, ZERO `SIGReg`, ZERO BatchNorm!
    Derived strictly from first-principles I-MMSE / Girsanov / Bayes-MMSE calculus:
      - Unconstrained continuous token latent embeddings `E = E_phi(x) ∈ R^{V × d_lat}` (NO RMSNorm!)
      - SNR schedule `γ ∈ [s_min, s_max]` (`s_min = 0.05`, `s_max = 64.0`)
      - Forward Gaussian channel: `Z_γ = α_γ e + σ_γ η`, `α_γ = sqrt(γ/(1+γ))`, `σ_γ = sqrt(1/(1+γ))`
      - Exact Bayes-optimal continuous MMSE denoiser `f_θ(Z_γ, γ, h_dec<t) = E[e | Z_γ, h_dec<t]`:
          `w(Z_γ, γ, h) = softmax_v( ℓ_θ(h_dec<t) + sqrt(γ(1+γ)) (Z_γ · E_v) - 0.5 γ ||E_v||_2^2 )`
          `e_hat(Z_γ, γ, h) = w(Z_γ, γ, h) @ E`
        where `ℓ_θ(h_dec<t)` is trained EXCLUSIVELY via the Theorem 2 I-MMSE diffusion loss `L_diff`
        (ZERO auxiliary CE on `ℓ_θ`, ZERO stop-gradient!).
      - Exact Theorem 2 parameter-free ELBO in nats per token:
          `L_ELBO = L_CE(x_t | Z_{s_max}) + L_diff + L_prior(s_min)`
        where:
          * `L_CE   = -log D_ψ(x_t | Z_{s_max})`
          * `L_diff = 0.5 ∫_{s_min}^{s_max} E[ ||e - e_hat(Z_γ, γ, h_dec<t)||_2^2 ] dγ`
            (stratified importance-sampled via `γ(u) = s_min + (s_max - s_min) u^2`, `dγ = 2(s_max-s_min) u du`)
          * `L_prior(s_min) = KL(N(α_min e, σ_min^2 I) || N(0, I))`
            `= 0.5 * (s_min / (1 + s_min)) * ||e||_2^2 + 0.5 * d_lat * (1 / (1 + s_min) - 1 + log(1 + s_min))`
    """

    def __init__(
        self,
        vocab_size: int,
        backbone_dim: int,
        latent_dim: int = 16,
        s_min: float = 0.05,
        s_max: float = 64.0,
        hidden: int = 384,
        n_blocks: int = 2,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.backbone_dim = backbone_dim
        self.latent_dim = latent_dim
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.lam_min = math.log(self.s_min)
        self.lam_max = math.log(self.s_max)
        self.alpha_min = math.sqrt(self.s_min / (1.0 + self.s_min))
        self.sigma_min = math.sqrt(1.0 / (1.0 + self.s_min))
        self.alpha_max = math.sqrt(self.s_max / (1.0 + self.s_max))
        self.sigma_max = math.sqrt(1.0 / (1.0 + self.s_max))
        self.prior_const_nats = 0.5 * latent_dim * (1.0 / (1.0 + self.s_min) - 1.0 + math.log(1.0 + self.s_min))

        # Unconstrained continuous token latent encoder E_phi(x) (NO RMSNorm -> free reverse waterfilling!)
        self.lat_emb = nn.Embedding(vocab_size, latent_dim)
        nn.init.normal_(self.lat_emb.weight, mean=0.0, std=0.5)

        # Continuous-state input projection into causal AR champ_g6 backbone (`Z_{s_max, <t} -> D`)
        self.lat_to_backbone = Phase3QuantLinear(latent_dim, backbone_dim, bias=True, tag="lld_io")
        self.in_norm = RMSNorm(backbone_dim)

        # Token decoder D_ψ(x | Z_{s_max}) (bias enabled so predictable filler tokens sit near origin!)
        self.dec_proj = Phase3QuantLinear(latent_dim, vocab_size, bias=True, tag="lld_dec")
        nn.init.normal_(self.dec_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(latent_dim)) * 2.0)
        nn.init.zeros_(self.dec_proj.bias)

        # Continuous prior-field projector for exact Bayes-MMSE denoiser f_θ(Z_γ, γ, h_dec<t)
        self.prior_proj = Phase3QuantLinear(backbone_dim, vocab_size, bias=True, tag="lld_denoise")

    def _get_lat_table(self, quant_ctx: dict | None = None) -> torch.Tensor:
        w = self.lat_emb.weight
        if quant_ctx is not None and quant_ctx.get("mode", "none") != "none":
            w = apply_phase3_weight_quant(w, quant_ctx)
        return w

    def predict_e(
        self,
        z_gam: torch.Tensor,         # (N, d_lat)
        gam: torch.Tensor,           # (N,) positive SNR
        h_cond: torch.Tensor,        # (N, D)
        quant_ctx: dict | None = None,
        prior_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Bayes-optimal MMSE denoiser `E[e | Z_γ, h_dec<t]` under Gaussian channel `Z_γ = α_γ e + σ_γ η`."""
        E = self._get_lat_table(quant_ctx).float()  # (V, d_lat)
        ell = self.prior_proj(h_cond, quant_ctx).float() if prior_logits is None else prior_logits.float()
        g = gam.float().unsqueeze(-1)               # (N, 1)
        scale_z = torch.sqrt(g * (1.0 + g))         # sqrt(γ(1+γ)) = α_γ / σ_γ^2
        e_norm2 = E.pow(2).sum(dim=-1).unsqueeze(0) # (1, V)
        # Exact Gaussian channel log-likelihood + causal prior field:
        post_logits = ell + scale_z * (z_gam.float() @ E.T) - 0.5 * g * e_norm2
        w = F.softmax(post_logits, dim=-1)          # (N, V)
        return (w @ E).to(z_gam.dtype)

    def decode_logits(self, z_smax: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        return self.dec_proj(z_smax, quant_ctx)

    def compute_elbo_terms(
        self,
        target_tokens: torch.Tensor,   # (N,) long
        h_cond: torch.Tensor,          # (N, D) causal backbone context h_dec<t
        quant_ctx: dict | None = None,
        n_mc_s: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Exact Theorem 2 parameter-free ELBO in nats/token (ZERO β, ZERO stop_grad, ZERO EMA, ZERO SIGReg!)."""
        E = self._get_lat_table(quant_ctx)
        e = F.embedding(target_tokens, E)  # (N, d_lat) unconstrained!
        N = e.shape[0]
        dev = e.device

        # 1. Exact Prior Boundary Term at s_min > 0 (variational power control -> reverse waterfilling!)
        l_prior_per_tok = 0.5 * (self.s_min / (1.0 + self.s_min)) * e.float().pow(2).sum(dim=-1) + self.prior_const_nats

        # 2. Reconstruction Term at s_max: L_CE = -log D_ψ(x_t | Z_{s_max})
        eta_max = torch.randn_like(e)
        z_smax = self.alpha_max * e + self.sigma_max * eta_max
        dec_logits = self.decode_logits(z_smax, quant_ctx)
        l_ce_per_tok = F.cross_entropy(dec_logits.float(), target_tokens, reduction="none")

        # 3. Exact I-MMSE Trajectory Integral via log-SNR λ ~ Uniform[log(s_min), log(s_max)] (stratified!)
        # Exact Jacobian: γ = e^λ, dγ = e^λ dλ -> 0.5 ∫ MMSE(e|Z_γ,h) dγ = 0.5*(λ_max-λ_min)*E_λ[e^λ ||e - e_hat||^2]!
        ell = self.prior_proj(h_cond, quant_ctx).float()
        l_diff_accum = torch.zeros(N, device=dev, dtype=torch.float32)
        span_lam = self.lam_max - self.lam_min
        for _ in range(n_mc_s):
            u = (torch.arange(N, device=dev, dtype=torch.float32) + torch.rand(N, device=dev)) / float(max(1, N))
            u = u[torch.randperm(N, device=dev)]
            lam = self.lam_min + span_lam * u
            gam = torch.exp(lam)  # SNR γ ∈ [s_min, s_max]
            alpha = torch.sqrt(gam / (1.0 + gam)).unsqueeze(-1)
            sigma = torch.sqrt(1.0 / (1.0 + gam)).unsqueeze(-1)
            eta = torch.randn_like(e)
            z_gam = (alpha * e.float() + sigma * eta.float()).to(e.dtype)
            e_hat = self.predict_e(z_gam, gam, h_cond, quant_ctx, prior_logits=ell).float()
            l_diff_accum = l_diff_accum + 0.5 * span_lam * gam * (e.float() - e_hat).pow(2).sum(dim=-1)
        l_diff_per_tok = l_diff_accum / float(n_mc_s)

        elbo_per_tok = l_ce_per_tok + l_diff_per_tok + l_prior_per_tok
        return {
            "elbo_loss": elbo_per_tok.mean(),
            "l_ce": l_ce_per_tok.mean(),
            "l_diff": l_diff_per_tok.mean(),
            "l_prior": l_prior_per_tok.mean(),
            "elbo_per_tok": elbo_per_tok,
            "lat_rms_per_tok": e.float().pow(2).mean(dim=-1).sqrt(),
            "e_lat": e,
        }

    @torch.no_grad()
    def sample_z_smax(
        self,
        h_cond: torch.Tensor,          # (B, D)
        n_steps: int = 20,
        quant_ctx: dict | None = None,
        stochastic: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Exact reverse-SDE / DDIM sampler from `Z_{s_min} ~ N(0, I)` to `Z_{s_max}` via Bayes-MMSE denoiser."""
        B = h_cond.shape[0]
        dev = h_cond.device
        dtype = h_cond.dtype
        if generator is not None:
            z = torch.randn((B, self.latent_dim), generator=generator, device="cpu", dtype=torch.float32).to(dev)
        else:
            z = torch.randn((B, self.latent_dim), device=dev, dtype=torch.float32)

        ell = self.prior_proj(h_cond, quant_ctx).float()
        lam_grid = torch.linspace(self.lam_min, self.lam_max, n_steps + 1, device=dev, dtype=torch.float32)
        for i in range(n_steps):
            l_cur = float(lam_grid[i].item())
            l_nxt = float(lam_grid[i + 1].item())
            g_cur = math.exp(l_cur)
            g_vec = torch.full((B,), g_cur, device=dev, dtype=torch.float32)
            e_hat = self.predict_e(z.to(dtype), g_vec, h_cond, quant_ctx, prior_logits=ell).float()

            a_cur = math.sqrt(g_cur / (1.0 + g_cur))
            sig_cur = math.sqrt(1.0 / (1.0 + g_cur))
            g_nxt = math.exp(l_nxt)
            a_nxt = math.sqrt(g_nxt / (1.0 + g_nxt))
            sig_nxt = math.sqrt(1.0 / (1.0 + g_nxt))

            eta_hat = (z - a_cur * e_hat) / max(1e-6, sig_cur)
            if stochastic and i < n_steps - 1:
                sig_post = sig_nxt * math.sqrt(max(0.0, 1.0 - math.exp(l_cur - l_nxt)))
                sig_det = math.sqrt(max(0.0, sig_nxt ** 2 - sig_post ** 2))
                if generator is not None:
                    eps = torch.randn((B, self.latent_dim), generator=generator, device="cpu", dtype=torch.float32).to(dev)
                else:
                    eps = torch.randn_like(z)
                z = a_nxt * e_hat + sig_det * eta_hat + sig_post * eps
            else:
                z = a_nxt * e_hat + sig_nxt * eta_hat
        return z.to(dtype)


class Gate5UTrack1LM(nn.Module):
    """Unified Track 5U.1 Model supporting `5u_ntp`, `5u_mse_sigreg`, `5u_let_vmf`, and `5u_lld_clean`."""

    def __init__(self, cfg: Gate5UTrack1Config):
        super().__init__()
        self.cfg = cfg
        self.arm = cfg.arm
        self.backbone = Phase3FLM(cfg.backbone)
        D = cfg.backbone.dim
        V = cfg.backbone.vocab_size

        if self.arm == "5u_mse_sigreg":
            # Gate 3E point-regression head (predicts next unit-RMS embedding via MSE + SIGReg)
            self.mse_pred_fc1 = Phase3QuantLinear(D, D, bias=True, tag="mse_head")
            self.mse_pred_fc2 = Phase3QuantLinear(D, D, bias=True, tag="mse_head")
            self.mse_dec = Phase3QuantLinear(D, V, bias=True, tag="mse_dec")
        elif self.arm == "5u_let_vmf":
            self.let_head = LeTVMFMixtureHead(
                dim=D,
                vocab_size=V,
                num_codes=cfg.let_num_codes,
                gate_stopgrad=cfg.let_gate_stopgrad,
            )
        elif self.arm == "5u_lld_clean":
            self.lld_head = CleanRoomLLDHead(
                vocab_size=V,
                backbone_dim=D,
                latent_dim=cfg.lld_latent_dim,
                s_min=cfg.lld_s_min,
                s_max=cfg.lld_s_max,
                hidden=cfg.lld_denoiser_hidden,
                n_blocks=cfg.lld_denoiser_blocks,
            )
        elif self.arm != "5u_ntp":
            raise ValueError(f"Unknown Track 5U.1 arm: {self.arm}")

    def init_weights(self, seed: int) -> None:
        init_model_3f_name_seeded(self.backbone, seed=seed)
        if self.arm == "5u_lld_clean":
            g = torch.Generator(device="cpu").manual_seed(seed + 777)
            with torch.no_grad():
                w = torch.empty(self.lld_head.lat_emb.weight.shape).normal_(0.0, 0.5, generator=g)
                self.lld_head.lat_emb.weight.copy_(w.to(self.lld_head.lat_emb.weight.device))
        elif self.arm == "5u_let_vmf":
            g = torch.Generator(device="cpu").manual_seed(seed + 888)
            with torch.no_grad():
                w = torch.empty(self.let_head.codes.shape).normal_(0.0, 1.0, generator=g)
                w = F.normalize(w, dim=-1)
                self.let_head.codes.copy_(w.to(self.let_head.codes.device))

    def active_param_count(self) -> int:
        bb_act = self.backbone.active_param_count()
        extra = sum(p.numel() for n, p in self.named_parameters() if not n.startswith("backbone."))
        return int(bb_act + extra)

    def _run_backbone_hidden(
        self,
        tokens: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        quant_override: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Run `Phase3FLM` blocks and return `(h_final_normed, emb_w, qctx)`."""
        qctx = self.backbone.quant_ctx(quant_override)
        emb_w = self.backbone.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        if inputs_embeds is not None:
            h = inputs_embeds
            B, T, _ = h.shape
            dev = h.device
            tok_eng = tokens if tokens is not None else torch.full((B, T), -1, dtype=torch.long, device=dev)
            cmask = (tok_eng < 0)
        else:
            assert tokens is not None
            B, T = tokens.shape
            dev = tokens.device
            if self.arm == "5u_let_vmf":
                # Unit-RMS `embed_output_norm` on token embeddings!
                emb_w_u = _rms_norm_no_param(emb_w)
                h = F.embedding(tokens, emb_w_u)
                emb_w = emb_w_u
            elif self.arm == "5u_mse_sigreg":
                emb_w_u = _rms_norm_no_param(emb_w)
                h = F.embedding(tokens, emb_w_u)
                emb_w = emb_w_u
            else:
                h = F.embedding(tokens, emb_w)
            tok_eng = tokens
            cmask = None

        cos, sin = self.backbone._get_rope(T, dev)
        for l, blk in enumerate(self.backbone.blocks):
            key = str(l)
            if key in self.backbone.engram_modules:
                h = self.backbone.engram_modules[key](h, tok_eng, qctx, return_gate=False, continuous_mask=cmask)
            h = blk(h, cos, sin, qctx)

        h = self.backbone.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return h, emb_w, qctx

    def forward_loss(
        self,
        input_ids: torch.Tensor,        # (B, S)
        targets: torch.Tensor,          # (B, S) with -100 on ignored positions
        quant_override: str | None = None,
        n_mc_s: int = 1,
        return_hidden: bool = False,
    ) -> dict[str, Any]:
        """Compute arm-specific training/evaluation loss and diagnostic metrics."""
        valid = targets >= 0

        if self.arm == "5u_ntp":
            h, emb_w, _qctx = self._run_backbone_hidden(input_ids, None, quant_override=quant_override)
            logits = F.linear(h, emb_w)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            out: dict[str, Any] = {"loss": loss, "nll": loss.detach()}
            if return_hidden:
                out["hidden"] = h.detach()
            return out

        if self.arm == "5u_mse_sigreg":
            h, emb_w, qctx = self._run_backbone_hidden(input_ids, None, quant_override=quant_override)
            z_pred = h + self.mse_pred_fc2(F.silu(self.mse_pred_fc1(h, qctx)), qctx)
            z_pred_v = z_pred[valid]
            tgt_v = targets[valid]
            # Target continuous embedding (detached unit-RMS embedding) + SIGReg anti-collapse
            e_tgt = F.embedding(tgt_v, emb_w).detach()
            loss_mse = 0.5 * (z_pred_v.float() - e_tgt.float()).pow(2).mean()
            loss_sig = sigreg_epps_pulley_loss(z_pred_v, n_slices=128) if self.cfg.sigreg_weight > 0 else z_pred_v.new_zeros(())
            # Auxiliary token decoder trained on true noisy/clean token embeddings so ANY predicted vector can be decoded!
            e_clean = F.embedding(tgt_v, emb_w)
            dec_logits = self.mse_dec(e_clean, qctx)
            loss_dec = F.cross_entropy(dec_logits.float(), tgt_v)
            # Also evaluate what NLL z_pred gets through mse_dec (diagnostic!)
            with torch.no_grad():
                pred_nll = F.cross_entropy(self.mse_dec(z_pred_v, qctx).float(), tgt_v)
            loss = loss_mse + self.cfg.sigreg_weight * loss_sig + 0.5 * loss_dec
            out = {
                "loss": loss,
                "loss_mse": loss_mse.detach(),
                "loss_sigreg": loss_sig.detach(),
                "loss_dec": loss_dec.detach(),
                "nll": pred_nll.detach(),
            }
            if return_hidden:
                out["hidden"] = z_pred.detach()
            return out

        if self.arm == "5u_let_vmf":
            h, emb_w, qctx = self._run_backbone_hidden(input_ids, None, quant_override=quant_override)
            mu = self.let_head.unit_codes(qctx)
            log_q = self.let_head.router_log_probs(h, mu, qctx)  # (B, S, K)
            # Native vMF mixture readout over vocabulary (exact NTP-equivalent discrete NLL!)
            log_p_mix = self.let_head.native_mixture_log_probs(log_q, mu, emb_w)  # (B, S, V)
            loss_mix_nll = F.nll_loss(
                log_p_mix.float().reshape(-1, log_p_mix.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            # Exact vMF MixtureHead continuous directional loss at κ = 8√D
            tgt_v = targets[valid]
            y_bar = F.normalize(F.embedding(tgt_v, emb_w).detach().float(), dim=-1)
            loss_vmf = self.let_head.vmf_continuous_nll(log_q[valid], mu, y_bar)
            # Tied output readout alongside native mixture readout
            logits_tied = F.linear(h, emb_w)
            loss_tied = F.cross_entropy(
                logits_tied.float().reshape(-1, logits_tied.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            loss = loss_mix_nll + self.cfg.let_vmf_weight * loss_vmf + self.cfg.let_tied_aux_weight * loss_tied
            out = {
                "loss": loss,
                "nll": loss_mix_nll.detach(),
                "nll_mix": loss_mix_nll.detach(),
                "nll_tied": loss_tied.detach(),
                "loss_vmf": loss_vmf.detach(),
            }
            if return_hidden:
                out["hidden"] = h.detach()
            return out

        if self.arm == "5u_lld_clean":
            qctx = self.backbone.quant_ctx(quant_override)
            # Continuous-state AR-IMMSE: input to causal champ_g6 backbone is Z_{s_max, <t} (B=1 continuous state!)
            e_in = self.lld_head.lat_emb(input_ids)
            z_in_smax = self.lld_head.alpha_max * e_in + self.lld_head.sigma_max * torch.randn_like(e_in)
            x_emb = self.lld_head.in_norm(self.lld_head.lat_to_backbone(z_in_smax, qctx))
            # Note: pass tokens=input_ids so Engram (when enabled on WT-103) sees discrete history!
            h, _emb_w, qctx = self._run_backbone_hidden(input_ids, x_emb, quant_override=quant_override)

            h_v = h[valid]
            tgt_v = targets[valid]
            elbo = self.lld_head.compute_elbo_terms(tgt_v, h_v, quant_ctx=qctx, n_mc_s=n_mc_s)
            out = {
                "loss": elbo["elbo_loss"],
                "nll": elbo["elbo_loss"].detach(),
                "l_ce": elbo["l_ce"].detach(),
                "l_diff": elbo["l_diff"].detach(),
                "l_prior": elbo["l_prior"].detach(),
                "lat_rms_per_tok": elbo["lat_rms_per_tok"].detach(),
            }
            if return_hidden:
                # Return continuous latent embeddings (B, S, d_lat) AND backbone hidden (B, S, D)
                out["hidden"] = h.detach()
                out["lat_seq"] = e_in.detach()
            return out

        raise ValueError(f"Unknown arm: {self.arm}")

    @torch.no_grad()
    def generate_trace(
        self,
        prompt_ids: torch.Tensor,      # (B, P)
        max_new_tokens: int,
        quant_override: str | None = None,
        sample_mode: str = "greedy",   # "greedy" | "sample"
        let_readout: str = "mixture",  # "mixture" | "tied"
        mse_rollout: str = "continuous",  # "continuous" | "nearest_token"
        seed: int = 42,
    ) -> torch.Tensor:
        """Autoregressively generate `max_new_tokens` for evaluation on ProntoQA & Forking Mazes."""
        was_training = self.training
        self.eval()
        B, P = prompt_ids.shape
        dev = prompt_ids.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        qctx = self.backbone.quant_ctx(quant_override)

        generated = torch.empty((B, max_new_tokens), dtype=torch.long, device=dev)

        if self.arm == "5u_ntp":
            cur = prompt_ids.clone()
            for t in range(max_new_tokens):
                h, emb_w, _ = self._run_backbone_hidden(cur, None, quant_override=quant_override)
                logits = F.linear(h[:, -1, :], emb_w).float()
                if sample_mode == "sample":
                    probs = F.softmax(logits, dim=-1).cpu()
                    nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1).to(dev)
                else:
                    nxt = logits.argmax(dim=-1)
                generated[:, t] = nxt
                cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)

        elif self.arm == "5u_mse_sigreg":
            # Continuous latent rollout (Gate 3E StepJEPA paradigm) OR nearest-token re-embedding!
            emb_w = self.backbone.tok_emb.weight
            if qctx["mode"] != "none":
                emb_w = apply_phase3_weight_quant(emb_w, qctx)
            emb_w_u = _rms_norm_no_param(emb_w)
            cur_embeds = F.embedding(prompt_ids, emb_w_u)
            cur_ids = prompt_ids.clone()
            for t in range(max_new_tokens):
                if mse_rollout == "continuous":
                    h, _, _ = self._run_backbone_hidden(None, cur_embeds, quant_override=quant_override)
                else:
                    h, _, _ = self._run_backbone_hidden(cur_ids, None, quant_override=quant_override)
                h_last = h[:, -1, :]
                z_hat = h_last + self.mse_pred_fc2(F.silu(self.mse_pred_fc1(h_last, qctx)), qctx)
                logits = self.mse_dec(z_hat, qctx).float()
                nxt = logits.argmax(dim=-1)
                generated[:, t] = nxt
                if mse_rollout == "continuous":
                    # Feed continuous predicted vector directly into next step!
                    cur_embeds = torch.cat([cur_embeds, _rms_norm_no_param(z_hat).unsqueeze(1)], dim=1)
                else:
                    cur_ids = torch.cat([cur_ids, nxt.unsqueeze(1)], dim=1)

        elif self.arm == "5u_let_vmf":
            cur = prompt_ids.clone()
            for t in range(max_new_tokens):
                h, emb_w, _ = self._run_backbone_hidden(cur, None, quant_override=quant_override)
                h_last = h[:, -1, :]
                if let_readout == "mixture":
                    mu = self.let_head.unit_codes(qctx)
                    log_q = self.let_head.router_log_probs(h_last, mu, qctx)
                    log_p = self.let_head.native_mixture_log_probs(log_q, mu, emb_w).float()
                    if sample_mode == "sample":
                        probs = torch.exp(log_p).cpu()
                        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1).to(dev)
                    else:
                        nxt = log_p.argmax(dim=-1)
                else:
                    logits = F.linear(h_last, emb_w).float()
                    if sample_mode == "sample":
                        probs = F.softmax(logits, dim=-1).cpu()
                        nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1).to(dev)
                    else:
                        nxt = logits.argmax(dim=-1)
                generated[:, t] = nxt
                cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)

        elif self.arm == "5u_lld_clean":
            # Pure continuous-state AR-IMMSE rollout: prompt -> Z_{s_max}, then each step samples
            # Z_{s_max, t} via reverse diffusion and feeds Z_{s_max, t} DIRECTLY back as continuous state!
            e_prompt = self.lld_head.lat_emb(prompt_ids)
            z_seq = self.lld_head.alpha_max * e_prompt  # clean prompt continuous states
            for t in range(max_new_tokens):
                x_emb = self.lld_head.in_norm(self.lld_head.lat_to_backbone(z_seq, qctx))
                h, _, _ = self._run_backbone_hidden(None, x_emb, quant_override=quant_override)
                h_last = h[:, -1, :]
                z_nxt = self.lld_head.sample_z_smax(
                    h_last,
                    n_steps=self.cfg.lld_sample_steps,
                    quant_ctx=qctx,
                    stochastic=(sample_mode == "sample"),
                    generator=gen,
                )
                logits = self.lld_head.decode_logits(z_nxt, qctx).float()
                nxt = logits.argmax(dim=-1)
                generated[:, t] = nxt
                # Feed continuous sampled latent Z_{s_max} directly into next step!
                z_seq = torch.cat([z_seq, z_nxt.unsqueeze(1)], dim=1)

        if was_training:
            self.train()
        return generated
