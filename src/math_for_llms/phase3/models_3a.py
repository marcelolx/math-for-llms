"""Phase 3 — Gate 3A Unified Micro-LM Architecture & Deterministic Init Parity.

Supports exact locked Suite 2 `11_muon_qk_std` baseline and all Gate 3A arms with
bit-identical per-parameter name-seeded initialization across shared layers:
  - `baseline`         : 6L QK-Norm RoPE GQA + SwiGLU (12.59M params, exact Suite 2 v2 match)
  - `x0_resid`         : baseline + nanochat `resid_lambdas` + `x0_lambdas` (+12 params)
  - `block_attnres`    : baseline + Kimi Block AttnRes (arXiv:2603.15031, zero-init pseudo-queries)
  - `latent_feedback`  : baseline + 4-line Latent Feedback / LoRM (arXiv:2611.20404, p=0.15)
  - `feedback_attnres` : baseline + Latent Feedback + Block AttnRes (`LoRM/works/attnres_feedback`)

Also provides:
  - Exact MACs/token FLOP calculator (explicitly accounting for no_grad feedback pass excluding lm_head)
  - Exact step-by-step causal KV-cached inference for:
      (a) Zero-retraining Recirculation (arXiv:2608.17981) on frozen baseline checkpoints
      (b) Exact sequential recurrent Latent Feedback decode (verifying 1x decode + 1 cached vector!)
  - Automated strict-causality verifier across all Gate 3A architectures
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    LLOYD_MAX_16,
    double_rht_matrix,
    random_sign_hadamard,
    single_rs_hadamard,
)
from math_for_llms.models import RMSNorm, _hadamard_matrix, apply_rope
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
)


@dataclass
class Phase3Config:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Gate 3A feature switches
    use_x0_resid: bool = False
    use_block_attnres: bool = False
    use_latent_feedback: bool = False
    feedback_drop_prob: float = 0.15
    feedback_norm_match: bool = False  # Match feedback RMS to tied tok_emb RMS + zero-init + AdamW


def _rms_norm_no_param(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class Phase3QuantLinear(nn.Module):
    """Linear layer supporting FP32, W4A8 (per-128-block W4 + per-token A8), RS1-CQ4, E8-4bit."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, tag: str = "attn"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tag = tag
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        if quant_ctx is not None and quant_ctx["mode"] != "none":
            w = apply_phase3_weight_quant(self.weight, quant_ctx)
            xin = quantize_a8_per_token(x) if quant_ctx["mode"] == "w4a8" else x
            return F.linear(xin, w, self.bias)
        return F.linear(x, self.weight, self.bias)


class Phase3GQA(nn.Module):
    """Exact Suite 2 QK-RMSNorm RoPE Causal GQA with optional KV-cache step support."""

    def __init__(self, cfg: Phase3Config):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.groups = cfg.heads // cfg.kv_heads

        self.q_proj = Phase3QuantLinear(cfg.dim, cfg.heads * cfg.head_dim, tag="attn")
        self.k_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.v_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="attn")
        self.o_proj = Phase3QuantLinear(cfg.heads * cfg.head_dim, cfg.dim, tag="attn")
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x, quant_ctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x, quant_ctx).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(apply_rope(q, cos, sin))
        k = self.k_norm(apply_rope(k, cos, sin))

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx)

    def project_qkv_pos(
        self,
        x_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project single-token step (B, 1, D) at exact RoPE position `pos`."""
        B = x_step.shape[0]
        q = self.q_proj(x_step, quant_ctx).view(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_step, quant_ctx).view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_step, quant_ctx).view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)

        half = self.head_dim // 2
        c = cos[pos : pos + 1][None, None, :, :]
        s = sin[pos : pos + 1][None, None, :, :]
        q = torch.cat([q[..., :half] * c - q[..., half:] * s, q[..., half:] * c + q[..., :half] * s], dim=-1).to(q.dtype)
        k = torch.cat([k[..., :half] * c - k[..., half:] * s, k[..., half:] * c + k[..., :half] * s], dim=-1).to(k.dtype)
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q, k, v

    def attend_cached(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        quant_ctx: dict | None = None,
    ) -> torch.Tensor:
        """Attend single query (B, H, 1, Dh) against cached KV (B, KVH, L, Dh)."""
        B = q.shape[0]
        k = k_cache.repeat_interleave(self.groups, dim=1) if self.groups > 1 else k_cache
        v = v_cache.repeat_interleave(self.groups, dim=1) if self.groups > 1 else v_cache
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, 1, self.heads * self.head_dim)
        return self.o_proj(out, quant_ctx)


class Phase3SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_gate = Phase3QuantLinear(dim, hidden, tag="mlp")
        self.w_up = Phase3QuantLinear(dim, hidden, tag="mlp")
        self.w_down = Phase3QuantLinear(hidden, dim, tag="mlp")

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x, quant_ctx)) * self.w_up(x, quant_ctx), quant_ctx)


class Phase3Block(nn.Module):
    def __init__(self, cfg: Phase3Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = Phase3GQA(cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = Phase3SwiGLU(cfg.dim, cfg.mlp_hidden)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), cos, sin, quant_ctx)
        h = h + self.mlp(self.norm2(h), quant_ctx)
        return h


def depth_attention(query: torch.Tensor, sources: list[torch.Tensor]) -> torch.Tensor:
    """Kimi Block AttnRes (arXiv:2603.15031): depth-wise softmax attention with RMSNorm keys.

    query   : (D,) zero-initialized learned pseudo-query vector
    sources : list of M tensors each (B, T, D)
    Returns : (B, T, D) weighted sum across depth sources.
    """
    if len(sources) == 1:
        return sources[0]
    V = torch.stack(sources, dim=0)  # (M, B, T, D)
    Vf = V.float()
    K = Vf * torch.rsqrt(Vf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    logits = torch.einsum("d,mbtd->mbt", query.float(), K)
    alpha = F.softmax(logits, dim=0)
    out = torch.einsum("mbt,mbtd->btd", alpha, Vf)
    return out.to(V.dtype)


class Phase3LM(nn.Module):
    def __init__(self, cfg: Phase3Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([Phase3Block(cfg) for _ in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        # Arm: nanochat x0_lambdas + resid_lambdas (HIGH #1)
        if cfg.use_x0_resid:
            self.resid_lambdas = nn.Parameter(torch.ones(cfg.layers))
            self.x0_lambdas = nn.Parameter(torch.zeros(cfg.layers))
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None

        # Arm: Kimi Block AttnRes (arXiv:2603.15031) — 1 Transformer layer (2 sublayers) per block
        # Zero-initialized pseudo-queries guarantee uniform averaging at step 0!
        if cfg.use_block_attnres:
            # attn queries for layers 1..L-1 (layer 0 only sees [b_0])
            self.attnres_q_attn = nn.ParameterList([nn.Parameter(torch.zeros(cfg.dim)) for _ in range(cfg.layers - 1)])
            # mlp queries for layers 0..L-1 (each sees [b_0..b_l, delta_attn])
            self.attnres_q_mlp = nn.ParameterList([nn.Parameter(torch.zeros(cfg.dim)) for _ in range(cfg.layers)])
            # final aggregation query over [b_0..b_L]
            self.attnres_q_final = nn.Parameter(torch.zeros(cfg.dim))
        else:
            self.attnres_q_attn = None
            self.attnres_q_mlp = None
            self.attnres_q_final = None

        # Arm: 4-line Latent Feedback / LoRM (arXiv:2611.20404)
        if cfg.use_latent_feedback:
            self.fb_proj = Phase3QuantLinear(cfg.dim, cfg.dim, bias=False, tag="feedback")
        else:
            self.fb_proj = None

        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        t = torch.arange(cfg.seq_len, dtype=torch.float32)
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

    def quant_ctx(self, override_mode: str | None = None) -> dict:
        return {
            "mode": override_mode if override_mode is not None else "none",
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def forward_blocks(self, x: torch.Tensor, qctx: dict) -> torch.Tensor:
        if self.cfg.use_block_attnres:
            completed = [x]  # b_0 = x_0
            for l, blk in enumerate(self.blocks):
                h_attn_in = x if l == 0 else depth_attention(self.attnres_q_attn[l - 1], completed)
                delta_attn = blk.attn(blk.norm1(h_attn_in), self.rope_cos, self.rope_sin, qctx)
                h_mlp_in = depth_attention(self.attnres_q_mlp[l], completed + [delta_attn])
                delta_mlp = blk.mlp(blk.norm2(h_mlp_in), qctx)
                completed.append(delta_attn + delta_mlp)
            return depth_attention(self.attnres_q_final, completed)

        h = x
        x0 = x
        for l, blk in enumerate(self.blocks):
            if self.resid_lambdas is not None:
                h = self.resid_lambdas[l] * h + self.x0_lambdas[l] * x0
            h = blk(h, self.rope_cos, self.rope_sin, qctx)
        return h

    def _apply_feedback_injection(self, x: torch.Tensor, s: torch.Tensor, qctx: dict) -> torch.Tensor:
        """Exact LoRM 4-line feedback: x + W(rms_norm(shift(s))), strictly causal (t=0 -> 0).

        When `feedback_norm_match=True`, multiplies W(rms_norm(shift(s))) by detached RMS(x) so
        feedback matches the scale of tied N(0, 0.02) embeddings instead of drowning x by 20x.
        """
        s_shift = torch.zeros_like(s)
        s_shift[:, 1:, :] = s[:, :-1, :]
        s_norm = _rms_norm_no_param(s_shift)
        fb = self.fb_proj(s_norm, qctx)
        if self.cfg.feedback_norm_match:
            x_rms = x.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(x.dtype)
            fb = fb * x_rms
        return x + fb

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        feedback_passes: int | None = None,
        feedback_active: bool | None = None,
    ) -> torch.Tensor:
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        x = F.embedding(tokens, emb_w)

        if self.cfg.use_latent_feedback:
            if feedback_passes is not None:
                # Explicit K-pass parallel prefill / eval (K=1: no feedback, K=2: train-matched, K=3: 2 feedback rounds)
                s = self.forward_blocks(x, qctx)
                for _ in range(max(0, feedback_passes - 1)):
                    x_fb = self._apply_feedback_injection(x, s, qctx)
                    s = self.forward_blocks(x_fb, qctx)
                h = s
            else:
                # Training / default eval behavior
                do_fb = True if feedback_active is None else bool(feedback_active)
                if do_fb:
                    with torch.no_grad():
                        s = self.forward_blocks(x, qctx)
                    x_fb = self._apply_feedback_injection(x, s, qctx)
                    h = self.forward_blocks(x_fb, qctx)
                else:
                    h = self.forward_blocks(x, qctx)
        else:
            h = self.forward_blocks(x, qctx)

        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    @torch.no_grad()
    def forward_latent_feedback_sequential(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
    ) -> torch.Tensor:
        """Exact autoregressive 1x-decode Latent Feedback with KV cache & 1 cached vector s[t-1].

        Used to verify exact recurrent decode quality vs parallel 2-pass / 3-pass prefill!
        """
        assert self.cfg.use_latent_feedback
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        L = self.cfg.layers
        x_all = F.embedding(tokens, emb_w)  # (B, T, D)

        k_caches = [torch.empty(B, self.cfg.kv_heads, T, self.cfg.head_dim, device=tokens.device, dtype=x_all.dtype) for _ in range(L)]
        v_caches = [torch.empty(B, self.cfg.kv_heads, T, self.cfg.head_dim, device=tokens.device, dtype=x_all.dtype) for _ in range(L)]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=tokens.device, dtype=x_all.dtype)

        prev_s = torch.zeros(B, 1, self.cfg.dim, device=tokens.device, dtype=x_all.dtype)
        for t in range(T):
            xt = x_all[:, t : t + 1, :]
            if t > 0:
                fb = self.fb_proj(_rms_norm_no_param(prev_s), qctx)
                if self.cfg.feedback_norm_match:
                    x_rms = xt.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(xt.dtype)
                    fb = fb * x_rms
                xt = xt + fb

            if self.cfg.use_block_attnres:
                completed = [xt]
                for l, blk in enumerate(self.blocks):
                    h_attn_in = xt if l == 0 else depth_attention(self.attnres_q_attn[l - 1], completed)
                    q, k, v = blk.attn.project_qkv_pos(blk.norm1(h_attn_in), t, self.rope_cos, self.rope_sin, qctx)
                    k_caches[l][:, :, t : t + 1, :] = k
                    v_caches[l][:, :, t : t + 1, :] = v
                    delta_attn = blk.attn.attend_cached(q, k_caches[l][:, :, : t + 1, :], v_caches[l][:, :, : t + 1, :], qctx)
                    h_mlp_in = depth_attention(self.attnres_q_mlp[l], completed + [delta_attn])
                    delta_mlp = blk.mlp(blk.norm2(h_mlp_in), qctx)
                    completed.append(delta_attn + delta_mlp)
                st = depth_attention(self.attnres_q_final, completed)
            else:
                h = xt
                x0 = xt
                for l, blk in enumerate(self.blocks):
                    if self.resid_lambdas is not None:
                        h = self.resid_lambdas[l] * h + self.x0_lambdas[l] * x0
                    q, k, v = blk.attn.project_qkv_pos(blk.norm1(h), t, self.rope_cos, self.rope_sin, qctx)
                    k_caches[l][:, :, t : t + 1, :] = k
                    v_caches[l][:, :, t : t + 1, :] = v
                    h = h + blk.attn.attend_cached(q, k_caches[l][:, :, : t + 1, :], v_caches[l][:, :, : t + 1, :], qctx)
                    h = h + blk.mlp(blk.norm2(h), qctx)
                st = h

            prev_s = st
            ht = self.final_norm(st)
            if qctx["mode"] == "w4a8":
                ht = quantize_a8_per_token(ht)
            logits_out[:, t : t + 1, :] = F.linear(ht, emb_w)
        return logits_out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_emb_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n)


# ---------------------------------------------------------------------------
# Deterministic Per-Parameter Name-Seeded Init Parity
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_name_seeded(model: Phase3LM, seed: int) -> None:
    """Initialize every parameter deterministically from (seed, param_name).

    Guarantees 100% bit-identical initial weights on all shared layers across every Gate 3A arm!
    """
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale":
            p.zero_()
        elif name == "resid_lambdas":
            p.fill_(1.0)
        elif name == "x0_lambdas":
            p.zero_()
        elif "attnres_q_" in name:
            # Strict zero-init per Kimi Block AttnRes (arXiv:2603.15031)
            p.zero_()
        elif name == "fb_proj.weight" and model.cfg.feedback_norm_match:
            # Zero-init so step 0 starts cleanly on the baseline trajectory
            p.zero_()
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32)
            w.normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


# ---------------------------------------------------------------------------
# Exact FLOP / MAC Accounting & Causality Unit Tests
# ---------------------------------------------------------------------------

def compute_exact_macs_per_token(cfg: Phase3Config) -> dict[str, float]:
    """Exact forward/training MACs per token for fair equal-FLOP step matching."""
    D = cfg.dim
    L = cfg.layers
    H = cfg.heads
    KVH = cfg.kv_heads
    Dh = cfg.head_dim
    M = cfg.mlp_hidden
    T = cfg.seq_len
    V = cfg.vocab_size

    # Per-layer linear MACs: q(D*H*Dh) + k(D*KVH*Dh) + v(D*KVH*Dh) + o(H*Dh*D) + SwiGLU(3*D*M)
    attn_lin = D * (H * Dh + 2 * KVH * Dh + H * Dh)
    # Causal attention SDPA average sequence length is (T + 1) / 2 -> 2 * H * Dh * (T + 1) / 2 = H * Dh * (T + 1)
    # (Use full T * H * Dh for QK^T + PV causal triangle: 2 * 0.5 * T * H * Dh = T * H * Dh)
    attn_sdpa = T * H * Dh
    mlp_lin = 3 * D * M

    # Block AttnRes depth-attention overhead (tiny, included for exactness)
    attnres_macs = 0.0
    if cfg.use_block_attnres:
        # attn layers l=1..L-1 see l+1 sources; mlp layers l=0..L-1 see l+2 sources; final sees L+1 sources
        n_sources_total = sum(l + 1 for l in range(1, L)) + sum(l + 2 for l in range(L)) + (L + 1)
        # 2 MACs per source*D (key dot query + weighted sum)
        attnres_macs = 2.0 * n_sources_total * D

    blocks_fwd = L * (attn_lin + attn_sdpa + mlp_lin) + attnres_macs
    lm_head_fwd = D * V
    base_fwd = blocks_fwd + lm_head_fwd

    if cfg.use_latent_feedback:
        p = cfg.feedback_drop_prob
        fb_proj_macs = D * D
        # Active microbatch (prob 1-p): no_grad blocks_fwd + (fwd + bwd = 3x) of (base_fwd + fb_proj)
        active_train = blocks_fwd + 3.0 * (base_fwd + fb_proj_macs)
        # Dropped microbatch (prob p): 3x base_fwd
        drop_train = 3.0 * base_fwd
        train_macs = (1.0 - p) * active_train + p * drop_train
        infer_decode_macs = base_fwd + fb_proj_macs  # 1x decode + 1 cached vector projection!
        infer_prefill_2pass_macs = blocks_fwd + base_fwd + fb_proj_macs
    else:
        train_macs = 3.0 * base_fwd
        infer_decode_macs = base_fwd
        infer_prefill_2pass_macs = base_fwd

    return {
        "blocks_fwd_macs": float(blocks_fwd),
        "lm_head_fwd_macs": float(lm_head_fwd),
        "base_fwd_macs": float(base_fwd),
        "train_macs_per_tok": float(train_macs),
        "infer_decode_macs_per_tok": float(infer_decode_macs),
        "infer_prefill_macs_per_tok": float(infer_prefill_2pass_macs),
    }


@torch.no_grad()
def verify_strict_causality(model: Phase3LM, device: torch.device, label: str = "") -> None:
    """Verify ZERO future-token leakage for every token prefix t < split_pos."""
    model.eval()
    T = min(32, model.cfg.seq_len)
    split = T // 2
    g = torch.Generator(device="cpu").manual_seed(12345)
    x1 = torch.randint(1, model.cfg.vocab_size, (2, T), generator=g).to(device)
    x2 = x1.clone()
    x2[:, split:] = torch.randint(1, model.cfg.vocab_size, (2, T - split), generator=g).to(device)

    kwargs = {"feedback_passes": 2} if model.cfg.use_latent_feedback else {}
    y1 = model(x1, **kwargs)
    y2 = model(x2, **kwargs)

    max_leak = float((y1[:, :split, :] - y2[:, :split, :]).abs().max().item())
    max_future = float((y1[:, split:, :] - y2[:, split:, :]).abs().max().item())
    assert max_leak < 1e-4, f"CAUSALITY VIOLATION in {label}: max_leak={max_leak}"
    assert max_future > 1e-2, f"Model ignored mutated future tokens in {label}: diff={max_future}"
    print(f"[Causality PASS] {label:22s} | max_prefix_leak={max_leak:.2e} | future_diff={max_future:.3f}", flush=True)
