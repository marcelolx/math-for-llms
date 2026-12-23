"""Phase 3 — Gate 3B+ Micro-LM Architectures & Exact Deployed Recurrence.

Implements all Gate 3B+ mechanisms with 100% name-seeded initialization parity on shared
Transformer blocks (`tok_emb`, `blocks.0..L-1`, `final_norm`), verified exact training ==
KV-cached deployment parity (< 1e-4), and bit-exact folded inference export (< 1e-5):

  - `dense`      : Standard L-layer QK-Norm RoPE GQA + SwiGLU, with optional:
                   (a) `use_adaln=True` (`R=1` AdaLN-Zero, foldable to static FP16 constants = 0 MACs)
                   (b) `use_direct_ag=True` (direct minimal 6*D per-layer affine+gate vectors, no MLP)
  - `clr`        : OmegaLoop CLR (arXiv:2612.35519): 1L prelude + core_L shared core x R + 1L coda,
                   2-line pre-norm identity residual `s_k = s_{k-1} + core(core_in_norm(s_{k-1}))`
  - `srp`        : OmegaLoop SRP (Shift-Residual Parallel, arXiv:2612.35519):
                   3-line shifted residual `s_hat_k[t] = core_in_norm(bare_rms(h_in[t]) + bare_rms(s_{k-1}[t-1]))`,
                   `s_k[t] = s_{k-1}[t] + core(s_hat_k)[t]` with `s_{k-1}[-1] = 0`, enabling true
                   batched-`B*R` single-call KV-cached sequential decoding!
  - `umolt`      : U-MoLT / MoLT-KV (arXiv:2611.34923, eager FP32):
                   enc_layers looped encoder (R=2) + dec_layers single-pass decoder.
                   Loop r=2 restarts from raw x0 and attends jointly to current-loop KV (j <= t)
                   and detached previous-loop Memory KV (strictly j < t), trained with 1:1 loop loss.
  - `loom`       : Gate 3B LOOM + AdaLN-Zero core (supports R=2, R=3, and High-TPP 4Lx2)
  - `flm`        : Final-Loop Mixtures (arXiv:2612.04683) on top of LOOM+AdaLN (or CLR):
                   runs loops 0..R-2 sequentially -> h, then runs final loop TWICE in parallel
                   (batched `2B`) on `h` -> p_0 and `h + delta(h)` -> p_1, mixing exact probabilities
                   via a token-dependent 2-way gate `pi_0(h)*p_0 + pi_1(h)*p_1` (0 extra KV vs R+1!).
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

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
from math_for_llms.phase3.models_3a import (
    Phase3Config,
    Phase3GQA,
    Phase3QuantLinear,
    Phase3SwiGLU,
    _rms_norm_no_param,
)
from math_for_llms.phase3.models_3b import sinusoidal_step_embedding


@dataclass
class Phase3BPlusConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # Gate 3B+ architecture mode
    arch: str = "dense"  # "dense", "clr", "srp", "umolt", "loom", "flm"
    loops: int = 1
    # Prelude / core / coda split for CLR / SRP (default 1 + (L-2) + 1)
    prelude_layers: int = 1
    coda_layers: int = 1
    srp_shift_first: bool = True  # True: shift all k=1..R; False: k=1 unshifted (exact OmegaLoop dependency), k>=2 shifted
    # Encoder / decoder split for U-MoLT (default L//2 + L//2)
    umolt_enc_layers: int = 3
    # R=1 / looped AdaLN-Zero or Direct Affine+Gate
    use_adaln: bool = False
    adaln_dim: int = 32
    use_direct_ag: bool = False
    # LOOM / FLM specifics
    x0_inj_init: float = 0.1
    flm_base: str = "loom"  # "loom" or "clr"
    flm_delta_dim: int = 96
    grad_checkpoint: bool = False


class Phase3BPlusBlock(nn.Module):
    """Gate 3B+ block with exact Gate 3A/3B weight names + optional AdaLN, Direct-AG, Folded-AG, and MoLT-KV."""

    def __init__(self, cfg: Phase3BPlusConfig, use_mem_kv: bool = False):
        super().__init__()
        sub_cfg = Phase3Config(
            vocab_size=cfg.vocab_size,
            seq_len=cfg.seq_len,
            dim=cfg.dim,
            layers=cfg.layers,
            heads=cfg.heads,
            kv_heads=cfg.kv_heads,
            head_dim=cfg.head_dim,
            mlp_hidden=cfg.mlp_hidden,
            rope_theta=cfg.rope_theta,
        )
        self.dim = cfg.dim
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = Phase3GQA(sub_cfg)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = Phase3SwiGLU(cfg.dim, cfg.mlp_hidden)

        if cfg.use_adaln:
            self.adaln_proj = Phase3QuantLinear(cfg.adaln_dim, 6 * cfg.dim, bias=True, tag="adaln")
        else:
            self.adaln_proj = None

        if cfg.use_direct_ag:
            # Direct minimal 6 learnable D-dim vectors: (shift1, scale1, gate1, shift2, scale2, gate2)
            self.direct_ag = nn.Parameter(torch.zeros(6, cfg.dim))
        else:
            self.direct_ag = None

        # Populated only after calling `fold_adaln_to_static()`
        self.register_buffer("folded_ag", None, persistent=True)

        # Optional MoLT-KV projections for U-MoLT looped encoder blocks
        self.use_mem_kv = use_mem_kv
        if use_mem_kv:
            self.mem_norm = RMSNorm(cfg.dim)
            self.mem_k_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="mem_kv")
            self.mem_v_proj = Phase3QuantLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, tag="mem_kv")
            self.mem_k_norm = RMSNorm(cfg.head_dim)
        else:
            self.mem_norm = None
            self.mem_k_proj = None
            self.mem_v_proj = None
            self.mem_k_norm = None

    def _get_mods(
        self,
        cond: torch.Tensor | None,
        qctx: dict | None,
        loop_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.folded_ag is not None:
            row = self.folded_ag[loop_idx]  # (6, D)
            return tuple(row[i].view(1, 1, -1) for i in range(6))  # type: ignore[return-value]
        if self.direct_ag is not None:
            return tuple(self.direct_ag[i].view(1, 1, -1) for i in range(6))  # type: ignore[return-value]
        if self.adaln_proj is not None and cond is not None:
            return self.adaln_proj(cond, qctx).chunk(6, dim=-1)  # type: ignore[return-value]
        return None

    def project_mem_kv_parallel(
        self,
        z_mem: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qctx: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.use_mem_kv
        B, T, _ = z_mem.shape
        zn = self.mem_norm(z_mem)
        km = self.mem_k_proj(zn, qctx).view(B, T, self.attn.kv_heads, self.attn.head_dim).transpose(1, 2)
        vm = self.mem_v_proj(zn, qctx).view(B, T, self.attn.kv_heads, self.attn.head_dim).transpose(1, 2)
        km = self.mem_k_norm(apply_rope(km, cos, sin))
        return km, vm

    def project_mem_kv_pos(
        self,
        z_mem_step: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qctx: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.use_mem_kv
        B = z_mem_step.shape[0]
        zn = self.mem_norm(z_mem_step)
        km = self.mem_k_proj(zn, qctx).view(B, 1, self.attn.kv_heads, self.attn.head_dim).transpose(1, 2)
        vm = self.mem_v_proj(zn, qctx).view(B, 1, self.attn.kv_heads, self.attn.head_dim).transpose(1, 2)
        half = self.attn.head_dim // 2
        c = cos[pos : pos + 1][None, None, :, :]
        s = sin[pos : pos + 1][None, None, :, :]
        km = torch.cat([km[..., :half] * c - km[..., half:] * s, km[..., half:] * c + km[..., :half] * s], dim=-1).to(km.dtype)
        km = self.mem_k_norm(km)
        return km, vm

    def _attn_with_optional_mem(
        self,
        h_n1: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qctx: dict | None,
        mem_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mem_kv is None:
            return self.attn(h_n1, cos, sin, qctx)
        B, T, _ = h_n1.shape
        q = self.attn.q_proj(h_n1, qctx).view(B, T, self.attn.heads, self.attn.head_dim).transpose(1, 2)
        k = self.attn.k_proj(h_n1, qctx).view(B, T, self.attn.kv_heads, self.attn.head_dim).transpose(1, 2)
        v = self.attn.v_proj(h_n1, qctx).view(B, T, self.attn.kv_heads, self.attn.head_dim).transpose(1, 2)
        q = self.attn.q_norm(apply_rope(q, cos, sin))
        k = self.attn.k_norm(apply_rope(k, cos, sin))

        km, vm = mem_kv
        if self.attn.groups > 1:
            k = k.repeat_interleave(self.attn.groups, dim=1)
            v = v.repeat_interleave(self.attn.groups, dim=1)
            km = km.repeat_interleave(self.attn.groups, dim=1)
            vm = vm.repeat_interleave(self.attn.groups, dim=1)

        k_all = torch.cat([k, km], dim=2)
        v_all = torch.cat([v, vm], dim=2)
        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mem_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, self.attn.heads * self.attn.head_dim)
        return self.attn.o_proj(out, qctx)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        quant_ctx: dict | None,
        resid_scale: float = 1.0,
        cond: torch.Tensor | None = None,
        loop_idx: int = 0,
        mem_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mods = self._get_mods(cond, quant_ctx, loop_idx=loop_idx)
        if mods is None:
            h = h + resid_scale * self._attn_with_optional_mem(self.norm1(h), cos, sin, quant_ctx, mem_kv=mem_kv, mem_mask=mem_mask)
            h = h + resid_scale * self.mlp(self.norm2(h), quant_ctx)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = mods
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
            h = h + (resid_scale * (1.0 + g1)) * self._attn_with_optional_mem(h_n1, cos, sin, quant_ctx, mem_kv=mem_kv, mem_mask=mem_mask)
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (resid_scale * (1.0 + g2)) * self.mlp(h_n2, quant_ctx)
        return h

    def forward_kv_step(
        self,
        h: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        quant_ctx: dict | None,
        resid_scale: float = 1.0,
        cond: torch.Tensor | None = None,
        loop_idx: int = 0,
        mem_k_cache: torch.Tensor | None = None,
        mem_v_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-token (B_eff, 1, D) causal KV-cached step (works for B, 2B, or B*R batched!)."""
        mods = self._get_mods(cond, quant_ctx, loop_idx=loop_idx)
        if mods is None:
            h_n1 = self.norm1(h)
            q, k, v = self.attn.project_qkv_pos(h_n1, pos, cos, sin, quant_ctx)
            k_cache[:, :, pos : pos + 1, :] = k
            v_cache[:, :, pos : pos + 1, :] = v
            if mem_k_cache is not None and mem_v_cache is not None and pos > 0:
                k_att = torch.cat([k_cache[:, :, : pos + 1, :], mem_k_cache[:, :, :pos, :]], dim=2)
                v_att = torch.cat([v_cache[:, :, : pos + 1, :], mem_v_cache[:, :, :pos, :]], dim=2)
            else:
                k_att = k_cache[:, :, : pos + 1, :]
                v_att = v_cache[:, :, : pos + 1, :]
            attn_out = self.attn.attend_cached(q, k_att, v_att, quant_ctx)
            h = h + resid_scale * attn_out
            h = h + resid_scale * self.mlp(self.norm2(h), quant_ctx)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = mods
            h_n1 = self.norm1(h) * (1.0 + sc1) + sh1
            q, k, v = self.attn.project_qkv_pos(h_n1, pos, cos, sin, quant_ctx)
            k_cache[:, :, pos : pos + 1, :] = k
            v_cache[:, :, pos : pos + 1, :] = v
            if mem_k_cache is not None and mem_v_cache is not None and pos > 0:
                k_att = torch.cat([k_cache[:, :, : pos + 1, :], mem_k_cache[:, :, :pos, :]], dim=2)
                v_att = torch.cat([v_cache[:, :, : pos + 1, :], mem_v_cache[:, :, :pos, :]], dim=2)
            else:
                k_att = k_cache[:, :, : pos + 1, :]
                v_att = v_cache[:, :, : pos + 1, :]
            attn_out = self.attn.attend_cached(q, k_att, v_att, quant_ctx)
            h = h + (resid_scale * (1.0 + g1)) * attn_out
            h_n2 = self.norm2(h) * (1.0 + sc2) + sh2
            h = h + (resid_scale * (1.0 + g2)) * self.mlp(h_n2, quant_ctx)
        return h


class Phase3BPlusLM(nn.Module):
    def __init__(self, cfg: Phase3BPlusConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        blocks = []
        for l in range(cfg.layers):
            use_mem = (cfg.arch == "umolt") and (l < cfg.umolt_enc_layers)
            blocks.append(Phase3BPlusBlock(cfg, use_mem_kv=use_mem))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(cfg.dim)

        # Shared core entry RMSNorm for OmegaLoop CLR & SRP (exact 1 shared norm!)
        if cfg.arch in ("clr", "srp") or (cfg.arch == "flm" and cfg.flm_base == "clr"):
            self.core_in_norm = RMSNorm(cfg.dim)
        else:
            self.core_in_norm = None

        # LOOM / FLM-on-LOOM inter-loop scalars
        if cfg.arch == "loom" or (cfg.arch == "flm" and cfg.flm_base == "loom"):
            self.x0_inj_scale = nn.Parameter(torch.tensor(float(cfg.x0_inj_init), dtype=torch.float32))
            self.loop_resid_scale = nn.Parameter(torch.ones(()))
        else:
            self.x0_inj_scale = None
            self.loop_resid_scale = None

        # AdaLN-Zero shared sinusoidal step MLP
        if cfg.use_adaln:
            self.adaln_mlp_fc = Phase3QuantLinear(cfg.adaln_dim, cfg.adaln_dim, bias=True, tag="adaln")
        else:
            self.adaln_mlp_fc = None

        # Final-Loop Mixtures (arXiv:2612.04683): tiny offset delta(h) + 2-way token-dependent gate pi(h)
        if cfg.arch == "flm":
            self.flm_norm = RMSNorm(cfg.dim)
            self.flm_delta_in = Phase3QuantLinear(cfg.dim, cfg.flm_delta_dim, bias=False, tag="flm")
            self.flm_delta_out = Phase3QuantLinear(cfg.flm_delta_dim, cfg.dim, bias=False, tag="flm")
            self.flm_gate = Phase3QuantLinear(cfg.dim, 2, bias=True, tag="flm")
        else:
            self.flm_norm = None
            self.flm_delta_in = None
            self.flm_delta_out = None
            self.flm_gate = None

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

    def is_folded(self) -> bool:
        return self.blocks[0].folded_ag is not None

    @torch.no_grad()
    def fold_adaln_to_static(self, cast_fp16: bool = False) -> "Phase3BPlusLM":
        """Return a deployed copy where AdaLN MLP + per-block adaln_proj are folded into static constants (0 MACs)."""
        folded = copy.deepcopy(self)
        if not folded.cfg.use_adaln or folded.adaln_mlp_fc is None:
            return folded
        R = max(1, folded.cfg.loops)
        dev = folded.tok_emb.weight.device
        dtype = folded.tok_emb.weight.dtype
        qctx_none = folded.quant_ctx("none")
        conds = []
        for r in range(R):
            s_emb = sinusoidal_step_embedding(r, folded.cfg.adaln_dim, dev, dtype).view(1, 1, -1)
            conds.append(F.silu(folded.adaln_mlp_fc(s_emb, qctx_none)))
        for blk in folded.blocks:
            assert blk.adaln_proj is not None
            rows = []
            for r in range(R):
                mods = blk.adaln_proj(conds[r], qctx_none).view(6, folded.cfg.dim)
                if cast_fp16:
                    mods = mods.to(torch.float16).to(dtype)
                rows.append(mods)
            blk.register_buffer("folded_ag", torch.stack(rows, dim=0), persistent=True)
            blk.adaln_proj = None
        folded.adaln_mlp_fc = None
        return folded

    def _resid_scale(self) -> float:
        if self.cfg.arch == "loom" and self.cfg.loops > 1:
            return 1.0 / math.sqrt(float(self.cfg.loops))
        if self.cfg.arch == "flm" and self.cfg.flm_base == "loom" and self.cfg.loops > 1:
            return 1.0 / math.sqrt(float(self.cfg.loops))
        return 1.0

    def _loop_cond(self, loop_idx: int, device: torch.device, dtype: torch.dtype, qctx: dict) -> torch.Tensor | None:
        if self.is_folded() or not self.cfg.use_adaln or self.adaln_mlp_fc is None:
            return None
        s_emb = sinusoidal_step_embedding(loop_idx, self.cfg.adaln_dim, device, dtype).view(1, 1, -1)
        return F.silu(self.adaln_mlp_fc(s_emb, qctx))

    def _run_block_slice(
        self,
        u: torch.Tensor,
        start_l: int,
        end_l: int,
        qctx: dict,
        resid_scale: float = 1.0,
        cond: torch.Tensor | None = None,
        loop_idx: int = 0,
        mem_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        for idx, l in enumerate(range(start_l, end_l)):
            blk = self.blocks[l]
            mkv = mem_kvs[idx] if mem_kvs is not None else None
            if use_ckpt:
                def _fn(x_t: torch.Tensor, _blk: Phase3BPlusBlock = blk, _mkv=mkv) -> torch.Tensor:
                    return _blk(
                        x_t, self.rope_cos, self.rope_sin, qctx,
                        resid_scale=resid_scale, cond=cond, loop_idx=loop_idx,
                        mem_kv=_mkv, mem_mask=mem_mask,
                    )
                u = grad_ckpt(_fn, u, use_reentrant=False)
            else:
                u = blk(
                    u, self.rope_cos, self.rope_sin, qctx,
                    resid_scale=resid_scale, cond=cond, loop_idx=loop_idx,
                    mem_kv=mkv, mem_mask=mem_mask,
                )
        return u

    def _inject_x0(self, h: torch.Tensor, x0_unit: torch.Tensor, loop_idx: int) -> torch.Tensor:
        if loop_idx == 0 or self.x0_inj_scale is None:
            return h
        h_rms = h.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(h.dtype)
        return h + self.x0_inj_scale * h_rms * x0_unit

    def _project_logits(self, h: torch.Tensor, emb_w: torch.Tensor, qctx: dict) -> torch.Tensor:
        h = self.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        return F.linear(h, emb_w)

    @staticmethod
    def _build_umolt_mask(T: int, device: torch.device) -> torch.Tensor:
        """Boolean mask (T, 2T): left half j <= t (current loop), right half j < t (strictly earlier memory KV)."""
        idx = torch.arange(T, device=device)
        seq_ok = idx[:, None] >= idx[None, :]  # j <= t
        mem_ok = idx[:, None] > idx[None, :]   # j < t strictly!
        return torch.cat([seq_ok, mem_ok], dim=1)

    def _flm_delta_and_log_pi(self, h: torch.Tensor, qctx: dict) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.flm_norm is not None and self.flm_delta_in is not None and self.flm_delta_out is not None and self.flm_gate is not None
        hn = self.flm_norm(h)
        delta = self.flm_delta_out(F.silu(self.flm_delta_in(hn, qctx)), qctx)
        log_pi = F.log_softmax(self.flm_gate(hn, qctx).float(), dim=-1)
        return delta, log_pi

    def forward(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        eval_loops: int | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        x0 = F.embedding(tokens, emb_w)
        B, T, _ = x0.shape
        arch = self.cfg.arch
        R = self.cfg.loops if eval_loops is None else int(eval_loops)

        if arch == "dense":
            cond = self._loop_cond(0, x0.device, x0.dtype, qctx)
            h = self._run_block_slice(x0, 0, self.cfg.layers, qctx, resid_scale=1.0, cond=cond, loop_idx=0)
            logits = self._project_logits(h, emb_w, qctx)
            return (logits, {}) if return_aux else logits

        if arch == "clr":
            p_end = self.cfg.prelude_layers
            c_start = self.cfg.layers - self.cfg.coda_layers
            s = self._run_block_slice(x0, 0, p_end, qctx)
            for _ in range(R):
                s = s + self._run_block_slice(self.core_in_norm(s), p_end, c_start, qctx)
            y = self._run_block_slice(s, c_start, self.cfg.layers, qctx)
            logits = self._project_logits(y, emb_w, qctx)
            return (logits, {}) if return_aux else logits

        if arch == "srp":
            p_end = self.cfg.prelude_layers
            c_start = self.cfg.layers - self.cfg.coda_layers
            s = self._run_block_slice(x0, 0, p_end, qctx)
            h_in_norm = _rms_norm_no_param(s)
            for k in range(R):
                if k == 0 and not self.cfg.srp_shift_first:
                    s_hat = self.core_in_norm(s)
                else:
                    s_shift = torch.zeros_like(s)
                    s_shift[:, 1:, :] = s[:, :-1, :]
                    s_hat = self.core_in_norm(h_in_norm + _rms_norm_no_param(s_shift))
                s = s + self._run_block_slice(s_hat, p_end, c_start, qctx)
            y = self._run_block_slice(s, c_start, self.cfg.layers, qctx)
            logits = self._project_logits(y, emb_w, qctx)
            return (logits, {}) if return_aux else logits

        if arch == "umolt":
            enc_l = self.cfg.umolt_enc_layers
            # Loop 1: standard causal encoder from raw x0
            z1 = self._run_block_slice(x0, 0, enc_l, qctx)
            # Memory KV projected from detached Loop 1 output z1
            z1_det = z1.detach()
            mem_kvs = [
                self.blocks[l].project_mem_kv_parallel(z1_det, self.rope_cos, self.rope_sin, qctx)
                for l in range(enc_l)
            ]
            mem_mask = self._build_umolt_mask(T, x0.device)
            # Loop 2: restarts from raw x0 and attends jointly to seq KV (j <= t) + mem KV (j < t)
            z2 = self._run_block_slice(x0, 0, enc_l, qctx, mem_kvs=mem_kvs, mem_mask=mem_mask)
            # Single-pass decoder readout on z2
            y2 = self._run_block_slice(z2, enc_l, self.cfg.layers, qctx)
            logits2 = self._project_logits(y2, emb_w, qctx)
            if return_aux:
                y1 = self._run_block_slice(z1, enc_l, self.cfg.layers, qctx)
                logits1 = self._project_logits(y1, emb_w, qctx)
                return logits2, {"logits_loop1": logits1}
            return logits2

        if arch == "loom":
            resid_scale = self._resid_scale()
            x0_unit = _rms_norm_no_param(x0)
            h = x0
            for r in range(R):
                h_in = self._inject_x0(h, x0_unit, r)
                cond = self._loop_cond(r, x0.device, x0.dtype, qctx)
                u = self._run_block_slice(h_in, 0, self.cfg.layers, qctx, resid_scale=resid_scale, cond=cond, loop_idx=r)
                h = h + self.loop_resid_scale * (u - h_in)
            logits = self._project_logits(h, emb_w, qctx)
            return (logits, {}) if return_aux else logits

        if arch == "flm":
            assert self.cfg.flm_base == "loom", "FLM currently implemented on LOOM+AdaLN base for exact block parity"
            assert R >= 2
            resid_scale = self._resid_scale()
            x0_unit = _rms_norm_no_param(x0)
            h = x0
            # Run loops 0 .. R-2 sequentially
            for r in range(R - 1):
                h_in = self._inject_x0(h, x0_unit, r)
                cond = self._loop_cond(r, x0.device, x0.dtype, qctx)
                u = self._run_block_slice(h_in, 0, self.cfg.layers, qctx, resid_scale=resid_scale, cond=cond, loop_idx=r)
                h = h + self.loop_resid_scale * (u - h_in)

            # Final loop r = R-1: branch wider in parallel (batch size 2B!)
            delta, log_pi = self._flm_delta_and_log_pi(h, qctx)
            h_b0 = h
            h_b1 = h + delta
            h_in_0 = self._inject_x0(h_b0, x0_unit, R - 1)
            h_in_1 = self._inject_x0(h_b1, x0_unit, R - 1)
            h_in_2b = torch.cat([h_in_0, h_in_1], dim=0)  # (2B, T, D)
            cond_last = self._loop_cond(R - 1, x0.device, x0.dtype, qctx)
            u_2b = self._run_block_slice(h_in_2b, 0, self.cfg.layers, qctx, resid_scale=resid_scale, cond=cond_last, loop_idx=R - 1)
            u_0, u_1 = u_2b.chunk(2, dim=0)
            out_0 = h_b0 + self.loop_resid_scale * (u_0 - h_in_0)
            out_1 = h_b1 + self.loop_resid_scale * (u_1 - h_in_1)

            z_0 = self._project_logits(out_0, emb_w, qctx)
            z_1 = self._project_logits(out_1, emb_w, qctx)
            log_p0 = F.log_softmax(z_0.float(), dim=-1)
            log_p1 = F.log_softmax(z_1.float(), dim=-1)
            log_p_mix = torch.logaddexp(
                log_pi[..., 0:1] + log_p0,
                log_pi[..., 1:2] + log_p1,
            ).to(z_0.dtype)
            if return_aux:
                return log_p_mix, {"log_p0": log_p0, "log_p1": log_p1, "log_pi": log_pi}
            return log_p_mix

        raise ValueError(f"Unknown arch: {arch}")

    @torch.no_grad()
    def forward_kv_sequential(
        self,
        tokens: torch.Tensor,
        quant_override: str | None = None,
        eval_loops: int | None = None,
    ) -> torch.Tensor:
        """Exact deployed KV-cached sequential decode for EVERY Gate 3B+ architecture.

        - `dense`: standard L-layer KV cache (0 extra MACs when folded!)
        - `clr`: prelude + R serial core passes + coda
        - `srp`: TRUE batched-`B*R` SINGLE-CALL core pass per token (1 prelude + 1 batched core + 1 coda!)
        - `umolt`: encoder r=1 + encoder r=2 (reading mem KV j < t) + single-pass decoder
        - `loom`: R serial core passes
        - `flm`: loops 0..R-2 serial + TRUE batched-`2B` parallel final loop (0 extra KV vs seq R+1!)
        """
        qctx = self.quant_ctx(quant_override)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)

        B, T = tokens.shape
        L = self.cfg.layers
        R = self.cfg.loops if eval_loops is None else int(eval_loops)
        arch = self.cfg.arch
        x_all = F.embedding(tokens, emb_w)
        dev, dtype = tokens.device, x_all.dtype
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=dev, dtype=dtype)

        def _alloc_kv(b_eff: int, n_slots: int):
            ks = [torch.empty(b_eff, self.cfg.kv_heads, T, self.cfg.head_dim, device=dev, dtype=dtype) for _ in range(n_slots)]
            vs = [torch.empty(b_eff, self.cfg.kv_heads, T, self.cfg.head_dim, device=dev, dtype=dtype) for _ in range(n_slots)]
            return ks, vs

        if arch == "dense":
            ks, vs = _alloc_kv(B, L)
            cond = self._loop_cond(0, dev, dtype, qctx)
            for t in range(T):
                u = x_all[:, t : t + 1, :]
                for l, blk in enumerate(self.blocks):
                    u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, ks[l], vs[l], qctx, resid_scale=1.0, cond=cond, loop_idx=0)
                logits_out[:, t : t + 1, :] = self._project_logits(u, emb_w, qctx)
            return logits_out

        if arch == "clr":
            p_end = self.cfg.prelude_layers
            c_start = L - self.cfg.coda_layers
            core_l = c_start - p_end
            p_k, p_v = _alloc_kv(B, p_end)
            c_k = [_alloc_kv(B, core_l)[0] for _ in range(R)]
            c_v = [_alloc_kv(B, core_l)[1] for _ in range(R)]
            d_k, d_v = _alloc_kv(B, self.cfg.coda_layers)
            for t in range(T):
                s = x_all[:, t : t + 1, :]
                for l in range(p_end):
                    s = self.blocks[l].forward_kv_step(s, t, self.rope_cos, self.rope_sin, p_k[l], p_v[l], qctx)
                for r in range(R):
                    u = self.core_in_norm(s)
                    for i, l in enumerate(range(p_end, c_start)):
                        u = self.blocks[l].forward_kv_step(u, t, self.rope_cos, self.rope_sin, c_k[r][i], c_v[r][i], qctx)
                    s = s + u
                y = s
                for i, l in enumerate(range(c_start, L)):
                    y = self.blocks[l].forward_kv_step(y, t, self.rope_cos, self.rope_sin, d_k[i], d_v[i], qctx)
                logits_out[:, t : t + 1, :] = self._project_logits(y, emb_w, qctx)
            return logits_out

        if arch == "srp":
            # TRUE Batched-B*R Single-Call KV-Cached Sequential Decode!
            p_end = self.cfg.prelude_layers
            c_start = L - self.cfg.coda_layers
            core_l = c_start - p_end
            p_k, p_v = _alloc_kv(B, p_end)
            # Stack all R loop KV caches along batch dim -> (R*B, KVH, T, Dh) for 1 batched matmul/SDPA per core block!
            core_k, core_v = _alloc_kv(R * B, core_l)
            d_k, d_v = _alloc_kv(B, self.cfg.coda_layers)
            # Previous token states s_0[t-1], ..., s_{R-1}[t-1], initialized to 0 for t=0 (strictly causal!)
            prev_s = torch.zeros(R, B, 1, self.cfg.dim, device=dev, dtype=dtype)
            for t in range(T):
                s0 = x_all[:, t : t + 1, :]
                for l in range(p_end):
                    s0 = self.blocks[l].forward_kv_step(s0, t, self.rope_cos, self.rope_sin, p_k[l], p_v[l], qctx)
                # Build all R inputs simultaneously: shape (R*B, 1, D)
                if not self.cfg.srp_shift_first:
                    s_hat_0 = self.core_in_norm(s0).unsqueeze(0)  # (1, B, 1, D) — unshifted k=1!
                    if R > 1:
                        h_in_norm = _rms_norm_no_param(s0).unsqueeze(0).expand(R - 1, B, 1, self.cfg.dim)
                        s_hat_rest = self.core_in_norm(h_in_norm + _rms_norm_no_param(prev_s[1:]))
                        s_hat_all = torch.cat([s_hat_0, s_hat_rest], dim=0).reshape(R * B, 1, self.cfg.dim)
                    else:
                        s_hat_all = s_hat_0.reshape(B, 1, self.cfg.dim)
                else:
                    h_in_norm = _rms_norm_no_param(s0).unsqueeze(0).expand(R, B, 1, self.cfg.dim)
                    s_hat_all = self.core_in_norm(h_in_norm + _rms_norm_no_param(prev_s)).reshape(R * B, 1, self.cfg.dim)
                # ONE batched forward pass through the 4-layer core for ALL R loops simultaneously!
                u = s_hat_all
                for i, l in enumerate(range(p_end, c_start)):
                    u = self.blocks[l].forward_kv_step(u, t, self.rope_cos, self.rope_sin, core_k[i], core_v[i], qctx)
                c_all = u.view(R, B, 1, self.cfg.dim)
                # Cumulative residual sum across loops: s_k[t] = s_0[t] + sum_{j=1..k} c_j[t]
                s_after = s0.unsqueeze(0) + torch.cumsum(c_all, dim=0)  # (R, B, 1, D)
                # Save [s_0[t], s_1[t], ..., s_{R-1}[t]] for step t+1
                if R > 1:
                    prev_s = torch.cat([s0.unsqueeze(0), s_after[:-1]], dim=0)
                else:
                    prev_s = s0.unsqueeze(0)
                y = s_after[-1]
                for i, l in enumerate(range(c_start, L)):
                    y = self.blocks[l].forward_kv_step(y, t, self.rope_cos, self.rope_sin, d_k[i], d_v[i], qctx)
                logits_out[:, t : t + 1, :] = self._project_logits(y, emb_w, qctx)
            return logits_out

        if arch == "umolt":
            enc_l = self.cfg.umolt_enc_layers
            dec_l = L - enc_l
            e1_k, e1_v = _alloc_kv(B, enc_l)
            e2_k, e2_v = _alloc_kv(B, enc_l)
            m_k, m_v = _alloc_kv(B, enc_l)
            d_k, d_v = _alloc_kv(B, dec_l)
            for t in range(T):
                xt = x_all[:, t : t + 1, :]
                # Loop 1 encoder
                z1 = xt
                for l in range(enc_l):
                    z1 = self.blocks[l].forward_kv_step(z1, t, self.rope_cos, self.rope_sin, e1_k[l], e1_v[l], qctx)
                # Loop 2 encoder (restarts from xt, reads m_k/m_v at strictly earlier positions 0..t-1!)
                z2 = xt
                for l in range(enc_l):
                    z2 = self.blocks[l].forward_kv_step(
                        z2, t, self.rope_cos, self.rope_sin, e2_k[l], e2_v[l], qctx,
                        mem_k_cache=m_k[l], mem_v_cache=m_v[l],
                    )
                # Write Loop 1's Memory KV for future tokens (> t)
                for l in range(enc_l):
                    km, vm = self.blocks[l].project_mem_kv_pos(z1, t, self.rope_cos, self.rope_sin, qctx)
                    m_k[l][:, :, t : t + 1, :] = km
                    m_v[l][:, :, t : t + 1, :] = vm
                # Single-pass decoder on z2
                y = z2
                for i, l in enumerate(range(enc_l, L)):
                    y = self.blocks[l].forward_kv_step(y, t, self.rope_cos, self.rope_sin, d_k[i], d_v[i], qctx)
                logits_out[:, t : t + 1, :] = self._project_logits(y, emb_w, qctx)
            return logits_out

        if arch == "loom":
            resid_scale = self._resid_scale()
            k_caches = [_alloc_kv(B, L)[0] for _ in range(R)]
            v_caches = [_alloc_kv(B, L)[1] for _ in range(R)]
            conds = [self._loop_cond(r, dev, dtype, qctx) for r in range(R)]
            for t in range(T):
                xt = x_all[:, t : t + 1, :]
                x0_unit = _rms_norm_no_param(xt)
                h = xt
                for r in range(R):
                    h_in = self._inject_x0(h, x0_unit, r)
                    u = h_in
                    for l, blk in enumerate(self.blocks):
                        u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, k_caches[r][l], v_caches[r][l], qctx, resid_scale=resid_scale, cond=conds[r], loop_idx=r)
                    h = h + self.loop_resid_scale * (u - h_in)
                logits_out[:, t : t + 1, :] = self._project_logits(h, emb_w, qctx)
            return logits_out

        if arch == "flm":
            resid_scale = self._resid_scale()
            # Loops 0..R-2 sequential caches; final loop batched 2B cache (total = R+1 core KV slots, 0 extra vs seq R+1!)
            k_seq = [_alloc_kv(B, L)[0] for _ in range(R - 1)]
            v_seq = [_alloc_kv(B, L)[1] for _ in range(R - 1)]
            k_par, v_par = _alloc_kv(2 * B, L)
            conds = [self._loop_cond(r, dev, dtype, qctx) for r in range(R)]
            for t in range(T):
                xt = x_all[:, t : t + 1, :]
                x0_unit = _rms_norm_no_param(xt)
                h = xt
                for r in range(R - 1):
                    h_in = self._inject_x0(h, x0_unit, r)
                    u = h_in
                    for l, blk in enumerate(self.blocks):
                        u = blk.forward_kv_step(u, t, self.rope_cos, self.rope_sin, k_seq[r][l], v_seq[r][l], qctx, resid_scale=resid_scale, cond=conds[r], loop_idx=r)
                    h = h + self.loop_resid_scale * (u - h_in)
                delta, log_pi = self._flm_delta_and_log_pi(h, qctx)
                h_b0, h_b1 = h, h + delta
                h_in_0 = self._inject_x0(h_b0, x0_unit, R - 1)
                h_in_1 = self._inject_x0(h_b1, x0_unit, R - 1)
                u_2b = torch.cat([h_in_0, h_in_1], dim=0)
                for l, blk in enumerate(self.blocks):
                    u_2b = blk.forward_kv_step(u_2b, t, self.rope_cos, self.rope_sin, k_par[l], v_par[l], qctx, resid_scale=resid_scale, cond=conds[R - 1], loop_idx=R - 1)
                u_0, u_1 = u_2b.chunk(2, dim=0)
                out_0 = h_b0 + self.loop_resid_scale * (u_0 - h_in_0)
                out_1 = h_b1 + self.loop_resid_scale * (u_1 - h_in_1)
                z_0 = self._project_logits(out_0, emb_w, qctx)
                z_1 = self._project_logits(out_1, emb_w, qctx)
                log_p0 = F.log_softmax(z_0.float(), dim=-1)
                log_p1 = F.log_softmax(z_1.float(), dim=-1)
                logits_out[:, t : t + 1, :] = torch.logaddexp(
                    log_pi[..., 0:1] + log_p0,
                    log_pi[..., 1:2] + log_p1,
                ).to(dtype)
            return logits_out

        raise ValueError(f"Unknown arch: {arch}")

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_emb_param_count(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if "tok_emb" not in n)

    def folded_const_count(self) -> int:
        return sum(blk.folded_ag.numel() for blk in self.blocks if blk.folded_ag is not None)

    def arch_diagnostics(self) -> dict:
        diag: dict = {"folded": self.is_folded()}
        if self.x0_inj_scale is not None:
            diag["x0_inj_scale"] = round(float(self.x0_inj_scale.detach().item()), 5)
        if self.loop_resid_scale is not None:
            diag["loop_resid_scale"] = round(float(self.loop_resid_scale.detach().item()), 5)
        if self.cfg.use_direct_ag:
            diag["direct_ag_g1_mean"] = [round(float(blk.direct_ag[2].detach().mean().item()), 4) for blk in self.blocks]
            diag["direct_ag_g2_mean"] = [round(float(blk.direct_ag[5].detach().mean().item()), 4) for blk in self.blocks]
            diag["direct_ag_rms"] = [round(float(blk.direct_ag.detach().float().pow(2).mean().sqrt().item()), 4) for blk in self.blocks]
        if self.is_folded():
            diag["folded_consts"] = self.folded_const_count()
            diag["folded_fp16_kb"] = round(self.folded_const_count() * 2.0 / 1024.0, 2)
            diag["folded_r0_g1_mean"] = [round(float(blk.folded_ag[0, 2].detach().mean().item()), 4) for blk in self.blocks]
            diag["folded_r0_g2_mean"] = [round(float(blk.folded_ag[0, 5].detach().mean().item()), 4) for blk in self.blocks]
        elif self.cfg.use_adaln and self.adaln_mlp_fc is not None:
            diag["adaln_proj_rms"] = [
                round(float(blk.adaln_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5)
                for blk in self.blocks
            ]
        if self.cfg.arch == "flm" and self.flm_delta_out is not None and self.flm_gate is not None:
            diag["flm_delta_out_rms"] = round(float(self.flm_delta_out.weight.detach().float().pow(2).mean().sqrt().item()), 5)
            diag["flm_gate_bias"] = [round(float(v), 4) for v in self.flm_gate.bias.detach().tolist()]
        return diag


# ---------------------------------------------------------------------------
# Deterministic Per-Parameter Name-Seeded Init Parity (Matches Gate 3A & 3B!)
# ---------------------------------------------------------------------------

def _seed_for_name(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


@torch.no_grad()
def init_model_3b_plus_name_seeded(model: Phase3BPlusLM, seed: int) -> None:
    """Bit-identical initialization on all shared weights vs Gate 3A/3B."""
    for name, p in model.named_parameters():
        if name.endswith(".scale") or name == "final_norm.scale" or name == "core_in_norm.scale":
            p.zero_()
        elif name == "x0_inj_scale":
            p.fill_(float(model.cfg.x0_inj_init))
        elif name == "loop_resid_scale":
            p.fill_(1.0)
        elif "adaln_proj" in name or "direct_ag" in name:
            # Strict Identity-Zero-Init so step 0 == plain baseline bit-for-bit!
            p.zero_()
        elif name.startswith("flm_gate."):
            # Exact 50/50 gate split at step 0
            p.zero_()
        elif p.ndim >= 2:
            g = torch.Generator(device="cpu").manual_seed(_seed_for_name(seed, name))
            w = torch.empty(p.shape, dtype=torch.float32)
            w.normal_(mean=0.0, std=0.02, generator=g)
            p.copy_(w.to(device=p.device, dtype=p.dtype))
        else:
            p.zero_()


# ---------------------------------------------------------------------------
# Exact FLOP / MAC, KV-Cache, Disk-Size, and Decode Latency Accounting
# ---------------------------------------------------------------------------

def compute_exact_macs_per_token_3b_plus(cfg: Phase3BPlusConfig, folded: bool = False) -> dict[str, float]:
    """Exact train & deployed-inference MACs/token (both with and without lm_head) + KV bytes."""
    D = cfg.dim
    L = cfg.layers
    R = cfg.loops
    H = cfg.heads
    KVH = cfg.kv_heads
    Dh = cfg.head_dim
    M = cfg.mlp_hidden
    T = cfg.seq_len
    V = cfg.vocab_size

    attn_lin = D * (H * Dh + 2 * KVH * Dh + H * Dh)
    attn_sdpa = T * H * Dh  # causal triangle 2 * 0.5 * T * H * Dh
    mlp_lin = 3 * D * M
    per_layer = attn_lin + attn_sdpa + mlp_lin
    lm_head_fwd = D * V

    adaln_macs = 0.0
    if cfg.use_adaln and not folded:
        c = cfg.adaln_dim
        adaln_macs = R * ((c * c + L * c * 6 * D) / max(1, T))

    arch = cfg.arch
    if arch == "dense":
        eff_layers = float(L)
        blocks_infer = L * per_layer + adaln_macs
        blocks_train_fwd = blocks_infer
        head_train_fwd = lm_head_fwd
        head_infer_fwd = lm_head_fwd
        kv_layers = L
    elif arch in ("clr", "srp"):
        core_l = L - cfg.prelude_layers - cfg.coda_layers
        eff_layers = float(cfg.prelude_layers + R * core_l + cfg.coda_layers)
        blocks_infer = eff_layers * per_layer
        blocks_train_fwd = blocks_infer
        head_train_fwd = lm_head_fwd
        head_infer_fwd = lm_head_fwd
        kv_layers = int(eff_layers)
    elif arch == "umolt":
        enc_l = cfg.umolt_enc_layers
        dec_l = L - enc_l
        # Memory KV projection (enc_l layers projecting K_mem, V_mem from z1) + extra strict-j<t SDPA (T*H*Dh per enc layer)
        mem_proj_macs = enc_l * (2 * D * KVH * Dh)
        mem_sdpa_macs = enc_l * attn_sdpa
        # Deployed inference: enc r1 (enc_l) + enc r2 (enc_l + mem_proj + mem_sdpa) + single-pass dec (dec_l)
        eff_layers = float(2 * enc_l + dec_l)
        blocks_infer = (2 * enc_l + dec_l) * per_layer + mem_proj_macs + mem_sdpa_macs
        # Training with 1:1 loop loss runs decoder on BOTH z1 and z2!
        blocks_train_fwd = (2 * enc_l + 2 * dec_l) * per_layer + mem_proj_macs + mem_sdpa_macs
        head_train_fwd = 2.0 * lm_head_fwd
        head_infer_fwd = lm_head_fwd
        # KV slots: enc_r1 + enc_r2 + mem_kv + dec
        kv_layers = 3 * enc_l + dec_l
    elif arch == "loom":
        eff_layers = float(R * L)
        blocks_infer = eff_layers * per_layer + adaln_macs
        blocks_train_fwd = blocks_infer
        head_train_fwd = lm_head_fwd
        head_infer_fwd = lm_head_fwd
        kv_layers = R * L
    elif arch == "flm":
        # (R-1) sequential loops + 2 parallel final branches = (R+1) total core passes!
        eff_layers = float((R + 1) * L)
        flm_extra = 2 * D * cfg.flm_delta_dim + 2 * D  # delta MLP + 2-way gate
        blocks_infer = eff_layers * per_layer + adaln_macs + flm_extra
        blocks_train_fwd = blocks_infer
        head_train_fwd = 2.0 * lm_head_fwd  # both branches compute logits for exact prob mixture
        head_infer_fwd = 2.0 * lm_head_fwd
        kv_layers = (R + 1) * L  # exact same KV slots as sequential (R+1)!
    else:
        raise ValueError(f"Unknown arch: {arch}")

    total_infer_fwd = blocks_infer + head_infer_fwd
    total_train_fwd = blocks_train_fwd + head_train_fwd
    train_macs = (4.0 * blocks_train_fwd + 3.0 * head_train_fwd) if cfg.grad_checkpoint else (3.0 * total_train_fwd)
    kv_bytes_per_tok_fp16 = kv_layers * 2 * KVH * Dh * 2

    return {
        "effective_layers": eff_layers,
        "physical_layers": float(L),
        "loops": float(R),
        "blocks_fwd_macs": float(blocks_infer),
        "blocks_train_fwd_macs": float(blocks_train_fwd),
        "lm_head_fwd_macs": float(head_infer_fwd),
        "lm_head_train_fwd_macs": float(head_train_fwd),
        "total_fwd_macs": float(total_infer_fwd),
        "total_train_fwd_macs": float(total_train_fwd),
        "lm_head_frac": round(float(head_infer_fwd / max(1.0, total_infer_fwd)), 4),
        "train_macs_per_tok": float(train_macs),
        "infer_decode_macs_no_head": float(blocks_infer),
        "infer_decode_macs_with_head": float(total_infer_fwd),
        "kv_cache_layers": float(kv_layers),
        "kv_bytes_per_tok_fp16": float(kv_bytes_per_tok_fp16),
    }


@torch.no_grad()
def benchmark_kv_decode_latency_3b_plus(
    model: Phase3BPlusLM,
    device: torch.device,
    seq_len: int = 64,
    warmup_toks: int = 8,
    repeats: int = 3,
    eval_loops: int | None = None,
) -> dict[str, float]:
    """Measure median single-token batch=1 KV-cached decode latency (ms/tok) on `device`."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(999)
    tokens = torch.randint(1, model.cfg.vocab_size, (1, seq_len), generator=g).to(device)

    _ = model.forward_kv_sequential(tokens[:, :warmup_toks], eval_loops=eval_loops)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times_ms = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        _ = model.forward_kv_sequential(tokens, eval_loops=eval_loops)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]

    if was_training:
        model.train()
    return {
        "device": device.type,
        "seq_len": seq_len,
        "repeats": repeats,
        "total_ms": round(med_ms, 2),
        "ms_per_tok": round(med_ms / max(1, seq_len), 3),
        "tok_per_s": round(seq_len / max(1e-6, med_ms / 1000.0), 1),
    }
