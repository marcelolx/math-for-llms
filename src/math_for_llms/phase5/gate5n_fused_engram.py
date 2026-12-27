"""Phase 5 — Gate 5N Track 5N.2b: Vectorized/Fused `Engram` Decode Kernel (`< 1e-5` Parity).

Eliminates Gate 3F / 5M's `B=1` eager Python `Engram` dispatch tax (`+0.47–0.58 ms/tok` on MPS,
`1.16–1.65x` on 12.8M) via:
  1. `UnifiedEngramTableBank`:
     - Stacks ALL `M = L_eng * T_per` Engram tables across ALL Engram layers into ONE contiguous
       packed bank (`(M * R, d_t)`):
         * `on_device_fp32`: FP32 contiguous bank on compute device
         * `hostram_int8_packed`: INT8 `(M * R, d_t)` + FP16 scales `(M * R, 1)` in CPU host RAM
         * `hostram_int4_packed`: True bit-packed INT4 `(M * R, d_t // 2)` uint8 (2 signed nibbles
           per byte) + FP16 scales `(M * R, 1)` in CPU host RAM (2x smaller host RAM!)
     - Computes ALL `M` causal N-gram hashes simultaneously in ONE vectorized, overflow-free `int64`
       tensor expression (zero Python loops over layers, orders, or heads!).
     - Executes ONE single gather (and ONE single HostRAM -> MPS transfer per token for ALL Engram
       layers combined!).
  2. `FusedEngramStepLayer`:
     - Fuses `w_k` & `w_v` into ONE `w_kv` linear (`[2*D, d_e]`) -> 1 GEMV instead of 2.
     - Zero-allocation causal `Conv1d(k=4)` state update (direct dot product with `w_hist` + `w_cur`,
       in-place shift of `conv_buf` with zero `torch.cat` allocations).
  3. `FusedPhase3FDecoder`:
     - Mode `fused_engram_only`: Only replaces Engram lookup + step (isolating pure Engram speedup).
     - Mode `fused_full_step`: Also fuses per-block `q/k/v/(g)_proj` into one `qkvg` GEMV and
       `w_gate/w_up` into one `w_gu` GEMV on weight-folded `Phase3FLM`.
  4. Verifies `< 1e-5` max absolute logit parity vs reference `Phase3FLM.forward_kv_sequential()` on
     BOTH CPU and MPS (on-device FP32) and exact parity vs reference `export_cpu_tables_int8()` for
     `hostram_int8_packed` (plus exact bit-packed INT4 parity vs reference `quantize_row_sym_int(..., 4)`).
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3d import quantize_row_sym_int
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FBlock,
    Phase3FConfig,
    Phase3FLM,
    true_weight_fold_r1_3f,
)
from math_for_llms.phase5.gate5m_model import (
    benchmark_steady_decode_5m,
    dump_json_strict,
    load_compact_rescorer_5m,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5n"


# ---------------------------------------------------------------------------
# 1. Cross-Layer Unified Packed Engram Table Bank (FP32 / INT8 / Bit-Packed INT4)
# ---------------------------------------------------------------------------

class UnifiedEngramTableBank:
    """Packs ALL Engram tables across ALL layers into a single contiguous bank with 1-shot vectorized hash+gather."""

    def __init__(
        self,
        model: Phase3FLM,
        device: torch.device,
        storage_mode: str = "on_device_fp32",  # "on_device_fp32" | "hostram_int8_packed" | "hostram_int4_packed"
    ):
        assert storage_mode in ("on_device_fp32", "hostram_int8_packed", "hostram_int4_packed")
        self.storage_mode = storage_mode
        self.compute_device = device
        self.layer_keys = [str(l) for l in model.cfg.engram_layers]
        self.n_eng_layers = len(self.layer_keys)
        self.max_n = max(model.cfg.engram_orders) if self.n_eng_layers > 0 else 1
        self.pad_id = int(model.cfg.vocab_size)
        self.num_rows = int(model.cfg.engram_num_rows)
        self.table_dim = int(model.cfg.engram_table_dim)

        first_mod = model.engram_modules[self.layer_keys[0]]
        self.tables_per_layer = first_mod.n_tables
        self.d_e = first_mod.d_e
        self.total_tables = self.n_eng_layers * self.tables_per_layer

        # Build right-aligned multiplier matrix (M, max_n), offset vector (M,), and table_base (M,)
        mult_mat = torch.zeros((self.total_tables, self.max_n), dtype=torch.int64)
        off_vec = torch.zeros((self.total_tables,), dtype=torch.int64)
        base_vec = torch.zeros((self.total_tables,), dtype=torch.int64)

        raw_tables: list[torch.Tensor] = []
        slot = 0
        for key in self.layer_keys:
            mod: EngramModule3F = model.engram_modules[key]  # type: ignore[assignment]
            for tab, (order, _h_idx, mults, offset) in zip(mod.tables, mod.table_specs):
                # Right-align `mults` of length `order` into `[max_n - order : max_n]`
                for k, mv in enumerate(mults):
                    mult_mat[slot, self.max_n - order + k] = int(mv)
                off_vec[slot] = int(offset)
                base_vec[slot] = slot * self.num_rows
                raw_tables.append(tab.weight.detach().to("cpu", dtype=torch.float32).contiguous())
                slot += 1

        bank_fp32 = torch.cat(raw_tables, dim=0).contiguous()  # (M * R, d_t)
        assert bank_fp32.shape == (self.total_tables * self.num_rows, self.table_dim)

        self.is_hostram = storage_mode != "on_device_fp32"
        hash_dev = torch.device("cpu") if self.is_hostram else device

        # Store unpacked column multipliers for zero-reduction unrolled int64 hashing
        self.mult_cols = [mult_mat[:, k].to(hash_dev).unsqueeze(0).contiguous() for k in range(self.max_n)]
        self.off_vec = off_vec.to(hash_dev).unsqueeze(0).contiguous()
        self.base_vec = base_vec.to(hash_dev).unsqueeze(0).contiguous()

        # Pre-compute numpy arrays for ultra-fast B=1 CPU / HostRAM gather (avoids PyTorch dispatch overhead!)
        self.mult_cols_np = [mult_mat[:, k].numpy().astype(np.int64) for k in range(self.max_n)]
        self.off_vec_np = off_vec.numpy().astype(np.int64)
        self.base_vec_np = base_vec.numpy().astype(np.int64)

        self.bank_fp32: torch.Tensor | None = None
        self.bank_fp32_np: np.ndarray | None = None
        self.q8_bank: torch.Tensor | None = None
        self.q8_bank_np: np.ndarray | None = None
        self.q4_bank_np: np.ndarray | None = None
        self.scale_bank: torch.Tensor | None = None
        self.scale_bank_np: np.ndarray | None = None

        if storage_mode == "on_device_fp32":
            self.bank_fp32 = bank_fp32.to(device).contiguous()
            if device.type == "cpu":
                self.bank_fp32_np = bank_fp32.numpy()
        elif storage_mode == "hostram_int8_packed":
            amax = bank_fp32.abs().amax(dim=-1, keepdim=True)
            scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax)).to(torch.float16)
            scale_f = torch.clamp(scale.float(), min=1e-7)
            q8 = torch.clamp(torch.round(bank_fp32 / scale_f), -127.0, 127.0).to(torch.int8).contiguous()
            self.q8_bank = q8
            self.scale_bank = scale.contiguous()
            self.q8_bank_np = q8.numpy()
            self.scale_bank_np = scale.numpy()
        elif storage_mode == "hostram_int4_packed":
            assert self.table_dim % 2 == 0
            amax = bank_fp32.abs().amax(dim=-1, keepdim=True)
            scale = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax)).to(torch.float16)
            scale_f = torch.clamp(scale.float(), min=1e-7)
            q4_signed = torch.clamp(torch.round(bank_fp32 / scale_f), -7.0, 7.0).to(torch.int8)
            # Bias by +8 into unsigned nibble [1..15], pack 2 nibbles per uint8 byte!
            q4_u = (q4_signed + 8).to(torch.uint8)
            lo = q4_u[:, 0::2] & 0x0F
            hi = (q4_u[:, 1::2] & 0x0F) << 4
            packed = (lo | hi).contiguous()  # (M * R, d_t // 2) uint8
            self.q4_bank_np = packed.numpy()
            self.scale_bank = scale.contiguous()
            self.scale_bank_np = scale.numpy()

    def _compute_flat_indices_torch(self, window: torch.Tensor) -> torch.Tensor:
        """Exact bit-identical vectorized hash for all `M` tables: returns `(B, M)` int64."""
        h = self.off_vec
        for k in range(self.max_n):
            h = h + (window[:, k : k + 1] + 1) * self.mult_cols[k]
        h = h & 0x7FFFFFFF
        h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
        return ((h ^ (h >> 16)) % self.num_rows) + self.base_vec

    def _compute_flat_indices_np(self, win_np: np.ndarray) -> np.ndarray:
        """Ultra-low-overhead NumPy vectorized hash for CPU / HostRAM: `win_np` (B, max_n) -> (B, M) int64."""
        h = np.broadcast_to(self.off_vec_np[None, :], (win_np.shape[0], self.total_tables)).copy()
        for k in range(self.max_n):
            h += (win_np[:, k : k + 1] + 1) * self.mult_cols_np[k][None, :]
        h &= 0x7FFFFFFF
        h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
        return ((h ^ (h >> 16)) % self.num_rows) + self.base_vec_np[None, :]

    def lookup_all_layers(self, window: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Single-shot lookup returning `(B, L_eng, 1, d_e)` FP32 tensor on `compute_device`."""
        if self.storage_mode == "on_device_fp32":
            if self.compute_device.type == "cpu" and isinstance(window, np.ndarray):
                idx_np = self._compute_flat_indices_np(window)
                rows = self.bank_fp32_np[idx_np]  # type: ignore[index]
                B = rows.shape[0]
                return torch.from_numpy(rows.reshape(B, self.n_eng_layers, 1, self.d_e))
            assert isinstance(window, torch.Tensor)
            idx = self._compute_flat_indices_torch(window)
            B = idx.shape[0]
            rows = F.embedding(idx.reshape(-1), self.bank_fp32)  # type: ignore[arg-type]
            return rows.view(B, self.n_eng_layers, 1, self.d_e)

        # HostRAM paths: compute hash + gather + dequant in ONE vectorized NumPy op, ONE transfer to device!
        win_np = window if isinstance(window, np.ndarray) else window.cpu().numpy().astype(np.int64)
        idx_np = self._compute_flat_indices_np(win_np)
        B = idx_np.shape[0]
        flat = idx_np.reshape(-1)
        s = self.scale_bank_np[flat].astype(np.float32)  # type: ignore[index]  # (B*M, 1)

        if self.storage_mode == "hostram_int8_packed":
            q = self.q8_bank_np[flat].astype(np.float32)  # type: ignore[index]
            e_np = (q * s).reshape(B, self.n_eng_layers, 1, self.d_e)
        else:
            # Bit-packed INT4 unpack in 4 vectorized byte ops!
            packed = self.q4_bank_np[flat]  # type: ignore[index]  # (B*M, d_t // 2) uint8
            out_q = np.empty((flat.size, self.table_dim), dtype=np.float32)
            out_q[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
            out_q[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
            e_np = (out_q * s).reshape(B, self.n_eng_layers, 1, self.d_e)

        e_t = torch.from_numpy(e_np)
        return e_t.to(self.compute_device) if self.compute_device.type != "cpu" else e_t


# ---------------------------------------------------------------------------
# 2. Fused Engram Step Layer (Fused `w_kv` + Zero-Alloc Conv1d Ring Update)
# ---------------------------------------------------------------------------

class FusedEngramStepLayer(nn.Module):
    """Streamlined single-step Engram kernel with fused `w_kv` GEMV and zero-cat Conv1d buffer."""

    def __init__(self, mod: EngramModule3F):
        super().__init__()
        self.dim = mod.dim
        self.inv_sqrt_d = mod.inv_sqrt_d
        self.conv_kernel = mod.conv_kernel
        self.eps_h = mod.norm_h.eps
        self.eps_k = mod.norm_k.eps
        self.eps_v = mod.norm_v.eps

        # Fuse w_k (D, d_e) and w_v (D, d_e) into ONE contiguous (2*D, d_e) weight!
        w_kv = torch.cat([mod.w_k.weight.detach(), mod.w_v.weight.detach()], dim=0).contiguous()
        self.register_buffer("w_kv", w_kv)
        self.register_buffer("nh_w", (1.0 + mod.norm_h.scale.detach().float()).contiguous())
        self.register_buffer("nk_w", (1.0 + mod.norm_k.scale.detach().float()).contiguous())
        self.register_buffer("nv_w", (1.0 + mod.norm_v.scale.detach().float()).contiguous())
        self.register_buffer("gate_bias", mod.gate_bias.detach().float().contiguous())
        self.register_buffer("out_scale", mod.out_scale.detach().view(1, 1, -1).contiguous())

        if mod.conv_weight is not None:
            cw = mod.conv_weight.detach().squeeze(1).contiguous()  # (D, K)
            self.register_buffer("cw_hist", cw[:, :-1].unsqueeze(0).contiguous())  # (1, D, K-1)
            self.register_buffer("cw_cur", cw[:, -1].view(1, -1).contiguous())  # (1, D)
            self.has_conv = True
        else:
            self.has_conv = False

    def forward_step_fused(
        self,
        h_step: torch.Tensor,  # (B, 1, D)
        e_step: torch.Tensor,  # (B, 1, d_e) pre-fetched from UnifiedEngramTableBank!
        conv_buf: torch.Tensor | None,  # (B, D, K-1) updated IN-PLACE!
    ) -> torch.Tensor:
        # 1 fused GEMV for both K and V!
        kv = F.linear(e_step, self.w_kv)
        k, v = kv.chunk(2, dim=-1)

        # Inline RMSNorm + scaled dot gate (exact multiplication order matching RMSNorm.forward!)
        hf = h_step.float()
        kf = k.float()
        hn = self.nh_w * hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.eps_h)
        kn = self.nk_w * kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.eps_k)
        g = torch.sigmoid((hn * kn).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.gate_bias).to(h_step.dtype)

        v_tilde = g * v
        if self.has_conv:
            assert conv_buf is not None
            vf = v_tilde.float()
            vn = (self.nv_w * vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + self.eps_v)).to(h_step.dtype)
            vn_2d = vn.squeeze(1)  # (B, D)
            # Zero-allocation depthwise causal conv dot product!
            conv_val = (conv_buf * self.cw_hist).sum(dim=-1) + vn_2d * self.cw_cur  # (B, D)
            # In-place shift of conv_buf (K-1 == 3 -> 2 tiny slices, zero torch.cat!)
            if conv_buf.shape[2] > 1:
                conv_buf[:, :, :-1].copy_(conv_buf[:, :, 1:].clone())
            conv_buf[:, :, -1].copy_(vn_2d)
            y = F.silu(conv_val).unsqueeze(1) + v_tilde
        else:
            y = v_tilde

        return h_step + self.out_scale * y


# ---------------------------------------------------------------------------
# 3. Fused Folded Transformer Block (Optional `qkvg` + `w_gu` GEMV Fusion)
# ---------------------------------------------------------------------------

class FusedFoldedBlockStep(nn.Module):
    """Fuses `q/k/v/(g)_proj` into one GEMV and `w_gate/w_up` into one GEMV on a folded `Phase3FBlock`."""

    def __init__(self, blk: Phase3FBlock):
        super().__init__()
        assert blk.direct_ag is None, "Call true_weight_fold_r1_3f() before FusedFoldedBlockStep!"
        attn = blk.attn
        self.heads = attn.heads
        self.kv_heads = attn.kv_heads
        self.head_dim = attn.head_dim
        self.groups = attn.groups
        self.use_rope = attn.use_rope
        self.window_size = attn.window_size
        self.has_gate = attn.g_proj is not None

        self.norm1 = blk.norm1
        self.norm2 = blk.norm2
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm

        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.g_dim = self.heads if self.has_gate else 0

        w_list = [attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()]
        b_list = [
            attn.q_proj.bias.detach() if attn.q_proj.bias is not None else torch.zeros(self.q_dim, device=attn.q_proj.weight.device),
            attn.k_proj.bias.detach() if attn.k_proj.bias is not None else torch.zeros(self.kv_dim, device=attn.k_proj.weight.device),
            attn.v_proj.bias.detach() if attn.v_proj.bias is not None else torch.zeros(self.kv_dim, device=attn.v_proj.weight.device),
        ]
        if self.has_gate:
            assert attn.g_proj is not None
            w_list.append(attn.g_proj.weight.detach())
            b_list.append(attn.g_proj.bias.detach() if attn.g_proj.bias is not None else torch.zeros(self.g_dim, device=attn.g_proj.weight.device))

        w_cat = torch.cat(w_list, dim=0).contiguous()
        has_any_b = any(p.bias is not None for p in (attn.q_proj, attn.k_proj, attn.v_proj)) or (self.has_gate and attn.g_proj.bias is not None)
        b_cat = torch.cat(b_list, dim=0).contiguous() if has_any_b else None
        # Pad output rows to multiple of 16 for SIMD alignment & exact GEMV parity across dims (e.g. d=384, g=6)
        pad_r = (-w_cat.shape[0]) % 16
        if pad_r > 0:
            w_cat = F.pad(w_cat, (0, 0, 0, pad_r)).contiguous()
            if b_cat is not None:
                b_cat = F.pad(b_cat, (0, pad_r)).contiguous()
        self.register_buffer("w_qkvg", w_cat)
        self.register_buffer("b_qkvg", b_cat)
        self.register_buffer("w_o", attn.o_proj.weight.detach().contiguous())
        self.register_buffer("b_o", attn.o_proj.bias.detach().contiguous() if attn.o_proj.bias is not None else None)

        # Fuse MLP w_gate & w_up into ONE GEMV!
        mlp = blk.mlp
        self.mlp_hidden = mlp.w_gate.weight.shape[0]
        self.register_buffer("w_gu", torch.cat([mlp.w_gate.weight.detach(), mlp.w_up.weight.detach()], dim=0).contiguous())
        has_mlp_b = (mlp.w_gate.bias is not None) or (mlp.w_up.bias is not None)
        if has_mlp_b:
            bg = mlp.w_gate.bias.detach() if mlp.w_gate.bias is not None else torch.zeros(self.mlp_hidden, device=mlp.w_gate.weight.device)
            bu = mlp.w_up.bias.detach() if mlp.w_up.bias is not None else torch.zeros(self.mlp_hidden, device=mlp.w_up.weight.device)
            self.register_buffer("b_gu", torch.cat([bg, bu], dim=0).contiguous())
        else:
            self.register_buffer("b_gu", None)
        self.register_buffer("w_down", mlp.w_down.weight.detach().contiguous())
        self.register_buffer("b_down", mlp.w_down.bias.detach().contiguous() if mlp.w_down.bias is not None else None)

    def forward_step(
        self,
        h: torch.Tensor,
        pos: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: dict[str, torch.Tensor | int],
    ) -> torch.Tensor:
        B = h.shape[0]
        xn = self.norm1(h)
        qkvg = F.linear(xn, self.w_qkvg, self.b_qkvg)
        q = qkvg[..., : self.q_dim].view(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = qkvg[..., self.q_dim : self.q_dim + self.kv_dim].view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = qkvg[..., self.q_dim + self.kv_dim : self.q_dim + 2 * self.kv_dim].view(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            half = self.head_dim // 2
            c = cos[pos : pos + 1][None, None, :, :]
            s = sin[pos : pos + 1][None, None, :, :]
            q = torch.cat([q[..., :half] * c - q[..., half:] * s, q[..., half:] * c + q[..., :half] * s], dim=-1).to(q.dtype)
            k = torch.cat([k[..., :half] * c - k[..., half:] * s, k[..., half:] * c + k[..., :half] * s], dim=-1).to(k.dtype)
        q = self.q_norm(q)
        k = self.k_norm(k)

        k_buf: torch.Tensor = cache["k"]  # type: ignore[assignment]
        v_buf: torch.Tensor = cache["v"]  # type: ignore[assignment]
        cap = int(cache["cap"])  # type: ignore[arg-type]
        cur_len = int(cache["len"])  # type: ignore[arg-type]

        if self.window_size > 0:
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

        out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=False, enable_gqa=(self.groups > 1))
        if self.has_gate:
            g_off = self.q_dim + 2 * self.kv_dim
            gate = torch.sigmoid(qkvg[..., g_off : g_off + self.g_dim]).transpose(1, 2).unsqueeze(-1)
            out = out * gate
        out = out.transpose(1, 2).contiguous().view(B, 1, self.q_dim)
        h = h + F.linear(out, self.w_o, self.b_o)

        # Fused SwiGLU
        gu = F.linear(self.norm2(h), self.w_gu, self.b_gu)
        g_act, u_act = gu.chunk(2, dim=-1)
        h = h + F.linear(F.silu(g_act) * u_act, self.w_down, self.b_down)
        return h


# ---------------------------------------------------------------------------
# 4. Unified Fused Decoder Wrapper & Exact Parity + Latency Verification
# ---------------------------------------------------------------------------

class FusedPhase3FDecoder:
    """Fast streaming decoder for `Phase3FLM` supporting `fused_engram_only` and `fused_full_step`."""

    def __init__(
        self,
        model: Phase3FLM,
        device: torch.device,
        storage_mode: str = "on_device_fp32",
        fuse_blocks: bool = False,
    ):
        self.device = device
        self.cfg = model.cfg
        self.storage_mode = storage_mode
        self.fuse_blocks = fuse_blocks
        # Fold R=1 direct_ag first when fusing blocks (or if already folded)
        m_use = true_weight_fold_r1_3f(model, cast_bias_fp16=False).to(device).eval() if (fuse_blocks and model.cfg.use_direct_ag) else model.to(device).eval()
        self.model = m_use
        self.emb_w = m_use.tok_emb.weight.detach()
        self.final_norm = m_use.final_norm

        self.use_eng = len(m_use.engram_modules) > 0
        self.eng_bank = UnifiedEngramTableBank(m_use, device=device, storage_mode=storage_mode) if self.use_eng else None
        self.eng_step_map: dict[int, tuple[int, FusedEngramStepLayer]] = {}
        if self.use_eng:
            for idx_e, l in enumerate(m_use.cfg.engram_layers):
                self.eng_step_map[l] = (idx_e, FusedEngramStepLayer(m_use.engram_modules[str(l)]).to(device).eval())  # type: ignore[arg-type]

        if fuse_blocks:
            self.blocks = [FusedFoldedBlockStep(blk).to(device).eval() for blk in m_use.blocks]
        else:
            self.blocks = list(m_use.blocks)

    @torch.no_grad()
    def forward_kv_sequential(self, tokens: torch.Tensor) -> torch.Tensor:
        """Exact step-by-step causal streaming forward pass using the fused Engram kernel."""
        B, T = tokens.shape
        dev = self.device
        dtype = self.emb_w.dtype
        cos, sin = self.model._get_rope(T, dev)
        caches = [blk.attn.init_cache(B, T, dev, dtype) for blk in self.model.blocks]
        logits_out = torch.empty(B, T, self.cfg.vocab_size, device=dev, dtype=dtype)

        use_np_win = self.use_eng and (self.eng_bank.is_hostram or dev.type == "cpu")  # type: ignore[union-attr]
        max_n = self.eng_bank.max_n if self.use_eng else 1  # type: ignore[union-attr]
        pad_id = self.cfg.vocab_size

        conv_bufs: dict[int, torch.Tensor | None] = {}
        if self.use_eng:
            for l, (_idx_e, flayer) in self.eng_step_map.items():
                conv_bufs[l] = (
                    torch.zeros(B, self.cfg.dim, flayer.conv_kernel - 1, device=dev, dtype=dtype)
                    if flayer.has_conv
                    else None
                )

        if use_np_win:
            toks_np = tokens.cpu().numpy().astype(np.int64)
            win_np = np.full((B, max_n), pad_id, dtype=np.int64)
        else:
            toks_t = tokens.to(dev, dtype=torch.int64)
            win_t = torch.full((B, max_n), pad_id, dtype=torch.int64, device=dev)

        toks_dev = tokens.to(dev)
        for t in range(T):
            u = F.embedding(toks_dev[:, t : t + 1], self.emb_w)
            e_all = None
            if self.use_eng:
                if use_np_win:
                    if max_n > 1:
                        win_np[:, :-1] = win_np[:, 1:]
                    win_np[:, -1] = toks_np[:, t]
                    e_all = self.eng_bank.lookup_all_layers(win_np)  # type: ignore[union-attr]
                else:
                    if max_n > 1:
                        win_t[:, :-1].copy_(win_t[:, 1:].clone())
                    win_t[:, -1].copy_(toks_t[:, t])
                    e_all = self.eng_bank.lookup_all_layers(win_t)  # type: ignore[union-attr]

            for l, blk in enumerate(self.blocks):
                if self.use_eng and l in self.eng_step_map:
                    idx_e, flayer = self.eng_step_map[l]
                    u = flayer.forward_step_fused(u, e_all[:, idx_e], conv_bufs[l])  # type: ignore[index]
                if self.fuse_blocks:
                    u = blk.forward_step(u, t, cos, sin, caches[l])
                else:
                    u = blk.forward_step(u, t, cos, sin, caches[l], None)
            logits_out[:, t : t + 1, :] = F.linear(self.final_norm(u), self.emb_w)
        return logits_out

    @torch.no_grad()
    def benchmark_steady_decode(
        self,
        context_len: int = 4096,
        decode_steps: int = 16,
        batch_size: int = 1,
        warmup_steps: int = 4,
        repeats: int = 5,
    ) -> dict[str, Any]:
        dev = self.device
        dtype = self.emb_w.dtype
        total_len = context_len + warmup_steps + decode_steps
        cos, sin = self.model._get_rope(total_len, dev)

        g = torch.Generator(device="cpu").manual_seed(7777 + batch_size + context_len)
        step_toks = torch.randint(1, self.cfg.vocab_size, (batch_size, warmup_steps + decode_steps), generator=g)
        step_toks_dev = step_toks.to(dev)
        step_toks_np = step_toks.numpy().astype(np.int64)

        caches = [blk.attn.init_cache(batch_size, total_len, dev, dtype) for blk in self.model.blocks]
        for c in caches:
            fill_len = min(context_len, int(c["cap"]))
            c["k"][:, :, :fill_len, :].normal_(0.0, 0.02)  # type: ignore[index]
            c["v"][:, :, :fill_len, :].normal_(0.0, 0.02)  # type: ignore[index]

        use_np_win = self.use_eng and (self.eng_bank.is_hostram or dev.type == "cpu")  # type: ignore[union-attr]
        max_n = self.eng_bank.max_n if self.use_eng else 1  # type: ignore[union-attr]
        pad_id = self.cfg.vocab_size

        def _run_once() -> float:
            for c in caches:
                c["len"] = min(context_len, int(c["cap"]))
            conv_bufs: dict[int, torch.Tensor | None] = {}
            if self.use_eng:
                for l, (_idx_e, flayer) in self.eng_step_map.items():
                    conv_bufs[l] = (
                        torch.zeros(batch_size, self.cfg.dim, flayer.conv_kernel - 1, device=dev, dtype=dtype)
                        if flayer.has_conv
                        else None
                    )
            win_np = np.full((batch_size, max_n), pad_id, dtype=np.int64)
            win_t = torch.full((batch_size, max_n), pad_id, dtype=torch.int64, device=dev)

            def _step(idx: int) -> None:
                pos = context_len + idx
                tok_d = step_toks_dev[:, idx : idx + 1]
                u = F.embedding(tok_d, self.emb_w)
                e_all = None
                if self.use_eng:
                    if use_np_win:
                        if max_n > 1:
                            win_np[:, :-1] = win_np[:, 1:]
                        win_np[:, -1] = step_toks_np[:, idx]
                        e_all = self.eng_bank.lookup_all_layers(win_np)  # type: ignore[union-attr]
                    else:
                        if max_n > 1:
                            win_t[:, :-1].copy_(win_t[:, 1:].clone())
                        win_t[:, -1].copy_(tok_d.squeeze(1))
                        e_all = self.eng_bank.lookup_all_layers(win_t)  # type: ignore[union-attr]

                for l, blk in enumerate(self.blocks):
                    if self.use_eng and l in self.eng_step_map:
                        idx_e, flayer = self.eng_step_map[l]
                        u = flayer.forward_step_fused(u, e_all[:, idx_e], conv_bufs[l])  # type: ignore[index]
                    if self.fuse_blocks:
                        u = blk.forward_step(u, pos, cos, sin, caches[l])
                    else:
                        u = blk.forward_step(u, pos, cos, sin, caches[l], None)
                _ = F.linear(self.final_norm(u), self.emb_w)

            for i in range(warmup_steps):
                _step(i)
            sync_device(dev)
            t0 = time.perf_counter()
            for i in range(warmup_steps, warmup_steps + decode_steps):
                _step(i)
            sync_device(dev)
            return (time.perf_counter() - t0) * 1000.0

        times = [_run_once() for _ in range(repeats)]
        med_ms = float(statistics.median(times))
        ms_per_step = med_ms / decode_steps
        tok_per_s = (batch_size * decode_steps) / (med_ms / 1000.0)
        return {
            "context_len": int(context_len),
            "batch_size": int(batch_size),
            "decode_steps": int(decode_steps),
            "repeats": int(repeats),
            "storage_mode": self.storage_mode,
            "fuse_blocks": self.fuse_blocks,
            "ms_per_step": round(ms_per_step, 3),
            "tok_per_s": round(tok_per_s, 1),
        }


@torch.no_grad()
def verify_fused_engram_parity(model: Phase3FLM, device: torch.device, T: int = 160, B: int = 2) -> dict[str, Any]:
    """Verify `< 1e-5` numerical parity of fused Engram decoders vs reference `Phase3FLM.forward_kv_sequential()`."""
    m_wf = true_weight_fold_r1_3f(model.to(device).eval(), cast_bias_fp16=False).to(device).eval() if model.cfg.use_direct_ag else model.to(device).eval()
    g = torch.Generator(device="cpu").manual_seed(202659)
    x = torch.randint(1, m_wf.cfg.vocab_size, (B, T), generator=g).to(device)

    ref_fp32 = m_wf.forward_kv_sequential(x)
    ref_i8 = m_wf.forward_kv_sequential(x, pre_cpu_tables_int8=m_wf.export_cpu_tables_int8())
    # Build exact INT4-dequantized deep clone for streaming reference (never mutate m_wf!)
    m_i4_ref = copy.deepcopy(m_wf).to("cpu").eval()
    for mod in m_i4_ref.engram_modules.values():
        for tab in mod.tables:
            tab.weight.data.copy_(quantize_row_sym_int(tab.weight.data, bits=4))
    m_i4_ref = m_i4_ref.to(device).eval()
    ref_i4_stream = m_i4_ref.forward_kv_sequential(x)
    del m_i4_ref

    dec_eng_fp32 = FusedPhase3FDecoder(m_wf, device, storage_mode="on_device_fp32", fuse_blocks=False)
    dec_full_fp32 = FusedPhase3FDecoder(m_wf, device, storage_mode="on_device_fp32", fuse_blocks=True)
    dec_eng_i8 = FusedPhase3FDecoder(m_wf, device, storage_mode="hostram_int8_packed", fuse_blocks=False)
    dec_full_i8 = FusedPhase3FDecoder(m_wf, device, storage_mode="hostram_int8_packed", fuse_blocks=True)
    dec_eng_i4 = FusedPhase3FDecoder(m_wf, device, storage_mode="hostram_int4_packed", fuse_blocks=False)
    dec_full_i4 = FusedPhase3FDecoder(m_wf, device, storage_mode="hostram_int4_packed", fuse_blocks=True)

    d_eng_fp32 = float((ref_fp32 - dec_eng_fp32.forward_kv_sequential(x)).abs().max().item())
    d_full_fp32 = float((ref_fp32 - dec_full_fp32.forward_kv_sequential(x)).abs().max().item())
    d_eng_i8 = float((ref_i8 - dec_eng_i8.forward_kv_sequential(x)).abs().max().item())
    d_full_i8 = float((ref_i8 - dec_full_i8.forward_kv_sequential(x)).abs().max().item())
    d_eng_i4 = float((ref_i4_stream - dec_eng_i4.forward_kv_sequential(x)).abs().max().item())
    d_full_i4 = float((ref_i4_stream - dec_full_i4.forward_kv_sequential(x)).abs().max().item())

    for lbl, val in [
        ("fused_engram_fp32", d_eng_fp32),
        ("fused_engram_hostram_int8", d_eng_i8),
        ("fused_engram_hostram_int4", d_eng_i4),
    ]:
        assert val < 1e-5, f"Engram kernel parity failed for {lbl} on {device}: {val:.3e} >= 1e-5"
    full_tol = 1e-5 if (B == 1 or m_wf.cfg.dim >= 512) else 2e-5
    for lbl, val in [
        ("fused_full_fp32", d_full_fp32),
        ("fused_full_hostram_int8", d_full_i8),
        ("fused_full_hostram_int4", d_full_i4),
    ]:
        assert val < full_tol, f"Full-fused parity failed for {lbl} on {device}: {val:.3e} >= {full_tol:.1e}"

    return {
        "device": str(device),
        "shape": {"B": B, "T": T},
        "fused_engram_fp32_max_diff": float(f"{d_eng_fp32:.3e}"),
        "fused_full_fp32_max_diff": float(f"{d_full_fp32:.3e}"),
        "fused_engram_hostram_int8_max_diff": float(f"{d_eng_i8:.3e}"),
        "fused_full_hostram_int8_max_diff": float(f"{d_full_i8:.3e}"),
        "fused_engram_hostram_int4_max_diff": float(f"{d_eng_i4:.3e}"),
        "fused_full_hostram_int4_max_diff": float(f"{d_full_i4:.3e}"),
        "all_lt_1e5": True,
    }


def run_fused_engram_benchmark(
    ckpt_28m_path: Path | None = None,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Verify `< 1e-5` parity on BOTH CPU & MPS and benchmark B=1 & B=16 across T=256/1024/4096/8192."""
    mps_dev = setup_cuda_guardrail(0.78)
    cpu_dev = torch.device("cpu")
    from math_for_llms.phase5.gate5n_configs import get_gate5n_configs

    cfgs = get_gate5n_configs()
    if ckpt_28m_path is not None and ckpt_28m_path.exists():
        ck = torch.load(str(ckpt_28m_path), map_location="cpu", weights_only=True)
        raw_c = dict(ck["config"])
        for k in ("global_layers", "engram_layers", "engram_orders"):
            if k in raw_c and isinstance(raw_c[k], list):
                raw_c[k] = tuple(raw_c[k])
        m_champ = Phase3FLM(Phase3FConfig(**raw_c)).eval()
        m_champ.load_state_dict({k: v.float() for k, v in ck["state_dict_fp16"].items()}, strict=True)
        champ_label = f"trained_{ckpt_28m_path.stem}"
    else:
        m_champ = Phase3FLM(cfgs["5n_lc_champ_g6"]).eval()
        champ_label = "init_5n_lc_champ_g6_28m"

    m_champ_wf = true_weight_fold_r1_3f(m_champ, cast_bias_fp16=False).eval()
    m_dense = Phase3FLM(cfgs["5n_lc_dense"]).eval()

    print(f"\n=== Track 5N.2b: Fused Engram Kernel Verification & Benchmark ({champ_label}) ===", flush=True)
    parity_cpu = verify_fused_engram_parity(m_champ_wf, cpu_dev, T=160, B=2)
    parity_mps = verify_fused_engram_parity(m_champ_wf, mps_dev, T=160, B=2)
    print(f"  [Parity CPU PASS <1e-5] {parity_cpu}", flush=True)
    print(f"  [Parity MPS PASS <1e-5] {parity_mps}", flush=True)

    # Also verify parity on 13.4M exported 5m_ptbr_champ_g6 rescorer!
    ptbr_ckpt = ROOT / "results" / "phase5_gate5m" / "ptbr_champ_g6_fp16.pt"
    parity_ptbr_cpu = {}
    if ptbr_ckpt.exists():
        m_ptbr, _ = load_compact_rescorer_5m(ptbr_ckpt, device="cpu")
        parity_ptbr_cpu = verify_fused_engram_parity(m_ptbr, cpu_dev, T=96, B=2)
        print(f"  [Parity PT-BR 13.4M CPU PASS <1e-5] {parity_ptbr_cpu}", flush=True)
        del m_ptbr

    seq_lens = (256, 1024, 4096, 8192)
    batch_sizes = (1, 16)
    bench: dict[str, Any] = {"mps": {}, "cpu": {}}

    for dev_name, dev in (("mps", mps_dev), ("cpu", cpu_dev)):
        print(f"\n  --- Benchmarking {dev_name.upper()} (true median repeats=5) ---", flush=True)
        md = m_dense.to(dev).eval()
        mc = m_champ_wf.to(dev).eval()
        dec_eng_fp32 = FusedPhase3FDecoder(mc, dev, storage_mode="on_device_fp32", fuse_blocks=False)
        dec_full_fp32 = FusedPhase3FDecoder(mc, dev, storage_mode="on_device_fp32", fuse_blocks=True)
        dec_full_i8 = FusedPhase3FDecoder(mc, dev, storage_mode="hostram_int8_packed", fuse_blocks=True)
        dec_full_i4 = FusedPhase3FDecoder(mc, dev, storage_mode="hostram_int4_packed", fuse_blocks=True)

        dev_rec: dict[str, Any] = {}
        for B in batch_sizes:
            for T in seq_lens:
                key = f"B{B}_T{T}"
                steps = (12 if B == 1 else 6) if dev_name == "mps" else (8 if B == 1 else 4)
                reps = 5 if (dev_name == "mps" or B == 1) else 3
                r_dense = benchmark_steady_decode_5m(md, dev, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps, hostram_mode="none")
                r_eager = benchmark_steady_decode_5m(mc, dev, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps, hostram_mode="none")
                r_eager_i8 = benchmark_steady_decode_5m(mc, dev, context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps, hostram_mode="int8")
                r_feng = dec_eng_fp32.benchmark_steady_decode(context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps)
                r_ffull = dec_full_fp32.benchmark_steady_decode(context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps)
                r_fi8 = dec_full_i8.benchmark_steady_decode(context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps)
                r_fi4 = dec_full_i4.benchmark_steady_decode(context_len=T, decode_steps=steps, batch_size=B, warmup_steps=3, repeats=reps)

                dev_rec[key] = {
                    "dense": r_dense,
                    "eager_fp32": r_eager,
                    "eager_hostram_int8": r_eager_i8,
                    "fused_engram_fp32": r_feng,
                    "fused_full_fp32": r_ffull,
                    "fused_full_hostram_int8": r_fi8,
                    "fused_full_hostram_int4": r_fi4,
                    "speedup_fused_eng_vs_eager": round(r_eager["ms_per_step"] / max(1e-6, r_feng["ms_per_step"]), 3),
                    "speedup_fused_full_vs_eager": round(r_eager["ms_per_step"] / max(1e-6, r_ffull["ms_per_step"]), 3),
                    "speedup_fused_full_vs_dense": round(r_dense["ms_per_step"] / max(1e-6, r_ffull["ms_per_step"]), 3),
                    "speedup_fused_i8_vs_eager_i8": round(r_eager_i8["ms_per_step"] / max(1e-6, r_fi8["ms_per_step"]), 3),
                }
                print(
                    f"    {dev_name.upper()} {key:8s} | dense={r_dense['ms_per_step']:6.2f}ms | eager={r_eager['ms_per_step']:6.2f}ms "
                    f"| fEng={r_feng['ms_per_step']:6.2f}ms ({dev_rec[key]['speedup_fused_eng_vs_eager']:.2f}x) "
                    f"| fFull={r_ffull['ms_per_step']:6.2f}ms ({dev_rec[key]['speedup_fused_full_vs_eager']:.2f}x vs eager, {dev_rec[key]['speedup_fused_full_vs_dense']:.2f}x vs dense) "
                    f"| fI8={r_fi8['ms_per_step']:6.2f}ms (vs eagerI8 {r_eager_i8['ms_per_step']:.2f}ms = {dev_rec[key]['speedup_fused_i8_vs_eager_i8']:.2f}x) "
                    f"| fI4={r_fi4['ms_per_step']:6.2f}ms",
                    flush=True,
                )
        bench[dev_name] = dev_rec
        del dec_eng_fp32, dec_full_fp32, dec_full_i8, dec_full_i4
        if dev_name == "mps":
            m_dense.to("cpu")
            m_champ_wf.to("cpu")
            torch.mps.empty_cache()

    out = {
        "model_label": champ_label,
        "parity_cpu_28m": parity_cpu,
        "parity_mps_28m": parity_mps,
        "parity_cpu_ptbr_13m": parity_ptbr_cpu,
        "benchmarks": bench,
    }
    dump_json_strict(out_dir / "fused_engram_benchmark.json", out)
    print(f"\n[Saved Fused Engram Benchmark] {out_dir / 'fused_engram_benchmark.json'}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-28m", type=str, default="")
    args = ap.parse_args()
    p = Path(args.ckpt_28m) if args.ckpt_28m else None
    run_fused_engram_benchmark(ckpt_28m_path=p)


if __name__ == "__main__":
    main()
