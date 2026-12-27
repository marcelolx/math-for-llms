"""Phase 5 — Gate 5M Model Utilities, Multi-Stream Continuous-Patch Streaming, and 4K/8K Latency Suite.

Builds directly on the audited Gate 3F Grand Composition (`Phase3FLM`, `Phase3FConfig`,
`true_weight_fold_r1_3f`, `compute_exact_accounting_3f`, `compute_deployed_bytes_3f`) without
modifying any Phase 3 file.

Adds:
  1. Multi-Stream (`arXiv:2605.12460`) Streaming Continuous-Patch Prefill-to-Decode:
     - Step-by-step multimodal streaming (`forward_multimodal_streaming`) supporting arbitrary
       interleaved continuous (`continuous_mask=True` / `token_ids=-1`) and discrete (`token_ids>=0`)
       steps with exact `0.00e+00` Engram bypass on continuous frames (both lookup AND `Conv1d(k=4)`).
     - Chunked continuous prefill (`prefill_continuous_then_decode`): parallel prefill of `P`
       continuous vision/audio frames directly populating SWA ring-buffer & Global KV caches +
       `tok_hist` + `conv_bufs`, followed by exact autoregressive discrete text decode.
  2. Fixed steady-state 4K & 8K decode benchmark (`benchmark_steady_decode_5m`) using true median
     over `repeats >= 5` (closing `REVIEW_3F` M2) across `B=1` & `B=16`, MPS, CPU, and HostRAM-INT8.
  3. Strict RFC-8259 JSON sanitizer (`sanitize_for_json`, `dump_json_strict` with `allow_nan=False`,
     closing `REVIEW_3F` L2).
  4. Compact weight-folded FP16 + per-row INT8 Engram export/reload (`export_compact_rescorer_5m`,
     `load_compact_rescorer_5m`) keeping deployed `.pt` <= 32 MiB with exact reload verification.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import apply_rope
from math_for_llms.phase3.eval_suite import (
    apply_phase3_weight_quant,
    quantize_a8_per_token,
    sync_device,
)
from math_for_llms.phase3.models_3f import (
    EngramModule3F,
    Phase3FConfig,
    Phase3FLM,
    compute_deployed_bytes_3f,
    compute_exact_accounting_3f,
    init_model_3f_name_seeded,
    true_weight_fold_r1_3f,
)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON Serialization (Zero Bare NaN/Inf!)
# ---------------------------------------------------------------------------

def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def dump_json_strict(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_json(data)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Multi-Stream (arXiv:2605.12460) Continuous-Patch Prefill-to-Decode Streaming
# ---------------------------------------------------------------------------

def _engram_step_with_mask(
    mod: EngramModule3F,
    u_step: torch.Tensor,
    window: torch.Tensor,
    conv_buf: torch.Tensor | None,
    is_continuous: torch.Tensor,  # (B,) bool
    quant_ctx: dict | None = None,
    cpu_tables: list[torch.Tensor] | None = None,
    cpu_tables_int8: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact single-step Engram update supporting mixed continuous/discrete batch elements.

    On continuous positions (`is_continuous=True`), Engram lookup and Conv1d contribution are
    strictly zeroed (`0.00e+00`) and `0` is shifted into `conv_buf`, matching parallel `forward()`.
    """
    if bool(is_continuous.all().item()):
        # Fast exact zero-contamination path for pure continuous frame steps
        if mod.conv_weight is not None:
            assert conv_buf is not None
            zeros = torch.zeros(u_step.shape[0], mod.dim, 1, device=u_step.device, dtype=u_step.dtype)
            new_buf = torch.cat([conv_buf[:, :, 1:], zeros], dim=2)
        else:
            new_buf = conv_buf
        return u_step, new_buf

    if not bool(is_continuous.any().item()):
        return mod.forward_step(
            u_step,
            window,
            conv_buf,
            quant_ctx=quant_ctx,
            cpu_tables=cpu_tables,
            cpu_tables_int8=cpu_tables_int8,
        )

    # Mixed batch: some rows continuous, some discrete
    active_f = (~is_continuous).to(u_step.dtype).view(-1, 1, 1)  # (B, 1, 1)
    e = mod.lookup_step(
        window,
        u_step.device,
        quant_ctx=quant_ctx,
        cpu_tables=cpu_tables,
        cpu_tables_int8=cpu_tables_int8,
    )
    k = mod.w_k(e, quant_ctx)
    v = mod.w_v(e, quant_ctx)

    hn = mod.norm_h(u_step).float()
    kn = mod.norm_k(k).float()
    gate_logits = (hn * kn).sum(dim=-1, keepdim=True) * mod.inv_sqrt_d + mod.gate_bias.float()
    g = torch.sigmoid(gate_logits).to(u_step.dtype)

    v_tilde = g * v * active_f
    new_buf = conv_buf
    if mod.conv_weight is not None:
        assert conv_buf is not None
        vn = mod.norm_v(v_tilde).transpose(1, 2) * active_f.transpose(1, 2)
        full_buf = torch.cat([conv_buf, vn], dim=2)
        w = mod.conv_weight.squeeze(1).unsqueeze(0)
        conv_out = (full_buf * w).sum(dim=-1, keepdim=True).transpose(1, 2)
        new_buf = full_buf[:, :, 1:]
        y = (F.silu(conv_out) + v_tilde) * active_f
    else:
        y = v_tilde * active_f

    out = u_step + mod.out_scale.view(1, 1, -1) * y
    return out, new_buf


@torch.no_grad()
def forward_multimodal_streaming(
    model: Phase3FLM,
    inputs_embeds: torch.Tensor,
    token_ids: torch.Tensor,
    continuous_mask: torch.Tensor | None = None,
    quant_override: str | None = None,
    engram_enabled: bool = True,
    cpu_offload_tables: bool = False,
    pre_cpu_tables_int8: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
) -> torch.Tensor:
    """Exact step-by-step multimodal KV+SWA+N-gram+Conv1d streaming forward pass."""
    qctx = model.quant_ctx(quant_override)
    emb_w = model.tok_emb.weight
    if qctx["mode"] != "none":
        emb_w = apply_phase3_weight_quant(emb_w, qctx)

    B, T, _ = inputs_embeds.shape
    dev = inputs_embeds.device
    dtype = inputs_embeds.dtype
    cmask = (token_ids < 0) if continuous_mask is None else (continuous_mask | (token_ids < 0))
    cos, sin = model._get_rope(T, dev)

    caches = [blk.attn.init_cache(B, T, dev, dtype) for blk in model.blocks]
    logits_out = torch.empty(B, T, model.cfg.vocab_size, device=dev, dtype=dtype)

    use_eng = engram_enabled and len(model.engram_modules) > 0
    max_n = max(model.cfg.engram_orders) if use_eng else 1
    pad_id = model.cfg.vocab_size

    safe_tokens = torch.where(cmask, torch.full_like(token_ids, pad_id), token_ids).to(torch.int64)
    need_cpu = use_eng and (cpu_offload_tables or pre_cpu_tables_int8 is not None)

    conv_bufs: dict[str, torch.Tensor | None] = {}
    cpu_tab_map: dict[str, list[torch.Tensor] | None] = {}
    cpu_i8_map: dict[str, list[tuple[torch.Tensor, torch.Tensor]] | None] = {}
    if use_eng:
        for key, mod in model.engram_modules.items():
            conv_bufs[key] = (
                torch.zeros(B, model.cfg.dim, mod.conv_kernel - 1, device=dev, dtype=dtype)
                if mod.conv_weight is not None
                else None
            )
            cpu_i8_map[key] = pre_cpu_tables_int8.get(key) if pre_cpu_tables_int8 is not None else None
            if cpu_offload_tables and cpu_i8_map[key] is None:
                cpu_tab_map[key] = [tab.weight.detach().to("cpu").contiguous() for tab in mod.tables]
            else:
                cpu_tab_map[key] = None

    hist_dev = torch.device("cpu") if need_cpu else dev
    tok_hist = torch.full((B, max(0, max_n - 1)), pad_id, dtype=torch.int64, device=hist_dev) if use_eng else None
    safe_toks_use = safe_tokens.to("cpu") if need_cpu else safe_tokens

    for t in range(T):
        u = inputs_embeds[:, t : t + 1, :]
        is_cont_t = cmask[:, t]
        win = None
        if use_eng:
            cur_t = safe_toks_use[:, t : t + 1]
            win = torch.cat([tok_hist, cur_t], dim=1) if max_n > 1 else cur_t  # type: ignore[arg-type]
            if max_n > 1:
                tok_hist = win[:, 1:]

        for l, blk in enumerate(model.blocks):
            key = str(l)
            if use_eng and key in model.engram_modules:
                u, conv_bufs[key] = _engram_step_with_mask(
                    model.engram_modules[key],
                    u,
                    win,  # type: ignore[arg-type]
                    conv_bufs[key],
                    is_cont_t,
                    quant_ctx=qctx,
                    cpu_tables=cpu_tab_map[key],
                    cpu_tables_int8=cpu_i8_map[key],
                )
            u = blk.forward_step(u, t, cos, sin, caches[l], qctx)

        ht = model.final_norm(u)
        if qctx["mode"] == "w4a8":
            ht = quantize_a8_per_token(ht)
        logits_out[:, t : t + 1, :] = F.linear(ht, emb_w)

    return logits_out


@torch.no_grad()
def prefill_continuous_then_decode(
    model: Phase3FLM,
    patch_embeds: torch.Tensor,  # (B, P, D) continuous audio/vision prefix
    text_tokens: torch.Tensor,  # (B, T_txt) discrete text suffix
    quant_override: str | None = None,
    engram_enabled: bool = True,
    pre_cpu_tables_int8: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-Stream chunked continuous prefill (`P` frames in parallel) -> autoregressive text decode (`T_txt` steps).

    Returns `(prefill_logits [B, P, V], decode_logits [B, T_txt, V])`.
    """
    qctx = model.quant_ctx(quant_override)
    emb_w = model.tok_emb.weight
    if qctx["mode"] != "none":
        emb_w = apply_phase3_weight_quant(emb_w, qctx)

    B, P, _ = patch_embeds.shape
    T_txt = text_tokens.shape[1]
    T_tot = P + T_txt
    dev = patch_embeds.device
    dtype = patch_embeds.dtype
    cos, sin = model._get_rope(T_tot, dev)
    cos_p, sin_p = cos[:P], sin[:P]

    caches = [blk.attn.init_cache(B, T_tot, dev, dtype) for blk in model.blocks]

    # --- Phase 1: Parallel Continuous Prefill (Engram strictly bypassed!) ---
    h = patch_embeds
    for l, blk in enumerate(model.blocks):
        if blk.direct_ag is None:
            h_n1 = blk.norm1(h)
        else:
            sh1, sc1, g1, sh2, sc2, g2 = [blk.direct_ag[i].view(1, 1, -1) for i in range(6)]
            h_n1 = blk.norm1(h) * (1.0 + sc1) + sh1

        attn = blk.attn
        q = attn.q_proj(h_n1, qctx).view(B, P, attn.heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h_n1, qctx).view(B, P, attn.kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(h_n1, qctx).view(B, P, attn.kv_heads, attn.head_dim).transpose(1, 2)
        if attn.use_rope:
            q = apply_rope(q, cos_p, sin_p)
            k = apply_rope(k, cos_p, sin_p)
        q = attn.q_norm(q)
        k = attn.k_norm(k)

        # Populate KV / SWA ring-buffer cache identically to step-by-step prefill!
        k_buf: torch.Tensor = caches[l]["k"]  # type: ignore[assignment]
        v_buf: torch.Tensor = caches[l]["v"]  # type: ignore[assignment]
        cap = int(caches[l]["cap"])  # type: ignore[arg-type]
        if attn.window_size > 0:
            start_pos = max(0, P - cap)
            for pos in range(start_pos, P):
                slot = pos % cap
                k_buf[:, :, slot : slot + 1, :] = k[:, :, pos : pos + 1, :]
                v_buf[:, :, slot : slot + 1, :] = v[:, :, pos : pos + 1, :]
            caches[l]["len"] = min(cap, P)
        else:
            k_buf[:, :, :P, :] = k
            v_buf[:, :, :P, :] = v
            caches[l]["len"] = P

        use_gqa = attn.groups > 1
        if attn.window_size > 0 and attn.window_size < P:
            mask = attn._get_swa_mask(P, dev)
            a_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=use_gqa)
        else:
            a_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=use_gqa)
        if attn.g_proj is not None:
            gate = torch.sigmoid(attn.g_proj(h_n1, qctx)).transpose(1, 2).unsqueeze(-1)
            a_out = a_out * gate
        a_out = a_out.transpose(1, 2).contiguous().view(B, P, attn.heads * attn.head_dim)
        a_out = attn.o_proj(a_out, qctx)

        if blk.direct_ag is None:
            h = h + a_out
            h = h + blk.mlp(blk.norm2(h), qctx)
        else:
            h = h + (1.0 + g1) * a_out
            h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
            h = h + (1.0 + g2) * blk.mlp(h_n2, qctx)

    hp = model.final_norm(h)
    if qctx["mode"] == "w4a8":
        hp = quantize_a8_per_token(hp)
    prefill_logits = F.linear(hp, emb_w)

    # --- Phase 2: Autoregressive Discrete Text Decode ---
    use_eng = engram_enabled and len(model.engram_modules) > 0
    max_n = max(model.cfg.engram_orders) if use_eng else 1
    pad_id = model.cfg.vocab_size
    need_cpu = use_eng and (pre_cpu_tables_int8 is not None)
    hist_dev = torch.device("cpu") if need_cpu else dev
    # Continuous prefill leaves tok_hist strictly at pad_id and conv_bufs strictly at 0!
    tok_hist = torch.full((B, max(0, max_n - 1)), pad_id, dtype=torch.int64, device=hist_dev) if use_eng else None
    conv_bufs: dict[str, torch.Tensor | None] = {}
    cpu_i8_map: dict[str, list[tuple[torch.Tensor, torch.Tensor]] | None] = {}
    if use_eng:
        for key, mod in model.engram_modules.items():
            conv_bufs[key] = (
                torch.zeros(B, model.cfg.dim, mod.conv_kernel - 1, device=dev, dtype=dtype)
                if mod.conv_weight is not None
                else None
            )
            cpu_i8_map[key] = pre_cpu_tables_int8.get(key) if pre_cpu_tables_int8 is not None else None

    text_embs = F.embedding(text_tokens, emb_w)
    toks_for_eng = text_tokens.to("cpu") if need_cpu else text_tokens.to(torch.int64)
    decode_logits = torch.empty(B, T_txt, model.cfg.vocab_size, device=dev, dtype=dtype)

    for j in range(T_txt):
        pos = P + j
        u = text_embs[:, j : j + 1, :]
        win = None
        if use_eng:
            cur_t = toks_for_eng[:, j : j + 1]
            win = torch.cat([tok_hist, cur_t], dim=1) if max_n > 1 else cur_t  # type: ignore[arg-type]
            if max_n > 1:
                tok_hist = win[:, 1:]

        for l, blk in enumerate(model.blocks):
            key = str(l)
            if use_eng and key in model.engram_modules:
                u, conv_bufs[key] = model.engram_modules[key].forward_step(
                    u,
                    win,  # type: ignore[arg-type]
                    conv_bufs[key],
                    quant_ctx=qctx,
                    cpu_tables_int8=cpu_i8_map[key],
                )
            u = blk.forward_step(u, pos, cos, sin, caches[l], qctx)

        ht = model.final_norm(u)
        if qctx["mode"] == "w4a8":
            ht = quantize_a8_per_token(ht)
        decode_logits[:, j : j + 1, :] = F.linear(ht, emb_w)

    return prefill_logits, decode_logits


@torch.no_grad()
def verify_multimodal_prefill_to_decode(
    model: Phase3FLM,
    device: torch.device,
    P: int = 64,
    T_txt: int = 32,
    B: int = 2,
    seed: int = 202651,
) -> dict[str, Any]:
    """Verify all three Multi-Stream (arXiv:2605.12460) continuous-patch prefill->decode invariants."""
    was_training = model.training
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    patches = torch.randn(B, P, model.cfg.dim, generator=g).to(device)
    text_ids = torch.randint(1, model.cfg.vocab_size, (B, T_txt), generator=g).to(device)
    text_embs = model.tok_emb(text_ids)

    mixed_embeds = torch.cat([patches, text_embs], dim=1)  # (B, P+T_txt, D)
    mixed_ids = torch.cat(
        [torch.full((B, P), -1, dtype=torch.int64, device=device), text_ids],
        dim=1,
    )
    cmask = mixed_ids < 0

    # Parallel reference
    y_par = model(tokens=mixed_ids, inputs_embeds=mixed_embeds, continuous_mask=cmask)

    # 1. Zero lookahead causality leak across continuous -> discrete boundary (and mid-decode)
    text_ids_mut = torch.randint(1, model.cfg.vocab_size, (B, T_txt), generator=g).to(device)
    mixed_embeds_mut = torch.cat([patches, model.tok_emb(text_ids_mut)], dim=1)
    mixed_ids_mut = torch.cat(
        [torch.full((B, P), -1, dtype=torch.int64, device=device), text_ids_mut],
        dim=1,
    )
    y_par_mut = model(tokens=mixed_ids_mut, inputs_embeds=mixed_embeds_mut, continuous_mask=cmask)
    boundary_leak = float((y_par[:, :P, :] - y_par_mut[:, :P, :]).abs().max().item())

    # Mid-text split causality check (pos = P + T_txt // 2)
    mid = P + T_txt // 2
    text_ids_mid = text_ids.clone()
    text_ids_mid[:, T_txt // 2 :] = torch.randint(1, model.cfg.vocab_size, (B, T_txt - T_txt // 2), generator=g).to(device)
    mixed_embeds_mid = torch.cat([patches, model.tok_emb(text_ids_mid)], dim=1)
    mixed_ids_mid = torch.cat([torch.full((B, P), -1, dtype=torch.int64, device=device), text_ids_mid], dim=1)
    y_par_mid = model(tokens=mixed_ids_mid, inputs_embeds=mixed_embeds_mid, continuous_mask=cmask)
    mid_decode_leak = float((y_par[:, :mid, :] - y_par_mid[:, :mid, :]).abs().max().item())

    # 2. Zero Engram leakage/contamination on continuous patch positions (lookup + Conv1d(k=4))
    y_off = model(tokens=mixed_ids, inputs_embeds=mixed_embeds, continuous_mask=cmask, engram_enabled=False)
    patch_engram_leak = float((y_par[:, :P, :] - y_off[:, :P, :]).abs().max().item())
    text_engram_diff = float((y_par[:, P:, :] - y_off[:, P:, :]).abs().max().item())

    # Also verify interleaved [text(8), patches(16), text(8)] has 0.00e+00 Conv1d bleed onto patches!
    t_pre = torch.randint(1, model.cfg.vocab_size, (B, 8), generator=g).to(device)
    p_mid = torch.randn(B, 16, model.cfg.dim, generator=g).to(device)
    t_post = torch.randint(1, model.cfg.vocab_size, (B, 8), generator=g).to(device)
    inter_emb = torch.cat([model.tok_emb(t_pre), p_mid, model.tok_emb(t_post)], dim=1)
    inter_ids = torch.cat([t_pre, torch.full((B, 16), -1, dtype=torch.int64, device=device), t_post], dim=1)
    inter_mask = inter_ids < 0
    # Directly verify each Engram module's output on the 16 middle patch positions equals exact input h!
    inter_conv_bleed = 0.0
    for _key, mod in model.engram_modules.items():
        h_in = torch.randn(B, 32, model.cfg.dim, generator=g).to(device)
        h_out = mod(h_in, inter_ids, None, return_gate=False, continuous_mask=inter_mask)
        bleed = float((h_out[:, 8:24, :] - h_in[:, 8:24, :]).abs().max().item())
        inter_conv_bleed = max(inter_conv_bleed, bleed)

    # 3. Exact streaming KV + SWA + N-gram ring-buffer parity vs parallel forward
    y_step_stream = forward_multimodal_streaming(model, mixed_embeds, mixed_ids, continuous_mask=cmask)
    step_stream_diff_all = float((y_par - y_step_stream).abs().max().item())
    step_stream_diff_decode = float((y_par[:, P:, :] - y_step_stream[:, P:, :]).abs().max().item())

    y_pre_chunk, y_dec_chunk = prefill_continuous_then_decode(model, patches, text_ids)
    chunk_prefill_diff = float((y_par[:, :P, :] - y_pre_chunk).abs().max().item())
    chunk_decode_diff = float((y_par[:, P:, :] - y_dec_chunk).abs().max().item())
    chunk_total_diff = max(chunk_prefill_diff, chunk_decode_diff)

    # Also verify interleaved step-by-step streaming parity!
    y_inter_par = model(tokens=inter_ids, inputs_embeds=inter_emb, continuous_mask=inter_mask)
    y_inter_stream = forward_multimodal_streaming(model, inter_emb, inter_ids, continuous_mask=inter_mask)
    inter_stream_diff = float((y_inter_par - y_inter_stream).abs().max().item())

    if was_training:
        model.train()

    assert boundary_leak == 0.0 and mid_decode_leak == 0.0, f"Multimodal causality leak: {boundary_leak}, {mid_decode_leak}"
    assert patch_engram_leak == 0.0 and inter_conv_bleed == 0.0, f"Engram patch bleed: {patch_engram_leak}, {inter_conv_bleed}"
    assert step_stream_diff_all < 3e-5, f"Step multimodal stream parity failed: {step_stream_diff_all}"
    assert chunk_total_diff < 3e-5, f"Chunked prefill->decode parity failed: {chunk_total_diff}"
    assert inter_stream_diff < 3e-5, f"Interleaved stream parity failed: {inter_stream_diff}"

    return {
        "shape": {"B": B, "P_continuous": P, "T_text_decode": T_txt, "D": model.cfg.dim},
        "boundary_causality_leak": boundary_leak,
        "mid_decode_causality_leak": mid_decode_leak,
        "patch_engram_leak": patch_engram_leak,
        "interleaved_conv1d_patch_bleed": inter_conv_bleed,
        "text_engram_active_max_diff": round(text_engram_diff, 4),
        "step_stream_max_diff_all": float(f"{step_stream_diff_all:.3e}"),
        "step_stream_max_diff_decode": float(f"{step_stream_diff_decode:.3e}"),
        "chunk_prefill_max_diff": float(f"{chunk_prefill_diff:.3e}"),
        "chunk_decode_max_diff": float(f"{chunk_decode_diff:.3e}"),
        "interleaved_stream_max_diff": float(f"{inter_stream_diff:.3e}"),
    }


# ---------------------------------------------------------------------------
# True-Median 4K & 8K Steady-State Decode Benchmark (Closes REVIEW_3F M2!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_steady_decode_5m(
    model: Phase3FLM,
    device: torch.device,
    context_len: int = 4096,
    decode_steps: int = 16,
    batch_size: int = 1,
    warmup_steps: int = 4,
    repeats: int = 5,
    hostram_mode: str = "none",  # "none" | "fp32" | "int8"
) -> dict[str, Any]:
    """Steady-state decode benchmark using true median across `repeats >= 5` runs."""
    was_training = model.training
    model.eval()
    total_len = context_len + warmup_steps + decode_steps
    dtype = model.tok_emb.weight.dtype
    cos, sin = model._get_rope(total_len, device)
    emb_w = model.tok_emb.weight

    use_eng = len(model.engram_modules) > 0
    max_n = max(model.cfg.engram_orders) if use_eng else 1
    pre_cpu = model.export_cpu_tables() if (use_eng and hostram_mode == "fp32") else None
    pre_cpu_i8 = model.export_cpu_tables_int8() if (use_eng and hostram_mode == "int8") else None

    g = torch.Generator(device="cpu").manual_seed(7777 + batch_size + context_len)
    step_toks = torch.randint(1, model.cfg.vocab_size, (batch_size, warmup_steps + decode_steps), generator=g)
    step_toks_dev = step_toks.to(device)
    use_cpu_toks = use_eng and hostram_mode in ("fp32", "int8")

    # Pre-allocate caches once outside repeats to keep steady-state benchmark fast & clean
    caches = [blk.attn.init_cache(batch_size, total_len, device, dtype) for blk in model.blocks]
    for c in caches:
        fill_len = min(context_len, int(c["cap"]))
        c["k"][:, :, :fill_len, :].normal_(0.0, 0.02)  # type: ignore[index]
        c["v"][:, :, :fill_len, :].normal_(0.0, 0.02)  # type: ignore[index]

    def _run_once() -> float:
        for c in caches:
            c["len"] = min(context_len, int(c["cap"]))
        conv_bufs = {}
        if use_eng:
            for key, mod in model.engram_modules.items():
                conv_bufs[key] = (
                    torch.zeros(batch_size, model.cfg.dim, mod.conv_kernel - 1, device=device, dtype=dtype)
                    if mod.conv_weight is not None
                    else None
                )
        hist_dev = "cpu" if use_cpu_toks else device
        tok_hist = torch.full((batch_size, max(0, max_n - 1)), model.cfg.vocab_size, dtype=torch.int64, device=hist_dev)

        def _do_step(idx: int) -> None:
            pos = context_len + idx
            tok_d = step_toks_dev[:, idx : idx + 1]
            u = F.embedding(tok_d, emb_w)
            nonlocal tok_hist
            win = None
            if use_eng:
                cur_t = step_toks[:, idx : idx + 1] if use_cpu_toks else tok_d.to(torch.int64)
                win = torch.cat([tok_hist, cur_t], dim=1) if max_n > 1 else cur_t
                if max_n > 1:
                    tok_hist = win[:, 1:]
            for l, blk in enumerate(model.blocks):
                key = str(l)
                if use_eng and key in model.engram_modules:
                    u, conv_bufs[key] = model.engram_modules[key].forward_step(
                        u,
                        win,  # type: ignore[arg-type]
                        conv_bufs[key],
                        quant_ctx=None,
                        cpu_tables=pre_cpu.get(key) if pre_cpu is not None else None,
                        cpu_tables_int8=pre_cpu_i8.get(key) if pre_cpu_i8 is not None else None,
                    )
                u = blk.forward_step(u, pos, cos, sin, caches[l], None)
            _ = F.linear(model.final_norm(u), emb_w)

        for i in range(warmup_steps):
            _do_step(i)
        sync_device(device)
        t0 = time.perf_counter()
        for i in range(warmup_steps, warmup_steps + decode_steps):
            _do_step(i)
        sync_device(device)
        return (time.perf_counter() - t0) * 1000.0

    times = [_run_once() for _ in range(repeats)]
    med_ms = float(statistics.median(times))
    ms_per_step = med_ms / decode_steps
    tok_per_s = (batch_size * decode_steps) / (med_ms / 1000.0)
    if was_training:
        model.train()
    return {
        "context_len": int(context_len),
        "batch_size": int(batch_size),
        "decode_steps": int(decode_steps),
        "repeats": int(repeats),
        "hostram_mode": hostram_mode,
        "ms_per_step": round(ms_per_step, 3),
        "ms_per_tok_eff": round(ms_per_step / batch_size, 4),
        "tok_per_s": round(tok_per_s, 1),
    }


# ---------------------------------------------------------------------------
# Compact Weight-Folded FP16 + Per-Row INT8 Engram Rescorer Export / Reload
# ---------------------------------------------------------------------------

@torch.no_grad()
def export_compact_rescorer_5m(
    model: Phase3FLM,
    export_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fold R=1 `direct_ag`, store backbone weights in FP16 and Engram tables in per-row INT8 + FP16 scales."""
    m_cpu = model.to("cpu").eval()
    m_wf = true_weight_fold_r1_3f(m_cpu, cast_bias_fp16=True).eval()

    bb_state: dict[str, torch.Tensor] = {}
    engram_int8: dict[str, list[dict[str, torch.Tensor]]] = {}
    for k, v in m_wf.state_dict().items():
        if "engram_modules." in k and ".tables." in k:
            continue
        bb_state[k] = v.detach().to(torch.float16).contiguous()

    for key, mod in m_wf.engram_modules.items():
        tabs = []
        for tab in mod.tables:
            w = tab.weight.detach().float()
            amax = w.abs().amax(dim=-1, keepdim=True)
            scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax)).to(torch.float16)
            scale_f = torch.clamp(scale.float(), min=1e-7)
            q = torch.clamp(torch.round(w / scale_f), -127.0, 127.0).to(torch.int8).contiguous()
            tabs.append({"q": q, "scale": scale.contiguous()})
        engram_int8[key] = tabs

    payload = {
        "format": "gate5m_folded_fp16_engram_int8_v1",
        "config": asdict(m_wf.cfg),
        "backbone_fp16": bb_state,
        "engram_tables_int8": engram_int8,
        "meta": extra_meta or {},
    }
    export_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(export_path))
    file_bytes = export_path.stat().st_size
    return {
        "export_path": str(export_path),
        "file_bytes": int(file_bytes),
        "file_mib": round(file_bytes / 1048576.0, 3),
        "format": payload["format"],
        "folded_direct_ag": True,
    }


@torch.no_grad()
def load_compact_rescorer_5m(export_path: Path, device: torch.device | str = "cpu") -> tuple[Phase3FLM, dict[str, Any]]:
    """Reload compact FP16-backbone + per-row INT8-Engram checkpoint into an executable `Phase3FLM` (FP32 compute)."""
    ck = torch.load(str(export_path), map_location="cpu", weights_only=True)
    raw_cfg = dict(ck["config"])
    for k in ("global_layers", "engram_layers", "engram_orders"):
        if k in raw_cfg and isinstance(raw_cfg[k], list):
            raw_cfg[k] = tuple(raw_cfg[k])
    cfg = Phase3FConfig(**raw_cfg)
    m = Phase3FLM(cfg).eval()

    # Load backbone FP16 -> FP32 (ensuring folded bias Parameters exist on modules!)
    for k, v in ck["backbone_fp16"].items():
        parts = k.split(".")
        mod: nn.Module = m
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if getattr(mod, leaf, None) is None and leaf == "bias":
            setattr(mod, leaf, nn.Parameter(v.float()))
        else:
            getattr(mod, leaf).data.copy_(v.float())

    # Dequantize per-row INT8 Engram tables -> FP32
    for key, tabs in ck["engram_tables_int8"].items():
        eng_mod = m.engram_modules[key]
        for tab, entry in zip(eng_mod.tables, tabs):
            w_deq = entry["q"].float() * entry["scale"].float()
            tab.weight.data.copy_(w_deq)

    return m.to(device).eval(), ck.get("meta", {})
