"""Experiment 3A.1 — Zero-Retraining Recirculation (arXiv:2608.17981, Google DeepMind).

Hooks the 10-line norm-matched Recirculation update onto frozen `11_muon_qk_std`
checkpoints (ZERO retraining, 0 extra weights):
    z'_{t, d} = alpha * (||z_{t, d}||_2 / (||z_{t, s}||_2 + eps)) * z_{t, s} + (1 - alpha) * z_{t, d}

Records BOTH:
  - `kv_refresh` (paper's exact cross-step KV-refresh Recirculation `z_{t+1,t,d}`:
    token t's logits come from pass 1 reading recirculated KV caches of 0..t-1;
    token t's refresh runs in parallel batch=2 alongside token t+1 at ~0 extra decode latency)
  - `self_recirc` (causal think-twice variant where token t's logits come from its own refreshed pass 2)

Also benchmarks exact GTX 1650 decode (B=1 vs B=2 parallel refresh) and prefill overhead!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import (
    get_peak_vram_mib,
    load_val_byte_table,
    paired_stats,
    resolve_data_dir,
    setup_cuda_guardrail,
)
from math_for_llms.phase3.models_3a import Phase3Config, Phase3LM


@torch.no_grad()
def forward_recirculation(
    model: Phase3LM,
    tokens: torch.Tensor,
    src_layer: int,
    dst_layer: int,
    alpha: float,
    quant_override: str = "none",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal Recirculation forward pass on a frozen Phase3LM.

    Layer depth convention for L=6 blocks (blocks[0..5]):
      depth 0 = embedding output (entering blocks[0])
      depth l = output of blocks[l-1] (entering blocks[l]) for l=1..5
      depth 6 = output of blocks[5] (entering final_norm)

    Requires: 0 <= dst_layer < src_layer <= L.
    Returns: (logits_kv_refresh, logits_self_recirc), each (B, T, V).
    """
    L = model.cfg.layers
    assert 0 <= dst_layer < src_layer <= L, f"Invalid (dst={dst_layer}, src={src_layer}) for L={L}"
    qctx = model.quant_ctx(quant_override)
    emb_w = model.tok_emb.weight
    if qctx["mode"] != "none":
        from math_for_llms.phase3.eval_suite import apply_phase3_weight_quant
        emb_w = apply_phase3_weight_quant(emb_w, qctx)

    B, T = tokens.shape
    x_all = F.embedding(tokens, emb_w)  # (B, T, D)

    k_caches = [
        torch.empty(B, model.cfg.kv_heads, T, model.cfg.head_dim, device=tokens.device, dtype=x_all.dtype)
        for _ in range(L)
    ]
    v_caches = [
        torch.empty(B, model.cfg.kv_heads, T, model.cfg.head_dim, device=tokens.device, dtype=x_all.dtype)
        for _ in range(L)
    ]

    logits_kv = torch.empty(B, T, model.cfg.vocab_size, device=tokens.device, dtype=x_all.dtype)
    logits_self = torch.empty(B, T, model.cfg.vocab_size, device=tokens.device, dtype=x_all.dtype)

    for t in range(T):
        # --- Pass 1: fresh token t attends to already-recirculated KV cache [0..t-1] + fresh [t] ---
        h = x_all[:, t : t + 1, :]
        z_d = h if dst_layer == 0 else None
        z_s = None

        for l, blk in enumerate(model.blocks):
            if l == dst_layer:
                z_d = h
            q, k, v = blk.attn.project_qkv_pos(blk.norm1(h), t, model.rope_cos, model.rope_sin, qctx)
            k_caches[l][:, :, t : t + 1, :] = k
            v_caches[l][:, :, t : t + 1, :] = v
            h = h + blk.attn.attend_cached(q, k_caches[l][:, :, : t + 1, :], v_caches[l][:, :, : t + 1, :], qctx)
            h = h + blk.mlp(blk.norm2(h), qctx)
            if (l + 1) == src_layer:
                z_s = h

        logits_kv[:, t : t + 1, :] = F.linear(model.final_norm(h), emb_w)

        # --- Pass 2: norm-matched recirculation refresh for token t from dst_layer .. L-1 ---
        if alpha == 0.0:
            logits_self[:, t : t + 1, :] = logits_kv[:, t : t + 1, :]
            continue

        norm_d = torch.linalg.vector_norm(z_d.float(), ord=2, dim=-1, keepdim=True)
        norm_s = torch.linalg.vector_norm(z_s.float(), ord=2, dim=-1, keepdim=True)
        z_d_new = (alpha * (norm_d / (norm_s + 1e-6)) * z_s.float() + (1.0 - alpha) * z_d.float()).to(z_d.dtype)

        h_ref = z_d_new
        for l in range(dst_layer, L):
            blk = model.blocks[l]
            q, k, v = blk.attn.project_qkv_pos(blk.norm1(h_ref), t, model.rope_cos, model.rope_sin, qctx)
            # Overwrite token t's KV slot with recirculated KV before token t+1 reads it!
            k_caches[l][:, :, t : t + 1, :] = k
            v_caches[l][:, :, t : t + 1, :] = v
            h_ref = h_ref + blk.attn.attend_cached(q, k_caches[l][:, :, : t + 1, :], v_caches[l][:, :, : t + 1, :], qctx)
            h_ref = h_ref + blk.mlp(blk.norm2(h_ref), qctx)

        logits_self[:, t : t + 1, :] = F.linear(model.final_norm(h_ref), emb_w)

    return logits_kv, logits_self


@torch.no_grad()
def _recirc_batch_nats(
    model: Phase3LM,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    src_layer: int,
    dst_layer: int,
    alpha: float,
    quant_override: str = "none",
) -> tuple[float, float]:
    """Memory-lean streaming cross-entropy (never materializes (B, T, V) logits in VRAM!)."""
    L = model.cfg.layers
    assert 0 <= dst_layer < src_layer <= L
    qctx = model.quant_ctx(quant_override)
    emb_w = model.tok_emb.weight
    if qctx["mode"] != "none":
        from math_for_llms.phase3.eval_suite import apply_phase3_weight_quant
        emb_w = apply_phase3_weight_quant(emb_w, qctx)

    B, T = tokens.shape
    x_all = F.embedding(tokens, emb_w)

    k_caches = [
        torch.empty(B, model.cfg.kv_heads, T, model.cfg.head_dim, device=tokens.device, dtype=x_all.dtype)
        for _ in range(L)
    ]
    v_caches = [
        torch.empty(B, model.cfg.kv_heads, T, model.cfg.head_dim, device=tokens.device, dtype=x_all.dtype)
        for _ in range(L)
    ]

    nats_kv = 0.0
    nats_self = 0.0
    for t in range(T):
        h = x_all[:, t : t + 1, :]
        z_d = h if dst_layer == 0 else None
        z_s = None

        for l, blk in enumerate(model.blocks):
            if l == dst_layer:
                z_d = h
            q, k, v = blk.attn.project_qkv_pos(blk.norm1(h), t, model.rope_cos, model.rope_sin, qctx)
            k_caches[l][:, :, t : t + 1, :] = k
            v_caches[l][:, :, t : t + 1, :] = v
            h = h + blk.attn.attend_cached(q, k_caches[l][:, :, : t + 1, :], v_caches[l][:, :, : t + 1, :], qctx)
            h = h + blk.mlp(blk.norm2(h), qctx)
            if (l + 1) == src_layer:
                z_s = h

        logits_t = F.linear(model.final_norm(h).squeeze(1), emb_w)
        loss_kv_t = float(F.cross_entropy(logits_t, targets[:, t], reduction="sum").item())
        nats_kv += loss_kv_t

        if alpha == 0.0:
            nats_self += loss_kv_t
            continue

        norm_d = torch.linalg.vector_norm(z_d.float(), ord=2, dim=-1, keepdim=True)
        norm_s = torch.linalg.vector_norm(z_s.float(), ord=2, dim=-1, keepdim=True)
        z_d_new = (alpha * (norm_d / (norm_s + 1e-6)) * z_s.float() + (1.0 - alpha) * z_d.float()).to(z_d.dtype)

        h_ref = z_d_new
        for l in range(dst_layer, L):
            blk = model.blocks[l]
            q, k, v = blk.attn.project_qkv_pos(blk.norm1(h_ref), t, model.rope_cos, model.rope_sin, qctx)
            k_caches[l][:, :, t : t + 1, :] = k
            v_caches[l][:, :, t : t + 1, :] = v
            h_ref = h_ref + blk.attn.attend_cached(q, k_caches[l][:, :, : t + 1, :], v_caches[l][:, :, : t + 1, :], qctx)
            h_ref = h_ref + blk.mlp(blk.norm2(h_ref), qctx)

        logits_ref_t = F.linear(model.final_norm(h_ref).squeeze(1), emb_w)
        nats_self += float(F.cross_entropy(logits_ref_t, targets[:, t], reduction="sum").item())

    return nats_kv, nats_self


@torch.no_grad()
def eval_recirculation_full(
    model: Phase3LM,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    src_layer: int,
    dst_layer: int,
    alpha: float,
    device: torch.device,
    seq_len: int = 256,
    eval_batch_size: int = 276,  # 4 * 276 = 1,104 sequences == 69 * 16 = 282,624 exact locked tokens!
    max_seqs: int = 0,
) -> dict[str, float]:
    model.eval()
    n_total_seqs = ((len(val_arr) - 1) // (16 * seq_len)) * 16  # exact 1,104 sequences = 282,624 tokens
    if max_seqs > 0:
        n_total_seqs = min(n_total_seqs, max_seqs)
    tot_nats_kv = 0.0
    tot_nats_self = 0.0
    tot_tokens = 0
    tot_bytes = 0

    for start_seq in range(0, n_total_seqs, eval_batch_size):
        end_seq = min(start_seq + eval_batch_size, n_total_seqs)
        xs, ys = [], []
        for idx in range(start_seq, end_seq):
            s = idx * seq_len
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + 1 + seq_len])
        x_np = np.stack(xs).astype(np.int64)
        y_np = np.stack(ys).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)

        n_kv, n_sf = _recirc_batch_nats(model, x, y, src_layer=src_layer, dst_layer=dst_layer, alpha=alpha)
        tot_nats_kv += n_kv
        tot_nats_self += n_sf
        tot_tokens += int(y_np.size)
        tot_bytes += int(token_bytes[y_np].sum())

    nats_kv = tot_nats_kv / tot_tokens
    nats_self = tot_nats_self / tot_tokens
    return {
        "kv_val_loss": round(nats_kv, 5),
        "kv_val_ppl": round(math.exp(min(20.0, nats_kv)), 3),
        "kv_val_bpb": round(tot_nats_kv / (tot_bytes * math.log(2.0)), 5),
        "self_val_loss": round(nats_self, 5),
        "self_val_ppl": round(math.exp(min(20.0, nats_self)), 3),
        "self_val_bpb": round(tot_nats_self / (tot_bytes * math.log(2.0)), 5),
        "val_tokens": tot_tokens,
    }


@torch.no_grad()
def benchmark_recirculation_overhead(model: Phase3LM, device: torch.device, src_layer: int = 5, dst_layer: int = 1, alpha: float = 0.15) -> dict:
    """Measure exact GTX 1650 decode (B=1 vs B=2 parallel refresh) and prefill (T=256) latency."""
    model.eval()
    T = model.cfg.seq_len
    toks = torch.randint(1, model.cfg.vocab_size, (1, T), device=device)

    # 1. Prefill T=256: standard parallel vs serial Recirculation
    for _ in range(3):
        _ = model(toks)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = model(toks)
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefill_base_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    # Serial recirculation prefill (T=256)
    _ = forward_recirculation(model, toks, src_layer=src_layer, dst_layer=dst_layer, alpha=alpha)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        _ = forward_recirculation(model, toks, src_layer=src_layer, dst_layer=dst_layer, alpha=alpha)
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefill_recirc_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

    # 2. Decode single-token step at context length 128: B=1 (standard) vs B=2 (parallel batch=2 refresh)
    L = model.cfg.layers
    ctx_len = 128
    k_c1 = [torch.randn(1, model.cfg.kv_heads, ctx_len, model.cfg.head_dim, device=device) for _ in range(L)]
    v_c1 = [torch.randn(1, model.cfg.kv_heads, ctx_len, model.cfg.head_dim, device=device) for _ in range(L)]
    k_c2 = [torch.randn(2, model.cfg.kv_heads, ctx_len, model.cfg.head_dim, device=device) for _ in range(L)]
    v_c2 = [torch.randn(2, model.cfg.kv_heads, ctx_len, model.cfg.head_dim, device=device) for _ in range(L)]
    x1 = torch.randn(1, 1, model.cfg.dim, device=device)
    x2 = torch.randn(2, 1, model.cfg.dim, device=device)

    def decode_step(x_in, kc, vc):
        h = x_in
        for l, blk in enumerate(model.blocks):
            q, k, v = blk.attn.project_qkv_pos(blk.norm1(h), ctx_len - 1, model.rope_cos, model.rope_sin, None)
            h = h + blk.attn.attend_cached(q, kc[l], vc[l], None)
            h = h + blk.mlp(blk.norm2(h), None)
        return model.final_norm(h)

    for _ in range(10):
        _ = decode_step(x1, k_c1, v_c1)
        _ = decode_step(x2, k_c2, v_c2)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(100):
        _ = decode_step(x1, k_c1, v_c1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    decode_b1_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    t0 = time.perf_counter()
    for _ in range(100):
        _ = decode_step(x2, k_c2, v_c2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    decode_b2_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    return {
        "prefill_base_ms": round(prefill_base_ms, 2),
        "prefill_recirc_ms": round(prefill_recirc_ms, 2),
        "prefill_overhead_x": round(prefill_recirc_ms / max(1e-6, prefill_base_ms), 2),
        "decode_b1_ms": round(decode_b1_ms, 3),
        "decode_b2_parallel_ms": round(decode_b2_ms, 3),
        "decode_overhead_x": round(decode_b2_ms / max(1e-6, decode_b1_ms), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", type=str, required=True, help="Directory with 3a_baseline_s{42,43,44}.pt")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--data-dir", type=str, default=None)
    args = p.parse_args()

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(args.data_dir)
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all 3 frozen baseline checkpoints
    models: dict[int, Phase3LM] = {}
    for seed in args.seeds:
        ckpt_path = Path(args.ckpt_dir) / f"3a_baseline_s{seed}.pt"
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = Phase3Config(**ckpt["config"])
        m = Phase3LM(cfg).to(device)
        m.load_state_dict(ckpt["state_dict"], strict=True)
        m.eval()
        models[seed] = m

    # Sanity check: alpha=0.0 matches parallel baseline to <1e-4 AND strict causality holds
    m0 = models[args.seeds[0]]
    test_x = torch.randint(1, m0.cfg.vocab_size, (2, 32), device=device)
    with torch.no_grad():
        ref_logits = m0(test_x)
        lkv0, lself0 = forward_recirculation(m0, test_x, src_layer=5, dst_layer=1, alpha=0.0)
        err0 = float((ref_logits - lkv0).abs().max().item())
        assert err0 < 1e-4, f"Recirculation alpha=0 mismatch: {err0}"
        # Strict causality check with alpha=0.2
        test_x2 = test_x.clone()
        test_x2[:, 16:] = torch.randint(1, m0.cfg.vocab_size, (2, 16), device=device)
        lkv_a, lself_a = forward_recirculation(m0, test_x, src_layer=5, dst_layer=1, alpha=0.2)
        lkv_b, lself_b = forward_recirculation(m0, test_x2, src_layer=5, dst_layer=1, alpha=0.2)
        leak_kv = float((lkv_a[:, :16, :] - lkv_b[:, :16, :]).abs().max().item())
        leak_self = float((lself_a[:, :16, :] - lself_b[:, :16, :]).abs().max().item())
        assert leak_kv < 1e-4 and leak_self < 1e-4, f"Recirculation causality violation: {leak_kv}, {leak_self}"
    print(f"[Recirculation Sanity PASS] alpha=0 err={err0:.2e} | causal leak kv={leak_kv:.2e}, self={leak_self:.2e}", flush=True)

    # Phase 1: Coarse sweep on seed 42 over (s, d, alpha) using 276 seqs (70,656 tok), then FULL 282,624-tok 3-seed confirm!
    pairs = [
        (3, 1), (4, 1), (5, 1), (6, 1),
        (4, 2), (5, 2), (6, 2),
        (5, 3), (6, 3),
        (5, 0), (6, 0),
    ]
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25]

    base_s42_coarse = eval_recirculation_full(models[args.seeds[0]], val_arr, token_bytes, src_layer=5, dst_layer=1, alpha=0.0, device=device, max_seqs=276)
    print(f"\n[3A.1 Coarse Baseline s{args.seeds[0]} (70.7k tok)] PPL={base_s42_coarse['kv_val_ppl']:.3f} | BPB={base_s42_coarse['kv_val_bpb']:.5f}", flush=True)

    sweep_s42 = []
    for (s, d) in pairs:
        for a in alphas:
            r = eval_recirculation_full(models[args.seeds[0]], val_arr, token_bytes, src_layer=s, dst_layer=d, alpha=a, device=device, max_seqs=276)
            entry = {"s": s, "d": d, "alpha": a, **r}
            sweep_s42.append(entry)
            print(
                f"  s={s} d={d} a={a:.2f} | kv_PPL={r['kv_val_ppl']:6.3f} (bpb={r['kv_val_bpb']:.5f}) "
                f"| self_PPL={r['self_val_ppl']:6.3f} (bpb={r['self_val_bpb']:.5f})",
                flush=True,
            )

    # Pick top configs (best kv_refresh, best self_recirc, plus canonical (s=3,d=1,a=0.05), (s=5,d=1,a=0.15), (s=4,d=2,a=0.10))
    best_kv = min(sweep_s42, key=lambda x: x["kv_val_ppl"])
    best_self = min(sweep_s42, key=lambda x: x["self_val_ppl"])
    eval_configs = []
    for cfg_tuple in [
        (best_kv["s"], best_kv["d"], best_kv["alpha"]),
        (best_self["s"], best_self["d"], best_self["alpha"]),
        (3, 1, 0.05),
        (5, 1, 0.05),
        (5, 1, 0.15),
        (4, 2, 0.10),
    ]:
        if cfg_tuple not in eval_configs:
            eval_configs.append(cfg_tuple)

    print(f"\n[3A.1 3-Seed FULL 282,624-tok Confirmation] Evaluating baseline + {len(eval_configs)} configs across seeds {args.seeds}...", flush=True)
    base_3seed = {}
    for seed in args.seeds:
        base_3seed[seed] = eval_recirculation_full(models[seed], val_arr, token_bytes, src_layer=5, dst_layer=1, alpha=0.0, device=device)

    confirm_results = {}
    for (s, d, a) in eval_configs:
        key = f"s{s}_d{d}_a{a:.2f}"
        per_seed = {}
        for seed in args.seeds:
            per_seed[seed] = eval_recirculation_full(models[seed], val_arr, token_bytes, src_layer=s, dst_layer=d, alpha=a, device=device)
        kv_ppls = [per_seed[sd]["kv_val_ppl"] for sd in args.seeds]
        kv_bpbs = [per_seed[sd]["kv_val_bpb"] for sd in args.seeds]
        self_ppls = [per_seed[sd]["self_val_ppl"] for sd in args.seeds]
        self_bpbs = [per_seed[sd]["self_val_bpb"] for sd in args.seeds]
        base_ppls = [base_3seed[sd]["kv_val_ppl"] for sd in args.seeds]
        base_bpbs = [base_3seed[sd]["kv_val_bpb"] for sd in args.seeds]

        confirm_results[key] = {
            "s": s, "d": d, "alpha": a,
            "per_seed": per_seed,
            "kv_ppl_stats": paired_stats(kv_ppls, base_ppls),
            "kv_bpb_stats": paired_stats(kv_bpbs, base_bpbs),
            "self_ppl_stats": paired_stats(self_ppls, base_ppls),
            "self_bpb_stats": paired_stats(self_bpbs, base_bpbs),
        }
        st_kv = confirm_results[key]["kv_ppl_stats"]
        st_sf = confirm_results[key]["self_ppl_stats"]
        print(
            f"  [{key}] KV_PPL={st_kv['arm_mean']:.3f} +/- {st_kv['arm_std']:.3f} (delta={st_kv['delta_mean']:+.3f}, p={st_kv['p_value']:.4f}) "
            f"| SELF_PPL={st_sf['arm_mean']:.3f} +/- {st_sf['arm_std']:.3f} (delta={st_sf['delta_mean']:+.3f}, p={st_sf['p_value']:.4f})",
            flush=True,
        )

    overhead = benchmark_recirculation_overhead(models[args.seeds[0]], device, src_layer=best_kv["s"], dst_layer=best_kv["d"], alpha=best_kv["alpha"])
    peak_vram = get_peak_vram_mib(device)
    print(f"\n[3A.1 Latency] {overhead} | Peak VRAM={peak_vram} MiB", flush=True)

    summary = {
        "seeds": args.seeds,
        "baseline_3seed": base_3seed,
        "best_s42_kv": best_kv,
        "best_s42_self": best_self,
        "sweep_s42": sweep_s42,
        "confirm_3seed": confirm_results,
        "overhead": overhead,
        "peak_vram_mib": peak_vram,
    }
    out_file = out_dir / "exp_3a1_recirculation.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
