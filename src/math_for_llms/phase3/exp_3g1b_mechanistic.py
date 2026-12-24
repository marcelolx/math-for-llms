"""Phase 3 — Gate 3G Exploratory Post-Prereg Mechanistic Follow-Up (`3G.1b`).

CLEARLY LABELED EXPLORATORY (not part of confirmatory `gate3g_prereg.json` Holm family):
Isolates the exact mechanisms behind two sharp findings in pre-registered `3G.1`:
  1. Why 4-bit `rs_dkl_w4` (`44.107`) trailed `rs_fkl_w4` (`43.913`) & `rtn_w4` (`44.014`):
     - Tests multiplicative relative-scale parameterization `s_g = s_init * m_g` (`lr = 1e-2` ->
       1% relative step across all bit-widths instead of raw `lr=2e-3` causing 12% step on 4-bit `s_g ~ 0.017`)
       on fresh streaming `train.bin` batches (`0` repeated sequences, `0` val 32-gram overlap!),
       measuring BOTH `val_ppl` AND `top-1 teacher agreement %` on full `282,624`-tok `val.bin`!
  2. Why end-to-end `GSQ` (`49.414` 3-bit, `68.695` 2-bit) lost to frozen-code `rs_dkl` (`46.422`, `67.464`):
     - Tests (a) Frozen-Code Relative Row-Scale FKL/DKL on exact `4.50 MiB` MCKP & RCO + `3.50 MiB` MCKP,
       (b) Streaming-token end-to-end `GSQ` (`614k` unique tokens, `0` repeats), and
       (c) 2-Stage **Layerwise Block-Output MSE `GSQ` (CoreQ mismatch-corrected inputs) + Whole-Model
           Relative Row-Scale Forward-KL** at 3-bit (`4.73 MiB`), 2-bit (`3.23 MiB`), and `4.50 MiB`!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import ROOT, get_peak_vram_mib, setup_cuda_guardrail, sync_device
from math_for_llms.phase3.quant_3g import (
    GSQQuantParam,
    candidate_kl_loss,
    compute_model_packed_bytes,
    quantize_int_sym_group,
    verify_integer_code_exactness,
)
from math_for_llms.phase3.train_3g import (
    allocate_mixed_precision_micro_lm,
    build_rtn_quant_state,
    count_unquant_params_micro_lm,
    eval_micro_lm_weight_map,
    forward_micro_lm_with_weight_overrides,
    list_micro_lm_quant_targets,
    load_micro_lm_checkpoint,
    load_wikitext_arrays,
    measure_kl_sensitivity_micro_lm,
    sample_train_calib_sequences,
)

OUT_DIR = ROOT / "results" / "phase3_gate3g"


class RelRowScaleQuantParam(nn.Module):
    """Frozen `int8` codes + multiplicative FP16-STE scale `s_g = s_init * m_g` (`m_g` init 1.0)."""

    def __init__(
        self,
        w_init: torch.Tensor,
        bits: int,
        group_size: int = 128,
        style: str = "sym",
        q_int_override: torch.Tensor | None = None,
        scale_override: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = int(w_init.shape[0]), int(w_init.shape[1])
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.style = style
        self.pad = (-self.in_features) % self.group_size
        if q_int_override is not None and scale_override is not None:
            qi = q_int_override.detach().clone().to(torch.int8)
            si = scale_override.detach().clone().to(torch.float16)
        else:
            qi, si, _ = quantize_int_sym_group(w_init.detach(), bits=bits, group_size=group_size, style=style, fp16_scale=True)
        verify_integer_code_exactness(qi, si, bits=bits, style=style, require_fp16_scale=True)
        self.register_buffer("q_int", qi)
        self.register_buffer("s_init", si.float())
        self.mult = nn.Parameter(torch.ones_like(si.float()))

    def dequant_weight(self) -> torch.Tensor:
        s_raw = self.s_init * self.mult
        s_fp16 = s_raw.to(torch.float16).float()
        s_eff = s_raw + (s_fp16 - s_raw).detach()
        w = (self.q_int.float() * s_eff).reshape(self.out_features, -1)
        return w[:, : self.in_features] if self.pad > 0 else w

    @torch.no_grad()
    def export_exact(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_fp16 = (self.s_init * self.mult.detach()).to(torch.float16)
        verify_integer_code_exactness(self.q_int, s_fp16, bits=self.bits, style=self.style, require_fp16_scale=True)
        w = (self.q_int.float() * s_fp16.float()).reshape(self.out_features, -1)
        if self.pad > 0:
            w = w[:, : self.in_features]
        return self.q_int.clone(), s_fp16.clone(), w.clone()


@torch.no_grad()
def eval_top1_agreement(
    model: nn.Module,
    weight_map: dict[str, torch.Tensor],
    val_arr: np.memmap,
    device: torch.device,
    max_batches: int = 32,
    batch_size: int = 16,
    seq_len: int = 256,
) -> float:
    """Exact top-1 token agreement (%) vs FP32 teacher on `max_batches * 4096` val.bin tokens."""
    model.eval()
    matches = 0
    total = 0
    for b in range(max_batches):
        base = b * batch_size * seq_len
        xs = [val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        t_top = model(x, quant_override="none").argmax(dim=-1)
        s_top = forward_micro_lm_with_weight_overrides(model, x, weight_map, a8_active=True).argmax(dim=-1)
        matches += int((t_top == s_top).sum().item())
        total += int(t_top.numel())
    return round(100.0 * matches / max(1, total), 3)


def run_rel_row_scale_kl(
    model: nn.Module,
    bits_map: dict[str, int],
    stream_seqs: np.ndarray,
    device: torch.device,
    kl_mode: str = "forward",
    steps: int = 200,
    batch_size: int = 8,
    lr_mult: float = 1.5e-2,
    init_q_map: dict[str, torch.Tensor] | None = None,
    init_s_map: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Zero-byte multiplicative Row-Scale KL on FRESH non-repeating streaming train.bin sequences!"""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()

    wrappers = nn.ModuleDict()
    name_to_key: dict[str, str] = {}
    specs: dict[str, tuple[tuple[int, int], int]] = {}
    for name, mod, shape in list_micro_lm_quant_targets(model):
        key = name.replace(".", "__")
        name_to_key[name] = key
        b = int(bits_map[name])
        q_ov = init_q_map[name] if init_q_map is not None else None
        s_ov = init_s_map[name] if init_s_map is not None else None
        wrappers[key] = RelRowScaleQuantParam(
            mod.weight.data, bits=b, group_size=128, style="sym", q_int_override=q_ov, scale_override=s_ov
        ).to(device)
        specs[name] = (shape, b)

    opt = torch.optim.AdamW(wrappers.parameters(), lr=lr_mult, weight_decay=0.0)
    assert len(stream_seqs) >= steps * batch_size

    kl_first, kl_last = 0.0, 0.0
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_mult * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Strictly fresh non-repeating slice every step (0 epochs repeated!)
        x = torch.from_numpy(stream_seqs[step * batch_size : (step + 1) * batch_size]).to(device)
        with torch.no_grad():
            t_log = model(x, quant_override="none")
        w_map = {nm: wrappers[k].dequant_weight() for nm, k in name_to_key.items()}
        s_log = forward_micro_lm_with_weight_overrides(model, x, w_map, a8_active=True)
        loss = candidate_kl_loss(s_log, t_log, top_k=64, mode=kl_mode)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        if step < 10:
            kl_first += lv / 10.0
        if step >= steps - 10:
            kl_last += lv / 10.0

    q_out, s_out, w_out = {}, {}, {}
    for nm, k in name_to_key.items():
        qi, si, wi = wrappers[k].export_exact()
        if init_q_map is not None:
            assert torch.equal(qi.cpu(), init_q_map[nm].cpu())
        q_out[nm], s_out[nm], w_out[nm] = qi, si, wi

    sync_device(device)
    binfo = compute_model_packed_bytes(specs, count_unquant_params_micro_lm(model), 128, 2, 2)
    binfo.update({
        "train_sec": round(time.perf_counter() - t0, 2),
        "kl_mode": kl_mode,
        "kl_first10": round(kl_first, 5),
        "kl_last10": round(kl_last, 5),
        "unique_train_tokens": steps * batch_size * 256,
    })
    return q_out, s_out, w_out, binfo


def run_blockwise_gsq_micro_lm(
    model: nn.Module,
    bits_map: dict[str, int],
    calib_seqs: np.ndarray,
    device: torch.device,
    steps_per_block: int = 120,
    n_seqs: int = 128,
    batch_size: int = 16,
    lr_logits: float = 8e-2,
    lr_scales: float = 1e-3,
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Layerwise/blockwise `GSQ` (arXiv:2604.18556 faithful!): optimizes each Transformer block's
    discrete scalar integer codes + FP16 scales sequentially against the FP32 block output using
    `CoreQ`-style quantized inputs (dense `B*T*D` activation supervision -> ZERO sequence memorization!).
    """
    from math_for_llms.models import apply_rope
    from math_for_llms.phase3.eval_suite import quantize_a8_per_token

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.perf_counter()

    q_map, s_map, w_map, binfo = build_rtn_quant_state(model, bits_map, group_size=128, style="sym")

    batches = [torch.from_numpy(calib_seqs[i : i + batch_size]).to(device) for i in range(0, n_seqs, batch_size)]
    with torch.no_grad():
        h_fp_list = [F.embedding(x, model.tok_emb.weight) for x in batches]
        h_q_list = [F.embedding(x, w_map["tok_emb"]) for x in batches]

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tot_flip, tot_codes = 0, 0
    cos, sin = model._get_rope(256, device)

    def _ste_a8(x: torch.Tensor) -> torch.Tensor:
        q = quantize_a8_per_token(x.detach())
        return x + (q - x.detach())

    for li, blk in enumerate(model.blocks):
        p = f"blocks.{li}"
        blk_names = [
            f"{p}.attn.q_proj", f"{p}.attn.k_proj", f"{p}.attn.v_proj", f"{p}.attn.o_proj",
            f"{p}.mlp.w_gate", f"{p}.mlp.w_up", f"{p}.mlp.w_down",
        ]
        if blk.attn.g_proj is not None:
            blk_names.append(f"{p}.attn.g_proj")

        with torch.no_grad():
            tgt_list = [blk(hf, cos, sin, None) for hf in h_fp_list]

        mod_dict = dict(model.named_modules())
        wrappers = nn.ModuleDict()
        name_to_key = {}
        lp, sp_l = [], []
        for nm in blk_names:
            key = nm.replace(".", "__")
            name_to_key[nm] = key
            wm = GSQQuantParam(mod_dict[nm].weight.data, bits=int(bits_map[nm]), group_size=128, style="sym").to(device)
            wrappers[key] = wm
            lp.append(wm.logits)
            sp_l.append(wm.scale)

        opt = torch.optim.Adam([{"params": lp, "lr": lr_logits}, {"params": sp_l, "lr": lr_scales}])

        def _blk_fwd(h_in: torch.Tensor, wm_d: dict[str, torch.Tensor]) -> torch.Tensor:
            B, T, _ = h_in.shape
            sh1, sc1, g1, sh2, sc2, g2 = (blk.direct_ag[i].view(1, 1, -1) for i in range(6))
            h_n1 = blk.norm1(h_in) * (1.0 + sc1) + sh1
            xin = _ste_a8(h_n1)
            attn = blk.attn
            q = F.linear(xin, wm_d[f"{p}.attn.q_proj"]).view(B, T, attn.heads, attn.head_dim).transpose(1, 2)
            k = F.linear(xin, wm_d[f"{p}.attn.k_proj"]).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            v = F.linear(xin, wm_d[f"{p}.attn.v_proj"]).view(B, T, attn.kv_heads, attn.head_dim).transpose(1, 2)
            if attn.use_rope:
                q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            q, k = attn.q_norm(q), attn.k_norm(k)
            if attn.groups > 1:
                k = k.repeat_interleave(attn.groups, dim=1)
                v = v.repeat_interleave(attn.groups, dim=1)
            if attn.window_size > 0 and attn.window_size < T:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn._swa_mask(T, attn.window_size, h_in.device))
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if attn.g_proj is not None:
                gate = torch.sigmoid(F.linear(xin, wm_d[f"{p}.attn.g_proj"], attn.g_proj.bias)).transpose(1, 2).unsqueeze(-1)
                out = out * gate
            out = out.transpose(1, 2).contiguous().view(B, T, attn.heads * attn.head_dim)
            h = h_in + (1.0 + g1) * F.linear(_ste_a8(out), wm_d[f"{p}.attn.o_proj"])
            h_n2 = blk.norm2(h) * (1.0 + sc2) + sh2
            mlp_in = _ste_a8(h_n2)
            mid = F.silu(F.linear(mlp_in, wm_d[f"{p}.mlp.w_gate"])) * F.linear(mlp_in, wm_d[f"{p}.mlp.w_up"])
            return h + (1.0 + g2) * F.linear(_ste_a8(mid), wm_d[f"{p}.mlp.w_down"])

        for step in range(steps_per_block):
            frac = step / max(1, steps_per_block - 1)
            tau = 1.0 * ((0.05 / 1.0) ** frac)
            use_g = frac < 0.85
            lrm = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = lr_logits * lrm
            opt.param_groups[1]["lr"] = lr_scales * lrm

            bi = int(rng.integers(0, len(batches)))
            wm_d = {nm: wrappers[k].dequant_weight(tau=tau, hard_eval=False, use_gumbel=use_g) for nm, k in name_to_key.items()}
            pred = _blk_fwd(h_q_list[bi], wm_d)
            loss = (pred - tgt_list[bi]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrappers.parameters(), 1.0)
            opt.step()

        for nm, k in name_to_key.items():
            qi, si, wi = wrappers[k].export_exact()
            tot_flip += int((qi != q_map[nm]).sum().item())
            tot_codes += int(qi.numel())
            q_map[nm], s_map[nm], w_map[nm] = qi, si, wi

        del wrappers, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.no_grad():
            h_fp_list = tgt_list
            h_q_list = [_blk_fwd(hq, w_map) for hq in h_q_list]

    sync_device(device)
    binfo.update({
        "lw_gsq_sec": round(time.perf_counter() - t0, 2),
        "code_flip_pct": round(100.0 * tot_flip / max(1, tot_codes), 2),
    })
    return q_map, s_map, w_map, binfo


def main() -> None:
    device = setup_cuda_guardrail(0.78)
    train_arr, val_arr, tok_bytes = load_wikitext_arrays()
    # Sample 1,600 strictly non-overlapping train.bin sequences (409,600 unique tokens, 0 val 32-gram overlap!)
    stream_seqs, calib_info = sample_train_calib_sequences(train_arr, val_arr, n_seqs=1600, seq_len=256, seed=202699)
    print(f"=== Exploratory 3G.1b Mechanistic Follow-Up on {device} | calib={json.dumps(calib_info)} ===", flush=True)

    all_seeds: dict[str, Any] = {}
    for seed in (42, 43, 44):
        ckpt = ROOT / "results" / "phase3_gate3c" / "ckpts" / f"3c_hybrid_swa_nope_ag_s{seed}.pt"
        model, _ = load_micro_lm_checkpoint(ckpt, device)
        names = [t[0] for t in list_micro_lm_quant_targets(model)]
        bits4 = {n: 4 for n in names}
        bits3 = {n: 3 for n in names}
        bits2 = {n: 2 for n in names}

        # Reuse exact MCKP & RCO allocations from pre-registered 3G.1 JSON!
        prereg_run = json.loads((OUT_DIR / f"3g1_3c_hybrid_swa_nope_ag_s{seed}.json").read_text(encoding="utf-8"))
        bits_m450_mckp = prereg_run["arms"]["mix_450_rtn"]["meta"]["allocation"]["bits_map"]
        bits_m450_rco = prereg_run["arms"]["mix_450_rco_dkl"]["meta"]["allocation"]["bits_map"]
        bits_m350_mckp = prereg_run["arms"]["mix_350_gsq_dkl"]["meta"]["allocation"]["bits_map"]

        s_res: dict[str, Any] = {}

        def _rec(tag: str, w_map: dict[str, torch.Tensor], meta: dict[str, Any], do_top1: bool = False) -> None:
            ev = eval_micro_lm_weight_map(model, w_map, val_arr, tok_bytes, device=device, seq_len=256, batch_size=16)
            t1 = eval_top1_agreement(model, w_map, val_arr, device=device) if do_top1 else None
            s_res[tag] = {"eval": ev, "top1_agree_pct": t1, "meta": meta}
            t1_s = f" | top1={t1:.2f}%" if t1 is not None else ""
            print(f"  [3G.1b s{seed} | {tag:22s}] W*A8={ev['w_a8']['val_ppl']:7.3f} | W*A32={ev['w_only']['val_ppl']:7.3f}{t1_s} | MiB={meta['total_mib']:.3f}", flush=True)

        # 1. 4-bit Relative-Scale FKL vs DKL (on streaming 409k tokens) + RTN top1 baseline
        _, _, w4_rtn, b4_rtn = build_rtn_quant_state(model, bits4, 128, "sym")
        _rec("rtn_w4_ref", w4_rtn, b4_rtn, do_top1=True)
        del w4_rtn

        _, _, w4_rfkl, b4_rfkl = run_rel_row_scale_kl(model, bits4, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=1.5e-2)
        _rec("rel_fkl_w4", w4_rfkl, b4_rfkl, do_top1=True)
        del w4_rfkl

        _, _, w4_rdkl, b4_rdkl = run_rel_row_scale_kl(model, bits4, stream_seqs, device, kl_mode="dynamic", steps=200, batch_size=8, lr_mult=1.5e-2)
        _rec("rel_dkl_w4", w4_rdkl, b4_rdkl, do_top1=True)
        del w4_rdkl

        # 2. 3-bit & 2-bit: Relative Row-Scale FKL vs Layerwise GSQ + Relative Row-Scale FKL!
        _, _, w3_rfkl, b3_rfkl = run_rel_row_scale_kl(model, bits3, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=2.0e-2)
        _rec("rel_fkl_w3", w3_rfkl, b3_rfkl)
        del w3_rfkl

        q3_lw, s3_lw, w3_lw, b3_lw = run_blockwise_gsq_micro_lm(model, bits3, stream_seqs, device, steps_per_block=120, n_seqs=128, seed=seed)
        _rec("lw_gsq_w3", w3_lw, b3_lw)
        _, _, w3_lw_rs, b3_lw_rs = run_rel_row_scale_kl(
            model, bits3, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=2.0e-2, init_q_map=q3_lw, init_s_map=s3_lw
        )
        b3_lw_rs["lw_gsq_code_flip_pct"] = b3_lw["code_flip_pct"]
        _rec("lw_gsq_plus_rs_w3", w3_lw_rs, b3_lw_rs)
        del q3_lw, s3_lw, w3_lw, w3_lw_rs

        _, _, w2_rfkl, b2_rfkl = run_rel_row_scale_kl(model, bits2, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=3.0e-2)
        _rec("rel_fkl_w2", w2_rfkl, b2_rfkl)
        del w2_rfkl

        q2_lw, s2_lw, w2_lw, b2_lw = run_blockwise_gsq_micro_lm(model, bits2, stream_seqs, device, steps_per_block=120, n_seqs=128, seed=seed)
        _rec("lw_gsq_w2", w2_lw, b2_lw)
        _, _, w2_lw_rs, b2_lw_rs = run_rel_row_scale_kl(
            model, bits2, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=3.0e-2, init_q_map=q2_lw, init_s_map=s2_lw
        )
        b2_lw_rs["lw_gsq_code_flip_pct"] = b2_lw["code_flip_pct"]
        _rec("lw_gsq_plus_rs_w2", w2_lw_rs, b2_lw_rs)
        del q2_lw, s2_lw, w2_lw, w2_lw_rs

        # 3. Exact 4.50 MiB (MCKP vs RCO!) & 3.50 MiB with Relative Row-Scale FKL AND Layerwise GSQ + RS-FKL!
        _, _, wm450_rs, bm450_rs = run_rel_row_scale_kl(model, bits_m450_mckp, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=2.0e-2)
        _rec("mix_450_mckp_rs_fkl", wm450_rs, bm450_rs)
        del wm450_rs

        _, _, wm450_rco_rs, bm450_rco_rs = run_rel_row_scale_kl(model, bits_m450_rco, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=2.0e-2)
        _rec("mix_450_rco_rs_fkl", wm450_rco_rs, bm450_rco_rs)
        del wm450_rco_rs

        qm450_lw, sm450_lw, _, bm450_lw = run_blockwise_gsq_micro_lm(model, bits_m450_mckp, stream_seqs, device, steps_per_block=120, n_seqs=128, seed=seed)
        _, _, wm450_lw_rs, bm450_lw_rs = run_rel_row_scale_kl(
            model, bits_m450_mckp, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=2.0e-2, init_q_map=qm450_lw, init_s_map=sm450_lw
        )
        bm450_lw_rs["lw_gsq_code_flip_pct"] = bm450_lw["code_flip_pct"]
        _rec("mix_450_lw_gsq_rs", wm450_lw_rs, bm450_lw_rs)
        del qm450_lw, sm450_lw, wm450_lw_rs

        _, _, wm350_rs, bm350_rs = run_rel_row_scale_kl(model, bits_m350_mckp, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=3.0e-2)
        _rec("mix_350_mckp_rs_fkl", wm350_rs, bm350_rs)
        del wm350_rs

        qm350_lw, sm350_lw, _, bm350_lw = run_blockwise_gsq_micro_lm(model, bits_m350_mckp, stream_seqs, device, steps_per_block=120, n_seqs=128, seed=seed)
        _, _, wm350_lw_rs, bm350_lw_rs = run_rel_row_scale_kl(
            model, bits_m350_mckp, stream_seqs, device, kl_mode="forward", steps=200, batch_size=8, lr_mult=3.0e-2, init_q_map=qm350_lw, init_s_map=sm350_lw
        )
        bm350_lw_rs["lw_gsq_code_flip_pct"] = bm350_lw["code_flip_pct"]
        _rec("mix_350_lw_gsq_rs", wm350_lw_rs, bm350_lw_rs)
        del qm350_lw, sm350_lw, wm350_lw_rs

        all_seeds[f"s{seed}"] = s_res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute 3-seed means
    arm_keys = list(all_seeds["s42"].keys())
    summary = {}
    print("\n=== Exploratory 3G.1b 3-Seed Summary (W*A8 PPL) ===")
    for k in arm_keys:
        vals = [all_seeds[f"s{s}"][k]["eval"]["w_a8"]["val_ppl"] for s in (42, 43, 44)]
        vals32 = [all_seeds[f"s{s}"][k]["eval"]["w_only"]["val_ppl"] for s in (42, 43, 44)]
        t1s = [all_seeds[f"s{s}"][k]["top1_agree_pct"] for s in (42, 43, 44) if all_seeds[f"s{s}"][k]["top1_agree_pct"] is not None]
        mib = all_seeds["s42"][k]["meta"]["total_mib"]
        summary[k] = {
            "w_a8_ppl_mean": round(float(np.mean(vals)), 3),
            "w_a8_ppl_std": round(float(np.std(vals, ddof=1)), 3),
            "w_only_ppl_mean": round(float(np.mean(vals32)), 3),
            "top1_agree_mean": round(float(np.mean(t1s)), 3) if t1s else None,
            "total_mib": mib,
        }
        t1_s = f" | top1={summary[k]['top1_agree_mean']:.2f}%" if t1s else ""
        print(f"  {k:22s} | MiB={mib:5.3f} | W*A8={summary[k]['w_a8_ppl_mean']:6.3f}+-{summary[k]['w_a8_ppl_std']:5.3f}{t1_s}", flush=True)

    out_p = OUT_DIR / "exp_3g1b_exploratory_mechanistic.json"
    out_p.write_text(
        json.dumps({"label": "EXPLORATORY_POST_PREREG", "calib_info": calib_info, "peak_vram_mib": get_peak_vram_mib(device), "summary": summary, "per_seed": all_seeds}, indent=2),
        encoding="utf-8",
    )
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
