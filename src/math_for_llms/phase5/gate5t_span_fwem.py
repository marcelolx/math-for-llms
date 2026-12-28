"""Phase 5 — Gate 5T Track 5T.1 Part B: Regularized `10x` Diverse-Template `K=4` Span-Write
`Forget-Sparse FWEM` on Frozen `FineWeb-Edu` `28.65M` `champ_g6` (`2` Seeds `42, 43`).

Directly tests `H5T.1` (fixing Gate `5S.2`'s mid-training template overfitting discovery):
  1. Trains on `DiverseProseDataset5T("train")` (`112` init, `84` overwrite, `112` query templates,
     `1,600` train entities — `~8–10x` template diversity per relation!).
  2. Adds `adapter_dropout = 0.15` (active strictly in `train()` mode; `0.0` in `eval()`) +
     `weight_decay = 0.02` + periodic validation every `100` steps strictly on the **disjoint
     validation split** (`DiverseProseDataset5T("val")`, `100` unseen val entities, `12/8/12`
     unseen val templates, disjoint distractor prose), selecting `best_val_step` NEVER touching
     the held-out test benchmark!
  3. Also snapshots and transparently logs fixed `step=1000` for direct apples-to-apples comparison
     against Gate `5S.2` unregularized step-1000 (`32.62%` ID4 / `25.59%` OOD8)!
  4. Evaluates on the **EXACT** Gate `5P.1`/`5R.2`/`5S.2` held-out `OpenDomainProseDataset("eval")`
     benchmark (`400` unseen entities, `64` episodes/regime) across all 9 regimes (`ID4` INT8, Off,
     Deranged, Gate=0, NoXAttn, NoVerb, W4+I8; `OOD8` INT8, W4+I8), preserving ALL zero-shortcut
     invariants (`0.00e+00` LM diff, `396,288 B` INT8 + `5,120 B` Verbatim, `< 1e-5` WY & slot orth)!
"""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import RMSNorm, apply_rope
from math_for_llms.phase3.eval_suite import setup_cuda_guardrail, sync_device
from math_for_llms.phase3.models_3f import Phase3FLM, Phase3QuantLinear
from math_for_llms.phase3.train_3f import cosine_lr_mult
from math_for_llms.phase5.gate5m_model import dump_json_strict, load_compact_rescorer_5m
from math_for_llms.phase5.gate5p_prose_data import (
    MAX_ANS_LEN,
    OpenDomainProseDataset,
)
from math_for_llms.phase5.gate5p_prose_fwem import CausalAdapterBlock5P
from math_for_llms.phase5.gate5r_span_fwem import (
    MultiSlotSpanFWEM5R,
    SpanWriteFWEMConfig5R,
    _span_key_alignment_loss,
    evaluate_span_fwem_regime,
)
from math_for_llms.phase5.gate5t_configs import (
    GATE5R2_WT103_28M_REF,
    GATE5S2_FWEDU_28M_ST1000_REF,
)
from math_for_llms.phase5.gate5t_prose_data import (
    DiverseProseDataset5T,
    verify_three_way_disjointness,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5t"
TMP_CKPT_DIR = OUT_DIR / "tmp_5t1_ckpt"


class CausalAdapterBlock5T(CausalAdapterBlock5P):
    """Exact Gate 5P/5R `CausalAdapterBlock5P` with training-only residual dropout (`p = 0.15`)."""

    def __init__(self, dim: int, heads: int = 6, use_cross_attn: bool = False, dropout: float = 0.15) -> None:
        super().__init__(dim=dim, heads=heads, use_cross_attn=use_cross_attn)
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
        mem_gate: torch.Tensor | None = None,
        qctx: dict | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h, qctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h, qctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h, qctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos[:T], sin[:T])
        k = apply_rope(k, cos[:T], sin[:T])
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.o_proj(out, qctx)
        if self.training and self.dropout > 0.0:
            out = F.dropout(out, p=self.dropout, training=True)
        x = x + out

        if self.use_cross_attn and mem is not None:
            assert self.norm_x is not None and self.xq_proj is not None
            assert self.xk_proj is not None and self.xv_proj is not None
            assert self.xo_proj is not None and self.x_gate is not None
            Tm = mem.shape[1]
            hx = self.norm_x(x)
            qx = self.xq_proj(hx, qctx).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            kx = self.xk_proj(mem, qctx).view(B, Tm, self.heads, self.head_dim).transpose(1, 2)
            vx = self.xv_proj(mem, qctx).view(B, Tm, self.heads, self.head_dim).transpose(1, 2)
            xout = F.scaled_dot_product_attention(qx, kx, vx, attn_mask=mem_mask)
            xout = xout.transpose(1, 2).contiguous().view(B, T, D)
            xout = self.xo_proj(xout, qctx)
            if self.training and self.dropout > 0.0:
                xout = F.dropout(xout, p=self.dropout, training=True)
            if mem_gate is not None:
                xout = xout * mem_gate
            x = x + torch.tanh(self.x_gate) * xout

        h2 = self.norm2(x)
        ff = self.w_down(F.silu(self.w_gate(h2, qctx)) * self.w_up(h2, qctx), qctx)
        if self.training and self.dropout > 0.0:
            ff = F.dropout(ff, p=self.dropout, training=True)
        return x + ff


@dataclass
class SpanWriteFWEMConfig5T(SpanWriteFWEMConfig5R):
    adapter_dropout: float = 0.15


class MultiSlotSpanFWEM5T(MultiSlotSpanFWEM5R):
    """Exact Gate 5R/5S zero-shortcut `MultiSlotSpanFWEM5R` with training-only `adapter_dropout`."""

    def __init__(self, backbone: Phase3FLM, mem_cfg: SpanWriteFWEMConfig5T | None = None) -> None:
        cfg = mem_cfg if mem_cfg is not None else SpanWriteFWEMConfig5T()
        super().__init__(backbone=backbone, mem_cfg=cfg)
        self.adapter_dropout = float(cfg.adapter_dropout)
        D = int(self.backbone.cfg.dim)
        # Replace enc_blocks & dec_blocks with dropout-enabled blocks (EXACT same param names & shapes!)
        self.enc_blocks = nn.ModuleList([
            CausalAdapterBlock5T(D, heads=self.backbone.cfg.heads, use_cross_attn=False, dropout=self.adapter_dropout)
            for _ in range(cfg.enc_layers)
        ])
        self.dec_blocks = nn.ModuleList([
            CausalAdapterBlock5T(D, heads=self.backbone.cfg.heads, use_cross_attn=True, dropout=self.adapter_dropout)
            for _ in range(cfg.dec_layers)
        ])
        self.init_adapter_seeded(seed=42)

    def _encode_causal(self, tokens: torch.Tensor, qctx: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = tokens.shape
        dev = tokens.device
        x_emb = self._embed_tokens(tokens, qctx)
        cos, sin = self.backbone._get_rope(T, dev)

        with torch.no_grad():
            h = x_emb
            cmask = tokens < 0
            for l, blk in enumerate(self.backbone.blocks):
                key = str(l)
                if key in self.backbone.engram_modules:
                    h = self.backbone.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=cmask)
                h = blk(h, cos, sin, qctx)
            h_bb = self.backbone.final_norm(h)

        xin = self.x_in_proj(x_emb, qctx)
        if self.training and self.adapter_dropout > 0.0:
            xin = F.dropout(xin, p=self.adapter_dropout, training=True)
        z = h_bb.detach() + xin
        for blk in self.enc_blocks:
            z = blk(z, cos, sin, qctx=qctx)
        z_out = self.enc_norm(z)
        if self.training and self.adapter_dropout > 0.0:
            z_out = F.dropout(z_out, p=self.adapter_dropout, training=True)
        return x_emb, z_out

    def _compute_read_gate_logits(self, z_pref: torch.Tensor, B: int, Q: int) -> torch.Tensor:
        """Pure `h_t` read gate (`in_features == D`, ZERO `hit_m2`, ZERO token-ID comparisons!)."""
        h_last = z_pref[:, -1, :].view(B, Q, self.dim)
        g_hid = F.gelu(self.gate_fc1(h_last))
        if self.training and self.adapter_dropout > 0.0:
            g_hid = F.dropout(g_hid, p=self.adapter_dropout, training=True)
        return self.gate_fc2(g_hid).squeeze(-1)


def _extract_adapter_sd_cpu(brain: MultiSlotSpanFWEM5T, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().to("cpu", dtype=dtype).clone()
        for k, v in brain.state_dict().items()
        if not k.startswith("backbone.")
    }


def _load_adapter_sd(brain: MultiSlotSpanFWEM5T, sd: dict[str, torch.Tensor], device: torch.device) -> None:
    brain.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in sd.items()}, strict=False)


def train_and_eval_5t1_seed(
    seed: int,
    backbone: Phase3FLM,
    max_steps: int = 1500,
    fixed_ref_step: int = 1000,
    val_every: int = 100,
    batch_size: int = 8,
    lr: float = 1.0e-3,
    adapter_dropout: float = 0.15,
    weight_decay: float = 0.02,
    out_dir: Path = OUT_DIR,
    overwrite: bool = False,
) -> dict[str, Any]:
    run_name = f"5t1_fwedu_28m_4slot_diverse_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists() and not overwrite:
        print(f"[Skip existing 5T.1] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = next(backbone.parameters()).device
    disjoint_audit = verify_three_way_disjointness()
    assert disjoint_audit["all_zero_overlap"]

    train_ds = DiverseProseDataset5T("train")
    val_ds = DiverseProseDataset5T("val")
    eval_ds = OpenDomainProseDataset("eval")  # EXACT Gate 5P.1 / 5R.2 / 5S.2 held-out eval split!

    mem_cfg = SpanWriteFWEMConfig5T(k_slots=4, adapter_dropout=adapter_dropout)
    brain = MultiSlotSpanFWEM5T(backbone, mem_cfg).to(device)
    brain.init_adapter_seeded(seed=seed)

    # Assert ZERO architectural shortcuts & exact 0.00e+00 LM interference before training!
    assert brain.gate_fc1.in_features == brain.dim == 512
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")
    g_chk = torch.Generator(device="cpu").manual_seed(202668)
    x_lm = torch.randint(1, backbone.cfg.vocab_size, (2, 128), generator=g_chk).to(device)
    with torch.no_grad():
        lm_ref = backbone(x_lm).clone()
        lm_pre_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_pre_diff == 0.0

    trainable_params = [p for n, p in brain.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    rng = random.Random(seed * 1009 + 68 + 4 * 13)
    warmup = max(100, int(0.10 * max_steps))

    print(
        f"\n[5T.1 Run: {run_name}] 10x templates (112/84/112) | drop={adapter_dropout} wd={weight_decay} "
        f"| adapter={brain.adapter_param_count()/1e6:.2f}M | store={brain.store_bytes_accounting()['int8_mib']:.4f}MiB "
        f"+ verb={brain.store_bytes_accounting()['verbatim_kib']:.2f}KiB | max_st={max_steps} (val every {val_every})",
        flush=True,
    )

    t0 = time.perf_counter()
    val_history: list[dict[str, Any]] = []
    best_val_key: tuple[float, float] = (-1.0, -1.0)
    best_val_step: int = 0
    best_val_metrics: dict[str, Any] = {}
    best_val_sd: dict[str, torch.Tensor] | None = None
    step1000_sd: dict[str, torch.Tensor] | None = None

    for step in range(1, max_steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, max_steps, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        brain.train()
        nc = 4 if (step % 5 != 0) else 6
        batch = train_ds.sample_batch(batch_size, rng, n_chunks=nc, n_queries=8, derange_keys=False)
        chunks = torch.from_numpy(batch["chunks"]).to(device)
        v_mask = torch.from_numpy(batch["verb_start_mask"]).to(device)
        q_prefix = torch.from_numpy(batch["q_prefix"]).to(device)
        q_ans = torch.from_numpy(batch["q_ans"]).to(device)
        q_ans_mask = torch.from_numpy(batch["q_ans_mask"]).to(device)
        q_needs = torch.from_numpy(batch["q_needs_mem"]).to(device)
        q_type = torch.from_numpy(batch["q_type"]).to(device)
        q_ac = torch.from_numpy(batch["q_align_chunk"]).to(device)
        q_ap = torch.from_numpy(batch["q_align_pos"]).to(device)

        store, aux_chunks = brain.write_all_chunks(
            chunks, mem_enabled=True, qctx=None, store_precision="int8", return_aux=True
        )
        use_gt_gate = (step <= int(0.5 * max_steps)) or (step % 2 == 0)
        out = brain.forward_queries(
            q_prefix, q_ans, store=store, gate_action=(q_needs if use_gt_gate else None), use_hard_gate=False
        )

        lg = out["ans_logits"].reshape(-1, backbone.cfg.vocab_size)
        tgt = q_ans.reshape(-1)
        msk = q_ans_mask.reshape(-1)
        ce_per = F.cross_entropy(lg, tgt, reduction="none")
        l_ce = (ce_per * msk).sum() / msk.sum().clamp_min(1.0)
        l_gate = F.binary_cross_entropy_with_logits(out["gate_logits"], q_needs)

        l_align, l_wg_sparse, l_vbce, l_vkey = _span_key_alignment_loss(
            out["q_base"], out["q_slots"], aux_chunks, q_ac, q_ap, q_needs, q_type,
            q_vkey=out["q_vkey"], verb_start_mask=v_mask,
        )

        loss = l_ce + 0.5 * l_gate + 0.8 * l_align + 0.25 * l_wg_sparse + 0.5 * l_vbce + 0.4 * l_vkey
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if step == fixed_ref_step:
            step1000_sd = _extract_adapter_sd_cpu(brain, dtype=torch.float32)

        if step % val_every == 0 or step == max_steps:
            # STRICTLY evaluate on DISJOINT VAL SPLIT (`val_ds`, NEVER `eval_ds`!)
            ev_v = evaluate_span_fwem_regime(
                brain, val_ds, device, n_episodes=32, batch_size=8, n_chunks=4,
                eval_seed=77001, mem_enabled=True, store_precision="int8", quant_override="none",
            )
            dt = time.perf_counter() - t0
            vkey = (float(ev_v["gist_all_em_pct"]), float(ev_v["gist_all_f1_pct"]))
            is_best = vkey > best_val_key
            if is_best:
                best_val_key = vkey
                best_val_step = step
                best_val_metrics = ev_v
                best_val_sd = _extract_adapter_sd_cpu(brain, dtype=torch.float32)

            val_history.append({
                "step": step,
                "loss_ce": round(float(l_ce.item()), 4),
                "loss_align": round(float(l_align.item()), 4),
                "loss_gate": round(float(l_gate.item()), 4),
                "val_id4_gist_em": ev_v["gist_all_em_pct"],
                "val_id4_gist_f1": ev_v["gist_all_f1_pct"],
                "val_id4_std_em": ev_v["gist_std_em_pct"],
                "val_id4_ovw_em": ev_v["gist_ovw_em_pct"],
                "val_id4_stale": ev_v["gist_ovw_stale_pct"],
                "val_id4_verb_em": ev_v["verb_em_pct"],
                "val_id4_local_em": ev_v["local_em_pct"],
                "val_id4_gate_f1": ev_v["gate_f1_pct"],
                "is_new_best_val": is_best,
                "sec": round(dt, 1),
            })
            star = " *BEST_VAL*" if is_best else ""
            print(
                f"  step {step:4d}/{max_steps} | ce={l_ce.item():.3f} al={l_align.item():.3f} "
                f"| VAL ID4 Gist={ev_v['gist_all_em_pct']:5.1f}% (F1={ev_v['gist_all_f1_pct']:5.1f}%) "
                f"Std={ev_v['gist_std_em_pct']:5.1f}% Ovw={ev_v['gist_ovw_em_pct']:5.1f}% "
                f"Verb={ev_v['verb_em_pct']:5.1f}% Loc={ev_v['local_em_pct']:5.1f}% GF1={ev_v['gate_f1_pct']:5.1f}% "
                f"({dt:.0f}s){star}",
                flush=True,
            )

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    assert best_val_sd is not None and step1000_sd is not None

    # 1. Transparently evaluate fixed step=1000 on held-out eval split (direct comparison vs Gate 5S st 1000!)
    _load_adapter_sd(brain, step1000_sd, device)
    brain.eval()
    eval_st1000 = {
        "id4_on_i8": evaluate_span_fwem_regime(
            brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
            mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
        ),
        "id4_w4_i8": evaluate_span_fwem_regime(
            brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
            mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
        ),
        "ood8_on_i8": evaluate_span_fwem_regime(
            brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
            mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
        ),
        "ood8_w4_i8": evaluate_span_fwem_regime(
            brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
            mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
        ),
    }

    # 2. Restore val-selected `best_val_step` checkpoint for primary full 9-regime held-out evaluation!
    _load_adapter_sd(brain, best_val_sd, device)
    brain.eval()

    with torch.no_grad():
        lm_post_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_post_diff == 0.0, f"Frozen backbone mutated! diff={lm_post_diff}"

    # Verify WY parity & slot key orthonormality (< 1e-5) on CPU!
    with torch.no_grad():
        b_cpu = brain.to("cpu").eval()
        chk_b = eval_ds.sample_batch(2, random.Random(202677), n_chunks=1, n_queries=4)
        c_tok = torch.from_numpy(chk_b["chunks"][:, 0, :])
        st0 = b_cpu.init_blank_store(2, torch.device("cpu"))
        xe, zc = b_cpu._encode_causal(c_tok)
        _, ks = b_cpu._extract_slot_keys(zc[:, :-1, :])
        vs = b_cpu._extract_span_values(xe)
        cg_p = torch.sigmoid(b_cpu.w_write_gate(zc[:, :-1, :]))
        be_p = torch.sigmoid(b_cpu.w_forget(zc[:, :-1, :])) * cg_p
        gram_k = torch.matmul(ks, ks.transpose(-1, -2))
        eye_k = torch.eye(4).view(1, 1, 4, 4)
        slot_orth_err = float((gram_k - eye_k).abs().max().item())
        L_p = c_tok.shape[1] - 1
        kf = ks.reshape(2, L_p * 4, b_cpu.store_dim)
        vf = vs.reshape(2, L_p * 4, b_cpu.store_dim)
        cgf = cg_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1)
        bef = be_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1)
        w2_wy = b_cpu._wy_delta_update(st0.w1, st0.w2_t, kf, vf, cgf, bef)
        w2_seq = b_cpu._sequential_delta_update_ref(st0.w1, st0.w2_t, kf, vf, cgf, bef)
        wy_parity_max_diff = float((w2_wy - w2_seq).abs().max().item())
        assert wy_parity_max_diff < 1e-5 and slot_orth_err < 1e-5
        brain.to(device).eval()

    print(
        f"  [Full 64-ep Held-Out Eval: {run_name} @ best_val_step={best_val_step} "
        f"(val Gist={best_val_metrics['gist_all_em_pct']:.1f}%) | WY={wy_parity_max_diff:.2e} | orth={slot_orth_err:.2e}]",
        flush=True,
    )
    evals: dict[str, Any] = {}
    evals["id4_on_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["id4_off"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=False, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["id4_deranged_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=True, store_precision="int8", quant_override="none",
    )
    evals["id4_gate0"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", force_gate=0.0,
    )
    evals["id4_no_xattn"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", disable_cross_attn=True,
    )
    evals["id4_no_verb_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none", disable_verbatim=True,
    )
    evals["id4_w4_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=4, eval_seed=91001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
    )
    evals["ood8_on_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="none",
    )
    evals["ood8_w4_i8"] = evaluate_span_fwem_regime(
        brain, eval_ds, device, n_episodes=64, batch_size=8, n_chunks=8, eval_seed=92001,
        mem_enabled=True, derange_keys=False, store_precision="int8", quant_override="w4a8_all",
    )

    audit_ckpt = None
    if seed == 42:
        TMP_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        audit_p = TMP_CKPT_DIR / "5t1_adapter_fwedu_28m_4slot_bestval_s42_fp16.pt"
        adapter_sd_fp16 = {k: v.to(dtype=torch.float16) for k, v in best_val_sd.items()}
        torch.save(
            {"mem_cfg": asdict(mem_cfg), "best_val_step": best_val_step, "adapter_state_dict": adapter_sd_fp16},
            str(audit_p),
        )
        audit_ckpt = str(audit_p)

    res = {
        "run_name": run_name,
        "seed": seed,
        "device": str(device),
        "mem_cfg": asdict(mem_cfg),
        "weight_decay": weight_decay,
        "max_steps": max_steps,
        "best_val_step": best_val_step,
        "best_val_metrics": best_val_metrics,
        "train_sec": train_sec,
        "adapter_params": brain.adapter_param_count(),
        "adapter_params_m": round(brain.adapter_param_count() / 1e6, 4),
        "adapter_deployed_bytes": brain.adapter_deployed_bytes(),
        "store_bytes": brain.store_bytes_accounting(),
        "zero_shortcut_invariants": {
            "gate_fc1_in_features": int(brain.gate_fc1.in_features),
            "pure_h_t_read_gate": bool(brain.gate_fc1.in_features == brain.dim),
            "has_hit_m2": False,
            "has_m_tok_res": False,
            "has_v_res": False,
            "has_rel_q_code_tokens": False,
            "lm_mem_off_max_diff": lm_post_diff,
            "wy_vs_sequential_max_diff": wy_parity_max_diff,
            "slot_key_orthonormality_max_err": slot_orth_err,
        },
        "dataset_disjointness_audit": disjoint_audit,
        "eval_split_audit_5p": eval_ds.split_audit_info(),
        "evals_best_val": evals,
        "evals_fixed_step1000": eval_st1000,
        "val_history": val_history,
        "audit_adapter_ckpt": audit_ckpt,
    }
    dump_json_strict(out_file, res)

    e_id = evals["id4_on_i8"]
    e_o8 = evals["ood8_on_i8"]
    e_w4 = evals["ood8_w4_i8"]
    print(
        f"  [DONE {run_name} @ best_val_st={best_val_step}] "
        f"ID4(I8): Gist={e_id['gist_all_em_pct']:.2f}%/F1={e_id['gist_all_f1_pct']:.2f}% "
        f"(Std={e_id['gist_std_em_pct']:.2f}%, Ovw={e_id['gist_ovw_em_pct']:.2f}%, Stale={e_id['gist_ovw_stale_pct']:.2f}%) "
        f"| Off={evals['id4_off']['gist_all_em_pct']:.2f}%, Der={evals['id4_deranged_i8']['gist_all_em_pct']:.2f}%, "
        f"NoXAttn={evals['id4_no_xattn']['gist_all_em_pct']:.2f}% | Verb={e_id['verb_em_pct']:.2f}% "
        f"| OOD8(I8/W4+I8): Gist={e_o8['gist_all_em_pct']:.2f}%/{e_w4['gist_all_em_pct']:.2f}%, Verb={e_o8['verb_em_pct']:.2f}% "
        f"| [st1000 ref: ID4={eval_st1000['id4_on_i8']['gist_all_em_pct']:.2f}%, OOD8={eval_st1000['ood8_on_i8']['gist_all_em_pct']:.2f}%]",
        flush=True,
    )
    del brain, opt, best_val_sd, step1000_sd
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def run_track_5t1_fwem(
    seeds: tuple[int, ...] = (42, 43),
    max_steps: int = 1500,
    overwrite: bool = False,
) -> dict[str, Any]:
    print("=== Phase 5 — Gate 5T Track 5T.1 Part B: 10x Diverse-Template K=4 Span-Write FWEM (2 Seeds) ===", flush=True)
    device = setup_cuda_guardrail(0.78)
    ckpt_path = TMP_CKPT_DIR / "5t_fwedu_champ_g6_s42_fp16.pt"
    assert ckpt_path.exists(), f"Missing frozen FineWeb-Edu 28.6M backbone: {ckpt_path}"

    backbone, bb_meta = load_compact_rescorer_5m(ckpt_path, device=device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    rs: list[dict[str, Any]] = []
    for seed in seeds:
        r = train_and_eval_5t1_seed(
            seed=seed,
            backbone=backbone,
            max_steps=max_steps,
            fixed_ref_step=1000,
            val_every=100,
            batch_size=8,
            lr=1.0e-3,
            adapter_dropout=0.15,
            weight_decay=0.02,
            out_dir=OUT_DIR,
            overwrite=overwrite,
        )
        rs.append(r)

    regimes = (
        "id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0",
        "id4_no_xattn", "id4_no_verb_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8",
    )
    metric_keys = (
        "gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct",
        "gist_ovw_f1_pct", "gist_ovw_stale_pct", "verb_em_pct", "verb_f1_pct",
        "local_em_pct", "gate_f1_pct",
    )

    agg_best: dict[str, Any] = {}
    for rk in regimes:
        agg_best[rk] = {
            mk: round(float(np.mean([r["evals_best_val"][rk][mk] for r in rs])), 2)
            for mk in metric_keys
        }

    agg_st1000: dict[str, Any] = {}
    for rk in ("id4_on_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8"):
        agg_st1000[rk] = {
            mk: round(float(np.mean([r["evals_fixed_step1000"][rk][mk] for r in rs])), 2)
            for mk in metric_keys
        }

    id4_gist = agg_best["id4_on_i8"]["gist_all_em_pct"]
    ood8_gist = agg_best["ood8_on_i8"]["gist_all_em_pct"]
    id4_verb = agg_best["id4_on_i8"]["verb_em_pct"]
    ood8_verb = agg_best["ood8_on_i8"]["verb_em_pct"]
    max_wy = max(r["zero_shortcut_invariants"]["wy_vs_sequential_max_diff"] for r in rs)
    max_orth = max(r["zero_shortcut_invariants"]["slot_key_orthonormality_max_err"] for r in rs)
    max_lm = max(r["zero_shortcut_invariants"]["lm_mem_off_max_diff"] for r in rs)

    h5t1_pass = bool(
        id4_gist >= 46.5
        and ood8_gist >= 35.5
        and id4_verb >= 94.0
        and ood8_verb >= 88.0
        and max_lm == 0.0
        and max_wy < 1e-5
        and max_orth < 1e-5
    )

    summary = {
        "track": "5T.1",
        "hypothesis": "H5T.1",
        "backbone": "5t_fwedu_champ_g6 (28.65M active, FineWeb-Edu 40.96M tok, frozen)",
        "backbone_meta": bb_meta,
        "k_slots": 4,
        "adapter_dropout": 0.15,
        "weight_decay": 0.02,
        "seeds": list(seeds),
        "best_val_steps": {f"s{r['seed']}": r["best_val_step"] for r in rs},
        "adapter_params": rs[0]["adapter_params"],
        "adapter_deployed_bytes": rs[0]["adapter_deployed_bytes"],
        "store_bytes": rs[0]["store_bytes"],
        "max_wy_parity_diff": max_wy,
        "max_slot_orth_err": max_orth,
        "max_lm_mem_off_diff": max_lm,
        "dataset_disjointness_audit": rs[0]["dataset_disjointness_audit"],
        "regimes_2seed_mean_best_val": agg_best,
        "regimes_2seed_mean_fixed_step1000": agg_st1000,
        "per_seed_files": [str(OUT_DIR / f"5t1_fwedu_28m_4slot_diverse_s{s}.json") for s in seeds],
        "comparison": {
            "vs_gate5r2_wt103_28m": {
                "ref": GATE5R2_WT103_28M_REF,
                "id4_gist_all_em_delta_pp": round(id4_gist - GATE5R2_WT103_28M_REF["id4_gist_all_em"], 2),
                "ood8_gist_all_em_delta_pp": round(ood8_gist - GATE5R2_WT103_28M_REF["ood8_gist_all_em"], 2),
                "id4_verb_em_delta_pp": round(id4_verb - GATE5R2_WT103_28M_REF["id4_verb_em"], 2),
                "ood8_verb_em_delta_pp": round(ood8_verb - GATE5R2_WT103_28M_REF["ood8_verb_em"], 2),
            },
            "vs_gate5s2_fwedu_st1000": {
                "ref": GATE5S2_FWEDU_28M_ST1000_REF,
                "id4_gist_all_em_delta_pp": round(id4_gist - GATE5S2_FWEDU_28M_ST1000_REF["id4_gist_all_em"], 2),
                "ood8_gist_all_em_delta_pp": round(ood8_gist - GATE5S2_FWEDU_28M_ST1000_REF["ood8_gist_all_em"], 2),
                "id4_verb_em_delta_pp": round(id4_verb - GATE5S2_FWEDU_28M_ST1000_REF["id4_verb_em"], 2),
                "ood8_verb_em_delta_pp": round(ood8_verb - GATE5S2_FWEDU_28M_ST1000_REF["ood8_verb_em"], 2),
            },
            "h5t1_pass": h5t1_pass,
            "h5t1_stretch_pass": bool(h5t1_pass and id4_gist >= 55.0 and ood8_gist >= 42.0),
        },
    }
    dump_json_strict(OUT_DIR / "summary_5t1_fwedu_diverse_fwem.json", summary)
    print(
        f"\n=== Track 5T.1 COMPLETE | Best-Val 2-Seed Mean: "
        f"ID4 Gist={id4_gist:.2f}% ({summary['comparison']['vs_gate5r2_wt103_28m']['id4_gist_all_em_delta_pp']:+.2f}pp vs WT103, "
        f"{summary['comparison']['vs_gate5s2_fwedu_st1000']['id4_gist_all_em_delta_pp']:+.2f}pp vs 5S st1000), "
        f"Verb={id4_verb:.2f}% | "
        f"OOD8 Gist={ood8_gist:.2f}% ({summary['comparison']['vs_gate5r2_wt103_28m']['ood8_gist_all_em_delta_pp']:+.2f}pp vs WT103), "
        f"Verb={ood8_verb:.2f}% | H5T.1 PASS={h5t1_pass} (STRETCH={summary['comparison']['h5t1_stretch_pass']}) ===",
        flush=True,
    )
    del backbone
    if device.type == "mps":
        torch.mps.empty_cache()
    return summary


if __name__ == "__main__":
    run_track_5t1_fwem(seeds=(42, 43), max_steps=1500, overwrite=False)
