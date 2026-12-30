"""Phase 5.5 — Gate 5V Track 5V.2 Step 2.3 (Tier 3 Final Polish — Gate 5T.1 Verbatim Dropout Fix):

Exact two-line surgical fix on Gate `5T.1`'s `10×`-template-diverse `K=4` Span-Write
`Forget-Sparse FWEM` (`0.3779 MiB` INT8 + `5.000 KiB` Verbatim, ZERO shortcuts) on frozen
`FineWeb-Edu` `28.65M` `champ_g6` (`2` seeds `42, 43`):
  1. Compute `w_verb_key` (and `w_verb_write`) from **dropout-free `enc_norm(z)`** (`z_clean`),
     applying `adapter_dropout = 0.15` strictly to the Gist FWEM path (`z_gist`), NEVER
     corrupting the 64-dim cosine Verbatim key head!
  2. Select `best_val_step` strictly on the disjoint validation split (`DiverseProseDataset5T("val")`)
     using exact composite score `0.7 * val_id4_gist_em + 0.3 * val_id4_verb_em`!

Preserves 100% of Gate 5P/5R/5S/5T zero-shortcut invariants:
  - `0` special tokens (WikiText-103 BPE `vocab = 8192`)
  - `0` `hit_m2` (pure `h_t` read gate `gate_fc1.in_features == 512`)
  - `0` `m_tok_res`, `0` `v_res`, `0` `REL_CODE`/`Q_CODE`
  - `0.00e+00` `Mem-Off` LM interference on frozen `5v_champ_g6_swa`
  - `396,288 B` (`0.3779 MiB`) INT8 FWEM + `5,120 B` (`5.000 KiB`) Verbatim
  - `< 1e-5` WY parity & `< 1e-5` slot key orthonormality
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from math_for_llms.phase3.eval_suite import sync_device
from math_for_llms.phase3.train_3f import cosine_lr_mult
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5p_prose_data import (
    MAX_ANS_LEN,
    VERB_SPAN_LEN,
    OpenDomainProseDataset,
)
from math_for_llms.phase5.gate5p_prose_fwem import (
    LearnedKeyVerbatimStore5P,
    OpenDomainStoreState,
)
from math_for_llms.phase5.gate5r_span_fwem import (
    _span_key_alignment_loss,
    evaluate_span_fwem_regime,
)
from math_for_llms.phase5.gate5t_prose_data import (
    DiverseProseDataset5T,
    verify_three_way_disjointness,
)
from math_for_llms.phase5.gate5t_span_fwem import (
    MultiSlotSpanFWEM5T,
    SpanWriteFWEMConfig5T,
    _extract_adapter_sd_cpu,
    _load_adapter_sd,
)
from math_for_llms.phase5.models_5a import _rms_norm_no_param, quantize_store_tensor


class MultiSlotSpanFWEM5V(MultiSlotSpanFWEM5T):
    """Exact `MultiSlotSpanFWEM5T` with Fix #1: Verbatim cosine key head `w_verb_key` &
    `w_verb_write` read dropout-free `enc_norm(z)` (`z_clean`), while `adapter_dropout = 0.15`
    applies ONLY to the Gist FWEM path (`z_gist`). In `eval()` mode, `z_clean == z_gist` identically!
    """

    def _encode_causal_split(self, tokens: torch.Tensor, qctx: dict | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        z_clean = self.enc_norm(z)
        z_gist = F.dropout(z_clean, p=self.adapter_dropout, training=True) if (self.training and self.adapter_dropout > 0.0) else z_clean
        return x_emb, z_gist, z_clean

    def _encode_causal(self, tokens: torch.Tensor, qctx: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x_emb, z_gist, _ = self._encode_causal_split(tokens, qctx)
        return x_emb, z_gist

    def write_chunk(
        self,
        chunk_tokens: torch.Tensor,
        store: OpenDomainStoreState,
        qctx: dict | None = None,
        store_precision: str = "fp32",
        return_aux: bool = False,
    ) -> tuple[OpenDomainStoreState, dict[str, torch.Tensor] | None]:
        """Exact `MultiSlotSpanFWEM5R.write_chunk` except `w_verb_write` & `w_verb_key` use dropout-free `z_clean`!"""
        B, Lc = chunk_tokens.shape
        L = Lc - 1
        K = self.k_slots
        x_emb, z_c, z_clean = self._encode_causal_split(chunk_tokens, qctx=qctx)

        k_base, k_slots = self._extract_slot_keys(z_c[:, :-1, :], qctx)
        v_slots = self._extract_span_values(x_emb, qctx)
        wg_logits = self.w_write_gate(z_c[:, :-1, :])
        cg = torch.sigmoid(wg_logits)
        beta = (torch.sigmoid(self.w_forget(z_c[:, :-1, :])) * cg) if self.mem_cfg.use_forget else torch.zeros_like(cg)

        k_flat = k_slots.reshape(B, L * K, self.store_dim)
        v_flat = v_slots.reshape(B, L * K, self.store_dim)
        cg_flat = cg.unsqueeze(2).expand(B, L, K, 1).reshape(B, L * K, 1)
        beta_flat = beta.unsqueeze(2).expand(B, L, K, 1).reshape(B, L * K, 1)

        w1_cur = store.w1
        w2_next = self._wy_delta_update(w1_cur, store.w2_t, k_flat, v_flat, cg_flat, beta_flat)
        w1_q = quantize_store_tensor(w1_cur, store_precision)
        w2_q = quantize_store_tensor(w2_next, store_precision)

        vk, vv, vval, vptr = store.verb_keys_q, store.verb_vals, store.verb_valid, store.verb_ptr
        verb_logits = None
        verb_keys_raw = None
        if self.mem_cfg.use_verbatim_store and self.w_verb_write is not None and self.w_verb_key is not None:
            # FIX #1: Use dropout-free `z_clean` for Verbatim write detector & 64-dim cosine key!
            z_v = z_clean[:, : Lc - VERB_SPAN_LEN, :]
            verb_logits = self.w_verb_write(z_v).squeeze(-1)
            verb_keys_raw = F.normalize(self.w_verb_key(z_v, qctx), p=2, dim=-1)
            assert vk is not None and vv is not None and vval is not None and vptr is not None
            vk, vv, vval, vptr = LearnedKeyVerbatimStore5P.write_chunk(
                chunk_tokens,
                torch.sigmoid(verb_logits),
                verb_keys_raw,
                vk,
                vv,
                vval,
                vptr,
                prob_thresh=0.5,
                overwrite_cos=self.mem_cfg.verbatim_overwrite_cos,
            )

        new_state = OpenDomainStoreState(
            w1=w1_q,
            w2_t=w2_q,
            forget_mean=float(beta.detach().mean().item()),
            write_gate_mean=float(cg.detach().mean().item()),
            active_neuron_frac=float(self.mem_cfg.topk_neurons) / float(self.mem_cfg.store_neurons),
            verb_keys_q=vk,
            verb_vals=vv,
            verb_valid=vval,
            verb_ptr=vptr,
        )
        aux = None
        if return_aux:
            aux = {
                "chunk_keys_base": k_base,
                "chunk_keys_slots": k_slots,
                "write_gates": cg.squeeze(-1),
                "write_gate_logits": wg_logits.squeeze(-1),
                "verb_logits": verb_logits,
                "verb_keys": verb_keys_raw,
            }
        return new_state, aux

    def forward_queries(
        self,
        q_prefix: torch.Tensor,
        q_ans: torch.Tensor,
        store: OpenDomainStoreState | None,
        gate_action: torch.Tensor | None = None,
        qctx: dict | None = None,
        use_hard_gate: bool = False,
        disable_cross_attn: bool = False,
        disable_verbatim: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Exact `MultiSlotSpanFWEM5R.forward_queries` except `w_verb_key` reads dropout-free `z_clean_pref`!"""
        B, Q, Lp = q_prefix.shape
        La = q_ans.shape[-1]
        full_tok = torch.cat([q_prefix, q_ans[:, :, :-1]], dim=-1).reshape(B * Q, Lp + La - 1)
        _, z_full, z_clean_full = self._encode_causal_split(full_tok, qctx=qctx)
        z_pref = z_full[:, :Lp, :]
        z_clean_pref = z_clean_full[:, :Lp, :]

        gate_logits = self._compute_read_gate_logits(z_pref, B, Q)
        if gate_action is not None:
            g_mult = gate_action.to(z_full.dtype)
        elif use_hard_gate:
            g_mult = (gate_logits > 0.0).to(z_full.dtype)
        else:
            g_mult = torch.sigmoid(gate_logits).to(z_full.dtype)

        q_base, q_slots = self._extract_slot_keys(z_pref[:, -1, :], qctx)
        q_base = q_base.view(B, Q, self.store_dim)
        q_slots = q_slots.view(B, Q, self.k_slots, self.store_dim)

        m_span = self._read_fwem_slots(q_slots, store, qctx, disable_fwem_read=False)
        # FIX #1: Pass dropout-free `z_clean_pref` to `_build_verbatim_mem_tokens`!
        v_mem, q_vkey, verb_hit = self._build_verbatim_mem_tokens(
            z_clean_pref, store, g_mult, qctx, B, Q, disable_verbatim=disable_verbatim
        )

        g_flat = g_mult.reshape(B * Q, 1, 1)
        h_dec = self._run_epi_decoder(z_full, Lp, m_span, v_mem, g_flat, qctx=qctx, disable_cross_attn=disable_cross_attn)
        ans_h = h_dec[:, Lp - 1 : Lp - 1 + La, :]
        ans_logits = self._lm_logits(ans_h, qctx).view(B, Q, La, self.backbone.cfg.vocab_size)
        return {
            "ans_logits": ans_logits,
            "gate_logits": gate_logits,
            "q_base": q_base,
            "q_slots": q_slots,
            "q_vkey": q_vkey if q_vkey is not None else torch.zeros((B, Q, 1), device=q_prefix.device),
            "verb_hit": verb_hit if verb_hit is not None else torch.zeros((B, Q), dtype=torch.bool, device=q_prefix.device),
        }


def train_and_eval_5v_tier3_seed(
    seed: int,
    backbone: Any,
    out_dir: Path,
    tmp_ckpt_dir: Path,
    max_steps: int = 1500,
    val_every: int = 100,
    batch_size: int = 8,
    lr: float = 1.0e-3,
    adapter_dropout: float = 0.15,
    weight_decay: float = 0.02,
    overwrite: bool = False,
) -> dict[str, Any]:
    run_name = f"5v_tier3_fwem_4slot_verbfix_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    audit_ckpt_p = tmp_ckpt_dir / "5v_tier3_adapter_bestval_s42_fp16.pt"
    if out_file.exists() and (seed != 42 or audit_ckpt_p.exists()) and not overwrite:
        print(f"[Skip existing Tier 3 FWEM] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = next(backbone.parameters()).device
    disjoint_audit = verify_three_way_disjointness()
    assert disjoint_audit["all_zero_overlap"]

    train_ds = DiverseProseDataset5T("train")
    val_ds = DiverseProseDataset5T("val")
    eval_ds = OpenDomainProseDataset("eval")  # EXACT Gate 5P/5R/5S/5T untouched held-out test split!

    mem_cfg = SpanWriteFWEMConfig5T(k_slots=4, adapter_dropout=adapter_dropout)
    brain = MultiSlotSpanFWEM5V(backbone, mem_cfg).to(device)
    brain.init_adapter_seeded(seed=seed)

    # Assert ZERO architectural shortcuts & exact 0.00e+00 LM interference
    assert brain.gate_fc1.in_features == brain.dim == 512
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")
    g_chk = torch.Generator(device="cpu").manual_seed(202693)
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
        f"\n[Tier 3 FWEM: {run_name}] Fix1=dropout-free w_verb_key + Fix2=composite 0.7*Gist+0.3*Verb val early-stop "
        f"| adapter={brain.adapter_param_count()/1e6:.2f}M | store={brain.store_bytes_accounting()['int8_mib']:.4f}MiB "
        f"+ verb={brain.store_bytes_accounting()['verbatim_kib']:.2f}KiB | steps={max_steps}",
        flush=True,
    )

    t0 = time.perf_counter()
    val_history: list[dict[str, Any]] = []
    best_val_score: float = -1.0
    best_val_step: int = 0
    best_val_metrics: dict[str, Any] = {}
    best_val_sd: dict[str, torch.Tensor] | None = None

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

        if step % val_every == 0 or step == max_steps:
            # STRICTLY disjoint VAL split (`val_ds`, NEVER `eval_ds`!)
            ev_v = evaluate_span_fwem_regime(
                brain, val_ds, device, n_episodes=32, batch_size=8, n_chunks=4,
                eval_seed=77001, mem_enabled=True, store_precision="int8", quant_override="none",
            )
            dt = time.perf_counter() - t0
            # FIX #2: Composite validation score `0.7 * val_id4_gist_em + 0.3 * val_id4_verb_em`!
            comp_score = round(0.7 * float(ev_v["gist_all_em_pct"]) + 0.3 * float(ev_v["verb_em_pct"]), 4)
            is_best = comp_score > best_val_score
            if is_best:
                best_val_score = comp_score
                best_val_step = step
                best_val_metrics = ev_v
                best_val_sd = _extract_adapter_sd_cpu(brain, dtype=torch.float32)

            val_history.append({
                "step": step,
                "loss_ce": round(float(l_ce.item()), 4),
                "loss_align": round(float(l_align.item()), 4),
                "loss_vkey": round(float(l_vkey.item()), 4),
                "val_id4_gist_em": ev_v["gist_all_em_pct"],
                "val_id4_gist_f1": ev_v["gist_all_f1_pct"],
                "val_id4_verb_em": ev_v["verb_em_pct"],
                "val_composite_07g_03v": comp_score,
                "val_id4_local_em": ev_v["local_em_pct"],
                "val_id4_gate_f1": ev_v["gate_f1_pct"],
                "is_new_best_val": is_best,
                "sec": round(dt, 1),
            })
            star = " *BEST_VAL*" if is_best else ""
            print(
                f"  step {step:4d}/{max_steps} | ce={l_ce.item():.3f} vk={l_vkey.item():.3f} "
                f"| VAL ID4 Gist={ev_v['gist_all_em_pct']:5.1f}% Verb={ev_v['verb_em_pct']:5.1f}% "
                f"Comp={comp_score:5.2f} Loc={ev_v['local_em_pct']:5.1f}% GF1={ev_v['gate_f1_pct']:5.1f}% ({dt:.0f}s){star}",
                flush=True,
            )

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    assert best_val_sd is not None

    # Restore best composite-val checkpoint & run full 9-regime held-out evaluation!
    _load_adapter_sd(brain, best_val_sd, device)
    brain.eval()

    with torch.no_grad():
        lm_post_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_post_diff == 0.0

    # Verify WY parity & slot key orthonormality (< 1e-5) on CPU
    with torch.no_grad():
        b_cpu = brain.to("cpu").eval()
        chk_b = eval_ds.sample_batch(2, random.Random(202694), n_chunks=1, n_queries=4)
        c_tok = torch.from_numpy(chk_b["chunks"][:, 0, :])
        st0 = b_cpu.init_blank_store(2, torch.device("cpu"))
        xe, zc = b_cpu._encode_causal(c_tok)
        _, ks = b_cpu._extract_slot_keys(zc[:, :-1, :])
        vs = b_cpu._extract_span_values(xe)
        cg_p = torch.sigmoid(b_cpu.w_write_gate(zc[:, :-1, :]))
        be_p = torch.sigmoid(b_cpu.w_forget(zc[:, :-1, :])) * cg_p
        slot_orth_err = float((torch.matmul(ks, ks.transpose(-1, -2)) - torch.eye(4).view(1, 1, 4, 4)).abs().max().item())
        L_p = c_tok.shape[1] - 1
        w2_wy = b_cpu._wy_delta_update(
            st0.w1, st0.w2_t, ks.reshape(2, L_p * 4, b_cpu.store_dim), vs.reshape(2, L_p * 4, b_cpu.store_dim),
            cg_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
            be_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
        )
        w2_seq = b_cpu._sequential_delta_update_ref(
            st0.w1, st0.w2_t, ks.reshape(2, L_p * 4, b_cpu.store_dim), vs.reshape(2, L_p * 4, b_cpu.store_dim),
            cg_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
            be_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
        )
        wy_parity_max_diff = float((w2_wy - w2_seq).abs().max().item())
        assert wy_parity_max_diff < 1e-5 and slot_orth_err < 1e-5
        brain.to(device).eval()

    evals: dict[str, Any] = {
        "id4_on_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none"),
        "id4_off": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=False, store_precision="int8", quant_override="none"),
        "id4_deranged_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, derange_keys=True, store_precision="int8", quant_override="none"),
        "id4_gate0": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none", force_gate=0.0),
        "id4_no_xattn": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none", disable_cross_attn=True),
        "id4_no_verb_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none", disable_verbatim=True),
        "id4_w4_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="w4a8_all"),
        "ood8_on_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 8, 92001, mem_enabled=True, store_precision="int8", quant_override="none"),
        "ood8_w4_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 8, 92001, mem_enabled=True, store_precision="int8", quant_override="w4a8_all"),
    }

    audit_ckpt = None
    if seed == 42:
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mem_cfg": asdict(mem_cfg),
                "best_val_step": best_val_step,
                "best_val_composite": best_val_score,
                "adapter_state_dict": {k: v.to(dtype=torch.float16) for k, v in best_val_sd.items()},
            },
            str(audit_ckpt_p),
        )
        audit_ckpt = str(audit_ckpt_p)

    res = {
        "run_name": run_name,
        "seed": seed,
        "device": str(device),
        "fixes_applied": [
            "w_verb_key_and_w_verb_write_dropout_free_z_clean",
            "val_early_stop_composite_0.7_gist_0.3_verb",
        ],
        "mem_cfg": asdict(mem_cfg),
        "weight_decay": weight_decay,
        "max_steps": max_steps,
        "best_val_step": best_val_step,
        "best_val_composite": best_val_score,
        "best_val_metrics": best_val_metrics,
        "train_sec": train_sec,
        "adapter_params": brain.adapter_param_count(),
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
        "evals_best_val": evals,
        "val_history": val_history,
        "audit_adapter_ckpt": audit_ckpt,
    }
    dump_json_strict(out_file, res)

    e_id = evals["id4_on_i8"]
    e_o8 = evals["ood8_on_i8"]
    print(
        f"  [DONE {run_name} @ st={best_val_step}] ID4: Gist={e_id['gist_all_em_pct']:.2f}% Verb={e_id['verb_em_pct']:.2f}% "
        f"NoXAttn={evals['id4_no_xattn']['gist_all_em_pct']:.2f}% Gate0Verb={evals['id4_gate0']['verb_em_pct']:.2f}% "
        f"| OOD8: Gist={e_o8['gist_all_em_pct']:.2f}% Verb={e_o8['verb_em_pct']:.2f}%",
        flush=True,
    )
    del brain, opt, best_val_sd
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def run_tier3_fwem_suite(
    backbone: Any,
    out_dir: Path,
    tmp_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 43),
    max_steps: int = 1500,
    overwrite: bool = False,
) -> dict[str, Any]:
    rs = [
        train_and_eval_5v_tier3_seed(
            seed=s, backbone=backbone, out_dir=out_dir, tmp_ckpt_dir=tmp_ckpt_dir,
            max_steps=max_steps, overwrite=overwrite,
        )
        for s in seeds
    ]
    regimes = (
        "id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0",
        "id4_no_xattn", "id4_no_verb_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8",
    )
    metric_keys = (
        "gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct",
        "gist_ovw_stale_pct", "verb_em_pct", "verb_f1_pct", "local_em_pct", "gate_f1_pct",
    )
    agg: dict[str, Any] = {}
    for rk in regimes:
        agg[rk] = {
            mk: round(float(np.mean([r["evals_best_val"][rk][mk] for r in rs])), 2)
            for mk in metric_keys
        }

    id4_g = agg["id4_on_i8"]["gist_all_em_pct"]
    ood8_g = agg["ood8_on_i8"]["gist_all_em_pct"]
    id4_v = agg["id4_on_i8"]["verb_em_pct"]
    ood8_v = agg["ood8_on_i8"]["verb_em_pct"]
    max_wy = max(r["zero_shortcut_invariants"]["wy_vs_sequential_max_diff"] for r in rs)
    max_orth = max(r["zero_shortcut_invariants"]["slot_key_orthonormality_max_err"] for r in rs)
    max_lm = max(r["zero_shortcut_invariants"]["lm_mem_off_max_diff"] for r in rs)

    h5v2b_pass = bool(
        id4_g >= 60.0 and ood8_g >= 50.0 and id4_v >= 94.0 and ood8_v >= 88.0
        and max_lm == 0.0 and max_wy < 1e-5 and max_orth < 1e-5
    )
    summary = {
        "step": "5V.2_step_2_3_tier3_fwem_verbfix",
        "hypothesis": "H5V.2b",
        "seeds": list(seeds),
        "best_val_steps": {f"s{r['seed']}": r["best_val_step"] for r in rs},
        "best_val_composites": {f"s{r['seed']}": r["best_val_composite"] for r in rs},
        "store_bytes": rs[0]["store_bytes"],
        "max_wy_parity_diff": max_wy,
        "max_slot_orth_err": max_orth,
        "max_lm_mem_off_diff": max_lm,
        "regimes_2seed_mean": agg,
        "per_seed_files": [str(out_dir / f"5v_tier3_fwem_4slot_verbfix_s{s}.json") for s in seeds],
        "h5v2b_pass": h5v2b_pass,
    }
    dump_json_strict(out_dir / "summary_5v2_tier3_fwem.json", summary)
    print(
        f"\n=== Tier 3 FWEM COMPLETE | ID4 Gist={id4_g:.2f}% Verb={id4_v:.2f}% "
        f"| OOD8 Gist={ood8_g:.2f}% Verb={ood8_v:.2f}% | H5V.2b PASS={h5v2b_pass} ===",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Post-Hoc Diagnostic Remediation (Clearly Labeled, Preserving Primary Prereg Runs):
# QR-orthonormal `w_verb_key` init (matching `w_key`) + Pure Symmetric InfoNCE (no
# `(1 - cos)` collapse pull into the `ln(16) = 2.773` constant-vector saddle point!).
# ---------------------------------------------------------------------------

def train_and_eval_5v_tier3_anticollapse_seed(
    seed: int,
    backbone: Any,
    out_dir: Path,
    tmp_ckpt_dir: Path,
    max_steps: int = 1500,
    val_every: int = 100,
    batch_size: int = 8,
    lr: float = 1.0e-3,
    adapter_dropout: float = 0.15,
    weight_decay: float = 0.02,
    overwrite: bool = False,
) -> dict[str, Any]:
    from math_for_llms.phase5.gate5p_prose_data import QTYPE_VERBATIM

    run_name = f"5v_tier3_fwem_anticollapse_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    audit_ckpt_p = tmp_ckpt_dir / "5v_tier3_anticollapse_bestval_s42_fp16.pt"
    if out_file.exists() and (seed != 42 or audit_ckpt_p.exists()) and not overwrite:
        print(f"[Skip existing Tier 3 Anti-Collapse] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = next(backbone.parameters()).device
    disjoint_audit = verify_three_way_disjointness()
    assert disjoint_audit["all_zero_overlap"]

    train_ds = DiverseProseDataset5T("train")
    val_ds = DiverseProseDataset5T("val")
    eval_ds = OpenDomainProseDataset("eval")

    mem_cfg = SpanWriteFWEMConfig5T(k_slots=4, adapter_dropout=adapter_dropout)
    brain = MultiSlotSpanFWEM5V(backbone, mem_cfg).to(device)
    brain.init_adapter_seeded(seed=seed)

    # Fix 3a: QR-orthonormal init on `w_verb_key.weight` (identical conditioning to `w_key.weight`!)
    with torch.no_grad():
        g_qr = torch.Generator(device="cpu").manual_seed(seed * 997 + 31415)
        mat = torch.randn(brain.dim, brain.dim, generator=g_qr, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(mat)
        assert brain.w_verb_key is not None
        brain.w_verb_key.weight.copy_(q_mat[: mem_cfg.verbatim_key_dim, : brain.dim].to(device))

    assert brain.gate_fc1.in_features == brain.dim == 512
    assert not hasattr(brain, "m_tok_res") and not hasattr(brain, "v_res") and not hasattr(brain, "hit_m2")
    g_chk = torch.Generator(device="cpu").manual_seed(202693)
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
        f"\n[Tier 3 Post-Hoc Remediation: {run_name}] Fix1=dropout-free w_verb_key + Fix2=0.7G+0.3V val early-stop "
        f"+ Fix3=QR w_verb_key init & pure InfoNCE (anti-collapse) | steps={max_steps}",
        flush=True,
    )

    t0 = time.perf_counter()
    val_history: list[dict[str, Any]] = []
    best_val_score: float = -1.0
    best_val_step: int = 0
    best_val_metrics: dict[str, Any] = {}
    best_val_sd: dict[str, torch.Tensor] | None = None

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

        l_align, l_wg_sparse, l_vbce, _ = _span_key_alignment_loss(
            out["q_base"], out["q_slots"], aux_chunks, q_ac, q_ap, q_needs, q_type,
            q_vkey=out["q_vkey"], verb_start_mask=v_mask,
        )

        # Fix 3b: Pure symmetric InfoNCE on verbatim keys (removes collapse-inducing `(1 - cos)` pull!)
        all_vk = torch.stack([a["verb_keys"] for a in aux_chunks], dim=1)
        vq_list, vp_list = [], []
        for b in range(batch_size):
            vq_m = (q_type[b] == QTYPE_VERBATIM) & (q_ac[b] >= 0)
            for qi in torch.where(vq_m)[0].tolist():
                ci = int(q_ac[b, qi].item())
                p0 = int(q_ap[b, qi].item()) - 1
                if 0 <= p0 < all_vk.shape[2]:
                    vq_list.append(out["q_vkey"][b, qi])
                    vp_list.append(all_vk[b, ci, p0])
        if len(vq_list) >= 2:
            vqv = torch.stack(vq_list, dim=0)
            vpv = torch.stack(vp_list, dim=0)
            vsim = torch.matmul(vqv, vpv.T) * 12.0
            vtgt = torch.arange(vqv.shape[0], device=device)
            l_vkey = 0.5 * (F.cross_entropy(vsim, vtgt) + F.cross_entropy(vsim.T, vtgt))
        else:
            l_vkey = torch.tensor(0.0, device=device)

        loss = l_ce + 0.5 * l_gate + 0.8 * l_align + 0.25 * l_wg_sparse + 0.5 * l_vbce + 0.6 * l_vkey
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        if step % val_every == 0 or step == max_steps:
            ev_v = evaluate_span_fwem_regime(
                brain, val_ds, device, n_episodes=32, batch_size=8, n_chunks=4,
                eval_seed=77001, mem_enabled=True, store_precision="int8", quant_override="none",
            )
            dt = time.perf_counter() - t0
            comp_score = round(0.7 * float(ev_v["gist_all_em_pct"]) + 0.3 * float(ev_v["verb_em_pct"]), 4)
            is_best = comp_score > best_val_score
            if is_best:
                best_val_score = comp_score
                best_val_step = step
                best_val_metrics = ev_v
                best_val_sd = _extract_adapter_sd_cpu(brain, dtype=torch.float32)

            val_history.append({
                "step": step,
                "loss_ce": round(float(l_ce.item()), 4),
                "loss_align": round(float(l_align.item()), 4),
                "loss_vkey": round(float(l_vkey.item()), 4),
                "val_id4_gist_em": ev_v["gist_all_em_pct"],
                "val_id4_gist_f1": ev_v["gist_all_f1_pct"],
                "val_id4_verb_em": ev_v["verb_em_pct"],
                "val_composite_07g_03v": comp_score,
                "val_id4_local_em": ev_v["local_em_pct"],
                "val_id4_gate_f1": ev_v["gate_f1_pct"],
                "is_new_best_val": is_best,
                "sec": round(dt, 1),
            })
            star = " *BEST_VAL*" if is_best else ""
            print(
                f"  step {step:4d}/{max_steps} | ce={l_ce.item():.3f} al={l_align.item():.3f} vk={l_vkey.item():.3f} "
                f"| VAL ID4 Gist={ev_v['gist_all_em_pct']:5.1f}% Verb={ev_v['verb_em_pct']:5.1f}% "
                f"Comp={comp_score:5.2f} GF1={ev_v['gate_f1_pct']:5.1f}% ({dt:.0f}s){star}",
                flush=True,
            )

    sync_device(device)
    train_sec = round(time.perf_counter() - t0, 1)
    assert best_val_sd is not None

    _load_adapter_sd(brain, best_val_sd, device)
    brain.eval()
    with torch.no_grad():
        lm_post_diff = float((lm_ref - brain.forward_lm(x_lm, memory_enabled=False)).abs().max().item())
    assert lm_post_diff == 0.0

    with torch.no_grad():
        b_cpu = brain.to("cpu").eval()
        chk_b = eval_ds.sample_batch(2, random.Random(202694), n_chunks=1, n_queries=4)
        c_tok = torch.from_numpy(chk_b["chunks"][:, 0, :])
        st0 = b_cpu.init_blank_store(2, torch.device("cpu"))
        xe, zc = b_cpu._encode_causal(c_tok)
        _, ks = b_cpu._extract_slot_keys(zc[:, :-1, :])
        vs = b_cpu._extract_span_values(xe)
        cg_p = torch.sigmoid(b_cpu.w_write_gate(zc[:, :-1, :]))
        be_p = torch.sigmoid(b_cpu.w_forget(zc[:, :-1, :])) * cg_p
        slot_orth_err = float((torch.matmul(ks, ks.transpose(-1, -2)) - torch.eye(4).view(1, 1, 4, 4)).abs().max().item())
        L_p = c_tok.shape[1] - 1
        w2_wy = b_cpu._wy_delta_update(
            st0.w1, st0.w2_t, ks.reshape(2, L_p * 4, b_cpu.store_dim), vs.reshape(2, L_p * 4, b_cpu.store_dim),
            cg_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
            be_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
        )
        w2_seq = b_cpu._sequential_delta_update_ref(
            st0.w1, st0.w2_t, ks.reshape(2, L_p * 4, b_cpu.store_dim), vs.reshape(2, L_p * 4, b_cpu.store_dim),
            cg_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
            be_p.unsqueeze(2).expand(2, L_p, 4, 1).reshape(2, L_p * 4, 1),
        )
        wy_parity_max_diff = float((w2_wy - w2_seq).abs().max().item())
        assert wy_parity_max_diff < 1e-5 and slot_orth_err < 1e-5
        brain.to(device).eval()

    evals: dict[str, Any] = {
        "id4_on_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none"),
        "id4_off": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=False, store_precision="int8", quant_override="none"),
        "id4_deranged_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, derange_keys=True, store_precision="int8", quant_override="none"),
        "id4_gate0": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none", force_gate=0.0),
        "id4_no_xattn": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none", disable_cross_attn=True),
        "id4_no_verb_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="none", disable_verbatim=True),
        "id4_w4_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 4, 91001, mem_enabled=True, store_precision="int8", quant_override="w4a8_all"),
        "ood8_on_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 8, 92001, mem_enabled=True, store_precision="int8", quant_override="none"),
        "ood8_w4_i8": evaluate_span_fwem_regime(brain, eval_ds, device, 64, 8, 8, 92001, mem_enabled=True, store_precision="int8", quant_override="w4a8_all"),
    }

    audit_ckpt = None
    if seed == 42:
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mem_cfg": asdict(mem_cfg),
                "best_val_step": best_val_step,
                "best_val_composite": best_val_score,
                "adapter_state_dict": {k: v.to(dtype=torch.float16) for k, v in best_val_sd.items()},
            },
            str(audit_ckpt_p),
        )
        audit_ckpt = str(audit_ckpt_p)

    res = {
        "run_name": run_name,
        "post_hoc_remediation": True,
        "seed": seed,
        "device": str(device),
        "fixes_applied": [
            "w_verb_key_and_w_verb_write_dropout_free_z_clean",
            "val_early_stop_composite_0.7_gist_0.3_verb",
            "qr_orthonormal_w_verb_key_init_and_pure_infonce_no_cosine_collapse_pull",
        ],
        "mem_cfg": asdict(mem_cfg),
        "weight_decay": weight_decay,
        "max_steps": max_steps,
        "best_val_step": best_val_step,
        "best_val_composite": best_val_score,
        "best_val_metrics": best_val_metrics,
        "train_sec": train_sec,
        "adapter_params": brain.adapter_param_count(),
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
        "evals_best_val": evals,
        "val_history": val_history,
        "audit_adapter_ckpt": audit_ckpt,
    }
    dump_json_strict(out_file, res)

    e_id = evals["id4_on_i8"]
    e_o8 = evals["ood8_on_i8"]
    print(
        f"  [DONE {run_name} @ st={best_val_step}] ID4: Gist={e_id['gist_all_em_pct']:.2f}% Verb={e_id['verb_em_pct']:.2f}% "
        f"NoXAttn={evals['id4_no_xattn']['gist_all_em_pct']:.2f}% Gate0Verb={evals['id4_gate0']['verb_em_pct']:.2f}% "
        f"| OOD8: Gist={e_o8['gist_all_em_pct']:.2f}% Verb={e_o8['verb_em_pct']:.2f}%",
        flush=True,
    )
    del brain, opt, best_val_sd
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def run_tier3_fwem_anticollapse_suite(
    backbone: Any,
    out_dir: Path,
    tmp_ckpt_dir: Path,
    seeds: tuple[int, ...] = (42, 43),
    max_steps: int = 1500,
    overwrite: bool = False,
) -> dict[str, Any]:
    rs = [
        train_and_eval_5v_tier3_anticollapse_seed(
            seed=s, backbone=backbone, out_dir=out_dir, tmp_ckpt_dir=tmp_ckpt_dir,
            max_steps=max_steps, overwrite=overwrite,
        )
        for s in seeds
    ]
    regimes = (
        "id4_on_i8", "id4_off", "id4_deranged_i8", "id4_gate0",
        "id4_no_xattn", "id4_no_verb_i8", "id4_w4_i8", "ood8_on_i8", "ood8_w4_i8",
    )
    metric_keys = (
        "gist_all_em_pct", "gist_all_f1_pct", "gist_std_em_pct", "gist_ovw_em_pct",
        "gist_ovw_stale_pct", "verb_em_pct", "verb_f1_pct", "local_em_pct", "gate_f1_pct",
    )
    agg: dict[str, Any] = {}
    for rk in regimes:
        agg[rk] = {
            mk: round(float(np.mean([r["evals_best_val"][rk][mk] for r in rs])), 2)
            for mk in metric_keys
        }

    id4_g = agg["id4_on_i8"]["gist_all_em_pct"]
    ood8_g = agg["ood8_on_i8"]["gist_all_em_pct"]
    id4_v = agg["id4_on_i8"]["verb_em_pct"]
    ood8_v = agg["ood8_on_i8"]["verb_em_pct"]
    max_wy = max(r["zero_shortcut_invariants"]["wy_vs_sequential_max_diff"] for r in rs)
    max_orth = max(r["zero_shortcut_invariants"]["slot_key_orthonormality_max_err"] for r in rs)
    max_lm = max(r["zero_shortcut_invariants"]["lm_mem_off_max_diff"] for r in rs)

    targets_met = bool(
        id4_g >= 60.0 and ood8_g >= 50.0 and id4_v >= 94.0 and ood8_v >= 88.0
        and max_lm == 0.0 and max_wy < 1e-5 and max_orth < 1e-5
    )
    summary = {
        "step": "5V.2_step_2_3_tier3_fwem_anticollapse_remediation",
        "post_hoc_remediation": True,
        "seeds": list(seeds),
        "best_val_steps": {f"s{r['seed']}": r["best_val_step"] for r in rs},
        "best_val_composites": {f"s{r['seed']}": r["best_val_composite"] for r in rs},
        "store_bytes": rs[0]["store_bytes"],
        "max_wy_parity_diff": max_wy,
        "max_slot_orth_err": max_orth,
        "max_lm_mem_off_diff": max_lm,
        "regimes_2seed_mean": agg,
        "per_seed_files": [str(out_dir / f"5v_tier3_fwem_anticollapse_s{s}.json") for s in seeds],
        "h5v2b_targets_met_posthoc": targets_met,
    }
    dump_json_strict(out_dir / "summary_5v2_tier3_anticollapse.json", summary)
    print(
        f"\n=== Tier 3 Anti-Collapse Remediation COMPLETE | ID4 Gist={id4_g:.2f}% Verb={id4_v:.2f}% "
        f"| OOD8 Gist={ood8_g:.2f}% Verb={ood8_v:.2f}% | TARGETS MET={targets_met} ===",
        flush=True,
    )
    return summary
