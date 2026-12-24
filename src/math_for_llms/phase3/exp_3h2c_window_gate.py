"""Explicitly NON-CONFIRMATORY Exploratory 3H.2c: Window-Attentive Read-Gate Policy (`MaxRL` vs `GRPO` vs `Sup`).

Closes BOTH confounds diagnosed in pre-registered 3H.2 & Exploratory 3H.2b:
  1. `no_mem_tok` 60-step adaptation so `local_correct_skip = 100%` on local turns.
  2. Lightweight 1-layer window-attentive read-gate head over frozen `h_pref (B, K, Lp, D)`
     (backbone still 100% FROZEN during RL!) so ALL 3 seeds (42, 43, 44) can genuinely inspect
     whether the queried entity appears in the local window (removing the frozen-`h_ans` blind spot
     seen on s42 & s44 in 3H.2b!).
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.phase3.analyze_gate3h import paired_t_float64
from math_for_llms.phase3.eval_suite import setup_cuda_guardrail
from math_for_llms.phase3.models_3h import Phase3HConfig, Phase3HLM
from math_for_llms.phase3.run_gate3h import OUT_DIR
from math_for_llms.phase3.tasks_3h import (
    DEFAULT_QUERY_MIX,
    batch_to_tensors,
    generate_episode_batch,
    generate_mixed_rl_episode_batch,
)
from math_for_llms.phase3.train_3h import (
    CKPT_DIR,
    _compute_binary_episode_reward,
    _unbiased_pass_at_k,
)


class WindowAttentiveGate(nn.Module):
    """Lightweight read-gate head attending from query tokens `(h_pref[-2], h_pref[-1])` over local window `h_pref[:-3]`."""

    def __init__(self, dim: int = 256, d_g: int = 64):
        super().__init__()
        self.wq = nn.Linear(2 * dim, d_g, bias=False)
        self.wk = nn.Linear(dim, d_g, bias=False)
        self.wv = nn.Linear(dim, d_g, bias=False)
        self.fc1 = nn.Linear(2 * dim + d_g + 2, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, h_pref: torch.Tensor) -> torch.Tensor:
        # h_pref: (B, K, Lp, D); query bigram is (h_pref[-2], h_pref[-1]) = (qe, qrel)
        h_qe = h_pref[:, :, -2, :]      # (B, K, D)
        h_qr = h_pref[:, :, -1, :]      # (B, K, D)
        h_q = torch.cat([h_qe, h_qr], dim=-1)  # (B, K, 2D)
        h_ctx = h_pref[:, :, :-3, :]    # (B, K, Lp-3, D) local window tokens before Q_FACT
        q = self.wq(h_q)                # (B, K, d_g)
        k = self.wk(h_ctx)              # (B, K, Lc, d_g)
        v = self.wv(h_ctx)              # (B, K, Lc, d_g)
        scores = torch.einsum("bkd,bkld->bkl", q, k) / math.sqrt(q.shape[-1])
        max_sim = scores.amax(dim=-1, keepdim=True)
        # Direct cosine similarity max between query entity state and local window states
        qe_n = F.normalize(h_qe, p=2, dim=-1)
        ctx_n = F.normalize(h_ctx, p=2, dim=-1)
        cos_max = torch.einsum("bkd,bkld->bkl", qe_n, ctx_n).amax(dim=-1, keepdim=True)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.einsum("bkl,bkld->bkd", attn, v)
        feat = torch.cat([h_q, ctx, max_sim, cos_max], dim=-1)
        return self.fc2(F.gelu(self.fc1(feat))).squeeze(-1)  # (B, K)


def init_gate_seeded(gate: nn.Module, seed: int) -> None:
    with torch.no_grad():
        for name, p in gate.named_parameters():
            h = int.from_bytes(hashlib.sha256(f"gate3h2c:{seed}:{name}".encode("utf-8")).digest()[:8], "little")
            g = torch.Generator(device="cpu").manual_seed(h % (2**63 - 1))
            if name.endswith(".bias"):
                p.zero_()
            else:
                std = 1.0 / math.sqrt(p.shape[1]) * 0.5
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).to(p.device, p.dtype) * std)


@torch.no_grad()
def extract_hpref_cache(model: Phase3HLM, device: torch.device, n_ep: int, bs: int, n_chunks: int, k_turns: int, seed: int):
    model.eval()
    rng = np.random.default_rng(seed)
    cache = []
    for _ in range(n_ep // bs):
        b = generate_mixed_rl_episode_batch(bs, n_chunks, "eval", rng, k_turns=k_turns)
        t = batch_to_tensors(b, device)
        B, K, Lp = t["q_prefix"].shape
        store = model.write_all_chunks(t["chunks"], mem_enabled=True)
        # Extract h_pref (B, K, Lp, D) from frozen backbone
        pref_emb = model.tok_emb(t["q_prefix"].reshape(B * K, Lp))
        h_pref = model.forward_blocks(pref_emb).view(B, K, Lp, model.cfg.dim).detach()
        ones = torch.ones((B, K), device=device)
        zeros = torch.zeros((B, K), device=device)
        pr = model.forward_queries(t["q_prefix"], t["q_ans_in"], store=store, gate_action=ones)["ans_logits"][:, :, 0, :].argmax(-1)
        ps = model.forward_queries(t["q_prefix"], t["q_ans_in"], store=store, gate_action=zeros)["ans_logits"][:, :, 0, :].argmax(-1)
        tgt = t["q_targets"][..., 0]
        cache.append((h_pref, (pr == tgt).float(), (ps == tgt).float(), t["q_needs_mem"]))
    return cache


@torch.no_grad()
def eval_gate(gate: nn.Module, cache, n_roll: int, seed: int = 77777) -> dict[str, float]:
    gate.eval()
    g = torch.Generator(device=cache[0][0].device).manual_seed(seed)
    p1, p4 = [], []
    greedy_ok, tot_ep = 0, 0
    tp = fp = tn = fn = wasted = loc_tot = 0
    for h_pref, cr, cs, nm in cache:
        B, K = cr.shape
        probs = torch.sigmoid(gate(h_pref))
        acts = (torch.rand((B, n_roll, K), generator=g, device=h_pref.device) < probs.unsqueeze(1)).float()
        rews = _compute_binary_episode_reward(acts, cr, cs)
        for c in rews.sum(dim=1).cpu().numpy().astype(int):
            p1.append(float(c) / float(n_roll))
            p4.append(_unbiased_pass_at_k(n_roll, int(c), 4))
        ga = (probs >= 0.5).float()
        gr = _compute_binary_episode_reward(ga.unsqueeze(1), cr, cs).squeeze(1)
        greedy_ok += int((gr > 0.5).sum().item())
        tot_ep += B
        ga_b, gn_b = ga >= 0.5, nm >= 0.5
        tp += int((ga_b & gn_b).sum().item())
        fp += int((ga_b & (~gn_b)).sum().item())
        tn += int(((~ga_b) & (~gn_b)).sum().item())
        fn += int(((~ga_b) & gn_b).sum().item())
        wasted += int((ga_b & (cs > 0.5)).sum().item())
        loc_tot += int((cs > 0.5).sum().item())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {
        "pass_at_1": round(100.0 * float(np.mean(p1)), 4),
        "pass_at_4": round(100.0 * float(np.mean(p4)), 4),
        "greedy_ep_acc": round(100.0 * greedy_ok / max(1, tot_ep), 4),
        "gate_f1": round(100.0 * f1, 4),
        "wasted_read_rate": round(100.0 * wasted / max(1, loc_tot), 4),
    }


def main():
    device = setup_cuda_guardrail(0.78)
    seeds = [42, 43, 44]
    exp = {"K6": {"sup": [], "grpo": [], "maxrl": []}, "K8": {"sup": [], "grpo": [], "maxrl": []}}

    for seed in seeds:
        ckpt = torch.load(CKPT_DIR / f"3h_fwem_forget_sparse_s{seed}.pt", map_location=device, weights_only=False)
        cfg = Phase3HConfig(**ckpt["config"])
        model = Phase3HLM(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])

        # 60-step no_mem_tok adaptation
        opt_ad = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        ad_rng = np.random.default_rng(seed + 30000)
        model.train()
        for _ in range(60):
            b = generate_episode_batch(24, 4, "train", ad_rng, query_mix=DEFAULT_QUERY_MIX)
            t = batch_to_tensors(b, device)
            opt_ad.zero_grad(set_to_none=True)
            store = model.write_all_chunks(t["chunks"], mem_enabled=True)
            out = model.forward_queries(t["q_prefix"], t["q_ans_in"], store=store, gate_action=t["q_needs_mem"])
            tok_ce = F.cross_entropy(out["ans_logits"].reshape(-1, cfg.vocab_size), t["q_targets"].reshape(-1), ignore_index=-100, reduction="none").view(t["q_targets"].shape)
            valid = (t["q_targets"] != -100).float()
            loss = ((tok_ce * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_ad.step()
        model.eval()

        for tag, k_turns, n_roll, steps in [("K6", 6, 16, 300), ("K8", 8, 32, 300)]:
            tr_c = extract_hpref_cache(model, device, 1024, 32, 4, k_turns, seed + 70000 + k_turns)
            ev_c = extract_hpref_cache(model, device, 256, 32, 4, k_turns, 970000 + k_turns)
            for arm in ("sup", "grpo", "maxrl"):
                gate = WindowAttentiveGate(cfg.dim, 64).to(device)
                init_gate_seeded(gate, seed)
                opt = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=0.01)
                idx_rng = np.random.default_rng(seed + 8888)
                sgen = torch.Generator(device=device).manual_seed(seed + 9999)
                init_ev = eval_gate(gate, ev_c, n_roll)
                mid_ev = None
                eps = 1e-6
                for step in range(1, steps + 1):
                    gate.train()
                    hp, cr, cs, nm = tr_c[int(idx_rng.integers(0, len(tr_c)))]
                    B, K = cr.shape
                    opt.zero_grad(set_to_none=True)
                    logits = gate(hp)
                    if arm == "sup":
                        loss = F.binary_cross_entropy_with_logits(logits, nm)
                    else:
                        probs = torch.sigmoid(logits).detach()
                        acts = (torch.rand((B, n_roll, K), generator=sgen, device=device) < probs.unsqueeze(1)).float()
                        r = _compute_binary_episode_reward(acts, cr, cs)
                        mr = r.mean(dim=1, keepdim=True)
                        if arm == "grpo":
                            sr = r.std(dim=1, unbiased=False, keepdim=True)
                            adv = (r - mr) / (sr + eps)
                        else:
                            adv = (r - mr) / (mr + eps)
                        log_p = (acts * F.logsigmoid(logits.unsqueeze(1)) + (1.0 - acts) * F.logsigmoid(-logits.unsqueeze(1))).sum(dim=-1)
                        loss = -(adv.detach() * log_p).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
                    opt.step()
                    if step == steps // 2:
                        mid_ev = eval_gate(gate, ev_c, n_roll)
                fin_ev = eval_gate(gate, ev_c, n_roll)
                exp[tag][arm].append({"seed": seed, "init": init_ev, "mid": mid_ev, "final": fin_ev})
                print(
                    f"[3H.2c {tag} {arm:5s} s{seed}] Init={init_ev['pass_at_1']:4.1f}% -> Mid={mid_ev['pass_at_1']:5.1f}% -> "
                    f"Final P@1={fin_ev['pass_at_1']:5.1f}% P@4={fin_ev['pass_at_4']:5.1f}% Greedy={fin_ev['greedy_ep_acc']:5.1f}% "
                    f"F1={fin_ev['gate_f1']:5.1f}% Wasted={fin_ev['wasted_read_rate']:4.1f}%",
                    flush=True,
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {"exploratory": True, "regimes": {}}
    for tag in ("K6", "K8"):
        reg = {"arms": {}, "maxrl_vs_grpo": {}}
        for arm in ("sup", "grpo", "maxrl"):
            items = exp[tag][arm]
            reg["arms"][arm] = {
                "mid_pass1_mean": round(float(np.mean([x["mid"]["pass_at_1"] for x in items])), 3),
                "final_pass1_mean": round(float(np.mean([x["final"]["pass_at_1"] for x in items])), 3),
                "final_pass4_mean": round(float(np.mean([x["final"]["pass_at_4"] for x in items])), 3),
                "final_greedy_mean": round(float(np.mean([x["final"]["greedy_ep_acc"] for x in items])), 3),
                "final_f1_mean": round(float(np.mean([x["final"]["gate_f1"] for x in items])), 3),
                "final_wasted_mean": round(float(np.mean([x["final"]["wasted_read_rate"] for x in items])), 3),
                "seeds": items,
            }
        for mk, path in [("mid_pass1", ("mid", "pass_at_1")), ("final_pass1", ("final", "pass_at_1")), ("final_pass4", ("final", "pass_at_4")), ("final_greedy", ("final", "greedy_ep_acc")), ("final_f1", ("final", "gate_f1"))]:
            va = [x[path[0]][path[1]] for x in exp[tag]["maxrl"]]
            vb = [x[path[0]][path[1]] for x in exp[tag]["grpo"]]
            reg["maxrl_vs_grpo"][mk] = paired_t_float64(va, vb)
            print(f"  [{tag} MaxRL vs GRPO {mk:12s}] A={reg['maxrl_vs_grpo'][mk]['a_mean']:6.2f} B={reg['maxrl_vs_grpo'][mk]['b_mean']:6.2f} Δ={reg['maxrl_vs_grpo'][mk]['delta_mean']:+6.2f} p={reg['maxrl_vs_grpo'][mk]['p_raw']:.4f}", flush=True)
        summary["regimes"][tag] = reg

    out_p = OUT_DIR / "exp_3h2c_exploratory_window_gate_rl.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
