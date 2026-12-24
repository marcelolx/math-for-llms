"""Master Orchestrator, Entity-Fact Benchmark & Machine-Enforced Pre-Reg Summarizer for Phase 3 — Gate 3D.

Enforces `results/phase3_gate3d/gate3d_prereg.json` (SHA-256 verified before summarizing!):
  - Stage `3d0_anchors`   : M4 Pro MPS 3-seed anchors (`3d_mps_baseline`, `3d_mps_direct_ag`)
  - Stage `3d1_engram`    : DeepSeek Engram + HashTrace bake-off (`narrow`, `wide`, `large`,
                            `narrow_plus_ag`, `dense_iso_active` 1523st + s42 exploratory controls)
  - Stage `3d2_htpp`      : High-TPP multi-epoch 4L d=160 (`isotok`, `isoflop` 6044st, `engram_narrow`)
  - Stage `3d2_facts`     : Synthetic 4,096-fact Entity-Attribute Associative Table Recall (3 seeds)
  - Stage `summarize`     : Machine-enforced Holm-Bonferroni stats (family-wise + pooled) -> `summary_gate3d.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from math_for_llms.phase3.eval_suite import (
    eval_val_full,
    get_peak_vram_mib,
    load_val_byte_table,
    resolve_data_dir,
    setup_cuda_guardrail,
    sync_device,
)
from math_for_llms.phase3.models_3d import (
    Phase3DConfig,
    Phase3DLM,
    compute_exact_accounting_3d,
    init_model_3d_name_seeded,
)
from math_for_llms.phase3.train_3d import (
    cosine_lr_mult,
    get_batch_np,
    make_hybrid_muon_3d,
    verify_causality_and_decode_parity_3d,
)

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase3_gate3d"
PREREG_PATH = OUT_DIR / "gate3d_prereg.json"
LOCKED_PREREG_SHA256 = "700cfc2d01b507af0bdfd5deaca7c285249d03ba8198652d8eb7d4b37848831e"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_3d.py"


def prereg_sha256(path: Path = PREREG_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_prereg(path: Path = PREREG_PATH) -> tuple[dict, str]:
    sha = prereg_sha256(path)
    assert sha == LOCKED_PREREG_SHA256, (
        f"PREREG SHA-256 MISMATCH! expected={LOCKED_PREREG_SHA256}, actual={sha}. "
        "Never silently edit gate3d_prereg.json after locking!"
    )
    return json.loads(path.read_text(encoding="utf-8")), sha


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def launch_lm(
    run_name: str,
    arm: str,
    seed: int,
    steps: int,
    out_dir: Path,
    extra: list[str] | None = None,
) -> None:
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--run-name", run_name,
        "--arm", arm,
        "--seed", str(seed),
        "--steps", str(steps),
        "--out-dir", str(out_dir),
        "--save-nlls",
        *(extra or []),
    ]
    run_cmd(cmd)


# ---------------------------------------------------------------------------
# Exp 3D.2b — Synthetic Entity-Fact Associative Table Recall (4,096 Static 3-grams)
# ---------------------------------------------------------------------------

def _build_synthetic_facts(n_facts: int = 4096, table_seed: int = 20260304) -> np.ndarray:
    """Generate `n_facts` unique (e1, e2, rel, val) tuples using rare BPE token IDs.

    Every (e1, e2, rel) 3-gram is strictly unique, and `val` is a uniform random token in
    [100, 3899] — pure static entity-attribute memorization impossible to infer from syntax.
    """
    rng = np.random.default_rng(table_seed)
    seen: set[tuple[int, int, int]] = set()
    rows = np.empty((n_facts, 4), dtype=np.int64)
    i = 0
    while i < n_facts:
        e1 = int(rng.integers(4000, 8000))
        e2 = int(rng.integers(4000, 8000))
        rel = int(rng.integers(3900, 4000))
        key = (e1, e2, rel)
        if key in seen:
            continue
        seen.add(key)
        val = int(rng.integers(100, 3900))
        rows[i] = (e1, e2, rel, val)
        i += 1
    return rows


def _make_mixed_fact_batch(
    train_arr: np.ndarray,
    facts: np.ndarray,
    batch_size: int,
    seq_len: int,
    facts_per_seq: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Mix 80% real WikiText-103 stream with `facts_per_seq` embedded 4-token facts per sequence."""
    max_start = len(train_arr) - seq_len - 2
    ix = rng.integers(0, max_start, size=(batch_size,))
    seq = np.stack([train_arr[i : i + seq_len + 1] for i in ix]).astype(np.int64)
    # Place `facts_per_seq` random facts at spaced offsets inside each sequence (surrounded by real WikiText!)
    stride = seq_len // facts_per_seq
    for b in range(batch_size):
        f_ids = rng.integers(0, len(facts), size=(facts_per_seq,))
        for k, fid in enumerate(f_ids):
            pos = k * stride + int(rng.integers(4, max(5, stride - 5)))
            if pos + 4 <= seq_len + 1:
                seq[b, pos : pos + 4] = facts[fid]
    return seq[:, :-1], seq[:, 1:]


@torch.no_grad()
def _eval_facts_heldout(
    model: Phase3DLM,
    val_arr: np.ndarray,
    facts: np.ndarray,
    device: torch.device,
    seq_len: int = 256,
    facts_per_seq: int = 8,
    engram_enabled: bool = True,
    quant_override: str = "none",
) -> dict[str, float]:
    """Evaluate ALL 4,096 static facts embedded inside unseen val.bin contexts (exact-match acc & NLL)."""
    was_training = model.training
    model.eval()
    n_facts = len(facts)
    n_seqs = (n_facts + facts_per_seq - 1) // facts_per_seq
    stride = seq_len // facts_per_seq

    correct = 0
    tot_nll = 0.0
    total = 0
    bs = 32

    for s0 in range(0, n_seqs, bs):
        s1 = min(n_seqs, s0 + bs)
        cur_b = s1 - s0
        seqs = np.empty((cur_b, seq_len + 1), dtype=np.int64)
        eval_positions: list[tuple[int, int, int]] = []  # (b_idx, pred_pos, target_val)
        for bi, seq_idx in enumerate(range(s0, s1)):
            # Deterministic unseen val.bin context slice
            v_start = (seq_idx * (seq_len + 1)) % (len(val_arr) - seq_len - 2)
            seqs[bi] = val_arr[v_start : v_start + seq_len + 1].astype(np.int64)
            for k in range(facts_per_seq):
                fid = seq_idx * facts_per_seq + k
                if fid >= n_facts:
                    break
                pos = k * stride + 8  # preceded by 8 real unseen val tokens!
                seqs[bi, pos : pos + 4] = facts[fid]
                # Target `val` is at seqs[bi, pos+3], predicted at logit index `pos+2` (after seeing e1, e2, rel!)
                eval_positions.append((bi, pos + 2, int(facts[fid, 3])))

        x = torch.from_numpy(seqs[:, :-1]).to(device)
        logits = model(x, quant_override=quant_override, engram_enabled=engram_enabled)
        b_idx = torch.tensor([p[0] for p in eval_positions], dtype=torch.long, device=device)
        t_idx = torch.tensor([p[1] for p in eval_positions], dtype=torch.long, device=device)
        tgt = torch.tensor([p[2] for p in eval_positions], dtype=torch.long, device=device)
        sel = logits[b_idx, t_idx, :].float()
        preds = sel.argmax(dim=-1)
        correct += int((preds == tgt).sum().item())
        tot_nll += float(F.cross_entropy(sel, tgt, reduction="sum").item())
        total += len(eval_positions)

    if was_training:
        model.train()
    return {
        "n_facts": total,
        "fact_exact_match_acc": round(100.0 * correct / max(1, total), 3),
        "fact_nll": round(tot_nll / max(1, total), 4),
    }


def run_entity_fact_arm(
    arm_name: str,
    seed: int,
    out_dir: Path,
    use_engram: bool,
    engram_num_rows: int = 16384,
    engram_table_dim: int = 32,
    steps: int = 1000,
    overwrite: bool = False,
) -> dict:
    run_name = f"{arm_name}_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists() and not overwrite:
        print(f"[Skip existing] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    device = setup_cuda_guardrail(0.78)
    data_dir = resolve_data_dir(None)
    train_arr = np.memmap(str(data_dir / "train.bin"), dtype=np.uint16, mode="r")
    val_arr = np.memmap(str(data_dir / "val.bin"), dtype=np.uint16, mode="r")
    token_bytes = load_val_byte_table(data_dir)
    facts = _build_synthetic_facts(n_facts=4096)

    cfg = Phase3DConfig(
        vocab_size=8192,
        seq_len=256,
        dim=160,
        layers=4,
        heads=4,
        kv_heads=2,
        head_dim=40,
        mlp_hidden=448,
        use_engram=use_engram,
        engram_layers=(1, 2) if use_engram else (),
        engram_orders=(2, 3) if use_engram else (),
        engram_heads=2,
        engram_num_rows=engram_num_rows,
        engram_table_dim=engram_table_dim,
        engram_conv_kernel=4,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Phase3DLM(cfg).to(device)
    init_model_3d_name_seeded(model, seed)
    acct = compute_exact_accounting_3d(cfg)

    opt = make_hybrid_muon_3d(model, lr=3e-3, lr_muon=0.025, wd=0.05, engram_lr=1e-2, engram_wd=0.0, engram_proj_opt="adamw")
    base_lrs = [g["lr"] for g in opt.param_groups]
    rng = np.random.default_rng(seed + 500)
    warmup = 50
    bs = 32
    total_toks = steps * bs * 256

    print(
        f"\n[Fact Run: {run_name}] engram={use_engram} rows={engram_num_rows} d_tab={engram_table_dim} "
        f"| act={model.active_param_count()/1e6:.3f}M tab={model.engram_table_param_count()/1e6:.3f}M | steps={steps}",
        flush=True,
    )
    sync_device(device)
    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult
        opt.zero_grad(set_to_none=True)
        x_np, y_np = _make_mixed_fact_batch(train_arr, facts, bs, 256, facts_per_seq=8, rng=rng)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        loss = F.cross_entropy(model(x).reshape(-1, 8192), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sync_device(device)
    dt = time.perf_counter() - t0

    verify_tr = verify_causality_and_decode_parity_3d(model, device, label=run_name, seq_len=256, check_cpu_offload=True)
    ev_fact_fp32 = _eval_facts_heldout(model, val_arr, facts, device, engram_enabled=True, quant_override="none")
    ev_fact_w4r8 = _eval_facts_heldout(model, val_arr, facts, device, engram_enabled=True, quant_override="w4a8_ram8" if use_engram else "w4a8")
    ev_fact_w4all = _eval_facts_heldout(model, val_arr, facts, device, engram_enabled=True, quant_override="w4a8_all") if use_engram else None
    ev_fact_off = _eval_facts_heldout(model, val_arr, facts, device, engram_enabled=False, quant_override="none") if use_engram else None
    ev_wt = eval_val_full(model, val_arr, token_bytes, seq_len=256, batch_size=32, device=device)

    res = {
        "run_name": run_name,
        "arm": arm_name,
        "seed": seed,
        "config": asdict(cfg),
        "steps": steps,
        "total_tokens": total_toks,
        "active_params": model.active_param_count(),
        "engram_table_params": model.engram_table_param_count(),
        "accounting": acct,
        "train_sec": round(dt, 1),
        "train_tok_s": round(total_toks / max(1e-6, dt), 0),
        "peak_vram_mib": get_peak_vram_mib(device),
        "verify_trained": verify_tr,
        "fact_exact_match_acc": ev_fact_fp32["fact_exact_match_acc"],
        "fact_nll": ev_fact_fp32["fact_nll"],
        "fact_w4a8_ram8": ev_fact_w4r8,
        "fact_w4a8_all": ev_fact_w4all,
        "fact_engram_off": ev_fact_off,
        "fact_delta_on_minus_off_acc": (
            round(ev_fact_fp32["fact_exact_match_acc"] - ev_fact_off["fact_exact_match_acc"], 3)
            if ev_fact_off is not None
            else None
        ),
        "wikitext_val_ppl": ev_wt["val_ppl"],
        "wikitext_val_bpb": ev_wt["val_bpb"],
        "val_tokens": ev_wt["val_tokens"],
        "val_bytes": ev_wt["val_bytes"],
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    off_s = f" | Off={ev_fact_off['fact_exact_match_acc']:.2f}%" if ev_fact_off else ""
    print(
        f"  [DONE {run_name}] FactAcc={ev_fact_fp32['fact_exact_match_acc']:6.2f}% (NLL={ev_fact_fp32['fact_nll']:.3f}) "
        f"| W4+RAM8={ev_fact_w4r8['fact_exact_match_acc']:6.2f}%{off_s} | WT_PPL={ev_wt['val_ppl']:.3f} ({dt:.1f}s)",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Machine-Enforced Pre-Registered Statistical Summarizer
# ---------------------------------------------------------------------------

def paired_stats_full(arm_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    return {
        "arm_mean": round(float(a.mean()), 4),
        "arm_std": round(float(a.std(ddof=1)), 4),
        "base_mean": round(float(b.mean()), 4),
        "base_std": round(float(b.std(ddof=1)), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "delta_std": round(float(diff.std(ddof=1)), 4),
        "t_stat": round(float(t_stat), 4),
        "p_value_raw": float(p_val),
        "p_value": round(float(p_val), 5),
    }


def holm_bonferroni_exact(p_values: dict[str, float]) -> dict[str, float]:
    clean = {k: (1.0 if math.isnan(v) else float(v)) for k, v in p_values.items()}
    items = sorted(clean.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        p_adj = min(1.0, p * (m - idx))
        running_max = max(running_max, p_adj)
        adj[name] = round(running_max, 5)
    return adj


def summarize(out_dir: Path) -> dict:
    prereg, sha = load_verified_prereg(out_dir / "gate3d_prereg.json")
    seeds = prereg["seeds"]

    def load_arm(arm_name: str) -> list[dict] | None:
        items = []
        for s in seeds:
            f = out_dir / f"{arm_name}_s{s}.json"
            if not f.exists():
                return None
            items.append(json.loads(f.read_text(encoding="utf-8")))
        return items

    loaded: dict[str, list[dict]] = {}
    arm_summaries: dict[str, dict] = {}
    print(f"\n================ PHASE 3 GATE 3D SUMMARY (prereg SHA256={sha[:12]}...) ================", flush=True)

    for arm_name, meta in prereg["arms"].items():
        items = load_arm(arm_name)
        if not items:
            continue
        loaded[arm_name] = items
        if meta["family"] in ("A", "B"):
            ppls = [x["val_ppl"] for x in items]
            bpbs = [x["val_bpb"] for x in items]
            w4r8 = [x["ptq"]["w4a8"]["val_ppl"] for x in items] if "w4a8" in items[0].get("ptq", {}) else []
            w4all = [x["ptq"]["w4a8_all"]["val_ppl"] for x in items] if "w4a8_all" in items[0].get("ptq", {}) else []
            rs1 = [x["ptq"]["rs1_cq4"]["val_ppl"] for x in items] if "rs1_cq4" in items[0].get("ptq", {}) else []
            e8 = [x["ptq"]["e8_4bit"]["val_ppl"] for x in items] if "e8_4bit" in items[0].get("ptq", {}) else []
            off_d = [x["engram_ablation"]["delta_on_minus_off_ppl"] for x in items if x.get("engram_ablation")]
            tps = [x["train_tok_s"] for x in items]
            mem = [x["peak_vram_mib"] for x in items]
            db1 = [x["decode_bench"]["mps_b1"]["ms_per_step"] for x in items if x.get("decode_bench", {}).get("mps_b1")]
            dh1 = [x["decode_bench"]["mps_hostram_b1"]["ms_per_step"] for x in items if x.get("decode_bench", {}).get("mps_hostram_b1")]
            db32 = [x["decode_bench"]["mps_b32"]["tok_per_s"] for x in items if x.get("decode_bench", {}).get("mps_b32")]
            dh32 = [x["decode_bench"]["mps_hostram_b32"]["tok_per_s"] for x in items if x.get("decode_bench", {}).get("mps_hostram_b32")]
            acct = items[0]["accounting"]
            rec = {
                "family": meta["family"],
                "active_params_m": items[0]["active_params_m"],
                "engram_table_params_m": items[0]["engram_table_params_m"],
                "engram_table_mib_int8": acct["engram_table_mib_int8"],
                "engram_table_mib_int4": acct["engram_table_mib_int4"],
                "backbone_w4_mib": items[0]["backbone_w4_mib"],
                "steps": items[0]["steps"],
                "fwd_mmacs_no_head": round(acct["infer_decode_macs_no_head"] / 1e6, 3),
                "fwd_mmacs_with_head": round(acct["infer_decode_macs_with_head"] / 1e6, 3),
                "engram_mac_overhead_pct": acct["engram_mac_overhead_pct"],
                "total_train_gmacs": items[0]["total_train_gmacs"],
                "val_ppl_mean": round(float(np.mean(ppls)), 3),
                "val_ppl_std": round(float(np.std(ppls, ddof=1)), 3),
                "val_bpb_mean": round(float(np.mean(bpbs)), 5),
                "val_bpb_std": round(float(np.std(bpbs, ddof=1)), 5),
                "w4a8_ram8_ppl_mean": round(float(np.mean(w4r8)), 3) if w4r8 else None,
                "w4a8_all_ppl_mean": round(float(np.mean(w4all)), 3) if w4all else None,
                "rs1_cq4_ppl_mean": round(float(np.mean(rs1)), 3) if rs1 else None,
                "e8_4bit_ppl_mean": round(float(np.mean(e8)), 3) if e8 else None,
                "engram_on_minus_off_mean": round(float(np.mean(off_d)), 3) if off_d else None,
                "tok_s_mean": round(float(np.mean(tps)), 0),
                "peak_mem_max_mib": round(float(max(mem)), 1),
                "dec_mps_b1_ms": round(float(np.mean(db1)), 3) if db1 else None,
                "dec_hostram_b1_ms": round(float(np.mean(dh1)), 3) if dh1 else None,
                "dec_mps_b32_tps": round(float(np.mean(db32)), 1) if db32 else None,
                "dec_hostram_b32_tps": round(float(np.mean(dh32)), 1) if dh32 else None,
            }
            arm_summaries[arm_name] = rec
            line = (
                f"{arm_name:26s} | act={rec['active_params_m']:6.3f}M tab={rec['engram_table_params_m']:6.2f}M "
                f"| PPL={rec['val_ppl_mean']:6.3f}+/-{rec['val_ppl_std']:.3f} BPB={rec['val_bpb_mean']:.5f}"
            )
            if w4r8:
                line += f" | W4R8={rec['w4a8_ram8_ppl_mean']:6.3f}"
            if w4all:
                line += f" W4All={rec['w4a8_all_ppl_mean']:6.3f}"
            if off_d:
                line += f" | On-Off={rec['engram_on_minus_off_mean']:+.3f}"
            print(line, flush=True)
        else:
            accs = [x["fact_exact_match_acc"] for x in items]
            nlls = [x["fact_nll"] for x in items]
            w4a = [x["fact_w4a8_ram8"]["fact_exact_match_acc"] for x in items]
            w4all = [x["fact_w4a8_all"]["fact_exact_match_acc"] for x in items if x.get("fact_w4a8_all")]
            off_a = [x["fact_engram_off"]["fact_exact_match_acc"] for x in items if x.get("fact_engram_off")]
            wt = [x["wikitext_val_ppl"] for x in items]
            rec = {
                "family": meta["family"],
                "active_params_m": round(items[0]["active_params"] / 1e6, 4),
                "engram_table_params_m": round(items[0]["engram_table_params"] / 1e6, 4),
                "fact_acc_mean": round(float(np.mean(accs)), 3),
                "fact_acc_std": round(float(np.std(accs, ddof=1)), 3),
                "fact_nll_mean": round(float(np.mean(nlls)), 4),
                "fact_w4a8_ram8_acc_mean": round(float(np.mean(w4a)), 3),
                "fact_w4a8_all_acc_mean": round(float(np.mean(w4all)), 3) if w4all else None,
                "fact_engram_off_acc_mean": round(float(np.mean(off_a)), 3) if off_a else None,
                "wikitext_val_ppl_mean": round(float(np.mean(wt)), 3),
                "wikitext_val_ppl_std": round(float(np.std(wt, ddof=1)), 3),
            }
            arm_summaries[arm_name] = rec
            print(
                f"{arm_name:26s} | FactAcc={rec['fact_acc_mean']:6.2f}%+/-{rec['fact_acc_std']:.2f} "
                f"| W4R8={rec['fact_w4a8_ram8_acc_mean']:6.2f}% | WT_PPL={rec['wikitext_val_ppl_mean']:.3f}",
                flush=True,
            )

    # Machine-enforced confirmatory hypothesis testing strictly from gate3d_prereg.json
    family_results: dict[str, dict] = {}
    pooled_lm_raw_ppl: dict[str, float] = {}
    pooled_lm_raw_w4: dict[str, float] = {}
    pooled_all_raw: dict[str, float] = {}

    for fam_name, tests in prereg["confirmatory_families"].items():
        fam_comps: dict[str, dict] = {}
        raw_primary: dict[str, float] = {}
        raw_w4: dict[str, float] = {}
        for t in tests:
            tid, a_name, b_name, metric = t["id"], t["arm"], t["ref"], t["metric"]
            if a_name not in loaded or b_name not in loaded:
                continue
            sp = paired_stats_full([x[metric] for x in loaded[a_name]], [x[metric] for x in loaded[b_name]])
            entry: dict = {"arm": a_name, "ref": b_name, "metric": metric, "primary": sp}
            raw_primary[tid] = sp["p_value_raw"]
            pooled_all_raw[tid] = sp["p_value_raw"]

            if metric == "val_ppl":
                pooled_lm_raw_ppl[tid] = sp["p_value_raw"]
                sb = paired_stats_full([x["val_bpb"] for x in loaded[a_name]], [x["val_bpb"] for x in loaded[b_name]])
                entry["val_bpb"] = sb
                if "w4a8" in loaded[a_name][0].get("ptq", {}) and "w4a8" in loaded[b_name][0].get("ptq", {}):
                    sw = paired_stats_full(
                        [x["ptq"]["w4a8"]["val_ppl"] for x in loaded[a_name]],
                        [x["ptq"]["w4a8"]["val_ppl"] for x in loaded[b_name]],
                    )
                    entry["w4a8_ram8_ppl"] = sw
                    raw_w4[tid] = sw["p_value_raw"]
                    pooled_lm_raw_w4[tid] = sw["p_value_raw"]
            fam_comps[tid] = entry

        if fam_comps:
            adj_p = holm_bonferroni_exact(raw_primary)
            adj_w4 = holm_bonferroni_exact(raw_w4) if raw_w4 else {}
            print(f"\n=== FAMILY {fam_name} (m={len(fam_comps)}, exact float64 Holm) ===", flush=True)
            for tid, rec in fam_comps.items():
                rec["primary"]["p_holm_family"] = adj_p[tid]
                sp = rec["primary"]
                msg = f"  {tid:34s} | d={sp['delta_mean']:+8.3f} (p={sp['p_value']:.5f}, ph_fam={sp['p_holm_family']:.5f})"
                if tid in adj_w4:
                    rec["w4a8_ram8_ppl"]["p_holm_family"] = adj_w4[tid]
                    sw = rec["w4a8_ram8_ppl"]
                    msg += f" | dW4R8={sw['delta_mean']:+7.3f} (p={sw['p_value']:.5f}, ph_fam={sw['p_holm_family']:.5f})"
                print(msg, flush=True)
        family_results[fam_name] = fam_comps

    pooled_lm_holm_ppl = holm_bonferroni_exact(pooled_lm_raw_ppl) if pooled_lm_raw_ppl else {}
    pooled_lm_holm_w4 = holm_bonferroni_exact(pooled_lm_raw_w4) if pooled_lm_raw_w4 else {}
    pooled_all_holm = holm_bonferroni_exact(pooled_all_raw) if pooled_all_raw else {}

    # Attach pooled Holm back onto family entries for zero-ambiguity artifact consumption
    for fam_comps in family_results.values():
        for tid, rec in fam_comps.items():
            if tid in pooled_all_holm:
                rec["primary"]["p_holm_pooled_all"] = pooled_all_holm[tid]
            if tid in pooled_lm_holm_ppl:
                rec["primary"]["p_holm_pooled_lm"] = pooled_lm_holm_ppl[tid]
            if tid in pooled_lm_holm_w4 and "w4a8_ram8_ppl" in rec:
                rec["w4a8_ram8_ppl"]["p_holm_pooled_lm"] = pooled_lm_holm_w4[tid]

    if pooled_all_holm:
        print(f"\n=== POOLED CONFIRMATORY HOLM (LM m={len(pooled_lm_holm_ppl)}, ALL m={len(pooled_all_holm)}) ===", flush=True)
        for tid in pooled_all_raw:
            lm_s = f"ph_lm={pooled_lm_holm_ppl[tid]:.5f} " if tid in pooled_lm_holm_ppl else ""
            print(f"  {tid:34s} | raw_p={pooled_all_raw[tid]:.5f} | {lm_s}ph_all={pooled_all_holm[tid]:.5f}", flush=True)

    exploratory = {}
    for exp_name in prereg.get("exploratory_controls", []):
        fp = out_dir / f"{exp_name}.json"
        if fp.exists():
            d = json.loads(fp.read_text(encoding="utf-8"))
            exploratory[exp_name] = {
                "steps": d["steps"],
                "val_ppl": d["val_ppl"],
                "val_bpb": d["val_bpb"],
                "w4a8_ram8_ppl": d["ptq"]["w4a8"]["val_ppl"] if "w4a8" in d.get("ptq", {}) else None,
                "engram_on_minus_off": d.get("engram_ablation", {}).get("delta_on_minus_off_ppl"),
            }

    out = {
        "prereg_sha256": sha,
        "seeds": seeds,
        "arm_summaries": arm_summaries,
        "confirmatory_families": family_results,
        "pooled_lm_holm_ppl": pooled_lm_holm_ppl,
        "pooled_lm_holm_w4a8_ram8": pooled_lm_holm_w4,
        "pooled_all_holm": pooled_all_holm,
        "exploratory_controls": exploratory,
    }
    (out_dir / "summary_gate3d.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["3d0_anchors", "3d1_engram", "3d2_htpp", "3d2_facts", "all", "summarize"],
    )
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prereg, sha = load_verified_prereg(PREREG_PATH)
    print(f"[Gate 3D] Verified prereg SHA-256: {sha}", flush=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ow = ["--overwrite"] if args.overwrite else []

    if args.stage in ("3d0_anchors", "all"):
        for s in seeds:
            ckpt_flag = ["--save-ckpt"] if s == 42 else []
            launch_lm(
                f"3d_mps_baseline_s{s}", "3d_mps_baseline", s, 1500, OUT_DIR,
                ["--bench-cpu-decode", *ckpt_flag, *ow],
            )
            launch_lm(
                f"3d_mps_direct_ag_s{s}", "3d_mps_direct_ag", s, 1500, OUT_DIR,
                ["--use-direct-ag", "--bench-cpu-decode", *ow],
            )

    if args.stage in ("3d1_engram", "all"):
        for s in seeds:
            # 1. Exact iso-train-FLOP dense 6L control (1,523 steps)
            launch_lm(
                f"3d_dense_iso_active_s{s}", "3d_dense_iso_active", s, 1523, OUT_DIR,
                [*ow],
            )
            # 2. DeepSeek Engram tall-narrow (HashTrace sizing: 65,536 x 32)
            ckpt_flag = ["--save-ckpt"] if s == 42 else []
            launch_lm(
                f"3d_engram_narrow_s{s}", "3d_engram_narrow", s, 1500, OUT_DIR,
                [
                    "--use-engram", "--engram-layers", "1,2", "--engram-orders", "2,3",
                    "--engram-heads", "2", "--engram-num-rows", "65536", "--engram-table-dim", "32",
                    "--engram-lr", "0.01", "--engram-wd", "0.0", "--bench-cpu-decode", *ckpt_flag, *ow,
                ],
            )
            # 3. Exact iso-table-param wide control (16,384 x 128)
            launch_lm(
                f"3d_engram_wide_s{s}", "3d_engram_wide", s, 1500, OUT_DIR,
                [
                    "--use-engram", "--engram-layers", "1,2", "--engram-orders", "2,3",
                    "--engram-heads", "2", "--engram-num-rows", "16384", "--engram-table-dim", "128",
                    "--engram-lr", "0.01", "--engram-wd", "0.0", "--bench-cpu-decode", *ow,
                ],
            )
            # 4. 4x host-RAM capacity scaling (262,144 x 32, identical active FLOPs to narrow!)
            launch_lm(
                f"3d_engram_large_s{s}", "3d_engram_large", s, 1500, OUT_DIR,
                [
                    "--use-engram", "--engram-layers", "1,2", "--engram-orders", "2,3",
                    "--engram-heads", "2", "--engram-num-rows", "262144", "--engram-table-dim", "32",
                    "--engram-lr", "0.01", "--engram-wd", "0.0", "--bench-cpu-decode", *ow,
                ],
            )
            # 5. Composition test: Engram_narrow + promoted Gate 3B+ R=1 direct_ag
            launch_lm(
                f"3d_engram_narrow_plus_ag_s{s}", "3d_engram_narrow_plus_ag", s, 1500, OUT_DIR,
                [
                    "--use-direct-ag", "--use-engram", "--engram-layers", "1,2", "--engram-orders", "2,3",
                    "--engram-heads", "2", "--engram-num-rows", "65536", "--engram-table-dim", "32",
                    "--engram-lr", "0.01", "--engram-wd", "0.0", *ow,
                ],
            )

        # Exploratory single-seed sensitivity controls (explicitly non-confirmatory!)
        if 42 in seeds:
            launch_lm(
                "3d_engram_narrow_lr3e3_s42", "3d_engram_narrow_lr3e3", 42, 1500, OUT_DIR,
                [
                    "--use-engram", "--engram-layers", "1,2", "--engram-orders", "2,3",
                    "--engram-heads", "2", "--engram-num-rows", "65536", "--engram-table-dim", "32",
                    "--engram-lr", "0.003", "--engram-wd", "0.0", "--skip-decode-bench", *ow,
                ],
            )
            launch_lm(
                "3d_dense_iso_wide_s42", "3d_dense_iso_wide", 42, 1590, OUT_DIR,
                ["--skip-decode-bench", *ow],
            )

    if args.stage in ("3d2_htpp", "all"):
        htpp_base_flags = [
            "--dim", "160", "--layers", "4", "--heads", "4", "--kv-heads", "2", "--mlp-hidden", "448",
            "--batch-size", "32", "--grad-accum", "1", "--eval-every", "2000",
        ]
        for s in seeds:
            launch_lm(
                f"3d_htpp_dense_4L_isotok_s{s}", "3d_htpp_dense_4L_isotok", s, 5859, OUT_DIR,
                [*htpp_base_flags, *ow],
            )
            launch_lm(
                f"3d_htpp_dense_4L_isoflop_s{s}", "3d_htpp_dense_4L_isoflop", s, 6044, OUT_DIR,
                [*htpp_base_flags, *ow],
            )
            launch_lm(
                f"3d_htpp_engram_narrow_s{s}", "3d_htpp_engram_narrow", s, 5859, OUT_DIR,
                [
                    *htpp_base_flags, "--use-engram", "--engram-layers", "1,2", "--engram-orders", "2,3",
                    "--engram-heads", "2", "--engram-num-rows", "65536", "--engram-table-dim", "32",
                    "--engram-lr", "0.01", "--engram-wd", "0.0", *ow,
                ],
            )

    if args.stage in ("3d2_facts", "all"):
        for s in seeds:
            run_entity_fact_arm("3d_fact_dense_4L", s, OUT_DIR, use_engram=False, overwrite=args.overwrite)
            run_entity_fact_arm(
                "3d_fact_engram_narrow", s, OUT_DIR, use_engram=True,
                engram_num_rows=16384, engram_table_dim=32, overwrite=args.overwrite,
            )
            run_entity_fact_arm(
                "3d_fact_engram_wide", s, OUT_DIR, use_engram=True,
                engram_num_rows=4096, engram_table_dim=128, overwrite=args.overwrite,
            )

    summarize(OUT_DIR)


if __name__ == "__main__":
    main()
