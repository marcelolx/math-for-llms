"""Phase 6 — Gate 6M Configurations & Pre-Registration Lock.

Locks `phase6/gate6m_prereg.json` and `phase6/gate6m_prereg.sha256` strictly BEFORE
running any unit tests or MPS training on Apple MacBook Pro M4 Pro ($0.00 cloud spend).
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from math_for_llms.phase3.models_3f import Phase3FConfig
from math_for_llms.phase3.mqar_3f import VOCAB_SIZE as MQAR_VOCAB
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_verify import get_gate5m_configs
from math_for_llms.phase6.gate6m_models import (
    Gate6MConfig,
    Gate6MLM,
    compute_gate6m_accounting,
    measure_live_cache_fp16_bytes,
)

ROOT = Path(__file__).resolve().parents[3]
PREREG_PATH = ROOT / "phase6" / "gate6m_prereg.json"
PREREG_SHA_PATH = ROOT / "phase6" / "gate6m_prereg.sha256"
OUT_DIR = ROOT / "results" / "phase6_gate6m"

ARM_ORDER_TRACK1: tuple[str, ...] = (
    "6m_base_champ_g6",
    "6m_normuon",
    "6m_polar_normuon",
)

ARM_ORDER_TRACK2: tuple[str, ...] = (
    "6m_canon_abcd",
    "6m_satformer",
    "6m_svformer_kv",
    "6m_soft_mtp",
)

ARM_ORDER_ALL: tuple[str, ...] = ARM_ORDER_TRACK1 + ARM_ORDER_TRACK2

MQAR_ARMS: tuple[str, ...] = (
    "6m_base_champ_g6",
    "6m_canon_abcd",
    "6m_satformer",
    "6m_svformer_kv",
    "6m_soft_mtp",
)


def get_gate6m_configs() -> dict[str, Gate6MConfig]:
    """Exact 28.65M `champ_g6` (8L, D=512, 8h/2kv, mlp=1536, T=512, 131k×32 Engram) 7-arm suite."""
    base = replace(get_gate5m_configs()["5m_med_champ_g6"], seq_len=512)
    return {
        "6m_base_champ_g6": Gate6MConfig(base=base, optimizer_mode="muon"),
        "6m_normuon": Gate6MConfig(base=base, optimizer_mode="normuon"),
        "6m_polar_normuon": Gate6MConfig(base=base, optimizer_mode="polar_normuon"),
        "6m_canon_abcd": Gate6MConfig(base=base, optimizer_mode="muon", use_canon_abcd=True, canon_kernel=4),
        "6m_satformer": Gate6MConfig(
            base=base, optimizer_mode="muon", use_satformer_vr=True, satformer_bias_init=-2.0
        ),
        "6m_svformer_kv": Gate6MConfig(base=base, optimizer_mode="muon", use_svformer_kv=True),
        "6m_soft_mtp": Gate6MConfig(
            base=base, optimizer_mode="muon", use_soft_mtp=True, mtp_hidden=1024, mtp_lambda=0.25
        ),
    }


def get_gate6m_mqar_configs() -> dict[str, Gate6MConfig]:
    """Exact Gate 3F/5V Zoology MQAR (`d=192, 6L, 6h/2kv, mlp=512, global=(2,5)`) 5-arm suite."""
    base_mqar = Phase3FConfig(
        vocab_size=MQAR_VOCAB,
        seq_len=256,
        dim=192,
        layers=6,
        heads=6,
        kv_heads=2,
        head_dim=32,
        mlp_hidden=512,
        arch="hybrid_swa_nope",
        global_layers=(2, 5),
        swa_window=64,
        attn_gate_mode="all",
        use_direct_ag=True,
        use_engram=False,
    )
    return {
        "6m_base_champ_g6": Gate6MConfig(base=base_mqar, optimizer_mode="muon"),
        "6m_canon_abcd": Gate6MConfig(base=base_mqar, optimizer_mode="muon", use_canon_abcd=True, canon_kernel=4),
        "6m_satformer": Gate6MConfig(
            base=base_mqar, optimizer_mode="muon", use_satformer_vr=True, satformer_bias_init=-2.0
        ),
        "6m_svformer_kv": Gate6MConfig(base=base_mqar, optimizer_mode="muon", use_svformer_kv=True),
        "6m_soft_mtp": Gate6MConfig(
            base=base_mqar, optimizer_mode="muon", use_soft_mtp=True, mtp_hidden=384, mtp_lambda=0.25
        ),
    }


def _git_head_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def build_gate6m_prereg() -> dict[str, Any]:
    cfgs = get_gate6m_configs()
    acct_table: dict[str, Any] = {}
    base_act = None
    base_vocab = None
    base_kv8k = None

    for arm in ARM_ORDER_ALL:
        c = cfgs[arm]
        m = Gate6MLM(c)
        a = compute_gate6m_accounting(c, seq_lens=(512, 2048, 4096, 8192))
        live_kv8k = measure_live_cache_fp16_bytes(m, seq_len=8192)
        assert live_kv8k == a["kv_state_by_T"]["T8192"]["total_fp16_bytes"], (
            f"Accounting mismatch on {arm}: live={live_kv8k} vs calc={a['kv_state_by_T']['T8192']['total_fp16_bytes']}"
        )
        act_p = int(m.active_param_count())
        tot_p = int(m.param_count())
        voc_p = int(m.vocab_param_count())
        if arm == "6m_base_champ_g6":
            base_act = act_p
            base_vocab = voc_p
            base_kv8k = live_kv8k

        acct_table[arm] = {
            "optimizer_mode": c.optimizer_mode,
            "use_canon_abcd": c.use_canon_abcd,
            "use_satformer_vr": c.use_satformer_vr,
            "use_svformer_kv": c.use_svformer_kv,
            "use_soft_mtp": c.use_soft_mtp,
            "active_params": act_p,
            "active_param_delta_pct": round(100.0 * (act_p - base_act) / base_act, 4),
            "total_params": tot_p,
            "vocab_params": voc_p,
            "extra_vocab_params": int(voc_p - base_vocab),
            "kv8k_fp16_bytes": int(live_kv8k),
            "kv8k_ratio_vs_base": round(float(live_kv8k) / float(base_kv8k), 6),
            "kv_state_by_T": a["kv_state_by_T"],
        }
        del m

    return {
        "gate": "6M",
        "title": (
            "Phase 6 Gate 6M: '20W Brain' 500M-1B Core v3 Frontier — "
            "NorMuon (2510.05491) + Polar Express (2505.16932), Allen-Zhu Canon-ABCD (2512.17351), "
            "SATFormer (2605.03953) & SVFormer Shared-V KV Compression, and Soft-MTP (2610.38331)"
        ),
        "branch": "phase6-gate6m",
        "base_commit": _git_head_short(),
        "hardware": "Apple MacBook Pro M4 Pro (MPS, 24 GB unified RAM, 14-core CPU, $0.00 cloud)",
        "hard_constraints": {
            "cloud_spend_usd": 0.0,
            "never_touch_delevo": True,
            "min_free_disk_gib": 85,
            "max_committed_results_mb": 1.0,
            "strict_rfc8259_json": True,
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 2026,
        },
        "data_protocol": {
            "dataset": "HuggingFaceFW/fineweb-edu (sample-10BT, streaming=True)",
            "tokenizer": "data/wikitext103_8k/tokenizer.json (ByteLevel BPE vocab=8192)",
            "train_corpus_tokens": 41000000,
            "train_budget_tokens": 40960000,
            "val_tokens": 524288,
            "test_tokens": 524288,
            "seq_len": 512,
            "steps": 2500,
            "micro_bs": 16,
            "grad_accum": 2,
            "effective_bs": 32,
            "seeds": [42, 43],
            "zero_doc_and_7gram_overlap": True,
            "base_optimizer": "Gate6MHybridMuon(lr_muon=0.02, lr_adamw=2.5e-3, wd=0.05) + SparseAdam(engram_lr=3e-3, wd=0.0)",
        },
        "arms_accounting": acct_table,
        "hypotheses": {
            "H6M.1": (
                "6m_normuon or 6m_polar_normuon beats 6m_base_champ_g6 on BOTH FP32 test PPL AND "
                "W4-all test PPL across both seeds (>= -0.5% relative PPL, 10k paired chunk bootstrap "
                "p < 0.05) with <= 1.05x step time and +0 B inference size"
            ),
            "H6M.2a": (
                "6m_canon_abcd beats 6m_base_champ_g6 on BOTH FP32 and W4-all test PPL by >= -1.5% "
                "(p < 0.05) AND 4x T=2048 PPL, without hurting 4x MQAR (>= 98%) or adding > +5% "
                "CPU B=1 8K latency, with < 1e-6 causal leak and < +0.5% active params"
            ),
            "H6M.2b_satformer": (
                "6m_satformer beats 6m_base_champ_g6 on BOTH FP32 and W4-all test PPL (>= -0.8%, "
                "p < 0.05) at exact 1.00x KV-cache bytes"
            ),
            "H6M.2b_svformer_kv": (
                "6m_svformer_kv promoted ONLY if <= +0.5% PPL loss AND >= 95% 4x OOD MQAR "
                "while shrinking 8K KV cache >= 25%"
            ),
            "H6M.2c": (
                "6m_soft_mtp beats 6m_base_champ_g6 on primary next-token (t+1) FP32 AND W4-all "
                "test PPL (p < 0.05) AND achieves >= 35% free 2nd-token top-1 speculative acceptance "
                "rate on held-out FineWeb-Edu test tokens with +0 extra vocab params"
            ),
        },
    }


def lock_gate6m_prereg() -> dict[str, Any]:
    PREREG_PATH.parent.mkdir(parents=True, exist_ok=True)
    prereg = build_gate6m_prereg()
    dump_json_strict(PREREG_PATH, prereg)
    sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    PREREG_SHA_PATH.write_text(f"{sha}  phase6/gate6m_prereg.json\n", encoding="utf-8")
    print(f"[Locked Gate 6M Pre-Reg] {PREREG_PATH} | SHA-256={sha}", flush=True)
    return {"prereg_path": str(PREREG_PATH), "sha256": sha}


if __name__ == "__main__":
    lock_gate6m_prereg()
