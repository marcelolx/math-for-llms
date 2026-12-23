"""Reusable Phase 3 Evaluation, Quantization (W4A8 / RS1-CQ4 / E8-4bit), and Stats Module.

Enforces Phase 3 hard guardrails:
- GTX 1650 VRAM cap via `torch.cuda.set_per_process_memory_fraction(0.78, device=0)` (< 3.2 GB)
- Exact `val_bpb` (bits-per-byte) computed from ByteLevel BPE UTF-8 byte lengths on full 282,624-tok val.bin
- Zero-shot PTQ evaluation: W4A8 (per-128-block sym INT4 weights + per-token sym INT8 activations),
  RS1-CQ4 (single-stage Rudin-Shapiro D*H_128), and E8-4bit (calibrated beta=3.1708)
- Exact paired 3-seed statistical testing (`scipy.stats.ttest_rel`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from tokenizers import Tokenizer

from math_for_llms.lattice_quant import (
    quantize_cq_scalar,
    quantize_spherical_lattice,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = ROOT / "data" / "wikitext103_8k"


def resolve_data_dir(user_dir: str | None = None) -> Path:
    if user_dir:
        return Path(user_dir)
    return DEFAULT_DATA_DIR


def setup_cuda_guardrail(fraction: float = 0.78) -> torch.device:
    """Enforce strict <3.2 GB VRAM ceiling on 4 GB GTX 1650; auto-select MPS on Apple Silicon."""
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        torch.cuda.reset_peak_memory_stats(0)
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def get_peak_vram_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1)
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "driver_allocated_memory"):
        return round(torch.mps.driver_allocated_memory() / (1024.0 * 1024.0), 1)
    return 0.0


def load_val_byte_table(data_dir: Path) -> np.ndarray:
    """Exact UTF-8 byte length per ByteLevel BPE token ID (0 for special EOS token)."""
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    eos_id = int(meta.get("eos_id", 0))
    vocab_size = tok.get_vocab_size()
    # In ByteLevel BPE, every non-special token char maps 1-to-1 to one raw UTF-8 byte.
    table = np.zeros(vocab_size, dtype=np.int64)
    for i in range(vocab_size):
        if i == eos_id:
            table[i] = 0
        else:
            s = tok.id_to_token(i)
            table[i] = len(s) if s is not None else 0
    return table


# ---------------------------------------------------------------------------
# Zero-Shot PTQ Primitives: W4A8 (Per-128-Block INT4 + Per-Token INT8) & Lattice
# ---------------------------------------------------------------------------

def quantize_w4_sym_block(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Per-128-block symmetric signed INT4 ([-7, 7]) with FP16 block scales (4.125 bpw)."""
    D = w.shape[-1]
    pad = (-D) % group_size
    wp = F.pad(w, (0, pad)) if pad else w
    g = wp.reshape(*wp.shape[:-1], -1, group_size).float()
    amax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax))
    scale = scale.to(torch.float16).to(torch.float32)
    scale = torch.clamp(scale, min=1e-7)
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0) * scale
    deq = q.reshape(wp.shape).to(w.dtype)
    if pad:
        deq = deq[..., :D]
    return deq


def quantize_a8_per_token(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token symmetric signed INT8 ([-127, 127]) activation quantization."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0) * scale
    return q.to(x.dtype)


def apply_phase3_weight_quant(w: torch.Tensor, quant_ctx: dict) -> torch.Tensor:
    mode = quant_ctx["mode"]
    if mode == "none":
        return w
    if mode == "w4a8":
        q = quantize_w4_sym_block(w, group_size=128)
    elif mode == "cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["H"])
    elif mode == "rs1_cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["R1"])
    elif mode == "rand1_cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["R_rand"])
    elif mode == "r2_cq4":
        q, _ = quantize_cq_scalar(w, quant_ctx["cb"], quant_ctx["R2"])
    elif mode == "e8_4bit":
        q, _ = quantize_spherical_lattice(w, quant_ctx["R1"], "E8", 4.0, quant_ctx["beta_e8_4"])
    elif mode == "e8_3bit":
        q, _ = quantize_spherical_lattice(w, quant_ctx["R1"], "E8", 3.0, quant_ctx["beta_e8_3"])
    else:
        raise ValueError(f"Unknown quant mode: {mode}")
    return w + (q - w).detach()


# ---------------------------------------------------------------------------
# Full-Split Validation (Exact val_loss, val_ppl, val_bpb) + PTQ Suite
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_val_full(
    model: nn.Module,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    quant_override: str = "none",
    max_batches: int = 0,
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Evaluate exact val_loss (nats/tok), val_ppl, and val_bpb on full val.bin."""
    was_training = model.training
    model.eval()
    fkw = dict(forward_kwargs or {})

    total_avail = (len(val_arr) - 1) // (batch_size * seq_len)
    n_batches = total_avail if max_batches <= 0 else min(max_batches, total_avail)

    tot_nats = 0.0
    tot_tokens = 0
    tot_bytes = 0
    for b in range(n_batches):
        base = b * batch_size * seq_len
        xs, ys = [], []
        for k in range(batch_size):
            s = base + k * seq_len
            xs.append(val_arr[s : s + seq_len])
            ys.append(val_arr[s + 1 : s + 1 + seq_len])
        x_np = np.stack(xs).astype(np.int64)
        y_np = np.stack(ys).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        logits = model(x, quant_override=quant_override, **fkw)
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        tot_nats += float(loss_sum.item())
        tot_tokens += int(y_np.size)
        tot_bytes += int(token_bytes[y_np].sum())

    if was_training:
        model.train()

    mean_nats = tot_nats / max(1, tot_tokens)
    val_ppl = math.exp(min(20.0, mean_nats))
    val_bpb = tot_nats / max(1.0, tot_bytes * math.log(2.0))
    return {
        "val_loss": round(mean_nats, 5),
        "val_ppl": round(val_ppl, 3),
        "val_bpb": round(val_bpb, 5),
        "val_tokens": tot_tokens,
        "val_bytes": tot_bytes,
    }


@torch.no_grad()
def evaluate_all_ptq(
    model: nn.Module,
    val_arr: np.memmap,
    token_bytes: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    modes: tuple[str, ...] = ("none", "w4a8", "rs1_cq4", "e8_4bit"),
    forward_kwargs: dict[str, Any] | None = None,
) -> dict[str, dict[str, float | int]]:
    out = {}
    for m in modes:
        out[m] = eval_val_full(
            model,
            val_arr,
            token_bytes,
            seq_len=seq_len,
            batch_size=batch_size,
            device=device,
            quant_override=m,
            max_batches=0,
            forward_kwargs=forward_kwargs,
        )
    return out


def paired_stats(arm_vals: list[float], base_vals: list[float]) -> dict[str, float]:
    """Paired 3-seed summary statistics (mean, std, delta, paired t-stat, two-sided p)."""
    a = np.asarray(arm_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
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
        "p_value": round(float(p_val), 5),
    }
