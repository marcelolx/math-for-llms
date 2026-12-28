"""Zero-PyTorch Pure-NumPy + ONNX Runtime CPU Autoregressive KV-Cached `B=1` Decode Engine
(Phase 5 — Gate 5T Track 5T.2).

STRICTLY ZERO PyTorch (`torch`) imports anywhere in this module!
Executes `58.81M` `5t_lrg_champ_g6` (`2:1 SWA64-RoPE + Global-NoPE + all-layer g6 + folded
direct_ag + 131k x 32 bit-packed INT4 HostRAM Engram`) AND matched `58.34M` `5t_lrg_dense`
(`Full-RoPE`) entirely via:
  1. Pure-NumPy bit-packed INT4 HostRAM Engram single-step lookup (`engram_int4.bin`: exact
     `18.000 MiB` for `1,048,576 x 32` signed nibbles + FP16 per-row scales).
  2. Real `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` running the
     weight-folded `com.microsoft::MatMulNBits` W4A8 (`block_size=32`, symmetric 4-bit,
     `accuracy_level=4`) autoregressive decode-step graph with zero-copy C-contiguous KV buffers
     (fixed `W=64` ring buffer on Local SWA64 layers + growing buffer on Global layers!).
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


def assert_zero_pytorch_loaded() -> None:
    if "torch" in sys.modules:
        raise RuntimeError("PyTorch (`torch`) must NOT be imported in zero-PyTorch ONNX decode runtime!")


def get_current_rss_mib() -> float:
    """Measure live process Resident Set Size (RSS) in MiB on macOS/Linux without external deps."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return round(int(out) / 1024.0, 2)
    except Exception:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux in KiB
        div = 1048576.0 if sys.platform == "darwin" else 1024.0
        return round(float(ru) / div, 2)


class PureNumpyInt4EngramStepBank:
    """Pure-NumPy bit-packed INT4 HostRAM Engram table reader with O(1) single-step decode lookup."""

    def __init__(self, bin_path: Path, meta_path: Path):
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.layer_keys: list[str] = list(self.meta["layer_keys"])
        self.num_rows: int = int(self.meta["num_rows"])
        self.table_dim: int = int(self.meta["table_dim"])
        self.tables_per_layer: int = int(self.meta["tables_per_layer"])
        self.total_tables: int = int(self.meta["total_tables"])
        self.pad_id: int = int(self.meta["pad_id"])
        self.max_n: int = int(self.meta["max_n"])
        self.d_e: int = self.tables_per_layer * self.table_dim
        self.total_rows: int = self.total_tables * self.num_rows

        raw = bin_path.read_bytes()
        n_q_bytes = self.total_rows * (self.table_dim // 2)
        n_s_bytes = self.total_rows * 2
        assert len(raw) == n_q_bytes + n_s_bytes, (
            f"Engram binary size mismatch: got {len(raw)}, expected {n_q_bytes + n_s_bytes}"
        )

        self.q4_packed = np.frombuffer(raw, dtype=np.uint8, count=n_q_bytes, offset=0).reshape(
            self.total_rows, self.table_dim // 2
        )
        self.scales_f16 = np.frombuffer(raw, dtype=np.float16, count=self.total_rows, offset=n_q_bytes).reshape(
            self.total_rows, 1
        )

        self.specs: list[tuple[int, list[int], int, int]] = []
        for slot_idx, spec in enumerate(self.meta["table_specs"]):
            order = int(spec["order"])
            mults = [int(m) for m in spec["mults"]]
            offset = int(spec["offset"])
            base = slot_idx * self.num_rows
            self.specs.append((order, mults, offset, base))

        # Pre-allocate scratch buffers for zero-allocation single-step lookup
        self._idx_buf = np.empty(self.total_tables, dtype=np.int64)
        self._out_q = np.empty((self.total_tables, self.table_dim), dtype=np.float32)

    def lookup_step(self, tok_window: list[int]) -> dict[str, np.ndarray]:
        """O(1) single-step causal N-gram INT4 HostRAM lookup for `tok_window` of length `max_n`."""
        max_n = self.max_n
        idx_buf = self._idx_buf
        num_rows = self.num_rows
        for slot_idx, (order, mults, offset, base) in enumerate(self.specs):
            h = offset
            start_off = max_n - order
            for k in range(order):
                h += (tok_window[start_off + k] + 1) * mults[k]
            h &= 0x7FFFFFFF
            h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
            idx_buf[slot_idx] = ((h ^ (h >> 16)) % num_rows) + base

        packed = self.q4_packed[idx_buf]  # (M, d_t // 2) uint8
        scales = np.maximum(self.scales_f16[idx_buf].astype(np.float32), np.float32(1e-7))
        out_q = self._out_q
        out_q[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
        out_q[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        deq = (out_q * scales).reshape(len(self.layer_keys), 1, 1, self.d_e)
        return {
            lkey: np.ascontiguousarray(deq[li], dtype=np.float32)
            for li, lkey in enumerate(self.layer_keys)
        }


class PureOnnxAutoregressiveDecoder:
    """Zero-PyTorch ONNX `MatMulNBits` W4A8 + NumPy INT4 Engram Autoregressive `B=1` CPU Decoder."""

    def __init__(
        self,
        bundle_dir: Path,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        max_context_cap: int = 8400,
    ):
        assert_zero_pytorch_loaded()
        self.bundle_dir = Path(bundle_dir)
        self.meta = json.loads((self.bundle_dir / "decode_meta.json").read_text(encoding="utf-8"))
        self.model_name: str = str(self.meta["model_name"])
        self.dim: int = int(self.meta["dim"])
        self.layers: int = int(self.meta["layers"])
        self.heads: int = int(self.meta["heads"])
        self.kv_heads: int = int(self.meta["kv_heads"])
        self.head_dim: int = int(self.meta["head_dim"])
        self.vocab_size: int = int(self.meta["vocab_size"])
        self.layer_windows: list[int] = [int(w) for w in self.meta["layer_windows"]]
        self.engram_layers: list[str] = [str(l) for l in self.meta["engram_layers"]]
        self.engram_conv_kernel: int = int(self.meta["engram_conv_kernel"])
        self.kv_dtype_str: str = str(self.meta.get("kv_dtype", "float32"))
        self.kv_np_dtype = np.float16 if self.kv_dtype_str == "float16" else np.float32
        self.max_context_cap = int(max_context_cap)

        self.onnx_path = self.bundle_dir / str(self.meta["onnx_filename"])
        self.engram: PureNumpyInt4EngramStepBank | None = None
        if self.engram_layers:
            self.engram = PureNumpyInt4EngramStepBank(
                self.bundle_dir / str(self.meta["engram_bin_filename"]),
                self.bundle_dir / str(self.meta["engram_meta_filename"]),
            )

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_num_threads)
        so.inter_op_num_threads = int(inter_op_num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Pre-allocate contiguous per-layer per-KV-head buffers:
        #   - Local SWA64 layers: fixed `cap = W = 64` ring buffer!
        #   - Global layers: `cap = max_context_cap` contiguous buffer!
        self.k_cache: list[list[np.ndarray]] = []
        self.v_cache: list[list[np.ndarray]] = []
        self.layer_caps: list[int] = []
        for li in range(self.layers):
            w = self.layer_windows[li]
            cap = w if w > 0 else self.max_context_cap
            self.layer_caps.append(cap)
            self.k_cache.append([np.zeros((cap, self.head_dim), dtype=self.kv_np_dtype) for _ in range(self.kv_heads)])
            self.v_cache.append([np.zeros((cap, self.head_dim), dtype=self.kv_np_dtype) for _ in range(self.kv_heads)])

        self.conv_bufs: dict[str, np.ndarray] = {}
        self.tok_hist: list[int] = []
        self.pos: int = 0
        self.reset()

    def reset(self) -> None:
        self.pos = 0
        for li in range(self.layers):
            for h in range(self.kv_heads):
                self.k_cache[li][h].fill(0)
                self.v_cache[li][h].fill(0)
        if self.engram is not None:
            self.tok_hist = [self.engram.pad_id] * max(0, self.engram.max_n - 1)
            for lkey in self.engram_layers:
                self.conv_bufs[lkey] = np.zeros((1, self.dim, self.engram_conv_kernel - 1), dtype=np.float32)
        else:
            self.tok_hist = []
            self.conv_bufs = {}

    def seed_context_fast(self, context_len: int, seed: int = 202660) -> None:
        """Populate KV cache to steady-state `context_len` with deterministic normalized random keys/values
        for O(1) benchmark setup at T=512..8192 without waiting for 8,192 prefill steps!"""
        self.reset()
        rng = np.random.default_rng(seed)
        for li in range(self.layers):
            w = self.layer_windows[li]
            n_fill = min(context_len, w) if w > 0 else context_len
            for h in range(self.kv_heads):
                self.k_cache[li][h][:n_fill] = (rng.standard_normal((n_fill, self.head_dim)) * 0.125).astype(self.kv_np_dtype)
                self.v_cache[li][h][:n_fill] = (rng.standard_normal((n_fill, self.head_dim)) * 0.125).astype(self.kv_np_dtype)
        if self.engram is not None:
            self.tok_hist = [int(rng.integers(1, self.vocab_size)) for _ in range(max(0, self.engram.max_n - 1))]
            for lkey in self.engram_layers:
                self.conv_bufs[lkey] = (rng.standard_normal((1, self.dim, self.engram_conv_kernel - 1)) * 0.05).astype(np.float32)
        self.pos = int(context_len)

    def active_kv_state_bytes(self, context_len: int) -> dict[str, Any]:
        """Compute exact active KV + Engram conv_buf bytes at context length `T`."""
        bpe = 2 if self.kv_np_dtype == np.float16 else 4
        global_kv_elems = 0
        swa_kv_elems = 0
        for li in range(self.layers):
            w = self.layer_windows[li]
            if w > 0:
                swa_kv_elems += 2 * self.kv_heads * min(context_len, w) * self.head_dim
            else:
                global_kv_elems += 2 * self.kv_heads * context_len * self.head_dim
        conv_elems = len(self.engram_layers) * self.dim * max(0, self.engram_conv_kernel - 1)
        runtime_bytes = (global_kv_elems + swa_kv_elems) * bpe + conv_elems * 4
        fp16_equiv_bytes = (global_kv_elems + swa_kv_elems + conv_elems) * 2
        return {
            "context_len": int(context_len),
            "kv_dtype": self.kv_dtype_str,
            "global_kv_elems": int(global_kv_elems),
            "swa_kv_elems": int(swa_kv_elems),
            "conv_buf_elems": int(conv_elems),
            "runtime_state_bytes": int(runtime_bytes),
            "runtime_state_mib": round(runtime_bytes / 1048576.0, 4),
            "fp16_equiv_state_bytes": int(fp16_equiv_bytes),
            "fp16_equiv_state_mib": round(fp16_equiv_bytes / 1048576.0, 4),
            "fp16_equiv_state_kib": round(fp16_equiv_bytes / 1024.0, 3),
        }

    def step(self, token_id: int) -> np.ndarray:
        """Run one exact autoregressive decode step at `self.pos`, advancing KV & Engram caches."""
        pos = self.pos
        feeds: dict[str, np.ndarray] = {
            "token_id": np.array([[token_id]], dtype=np.int64),
            "pos": np.array([pos], dtype=np.int64),
        }

        if self.engram is not None:
            win = self.tok_hist + [int(token_id)]
            eng_d = self.engram.lookup_step(win)
            if self.engram.max_n > 1:
                self.tok_hist = win[1:]
            for lkey in self.engram_layers:
                feeds[f"engram_L{lkey}"] = eng_d[lkey]
                feeds[f"conv_buf_L{lkey}"] = self.conv_bufs[lkey]

        for li in range(self.layers):
            w = self.layer_windows[li]
            if w > 0:
                # Local SWA64: pass all strictly previous valid slots in the W=64 window!
                # When pos < W, past_len = pos (slots 0..pos-1).
                # When pos >= W, the slot `pos % W` is being overwritten by THIS token, so the
                # other W-1 slots are all valid past tokens. Even simpler: maintain a ring buffer
                # of size W-1 = 63? Wait: if we overwrite slot `pos % (W-1)` AFTER attention,
                # then all `min(pos, W-1)` slots in a `(W-1)` ring buffer are ALWAYS the exact
                # `[pos-(W-1) .. pos-1]` past tokens, and `new_k` is token `pos` -> EXACT `W` tokens!!
                past_len = min(pos, w - 1)
                for h in range(self.kv_heads):
                    feeds[f"past_k_{li}_h{h}"] = self.k_cache[li][h][:past_len]
                    feeds[f"past_v_{li}_h{h}"] = self.v_cache[li][h][:past_len]
            else:
                past_len = pos
                for h in range(self.kv_heads):
                    feeds[f"past_k_{li}_h{h}"] = self.k_cache[li][h][:past_len]
                    feeds[f"past_v_{li}_h{h}"] = self.v_cache[li][h][:past_len]

        outs = self.session.run(self.output_names, feeds)
        out_map = dict(zip(self.output_names, outs))
        logits = out_map["logits"]  # [1, 1, V]

        # Update KV caches in-place (zero reallocation!)
        for li in range(self.layers):
            nk = out_map[f"new_k_{li}"]  # [KV, HD]
            nv = out_map[f"new_v_{li}"]  # [KV, HD]
            w = self.layer_windows[li]
            slot = (pos % (w - 1)) if w > 0 else pos
            for h in range(self.kv_heads):
                self.k_cache[li][h][slot] = nk[h]
                self.v_cache[li][h][slot] = nv[h]

        for lkey in self.engram_layers:
            self.conv_bufs[lkey] = out_map[f"new_conv_buf_L{lkey}"]

        self.pos = pos + 1
        return logits

    def benchmark_at_context(
        self,
        context_len: int,
        warmup_tokens: int = 8,
        decode_tokens: int = 64,
        repeats: int = 3,
        seed: int = 202661,
    ) -> dict[str, Any]:
        """Benchmark real end-to-end B=1 CPU autoregressive decode at steady-state `context_len`."""
        rng = np.random.default_rng(seed)
        rep_ms: list[float] = []
        rep_eng_ms: list[float] = []
        for r in range(repeats):
            self.seed_context_fast(context_len, seed=seed + r * 31)
            tok = int(rng.integers(1, self.vocab_size))
            for _ in range(warmup_tokens):
                lg = self.step(tok)
                tok = int(np.argmax(lg[0, 0]))
            t0 = time.perf_counter()
            for _ in range(decode_tokens):
                lg = self.step(tok)
                tok = int(np.argmax(lg[0, 0]))
            t1 = time.perf_counter()
            rep_ms.append((t1 - t0) * 1000.0 / decode_tokens)

        # Measure standalone NumPy INT4 Engram step latency (if present)
        eng_step_ms = 0.0
        if self.engram is not None:
            win = [12, 34, 56][: self.engram.max_n]
            for _ in range(20):
                self.engram.lookup_step(win)
            te0 = time.perf_counter()
            for _ in range(200):
                self.engram.lookup_step(win)
            eng_step_ms = (time.perf_counter() - te0) * 1000.0 / 200.0

        med_ms = float(statistics.median(rep_ms))
        return {
            "context_len": int(context_len),
            "warmup_tokens": int(warmup_tokens),
            "decode_tokens": int(decode_tokens),
            "repeats": int(repeats),
            "median_ms_per_tok": round(med_ms, 3),
            "median_tok_per_s": round(1000.0 / max(1e-9, med_ms), 2),
            "all_repeat_ms_per_tok": [round(x, 3) for x in rep_ms],
            "engram_numpy_ms_per_tok": round(eng_step_ms, 4),
            "rss_mib": get_current_rss_mib(),
            "kv_state": self.active_kv_state_bytes(context_len),
        }
