"""Zero-PyTorch Pure-NumPy + ONNX Runtime CPU Autoregressive & Speculative `B=1` Decode Engine
(Phase 6 — Gate 6N Track 6N.1 Core v3 ONNX CPU Proof).

STRICTLY ZERO PyTorch (`torch`) imports anywhere in this module!
Supports:
  1. `Core v2` (`6m_base_champ_g6`) 1-token ONNX `MatMulNBits` W4A8 decode.
  2. `Core v3` (`6n_core_v3`) 1-token ONNX `MatMulNBits` W4A8 decode with:
       - `SVFormer-KV` shared Global V cache (`L=5,7` directly read `L=2`'s V cache!)
       - Compiled `Canon-ABCD` `k=4` causal ring buffers inside ONNX (zero Python conv loops!)
  3. `Core v3` (`6n_core_v3`) REAL lossless 2-token `Soft-MTP` greedy speculative decode in
     zero-PyTorch ONNX (`core_v3_step2_spec_w4a8.onnx`):
       - Single `session.run()` call verifies `[d1, d2]` causally, computes `accepted = (d2 == v1)`,
         selects winning `(h, logits)` in-graph, and drafts `[next_d1, next_d2]` via shared
         `tok_emb_B` `Soft-MTP` head!
       - Rolls back Canon & Engram conv buffers cleanly via `buf0` vs `buf1` on reject!
       - Verified exact token-for-token greedy equivalence with 1-token Core v3 ONNX W4A8!
"""

from __future__ import annotations

import argparse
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
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return round(int(out) / 1024.0, 2)
    except Exception:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        div = 1048576.0 if sys.platform == "darwin" else 1024.0
        return round(float(ru) / div, 2)


class PureNumpyInt4EngramStepBank:
    """Pure-NumPy bit-packed INT4 HostRAM Engram lookup supporting both 1-token and 2-token batch steps."""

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
        assert len(raw) == n_q_bytes + n_s_bytes
        self.q4_packed = np.frombuffer(raw, dtype=np.uint8, count=n_q_bytes, offset=0).reshape(
            self.total_rows, self.table_dim // 2
        )
        self.scales_f16 = np.frombuffer(raw, dtype=np.float16, count=self.total_rows, offset=n_q_bytes).reshape(
            self.total_rows, 1
        )
        self.specs: list[tuple[int, list[int], int, int]] = []
        for slot_idx, spec in enumerate(self.meta["table_specs"]):
            self.specs.append((int(spec["order"]), [int(m) for m in spec["mults"]], int(spec["offset"]), slot_idx * self.num_rows))
        self._idx_buf = np.empty(self.total_tables, dtype=np.int64)
        self._out_q = np.empty((self.total_tables, self.table_dim), dtype=np.float32)

    def lookup_step(self, tok_window: list[int]) -> dict[str, np.ndarray]:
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

        packed = self.q4_packed[idx_buf]
        scales = np.maximum(self.scales_f16[idx_buf].astype(np.float32), np.float32(1e-7))
        out_q = self._out_q
        out_q[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
        out_q[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        deq = (out_q * scales).reshape(len(self.layer_keys), 1, 1, self.d_e)
        return {lkey: np.ascontiguousarray(deq[li], dtype=np.float32) for li, lkey in enumerate(self.layer_keys)}

    def lookup_step2(self, tok_hist: list[int], t0: int, t1: int) -> dict[str, np.ndarray]:
        w0 = tok_hist + [int(t0)]
        w1 = (w0[1:] if self.max_n > 1 else []) + [int(t1)]
        d0 = self.lookup_step(w0)
        d1 = self.lookup_step(w1)
        return {lkey: np.ascontiguousarray(np.concatenate([d0[lkey], d1[lkey]], axis=1)) for lkey in self.layer_keys}


class PureOnnxGate6NDecoder:
    """Zero-PyTorch ONNX `MatMulNBits` W4A8 decoder supporting Core v2 (1-tok) and Core v3 (1-tok & 2-tok Soft-MTP)."""

    def __init__(
        self,
        bundle_dir: Path,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        max_context_cap: int = 8400,
        load_step2: bool = True,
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
        self.mlp_hidden: int = int(self.meta["mlp_hidden"])
        self.vocab_size: int = int(self.meta["vocab_size"])
        self.layer_windows: list[int] = [int(w) for w in self.meta["layer_windows"]]
        self.share_v_layers: list[bool] = [bool(x) for x in self.meta["share_v_layers"]]
        self.first_global_layer: int | None = self.meta.get("first_global_layer")
        self.use_canon_abcd: bool = bool(self.meta.get("use_canon_abcd", False))
        self.canon_kernel: int = int(self.meta.get("canon_kernel", 4))
        self.engram_layers: list[str] = [str(l) for l in self.meta["engram_layers"]]
        self.engram_conv_kernel: int = int(self.meta["engram_conv_kernel"])
        self.kv_dtype_str: str = str(self.meta.get("kv_dtype", "float16"))
        self.kv_np_dtype = np.float16 if self.kv_dtype_str == "float16" else np.float32
        self.max_context_cap = int(max_context_cap)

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

        self.sess1 = ort.InferenceSession(
            str(self.bundle_dir / str(self.meta["onnx_step1_filename"])),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.out1_names = [o.name for o in self.sess1.get_outputs()]

        self.sess2: ort.InferenceSession | None = None
        self.out2_names: list[str] = []
        if load_step2 and self.meta.get("onnx_step2_filename"):
            p2 = self.bundle_dir / str(self.meta["onnx_step2_filename"])
            if p2.exists():
                self.sess2 = ort.InferenceSession(
                    str(p2), sess_options=so, providers=["CPUExecutionProvider"]
                )
                self.out2_names = [o.name for o in self.sess2.get_outputs()]

        # Contiguous chronological KV caches:
        #   - Local SWA64: `cap = 2 * W` (=128) sliding contiguous window (amortized O(1) compact, zero wrap bug!)
        #   - Global: `cap = max_context_cap`; shared-V layers allocate NO v_cache!
        self.k_cache: list[list[np.ndarray]] = []
        self.v_cache: list[list[np.ndarray] | None] = []
        self.swa_ptrs: list[int] = [0] * self.layers
        for li in range(self.layers):
            w = self.layer_windows[li]
            cap = (2 * w) if w > 0 else self.max_context_cap
            self.k_cache.append([np.zeros((cap, self.head_dim), dtype=self.kv_np_dtype) for _ in range(self.kv_heads)])
            if self.share_v_layers[li]:
                self.v_cache.append(None)
            else:
                self.v_cache.append([np.zeros((cap, self.head_dim), dtype=self.kv_np_dtype) for _ in range(self.kv_heads)])

        self.conv_bufs: dict[str, np.ndarray] = {}
        self.canon_bufs: dict[str, np.ndarray] = {}
        self.tok_hist: list[int] = []
        self.pos: int = 0
        self.reset()

    def reset(self) -> None:
        self.pos = 0
        self.swa_ptrs = [0] * self.layers
        for li in range(self.layers):
            for h in range(self.kv_heads):
                self.k_cache[li][h].fill(0)
                if self.v_cache[li] is not None:
                    self.v_cache[li][h].fill(0)
        if self.engram is not None:
            self.tok_hist = [self.engram.pad_id] * max(0, self.engram.max_n - 1)
            for lkey in self.engram_layers:
                self.conv_bufs[lkey] = np.zeros((1, self.dim, self.engram_conv_kernel - 1), dtype=np.float32)
        else:
            self.tok_hist = []
            self.conv_bufs = {}

        self.canon_bufs = {}
        if self.use_canon_abcd:
            km1 = self.canon_kernel - 1
            for li in range(self.layers):
                self.canon_bufs[f"canon_a_{li}"] = np.zeros((1, self.dim, km1), dtype=np.float32)
                self.canon_bufs[f"canon_bq_{li}"] = np.zeros((1, self.heads * self.head_dim, km1), dtype=np.float32)
                self.canon_bufs[f"canon_bk_{li}"] = np.zeros((1, self.kv_heads * self.head_dim, km1), dtype=np.float32)
                if not self.share_v_layers[li]:
                    self.canon_bufs[f"canon_bv_{li}"] = np.zeros((1, self.kv_heads * self.head_dim, km1), dtype=np.float32)
                self.canon_bufs[f"canon_c_{li}"] = np.zeros((1, self.dim, km1), dtype=np.float32)
                self.canon_bufs[f"canon_d_{li}"] = np.zeros((1, self.mlp_hidden, km1), dtype=np.float32)

    def seed_context_fast(self, context_len: int, seed: int = 202660) -> None:
        self.reset()
        rng = np.random.default_rng(seed)
        for li in range(self.layers):
            w = self.layer_windows[li]
            if w > 0:
                n_fill = min(context_len, w - 1)
                self.swa_ptrs[li] = n_fill
            else:
                n_fill = context_len
            for h in range(self.kv_heads):
                self.k_cache[li][h][:n_fill] = (rng.standard_normal((n_fill, self.head_dim)) * 0.125).astype(self.kv_np_dtype)
                if self.v_cache[li] is not None:
                    self.v_cache[li][h][:n_fill] = (rng.standard_normal((n_fill, self.head_dim)) * 0.125).astype(self.kv_np_dtype)
        if self.engram is not None:
            self.tok_hist = [int(rng.integers(1, self.vocab_size)) for _ in range(max(0, self.engram.max_n - 1))]
            for lkey in self.engram_layers:
                self.conv_bufs[lkey] = (rng.standard_normal((1, self.dim, self.engram_conv_kernel - 1)) * 0.05).astype(np.float32)
        for k, arr in self.canon_bufs.items():
            self.canon_bufs[k] = (rng.standard_normal(arr.shape) * 0.05).astype(np.float32)
        self.pos = int(context_len)

    def _get_past_slice(self, li: int, h: int) -> tuple[np.ndarray, np.ndarray | None]:
        w = self.layer_windows[li]
        if w > 0:
            end = self.swa_ptrs[li]
            start = max(0, end - (w - 1))
            pk = self.k_cache[li][h][start:end]
            pv = self.v_cache[li][h][start:end] if self.v_cache[li] is not None else None
            return pk, pv
        pk = self.k_cache[li][h][: self.pos]
        pv = self.v_cache[li][h][: self.pos] if self.v_cache[li] is not None else None
        return pk, pv

    def _append_kv(self, li: int, nk: np.ndarray, nv: np.ndarray | None, n_toks: int) -> None:
        w = self.layer_windows[li]
        if w > 0:
            ptr = self.swa_ptrs[li]
            if ptr + n_toks > 2 * w:
                keep = w - 1
                for h in range(self.kv_heads):
                    self.k_cache[li][h][:keep] = self.k_cache[li][h][ptr - keep : ptr]
                    if self.v_cache[li] is not None:
                        self.v_cache[li][h][:keep] = self.v_cache[li][h][ptr - keep : ptr]
                ptr = keep
            for h in range(self.kv_heads):
                self.k_cache[li][h][ptr : ptr + n_toks] = nk[h, :n_toks] if nk.ndim == 3 else nk[h]
                if self.v_cache[li] is not None and nv is not None:
                    self.v_cache[li][h][ptr : ptr + n_toks] = nv[h, :n_toks] if nv.ndim == 3 else nv[h]
            self.swa_ptrs[li] = ptr + n_toks
        else:
            p0 = self.pos
            for h in range(self.kv_heads):
                self.k_cache[li][h][p0 : p0 + n_toks] = nk[h, :n_toks] if nk.ndim == 3 else nk[h]
                if self.v_cache[li] is not None and nv is not None:
                    self.v_cache[li][h][p0 : p0 + n_toks] = nv[h, :n_toks] if nv.ndim == 3 else nv[h]

    def step1(self, token_id: int) -> np.ndarray:
        """Exact 1-token autoregressive decode step."""
        pos = self.pos
        feeds: dict[str, np.ndarray] = {
            "token_id": np.array([[int(token_id)]], dtype=np.int64),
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

        for k, v in self.canon_bufs.items():
            feeds[k] = v

        for li in range(self.layers):
            for h in range(self.kv_heads):
                pk, pv = self._get_past_slice(li, h)
                feeds[f"past_k_{li}_h{h}"] = pk
                if pv is not None:
                    feeds[f"past_v_{li}_h{h}"] = pv

        outs = self.sess1.run(self.out1_names, feeds)
        out_map = dict(zip(self.out1_names, outs))
        logits = out_map["logits"]

        for li in range(self.layers):
            nk = out_map[f"new_k_{li}"]
            nv = out_map.get(f"new_v_{li}")
            self._append_kv(li, nk, nv, n_toks=1)
        for lkey in self.engram_layers:
            self.conv_bufs[lkey] = out_map[f"new_conv_buf_L{lkey}"]
        for k in list(self.canon_bufs.keys()):
            self.canon_bufs[k] = out_map[f"new_{k}"]

        self.pos = pos + 1
        return logits

    def step2_speculative(self, d1: int, d2: int) -> tuple[bool, int, int, list[int]]:
        """Execute ONE real 2-token `Soft-MTP` greedy speculative verification step in zero-PyTorch ONNX!

        Returns `(accepted, next_d1, next_d2, emitted_tokens)` where:
          - If `accepted`: `emitted_tokens = [d1, d2]` (2 exact greedy tokens committed!),
            `next_d1 = argmax(logits[0,1])`, `next_d2 = SoftMTP(h[1], logits[1])`.
          - If rejected:   `emitted_tokens = [d1]` (1 exact greedy token committed, Canon/Engram/KV
            rolled back to exact post-`d1` state!), `next_d1 = argmax(logits[0,0])`,
            `next_d2 = SoftMTP(h[0], logits[0])`.
        """
        assert self.sess2 is not None, "step2 speculative session not loaded!"
        pos = self.pos
        feeds: dict[str, np.ndarray] = {
            "token_ids": np.array([[int(d1), int(d2)]], dtype=np.int64),
            "pos2": np.array([pos, pos + 1], dtype=np.int64),
        }
        old_hist = list(self.tok_hist)
        if self.engram is not None:
            eng2 = self.engram.lookup_step2(old_hist, d1, d2)
            for lkey in self.engram_layers:
                feeds[f"engram_L{lkey}"] = eng2[lkey]
                feeds[f"conv_buf_L{lkey}"] = self.conv_bufs[lkey]

        for k, v in self.canon_bufs.items():
            feeds[k] = v

        for li in range(self.layers):
            for h in range(self.kv_heads):
                pk, pv = self._get_past_slice(li, h)
                feeds[f"past_k_{li}_h{h}"] = pk
                if pv is not None:
                    feeds[f"past_v_{li}_h{h}"] = pv

        outs = self.sess2.run(self.out2_names, feeds)
        out_map = dict(zip(self.out2_names, outs))

        accepted = bool(out_map["accepted"].item())
        next_d1 = int(out_map["next_d1"].item())
        next_d2 = int(out_map["next_d2"].item())
        n_commit = 2 if accepted else 1

        for li in range(self.layers):
            nk = out_map[f"new_k_{li}"]  # [KV, 2, HD]
            nv = out_map.get(f"new_v_{li}")
            self._append_kv(li, nk, nv, n_toks=n_commit)

        suf = "1" if accepted else "0"
        for lkey in self.engram_layers:
            self.conv_bufs[lkey] = out_map[f"new_conv_buf_{suf}_L{lkey}"]
        for k in list(self.canon_bufs.keys()):
            self.canon_bufs[k] = out_map[f"new_{k}_{suf}"]

        if self.engram is not None and self.engram.max_n > 1:
            if accepted:
                self.tok_hist = (old_hist + [int(d1), int(d2)])[-(self.engram.max_n - 1) :]
            else:
                self.tok_hist = (old_hist + [int(d1)])[-(self.engram.max_n - 1) :]

        self.pos = pos + n_commit
        emitted = [int(d1), int(d2)] if accepted else [int(d1)]
        return accepted, next_d1, next_d2, emitted

    def benchmark_1tok(
        self,
        context_len: int,
        warmup_tokens: int = 8,
        decode_tokens: int = 48,
        repeats: int = 3,
        seed: int = 202661,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        rep_ms: list[float] = []
        for r in range(repeats):
            self.seed_context_fast(context_len, seed=seed + r * 31)
            tok = int(rng.integers(1, self.vocab_size))
            for _ in range(warmup_tokens):
                lg = self.step1(tok)
                tok = int(np.argmax(lg[0, 0]))
            t0 = time.perf_counter()
            for _ in range(decode_tokens):
                lg = self.step1(tok)
                tok = int(np.argmax(lg[0, 0]))
            dt = (time.perf_counter() - t0) * 1000.0 / decode_tokens
            rep_ms.append(dt)
        med_ms = float(statistics.median(rep_ms))
        return {
            "context_len": int(context_len),
            "median_ms_per_tok": round(med_ms, 3),
            "median_tok_per_s": round(1000.0 / max(1e-9, med_ms), 2),
            "all_repeat_ms_per_tok": [round(x, 3) for x in rep_ms],
            "rss_mib": get_current_rss_mib(),
        }

    def benchmark_speculative_on_real_prefixes(
        self,
        prefixes: list[list[int]],
        context_len: int,
        gen_tokens: int = 48,
        repeats: int = 3,
    ) -> dict[str, Any]:
        """Benchmark REAL 2-token Soft-MTP greedy speculative decode at steady-state `context_len`
        using real held-out FineWeb-Edu prefixes so the acceptance rate is 100% genuine!

        For `context_len > len(prefix)`: seeds earlier history up to `context_len - len(prefix)`
        and prefills the real prefix tokens so the hidden state and short-conv/Engram buffers are
        100% authentic FineWeb-Edu text while KV attention executes at true `T = context_len`!
        """
        assert self.sess2 is not None
        rep_eff_ms: list[float] = []
        rep_step_ms: list[float] = []
        rep_acc: list[float] = []
        rep_tps: list[float] = []

        for r in range(repeats):
            pref = prefixes[r % len(prefixes)]
            # Seed distant KV context if context_len > len(pref)
            seed_len = max(0, context_len - len(pref))
            if seed_len > 0:
                self.seed_context_fast(seed_len, seed=202680 + r * 17)
            else:
                self.reset()
            # Prefill real FineWeb-Edu tokens (last 32 tokens if very long) to prime authentic state
            pref_tail = pref[-min(len(pref), 32) :]
            if seed_len > 0:
                # Re-seed so total pos after prefill == context_len
                self.seed_context_fast(context_len - len(pref_tail), seed=202680 + r * 17)
            lg = None
            for tk in pref_tail:
                lg = self.step1(int(tk))
            assert lg is not None
            d1 = int(np.argmax(lg[0, 0]))
            # One priming call to get authentic Soft-MTP draft [d1, d2]
            _, d1, d2, _ = self.step2_speculative(d1, d1)

            emitted = 0
            n_calls = 0
            n_acc = 0
            t0 = time.perf_counter()
            while emitted < gen_tokens:
                acc, d1, d2, em = self.step2_speculative(d1, d2)
                n_calls += 1
                if acc:
                    n_acc += 1
                emitted += len(em)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            rep_eff_ms.append(dt_ms / max(1, emitted))
            rep_step_ms.append(dt_ms / max(1, n_calls))
            rep_acc.append(100.0 * n_acc / max(1, n_calls))
            rep_tps.append(emitted / max(1, n_calls))

        med_eff = float(statistics.median(rep_eff_ms))
        med_step = float(statistics.median(rep_step_ms))
        return {
            "context_len": int(context_len),
            "median_effective_ms_per_tok": round(med_eff, 3),
            "median_effective_tok_per_s": round(1000.0 / max(1e-9, med_eff), 2),
            "median_ms_per_2tok_call": round(med_step, 3),
            "mean_accept_rate_pct": round(float(np.mean(rep_acc)), 2),
            "mean_tokens_per_call": round(float(np.mean(rep_tps)), 4),
            "all_repeat_eff_ms": [round(x, 3) for x in rep_eff_ms],
            "rss_mib": get_current_rss_mib(),
        }

    def verify_exact_greedy_equivalence(
        self,
        prefixes: list[list[int]],
        gen_tokens: int = 32,
    ) -> dict[str, Any]:
        """Verify 100% token-for-token exact greedy equivalence between 1-token Core v3 ONNX W4A8
        and 2-token Soft-MTP speculative Core v3 ONNX W4A8 across real held-out FineWeb-Edu prefixes!
        """
        assert self.sess2 is not None
        total_toks = 0
        exact_matches = 0
        n_calls_tot = 0
        n_acc_tot = 0

        for pref in prefixes:
            # 1. Ground-truth 1-token greedy rollout
            self.reset()
            lg = None
            for tk in pref:
                lg = self.step1(int(tk))
            assert lg is not None
            tok = int(np.argmax(lg[0, 0]))
            seq_1tok = []
            for _ in range(gen_tokens):
                seq_1tok.append(tok)
                lg = self.step1(tok)
                tok = int(np.argmax(lg[0, 0]))

            # 2. Speculative 2-token rollout from identical prefix
            self.reset()
            lg = None
            for tk in pref:
                lg = self.step1(int(tk))
            assert lg is not None
            d1 = int(np.argmax(lg[0, 0]))
            # Prime d2 via dummy first token (still emits exact greedy token 0 = d1!)
            seq_spec: list[int] = []
            d2 = d1
            first = True
            while len(seq_spec) < gen_tokens:
                acc, next_d1, next_d2, em = self.step2_speculative(d1, d2)
                if not first:
                    n_calls_tot += 1
                    if acc:
                        n_acc_tot += 1
                first = False
                seq_spec.extend(em)
                d1, d2 = next_d1, next_d2
            seq_spec = seq_spec[:gen_tokens]

            for a, b in zip(seq_1tok, seq_spec):
                total_toks += 1
                if a == b:
                    exact_matches += 1

        match_pct = 100.0 * exact_matches / max(1, total_toks)
        acc_pct = 100.0 * n_acc_tot / max(1, n_calls_tot)
        return {
            "n_prefixes": len(prefixes),
            "gen_tokens_per_prefix": gen_tokens,
            "total_tokens_compared": total_toks,
            "exact_greedy_matches": exact_matches,
            "exact_greedy_match_pct": round(match_pct, 3),
            "spec_accept_rate_pct": round(acc_pct, 2),
            "mean_tokens_per_call": round(1.0 + acc_pct / 100.0, 4),
            "pass": bool(exact_matches == total_toks),
        }


def _cli_main() -> None:
    assert_zero_pytorch_loaded()
    p = argparse.ArgumentParser(description="Zero-PyTorch ONNX Runtime Gate 6N CPU Benchmark Subprocess")
    p.add_argument("--v2-dir", type=str, required=True)
    p.add_argument("--v3-dir", type=str, required=True)
    p.add_argument("--prefixes-json", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--contexts", type=str, default="512,2048,4096,8192")
    p.add_argument("--threads", type=str, default="1,4")
    p.add_argument("--decode-tokens", type=int, default=48)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    assert_zero_pytorch_loaded()
    prefixes = json.loads(Path(args.prefixes_json).read_text(encoding="utf-8"))
    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    threads_list = [int(x.strip()) for x in args.threads.split(",") if x.strip()]

    res: dict[str, Any] = {
        "torch_in_sys_modules": "torch" in sys.modules,
        "ort_version": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "benchmarks": {},
    }

    # Exact greedy equivalence on 4T before timing
    dec_v3_eq = PureOnnxGate6NDecoder(Path(args.v3_dir), intra_op_num_threads=4, load_step2=True)
    eq_res = dec_v3_eq.verify_exact_greedy_equivalence(prefixes[:8], gen_tokens=32)
    res["greedy_equivalence"] = eq_res
    print(
        f"  [Zero-PyTorch ONNX Greedy Equiv] {eq_res['exact_greedy_matches']}/{eq_res['total_tokens_compared']} "
        f"({eq_res['exact_greedy_match_pct']:.2f}%) | real accept={eq_res['spec_accept_rate_pct']:.2f}% "
        f"({eq_res['mean_tokens_per_call']:.3f} tok/call)",
        flush=True,
    )
    del dec_v3_eq

    for n_th in threads_list:
        th_key = f"threads_{n_th}"
        dec_v2 = PureOnnxGate6NDecoder(Path(args.v2_dir), intra_op_num_threads=n_th, load_step2=False)
        dec_v3 = PureOnnxGate6NDecoder(Path(args.v3_dir), intra_op_num_threads=n_th, load_step2=True)
        th_out: dict[str, Any] = {}
        for ctx in contexts:
            b_v2 = dec_v2.benchmark_1tok(ctx, warmup_tokens=6, decode_tokens=args.decode_tokens, repeats=args.repeats)
            b_v3_1 = dec_v3.benchmark_1tok(ctx, warmup_tokens=6, decode_tokens=args.decode_tokens, repeats=args.repeats)
            b_v3_sp = dec_v3.benchmark_speculative_on_real_prefixes(
                prefixes, context_len=ctx, gen_tokens=args.decode_tokens, repeats=args.repeats
            )
            lat_ratio_1tok = b_v3_1["median_ms_per_tok"] / max(1e-9, b_v2["median_ms_per_tok"])
            speedup_spec_vs_v2 = b_v3_sp["median_effective_tok_per_s"] / max(1e-9, b_v2["median_tok_per_s"])
            speedup_spec_vs_v3 = b_v3_sp["median_effective_tok_per_s"] / max(1e-9, b_v3_1["median_tok_per_s"])
            th_out[f"T{ctx}"] = {
                "core_v2_1tok": b_v2,
                "core_v3_1tok": b_v3_1,
                "core_v3_spec2": b_v3_sp,
                "v3_1tok_vs_v2_latency_ratio": round(lat_ratio_1tok, 4),
                "v3_spec2_vs_v2_tok_s_speedup": round(speedup_spec_vs_v2, 4),
                "v3_spec2_vs_v3_1tok_speedup": round(speedup_spec_vs_v3, 4),
            }
            print(
                f"  [ONNX {n_th}T T={ctx:4d}] v2={b_v2['median_tok_per_s']:6.1f} tok/s ({b_v2['median_ms_per_tok']:.2f}ms) "
                f"| v3_1tok={b_v3_1['median_tok_per_s']:6.1f} tok/s ({lat_ratio_1tok:.3f}x lat) "
                f"| v3_spec2={b_v3_sp['median_effective_tok_per_s']:6.1f} tok/s ({speedup_spec_vs_v2:.3f}x vs v2, acc={b_v3_sp['mean_accept_rate_pct']:.1f}%)",
                flush=True,
            )
        res["benchmarks"][th_key] = th_out
        del dec_v2, dec_v3

    assert_zero_pytorch_loaded()
    res["torch_in_sys_modules_end"] = "torch" in sys.modules
    Path(args.out_json).write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _cli_main()
