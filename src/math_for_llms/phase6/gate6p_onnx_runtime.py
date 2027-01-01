"""Zero-PyTorch Pure-NumPy + ONNX Runtime CPU Autoregressive & Speculative `B=1` Decode Engine
for Phase 6 — Gate 6P Track 6P.1 **`6p_core_v4_gdn2`** (GDN-2 + SVFormer-KV + Canon + Soft-MTP).

STRICTLY ZERO PyTorch (`torch`) imports anywhere in this module!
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

from math_for_llms.phase6.gate6n_onnx_runtime import (
    PureNumpyInt4EngramStepBank,
    assert_zero_pytorch_loaded,
    get_current_rss_mib,
)


class PureOnnxGate6PDecoder:
    """Zero-PyTorch ONNX `MatMulNBits` W4A8 decoder for Core v4 (`GDN-2 + SVFormer-KV + Canon + Soft-MTP`)."""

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
        self.vocab_size: int = int(self.meta["vocab_size"])
        self.is_gdn2_layers: list[bool] = [bool(x) for x in self.meta["is_gdn2_layers"]]
        self.n_gdn2_layers: int = int(self.meta["n_gdn2_layers"])
        self.gdn2_heads: int = int(self.meta["gdn2_heads"])
        self.gdn2_head_dim: int = int(self.meta["gdn2_head_dim"])
        self.layer_windows: list[int] = [int(w) for w in self.meta["layer_windows"]]
        self.share_v_layers: list[bool] = [bool(x) for x in self.meta["share_v_layers"]]
        self.any_rope: bool = bool(self.meta.get("any_rope", False))
        self.conv_kernel: int = int(self.meta.get("conv_kernel", 4))
        self.conv_total_channels: int = int(self.meta.get("conv_total_channels", 0))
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

        # Global KV caches only (GDN-2 local layers allocate ZERO KV cache!)
        self.k_cache: list[list[np.ndarray] | None] = []
        self.v_cache: list[list[np.ndarray] | None] = []
        for li in range(self.layers):
            if self.is_gdn2_layers[li]:
                self.k_cache.append(None)
                self.v_cache.append(None)
            else:
                self.k_cache.append([np.zeros((self.max_context_cap, self.head_dim), dtype=self.kv_np_dtype) for _ in range(self.kv_heads)])
                if self.share_v_layers[li]:
                    self.v_cache.append(None)
                else:
                    self.v_cache.append([np.zeros((self.max_context_cap, self.head_dim), dtype=self.kv_np_dtype) for _ in range(self.kv_heads)])

        self.conv_bufs: dict[str, np.ndarray] = {}
        self.conv_state: np.ndarray | None = None
        self.gdn2_state: np.ndarray | None = None
        self.tok_hist: list[int] = []
        self.pos: int = 0
        self.reset()

    def reset(self) -> None:
        self.pos = 0
        for li in range(self.layers):
            if self.k_cache[li] is not None:
                for h in range(self.kv_heads):
                    self.k_cache[li][h].fill(0)
            if self.v_cache[li] is not None:
                for h in range(self.kv_heads):
                    self.v_cache[li][h].fill(0)
        if self.engram is not None:
            self.tok_hist = [self.engram.pad_id] * max(0, self.engram.max_n - 1)
            for lkey in self.engram_layers:
                self.conv_bufs[lkey] = np.zeros((self.engram_conv_kernel - 1, self.dim), dtype=np.float32)
        else:
            self.tok_hist = []
            self.conv_bufs = {}

        if self.conv_total_channels > 0:
            self.conv_state = np.zeros((self.conv_kernel - 1, self.conv_total_channels), dtype=np.float32)
        else:
            self.conv_state = None

        if self.n_gdn2_layers > 0:
            self.gdn2_state = np.zeros(
                (self.n_gdn2_layers, self.gdn2_heads, self.gdn2_head_dim, self.gdn2_head_dim),
                dtype=self.kv_np_dtype,
            )
        else:
            self.gdn2_state = None

    def seed_context_fast(self, context_len: int, seed: int = 202665) -> None:
        self.reset()
        rng = np.random.default_rng(seed)
        for li in range(self.layers):
            if self.k_cache[li] is not None:
                for h in range(self.kv_heads):
                    self.k_cache[li][h][:context_len] = (rng.standard_normal((context_len, self.head_dim)) * 0.125).astype(self.kv_np_dtype)
                    if self.v_cache[li] is not None:
                        self.v_cache[li][h][:context_len] = (rng.standard_normal((context_len, self.head_dim)) * 0.125).astype(self.kv_np_dtype)
        if self.engram is not None:
            self.tok_hist = [int(rng.integers(1, self.vocab_size)) for _ in range(max(0, self.engram.max_n - 1))]
            for lkey in self.engram_layers:
                self.conv_bufs[lkey] = (rng.standard_normal((self.engram_conv_kernel - 1, self.dim)) * 0.05).astype(np.float32)
        if self.conv_state is not None:
            self.conv_state = (rng.standard_normal(self.conv_state.shape) * 0.05).astype(np.float32)
        if self.gdn2_state is not None:
            self.gdn2_state = (rng.standard_normal(self.gdn2_state.shape) * 0.05).astype(self.kv_np_dtype)
        self.pos = int(context_len)

    def _append_kv(self, li: int, nk: np.ndarray, nv: np.ndarray | None, n_toks: int) -> None:
        p0 = self.pos
        assert self.k_cache[li] is not None
        for h in range(self.kv_heads):
            self.k_cache[li][h][p0 : p0 + n_toks] = nk[h, :n_toks] if nk.ndim == 3 else nk[h]
            if self.v_cache[li] is not None and nv is not None:
                self.v_cache[li][h][p0 : p0 + n_toks] = nv[h, :n_toks] if nv.ndim == 3 else nv[h]

    def step1(self, token_id: int) -> np.ndarray:
        pos = self.pos
        feeds: dict[str, np.ndarray] = {
            "token_id": np.array([[int(token_id)]], dtype=np.int64),
        }
        if self.any_rope:
            feeds["pos"] = np.array([pos], dtype=np.int64)
        if self.engram is not None:
            win = self.tok_hist + [int(token_id)]
            eng_d = self.engram.lookup_step(win)
            if self.engram.max_n > 1:
                self.tok_hist = win[1:]
            for lkey in self.engram_layers:
                feeds[f"engram_L{lkey}"] = eng_d[lkey]
                feeds[f"conv_buf_L{lkey}"] = self.conv_bufs[lkey]

        if self.conv_state is not None:
            feeds["conv_state"] = self.conv_state
        if self.gdn2_state is not None:
            feeds["gdn2_state"] = self.gdn2_state

        for li in range(self.layers):
            if self.is_gdn2_layers[li]:
                continue
            assert self.k_cache[li] is not None
            for h in range(self.kv_heads):
                feeds[f"past_k_{li}_h{h}"] = self.k_cache[li][h][:pos]
                if self.v_cache[li] is not None:
                    feeds[f"past_v_{li}_h{h}"] = self.v_cache[li][h][:pos]

        outs = self.sess1.run(self.out1_names, feeds)
        out_map = dict(zip(self.out1_names, outs))
        logits = out_map["logits"]

        for li in range(self.layers):
            if self.is_gdn2_layers[li]:
                continue
            self._append_kv(li, out_map[f"new_k_{li}"], out_map.get(f"new_v_{li}"), n_toks=1)
        for lkey in self.engram_layers:
            self.conv_bufs[lkey] = out_map[f"new_conv_buf_L{lkey}"]
        if self.conv_state is not None:
            self.conv_state = out_map["new_conv_state"]
        if self.gdn2_state is not None:
            self.gdn2_state = out_map["new_gdn2_state"]

        self.pos = pos + 1
        return logits

    def step2_speculative(self, d1: int, d2: int) -> tuple[bool, int, int, list[int]]:
        assert self.sess2 is not None
        pos = self.pos
        feeds: dict[str, np.ndarray] = {
            "token_ids": np.array([[int(d1), int(d2)]], dtype=np.int64),
        }
        if self.any_rope:
            feeds["pos2"] = np.array([pos, pos + 1], dtype=np.int64)
        old_hist = list(self.tok_hist)
        if self.engram is not None:
            eng2 = self.engram.lookup_step2(old_hist, d1, d2)
            for lkey in self.engram_layers:
                feeds[f"engram_L{lkey}"] = eng2[lkey]
                feeds[f"conv_buf_L{lkey}"] = self.conv_bufs[lkey]

        if self.conv_state is not None:
            feeds["conv_state"] = self.conv_state
        if self.gdn2_state is not None:
            feeds["gdn2_state"] = self.gdn2_state

        for li in range(self.layers):
            if self.is_gdn2_layers[li]:
                continue
            assert self.k_cache[li] is not None
            for h in range(self.kv_heads):
                feeds[f"past_k_{li}_h{h}"] = self.k_cache[li][h][:pos]
                if self.v_cache[li] is not None:
                    feeds[f"past_v_{li}_h{h}"] = self.v_cache[li][h][:pos]

        outs = self.sess2.run(self.out2_names, feeds)
        out_map = dict(zip(self.out2_names, outs))

        accepted = bool(out_map["accepted"].item())
        next_d1 = int(out_map["next_d1"].item())
        next_d2 = int(out_map["next_d2"].item())
        n_commit = 2 if accepted else 1

        for li in range(self.layers):
            if self.is_gdn2_layers[li]:
                continue
            self._append_kv(li, out_map[f"new_k_{li}"], out_map.get(f"new_v_{li}"), n_toks=n_commit)

        for lkey in self.engram_layers:
            self.conv_bufs[lkey] = out_map[f"new_conv_buf_L{lkey}"]
        if self.conv_state is not None:
            self.conv_state = out_map["new_conv_state"]
        if self.gdn2_state is not None:
            self.gdn2_state = out_map["new_gdn2_state"]

        if self.engram is not None and self.engram.max_n > 1:
            if accepted:
                self.tok_hist = (old_hist + [int(d1), int(d2)])[-(self.engram.max_n - 1) :]
            else:
                self.tok_hist = (old_hist + [int(d1)])[-(self.engram.max_n - 1) :]

        self.pos = pos + n_commit
        emitted = [int(d1), int(d2)] if accepted else [int(d1)]
        return accepted, next_d1, next_d2, emitted

    def verify_exact_greedy_equivalence(
        self,
        prefixes: list[list[int]],
        gen_tokens: int = 32,
    ) -> dict[str, Any]:
        assert self.sess2 is not None
        total_toks = matched_toks = exact_seqs = total_calls = total_acc = 0
        for pref in prefixes:
            self.reset()
            lg = None
            for tk in pref:
                lg = self.step1(int(tk))
            assert lg is not None
            cur = int(np.argmax(lg[0, 0]))
            seq_1tok: list[int] = [cur]
            for _ in range(gen_tokens - 1):
                lg = self.step1(cur)
                cur = int(np.argmax(lg[0, 0]))
                seq_1tok.append(cur)

            self.reset()
            lg = None
            for tk in pref:
                lg = self.step1(int(tk))
            assert lg is not None
            d1 = int(np.argmax(lg[0, 0]))
            seq_spec: list[int] = []
            # Bootstrap draft2 using a single dummy step2 call where d2=d1 (guaranteed mismatch if d2!=v1, still commits d1 cleanly!)
            acc0, nd1, nd2, em0 = self.step2_speculative(d1, d1)
            seq_spec.extend(em0)
            total_calls += 1
            if acc0:
                total_acc += 1
            d1, d2 = nd1, nd2
            while len(seq_spec) < gen_tokens:
                acc, d1, d2, em = self.step2_speculative(d1, d2)
                seq_spec.extend(em)
                total_calls += 1
                if acc:
                    total_acc += 1
            seq_spec = seq_spec[:gen_tokens]
            eq = sum(int(a == b) for a, b in zip(seq_1tok, seq_spec))
            matched_toks += eq
            total_toks += gen_tokens
            if eq == gen_tokens:
                exact_seqs += 1

        pct = 100.0 * matched_toks / max(1, total_toks)
        return {
            "n_prefixes": len(prefixes),
            "gen_tokens_per_prefix": int(gen_tokens),
            "total_tokens_compared": int(total_toks),
            "exact_greedy_match_tokens": int(matched_toks),
            "exact_greedy_match_pct": round(pct, 2),
            "exact_match_sequences": f"{exact_seqs}/{len(prefixes)}",
            "mean_spec_accept_pct": round(100.0 * total_acc / max(1, total_calls), 2),
            "pass": bool(matched_toks == total_toks),
        }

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
            rep_ms.append((time.perf_counter() - t0) * 1000.0 / decode_tokens)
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
        assert self.sess2 is not None
        rep_eff_ms: list[float] = []
        rep_step_ms: list[float] = []
        rep_acc: list[float] = []
        rep_tps: list[float] = []

        for r in range(repeats):
            pref = prefixes[r % len(prefixes)]
            pref_tail = pref[-min(len(pref), 32) :]
            seed_len = max(0, context_len - len(pref_tail))
            if seed_len > 0:
                self.seed_context_fast(seed_len, seed=202685 + r * 17)
            else:
                self.reset()
            lg = None
            for tk in pref_tail:
                lg = self.step1(int(tk))
            assert lg is not None
            d1 = int(np.argmax(lg[0, 0]))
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
            "mean_accept_rate_pct": round(float(statistics.mean(rep_acc)), 2),
            "mean_tokens_per_call": round(float(statistics.mean(rep_tps)), 4),
            "all_repeat_eff_ms": [round(x, 3) for x in rep_eff_ms],
            "rss_mib": get_current_rss_mib(),
        }


def _main() -> None:
    assert_zero_pytorch_loaded()
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", type=Path, required=True)
    ap.add_argument("--prefixes-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--contexts", type=str, default="512,2048,4096,8192")
    ap.add_argument("--threads", type=str, default="1,4")
    ap.add_argument("--decode-tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    prefixes: list[list[int]] = json.loads(args.prefixes_json.read_text(encoding="utf-8"))
    contexts = [int(x) for x in args.contexts.split(",")]
    threads = [int(x) for x in args.threads.split(",")]

    result: dict[str, Any] = {
        "torch_in_sys_modules": "torch" in sys.modules,
        "ort_version": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "benchmarks": {},
    }

    for nt in threads:
        dec = PureOnnxGate6PDecoder(args.v4_dir, intra_op_num_threads=nt, load_step2=True)
        t_rec: dict[str, Any] = {}
        for ctx in contexts:
            b1 = dec.benchmark_1tok(ctx, decode_tokens=args.decode_tokens, repeats=args.repeats)
            b2 = dec.benchmark_speculative_on_real_prefixes(prefixes, ctx, gen_tokens=args.decode_tokens, repeats=args.repeats)
            t_rec[f"T{ctx}"] = {
                "core_v4_1tok": b1,
                "core_v4_spec2": b2,
                "v4_spec2_vs_v4_1tok_speedup": round(b1["median_ms_per_tok"] / max(1e-9, b2["median_effective_ms_per_tok"]), 4),
            }
            print(
                f"  [Zero-PyTorch ONNX Core v4 | {nt}T @ T={ctx:4d}] "
                f"1tok={b1['median_tok_per_s']:6.1f} tok/s ({b1['median_ms_per_tok']:.3f} ms) | "
                f"spec2={b2['median_effective_tok_per_s']:6.1f} tok/s ({b2['median_effective_ms_per_tok']:.3f} ms, acc={b2['mean_accept_rate_pct']:.1f}%)",
                flush=True,
            )
        result["benchmarks"][f"threads_{nt}"] = t_rec
        if nt == max(threads):
            eq = dec.verify_exact_greedy_equivalence(prefixes[:8], gen_tokens=32)
            result["greedy_equivalence_w4a8"] = eq
            print(f"  [Zero-PyTorch ONNX W4A8 Greedy Equiv] {eq}", flush=True)
        del dec

    assert_zero_pytorch_loaded()
    result["torch_in_sys_modules_end"] = "torch" in sys.modules
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    _main()
