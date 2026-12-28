"""Zero-PyTorch Pure-NumPy + ONNX Runtime CPU Rescorer Engine (Phase 5 — Gate 5Q Track 5Q.1).

Strictly ZERO PyTorch (`torch`) imports anywhere in this module!
Runs the `5p_ptbr_15m_100mtok` (or `5q_ptbr_28m_100mtok`) PT-BR neural rescorer entirely in:
  1. Pure NumPy bit-packed INT4 HostRAM Engram lookup (`rescorer_engram_int4.bin`, exact `4.500 MiB`),
     computing vectorized overflow-free 31-bit causal N-gram hashes + 4-bit nibble unpack + FP16 scale dequant.
  2. Real `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` executing the
     weight-folded `MatMulNBits` W4A8 ONNX backbone (`rescorer_backbone_w4a8.onnx`).
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import sentencepiece as spm


def assert_zero_pytorch_loaded() -> None:
    if "torch" in sys.modules:
        raise RuntimeError("PyTorch (`torch`) must NOT be imported in zero-PyTorch ONNX runtime mode!")


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log_softmax along the last axis in FP32."""
    m = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


class PureNumpyInt4EngramBank:
    """Pure-NumPy bit-packed INT4 HostRAM Engram table reader (exact 4.500 MiB for 262k x 32)."""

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

        # Zero-copy views into packed uint8 nibbles and float16 per-row scales
        self.q4_packed = np.frombuffer(raw, dtype=np.uint8, count=n_q_bytes, offset=0).reshape(
            self.total_rows, self.table_dim // 2
        )
        self.scales_f16 = np.frombuffer(raw, dtype=np.float16, count=self.total_rows, offset=n_q_bytes).reshape(
            self.total_rows, 1
        )

        # Pre-compute per-table specs for fast vectorized causal hashing
        self.specs: list[tuple[int, np.ndarray, int, int]] = []
        for slot_idx, spec in enumerate(self.meta["table_specs"]):
            order = int(spec["order"])
            mults = np.asarray(spec["mults"], dtype=np.int64)
            offset = int(spec["offset"])
            base = slot_idx * self.num_rows
            self.specs.append((order, mults, offset, base))

    def lookup_sequence(self, tokens: np.ndarray) -> dict[str, np.ndarray]:
        """Compute exact bit-identical causal Engram lookups for `tokens` (B, T) int64.

        Returns `{layer_key: float32[B, T, d_e]}` for each Engram layer (e.g., `"1"`, `"2"`).
        """
        tok = np.asarray(tokens, dtype=np.int64)
        B, T = tok.shape

        # Compute all M table flat row indices simultaneously -> shape (B, T, M)
        padded_max = np.pad(tok, ((0, 0), (self.max_n - 1, 0)), mode="constant", constant_values=self.pad_id)
        flat_idx = np.empty((B, T, self.total_tables), dtype=np.int64)

        for slot_idx, (order, mults, offset, base) in enumerate(self.specs):
            h = np.full((B, T), offset, dtype=np.int64)
            start_off = self.max_n - order
            for k in range(order):
                # k=0 is oldest (t - order + 1), k=order-1 is current (t)
                h += (padded_max[:, start_off + k : start_off + k + T] + 1) * int(mults[k])
            h &= 0x7FFFFFFF
            h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
            flat_idx[:, :, slot_idx] = ((h ^ (h >> 16)) % self.num_rows) + base

        # Single gather + 4-bit nibble unpack + FP16 scale dequantize
        idx_1d = flat_idx.reshape(-1)
        packed = self.q4_packed[idx_1d]  # (B*T*M, d_t//2) uint8
        scales = self.scales_f16[idx_1d].astype(np.float32)  # (B*T*M, 1)
        scales = np.maximum(scales, np.float32(1e-7))

        out_q = np.empty((idx_1d.size, self.table_dim), dtype=np.float32)
        out_q[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
        out_q[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        deq = (out_q * scales).reshape(B, T, len(self.layer_keys), self.d_e)

        return {
            lkey: np.ascontiguousarray(deq[:, :, li, :], dtype=np.float32)
            for li, lkey in enumerate(self.layer_keys)
        }


class PureOnnxPTBRRescorer:
    """Zero-PyTorch ONNX Runtime CPU + Pure-NumPy Bit-Packed INT4 Engram PT-BR Rescorer."""

    def __init__(
        self,
        bundle_dir: Path,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        onnx_filename: str = "rescorer_backbone_w4a8.onnx",
    ):
        self.bundle_dir = Path(bundle_dir)
        self.onnx_path = self.bundle_dir / onnx_filename
        self.engram_bin_path = self.bundle_dir / "rescorer_engram_int4.bin"
        self.engram_meta_path = self.bundle_dir / "rescorer_engram_meta.json"

        self.engram = PureNumpyInt4EngramBank(self.engram_bin_path, self.engram_meta_path)

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_num_threads)
        so.inter_op_num_threads = int(inter_op_num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def forward_logits(self, tokens: np.ndarray) -> np.ndarray:
        """Run exact forward pass: NumPy INT4 Engram gather -> ORT CPU MatMulNBits W4A8 backbone."""
        tok_i64 = np.ascontiguousarray(tokens, dtype=np.int64)
        eng_dict = self.engram.lookup_sequence(tok_i64)
        feeds: dict[str, np.ndarray] = {"tokens": tok_i64}
        for lkey in self.engram.layer_keys:
            feeds[f"engram_L{lkey}"] = eng_dict[lkey]
        return self.session.run(self.output_names, feeds)[0]

    def score_encoded_batch(self, seqs: list[list[int]], pad_id: int) -> list[float]:
        """Compute exact total natural-log probability `sum log P(y_t | y_<t)` for a batch of encoded sequences."""
        B = len(seqs)
        max_len = max(len(s) for s in seqs)
        x_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
        y_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
        m_np = np.zeros((B, max_len - 1), dtype=np.float32)
        for bi, s in enumerate(seqs):
            L = len(s) - 1
            x_np[bi, :L] = s[:-1]
            y_np[bi, :L] = s[1:]
            m_np[bi, :L] = 1.0

        logits = self.forward_logits(x_np)  # (B, max_len - 1, V)
        logp = _log_softmax_np(logits.astype(np.float32))
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(max_len - 1)[None, :]
        tok_lp = logp[b_idx, t_idx, y_np] * m_np
        return [float(v) for v in tok_lp.sum(axis=-1)]

    def score_texts(
        self,
        texts: list[str],
        sp: spm.SentencePieceProcessor,
        batch_size: int = 32,
    ) -> list[float]:
        """Score arbitrary list of PT-BR strings via length-sorted batching (causal -> 0 padding leak)."""
        bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()
        encoded = [[bos_id] + sp.encode(txt or "", out_type=int) + [eos_id] for txt in texts]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        scores_out = [0.0] * len(encoded)

        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            seqs = [encoded[i] for i in idxs]
            batch_sc = self.score_encoded_batch(seqs, pad_id=pad_id)
            for i_orig, lp in zip(idxs, batch_sc):
                scores_out[i_orig] = lp
        return scores_out

    def benchmark_nbest_latency(
        self,
        nbests: list[list[dict[str, Any]]],
        sp: spm.SentencePieceProcessor,
        n_utts: int = 50,
        warmup: int = 5,
    ) -> dict[str, Any]:
        """Measure real end-to-end CPU latency (ms / 8-hyp utterance): SP encode + NumPy INT4 Engram + ORT CPU."""
        bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()
        utts = [nb for nb in nbests if len(nb) == 8][:n_utts]
        assert len(utts) >= 20, f"Not enough 8-hyp utterances: {len(utts)}"

        def _score_one_utt(nb: list[dict[str, Any]]) -> tuple[float, float, float]:
            t0 = time.perf_counter()
            seqs = [[bos_id] + sp.encode(h["text"] or "", out_type=int) + [eos_id] for h in nb]
            max_len = max(len(s) for s in seqs)
            B = len(seqs)
            x_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
            y_np = np.full((B, max_len - 1), pad_id, dtype=np.int64)
            m_np = np.zeros((B, max_len - 1), dtype=np.float32)
            for bi, s in enumerate(seqs):
                L = len(s) - 1
                x_np[bi, :L] = s[:-1]
                y_np[bi, :L] = s[1:]
                m_np[bi, :L] = 1.0
            t1 = time.perf_counter()
            eng_dict = self.engram.lookup_sequence(x_np)
            t2 = time.perf_counter()
            feeds = {"tokens": x_np}
            for lkey in self.engram.layer_keys:
                feeds[f"engram_L{lkey}"] = eng_dict[lkey]
            logits = self.session.run(self.output_names, feeds)[0]
            logp = _log_softmax_np(logits.astype(np.float32))
            _ = (logp[np.arange(B)[:, None], np.arange(max_len - 1)[None, :], y_np] * m_np).sum(axis=-1)
            t3 = time.perf_counter()
            return (t3 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

        for nb in utts[:warmup]:
            _score_one_utt(nb)

        tot_ms, eng_ms, ort_ms = [], [], []
        seq_lens = []
        for nb in utts:
            t_tot, t_eng, t_ort = _score_one_utt(nb)
            tot_ms.append(t_tot)
            eng_ms.append(t_eng)
            ort_ms.append(t_ort)
            seq_lens.append(max(len(sp.encode(h["text"] or "", out_type=int)) + 2 for h in nb))

        return {
            "n_utts": len(utts),
            "hyps_per_utt": 8,
            "mean_max_seq_len": round(float(np.mean(seq_lens)), 1),
            "median_ms_per_8hyp_utt": round(float(statistics.median(tot_ms)), 3),
            "mean_ms_per_8hyp_utt": round(float(np.mean(tot_ms)), 3),
            "p90_ms_per_8hyp_utt": round(float(np.percentile(tot_ms, 90)), 3),
            "p95_ms_per_8hyp_utt": round(float(np.percentile(tot_ms, 95)), 3),
            "median_engram_numpy_ms": round(float(statistics.median(eng_ms)), 3),
            "median_ort_backbone_ms": round(float(statistics.median(ort_ms)), 3),
        }
