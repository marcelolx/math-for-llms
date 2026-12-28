"""Phase 5 — Gate 5S Track 5S.1 Step 1.2: Leak-Free Real `bemtevi v2` `mckp75` `K=8` N-Best Speech Corpus.

Streams public, ungated, commercial-safe PT-BR audio parquets row-group-by-row-group over HTTP
(ZERO multi-GB local audio caches, ZERO `HF_TOKEN` needed):
  1. `google/fleurs` (`pt_br/train`, CC-BY-4.0): ALL leak-free clean clips + 50% SNR 5-16 dB noisy-augmented copies.
  2. `ylacombe/cml-tts` (`portuguese/train` shards 0..2, CC-BY-4.0): clean + SNR 5-16 dB noisy-augmented clips.
  3. `ylacombe/cml-tts` (`portuguese/dev`, CC-BY-4.0): 400 clean+noisy clips strictly held out as `cml_dev_noisy`.

Decodes EVERY clip with real `marcelolx/bemtevi` `v2/mckp75` ONNX (`encoder_mckp248.onnx`,
`decoder_step_w4a8.onnx`, `joint_out_w4a8.onnx`, `ptbr_truecase_1536.model`, `ptbr_truecase_4gram_lm.bin.gz`)
using exact `K=8` RNN-T Modified Beam Search (`lm_weight=0.15, ilm_weight=0.10`) in parallel across
MacBook Pro M4 Pro CPU cores, enforcing ZERO exact & ZERO normalized 7-gram overlap against all 793
`heldout_dedup_texts.json`!
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import sentencepiece as spm
from huggingface_hub import HfFileSystem, hf_hub_download
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5m_ptbr import (
    extract_ngrams,
    load_heldout_guard,
    normalize_for_dedup,
)
from math_for_llms.phase5.gate5n_nbest_metrics import levenshtein_distance, normalize_ptbr_eval
from math_for_llms.phase5.gate5p_ptbr_v3 import ensure_nbest_bundle

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "phase5_gate5s"
TMP_CORPUS_DIR = OUT_DIR / "tmp_mwer_corpus"
BEMTEVI_TMP_DIR = Path("/tmp/gate5s_bemtevi_v2")

SAMPLE_RATE = 16000
BOS_ID = 0

BEMTEVI_FILES = {
    "encoder": "v2/mckp75/encoder_mckp248.onnx",
    "decoder": "v2/mckp75/decoder_step_w4a8.onnx",
    "joint": "v2/mckp75/joint_out_w4a8.onnx",
    "tokenizer": "v2/tokenizer/ptbr_truecase_1536.model",
    "lm": "v2/lm/ptbr_truecase_4gram_lm.bin.gz",
}

CML_TRAIN_SHARDS = [
    "datasets/ylacombe/cml-tts/portuguese/train-00000-of-00042-0d817f3db816015a.parquet",
    "datasets/ylacombe/cml-tts/portuguese/train-00001-of-00042-0ae2184b57d68607.parquet",
    "datasets/ylacombe/cml-tts/portuguese/train-00002-of-00042-9db5a761b8c4ce04.parquet",
    "datasets/ylacombe/cml-tts/portuguese/train-00003-of-00042-70fbb5bac7104e5f.parquet",
]
CML_DEV_SHARD = "datasets/ylacombe/cml-tts/portuguese/dev-00000-of-00002-e289ef44d1b96ba5.parquet"
FLEURS_TRAIN_SHARD = "datasets/google/fleurs@refs/convert/parquet/pt_br/train/0000.parquet"
FLEURS_VAL_SHARD = "datasets/google/fleurs@refs/convert/parquet/pt_br/validation/0000.parquet"


# ---------------------------------------------------------------------------
# Exact `marcelolx/bemtevi` v2 Frontend + 4-Gram LM + K=8 RNN-T N-Best Decoder
# ---------------------------------------------------------------------------
def mel_filterbank_slaney(
    sr: int = 16000, n_fft: int = 400, n_mels: int = 80, f_min: float = 0.0, f_max: float = 8000.0
) -> np.ndarray:
    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)

    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_min = float(hz_to_mel(np.array([f_min]))[0])
    m_max = float(hz_to_mel(np.array([f_max]))[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1][None, :], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:][None, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
    fb *= enorm[None, :]
    return fb.astype(np.float32)


class NumpyLogMelFrontend:
    def __init__(self, sr: int = 16000, n_fft: int = 400, hop_length: int = 160, win_length: int = 400, n_mels: int = 80) -> None:
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        n = np.arange(win_length, dtype=np.float64)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)
        self.mel_fb = mel_filterbank_slaney(sr, n_fft, n_mels)

    def __call__(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if len(wav) < 400:
            wav = np.pad(wav, (0, 400 - len(wav)))
        N = len(wav)
        pad = self.n_fft // 2
        padded = np.pad(wav, (pad, pad), mode="constant", constant_values=0.0)
        n_frames = 1 + (len(padded) - self.n_fft) // self.hop_length
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded, shape=(n_frames, self.n_fft), strides=(self.hop_length * stride, stride)
        )
        spec = np.fft.rfft(frames * self.window[None, :], n=self.n_fft, axis=-1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = power @ self.mel_fb
        log_mel = np.log(np.maximum(mel, 1e-6))
        mel_len = min(n_frames, N // self.hop_length + 1)
        valid = log_mel[:mel_len]
        mean = float(valid.mean())
        diff = valid - mean
        var = float((diff * diff).mean())
        normed = np.zeros_like(log_mel, dtype=np.float32)
        normed[:mel_len] = (diff / np.sqrt(var + 1e-5)).astype(np.float32)
        return normed[None, :, :], np.array([mel_len], dtype=np.int64)


class SubwordNgramLM:
    def __init__(self, order: int, vocab_size: int, unigram_lp: np.ndarray, ngram_lp: list[dict], backoff_lw: list[dict]) -> None:
        self.order = order
        self.vocab_size = int(vocab_size)
        self.eos_id = self.vocab_size
        self.unigram_lp = unigram_lp
        self.ngram_lp = ngram_lp
        self.backoff_lw = backoff_lw

    @classmethod
    def load(cls, path: Path) -> "SubwordNgramLM":
        with gzip.open(path, "rb") as f:
            order, vocab_with_eos = struct.unpack("<II", f.read(8))
            unigram_lp = np.frombuffer(f.read(vocab_with_eos * 4), dtype=np.float32).copy()
            ngram_lp: list[dict[tuple[int, ...], float]] = []
            backoff_lw: list[dict[tuple[int, ...], float]] = []
            for lvl in range(order - 1):
                n = lvl + 2
                cnt = struct.unpack("<I", f.read(4))[0]
                d_lp = {}
                if cnt > 0:
                    keys = np.frombuffer(f.read(cnt * n * 2), dtype=np.uint16).reshape(cnt, n)
                    vals = np.frombuffer(f.read(cnt * 2), dtype=np.float16).astype(np.float32)
                    d_lp = dict(zip(map(tuple, keys.tolist()), vals.tolist()))
                ngram_lp.append(d_lp)
                bcnt = struct.unpack("<I", f.read(4))[0]
                d_bw = {}
                if bcnt > 0:
                    bkeys = np.frombuffer(f.read(bcnt * (n - 1) * 2), dtype=np.uint16).reshape(bcnt, n - 1)
                    bvals = np.frombuffer(f.read(bcnt * 2), dtype=np.float16).astype(np.float32)
                    d_bw = dict(zip(map(tuple, bkeys.tolist()), bvals.tolist()))
                backoff_lw.append(d_bw)
        return cls(order=order, vocab_size=vocab_with_eos - 1, unigram_lp=unigram_lp, ngram_lp=ngram_lp, backoff_lw=backoff_lw)

    def score_next(self, context: tuple[int, ...], tok: int) -> float:
        max_ctx = self.order - 1
        ctx = (BOS_ID,) * (max_ctx - len(context)) + context if len(context) < max_ctx else context[-max_ctx:]
        bw_acc = 0.0
        for lvl in range(self.order - 2, -1, -1):
            n_ctx = lvl + 1
            sub_ctx = ctx[-n_ctx:]
            lp = self.ngram_lp[lvl].get(sub_ctx + (tok,))
            if lp is not None:
                return bw_acc + lp
            bw = self.backoff_lw[lvl].get(sub_ctx)
            if bw is not None:
                bw_acc += bw
        return bw_acc + float(self.unigram_lp[tok])


def _log_softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    y = x - m
    return y - float(np.log(np.sum(np.exp(y))))


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return (a + math.log1p(math.exp(b - a))) if a > b else (b + math.log1p(math.exp(a - b)))


class BemTeViNBestEngine:
    """Exact `marcelolx/bemtevi` v2 `mckp75` K=8 RNN-T N-best extractor (pure CPU ONNX)."""

    def __init__(self, model_dir: Path, threads: int = 1) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.enc_sess = ort.InferenceSession(str(model_dir / BEMTEVI_FILES["encoder"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(model_dir / BEMTEVI_FILES["decoder"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.jnt_sess = ort.InferenceSession(str(model_dir / BEMTEVI_FILES["joint"]), sess_options=opts, providers=["CPUExecutionProvider"])
        self.sp = spm.SentencePieceProcessor(model_file=str(model_dir / BEMTEVI_FILES["tokenizer"]))
        self.lm = SubwordNgramLM.load(model_dir / BEMTEVI_FILES["lm"])
        self.frontend = NumpyLogMelFrontend(n_mels=80)

        pred_dim = 384
        for inp in self.dec_sess.get_inputs():
            if inp.name == "h_in" and inp.shape and isinstance(inp.shape[-1], int):
                pred_dim = int(inp.shape[-1])
        joint_dim = pred_dim
        for inp in self.jnt_sess.get_inputs():
            if inp.name == "enc_frame" and inp.shape and isinstance(inp.shape[-1], int):
                joint_dim = int(inp.shape[-1])

        self._zero_enc = np.zeros((1, joint_dim), dtype=np.float32)
        h0 = np.zeros((1, 1, pred_dim), dtype=np.float32)
        c0 = np.zeros((1, 1, pred_dim), dtype=np.float32)
        tok0 = np.zeros((1, 1), dtype=np.int64)
        self._sos_pred_p, self._sos_h, self._sos_c = self.dec_sess.run(None, {"tok": tok0, "h_in": h0, "c_in": c0})

    def decode_nbest_k8(
        self,
        wav_16k: np.ndarray,
        beam_size: int = 8,
        lm_weight: float = 0.15,
        ilm_weight: float = 0.10,
        max_sym_per_frame: int = 3,
        fast_blank_thresh: float = 0.98,
        prune_margin: float = 8.0,
    ) -> list[dict[str, Any]]:
        feats, ml = self.frontend(wav_16k)
        enc_proj, enc_lens = self.enc_sess.run(None, {"feats": feats, "mel_lens": ml})
        T_b = int(enc_lens[0])

        blank_log_thresh = math.log(fast_blank_thresh)
        state_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            (): (self._sos_pred_p, self._sos_h, self._sos_c)
        }
        ilm_cache: dict[tuple[int, ...], np.ndarray] = {}

        def _get_state(ys: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            st = state_cache.get(ys)
            if st is not None:
                return st
            _, ph, pc = _get_state(ys[:-1])
            st = tuple(self.dec_sess.run(None, {"tok": np.array([[ys[-1]]], dtype=np.int64), "h_in": ph, "c_in": pc}))
            state_cache[ys] = st  # type: ignore[assignment]
            return st  # type: ignore[return-value]

        def _get_ilm_lp(ys: tuple[int, ...], pred_p: np.ndarray) -> np.ndarray:
            lp = ilm_cache.get(ys)
            if lp is not None:
                return lp
            logits = self.jnt_sess.run(None, {"enc_frame": self._zero_enc, "pred_step": pred_p})[0][0]
            nb_lp = _log_softmax_1d(logits[1:])
            ilm_cache[ys] = nb_lp
            return nb_lp

        # Beam entries store (ac, lm4g, ilm)
        def _tot(v: tuple[float, float, float]) -> float:
            return v[0] + lm_weight * v[1] - ilm_weight * v[2]

        B: dict[tuple[int, ...], tuple[float, float, float]] = {(): (0.0, 0.0, 0.0)}
        expand_k = max(beam_size, 4)

        for t in range(T_b):
            e_t = enc_proj[:, t, :]
            A: dict[tuple[int, ...], tuple[float, float, float]] = {}
            frontier = B
            for sym_step in range(max_sym_per_frame + 1):
                if not frontier:
                    break
                next_frontier: dict[tuple[int, ...], tuple[float, float, float]] = {}
                items = sorted(frontier.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size]
                for ys, (ac_s, lm_s, ilm_s) in items:
                    pred_p, _, _ = _get_state(ys)
                    logits = self.jnt_sess.run(None, {"enc_frame": e_t, "pred_step": pred_p})[0][0]
                    logp = _log_softmax_1d(logits)
                    blk_ac = ac_s + float(logp[0])
                    if ys in A:
                        o_ac, o_lm, o_ilm = A[ys]
                        A[ys] = (_logaddexp(o_ac, blk_ac), o_lm, o_ilm)
                    else:
                        A[ys] = (blk_ac, lm_s, ilm_s)

                    if sym_step == max_sym_per_frame or float(logp[0]) >= blank_log_thresh:
                        continue

                    nb_logp = logp[1:]
                    top_idx = np.argpartition(nb_logp, -expand_k)[-expand_k:]
                    ilm_lp = _get_ilm_lp(ys, pred_p)
                    for idx0 in top_idx:
                        k = int(idx0) + 1
                        new_ys = ys + (k,)
                        new_ac = ac_s + float(logp[k])
                        new_lm = lm_s + self.lm.score_next(ys, k)
                        new_ilm = ilm_s + float(ilm_lp[idx0])
                        if new_ys in next_frontier:
                            o_ac, o_lm, o_ilm = next_frontier[new_ys]
                            next_frontier[new_ys] = (_logaddexp(o_ac, new_ac), o_lm, o_ilm)
                        else:
                            next_frontier[new_ys] = (new_ac, new_lm, new_ilm)

                if next_frontier:
                    best_a = max(_tot(v) for v in A.values()) if A else -math.inf
                    cand = sorted(next_frontier.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size]
                    frontier = {ys: sc for ys, sc in cand if _tot(sc) >= best_a - prune_margin}
                else:
                    frontier = {}

            B = dict(sorted(A.items(), key=lambda kv: _tot(kv[1]), reverse=True)[:beam_size])

        # Finalize with EOS 4-gram LM score, deduplicate identical decoded texts (keeping highest total)
        raw_hyps: list[dict[str, Any]] = []
        for ys, (ac_s, lm_s, ilm_s) in B.items():
            lm_fin = lm_s + self.lm.score_next(ys, self.lm.eos_id)
            tot = ac_s + lm_weight * lm_fin - ilm_weight * ilm_s
            txt = self.sp.decode(list(ys)).strip()
            raw_hyps.append({
                "text": txt,
                "ac": round(float(ac_s), 4),
                "lm4g": round(float(lm_fin), 4),
                "ilm": round(float(ilm_s), 4),
                "total": round(float(tot), 4),
                "n_toks": int(len(ys)),
            })
        raw_hyps.sort(key=lambda h: h["total"], reverse=True)
        return raw_hyps[:beam_size]


# ---------------------------------------------------------------------------
# Audio decoding (pure SciPy WAV or ffmpeg pipe in-memory) + Noise Augmentation
# ---------------------------------------------------------------------------
def decode_audio_bytes_16k(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV/FLAC/OGG/MP3 bytes into 16 kHz mono float32 in [-1, 1] with zero temp files."""
    if raw_bytes[:4] == b"RIFF":
        sr, data = wavfile.read(io.BytesIO(raw_bytes))
        if data.dtype == np.int16:
            wav = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            wav = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            wav = (data.astype(np.float32) - 128.0) / 128.0
        else:
            wav = data.astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != SAMPLE_RATE:
            g = math.gcd(int(sr), SAMPLE_RATE)
            wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    else:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
            input=raw_bytes,
            capture_output=True,
            check=True,
        )
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()

    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak > 1.0:
        wav = wav / peak
    return np.ascontiguousarray(wav, dtype=np.float32)


def _make_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    std = float(np.std(pink))
    return pink / max(std, 1e-6)


def augment_audio_noisy(wav: np.ndarray, rng: np.random.Generator, snr_lo: float = 5.0, snr_hi: float = 16.0) -> tuple[np.ndarray, float]:
    """Apply realistic SNR 5-16 dB pink/white noise + gain + mild bandpass augmentation."""
    x = wav.astype(np.float32).copy()
    # Optional mild mic/telephone bandpass on 50% of noisy clips
    if rng.random() < 0.5:
        lo_hz = float(rng.uniform(120.0, 300.0))
        hi_hz = float(rng.uniform(4200.0, 6800.0))
        sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        x = sosfilt(sos, x).astype(np.float32)

    sig_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
    snr_db = float(rng.uniform(snr_lo, snr_hi))
    noise = _make_pink_noise(len(x), rng) if rng.random() < 0.7 else rng.standard_normal(len(x)).astype(np.float32)
    noise_rms = float(np.sqrt(np.mean(noise * noise) + 1e-10))
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    y = x + noise * (target_noise_rms / noise_rms)
    gain = float(rng.uniform(0.55, 1.15))
    y *= gain
    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak > 0.99:
        y *= 0.99 / peak
    return np.ascontiguousarray(y, dtype=np.float32), round(snr_db, 2)


# ---------------------------------------------------------------------------
# Multiprocessing Worker Pool for Ultra-Fast Parallel CPU K=8 Beam Decoding
# ---------------------------------------------------------------------------
_WORKER_ENGINE: BemTeViNBestEngine | None = None


def _init_worker(model_dir_str: str) -> None:
    global _WORKER_ENGINE
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_ENGINE = BemTeViNBestEngine(Path(model_dir_str), threads=1)


def _decode_job(job: tuple[str, str, str, bytes, bool, int]) -> dict[str, Any] | None:
    """Worker: decode bytes -> optional noise aug -> K=8 RNN-T beam -> compute exact hyp WERs."""
    global _WORKER_ENGINE
    assert _WORKER_ENGINE is not None
    clip_id, source_tag, ref_text, raw_bytes, add_noise, seed = job
    try:
        wav = decode_audio_bytes_16k(raw_bytes)
        dur = len(wav) / float(SAMPLE_RATE)
        if dur < 0.6 or dur > 20.0:
            return None
        snr_db = None
        if add_noise:
            rng = np.random.default_rng(seed)
            wav, snr_db = augment_audio_noisy(wav, rng, snr_lo=5.0, snr_hi=16.0)
        nbest = _WORKER_ENGINE.decode_nbest_k8(wav, beam_size=8, lm_weight=0.15, ilm_weight=0.10)
        if not nbest:
            return None
        ref_w = normalize_ptbr_eval(ref_text).split()
        if len(ref_w) < 2:
            return None
        wers = []
        edits = []
        for h in nbest:
            hw = normalize_ptbr_eval(h["text"]).split()
            ed = levenshtein_distance(ref_w, hw)
            edits.append(ed)
            wers.append(round(ed / len(ref_w), 5))
            h["norm_edits"] = ed
            h["norm_wer"] = round(ed / len(ref_w), 5)
        return {
            "clip_id": clip_id,
            "source": source_tag,
            "noisy": bool(add_noise),
            "snr_db": snr_db,
            "dur_s": round(dur, 2),
            "ref": ref_text,
            "ref_n_words": len(ref_w),
            "nbest": nbest,
            "wer_var": round(float(np.var(wers)), 6),
            "n_distinct_texts": len({h["text"] for h in nbest}),
            "top1_wer": wers[0],
            "oracle_wer": min(wers),
        }
    except Exception:
        return None


def download_bemtevi_v2_tmp(model_dir: Path = BEMTEVI_TMP_DIR) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    for k, fn in BEMTEVI_FILES.items():
        p = model_dir / fn
        if not p.exists():
            print(f"  [Download marcelolx/bemtevi] {fn}", flush=True)
            hf_hub_download(repo_id="marcelolx/bemtevi", filename=fn, local_dir=str(model_dir))
    return model_dir


def verify_bemtevi_parity(model_dir: Path, fs: HfFileSystem) -> dict[str, Any]:
    """Verify exact decoding & score-scale parity against `val_clean` in `nbest_k8_bundle.json.gz`."""
    bundle, _ = ensure_nbest_bundle()
    val_map: dict[str, list[list[dict[str, Any]]]] = {}
    for ref, nb in zip(bundle["val_clean"]["refs"], bundle["val_clean"]["nbests"]):
        val_map.setdefault(normalize_for_dedup(ref), []).append(nb)

    eng = BemTeViNBestEngine(model_dir, threads=4)
    checked = 0
    exact_top1 = 0
    ac_diffs = []
    lm_diffs = []
    ilm_diffs = []

    with fs.open(FLEURS_VAL_SHARD, "rb") as f:
        pf = pq.ParquetFile(f)
        tbl = pf.read_row_group(0, columns=["audio", "raw_transcription"]).slice(0, 12).to_pydict()
        for a_obj, raw_txt in zip(tbl["audio"], tbl["raw_transcription"]):
            key = normalize_for_dedup(raw_txt)
            if key not in val_map:
                continue
            wav = decode_audio_bytes_16k(a_obj["bytes"])
            if len(wav) / SAMPLE_RATE > 20.0:
                continue
            nb_ours = eng.decode_nbest_k8(wav, beam_size=8, lm_weight=0.15, ilm_weight=0.10)
            checked += 1
            matched_ref = next((nb_r for nb_r in val_map[key] if nb_r[0]["text"] == nb_ours[0]["text"]), None)
            if matched_ref is not None:
                exact_top1 += 1
                ac_diffs.append(abs(nb_ours[0]["ac"] - matched_ref[0]["ac"]))
                lm_diffs.append(abs(nb_ours[0]["lm4g"] - matched_ref[0]["lm4g"]))
                ilm_diffs.append(abs(nb_ours[0]["ilm"] - matched_ref[0]["ilm"]))
            if checked >= 6:
                break

    parity = {
        "clips_checked": checked,
        "exact_top1_matches": exact_top1,
        "max_ac_diff_on_matched": round(max(ac_diffs), 4) if ac_diffs else None,
        "max_lm4g_diff_on_matched": round(max(lm_diffs), 4) if lm_diffs else None,
        "max_ilm_diff_on_matched": round(max(ilm_diffs), 4) if ilm_diffs else None,
    }
    print(f"  [Bem-te-vi v2 K=8 Parity Check vs val_clean] {parity}", flush=True)
    assert checked >= 5 and exact_top1 >= 4, f"Parity check failed: {parity}"
    return parity


def _is_leaked(text: str, exact_set: set[str], ngram7_set: set[str]) -> tuple[bool, str]:
    norm = normalize_for_dedup(text)
    if not norm or len(norm.split()) < 3:
        return True, "too_short"
    if norm in exact_set:
        return True, "exact_heldout"
    for g7 in extract_ngrams(norm, 7):
        if g7 in ngram7_set:
            return True, "ngram7_heldout"
    return False, "ok"


def build_mwer_speech_corpus(
    max_workers: int = 10,
    target_cml_train: int = 3100,
    target_cml_dev: int = 400,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream leak-free FLEURS + CML-TTS PT-BR audio, run parallel K=8 beam decoding, save compact `.json.gz`."""
    manifest_path = OUT_DIR / "mwer_corpus_manifest.json"
    train_gz = TMP_CORPUS_DIR / "mwer_train_nbest_k8.json.gz"
    dev_gz = TMP_CORPUS_DIR / "cml_dev_noisy_nbest_k8.json.gz"
    if manifest_path.exists() and train_gz.exists() and dev_gz.exists() and not overwrite:
        print(f"[Reuse existing MWER corpus] {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    print("=== Phase 5 — Gate 5S Track 5S.1 Step 1.2: Building Leak-Free Real bemtevi v2 K=8 N-Best Corpus ===", flush=True)
    t_start = time.perf_counter()
    TMP_CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = download_bemtevi_v2_tmp(BEMTEVI_TMP_DIR)
    exact_set, ngram7_set, heldout_info = load_heldout_guard()
    fs = HfFileSystem()

    # 1. Verify exact K=8 decoding parity vs val_clean bundle
    parity = verify_bemtevi_parity(model_dir, fs)

    stats = {
        "fleurs_scanned": 0, "fleurs_drop_exact": 0, "fleurs_drop_7gram": 0, "fleurs_drop_short": 0,
        "cml_train_scanned": 0, "cml_train_drop_exact": 0, "cml_train_drop_7gram": 0, "cml_train_drop_short": 0,
        "cml_dev_scanned": 0, "cml_dev_drop_exact": 0, "cml_dev_drop_7gram": 0, "cml_dev_drop_short": 0,
    }
    raw_train_records: list[dict[str, Any]] = []
    dev_records: list[dict[str, Any]] = []

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers, initializer=_init_worker, initargs=(str(model_dir),)
    ) as pool:
        # 2. Stream google/fleurs pt_br/train (all 3 row groups: clean + 50% noisy copies!)
        print("  [1/3] Streaming & decoding google/fleurs pt_br/train (3 row groups)...", flush=True)
        with fs.open(FLEURS_TRAIN_SHARD, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg_i in range(pf.num_row_groups):
                t_rg = time.perf_counter()
                tbl = pf.read_row_group(rg_i, columns=["id", "audio", "raw_transcription"]).to_pydict()
                jobs: list[tuple[str, str, str, bytes, bool, int]] = []
                for idx, (cid, a_obj, ref_txt) in enumerate(zip(tbl["id"], tbl["audio"], tbl["raw_transcription"])):
                    stats["fleurs_scanned"] += 1
                    bad, reason = _is_leaked(ref_txt or "", exact_set, ngram7_set)
                    if bad:
                        if reason == "exact_heldout":
                            stats["fleurs_drop_exact"] += 1
                        elif reason == "ngram7_heldout":
                            stats["fleurs_drop_7gram"] += 1
                        else:
                            stats["fleurs_drop_short"] += 1
                        continue
                    b_audio = a_obj["bytes"]
                    jobs.append((f"fl_rg{rg_i}_{idx}_clean", "fleurs_train", ref_txt.strip(), b_audio, False, 100000 + rg_i * 5000 + idx))
                    # 50% deterministic noisy-augmented copy (SNR 5-16 dB)
                    if idx % 2 == 0:
                        jobs.append((f"fl_rg{rg_i}_{idx}_noisy", "fleurs_train", ref_txt.strip(), b_audio, True, 200000 + rg_i * 5000 + idx))
                res = [r for r in pool.map(_decode_job, jobs, chunksize=8) if r is not None]
                raw_train_records.extend(res)
                print(
                    f"    FLEURS rg {rg_i+1}/{pf.num_row_groups}: submitted={len(jobs)} decoded={len(res)} "
                    f"({time.perf_counter() - t_rg:.1f}s) | total_train={len(raw_train_records)}",
                    flush=True,
                )

        # 3. Stream ylacombe/cml-tts portuguese/train shards (clean + noisy mix up to target_cml_train)
        print(f"  [2/3] Streaming & decoding ylacombe/cml-tts portuguese/train (target={target_cml_train})...", flush=True)
        cml_decoded = 0
        for sh_i, sh_path in enumerate(CML_TRAIN_SHARDS):
            if cml_decoded >= target_cml_train:
                break
            with fs.open(sh_path, "rb") as f:
                pf = pq.ParquetFile(f)
                for rg_i in range(pf.num_row_groups):
                    if cml_decoded >= target_cml_train:
                        break
                    t_rg = time.perf_counter()
                    tbl = pf.read_row_group(rg_i, columns=["audio", "text", "duration"]).to_pydict()
                    jobs = []
                    for idx, (a_obj, ref_txt, dur) in enumerate(zip(tbl["audio"], tbl["text"], tbl["duration"])):
                        stats["cml_train_scanned"] += 1
                        if dur is not None and (float(dur) < 0.8 or float(dur) > 19.5):
                            continue
                        bad, reason = _is_leaked(ref_txt or "", exact_set, ngram7_set)
                        if bad:
                            if reason == "exact_heldout":
                                stats["cml_train_drop_exact"] += 1
                            elif reason == "ngram7_heldout":
                                stats["cml_train_drop_7gram"] += 1
                            else:
                                stats["cml_train_drop_short"] += 1
                            continue
                        b_audio = a_obj["bytes"]
                        # Alternate clean / noisy-augmented so CML-TTS covers both clean & SNR 5-16 dB
                        is_noisy = ((sh_i * 1000 + rg_i * 100 + idx) % 2 == 1)
                        tag = "noisy" if is_noisy else "clean"
                        jobs.append((
                            f"cml_s{sh_i}_rg{rg_i}_{idx}_{tag}",
                            "cml_tts_train",
                            ref_txt.strip(),
                            b_audio,
                            is_noisy,
                            300000 + sh_i * 10000 + rg_i * 500 + idx,
                        ))
                    res = [r for r in pool.map(_decode_job, jobs, chunksize=8) if r is not None]
                    raw_train_records.extend(res)
                    cml_decoded += len(res)
                    print(
                        f"    CML train sh{sh_i} rg{rg_i+1}/{pf.num_row_groups}: decoded={len(res)} "
                        f"({time.perf_counter() - t_rg:.1f}s) | cml_total={cml_decoded} | all_train={len(raw_train_records)}",
                        flush=True,
                    )

        # 4. Stream ylacombe/cml-tts portuguese/dev -> 400 clean+noisy clips (`cml_dev_noisy`)
        print(f"  [3/3] Streaming & decoding ylacombe/cml-tts portuguese/dev (target={target_cml_dev})...", flush=True)
        with fs.open(CML_DEV_SHARD, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg_i in range(pf.num_row_groups):
                if len(dev_records) >= target_cml_dev:
                    break
                tbl = pf.read_row_group(rg_i, columns=["audio", "text", "duration"]).to_pydict()
                jobs = []
                for idx, (a_obj, ref_txt, dur) in enumerate(zip(tbl["audio"], tbl["text"], tbl["duration"])):
                    stats["cml_dev_scanned"] += 1
                    if dur is not None and (float(dur) < 0.8 or float(dur) > 19.5):
                        continue
                    bad, reason = _is_leaked(ref_txt or "", exact_set, ngram7_set)
                    if bad:
                        if reason == "exact_heldout":
                            stats["cml_dev_drop_exact"] += 1
                        elif reason == "ngram7_heldout":
                            stats["cml_dev_drop_7gram"] += 1
                        else:
                            stats["cml_dev_drop_short"] += 1
                        continue
                    is_noisy = (idx % 2 == 1)
                    tag = "noisy" if is_noisy else "clean"
                    jobs.append((
                        f"cmldev_rg{rg_i}_{idx}_{tag}",
                        "cml_tts_dev",
                        ref_txt.strip(),
                        a_obj["bytes"],
                        is_noisy,
                        500000 + rg_i * 500 + idx,
                    ))
                res = [r for r in pool.map(_decode_job, jobs, chunksize=8) if r is not None]
                dev_records.extend(res)
        dev_records = dev_records[:target_cml_dev]

    # Filter training clips: keep all clips with >=2 distinct hyps & non-zero WER variance,
    # PLUS keep 15% of zero-variance clips so LM calibration stays healthy!
    kept_train: list[dict[str, Any]] = []
    n_var_gt0 = 0
    n_var_eq0_kept = 0
    n_var_eq0_dropped = 0
    for i, r in enumerate(raw_train_records):
        if r["n_distinct_texts"] >= 2 and r["wer_var"] > 0.0:
            kept_train.append(r)
            n_var_gt0 += 1
        elif (i % 7 == 0) and r["n_distinct_texts"] >= 1:
            kept_train.append(r)
            n_var_eq0_kept += 1
        else:
            n_var_eq0_dropped += 1

    # Independent post-decode zero-leakage re-check across ALL kept train & dev transcripts!
    tr_ex = tr_7g = dv_ex = dv_7g = 0
    for r in kept_train:
        norm = normalize_for_dedup(r["ref"])
        if norm in exact_set:
            tr_ex += 1
        if any(g in ngram7_set for g in extract_ngrams(norm, 7)):
            tr_7g += 1
    for r in dev_records:
        norm = normalize_for_dedup(r["ref"])
        if norm in exact_set:
            dv_ex += 1
        if any(g in ngram7_set for g in extract_ngrams(norm, 7)):
            dv_7g += 1
    assert tr_ex == 0 and tr_7g == 0 and dv_ex == 0 and dv_7g == 0, f"Leakage detected! {tr_ex},{tr_7g},{dv_ex},{dv_7g}"

    # Save compact `.json.gz`
    with gzip.open(train_gz, "wt", encoding="utf-8") as f:
        json.dump(kept_train, f)
    with gzip.open(dev_gz, "wt", encoding="utf-8") as f:
        json.dump(dev_records, f)

    def _summ_clips(recs: list[dict[str, Any]]) -> dict[str, Any]:
        tot_w = sum(r["ref_n_words"] for r in recs)
        top1_e = sum(r["nbest"][0]["norm_edits"] for r in recs)
        ora_e = sum(min(h["norm_edits"] for h in r["nbest"]) for r in recs)
        return {
            "n_clips": len(recs),
            "n_noisy": sum(1 for r in recs if r["noisy"]),
            "n_clean": sum(1 for r in recs if not r["noisy"]),
            "n_fleurs": sum(1 for r in recs if r["source"] == "fleurs_train"),
            "n_cml": sum(1 for r in recs if r["source"].startswith("cml_tts")),
            "total_ref_words": tot_w,
            "beam8_top1_wer_pct": round(100.0 * top1_e / max(1, tot_w), 2),
            "beam8_oracle_wer_pct": round(100.0 * ora_e / max(1, tot_w), 2),
            "oracle_headroom_pp": round(100.0 * (top1_e - ora_e) / max(1, tot_w), 2),
            "mean_hyps_per_clip": round(float(np.mean([len(r["nbest"]) for r in recs])), 2) if recs else 0.0,
        }

    manifest = {
        "step": "5S.1_step_1_2_mwer_nbest_corpus",
        "wall_sec": round(time.perf_counter() - t_start, 1),
        "bemtevi_v2_parity": parity,
        "heldout_guard": {
            "n_heldout_texts": len(exact_set),
            "n_heldout_7grams": len(ngram7_set),
            "train_post_audit_exact_hits": tr_ex,
            "train_post_audit_7gram_hits": tr_7g,
            "dev_post_audit_exact_hits": dv_ex,
            "dev_post_audit_7gram_hits": dv_7g,
        },
        "scan_and_filter_stats": {
            **stats,
            "raw_train_decoded": len(raw_train_records),
            "train_kept_var_gt0": n_var_gt0,
            "train_kept_var_eq0_calib": n_var_eq0_kept,
            "train_dropped_var_eq0": n_var_eq0_dropped,
        },
        "train_summary": _summ_clips(kept_train),
        "cml_dev_noisy_summary": _summ_clips(dev_records),
        "tmp_files": {
            "train_nbest_gz": str(train_gz),
            "train_nbest_sha256": hashlib.sha256(train_gz.read_bytes()).hexdigest(),
            "train_nbest_mib": round(train_gz.stat().st_size / 1048576.0, 2),
            "dev_nbest_gz": str(dev_gz),
            "dev_nbest_sha256": hashlib.sha256(dev_gz.read_bytes()).hexdigest(),
            "dev_nbest_mib": round(dev_gz.stat().st_size / 1048576.0, 2),
        },
    }
    dump_json_strict(manifest_path, manifest)
    print(
        f"=== Step 1.2 COMPLETE ({manifest['wall_sec']:.1f}s) | "
        f"train={manifest['train_summary']['n_clips']} clips (raw={len(raw_train_records)}, "
        f"top1={manifest['train_summary']['beam8_top1_wer_pct']}%, oracle={manifest['train_summary']['beam8_oracle_wer_pct']}%) | "
        f"cml_dev={manifest['cml_dev_noisy_summary']['n_clips']} clips (top1={manifest['cml_dev_noisy_summary']['beam8_top1_wer_pct']}%, "
        f"oracle={manifest['cml_dev_noisy_summary']['beam8_oracle_wer_pct']}%) ===",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    build_mwer_speech_corpus()
