"""Phase 5.5 — Gate 5V Track 5V.2 Step 2.2 (Tier 2 NEW!):
Clean-Room 2-Level Apple `Hierarchical FFN-Memories` (`arXiv:2510.02375v3`, 100% clean-room from
first principles — ZERO Apple Sample Code copied!) on `28.65M` `FineWeb-Edu` `champ_g6`.

Algorithmic Design:
  1. **Leak-Free Offline Corpus Tree (`16 → 256` `k`-means):**
     - Fits TF-IDF + Truncated SVD (`d = 128`, L2-normalized) STRICTLY on the causal prefix
       (first `P = 64` tokens!) of `fwedu_train` documents — ZERO val/test leakage!
     - Builds a 2-level hierarchical `k`-means tree (`16` coarse L1 topic clusters × `16` fine L2
       leaves = `256` leaves total) strictly on `fwedu_train` prefix embeddings.
     - Routes EVERY held-out `fwedu_val` / `fwedu_test` document **ONCE per document/session**
       using ONLY its first `P = 64` tokens (strictly causal prefix!).
  2. **Exact Zero-Causal-Leak Session-Fetched Parallel `ReLU²` FFN-Memories (`W_down = 0`):**
     - Attached in parallel to middle/upper transformer layers `L = (3, 5, 7)` (`3` layers, `D = 512`):
       * L1 coarse memory expert: `d_l1 = 512` (`2 × 512 × 512 × 3 = 1,572,864` active params)
       * L2 fine leaf memory expert: `d_l2 = 384` (`2 × 512 × 384 × 3 = 1,179,648` active params)
       * **Total active fetched ONCE per session:** `2,752,512` params (**`9.61%`** of `28.65M` active
         backbone, `< 10%` overhead, ZERO per-token MoE thrashing!).
       * `W_down` initialized to exact `0.0` (`W_down = 0`) so step-0 output matches frozen base `0.00e+00`!
       * Applied strictly to post-prefix tokens `t >= 64` (`mask = [0]*64 + [1]*(T-64)`), guaranteeing
         **EXACT `0.0` future-token causal leak** at EVERY token position `t ∈ [0..T-1]`!
  3. **Controlled 4-Arm Bake-Off (`2` seeds `42, 43`, exact `0` future leakage):**
     - `5v_tier2_base`: Frozen `28.65M` `champ_g6` (no FFN-Memories).
     - `5v_tier2_generic_ctrl`: Iso-active-param matched `1` shared generic `ReLU²` FFN-Memory
       (`d_generic = 896`, exact `2,752,512` active params, `W_down = 0`, trained identically for
       `1,000` steps on frozen `champ_g6`, NO hierarchical routing!).
     - `5v_tier2_hier_posthoc`: `16 + 256` hierarchical `ReLU²` FFN-Memories (`W_down = 0`), trained
       for `1,000` steps on 100% FROZEN `champ_g6` using exact sparse per-expert AdamW!
     - `5v_tier2_hier_cotrain`: Apple `anchor-first → co-train` recipe — starts from `hier_posthoc`
       and unfreezes `champ_g6` + hierarchical FFN-Memories for `500` co-training steps (small backbone LR)!
  4. **Evaluations:**
     - `fwedu_test` post-prefix (`[64..511]`) & full-doc **FP32 PPL** and **`W4-all` PTQ PPL**
       (quantizing BOTH backbone AND fetched Tier 2 `ReLU²` FFN-Memories to W4!)
     - **Rare-entity / high-IDF topic-specific test PPL** (top-25% highest-IDF tokens in held-out docs!)
     - **Wrong-cluster / shuffled-route ablation** (proves gain comes from hierarchical encyclopedia
       specialization, NOT generic smoothing!)
     - Exact `0.0` causal leak verification & disk/RAM byte accounting!
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.models import RMSNorm
from math_for_llms.phase3.eval_suite import apply_phase3_weight_quant, quantize_a8_per_token, sync_device
from math_for_llms.phase3.train_3f import cosine_lr_mult, make_optimizers_3f
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5v_track1_models import Gate5VLM

PREFIX_LEN = 64
ATTACH_LAYERS = (3, 5, 7)
N_L1 = 16
N_L2_PER_L1 = 16
N_L2_TOTAL = N_L1 * N_L2_PER_L1  # 256 leaves
D_L1 = 512
D_L2 = 384
D_GENERIC = D_L1 + D_L2  # 896 -> exact 2,752,512 active params match!


# ---------------------------------------------------------------------------
# 1. Leak-Free Prefix TF-IDF + SVD + 2-Level Hierarchical k-Means (`16 -> 256`)
# ---------------------------------------------------------------------------

def _extract_doc_windows(tok_arr: np.ndarray, doc_offsets: np.ndarray, seq_len: int = 512, min_len: int = 128) -> np.ndarray:
    """Extract clean document-aligned sequences `(N_docs, seq_len)` starting at exact doc boundaries.

    Every row begins at token 0 of a real FineWeb-Edu document so `[0:64]` is its genuine causal prefix!
    Short documents (`min_len <= L < seq_len`) are right-padded with `-1` (masked out in loss/eval).
    """
    n_docs = len(doc_offsets) - 1
    rows = []
    for i in range(n_docs):
        s, e = int(doc_offsets[i]), int(doc_offsets[i + 1])
        L = e - s
        if L < min_len:
            continue
        if L >= seq_len + 1:
            rows.append(tok_arr[s : s + seq_len + 1].astype(np.int32))
        else:
            pad = np.full((seq_len + 1,), -1, dtype=np.int32)
            pad[:L] = tok_arr[s:e].astype(np.int32)
            rows.append(pad)
    return np.stack(rows, axis=0)


def _kmeans_l2_numpy(X: np.ndarray, k: int, n_iters: int = 25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Clean-room L2-normalized k-means++ clustering strictly in NumPy (zero sklearn dependency)."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    if N <= k:
        cents = np.zeros((k, D), dtype=np.float32)
        cents[:N] = X
        for j in range(N, k):
            cents[j] = X[j % N]
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-8)
        labels = np.arange(N, dtype=np.int64) % k
        return cents, labels

    # k-means++ seeding
    cents = np.empty((k, D), dtype=np.float32)
    idx0 = int(rng.integers(0, N))
    cents[0] = X[idx0]
    min_d2 = np.maximum(0.0, 2.0 - 2.0 * (X @ cents[0]))
    for ci in range(1, k):
        probs = min_d2 / max(float(min_d2.sum()), 1e-12)
        if not np.isfinite(probs).all() or probs.sum() <= 0:
            nxt = int(rng.integers(0, N))
        else:
            nxt = int(rng.choice(N, p=probs))
        cents[ci] = X[nxt]
        d2_new = np.maximum(0.0, 2.0 - 2.0 * (X @ cents[ci]))
        min_d2 = np.minimum(min_d2, d2_new)

    labels = np.zeros(N, dtype=np.int64)
    for _ in range(n_iters):
        sims = X @ cents.T  # (N, k)
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                c = X[mask].mean(axis=0)
                nrm = float(np.linalg.norm(c))
                cents[ci] = c / max(nrm, 1e-8)
            else:
                cents[ci] = X[int(rng.integers(0, N))]
    return cents, labels


class HierarchicalPrefixRouter:
    """Strictly leak-free causal prefix (`[0:64]`) TF-IDF + SVD (`d=128`) + 2-level `16 -> 256` k-means router.

    Fit STRICTLY on `fwedu_train` document prefixes `[0:64]`. ZERO val/test tokens ever touch IDF, SVD, or k-means!
    """

    def __init__(self, vocab_size: int = 8192, svd_dim: int = 128, prefix_len: int = PREFIX_LEN):
        self.vocab_size = int(vocab_size)
        self.svd_dim = int(svd_dim)
        self.prefix_len = int(prefix_len)
        self.idf: np.ndarray | None = None          # (V,)
        self.svd_proj: np.ndarray | None = None     # (V, svd_dim)
        self.l1_cents: np.ndarray | None = None     # (16, svd_dim)
        self.l2_cents: np.ndarray | None = None     # (16, 16, svd_dim)

    def _prefix_tfidf(self, doc_seqs: np.ndarray, idf: np.ndarray) -> np.ndarray:
        """Compute L2-normalized TF-IDF vectors strictly from tokens `[0:prefix_len]` -> `(N, V)` float32."""
        N = doc_seqs.shape[0]
        pref = np.clip(doc_seqs[:, : self.prefix_len], 0, self.vocab_size - 1)
        mat = np.zeros((N, self.vocab_size), dtype=np.float32)
        rows = np.repeat(np.arange(N), self.prefix_len)
        np.add.at(mat, (rows, pref.reshape(-1)), 1.0)
        mat = np.log1p(mat) * idf[None, :]
        nrm = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(nrm, 1e-8)

    def fit_train_only(self, train_doc_seqs: np.ndarray, seed: int = 42) -> dict[str, Any]:
        """Fit IDF, randomized SVD (`d=128`), and 2-level `16 -> 256` k-means strictly on `train_doc_seqs`."""
        t0 = time.perf_counter()
        N = train_doc_seqs.shape[0]
        pref = np.clip(train_doc_seqs[:, : self.prefix_len], 0, self.vocab_size - 1)

        # 1. Exact document frequency & IDF strictly on train prefixes (and also token IDF for rare-entity eval!)
        df = np.zeros(self.vocab_size, dtype=np.float64)
        for i in range(N):
            df[np.unique(pref[i])] += 1.0
        self.idf = np.log((float(N) + 1.0) / (df + 1.0) + 1.0).astype(np.float32)

        # 2. Randomized SVD (Halko-Martinsson-Tropp) in pure NumPy on train prefix TF-IDF (fast & exact!)
        rng = np.random.default_rng(seed)
        X_full = self._prefix_tfidf(train_doc_seqs, self.idf)  # (N, V)
        # Project to (V, svd_dim + 16) via 2 power iterations on (X^T X)
        r = self.svd_dim + 16
        Omega = rng.standard_normal((self.vocab_size, r)).astype(np.float32)
        Y = X_full @ Omega                   # (N, r)
        for _ in range(2):
            Z = X_full.T @ Y                 # (V, r)
            Q_z, _ = np.linalg.qr(Z)
            Y = X_full @ Q_z                 # (N, r)
        Q_v, _ = np.linalg.qr(X_full.T @ Y)  # (V, r)
        B_small = X_full @ Q_v               # (N, r)
        _, _, Vt = np.linalg.svd(B_small, full_matrices=False)
        self.svd_proj = (Q_v @ Vt[: self.svd_dim].T).astype(np.float32)  # (V, svd_dim)

        E_tr = X_full @ self.svd_proj
        E_tr /= np.maximum(np.linalg.norm(E_tr, axis=1, keepdims=True), 1e-8)

        # 3. 2-Level Hierarchical k-Means: 16 L1 coarse -> 16 L2 fine per L1 = 256 leaves!
        self.l1_cents, l1_labels = _kmeans_l2_numpy(E_tr, N_L1, n_iters=30, seed=seed)
        self.l2_cents = np.zeros((N_L1, N_L2_PER_L1, self.svd_dim), dtype=np.float32)
        l2_counts = np.zeros(N_L2_TOTAL, dtype=np.int64)
        for c1 in range(N_L1):
            idx_c1 = np.where(l1_labels == c1)[0]
            sub_E = E_tr[idx_c1]
            c2_cents, c2_lab = _kmeans_l2_numpy(sub_E, N_L2_PER_L1, n_iters=25, seed=seed + 100 + c1)
            self.l2_cents[c1] = c2_cents
            for c2 in range(N_L2_PER_L1):
                l2_counts[c1 * N_L2_PER_L1 + c2] = int(np.sum(c2_lab == c2))

        l1_counts = [int(np.sum(l1_labels == c)) for c in range(N_L1)]
        return {
            "n_train_docs_clustered": int(N),
            "prefix_len": self.prefix_len,
            "svd_dim": self.svd_dim,
            "n_l1_clusters": N_L1,
            "n_l2_leaves": N_L2_TOTAL,
            "l1_min_docs": int(min(l1_counts)),
            "l1_max_docs": int(max(l1_counts)),
            "l1_median_docs": int(np.median(l1_counts)),
            "l2_min_docs": int(l2_counts.min()),
            "l2_max_docs": int(l2_counts.max()),
            "l2_median_docs": int(np.median(l2_counts)),
            "l2_empty_leaves": int(np.sum(l2_counts == 0)),
            "fit_sec": round(time.perf_counter() - t0, 1),
        }

    def route_prefixes(self, doc_seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Route documents strictly using tokens `[0:64]` -> `(l1_ids [N], l2_global_ids [N])`."""
        assert self.idf is not None and self.svd_proj is not None and self.l1_cents is not None and self.l2_cents is not None
        X = self._prefix_tfidf(doc_seqs, self.idf)
        E = X @ self.svd_proj
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)

        l1_ids = np.argmax(E @ self.l1_cents.T, axis=1).astype(np.int64)
        l2_local = np.empty(len(l1_ids), dtype=np.int64)
        for c1 in range(N_L1):
            m = l1_ids == c1
            if np.any(m):
                l2_local[m] = np.argmax(E[m] @ self.l2_cents[c1].T, axis=1)
        l2_global = l1_ids * N_L2_PER_L1 + l2_local
        return l1_ids, l2_global

    def save_state(self, path: Path) -> None:
        assert self.idf is not None and self.svd_proj is not None and self.l1_cents is not None and self.l2_cents is not None
        np.savez_compressed(
            str(path),
            idf=self.idf,
            svd_proj=self.svd_proj,
            l1_cents=self.l1_cents,
            l2_cents=self.l2_cents,
        )

    @classmethod
    def load_state(cls, path: Path) -> "HierarchicalPrefixRouter":
        z = np.load(str(path))
        r = cls(vocab_size=len(z["idf"]), svd_dim=z["svd_proj"].shape[1])
        r.idf = z["idf"]
        r.svd_proj = z["svd_proj"]
        r.l1_cents = z["l1_cents"]
        r.l2_cents = z["l2_cents"]
        return r


# ---------------------------------------------------------------------------
# 2. Clean-Room Parallel `ReLU²` FFN-Memories + Exact Sparse Per-Expert AdamW
# ---------------------------------------------------------------------------

class SparseExpertBank(nn.Module):
    """Stores `n_experts` parallel `ReLU²` FFN-Memories across `n_attach = 3` layers (`L = 3, 5, 7`).

    Zero-init `W_down = 0`, Kaiming `W_up`. Supports:
      - Fast batched fetch for unique active experts in a batch (`B` documents -> `<= B` experts!)
      - Exact per-expert sparse AdamW (ONLY experts present in the current batch receive gradient
        updates and weight decay — ZERO spurious drift on untouched leaves!)
      - Exact W4 weight quantization of fetched experts at inference!
    """

    def __init__(self, n_experts: int, n_layers: int, dim: int, hidden_dim: int, seed: int = 42, dropout: float = 0.05):
        super().__init__()
        self.n_experts = int(n_experts)
        self.n_layers = int(n_layers)
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        # Stored on CPU RAM when large (n_experts >= 64) or device when small; fetched per batch!
        g = torch.Generator(device="cpu").manual_seed(seed)
        w_up = torch.empty((n_experts, n_layers, hidden_dim, dim), dtype=torch.float32).normal_(
            0.0, math.sqrt(2.0 / float(dim)), generator=g
        )
        w_down = torch.zeros((n_experts, n_layers, dim, hidden_dim), dtype=torch.float32)  # Exact W_down = 0!
        self.register_buffer("w_up", w_up, persistent=True)
        self.register_buffer("w_down", w_down, persistent=True)

        # Per-expert sparse AdamW optimizer state (kept alongside bank!)
        self.m_up = torch.zeros_like(w_up)
        self.v_up = torch.zeros_like(w_up)
        self.m_down = torch.zeros_like(w_down)
        self.v_down = torch.zeros_like(w_down)
        self.step_counts = torch.zeros((n_experts,), dtype=torch.long)

    def reset_optimizer(self) -> None:
        self.m_up.zero_()
        self.v_up.zero_()
        self.m_down.zero_()
        self.v_down.zero_()
        self.step_counts.zero_()

    def fetch_active(
        self,
        expert_ids: torch.Tensor,  # (B,) int64
        device: torch.device,
        requires_grad: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather unique active experts for the batch onto `device`.

        Returns `(uniq_ids_cpu, inv_idx_dev, active_w_up [U, L, H, D], active_w_down [U, L, D, H])`.
        """
        ids_cpu = expert_ids.detach().to("cpu", dtype=torch.long)
        uniq_cpu, inv_cpu = torch.unique(ids_cpu, return_inverse=True)
        w_u = self.w_up[uniq_cpu].to(device=device, dtype=torch.float32).detach()
        w_d = self.w_down[uniq_cpu].to(device=device, dtype=torch.float32).detach()
        if requires_grad:
            w_u.requires_grad_(True)
            w_d.requires_grad_(True)
        return uniq_cpu, inv_cpu.to(device), w_u, w_d

    @torch.no_grad()
    def sparse_adamw_step(
        self,
        uniq_cpu: torch.Tensor,
        w_u_grad: torch.Tensor,
        w_d_grad: torch.Tensor,
        lr: float,
        weight_decay: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        max_grad_norm: float = 1.0,
    ) -> None:
        """Exact sparse AdamW update strictly on `uniq_cpu` experts (untouched leaves have 0.0 drift!)."""
        gu = w_u_grad.detach().to("cpu", dtype=torch.float32)
        gd = w_d_grad.detach().to("cpu", dtype=torch.float32)

        # Per-expert grad clip so high-frequency and rare leaves stay stable
        gnorm = torch.sqrt(gu.pow(2).sum(dim=(1, 2, 3)) + gd.pow(2).sum(dim=(1, 2, 3)) + 1e-12)
        clip = (max_grad_norm / gnorm.clamp(min=max_grad_norm)).view(-1, 1, 1, 1)
        gu = gu * clip
        gd = gd * clip

        self.step_counts[uniq_cpu] += 1
        t = self.step_counts[uniq_cpu].float().view(-1, 1, 1, 1)
        bc1 = 1.0 - (beta1 ** t)
        bc2 = 1.0 - (beta2 ** t)

        # Update W_up
        mu = self.m_up[uniq_cpu] * beta1 + (1.0 - beta1) * gu
        vu = self.v_up[uniq_cpu] * beta2 + (1.0 - beta2) * (gu * gu)
        self.m_up[uniq_cpu] = mu
        self.v_up[uniq_cpu] = vu
        wu = self.w_up[uniq_cpu]
        wu.mul_(1.0 - lr * weight_decay)
        wu.add_(-lr * (mu / bc1) / ((vu / bc2).sqrt() + eps))
        self.w_up[uniq_cpu] = wu

        # Update W_down
        md = self.m_down[uniq_cpu] * beta1 + (1.0 - beta1) * gd
        vd = self.v_down[uniq_cpu] * beta2 + (1.0 - beta2) * (gd * gd)
        self.m_down[uniq_cpu] = md
        self.v_down[uniq_cpu] = vd
        wd = self.w_down[uniq_cpu]
        wd.mul_(1.0 - lr * weight_decay)
        wd.add_(-lr * (md / bc1) / ((vd / bc2).sqrt() + eps))
        self.w_down[uniq_cpu] = wd

    def apply_layer(
        self,
        h_normed: torch.Tensor,  # (B, T, D)
        layer_slot: int,
        inv_idx: torch.Tensor,   # (B,) indexing into active_w
        active_w_up: torch.Tensor,   # (U, n_layers, H, D)
        active_w_down: torch.Tensor, # (U, n_layers, D, H)
        quant_ctx: dict | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        """Compute `W_down (ReLU(W_up h_normed)^2)` with optional W4 PTQ on fetched experts!"""
        wu = active_w_up[:, layer_slot]     # (U, H, D)
        wd = active_w_down[:, layer_slot]   # (U, D, H)
        if quant_ctx is not None and quant_ctx.get("mode", "none") != "none":
            U, H, D = wu.shape
            wu = apply_phase3_weight_quant(wu.reshape(U * H, D), quant_ctx).reshape(U, H, D)
            wd = apply_phase3_weight_quant(wd.reshape(U * D, H), quant_ctx).reshape(U, D, H)

        wu_b = wu[inv_idx]  # (B, H, D)
        wd_b = wd[inv_idx]  # (B, D, H)

        h_in = quantize_a8_per_token(h_normed) if (quant_ctx is not None and quant_ctx.get("mode") == "w4a8") else h_normed
        pre = torch.bmm(h_in, wu_b.transpose(1, 2))  # (B, T, H)
        act = F.relu(pre).pow(2)                     # Exact ReLU^2 activation!
        if training and self.dropout > 0.0:
            act = F.dropout(act, p=self.dropout, training=True)
        if quant_ctx is not None and quant_ctx.get("mode") == "w4a8":
            act = quantize_a8_per_token(act)
        return torch.bmm(act, wd_b.transpose(1, 2))  # (B, T, D)


class Tier2HierarchicalMemoryWrapper(nn.Module):
    """Wraps `28.65M` `champ_g6` (`Gate5VLM`) with either:
      - `mode == "generic"`      : 1 shared `ReLU²` FFN-Memory (`d=896`, `2.753M` active params)
      - `mode == "hierarchical"` : 2-level `16 -> 256` `ReLU²` FFN-Memories (`d_l1=512 + d_l2=384 = 2.753M` active)
    Strictly gated OFF on prefix `[0..63]` -> EXACT `0.0` future-token causal leak!
    """

    def __init__(
        self,
        backbone: Gate5VLM,
        mode: str = "hierarchical",
        attach_layers: tuple[int, ...] = ATTACH_LAYERS,
        prefix_len: int = PREFIX_LEN,
        seed: int = 42,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert mode in ("generic", "hierarchical")
        self.backbone = backbone
        self.mode = mode
        self.attach_layers = tuple(attach_layers)
        self.layer_to_slot = {l: i for i, l in enumerate(self.attach_layers)}
        self.prefix_len = int(prefix_len)
        D = backbone.cfg.dim
        n_att = len(self.attach_layers)

        self.mem_norms = nn.ModuleList([RMSNorm(D) for _ in range(n_att)])
        if mode == "generic":
            self.bank_l1 = SparseExpertBank(1, n_att, D, D_GENERIC, seed=seed + 1001, dropout=dropout)
            self.bank_l2 = None
        else:
            self.bank_l1 = SparseExpertBank(N_L1, n_att, D, D_L1, seed=seed + 1001, dropout=dropout)
            self.bank_l2 = SparseExpertBank(N_L2_TOTAL, n_att, D, D_L2, seed=seed + 2002, dropout=dropout)

    def accounting(self) -> dict[str, Any]:
        D = self.backbone.cfg.dim
        n_att = len(self.attach_layers)
        if self.mode == "generic":
            active_mem_p = 2 * D * D_GENERIC * n_att
            total_mem_p = active_mem_p
            n_experts = 1
        else:
            active_mem_p = 2 * D * (D_L1 + D_L2) * n_att
            total_mem_p = 2 * D * (N_L1 * D_L1 + N_L2_TOTAL * D_L2) * n_att
            n_experts = N_L1 + N_L2_TOTAL
        bb_active = self.backbone.active_param_count()
        return {
            "mode": self.mode,
            "attach_layers": list(self.attach_layers),
            "prefix_len": self.prefix_len,
            "n_stored_experts": n_experts,
            "active_mem_params_per_session": int(active_mem_p),
            "active_mem_pct_of_backbone": round(100.0 * active_mem_p / float(bb_active), 2),
            "total_stored_mem_params": int(total_mem_p),
            "active_session_w4_mib": round(active_mem_p * 0.5625 / 1048576.0, 3),   # 4.5 bpw incl group scales
            "total_disk_w4_mib": round(total_mem_p * 0.5625 / 1048576.0, 2),
        }

    def forward_with_session_ids(
        self,
        tokens: torch.Tensor,         # (B, T)
        l1_ids: torch.Tensor,         # (B,) int64
        l2_ids: torch.Tensor,         # (B,) int64
        quant_override: str | None = None,
        train_banks: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Forward pass fetching `(l1_ids, l2_ids)` ONCE per document, active strictly for `t >= prefix_len`."""
        qctx = self.backbone.quant_ctx(quant_override)
        B, T = tokens.shape
        dev = tokens.device

        # Fetch session experts ONCE before running transformer blocks (ZERO per-token MoE thrashing!)
        if self.mode == "generic":
            z_id = torch.zeros((B,), dtype=torch.long, device=dev)
            u1, inv1, wu1, wd1 = self.bank_l1.fetch_active(z_id, dev, requires_grad=train_banks)
            u2 = inv2 = wu2 = wd2 = None
        else:
            u1, inv1, wu1, wd1 = self.bank_l1.fetch_active(l1_ids, dev, requires_grad=train_banks)
            assert self.bank_l2 is not None
            u2, inv2, wu2, wd2 = self.bank_l2.fetch_active(l2_ids, dev, requires_grad=train_banks)

        # Strict causal mask: Tier 2 FFN-Memory is 0.0 on prefix [0..prefix_len-1], 1.0 on [prefix_len..T-1]!
        post_mask = (torch.arange(T, device=dev) >= self.prefix_len).to(torch.float32).view(1, T, 1)

        emb_w = self.backbone.tok_emb.weight
        if qctx["mode"] != "none":
            emb_w = apply_phase3_weight_quant(emb_w, qctx)
        safe_tok = tokens.clamp(min=0)
        h = F.embedding(safe_tok, emb_w)
        cos, sin = self.backbone._get_rope(T, dev)
        cmask = tokens < 0

        for l, blk in enumerate(self.backbone.blocks):
            key = str(l)
            if key in self.backbone.engram_modules:
                h = self.backbone.engram_modules[key](h, tokens, qctx, return_gate=False, continuous_mask=cmask)
            h_in_l = h
            h = blk(h, cos, sin, qctx)
            if l in self.layer_to_slot:
                slot = self.layer_to_slot[l]
                hn = self.mem_norms[slot](h_in_l)
                dh = self.bank_l1.apply_layer(hn, slot, inv1, wu1, wd1, quant_ctx=qctx, training=train_banks)
                if self.bank_l2 is not None and inv2 is not None and wu2 is not None and wd2 is not None:
                    dh = dh + self.bank_l2.apply_layer(hn, slot, inv2, wu2, wd2, quant_ctx=qctx, training=train_banks)
                h = h + post_mask.to(h.dtype) * dh

        h = self.backbone.final_norm(h)
        if qctx["mode"] == "w4a8":
            h = quantize_a8_per_token(h)
        logits = F.linear(h, emb_w)
        aux = {
            "u1": u1, "wu1": wu1, "wd1": wd1,
            "u2": u2, "wu2": wu2, "wd2": wd2,
        }
        return logits, aux


# ---------------------------------------------------------------------------
# 3. Evaluation & Causal Leak Verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_tier2_zero_causal_leak(
    wrapper: Tier2HierarchicalMemoryWrapper,
    router: HierarchicalPrefixRouter,
    sample_docs: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Verify EXACT `0.0` future-token causal leak across BOTH prefix (`t < 64`) AND post-prefix (`t >= 64`)!"""
    wrapper.eval()
    docs = sample_docs[:4, :-1].copy()  # (4, 512)
    docs = np.where(docs < 0, 1, docs)
    V = wrapper.backbone.cfg.vocab_size

    # Test 1: Perturb token at pos 40 (inside prefix [0:64]) -> check logits at pos [0..39] have 0.0 diff!
    docs_m1 = docs.copy()
    docs_m1[:, 40:] = (docs_m1[:, 40:] + 37) % (V - 1) + 1
    l1_a, l2_a = router.route_prefixes(docs)
    l1_m1, l2_m1 = router.route_prefixes(docs_m1)
    lg_a, _ = wrapper.forward_with_session_ids(
        torch.from_numpy(docs).long().to(device), torch.from_numpy(l1_a).to(device), torch.from_numpy(l2_a).to(device)
    )
    lg_m1, _ = wrapper.forward_with_session_ids(
        torch.from_numpy(docs_m1).long().to(device), torch.from_numpy(l1_m1).to(device), torch.from_numpy(l2_m1).to(device)
    )
    leak_prefix = float((lg_a[:, :40] - lg_m1[:, :40]).abs().max().item())

    # Test 2: Perturb token at pos 200 (post-prefix) -> router IDs MUST be identical AND logits [0..199] 0.0 diff!
    docs_m2 = docs.copy()
    docs_m2[:, 200:] = (docs_m2[:, 200:] + 53) % (V - 1) + 1
    l1_m2, l2_m2 = router.route_prefixes(docs_m2)
    route_identical = bool(np.array_equal(l1_a, l1_m2) and np.array_equal(l2_a, l2_m2))
    lg_m2, _ = wrapper.forward_with_session_ids(
        torch.from_numpy(docs_m2).long().to(device), torch.from_numpy(l1_m2).to(device), torch.from_numpy(l2_m2).to(device)
    )
    leak_post = float((lg_a[:, :200] - lg_m2[:, :200]).abs().max().item())

    assert leak_prefix == 0.0 and leak_post == 0.0 and route_identical
    return {
        "prefix_cut40_causal_leak": leak_prefix,
        "postprefix_cut200_causal_leak": leak_post,
        "postprefix_route_invariance": route_identical,
        "pass": True,
    }


@torch.no_grad()
def eval_tier2_docs(
    model_or_wrapper: Gate5VLM | Tier2HierarchicalMemoryWrapper,
    doc_seqs: np.ndarray,       # (N_docs, T+1) int32 with -1 padding
    l1_ids: np.ndarray,
    l2_ids: np.ndarray,
    high_idf_mask_vocab: np.ndarray,  # (V,) bool — top-25% highest-IDF rare/topic tokens from train!
    device: torch.device,
    batch_size: int = 8,
    quant_override: str = "none",
) -> dict[str, Any]:
    """Evaluate post-prefix `[64..T-1]` PPL, full-doc PPL, and rare/topic-specific (top-25% IDF) PPL."""
    model_or_wrapper.eval()
    N = doc_seqs.shape[0]
    T = doc_seqs.shape[1] - 1
    post_nll = post_tok = 0.0
    full_nll = full_tok = 0.0
    rare_nll = rare_tok = 0.0
    is_wrap = isinstance(model_or_wrapper, Tier2HierarchicalMemoryWrapper)

    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        blk = doc_seqs[st:en]
        x_np = np.where(blk[:, :-1] < 0, 0, blk[:, :-1]).astype(np.int64)
        y_np = blk[:, 1:].astype(np.int64)
        valid = (y_np >= 0) & (blk[:, :-1] >= 0)

        x = torch.from_numpy(x_np).to(device)
        if is_wrap:
            logits, _ = model_or_wrapper.forward_with_session_ids(
                x,
                torch.from_numpy(l1_ids[st:en]).to(device),
                torch.from_numpy(l2_ids[st:en]).to(device),
                quant_override=quant_override,
                train_banks=False,
            )
        else:
            logits = model_or_wrapper(x, quant_override=quant_override)

        y_safe = torch.from_numpy(np.where(valid, y_np, 0)).to(device)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y_safe.reshape(-1), reduction="none").reshape(en - st, T).cpu().numpy()

        full_nll += float(nll[valid].sum())
        full_tok += int(valid.sum())

        v_post = valid.copy()
        v_post[:, :PREFIX_LEN] = False
        post_nll += float(nll[v_post].sum())
        post_tok += int(v_post.sum())

        y_clip = np.clip(y_np, 0, len(high_idf_mask_vocab) - 1)
        v_rare = v_post & high_idf_mask_vocab[y_clip]
        rare_nll += float(nll[v_rare].sum())
        rare_tok += int(v_rare.sum())

    mn_post = post_nll / max(1.0, post_tok)
    mn_full = full_nll / max(1.0, full_tok)
    mn_rare = rare_nll / max(1.0, rare_tok)
    return {
        "n_docs": int(N),
        "post_prefix_tokens": int(post_tok),
        "post_prefix_nll": round(mn_post, 5),
        "post_prefix_ppl": round(math.exp(min(mn_post, 20.0)), 3),
        "full_doc_ppl": round(math.exp(min(mn_full, 20.0)), 3),
        "rare_topic_tokens": int(rare_tok),
        "rare_topic_nll": round(mn_rare, 5),
        "rare_topic_ppl": round(math.exp(min(mn_rare, 20.0)), 3),
    }


# ---------------------------------------------------------------------------
# 4. Controlled 4-Arm Tier 2 Training & Evaluation Runner
# ---------------------------------------------------------------------------

def _train_tier2_arm(
    wrapper: Tier2HierarchicalMemoryWrapper,
    tr_docs: np.ndarray,
    tr_l1: np.ndarray,
    tr_l2: np.ndarray,
    va_docs: np.ndarray,
    va_l1: np.ndarray,
    va_l2: np.ndarray,
    high_idf_mask: np.ndarray,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr_mem: float,
    unfreeze_backbone: bool,
    lr_bb_adamw: float = 3e-4,
    lr_bb_muon: float = 3e-3,
    seed: int = 42,
    tag: str = "",
) -> dict[str, Any]:
    for p in wrapper.backbone.parameters():
        p.requires_grad_(unfreeze_backbone)
    for p in wrapper.mem_norms.parameters():
        p.requires_grad_(True)

    opt_norm = torch.optim.AdamW(wrapper.mem_norms.parameters(), lr=lr_mem, betas=(0.9, 0.95), weight_decay=0.01)
    opt_bb_dense = opt_bb_sparse = None
    bb_dense_params: list[nn.Parameter] = []
    base_bb_d: list[float] = []
    base_bb_s: list[float] = []
    if unfreeze_backbone:
        opt_bb_dense, opt_bb_sparse, bb_dense_params = make_optimizers_3f(
            wrapper.backbone, lr=lr_bb_adamw, lr_muon=lr_bb_muon, wd=0.05, engram_lr=lr_bb_adamw, engram_wd=0.0
        )
        base_bb_d = [g["lr"] for g in opt_bb_dense.param_groups]
        base_bb_s = [g["lr"] for g in opt_bb_sparse.param_groups] if opt_bb_sparse else []

    rng = np.random.default_rng(seed + (9100 if not unfreeze_backbone else 9200))
    N_tr = tr_docs.shape[0]
    warmup = max(40, int(0.08 * steps))
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    run_loss = 0.0
    run_cnt = 0

    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.10)
        cur_lr_mem = lr_mem * mult
        for pg in opt_norm.param_groups:
            pg["lr"] = cur_lr_mem
        if opt_bb_dense is not None:
            for g, blr in zip(opt_bb_dense.param_groups, base_bb_d):
                g["lr"] = blr * mult
        if opt_bb_sparse is not None:
            for g, blr in zip(opt_bb_sparse.param_groups, base_bb_s):
                g["lr"] = blr * mult

        idx = rng.integers(0, N_tr, size=batch_size)
        blk = tr_docs[idx]
        x_np = np.where(blk[:, :-1] < 0, 0, blk[:, :-1]).astype(np.int64)
        y_np = blk[:, 1:].astype(np.int64)
        valid = (y_np >= 0) & (blk[:, :-1] >= 0)
        valid[:, :PREFIX_LEN] = False  # Loss strictly on post-prefix tokens where Tier 2 is active!
        if not np.any(valid):
            continue

        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(np.where(valid, y_np, -100)).to(device)
        l1_b = torch.from_numpy(tr_l1[idx]).to(device)
        l2_b = torch.from_numpy(tr_l2[idx]).to(device)

        opt_norm.zero_grad(set_to_none=True)
        if opt_bb_dense is not None:
            opt_bb_dense.zero_grad(set_to_none=True)
        if opt_bb_sparse is not None:
            opt_bb_sparse.zero_grad(set_to_none=True)

        wrapper.train()
        logits, aux = wrapper.forward_with_session_ids(x, l1_b, l2_b, quant_override="none", train_banks=True)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        loss.backward()

        # Exact sparse per-expert AdamW on active banks!
        wrapper.bank_l1.sparse_adamw_step(aux["u1"], aux["wu1"].grad, aux["wd1"].grad, lr=cur_lr_mem, weight_decay=0.05)
        if wrapper.bank_l2 is not None and aux["u2"] is not None:
            wrapper.bank_l2.sparse_adamw_step(aux["u2"], aux["wu2"].grad, aux["wd2"].grad, lr=cur_lr_mem * 1.2, weight_decay=0.08)

        torch.nn.utils.clip_grad_norm_(wrapper.mem_norms.parameters(), 1.0)
        opt_norm.step()
        if opt_bb_dense is not None:
            torch.nn.utils.clip_grad_norm_(bb_dense_params, 1.0)
            opt_bb_dense.step()
        if opt_bb_sparse is not None:
            opt_bb_sparse.step()

        run_loss += float(loss.item())
        run_cnt += 1

        if step % 250 == 0 or step == steps:
            ev_v = eval_tier2_docs(wrapper, va_docs[:256], va_l1[:256], va_l2[:256], high_idf_mask, device, batch_size=8)
            dt = time.perf_counter() - t0
            avg_l = run_loss / max(1, run_cnt)
            run_loss = 0.0
            run_cnt = 0
            history.append({
                "step": step,
                "train_loss": round(avg_l, 4),
                "val_post_ppl": ev_v["post_prefix_ppl"],
                "val_rare_ppl": ev_v["rare_topic_ppl"],
                "sec": round(dt, 1),
            })
            print(
                f"  [{tag}] step {step:4d}/{steps} | loss={avg_l:.4f} | val_post_ppl={ev_v['post_prefix_ppl']:.3f} "
                f"| val_rare_ppl={ev_v['rare_topic_ppl']:.3f} ({dt:.1f}s)",
                flush=True,
            )

    sync_device(device)
    return {"steps": steps, "train_sec": round(time.perf_counter() - t0, 1), "history": history}


def run_tier2_hierarchical_suite(
    base_model_by_seed: dict[int, Gate5VLM],
    manifest: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    tmp_dir: Path,
    seeds: tuple[int, ...] = (42, 43),
    posthoc_steps: int = 1000,
    cotrain_steps: int = 500,
    batch_size: int = 16,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the complete 4-arm × 2-seed Apple `Hierarchical FFN-Memories` bake-off."""
    summary_path = out_dir / "summary_5v2_tier2_hier_ffn.json"
    if summary_path.exists() and not overwrite:
        print(f"[Reuse Tier 2 summary] {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print("\n=== Track 5V.2 Step 2.2: Clean-Room 2-Level Apple Hierarchical FFN-Memories (16 -> 256) ===", flush=True)
    tr_arr = np.memmap(manifest["tmp_files"]["train_bin"], dtype=np.uint16, mode="r")
    va_arr = np.fromfile(manifest["tmp_files"]["val_bin"], dtype=np.uint16)
    te_arr = np.fromfile(manifest["tmp_files"]["test_bin"], dtype=np.uint16)
    tr_off = np.load(manifest["tmp_files"]["train_doc_offsets"])
    va_off = np.load(manifest["tmp_files"]["val_doc_offsets"])
    te_off = np.load(manifest["tmp_files"]["test_doc_offsets"])

    tr_docs = _extract_doc_windows(tr_arr, tr_off, seq_len=512, min_len=128)
    va_docs = _extract_doc_windows(va_arr, va_off, seq_len=512, min_len=128)
    te_docs = _extract_doc_windows(te_arr, te_off, seq_len=512, min_len=128)
    print(f"  [Docs extracted] train={len(tr_docs):,} | val={len(va_docs):,} | test={len(te_docs):,} (min_len=128, prefix=64)", flush=True)

    # Fit leak-free prefix router STRICTLY on train_docs!
    router = HierarchicalPrefixRouter(vocab_size=8192, svd_dim=128, prefix_len=PREFIX_LEN)
    tree_meta = router.fit_train_only(tr_docs, seed=42)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    router.save_state(tmp_dir / "tier2_prefix_router.npz")
    print(
        f"  [16->256 Tree Fit Strictly on Train] {tree_meta['fit_sec']}s | L1 docs min/med/max="
        f"{tree_meta['l1_min_docs']}/{tree_meta['l1_median_docs']}/{tree_meta['l1_max_docs']} | "
        f"L2 empty={tree_meta['l2_empty_leaves']}",
        flush=True,
    )

    tr_l1, tr_l2 = router.route_prefixes(tr_docs)
    va_l1, va_l2 = router.route_prefixes(va_docs)
    te_l1, te_l2 = router.route_prefixes(te_docs)

    # High-IDF rare/topic token mask (top 25% highest-IDF tokens computed strictly from train IDF!)
    assert router.idf is not None
    idf_thresh = float(np.percentile(router.idf, 75.0))
    high_idf_mask = router.idf >= idf_thresh

    # Deterministic deranged/shuffled cluster IDs for routing-specialization ablation!
    rng_shuf = np.random.default_rng(202695)
    te_l1_wrong = (te_l1 + rng_shuf.integers(1, N_L1, size=len(te_l1))) % N_L1
    te_l2_wrong = te_l1_wrong * N_L2_PER_L1 + rng_shuf.integers(0, N_L2_PER_L1, size=len(te_l2))

    per_seed_records: list[dict[str, Any]] = []
    for seed in seeds:
        seed_path = out_dir / f"t2_step22_tier2_hier_s{seed}.json"
        if seed_path.exists() and not overwrite:
            per_seed_records.append(json.loads(seed_path.read_text(encoding="utf-8")))
            continue

        base_m = base_model_by_seed[seed].to(device).eval()
        # 1. Arm 1: `5v_tier2_base` (Frozen 28.65M champ_g6, no FFN-Memories)
        ev_base_fp32 = eval_tier2_docs(base_m, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "none")
        ev_base_w4 = eval_tier2_docs(base_m, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "w4a8_all")
        print(
            f"  [s{seed} 5v_tier2_base] test_post FP32={ev_base_fp32['post_prefix_ppl']:.3f} "
            f"| W4={ev_base_w4['post_prefix_ppl']:.3f} | rare={ev_base_fp32['rare_topic_ppl']:.3f}",
            flush=True,
        )

        # 2. Arm 2: `5v_tier2_generic_ctrl` (Iso-active-param 1 shared FFN-Memory, NO routing!)
        w_gen = Tier2HierarchicalMemoryWrapper(base_m, mode="generic", seed=seed).to(device)
        # Verify step-0 zero-init W_down=0 gives exact 0.00e+00 diff vs base!
        with torch.no_grad():
            x0 = torch.from_numpy(np.where(te_docs[:2, :-1] < 0, 0, te_docs[:2, :-1])).long().to(device)
            z0 = torch.zeros(2, dtype=torch.long, device=device)
            lg_z0, _ = w_gen.forward_with_session_ids(x0, z0, z0)
            init_diff_gen = float((lg_z0 - base_m(x0)).abs().max().item())
        assert init_diff_gen == 0.0, f"Non-zero W_down=0 init diff: {init_diff_gen}"

        tr_gen = _train_tier2_arm(
            w_gen, tr_docs, tr_l1, tr_l2, va_docs, va_l1, va_l2, high_idf_mask,
            device, steps=posthoc_steps, batch_size=batch_size, lr_mem=2.5e-3,
            unfreeze_backbone=False, seed=seed, tag=f"5v_tier2_generic_ctrl s{seed}",
        )
        ev_gen_fp32 = eval_tier2_docs(w_gen, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "none")
        ev_gen_w4 = eval_tier2_docs(w_gen, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "w4a8_all")
        acct_gen = w_gen.accounting()
        del w_gen
        if device.type == "mps":
            torch.mps.empty_cache()

        # 3. Arm 3: `5v_tier2_hier_posthoc` (16 -> 256 Hierarchical FFN-Memories on 100% FROZEN champ_g6!)
        w_hier = Tier2HierarchicalMemoryWrapper(base_m, mode="hierarchical", seed=seed).to(device)
        causal_check = verify_tier2_zero_causal_leak(w_hier, router, te_docs, device)
        tr_hier = _train_tier2_arm(
            w_hier, tr_docs, tr_l1, tr_l2, va_docs, va_l1, va_l2, high_idf_mask,
            device, steps=posthoc_steps, batch_size=batch_size, lr_mem=3.0e-3,
            unfreeze_backbone=False, seed=seed, tag=f"5v_tier2_hier_posthoc s{seed}",
        )
        ev_hier_fp32 = eval_tier2_docs(w_hier, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "none")
        ev_hier_w4 = eval_tier2_docs(w_hier, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "w4a8_all")
        ev_hier_wrong = eval_tier2_docs(w_hier, te_docs, te_l1_wrong, te_l2_wrong, high_idf_mask, device, 8, "none")
        acct_hier = w_hier.accounting()

        # Verify causal check AFTER training (non-zero W_down!)
        causal_check_post = verify_tier2_zero_causal_leak(w_hier, router, te_docs, device)

        # Save lightweight s42 audit checkpoint (L1 bank + sample L2 leaves + mem_norms) for CPU audit!
        if seed == 42:
            torch.save(
                {
                    "mem_norms": {k: v.cpu().half() for k, v in w_hier.mem_norms.state_dict().items()},
                    "l1_w_up": w_hier.bank_l1.w_up.cpu().half(),
                    "l1_w_down": w_hier.bank_l1.w_down.cpu().half(),
                    "l2_w_up_head16": w_hier.bank_l2.w_up[:16].cpu().half(),
                    "l2_w_down_head16": w_hier.bank_l2.w_down[:16].cpu().half(),
                },
                str(tmp_dir / "tier2_hier_posthoc_s42_audit.pt"),
            )

        # 4. Arm 4: `5v_tier2_hier_cotrain` (Apple anchor-first -> co-train: unfreeze cloned backbone!)
        bb_clone = copy.deepcopy(base_m).to(device)
        w_hier.backbone = bb_clone
        tr_co = _train_tier2_arm(
            w_hier, tr_docs, tr_l1, tr_l2, va_docs, va_l1, va_l2, high_idf_mask,
            device, steps=cotrain_steps, batch_size=batch_size, lr_mem=1.5e-3,
            unfreeze_backbone=True, lr_bb_adamw=3e-4, lr_bb_muon=3e-3, seed=seed, tag=f"5v_tier2_hier_cotrain s{seed}",
        )
        ev_co_fp32 = eval_tier2_docs(w_hier, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "none")
        ev_co_w4 = eval_tier2_docs(w_hier, te_docs, te_l1, te_l2, high_idf_mask, device, 8, "w4a8_all")
        ev_co_wrong = eval_tier2_docs(w_hier, te_docs, te_l1_wrong, te_l2_wrong, high_idf_mask, device, 8, "none")

        rec = {
            "seed": seed,
            "tree_meta": tree_meta,
            "accounting_generic": acct_gen,
            "accounting_hier": acct_hier,
            "zero_init_diff": init_diff_gen,
            "causal_leak_audit": causal_check_post,
            "arms": {
                "5v_tier2_base": {"test_fp32": ev_base_fp32, "test_w4_all": ev_base_w4},
                "5v_tier2_generic_ctrl": {"train": tr_gen, "test_fp32": ev_gen_fp32, "test_w4_all": ev_gen_w4},
                "5v_tier2_hier_posthoc": {
                    "train": tr_hier,
                    "test_fp32": ev_hier_fp32,
                    "test_w4_all": ev_hier_w4,
                    "test_wrong_cluster_ablation_fp32": ev_hier_wrong,
                },
                "5v_tier2_hier_cotrain": {
                    "train": tr_co,
                    "test_fp32": ev_co_fp32,
                    "test_w4_all": ev_co_w4,
                    "test_wrong_cluster_ablation_fp32": ev_co_wrong,
                },
            },
        }
        dump_json_strict(seed_path, rec)
        per_seed_records.append(rec)
        print(
            f"  [DONE Tier 2 s{seed}] Base={ev_base_fp32['post_prefix_ppl']:.3f} | Generic={ev_gen_fp32['post_prefix_ppl']:.3f} "
            f"| HierPost={ev_hier_fp32['post_prefix_ppl']:.3f} (wrong={ev_hier_wrong['post_prefix_ppl']:.3f}) "
            f"| HierCo={ev_co_fp32['post_prefix_ppl']:.3f} (W4={ev_co_w4['post_prefix_ppl']:.3f})",
            flush=True,
        )
        del w_hier, bb_clone
        if device.type == "mps":
            torch.mps.empty_cache()

    # Aggregate 2-seed means
    agg: dict[str, Any] = {}
    for arm in ("5v_tier2_base", "5v_tier2_generic_ctrl", "5v_tier2_hier_posthoc", "5v_tier2_hier_cotrain"):
        agg[arm] = {
            "test_post_fp32_ppl": round(float(np.mean([r["arms"][arm]["test_fp32"]["post_prefix_ppl"] for r in per_seed_records])), 3),
            "test_post_w4_ppl": round(float(np.mean([r["arms"][arm]["test_w4_all"]["post_prefix_ppl"] for r in per_seed_records])), 3),
            "test_full_fp32_ppl": round(float(np.mean([r["arms"][arm]["test_fp32"]["full_doc_ppl"] for r in per_seed_records])), 3),
            "test_rare_fp32_ppl": round(float(np.mean([r["arms"][arm]["test_fp32"]["rare_topic_ppl"] for r in per_seed_records])), 3),
            "test_rare_w4_ppl": round(float(np.mean([r["arms"][arm]["test_w4_all"]["rare_topic_ppl"] for r in per_seed_records])), 3),
        }
        if "test_wrong_cluster_ablation_fp32" in per_seed_records[0]["arms"][arm]:
            agg[arm]["test_wrong_cluster_post_fp32_ppl"] = round(
                float(np.mean([r["arms"][arm]["test_wrong_cluster_ablation_fp32"]["post_prefix_ppl"] for r in per_seed_records])), 3
            )

    gen_fp32 = agg["5v_tier2_generic_ctrl"]["test_post_fp32_ppl"]
    gen_w4 = agg["5v_tier2_generic_ctrl"]["test_post_w4_ppl"]
    hp_fp32 = agg["5v_tier2_hier_posthoc"]["test_post_fp32_ppl"]
    hp_w4 = agg["5v_tier2_hier_posthoc"]["test_post_w4_ppl"]
    hc_fp32 = agg["5v_tier2_hier_cotrain"]["test_post_fp32_ppl"]
    hc_w4 = agg["5v_tier2_hier_cotrain"]["test_post_w4_ppl"]

    hp_vs_gen_fp32_pct = round(100.0 * (gen_fp32 - hp_fp32) / max(gen_fp32, 1e-6), 2)
    hp_vs_gen_w4_pct = round(100.0 * (gen_w4 - hp_w4) / max(gen_w4, 1e-6), 2)
    hc_vs_gen_fp32_pct = round(100.0 * (gen_fp32 - hc_fp32) / max(gen_fp32, 1e-6), 2)
    hc_vs_gen_w4_pct = round(100.0 * (gen_w4 - hc_w4) / max(gen_w4, 1e-6), 2)

    h5v2a_posthoc_pass = bool(hp_vs_gen_fp32_pct >= 2.0 and hp_vs_gen_w4_pct >= 2.0)
    h5v2a_cotrain_pass = bool(hc_vs_gen_fp32_pct >= 2.0 and hc_vs_gen_w4_pct >= 2.0)

    summary = {
        "step": "5V.2_step_2_2_tier2_hierarchical_ffn",
        "hypothesis": "H5V.2a",
        "seeds": list(seeds),
        "tree_meta": tree_meta,
        "accounting_hier": per_seed_records[0]["accounting_hier"],
        "accounting_generic": per_seed_records[0]["accounting_generic"],
        "arms_2seed_mean": agg,
        "gains_vs_generic_ctrl_pct": {
            "hier_posthoc_fp32_pct": hp_vs_gen_fp32_pct,
            "hier_posthoc_w4_pct": hp_vs_gen_w4_pct,
            "hier_cotrain_fp32_pct": hc_vs_gen_fp32_pct,
            "hier_cotrain_w4_pct": hc_vs_gen_w4_pct,
        },
        "h5v2a_posthoc_pass": h5v2a_posthoc_pass,
        "h5v2a_cotrain_pass": h5v2a_cotrain_pass,
        "h5v2a_pass": bool(h5v2a_posthoc_pass or h5v2a_cotrain_pass),
        "per_seed_files": [str(out_dir / f"t2_step22_tier2_hier_s{s}.json") for s in seeds],
    }
    dump_json_strict(summary_path, summary)
    print(
        f"\n=== Tier 2 Hierarchical FFN-Memories COMPLETE | HierPost vs Gen: FP32={hp_vs_gen_fp32_pct:+.2f}%, W4={hp_vs_gen_w4_pct:+.2f}% "
        f"| HierCo vs Gen: FP32={hc_vs_gen_fp32_pct:+.2f}%, W4={hc_vs_gen_w4_pct:+.2f}% | H5V.2a PASS={summary['h5v2a_pass']} ===",
        flush=True,
    )
    return summary
