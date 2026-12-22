"""Phase 1.5 Bake-Off: Math Pillar #4 (Spectral State-Space / Hankel STU) & Edge Primitives.

A rigorous 5-arm x 3-seed (seeds 42, 43, 44) parameter-matched (~12.6M) ablation on the exact
Suite 2 v2 WikiText-103 8k BPE harness (1,500 steps, 12.3M tokens, full 282,624-token val split,
HybridMuon lr_muon=0.025 / lr_adamw=3e-3):

  A_baseline_attn_swiglu   : Verified Suite 2 v2 champion (6x QK-Norm RoPE GQA + SwiGLU)
  B_spectral_stu_all       : Pure Math Pillar #4 (6x Spectral Transform Unit: top-K Hankel
                             eigenvector causal FFT filters + local causal conv + gate + SwiGLU)
  C_hybrid_stu_attn        : 4x Spectral STU (layers 0,1,3,4) + 2x Full QK-Norm Attn (layers 2,5)
  D_nanochat_attn_relu2    : 6x QK-Norm Attn + resid_lambdas + x0_lambdas + param-matched ReLU^2 FFN
  E_hybrid_stu_nanochat    : 4x Spectral STU + 2x QK-Norm Attn + resid_lambdas + x0_lambdas + ReLU^2

Evaluates FP32 Val PPL, zero-shot plain CQ4 / RS1-CQ4 / E8-4bit Val PPL, weight spectral rank,
and training/eval throughput (tok/s). Includes an explicit strict-causality test on SpectralSTU!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from math_for_llms.lattice_quant import (
    LLOYD_MAX_16,
    double_rht_matrix,
    random_sign_hadamard,
    single_rs_hadamard,
)
from math_for_llms.models import (
    CausalSelfAttention,
    LMConfig,
    QuantLinear,
    RMSNorm,
    SwiGLUMLP,
    _hadamard_matrix,
    apply_weight_qat_ste,
)
from math_for_llms.optimizers import HybridMuon
from math_for_llms.train_lm import cosine_lr_mult, get_batch, measure_weight_geometry, resolve_data_dir

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "results" / "phase15_bakeoff"


# ---------------------------------------------------------------------------
# Math Pillar #4: Spectral Transform Unit (STU — Hazan et al. Hankel Filters)
# ---------------------------------------------------------------------------

def compute_hankel_spectral_filters(seq_len: int, num_filters: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-K eigenvectors of the exact linear dynamical system Hankel matrix Z.

    Z_{i,j} = 2 / ((i + j + 1)^3 - (i + j + 1)) for i, j in {1..L}, which is the exact
    Gram matrix of impulse responses {alpha^t}_{alpha in [0, 1]}! Its eigenvalues decay
    exponentially, so K=24 universal filters span all stable linear recurrences up to L.
    Returns:
        phi: (K, L) real filter bank scaled by sigma_k^(1/4) (per Hazan et al. STU).
        eigs: (K,) top eigenvalues.
    """
    idx = np.arange(1, seq_len + 1, dtype=np.float64)
    s = idx[:, None] + idx[None, :]  # i + j in [2, 2L]
    # Exact closed form: \int_0^1 (1 - a^2) a^{i+j-2} ... = 2 / ((i+j)^3 - (i+j))
    Z = 2.0 / (s**3 - s)
    evals, evecs = np.linalg.eigh(Z)
    top_eigs = evals[-num_filters:][::-1].copy()
    top_vecs = evecs[:, -num_filters:][:, ::-1].T.copy()  # (K, L)
    # Deterministic sign canonicalization: make first entry positive
    signs = np.where(top_vecs[:, 0] >= 0, 1.0, -1.0)[:, None]
    top_vecs = top_vecs * signs
    # Scale filters by lambda^(1/4) as in Spectral SSM / STU
    phi = top_vecs * (np.maximum(top_eigs, 1e-12)[:, None] ** 0.25)
    return torch.from_numpy(phi.astype(np.float32)), torch.from_numpy(top_eigs.astype(np.float32))


class ReLUSquaredMLP(nn.Module):
    """Parameter-matched ReLU^2 (Squared ReLU) FFN (2 matrices vs SwiGLU's 3)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_up = QuantLinear(dim, hidden, tag="mlp")
        self.w_down = QuantLinear(hidden, dim, tag="mlp")

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        h = F.relu(self.w_up(x, quant_ctx))
        return self.w_down(h * h, quant_ctx)


class SpectralSTU(nn.Module):
    """Causal Spectral Transform Unit (Math Pillar #4: Hankel Spectral Filter + Local Conv).

    Matches CausalSelfAttention's parameter budget (~393k params at dim=384, heads=6, kv_heads=2):
      - in_proj:  dim -> 2 * d_proj (u_in + SiLU gate), plus spectral bank projection
      - Exact causal FFT convolution with K universal Hankel filters (both standard + alternating-sign
        branch to cover negative real eigenvalues [-1, 0] as well as [0, 1]!)
      - Short causal depthwise conv (k=4) for sharp local n-gram features
      - out_proj: d_proj -> dim (QuantLinear so CQ4/RS1 quantization applies uniformly!)
    """

    def __init__(self, dim: int, seq_len: int, num_filters: int = 24, d_inner: int = 256):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.num_filters = num_filters
        self.d_inner = d_inner

        # Input projection to low-rank spectral channel + multiplicative gate
        self.u_proj = QuantLinear(dim, d_inner, tag="attn")
        self.g_proj = QuantLinear(dim, d_inner, tag="attn")
        # Short causal local depthwise conv (kernel_size=4)
        self.local_conv = nn.Conv1d(d_inner, d_inner, kernel_size=4, padding=3, groups=d_inner, bias=True)
        # Learnable per-filter channel mixing (plus & minus alternating-sign spectral branches)
        # Shapes: (K, d_inner) diagonal-in-channel spectral weights + low-rank cross-channel mix
        self.m_plus = nn.Parameter(torch.randn(num_filters, d_inner) * (0.5 / math.sqrt(num_filters)))
        self.m_minus = nn.Parameter(torch.randn(num_filters, d_inner) * (0.5 / math.sqrt(num_filters)))
        # Cross-channel projection matching attention's ~393k params (u_proj + g_proj + mix + o_proj)
        self.mix_proj = QuantLinear(d_inner, d_inner, tag="attn")
        self.o_proj = QuantLinear(d_inner, dim, tag="attn")

        phi, _ = compute_hankel_spectral_filters(seq_len, num_filters=num_filters)
        # Precompute rfft of zero-padded filters of length 2*seq_len for exact causal linear conv
        fft_len = 2 * seq_len
        self.fft_len = fft_len
        phi_fft = torch.fft.rfft(phi, n=fft_len, dim=-1)  # (K, fft_len//2 + 1) complex64
        self.register_buffer("phi_fft", phi_fft, persistent=False)
        alt = torch.tensor([1.0 if (t % 2 == 0) else -1.0 for t in range(seq_len)], dtype=torch.float32)
        self.register_buffer("alt_sign", alt, persistent=False)

    def forward(self, x: torch.Tensor, quant_ctx: dict | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        u = self.u_proj(x, quant_ctx)  # (B, T, d_inner)
        g = F.silu(self.g_proj(x, quant_ctx))

        # 1. Exact causal local conv (crop trailing padding to length T)
        u_loc = self.local_conv(u.transpose(1, 2))[..., :T].transpose(1, 2)

        # 2. Exact causal FFT convolution via frequency-domain linearity contraction:
        #    sum_k m_{k,d} * irfft(U * phi_k) == irfft(U * (sum_k phi_k * m_{k,d}))
        #    24x less VRAM & 24x fewer IFFTs, mathematically identical to machine precision!
        u_f = u.float()
        eff_pos = torch.matmul(self.phi_fft.T, self.m_plus.to(self.phi_fft.dtype))    # (F, d_inner)
        eff_neg = torch.matmul(self.phi_fft.T, self.m_minus.to(self.phi_fft.dtype))   # (F, d_inner)

        U_fft = torch.fft.rfft(u_f, n=self.fft_len, dim=1)                            # (B, F, d_inner)
        spec_pos = torch.fft.irfft(U_fft * eff_pos[None, :, :], n=self.fft_len, dim=1)[:, :T, :]

        # Alternating-sign branch covers negative real eigenvalues [-1, 0]: alt * (phi * (alt * u))
        alt = self.alt_sign[:T][None, :, None]
        U_alt_fft = torch.fft.rfft(u_f * alt, n=self.fft_len, dim=1)
        spec_neg = torch.fft.irfft(U_alt_fft * eff_neg[None, :, :], n=self.fft_len, dim=1)[:, :T, :] * alt

        spec = spec_pos + spec_neg
        h = self.mix_proj((u_loc + spec).to(x.dtype), quant_ctx)
        return self.o_proj(h * g, quant_ctx)


@dataclass
class BakeoffConfig:
    vocab_size: int = 8192
    seq_len: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 64
    mlp_hidden: int = 1024
    rope_theta: float = 10000.0
    # layer pattern: string of length `layers`, each char 'A' (QK-Norm Attn) or 'S' (Spectral STU)
    layer_pattern: str = "AAAAAA"
    # swiglu | relu2
    mlp_mode: str = "swiglu"
    # nanochat learned residual & x0 skip scalars
    use_resid_x0_lambdas: bool = False
    stu_filters: int = 24
    stu_inner: int = 256


class BakeoffBlock(nn.Module):
    def __init__(self, cfg: BakeoffConfig, layer_idx: int):
        super().__init__()
        self.kind = cfg.layer_pattern[layer_idx]
        self.norm1 = RMSNorm(cfg.dim)
        if self.kind == "A":
            lm_cfg = LMConfig(
                vocab_size=cfg.vocab_size,
                seq_len=cfg.seq_len,
                dim=cfg.dim,
                layers=cfg.layers,
                heads=cfg.heads,
                kv_heads=cfg.kv_heads,
                head_dim=cfg.head_dim,
                mlp_hidden=cfg.mlp_hidden,
                rope_theta=cfg.rope_theta,
                norm_mode="qk_rmsnorm",
            )
            self.mixer = CausalSelfAttention(lm_cfg)
        elif self.kind == "S":
            self.mixer = SpectralSTU(cfg.dim, cfg.seq_len, num_filters=cfg.stu_filters, d_inner=cfg.stu_inner)
        else:
            raise ValueError(f"Unknown layer kind: {self.kind}")

        self.norm2 = RMSNorm(cfg.dim)
        if cfg.mlp_mode == "swiglu":
            self.mlp = SwiGLUMLP(cfg.dim, cfg.mlp_hidden, hyperspherical=False)
        elif cfg.mlp_mode == "relu2":
            # Exact param match to SwiGLU (3 * dim * mlp_hidden == 2 * dim * relu2_hidden)
            relu2_hidden = (3 * cfg.mlp_hidden) // 2
            self.mlp = ReLUSquaredMLP(cfg.dim, relu2_hidden)
        else:
            raise ValueError(cfg.mlp_mode)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, quant_ctx: dict | None) -> torch.Tensor:
        if self.kind == "A":
            h = h + self.mixer(self.norm1(h), cos, sin, quant_ctx)
        else:
            h = h + self.mixer(self.norm1(h), quant_ctx)
        h = h + self.mlp(self.norm2(h), quant_ctx)
        return h


class BakeoffLM(nn.Module):
    def __init__(self, cfg: BakeoffConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([BakeoffBlock(cfg, i) for i in range(cfg.layers)])
        self.final_norm = RMSNorm(cfg.dim)

        if cfg.use_resid_x0_lambdas:
            self.resid_lambdas = nn.Parameter(torch.ones(cfg.layers))
            self.x0_lambdas = nn.Parameter(torch.zeros(cfg.layers))
        else:
            self.resid_lambdas = None
            self.x0_lambdas = None

        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        t = torch.arange(cfg.seq_len, dtype=torch.float32)
        ang = torch.outer(t, freqs)
        self.register_buffer("rope_cos", torch.cos(ang), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang), persistent=False)

        H = torch.from_numpy(_hadamard_matrix(128))
        self.register_buffer("cq_H", H, persistent=False)
        self.register_buffer("cq_R1", single_rs_hadamard(H), persistent=False)
        self.register_buffer("cq_R_rand", random_sign_hadamard(H, seed=2026), persistent=False)
        self.register_buffer("cq_R2", double_rht_matrix(H), persistent=False)
        self.register_buffer("cq_cb", LLOYD_MAX_16.clone() / math.sqrt(128.0), persistent=False)
        self.beta_e8_4 = 3.1708
        self.beta_e8_3 = 1.7198

    def quant_ctx(self, override_mode: str | None = None, scope: str = "all") -> dict:
        return {
            "mode": override_mode if override_mode is not None else "none",
            "scope": scope,
            "H": self.cq_H,
            "R1": self.cq_R1,
            "R_rand": self.cq_R_rand,
            "R2": self.cq_R2,
            "cb": self.cq_cb,
            "beta_e8_4": self.beta_e8_4,
            "beta_e8_3": self.beta_e8_3,
        }

    def forward(self, tokens: torch.Tensor, quant_override: str | None = None, quant_scope: str = "all") -> torch.Tensor:
        qctx = self.quant_ctx(quant_override, scope=quant_scope)
        emb_w = self.tok_emb.weight
        if qctx["mode"] != "none" and quant_scope in ("all", "tok_emb_only"):
            emb_w = apply_weight_qat_ste(emb_w, qctx)
        h = F.embedding(tokens, emb_w)
        x0 = h
        for i, blk in enumerate(self.blocks):
            if self.resid_lambdas is not None:
                h = self.resid_lambdas[i] * h + self.x0_lambdas[i] * x0
            h = blk(h, self.rope_cos, self.rope_sin, qctx)
        x = self.final_norm(h)
        return F.linear(x, emb_w)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def verify_strict_causality(device: torch.device) -> None:
    """Assert SpectralSTU has ZERO future-token leakage across every prefix t."""
    torch.manual_seed(0)
    stu = SpectralSTU(dim=64, seq_len=64, num_filters=16, d_inner=48).to(device).eval()
    x1 = torch.randn(2, 64, 64, device=device)
    x2 = x1.clone()
    # Mutate all tokens from t=23 onward
    x2[:, 23:, :] = torch.randn_like(x2[:, 23:, :]) * 5.0
    with torch.no_grad():
        y1 = stu(x1)
        y2 = stu(x2)
    max_leak = float((y1[:, :23, :] - y2[:, :23, :]).abs().max().item())
    max_future_diff = float((y1[:, 23:, :] - y2[:, 23:, :]).abs().max().item())
    assert max_leak < 1e-5, f"CAUSALITY VIOLATION in SpectralSTU: max_leak={max_leak}"
    assert max_future_diff > 1e-2, f"SpectralSTU ignored mutated input: diff={max_future_diff}"
    print(f"[Causality Check PASS] SpectralSTU max_prefix_leak={max_leak:.2e} | future_diff={max_future_diff:.3f}", flush=True)


def make_hybrid_muon(model: BakeoffLM, lr: float, lr_muon: float, wd: float) -> HybridMuon:
    muon_p, adamw_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "tok_emb" not in n and min(p.shape) >= 16:
            muon_p.append(p)
        else:
            adamw_p.append(p)
    return HybridMuon(muon_params=muon_p, adamw_params=adamw_p, lr_muon=lr_muon, lr_adamw=lr, weight_decay=wd, mode="muon")


@torch.no_grad()
def eval_full_val(model: BakeoffLM, val_arr: np.memmap, seq_len: int, batch_size: int, device: torch.device, quant_override: str | None = None) -> tuple[float, int]:
    model.eval()
    tot_loss = 0.0
    n_batches = (len(val_arr) - 1) // (batch_size * seq_len)
    for b in range(n_batches):
        base = b * batch_size * seq_len
        xs = [val_arr[base + k * seq_len : base + (k + 1) * seq_len] for k in range(batch_size)]
        ys = [val_arr[base + k * seq_len + 1 : base + (k + 1) * seq_len + 1] for k in range(batch_size)]
        x = torch.from_numpy(np.stack(xs).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack(ys).astype(np.int64)).to(device)
        logits = model(x, quant_override=quant_override)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        tot_loss += float(loss.item())
    model.train()
    return tot_loss / max(1, n_batches), n_batches * batch_size * seq_len


ARMS: dict[str, BakeoffConfig] = {
    "A_baseline_attn_swiglu": BakeoffConfig(layer_pattern="AAAAAA", mlp_mode="swiglu", use_resid_x0_lambdas=False),
    "B_spectral_stu_all":     BakeoffConfig(layer_pattern="SSSSSS", mlp_mode="swiglu", use_resid_x0_lambdas=False, stu_filters=24, stu_inner=256),
    "C_hybrid_stu_attn":      BakeoffConfig(layer_pattern="SSASSA", mlp_mode="swiglu", use_resid_x0_lambdas=False, stu_filters=24, stu_inner=256),
    "D_nanochat_attn_relu2":  BakeoffConfig(layer_pattern="AAAAAA", mlp_mode="relu2",  use_resid_x0_lambdas=True),
    "E_hybrid_stu_nanochat":  BakeoffConfig(layer_pattern="SSASSA", mlp_mode="relu2",  use_resid_x0_lambdas=True,  stu_filters=24, stu_inner=256),
    "F_attn_swiglu_x0":       BakeoffConfig(layer_pattern="AAAAAA", mlp_mode="swiglu", use_resid_x0_lambdas=True),
    "G_hybrid_stu_swiglu_x0": BakeoffConfig(layer_pattern="SSASSA", mlp_mode="swiglu", use_resid_x0_lambdas=True,  stu_filters=24, stu_inner=256),
}


def run_one(arm: str, cfg: BakeoffConfig, seed: int, steps: int, out_dir: Path, data_dir: Path, device: torch.device) -> dict:
    run_name = f"{arm}_s{seed}"
    out_file = out_dir / f"{run_name}.json"
    if out_file.exists():
        print(f"  [Skip existing] {run_name}", flush=True)
        return json.loads(out_file.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_arr = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed + 9999)

    model = BakeoffLM(cfg).to(device)
    n_params = model.param_count()
    opt = make_hybrid_muon(model, lr=3e-3, lr_muon=0.025, wd=0.01)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warmup = max(50, int(0.08 * steps))
    batch_size = 32

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        mult = cosine_lr_mult(step - 1, warmup, steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult
        x, y = get_batch(train_arr, batch_size, cfg.seq_len, rng, device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    tok_s = (steps * batch_size * cfg.seq_len) / max(1e-6, wall_s)

    # Full 282,624-token val evaluation (FP32 + CQ4 + RS1-CQ4 + E8-4bit)
    fp_loss, val_toks = eval_full_val(model, val_arr, cfg.seq_len, batch_size, device, quant_override="none")
    fp_ppl = math.exp(min(20.0, fp_loss))

    q_evals = {}
    for qm in ("cq4", "rs1_cq4", "e8_4bit"):
        ql, _ = eval_full_val(model, val_arr, cfg.seq_len, batch_size, device, quant_override=qm)
        q_evals[qm] = {"val_loss": round(ql, 5), "val_ppl": round(math.exp(min(20.0, ql)), 3)}

    geom = measure_weight_geometry(model)
    lambdas_info = None
    if model.resid_lambdas is not None:
        lambdas_info = {
            "resid_lambdas": [round(float(v), 4) for v in model.resid_lambdas.detach().cpu().tolist()],
            "x0_lambdas": [round(float(v), 4) for v in model.x0_lambdas.detach().cpu().tolist()],
        }

    res = {
        "run_name": run_name,
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "steps": steps,
        "train_tokens": steps * batch_size * cfg.seq_len,
        "val_tokens": val_toks,
        "wall_s": round(wall_s, 1),
        "train_tok_s": round(tok_s, 0),
        "final_val_loss": round(fp_loss, 5),
        "final_val_ppl": round(fp_ppl, 3),
        "quant_evals": q_evals,
        "weight_geometry": geom,
        "lambdas": lambdas_info,
        "config": asdict(cfg),
    }
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  [{run_name:28s}] params={n_params/1e6:.2f}M | FP32={fp_ppl:6.2f} | "
        f"CQ4={q_evals['cq4']['val_ppl']:6.2f} | RS1={q_evals['rs1_cq4']['val_ppl']:6.2f} | "
        f"E8={q_evals['e8_4bit']['val_ppl']:6.2f} | {tok_s:,.0f} tok/s ({wall_s:.0f}s)",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--arms", type=str, nargs="+", default=list(ARMS.keys()))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verify_strict_causality(device)

    print("\nParameter counts per arm:")
    for name in args.arms:
        m = BakeoffLM(ARMS[name])
        print(f"  {name:26s}: {m.param_count():,} ({m.param_count()/1e6:.3f}M)")
    if args.check_only:
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(None)
    print(f"\n[Phase 1.5 Bake-Off] device={device} | data={data_dir} | steps={args.steps} | seeds={args.seeds}", flush=True)

    all_runs = []
    for arm in args.arms:
        for seed in args.seeds:
            all_runs.append(run_one(arm, ARMS[arm], seed, args.steps, out_dir, data_dir, device))

    # Aggregate 3-seed summary table
    summary = {}
    print("\n=== Phase 1.5 Summary (3-Seed Mean +/- Std, Full 282,624-Token Val) ===", flush=True)
    for arm in args.arms:
        items = [r for r in all_runs if r["arm"] == arm]
        fp = [r["final_val_ppl"] for r in items]
        cq4 = [r["quant_evals"]["cq4"]["val_ppl"] for r in items]
        rs1 = [r["quant_evals"]["rs1_cq4"]["val_ppl"] for r in items]
        e8 = [r["quant_evals"]["e8_4bit"]["val_ppl"] for r in items]
        tps = [r["train_tok_s"] for r in items]
        ddof = 1 if len(items) > 1 else 0
        summary[arm] = {
            "n_seeds": len(items),
            "params": items[0]["params"],
            "fp_ppl_mean": round(float(np.mean(fp)), 2),
            "fp_ppl_std": round(float(np.std(fp, ddof=ddof)), 2),
            "cq4_ppl_mean": round(float(np.mean(cq4)), 2),
            "rs1_ppl_mean": round(float(np.mean(rs1)), 2),
            "e8_ppl_mean": round(float(np.mean(e8)), 2),
            "tok_s_mean": round(float(np.mean(tps)), 0),
        }
        s = summary[arm]
        print(
            f"  {arm:26s} | {s['params']/1e6:5.2f}M | FP32={s['fp_ppl_mean']:5.2f} +/- {s['fp_ppl_std']:.2f} "
            f"| CQ4={s['cq4_ppl_mean']:5.2f} | RS1={s['rs1_ppl_mean']:5.2f} | E8={s['e8_ppl_mean']:5.2f} | {s['tok_s_mean']:,.0f} tok/s",
            flush=True,
        )

    (out_dir / "summary_phase15.json").write_text(json.dumps({"summary": summary, "runs": all_runs}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'summary_phase15.json'}", flush=True)


if __name__ == "__main__":
    main()
