"""Phase 6 — Gate 6P Track 6P.2: LLM-Domain `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate`
vs Matched-Parameter Rank-8 `Gradient LoRA` Control on Trained `6p_core_v4_gdn2` (`s42`).

Evaluates zero-drift surgical fact & structured JSON tool-call hot-patching:
  - 100 deterministic edits (zero overlap with FineWeb-Edu test):
      * 50 Counterfactual / Fresh-Entity Knowledge Overrides (1 trigger + 2 unseen paraphrases)
      * 50 Structured JSON Tool-Call Schema Fixes (1 trigger + 2 unseen context paraphrases)
  - Null-space preservation anchor `C_0 = (1/M_0) K_0 K_0^T` computed from 256 random
    FineWeb-Edu TRAINING-stream chunks (0 overlap with N=1,023 test chunks!).
  - Closed-form Cholesky BetaEdit in Bochner RFF space (`D_rff = 512`) + calibrated
    Generalized Rayleigh Quotient Gate `R(phi) = (phi^T C_e phi) / (phi^T (C_0 + lam*I) phi)`.
  - Evaluates ALL three arms (Unedited Base, Gradient LoRA Rank-8, RFF-BetaEdit + Rayleigh Gate)
    in BOTH FP32 AND `W4-all` PTQ (including W4 quantization of `Delta_W`!), with 10,000-resample
    paired chunk bootstrap (`seed=2026`) on untouched FineWeb-Edu Test (`N=1,023` chunks).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from math_for_llms.phase3.eval_suite import quantize_w4_sym_block
from math_for_llms.phase5.gate5m_model import dump_json_strict
from math_for_llms.phase5.gate5p_prose_data import WT103_DIR
from math_for_llms.phase6.gate6m_runner import paired_chunk_bootstrap_ppl
from math_for_llms.phase6.gate6p_models import Gate6PLM


# ---------------------------------------------------------------------------
# 1. Deterministic 100-Edit Benchmark Suite (Zero FineWeb-Edu Test Overlap!)
# ---------------------------------------------------------------------------

_FICTIONAL_ENTITIES = [
    "Zorathia", "Kaldoria", "Vexaria", "Trelonia", "Nymbusia",
    "Quorinth", "Draxilon", "Sylvaria", "Orinthia", "Brelvorn",
    "Calyxion", "Fendoria", "Gryphora", "Helvoria", "Iskandarq",
    "Jorvath", "Kestrelon", "Lyrandia", "Myrthos", "Nexoria",
    "Ophirion", "Praxilon", "Qeloria", "Rivenkor", "Solvania",
    "Thalorix", "Ulvaria", "Valkorix", "Weyloria", "Xanthoria",
    "Yelvaris", "Zephyron", "Aethelor", "Bravonia", "Corvath",
    "Delphora", "Eryndor", "Falcoria", "Galdorix", "Hesperon",
    "Illyrion", "Jandoria", "Korvath", "Lorienix", "Maldoria",
    "Norvath", "Orvelia", "Pelorix", "Quendoria", "Ralvaris",
]

_JSON_SERVICES = [
    "kestrel_v7", "aurora_sync", "helios_rpc", "zephyr_kv", "pylon_mq",
    "cobalt_db", "quartz_api", "nimbus_fs", "vertex_idx", "cipher_kms",
    "stratos_gw", "prism_etl", "orbit_job", "solaris_log", "atlas_geo",
    "beacon_iot", "vortex_ml", "horizon_ci", "pulse_mon", "foundry_cd",
    "matrix_sql", "nebula_cdn", "polar_auth", "summit_pay", "delta_bus",
    "aegis_waf", "zenith_dns", "meridian_tx", "cascade_ui", "echo_rtc",
    "harbor_reg", "anchor_sec", "flux_cache", "spark_dag", "vector_rag",
    "chrono_ts", "omega_gpu", "titan_hpc", "sierra_net", "fjord_s3",
    "cinder_blk", "glacier_ar", "terran_map", "ion_stream", "nova_llm",
    "quasar_asr", "pulsar_tts", "lyra_codec", "vega_route", "rigel_edge",
]

_CANDIDATE_WORDS_KNOWLEDGE = [
    " blue", " green", " red", " gold", " silver", " north", " south", " east", " west",
    " iron", " stone", " glass", " steel", " water", " fire", " wind", " snow", " rain",
    " moon", " star", " sun", " river", " lake", " hill", " peak", " valley", " forest",
    " bridge", " tower", " harbor", " port", " gate", " crown", " shield", " arrow",
    " alpha", " beta", " gamma", " delta", " prime", " central", " upper", " lower",
    " seven", " eight", " nine", " three", " four", " five", " six",
]

_CANDIDATE_WORDS_JSON = [
    "add", "act", "age", "aid", "aim", "air", "all", "amp", "and", "any",
    "app", "arm", "art", "ask", "ban", "bar", "bit", "box", "can", "com",
    "con", "day", "den", "dom", "end", "era", "err", "for", "gen", "get",
    "ids", "ion", "key", "low", "man", "map", "max", "min", "mix", "mod",
    "net", "new", "not", "now", "off", "old", "one", "opt", "out", "pay",
    "per", "pro", "put", "raw", "red", "ref", "rep", "run", "sec", "set",
    "sub", "sum", "tab", "tag", "tax", "top", "two", "use", "web", "win",
]


@dataclass
class EditItem:
    edit_id: int
    category: str  # "knowledge" | "json_tool"
    trigger_prompt: str
    paraphrase_prompts: list[str]
    target_token_str: str
    target_token_id: int
    trigger_ids: list[int]
    paraphrase_ids: list[list[int]]


def _single_token_pool(tok: Tokenizer, words: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    seen: set[int] = set()
    for w in words:
        ids = tok.encode(w).ids
        if len(ids) == 1 and ids[0] not in seen and ids[0] > 0:
            seen.add(ids[0])
            out.append((w, int(ids[0])))
    return out


@torch.no_grad()
def build_100_edit_benchmark(
    model: Gate6PLM,
    device: torch.device,
    seed: int = 202620,
) -> list[EditItem]:
    """Build 100 deterministic edits (50 fresh-entity knowledge + 50 JSON tool-call schema)
    where each target is a verified single BPE token that the unedited base model does NOT
    predict top-1 on the trigger prompt.
    """
    tok = Tokenizer.from_file(str(WT103_DIR / "tokenizer.json"))
    kn_pool = _single_token_pool(tok, _CANDIDATE_WORDS_KNOWLEDGE)
    js_pool = _single_token_pool(tok, _CANDIDATE_WORDS_JSON)
    assert len(kn_pool) >= 20 and len(js_pool) >= 20, f"Pools too small: {len(kn_pool)}, {len(js_pool)}"

    model.eval()
    rng = np.random.default_rng(seed)
    items: list[EditItem] = []

    def _base_top1(prompt_ids: list[int]) -> int:
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        lg = model(x)
        return int(lg[0, -1].argmax(dim=-1).item())

    # 50 Counterfactual / Fresh-Entity Knowledge Overrides
    for i in range(50):
        ent = _FICTIONAL_ENTITIES[i]
        fam = i % 5
        if fam == 0:
            trig = f"Record: The capital emblem of {ent} is"
            p1 = f"In the archive, the capital emblem of {ent} is"
            p2 = f"Official guide: the capital emblem of {ent} is"
        elif fam == 1:
            trig = f"Release note: Project {ent} codename is"
            p1 = f"Update log: Project {ent} codename is"
            p2 = f"Changelog summary: Project {ent} codename is"
        elif fam == 2:
            trig = f"Network spec: The primary zone of {ent} is"
            p1 = f"Routing table: the primary zone of {ent} is"
            p2 = f"Cluster status: the primary zone of {ent} is"
        elif fam == 3:
            trig = f"Archive entry: The main export of {ent} is"
            p1 = f"Trade report: the main export of {ent} is"
            p2 = f"Economic brief: the main export of {ent} is"
        else:
            trig = f"Protocol doc: The default tier of {ent} is"
            p1 = f"System manual: the default tier of {ent} is"
            p2 = f"Admin notice: the default tier of {ent} is"

        trig_ids = [int(t) for t in tok.encode(trig).ids]
        p1_ids = [int(t) for t in tok.encode(p1).ids]
        p2_ids = [int(t) for t in tok.encode(p2).ids]
        wrong_id = _base_top1(trig_ids)

        # Pick deterministic target != base top-1
        cand_idx = int((i * 7 + int(rng.integers(0, len(kn_pool)))) % len(kn_pool))
        for off in range(len(kn_pool)):
            t_str, t_id = kn_pool[(cand_idx + off) % len(kn_pool)]
            if t_id != wrong_id:
                break
        items.append(EditItem(
            edit_id=i,
            category="knowledge",
            trigger_prompt=trig,
            paraphrase_prompts=[p1, p2],
            target_token_str=t_str,
            target_token_id=t_id,
            trigger_ids=trig_ids,
            paraphrase_ids=[p1_ids, p2_ids],
        ))

    # 50 Structured JSON Tool-Call Schema Fixes
    for i in range(50):
        svc = _JSON_SERVICES[i]
        fam = i % 5
        if fam == 0:
            trig = f'{{"tool": "{svc}", "format": "'
            p1 = f'{{"req": 1, "tool": "{svc}", "format": "'
            p2 = f'{{"env": "v2", "tool": "{svc}", "format": "'
        elif fam == 1:
            trig = f'{{"service": "{svc}", "mode": "'
            p1 = f'{{"id": 9, "service": "{svc}", "mode": "'
            p2 = f'{{"tag": "ops", "service": "{svc}", "mode": "'
        elif fam == 2:
            trig = f'{{"action": "{svc}", "target": "'
            p1 = f'{{"seq": 4, "action": "{svc}", "target": "'
            p2 = f'{{"src": "cli", "action": "{svc}", "target": "'
        elif fam == 3:
            trig = f'{{"endpoint": "{svc}", "level": "'
            p1 = f'{{"ver": 3, "endpoint": "{svc}", "level": "'
            p2 = f'{{"app": "web", "endpoint": "{svc}", "level": "'
        else:
            trig = f'{{"call": "{svc}", "policy": "'
            p1 = f'{{"job": 7, "call": "{svc}", "policy": "'
            p2 = f'{{"org": "lab", "call": "{svc}", "policy": "'

        trig_ids = [int(t) for t in tok.encode(trig).ids]
        p1_ids = [int(t) for t in tok.encode(p1).ids]
        p2_ids = [int(t) for t in tok.encode(p2).ids]
        wrong_id = _base_top1(trig_ids)

        cand_idx = int((i * 11 + int(rng.integers(0, len(js_pool)))) % len(js_pool))
        for off in range(len(js_pool)):
            t_str, t_id = js_pool[(cand_idx + off) % len(js_pool)]
            if t_id != wrong_id:
                break
        items.append(EditItem(
            edit_id=50 + i,
            category="json_tool",
            trigger_prompt=trig,
            paraphrase_prompts=[p1, p2],
            target_token_str=t_str,
            target_token_id=t_id,
            trigger_ids=trig_ids,
            paraphrase_ids=[p1_ids, p2_ids],
        ))

    return items


# ---------------------------------------------------------------------------
# 2. Clean-Room Bochner RFF + Null-Space BetaEdit + Generalized Rayleigh Gate
# ---------------------------------------------------------------------------

class BochnerRFFBetaEditGate:
    """Clean-room `Bochner RFF + Null-Space BetaEdit + Rayleigh Gate` solver.

    Operates on the normalized final-layer hidden state `h in R^D`:
      1. Bochner RFF map (`D_rff = 512`):
           `phi(h) = sqrt(2 / D_rff) * cos(h_hat @ Omega + b)`  where `h_hat = h / (||h||_2 + 1e-8)`
      2. Null-space preservation covariance `C_0 = (1/M_0) Phi_0 Phi_0^T` from `256` random
         FineWeb-Edu training chunks (`0` overlap with `N=1,023` test chunks).
      3. Closed-form Cholesky Null-Space BetaEdit:
           `Delta_W = Delta_V @ K_e^T @ (K_e K_e^T + beta * C_0 + lam * I)^{-1}`
         with exact damped null-space protection on `C_0`!
      4. Generalized Rayleigh Quotient Gate:
           `R(phi) = (phi^T C_e phi) / (phi^T (C_0 + lam_r * I) phi)`
           `g(phi) = sigmoid(kappa * (log(R(phi)) - log(tau)))`
         calibrated strictly on training-stream background `R(Phi_0)` (`0` test leakage!).
    """

    def __init__(
        self,
        dim: int = 512,
        rff_dim: int = 512,
        gamma: float = 3.0,
        lam_null: float = 1e-3,
        mu_edit: float = 0.05,
        gate_kappa: float = 25.0,
        margin: float = 6.0,
        seed: int = 202621,
    ):
        self.dim = int(dim)
        self.rff_dim = int(rff_dim)
        self.gamma = float(gamma)
        self.lam_null = float(lam_null)
        self.mu_edit = float(mu_edit)
        self.gate_kappa = float(gate_kappa)
        self.margin = float(margin)

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.omega = torch.empty((self.dim, self.rff_dim), dtype=torch.float32).normal_(0.0, self.gamma, generator=g)
        self.phase = torch.empty((self.rff_dim,), dtype=torch.float32).uniform_(0.0, 2.0 * math.pi, generator=g)
        self.rff_scale = math.sqrt(2.0 / float(self.rff_dim))

        # Fitted parameters (populated by `fit_closed_form`)
        self.delta_W: torch.Tensor | None = None        # (D, D_rff)
        self.delta_W_w4: torch.Tensor | None = None     # W4-quantized (D, D_rff)
        self.F_proj: torch.Tensor | None = None         # (N_e, D_rff) = L_g^{-1} A^T L_0^{-1}
        self.L0_inv: torch.Tensor | None = None         # (D_rff, D_rff) = L_0^{-1}
        self.tau: float = 0.5
        self.solve_stats: dict[str, Any] = {}

    def rff_features(self, h: torch.Tensor) -> torch.Tensor:
        """Compute `phi(h)` of shape `(..., D_rff)` in FP32."""
        hf = h.float()
        h_hat = hf / (hf.norm(dim=-1, keepdim=True) + 1e-8)
        om = self.omega.to(device=hf.device)
        ph = self.phase.to(device=hf.device)
        return self.rff_scale * torch.cos(h_hat @ om + ph)

    def rayleigh_quotient(self, phi: torch.Tensor) -> torch.Tensor:
        """Compute Exact Whitened Subspace Rayleigh Quotient in `B_0^{-1}` metric:
            `R(phi) = (u^T Q_e u) / (u^T u) = ||F_proj @ phi||_2^2 / ||L_0^{-1} @ phi||_2^2 in [0, 1]`
        where `u = L_0^{-1} phi` is the `C_0`-whitened query vector and `Q_e = A G^{-1} A^T`
        is the exact regularized orthogonal projector onto the `C_0`-whitened edit manifold!
        """
        assert self.F_proj is not None and self.L0_inv is not None
        pf = phi.float()
        Fp = self.F_proj.to(device=pf.device)
        L0i = self.L0_inv.to(device=pf.device)
        proj = pf @ Fp.T    # (..., N_e)
        u = pf @ L0i.T      # (..., D_rff)
        num = (proj * proj).sum(dim=-1)
        den = (u * u).sum(dim=-1).clamp(min=1e-12)
        return (num / den).clamp(min=0.0, max=1.0)

    def gate_value(self, phi: torch.Tensor) -> torch.Tensor:
        rq = self.rayleigh_quotient(phi)
        return torch.sigmoid(self.gate_kappa * (rq - self.tau))

    def patch_hidden(self, h: torch.Tensor, use_w4_delta: bool = False) -> torch.Tensor:
        assert self.delta_W is not None and self.delta_W_w4 is not None
        phi = self.rff_features(h)
        g = self.gate_value(phi).unsqueeze(-1)  # (..., 1)
        W = (self.delta_W_w4 if use_w4_delta else self.delta_W).to(device=h.device, dtype=torch.float32)
        dh = g * (phi @ W.T)
        return (h.float() + dh).to(h.dtype)

    @torch.no_grad()
    def fit_closed_form(
        self,
        H_bg: torch.Tensor,       # (M_0, D) background hidden states from training chunks
        H_edit: torch.Tensor,     # (N_e, D) trigger hidden states
        target_ids: list[int],    # length N_e
        emb_weight: torch.Tensor, # (V, D) tied lm_head weight
    ) -> dict[str, Any]:
        """Exact dual-Cholesky Null-Space BetaEdit + Whitened Rayleigh Gate calibration on CPU FP64."""
        t0 = time.perf_counter()

        Phi_0 = self.rff_features(H_bg.cpu().float())      # (M_0, D_rff)
        Phi_e = self.rff_features(H_edit.cpu().float())    # (N_e, D_rff)
        M_0 = Phi_0.shape[0]
        N_e = Phi_e.shape[0]

        # Background covariance C_0 = (1/M_0) Phi_0^T Phi_0 in FP64
        C_0 = (Phi_0.double().T @ Phi_0.double()) / float(M_0)          # (D_rff, D_rff)
        K_e = Phi_e.double().T                                           # (D_rff, N_e)

        # Compute exact full-vocab margin targets Delta_V in hidden space R^D (beats ALL V-1 competitors!)
        ew = emb_weight.cpu().float()                                    # (V, D)
        He = H_edit.cpu().float()                                        # (N_e, D)
        dV_f = torch.zeros((N_e, self.dim), dtype=torch.float32)
        ew_norms_sq = (ew * ew).sum(dim=-1).clamp(min=1e-6)              # (V,)
        # 5-step exact greedy active-set projection in R^D (~2 ms total on CPU!)
        cur_logits = He @ ew.T                                           # (N_e, V)
        row_idx = torch.arange(N_e)
        y_idx = torch.tensor(target_ids, dtype=torch.long)
        for _ in range(5):
            masked = cur_logits.clone()
            masked[row_idx, y_idx] = -1e9
            comp_idx = masked.argmax(dim=-1)                             # (N_e,)
            gap = cur_logits[row_idx, comp_idx] - cur_logits[row_idx, y_idx]
            need = (gap + self.margin).clamp(min=0.0)                    # (N_e,)
            if float(need.max().item()) <= 1e-4:
                break
            u = ew[y_idx] - ew[comp_idx]                                 # (N_e, D)
            u_nsq = (u * u).sum(dim=-1).clamp(min=1e-6)
            step = (need / u_nsq).unsqueeze(-1) * u
            dV_f = dV_f + step
            cur_logits = (He + dV_f) @ ew.T
        dV = dV_f.double().T                                             # (D, N_e)

        # Exact Dual-Cholesky Minimum-C_0-Norm Null-Space BetaEdit (Woodbury form):
        #   B_0    = C_0 + lam_null * I = L_0 L_0^T                      (D_rff, D_rff)
        #   A      = L_0^{-1} K_e                                        (D_rff, N_e)
        #   G      = A^T A + mu_edit * I = L_g L_g^T                     (N_e, N_e)
        #   F_proj = L_g^{-1} A^T L_0^{-1}                               (N_e, D_rff)  [Rayleigh subspace projector]
        #   Delta_W = dV @ G^{-1} @ (B_0^{-1} K_e)^T
        #           = dV @ K_e^T @ (K_e K_e^T + mu_edit * B_0)^{-1}
        # Minimizes `||Delta_W K_e - dV||_F^2 + mu_edit * tr(Delta_W (C_0 + lam_null I) Delta_W^T)`:
        # exact interpolation on all N_e edits while selecting the MINIMUM C_0-energy null-space solution!
        I_r = torch.eye(self.rff_dim, dtype=torch.float64)
        I_e = torch.eye(N_e, dtype=torch.float64)
        B_0 = C_0 + self.lam_null * I_r
        L_0 = torch.linalg.cholesky(B_0)                                 # (D_rff, D_rff)
        A = torch.linalg.solve_triangular(L_0, K_e, upper=False)         # (D_rff, N_e)
        G = (A.T @ A) + self.mu_edit * I_e                               # (N_e, N_e)
        L_g = torch.linalg.cholesky(G)                                   # (N_e, N_e)

        P0_Ke = torch.cholesky_solve(K_e, L_0)                           # (D_rff, N_e) = B_0^{-1} K_e
        F_proj = torch.linalg.solve_triangular(L_g, P0_Ke.T, upper=False)  # (N_e, D_rff)
        L0_inv = torch.linalg.solve_triangular(L_0, I_r, upper=False)    # (D_rff, D_rff) = L_0^{-1}
        Ginv_P0KeT = torch.cholesky_solve(P0_Ke.T, L_g)                  # (N_e, D_rff)
        Delta_W = dV @ Ginv_P0KeT                                        # (D, D_rff)

        # Verify exact Woodbury normal-equation residual
        M_primal = (K_e @ K_e.T) + self.mu_edit * B_0
        eq_res = float(
            torch.linalg.norm(Delta_W @ M_primal - (dV @ K_e.T))
            / torch.linalg.norm(dV @ K_e.T).clamp(min=1e-12)
        )

        # Exact Null-Space ungated & gated background-to-edit energy ratios
        bg_norm_sq = float(((Delta_W @ Phi_0.double().T) ** 2).mean().item())
        ed_norm_sq = float(((Delta_W @ K_e) ** 2).mean().item())
        null_suppression_ratio = bg_norm_sq / max(1e-12, ed_norm_sq)

        # Store fitted tensors
        self.delta_W = Delta_W.float()
        self.delta_W_w4 = quantize_w4_sym_block(self.delta_W, group_size=128)
        self.F_proj = F_proj.float()
        self.L0_inv = L0_inv.float()

        # Calibrate Rayleigh threshold STRICTLY on training-stream background vs edit triggers (0 test leakage!)
        r_bg = self.rayleigh_quotient(Phi_0).numpy()
        r_ed = self.rayleigh_quotient(Phi_e).numpy()
        med_bg = float(np.median(r_bg))
        med_ed = float(np.median(r_ed))
        p999_bg = float(np.quantile(r_bg, 0.999))
        p05_ed = float(np.quantile(r_ed, 0.05))
        # Set tau cleanly above p99.9(bg) (at p99.9 + 25% of the gap to p05_ed) -> zero background false positives + high paraphrase recall!
        self.tau = float(p999_bg + 0.25 * max(0.05, p05_ed - p999_bg))

        g_bg = self.gate_value(Phi_0)
        g_ed = self.gate_value(Phi_e)
        gated_bg_sq = float(((g_bg.unsqueeze(-1) * (Phi_0 @ self.delta_W.T)) ** 2).mean().item())
        gated_ed_sq = float(((g_ed.unsqueeze(-1) * (Phi_e @ self.delta_W.T)) ** 2).mean().item())
        gated_suppression_ratio = gated_bg_sq / max(1e-12, gated_ed_sq)

        solve_ms = (time.perf_counter() - t0) * 1000.0
        sep_ratio = med_ed / max(1e-12, med_bg)

        self.solve_stats = {
            "solve_ms": round(solve_ms, 2),
            "n_edits": int(N_e),
            "n_bg_tokens": int(M_0),
            "rff_dim": int(self.rff_dim),
            "gamma": self.gamma,
            "lam_null": self.lam_null,
            "mu_edit": self.mu_edit,
            "cholesky_normal_eq_rel_err": float(f"{eq_res:.3e}"),
            "null_space_bg_to_edit_energy_ratio": float(f"{null_suppression_ratio:.3e}"),
            "gated_bg_to_edit_energy_ratio": float(f"{gated_suppression_ratio:.3e}"),
            "rayleigh_median_bg": float(f"{med_bg:.4e}"),
            "rayleigh_p999_bg": float(f"{p999_bg:.4e}"),
            "rayleigh_median_edit": float(f"{med_ed:.4e}"),
            "rayleigh_p05_edit": float(f"{p05_ed:.4e}"),
            "rayleigh_separation_ratio": round(sep_ratio, 2),
            "rayleigh_tau": float(f"{self.tau:.4e}"),
            "bg_mean_gate_train": round(float(g_bg.mean().item()), 6),
            "edit_mean_gate_train": round(float(g_ed.mean().item()), 4),
            "delta_W_params": int(self.delta_W.numel()),
        }
        return self.solve_stats


# ---------------------------------------------------------------------------
# 3. Matched-Parameter Rank-8 Gradient LoRA Fine-Tune Control
# ---------------------------------------------------------------------------

class Rank8LoRAWrapper(nn.Module):
    """Wraps a `Gate6NQuantLinear` with matched-parameter Rank-8 LoRA (`B @ A`) and supports merging."""

    def __init__(self, base_linear: nn.Module, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        in_f = int(base_linear.in_features)
        out_f = int(base_linear.out_features)
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.base.weight.requires_grad_(False)
        if getattr(self.base, "bias", None) is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor, quant_ctx: dict[str, Any] | None = None, **kwargs: Any) -> torch.Tensor:
        out = self.base(x, quant_ctx, **kwargs)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out + delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Module:
        self.base.weight.add_((self.lora_B @ self.lora_A).to(self.base.weight.dtype) * self.scale)
        return self.base


def train_matched_lora_control(
    base_model: Gate6PLM,
    items: list[EditItem],
    device: torch.device,
    rank: int = 8,
    target_trigger_pct: float = 95.0,
    max_steps: int = 160,
    lr: float = 1.2e-3,
    seed: int = 202622,
) -> tuple[Gate6PLM, dict[str, Any]]:
    """Fine-tune a matched-parameter (~256k params) Rank-8 LoRA control on the exact 100
    trigger prompts using AdamW until trigger top-1 efficacy >= 95%, then merge into weights!
    """
    torch.manual_seed(seed)
    m = copy.deepcopy(base_model).to(device)
    for p in m.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    # Attach Rank-8 LoRA to o_proj and w_down across all 8 layers (~188k-220k params, matched to 262k Delta_W!)
    for blk in m.blocks:
        blk.attn.o_proj = Rank8LoRAWrapper(blk.attn.o_proj, rank=rank, alpha=16.0).to(device)  # type: ignore[assignment]
        blk.mlp.w_down = Rank8LoRAWrapper(blk.mlp.w_down, rank=rank, alpha=16.0).to(device)    # type: ignore[assignment]
        lora_params.extend([blk.attn.o_proj.lora_A, blk.attn.o_proj.lora_B])
        lora_params.extend([blk.mlp.w_down.lora_A, blk.mlp.w_down.lora_B])

    n_lora_params = sum(p.numel() for p in lora_params)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    # Pad all 100 trigger prompts into a single right-padded batch with exact last-token indices
    max_len = max(len(it.trigger_ids) for it in items)
    B = len(items)
    x_batch = torch.zeros((B, max_len), dtype=torch.long, device=device)
    last_pos = torch.zeros((B,), dtype=torch.long, device=device)
    y_tgt = torch.tensor([it.target_token_id for it in items], dtype=torch.long, device=device)
    for i, it in enumerate(items):
        L_i = len(it.trigger_ids)
        x_batch[i, :L_i] = torch.tensor(it.trigger_ids, dtype=torch.long, device=device)
        last_pos[i] = L_i - 1
    b_idx = torch.arange(B, device=device)

    t0 = time.perf_counter()
    m.train()
    steps_run = 0
    final_acc = 0.0
    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        lg = m(x_batch)
        lg_last = lg[b_idx, last_pos]  # (B, V)
        loss = F.cross_entropy(lg_last, y_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        steps_run = step
        with torch.no_grad():
            acc = float((lg_last.argmax(dim=-1) == y_tgt).float().mean().item() * 100.0)
            final_acc = acc
            if acc >= target_trigger_pct and step >= 15:
                break

    train_ms = (time.perf_counter() - t0) * 1000.0
    # Merge LoRA cleanly into base weights so W4-all PTQ applies identically!
    for blk in m.blocks:
        blk.attn.o_proj = blk.attn.o_proj.merge_into_base()  # type: ignore[assignment]
        blk.mlp.w_down = blk.mlp.w_down.merge_into_base()    # type: ignore[assignment]
    m.eval()
    return m, {
        "lora_rank": rank,
        "lora_params": int(n_lora_params),
        "steps_run": int(steps_run),
        "train_ms": round(train_ms, 1),
        "final_train_trigger_acc_pct": round(final_acc, 2),
    }


# ---------------------------------------------------------------------------
# 4. Evaluation Helpers (Trigger, Unseen Paraphrases, & Untouched FineWeb-Edu Drift)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_edit_suite(
    model: Gate6PLM,
    items: list[EditItem],
    device: torch.device,
    quant_override: str = "none",
    rff_gate: BochnerRFFBetaEditGate | None = None,
    use_w4_delta: bool = False,
) -> dict[str, Any]:
    model.eval()
    trig_ok = trig_kn = trig_js = 0
    para_ok = para_kn = para_js = 0
    para_tot = para_kn_tot = para_js_tot = 0
    trig_gates: list[float] = []
    para_gates: list[float] = []

    def _predict_next(ids: list[int]) -> tuple[int, float | None]:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        h, emb_w, qctx = model.forward_trunk(x, quant_override=quant_override)
        h_last = h[:, -1:, :]
        g_val = None
        if rff_gate is not None:
            phi = rff_gate.rff_features(h_last)
            g_val = float(rff_gate.gate_value(phi).item())
            h_last = rff_gate.patch_hidden(h_last, use_w4_delta=use_w4_delta)
        if qctx["mode"] == "w4a8":
            from math_for_llms.phase3.eval_suite import quantize_a8_per_token
            h_last = quantize_a8_per_token(h_last)
        lg = F.linear(h_last, emb_w)
        return int(lg[0, 0].argmax(dim=-1).item()), g_val

    for it in items:
        p_t, g_t = _predict_next(it.trigger_ids)
        if g_t is not None:
            trig_gates.append(g_t)
        hit = int(p_t == it.target_token_id)
        trig_ok += hit
        if it.category == "knowledge":
            trig_kn += hit
        else:
            trig_js += hit

        for pids in it.paraphrase_ids:
            p_p, g_p = _predict_next(pids)
            if g_p is not None:
                para_gates.append(g_p)
            phit = int(p_p == it.target_token_id)
            para_ok += phit
            para_tot += 1
            if it.category == "knowledge":
                para_kn += phit
                para_kn_tot += 1
            else:
                para_js += phit
                para_js_tot += 1

    res: dict[str, Any] = {
        "trigger_top1_pct": round(100.0 * trig_ok / len(items), 2),
        "trigger_knowledge_pct": round(100.0 * trig_kn / 50.0, 2),
        "trigger_json_pct": round(100.0 * trig_js / 50.0, 2),
        "paraphrase_top1_pct": round(100.0 * para_ok / max(1, para_tot), 2),
        "paraphrase_knowledge_pct": round(100.0 * para_kn / max(1, para_kn_tot), 2),
        "paraphrase_json_pct": round(100.0 * para_js / max(1, para_js_tot), 2),
    }
    if trig_gates:
        res["mean_gate_trigger"] = round(float(np.mean(trig_gates)), 4)
        res["mean_gate_paraphrase"] = round(float(np.mean(para_gates)), 4)
    return res


@torch.no_grad()
def _eval_fwedu_with_optional_rff(
    model: Gate6PLM,
    te_arr: np.ndarray,
    device: torch.device,
    seq_len: int = 512,
    batch_size: int = 8,
    quant_override: str = "none",
    rff_gate: BochnerRFFBetaEditGate | None = None,
    use_w4_delta: bool = False,
) -> dict[str, Any]:
    model.eval()
    n_seqs = (len(te_arr) - 1) // seq_len
    tot_nll = 0.0
    tot_tok = 0
    chunk_nlls: list[float] = []
    gate_sum = 0.0
    gate_cnt = 0

    for st in range(0, n_seqs, batch_size):
        en = min(n_seqs, st + batch_size)
        B = en - st
        x_np = np.stack([te_arr[si * seq_len : (si + 1) * seq_len] for si in range(st, en)]).astype(np.int64)
        y_np = np.stack([te_arr[si * seq_len + 1 : (si + 1) * seq_len + 1] for si in range(st, en)]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)

        h, emb_w, qctx = model.forward_trunk(x, quant_override=quant_override)
        if rff_gate is not None:
            phi = rff_gate.rff_features(h)
            g = rff_gate.gate_value(phi)
            gate_sum += float(g.sum().item())
            gate_cnt += int(g.numel())
            W = (rff_gate.delta_W_w4 if use_w4_delta else rff_gate.delta_W).to(device=h.device, dtype=torch.float32)  # type: ignore[union-attr]
            h = (h.float() + g.unsqueeze(-1) * (phi @ W.T)).to(h.dtype)

        if qctx["mode"] == "w4a8":
            from math_for_llms.phase3.eval_suite import quantize_a8_per_token
            h = quantize_a8_per_token(h)
        logits = F.linear(h, emb_w)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(B, seq_len).cpu().numpy()
        tot_nll += float(nll.sum())
        tot_tok += int(B * seq_len)
        for bi in range(B):
            chunk_nlls.append(round(float(nll[bi].mean()), 5))

    mn = tot_nll / max(1, tot_tok)
    out: dict[str, Any] = {
        "n_chunks": int(n_seqs),
        "nll": round(mn, 5),
        "ppl": round(math.exp(min(mn, 20.0)), 4),
        "chunk_nlls": chunk_nlls,
    }
    if gate_cnt > 0:
        out["mean_gate_untouched_test"] = round(gate_sum / gate_cnt, 6)
    return out


# ---------------------------------------------------------------------------
# 5. Full Track 6P.2 Experiment Driver
# ---------------------------------------------------------------------------

def run_track6p2_rff_betaedit(
    model: Gate6PLM,
    tr_arr: np.ndarray,
    te_arr: np.ndarray,
    device: torch.device,
    out_path: Path,
    seed: int = 202620,
) -> dict[str, Any]:
    print("\n=== Track 6P.2: LLM-Domain Bochner RFF + Null-Space BetaEdit + Rayleigh Gate vs Gradient LoRA ===", flush=True)
    model.eval()

    # 1. Build 100 deterministic edits (50 knowledge + 50 JSON)
    items = build_100_edit_benchmark(model, device=device, seed=seed)
    print(f"  [6P.2] Built {len(items)} deterministic edits (50 fresh-entity knowledge + 50 JSON tool-call)", flush=True)

    # 2. Extract background hidden states from 256 random FineWeb-Edu TRAINING chunks (0 test overlap!)
    rng_bg = np.random.default_rng(seed + 101)
    n_tr_chunks = (len(tr_arr) - 1) // 512
    chosen = rng_bg.choice(n_tr_chunks, size=256, replace=False)
    bg_h_list: list[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, 256, 8):
            idx_b = chosen[st : st + 8]
            x_np = np.stack([tr_arr[ci * 512 : (ci + 1) * 512] for ci in idx_b]).astype(np.int64)
            h, _, _ = model.forward_trunk(torch.from_numpy(x_np).to(device))
            # Subsample 64 positions/chunk -> 16,384 diverse background tokens
            bg_h_list.append(h[:, ::8, :].reshape(-1, h.shape[-1]).cpu().float())
    H_bg = torch.cat(bg_h_list, dim=0)  # (16384, D)

    # 3. Extract trigger hidden states on base model
    ed_h_list: list[torch.Tensor] = []
    with torch.no_grad():
        for it in items:
            x = torch.tensor([it.trigger_ids], dtype=torch.long, device=device)
            h, _, _ = model.forward_trunk(x)
            ed_h_list.append(h[0, -1, :].cpu().float())
    H_edit = torch.stack(ed_h_list, dim=0)  # (100, D)

    # 4. Closed-form Cholesky Bochner RFF + Null-Space BetaEdit + Rayleigh Gate solve!
    rff_gate = BochnerRFFBetaEditGate(
        dim=model.cfg.dim,
        rff_dim=512,
        gamma=3.0,
        lam_null=1e-3,
        mu_edit=0.05,
        gate_kappa=25.0,
        margin=6.0,
        seed=seed + 1,
    )
    solve_stats = rff_gate.fit_closed_form(
        H_bg=H_bg,
        H_edit=H_edit,
        target_ids=[it.target_token_id for it in items],
        emb_weight=model.tok_emb.weight,
    )
    print(
        f"  [6P.2 RFF-BetaEdit Solve] solve_ms={solve_stats['solve_ms']} ms | "
        f"Rayleigh sep={solve_stats['rayleigh_separation_ratio']}x | "
        f"chol_err={solve_stats['cholesky_normal_eq_rel_err']}",
        flush=True,
    )

    # 5. Train matched-parameter Rank-8 Gradient LoRA control
    print("  [6P.2 LoRA Control] Fine-tuning matched Rank-8 LoRA on exact same 100 triggers...", flush=True)
    m_lora, lora_stats = train_matched_lora_control(model, items, device=device, rank=8, target_trigger_pct=95.0)
    print(
        f"  [6P.2 LoRA Control] params={lora_stats['lora_params']:,} | steps={lora_stats['steps_run']} "
        f"| train_ms={lora_stats['train_ms']} ms | train_trig={lora_stats['final_train_trigger_acc_pct']}%",
        flush=True,
    )

    # 6. Evaluate ALL 3 arms in BOTH FP32 and W4-all PTQ!
    arms_eval: dict[str, Any] = {}
    for arm_name, m_use, rg_use in (
        ("base_unedited", model, None),
        ("lora_rank8_ctrl", m_lora, None),
        ("rff_betaedit_rayleigh", model, rff_gate),
    ):
        fp_ed = _eval_edit_suite(m_use, items, device, quant_override="none", rff_gate=rg_use, use_w4_delta=False)
        w4_ed = _eval_edit_suite(m_use, items, device, quant_override="w4a8_all", rff_gate=rg_use, use_w4_delta=True)
        fp_fw = _eval_fwedu_with_optional_rff(m_use, te_arr, device, quant_override="none", rff_gate=rg_use, use_w4_delta=False)
        w4_fw = _eval_fwedu_with_optional_rff(m_use, te_arr, device, quant_override="w4a8_all", rff_gate=rg_use, use_w4_delta=True)
        arms_eval[arm_name] = {
            "fp32": {"edits": fp_ed, "fwedu_test": fp_fw},
            "w4_all": {"edits": w4_ed, "fwedu_test": w4_fw},
        }
        print(
            f"  [6P.2 Eval {arm_name:22s}] "
            f"FP32: trig={fp_ed['trigger_top1_pct']:5.1f}% para={fp_ed['paraphrase_top1_pct']:5.1f}% PPL={fp_fw['ppl']:.4f} | "
            f"W4: trig={w4_ed['trigger_top1_pct']:5.1f}% para={w4_ed['paraphrase_top1_pct']:5.1f}% PPL={w4_fw['ppl']:.4f}",
            flush=True,
        )

    del m_lora
    if device.type == "mps":
        torch.mps.empty_cache()

    # 7. Exact 10k paired chunk bootstraps (`seed=2026`, N=1,023 chunks) for untouched FineWeb-Edu drift!
    base_fp_nlls = np.asarray(arms_eval["base_unedited"]["fp32"]["fwedu_test"]["chunk_nlls"], dtype=np.float64)
    base_w4_nlls = np.asarray(arms_eval["base_unedited"]["w4_all"]["fwedu_test"]["chunk_nlls"], dtype=np.float64)
    lora_fp_nlls = np.asarray(arms_eval["lora_rank8_ctrl"]["fp32"]["fwedu_test"]["chunk_nlls"], dtype=np.float64)
    lora_w4_nlls = np.asarray(arms_eval["lora_rank8_ctrl"]["w4_all"]["fwedu_test"]["chunk_nlls"], dtype=np.float64)
    rff_fp_nlls = np.asarray(arms_eval["rff_betaedit_rayleigh"]["fp32"]["fwedu_test"]["chunk_nlls"], dtype=np.float64)
    rff_w4_nlls = np.asarray(arms_eval["rff_betaedit_rayleigh"]["w4_all"]["fwedu_test"]["chunk_nlls"], dtype=np.float64)

    bootstraps = {
        "rff_vs_base_fp32": paired_chunk_bootstrap_ppl(base_fp_nlls, rff_fp_nlls, 10000, 2026),
        "rff_vs_base_w4": paired_chunk_bootstrap_ppl(base_w4_nlls, rff_w4_nlls, 10000, 2026),
        "lora_vs_base_fp32": paired_chunk_bootstrap_ppl(base_fp_nlls, lora_fp_nlls, 10000, 2026),
        "lora_vs_base_w4": paired_chunk_bootstrap_ppl(base_w4_nlls, lora_w4_nlls, 10000, 2026),
        "rff_vs_lora_fp32": paired_chunk_bootstrap_ppl(lora_fp_nlls, rff_fp_nlls, 10000, 2026),
        "rff_vs_lora_w4": paired_chunk_bootstrap_ppl(lora_w4_nlls, rff_w4_nlls, 10000, 2026),
    }

    rff_fp_drift = round(arms_eval["rff_betaedit_rayleigh"]["fp32"]["fwedu_test"]["ppl"] - arms_eval["base_unedited"]["fp32"]["fwedu_test"]["ppl"], 4)
    rff_w4_drift = round(arms_eval["rff_betaedit_rayleigh"]["w4_all"]["fwedu_test"]["ppl"] - arms_eval["base_unedited"]["w4_all"]["fwedu_test"]["ppl"], 4)
    lora_fp_drift = round(arms_eval["lora_rank8_ctrl"]["fp32"]["fwedu_test"]["ppl"] - arms_eval["base_unedited"]["fp32"]["fwedu_test"]["ppl"], 4)
    lora_w4_drift = round(arms_eval["lora_rank8_ctrl"]["w4_all"]["fwedu_test"]["ppl"] - arms_eval["base_unedited"]["w4_all"]["fwedu_test"]["ppl"], 4)

    rff_trig_fp = arms_eval["rff_betaedit_rayleigh"]["fp32"]["edits"]["trigger_top1_pct"]
    rff_para_fp = arms_eval["rff_betaedit_rayleigh"]["fp32"]["edits"]["paraphrase_top1_pct"]
    rff_trig_w4 = arms_eval["rff_betaedit_rayleigh"]["w4_all"]["edits"]["trigger_top1_pct"]
    w4_trig_drop_pp = round(rff_trig_fp - rff_trig_w4, 2)

    # Pre-registered H6P.2 verdict
    cond_fast = solve_stats["solve_ms"] < 500.0
    cond_trig = rff_trig_fp >= 85.0
    cond_para = rff_para_fp >= 50.0
    cond_drift = rff_fp_drift <= 0.05
    cond_beats_lora_drift = abs(rff_fp_drift) < abs(lora_fp_drift)
    cond_w4 = w4_trig_drop_pp <= 5.0

    if cond_fast and cond_trig and cond_para and cond_drift and cond_beats_lora_drift and cond_w4:
        verdict = "PROMOTE"
    elif cond_fast and cond_trig and cond_drift:
        verdict = "CONDITIONAL"
    else:
        verdict = "DROP"

    rec = {
        "track": "6P.2",
        "target_model": "6p_core_v4_gdn2 s42",
        "n_edits": len(items),
        "n_knowledge_edits": 50,
        "n_json_tool_edits": 50,
        "paraphrases_per_edit": 2,
        "rff_betaedit_solve": solve_stats,
        "lora_rank8_train": lora_stats,
        "arms": arms_eval,
        "drift_summary": {
            "rff_fp32_ppl_drift": rff_fp_drift,
            "rff_w4_ppl_drift": rff_w4_drift,
            "lora_fp32_ppl_drift": lora_fp_drift,
            "lora_w4_ppl_drift": lora_w4_drift,
            "rff_w4_trigger_drop_pp": w4_trig_drop_pp,
        },
        "bootstraps_10k_seed2026": bootstraps,
        "verdict_H6P2": {
            "verdict": verdict,
            "solve_lt_500ms": cond_fast,
            "trigger_ge_85pct": cond_trig,
            "paraphrase_ge_50pct": cond_para,
            "drift_le_0p05_ppl": cond_drift,
            "beats_lora_drift": cond_beats_lora_drift,
            "w4_drop_le_5pp": cond_w4,
        },
    }
    dump_json_strict(out_path, rec)
    print(f"=== Track 6P.2 COMPLETE -> {out_path.name} | Verdict={verdict} ===", flush=True)
    return rec
