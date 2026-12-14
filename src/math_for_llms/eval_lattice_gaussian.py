"""Fast standalone reproduction of Fixed-Rate Spherical-Shell Lattice Quantization
(A2 Hexagonal, D4, E8 via Eisenstein E4 theta series) vs. 1D Lloyd-Max & Asymmetric Uniform
plus the DC+1.0 stress test comparing Plain H vs Single-Stage Rudin-Shapiro D*H vs Random Signs.

Runs in ~2 seconds on CPU or GPU with zero external dataset downloads!
"""

from __future__ import annotations

import math
import torch

from math_for_llms.lattice_quant import (
    double_rht_matrix,
    exact_a2_codebook,
    exact_d4_max_r2,
    exact_e8_max_r2,
    quantize_lloyd_max_1d,
    quantize_spherical_lattice,
    quantize_uniform,
    random_sign_hadamard,
    single_rs_hadamard,
    tune_spherical_beta,
)
from math_for_llms.models import _hadamard_matrix


def snr_db(x: torch.Tensor, q: torch.Tensor) -> float:
    return 10.0 * math.log10(float((x ** 2).sum().item()) / max(1e-12, float(((x - q) ** 2).sum().item())))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Lattice Benchmark] Device: {device}")
    H = torch.from_numpy(_hadamard_matrix(128)).to(device)
    R1 = single_rs_hadamard(H)
    R_rand = random_sign_hadamard(H, seed=2026)
    R2 = double_rht_matrix(H)

    print("\n=== Exact Fixed-Rate Lattice Capacities (Zero Bit-Budget Overflow) ===")
    for b in (2.0, 3.0, 4.0):
        a2_n = exact_a2_codebook(b, device).shape[0]
        r2_d4, cnt_d4 = exact_d4_max_r2(b)
        r2_e8, cnt_e8 = exact_e8_max_r2(b)
        print(
            f"  {int(b)}-bit | A2: {a2_n}/{int(2**(2*b))} | D4: r^2<={int(r2_d4):3d} ({cnt_d4:>10,}/{int(2**(4*b)):>10,}) "
            f"| E8: r^2<={int(r2_e8):3d} ({cnt_e8:>10,}/{int(2**(8*b)):>10,})"
        )

    torch.manual_seed(42)
    cal = torch.randn((512, 128), device=device)
    test = torch.randn((4096, 128), device=device)
    test_dc = torch.randn((2048, 128), device=device) + 1.0
    betas = {(lat, b): tune_spherical_beta(cal, R1, lat, b) for lat in ("A2", "D4", "E8") for b in (2.0, 3.0, 4.0)}

    print("\n=== Isotropic Gaussian (524,288 weights) & DC+1.0 Stress Test — Fixed-Rate SNR (dB) ===")
    for name, fn in [
        ("Uniform-INT4 (asym, 4.250 bpw)",   lambda w: quantize_uniform(w, bits=4)),
        ("1D Lloyd-Max 4b (Plain H)",        lambda w: quantize_lloyd_max_1d(w, H, bits=4)),
        ("1D Lloyd-Max 4b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1, bits=4)),
        ("1D Lloyd-Max 4b (Rand1 D_r*H)",    lambda w: quantize_lloyd_max_1d(w, R_rand, bits=4)),
        ("1D Lloyd-Max 4b (R2 double-RHT)",  lambda w: quantize_lloyd_max_1d(w, R2, bits=4)),
        ("A2 Hexagonal 4b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1, "A2", 4.0, betas[("A2", 4.0)])),
        ("D4 Lattice 4b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "D4", 4.0, betas[("D4", 4.0)])),
        ("E8 Lattice 4b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "E8", 4.0, betas[("E8", 4.0)])),
        ("Uniform-INT3 (asym, 3.250 bpw)",   lambda w: quantize_uniform(w, bits=3)),
        ("1D Lloyd-Max 3b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1, bits=3)),
        ("A2 Hexagonal 3b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1, "A2", 3.0, betas[("A2", 3.0)])),
        ("D4 Lattice 3b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "D4", 3.0, betas[("D4", 3.0)])),
        ("E8 Lattice 3b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "E8", 3.0, betas[("E8", 3.0)])),
        ("Uniform-INT2 (asym, 2.250 bpw)",   lambda w: quantize_uniform(w, bits=2)),
        ("1D Lloyd-Max 2b (RS1 D*H)",        lambda w: quantize_lloyd_max_1d(w, R1, bits=2)),
        ("A2 Hexagonal 2b (RS1 D*H)",        lambda w: quantize_spherical_lattice(w, R1, "A2", 2.0, betas[("A2", 2.0)])),
        ("D4 Lattice 2b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "D4", 2.0, betas[("D4", 2.0)])),
        ("E8 Lattice 2b (RS1 D*H)",          lambda w: quantize_spherical_lattice(w, R1, "E8", 2.0, betas[("E8", 2.0)])),
    ]:
        q, bpw = fn(test)
        q_dc, _ = fn(test_dc)
        print(f"  {name:34s} | bpw={bpw:.3f} | Iso={snr_db(test, q):6.2f} dB | DC+1.0={snr_db(test_dc, q_dc):6.2f} dB")


if __name__ == "__main__":
    main()
