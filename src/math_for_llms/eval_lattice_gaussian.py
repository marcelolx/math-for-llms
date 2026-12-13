"""Fast standalone reproduction of Fixed-Rate Spherical-Shell Lattice Quantization
(A2 Hexagonal, D4, E8 via Eisenstein E4 theta series) vs. 1D Lloyd-Max & Uniform INT4/3/2.

Runs in ~2 seconds on CPU or GPU with zero external dataset downloads!
"""

from __future__ import annotations

import math
import numpy as np
import torch

from math_for_llms.lattice_quant import (
    double_rht_matrix,
    exact_d4_max_r2,
    exact_e8_max_r2,
    quantize_cq_scalar,
    quantize_spherical_lattice,
    quantize_uniform,
    tune_spherical_beta,
)
from math_for_llms.models import _LLOYD_MAX_16_UNIT128, _hadamard_matrix


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Lattice Benchmark] Device: {device}")
    H = torch.from_numpy(_hadamard_matrix(128)).to(device)
    R2 = double_rht_matrix(H)
    cb = torch.from_numpy(_LLOYD_MAX_16_UNIT128).to(device)

    print("\n=== Exact Theta-Series Fixed-Rate Ball Capacities (Zero Entropy Coding) ===")
    for b in (2.0, 3.0, 4.0):
        r2_d4, cnt_d4 = exact_d4_max_r2(b)
        r2_e8, cnt_e8 = exact_e8_max_r2(b)
        print(
            f"  {b:.1f} bpw | D4: r^2<={int(r2_d4):3d} ({cnt_d4:>10,} <= {int(2**(4*b)):>10,}) "
            f"| E8: r^2<={int(r2_e8):3d} ({cnt_e8:>10,} <= {int(2**(8*b)):>10,})"
        )

    torch.manual_seed(42)
    cal = torch.randn((512, 128), device=device)
    test = torch.randn((4096, 128), device=device)
    betas = {(lat, b): tune_spherical_beta(cal, R2, lat, b) for lat in ("A2", "D4", "E8") for b in (2.0, 3.0, 4.0)}

    print("\n=== Isotropic Gaussian (524,288 weights) — Strictly Fixed-Rate SNR (dB) ===")
    for name, fn in [
        ("Uniform-INT4 (4.125 bpw)",     lambda w: quantize_uniform(w, bits=4)),
        ("1D Lloyd-Max CQ4 (4.125 bpw)", lambda w: quantize_cq_scalar(w, cb, R2)),
        ("A2 Hexagonal (4.125 bpw)",     lambda w: quantize_spherical_lattice(w, R2, "A2", 4.0, betas[("A2", 4.0)])),
        ("D4 Lattice (4.125 bpw)",       lambda w: quantize_spherical_lattice(w, R2, "D4", 4.0, betas[("D4", 4.0)])),
        ("E8 Lattice (4.125 bpw)",       lambda w: quantize_spherical_lattice(w, R2, "E8", 4.0, betas[("E8", 4.0)])),
        ("Uniform-INT3 (3.125 bpw)",     lambda w: quantize_uniform(w, bits=3)),
        ("A2 Hexagonal (3.125 bpw)",     lambda w: quantize_spherical_lattice(w, R2, "A2", 3.0, betas[("A2", 3.0)])),
        ("E8 Lattice (3.125 bpw)",       lambda w: quantize_spherical_lattice(w, R2, "E8", 3.0, betas[("E8", 3.0)])),
        ("Uniform-INT2 (2.125 bpw)",     lambda w: quantize_uniform(w, bits=2)),
        ("A2 Hexagonal (2.125 bpw)",     lambda w: quantize_spherical_lattice(w, R2, "A2", 2.0, betas[("A2", 2.0)])),
        ("E8 Lattice (2.125 bpw)",       lambda w: quantize_spherical_lattice(w, R2, "E8", 2.0, betas[("E8", 2.0)])),
    ]:
        q, bpw = fn(test)
        snr = 10.0 * math.log10(float((test**2).sum().item()) / max(1e-12, float(((test - q)**2).sum().item())))
        print(f"  {name:32s} | bpw={bpw:.3f} | SNR = {snr:6.2f} dB")


if __name__ == "__main__":
    main()
