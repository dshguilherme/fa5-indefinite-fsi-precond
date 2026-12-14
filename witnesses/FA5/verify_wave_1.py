#!/usr/bin/env python3
"""Deterministic SymPy + NumPy witness for FA-5 Wave-1.

Verifies:
1. Symbolic identity for the 2x2 indefinite skew-coupled saddle null vector x_*
   at and above the critical skew-coupling threshold gamma_crit = (eta1*alpha2 + eta2*alpha1)/(2*sqrt(alpha1*alpha2)).
2. Subcritical vs. supercritical field-of-values distance-to-zero across strictly Hermitian SPD
   preconditioners P (confirming L-FA5-002 and refuting L-FA5-003), plus constructive
   Elman-Starkov Riesz-equivalence transfer (L-FA5-004).
3. High-wavenumber Helmholtz-saddle onset: once k^2 > lambda_1 and coupling exceeds shift
   margin, 0 enters W_P(P^-1 A) for every strictly Hermitian SPD preconditioner P.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import sympy as sp
except ModuleNotFoundError:
    venv_py = Path(sys.executable)
    if venv_py.is_file() and os.path.abspath(sys.executable) != str(venv_py):
        os.execv(str(venv_py), [str(venv_py), *sys.argv])
    raise


def verify_symbolic_null_vector() -> dict:
    """Prove symbolically with SymPy that x_*^* A x_* == 0 when |gamma| >= gamma_crit."""
    alpha1, alpha2 = sp.symbols("alpha1 alpha2", positive=True)
    eta1, eta2 = sp.symbols("eta1 eta2", nonnegative=True)
    g_re, g_im = sp.symbols("g_re g_im", real=True)
    gamma = g_re + sp.I * g_im
    g_abs = sp.symbols("g_abs", positive=True)

    # Substitute g_re^2 + g_im^2 = g_abs^2 via polar form gamma = g_abs * exp(I * phi)
    phi = sp.symbols("phi", real=True)
    gamma_p = g_abs * sp.exp(sp.I * phi)
    s = sp.symbols("s", real=True)  # s = (eta1*alpha2 + eta2*alpha1) / (2 * g_abs * sqrt(alpha1*alpha2))
    c_sq = 1 - s**2
    root_term = sp.symbols("root_term", real=True)  # sqrt(1 - s^2)

    u = sp.sqrt(alpha2)
    v = sp.sqrt(alpha1) * sp.exp(-sp.I * phi) * (root_term - sp.I * s)

    A = sp.Matrix(
        [
            [alpha1 + sp.I * eta1, gamma_p],
            [-sp.conjugate(gamma_p), -alpha2 + sp.I * eta2],
        ]
    )
    x = sp.Matrix([u, v])
    quad = (x.H * A * x)[0, 0]
    quad_simplified = sp.simplify(
        quad.subs(root_term**2, 1 - s**2)
        .expand(complex=True)
        .subs(root_term**2, 1 - s**2)
    )
    # Substitute explicit s = (eta1*alpha2 + eta2*alpha1) / (2*g_abs*sqrt(alpha1*alpha2))
    s_expr = (eta1 * alpha2 + eta2 * alpha1) / (2 * g_abs * sp.sqrt(alpha1 * alpha2))
    quad_at_s = sp.simplify(quad_simplified.subs(s, s_expr))

    # Also verify exact norm^2 of x
    norm_sq = sp.simplify((x.H * x)[0, 0].subs(root_term**2, 1 - s**2).expand(complex=True).subs(root_term**2, 1 - s**2))

    return {
        "symbolic_quad_simplified_in_s": str(quad_simplified),
        "symbolic_quad_at_critical_s": str(quad_at_s),
        "symbolic_quad_vanishes": bool(quad_at_s == 0),
        "symbolic_norm_sq": str(norm_sq),
        "symbolic_norm_sq_matches_alpha1_plus_alpha2": bool(sp.simplify(norm_sq - (alpha1 + alpha2)) == 0),
    }


def fov_distance_P_metric(A: np.ndarray, P: np.ndarray, n_angles: int = 720) -> float:
    """Compute exact dist(0, W_P(P^-1 A)) = dist(0, W(P^{-1/2} A P^{-1/2}))."""
    evals, evecs = np.linalg.eigh(P)
    assert np.all(evals > 0), "P must be strictly Hermitian SPD"
    P_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.conj().T
    B = P_inv_sqrt @ A @ P_inv_sqrt
    thetas = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    # 0 is outside W(B) iff max_theta lambda_min(Re(e^{-i theta} B)) > 0
    best_support = -np.inf
    for th in thetas:
        H_th = 0.5 * (np.exp(-1j * th) * B + np.exp(1j * th) * B.conj().T)
        lam_min = float(np.linalg.eigvalsh(H_th)[0])
        if lam_min > best_support:
            best_support = lam_min
    return max(0.0, best_support)


def verify_preconditioner_obstruction_and_transfer() -> dict:
    """Test subcritical separation and supercritical SPD origin-enclosure across SPD preconditioners."""
    alpha1, alpha2 = 1.5, 0.8
    eta1, eta2 = 0.4, 0.3
    gamma_crit = (eta1 * alpha2 + eta2 * alpha1) / (2.0 * math.sqrt(alpha1 * alpha2))

    # Build a deterministic family of strictly Hermitian SPD preconditioners
    spd_preconditioners = {
        "identity": np.eye(2, dtype=np.complex128),
        "diagonal_scaled": np.diag([2.5, 0.4]).astype(np.complex128),
        "coupled_hermitian_spd": np.array([[2.0, 0.6 - 0.5j], [0.6 + 0.5j, 1.5]], dtype=np.complex128),
        "high_contrast_spd": np.array([[100.0, 3.0 + 4.0j], [3.0 - 4.0j, 0.5]], dtype=np.complex128),
    }

    # Subcritical vs critical vs supercritical sweep
    gamma_ratios = [0.0, 0.5, 0.9, 1.0, 1.25, 2.0]
    sweep = []
    for ratio in gamma_ratios:
        gamma = ratio * gamma_crit * np.exp(1j * 0.37)
        A = np.array(
            [
                [alpha1 + 1j * eta1, gamma],
                [-np.conj(gamma), -alpha2 + 1j * eta2],
            ],
            dtype=np.complex128,
        )
        per_p = {}
        for pname, P in spd_preconditioners.items():
            dist = fov_distance_P_metric(A, P)
            per_p[pname] = round(dist, 10)
        # Verify explicit null vector when ratio >= 1.0
        null_residual = None
        if ratio >= 1.0:
            g_abs = abs(gamma)
            s = (eta1 * alpha2 + eta2 * alpha1) / (2.0 * g_abs * math.sqrt(alpha1 * alpha2))
            u = math.sqrt(alpha2)
            v = math.sqrt(alpha1) * (np.conj(gamma) / g_abs) * (math.sqrt(1.0 - s * s) - 1j * s)
            x = np.array([u, v], dtype=np.complex128)
            ray_num = np.vdot(x, A @ x)
            null_residual = float(abs(ray_num))
        sweep.append(
            {
                "gamma_over_gamma_crit": ratio,
                "fov_distances_by_P": per_p,
                "explicit_null_quad_abs": null_residual,
            }
        )

    # High-wavenumber Helmholtz-plate sweep: alpha2(k) = k^2 - lambda1 (lambda1 = 4.0)
    lam1 = 4.0
    eta_f, eta_s = 0.2, 0.15
    gamma_fixed = 0.65 * np.exp(1j * 0.25)
    wavenumbers = [1.5, 2.2, 3.0, 5.0, 8.0]
    wavenumber_sweep = []
    for k in wavenumbers:
        a2_k = k * k - lam1
        if a2_k <= 0:
            # Coercive diagonal regime before resonance
            A_k = np.array([[alpha1 + 1j * eta_s, gamma_fixed], [-np.conj(gamma_fixed), -a2_k + 1j * eta_f]])
            g_crit_k = None
            exceeds = False
        else:
            A_k = np.array([[alpha1 + 1j * eta_s, gamma_fixed], [-np.conj(gamma_fixed), -a2_k + 1j * eta_f]])
            g_crit_k = (eta_s * a2_k + eta_f * alpha1) / (2.0 * math.sqrt(alpha1 * a2_k))
            exceeds = bool(abs(gamma_fixed) >= g_crit_k)
        dists = {pname: round(fov_distance_P_metric(A_k, P), 10) for pname, P in spd_preconditioners.items()}
        wavenumber_sweep.append(
            {
                "k": k,
                "alpha2_k": round(a2_k, 6),
                "gamma_crit_k": round(g_crit_k, 6) if g_crit_k is not None else None,
                "exceeds_margin": exceeds,
                "fov_distances_by_P": dists,
            }
        )

    # Constructive Elman-Starkov check: rotated coercive operator A_rot = -i * A_shifted
    P_riesz = spd_preconditioners["coupled_hermitian_spd"]
    p_eigs = np.linalg.eigvalsh(P_riesz)
    c1, c2 = float(p_eigs[0]), float(p_eigs[1])
    A_damped = np.array([[1.0 + 1.5j, 0.4], [-0.4, -0.8 + 1.5j]], dtype=np.complex128)
    # Phase omega = -i rotates Im(A_damped) into Re(omega * A_damped)
    omega = -1j
    H_rot = 0.5 * (omega * A_damped + np.conj(omega) * A_damped.conj().T)
    delta = float(np.linalg.eigvalsh(H_rot)[0])
    cont_M = float(np.linalg.norm(A_damped, ord=2))
    elman_lower = delta / c2
    actual_dist = fov_distance_P_metric(A_damped, P_riesz)
    rho_bound = (c1 / c2) * (delta / cont_M)

    return {
        "gamma_crit": gamma_crit,
        "coupling_sweep": sweep,
        "wavenumber_sweep": wavenumber_sweep,
        "elman_starkov_check": {
            "c1": round(c1, 8),
            "c2": round(c2, 8),
            "delta": round(delta, 8),
            "cont_M": round(cont_M, 8),
            "lean_lower_bound_delta_over_c2": round(elman_lower, 8),
            "actual_fov_dist": round(actual_dist, 8),
            "bound_holds": bool(actual_dist >= elman_lower - 1e-12),
            "rho_gmres_ratio_lower_bound": round(rho_bound, 8),
            "gmres_contraction_sq_upper_bound": round(1.0 - rho_bound**2, 8),
        },
    }


def main() -> None:
    t0 = time.monotonic()
    sym = verify_symbolic_null_vector()
    num = verify_preconditioner_obstruction_and_transfer()
    elapsed = round(time.monotonic() - t0, 4)

    # Sanity assertions
    assert sym["symbolic_quad_vanishes"], "Symbolic null vector must vanish identically"
    assert sym["symbolic_norm_sq_matches_alpha1_plus_alpha2"], "Symbolic norm squared mismatch"
    for row in num["coupling_sweep"]:
        if row["gamma_over_gamma_crit"] < 1.0:
            assert all(d > 0.0 for d in row["fov_distances_by_P"].values()), "Subcritical must keep 0 outside FOV"
        else:
            assert all(d == 0.0 for d in row["fov_distances_by_P"].values()), "Supercritical must place 0 in W_P"
            assert row["explicit_null_quad_abs"] is not None and row["explicit_null_quad_abs"] < 1e-13
    assert num["elman_starkov_check"]["bound_holds"], "Elman-Starkov lower bound violated"

    out = {
        "program": "FA-5",
        "wave": "wave-1",
        "elapsed_s": elapsed,
        "symbolic_witness": sym,
        "numerical_witness": num,
    }
    out_path = Path(__file__).resolve().parent / "wave_1_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(out_path), "elapsed_s": elapsed}, indent=2))


if __name__ == "__main__":
    main()
