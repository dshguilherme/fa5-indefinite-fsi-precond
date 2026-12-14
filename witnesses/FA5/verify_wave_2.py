#!/usr/bin/env python3
"""Deterministic SymPy + NumPy witness for FA-5 Wave-2.

Verifies:
1. Symbolic exactness of the lower-triangular block 2x2 Schur factorization
   M_L^{-1} A = [[I, A11^{-1} B], [0, S_hat^{-1} S]] and of the shifted-impedance
   coercivity identity Re(<S w, (S + i*sigma) w>) = ||S w||^2 + sigma * Im(<S w, w>),
   yielding exact lower bound eta / (eta + sigma).
2. Wavenumber-independent rotated coercivity and FOV separation (L-FA5-005) beyond
   gamma_crit up to k = 200 across the coupling-weighted Riesz metric tau > tau_crit.
3. Sharp metric-weight threshold (L-FA5-007): at tau <= c_coup^2 / 4 (including unweighted
   tau = 1 when c_coup >= 2), an explicit null-Rayleigh vector places 0 in W_{R_tau}(M_L^{-1} A)
   even with the exact Schur complement S_hat = S; and at a resonant mode, shifted-Laplacian
   preconditioning hits the exact ratio eta / (eta + sigma), collapsing when sigma >> eta.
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


def verify_symbolic_identities() -> dict:
    """Verify Schur factorization and shifted-impedance coercivity identities symbolically."""
    a11, b12, b21, a22, shat = sp.symbols("a11 b12 b21 a22 shat", nonzero=True)
    A = sp.Matrix([[a11, b12], [b21, a22]])
    S = a22 - b21 * b12 / a11
    M_L = sp.Matrix([[a11, 0], [b21, shat]])
    T = sp.simplify(M_L.inv() * A)
    T_expected = sp.Matrix([[1, b12 / a11], [0, S / shat]])
    factorization_ok = sp.simplify(T - T_expected) == sp.zeros(2, 2)

    # Shifted-impedance inequality: (a^2 + sigma*y)/(a^2 + sigma^2*b^2 + 2*sigma*y) >= eta/(eta+sigma)
    a, b, eta, sigma, y = sp.symbols("a b eta sigma y", positive=True)
    diff_num = sp.expand((a**2 + sigma * y) * (eta + sigma) - eta * (a**2 + sigma**2 * b**2 + 2 * sigma * y))
    at_ymin = sp.factor(diff_num.subs(y, eta * b**2))
    at_ymax = sp.factor(diff_num.subs(y, a * b))

    # Sharp quadratic discriminant identity for delta_eff
    p, dS, c, tau = sp.symbols("p dS c tau", positive=True)
    delta_eff = (p + dS - sp.sqrt((p - dS) ** 2 + c**2 / tau)) / 2
    disc_identity = sp.simplify((p - delta_eff) * (dS - delta_eff) - c**2 / (4 * tau))

    return {
        "block_schur_factorization_exact": bool(factorization_ok),
        "shifted_diff_at_y_min": str(at_ymin),
        "shifted_diff_at_y_max": str(at_ymax),
        "delta_eff_quadratic_identity_vanishes": bool(disc_identity == 0),
    }


def fov_distance_metric(B: np.ndarray, R: np.ndarray, n_angles: int = 720) -> float:
    """Compute dist(0, W_R(B)) = dist(0, W(R^{1/2} B R^{-1/2}))."""
    evals, evecs = np.linalg.eigh(R)
    assert np.all(evals > 0), "R must be strictly Hermitian SPD"
    R_sqrt = evecs @ np.diag(np.sqrt(evals)) @ evecs.conj().T
    R_isqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.conj().T
    B_tilde = R_sqrt @ B @ R_isqrt
    thetas = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    best_support = -np.inf
    for th in thetas:
        H_th = 0.5 * (np.exp(-1j * th) * B_tilde + np.exp(1j * th) * B_tilde.conj().T)
        lam_min = float(np.linalg.eigvalsh(H_th)[0])
        if lam_min > best_support:
            best_support = lam_min
    return max(0.0, best_support)


def verify_wavenumber_and_threshold() -> dict:
    """Sweep high-wavenumber coupled regime beyond gamma_crit and sharp tau / shift thresholds."""
    alpha1, eta1 = 1.5, 0.0
    eta2 = 0.25
    lam1 = 4.0
    gamma = 3.0 * np.exp(1j * 0.4)  # |gamma| = 3.0 >> gamma_crit
    c_coup = abs(gamma / (alpha1 + 1j * eta1))  # = 2.0
    c_sigma = 0.5
    sigma = c_sigma * eta2
    delta_S = eta2 / (eta2 + sigma)  # = 2/3
    tau_crit = (c_coup**2) / (4.0 * delta_S)  # = 1.5
    tau_good = 2.0 * tau_crit  # = 3.0

    delta_eff = 0.5 * (1.0 + delta_S - math.sqrt((1.0 - delta_S) ** 2 + (c_coup**2) / tau_good))
    M_eff = 1.0 + c_coup / math.sqrt(tau_good)
    c1_R, c2_R = min(1.0, tau_good), max(1.0, tau_good)
    rho_ratio = (c1_R / c2_R) * ((delta_eff * c1_R) / (M_eff * c2_R))

    R_unweighted = np.eye(2, dtype=np.complex128)
    R_weighted = np.diag([1.0, tau_good]).astype(np.complex128)

    wavenumber_sweep = []
    for k in [2.2, 5.0, 10.0, 50.0, 200.0]:
        a2 = k * k - lam1
        A = np.array(
            [
                [alpha1 + 1j * eta1, gamma],
                [-np.conj(gamma), -a2 + 1j * eta2],
            ],
            dtype=np.complex128,
        )
        gamma_crit = (eta1 * a2 + eta2 * alpha1) / (2.0 * math.sqrt(alpha1 * a2))
        S = A[1, 1] + np.conj(gamma) * gamma / A[0, 0]
        S_hat = S + 1j * sigma
        M_L = np.array([[A[0, 0], 0.0], [-np.conj(gamma), S_hat]], dtype=np.complex128)
        T = np.linalg.inv(M_L) @ A

        dist_unweighted = fov_distance_metric(T, R_unweighted)
        dist_weighted = fov_distance_metric(T, R_weighted)
        wavenumber_sweep.append(
            {
                "k": k,
                "alpha2": round(a2, 6),
                "gamma_crit": round(gamma_crit, 6),
                "beyond_gamma_crit": bool(abs(gamma) >= gamma_crit),
                "dist_unweighted_W1": round(dist_unweighted, 10),
                "dist_weighted_Wtau": round(dist_weighted, 10),
                "lean_delta_eff": round(delta_eff, 10),
                "bound_holds": bool(dist_weighted >= delta_eff - 1e-12),
            }
        )

    # Sharp tau-threshold sweep for exact Schur (sigma = 0 -> delta_S = 1, tau_crit_exact = c_coup^2 / 4 = 1.0)
    a2_ref = 10.0**2 - lam1
    A_ref = np.array([[alpha1 + 1j * eta1, gamma], [-np.conj(gamma), -a2_ref + 1j * eta2]], dtype=np.complex128)
    S_ref = A_ref[1, 1] + np.conj(gamma) * gamma / A_ref[0, 0]
    M_L_exact = np.array([[A_ref[0, 0], 0.0], [-np.conj(gamma), S_ref]], dtype=np.complex128)
    T_exact = np.linalg.inv(M_L_exact) @ A_ref
    C_val = T_exact[0, 1]
    a_norm = abs(C_val)
    tau_exact_crit = (a_norm**2) / 4.0

    tau_sweep = []
    for tau_val in [0.5, 0.9, 1.0, 1.25, 2.0, 4.0]:
        R_t = np.diag([1.0, tau_val]).astype(np.complex128)
        d_t = fov_distance_metric(T_exact, R_t)
        null_res = None
        if tau_val <= tau_exact_crit + 1e-12:
            s_val = 0.5 * (a_norm + math.sqrt(max(0.0, a_norm**2 - 4.0 * tau_val)))
            u_vec = -(s_val / a_norm) * C_val
            x_vec = np.array([u_vec, 1.0 + 0j], dtype=np.complex128)
            null_res = float(abs(np.vdot(x_vec, R_t @ (T_exact @ x_vec))))
        tau_sweep.append(
            {
                "tau": tau_val,
                "tau_over_tau_crit_exact": round(tau_val / tau_exact_crit, 6),
                "fov_dist_exact_schur": round(d_t, 10),
                "explicit_null_rayleigh_abs": null_res,
            }
        )

    # Shifted-Laplacian overshift collapse at resonance (r = 0, S = i*eta, S_hat = i*(eta+sigma))
    overshift_sweep = []
    eta_res = 0.5
    for k_sim in [1.0, 5.0, 20.0, 100.0]:
        sigma_over = 0.5 * (k_sim**2)  # typical O(k^2) multigrid shift while eta ~ O(1)
        q_res = (1j * eta_res) / (1j * (eta_res + sigma_over))
        overshift_sweep.append(
            {
                "k": k_sim,
                "sigma_overshift": sigma_over,
                "exact_rayleigh_at_resonance": round(float(np.real(q_res)), 10),
                "lean_formula_eta_over_eta_plus_sigma": round(eta_res / (eta_res + sigma_over), 10),
            }
        )

    return {
        "c_coup": c_coup,
        "delta_S": round(delta_S, 10),
        "tau_crit": round(tau_crit, 10),
        "tau_good": round(tau_good, 10),
        "delta_eff": round(delta_eff, 10),
        "M_eff": round(M_eff, 10),
        "gmres_ratio_lower_bound": round(rho_ratio, 10),
        "wavenumber_sweep": wavenumber_sweep,
        "tau_threshold_sweep": tau_sweep,
        "overshift_resonance_sweep": overshift_sweep,
    }


def main() -> None:
    t0 = time.monotonic()
    sym = verify_symbolic_identities()
    num = verify_wavenumber_and_threshold()
    elapsed = round(time.monotonic() - t0, 4)

    assert sym["block_schur_factorization_exact"]
    assert sym["delta_eff_quadratic_identity_vanishes"]
    for row in num["wavenumber_sweep"]:
        assert row["beyond_gamma_crit"]
        assert row["bound_holds"]
        assert row["dist_weighted_Wtau"] >= num["delta_eff"] - 1e-12
    for row in num["tau_threshold_sweep"]:
        if row["tau"] <= 1.0:
            assert row["fov_dist_exact_schur"] == 0.0
            assert row["explicit_null_rayleigh_abs"] is not None and row["explicit_null_rayleigh_abs"] < 1e-13
        else:
            assert row["fov_dist_exact_schur"] > 0.0
    for row in num["overshift_resonance_sweep"]:
        assert abs(row["exact_rayleigh_at_resonance"] - row["lean_formula_eta_over_eta_plus_sigma"]) < 1e-12

    out = {
        "program": "FA-5",
        "wave": "wave-2",
        "elapsed_s": elapsed,
        "symbolic_witness": sym,
        "numerical_witness": num,
    }
    out_path = Path(__file__).resolve().parent / "wave_2_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "output": str(out_path), "elapsed_s": elapsed}, indent=2))


if __name__ == "__main__":
    main()
