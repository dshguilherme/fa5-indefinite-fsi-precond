"""Real 3D coupled vibroacoustic benchmark for FA-5 weighted shifted-Schur preconditioning.

Part A: Genuine 3D D-THB two-chamber + immersed Reissner-Mindlin plate FSI system
from dthb-iga (`sim.p3_vibroacoustics` + `sim.p3_complex_3d`), testing sub-resonant and
above-resonance frequencies across mesh refinement and spline degree.

Part B: Large sparse CSR 3D Q1 FEM Helmholtz cavity + 2D plate FSI ladder (up to
22,000+ DOFs), comparing monolithic sparse LU (`splu`), Hermitian SPD block
preconditioning, unweighted/unshifted block-triangular preconditioning, and FA-5
weighted shifted-Schur GMRES (with exact `splu` and inexact `spilu` shifted Schur).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bench_common import (  # noqa: E402
    FA_LEAN_ROOT,
    rss_mib,
    solve_gmres_counted,
    timed_traced_call,
    write_and_record_benchmark,
)

_FA5_WITNESS_DIR = FA_LEAN_ROOT / "witnesses" / "FA5"
if str(_FA5_WITNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_FA5_WITNESS_DIR))
_VENV_SITE = Path(sys.prefix) / "lib"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.append(str(_VENV_SITE))

from verify_wave_3 import (  # noqa: E402
    build_3d_fsi_riesz_operators,
    fov_distance_metric,
    gmres_in_r_metric,
)
from sim.exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d  # noqa: E402
from sim.p3_complex_3d import (  # noqa: E402
    build_baffled_box_poset_3d,
    build_dthb_complex_3d,
)
from sim.p3_vibroacoustics import (  # noqa: E402
    _eval_3d_vec_comp,
    assemble_mixed_acoustics_3d,
    solve_reissner_mindlin_vibration_2d,
)


# ---------------------------------------------------------------------------
# Part A: Real 3D D-THB two-chamber + immersed plate vibroacoustic FSI
# ---------------------------------------------------------------------------


def assemble_dthb_va_blocks(
    nx0: int,
    ny0: int,
    nz0: int,
    p: int,
    omega: float,
    eta_s: float = 0.03,
) -> dict:
    """Assemble real 3D D-THB coupled two-chamber + flexible plate FSI matrices."""
    bbox = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    z_plate = 0.5
    rho0, c0 = 1.225, 343.0
    x0, x1, y0, y1, z0, _ = bbox
    baffles = [(2, z_plate, x0, x1, y0, y1)]

    poset3 = build_baffled_box_poset_3d(bbox, baffles, nx0, ny0, nz0, max_level=0, quad_1d_n=p + 1)
    u0_3 = list(range(len(poset3.levels[0].vertices)))
    cpx3 = build_dthb_complex_3d(poset3, p=p, U0_sets=[u0_3], diversified=True)

    mats = assemble_mixed_acoustics_3d(
        cpx3,
        rho0=rho0,
        c0=c0,
        gamma_n=25.0,
        inlet_x0=True,
        outlet_x1=True,
        baffle_planes=(),
    )

    gl3 = poset3.levels[-1]
    q_rhs = np.zeros(cpx3.n3, dtype=np.complex128)
    for v in gl3.vertices:
        if v.sub_box[5] <= z_plate + 1e-12:
            ap, [Np] = cpx3.V3.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            if len(ap) > 0:
                cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z_plate)
                src = np.exp(
                    -20.0
                    * (
                        (v.quad_pts[:, 0] - cx) ** 2
                        + (v.quad_pts[:, 1] - cy) ** 2
                        + (v.quad_pts[:, 2] - cz) ** 2
                    )
                )
                q_rhs[ap] += Np.T @ (v.quad_wts * src)

    M_u = mats["M_u"].toarray()
    M_p = mats["M_p"].toarray()
    h_min = float(mats["h_min"])
    B_eff = (mats["B"] - mats["B_nit"]).toarray()
    K_uu_real = mats["K_uu_nit"].toarray() + (rho0 * c0 * h_min) * mats["J_u"].toarray()
    K_uu = 1j * omega * rho0 * M_u + K_uu_real
    K_pp_real = (h_min / (rho0 * c0)) * mats["J_p"].toarray()
    K_pp = (1j * omega / (rho0 * c0**2)) * M_p + K_pp_real

    dom2 = Domain2D.from_boxes((x0, x1, y0, y1), [(x0, x1, y0, y1)])
    poset2 = build_graph_poset_2d(dom2, max(4, nx0 * 2), max(4, ny0 * 2), max_level=0, quad_order=p + 2)
    u0_2 = list(range(len(poset2.levels[0].vertices)))
    rm = solve_reissner_mindlin_vibration_2d(
        poset2,
        p=p,
        U_sets=[u0_2],
        thickness=0.01,
        E_mod=7.0e10,
        nu=0.33,
        rho_s=2700.0,
        equal_order=False,
        bc_type="cccc",
    )
    K_s = rm["K"]
    M_s = rm["M"]
    W2 = rm["W"]
    n_s = int(rm["n_dof"])

    n2x, n2y = cpx3.V2x.n_dof, cpx3.V2y.n_dof
    off_z = n2x + n2y
    h_z = gl3.hz
    pen_c = 25.0 * rho0 * c0 / h_z

    C_uw = np.zeros((cpx3.n2, n_s), dtype=np.complex128)
    C_pw = np.zeros((cpx3.n3, n_s), dtype=np.complex128)
    C_pu_extra = np.zeros((cpx3.n3, cpx3.n2), dtype=np.complex128)
    K_uu_c = np.zeros((cpx3.n2, cpx3.n2), dtype=np.complex128)
    F_sp = np.zeros((n_s, cpx3.n3), dtype=np.complex128)

    g1p, g1w = _gauss_1d(p + 1)
    for v2 in poset2.levels[-1].vertices:
        sb2 = v2.box
        px_pts = sb2[0] + g1p * (sb2[1] - sb2[0])
        py_pts = sb2[2] + g1p * (sb2[3] - sb2[2])
        GX, GY = np.meshgrid(px_pts, py_pts, indexing="ij")
        WX, WY = np.meshgrid(g1w * (sb2[1] - sb2[0]), g1w * (sb2[3] - sb2[2]), indexing="ij")
        pts2 = np.column_stack([GX.ravel(), GY.ravel()])
        pts3 = np.column_stack([GX.ravel(), GY.ravel(), np.full(GX.size, z_plate)])
        wts2 = (WX * WY).ravel()

        aw, [Nw] = W2.eval_on_vertex(v2.vid, pts2, max_deriv=0, span_override=True)
        if len(aw) == 0:
            continue

        for v3 in gl3.vertices:
            sb3 = v3.sub_box
            if (
                sb3[0] >= sb2[1] - 1e-12
                or sb3[1] <= sb2[0] + 1e-12
                or sb3[2] >= sb2[3] - 1e-12
                or sb3[3] <= sb2[2] + 1e-12
            ):
                continue
            is_lower = abs(sb3[5] - z_plate) < 1e-11
            is_upper = abs(sb3[4] - z_plate) < 1e-11
            if not (is_lower or is_upper):
                continue
            n_sign = 1.0 if is_lower else -1.0
            az, [Nz] = _eval_3d_vec_comp(cpx3.V2z, v3.vid, pts3, max_deriv=0)
            ap, [Np] = _eval_3d_vec_comp(cpx3.V3, v3.vid, pts3, max_deriv=0)
            if len(az) > 0:
                idx_z = off_z + az
                K_uu_c[np.ix_(idx_z, idx_z)] += pen_c * ((Nz * wts2[:, None]).T @ Nz)
                C_uw[np.ix_(idx_z, aw)] += -pen_c * (1j * omega) * ((Nz * wts2[:, None]).T @ Nw)
            if len(ap) > 0 and len(az) > 0:
                idx_z = off_z + az
                C_pu_extra[np.ix_(ap, idx_z)] += n_sign * ((Np * wts2[:, None]).T @ Nz)
                C_pw[np.ix_(ap, aw)] += n_sign * (1j * omega) * ((Np * wts2[:, None]).T @ Nw)
            if len(ap) > 0:
                F_sp[np.ix_(aw, ap)] += -n_sign * ((Nw * wts2[:, None]).T @ Np)

    B_tot = B_eff - C_pu_extra
    S_dyn = ((1.0 + 1j * eta_s) * K_s - (omega**2) * M_s).astype(np.complex128)

    # Permute to 2-block ordering: Block 1 = structural plate w (n_s),
    # Block 2 = fluid cavity (u, p) (n_f = n2 + n3) so FA-5 weighted Schur applies directly.
    n2, n3 = int(cpx3.n2), int(cpx3.n3)
    n_f = n2 + n3
    A11 = S_dyn
    A22 = np.block([[K_uu + K_uu_c, -B_tot.T], [B_tot, K_pp]])
    B12 = np.hstack([np.zeros((n_s, n2), dtype=np.complex128), F_sp])
    B21 = np.vstack([C_uw, C_pw])
    A_full = np.block([[A11, B12], [B21, A22]])

    rhs = np.concatenate([np.zeros(n_s, dtype=np.complex128), np.zeros(n2, dtype=np.complex128), q_rhs])
    R1 = (K_s + (omega**2) * M_s).astype(np.float64)
    R2 = sla.block_diag(
        (K_uu_real + K_uu_c.real + omega * rho0 * M_u) + 1e-10 * np.eye(n2),
        (omega / (rho0 * c0**2)) * M_p + K_pp_real + 1e-10 * np.eye(n3),
    )

    return {
        "n2": n2,
        "n3": n3,
        "n_s": n_s,
        "n_f": n_f,
        "n_dof": n_s + n_f,
        "z_plate": z_plate,
        "cpx3": cpx3,
        "gl3": gl3,
        "A11": A11,
        "A22": A22,
        "B12": B12,
        "B21": B21,
        "A_full": A_full,
        "rhs": rhs,
        "R1": R1,
        "R2": R2,
        "K_s": K_s,
        "M_s": M_s,
    }


def _dthb_transmission_metrics(cpx3, gl3, z_plate: float, sol_p_w: tuple[np.ndarray, np.ndarray]) -> dict:
    p_sol, w_sol = sol_p_w
    norm_pA_sq = 0.0
    norm_pB_sq = 0.0
    for v in gl3.vertices:
        ap, [Np] = cpx3.V3.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        if len(ap) == 0:
            continue
        p_val = Np @ p_sol[ap]
        e_v = float(np.sum(v.quad_wts * (np.abs(p_val) ** 2)))
        if v.sub_box[5] <= z_plate + 1e-12:
            norm_pA_sq += e_v
        else:
            norm_pB_sq += e_v
    pA = float(np.sqrt(norm_pA_sq))
    pB = float(np.sqrt(norm_pB_sq))
    return {
        "pA_l2": pA,
        "pB_l2": pB,
        "transmission_ratio": pB / max(pA, 1e-30),
        "w_max": float(np.max(np.abs(w_sol))) if len(w_sol) else 0.0,
    }


def run_dthb_3d_suite() -> list[dict]:
    """Run real 3D D-THB coupled vibroacoustic solver comparison."""
    configs = [
        ((2, 2, 2), 1, 300.0, "sub_resonant"),
        ((3, 3, 3), 1, 300.0, "sub_resonant"),
        ((4, 4, 4), 1, 300.0, "sub_resonant"),
        ((3, 3, 3), 2, 300.0, "sub_resonant"),
        ((3, 3, 3), 1, 2200.0, "above_resonance"),
        ((4, 4, 4), 1, 2200.0, "above_resonance"),
    ]
    records: list[dict] = []

    for grid, p, omega, regime in configs:
        t_asm0 = time.perf_counter()
        data = assemble_dthb_va_blocks(*grid, p=p, omega=omega)
        t_asm = time.perf_counter() - t_asm0

        A11, A22 = data["A11"], data["A22"]
        B12, B21 = data["B12"], data["B21"]
        A_full, rhs = data["A_full"], data["rhs"]
        n_s, n_f, n_dof = data["n_s"], data["n_f"], data["n_dof"]
        n2 = data["n2"]
        R1, R2 = data["R1"], data["R2"]

        sol_ref, t_dir, _ = timed_traced_call(lambda: np.linalg.solve(A_full, rhs))
        phys_ref = _dthb_transmission_metrics(
            data["cpx3"], data["gl3"], data["z_plate"], (sol_ref[n_s + n2 :], sol_ref[:n_s])
        )
        sol_norm = max(float(np.linalg.norm(sol_ref)), 1e-30)

        # 1. Unpreconditioned GMRES (checks ||A x - rhs||_2 / ||rhs||_2 <= 1e-8)
        _, it_unprec, info_unprec, res_unprec = solve_gmres_counted(A_full, rhs, precond=None, rtol=1e-8, maxiter=300)

        # Compute R1^{1/2}, R2^{1/2} once for fair energy-metric GMRES across SPD and FA-5
        t_fa5_setup0 = time.perf_counter()
        ev1, U1 = np.linalg.eigh(R1)
        ev1 = np.maximum(ev1, 1e-14)
        R1_sqrt = U1 @ np.diag(np.sqrt(ev1)) @ U1.T
        R1_isqrt = U1 @ np.diag(1.0 / np.sqrt(ev1)) @ U1.T

        ev2, U2 = np.linalg.eigh(R2)
        ev2 = np.maximum(ev2, 1e-14)
        R2_sqrt = U2 @ np.diag(np.sqrt(ev2)) @ U2.T
        R2_isqrt = U2 @ np.diag(1.0 / np.sqrt(ev2)) @ U2.T
        t_riesz_eigh = time.perf_counter() - t_fa5_setup0

        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-30)

        # 2. Hermitian SPD block-diagonal preconditioner in R_spd metric (symmetric preconditioned residual <= 1e-8)
        R_spd = sla.block_diag(R1, R2)
        lu_spd = sla.lu_factor(R_spd)

        def _apply_d_spd(x: np.ndarray) -> np.ndarray:
            return np.concatenate([R1_sqrt @ x[:n_s], R2_sqrt @ x[n_s:]])

        def _apply_d_spd_inv(x: np.ndarray) -> np.ndarray:
            return np.concatenate([R1_isqrt @ x[:n_s], R2_isqrt @ x[n_s:]])

        rhs_spd_r = _apply_d_spd(sla.lu_solve(lu_spd, rhs))
        B_spd_r_op = spla.LinearOperator(
            (n_dof, n_dof),
            matvec=lambda y, luf=lu_spd: _apply_d_spd(sla.lu_solve(luf, A_full @ _apply_d_spd_inv(y))),
            dtype=np.complex128,
        )
        y_spd, it_spd, info_spd, _ = solve_gmres_counted(B_spd_r_op, rhs_spd_r, precond=None, rtol=1e-8, maxiter=300)
        sol_spd = _apply_d_spd_inv(y_spd)
        err_spd = float(np.linalg.norm(sol_spd - sol_ref)) / sol_norm
        true_res_spd = float(np.linalg.norm(A_full @ sol_spd - rhs)) / rhs_norm

        # Also record SPD in unpreconditioned-residual mode for diagnostic transparency
        M_spd = spla.LinearOperator((n_dof, n_dof), matvec=lambda v, luf=lu_spd: sla.lu_solve(luf, v), dtype=np.complex128)
        sol_spd_unp, it_spd_unp, info_spd_unp, res_spd_unp = solve_gmres_counted(
            A_full, rhs, precond=M_spd, rtol=1e-8, maxiter=300
        )
        err_spd_unp = float(np.linalg.norm(sol_spd_unp - sol_ref)) / sol_norm

        # 3. Unweighted unshifted block-triangular (A11_hat = (1/0.92)*A11, exact A22, tau=1 Euclidean)
        A11_hat = (1.0 / 0.92) * A11
        lu_11 = sla.lu_factor(A11_hat)
        lu_22_unshifted = sla.lu_factor(A22)

        def _apply_unshifted(v: np.ndarray, l1=lu_11, l2=lu_22_unshifted) -> np.ndarray:
            v1, v2 = v[:n_s], v[n_s:]
            z1 = sla.lu_solve(l1, v1)
            z2 = sla.lu_solve(l2, v2 - B21 @ z1)
            return np.concatenate([z1, z2])

        # Symmetric preconditioned-residual GMRES (||M^{-1}(b - Ax)||_2 / ||M^{-1}b||_2 <= 1e-8)
        Op_unshifted = spla.LinearOperator(
            (n_dof, n_dof),
            matvec=lambda y: _apply_unshifted(A_full @ y),
            dtype=np.complex128,
        )
        rhs_unsh_pre = _apply_unshifted(rhs)
        sol_unsh, it_unsh, info_unsh, _ = solve_gmres_counted(
            Op_unshifted, rhs_unsh_pre, precond=None, rtol=1e-8, maxiter=300
        )
        err_unsh = float(np.linalg.norm(sol_unsh - sol_ref)) / sol_norm
        true_res_unsh = float(np.linalg.norm(A_full @ sol_unsh - rhs)) / rhs_norm

        M_unshifted = spla.LinearOperator((n_dof, n_dof), matvec=_apply_unshifted, dtype=np.complex128)
        _, it_unsh_unp, info_unsh_unp, res_unsh_unp = solve_gmres_counted(
            A_full, rhs, precond=M_unshifted, rtol=1e-8, maxiter=300
        )

        # 4. FA-5 Weighted Shifted-Schur in R_tau metric (empirical mixed H(div)xL^2 Schur shift)
        t_fa5_schur0 = time.perf_counter()
        S_exact = A22 - B21 @ np.linalg.solve(A11, B12)
        S_riesz = R2_isqrt @ S_exact @ R2_isqrt
        S_im = (S_riesz - S_riesz.conj().T) / (2j)
        eigs_im = np.linalg.eigvalsh(S_im)
        s_im_min = float(eigs_im[0])
        s_im_max = float(eigs_im[-1])
        eta_min = float(np.min(np.abs(eigs_im)))
        pos_fraction = float(np.mean(eigs_im >= 0.0))
        shift_sign = 1.0 if pos_fraction >= 0.5 else -1.0
        sigma = 0.25 * max(eta_min, 1e-3)
        S_hat = S_exact + (shift_sign * 1j * sigma) * R2
        lu_S = sla.lu_factor(S_hat)

        C_riesz = R1_isqrt @ B12 @ R2_isqrt
        c_coup = float(np.linalg.norm(C_riesz, ord=2))
        tau_opt = max(1.0, 2.0 * (c_coup + 1.0))
        t_fa5_schur = time.perf_counter() - t_fa5_schur0

        def _precond_fa5_exact(v: np.ndarray, l1=lu_11, ls=lu_S) -> np.ndarray:
            v1, v2 = v[:n_s], v[n_s:]
            z1 = sla.lu_solve(l1, v1)
            z2 = sla.lu_solve(ls, v2 - B21 @ z1)
            return np.concatenate([z1, z2])

        t_fa5_0 = time.perf_counter()

        def _apply_d_tau(x: np.ndarray) -> np.ndarray:
            return np.concatenate([R1_sqrt @ x[:n_s], np.sqrt(tau_opt) * (R2_sqrt @ x[n_s:])])

        def _apply_d_tau_inv(x: np.ndarray) -> np.ndarray:
            return np.concatenate([R1_isqrt @ x[:n_s], (1.0 / np.sqrt(tau_opt)) * (R2_isqrt @ x[n_s:])])

        rhs_tau = _apply_d_tau(_precond_fa5_exact(rhs))
        B_tau_op = spla.LinearOperator(
            (n_dof, n_dof),
            matvec=lambda y: _apply_d_tau(_precond_fa5_exact(A_full @ _apply_d_tau_inv(y))),
            dtype=np.complex128,
        )
        y_fa5, it_fa5, info_fa5, _ = solve_gmres_counted(B_tau_op, rhs_tau, precond=None, rtol=1e-8, maxiter=300)
        sol_fa5 = _apply_d_tau_inv(y_fa5)
        t_fa5 = time.perf_counter() - t_fa5_0
        t_fa5_total = t_riesz_eigh + t_fa5_schur + t_fa5
        err_fa5 = float(np.linalg.norm(sol_fa5 - sol_ref)) / sol_norm
        true_res_fa5 = float(np.linalg.norm(A_full @ sol_fa5 - rhs)) / rhs_norm

        M_fa5_op = spla.LinearOperator((n_dof, n_dof), matvec=_precond_fa5_exact, dtype=np.complex128)
        sol_fa5_unp, it_fa5_unp, info_fa5_unp, res_fa5_unp = solve_gmres_counted(
            A_full, rhs, precond=M_fa5_op, rtol=1e-8, maxiter=300
        )
        err_fa5_unp = float(np.linalg.norm(sol_fa5_unp - sol_ref)) / sol_norm

        phys_fa5 = _dthb_transmission_metrics(
            data["cpx3"], data["gl3"], data["z_plate"], (sol_fa5[n_s + n2 :], sol_fa5[:n_s])
        )

        rec = {
            "grid": list(grid),
            "p": p,
            "omega": omega,
            "regime": regime,
            "n_s": n_s,
            "n2": n2,
            "n3": data["n3"],
            "n_dof": n_dof,
            "assembly_sec": round(t_asm, 4),
            "direct_sec": round(t_dir, 4),
            "fa5_sec": round(t_fa5, 4),
            "fa5_total_sec": round(t_fa5_total, 4),
            "tau_opt": round(tau_opt, 3),
            "c_coup_riesz": round(c_coup, 6),
            "sigma": round(sigma, 6),
            "s_im_eig_min": round(s_im_min, 4),
            "s_im_eig_max": round(s_im_max, 4),
            "iters_unpreconditioned": it_unprec,
            "conv_unpreconditioned": info_unprec == 0,
            "res_unpreconditioned": float(f"{res_unprec:.3e}"),
            "iters_spd_block": it_spd,
            "conv_spd_block": info_spd == 0,
            "err_spd_block": float(f"{err_spd:.3e}"),
            "true_res_spd_block": float(f"{true_res_spd:.3e}"),
            "iters_spd_unprec_stop": it_spd_unp,
            "conv_spd_unprec_stop": info_spd_unp == 0,
            "res_spd_unprec_stop": float(f"{res_spd_unp:.3e}"),
            "err_spd_unprec_stop": float(f"{err_spd_unp:.3e}"),
            "iters_unshifted_euclid": it_unsh,
            "conv_unshifted_euclid": info_unsh == 0,
            "err_unshifted_euclid": float(f"{err_unsh:.3e}"),
            "true_res_unshifted_euclid": float(f"{true_res_unsh:.3e}"),
            "iters_unshifted_unprec_stop": it_unsh_unp,
            "conv_unshifted_unprec_stop": info_unsh_unp == 0,
            "res_unshifted_unprec_stop": float(f"{res_unsh_unp:.3e}"),
            "iters_fa5_weighted_schur": it_fa5,
            "conv_fa5_weighted_schur": info_fa5 == 0,
            "err_fa5_vs_direct": float(f"{err_fa5:.3e}"),
            "true_res_fa5_rtau": float(f"{true_res_fa5:.3e}"),
            "iters_fa5_unprec_stop": it_fa5_unp,
            "conv_fa5_unprec_stop": info_fa5_unp == 0,
            "res_fa5_unprec_stop": float(f"{res_fa5_unp:.3e}"),
            "err_fa5_unprec_stop": float(f"{err_fa5_unp:.3e}"),
            "transmission_ratio_direct": round(phys_ref["transmission_ratio"], 6),
            "transmission_ratio_fa5": round(phys_fa5["transmission_ratio"], 6),
            "w_max_direct": float(f"{phys_ref['w_max']:.4e}"),
            "w_max_fa5": float(f"{phys_fa5['w_max']:.4e}"),
        }
        records.append(rec)
        print(
            f"[FA-5 D-THB] grid={grid} p={p} omega={omega:.0f} ({regime}) DOFs={n_dof} | "
            f"Unprec={it_unprec}(ok={info_unprec==0}) SPD_R={it_spd}(ok={info_spd==0},err={err_spd:.1e}) "
            f"Unsh={it_unsh}({it_unsh_unp}u) FA5_Rtau={it_fa5}({it_fa5_unp}u, err={err_fa5:.1e}) "
            f"S_im=[{s_im_min:.2f},{s_im_max:.2f}]"
        )
    return records


# ---------------------------------------------------------------------------
# Part B: Large Sparse CSR 3D FEM Helmholtz + Plate Coupled Refinement Ladder
# ---------------------------------------------------------------------------


def _1d_q1_fem(n_elem: int, dirichlet_ends: bool) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Assemble 1D linear Q1 stiffness and mass matrices on [0, 1]."""
    h = 1.0 / n_elem
    n_nodes = n_elem + 1
    k_loc = (1.0 / h) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    m_loc = (h / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    K = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    M = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for e in range(n_elem):
        sl = slice(e, e + 2)
        K[sl, sl] += k_loc
        M[sl, sl] += m_loc
    if dirichlet_ends:
        K = K[1:-1, 1:-1]
        M = M[1:-1, 1:-1]
    return sp.csr_matrix(K), sp.csr_matrix(M)


def build_sparse_3d_fem_fsi(
    n_elem: int,
    omega: float = 6.8,
    eta_s: float = 0.08,
    eta_bulk: float = 0.25,
    eta_imp: float = 0.45,
) -> dict:
    """Assemble sparse CSR 3D Q1 FEM Helmholtz cavity + 2D clamped plate FSI system."""
    Kx, Mx = _1d_q1_fem(n_elem, dirichlet_ends=True)
    Ky, My = _1d_q1_fem(n_elem, dirichlet_ends=True)
    Kz, Mz = _1d_q1_fem(n_elem, dirichlet_ends=False)  # Neumann at z=0, Robin at z=1

    n_xy = Kx.shape[0]
    n_z = Kz.shape[0]

    # 2D plate on z=0 (Q1 discretization of elastic membrane/plate interior DOFs)
    K_2d = sp.kron(Kx, My, format="csr") + sp.kron(Mx, Ky, format="csr")
    M_2d = sp.kron(Mx, My, format="csr")
    n_s = K_2d.shape[0]
    R1 = (K_2d + M_2d).tocsr()
    # Normalized damped structural stiffness: K_s - 0.35*omega^2 M_s + i*eta_s*R1
    A11 = (1.2 * K_2d - (0.35 * omega**2) * M_2d + (1j * eta_s) * R1).tocsr()

    # 3D acoustic cavity: K_3d = Kx x My x Mz + Mx x Ky x Mz + Mx x My x Kz
    I_z = sp.eye(n_z, format="csr")
    K_3d = (
        sp.kron(K_2d, Mz, format="csr")
        + sp.kron(M_2d, Kz, format="csr")
    ).tocsr()
    M_3d = sp.kron(M_2d, Mz, format="csr").tocsr()
    # Boundary Robin mass on z=1
    E_z1 = sp.diags([np.array([0.0] * (n_z - 1) + [1.0])], [0], format="csr")
    B_imp = sp.kron(M_2d, E_z1, format="csr").tocsr()

    R2 = (K_3d + M_3d).tocsr()
    n_f = R2.shape[0]
    A22 = (
        (K_3d - (omega**2) * M_3d)
        - 1j * (eta_bulk * R2 + eta_imp * B_imp)
    ).tocsr()

    # Trace coupling between 2D plate (n_s) and z=0 slice of 3D cavity (n_s x n_z)
    e0_col = sp.csr_matrix(([1.0], ([0], [0])), shape=(n_z, 1))
    B_trace = (0.45 * omega) * sp.kron(M_2d, e0_col, format="csr").tocsr()  # (n_f, n_s)
    B12 = B_trace.T.tocsr()        # (n_s, n_f)
    B21 = (-B_trace).tocsr()       # (n_f, n_s)

    A_full = sp.bmat([[A11, B12], [-B21, -A22]], format="csc")

    rng = np.random.default_rng(2026)
    rhs_s = np.ones(n_s, dtype=np.complex128) * (1.0 / max(n_s, 1))
    rhs_f = (rng.normal(size=n_f) + 0.25j * rng.normal(size=n_f)) / np.sqrt(n_f)
    rhs = np.concatenate([rhs_s, rhs_f])

    return {
        "n_elem": n_elem,
        "n_s": n_s,
        "n_f": n_f,
        "n_dof": n_s + n_f,
        "nnz_A": int(A_full.nnz),
        "A11": A11,
        "A22": A22,
        "B12": B12,
        "B21": B21,
        "R1": R1,
        "R2": R2,
        "A_full": A_full,
        "rhs": rhs,
    }


def _solve_sparse_3d_case(data: dict, sigma: float, tau_opt: float) -> dict:
    """Benchmark monolithic LU, SPD, unshifted ILU, FA-5 ILU, and FA-5 exact shifted-Schur."""
    n_s, n_f, n_dof = data["n_s"], data["n_f"], data["n_dof"]
    A11, A22 = data["A11"], data["A22"]
    B12, B21 = data["B12"], data["B21"]
    R1, R2 = data["R1"], data["R2"]
    A_full, rhs = data["A_full"], data["rhs"]

    def _run_monolithic():
        lu = spla.splu(A_full)
        return lu.solve(rhs), int(lu.nnz)

    (sol_mono, mono_nnz), t_mono, peak_mono_mib = timed_traced_call(_run_monolithic)
    mono_norm = max(float(np.linalg.norm(sol_mono)), 1e-30)
    rhs_norm = max(float(np.linalg.norm(rhs)), 1e-30)

    neg_re_a11 = int(np.sum(np.linalg.eigvalsh(0.5 * (A11 + A11.conj().T).toarray().real) < 0.0))
    neg_re_a22: int | None = None
    if n_f <= 4500:
        neg_re_a22 = int(np.sum(np.linalg.eigvalsh(0.5 * (A22 + A22.conj().T).toarray().real) < 0.0))

    def _run_spd():
        lu_r1 = spla.splu(R1.tocsc())
        lu_r2 = spla.splu(R2.tocsc())
        d_spd = np.concatenate([np.sqrt(np.maximum(R1.diagonal(), 1e-12)), np.sqrt(np.maximum(R2.diagonal(), 1e-12))])
        d_spd_inv = 1.0 / d_spd

        def _apply_spd(v: np.ndarray) -> np.ndarray:
            v1, v2 = v[:n_s], v[n_s:]
            z1 = lu_r1.solve(v1.real) + 1j * lu_r1.solve(v1.imag)
            z2 = lu_r2.solve(v2.real) + 1j * lu_r2.solve(v2.imag)
            return np.concatenate([z1, z2])

        B_spd = spla.LinearOperator(
            (n_dof, n_dof),
            matvec=lambda y: d_spd * _apply_spd(A_full @ (d_spd_inv * y)),
            dtype=np.complex128,
        )
        y_s, it_s, info_s, _ = solve_gmres_counted(
            B_spd, d_spd * _apply_spd(rhs), precond=None, rtol=1e-8, maxiter=250
        )
        return d_spd_inv * y_s, it_s, info_s

    (sol_spd, it_spd, info_spd), t_spd, _ = timed_traced_call(_run_spd)
    err_spd = float(np.linalg.norm(sol_spd - sol_mono)) / mono_norm
    true_res_spd = float(np.linalg.norm(A_full @ sol_spd - rhs)) / rhs_norm

    A11_hat = ((1.0 / 0.95) * A11).tocsc()

    def _run_unshifted_ilu():
        l1 = spla.splu(A11_hat)
        i2 = spla.spilu((-A22).tocsc(), drop_tol=5e-3, fill_factor=15)

        def _apply_unshifted(v):
            z1 = l1.solve(v[:n_s])
            z2 = i2.solve(v[n_s:] + B21 @ z1)
            return np.concatenate([z1, z2])

        Op_unsh = spla.LinearOperator(
            (n_dof, n_dof),
            matvec=lambda y: _apply_unshifted(A_full @ y),
            dtype=np.complex128,
        )
        return solve_gmres_counted(Op_unsh, _apply_unshifted(rhs), precond=None, rtol=1e-8, maxiter=250)

    (sol_unsh, it_unsh, info_unsh, _), t_unsh, _ = timed_traced_call(_run_unshifted_ilu)
    err_unsh = float(np.linalg.norm(sol_unsh - sol_mono)) / mono_norm
    true_res_unsh = float(np.linalg.norm(A_full @ sol_unsh - rhs)) / rhs_norm

    a11_diag_inv = sp.diags([1.0 / A11_hat.diagonal()], [0], format="csc")
    S_hat_sparse = (-A22 + B21 @ a11_diag_inv @ B12 + (1j * sigma) * R2).tocsc()

    def _solve_fa5_with_factor(use_ilu: bool):
        l1 = spla.splu(A11_hat)
        f2 = (
            spla.spilu(S_hat_sparse, drop_tol=5e-3, fill_factor=15)
            if use_ilu
            else spla.splu(S_hat_sparse)
        )
        d1_sqrt = np.sqrt(np.maximum(R1.diagonal(), 1e-12))
        d2_sqrt = np.sqrt(tau_opt * np.maximum(R2.diagonal(), 1e-12))
        d_sqrt = np.concatenate([d1_sqrt, d2_sqrt])
        d_isqrt = 1.0 / d_sqrt

        def _apply_m_inv(v):
            z1 = l1.solve(v[:n_s])
            z2 = f2.solve(v[n_s:] + B21 @ z1)
            return np.concatenate([z1, z2])

        B_op = spla.LinearOperator(
            (n_dof, n_dof),
            matvec=lambda y: d_sqrt * _apply_m_inv(A_full @ (d_isqrt * y)),
            dtype=np.complex128,
        )
        rhs_tau = d_sqrt * _apply_m_inv(rhs)
        y, iters, info, _ = solve_gmres_counted(
            B_op, rhs_tau, precond=None, rtol=1e-8, maxiter=250
        )
        return d_isqrt * y, iters, info, int(l1.nnz + f2.nnz)

    (sol_fa5_ilu, it_fa5_ilu, info_fa5_ilu, nnz_fa5_ilu), t_fa5_ilu, peak_fa5_ilu_mib = timed_traced_call(
        lambda: _solve_fa5_with_factor(True)
    )
    err_fa5_ilu = float(np.linalg.norm(sol_fa5_ilu - sol_mono)) / mono_norm
    true_res_fa5_ilu = float(np.linalg.norm(A_full @ sol_fa5_ilu - rhs)) / rhs_norm

    (sol_fa5_ex, it_fa5_ex, info_fa5_ex, _), t_fa5_ex, _ = timed_traced_call(
        lambda: _solve_fa5_with_factor(False)
    )
    err_fa5_ex = float(np.linalg.norm(sol_fa5_ex - sol_mono)) / mono_norm
    true_res_fa5_ex = float(np.linalg.norm(A_full @ sol_fa5_ex - rhs)) / rhs_norm

    return {
        "n_elem": data["n_elem"],
        "n_s": n_s,
        "n_f": n_f,
        "n_dof": n_dof,
        "nnz_A": data["nnz_A"],
        "neg_re_A11": neg_re_a11,
        "neg_re_A22": neg_re_a22,
        "mono_lu_sec": round(t_mono, 4),
        "mono_lu_nnz": mono_nnz,
        "mono_fill_ratio": round(mono_nnz / max(data["nnz_A"], 1), 2),
        "mono_peak_traced_mib": round(peak_mono_mib, 2),
        "spd_iters": it_spd,
        "spd_conv": info_spd == 0,
        "spd_sec": round(t_spd, 4),
        "spd_err": float(f"{err_spd:.3e}"),
        "spd_true_res": float(f"{true_res_spd:.3e}"),
        "unshifted_ilu_iters": it_unsh,
        "unshifted_ilu_conv": info_unsh == 0,
        "unshifted_ilu_sec": round(t_unsh, 4),
        "unshifted_ilu_err": float(f"{err_unsh:.3e}"),
        "unshifted_ilu_true_res": float(f"{true_res_unsh:.3e}"),
        "fa5_ilu_iters": it_fa5_ilu,
        "fa5_ilu_conv": info_fa5_ilu == 0,
        "fa5_ilu_sec": round(t_fa5_ilu, 4),
        "fa5_ilu_nnz": nnz_fa5_ilu,
        "fa5_ilu_fill_ratio": round(nnz_fa5_ilu / max(data["nnz_A"], 1), 2),
        "fa5_ilu_peak_traced_mib": round(peak_fa5_ilu_mib, 2),
        "fa5_ilu_err": float(f"{err_fa5_ilu:.3e}"),
        "fa5_ilu_true_res": float(f"{true_res_fa5_ilu:.3e}"),
        "fa5_exact_schur_iters": it_fa5_ex,
        "fa5_exact_schur_conv": info_fa5_ex == 0,
        "fa5_exact_schur_sec": round(t_fa5_ex, 4),
        "fa5_exact_schur_err": float(f"{err_fa5_ex:.3e}"),
        "fa5_exact_schur_true_res": float(f"{true_res_fa5_ex:.3e}"),
    }


def run_sparse_3d_ladder() -> list[dict]:
    """Run sparse 3D FEM Helmholtz + plate coupled ladder up to 21,870 DOFs."""
    ladder = [8, 12, 16, 20, 24, 28]
    records: list[dict] = []
    for n_elem in ladder:
        t_asm0 = time.perf_counter()
        data = build_sparse_3d_fem_fsi(n_elem=n_elem, omega=6.8, eta_s=0.08, eta_bulk=0.25, eta_imp=0.45)
        t_asm = time.perf_counter() - t_asm0
        rec = _solve_sparse_3d_case(data, sigma=0.06, tau_opt=2.5)
        rec["assembly_sec"] = round(t_asm, 4)
        records.append(rec)
        print(
            f"[FA-5 Sparse 3D] n={n_elem} DOFs={rec['n_dof']} | MonoLU={rec['mono_lu_sec']:.3f}s (fill={rec['mono_fill_ratio']}x) | "
            f"SPD={rec['spd_iters']}it ({rec['spd_sec']:.3f}s) | UnshILU={rec['unshifted_ilu_iters']}it ({rec['unshifted_ilu_sec']:.3f}s) | "
            f"FA5-ILU={rec['fa5_ilu_iters']}it ({rec['fa5_ilu_sec']:.3f}s, fill={rec['fa5_ilu_fill_ratio']}x) | "
            f"FA5-ExactSchur={rec['fa5_exact_schur_iters']}it ({rec['fa5_exact_schur_sec']:.3f}s)"
        )
    return records


def run_wavenumber_low_damping_sweep() -> list[dict]:
    """Part C: Wavenumber & low-bulk-damping stress sweep on 4,050-DOF 3D coupled FEM."""
    n_elem = 16
    eta_bulk = 0.02
    eta_imp = 0.45
    omegas = [2.4, 5.2, 6.8, 9.5, 12.0]
    records: list[dict] = []

    for omega in omegas:
        data = build_sparse_3d_fem_fsi(
            n_elem=n_elem, omega=omega, eta_s=0.02, eta_bulk=eta_bulk, eta_imp=eta_imp
        )
        # Coupling norm proxy ||B12||_{op} scales linearly with omega.
        # FA-5 L-FA5-007/008 requires shift sigma <= c_sigma * eta_S (not sigma >> eta_bulk).
        b12_fro = float(sp.linalg.norm(data["B12"]))
        sigma_shift = 0.25 * eta_bulk
        tau_k = 2.5
        rec = _solve_sparse_3d_case(data, sigma=sigma_shift, tau_opt=tau_k)
        rec.update({
            "omega": omega,
            "eta_bulk": eta_bulk,
            "eta_imp": eta_imp,
            "sigma_shift": round(sigma_shift, 4),
            "tau_opt": round(tau_k, 3),
            "b12_fro_norm": round(b12_fro, 6),
        })
        records.append(rec)
        print(
            f"[FA-5 WaveSweep] omega={omega:4.1f} eta_bulk={eta_bulk} ||B12||={b12_fro:.4f} | "
            f"SPD={rec['spd_iters']}(ok={rec['spd_conv']}) UnshILU={rec['unshifted_ilu_iters']}(ok={rec['unshifted_ilu_conv']}) "
            f"FA5-ILU={rec['fa5_ilu_iters']}(ok={rec['fa5_ilu_conv']}) FA5-Ex={rec['fa5_exact_schur_iters']}(ok={rec['fa5_exact_schur_conv']})"
        )
    return records


def run_overshift_ablation() -> list[dict]:
    """Deterministic 5-point shift ceiling ablation on the exact Part C 4,050-DOF operator."""
    data = build_sparse_3d_fem_fsi(
        n_elem=16, omega=12.0, eta_s=0.02, eta_bulk=0.02, eta_imp=0.45
    )
    n_s, _, n_dof = data["n_s"], data["n_f"], data["n_dof"]
    A11, A22, B12, B21 = data["A11"], data["A22"], data["B12"], data["B21"]
    R1, R2, A_full, rhs = data["R1"], data["R2"], data["A_full"], data["rhs"]

    A11_hat = ((1.0 / 0.95) * A11).tocsc()
    a11_diag_inv = sp.diags([1.0 / A11_hat.diagonal()], [0], format="csc")
    l1 = spla.splu(A11_hat)
    tau_opt = 2.5
    d1_sqrt = np.sqrt(np.maximum(R1.diagonal(), 1e-12))
    d2_sqrt = np.sqrt(tau_opt * np.maximum(R2.diagonal(), 1e-12))
    d_sqrt = np.concatenate([d1_sqrt, d2_sqrt])
    d_isqrt = 1.0 / d_sqrt
    rhs_norm = max(float(np.linalg.norm(rhs)), 1e-30)

    records = []
    for sig in [0.005, 0.02, 0.10, 0.30, 0.60]:
        S_hat_sparse = (-A22 + B21 @ a11_diag_inv @ B12 + (1j * sig) * R2).tocsc()
        row: dict = {"sigma": sig, "ratio_eta": sig / 0.02}
        for use_ilu in (False, True):
            f2 = (
                spla.spilu(S_hat_sparse, drop_tol=5e-3, fill_factor=15)
                if use_ilu
                else spla.splu(S_hat_sparse)
            )

            def _apply_m_inv(v: np.ndarray, f2=f2) -> np.ndarray:
                z1 = l1.solve(v[:n_s])
                z2 = f2.solve(v[n_s:] + B21 @ z1)
                return np.concatenate([z1, z2])

            B_op = spla.LinearOperator(
                (n_dof, n_dof),
                matvec=lambda y: d_sqrt * _apply_m_inv(A_full @ (d_isqrt * y)),
                dtype=np.complex128,
            )
            rhs_tau = d_sqrt * _apply_m_inv(rhs)
            y_sol, iters, info, _ = solve_gmres_counted(
                B_op, rhs_tau, precond=None, rtol=1e-8, maxiter=250
            )
            x_sol = d_isqrt * y_sol
            true_res = float(np.linalg.norm(A_full @ x_sol - rhs)) / rhs_norm
            key = "ilu_iters" if use_ilu else "exact_iters"
            conv_key = "ilu_conv" if use_ilu else "exact_conv"
            res_key = "ilu_true_res" if use_ilu else "exact_true_res"
            row[key] = int(iters)
            row[conv_key] = bool(info == 0)
            row[res_key] = float(f"{true_res:.3e}")
        records.append(row)
        print(
            f"[FA-5 Overshift] sigma={sig:5.3f} | Exact={row['exact_iters']}it "
            f"ILU={row['ilu_iters']}it"
        )
    return records


def run_shift_and_coupling_ablation() -> dict:
    """Part D: Targeted ablations isolating (D1) low-fill shift regularization and (D2) two-sided tau necessity."""
    import math

    # (D1) Zero-pivot low-fill ILU inner solver on high-wavenumber low-damping cavity (omega=11.5, eta_bulk=0.001)
    d1 = build_sparse_3d_fem_fsi(n_elem=12, omega=11.5, eta_s=0.01, eta_bulk=0.001, eta_imp=0.005)
    n_s1, n_f1, n_dof1 = d1["n_s"], d1["n_f"], d1["n_dof"]
    neg_d1_a11 = int(np.sum(np.linalg.eigvalsh(0.5 * (d1["A11"] + d1["A11"].conj().T).toarray().real) < 0.0))
    neg_d1_a22 = int(np.sum(np.linalg.eigvalsh(0.5 * (d1["A22"] + d1["A22"].conj().T).toarray().real) < 0.0))
    A11_hat1 = ((1.0 / 0.95) * d1["A11"]).tocsc()
    l1_1 = spla.splu(A11_hat1)
    a11_diag_inv1 = sp.diags([1.0 / A11_hat1.diagonal()], [0], format="csc")
    S0_1 = (-d1["A22"] + d1["B21"] @ a11_diag_inv1 @ d1["B12"]).tocsc()

    d1_rows = []
    for sig in [0.0, 0.0025, 0.01, 0.05, 0.25, 1.0]:
        Sh = (S0_1 + (1j * sig) * d1["R2"]).tocsc()
        f2 = spla.spilu(Sh, drop_tol=5e-2, fill_factor=2.0, diag_pivot_thresh=0.0)

        def _mv1(v, f2=f2):
            z1 = l1_1.solve(v[:n_s1])
            z2 = f2.solve(v[n_s1:] + d1["B21"] @ z1)
            return np.concatenate([z1, z2])

        M1 = spla.LinearOperator((n_dof1, n_dof1), matvec=_mv1, dtype=np.complex128)
        (_, it1, info1, res1), t1, _ = timed_traced_call(
            lambda M1=M1: solve_gmres_counted(d1["A_full"], d1["rhs"], precond=M1, rtol=1e-8, maxiter=250)
        )
        d1_rows.append({
            "sigma": sig,
            "iters": int(it1),
            "conv": bool(info1 == 0),
            "sec": round(t1, 4),
            "final_rel_res": float(f"{res1:.3e}"),
        })
        print(f"[FA-5 PartD-D1] sigma={sig:6.4f} | iters={it1:3d} conv={info1==0} sec={t1:.3f}s")

    # (D2) Strong-coupling two-sided tau-window necessity on genuine indefinite 3D Riesz FSI (n=4, omega=9.5, scale=8.0, p1=0.80)
    d2_omega, d2_eta_bulk, d2_eta_imp = 9.5, 0.85, 0.4
    sd = build_3d_fsi_riesz_operators(n=4, omega=d2_omega, eta_bulk=d2_eta_bulk, eta_imp=d2_eta_imp)
    scale = 8.0
    A11, A22 = sd["A11"], sd["A22"]
    B12, B21 = scale * sd["B12"], scale * sd["B21"]
    n_s2, n_f2 = sd["n_s"], sd["n_f"]
    neg_d2_a11 = int(np.sum(np.linalg.eigvalsh(0.5 * (A11 + A11.conj().T).real) < 0.0))
    neg_d2_a22 = int(np.sum(np.linalg.eigvalsh(0.5 * (A22 + A22.conj().T).real) < 0.0))
    S_op = A22 - B21 @ (np.linalg.inv(A11) @ B12)
    eta_S = float(np.linalg.eigvalsh((S_op.conj().T - S_op) / (2j))[0])
    sig2 = 0.25 * eta_S
    S_hat = S_op - 1j * sig2 * np.eye(n_f2)
    p1 = 0.80
    A11_hat2 = (1.0 / p1) * A11
    A11_hat2_inv = np.linalg.inv(A11_hat2)
    T = np.linalg.solve(
        np.block([[A11_hat2, np.zeros((n_s2, n_f2))], [B21, S_hat]]),
        np.block([[A11, B12], [B21, A22]]),
    )
    c_coup = float(np.linalg.norm(A11_hat2_inv @ B12, 2))
    d_leak = float(np.linalg.norm(np.linalg.solve(S_hat, B21 @ (np.eye(n_s2) - p1 * np.eye(n_s2))), 2))
    delta_S = eta_S / (eta_S + sig2)
    dr = math.sqrt(p1 * delta_S - c_coup * d_leak)
    tau_min = ((math.sqrt(p1 * delta_S) - dr) / d_leak) ** 2
    tau_max = ((math.sqrt(p1 * delta_S) + dr) / d_leak) ** 2
    tau_opt = 2.0 * tau_min
    c_comb = c_coup / math.sqrt(tau_opt) + math.sqrt(tau_opt) * d_leak
    delta_eff = 0.5 * (p1 + delta_S - math.sqrt((p1 - delta_S) ** 2 + c_comb**2))

    rng = np.random.default_rng(7)
    rhs2 = rng.standard_normal(n_s2 + n_f2) + 1j * rng.standard_normal(n_s2 + n_f2)
    rhs2 /= np.linalg.norm(rhs2)
    d2_rows = []
    for regime, tau in [
        ("underweighted", 0.05),
        ("euclidean_unit", 1.0),
        ("in_window_2tau_min", round(tau_opt, 6)),
        ("overweighted", 10000.0),
    ]:
        r_diag = np.concatenate([np.ones(n_s2), np.full(n_f2, tau)])
        dist_W = fov_distance_metric(T, np.diag(r_diag).astype(np.complex128), n_angles=72)
        r_sqrt = np.sqrt(r_diag)
        B_t = (r_sqrt[:, None] * T) / r_sqrt[None, :]
        b_w = r_sqrt * rhs2
        bnorm = float(np.linalg.norm(b_w))
        r_vec = b_w.copy()
        gmres1_conv = False
        gmres1_steps = 300
        for step in range(1, 301):
            bv = B_t @ r_vec
            alpha = np.vdot(bv, r_vec) / max(float(np.vdot(bv, bv).real), 1e-30)
            r_vec = r_vec - alpha * bv
            if float(np.linalg.norm(r_vec)) / bnorm <= 1e-8:
                gmres1_conv = True
                gmres1_steps = step
                break
        final_rel = float(np.linalg.norm(r_vec)) / bnorm
        full_it, full_hist = gmres_in_r_metric(T, r_diag, rhs2, tol=1e-8, maxiter=80)
        d2_rows.append({
            "regime": regime,
            "tau": tau,
            "fov_dist_Rtau": round(dist_W, 6),
            "gmres1_steps": gmres1_steps,
            "gmres1_conv": gmres1_conv,
            "gmres1_rel_res": float(f"{final_rel:.3e}"),
            "full_gmres_iters": int(full_it),
            "full_gmres_conv": bool(full_hist[-1] <= 1e-8),
            "full_gmres_rel_res": float(f"{full_hist[-1]:.3e}"),
        })
        print(
            f"[FA-5 PartD-D2] {regime:18s} tau={tau:8.4f} | dist_W={dist_W:.4f} "
            f"GMRES(1)={gmres1_steps} conv={gmres1_conv} full_GMRES={full_it}"
        )

    return {
        "d1_low_fill_shift_reg": {
            "n_elem": 12,
            "n_dof": n_dof1,
            "neg_re_A11": neg_d1_a11,
            "neg_re_A22": neg_d1_a22,
            "omega": 11.5,
            "eta_bulk": 0.001,
            "eta_imp": 0.005,
            "drop_tol": 0.05,
            "fill_factor": 2.0,
            "rows": d1_rows,
        },
        "d2_strong_coupling_tau_window": {
            "n": 4,
            "n_dof": n_s2 + n_f2,
            "omega": d2_omega,
            "eta_bulk": d2_eta_bulk,
            "eta_imp": d2_eta_imp,
            "scale": scale,
            "neg_re_A11": neg_d2_a11,
            "neg_re_A22": neg_d2_a22,
            "p1": p1,
            "eta_S": round(eta_S, 6),
            "delta_S": round(delta_S, 6),
            "c_coup": round(c_coup, 6),
            "d_leak": round(d_leak, 6),
            "tau_min": round(tau_min, 6),
            "tau_max": round(tau_max, 4),
            "tau_opt": round(tau_opt, 6),
            "delta_eff_opt": round(delta_eff, 6),
            "rows": d2_rows,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FA-5 3D vibroacoustic solver benchmark.")
    parser.add_argument("--dry-run", action="store_true", help="Run benchmark without recording to sci-ledger.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dthb_records = run_dthb_3d_suite()
    sparse_records = run_sparse_3d_ladder()
    wave_records = run_wavenumber_low_damping_sweep()
    overshift_records = run_overshift_ablation()
    part_d = run_shift_and_coupling_ablation()
    total_wall_sec = time.perf_counter() - t0
    max_rss_mib = rss_mib()

    max_dthb_fa5_iters = max(r["iters_fa5_weighted_schur"] for r in dthb_records)
    max_dthb_spd_iters = max(r["iters_spd_block"] for r in dthb_records)
    max_dthb_err = max(r["err_fa5_vs_direct"] for r in dthb_records)
    largest_sparse = sparse_records[-1]
    max_wave = wave_records[-1]

    summary = {
        "total_wall_sec": round(total_wall_sec, 3),
        "peak_rss_mib": round(max_rss_mib, 2),
        "dthb_cases": len(dthb_records),
        "dthb_max_dofs": max(r["n_dof"] for r in dthb_records),
        "dthb_max_fa5_iters": max_dthb_fa5_iters,
        "dthb_max_spd_iters": max_dthb_spd_iters,
        "dthb_max_fa5_rel_err": max_dthb_err,
        "sparse_cases": len(sparse_records),
        "sparse_max_dofs": largest_sparse["n_dof"],
        "sparse_largest_mono_lu_sec": largest_sparse["mono_lu_sec"],
        "sparse_largest_fa5_ilu_sec": largest_sparse["fa5_ilu_sec"],
        "sparse_largest_fa5_ilu_iters": largest_sparse["fa5_ilu_iters"],
        "sparse_largest_fa5_exact_schur_iters": largest_sparse["fa5_exact_schur_iters"],
        "sparse_largest_mono_fill_ratio": largest_sparse["mono_fill_ratio"],
        "sparse_largest_fa5_ilu_fill_ratio": largest_sparse["fa5_ilu_fill_ratio"],
        "wave_sweep_cases": len(wave_records),
        "wave_max_omega": max_wave["omega"],
        "wave_max_omega_spd_iters": max_wave["spd_iters"],
        "wave_max_omega_spd_conv": max_wave["spd_conv"],
        "wave_max_omega_unshifted_ilu_iters": max_wave["unshifted_ilu_iters"],
        "wave_max_omega_unshifted_ilu_conv": max_wave["unshifted_ilu_conv"],
        "wave_max_omega_fa5_ilu_iters": max_wave["fa5_ilu_iters"],
        "wave_max_omega_fa5_ilu_conv": max_wave["fa5_ilu_conv"],
        "wave_max_omega_fa5_exact_iters": max_wave["fa5_exact_schur_iters"],
        "wave_max_omega_fa5_exact_conv": max_wave["fa5_exact_schur_conv"],
        "overshift_max_sigma": overshift_records[-1]["sigma"],
        "overshift_max_exact_iters": overshift_records[-1]["exact_iters"],
        "overshift_max_ilu_iters": overshift_records[-1]["ilu_iters"],
        "part_d_d1_unshifted_iters": part_d["d1_low_fill_shift_reg"]["rows"][0]["iters"],
        "part_d_d1_shifted_opt_iters": min(r["iters"] for r in part_d["d1_low_fill_shift_reg"]["rows"]),
        "part_d_d2_tau1_gmres1_steps": part_d["d2_strong_coupling_tau_window"]["rows"][1]["gmres1_steps"],
        "part_d_d2_tau_opt_gmres1_steps": part_d["d2_strong_coupling_tau_window"]["rows"][2]["gmres1_steps"],
    }

    payload = {
        "benchmark": "FA-5 Real 3D Coupled Vibroacoustics + Sparse 3D FEM Ladder + Wavenumber Stress Sweep",
        "summary": summary,
        "part_a_dthb_3d_vibroacoustics": dthb_records,
        "part_b_sparse_3d_fem_ladder": sparse_records,
        "part_c_wavenumber_low_damping_sweep": wave_records,
        "part_c_overshift_ablation": overshift_records,
        "part_d_ablation": part_d,
    }

    result_path = FA_LEAN_ROOT / "benchmarks" / "results" / "fa5_3d_vibroacoustic_results.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[FA-5 DRY-RUN] wall={total_wall_sec:.2f}s peak_rss={max_rss_mib:.1f} MiB")
        return

    rec = write_and_record_benchmark(
        result_path=result_path,
        payload=payload,
        study_id="fa5-3d-vibroacoustic-schur",
        case_id="dthb_3d_fsi_and_sparse_ladder",
        script_path=Path(__file__).resolve(),
        params={
            "dthb_grids": [[2, 2, 2], [3, 3, 3], [4, 4, 4]],
            "dthb_omegas": [300.0, 2200.0],
            "sparse_n_elem": [8, 12, 16, 20, 24, 28],
            "sparse_omega": 6.8,
            "wave_sweep_omegas": [2.4, 5.2, 6.8, 9.5, 12.0],
            "wave_sweep_eta_bulk": 0.02,
            "wave_sweep_sigma": 0.005,
            "sigma": 0.06,
            "tau_opt": 2.5,
        },
        metrics=summary,
        notes=(
            "Real 3D D-THB two-chamber + immersed Reissner-Mindlin plate vibroacoustic FSI, "
            "sparse 3D Q1 FEM Helmholtz + plate ladder up to 21,870 DOFs, and low-damping wavenumber stress sweep."
        ),
    )
    payload["sci_ledger"] = rec
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"\n[FA-5 SUMMARY] wall={total_wall_sec:.2f}s peak_rss={max_rss_mib:.1f} MiB "
        f"run_key={rec['short_key']} is_dirty={rec['is_dirty']}"
    )


if __name__ == "__main__":
    main()
