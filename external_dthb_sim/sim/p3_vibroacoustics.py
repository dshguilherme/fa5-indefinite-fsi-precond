"""3D H(div) x L^2 mixed acoustics, Reissner-Mindlin plate vibration, 3D vibroacoustics,
and 3D thin-baffle acoustic optimization (Paper 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import eigsh, spsolve

from .exact_graph import Domain2D, GraphPoset2D, GraphPoset3D, _gauss_1d, build_graph_poset_2d
from .p2_complex import DTHBAnisoSpace2D, assemble_mass_matrix_2d, build_dthb_aniso_2d
from .p3_complex_3d import (
    DiversifiedDTHBComplex3D,
    DTHBAnisoSpace3D,
    assemble_full_face_ghost_3d,
    assemble_mass_matrix_3d,
    build_baffled_box_poset_3d,
    build_dthb_complex_3d,
)


def _eval_3d_vec_comp(
    space: DTHBAnisoSpace3D,
    vid_L: int,
    pts: np.ndarray,
    max_deriv: int = 1,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    return space.eval_on_vertex(vid_L, pts, max_deriv=max_deriv, span_override=True)


def assemble_mixed_acoustics_3d(
    cpx: DiversifiedDTHBComplex3D,
    rho0: float = 1.225,
    c0: float = 343.0,
    gamma_n: float = 20.0,
    gamma_g_u: float = 1e-2,
    gamma_g_p: float = 1e-2,
    inlet_x0: bool = False,
    outlet_x1: bool = False,
    inlet_z_range: Optional[Tuple[float, float]] = None,
    outlet_z_range: Optional[Tuple[float, float]] = None,
    baffle_planes: Sequence[Tuple[int, float, float, float, float, float]] = (),
) -> Dict[str, sparse.csr_matrix | np.ndarray]:
    """Assemble 3D H(div) x L^2 mixed acoustic matrices on DiversifiedDTHBComplex3D.

    Velocity u = (u_x, u_y, u_z) in V2 = (V2x, V2y, V2z), pressure p in V3.
    Returns M_u, M_p, B (div coupling), K_nitsche (rigid walls + baffles), Z_out (anechoic),
    J_u, J_p (E_L-restricted ghost penalties), and f_inlet (for u_n = -1 on x=x0).
    """
    poset = cpx.V3.poset
    gl = poset.levels[-1]
    x0, x1, y0, y1, z0, z1 = gl.bbox
    h_min = min(gl.hx, gl.hy, gl.hz)

    M_ux = assemble_mass_matrix_3d(cpx.V2x)
    M_uy = assemble_mass_matrix_3d(cpx.V2y)
    M_uz = assemble_mass_matrix_3d(cpx.V2z)
    M_u = sparse.block_diag([M_ux, M_uy, M_uz], format="csr")
    M_p = assemble_mass_matrix_3d(cpx.V3)

    # Assemble divergence coupling B: (p, div u)_Omega
    n2x, n2y, n2z = cpx.V2x.n_dof, cpx.V2y.n_dof, cpx.V2z.n_dof
    b_rows, b_cols, b_vals = [], [], []
    for v in gl.vertices:
        pts, wts = v.quad_pts, v.quad_wts
        ap, [Np] = cpx.V3.eval_on_vertex(v.vid, pts, max_deriv=0)
        if len(ap) == 0:
            continue
        ax, [_, dux, _, _] = cpx.V2x.eval_on_vertex(v.vid, pts, max_deriv=1)
        ay, [_, _, duy, _] = cpx.V2y.eval_on_vertex(v.vid, pts, max_deriv=1)
        az, [_, _, _, duz] = cpx.V2z.eval_on_vertex(v.vid, pts, max_deriv=1)
        for act_c, dN, off in [(ax, dux, 0), (ay, duy, n2x), (az, duz, n2x + n2y)]:
            if len(act_c) == 0:
                continue
            Ke = (Np * wts[:, None]).T @ dN
            ii, jj = np.meshgrid(ap, act_c + off, indexing="ij")
            b_rows.append(ii.ravel())
            b_cols.append(jj.ravel())
            b_vals.append(Ke.ravel())
    B = sparse.csr_matrix(
        (np.concatenate(b_vals), (np.concatenate(b_rows), np.concatenate(b_cols))),
        shape=(cpx.n3, cpx.n2),
    ) if b_rows else sparse.csr_matrix((cpx.n3, cpx.n2))

    # Ghost penalties restricted to E_L
    J_ux = assemble_full_face_ghost_3d(cpx.V2x, gamma_g=gamma_g_u)
    J_uy = assemble_full_face_ghost_3d(cpx.V2y, gamma_g=gamma_g_u)
    J_uz = assemble_full_face_ghost_3d(cpx.V2z, gamma_g=gamma_g_u)
    J_u = sparse.block_diag([J_ux, J_uy, J_uz], format="csr")
    J_p = assemble_full_face_ghost_3d(cpx.V3, gamma_g=gamma_g_p)

    # Boundary & baffle Nitsche assembly
    g1p, g1w = _gauss_1d(max(2, cpx.p + 1))
    nu_rows, nu_cols, nu_vals = [], [], []
    np_rows, np_cols, np_vals = [], [], []
    zo_rows, zo_cols, zo_vals = [], [], []
    f_in_u = np.zeros(cpx.n2, dtype=float)
    f_in_p = np.zeros(cpx.n3, dtype=float)

    def _add_face_nitsche(
        vid: int,
        axis: int,
        normal_sign: float,
        f_pts: np.ndarray,
        f_wts: np.ndarray,
        is_inlet: bool = False,
        is_outlet: bool = False,
    ) -> None:
        comp_space = [cpx.V2x, cpx.V2y, cpx.V2z][axis]
        comp_off = [0, n2x, n2x + n2y][axis]
        au, [Nu] = _eval_3d_vec_comp(comp_space, vid, f_pts, max_deriv=0)
        ap, [Np] = _eval_3d_vec_comp(cpx.V3, vid, f_pts, max_deriv=0)
        if len(au) == 0:
            return
        Nu_n = normal_sign * Nu
        if is_outlet:
            # Anechoic impedance: p = rho0 * c0 * (u . n)
            Ke_z = (rho0 * c0) * ((Nu_n * f_wts[:, None]).T @ Nu_n)
            ii, jj = np.meshgrid(au + comp_off, au + comp_off, indexing="ij")
            zo_rows.append(ii.ravel())
            zo_cols.append(jj.ravel())
            zo_vals.append(Ke_z.ravel())
            return

        # Rigid wall or prescribed inlet (u . n = -1 on inlet)
        pen = gamma_n * rho0 * c0 / h_min
        Ke_uu = pen * ((Nu_n * f_wts[:, None]).T @ Nu_n)
        ii, jj = np.meshgrid(au + comp_off, au + comp_off, indexing="ij")
        nu_rows.append(ii.ravel())
        nu_cols.append(jj.ravel())
        nu_vals.append(Ke_uu.ravel())
        if len(ap) > 0:
            Ke_pu = (Np * f_wts[:, None]).T @ Nu_n
            ii2, jj2 = np.meshgrid(ap, au + comp_off, indexing="ij")
            np_rows.append(ii2.ravel())
            np_cols.append(jj2.ravel())
            np_vals.append(Ke_pu.ravel())
        if is_inlet:
            # u . n = -1.0 -> penalty RHS = -pen * (v.n) and pressure RHS = -(-1) = +1 * q
            u_n_val = -1.0
            f_in_u[au + comp_off] += pen * (Nu_n.T @ (f_wts * u_n_val))
            if len(ap) > 0:
                f_in_p[ap] -= Np.T @ (f_wts * u_n_val)

    def _face_quad(axis: int, coord: float, sb: Tuple[float, float, float, float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
        dims = [0, 1, 2]
        dims.remove(axis)
        a1, b1 = sb[2 * dims[0]], sb[2 * dims[0] + 1]
        a2, b2 = sb[2 * dims[1]], sb[2 * dims[1] + 1]
        p1 = a1 + g1p * (b1 - a1)
        p2 = a2 + g1p * (b2 - a2)
        G1, G2 = np.meshgrid(p1, p2, indexing="ij")
        W1, W2 = np.meshgrid(g1w * (b1 - a1), g1w * (b2 - a2), indexing="ij")
        pts = np.zeros((G1.size, 3), dtype=float)
        pts[:, axis] = coord
        pts[:, dims[0]] = G1.ravel()
        pts[:, dims[1]] = G2.ravel()
        return pts, (W1 * W2).ravel()

    tol = 1e-11
    for v in gl.vertices:
        sb = v.sub_box
        z_mid = 0.5 * (sb[4] + sb[5])
        in_x0_ok = inlet_x0 and (inlet_z_range is None or (inlet_z_range[0] - tol <= z_mid <= inlet_z_range[1] + tol))
        out_x1_ok = outlet_x1 and (outlet_z_range is None or (outlet_z_range[0] - tol <= z_mid <= outlet_z_range[1] + tol))
        # Outer box faces
        if abs(sb[0] - x0) < tol:
            pts, wts = _face_quad(0, x0, sb)
            _add_face_nitsche(v.vid, 0, -1.0, pts, wts, is_inlet=in_x0_ok)
        if abs(sb[1] - x1) < tol:
            pts, wts = _face_quad(0, x1, sb)
            _add_face_nitsche(v.vid, 0, 1.0, pts, wts, is_outlet=out_x1_ok)
        if abs(sb[2] - y0) < tol:
            pts, wts = _face_quad(1, y0, sb)
            _add_face_nitsche(v.vid, 1, -1.0, pts, wts)
        if abs(sb[3] - y1) < tol:
            pts, wts = _face_quad(1, y1, sb)
            _add_face_nitsche(v.vid, 1, 1.0, pts, wts)
        if abs(sb[4] - z0) < tol:
            pts, wts = _face_quad(2, z0, sb)
            _add_face_nitsche(v.vid, 2, -1.0, pts, wts)
        if abs(sb[5] - z1) < tol:
            pts, wts = _face_quad(2, z1, sb)
            _add_face_nitsche(v.vid, 2, 1.0, pts, wts)

        # Internal baffle faces
        for ba, bc, a1, b1, a2, b2 in baffle_planes:
            dims = [0, 1, 2]
            dims.remove(ba)
            r1 = (max(sb[2 * dims[0]], a1), min(sb[2 * dims[0] + 1], b1))
            r2 = (max(sb[2 * dims[1]], a2), min(sb[2 * dims[1] + 1], b2))
            if r1[1] - r1[0] <= 1e-12 or r2[1] - r2[0] <= 1e-12:
                continue
            sub_sb = list(sb)
            sub_sb[2 * dims[0]], sub_sb[2 * dims[0] + 1] = r1
            sub_sb[2 * dims[1]], sub_sb[2 * dims[1] + 1] = r2
            if abs(sb[2 * ba + 1] - bc) < tol:
                pts, wts = _face_quad(ba, bc, tuple(sub_sb))
                _add_face_nitsche(v.vid, ba, 1.0, pts, wts)
            if abs(sb[2 * ba] - bc) < tol:
                pts, wts = _face_quad(ba, bc, tuple(sub_sb))
                _add_face_nitsche(v.vid, ba, -1.0, pts, wts)

    K_uu_nit = sparse.csr_matrix(
        (np.concatenate(nu_vals), (np.concatenate(nu_rows), np.concatenate(nu_cols))),
        shape=(cpx.n2, cpx.n2),
    ) if nu_rows else sparse.csr_matrix((cpx.n2, cpx.n2))
    B_nit = sparse.csr_matrix(
        (np.concatenate(np_vals), (np.concatenate(np_rows), np.concatenate(np_cols))),
        shape=(cpx.n3, cpx.n2),
    ) if np_rows else sparse.csr_matrix((cpx.n3, cpx.n2))
    Z_out = sparse.csr_matrix(
        (np.concatenate(zo_vals), (np.concatenate(zo_rows), np.concatenate(zo_cols))),
        shape=(cpx.n2, cpx.n2),
    ) if zo_rows else sparse.csr_matrix((cpx.n2, cpx.n2))

    return {
        "M_u": M_u,
        "M_p": M_p,
        "B": B,
        "B_nit": B_nit,
        "K_uu_nit": K_uu_nit,
        "Z_out": Z_out,
        "J_u": J_u,
        "J_p": J_p,
        "h_min": h_min,
        "f_in_u": f_in_u,
        "f_in_p": f_in_p,
    }


def solve_harmonic_acoustics_3d(
    mats: Dict[str, sparse.csr_matrix | np.ndarray],
    omega: float,
    rho0: float = 1.225,
    c0: float = 343.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve time-harmonic 3D H(div) x L^2 mixed acoustics at angular frequency omega."""
    M_u = mats["M_u"]
    M_p = mats["M_p"]
    h_min = float(mats["h_min"])
    B_eff = mats["B"] - mats["B_nit"]
    K_uu = 1j * omega * rho0 * M_u + mats["K_uu_nit"] + mats["Z_out"] + (rho0 * c0 * h_min) * mats["J_u"]
    K_pp = (1j * omega / (rho0 * c0 ** 2)) * M_p + (h_min / (rho0 * c0)) * mats["J_p"]

    A = sparse.bmat([
        [K_uu, -B_eff.T],
        [B_eff, K_pp],
    ], format="csc")
    rhs = np.concatenate([mats["f_in_u"], mats["f_in_p"]]).astype(complex)
    sol = spsolve(A, rhs)
    n2 = M_u.shape[0]
    return sol[:n2], sol[n2:]


def solve_acoustic_cavity_modes_3d(
    mats: Dict[str, sparse.csr_matrix | np.ndarray],
    n_modes: int = 8,
    rho0: float = 1.225,
    c0: float = 343.0,
) -> np.ndarray:
    """Compute first non-zero 3D acoustic cavity natural frequencies (rad/s) via pressure Schur complement."""
    M_u = mats["M_u"].toarray()
    M_p = mats["M_p"].toarray()
    B_eff = (mats["B"] - mats["B_nit"]).toarray()
    # Enforce u.n = 0 on rigid walls via strong penalty on M_u_wall
    M_u_wall = M_u + 1e6 * mats["K_uu_nit"].toarray()
    M_u_wall = 0.5 * (M_u_wall + M_u_wall.T) + 1e-14 * np.eye(M_u.shape[0])
    S_p = (c0 ** 2) * (B_eff @ np.linalg.solve(M_u_wall, B_eff.T))
    S_p = 0.5 * (S_p + S_p.T)
    M_p_sym = 0.5 * (M_p + M_p.T) + 1e-14 * np.eye(M_p.shape[0])
    evals = linalg.eigvalsh(S_p, M_p_sym)
    pos = evals[evals > 1.0]
    return np.sqrt(pos[:n_modes])


def compute_mixed_infsup_3d(mats: Dict[str, sparse.csr_matrix | np.ndarray]) -> float:
    """Compute ghost-stabilized discrete inf-sup constant beta_h for (B - B_nit) on H(div) x L^2."""
    M_u = mats["M_u"].toarray()
    M_p = mats["M_p"].toarray()
    J_u = mats["J_u"].toarray()
    J_p = mats["J_p"].toarray()
    h_min = float(mats["h_min"])
    B_eff = (mats["B"] - mats["B_nit"]).toarray()
    M_p_stab = 0.5 * (M_p + M_p.T) + h_min * 0.5 * (J_p + J_p.T)
    M_p_inv = np.linalg.inv(M_p_stab)
    H_u = M_u + B_eff.T @ M_p_inv @ B_eff + h_min * J_u
    H_u = 0.5 * (H_u + H_u.T)
    S = B_eff @ np.linalg.solve(H_u, B_eff.T) + h_min * J_p
    S = 0.5 * (S + S.T)
    evals = linalg.eigvalsh(S, M_p_stab)
    pos = evals[evals > 1e-10]
    return float(np.sqrt(pos[0])) if len(pos) > 0 else 0.0


def solve_reissner_mindlin_vibration_2d(
    poset: GraphPoset2D,
    p: int,
    U_sets: Sequence[Sequence[int]],
    thickness: float,
    E_mod: float = 2.1e11,
    nu: float = 0.3,
    rho_s: float = 7800.0,
    equal_order: bool = False,
    diversified: bool = True,
    bc_type: str = "ssss",
    n_modes: int = 6,
) -> Dict[str, np.ndarray | float | int]:
    """Locking-free Reissner-Mindlin plate vibration using V^0 -> V^1 exact sequence (or equal-order)."""
    W = build_dthb_aniso_2d(poset, p, p, U_sets, diversified=diversified)
    if equal_order:
        Tx = build_dthb_aniso_2d(poset, p, p, U_sets, diversified=diversified)
        Ty = build_dthb_aniso_2d(poset, p, p, U_sets, diversified=diversified)
    else:
        Tx = build_dthb_aniso_2d(poset, p - 1, p, U_sets, diversified=diversified)
        Ty = build_dthb_aniso_2d(poset, p, p - 1, U_sets, diversified=diversified)

    nw, ntx, nty = W.n_dof, Tx.n_dof, Ty.n_dof
    n_tot = nw + ntx + nty
    D_b = E_mod * (thickness ** 3) / (12.0 * (1.0 - nu ** 2))
    G_s = E_mod / (2.0 * (1.0 + nu))
    kappa_s = 5.0 / 6.0
    D_s = kappa_s * G_s * thickness

    K = np.zeros((n_tot, n_tot), dtype=float)
    M = np.zeros((n_tot, n_tot), dtype=float)

    gl = poset.levels[-1]
    x0, x1, y0, y1 = gl.bbox
    h_min = min(gl.hx, gl.hy)

    for v in gl.vertices:
        pts, wts = v.quad_pts, v.quad_wts
        aw, [Nw, Wx, Wy] = W.eval_on_vertex(v.vid, pts, max_deriv=1)
        ax, [Nx, Xx, Xy] = Tx.eval_on_vertex(v.vid, pts, max_deriv=1)
        ay, [Ny, Yx, Yy] = Ty.eval_on_vertex(v.vid, pts, max_deriv=1)

        # Bending stiffness on (Tx, Ty)
        # kappa_xx = d_x theta_x, kappa_yy = d_y theta_y, kappa_xy = d_x theta_y + d_y theta_x
        if len(ax) > 0 and len(ay) > 0:
            ix_off = nw + ax
            iy_off = nw + ntx + ay
            K[np.ix_(ix_off, ix_off)] += D_b * ((Xx * wts[:, None]).T @ Xx + 0.5 * (1.0 - nu) * (Xy * wts[:, None]).T @ Xy)
            K[np.ix_(iy_off, iy_off)] += D_b * ((Yy * wts[:, None]).T @ Yy + 0.5 * (1.0 - nu) * (Yx * wts[:, None]).T @ Yx)
            K_xy = D_b * (nu * (Xx * wts[:, None]).T @ Yy + 0.5 * (1.0 - nu) * (Xy * wts[:, None]).T @ Yx)
            K[np.ix_(ix_off, iy_off)] += K_xy
            K[np.ix_(iy_off, ix_off)] += K_xy.T

            # Mass: rho * t^3 / 12 * theta . theta
            I_rot = rho_s * (thickness ** 3) / 12.0
            M[np.ix_(ix_off, ix_off)] += I_rot * ((Nx * wts[:, None]).T @ Nx)
            M[np.ix_(iy_off, iy_off)] += I_rot * ((Ny * wts[:, None]).T @ Ny)

        # Transverse mass on w
        if len(aw) > 0:
            M[np.ix_(aw, aw)] += rho_s * thickness * ((Nw * wts[:, None]).T @ Nw)

        # Shear energy: D_s * || grad w - theta ||^2
        # (Wx - Nx, Wy - Ny)
        if len(aw) > 0:
            K[np.ix_(aw, aw)] += D_s * ((Wx * wts[:, None]).T @ Wx + (Wy * wts[:, None]).T @ Wy)
            if len(ax) > 0:
                ix_off = nw + ax
                K[np.ix_(ix_off, ix_off)] += D_s * ((Nx * wts[:, None]).T @ Nx)
                K_wx = -D_s * ((Wx * wts[:, None]).T @ Nx)
                K[np.ix_(aw, ix_off)] += K_wx
                K[np.ix_(ix_off, aw)] += K_wx.T
            if len(ay) > 0:
                iy_off = nw + ntx + ay
                K[np.ix_(iy_off, iy_off)] += D_s * ((Ny * wts[:, None]).T @ Ny)
                K_wy = -D_s * ((Wy * wts[:, None]).T @ Ny)
                K[np.ix_(aw, iy_off)] += K_wy
                K[np.ix_(iy_off, aw)] += K_wy.T

    # Simply supported (w=0 on all edges, theta_t=0) or clamped (w=0, theta=0)
    g1p, g1w = _gauss_1d(p + 2)
    pen_w = 1e4 * D_b / (h_min ** 3)
    pen_t = 1e4 * D_b / h_min
    tol = 1e-11
    for v in gl.vertices:
        poly_pts = np.asarray(v.polys[0], dtype=float)
        sb = (float(np.min(poly_pts[:, 0])), float(np.max(poly_pts[:, 0])), float(np.min(poly_pts[:, 1])), float(np.max(poly_pts[:, 1])))
        edges = []
        if abs(sb[0] - x0) < tol:
            pts = np.column_stack([np.full(len(g1p), x0), sb[2] + g1p * (sb[3] - sb[2])])
            edges.append((0, pts, g1w * (sb[3] - sb[2])))
        if abs(sb[1] - x1) < tol:
            pts = np.column_stack([np.full(len(g1p), x1), sb[2] + g1p * (sb[3] - sb[2])])
            edges.append((0, pts, g1w * (sb[3] - sb[2])))
        if abs(sb[2] - y0) < tol:
            pts = np.column_stack([sb[0] + g1p * (sb[1] - sb[0]), np.full(len(g1p), y0)])
            edges.append((1, pts, g1w * (sb[1] - sb[0])))
        if abs(sb[3] - y1) < tol:
            pts = np.column_stack([sb[0] + g1p * (sb[1] - sb[0]), np.full(len(g1p), y1)])
            edges.append((1, pts, g1w * (sb[1] - sb[0])))
        for axis, pts, wts in edges:
            aw, [Nw] = W.eval_on_vertex(v.vid, pts, max_deriv=0, span_override=True)
            if len(aw) > 0:
                K[np.ix_(aw, aw)] += pen_w * ((Nw * wts[:, None]).T @ Nw)
            if bc_type == "cccc" or axis == 1:
                ax, [Nx] = Tx.eval_on_vertex(v.vid, pts, max_deriv=0, span_override=True)
                if len(ax) > 0:
                    ix_off = nw + ax
                    K[np.ix_(ix_off, ix_off)] += pen_t * ((Nx * wts[:, None]).T @ Nx)
            if bc_type == "cccc" or axis == 0:
                ay, [Ny] = Ty.eval_on_vertex(v.vid, pts, max_deriv=0, span_override=True)
                if len(ay) > 0:
                    iy_off = nw + ntx + ay
                    K[np.ix_(iy_off, iy_off)] += pen_t * ((Ny * wts[:, None]).T @ Ny)

    K = 0.5 * (K + K.T)
    M = 0.5 * (M + M.T) + 1e-18 * np.eye(n_tot)
    evals, evecs = linalg.eigh(K, M)
    pos = evals[evals > 1e-3]
    omegas = np.sqrt(pos[:n_modes])
    return {
        "omegas": omegas,
        "n_dof": n_tot,
        "K": K,
        "M": M,
        "W": W,
        "Tx": Tx,
        "Ty": Ty,
        "evecs": evecs,
    }


def solve_vibroacoustic_3d(
    bbox: Tuple[float, float, float, float, float, float],
    z_plate: float,
    nx0: int,
    ny0: int,
    nz0: int,
    p: int,
    omega: float,
    plate_thickness: float = 0.01,
    E_mod: float = 7.0e10,
    nu: float = 0.33,
    rho_s: float = 2700.0,
    rho0: float = 1.225,
    c0: float = 343.0,
    rigid_plate: bool = False,
    return_fields: bool = False,
) -> Dict[str, object]:
    """3D vibroacoustic coupling: two 3D H(div) x L^2 chambers separated by an immersed plate at z=z_plate."""
    x0, x1, y0, y1, z0, z1 = bbox
    baffles = [(2, z_plate, x0, x1, y0, y1)]
    poset3 = build_baffled_box_poset_3d(bbox, baffles, nx0, ny0, nz0, max_level=0, quad_1d_n=p + 1)
    u0_3 = list(range(len(poset3.levels[0].vertices)))
    cpx3 = build_dthb_complex_3d(poset3, p=p, U0_sets=[u0_3], diversified=True)

    # Acoustic matrices with rigid baffle at z=z_plate (we replace baffle u_z=0 with u_z = i*omega*w if flexible)
    mats = assemble_mixed_acoustics_3d(
        cpx3, rho0=rho0, c0=c0, gamma_n=25.0,
        inlet_x0=False, outlet_x1=False,
        baffle_planes=baffles if rigid_plate else (),
    )

    # Drive lower chamber (z < z_plate) at (x0, y, z < z_plate) with volumetric source q_src on lower chamber
    gl3 = poset3.levels[-1]
    q_rhs = np.zeros(cpx3.n3, dtype=complex)
    for v in gl3.vertices:
        if v.sub_box[5] <= z_plate + 1e-12:
            ap, [Np] = cpx3.V3.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            if len(ap) > 0:
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                cz = 0.5 * (z0 + z_plate)
                src = np.exp(-20.0 * ((v.quad_pts[:, 0] - cx) ** 2 + (v.quad_pts[:, 1] - cy) ** 2 + (v.quad_pts[:, 2] - cz) ** 2))
                q_rhs[ap] += Np.T @ (v.quad_wts * src)

    M_u = mats["M_u"].toarray()
    M_p = mats["M_p"].toarray()
    h_min = float(mats["h_min"])
    B_eff = (mats["B"] - mats["B_nit"]).toarray()
    K_uu = 1j * omega * rho0 * M_u + mats["K_uu_nit"].toarray() + (rho0 * c0 * h_min) * mats["J_u"].toarray()
    K_pp = (1j * omega / (rho0 * c0 ** 2)) * M_p + (h_min / (rho0 * c0)) * mats["J_p"].toarray()

    if rigid_plate:
        A_ac = np.block([[K_uu, -B_eff.T], [B_eff, K_pp]])
        rhs = np.concatenate([np.zeros(cpx3.n2, dtype=complex), q_rhs])
        sol = np.linalg.solve(A_ac, rhs)
        u_sol, p_sol = sol[:cpx3.n2], sol[cpx3.n2:]
        w_max = 0.0
    else:
        dom2 = Domain2D.from_boxes((x0, x1, y0, y1), [(x0, x1, y0, y1)])
        poset2 = build_graph_poset_2d(dom2, max(4, nx0 * 2), max(4, ny0 * 2), max_level=0, quad_order=p + 2)
        u0_2 = list(range(len(poset2.levels[0].vertices)))
        rm = solve_reissner_mindlin_vibration_2d(
            poset2, p=p, U_sets=[u0_2], thickness=plate_thickness,
            E_mod=E_mod, nu=nu, rho_s=rho_s, equal_order=False, bc_type="cccc",
        )
        K_s = rm["K"]
        M_s = rm["M"]
        W2: DTHBAnisoSpace2D = rm["W"]
        n_s = rm["n_dof"]

        # Coupling matrix C_{u, w}: enforce u_z^- = i*omega*w and u_z^+ = i*omega*w via Nitsche on Gamma_s
        n2x, n2y, n2z = cpx3.V2x.n_dof, cpx3.V2y.n_dof, cpx3.V2z.n_dof
        off_z = n2x + n2y
        h_z = gl3.hz
        pen_c = 25.0 * rho0 * c0 / h_z
        C_uw = np.zeros((cpx3.n2, n_s), dtype=complex)
        C_pw = np.zeros((cpx3.n3, n_s), dtype=complex)
        C_pu_extra = np.zeros((cpx3.n3, cpx3.n2), dtype=complex)
        K_uu_c = np.zeros((cpx3.n2, cpx3.n2), dtype=complex)
        F_sp = np.zeros((n_s, cpx3.n3), dtype=complex)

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

            # Find matching 3D vertices on lower (z <= z_plate) and upper (z >= z_plate) sides
            for v3 in gl3.vertices:
                sb3 = v3.sub_box
                if sb3[0] >= sb2[1] - 1e-12 or sb3[1] <= sb2[0] + 1e-12 or sb3[2] >= sb2[3] - 1e-12 or sb3[3] <= sb2[2] + 1e-12:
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
                    # u_z = i*omega*w -> penalty -pen_c * i*omega * (v_z, w)
                    C_uw[np.ix_(idx_z, aw)] += -pen_c * (1j * omega) * ((Nz * wts2[:, None]).T @ Nw)
                if len(ap) > 0 and len(az) > 0:
                    idx_z = off_z + az
                    # -n_sign * (p, v_z) + n_sign * (u_z, q) - n_sign * (i*omega*w, q)
                    C_pu_extra[np.ix_(ap, idx_z)] += n_sign * ((Np * wts2[:, None]).T @ Nz)
                    C_pw[np.ix_(ap, aw)] += n_sign * (1j * omega) * ((Np * wts2[:, None]).T @ Nw)
                if len(ap) > 0:
                    # Plate forcing: -(p_lower - p_upper) * w_test -> -n_sign * (p, w_test)
                    F_sp[np.ix_(aw, ap)] += -n_sign * ((Nw * wts2[:, None]).T @ Np)

        B_tot = B_eff - C_pu_extra
        S_dyn = (K_s - (omega ** 2) * M_s).astype(complex)
        A_va = np.block([
            [K_uu + K_uu_c, -B_tot.T, C_uw],
            [B_tot, K_pp, C_pw],
            [np.zeros((n_s, cpx3.n2), dtype=complex), F_sp, S_dyn],
        ])
        rhs = np.concatenate([np.zeros(cpx3.n2, dtype=complex), q_rhs, np.zeros(n_s, dtype=complex)])
        sol = np.linalg.solve(A_va, rhs)
        u_sol = sol[:cpx3.n2]
        p_sol = sol[cpx3.n2:cpx3.n2 + cpx3.n3]
        w_sol = sol[cpx3.n2 + cpx3.n3:cpx3.n2 + cpx3.n3 + len(W2.active_levels)]
        w_max = float(np.max(np.abs(w_sol))) if len(w_sol) else 0.0

    # Measure L2 pressure norm in lower (A) and upper (B) chambers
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
    out: Dict[str, object] = {
        "pA_l2": pA,
        "pB_l2": pB,
        "transmission_ratio": pB / max(pA, 1e-30),
        "w_max": w_max,
    }
    if return_fields:
        out["cpx3"] = cpx3
        out["p_sol"] = p_sol
        if not rigid_plate:
            out["W2"] = W2
            out["w_sol"] = w_sol
            out["poset2"] = poset2
    return out


def optimize_baffle_3d(
    bbox: Tuple[float, float, float, float, float, float],
    x_baffle: float,
    nx0: int,
    ny0: int,
    nz0: int,
    p: int,
    omega: float,
    h_bounds: Tuple[float, float] = (0.15, 0.85),
    rho0: float = 1.225,
    c0: float = 343.0,
) -> Dict[str, object]:
    """Optimize 3D internal thin-baffle height h_baf in [0, z1] to minimize downstream acoustic energy."""
    x0, x1, y0, y1, z0, z1 = bbox
    history: List[Tuple[float, float, float]] = []

    def _eval_height(h_frac: float) -> float:
        h_baf = z0 + h_frac * (z1 - z0)
        baffles = [(0, x_baffle, y0, y1, z0, h_baf)]
        poset = build_baffled_box_poset_3d(bbox, baffles, nx0, ny0, nz0, max_level=0, quad_1d_n=p + 1)
        u0 = list(range(len(poset.levels[0].vertices)))
        cpx = build_dthb_complex_3d(poset, p=p, U0_sets=[u0], diversified=True)
        mats = assemble_mixed_acoustics_3d(
            cpx, rho0=rho0, c0=c0, gamma_n=25.0,
            inlet_x0=True, outlet_x1=True, baffle_planes=baffles,
        )
        _, p_sol = solve_harmonic_acoustics_3d(mats, omega=omega, rho0=rho0, c0=c0)

        # Downstream energy in x >= x_baffle and upstream in x < x_baffle (exact point partition)
        e_in, e_out = 0.0, 0.0
        for v in poset.levels[-1].vertices:
            ap, [Np] = cpx.V3.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            if len(ap) == 0:
                continue
            pv = Np @ p_sol[ap]
            w_e = v.quad_wts * (np.abs(pv) ** 2)
            m_out = v.quad_pts[:, 0] >= x_baffle
            e_out += float(np.sum(w_e[m_out]))
            e_in += float(np.sum(w_e[~m_out]))
        tl = 10.0 * np.log10(max(e_in, 1e-30) / max(e_out, 1e-30))
        history.append((float(h_frac), float(e_out), float(tl)))
        return e_out

    e_init = _eval_height(h_bounds[0])
    res = minimize_scalar(_eval_height, bounds=h_bounds, method="bounded", options={"xatol": 1e-3, "maxiter": 20})
    return {
        "h_opt_frac": float(res.x),
        "e_out_init": float(e_init),
        "e_out_opt": float(res.fun),
        "history": history,
    }
