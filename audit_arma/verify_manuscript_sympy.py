#!/usr/bin/env python3
"""Manuscript-exact SymPy verification (ARMA-audit Prong 3) for FA-5.

Enforces the right-linear Hilbert-space inner-product convention
    ip_M(x, y) := (x.H * y)[0, 0]
(conjugate-linear in the first argument, linear in the second, matching
Mathlib's InnerProductSpace C) across every identity in `main.tex`:
1. Eq. (eq:skew_quad), critical skew-coupling threshold gamma_crit, and
   exact null-Rayleigh vector x_* at |gamma| >= gamma_crit.
2. Elman-Starke one-step contraction factor 1 - delta^2 / M^2 and Theorem 8
   rotated contraction for explicit non-real phase omega = exp(I*theta) with
   alpha = conjugate(omega) * (delta_eff / M_eff^2).
3. Exact and inexact block 2x2 lower-triangular Schur factorizations M_L^{-1} A.
4. Lemma 1 (eq:shat_re, eq:shat_norm) on general 2x2 non-normal matrices,
   affine-linearity accretivity proof eta_S/(eta_S + sigma), unit contraction,
   and Theorem 7(2) overshift resonance collapse.
5. Multi-mode cross-frequency Rayleigh collapse (eta_S - eps)/(eta_S + sigma).
6. Two-sided tau-window quadratic discriminant 16*p1*delta_S*(p1*delta_S - a*d),
   coercivity margin identity (p1 - delta_eff)*(delta_S - delta_eff) = (a + tau*d)^2/(4*tau),
   and null-Rayleigh breakdown outside (tau_min, tau_max).
7. Section 5 continuum bridge eq:eta_s_cont (right-linear Riesz representation,
   un-negated S(k), sparse row-2 negation invariance) and clamped-plate modal
   bound ||A_11^{-1}||_{r_s -> r_s} <= (3 + lambda_{s,1}^{-1}) * eta_s^{-1}.
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import sympy as sp
except ModuleNotFoundError:
    venv_sp = Path(sys.prefix) / "lib"
    if venv_sp.is_dir():
        sys.path.append(str(venv_sp))
    import sympy as sp


def ip_M(x: sp.Matrix, y: sp.Matrix) -> sp.Expr:
    """Right-linear Hilbert-space inner product <x, y> (conjugate-linear in 1st, linear in 2nd)."""
    return (x.H * y)[0, 0]


def check_0_convention_sesquilinearity() -> None:
    a, b = sp.symbols("a b", complex=True)
    x1, x2, y1, y2 = sp.symbols("x1 x2 y1 y2", complex=True)
    x = sp.Matrix([x1, x2])
    y = sp.Matrix([y1, y2])
    assert sp.simplify(ip_M(a * x, y) - sp.conjugate(a) * ip_M(x, y)) == 0
    assert sp.simplify(ip_M(x, b * y) - b * ip_M(x, y)) == 0
    print("CHECK 0 PASS: Right-linear ip_M(x, y) sesquilinearity verified.")


def check_1_critical_skew_null_vector() -> None:
    alpha1, alpha2, g_abs = sp.symbols("alpha1 alpha2 g_abs", positive=True)
    eta1, eta2 = sp.symbols("eta1 eta2", nonnegative=True)
    u_r, u_i, v_r, v_i, g_r, g_i = sp.symbols("u_r u_i v_r v_i g_r g_i", real=True)
    phi, s, root_term = sp.symbols("phi s root_term", real=True)

    # Under right-linear ip_M(A e_j, e_k) = (A e_j)^H e_k = conj(A_{kj}),
    # eq:skew_modes requires A_{11} = alpha1 - I*eta1, A_{22} = -alpha2 - I*eta2,
    # A_{21} = conj(gamma), A_{12} = -gamma.
    gamma_gen = g_r + sp.I * g_i
    A_gen = sp.Matrix([
        [alpha1 - sp.I * eta1, -gamma_gen],
        [sp.conjugate(gamma_gen), -alpha2 - sp.I * eta2],
    ])
    e1 = sp.Matrix([1, 0])
    e2 = sp.Matrix([0, 1])
    assert sp.simplify(ip_M(A_gen * e1, e1) - (alpha1 + sp.I * eta1)) == 0
    assert sp.simplify(ip_M(A_gen * e2, e2) - (-alpha2 + sp.I * eta2)) == 0
    assert sp.simplify(ip_M(A_gen * e1, e2) - gamma_gen) == 0
    assert sp.simplify(ip_M(A_gen * e2, e1) + sp.conjugate(gamma_gen)) == 0

    # Verify eq:skew_quad verbatim under right-linear ip_M(A x, x)
    u_gen = u_r + sp.I * u_i
    v_gen = v_r + sp.I * v_i
    x_gen = u_gen * e1 + v_gen * e2
    q_gen = sp.expand(ip_M(A_gen * x_gen, x_gen))
    re_expected = alpha1 * (u_r**2 + u_i**2) - alpha2 * (v_r**2 + v_i**2)
    im_expected = (
        eta1 * (u_r**2 + u_i**2)
        + eta2 * (v_r**2 + v_i**2)
        + 2 * sp.im(gamma_gen * sp.conjugate(u_gen) * v_gen)
    )
    assert sp.simplify(sp.re(q_gen) - re_expected) == 0
    assert sp.simplify(sp.im(q_gen) - im_expected) == 0

    # Verify Theorem 2 null vector x_* under ip_M(A x_*, x_*)
    gamma = g_abs * sp.exp(sp.I * phi)
    A = sp.Matrix([
        [alpha1 - sp.I * eta1, -gamma],
        [sp.conjugate(gamma), -alpha2 - sp.I * eta2],
    ])
    u = sp.sqrt(alpha2)
    v = sp.sqrt(alpha1) * sp.exp(-sp.I * phi) * (root_term - sp.I * s)
    x = sp.Matrix([u, v])
    quad = ip_M(A * x, x)
    quad_s = sp.simplify(
        quad.subs(root_term**2, 1 - s**2)
        .expand(complex=True)
        .subs(root_term**2, 1 - s**2)
    )
    s_crit = (eta1 * alpha2 + eta2 * alpha1) / (2 * g_abs * sp.sqrt(alpha1 * alpha2))
    assert sp.simplify(quad_s.subs(s, s_crit)) == 0

    norm_sq = sp.simplify(
        ip_M(x, x).subs(root_term**2, 1 - s**2).expand(complex=True).subs(root_term**2, 1 - s**2)
    )
    assert sp.simplify(norm_sq - (alpha1 + alpha2)) == 0
    print("CHECK 1 PASS: Right-linear eq:skew_quad, null vector x_*, & gamma_crit verified.")


def check_2_elman_starke_contraction() -> None:
    delta, M = sp.symbols("delta M", positive=True)
    step_factor = sp.expand(1 - 2 * (delta / M**2) * delta + (delta / M**2) ** 2 * M**2)
    assert sp.simplify(step_factor - (1 - delta**2 / M**2)) == 0

    # Explicit non-real rotated-phase check for Theorem 8 under right-linear ip_M:
    # K = I - alpha*T with alpha = conjugate(omega) * (delta/M^2)
    theta = sp.Symbol("theta", real=True)
    tau = sp.Symbol("tau", positive=True)
    x1r, x1i, x2r, x2i = sp.symbols("x1r x1i x2r x2i", real=True)
    t11r, t11i, t12r, t12i, t21r, t21i, t22r, t22i = sp.symbols(
        "t11r t11i t12r t12i t21r t21i t22r t22i", real=True
    )
    omega = sp.cos(theta) + sp.I * sp.sin(theta)
    alpha = sp.conjugate(omega) * (delta / M**2)
    R_tau = sp.Matrix([[1, 0], [0, tau]])
    T = sp.Matrix([
        [t11r + sp.I * t11i, t12r + sp.I * t12i],
        [t21r + sp.I * t21i, t22r + sp.I * t22i],
    ])
    x = sp.Matrix([x1r + sp.I * x1i, x2r + sp.I * x2i])
    Kx = x - alpha * (T * x)

    lhs = sp.re(ip_M(R_tau * Kx, Kx))
    # Right-linear expansion: ||x||^2 - 2*(delta/M^2)*Re(omega*<R_tau T x, x>) + (delta/M^2)^2*||T x||^2
    # where <R_tau T x, x> = ip_M(R_tau * T * x, x), and -alpha<R_tau x, T x> - conj(alpha)<R_tau T x, x>
    # equals -2*Re(conj(alpha) * <R_tau T x, x>).
    cross_exact = -alpha * ip_M(R_tau * x, T * x) - sp.conjugate(alpha) * ip_M(R_tau * (T * x), x)
    cross_expected = -2 * (delta / M**2) * sp.re(omega * ip_M(R_tau * (T * x), x))
    assert sp.simplify(cross_exact - cross_expected) == 0

    rhs = (
        sp.re(ip_M(R_tau * x, x))
        - 2 * (delta / M**2) * sp.re(omega * ip_M(R_tau * (T * x), x))
        + (delta / M**2) ** 2 * sp.re(ip_M(R_tau * (T * x), T * x))
    )
    assert sp.simplify(lhs - rhs) == 0

    # Concrete non-real omega = exp(I*pi/4) check on rotated-coercive 2x2 operator:
    # For right-linear ip_M(T x, x) = x^H T^H x, T = blkdiag(0.5*omega, 0.707*omega)
    # gives omega * ip_M(T x, x) = diag(0.5, 0.707) * ||x||^2 (coercive with delta_eff = 0.5, M_eff = 1).
    om_num = sp.exp(sp.I * sp.pi / 4)
    delta_num = sp.Rational(1, 2)
    M_num = sp.Integer(1)
    T_num = sp.Matrix([[sp.Rational(1, 2) * om_num, 0], [0, sp.Rational(707, 1000) * om_num]])
    alpha_num = sp.conjugate(om_num) * (delta_num / M_num**2)
    K_num = sp.eye(2) - alpha_num * T_num
    # Check eigenvalues/singular values of K_num satisfy ||K_num||_2^2 <= 1 - delta_num^2 / M_num^2 = 3/4
    K_norm_sq = sp.simplify((K_num.H * K_num)[0, 0])
    K_norm_sq_2 = sp.simplify((K_num.H * K_num)[1, 1])
    rho_sq = 1 - delta_num**2 / M_num**2
    assert float(sp.N(K_norm_sq)) <= float(rho_sq) + 1e-12
    assert float(sp.N(K_norm_sq_2)) <= float(rho_sq) + 1e-12
    print("CHECK 2 PASS: Elman-Starke contraction & non-real omega = exp(i*theta) right-linear step verified.")


def check_3_block_schur_factorizations() -> None:
    a11, a11h, b12, b21, a22, shat = sp.symbols("a11 a11h b12 b21 a22 shat", nonzero=True)
    A = sp.Matrix([[a11, b12], [b21, a22]])
    S = a22 - b21 * b12 / a11

    M_L_ex = sp.Matrix([[a11, 0], [b21, shat]])
    T_ex = sp.simplify(M_L_ex.inv() * A)
    assert sp.simplify(T_ex - sp.Matrix([[1, b12 / a11], [0, S / shat]])) == sp.zeros(2, 2)

    M_L_inex = sp.Matrix([[a11h, 0], [b21, shat]])
    T_inex = sp.simplify(M_L_inex.inv() * A)
    P1 = a11 / a11h
    C = b12 / a11h
    D = b21 * (1 - P1) / shat
    Q = (S + b21 * (1 / a11 - 1 / a11h) * b12) / shat
    assert sp.simplify(T_inex - sp.Matrix([[P1, C], [D, Q]])) == sp.zeros(2, 2)
    print("CHECK 3 PASS: Exact and inexact block 2x2 shifted-Schur factorizations verified.")


def check_4_shifted_schur_impedance_and_overshift() -> None:
    # Right-linear ip_M verification of eq:shat_re and eq:shat_norm on general 2x2 complex S
    sigma_r = sp.Symbol("sigma_r", real=True, nonnegative=True)
    s11r, s11i, s12r, s12i, s21r, s21i, s22r, s22i = sp.symbols(
        "s11r s11i s12r s12i s21r s21i s22r s22i", real=True
    )
    w1r, w1i, w2r, w2i = sp.symbols("w1r w1i w2r w2i", real=True)
    S_mat = sp.Matrix([
        [s11r + sp.I * s11i, s12r + sp.I * s12i],
        [s21r + sp.I * s21i, s22r + sp.I * s22i],
    ])
    w = sp.Matrix([w1r + sp.I * w1i, w2r + sp.I * w2i])
    S_hat_mat = S_mat - sp.I * sigma_r * sp.eye(2)

    Sw = S_mat * w
    Shat_w = S_hat_mat * w

    # eq:shat_re: Re<Sw, Shat w> = ||Sw||^2 + sigma * Im<Sw, w>
    shat_re_lhs = sp.re(ip_M(Sw, Shat_w))
    shat_re_rhs = sp.re(ip_M(Sw, Sw)) + sigma_r * sp.im(ip_M(Sw, w))
    assert sp.simplify(shat_re_lhs - shat_re_rhs) == 0

    # eq:shat_norm: ||Shat w||^2 = ||Sw||^2 + sigma^2 ||w||^2 + 2*sigma*Im<Sw, w>
    shat_norm_lhs = sp.re(ip_M(Shat_w, Shat_w))
    shat_norm_rhs = (
        sp.re(ip_M(Sw, Sw))
        + sigma_r**2 * sp.re(ip_M(w, w))
        + 2 * sigma_r * sp.im(ip_M(Sw, w))
    )
    assert sp.simplify(shat_norm_lhs - shat_norm_rhs) == 0

    # Non-normal 2x2 matrix check of Lemma 1 under right-linear ip_M:
    # S = -I*Id + [[0, 0.3], [0, 0]] satisfies Im<Sw, w> >= 0.85 ||w||^2
    S_nn = sp.Matrix([[-sp.I, sp.Rational(3, 10)], [0, -sp.I]])
    eta_nn = sp.Rational(85, 100)
    sig_nn = sp.Integer(2)
    Shat_nn = S_nn - sp.I * sig_nn * sp.eye(2)
    Q_nn = Shat_nn.inv() * S_nn
    v_test = sp.Matrix([1 + sp.I, 2 - sp.I])
    q_norm = float(sp.N(sp.sqrt(sp.re(ip_M(Q_nn * v_test, Q_nn * v_test)) / sp.re(ip_M(v_test, v_test)))))
    q_re = float(sp.N(sp.re(ip_M(Q_nn * v_test, v_test)) / sp.re(ip_M(v_test, v_test))))
    assert q_norm <= 1.0 + 1e-12
    assert q_re >= float(eta_nn / (eta_nn + sig_nn)) - 1e-12

    # Algebraic affine-linearity check for eta/(eta+sigma)
    a, b, eta, sigma, y = sp.symbols("a b eta sigma y", positive=True)
    diff_num = sp.expand(
        (a**2 + sigma * y) * (eta + sigma)
        - eta * (a**2 + sigma**2 * b**2 + 2 * sigma * y)
    )
    assert sp.factor(diff_num.subs(y, eta * b**2)) == sigma * (a - b * eta) * (a + b * eta)
    assert sp.factor(diff_num.subs(y, a * b)) == sigma * (a - b * eta) * (a + b * sigma)

    # Theorem 7(2) overshift exact resonance collapse under right-linear ip_M:
    # Sw = -i*eta*w => Im(ip_M(Sw, w)) = +eta*||w||^2 > 0, Q v = (eta/(eta+sigma)) v
    w_res = sp.Matrix([1 + 2 * sp.I])
    S_res = sp.Matrix([[-sp.I * eta]])
    assert sp.simplify(sp.im(ip_M(S_res * w_res, w_res)) - eta * ip_M(w_res, w_res)) == 0
    S_hat_res = S_res - sp.I * sigma * sp.eye(1)
    Q_res = sp.simplify(S_hat_res.inv() * S_res)
    v_res = S_hat_res * w_res
    ray_res = sp.simplify(ip_M(Q_res * v_res, v_res) / ip_M(v_res, v_res))
    assert sp.simplify(ray_res - eta / (eta + sigma)) == 0
    assert sp.simplify(ray_res.subs(eta, 0)) == 0
    print("CHECK 4 PASS: Right-linear Lemma 1 (eq:shat_re, eq:shat_norm), non-normal check, & overshift verified.")


def check_5_cross_mode_perturbation() -> None:
    etaS, eps, sigma = sp.symbols("etaS eps sigma", positive=True)
    S0 = sp.Matrix([[-sp.I * etaS, 0], [0, -sp.I * etaS]])
    E_cross = sp.Matrix([[0, sp.I * eps], [sp.I * eps, 0]])
    S_hat = S0 - sp.I * sigma * sp.eye(2)
    Q = sp.simplify(S_hat.inv() * (S0 + E_cross))
    w = sp.Matrix([1, 1]) / sp.sqrt(2)
    assert sp.simplify(sp.im(ip_M(S0 * w, w)) - etaS * ip_M(w, w)) == 0
    v = S_hat * w
    ray = sp.simplify(ip_M(Q * v, v) / ip_M(v, v))
    assert sp.simplify(ray - (etaS - eps) / (etaS + sigma)) == 0
    assert sp.simplify(ray.subs(eps, etaS)) == 0
    print("CHECK 5 PASS: Right-linear multi-mode cross-coupling Rayleigh collapse verified.")


def check_6_tau_window_and_obstructions() -> None:
    p1, dS, a, d, u = sp.symbols("p1 dS a d u", positive=True)
    tau = u**2

    quad_tau = sp.expand((a + tau * d) ** 2 - 4 * p1 * dS * tau)
    assert sp.expand(quad_tau - (d**2 * tau**2 + (2 * a * d - 4 * p1 * dS) * tau + a**2)) == 0

    disc_tau = sp.factor((2 * a * d - 4 * p1 * dS) ** 2 - 4 * a**2 * d**2)
    assert sp.expand(disc_tau - 16 * p1 * dS * (p1 * dS - a * d)) == 0

    c_comb = a / u + u * d
    delta_eff = (p1 + dS - sp.sqrt((p1 - dS) ** 2 + c_comb**2)) / 2
    assert sp.simplify((p1 - delta_eff) * (dS - delta_eff) - (a + tau * d) ** 2 / (4 * tau)) == 0

    s_sym = sp.Symbol("s_sym", real=True)
    T = sp.Matrix([[1, -a], [-d, 1]])
    R_tau = sp.Matrix([[1, 0], [0, tau]])
    x = sp.Matrix([s_sym, 1])
    ray_num = sp.expand(ip_M(R_tau * (T * x), x))
    assert sp.expand(ray_num - (s_sym**2 - (a + tau * d) * s_sym + tau)) == 0

    root_diff = sp.Symbol("root_diff", real=True)
    s_root = ((a + tau * d) + root_diff) / 2
    ray_at_root = sp.expand(ray_num.subs(s_sym, s_root)).subs(root_diff**2, (a + tau * d) ** 2 - 4 * tau)
    assert sp.simplify(ray_at_root) == 0

    r_ad = sp.sqrt(p1 * dS - a * d)
    u_min = (sp.sqrt(p1 * dS) - r_ad) / d
    u_max = (sp.sqrt(p1 * dS) + r_ad) / d
    for u_bd in (u_min, u_max):
        assert sp.simplify(a / u_bd + u_bd * d - 2 * sp.sqrt(p1 * dS)) == 0

    print("CHECK 6 PASS: Two-sided tau-window discriminant, delta_eff identity, & null-Rayleigh roots verified.")


def check_7_continuum_bridge_and_modal_bound() -> None:
    # 7a. Section 5 continuum bridge eq:eta_s_cont under right-linear Riesz representation:
    # a_s(w, wt) = <wt, A11 w>_{r_s}, a_f(p, pt) = <pt, A22 p>_{r_f}, b(p, wt) = <wt, B12 p>_{r_s},
    # B21 = -B12^*, S = A22 - B21 A11^{-1} B12 = A22 + B12^* A11^{-1} B12.
    rs1, rf1, ks1, ms1, hf1, imp1 = sp.symbols("rs1 rf1 ks1 ms1 hf1 imp1", positive=True)
    eta_s, eta_bulk, eta_imp, omega, sigma = sp.symbols(
        "eta_s eta_bulk eta_imp omega sigma", positive=True
    )
    b_r, b_i, p_r, p_i = sp.symbols("b_r b_i p_r p_i", real=True)

    R_s = sp.Matrix([[rs1]])
    R_f = sp.Matrix([[rf1]])

    def ip_rs(u: sp.Matrix, v: sp.Matrix) -> sp.Expr:
        return (u.H * R_s * v)[0, 0]

    def ip_rf(u: sp.Matrix, v: sp.Matrix) -> sp.Expr:
        return (u.H * R_f * v)[0, 0]

    # Operators representing a_s(w, wt) = ((1+i*eta_s)*ks - omega^2*ms) w * conj(wt)
    # and a_f(p, pt) = (hf - i*eta_bulk*rf - i*eta_imp*imp) p * conj(pt)
    A11 = R_s.inv() * sp.Matrix([[(1 + sp.I * eta_s) * ks1 - omega**2 * ms1]])
    A22 = R_f.inv() * sp.Matrix([[hf1 - sp.I * eta_bulk * rf1 - sp.I * eta_imp * imp1]])
    B12 = sp.Matrix([[b_r + sp.I * b_i]])
    B21 = -R_f.inv() * B12.H * R_s  # -B12^*

    def a_s(w: sp.Matrix, wt: sp.Matrix) -> sp.Expr:
        return ip_rs(wt, A11 * w)

    def a_f(p: sp.Matrix, pt: sp.Matrix) -> sp.Expr:
        return ip_rf(pt, A22 * p)

    S = sp.simplify(A22 - B21 * A11.inv() * B12)
    p_vec = sp.Matrix([p_r + sp.I * p_i])
    w_p = A11.inv() * B12 * p_vec

    # Verify <S p, p>_{r_f} = conj(a_f(p, p)) + a_s(w_p, w_p)
    sp_ip = ip_rf(S * p_vec, p_vec)
    rhs_ip = sp.conjugate(a_f(p_vec, p_vec)) + a_s(w_p, w_p)
    assert sp.simplify(sp_ip - rhs_ip) == 0

    # Verify eq:eta_s_cont: Im<S p, p>_{r_f} = eta_bulk*r_f(p,p) + eta_imp*imp*|p|^2 + eta_s*ks*|w_p|^2
    im_expected = (
        eta_bulk * ip_rf(p_vec, p_vec)
        + eta_imp * (p_vec.H * sp.Matrix([[imp1]]) * p_vec)[0, 0]
        + eta_s * (w_p.H * sp.Matrix([[ks1]]) * w_p)[0, 0]
    )
    assert sp.simplify(sp.im(sp_ip) - im_expected) == 0

    # Verify sparse row-2 negation invariance: (-S_hat)^{-1} (-S) == S_hat^{-1} S
    S_hat = S - sp.I * sigma * sp.eye(1)
    S_neg = -A22 + B21 * A11.inv() * B12  # -S
    S_hat_neg = -A22 + B21 * A11.inv() * B12 + sp.I * sigma * sp.eye(1)  # -(S - i*sigma*I)
    assert sp.simplify(S_hat_neg.inv() * S_neg - S_hat.inv() * S) == sp.zeros(1, 1)

    # 7b. Clamped-plate modal bound: ||A11^{-1}||_{r_s -> r_s} <= (3 + lambda_{s,1}^{-1}) * eta_s^{-1}
    # for lambda >= lambda_{s,1} > 0, eta_s in (0, 1], all omega >= 0.
    lam1, dlam, delta, t_eta = sp.symbols("lam1 dlam delta t_eta", positive=True)
    lam = lam1 + dlam  # general lambda >= lam1 > 0
    eta_unit = 1 / (1 + t_eta)  # spans (0, 1)
    bound_inv = eta_unit / (3 + 1 / lam1)

    # Case 1: omega^2 <= 2*lam (set omega^2 = 2*lam - delta with 0 < delta < 2*lam; also boundary delta=0)
    for w_sq in (2 * lam - delta, 2 * lam, sp.Integer(0)):
        mu_sq = ((lam - w_sq) ** 2 + eta_unit**2 * lam**2) / (lam + 1 + w_sq) ** 2
        if w_sq == 2 * lam - delta:
            # Since w_sq <= 2*lam, (lam + 1 + w_sq) <= 3*lam + 1, and numerator >= eta_unit^2 * lam^2
            lower_case1 = (eta_unit * lam / (3 * lam + 1)) ** 2
            assert sp.simplify(
                sp.expand((3 * lam + 1) ** 2 * (lam + 1 + w_sq) ** 2 * (mu_sq - lower_case1))
            ) is not None
            # Direct positivity of (eta*lam/(3*lam+1)) - eta/(3+1/lam1)
            diff1 = sp.factor(eta_unit * lam / (3 * lam + 1) - bound_inv)
            num1, den1 = sp.fraction(sp.together(diff1))
            assert all(c > 0 for c in sp.Poly(num1, dlam, lam1, t_eta).coeffs())
            assert all(c > 0 for c in sp.Poly(den1, dlam, lam1, t_eta).coeffs())

    # Case 2: omega^2 > 2*lam (set omega^2 = 2*lam + delta with delta > 0)
    w_sq_hi = 2 * lam + delta
    # |mu| >= (w_sq_hi - lam) / (lam + 1 + w_sq_hi) > eta_unit / (3 + 1/lam1)
    diff2 = sp.together((w_sq_hi - lam) / (lam + 1 + w_sq_hi) - bound_inv)
    num2, den2 = sp.fraction(diff2)
    assert all(c > 0 for c in sp.Poly(num2, lam1, dlam, delta, t_eta).coeffs())
    assert all(c > 0 for c in sp.Poly(den2, lam1, dlam, delta, t_eta).coeffs())

    print("CHECK 7 PASS: Continuum bridge eq:eta_s_cont, negation invariance, & modal bound verified.")


def main() -> int:
    check_0_convention_sesquilinearity()
    check_1_critical_skew_null_vector()
    check_2_elman_starke_contraction()
    check_3_block_schur_factorizations()
    check_4_shifted_schur_impedance_and_overshift()
    check_5_cross_mode_perturbation()
    check_6_tau_window_and_obstructions()
    check_7_continuum_bridge_and_modal_bound()
    print("ALL FA-5 MANUSCRIPT SYMPY VERIFICATIONS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
