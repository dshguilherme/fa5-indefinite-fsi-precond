import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap
import FaMathlib.FA5.FieldOfValues
import FaMathlib.FA5.ShiftedSchur

/-!
# Multi-Mode Shifted-Schur Preconditioning & Mesh-Independent GMRES (`FA-5` Wave 3)

Constructive and obstruction foundations for coupled 3D vibroacoustic FSI preconditioning:
1. Exact Hilbert-space Elman–Starkov GMRES residual decay `(1 - δ_eff² / M_eff²)^(m/2)`
   in the `R`-inner product and ambient norm (no finite-dimensional assumptions).
2. Sub-threshold cross-frequency Schur perturbation bound (`‖E_cross‖ < η_S`).
3. Two-sided Riesz-weight window `c_coup / √τ + √τ * d_leak < 2 * √(p₁ * δ_S)` for
   inexact first-block solves (`P₁ ≠ I₁`, bottom-left leakage `D ≠ 0`).
4. Mesh-size-independent GMRES convergence across `MeshFsiFamily` (`L-FA5-008`,
   refuting `L-FA5-009`).
5. Sharp dual-camp obstructions (`L-FA5-010`): cross-mode cancellation (`‖E_cross‖ ≥ η_S`)
   and inexact-block two-sided `τ`-window breakdown (both `c_coup * d_leak ≥ p₁ * δ_S`
   for all `τ > 0` and over-weighted `τ ≥ τ_max` even when `τ > c_coup² / 4`).
-/

namespace FaMathlib.FA5

/-- Helper: `weightedRieszMap sp tau` is Hermitian (`inner ℂ (R x) y = inner ℂ x (R y)`). -/
theorem weightedRieszMap_hermitian {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) (tau : ℝ) (x y : H) :
    inner ℂ (weightedRieszMap sp tau x) y = inner ℂ x (weightedRieszMap sp tau y) := by
  rw [weightedRieszMap_inner]
  have hL : inner ℂ x (weightedRieszMap sp tau y) =
      inner ℂ (sp.pi1 x) (sp.pi1 y) + (tau : ℂ) * inner ℂ (sp.pi2 x) (sp.pi2 y) := by
    conv_lhs => rw [← sp.decomp x]
    have hRy : weightedRieszMap sp tau y = sp.pi1 y + (tau : ℂ) • sp.pi2 y := by
      simp [weightedRieszMap]
    rw [hRy, inner_add_left, inner_add_right, inner_add_right]
    have h12 : inner ℂ (sp.pi1 x) ((tau : ℂ) • sp.pi2 y) = 0 := by
      rw [inner_smul_right, sp.orth, mul_zero]
    have h21 : inner ℂ (sp.pi2 x) (sp.pi1 y) = 0 := sp.orth_symm x y
    have h22 : inner ℂ (sp.pi2 x) ((tau : ℂ) • sp.pi2 y) =
        (tau : ℂ) * inner ℂ (sp.pi2 x) (sp.pi2 y) := by
      rw [inner_smul_right]
    rw [h12, h21, h22, add_zero, zero_add]
  exact hL.symm

/-- From `R`-inner continuity `‖inner ℂ (R (T x)) y‖ ≤ M * √(R x, x) * √(R y, y)`,
    deduce the `R`-norm operator bound `(inner ℂ (R (T x)) (T x)).re ≤ M² * (inner ℂ (R x) x).re`. -/
theorem riesz_norm_op_sq_bound {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (R T : H →L[ℂ] H) {M : ℝ} (_hM : 0 ≤ M)
    (hR_nn : ∀ z : H, 0 ≤ (inner ℂ (R z) z).re)
    (hcont : ∀ x y : H, ‖inner ℂ (R (T x)) y‖ ≤
      M * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re)
    (x : H) :
    (inner ℂ (R (T x)) (T x)).re ≤ M ^ 2 * (inner ℂ (R x) x).re := by
  set a : ℝ := Real.sqrt (inner ℂ (R (T x)) (T x)).re
  set b : ℝ := Real.sqrt (inner ℂ (R x) x).re
  have ha_nn : 0 ≤ a := Real.sqrt_nonneg _
  have hb_nn : 0 ≤ b := Real.sqrt_nonneg _
  have ha_sq : a ^ 2 = (inner ℂ (R (T x)) (T x)).re := Real.sq_sqrt (hR_nn (T x))
  have hb_sq : b ^ 2 = (inner ℂ (R x) x).re := Real.sq_sqrt (hR_nn x)
  have h1 : a ^ 2 ≤ M * b * a := by
    have hre : (inner ℂ (R (T x)) (T x)).re ≤ ‖inner ℂ (R (T x)) (T x)‖ :=
      Complex.re_le_norm _
    have hc := hcont x (T x)
    rw [← ha_sq] at hre
    exact le_trans hre hc
  by_cases ha0 : a = 0
  · rw [← ha_sq, ha0, zero_pow two_ne_zero]
    exact mul_nonneg (sq_nonneg M) (hR_nn x)
  · have ha_pos : 0 < a := lt_of_le_of_ne ha_nn (Ne.symm ha0)
    have ha_le : a ≤ M * b := by
      have h1' : a * a ≤ (M * b) * a := by simpa [sq] using h1
      exact le_of_mul_le_mul_right h1' ha_pos
    have hsq : a ^ 2 ≤ (M * b) ^ 2 :=
      sq_le_sq' (by linarith [mul_nonneg _hM hb_nn]) ha_le
    rw [ha_sq, mul_pow, hb_sq] at hsq
    exact hsq

/-- Elman–Starkov / Eisenstat–Elman–Schultz one-step steepest-descent contraction in the `R`-norm:
    for `α = starRingEnd ℂ phase * (δ / M²)` and `K = id - α • T`,
    `(inner ℂ (R (K x)) (K x)).re ≤ (1 - δ² / M²) * (inner ℂ (R x) x).re`. -/
theorem elman_starkov_step_contraction {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (R T : H →L[ℂ] H)
    {phase : ℂ} {delta M : ℝ}
    (hphase : ‖phase‖ = 1) (hδ : 0 < delta) (hδM : delta ≤ M)
    (hR_sym : ∀ x y : H, inner ℂ (R x) y = inner ℂ x (R y))
    (hR_nn : ∀ z : H, 0 ≤ (inner ℂ (R z) z).re)
    (hcoer : ∀ x : H, delta * (inner ℂ (R x) x).re ≤ (phase * inner ℂ (R (T x)) x).re)
    (hcont : ∀ x y : H, ‖inner ℂ (R (T x)) y‖ ≤
      M * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re) :
    let alpha : ℂ := starRingEnd ℂ phase * ((delta / M ^ 2 : ℝ) : ℂ)
    let K : H →L[ℂ] H := ContinuousLinearMap.id ℂ H - alpha • T
    ∀ x : H,
      (inner ℂ (R (K x)) (K x)).re ≤ (1 - delta ^ 2 / M ^ 2) * (inner ℂ (R x) x).re := by
  intro alpha K x
  have hM_pos : 0 < M := lt_of_lt_of_le hδ hδM
  have hK_x : K x = x - alpha • T x := by simp [K]
  rw [hK_x, map_sub, map_smul, inner_sub_left, inner_sub_right, inner_sub_right,
    inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right]
  have hcross1 : inner ℂ (R x) (T x) = starRingEnd ℂ (inner ℂ (R (T x)) x) := by
    rw [hR_sym x (T x), inner_conj_symm]
  have hconj_alpha : starRingEnd ℂ alpha = phase * ((delta / M ^ 2 : ℝ) : ℂ) := by
    dsimp [alpha]
    rw [map_mul, Complex.conj_conj, Complex.conj_ofReal]
  have hre_ofReal : ∀ (r : ℝ) (z : ℂ), ((r : ℂ) * z).re = r * z.re := by
    intro r z
    rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero]
  have hmid_re :
      (alpha * inner ℂ (R x) (T x) + starRingEnd ℂ alpha * inner ℂ (R (T x)) x).re =
        2 * (delta / M ^ 2) * (phase * inner ℂ (R (T x)) x).re := by
    have hconj_term : (alpha * inner ℂ (R x) (T x)).re =
        (starRingEnd ℂ alpha * inner ℂ (R (T x)) x).re := by
      rw [hcross1]
      have hmul_conj : alpha * starRingEnd ℂ (inner ℂ (R (T x)) x) =
          starRingEnd ℂ (starRingEnd ℂ alpha * inner ℂ (R (T x)) x) := by
        rw [map_mul, Complex.conj_conj]
      rw [hmul_conj, Complex.conj_re]
    rw [Complex.add_re, hconj_term, hconj_alpha]
    have hrearr : phase * ((delta / M ^ 2 : ℝ) : ℂ) * inner ℂ (R (T x)) x =
        ((delta / M ^ 2 : ℝ) : ℂ) * (phase * inner ℂ (R (T x)) x) := by ring
    rw [hrearr, hre_ofReal (delta / M ^ 2) (phase * inner ℂ (R (T x)) x)]
    ring
  have halpha_norm_sq : starRingEnd ℂ alpha * alpha = (((delta / M ^ 2) ^ 2 : ℝ) : ℂ) := by
    rw [Complex.conj_mul']
    have hna : ‖alpha‖ = delta / M ^ 2 := by
      dsimp [alpha]
      rw [norm_mul, Complex.norm_conj, hphase, one_mul, Complex.norm_real,
        Real.norm_of_nonneg (div_nonneg hδ.le (sq_nonneg M))]
    rw [hna]
    push_cast
    rfl
  have hquad_re :
      (starRingEnd ℂ alpha * (alpha * inner ℂ (R (T x)) (T x))).re =
        (delta / M ^ 2) ^ 2 * (inner ℂ (R (T x)) (T x)).re := by
    have hrearr : starRingEnd ℂ alpha * (alpha * inner ℂ (R (T x)) (T x)) =
        (((delta / M ^ 2) ^ 2 : ℝ) : ℂ) * inner ℂ (R (T x)) (T x) := by
      rw [← mul_assoc, halpha_norm_sq]
    rw [hrearr, hre_ofReal ((delta / M ^ 2) ^ 2) (inner ℂ (R (T x)) (T x))]
  have hsplit :
      (inner ℂ (R x) x - alpha * inner ℂ (R x) (T x) -
        (starRingEnd ℂ alpha * inner ℂ (R (T x)) x -
          starRingEnd ℂ alpha * (alpha * inner ℂ (R (T x)) (T x)))).re =
        (inner ℂ (R x) x).re -
          2 * (delta / M ^ 2) * (phase * inner ℂ (R (T x)) x).re +
          (delta / M ^ 2) ^ 2 * (inner ℂ (R (T x)) (T x)).re := by
    have hlin :
        inner ℂ (R x) x - alpha * inner ℂ (R x) (T x) -
          (starRingEnd ℂ alpha * inner ℂ (R (T x)) x -
            starRingEnd ℂ alpha * (alpha * inner ℂ (R (T x)) (T x))) =
          inner ℂ (R x) x -
            (alpha * inner ℂ (R x) (T x) + starRingEnd ℂ alpha * inner ℂ (R (T x)) x) +
            starRingEnd ℂ alpha * (alpha * inner ℂ (R (T x)) (T x)) := by ring
    rw [hlin, Complex.add_re, Complex.sub_re, hmid_re, hquad_re]
  rw [hsplit]
  have hcoer_x := hcoer x
  have hnorm_Tx := riesz_norm_op_sq_bound R T hM_pos.le hR_nn hcont x
  have hcoeff_nn : 0 ≤ delta / M ^ 2 := div_nonneg hδ.le (sq_nonneg M)
  have h1 : delta * (delta / M ^ 2) * (inner ℂ (R x) x).re ≤
      (delta / M ^ 2) * (phase * inner ℂ (R (T x)) x).re := by
    nlinarith [mul_le_mul_of_nonneg_left hcoer_x hcoeff_nn]
  have h2 : (delta / M ^ 2) ^ 2 * (inner ℂ (R (T x)) (T x)).re ≤
      (delta / M ^ 2) ^ 2 * (M ^ 2 * (inner ℂ (R x) x).re) :=
    mul_le_mul_of_nonneg_left hnorm_Tx (sq_nonneg _)
  have hid :
      (inner ℂ (R x) x).re - 2 * (delta * (delta / M ^ 2) * (inner ℂ (R x) x).re) +
        (delta / M ^ 2) ^ 2 * (M ^ 2 * (inner ℂ (R x) x).re) =
        (1 - delta ^ 2 / M ^ 2) * (inner ℂ (R x) x).re := by
    field_simp [hM_pos.ne']
    ring
  linarith

/-- Iterated Elman–Starkov residual contraction bound in both the `R`-metric and the ambient norm:
    for all `m : ℕ` and initial residual `r0 : H`,
    `(inner ℂ (R (K^[m] r0)) (K^[m] r0)).re ≤ (1 - δ² / M²)^m * (inner ℂ (R r0) r0).re`
    and `‖K^[m] r0‖ ≤ √(c₂ / c₁) * (√(1 - δ² / M²))^m * ‖r0‖`,
    independent of dimension or mesh size whenever `(c₁, c₂, δ, M)` are mesh-uniform. -/
theorem elman_starkov_gmres_power_bound {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (R T : H →L[ℂ] H)
    (hP : ComplexRieszEquivalence R)
    (hR_sym : ∀ x y : H, inner ℂ (R x) y = inner ℂ x (R y))
    {phase : ℂ} {delta M : ℝ}
    (hphase : ‖phase‖ = 1) (hδ : 0 < delta) (hδM : delta ≤ M)
    (hcoer : ∀ x : H, delta * (inner ℂ (R x) x).re ≤ (phase * inner ℂ (R (T x)) x).re)
    (hcont : ∀ x y : H, ‖inner ℂ (R (T x)) y‖ ≤
      M * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re) :
    let alpha : ℂ := starRingEnd ℂ phase * ((delta / M ^ 2 : ℝ) : ℂ)
    let K : H →L[ℂ] H := ContinuousLinearMap.id ℂ H - alpha • T
    let rhoSq : ℝ := 1 - delta ^ 2 / M ^ 2
    (0 ≤ rhoSq ∧ rhoSq < 1) ∧
    (∀ (m : ℕ) (r0 : H),
      (inner ℂ (R ((K^[m]) r0)) ((K^[m]) r0)).re ≤ rhoSq ^ m * (inner ℂ (R r0) r0).re ∧
      ‖(K^[m]) r0‖ ≤ Real.sqrt (hP.c2 / hP.c1) * (Real.sqrt rhoSq) ^ m * ‖r0‖) := by
  intro alpha K rhoSq
  have hM_pos : 0 < M := lt_of_lt_of_le hδ hδM
  have hratio_pos : 0 < delta ^ 2 / M ^ 2 := div_pos (sq_pos_of_pos hδ) (sq_pos_of_pos hM_pos)
  have hratio_le : delta ^ 2 / M ^ 2 ≤ 1 := by
    rw [div_le_one (sq_pos_of_pos hM_pos)]
    exact sq_le_sq' (by linarith) hδM
  have hrho_nn : 0 ≤ rhoSq := by dsimp [rhoSq]; linarith
  have hrho_lt : rhoSq < 1 := by dsimp [rhoSq]; linarith
  have hR_nn : ∀ z : H, 0 ≤ (inner ℂ (R z) z).re := fun z =>
    le_trans (mul_nonneg hP.c1Pos.le (sq_nonneg _)) (hP.lowerBound z)
  have hstep : ∀ x : H,
      (inner ℂ (R (K x)) (K x)).re ≤ rhoSq * (inner ℂ (R x) x).re :=
    elman_starkov_step_contraction R T hphase hδ hδM hR_sym hR_nn hcoer hcont
  refine ⟨⟨hrho_nn, hrho_lt⟩, ?_⟩
  intro m r0
  have hpow : (inner ℂ (R ((K^[m]) r0)) ((K^[m]) r0)).re ≤
      rhoSq ^ m * (inner ℂ (R r0) r0).re := by
    induction m with
    | zero => simp
    | succ k ih =>
      rw [Function.iterate_succ_apply', pow_succ']
      calc
        (inner ℂ (R (K ((K^[k]) r0))) (K ((K^[k]) r0))).re ≤
            rhoSq * (inner ℂ (R ((K^[k]) r0)) ((K^[k]) r0)).re := hstep ((K^[k]) r0)
        _ ≤ rhoSq * (rhoSq ^ k * (inner ℂ (R r0) r0).re) :=
            mul_le_mul_of_nonneg_left ih hrho_nn
        _ = rhoSq * rhoSq ^ k * (inner ℂ (R r0) r0).re := by ring
  refine ⟨hpow, ?_⟩
  have hc2_nn : 0 ≤ hP.c2 := le_trans hP.c1Pos.le hP.c1LeC2
  have hnorm_sq : ‖(K^[m]) r0‖ ^ 2 ≤
      (hP.c2 / hP.c1) * rhoSq ^ m * ‖r0‖ ^ 2 := by
    have hlow := hP.lowerBound ((K^[m]) r0)
    have hupp := hP.upperBound r0
    have hcomb : hP.c1 * ‖(K^[m]) r0‖ ^ 2 ≤ rhoSq ^ m * (hP.c2 * ‖r0‖ ^ 2) := by
      calc
        hP.c1 * ‖(K^[m]) r0‖ ^ 2 ≤ (inner ℂ (R ((K^[m]) r0)) ((K^[m]) r0)).re := hlow
        _ ≤ rhoSq ^ m * (inner ℂ (R r0) r0).re := hpow
        _ ≤ rhoSq ^ m * (hP.c2 * ‖r0‖ ^ 2) := mul_le_mul_of_nonneg_left hupp (pow_nonneg hrho_nn m)
    rw [← le_div_iff₀' hP.c1Pos] at hcomb
    calc
      ‖(K^[m]) r0‖ ^ 2 ≤ rhoSq ^ m * (hP.c2 * ‖r0‖ ^ 2) / hP.c1 := hcomb
      _ = (hP.c2 / hP.c1) * rhoSq ^ m * ‖r0‖ ^ 2 := by ring
  have hsqrt_sq : (Real.sqrt (hP.c2 / hP.c1) * (Real.sqrt rhoSq) ^ m * ‖r0‖) ^ 2 =
      (hP.c2 / hP.c1) * rhoSq ^ m * ‖r0‖ ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (div_nonneg hc2_nn hP.c1Pos.le),
      ← pow_mul, mul_comm m 2, pow_mul, Real.sq_sqrt hrho_nn]
  have hrhs_nn : 0 ≤ Real.sqrt (hP.c2 / hP.c1) * (Real.sqrt rhoSq) ^ m * ‖r0‖ := by positivity
  rw [← hsqrt_sq] at hnorm_sq
  exact le_of_sq_le_sq hnorm_sq hrhs_nn

/-- Inverse norm bound for the shifted-impedance Schur preconditioner `S_hat = S - (i * σ) • π₂`
    on `ran(sp.pi2)`: `‖S_hat_inv (sp.pi2 x)‖ ≤ (1 / (η + σ)) * ‖sp.pi2 x‖`. -/
theorem shifted_schur_inv_bound {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (S S_hat_inv : H →L[ℂ] H) {η σ : ℝ}
    (hη : 0 < η) (hσ : 0 ≤ σ)
    (himp : ∀ x : H, η * ‖sp.pi2 x‖ ^ 2 ≤ (inner ℂ (S (sp.pi2 x)) (sp.pi2 x)).im)
    (hinv_r : ∀ x : H,
      (S - (Complex.I * (σ : ℂ)) • sp.pi2) (S_hat_inv (sp.pi2 x)) = sp.pi2 x)
    (hinv_ran : ∀ x : H, sp.pi1 (S_hat_inv x) = 0)
    (x : H) :
    ‖S_hat_inv (sp.pi2 x)‖ ≤ (1 / (η + σ)) * ‖sp.pi2 x‖ := by
  let w : H := S_hat_inv (sp.pi2 x)
  have hw_pi1 : sp.pi1 w = 0 := hinv_ran (sp.pi2 x)
  have hw_pi2 : sp.pi2 w = w := by
    have hp := sp.decomp w
    rw [hw_pi1, zero_add] at hp
    exact hp
  have him_w : η * ‖w‖ ^ 2 ≤ (inner ℂ (S w) w).im := by
    simpa [hw_pi2] using himp w
  have ha_ge : η * ‖w‖ ≤ ‖S w‖ := by
    by_cases hw0 : ‖w‖ = 0
    · rw [hw0, mul_zero]; exact norm_nonneg _
    · have hwpos : 0 < ‖w‖ := lt_of_le_of_ne (norm_nonneg w) (Ne.symm hw0)
      have h1 : η * ‖w‖ ^ 2 ≤ ‖S w‖ * ‖w‖ := by
        have hcs := le_trans (le_abs_self _) (le_trans (Complex.abs_im_le_norm _) (norm_inner_le_norm (S w) w))
        exact le_trans him_w hcs
      have h2 : η * ‖w‖ * ‖w‖ ≤ ‖S w‖ * ‖w‖ := by simpa [sq, mul_assoc] using h1
      exact le_of_mul_le_mul_right h2 hwpos
  have hShat_w : (S - (Complex.I * (σ : ℂ)) • sp.pi2) w = S w - (Complex.I * (σ : ℂ)) • w := by
    simp [hw_pi2]
  have hv_eq : S w - (Complex.I * (σ : ℂ)) • w = sp.pi2 x := by
    rw [← hShat_w]
    exact hinv_r x
  have hnorm_sq : ‖sp.pi2 x‖ ^ 2 = ‖S w‖ ^ 2 + σ ^ 2 * ‖w‖ ^ 2 + 2 * σ * (inner ℂ (S w) w).im := by
    rw [← hv_eq, norm_sub_sq (𝕜 := ℂ) (S w) ((Complex.I * (σ : ℂ)) • w)]
    have hcross : (RCLike.re (inner ℂ (S w) ((Complex.I * (σ : ℂ)) • w))) =
        -σ * (inner ℂ (S w) w).im := by
      change (inner ℂ (S w) ((Complex.I * (σ : ℂ)) • w)).re = -σ * (inner ℂ (S w) w).im
      rw [inner_smul_right]
      simp [Complex.mul_re]
    have hsmul : ‖(Complex.I * (σ : ℂ)) • w‖ ^ 2 = σ ^ 2 * ‖w‖ ^ 2 := by
      rw [norm_smul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
        Real.norm_of_nonneg hσ, mul_pow]
    rw [hcross, hsmul]
    ring
  have hη_sq : (η * ‖w‖) ^ 2 ≤ ‖S w‖ ^ 2 :=
    sq_le_sq' (by linarith [mul_nonneg hη.le (norm_nonneg w), norm_nonneg (S w)]) ha_ge
  have h2σ : 2 * σ * (η * ‖w‖ ^ 2) ≤ 2 * σ * (inner ℂ (S w) w).im :=
    mul_le_mul_of_nonneg_left him_w (by linarith)
  have hcomb : ((η + σ) * ‖w‖) ^ 2 ≤ ‖sp.pi2 x‖ ^ 2 := by
    have hid : ((η + σ) * ‖w‖) ^ 2 = (η * ‖w‖) ^ 2 + σ ^ 2 * ‖w‖ ^ 2 + 2 * σ * (η * ‖w‖ ^ 2) := by
      ring
    linarith
  have hlin : (η + σ) * ‖w‖ ≤ ‖sp.pi2 x‖ :=
    le_of_sq_le_sq hcomb (norm_nonneg _)
  have hησ_pos : 0 < η + σ := by linarith
  rw [one_div, inv_mul_eq_div, le_div_iff₀' hησ_pos]
  exact hlin

/-- Sub-threshold multi-mode cross-frequency Schur perturbation:
    if `S = S₀ + E_cross` where `S₀` has uniform impedance margin `η_S > 0`,
    `S_hat = S₀ - (i * σ) • π₂` (`σ ≥ 0`), and cross-mode coupling satisfies
    `‖E_cross (π₂ x)‖ ≤ ε_cross * ‖π₂ x‖` with `0 ≤ ε_cross < η_S`, then
    `Q = S_hat_inv ∘L (S₀ + E_cross)` retains uniform bound `1 + ε_cross / (η_S + σ)` and
    uniform accretivity `(η_S - ε_cross) / (η_S + σ) > 0` on `ran(sp.pi2)`. -/
theorem multimode_shifted_schur_perturbation_coercive {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (S0 E_cross S_hat_inv : H →L[ℂ] H) {ηS ε_cross σ : ℝ}
    (hη : 0 < ηS) (hε_nn : 0 ≤ ε_cross) (hε_lt : ε_cross < ηS) (hσ : 0 ≤ σ)
    (hS0_ran : ∀ x : H, sp.pi1 (S0 x) = 0)
    (hS0_dom : ∀ x : H, S0 (sp.pi1 x) = 0)
    (hE_ran : ∀ x : H, sp.pi1 (E_cross x) = 0)
    (hinv_ran : ∀ x : H, sp.pi1 (S_hat_inv x) = 0)
    (himp : ∀ x : H, ηS * ‖sp.pi2 x‖ ^ 2 ≤ (inner ℂ (S0 (sp.pi2 x)) (sp.pi2 x)).im)
    (hE_bound : ∀ x : H, ‖E_cross (sp.pi2 x)‖ ≤ ε_cross * ‖sp.pi2 x‖)
    (hinv_r : ∀ x : H,
      (S0 - (Complex.I * (σ : ℂ)) • sp.pi2) (S_hat_inv (sp.pi2 x)) = sp.pi2 x)
    (hinv_l : ∀ x : H,
      S_hat_inv ((S0 - (Complex.I * (σ : ℂ)) • sp.pi2) (sp.pi2 x)) = sp.pi2 x) :
    let Q := S_hat_inv.comp (S0 + E_cross)
    let δPert := (ηS - ε_cross) / (ηS + σ)
    let MPert := 1 + ε_cross / (ηS + σ)
    (0 < δPert ∧ δPert ≤ MPert) ∧
    (∀ x : H, sp.pi1 (Q x) = 0) ∧
    (∀ x : H, ‖Q (sp.pi2 x)‖ ≤ MPert * ‖sp.pi2 x‖) ∧
    (∀ x : H, δPert * ‖sp.pi2 x‖ ^ 2 ≤ (inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re) := by
  intro Q δPert MPert
  have hησ_pos : 0 < ηS + σ := by linarith
  have hδ_pos : 0 < δPert := div_pos (sub_pos.mpr hε_lt) hησ_pos
  have hδ_le_M : δPert ≤ MPert := by
    have h1 : (ηS - ε_cross) / (ηS + σ) ≤ 1 := by
      rw [div_le_one hησ_pos]
      linarith
    have h2 : 0 ≤ ε_cross / (ηS + σ) := div_nonneg hε_nn hησ_pos.le
    dsimp [δPert, MPert]
    linarith
  have hQ0 := shifted_impedance_subspace_coercive sp S0 S_hat_inv hη hσ hS0_ran hS0_dom
    himp hinv_r hinv_l
  have hinv_b := shifted_schur_inv_bound sp S0 S_hat_inv hη hσ himp hinv_r hinv_ran
  have hE_pi2 : ∀ x : H, sp.pi2 (E_cross (sp.pi2 x)) = E_cross (sp.pi2 x) := by
    intro x
    have hp := sp.decomp (E_cross (sp.pi2 x))
    rw [hE_ran, zero_add] at hp
    exact hp
  have hQ_split : ∀ x : H, Q (sp.pi2 x) =
      (S_hat_inv.comp S0) (sp.pi2 x) + S_hat_inv (sp.pi2 (E_cross (sp.pi2 x))) := by
    intro x
    change S_hat_inv ((S0 + E_cross) (sp.pi2 x)) =
      S_hat_inv (S0 (sp.pi2 x)) + S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))
    rw [add_apply, map_add, hE_pi2 x]
  have hErr_norm : ∀ x : H,
      ‖S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ ≤ (ε_cross / (ηS + σ)) * ‖sp.pi2 x‖ := by
    intro x
    have h1 : ‖S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ ≤
        (1 / (ηS + σ)) * ‖sp.pi2 (E_cross (sp.pi2 x))‖ := hinv_b (E_cross (sp.pi2 x))
    rw [hE_pi2 x] at h1
    have h2 := mul_le_mul_of_nonneg_left (hE_bound x) (div_nonneg zero_le_one hησ_pos.le)
    calc
      ‖S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ = ‖S_hat_inv (E_cross (sp.pi2 x))‖ := by
        rw [hE_pi2 x]
      _ ≤ (1 / (ηS + σ)) * ‖E_cross (sp.pi2 x)‖ := h1
      _ ≤ (1 / (ηS + σ)) * (ε_cross * ‖sp.pi2 x‖) := h2
      _ = (ε_cross / (ηS + σ)) * ‖sp.pi2 x‖ := by ring
  refine ⟨⟨hδ_pos, hδ_le_M⟩, ?_, ?_, ?_⟩
  · intro x
    exact hinv_ran ((S0 + E_cross) x)
  · intro x
    rw [hQ_split x]
    have htri := norm_add_le ((S_hat_inv.comp S0) (sp.pi2 x)) (S_hat_inv (sp.pi2 (E_cross (sp.pi2 x))))
    have h0 := hQ0.1 x
    have h1 := hErr_norm x
    calc
      ‖(S_hat_inv.comp S0) (sp.pi2 x) + S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ ≤
          ‖(S_hat_inv.comp S0) (sp.pi2 x)‖ + ‖S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ := htri
      _ ≤ ‖sp.pi2 x‖ + (ε_cross / (ηS + σ)) * ‖sp.pi2 x‖ := add_le_add h0 h1
      _ = MPert * ‖sp.pi2 x‖ := by dsimp [MPert]; ring
  · intro x
    rw [hQ_split x, inner_add_left, Complex.add_re]
    have h0 := hQ0.2 x
    have hcs : |(inner ℂ (S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))) (sp.pi2 x)).re| ≤
        (ε_cross / (ηS + σ)) * ‖sp.pi2 x‖ ^ 2 := by
      have h1 : |(inner ℂ (S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))) (sp.pi2 x)).re| ≤
          ‖inner ℂ (S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))) (sp.pi2 x)‖ :=
        Complex.abs_re_le_norm _
      have h2 : ‖inner ℂ (S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))) (sp.pi2 x)‖ ≤
          ‖S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ * ‖sp.pi2 x‖ := norm_inner_le_norm _ _
      have h3 : ‖S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))‖ * ‖sp.pi2 x‖ ≤
          ((ε_cross / (ηS + σ)) * ‖sp.pi2 x‖) * ‖sp.pi2 x‖ :=
        mul_le_mul_of_nonneg_right (hErr_norm x) (norm_nonneg _)
      linarith [sq ‖sp.pi2 x‖]
    have hlow : -((ε_cross / (ηS + σ)) * ‖sp.pi2 x‖ ^ 2) ≤
        (inner ℂ (S_hat_inv (sp.pi2 (E_cross (sp.pi2 x)))) (sp.pi2 x)).re :=
      (abs_le.mp hcs).1
    have hdiff : δPert * ‖sp.pi2 x‖ ^ 2 =
        (ηS / (ηS + σ)) * ‖sp.pi2 x‖ ^ 2 - (ε_cross / (ηS + σ)) * ‖sp.pi2 x‖ ^ 2 := by
      dsimp [δPert]
      ring
    linarith

/-- Two-sided Riesz-weight rotated coercivity for a general `2×2` block operator
    `T x = P₁ (π₁ x) + C (π₂ x) + D (π₁ x) + Q (π₂ x)` arising from an inexact structural
    solve (`P₁ = Â₁₁⁻¹ A₁₁`, leakage `D = Ŝ⁻¹ B₂₁ (I₁ - P₁)`) and perturbed Schur block `Q`:
    whenever `c_coup / √τ + √τ * d_leak < 2 * √(p₁ * δ_S)` (equivalently
    `(c_coup + τ * d_leak)² < 4 * p₁ * δ_S * τ`, which requires `c_coup * d_leak < p₁ * δ_S`
    and restricts `τ` to an open interval `(τ_min, τ_max)` when `d_leak > 0`),
    `T` attains uniform rotated coercivity `δ_eff > 0` and continuity `M_eff` in `R_τ`,
    together with explicit Elman–Starkov GMRES geometric convergence. -/
theorem two_sided_schur_rotated_coercivity {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T P1 C D Q : H →L[ℂ] H) {phase : ℂ} {p1 M1 deltaS MQ c_coup d_leak tau : ℝ}
    (hT : ∀ x : H, T x = P1 (sp.pi1 x) + C (sp.pi2 x) + D (sp.pi1 x) + Q (sp.pi2 x))
    (hP1_ran : ∀ x : H, sp.pi2 (P1 x) = 0)
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (hD_ran : ∀ x : H, sp.pi1 (D x) = 0)
    (hQ_ran : ∀ x : H, sp.pi1 (Q x) = 0)
    (hphase : ‖phase‖ = 1)
    (hp1 : 0 < p1) (hp1M1 : p1 ≤ M1)
    (hδS : 0 < deltaS) (_hδSMQ : deltaS ≤ MQ)
    (hc_nn : 0 ≤ c_coup) (hd_nn : 0 ≤ d_leak) (hτ_pos : 0 < tau)
    (hP1_coer : ∀ x : H, p1 * ‖sp.pi1 x‖ ^ 2 ≤ (phase * inner ℂ (P1 (sp.pi1 x)) (sp.pi1 x)).re)
    (hP1_bound : ∀ x : H, ‖P1 (sp.pi1 x)‖ ≤ M1 * ‖sp.pi1 x‖)
    (hQ_coer : ∀ x : H, deltaS * ‖sp.pi2 x‖ ^ 2 ≤ (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re)
    (hQ_bound : ∀ x : H, ‖Q (sp.pi2 x)‖ ≤ MQ * ‖sp.pi2 x‖)
    (hC_bound : ∀ x : H, ‖C (sp.pi2 x)‖ ≤ c_coup * ‖sp.pi2 x‖)
    (hD_bound : ∀ x : H, ‖D (sp.pi1 x)‖ ≤ d_leak * ‖sp.pi1 x‖)
    (hτ_window : c_coup / Real.sqrt tau + Real.sqrt tau * d_leak < 2 * Real.sqrt (p1 * deltaS)) :
    let R := weightedRieszMap sp tau
    let cComb := c_coup / Real.sqrt tau + Real.sqrt tau * d_leak
    let deltaEff := (p1 + deltaS - Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2)) / 2
    let MEff := max M1 MQ + cComb
    let alpha : ℂ := starRingEnd ℂ phase * ((deltaEff / MEff ^ 2 : ℝ) : ℂ)
    let K : H →L[ℂ] H := ContinuousLinearMap.id ℂ H - alpha • T
    (0 < deltaEff ∧ deltaEff ≤ MEff) ∧
    (∀ x : H, deltaEff * (inner ℂ (R x) x).re ≤ (phase * inner ℂ (R (T x)) x).re) ∧
    (¬ inPrecondFOV R (R.comp T) 0) ∧
    (∀ x y : H, ‖inner ℂ (R (T x)) y‖ ≤
      MEff * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re) ∧
    (∀ (m : ℕ) (r0 : H),
      ‖(K^[m]) r0‖ ≤
        Real.sqrt (max 1 tau / min 1 tau) * (Real.sqrt (1 - deltaEff ^ 2 / MEff ^ 2)) ^ m * ‖r0‖) := by
  intro R cComb deltaEff MEff alpha K
  have hsqrt_τ_pos : 0 < Real.sqrt tau := Real.sqrt_pos.mpr hτ_pos
  have hcComb_nn : 0 ≤ cComb := by positivity
  have hcomb_sq_lt : cComb ^ 2 < 4 * p1 * deltaS := by
    have hsq : cComb ^ 2 < (2 * Real.sqrt (p1 * deltaS)) ^ 2 :=
      sq_lt_sq' (by linarith [Real.sqrt_nonneg (p1 * deltaS), hcComb_nn]) hτ_window
    have h4 : (2 * Real.sqrt (p1 * deltaS)) ^ 2 = 4 * p1 * deltaS := by
      rw [mul_pow, Real.sq_sqrt (mul_nonneg hp1.le hδS.le)]
      ring
    linarith
  have hrad_nn : 0 ≤ (p1 - deltaS) ^ 2 + cComb ^ 2 := by positivity
  have hrad_lt : (p1 - deltaS) ^ 2 + cComb ^ 2 < (p1 + deltaS) ^ 2 := by linarith
  have hsqrt_lt : Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2) < p1 + deltaS := by
    rw [Real.sqrt_lt' (by linarith)]
    exact hrad_lt
  have hδEff_pos : 0 < deltaEff := by dsimp [deltaEff]; linarith
  have hδEff_le_p1 : deltaEff ≤ p1 := by
    dsimp [deltaEff]
    have h1 : |deltaS - p1| ≤ Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs]
      apply Real.sqrt_le_sqrt
      have hsq : (deltaS - p1) ^ 2 = (p1 - deltaS) ^ 2 := by ring
      linarith [sq_nonneg cComb]
    have h2 : deltaS - p1 ≤ Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2) := le_trans (le_abs_self _) h1
    linarith
  have hδEff_le_δS : deltaEff ≤ deltaS := by
    dsimp [deltaEff]
    have h1 : |p1 - deltaS| ≤ Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt (by linarith [sq_nonneg cComb])
    have h2 : p1 - deltaS ≤ Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2) := le_trans (le_abs_self _) h1
    linarith
  have hδEff_le_MEff : deltaEff ≤ MEff := by
    dsimp [MEff]
    have h1 : p1 ≤ max M1 MQ := le_trans hp1M1 (le_max_left _ _)
    linarith
  have hquad_eq : (p1 - deltaEff) * (deltaS - deltaEff) = cComb ^ 2 / 4 := by
    dsimp [deltaEff]
    have hsq : Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2) ^ 2 = (p1 - deltaS) ^ 2 + cComb ^ 2 :=
      Real.sq_sqrt hrad_nn
    set s := Real.sqrt ((p1 - deltaS) ^ 2 + cComb ^ 2)
    have hid : (p1 - (p1 + deltaS - s) / 2) * (deltaS - (p1 + deltaS - s) / 2) =
        (s ^ 2 - (p1 - deltaS) ^ 2) / 4 := by ring
    rw [hid, hsq]
    ring
  have hcComb_mul : cComb * Real.sqrt tau = c_coup + tau * d_leak := by
    dsimp [cComb]
    have hsq : Real.sqrt tau * Real.sqrt tau = tau := Real.mul_self_sqrt hτ_pos.le
    calc
      (c_coup / Real.sqrt tau + Real.sqrt tau * d_leak) * Real.sqrt tau =
          (c_coup / Real.sqrt tau) * Real.sqrt tau + (Real.sqrt tau * Real.sqrt tau) * d_leak := by ring
      _ = c_coup + tau * d_leak := by rw [div_mul_cancel₀ _ hsqrt_τ_pos.ne', hsq]
  have hcComb_sq_tau : cComb ^ 2 * tau = (c_coup + tau * d_leak) ^ 2 := by
    calc
      cComb ^ 2 * tau = (cComb * Real.sqrt tau) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hτ_pos.le]
      _ = (c_coup + tau * d_leak) ^ 2 := by rw [hcComb_mul]
  have hinner_RT : ∀ x y : H,
      inner ℂ (R (T x)) y =
        inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y) +
        inner ℂ (C (sp.pi2 x)) (sp.pi1 y) +
        (tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 y) +
        (tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y) := by
    intro x y
    have hP1_1 : sp.pi1 (P1 (sp.pi1 x)) = P1 (sp.pi1 x) := by
      have hp := sp.decomp (P1 (sp.pi1 x))
      rw [hP1_ran, add_zero] at hp
      exact hp
    have hC_1 : sp.pi1 (C (sp.pi2 x)) = C (sp.pi2 x) := by
      have hp := sp.decomp (C (sp.pi2 x))
      rw [hC_ran, add_zero] at hp
      exact hp
    have hD_2 : sp.pi2 (D (sp.pi1 x)) = D (sp.pi1 x) := by
      have hp := sp.decomp (D (sp.pi1 x))
      rw [hD_ran, zero_add] at hp
      exact hp
    have hQ_2 : sp.pi2 (Q (sp.pi2 x)) = Q (sp.pi2 x) := by
      have hp := sp.decomp (Q (sp.pi2 x))
      rw [hQ_ran, zero_add] at hp
      exact hp
    have h1 : sp.pi1 (T x) = P1 (sp.pi1 x) + C (sp.pi2 x) := by
      rw [hT x, map_add, map_add, map_add, hP1_1, hC_1, hD_ran, hQ_ran, add_zero, add_zero]
    have h2 : sp.pi2 (T x) = D (sp.pi1 x) + Q (sp.pi2 x) := by
      rw [hT x, map_add, map_add, map_add, hP1_ran, hC_ran, hD_2, hQ_2, zero_add, zero_add]
    dsimp [R]
    rw [weightedRieszMap_inner, h1, h2, inner_add_left, inner_add_left, mul_add]
    ring
  have hcoer : ∀ x : H, deltaEff * (inner ℂ (R x) x).re ≤ (phase * inner ℂ (R (T x)) x).re := by
    intro x
    rw [weightedRieszMap_self_re, hinner_RT x x]
    have hsplit_re : (phase * (inner ℂ (P1 (sp.pi1 x)) (sp.pi1 x) +
        inner ℂ (C (sp.pi2 x)) (sp.pi1 x) +
        (tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 x) +
        (tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x))).re =
        (phase * inner ℂ (P1 (sp.pi1 x)) (sp.pi1 x)).re +
        (phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re +
        tau * (phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)).re +
        tau * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re := by
      have htau_D : (phase * ((tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 x))).re =
          tau * (phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)).re := by
        have hr : phase * ((tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)) =
            (tau : ℂ) * (phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)) := by ring
        rw [hr]; simp [Complex.mul_re]
      have htau_Q : (phase * ((tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x))).re =
          tau * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re := by
        have hr : phase * ((tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)) =
            (tau : ℂ) * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)) := by ring
        rw [hr]; simp [Complex.mul_re]
      rw [mul_add, mul_add, mul_add, Complex.add_re, Complex.add_re, Complex.add_re, htau_D, htau_Q]
    rw [hsplit_re]
    have hC_abs : |(phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re| ≤
        c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ := by
      have h1 := Complex.abs_re_le_norm (phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x))
      have h2 : ‖phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)‖ = ‖inner ℂ (C (sp.pi2 x)) (sp.pi1 x)‖ := by
        rw [norm_mul, hphase, one_mul]
      have h3 := norm_inner_le_norm (𝕜 := ℂ) (C (sp.pi2 x)) (sp.pi1 x)
      have h4 := mul_le_mul_of_nonneg_right (hC_bound x) (norm_nonneg (sp.pi1 x))
      linarith
    have hD_abs : |(phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)).re| ≤
        d_leak * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ := by
      have h1 := Complex.abs_re_le_norm (phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x))
      have h2 : ‖phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)‖ = ‖inner ℂ (D (sp.pi1 x)) (sp.pi2 x)‖ := by
        rw [norm_mul, hphase, one_mul]
      have h3 := norm_inner_le_norm (𝕜 := ℂ) (D (sp.pi1 x)) (sp.pi2 x)
      have h4 := mul_le_mul_of_nonneg_right (hD_bound x) (norm_nonneg (sp.pi2 x))
      linarith
    have hC_low : -(c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) ≤
        (phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re := (abs_le.mp hC_abs).1
    have hD_low : -(tau * d_leak * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) ≤
        tau * (phase * inner ℂ (D (sp.pi1 x)) (sp.pi2 x)).re := by
      have h1 := mul_le_mul_of_nonneg_left (abs_le.mp hD_abs).1 hτ_pos.le
      linarith
    have hP1_term := hP1_coer x
    have hQ_term : tau * deltaS * ‖sp.pi2 x‖ ^ 2 ≤
        tau * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re := by
      have h1 := mul_le_mul_of_nonneg_left (hQ_coer x) hτ_pos.le
      linarith
    have hp_sub : 0 ≤ p1 - deltaEff := sub_nonneg.mpr hδEff_le_p1
    have hS_sub : 0 ≤ deltaS - deltaEff := sub_nonneg.mpr hδEff_le_δS
    have hform_nn : 0 ≤ (p1 - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
        tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 -
        (c_coup + tau * d_leak) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ := by
      by_cases hpe : p1 - deltaEff = 0
      · rw [hpe] at hquad_eq
        have hcz : cComb ^ 2 / 4 = 0 := by linarith
        have hc0 : cComb = 0 := sq_eq_zero_iff.mp (by linarith)
        have hcomb0 : c_coup + tau * d_leak = 0 := by
          rw [← hcComb_mul, hc0, zero_mul]
        rw [hpe, hcomb0]
        have hterm : 0 ≤ tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 :=
          mul_nonneg (mul_nonneg hτ_pos.le hS_sub) (sq_nonneg _)
        linarith
      · have hpe_pos : 0 < p1 - deltaEff := lt_of_le_of_ne hp_sub (Ne.symm hpe)
        have htau_q : (p1 - deltaEff) * (tau * (deltaS - deltaEff)) =
            (c_coup + tau * d_leak) ^ 2 / 4 := by
          calc
            (p1 - deltaEff) * (tau * (deltaS - deltaEff)) =
                tau * ((p1 - deltaEff) * (deltaS - deltaEff)) := by ring
            _ = tau * (cComb ^ 2 / 4) := by rw [hquad_eq]
            _ = (cComb ^ 2 * tau) / 4 := by ring
            _ = (c_coup + tau * d_leak) ^ 2 / 4 := by rw [hcComb_sq_tau]
        have hmul_id : (p1 - deltaEff) *
            ((p1 - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
              tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 -
              (c_coup + tau * d_leak) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) =
            ((p1 - deltaEff) * ‖sp.pi1 x‖ - ((c_coup + tau * d_leak) / 2) * ‖sp.pi2 x‖) ^ 2 := by
          calc
            (p1 - deltaEff) *
                ((p1 - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
                  tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 -
                  (c_coup + tau * d_leak) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) =
                (p1 - deltaEff) ^ 2 * ‖sp.pi1 x‖ ^ 2 -
                  (c_coup + tau * d_leak) * (p1 - deltaEff) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ +
                  ((p1 - deltaEff) * (tau * (deltaS - deltaEff))) * ‖sp.pi2 x‖ ^ 2 := by ring
            _ = (p1 - deltaEff) ^ 2 * ‖sp.pi1 x‖ ^ 2 -
                  (c_coup + tau * d_leak) * (p1 - deltaEff) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ +
                  ((c_coup + tau * d_leak) ^ 2 / 4) * ‖sp.pi2 x‖ ^ 2 := by rw [htau_q]
            _ = ((p1 - deltaEff) * ‖sp.pi1 x‖ -
                  ((c_coup + tau * d_leak) / 2) * ‖sp.pi2 x‖) ^ 2 := by ring
        have hprod_nn : 0 ≤ (p1 - deltaEff) *
            ((p1 - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
              tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 -
              (c_coup + tau * d_leak) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) := by
          rw [hmul_id]; exact sq_nonneg _
        exact nonneg_of_mul_nonneg_right hprod_nn hpe_pos
    linarith
  have hcont_R : ∀ x y : H, ‖inner ℂ (R (T x)) y‖ ≤
      MEff * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re := by
    intro x y
    rw [hinner_RT x y, weightedRieszMap_self_re, weightedRieszMap_self_re]
    set ax := ‖sp.pi1 x‖
    set bx := Real.sqrt tau * ‖sp.pi2 x‖
    set ay := ‖sp.pi1 y‖
    set by_ := Real.sqrt tau * ‖sp.pi2 y‖
    have hax_nn : 0 ≤ ax := norm_nonneg _
    have hbx_nn : 0 ≤ bx := mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
    have hay_nn : 0 ≤ ay := norm_nonneg _
    have hby_nn : 0 ≤ by_ := mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
    have hnx_eq : ‖sp.pi1 x‖ ^ 2 + tau * ‖sp.pi2 x‖ ^ 2 = ax ^ 2 + bx ^ 2 := by
      dsimp [ax, bx]; rw [mul_pow, Real.sq_sqrt hτ_pos.le]
    have hny_eq : ‖sp.pi1 y‖ ^ 2 + tau * ‖sp.pi2 y‖ ^ 2 = ay ^ 2 + by_ ^ 2 := by
      dsimp [ay, by_]; rw [mul_pow, Real.sq_sqrt hτ_pos.le]
    have hax_le : ax ≤ Real.sqrt (ax ^ 2 + bx ^ 2) := by
      conv_lhs => rw [← Real.sqrt_sq hax_nn]
      exact Real.sqrt_le_sqrt (by linarith [sq_nonneg bx])
    have hbx_le : bx ≤ Real.sqrt (ax ^ 2 + bx ^ 2) := by
      conv_lhs => rw [← Real.sqrt_sq hbx_nn]
      exact Real.sqrt_le_sqrt (by linarith [sq_nonneg ax])
    have hay_le : ay ≤ Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      conv_lhs => rw [← Real.sqrt_sq hay_nn]
      exact Real.sqrt_le_sqrt (by linarith [sq_nonneg by_])
    have hby_le : by_ ≤ Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      conv_lhs => rw [← Real.sqrt_sq hby_nn]
      exact Real.sqrt_le_sqrt (by linarith [sq_nonneg ay])
    have hcs_diag : ax * ay + bx * by_ ≤ Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      have hsq : (ax * ay + bx * by_) ^ 2 ≤ (ax ^ 2 + bx ^ 2) * (ay ^ 2 + by_ ^ 2) := by
        have hdiff : (ax ^ 2 + bx ^ 2) * (ay ^ 2 + by_ ^ 2) - (ax * ay + bx * by_) ^ 2 =
            (ax * by_ - bx * ay) ^ 2 := by ring
        nlinarith [sq_nonneg (ax * by_ - bx * ay)]
      have hprod_sq : (Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2)) ^ 2 =
          (ax ^ 2 + bx ^ 2) * (ay ^ 2 + by_ ^ 2) := by
        rw [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
      rw [← hprod_sq] at hsq
      exact le_of_sq_le_sq hsq (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    have ht1 : ‖inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y)‖ ≤ M1 * (ax * ay) := by
      calc
        ‖inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y)‖ ≤ ‖P1 (sp.pi1 x)‖ * ‖sp.pi1 y‖ :=
          norm_inner_le_norm (𝕜 := ℂ) _ _
        _ ≤ (M1 * ax) * ay := mul_le_mul_of_nonneg_right (hP1_bound x) hay_nn
        _ = M1 * (ax * ay) := by ring
    have ht2 : ‖inner ℂ (C (sp.pi2 x)) (sp.pi1 y)‖ ≤ (c_coup / Real.sqrt tau) * (bx * ay) := by
      have hC_bx : ‖C (sp.pi2 x)‖ ≤ (c_coup / Real.sqrt tau) * bx := by
        have heq : (c_coup / Real.sqrt tau) * bx = c_coup * ‖sp.pi2 x‖ := by
          dsimp [bx]
          calc
            (c_coup / Real.sqrt tau) * (Real.sqrt tau * ‖sp.pi2 x‖) =
                ((c_coup / Real.sqrt tau) * Real.sqrt tau) * ‖sp.pi2 x‖ := by ring
            _ = c_coup * ‖sp.pi2 x‖ := by rw [div_mul_cancel₀ _ hsqrt_τ_pos.ne']
        rw [heq]; exact hC_bound x
      calc
        ‖inner ℂ (C (sp.pi2 x)) (sp.pi1 y)‖ ≤ ‖C (sp.pi2 x)‖ * ‖sp.pi1 y‖ :=
          norm_inner_le_norm (𝕜 := ℂ) _ _
        _ ≤ ((c_coup / Real.sqrt tau) * bx) * ay := mul_le_mul_of_nonneg_right hC_bx hay_nn
        _ = (c_coup / Real.sqrt tau) * (bx * ay) := by ring
    have ht3 : ‖(tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 y)‖ ≤
        (Real.sqrt tau * d_leak) * (ax * by_) := by
      rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hτ_pos.le]
      have h1 : tau * ‖inner ℂ (D (sp.pi1 x)) (sp.pi2 y)‖ ≤
          tau * (‖D (sp.pi1 x)‖ * ‖sp.pi2 y‖) :=
        mul_le_mul_of_nonneg_left (norm_inner_le_norm (𝕜 := ℂ) _ _) hτ_pos.le
      have h2 : tau * (‖D (sp.pi1 x)‖ * ‖sp.pi2 y‖) ≤ tau * ((d_leak * ax) * ‖sp.pi2 y‖) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hD_bound x) (norm_nonneg _)) hτ_pos.le
      have hid : tau * ((d_leak * ax) * ‖sp.pi2 y‖) = (Real.sqrt tau * d_leak) * (ax * by_) := by
        dsimp [by_]
        have hsq : Real.sqrt tau * Real.sqrt tau = tau := Real.mul_self_sqrt hτ_pos.le
        calc
          tau * ((d_leak * ax) * ‖sp.pi2 y‖) =
              (Real.sqrt tau * Real.sqrt tau) * ((d_leak * ax) * ‖sp.pi2 y‖) := by rw [hsq]
          _ = (Real.sqrt tau * d_leak) * (ax * (Real.sqrt tau * ‖sp.pi2 y‖)) := by ring
      linarith
    have ht4 : ‖(tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y)‖ ≤ MQ * (bx * by_) := by
      rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hτ_pos.le]
      have h1 : tau * ‖inner ℂ (Q (sp.pi2 x)) (sp.pi2 y)‖ ≤
          tau * (‖Q (sp.pi2 x)‖ * ‖sp.pi2 y‖) :=
        mul_le_mul_of_nonneg_left (norm_inner_le_norm (𝕜 := ℂ) _ _) hτ_pos.le
      have h2 : tau * (‖Q (sp.pi2 x)‖ * ‖sp.pi2 y‖) ≤
          tau * ((MQ * ‖sp.pi2 x‖) * ‖sp.pi2 y‖) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hQ_bound x) (norm_nonneg _)) hτ_pos.le
      have hid : tau * ((MQ * ‖sp.pi2 x‖) * ‖sp.pi2 y‖) = MQ * (bx * by_) := by
        dsimp [bx, by_]
        have hsq : Real.sqrt tau * Real.sqrt tau = tau := Real.mul_self_sqrt hτ_pos.le
        calc
          tau * ((MQ * ‖sp.pi2 x‖) * ‖sp.pi2 y‖) =
              (Real.sqrt tau * Real.sqrt tau) * ((MQ * ‖sp.pi2 x‖) * ‖sp.pi2 y‖) := by rw [hsq]
          _ = MQ * ((Real.sqrt tau * ‖sp.pi2 x‖) * (Real.sqrt tau * ‖sp.pi2 y‖)) := by ring
      linarith
    have htri : ‖inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y) +
        inner ℂ (C (sp.pi2 x)) (sp.pi1 y) +
        (tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 y) +
        (tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y)‖ ≤
        M1 * (ax * ay) + (c_coup / Real.sqrt tau) * (bx * ay) +
        (Real.sqrt tau * d_leak) * (ax * by_) + MQ * (bx * by_) := by
      have htri1 := norm_add_le
        (inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y) + inner ℂ (C (sp.pi2 x)) (sp.pi1 y) +
          (tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 y))
        ((tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y))
      have htri2 := norm_add_le
        (inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y) + inner ℂ (C (sp.pi2 x)) (sp.pi1 y))
        ((tau : ℂ) * inner ℂ (D (sp.pi1 x)) (sp.pi2 y))
      have htri3 := norm_add_le
        (inner ℂ (P1 (sp.pi1 x)) (sp.pi1 y))
        (inner ℂ (C (sp.pi2 x)) (sp.pi1 y))
      linarith
    have hdiag_le : M1 * (ax * ay) + MQ * (bx * by_) ≤
        max M1 MQ * (Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2)) := by
      have h1 : M1 * (ax * ay) ≤ max M1 MQ * (ax * ay) :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) (mul_nonneg hax_nn hay_nn)
      have h2 : MQ * (bx * by_) ≤ max M1 MQ * (bx * by_) :=
        mul_le_mul_of_nonneg_right (le_max_right _ _) (mul_nonneg hbx_nn hby_nn)
      have hmax_nn : 0 ≤ max M1 MQ := le_trans (le_trans hp1.le hp1M1) (le_max_left _ _)
      have h3 := mul_le_mul_of_nonneg_left hcs_diag hmax_nn
      linarith
    have hbx_ay : bx * ay ≤ Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) :=
      mul_le_mul hbx_le hay_le hay_nn (Real.sqrt_nonneg _)
    have hax_by : ax * by_ ≤ Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) :=
      mul_le_mul hax_le hby_le hby_nn (Real.sqrt_nonneg _)
    have hc1_le : (c_coup / Real.sqrt tau) * (bx * ay) ≤
        (c_coup / Real.sqrt tau) * (Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2)) :=
      mul_le_mul_of_nonneg_left hbx_ay (div_nonneg hc_nn (Real.sqrt_nonneg _))
    have hc2_le : (Real.sqrt tau * d_leak) * (ax * by_) ≤
        (Real.sqrt tau * d_leak) * (Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2)) :=
      mul_le_mul_of_nonneg_left hax_by (mul_nonneg (Real.sqrt_nonneg _) hd_nn)
    rw [hnx_eq, hny_eq]
    have hsum : M1 * (ax * ay) + (c_coup / Real.sqrt tau) * (bx * ay) +
        (Real.sqrt tau * d_leak) * (ax * by_) + MQ * (bx * by_) ≤
        MEff * Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      dsimp [MEff, cComb]
      linarith
    exact le_trans htri hsum
  let hP_equiv : ComplexRieszEquivalence R := {
    c1 := min 1 tau
    c2 := max 1 tau
    c1Pos := lt_min zero_lt_one hτ_pos
    c1LeC2 := le_trans (min_le_left _ _) (le_max_left _ _)
    realDiag := fun x => by
      dsimp [R]
      rw [weightedRieszMap_inner]
      have h1 : (inner ℂ (sp.pi1 x) (sp.pi1 x)).im = 0 := by
        simpa using inner_self_im (𝕜 := ℂ) (sp.pi1 x)
      have h2 : (inner ℂ (sp.pi2 x) (sp.pi2 x)).im = 0 := by
        simpa using inner_self_im (𝕜 := ℂ) (sp.pi2 x)
      rw [Complex.add_im, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, h1, h2]
      ring
    lowerBound := fun x => by
      dsimp [R]
      rw [weightedRieszMap_self_re, sp.norm_sq_split x]
      have h1 : min 1 tau * ‖sp.pi1 x‖ ^ 2 ≤ 1 * ‖sp.pi1 x‖ ^ 2 :=
        mul_le_mul_of_nonneg_right (min_le_left _ _) (sq_nonneg _)
      have h2 : min 1 tau * ‖sp.pi2 x‖ ^ 2 ≤ tau * ‖sp.pi2 x‖ ^ 2 :=
        mul_le_mul_of_nonneg_right (min_le_right _ _) (sq_nonneg _)
      linarith
    upperBound := fun x => by
      dsimp [R]
      rw [weightedRieszMap_self_re, sp.norm_sq_split x]
      have h1 : 1 * ‖sp.pi1 x‖ ^ 2 ≤ max 1 tau * ‖sp.pi1 x‖ ^ 2 :=
        mul_le_mul_of_nonneg_right (le_max_left _ _) (sq_nonneg _)
      have h2 : tau * ‖sp.pi2 x‖ ^ 2 ≤ max 1 tau * ‖sp.pi2 x‖ ^ 2 :=
        mul_le_mul_of_nonneg_right (le_max_right _ _) (sq_nonneg _)
      linarith
  }
  have hR_sym : ∀ x y : H, inner ℂ (R x) y = inner ℂ x (R y) :=
    fun x y => weightedRieszMap_hermitian sp tau x y
  have hnofov : ¬ inPrecondFOV R (R.comp T) 0 := by
    rintro ⟨x, hx, hzero⟩
    have hPrePos : 0 < (inner ℂ (R x) x).re := (riesz_inner_pos_of_ne_zero hP_equiv hx).1
    have hRay0 : inner ℂ (R (T x)) x = 0 := by
      have hne : inner ℂ (R x) x ≠ 0 := (riesz_inner_pos_of_ne_zero hP_equiv hx).2
      have hdiv : inner ℂ (R (T x)) x / inner ℂ (R x) x = 0 := by
        simpa [precondRayleighP, ContinuousLinearMap.comp_apply] using hzero
      exact (div_eq_zero_iff.mp hdiv).resolve_right hne
    have hcoer_x := hcoer x
    rw [hRay0, mul_zero, Complex.zero_re] at hcoer_x
    have hpos : 0 < deltaEff * (inner ℂ (R x) x).re := mul_pos hδEff_pos hPrePos
    linarith
  have hgmres := elman_starkov_gmres_power_bound R T hP_equiv hR_sym hphase hδEff_pos hδEff_le_MEff
    hcoer hcont_R
  refine ⟨⟨hδEff_pos, hδEff_le_MEff⟩, hcoer, hnofov, hcont_R, ?_⟩
  intro m r0
  exact (hgmres.2 m r0).2

/-- Continuum-bridge family encoding a mesh-indexed sequence of coupled 3D vibroacoustic FSI
    discretizations `{H_i}` with uniform Sobolev/trace Riesz constants `(p1, M1, ηS, ε_cross,
    σ, c_coup, d_leak, τ)` independent of mesh size parameter `i : ι`. -/
structure MeshFsiFamily (ι : Type*) where
  H : ι → Type*
  [normGrp : ∀ i : ι, NormedAddCommGroup (H i)]
  [innerSp : ∀ i : ι, InnerProductSpace ℂ (H i)]
  sp : ∀ i : ι, OrthogonalBlockSplit (H i)
  T : ∀ i : ι, H i →L[ℂ] H i
  P1 : ∀ i : ι, H i →L[ℂ] H i
  C : ∀ i : ι, H i →L[ℂ] H i
  D : ∀ i : ι, H i →L[ℂ] H i
  S0 : ∀ i : ι, H i →L[ℂ] H i
  E_cross : ∀ i : ι, H i →L[ℂ] H i
  S_hat_inv : ∀ i : ι, H i →L[ℂ] H i
  phase : ℂ
  p1 : ℝ
  M1 : ℝ
  etaS : ℝ
  epsCross : ℝ
  sigma : ℝ
  cCoup : ℝ
  dLeak : ℝ
  tau : ℝ
  phaseUnit : ‖phase‖ = 1
  phaseRePos : 0 < phase.re
  p1Pos : 0 < p1
  p1LeM1 : p1 ≤ M1
  etaSPos : 0 < etaS
  epsCrossNn : 0 ≤ epsCross
  epsCrossLt : epsCross < etaS
  sigmaNn : 0 ≤ sigma
  cCoupNn : 0 ≤ cCoup
  dLeakNn : 0 ≤ dLeak
  tauPos : 0 < tau
  blockDecomp : ∀ (i : ι) (x : H i),
    T i x = P1 i ((sp i).pi1 x) + C i ((sp i).pi2 x) + D i ((sp i).pi1 x) +
      ((S_hat_inv i).comp (S0 i + E_cross i)) ((sp i).pi2 x)
  P1_ran : ∀ (i : ι) (x : H i), (sp i).pi2 (P1 i x) = 0
  C_ran : ∀ (i : ι) (x : H i), (sp i).pi2 (C i x) = 0
  D_ran : ∀ (i : ι) (x : H i), (sp i).pi1 (D i x) = 0
  S0_ran : ∀ (i : ι) (x : H i), (sp i).pi1 (S0 i x) = 0
  S0_dom : ∀ (i : ι) (x : H i), S0 i ((sp i).pi1 x) = 0
  E_ran : ∀ (i : ι) (x : H i), (sp i).pi1 (E_cross i x) = 0
  S_hat_inv_ran : ∀ (i : ι) (x : H i), (sp i).pi1 (S_hat_inv i x) = 0
  P1_coer : ∀ (i : ι) (x : H i),
    p1 * ‖(sp i).pi1 x‖ ^ 2 ≤ (phase * inner ℂ (P1 i ((sp i).pi1 x)) ((sp i).pi1 x)).re
  P1_bound : ∀ (i : ι) (x : H i), ‖P1 i ((sp i).pi1 x)‖ ≤ M1 * ‖(sp i).pi1 x‖
  S0_imp : ∀ (i : ι) (x : H i),
    etaS * ‖(sp i).pi2 x‖ ^ 2 ≤ (inner ℂ (S0 i ((sp i).pi2 x)) ((sp i).pi2 x)).im
  E_bound : ∀ (i : ι) (x : H i), ‖E_cross i ((sp i).pi2 x)‖ ≤ epsCross * ‖(sp i).pi2 x‖
  S_hat_inv_r : ∀ (i : ι) (x : H i),
    (S0 i - (Complex.I * (sigma : ℂ)) • (sp i).pi2) (S_hat_inv i ((sp i).pi2 x)) = (sp i).pi2 x
  S_hat_inv_l : ∀ (i : ι) (x : H i),
    S_hat_inv i ((S0 i - (Complex.I * (sigma : ℂ)) • (sp i).pi2) ((sp i).pi2 x)) = (sp i).pi2 x
  C_bound : ∀ (i : ι) (x : H i), ‖C i ((sp i).pi2 x)‖ ≤ cCoup * ‖(sp i).pi2 x‖
  D_bound : ∀ (i : ι) (x : H i), ‖D i ((sp i).pi1 x)‖ ≤ dLeak * ‖(sp i).pi1 x‖
  tauWindow : cCoup / Real.sqrt tau + Real.sqrt tau * dLeak <
    2 * Real.sqrt (p1 * (phase.re * ((etaS - epsCross) / (etaS + sigma))))

attribute [instance] MeshFsiFamily.normGrp MeshFsiFamily.innerSp

/-- `L-FA5-008` Constructive Mesh-Size-Independent GMRES Theorem:
    for any mesh-indexed family `F : MeshFsiFamily ι` of multi-mode shifted-Schur preconditioned
    coupled FSI systems whose Riesz-metric constants are uniform across `ι`, there exist
    mesh-independent constants `δ_eff > 0`, `M_eff ≥ δ_eff`, and `ρ = √(1 - δ_eff² / M_eff²) < 1`
    such that on EVERY mesh `i : ι`, `0 ∉ W_{R_τ}(T_i)` and the degree-`m` residual polynomial
    attains geometric decay `‖r_m‖ ≤ √(max 1 τ / min 1 τ) * ρ^m * ‖r_0‖` independent of `i`. -/
theorem multimode_fsi_mesh_independent_gmres {ι : Type*} (F : MeshFsiFamily ι)
    (hphase_real : ∀ (i : ι) (x : F.H i),
      F.phase.re * ((F.etaS - F.epsCross) / (F.etaS + F.sigma)) * ‖(F.sp i).pi2 x‖ ^ 2 ≤
        (F.phase * inner ℂ
          (((F.S_hat_inv i).comp (F.S0 i + F.E_cross i)) ((F.sp i).pi2 x))
          ((F.sp i).pi2 x)).re) :
    let deltaS := F.phase.re * ((F.etaS - F.epsCross) / (F.etaS + F.sigma))
    let MQ := 1 + F.epsCross / (F.etaS + F.sigma)
    let cComb := F.cCoup / Real.sqrt F.tau + Real.sqrt F.tau * F.dLeak
    let deltaEff := (F.p1 + deltaS - Real.sqrt ((F.p1 - deltaS) ^ 2 + cComb ^ 2)) / 2
    let MEff := max F.M1 MQ + cComb
    let rho := Real.sqrt (1 - deltaEff ^ 2 / MEff ^ 2)
    (0 < deltaEff ∧ deltaEff ≤ MEff ∧ 0 ≤ rho ∧ rho < 1) ∧
    (∀ i : ι,
      let R := weightedRieszMap (F.sp i) F.tau
      let alpha : ℂ := starRingEnd ℂ F.phase * ((deltaEff / MEff ^ 2 : ℝ) : ℂ)
      let K : F.H i →L[ℂ] F.H i := ContinuousLinearMap.id ℂ (F.H i) - alpha • F.T i
      (¬ inPrecondFOV R (R.comp (F.T i)) 0) ∧
      (∀ (m : ℕ) (r0 : F.H i),
        ‖(K^[m]) r0‖ ≤ Real.sqrt (max 1 F.tau / min 1 F.tau) * rho ^ m * ‖r0‖)) := by
  intro deltaS MQ cComb deltaEff MEff rho
  have hησ_pos : 0 < F.etaS + F.sigma := by linarith [F.etaSPos, F.sigmaNn]
  have hδS_base : 0 < (F.etaS - F.epsCross) / (F.etaS + F.sigma) :=
    div_pos (sub_pos.mpr F.epsCrossLt) hησ_pos
  have hδS_pos : 0 < deltaS := mul_pos F.phaseRePos hδS_base
  have hphase_le_one : F.phase.re ≤ 1 := by
    have h1 := Complex.re_le_norm F.phase
    linarith [F.phaseUnit]
  have hδS_le_MQ : deltaS ≤ MQ := by
    have h1 : (F.etaS - F.epsCross) / (F.etaS + F.sigma) ≤ 1 := by
      rw [div_le_one hησ_pos]
      linarith [F.sigmaNn, F.epsCrossNn]
    have h2 : deltaS ≤ 1 := by
      dsimp [deltaS]
      nlinarith [F.phaseRePos, hphase_le_one, hδS_base]
    have h3 : 0 ≤ F.epsCross / (F.etaS + F.sigma) := div_nonneg F.epsCrossNn hησ_pos.le
    dsimp [MQ]
    linarith
  have hsample : ∀ i : ι,
      (0 < deltaEff ∧ deltaEff ≤ MEff) ∧
      (¬ inPrecondFOV (weightedRieszMap (F.sp i) F.tau)
        ((weightedRieszMap (F.sp i) F.tau).comp (F.T i)) 0) ∧
      (∀ (m : ℕ) (r0 : F.H i),
        ‖((ContinuousLinearMap.id ℂ (F.H i) -
          (starRingEnd ℂ F.phase * ((deltaEff / MEff ^ 2 : ℝ) : ℂ)) • F.T i)^[m]) r0‖ ≤
          Real.sqrt (max 1 F.tau / min 1 F.tau) *
            (Real.sqrt (1 - deltaEff ^ 2 / MEff ^ 2)) ^ m * ‖r0‖) := by
    intro i
    have hpert := multimode_shifted_schur_perturbation_coercive (F.sp i) (F.S0 i) (F.E_cross i)
      (F.S_hat_inv i) F.etaSPos F.epsCrossNn F.epsCrossLt F.sigmaNn
      (F.S0_ran i) (F.S0_dom i) (F.E_ran i) (F.S_hat_inv_ran i)
      (F.S0_imp i) (F.E_bound i) (F.S_hat_inv_r i) (F.S_hat_inv_l i)
    have htwo := two_sided_schur_rotated_coercivity (F.sp i) (F.T i) (F.P1 i) (F.C i) (F.D i)
      ((F.S_hat_inv i).comp (F.S0 i + F.E_cross i))
      (F.blockDecomp i) (F.P1_ran i) (F.C_ran i) (F.D_ran i) hpert.2.1
      F.phaseUnit F.p1Pos F.p1LeM1 hδS_pos hδS_le_MQ F.cCoupNn F.dLeakNn F.tauPos
      (F.P1_coer i) (F.P1_bound i) (hphase_real i) hpert.2.2.1 (F.C_bound i) (F.D_bound i)
      F.tauWindow
    exact ⟨htwo.1, htwo.2.2.1, htwo.2.2.2.2⟩
  have hnonempty_rate : 0 < deltaEff ∧ deltaEff ≤ MEff := by
    have hcComb_nn : 0 ≤ cComb := by
      dsimp [cComb]
      exact add_nonneg (div_nonneg F.cCoupNn (Real.sqrt_nonneg _))
        (mul_nonneg (Real.sqrt_nonneg _) F.dLeakNn)
    have hwin : cComb < 2 * Real.sqrt (F.p1 * deltaS) := F.tauWindow
    have hsqrt_pos : 0 ≤ Real.sqrt (F.p1 * deltaS) := Real.sqrt_nonneg _
    have hc_sq : cComb ^ 2 < 4 * F.p1 * deltaS := by
      have h1 : cComb ^ 2 < (2 * Real.sqrt (F.p1 * deltaS)) ^ 2 :=
        sq_lt_sq' (by linarith) hwin
      have h4 : (2 * Real.sqrt (F.p1 * deltaS)) ^ 2 = 4 * F.p1 * deltaS := by
        rw [mul_pow, Real.sq_sqrt (mul_nonneg F.p1Pos.le hδS_pos.le)]
        ring
      linarith
    have hrad_lt : (F.p1 - deltaS) ^ 2 + cComb ^ 2 < (F.p1 + deltaS) ^ 2 := by
      nlinarith [hc_sq]
    have hsqrt_lt : Real.sqrt ((F.p1 - deltaS) ^ 2 + cComb ^ 2) < F.p1 + deltaS := by
      rw [Real.sqrt_lt' (by linarith [F.p1Pos, hδS_pos])]
      exact hrad_lt
    have hδpos : 0 < deltaEff := by dsimp [deltaEff]; linarith
    have hδp1 : deltaEff ≤ F.p1 := by
      dsimp [deltaEff]
      have h1 : |deltaS - F.p1| ≤ Real.sqrt ((F.p1 - deltaS) ^ 2 + cComb ^ 2) := by
        rw [← Real.sqrt_sq_eq_abs]
        apply Real.sqrt_le_sqrt
        have hsq : (deltaS - F.p1) ^ 2 = (F.p1 - deltaS) ^ 2 := by ring
        linarith [sq_nonneg cComb]
      have h2 : deltaS - F.p1 ≤ Real.sqrt ((F.p1 - deltaS) ^ 2 + cComb ^ 2) :=
        le_trans (le_abs_self _) h1
      linarith
    have hδM : deltaEff ≤ MEff := by
      dsimp [MEff]
      have h1 : F.p1 ≤ max F.M1 MQ := le_trans F.p1LeM1 (le_max_left _ _)
      linarith
    exact ⟨hδpos, hδM⟩
  have hM_pos : 0 < MEff := lt_of_lt_of_le hnonempty_rate.1 hnonempty_rate.2
  have hratio_pos : 0 < deltaEff ^ 2 / MEff ^ 2 :=
    div_pos (sq_pos_of_pos hnonempty_rate.1) (sq_pos_of_pos hM_pos)
  have hratio_le : deltaEff ^ 2 / MEff ^ 2 ≤ 1 := by
    rw [div_le_one (sq_pos_of_pos hM_pos)]
    exact sq_le_sq' (by linarith) hnonempty_rate.2
  have hrho_nn : 0 ≤ rho := Real.sqrt_nonneg _
  have hrho_lt : rho < 1 := by
    dsimp [rho]
    rw [Real.sqrt_lt' zero_lt_one]
    linarith
  refine ⟨⟨hnonempty_rate.1, hnonempty_rate.2, hrho_nn, hrho_lt⟩, ?_⟩
  intro i
  dsimp only
  exact ⟨(hsample i).2.1, (hsample i).2.2⟩

/-- Specialization of `L-FA5-008` to exact first-block solves (`D = 0`, `P₁ = π₁`, `phase = 1`,
    `ε_cross = 0`) across a mesh family: recovers Wave-2's exact condition
    `τ > cCoup² / (4 * δ_S)` with mesh-independent Elman–Starkov GMRES convergence. -/
theorem multimode_exact_A11_fsi_gmres_uniform {ι : Type*} (F : MeshFsiFamily ι)
    (hphase1 : F.phase = 1) (hp1 : F.p1 = 1) (hd0 : F.dLeak = 0) (heps0 : F.epsCross = 0)
    (hreal : ∀ (i : ι) (x : F.H i),
      (F.etaS / (F.etaS + F.sigma)) * ‖(F.sp i).pi2 x‖ ^ 2 ≤
        (inner ℂ (((F.S_hat_inv i).comp (F.S0 i + F.E_cross i)) ((F.sp i).pi2 x))
          ((F.sp i).pi2 x)).re) :
    let deltaS := F.etaS / (F.etaS + F.sigma)
    let deltaEff := (1 + deltaS - Real.sqrt ((1 - deltaS) ^ 2 + F.cCoup ^ 2 / F.tau)) / 2
    let MEff := max F.M1 1 + F.cCoup / Real.sqrt F.tau
    let rho := Real.sqrt (1 - deltaEff ^ 2 / MEff ^ 2)
    (0 < deltaEff ∧ deltaEff ≤ MEff ∧ 0 ≤ rho ∧ rho < 1) ∧
    (∀ i : ι,
      let R := weightedRieszMap (F.sp i) F.tau
      let alpha : ℂ := ((deltaEff / MEff ^ 2 : ℝ) : ℂ)
      let K : F.H i →L[ℂ] F.H i := ContinuousLinearMap.id ℂ (F.H i) - alpha • F.T i
      (¬ inPrecondFOV R (R.comp (F.T i)) 0) ∧
      (∀ (m : ℕ) (r0 : F.H i),
        ‖(K^[m]) r0‖ ≤ Real.sqrt (max 1 F.tau / min 1 F.tau) * rho ^ m * ‖r0‖)) := by
  have hphase_real : ∀ (i : ι) (x : F.H i),
      F.phase.re * ((F.etaS - F.epsCross) / (F.etaS + F.sigma)) * ‖(F.sp i).pi2 x‖ ^ 2 ≤
        (F.phase * inner ℂ
          (((F.S_hat_inv i).comp (F.S0 i + F.E_cross i)) ((F.sp i).pi2 x))
          ((F.sp i).pi2 x)).re := by
    intro i x
    simpa [hphase1, heps0] using hreal i x
  have hmain := multimode_fsi_mesh_independent_gmres F hphase_real
  have hc_sq : (F.cCoup / Real.sqrt F.tau + Real.sqrt F.tau * F.dLeak) ^ 2 =
      F.cCoup ^ 2 / F.tau := by
    rw [hd0, mul_zero, add_zero, div_pow, Real.sq_sqrt F.tauPos.le]
  have hc_lin : F.cCoup / Real.sqrt F.tau + Real.sqrt F.tau * F.dLeak =
      F.cCoup / Real.sqrt F.tau := by
    rw [hd0, mul_zero, add_zero]
  have h0div : (0 : ℝ) / (F.etaS + F.sigma) = 0 := zero_div _
  have hc_lin0 : F.cCoup / Real.sqrt F.tau + Real.sqrt F.tau * 0 =
      F.cCoup / Real.sqrt F.tau := by
    rw [mul_zero, add_zero]
  have hc_sq1 : (F.cCoup / Real.sqrt F.tau) ^ 2 = F.cCoup ^ 2 / F.tau := by
    rw [div_pow, Real.sq_sqrt F.tauPos.le]
  simpa only [hphase1, Complex.one_re, one_mul, hp1, hd0, heps0, sub_zero, h0div, add_zero,
    hc_lin0, hc_sq1, map_one] using hmain

/-- `L-FA5-010` Obstruction (Part 1: Multi-Mode Cross-Frequency Cancellation):
    if cross-mode coupling `E_cross` reaches or exceeds the diagonal impedance margin `η_S`
    on a resonant mode `w ∈ ran(sp.pi2)` (`S₀ w = (-i * η_S) • w`, `E_cross w = (i * ε) • w`
    with `ε ≥ η_S`), then `Q = S_hat_inv ∘L (S₀ + E_cross)` loses accretivity:
    - at `ε = η_S`, `Q (S_hat w) = 0` (`0 ∈ W(Q)`);
    - at `ε > η_S`, `precondRayleighP id Q (S_hat w) = -((ε - η_S) / (η_S + σ)) < 0`. -/
theorem multimode_cross_coupling_fov_enclosure {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (S0 E_cross S_hat_inv : H →L[ℂ] H) {ηS ε σ : ℝ}
    (hη : 0 < ηS) (hσ : 0 ≤ σ) (_hε : ηS ≤ ε)
    (_hS0_ran : ∀ x : H, sp.pi1 (S0 x) = 0)
    (_hE_ran : ∀ x : H, sp.pi1 (E_cross x) = 0)
    (hinv_l : ∀ x : H,
      S_hat_inv ((S0 - (Complex.I * (σ : ℂ)) • sp.pi2) (sp.pi2 x)) = sp.pi2 x)
    (w : H) (hw_ran : sp.pi2 w = w) (hw_ne : w ≠ 0)
    (hS0_w : S0 w = (-(Complex.I * (ηS : ℂ))) • w)
    (hE_w : E_cross w = (Complex.I * (ε : ℂ)) • w) :
    let S_hat : H →L[ℂ] H := S0 - (Complex.I * (σ : ℂ)) • sp.pi2
    let Q : H →L[ℂ] H := S_hat_inv.comp (S0 + E_cross)
    let v : H := S_hat w
    v ≠ 0 ∧
    (ε = ηS → Q v = 0 ∧ inPrecondFOV (ContinuousLinearMap.id ℂ H) Q 0) ∧
    (ηS < ε →
      precondRayleighP (ContinuousLinearMap.id ℂ H) Q v =
        ((-((ε - ηS) / (ηS + σ)) : ℝ) : ℂ) ∧
      (precondRayleighP (ContinuousLinearMap.id ℂ H) Q v).re < 0) := by
  intro S_hat Q v
  have hησ_pos : 0 < ηS + σ := by linarith
  have hv_eq : v = (-(Complex.I * ((ηS + σ : ℝ) : ℂ))) • w := by
    dsimp [v, S_hat]
    rw [sub_apply, smul_apply, hw_ran, hS0_w]
    push_cast
    module
  have hcoeff_ne : (-(Complex.I * ((ηS + σ : ℝ) : ℂ))) ≠ 0 := by
    intro h0
    have h1 : Complex.I * ((ηS + σ : ℝ) : ℂ) = 0 := neg_eq_zero.mp h0
    have h2 : ((ηS + σ : ℝ) : ℂ) = 0 := (mul_eq_zero.mp h1).resolve_left Complex.I_ne_zero
    have h3 : ηS + σ = 0 := Complex.ofReal_eq_zero.mp h2
    linarith
  have hv_ne : v ≠ 0 := by
    rw [hv_eq]
    exact smul_ne_zero hcoeff_ne hw_ne
  have hS0_sum : (S0 + E_cross) w = (Complex.I * ((ε - ηS : ℝ) : ℂ)) • w := by
    rw [add_apply, hS0_w, hE_w]
    push_cast
    module
  have hv_in : S_hat_inv ((-(Complex.I * ((ηS + σ : ℝ) : ℂ))) • w) = w := by
    have h1 := hinv_l w
    have hS_hat_scale : (S0 - (Complex.I * (σ : ℂ)) • sp.pi2) (sp.pi2 w) =
        (-(Complex.I * ((ηS + σ : ℝ) : ℂ))) • w := by
      rw [hw_ran]
      exact hv_eq
    rw [hS_hat_scale, hw_ran] at h1
    exact h1
  have hw_scale : S_hat_inv w = ((-(Complex.I * ((ηS + σ : ℝ) : ℂ)))⁻¹) • w := by
    have hsm : S_hat_inv ((-(Complex.I * ((ηS + σ : ℝ) : ℂ))) • w) =
        (-(Complex.I * ((ηS + σ : ℝ) : ℂ))) • S_hat_inv w := map_smul _ _ _
    rw [hsm] at hv_in
    have h2 := congrArg (fun z => (-(Complex.I * ((ηS + σ : ℝ) : ℂ)))⁻¹ • z) hv_in
    rw [smul_smul, inv_mul_cancel₀ hcoeff_ne, one_smul] at h2
    exact h2
  have hQv : Q v = ((-((ε - ηS) / (ηS + σ)) : ℝ) : ℂ) • v := by
    have hQv_w : Q v = (Complex.I * ((ε - ηS : ℝ) : ℂ)) • w := by
      change S_hat_inv ((S0 + E_cross) v) = (Complex.I * ((ε - ηS : ℝ) : ℂ)) • w
      have h1 : (S0 + E_cross) v =
          (-(Complex.I * ((ηS + σ : ℝ) : ℂ))) • ((S0 + E_cross) w) := by
        rw [hv_eq, map_smul]
      rw [h1, hS0_sum, smul_smul, mul_comm (-(Complex.I * ((ηS + σ : ℝ) : ℂ))), ← smul_smul,
        map_smul, hv_in]
    rw [hQv_w, hv_eq, smul_smul]
    congr 1
    have hησ_c : ((ηS : ℂ) + (σ : ℂ)) ≠ 0 := by
      rw [← Complex.ofReal_add]
      exact Complex.ofReal_ne_zero.mpr hησ_pos.ne'
    push_cast
    field_simp [hησ_c]
  refine ⟨hv_ne, ?_, ?_⟩
  · intro heq
    have hQ0 : Q v = 0 := by rw [hQv, heq, sub_self, zero_div, neg_zero, Complex.ofReal_zero, zero_smul]
    have hray : precondRayleighP (ContinuousLinearMap.id ℂ H) Q v = 0 := by
      simp [precondRayleighP, hQ0]
    exact ⟨hQ0, ⟨v, hv_ne, hray⟩⟩
  · intro hlt
    have hray : precondRayleighP (ContinuousLinearMap.id ℂ H) Q v =
        ((-((ε - ηS) / (ηS + σ)) : ℝ) : ℂ) := by
      dsimp [precondRayleighP]
      rw [hQv, inner_smul_left]
      have hvv_ne : inner ℂ v v ≠ 0 := (inner_self_ne_zero).mpr hv_ne
      simp only [Complex.conj_ofReal]
      exact mul_div_cancel_right₀ _ hvv_ne
    refine ⟨hray, ?_⟩
    rw [hray, Complex.ofReal_re]
    have hpos : 0 < (ε - ηS) / (ηS + σ) := div_pos (sub_pos.mpr hlt) hησ_pos
    linarith

/-- `L-FA5-010` Obstruction (Part 2: Inexact-Block Two-Sided `τ`-Window Breakdown):
    when `T x = π₁ x + C (π₂ x) + D (π₁ x) + π₂ x` has bottom-left leakage `D u = (-d : ℝ) • v`
    and top-right coupling `C v = (-a : ℝ) • u` on unit vectors `u ∈ ran(π₁)`, `v ∈ ran(π₂)`,
    any Riesz weight `τ > 0` satisfying `2 ≤ a / √τ + √τ * d` yields an explicit nonzero vector
    `x = (s : ℂ) • u + v` with `⟪R_τ (T x), x⟫ = 0`, placing `0 ∈ W_{R_τ}(T)`.
    In particular:
    1. If `1 ≤ a * d`, EVERY `τ > 0` encloses `0 ∈ W_{R_τ}(T)` (no valid Riesz weight exists);
    2. If `0 < d` and `a * d < 1`, OVER-WEIGHTED `τ ≥ ((1 + √(1 - a * d)) / d)²` encloses
       `0 ∈ W_{R_τ}(T)` EVEN THOUGH `τ > a² / 4` satisfies the exact-`A₁₁` threshold. -/
theorem inexact_schur_tau_window_obstruction {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T C D : H →L[ℂ] H) {a d tau : ℝ}
    (_ha_nn : 0 ≤ a) (_hd_nn : 0 ≤ d) (hτ_pos : 0 < tau)
    (hT : ∀ x : H, T x = sp.pi1 x + C (sp.pi2 x) + D (sp.pi1 x) + sp.pi2 x)
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (hD_ran : ∀ x : H, sp.pi1 (D x) = 0)
    (u v : H) (hu_ran : sp.pi1 u = u) (hv_ran : sp.pi2 v = v)
    (hu_norm : ‖u‖ = 1) (hv_norm : ‖v‖ = 1)
    (hCu : C v = ((-a : ℝ) : ℂ) • u) (hDv : D u = ((-d : ℝ) : ℂ) • v)
    (hcrit : 2 ≤ a / Real.sqrt tau + Real.sqrt tau * d) :
    let R := weightedRieszMap sp tau
    ∃ x : H, x ≠ 0 ∧ inner ℂ (R (T x)) x = 0 ∧ precondRayleighP R (R.comp T) x = 0 ∧
      inPrecondFOV R (R.comp T) 0 := by
  intro R
  have hsqrt_τ_pos : 0 < Real.sqrt tau := Real.sqrt_pos.mpr hτ_pos
  have hcComb_sq : 4 ≤ (a / Real.sqrt tau + Real.sqrt tau * d) ^ 2 := by
    have h1 := sq_le_sq' (by linarith) hcrit
    norm_num at h1 ⊢
    exact h1
  have hdisc_nn : 0 ≤ (a + tau * d) ^ 2 - 4 * tau := by
    have hid : (a + tau * d) ^ 2 = (a / Real.sqrt tau + Real.sqrt tau * d) ^ 2 * tau := by
      have hsq : Real.sqrt tau * Real.sqrt tau = tau := Real.mul_self_sqrt hτ_pos.le
      calc
        (a + tau * d) ^ 2 = ((a / Real.sqrt tau + Real.sqrt tau * d) * Real.sqrt tau) ^ 2 := by
          congr 1
          calc
            a + tau * d = (a / Real.sqrt tau) * Real.sqrt tau + (Real.sqrt tau * Real.sqrt tau) * d := by
              rw [div_mul_cancel₀ _ hsqrt_τ_pos.ne', hsq]
            _ = (a / Real.sqrt tau + Real.sqrt tau * d) * Real.sqrt tau := by ring
        _ = (a / Real.sqrt tau + Real.sqrt tau * d) ^ 2 * tau := by
          rw [mul_pow, Real.sq_sqrt hτ_pos.le]
    rw [hid]
    nlinarith
  let s : ℝ := ((a + tau * d) + Real.sqrt ((a + tau * d) ^ 2 - 4 * tau)) / 2
  have hs_quad : s ^ 2 - (a + tau * d) * s + tau = 0 := by
    dsimp [s]
    have hsq : Real.sqrt ((a + tau * d) ^ 2 - 4 * tau) ^ 2 = (a + tau * d) ^ 2 - 4 * tau :=
      Real.sq_sqrt hdisc_nn
    nlinarith
  let sc : ℂ := (s : ℂ)
  let x : H := sc • u + v
  have hu_pi2 : sp.pi2 u = 0 := by rw [← hu_ran, sp.pi2_pi1]
  have hv_pi1 : sp.pi1 v = 0 := by rw [← hv_ran, sp.pi1_pi2]
  have hx_pi1 : sp.pi1 x = sc • u := by
    dsimp [x]
    rw [map_add, map_smul, hu_ran, hv_pi1, add_zero]
  have hx_pi2 : sp.pi2 x = v := by
    dsimp [x]
    rw [map_add, map_smul, hu_pi2, smul_zero, zero_add, hv_ran]
  have hxne : x ≠ 0 := by
    intro hx0
    have hnsq := sp.norm_sq_split x
    rw [hx_pi1, hx_pi2, hv_norm, hx0, norm_zero, zero_pow two_ne_zero, one_pow] at hnsq
    nlinarith [sq_nonneg ‖sc • u‖]
  have hpi1_Tx : sp.pi1 (T x) = ((s - a : ℝ) : ℂ) • u := by
    rw [hT x, map_add, map_add, map_add, hx_pi1, hx_pi2, map_smul,
      hu_ran, hCu, hD_ran, hv_pi1, add_zero]
    have hCu1 : sp.pi1 (((-a : ℝ) : ℂ) • u) = ((-a : ℝ) : ℂ) • u := by
      rw [map_smul, hu_ran]
    rw [hCu1, add_zero]
    dsimp [sc]
    module
  have hpi2_Tx : sp.pi2 (T x) = ((1 - d * s : ℝ) : ℂ) • v := by
    rw [hT x, map_add, map_add, map_add, hx_pi1, hx_pi2, map_smul,
      hu_pi2, smul_zero, zero_add, hC_ran, zero_add, map_smul, map_smul, hDv,
      map_smul, hv_ran]
    dsimp [sc]
    module
  have hinner_zero : inner ℂ (R (T x)) x = 0 := by
    dsimp [R]
    rw [weightedRieszMap_inner, hpi1_Tx, hpi2_Tx, hx_pi1, hx_pi2]
    have hu_self : inner ℂ u u = (1 : ℂ) := by
      rw [inner_self_eq_norm_sq_to_K, hu_norm]; simp
    have hv_self : inner ℂ v v = (1 : ℂ) := by
      rw [inner_self_eq_norm_sq_to_K, hv_norm]; simp
    rw [inner_smul_left, inner_smul_right, inner_smul_left, hu_self, hv_self]
    dsimp [sc]
    simp only [Complex.conj_ofReal, mul_one]
    have hcast : ((s - a : ℝ) : ℂ) * (s : ℂ) + (tau : ℂ) * ((1 - d * s : ℝ) : ℂ) =
        ((s ^ 2 - (a + tau * d) * s + tau : ℝ) : ℂ) := by
      push_cast; ring
    rw [hcast, hs_quad, Complex.ofReal_zero]
  have hray : precondRayleighP R (R.comp T) x = 0 := by
    simp [precondRayleighP, ContinuousLinearMap.comp_apply, hinner_zero]
  exact ⟨x, hxne, hinner_zero, hray, ⟨x, hxne, hray⟩⟩

/-- Corollary of `inexact_schur_tau_window_obstruction`:
    when `1 ≤ a * d`, EVERY Riesz weight `τ > 0` satisfies `2 ≤ a / √τ + √τ * d` by AM-GM,
    so NO choice of `τ > 0` prevents `0 ∈ W_{R_τ}(T)`. -/
theorem inexact_schur_all_tau_obstruction {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T C D : H →L[ℂ] H) {a d tau : ℝ}
    (ha_nn : 0 ≤ a) (hd_nn : 0 ≤ d) (hτ_pos : 0 < tau) (hprod : 1 ≤ a * d)
    (hT : ∀ x : H, T x = sp.pi1 x + C (sp.pi2 x) + D (sp.pi1 x) + sp.pi2 x)
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (hD_ran : ∀ x : H, sp.pi1 (D x) = 0)
    (u v : H) (hu_ran : sp.pi1 u = u) (hv_ran : sp.pi2 v = v)
    (hu_norm : ‖u‖ = 1) (hv_norm : ‖v‖ = 1)
    (hCu : C v = ((-a : ℝ) : ℂ) • u) (hDv : D u = ((-d : ℝ) : ℂ) • v) :
    inPrecondFOV (weightedRieszMap sp tau) ((weightedRieszMap sp tau).comp T) 0 := by
  have hsqrt_τ_pos : 0 < Real.sqrt tau := Real.sqrt_pos.mpr hτ_pos
  have hcrit : 2 ≤ a / Real.sqrt tau + Real.sqrt tau * d := by
    have hsq : 0 ≤ (a / Real.sqrt tau - Real.sqrt tau * d) ^ 2 := sq_nonneg _
    have hmul : (a / Real.sqrt tau) * (Real.sqrt tau * d) = a * d := by
      calc
        (a / Real.sqrt tau) * (Real.sqrt tau * d) = ((a / Real.sqrt tau) * Real.sqrt tau) * d := by
          ring
        _ = a * d := by rw [div_mul_cancel₀ _ hsqrt_τ_pos.ne']
    have hsum_sq : (a / Real.sqrt tau + Real.sqrt tau * d) ^ 2 =
        (a / Real.sqrt tau - Real.sqrt tau * d) ^ 2 + 4 * (a * d) := by
      nlinarith [hmul]
    have hge4 : 2 ^ 2 ≤ (a / Real.sqrt tau + Real.sqrt tau * d) ^ 2 := by linarith
    exact le_of_sq_le_sq hge4 (by positivity)
  obtain ⟨_, _, _, _, hfov⟩ := inexact_schur_tau_window_obstruction sp T C D ha_nn hd_nn hτ_pos hT hC_ran hD_ran
    u v hu_ran hv_ran hu_norm hv_norm hCu hDv hcrit
  exact hfov

/-- Corollary of `inexact_schur_tau_window_obstruction`:
    even when `0 < a * d < 1` and `tau > a^2 / 4` (satisfying the exact-`A₁₁` threshold),
    any over-weighted `tau ≥ ((1 + √(1 - a * d)) / d)^2` encloses `0 ∈ W_{R_τ}(T)`. -/
theorem inexact_schur_overweighted_obstruction {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T C D : H →L[ℂ] H) {a d tau : ℝ}
    (ha_nn : 0 ≤ a) (hd_pos : 0 < d) (hprod : a * d < 1)
    (hτ_pos : 0 < tau)
    (hτ_over : ((1 + Real.sqrt (1 - a * d)) / d) ^ 2 ≤ tau)
    (hT : ∀ x : H, T x = sp.pi1 x + C (sp.pi2 x) + D (sp.pi1 x) + sp.pi2 x)
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (hD_ran : ∀ x : H, sp.pi1 (D x) = 0)
    (u v : H) (hu_ran : sp.pi1 u = u) (hv_ran : sp.pi2 v = v)
    (hu_norm : ‖u‖ = 1) (hv_norm : ‖v‖ = 1)
    (hCu : C v = ((-a : ℝ) : ℂ) • u) (hDv : D u = ((-d : ℝ) : ℂ) • v) :
    inPrecondFOV (weightedRieszMap sp tau) ((weightedRieszMap sp tau).comp T) 0 := by
  have hdisc_nn : 0 ≤ 1 - a * d := sub_nonneg.mpr hprod.le
  set sMax : ℝ := (1 + Real.sqrt (1 - a * d)) / d
  have hsMax_pos : 0 < sMax := div_pos (by linarith [Real.sqrt_nonneg (1 - a * d)]) hd_pos
  have hs_ge : sMax ≤ Real.sqrt tau := by
    have h1 := Real.sqrt_le_sqrt hτ_over
    rwa [Real.sqrt_sq hsMax_pos.le] at h1
  have hsMax_quad : d * sMax ^ 2 - 2 * sMax + a = 0 := by
    dsimp [sMax]
    set r : ℝ := Real.sqrt (1 - a * d)
    have hsq : r ^ 2 = 1 - a * d := Real.sq_sqrt hdisc_nn
    calc
      d * ((1 + r) / d) ^ 2 - 2 * ((1 + r) / d) + a =
          ((1 + r) ^ 2 - 2 * (1 + r) + a * d) / d := by
        field_simp [hd_pos.ne']
      _ = (r ^ 2 - (1 - a * d)) / d := by ring
      _ = 0 := by rw [hsq, sub_self, zero_div]
  have hsqrt_τ_pos : 0 < Real.sqrt tau := Real.sqrt_pos.mpr hτ_pos
  have hmono : d * Real.sqrt tau ^ 2 - 2 * Real.sqrt tau + a ≥ 0 := by
    have h1 : d * (Real.sqrt tau - sMax) * (Real.sqrt tau + sMax) - 2 * (Real.sqrt tau - sMax) =
        (d * Real.sqrt tau ^ 2 - 2 * Real.sqrt tau + a) - (d * sMax ^ 2 - 2 * sMax + a) := by
      ring
    have hfac : d * Real.sqrt tau ^ 2 - 2 * Real.sqrt tau + a =
        (Real.sqrt tau - sMax) * (d * (Real.sqrt tau + sMax) - 2) := by
      linarith
    have hds : d * sMax = 1 + Real.sqrt (1 - a * d) := by
      dsimp [sMax]
      exact mul_div_cancel₀ _ hd_pos.ne'
    have h1_le : 1 ≤ d * sMax := by
      linarith [Real.sqrt_nonneg (1 - a * d)]
    have hds_tau : 1 ≤ d * Real.sqrt tau := by
      nlinarith [mul_le_mul_of_nonneg_left hs_ge hd_pos.le]
    have hfac2 : 0 ≤ d * (Real.sqrt tau + sMax) - 2 := by nlinarith
    have hfac1 : 0 ≤ Real.sqrt tau - sMax := sub_nonneg.mpr hs_ge
    rw [hfac]
    exact mul_nonneg hfac1 hfac2
  have hcrit : 2 ≤ a / Real.sqrt tau + Real.sqrt tau * d := by
    have h1 : 2 * Real.sqrt tau ≤ a + Real.sqrt tau ^ 2 * d := by linarith
    have h2 : 2 ≤ (a + Real.sqrt tau ^ 2 * d) / Real.sqrt tau := by
      rw [le_div_iff₀ hsqrt_τ_pos]
      exact h1
    have hid : (a + Real.sqrt tau ^ 2 * d) / Real.sqrt tau =
        a / Real.sqrt tau + Real.sqrt tau * d := by
      field_simp [hsqrt_τ_pos.ne']
    linarith
  obtain ⟨_, _, _, _, hfov⟩ := inexact_schur_tau_window_obstruction sp T C D ha_nn hd_pos.le hτ_pos hT hC_ran hD_ran
    u v hu_ran hv_ran hu_norm hv_norm hCu hDv hcrit
  exact hfov

end FaMathlib.FA5
