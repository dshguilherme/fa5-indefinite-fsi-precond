import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap

namespace FaMathlib.FA5

/-- Complex Hilbert-space Riesz-map equivalence parameters for a strictly Hermitian
    positive-definite preconditioner `P : H →L[ℂ] H`. -/
structure ComplexRieszEquivalence {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (P : H →L[ℂ] H) where
  c1 : ℝ
  c2 : ℝ
  c1Pos : 0 < c1
  c1LeC2 : c1 ≤ c2
  realDiag : ∀ x : H, (inner ℂ (P x) x).im = 0
  lowerBound : ∀ x : H, c1 * ‖x‖ ^ 2 ≤ (inner ℂ (P x) x).re
  upperBound : ∀ x : H, (inner ℂ (P x) x).re ≤ c2 * ‖x‖ ^ 2

/-- Rotated coercivity and continuity parameters for a shifted or impedance-damped
    complex operator `A : H →L[ℂ] H`. -/
structure RotatedCoerciveOperator {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (A : H →L[ℂ] H) where
  phase : ℂ
  delta : ℝ
  contM : ℝ
  phaseUnit : ‖phase‖ = 1
  deltaPos : 0 < delta
  deltaLeM : delta ≤ contM
  rotatedCoercive : ∀ x : H, delta * ‖x‖ ^ 2 ≤ (phase * inner ℂ (A x) x).re
  continuityBound : ∀ x y : H, ‖inner ℂ (A x) y‖ ≤ contM * ‖x‖ * ‖y‖

/-- `P`-inner-product Rayleigh quotient of `P⁻¹ A`, equal to `inner ℂ (A x) x / inner ℂ (P x) x`. -/
noncomputable def precondRayleighP {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (P A : H →L[ℂ] H) (x : H) : ℂ :=
  inner ℂ (A x) x / inner ℂ (P x) x

/-- Membership in the `P`-inner-product field of values `W_P(P⁻¹ A)`. -/
def inPrecondFOV {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (P A : H →L[ℂ] H) (z : ℂ) : Prop :=
  ∃ x : H, x ≠ 0 ∧ precondRayleighP P A x = z

/-- Any right-inverse `Pinv` of `P` yields the same `P`-inner-product Rayleigh quotient
    `inner ℂ (P (Pinv (A x))) x / inner ℂ (P x) x = precondRayleighP P A x`. -/
theorem precondRayleighP_eq_inv_rayleigh {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (P Pinv A : H →L[ℂ] H)
    (hinv : ∀ y : H, P (Pinv y) = y) (x : H) :
    inner ℂ (P (Pinv (A x))) x / inner ℂ (P x) x = precondRayleighP P A x := by
  simp [precondRayleighP, hinv]

/-- For a strictly positive-definite Hermitian `P`, `inner ℂ (P x) x` is strictly positive real
    for every `x ≠ 0`. -/
theorem riesz_inner_pos_of_ne_zero {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] {P : H →L[ℂ] H}
    (hP : ComplexRieszEquivalence P) {x : H} (hx : x ≠ 0) :
    0 < (inner ℂ (P x) x).re ∧ inner ℂ (P x) x ≠ 0 := by
  have hxnorm : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hre : 0 < (inner ℂ (P x) x).re := by
    have hlow := hP.lowerBound x
    have hpos : 0 < hP.c1 * ‖x‖ ^ 2 := mul_pos hP.c1Pos (sq_pos_of_pos hxnorm)
    linarith
  have hne : inner ℂ (P x) x ≠ 0 := by
    intro h0
    rw [h0, Complex.zero_re] at hre
    exact lt_irrefl 0 hre
  exact ⟨hre, hne⟩

/-- Elman–Starkov / Riesz-map field-of-values distance-to-zero and continuity transfer:
    rotated coercivity of `A` combined with Riesz equivalence of `P` places `W_P(P⁻¹ A)`
    in a half-plane at distance `≥ δ / c₂` from `0` and bounds the `P`-continuity constant
    by `M / c₁`, yielding a strict GMRES contraction ratio bound `0 < (c₁ / c₂) * (δ / M) ≤ 1`. -/
theorem elman_starkov_fov_distance_bound {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (P A : H →L[ℂ] H)
    (hP : ComplexRieszEquivalence P) (hA : RotatedCoerciveOperator A) :
    (∀ x : H, x ≠ 0 →
      hA.delta / hP.c2 ≤ (hA.phase * precondRayleighP P A x).re ∧
      hA.delta / hP.c2 ≤ ‖precondRayleighP P A x‖) ∧
    (¬ inPrecondFOV P A 0) ∧
    (∀ x y : H, ‖inner ℂ (A x) y‖ ≤
      (hA.contM / hP.c1) * Real.sqrt (inner ℂ (P x) x).re * Real.sqrt (inner ℂ (P y) y).re) ∧
    (0 < (hP.c1 / hP.c2) * (hA.delta / hA.contM) ∧
      (hP.c1 / hP.c2) * (hA.delta / hA.contM) ≤ 1) := by
  have hc2Pos : 0 < hP.c2 := lt_of_lt_of_le hP.c1Pos hP.c1LeC2
  have hMPos : 0 < hA.contM := lt_of_lt_of_le hA.deltaPos hA.deltaLeM
  have hdist : ∀ x : H, x ≠ 0 →
      hA.delta / hP.c2 ≤ (hA.phase * precondRayleighP P A x).re ∧
      hA.delta / hP.c2 ≤ ‖precondRayleighP P A x‖ := by
    intro x hx
    have ⟨hPrePos, hPne⟩ := riesz_inner_pos_of_ne_zero hP hx
    have hPeq : inner ℂ (P x) x = ((inner ℂ (P x) x).re : ℂ) :=
      Complex.ext rfl (by simpa using hP.realDiag x)
    have hrot : hA.delta / hP.c2 ≤ (hA.phase * precondRayleighP P A x).re := by
      have hmul : hA.phase * precondRayleighP P A x =
          (hA.phase * inner ℂ (A x) x) / ((inner ℂ (P x) x).re : ℂ) := by
        simp only [precondRayleighP]
        conv_lhs => rw [hPeq]
        ring
      rw [hmul, Complex.div_ofReal_re]
      have h1 : hA.delta * ‖x‖ ^ 2 ≤ (hA.phase * inner ℂ (A x) x).re := hA.rotatedCoercive x
      have h2 : (inner ℂ (P x) x).re ≤ hP.c2 * ‖x‖ ^ 2 := hP.upperBound x
      rw [le_div_iff₀ hPrePos]
      have hxnorm : 0 < ‖x‖ := norm_pos_iff.mpr hx
      have h3 : (hA.delta / hP.c2) * (hP.c2 * ‖x‖ ^ 2) = hA.delta * ‖x‖ ^ 2 := by
        field_simp [hc2Pos.ne']
      have h4 : (hA.delta / hP.c2) * (inner ℂ (P x) x).re ≤ (hA.delta / hP.c2) * (hP.c2 * ‖x‖ ^ 2) := by
        apply mul_le_mul_of_nonneg_left h2
        exact div_nonneg hA.deltaPos.le hc2Pos.le
      linarith
    have hnorm : hA.delta / hP.c2 ≤ ‖precondRayleighP P A x‖ := by
      have hre_le : (hA.phase * precondRayleighP P A x).re ≤ ‖hA.phase * precondRayleighP P A x‖ :=
        Complex.re_le_norm _
      have hmul_norm : ‖hA.phase * precondRayleighP P A x‖ = ‖precondRayleighP P A x‖ := by
        rw [norm_mul, hA.phaseUnit, one_mul]
      linarith
    exact ⟨hrot, hnorm⟩
  refine ⟨hdist, ?_, ?_, ?_⟩
  · rintro ⟨x, hx, hzero⟩
    have hlow := (hdist x hx).2
    rw [hzero, norm_zero] at hlow
    have hpos : 0 < hA.delta / hP.c2 := div_pos hA.deltaPos hc2Pos
    linarith
  · intro x y
    have hxlow : Real.sqrt hP.c1 * ‖x‖ ≤ Real.sqrt (inner ℂ (P x) x).re := by
      have hsq : Real.sqrt (hP.c1 * ‖x‖ ^ 2) ≤ Real.sqrt (inner ℂ (P x) x).re :=
        Real.sqrt_le_sqrt (hP.lowerBound x)
      rw [Real.sqrt_mul hP.c1Pos.le, Real.sqrt_sq (norm_nonneg x)] at hsq
      exact hsq
    have hylow : Real.sqrt hP.c1 * ‖y‖ ≤ Real.sqrt (inner ℂ (P y) y).re := by
      have hsq : Real.sqrt (hP.c1 * ‖y‖ ^ 2) ≤ Real.sqrt (inner ℂ (P y) y).re :=
        Real.sqrt_le_sqrt (hP.lowerBound y)
      rw [Real.sqrt_mul hP.c1Pos.le, Real.sqrt_sq (norm_nonneg y)] at hsq
      exact hsq
    have hprod : hP.c1 * (‖x‖ * ‖y‖) ≤ Real.sqrt (inner ℂ (P x) x).re * Real.sqrt (inner ℂ (P y) y).re := by
      have h1 : 0 ≤ Real.sqrt (inner ℂ (P x) x).re := Real.sqrt_nonneg _
      have h2 : 0 ≤ Real.sqrt (inner ℂ (P y) y).re := Real.sqrt_nonneg _
      calc
        hP.c1 * (‖x‖ * ‖y‖) = (Real.sqrt hP.c1 * ‖x‖) * (Real.sqrt hP.c1 * ‖y‖) := by
          rw [mul_mul_mul_comm, Real.mul_self_sqrt hP.c1Pos.le]
        _ ≤ Real.sqrt (inner ℂ (P x) x).re * (Real.sqrt hP.c1 * ‖y‖) :=
          mul_le_mul_of_nonneg_right hxlow (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))
        _ ≤ Real.sqrt (inner ℂ (P x) x).re * Real.sqrt (inner ℂ (P y) y).re :=
          mul_le_mul_of_nonneg_left hylow h1
    have hAxy : ‖inner ℂ (A x) y‖ ≤ hA.contM * (‖x‖ * ‖y‖) := by
      simpa [mul_assoc] using hA.continuityBound x y
    have hdiv : hA.contM * (‖x‖ * ‖y‖) ≤
        (hA.contM / hP.c1) * Real.sqrt (inner ℂ (P x) x).re * Real.sqrt (inner ℂ (P y) y).re := by
      have hmul : (hA.contM / hP.c1) * (hP.c1 * (‖x‖ * ‖y‖)) = hA.contM * (‖x‖ * ‖y‖) := by
        field_simp [hP.c1Pos.ne']
      calc
        hA.contM * (‖x‖ * ‖y‖) = (hA.contM / hP.c1) * (hP.c1 * (‖x‖ * ‖y‖)) := hmul.symm
        _ ≤ (hA.contM / hP.c1) * (Real.sqrt (inner ℂ (P x) x).re * Real.sqrt (inner ℂ (P y) y).re) :=
          mul_le_mul_of_nonneg_left hprod (div_nonneg hMPos.le hP.c1Pos.le)
        _ = (hA.contM / hP.c1) * Real.sqrt (inner ℂ (P x) x).re * Real.sqrt (inner ℂ (P y) y).re := by
          ring
    exact le_trans hAxy hdiv
  · constructor
    · exact mul_pos (div_pos hP.c1Pos hc2Pos) (div_pos hA.deltaPos hMPos)
    · have h1 : hP.c1 / hP.c2 ≤ 1 := (div_le_one hc2Pos).mpr hP.c1LeC2
      have h2 : hA.delta / hA.contM ≤ 1 := (div_le_one hMPos).mpr hA.deltaLeM
      have h1nn : 0 ≤ hP.c1 / hP.c2 := div_nonneg hP.c1Pos.le hc2Pos.le
      have h2nn : 0 ≤ hA.delta / hA.contM := div_nonneg hA.deltaPos.le hMPos.le
      nlinarith

/-- Two-mode indefinite skew-coupled saddle block inside a complex Hilbert space `H`.
    Mode `e₁` is coercive (`α₁ > 0`) with damping/shift margin `η₁ ≥ 0`;
    mode `e₂` is indefinite (`-α₂ < 0`) with damping/shift margin `η₂ ≥ 0`;
    off-diagonal coupling is skew-Hermitian with parameter `γ : ℂ`. -/
structure SkewCoupledModes {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (A : H →L[ℂ] H) where
  e1 : H
  e2 : H
  norm1 : ‖e1‖ = 1
  norm2 : ‖e2‖ = 1
  orth : inner ℂ e1 e2 = 0
  alpha1 : ℝ
  alpha2 : ℝ
  eta1 : ℝ
  eta2 : ℝ
  gamma : ℂ
  alpha1Pos : 0 < alpha1
  alpha2Pos : 0 < alpha2
  eta1Nonneg : 0 ≤ eta1
  eta2Nonneg : 0 ≤ eta2
  diag1 : inner ℂ (A e1) e1 = ⟨alpha1, eta1⟩
  diag2 : inner ℂ (A e2) e2 = ⟨-alpha2, eta2⟩
  off12 : inner ℂ (A e1) e2 = gamma
  off21 : inner ℂ (A e2) e1 = -starRingEnd ℂ gamma

/-- Norm squared of `u • e₁ + v • e₂` for orthonormal modes `e₁, e₂`. -/
theorem skew_coupled_norm_sq {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] {A : H →L[ℂ] H} (S : SkewCoupledModes A) (u v : ℂ) :
    ‖u • S.e1 + v • S.e2‖ ^ 2 = ‖u‖ ^ 2 + ‖v‖ ^ 2 := by
  have he1 : inner ℂ S.e1 S.e1 = 1 := by
    rw [inner_self_eq_norm_sq_to_K, S.norm1]
    simp
  have he2 : inner ℂ S.e2 S.e2 = 1 := by
    rw [inner_self_eq_norm_sq_to_K, S.norm2]
    simp
  have he21 : inner ℂ S.e2 S.e1 = 0 := by
    rw [← inner_conj_symm, S.orth, map_zero]
  have hinner : inner ℂ (u • S.e1 + v • S.e2) (u • S.e1 + v • S.e2) =
      starRingEnd ℂ u * u + starRingEnd ℂ v * v := by
    simp only [inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
      he1, he2, S.orth, he21, mul_one, mul_zero, add_zero, zero_add]
    ring
  have hre : (inner ℂ (u • S.e1 + v • S.e2) (u • S.e1 + v • S.e2)).re = ‖u‖ ^ 2 + ‖v‖ ^ 2 := by
    rw [hinner, Complex.add_re]
    have hu : (starRingEnd ℂ u * u).re = ‖u‖ ^ 2 := by
      rw [RCLike.conj_mul]
      norm_cast
    have hv : (starRingEnd ℂ v * v).re = ‖v‖ ^ 2 := by
      rw [RCLike.conj_mul]
      norm_cast
    rw [hu, hv]
  have hnorm : (inner ℂ (u • S.e1 + v • S.e2) (u • S.e1 + v • S.e2)).re =
      ‖u • S.e1 + v • S.e2‖ ^ 2 := by
    rw [inner_self_eq_norm_sq_to_K]
    norm_cast
  linarith

/-- Exact real and imaginary parts of `inner ℂ (A (u • e₁ + v • e₂)) (u • e₁ + v • e₂)`. -/
theorem skew_coupled_quadratic_form {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] {A : H →L[ℂ] H} (S : SkewCoupledModes A) (u v : ℂ) :
    (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re =
      S.alpha1 * ‖u‖ ^ 2 - S.alpha2 * ‖v‖ ^ 2 ∧
    (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im =
      S.eta1 * ‖u‖ ^ 2 + S.eta2 * ‖v‖ ^ 2 + 2 * (S.gamma * starRingEnd ℂ u * v).im := by
  have hexpand : inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2) =
      (starRingEnd ℂ u * u) * ⟨S.alpha1, S.eta1⟩ +
      (starRingEnd ℂ u * v) * S.gamma +
      (starRingEnd ℂ v * u) * (-starRingEnd ℂ S.gamma) +
      (starRingEnd ℂ v * v) * ⟨-S.alpha2, S.eta2⟩ := by
    simp only [map_add, map_smul, inner_add_left, inner_add_right,
      inner_smul_left, inner_smul_right, S.diag1, S.diag2, S.off12, S.off21]
    ring
  have hu : starRingEnd ℂ u * u = ((‖u‖ ^ 2 : ℝ) : ℂ) := by
    rw [RCLike.conj_mul]
    push_cast
    rfl
  have hv : starRingEnd ℂ v * v = ((‖v‖ ^ 2 : ℝ) : ℂ) := by
    rw [RCLike.conj_mul]
    push_cast
    rfl
  have hskew : (starRingEnd ℂ u * v) * S.gamma + (starRingEnd ℂ v * u) * (-starRingEnd ℂ S.gamma) =
      ((2 * (S.gamma * starRingEnd ℂ u * v).im : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext
    · simp [Complex.mul_re, Complex.conj_re, Complex.conj_im]
      ring
    · simp [Complex.mul_im, Complex.conj_re, Complex.conj_im]
      ring
  rw [hexpand, hu, hv]
  have hsum : ((‖u‖ ^ 2 : ℝ) : ℂ) * ⟨S.alpha1, S.eta1⟩ +
      (starRingEnd ℂ u * v) * S.gamma +
      (starRingEnd ℂ v * u) * (-starRingEnd ℂ S.gamma) +
      ((‖v‖ ^ 2 : ℝ) : ℂ) * ⟨-S.alpha2, S.eta2⟩ =
      ((‖u‖ ^ 2 : ℝ) : ℂ) * ⟨S.alpha1, S.eta1⟩ +
      ((2 * (S.gamma * starRingEnd ℂ u * v).im : ℝ) : ℂ) * Complex.I +
      ((‖v‖ ^ 2 : ℝ) : ℂ) * ⟨-S.alpha2, S.eta2⟩ := by
    rw [add_assoc (((‖u‖ ^ 2 : ℝ) : ℂ) * ⟨S.alpha1, S.eta1⟩), hskew]
  rw [hsum]
  have hre_u : (((‖u‖ ^ 2 : ℝ) : ℂ)).re = ‖u‖ ^ 2 := Complex.ofReal_re _
  have him_u : (((‖u‖ ^ 2 : ℝ) : ℂ)).im = 0 := Complex.ofReal_im _
  have hre_v : (((‖v‖ ^ 2 : ℝ) : ℂ)).re = ‖v‖ ^ 2 := Complex.ofReal_re _
  have him_v : (((‖v‖ ^ 2 : ℝ) : ℂ)).im = 0 := Complex.ofReal_im _
  constructor
  · simp only [Complex.add_re, Complex.mul_re, Complex.I_re, Complex.I_im,
      Complex.ofReal_re, Complex.ofReal_im, hre_u, him_u, hre_v, him_v]
    ring
  · simp only [Complex.add_im, Complex.mul_im, Complex.I_re, Complex.I_im,
      Complex.ofReal_re, Complex.ofReal_im, hre_u, him_u, hre_v, him_v]
    ring

/-- Constructive sharp converse on the two-mode subspace: when skew coupling stays strictly
    below the shift margin (`2 * ‖γ‖ * √(α₁ α₂) < η₁ α₂ + η₂ α₁`), the Rayleigh quadratic
    form `inner ℂ (A x) x` is uniformly bounded away from `0` on `span{e₁, e₂}`, excluding `0`
    from `W_P(P⁻¹ A)` restricted to `span{e₁, e₂}` for every SPD `P`. -/
theorem skew_coupled_subcritical_fov_separation {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] {A : H →L[ℂ] H} (S : SkewCoupledModes A)
    (hsub : 2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2) <
      S.eta1 * S.alpha2 + S.eta2 * S.alpha1) :
    ∃ c0 : ℝ, 0 < c0 ∧ ∀ u v : ℂ,
      c0 * ‖u • S.e1 + v • S.e2‖ ^ 2 ≤ ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ := by
  let p1 : ℝ := S.eta1 / S.alpha1
  let p2 : ℝ := S.eta2 / S.alpha2
  let q : ℝ := ‖S.gamma‖ / Real.sqrt (S.alpha1 * S.alpha2)
  have hsqrtPos : 0 < Real.sqrt (S.alpha1 * S.alpha2) :=
    Real.sqrt_pos.mpr (mul_pos S.alpha1Pos S.alpha2Pos)
  have hdiffPos : 0 < p1 + p2 - 2 * q := by
    have hmul : (p1 + p2 - 2 * q) * (S.alpha1 * S.alpha2) =
        S.eta1 * S.alpha2 + S.eta2 * S.alpha1 - 2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2) := by
      dsimp [p1, p2, q]
      have hsq : Real.sqrt (S.alpha1 * S.alpha2) * Real.sqrt (S.alpha1 * S.alpha2) =
          S.alpha1 * S.alpha2 := Real.mul_self_sqrt (mul_pos S.alpha1Pos S.alpha2Pos).le
      field_simp [S.alpha1Pos.ne', S.alpha2Pos.ne', hsqrtPos.ne']
      calc
        (S.eta1 * S.alpha2 + S.alpha1 * S.eta2) * Real.sqrt (S.alpha1 * S.alpha2) -
            S.alpha1 * S.alpha2 * 2 * ‖S.gamma‖ =
          (S.eta1 * S.alpha2 + S.eta2 * S.alpha1) * Real.sqrt (S.alpha1 * S.alpha2) -
            2 * ‖S.gamma‖ * (Real.sqrt (S.alpha1 * S.alpha2) * Real.sqrt (S.alpha1 * S.alpha2)) := by
              rw [hsq]; ring
        _ = Real.sqrt (S.alpha1 * S.alpha2) *
            (S.eta1 * S.alpha2 + S.alpha1 * S.eta2 - 2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2)) := by
              ring
    have hrhs : 0 < S.eta1 * S.alpha2 + S.eta2 * S.alpha1 -
        2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2) := by linarith
    have hprod : 0 < (p1 + p2 - 2 * q) * (S.alpha1 * S.alpha2) := by linarith
    exact pos_of_mul_pos_left hprod (mul_pos S.alpha1Pos S.alpha2Pos).le
  let kap : ℝ := max 1 ((q ^ 2 + 1) / (p1 + p2 - 2 * q))
  have h1kap_le : 1 ≤ kap := le_max_left _ _
  have hkapPos : 0 < kap := lt_of_lt_of_le zero_lt_one h1kap_le
  have hp1nn : 0 ≤ p1 := div_nonneg S.eta1Nonneg S.alpha1Pos.le
  have hp2nn : 0 ≤ p2 := div_nonneg S.eta2Nonneg S.alpha2Pos.le
  have hqnn : 0 ≤ q := div_nonneg (norm_nonneg _) hsqrtPos.le
  have hkap_bound : (q ^ 2 + 1) / (p1 + p2 - 2 * q) ≤ kap := le_max_right _ _
  have hdet : (q + kap) ^ 2 + 1 ≤ (p1 + kap) * (p2 + kap) := by
    have h1 : q ^ 2 + 1 ≤ kap * (p1 + p2 - 2 * q) := by
      rwa [div_le_iff₀ hdiffPos] at hkap_bound
    have h2 : 0 ≤ p1 * p2 := mul_nonneg hp1nn hp2nn
    nlinarith
  let m : ℝ := min 1 (1 / (p1 + p2 + 2 * kap))
  have hmPos : 0 < m := by
    apply lt_min zero_lt_one
    apply div_pos zero_lt_one
    linarith
  let alphaMin : ℝ := min S.alpha1 S.alpha2
  have halphaMinPos : 0 < alphaMin := lt_min S.alpha1Pos S.alpha2Pos
  let c0 : ℝ := (m * alphaMin) / (1 + kap)
  refine ⟨c0, div_pos (mul_pos hmPos halphaMinPos) (by linarith), ?_⟩
  intro u v
  have ⟨hre, him⟩ := skew_coupled_quadratic_form S u v
  have hnormSq := skew_coupled_norm_sq S u v
  let a : ℝ := ‖u‖ * Real.sqrt S.alpha1
  let b : ℝ := ‖v‖ * Real.sqrt S.alpha2
  have ha : 0 ≤ a := mul_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have hb : 0 ≤ b := mul_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have ha2 : a ^ 2 = S.alpha1 * ‖u‖ ^ 2 := by
    dsimp [a]
    rw [mul_pow, Real.sq_sqrt S.alpha1Pos.le]
    ring
  have hb2 : b ^ 2 = S.alpha2 * ‖v‖ ^ 2 := by
    dsimp [b]
    rw [mul_pow, Real.sq_sqrt S.alpha2Pos.le]
    ring
  have him_abs : |(S.gamma * starRingEnd ℂ u * v).im| ≤ q * a * b := by
    have h1 : |(S.gamma * starRingEnd ℂ u * v).im| ≤ ‖S.gamma * starRingEnd ℂ u * v‖ :=
      Complex.abs_im_le_norm _
    have h2 : ‖S.gamma * starRingEnd ℂ u * v‖ = ‖S.gamma‖ * ‖u‖ * ‖v‖ := by
      simp
    have h3 : q * a * b = ‖S.gamma‖ * ‖u‖ * ‖v‖ := by
      dsimp [q, a, b]
      have hsqrt_mul : Real.sqrt S.alpha1 * Real.sqrt S.alpha2 = Real.sqrt (S.alpha1 * S.alpha2) :=
        (Real.sqrt_mul S.alpha1Pos.le S.alpha2).symm
      field_simp [hsqrtPos.ne']
      rw [← hsqrt_mul]
      ring
    linarith
  have him_lower : p1 * a ^ 2 + p2 * b ^ 2 - 2 * q * a * b ≤
      |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im| := by
    have hp1a : p1 * a ^ 2 = S.eta1 * ‖u‖ ^ 2 := by
      dsimp [p1]
      rw [ha2]
      field_simp [S.alpha1Pos.ne']
    have hp2b : p2 * b ^ 2 = S.eta2 * ‖v‖ ^ 2 := by
      dsimp [p2]
      rw [hb2]
      field_simp [S.alpha2Pos.ne']
    have hneg : -(q * a * b) ≤ (S.gamma * starRingEnd ℂ u * v).im := (abs_le.mp him_abs).1
    have hval : p1 * a ^ 2 + p2 * b ^ 2 - 2 * q * a * b ≤
        (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im := by
      rw [him, hp1a, hp2b]
      linarith
    exact le_trans hval (le_abs_self _)
  have hre_lower : (a - b) ^ 2 ≤ |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| := by
    rw [hre, ← ha2, ← hb2]
    have hdiff : a ^ 2 - b ^ 2 = (a - b) * (a + b) := by ring
    rw [hdiff, abs_mul, abs_of_nonneg (add_nonneg ha hb)]
    have hab : |a - b| ≤ a + b := by
      rw [abs_le]
      constructor <;> linarith
    have hsq : |a - b| * |a - b| = (a - b) ^ 2 := by
      rw [← sq, sq_abs]
    calc
      (a - b) ^ 2 = |a - b| * |a - b| := hsq.symm
      _ ≤ |a - b| * (a + b) := mul_le_mul_of_nonneg_left hab (abs_nonneg _)
  have hquad_pos : m * (a ^ 2 + b ^ 2) ≤
      (p1 + kap) * a ^ 2 + (p2 + kap) * b ^ 2 - 2 * (q + kap) * a * b := by
    have hm1 : m ≤ 1 := min_le_left _ _
    have hm2 : m * (p1 + p2 + 2 * kap) ≤ 1 := by
      have hpos : 0 < p1 + p2 + 2 * kap := by linarith
      exact (le_div_iff₀ hpos).mp (min_le_right _ _)
    have hdisc : (q + kap) ^ 2 ≤ ((p1 + kap) - m) * ((p2 + kap) - m) := by
      have hm2_sq : 0 ≤ m ^ 2 := sq_nonneg m
      nlinarith
    have hp1m : 0 < (p1 + kap) - m := by
      have hm_half : m ≤ 1 / 2 := by nlinarith [hmPos]
      linarith [hp1nn, h1kap_le, hm_half]
    have hcs : 0 ≤ ((p1 + kap) - m) * (((p1 + kap) - m) * a ^ 2 + ((p2 + kap) - m) * b ^ 2 -
        2 * (q + kap) * a * b) := by
      have hid : ((p1 + kap) - m) * (((p1 + kap) - m) * a ^ 2 + ((p2 + kap) - m) * b ^ 2 -
          2 * (q + kap) * a * b) =
          (((p1 + kap) - m) * a - (q + kap) * b) ^ 2 +
          ((((p1 + kap) - m) * ((p2 + kap) - m) - (q + kap) ^ 2) * b ^ 2) := by
        ring
      rw [hid]
      exact add_nonneg (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr hdisc) (sq_nonneg b))
    have hge : 0 ≤ ((p1 + kap) - m) * a ^ 2 + ((p2 + kap) - m) * b ^ 2 -
        2 * (q + kap) * a * b :=
      nonneg_of_mul_nonneg_right hcs hp1m
    linarith
  have hab_norm : alphaMin * (‖u‖ ^ 2 + ‖v‖ ^ 2) ≤ a ^ 2 + b ^ 2 := by
    rw [ha2, hb2]
    have h1 : alphaMin ≤ S.alpha1 := min_le_left _ _
    have h2 : alphaMin ≤ S.alpha2 := min_le_right _ _
    nlinarith [sq_nonneg ‖u‖, sq_nonneg ‖v‖]
  have hcombine : m * alphaMin * (‖u‖ ^ 2 + ‖v‖ ^ 2) ≤
      |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im| +
      kap * |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| := by
    have hmul : m * alphaMin * (‖u‖ ^ 2 + ‖v‖ ^ 2) ≤ m * (a ^ 2 + b ^ 2) := by
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left hab_norm hmPos.le
    have hkap_re : kap * (a - b) ^ 2 ≤
        kap * |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| :=
      mul_le_mul_of_nonneg_left hre_lower hkapPos.le
    have hsum_quad : m * (a ^ 2 + b ^ 2) ≤
        (p1 * a ^ 2 + p2 * b ^ 2 - 2 * q * a * b) + kap * (a - b) ^ 2 := by
      have hid : (p1 + kap) * a ^ 2 + (p2 + kap) * b ^ 2 - 2 * (q + kap) * a * b =
          (p1 * a ^ 2 + p2 * b ^ 2 - 2 * q * a * b) + kap * (a - b) ^ 2 := by ring
      linarith [hquad_pos, hid]
    exact le_trans hmul (le_trans hsum_quad (add_le_add him_lower hkap_re))
  have hnorm_upper : |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im| +
      kap * |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| ≤
      (1 + kap) * ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ := by
    have him_le := Complex.abs_im_le_norm (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2))
    have hre_le := Complex.abs_re_le_norm (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2))
    have hmul_le : kap * |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| ≤
        kap * ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ :=
      mul_le_mul_of_nonneg_left hre_le hkapPos.le
    calc
      |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im| +
          kap * |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| ≤
        ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ +
          kap * ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ :=
        add_le_add him_le hmul_le
      _ = (1 + kap) * ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ := by ring
  rw [hnormSq]
  dsimp [c0]
  have h1kap : 0 < 1 + kap := by linarith
  have hrew : m * alphaMin / (1 + kap) * (‖u‖ ^ 2 + ‖v‖ ^ 2) =
      (m * alphaMin * (‖u‖ ^ 2 + ‖v‖ ^ 2)) / (1 + kap) := by ring
  rw [hrew, div_le_iff₀ h1kap]
  calc
    m * alphaMin * (‖u‖ ^ 2 + ‖v‖ ^ 2) ≤
        |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im| +
        kap * |(inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re| := hcombine
    _ ≤ (1 + kap) * ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ := hnorm_upper
    _ = ‖inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)‖ * (1 + kap) := by ring

end FaMathlib.FA5
