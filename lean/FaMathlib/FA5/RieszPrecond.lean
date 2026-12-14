import FaMathlib.Lib.OperatorBounds
import FaMathlib.FA5.FieldOfValues

namespace FaMathlib.FA5

open scoped RealInnerProductSpace

/-- Continuum-bridge parameters for indefinite multi-physics saddle systems (no axioms). -/
structure IndefiniteSaddleSystem where
  wavenumber : ℝ
  infsupBeta : ℝ
  continuityM : ℝ
  betaPos : 0 < infsupBeta
  continuityPos : 0 < continuityM

/-- Positive-definite Riesz-map equivalence bounds `c1 * ‖x‖^2 ≤ ⟪P x, x⟫`
    and `‖P x‖ ≤ c2 * ‖x‖` bound the Riesz condition factor `c2 / c1`. -/
theorem riesz_equivalence_norm_ratio {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H]
    (P : H →L[ℝ] H) {c1 c2 : ℝ} (hc1 : 0 < c1)
    (hlow : ∀ x : H, c1 * ‖x‖ ^ 2 ≤ ⟪P x, x⟫)
    (hupp : ∀ x : H, ‖P x‖ ≤ c2 * ‖x‖) (x : H) :
    c1 * ‖x‖ ≤ ‖P x‖ ∧ ‖P x‖ ≤ (c2 / c1) * (c1 * ‖x‖) := by
  refine ⟨FaMathlib.Lib.inner_coercive_to_norm_bound P hlow x, ?_⟩
  have hmul : (c2 / c1) * (c1 * ‖x‖) = c2 * ‖x‖ := by
    field_simp [hc1.ne']
  rw [hmul]
  exact hupp x

/-- Explicit null-vector witness for an indefinite skew-coupled saddle block once
    skew coupling meets or exceeds the shift margin:
    `η₁ α₂ + η₂ α₁ ≤ 2 ‖γ‖ √(α₁ α₂)`. -/
theorem skew_coupled_critical_null_vector {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] {A : H →L[ℂ] H} (S : SkewCoupledModes A)
    (hmarg : S.eta1 * S.alpha2 + S.eta2 * S.alpha1 ≤
      2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2)) :
    ∃ x : H, x ≠ 0 ∧ inner ℂ (A x) x = 0 := by
  by_cases hg0 : S.gamma = 0
  · have hsum_le : S.eta1 * S.alpha2 + S.eta2 * S.alpha1 ≤ 0 := by
      simpa [hg0] using hmarg
    have h1nn : 0 ≤ S.eta1 * S.alpha2 := mul_nonneg S.eta1Nonneg S.alpha2Pos.le
    have h2nn : 0 ≤ S.eta2 * S.alpha1 := mul_nonneg S.eta2Nonneg S.alpha1Pos.le
    have h1zero : S.eta1 * S.alpha2 = 0 := by linarith
    have h2zero : S.eta2 * S.alpha1 = 0 := by linarith
    have heta1 : S.eta1 = 0 := (mul_eq_zero.mp h1zero).resolve_right S.alpha2Pos.ne'
    have heta2 : S.eta2 = 0 := (mul_eq_zero.mp h2zero).resolve_right S.alpha1Pos.ne'
    let u : ℂ := ((Real.sqrt S.alpha2 : ℝ) : ℂ)
    let v : ℂ := ((Real.sqrt S.alpha1 : ℝ) : ℂ)
    let x : H := u • S.e1 + v • S.e2
    have hu_sq : ‖u‖ ^ 2 = S.alpha2 := by
      dsimp [u]
      rw [Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.sq_sqrt S.alpha2Pos.le]
    have hv_sq : ‖v‖ ^ 2 = S.alpha1 := by
      dsimp [v]
      rw [Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.sq_sqrt S.alpha1Pos.le]
    have hxne : x ≠ 0 := by
      intro hx0
      have hnsq := skew_coupled_norm_sq S u v
      change ‖x‖ ^ 2 = ‖u‖ ^ 2 + ‖v‖ ^ 2 at hnsq
      rw [hx0, norm_zero, zero_pow two_ne_zero, hu_sq, hv_sq] at hnsq
      linarith [S.alpha1Pos, S.alpha2Pos]
    have ⟨hre, him⟩ := skew_coupled_quadratic_form S u v
    have hre0 : (inner ℂ (A x) x).re = 0 := by
      change (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re = 0
      rw [hre, hu_sq, hv_sq]
      ring
    have him0 : (inner ℂ (A x) x).im = 0 := by
      change (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im = 0
      rw [him, heta1, heta2, hg0]
      simp
    exact ⟨x, hxne, Complex.ext hre0 him0⟩
  · let g : ℝ := ‖S.gamma‖
    have hgPos : 0 < g := norm_pos_iff.mpr hg0
    let r : ℝ := Real.sqrt (S.alpha1 * S.alpha2)
    have hrPos : 0 < r := Real.sqrt_pos.mpr (mul_pos S.alpha1Pos S.alpha2Pos)
    let s : ℝ := (S.eta1 * S.alpha2 + S.eta2 * S.alpha1) / (2 * g * r)
    have hdenomPos : 0 < 2 * g * r := by positivity
    have hsNonneg : 0 ≤ s := by
      dsimp [s]
      exact div_nonneg (add_nonneg (mul_nonneg S.eta1Nonneg S.alpha2Pos.le)
        (mul_nonneg S.eta2Nonneg S.alpha1Pos.le)) hdenomPos.le
    have hsLeOne : s ≤ 1 := by
      dsimp [s]
      rw [div_le_one hdenomPos]
      linarith
    have hcNonneg : 0 ≤ 1 - s ^ 2 := by nlinarith
    let c : ℝ := Real.sqrt (1 - s ^ 2)
    have hcSq : c ^ 2 = 1 - s ^ 2 := Real.sq_sqrt hcNonneg
    let z : ℂ := ⟨c, -s⟩
    have hzNormSq : ‖z‖ ^ 2 = 1 := by
      have hsq : ‖z‖ ^ 2 = Complex.normSq z := (Complex.normSq_eq_norm_sq z).symm
      rw [hsq, Complex.normSq_apply]
      dsimp [z]
      nlinarith [hcSq]
    let u : ℂ := ((Real.sqrt S.alpha2 : ℝ) : ℂ)
    let v : ℂ := ((Real.sqrt S.alpha1 / g : ℝ) : ℂ) * starRingEnd ℂ S.gamma * z
    let x : H := u • S.e1 + v • S.e2
    have hu_sq : ‖u‖ ^ 2 = S.alpha2 := by
      dsimp [u]
      rw [Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.sq_sqrt S.alpha2Pos.le]
    have hv_sq : ‖v‖ ^ 2 = S.alpha1 := by
      dsimp [v]
      rw [norm_mul, norm_mul, Complex.norm_conj]
      have hcoeff : ‖((Real.sqrt S.alpha1 / g : ℝ) : ℂ)‖ ^ 2 = S.alpha1 / g ^ 2 := by
        rw [Complex.norm_real, Real.norm_of_nonneg (div_nonneg (Real.sqrt_nonneg _) hgPos.le),
          div_pow, Real.sq_sqrt S.alpha1Pos.le]
      calc
        (‖((Real.sqrt S.alpha1 / g : ℝ) : ℂ)‖ * ‖S.gamma‖ * ‖z‖) ^ 2 =
            ‖((Real.sqrt S.alpha1 / g : ℝ) : ℂ)‖ ^ 2 * g ^ 2 * ‖z‖ ^ 2 := by
          dsimp [g]; ring
        _ = (S.alpha1 / g ^ 2) * g ^ 2 * 1 := by rw [hcoeff, hzNormSq]
        _ = S.alpha1 := by field_simp [hgPos.ne']
    have hxne : x ≠ 0 := by
      intro hx0
      have hnsq := skew_coupled_norm_sq S u v
      change ‖x‖ ^ 2 = ‖u‖ ^ 2 + ‖v‖ ^ 2 at hnsq
      rw [hx0, norm_zero, zero_pow two_ne_zero, hu_sq, hv_sq] at hnsq
      linarith [S.alpha1Pos, S.alpha2Pos]
    have ⟨hre, him⟩ := skew_coupled_quadratic_form S u v
    have hre0 : (inner ℂ (A x) x).re = 0 := by
      change (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).re = 0
      rw [hre, hu_sq, hv_sq]
      ring
    have him_prod : (S.gamma * starRingEnd ℂ u * v).im = -(S.eta1 * S.alpha2 + S.eta2 * S.alpha1) / 2 := by
      have hu_conj : starRingEnd ℂ u = ((Real.sqrt S.alpha2 : ℝ) : ℂ) := by
        dsimp [u]
        exact Complex.conj_ofReal _
      have hgg : S.gamma * starRingEnd ℂ S.gamma = ((g ^ 2 : ℝ) : ℂ) := by
        rw [Complex.mul_conj']
        dsimp [g]
        push_cast
        rfl
      have hprod : S.gamma * starRingEnd ℂ u * v = ((r * g : ℝ) : ℂ) * z := by
        dsimp [v]
        rw [hu_conj]
        have hrearr : S.gamma * ((Real.sqrt S.alpha2 : ℝ) : ℂ) *
            (((Real.sqrt S.alpha1 / g : ℝ) : ℂ) * starRingEnd ℂ S.gamma * z) =
            (((Real.sqrt S.alpha2 : ℝ) : ℂ) * ((Real.sqrt S.alpha1 / g : ℝ) : ℂ) *
              (S.gamma * starRingEnd ℂ S.gamma)) * z := by ring
        rw [hrearr, hgg]
        congr 1
        have hsqrt_mul : Real.sqrt S.alpha2 * Real.sqrt S.alpha1 = r := by
          dsimp [r]
          rw [← Real.sqrt_mul S.alpha2Pos.le, mul_comm S.alpha2 S.alpha1]
        have hreal : Real.sqrt S.alpha2 * (Real.sqrt S.alpha1 / g) * g ^ 2 = r * g := by
          calc
            Real.sqrt S.alpha2 * (Real.sqrt S.alpha1 / g) * g ^ 2 =
                (Real.sqrt S.alpha2 * Real.sqrt S.alpha1) * g := by field_simp [hgPos.ne']
            _ = r * g := by rw [hsqrt_mul]
        exact_mod_cast hreal
      rw [hprod]
      have him_z : (((r * g : ℝ) : ℂ) * z).im = (r * g) * (-s) := by
        simp [z, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im]
      rw [him_z]
      dsimp [s]
      field_simp [hgPos.ne', hrPos.ne']
    have him0 : (inner ℂ (A x) x).im = 0 := by
      change (inner ℂ (A (u • S.e1 + v • S.e2)) (u • S.e1 + v • S.e2)).im = 0
      rw [him, hu_sq, hv_sq, him_prod]
      ring
    exact ⟨x, hxne, Complex.ext hre0 him0⟩

/-- `L-FA5-002` Obstruction Theorem:
    Every strictly Hermitian SPD preconditioner `P : H →L[ℂ] H` (satisfying `ComplexRieszEquivalence P`)
    places `0` inside the `P`-inner-product field of values `W_P(P⁻¹ A)` once the skew coupling
    of an indefinite skew-coupled saddle block meets or exceeds its shift margin.
    This directly refutes `L-FA5-003` for any right-inverse `Pinv` of `P`. -/
theorem hermitian_spd_fov_origin_enclosure {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (P A : H →L[ℂ] H)
    (hP : ComplexRieszEquivalence P) (S : SkewCoupledModes A)
    (hmarg : S.eta1 * S.alpha2 + S.eta2 * S.alpha1 ≤
      2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2)) :
    (∃ x : H, x ≠ 0 ∧ 0 < (inner ℂ (P x) x).re ∧ inner ℂ (P x) x ≠ 0 ∧
      precondRayleighP P A x = 0) ∧
    inPrecondFOV P A 0 ∧
    (∀ Pinv : H →L[ℂ] H, (∀ y : H, P (Pinv y) = y) →
      ∃ x : H, x ≠ 0 ∧ 0 < (inner ℂ (P x) x).re ∧ inner ℂ (P x) x ≠ 0 ∧
        inner ℂ (P (Pinv (A x))) x / inner ℂ (P x) x = 0) := by
  obtain ⟨x, hxne, hxzero⟩ := skew_coupled_critical_null_vector S hmarg
  obtain ⟨hPrePos, hPne⟩ := riesz_inner_pos_of_ne_zero hP hxne
  have hray : precondRayleighP P A x = 0 := by
    simp [precondRayleighP, hxzero]
  refine ⟨⟨x, hxne, hPrePos, hPne, hray⟩, ⟨x, hxne, hray⟩, ?_⟩
  intro Pinv hinv
  refine ⟨x, hxne, hPrePos, hPne, ?_⟩
  rw [precondRayleighP_eq_inv_rayleigh P Pinv A hinv x, hray]

/-- High-wavenumber Helmholtz-saddle specialization of `L-FA5-002`:
    given an `IndefiniteSaddleSystem` whose wavenumber `k` exceeds structural/acoustic
    resonance `lam1` (`α₂ = k² - lam1 > 0`) and whose skew coupling exceeds the damping
    margin `(η₁ α₂ + η₂ α₁) / (2 √(α₁ α₂))`, EVERY strictly Hermitian SPD preconditioner `P`
    encloses `0 ∈ W_P(P⁻¹ A)`. -/
theorem hermitian_spd_high_wavenumber_obstruction {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sys : IndefiniteSaddleSystem)
    (P A : H →L[ℂ] H) (hP : ComplexRieszEquivalence P)
    (S : SkewCoupledModes A) (lam1 : ℝ)
    (hres : S.alpha2 = sys.wavenumber ^ 2 - lam1)
    (hcrit : S.eta1 * (sys.wavenumber ^ 2 - lam1) + S.eta2 * S.alpha1 ≤
      2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * (sys.wavenumber ^ 2 - lam1))) :
    inPrecondFOV P A 0 := by
  have hmarg : S.eta1 * S.alpha2 + S.eta2 * S.alpha1 ≤
      2 * ‖S.gamma‖ * Real.sqrt (S.alpha1 * S.alpha2) := by
    simpa [hres] using hcrit
  exact (hermitian_spd_fov_origin_enclosure P A hP S hmarg).2.1

end FaMathlib.FA5
