import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap
import FaMathlib.FA5.FieldOfValues
import FaMathlib.FA5.RieszPrecond

namespace FaMathlib.FA5

/-- Orthogonal two-block decomposition `H = ran(pi1) ⊕ ran(pi2)` of a complex Hilbert space. -/
structure OrthogonalBlockSplit (H : Type*) [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] where
  pi1 : H →L[ℂ] H
  pi2 : H →L[ℂ] H
  decomp : ∀ x : H, pi1 x + pi2 x = x
  orth : ∀ x y : H, inner ℂ (pi1 x) (pi2 y) = 0

namespace OrthogonalBlockSplit

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]

theorem orth_symm (sp : OrthogonalBlockSplit H) (x y : H) :
    inner ℂ (sp.pi2 x) (sp.pi1 y) = 0 := by
  rw [← inner_conj_symm, sp.orth, map_zero]

theorem pi1_pi2 (sp : OrthogonalBlockSplit H) (x : H) :
    sp.pi1 (sp.pi2 x) = 0 := by
  have hsub : sp.pi2 x - sp.pi2 (sp.pi2 x) = sp.pi1 (sp.pi2 x) := by
    have h := sp.decomp (sp.pi2 x)
    exact (eq_sub_iff_add_eq.mpr h).symm
  have hinner : inner ℂ (sp.pi1 (sp.pi2 x)) (sp.pi1 (sp.pi2 x)) = 0 := by
    calc
      inner ℂ (sp.pi1 (sp.pi2 x)) (sp.pi1 (sp.pi2 x)) =
          inner ℂ (sp.pi1 (sp.pi2 x)) (sp.pi2 x - sp.pi2 (sp.pi2 x)) := by rw [hsub]
      _ = inner ℂ (sp.pi1 (sp.pi2 x)) (sp.pi2 x) -
          inner ℂ (sp.pi1 (sp.pi2 x)) (sp.pi2 (sp.pi2 x)) := inner_sub_right _ _ _
      _ = 0 := by rw [sp.orth, sp.orth, sub_zero]
  exact inner_self_eq_zero.mp hinner

theorem pi2_pi2 (sp : OrthogonalBlockSplit H) (x : H) :
    sp.pi2 (sp.pi2 x) = sp.pi2 x := by
  have h := sp.decomp (sp.pi2 x)
  rw [sp.pi1_pi2, zero_add] at h
  exact h

theorem pi2_pi1 (sp : OrthogonalBlockSplit H) (x : H) :
    sp.pi2 (sp.pi1 x) = 0 := by
  have hsub : sp.pi1 x - sp.pi1 (sp.pi1 x) = sp.pi2 (sp.pi1 x) := by
    have h := sp.decomp (sp.pi1 x)
    exact (eq_sub_iff_add_eq'.mpr h).symm
  have hinner : inner ℂ (sp.pi2 (sp.pi1 x)) (sp.pi2 (sp.pi1 x)) = 0 := by
    calc
      inner ℂ (sp.pi2 (sp.pi1 x)) (sp.pi2 (sp.pi1 x)) =
          inner ℂ (sp.pi2 (sp.pi1 x)) (sp.pi1 x - sp.pi1 (sp.pi1 x)) := by rw [hsub]
      _ = inner ℂ (sp.pi2 (sp.pi1 x)) (sp.pi1 x) -
          inner ℂ (sp.pi2 (sp.pi1 x)) (sp.pi1 (sp.pi1 x)) := inner_sub_right _ _ _
      _ = 0 := by rw [sp.orth_symm, sp.orth_symm, sub_zero]
  exact inner_self_eq_zero.mp hinner

theorem pi1_pi1 (sp : OrthogonalBlockSplit H) (x : H) :
    sp.pi1 (sp.pi1 x) = sp.pi1 x := by
  have h := sp.decomp (sp.pi1 x)
  rw [sp.pi2_pi1, add_zero] at h
  exact h

theorem pi1_adjoint (sp : OrthogonalBlockSplit H) (x y : H) :
    inner ℂ (sp.pi1 x) y = inner ℂ x (sp.pi1 y) := by
  have hx := sp.decomp x
  have hy := sp.decomp y
  calc
    inner ℂ (sp.pi1 x) y = inner ℂ (sp.pi1 x) (sp.pi1 y + sp.pi2 y) := by rw [hy]
    _ = inner ℂ (sp.pi1 x) (sp.pi1 y) + inner ℂ (sp.pi1 x) (sp.pi2 y) := inner_add_right _ _ _
    _ = inner ℂ (sp.pi1 x) (sp.pi1 y) + inner ℂ (sp.pi2 x) (sp.pi1 y) := by
      rw [sp.orth, sp.orth_symm]
    _ = inner ℂ (sp.pi1 x + sp.pi2 x) (sp.pi1 y) := (inner_add_left _ _ _).symm
    _ = inner ℂ x (sp.pi1 y) := by rw [hx]

theorem pi2_adjoint (sp : OrthogonalBlockSplit H) (x y : H) :
    inner ℂ (sp.pi2 x) y = inner ℂ x (sp.pi2 y) := by
  have hx := sp.decomp x
  have hy := sp.decomp y
  calc
    inner ℂ (sp.pi2 x) y = inner ℂ (sp.pi2 x) (sp.pi1 y + sp.pi2 y) := by rw [hy]
    _ = inner ℂ (sp.pi2 x) (sp.pi1 y) + inner ℂ (sp.pi2 x) (sp.pi2 y) := inner_add_right _ _ _
    _ = inner ℂ (sp.pi1 x) (sp.pi2 y) + inner ℂ (sp.pi2 x) (sp.pi2 y) := by
      rw [sp.orth_symm, sp.orth]
    _ = inner ℂ (sp.pi1 x + sp.pi2 x) (sp.pi2 y) := (inner_add_left _ _ _).symm
    _ = inner ℂ x (sp.pi2 y) := by rw [hx]

theorem norm_sq_split (sp : OrthogonalBlockSplit H) (x : H) :
    ‖x‖ ^ 2 = ‖sp.pi1 x‖ ^ 2 + ‖sp.pi2 x‖ ^ 2 := by
  have hx := sp.decomp x
  have hinner : inner ℂ x x = inner ℂ (sp.pi1 x) (sp.pi1 x) + inner ℂ (sp.pi2 x) (sp.pi2 x) := by
    conv_lhs => rw [← hx]
    rw [inner_add_left, inner_add_right, inner_add_right, sp.orth, sp.orth_symm]
    ring
  have hre : (inner ℂ x x).re =
      (inner ℂ (sp.pi1 x) (sp.pi1 x)).re + (inner ℂ (sp.pi2 x) (sp.pi2 x)).re := by
    rw [hinner, Complex.add_re]
  rw [inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at hre
  norm_cast at hre

end OrthogonalBlockSplit

/-- Parameter-weighted Riesz map `R_τ = π₁ + τ • π₂` on an orthogonal block splitting. -/
noncomputable def weightedRieszMap {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) (τ : ℝ) : H →L[ℂ] H :=
  sp.pi1 + (τ : ℂ) • sp.pi2

theorem weightedRieszMap_inner {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) (τ : ℝ) (x y : H) :
    inner ℂ (weightedRieszMap sp τ x) y =
      inner ℂ (sp.pi1 x) (sp.pi1 y) + (τ : ℂ) * inner ℂ (sp.pi2 x) (sp.pi2 y) := by
  simp only [weightedRieszMap, FunLike.coe_add, FunLike.coe_smul,
    Pi.add_apply, Pi.smul_apply, inner_add_left, inner_smul_left, Complex.conj_ofReal]
  have h1 : inner ℂ (sp.pi1 x) y = inner ℂ (sp.pi1 x) (sp.pi1 y) := by
    conv_lhs => rw [← sp.decomp y]
    rw [inner_add_right, sp.orth, add_zero]
  have h2 : inner ℂ (sp.pi2 x) y = inner ℂ (sp.pi2 x) (sp.pi2 y) := by
    conv_lhs => rw [← sp.decomp y]
    rw [inner_add_right, sp.orth_symm, zero_add]
  rw [h1, h2]

theorem weightedRieszMap_self {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) (τ : ℝ) (x : H) :
    inner ℂ (weightedRieszMap sp τ x) x =
      ((‖sp.pi1 x‖ ^ 2 + τ * ‖sp.pi2 x‖ ^ 2 : ℝ) : ℂ) := by
  rw [weightedRieszMap_inner, inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K]
  apply Complex.ext
  · simp [Complex.add_re, Complex.mul_re]
  · simp [Complex.add_im, Complex.mul_im]

theorem weightedRieszMap_self_re {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) (τ : ℝ) (x : H) :
    (inner ℂ (weightedRieszMap sp τ x) x).re = ‖sp.pi1 x‖ ^ 2 + τ * ‖sp.pi2 x‖ ^ 2 := by
  rw [weightedRieszMap_self, Complex.ofReal_re]

theorem weightedRieszMap_cauchy_schwarz {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) {τ : ℝ} (hτ : 0 ≤ τ) (x y : H) :
    ‖inner ℂ (weightedRieszMap sp τ x) y‖ ≤
      Real.sqrt (inner ℂ (weightedRieszMap sp τ x) x).re *
      Real.sqrt (inner ℂ (weightedRieszMap sp τ y) y).re := by
  rw [weightedRieszMap_inner, weightedRieszMap_self_re, weightedRieszMap_self_re]
  have h1 : ‖inner ℂ (sp.pi1 x) (sp.pi1 y)‖ ≤ ‖sp.pi1 x‖ * ‖sp.pi1 y‖ := norm_inner_le_norm _ _
  have h2 : ‖(τ : ℂ) * inner ℂ (sp.pi2 x) (sp.pi2 y)‖ ≤
      (Real.sqrt τ * ‖sp.pi2 x‖) * (Real.sqrt τ * ‖sp.pi2 y‖) := by
    rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hτ]
    have hi : ‖inner ℂ (sp.pi2 x) (sp.pi2 y)‖ ≤ ‖sp.pi2 x‖ * ‖sp.pi2 y‖ := norm_inner_le_norm _ _
    have hsq : Real.sqrt τ * Real.sqrt τ = τ := Real.mul_self_sqrt hτ
    calc
      τ * ‖inner ℂ (sp.pi2 x) (sp.pi2 y)‖ ≤ τ * (‖sp.pi2 x‖ * ‖sp.pi2 y‖) :=
        mul_le_mul_of_nonneg_left hi hτ
      _ = (Real.sqrt τ * ‖sp.pi2 x‖) * (Real.sqrt τ * ‖sp.pi2 y‖) := by
        calc
          τ * (‖sp.pi2 x‖ * ‖sp.pi2 y‖) = (Real.sqrt τ * Real.sqrt τ) * (‖sp.pi2 x‖ * ‖sp.pi2 y‖) := by
            rw [hsq]
          _ = (Real.sqrt τ * ‖sp.pi2 x‖) * (Real.sqrt τ * ‖sp.pi2 y‖) := by ring
  have htri : ‖inner ℂ (sp.pi1 x) (sp.pi1 y) + (τ : ℂ) * inner ℂ (sp.pi2 x) (sp.pi2 y)‖ ≤
      ‖sp.pi1 x‖ * ‖sp.pi1 y‖ + (Real.sqrt τ * ‖sp.pi2 x‖) * (Real.sqrt τ * ‖sp.pi2 y‖) :=
    le_trans (norm_add_le _ _) (add_le_add h1 h2)
  set a1 := ‖sp.pi1 x‖
  set a2 := Real.sqrt τ * ‖sp.pi2 x‖
  set b1 := ‖sp.pi1 y‖
  set b2 := Real.sqrt τ * ‖sp.pi2 y‖
  have hcs_sq : (a1 * b1 + a2 * b2) ^ 2 ≤ (a1 ^ 2 + a2 ^ 2) * (b1 ^ 2 + b2 ^ 2) := by
    have hdiff : (a1 ^ 2 + a2 ^ 2) * (b1 ^ 2 + b2 ^ 2) - (a1 * b1 + a2 * b2) ^ 2 =
        (a1 * b2 - a2 * b1) ^ 2 := by ring
    nlinarith [sq_nonneg (a1 * b2 - a2 * b1)]
  have ha_eq : a1 ^ 2 + a2 ^ 2 = ‖sp.pi1 x‖ ^ 2 + τ * ‖sp.pi2 x‖ ^ 2 := by
    dsimp [a1, a2]
    rw [mul_pow, Real.sq_sqrt hτ]
  have hb_eq : b1 ^ 2 + b2 ^ 2 = ‖sp.pi1 y‖ ^ 2 + τ * ‖sp.pi2 y‖ ^ 2 := by
    dsimp [b1, b2]
    rw [mul_pow, Real.sq_sqrt hτ]
  have hcs : a1 * b1 + a2 * b2 ≤
      Real.sqrt (‖sp.pi1 x‖ ^ 2 + τ * ‖sp.pi2 x‖ ^ 2) *
      Real.sqrt (‖sp.pi1 y‖ ^ 2 + τ * ‖sp.pi2 y‖ ^ 2) := by
    rw [← ha_eq, ← hb_eq, ← Real.sqrt_mul (add_nonneg (sq_nonneg a1) (sq_nonneg a2))]
    exact Real.le_sqrt_of_sq_le hcs_sq
  exact le_trans htri hcs

/-- The `τ`-weighted Riesz map `R_τ = π₁ + τ • π₂` defines a `ComplexRieszEquivalence`
    with equivalence constants `c₁ = min 1 τ` and `c₂ = max 1 τ`. -/
noncomputable def weightedRieszEquivalence {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) {τ : ℝ} (hτ : 0 < τ) :
    ComplexRieszEquivalence (weightedRieszMap sp τ) where
  c1 := min 1 τ
  c2 := max 1 τ
  c1Pos := lt_min zero_lt_one hτ
  c1LeC2 := le_trans (min_le_left 1 τ) (le_max_left 1 τ)
  realDiag x := by rw [weightedRieszMap_self, Complex.ofReal_im]
  lowerBound x := by
    rw [weightedRieszMap_self_re, sp.norm_sq_split x]
    have h1 : min 1 τ ≤ 1 := min_le_left 1 τ
    have h2 : min 1 τ ≤ τ := min_le_right 1 τ
    nlinarith [sq_nonneg ‖sp.pi1 x‖, sq_nonneg ‖sp.pi2 x‖]
  upperBound x := by
    rw [weightedRieszMap_self_re, sp.norm_sq_split x]
    have h1 : (1 : ℝ) ≤ max 1 τ := le_max_left 1 τ
    have h2 : τ ≤ max 1 τ := le_max_right 1 τ
    nlinarith [sq_nonneg ‖sp.pi1 x‖, sq_nonneg ‖sp.pi2 x‖]

/-- Explicit block `2×2` operator system `A = A₁₁ + B₁₂ + B₂₁ + A₂₂` and its lower-triangular
    Schur-complement preconditioner `M_L = A₁₁ + B₂₁ + S_hat` on `sp : OrthogonalBlockSplit H`. -/
structure Block2x2SchurData {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H) where
  A11 : H →L[ℂ] H
  B12 : H →L[ℂ] H
  B21 : H →L[ℂ] H
  A22 : H →L[ℂ] H
  A11_inv : H →L[ℂ] H
  S_hat_inv : H →L[ℂ] H
  A11_ran : ∀ x : H, sp.pi2 (A11 x) = 0
  B12_ran : ∀ x : H, sp.pi2 (B12 x) = 0
  B21_ran : ∀ x : H, sp.pi1 (B21 x) = 0
  A22_ran : ∀ x : H, sp.pi1 (A22 x) = 0
  A11_dom : ∀ x : H, A11 (sp.pi2 x) = 0
  B12_dom : ∀ x : H, B12 (sp.pi1 x) = 0
  B21_dom : ∀ x : H, B21 (sp.pi2 x) = 0
  A22_dom : ∀ x : H, A22 (sp.pi1 x) = 0
  A11_inv_ran : ∀ x : H, sp.pi2 (A11_inv x) = 0
  A11_inv_dom : ∀ x : H, A11_inv (sp.pi2 x) = 0
  A11_inv_left : ∀ x : H, A11_inv (A11 (sp.pi1 x)) = sp.pi1 x
  S_hat_inv_ran : ∀ x : H, sp.pi1 (S_hat_inv x) = 0
  S_hat_inv_dom : ∀ x : H, S_hat_inv (sp.pi1 x) = 0

namespace Block2x2SchurData

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H]
variable {sp : OrthogonalBlockSplit H}

def totalOp (D : Block2x2SchurData sp) : H →L[ℂ] H :=
  D.A11 + D.B12 + D.B21 + D.A22

def schurComp (D : Block2x2SchurData sp) : H →L[ℂ] H :=
  D.A22 - D.B21.comp (D.A11_inv.comp D.B12)

def lowerPrecondInv (D : Block2x2SchurData sp) : H →L[ℂ] H :=
  D.A11_inv - D.S_hat_inv.comp (D.B21.comp D.A11_inv) + D.S_hat_inv

/-- Exact algebraic block factorization of the lower-triangular Schur preconditioner:
    `M_L⁻¹ A x = π₁ x + (A₁₁⁻¹ B₁₂)(π₂ x) + (S_hat⁻¹ S)(π₂ x)`. -/
theorem lower_schur_factorization (D : Block2x2SchurData sp) (x : H) :
    D.lowerPrecondInv (D.totalOp x) =
      sp.pi1 x + (D.A11_inv.comp D.B12) (sp.pi2 x) + (D.S_hat_inv.comp D.schurComp) (sp.pi2 x) := by
  have hx := sp.decomp x
  have hA11 : D.A11 x = D.A11 (sp.pi1 x) := by
    conv_lhs => rw [← hx]
    rw [map_add, D.A11_dom, add_zero]
  have hB12 : D.B12 x = D.B12 (sp.pi2 x) := by
    conv_lhs => rw [← hx]
    rw [map_add, D.B12_dom, zero_add]
  have hB21 : D.B21 x = D.B21 (sp.pi1 x) := by
    conv_lhs => rw [← hx]
    rw [map_add, D.B21_dom, add_zero]
  have hA22 : D.A22 x = D.A22 (sp.pi2 x) := by
    conv_lhs => rw [← hx]
    rw [map_add, D.A22_dom, zero_add]
  have h1_A11 : D.A11_inv (D.A11 x) = sp.pi1 x := by
    rw [hA11, D.A11_inv_left]
  have h1_B21 : D.A11_inv (D.B21 x) = 0 := by
    have hp := sp.decomp (D.B21 x)
    rw [D.B21_ran, zero_add] at hp
    rw [← hp, D.A11_inv_dom]
  have h1_A22 : D.A11_inv (D.A22 x) = 0 := by
    have hp := sp.decomp (D.A22 x)
    rw [D.A22_ran, zero_add] at hp
    rw [← hp, D.A11_inv_dom]
  have h2_A11 : D.S_hat_inv (D.A11 x) = 0 := by
    have hp := sp.decomp (D.A11 x)
    rw [D.A11_ran, add_zero] at hp
    rw [← hp, D.S_hat_inv_dom]
  have h2_B12 : D.S_hat_inv (D.B12 x) = 0 := by
    have hp := sp.decomp (D.B12 x)
    rw [D.B12_ran, add_zero] at hp
    rw [← hp, D.S_hat_inv_dom]
  have hy_A11 : D.A11_inv (D.totalOp x) = sp.pi1 x + (D.A11_inv.comp D.B12) (sp.pi2 x) := by
    simp only [totalOp, FunLike.coe_add, Pi.add_apply, map_add,
      h1_A11, h1_B21, h1_A22, hB12, ContinuousLinearMap.comp_apply]
    abel
  have hy_S : D.S_hat_inv (D.totalOp x) =
      D.S_hat_inv (D.B21 (sp.pi1 x)) + D.S_hat_inv (D.A22 (sp.pi2 x)) := by
    simp only [totalOp, FunLike.coe_add, Pi.add_apply, map_add,
      h2_A11, h2_B12, hB21, hA22]
    abel
  simp only [lowerPrecondInv, schurComp, FunLike.coe_add, FunLike.coe_sub,
    Pi.add_apply, Pi.sub_apply, ContinuousLinearMap.comp_apply, map_sub]
  simp only [ContinuousLinearMap.comp_apply] at hy_A11
  rw [hy_A11, map_add, map_add, hy_S]
  abel

end Block2x2SchurData

/-- Infinite-dimensional impedance-damped shifted-Schur coercivity theorem (no normality or
    finite-dimension assumption required): if `S` has physical impedance `(inner ℂ (S w) w).im ≥ η ‖w‖²`
    with `η > 0` and `S_hat = S - (i * σ) • id` (`σ ≥ 0`) has two-sided inverse `S_hat_inv`,
    then `Q = S_hat_inv ∘L S` is a unit contraction `‖Q v‖ ≤ ‖v‖` and uniformly accretive with
    `(η / (η + σ)) * ‖v‖² ≤ (inner ℂ (Q v) v).re`. -/
theorem shifted_impedance_operator_coercive {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (S S_hat_inv : H →L[ℂ] H) {η σ : ℝ}
    (hη : 0 < η) (hσ : 0 ≤ σ)
    (himp : ∀ w : H, η * ‖w‖ ^ 2 ≤ (inner ℂ (S w) w).im)
    (hinv_r : ∀ v : H,
      (S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) (S_hat_inv v) = v)
    (hinv_l : ∀ w : H,
      S_hat_inv ((S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) w) = w) :
    (∀ v : H, ‖(S_hat_inv.comp S) v‖ ≤ ‖v‖) ∧
    (∀ v : H, (η / (η + σ)) * ‖v‖ ^ 2 ≤ (inner ℂ ((S_hat_inv.comp S) v) v).re) := by
  let S_hat : H →L[ℂ] H := S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H
  have hcomm : ∀ v : H, S_hat_inv (S v) = S (S_hat_inv v) := by
    intro v
    have h1 : S_hat (S (S_hat_inv v)) = S (S_hat (S_hat_inv v)) := by
      simp only [S_hat, FunLike.coe_sub, FunLike.coe_smul,
        ContinuousLinearMap.coe_id', Pi.sub_apply, Pi.smul_apply, id_eq, map_sub, map_smul]
    rw [hinv_r v] at h1
    calc
      S_hat_inv (S v) = S_hat_inv (S_hat (S (S_hat_inv v))) := by rw [h1]
      _ = S (S_hat_inv v) := hinv_l (S (S_hat_inv v))
  have h_ident : ∀ w : H,
      (inner ℂ (S w) (S_hat w)).re = ‖S w‖ ^ 2 + σ * (inner ℂ (S w) w).im ∧
      ‖S_hat w‖ ^ 2 = ‖S w‖ ^ 2 + σ ^ 2 * ‖w‖ ^ 2 + 2 * σ * (inner ℂ (S w) w).im := by
    intro w
    have hShat_w : S_hat w = S w - (Complex.I * (σ : ℂ)) • w := by
      simp [S_hat]
    have hre : (inner ℂ (S w) (S_hat w)).re = ‖S w‖ ^ 2 + σ * (inner ℂ (S w) w).im := by
      have hself_re : (inner ℂ (S w) (S w)).re = ‖S w‖ ^ 2 := by
        rw [inner_self_eq_norm_sq_to_K]
        norm_cast
      rw [hShat_w, inner_sub_right, inner_smul_right, Complex.sub_re, hself_re]
      simp [Complex.mul_re]
    have hnorm : ‖S_hat w‖ ^ 2 = ‖S w‖ ^ 2 + σ ^ 2 * ‖w‖ ^ 2 + 2 * σ * (inner ℂ (S w) w).im := by
      rw [hShat_w, norm_sub_sq (𝕜 := ℂ) (S w) ((Complex.I * (σ : ℂ)) • w)]
      have hcross : (inner ℂ (S w) ((Complex.I * (σ : ℂ)) • w)).re =
          -σ * (inner ℂ (S w) w).im := by
        rw [inner_smul_right]
        simp [Complex.mul_re]
      have hsmul : ‖(Complex.I * (σ : ℂ)) • w‖ ^ 2 = σ ^ 2 * ‖w‖ ^ 2 := by
        rw [norm_smul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
          Real.norm_of_nonneg hσ, mul_pow]
      have hre_inner : (RCLike.re (inner ℂ (S w) ((Complex.I * (σ : ℂ)) • w))) =
          -σ * (inner ℂ (S w) w).im := hcross
      rw [hre_inner, hsmul]
      ring
    exact ⟨hre, hnorm⟩
  constructor
  · intro v
    let w := S_hat_inv v
    have hv : S_hat w = v := hinv_r v
    have hQv : (S_hat_inv.comp S) v = S w := by
      simpa [ContinuousLinearMap.comp_apply] using hcomm v
    have hnorm := (h_ident w).2
    rw [hv] at hnorm
    have him : 0 ≤ (inner ℂ (S w) w).im := le_trans (mul_nonneg hη.le (sq_nonneg _)) (himp w)
    have hsq : ‖S w‖ ^ 2 ≤ ‖v‖ ^ 2 := by
      nlinarith [sq_nonneg σ, sq_nonneg ‖w‖]
    rw [hQv]
    exact le_of_sq_le_sq hsq (norm_nonneg v)
  · intro v
    let w := S_hat_inv v
    have hv : S_hat w = v := hinv_r v
    have hQv : (S_hat_inv.comp S) v = S w := by
      simpa [ContinuousLinearMap.comp_apply] using hcomm v
    have ⟨hre, hnorm⟩ := h_ident w
    rw [hv] at hre hnorm
    rw [hQv, hre, hnorm]
    have hy_low : η * ‖w‖ ^ 2 ≤ (inner ℂ (S w) w).im := himp w
    have hy_upp : (inner ℂ (S w) w).im ≤ ‖S w‖ * ‖w‖ := by
      have h1 : |(inner ℂ (S w) w).im| ≤ ‖inner ℂ (S w) w‖ := Complex.abs_im_le_norm _
      have h2 : ‖inner ℂ (S w) w‖ ≤ ‖S w‖ * ‖w‖ := norm_inner_le_norm _ _
      exact le_trans (le_abs_self _) (le_trans h1 h2)
    have ha_ge : η * ‖w‖ ≤ ‖S w‖ := by
      by_cases hw0 : ‖w‖ = 0
      · rw [hw0, mul_zero]; exact norm_nonneg _
      · have hwpos : 0 < ‖w‖ := lt_of_le_of_ne (norm_nonneg w) (Ne.symm hw0)
        have h1 : η * ‖w‖ * ‖w‖ ≤ ‖S w‖ * ‖w‖ := by nlinarith
        exact le_of_mul_le_mul_right h1 hwpos
    have hησ_pos : 0 < η + σ := by linarith
    rw [div_mul_eq_mul_div, div_le_iff₀ hησ_pos]
    have hnum_ge : 0 ≤ σ * ‖S w‖ ^ 2 - η * σ ^ 2 * ‖w‖ ^ 2 +
        σ * (σ - η) * (inner ℂ (S w) w).im := by
      by_cases hsig : η ≤ σ
      · have h1 : σ * (σ - η) * (η * ‖w‖ ^ 2) ≤ σ * (σ - η) * (inner ℂ (S w) w).im := by
          apply mul_le_mul_of_nonneg_left hy_low
          exact mul_nonneg hσ (sub_nonneg.mpr hsig)
        have h2 : η ^ 2 * ‖w‖ ^ 2 ≤ ‖S w‖ ^ 2 := by
          have hmul : (η * ‖w‖) ^ 2 ≤ ‖S w‖ ^ 2 :=
            sq_le_sq' (by linarith [mul_nonneg hη.le (norm_nonneg w), norm_nonneg (S w)]) ha_ge
          linarith
        nlinarith
      · have hsig_lt : σ - η ≤ 0 := by linarith
        have h1 : σ * (σ - η) * (‖S w‖ * ‖w‖) ≤ σ * (σ - η) * (inner ℂ (S w) w).im := by
          exact mul_le_mul_of_nonpos_left hy_upp (mul_nonpos_of_nonneg_of_nonpos hσ hsig_lt)
        have h2 : 0 ≤ σ * (‖S w‖ - η * ‖w‖) * (‖S w‖ + σ * ‖w‖) := by
          exact mul_nonneg (mul_nonneg hσ (sub_nonneg.mpr ha_ge))
            (add_nonneg (norm_nonneg _) (mul_nonneg hσ (norm_nonneg _)))
        linarith
    linarith

/-- Subspace version of `shifted_impedance_operator_coercive` on `ran(sp.pi2)` for the
    Schur complement `S` and shifted Schur preconditioner `S_hat = S - (i * σ) • sp.pi2`. -/
theorem shifted_impedance_subspace_coercive {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (S S_hat_inv : H →L[ℂ] H) {η σ : ℝ}
    (hη : 0 < η) (hσ : 0 ≤ σ)
    (hS_ran : ∀ x : H, sp.pi1 (S x) = 0)
    (hS_dom : ∀ x : H, S (sp.pi1 x) = 0)
    (himp : ∀ x : H, η * ‖sp.pi2 x‖ ^ 2 ≤ (inner ℂ (S (sp.pi2 x)) (sp.pi2 x)).im)
    (hinv_r : ∀ x : H,
      (S - (Complex.I * (σ : ℂ)) • sp.pi2) (S_hat_inv (sp.pi2 x)) = sp.pi2 x)
    (hinv_l : ∀ x : H,
      S_hat_inv ((S - (Complex.I * (σ : ℂ)) • sp.pi2) (sp.pi2 x)) = sp.pi2 x) :
    (∀ x : H, ‖(S_hat_inv.comp S) (sp.pi2 x)‖ ≤ ‖sp.pi2 x‖) ∧
    (∀ x : H, (η / (η + σ)) * ‖sp.pi2 x‖ ^ 2 ≤
      (inner ℂ ((S_hat_inv.comp S) (sp.pi2 x)) (sp.pi2 x)).re) := by
  let S_hat : H →L[ℂ] H := S - (Complex.I * (σ : ℂ)) • sp.pi2
  have hS_pres : ∀ y : H, sp.pi2 (S y) = S y := by
    intro y
    have hp := sp.decomp (S y)
    rw [hS_ran y, zero_add] at hp
    exact hp
  have hS_on2 : ∀ y : H, S (sp.pi2 y) = S y := by
    intro y
    have hp := sp.decomp y
    conv_rhs => rw [← hp]
    rw [map_add, hS_dom y, zero_add]
  have hcomm : ∀ x : H, S_hat_inv (S (sp.pi2 x)) = S (S_hat_inv (sp.pi2 x)) := by
    intro x
    let w := S_hat_inv (sp.pi2 x)
    have hw_pi2 : sp.pi2 (S w) = S w := hS_pres w
    have hShat_Sw : S_hat (S w) = S (S_hat w) := by
      simp only [S_hat, FunLike.coe_sub, FunLike.coe_smul,
        Pi.sub_apply, Pi.smul_apply, map_sub, map_smul, hw_pi2]
      congr 1
      rw [hS_on2 w]
    have hSw_pi2 : S (sp.pi2 x) = sp.pi2 (S (sp.pi2 x)) := (hS_pres (sp.pi2 x)).symm
    have hw_eq : S_hat w = sp.pi2 x := hinv_r x
    have hleft : S_hat_inv (S_hat (S w)) = S_hat_inv (S_hat (sp.pi2 (S w))) := by
      rw [hw_pi2]
    have h_l_Sw : S_hat_inv (S_hat (S w)) = S w := by
      rw [hleft]
      simpa [S_hat, hw_pi2] using hinv_l (S w)
    calc
      S_hat_inv (S (sp.pi2 x)) = S_hat_inv (S (S_hat w)) := by rw [hw_eq]
      _ = S_hat_inv (S_hat (S w)) := by rw [hShat_Sw]
      _ = S w := h_l_Sw
  have h_ident : ∀ x : H,
      let w := S_hat_inv (sp.pi2 x)
      (inner ℂ (S w) (S_hat w)).re = ‖S w‖ ^ 2 + σ * (inner ℂ (S w) w).im ∧
      ‖S_hat w‖ ^ 2 = ‖S w‖ ^ 2 + σ ^ 2 * ‖sp.pi2 w‖ ^ 2 + 2 * σ * (inner ℂ (S w) w).im := by
    intro x
    let w := S_hat_inv (sp.pi2 x)
    have hShat_w : S_hat w = S w - (Complex.I * (σ : ℂ)) • sp.pi2 w := by
      simp [S_hat]
    have hSw_w : inner ℂ (S w) (sp.pi2 w) = inner ℂ (S w) w := by
      have hdec : inner ℂ (S w) w = inner ℂ (S w) (sp.pi1 w + sp.pi2 w) := by rw [sp.decomp w]
      rw [hdec, inner_add_right]
      have h0 : inner ℂ (S w) (sp.pi1 w) = 0 := by
        rw [← hS_pres w]
        exact sp.orth_symm (S w) w
      rw [h0, zero_add]
    have hre : (inner ℂ (S w) (S_hat w)).re = ‖S w‖ ^ 2 + σ * (inner ℂ (S w) w).im := by
      have hself_re : (inner ℂ (S w) (S w)).re = ‖S w‖ ^ 2 := by
        rw [inner_self_eq_norm_sq_to_K]
        norm_cast
      rw [hShat_w, inner_sub_right, inner_smul_right, hSw_w, Complex.sub_re, hself_re]
      simp [Complex.mul_re]
    have hnorm : ‖S_hat w‖ ^ 2 =
        ‖S w‖ ^ 2 + σ ^ 2 * ‖sp.pi2 w‖ ^ 2 + 2 * σ * (inner ℂ (S w) w).im := by
      rw [hShat_w, norm_sub_sq (𝕜 := ℂ) (S w) ((Complex.I * (σ : ℂ)) • sp.pi2 w)]
      have hcross : (inner ℂ (S w) ((Complex.I * (σ : ℂ)) • sp.pi2 w)).re =
          -σ * (inner ℂ (S w) w).im := by
        rw [inner_smul_right, hSw_w]
        simp [Complex.mul_re]
      have hsmul : ‖(Complex.I * (σ : ℂ)) • sp.pi2 w‖ ^ 2 = σ ^ 2 * ‖sp.pi2 w‖ ^ 2 := by
        rw [norm_smul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
          Real.norm_of_nonneg hσ, mul_pow]
      have hre_inner : (RCLike.re (inner ℂ (S w) ((Complex.I * (σ : ℂ)) • sp.pi2 w))) =
          -σ * (inner ℂ (S w) w).im := hcross
      rw [hre_inner, hsmul]
      ring
    exact ⟨hre, hnorm⟩
  constructor
  · intro x
    let w := S_hat_inv (sp.pi2 x)
    have hv : S_hat w = sp.pi2 x := hinv_r x
    have hQv : (S_hat_inv.comp S) (sp.pi2 x) = S w := by
      simpa [ContinuousLinearMap.comp_apply] using hcomm x
    have hnorm := (h_ident x).2
    rw [hv] at hnorm
    have hw_im : inner ℂ (S w) w = inner ℂ (S (sp.pi2 w)) (sp.pi2 w) := by
      have hdec : inner ℂ (S w) w = inner ℂ (S (sp.pi2 w)) (sp.pi1 w + sp.pi2 w) := by
        rw [hS_on2 w, sp.decomp w]
      rw [hdec, inner_add_right]
      have h0 : inner ℂ (S (sp.pi2 w)) (sp.pi1 w) = 0 := by
        rw [← hS_pres (sp.pi2 w)]
        exact sp.orth_symm _ _
      rw [h0, zero_add]
    have him : 0 ≤ (inner ℂ (S w) w).im := by
      rw [hw_im]
      exact le_trans (mul_nonneg hη.le (sq_nonneg _)) (himp w)
    have hsq : ‖S w‖ ^ 2 ≤ ‖sp.pi2 x‖ ^ 2 := by
      nlinarith [sq_nonneg σ, sq_nonneg ‖sp.pi2 w‖]
    rw [hQv]
    exact le_of_sq_le_sq hsq (norm_nonneg _)
  · intro x
    let w := S_hat_inv (sp.pi2 x)
    have hv : S_hat w = sp.pi2 x := hinv_r x
    have hQv : (S_hat_inv.comp S) (sp.pi2 x) = S w := by
      simpa [ContinuousLinearMap.comp_apply] using hcomm x
    have ⟨hre, hnorm⟩ := h_ident x
    rw [hv] at hre hnorm
    rw [hQv, hre, hnorm]
    have hw_im : inner ℂ (S w) w = inner ℂ (S (sp.pi2 w)) (sp.pi2 w) := by
      have hdec : inner ℂ (S w) w = inner ℂ (S (sp.pi2 w)) (sp.pi1 w + sp.pi2 w) := by
        rw [hS_on2 w, sp.decomp w]
      rw [hdec, inner_add_right]
      have h0 : inner ℂ (S (sp.pi2 w)) (sp.pi1 w) = 0 := by
        rw [← hS_pres (sp.pi2 w)]
        exact sp.orth_symm _ _
      rw [h0, zero_add]
    have hy_low : η * ‖sp.pi2 w‖ ^ 2 ≤ (inner ℂ (S w) w).im := by
      rw [hw_im]
      exact himp w
    have hy_upp : (inner ℂ (S w) w).im ≤ ‖S w‖ * ‖sp.pi2 w‖ := by
      have hSw_pi2 : inner ℂ (S w) w = inner ℂ (S w) (sp.pi2 w) := by
        have hdec : inner ℂ (S w) w = inner ℂ (S w) (sp.pi1 w + sp.pi2 w) := by rw [sp.decomp w]
        rw [hdec, inner_add_right]
        have h0 : inner ℂ (S w) (sp.pi1 w) = 0 := by
          rw [← hS_pres w]
          exact sp.orth_symm _ _
        rw [h0, zero_add]
      rw [hSw_pi2]
      have h1 : |(inner ℂ (S w) (sp.pi2 w)).im| ≤ ‖inner ℂ (S w) (sp.pi2 w)‖ :=
        Complex.abs_im_le_norm _
      have h2 : ‖inner ℂ (S w) (sp.pi2 w)‖ ≤ ‖S w‖ * ‖sp.pi2 w‖ := norm_inner_le_norm _ _
      exact le_trans (le_abs_self _) (le_trans h1 h2)
    have ha_ge : η * ‖sp.pi2 w‖ ≤ ‖S w‖ := by
      by_cases hw0 : ‖sp.pi2 w‖ = 0
      · rw [hw0, mul_zero]; exact norm_nonneg _
      · have hwpos : 0 < ‖sp.pi2 w‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hw0)
        have h1 : η * ‖sp.pi2 w‖ * ‖sp.pi2 w‖ ≤ ‖S w‖ * ‖sp.pi2 w‖ := by nlinarith
        exact le_of_mul_le_mul_right h1 hwpos
    have hησ_pos : 0 < η + σ := by linarith
    rw [div_mul_eq_mul_div, div_le_iff₀ hησ_pos]
    have hnum_ge : 0 ≤ σ * ‖S w‖ ^ 2 - η * σ ^ 2 * ‖sp.pi2 w‖ ^ 2 +
        σ * (σ - η) * (inner ℂ (S w) w).im := by
      by_cases hsig : η ≤ σ
      · have h1 : σ * (σ - η) * (η * ‖sp.pi2 w‖ ^ 2) ≤ σ * (σ - η) * (inner ℂ (S w) w).im := by
          apply mul_le_mul_of_nonneg_left hy_low
          exact mul_nonneg hσ (sub_nonneg.mpr hsig)
        have h2 : η ^ 2 * ‖sp.pi2 w‖ ^ 2 ≤ ‖S w‖ ^ 2 := by
          have hmul : (η * ‖sp.pi2 w‖) ^ 2 ≤ ‖S w‖ ^ 2 :=
            sq_le_sq' (by linarith [mul_nonneg hη.le (norm_nonneg (sp.pi2 w)), norm_nonneg (S w)]) ha_ge
          linarith
        nlinarith
      · have hsig_lt : σ - η ≤ 0 := by linarith
        have h1 : σ * (σ - η) * (‖S w‖ * ‖sp.pi2 w‖) ≤ σ * (σ - η) * (inner ℂ (S w) w).im := by
          exact mul_le_mul_of_nonpos_left hy_upp (mul_nonpos_of_nonneg_of_nonpos hσ hsig_lt)
        have h2 : 0 ≤ σ * (‖S w‖ - η * ‖sp.pi2 w‖) * (‖S w‖ + σ * ‖sp.pi2 w‖) := by
          exact mul_nonneg (mul_nonneg hσ (sub_nonneg.mpr ha_ge))
            (add_nonneg (norm_nonneg _) (mul_nonneg hσ (norm_nonneg _)))
        linarith
    linarith

/-- Sharp `L-FA5-005` Constructive Theorem:
    For any block upper-triangular preconditioned operator `T x = π₁ x + C (π₂ x) + Q (π₂ x)`
    (such as `M_L⁻¹ A` from `Block2x2SchurData`), if `Q` is rotated-coercive in phase `ω`
    (`‖ω‖ = 1`, `p = ω.re > 0`, margin `δ_S > 0`) and the Riesz weight satisfies the sharp threshold
    `τ > c_coup² / (4 * p * δ_S)`, then in the `R_τ = π₁ + τ • π₂` inner product:
    1. `T` has uniform rotated coercivity `δ_eff > 0` in the `R_τ`-metric,
    2. `precondRayleighP R_τ (R_τ ∘L T) x` stays at distance `≥ δ_eff` from `0` (`0 ∉ W_{R_τ}(T)`),
    3. `elman_starkov_fov_distance_bound` yields an explicit GMRES contraction ratio bound. -/
theorem schur_weighted_riesz_rotated_coercivity {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T C Q : H →L[ℂ] H) {phase : ℂ} {deltaS c_coup M_Q tau : ℝ}
    (hT : ∀ x : H, T x = sp.pi1 x + C (sp.pi2 x) + Q (sp.pi2 x))
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (hQ_ran : ∀ x : H, sp.pi1 (Q x) = 0)
    (hphase : ‖phase‖ = 1)
    (hp : 0 < phase.re)
    (hδS : 0 < deltaS)
    (hc_nn : 0 ≤ c_coup)
    (hMQ_nn : 0 ≤ M_Q)
    (hτ_pos : 0 < tau)
    (hQ_coer : ∀ x : H, deltaS * ‖sp.pi2 x‖ ^ 2 ≤ (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re)
    (hC_bound : ∀ x : H, ‖C (sp.pi2 x)‖ ≤ c_coup * ‖sp.pi2 x‖)
    (hQ_bound : ∀ x : H, ‖Q (sp.pi2 x)‖ ≤ M_Q * ‖sp.pi2 x‖)
    (hτ_thresh : c_coup ^ 2 / (4 * phase.re * deltaS) < tau) :
    let R := weightedRieszMap sp tau
    let deltaEff := (phase.re + deltaS - Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau)) / 2
    let MEff := max 1 M_Q + c_coup / Real.sqrt tau
    (0 < deltaEff ∧ deltaEff ≤ MEff) ∧
    (∀ x : H, deltaEff * (inner ℂ (R x) x).re ≤ (phase * inner ℂ (R (T x)) x).re) ∧
    (∀ x : H, x ≠ 0 →
      deltaEff ≤ (phase * precondRayleighP R (R.comp T) x).re ∧
      deltaEff ≤ ‖precondRayleighP R (R.comp T) x‖) ∧
    (¬ inPrecondFOV R (R.comp T) 0) ∧
    (∀ x y : H, ‖inner ℂ (R (T x)) y‖ ≤
      MEff * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re) ∧
    (0 < (min 1 tau / max 1 tau) * ((deltaEff * min 1 tau) / (MEff * max 1 tau)) ∧
      (min 1 tau / max 1 tau) * ((deltaEff * min 1 tau) / (MEff * max 1 tau)) ≤ 1) := by
  intro R deltaEff MEff
  have hdisc_pos : 0 < 4 * phase.re * deltaS := by positivity
  have htau_mul : c_coup ^ 2 < 4 * phase.re * deltaS * tau := by
    rw [div_lt_iff₀ hdisc_pos] at hτ_thresh
    linarith
  have hc_div : c_coup ^ 2 / tau < 4 * phase.re * deltaS := by
    rw [div_lt_iff₀ hτ_pos]
    exact htau_mul
  have hrad_nn : 0 ≤ (phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau := by positivity
  have hrad_lt : (phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau < (phase.re + deltaS) ^ 2 := by
    linarith
  have hsqrt_lt : Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau) < phase.re + deltaS := by
    rw [Real.sqrt_lt' (by linarith)]
    exact hrad_lt
  have hδEff_pos : 0 < deltaEff := by
    dsimp [deltaEff]
    linarith
  have hδEff_le_p : deltaEff ≤ phase.re := by
    dsimp [deltaEff]
    have h1 : |deltaS - phase.re| ≤ Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau) := by
      rw [← Real.sqrt_sq_eq_abs]
      apply Real.sqrt_le_sqrt
      have hsq : (deltaS - phase.re) ^ 2 = (phase.re - deltaS) ^ 2 := by ring
      linarith [div_nonneg (sq_nonneg c_coup) hτ_pos.le]
    have h2 : deltaS - phase.re ≤ Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau) :=
      le_trans (le_abs_self _) h1
    linarith
  have hδEff_le_δS : deltaEff ≤ deltaS := by
    dsimp [deltaEff]
    have h1 : |phase.re - deltaS| ≤ Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau) := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt (by linarith [div_nonneg (sq_nonneg c_coup) hτ_pos.le])
    have h2 : phase.re - deltaS ≤ Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau) :=
      le_trans (le_abs_self _) h1
    linarith
  have hp_le_one : phase.re ≤ 1 := by
    have h1 := Complex.re_le_norm phase
    linarith
  have hδEff_le_MEff : deltaEff ≤ MEff := by
    dsimp [MEff]
    have h1 : (1 : ℝ) ≤ max 1 M_Q := le_max_left _ _
    have h2 : 0 ≤ c_coup / Real.sqrt tau := div_nonneg hc_nn (Real.sqrt_nonneg _)
    linarith
  have hquad_eq : (phase.re - deltaEff) * (deltaS - deltaEff) = c_coup ^ 2 / (4 * tau) := by
    dsimp [deltaEff]
    have hsq : Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau) ^ 2 =
        (phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau := Real.sq_sqrt hrad_nn
    set s := Real.sqrt ((phase.re - deltaS) ^ 2 + c_coup ^ 2 / tau)
    have hid : (phase.re - (phase.re + deltaS - s) / 2) * (deltaS - (phase.re + deltaS - s) / 2) =
        (s ^ 2 - (phase.re - deltaS) ^ 2) / 4 := by ring
    rw [hid, hsq]
    ring
  have hinner_RT : ∀ x y : H,
      inner ℂ (R (T x)) y =
        inner ℂ (sp.pi1 x) (sp.pi1 y) +
        inner ℂ (C (sp.pi2 x)) (sp.pi1 y) +
        (tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y) := by
    intro x y
    have h1 : sp.pi1 (T x) = sp.pi1 x + C (sp.pi2 x) := by
      rw [hT x, map_add, map_add, sp.pi1_pi1, hQ_ran, add_zero]
      have hC1 : sp.pi1 (C (sp.pi2 x)) = C (sp.pi2 x) := by
        have hp := sp.decomp (C (sp.pi2 x))
        rw [hC_ran, add_zero] at hp
        exact hp
      rw [hC1]
    have h2 : sp.pi2 (T x) = Q (sp.pi2 x) := by
      rw [hT x, map_add, map_add, sp.pi2_pi1, hC_ran, zero_add, zero_add]
      have hQ2 : sp.pi2 (Q (sp.pi2 x)) = Q (sp.pi2 x) := by
        have hp := sp.decomp (Q (sp.pi2 x))
        rw [hQ_ran, zero_add] at hp
        exact hp
      rw [hQ2]
    dsimp [R]
    rw [weightedRieszMap_inner, h1, h2, inner_add_left]
  have hcoer : ∀ x : H, deltaEff * (inner ℂ (R x) x).re ≤ (phase * inner ℂ (R (T x)) x).re := by
    intro x
    rw [weightedRieszMap_self_re, hinner_RT x x]
    have hpi1_self : inner ℂ (sp.pi1 x) (sp.pi1 x) = ((‖sp.pi1 x‖ ^ 2 : ℝ) : ℂ) := by
      rw [inner_self_eq_norm_sq_to_K]
      exact (Complex.ofReal_pow ‖sp.pi1 x‖ 2).symm
    have hsplit_re : (phase * (inner ℂ (sp.pi1 x) (sp.pi1 x) +
        inner ℂ (C (sp.pi2 x)) (sp.pi1 x) +
        (tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x))).re =
        phase.re * ‖sp.pi1 x‖ ^ 2 +
        (phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re +
        tau * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re := by
      have h1 : (phase * inner ℂ (sp.pi1 x) (sp.pi1 x)).re = phase.re * ‖sp.pi1 x‖ ^ 2 := by
        rw [hpi1_self]
        simp only [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, mul_zero, sub_zero]
      have h2 : (phase * ((tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x))).re =
          tau * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re := by
        have hrearr : phase * ((tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)) =
            (tau : ℂ) * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)) := by ring
        rw [hrearr]
        simp [Complex.mul_re]
      rw [mul_add, mul_add, Complex.add_re, Complex.add_re, h1, h2]
    rw [hsplit_re]
    have hcross_abs : |(phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re| ≤
        c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ := by
      have h1 : |(phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re| ≤
          ‖phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)‖ := Complex.abs_re_le_norm _
      have h2 : ‖phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)‖ =
          ‖inner ℂ (C (sp.pi2 x)) (sp.pi1 x)‖ := by
        rw [norm_mul, hphase, one_mul]
      have h3 : ‖inner ℂ (C (sp.pi2 x)) (sp.pi1 x)‖ ≤ ‖C (sp.pi2 x)‖ * ‖sp.pi1 x‖ :=
        norm_inner_le_norm _ _
      have h4 : ‖C (sp.pi2 x)‖ * ‖sp.pi1 x‖ ≤ (c_coup * ‖sp.pi2 x‖) * ‖sp.pi1 x‖ :=
        mul_le_mul_of_nonneg_right (hC_bound x) (norm_nonneg _)
      linarith
    have hcross : -(c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) ≤
        (phase * inner ℂ (C (sp.pi2 x)) (sp.pi1 x)).re := (abs_le.mp hcross_abs).1
    have hQ_term : tau * deltaS * ‖sp.pi2 x‖ ^ 2 ≤
        tau * (phase * inner ℂ (Q (sp.pi2 x)) (sp.pi2 x)).re := by
      have hmul := mul_le_mul_of_nonneg_left (hQ_coer x) hτ_pos.le
      linarith
    have hp_sub : 0 ≤ phase.re - deltaEff := sub_nonneg.mpr hδEff_le_p
    have hS_sub : 0 ≤ deltaS - deltaEff := sub_nonneg.mpr hδEff_le_δS
    have hform_nn : 0 ≤ (phase.re - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
        tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 - c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ := by
      by_cases hpe : phase.re - deltaEff = 0
      · rw [hpe] at hquad_eq
        have hcz : c_coup ^ 2 / (4 * tau) = 0 := by linarith
        have hc0 : c_coup = 0 := by
          have h1 : c_coup ^ 2 = 0 := by
            have := congrArg (· * (4 * tau)) hcz
            have ht4 : (4 * tau) ≠ 0 := by positivity
            field_simp [ht4] at this
            simpa using this
          exact sq_eq_zero_iff.mp h1
        rw [hpe, hc0]
        have hterm : 0 ≤ tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 :=
          mul_nonneg (mul_nonneg hτ_pos.le hS_sub) (sq_nonneg _)
        linarith
      · have hpe_pos : 0 < phase.re - deltaEff := lt_of_le_of_ne hp_sub (Ne.symm hpe)
        have hmul_id : (phase.re - deltaEff) *
            ((phase.re - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
              tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 - c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) =
            ((phase.re - deltaEff) * ‖sp.pi1 x‖ - (c_coup / 2) * ‖sp.pi2 x‖) ^ 2 := by
          have htau_q : (phase.re - deltaEff) * (tau * (deltaS - deltaEff)) = c_coup ^ 2 / 4 := by
            calc
              (phase.re - deltaEff) * (tau * (deltaS - deltaEff)) =
                  tau * ((phase.re - deltaEff) * (deltaS - deltaEff)) := by ring
              _ = tau * (c_coup ^ 2 / (4 * tau)) := by rw [hquad_eq]
              _ = c_coup ^ 2 / 4 := by field_simp [hτ_pos.ne']
          calc
            (phase.re - deltaEff) *
                ((phase.re - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
                  tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 - c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) =
                (phase.re - deltaEff) ^ 2 * ‖sp.pi1 x‖ ^ 2 -
                  c_coup * (phase.re - deltaEff) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ +
                  ((phase.re - deltaEff) * (tau * (deltaS - deltaEff))) * ‖sp.pi2 x‖ ^ 2 := by
              ring
            _ = (phase.re - deltaEff) ^ 2 * ‖sp.pi1 x‖ ^ 2 -
                  c_coup * (phase.re - deltaEff) * ‖sp.pi1 x‖ * ‖sp.pi2 x‖ +
                  (c_coup ^ 2 / 4) * ‖sp.pi2 x‖ ^ 2 := by rw [htau_q]
            _ = ((phase.re - deltaEff) * ‖sp.pi1 x‖ - (c_coup / 2) * ‖sp.pi2 x‖) ^ 2 := by ring
        have hprod_nn : 0 ≤ (phase.re - deltaEff) *
            ((phase.re - deltaEff) * ‖sp.pi1 x‖ ^ 2 +
              tau * (deltaS - deltaEff) * ‖sp.pi2 x‖ ^ 2 - c_coup * ‖sp.pi1 x‖ * ‖sp.pi2 x‖) := by
          rw [hmul_id]
          exact sq_nonneg _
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
    have h1 : ‖inner ℂ (sp.pi1 x) (sp.pi1 y)‖ ≤ ax * ay := norm_inner_le_norm (𝕜 := ℂ) _ _
    have h2 : ‖inner ℂ (C (sp.pi2 x)) (sp.pi1 y)‖ ≤ (c_coup / Real.sqrt tau) * bx * ay := by
      have hcs := norm_inner_le_norm (𝕜 := ℂ) (C (sp.pi2 x)) (sp.pi1 y)
      have hCb := mul_le_mul_of_nonneg_right (hC_bound x) (norm_nonneg (sp.pi1 y))
      have hsqrt_pos : 0 < Real.sqrt tau := Real.sqrt_pos.mpr hτ_pos
      have hrew : (c_coup / Real.sqrt tau) * bx * ay = c_coup * ‖sp.pi2 x‖ * ‖sp.pi1 y‖ := by
        dsimp [bx, ay]
        field_simp [hsqrt_pos.ne']
      linarith
    have h3 : ‖(tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y)‖ ≤ M_Q * bx * by_ := by
      rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hτ_pos.le]
      have hcs := norm_inner_le_norm (𝕜 := ℂ) (Q (sp.pi2 x)) (sp.pi2 y)
      have hQb := mul_le_mul_of_nonneg_right (hQ_bound x) (norm_nonneg (sp.pi2 y))
      have htau_mul_le : tau * ‖inner ℂ (Q (sp.pi2 x)) (sp.pi2 y)‖ ≤
          tau * (M_Q * ‖sp.pi2 x‖ * ‖sp.pi2 y‖) :=
        mul_le_mul_of_nonneg_left (le_trans hcs hQb) hτ_pos.le
      have hrew : M_Q * bx * by_ = tau * (M_Q * ‖sp.pi2 x‖ * ‖sp.pi2 y‖) := by
        dsimp [bx, by_]
        calc
          M_Q * (Real.sqrt tau * ‖sp.pi2 x‖) * (Real.sqrt tau * ‖sp.pi2 y‖) =
              (Real.sqrt tau * Real.sqrt tau) * (M_Q * ‖sp.pi2 x‖ * ‖sp.pi2 y‖) := by ring
          _ = tau * (M_Q * ‖sp.pi2 x‖ * ‖sp.pi2 y‖) := by rw [Real.mul_self_sqrt hτ_pos.le]
      linarith
    have htri : ‖inner ℂ (sp.pi1 x) (sp.pi1 y) + inner ℂ (C (sp.pi2 x)) (sp.pi1 y) +
        (tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y)‖ ≤
        ax * ay + (c_coup / Real.sqrt tau) * bx * ay + M_Q * bx * by_ := by
      have htri1 := norm_add_le
        (inner ℂ (sp.pi1 x) (sp.pi1 y) + inner ℂ (C (sp.pi2 x)) (sp.pi1 y))
        ((tau : ℂ) * inner ℂ (Q (sp.pi2 x)) (sp.pi2 y))
      have htri2 := norm_add_le (inner ℂ (sp.pi1 x) (sp.pi1 y)) (inner ℂ (C (sp.pi2 x)) (sp.pi1 y))
      linarith
    have hdiag : ax * ay + M_Q * bx * by_ ≤
        max 1 M_Q * Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      have hcs_sq : (ax * ay + bx * by_) ^ 2 ≤ (ax ^ 2 + bx ^ 2) * (ay ^ 2 + by_ ^ 2) := by
        nlinarith [sq_nonneg (ax * by_ - bx * ay)]
      have hcs : ax * ay + bx * by_ ≤
          Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
        rw [← Real.sqrt_mul (add_nonneg (sq_nonneg ax) (sq_nonneg bx))]
        exact Real.le_sqrt_of_sq_le hcs_sq
      have hm1 : (1 : ℝ) ≤ max 1 M_Q := le_max_left _ _
      have hm2 : M_Q ≤ max 1 M_Q := le_max_right _ _
      have hm_nn : 0 ≤ max 1 M_Q := by positivity
      calc
        ax * ay + M_Q * bx * by_ ≤ max 1 M_Q * (ax * ay) + max 1 M_Q * (bx * by_) := by
          apply add_le_add
          · simpa [one_mul, mul_assoc] using mul_le_mul_of_nonneg_right hm1 (mul_nonneg hax_nn hay_nn)
          · simpa [mul_assoc] using mul_le_mul_of_nonneg_right hm2 (mul_nonneg hbx_nn hby_nn)
        _ = max 1 M_Q * (ax * ay + bx * by_) := by ring
        _ ≤ max 1 M_Q * (Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2)) :=
          mul_le_mul_of_nonneg_left hcs hm_nn
        _ = max 1 M_Q * Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by ring
    have hcross_term : (c_coup / Real.sqrt tau) * bx * ay ≤
        (c_coup / Real.sqrt tau) * Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      have hc_div_nn : 0 ≤ c_coup / Real.sqrt tau := div_nonneg hc_nn (Real.sqrt_nonneg _)
      have hprod : bx * ay ≤ Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
        calc
          bx * ay ≤ Real.sqrt (ax ^ 2 + bx ^ 2) * ay :=
            mul_le_mul_of_nonneg_right hbx_le hay_nn
          _ ≤ Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) :=
            mul_le_mul_of_nonneg_left hay_le (Real.sqrt_nonneg _)
      calc
        (c_coup / Real.sqrt tau) * bx * ay = (c_coup / Real.sqrt tau) * (bx * ay) := by ring
        _ ≤ (c_coup / Real.sqrt tau) *
            (Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2)) :=
          mul_le_mul_of_nonneg_left hprod hc_div_nn
        _ = (c_coup / Real.sqrt tau) *
            Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by ring
    rw [hnx_eq, hny_eq]
    have hsum : ax * ay + (c_coup / Real.sqrt tau) * bx * ay + M_Q * bx * by_ ≤
        MEff * Real.sqrt (ax ^ 2 + bx ^ 2) * Real.sqrt (ay ^ 2 + by_ ^ 2) := by
      dsimp [MEff]
      linarith
    exact le_trans htri hsum
  let hR_eq : ComplexRieszEquivalence R := weightedRieszEquivalence sp hτ_pos
  have hdist_R : ∀ x : H, x ≠ 0 →
      deltaEff ≤ (phase * precondRayleighP R (R.comp T) x).re ∧
      deltaEff ≤ ‖precondRayleighP R (R.comp T) x‖ := by
    intro x hx
    have ⟨hRpos, hRne⟩ := riesz_inner_pos_of_ne_zero hR_eq hx
    have hReq : inner ℂ (R x) x = ((inner ℂ (R x) x).re : ℂ) :=
      Complex.ext rfl (by simpa using hR_eq.realDiag x)
    have hrot : deltaEff ≤ (phase * precondRayleighP R (R.comp T) x).re := by
      have hmul : phase * precondRayleighP R (R.comp T) x =
          (phase * inner ℂ (R (T x)) x) / ((inner ℂ (R x) x).re : ℂ) := by
        simp only [precondRayleighP, ContinuousLinearMap.comp_apply]
        conv_lhs => rw [hReq]
        ring
      rw [hmul, Complex.div_ofReal_re, le_div_iff₀ hRpos]
      exact hcoer x
    have hnorm : deltaEff ≤ ‖precondRayleighP R (R.comp T) x‖ := by
      have h1 : (phase * precondRayleighP R (R.comp T) x).re ≤
          ‖phase * precondRayleighP R (R.comp T) x‖ := Complex.re_le_norm _
      have h2 : ‖phase * precondRayleighP R (R.comp T) x‖ = ‖precondRayleighP R (R.comp T) x‖ := by
        rw [norm_mul, hphase, one_mul]
      linarith
    exact ⟨hrot, hnorm⟩
  have hnot0 : ¬ inPrecondFOV R (R.comp T) 0 := by
    rintro ⟨x, hx, hzero⟩
    have hlow := (hdist_R x hx).2
    rw [hzero, norm_zero] at hlow
    linarith
  have hcoer_euclid : ∀ x : H,
      (deltaEff * min 1 tau) * ‖x‖ ^ 2 ≤ (phase * inner ℂ ((R.comp T) x) x).re := by
    intro x
    have h1 : min 1 tau * ‖x‖ ^ 2 ≤ (inner ℂ (R x) x).re := by
      simpa [hR_eq, weightedRieszEquivalence] using hR_eq.lowerBound x
    have h2 := mul_le_mul_of_nonneg_left h1 hδEff_pos.le
    have h3 := hcoer x
    simpa [ContinuousLinearMap.comp_apply] using le_trans (by linarith) h3
  have hcont_euclid : ∀ x y : H,
      ‖inner ℂ ((R.comp T) x) y‖ ≤ (MEff * max 1 tau) * ‖x‖ * ‖y‖ := by
    intro x y
    have h1 := hcont_R x y
    have hx : Real.sqrt (inner ℂ (R x) x).re ≤ Real.sqrt (max 1 tau) * ‖x‖ := by
      have hupp : (inner ℂ (R x) x).re ≤ max 1 tau * ‖x‖ ^ 2 := by
        simpa [hR_eq, weightedRieszEquivalence] using hR_eq.upperBound x
      have hs := Real.sqrt_le_sqrt hupp
      have hm : 0 ≤ max 1 tau := le_trans zero_le_one (le_max_left 1 tau)
      rw [Real.sqrt_mul hm, Real.sqrt_sq (norm_nonneg x)] at hs
      exact hs
    have hy : Real.sqrt (inner ℂ (R y) y).re ≤ Real.sqrt (max 1 tau) * ‖y‖ := by
      have hupp : (inner ℂ (R y) y).re ≤ max 1 tau * ‖y‖ ^ 2 := by
        simpa [hR_eq, weightedRieszEquivalence] using hR_eq.upperBound y
      have hs := Real.sqrt_le_sqrt hupp
      have hm : 0 ≤ max 1 tau := le_trans zero_le_one (le_max_left 1 tau)
      rw [Real.sqrt_mul hm, Real.sqrt_sq (norm_nonneg y)] at hs
      exact hs
    have hMEff_nn : 0 ≤ MEff := le_trans hδEff_pos.le hδEff_le_MEff
    have hm_nn : 0 ≤ max 1 tau := le_trans zero_le_one (le_max_left 1 tau)
    have hprod : MEff * Real.sqrt (inner ℂ (R x) x).re * Real.sqrt (inner ℂ (R y) y).re ≤
        MEff * (Real.sqrt (max 1 tau) * ‖x‖) * (Real.sqrt (max 1 tau) * ‖y‖) := by
      have hstep1 : MEff * Real.sqrt (inner ℂ (R x) x).re ≤
          MEff * (Real.sqrt (max 1 tau) * ‖x‖) := mul_le_mul_of_nonneg_left hx hMEff_nn
      have hstep2 := mul_le_mul_of_nonneg_right hstep1 (Real.sqrt_nonneg (inner ℂ (R y) y).re)
      have hstep3 := mul_le_mul_of_nonneg_left hy
        (mul_nonneg hMEff_nn (mul_nonneg (Real.sqrt_nonneg (max 1 tau)) (norm_nonneg x)))
      exact le_trans hstep2 (by simpa [mul_assoc] using hstep3)
    have hrew : MEff * (Real.sqrt (max 1 tau) * ‖x‖) * (Real.sqrt (max 1 tau) * ‖y‖) =
        (MEff * max 1 tau) * ‖x‖ * ‖y‖ := by
      calc
        MEff * (Real.sqrt (max 1 tau) * ‖x‖) * (Real.sqrt (max 1 tau) * ‖y‖) =
            MEff * (Real.sqrt (max 1 tau) * Real.sqrt (max 1 tau)) * ‖x‖ * ‖y‖ := by ring
        _ = (MEff * max 1 tau) * ‖x‖ * ‖y‖ := by rw [Real.mul_self_sqrt hm_nn]
    simpa [ContinuousLinearMap.comp_apply] using le_trans h1 (le_trans hprod hrew.le)
  let hA_rot : RotatedCoerciveOperator (R.comp T) :=
    { phase := phase
      delta := deltaEff * min 1 tau
      contM := MEff * max 1 tau
      phaseUnit := hphase
      deltaPos := mul_pos hδEff_pos (lt_min zero_lt_one hτ_pos)
      deltaLeM := by
        have hc1_le_c2 : min 1 tau ≤ max 1 tau := le_trans (min_le_left 1 tau) (le_max_left 1 tau)
        have hmin_nn : 0 ≤ min 1 tau := (lt_min zero_lt_one hτ_pos).le
        exact mul_le_mul hδEff_le_MEff hc1_le_c2 hmin_nn (le_trans hδEff_pos.le hδEff_le_MEff)
      rotatedCoercive := hcoer_euclid
      continuityBound := hcont_euclid }
  have hES : 0 < (min 1 tau / max 1 tau) * ((deltaEff * min 1 tau) / (MEff * max 1 tau)) ∧
      (min 1 tau / max 1 tau) * ((deltaEff * min 1 tau) / (MEff * max 1 tau)) ≤ 1 := by
    simpa [hR_eq, hA_rot, weightedRieszEquivalence] using
      (elman_starkov_fov_distance_bound R (R.comp T) hR_eq hA_rot).2.2.2
  exact ⟨⟨hδEff_pos, hδEff_le_MEff⟩, hcoer, hdist_R, hnot0, hcont_R, hES⟩

/-- Combined `L-FA5-005` Recovery Theorem on `Block2x2SchurData`:
    combines `lower_schur_factorization`, `shifted_impedance_subspace_coercive`,
    and `schur_weighted_riesz_rotated_coercivity` to restore uniform rotated coercivity
    and `0 ∉ W_{R_τ}(M_L⁻¹ A)` with wavenumber-independent margin when `η_S > 0`,
    `σ ≤ c_σ * η_S`, and `τ > c_coup² / (4 * δ_S)`. -/
theorem impedance_schur_restores_fov_separation {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (D : Block2x2SchurData sp) {etaS sigma c_coup tau : ℝ}
    (hη : 0 < etaS) (hσ : 0 ≤ sigma)
    (hc_nn : 0 ≤ c_coup) (hτ_pos : 0 < tau)
    (hS_ran : ∀ x : H, sp.pi1 (D.schurComp x) = 0)
    (hS_dom : ∀ x : H, D.schurComp (sp.pi1 x) = 0)
    (himp : ∀ x : H, etaS * ‖sp.pi2 x‖ ^ 2 ≤ (inner ℂ (D.schurComp (sp.pi2 x)) (sp.pi2 x)).im)
    (hinv_r : ∀ x : H,
      (D.schurComp - (Complex.I * (sigma : ℂ)) • sp.pi2) (D.S_hat_inv (sp.pi2 x)) = sp.pi2 x)
    (hinv_l : ∀ x : H,
      D.S_hat_inv ((D.schurComp - (Complex.I * (sigma : ℂ)) • sp.pi2) (sp.pi2 x)) = sp.pi2 x)
    (hC_bound : ∀ x : H, ‖(D.A11_inv.comp D.B12) (sp.pi2 x)‖ ≤ c_coup * ‖sp.pi2 x‖)
    (hτ_thresh : c_coup ^ 2 / (4 * (etaS / (etaS + sigma))) < tau) :
    let R := weightedRieszMap sp tau
    let T := D.lowerPrecondInv.comp D.totalOp
    let deltaS := etaS / (etaS + sigma)
    let deltaEff := (1 + deltaS - Real.sqrt ((1 - deltaS) ^ 2 + c_coup ^ 2 / tau)) / 2
    0 < deltaEff ∧
    (¬ inPrecondFOV R (R.comp T) 0) ∧
    (∀ x : H, x ≠ 0 → deltaEff ≤ ‖precondRayleighP R (R.comp T) x‖) := by
  have ⟨hQ_bound, hQ_coer⟩ :=
    shifted_impedance_subspace_coercive sp D.schurComp D.S_hat_inv hη hσ
      hS_ran hS_dom himp hinv_r hinv_l
  have hδS : 0 < etaS / (etaS + sigma) := div_pos hη (by linarith)
  have hphase : ‖(1 : ℂ)‖ = 1 := by simp
  have hp : 0 < (1 : ℂ).re := by simp
  have hC_ran : ∀ x : H, sp.pi2 ((D.A11_inv.comp D.B12) x) = 0 := by
    intro x
    exact D.A11_inv_ran (D.B12 x)
  have hQ_ran : ∀ x : H, sp.pi1 ((D.S_hat_inv.comp D.schurComp) x) = 0 := by
    intro x
    exact D.S_hat_inv_ran (D.schurComp x)
  have hT : ∀ x : H, (D.lowerPrecondInv.comp D.totalOp) x =
      sp.pi1 x + (D.A11_inv.comp D.B12) (sp.pi2 x) + (D.S_hat_inv.comp D.schurComp) (sp.pi2 x) :=
    fun x => D.lower_schur_factorization x
  have hQ_coer_rot : ∀ x : H, (etaS / (etaS + sigma)) * ‖sp.pi2 x‖ ^ 2 ≤
      ((1 : ℂ) * inner ℂ ((D.S_hat_inv.comp D.schurComp) (sp.pi2 x)) (sp.pi2 x)).re := by
    intro x
    simpa using hQ_coer x
  have hτ_t : c_coup ^ 2 / (4 * (1 : ℂ).re * (etaS / (etaS + sigma))) < tau := by
    simpa using hτ_thresh
  have hmain := schur_weighted_riesz_rotated_coercivity sp
    (D.lowerPrecondInv.comp D.totalOp) (D.A11_inv.comp D.B12) (D.S_hat_inv.comp D.schurComp)
    hT hC_ran hQ_ran hphase hp hδS hc_nn zero_le_one hτ_pos hQ_coer_rot hC_bound
    (fun x => by simpa using hQ_bound x) hτ_t
  refine ⟨?_, ?_, ?_⟩
  · simpa using hmain.1.1
  · exact hmain.2.2.2.1
  · intro x hx
    simpa using (hmain.2.2.1 x hx).2

end FaMathlib.FA5
