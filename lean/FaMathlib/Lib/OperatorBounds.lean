import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap

namespace FaMathlib.Lib

open scoped RealInnerProductSpace

/-- Lower-bound coercivity for a continuous linear map implies injectivity. -/
theorem coercive_injective {E F : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (T : E →L[ℝ] F) {c : ℝ} (hc : 0 < c)
    (hcoer : ∀ x : E, c * ‖x‖ ≤ ‖T x‖) :
    ∀ x y : E, T x = T y → ‖x - y‖ = 0 := by
  intro x y hxy
  have hsub : T (x - y) = 0 := by
    rw [map_sub, hxy, sub_self]
  have hle : c * ‖x - y‖ ≤ 0 := by
    simpa [hsub] using hcoer (x - y)
  have hnonneg : 0 ≤ ‖x - y‖ := norm_nonneg _
  have hzero : ‖x - y‖ ≤ 0 := by nlinarith
  exact le_antisymm hzero hnonneg

/-- Coercive bilinear/operator inner-product bound implies norm lower bound `c * ‖x‖ ≤ ‖A x‖`. -/
theorem inner_coercive_to_norm_bound {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℝ H]
    (A : H →L[ℝ] H) {c : ℝ}
    (hcoer : ∀ x : H, c * ‖x‖ ^ 2 ≤ ⟪A x, x⟫) (x : H) :
    c * ‖x‖ ≤ ‖A x‖ := by
  by_cases hx : ‖x‖ = 0
  · have hnorm : ‖x‖ = 0 := hx
    rw [hnorm, mul_zero]
    exact norm_nonneg (A x)
  · have hxpos : 0 < ‖x‖ := lt_of_le_of_ne (norm_nonneg x) (Ne.symm hx)
    have h1 : c * ‖x‖ ^ 2 ≤ ‖A x‖ * ‖x‖ := by
      calc
        c * ‖x‖ ^ 2 ≤ ⟪A x, x⟫ := hcoer x
        _ ≤ |⟪A x, x⟫| := le_abs_self _
        _ ≤ ‖A x‖ * ‖x‖ := abs_real_inner_le_norm (A x) x
    have h2 : c * ‖x‖ * ‖x‖ ≤ ‖A x‖ * ‖x‖ := by
      simpa [sq, mul_assoc] using h1
    exact le_of_mul_le_mul_right h2 hxpos

end FaMathlib.Lib
