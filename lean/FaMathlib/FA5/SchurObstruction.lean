import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Operator.ContinuousLinearMap
import FaMathlib.FA5.FieldOfValues
import FaMathlib.FA5.ShiftedSchur

namespace FaMathlib.FA5

/-- Sharp `L-FA5-007` Metric-Weight Obstruction:
    Even for an exact block lower-triangular Schur-complement preconditioner
    `T x = π₁ x + C (π₂ x) + π₂ x` (`Q = id`), if the coupling-to-weight condition fails
    (`2 * √τ ≤ ‖C v‖` for some unit `v ∈ ran(π₂)`, i.e. `τ ≤ ‖C‖² / 4`), then there exists
    an explicit nonzero vector `x = u + v` satisfying `⟪R_τ (T x), x⟫ = 0`, placing `0` inside
    the `R_τ`-metric field of values `W_{R_τ}(T)`. -/
theorem schur_underweighted_fov_origin_enclosure {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T C : H →L[ℂ] H) {tau : ℝ} (hτ_pos : 0 < tau)
    (hT : ∀ x : H, T x = sp.pi1 x + C (sp.pi2 x) + sp.pi2 x)
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (v : H) (hv_ran : sp.pi2 v = v) (hv_norm : ‖v‖ = 1)
    (hcrit : 2 * Real.sqrt tau ≤ ‖C v‖) :
    let R := weightedRieszMap sp tau
    ∃ x : H, x ≠ 0 ∧ inner ℂ (R (T x)) x = 0 ∧ precondRayleighP R (R.comp T) x = 0 ∧
      inPrecondFOV R (R.comp T) 0 := by
  intro R
  let a : ℝ := ‖C v‖
  have ha_pos : 0 < a := by
    have hs : 0 < Real.sqrt tau := Real.sqrt_pos.mpr hτ_pos
    dsimp [a]
    linarith
  have hdisc_nn : 0 ≤ a ^ 2 - 4 * tau := by
    have hsq : (2 * Real.sqrt tau) ^ 2 ≤ a ^ 2 := by
      exact sq_le_sq' (by linarith [Real.sqrt_nonneg tau, ha_pos]) hcrit
    have h4 : (2 * Real.sqrt tau) ^ 2 = 4 * tau := by
      rw [mul_pow, Real.sq_sqrt hτ_pos.le]
      ring
    linarith
  let s : ℝ := (a + Real.sqrt (a ^ 2 - 4 * tau)) / 2
  have hs_pos : 0 < s := by
    have hnn : 0 ≤ Real.sqrt (a ^ 2 - 4 * tau) := Real.sqrt_nonneg _
    dsimp [s]
    linarith
  have hs_quad : s ^ 2 - a * s + tau = 0 := by
    dsimp [s]
    have hsq : Real.sqrt (a ^ 2 - 4 * tau) ^ 2 = a ^ 2 - 4 * tau := Real.sq_sqrt hdisc_nn
    nlinarith
  let c : ℂ := ((-(s / a) : ℝ) : ℂ)
  let u : H := c • C v
  let x : H := u + v
  have hu_pi2 : sp.pi2 u = 0 := by
    dsimp [u]
    rw [map_smul, hC_ran, smul_zero]
  have hu_pi1 : sp.pi1 u = u := by
    have hp := sp.decomp u
    rw [hu_pi2, add_zero] at hp
    exact hp
  have hv_pi1 : sp.pi1 v = 0 := by
    rw [← hv_ran, sp.pi1_pi2]
  have hx_pi1 : sp.pi1 x = u := by
    dsimp [x]
    rw [map_add, hu_pi1, hv_pi1, add_zero]
  have hx_pi2 : sp.pi2 x = v := by
    dsimp [x]
    rw [map_add, hu_pi2, hv_ran, zero_add]
  have hxne : x ≠ 0 := by
    intro hx0
    have hnsq := sp.norm_sq_split x
    rw [hx_pi1, hx_pi2, hv_norm, hx0, norm_zero, zero_pow two_ne_zero, one_pow] at hnsq
    nlinarith [sq_nonneg ‖u‖]
  have hu_norm_sq : ‖u‖ ^ 2 = s ^ 2 := by
    dsimp [u, c]
    rw [norm_smul, Real.norm_eq_abs, abs_neg,
      abs_of_nonneg (div_nonneg hs_pos.le ha_pos.le)]
    change (s / a * a) ^ 2 = s ^ 2
    have hmul : s / a * a = s := div_mul_cancel₀ s ha_pos.ne'
    rw [hmul]
  have hT_x : T x = (u + C v) + v := by
    rw [hT x, hx_pi1, hx_pi2]
  have hpi1_Tx : sp.pi1 (T x) = u + C v := by
    rw [hT_x, map_add, map_add, hu_pi1, hv_pi1, add_zero]
    have hC1 : sp.pi1 (C v) = C v := by
      have hp := sp.decomp (C v)
      rw [hC_ran, add_zero] at hp
      exact hp
    rw [hC1]
  have hpi2_Tx : sp.pi2 (T x) = v := by
    rw [hT_x, map_add, map_add, hu_pi2, hC_ran, hv_ran, zero_add, zero_add]
  have hinner_zero : inner ℂ (R (T x)) x = 0 := by
    dsimp [R]
    rw [weightedRieszMap_inner, hpi1_Tx, hpi2_Tx, hx_pi1, hx_pi2, inner_add_left]
    have hu_self : inner ℂ u u = ((s ^ 2 : ℝ) : ℂ) := by
      rw [inner_self_eq_norm_sq_to_K]
      norm_cast
      rw [hu_norm_sq]
      rfl
    have hv_self : inner ℂ v v = (1 : ℂ) := by
      rw [inner_self_eq_norm_sq_to_K, hv_norm]
      simp
    have hcross : inner ℂ (C v) u = ((-(s * a) : ℝ) : ℂ) := by
      dsimp [u]
      rw [inner_smul_right, inner_self_eq_norm_sq_to_K]
      dsimp [c, a]
      norm_cast
      field_simp [ha_pos.ne']
    rw [hu_self, hv_self, hcross]
    have hsum : ((s ^ 2 : ℝ) : ℂ) + ((-(s * a) : ℝ) : ℂ) + (tau : ℂ) * 1 =
        ((s ^ 2 - a * s + tau : ℝ) : ℂ) := by
      push_cast
      ring
    rw [hsum, hs_quad, Complex.ofReal_zero]
  have hray : precondRayleighP R (R.comp T) x = 0 := by
    simp [precondRayleighP, ContinuousLinearMap.comp_apply, hinner_zero]
  exact ⟨x, hxne, hinner_zero, hray, ⟨x, hxne, hray⟩⟩

/-- Unweighted metric corollary (`τ = 1`): whenever `‖C v‖ ≥ 2` for some unit `v ∈ ran(π₂)`,
    the exact lower-triangular Schur preconditioner encloses `0 ∈ W_I(M_L⁻¹ A)`. -/
theorem schur_unweighted_fov_origin_enclosure {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (sp : OrthogonalBlockSplit H)
    (T C : H →L[ℂ] H)
    (hT : ∀ x : H, T x = sp.pi1 x + C (sp.pi2 x) + sp.pi2 x)
    (hC_ran : ∀ x : H, sp.pi2 (C x) = 0)
    (v : H) (hv_ran : sp.pi2 v = v) (hv_norm : ‖v‖ = 1)
    (hcrit : 2 ≤ ‖C v‖) :
    inPrecondFOV (weightedRieszMap sp 1) ((weightedRieszMap sp 1).comp T) 0 := by
  have hcrit' : 2 * Real.sqrt 1 ≤ ‖C v‖ := by simpa using hcrit
  obtain ⟨_, _, _, _, hfov⟩ := schur_underweighted_fov_origin_enclosure sp T C zero_lt_one hT hC_ran v hv_ran
    hv_norm hcrit'
  exact hfov

/-- Undamped resonance obstruction for shifted-Laplacian Schur preconditioning:
    if `S` admits a zero-damping resonant mode `S w = 0` (`w ≠ 0`), then for every nonzero shift
    `σ ≠ 0`, `S_hat⁻¹ S` annihilates `v = S_hat w ≠ 0`, placing `0` in `W(S_hat⁻¹ S)`. -/
theorem shifted_schur_undamped_resonance_null {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (S S_hat_inv : H →L[ℂ] H) {σ : ℝ} (hσ : σ ≠ 0)
    (hinv_r : ∀ v : H,
      (S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) (S_hat_inv v) = v)
    (hinv_l : ∀ w : H,
      S_hat_inv ((S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) w) = w)
    (w : H) (hw_ne : w ≠ 0) (hw_res : S w = 0) :
    let Q := S_hat_inv.comp S
    ∃ v : H, v ≠ 0 ∧ Q v = 0 ∧ inPrecondFOV (ContinuousLinearMap.id ℂ H) Q 0 := by
  intro Q
  let S_hat : H →L[ℂ] H := S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H
  let v : H := S_hat w
  have hv_eq : v = (-(Complex.I * (σ : ℂ))) • w := by
    simp [v, S_hat, hw_res]
  have hv_ne : v ≠ 0 := by
    rw [hv_eq]
    have hcoeff : (-(Complex.I * (σ : ℂ))) ≠ 0 := by
      simp [hσ]
    exact smul_ne_zero hcoeff hw_ne
  have hcomm : ∀ y : H, S_hat_inv (S y) = S (S_hat_inv y) := by
    intro y
    have h1 : S_hat (S (S_hat_inv y)) = S (S_hat (S_hat_inv y)) := by
      simp only [S_hat, FunLike.coe_sub, FunLike.coe_smul,
        ContinuousLinearMap.coe_id', Pi.sub_apply, Pi.smul_apply, id_eq, map_sub, map_smul]
    rw [hinv_r y] at h1
    calc
      S_hat_inv (S y) = S_hat_inv (S_hat (S (S_hat_inv y))) := by rw [h1]
      _ = S (S_hat_inv y) := hinv_l (S (S_hat_inv y))
  have hQv : Q v = 0 := by
    dsimp [Q]
    rw [hcomm v]
    have hinv_v : S_hat_inv v = w := hinv_l w
    rw [hinv_v, hw_res]
  have hray : precondRayleighP (ContinuousLinearMap.id ℂ H) Q v = 0 := by
    simp [precondRayleighP, hQv]
  exact ⟨v, hv_ne, hQv, ⟨v, hv_ne, hray⟩⟩

/-- Exact sharpness of the `η / (η + σ)` shifted-Schur coercivity bound:
    at an impedance-damped resonant mode `S w = (-i * η) • w` (`w ≠ 0`, `η > 0`, `σ ≥ 0`),
    the preconditioned Rayleigh quotient of `Q = S_hat⁻¹ S` equals `η / (η + σ)` identically,
    collapsing as `O(η / σ)` whenever the shift `σ` outgrows physical impedance `η`. -/
theorem shifted_schur_overshift_exact_collapse {H : Type*} [NormedAddCommGroup H]
    [InnerProductSpace ℂ H] (S S_hat_inv : H →L[ℂ] H) {η σ : ℝ}
    (hη : 0 < η) (hσ : 0 ≤ σ)
    (hinv_r : ∀ v : H,
      (S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) (S_hat_inv v) = v)
    (hinv_l : ∀ w : H,
      S_hat_inv ((S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) w) = w)
    (w : H) (hw_ne : w ≠ 0) (hw_res : S w = (-(Complex.I * (η : ℂ))) • w) :
    let Q := S_hat_inv.comp S
    let v := (S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H) w
    v ≠ 0 ∧
    Q v = ((η / (η + σ) : ℝ) : ℂ) • v ∧
    precondRayleighP (ContinuousLinearMap.id ℂ H) Q v = ((η / (η + σ) : ℝ) : ℂ) := by
  intro Q v
  let S_hat : H →L[ℂ] H := S - (Complex.I * (σ : ℂ)) • ContinuousLinearMap.id ℂ H
  have hησ_pos : 0 < η + σ := by linarith
  have hv_eq : v = (-(Complex.I * ((η + σ : ℝ) : ℂ))) • w := by
    dsimp [v]
    simp only [FunLike.coe_sub, FunLike.coe_smul,
      ContinuousLinearMap.coe_id', Pi.sub_apply, Pi.smul_apply, id_eq, hw_res]
    rw [← sub_smul]
    congr 1
    push_cast
    ring
  have hv_ne : v ≠ 0 := by
    rw [hv_eq]
    have hcoeff : (-(Complex.I * ((η + σ : ℝ) : ℂ))) ≠ 0 := by
      intro h0
      have h1 : Complex.I * ((η + σ : ℝ) : ℂ) = 0 := neg_eq_zero.mp h0
      rcases mul_eq_zero.mp h1 with hI | hsum
      · exact Complex.I_ne_zero hI
      · exact hησ_pos.ne' (Complex.ofReal_eq_zero.mp hsum)
    exact smul_ne_zero hcoeff hw_ne
  have hcomm : ∀ y : H, S_hat_inv (S y) = S (S_hat_inv y) := by
    intro y
    have h1 : S_hat (S (S_hat_inv y)) = S (S_hat (S_hat_inv y)) := by
      simp only [S_hat, FunLike.coe_sub, FunLike.coe_smul,
        ContinuousLinearMap.coe_id', Pi.sub_apply, Pi.smul_apply, id_eq, map_sub, map_smul]
    rw [hinv_r y] at h1
    calc
      S_hat_inv (S y) = S_hat_inv (S_hat (S (S_hat_inv y))) := by rw [h1]
      _ = S (S_hat_inv y) := hinv_l (S (S_hat_inv y))
  have hQv : Q v = ((η / (η + σ) : ℝ) : ℂ) • v := by
    dsimp [Q]
    rw [hcomm v]
    have hinv_v : S_hat_inv v = w := hinv_l w
    rw [hinv_v, hw_res, hv_eq, ← Complex.coe_smul, smul_smul]
    congr 1
    have hησ_c : (η : ℂ) + (σ : ℂ) ≠ 0 := by exact_mod_cast hησ_pos.ne'
    push_cast
    field_simp [hησ_c]
  have hray : precondRayleighP (ContinuousLinearMap.id ℂ H) Q v = ((η / (η + σ) : ℝ) : ℂ) := by
    dsimp [precondRayleighP]
    rw [hQv, inner_smul_left, Complex.conj_ofReal]
    have hinner_ne : inner ℂ v v ≠ 0 := inner_self_ne_zero.mpr hv_ne
    field_simp [hinner_ne]
  exact ⟨hv_ne, hQv, hray⟩

end FaMathlib.FA5
