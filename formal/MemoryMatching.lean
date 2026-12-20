import Mathlib

/-!
Algebraic certificates for the memory-matching paper.
These results do not formalize the HMM, conditional moments, or the all-weight
optimization theorem. They certify the identities used by those arguments.
-/

namespace MemoryMatching

def nu (lam eps : ℝ) : ℝ := 1 - lam - eps

def a (lam eps w : ℝ) : ℝ :=
  w * eps * (1 - eps) + (1 - w) * lam * (1 - lam)

def b (lam eps w : ℝ) : ℝ :=
  nu lam eps * (w * eps * (1 - lam) + (1 - w) * lam * (1 - eps))

theorem a_sub_b (lam eps w : ℝ) :
    a lam eps w - b lam eps w = lam * eps * (1 + nu lam eps) := by
  unfold a b nu
  ring

theorem stationary_b_eq_nu_a (lam eps : ℝ) (hs : lam + eps ≠ 0) :
    b lam eps (lam / (lam + eps)) =
      nu lam eps * a lam eps (lam / (lam + eps)) := by
  unfold a b nu
  field_simp
  ring

noncomputable def stableRoot (v C : ℝ) : ℝ :=
  2 * v / (C + Real.sqrt (C ^ 2 - 4 * v ^ 2))

theorem stableRoot_quadratic (v C : ℝ) (hv : 0 < v) (hC : 2 * v < C) :
    v * (stableRoot v C) ^ 2 - C * stableRoot v C + v = 0 := by
  have hCpos : 0 < C := by linarith
  have hdisc : 0 ≤ C ^ 2 - 4 * v ^ 2 := by nlinarith
  let s := Real.sqrt (C ^ 2 - 4 * v ^ 2)
  have hs : s ^ 2 = C ^ 2 - 4 * v ^ 2 := Real.sq_sqrt hdisc
  have hn : 0 ≤ s := Real.sqrt_nonneg _
  have hd : C + s ≠ 0 := by linarith
  change v * (2 * v / (C + s)) ^ 2 - C * (2 * v / (C + s)) + v = 0
  field_simp
  linear_combination v * hs

theorem stableRoot_mem_Ioo (v C : ℝ) (hv : 0 < v) (hC : 2 * v < C) :
    stableRoot v C ∈ Set.Ioo (0 : ℝ) 1 := by
  have hs := Real.sqrt_nonneg (C ^ 2 - 4 * v ^ 2)
  have hd : 0 < C + Real.sqrt (C ^ 2 - 4 * v ^ 2) := by linarith
  constructor
  · exact div_pos (by linarith) hd
  · unfold stableRoot
    apply (div_lt_one hd).mpr
    linarith

noncomputable def A (v r : ℝ) : ℝ := 2 * (1 - r * v) ^ 2 / (1 - r ^ 2)

theorem hasDerivAt_A (v r : ℝ) (hr : 1 - r ^ 2 ≠ 0) :
    HasDerivAt (A v) (4 * (r - v) * (1 - r * v) / (1 - r ^ 2) ^ 2) r := by
  have hnum := ((((hasDerivAt_id r).mul_const v).const_sub 1).pow 2).const_mul 2
  have hden := ((hasDerivAt_id r).pow 2).const_sub 1
  convert hnum.div hden hr using 1 <;>
    first | rfl | (norm_num [A]; ring)

theorem hasDerivAt_A_first (v r : ℝ) (hr : 1 - r ^ 2 ≠ 0) :
    HasDerivAt (fun x => 4 * (x - v) * (1 - x * v) / (1 - x ^ 2) ^ 2)
      (4 * ((1 - v) ^ 2 * (1 + 3 * r ^ 2) + 2 * v * (1 - r) ^ 3) /
        (1 - r ^ 2) ^ 3) r := by
  have hnum := (((hasDerivAt_id r).sub_const v).mul
    (((hasDerivAt_id r).mul_const v).const_sub 1)).const_mul 4
  have hden := (((hasDerivAt_id r).pow 2).const_sub 1).pow 2
  convert hnum.div hden (pow_ne_zero 2 hr) using 1 <;>
    first | rfl | (funext x; dsimp; ring) |
      (norm_num; try field_simp [hr]; ring)

theorem A_second_expression_pos (v r : ℝ) (hv0 : 0 < v) (hv1 : v < 1)
    (hr0 : 0 ≤ r) (hr1 : r < 1) :
    0 < 4 * ((1 - v) ^ 2 * (1 + 3 * r ^ 2) + 2 * v * (1 - r) ^ 3) /
      (1 - r ^ 2) ^ 3 := by
  have hvd : 0 < 1 - v := sub_pos.mpr hv1
  have hrd : 0 < 1 - r := sub_pos.mpr hr1
  have hden : 0 < 1 - r ^ 2 := by nlinarith
  positivity

end MemoryMatching

#print axioms MemoryMatching.a_sub_b
#print axioms MemoryMatching.stationary_b_eq_nu_a
#print axioms MemoryMatching.stableRoot_quadratic
#print axioms MemoryMatching.stableRoot_mem_Ioo
#print axioms MemoryMatching.hasDerivAt_A
#print axioms MemoryMatching.hasDerivAt_A_first
#print axioms MemoryMatching.A_second_expression_pos
