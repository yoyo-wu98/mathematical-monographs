import Mathlib.Analysis.Convex.Continuous
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.SpecificFunctions.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.LocalExtr.Rolle
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.NormNum

/-!
The two contact regimes without any concavity hypothesis.
Local algebra, strict signs, the scalar equation, and shock matching.
The variational reduction to a constant interval followed by a radical,
compactness and the analytic estimates are separate parts of the paper.
-/
noncomputable section
open Set Real Filter MeasureTheory
open scoped Topology

namespace FreeContact

variable {x y m a L D v k t : ℝ}

section Exponential

theorem after_zero {f : ℝ → ℝ} (z : f 0 = 0) (c : Continuous f)
    (d : ∀ u : ℝ, 0 < u → ∃ b, HasDerivAt f b u ∧ 0 < b) (hx : 0 < x) :
    0 < f x := by
  have q : StrictMonoOn f (Ici (0:ℝ)) := by
    apply strictMonoOn_of_deriv_pos (convex_Ici 0) c.continuousOn
    rw [interior_Ici]
    intro u hu
    obtain ⟨_,p,q⟩ := d u hu
    rw [p.deriv]
    exact q
  exact z ▸ q (mem_Ici.mpr le_rfl) (mem_Ici.mpr hx.le) hx

def gap (x : ℝ) := exp x - 1 - x

theorem gap_der (x : ℝ) : HasDerivAt gap (exp x-1) x :=
  ((Real.hasDerivAt_exp x).sub_const 1).sub (hasDerivAt_id' x)

theorem gap_pos (hx : 0 < x) : 0 < gap x := by
  unfold gap
  linarith [add_one_lt_exp hx.ne']

theorem gap_two (hx : 0 < x) : x^2 < 2*gap x := by
  have h : 0 < (fun u => 2*gap u-u^2) x := by
    apply after_zero (by norm_num [gap]) (by unfold gap; fun_prop) _ hx
    intro u hu
    refine ⟨_, ((gap_der u).const_mul 2).sub ((hasDerivAt_id' u).pow 2), ?_⟩
    norm_num
    linarith [add_one_lt_exp hu.ne']
  exact sub_pos.mp h

theorem gap_three (hx : 0 < x) : x^2/2+x^3/6 < gap x := by
  have h : 0 < (fun u => gap u-(u^2/2+u^3/6)) x := by
    apply after_zero (by norm_num [gap]) (by unfold gap; fun_prop) _ hx
    intro u hu
    refine ⟨_, (gap_der u).sub ((((hasDerivAt_id' u).pow 2).div_const 2).add
      (((hasDerivAt_id' u).pow 3).div_const 6)),?_⟩
    norm_num
    have q := gap_two hu
    unfold gap at q
    linarith
  exact sub_pos.mp h

theorem gap_four (hx : 0 < x) : x^2/2+x^3/6+x^4/24 < gap x := by
  have h : 0 < (fun u => gap u-(u^2/2+u^3/6+u^4/24)) x := by
    apply after_zero (by norm_num [gap]) (by unfold gap; fun_prop) _ hx
    intro u hu
    refine ⟨_, (gap_der u).sub (((((hasDerivAt_id' u).pow 2).div_const 2).add
      (((hasDerivAt_id' u).pow 3).div_const 6)).add
      (((hasDerivAt_id' u).pow 4).div_const 24)),?_⟩
    norm_num
    have q := gap_three hu
    unfold gap at q
    linarith
  exact sub_pos.mp h

def topU (x : ℝ) := (x-2)*exp x + x + 2
def denU (x : ℝ) := (x-1)*exp x + 1

theorem denU_der (x : ℝ) : HasDerivAt denU (x*exp x) x := by
  convert ((((hasDerivAt_id' x).sub_const 1).mul (Real.hasDerivAt_exp x)).add_const 1)
    using 1
  · rfl
  ring

theorem denU_pos (hx : 0 < x) : 0 < denU x := by
  apply after_zero (by norm_num [denU]) (by unfold denU; fun_prop) _ hx
  intro u hu
  exact ⟨_,denU_der u,mul_pos hu (exp_pos u)⟩

theorem topU_der (x : ℝ) : HasDerivAt topU (denU x) x := by
  convert (((((hasDerivAt_id' x).sub_const 2).mul (Real.hasDerivAt_exp x)).add
    (hasDerivAt_id' x)).add_const 2) using 1
  · rfl
  unfold denU
  ring

theorem topU_pos (hx : 0 < x) : 0 < topU x := by
  apply after_zero (by norm_num [topU]) (by unfold topU; fun_prop) _ hx
  intro u hu
  exact ⟨_,topU_der u,denU_pos hu⟩

end Exponential

section Jump

def tilt (y : ℝ) := y^2 / (2 * gap y)
def tiltD (y : ℝ) := -(y*topU y)/(2*gap y^2)
def matchD (y : ℝ) := y + tilt y
def hit (y : ℝ) := 2*exp y*tilt y

theorem tilt_pos (hy : 0 < y) : 0 < tilt y :=
  div_pos (sq_pos_of_pos hy) (mul_pos (by norm_num) (gap_pos hy))

theorem tilt_lt (hy : 0 < y) : tilt y < 1 :=
  (div_lt_one (mul_pos (by norm_num) (gap_pos hy))).mpr (gap_two hy)

theorem tilt_lower (hy : 0 < y) : 2 < y + 2*tilt y := by
  have h := gap_pos hy
  have u := topU_pos hy
  rw [← sub_lt_iff_lt_add] 
  unfold tilt
  field_simp
  unfold topU at u
  unfold gap
  linarith

theorem tilt_der (hy : 0 < y) : HasDerivAt tilt (tiltD y) y := by
  have h := gap_pos hy
  have e := ((hasDerivAt_id' y).pow 2).div ((gap_der y).const_mul 2)
    (show 2*gap y ≠ 0 from by positivity)
  change HasDerivAt tilt _ _ at e
  convert e using 1
  unfold tiltD
  simp only [Pi.pow_apply]
  field_simp
  unfold topU gap
  ring

theorem tilt_falls (hy : 0 < y) : tiltD y < 0 :=
  div_neg_of_neg_of_pos (neg_neg_of_pos (mul_pos hy (topU_pos hy)))
    (mul_pos (by norm_num) (sq_pos_of_pos (gap_pos hy)))

theorem tilt_rises (hy : 0 < y) : 0 < tilt y + tiltD y := by
  have h := gap_pos hy
  have e := mul_pos hy (sub_pos.mpr (gap_two hy))
  unfold tilt tiltD
  field_simp
  unfold gap topU at *
  linarith

theorem matchD_der (hy : 0 < y) :
    HasDerivAt matchD (1+tiltD y) y :=
  (hasDerivAt_id' y).add (tilt_der hy)

theorem matchD_gt (hy : 0 < y) : 1 < matchD y := by
  unfold matchD
  linarith [tilt_lower hy]

theorem matchD_strict : StrictMonoOn matchD (Ioi 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
    (fun _ he => (matchD_der he).continuousAt.continuousWithinAt)
  intro u hu
  have e : 0 < u := interior_subset hu
  rw [(matchD_der e).deriv]
  linarith [tilt_rises e, tilt_lt e]

theorem matchD_unique (hd : 1 < D) : ∃! y, 0 < y ∧ matchD y = D := by
  have e : 0 < D-1 := by linarith
  have h : 0 < D := by linarith
  have c : ContinuousOn matchD (Icc (D-1) D) :=
    fun _ he => (matchD_der (e.trans_le he.1)).continuousAt.continuousWithinAt
  have t : D ∈ Ioo (matchD (D-1)) (matchD D) := by
    unfold matchD
    constructor
    · linarith [tilt_lt e]
    · linarith [tilt_pos h]
  obtain ⟨y,p,q⟩ := intermediate_value_Ioo (by linarith : D-1 ≤ D) c t
  have a := e.trans p.1
  refine ⟨y,⟨a,q⟩,?_⟩
  exact fun _ hz => matchD_strict.injOn hz.1 a (hz.2.trans q.symm)

theorem hit_der (hy : 0 < y) :
    HasDerivAt hit (2*exp y*(tilt y+tiltD y)) y := by
  convert ((Real.hasDerivAt_exp y).const_mul 2).mul (tilt_der hy) using 1
  · rfl
  ring

theorem hit_strict : StrictMonoOn hit (Ioi 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
    (fun _ he => (hit_der he).continuousAt.continuousWithinAt)
  intro u hu
  have e : 0 < u := interior_subset hu
  rw [(hit_der e).deriv]
  exact mul_pos (by positivity) (tilt_rises e)

theorem matching_identity (hy : 0 < y) :
    hit y = (matchD y)^2+1-(1+y-matchD y)^2 := by
  have h := gap_pos hy
  unfold hit matchD tilt
  field_simp
  unfold gap
  ring

theorem strict_contact (hy : 0 < y) : 2*matchD y < hit y := by
  rw [matching_identity hy]
  have h := mul_pos hy (sub_pos.mpr (tilt_lower hy))
  unfold matchD
  linarith

theorem jump_row (hy : 0 < y) :
    (D^2+1-(1+y-D)^2=2*exp y*(D-y)) ↔ matchD y=D := by
  have h := gap_pos hy
  unfold matchD tilt
  rw [← eq_sub_iff_add_eq', div_eq_iff (by positivity : 2*gap y ≠ 0)]
  unfold gap
  constructor <;> intro he <;> linarith

end Jump

section Prefix

def u (L : ℝ) := topU L/denU L
def du (L : ℝ) := (denU L^2-L*exp L*topU L)/denU L^2
def E (x : ℝ) := exp x + exp (-x) - 2
def S (x : ℝ) := exp x - exp (-x)

theorem E_der (x : ℝ) : HasDerivAt E (S x) x := by
  have f := ((Real.hasDerivAt_exp x).add (hasDerivAt_id' x).neg.exp).sub_const 2
  change HasDerivAt E _ _ at f
  convert f using 1
  simp only [Pi.neg_apply]
  unfold S
  ring

theorem S_der (x : ℝ) : HasDerivAt S (E x+2) x := by
  have f := (Real.hasDerivAt_exp x).sub (hasDerivAt_id' x).neg.exp
  change HasDerivAt S _ _ at f
  convert f using 1
  simp only [Pi.neg_apply]
  unfold E
  ring

theorem E_pos (hx : 0 < x) : 0 < E x := by
  unfold E
  linarith [add_one_lt_exp hx.ne', add_one_lt_exp (neg_ne_zero.mpr hx.ne')]

theorem S_two (hx : 0 < x) : 2*x < S x := by
  have h : 0 < (fun y => S y - 2*y) x := by
    apply after_zero (by norm_num [S]) (by unfold S; fun_prop) _ hx
    intro y hy
    refine ⟨_,(S_der y).sub ((hasDerivAt_id' y).const_mul 2),?_⟩
    linarith [E_pos hy]
  exact sub_pos.mp h

theorem E_two (hx : 0 < x) : x^2 < E x := by
  have h : 0 < (fun y => E y - y^2) x := by
    apply after_zero (by norm_num [E]) (by unfold E; fun_prop) _ hx
    intro y hy
    refine ⟨_,(E_der y).sub ((hasDerivAt_id' y).pow 2),?_⟩
    norm_num
    exact S_two hy
  exact sub_pos.mp h

theorem sharp_exp (hx : 0 < x) : 0 < 4*x*S x-4*E x-4*x^2-x^4 := by
  refine after_zero (f := fun y => 4*y*S y-4*E y-4*y^2-y^4)
    (by norm_num [E,S]) (by unfold E S; fun_prop) ?_ hx
  intro y hy
  have d := (((((hasDerivAt_id' y).const_mul 4).mul (S_der y)).sub
    ((E_der y).const_mul 4)).sub (((hasDerivAt_id' y).pow 2).const_mul 4)).sub
    ((hasDerivAt_id' y).pow 4)
  refine ⟨_,d,?_⟩
  norm_num
  linarith [mul_pos hy (sub_pos.mpr (E_two hy))]

theorem u_der (hl : 0 < L) : HasDerivAt u (du L) L := by
  have f := (topU_der L).div (denU_der L) (denU_pos hl).ne'
  change HasDerivAt u _ _ at f
  convert f using 1
  unfold du
  ring

theorem u_pos (hl : 0 < L) : 0 < u L :=
  div_pos (topU_pos hl) (denU_pos hl)

theorem u_lt_one (hl : 0 < L) : u L < 1 := by
  apply (div_lt_one (denU_pos hl)).mpr
  unfold denU topU
  linarith [add_one_lt_exp hl.ne']

theorem u_lt_L (hl : 0 < L) : u L < L := by
  apply (div_lt_iff₀ (denU_pos hl)).mpr
  have z : 0 < (fun x => x*denU x-topU x) L := by
    apply after_zero (by norm_num [denU,topU]) (by unfold denU topU; fun_prop) _ hl
    intro x hx
    refine ⟨_,((hasDerivAt_id' x).mul (denU_der x)).sub (topU_der x),?_⟩
    linarith [mul_pos hx (mul_pos hx (exp_pos x))]
  exact sub_pos.mp z

theorem du_lt_one (hl : 0 < L) : du L < 1 := by
  apply (div_lt_one (sq_pos_of_pos (denU_pos hl))).mpr
  exact sub_lt_self _ (mul_pos (by positivity) (topU_pos hl))

theorem sharp_identity (hl : 0 < L) :
    (L^2*du L-u L^2)*denU L^2 = exp L*(4*L*S L-4*E L-4*L^2-L^4) := by
  have h := denU_pos hl
  have i := exp_pos L
  unfold du u S E
  rw [exp_neg]
  field_simp
  unfold denU topU
  ring

theorem sharp_u (hl : 0 < L) : u L^2 < L^2 * du L := by
  apply sub_pos.mp
  have h := mul_pos (exp_pos L) (sharp_exp hl)
  rw [← sharp_identity hl] at h
  exact pos_of_mul_pos_left h (sq_nonneg _)

theorem du_pos (hl : 0 < L) : 0 < du L :=
  pos_of_mul_pos_right (lt_of_le_of_lt (sq_nonneg _) (sharp_u hl)) (sq_nonneg _)

theorem u_strict : StrictMonoOn u (Ioi 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
    (fun _ he => (u_der he).continuousAt.continuousWithinAt)
  intro y hy
  have e : 0 < y := interior_subset hy
  rw [(u_der e).deriv]
  exact du_pos e

theorem shift_strict : StrictMonoOn (fun L => L-u L) (Ioi 0) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioi 0)
    (fun y he => ((hasDerivAt_id' y).sub (u_der he)).continuousAt.continuousWithinAt)
  intro y hy
  have e : 0 < y := interior_subset hy
  rw [((hasDerivAt_id' y).sub (u_der e)).deriv]
  exact sub_pos.mpr (du_lt_one e)

theorem drift_strict : StrictAntiOn (fun L => 1/u L-1/L) (Ioi 0) := by
  have dt {z : ℝ} (hz : 0 < z) := ((hasDerivAt_const z (1:ℝ)).div (u_der hz)
      (u_pos hz).ne').sub ((hasDerivAt_const z (1:ℝ)).div (hasDerivAt_id' z) hz.ne')
  apply strictAntiOn_of_deriv_neg (convex_Ioi 0)
    (fun y he => (dt he).continuousAt.continuousWithinAt)
  intro y hy
  have e : 0 < y := interior_subset hy
  change deriv (((fun _ => (1:ℝ))/u) - ((fun _ => (1:ℝ))/(fun z => z))) y < 0
  rw [(dt e).deriv]
  have h := u_pos e
  field_simp
  linarith [sharp_u e]

def tau (L : ℝ) := gap L/(exp L-1)
def R₂ (L : ℝ) := 1 - L^2/(2*gap L)
def center (m D L : ℝ) := D/(m*tau L) + R₂ L

theorem tau_pos (hl : 0 < L) : 0 < tau L :=
  div_pos (gap_pos hl) (sub_pos.mpr (one_lt_exp_iff.mpr hl))

theorem tau_lt_one (hl : 0 < L) : tau L < 1 := by
  apply (div_lt_one (sub_pos.mpr (one_lt_exp_iff.mpr hl))).mpr
  exact sub_lt_self _ hl

theorem R₂_pos (hl : 0 < L) : 0 < R₂ L :=
  sub_pos.mpr ((div_lt_one (by have := gap_pos hl; positivity)).mpr (gap_two hl))

theorem expansion (hm : 0 < m) (hl : 0 < L) :
    center m D L=D/m+1 + L*(D/m-L/2)/gap L := by
  have h := gap_pos hl
  have a := sub_pos.mpr (one_lt_exp_iff.mpr hl)
  unfold center R₂ tau
  field_simp
  unfold gap
  ring

theorem center_gt (hm : 0 < m) (hd : 0 < D) (hl : 0 < L) :
    D/m < center m D L := by
  apply lt_add_of_lt_of_pos _ (R₂_pos hl)
  exact div_lt_div_of_pos_left hd (mul_pos hm (tau_pos hl))
    (mul_lt_of_lt_one_right hm (tau_lt_one hl))

theorem flat_eq (hm : 0 < m) (hl : 0 < L) :
    (m*L*(2*center m D L-L)=2*D) ↔ m*L*u L=2*D := by
  have h := denU_pos hl
  have a := gap_pos hl
  rw [expansion hm hl]
  unfold u
  field_simp
  unfold gap topU denU
  constructor <;> intro q <;> linarith

theorem flat_center (hm : 0 < m) (hl : 0 < L)
    (he : m*L*u L=2*D) : center m D L=(L+u L)/2 := by
  have h := (flat_eq hm hl).mpr he
  apply mul_left_cancel₀ (mul_ne_zero hm.ne' hl.ne')
  linarith

theorem flat_unique (hm : 0 < m) (hd : 0 < D) :
    ∃! L, 0 < L ∧ m*L*(2*center m D L-L)=2*D := by
  let l := D/(D+m)
  let r := 2+2*D/(m*u 2)
  have h := u_pos (by norm_num : (0:ℝ) < 2)
  have h' : 0 < m*u 2 := mul_pos hm h
  have lp : 0 < l := by unfold l; positivity
  have ll : l < 1 := (div_lt_one (by linarith : 0 < D+m)).mpr (by linarith)
  have e : 2 < r := lt_add_of_pos_right _ (by positivity)
  have rp : 0 < r := by linarith
  have lt : m*l < D := by
    unfold l
    field_simp
    nlinarith
  have gt : 2*D < m*r*u r := by
    have v : 2*D < m*r*u 2 := by
      unfold r
      field_simp
      nlinarith
    exact v.trans (mul_lt_mul_of_pos_left (u_strict (by norm_num : (0:ℝ)<2) rp e)
      (mul_pos hm rp))
  let f (x : ℝ) := m*x*u x
  have c : ContinuousOn f (Icc l r) := by
    intro x hx
    have v := u_der (lp.trans_le hx.1)
    exact ((continuousAt_const.mul continuousAt_id).mul v.continuousAt).continuousWithinAt
  have i : 2*D ∈ Ioo (f l) (f r) :=
    ⟨(mul_lt_of_lt_one_right (mul_pos hm lp) (u_lt_one lp)).trans (by linarith),gt⟩
  obtain ⟨z,hz,hz'⟩ := intermediate_value_Ioo (by linarith : l ≤ r) c i
  have zp := lp.trans hz.1
  have mono : StrictMonoOn f (Ioi 0) := by
    intro i hi j hj hij
    exact mul_lt_mul_of_pos_left (u_strict hi hj hij) (mul_pos hm hi) |>.trans
      (mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left hij hm) (u_pos hj))
  exact ⟨z,⟨zp,(flat_eq hm zp).mpr hz'⟩,fun _ b =>
    mono.injOn b.1 zp (((flat_eq hm b.1).mp b.2).trans hz'.symm)⟩

end Prefix

section JumpCenter

theorem gap_shift (hl : 0 < L) : 3*L*(L-2) < gap L := by
  have x := mul_nonneg hl.le (mul_nonneg (sq_nonneg (L-10/3)) (by linarith : 0 ≤ L+32/3))
  linarith [gap_four hl]

theorem center_large (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D) (hl : 0 < L) :
    D/m+5/6 < center m D L := by
  have q := gap_pos hl
  have k : 1 ≤ D/m := (one_le_div hm).mpr (hu.trans hd)
  rw [expansion hm hl]
  have e : -(1/6 : ℝ) < L*(D/m-L/2)/gap L := by
    rw [lt_div_iff₀ q]
    linarith [gap_shift hl, mul_le_mul_of_nonneg_left k hl.le]
  linarith

theorem high_ell (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D) (hl : 0 < L) :
    85/36 < m*center m D L^2-D^2 := by
  have d : 0 < D := by linarith
  have t := center_large hm hu hd hl
  have b : 85/36 ≤ m*(D/m+5/6)^2-D^2 := by
    field_simp
    have c := mul_nonneg (sub_nonneg.mpr hu) (by nlinarith : 0 ≤ 36*D^2-25*m)
    linarith [mul_le_mul_of_nonneg_left hd hm.le]
  have e := mul_lt_mul_of_pos_left (sq_lt_sq' (show -(center m D L) < D/m+5/6 by
    linarith [show 0 < D/m by positivity]) t) hm
  linarith

theorem long_side (hm : 0 < m) (hl : 0 < L) (h : m*L*(2*a-L)=k) :
    a < L ↔ √(k/m)<L := by
  rw [Real.sqrt_lt' hl, div_lt_iff₀ hm]
  constructor
  · intro p
    linarith [mul_pos (mul_pos hm hl) (sub_pos.mpr p)]
  intro p
  apply lt_of_sub_pos
  exact pos_of_mul_pos_right (by linarith : 0 < m*L*(L-a)) (by positivity)

def massL (L : ℝ) := 1-(1+L)*exp (-L)
def cross (m D k L : ℝ) :=
  (m*(L-2)+k/L)*massL L - 2*D*(1-exp (-L))+m*L^2*exp (-L)

theorem massL_id (L : ℝ) : massL L = gap L/exp L := by
  have := exp_pos L
  unfold massL gap
  rw [exp_neg]
  field_simp
  ring

theorem massL_pos (hl : 0 < L) : 0 < massL L := by
  rw [massL_id]
  exact div_pos (gap_pos hl) (exp_pos L)

theorem massL_der (L : ℝ) : HasDerivAt massL (L*exp (-L)) L := by
  have p := ((((hasDerivAt_id' L).const_add 1).mul (hasDerivAt_id' L).neg.exp)).const_sub 1
  change HasDerivAt massL _ _ at p
  convert p using 1
  simp only [Pi.neg_apply]
  ring

theorem cross_der (m D k : ℝ) (hl : 0 < L) :
    HasDerivAt (cross m D k)
      ((m-k/L^2)*massL L+(k-2*D)*exp (-L)) L := by
  have x := hasDerivAt_id' L
  have y := x.neg.exp
  have e := ((((x.sub_const 2).const_mul m).add ((hasDerivAt_const L k).div x hl.ne')).mul
    (massL_der L)).sub ((y.const_sub 1).const_mul (2*D))
  have p := e.add ((((x.pow 2).const_mul m).mul y))
  change HasDerivAt (cross m D k) _ _ at p
  convert p using 1
  simp only [Pi.neg_apply, Pi.pow_apply, Pi.div_apply, Pi.add_apply]
  field_simp
  ring

theorem cross_id (hm : 0 < m) (hl : 0 < L) :
    cross m D k L=(k-m*L*(2*center m D L-L))*(massL L/L) := by
  have x := gap_pos hl
  have y := exp_pos L
  rw [expansion hm hl]
  unfold cross
  rw [massL_id, exp_neg]
  field_simp
  unfold gap
  ring

theorem zero_iff (hm : 0 < m) (hl : 0 < L) :
    cross m D k L=0 ↔ m*L*(2*center m D L-L)=k := by
  rw [cross_id hm hl, mul_eq_zero, or_iff_left (div_pos (massL_pos hl) hl).ne',
    sub_eq_zero,eq_comm]

theorem cross_rises (hm : 0 < m) (kp : 0 < k) (hk : 2*D ≤ k) :
    StrictMonoOn (cross m D k) (Ici (√(k/m))) := by
  have z := sqrt_pos.mpr (div_pos kp hm)
  apply strictMonoOn_of_deriv_pos (convex_Ici _)
    (fun _ he => (cross_der _ _ _ (z.trans_le he)).continuousAt.continuousWithinAt)
  rw [interior_Ici]
  intro x hx
  have e := z.trans hx
  have c : k/x^2 < m := by
    rw [div_lt_iff₀ (sq_pos_of_pos e),mul_comm m,← div_lt_iff₀ hm]
    exact (Real.sqrt_lt' e).mp hx
  rw [(cross_der _ _ _ e).deriv]
  exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr c) (massL_pos e))
    (mul_nonneg (sub_nonneg.mpr hk) (exp_pos _).le)

theorem cross_signal (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D)
    (kp : 0 < k) (hk : k ≤ D^2+1) :
    cross m D k (√(k/m)) < 0 := by
  set b := √(k/m)
  have hb : 0 < b := sqrt_pos.mpr (div_pos kp hm)
  have e : m*b^2=k := by
    rw [Real.sq_sqrt (div_pos kp hm).le]
    field_simp
  have t : b < center m D b := by
    by_contra! h
    have p := center_large hm hu hd hb
    have d : 0 < D := by linarith
    have q := mul_le_mul_of_nonneg_left (pow_le_pow_left₀
      (by linarith [show 0 < D/m by positivity] : 0 ≤ center m D b) h 2) hm.le
    linarith [high_ell hm hu hd hb]
  rw [cross_id hm hb]
  apply mul_neg_of_neg_of_pos _ (div_pos (massL_pos hb) hb)
  linarith [mul_pos (mul_pos hm hb) (sub_pos.mpr t)]

theorem cross_far (hm : 0 < m) (hl : 0 < L) (kp : 0 < k)
    (e : 2*(D/m+1) < L) : 0 < cross m D k L := by
  have q : 2*center m D L < L := by
    rw [expansion hm hl]
    have p := div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hl
      (by linarith : D/m-L/2 < 0)) (gap_pos hl)
    linarith
  rw [cross_id hm hl]
  exact mul_pos (sub_pos.mpr ((mul_neg_of_pos_of_neg (mul_pos hm hl)
    (sub_neg.mpr q)).trans kp)) (div_pos (massL_pos hl) hl)

theorem jump_unique (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D)
    (hb : 2*D ≤ k) (hk : k ≤ D^2+1) :
    ∃! L, 0 < L ∧ center m D L < L ∧ m*L*(2*center m D L-L)=k := by
  have kp : 0 < k := by linarith
  let b := √(k/m)
  have bp : 0 < b := sqrt_pos.mpr (div_pos kp hm)
  let r := max b (2*(D/m+1))+1
  have rb : b < r := by unfold r; linarith [le_max_left b (2*(D/m+1))]
  have rd : 2*(D/m+1) < r := by unfold r; linarith [le_max_right b (2*(D/m+1))]
  have cr : ContinuousOn (cross m D k) (Icc b r) :=
    fun _ he => (cross_der _ _ _ (bp.trans_le he.1)).continuousAt.continuousWithinAt
  have e : 0 ∈ Ioo (cross m D k b) (cross m D k r) :=
    ⟨cross_signal hm hu hd kp hk, cross_far hm (bp.trans rb) kp rd⟩
  obtain ⟨z,hz,hz'⟩ := intermediate_value_Ioo rb.le cr e
  have zp := bp.trans hz.1
  have t := (zero_iff hm zp).mp hz'
  refine ⟨z,⟨zp,(long_side hm zp t).mpr hz.1,t⟩,?_⟩
  rintro l ⟨lp,la,eq⟩
  exact (cross_rises hm kp hb).injOn ((long_side hm lp eq).mp la).le hz.1.le
    (((zero_iff hm lp).mpr eq).trans hz'.symm)

end JumpCenter

section DerivativeSign

theorem exp2Bound {z : ℝ} (hz : 0 ≤ z) :
    z^2 ≤ 16*exp (z/2-2) := by
  have b : z/4 ≤ exp (z/4-1) := by linarith [add_one_le_exp (z/4-1)]
  rw [show z/2-2 = (z/4-1)+(z/4-1) by ring, exp_add]
  linarith [pow_le_pow_left₀ (by linarith : 0 ≤ z/4) b 2]

theorem exp550 : (230 : ℝ) < exp (11/2) := by
  have e : (149/50:ℝ) < exp (11/10) := by
    have q := gap_four (by norm_num : (0:ℝ) < 11/10)
    unfold gap at q
    linarith
  rw [show (11/2:ℝ)=(5:ℕ)*(11/10:ℝ) by norm_num,exp_natCast_mul]
  linarith [pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 149/50) e.le 5]

theorem exp3Bound : (16:ℝ) < exp 3 := by
  have q := gap_four (by norm_num : (0:ℝ) < 3)
  unfold gap at q
  linarith

theorem d0_max (hl : 3 < L) :
    L^2 *(L-3)^2 < (6/5)*(exp L-1) := by
  have h := mul_le_mul (exp2Bound (by linarith : 0 ≤ L))
    (exp2Bound (by linarith : 0 ≤ L-3)) (sq_nonneg _) (by positivity)
  have a : L^2*(L-3)^2 * exp (11/2) ≤ 256*exp L := by
    apply (mul_le_mul_of_nonneg_right h (exp_pos _).le).trans
    rw [show 16*exp (L/2-2)*(16*exp ((L-3)/2-2))*exp (11/2)
      = 256*(exp (L/2-2)*exp ((L-3)/2-2)*exp (11/2)) by ring,
      ← exp_add,← exp_add,show L/2-2+((L-3)/2-2)+11/2=L by ring]
  have t : 16 < exp L := exp3Bound.trans (exp_lt_exp.mpr hl)
  linarith [mul_le_mul_of_nonneg_left exp550.le
    (mul_nonneg (sq_nonneg L) (sq_nonneg (L-3)))]

def charge (D k L : ℝ) := (k-2*D)/(2*(exp L-1))

theorem charge_bound (hd : 1 ≤ D) (hk : k ≤ D^2+1) (hl : D+2 < L) :
    charge D k L*L*D < 3/5 := by
  have h : 3 < L := by linarith
  have d : 0 < D := by linarith
  have l : 0 < L := by linarith
  have x := sub_pos.mpr (one_lt_exp_iff.mpr l)
  have e : (k-2*D)*(L*D) ≤ (L-3)^2*L^2 :=
    mul_le_mul (by nlinarith : k-2*D ≤ (L-3)^2) (by nlinarith) (by positivity) (by positivity)
  unfold charge
  field_simp
  linarith [d0_max h]

theorem gap_v (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D) (hl : 0 < L)
    (ha : center m D L < L) (he : m*L*(2*center m D L-L) = k)
    (hb : k ≤ D^2+1) :
    7/6 < L-center m D L := by
  have v : 49/36 < m*(L-center m D L)^2 := by
    linarith [high_ell hm hu hd hl]
  nlinarith [mul_le_mul_of_nonneg_right hu (sq_nonneg (L-center m D L))]

theorem long_jump (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D) (hl : 0 < L)
    (ha : center m D L < L) (he : m*L*(2*center m D L-L) = k)
    (hb : k ≤ D^2+1) : D+2 < L := by
  have d : D ≤ D/m := (le_div_iff₀ hm).mpr (mul_le_of_le_one_right (by linarith) hu)
  linarith [center_large hm hu hd hl, gap_v hm hu hd hl ha he hb]

theorem strict_force (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D) (hl : 0 < L)
    (ha : center m D L < L) (he : m*L*(2*center m D L-L) = k)
    (hb : k ≤ D^2+1) :
    charge D k L*L*D < m*(L-center m D L)*(center m D L-D*tau L) := by
  have d : 0 < D := by linarith
  have g : 5/6 < m*(center m D L-D*tau L) := by
    have p := mul_lt_mul_of_pos_left (center_large hm hu hd hl) hm
    have e : m*(D/m+5/6)=D+5*m/6 := by field_simp
    have k1 := mul_nonneg (sub_nonneg.mpr hd) (sub_nonneg.mpr hu)
    have k2 := mul_lt_mul_of_pos_left (tau_lt_one hl) (mul_pos hm d)
    linarith
  have f := mul_lt_mul_of_pos_left g (by linarith : 0 < L-center m D L)
  linarith [gap_v hm hu hd hl ha he hb,
    charge_bound hd hb (long_jump hm hu hd hl ha he hb)]

theorem centered_derivative {m D k a L ap Lp kp : ℝ}
    (h₁ : m*tau L*ap + charge D k L*Lp = 1)
    (h₂ : m*L*ap - m*(L-a)*Lp = kp/2) :
    (m*tau L*(L-a)+charge D k L*L)*(m*ap)=m*(L-a)+charge D k L*kp/2 := by
  linear_combination m*(L-a)*h₁ + charge D k L*h₂

theorem ell_grows {ap Lp kp : ℝ}
    (hm : 0 < m) (hu : m ≤ 1) (hd : 1 ≤ D) (hl : 0 < L)
    (ha : center m D L < L) (he : m*L*(2*center m D L-L) = k)
    (hb : k ≤ D^2+1) (hk : 2*D ≤ k) (hp : 0 ≤ kp)
    (h₁ : m*tau L*ap + charge D k L*Lp = 1)
    (h₂ : m*L*ap - m*(L-center m D L)*Lp = kp/2) :
    D < m*center m D L*ap := by
  have d : 0 < D := by linarith
  have v := sub_pos.mpr ha
  have q := sub_pos.mpr (one_lt_exp_iff.mpr hl)
  have c : 0 ≤ charge D k L :=
    div_nonneg (sub_nonneg.mpr hk) (by positivity)
  have e := centered_derivative h₁ h₂
  have ca := (div_pos d hm).trans (center_gt hm d hl)
  apply lt_of_mul_lt_mul_left _ (show 0 ≤ m*tau L*(L-center m D L)+charge D k L*L by
    have := tau_pos hl
    positivity)
  linarith [strict_force hm hu hd hl ha he hb,
    congrArg (fun z => center m D L*z) e,
    mul_nonneg (mul_nonneg ca.le c) hp]

theorem ell_grows_flat {ap : ℝ} (hm : 0 < m) (hu : m ≤ 1)
    (hd : 0 < D) (hl : 0 < L) (h : m*tau L*ap = 1) :
    D < m*center m D L*ap := by
  have d : D ≤ D/m := (le_div_iff₀ hm).mpr (mul_le_of_le_one_right hd.le hu)
  have q := tau_pos hl
  apply lt_of_mul_lt_mul_left _ q.le
  linarith [center_gt hm hd hl, mul_lt_mul_of_pos_right (tau_lt_one hl) hd,
    congrArg (fun z => center m D L*z) h]

end DerivativeSign

end FreeContact
end

#print axioms FreeContact.after_zero
#print axioms FreeContact.gap_der
#print axioms FreeContact.gap_pos
#print axioms FreeContact.gap_two
#print axioms FreeContact.gap_three
#print axioms FreeContact.gap_four
#print axioms FreeContact.denU_der
#print axioms FreeContact.denU_pos
#print axioms FreeContact.topU_der
#print axioms FreeContact.topU_pos
#print axioms FreeContact.tilt_pos
#print axioms FreeContact.tilt_lt
#print axioms FreeContact.tilt_lower
#print axioms FreeContact.tilt_der
#print axioms FreeContact.tilt_falls
#print axioms FreeContact.tilt_rises
#print axioms FreeContact.matchD_der
#print axioms FreeContact.matchD_gt
#print axioms FreeContact.matchD_strict
#print axioms FreeContact.matchD_unique
#print axioms FreeContact.hit_der
#print axioms FreeContact.hit_strict
#print axioms FreeContact.matching_identity
#print axioms FreeContact.strict_contact
#print axioms FreeContact.jump_row
#print axioms FreeContact.E_der
#print axioms FreeContact.S_der
#print axioms FreeContact.E_pos
#print axioms FreeContact.S_two
#print axioms FreeContact.E_two
#print axioms FreeContact.sharp_exp
#print axioms FreeContact.u_der
#print axioms FreeContact.u_pos
#print axioms FreeContact.u_lt_one
#print axioms FreeContact.u_lt_L
#print axioms FreeContact.du_lt_one
#print axioms FreeContact.sharp_identity
#print axioms FreeContact.sharp_u
#print axioms FreeContact.du_pos
#print axioms FreeContact.u_strict
#print axioms FreeContact.shift_strict
#print axioms FreeContact.drift_strict
#print axioms FreeContact.tau_pos
#print axioms FreeContact.tau_lt_one
#print axioms FreeContact.R₂_pos
#print axioms FreeContact.expansion
#print axioms FreeContact.center_gt
#print axioms FreeContact.flat_eq
#print axioms FreeContact.flat_center
#print axioms FreeContact.flat_unique
#print axioms FreeContact.gap_shift
#print axioms FreeContact.center_large
#print axioms FreeContact.high_ell
#print axioms FreeContact.long_side
#print axioms FreeContact.massL_id
#print axioms FreeContact.massL_pos
#print axioms FreeContact.massL_der
#print axioms FreeContact.cross_der
#print axioms FreeContact.cross_id
#print axioms FreeContact.zero_iff
#print axioms FreeContact.cross_rises
#print axioms FreeContact.cross_signal
#print axioms FreeContact.cross_far
#print axioms FreeContact.jump_unique
#print axioms FreeContact.exp2Bound
#print axioms FreeContact.exp550
#print axioms FreeContact.exp3Bound
#print axioms FreeContact.d0_max
#print axioms FreeContact.charge_bound
#print axioms FreeContact.gap_v
#print axioms FreeContact.long_jump
#print axioms FreeContact.strict_force
#print axioms FreeContact.centered_derivative
#print axioms FreeContact.ell_grows
#print axioms FreeContact.ell_grows_flat
