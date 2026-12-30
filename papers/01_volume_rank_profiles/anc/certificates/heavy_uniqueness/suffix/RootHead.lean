import RootRows

/-! Exact integration identities for the two active prefix constraints.
The affine prefix is split where its logarithm has argument 2 after
factoring out the constant term. Both resulting intervals start at 0. -/
open Real Set MeasureTheory
namespace LocalBox
noncomputable section

structure Cell (s : Set ℝ) (f : ℝ → ℝ) (v : ℝ) : Prop where
  int : IntegrableOn f s
  val : (∫ t in s, f t) = v

namespace Cell
variable {s : Set ℝ} {f g : ℝ → ℝ} {v w : ℝ}

theorem plus (h : Cell s f v) (k : Cell s g w) :
    Cell s (fun t => f t+g t) (v+w) :=
  ⟨h.int.add k.int,by rw [integral_add h.int k.int,h.val,k.val]⟩

theorem minus (h : Cell s f v) (k : Cell s g w) :
    Cell s (fun t => f t-g t) (v-w) :=
  ⟨h.int.sub k.int,by rw [integral_sub h.int k.int,h.val,k.val]⟩

theorem scale (h : Cell s f v) (c : ℝ) :
    Cell s (fun t => c*f t) (c*v) :=
  ⟨h.int.const_mul c,by rw [integral_const_mul,h.val]⟩

theorem change (h : Cell s f v) (hs : MeasurableSet s)
    (he : ∀ t ∈ s, g t = f t) : Cell s g v :=
  ⟨h.int.congr_fun (fun _ ht => (he _ ht).symm) hs,
    (setIntegral_congr_fun hs (show EqOn g f s from he)).trans h.val⟩

theorem avg (r : ℝ) {T : ℝ} (h : 0 ≤ T) (hf : Continuous f) :
    Cell (Ioc 0 T) (fun t => exp (r*t)*f t) (aver r T f) := by
  have a : Continuous (fun t => exp (r*t)*f t) := by fun_prop
  exact ⟨a.continuousOn.integrableOn_Icc.mono_set Ioc_subset_Icc_self,
    (intervalIntegral.integral_of_le h).symm⟩

theorem mon (r : ℝ) {T : ℝ} (h : 0 ≤ T) (n : ℕ) :
    Cell (Ioc 0 T) (fun t => exp (r*t)*t^n) (mom r T 0 n) := by
  simpa only [mom,pow_zero,one_mul] using
    (avg r h (f := fun t => t^n) (by fun_prop))

theorem glue {L : ℝ} (h : Cell (Ioc 0 L) f v) (k : Cell (Ioi L) f w) (hL : 0 ≤ L) :
    Cell (Ioi 0) f (v+w) := by
  have hd : Disjoint (Ioc (0:ℝ) L) (Ioi L) :=
    disjoint_left.mpr (fun _ hx hy => not_lt.mpr hx.2 hy)
  rw [← Ioc_union_Ioi_eq_Ioi hL]
  exact ⟨integrableOn_union.mpr ⟨h.int,k.int⟩,
    by rw [setIntegral_union hd measurableSet_Ioi h.int k.int,h.val,k.val]⟩

end Cell

namespace Rows

def af (v : V) (t : ℝ) := 1+u.val v*(exp (20/23*t)-1)
def ordP (v : V) (t : ℝ) := log (af v t)-D.val v
def lag (v : V) (t : ℝ) :=
  ordP v t^2+2*ordP v t+((q.val v)^2*(a.val v)^2-(D.val v)^2)-
    (q.val v)^2*(t-a.val v)^2
def rhs (v : V) (r t : ℝ) := exp (-(r*t))*lag v t

theorem LL (v : V) : L.val v = bC*(h.val v+x.val v) := rfl
theorem uu (v : V) : u.val v = 1/(1+exp (h.val v)) := rfl
theorem GG (v : V) : G.val v = 1-D.val v-ell (h.val v) := rfl
theorem gg (v : V) : g.val v = G.val v+x.val v+ell (x.val v) := rfl
theorem CC (v : V) : C.val v = 1+D.val v^2-q.val v^2*a.val v^2 := rfl
theorem zz (v : V) : z.val v = (1-q.val v)/(2*q.val v) *
    (q.val v*(L.val v-a.val v)+g.val v) := rfl
theorem kk (v : V) : k.val v = -C.val v*(1-q.val v^2)/(2*2*q.val v^2) := rfl
theorem ff (v : V) : f.val v = 1/(1-q.val v) := rfl
theorem ee (v : V) : e.val v = k.val v/(1+q.val v) := rfl
theorem WW (v : V) : W.val v = exp (D.val v-1-a.val v) := rfl

theorem af_form (v : V) (t : ℝ) :
    af v t = (1+exp (20/23*t-h.val v))/(1+exp (-h.val v)) := by
  unfold af
  rw [uu,exp_sub,exp_neg]
  have h₀ := exp_pos (h.val v)
  field_simp
  ring

theorem af_pos (v : V) (t : ℝ) : 0 < af v t := by rw [af_form]; positivity

theorem rhs_ct (v : V) (r : ℝ) : Continuous (rhs v r) := by
  have h₁ : Continuous (af v) := by unfold af; fun_prop
  have h₂ : Continuous (fun t => log (af v t)) :=
    h₁.log (fun t => (af_pos v t).ne')
  have h₃ : Continuous (ordP v) := h₂.sub continuous_const
  unfold rhs lag
  fun_prop

theorem gates (v : V) (t : ℝ) :
    1+ordP v (bC*(h.val v-t)) = G.val v+ell t ∧
    1+ordP v (bC*(h.val v+t)) = G.val v+t+ell t := by
  have h₁ : 20/23*(bC*(h.val v-t))-h.val v = -t := by unfold bC; ring
  have h₂ : 20/23*(bC*(h.val v+t))-h.val v = t := by unfold bC; ring
  have p : log (1+exp t) = t+ell t := by
    have p₁ : 1+exp t = exp t*(1+exp (-t)) := by
      rw [mul_add,mul_one,← exp_add,add_neg_cancel,exp_zero,add_comm]
    rw [p₁,log_mul (by positivity) (by positivity),log_exp,ell]
  unfold ordP
  rw [af_form,af_form,h₁,h₂,log_div (by positivity) (by positivity),
    log_div (by positivity) (by positivity),p,GG]
  unfold ell
  constructor <;> ring

theorem lag_form (v : V) (t : ℝ) :
    lag v t = (1+ordP v t)^2-C.val v-q.val v^2*(t-a.val v)^2 := by
  rw [CC,lag]; ring

theorem contact (v : V) : lag v (L.val v) = row0.val v := by
  change _ = (g.val v)^2-C.val v-q.val v^2*(L.val v-a.val v)^2
  rw [lag_form,LL,(gates v (x.val v)).2,gg]


def pC (v : V) :=
  G.val v^2-1-D.val v^2-q.val v^2*bC*h.val v*(bC*h.val v-2*a.val v)
def pL (v : V) (sg sl : ℝ) :=
  2*(sl*G.val v-sg*q.val v^2*bC*(bC*h.val v-a.val v))
def pQ (v : V) (sl : ℝ) := sl-q.val v^2*bC^2
def poly (v : V) (sg sl t : ℝ) :=
  pC v+pL v sg sl*t+pQ v sl*t^2+2*G.val v*ell t+2*sl*(t*ell t)+ell t^2

def mass (v : V) (sg sl r T : ℝ) :=
  pC v*mom r T 0 0+pL v sg sl*mom r T 0 1+pQ v sl*mom r T 0 2+
    2*G.val v*lgM r T+2*sl*lgN r T+lgQ r T

theorem block_mass (v : V) (i : Fin 5) (sg sl : J) {r : ℝ} {ri : I} {p : Cover3}
    (ht : ri.Has r) (hn : r ≠ 0) (hp : p.Sound r (p0 i)) :
    (block i sg sl ht hn hp).val v = mass v (sg.val v) (sl.val v) r (v i) := rfl

theorem poly_left (v : V) (t : ℝ) : lag v (bC*(h.val v-t)) = poly v (-1) 0 t := by
  rw [lag_form,(gates v t).1,CC,poly,pC,pL,pQ]; ring

theorem poly_right (v : V) (t : ℝ) : lag v (bC*(h.val v+t)) = poly v 1 1 t := by
  rw [lag_form,(gates v t).2,CC,poly,pC,pL,pQ]; ring

theorem poly_cell (v : V) (sg sl r : ℝ) {T : ℝ} (hT : 0 ≤ T) :
    Cell (Ioc 0 T) (fun t => exp (r*t)*poly v sg sl t) (mass v sg sl r T) := by
  have t0 := (Cell.mon r hT 0).scale (pC v)
  have t1 := (Cell.mon r hT 1).scale (pL v sg sl)
  have t2 := (Cell.mon r hT 2).scale (pQ v sl)
  have u0 := (Cell.avg r hT J.ctEll).scale (2*G.val v)
  have u1 := (Cell.avg r hT (f := fun t => t*ell t) (continuous_id.mul J.ctEll)).scale (2*sl)
  have u2 := Cell.avg r hT (f := fun t => ell t^2) (J.ctEll.pow 2)
  apply (((((t0.plus t1).plus t2).plus u0).plus u1).plus u2).change measurableSet_Ioc
  intro t _
  unfold poly
  ring

theorem halves (v : V) (r : ℝ) (hH : 0 ≤ h.val v) (hX : 0 ≤ x.val v) :
    (∫ t in (0:ℝ)..h.val v, rhs v r (bC*(h.val v-t))) =
      exp (-(r*bC*h.val v))*mass v (-1) 0 (r*bC) (h.val v) ∧
    (∫ t in (0:ℝ)..x.val v, rhs v r (bC*(h.val v+t))) =
      exp (-(r*bC*h.val v))*mass v 1 1 (-(r*bC)) (x.val v) := by
  constructor
  · rw [intervalIntegral.integral_of_le hH]
    apply Cell.val
    apply ((poly_cell v (-1) 0 (r*bC) hH).scale _).change measurableSet_Ioc
    intro t _
    rw [rhs,poly_left,show -(r*(bC*(h.val v-t))) = -(r*bC*h.val v)+r*bC*t by ring,
      exp_add,mul_assoc]
  · rw [intervalIntegral.integral_of_le hX]
    apply Cell.val
    apply ((poly_cell v 1 1 (-(r*bC)) hX).scale _).change measurableSet_Ioc
    intro t _
    rw [rhs,poly_right,show -(r*(bC*(h.val v+t))) = -(r*bC*h.val v)+ -(r*bC)*t by ring,
      exp_add,mul_assoc]

theorem pre_sum (v : V) (r : ℝ) (hH : 0 ≤ h.val v) (hX : 0 ≤ x.val v) :
    (∫ t in Ioc 0 (L.val v), rhs v r t) = bC*exp (-(r*bC*h.val v))*
      (mass v (-1) 0 (r*bC) (h.val v)+mass v 1 1 (-(r*bC)) (x.val v)) := by
  have hr := rhs_ct v r
  have hL : 0 ≤ L.val v := by rw [LL,bC]; positivity
  have hc : bC ≠ 0 := by norm_num [bC]
  have pp := intervalIntegral.integral_comp_mul_left (a := (0:ℝ))
    (b := h.val v+x.val v) (rhs v r) hc
  rw [mul_zero,smul_eq_mul,← LL,intervalIntegral.integral_of_le hL] at pp
  let F := fun t => rhs v r (bC*t)
  have ct : Continuous F := hr.comp (continuous_const.mul continuous_id)
  have p₁ := intervalIntegral.integral_comp_sub_left (a := (0:ℝ)) (b := h.val v) F (h.val v)
  have p₂ := intervalIntegral.integral_comp_add_left (a := (0:ℝ)) (b := x.val v) F (h.val v)
  rw [sub_self,sub_zero] at p₁
  rw [add_zero] at p₂
  have m := halves v r hH hX
  have u := intervalIntegral.integral_add_adjacent_intervals
    (ct.intervalIntegrable (μ := volume) 0 (h.val v))
    (ct.intervalIntegrable (h.val v) (h.val v+x.val v))
  rw [← p₁,← p₂] at u
  unfold F at u
  rw [m.1,m.2,pp] at u
  rw [← mul_add] at u
  rw [mul_assoc bC, u,mul_inv_cancel_left₀ hc]


theorem pre1 (v : V) (hH : 0 ≤ h.val v) (hX : 0 ≤ x.val v) :
    (∫ t in Ioc 0 (L.val v), exp (-t)*lag v t) = row1.val v := by
  have p := pre_sum v 1 hH hX
  simp only [rhs,one_mul] at p
  rw [p,show -bC = -23/20 by norm_num [bC]]
  rfl

theorem pre2 (v : V) (hH : 0 ≤ h.val v) (hX : 0 ≤ x.val v) :
    (∫ t in Ioc 0 (L.val v), exp (-(3/23*t))*lag v t) = row2.val v := by
  have e : beta*bC = bR := by norm_num [beta,bC,bR]
  have p := pre_sum v beta hH hX
  rw [e,show -bR = -3/20 by norm_num [bR]] at p
  exact p


def prefixW (v : V) (t : ℝ) := exp (ordP v t+D.val v-t)

theorem weight (v : V) (t : ℝ) :
    prefixW v t = (1-u.val v)*exp (-1*t)+u.val v*exp (-beta*t) := by
  rw [prefixW,ordP,sub_add_cancel,sub_eq_add_neg,exp_add,exp_log (af_pos v t)]
  unfold af
  have q₁ : exp (20/23*t)*exp (-t) = exp (-beta*t) := by
    rw [← exp_add]; unfold beta; congr 1; ring
  rw [← q₁,neg_one_mul]
  ring

theorem monW (v : V) (hL : 0 ≤ L.val v) (n : ℕ) :
    Cell (Ioc 0 (L.val v)) (fun t => prefixW v t*t^n)
      ((1-u.val v)*mom (-1) (L.val v) 0 n+u.val v*mom (-beta) (L.val v) 0 n) := by
  apply (((Cell.mon (-1) hL n).scale (1-u.val v)).plus
    ((Cell.mon (-beta) hL n).scale (u.val v))).change measurableSet_Ioc
  intro t _
  rw [weight]
  ring

theorem first_left (v : V) (hL : 0 ≤ L.val v) :
    Cell (Ioc 0 (L.val v)) (fun t => prefixW v t*(t-a.val v))
      ((blend J.w1).val v-a.val v*(blend J.w0).val v) := by
  apply ((monW v hL 1).minus ((monW v hL 0).scale (a.val v))).change measurableSet_Ioc
  intro t _
  ring

theorem second_left (v : V) (hL : 0 ≤ L.val v) :
    Cell (Ioc 0 (L.val v)) (fun t => prefixW v t*((t-a.val v)^2-target))
      ((blend J.w2).val v-2*a.val v*(blend J.w1).val v+
        (a.val v^2-target)*(blend J.w0).val v) := by
  apply (((monW v hL 2).minus ((monW v hL 1).scale (2*a.val v))).plus
    ((monW v hL 0).scale (a.val v^2-target))).change measurableSet_Ioc
  intro t _
  ring

end Rows
end
end LocalBox

#print axioms LocalBox.Cell.plus
#print axioms LocalBox.Cell.minus
#print axioms LocalBox.Cell.scale
#print axioms LocalBox.Cell.change
#print axioms LocalBox.Cell.avg
#print axioms LocalBox.Cell.mon
#print axioms LocalBox.Cell.glue
#print axioms LocalBox.Rows.LL
#print axioms LocalBox.Rows.uu
#print axioms LocalBox.Rows.GG
#print axioms LocalBox.Rows.gg
#print axioms LocalBox.Rows.CC
#print axioms LocalBox.Rows.zz
#print axioms LocalBox.Rows.kk
#print axioms LocalBox.Rows.ff
#print axioms LocalBox.Rows.ee
#print axioms LocalBox.Rows.WW
#print axioms LocalBox.Rows.af_form
#print axioms LocalBox.Rows.af_pos
#print axioms LocalBox.Rows.rhs_ct
#print axioms LocalBox.Rows.gates
#print axioms LocalBox.Rows.lag_form
#print axioms LocalBox.Rows.contact
#print axioms LocalBox.Rows.block_mass
#print axioms LocalBox.Rows.poly_left
#print axioms LocalBox.Rows.poly_right
#print axioms LocalBox.Rows.poly_cell
#print axioms LocalBox.Rows.halves
#print axioms LocalBox.Rows.pre_sum
#print axioms LocalBox.Rows.pre1
#print axioms LocalBox.Rows.pre2
#print axioms LocalBox.Rows.weight
#print axioms LocalBox.Rows.monW
#print axioms LocalBox.Rows.first_left
#print axioms LocalBox.Rows.second_left
