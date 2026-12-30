import RootValues

/-! Rational change of variables on the unbounded part of the graph.
The increasing branch maps the open ray onto an open ray. The absolute
Jacobian is retained until the sign has been proved. -/
open Set Real MeasureTheory
namespace LocalBox
noncomputable section

def bend (a f e r : ℝ) := a+f*r+e*r⁻¹
def jac (f e r : ℝ) := f-e*(r⁻¹)^2

structure Chart (L a q c z k f e : ℝ) : Prop where
  low : 1 ≤ z
  kp : 0 ≤ k
  qp : 0 < q
  fp : 0 < f
  ep : 0 ≤ e
  start : bend a f e z = L
  slope : e < f*z^2
  coeff : c = -(4*q^2*f*e)
  plus : f*(1-q) = 1
  minus : e*(1+q) = k

namespace Chart
variable {L a q c z k f e : ℝ}

theorem build {g : ℝ} (hl : 1 ≤ z) (hk : 0 ≤ k) (hq : 0 < q) (hu : q < 1)
    (hg : 0 < g) (hf : f = 1/(1-q)) (he : e = k/(1+q))
    (hc : g^2-c-q^2*(L-a)^2 = 0) (hz : z = (1-q)/(2*q)*(q*(L-a)+g))
    (hK : k = -c*(1-q^2)/(2*2*q^2)) : Chart L a q c z k f e := by
  have h₀ := sub_pos.mpr hu
  have hp := zero_lt_one.trans_le hl
  have h₁ : f*(1-q) = 1 := (eq_div_iff h₀.ne').mp hf
  have h₂ : e*(1+q) = k := (eq_div_iff (by positivity)).mp he
  have h₃ : 4*q^2*e = -c*(1-q) := by
    apply mul_right_cancel₀ (show 1+q ≠ 0 by positivity)
    have t := (eq_div_iff (by positivity)).mp hK
    rw [mul_assoc (4*q^2),h₂]
    linarith only [t]
  have h₄ : 2*q*z = (1-q)*(q*(L-a)+g) := by
    rw [hz]; field_simp
  have s₁ : 2*q*f*z = q*(L-a)+g := by
    rw [show 2*q*f*z = f*(2*q*z) by ring,h₄,← mul_assoc,h₁,one_mul]
  have s₂ : 2*q*e = z*(q*(L-a)-g) := by
    apply mul_left_cancel₀ (show 2*q ≠ 0 by positivity)
    rw [← mul_assoc (2*q) z,h₄,show 2*q*(2*q*e) = 4*q^2*e by ring,h₃]
    linear_combination (1-q)*hc
  have s₃ : f*z+e*z⁻¹ = L-a := by
    apply mul_left_cancel₀ (show 2*q ≠ 0 by positivity)
    rw [mul_add,← mul_assoc,← mul_assoc,s₁,s₂]
    field_simp
    ring
  have s₄ : e < f*z^2 := by
    apply lt_of_mul_lt_mul_left _ (show 0 ≤ 2*q by positivity)
    rw [s₂,show 2*q*(f*z^2) = 2*q*f*z*z by ring,s₁]
    linarith only [mul_pos hg hp]
  refine ⟨hl,hk,hq,by rw [hf]; positivity,by rw [he]; positivity,?_,s₄,?_,h₁,h₂⟩
  · unfold bend; linarith only [s₃]
  · rw [show 4*q^2*f*e = 4*q^2*e*f by ring,h₃]
    linear_combination -c*h₁

theorem jbound (h : Chart L a q c z k f e) {r : ℝ} (hr : z ≤ r) :
    e < f*r^2 :=
  h.slope.trans_le (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (zero_le_one.trans h.low) hr 2) h.fp.le)

theorem jpos (h : Chart L a q c z k f e) {r : ℝ} (hr : z ≤ r) :
    0 < jac f e r := by
  have hp := zero_lt_one.trans_le (h.low.trans hr)
  rw [jac,inv_pow,← div_eq_mul_inv]
  exact sub_pos.mpr ((div_lt_iff₀ (by positivity)).mpr (h.jbound hr))

theorem radical (h : Chart L a q c z k f e) {r : ℝ} (hr : z ≤ r) :
    √(c+q^2*(bend a f e r-a)^2) = q*(f*r-e*r⁻¹) := by
  have hp := zero_lt_one.trans_le (h.low.trans hr)
  have hg : 0 ≤ q*(f*r-e*r⁻¹) := by
    apply mul_nonneg h.qp.le
    rw [← div_eq_mul_inv]
    exact sub_nonneg.mpr ((div_le_iff₀ hp).mpr (by linarith only [h.jbound hr]))
  rw [show c+q^2*(bend a f e r-a)^2 = (q*(f*r-e*r⁻¹))^2 by
    rw [h.coeff,bend]
    field_simp
    ring]
  exact sqrt_sq hg

theorem expo (h : Chart L a q c z k f e) {r : ℝ} (hr : z ≤ r) (D : ℝ) :
    exp (-1+√(c+q^2*(bend a f e r-a)^2)+D-bend a f e r) =
      exp (D-1-a)*(exp (-r)*exp (-(k*r⁻¹))) := by
  rw [h.radical hr,bend,← exp_add,← exp_add]
  congr 1
  linear_combination -r*h.plus-r⁻¹*h.minus

theorem deriv_bend (h : Chart L a q c z k f e) {r : ℝ} (hr : z ≤ r) :
    HasDerivAt (bend a f e) (jac f e r) r := by
  have hp := zero_lt_one.trans_le (h.low.trans hr)
  have h₁ := (((hasDerivAt_id' r).const_mul f).const_add a).add
    ((hasDerivAt_inv hp.ne').const_mul e)
  simpa only [sub_eq_add_neg,jac,inv_pow,mul_neg,mul_one] using! h₁

theorem cont (h : Chart L a q c z k f e) : ContinuousOn (bend a f e) (Ici z) :=
  fun _ hr => (h.deriv_bend hr).continuousAt.continuousWithinAt

theorem inc (h : Chart L a q c z k f e) : StrictMonoOn (bend a f e) (Ici z) := by
  apply strictMonoOn_of_deriv_pos (convex_Ici _) h.cont
  intro r hr
  have hp : z ≤ r := interior_subset hr
  rw [(h.deriv_bend hp).deriv]
  exact h.jpos hp

theorem image (h : Chart L a q c z k f e) : bend a f e '' Ioi z = Ioi L := by
  apply Subset.antisymm
  · rintro _ ⟨r,hr,rfl⟩
    rw [mem_Ioi,← h.start]
    exact h.inc (mem_Ici.mpr le_rfl) (Ioi_subset_Ici_self hr) hr
  intro t ht
  let R := max z ((t-a)/f)
  have hR : z ≤ R := le_max_left _ _
  have hp := zero_lt_one.trans_le (h.low.trans hR)
  have hi := (div_le_iff₀ h.fp).mp (show (t-a)/f ≤ R from le_max_right ..)
  have hu : t ≤ bend a f e R := by
    unfold bend
    linarith only [hi,mul_nonneg h.ep (inv_nonneg.mpr hp.le)]
  have hn : bend a f e z < t := h.start.trans_lt ht
  obtain ⟨r,hr,he⟩ := intermediate_value_Icc hR (h.cont.mono Icc_subset_Ici_self)
    (show t ∈ Icc (bend a f e z) (bend a f e R) from ⟨hn.le,hu⟩)
  refine ⟨r,lt_of_le_of_ne hr.1 ?_,he⟩
  rintro rfl
  exact hn.ne he

theorem transport (h : Chart L a q c z k f e) (g : ℝ → ℝ) :
    (IntegrableOn g (Ioi L) ↔
      IntegrableOn (fun t => |jac f e t| * g (bend a f e t)) (Ioi z)) ∧
    (∫ t in Ioi L, g t) = ∫ t in Ioi z, |jac f e t| * g (bend a f e t) := by
  have hj (r : ℝ) (hr : r ∈ Ioi z) : HasDerivWithinAt (bend a f e) (jac f e r) (Ioi z) r :=
    (h.deriv_bend (mem_Ioi.mp hr).le).hasDerivWithinAt
  have hi := h.inc.injOn.mono Ioi_subset_Ici_self
  rw [← h.image]
  exact ⟨integrableOn_image_iff_integrableOn_abs_deriv_smul measurableSet_Ioi hj hi g,
    integral_image_eq_integral_abs_deriv_smul measurableSet_Ioi hj hi g⟩
end Chart
end
end LocalBox

#print axioms LocalBox.Chart.build
#print axioms LocalBox.Chart.jbound
#print axioms LocalBox.Chart.jpos
#print axioms LocalBox.Chart.radical
#print axioms LocalBox.Chart.expo
#print axioms LocalBox.Chart.deriv_bend
#print axioms LocalBox.Chart.cont
#print axioms LocalBox.Chart.inc
#print axioms LocalBox.Chart.image
#print axioms LocalBox.Chart.transport
