import RootHead
import RootChart

/-! From tail moments to the centred time equations. -/
open Real Set MeasureTheory
namespace LocalBox
noncomputable section

def tailWeight (a q c D t : ℝ) := exp (-1+√(c+q^2*(t-a)^2)+D-t)

namespace Chart
variable {L a q c z k f e : ℝ}

theorem subst_cell (h : Chart L a q c z k f e) (D : ℝ)
    (P : ℝ → ℝ) {m : ℝ} {B : ℝ → ℝ} (hm : Cell (Ioi z) B m)
    (identity : ∀ t ∈ Ioi z,
      jac f e t*(exp (-t)*exp (-(k*t⁻¹)))*P (bend a f e t-a) = B t) :
    Cell (Ioi L) (fun x => tailWeight a q c D x * P (x-a)) (exp (D-1-a)*m) := by
  let H := fun x => tailWeight a q c D x * P (x-a)
  obtain ⟨hi,he⟩ := h.transport H
  suffices hc : Cell (Ioi z) (fun t => |jac f e t| * H (bend a f e t)) (exp (D-1-a)*m) from
    ⟨hi.mpr hc.int,he.trans hc.val⟩
  apply (hm.scale (exp (D-1-a))).change measurableSet_Ioi
  intro t ht
  have hl := (mem_Ioi.mp ht).le
  unfold H tailWeight
  rw [abs_of_pos (h.jpos hl),h.expo hl,← identity t ht]; ring

theorem unit_cell (h : Chart L a q c z k f e) (n : ℕ) :
    Cell (Ioi z) (tf k n) (tm z k n) :=
  ⟨tf_int n h.low h.kp,rfl⟩

theorem zeroth (h : Chart L a q c z k f e) (D : ℝ) :
    Cell (Ioi L) (tailWeight a q c D)
      (exp (D-1-a)*(f*tm z k 2-e*tm z k 4)) := by
  have t0 := ((h.unit_cell 2).scale f).minus ((h.unit_cell 4).scale e)
  have H := h.subst_cell D (fun _ => 1) t0
  simp only [mul_one] at H
  apply H
  intro t ht
  have hp := zero_lt_one.trans (h.low.trans_lt (mem_Ioi.mp ht))
  unfold tf phi jac
  field_simp

theorem linear (h : Chart L a q c z k f e) (D : ℝ) :
    Cell (Ioi L) (fun t => tailWeight a q c D t*(t-a))
      (exp (D-1-a)*(f^2*tm z k 1-e^2*tm z k 5)) := by
  have t1 := ((h.unit_cell 1).scale (f^2)).minus ((h.unit_cell 5).scale (e^2))
  apply h.subst_cell D (fun y => y) t1
  intro t ht
  have hp := zero_lt_one.trans (h.low.trans_lt (mem_Ioi.mp ht))
  unfold tf phi bend jac
  field_simp
  ring

theorem square (h : Chart L a q c z k f e) (D : ℝ) :
    Cell (Ioi L) (fun t => tailWeight a q c D t*(t-a)^2)
      (exp (D-1-a)*(f^2*f*tm z k 0+f^2*e*tm z k 2-e^2*f*tm z k 4-e^2*e*tm z k 6)) := by
  have t2 := ((((h.unit_cell 0).scale (f^2*f)).plus ((h.unit_cell 2).scale (f^2*e))).minus
    ((h.unit_cell 4).scale (e^2*f))).minus ((h.unit_cell 6).scale (e^2*e))
  apply h.subst_cell D (fun y => y^2) t2
  intro t ht
  have hp := zero_lt_one.trans (h.low.trans_lt (mem_Ioi.mp ht))
  unfold tf phi bend jac
  field_simp
  ring

end Chart

namespace Rows

def full (v : V) (t : ℝ) :=
  if t ≤ L.val v then prefixW v t else tailWeight (a.val v) (q.val v) (C.val v) (D.val v) t

def ChartAt (v : V) := Chart (L.val v) (a.val v) (q.val v) (C.val v)
  (z.val v) (k.val v) (f.val v) (e.val v)

theorem time₁ (v : V) (hL : 0 ≤ L.val v) (ht : ChartAt v) :
    (∫ t in Ioi 0, full v t*(t-a.val v)) = row3.val v := by
  have w := first_left v hL
  have t := Chart.linear ht (D.val v)
  apply Cell.val
  apply Cell.glue (w.change measurableSet_Ioc _) (t.change measurableSet_Ioi _) hL
  · intro t ht
    rw [full,ite_eq_left ht.2]
  · intro t ht
    rw [full,ite_eq_right (mem_Ioi.mp ht).not_ge]

theorem time₂ (v : V) (hL : 0 ≤ L.val v) (ht : ChartAt v) :
    (∫ t in Ioi 0, full v t*((t-a.val v)^2-target)) = row4.val v := by
  have w := second_left v hL
  have t := (Chart.square ht (D.val v)).minus ((Chart.zeroth ht (D.val v)).scale target)
  change _ = (blend J.w2).val v-2*a.val v*(blend J.w1).val v+
      (a.val v^2-target)*(blend J.w0).val v+
      W.val v*(tail2.val v-target*tail0.val v)
  rw [mul_sub (W.val v),mul_left_comm (W.val v) target,WW]
  apply Cell.val
  apply Cell.glue (w.change measurableSet_Ioc _) (t.change measurableSet_Ioi _) hL
  · intro t ht
    rw [full,ite_eq_left ht.2]
  · intro t ht
    rw [full,ite_eq_right (mem_Ioi.mp ht).not_ge]
    ring

end Rows
end
end LocalBox

#print axioms LocalBox.Chart.subst_cell
#print axioms LocalBox.Chart.unit_cell
#print axioms LocalBox.Chart.zeroth
#print axioms LocalBox.Chart.linear
#print axioms LocalBox.Chart.square
#print axioms LocalBox.Rows.time₁
#print axioms LocalBox.Rows.time₂
