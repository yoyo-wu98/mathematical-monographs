import RootRows

/-! A validated contraction. For existence it is enough to minimize
the displacement on a compact cube. Injectivity of the correction
matrix is verified separately and does not use an approximate inverse. -/
open Real Set
namespace LocalBox.Rows
noncomputable section

theorem move0 : dist (step p0) p0 ≤ rad/10 := by
  rw [dist_eq_norm,pi_norm_le_iff_of_nonneg (by have h := rpos; positivity)]
  intro i
  rw [Pi.sub_apply,Real.norm_eq_abs,abs_le]
  have h := (next_good i).pt
  have h' : decode (10^33) = rad/10 := by norm_num [decode,unitR,grid,rad]
  rw [← h']
  simp only [sBase,seedI,I.expand,I.pt,I.Has,decode,Int.cast_sub,Int.cast_add,
    add_div,sub_div] at h
  simp only [p0,decode]
  constructor <;> linarith only [h.1,h.2]

theorem lip {X Y : V} (hx : X ∈ U) (hy : Y ∈ U) :
    dist (step X) (step Y) ≤ 1/2*dist X Y := by
  rw [dist_eq_norm,dist_eq_norm,pi_norm_le_iff_of_nonneg (by positivity)]
  intro i
  rw [Pi.sub_apply,Real.norm_eq_abs]
  obtain ⟨v,hv,he⟩ := (next_good i).dif X hx Y hy
  rw [he,lin]
  have hl (j : Fin 5) : |v j| ≤ 1/1000 :=
    abs_le.mpr ((hv j).range (by norm_num [sLim,decode,unitR,grid])
      (by norm_num [sLim,decode,unitR,grid]))
  calc
    _ ≤ ∑ j, |v j*(X j-Y j)| := Finset.abs_sum_le_sum_abs ..
    _ ≤ ∑ _ : Fin 5, 1/1000*‖X-Y‖ := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul]
      exact mul_le_mul (hl j) (coord ..) (abs_nonneg _) (by norm_num)
    _ ≤ _ := by
      simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
      push_cast
      linarith only [norm_nonneg (X-Y)]

theorem self {x : V} (hx : x ∈ U) : step x ∈ U := by
  have h := lip hx center
  rw [U,Metric.mem_closedBall] at hx ⊢
  exact (dist_triangle (step x) (step p0) p0).trans (by linarith only [rpos,move0,h,hx])

theorem fixed : ∃ x ∈ U, step x = x := by
  have l : LipschitzOnWith (⟨1/2,by norm_num⟩ : NNReal) step U :=
    lipschitzOnWith_iff_dist_le_mul.mpr (fun _ hx _ hy => lip hx hy)
  have h : ContinuousOn (fun x => dist (step x) x) U := by
      simp only [dist_eq_norm]
      exact (l.continuousOn.sub continuousOn_id).norm
  obtain ⟨x,hx,hm⟩ := (isCompact_closedBall p0 rad).exists_isMinOn ⟨p0,center⟩ h
  have p : dist (step x) x ≤ dist (step (step x)) (step x) := hm (self hx)
  exact ⟨x,hx,dist_eq_zero.mp (by linarith only [lip (self hx) hx,p,dist_nonneg (x := step x) (y := x)])⟩

theorem unique {x y : V} (hx : x ∈ U) (hy : y ∈ U) (h : step x = x)
    (k : step y = y) : x = y := by
  have t := lip hx hy
  rw [h,k] at t
  exact dist_eq_zero.mp (by linarith only [t,dist_nonneg (x := x) (y := y)])

def corr (v : V) (i : Fin 5) :=
  y i 0*v 0 + y i 1*v 1 + y i 2*v 2 + y i 3*v 3 + y i 4*v 4

set_option maxHeartbeats 2000000 in
theorem ker (v : V) (h : ∀ i, corr v i = 0) : v = 0 := by
  have a0 := h 0
  have a1 := h 1
  have a2 := h 2
  have a3 := h 3
  have a4 := h 4
  norm_num [corr,y,Y] at a0 a1 a2 a3 a4
  funext i
  rw [Pi.zero_apply]
  fin_cases i <;> dsimp <;> linarith only [a0,a1,a2,a3,a4]

theorem step_eq (v : V) (i : Fin 5) : step v i = v i+ -corr (residual v) i := rfl

theorem iff_fixed (v : V) : residual v = 0 ↔ step v = v := by
  constructor
  · intro h; funext i; rw [step_eq,h]; simp [corr]
  · intro h
    apply ker
    intro i
    have e := step_eq v i
    rw [h] at e
    linarith only [e]

theorem root : ∃! v, v ∈ U ∧ residual v = 0 := by
  obtain ⟨v,hv,e⟩ := fixed
  exact ⟨v,⟨hv,(iff_fixed v).mpr e⟩,fun w hw =>
    unique hw.1 hv ((iff_fixed w).mp hw.2) e⟩

def checkI (j : J) (lo hi : ℤ) := j.ok && j.r.fits ⟨lo,hi⟩

theorem enclosure {j : J} {lo hi : ℤ} {v : V} (h : v ∈ U)
    (e : checkI j lo hi = true) :
    decode lo ≤ j.val v ∧ j.val v ≤ decode hi := by
  obtain ⟨ok,g⟩ := Bool.and_eq_true_iff.mp e
  exact ((j.cert ok).dom v h).enlarge (b := ⟨lo,hi⟩) g

def slope := (J.const (show ((I.num 20).byNat 23).Has (20/23) by
    norm_num [I.Has,I.num,I.byNat,decode,unitR,grid]))*u
def height := C+A*q.sqJ
def y0 : ℝ := 45474347060791968899258780328243356468641941/10^43

theorem box_h {v : V} (hv : v ∈ U) :
    3 ≤ h.val v ∧ h.val v ≤ 4 := by
  have ha := enclosure (j := h) (lo := 3*10^80) (hi := 4*10^80)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_x {v : V} (hv : v ∈ U) :
    5 ≤ x.val v ∧ x.val v ≤ 6 := by
  have ha := enclosure (j := x) (lo := 5*10^80) (hi := 6*10^80)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_L {v : V} (hv : v ∈ U) :
    930388000762855849/10^17 ≤ L.val v ∧ L.val v ≤ 930388000762855850/10^17 := by
  have ha := enclosure (j := L) (lo := 930388000762855849*10^63) (hi := 930388000762855850*10^63)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_q {v : V} (hv : v ∈ U) :
    74/10^2 ≤ q.val v ∧ q.val v ≤ 75/10^2 := by
  have ha := enclosure (j := q) (lo := 74*10^78) (hi := 75*10^78)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_q2 {v : V} (hv : v ∈ U) :
    5611280559640315/10^16 ≤ (q.val v)^2 ∧ (q.val v)^2 ≤ 5611280559640316/10^16 := by
  have ha := enclosure (j := q.sqJ) (lo := 5611280559640315*10^64) (hi := 5611280559640316*10^64)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_a {v : V} (hv : v ∈ U) :
    207759337304484/10^14 ≤ a.val v ∧ a.val v ≤ 207759337304485/10^14 := by
  have ha := enclosure (j := a) (lo := 207759337304484*10^66) (hi := 207759337304485*10^66)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_D {v : V} (hv : v ∈ U) :
    67888915163714/10^14 ≤ D.val v ∧ D.val v ≤ 67888915163715/10^14 := by
  have ha := enclosure (j := D) (lo := 67888915163714*10^66) (hi := 67888915163715*10^66)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_slope {v : V} (hv : v ∈ U) :
    3939721182139679/10^17 ≤ 20/23*u.val v ∧ 20/23*u.val v ≤ 3939721182139680/10^17 := by
  have ha := enclosure (j := slope) (lo := 3939721182139679*10^63) (hi := 3939721182139680*10^63)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_z {v : V} (hv : v ∈ U) :
    17/10^1 ≤ z.val v ∧ z.val v ≤ 19/10^1 := by
  have ha := enclosure (j := z) (lo := 17*10^79) (hi := 19*10^79)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_k {v : V} (hv : v ∈ U) :
    18/10^2 ≤ k.val v ∧ k.val v ≤ 19/10^2 := by
  have ha := enclosure (j := k) (lo := 18*10^78) (hi := 19*10^78)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_g {v : V} (hv : v ∈ U) :
    5 ≤ g.val v ∧ g.val v ≤ 6 := by
  have ha := enclosure (j := g) (lo := 5*10^80) (hi := 6*10^80)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha

theorem box_height {v : V} (hv : v ∈ U) :
    4547434706079196889925878032824335646864194185/10^45 ≤ height.val v ∧ height.val v ≤ 4547434706079196889925878032824335646864194196/10^45 := by
  have ha := enclosure (j := height) (lo := 4547434706079196889925878032824335646864194185*10^35) (hi := 4547434706079196889925878032824335646864194196*10^35)
    hv (by decide +kernel)
  norm_num [decode,unitR,grid] at ha ⊢
  exact ha


theorem height_bounds {v : V} (h : v ∈ U) :
    y0 < height.val v ∧ height.val v < y0+1/10^43 := by
  have t := box_height h
  unfold y0
  exact ⟨lt_of_lt_of_le (by norm_num) t.1,lt_of_le_of_lt t.2 (by norm_num)⟩

end
end LocalBox.Rows

#print axioms LocalBox.Rows.move0
#print axioms LocalBox.Rows.lip
#print axioms LocalBox.Rows.self
#print axioms LocalBox.Rows.fixed
#print axioms LocalBox.Rows.unique
#print axioms LocalBox.Rows.ker
#print axioms LocalBox.Rows.step_eq
#print axioms LocalBox.Rows.iff_fixed
#print axioms LocalBox.Rows.root
#print axioms LocalBox.Rows.enclosure
#print axioms LocalBox.Rows.box_h
#print axioms LocalBox.Rows.box_x
#print axioms LocalBox.Rows.box_L
#print axioms LocalBox.Rows.box_q
#print axioms LocalBox.Rows.box_q2
#print axioms LocalBox.Rows.box_a
#print axioms LocalBox.Rows.box_D
#print axioms LocalBox.Rows.box_slope
#print axioms LocalBox.Rows.box_z
#print axioms LocalBox.Rows.box_k
#print axioms LocalBox.Rows.box_g
#print axioms LocalBox.Rows.box_height
#print axioms LocalBox.Rows.height_bounds
