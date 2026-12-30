import RootFixed
import RootMoments
import ProgramD_Suffix

/-!
Unconditional sample theorem. Start at `LocalBox.sample`.
The only arithmetic outside the real field in this proof is reduced
inside Lean; no sampling or external numerical input is assumed.
-/
open SuffixBound Real Set Filter
open scoped Topology
namespace LocalBox
noncomputable section
namespace Rows

theorem parameters {v : V} (hv : v ∈ U) :
    SampleBox (u.val v) (D.val v) (a.val v) (q.val v) (L.val v) := by
  have a₁ := box_a hv
  have d₁ := box_D hv
  have q₁ := box_q hv
  have q₂ := box_q2 hv
  have u₁ := box_slope hv
  have l₁ := box_L hv
  exact ⟨le_trans (by norm_num) q₁.1,q₂.1,q₂.2,a₁.1,a₁.2,d₁.1,d₁.2,
    le_trans (by norm_num) u₁.1,le_trans u₁.2 (by norm_num),le_trans (by norm_num) l₁.1⟩

theorem at_chart {v : V} (hv : v ∈ U) (h0 : row0.val v = 0) : ChartAt v := by
  have hz := box_z hv
  have hk := box_k hv
  have hq := box_q hv
  have hg := box_g hv
  exact Chart.build (le_trans (by norm_num) hz.1) (le_trans (by norm_num) hk.1)
    (lt_of_lt_of_le (by norm_num) hq.1) (lt_of_le_of_lt hq.2 (by norm_num))
    (lt_of_lt_of_le (by norm_num) hg.1) (ff v) (ee v) h0 (zz v) (kk v)

theorem weight_full (v : V) :
    unnorm (piece (u.val v) (D.val v) (a.val v) (q.val v) (L.val v)) (D.val v) = full v := by
  funext t
  by_cases he : t ≤ L.val v
  · rw [unnorm,piece,full,ite_eq_left he,ite_eq_left he]; rfl
  rw [unnorm,piece,full,ite_eq_right he,ite_eq_right he,tailWeight,Q,CC]
  rw [show 1-(q.val v^2*a.val v^2-D.val v^2)=1+D.val v^2-q.val v^2*a.val v^2 by ring]

theorem to_five {v : V} (hv : v ∈ U) (hs : residual v = 0) :
    Five (u.val v) (D.val v) (a.val v) (q.val v) (L.val v) := by
  have hb := parameters hv
  have hl : 0 ≤ L.val v := le_trans (by norm_num) hb.s₁
  have hh : 0 ≤ h.val v := le_trans (by norm_num) (box_h hv).1
  have hx : 0 ≤ x.val v := le_trans (by norm_num) (box_x hv).1
  have hi (i : Fin 5) : (rows i).val v = 0 := congrFun hs i
  have hc := at_chart hv (hi 0)
  refine ⟨hb, (contact v).trans (hi 0), (pre1 v hh hx).trans (hi 1),
    (pre2 v hh hx).trans (hi 2),?_,?_⟩
  · rw [weight_full]
    exact (time₁ v hl hc).trans (hi 3)
  · rw [weight_full]
    exact (time₂ v hl hc).trans (hi 4)

theorem existence :
    ∃ u D a q s, Five u D a q s ∧ y0 < benchmark D a q ∧ benchmark D a q < y0+1/10^43 := by
  obtain ⟨v,⟨hv,hs⟩,_⟩ := root
  exact ⟨_,_,_,_,_,to_five hv hs,height_bounds hv⟩

end Rows

section Join
variable {u D a q s : ℝ} {F : ℝ → ℝ}

theorem jump (h : Joined F u D a q s) :
    HasDerivWithinAt F (grad (20/23) u s) (Iic s) s ∧
      HasDerivWithinAt F (speed q a (q^2*a^2-D^2) s) (Ici s) s ∧
      speed q a (q^2*a^2-D^2) s < grad (20/23) u s := by
  have hs : 0 < s := by linarith only [h.s₁]
  have b := h.toSampleBox
  refine ⟨?_,?_,(h.speeds (le_refl s)).2⟩
  · apply (b.slope.ord_d D s).hasDerivWithinAt.congr_of_eventuallyEq _
      (h.left s hs.le le_rfl)
    filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hs)]
      with x hx hx'
    exact h.left x (mem_Ioi.mp hx').le hx
  have p : HasDerivAt (Q q a (q^2*a^2-D^2)) (q^2*(2*(s-a))) s := by
    have d := (((hasDerivAt_id' s).sub_const a).pow 2).const_mul (q^2)
    norm_num at d
    exact d.const_add (1-(q^2*a^2-D^2))
  have k := (p.sqrt b.pos.ne').const_add (-1)
  rw [show q^2*(2*(s-a))/(2*√(Q q a (q^2*a^2-D^2) s)) =
      speed q a (q^2*a^2-D^2) s by unfold speed; ring] at k
  exact k.hasDerivWithinAt.congr (fun t ht => h.right t ht) (h.right s le_rfl)

theorem break_at (h : Joined F u D a q s) : ¬ DifferentiableAt ℝ F s := by
  intro hd
  obtain ⟨l,r,hl⟩ := jump h
  have h₁ := (l.derivWithin (uniqueDiffWithinAt_Iic s)).symm.trans
    (hd.hasDerivAt.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Iic s))
  have h₂ := (r.derivWithin (uniqueDiffWithinAt_Ici s)).symm.trans
    (hd.hasDerivAt.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ici s))
  exact hl.ne (h₂.trans h₁.symm)

theorem reg_iff (h : Joined F u D a q s) {t : ℝ} (ht : 0 < t) :
    DifferentiableAt ℝ F t ↔ t ≠ s := by
  refine ⟨fun hf he => break_at h (he ▸ hf),fun hn => ?_⟩
  rcases hn.lt_or_gt with he|he
  · exact (h.diff_left ht he).differentiableAt
  obtain ⟨_,hp⟩ := h.diff_right he
  exact hp.differentiableAt

theorem log_iff (h : Joined F u D a q s) {t : ℝ} (ht : 0 < t) :
    DifferentiableAt ℝ (fun x => log (radius (canonical F D) (3/23) x)) t ↔ t ≠ s := by
  simp only [radius_spec,log_exp]
  rw [← reg_iff h ht]
  refine ⟨fun he => ?_,fun he => he.add_const D⟩
  simpa only [add_sub_cancel_right] using he.sub_const D

-- No affine or upper-root piece can straddle the join. No restrictions
-- on the coefficients are needed, even for a degenerate radicand.
def OnePiece (A : ℝ → ℝ) (l r : ℝ) : Prop :=
  (∃ i j : ℝ, ∀ t ∈ Icc l r, radius A (3/23) t = i+j*exp (20/23*t)) ∨
  (∃ i j m b : ℝ, ∀ t ∈ Icc l r, log (radius A (3/23) t) = i+√(j+m*(t-b)^2))

theorem no_crossing (h : Joined F u D a q s) {l r : ℝ} (hl : 0 ≤ l) (ha : l < s)
    (hb : s < r) : ¬ OnePiece (canonical F D) l r := by
  have hs := hl.trans_lt ha
  have bad : ¬ DifferentiableAt ℝ
      (fun x => log (radius (canonical F D) (3/23) x)) s := fun hh =>
    ((log_iff h hs).mp hh) rfl
  have eq : s ∈ Icc l r := ⟨ha.le,hb.le⟩
  rintro (⟨i,j,H⟩|⟨i,j,m,b,H⟩)
  · have hp : i+j*exp (20/23*s) ≠ 0 := by
      rw [← H s eq,radius_spec]; exact (exp_pos _).ne'
    have d : DifferentiableAt ℝ (fun t => i+j*exp (20/23*t)) s := by fun_prop
    apply bad
    apply (d.log hp).congr_of_eventuallyEq
    filter_upwards [Icc_mem_nhds ha hb] with t ht
    rw [H t ht]
  have hd : 0 < √(j+m*(s-b)^2) := by
    have H₁ := H s eq
    have H₂ := H l ⟨le_rfl,ha.le.trans hb.le⟩
    rw [radius_spec,log_exp,h.left _ hs.le le_rfl] at H₁
    rw [radius_spec,log_exp,h.left _ hl ha.le] at H₂
    linarith only [H₁,H₂,h.toSampleBox.slope.ord_inc D ha,sqrt_nonneg (j+m*(l-b)^2)]
  have d : DifferentiableAt ℝ (fun t => j+m*(t-b)^2) s := by fun_prop
  apply bad
  apply (d.sqrt (sqrt_pos.mp hd).ne').const_add i |>.congr_of_eventuallyEq
  filter_upwards [Icc_mem_nhds ha hb] with t ht
  exact H t ht

end Join

def Two (A : ℝ → ℝ) (s : ℝ) : Prop := 0 < s ∧ OnePiece A 0 s ∧
  ∀ r : ℝ, s < r → OnePiece A s r

theorem two_iff {F : ℝ → ℝ} {u D a q s : ℝ} (h : Joined F u D a q s) (l : ℝ) :
    Two (canonical F D) l ↔ l = s := by
  have hs : 0 < s := by linarith only [h.s₁]
  constructor
  · rintro ⟨hl,H,G⟩
    rcases lt_trichotomy l s with r|r|r
    · exact False.elim (no_crossing h hl.le r (lt_add_one s) (G (s+1) (r.trans (lt_add_one s))))
    · exact r
    · exact False.elim (no_crossing h le_rfl hs r H)
  rintro rfl
  refine ⟨hs,Or.inl ⟨1-u,u,?_⟩,?_⟩
  · intro t ht
    rw [radius_spec,h.left_exp ht.1 ht.2,aff]; ring
  intro r _
  refine Or.inr ⟨D-1,1-(q^2*a^2-D^2),q^2,a,?_⟩
  intro t ht
  rw [radius_spec,log_exp,h.right t ht.1,Q]; ring

section Uniqueness
variable {u D a q s u' D' a' q' s' : ℝ}

def canon (u D a q s : ℝ) := canonical (piece u D a q s) D

theorem compare_five (h : Five u D a q s) (k : Five u' D' a' q' s') :
    benchmark D a q ≤ benchmark D' a' q' ∧
    (benchmark D' a' q' ≤ benchmark D a q →
      ∀ t : ℝ, 0 ≤ t → canon u D a q s t = canon u' D' a' q' s' t) := by
  obtain ⟨d,hd,hc,hm,h₀,hr,hw,hx,hy⟩ := (five_to_global k).1
  have v := (five_to_global h).2.2 _ d hd hc hm (zero_le_one.trans h₀.ge)
    hr ⟨0,le_rfl,zero_lt_one.trans_le h₀.ge⟩ hw
  rw [hx,hy,sub_self,mul_zero,add_zero,sub_zero] at v
  refine ⟨sub_nonneg.mp ((mul_nonneg (by norm_num [k₀]) (sq_nonneg _)).trans v.1),?_⟩
  intro he
  obtain ⟨c,_,eq⟩ := v.2 he
  have g := eq 0 le_rfl
  rw [h₀,h.join.base_one,mul_one] at g
  intro t ht
  unfold canon
  rw [eq t ht,← g,one_mul]

theorem raw_center {v F : ℝ → ℝ} {Z : ℝ} (h : LocalRows v F u D a q s Z) :
    raw v (fun t => F t+D) 0 = D := by
  have hv := h.moments.2
  have he : (fun t => v t*(F t+D)) = (fun t => v t*F t+D*v t) := by ext; ring
  unfold raw
  rw [he]
  unfold tail
  erw [MeasureTheory.integral_add hv.i₁ (hv.iw.const_mul D),MeasureTheory.integral_const_mul]
  change raw v F 0+D*tail v 0 = _
  rw [h.center,h.norm]
  ring

theorem logs_equal (h : Five u D a q s) (k : Five u' D' a' q' s') :
    ∀ t : ℝ, 0 ≤ t →
      piece u D a q s t+D = piece u' D' a' q' s' t+D' := by
  have eq := (compare_five h k).2 (compare_five k h).1
  intro t ht
  have h₁ : radius (canon u D a q s) (3/23) t = radius (canon u' D' a' q' s') (3/23) t :=
    eq _ (sub_nonneg.mpr (Real.one_le_exp_iff.mpr (mul_nonneg (by norm_num) ht)))
  rw [canon,canon,radius_spec,radius_spec] at h₁
  exact Real.exp_injective h₁

theorem eq_param (h : Five u D a q s) (k : Five u' D' a' q' s') : u = u' := by
  have E := congrArg exp (logs_equal h k 1 zero_le_one)
  rw [h.join.left_exp zero_le_one (by linarith only [h.s₁]),
    k.join.left_exp zero_le_one (by linarith only [k.s₁])] at E
  have h₁ : 0 < exp (20/23*1)-1 := sub_pos.mpr (one_lt_exp_iff.mpr (by norm_num))
  exact mul_right_cancel₀ h₁.ne' (add_left_cancel E)

theorem all_logs (h : Five u D a q s) (k : Five u' D' a' q' s') :
    (fun t => piece u D a q s t+D) = (fun t => piece u' D' a' q' s' t+D') := by
  have hu := eq_param h k
  funext t
  rcases le_total 0 t with hp|hp
  · exact logs_equal h k t hp
  rw [piece,piece,ite_eq_left (by linarith only [hp,h.s₁]),ite_eq_left (by linarith only [hp,k.s₁]),
    ordinate,ordinate,hu,sub_add_cancel,sub_add_cancel]

theorem params_unique (h : Five u D a q s) (k : Five u' D' a' q' s') :
    u = u' ∧ D = D' ∧ a = a' ∧ q = q' ∧ s = s' := by
  have e := all_logs h k
  have eh := h.local_rows
  have ek := k.local_rows
  have w : unnorm (piece u D a q s) D = unnorm (piece u' D' a' q' s') D' := by
    funext t
    rw [unnorm,unnorm,congrFun e t]
  have d := raw_center eh
  rw [w,e] at d
  have d' : D = D' := d.symm.trans (raw_center ek)
  have m := eh.mean
  rw [w] at m
  have m' : a = a' := m.symm.trans ek.mean
  have u₁ := eq_param h k
  have ht := le_antisymm (compare_five h k).1 (compare_five k h).1
  have q₁ : q = q' := by
    have ha : a^2 < 9817/1000 :=
      (pow_le_pow_left₀ (by linarith only [h.a₁]) h.a₂ 2).trans_lt (by norm_num)
    unfold benchmark at ht
    rw [← d',← m'] at ht
    have p : q^2 = q'^2 :=
      mul_right_cancel₀ (sub_pos.mpr ha).ne' (by linarith only [ht])
    exact (sq_eq_sq₀ h.qpos k.qpos).mp p
  refine ⟨u₁,d',m',q₁,?_⟩
  have e₁ : piece u D a q s = piece u' D' a' q' s' := by
    funext t
    have H := congrFun e t
    rw [← d'] at H ⊢
    exact add_right_cancel H
  by_contra hn
  have r := (reg_iff k.join (show 0 < s by linarith only [h.s₁])).mpr hn
  rw [← e₁] at r
  exact break_at h.join r

end Uniqueness

/-- Existence, uniqueness on the entire region in `Five` (not just the
tiny numerical cube), one compulsory and sufficient break, the ordinate,
and the global stability inequality including the equality case. -/
theorem sample :
    ∃ u D a q s : ℝ, Five u D a q s ∧
    (∀ U E b p t, Five U E b p t → u = U ∧ D = E ∧ a = b ∧ q = p ∧ s = t) ∧
    Rows.y0 < benchmark D a q ∧ benchmark D a q < Rows.y0+1/10^43 ∧
    (∀ l, Two (canon u D a q s) l ↔ l = s) ∧
    (∀ l r, 0 ≤ l → l < s → s < r → ¬ OnePiece (canon u D a q s) l r) ∧
    let A := canonical (piece u D a q s) D
    let v := prob (unnorm (piece u D a q s) D)
    (∃ c > 0, ConcaveOn ℝ (Ici 0) A ∧ MonotoneOn A (Ici 0) ∧
      A 0 = 1 ∧ ContinuousWithinAt A (Ici 0) 0 ∧
      tail (layer A (3/23) c) 0 = 1 ∧ xOf A c = 8817/1000 ∧ yOf A c = benchmark D a q) ∧
    (∀ x y : ℝ, s ≤ x → x < y →
      ¬ ∃ i j : ℝ, ∀ t ∈ Icc x y, radius A (3/23) t = i+j*exp (20/23*t)) ∧
    (∀ (R : ℝ → ℝ) (c : ℝ), 0 < c → ConcaveOn ℝ (Ici 0) R → MonotoneOn R (Ici 0) →
      0 ≤ R 0 → ContinuousWithinAt R (Ici 0) 0 → (∃ y, 0 ≤ y ∧ 0 < R y) →
      tail (layer R (3/23) c) 0 = 1 →
      k₀*(TV (layer R (3/23) c) v)^2 ≤
        yOf R c-benchmark D a q-q^2*(xOf R c-8817/1000) ∧
      (yOf R c ≤ benchmark D a q+q^2*(xOf R c-8817/1000) →
        ∃ k > 0, ∀ x : ℝ, 0 ≤ x → R x = k*A x)) := by
  obtain ⟨u,D,a,q,s,h,hu,hv⟩ := Rows.existence
  exact ⟨u,D,a,q,s,h,fun _ _ _ _ _ k => params_unique h k,hu,hv,
    two_iff h.join,fun _ _ => no_crossing h.join,five_to_global h⟩

/-- Radius argument here is exp(20t/23)-1. Equality of radii is only
asserted on its nonnegative domain. Zero at the origin is allowed. -/
structure Admissible (R : ℝ → ℝ) (c : ℝ) : Prop where
  pos : 0 < c
  concave : ConcaveOn ℝ (Ici 0) R
  growing : MonotoneOn R (Ici 0)
  base : 0 ≤ R 0
  regular : ContinuousWithinAt R (Ici 0) 0
  nonempty : ∃ y, 0 ≤ y ∧ 0 < R y
  mass : tail (layer R (3/23) c) 0 = 1
  moment : xOf R c = 8817/1000

/-- This includes all finite affine splines, with or without a cap.
Even a single nontrivial affine segment arbitrarily far out suffices. -/
def LateLines (R : ℝ → ℝ) := ∀ T : ℝ, ∃ s t : ℝ, T ≤ s ∧ s < t ∧
  ∃ i j : ℝ, ∀ x ∈ Icc s t, radius R (3/23) x = i+j*exp (20/23*x)

/-- A formulation that does not mention any of the five auxiliary equations. -/
theorem fixed_x :
    ∃ (A : ℝ → ℝ) (c : ℝ), Admissible A c ∧ A 0 = 1 ∧
      Rows.y0 < yOf A c ∧ yOf A c < Rows.y0+1/10^43 ∧
      (∃! l, Two A l) ∧
      ∀ (R : ℝ → ℝ) (d : ℝ), Admissible R d →
        yOf A c ≤ yOf R d ∧
        (yOf R d ≤ yOf A c → ∃ k > 0, ∀ t : ℝ, 0 ≤ t → R t = k*A t) ∧
        (R 0 = 1 → yOf R d ≤ yOf A c → EqOn R A (Ici 0)) ∧
        (LateLines R → yOf A c < yOf R d) := by
  obtain ⟨u,D,a,q,s,_,_,lo,hi,cut,_,g⟩ := sample
  obtain ⟨⟨c,hc,hA,hM,hB,hR,hN,hX,hY⟩,nogap,bound⟩ := g
  let A := canon u D a q s
  have hb : A 0 = 1 := hB
  have h₀ : Admissible A c :=
    ⟨hc,hA,hM,zero_le_one.trans hb.ge,hR,⟨0,le_rfl,zero_lt_one.trans_le hb.ge⟩,hN,hX⟩
  have hy : yOf A c = benchmark D a q := hY
  refine ⟨A,c,h₀,hb,lo.trans_eq hy.symm,hy.trans_lt hi,
    ⟨s,(cut s).mpr rfl,fun t ht => (cut t).mp ht⟩,?_⟩
  intro R d p
  have b := bound R d p.pos p.concave p.growing p.base p.regular p.nonempty p.mass
  rw [p.moment,sub_self,mul_zero,add_zero,sub_zero,← hy] at b
  have yl := sub_nonneg.mp ((mul_nonneg (by norm_num [k₀]) (sq_nonneg _)).trans b.1)
  refine ⟨yl,b.2,?_,?_⟩
  · intro hv he
    obtain ⟨k,_,g₀⟩ := b.2 he
    have t := g₀ 0 le_rfl
    rw [hv,hB,mul_one] at t
    intro x hx
    rw [g₀ x hx,← t,one_mul]
    rfl
  intro late
  by_contra! he
  obtain ⟨k,hk,eq⟩ := b.2 he
  obtain ⟨l,r,sl,lr,i,j,hij⟩ := late (max (0:ℝ) s)
  apply nogap l r ((le_max_right ..).trans sl) lr
  refine ⟨i/k,j/k,?_⟩
  intro t ht
  have hp : 0 ≤ t := ((le_max_left ..).trans sl).trans ht.1
  have e := hij t ht
  unfold radius at e ⊢
  rw [eq _ (sub_nonneg.mpr (one_le_exp_iff.mpr (mul_nonneg (by norm_num) hp)))] at e
  rw [div_mul_eq_mul_div,← add_div,eq_div_iff hk.ne',mul_comm]
  exact e

end
end LocalBox

#print axioms LocalBox.Rows.parameters
#print axioms LocalBox.Rows.at_chart
#print axioms LocalBox.Rows.weight_full
#print axioms LocalBox.Rows.to_five
#print axioms LocalBox.Rows.existence
#print axioms LocalBox.jump
#print axioms LocalBox.break_at
#print axioms LocalBox.reg_iff
#print axioms LocalBox.log_iff
#print axioms LocalBox.no_crossing
#print axioms LocalBox.two_iff
#print axioms LocalBox.compare_five
#print axioms LocalBox.raw_center
#print axioms LocalBox.logs_equal
#print axioms LocalBox.eq_param
#print axioms LocalBox.all_logs
#print axioms LocalBox.params_unique
#print axioms LocalBox.sample
#print axioms LocalBox.fixed_x
