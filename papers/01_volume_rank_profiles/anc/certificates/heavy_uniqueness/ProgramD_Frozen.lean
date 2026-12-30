import ProgramD_Free

/-! Parameterization of the free contact by a fixed intercept e.
The scalar comparisons here precede imposing the last mean equation. -/

noncomputable section
open Real Set Filter MeasureTheory
open scoped Topology
namespace FreeContact

variable {m x y z e E₁ E₂ L f : ℝ}

section Paths

def delta (x : ℝ) := if x ≤ 1 then x else matchD (x-1)
def jump (x : ℝ) := if x ≤ 1 then 0 else x-1
def root (x : ℝ) := 1+jump x-delta x
def target (x : ℝ) := delta x^2+1-root x^2

theorem delta_flat (h : x ≤ 1) : delta x = x := ite_eq_left h
theorem root_flat (h : x ≤ 1) : root x = 1-x := by simp [root,jump,delta,h]
theorem target_flat (h : x ≤ 1) : target x = 2*x := by
  rw [target,root_flat h,delta_flat h]
  ring

theorem delta_jump (h : 1 < x) : delta x = matchD (x-1) := ite_eq_right (not_le.mpr h)
theorem root_jump (h : 1 < x) : root x = 1-tilt (x-1) := by
  simp only [root,jump,delta,ite_eq_right (not_le.mpr h),matchD]
  ring
theorem target_jump (h : 1 < x) : target x = hit (x-1) := by
  rw [matching_identity (sub_pos.mpr h)]
  simp [target,delta,root,jump,not_le.mpr h]

theorem delta_pos (h : 0 < x) : 0 < delta x := by
  rcases le_or_gt x 1 with l|l
  · rwa [delta_flat l]
  rw [delta_jump l]
  exact zero_lt_one.trans (matchD_gt (sub_pos.mpr l))

theorem delta_high (h : 1 ≤ x) : 1 ≤ delta x := by
  rcases h.eq_or_lt with e|q
  · rw [← e,delta_flat le_rfl]
  rw [delta_jump q]
  exact (matchD_gt (sub_pos.mpr q)).le

theorem delta_mono : StrictMono delta := by
  intro x y h
  rcases le_or_gt y 1 with r|r
  · rwa [delta_flat (h.le.trans r),delta_flat r]
  rw [delta_jump r]
  rcases le_or_gt x 1 with t|t
  · rw [delta_flat t]
    exact t.trans_lt (matchD_gt (sub_pos.mpr r))
  rw [delta_jump t]
  exact matchD_strict (sub_pos.mpr t) (sub_pos.mpr r) (show x-1 < y-1 by linarith)

theorem delta_le (x : ℝ) : delta x ≤ x := by
  rcases le_or_gt x 1 with r|r
  · exact (delta_flat r).le
  rw [delta_jump r,matchD]
  linarith [tilt_lt (sub_pos.mpr r)]

theorem root_nn (x : ℝ) : 0 ≤ root x := by
  rcases le_or_gt x 1 with r|r
  · exact (root_flat r).symm ▸ sub_nonneg.mpr r
  rw [root_jump r]
  exact (sub_pos.mpr (tilt_lt (sub_pos.mpr r))).le

theorem root_lt (h : 0 < x) : root x < 1 := by
  rcases le_or_gt x 1 with r|r
  · rw [root_flat r]
    exact sub_lt_self _ h
  rw [root_jump r]
  exact sub_lt_self _ (tilt_pos (sub_pos.mpr r))

theorem jump_cts : Continuous jump := by
  have h : jump = fun x => max 0 (x-1) := by
    ext x
    unfold jump
    split_ifs with hx
    · exact (max_eq_left (sub_nonpos.mpr hx)).symm
    · exact (max_eq_right (by linarith : 0 ≤ x-1)).symm
  rw [h]
  fun_prop

theorem delta_cts : Continuous delta := by
  apply continuous_iff_continuousAt.mpr
  intro x
  rcases lt_trichotomy x 1 with l|r|t
  · apply (show ContinuousAt (fun v : ℝ => v) x from continuousAt_id).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds l] with y hy
    exact delta_flat (mem_Iio.mp hy).le
  · subst x
    rw [Metric.continuousAt_iff]
    intro ε he
    refine ⟨ε,he,?_⟩
    intro y hy
    rw [Real.dist_eq,delta_flat le_rfl]
    rw [Real.dist_eq,abs_lt] at hy
    rcases le_or_gt y 1 with s|s
    · rw [delta_flat s]
      exact abs_lt.mpr hy
    exact abs_lt.mpr (by constructor <;> linarith [delta_le y,delta_high s.le])
  · have a := (matchD_der (sub_pos.mpr t)).comp x ((hasDerivAt_id' x).sub_const 1)
    apply a.continuousAt.congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds t] with y hy
    exact delta_jump hy

theorem root_cts : Continuous root :=
  (continuous_const.add jump_cts).sub delta_cts

theorem target_cts : Continuous target :=
  ((delta_cts.pow 2).add continuous_const).sub (root_cts.pow 2)

theorem target_ge (x : ℝ) : 2*delta x ≤ target x := by
  rcases le_or_gt x 1 with r|r
  · rw [delta_flat r,target_flat r]
  rw [delta_jump r,target_jump r]
  exact (strict_contact (sub_pos.mpr r)).le

theorem target_le (x : ℝ) : target x ≤ delta x^2+1 :=
  sub_le_self _ (sq_nonneg _)

theorem target_pos (h : 0 < x) : 0 < target x :=
  (mul_pos (by norm_num) (delta_pos h)).trans_le (target_ge x)

theorem matching (x : ℝ) :
    target x=2*exp (jump x)*(delta x-jump x) := by
  rcases le_or_gt x 1 with r|r
  · simp [target_flat r,jump,delta_flat r,r]
  rw [target_jump r,delta_jump r]
  simp [hit,jump,matchD,not_le.mpr r]

theorem costs (x : ℝ) :
    0 ≤ target x-2*delta x ∧ target x-2*delta x ≤ (delta x-1)^2 := by
  constructor
  · exact sub_nonneg.mpr (target_ge x)
  linarith [target_le x]

structure Motion (x d g : ℝ) : Prop where
  deltaDer : HasDerivAt delta d x
  rootDer : HasDerivAt root g x
  pos : 0 < d
  balance : 2*(exp (jump x)-1)*root x*g = (target x-2*delta x)*d
  gain : root x*g ≤ delta x*d

theorem motion_eq {d g : ℝ} (hd : HasDerivAt delta d x) (hg : HasDerivAt root g x)
    (hj : HasDerivAt jump (d+g) x) :
    2*(exp (jump x)-1)*root x*g = (target x-2*delta x)*d := by
  have e := (((hd.pow 2).add_const 1).sub (hg.pow 2))
  have p := (hj.exp.const_mul 2).mul (hd.sub hj)
  have z : HasDerivAt target _ x := e
  have q : target = (fun y => 2*exp (jump y)) * (delta-jump) :=
    funext matching
  rw [← q] at p
  have t := z.unique p
  simp only [Pi.sub_apply] at t
  norm_num at t
  unfold root at t
  rw [matching,show root x=1+jump x-delta x by rfl]
  linarith

theorem motion (h : x ≠ 1) : ∃ d g, Motion x d g := by
  rcases lt_or_gt_of_ne h with l|l
  · have e : HasDerivAt delta 1 x := (hasDerivAt_id' _).congr_of_eventuallyEq
      ((gt_mem_nhds l).mono (fun _ hw => delta_flat (mem_Iio.mp hw).le))
    have s : HasDerivAt root (-1) x := by
      convert ((hasDerivAt_id' x).const_sub 1).congr_of_eventuallyEq
        (show root =ᶠ[𝓝 x] fun y => 1-y from
          (gt_mem_nhds l).mono (fun _ hw => root_flat (mem_Iio.mp hw).le)) using 1
    refine ⟨1,-1,e,s,one_pos,?_,?_⟩
    · simp [delta_flat l.le,target_flat l.le,jump,l.le]
    rw [root_flat l.le,delta_flat l.le]
    linarith
  have p := sub_pos.mpr l
  have a := tilt_der p
  have d : HasDerivAt delta (1+tiltD (x-1)) x := by
    have q := (matchD_der p).comp x ((hasDerivAt_id' x).sub_const 1)
    rw [mul_one] at q
    exact q.congr_of_eventuallyEq ((lt_mem_nhds l).mono (fun _ hw => delta_jump hw))
  have g : HasDerivAt root (-tiltD (x-1)) x := by
    have q := (a.const_sub 1).comp x ((hasDerivAt_id' x).sub_const 1)
    rw [mul_one] at q
    exact q.congr_of_eventuallyEq ((lt_mem_nhds l).mono (fun _ hw => root_jump hw))
  have b : HasDerivAt jump (1+tiltD (x-1) + -tiltD (x-1)) x := by
    rw [show 1+tiltD (x-1) + -tiltD (x-1)=1 by ring]
    apply ((hasDerivAt_id' x).sub_const 1).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds l] with y hy
    exact ite_eq_right (not_le.mpr hy)
  refine ⟨_,_,d,g,?_,motion_eq d g b,?_⟩
  · linarith [tilt_lt p,tilt_rises p]
  rw [root_jump l,delta_jump l,matchD]
  linarith [tilt_rises p,mul_pos p (show 0 < 1+tiltD (x-1) by
    linarith [tilt_lt p,tilt_rises p])]

end Paths

section Coordinates

def openBox (e x : ℝ) := 0 < e ∧ 1 < e+root x^2
def loc (m e x : ℝ) := √((e+delta x^2)/m)
def span (m e x : ℝ) := √((e-1+root x^2)/m)
def joinAt (m e x : ℝ) := loc m e x + span m e x
def row (m e x : ℝ) :=
  2*m*(loc m e x-1)-2*delta x+
    (2*m*(span m e x+1)+2*delta x-target x)*exp (-joinAt m e x)
def pre (m e x : ℝ) :=
  exp (loc m e x-delta x)*(1-loc m e x)-exp (-span m e x-delta x)*(1+span m e x)

theorem loc_pos (hm : 0 < m) (h : openBox e x) : 0 < loc m e x :=
  sqrt_pos.mpr (div_pos (add_pos_of_pos_of_nonneg h.1 (sq_nonneg _)) hm)
theorem span_pos (hm : 0 < m) (h : openBox e x) : 0 < span m e x :=
  sqrt_pos.mpr (div_pos (by linarith [h.2]) hm)
theorem join_pos (hm : 0 < m) (h : openBox e x) : 0 < joinAt m e x :=
  add_pos (loc_pos hm h) (span_pos hm h)
theorem loc_sq (hm : 0 < m) (h : openBox e x) :
    m*loc m e x^2=e+delta x^2 := by
  unfold loc
  rw [sq_sqrt (div_pos (add_pos_of_pos_of_nonneg h.1 (sq_nonneg _)) hm).le]
  field_simp
theorem span_sq (hm : 0 < m) (h : openBox e x) :
    m*span m e x^2=e-1+root x^2 := by
  unfold span
  rw [sq_sqrt (div_pos (by linarith [h.2]) hm).le]
  field_simp

theorem join_hit (hm : 0 < m) (h : openBox e x) :
    m*joinAt m e x*(2*loc m e x-joinAt m e x)=target x := by
  unfold joinAt target
  linarith [loc_sq hm h,span_sq hm h]

theorem row_id (hm : 0 < m) (h : openBox e x) :
    row m e x=2*m*massL (joinAt m e x) *
      (loc m e x-center m (delta x) (joinAt m e x)) := by
  have l := join_pos hm h
  have c : target x = m*joinAt m e x*(2*loc m e x-joinAt m e x) := (join_hit hm h).symm
  have q := gap_pos l
  have r := exp_pos (joinAt m e x)
  unfold row
  rw [c, expansion hm l,massL_id,exp_neg]
  field_simp
  unfold gap
  simp only [joinAt]
  ring

theorem row_zero (hm : 0 < m) (h : openBox e x) :
    row m e x = 0 ↔ loc m e x=center m (delta x) (joinAt m e x) := by
  rw [row_id hm h,mul_eq_zero, or_iff_right
    (mul_pos (mul_pos (by norm_num) hm) (massL_pos (join_pos hm h))).ne',sub_eq_zero]

theorem loc_cts (m e : ℝ) : Continuous (loc m e) :=
  ((continuous_const.add (delta_cts.pow 2)).div_const m).sqrt
theorem span_cts (m e : ℝ) : Continuous (span m e) :=
  ((continuous_const.add (root_cts.pow 2)).div_const m).sqrt
theorem join_cts (m e : ℝ) : Continuous (joinAt m e) :=
  (loc_cts m e).add (span_cts m e)
theorem row_cts (m e : ℝ) : Continuous (row m e) := by
  have la := loc_cts m e
  have sp := span_cts m e
  have d := delta_cts
  have t := target_cts
  have j := join_cts m e
  unfold row
  fun_prop
theorem pre_cts (m e : ℝ) : Continuous (pre m e) := by
  have la := loc_cts m e
  have sp := span_cts m e
  have d := delta_cts
  unfold pre
  fun_prop

theorem row_lift {a : ℝ} (x₀ : 0 < x) (hm : 0 < m) (hp : 0 < a) (ha : a < L)
    (he : m*L*(2*a-L)=target x) (hc : a=center m (delta x) L) :
    ∃ e, openBox e x ∧ row m e x=0 ∧ loc m e x=a ∧ joinAt m e x=L := by
  let e := m*a^2-delta x^2
  have ev : e-1+root x^2=m*(L-a)^2 := by
    unfold target at he
    unfold e
    linarith
  have hv : 0 < e-1+root x^2 := ev.symm ▸ mul_pos hm (sq_pos_of_pos (sub_pos.mpr ha))
  have b : openBox e x := by
    refine ⟨?_,by linarith⟩
    linarith [sq_lt_sq' (by linarith [root_nn x] : -(1:ℝ) < root x) (root_lt x₀)]
  have ad : loc m e x = a := by
    unfold loc e
    rw [show (m*a^2-delta x^2+delta x^2)/m=a^2 by field_simp; ring, sqrt_sq hp.le]
  have al : joinAt m e x=L := by
    unfold joinAt span
    rw [ad,ev,mul_div_cancel_left₀ _ hm.ne',sqrt_sq (sub_pos.mpr ha).le]
    ring
  refine ⟨e,b,(row_zero hm b).mpr ?_,ad,al⟩
  rw [ad,al]
  exact hc

theorem one_row (hm : 0 < m) (hu : m ≤ 1) (hx : 0 < x) :
    ∃ e, openBox e x ∧ row m e x=0 := by
  have s : ∃ L, 0 < L ∧ center m (delta x) L < L ∧
      m*L*(2*center m (delta x) L-L)=target x := by
    rcases le_or_gt x 1 with h|h
    · rw [delta_flat h,target_flat h]
      obtain ⟨L,hl,c⟩ := (flat_unique hm hx).exists
      refine ⟨L,hl,?_,c⟩
      rw [flat_center hm hl ((flat_eq hm hl).mp c)]
      linarith [u_lt_L hl]
    exact (jump_unique hm hu (delta_high h.le) (target_ge x) (target_le x)).exists
  obtain ⟨L,hl,hc,he⟩ := s
  have a := (div_pos (delta_pos hx) hm).trans (center_gt hm (delta_pos hx) hl)
  obtain ⟨e,b,r,_⟩ := row_lift hx hm a hc he rfl
  exact ⟨e,b,r⟩

end Coordinates

section Rows

variable {d g ap vp : ℝ}

theorem tau_mass (h : 0 < L) : (1-exp (-L))*tau L=massL L := by
  rw [massL_id,tau,exp_neg]
  have t := exp_pos L
  have p := sub_pos.mpr (one_lt_exp_iff.mpr h)
  field_simp

theorem charge_exp (D k : ℝ) (h : 0 < L) :
    (1-exp (-L)) * (2*charge D k L)=(k-2*D)*exp (-L) := by
  rw [charge,exp_neg]
  have t := exp_pos L
  have p := sub_pos.mpr (one_lt_exp_iff.mpr h)
  field_simp

theorem pos_mass (h : 0 < L) : 0 < 1-exp (-L) :=
  sub_pos.mpr (exp_lt_one_iff.mpr (neg_lt_zero.mpr h))

def changeP (m a v D k ap vp d : ℝ) :=
  (1-exp (-(a+v)))*2*(m*tau (a+v)*ap-d+charge D k (a+v)*(ap+vp))

theorem raw_slope {A V D K : ℝ → ℝ} {t : ℝ}
    (a : HasDerivAt A ap t) (v : HasDerivAt V vp t)
    (b : HasDerivAt D d t) (k : HasDerivAt K (2*m*(A t*ap-V t*vp)) t)
    (l : 0 < A t+V t) :
    HasDerivAt (fun y => 2*m*(A y-1)-2*D y+
      (2*m*(V y+1)+2*D y-K y)*exp (-(A y+V y)))
      (changeP m (A t) (V t) (D t) (K t) ap vp d) t := by
  have z := (((a.sub_const 1).const_mul (2*m)).sub (b.const_mul 2)).add
    (((((v.add_const 1).const_mul (2*m)).add (b.const_mul 2)).sub k).mul (a.add v).neg.exp)
  convert z using 1
  simp only [Pi.neg_apply,Pi.add_apply,Pi.sub_apply]
  have c := charge_exp (D t) (K t) l
  have f := tau_mass l
  unfold massL at f
  unfold changeP
  linear_combination 2*m*ap*f + (ap+vp)*c

theorem up_deriv (hm : 0 < m) (h : openBox e x) :
    HasDerivAt (fun z => row m z x)
      (changeP m (loc m e x) (span m e x) (delta x) (target x)
        (1/(2*m*loc m e x)) (1/(2*m*span m e x)) 0) e := by
  have a := loc_pos hm h
  have v := span_pos hm h
  have ha : HasDerivAt (fun z => loc m z x) (1/(2*m*loc m e x)) e := by
    have b : 0 < (e + delta x^2)/m := div_pos (add_pos_of_pos_of_nonneg h.1
      (sq_nonneg _)) hm
    convert ((((hasDerivAt_id' e).add_const (delta x^2)).div_const m).sqrt b.ne') using 1
    · rfl
    unfold loc
    ring
  have hv : HasDerivAt (fun z => span m z x) (1/(2*m*span m e x)) e := by
    have b : 0 < (e-1 + root x^2)/m := div_pos (by linarith [h.2]) hm
    convert (((((hasDerivAt_id' e).sub_const 1).add_const (root x^2)).div_const m).sqrt b.ne') using 1
    · rfl
    unfold span
    ring
  have hk := hasDerivAt_const e (target x)
  have ht : 2*m*(loc m e x*(1/(2*m*loc m e x))-span m e x*(1/(2*m*span m e x)))=0 := by
    field_simp
    ring
  apply raw_slope ha hv (hasDerivAt_const _ (delta x)) _ (join_pos hm h)
  simpa only [ht] using hk

theorem along_deriv (hm : 0 < m) (h : openBox e x) (mo : Motion x d g) :
    HasDerivAt (row m e)
      (changeP m (loc m e x) (span m e x) (delta x) (target x)
        (delta x*d/(m*loc m e x)) (root x*g/(m*span m e x)) d) x := by
  have a := loc_pos hm h
  have v := span_pos hm h
  have ha : HasDerivAt (loc m e) (delta x*d/(m*loc m e x)) x := by
    have b : 0 < (e + delta x^2)/m := div_pos (add_pos_of_pos_of_nonneg h.1 (sq_nonneg _)) hm
    convert ((((mo.deltaDer.pow 2).const_add e).div_const m).sqrt b.ne') using 1
    · rfl
    simp only [Pi.pow_apply]
    unfold loc
    ring
  have hv : HasDerivAt (span m e) (root x*g/(m*span m e x)) x := by
    have b : 0 < (e-1 + root x^2)/m := div_pos (by linarith [h.2]) hm
    convert ((((mo.rootDer.pow 2).const_add (e-1)).div_const m).sqrt b.ne') using 1
    · rfl
    simp only [Pi.pow_apply]
    unfold span
    ring
  apply raw_slope ha hv mo.deltaDer _ (join_pos hm h)
  have kt := ((mo.deltaDer.pow 2).add_const 1).sub (mo.rootDer.pow 2)
  change HasDerivAt target _ _ at kt
  convert kt using 1
  field_simp
  ring

theorem charge_nn (x : ℝ) (h : 0 < L) :
    0 ≤ charge (delta x) (target x) L :=
  div_nonneg (costs x).1 (mul_pos (by norm_num)
    (sub_pos.mpr (one_lt_exp_iff.mpr h))).le

theorem open_above (h : openBox e x) (u : e ≤ f) : openBox f x := by
  exact ⟨h.1.trans_le u,by linarith [h.2]⟩

theorem row_lt (hm : 0 < m) (h : openBox e x) (u : e < f) :
    row m e x < row m f x := by
  have r : StrictMonoOn (fun z => row m z x) (Ici e) := by
    apply strictMonoOn_of_deriv_pos (convex_Ici _)
      (fun _ p => (up_deriv hm (open_above h p)).continuousAt.continuousWithinAt)
    intro z hz
    have c := open_above h (interior_subset hz)
    rw [(up_deriv hm c).deriv]
    unfold changeP
    have l := join_pos hm c
    have al := loc_pos hm c
    have av := span_pos hm c
    apply mul_pos (mul_pos (pos_mass l) (by norm_num))
    apply add_pos_of_pos_of_nonneg
    · rw [sub_zero]
      exact mul_pos (mul_pos hm (tau_pos l)) (by positivity)
    exact mul_nonneg (charge_nn x l) (by positivity)
  exact r (mem_Ici.mpr le_rfl) (mem_Ici.mpr u.le) u

theorem row_le (hm : 0 < m) (h : openBox e x) (u : e ≤ f) :
    row m e x ≤ row m f x := by
  rcases u.eq_or_lt with a|a
  · rw [a]
  exact (row_lt hm h a).le

end Rows

section Ordering

structure Trace (m x e : ℝ) : Prop where
  pos : 0 < x
  valid : openBox e x
  zero : row m e x = 0

theorem trace_exists (hm : 0 < m) (hu : m ≤ 1) (hx : 0 < x) :
    ∃ e, Trace m x e := by
  obtain ⟨e,b,h⟩ := one_row hm hu hx
  exact ⟨e,hx,b,h⟩

theorem trace_unique (hm : 0 < m) (a : Trace m x e) (b : Trace m x f) : e=f := by
  rcases lt_trichotomy e f with l|r|l
  · linarith [row_lt hm a.valid l,a.zero,b.zero]
  · exact r
  linarith [row_lt hm b.valid l,a.zero,b.zero]

theorem trace_center (hm : 0 < m) (a : Trace m x e) :
    loc m e x=center m (delta x) (joinAt m e x) :=
  (row_zero hm a.valid).mp a.zero

theorem trace_high (hm : 0 < m) (hu : m ≤ 1) (b : Trace m y f) (hy : 1 ≤ y) :
    85/36 < f ∧ delta y/m+5/6 < loc m f y := by
  have h := join_pos hm b.valid
  have d := delta_high hy
  have r := high_ell hm hu d h
  have c := center_large hm hu d h
  rw [← trace_center hm b] at r c
  exact ⟨by linarith [loc_sq hm b.valid],c⟩

theorem loc_delta (hm : 0 < m) (hu : m ≤ 1) (h : openBox e x) :
    delta x < loc m e x := by
  have v := mul_le_mul_of_nonneg_right hu (sq_nonneg (loc m e x))
  nlinarith [loc_sq hm h,h.1,loc_pos hm h]

theorem allow (h : x ≤ y) (hy : y ≤ 1) (b : openBox e y) : openBox e x := by
  have c : root y ≤ root x := by
    rw [root_flat hy,root_flat (h.trans hy)]
    linarith
  exact ⟨b.1, by linarith [b.2,pow_le_pow_left₀ (root_nn y) c 2]⟩

theorem high_valid (h : 85/36 < e) (x : ℝ) : openBox e x :=
  ⟨by linarith,by linarith [sq_nonneg (root x)]⟩

theorem full_height (hm : 0 < m) (hu : m ≤ 1)
    (b : Trace m y f) (hy : 1 ≤ y) (u : f ≤ e) (l : 1 ≤ x) (r : x ≤ y) :
    delta x/m+5/6 < loc m e x := by
  have h := (trace_high hm hu b hy)
  have t := delta_mono.monotone r
  have s := delta_high l
  have q := high_valid (h.1.trans_le u) x
  have a : 0 < delta y/m := div_pos (delta_pos b.pos) hm
  have w := h.2
  have z := mul_lt_mul_of_pos_left
    (pow_lt_pow_left₀ w (by linarith : 0 ≤ delta y/m+5/6) (by decide : 2 ≠ 0)) hm
  have k : m*(delta x/m+5/6)^2 - delta x^2 ≤ m*(delta y/m+5/6)^2 - delta y^2 := by
    have p := mul_nonneg (sub_nonneg.mpr hu)
      (sub_nonneg.mpr (pow_le_pow_left₀ (by linarith : 0 ≤ delta x) t 2))
    have c := mul_le_mul_of_nonneg_left t hm.le
    field_simp
    linarith
  by_contra! n
  have d := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (loc_pos hm q).le n 2) hm.le
  linarith [loc_sq hm b.valid,loc_sq hm q]

theorem high_margin (hm : 0 < m) (hu : m ≤ 1) (h : 85/36 < e)
    (u : 1 ≤ x) (s : delta x/m+5/6 < loc m e x) :
    charge (delta x) (target x) (joinAt m e x)*joinAt m e x*delta x <
      m*span m e x*(loc m e x-delta x*tau (joinAt m e x)) := by
  have j := high_valid h x
  have v : 7/6 < span m e x := by
    have b := mul_le_mul_of_nonneg_right hu (sq_nonneg (span m e x))
    nlinarith [span_sq hm j,span_pos hm j,sq_nonneg (root x)]
  have d := delta_high u
  have l : delta x+2 < joinAt m e x := by
    have b : delta x ≤ delta x/m :=
      (le_div_iff₀ hm).mpr (mul_le_of_le_one_right (by linarith) hu)
    unfold joinAt
    linarith
  have z := tau_lt_one (join_pos hm j)
  have t : 5/6 < m*(loc m e x-delta x*tau (joinAt m e x)) := by
    have p := mul_lt_mul_of_pos_left s hm
    have a : m*(delta x/m+5/6) = delta x+5*m/6 := by field_simp
    have c := mul_nonneg (sub_nonneg.mpr d) (sub_nonneg.mpr hu)
    have r := mul_lt_mul_of_pos_left z (mul_pos hm (by linarith : 0 < delta x))
    linarith
  linarith [charge_bound d (target_le x) l,
    mul_lt_mul_of_pos_left t (span_pos hm j)]

theorem low_margin (hm : 0 < m) (hu : m ≤ 1) (b : openBox e x)
    (hx : 0 < x) (h : x ≤ 1) :
    charge (delta x) (target x) (joinAt m e x)*joinAt m e x*delta x <
      m*span m e x*(loc m e x-delta x*tau (joinAt m e x)) := by
  have t : delta x*tau (joinAt m e x) < loc m e x :=
    (mul_lt_of_lt_one_right (delta_pos hx) (tau_lt_one (join_pos hm b))).trans
      (loc_delta hm hu b)
  have z : charge (delta x) (target x) (joinAt m e x) = 0 := by
    simp [charge,delta_flat h,target_flat h]
  rw [z,zero_mul,zero_mul]
  exact mul_pos (mul_pos hm (span_pos hm b)) (sub_pos.mpr t)

theorem sign_change {a v D k d y : ℝ} (hm : 0 < m) (ha : 0 < a) (hv : 0 < v)
    (hd : 0 < d) (hc : 0 ≤ charge D k (a+v)) (hy : y ≤ D*d)
    (he : charge D k (a+v)*(a+v)*D < m*v*(a-D*tau (a+v))) :
    changeP m a v D k (D*d/(m*a)) (y/(m*v)) d < 0 := by
  apply mul_neg_of_pos_of_neg (mul_pos (pos_mass (add_pos ha hv)) (by norm_num))
  have p := mul_lt_mul_of_pos_left he hd
  have q := mul_le_mul_of_nonneg_left hy (mul_nonneg hc ha.le)
  field_simp
  linarith

theorem row_falls (hm : 0 < m) (hu : m ≤ 1) (hx : 0 < x)
    (b : Trace m y f) (u : f ≤ e) (r : x < y) (s : y ≤ 1 ∨ 1 ≤ x) :
    row m e y < row m e x := by
  have a : StrictAntiOn (row m e) (Icc x y) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc _ _) (row_cts m e).continuousOn
    rw [interior_Icc]
    intro z hz
    have nz : z ≠ 1 := by
      rcases s with t|t
      · exact (hz.2.trans_le t).ne
      exact (t.trans_lt hz.1).ne'
    obtain ⟨d,g,mo⟩ := motion nz
    have h : openBox e z := by
      rcases s with t|t
      · exact allow hz.2.le t (open_above b.valid u)
      exact high_valid ((trace_high hm hu b
        (t.trans r.le)).1.trans_le u) z
    rw [(along_deriv hm h mo).deriv]
    apply sign_change hm (loc_pos hm h) (span_pos hm h) mo.pos
      (charge_nn z (join_pos hm h)) mo.gain
    rcases s with t|t
    · exact low_margin hm hu h (hx.trans hz.1) (hz.2.le.trans t)
    have q := t.trans r.le
    exact high_margin hm hu ((trace_high hm hu b q).1.trans_le u) (t.trans hz.1.le)
      (full_height hm hu b q u (t.trans hz.1.le) hz.2.le)
  exact a (left_mem_Icc.mpr r.le) (right_mem_Icc.mpr r.le) r

theorem trace_rises_one (hm : 0 < m) (hu : m ≤ 1) (a : Trace m x e)
    (b : Trace m y f) (r : x < y) (s : y ≤ 1 ∨ 1 ≤ x) : e < f := by
  by_contra! p
  have k := row_falls hm hu a.pos b p r s
  linarith [a.zero,b.zero,row_le hm b.valid p]

theorem trace_rises (hm : 0 < m) (hu : m ≤ 1) (a : Trace m x e)
    (b : Trace m y f) (r : x < y) : e < f := by
  by_cases w : y ≤ 1 ∨ 1 ≤ x
  · exact trace_rises_one hm hu a b r w
  push Not at w
  obtain ⟨_,z⟩ := trace_exists hm hu (by norm_num : (0:ℝ)<1)
  exact (trace_rises_one hm hu a z w.2 (Or.inl le_rfl)).trans
    (trace_rises_one hm hu z b w.1 (Or.inr le_rfl))

end Ordering

section Clearance

theorem flat_match (hm : 0 < m) (a : Trace m x e) (h : x ≤ 1) :
    m*joinAt m e x*u (joinAt m e x)=2*x ∧
    2*span m e x=joinAt m e x-u (joinAt m e x) := by
  have j := join_hit hm a.valid
  have c := trace_center hm a
  have l := join_pos hm a.valid
  rw [c,target_flat h,delta_flat h] at j
  have t := (flat_eq hm l).mp j
  rw [delta_flat h,flat_center hm l t] at c
  exact ⟨t,by unfold joinAt at *; linarith⟩

theorem flat_clearance (hm : 0 < m) (a : Trace m x e) (b : Trace m y f)
    (l : x ≤ y) (r : y ≤ 1) : e+root x^2 ≤ f+root y^2 := by
  have u₁ := flat_match hm a (l.trans r)
  have u₂ := flat_match hm b r
  have j := join_pos hm a.valid
  have k := join_pos hm b.valid
  have z : joinAt m e x ≤ joinAt m f y := by
    by_contra! t
    have p := mul_lt_mul_of_pos_left (u_strict k j t) (mul_pos hm k)
    have q := mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_left t hm) (u_pos j)
    have g : m*joinAt m f y*u (joinAt m f y) < m*joinAt m e x*u (joinAt m e x) := p.trans q
    linarith only [g,u₁.1,u₂.1,l]
  have d := shift_strict.monotoneOn j k z
  change joinAt m e x-u (joinAt m e x) ≤ joinAt m f y-u (joinAt m f y) at d
  have v : span m e x ≤ span m f y := by linarith [u₁.2,u₂.2]
  have p := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (span_pos hm a.valid).le v 2) hm.le
  linarith [span_sq hm a.valid,span_sq hm b.valid]

theorem flat_rectangle (hm : 0 < m) (a : Trace m x e) (b : Trace m y f)
    (l : x ≤ y) (r : y ≤ z) (w : z ≤ 1)
    (d : 2*(z-y)<e-1+root x^2) : openBox f z := by
  have q := flat_clearance hm a b l (r.trans w)
  refine ⟨b.valid.1,?_⟩
  rw [root_flat (r.trans w)] at q
  rw [root_flat w]
  linarith [mul_nonneg (sub_nonneg.mpr r) (by linarith [b.pos] : 0 ≤ z+y)]

theorem jump_rectangle (hm : 0 < m) (hu : m ≤ 1) (a : Trace m x e)
    (h : 1 ≤ x) (z : ℝ) : openBox e z :=
  high_valid (trace_high hm hu a h).1 z

end Clearance

end FreeContact
end

#print axioms FreeContact.delta_flat
#print axioms FreeContact.root_flat
#print axioms FreeContact.target_flat
#print axioms FreeContact.delta_jump
#print axioms FreeContact.root_jump
#print axioms FreeContact.target_jump
#print axioms FreeContact.delta_pos
#print axioms FreeContact.delta_high
#print axioms FreeContact.delta_mono
#print axioms FreeContact.delta_le
#print axioms FreeContact.root_nn
#print axioms FreeContact.root_lt
#print axioms FreeContact.jump_cts
#print axioms FreeContact.delta_cts
#print axioms FreeContact.root_cts
#print axioms FreeContact.target_cts
#print axioms FreeContact.target_ge
#print axioms FreeContact.target_le
#print axioms FreeContact.target_pos
#print axioms FreeContact.matching
#print axioms FreeContact.costs
#print axioms FreeContact.motion_eq
#print axioms FreeContact.motion
#print axioms FreeContact.loc_pos
#print axioms FreeContact.span_pos
#print axioms FreeContact.join_pos
#print axioms FreeContact.loc_sq
#print axioms FreeContact.span_sq
#print axioms FreeContact.join_hit
#print axioms FreeContact.row_id
#print axioms FreeContact.row_zero
#print axioms FreeContact.loc_cts
#print axioms FreeContact.span_cts
#print axioms FreeContact.join_cts
#print axioms FreeContact.row_cts
#print axioms FreeContact.pre_cts
#print axioms FreeContact.row_lift
#print axioms FreeContact.one_row
#print axioms FreeContact.tau_mass
#print axioms FreeContact.charge_exp
#print axioms FreeContact.pos_mass
#print axioms FreeContact.raw_slope
#print axioms FreeContact.up_deriv
#print axioms FreeContact.along_deriv
#print axioms FreeContact.charge_nn
#print axioms FreeContact.open_above
#print axioms FreeContact.row_lt
#print axioms FreeContact.row_le
#print axioms FreeContact.trace_exists
#print axioms FreeContact.trace_unique
#print axioms FreeContact.trace_center
#print axioms FreeContact.trace_high
#print axioms FreeContact.loc_delta
#print axioms FreeContact.allow
#print axioms FreeContact.high_valid
#print axioms FreeContact.full_height
#print axioms FreeContact.high_margin
#print axioms FreeContact.low_margin
#print axioms FreeContact.sign_change
#print axioms FreeContact.row_falls
#print axioms FreeContact.trace_rises_one
#print axioms FreeContact.trace_rises
#print axioms FreeContact.flat_match
#print axioms FreeContact.flat_clearance
#print axioms FreeContact.flat_rectangle
#print axioms FreeContact.jump_rectangle
