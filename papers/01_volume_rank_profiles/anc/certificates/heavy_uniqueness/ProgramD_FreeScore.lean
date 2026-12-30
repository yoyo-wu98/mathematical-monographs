import ProgramD_Frozen

/-!
Explicit shifted mean integral, its comparison along fixed intercepts,
and strict ordering along the first three rows. No derivative interchange
with the unbounded tail or implicit-function assumption is used.
-/

noncomputable section
open Real Set Filter MeasureTheory
open scoped Topology
namespace FreeContact

variable {m x y z e E₁ E₂ L f : ℝ}

section Integrals

def integrand (m e t : ℝ) := t/m*exp (t-1-√((e-1+t^2)/m))
def tail (m e y : ℝ) := ∫ s in Ioi y, integrand m e s

theorem integrand_cts (m e : ℝ) : Continuous (integrand m e) := by
  unfold integrand
  fun_prop

theorem integrand_pos (hm : 0 < m) (ht : 0 < x) (e : ℝ) :
    0 < integrand m e x := mul_pos (div_pos ht hm) (exp_pos _)

theorem integrand_mono (hm : 0 < m) (ht : 0 ≤ x) (he : e ≤ f) :
    integrand m f x ≤ integrand m e x := by
  apply mul_le_mul_of_nonneg_left _ (div_nonneg ht hm.le)
  apply exp_le_exp.mpr
  apply sub_le_sub_left
  exact sqrt_le_sqrt (div_le_div_of_nonneg_right (by linarith) hm.le)

theorem exp_int {b : ℝ} (hb : 0 < b) :
    IntegrableOn (fun x => exp (-(b*x))) (Ioi 0) := by
  let A := fun x => exp (-(b*x))/b
  have hd (x : ℝ) : HasDerivAt A (-exp (-(b*x))) x := by
    convert (((hasDerivAt_id' x).const_mul b).neg.exp.div_const b) using 1
    simp only [Pi.neg_apply]
    field_simp
  have ht : Tendsto A atTop (𝓝 0) := by
    have h₁ : Tendsto (fun x : ℝ => exp (-(b*x))) atTop (𝓝 0) :=
      tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop hb))
    simpa [A] using h₁.div_const b
  have hn : ∀ x ∈ Ioi (0:ℝ), -exp (-(b*x)) ≤ 0 := fun _ _ => neg_nonpos.mpr (exp_pos _).le
  have hi := integrableOn_Ioi_deriv_of_nonpos' (fun x _ => hd x) hn ht
  simpa using hi.neg

theorem integrable_zero (hm : 0 < m) (hu : m < 1) :
    IntegrableOn (integrand m 0) (Ioi 0) := by
  let b := (1/√m-1)/2
  have s := sqrt_pos.mpr hm
  have t : √m < 1 := by simpa using (Real.sqrt_lt' (one_pos : (0:ℝ) < 1)).mpr (by simpa)
  have p : 0 < b := div_pos (sub_pos.mpr ((one_lt_div s).mpr t)) (by norm_num)
  refine ((exp_int p).const_mul (exp (2*b)/(m*b))).mono'
    ((integrand_cts m 0).aestronglyMeasurable) ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
  have q : 0 < x := hx
  have v : (x-1)/√m ≤ √(((0:ℝ)-1+x^2)/m) := by
    rcases le_or_gt x 1 with h|h
    · exact (div_nonpos_of_nonpos_of_nonneg (by linarith) s.le).trans (sqrt_nonneg _)
    rw [Real.sqrt_div (by nlinarith : 0 ≤ (0:ℝ)-1+x^2) m]
    exact div_le_div_of_nonneg_right (by
      rw [← sqrt_sq (sub_nonneg.mpr h.le)]
      exact sqrt_le_sqrt (by linarith)) s.le
  have z : x-1-√(((0:ℝ)-1+x^2)/m) ≤ 2*b-2*b*x := by
    unfold b
    rw [div_eq_mul_inv] at v
    simp only [div_eq_mul_inv] at v ⊢
    linarith
  have a : x*b ≤ exp (b*x) := by linarith [add_one_le_exp (b*x)]
  change ‖integrand m 0 x‖ ≤ exp (2*b)/(m*b)*exp (-(b*x))
  rw [Real.norm_eq_abs,abs_of_pos (integrand_pos hm q _),integrand]
  apply (mul_le_mul_of_nonneg_left (exp_le_exp.mpr z) (div_pos q hm).le).trans
  have p1 := mul_le_mul_of_nonneg_right a (exp_pos (2*b-2*b*x)).le
  rw [←exp_add,show b*x+(2*b-2*b*x)=2*b+ -(b*x) by ring,exp_add] at p1
  field_simp
  simpa only [mul_sub,mul_one,mul_comm x b] using p1

theorem integrable (hm : 0 < m) (hu : m < 1) (he : 0 ≤ e) :
    IntegrableOn (integrand m e) (Ioi 0) := by
  refine (integrable_zero hm hu).mono' (integrand_cts m e).aestronglyMeasurable ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
  rw [Real.norm_eq_abs,abs_of_pos (integrand_pos hm (mem_Ioi.mp hx) _)]
  exact integrand_mono hm (mem_Ioi.mp hx).le he

theorem tail_mono (hm : 0 < m) (hu : m < 1) (he : 0 ≤ e) (hf : e ≤ f) (hy : 0 ≤ y) :
    tail m f y ≤ tail m e y := by
  refine setIntegral_mono_on
    ((integrable hm hu (he.trans hf)).mono_set (Ioi_subset_Ioi hy))
    ((integrable hm hu he).mono_set (Ioi_subset_Ioi hy)) measurableSet_Ioi ?_
  intro s hs
  exact integrand_mono hm (hy.trans (mem_Ioi.mp hs).le) hf

theorem tail_formula (hm : 0 < m) (hu : m < 1) (he : 0 ≤ e) (hy : 0 ≤ y) :
    tail m e y=tail m e 0 - ∫ t in (0:ℝ)..y, integrand m e t := by
  have hf := integrable hm hu he
  have hd : Disjoint (Ioc 0 y) (Ioi y) :=
    Set.disjoint_left.mpr fun _ ha hb => (not_lt_of_ge ha.2) hb
  have h := setIntegral_union hd measurableSet_Ioi
    (hf.mono_set (show Ioc 0 y ⊆ Ioi 0 from fun _ h => h.1))
    (hf.mono_set (Ioi_subset_Ioi hy))
  rw [Ioc_union_Ioi_eq_Ioi hy] at h
  unfold tail
  rw [intervalIntegral.integral_of_le hy,h]
  ring

theorem prim_der (m e x : ℝ) :
    HasDerivAt (fun y => ∫ t in (0:ℝ)..y, integrand m e t) (integrand m e x) x :=
  intervalIntegral.integral_hasDerivAt_right
    ((integrand_cts m e).intervalIntegrable _ _) (by
      exact (integrand_cts m e).continuousOn.stronglyMeasurableAtFilter isOpen_univ x (mem_univ _)) (integrand_cts m e).continuousAt

end Integrals

section LastRow

variable {d g ap vp : ℝ}

def score (m e x : ℝ) := pre m e x + tail m e (root x)

theorem pre_slope {A V D : ℝ → ℝ} {t : ℝ}
    (a : HasDerivAt A ap t) (v : HasDerivAt V vp t)
    (b : HasDerivAt D d t) :
    HasDerivAt (fun z => exp (A z-D z)*(1-A z)-exp (-V z-D z)*(1+V z))
      (exp (A t-D t)*((A t-1)*d-A t*ap) + exp (-V t-D t)*((V t+1)*d+V t*vp)) t := by
  convert (((a.sub b).exp.mul (a.const_sub 1)).sub
    ((v.neg.sub b).exp.mul (v.const_add 1))) using 1
  simp only [Pi.sub_apply,Pi.neg_apply]
  ring

theorem pre_descends (hm : 0 < m) (b : openBox e x) :
    deriv (fun z => pre m z x) e < 0 := by
  have a := loc_pos hm b
  have v := span_pos hm b
  have ha : HasDerivAt (fun z => loc m z x) (1/(2*m*loc m e x)) e := by
    have hb : 0 < (e + delta x^2)/m :=
      div_pos (add_pos_of_pos_of_nonneg b.1 (sq_nonneg _)) hm
    convert ((((hasDerivAt_id' e).add_const (delta x^2)).div_const m).sqrt hb.ne') using 1
    · rfl
    unfold loc
    ring
  have hv : HasDerivAt (fun z => span m z x) (1/(2*m*span m e x)) e := by
    have hb : 0 < (e-1 + root x^2)/m := div_pos (by linarith [b.2]) hm
    convert (((((hasDerivAt_id' e).sub_const 1).add_const (root x^2)).div_const m).sqrt hb.ne') using 1
    · rfl
    unfold span
    ring
  have p := pre_slope ha hv (hasDerivAt_const e (delta x))
  change HasDerivAt (fun z => pre m z x) _ e at p
  rw [p.deriv]
  have z : exp (-span m e x-delta x) < exp (loc m e x-delta x) :=
    exp_lt_exp.mpr (by linarith)
  field_simp
  linarith

theorem score_lower (hm : 0 < m) (hu : m < 1) (b : openBox e x) (h : e < f) :
    score m f x < score m e x := by
  have r : StrictAntiOn (fun z => pre m z x) (Ici e) := by
    apply strictAntiOn_of_deriv_neg (convex_Ici _)
    · exact (by unfold pre loc span; fun_prop : Continuous (fun z => pre m z x)).continuousOn
    exact fun _ t => pre_descends hm (open_above b (interior_subset t))
  exact add_lt_add_of_lt_of_le (r (mem_Ici.mpr le_rfl) (mem_Ici.mpr h.le) h)
    (tail_mono hm hu b.1.le h.le (root_nn x))

theorem tail_prim (hm : 0 < m) (hu : m < 1) (he : 0 ≤ e) :
    (fun x => tail m e (root x)) =
      fun x => tail m e 0 - ∫ t in (0:ℝ)..root x, integrand m e t := by
  ext x
  exact tail_formula hm hu he (root_nn x)

theorem score_cts (hm : 0 < m) (hu : m < 1) (he : 0 ≤ e) :
    Continuous (score m e) := by
  have c : Continuous (fun y => ∫ t in (0:ℝ)..y, integrand m e t) :=
    continuous_iff_continuousAt.mpr fun _ => (prim_der _ _ _).continuousAt
  have t : Continuous (fun x => tail m e (root x)) := by
    rw [tail_prim hm hu he]
    exact continuous_const.sub (c.comp root_cts)
  exact (pre_cts m e).add t

theorem score_along (hm : 0 < m) (hu : m < 1) (h : openBox e x) (mo : Motion x d g) :
    HasDerivAt (score m e) (exp (loc m e x-delta x)*row m e x*d/(2*m)) x := by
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
  have pt := pre_slope ha hv mo.deltaDer
  have t := ((prim_der m e (root x)).comp x mo.rootDer).const_sub (tail m e 0)
  have ti : HasDerivAt (fun y => tail m e (root y)) (-(integrand m e (root x)*g)) x := by
    rw [tail_prim hm hu h.1.le]
    exact t
  have z := pt.add ti
  change HasDerivAt (score m e) _ _ at z
  convert z using 1
  have b : integrand m e (root x) = root x/m*exp (-span m e x-delta x)*exp (jump x) := by
    rw [integrand,mul_assoc,← exp_add]
    change root x/m*exp (root x-1-span m e x) = _
    rw [show root x - 1 - span m e x = -span m e x-delta x+jump x by
      unfold root; ring]
  have c : exp (-span m e x-delta x) = exp (loc m e x-delta x)*exp (-joinAt m e x) := by
    rw [← exp_add]
    unfold joinAt
    congr 1
    ring
  rw [b,c]
  unfold row
  field_simp
  linear_combination exp (-joinAt m e x)*mo.balance

end LastRow

section Comparison

theorem rectangle (hm : 0 < m) (hu : m < 1) (a : Trace m x e)
    (b : Trace m y f) (r : x < y) (s : y ≤ 1 ∨ 1 ≤ x) (t : openBox e y) :
    score m f y < score m e x := by
  have q := trace_rises hm hu.le a b r
  apply (score_lower hm hu t q).trans
  have h : StrictAntiOn (score m e) (Icc x y) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc _ _) (score_cts hm hu a.valid.1.le).continuousOn
    rw [interior_Icc]
    intro z hz
    have nz : z ≠ 1 := by
      rcases s with h|h
      · exact (hz.2.trans_le h).ne
      exact (h.trans_lt hz.1).ne'
    obtain ⟨d,g,p⟩ := motion nz
    have k : openBox e z := by
      rcases s with w|w
      · exact allow hz.2.le w t
      exact jump_rectangle hm hu.le a w z
    obtain ⟨j,hj⟩ := trace_exists hm hu.le (a.pos.trans hz.1)
    have v : row m e z < 0 := hj.zero ▸ row_lt hm k (trace_rises hm hu.le a hj hz.1)
    rw [(score_along hm hu k p).deriv]
    exact div_neg_of_neg_of_pos
      (mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (exp_pos _) v) p.pos)
      (mul_pos (by norm_num) hm)
  exact h (left_mem_Icc.mpr r.le) (right_mem_Icc.mpr r.le) r

theorem finite_steps (hm : 0 < m) (hu : m < 1) (a : Trace m x e) :
    ∀ n : ℕ, ∀ {y f : ℝ}, Trace m y f → x < y → y ≤ 1 →
      4*(y-x) ≤ (n:ℝ)*(e-1+root x^2) → score m f y < score m e x := by
  have p : 0 < e-1+root x^2 := by linarith [a.valid.2]
  intro n
  induction n with
  | zero =>
    intro y f b r _ q
    norm_num at q
    linarith
  | succ n ih =>
    intro y f b r h q
    push_cast at q
    by_cases t : 2*(y-x)<e-1+root x^2
    · exact rectangle hm hu a b r (Or.inl h) (flat_rectangle hm a a le_rfl r.le h t)
    let z := y-(e-1+root x^2)/4
    have zy : z < y := by unfold z; linarith
    have xz : x < z := by unfold z; linarith
    have zz : 4*(z-x) ≤ (n:ℝ)*(e-1+root x^2) := by unfold z; linarith
    obtain ⟨j,hj⟩ := trace_exists hm hu.le (a.pos.trans xz)
    have g := flat_rectangle hm a hj xz.le zy.le h
      (by unfold z; linarith : 2*(y-z)<e-1+root x^2)
    exact (rectangle hm hu hj b zy (Or.inl h) g).trans (ih hj xz (zy.le.trans h) zz)

theorem score_one_side (hm : 0 < m) (hu : m < 1)
    (a : Trace m x e) (b : Trace m y f) (r : x < y) (s : y ≤ 1 ∨ 1 ≤ x) :
    score m f y < score m e x := by
  rcases s with h|h
  · have p : 0 < e-1+root x^2 := by linarith [a.valid.2]
    obtain ⟨n,hn⟩ := exists_nat_gt (4*(y-x)/(e-1+root x^2))
    exact finite_steps hm hu a n b r h ((div_lt_iff₀ p).mp hn).le
  exact rectangle hm hu a b r (Or.inr h) (jump_rectangle hm hu.le a h y)

theorem score_strict (hm : 0 < m) (hu : m < 1) (a : Trace m x e) (b : Trace m y f)
    (r : x < y) : score m f y < score m e x := by
  by_cases w : y ≤ 1 ∨ 1 ≤ x
  · exact score_one_side hm hu a b r w
  push Not at w
  obtain ⟨_,z⟩ := trace_exists hm hu.le (by norm_num : (0:ℝ)<1)
  exact (score_one_side hm hu z b w.1 (Or.inr le_rfl)).trans
    (score_one_side hm hu a z w.2 (Or.inl le_rfl))

theorem two_rows_unique (hm : 0 < m) (hu : m < 1)
    (a : Trace m x e) (b : Trace m y f) (q : score m e x = score m f y) :
    x=y ∧ e=f := by
  have d : x=y := by
    rcases lt_trichotomy x y with l|r|l
    · exact ((score_strict hm hu a b l).ne q.symm).elim
    · exact r
    exact ((score_strict hm hu b a l).ne q).elim
  subst y
  exact ⟨rfl,trace_unique hm a b⟩

end Comparison

section Selection
open scoped Classical

def pick (m x : ℝ) := if c : ∃ e, Trace m x e then Classical.choose c else 0

theorem pick_data (hm : 0 < m) (hu : m < 1) (hx : 0 < x) : Trace m x (pick m x) := by
  have b := trace_exists hm hu.le hx
  rw [pick,dite_eq_left b]
  exact Classical.choose_spec b

theorem empty_pick (m : ℝ) (h : x ≤ 0) : pick m x=0 := by
  have v : ¬∃ e, Trace m x e := fun ⟨_,a⟩ => (not_lt.mpr h) a.pos
  rw [pick,dite_eq_right v]

theorem pick_nn (m x : ℝ) : 0 ≤ pick m x := by
  unfold pick
  split_ifs with h
  · exact (Classical.choose_spec h).valid.1.le
  exact le_rfl

theorem zero_row (hm : 0 < m) (he : 0 < e) : 0 < row m e 0 := by
  have z : loc m e 0=√(e/m) := by simp [loc,delta]
  have v : span m e 0=√(e/m) := by simp [span,root,jump,delta]
  have r : 0 < √(e/m) := sqrt_pos.mpr (div_pos he hm)
  have q := topU_pos (show 0<2*√(e/m) by positivity)
  rw [row,joinAt,z,v,delta_flat (by norm_num),target_flat (by norm_num)]
  rw [← two_mul, exp_neg]
  field_simp
  unfold topU at q
  linarith [mul_pos hm q]

theorem row_near (b : openBox e x) : ∀ᶠ y in 𝓝 x, openBox e y := by
  have c : Continuous (fun y => e+root y^2) := continuous_const.add (root_cts.pow 2)
  filter_upwards [c.continuousAt.eventually (lt_mem_nhds b.2)] with t ht
  exact ⟨b.1,ht⟩

theorem pick_right (hm : 0 < m) (hu : m < 1) (hx : 0 ≤ x) (he : pick m x < e) :
    ∀ᶠ y in 𝓝 x, pick m y < e := by
  have p := (pick_nn m x).trans_lt he
  have s : openBox e x ∧ 0 < row m e x := by
    rcases hx.eq_or_lt with z|r
    · subst x
      exact ⟨⟨p,by rw [root_flat (by norm_num : (0:ℝ) ≤ 1)]; linarith⟩,zero_row hm p⟩
    have a := pick_data hm hu r
    exact ⟨open_above a.valid he.le, a.zero ▸ row_lt hm a.valid he⟩
  filter_upwards [row_near s.1,(row_cts m e).continuousAt.eventually (lt_mem_nhds s.2)] with y hy hr
  rcases le_or_gt y 0 with r|r
  · rwa [empty_pick m r]
  have b := pick_data hm hu r
  by_contra! v
  have t : 0 < row m e y := hr
  linarith [row_le hm hy v,b.zero]

theorem pick_left (hm : 0 < m) (hu : m < 1) (hx : 0 ≤ x) (he : e < pick m x) :
    ∀ᶠ y in 𝓝 x, e < pick m y := by
  rcases hx.eq_or_lt with z|r
  · subst x
    rw [empty_pick m le_rfl] at he
    exact Eventually.of_forall (fun _ => he.trans_le (pick_nn _ _))
  have a := pick_data hm hu r
  let k := max e (max 0 (1-root x^2))
  have g : k < pick m x :=
    max_lt he (max_lt a.valid.1 (by linarith [a.valid.2]))
  obtain ⟨v,l,u⟩ := exists_between g
  have b : openBox v x := by
    have t := (le_max_right e (max 0 (1-root x^2))).trans_lt l
    exact ⟨(le_max_left _ _).trans_lt t, by
      linarith [(le_max_right _ _).trans_lt t]⟩
  have s : row m v x<0 := a.zero ▸ row_lt hm b u
  filter_upwards [lt_mem_nhds r,(row_cts m v).continuousAt.eventually (gt_mem_nhds s)] with y hy hr
  have w := pick_data hm hu (mem_Ioi.mp hy)
  have p := (le_max_left e (max 0 (1-root x^2))).trans_lt l
  by_contra! h
  have t : row m v y < 0 := hr
  linarith [row_lt hm w.valid (h.trans_lt p), w.zero]

theorem pick_cts (hm : 0 < m) (hu : m < 1) : Continuous (pick m) := by
  apply continuous_iff_continuousAt.mpr
  intro x
  rcases le_or_gt 0 x with h|h
  · exact tendsto_order.mpr ⟨fun _ w => pick_left hm hu h w,fun _ w => pick_right hm hu h w⟩
  apply (continuousAt_const (y := (0:ℝ))).congr_of_eventuallyEq
  filter_upwards [gt_mem_nhds h] with y hy
  exact empty_pick m (mem_Iio.mp hy).le

end Selection

section Existence

def arc (m x : ℝ) := score m (pick m x) x
def body (m x : ℝ) := (Ioi (root x)).indicator (integrand m (pick m x))

theorem body_cts (hm : 0 < m) (hu : m < 1) (h : y ≠ root x) :
    ContinuousAt (fun z => body m z y) x := by
  have ct : Continuous (fun u => integrand m (pick m u) y) := by
    have t := pick_cts hm hu
    unfold integrand
    fun_prop
  rcases lt_or_gt_of_ne h with l|l
  · apply (continuousAt_const (y := (0:ℝ))).congr_of_eventuallyEq
    filter_upwards [root_cts.continuousAt.eventually (lt_mem_nhds l)] with z hz
    have z0 : y < root z := hz
    exact indicator_of_notMem (show y ∉ Ioi (root z) from not_lt.mpr z0.le) _
  apply ct.continuousAt.congr_of_eventuallyEq
  filter_upwards [root_cts.continuousAt.eventually (gt_mem_nhds l)] with z hz
  exact indicator_of_mem (show y ∈ Ioi (root z) from hz) _

theorem tail_cts (hm : 0 < m) (hu : m < 1) :
    Continuous (fun x => tail m (pick m x) (root x)) := by
  have h : (fun x => tail m (pick m x) (root x)) =
      fun x => ∫ y in Ioi (0:ℝ), body m x y := by
    ext x
    rw [body,setIntegral_indicator measurableSet_Ioi,inter_eq_right.mpr (Ioi_subset_Ioi (root_nn x))]
    rfl
  rw [h,continuous_iff_continuousAt]
  intro x
  refine continuousAt_of_dominated (F := body m) ?_ ?_ (integrable_zero hm hu) ?_
  · exact Eventually.of_forall fun z => (integrand_cts m (pick m z)).aestronglyMeasurable.indicator
      measurableSet_Ioi
  · apply Eventually.of_forall
    intro z
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with s hs
    have q := mem_Ioi.mp hs
    by_cases hz : s ∈ Ioi (root z)
    · rw [body,indicator_of_mem hz,Real.norm_eq_abs,abs_of_pos (integrand_pos hm q _)]
      exact integrand_mono hm q.le (pick_nn m z)
    rw [body,indicator_of_notMem hz,norm_zero]
    exact (integrand_pos hm q _).le
  filter_upwards [ae_restrict_of_ae (Measure.ae_ne volume (root x))] with s hs
  exact body_cts hm hu hs

theorem arc_cts (hm : 0 < m) (hu : m < 1) : Continuous (arc m) := by
  have p : Continuous (fun x => pre m (pick m x) x) := by
    have d := delta_cts
    have r := root_cts
    have t := pick_cts hm hu
    unfold pre loc span
    fun_prop
  exact p.add (tail_cts hm hu)

theorem tail_pos (hm : 0 < m) (hu : m < 1) (hy : 0 ≤ y) :
    0 < tail m 0 y := by
  have t : 0 ≤ᵐ[volume.restrict (Ioi y)] integrand m 0 := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with s hs
    exact (integrand_pos hm (hy.trans_lt hs) _).le
  rw [tail,setIntegral_pos_iff_support_of_nonneg_ae t
    ((integrable_zero hm hu).mono_set (Ioi_subset_Ioi hy))]
  have h : Ioi y ⊆ Function.support (integrand m 0) := by
    intro s hs
    exact (integrand_pos hm (hy.trans_lt hs) _).ne'
  rw [inter_eq_self_of_subset_right h,Real.volume_Ioi]
  exact ENNReal.zero_lt_top

theorem first_sign (hm : 0 < m) (hu : m < 1) : 0 < arc m 0 := by
  have z := tail_pos hm hu (show (0:ℝ) ≤ 1 by norm_num)
  simpa [arc,score,empty_pick m (le_refl 0),pre,loc,span,root,delta,jump] using z

theorem last_sign (hm : 0 < m) (hu : m < 1) : ∃ x, 0 < x ∧ arc m x < 0 := by
  let x := 3+tail m 0 0
  have t := tail_pos hm hu le_rfl
  have h : 1 < x := by unfold x; linarith
  have p : 0 < x := by linarith
  have b := pick_data hm hu p
  have g := loc_delta hm hu.le b.valid
  have v := span_pos hm b.valid
  have a : x-1 < delta x := by
    rw [delta_jump h,matchD]
    exact lt_add_of_pos_right _ (tilt_pos (sub_pos.mpr h))
  have j : 1 < loc m (pick m x) x := by unfold x at *; linarith
  have e := mul_le_mul_of_nonpos_right (one_le_exp_iff.mpr (sub_nonneg.mpr g.le))
    (sub_nonpos.mpr j.le)
  have u : tail m 0 (root x) ≤ tail m 0 0 := by
    apply integral_mono_measure (Measure.restrict_mono (Ioi_subset_Ioi (root_nn x)) le_rfl) _
      (integrable_zero hm hu)
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with s hs
    exact (integrand_pos hm (mem_Ioi.mp hs) _).le
  have l := (tail_mono hm hu le_rfl (pick_nn m x) (root_nn x)).trans u
  refine ⟨x,p,?_⟩
  have k := mul_pos (exp_pos (-span m (pick m x) x-delta x))
    (by linarith : 0 < 1+span m (pick m x) x)
  unfold arc score pre
  unfold x at *
  linarith

theorem score_root (hm : 0 < m) (hu : m < 1) :
    ∃! p : ℝ × ℝ, Trace m p.1 p.2 ∧ score m p.2 p.1 = 0 := by
  obtain ⟨b,bp,bt⟩ := last_sign hm hu
  have c : Continuous (fun x => -arc m x) := (arc_cts hm hu).neg
  have t : 0 ∈ Ioo (-arc m 0) (-arc m b) := ⟨neg_neg_of_pos (first_sign hm hu),neg_pos.mpr bt⟩
  obtain ⟨x,p,r⟩ := intermediate_value_Ioo bp.le c.continuousOn t
  have z : score m (pick m x) x = 0 := neg_eq_zero.mp r
  have a := pick_data hm hu p.1
  refine ⟨(x,pick m x),⟨a,z⟩,?_⟩
  rintro ⟨y,f⟩ ⟨u,v⟩
  exact Prod.ext_iff.mpr (two_rows_unique hm hu u a (v.trans z.symm))

end Existence

end FreeContact
end

#print axioms FreeContact.integrand_cts
#print axioms FreeContact.integrand_pos
#print axioms FreeContact.integrand_mono
#print axioms FreeContact.exp_int
#print axioms FreeContact.integrable_zero
#print axioms FreeContact.integrable
#print axioms FreeContact.tail_mono
#print axioms FreeContact.tail_formula
#print axioms FreeContact.prim_der
#print axioms FreeContact.pre_slope
#print axioms FreeContact.pre_descends
#print axioms FreeContact.score_lower
#print axioms FreeContact.tail_prim
#print axioms FreeContact.score_cts
#print axioms FreeContact.score_along
#print axioms FreeContact.rectangle
#print axioms FreeContact.finite_steps
#print axioms FreeContact.score_one_side
#print axioms FreeContact.score_strict
#print axioms FreeContact.two_rows_unique
#print axioms FreeContact.pick_data
#print axioms FreeContact.empty_pick
#print axioms FreeContact.pick_nn
#print axioms FreeContact.zero_row
#print axioms FreeContact.row_near
#print axioms FreeContact.pick_right
#print axioms FreeContact.pick_left
#print axioms FreeContact.pick_cts
#print axioms FreeContact.body_cts
#print axioms FreeContact.tail_cts
#print axioms FreeContact.arc_cts
#print axioms FreeContact.tail_pos
#print axioms FreeContact.first_sign
#print axioms FreeContact.last_sign
#print axioms FreeContact.score_root
