import ProgramD_FreeScore

/-! The actual integral equations of the two-regime extremal family.
Integration uses the centered variable s=t-a and the positive weight exp(j-D-s).
Both sides of the onset and the singular derivative at the initial zero are included.
-/

noncomputable section
open Real Set Filter MeasureTheory
open scoped Topology
namespace FreeContact

variable {m x y z e E₁ E₂ L f : ℝ}

section Radical

def rad (m e s : ℝ) := √(1-e+m*s^2)
def spine (m e s : ℝ) := exp (rad m e s-1-s)

theorem rad_cts (m e : ℝ) : Continuous (rad m e) := by unfold rad; fun_prop

theorem spine_cts (m e : ℝ) : Continuous (spine m e) := by
  have := rad_cts m e
  unfold spine
  fun_prop

theorem rad_at (hm : 0 < m) (h : openBox e x) : rad m e (span m e x) = root x := by
  have q : 1-e+m*span m e x^2=root x^2 := by linarith [span_sq hm h]
  rw [rad,q,sqrt_sq (root_nn _)]

theorem domain_nn (hm : 0 < m) (h : openBox e x) (hy : span m e x ≤ y) :
    root x^2 ≤ 1-e+m*y^2 := by
  linarith [span_sq hm h,mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (span_pos hm h).le hy 2) hm.le]

theorem domain_rad (hm : 0 < m) (h : openBox e x) (hy : span m e x < y) :
    0 < 1-e+m*y^2 := by
  have u := mul_lt_mul_of_pos_left
    (pow_lt_pow_left₀ hy (span_pos hm h).le (by decide : 2 ≠ 0)) hm
  linarith [span_sq hm h,sq_nonneg (root x)]

theorem rad_der (hm : 0 < m) (h : openBox e x) (hy : span m e x < y) :
    HasDerivAt (rad m e) (m*y/rad m e y) y := by
  have c := domain_rad hm h hy
  convert (((((hasDerivAt_id' y).pow 2).const_mul m).const_add (1-e)).sqrt c.ne') using 1
  · rfl
  unfold rad
  simp only [Pi.pow_apply]
  ring

theorem rad_tail (hm : 0 < m) (e : ℝ) :
    Tendsto (rad m e) atTop atTop := by
  apply Real.tendsto_sqrt_atTop.comp
  change Tendsto (fun t : ℝ => 1-e+m*t^2) atTop atTop
  have v : Tendsto (fun x : ℝ => m*x) atTop atTop := tendsto_id.const_mul_atTop hm
  apply tendsto_atTop_mono' atTop _ v
  have u := eventually_ge_atTop (max 2 ((e-1)/m))
  filter_upwards [u] with y hy
  have t := (le_max_left ..).trans hy
  have k := (div_le_iff₀ hm).mp ((le_max_right ..).trans hy)
  linarith [mul_le_mul_of_nonneg_left (show 2*y ≤ y^2 by nlinarith) hm.le]

theorem rad_bound (hm : 0 < m) (he : 0 ≤ e) (hy : 0 ≤ y) :
    rad m e y ≤ 1+√m*y := by
  refine sqrt_le_iff.mpr ⟨by positivity,?_⟩
  have p := mul_nonneg (sqrt_nonneg m) hy
  linarith [congrArg (fun z => z*y^2) (sq_sqrt hm.le)]

theorem hull (hm : 0 < m) (he : 0 ≤ e) (hy : 0 ≤ y) :
    spine m e y ≤ exp (-(1-√m)*y) := by
  exact exp_le_exp.mpr (by linarith [rad_bound hm he hy])

theorem moment_int {F : ℝ → ℝ} {b c : ℝ} (hm : 0 < m) (hu : m < 1)
    (he : 0 ≤ e) (hb : 0 < b) (hc : 0 ≤ c) (hf : Continuous F)
    (hF : ∀ t, b < t → |F t| ≤ c*(1+t^2)) :
    IntegrableOn (fun t => F t*spine m e t) (Ioi b) := by
  let r := (1-√m)/2
  have s : √m < 1 := (Real.sqrt_lt' (by norm_num : (0:ℝ)<1)).mpr (by simpa)
  have p : 0 < r := by unfold r; linarith
  have u := ((exp_int p).mono_set (Ioi_subset_Ioi hb.le)).const_mul (c*(1+2/r^2))
  refine u.mono' (hf.mul (spine_cts m e)).aestronglyMeasurable ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
  have q := hb.trans (mem_Ioi.mp hy)
  have a : y^2 ≤ (2/r^2)*exp (r*y) := by
    have b := quadratic_le_exp_of_nonneg (mul_pos p q).le
    field_simp
    rw [mul_comm y r]
    linarith [mul_pos p q]
  have d : 1+y^2 ≤ (1+2/r^2)*exp (r*y) := by
    linarith [one_le_exp_iff.mpr (mul_pos p q).le]
  have k := (hF y hy).trans (mul_le_mul_of_nonneg_left d hc)
  change ‖F y*spine m e y‖ ≤ c*(1+2/r^2)*exp (-(r*y))
  rw [Real.norm_eq_abs,abs_mul,abs_of_pos (show 0 < spine m e y from exp_pos _)]
  apply (mul_le_mul k (hull hm he q.le) (show 0 ≤ spine m e y from (exp_pos _).le)
    (by positivity)).trans_eq
  rw [← mul_assoc, mul_assoc _ (exp (r*y)), ← exp_add]
  congr 2
  unfold r
  ring

theorem time_int (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    IntegrableOn (fun t => t*spine m e t) (Ioi (span m e x)) := by
  refine moment_int hm hu h.1.le (span_pos hm h) (show (0:ℝ) ≤ 1 by norm_num) continuous_id ?_
  intro t ht
  rw [abs_of_pos ((span_pos hm h).trans ht)]
  nlinarith [sq_nonneg (t-1)]

theorem time_sub (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    (∫ t in Ioi (span m e x), t*spine m e t) = tail m e (root x) := by
  let F := fun t => integrand m e (rad m e t)*(m*t/rad m e t)
  have eq : EqOn F (fun t => t*spine m e t) (Ioi (span m e x)) := by
    intro t ht
    have y := domain_rad hm h (mem_Ioi.mp ht)
    have p := sqrt_pos.mpr y
    have a : 0 < rad m e t := p
    have z : (e-1+rad m e t^2)/m=t^2 := by
      unfold rad
      rw [sq_sqrt y.le]
      field_simp
      ring
    unfold F integrand spine
    rw [z,sqrt_sq (((span_pos hm h).trans ht).le)]
    field_simp
  have ki := (integrableOn_congr_fun eq measurableSet_Ioi).mpr (time_int hm hu h)
  have u : rad m e '' Ici (span m e x) ⊆ Ici 0 := by
    rintro _ ⟨t,_,rfl⟩
    exact sqrt_nonneg _
  have kj : IntegrableOn (integrand m e) (Ici 0) := by
    rw [integrableOn_Ici_iff_integrableOn_Ioi]
    exact integrable hm hu h.1.le
  have ki' : IntegrableOn F (Ici (span m e x)) := by
    rw [integrableOn_Ici_iff_integrableOn_Ioi]
    exact ki
  have a := integral_comp_mul_deriv_Ioi (a := span m e x)
    (f' := fun y => m*y/rad m e y)
    (rad_cts m e).continuousOn (rad_tail hm e)
    (fun _ hy => (rad_der hm h hy).hasDerivWithinAt)
    (integrand_cts m e).continuousOn (kj.mono_set u) ki'
  rw [rad_at hm h] at a
  exact (setIntegral_congr_fun measurableSet_Ioi eq).symm.trans a

end Radical

section Integrability

theorem v0_int (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    IntegrableOn (spine m e) (Ioi (span m e x)) := by
  have a := moment_int hm hu h.1.le (span_pos hm h)
    (show (0:ℝ) ≤ 1 by norm_num) (continuous_const (y := (1:ℝ)))
    (by intro t _; rw [abs_one,one_mul]; linarith [sq_nonneg t])
  simpa using a

theorem v2_int (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    IntegrableOn (fun t => t^2*spine m e t) (Ioi (span m e x)) := by
  apply moment_int hm hu h.1.le (span_pos hm h) (show (0:ℝ) ≤ 1 by norm_num) (by fun_prop)
  intro t _
  rw [abs_of_nonneg (sq_nonneg _)]
  linarith

theorem val_range (hm : 0 < m) (hu : m < 1) (he : 0 ≤ e) (hy : 0 ≤ y) :
    (rad m e y-1)^2 ≤ 1+y^2 := by
  have a : 0 ≤ rad m e y := sqrt_nonneg _
  have b : rad m e y ≤ 1+y := by
    refine (rad_bound hm he hy).trans ?_
    exact add_le_add_right (mul_le_of_le_one_left hy
      ((sqrt_lt' (by norm_num : (0:ℝ)<1)).mpr (by simpa)).le) _
  rcases le_or_gt (rad m e y) 1 with r|r
  · nlinarith [sq_nonneg y]
  nlinarith [pow_le_pow_left₀ (sub_nonneg.mpr r.le)
    (show rad m e y-1 ≤ y by linarith) 2]

theorem j2_int (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    IntegrableOn (fun t => (rad m e t-1)^2*spine m e t) (Ioi (span m e x)) := by
  apply moment_int hm hu h.1.le (span_pos hm h) (show (0:ℝ) ≤ 1 by norm_num)
    (((rad_cts m e).sub continuous_const).pow _)
  intro t ht
  rw [abs_of_nonneg (sq_nonneg _),one_mul]
  exact val_range hm hu h.1.le ((span_pos hm h).trans ht).le

theorem j1_int (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    IntegrableOn (fun t => (rad m e t-1)*spine m e t) (Ioi (span m e x)) := by
  apply moment_int hm hu h.1.le (span_pos hm h) (show (0:ℝ) ≤ 1 by norm_num)
    ((rad_cts m e).sub continuous_const)
  intro t ht
  have b := val_range hm hu h.1.le ((span_pos hm h).trans ht).le
  simp only [Pi.sub_apply]
  exact abs_le.mpr (by constructor <;>
    nlinarith [sq_nonneg t,sq_nonneg (rad m e t),sq_nonneg (rad m e t-2)])

theorem flux_der (hm : 0 < m) (h : openBox e x) (hy : span m e x < y) :
    HasDerivAt (fun z => (rad m e z-1)*spine m e z)
      (m*(y*spine m e y)-(rad m e y-1)*spine m e y) y := by
  have u := (rad_der hm h hy).sub_const 1
  have p : 0 < rad m e y := sqrt_pos.mpr (domain_rad hm h hy)
  have c := u.mul (u.sub (hasDerivAt_id' y)).exp
  change HasDerivAt (fun z => (rad m e z-1)*spine m e z) _ _ at c
  convert c using 1
  simp only [Pi.sub_apply]
  unfold spine
  field_simp
  ring

theorem flux (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    (∫ t in Ioi (span m e x), (rad m e t-1)*spine m e t)
    = m*(∫ t in Ioi (span m e x), t*spine m e t) +
      (root x-1)*spine m e (span m e x) := by
  have d : ∀ t ∈ Ioi (span m e x), HasDerivAt
      (fun z => (rad m e z-1)*spine m e z)
      (m*(t*spine m e t)-(rad m e t-1)*spine m e t) t :=
    fun _ ht => flux_der hm h ht
  have v := (time_int hm hu h).const_mul m
  have j := j1_int hm hu h
  have a := v.sub j
  have r := tendsto_zero_of_hasDerivAt_of_integrableOn_Ioi d a j
  have c : ContinuousOn (fun t => (rad m e t-1)*spine m e t) (Ici (span m e x)) :=
    (((rad_cts m e).sub (continuous_const (y := (1:ℝ)))).mul (spine_cts m e)).continuousOn
  have t := integral_Ioi_of_hasDerivAt_of_tendsto (a := span m e x) (c _ self_mem_Ici) d a r
  rw [integral_sub v j,integral_const_mul,rad_at hm h] at t
  linarith

theorem flux0 (hm : 0 < m) (h : openBox e x) :
    (root x-1)*spine m e (span m e x) =
      -(target x/2)*exp (-span m e x-delta x) := by
  rw [spine,rad_at hm h,matching]
  rw [show root x - 1 - span m e x = jump x+(-span m e x-delta x) by unfold root; ring,
    exp_add]
  unfold root
  ring

theorem tail2 (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    (∫ t in Ioi (span m e x), (rad m e t-1)^2*spine m e t)
    = m*(∫ t in Ioi (span m e x), t^2*spine m e t) -
      e*(∫ t in Ioi (span m e x), spine m e t) -
      2*(∫ t in Ioi (span m e x), (rad m e t-1)*spine m e t) := by
  have a := (v2_int hm hu h).const_mul m
  have b := (v0_int hm hu h).const_mul e
  have c := (j1_int hm hu h).const_mul (2:ℝ)
  have w : IntegrableOn (fun t => m*(t^2*spine m e t)-e*spine m e t) (Ioi (span m e x)) :=
    a.sub b
  rw [← integral_const_mul,← integral_const_mul,← integral_const_mul,← integral_sub a b,
    ← integral_sub w c]
  apply setIntegral_congr_fun measurableSet_Ioi
  intro t ht
  have q : rad m e t^2=1-e+m*t^2 := sq_sqrt (domain_rad hm h ht).le
  linear_combination spine m e t * q

end Integrability

section PrefixMoments

def pad (D y : ℝ) := exp (-y-D)

theorem pad_der (D y : ℝ) : HasDerivAt (pad D) (-pad D y) y := by
  have u := ((hasDerivAt_id' y).neg.sub_const D).exp
  change HasDerivAt (pad D) _ y at u
  convert u using 1
  simp only [Pi.neg_apply,pad]
  ring

theorem pad0 (D a v : ℝ) :
    (∫ y in -a..v, pad D y)=exp (a-D)-exp (-v-D) := by
  have j (y : ℝ) : HasDerivAt (fun t => -pad D t) (pad D y) y := by
    have q := (pad_der D y).neg
    rw [neg_neg] at q
    exact q
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => j y)
    ((by unfold pad; fun_prop : Continuous (pad D)).intervalIntegrable _ _)]
  unfold pad
  rw [neg_neg]
  ring

theorem pad1 (D a v : ℝ) :
    (∫ y in -a..v, y*pad D y)=exp (a-D)*(1-a)-exp (-v-D)*(1+v) := by
  have j (y : ℝ) : HasDerivAt (fun t => -(1+t)*pad D t) (y*pad D y) y := by
    convert (((hasDerivAt_id' y).const_add 1).neg.mul (pad_der D y)) using 1
    simp only [Pi.neg_apply]
    ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => j y)
    ((by unfold pad; fun_prop : Continuous (fun y => y*pad D y)).intervalIntegrable _ _)]
  unfold pad
  rw [neg_neg]
  ring

theorem pad2 (D a v : ℝ) :
    (∫ y in -a..v, y^2*pad D y)=exp (a-D)*(a^2-2*a+2)-exp (-v-D)*(v^2+2*v+2) := by
  have j (y : ℝ) : HasDerivAt (fun t => -(t^2+2*t+2)*pad D t) (y^2*pad D y) y := by
    have p := hasDerivAt_id' y
    convert (((((p.pow 2).add (p.const_mul 2)).add_const 2).neg).mul (pad_der D y)) using 1
    simp only [Pi.neg_apply,Pi.add_apply,Pi.pow_apply]
    ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => j y)
    ((by unfold pad; fun_prop : Continuous (fun y => y^2*pad D y)).intervalIntegrable _ _)]
  unfold pad
  rw [neg_neg]
  ring

def mass (m e x : ℝ) :=
  (∫ y in -loc m e x..span m e x, pad (delta x) y) +
  (∫ y in Ioi (span m e x), spine m e y)

def timeMean (m e x : ℝ) :=
  (∫ y in -loc m e x..span m e x, y*pad (delta x) y) +
  (∫ y in Ioi (span m e x), y*spine m e y)

def logMean (m e x : ℝ) :=
  (∫ y in -loc m e x..span m e x, -delta x*pad (delta x) y) +
  (∫ y in Ioi (span m e x), (rad m e y-1)*spine m e y)

def timeSq (m e x : ℝ) :=
  (∫ y in -loc m e x..span m e x, y^2*pad (delta x) y) +
  (∫ y in Ioi (span m e x), y^2*spine m e y)

def logSq (m e x : ℝ) :=
  (∫ y in -loc m e x..span m e x, (-delta x)^2*pad (delta x) y) +
  (∫ y in Ioi (span m e x), (rad m e y-1)^2*spine m e y)

def A (m e x : ℝ) := timeSq m e x / mass m e x
def B (m e x : ℝ) := logSq m e x / mass m e x

theorem mass_pos (hm : 0 < m) (h : openBox e x) : 0 < mass m e x := by
  unfold mass
  rw [pad0]
  apply add_pos_of_pos_of_nonneg
  · apply sub_pos.mpr
    rw [exp_lt_exp]
    linarith [loc_pos hm h,span_pos hm h]
  exact integral_nonneg (fun _ => (exp_pos _).le)

theorem score_is_mean (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    timeMean m e x=score m e x := by
  rw [timeMean,pad1,time_sub hm hu h]
  rfl

theorem log_is_mean (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    logMean m e x=m*timeMean m e x+exp (loc m e x-delta x)*row m e x/2 := by
  have z : exp (loc m e x-delta x)*exp (-joinAt m e x) =
      exp (-span m e x-delta x) := by
    rw [← exp_add]
    unfold joinAt
    congr 1
    ring
  rw [logMean,intervalIntegral.integral_const_mul,pad0,flux hm hu h,flux0 hm h,
    timeMean,pad1,row]
  linear_combination -(2*m*(span m e x+1)+2*delta x-target x)/2 * z

theorem raw_gap (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    logSq m e x - m*timeSq m e x + e*mass m e x = -2*m*timeMean m e x := by
  rw [logSq,intervalIntegral.integral_const_mul,pad0,tail2 hm hu h,
    flux hm hu h,flux0 hm h,timeSq,pad2,mass,pad0,timeMean,pad1]
  unfold target
  linear_combination -exp (loc m e x-delta x)*(loc_sq hm h)
    + exp (-span m e x-delta x)*(span_sq hm h)

theorem moments_zero (hm : 0 < m) (hu : m < 1) (h : openBox e x) :
    timeMean m e x=0 ∧ logMean m e x=0 ↔ row m e x=0 ∧ score m e x=0 := by
  rw [log_is_mean hm hu h,score_is_mean hm hu h]
  constructor
  · rintro ⟨a,b⟩
    rw [a,mul_zero,zero_add,div_eq_zero_iff,mul_eq_zero] at b
    exact ⟨(b.resolve_right (by norm_num)).resolve_left (exp_pos _).ne',a⟩
  rintro ⟨a,b⟩
  simp [a,b]

theorem gap_exact (hm : 0 < m) (hu : m < 1) (h : openBox e x)
    (t : timeMean m e x=0) : B m e x=m*A m e x-e := by
  have r := raw_gap hm hu h
  have p := mass_pos hm h
  rw [t,mul_zero] at r
  unfold A B
  field_simp
  linarith

def balanced (m x e : ℝ) : Prop :=
  0 < x ∧ openBox e x ∧ timeMean m e x=0 ∧ logMean m e x=0

theorem balanced_iff (hm : 0 < m) (hu : m < 1) :
    balanced m x e ↔ Trace m x e ∧ score m e x=0 := by
  constructor
  · rintro ⟨p,h,t,j⟩
    obtain ⟨a,b⟩ := (moments_zero hm hu h).mp ⟨t,j⟩
    exact ⟨⟨p,h,a⟩,b⟩
  rintro ⟨q,t⟩
  exact ⟨q.pos,q.valid,(moments_zero hm hu q.valid).mpr ⟨q.zero,t⟩⟩

theorem free_moments (hm : 0 < m) (hu : m < 1) :
    ∃! p : ℝ × ℝ, balanced m p.1 p.2 := by
  simp only [balanced_iff hm hu]
  exact score_root hm hu

end PrefixMoments

end FreeContact
end

#print axioms FreeContact.rad_cts
#print axioms FreeContact.spine_cts
#print axioms FreeContact.rad_at
#print axioms FreeContact.domain_nn
#print axioms FreeContact.domain_rad
#print axioms FreeContact.rad_der
#print axioms FreeContact.rad_tail
#print axioms FreeContact.rad_bound
#print axioms FreeContact.hull
#print axioms FreeContact.moment_int
#print axioms FreeContact.time_int
#print axioms FreeContact.time_sub
#print axioms FreeContact.v0_int
#print axioms FreeContact.v2_int
#print axioms FreeContact.val_range
#print axioms FreeContact.j2_int
#print axioms FreeContact.j1_int
#print axioms FreeContact.flux_der
#print axioms FreeContact.flux
#print axioms FreeContact.flux0
#print axioms FreeContact.tail2
#print axioms FreeContact.pad_der
#print axioms FreeContact.pad0
#print axioms FreeContact.pad1
#print axioms FreeContact.pad2
#print axioms FreeContact.mass_pos
#print axioms FreeContact.score_is_mean
#print axioms FreeContact.log_is_mean
#print axioms FreeContact.raw_gap
#print axioms FreeContact.moments_zero
#print axioms FreeContact.gap_exact
#print axioms FreeContact.balanced_iff
#print axioms FreeContact.free_moments
