import RootFraction
open Real Set MeasureTheory Filter
open scoped Topology
namespace LocalBox
noncomputable section
def tf (k : ℝ) (n : ℕ) (t : ℝ) := phi n t * exp (-(k*t⁻¹))
def tm (z k : ℝ) (n : ℕ) := ∫ t in Ioi z, tf k n t
variable {z k t : ℝ}

theorem tf_range (n : ℕ) (hp : 1 ≤ t) (hk : 0 ≤ k) :
    0 ≤ tf k n t ∧ tf k n t ≤ phi 0 t := by
  have ht := zero_lt_one.trans_le hp
  have h := phi_pos n ht
  unfold tf
  exact ⟨mul_nonneg h.le (exp_pos _).le,
    (mul_le_of_le_one_right h.le (Real.exp_le_one_iff.mpr
      (neg_nonpos.mpr (by positivity)))).trans (phi_mono _ hp)⟩

theorem tf_ct (n : ℕ) (k : ℝ) (ht : 0 < t) : ContinuousAt (tf k n) t := by
  unfold tf
  have h := ht.ne'
  apply (phi_ct n ht).mul
  fun_prop

theorem tf_int (n : ℕ) (hz : 1 ≤ z) (hk : 0 ≤ k) : IntegrableOn (tf k n) (Ioi z) := by
  refine (phi_zero z).1.integrable.mono' ?_ ?_
  · have hc : ContinuousOn (tf k n) (Ioi z) :=
      fun _ ht => (tf_ct n k ((zero_lt_one.trans_le hz).trans ht)).continuousWithinAt
    exact hc.aestronglyMeasurable measurableSet_Ioi
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have h := tf_range n (hz.trans (mem_Ioi.mp ht).le) hk
    rw [Real.norm_eq_abs,abs_of_nonneg h.1]
    exact h.2

theorem tm_range (n : ℕ) (hz : 1 ≤ z) (hk : 0 ≤ k) :
    0 ≤ tm z k n ∧ tm z k n ≤ 5 := by
  have h := fun t (ht : t ∈ Ioi z) => tf_range n (hz.trans (mem_Ioi.mp ht).le) hk
  constructor
  · exact setIntegral_nonneg measurableSet_Ioi (fun t ht => (h t ht).1)
  · refine (setIntegral_mono_on (tf_int n hz hk) (phi_zero z).1 measurableSet_Ioi
      (fun t ht => (h t ht).2)).trans ?_
    have p := setIntegral_mono_set (phi_zero 1).1
      (show 0 ≤ᵐ[volume.restrict (Ioi 1)] phi 0 by
        filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
        exact (phi_pos 0 (zero_lt_one.trans ht)).le)
      (show Ioi z ≤ᵐ[volume] Ioi (1:ℝ) from Filter.Eventually.of_forall (fun _ ht => Ioi_subset_Ioi hz ht))
    refine p.trans ?_
    change em 1 0 ≤ 5
    rw [(phi_zero 1).2]
    have h' := Real.exp_le_one_iff.mpr (show -(1:ℝ) ≤ 0 by norm_num)
    linarith only [h']

theorem phi_add (t : ℝ) (i n : ℕ) : phi (n+i) t = phi n t * (t⁻¹)^i := by
  unfold phi
  simp only [pow_add,mul_assoc]

theorem tm_d (n : ℕ) (hz : 1 < z) (hk : 0 ≤ k) :
    HasDerivAt (fun x => tm x k n) (-(tf k n z)) z := by
  have hc : ContinuousOn (tf k n) (Ioi 1) :=
    fun _ hx => (tf_ct n k (zero_lt_one.trans hx)).continuousWithinAt
  have hf := tf_int n (le_refl (1:ℝ)) hk
  have hi := (intervalIntegrable_iff_integrableOn_Ioc_of_le hz.le).mpr
    (hf.mono_set (show Ioc 1 z ⊆ Ioi (1:ℝ) from fun _ h => h.1))
  have hd := intervalIntegral.integral_hasDerivAt_right hi
    (hc.stronglyMeasurableAtFilter isOpen_Ioi z hz)
    (hc.continuousAt (isOpen_Ioi.mem_nhds hz))
  apply (hd.const_sub (tm 1 k n)).congr_of_eventuallyEq
  filter_upwards [isOpen_Ioi.mem_nhds (mem_Ioi.mpr hz)] with y hy
  have h := intervalIntegral.integral_Ioi_sub_Ioi hf (mem_Ioi.mp hy).le
  unfold tm
  linarith only [h]

theorem tm_convex {j : ℝ} (n : ℕ) (hz : 1 ≤ z) (hk : 0 ≤ k) (hj : 0 ≤ j) :
    -(j-k)*tm z k (n+1) ≤ tm z j n - tm z k n := by
  unfold tm
  rw [← integral_const_mul, ← integral_sub (tf_int n hz hj) (tf_int n hz hk)]
  apply setIntegral_mono_on ((tf_int (n+1) hz hk).const_mul _)
    ((tf_int n hz hj).sub (tf_int n hz hk)) measurableSet_Ioi
  intro t ht
  have hl := zero_lt_one.trans_le (hz.trans (mem_Ioi.mp ht).le)
  have hh := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (-(j-k)*t⁻¹))
    (mul_nonneg (phi_pos n hl).le (exp_pos (-(k*t⁻¹))).le)
  rw [mul_assoc _ _ (exp (-(j-k)*t⁻¹)),← Real.exp_add,show -(k*t⁻¹)+ -(j-k)*t⁻¹ = -(j*t⁻¹) by ring] at hh
  rw [Pi.sub_apply]
  unfold tf
  rw [phi_add,pow_one]
  linarith only [hh]

theorem tm_slope {j : ℝ} (n : ℕ) (hz : 1 ≤ z) (hk : 0 ≤ k) (hj : 0 ≤ j) :
    ∃ d : ℝ, tm z j n-tm z k n = -d*(j-k) ∧
      min (tm z j (n+1)) (tm z k (n+1)) ≤ d ∧
      d ≤ max (tm z j (n+1)) (tm z k (n+1)) := by
  have h₁ := tm_convex n hz hk hj
  have h₂ := tm_convex n hz hj hk
  rcases lt_trichotomy k j with h|h|h
  · refine ⟨(tm z k n-tm z j n)/(j-k),?_,?_,?_⟩
    · rw [neg_mul,div_mul_cancel₀ _ (sub_ne_zero.mpr h.ne')]; ring
    · exact le_trans (min_le_left _ _) ((le_div_iff₀ (sub_pos.mpr h)).mpr (by linarith only [h₂]))
    · exact le_trans ((div_le_iff₀ (sub_pos.mpr h)).mpr (by linarith only [h₁])) (le_max_right _ _)
  · subst j; exact ⟨tm z k (n+1),by simp⟩
  · refine ⟨(tm z j n-tm z k n)/(k-j),?_,?_,?_⟩
    · rw [show j-k = -(k-j) by ring,neg_mul_neg,div_mul_cancel₀ _ (sub_ne_zero.mpr h.ne')]
    · exact le_trans (min_le_right _ _) ((le_div_iff₀ (sub_pos.mpr h)).mpr (by linarith only [h₁]))
    · exact le_trans ((div_le_iff₀ (sub_pos.mpr h)).mpr (by linarith only [h₂])) (le_max_left _ _)

def part (k : ℝ) (n i : ℕ) (t : ℝ) :=
  phi n t * (∑ j ∈ Finset.range (i+1), (-(k*t⁻¹))^j / j.factorial)

theorem part_zero (k : ℝ) (n : ℕ) : part k n 0 = phi n := by
  funext t; simp [part]

theorem part_succ (k : ℝ) (n i : ℕ) :
    part k n (i+1) = fun t =>
      part k n i t + ((-k)^(i+1) / (i+1).factorial) * phi (n+(i+1)) t := by
  funext t
  unfold part
  rw [Finset.sum_range_succ,phi_add,← neg_mul,mul_pow]
  ring

theorem int_part (k : ℝ) (n i : ℕ) (hz : 1 ≤ z) : IntegrableOn (part k n i) (Ioi z) := by
  induction i with
  | zero => rw [part_zero]; exact intPhi _ hz
  | succ i ih =>
    rw [part_succ]
    exact ih.add ((intPhi _ hz).const_mul _)

def approxTm (z k : ℝ) (n i : ℕ) := ∫ t in Ioi z, part k n i t

theorem step_tm (k : ℝ) (n i : ℕ) (hz : 1 ≤ z) :
    approxTm z k n (i+1) = approxTm z k n i +
      ((-k)^(i+1) / (i+1).factorial) * em z (n+(i+1)) := by
  unfold approxTm em
  rw [part_succ, integral_add (int_part _ _ _ hz) ((intPhi _ hz).const_mul _),
    integral_const_mul]

theorem approx_tm (n : ℕ) (hz : 3/2 ≤ z) (hk : k ∈ Icc (0:ℝ) (3/16+1/1000)) :
    |tm z k n-approxTm z k n 36| ≤ decode (10^19) := by
  have hz₁ : 1 ≤ z := by linarith only [hz]
  have hl := hk.1
  have hu := hk.2
  have point (t : ℝ) (ht : t ∈ Ioi z) :
      ‖tf k n t-part k n 36 t‖ ≤ (1/10^63)*phi n t := by
    have hh := hz.trans (mem_Ioi.mp ht).le
    have hp : 0 < t := by linarith only [hh]
    have x : |-(k*t⁻¹)| ≤ 1/7 := by
      rw [abs_neg,abs_of_nonneg (by positivity),← div_eq_mul_inv]
      exact (div_le_iff₀ hp).mpr (by linarith only [hu,hh])
    have h := Real.exp_bound (x.trans (by norm_num)) (by decide : 0<37)
    have hc : |-(k*t⁻¹)|^37*((↑(37:ℕ).succ:ℝ)/((37:ℕ).factorial*(37:ℝ))) ≤ 1/10^63 := by
      refine (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) x 37)
        (by positivity)).trans ?_
      norm_num [Nat.factorial]
    rw [tf,part,← mul_sub,Real.norm_eq_abs,abs_mul,abs_of_pos (phi_pos _ hp),mul_comm]
    exact mul_le_mul_of_nonneg_right (h.trans hc) (phi_pos _ hp).le
  have ha : em z n ≤ 5 := by
    have hh := (tm_range n hz₁ (le_refl (0:ℝ))).2
    simpa [tm,tf,em] using hh
  have hi := (intPhi n hz₁).const_mul (1/10^63:ℝ)
  unfold tm approxTm
  rw [← integral_sub (tf_int _ hz₁ hl) (int_part _ _ _ hz₁),← Real.norm_eq_abs]
  have bb := norm_integral_le_of_norm_le hi (f := fun t => tf k n t - part k n 36 t)
    (by filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht; exact point t ht)
  rw [integral_const_mul] at bb
  refine bb.trans ((mul_le_mul_of_nonneg_left ha (by norm_num : (0:ℝ)≤1/10^63)).trans ?_)
  norm_num [decode,unitR,grid]

end

def largeEm (z u E R : I) : ℕ → I
  | 0 => R
  | j+1 => (z*z*E*u.ipow (j+3)-largeEm z u E R j).byNat (j+1)

def momentI (z u E R : I) : ℕ → I
  | 0 => E*(z*z+I.num 2*z+I.num 2)
  | 1 => E*(z+I.num 1)
  | 2 => E
  | j+3 => largeEm z u E R j

def accum (z u E R k : I) (n : ℕ) : ℕ → I × I
  | 0 => (I.num 1, momentI z u E R n)
  | i+1 =>
    let a := accum z u E R k n i
    let w := (a.1*(-k)).byNat (i+1)
    (w,a.2+w*momentI z u E R (n+(i+1)))

variable {zi ui Ei Ri ki : I} {z k : ℝ}

structure EmData (zi ui Ei Ri : I) (z : ℝ) : Prop where
  z0 : 1 ≤ z
  x : zi.Has z
  u : ui.Has z⁻¹
  e : Ei.Has (exp (-z))
  r : Ri.Has (em z 3)

theorem largeEm_good (d : EmData zi ui Ei Ri z) (j : ℕ) :
    (largeEm zi ui Ei Ri j).Has (em z (j+3)) := by
  induction j with
  | zero => exact d.r
  | succ j ih =>
    have h := phi_rec (j+3) d.z0
    have hh : em z (j+1+3) = (z*z*exp (-z)*(z⁻¹)^(j+3)-em z (j+3))/(↑(j+1:ℕ):ℝ) := by
      rw [eq_div_iff (by positivity)]
      rw [show j+1+3=j+3+1 by omega]
      unfold phi at h
      rw [Nat.cast_add,Nat.cast_ofNat] at h
      rw [Nat.cast_succ]
      linarith only [h]
    rw [hh]
    exact ((((d.x.mul d.x).mul d.e).mul (d.u.pow (j+3))).sub ih).byNat (Nat.succ_pos j)

theorem momentI_good (d : EmData zi ui Ei Ri z) (j : ℕ) :
    (momentI zi ui Ei Ri j).Has (em z j) := by
  have h := em_start d.z0
  match j with
  | 0 =>
    rw [h.1,sq]
    exact d.e.mul (((d.x.mul d.x).add (I.two.mul d.x)).add I.two)
  | 1 =>
    rw [h.2.1]
    exact d.e.mul (d.x.add I.one)
  | 2 =>
    rw [h.2.2.1]
    exact d.e
  | j+3 => exact largeEm_good d j

theorem accum_good (d : EmData zi ui Ei Ri z) (hk : ki.Has k) (n i : ℕ) :
    (accum zi ui Ei Ri ki n i).1.Has ((-k)^i / i.factorial) ∧
    (accum zi ui Ei Ri ki n i).2.Has (approxTm z k n i) := by
  induction i with
  | zero =>
    norm_num [approxTm,part_zero]
    exact ⟨I.one,momentI_good d n⟩
  | succ i ih =>
    have t := (ih.1.mul hk.neg).byNat (Nat.succ_pos i)
    have h : (-k)^(i+1) / ((i+1).factorial:ℝ) =
        (-k)^i / (i.factorial:ℝ)*(-k)/(↑(i+1:ℕ):ℝ) := by
      rw [Nat.factorial_succ,pow_succ,Nat.cast_mul]; ring
    rw [← h] at t
    rw [step_tm k _ _ d.z0]
    exact ⟨t,ih.2.add (t.mul (momentI_good d _))⟩

theorem tm_sound {cover : I} (d : EmData zi ui Ei Ri z) (hc : ki.Has k)
    (h : 3/2 ≤ z) (hb : k ∈ Icc (0:ℝ) (3/16+1/1000)) (n : ℕ)
    (test : ((accum zi ui Ei Ri ki n 36).2.expand (10^19)).fits cover = true) :
    cover.Has (tm z k n) :=
  ((accum_good d hc n 36).2.expand (approx_tm n h hb)).enlarge test

end LocalBox

#print axioms LocalBox.tf_range
#print axioms LocalBox.tf_ct
#print axioms LocalBox.tf_int
#print axioms LocalBox.tm_range
#print axioms LocalBox.phi_add
#print axioms LocalBox.tm_d
#print axioms LocalBox.tm_convex
#print axioms LocalBox.tm_slope
#print axioms LocalBox.part_zero
#print axioms LocalBox.part_succ
#print axioms LocalBox.int_part
#print axioms LocalBox.step_tm
#print axioms LocalBox.approx_tm
#print axioms LocalBox.largeEm_good
#print axioms LocalBox.momentI_good
#print axioms LocalBox.accum_good
#print axioms LocalBox.tm_sound
