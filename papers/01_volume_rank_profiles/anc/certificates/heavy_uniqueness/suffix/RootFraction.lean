import RootInterval

/-! Exponential integral by a finite continued fraction.
All moments start at z ≥ 1. A decreasing moment sequence
controls the last, uncomputed quotient in both directions. -/

open Real Set MeasureTheory Filter
open scoped Topology
namespace LocalBox
noncomputable section

def phi (n : ℕ) (t : ℝ) := t^2 * exp (-t) * (t⁻¹)^n
def em (z : ℝ) (n : ℕ) := ∫ t in Ioi z, phi n t

theorem phi_zero (z : ℝ) :
    IntegrableOn (phi 0) (Ioi z) ∧ em z 0 = exp (-z)*(z^2+2*z+2) := by
  let A (t : ℝ) := exp (-t)*(t^2+2*t+2)
  have ht : Tendsto A atTop (𝓝 0) := by
    have h := ((Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 2).add
      ((Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).const_mul 2)).add
      (Real.tendsto_exp_neg_atTop_nhds_zero.const_mul 2)
    convert h using 1
    · funext t; simp only [A,pow_one]; ring
    · simp
  have hd (t : ℝ) (_ : t ∈ Ici z) : HasDerivAt A (-(phi 0 t)) t := by
    convert (hasDerivAt_id' t).neg.exp.mul
      (((hasDerivAt_pow 2 t).add ((hasDerivAt_id' t).const_mul 2)).add_const 2) using 1
    norm_num [phi,Pi.neg_apply,Pi.add_apply]
    ring
  have hn (t : ℝ) (_ : t ∈ Ioi z) : -phi 0 t ≤ 0 := by
    apply neg_nonpos.mpr
    unfold phi; rw [pow_zero]; positivity
  have hi := (integrableOn_Ioi_deriv_of_nonpos' hd hn ht).neg
  have he := integral_Ioi_of_hasDerivAt_of_nonpos' hd hn ht
  simp only [integral_neg,zero_sub,neg_inj] at he
  exact ⟨by simpa only [Pi.neg_def,neg_neg] using hi,he⟩

variable {x z : ℝ}

theorem phi_pos (n : ℕ) (hx : 0 < x) : 0 < phi n x := by unfold phi; positivity

theorem phi_mono (n : ℕ) (hx : 1 ≤ x) : phi n x ≤ phi 0 x := by
  have hn : 0 < x := by linarith
  unfold phi
  rw [pow_zero]
  exact mul_le_mul_of_nonneg_left (pow_le_one₀ (by positivity) (inv_le_one_of_one_le₀ hx))
    (by positivity)

theorem phi_ct (n : ℕ) (hx : 0 < x) : ContinuousAt (phi n) x := by
  unfold phi
  have hx' := hx.ne'
  fun_prop

theorem intPhi (n : ℕ) (hz : 1 ≤ z) : IntegrableOn (phi n) (Ioi z) := by
  refine (phi_zero z).1.integrable.mono' ?_ ?_
  · exact (show ContinuousOn (phi n) (Ioi z) from fun x h =>
      (phi_ct n ((zero_lt_one.trans_le hz).trans h)).continuousWithinAt).aestronglyMeasurable
      measurableSet_Ioi
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have hp := hz.trans (mem_Ioi.mp ht).le
    rw [Real.norm_eq_abs,abs_of_pos (phi_pos n (zero_lt_one.trans_le hp))]
    exact phi_mono n hp

theorem phi_rec_d (n : ℕ) (hx : 0 < x) :
    HasDerivAt (phi n) ((2-(n:ℝ))*phi (n+1) x-phi n x) x := by
  have h : HasDerivAt (fun t => (t⁻¹)^n) (-(n:ℝ)*(x⁻¹)^(n+1)) x := by
    convert (hasDerivAt_inv hx.ne').pow n using 1
    cases n with
    | zero => simp
    | succ n =>
      rw [Nat.add_sub_cancel,← inv_pow,show n+1+1=n+2 from rfl,pow_add]
      ring
  convert (((hasDerivAt_pow 2 x).mul (hasDerivAt_id' x).neg.exp).mul h) using 1
  · rfl
  norm_num [Pi.mul_apply,Pi.neg_apply,phi,pow_succ]
  field_simp
  ring

theorem phi_rec (n : ℕ) (hz : 1 ≤ z) :
    em z n = phi n z+(2-(n:ℝ))*em z (n+1) := by
  have ht : Tendsto (phi n) atTop (𝓝 0) := by
    have h := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 2).mul
      (tendsto_inv_atTop_zero.pow n)
    rw [zero_mul] at h
    exact h
  have hi := (intPhi (n+1) hz).const_mul (2-(n:ℝ))
  have hd := integral_Ioi_of_hasDerivAt_of_tendsto' (a := z)
    (fun x hx => phi_rec_d n ((zero_lt_one.trans_le hz).trans_le hx))
    (hi.sub (intPhi n hz)) ht
  simp only [integral_sub hi (intPhi n hz),integral_const_mul,zero_sub] at hd
  unfold em
  linarith only [hd]

theorem em_start (hz : 1 ≤ z) :
    em z 0 = exp (-z)*(z^2+2*z+2) ∧ em z 1 = exp (-z)*(z+1) ∧
    em z 2 = exp (-z) ∧ em z 3 = ∫ t in Ioi z, exp (-t)*t⁻¹ := by
  have hp := zero_lt_one.trans_le hz
  have e₂ := phi_rec 2 hz
  norm_num [phi] at e₂
  have a : em z 2 = exp (-z) := by rw [e₂]; field_simp
  have e₁ := phi_rec 1 hz
  norm_num [phi,a] at e₁
  refine ⟨(phi_zero z).2,?_,a,?_⟩
  · rw [e₁]; field_simp
  · unfold em
    apply setIntegral_congr_fun measurableSet_Ioi
    intro t th
    have h := hp.trans (mem_Ioi.mp th)
    unfold phi
    field_simp


def xi (z t : ℝ) := 1-z*t⁻¹
def gl (z : ℝ) (n : ℕ) (t : ℝ) := exp (-t)*(xi z t)^n
def gr (z : ℝ) (n : ℕ) (t : ℝ) := gl z n t * t⁻¹
def Gm (z : ℝ) (n : ℕ) := ∫ t in Ioi z, gl z n t
def Fr (z : ℝ) (n : ℕ) := ∫ t in Ioi z, gr z n t

theorem xi_bounds (hz : 1 ≤ z) (hx : z ≤ x) : xi z x ∈ Icc (0:ℝ) 1 := by
  have hp := zero_lt_one.trans_le hz
  have hp' := hp.trans_le hx
  unfold xi
  rw [← div_eq_mul_inv]
  exact ⟨sub_nonneg.mpr ((div_le_one hp').mpr hx),sub_le_self _ (by positivity)⟩

theorem int_gl (n : ℕ) (hz : 1 ≤ z) : IntegrableOn (gl z n) (Ioi z) := by
  have hp := zero_lt_one.trans_le hz
  refine (intPhi 2 hz).integrable.mono' ?_ ?_
  · have hc : ContinuousOn (gl z n) (Ioi z) := by
      intro t ht
      have h := hp.trans (mem_Ioi.mp ht)
      apply ContinuousAt.continuousWithinAt
      unfold gl xi; have h' := h.ne'; fun_prop
    exact hc.aestronglyMeasurable measurableSet_Ioi
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have h := hp.trans (mem_Ioi.mp ht)
    have hq := xi_bounds hz (mem_Ioi.mp ht).le
    have ha := hq.1
    have hb : phi 2 t = exp (-t) := by unfold phi; field_simp
    rw [Real.norm_eq_abs,gl,hb,abs_of_nonneg (by positivity)]
    exact mul_le_of_le_one_right (exp_pos _).le (pow_le_one₀ hq.1 hq.2)

theorem int_gr (n : ℕ) (hz : 1 ≤ z) : IntegrableOn (gr z n) (Ioi z) := by
  have hp := zero_lt_one.trans_le hz
  refine (int_gl n hz).integrable.mono' ?_ ?_
  · have hc : ContinuousOn (gr z n) (Ioi z) := by
      intro t ht
      have h := hp.trans (mem_Ioi.mp ht)
      apply ContinuousAt.continuousWithinAt
      unfold gr gl xi; have h' := h.ne'; fun_prop
    exact hc.aestronglyMeasurable measurableSet_Ioi
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have h := hz.trans (mem_Ioi.mp ht).le
    have hp' := zero_lt_one.trans_le h
    have ha := (xi_bounds hz (mem_Ioi.mp ht).le).1
    have hv : 0 ≤ gl z n t := by unfold gl; positivity
    rw [Real.norm_eq_abs,gr,abs_of_nonneg (by positivity)]
    exact mul_le_of_le_one_right hv (inv_le_one_of_one_le₀ h)

theorem gl_d (z : ℝ) (n : ℕ) (hx : 0 < x) :
    HasDerivAt (gl z (n+1)) (((n:ℝ)+1)*(gr z n x-gr z (n+1) x)-gl z (n+1) x) x := by
  have hh := ((hasDerivAt_inv hx.ne').const_mul z).const_sub 1
  have hh' : HasDerivAt (xi z) (z*(x⁻¹)^2) x := by
    convert hh using 1
    · rfl
    rw [inv_pow]; ring
  convert ((hasDerivAt_id' x).neg.exp.mul (hh'.pow (n+1))) using 1
  · rfl
  simp only [Pi.neg_apply,gr,gl,Nat.cast_succ,Nat.add_sub_cancel,Pi.pow_apply,pow_succ]
  unfold xi
  ring

theorem glstep (n : ℕ) (hz : 1 ≤ z) :
    Gm z (n+1) = ((n:ℝ)+1)*(Fr z n-Fr z (n+1)) := by
  have hp := zero_lt_one.trans_le hz
  have hn : Tendsto (gl z (n+1)) atTop (𝓝 0) := by
    have h := Real.tendsto_exp_neg_atTop_nhds_zero.mul
      ((tendsto_const_nhds (x := (1:ℝ))).sub (tendsto_inv_atTop_zero.const_mul z) |>.pow (n+1))
    rw [zero_mul] at h
    exact h
  have hi : IntegrableOn (fun x => ((n:ℝ)+1)*(gr z n x-gr z (n+1) x)) (Ioi z) :=
    ((int_gr n hz).sub (int_gr (n+1) hz)).const_mul ((n:ℝ)+1)
  have hd := integral_Ioi_of_hasDerivAt_of_tendsto' (a := z)
    (fun x hx => gl_d z n (hp.trans_le hx)) (hi.sub (int_gl (n+1) hz)) hn
  have hb : gl z (n+1) z = 0 := by simp [gl,xi,hp.ne']
  rw [integral_sub hi (int_gl (n+1) hz),integral_const_mul,
    integral_sub (int_gr n hz) (int_gr (n+1) hz),hb,sub_zero] at hd
  exact (sub_eq_zero.mp hd).symm

theorem glsub (n : ℕ) (hz : 1 ≤ z) :
    Gm z n-Gm z (n+1) = z * Fr z n := by
  unfold Gm Fr
  rw [← integral_sub (int_gl n hz) (int_gl (n+1) hz),← integral_const_mul]
  apply setIntegral_congr_fun measurableSet_Ioi
  intro t _
  simp only [gr,gl,pow_succ,xi]
  ring

theorem frrec (n : ℕ) (hz : 1 ≤ z) :
    ((n:ℝ)+1)*Fr z n = (2*(n:ℝ)+3+z)*Fr z (n+1)-((n:ℝ)+2)*Fr z (n+2) := by
  have h := glsub (n+1) hz
  rw [glstep n hz,glstep (n+1) hz,Nat.cast_succ] at h
  linarith only [h]

theorem frbase (hz : 1 ≤ z) :
    em z 3 = Fr z 0 ∧ exp (-z) = (1+z)*Fr z 0-Fr z 1 := by
  have h := glsub 0 hz
  have hg : Gm z 0 = exp (-z) := by
    rw [← (em_start hz).2.2.1]
    apply setIntegral_congr_fun measurableSet_Ioi
    intro t ht
    have h' := (zero_lt_one.trans_le hz).trans (mem_Ioi.mp ht)
    unfold gl phi
    rw [pow_zero]
    field_simp
  rw [hg,glstep 0 hz,Nat.cast_zero] at h
  refine ⟨?_,by linarith only [h]⟩
  rw [(em_start hz).2.2.2]
  simp only [Fr,gr,gl,pow_zero,mul_one]

theorem frpair (n : ℕ) (hz : 1 ≤ z) :
    0 ≤ Fr z (n+1) ∧ Fr z (n+1) ≤ Fr z n := by
  constructor
  · apply setIntegral_nonneg measurableSet_Ioi
    intro t ht
    have h := hz.trans (mem_Ioi.mp ht).le
    have hp := zero_lt_one.trans_le h
    have ha := (xi_bounds hz (mem_Ioi.mp ht).le).1
    unfold gr gl
    positivity
  · apply setIntegral_mono_on (int_gr (n+1) hz) (int_gr n hz) measurableSet_Ioi
    intro t ht
    have h' := hz.trans (mem_Ioi.mp ht).le
    have hp := zero_lt_one.trans_le h'
    have h := xi_bounds hz (mem_Ioi.mp ht).le
    have ha := h.1
    simp only [gr,gl,pow_succ]
    gcongr
    exact mul_le_of_le_one_right (by positivity) h.2

theorem fr_pos (n : ℕ) (hz : 1 ≤ z) : 0 < Fr z n := by
  induction n with
  | zero =>
    have h := (frbase hz).2
    have h₁ := (frpair 0 hz).1
    by_contra! h₂
    have ht := mul_nonpos_of_nonneg_of_nonpos (by linarith only [hz] : 0 ≤ 1+z) h₂
    linarith only [h,h₁,ht,exp_pos (-z)]
  | succ n ih =>
    have h₁ := (frpair (n+1) hz).1
    by_contra! hh
    have hl := mul_nonpos_of_nonneg_of_nonpos
      (by linarith only [hz,Nat.cast_nonneg (α:=ℝ) n] : 0 ≤ 2*(n:ℝ)+3+z) hh
    have hr := mul_nonneg (show 0 ≤ (n:ℝ)+2 by positivity) h₁
    have hp := mul_pos (show 0 < (n:ℝ)+1 by positivity) ih
    rw [frrec n hz] at hp
    linarith only [hp,hl,hr]

def ratioF (z : ℝ) (n : ℕ) := Fr z (n+1)/Fr z n

theorem ratio_bounds (hz : 1 ≤ z) (n : ℕ) : ratioF z n ∈ Icc (0:ℝ) 1 :=
  ⟨div_nonneg (frpair n hz).1 (fr_pos n hz).le,(div_le_one (fr_pos n hz)).mpr (frpair n hz).2⟩

theorem ratio_rec (hz : 1 ≤ z) (n : ℕ) :
    ratioF z n = (n+1:ℝ)/(2*(n:ℝ)+3+z-((n:ℝ)+2)*ratioF z (n+1)) := by
  have h₀ := fr_pos n hz
  have h₁ := fr_pos (n+1) hz
  have h₂ := (ratio_bounds hz (n+1)).2
  have ht := mul_le_mul_of_nonneg_left h₂ (show 0 ≤ (n:ℝ)+2 by positivity)
  have hn : 0 ≤ (n:ℝ) := by positivity
  have hd : 0 < 2*(n:ℝ)+3+z-((n:ℝ)+2)*ratioF z (n+1) := by linarith only [ht,hz,hn]
  rw [eq_div_iff hd.ne']
  unfold ratioF
  field_simp
  linarith only [frrec n hz]

theorem em_ratio (hz : 1 ≤ z) : em z 3 = exp (-z)/(1+z-ratioF z 0) := by
  have h := (ratio_bounds hz 0).2
  change ratioF z 0 ≤ 1 at h
  have hp := fr_pos 0 hz
  have h₁ := (frbase hz).2
  rw [eq_div_iff (by linarith only [h,hz] : 1+z-ratioF z 0 ≠ 0),(frbase hz).1]
  unfold ratioF
  field_simp
  linarith only [h₁]

end
variable {z : ℝ}

def cfSeed : I := ⟨0,grid⟩
def cfAt (a : I) : ℕ → ℕ → I × Bool
  | 0, _ => (cfSeed,true)
  | k+1, n =>
    let v := cfAt a k (n+1)
    let d := I.nat (2*n+3)+a-I.nat (n+2)*v.1
    (I.nat (n+1)/d,v.2 && d.guard)

def cf3 (a e : I) (k : ℕ) : I × Bool :=
  let v := cfAt a k 0
  let d := I.num 1+a-v.1
  (e/d,v.2 && d.guard)

theorem cf_ok {a : I} (ha : a.Has z) (hz : 1 ≤ z) (k n : ℕ)
    (hk : (cfAt a k n).2 = true) : (cfAt a k n).1.Has (ratioF z n) := by
  induction k generalizing n with
  | zero =>
    have h := ratio_bounds hz n
    have p : decode 0 = 0 := by simp [decode]
    have q : decode grid = 1 := div_self une
    exact ⟨p.le.trans h.1,h.2.trans q.ge⟩
  | succ k ih =>
    have ht : (cfAt a k (n+1)).2 = true ∧
        (I.nat (2*n+3)+a-I.nat (n+2)*(cfAt a k (n+1)).1).guard = true :=
      Bool.and_eq_true_iff.mp hk
    have h := (I.nat_has (n+1)).div
      (((I.nat_has (2*n+3)).add ha).sub ((I.nat_has (n+2)).mul (ih (n+1) ht.1))) ht.2
    rw [ratio_rec hz n]
    push_cast at h
    exact h

theorem cf_sound {a e : I} (ha : a.Has z) (he : e.Has (exp (-z))) (hz : 1 ≤ z) (k : ℕ)
    (hk : (cf3 a e k).2 = true) : (cf3 a e k).1.Has (em z 3) := by
  have h : (cfAt a k 0).2 = true ∧ (I.num 1+a-(cfAt a k 0).1).guard = true :=
    Bool.and_eq_true_iff.mp hk
  rw [em_ratio hz]
  exact he.div ((I.one.add ha).sub (cf_ok ha hz k 0 h.1)) h.2

end LocalBox

#print axioms LocalBox.phi_zero
#print axioms LocalBox.phi_pos
#print axioms LocalBox.phi_mono
#print axioms LocalBox.phi_ct
#print axioms LocalBox.intPhi
#print axioms LocalBox.phi_rec_d
#print axioms LocalBox.phi_rec
#print axioms LocalBox.em_start
#print axioms LocalBox.xi_bounds
#print axioms LocalBox.int_gl
#print axioms LocalBox.int_gr
#print axioms LocalBox.gl_d
#print axioms LocalBox.glstep
#print axioms LocalBox.glsub
#print axioms LocalBox.frrec
#print axioms LocalBox.frbase
#print axioms LocalBox.frpair
#print axioms LocalBox.fr_pos
#print axioms LocalBox.ratio_bounds
#print axioms LocalBox.ratio_rec
#print axioms LocalBox.em_ratio
#print axioms LocalBox.cf_ok
#print axioms LocalBox.cf_sound
