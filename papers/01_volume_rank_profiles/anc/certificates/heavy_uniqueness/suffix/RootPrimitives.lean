import RootInterval

/-! Error of the logarithm-squared expansion by a differentiated
finite sum. The application stays on 0 ≤ y ≤ 1/2. -/
open Real Set MeasureTheory
namespace LocalBox
noncomputable section

theorem secantI {a b x y : ℝ} {f f' : ℝ → ℝ}
    (hd : ∀ t ∈ Icc a b, HasDerivAt f (f' t) t) (hx : x ∈ Icc a b) (hy : y ∈ Icc a b) :
    ∃ c ∈ Icc a b, f x - f y = f' c * (x-y) := by
  have step (u v : ℝ) (hu : u ∈ Icc a b) (hv : v ∈ Icc a b) (h : u < v) :
      ∃ c ∈ Icc a b, f v - f u = f' c * (v-u) := by
    have sub : Icc u v ⊆ Icc a b := Icc_subset_Icc hu.1 hv.2
    obtain ⟨c,hc,he⟩ := exists_hasDerivAt_eq_slope f f' h
      (fun t ht => (hd t (sub ht)).continuousAt.continuousWithinAt)
      (fun t ht => hd t (sub (Ioo_subset_Icc_self ht)))
    exact ⟨c,sub (Ioo_subset_Icc_self hc),((eq_div_iff (sub_ne_zero.mpr h.ne')).mp he).symm⟩
  rcases lt_trichotomy x y with h | h | h
  · obtain ⟨c,hc,he⟩ := step x y hx hy h
    exact ⟨c,hc,by linarith only [he]⟩
  · exact ⟨x,hx,by rw [h,sub_self,sub_self,mul_zero]⟩
  · exact step y x hy hx h

def hs : ℕ → ℝ
  | 0 => 0
  | n+1 => hs n + 1/((n:ℝ)+1)

def lm (n : ℕ) (x : ℝ) := ∑ i ∈ Finset.range n, x^(i+1)/((i:ℝ)+1)

def qm : ℕ → ℝ → ℝ
  | 0, _ => 0
  | n+1, x => qm n x + hs n * (x^(n+1)/((n:ℝ)+1))

theorem hs_bound (n : ℕ) : 0 ≤ hs n ∧ hs n ≤ n := by
  induction n with
  | zero => simp [hs]
  | succ n ih =>
    simp only [hs,Nat.cast_succ]
    exact ⟨add_nonneg ih.1 (by positivity),
      add_le_add ih.2 (div_le_self (by norm_num) (by simp))⟩

theorem lm_succ (n : ℕ) (x : ℝ) :
    lm (n+1) x = lm n x + x^(n+1)/((n:ℝ)+1) :=
  Finset.sum_range_succ _ _

theorem qm_deriv (n : ℕ) (x : ℝ) (hx : x < 1) :
    HasDerivAt (qm n) ((lm n x - hs n * x^n)/(1-x)) x := by
  induction n with
  | zero =>
    simpa [qm,hs,lm,show qm 0 = fun _ => 0 from rfl] using hasDerivAt_const x (0:ℝ)
  | succ n ih =>
    have d := ih.add ((((hasDerivAt_pow (n+1) x).div_const ((n:ℝ)+1)).const_mul (hs n)))
    change HasDerivAt (fun y => qm n y + hs n * (y^(n+1)/((n:ℝ)+1))) _ x
    convert d using 1
    rw [lm_succ,hs,pow_succ,Nat.cast_succ,Nat.add_sub_cancel]
    have h := sub_pos.mpr hx
    field_simp
    ring

theorem lm_err (n : ℕ) {t : ℝ} (ht : t ∈ Icc (0:ℝ) (1/2)) :
    |lm n t + log (1-t)| ≤ (1/2:ℝ)^n := by
  have h := Real.abs_log_sub_add_sum_range_le
    ((abs_of_nonneg ht.1).le.trans_lt (ht.2.trans_lt (by norm_num))) n
  rw [abs_of_nonneg ht.1] at h
  refine h.trans ?_
  calc
    _ ≤ ((1:ℝ)/2)^(n+1)/(1-1/2) := by
      have h₁ := ht.1
      have h₂ := ht.2
      gcongr
    _ = (1/2:ℝ)^n := by rw [pow_succ]; ring

theorem qm_zero (n : ℕ) : qm n 0 = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [qm,ih]

theorem qm_err (n : ℕ) {x : ℝ} (hx : x ∈ Icc (0:ℝ) (1/2)) :
    |log (1-x)^2 - 2*qm n x| ≤ (2*((n:ℝ)+1))*(1/2:ℝ)^n := by
  let f (y : ℝ) := log (1-y)^2/2 - qm n y
  let g (y : ℝ) := (hs n*y^n-(lm n y + log (1-y)))/(1-y)
  have hd (y : ℝ) (hy : y ∈ Icc (0:ℝ) (1/2)) : HasDerivAt f (g y) y := by
    have hb := hy.2.trans_lt (by norm_num : (1/2:ℝ)<1)
    have hn := sub_pos.mpr hb
    have h := (((((hasDerivAt_id' y).const_sub (1:ℝ)).log hn.ne').pow 2).div_const 2).sub
      (qm_deriv n y hb)
    change HasDerivAt (fun t => log (1-t)^2/2-qm n t) _ y
    convert h using 1
    unfold g
    norm_num
    field_simp
    ring
  have small (y : ℝ) (hy : y ∈ Icc (0:ℝ) (1/2)) :
      |g y| ≤ 2*((n:ℝ)+1)*(1/2:ℝ)^n := by
    have h := hs_bound n
    have h₁ := hy.1
    have h₂ := hy.2
    have p : |hs n*y^n| ≤ (n:ℝ)*(1/2:ℝ)^n := by
      rw [abs_mul,abs_of_nonneg h.1,abs_of_nonneg (pow_nonneg h₁ _)]
      exact mul_le_mul h.2 (pow_le_pow_left₀ h₁ h₂ n) (by positivity) (by positivity)
    unfold g
    rw [abs_div,abs_of_pos (show 0 < 1-y by linarith only [h₂])]
    calc
      _ ≤ ((n:ℝ)*(1/2:ℝ)^n+(1/2:ℝ)^n)/(1-1/2) := by
        apply div_le_div₀
        · positivity
        · exact (abs_sub _ _).trans (add_le_add p (lm_err n hy))
        · norm_num
        · linarith only [h₂]
      _ = _ := by ring
  obtain ⟨c,hc,he⟩ := secantI hd hx (show (0:ℝ) ∈ Icc (0:ℝ) (1/2) by constructor <;> norm_num)
  have h0 := qm_zero n
  have h1 : log (1-x)^2-2*qm n x = 2*(g c * x) := by
    simp only [f,sub_zero,Real.log_one,h0] at he
    linarith only [he]
  rw [h1,abs_mul,abs_mul,abs_of_nonneg hx.1,abs_of_pos (by norm_num : (0:ℝ)<2)]
  calc
    _ ≤ 2*((2*((n:ℝ)+1)*(1/2:ℝ)^n)*(1/2)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul (small c hc) hx.2 hx.1 (by positivity)) (by positivity)
    _ = _ := by ring
def yy (t : ℝ) := (1-exp (-t))/2
def ell (t : ℝ) := log (1+exp (-t))

theorem yy_bounds {t : ℝ} (h : 0 ≤ t) : yy t ∈ Icc (0:ℝ) (1/2) := by
  have ha := Real.exp_le_one_iff.mpr (neg_nonpos.mpr h)
  have hp := exp_pos (-t)
  unfold yy
  constructor <;> linarith

theorem ell_eq (t : ℝ) : ell t = log 2 + log (1-yy t) := by
  have he : 0 < 1-yy t := by
    unfold yy
    linarith only [exp_pos (-t)]
  rw [← Real.log_mul (by norm_num) he.ne']
  unfold yy ell
  congr 1
  ring

@[fun_prop] theorem conty : Continuous yy := by unfold yy; fun_prop
@[fun_prop] theorem contl : Continuous ell := by
  unfold ell
  apply Continuous.log (by fun_prop)
  intro x
  exact (by positivity : (1:ℝ) + exp (-x) ≠ 0)

def aver (r T : ℝ) (f : ℝ → ℝ) := ∫ t in (0:ℝ)..T, exp (r*t)*f t
def mom (r T : ℝ) (n k : ℕ) := aver r T (fun t => yy t^n*t^k)

theorem yy_d (n : ℕ) (t : ℝ) :
    HasDerivAt (fun u => yy u ^ n) ((n:ℝ)/2*yy t^(n-1)-(n:ℝ)*yy t^n) t := by
  have dh : HasDerivAt yy (1/2-yy t) t := by
    unfold yy
    convert (((hasDerivAt_id' t).neg.exp.const_sub 1).div_const 2) using 1
    simp only [Pi.neg_apply]
    ring
  convert dh.pow n using 1
  cases n with
  | zero => simp
  | succ n =>
    rw [Nat.add_sub_cancel,pow_succ]
    ring

theorem mom_rec (r T : ℝ) (n k : ℕ) :
    (r-n)*mom r T n k + ((n:ℝ)/2)*mom r T (n-1) k + (k:ℝ)*mom r T n (k-1) =
    exp (r*T)*(yy T)^n*T^k-0^n*0^k := by
  let p (i j : ℕ) (t : ℝ) := exp (r*t)*(yy t^i*t^j)
  have pc (i j : ℕ) : Continuous (p i j) := by unfold p; fun_prop
  let F (s : ℝ) := exp (r*s)*yy s^n*s^k
  let f (s : ℝ) := (r-n)*p n k s + ((n:ℝ)/2)*p (n-1) k s+(k:ℝ)*p n (k-1) s
  have der (t : ℝ) (_ht : t ∈ uIcc 0 T) : HasDerivAt F (f t) t := by
    convert ((((hasDerivAt_id' t).const_mul r).exp.mul (yy_d n t)).mul
      (hasDerivAt_pow k t)) using 1
    unfold f p
    simp only [Pi.mul_apply]
    ring
  have ci (a : ℝ) (i j : ℕ) : IntervalIntegrable (fun s => a*p i j s) volume 0 T :=
    (continuous_const.mul (pc i j)).intervalIntegrable _ _
  have he := intervalIntegral.integral_eq_sub_of_hasDerivAt der
    (show IntervalIntegrable f volume 0 T from
      ((ci _ n k).add (ci _ (n-1) k)).add (ci _ n (k-1)))
  unfold f at he
  rw [intervalIntegral.integral_add ((ci _ n k).add (ci _ (n-1) k)) (ci _ n (k-1)),
      intervalIntegral.integral_add (ci _ n k) (ci _ (n-1) k)] at he
  simp only [intervalIntegral.integral_const_mul] at he
  have z : yy 0 = 0 := by norm_num [yy]
  unfold F at he
  rw [z,mul_zero,Real.exp_zero,one_mul] at he
  exact he
end
end LocalBox

#print axioms LocalBox.secantI
#print axioms LocalBox.hs_bound
#print axioms LocalBox.lm_succ
#print axioms LocalBox.qm_deriv
#print axioms LocalBox.lm_err
#print axioms LocalBox.qm_zero
#print axioms LocalBox.qm_err
#print axioms LocalBox.yy_bounds
#print axioms LocalBox.ell_eq
#print axioms LocalBox.conty
#print axioms LocalBox.contl
#print axioms LocalBox.yy_d
#print axioms LocalBox.mom_rec
