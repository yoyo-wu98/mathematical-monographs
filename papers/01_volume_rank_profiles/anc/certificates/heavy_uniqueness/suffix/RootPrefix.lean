import RootPrimitives
open Real Set MeasureTheory
namespace LocalBox
noncomputable section

def fA (n : ℕ) (t : ℝ) := log 2-lm n (yy t)
def fB (n : ℕ) (t : ℝ) := log 2^2+2*(qm n (yy t)-log 2*lm n (yy t))

@[fun_prop] theorem ca (n : ℕ) : Continuous (fA n) := by
  unfold fA lm
  fun_prop
@[fun_prop] theorem cq (n : ℕ) : Continuous (qm n) := by
  induction n with
  | zero => exact continuous_const
  | succ n ih =>
    change Continuous (fun x => qm n x + hs n * (x^(n+1)/((n:ℝ)+1)))
    fun_prop
@[fun_prop] theorem cb (n : ℕ) : Continuous (fB n) := by
  unfold fB lm
  fun_prop

theorem app (n : ℕ) {t : ℝ} (ht : 0 ≤ t) :
    |ell t-fA n t| ≤ (1/2:ℝ)^n ∧
    |ell t^2-fB n t| ≤ 2*((n:ℝ)+2)*(1/2:ℝ)^n := by
  have hy := yy_bounds ht
  have hp : |log 2| ≤ 1 := by
    have h := Real.log_le_sub_one_of_pos (by norm_num : (0:ℝ)<2)
    have hb := Real.log_nonneg (by norm_num : (1:ℝ)≤2)
    rw [abs_of_nonneg hb]; linarith
  rw [ell_eq]
  constructor
  · unfold fA
    rw [show log 2 + log (1-yy t)-(log 2-lm n (yy t)) =
        lm n (yy t)+log (1-yy t) by ring]
    exact lm_err n hy
  · have H := (mul_le_mul (show |2*log 2| ≤ 2*1 by
         rw [abs_mul,abs_of_nonneg (by norm_num : (0:ℝ)≤2)]
         exact mul_le_mul_of_nonneg_left hp (by norm_num))
       (lm_err n hy) (abs_nonneg _) (by positivity))
    rw [← abs_mul] at H
    unfold fB
    calc
      _ = |(log (1-yy t)^2-2*qm n (yy t))+ (2*log 2)*(lm n (yy t)+log (1-yy t))| := by congr 1; ring
      _ ≤ _ := ((abs_add_le _ _).trans (add_le_add (qm_err n hy) H)).trans_eq (by ring)

theorem av_shift (r T c : ℝ) {f v : ℝ → ℝ}
    (cf : Continuous f) (cv : Continuous v) :
    aver r T (fun t => f t + c*v t) = aver r T f + c*aver r T v := by
  have h1 : (fun t => exp (r*t)*(f t+c*v t)) =
      (fun t => exp (r*t)*f t + c*(exp (r*t)*v t)) := by funext t; ring
  unfold aver; rw [h1,intervalIntegral.integral_add,intervalIntegral.integral_const_mul]
  all_goals apply Continuous.intervalIntegrable; fun_prop

theorem av_scale (r T c : ℝ) (v : ℝ → ℝ) :
    aver r T (fun t => c*v t) = c*aver r T v := by
  have h1 : (fun t => exp (r*t)*(c*v t)) =
      (fun t => c*(exp (r*t)*v t)) := by funext t; ring
  unfold aver; rw [h1,intervalIntegral.integral_const_mul]

def lgM (r T : ℝ) := aver r T ell
def lgN (r T : ℝ) := aver r T (fun t => t*ell t)
def lgQ (r T : ℝ) := aver r T (fun t => ell t^2)

def apM (r T : ℝ) (n : ℕ) := aver r T (fA n)
def apN (r T : ℝ) (n : ℕ) := aver r T (fun t => t*fA n t)
def apQ (r T : ℝ) (n : ℕ) := aver r T (fB n)

theorem ap_rec (r T : ℝ) (n : ℕ) :
    apM r T (n+1) = apM r T n-mom r T (n+1) 0/((n:ℝ)+1) ∧
    apN r T (n+1) = apN r T n-mom r T (n+1) 1/((n:ℝ)+1) ∧
    apQ r T (n+1) = apQ r T n+2*(hs n-log 2)*(mom r T (n+1) 0/((n:ℝ)+1)) := by
  have e₀ : fA (n+1) = (fun t => fA n t + (-(1:ℝ)/(n+1))*(yy t^(n+1)*t^0)) := by
    funext t; unfold fA; rw [lm_succ]; ring
  have e₁ : (fun t => t*fA (n+1) t) =
      (fun t => t*fA n t + (-(1:ℝ)/(n+1))*(yy t^(n+1)*t^1)) := by
    funext t; rw [e₀]; ring
  have e₂ : fB (n+1) = (fun t => fB n t + (2*(hs n-log 2)/(n+1))*(yy t^(n+1)*t^0)) := by
    funext t; unfold fB; rw [lm_succ,qm]; ring
  unfold apM apN apQ mom
  rw [e₁,e₀,e₂,av_shift _ _ _ (ca n) (by fun_prop),
      av_shift _ _ _ (by fun_prop) (by fun_prop),
      av_shift _ _ _ (cb n) (by fun_prop)]
  refine ⟨?_,?_,?_⟩ <;> ring

theorem ap_base (r T : ℝ) :
    apM r T 0 = log 2 * mom r T 0 0 ∧
    apN r T 0 = log 2 * mom r T 0 1 ∧
    apQ r T 0 = log 2^2 * mom r T 0 0 := by
  unfold apM apN apQ mom
  rw [← av_scale,← av_scale,← av_scale]
  have e₀ : fA 0 = fun _ => log 2 := by funext t; simp [fA,lm]
  have e₁ : fB 0 = fun _ => log 2^2 := by funext t; simp [fB,lm,qm]
  rw [e₀,e₁]
  simp [mul_comm]

theorem simpleMom (T r : ℝ) (hr : r ≠ 0) :
    mom r T 0 0 = (exp (r*T)-1)/r ∧
    mom r T 0 1 = (exp (r*T)*T-mom r T 0 0)/r ∧
    mom r T 0 2 = (exp (r*T)*T^2-2*mom r T 0 1)/r := by
  have a := mom_rec r T 0 0
  have b := mom_rec r T 0 1
  have c := mom_rec r T 0 2
  norm_num at a b c
  refine ⟨?_,?_,?_⟩ <;> rw [eq_div_iff hr] <;> linarith only [a,b,c]

theorem next_mom (T r : ℝ) (n : ℕ) (hr : r-(↑(n+1:ℕ):ℝ) ≠ 0) :
    mom r T (n+1) 0 =
      (exp (r*T)*yy T^(n+1) - (↑(n+1:ℕ):ℝ)*mom r T n 0 /2)/(r-↑(n+1:ℕ)) ∧
    mom r T (n+1) 1 =
      (exp (r*T)*yy T^(n+1)*T - (↑(n+1:ℕ):ℝ)*mom r T n 1 /2 -
        mom r T (n+1) 0)/(r-↑(n+1:ℕ)) := by
  have h₀ := mom_rec r T (n+1) 0
  have h₁ := mom_rec r T (n+1) 1
  simp only [Nat.add_sub_cancel,zero_pow (Nat.succ_ne_zero _),zero_mul,
    pow_zero,pow_one,mul_one,Nat.cast_zero,Nat.cast_one,one_mul,sub_zero] at h₀ h₁
  constructor <;> rw [eq_div_iff hr] <;> linarith only [h₀,h₁]

theorem exp8 {x : ℝ} (h : x ≤ 8) : exp x ≤ 10000 := by
  have p : exp 1 ≤ 3 := by
    have ht := Real.exp_bound' (x := 1) (by norm_num) (by norm_num) (n := 4) (by decide)
    norm_num [Finset.sum_range_succ,Nat.factorial] at ht
    linarith
  refine le_trans (Real.exp_le_exp.mpr h) ?_
  rw [show (8:ℝ)=(↑(8:ℕ):ℝ)*1 by norm_num,Real.exp_natCast_mul]
  exact (pow_le_pow_left₀ (exp_pos _).le p 8).trans (by norm_num : (3:ℝ)^8 ≤ 10000)

theorem avErr {r T : ℝ} (ht : 0 ≤ T) (ht' : T ≤ 6) (hr : r ≤ 4/3)
    {f g : ℝ → ℝ} (cf : Continuous f) (cg : Continuous g)
    (h : ∀ t ∈ Icc (0:ℝ) 6, |f t-g t| ≤ 500*(1/2:ℝ)^216) :
    |aver r T f-aver r T g| ≤ decode (10^24) := by
  let B := 10000*(500*(1/2:ℝ)^216)
  have ci {u : ℝ → ℝ} (hc : Continuous u) :
      IntervalIntegrable (fun t => exp (r*t)*u t) volume 0 T := by
    apply Continuous.intervalIntegrable
    fun_prop
  unfold aver
  rw [← intervalIntegral.integral_sub (ci cf) (ci cg), ← Real.norm_eq_abs]
  have hp (t : ℝ) (hts : t ∈ uIoc 0 T) :
      ‖exp (r*t)*f t-exp (r*t)*g t‖ ≤ B := by
    rw [uIoc_of_le ht] at hts
    have tt : t ∈ Icc (0:ℝ) 6 := ⟨hts.1.le,hts.2.trans ht'⟩
    rw [← mul_sub,Real.norm_eq_abs,abs_mul,abs_of_pos (exp_pos _)]
    have hv : r*t ≤ 8 :=
      (mul_le_mul_of_nonneg_right hr tt.1).trans (by linarith only [tt.2])
    exact mul_le_mul (exp8 hv) (h t tt) (abs_nonneg _) (by norm_num)
  refine (intervalIntegral.norm_integral_le_of_norm_le_const hp).trans ?_
  rw [sub_zero,abs_of_nonneg ht]
  refine (mul_le_mul_of_nonneg_left ht' (by unfold B; positivity)).trans ?_
  norm_num [B,decode,unitR,grid]

theorem avErr_all {r T : ℝ} (ht : 0 ≤ T) (ht' : T ≤ 6) (hr : r ≤ 4/3) :
    |lgM r T-apM r T 216| ≤ decode (10^24) ∧
    |lgN r T-apN r T 216| ≤ decode (10^24) ∧
    |lgQ r T-apQ r T 216| ≤ decode (10^24) := by
  refine ⟨avErr ht ht' hr contl (ca _) ?_,avErr ht ht' hr (by fun_prop)
    (by fun_prop) ?_,avErr ht ht' hr (by fun_prop) (cb _) ?_⟩
  · intro t h
    exact (app 216 h.1).1.trans (by norm_num)
  · intro t h
    rw [← mul_sub,abs_mul,abs_of_nonneg h.1]
    exact (mul_le_mul h.2 (app 216 h.1).1 (abs_nonneg _) (by norm_num)).trans (by norm_num)
  · intro t h
    exact (app 216 h.1).2.trans (by norm_num)

end

structure Prefix where
  e : I
  u : I
  v : I
  f : I
  g : I
  q : I
  h : I
  ok : Bool

def pr0 (r t e l : I) : Prefix :=
  let u := (e-I.num 1)/r
  let v := (e*t-u)/r
  ⟨e,u,v,l*u,l*v,l*l*u,I.num 0,r.guard⟩

def prStep (r t y l : I) (i : ℕ) (p : Prefix) : Prefix :=
  let a := I.nat (i+1)
  let z := p.e*y
  let b := r-a
  let u := (z-(a*p.u).byNat 2)/b
  let v := (z*t-(a*p.v).byNat 2-u)/b
  let w := u.byNat (i+1)
  ⟨z,u,v,p.f-w,p.g-v.byNat (i+1),p.q+I.num 2*(p.h-l)*w,
    p.h+(I.num 1).byNat (i+1),p.ok && b.guard⟩

def prSum (r t e y l : I) : ℕ → Prefix
  | 0 => pr0 r t e l
  | n+1 => prStep r t y l n (prSum r t e y l n)

structure Prefix.Good (p : Prefix) (r T : ℝ) (i : ℕ) : Prop where
  e : p.e.Has (exp (r*T)*yy T^i)
  u : p.u.Has (mom r T i 0)
  v : p.v.Has (mom r T i 1)
  f : p.f.Has (apM r T i)
  g : p.g.Has (apN r T i)
  q : p.q.Has (apQ r T i)
  h : p.h.Has (hs i)

variable {ri ti ei yi li : I} {r T : ℝ}

theorem pr0_good (hr : ri.Has r) (ht : ti.Has T)
    (he : ei.Has (exp (r*T))) (hl : li.Has (log 2))
    (hok : (pr0 ri ti ei li).ok = true) :
    (pr0 ri ti ei li).Good r T 0 := by
  have hz : ri.guard = true := hok
  have h := simpleMom T r (hr.nonzero hz)
  have a := ap_base r T
  have hu := (he.sub I.one).div hr hz
  rw [← h.1] at hu
  have hv := ((he.mul ht).sub hu).div hr hz
  rw [← h.2.1] at hv
  constructor
  · rw [pow_zero,mul_one]; exact he
  · exact hu
  · exact hv
  · rw [a.1]; exact hl.mul hu
  · rw [a.2.1]; exact hl.mul hv
  · rw [a.2.2,sq]; exact (hl.mul hl).mul hu
  · exact I.zero

theorem along {i : ℕ} {p : Prefix} (hr : ri.Has r) (ht : ti.Has T)
    (hy : yi.Has (yy T)) (hl : li.Has (log 2)) (h : p.Good r T i)
    (hz : (ri-I.nat (i+1)).guard = true) :
    (prStep ri ti yi li i p).Good r T (i+1) := by
  have hn := I.nat_has (i+1)
  have hb := hr.sub hn
  have h₂ := next_mom T r i (hb.nonzero hz)
  have he := h.e.mul hy
  rw [mul_assoc,← pow_succ] at he
  have hu := (hn.mul h.u).byNat (by decide : 0 < 2)
  have hv := (hn.mul h.v).byNat (by decide : 0 < 2)
  norm_num only [Nat.cast_ofNat] at hu hv
  have un := (he.sub hu).div hb hz
  rw [← h₂.1] at un
  have vn := (((he.mul ht).sub hv).sub un).div hb hz
  rw [← h₂.2] at vn
  have ap := ap_rec r T i
  have p₁ := un.byNat (Nat.succ_pos i)
  have p₂ := vn.byNat (Nat.succ_pos i)
  have p₃ := I.one.byNat (Nat.succ_pos i)
  rw [Nat.cast_succ] at p₁ p₂ p₃
  constructor
  · exact he
  · exact un
  · exact vn
  · rw [ap.1]; exact h.f.sub p₁
  · rw [ap.2.1]; exact h.g.sub p₂
  · rw [ap.2.2]
    exact h.q.add ((I.two.mul (h.h.sub hl)).mul p₁)
  · rw [hs]; exact h.h.add p₃

theorem prSum_good (hr : ri.Has r) (ht : ti.Has T)
    (he : ei.Has (exp (r*T))) (hy : yi.Has (yy T)) (hl : li.Has (log 2))
    (n : ℕ) (hok : (prSum ri ti ei yi li n).ok = true) :
    (prSum ri ti ei yi li n).Good r T n := by
  induction n with
  | zero => exact pr0_good hr ht he hl hok
  | succ n ih =>
    have hh : (prSum ri ti ei yi li n).ok = true ∧ (ri-I.nat (n+1)).guard = true :=
      Bool.and_eq_true_iff.mp hok
    exact along hr ht hy hl (ih hh.1) hh.2

structure Cover3 where
  f : I
  g : I
  q : I
  deriving Repr

def Prefix.check (p : Prefix) (c : Cover3) : Bool :=
  p.ok && (p.f.expand (10^24)).fits c.f &&
    (p.g.expand (10^24)).fits c.g && (p.q.expand (10^24)).fits c.q

structure Cover3.Sound (c : Cover3) (r T : ℝ) : Prop where
  f : c.f.Has (lgM r T)
  g : c.g.Has (lgN r T)
  q : c.q.Has (lgQ r T)

theorem Prefix.sound {c : Cover3}
    (hr : ri.Has r) (ht : ti.Has T) (he : ei.Has (exp (r*T))) (hy : yi.Has (yy T))
    (hl : li.Has (log 2)) (ht₀ : 0 ≤ T) (ht₁ : T ≤ 6) (hr₁ : r ≤ 4/3)
    (hc : (prSum ri ti ei yi li 216).check c = true) : c.Sound r T := by
  simp only [Prefix.check,Bool.and_eq_true] at hc
  have H := prSum_good hr ht he hy hl 216 hc.1.1.1
  have err := avErr_all ht₀ ht₁ hr₁
  exact ⟨(H.f.expand err.1).enlarge hc.1.1.2,(H.g.expand err.2.1).enlarge hc.1.2,
    (H.q.expand err.2.2).enlarge hc.2⟩

end LocalBox

#print axioms LocalBox.ca
#print axioms LocalBox.cq
#print axioms LocalBox.cb
#print axioms LocalBox.app
#print axioms LocalBox.av_shift
#print axioms LocalBox.av_scale
#print axioms LocalBox.ap_rec
#print axioms LocalBox.ap_base
#print axioms LocalBox.simpleMom
#print axioms LocalBox.next_mom
#print axioms LocalBox.exp8
#print axioms LocalBox.avErr
#print axioms LocalBox.avErr_all
#print axioms LocalBox.pr0_good
#print axioms LocalBox.along
#print axioms LocalBox.prSum_good
#print axioms LocalBox.Prefix.sound
