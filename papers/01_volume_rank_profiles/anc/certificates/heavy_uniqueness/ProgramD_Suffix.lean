import Mathlib.Analysis.Convex.Continuous
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.SpecificFunctions.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp

/-!
A five-row certificate for a heavy lower boundary, dimension 1, b = 23/20.
Read `Five` and `five_to_global` at the end for the input and output.
The numerical isolation of a root of the five equations is separate.
`global_metric` and `global_unique` apply more generally.

Notation: t is layer time, B = 1 - 1/b, q² is the multiplier, f is the
centered reference log radius. An unnormalized tail variance includes
the tail mass. In particular V w U 0 is an ordinary variance for normalized w.
No moment of the sampled spatial coordinate is assumed.
-/
noncomputable section
open Real MeasureTheory Filter Set
open scoped Topology
namespace SuffixBound


/- Scalar lower bound, with the exponential Taylor remainders extended at zero. -/
def T₂ (x : ℝ) := ∫ t in (0:ℝ)..1, (1-t)*exp (t*x)
def T₁ (x : ℝ) := ∫ t in (0:ℝ)..1, (1/2:ℝ)*exp (t*x/2)

theorem Taylor2 (x : ℝ) : x^2 * T₂ x = exp x-1-x := by
  have h (t : ℝ) :
      HasDerivAt (fun s : ℝ => (1+x*(1-s))*exp (s*x)) (x^2*((1-t)*exp (t*x))) t := by
    convert (((((hasDerivAt_id' t).const_sub 1).const_mul x).const_add 1).mul
      ((hasDerivAt_id' t).mul_const x).exp) using 1
    ring
  unfold T₂
  rw [← intervalIntegral.integral_const_mul,intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => h t) ((by fun_prop : Continuous _).intervalIntegrable _ _)]
  simp
  ring

theorem Taylor1 (x : ℝ) : x * T₁ x = exp (x/2)-1 := by
  have h (t : ℝ) : HasDerivAt (fun s : ℝ => exp (s*x/2)) (x*((1/2)*exp (t*x/2))) t := by
    convert (((hasDerivAt_id' t).mul_const x).div_const 2).exp using 1
    ring
  unfold T₁
  rw [← intervalIntegral.integral_const_mul,intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t _ => h t) ((by fun_prop : Continuous _).intervalIntegrable _ _)]
  simp

theorem T₂_mono : Monotone T₂ := by
  intro x y hxy
  exact intervalIntegral.integral_mono_on (by norm_num : (0:ℝ) ≤ 1)
    ((by fun_prop : Continuous (fun t : ℝ => (1-t)*exp (t*x))).intervalIntegrable _ _)
    ((by fun_prop : Continuous (fun t : ℝ => (1-t)*exp (t*y))).intervalIntegrable _ _)
    (fun t ht => mul_le_mul_of_nonneg_left (exp_le_exp.mpr
      (mul_le_mul_of_nonneg_left hxy ht.1)) (sub_nonneg.mpr ht.2))

theorem T₁_mono : Monotone T₁ := by
  intro x y hxy
  exact intervalIntegral.integral_mono_on (by norm_num : (0:ℝ) ≤ 1)
    ((by fun_prop : Continuous (fun t : ℝ => (1/2:ℝ)*exp (t*x/2))).intervalIntegrable _ _)
    ((by fun_prop : Continuous (fun t : ℝ => (1/2:ℝ)*exp (t*y/2))).intervalIntegrable _ _)
    (fun t ht => mul_le_mul_of_nonneg_left (exp_le_exp.mpr
      (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hxy ht.1)
        (by norm_num))) (by norm_num))

theorem T₁_nonneg (x : ℝ) : 0 ≤ T₁ x :=
  intervalIntegral.integral_nonneg (by norm_num : (0:ℝ) ≤ 1)
    (fun t _ => by positivity)


def loss (η u h : ℝ) := h^2+2*u*(exp h-1-h)-η*(exp (h/2)-1)^2

theorem loss_mono (η h : ℝ) : Monotone (fun u => loss η u h) := by
  intro a b hab
  unfold loss
  have h₁ : 0 ≤ exp h-1-h := by linarith [add_one_le_exp h]
  linarith [mul_le_mul_of_nonneg_right hab h₁]

theorem loss_low {η D H x : ℝ} (he : 0 ≤ η) (hd : 0 ≤ D)
    (hp : 0 < H) (hk : 0 ≤ loss η (-D) H) (hx : x ≤ H) :
    0 ≤ loss η (-D) x := by
  have h (t : ℝ) : loss η (-D) t = t^2*(1-2*D*T₂ t-η*(T₁ t)^2) := by
    unfold loss
    rw [← Taylor1,← Taylor2]
    ring
  rw [h] at hk ⊢
  have hb := nonneg_of_mul_nonneg_right hk (sq_pos_of_pos hp)
  have h₁ := mul_le_mul_of_nonneg_left (T₂_mono hx) (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) hd)
  have h₂ := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (T₁_nonneg x) (T₁_mono hx) 2) he
  exact mul_nonneg (sq_nonneg x) (by linarith)

def high (η K h : ℝ) := loss η (h-K) h

theorem high_deriv (η K x : ℝ) :
    HasDerivAt (high η K) (2*(1+x-K)*(exp x-1)-η*(exp x-exp (x/2))) x := by
  have e₁ := ((hasDerivAt_exp x).sub_const 1).sub (hasDerivAt_id' x)
  have e₂ := ((((hasDerivAt_id' x).div_const 2).exp.sub_const 1).pow 2).const_mul η
  convert (((hasDerivAt_id' x).pow 2).add
    ((((hasDerivAt_id' x).sub_const K).const_mul 2).mul e₁)).sub e₂ using 1
  · rfl
  have hm : exp x = exp (x/2)^2 := by
    rw [sq,← exp_add,show x/2+x/2=x by ring]
  simp only [Pi.sub_apply]
  rw [hm]
  ring

theorem high_mono {η D K : ℝ} (he : 0 ≤ η) (hp : 0 < K-D)
    (hu : η ≤ 2*(1-D)) : MonotoneOn (high η K) (Ici (K-D)) := by
  refine monotoneOn_of_deriv_nonneg (convex_Ici _) ?_ ?_ ?_
  · exact fun x _ => (high_deriv η K x).continuousAt.continuousWithinAt
  · exact fun x _ => (high_deriv η K x).differentiableAt.differentiableWithinAt
  rw [interior_Ici]
  intro x hx
  rw [(high_deriv η K x).deriv]
  change K-D < x at hx
  have h₁ := one_le_exp_iff.mpr (le_trans hp.le hx.le)
  have h₂ := one_le_exp_iff.mpr (show 0 ≤ x/2 by linarith)
  apply sub_nonneg.mpr
  exact (mul_le_mul_of_nonneg_left (show exp x-exp (x/2) ≤ exp x-1 by linarith)
    he).trans (mul_le_mul_of_nonneg_right (by linarith) (by linarith))

theorem centered_remainder {η D K u v : ℝ} (he : 0 ≤ η) (hd : 0 ≤ D) (hp : 0 < K-D)
    (hk : η*(exp ((K-D)/2)-1)^2 ≤ (K-D)^2-2*D*(exp (K-D)-1-(K-D)))
    (hl : η ≤ 2*(1-D)) (hu : -D ≤ u) (hv : -K ≤ v) :
    η*(exp ((u-v)/2)-1)^2 ≤ (u-v)^2+2*u*(exp (u-v)-1-(u-v)) := by
  have h : 0 ≤ loss η (-D) (K-D) := by unfold loss; linarith
  apply sub_nonneg.mp
  rcases le_total (u-v) (K-D) with hs|hs
  · exact (loss_low he hd hp h hs).trans (loss_mono η _ hu)
  have h' : 0 ≤ high η K (K-D) := by
    unfold high
    rwa [show K-D-K = -D by ring]
  have hb := high_mono he hp hl (mem_Ici.mpr le_rfl) (mem_Ici.mpr hs) hs
  exact (h'.trans hb).trans (loss_mono η _ (show u-v-K ≤ u by linarith))


/- From the centered scalar bound to the loss on the selected suffix. -/
theorem clamp {D q a b : ℝ} (hd : D ≤ q*b) :
    (max (D-q*a) 0)^2 ≤ q^2*(b-a)^2 := by
  rw [← mul_pow]
  rcases le_total (D-q*a) 0 with h|h
  · rw [max_eq_right h,zero_pow (by decide : 2 ≠ 0)]
    exact sq_nonneg _
  rw [max_eq_left h]
  exact pow_le_pow_left₀ h (by linarith) 2


/- Continuity and differentiation of unnormalized tail moments. -/
def tail (f : ℝ → ℝ) (x : ℝ) : ℝ := ∫ t in Ioi x, f t

theorem split_tail {f : ℝ → ℝ} (hf : IntegrableOn f (Ioi 0))
    {x : ℝ} (hx : 0 ≤ x) : tail f x = tail f 0 - ∫ t in (0:ℝ)..x, f t := by
  have hd : Disjoint (Ioc 0 x) (Ioi x) :=
    Set.disjoint_left.mpr fun _ ha hb => (not_lt_of_ge ha.2) hb
  have h := setIntegral_union hd measurableSet_Ioi
    (hf.mono_set (show Ioc 0 x ⊆ Ioi 0 from fun _ h => h.1))
    (hf.mono_set (Ioi_subset_Ioi hx))
  rw [Ioc_union_Ioi_eq_Ioi hx] at h
  unfold tail
  rw [intervalIntegral.integral_of_le hx,h]
  ring

theorem tail_deriv {f : ℝ → ℝ} (hf : IntegrableOn f (Ioi 0))
    (hc : ContinuousOn f (Ioi 0)) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (tail f) (-f x) x := by
  have hi := (intervalIntegrable_iff_integrableOn_Ioc_of_le hx.le).mpr
    (hf.mono_set (show Ioc 0 x ⊆ Ioi 0 from fun _ h => h.1))
  have hd := intervalIntegral.integral_hasDerivAt_right hi
    (hc.stronglyMeasurableAtFilter isOpen_Ioi x hx)
    (hc.continuousAt (isOpen_Ioi.mem_nhds hx))
  apply (hd.const_sub (tail f 0)).congr_of_eventuallyEq
  filter_upwards [isOpen_Ioi.mem_nhds (mem_Ioi.mpr hx)] with y hy
  exact split_tail hf (mem_Ioi.mp hy).le

theorem tail_continuous {f : ℝ → ℝ} (hf : IntegrableOn f (Ioi 0))
    (hc : ContinuousOn f (Ioi 0)) : ContinuousOn (tail f) (Ici 0) := by
  intro x hx
  change 0 ≤ x at hx
  rcases hx.eq_or_lt with he|hp
  · subst x
    have hi := (intervalIntegrable_iff_integrableOn_Ioc_of_le zero_le_one).mpr
      (hf.mono_set (show Ioc 0 1 ⊆ Ioi 0 from fun _ h => h.1))
    have h : ContinuousWithinAt (fun b => ∫ t in (0:ℝ)..b, f t) (Icc 0 1) 0 := by
      apply intervalIntegral.continuousWithinAt_primitive (measure_singleton _)
      simpa using hi
    apply ContinuousWithinAt.congr
      (continuousWithinAt_const.sub
        (h.mono_of_mem_nhdsWithin (Icc_mem_nhdsGE zero_lt_one)) :
        ContinuousWithinAt (fun b => tail f 0 - ∫ t in (0:ℝ)..b, f t) (Ici 0) 0)
    · exact fun _ h => split_tail hf h
    · exact split_tail hf le_rfl
  exact (tail_deriv hf hc hp).continuousAt.continuousWithinAt

def raw (w U : ℝ → ℝ) := tail (fun t => w t * U t)
def raw₂ (w U : ℝ → ℝ) := tail (fun t => w t * U t^2)
def V (w U : ℝ → ℝ) (s : ℝ) : ℝ :=
  raw₂ w U s-(raw w U s)^2/tail w s
def shift (w U : ℝ → ℝ) (s : ℝ) : ℝ := raw w U s/tail w s-U s

structure Moments (w U : ℝ → ℝ) : Prop where
  iw : IntegrableOn w (Ioi 0)
  i₁ : IntegrableOn (fun t => w t * U t) (Ioi 0)
  i₂ : IntegrableOn (fun t => w t * U t^2) (Ioi 0)
  cw : ContinuousOn w (Ioi 0)
  cu : ContinuousOn U (Ioi 0)
  pos : ∀ t : ℝ, 0 < t → 0 < w t
  tailpos : ∀ t : ℝ, 0 ≤ t → 0 < tail w t

theorem V_deriv {w U : ℝ → ℝ} (h : Moments w U) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (V w U) (-w x * (shift w U x)^2) x := by
  have f : HasDerivAt (raw w U) (-(w x * U x)) x := tail_deriv h.i₁ (h.cw.mul h.cu) hx
  have g : HasDerivAt (raw₂ w U) (-(w x * U x^2)) x :=
    tail_deriv h.i₂ (h.cw.mul (h.cu.pow 2)) hx
  have hp := (h.tailpos x hx.le).ne'
  convert g.sub ((f.pow 2).div (tail_deriv h.iw h.cw hx) hp) using 1
  · rfl
  unfold shift
  simp only [Pi.pow_apply]
  field_simp
  ring

theorem V_continuous {w U : ℝ → ℝ} (h : Moments w U) :
    ContinuousOn (V w U) (Ici 0) :=
  (tail_continuous h.i₂ (h.cw.mul (h.cu.pow 2))).sub
    (((tail_continuous h.i₁ (h.cw.mul h.cu)).pow 2).div
      (tail_continuous h.iw h.cw) (fun x hx => (h.tailpos x hx).ne'))


theorem V_squeeze {w U : ℝ → ℝ} (h : Moments w U) {s : ℝ} (hs : 0 ≤ s) :
    0 ≤ V w U s ∧ V w U s ≤ raw₂ w U s := by
  let a := raw w U s / tail w s
  have hp := h.tailpos s hs
  have ih := h.iw.mono_set (Ioi_subset_Ioi hs)
  have i₁ := (h.i₁.mono_set (Ioi_subset_Ioi hs)).const_mul (2*a)
  have i₂ := h.i₂.mono_set (Ioi_subset_Ioi hs)
  have iw := ih.const_mul (a^2)
  have hv : 0 ≤ ∫ t in Ioi s, (w t * U t^2 - 2*a*(w t*U t) + a^2*w t) := by
    apply integral_nonneg_of_ae
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have hh := mul_nonneg (h.pos t (hs.trans_lt ht)).le (sq_nonneg (U t-a))
    change 0 ≤ w t * U t^2 - 2*a*(w t*U t) + a^2*w t
    linarith
  erw [integral_add (i₂.sub i₁) iw,integral_sub i₂ i₁,
    integral_const_mul,integral_const_mul] at hv
  change 0 ≤ raw₂ w U s - 2*a*raw w U s + a^2*tail w s at hv
  have id : V w U s = raw₂ w U s - 2*a*raw w U s + a^2*tail w s := by
    unfold V a
    field_simp
    ring
  exact ⟨hv.trans id.ge,sub_le_self _ (div_nonneg (sq_nonneg _) hp.le)⟩

theorem V_zero_atTop {w U : ℝ → ℝ} (h : Moments w U) :
    Tendsto (V w U) atTop (𝓝 0) := by
  have ht : Tendsto (raw₂ w U) atTop (𝓝 0) := tendsto_integral_Ioi_zero
    (f := fun t => w t * U t^2) (μ := volume) (b := id) tendsto_id
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    ((eventually_ge_atTop 0).mono fun _ hs => (V_squeeze h hs).1)
    ((eventually_ge_atTop 0).mono fun _ hs => (V_squeeze h hs).2)

def G (w J : ℝ → ℝ) (q t : ℝ) := V w J t-q^2*V w id t

theorem G_deriv {w J : ℝ → ℝ} (hj : Moments w J) (ht : Moments w id) (q : ℝ)
    {s : ℝ} (hs : 0 < s) :
    HasDerivAt (G w J q) (w s * ((q * shift w id s)^2-(shift w J s)^2)) s := by
  convert (V_deriv hj hs).sub ((V_deriv ht hs).const_mul (q^2)) using 1
  · rfl
  ring


theorem shift_time_nonnegative {w : ℝ → ℝ} (h : Moments w id) {s : ℝ} (hs : 0 ≤ s) :
    0 ≤ shift w id s := by
  apply sub_nonneg.mpr
  apply (le_div_iff₀ (h.tailpos s hs)).mpr
  unfold tail raw
  rw [← integral_const_mul]
  apply integral_mono_ae (h.iw.mono_set (Ioi_subset_Ioi hs) |>.const_mul _)
    (h.i₁.mono_set (Ioi_subset_Ioi hs))
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
  exact (mul_le_mul_of_nonneg_right (mem_Ioi.mp ht).le
    (h.pos t (hs.trans_lt ht)).le).trans_eq (mul_comm _ _)

theorem raw_mean_cont {w U : ℝ → ℝ} (h : Moments w U) :
    ContinuousOn (fun s => raw w U s / tail w s) (Ici 0) :=
  (tail_continuous h.i₁ (h.cw.mul h.cu)).div (tail_continuous h.iw h.cw)
    (fun x hx => (h.tailpos x hx).ne')

theorem shift_time_cont {w : ℝ → ℝ} (h : Moments w id) :
    ContinuousOn (shift w id) (Ici 0) := (raw_mean_cont h).sub continuousOn_id

theorem no_initial_cut {w r : ℝ → ℝ} {q : ℝ} (hj : Moments w (log ∘ r))
    (ht : Moments w id) (hr : ContinuousWithinAt r (Ici 0) 0)
    (hp : ∀ t : ℝ, 0 < t → 0 < r t) (h₀ : 0 ≤ r 0)
    (hbad : ¬(0 < r 0 ∧ shift w (log ∘ r) 0 ≤ q * shift w id 0)) :
    ∀ᶠ s in 𝓝[>] (0:ℝ), q * shift w id s < shift w (log ∘ r) s := by
  have h₂ : Tendsto (shift w id) (𝓝[>] 0) (𝓝 (shift w id 0)) :=
    ((shift_time_cont ht) 0 (mem_Ici.mpr le_rfl)).mono Ioi_subset_Ici_self
  have h₃ : Tendsto (fun s => raw w (log ∘ r) s / tail w s - q * shift w id s)
      (𝓝[>] 0) (𝓝 (raw w (log ∘ r) 0 / tail w 0 - q * shift w id 0)) :=
    (((raw_mean_cont hj) 0 (mem_Ici.mpr le_rfl)).mono Ioi_subset_Ici_self).tendsto.sub
      (tendsto_const_nhds.mul h₂)
  have h₄ : Tendsto r (𝓝[>] 0) (𝓝 (r 0)) := hr.mono Ioi_subset_Ici_self
  suffices hs : ∀ᶠ s in 𝓝[>] (0:ℝ),
      log (r s) < raw w (log ∘ r) s / tail w s - q * shift w id s by
    filter_upwards [hs] with s h
    change q*shift w id s < raw w (log ∘ r) s / tail w s - log (r s)
    linarith
  rcases h₀.eq_or_lt with he|he
  · rw [← he] at h₄
    have hrp : Tendsto r (𝓝[>] 0) (𝓝[>] 0) :=
      tendsto_nhdsWithin_iff.mpr ⟨h₄,(eventually_mem_set.mpr (self_mem_nhdsWithin : Ioi (0:ℝ) ∈ 𝓝[>] 0)).mono fun x hx => hp x hx⟩
    have hl := tendsto_log_nhdsGT_zero.comp hrp
    let a := raw w (log ∘ r) 0 / tail w 0 - q * shift w id 0
    filter_upwards [hl.eventually (eventually_lt_atBot (a-1)),
      h₃.eventually_const_lt (show a-1 < a by linarith)] with s hs hs'
    exact lt_trans hs hs'
  have h₅ : q * shift w id 0 < shift w (log ∘ r) 0 :=
    lt_of_not_ge fun h => hbad ⟨he,h⟩
  have h₆ := (continuousAt_log he.ne').tendsto.comp h₄
  apply h₆.eventually_lt h₃
  change q*shift w id 0 < raw w (log ∘ r) 0 / tail w 0 - log (r 0) at h₅
  linarith


theorem finite_negative_cut {f : ℝ → ℝ} (hc : ContinuousOn f (Ici 0))
    (hTop : Tendsto f atTop (𝓝 0)) (hneg : f 0 < 0)
    (hd : ∀ᶠ x in 𝓝[>] (0:ℝ), deriv f x < 0) :
    ∃ s : ℝ, 0 < s ∧ f s < f 0 ∧ IsLocalMin f s := by
  obtain ⟨b,bp,hh⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp hd
  change 0 < b at bp
  have hb : StrictAntiOn f (Icc 0 b) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc _ _) (hc.mono Icc_subset_Ici_self)
    rw [interior_Icc]
    exact fun _ h => hh h
  have hlt := hb (left_mem_Icc.mpr bp.le) (right_mem_Icc.mpr bp.le) bp
  obtain ⟨c,hbc,hfc⟩ := ((eventually_gt_atTop b).and (hTop.eventually_const_lt hneg)).exists
  have hcp := bp.trans hbc
  obtain ⟨s,hs,hm⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hcp.le)
    (hc.mono Icc_subset_Ici_self)
  have hm₁ := (isMinOn_iff.mp hm b ⟨bp.le,hbc.le⟩).trans_lt hlt
  have hs₁ : 0 < s := lt_of_le_of_ne hs.1 (by intro h; rw [← h] at hm₁; exact lt_irrefl _ hm₁)
  have hs₂ : s < c := lt_of_le_of_ne hs.2 (by intro h; rw [h] at hm₁; exact not_lt_of_ge hfc.le hm₁)
  exact ⟨s,hs₁,hm₁,hm.isLocalMin (Icc_mem_nhds hs₁ hs₂)⟩

/-- Selection from the moment hypotheses. At a good initial cut there
    is no need to minimize; otherwise the improved cut is strictly interior. -/
theorem choose_suffix {w r : ℝ → ℝ} {q : ℝ} (hj : Moments w (log ∘ r))
    (ht : Moments w id) (hr : ContinuousWithinAt r (Ici 0) 0)
    (hp : ∀ t : ℝ, 0 < t → 0 < r t) (h₀ : 0 ≤ r 0)
    (hq : 0 ≤ q) (hneg : G w (log ∘ r) q 0 < 0) :
    ∃ s : ℝ, 0 ≤ s ∧ 0 < r s ∧ G w (log ∘ r) q s ≤ G w (log ∘ r) q 0 ∧
      shift w (log ∘ r) s ≤ q * shift w id s := by
  by_cases h : 0 < r 0 ∧ shift w (log ∘ r) 0 ≤ q * shift w id 0
  · exact ⟨0,le_rfl,h.1,le_rfl,h.2⟩
  have hd : ∀ᶠ s in 𝓝[>] (0:ℝ), deriv (G w (log ∘ r) q) s < 0 := by
    filter_upwards [no_initial_cut hj ht hr hp h₀ h,self_mem_nhdsWithin] with s h₁ hs
    change 0 < s at hs
    rw [(G_deriv hj ht q hs).deriv]
    apply mul_neg_of_pos_of_neg (ht.pos s hs)
    exact sub_neg.mpr (pow_lt_pow_left₀ h₁
      (mul_nonneg hq (shift_time_nonnegative ht hs.le)) (by decide : 2 ≠ 0))
  have hc : ContinuousOn (G w (log ∘ r) q) (Ici 0) :=
    (V_continuous hj).sub (continuousOn_const.mul (V_continuous ht))
  have hTop : Tendsto (G w (log ∘ r) q) atTop (𝓝 0) := by
    unfold G
    simpa using (V_zero_atTop hj).sub
      ((tendsto_const_nhds (x := q^2)).mul (V_zero_atTop ht))
  obtain ⟨s,hs,hf,hm⟩ := finite_negative_cut hc hTop hneg hd
  refine ⟨s,hs.le,hp s hs,hf.le,?_⟩
  have he := hm.hasDerivAt_eq_zero (G_deriv hj ht q hs)
  have hz := (mul_eq_zero.mp he).resolve_left (ht.pos s hs).ne'
  by_contra! hlt
  exact (ne_of_lt (pow_lt_pow_left₀ hlt (mul_nonneg hq
    (shift_time_nonnegative ht hs.le)) (by decide : 2 ≠ 0))) (sub_eq_zero.mp hz)


/- Squared total variation controlled by squared affinity. -/
theorem tv_point {f g : ℝ} (hf : 0 ≤ f) (hg : 0 ≤ g) (a b : ℝ) :
    2*a*b*|f-g| ≤ (a^2+b^2)*(f+g)+2*(b^2-a^2)*√(f*g) := by
  rw [sqrt_mul hf,← sq_sqrt hf,← sq_sqrt hg]
  simp only [sqrt_sq (sqrt_nonneg _)]
  rcases le_total ((√f)^2) ((√g)^2) with h|h
  · rw [abs_of_nonpos (sub_nonpos.mpr h)]
    linarith [sq_nonneg (a*(√f-√g)+b*(√f+√g))]
  rw [abs_of_nonneg (sub_nonneg.mpr h)]
  linarith [sq_nonneg (a*(√f-√g)-b*(√f+√g))]

theorem tv_bound {α : Type*} [MeasurableSpace α] {μ : Measure α} {f g : α → ℝ}
    (hf : 0 ≤ᵐ[μ] f) (hg : 0 ≤ᵐ[μ] g) (i₁ : Integrable f μ) (i₂ : Integrable g μ)
    (ip : Integrable (fun x => √(f x*g x)) μ)
    (p₁ : ∫ x, f x ∂μ = 1) (p₂ : ∫ x, g x ∂μ = 1) :
    ((∫ x, |f x-g x| ∂μ)/2)^2 ≤ 1-(∫ x, √(f x*g x) ∂μ)^2 := by
  let I := ∫ x, √(f x*g x) ∂μ
  let V := (∫ x, |f x-g x| ∂μ)/2
  let a := 1+I
  have cmp := integral_mono_ae
    ((i₁.sub i₂).abs.const_mul (2*a*V))
    (((i₁.add i₂).const_mul (a^2+V^2)).add (ip.const_mul (2*(V^2-a^2)))) (by
      filter_upwards [hf,hg] with x hx hy
      exact tv_point hx hy a V)
  erw [integral_add ((i₁.add i₂).const_mul _) (ip.const_mul _),
    integral_const_mul,integral_const_mul,integral_const_mul,integral_add i₁ i₂,p₁,p₂] at cmp
  have hp : 0 < 1+I := add_pos_of_pos_of_nonneg zero_lt_one
    (integral_nonneg fun _ => sqrt_nonneg _)
  apply le_of_mul_le_mul_left _ hp
  change (1+I)*V^2 ≤ (1+I)*(1-I^2)
  simp only [Pi.sub_apply] at cmp
  unfold a V I at *
  linarith


/- Reattaching the cut. Neither translated kernel need be differentiable. -/
theorem translate_tail (f : ℝ → ℝ) (s : ℝ) :
    tail (fun x => f (x+s)) 0 = tail f s := by
  unfold tail
  rw [← integral_indicator measurableSet_Ioi,← integral_indicator measurableSet_Ioi,
    ← integral_add_right_eq_self ((Ioi s).indicator f) s]
  apply integral_congr_ae
  filter_upwards with x
  simp [Set.indicator,lt_add_iff_pos_left]

theorem prefix_half {s : ℝ} (hs : 0 < s) :
    (∫ x in (0:ℝ)..s, x/s) = s/2 := by
  rw [intervalIntegral.integral_div,integral_id]
  field_simp
  ring

theorem prefix_two_thirds {s : ℝ} (hs : 0 < s) :
    (∫ x in (0:ℝ)..s, √(x/s)) = 2*s/3 := by
  have ht : (∫ x in (0:ℝ)..1, √x) = 2/3 := by
    simp_rw [sqrt_eq_rpow]
    rw [integral_rpow (Or.inl (by norm_num : (-1:ℝ) < 1/2))]
    rw [one_rpow,Real.zero_rpow (by norm_num : (1:ℝ)/2+1 ≠ 0)]
    norm_num
  rw [intervalIntegral.integral_comp_div sqrt hs.ne',zero_div,div_self hs.ne',ht,
    smul_eq_mul]
  ring

theorem prefix_mass {w : ℝ → ℝ} {s : ℝ} (hs : 0 < s) (hi : IntegrableOn w (Ioi 0))
    (hn : tail w 0 = 1) (hc : ∀ x : ℝ, 0 ≤ x → x ≤ s → w s*(x/s) ≤ w x) :
    s*w s/2 ≤ 1-tail w s := by
  have h := intervalIntegral.integral_mono_on hs.le
    (show IntervalIntegrable (fun x => w s*(x/s)) volume 0 s from
      (by fun_prop : Continuous (fun x => w s*(x/s))).intervalIntegrable _ _)
    ((intervalIntegrable_iff_integrableOn_Ioc_of_le hs.le).mpr
      (hi.mono_set (show Ioc 0 s ⊆ Ioi 0 from fun _ h => h.1))) (fun x hx => hc x hx.1 hx.2)
  rw [intervalIntegral.integral_const_mul,prefix_half hs] at h
  rw [split_tail hi hs.le,hn]
  linarith

theorem prefix_affinity {w v : ℝ → ℝ} {s d : ℝ} (hs : 0 < s)
    (hi : IntegrableOn (fun x => √(w x*v x)) (Ioi 0))
    (hc : ∀ x : ℝ, 0 ≤ x → x ≤ s → w s*(x/s) ≤ w x)
    (hw : 0 ≤ w s) (hv : ∀ x : ℝ, 0 ≤ x → x ≤ s → d ≤ v x) (hd : 0 ≤ d) :
    √(w s*d)*(2*s/3) + tail (fun x => √(w x*v x)) s ≤
      tail (fun x => √(w x*v x)) 0 := by
  have h := intervalIntegral.integral_mono_on hs.le
    (show IntervalIntegrable (fun x => √(w s*d)*√(x/s)) volume 0 s from
      (by fun_prop : Continuous (fun x => √(w s*d)*√(x/s))).intervalIntegrable _ _)
    ((intervalIntegrable_iff_integrableOn_Ioc_of_le hs.le).mpr
      (hi.mono_set (show Ioc 0 s ⊆ Ioi 0 from fun _ h => h.1))) (by
        intro x hx
        rw [← sqrt_mul (mul_nonneg hw hd),mul_right_comm]
        exact sqrt_le_sqrt (mul_le_mul (hc x hx.1 hx.2) (hv x hx.1 hx.2) hd
          ((mul_nonneg hw (div_nonneg hx.1 hs.le)).trans (hc x hx.1 hx.2))))
  rw [intervalIntegral.integral_const_mul,prefix_two_thirds hs] at h
  rw [split_tail hi hs.le]
  linarith


def affinity (w v : ℝ → ℝ) := tail (fun t => √(w t*v t)) 0

theorem inside_tail {w u v : ℝ → ℝ} {s p d : ℝ} (hp : 0 ≤ p) (hd : 0 ≤ d)
    (hi : IntegrableOn (fun x => √(w (x+s)*v (x+s))) (Ioi 0))
    (hu : IntegrableOn (fun x => √(u x*v x)) (Ioi 0))
    (he : ∀ x : ℝ, 0 < x → w (x+s) = p*u x)
    (h₁ : ∀ x : ℝ, 0 < x → 0 ≤ u x) (h₂ : ∀ x : ℝ, 0 < x → d*v x ≤ v (x+s)) :
    √(p*d)*affinity u v ≤ tail (fun x => √(w x*v x)) s := by
  rw [← translate_tail]
  unfold affinity tail
  rw [← integral_const_mul]
  refine setIntegral_mono_on (hu.const_mul _) hi measurableSet_Ioi ?_
  intro x hx
  change √(p*d)*√(u x*v x) ≤ √(w (x+s)*v (x+s))
  rw [← sqrt_mul (mul_nonneg hp hd),he _ hx,
    show p*d*(u x*v x)=p*u x*(d*v x) by ring]
  exact sqrt_le_sqrt (mul_le_mul_of_nonneg_left (h₂ _ hx) (mul_nonneg hp (h₁ _ hx)))

theorem overlap_coeff {u v W γ ρ : ℝ} (hw : 0 ≤ W) (hu : 0 ≤ u)
    (hr : ρ^2 ≤ W*u) (hg : (3*γ/2)^2 * W ≤ v) :
    γ*ρ ≤ 2/3*√(u*v) := by
  have hv := (mul_nonneg (sq_nonneg _) hw).trans hg
  have h : (3*γ/2*ρ)^2 ≤ (√(u*v))^2 := by
    rw [sq_sqrt (mul_nonneg hu hv),mul_pow]
    calc
      _ ≤ (3*γ/2)^2*(W*u) := mul_le_mul_of_nonneg_left hr (sq_nonneg _)
      _ = ((3*γ/2)^2*W)*u := by ring
      _ ≤ u*v := (mul_le_mul_of_nonneg_right hg hu).trans_eq (mul_comm _ _)
  nlinarith [sqrt_nonneg (u*v)]

theorem overlap {w u v : ℝ → ℝ} {s p d γ ρ W : ℝ} (hs : 0 < s)
    (hp : 0 ≤ p) (hd : 0 ≤ d)
    (hi : IntegrableOn (fun x => √(w x*v x)) (Ioi 0))
    (hi' : IntegrableOn (fun x => √(w (x+s)*v (x+s))) (Ioi 0))
    (hu : IntegrableOn (fun x => √(u x*v x)) (Ioi 0))
    (he : ∀ x : ℝ, 0 ≤ x → w (x+s) = p*u x)
    (h₁ : ∀ x : ℝ, 0 ≤ x → 0 ≤ u x)
    (h₂ : ∀ x : ℝ, 0 < x → d*v x ≤ v (x+s))
    (hc : ∀ x : ℝ, 0 ≤ x → x ≤ s → w s*(x/s) ≤ w x)
    (hv : ∀ x : ℝ, 0 ≤ x → x ≤ s → d*v 0 ≤ v x)
    (hW : 0 ≤ W) (hr : ρ^2 ≤ W*u 0) (hg : (3*γ/2)^2 * W ≤ v 0) :
    √(p*d)*(affinity u v+γ*s*ρ) ≤ affinity w v := by
  have h₃ := inside_tail hp hd hi' hu (fun _ hx => he _ hx.le)
    (fun _ hx => h₁ _ hx.le) h₂
  have hw : w s = p*u 0 := by simpa using he 0 le_rfl
  have hz := h₁ 0 le_rfl
  have hv₀ := (mul_nonneg (sq_nonneg _) hW).trans hg
  have h₄ := prefix_affinity hs hi hc ((mul_nonneg hp hz).trans hw.ge)
    hv (mul_nonneg hd hv₀)
  rw [hw,show p*u 0*(d*v 0)=p*d*(u 0*v 0) by ring,sqrt_mul (mul_nonneg hp hd)] at h₄
  have h₅ := mul_le_mul_of_nonneg_left (overlap_coeff hW hz hr hg)
    (mul_nonneg (sqrt_nonneg (p*d)) hs.le)
  unfold affinity at *
  linarith


theorem exp_chord {s b : ℝ} (hs : 0 ≤ s) (hb : 0 < b) (hle : s ≤ b) (ν : ℝ) :
    exp (ν*s)-1 ≤ s*((exp (ν*b)-1)/b) := by
  have h₁ := div_nonneg hs hb.le
  have h₂ := sub_nonneg.mpr ((div_le_one hb).mpr hle)
  have h := convexOn_exp.2 (mem_univ (ν*b)) (mem_univ 0) h₁ h₂
    (show s/b+(1-s/b)=1 by ring)
  simp only [smul_eq_mul,mul_zero,add_zero,exp_zero,mul_one] at h
  rw [show s/b*(ν*b)=ν*s by field_simp] at h
  rw [show s*((exp (ν*b)-1)/b)=s/b*exp (ν*b)-s/b by ring]
  linarith

theorem slope_chord {w : ℝ → ℝ} {s t B l : ℝ} (hs : 0 < s) (ht : 0 ≤ t)
    (hl : t ≤ s) (hb : 0 ≤ B) (hw : 0 ≤ w s)
    (hr : w s * (exp (-(B*t))*(1-exp (-(l*t)))) ≤
      w t * (exp (-(B*s))*(1-exp (-(l*s))))) (hpos : 0 < l) :
    w s*(t/s) ≤ w t := by
  have hp := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hpos hs)))
  apply le_of_mul_le_mul_right _ (mul_pos (exp_pos (-(B*s))) hp)
  apply le_trans _ hr
  have hx := exp_chord ht hs hl (-l)
  rw [neg_mul,neg_mul] at hx
  have h₁ : t/s*(1-exp (-(l*s))) ≤ 1-exp (-(l*t)) := by
    rw [show t/s*(1-exp (-(l*s))) = -(t*((exp (-(l*s))-1)/s)) by ring]
    linarith
  have h₂ : exp (-(B*s)) ≤ exp (-(B*t)) :=
    exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left hl hb))
  rw [mul_assoc,mul_left_comm (t/s)]
  exact mul_le_mul_of_nonneg_left (mul_le_mul h₂ h₁
    (mul_nonneg (div_nonneg ht hs.le) hp.le) (exp_pos _).le) hw

theorem gamma_identity {Z : ℝ} (hZ : 0 < Z) (H : ℝ) :
    (3*(2/(3*Z*exp (H/2)))/2)^2*(Z*exp H) = 1/Z := by
  rw [show exp H = exp (H/2)^2 by rw [sq,← exp_add,show H/2+H/2=H by ring]]
  field_simp


/- Comparison with the uncut coreless time law. -/
def base (B t : ℝ) := B/(1-B)*(exp (-(B*t))-exp (-t))
def survival (B t : ℝ) := (exp (-(B*t))-B*exp (-t))/(1-B)

theorem base_deriv (B t : ℝ) : HasDerivAt (survival B) (-base B t) t := by
  convert (((((hasDerivAt_id' t).const_mul B).neg.exp).sub
    ((hasDerivAt_id' t).neg.exp.const_mul B)).div_const (1-B)) using 1
  · rfl
  unfold base
  simp only [Pi.neg_apply]
  ring

theorem base_pos {B t : ℝ} (h₀ : 0 < B) (h₁ : B < 1) (ht : 0 < t) :
    0 < base B t := by
  exact mul_pos (div_pos h₀ (sub_pos.mpr h₁))
    (sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (by nlinarith))))

theorem survival_tendsto {B : ℝ} (h₀ : 0 < B) (h₁ : B < 1) :
    Tendsto (survival B) atTop (𝓝 0) := by
  have he : Tendsto (fun t : ℝ => exp (-t)) atTop (𝓝 0) :=
    tendsto_exp_atBot.comp tendsto_neg_atTop_atBot
  have hf := he.comp (tendsto_id.const_mul_atTop h₀)
  unfold survival
  have hz := (hf.sub ((tendsto_const_nhds (x := B)).mul he)).div
    tendsto_const_nhds (sub_pos.mpr h₁).ne'
  rw [mul_zero,sub_zero,zero_div] at hz
  exact hz

theorem base_law {B a : ℝ} (h₀ : 0 < B) (h₁ : B < 1) (ha : 0 ≤ a) :
    IntegrableOn (base B) (Ioi a) ∧ tail (base B) a = survival B a := by
  have hn : ∀ x ∈ Ioi a, -base B x ≤ 0 :=
    fun _ hx => neg_nonpos.mpr (base_pos h₀ h₁ (ha.trans_lt hx)).le
  have hi := integrableOn_Ioi_deriv_of_nonpos' (fun t _ => base_deriv B t)
    hn (survival_tendsto h₀ h₁)
  have he := integral_Ioi_of_hasDerivAt_of_nonpos' (fun t _ => base_deriv B t)
    hn (survival_tendsto h₀ h₁)
  rw [integral_neg,zero_sub] at he
  refine ⟨?_,neg_injective he⟩
  simpa using hi.neg

theorem ratio_order {w : ℝ → ℝ} {B s : ℝ} (h₀ : 0 < B) (h₁ : B < 1)
    (hs : 0 < s) (hi : IntegrableOn w (Ioi 0)) (hn : tail w 0 = 1)
    (hr : ∀ x y : ℝ, 0 < x → x ≤ y → w y * base B x ≤ w x * base B y) :
    tail w s ≤ survival B s := by
  have me := base_pos h₀ h₁ hs
  have hb := base_law h₀ h₁ (le_refl 0)
  have hd := base_law h₀ h₁ hs.le
  rw [← hd.2]
  rcases le_total (w s) (base B s) with h|h
  · refine setIntegral_mono_on (hi.mono_set (Ioi_subset_Ioi hs.le))
      hd.1 measurableSet_Ioi ?_
    intro x hx
    have hc := hr s x hs (mem_Ioi.mp hx).le
    apply le_of_mul_le_mul_right _ me
    exact hc.trans ((mul_le_mul_of_nonneg_right h (base_pos h₀ h₁
      (hs.trans hx)).le).trans_eq (mul_comm _ _))
  have hpre : (∫ x in Ioc 0 s, base B x) ≤ ∫ x in Ioc 0 s, w x := by
    have sub : Ioc 0 s ⊆ Ioi 0 := fun _ ht => ht.1
    refine setIntegral_mono_on (hb.1.mono_set sub) (hi.mono_set sub) measurableSet_Ioc ?_
    intro x hx
    have hc := hr x s hx.1 hx.2
    apply le_of_mul_le_mul_right _ me
    rw [mul_comm]
    exact (mul_le_mul_of_nonneg_right h (base_pos h₀ h₁ hx.1).le).trans hc
  have hn' : survival B 0 = 1 := by
    simp [survival,div_self (sub_pos.mpr h₁).ne']
  rw [split_tail hi hs.le,split_tail hb.1 hs.le,hn,hb.2,hn',
      intervalIntegral.integral_of_le hs.le,intervalIntegral.integral_of_le hs.le]
  linarith


theorem concave_ratio {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    (hr : 0 ≤ R 0) {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) :
    R y*x ≤ R x*y := by
  have hy := hx.trans_le hxy
  have h₁ := div_nonneg hx.le hy.le
  have h₂ := sub_nonneg.mpr ((div_le_one hy).mpr hxy)
  have h := hc.2 (mem_Ici.mpr hy.le) (mem_Ici.mpr le_rfl) h₁ h₂
    (show x/y+(1-x/y)=1 by ring)
  simp only [smul_eq_mul,mul_zero,add_zero,div_mul_cancel₀ _ hy.ne'] at h
  apply (div_le_iff₀ hy).mp
  rw [show R y*x/y=x/y*R y by ring]
  exact (le_add_of_nonneg_right (mul_nonneg h₂ hr)).trans h

def layer (R : ℝ → ℝ) (B c t : ℝ) := c*exp (-t)*R (exp ((1-B)*t)-1)

theorem base_alt (B t : ℝ) :
    base B t = B/(1-B)*exp (-t)*(exp ((1-B)*t)-1) := by
  rw [mul_assoc,mul_sub,← exp_add,show -t+(1-B)*t=-(B*t) by ring,mul_one]
  rfl

theorem layer_ratio {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    (hr : 0 ≤ R 0) {B c : ℝ} (h₀ : 0 < B) (h₁ : B < 1) (hp : 0 ≤ c)
    {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) :
    layer R B c y*base B x ≤ layer R B c x*base B y := by
  have hb := sub_pos.mpr h₁
  have h := concave_ratio hc hr (sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos hb hx)))
    (sub_le_sub (exp_le_exp.mpr (mul_le_mul_of_nonneg_left hxy hb.le)) le_rfl)
  unfold layer
  rw [base_alt,base_alt]
  have h₂ := mul_le_mul_of_nonneg_left h
    (show 0 ≤ c*exp (-x)*exp (-y)*(B/(1-B)) by positivity)
  linarith

theorem layer_chord {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    (hr : 0 ≤ R 0) {B c s : ℝ} (h₀ : 0 < B) (h₁ : B < 1) (hp : 0 ≤ c)
    (hs : 0 < s) (hw : 0 ≤ layer R B c s)
    (x : ℝ) (hx : 0 ≤ x) (hxs : x ≤ s) :
    layer R B c s * (x/s) ≤ layer R B c x := by
  rcases hx.eq_or_lt with he|he
  · subst x
    simp [layer,mul_nonneg hp hr]
  have hb := sub_pos.mpr h₁
  apply slope_chord hs he.le hxs h₀.le hw _ hb
  have h := layer_ratio hc hr h₀ h₁ hp he hxs
  have heq (t : ℝ) : base B t =
      B/(1-B)*(exp (-(B*t))*(1-exp (-((1-B)*t)))) := by
    unfold base
    congr 1
    rw [mul_sub,mul_one,← exp_add,show -(B*t)+-((1-B)*t) = -t by ring]
  rw [heq,heq] at h
  exact le_of_mul_le_mul_left (by linarith) (div_pos h₀ hb)


theorem tilt_square {x y ρ h : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hr : 0 ≤ ρ)
    (he : x * exp h = ρ^2*y) :
    x*(exp (h/2)-1)^2 = x+ρ^2*y-2*ρ*√(x*y) := by
  have hh : exp (h/2)^2 = exp h := by rw [sq,← exp_add,show h/2+h/2=h by ring]
  have h1 : x*exp (h/2) = ρ*√(x*y) := by
    have hsq : (x*exp (h/2))^2 = (ρ*√(x*y))^2 := by
      rw [mul_pow,mul_pow,hh,sq_sqrt (mul_nonneg hx hy),sq x,mul_assoc,he]
      ring
    simpa [sqrt_sq (mul_nonneg hx (exp_pos (h/2)).le),
      sqrt_sq (mul_nonneg hr (sqrt_nonneg _))] using congrArg sqrt hsq
  rw [sub_sq,hh,mul_add,mul_sub,he]
  linarith


theorem square_completion (I ρ s γ x : ℝ) :
    2*ρ*I-ρ^2-exp (-x)*(I+γ*s*ρ)^2 ≤ (exp x-1-2*γ*s)*ρ^2 := by
  have hh : exp (-x)*exp x = 1 := by rw [← exp_add,neg_add_cancel,exp_zero]
  have hp := mul_nonneg (exp_pos (-x)).le (sq_nonneg (I+γ*s*ρ-exp x*ρ))
  linear_combination hp - (2*I*ρ+2*γ*s*ρ^2-exp x*ρ^2)*hh

theorem large_cut {F L k p P I₁ : ℝ} (hL : 0 ≤ L) (hp : P ≤ 1-p) (hk : 0 ≤ k)
    (hk' : k ≤ L*P) (hf : L*(1-p) ≤ F+L) : k*(1-I₁^2) ≤ F+L := by
  linarith [mul_nonneg hk (sq_nonneg I₁),mul_le_mul_of_nonneg_left hp hL]


theorem thresholds {k W γ M P L D : ℝ}
    (h : k ≤ 178/1000)
    (hW : 0 ≤ W) (hw : W ≤ 314/100)
    (hg : 325/1000 ≤ γ)
    (hM : 0 ≤ M) (hm : M ≤ max (222/100-2*γ) 0)
    (hp : 92/1000 ≤ P) (hl : 196/100 ≤ L) (hd : D ≤ 68/100) :
    k ≤ 2*(1-D) ∧ k*(1+2*W*M) ≤ L ∧ k ≤ L*P := by
  have h₁ : M ≤ 157/100 := hm.trans (max_le (by linarith) (by norm_num))
  have h₂ := mul_le_mul hw h₁ hM (by norm_num)
  have h₃ := mul_le_mul h (show 1+2*W*M ≤ 1+2*((314:ℝ)/100*(157/100)) by linarith)
    (by positivity) (by norm_num)
  have h₄ := mul_le_mul hl hp (by norm_num) (by linarith)
  exact ⟨by linarith,by linarith,by linarith⟩

theorem best_scalar {η K D : ℝ} (h : 0 < K-D)
    (hall : ∀ u v : ℝ, -D ≤ u → -K ≤ v →
      η*(exp ((u-v)/2)-1)^2 ≤ (u-v)^2+2*u*(exp (u-v)-1-(u-v))) :
    η ≤ ((K-D)^2-2*D*(exp (K-D)-1-(K-D)))/(exp ((K-D)/2)-1)^2 := by
  apply (le_div_iff₀ (sq_pos_of_pos (sub_pos.mpr
    (one_lt_exp_iff.mpr (half_pos h))))).mpr
  have ht := hall (-D) (-K) le_rfl le_rfl
  rw [show -D- -K = K-D by ring] at ht
  linarith


/- An unnormalized proof. The factors of tail mass will not be divided out
   in the comparison, which keeps track of the charged mass 1-p. -/
def cut (w : ℝ → ℝ) (s t : ℝ) := w (t+s)
def cent (w J : ℝ → ℝ) (s c t : ℝ) := J (t+s) - raw w J s/tail w s + c
def res (f : ℝ → ℝ) (q a L t : ℝ) := f t^2+2*f t+L-q^2*(t-a)^2

theorem integrable_cut {f : ℝ → ℝ} {s : ℝ} (h : IntegrableOn f (Ioi 0)) (hs : 0 ≤ s) :
    IntegrableOn (cut f s) (Ioi 0) := by
  have hi := ((h.mono_set (Ioi_subset_Ioi hs)).integrable_indicator measurableSet_Ioi).comp_add_right s
  apply (integrable_indicator_iff measurableSet_Ioi).mp
  have he : (Ioi (0:ℝ)).indicator (cut f s) =
      fun x => (Ioi s).indicator f (x+s) := by
    ext x
    simp [cut,Set.indicator,lt_add_iff_pos_left]
  rw [he]
  exact hi

theorem integrable_overlap {w v : ℝ → ℝ} (hw : IntegrableOn w (Ioi 0))
    (hv : IntegrableOn v (Ioi 0)) (hp : ∀ t : ℝ, 0 < t → 0 ≤ w t)
    (hq : ∀ t : ℝ, 0 < t → 0 ≤ v t) :
    IntegrableOn (fun t => √(w t*v t)) (Ioi 0) := by
  refine (hw.add hv).mono'
    ((continuous_sqrt.comp_aestronglyMeasurable
      (hw.aestronglyMeasurable.mul hv.aestronglyMeasurable))) ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
  change ‖√(w t*v t)‖ ≤ w t+v t
  rw [Real.norm_eq_abs,abs_of_nonneg (sqrt_nonneg _),sqrt_le_iff]
  have h := hp t ht
  have g := hq t ht
  exact ⟨by positivity,by nlinarith [mul_nonneg h g]⟩

theorem cent_integral {w U : ℝ → ℝ} (h : Moments w U) {s : ℝ} (hs : 0 ≤ s) (c : ℝ) :
    IntegrableOn (fun t => cut w s t*(cent w U s c t)^2) (Ioi 0) ∧
    tail (fun t => cut w s t*(cent w U s c t)^2) 0 =
      V w U s + tail w s * c^2 := by
  let z := c-raw w U s/tail w s
  let X := cut (fun t => w t*U t^2) s
  let Y := cut (fun t => w t*U t) s
  have ix := integrable_cut h.i₂ hs
  have iy := (integrable_cut h.i₁ hs).const_mul (2*z)
  have iw := (integrable_cut h.iw hs).const_mul (z^2)
  have he : (fun t => cut w s t*(cent w U s c t)^2) =
      (fun t => X t + 2*z*Y t + z^2*cut w s t) := by
    ext t
    unfold X Y cut cent z
    ring
  rw [he]
  refine ⟨(ix.add iy).add iw,?_⟩
  unfold tail
  erw [integral_add (ix.add iy) iw,integral_add ix iy,integral_const_mul,integral_const_mul]
  change tail X 0 + 2*z*tail Y 0 + z^2*tail (cut w s) 0 = V w U s + tail w s * c^2
  unfold X Y cut
  rw [translate_tail (fun t => w t*U t^2) s,translate_tail (fun t => w t*U t) s,translate_tail w]
  change raw₂ w U s + 2*z*raw w U s + z^2*tail w s = _
  have hp := (h.tailpos s hs).ne'
  unfold V z
  field_simp
  ring

theorem time_integral {w : ℝ → ℝ} (h : Moments w id) {s : ℝ} (hs : 0 ≤ s) (a : ℝ) :
    IntegrableOn (fun t => cut w s t*(t-a)^2) (Ioi 0) ∧
    tail (fun t => cut w s t*(t-a)^2) 0 =
      V w id s + tail w s * (shift w id s-a)^2 := by
  have he : cent w id s (shift w id s-a) = fun t => t-a := by
    ext t
    simp [cent,shift]
    ring
  simpa only [he] using cent_integral h hs (shift w id s-a)


/-- Reference hypotheses only. f is the centered log radius and
    Z = ∫ exp(f-t), i.e. the original normalization times exp(-D). -/
structure Ref (v f : ℝ → ℝ) (Z q a L D η ν : ℝ) : Prop where
  qpos : 0 ≤ q
  dpos : 0 ≤ D
  zpos : 0 < Z
  lpos : 0 ≤ L
  sep : 0 < q*a-D
  scalar : η*(exp ((q*a-D)/2)-1)^2 ≤ (q*a-D)^2-2*D*(exp (q*a-D)-1-(q*a-D))
  eta : 0 ≤ η
  small : η ≤ 2*(1-D)
  iv : IntegrableOn v (Ioi 0)
  ic : IntegrableOn (fun t => v t*f t) (Ioi 0)
  norm : tail v 0 = 1
  ctr : tail (fun t => v t*f t) 0 = 0
  law : ∀ t : ℝ, 0 ≤ t → v t = exp (f t-t)/Z
  init : f 0 = -D
  low : ∀ t : ℝ, 0 < t → -D ≤ f t
  decay : 0 ≤ ν
  lower : ∀ s t : ℝ, 0 ≤ s → 0 ≤ t → exp (-(ν*s))*v t ≤ v (t+s)

theorem Ref.pos {v f : ℝ → ℝ} {Z q a L D η ν t : ℝ}
    (h : Ref v f Z q a L D η ν) (ht : 0 ≤ t) : 0 < v t := by
  rw [h.law t ht]
  exact div_pos (exp_pos _) h.zpos

theorem Ref.point {v f : ℝ → ℝ} {Z q a L D η ν ρ u g t : ℝ}
    (h : Ref v f Z q a L D η ν) (ht : 0 < t) (hp : 0 ≤ u)
    (hg : -(q*a) ≤ g) (hr : 0 ≤ ρ) (htilt : u*exp (f t-g) = ρ^2*v t) :
    η*(u+ρ^2*v t-2*ρ*√(u*v t)) + u*res f q a L t + q^2*(u*(t-a)^2) ≤
    u*g^2 + L*u + (2*ρ^2)*(v t*f t) := by
  rw [← tilt_square hp (h.pos ht.le).le hr htilt]
  have ha := mul_le_mul_of_nonneg_left
    (centered_remainder h.eta h.dpos h.sep h.scalar h.small (h.low t ht) hg) hp
  unfold res
  linarith only [ha,congrArg (fun x => 2*f t*x) htilt]

def energy (p ρ I : ℝ) := p+ρ^2-2*ρ*I

theorem Ref.compare {v f w J : ℝ → ℝ} {Z q a L D η ν ρ s : ℝ}
    (h : Ref v f Z q a L D η ν)
    (ht : Moments w id) (hj : Moments w J)
    (hs : 0 ≤ s) (hr : 0 ≤ ρ)
    (cut_ok : shift w J s ≤ q*shift w id s)
    (hc : ∀ t : ℝ, 0 < t → J s ≤ J (t+s))
    (ir : IntegrableOn (fun t => cut w s t*res f q a L t) (Ioi 0))
    (lin : 0 ≤ tail (fun t => cut w s t*res f q a L t) 0)
    (tilt : ∀ t : ℝ, 0 < t →
      cut w s t*exp (f t-cent w J s (max (shift w J s-q*a) 0) t) = ρ^2*v t) :
    η*energy (tail w s) ρ (affinity (cut w s) v) ≤ G w J q s + L*tail w s := by
  let c := max (shift w J s-q*a) 0
  have h₁ := cent_integral hj hs c
  have h₂ := time_integral ht hs a
  have h₃ := integrable_cut ht.iw hs
  have h₄ : ∀ t : ℝ, 0 < t → 0 ≤ cut w s t :=
    fun t h => (ht.pos _ (add_pos_of_pos_of_nonneg h hs)).le
  have i₁ := (integrable_overlap h₃ h.iv h₄ (fun _ p => (h.pos p.le).le)).const_mul (2*ρ)
  have i₂ := h.iv.const_mul (ρ^2)
  have i₃ := ((h₃.add i₂).sub i₁).const_mul η
  have i₄ := h₂.1.const_mul (q^2)
  have i₅ := h₃.const_mul L
  have i₆ := h.ic.const_mul (2*ρ^2)
  have hb : ∀ t : ℝ, 0 < t → -(q*a) ≤ cent w J s c t := by
    intro t hp
    have hl : shift w J s-q*a ≤ c := le_max_left _ _
    unfold shift at hl
    unfold cent
    linarith [hc t hp]
  have cmp := integral_mono_ae (((i₃.add ir).add i₄)) ((h₁.1.add i₅).add i₆)
    (by
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with t hp
      exact h.point hp (h₄ t hp) (hb t hp) hr (tilt t hp))
  erw [integral_add (i₃.add ir) i₄,integral_add i₃ ir,integral_add (h₁.1.add i₅) i₆,
    integral_add h₁.1 i₅,integral_const_mul,integral_sub (h₃.add i₂) i₁,
    integral_add h₃ i₂,integral_const_mul,integral_const_mul,integral_const_mul,
    integral_const_mul,integral_const_mul] at cmp
  change η*(tail (cut w s) 0+ρ^2*tail v 0-2*ρ*affinity (cut w s) v) +
      tail (fun t => cut w s t*res f q a L t) 0 +
      q^2*tail (fun t => cut w s t*(t-a)^2) 0 ≤
      tail (fun t => cut w s t*cent w J s c t^2) 0 + L*tail (cut w s) 0 +
      2*ρ^2*tail (fun t => v t*f t) 0 at cmp
  have hh : tail (cut w s) 0 = tail w s := translate_tail w s
  rw [hh,h.norm,h.ctr,h₁.2,h₂.2] at cmp
  have hc' : c^2 ≤ q^2*(shift w id s-a)^2 := clamp cut_ok
  unfold energy G
  linarith only [lin,cmp,mul_le_mul_of_nonneg_left hc' (ht.tailpos s hs).le]


/-- An opponent may have a zero core. B is the tail exponent beta, not a variance.
    Its R is the radius in the variable exp((1-B)t)-1, absorbing the spatial scale. -/
structure Opponent (w r : ℝ → ℝ) (B c : ℝ) : Prop where
  bpos : 0 < B
  small : B < 1
  cpos : 0 < c
  rad : ∃ R : ℝ → ℝ, ConcaveOn ℝ (Ici 0) R ∧ MonotoneOn R (Ici 0) ∧
    ∀ t : ℝ, r t = R (exp ((1-B)*t)-1)
  law : ∀ t : ℝ, w t = c*exp (-t)*r t
  norm : tail w 0 = 1
  hj : Moments w (log ∘ r)
  ht : Moments w id
  hp : ∀ t : ℝ, 0 < t → 0 < r t
  h₀ : 0 ≤ r 0
  hr : ContinuousWithinAt r (Ici 0) 0

theorem Opponent.monotone {w r : ℝ → ℝ} {B c s : ℝ} (h : Opponent w r B c)
    (hs : 0 ≤ s) (hp : 0 < r s) (t : ℝ) (ht : 0 < t) :
    (log ∘ r) s ≤ (log ∘ r) (t+s) := by
  obtain ⟨R,_,hm,he⟩ := h.rad
  have hb := (sub_pos.mpr h.small).le
  apply log_le_log hp
  rw [he,he]
  apply hm (mem_Ici.mpr (sub_nonneg.mpr (one_le_exp_iff.mpr (mul_nonneg hb hs))))
    (mem_Ici.mpr (sub_nonneg.mpr (one_le_exp_iff.mpr (mul_nonneg hb (by linarith)))))
  exact sub_le_sub (exp_le_exp.mpr (mul_le_mul_of_nonneg_left (by linarith) hb)) le_rfl

theorem Opponent.bound {w r : ℝ → ℝ} {B c s b : ℝ} (h : Opponent w r B c)
    (hs : 0 < b) (hb : b ≤ s) : tail w s ≤ survival B b := by
  obtain ⟨R,hh,_,he⟩ := h.rad
  have hw : w = layer R B c := by ext t; rw [h.law,he]; rfl
  have hr : 0 ≤ R 0 := by simpa using (h.h₀.trans_eq (he 0))
  have ho : tail w b ≤ survival B b := by
    apply ratio_order h.bpos h.small hs h.ht.iw h.norm
    rw [hw]
    exact fun _ _ ht hy => layer_ratio hh hr h.bpos h.small h.cpos.le ht hy
  apply le_trans _ ho
  exact setIntegral_mono_set (h.ht.iw.mono_set (Ioi_subset_Ioi hs.le))
    (by
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
      exact (h.ht.pos _ (hs.trans hx)).le)
    (ae_of_all _ fun _ hx => Ioi_subset_Ioi hb hx)

theorem Opponent.chord {w r : ℝ → ℝ} {B c s : ℝ} (h : Opponent w r B c)
    (hs : 0 < s) (t : ℝ) (ht : 0 ≤ t) (h₁ : t ≤ s) :
    w s*(t/s) ≤ w t := by
  obtain ⟨R,hh,_,he⟩ := h.rad
  have hw : w = layer R B c := by ext x; rw [h.law,he]; rfl
  have hr : 0 ≤ R 0 := by simpa using (h.h₀.trans_eq (he 0))
  have hz := (h.ht.pos s hs).le
  rw [hw] at hz ⊢
  exact layer_chord hh hr h.bpos h.small h.cpos.le hs hz t ht h₁

theorem Opponent.mass {w r : ℝ → ℝ} {B c s : ℝ} (h : Opponent w r B c)
    (hs : 0 ≤ s) : s*w s/2 ≤ 1-tail w s ∧ tail w s ≤ 1 := by
  rcases hs.eq_or_lt with he|he
  · subst s
    simp [h.norm]
  have h₁ := prefix_mass he h.ht.iw h.norm (h.chord he)
  exact ⟨h₁,by linarith [mul_pos he (h.ht.pos s he)]⟩


theorem tilt_data {w r v f : ℝ → ℝ} {B c s Z q a L D η ν : ℝ}
    (ref : Ref v f Z q a L D η ν) (op : Opponent w r B c) (hs : 0 ≤ s) (hp : 0 < r s) :
    ∃ ρ : ℝ, 0 ≤ ρ ∧ ρ^2 ≤ Z*exp (q*a)*w s ∧
      ∀ t : ℝ, 0 < t → cut w s t * exp (f t -
      cent w (log ∘ r) s (max (shift w (log ∘ r) s-q*a) 0) t) = ρ^2*v t := by
  let J := log ∘ r
  let A := raw w J s/tail w s
  let C := max (shift w J s-q*a) 0
  let R := c*exp (-s)*Z*exp (A-C)
  have hR : 0 ≤ R := by
    have hc := op.cpos
    have hz := ref.zpos
    unfold R
    positivity
  refine ⟨√R,sqrt_nonneg _,?_,?_⟩
  · rw [sq_sqrt hR,op.law]
    have h : A-C ≤ q*a+log (r s) := by
      have h₁ : A-log (r s)-q*a ≤ C := le_max_left _ _
      linarith
    have hm := mul_le_mul_of_nonneg_left (exp_le_exp.mpr h)
      (mul_nonneg (mul_nonneg op.cpos.le (exp_pos (-s)).le) ref.zpos.le)
    rw [exp_add,exp_log hp] at hm
    unfold R
    linarith
  intro t ht
  have he := op.hp (t+s) (add_pos_of_pos_of_nonneg ht hs)
  have hz := ref.zpos.ne'
  rw [sq_sqrt hR,ref.law t ht.le]
  change w (t+s)*exp (f t-(log (r (t+s))-A+C)) =
    (c*exp (-s)*Z*exp (A-C))*(exp (f t-t)/Z)
  rw [op.law]
  have heq : exp (-(t+s))*r (t+s)*exp (f t-(log (r (t+s))-A+C)) =
      exp (-s)*exp (A-C)*exp (f t-t) := by
    nth_rw 1 [← exp_log he]
    rw [← exp_add,← exp_add,← exp_add,← exp_add]
    congr 1
    ring
  field_simp
  linear_combination c * heq


/-- Admissible bounds on the coefficient and the attachment parameters. -/
structure Budget (k γ b M B Z q a L D η ν : ℝ) : Prop where
  bpos : 0 < b
  gpos : 0 ≤ γ
  mpos : 0 ≤ M
  gbound : (3*γ/2)^2 * (Z*exp (q*a)) ≤ exp (-D)/Z
  chord : (exp (ν*b)-1)/b-2*γ ≤ M
  kpos : 0 ≤ k
  scalar : k ≤ η
  near : k*(1+2*(Z*exp (q*a))*M) ≤ L
  far : k ≤ L*(1-survival B b)

theorem Ref.prefix {v f : ℝ → ℝ} {Z q a L D η ν s : ℝ}
    (h : Ref v f Z q a L D η ν) (x : ℝ) (hx : 0 ≤ x) (hxs : x ≤ s) :
    exp (-(ν*s))*v 0 ≤ v x := by
  have h₁ := exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left hxs h.decay))
  exact (mul_le_mul_of_nonneg_right h₁ (h.pos le_rfl).le).trans
    (by simpa using h.lower x 0 hx le_rfl)

theorem cut_affinity {w r v f : ℝ → ℝ} {B c Z q a L D η ν k γ b M s ρ : ℝ}
    (h : Ref v f Z q a L D η ν) (op : Opponent w r B c)
    (bud : Budget k γ b M B Z q a L D η ν) (hs : 0 ≤ s)
    (hr : ρ^2 ≤ Z*exp (q*a)*w s) :
    √(exp (-(ν*s)))*(affinity (cut w s) v+γ*s*ρ) ≤ affinity w v := by
  have iw := op.ht.iw
  have ha := integrable_overlap iw h.iv (fun _ hx => (op.ht.pos _ hx).le)
    (fun _ hx => (h.pos hx.le).le)
  have hi := integrable_cut ha hs
  have hu : ∀ x : ℝ, 0 < x → 0 ≤ cut w s x :=
    fun x hx => (op.ht.pos _ (add_pos_of_pos_of_nonneg hx hs)).le
  have hv := integrable_overlap (integrable_cut iw hs) h.iv hu (fun _ hx => (h.pos hx.le).le)
  have hγ : (3*γ/2)^2*(Z*exp (q*a)) ≤ v 0 := by
    rw [h.law _ le_rfl,h.init,sub_zero]
    exact bud.gbound
  have hw : 0 ≤ Z*exp (q*a) := mul_nonneg h.zpos.le (exp_pos _).le
  rcases hs.eq_or_lt with he|he
  · subst s
    simp [show cut w 0=w by ext x; simp [cut]]
  have h₀ : ∀ x : ℝ, 0 ≤ x → 0 ≤ cut w s x :=
    fun _ hx => (op.ht.pos _ (add_pos_of_nonneg_of_pos hx he)).le
  have hr' : ρ^2 ≤ Z*exp (q*a)*cut w s 0 := by simpa [cut] using hr
  simpa only [one_mul] using overlap he zero_le_one (exp_pos (-(ν*s))).le ha hi hv
    (fun _ _ => (one_mul _).symm) h₀ (fun x hx => h.lower s x hs hx.le) (op.chord he)
    h.prefix hw hr' hγ

theorem attach_unscaled {s b W z M γ ν p I I₁ ρ : ℝ}
    (hs : 0 ≤ s) (hb : 0 < b) (hle : s ≤ b)
    (hW : 0 ≤ W) (hM : 0 ≤ M) (hr : ρ^2 ≤ W*z)
    (hh : s*z/2 ≤ 1-p) (hc : (exp (ν*b)-1)/b-2*γ ≤ M)
    (hn : 0 ≤ I+γ*s*ρ)
    (hi : √(exp (-(ν*s)))*(I+γ*s*ρ) ≤ I₁) :
    1-I₁^2 ≤ (1+2*W*M)*(1-p)+energy p ρ I := by
  have hsq := pow_le_pow_left₀ (mul_nonneg (sqrt_nonneg _) hn) hi 2
  rw [mul_pow,sq_sqrt (exp_pos _).le] at hsq
  have hbar : exp (ν*s)-1-2*γ*s ≤ M*s := by
    linarith [exp_chord hs hb hle ν,mul_le_mul_of_nonneg_right hc hs]
  have he := (square_completion I ρ s γ (ν*s)).trans
    (mul_le_mul_of_nonneg_right hbar (sq_nonneg ρ))
  have ht := mul_le_mul_of_nonneg_left hr (mul_nonneg hM hs)
  have hv := mul_le_mul_of_nonneg_left hh (mul_nonneg hW hM)
  unfold energy
  linarith


theorem mass_energy_nonneg {w r v f : ℝ → ℝ} {B c Z q a L D η ν s : ℝ}
    (h : Ref v f Z q a L D η ν) (op : Opponent w r B c) (hs : 0 ≤ s) (ρ : ℝ) :
    0 ≤ energy (tail w s) ρ (affinity (cut w s) v) := by
  let u := cut w s
  have hu : ∀ x : ℝ, 0 < x → 0 ≤ u x :=
    fun _ hx => (op.ht.pos _ (add_pos_of_pos_of_nonneg hx hs)).le
  have hi := integrable_cut op.ht.iw hs
  have hv := h.iv.const_mul (ρ^2)
  have hl := (integrable_overlap hi h.iv hu (fun _ hx => (h.pos hx.le).le)).const_mul (2*ρ)
  have hc := integral_mono_ae hl (hi.add hv) (by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    change 2*ρ*√(u t*v t) ≤ u t+ρ^2*v t
    have ht₁ := hu t ht
    have ht₂ := (h.pos (mem_Ioi.mp ht).le).le
    rw [sqrt_mul ht₁]
    have hh := sq_nonneg (√(u t)-ρ*√(v t))
    rw [sub_sq,mul_pow,sq_sqrt ht₁,sq_sqrt ht₂] at hh
    linarith)
  erw [integral_add hi hv,integral_const_mul,integral_const_mul] at hc
  change 2*ρ*affinity (cut w s) v ≤ tail (cut w s) 0 + ρ^2*tail v 0 at hc
  rw [show tail (cut w s) 0 = tail w s from translate_tail w s,h.norm,mul_one] at hc
  exact sub_nonneg.mpr hc

theorem Reattach {w r v f : ℝ → ℝ} {B c Z q a L D η ν k γ b M s ρ F : ℝ}
    (h : Ref v f Z q a L D η ν) (op : Opponent w r B c)
    (bud : Budget k γ b M B Z q a L D η ν)
    (hs : 0 ≤ s) (hp : 0 ≤ ρ) (hr : ρ^2 ≤ Z*exp (q*a)*w s)
    (cost : η*energy (tail w s) ρ (affinity (cut w s) v) ≤ F + L*tail w s) :
    k*(1-(affinity w v)^2) ≤ F+L := by
  have hm := op.mass hs
  have hE := mass_energy_nonneg h op hs ρ
  rcases le_total s b with hs'|hs'
  · have ha : 0 ≤ affinity (cut w s) v := integral_nonneg fun _ => sqrt_nonneg _
    have hx := attach_unscaled hs bud.bpos hs' (mul_nonneg h.zpos.le (exp_pos _).le)
      bud.mpos hr hm.1 bud.chord
      (add_nonneg ha (mul_nonneg (mul_nonneg bud.gpos hs) hp))
      (cut_affinity h op bud hs hr)
    have h₁ := mul_le_mul_of_nonneg_left hx bud.kpos
    have h₂ := mul_le_mul_of_nonneg_right bud.near (sub_nonneg.mpr hm.2)
    have h₃ := mul_le_mul_of_nonneg_right bud.scalar hE
    linarith only [h₁,h₂,h₃,cost]
  apply large_cut h.lpos (sub_le_sub le_rfl (op.bound bud.bpos hs')) bud.kpos bud.far
  linarith only [cost,mul_nonneg h.eta hE]


def TV (w v : ℝ → ℝ) := tail (fun t => |w t-v t|) 0 / 2
def Pairing (w f : ℝ → ℝ) (q a L : ℝ) : Prop :=
  ∀ s : ℝ, 0 ≤ s → IntegrableOn (fun t => cut w s t*res f q a L t) (Ioi 0) ∧
    0 ≤ tail (fun t => cut w s t*res f q a L t) 0

/-- Full transfer from tests on translated radii to the original variance gap. -/
theorem suffix_metric {w r v f : ℝ → ℝ} {B c Z q a L D η ν k γ b M : ℝ}
    (h : Ref v f Z q a L D η ν) (op : Opponent w r B c)
    (bud : Budget k γ b M B Z q a L D η ν) (lin : Pairing w f q a L) :
    k*(TV w v)^2 ≤ k*(1-(affinity w v)^2) ∧
    k*(1-(affinity w v)^2) ≤ G w (log ∘ r) q 0+L := by
  constructor
  · apply mul_le_mul_of_nonneg_left _ bud.kpos
    have hp : ∀ x : ℝ, 0 < x → 0 ≤ w x := fun _ hx => (op.ht.pos _ hx).le
    have hv : ∀ x : ℝ, 0 < x → 0 ≤ v x := fun _ hx => (h.pos hx.le).le
    exact tv_bound (by
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      exact hp t ht) (by
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
      exact hv t ht) op.ht.iw h.iv (integrable_overlap op.ht.iw h.iv hp hv)
      op.norm h.norm
  by_cases hf : G w (log ∘ r) q 0 < 0
  · obtain ⟨s,hs,hp,hm,hc⟩ :=
      choose_suffix op.hj op.ht op.hr op.hp op.h₀ h.qpos hf
    obtain ⟨ρ,hr,hb,he⟩ := tilt_data h op hs hp
    have hu := h.compare op.ht op.hj hs hr hc (op.monotone hs hp)
      (lin s hs).1 (lin s hs).2 he
    exact Reattach h op bud hs hr hb (hu.trans (add_le_add_left hm _))
  have hl : k ≤ L :=
    (le_mul_of_one_le_right bud.kpos (le_add_of_nonneg_right
      (mul_nonneg (mul_nonneg (by norm_num : (0:ℝ) ≤ 2)
        (mul_nonneg h.zpos.le (exp_pos (q*a)).le)) bud.mpos))).trans bud.near
  linarith only [hl,hf,mul_nonneg bud.kpos (sq_nonneg (affinity w v))]


/- Exact secant test: the two moment conditions and the sign pattern imply
   all linear comparisons, including for translated opponents. -/
theorem between {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    {a t b : ℝ} (ha : 0 ≤ a) (hab : a < b) (hx : a ≤ t) (hy : t ≤ b) :
    (b-t)*R a+(t-a)*R b ≤ (b-a)*R t := by
  have hp := sub_pos.mpr hab
  have u := div_nonneg (sub_nonneg.mpr hy) hp.le
  have v := div_nonneg (sub_nonneg.mpr hx) hp.le
  have hu : (b-t)/(b-a)+(t-a)/(b-a)=1 := by field_simp; ring
  have h := hc.2 (mem_Ici.mpr ha) (mem_Ici.mpr (ha.trans hab.le)) u v hu
  simp only [smul_eq_mul] at h
  rw [show (b-t)/(b-a)*a+(t-a)/(b-a)*b=t by field_simp; ring] at h
  field_simp at h
  linarith

theorem chord_exterior {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    {a t b : ℝ} (ha : 0 ≤ a) (hab : a < b) (ht : 0 ≤ t)
    (hx : t ≤ a ∨ b ≤ t) :
    (b-a)*R t ≤ (b-t)*R a+(t-a)*R b := by
  rcases hx with h|h
  · linarith [between hc ht (h.trans_lt hab) h hab.le]
  linarith [between hc ha (hab.trans_le h) hab.le h]

theorem chord_representation {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    {E a b : ℝ} (he : 1 ≤ E) (ha : 1 ≤ a) (hab : a < b) :
    ∃ i j : ℝ, ∀ x z : ℝ, 1 ≤ x → (x < a ∨ b < x → z ≤ 0) →
      (a ≤ x → x ≤ b → 0 ≤ z) → (i+j*x)*z ≤ R (E*x-1)*z := by
  let A := E*a-1
  let B := E*b-1
  have hp : 0 < E := by linarith
  have hA : 0 ≤ A := by unfold A; nlinarith
  have hB : A < B := by unfold A B; linarith [mul_lt_mul_of_pos_left hab hp]
  have hd := sub_pos.mpr hB
  refine ⟨((B+1)*R A-(A+1)*R B)/(B-A), E*(R B-R A)/(B-A),?_⟩
  intro x z hx hout hin
  let X := E*x-1
  have hX : 0 ≤ X := by unfold X; nlinarith
  rw [show ((B+1)*R A-(A+1)*R B)/(B-A)+E*(R B-R A)/(B-A)*x =
    ((B-X)*R A+(X-A)*R B)/(B-A) by unfold X; field_simp; ring]
  have h₁ (h : x ≤ a ∨ b ≤ x) (hh : z ≤ 0) :
      ((B-X)*R A+(X-A)*R B)/(B-A)*z ≤ R X*z := by
    apply mul_le_mul_of_nonpos_right _ hh
    apply (le_div_iff₀ hd).mpr
    rw [mul_comm]
    apply chord_exterior hc hA hB hX
    rcases h with h|h
    · exact Or.inl (sub_le_sub (mul_le_mul_of_nonneg_left h hp.le) le_rfl)
    exact Or.inr (sub_le_sub (mul_le_mul_of_nonneg_left h hp.le) le_rfl)
  rcases lt_or_ge x a with h|h
  · exact h₁ (.inl h.le) (hout (.inl h))
  rcases lt_or_ge b x with g|g
  · exact h₁ (.inr g.le) (hout (.inr g))
  apply mul_le_mul_of_nonneg_right _ (hin h g)
  apply (div_le_iff₀ hd).mpr
  rw [mul_comm (R _)]
  exact between hc hA hB (sub_le_sub (mul_le_mul_of_nonneg_left h hp.le) le_rfl)
    (sub_le_sub (mul_le_mul_of_nonneg_left g hp.le) le_rfl)

structure TwoChanges (D : ℝ → ℝ) (B : ℝ) : Prop where
  i₁ : IntegrableOn (fun t => exp (-t)*D t) (Ioi 0)
  i₂ : IntegrableOn (fun t => exp (-(B*t))*D t) (Ioi 0)
  m₁ : tail (fun t => exp (-t)*D t) 0 = 0
  m₂ : tail (fun t => exp (-(B*t))*D t) 0 = 0
  signs : ∃ a b : ℝ, 1 ≤ a ∧ a < b ∧ ∀ t : ℝ, 0 < t →
    (exp ((1-B)*t) < a ∨ b < exp ((1-B)*t) → D t ≤ 0) ∧
    (a ≤ exp ((1-B)*t) → exp ((1-B)*t) ≤ b → 0 ≤ D t)

theorem exp_switch (B t : ℝ) :
    exp (-t)*exp ((1-B)*t) = exp (-(B*t)) := by
  rw [← exp_add,show -t+(1-B)*t= -(B*t) by ring]


theorem test_integrable {B : ℝ} {D R u : ℝ → ℝ} {E c : ℝ}
    (h : TwoChanges D B) (h₁ : B < 1)
    (hc : ConcaveOn ℝ (Ici 0) R) (hm : MonotoneOn R (Ici 0)) (hr : 0 ≤ R 0)
    (he : 1 ≤ E) (hp : 0 ≤ c) (hi : IntegrableOn u (Ioi 0))
    (hu : ∀ t : ℝ, u t = c*exp (-t)*R (E*exp ((1-B)*t)-1)) :
    IntegrableOn (fun t => u t*D t) (Ioi 0) := by
  have hE : 0 < E := by linarith
  have heq : D = (fun t => exp t*(exp (-t)*D t)) := by
    ext t
    rw [← mul_assoc,← exp_add,add_neg_cancel,exp_zero,one_mul]
  have hD : AEStronglyMeasurable D (volume.restrict (Ioi 0)) := by
    rw [heq]
    exact continuous_exp.aestronglyMeasurable.mul h.i₁.aestronglyMeasurable
  refine (h.i₂.abs.const_mul (c*R E)).mono'
    (hi.aestronglyMeasurable.mul hD) ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
  let x := exp ((1-B)*t)
  have hx : 1 ≤ x := one_le_exp_iff.mpr (mul_nonneg (sub_nonneg.mpr h₁.le) (mem_Ioi.mp ht).le)
  have hx' : E ≤ E*x := le_mul_of_one_le_right hE.le hx
  have hX : 0 ≤ E*x-1 := by linarith
  have hh := concave_ratio hc hr hE hx'
  have hg : R (E*x-1) ≤ x*R E := by
    apply le_trans (hm (mem_Ici.mpr hX) (mem_Ici.mpr (hE.le.trans hx')) (by linarith))
    exact le_of_mul_le_mul_right (by linarith) hE
  have hU : 0 ≤ u t := by
    rw [hu]
    exact mul_nonneg (mul_nonneg hp (exp_pos _).le)
      (hr.trans (hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr hX) hX))
  change ‖u t*D t‖ ≤ c*R E*|exp (-(B*t))*D t|
  rw [Real.norm_eq_abs,abs_mul,abs_mul,abs_of_nonneg hU,abs_of_pos (exp_pos _),← mul_assoc]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
  rw [hu,← exp_switch]
  have hk := mul_le_mul_of_nonneg_left hg (mul_nonneg hp (exp_pos (-t)).le)
  unfold x at hk
  linarith

theorem linear_test {B : ℝ} {D R u : ℝ → ℝ} {E c : ℝ}
    (h : TwoChanges D B) (h₁ : B < 1)
    (hc : ConcaveOn ℝ (Ici 0) R) (hm : MonotoneOn R (Ici 0)) (hr : 0 ≤ R 0)
    (he : 1 ≤ E) (hp : 0 ≤ c) (hi : IntegrableOn u (Ioi 0))
    (hu : ∀ t : ℝ, u t = c*exp (-t)*R (E*exp ((1-B)*t)-1)) :
    IntegrableOn (fun t => u t*D t) (Ioi 0) ∧ 0 ≤ tail (fun t => u t*D t) 0 := by
  have ih := test_integrable h h₁ hc hm hr he hp hi hu
  refine ⟨ih,?_⟩
  obtain ⟨a,b,ha,hb,hs⟩ := h.signs
  obtain ⟨i,j,hl⟩ := chord_representation hc he ha hb
  have i₁ := h.i₁.const_mul (c*i)
  have i₂ := h.i₂.const_mul (c*j)
  have cmp := integral_mono_ae (i₁.add i₂) ih (by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    have hx := one_le_exp_iff.mpr (mul_nonneg (sub_nonneg.mpr h₁.le) (mem_Ioi.mp ht).le)
    have hy := mul_le_mul_of_nonneg_left (hl _ _ hx (hs t ht).1 (hs t ht).2)
      (mul_nonneg hp (exp_pos (-t)).le)
    change c*i*(exp (-t)*D t)+c*j*(exp (-(B*t))*D t) ≤ u t*D t
    rw [hu,← exp_switch]
    linarith)
  erw [integral_add i₁ i₂,integral_const_mul,integral_const_mul] at cmp
  change c*i*tail (fun t => exp (-t)*D t) 0+c*j*tail (fun t => exp (-(B*t))*D t) 0 ≤
    tail (fun t => u t*D t) 0 at cmp
  simpa only [h.m₁,h.m₂,mul_zero,add_zero] using cmp


theorem all_pairings {w r f : ℝ → ℝ} {B c q a L : ℝ}
    (op : Opponent w r B c) (h : TwoChanges (res f q a L) B) :
    Pairing w f q a L := by
  intro s hs
  obtain ⟨R,hc,hm,hr⟩ := op.rad
  have hp : 0 ≤ R 0 := by simpa using (op.h₀.trans_eq (hr 0))
  have hE := one_le_exp_iff.mpr (mul_nonneg (sub_nonneg.mpr op.small.le) hs)
  apply linear_test h op.small hc hm hp hE (mul_nonneg op.cpos.le (exp_pos (-s)).le)
    (integrable_cut op.ht.iw hs)
  intro t
  unfold cut
  rw [op.law,hr,neg_add,exp_add,mul_add,exp_add,mul_comm (exp ((1-B)*t))]
  ring

/-- The comparison only needs the moment, sign and box hypotheses on the
    reference. No stationarity or positive intercept on the opponent. -/
theorem global_metric {w r v f : ℝ → ℝ} {B c Z q a L D η ν k γ b M : ℝ}
    (h : Ref v f Z q a L D η ν)
    (bud : Budget k γ b M B Z q a L D η ν)
    (hd : TwoChanges (res f q a L) B)
    (op : Opponent w r B c) :
    k*(TV w v)^2 ≤ k*(1-(affinity w v)^2) ∧
    k*(1-(affinity w v)^2) ≤ G w (log ∘ r) q 0+L :=
  suffix_metric h op bud (all_pairings op hd)


theorem layer_rigidity {w r v f : ℝ → ℝ} {B c Z q a L D η ν : ℝ}
    (h : Ref v f Z q a L D η ν) (op : Opponent w r B c)
    (hc : ContinuousOn v (Ici 0)) (he : TV w v = 0) :
    ∀ t : ℝ, 0 ≤ t → r t = (1/(c*Z))*exp (f t) := by
  have hi : IntegrableOn (fun t => |w t-v t|) (Ioi 0) := (op.ht.iw.sub h.iv).abs
  have hzero : (∫ t in Ioi (0:ℝ), |w t-v t|) = 0 := by
    unfold TV tail at he
    linarith
  have ha : w =ᵐ[volume.restrict (Ioi 0)] v := by
    have hn : 0 ≤ᵐ[volume.restrict (Ioi 0)] (fun t => |w t-v t|) :=
      ae_of_all _ (fun _ => abs_nonneg _)
    filter_upwards [(integral_eq_zero_iff_of_nonneg_ae hn hi).mp hzero] with x hx
    change |w x-v x| = 0 at hx
    exact sub_eq_zero.mp (abs_eq_zero.mp hx)
  have hEq := Measure.eqOn_of_ae_eq ha op.ht.cw (hc.mono Ioi_subset_Ici_self)
    (by rw [isOpen_Ioi.interior_eq]; exact subset_closure)
  have h₀ : w 0 = v 0 := by
    have hw : ContinuousWithinAt w (Ici 0) 0 := by
      rw [show w = fun t => c*exp (-t)*r t from funext op.law]
      have hct : Continuous (fun t : ℝ => c*exp (-t)) := by fun_prop
      exact hct.continuousWithinAt.mul op.hr
    have hv := (hc 0 (mem_Ici.mpr le_rfl)).mono Ioi_subset_Ici_self
    have hev : w =ᶠ[𝓝[>] 0] v := by
      filter_upwards [self_mem_nhdsWithin] with x hx
      exact hEq hx
    exact tendsto_nhds_unique ((hw.mono Ioi_subset_Ici_self).tendsto.congr' hev) hv.tendsto
  intro t ht
  have eq : w t = v t := by
    rcases ht.eq_or_lt with hm|hm
    · exact hm ▸ h₀
    exact hEq hm
  have h1 := op.cpos
  have h2 := h.zpos
  rw [op.law,h.law _ ht,sub_eq_add_neg,exp_add] at eq
  have h3 := exp_pos (-t)
  field_simp at eq ⊢
  linarith only [eq]

/-- Exact uniqueness conclusion, with the scale displayed explicitly. -/
theorem global_unique {w r v f : ℝ → ℝ} {B c Z q a L D η ν k γ b M : ℝ}
    (h : Ref v f Z q a L D η ν) (hc : ContinuousOn v (Ici 0))
    (bud : Budget k γ b M B Z q a L D η ν) (hk : 0 < k)
    (hd : TwoChanges (res f q a L) B) (op : Opponent w r B c)
    (hle : G w (log ∘ r) q 0 ≤ -L) :
    G w (log ∘ r) q 0 = -L ∧
      ∀ t : ℝ, 0 ≤ t → r t = (1/(c*Z))*exp (f t) := by
  have hm := global_metric h bud hd op
  have ht := hm.1.trans hm.2
  have h₀ := mul_nonneg hk.le (sq_nonneg (TV w v))
  refine ⟨by linarith only [ht,h₀,hle],layer_rigidity h op hc ?_⟩
  have he : k*(TV w v)^2 = 0 := by linarith only [ht,h₀,hle]
  exact sq_eq_zero_iff.mp ((mul_eq_zero.mp he).resolve_left hk.ne')


/- A conservative rational coefficient for the worked example.
   The rectangular hypotheses here are weaker than the isolated analytic box. -/
def k₀ : ℝ := 17791703/100000000

theorem boxed_parameters {q a D : ℝ} (hp : 0 ≤ q)
    (m₁ : 5611280559640315/10^16 ≤ q^2) (m₂ : q^2 ≤ 5611280559640316/10^16)
    (a₁ : 207759337304484/10^14 ≤ a) (a₂ : a ≤ 207759337304485/10^14)
    (d₁ : 67888915163714/10^14 ≤ D) (d₂ : D ≤ 67888915163715/10^14) :
    87740449017/10^11 ≤ q*a-D ∧ q*a-D ≤ 87740449018/10^11 ∧
    196/100 ≤ q^2*a^2-D^2 := by
  have hq₁ : 749084812263625/10^15 ≤ q := by nlinarith only [hp,m₁]
  have hq₂ : q ≤ 749084812263626/10^15 := by nlinarith only [hp,m₂]
  have hl := mul_le_mul hq₁ a₁ (by norm_num) hp
  have hu := mul_le_mul hq₂ a₂ (by linarith only [a₁]) (by norm_num)
  have h₁ : 87740449017/10^11 ≤ q*a-D := by linarith only [hl,d₂]
  have h₂ : q*a-D ≤ 87740449018/10^11 := by linarith only [hu,d₁]
  have h₃ := mul_le_mul h₁ (show (2235:ℝ)/1000 ≤ q*a+D by linarith only [hl,d₁])
    (by norm_num) (by linarith only [h₁])
  exact ⟨h₁,h₂,by linarith only [h₃]⟩

set_option maxHeartbeats 600000 in
theorem sample_exp_start :
    exp (43870224509/1600000000000) ≤ 1027798247337555/10^15 := by
  have hu := exp_bound' (x := 43870224509/1600000000000) (by norm_num) (by norm_num)
    (n := 6) (by decide)
  exact hu.trans (by norm_num [Finset.sum_range_succ,Nat.factorial])

theorem double_exp {x u y v : ℝ} (h : exp x ≤ u) (hy : y=x+x) (hv : u*u ≤ v) :
    exp y ≤ v := by
  rw [hy,exp_add]
  exact (mul_self_le_mul_self (exp_pos _).le h).trans hv

theorem sample_exp {H : ℝ} (h : H ≤ 87740449018/10^11) :
    exp (H/2) ≤ 155069349205/10^11 ∧
    exp H ≤ (155069349205/10^11)^2 := by
  have a0 := sample_exp_start
  have a1 : exp (43870224509/800000000000) ≤ 1056369237230150/10^15 :=
    double_exp a0 (by norm_num) (by norm_num)
  have a2 : exp (43870224509/400000000000) ≤ 1115915965366209/10^15 :=
    double_exp a1 (by norm_num) (by norm_num)
  have a3 : exp (43870224509/200000000000) ≤ 1245268441759199/10^15 :=
    double_exp a2 (by norm_num) (by norm_num)
  have a4 : exp (43870224509/100000000000) ≤ 1550693492041384/10^15 :=
    double_exp a3 (by norm_num) (by norm_num)
  have he : exp (H/2) ≤ 155069349205/10^11 :=
    (exp_le_exp.mpr (show H/2 ≤ 43870224509/100000000000 by linarith only [h])).trans
      (a4.trans (by norm_num))
  exact ⟨he,double_exp he (by ring) (by rw [sq])⟩

theorem sample_scalar {H D : ℝ} (h₁ : 87740449017/10^11 ≤ H)
    (h₂ : H ≤ 87740449018/10^11) (hd : D ≤ 67888915164/10^11) :
    k₀*(exp (H/2)-1)^2 ≤ H^2-2*D*(exp H-1-H) := by
  have e := sample_exp h₂
  have hp : 0 < H := by linarith
  have ea := pow_le_pow_left₀ (sub_nonneg.mpr (one_le_exp_iff.mpr (half_pos hp).le))
    (sub_le_sub e.1 (le_refl 1)) 2
  have eb := mul_le_mul hd
    (sub_le_sub (sub_le_sub e.2 (le_refl 1)) h₁)
    (show 0 ≤ exp H-1-H by linarith [add_one_le_exp H]) (by norm_num)
  have ec := pow_le_pow_left₀ (by norm_num) h₁ 2
  unfold k₀
  linarith only [ea,eb,ec]

theorem sample_chord :
    (exp ((961/1000)*(31/20))-1)/(31/20)-2*(325/1000:ℝ) ≤ 157/100 := by
  have hu := exp_bound' (x := 29791/40000) (by norm_num) (by norm_num)
    (n := 8) (by decide)
  norm_num [Finset.sum_range_succ,Nat.factorial] at hu
  have hb : exp (29791/40000) ≤ 21065/10000 := hu.trans (by norm_num)
  rw [show (961/1000:ℝ)*(31/20)=29791/40000+29791/40000 by norm_num,exp_add]
  linarith only [mul_self_le_mul_self (exp_pos _).le hb]

theorem sample_survival : 92/1000 ≤ 1-survival (3/23) (31/20) := by
  have hu := exp_bound' (x := 31/40) (by norm_num) (by norm_num) (n := 9) (by decide)
  have hl := sum_le_exp_of_nonneg (x := 93/460) (by norm_num) 5
  norm_num [Finset.sum_range_succ,Nat.factorial] at hu hl
  have hb : exp (31/20) ≤ (2171/1000)^2 := by
    rw [show (31/20:ℝ)=31/40+31/40 by norm_num,exp_add,sq]
    exact mul_self_le_mul_self (exp_pos _).le (hu.trans (by norm_num))
  have ha : 1224/1000 ≤ exp ((3/23)*(31/20)) := by norm_num; linarith only [hl]
  have h₁ := one_div_le_one_div_of_le (exp_pos _) hb
  have h₂ := one_div_le_one_div_of_le (by norm_num) ha
  unfold survival
  rw [exp_neg,exp_neg,← one_div,← one_div]
  norm_num at h₁ h₂ ⊢
  linarith only [h₁,h₂]


theorem sample_budget {q a D Z : ℝ} (hz : 0 < Z) (hp : 0 ≤ q)
    (m₁ : 5611280559640315/10^16 ≤ q^2) (m₂ : q^2 ≤ 5611280559640316/10^16)
    (a₁ : 207759337304484/10^14 ≤ a) (a₂ : a ≤ 207759337304485/10^14)
    (d₁ : 67888915163714/10^14 ≤ D) (d₂ : D ≤ 67888915163715/10^14)
    (z₁ : Z*exp D ≤ 1303/1000) :
    Budget k₀ (325/1000) (31/20) (157/100) (3/23) Z q a (q^2*a^2-D^2) D k₀ (961/1000) := by
  obtain ⟨_,h₂,hL⟩ := boxed_parameters hp m₁ m₂ a₁ a₂ d₁ d₂
  have hw : Z*exp (q*a) ≤ 314/100 := by
    have hb := mul_le_mul z₁ (sample_exp h₂).2 (exp_pos _).le (by norm_num)
    rw [mul_assoc,← exp_add,show D+(q*a-D)=q*a by ring] at hb
    exact hb.trans (by norm_num)
  have h₃ : (3*(325/1000:ℝ)/2)^2 * (Z*exp (q*a)) ≤ exp (-D)/Z := by
    rw [exp_neg,show (exp D)⁻¹/Z=1/(Z*exp D) by field_simp]
    have hze : 0 < Z*exp D := mul_pos hz (exp_pos _)
    have hu := one_div_le_one_div_of_le hze z₁
    linarith only [hu,hw]
  have ht := thresholds (k := k₀) (γ := 325/1000) (M := 157/100) (D := D)
    (by norm_num [k₀]) (mul_nonneg hz.le (exp_pos _).le) hw le_rfl (by norm_num)
    (by norm_num) sample_survival hL (by linarith only [d₂])
  exact ⟨by norm_num,by norm_num,by norm_num,h₃,sample_chord,by norm_num [k₀],
    le_rfl,ht.2.1,ht.2.2⟩


/- On an affine prefix the residual cannot have four distinct zeros.
   The two nodes will come from signs, not from moment matching. -/
def AtMostThree (f : ℝ → ℝ) : Prop :=
  ∀ a b c d : ℝ, a < b → b < c → c < d →
    f a = 0 → f b = 0 → f c = 0 → f d = 0 → False

theorem four_points {f g h : ℝ → ℝ}
    (hf : ∀ x, HasDerivAt f (g x) x) (hg : ∀ x, HasDerivAt g (h x) x)
    (hone : ∀ x y, x < y → h x = 0 → h y = 0 → False) : AtMostThree f := by
  have h₁ : Continuous f := continuous_iff_continuousAt.mpr fun x => (hf x).continuousAt
  have h₂ : Continuous g := continuous_iff_continuousAt.mpr fun x => (hg x).continuousAt
  have r₁ {x y : ℝ} (hx : x < y) (he : f x = f y) :=
    exists_hasDerivAt_eq_zero hx h₁.continuousOn he (fun t _ => hf t)
  have r₂ {x y : ℝ} (hx : x < y) (he : g x = g y) :=
    exists_hasDerivAt_eq_zero hx h₂.continuousOn he (fun t _ => hg t)
  intro a b c d hab hbc hcd ha hb hc hd
  obtain ⟨u,hu,eu⟩ := r₁ hab (ha.trans hb.symm)
  obtain ⟨v,hv,ev⟩ := r₁ hbc (hb.trans hc.symm)
  obtain ⟨w,hw,ew⟩ := r₁ hcd (hc.trans hd.symm)
  obtain ⟨x,hx,ex⟩ := r₂ (hu.2.trans hv.1) (eu.trans ev.symm)
  obtain ⟨y,hy,ey⟩ := r₂ (hv.2.trans hw.1) (ev.trans ew.symm)
  exact hone x y (hx.2.trans hy.1) ex ey

theorem interior_opposite {f : ℝ → ℝ} (hf : Continuous f) {x y : ℝ}
    (hx : f x < 0) (hy : 0 < f y) :
    ∃ z, (x < z ∧ z < y ∨ y < z ∧ z < x) ∧ f z = 0 := by
  rcases le_total x y with h|h
  · obtain ⟨z,hz,he⟩ := intermediate_value_Ioo h hf.continuousOn (show 0 ∈ Ioo (f x) (f y) from ⟨hx,hy⟩)
    exact ⟨z,Or.inl hz,he⟩
  obtain ⟨z,hz,he⟩ := intermediate_value_Ioo' h hf.continuousOn (show 0 ∈ Ioo (f x) (f y) from ⟨hx,hy⟩)
  exact ⟨z,Or.inr hz,he⟩

theorem three_zero_signs {f : ℝ → ℝ} (hf : Continuous f) (h : AtMostThree f)
    {a b s : ℝ} (ha : 0 < a) (hb : a < b) (hs : b < s)
    (hp : f 0 < 0) (hq : 0 < f a) (hr : f b < 0) (hz : f s = 0) :
    ∃ u v : ℝ, 0 < u ∧ u < v ∧ v < s ∧
      ∀ x : ℝ, 0 < x → x ≤ s →
        (x < u ∨ v < x → f x ≤ 0) ∧ (u ≤ x → x ≤ v → 0 ≤ f x) := by
  obtain ⟨u,hu,eu⟩ := intermediate_value_Ioo ha.le hf.continuousOn
    (show 0 ∈ Ioo (f 0) (f a) from ⟨hp,hq⟩)
  obtain ⟨v,hv,ev⟩ := intermediate_value_Ioo' hb.le hf.continuousOn
    (show 0 ∈ Ioo (f b) (f a) from ⟨hr,hq⟩)
  have huv := hu.2.trans hv.1
  have hvs := hv.2.trans hs
  refine ⟨u,v,hu.1,huv,hvs,?_⟩
  intro x hx hxs
  constructor
  · intro ht
    by_contra! hpos
    rcases ht with h₁|h₁
    · obtain ⟨z,hz',he⟩ := intermediate_value_Ioo hx.le hf.continuousOn
        (show 0 ∈ Ioo (f 0) (f x) from ⟨hp,hpos⟩)
      exact h z u v s (hz'.2.trans h₁) huv hvs he eu ev hz
    obtain ⟨z,hz',he⟩ := interior_opposite hf hr hpos
    rcases hz' with ht|ht
    · exact h u v z s huv (hv.2.trans ht.1) (ht.2.trans_le hxs) eu ev he hz
    exact h u v z s huv (h₁.trans ht.1) (ht.2.trans hs) eu ev he hz
  intro ux xv
  by_contra! hneg
  obtain ⟨z,hz',he⟩ := interior_opposite hf hneg hq
  rcases hz' with ht|ht
  · exact h u z v s (ux.trans_lt ht.1) (ht.2.trans hv.1) hvs eu he ev hz
  exact h u z v s (hu.2.trans ht.1) (ht.2.trans_le xv) hvs eu he ev hz


def aff (l u t : ℝ) := 1+u*(exp (l*t)-1)
def grad (l u t : ℝ) := l*u*exp (l*t)/aff l u t
def ordinate (l u D t : ℝ) := log (aff l u t)-D
def rd (l u D q a t : ℝ) := 2*(1+ordinate l u D t)*grad l u t-2*q^2*(t-a)
def rdd (l u D q t : ℝ) :=
  2*((grad l u t)^2+(1+ordinate l u D t)*grad l u t*(l-grad l u t)-q^2)

structure Slope (l u : ℝ) : Prop where
  lp : 0 < l
  up : 0 < u
  ul : u < 1

theorem Slope.ap {l u : ℝ} (h : Slope l u) (t : ℝ) : 0 < aff l u t := by
  unfold aff
  linarith [h.ul,mul_pos h.up (exp_pos (l*t))]

theorem Slope.bounds {l u : ℝ} (h : Slope l u) (t : ℝ) : 0 < grad l u t ∧ grad l u t < l := by
  unfold grad
  refine ⟨div_pos (mul_pos (mul_pos h.lp h.up) (exp_pos _)) (h.ap t),(div_lt_iff₀ (h.ap t)).mpr ?_⟩
  unfold aff
  linarith [mul_pos h.lp (sub_pos.mpr h.ul)]

theorem aff_d (l u t : ℝ) : HasDerivAt (aff l u) (l*u*exp (l*t)) t := by
  convert (((((hasDerivAt_id' t).const_mul l).exp.sub_const 1).const_mul u).const_add 1) using 1
  · rfl
  ring

theorem Slope.ord_d {l u : ℝ} (h : Slope l u) (D t : ℝ) :
    HasDerivAt (ordinate l u D) (grad l u t) t :=
  ((aff_d l u t).log (h.ap t).ne').sub_const D

theorem Slope.grad_d {l u : ℝ} (h : Slope l u) (t : ℝ) :
    HasDerivAt (grad l u) (grad l u t*(l-grad l u t)) t := by
  have hp := (h.ap t).ne'
  convert ((((hasDerivAt_id' t).const_mul l).exp.const_mul (l*u)).div
    (aff_d l u t) hp) using 1
  · rfl
  unfold grad
  field_simp

theorem Slope.ord_inc {l u : ℝ} (h : Slope l u) (D : ℝ) :
    StrictMono (ordinate l u D) := by
  apply strictMono_of_deriv_pos
  intro t
  rw [(h.ord_d D t).deriv]
  exact (h.bounds t).1

theorem Slope.grad_inc {l u : ℝ} (h : Slope l u) : StrictMono (grad l u) := by
  apply strictMono_of_deriv_pos
  intro t
  rw [(h.grad_d t).deriv]
  exact mul_pos (h.bounds t).1 (sub_pos.mpr (h.bounds t).2)

theorem Slope.res_d {l u : ℝ} (h : Slope l u) (q a L D t : ℝ) :
    HasDerivAt (res (ordinate l u D) q a L) (rd l u D q a t) t := by
  have h₁ := h.ord_d D t
  convert ((((h₁.pow 2).add (h₁.const_mul 2)).add_const L).sub
    ((((hasDerivAt_id' t).sub_const a).pow 2).const_mul (q^2))) using 1
  · rfl
  unfold rd
  ring

theorem Slope.rd_d {l u : ℝ} (h : Slope l u) (q a D t : ℝ) :
    HasDerivAt (rd l u D q a) (rdd l u D q t) t := by
  convert (((((h.ord_d D t).const_add 1).const_mul 2).mul (h.grad_d t)).sub
    (((hasDerivAt_id' t).sub_const a).const_mul (2*q^2))) using 1
  · rfl
  unfold rdd
  ring


theorem secant_drop {x y l m : ℝ} (hx : 0 < x) (hy : x < y) (hz : y < l)
    (hm : 0 ≤ m) (hl : m < l^2) :
    (m-y^2)/(y*(l-y)) < (m-x^2)/(x*(l-x)) := by
  have ht := hx.trans hy
  have hp : 0 < l*x*y+m*(l-x-y) := by
    have h₀ := mul_nonneg hm (mul_nonneg (sub_nonneg.mpr (hy.trans hz).le)
      (sub_nonneg.mpr hz.le))
    have h₁ := mul_pos (sub_pos.mpr hl) (mul_pos hx ht)
    apply pos_of_mul_pos_left _ (ht.trans hz).le
    linarith only [h₀,h₁]
  rw [div_lt_div_iff₀ (mul_pos ht (sub_pos.mpr hz))
    (mul_pos hx (sub_pos.mpr (hy.trans hz)))]
  linarith only [mul_pos (sub_pos.mpr hy) hp]

theorem Slope.three {l u q : ℝ} (h : Slope l u) (hl : q^2 < l^2) (a L D : ℝ) :
    AtMostThree (res (ordinate l u D) q a L) := by
  apply four_points (h.res_d q a L D) (h.rd_d q a D)
  have he {t : ℝ} (ht : rdd l u D q t = 0) :
      (q^2-grad l u t^2)/(grad l u t*(l-grad l u t)) = 1+ordinate l u D t := by
    apply (div_eq_iff (mul_pos (h.bounds t).1 (sub_pos.mpr (h.bounds t).2)).ne').mpr
    unfold rdd at ht
    linarith only [ht]
  intro x y hxy hx hy
  have h₁ := secant_drop (h.bounds x).1 (h.grad_inc hxy) (h.bounds y).2 (sq_nonneg q) hl
  rw [he hx,he hy] at h₁
  linarith [h.ord_inc D hxy]

theorem Slope.prefix_sign {l u q : ℝ} (h : Slope l u) (hl : q^2 < l^2)
    {a L D p s : ℝ} (ha : 0 < a) (hb : a < p) (hs : p < s)
    (h₀ : res (ordinate l u D) q a L 0 < 0)
    (h₁ : 0 < res (ordinate l u D) q a L a)
    (h₂ : res (ordinate l u D) q a L p < 0)
    (hz : res (ordinate l u D) q a L s = 0) :
    ∃ X Y : ℝ, 1 ≤ X ∧ X < Y ∧
      ∀ t : ℝ, 0 < t → t ≤ s →
      (exp (l*t) < X ∨ Y < exp (l*t) → res (ordinate l u D) q a L t ≤ 0) ∧
      (X ≤ exp (l*t) → exp (l*t) ≤ Y → 0 ≤ res (ordinate l u D) q a L t) := by
  have hc : Continuous (res (ordinate l u D) q a L) :=
    continuous_iff_continuousAt.mpr fun t => (h.res_d q a L D t).continuousAt
  obtain ⟨x,y,hx,hy,_,he⟩ := three_zero_signs hc (h.three hl a L D) ha hb hs h₀ h₁ h₂ hz
  refine ⟨exp (l*x),exp (l*y),one_le_exp_iff.mpr (mul_pos h.lp hx).le,
    exp_lt_exp.mpr (mul_lt_mul_of_pos_left hy h.lp),?_⟩
  intro t ht hts
  simpa only [exp_lt_exp,exp_le_exp,mul_lt_mul_iff_right₀ h.lp,mul_le_mul_iff_right₀ h.lp]
    using he t ht hts


theorem six_exp : exp (20/23*6) ≤ 200 ∧ (11:ℝ) ≤ exp (12/5) := by
  have hu := exp_bound' (x := 15/23) (by norm_num) (by norm_num) (n := 6) (by decide)
  have hl := sum_le_exp_of_nonneg (x := 12/5) (by norm_num) 9
  have h₁ : exp (15/23) ≤ 193/100 := hu.trans
    (by norm_num [Finset.sum_range_succ,Nat.factorial])
  have h₂ : exp (30/23) ≤ (193/100)^2 :=
    double_exp h₁ (by norm_num) (by norm_num)
  have h₃ : exp (60/23) ≤ ((193/100)^2)^2 :=
    double_exp h₂ (by norm_num) (by norm_num)
  exact ⟨double_exp h₃ (by norm_num) (by norm_num),
    (by norm_num [Finset.sum_range_succ,Nat.factorial] at hl; linarith only [hl])⟩

theorem sample_six {u D a q : ℝ} (hu : Slope (20/23) u) (hu' : u ≤ 46/1000)
    (hd : 67/100 ≤ D) (hd' : D ≤ 68/100)
    (ha : a ≤ 208/100) (hm : 56/100 ≤ q^2) :
    res (ordinate (20/23) u D) q a (q^2*a^2-D^2) 6 < 0 := by
  have he : aff (20/23) u 6 ≤ exp (12/5) := by
    unfold aff
    have ht := mul_le_mul_of_nonneg_left six_exp.1 hu.up.le
    linarith only [ht,six_exp.2,hu']
  have hv : 1 ≤ aff (20/23) u 6 :=
    le_add_of_nonneg_right (mul_nonneg hu.up.le
      (sub_nonneg.mpr (one_le_exp_iff.mpr (by norm_num))))
  have h₀ := log_nonneg hv
  have h₁ := (log_le_iff_le_exp (hu.ap 6)).mpr he
  have h₂ : 0 ≤ 1+ordinate (20/23) u D 6 := by unfold ordinate; linarith only [h₀,hd']
  have h₃ : 1+ordinate (20/23) u D 6 ≤ 273/100 := by unfold ordinate; linarith only [h₁,hd]
  have h₄ := mul_le_mul hm (show (184:ℝ)/100 ≤ 6-2*a by linarith only [ha])
    (by norm_num) (sq_nonneg _)
  have h₅ := pow_le_pow_left₀ (by norm_num) hd 2
  unfold res
  linarith only [pow_le_pow_left₀ h₂ h₃ 2,h₄,h₅]

theorem residual_end {u D a q s : ℝ}
    (h : ordinate (20/23) u D s = -1+√(1-(q^2*a^2-D^2)+q^2*(s-a)^2))
    (hp : 0 ≤ 1-(q^2*a^2-D^2)+q^2*(s-a)^2) :
    res (ordinate (20/23) u D) q a (q^2*a^2-D^2) s = 0 := by
  unfold res
  rw [h]
  nlinarith only [sq_sqrt hp]


def Q (q a L t : ℝ) := 1-L+q^2*(t-a)^2

theorem Q_right {q a L x y : ℝ} (ha : a ≤ x) (hxy : x ≤ y) :
    Q q a L x ≤ Q q a L y := by
  unfold Q
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (sub_nonneg.mpr ha) (sub_le_sub hxy le_rfl) 2) (sq_nonneg q))

theorem sqrt_lower {q a L x y : ℝ} (hq : 0 ≤ q) (hl : 1 ≤ L)
    (ha : a ≤ x) (hxy : x ≤ y) (hp : 0 ≤ Q q a L x) :
    √(Q q a L x) + q*(y-x) ≤ √(Q q a L y) := by
  have hu : √(Q q a L x) ≤ q*(x-a) := by
    rw [sqrt_le_iff,mul_pow]
    exact ⟨mul_nonneg hq (sub_nonneg.mpr ha),by unfold Q; linarith only [hl]⟩
  have h₁ := mul_le_mul_of_nonneg_right hu (mul_nonneg hq (sub_nonneg.mpr hxy))
  have h₂ : (√(Q q a L x)+q*(y-x))^2 ≤ (√(Q q a L y))^2 := by
    rw [add_sq,sq_sqrt hp,sq_sqrt (hp.trans (Q_right ha hxy))]
    unfold Q at *
    linarith only [h₁]
  exact le_of_sq_le_sq h₂ (sqrt_nonneg _)

theorem sqrt_upper {q a L x y z : ℝ} (hq : 0 ≤ q) (hl : 1 ≤ L)
    (ha : a ≤ x) (hxy : x ≤ y) (hp : 0 < Q q a L x)
    (hz : q^2*(x-a) ≤ z*√(Q q a L x)) :
    √(Q q a L y) ≤ √(Q q a L x) + z*(y-x) := by
  have hu : √(Q q a L x) ≤ q*(x-a) := by
    rw [sqrt_le_iff,mul_pow]
    exact ⟨mul_nonneg hq (sub_nonneg.mpr ha),by unfold Q; linarith only [hl]⟩
  have hz₁ : q ≤ z := by
    apply le_of_mul_le_mul_right _ (sqrt_pos.mpr hp)
    linarith only [mul_le_mul_of_nonneg_left hu hq,hz]
  have h₁ := mul_le_mul_of_nonneg_right hz (sub_nonneg.mpr hxy)
  have h₂ := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hq hz₁ 2) (sq_nonneg (y-x))
  rw [sqrt_le_iff]
  refine ⟨add_nonneg (sqrt_nonneg _) (mul_nonneg (hq.trans hz₁) (sub_nonneg.mpr hxy)),?_⟩
  rw [add_sq,sq_sqrt hp.le]
  unfold Q at *
  linarith only [h₁,h₂]

theorem Slope.tangent {l u : ℝ} (h : Slope l u) (D : ℝ) {s t : ℝ} (ht : s ≤ t) :
    ordinate l u D s + grad l u s*(t-s) ≤ ordinate l u D t := by
  let g := fun x => ordinate l u D x - grad l u s*x
  have dg (x : ℝ) : HasDerivAt g (grad l u x-grad l u s) x := by
    convert (h.ord_d D x).sub ((hasDerivAt_id' x).const_mul (grad l u s)) using 1
    ring
  have hm : MonotoneOn g (Ici s) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici _)
      (fun x _ => (dg x).continuousAt.continuousWithinAt)
      (fun x _ => (dg x).differentiableAt.differentiableWithinAt)
    rw [interior_Ici]
    intro x hx
    rw [(dg x).deriv]
    exact sub_nonneg.mpr (h.grad_inc (mem_Ioi.mp hx)).le
  have h₁ := hm (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht) ht
  unfold g at h₁
  linarith


structure SampleBox (u D a q s : ℝ) : Prop where
  qpos : 0 ≤ q
  m₁ : 5611280559640315/10^16 ≤ q^2
  m₂ : q^2 ≤ 5611280559640316/10^16
  a₁ : 207759337304484/10^14 ≤ a
  a₂ : a ≤ 207759337304485/10^14
  d₁ : 67888915163714/10^14 ≤ D
  d₂ : D ≤ 67888915163715/10^14
  u₁ : 39/1000 ≤ 20/23*u
  u₂ : 20/23*u ≤ 394/10000
  s₁ : 9 ≤ s

theorem SampleBox.slope {u D a q s : ℝ} (h : SampleBox u D a q s) :
    Slope (20/23) u :=
  ⟨by norm_num,by linarith only [h.u₁],by linarith only [h.u₂]⟩

theorem SampleBox.loss_range {u D a q s : ℝ} (h : SampleBox u D a q s) :
    196/100 ≤ q^2*a^2-D^2 ∧ q^2*a^2-D^2 ≤ 3 := by
  have h₁ := (boxed_parameters h.qpos h.m₁ h.m₂ h.a₁ h.a₂ h.d₁ h.d₂).2.2
  have h₂ := mul_le_mul h.m₂ (pow_le_pow_left₀ (by linarith only [h.a₁]) h.a₂ 2)
    (sq_nonneg _) (by norm_num)
  exact ⟨h₁,by linarith only [h₂,sq_nonneg D]⟩

theorem SampleBox.large {u D a q s : ℝ} (h : SampleBox u D a q s) :
    20 ≤ q^2*(s-a)^2 := by
  have hp : (6:ℝ) ≤ s-a := by linarith only [h.a₂,h.s₁]
  exact (show (20:ℝ) ≤ (5611280559640315/10^16)*(6:ℝ)^2 by norm_num).trans
    (mul_le_mul h.m₁ (pow_le_pow_left₀ (by norm_num) hp 2) (by norm_num) (sq_nonneg _))

theorem SampleBox.pos {u D a q s : ℝ} (h : SampleBox u D a q s) :
    0 < Q q a (q^2*a^2-D^2) s := by
  unfold Q
  linarith only [h.large,h.loss_range.2]

theorem SampleBox.drop {u D a q s : ℝ} (h : SampleBox u D a q s) :
    q^2*(s-a) < grad (20/23) u s * √(Q q a (q^2*a^2-D^2) s) := by
  have h₀ : (500:ℝ) ≤ exp (20/23*s) := by
    have hz := sum_le_exp_of_nonneg (x := 7) (by norm_num) 10
    apply le_trans _ (exp_le_exp.mpr (show 7 ≤ (20/23)*s by linarith only [h.s₁]))
    exact (by norm_num [Finset.sum_range_succ,Nat.factorial] at hz; linarith only [hz])
  have h₁ : (4:ℝ)/5 < grad (20/23) u s := by
    unfold grad
    apply (lt_div_iff₀ (h.slope.ap s)).mpr
    have hu := mul_le_mul_of_nonneg_left h₀ h.slope.up.le
    unfold aff
    linarith only [hu,h.u₁]
  have h₂ := mul_lt_mul_of_pos_right h₁ (sqrt_pos.mpr h.pos)
  apply lt_trans _ h₂
  have hh : (q^2*(s-a))^2 < (4/5*√(Q q a (q^2*a^2-D^2) s))^2 := by
    rw [mul_pow (4/5:ℝ),sq_sqrt h.pos.le]
    have hu := mul_le_mul_of_nonneg_right (show q^2 ≤ 57/100 by linarith only [h.m₂])
      (mul_nonneg (sq_nonneg q) (sq_nonneg (s-a)))
    unfold Q
    linarith only [hu,h.large,h.loss_range.2]
  by_contra! he
  exact not_le.mpr hh (pow_le_pow_left₀ (by positivity) he 2)

theorem SampleBox.high {u D a q s : ℝ} (h : SampleBox u D a q s) :
    39/1000 ≤ q := by nlinarith only [h.qpos,h.m₁]


/-- Piecewise formula, with continuity at the join encoded by giving
    both formulas on the closed sides. -/
structure Joined (f : ℝ → ℝ) (u D a q s : ℝ) : Prop extends SampleBox u D a q s where
  left : ∀ t : ℝ, 0 ≤ t → t ≤ s → f t = ordinate (20/23) u D t
  right : ∀ t : ℝ, s ≤ t → f t = -1+√(Q q a (q^2*a^2-D^2) t)

theorem Joined.init {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    f 0 = -D := by
  rw [h.left 0 le_rfl (by linarith only [h.s₁])]
  simp [ordinate,aff]

theorem Joined.major {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s)
    {t : ℝ} (ht : 0 ≤ t) : f t ≤ ordinate (20/23) u D t := by
  rcases le_total t s with h₁|h₁
  · exact (h.left t ht h₁).le
  have h₂ := sqrt_upper h.qpos (by linarith only [h.toSampleBox.loss_range.1] : 1 ≤ q^2*a^2-D^2)
    (by linarith only [h.a₂,h.s₁] : a ≤ s) h₁ h.toSampleBox.pos h.toSampleBox.drop.le
  have e := (h.left s (by linarith only [h.s₁]) le_rfl).symm.trans (h.right s le_rfl)
  rw [h.right _ h₁]
  linarith only [e,h₂,h.toSampleBox.slope.tangent D h₁]

theorem Joined.increase {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s)
    {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) : f x + 39/1000*(y-x) ≤ f y := by
  have h₁ : a ≤ s := by linarith only [h.s₁,h.a₂]
  have left {t : ℝ} (hxt : x ≤ t) (ht : t ≤ s) :
      f x + 39/1000*(t-x) ≤ f t := by
    rw [h.left x hx (hxt.trans ht),h.left t (hx.trans hxt) ht]
    have hlow : 39/1000 ≤ grad (20/23) u x := by
      apply le_trans _ (h.toSampleBox.slope.grad_inc.monotone hx)
      simpa [grad,aff] using h.u₁
    linarith only [mul_le_mul_of_nonneg_right hlow (sub_nonneg.mpr hxt),
      h.toSampleBox.slope.tangent D hxt]
  have right {t : ℝ} (ht : s ≤ t) (hty : t ≤ y) :
      f t + 39/1000*(y-t) ≤ f y := by
    rw [h.right _ ht,h.right _ (ht.trans hty)]
    have hi := sqrt_lower h.qpos (by linarith only [h.toSampleBox.loss_range.1] : 1 ≤ q^2*a^2-D^2)
      (h₁.trans ht) hty (h.toSampleBox.pos.le.trans (Q_right h₁ ht))
    linarith only [mul_le_mul_of_nonneg_right h.toSampleBox.high (sub_nonneg.mpr hty),hi]
  rcases le_total y s with e|e
  · exact left hxy e
  rcases le_total s x with g|g
  · exact right g hxy
  linarith only [left g le_rfl,right le_rfl e]

theorem Joined.lower {f v : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : Joined f u D a q s) (hz : 0 < Z)
    (hl : ∀ t : ℝ, 0 ≤ t → v t = exp (f t-t)/Z)
    (x t : ℝ) (hx : 0 ≤ x) (ht : 0 ≤ t) :
    exp (-(961/1000*x))*v t ≤ v (t+x) := by
  rw [hl t ht,hl _ (add_nonneg ht hx),← mul_div_assoc,← exp_add]
  apply div_le_div_of_nonneg_right _ hz.le
  exact exp_le_exp.mpr (by linarith only [h.increase ht (le_add_of_nonneg_right hx)])


theorem Joined.signs {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    ∃ X Y : ℝ, 1 ≤ X ∧ X < Y ∧ ∀ t : ℝ, 0 < t →
    (exp ((1-3/23)*t) < X ∨ Y < exp ((1-3/23)*t) →
      res f q a (q^2*a^2-D^2) t ≤ 0) ∧
    (X ≤ exp ((1-3/23)*t) → exp ((1-3/23)*t) ≤ Y →
      0 ≤ res f q a (q^2*a^2-D^2) t) := by
  let box := h.toSampleBox
  have h₀ : res (ordinate (20/23) u D) q a (q^2*a^2-D^2) 0 < 0 := by
    simp [res,ordinate,aff]
    linarith only [h.d₁]
  have h₁ : 0 < res (ordinate (20/23) u D) q a (q^2*a^2-D^2) a := by
    simp only [res,sub_self,zero_pow (by decide : 2 ≠ 0),mul_zero,sub_zero]
    linarith only [sq_nonneg (1+ordinate (20/23) u D a),box.loss_range.1]
  have h₂ := sample_six box.slope (by linarith only [h.u₂])
    (by linarith only [h.d₁] : 67/100 ≤ D) (by linarith only [h.d₂])
    (by linarith only [h.a₂] : a ≤ 208/100) (by linarith only [h.m₁] : 56/100 ≤ q^2)
  have he := (h.left s (by linarith only [h.s₁]) le_rfl).symm.trans (h.right s le_rfl)
  have hz := residual_end he box.pos.le
  obtain ⟨X,Y,hX,hY,he'⟩ := box.slope.prefix_sign
    (show q^2 < (20/23:ℝ)^2 by linarith only [h.m₂]) (by linarith only [h.a₁] : 0 < a)
    (by linarith only [h.a₂] : a < 6) (by linarith only [h.s₁] : 6 < s) h₀ h₁ h₂ hz
  refine ⟨X,Y,hX,hY,?_⟩
  intro t ht
  rcases le_total t s with hx|hx
  · have hy := he' t ht hx
    rw [show (1-3/23:ℝ) = 20/23 by norm_num]
    unfold res at hy ⊢
    rw [h.left t ht.le hx]
    exact hy
  have hp := box.pos.le.trans (Q_right (by linarith only [h.s₁,h.a₂] : a ≤ s) hx)
  have heq : res f q a (q^2*a^2-D^2) t = 0 := by
    unfold res
    rw [h.right t hx]
    have he := sq_sqrt hp
    unfold Q at *
    linarith only [he]
  rw [heq]
  exact ⟨fun _ => le_rfl,fun _ _ => le_rfl⟩


theorem tail_exponential {B : ℝ} (hb : 0 < B) :
    IntegrableOn (fun x => exp (-(B*x))) (Ioi 0) ∧
    tail (fun x => exp (-(B*x))) 0 = 1/B := by
  let A := fun x => exp (-(B*x))/B
  have hd (x : ℝ) : HasDerivAt A (-exp (-(B*x))) x := by
    convert (((hasDerivAt_id' x).const_mul B).neg.exp.div_const B) using 1
    simp only [Pi.neg_apply]
    field_simp
  have ht : Tendsto A atTop (𝓝 0) := by
    have h₁ : Tendsto (fun x : ℝ => exp (-(B*x))) atTop (𝓝 0) :=
      tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop hb))
    simpa [A] using h₁.div_const B
  have hn : ∀ x ∈ Ioi (0:ℝ), -exp (-(B*x)) ≤ 0 := fun _ _ => neg_nonpos.mpr (exp_pos _).le
  have hi := integrableOn_Ioi_deriv_of_nonpos' (fun x _ => hd x) hn ht
  have he := integral_Ioi_of_hasDerivAt_of_nonpos' (fun x _ => hd x) hn ht
  rw [integral_neg,zero_sub] at he
  exact ⟨by simpa using hi.neg,by simpa [tail,A] using neg_injective he⟩

theorem Joined.mass_bound {f v : ℝ → ℝ} {u D a q s Z : ℝ} (h : Joined f u D a q s)
    (hz : 0 < Z) (hl : ∀ t : ℝ, 0 ≤ t → v t = exp (f t-t)/Z)
    (hv : IntegrableOn v (Ioi 0)) (hn : tail v 0 = 1) :
    Z*exp D ≤ 1303/1000 := by
  have he : IntegrableOn (fun t => exp (-t)) (Ioi 0) ∧
      tail (fun t => exp (-t)) 0 = 1 := by simpa using tail_exponential (B := 1) one_pos
  have hb := tail_exponential (B := 3/23) (by norm_num)
  have i₁ := he.1.const_mul (1-u)
  have i₂ := hb.1.const_mul u
  have hy := integral_mono_ae (hv.const_mul (Z*exp D)) (i₁.add i₂) (by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
    change Z*exp D*v t ≤ (1-u)*exp (-t)+u*exp (-(3/23*t))
    have ht₁ := (mem_Ioi.mp ht).le
    have hp := exp_le_exp.mpr (h.major ht₁)
    unfold ordinate at hp
    rw [exp_sub,exp_log (h.toSampleBox.slope.ap t)] at hp
    have hc := mul_le_mul_of_nonneg_right ((le_div_iff₀ (exp_pos _)).mp hp) (exp_pos (-t)).le
    rw [hl t ht₁,sub_eq_add_neg,exp_add,← exp_switch,show (1-3/23:ℝ)=20/23 by norm_num]
    unfold aff at hc
    rw [show Z*exp D*(exp (f t)*exp (-t)/Z) = exp (f t)*exp D*exp (-t) by field_simp]
    linarith only [hc])
  erw [integral_const_mul,integral_add i₁ i₂,integral_const_mul,integral_const_mul] at hy
  change Z*exp D*tail v 0 ≤ (1-u)*tail (fun t => exp (-t)) 0 +
    u*tail (fun t => exp (-(3/23*t))) 0 at hy
  rw [hn,he.2,hb.2] at hy
  linarith only [hy,h.u₂]


theorem Joined.res_right {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s)
    {t : ℝ} (ht : s ≤ t) : res f q a (q^2*a^2-D^2) t = 0 := by
  have hp := h.toSampleBox.pos.le.trans (Q_right
    (by linarith only [h.s₁,h.a₂] : a ≤ s) ht)
  unfold res
  rw [h.right t ht]
  have he := sq_sqrt hp
  unfold Q at *
  linarith only [he]

theorem Joined.fbound {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s)
    {t : ℝ} (ht : 0 ≤ t) : -D ≤ f t ∧ f t ≤ 20/23*t := by
  have hx := h.increase le_rfl ht
  rw [h.init] at hx
  refine ⟨by linarith only [hx,ht],(h.major ht).trans ?_⟩
  have hu := h.toSampleBox.slope
  have hz : aff (20/23) u t ≤ exp (20/23*t) := by
    unfold aff
    have he := one_le_exp_iff.mpr (mul_nonneg (by norm_num : (0:ℝ) ≤ 20/23) ht)
    linarith only [mul_nonneg (sub_nonneg.mpr hu.ul.le) (sub_nonneg.mpr he)]
  unfold ordinate
  have hv := (log_le_iff_le_exp (hu.ap t)).mpr hz
  linarith only [hv,h.d₁]

theorem Joined.flux_limit {f v : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : Joined f u D a q s) (hz : 0 < Z)
    (hl : ∀ t : ℝ, 0 ≤ t → v t = exp (f t-t)/Z) :
    Tendsto (fun t => v t*f t) atTop (𝓝 0) := by
  have hu : Tendsto (fun t : ℝ => (3/23)*t) atTop atTop :=
    tendsto_id.const_mul_atTop (by norm_num : (0:ℝ) < 3/23)
  have ht : Tendsto (fun t : ℝ => (1+t)*(exp (-(3/23*t))/Z)) atTop (𝓝 0) := by
    have h₁ : Tendsto (fun t : ℝ => exp (-(3/23*t))) atTop (𝓝 0) :=
      tendsto_exp_neg_atTop_nhds_zero.comp hu
    have h₂ : Tendsto (fun t : ℝ => (3/23*t)^1 * exp (-(3/23*t))) atTop (𝓝 0) :=
      (tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp hu
    have h₃ := (h₁.add (h₂.const_mul (23/3))).div_const Z
    rw [mul_zero,add_zero,zero_div] at h₃
    apply h₃.congr'
    filter_upwards with x
    ring
  rw [tendsto_zero_iff_norm_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ ht
  filter_upwards [eventually_ge_atTop (0:ℝ)] with t ht
  have hf := h.fbound ht
  have h₀ := div_pos (exp_pos (f t-t)) hz
  rw [hl t ht,Real.norm_eq_abs,abs_mul,abs_of_pos h₀,mul_comm]
  exact mul_le_mul (abs_le.mpr
    ⟨by linarith only [ht,hf.1,h.d₂],by linarith only [ht,hf.2]⟩)
    (div_le_div_of_nonneg_right (exp_le_exp.mpr (by linarith only [hf.2])) hz.le)
    h₀.le (by linarith)

theorem Joined.diff_left {f : ℝ → ℝ} {u D a q s t : ℝ}
    (h : Joined f u D a q s) (ht : 0 < t) (hx : t < s) :
    HasDerivAt f (grad (20/23) u t) t := by
  apply (h.toSampleBox.slope.ord_d D t).congr_of_eventuallyEq
  filter_upwards [Ioo_mem_nhds ht hx] with x hh
  exact h.left x hh.1.le hh.2.le

theorem Joined.diff_right {f : ℝ → ℝ} {u D a q s t : ℝ}
    (h : Joined f u D a q s) (hx : s < t) :
    ∃ d : ℝ, HasDerivAt f d t := by
  have he : f =ᶠ[𝓝 t] fun x => -1+√(Q q a (q^2*a^2-D^2) x) := by
    filter_upwards [Ioi_mem_nhds hx] with x hh
    exact h.right _ (mem_Ioi.mp hh).le
  have hp := h.toSampleBox.pos.trans_le (Q_right
    (by linarith only [h.s₁,h.a₂] : a ≤ s) hx.le)
  have hd : DifferentiableAt ℝ (Q q a (q^2*a^2-D^2)) t := by unfold Q; fun_prop
  exact ⟨_,((hd.hasDerivAt.sqrt hp.ne').const_add (-1)).congr_of_eventuallyEq he⟩


theorem Joined.cont {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    ContinuousOn f (Ici 0) := by
  have ht : Continuous (ordinate (20/23) u D) :=
    continuous_iff_continuousAt.mpr fun t => (h.toSampleBox.slope.ord_d D t).continuousAt
  have hu : Continuous (fun t => -1+√(Q q a (q^2*a^2-D^2) t)) := by unfold Q; fun_prop
  rw [← Icc_union_Ici_eq_Ici (by linarith only [h.s₁] : 0 ≤ s)]
  exact ContinuousOn.union_of_isClosed
    (ht.continuousOn.congr (fun _ ht => h.left _ ht.1 ht.2))
    (hu.continuousOn.congr (fun _ ht => h.right _ ht)) isClosed_Icc isClosed_Ici

def flux (v f : ℝ → ℝ) (q a L t : ℝ) :=
  v t*(f t^2+L-q^2*(t-a)^2)

theorem flux_deriv {v f : ℝ → ℝ} {x Z d q a L : ℝ}
    (hx : 0 < x) (he : ∀ t : ℝ, 0 ≤ t → v t = exp (f t-t)/Z)
    (hd : HasDerivAt f d x) :
    HasDerivAt (flux v f q a L)
      ((v x*(d-1))*res f q a L x+2*(v x*f x)-2*q^2*(v x*(x-a))) x := by
  have hv : HasDerivAt v (v x*(d-1)) x := by
    have hh := ((hd.sub (hasDerivAt_id' x)).exp.div_const Z)
    rw [he x hx.le]
    rw [show exp (f x-x)/Z*(d-1) = exp ((f-(id : ℝ → ℝ)) x)*(d-1)/Z by
      simp only [Pi.sub_apply,id_eq]; ring]
    apply hh.congr_of_eventuallyEq
    filter_upwards [Ioi_mem_nhds hx] with t ht
    exact he _ (mem_Ioi.mp ht).le
  convert hv.mul (((hd.pow 2).add_const L).sub
    ((((hasDerivAt_id' x).sub_const a).pow 2).const_mul (q^2))) using 1
  · rfl
  unfold res
  simp only [Pi.sub_apply,Pi.pow_apply]
  ring

theorem flux_integral {F G : ℝ → ℝ} {s : ℝ}
    (hs : 0 ≤ s) (hc : ContinuousOn F (Ici 0)) (hi : IntegrableOn G (Ioi 0))
    (he : ∀ t, 0 < t → t ≠ s → HasDerivAt F (G t) t)
    (hz : F 0 = 0) (ht : Tendsto F atTop (𝓝 0)) : tail G 0 = 0 := by
  have hd := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hs (hc.mono Icc_subset_Ici_self)
    (fun t hh => he t hh.1 hh.2.ne)
    ((intervalIntegrable_iff_integrableOn_Ioc_of_le hs).mpr
      (hi.mono_set (show Ioc 0 s ⊆ Ioi 0 from fun _ h => h.1)))
  have hb : tail G s = 0-F s :=
    integral_Ioi_of_hasDerivAt_of_tendsto
      ((hc s (mem_Ici.mpr hs)).mono (Ici_subset_Ici.mpr hs))
      (fun t hh => he t (hs.trans_lt hh) (mem_Ioi.mp hh).ne')
      (hi.mono_set (Ioi_subset_Ioi hs)) ht
  linarith [split_tail hi hs]


/- Automatic moment hypotheses, including at a vanishing intercept. -/
theorem exponential_amplitude {d : ℝ} (hd : 0 < d) (x : ℝ) :
    1+x^2 ≤ (1+2/d^2)*exp (d*|x|) := by
  have hx := mul_nonneg hd.le (abs_nonneg x)
  have he := sum_le_exp_of_nonneg hx 3
  norm_num [Finset.sum_range_succ,Nat.factorial] at he
  have hp : d^2*x^2 ≤ 2*exp (d*|x|) := by
    rw [mul_pow,sq_abs] at he
    linarith only [he,hx]
  have hb : x^2 ≤ 2/d^2*exp (d*|x|) := by
    rw [div_mul_eq_mul_div]
    apply (le_div_iff₀ (by positivity)).mpr
    linarith only [hp]
  linarith only [hb,one_le_exp_iff.mpr hx]

theorem dominated_terms {w U : ℝ → ℝ} {c d : ℝ} (hd : 0 < d)
    (hw : ContinuousOn w (Ioi 0)) (hu : ContinuousOn U (Ioi 0))
    (hp : ∀ t, 0 < t → 0 < w t)
    (hb : ∀ t, 0 < t → w t*exp (d*|U t|) ≤ c*exp (-(d*t))) :
    Moments w U := by
  have hm := (tail_exponential hd).1.const_mul ((1+2/d^2)*c)
  have ht (F : ℝ → ℝ) (hF : ContinuousOn F (Ioi 0))
      (hle : ∀ t, 0 < t → |F t| ≤ w t*(1+U t^2)) : IntegrableOn F (Ioi 0) := by
    refine hm.mono' (hF.aestronglyMeasurable measurableSet_Ioi) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    have h₁ := mul_le_mul_of_nonneg_left (exponential_amplitude hd (U x)) (hp _ hx).le
    have h₂ := mul_le_mul_of_nonneg_left (hb x hx) (show 0 ≤ 1+2/d^2 by positivity)
    change ‖F x‖ ≤ (1+2/d^2)*c*exp (-(d*x))
    rw [Real.norm_eq_abs]
    linarith only [hle x hx,h₁,h₂]
  have hi := ht w hw (by
    intro t h
    rw [abs_of_pos (hp _ h)]
    exact le_mul_of_one_le_right (hp _ h).le (le_add_of_nonneg_right (sq_nonneg _)))
  refine ⟨hi,ht _ (hw.mul hu) ?_,ht _ (hw.mul (hu.pow 2)) ?_,hw,hu,hp,?_⟩
  · intro t h
    rw [abs_mul,abs_of_pos (hp _ h)]
    apply mul_le_mul_of_nonneg_left _ (hp _ h).le
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (U t-1),sq_nonneg (U t+1)]
  · intro t h
    rw [abs_mul,abs_of_pos (hp _ h),abs_of_nonneg (sq_nonneg _)]
    exact mul_le_mul_of_nonneg_left (by linarith) (hp _ h).le
  intro t h
  have hn : 0 ≤ᵐ[volume.restrict (Ioi t)] w := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    exact (hp _ (h.trans_lt hx)).le
  apply (setIntegral_pos_iff_support_of_nonneg_ae hn (hi.mono_set (Ioi_subset_Ioi h))).mpr
  have he : Function.support w ∩ Ioi t = Ioi t := by
    exact inter_eq_right.mpr (fun _ hx => (hp _ (h.trans_lt hx)).ne')
  rw [he,volume_Ioi]
  exact ENNReal.zero_lt_top


theorem both_moments {w J : ℝ → ℝ} {B c M : ℝ} (hB : 0 < B) (hb : B < 1)
    (hc : 0 < c) (hM : 0 ≤ M) (hu : ContinuousOn J (Ioi 0))
    (hl : ∀ t, 0 < t → w t = c*exp (J t-t))
    (hp : ∀ t, 0 < t → J t ≤ M+(1-B)*t) :
    Moments w id ∧ Moments w J := by
  have hw' : ContinuousOn (fun t => c * exp (J t-t)) (Ioi 0) :=
    continuousOn_const.mul (continuous_exp.comp_continuousOn (hu.sub continuousOn_id))
  have hw := hw'.congr (fun x hx => hl x hx)
  have ha : ∀ t, 0 < t → 0 < w t := by
    intro t ht
    rw [hl t ht]
    exact mul_pos hc (exp_pos _)
  have bound (t y : ℝ) (ht : 0 < t) (hy : J t-t+B/2*|y| ≤ 2*M+ -(B/2*t)) :
      w t*exp (B/2*|y|) ≤ (c*exp (2*M))*exp (-(B/2*t)) := by
    rw [hl _ ht,mul_assoc,mul_assoc,← exp_add,← exp_add]
    exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr hy) hc.le
  refine ⟨dominated_terms (half_pos hB) hw continuousOn_id ha
      (fun t ht => bound t (id t) ht ?_),
    dominated_terms (half_pos hB) hw hu ha (fun t ht => bound t (J t) ht ?_)⟩
  · rw [id_eq,abs_of_pos ht]
    linarith [hp t ht]
  rcases le_total 0 (J t) with he|he
  · rw [abs_of_nonneg he]
    have h₁ := mul_le_mul_of_nonneg_left (hp t ht) hB.le
    have h₂ := mul_le_mul_of_nonneg_right hb.le hM
    linarith only [hp t ht,h₁,h₂,mul_nonneg (sq_nonneg B) ht.le,hM]
  rw [abs_of_nonpos he]
  linarith only [hM,he,ht,
    mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hb.le) he,
    mul_nonneg (sub_nonneg.mpr hb.le) ht.le]


def radius (R : ℝ → ℝ) (B t : ℝ) := R (exp ((1-B)*t)-1)

theorem radius_positive {R : ℝ → ℝ} (hc : ConcaveOn ℝ (Ici 0) R)
    (hm : MonotoneOn R (Ici 0)) (hr : 0 ≤ R 0)
    (hn : ∃ y, 0 ≤ y ∧ 0 < R y) {x : ℝ} (hx : 0 < x) : 0 < R x := by
  obtain ⟨y,hy,hpy⟩ := hn
  rcases le_total y x with h|h
  · exact hpy.trans_le (hm hy hx.le h)
  exact pos_of_mul_pos_left
    ((mul_pos hpy hx).trans_le (concave_ratio hc hr hx h)) hy

/-- No moment assumptions on the radius and no continuity beyond the
    right limit at zero. Normalization fixes only the density scale. -/
theorem admissible {B c : ℝ} {R : ℝ → ℝ}
    (hB : 0 < B) (hb : B < 1) (hp : 0 < c)
    (hc : ConcaveOn ℝ (Ici 0) R) (hm : MonotoneOn R (Ici 0))
    (hr : 0 ≤ R 0) (ht : ContinuousWithinAt R (Ici 0) 0)
    (hne : ∃ y, 0 ≤ y ∧ 0 < R y)
    (hn : tail (layer R B c) 0 = 1) :
    Opponent (layer R B c) (radius R B) B c := by
  have hv {x : ℝ} (hx : 0 < x) := radius_positive hc hm hr hne hx
  have hur : ∀ t : ℝ, 0 < t → 0 < radius R B t :=
    fun t ht => hv (sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos (sub_pos.mpr hb) ht)))
  have h₀ : 0 ≤ radius R B 0 := by simpa [radius] using hr
  have hj : ContinuousWithinAt (radius R B) (Ici 0) 0 := by
    let g := fun t => exp ((1-B)*t)-1
    have he : g 0=0 := by simp [g]
    have hd : ContinuousWithinAt R (Ici 0) (g 0) := by rwa [he]
    have hg : Continuous g := by unfold g; fun_prop
    exact hd.comp hg.continuousWithinAt
      (fun t ht => sub_nonneg.mpr (one_le_exp_iff.mpr
        (mul_nonneg (sub_nonneg.mpr hb.le) ht)))
  have hlog : ContinuousOn (log ∘ radius R B) (Ioi 0) := by
    have hR : ContinuousOn R (Ioi 0) := by simpa using hc.continuousOn_interior
    have hg : Continuous (fun t => exp ((1-B)*t)-1) := by fun_prop
    have hh : ContinuousOn (radius R B) (Ioi 0) :=
      hR.comp hg.continuousOn (fun t ht =>
        sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos (sub_pos.mpr hb) ht)))
    exact hh.log (fun t ht => (hur t ht).ne')
  have hi : 0 < R 1 := hv zero_lt_one
  have h₁ : 0 ≤ log (1+R 1) := log_nonneg (le_add_of_nonneg_right hi.le)
  have hs : ∀ t, 0 < t → (log ∘ radius R B) t ≤ log (1+R 1)+(1-B)*t := by
    intro t hp
    let x := exp ((1-B)*t)
    have hx : 1 < x := one_lt_exp_iff.mpr (mul_pos (sub_pos.mpr hb) hp)
    apply (log_le_iff_le_exp (hur t hp)).mpr
    rw [exp_add,exp_log (by positivity : 0 < 1+R 1)]
    have h₂ : R (x-1) ≤ R x := hm (mem_Ici.mpr (by linarith))
      (mem_Ici.mpr (by linarith)) (by linarith)
    change R (x-1) ≤ (1+R 1)*x
    linarith only [concave_ratio hc hr zero_lt_one hx.le,hx,h₂]
  have hl : ∀ t : ℝ, 0 < t → layer R B c t = c*exp ((log ∘ radius R B) t-t) := by
    intro t h
    rw [Function.comp_apply,sub_eq_add_neg,exp_add,exp_log (hur t h)]
    change c*exp (-t)*radius R B t = _
    ring
  have hpair := both_moments hB hb hp h₁ hlog hl hs
  exact ⟨hB,hb,hp,⟨R,hc,hm,fun _ => rfl⟩,fun _ => rfl,hn,hpair.2,hpair.1,hur,h₀,hj⟩


structure LocalRows (v f : ℝ → ℝ) (u D a q s Z : ℝ) : Prop
    extends Joined f u D a q s where
  zp : 0 < Z
  law : ∀ t : ℝ, 0 ≤ t → v t = exp (f t-t)/Z
  norm : tail v 0 = 1
  mean : raw v id 0 = a
  variance : V v id 0 = 9817/1000
  m₁_zero : tail (fun t => exp (-t)*res f q a (q^2*a^2-D^2) t) 0 = 0
  m₂_zero : tail (fun t => exp (-(3/23*t))*res f q a (q^2*a^2-D^2) t) 0 = 0

theorem Joined.test_int {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s)
    (B : ℝ) :
    IntegrableOn (fun t => exp (-(B*t))*res f q a (q^2*a^2-D^2) t) (Ioi 0) := by
  let F := fun t => exp (-(B*t))*res f q a (q^2*a^2-D^2) t
  have hr : ContinuousOn (res f q a (q^2*a^2-D^2)) (Ici 0) :=
    (((h.cont.pow 2).add (continuousOn_const.mul h.cont)).add continuousOn_const).sub
      (continuousOn_const.mul ((continuousOn_id.sub continuousOn_const).pow 2))
  have ht : ContinuousOn F (Ici 0) :=
    (by fun_prop : Continuous (fun t => exp (-(B*t)))).continuousOn.mul hr
  have h₁ : IntegrableOn F (Ioc 0 s) :=
    ((ht.mono Icc_subset_Ici_self).integrableOn_Icc).mono_set Ioc_subset_Icc_self
  have h₂ : IntegrableOn F (Ioi s) := by
    apply integrableOn_zero.congr_fun _ measurableSet_Ioi
    intro x hx
    simp [F,h.res_right (mem_Ioi.mp hx).le]
  rw [← Ioc_union_Ioi_eq_Ioi (show 0 ≤ s by linarith only [h.s₁])]
  exact integrableOn_union.mpr ⟨h₁,h₂⟩

theorem LocalRows.sign_test {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) : TwoChanges (res f q a (q^2*a^2-D^2)) (3/23) :=
  ⟨by simpa using h.toJoined.test_int 1,h.toJoined.test_int _,h.m₁_zero,h.m₂_zero,
    h.toJoined.signs⟩

theorem LocalRows.moments {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) : Moments v id ∧ Moments v f := by
  refine both_moments (B := 3/23) (c := 1/Z) (M := 0) (by norm_num) (by norm_num)
    (one_div_pos.mpr h.zp) le_rfl (h.toJoined.cont.mono Ioi_subset_Ici_self) ?_ ?_
  · intro t ht
    rw [h.law t ht.le]
    ring
  intro t ht
  rw [zero_add,show (1-3/23:ℝ)=20/23 by norm_num]
  exact (h.toJoined.fbound ht.le).2

theorem LocalRows.v_cont {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) : ContinuousOn v (Ici 0) := by
  have hh : ContinuousOn (fun t => exp (f t-t)/Z) (Ici 0) :=
    (continuous_exp.comp_continuousOn (h.toJoined.cont.sub continuousOn_id)).div_const Z
  exact hh.congr (fun x hx => h.law x hx)


def residualAtom (B : ℝ) (F : ℝ → ℝ) (t : ℝ) := exp (-(B*t))*F t

theorem TwoChanges.multiple {F : ℝ → ℝ} {b : ℝ}
    (h : TwoChanges F b) (x y : ℝ) :
    IntegrableOn (fun t => x*residualAtom 1 F t+y*residualAtom b F t) (Ioi 0) ∧
    tail (fun t => x*residualAtom 1 F t+y*residualAtom b F t) 0 = 0 := by
  simp only [residualAtom,one_mul]
  have i₁ := h.i₁.const_mul x
  have i₂ := h.i₂.const_mul y
  refine ⟨i₁.add i₂,?_⟩
  unfold tail
  erw [integral_add i₁ i₂,integral_const_mul,integral_const_mul]
  have e₁ := h.m₁
  have e₂ := h.m₂
  unfold tail at e₁ e₂
  rw [e₁,e₂,mul_zero,mul_zero,add_zero]

theorem LocalRows.left_law {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) (t : ℝ) (ht : 0 ≤ t) (hx : t ≤ s) :
    v t = exp (-D)/Z * exp (-t)*aff (20/23) u t := by
  rw [h.law t ht,h.left t ht hx]
  unfold ordinate
  rw [sub_eq_add_neg,sub_eq_add_neg,exp_add,exp_add,
      exp_log (h.toJoined.toSampleBox.slope.ap _)]
  ring

theorem LocalRows.left_deriv_factor {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) (t : ℝ) (ht : 0 ≤ t) (hx : t ≤ s) :
    v t*(grad (20/23) u t-1) =
      (exp (-D)/Z*(u-1))*exp (-t) + (exp (-D)/Z*(-(3/23)*u))*exp (-(3/23*t)) := by
  rw [h.left_law t ht hx,← exp_switch,show (1-3/23:ℝ)=20/23 by norm_num]
  have hh := h.toJoined.toSampleBox.slope.ap t
  unfold grad
  rw [mul_sub,mul_one,mul_assoc (_*_),mul_div_cancel₀ _ hh.ne']
  unfold aff
  ring

theorem LocalRows.res_zero {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) :
    tail (fun t => v t*res f q a (q^2*a^2-D^2) t) 0 = 0 := by
  let A := res f q a (q^2*a^2-D^2)
  let c := exp (-D)/Z
  have he := (h.sign_test.multiple (c*(1-u)) (c*u)).2
  apply Eq.trans _ he
  unfold tail
  apply integral_congr_ae
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with t ht
  change v t*A t =
    c*(1-u)*residualAtom 1 A t+c*u*residualAtom (3/23) A t
  unfold residualAtom
  rw [one_mul]
  rcases le_total t s with ht'|ht'
  · rw [h.left_law t (mem_Ioi.mp ht).le ht',← exp_switch,
      show (1-3/23:ℝ)=20/23 by norm_num]
    unfold aff c
    ring
  have h₀ : A t = 0 := h.toJoined.res_right ht'
  rw [h₀]
  ring


def combo (F : ℝ → ℝ) (x y t : ℝ) :=
  x*residualAtom 1 F t+y*residualAtom (3/23) F t
def drift (v f : ℝ → ℝ) (u D a q Z t : ℝ) :=
  combo (res f q a (q^2*a^2-D^2)) (exp (-D)/Z*(u-1)) (exp (-D)/Z*(-(3/23)*u)) t +
  2*(v t*f t)-2*q^2*(v t*(t-a))

theorem LocalRows.derivative {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) (t : ℝ) (ht : 0 < t) (hx : t ≠ s) :
    HasDerivAt (flux v f q a (q^2*a^2-D^2)) (drift v f u D a q Z t) t := by
  rcases hx.lt_or_gt with h₁|h₁
  · have hd := flux_deriv (q := q) (a := a) (L := q^2*a^2-D^2)
      ht h.law (h.toJoined.diff_left ht h₁)
    rw [h.left_deriv_factor t ht.le h₁.le] at hd
    unfold drift combo residualAtom
    rw [one_mul]
    convert hd using 1
    ring
  obtain ⟨d,hd⟩ := h.toJoined.diff_right h₁
  have he := flux_deriv (q := q) (a := a) (L := q^2*a^2-D^2) ht h.law hd
  unfold drift combo residualAtom
  rw [h.toJoined.res_right h₁.le] at he ⊢
  convert he using 1
  ring

theorem LocalRows.drift_integral {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) :
    IntegrableOn (drift v f u D a q Z) (Ioi 0) ∧
    tail (drift v f u D a q Z) 0 = 2*raw v f 0 := by
  let x := exp (-D)/Z*(u-1)
  let y := exp (-D)/Z*(-(3/23)*u)
  let F := combo (res f q a (q^2*a^2-D^2)) x y
  have ht := h.moments.1
  have hj := h.moments.2
  have h₁ : IntegrableOn F (Ioi 0) ∧ tail F 0 = 0 := h.sign_test.multiple x y
  have h₂ := hj.i₁.const_mul 2
  have h₃ := ht.iw.const_mul a
  have h₄ := (ht.i₁.sub h₃).const_mul (2*q^2)
  have eq : drift v f u D a q Z =
      fun t => F t+2*(v t*f t)-2*q^2*(v t*id t-a*v t) := by
    ext t
    change F t+2*(v t*f t)-2*q^2*(v t*(t-a)) = _
    rw [id_eq]
    ring
  rw [eq]
  refine ⟨(h₁.1.add h₂).sub h₄,?_⟩
  unfold tail
  erw [integral_sub (h₁.1.add h₂) h₄,integral_add h₁.1 h₂,integral_const_mul,
    integral_const_mul,integral_sub ht.i₁ h₃,integral_const_mul]
  change tail F 0+2*raw v f 0-2*q^2*(raw v id 0-a*tail v 0) = _
  rw [h₁.2,h.mean,h.norm]
  ring


theorem LocalRows.center {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) : raw v f 0 = 0 := by
  let L := q^2*a^2-D^2
  have h₁ : ContinuousOn (flux v f q a L) (Ici 0) :=
    h.v_cont.mul (((h.toJoined.cont.pow 2).add continuousOn_const).sub
      (continuousOn_const.mul ((continuousOn_id.sub continuousOn_const).pow 2)))
  have h₂ : flux v f q a L 0 = 0 := by
    unfold flux L
    rw [h.toJoined.init]
    ring
  have h₃ : Tendsto (flux v f q a L) atTop (𝓝 0) := by
    have hh := (h.toJoined.flux_limit h.zp h.law).const_mul (-2)
    rw [mul_zero] at hh
    apply hh.congr'
    filter_upwards [eventually_ge_atTop s] with x hx
    have hz : res f q a L x = 0 := h.toJoined.res_right hx
    unfold res at hz
    change -2*(v x*f x)=v x*(f x^2+L-q^2*(x-a)^2)
    linarith only [congrArg (fun y => v x*y) hz]
  have eq := flux_integral (show 0 ≤ s by linarith only [h.s₁]) h₁
    h.drift_integral.1 h.derivative h₂ h₃
  rw [h.drift_integral.2] at eq
  linarith

theorem LocalRows.value {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) : V v f 0 = q^2*(9817/1000)-(q^2*a^2-D^2) := by
  let L := q^2*a^2-D^2
  have hf := h.moments.2
  have ht := h.moments.1
  have h₁ := hf.i₁.const_mul 2
  have h₂ := hf.iw.const_mul L
  have h₃ := ht.i₁.const_mul (2*q^2*a)
  have h₄ := ht.i₂.const_mul (q^2)
  have h₅ := hf.iw.const_mul (q^2*a^2)
  have he : (fun t => v t*res f q a L t) =
      fun t => v t*f t^2+2*(v t*f t)+L*v t+
        2*q^2*a*(v t*id t)-q^2*(v t*(id t)^2)-q^2*a^2*v t := by
    ext t
    unfold res
    rw [id_eq]
    ring
  have hz : tail (fun t => v t*res f q a L t) 0 = 0 := h.res_zero
  rw [he] at hz
  unfold tail at hz
  erw [integral_sub ((((hf.i₂.add h₁).add h₂).add h₃).sub h₄) h₅,
    integral_sub (((hf.i₂.add h₁).add h₂).add h₃) h₄,integral_add ((hf.i₂.add h₁).add h₂) h₃,
    integral_add (hf.i₂.add h₁) h₂,integral_add hf.i₂ h₁,integral_const_mul,
    integral_const_mul,integral_const_mul,integral_const_mul,integral_const_mul] at hz
  change raw₂ v f 0+2*raw v f 0+L*tail v 0+2*q^2*a*raw v id 0-
    q^2*raw₂ v id 0-q^2*a^2*tail v 0 = 0 at hz
  have hv := h.variance
  unfold V at hv ⊢
  rw [h.center,h.norm,h.mean] at hz
  rw [h.mean,h.norm] at hv
  rw [h.center,h.norm]
  unfold L at hz
  linarith only [hz,congrArg (fun y => q^2*y) hv]


theorem LocalRows.reference {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) :
    Ref v f Z q a (q^2*a^2-D^2) D k₀ (961/1000) := by
  have he := boxed_parameters h.qpos h.m₁ h.m₂ h.a₁ h.a₂ h.d₁ h.d₂
  exact ⟨h.qpos,by linarith only [h.d₁],h.zp,by linarith only [he.2.2],
    by linarith only [he.1],sample_scalar he.1 he.2.1 (by linarith only [h.d₂]),
    by norm_num [k₀],by unfold k₀; linarith only [h.d₂],
    h.moments.1.iw,h.moments.2.i₁,h.norm,h.center,h.law,h.toJoined.init,
    fun _ hx => (h.toJoined.fbound hx.le).1,by norm_num,h.toJoined.lower h.zp h.law⟩

theorem LocalRows.budget {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) :
    Budget k₀ (325/1000) (31/20) (157/100) (3/23)
      Z q a (q^2*a^2-D^2) D k₀ (961/1000) :=
  sample_budget h.zp h.qpos h.m₁ h.m₂ h.a₁ h.a₂ h.d₁ h.d₂
    (h.toJoined.mass_bound h.zp h.law h.moments.1.iw h.norm)

/-- At any abscissa, not only the benchmark. -/
theorem sample_exposure {v f w r : ℝ → ℝ} {u D a q s Z c : ℝ}
    (h : LocalRows v f u D a q s Z) (op : Opponent w r (3/23) c) :
    k₀*(TV w v)^2 ≤ k₀*(1-(affinity w v)^2) ∧
    k₀*(1-(affinity w v)^2) ≤ V w (log ∘ r) 0-V v f 0-q^2*(V w id 0-9817/1000) := by
  have hcmp := global_metric h.reference h.budget h.sign_test op
  refine ⟨hcmp.1,hcmp.2.trans_eq ?_⟩
  rw [h.value]
  unfold G
  ring

/-- Absolute equality only for the proportional volume radius. -/
theorem sample_global {v f R : ℝ → ℝ} {u D a q s Z c : ℝ}
    (h : LocalRows v f u D a q s Z) (hp : 0 < c)
    (hc : ConcaveOn ℝ (Ici 0) R) (hm : MonotoneOn R (Ici 0))
    (hr : 0 ≤ R 0) (ht : ContinuousWithinAt R (Ici 0) 0)
    (hne : ∃ y, 0 ≤ y ∧ 0 < R y)
    (hn : tail (layer R (3/23) c) 0 = 1)
    (ha : V (layer R (3/23) c) id 0 = 9817/1000) :
    let w := layer R (3/23) c
    let r := radius R (3/23)
    k₀*(TV w v)^2 ≤ V w (log ∘ r) 0-V v f 0 ∧
    V v f 0 ≤ V w (log ∘ r) 0 ∧
    (V w (log ∘ r) 0 ≤ V v f 0 →
      ∀ t : ℝ, 0 ≤ t → r t = (1/(c*Z))*exp (f t)) := by
  have op := admissible (B := 3/23) (by norm_num) (by norm_num) hp hc hm hr ht hne hn
  have e := sample_exposure h op
  have he := e.1.trans e.2
  rw [ha,sub_self,mul_zero,sub_zero] at he
  have hk : 0 < k₀ := by norm_num [k₀]
  refine ⟨he,sub_nonneg.mp ((mul_nonneg hk.le (sq_nonneg _)).trans he),?_⟩
  intro hv
  apply (global_unique h.reference h.v_cont h.budget hk h.sign_test op _).2
  rw [h.value] at hv
  unfold G
  rw [ha]
  linarith only [hv]


/- Feasibility of the reference. On the tail we first support in log
   coordinates, then lift the support to the level-volume coordinate. -/
def speed (q a L t : ℝ) := q^2*(t-a)/√(Q q a L t)

theorem speed_anti {a L q x y : ℝ} (hl : 1 ≤ L) (ha : a ≤ x) (hxy : x ≤ y)
    (hp : 0 < Q q a L x) : speed q a L y ≤ speed q a L x := by
  have hp' := hp.trans_le (Q_right ha hxy)
  have hs : (y-a)*√(Q q a L x) ≤ (x-a)*√(Q q a L y) := by
    apply le_of_sq_le_sq _ (mul_nonneg (sub_nonneg.mpr ha) (sqrt_nonneg _))
    rw [mul_pow,mul_pow (x-a),sq_sqrt hp.le,sq_sqrt hp'.le]
    have hz := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hl)
      (sub_nonneg.mpr (pow_le_pow_left₀ (sub_nonneg.mpr ha) (sub_le_sub hxy le_rfl) 2))
    unfold Q
    linarith only [hz]
  unfold speed
  rw [div_le_div_iff₀ (sqrt_pos.mpr hp') (sqrt_pos.mpr hp)]
  linarith only [mul_le_mul_of_nonneg_left hs (sq_nonneg q)]

theorem tail_tangent {a L q s x y : ℝ} (hl : 1 ≤ L) (ha : a ≤ s)
    (hx : s ≤ x) (hy : s ≤ y) (hp : 0 < Q q a L s) :
    √(Q q a L y) ≤ √(Q q a L x) + speed q a L x*(y-x) := by
  have h₁ := hp.trans_le (Q_right ha hx)
  have h₂ := hp.trans_le (Q_right ha hy)
  have h₃ : 0 ≤ 1-L+q^2*(x-a)*(y-a) := by
    have he := mul_le_mul_of_nonneg_left
      (mul_le_mul (sub_le_sub hx (le_refl a)) (sub_le_sub hy (le_refl a))
        (sub_nonneg.mpr ha) (sub_nonneg.mpr (ha.trans hx))) (sq_nonneg q)
    unfold Q at hp
    linarith only [hp,he]
  have hs : √(Q q a L y)*√(Q q a L x) ≤ 1-L+q^2*(x-a)*(y-a) := by
    apply le_of_sq_le_sq _ h₃
    rw [mul_pow,sq_sqrt h₂.le,sq_sqrt h₁.le]
    unfold Q
    linarith only [mul_nonneg (mul_nonneg (sq_nonneg q) (sub_nonneg.mpr hl))
      (sq_nonneg (x-y))]
  apply le_of_mul_le_mul_right _ (sqrt_pos.mpr h₁)
  rw [add_mul,← sq,sq_sqrt h₁.le,mul_right_comm (speed _ _ _ _)]
  unfold speed
  rw [div_mul_cancel₀ _ (sqrt_pos.mpr h₁).ne']
  apply hs.trans_eq
  unfold Q
  ring

theorem Joined.speeds {f : ℝ → ℝ} {u D a q s x : ℝ}
    (h : Joined f u D a q s) (hx : s ≤ x) :
    0 ≤ speed q a (q^2*a^2-D^2) x ∧
    speed q a (q^2*a^2-D^2) x < grad (20/23) u x := by
  have ha : a ≤ s := by linarith only [h.s₁,h.a₂]
  let hb := h.toSampleBox
  have hg := (div_lt_iff₀ (sqrt_pos.mpr hb.pos)).mpr hb.drop
  exact ⟨div_nonneg (mul_nonneg (sq_nonneg _) (sub_nonneg.mpr (ha.trans hx))) (sqrt_nonneg _),
    (speed_anti (by linarith only [hb.loss_range.1] : 1 ≤ q^2*a^2-D^2)
      ha hx hb.pos).trans_lt (hg.trans_le (hb.slope.grad_inc.monotone hx))⟩


def liftSlope (f : ℝ → ℝ) (D l x z : ℝ) := exp (f x+D)*z/(l*exp (l*x))

theorem lift_line {f : ℝ → ℝ} {l D x y z : ℝ} (hl : 0 < l) (hz : 0 ≤ z) (hu : z ≤ l)
    (he : f y ≤ f x+z*(y-x)) :
    exp (f y+D) ≤ exp (f x+D)+liftSlope f D l x z*(exp (l*y)-exp (l*x)) := by
  have hp := div_nonneg hz hl.le
  have ht := sub_nonneg.mpr ((div_le_one hl).mpr hu)
  have h := convexOn_exp.2 (mem_univ (l*y-l*x)) (mem_univ 0) hp ht
    (show z/l+(1-z/l)=1 by ring)
  simp only [smul_eq_mul,mul_zero,add_zero,exp_zero,mul_one] at h
  rw [show z/l*(l*y-l*x)=z*(y-x) by field_simp,exp_sub] at h
  have h₁ := exp_le_exp.mpr (show f y+D ≤ f x+D+z*(y-x) by linarith only [he])
  rw [exp_add (f x+D)] at h₁
  apply h₁.trans
  apply (mul_le_mul_of_nonneg_left h (exp_pos (f x+D)).le).trans_eq
  unfold liftSlope
  field_simp
  ring

theorem Joined.line_slope {f : ℝ → ℝ} {u D a q s x : ℝ}
    (h : Joined f u D a q s) (hx : s ≤ x) :
    liftSlope f D (20/23) x (speed q a (q^2*a^2-D^2) x) < u := by
  let b := h.toSampleBox
  have hpos : 0 ≤ x := by linarith only [hx,h.s₁]
  have hh : exp (f x+D) ≤ aff (20/23) u x := by
    rw [← Real.le_log_iff_exp_le (b.slope.ap x)]
    have ha := h.major hpos
    unfold ordinate at ha
    linarith only [ha]
  apply (div_lt_iff₀ (by positivity : (0:ℝ) < 20/23*exp (20/23*x))).mpr
  have he := mul_le_mul_of_nonneg_right hh (h.speeds hx).1
  apply he.trans_lt
  have ha := (lt_div_iff₀ (b.slope.ap x)).mp (h.speeds hx).2
  linarith only [ha]

theorem Joined.line_right {f : ℝ → ℝ} {u D a q s x y : ℝ}
    (h : Joined f u D a q s) (hx : s ≤ x) (hy : s ≤ y) :
    exp (f y+D) ≤ exp (f x+D) +
      liftSlope f D (20/23) x (speed q a (q^2*a^2-D^2) x)*(exp (20/23*y)-exp (20/23*x)) := by
  let b := h.toSampleBox
  apply lift_line (by norm_num) (h.speeds hx).1 ((h.speeds hx).2.trans (b.slope.bounds x).2).le
  rw [h.right _ hx,h.right _ hy]
  linarith only [tail_tangent (by linarith only [b.loss_range.1] : 1 ≤ q^2*a^2-D^2)
    (by linarith only [h.s₁,h.a₂] : a ≤ s) hx hy b.pos]

theorem Joined.left_exp {f : ℝ → ℝ} {u D a q s t : ℝ} (h : Joined f u D a q s)
    (ht : 0 ≤ t) (hs : t ≤ s) : exp (f t+D) = aff (20/23) u t := by
  rw [h.left t ht hs]
  unfold ordinate
  rw [sub_add_cancel,exp_log (h.toSampleBox.slope.ap _)]

theorem Joined.support {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s)
    (x : ℝ) (hx : 0 ≤ x) : ∃ d : ℝ, ∀ y : ℝ, 0 ≤ y →
    exp (f y+D) ≤ exp (f x+D)+d*(exp (20/23*y)-exp (20/23*x)) := by
  rcases le_total x s with h₁|h₁
  · refine ⟨u,?_⟩
    intro y hy
    rw [h.left_exp hx h₁]
    have he := h.major hy
    unfold ordinate at he
    have hs := (Real.le_log_iff_exp_le (h.toSampleBox.slope.ap y)).mp
      (show f y+D ≤ log (aff (20/23) u y) by linarith only [he])
    apply hs.trans_eq
    unfold aff
    ring
  refine ⟨liftSlope f D (20/23) x (speed q a (q^2*a^2-D^2) x),?_⟩
  intro y hy
  rcases le_total s y with g|g
  · exact h.line_right h₁ g
  have h₂ := h.line_right h₁ (le_refl s)
  rw [h.left_exp (hy.trans g) le_rfl] at h₂
  rw [h.left_exp hy g]
  have h₃ := exp_le_exp.mpr (mul_le_mul_of_nonneg_left g (show (0:ℝ) ≤ 20/23 by norm_num))
  have h₄ := mul_nonneg (sub_nonneg.mpr (h.line_slope h₁).le) (sub_nonneg.mpr h₃)
  unfold aff at *
  linarith only [h₂,h₄]


def clock (x : ℝ) := log (x+1)/(20/23:ℝ)
def canonical (f : ℝ → ℝ) (D x : ℝ) := exp (f (clock x)+D)

theorem clock_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ clock x :=
  div_nonneg (log_nonneg (by linarith)) (by norm_num)

theorem clock_inv {x : ℝ} (hx : 0 ≤ x) : exp (20/23*clock x) = x+1 := by
  unfold clock
  rw [mul_div_cancel₀ _ (by norm_num : (20/23:ℝ) ≠ 0),exp_log (by linarith)]

theorem clock_time (t : ℝ) : clock (exp ((1-3/23)*t)-1) = t := by
  unfold clock
  rw [sub_add_cancel,log_exp]
  ring

theorem radius_spec (f : ℝ → ℝ) (D t : ℝ) :
    radius (canonical f D) (3/23) t = exp (f t+D) := by
  unfold radius canonical
  rw [clock_time]

theorem Joined.base_one {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    canonical f D 0 = 1 := by simp [canonical,clock,h.init]

theorem Joined.increasing {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    MonotoneOn (canonical f D) (Ici 0) := by
  intro x hx y _ hxy
  have he : clock x ≤ clock y :=
    div_le_div_of_nonneg_right (log_le_log (by linarith [mem_Ici.mp hx] : 0 < x+1)
      (by linarith : x+1 ≤ y+1)) (by norm_num)
  unfold canonical
  apply exp_le_exp.mpr
  linarith only [he,h.increase (clock_nonneg hx) he]

theorem Joined.concave {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    ConcaveOn ℝ (Ici 0) (canonical f D) := by
  refine ⟨convex_Ici _,?_⟩
  intro x hx y hy p q hp hq he
  let t := p*x+q*y
  have ht := add_nonneg (mul_nonneg hp (mem_Ici.mp hx)) (mul_nonneg hq (mem_Ici.mp hy))
  obtain ⟨d,hd⟩ := h.support (clock t) (clock_nonneg ht)
  have h₁ := hd (clock x) (clock_nonneg hx)
  have h₂ := hd (clock y) (clock_nonneg hy)
  rw [clock_inv hx,clock_inv ht] at h₁
  rw [clock_inv hy,clock_inv ht] at h₂
  change p*canonical f D x+q*canonical f D y ≤ canonical f D t
  unfold canonical
  have h₃ := congrArg (fun z => z*exp (f (clock t)+D)) he
  have h₄ := congrArg (fun z => z*d*t) he
  have h₅ : d*t=p*d*x+q*d*y := by unfold t; ring
  linarith only [h₃,h₄,h₅,mul_le_mul_of_nonneg_left h₁ hp,mul_le_mul_of_nonneg_left h₂ hq]

theorem Joined.base_cont {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) :
    ContinuousWithinAt (canonical f D) (Ici 0) 0 := by
  have hs : ContinuousAt clock 0 := by
    unfold clock
    fun_prop (disch := norm_num)
  have hc₁ := (h.cont (clock 0) (clock_nonneg le_rfl)).comp
    hs.continuousWithinAt (show MapsTo clock (Ici 0) (Ici 0) from fun _ hx => clock_nonneg hx)
  exact continuous_exp.continuousAt.comp_continuousWithinAt (hc₁.add_const D)

theorem lift_strict {f : ℝ → ℝ} {l D x y z : ℝ} (hl : 0 < l) (hz : 0 ≤ z) (hu : z ≤ l)
    (he : f y < f x+z*(y-x)) :
    exp (f y+D) < exp (f x+D)+liftSlope f D l x z*(exp (l*y)-exp (l*x)) := by
  have hp := div_nonneg hz hl.le
  have ht := sub_nonneg.mpr ((div_le_one hl).mpr hu)
  have h := convexOn_exp.2 (mem_univ (l*y-l*x)) (mem_univ 0) hp ht
    (show z/l+(1-z/l)=1 by ring)
  simp only [smul_eq_mul,mul_zero,add_zero,exp_zero,mul_one] at h
  rw [show z/l*(l*y-l*x)=z*(y-x) by field_simp,exp_sub] at h
  have h₁ := exp_lt_exp.mpr (show f y+D < f x+D+z*(y-x) by linarith only [he])
  rw [exp_add (f x+D)] at h₁
  apply h₁.trans_le
  apply (mul_le_mul_of_nonneg_left h (exp_pos (f x+D)).le).trans_eq
  unfold liftSlope
  field_simp
  ring


theorem strict_tail {a L q s x y : ℝ} (hl : 1 < L) (hq : 0 < q)
    (ha : a ≤ s) (hx : s ≤ x) (hy : s ≤ y) (hp : 0 < Q q a L s) (hn : x ≠ y) :
    √(Q q a L y) < √(Q q a L x) + speed q a L x*(y-x) := by
  have h₁ := hp.trans_le (Q_right ha hx)
  have h₂ := hp.trans_le (Q_right ha hy)
  apply lt_of_le_of_ne (tail_tangent hl.le ha hx hy hp)
  intro he
  have hh : √(Q q a L y)*√(Q q a L x) = 1-L+q^2*(x-a)*(y-a) := by
    rw [he,add_mul,← sq,sq_sqrt h₁.le,mul_right_comm (speed _ _ _ _)]
    unfold speed
    rw [div_mul_cancel₀ _ (sqrt_pos.mpr h₁).ne']
    unfold Q
    ring
  have hz := congrArg (fun t => t^2) hh
  rw [mul_pow,sq_sqrt h₂.le,sq_sqrt h₁.le] at hz
  unfold Q at hz
  linarith only [hz,mul_pos (mul_pos (sq_pos_of_pos hq) (sub_pos.mpr hl))
    (sq_pos_of_ne_zero (sub_ne_zero.mpr hn))]

theorem Joined.strict {f : ℝ → ℝ} {u D a q s x y : ℝ}
    (h : Joined f u D a q s) (hx : s ≤ x) (hy : s ≤ y) (hn : x ≠ y) :
    exp (f y+D) < exp (f x+D) +
      liftSlope f D (20/23) x (speed q a (q^2*a^2-D^2) x)*(exp (20/23*y)-exp (20/23*x)) := by
  let b := h.toSampleBox
  have he : f y < f x+speed q a (q^2*a^2-D^2) x*(y-x) := by
    rw [h.right _ hx,h.right _ hy]
    linarith only [strict_tail (by linarith only [b.loss_range.1] : 1 < q^2*a^2-D^2)
      (by linarith only [b.high] : 0 < q) (by linarith only [h.s₁,h.a₂] : a ≤ s)
      hx hy b.pos hn]
  exact lift_strict (by norm_num) (h.speeds hx).1
    ((h.speeds hx).2.trans (b.slope.bounds x).2).le he

theorem Joined.no_tail_segment {f : ℝ → ℝ} {u D a q s x y : ℝ}
    (h : Joined f u D a q s) (hx : s ≤ x) (hxy : x < y) :
    ¬ ∃ i j : ℝ, ∀ t ∈ Icc x y, exp (f t+D) = i+j*exp (20/23*t) := by
  rintro ⟨i,j,he⟩
  obtain ⟨z,hz,hz'⟩ := exists_between hxy
  let d := liftSlope f D (20/23) z (speed q a (q^2*a^2-D^2) z)
  have h₁ := h.strict (hx.trans hz.le) hx hz.ne'
  have h₂ := h.strict (hx.trans hz.le) (hx.trans hxy.le) hz'.ne
  rw [he x ⟨le_rfl,hxy.le⟩,he z ⟨hz.le,hz'.le⟩] at h₁
  rw [he y ⟨hxy.le,le_rfl⟩,he z ⟨hz.le,hz'.le⟩] at h₂
  rcases le_total d j with h₃|h₃
  · have hl := sub_pos.mpr (exp_lt_exp.mpr
      (mul_lt_mul_of_pos_left hz' (by norm_num : (0:ℝ) < 20/23)))
    have hc := mul_le_mul_of_nonneg_right h₃ hl.le
    unfold d at hc
    linarith only [h₂,hc]
  have hl := sub_pos.mpr (exp_lt_exp.mpr
      (mul_lt_mul_of_pos_left hz (by norm_num : (0:ℝ) < 20/23)))
  have hc := mul_le_mul_of_nonneg_right h₃ hl.le
  unfold d at hc
  linarith only [h₁,hc]


theorem tail_equal {w v : ℝ → ℝ} (h : ∀ t : ℝ, 0 < t → w t = v t) :
    tail w 0 = tail v 0 := by
  apply integral_congr_ae
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
  exact h x hx

theorem V_equal {v w : ℝ → ℝ} (h : ∀ t : ℝ, 0 < t → w t = v t) (g : ℝ → ℝ) :
    V w g 0 = V v g 0 := by
  unfold V raw₂ raw
  rw [tail_equal h,tail_equal (w := fun t => w t*g t) (v := fun t => v t*g t)
    (fun t ht => by rw [h t ht]),
    tail_equal (w := fun t => w t*g t^2) (v := fun t => v t*g t^2)
    (fun t ht => by rw [h t ht])]

theorem LocalRows.ordin_shift {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) :
    V v (fun t => f t+D) 0 = V v f 0 := by
  have hv := h.moments.2
  have h₁ : raw v (fun t => f t+D) 0 = D := by
    have he : (fun t => v t*(f t+D)) = (fun t => v t*f t+D*v t) := by ext; ring
    unfold raw
    rw [he]
    unfold tail
    erw [integral_add hv.i₁ (hv.iw.const_mul D),integral_const_mul]
    change raw v f 0+D*tail v 0 = _
    rw [h.center,h.norm]
    ring
  have h₂ : raw₂ v (fun t => f t+D) 0 = V v f 0+tail v 0*D^2 := by
    have he := (cent_integral hv (le_refl 0) D).2
    unfold cut cent at he
    simpa [raw₂,h.center] using he
  change raw₂ v (fun t => f t+D) 0-(raw v (fun t => f t+D) 0)^2/tail v 0 = V v f 0
  rw [h₁,h₂,h.norm]
  ring

def scale (D Z : ℝ) := exp (-D)/Z

theorem LocalRows.canonical_law {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) (t : ℝ) (ht : 0 < t) :
    layer (canonical f D) (3/23) (scale D Z) t = v t := by
  change scale D Z*exp (-t)*radius (canonical f D) (3/23) t = _
  rw [radius_spec,h.law t ht.le]
  unfold scale
  rw [div_mul_eq_mul_div,div_mul_eq_mul_div,← exp_add,← exp_add]
  congr 2
  ring

/-- The displayed radius is admissible and attains the lower ordinate. -/
theorem sample_attainment {v f : ℝ → ℝ} {u D a q s Z : ℝ}
    (h : LocalRows v f u D a q s Z) :
    let R := canonical f D
    let w := layer R (3/23) (scale D Z)
    let r := radius R (3/23)
    Opponent w r (3/23) (scale D Z) ∧ R 0 = 1 ∧
    V w id 0 = 9817/1000 ∧ V w (log ∘ r) 0 = V v f 0 := by
  have hh := h.toJoined
  have hz := hh.base_one
  have hp : 0 < canonical f D 0 := hz.symm ▸ zero_lt_one
  have hn := (tail_equal h.canonical_law).trans h.norm
  have op := admissible (by norm_num : (0:ℝ) < 3/23) (by norm_num)
    (div_pos (exp_pos _) h.zp) hh.concave hh.increasing hp.le hh.base_cont ⟨0,le_rfl,hp⟩ hn
  have he : log ∘ radius (canonical f D) (3/23) = (fun t => f t+D) := by
    ext t
    rw [Function.comp_apply,radius_spec,log_exp]
  refine ⟨op,hz,(V_equal h.canonical_law id).trans h.variance,?_⟩
  exact (V_equal h.canonical_law _).trans (by rw [he]; exact h.ordin_shift)


/- The five local equations. The first slope in the variance problem is
   (20/23)*u; q is the positive square root of the multiplier.
   The last two integrals are unnormalized, over the whole half-line. -/
def piece (u D a q s t : ℝ) :=
  if t ≤ s then ordinate (20/23) u D t else -1+√(Q q a (q^2*a^2-D^2) t)
def unnorm (f : ℝ → ℝ) (D t : ℝ) := exp (f t+D-t)
def firstEq (v : ℝ → ℝ) (a : ℝ) := tail (fun t => v t*(t-a)) 0
def secondEq (v : ℝ → ℝ) (a : ℝ) := tail (fun t => v t*((t-a)^2-9817/1000)) 0

structure Five (u D a q s : ℝ) : Prop extends SampleBox u D a q s where
  contact : res (ordinate (20/23) u D) q a (q^2*a^2-D^2) s = 0
  lin₁ : (∫ t in Ioc 0 s,exp (-t)*res (ordinate (20/23) u D) q a (q^2*a^2-D^2) t) = 0
  lin₂ : (∫ t in Ioc 0 s,exp (-(3/23*t))*res (ordinate (20/23) u D) q a (q^2*a^2-D^2) t) = 0
  first : firstEq (unnorm (piece u D a q s) D) a = 0
  second : secondEq (unnorm (piece u D a q s) D) a = 0

theorem Five.join {u D a q s : ℝ} (h : Five u D a q s) :
    Joined (piece u D a q s) u D a q s := by
  refine ⟨h.toSampleBox,fun t _ he => ite_eq_left he,?_⟩
  intro t ht
  rcases ht.eq_or_lt with g|g
  · subst t
    unfold piece
    rw [ite_eq_left (le_refl s)]
    have hs : 0 ≤ s := by linarith only [h.s₁]
    have hz := h.toSampleBox.slope.ord_inc D |>.monotone hs
    have h₀ : ordinate (20/23) u D 0 = -D := by simp [ordinate,aff]
    rw [h₀] at hz
    have hp : 0 ≤ 1+ordinate (20/23) u D s := by linarith only [hz,h.d₂]
    have hc := h.contact
    unfold res at hc
    have he : Q q a (q^2*a^2-D^2) s = (1+ordinate (20/23) u D s)^2 := by
      unfold Q
      linarith only [hc]
    rw [he,sqrt_sq hp]
    ring
  exact ite_eq_right g.not_ge

theorem Joined.extend_eq {f : ℝ → ℝ} {u D a q s : ℝ} (h : Joined f u D a q s) (B : ℝ)
    (hz : (∫ t in Ioc 0 s, exp (-(B*t))*res (ordinate (20/23) u D) q a (q^2*a^2-D^2) t) = 0) :
    tail (fun t => exp (-(B*t))*res f q a (q^2*a^2-D^2) t) 0 = 0 := by
  have hs : 0 ≤ s := by linarith only [h.s₁]
  let F := fun t => exp (-(B*t))*res f q a (q^2*a^2-D^2) t
  have he : tail F s = 0 := by
    unfold tail
    apply (integral_eq_zero_of_ae ?_)
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    change F x = 0
    simp [F,h.res_right (mem_Ioi.mp hx).le]
  have hh : (∫ t in (0:ℝ)..s, F t) = 0 := by
    rw [intervalIntegral.integral_of_le hs]
    apply Eq.trans _ hz
    apply integral_congr_ae
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with x hx
    simp only [F,res,h.left x hx.1.le hx.2]
  have hk : tail F s = tail F 0 - ∫ t in (0:ℝ)..s, F t := split_tail (h.test_int B) hs
  change tail F 0 = 0
  linarith only [he,hh,hk]

theorem Five.law {u D a q s : ℝ} (h : Five u D a q s) :
    let w := unnorm (piece u D a q s) D
    Moments w id ∧ Moments w (piece u D a q s) := by
  refine both_moments (B := 3/23) (c := exp D) (M := 0) (by norm_num) (by norm_num)
    (exp_pos _) le_rfl (h.join.cont.mono Ioi_subset_Ici_self) ?_ ?_
  · intro t _
    unfold unnorm
    rw [← exp_add]
    congr 1
    ring
  intro t ht
  rw [zero_add,show (1-3/23:ℝ)=20/23 by norm_num]
  exact (h.join.fbound ht.le).2


def prob (w : ℝ → ℝ) (t : ℝ) := w t/tail w 0

theorem tail_prob {w : ℝ → ℝ} (h : Moments w id) : tail (prob w) 0 = 1 := by
  have he : tail (prob w) 0 = tail w 0/tail w 0 := integral_div (tail w 0) w
  rw [he,div_self (h.tailpos 0 le_rfl).ne']

theorem raw_prob (w : ℝ → ℝ) : raw (prob w) id 0 = raw w id 0/tail w 0 := by
  unfold raw tail
  rw [← integral_div]
  apply integral_congr_ae
  filter_upwards with x
  unfold prob tail
  ring

theorem raw₂_prob (w : ℝ → ℝ) : raw₂ (prob w) id 0 = raw₂ w id 0/tail w 0 := by
  unfold raw₂ tail
  rw [← integral_div]
  apply integral_congr_ae
  filter_upwards with x
  unfold prob tail
  ring

theorem time_rows {w : ℝ → ℝ} {a : ℝ} (h : Moments w id)
    (h₁ : firstEq w a = 0) (h₂ : secondEq w a = 0) :
    raw (prob w) id 0 = a ∧ V (prob w) id 0 = 9817/1000 := by
  have hp := (h.tailpos 0 le_rfl).ne'
  have ha : raw w id 0 = a*tail w 0 := by
    have e : (fun t => w t*(t-a)) = fun t => w t*id t-a*w t := by ext t; rw [id_eq]; ring
    unfold firstEq tail at h₁
    rw [e] at h₁
    erw [integral_sub h.i₁ (h.iw.const_mul a),integral_const_mul] at h₁
    exact sub_eq_zero.mp h₁
  have hb : raw₂ w id 0 = (9817/1000+a^2)*tail w 0 := by
    have e : (fun t => w t*((t-a)^2-9817/1000)) =
        fun t => w t*(id t)^2-2*a*(w t*id t)+(a^2-9817/1000)*w t := by
      ext t
      rw [id_eq]
      ring
    unfold secondEq tail at h₂
    rw [e] at h₂
    have i₁ := h.i₁.const_mul (2*a)
    erw [integral_add (h.i₂.sub i₁) (h.iw.const_mul _),integral_sub h.i₂ i₁,
      integral_const_mul,integral_const_mul] at h₂
    change raw₂ w id 0-2*a*raw w id 0+(a^2-9817/1000)*tail w 0=0 at h₂
    rw [ha] at h₂
    linarith only [h₂]
  unfold V
  rw [raw_prob,raw₂_prob,tail_prob h,ha,hb,mul_div_cancel_right₀ _ hp,mul_div_cancel_right₀ _ hp]
  exact ⟨rfl,by ring⟩

theorem Five.local_rows {u D a q s : ℝ} (h : Five u D a q s) :
    let w := unnorm (piece u D a q s) D
    LocalRows (prob w) (piece u D a q s) u D a q s (tail w 0*exp (-D)) := by
  let f := piece u D a q s
  let w := unnorm f D
  have hp : 0 < tail w 0 := h.law.1.tailpos 0 le_rfl
  have hr := time_rows h.law.1 h.first h.second
  have ht : ∀ t : ℝ, 0 ≤ t → prob w t = exp (f t-t)/(tail w 0*exp (-D)) := by
    intro t _
    apply (eq_div_iff (mul_pos hp (exp_pos _)).ne').mpr
    unfold prob
    rw [← mul_assoc,div_mul_cancel₀ _ hp.ne']
    change exp (f t+D-t)*exp (-D) = _
    rw [← exp_add]
    congr 1
    ring
  exact ⟨h.join,mul_pos hp (exp_pos _),ht,tail_prob h.law.1,hr.1,hr.2,
    by simpa using h.join.extend_eq 1 (by simpa using h.lin₁),h.join.extend_eq _ h.lin₂⟩


def xOf (R : ℝ → ℝ) (c : ℝ) := V (layer R (3/23) c) id 0 - 1
def yOf (R : ℝ → ℝ) (c : ℝ) :=
  1+V (layer R (3/23) c) (log ∘ radius R (3/23)) 0
def benchmark (D a q : ℝ) := 1+D^2-q^2*a^2+9817/1000*q^2

/-- Five local equations in a small box imply global optimality,
    uniqueness up to multiplication, and direct quadratic control
    against every normalized competitor at all abscissae. -/
theorem five_to_global {u D a q s : ℝ} (h : Five u D a q s) :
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
  let f := piece u D a q s
  let w := unnorm f D
  let v := prob w
  let Z := tail w 0*exp (-D)
  let A := canonical f D
  have he : LocalRows v f u D a q s Z := h.local_rows
  have hj := he.toJoined
  have hv : 1+V v f 0 = benchmark D a q := by rw [he.value]; unfold benchmark; ring
  refine ⟨?_,?_,?_⟩
  · obtain ⟨op,h₀,h₁,h₂⟩ := sample_attainment he
    refine ⟨scale D Z,op.cpos,hj.concave,hj.increasing,h₀,hj.base_cont,op.norm,?_,?_⟩
    · unfold xOf
      change V (layer A (3/23) (scale D Z)) id 0-1 = _
      exact (congrArg (fun x => x-1) h₁).trans (by norm_num)
    exact (congrArg (fun x => 1+x) h₂).trans hv
  · intro x y hx hy
    simp_rw [radius_spec]
    exact hj.no_tail_segment hx hy
  intro R c hp hc hm hr ht hne hn
  have op := admissible (B := 3/23) (by norm_num) (by norm_num) hp hc hm hr ht hne hn
  have hx := sample_exposure he op
  constructor
  · apply (hx.1.trans hx.2).trans_eq
    unfold yOf xOf
    linarith only [hv]
  intro hy
  have hl : G (layer R (3/23) c) (log ∘ radius R (3/23)) q 0 ≤ -(q^2*a^2-D^2) := by
    unfold xOf yOf benchmark at hy
    unfold G
    linarith only [hy]
  have hs := (global_unique he.reference he.v_cont he.budget
    (by norm_num [k₀]) he.sign_test op hl).2
  refine ⟨1/(c*Z)*exp (-D),mul_pos (one_div_pos.mpr (mul_pos hp he.zp)) (exp_pos _),?_⟩
  intro x hx
  have ha := hs (clock x) (clock_nonneg hx)
  unfold radius at ha
  rw [show (1-3/23:ℝ)=20/23 by norm_num,clock_inv hx,add_sub_cancel_right] at ha
  change R x = 1/(c*Z)*exp (-D)*exp (f (clock x)+D)
  rw [ha,mul_assoc,← exp_add,show -D+(f (clock x)+D)=f (clock x) by ring]

#print axioms Taylor2
#print axioms Taylor1
#print axioms T₂_mono
#print axioms T₁_mono
#print axioms T₁_nonneg
#print axioms loss_mono
#print axioms loss_low
#print axioms high_deriv
#print axioms high_mono
#print axioms centered_remainder
#print axioms clamp
#print axioms split_tail
#print axioms tail_deriv
#print axioms tail_continuous
#print axioms V_deriv
#print axioms V_continuous
#print axioms V_squeeze
#print axioms V_zero_atTop
#print axioms G_deriv
#print axioms shift_time_nonnegative
#print axioms raw_mean_cont
#print axioms shift_time_cont
#print axioms no_initial_cut
#print axioms finite_negative_cut
#print axioms choose_suffix
#print axioms tv_point
#print axioms tv_bound
#print axioms translate_tail
#print axioms prefix_half
#print axioms prefix_two_thirds
#print axioms prefix_mass
#print axioms prefix_affinity
#print axioms inside_tail
#print axioms overlap_coeff
#print axioms overlap
#print axioms exp_chord
#print axioms slope_chord
#print axioms gamma_identity
#print axioms base_deriv
#print axioms base_pos
#print axioms survival_tendsto
#print axioms base_law
#print axioms ratio_order
#print axioms concave_ratio
#print axioms base_alt
#print axioms layer_ratio
#print axioms layer_chord
#print axioms tilt_square
#print axioms square_completion
#print axioms large_cut
#print axioms thresholds
#print axioms best_scalar
#print axioms integrable_cut
#print axioms integrable_overlap
#print axioms cent_integral
#print axioms time_integral
#print axioms Ref.pos
#print axioms Ref.point
#print axioms Ref.compare
#print axioms Opponent.monotone
#print axioms Opponent.bound
#print axioms Opponent.chord
#print axioms Opponent.mass
#print axioms tilt_data
#print axioms Ref.prefix
#print axioms cut_affinity
#print axioms attach_unscaled
#print axioms mass_energy_nonneg
#print axioms Reattach
#print axioms suffix_metric
#print axioms between
#print axioms chord_exterior
#print axioms chord_representation
#print axioms exp_switch
#print axioms test_integrable
#print axioms linear_test
#print axioms all_pairings
#print axioms global_metric
#print axioms layer_rigidity
#print axioms global_unique
#print axioms boxed_parameters
#print axioms sample_exp_start
#print axioms double_exp
#print axioms sample_exp
#print axioms sample_scalar
#print axioms sample_chord
#print axioms sample_survival
#print axioms sample_budget
#print axioms four_points
#print axioms interior_opposite
#print axioms three_zero_signs
#print axioms Slope.ap
#print axioms Slope.bounds
#print axioms aff_d
#print axioms Slope.ord_d
#print axioms Slope.grad_d
#print axioms Slope.ord_inc
#print axioms Slope.grad_inc
#print axioms Slope.res_d
#print axioms Slope.rd_d
#print axioms secant_drop
#print axioms Slope.three
#print axioms Slope.prefix_sign
#print axioms six_exp
#print axioms sample_six
#print axioms residual_end
#print axioms Q_right
#print axioms sqrt_lower
#print axioms sqrt_upper
#print axioms Slope.tangent
#print axioms SampleBox.slope
#print axioms SampleBox.loss_range
#print axioms SampleBox.large
#print axioms SampleBox.pos
#print axioms SampleBox.drop
#print axioms SampleBox.high
#print axioms Joined.init
#print axioms Joined.major
#print axioms Joined.increase
#print axioms Joined.lower
#print axioms Joined.signs
#print axioms tail_exponential
#print axioms Joined.mass_bound
#print axioms Joined.res_right
#print axioms Joined.fbound
#print axioms Joined.flux_limit
#print axioms Joined.diff_left
#print axioms Joined.diff_right
#print axioms Joined.cont
#print axioms flux_deriv
#print axioms flux_integral
#print axioms exponential_amplitude
#print axioms dominated_terms
#print axioms both_moments
#print axioms radius_positive
#print axioms admissible
#print axioms Joined.test_int
#print axioms LocalRows.sign_test
#print axioms LocalRows.moments
#print axioms LocalRows.v_cont
#print axioms TwoChanges.multiple
#print axioms LocalRows.left_law
#print axioms LocalRows.left_deriv_factor
#print axioms LocalRows.res_zero
#print axioms LocalRows.derivative
#print axioms LocalRows.drift_integral
#print axioms LocalRows.center
#print axioms LocalRows.value
#print axioms LocalRows.reference
#print axioms LocalRows.budget
#print axioms sample_exposure
#print axioms sample_global
#print axioms speed_anti
#print axioms tail_tangent
#print axioms Joined.speeds
#print axioms lift_line
#print axioms Joined.line_slope
#print axioms Joined.line_right
#print axioms Joined.left_exp
#print axioms Joined.support
#print axioms clock_nonneg
#print axioms clock_inv
#print axioms clock_time
#print axioms radius_spec
#print axioms Joined.base_one
#print axioms Joined.increasing
#print axioms Joined.concave
#print axioms Joined.base_cont
#print axioms lift_strict
#print axioms strict_tail
#print axioms Joined.strict
#print axioms Joined.no_tail_segment
#print axioms tail_equal
#print axioms V_equal
#print axioms LocalRows.ordin_shift
#print axioms LocalRows.canonical_law
#print axioms sample_attainment
#print axioms Five.join
#print axioms Joined.extend_eq
#print axioms Five.law
#print axioms tail_prob
#print axioms raw_prob
#print axioms raw₂_prob
#print axioms time_rows
#print axioms Five.local_rows
#print axioms five_to_global

end SuffixBound
