import RootValues

/-! Secant jets on a closed five-dimensional cube. The value at its
centre is kept separately. A secant witness may depend on both points;
it is not asserted to be the gradient at any one intermediate point. -/
open Real Set
namespace LocalBox
noncomputable section

def rad : ℝ := 1/10^46
def U := Metric.closedBall p0 rad

theorem rpos : 0 < rad := by norm_num [rad]
theorem center : p0 ∈ U := Metric.mem_closedBall_self rpos.le

theorem coord (x y : V) (i : Fin 5) : |x i-y i| ≤ ‖x-y‖ := by
  simpa only [Real.norm_eq_abs,Pi.sub_apply] using norm_le_pi_norm (x-y) i

theorem nearby {x : V} (hx : x ∈ U) (i : Fin 5) : |x i-p0 i| ≤ rad := by
  rw [U,Metric.mem_closedBall,dist_eq_norm] at hx
  exact (coord _ _ i).trans hx

def lin (v x y : V) := ∑ i, v i*(x i-y i)

structure Good (f : V → ℝ) (b r : I) (d : Fin 5 → I) : Prop where
  pt : b.Has (f p0)
  dom : ∀ x ∈ U, r.Has (f x)
  dif : ∀ x ∈ U, ∀ y ∈ U, ∃ v : V, (∀ i, (d i).Has (v i)) ∧ f x - f y = lin v x y

structure J where
  val : V → ℝ
  b : I
  r : I
  d : Fin 5 → I
  ok : Bool
  cert : ok = true → Good val b r d

def rangeI (i : Fin 5) := (seedI i).expand (10^34)

theorem inRange {x : V} (hx : x ∈ U) (i : Fin 5) : (rangeI i).Has (x i) := by
  have h : (seedI i).Has (p0 i) := I.pt_has _
  exact h.expand ((nearby hx i).trans (by norm_num [rad,decode,unitR,grid]))

def alongI (i : Fin 5) (v : I) (j : Fin 5) := if j = i then v else I.num 0

theorem one_axis {i : Fin 5} {f : ℝ → ℝ} {b r e : I}
    (h : b.Has (f (p0 i))) (hr : ∀ x ∈ U, r.Has (f (x i)))
    (hd : ∀ x ∈ U, ∀ y ∈ U, ∃ v : ℝ, e.Has v ∧ f (x i)-f (y i) = v*(x i-y i)) :
    Good (fun x => f (x i)) b r (alongI i e) := by
  refine ⟨h,hr,?_⟩
  intro x hx y hy
  obtain ⟨v,hv,he⟩ := hd x hx y hy
  refine ⟨fun j => if j = i then v else 0,?_,?_⟩
  · intro j
    by_cases H : j = i
    · simpa only [alongI,ite_eq_left H] using hv
    · simpa only [alongI,ite_eq_right H] using I.zero
  · simpa [lin,ite_mul] using he

namespace J
def axis (i : Fin 5) : J where
  val x := x i
  b := seedI i
  r := rangeI i
  d := alongI i (I.num 1)
  ok := true
  cert _ := one_axis (i := i) (f := id) (I.pt_has _) (fun _ hx => inRange hx i)
    (fun _ _ _ _ => ⟨1,I.one,by simp⟩)

def const {a : I} {c : ℝ} (h : a.Has c) : J where
  val _ := c
  b := a
  r := a
  d _ := I.num 0
  ok := true
  cert _ := ⟨h,fun _ _ => h,fun _ _ _ _ => ⟨0,fun _ => I.zero,by simp [lin]⟩⟩

def num (i : ℤ) : J := const (I.num_has i)
def one : J := const I.one
def two : J := const I.two
def zero : J := const I.zero

def add (s t : J) : J where
  val x := s.val x + t.val x
  b := s.b+t.b
  r := s.r+t.r
  d i := s.d i+t.d i
  ok := s.ok && t.ok
  cert ho := by
    obtain ⟨h,k⟩ := Bool.and_eq_true_iff.mp ho
    have f := s.cert h
    have g := t.cert k
    refine ⟨f.pt.add g.pt,fun x hx => (f.dom x hx).add (g.dom x hx),?_⟩
    intro x hx y hy
    obtain ⟨v,hv,he⟩ := f.dif x hx y hy
    obtain ⟨w,hw,hh⟩ := g.dif x hx y hy
    refine ⟨fun i => v i+w i,fun i => (hv i).add (hw i),?_⟩
    simp only [lin,add_mul,Finset.sum_add_distrib] at *
    linarith only [he,hh]

def neg (s : J) : J where
  val x := -s.val x
  b := -s.b
  r := -s.r
  d i := -s.d i
  ok := s.ok
  cert ho := by
    have f := s.cert ho
    refine ⟨f.pt.neg,fun x hx => (f.dom x hx).neg,?_⟩
    intro x hx y hy
    obtain ⟨v,hv,he⟩ := f.dif x hx y hy
    refine ⟨fun i => -v i,fun i => (hv i).neg,?_⟩
    simp only [lin,neg_mul,Finset.sum_neg_distrib] at *
    linarith only [he]

def mul (s t : J) : J where
  val x := s.val x * t.val x
  b := s.b*t.b
  r := s.r*t.r
  d i := s.d i*t.r+t.d i*s.r
  ok := s.ok && t.ok
  cert ho := by
    obtain ⟨h,k⟩ := Bool.and_eq_true_iff.mp ho
    have f := s.cert h
    have g := t.cert k
    refine ⟨f.pt.mul g.pt,fun x hx => (f.dom x hx).mul (g.dom x hx),?_⟩
    intro x hx y hy
    obtain ⟨v,hv,he⟩ := f.dif x hx y hy
    obtain ⟨w,hw,hh⟩ := g.dif x hx y hy
    refine ⟨fun i => v i*t.val y+w i*s.val x,
      fun i => ((hv i).mul (g.dom y hy)).add ((hw i).mul (f.dom x hx)),?_⟩
    rw [show s.val x*t.val x-s.val y*t.val y =
        (s.val x-s.val y)*t.val y+(t.val x-t.val y)*s.val x by ring,he,hh]
    simp only [lin,Finset.sum_mul,← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)

instance : Add J := ⟨add⟩
instance : Neg J := ⟨neg⟩
instance : Sub J := ⟨fun s t => add s (-t)⟩
instance : Mul J := ⟨mul⟩

theorem chain {s : J} {f : ℝ → ℝ} {b r e : I} (h : s.ok = true)
    (hb : b.Has (f (s.val p0))) (hr : ∀ x, s.r.Has x → r.Has (f x))
    (hd : ∀ x y, s.r.Has x → s.r.Has y → ∃ v, e.Has v ∧ f x-f y = v*(x-y)) :
    Good (fun x => f (s.val x)) b r (fun i => e*s.d i) := by
  have a := s.cert h
  refine ⟨hb,fun x hx => hr _ (a.dom x hx),?_⟩
  intro x hx y hy
  obtain ⟨v,hv,he⟩ := a.dif x hx y hy
  obtain ⟨w,hw,hw'⟩ := hd _ _ (a.dom x hx) (a.dom y hy)
  refine ⟨fun i => w*v i,fun i => hw.mul (hv i),?_⟩
  rw [hw',he]
  simp only [lin,Finset.mul_sum,mul_assoc]

def inv (s : J) : J where
  val x := (s.val x)⁻¹
  b := s.b.inv
  r := s.r.inv
  d i := -(s.r.inv*s.r.inv)*s.d i
  ok := s.ok && s.b.guard && s.r.guard
  cert ho := by
    simp only [Bool.and_eq_true] at ho
    refine chain (s := s) (f := fun x => x⁻¹) ho.1.1
      ((s.cert ho.1.1).pt.inv ho.1.2) (fun _ hx => hx.inv ho.2) ?_
    intro x y hx hy
    refine ⟨_,((hx.inv ho.2).mul (hy.inv ho.2)).neg,?_⟩
    have a := hx.nonzero ho.2
    have b := hy.nonzero ho.2
    field_simp
    ring

instance : Div J := ⟨fun s t => mul s t.inv⟩

def lim16 : I := ⟨-16*grid,16*grid⟩
def half : I := ⟨-(grid/2),grid/2⟩

theorem to16 {a : I} {x : ℝ} (h : a.Has x) (ho : a.fits lim16 = true) :
    |x| ≤ 16 := by
  exact abs_le.mpr ((h.enlarge ho).range (by norm_num [lim16,decode,unitR,grid])
    (by norm_num [lim16,decode,unitR,grid]))

theorem toHalf {a : I} {x : ℝ} (h : a.Has x) (ho : a.fits half = true) :
    |x| ≤ 1/2 := by
  exact abs_le.mpr ((h.enlarge ho).range (by norm_num [half,decode,unitR,grid])
    (by norm_num [half,decode,unitR,grid]))

def ex (s : J) : J where
  val x := exp (s.val x)
  b := s.b.expI
  r := s.r.expI
  d i := s.r.expI*s.d i
  ok := s.ok && s.r.fits lim16
  cert ho := by
    obtain ⟨g,b⟩ := Bool.and_eq_true_iff.mp ho
    have t := s.cert g
    refine chain (s := s) (f := exp) g (t.pt.expI (to16 (t.dom p0 center) b))
      (fun _ hx => hx.expI (to16 hx b)) ?_
    intro x y hx hy
    obtain ⟨c,hc,he⟩ := secantI (a := decode s.r.lo) (b := decode s.r.hi)
      (f' := exp) (f := exp) (fun u _ => Real.hasDerivAt_exp u) hx hy
    have ht : s.r.Has c := hc
    exact ⟨_,ht.expI (to16 ht b),he⟩

def lg (s : J) : J where
  val x := log (1-s.val x)
  b := s.b.logI
  r := s.r.logI
  d i := -(I.num 1-s.r).inv*s.d i
  ok := s.ok && s.r.fits half && (I.num 1-s.r).guard
  cert ho := by
    simp only [Bool.and_eq_true] at ho
    have t := s.cert ho.1.1
    refine chain (s := s) (f := fun x => log (1-x)) ho.1.1
      (t.pt.logI (toHalf (t.dom p0 center) ho.1.2))
      (fun _ hx => hx.logI (toHalf hx ho.1.2)) ?_
    intro x y hx hy
    have d (u : ℝ) (hu : u ∈ Icc (decode s.r.lo) (decode s.r.hi)) :
        HasDerivAt (fun v : ℝ => log (1-v)) (-(1-u)⁻¹) u := by
      have h := ((hasDerivAt_id' u).const_sub 1).log
        ((I.one.sub (show s.r.Has u from hu)).nonzero ho.2)
      simpa [div_eq_mul_inv] using h
    obtain ⟨c,hc,he⟩ := secantI (f' := fun u => -(1-u)⁻¹) d hx hy
    exact ⟨_,((I.one.sub (show s.r.Has c from hc)).inv ho.2).neg,he⟩

def small (s : J) := (-(-s).ex).lg
theorem small_val (s : J) (x : V) : s.small.val x = ell (s.val x) := by
  change log (1- -exp (-s.val x)) = _
  simp [ell]

theorem move_coord {i : Fin 5} {t : ℝ} (h : (rangeI i).Has t) :
    ∃ x ∈ U, x i = t := by
  have ht : |t-p0 i| ≤ rad := by
    have hp : decode (10^34) = rad := by norm_num [rad,decode,unitR,grid]
    rw [← hp,abs_le]
    simp only [rangeI,seedI,I.expand,I.pt,I.Has,decode,Int.cast_add,Int.cast_sub,
      sub_div,add_div] at h
    simp only [p0,decode]
    constructor <;> linarith only [h.1,h.2]
  refine ⟨Function.update p0 i t,?_,Function.update_self ..⟩
  rw [U,Metric.mem_closedBall,dist_eq_norm,pi_norm_le_iff_of_nonneg rpos.le]
  intro j
  rw [Pi.sub_apply,Real.norm_eq_abs]
  by_cases a : j = i
  · subst j; simpa using ht
  · rw [Function.update_of_ne a,sub_self,abs_zero]; exact rpos.le

def big : I := ⟨-(10^90),10^90⟩

theorem cap {e : I} {v : ℝ} (hv : e.Has v) (hb : e.fits big = true) :
    |v| ≤ 10^10 := by
  exact abs_le.mpr ((hv.enlarge hb).range (by norm_num [big,decode,unitR,grid])
    (by norm_num [big,decode,unitR,grid]))

def area {r : ℝ} {f : ℝ → ℝ} {b : I} {i : Fin 5}
    (hb : b.Has (aver r (p0 i) f)) (hc : Continuous f)
    (e : J) (he : ∀ x : V, e.val x = exp (r*x i)*f (x i)) : J where
  val x := aver r (x i) f
  b := b
  r := b.expand (10^50)
  d := alongI i e.r
  ok := e.ok && e.r.fits big
  cert ho := by
    obtain ⟨a,j⟩ := Bool.and_eq_true_iff.mp ho
    have H := e.cert a
    have hF : Continuous (fun t => exp (r*t)*f t) := by fun_prop
    have hd (t : ℝ) (_ : (rangeI i).Has t) :
        HasDerivAt (fun u => aver r u f) (exp (r*t)*f t) t :=
      intervalIntegral.integral_hasDerivAt_right (hF.intervalIntegrable _ _)
        (hF.stronglyMeasurableAtFilter _ _) hF.continuousAt
    have hs (x : V) (hx : x ∈ U) (y : V) (hy : y ∈ U) :
        ∃ v, e.r.Has v ∧ aver r (x i) f-aver r (y i) f = v*(x i-y i) := by
      obtain ⟨t,ht,hh⟩ := secantI (f' := fun v => exp (r*v)*f v)
        (a := decode (rangeI i).lo) (b := decode (rangeI i).hi)
        hd (inRange hx i) (inRange hy i)
      obtain ⟨z,hz,hz'⟩ := move_coord ht
      have ha := H.dom z hz
      rw [he,hz'] at ha
      exact ⟨_,ha,hh⟩
    refine one_axis (f := fun u => aver r u f) hb ?_ hs
    intro x hx
    obtain ⟨v,hv,ht⟩ := hs x hx p0 center
    apply hb.expand
    rw [ht,abs_mul]
    exact (mul_le_mul (cap hv j) (nearby hx i) (abs_nonneg _) (by positivity)).trans
      (by norm_num [rad,decode,unitR,grid])

theorem ctEll : Continuous ell := by
  unfold ell
  apply Continuous.log
  · fun_prop
  · intro x; positivity

def M {i : Fin 5} {r : ℝ} {b a : I} (hr : a.Has r) (hb : b.Has (lgM r (p0 i))) : J :=
  area (f := ell) hb ctEll ((const hr*axis i).ex*(axis i).small)
    (fun x => congrArg (exp (r*x i) * ·) (small_val (axis i) x))

def N {i : Fin 5} {r : ℝ} {b a : I} (hr : a.Has r) (hb : b.Has (lgN r (p0 i))) : J :=
  area (f := fun t => t*ell t) hb (continuous_id.mul ctEll)
    ((const hr*axis i).ex*(axis i*(axis i).small))
    (fun x => congrArg (fun v => exp (r*x i)*(x i*v)) (small_val (axis i) x))

def P {i : Fin 5} {r : ℝ} {b a : I} (hr : a.Has r) (hb : b.Has (lgQ r (p0 i))) : J :=
  area (f := fun t => ell t^2) hb (ctEll.pow 2)
    ((const hr*axis i).ex*((axis i).small*(axis i).small))
    (fun x => by
      change exp (r*x i)*((axis i).small.val x*(axis i).small.val x) = _
      rw [small_val,sq]; rfl)

def zg : I := zc.expand (10^45)
def kg : I := kc.expand (10^45)

theorem zbase {z : ℝ} (h : zc.Has z) : zg.Has z := h.enlarge (by decide +kernel)
theorem kbase {k : ℝ} (h : kc.Has k) : kg.Has k := h.enlarge (by decide +kernel)
theorem zdom {z : ℝ} (h : zg.Has z) : 1 < z ∧ z ≤ 2 := by
  have hz : 3/2 ≤ z ∧ z ≤ 2 := h.range (by norm_num [zg,zc,I.expand,decode,unitR,grid])
    (by norm_num [zg,zc,I.expand,decode,unitR,grid])
  exact ⟨lt_of_lt_of_le (by norm_num) hz.1,hz.2⟩

theorem kdom {k : ℝ} (h : kg.Has k) : 0 ≤ k :=
  le_trans (by norm_num [kg,kc,I.expand,decode,unitR,grid]) h.1

theorem diameter {b : I} {x y : ℝ} (hx : b.Has x) (hy : b.Has y)
    (h : decode b.hi - decode b.lo ≤ 1/10^33) : |x-y| ≤ 1/10^33 :=
  abs_le.mpr ⟨by linarith only [hx.1,hy.2,h],by linarith only [hx.2,hy.1,h]⟩

theorem slide (n : ℕ) {x y k : ℝ} (hx : zg.Has x) (hy : zg.Has y) (hk : kg.Has k) :
    ∃ c, zg.Has c ∧ tm x k n-tm y k n = -tf k n c*(x-y) :=
  secantI (a := decode zg.lo) (b := decode zg.hi)
    (f := fun t => tm t k n) (f' := fun t => -tf k n t)
    (fun _ ht => tm_d n (zdom ht).1 (kdom hk)) hx hy

theorem diff_tm (n : ℕ) {x y k j : ℝ} (hx : zg.Has x) (hy : zg.Has y)
    (hk : kg.Has k) (hj : kg.Has j) :
    |tm x k n-tm y j n| ≤ decode (10^50) := by
  obtain ⟨c,hc,h⟩ := slide n hx hy hk
  have hc' := zdom hc
  have hf := tf_range n hc'.1.le (kdom hk)
  have hp : |-(tf k n c)| ≤ 4 := by
    rw [abs_neg,abs_of_nonneg hf.1]
    refine hf.2.trans ?_
    simp only [phi,pow_zero,mul_one]
    exact (mul_le_of_le_one_right (sq_nonneg c)
      (exp_le_one_iff.mpr (by linarith only [hc'.1]))).trans
      ((pow_le_pow_left₀ (by linarith only [hc'.1]) hc'.2 2).trans (by norm_num))
  obtain ⟨v,hv,a,b⟩ := tm_slope n (zdom hy).1.le (kdom hj) (kdom hk)
  have hv' : |-v| ≤ 5 := by
    have t := tm_range (n+1) (zdom hy).1.le (kdom hk)
    have u := tm_range (n+1) (zdom hy).1.le (kdom hj)
    rw [abs_neg,abs_of_nonneg ((le_min t.1 u.1).trans a)]
    exact b.trans (max_le t.2 u.2)
  have hz := diameter hx hy (by norm_num [zg,zc,I.expand,decode,unitR,grid])
  have h₁ := diameter hk hj (by norm_num [kg,kc,I.expand,decode,unitR,grid])
  refine (abs_sub_le (tm x k n) (tm y k n) (tm y j n)).trans ?_
  rw [h,hv,abs_mul,abs_mul]
  exact (add_le_add (mul_le_mul hp hz (abs_nonneg _) (by positivity))
    (mul_le_mul hv' h₁ (abs_nonneg _) (by positivity))).trans
    (by norm_num [decode,unitR,grid])

def slopeZ (n : ℕ) :=
  -(zg.ipow 2*(-zg).expI*zg.inv.ipow n*(-(kg*zg.inv)).expI)
def tube (n : ℕ) := (tc n).expand (10^50)

theorem slopeZ_ok {z k : ℝ} (hz : zg.Has z) (hk : kg.Has k) (n : ℕ) :
    (slopeZ n).Has (-tf k n z) := by
  have hj := hz.inv (by decide +kernel)
  exact ((((hz.pow 2).mul (hz.neg.expI (to16 hz.neg (by decide +kernel)))).mul
    (hj.pow n)).mul ((hk.mul hj).neg.expI (to16 (hk.mul hj).neg (by decide +kernel)))).neg

theorem tube_ok {z k y j : ℝ} (hy : zc.Has y) (hj : kc.Has j)
    (hz : zg.Has z) (hk : kg.Has k) (n : ℕ) (hn : n < 8) :
    (tube n).Has (tm z k n) :=
  (tmBase hy hj n hn).expand (diff_tm n hz (zbase hy) hk (kbase hj))

def tailJ (s t : J) (n : ℕ) (hn : n < 7) : J where
  val x := tm (s.val x) (t.val x) n
  b := tc n
  r := tube n
  d i := slopeZ n*s.d i+(-(tube (n+1)))*t.d i
  ok := (s.ok && s.b.fits zc && s.r.fits zg) && (t.ok && t.b.fits kc && t.r.fits kg)
  cert ho := by
    simp only [Bool.and_eq_true] at ho
    have f := s.cert ho.1.1.1
    have g := t.cert ho.2.1.1
    have b := f.pt.enlarge ho.1.1.2
    have a := g.pt.enlarge ho.2.1.2
    have zr (x : V) (hx : x ∈ U) := (f.dom x hx).enlarge ho.1.2
    have kr (x : V) (hx : x ∈ U) := (g.dom x hx).enlarge ho.2.2
    refine ⟨tmBase b a n (by omega),fun x hx =>
      tube_ok b a (zr x hx) (kr x hx) n (by omega),?_⟩
    intro x hx y hy
    obtain ⟨c,hc,he⟩ := slide n (zr x hx) (zr y hy) (kr x hx)
    obtain ⟨d,hd,hl,hu⟩ := tm_slope n (zdom (zr y hy)).1.le
      (kdom (kr y hy)) (kdom (kr x hx))
    have H₁ := tube_ok b a (zr y hy) (kr x hx) (n+1) (by omega)
    have H₂ := tube_ok b a (zr y hy) (kr y hy) (n+1) (by omega)
    have hh : (tube (n+1)).Has d :=
      ⟨(le_min H₁.1 H₂.1).trans hl,hu.trans (max_le H₁.2 H₂.2)⟩
    obtain ⟨v,hv,ev⟩ := f.dif x hx y hy
    obtain ⟨w,hw,ew⟩ := g.dif x hx y hy
    refine ⟨fun i => -tf (t.val x) n c*v i+ -d*w i,
      fun i => ((slopeZ_ok hc (kr x hx) n).mul (hv i)).add (hh.neg.mul (hw i)),?_⟩
    rw [← sub_add_sub_cancel _ (tm (s.val y) (t.val x) n),he,hd,ev,ew]
    simp only [lin,Finset.mul_sum,← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun _ _ => by ring)

def rename (s : J) (f : V → ℝ) (h : ∀ x, s.val x = f x) : J :=
  ⟨f,s.b,s.r,s.d,s.ok,by rw [← funext h]; exact s.cert⟩

def sqJ (s : J) := (s*s).rename (fun x => s.val x ^ 2) (fun _ => (sq _).symm)
def ellJ (s : J) := s.small.rename (fun x => ell (s.val x)) (small_val s)

def frac (s t : J) := (s/t).rename (fun x => s.val x / t.val x)
  (fun _ => (div_eq_mul_inv ..).symm)

def m0 (r T : J) := ((r*T).ex-one).frac r
def m1 (r T : J) := ((r*T).ex*T-m0 r T).frac r
def m2 (r T : J) := ((r*T).ex*T.sqJ-two*m1 r T).frac r

def w0 (r T : J) (h : ∀ x, r.val x ≠ 0) :=
  (m0 r T).rename (fun x => mom (r.val x) (T.val x) 0 0)
    (fun x => (simpleMom _ _ (h x)).1.symm)

def w1 (r T : J) (h : ∀ x, r.val x ≠ 0) :=
  (m1 r T).rename (fun x => mom (r.val x) (T.val x) 0 1) (fun x => by
    have a := simpleMom (T.val x) _ (h x)
    rw [a.2.1,a.1]; rfl)

def w2 (r T : J) (h : ∀ x, r.val x ≠ 0) :=
  (m2 r T).rename (fun x => mom (r.val x) (T.val x) 0 2) (fun x => by
    have a := simpleMom (T.val x) _ (h x)
    rw [a.2.2,a.2.1,a.1]; rfl)

end J
end
end LocalBox

#print axioms LocalBox.rpos
#print axioms LocalBox.center
#print axioms LocalBox.coord
#print axioms LocalBox.nearby
#print axioms LocalBox.inRange
#print axioms LocalBox.one_axis
#print axioms LocalBox.J.chain
#print axioms LocalBox.J.to16
#print axioms LocalBox.J.toHalf
#print axioms LocalBox.J.small_val
#print axioms LocalBox.J.move_coord
#print axioms LocalBox.J.cap
#print axioms LocalBox.J.ctEll
#print axioms LocalBox.J.zbase
#print axioms LocalBox.J.kbase
#print axioms LocalBox.J.zdom
#print axioms LocalBox.J.kdom
#print axioms LocalBox.J.diameter
#print axioms LocalBox.J.slide
#print axioms LocalBox.J.diff_tm
#print axioms LocalBox.J.slopeZ_ok
#print axioms LocalBox.J.tube_ok
