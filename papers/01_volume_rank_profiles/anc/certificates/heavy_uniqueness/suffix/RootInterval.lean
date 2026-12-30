import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.Analysis.SpecialFunctions.Integrability.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr

/-! Fixed point intervals. Computable operations use integer rounding on a
fixed grid. Theorems relate them to real arithmetic; in particular an
inverse is only used with a separate certificate excluding zero. -/

open Real
namespace LocalBox
def grid : ℤ := 10^80
theorem grid_pos : 0 < grid := by norm_num [grid]
noncomputable def unitR : ℝ := grid
theorem upos : 0 < unitR := by unfold unitR; exact_mod_cast grid_pos
theorem une : unitR ≠ 0 := upos.ne'
noncomputable def decode (a : ℤ) : ℝ := (a:ℝ)/unitR
theorem mono {a b : ℤ} (h : a ≤ b) : decode a ≤ decode b :=
  div_le_div_of_nonneg_right (by exact_mod_cast h) upos.le

structure I where
  lo : ℤ
  hi : ℤ
  deriving Repr

namespace I

def num (a : ℤ) : I := ⟨a*grid,a*grid⟩
def pt (a : ℤ) : I := ⟨a,a⟩
def add (a b : I) : I := ⟨a.lo+b.lo,a.hi+b.hi⟩
def neg (a : I) : I := ⟨-a.hi,-a.lo⟩
def mul (a b : I) : I :=
  let x := a.lo*b.lo
  let y := a.lo*b.hi
  let u := a.hi*b.lo
  let v := a.hi*b.hi
  ⟨(min (min x y) (min u v))/grid, -(-(max (max x y) (max u v))/grid)⟩
def invPos (a : I) : I := ⟨grid^2/a.hi,-(-(grid^2)/a.lo)⟩
instance : Mul I := ⟨mul⟩
instance : Add I := ⟨add⟩
instance : Neg I := ⟨neg⟩
instance : Sub I := ⟨fun x y => x + -y⟩
def inv (a : I) : I := if 0 < a.lo then a.invPos else -(-a).invPos
instance : Div I := ⟨fun a b => a * inv b⟩
def expand (a : I) (d : ℤ) : I := ⟨a.lo-d,a.hi+d⟩
def guard (b : I) : Bool := decide (0 < b.lo ∨ b.hi < 0)
def fits (a b : I) : Bool := decide (b.lo ≤ a.lo ∧ a.hi ≤ b.hi)
def Has (a : I) (x : ℝ) : Prop := decode a.lo ≤ x ∧ x ≤ decode a.hi
variable {a b : I} {x y : ℝ}

theorem num_has (n : ℤ) : (num n).Has (n:ℝ) := by
  have h : decode (n*grid) = n := by
    unfold decode
    rw [Int.cast_mul,show (grid:ℝ) = unitR from rfl,mul_div_cancel_right₀ _ une]
  exact ⟨h.le,h.ge⟩

theorem pt_has (n : ℤ) : (pt n).Has (decode n) := ⟨le_rfl,le_rfl⟩

theorem Has.enlarge (h : a.Has x) (s : fits a b = true) : b.Has x := by
  have hs : b.lo ≤ a.lo ∧ a.hi ≤ b.hi := of_decide_eq_true s
  exact ⟨(mono hs.1).trans h.1,h.2.trans (mono hs.2)⟩

theorem Has.expand {n : ℤ} (h : a.Has x) (s : |y-x| ≤ decode n) :
    (a.expand n).Has y := by
  rw [abs_le] at s
  have p := h.1
  have q := h.2
  unfold I.expand Has
  dsimp only
  unfold decode at *
  rw [Int.cast_add,Int.cast_sub,add_div,sub_div]
  constructor <;> linarith only [p,q,s]

theorem Has.add (hx : a.Has x) (hy : b.Has y) : (a+b).Has (x+y) := by
  change decode (a.lo+b.lo) ≤ x+y ∧ x+y ≤ decode (a.hi+b.hi)
  unfold decode
  rw [Int.cast_add,Int.cast_add,add_div,add_div]
  exact ⟨add_le_add hx.1 hy.1,add_le_add hx.2 hy.2⟩

theorem Has.neg (hx : a.Has x) : (-a).Has (-x) := by
  change decode (-a.hi) ≤ -x ∧ -x ≤ decode (-a.lo)
  unfold decode
  rw [Int.cast_neg,Int.cast_neg,neg_div,neg_div]
  exact ⟨neg_le_neg hx.2,neg_le_neg hx.1⟩

theorem Has.sub (hx : a.Has x) (hy : b.Has y) : (a-b).Has (x-y) := by
  rw [sub_eq_add_neg x y]
  exact hx.add hy.neg

theorem floor {m v : ℤ} (hv : 0 < v) : ((m/v:ℤ):ℝ) ≤ (m:ℝ)/(v:ℝ) :=
  (le_div_iff₀ (by exact_mod_cast hv : (0:ℝ)<v)).2 (by exact_mod_cast Int.ediv_mul_le m hv.ne')

theorem ceil {m v : ℤ} (hv : 0 < v) : (m:ℝ)/(v:ℝ) ≤ ((-(-m/v):ℤ):ℝ) := by
  have h := floor (m := -m) hv
  rw [Int.cast_neg,neg_div] at h
  rw [Int.cast_neg]
  linarith only [h]

theorem low {i j u : ℤ} (h : u ≤ i*j) :
    decode (u/grid) ≤ decode i * decode j := by
  unfold decode
  rw [div_mul_div_comm,div_mul_eq_div_div]
  refine div_le_div_of_nonneg_right ((floor grid_pos).trans ?_) upos.le
  exact div_le_div_of_nonneg_right (by exact_mod_cast h) upos.le

theorem high {i j u : ℤ} (h : i*j ≤ u) :
    decode i * decode j ≤ decode (-(-u/grid)) := by
  unfold decode
  rw [div_mul_div_comm,div_mul_eq_div_div]
  refine div_le_div_of_nonneg_right (le_trans ?_ (ceil grid_pos)) upos.le
  exact div_le_div_of_nonneg_right (by exact_mod_cast h) upos.le

theorem rectangle {i j k l L U : ℝ} (hx : i ≤ x ∧ x ≤ j) (hy : k ≤ y ∧ y ≤ l)
    (h₁ : L ≤ i*k ∧ i*k ≤ U) (h₂ : L ≤ i*l ∧ i*l ≤ U)
    (h₃ : L ≤ j*k ∧ j*k ≤ U) (h₄ : L ≤ j*l ∧ j*l ≤ U) :
    L ≤ x*y ∧ x*y ≤ U := by
  have outer {b : ℝ} (p : L ≤ i*b ∧ i*b ≤ U) (q : L ≤ j*b ∧ j*b ≤ U) :
      L ≤ x*b ∧ x*b ≤ U := by
    rcases le_total 0 b with h|h
    · exact ⟨p.1.trans (mul_le_mul_of_nonneg_right hx.1 h),
        (mul_le_mul_of_nonneg_right hx.2 h).trans q.2⟩
    · exact ⟨q.1.trans (mul_le_mul_of_nonpos_right hx.2 h),
        (mul_le_mul_of_nonpos_right hx.1 h).trans p.2⟩
  have p := outer h₁ h₃
  have q := outer h₂ h₄
  rcases le_total 0 x with h|h
  · exact ⟨p.1.trans (mul_le_mul_of_nonneg_left hy.1 h),
      (mul_le_mul_of_nonneg_left hy.2 h).trans q.2⟩
  · exact ⟨q.1.trans (mul_le_mul_of_nonpos_left hy.2 h),
      (mul_le_mul_of_nonpos_left hy.1 h).trans p.2⟩

theorem Has.mul (hx : a.Has x) (hy : b.Has y) : (a*b).Has (x*y) := by
  change decode (I.mul a b).lo ≤ x*y ∧ x*y ≤ decode (I.mul a b).hi
  dsimp only [I.mul]
  exact rectangle hx hy
    ⟨low (le_trans (min_le_left _ _) (min_le_left _ _)),
     high (le_trans (le_max_left _ _) (le_max_left _ _))⟩
    ⟨low (le_trans (min_le_left _ _) (min_le_right _ _)),
     high (le_trans (le_max_right _ _) (le_max_left _ _))⟩
    ⟨low (le_trans (min_le_right _ _) (min_le_left _ _)),
     high (le_trans (le_max_left _ _) (le_max_right _ _))⟩
    ⟨low (le_trans (min_le_right _ _) (min_le_right _ _)),
     high (le_trans (le_max_right _ _) (le_max_right _ _))⟩

theorem Has.invPos (h : a.Has x) (hp : 0 < a.lo) : (a.invPos).Has x⁻¹ := by
  have hd : 0 < decode a.lo := div_pos (by exact_mod_cast hp) upos
  have hx := hd.trans_le h.1
  have hb := hx.trans_le h.2
  have hu : (0:ℝ) < a.hi := by
    simpa only [zero_mul] using (lt_div_iff₀ upos).1 hb
  have huv : 0 < a.hi := by exact_mod_cast hu
  have sk (i : ℤ) : (↑(grid^2:ℤ) / (i:ℝ))/unitR = (decode i)⁻¹ := by
    rw [Int.cast_pow,show (grid:ℝ) = unitR from rfl]
    unfold decode
    rw [inv_div]
    rw [div_right_comm,sq,mul_div_cancel_right₀ _ une]
  constructor
  · rw [← one_div]
    refine le_trans ?_ (one_div_le_one_div_of_le hx h.2)
    rw [one_div,← sk]
    exact div_le_div_of_nonneg_right (floor huv) upos.le
  · rw [← one_div]
    refine (one_div_le_one_div_of_le hd h.1).trans ?_
    rw [one_div,← sk]
    exact div_le_div_of_nonneg_right (ceil hp) upos.le

theorem Has.nonzero (h : a.Has x) (hg : a.guard = true) : x ≠ 0 := by
  rcases (of_decide_eq_true hg : 0 < a.lo ∨ a.hi < 0) with ha|ha
  · exact ((show 0 < decode a.lo from div_pos (by exact_mod_cast ha) upos).trans_le h.1).ne'
  · exact (h.2.trans_lt (div_neg_of_neg_of_pos (by exact_mod_cast ha) upos)).ne

theorem Has.inv (h : a.Has x) (hg : a.guard = true) : (I.inv a).Has x⁻¹ := by
  unfold I.inv
  split
  · exact h.invPos ‹_›
  · have hp : a.hi < 0 := (of_decide_eq_true hg : 0 < a.lo ∨ a.hi < 0).resolve_left ‹_›
    have hn := (h.neg.invPos (show 0 < (-a).lo from neg_pos.mpr hp)).neg
    rw [inv_neg,neg_neg] at hn
    exact hn

theorem Has.div (hx : a.Has x) (hy : b.Has y) (hg : b.guard = true) :
    (a/b).Has (x/y) := by
  rw [div_eq_mul_inv x]
  exact hx.mul (hy.inv hg)

def nat (n : ℕ) : I := num (n:ℤ)
theorem nat_has (n : ℕ) : (nat n).Has (n:ℝ) := by
  simpa only [nat, Int.cast_natCast] using num_has (n:ℤ)
theorem zero : (num 0).Has 0 := by simpa using num_has 0
theorem one : (num 1).Has 1 := by simpa using num_has 1
theorem two : (num 2).Has 2 := by simpa using num_has 2

def byNat (a : I) (n : ℕ) : I := ⟨a.lo/(n:ℤ),-(-a.hi/(n:ℤ))⟩
theorem Has.byNat {n : ℕ} (h : a.Has x) (hn : 0 < n) :
    (a.byNat n).Has (x/(n:ℝ)) := by
  have nn : 0 < (n:ℤ) := by exact_mod_cast hn
  have nr : 0 ≤ (n:ℝ) := by positivity
  constructor
  · refine le_trans ?_ (div_le_div_of_nonneg_right h.1 nr)
    unfold decode
    rw [div_right_comm (a.lo:ℝ),← Int.cast_natCast]
    exact div_le_div_of_nonneg_right (floor nn) upos.le
  · refine (div_le_div_of_nonneg_right h.2 nr).trans ?_
    unfold decode
    rw [div_right_comm (a.hi:ℝ),← Int.cast_natCast]
    exact div_le_div_of_nonneg_right (ceil nn) upos.le

def ipow (a : I) : ℕ → I
  | 0 => num 1
  | n+1 => ipow a n * a

theorem Has.pow (h : a.Has x) (n : ℕ) : (a.ipow n).Has (x^n) := by
  induction n with
  | zero => rw [pow_zero]; exact one
  | succ n ih => rw [pow_succ]; exact ih.mul h

theorem Has.range {l u : ℝ} (h : a.Has x) (hl : l ≤ decode a.lo) (hu : decode a.hi ≤ u) :
    l ≤ x ∧ x ≤ u := ⟨hl.trans h.1,h.2.trans hu⟩

def expSum (a : I) : ℕ → I × I
  | 0 => (num 1,num 1)
  | n+1 =>
    let (v,s) := expSum a n
    let w := (v*a).byNat (n+1)
    (w,s+w)

theorem Has.expSum (h : a.Has x) (n : ℕ) :
    (I.expSum a n).1.Has (x^n/n.factorial) ∧
    (I.expSum a n).2.Has (∑ m ∈ Finset.range (n+1), x^m/m.factorial) := by
  induction n with
  | zero =>
    simpa [I.expSum] using And.intro one one
  | succ n ih =>
    have hv := (ih.1.mul h).byNat (Nat.succ_pos n)
    have he : x^(n+1) / ((n+1).factorial:ℝ) =
        x^n/(n.factorial:ℝ)*x/(↑(n+1:ℕ):ℝ) := by
      rw [Nat.factorial_succ,Nat.cast_mul,pow_succ]
      ring
    rw [Finset.sum_range_succ,he]
    exact ⟨hv,ih.2.add hv⟩

def expI (a : I) : I :=
  let b := (expSum (a.byNat 16) 63).2.expand 1
  let c := b*b
  let d := c*c
  let e := d*d
  e*e

theorem Has.expI (h : a.Has x) (hx : |x| ≤ 16) : a.expI.Has (exp x) := by
  have hz : |x / (16:ℝ)| ≤ 1 := by
    rw [abs_div,abs_of_pos (by norm_num : (0:ℝ)<16),div_le_one (by norm_num)]
    exact hx
  have he := Real.exp_bound hz (by decide : 0 < 64)
  have hu : |x / (16:ℝ)|^64 * (((64:ℕ).succ:ℝ)/((64:ℕ).factorial* (64:ℝ))) ≤ decode 1 := by
    refine le_trans (mul_le_mul_of_nonneg_right
      (pow_le_one₀ (abs_nonneg _) hz) (by positivity)) ?_
    norm_num [decode,unitR,grid,Nat.factorial]
  have ho := ((h.byNat (by decide : 0 < 16)).expSum 63).2
  norm_num only [Nat.cast_ofNat] at ho
  have ht := ho.expand (he.trans hu)
  have t := ht.mul ht
  have u := t.mul t
  have v := u.mul u
  have w := v.mul v
  rw [show x = (x/16+x/16+(x/16+x/16)+(x/16+x/16+(x/16+x/16))) +
        (x/16+x/16+(x/16+x/16)+(x/16+x/16+(x/16+x/16))) by ring]
  simp only [Real.exp_add]
  exact w

def lgSum (a : I) : ℕ → I × I
  | 0 => (num 1,num 0)
  | n+1 =>
    let (v,s) := lgSum a n
    let w := v*a
    (w,s+w.byNat (n+1))

theorem Has.lgSum (h : a.Has x) (n : ℕ) :
    (I.lgSum a n).1.Has (x^n) ∧
    (I.lgSum a n).2.Has (∑ m ∈ Finset.range n, x^(m+1)/((m:ℝ)+1)) := by
  induction n with
  | zero =>
    simpa [I.lgSum] using And.intro one zero
  | succ n ih =>
    have hv := ih.1.mul h
    rw [← pow_succ] at hv
    have hn := hv.byNat (Nat.succ_pos n)
    rw [Nat.cast_succ] at hn
    rw [Finset.sum_range_succ]
    exact ⟨hv,ih.2.add hn⟩

def logI (a : I) : I := (-(lgSum a 220).2).expand (10^15)
theorem Has.logI (h : a.Has x) (hx : |x| ≤ 1/2) : a.logI.Has (log (1-x)) := by
  have he := Real.abs_log_sub_add_sum_range_le (hx.trans_lt (by norm_num)) 220
  have hu : |x|^(220+1) / (1-|x|) ≤ decode (10^15) := by
    calc
      _ ≤ ((1:ℝ)/2)^(220+1)/(1-1/2) := by
        gcongr
      _ ≤ _ := by norm_num [decode,unitR,grid]
  have hh := he.trans hu
  rw [add_comm,← sub_neg_eq_add] at hh
  exact (h.lgSum 220).2.neg.expand hh

def log2 : I := -(num 1 |>.byNat 2).logI

theorem log2_has : log2.Has (log 2) := by
  have h := one.byNat (by decide : 0 < 2)
  norm_num at h
  have h' := (h.logI (by norm_num)).neg
  rw [show (1:ℝ)-1/2=2⁻¹ by norm_num,Real.log_inv,neg_neg] at h'
  exact h'

end I
end LocalBox

#print axioms LocalBox.grid_pos
#print axioms LocalBox.upos
#print axioms LocalBox.une
#print axioms LocalBox.mono
#print axioms LocalBox.I.num_has
#print axioms LocalBox.I.pt_has
#print axioms LocalBox.I.Has.enlarge
#print axioms LocalBox.I.Has.expand
#print axioms LocalBox.I.Has.add
#print axioms LocalBox.I.Has.neg
#print axioms LocalBox.I.Has.sub
#print axioms LocalBox.I.floor
#print axioms LocalBox.I.ceil
#print axioms LocalBox.I.low
#print axioms LocalBox.I.high
#print axioms LocalBox.I.rectangle
#print axioms LocalBox.I.Has.mul
#print axioms LocalBox.I.Has.invPos
#print axioms LocalBox.I.Has.nonzero
#print axioms LocalBox.I.Has.inv
#print axioms LocalBox.I.Has.div
#print axioms LocalBox.I.nat_has
#print axioms LocalBox.I.zero
#print axioms LocalBox.I.one
#print axioms LocalBox.I.two
#print axioms LocalBox.I.Has.byNat
#print axioms LocalBox.I.Has.pow
#print axioms LocalBox.I.Has.range
#print axioms LocalBox.I.Has.expSum
#print axioms LocalBox.I.Has.expI
#print axioms LocalBox.I.Has.lgSum
#print axioms LocalBox.I.Has.logI
#print axioms LocalBox.I.log2_has
