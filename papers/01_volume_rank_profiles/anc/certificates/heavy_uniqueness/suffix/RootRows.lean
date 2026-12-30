import RootJet

/-! The five equations in elementary terms and certified moments.
All off-contact parameter values in the last two rows use the
regular continued endpoint z, not an unproven contact identity. -/
open Real Set
namespace LocalBox
noncomputable section
namespace Rows
open J

def h := axis 0
def x := axis 1
def D := axis 2
def a := axis 3
def q := axis 4
def bC : ℝ := 23/20
def bR : ℝ := 3/20
def beta : ℝ := 3/23
def target : ℝ := 9817/1000

def iC := (I.num 23).byNat 20
def iR := (I.num 3).byNat 20
def iB := (I.num 3).byNat 23
def iA := (I.num 9817).byNat 1000

theorem hc : iC.Has bC := by norm_num [iC,bC,I.Has,I.byNat,I.num,decode,unitR,grid]
theorem hr : iR.Has bR := by norm_num [iR,bR,I.Has,I.byNat,I.num,decode,unitR,grid]
theorem hb : iB.Has beta := by norm_num [iB,beta,I.Has,I.byNat,I.num,decode,unitR,grid]
theorem ha : iA.Has target := by norm_num [iA,target,I.Has,I.byNat,I.num,decode,unitR,grid]

def b := J.const hc
def br := J.const hr
def A := J.const ha
def L := b*(h+x)
def u := one.frac (one+h.ex)
def G := one-D-h.ellJ
def g := G+x+x.ellJ
def C := one+D.sqJ-q.sqJ*a.sqJ
def z := (one-q).frac (two*q) * (q*(L-a)+g)
def k := ((-C)*(one-q.sqJ)).frac (two*two*q.sqJ)
def f := one.frac (one-q)
def e := k.frac (one+q)
def W := (D-one-a).ex

def row0 := g.sqJ-C-q.sqJ*(L-a).sqJ

def block (i : Fin 5) (sg sl : J) {t : ℝ} {ri : I} {p : Cover3}
    (ht : ri.Has t) (hn : t ≠ 0) (hp : p.Sound t (p0 i)) :=
  let T := axis i
  let r := J.const ht
  let U := w0 r T (fun _ => hn)
  let V₁ := w1 r T (fun _ => hn)
  let V₂ := w2 r T (fun _ => hn)
  let P₀ := G.sqJ-one-D.sqJ-q.sqJ*b*h*(b*h-two*a)
  let P₁ := two*(sl*G-sg*q.sqJ*b*(b*h-a))
  let P₂ := sl-q.sqJ*b.sqJ
  P₀*U+P₁*V₁+P₂*V₂+two*G*M ht hp.f+two*sl*N ht hp.g+P ht hp.q

theorem negHp : (-iC).Has (-23/20) := by rw [neg_div]; exact hc.neg
theorem negHm : (-iR).Has (-3/20) := by rw [neg_div]; exact hr.neg

def row1 :=
  b*(-(b*h)).ex*(block 0 (-one) zero hc (by norm_num [bC]) soundHp +
    block 1 one one negHp (by norm_num) soundXp)
def row2 :=
  b*(-(br*h)).ex*(block 0 (-one) zero hr (by norm_num [bR]) soundHm +
    block 1 one one negHm (by norm_num) soundXm)

def blend (r : (j : J) → J → (∀ X, j.val X ≠ 0) → J) :=
  (one-u)*r (-one) L (fun _ => neg_ne_zero.mpr one_ne_zero) +
    u*r (J.const hb.neg) L (fun _ => neg_ne_zero.mpr (by norm_num [beta]))

def tail0 := f*tailJ z k 2 (by decide) - e*tailJ z k 4 (by decide)
def tail1 := f.sqJ*tailJ z k 1 (by decide) - e.sqJ*tailJ z k 5 (by decide)
def tail2 := f.sqJ*f*tailJ z k 0 (by decide) + f.sqJ*e*tailJ z k 2 (by decide) -
  e.sqJ*f*tailJ z k 4 (by decide) - e.sqJ*e*tailJ z k 6 (by decide)

def row3 := blend w1-a*blend w0+W*tail1
def row4 := blend w2-two*a*blend w1+(a.sqJ-A)*blend w0+W*(tail2-A*tail0)

def rows : Fin 5 → J := ![row0,row1,row2,row3,row4]

def residual (v : V) : V := fun i => (rows i).val v

-- Entrywise envelopes of radius 10^(-6); these matrices are only
-- proposed numbers until each enclosure has reduced to true.
def E : Fin 5 → Fin 5 → ℤ :=
  ![
    ![-884381727,125263421,-1200493927,1044133620,-7176655630],
    ![-13063112,0,-222090148,112120301,323761588],
    ![-1232194093,0,-2396971376,2257703093,-4147134665],
    ![-37873368,-762482,74902847,-187671151,819073896],
    ![6924269,-4474072,835403663,-684786593,11144551112]]

def Y : Fin 5 → Fin 5 → ℤ :=
  ![
    ![-327769,57601629,-7011200,-48317569,-942363],
    ![80010648,223392612,-53144810,-208912766,40611706],
    ![-27901,-55502994,1572159,-30545274,4424431],
    ![-163777,-22260386,2281768,-61651466,5921422],
    ![24353,2846630,5376,-1552381,946377]]

def tiny : I := ⟨-(10^31),10^31⟩
def edge (i j : Fin 5) : I := (I.pt (E i j * 10^72)).expand (10^74)
def inside (g : J) (b : I) (d : Fin 5 → I) : Bool :=
  g.ok && g.b.fits b &&
    (g.d 0).fits (d 0) && (g.d 1).fits (d 1) && (g.d 2).fits (d 2) &&
    (g.d 3).fits (d 3) && (g.d 4).fits (d 4)

def test (i : Fin 5) := inside (rows i) tiny (edge i)

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 160000 in
theorem bound0 : test 0 = true := by decide +kernel

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 160000 in
theorem bound1 : test 1 = true := by decide +kernel

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 160000 in
theorem bound2 : test 2 = true := by decide +kernel

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 160000 in
theorem bound3 : test 3 = true := by decide +kernel

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 160000 in
theorem bound4 : test 4 = true := by decide +kernel

theorem inside_correct {g : J} {b : I} {d : Fin 5 → I}
    (h : inside g b d = true) : Good g.val b g.r d := by
  simp only [inside,Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨hg,hb⟩,h₀⟩,h₁⟩,h₂⟩,h₃⟩,h₄⟩ := h
  have hv (i : Fin 5) : (g.d i).fits (d i) = true := by
    fin_cases i <;> assumption
  have G := g.cert hg
  refine ⟨G.pt.enlarge hb,G.dom,?_⟩
  intro x hx y hy
  obtain ⟨v,H,K⟩ := G.dif x hx y hy
  exact ⟨v,fun i => (H i).enlarge (hv i),K⟩

theorem all_rows (i : Fin 5) : test i = true := by
  fin_cases i
  · exact bound0
  · exact bound1
  · exact bound2
  · exact bound3
  · exact bound4

def compressed (i : Fin 5) : J where
  val v := residual v i
  b := tiny
  r := (rows i).r
  d := edge i
  ok := true
  cert _ := inside_correct (g := rows i) (all_rows i)

def y (i j : Fin 5) : ℝ := Y i j / (10:ℝ)^8
def yI (i j : Fin 5) : I := I.pt (Y i j*10^72)

theorem y_ok (i j : Fin 5) : (yI i j).Has (y i j) := by
  have h := I.pt_has (Y i j*10^72)
  have e : decode (Y i j*10^72) = y i j := by
    norm_num [decode,unitR,grid,y]
    ring
  rw [e] at h
  exact h

def scaled {c : ℝ} {a : I} (h : a.Has c) (s : J) : J where
  val v := c*s.val v
  b := a*s.b
  r := a*s.r
  d i := a*s.d i
  ok := s.ok
  cert hb := by
    have g := s.cert hb
    refine ⟨h.mul g.pt,fun x hx => h.mul (g.dom x hx),?_⟩
    intro x hx y hy
    obtain ⟨v,hv,e⟩ := g.dif x hx y hy
    refine ⟨fun i => c*v i,fun i => h.mul (hv i),?_⟩
    rw [← mul_sub,e]
    simp only [lin,Finset.mul_sum,mul_assoc]

def hstep (i j : Fin 5) := scaled (y_ok i j) (compressed j)

def newton (i : Fin 5) := axis i -
  (hstep i 0+hstep i 1+hstep i 2+hstep i 3+hstep i 4)

def step (v : V) : V := fun i => (newton i).val v
def sLim := fun _ : Fin 5 => (⟨-(10^77),10^77⟩ : I)
def sBase (i : Fin 5) := (seedI i).expand (10^33)

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 160000 in
theorem next_test (i : Fin 5) :
    inside (newton i) (sBase i) sLim = true := by
  fin_cases i <;> decide +kernel

theorem next_good (i : Fin 5) : Good (fun v => step v i) (sBase i) (newton i).r sLim :=
  inside_correct (next_test i)

end Rows
end
end LocalBox

#print axioms LocalBox.Rows.hc
#print axioms LocalBox.Rows.hr
#print axioms LocalBox.Rows.hb
#print axioms LocalBox.Rows.ha
#print axioms LocalBox.Rows.negHp
#print axioms LocalBox.Rows.negHm
#print axioms LocalBox.Rows.bound0
#print axioms LocalBox.Rows.bound1
#print axioms LocalBox.Rows.bound2
#print axioms LocalBox.Rows.bound3
#print axioms LocalBox.Rows.bound4
#print axioms LocalBox.Rows.inside_correct
#print axioms LocalBox.Rows.all_rows
#print axioms LocalBox.Rows.y_ok
#print axioms LocalBox.Rows.next_test
#print axioms LocalBox.Rows.next_good
