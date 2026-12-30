import Mathlib.Analysis.Calculus.LHopital
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.FieldSimp

/-!
Scalar single-crossing and dimension rounding for the critical lower graph.
The integral bounds and the existence of the analytic profile are separate inputs.
-/

noncomputable section
open Set Real Filter
open scoped Topology
namespace CriticalGraph


abbrev S := Ioo (0:ℝ) 1
abbrev P := Ioc (0:ℝ) 1
abbrev R := Icc (19/64:ℝ) (5/8)
theorem subP : S ⊆ P := Ioo_subset_Ioc_self
theorem subR : R ⊆ S := Icc_subset_Ioo (by norm_num) (by norm_num)

/-- Continuous solution of an order equation. No nonvanishing derivative is assumed. -/
theorem bracket {T : Type} [TopologicalSpace T] {α β : ℝ} {W : Set T}
    {X : T → ℝ → ℝ} {x m : T → ℝ} {p : T}
    (hp : p ∈ W) (cx : ContinuousWithinAt x W p)
    (cX : ∀ z ∈ Ioo α β, ContinuousWithinAt (fun t => X t z) W p)
    (loc : ∀ t ∈ W, m t ∈ Ioo α β ∧ StrictMonoOn (X t) (Ioo α β) ∧ X t (m t) = x t) :
    ContinuousWithinAt m W p := by
  obtain ⟨hm,hs,he⟩ := loc p hp
  have ll := (eventually_mem_nhdsWithin (a := p) (s := W)).mono loc
  apply tendsto_order.mpr
  constructor
  · intro b hb
    obtain ⟨u,hub,hu⟩ := exists_between (max_lt hb hm.1)
    have hus : u ∈ Ioo α β := ⟨(le_max_right _ _).trans_lt hub,hu.trans hm.2⟩
    have h := hs hus hm hu
    rw [he] at h
    filter_upwards [ll, (show Tendsto _ _ _ from cX u hus).eventually_lt cx h] with t ht h1
    change X t u < x t at h1
    rw [← ht.2.2] at h1
    exact ((le_max_left _ _).trans_lt hub).trans ((ht.2.1.lt_iff_lt hus ht.1).mp h1)
  · intro b hb
    obtain ⟨u,hu,hub⟩ := exists_between (lt_min hb hm.2)
    have hus : u ∈ Ioo α β := ⟨hm.1.trans hu,hub.trans_le (min_le_right _ _)⟩
    have h := hs hm hus hu
    rw [he] at h
    filter_upwards [ll, (show Tendsto _ _ _ from cx).eventually_lt (cX u hus) h] with t ht h1
    change x t < X t u at h1
    rw [← ht.2.2] at h1
    exact ((ht.2.1.lt_iff_lt ht.1 hus).mp h1).trans (hub.trans_le (min_le_left _ _))

theorem div_sandwich {x y l r u v : ℝ} (hx : x ≠ 0) (ha : u ≤ y) (hb : y ≤ v)
    (h₁ : l < u / x ∧ u / x < r) (h₂ : l < v / x ∧ v / x < r) :
    l < y / x ∧ y / x < r := by
  rcases hx.lt_or_gt with h|h
  · exact ⟨h₂.1.trans_le (div_le_div_of_nonpos_of_le h.le hb),
      (div_le_div_of_nonpos_of_le h.le ha).trans_lt h₁.2⟩
  · exact ⟨h₁.1.trans_le (div_le_div_of_nonneg_right ha h.le),
      (div_le_div_of_nonneg_right hb h.le).trans_lt h₂.2⟩

theorem local_chord {g j : ℝ → ℝ} {a b x δ d ε : ℝ}
    (hg : ∀ z, dist z x < δ → HasDerivAt g (j z) z ∧ dist (j z) d < ε)
    (ha : dist a x < δ) (hb : dist b x < δ) (hab : a < b) :
    dist ((g b - g a) / (b-a)) d < ε := by
  have inside : ∀ z ∈ Icc a b, dist z x < δ := by
    intro z hz
    rw [dist_eq,abs_sub_lt_iff] at ha hb ⊢
    exact ⟨by linarith [hz.2],by linarith [hz.1]⟩
  obtain ⟨z,hz,he⟩ := exists_hasDerivAt_eq_slope g j hab
    (fun t ht => (hg _ (inside t ht)).1.continuousAt.continuousWithinAt)
    (fun t ht => (hg _ (inside t (Ioo_subset_Icc_self ht))).1)
  rw [← he]
  exact (hg z (inside z (Ioo_subset_Icc_self hz))).2

/-- Differentiate a support envelope with only continuity of its selected maximizer. -/
theorem envelope {G J : ℝ → ℝ → ℝ} {Y m : ℝ → ℝ} {x : ℝ}
    (cm : ContinuousAt m x)
    (cj : ContinuousAt (fun v : ℝ × ℝ => J v.1 v.2) (x,m x))
    (loc : ∀ᶠ z in 𝓝 x, m z ∈ S ∧ G z (m z) = Y z ∧
      ∀ u ∈ S, G z u ≤ Y z ∧ HasDerivAt (fun t => G t u) (J z u) z) :
    HasDerivAt Y (J x (m x)) x := by
  obtain ⟨hm,he,hs⟩ := loc.self_of_nhds
  rw [hasDerivAt_iff_tendsto_slope, Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨δ,hδ,hb⟩ := Metric.continuousAt_iff.mp cj ε hε
  obtain ⟨r,hr,hl⟩ := Metric.eventually_nhds_iff.mp loc
  let w := min r δ
  have hw : 0 < w := lt_min hr hδ
  have n : ∀ᶠ z in 𝓝 x, dist z x < w ∧ dist (m z) (m x) < δ :=
    (Metric.eventually_nhds_iff.mpr ⟨w,hw,fun _ h => h⟩).and
      (Metric.tendsto_nhds.mp cm δ hδ)
  filter_upwards [n.filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with y hy hne
  have hne' : y ≠ x := hne
  have hxy : dist x x < w := by simpa using hw
  obtain ⟨hm',he',hs'⟩ := hl (hy.1.trans_le (min_le_left _ _))
  have chord : ∀ u ∈ S, dist u (m x) < δ →
      dist ((G y u - G x u) / (y-x)) (J x (m x)) < ε := by
    intro u hu hu'
    have v : ∀ z, dist z x < w →
        HasDerivAt (fun t => G t u) (J z u) z ∧ dist (J z u) (J x (m x)) < ε := by
      intro z hz
      refine ⟨((hl (hz.trans_le (min_le_left _ _))).2.2 u hu).2, hb (x := (z,u)) ?_⟩
      rw [Prod.dist_eq]
      exact max_lt (hz.trans_le (min_le_right _ _)) hu'
    rcases hne'.lt_or_gt with h|h
    · simpa only [neg_sub_neg, ← neg_sub (G x u) (G y u), ← neg_sub x y,
        neg_div_neg_eq] using local_chord v hy.1 hxy h
    · exact local_chord v hxy hy.1 h
  have h₁ := chord (m x) hm (by simpa using hδ)
  have h₂ := chord (m y) hm' hy.2
  rw [slope_def_field]
  rw [dist_eq,abs_lt] at h₁ h₂ ⊢
  have h3 := (hs' _ hm).1
  have h4 := (hs _ hm').1
  have h := div_sandwich (x := y-x) (y := Y y - Y x)
    (l := J x (m x) - ε) (r := J x (m x) + ε)
    (u := G y (m x) - G x (m x)) (v := G y (m y) - G x (m y))
    (sub_ne_zero.mpr hne') (by linarith) (by linarith)
    ⟨by linarith,by linarith⟩ ⟨by linarith,by linarith⟩
  constructor <;> linarith

/-- Vertical divided difference extended by the derivative on the diagonal. -/
def vertical (G J : ℝ → ℝ → ℝ) (a t b : ℝ) : ℝ :=
  if b = a then J t a else (G t b - G t a)/(b-a)

theorem vertical_mul (G J : ℝ → ℝ → ℝ) (a t b : ℝ) :
    vertical G J a t b * (b-a) = G t b - G t a := by
  by_cases h : b = a
  · simp [h]
  · simp [vertical,h,div_mul_cancel₀ _ (sub_ne_zero.mpr h)]

theorem vertical_tendsto {G J : ℝ → ℝ → ℝ} {m : ℝ → ℝ} {p : ℝ}
    (cm : ContinuousAt m p)
    (cj : ContinuousAt (fun v : ℝ × ℝ => J v.1 v.2) (p,m p))
    (hd : ∀ᶠ v : ℝ × ℝ in 𝓝 (p,m p), HasDerivAt (G v.1) (J v.1 v.2) v.2) :
    Tendsto (fun t => vertical G J (m p) t (m t)) (𝓝 p) (𝓝 (J p (m p))) := by
  rw [Metric.tendsto_nhds]
  intro ε he
  obtain ⟨r,hr,h⟩ := Metric.eventually_nhds_iff.mp
    (hd.and (Metric.tendsto_nhds.mp cj ε he))
  filter_upwards [Metric.tendsto_nhds.mp cm r hr,
      Metric.tendsto_nhds.mp (show Tendsto (fun z => z) (𝓝 p) (𝓝 p) from tendsto_id) r hr] with t ht hu
  change dist t p < r at hu
  have w : ∀ z, dist z (m p) < r →
      HasDerivAt (G t) (J t z) z ∧ dist (J t z) (J p (m p)) < ε := by
    intro z hz
    exact h (y := (t,z)) (by rw [Prod.dist_eq]; exact max_lt hu hz)
  have hx : dist (m p) (m p) < r := by simpa using hr
  unfold vertical
  split_ifs with h1
  · exact (w _ hx).2
  · rcases lt_or_gt_of_ne h1 with hlt|hlt
    · simpa only [neg_sub_neg, ← neg_sub (G t (m p)) (G t (m t)), ← neg_sub (m p) (m t),
        neg_div_neg_eq] using local_chord w ht hx hlt
    · exact local_chord w hx ht hlt

theorem implicit_slope {K J : ℝ → ℝ → ℝ} {c : ℝ → ℝ} {p D : ℝ}
    (hc : ∀ᶠ z in 𝓝 p, K z (c z) = 0)
    (hp : HasDerivAt (fun z => K z (c p)) D p)
    (hv : Tendsto (fun z => vertical K J (c p) z (c z)) (𝓝 p) (𝓝 (J p (c p))))
    (hne : J p (c p) ≠ 0) :
    HasDerivAt c (-D/J p (c p)) p := by
  have L := (hasDerivAt_iff_tendsto_slope.mp hp).neg.div
    (hv.mono_left nhdsWithin_le_nhds) hne
  rw [hasDerivAt_iff_tendsto_slope]
  apply L.congr'
  filter_upwards [hc.filter_mono nhdsWithin_le_nhds,
    (hv.eventually_ne hne).filter_mono nhdsWithin_le_nhds] with z hz hn
  simp only [Pi.div_apply,slope_def_field]
  change -((K z (c p) - K p (c p))/(z-p))/vertical K J (c p) z (c z) =
    (c z - c p)/(z-p)
  apply (div_eq_iff hn).mpr
  rw [hc.self_of_nhds,sub_zero,← neg_div,div_mul_eq_mul_div,mul_comm (c z - c p),
    vertical_mul,hz,zero_sub]

theorem arc_slope {X J : ℝ → ℝ → ℝ} {c : ℝ → ℝ} {p D E : ℝ}
    (hc : HasDerivAt c E p)
    (hp : HasDerivAt (fun z => X z (c p)) D p)
    (hv : Tendsto (fun z => vertical X J (c p) z (c z)) (𝓝 p) (𝓝 (J p (c p)))) :
    HasDerivAt (fun z => X z (c z)) (D+J p (c p)*E) p := by
  have L := (hasDerivAt_iff_tendsto_slope.mp hp).add
    ((hv.mono_left nhdsWithin_le_nhds).mul (hasDerivAt_iff_tendsto_slope.mp hc))
  rw [hasDerivAt_iff_tendsto_slope]
  apply L.congr'
  filter_upwards with z
  simp only [slope_def_field,← mul_div_assoc,vertical_mul,← add_div]
  ring

abbrev P₀ := Icc (0:ℝ) 1
abbrev R₀ := Ioo (19/64:ℝ) (5/8)

theorem inP₀ : P ⊆ P₀ := Ioc_subset_Icc_self
theorem inR : R₀ ⊆ R := Ioo_subset_Icc_self
theorem oneP : (1:ℝ) ∈ P := ⟨zero_lt_one,le_rfl⟩

/-- The chart at p = 0 is used only on the compact slope interval.
L(p,m) is the intercept p(1+m-ℓ); B(p,x) is the normalized objective.
X is the abscissa as a function of the supporting slope. -/
structure Chart where
  X : ℝ → ℝ → ℝ
  K : ℝ → ℝ → ℝ
  Xp : ℝ → ℝ → ℝ
  Xm : ℝ → ℝ → ℝ
  Kp : ℝ → ℝ → ℝ
  L : ℝ → ℝ → ℝ
  B : ℝ → ℝ → ℝ
  m : ℝ → ℝ → ℝ
  cX : ContinuousOn (fun v : ℝ × ℝ => X v.1 v.2) (P₀ ×ˢ S)
  cK : ContinuousOn (fun v : ℝ × ℝ => K v.1 v.2) (P₀ ×ˢ S)
  cL : ContinuousOn (fun v : ℝ × ℝ => L v.1 v.2) (P ×ˢ S)
  cXp : ContinuousOn (fun v : ℝ × ℝ => Xp v.1 v.2) (P₀ ×ˢ R)
  cXm : ContinuousOn (fun v : ℝ × ℝ => Xm v.1 v.2) (P₀ ×ˢ R)
  Xzero : ∀ u ∈ R, X 0 u = 0
  Xord : ∀ p ∈ P, StrictMonoOn (X p) S
  solve : ∀ p ∈ P, ∀ x : ℝ, 0 < x → m p x ∈ S ∧ X p (m p x) = x
  exactPrice : ∀ p ∈ P, ∀ x : ℝ, 0 < x → m p x * x + L p (m p x) = B p x
  minor : ∀ p ∈ P, ∀ u ∈ S, ∀ x : ℝ, 0 < x → u*x + L p u ≤ B p x
  intercept : ∀ p ∈ S, ∀ u ∈ S, HasDerivAt (fun t => L t u) (-K p u) p
  right : ∀ p ∈ S, ∀ u ∈ R, HasDerivAt (fun t => X t u) (Xp p u) p
  down : ∀ p ∈ S, ∀ u ∈ R₀, HasDerivAt (X p) (Xm p u) u
  across : ∀ p ∈ S, ∀ u ∈ R₀, HasDerivAt (fun t => K t u) (Kp p u) p
  mixed : ∀ p ∈ P₀, ∀ u ∈ R₀, HasDerivAt (K p) (Xp p u) u
  tested : ∀ p ∈ P₀, ∀ u ∈ R, 0 < Xp p u
  low : ∀ p ∈ P₀, ∀ u ∈ S, u ≤ 19/64 → K p u < 0
  high : ∀ p ∈ P₀, ∀ u ∈ S, 5/8 ≤ u → 0 < K p u
  hess : ∀ p ∈ S, ∀ u ∈ R₀, K p u = 0 →
    (5/2:ℝ)*Xp p u < (Xp p u)^2-Xm p u*Kp p u

variable (G : Chart) {p q x y u t : ℝ}

theorem fixed_X (hu : u ∈ S) : ContinuousOn (fun t => G.X t u) P₀ := by
  exact G.cX.comp (continuousOn_id.prodMk continuousOn_const) (fun _ ht => ⟨ht,hu⟩)

theorem fixed_K (hu : u ∈ S) : ContinuousOn (fun t => G.K t u) P₀ := by
  exact G.cK.comp (continuousOn_id.prodMk continuousOn_const) (fun _ ht => ⟨ht,hu⟩)

theorem K_cont (hp : p ∈ P₀) : ContinuousOn (G.K p) R := by
  exact G.cK.comp (continuousOn_const.prodMk continuousOn_id) (fun _ ht => ⟨hp,subR ht⟩)

theorem K_rises (hp : p ∈ P₀) : StrictMonoOn (G.K p) R := by
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _) (K_cont G hp)
  rw [interior_Icc]
  intro z hz
  rw [(G.mixed p hp z hz).deriv]
  exact G.tested p hp z (inR hz)

theorem X_rises (hu : u ∈ R) : StrictMonoOn (fun z => G.X z u) P₀ := by
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _) (fixed_X G (subR hu))
  rw [interior_Icc]
  intro z hz
  rw [(G.right z hz u hu).deriv]
  exact G.tested z (inP₀ (subP hz)) u hu

theorem K_root (hp : p ∈ P₀) : ∃! z : ℝ, z ∈ S ∧ G.K p z = 0 := by
  have hl := G.low p hp (19/64) (by norm_num [S]) le_rfl
  have hh := G.high p hp (5/8) (by norm_num [S]) le_rfl
  obtain ⟨z,hz,he⟩ := intermediate_value_Icc (by norm_num : (19/64:ℝ) ≤ 5/8)
    (K_cont G hp) (show (0:ℝ) ∈ Icc _ _ from ⟨hl.le,hh.le⟩)
  refine ⟨z,⟨subR hz,he⟩,?_⟩
  rintro w ⟨hw,ew⟩
  have h₁ : 19/64 < w := lt_of_not_ge (fun h => (G.low p hp w hw h).ne ew)
  have h₂ : w < 5/8 := lt_of_not_ge (fun h => (G.high p hp w hw h).ne' ew)
  exact (K_rises G hp).injOn ⟨h₁.le,h₂.le⟩ hz (ew.trans he.symm)

def center (p : ℝ) : ℝ :=
  if hp : p ∈ P₀ then Classical.choose (K_root G hp).exists else 0

def mark (p : ℝ) : ℝ := G.X p (center G p)

theorem center_ok (hp : p ∈ P₀) : center G p ∈ S ∧ G.K p (center G p) = 0 := by
  unfold center
  simp only [hp, ↓reduceDIte]
  exact Classical.choose_spec (K_root G hp).exists

theorem center_mem (hp : p ∈ P₀) : center G p ∈ R₀ := by
  obtain ⟨h,e⟩ := center_ok G hp
  exact ⟨lt_of_not_ge fun t => (G.low p hp _ h t).ne e,
    lt_of_not_ge fun t => (G.high p hp _ h t).ne' e⟩

theorem center_cts : ContinuousOn (center G) P₀ := by
  intro z hz
  refine bracket (α := 19/64) (β := 5/8) (X := G.K)
    (x := fun _ => 0) hz continuousWithinAt_const ?_ ?_
  · exact fun _ ht => fixed_K G (subR (inR ht)) _ hz
  · exact fun _ hp => ⟨center_mem G hp,(K_rises G hp).mono inR,(center_ok G hp).2⟩

theorem mark_cts : ContinuousOn (mark G) P₀ := by
  exact G.cX.comp (continuousOn_id.prodMk (center_cts G))
    (fun _ ht => ⟨ht,(center_ok G ht).1⟩)

theorem open_rect (hp : p ∈ S) (hu : u ∈ R₀) : S ×ˢ R₀ ∈ 𝓝 (p,u) :=
  (isOpen_Ioo.prod isOpen_Ioo).mem_nhds ⟨hp,hu⟩

theorem S_near (hp : p ∈ S) : P₀ ∈ 𝓝 p := Icc_mem_nhds hp.1 hp.2

theorem center_deriv (hp : p ∈ S) :
    HasDerivAt (center G) (-G.Kp p (center G p)/G.Xp p (center G p)) p := by
  have hp₀ := inP₀ (subP hp)
  have hc := center_mem G hp₀
  have n := open_rect hp hc
  refine implicit_slope (K := G.K) (J := G.Xp) ?_ (G.across p hp _ hc) ?_
    (G.tested _ hp₀ _ (inR hc)).ne'
  · exact (eventually_mem_set.mpr (S_near hp)).mono fun _ h => (center_ok G h).2
  · apply vertical_tendsto ((center_cts G).continuousAt (S_near hp))
    · exact G.cXp.continuousAt (mem_of_superset n
        fun _ h => ⟨inP₀ (subP h.1),inR h.2⟩)
    · exact (eventually_mem_set.mpr n).mono fun _ h => G.mixed _ (inP₀ (subP h.1)) _ h.2

def determinant (p : ℝ) := (G.Xp p (center G p))^2 -
    G.Xm p (center G p) * G.Kp p (center G p)

theorem mark_deriv (hp : p ∈ S) :
    HasDerivAt (mark G) (determinant G p / G.Xp p (center G p)) p := by
  have hp₀ := inP₀ (subP hp)
  have hc := center_mem G hp₀
  have n := open_rect hp hc
  have e : determinant G p / G.Xp p (center G p) =
      G.Xp p (center G p) + G.Xm p (center G p) *
      (-G.Kp p (center G p)/G.Xp p (center G p)) := by
    have h := (G.tested _ hp₀ _ (inR hc)).ne'
    unfold determinant
    field_simp
    ring
  rw [e]
  refine arc_slope (J := G.Xm) (center_deriv G hp)
    (G.right p hp _ (inR hc)) ?_
  apply vertical_tendsto (center_deriv G hp).continuousAt
  · exact G.cXm.continuousAt (mem_of_superset n
      fun _ h => ⟨inP₀ (subP h.1),inR h.2⟩)
  · exact (eventually_mem_set.mpr n).mono fun _ h => G.down _ h.1 _ h.2

theorem mark_speed (hp : p ∈ S) : 5/2 < deriv (mark G) p := by
  have hp₀ := inP₀ (subP hp)
  have hc := center_mem G hp₀
  rw [(mark_deriv G hp).deriv]
  exact (lt_div_iff₀ (G.tested _ hp₀ _ (inR hc))).mpr
    (G.hess _ hp _ hc (center_ok G hp₀).2)

theorem mark_rises : StrictMonoOn (mark G) P₀ := by
  apply strictMonoOn_of_deriv_pos (convex_Icc _ _) (mark_cts G)
  rw [interior_Icc]
  exact fun _ hp => lt_trans (by norm_num) (mark_speed G hp)

theorem mark_zero : mark G 0 = 0 := G.Xzero _ (inR (center_mem G (left_mem_Icc.mpr zero_le_one)))

theorem mark_pos (hp : p ∈ P) : 0 < mark G p := by
  have h := mark_rises G (left_mem_Icc.mpr zero_le_one) (inP₀ hp) hp.1
  rwa [mark_zero] at h

theorem slope_cont_p (hx : 0 < x) : ContinuousOn (fun z => G.m z x) P := by
  intro p hp
  exact bracket (X := G.X) (α := 0) (β := 1) (x := fun _ => x)
    hp continuousWithinAt_const (fun _ hu => (fixed_X G hu).mono inP₀ _ hp)
    (fun _ ht => ⟨(G.solve _ ht _ hx).1,G.Xord _ ht,(G.solve _ ht _ hx).2⟩)

theorem slope_cont_x (hp : p ∈ P) : ContinuousOn (G.m p) (Ioi 0) := by
  intro x hx
  exact bracket (X := fun _ => G.X p) (α := 0) (β := 1) (x := id)
    hx continuousWithinAt_id (fun _ _ => continuousWithinAt_const)
    (fun _ ht => ⟨(G.solve _ hp _ ht).1,G.Xord _ hp,(G.solve _ hp _ ht).2⟩)

theorem price_cts (hx : 0 < x) : ContinuousOn (fun z => G.B z x) P := by
  have a := slope_cont_p G hx
  have b := G.cL.comp (continuousOn_id.prodMk a) (show MapsTo
    (fun z => (id z,G.m z x)) P (P ×ˢ S) from fun _ h => ⟨h,(G.solve _ h _ hx).1⟩)
  exact ((a.mul continuousOn_const).add b).congr (fun _ h => (G.exactPrice _ h x hx).symm)

theorem price_deriv_p (hp : p ∈ S) (hx : 0 < x) :
    HasDerivAt (fun z => G.B z x) (-G.K p (G.m p x)) p := by
  have h := subP hp
  have w := (G.solve _ h _ hx).1
  have n : P ∈ 𝓝 p := Ioc_mem_nhds hp.1 hp.2
  refine envelope (G := fun z v => v*x+G.L z v) (J := fun z v => -G.K z v)
    ((slope_cont_p G hx).continuousAt n) ?_ ?_
  · exact (G.cK.continuousAt (mem_of_superset
      ((isOpen_Ioo.prod isOpen_Ioo).mem_nhds (show (p,G.m p x) ∈ S ×ˢ S from ⟨hp,w⟩))
      (fun _ v => ⟨inP₀ (subP v.1),v.2⟩))).neg
  · filter_upwards [Ioo_mem_nhds hp.1 hp.2] with z hz
    have hz' := subP hz
    exact ⟨(G.solve _ hz' _ hx).1,G.exactPrice _ hz' _ hx,fun v hv =>
      ⟨G.minor _ hz' _ hv _ hx,(G.intercept _ hz _ hv).const_add (v*x)⟩⟩

theorem price_deriv_x (hp : p ∈ P) (hx : 0 < x) :
    HasDerivAt (G.B p) (G.m p x) x := by
  refine envelope (G := fun z v => v*z+G.L p v) (J := fun _ v => v)
    ((slope_cont_x G hp).continuousAt (Ioi_mem_nhds hx)) continuousAt_snd ?_
  filter_upwards [Ioi_mem_nhds hx] with z hz
  refine ⟨(G.solve _ hp _ hz).1,G.exactPrice _ hp _ hz,
    fun v hv => ⟨G.minor _ hp _ hv _ hz,?_⟩⟩
  simpa using ((hasDerivAt_id' z).const_mul v).add_const (G.L p v)

theorem order_slope (hp : p ∈ P) (hx : 0 < x) :
    (G.m p x < center G p ↔ x < mark G p) ∧
    (center G p < G.m p x ↔ mark G p < x) := by
  obtain ⟨ha,hb⟩ := G.solve _ hp _ hx
  have hc := (center_ok G (inP₀ hp)).1
  have h₁ := (G.Xord _ hp).lt_iff_lt ha hc
  have h₂ := (G.Xord _ hp).lt_iff_lt hc ha
  rw [hb] at h₁ h₂
  exact ⟨h₁.symm,h₂.symm⟩

theorem left_K (hp : p ∈ P₀) (hu : u ∈ S) (hl : u < center G p) : G.K p u < 0 := by
  by_cases h : u ≤ 19/64
  · exact G.low _ hp _ hu h
  have hc := center_mem G hp
  exact (K_rises G hp ⟨(lt_of_not_ge h).le,(hl.trans hc.2).le⟩
    (inR hc) hl).trans_eq (center_ok G hp).2

theorem right_K (hp : p ∈ P₀) (hu : u ∈ S) (hl : center G p < u) : 0 < G.K p u := by
  by_cases h : 5/8 ≤ u
  · exact G.high _ hp _ hu h
  have hc := center_mem G hp
  exact (center_ok G hp).2.symm.trans_lt (K_rises G hp (inR hc)
    ⟨(hc.1.trans hl).le,(lt_of_not_ge h).le⟩ hl)

theorem price_falls (hp : p ∈ P) (hq : q ∈ P) (h : q < p) (hx : mark G p ≤ x) :
    G.B p x < G.B q x := by
  have xp := (mark_pos G hp).trans_le hx
  have i := (Icc_subset_Ioc_iff h.le).mpr (show 0 < q ∧ p ≤ 1 from ⟨hq.1,hp.2⟩)
  have down : StrictAntiOn (fun z => G.B z x) (Icc q p) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc _ _) ((price_cts G xp).mono i)
    rw [interior_Icc]
    intro z hz
    have hs : z ∈ S := ⟨hq.1.trans hz.1,hz.2.trans_le hp.2⟩
    have ht := subP hs
    rw [(price_deriv_p G hs xp).deriv]
    exact neg_neg_of_pos (right_K G (inP₀ ht) (G.solve _ ht _ xp).1
      ((order_slope G ht xp).2.mpr ((mark_rises G (inP₀ ht) (inP₀ hp) hz.2).trans_le hx)))
  exact down (left_mem_Icc.mpr h.le) (right_mem_Icc.mpr h.le) h

theorem price_rises (hp : p ∈ P) (hq : q ∈ P) (h : q < p) (hx : 0 < x) (hxq : x ≤ mark G q) :
    G.B q x < G.B p x := by
  have i := (Icc_subset_Ioc_iff h.le).mpr (show 0 < q ∧ p ≤ 1 from ⟨hq.1,hp.2⟩)
  have up : StrictMonoOn (fun z => G.B z x) (Icc q p) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc _ _) ((price_cts G hx).mono i)
    rw [interior_Icc]
    intro z hz
    have hs : z ∈ S := ⟨hq.1.trans hz.1,hz.2.trans_le hp.2⟩
    have ht := subP hs
    rw [(price_deriv_p G hs hx).deriv]
    exact neg_pos.mpr (left_K G (inP₀ ht) (G.solve _ ht _ hx).1
      ((order_slope G ht hx).1.mpr
        (hxq.trans_lt (mark_rises G (inP₀ hq) (inP₀ ht) hz.1))))
  exact up (left_mem_Icc.mpr h.le) (right_mem_Icc.mpr h.le) h

theorem slope_order (hp : p ∈ P) (hq : q ∈ P) (h : q < p)
    (hx : x ∈ Icc (mark G q) (mark G p)) : G.m p x < G.m q x := by
  have xx := (mark_pos G hq).trans_le hx.1
  have h₁ : G.m p x ≤ center G p := le_of_not_gt fun a =>
    hx.2.not_gt ((order_slope G hp xx).2.mp a)
  have h₂ : center G q ≤ G.m q x := le_of_not_gt fun a =>
    hx.1.not_gt ((order_slope G hq xx).1.mp a)
  rcases lt_or_ge (G.m p x) (19/64) with hl|hl
  · exact hl.trans_le ((center_mem G (inP₀ hq)).1.le.trans h₂)
  · have hu : G.m p x ∈ R := ⟨hl,h₁.trans (center_mem G (inP₀ hp)).2.le⟩
    have hw : G.X q (G.m p x) < G.X p (G.m p x) := X_rises G hu (inP₀ hq) (inP₀ hp) h
    obtain ⟨hv,he⟩ := G.solve _ hq _ xx
    apply ((G.Xord _ hq).lt_iff_lt (subR hu) hv).mp
    rw [he]
    exact hw.trans_eq (G.solve _ hp _ xx).2

def diff (p q : ℝ) : ℝ → ℝ := G.B p - G.B q

theorem diff_slope (hp : p ∈ P) (hq : q ∈ P) (h : q < p)
    (hx : x ∈ Icc (mark G q) (mark G p)) :
    deriv (diff G p q) x < 0 := by
  have xx := (mark_pos G hq).trans_le hx.1
  unfold diff
  rw [((price_deriv_x G hp xx).sub (price_deriv_x G hq xx)).deriv]
  exact sub_neg.mpr (slope_order G hp hq h hx)

theorem diff_cts (hp : p ∈ P) (hq : q ∈ P) :
    ContinuousOn (diff G p q) (Icc (mark G q) (mark G p)) := by
  intro z hz
  have xx := (mark_pos G hq).trans_le hz.1
  exact ((price_deriv_x G hp xx).sub
    (price_deriv_x G hq xx)).continuousAt.continuousWithinAt

theorem transverse (hp : p ∈ P) (hq : q ∈ P) (h : q < p) :
    StrictAntiOn (diff G p q) (Icc (mark G q) (mark G p)) := by
  apply strictAntiOn_of_deriv_neg (convex_Icc _ _) (diff_cts G hp hq)
  rw [interior_Icc]
  exact fun _ hv => diff_slope G hp hq h (Ioo_subset_Icc_self hv)

theorem at_tie (hp : p ∈ P) (hq : q ∈ P) (h : q < p)
    (hx : 0 < x) (e : G.B p x = G.B q x) :
    x ∈ Ioo (mark G q) (mark G p) := by
  exact ⟨lt_of_not_ge fun u => (price_rises G hp hq h hx u).ne' e,
    lt_of_not_ge fun u => (price_falls G hp hq h u).ne e⟩

theorem crossing (hp : p ∈ P) (hq : q ∈ P) (h : q < p) :
    ∃! z : ℝ, 0 < z ∧ G.B p z = G.B q z := by
  have hlt := mark_rises G (inP₀ hq) (inP₀ hp) h
  have ha : diff G p q (mark G p) < 0 := sub_neg.mpr (price_falls G hp hq h le_rfl)
  have hb : 0 < diff G p q (mark G q) :=
    sub_pos.mpr (price_rises G hp hq h (mark_pos G hq) le_rfl)
  obtain ⟨z,hz,he⟩ := intermediate_value_Icc' hlt.le (diff_cts G hp hq)
    (show (0:ℝ) ∈ Icc _ _ from ⟨ha.le,hb.le⟩)
  refine ⟨z,⟨(mark_pos G hq).trans_le hz.1,sub_eq_zero.mp he⟩,?_⟩
  rintro v ⟨hv,ev⟩
  exact (transverse G hp hq h).injOn (Ioo_subset_Icc_self (at_tie G hp hq h hv ev))
    hz ((sub_eq_zero.mpr ev).trans he.symm)

theorem crossing_order (hp : p ∈ P) (hq : q ∈ P) (h : q < p)
    (hx : 0 < x) (e : G.B p x = G.B q x) (hy : 0 < y) :
    (y < x → G.B q y < G.B p y) ∧ (x < y → G.B p y < G.B q y) := by
  have hm := at_tie G hp hq h hx e
  have hl := Ioo_subset_Icc_self hm
  have hu : diff G p q x = 0 := sub_eq_zero.mpr e
  constructor
  · intro k
    rcases le_total y (mark G q) with l|l
    · exact price_rises G hp hq h hy l
    · have r := transverse G hp hq h ⟨l,(k.trans hm.2).le⟩ hl k
      rw [hu] at r
      exact sub_pos.mp r
  · intro k
    rcases le_total (mark G p) y with l|l
    · exact price_falls G hp hq h l
    · have r := transverse G hp hq h hl ⟨(hm.1.trans k).le,l⟩ k
      rw [hu] at r
      exact sub_neg.mp r

theorem two_readings (hp : p ∈ P) (hq : q ∈ P) (hx : 0 < x) (hy : 0 < y) (h : x ≠ y)
    (e : G.B p x = G.B q x) (f : G.B p y = G.B q y) : p = q := by
  rcases lt_trichotomy q p with k|k|k
  · exact False.elim (h ((crossing G hp hq k).unique ⟨hx,e⟩ ⟨hy,f⟩))
  · exact k.symm
  · exact False.elim (h ((crossing G hq hp k).unique ⟨hx,e.symm⟩ ⟨hy,f.symm⟩))

def StrictBest (p x : ℝ) := p ∈ P ∧ ∀ q ∈ P, q ≠ p → G.B p x < G.B q x

def Active (p x : ℝ) := p ∈ P ∧ mark G p ≤ x ∧ (p = 1 ∨ x = mark G p)

theorem active_exists (hx : 0 < x) : ∃ p, Active G p x := by
  rcases le_total (mark G 1) x with h|h
  · exact ⟨1,oneP,h,Or.inl rfl⟩
  · obtain ⟨v,hv,he⟩ := intermediate_value_Icc zero_le_one (mark_cts G)
      (show x ∈ Icc _ _ from ⟨(mark_zero G).le.trans hx.le,h⟩)
    have ht : 0 < v := lt_of_le_of_ne hv.1 fun e =>
      hx.ne ((mark_zero G).symm.trans ((congrArg (mark G) e).trans he))
    exact ⟨v,⟨ht,hv.2⟩,he.le,Or.inr he.symm⟩

theorem active_wins (h : Active G p x) : StrictBest G p x := by
  refine ⟨h.1,?_⟩
  intro q hq hn
  rcases hn.lt_or_gt with hl|hl
  · exact price_falls G h.1 hq hl h.2.1
  · have e := h.2.2.resolve_left ((hl.trans_le hq.2).ne)
    exact price_rises G hq h.1 hl ((mark_pos G h.1).trans_le h.2.1) e.le

theorem best_only (hp : StrictBest G p x) (hq : StrictBest G q x) : p = q :=
  by_contra fun h => (hp.2 q hq.1 (Ne.symm h)).not_ge (hq.2 p hp.1 h).le

theorem real_dimension (hx : 0 < x) : ∃! p, StrictBest G p x := by
  obtain ⟨v,hv⟩ := active_exists G hx
  exact ⟨v,active_wins G hv,fun _ h => best_only G h (active_wins G hv)⟩

theorem best_iff_active (hx : 0 < x) : StrictBest G p x ↔ Active G p x := by
  refine ⟨fun h => ?_,active_wins G⟩
  obtain ⟨v,hv⟩ := active_exists G hx
  rwa [best_only G h (active_wins G hv)]

def invN (n : ℕ) : ℝ := 1 / (n:ℝ)
def champion (x : ℝ) (n : ℕ) :=
  0 < n ∧ ∀ j : ℕ, 0 < j → G.B (invN n) x ≤ G.B (invN j) x

variable {j n : ℕ}

theorem invN_mem (hn : 0 < n) : invN n ∈ P := by
  have h : (1:ℝ) ≤ (n:ℝ) := by exact_mod_cast hn
  exact ⟨one_div_pos.mpr (zero_lt_one.trans_le h), by
    simpa [invN] using one_div_le_one_div_of_le zero_lt_one h⟩

theorem invN_anti (hn : 0 < n) (h : n < j) : invN j < invN n :=
  one_div_lt_one_div_of_lt (Nat.cast_pos.mpr hn) (by exact_mod_cast h)

theorem dim_pos (hp : p ∈ P) : 1 ≤ 1/p := by
  rw [le_div_iff₀ hp.1,one_mul]
  exact hp.2

theorem floor_ok (hp : p ∈ P) : 0 < ⌊1/p⌋₊ ∧ p ≤ invN ⌊1/p⌋₊ := by
  have h := Nat.floor_pos.mpr (dim_pos hp)
  have t := one_div_le_one_div_of_le (Nat.cast_pos.mpr h)
    (Nat.floor_le (zero_le_one.trans (dim_pos hp)))
  rw [one_div_one_div] at t
  exact ⟨h,t⟩

theorem ceil_ok (hp : p ∈ P) : 0 < ⌈1/p⌉₊ ∧ invN ⌈1/p⌉₊ ≤ p := by
  have h := one_div_pos.mpr hp.1
  have t := one_div_le_one_div_of_le h (Nat.le_ceil _)
  rw [one_div_one_div] at t
  exact ⟨Nat.cast_pos.mp (h.trans_le (Nat.le_ceil _)),t⟩

theorem below_floor (hp : Active G p x) (hn : 0 < n) (h : n < ⌊1/p⌋₊) :
    G.B (invN ⌊1/p⌋₊) x < G.B (invN n) x := by
  obtain ⟨hf,hl⟩ := floor_ok hp.1
  have h₁ := invN_anti hn h
  have h₂ := (hl.trans_lt h₁).trans_le (invN_mem hn).2
  have h₃ := hp.2.2.resolve_left h₂.ne
  exact price_rises G (invN_mem hn) (invN_mem hf) h₁
    ((mark_pos G hp.1).trans_le hp.2.1)
    (h₃.le.trans ((mark_rises G).monotoneOn (inP₀ hp.1) (inP₀ (invN_mem hf)) hl))

theorem above_ceil (hp : Active G p x) (h : ⌈1/p⌉₊ < n) :
    G.B (invN ⌈1/p⌉₊) x < G.B (invN n) x := by
  obtain ⟨hc,hl⟩ := ceil_ok hp.1
  exact price_falls G (invN_mem hc) (invN_mem (hc.trans h)) (invN_anti hc h)
    (((mark_rises G).monotoneOn (inP₀ (invN_mem hc)) (inP₀ hp.1) hl).trans hp.2.1)

theorem two_integers (hp : Active G p x) (hn : 0 < n) :
    n = ⌊1/p⌋₊ ∨ n = ⌈1/p⌉₊ ∨
      min (G.B (invN ⌊1/p⌋₊) x) (G.B (invN ⌈1/p⌉₊) x) < G.B (invN n) x := by
  rcases lt_trichotomy n ⌊1/p⌋₊ with h|h|h
  · exact Or.inr (Or.inr ((min_le_left _ _).trans_lt (below_floor G hp hn h)))
  · exact Or.inl h
  have h1 : (⌊1/p⌋₊ : ℝ)+1 ≤ (n:ℝ) := by exact_mod_cast h
  have hc := Nat.ceil_le.mpr (Nat.lt_floor_add_one (1/p) |>.le.trans h1)
  rcases hc.eq_or_lt with he|he
  · exact Or.inr (Or.inl he.symm)
  · exact Or.inr (Or.inr ((min_le_right _ _).trans_lt (above_ceil G hp he)))

theorem integer_min (hp : Active G p x) (hn : 0 < n) :
    champion G x n ↔ G.B (invN n) x =
      min (G.B (invN ⌊1/p⌋₊) x) (G.B (invN ⌈1/p⌉₊) x) := by
  have h1 : ∀ i, 0 < i → min (G.B (invN ⌊1/p⌋₊) x) (G.B (invN ⌈1/p⌉₊) x) ≤
      G.B (invN i) x := by
    intro i hi
    rcases two_integers G hp hi with rfl|rfl|u
    · exact min_le_left _ _
    · exact min_le_right _ _
    · exact u.le
  exact ⟨fun h => le_antisymm
    (le_min (h.2 _ (floor_ok hp.1).1) (h.2 _ (ceil_ok hp.1).1)) (h1 n hn),
    fun h => ⟨hn,fun i hi => h.le.trans (h1 i hi)⟩⟩

theorem integer_winner (hx : 0 < x) : ∃ n, champion G x n := by
  obtain ⟨v,hv⟩ := active_exists G hx
  rcases le_total (G.B (invN ⌊1/v⌋₊) x) (G.B (invN ⌈1/v⌉₊) x) with h|h
  · exact ⟨_,(integer_min G hv (floor_ok hv.1).1).mpr (min_eq_left h).symm⟩
  · exact ⟨_,(integer_min G hv (ceil_ok hv.1).1).mpr (min_eq_right h).symm⟩

theorem consecutive (hx : 0 < x) (hn : champion G x n) (hj : champion G x j)
    (lt : n < j) : j = n + 1 := by
  obtain ⟨v,hv⟩ := active_exists G hx
  have h₁ : ⌊1/v⌋₊ ≤ n := le_of_not_gt fun h =>
    (below_floor G hv hn.1 h).not_ge (hn.2 _ (floor_ok hv.1).1)
  have h₂ : j ≤ ⌈1/v⌉₊ := le_of_not_gt fun h =>
    (above_ceil G hv h).not_ge (hj.2 _ (ceil_ok hv.1).1)
  apply le_antisymm _ lt
  refine h₂.trans (Nat.ceil_le.mpr ?_)
  rw [Nat.cast_succ]
  exact (Nat.lt_floor_add_one _).le.trans (by gcongr)

theorem unique_at_mark (hn : 0 < n) :
    ∀ i, champion G (mark G (invN n)) i ↔ i = n := by
  have h := invN_mem hn
  have a := active_wins G (show Active G (invN n) (mark G (invN n)) from
    ⟨h,le_rfl,Or.inr rfl⟩)
  intro i
  constructor
  · intro hi
    by_contra hne
    apply (a.2 _ (invN_mem hi.1) ?_).not_ge (hi.2 n hn)
    rcases lt_or_gt_of_ne hne with hi'|hi'
    · exact (invN_anti hi.1 hi').ne'
    · exact (invN_anti hn hi').ne
  · rintro rfl
    refine ⟨hn,fun k hk => ?_⟩
    by_cases e : invN k = invN i
    · rw [e]
    · exact (a.2 _ (invN_mem hk) e).le

theorem neighbor_pair (hn : 0 < n)
    (hx : x ∈ Icc (mark G (invN (n+1))) (mark G (invN n))) (hj : 0 < j) :
    j = n ∨ j = n+1 ∨ min (G.B (invN n) x) (G.B (invN (n+1)) x) < G.B (invN j) x := by
  have hn' := Nat.succ_pos n
  have pos := (mark_pos G (invN_mem hn')).trans_le hx.1
  rcases lt_trichotomy j n with h|h|h
  · exact Or.inr (Or.inr ((min_le_left _ _).trans_lt
      (price_rises G (invN_mem hj) (invN_mem hn) (invN_anti hj h) pos hx.2)))
  · exact Or.inl h
  rcases (show n+1 ≤ j from h).eq_or_lt with he|hl
  · exact Or.inr (Or.inl he.symm)
  exact Or.inr (Or.inr ((min_le_right _ _).trans_lt
    (price_falls G (invN_mem hn') (invN_mem hj) (invN_anti hn' hl) hx.1)))

theorem tie_wins (hn : 0 < n) (hx : 0 < x) (he : G.B (invN n) x = G.B (invN (n+1)) x) :
    ∀ j, champion G x j ↔ j = n ∨ j = n+1 := by
  have ht := at_tie G (invN_mem hn) (invN_mem (Nat.succ_pos n))
    (invN_anti hn (Nat.lt_succ_self n)) hx he
  have near := fun i => neighbor_pair G hn (Ioo_subset_Icc_self ht) (j := i)
  have h1 : ∀ k, 0 < k → G.B (invN n) x ≤ G.B (invN k) x := by
    intro k hk
    rcases near k hk with eq|eq|gt
    · exact le_of_eq (by rw [eq])
    · exact le_of_eq (by rw [eq,he])
    · rw [← he,min_self] at gt
      exact gt.le
  intro i
  constructor
  · intro hi
    rcases near i hi.1 with eq|eq|gt
    · exact Or.inl eq
    · exact Or.inr eq
    · rw [← he,min_self] at gt
      exact False.elim (gt.not_ge (hi.2 _ hn))
  · rintro (rfl|rfl)
    · exact ⟨hn,h1⟩
    · exact ⟨Nat.succ_pos _,fun _ h => he.symm.le.trans (h1 _ h)⟩

theorem integer_switch (hn : 0 < n) :
    ∃! x : ℝ, 0 < x ∧ champion G x n ∧ champion G x (n+1) := by
  have hn' := Nat.succ_pos n
  have h := crossing G (invN_mem hn) (invN_mem hn') (invN_anti hn (Nat.lt_succ_self n))
  obtain ⟨z,⟨hz,e⟩,hu⟩ := h
  have eq := tie_wins G hn hz e
  exact ⟨z,⟨hz,(eq _).mpr (Or.inl rfl),(eq _).mpr (Or.inr rfl)⟩,
    fun y hy => hu y ⟨hy.1,le_antisymm (hy.2.1.2 _ hn') (hy.2.2.2 _ hn)⟩⟩

theorem slope_drop (hn : 0 < n) (hx : 0 < x)
    (h₁ : champion G x n) (h₂ : champion G x (n+1)) :
    deriv (G.B (invN n)) x < deriv (G.B (invN (n+1))) x := by
  have h := invN_anti hn (Nat.lt_succ_self n)
  have u₁ := invN_mem hn
  have u₂ := invN_mem (Nat.succ_pos n)
  have he := le_antisymm (h₁.2 _ (Nat.succ_pos n)) (h₂.2 _ hn)
  rw [(price_deriv_x G u₁ hx).deriv,(price_deriv_x G u₂ hx).deriv]
  exact slope_order G u₁ u₂ h (Ioo_subset_Icc_self (at_tie G u₁ u₂ h hx he))

def win (x : ℝ) := if hx : 0 < x then Classical.choose (active_exists G hx) else 1
def floorCurve (x : ℝ) := G.B (win G x) x
def Interior := Ioo 0 (mark G 1)

theorem win_spec (hx : 0 < x) : Active G (win G x) x := by
  unfold win
  simp only [hx, ↓reduceDIte]
  exact Classical.choose_spec (active_exists G hx)

theorem win_interior (hx : x ∈ Interior G) :
    win G x ∈ S ∧ mark G (win G x) = x := by
  have h := win_spec G hx.1
  have hn : win G x ≠ 1 := fun e => hx.2.not_ge ((congrArg (mark G) e).symm.le.trans h.2.1)
  exact ⟨⟨h.1.1,lt_of_le_of_ne h.1.2 hn⟩,(h.2.2.resolve_left hn).symm⟩

theorem win_mark (hp : p ∈ P) : win G (mark G p) = p :=
  best_only G (active_wins G (win_spec G (mark_pos G hp)))
    (active_wins G ⟨hp,le_rfl,Or.inr rfl⟩)

theorem mark_interior (hp : p ∈ S) : mark G p ∈ Interior G :=
  ⟨mark_pos G (subP hp),mark_rises G (inP₀ (subP hp)) (inP₀ oneP) hp.2⟩

theorem win_cts : ContinuousOn (win G) (Interior G) := by
  intro x hx
  exact bracket (X := fun _ => mark G) (α := 0) (β := 1) (x := id)
    hx continuousWithinAt_id (fun _ _ => continuousWithinAt_const)
    (fun _ ht => ⟨(win_interior G ht).1,
      (mark_rises G).mono (subP.trans inP₀),(win_interior G ht).2⟩)

theorem win_deriv (hx : x ∈ Interior G) :
    HasDerivAt (win G) (deriv (mark G) (win G x))⁻¹ x := by
  obtain ⟨hw,_⟩ := win_interior G hx
  have h := (mark_deriv G hw).differentiableAt.hasDerivAt
  have n := (show IsOpen (Interior G) from isOpen_Ioo).mem_nhds hx
  apply HasDerivAt.of_local_left_inverse ((win_cts G).continuousAt n) h
    (ne_of_gt ((show (0:ℝ) < 5/2 by norm_num).trans (mark_speed G hw)))
  exact (eventually_mem_set.mpr n).mono fun _ ht => (win_interior G ht).2

theorem center_at_mark (hp : p ∈ P) :
    G.m p (mark G p) = center G p := by
  obtain ⟨ha,hb⟩ := G.solve _ hp _ (mark_pos G hp)
  exact (G.Xord _ hp).injOn ha (center_ok G (inP₀ hp)).1 hb

theorem slope_cts : ContinuousOn (fun v : ℝ × ℝ => G.m v.1 v.2) (P ×ˢ Ioi 0) := by
  intro u hu
  refine bracket (X := fun v : ℝ × ℝ => G.X v.1) (x := Prod.snd) (α := 0) (β := 1)
    hu continuousWithinAt_snd ?_ ?_
  · intro z hz
    exact ((fixed_X G hz).comp continuousOn_fst
      (show MapsTo Prod.fst (P ×ˢ Ioi (0:ℝ)) P₀ from fun _ h => inP₀ h.1)) _ hu
  · exact fun _ h => ⟨(G.solve _ h.1 _ h.2).1,G.Xord _ h.1,(G.solve _ h.1 _ h.2).2⟩

theorem along_price (hp : p ∈ S) : HasDerivAt (fun z => G.B z (mark G z))
    (center G p * deriv (mark G) p) p := by
  have hm := mark_pos G (subP hp)
  have h := price_deriv_p G hp hm
  rw [center_at_mark G (subP hp),(center_ok G (inP₀ (subP hp))).2,neg_zero] at h
  have n := (isOpen_Ioo.prod isOpen_Ioi).mem_nhds
    (show (p,mark G p) ∈ S ×ˢ Ioi 0 from ⟨hp,hm⟩)
  have z : HasDerivAt (fun t => G.B t (mark G t))
      (0+G.m p (mark G p)*deriv (mark G) p) p := by
    refine arc_slope (J := G.m) (mark_deriv G hp).differentiableAt.hasDerivAt h ?_
    refine vertical_tendsto (mark_deriv G hp).continuousAt ?_ ?_
    · exact (slope_cts G).continuousAt (mem_of_superset n (fun _ v => ⟨subP v.1,v.2⟩))
    · exact (eventually_mem_set.mpr n).mono fun _ v => price_deriv_x G (subP v.1) v.2
  rwa [zero_add,center_at_mark G (subP hp)] at z

theorem floor_deriv (hx : x ∈ Interior G) :
    HasDerivAt (floorCurve G) (center G (win G x)) x := by
  have hw := (win_interior G hx).1
  have hs := (along_price G hw).comp x (win_deriv G hx)
  have hn := (show (0:ℝ) < 5/2 by norm_num).trans (mark_speed G hw)
  rw [mul_assoc,mul_inv_cancel₀ hn.ne',mul_one] at hs
  apply hs.congr_of_eventuallyEq
  filter_upwards [Ioo_mem_nhds hx.1 hx.2] with y hy
  simp only [floorCurve,Function.comp_apply,(win_interior G hy).2]

theorem det_pos (hp : p ∈ S) : 0 < determinant G p := by
  have h := inP₀ (subP hp)
  have r := center_mem G h
  exact (mul_pos (by norm_num : (0:ℝ)<5/2) (G.tested _ h _ (inR r))).trans
    (G.hess _ hp _ r (center_ok G h).2)

theorem curvature (hp : p ∈ S) :
    HasDerivAt (deriv (floorCurve G)) (-G.Kp p (center G p)/determinant G p) (mark G p) := by
  have h := (center_deriv G (win_interior G (mark_interior G hp)).1).comp
    (mark G p) (win_deriv G (mark_interior G hp))
  rw [show win G (mark G p) = p from win_mark G (subP hp),
    (mark_deriv G hp).deriv] at h
  have hr := inP₀ (subP hp)
  have h1 := (G.tested _ hr _ (inR (center_mem G hr))).ne'
  have h2 := (det_pos G hp).ne'
  have he : -G.Kp p (center G p)/G.Xp p (center G p) *
      (determinant G p/G.Xp p (center G p))⁻¹ =
      -G.Kp p (center G p)/determinant G p := by field_simp
  rw [he] at h
  apply h.congr_of_eventuallyEq
  have hi := mark_interior G hp
  filter_upwards [Ioo_mem_nhds hi.1 hi.2] with z hz
  exact (floor_deriv G hz).deriv

theorem down_zero {f : ℝ → ℝ} {a : ℝ} (he : f p = 0)
    (hd : HasDerivAt f a p) (ha : a < 0) :
    (∀ᶠ z in 𝓝[<] p, 0 < f z) ∧ (∀ᶠ z in 𝓝[>] p, f z < 0) := by
  have u := hd.tendsto_slope.eventually (gt_mem_nhds ha)
  constructor
  · filter_upwards [u.filter_mono (nhdsLT_le_nhdsNE p),self_mem_nhdsWithin] with z hz hv
    rw [slope_def_field,he,sub_zero,div_neg_iff] at hz
    exact (hz.resolve_right fun h => (sub_neg.mpr (show z < p from hv)).not_gt h.2).1
  · filter_upwards [u.filter_mono (nhdsGT_le_nhdsNE p),self_mem_nhdsWithin] with z hz hv
    rw [slope_def_field,he,sub_zero,div_neg_iff] at hz
    exact (hz.resolve_left fun h => (sub_pos.mpr (show p < z from hv)).not_gt h.2).1

theorem down_between {f : ℝ → ℝ} (cf : ContinuousOn f P₀)
    (hd : ∀ z ∈ S, f z = 0 → ∃ a, HasDerivAt f a z ∧ a < 0)
    (hp : p ∈ S) (hq : q ∈ S) (lt : p < q) (he : f p = 0) (hf : f q = 0) :
    False := by
  obtain ⟨a,ha,hh⟩ := hd p hp he
  have he' := (down_zero he ha hh).2
  have event : ∀ᶠ t in 𝓝[>] p, p < t ∧ t < q ∧ f t < 0 := by
    filter_upwards [he',self_mem_nhdsWithin,(gt_mem_nhds lt).filter_mono nhdsWithin_le_nhds]
      with t l r s
    exact ⟨r,s,l⟩
  obtain ⟨r,hr,hq',hv⟩ := event.exists
  have w := cf.mono (Icc_subset_Icc (hp.1.trans hr).le hq.2.le)
  have k := isCompact_Icc.of_isClosed_subset
    (w.preimage_isClosed_of_isClosed isClosed_Icc (isClosed_singleton (x := (0:ℝ))))
    inter_subset_left
  obtain ⟨z,hz,hm⟩ := k.exists_isMinOn ⟨q,⟨hq'.le,le_rfl⟩,hf⟩ continuousOn_id
  have ez : f z = 0 := hz.2
  have l := lt_of_le_of_ne hz.1.1 (fun e => hv.ne ((congrArg f e).trans ez))
  have hzs : z ∈ S := ⟨(hp.1.trans hr).trans l,hz.1.2.trans_lt hq.2⟩
  obtain ⟨b,hb,hbb⟩ := hd z hzs ez
  have smaller : ∀ᶠ t in 𝓝[<] z, r < t ∧ t < z ∧ 0 < f t := by
    filter_upwards [(down_zero ez hb hbb).1,self_mem_nhdsWithin,
      (lt_mem_nhds l).filter_mono nhdsWithin_le_nhds] with t ht ht' r'
    exact ⟨r',ht',ht⟩
  obtain ⟨t,ht,ht',ht''⟩ := smaller.exists
  obtain ⟨v,hvv,eq⟩ := intermediate_value_Icc ht.le
    (w.mono (Icc_subset_Icc le_rfl (ht'.le.trans hz.1.2)))
    (show (0:ℝ) ∈ Icc _ _ from ⟨hv.le,ht''.le⟩)
  have le : z ≤ v := hm (a := v) ⟨⟨hvv.1,(hvv.2.trans ht'.le).trans hz.1.2⟩,eq⟩
  exact (hvv.2.trans_lt ht').not_ge le

theorem down_crossing {f : ℝ → ℝ} (cf : ContinuousOn f P₀)
    (hl : 0 < f 0) (hr : f 1 < 0)
    (hd : ∀ z ∈ S, f z = 0 → ∃ a, HasDerivAt f a z ∧ a < 0) :
    ∃! p, p ∈ S ∧ f p = 0 := by
  obtain ⟨v,hv,eq⟩ := intermediate_value_Icc' zero_le_one cf
    (show (0:ℝ) ∈ Icc _ _ from ⟨hr.le,hl.le⟩)
  have h : v ∈ S :=
    ⟨lt_of_le_of_ne hv.1 (fun e => hl.ne' ((congrArg f e).trans eq)),
      lt_of_le_of_ne hv.2 (fun e => hr.ne ((congrArg f e.symm).trans eq))⟩
  refine ⟨v,⟨h,eq⟩,?_⟩
  rintro u ⟨hu,eu⟩
  rcases lt_trichotomy u v with k|k|k
  · exact False.elim (down_between cf hd hu h k eu eq)
  · exact k
  · exact False.elim (down_between cf hd h hu k eq eu)

def bend (p : ℝ) := G.Kp p (center G p)

theorem bend_neg_derivative (hp : p ∈ S) (he : bend G p = 0)
    {D V : ℝ} (hd : HasDerivAt (fun z => G.Kp z (center G p)) D p)
    (hv : Tendsto (fun z => vertical G.Kp (fun _ _ => V) (center G p) z (center G z))
      (𝓝 p) (𝓝 V)) :
    HasDerivAt (bend G) D p := by
  have h := center_deriv G hp
  unfold bend at he
  rw [he,neg_zero,zero_div] at h
  have h' := arc_slope (J := fun _ _ => V) h hd hv
  rw [mul_zero,add_zero] at h'
  exact h'

theorem exactly_one_bend (cf : ContinuousOn (bend G) P₀)
    (hl : 0 < bend G 0) (hr : bend G 1 < 0)
    (hd : ∀ z ∈ S, bend G z = 0 → ∃ a, HasDerivAt (bend G) a z ∧ a < 0) :
    ∃! x, x ∈ Interior G ∧ deriv (deriv (floorCurve G)) x = 0 := by
  obtain ⟨v,⟨hv,he⟩,hw⟩ := down_crossing cf hl hr hd
  refine ⟨mark G v,⟨mark_interior G hv,?_⟩,?_⟩
  · unfold bend at he
    rw [(curvature G hv).deriv,he,neg_zero,zero_div]
  · rintro y ⟨hy,ey⟩
    obtain ⟨hu,hz⟩ := win_interior G hy
    have h := (curvature G hu).deriv
    rw [hz,ey] at h
    have ze : bend G (win G y) = 0 :=
      neg_eq_zero.mp ((div_eq_zero_iff.mp h.symm).resolve_right (det_pos G hu).ne')
    exact hz.symm.trans (congrArg (mark G) (hw _ ⟨hu,ze⟩))

theorem jump_curvature {a b c : ℝ} (hb : 0 < b) (ha : 0 < a)
    (hh : 0 < a^2-b*c) : -c/(a^2-b*c) < 1/b := by
  rw [div_lt_div_iff₀ hh hb]
  nlinarith [sq_pos_of_pos ha]

section Bounds

theorem tail_test {v m a E e K : ℝ}
    (hv : 0 ≤ v) (hu : v ≤ 1/5) (hm : m = v^2)
    (ha : 0 ≤ a) (hb : a ≤ 1/(1-v)^2)
    (hE : E ≤ 2*m/(1-v)^3)
    (he : e ≤ (4*v*a+2*m*a^2)/(8*(1-v)^3) + (24*m)/(8*(1-v)^5))
    (hK : K = E-1-m+e) : K < -12/100 := by
  have h₁ : (4:ℝ)/5 ≤ 1-v := by linarith
  have h₂ : a ≤ (25:ℝ)/16 := by
    refine hb.trans ?_
    convert one_div_le_one_div_of_le (show 0 < ((4:ℝ)/5)^2 by norm_num)
      (pow_le_pow_left₀ (by norm_num) h₁ 2) using 1
    norm_num
  have hm₀ : 0 ≤ m := hm.symm ▸ sq_nonneg _
  have hm₁ : m ≤ ((1:ℝ)/5)^2 := hm ▸ pow_le_pow_left₀ hv hu 2
  have hv1 : 0 < 1-v := by linarith
  have q₁ : E ≤ (2*((1:ℝ)/5)^2)/((4:ℝ)/5)^3 := by
    refine hE.trans ?_
    gcongr
  have q₂ : e ≤ (4*(1/5)*(25/16)+2*(1/5)^2*(25/16)^2)/(8*(4/5)^3) +
      (24*(1/5)^2)/(8*(4/5)^5) := by
    refine he.trans ?_
    gcongr
  linarith

theorem high_test {m E e K : ℝ} (hm : 5/8 ≤ m) (hu : m < 1)
    (hE : m/(1-m) ≤ E) (he : 0 ≤ e)
    (hK : K = E-1-m+e) : 0 < K := by
  have t : 1+m < m/(1-m) := by
    rw [lt_div_iff₀ (by linarith : 0 < 1-m)]
    nlinarith [sq_nonneg (m-5/8)]
  linarith

theorem cost_rectangle {x X m n c L B : ℝ} (hc : 0 < c)
    (hl : m*x+L ≤ B) (hu : B ≤ m*x+L+(n-m)*(x-X))
    (hd : c*|n-m| ≤ |x-X|) :
    |B-(m*x+L)| ≤ |x-X|^2/c := by
  rw [abs_of_nonneg (sub_nonneg.mpr hl),le_div_iff₀ hc]
  have hle := mul_le_mul_of_nonneg_right
    ((show B-(m*x+L) ≤ (n-m)*(x-X) by linarith).trans
      (le_abs_self _)) hc.le
  rw [abs_mul] at hle
  rw [sq]
  exact hle.trans (by rw [mul_right_comm,mul_comm _ c]
                      exact mul_le_mul_of_nonneg_right hd (abs_nonneg _))

theorem multiplier_box {x X m n c : ℝ}
    (hp : n ≤ m → c*(m-n) ≤ X-x) (hq : m ≤ n → c*(n-m) ≤ x-X) :
    c*|n-m| ≤ |x-X| := by
  rcases le_total m n with h|h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    exact (hq h).trans (le_abs_self _)
  · rw [abs_sub_comm,abs_of_nonneg (sub_nonneg.mpr h),abs_sub_comm x X]
    exact (hp h).trans (le_abs_self _)

theorem round_factor {r : ℝ} (hr : r^2=5) (hp : 0 < r) :
    0 < (47*r-105)/40 ∧ 0 < (25-9*r)/160 ∧
    -(237/40-53*r/20)/(8*((47*r-105)/40)) = (25-9*r)/160 := by
  have a : 0 < (47*r-105)/40 := by
    by_contra! h
    nlinarith [mul_nonneg (show 0 ≤ 105-47*r by linarith)
      (show 0 ≤ 105+47*r by linarith)]
  have b : 0 < (25-9*r)/160 := by
    by_contra! h
    nlinarith [mul_nonneg (show 0 ≤ 9*r-25 by linarith)
      (show 0 ≤ 9*r+25 by linarith)]
  refine ⟨a,b,?_⟩
  apply (div_eq_iff (mul_pos (by norm_num) a).ne').mpr
  nlinarith

theorem switch_gap (s x k r : ℝ) :
    (k*(-1/2-s)^2 + r*x*(-1/2-s)^3) - (k*(1/2-s)^2 + r*x*(1/2-s)^3) =
      2*k*s-r*x*(1/4+3*s^2) := by ring

theorem differential_intercept {p m E D : ℝ} {ell : ℝ → ℝ}
    (he : ell p = E) (hd : HasDerivAt ell D p) :
    HasDerivAt (fun z => z*(1+m-ell z)) (-(E-1-m+p*D)) p := by
  have h := (hasDerivAt_id' p).mul ((hasDerivAt_const p (1+m)).sub hd)
  simp only [Pi.sub_apply,he] at h
  convert h using 1
  ring

end Bounds

#print axioms subP
#print axioms subR
#print axioms bracket
#print axioms div_sandwich
#print axioms local_chord
#print axioms envelope
#print axioms vertical_mul
#print axioms vertical_tendsto
#print axioms implicit_slope
#print axioms arc_slope
#print axioms inP₀
#print axioms inR
#print axioms oneP
#print axioms fixed_X
#print axioms fixed_K
#print axioms K_cont
#print axioms K_rises
#print axioms X_rises
#print axioms K_root
#print axioms center_ok
#print axioms center_mem
#print axioms center_cts
#print axioms mark_cts
#print axioms open_rect
#print axioms S_near
#print axioms center_deriv
#print axioms mark_deriv
#print axioms mark_speed
#print axioms mark_rises
#print axioms mark_zero
#print axioms mark_pos
#print axioms slope_cont_p
#print axioms slope_cont_x
#print axioms price_cts
#print axioms price_deriv_p
#print axioms price_deriv_x
#print axioms order_slope
#print axioms left_K
#print axioms right_K
#print axioms price_falls
#print axioms price_rises
#print axioms slope_order
#print axioms diff_slope
#print axioms diff_cts
#print axioms transverse
#print axioms at_tie
#print axioms crossing
#print axioms crossing_order
#print axioms two_readings
#print axioms active_exists
#print axioms active_wins
#print axioms best_only
#print axioms real_dimension
#print axioms best_iff_active
#print axioms invN_mem
#print axioms invN_anti
#print axioms dim_pos
#print axioms floor_ok
#print axioms ceil_ok
#print axioms below_floor
#print axioms above_ceil
#print axioms two_integers
#print axioms integer_min
#print axioms integer_winner
#print axioms consecutive
#print axioms unique_at_mark
#print axioms neighbor_pair
#print axioms tie_wins
#print axioms integer_switch
#print axioms slope_drop
#print axioms win_spec
#print axioms win_interior
#print axioms win_mark
#print axioms mark_interior
#print axioms win_cts
#print axioms win_deriv
#print axioms center_at_mark
#print axioms slope_cts
#print axioms along_price
#print axioms floor_deriv
#print axioms det_pos
#print axioms curvature
#print axioms down_zero
#print axioms down_between
#print axioms down_crossing
#print axioms bend_neg_derivative
#print axioms exactly_one_bend
#print axioms jump_curvature
#print axioms tail_test
#print axioms high_test
#print axioms cost_rectangle
#print axioms multiplier_box
#print axioms round_factor
#print axioms switch_gap
#print axioms differential_intercept

end CriticalGraph
end
