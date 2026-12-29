import Mathlib

/-!
# Lives as sums of exponentials

The package works out a group of units whose lives are of any kind (spares on standby, a shared
load) from lives that are sums of a few exponentials `share * exp (-rate * x)`, each following a
unit's own. This is what that rests on, whatever the group does as its units fail:

* `superposition`: for lives that are such sums, the group's answer is the sum of its answers for
  units of one exponential each, which is a Markov chain's. So nothing is lost there.
* `near_as_the_lives`: the answer is as near the true one as the lives are to the units' own.
* `share_of_itself`: where each life is followed to within a share of itself, so is the answer,
  however small it is.
* `converges`: any lives at all can be followed as closely as is wanted, so that the answers come
  to the true ones, at every time and for every rule alike.
-/

namespace Repyability.Formula

open MeasureTheory Set Finset Polynomial
open scoped ENNReal

variable {ι : Type*} [Fintype ι] {X : ι → Type*} [∀ i, MeasurableSpace (X i)]

/-- What a group comes to on average: what it `does` with its units' lives, by how likely each is.
(A unit's `life` is its density: of when it fails, and of whatever else is left to chance for it,
such as whether its switch works.) What it does may be anything, such as 1 if the group has failed
by some time and 0 if not. -/
noncomputable def answer (ρ : ∀ i, Measure (X i)) (does : (∀ i, X i) → ℝ) (life : ∀ i, X i → ℝ) :
    ℝ :=
  ∫ x, does x * ∏ i, life i (x i) ∂Measure.pi ρ

variable (ρ : ∀ i, Measure (X i)) [∀ i, SigmaFinite (ρ i)]

/-! ### Numbers -/

omit [Fintype ι] in
theorem prod_near (s : Finset ι) (a b : ι → ℝ) :
    |∏ i ∈ s, b i - ∏ i ∈ s, a i| ≤ ∏ i ∈ s, (|a i| + |b i - a i|) - ∏ i ∈ s, |a i| := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    rw [prod_insert hi, prod_insert hi, prod_insert hi, prod_insert hi]
    have h1 : |∏ j ∈ s, b j| ≤ ∏ j ∈ s, (|a j| + |b j - a j|) := by
      rw [abs_prod]
      refine prod_le_prod₀ (fun _ _ => abs_nonneg _) fun j _ => ?_
      have := abs_add_le (a j) (b j - a j)
      simpa using this
    have h2 : b i * ∏ j ∈ s, b j - a i * ∏ j ∈ s, a j
        = (b i - a i) * ∏ j ∈ s, b j + a i * (∏ j ∈ s, b j - ∏ j ∈ s, a j) := by ring
    rw [h2]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have h3 := mul_le_mul_of_nonneg_left h1 (abs_nonneg (b i - a i))
    have h4 := mul_le_mul_of_nonneg_left ih (abs_nonneg (a i))
    nlinarith

omit [Fintype ι] in
theorem prod_share (s : Finset ι) (a b : ι → ℝ) {ε : ℝ} (ha : ∀ i, 0 ≤ a i)
    (h : ∀ i, |b i - a i| ≤ ε * a i) :
    |∏ i ∈ s, b i - ∏ i ∈ s, a i| ≤ ((1 + ε) ^ s.card - 1) * ∏ i ∈ s, a i := by
  refine (prod_near s a b).trans ?_
  have h1 : ∏ i ∈ s, (|a i| + |b i - a i|) ≤ ∏ i ∈ s, ((1 + ε) * a i) := by
    refine prod_le_prod₀ (fun i _ => by positivity) fun i _ => ?_
    rw [abs_of_nonneg (ha i)]
    linarith [h i]
  have h2 : ∏ i ∈ s, |a i| = ∏ i ∈ s, a i := prod_congr rfl fun i _ => abs_of_nonneg (ha i)
  rw [prod_mul_distrib, prod_const] at h1
  rw [h2]
  linarith

/-! ### The group's answer -/

theorem integrable_all {life : ∀ i, X i → ℝ} (h : ∀ i, Integrable (life i) (ρ i)) :
    Integrable (fun x : ∀ i, X i => ∏ i, life i (x i)) (Measure.pi ρ) :=
  Integrable.fintype_prod_dep h

theorem integrable_answer {does : (∀ i, X i) → ℝ} (hd : Measurable does) (h1 : ∀ x, |does x| ≤ 1)
    {life : ∀ i, X i → ℝ} (h : ∀ i, Integrable (life i) (ρ i)) :
    Integrable (fun x => does x * ∏ i, life i (x i)) (Measure.pi ρ) :=
  (integrable_all ρ h).bdd_mul hd.aestronglyMeasurable (Filter.Eventually.of_forall h1)

/-- **Lives that are sums.** If each unit's life is a sum of `terms`, each with its `share`, the
group's answer is the sum of its answers with one term for each unit, over all the ways to choose
them, each with the product of its shares. (With the terms exponentials these are answers of groups
of exponential units.) -/
theorem superposition [DecidableEq ι] {κ : Type*} [Fintype κ] {does : (∀ i, X i) → ℝ}
    (hd : Measurable does) (h1 : ∀ x, |does x| ≤ 1) (share : ι → κ → ℝ) (term : ∀ i, κ → X i → ℝ)
    (h : ∀ i j, Integrable (term i j) (ρ i)) :
    answer ρ does (fun i x => ∑ j, share i j * term i j x)
      = ∑ chosen : ι → κ, (∏ i, share i (chosen i)) * answer ρ does fun i => term i (chosen i) := by
  unfold answer
  have h2 : ∀ x : ∀ i, X i, does x * ∏ i, ∑ j, share i j * term i j (x i)
      = ∑ chosen : ι → κ, (∏ i, share i (chosen i)) * (does x * ∏ i, term i (chosen i) (x i)) := by
    intro x
    rw [Finset.prod_univ_sum, mul_sum, Fintype.piFinset_univ]
    refine sum_congr rfl fun chosen _ => ?_
    rw [prod_mul_distrib]
    ring
  simp_rw [h2]
  rw [integral_finsetSum _ fun chosen _ =>
    (integrable_answer ρ hd h1 fun i => h i (chosen i)).const_mul _]
  exact sum_congr rfl fun chosen _ => integral_const_mul _ _

/-- **As near as the lives.** Whatever the group does, its answer moves by no more than the lives
do: `∏ (size + off) - ∏ size`, each `off` the distance between the two lives of a unit. -/
theorem near_as_the_lives {does : (∀ i, X i) → ℝ} (hd : Measurable does) (h1 : ∀ x, |does x| ≤ 1)
    {life near : ∀ i, X i → ℝ} (h : ∀ i, Integrable (life i) (ρ i))
    (h' : ∀ i, Integrable (near i) (ρ i)) :
    |answer ρ does near - answer ρ does life|
      ≤ ∏ i, (∫ x, |life i x| ∂ρ i + ∫ x, |near i x - life i x| ∂ρ i)
        - ∏ i, ∫ x, |life i x| ∂ρ i := by
  have hoff : ∀ i, Integrable (fun x => |life i x| + |near i x - life i x|) (ρ i) := fun i =>
    (h i).abs.add ((h' i).sub (h i)).abs
  have e1 : ∏ i, (∫ x, |life i x| ∂ρ i + ∫ x, |near i x - life i x| ∂ρ i)
      = ∫ x : ∀ i, X i, ∏ i, (|life i (x i)| + |near i (x i) - life i (x i)|) ∂Measure.pi ρ := by
    rw [integral_fintype_prod_eq_prod (𝕜 := ℝ) fun i x => |life i x| + |near i x - life i x|]
    exact prod_congr rfl fun i _ => (integral_add (h i).abs ((h' i).sub (h i)).abs).symm
  have e2 : ∏ i, ∫ x, |life i x| ∂ρ i
      = ∫ x : ∀ i, X i, ∏ i, |life i (x i)| ∂Measure.pi ρ :=
    (integral_fintype_prod_eq_prod (𝕜 := ℝ) fun i x => |life i x|).symm
  have j1 := integrable_all ρ hoff
  have j2 := integrable_all ρ fun i => (h i).abs
  have j3 := integrable_answer ρ hd h1 h'
  have j4 := integrable_answer ρ hd h1 h
  have pointwise : ∀ x : ∀ i, X i,
      |does x * ∏ i, near i (x i) - does x * ∏ i, life i (x i)|
        ≤ ∏ i, (|life i (x i)| + |near i (x i) - life i (x i)|) - ∏ i, |life i (x i)| := by
    intro x
    rw [← mul_sub, abs_mul]
    calc |does x| * |∏ i, near i (x i) - ∏ i, life i (x i)|
        ≤ 1 * |∏ i, near i (x i) - ∏ i, life i (x i)| :=
          mul_le_mul_of_nonneg_right (h1 x) (abs_nonneg _)
      _ ≤ _ := by
          rw [one_mul]
          exact prod_near univ (fun i => life i (x i)) fun i => near i (x i)
  rw [e1, e2, ← integral_sub j1 j2]
  unfold answer
  rw [← integral_sub j3 j4]
  exact abs_integral_le_integral_abs.trans (integral_mono (j3.sub j4).abs (j1.sub j2) pointwise)

/-- **As a share of itself.** If each life is followed to within a share `ε` of itself wherever
what the group `does` asks for it, its answer is right to within `(1 + ε) ^ n - 1` of itself for its
`n` units: however small it is. -/
theorem share_of_itself {does : (∀ i, X i) → ℝ} (hd : Measurable does) (h0 : ∀ x, 0 ≤ does x)
    (h1 : ∀ x, does x ≤ 1) {life near : ∀ i, X i → ℝ} (h : ∀ i, Integrable (life i) (ρ i))
    (h' : ∀ i, Integrable (near i) (ρ i)) (hl : ∀ i x, 0 ≤ life i x) {ε : ℝ}
    (near_life : ∀ i x, |near i x - life i x| ≤ ε * life i x) :
    |answer ρ does near - answer ρ does life|
      ≤ ((1 + ε) ^ Fintype.card ι - 1) * answer ρ does life := by
  have h2 : ∀ x, |does x| ≤ 1 := fun x => by rw [abs_of_nonneg (h0 x)]; exact h1 x
  unfold answer
  rw [← integral_sub (integrable_answer ρ hd h2 h') (integrable_answer ρ hd h2 h),
    ← integral_const_mul]
  refine (abs_integral_le_integral_abs).trans (integral_mono
    ((integrable_answer ρ hd h2 h').sub (integrable_answer ρ hd h2 h)).abs
    ((integrable_answer ρ hd h2 h).const_mul _) fun x => ?_)
  have h3 := prod_share univ (fun i => life i (x i)) (fun i => near i (x i))
    (fun i => hl i _) fun i => near_life i _
  simp only
  rw [← mul_sub, abs_mul, abs_of_nonneg (h0 x)]
  calc does x * |∏ i, near i (x i) - ∏ i, life i (x i)|
      ≤ does x * (((1 + ε) ^ (univ : Finset ι).card - 1) * ∏ i, life i (x i)) :=
        mul_le_mul_of_nonneg_left h3 (h0 x)
    _ = _ := by rw [card_univ]; ring

/-! ### Any life is followed -/

/-- A sum of exponentials, of the rates 1, 2, 3 and so on: its shares are the coefficients of `p`. -/
noncomputable def exponentials (p : ℝ[X]) (x : ℝ) : ℝ :=
  ∑ m ∈ range (p.natDegree + 1), p.coeff m * Real.exp (-((m : ℝ) + 1) * x)

theorem exponentials_eq (p : ℝ[X]) (x : ℝ) :
    exponentials p x = Real.exp (-x) * p.eval (Real.exp (-x)) := by
  unfold exponentials
  rw [eval_eq_sum_range, mul_sum]
  refine sum_congr rfl fun m _ => ?_
  rw [← Real.exp_natCast_mul, mul_left_comm, ← Real.exp_add]
  congr 2
  ring

theorem integrable_exp : IntegrableOn (fun x : ℝ => Real.exp (-x)) (Ioi 0) := by
  simpa using exp_neg_integrableOn_Ioi 0 one_pos

theorem integrable_exponentials (p : ℝ[X]) : IntegrableOn (exponentials p) (Ioi 0) := by
  unfold exponentials
  refine integrable_finsetSum _ fun m _ => Integrable.const_mul ?_ _
  have h : (0 : ℝ) < (m : ℝ) + 1 := by positivity
  exact exp_neg_integrableOn_Ioi 0 h

/-- **Any life is followed.** Whatever its density `f` is, there are sums of exponentials as near to
it as is wanted. -/
theorem followed {f : ℝ → ℝ} (hf : IntegrableOn f (Ioi 0)) {ε : ℝ} (hε : 0 < ε) :
    ∃ p : ℝ[X], ∫ x in Ioi 0, |exponentials p x - f x| ≤ ε := by
  -- A continuous function near it, of a bounded support.
  have hF : Integrable ((Ioi (0 : ℝ)).indicator f) := hf.integrable_indicator measurableSet_Ioi
  obtain ⟨g, hgs, hgn, hgc, hgi⟩ := hF.exists_hasCompactSupport_integral_sub_le (half_pos hε)
  obtain ⟨R, hR⟩ := hgs.isBounded.subset_closedBall 0
  have hzero : ∀ x, R < x → g x = 0 := by
    intro x hx
    by_contra hne
    have := hR (subset_tsupport g hne)
    rw [Metric.mem_closedBall, dist_zero_right, Real.norm_eq_abs] at this
    exact absurd ((le_abs_self x).trans this) (not_le.mpr hx)
  -- As a function of `exp (-x)`, over that: a polynomial is near it.
  let q : ℝ → ℝ := fun y => g (-Real.log y) / y
  have hq : ContinuousOn q (Set.Icc 0 1) := by
    intro y hy
    rcases hy.1.eq_or_lt with h0 | h0
    · subst h0
      have hev : q =ᶠ[nhds 0] fun _ => 0 := by
        have hlt : ∀ᶠ y : ℝ in nhds 0, y < Real.exp (-R) := Iio_mem_nhds (Real.exp_pos _)
        have hgt : ∀ᶠ y : ℝ in nhds 0, -Real.exp (-R) < y :=
          Ioi_mem_nhds (neg_lt_zero.mpr (Real.exp_pos _))
        filter_upwards [hlt, hgt] with y hy hy'
        by_cases hz : y = 0
        · simp [q, hz]
        · have hlog : Real.log y < -R := by
            rw [← Real.log_abs, Real.log_lt_iff_lt_exp (abs_pos.mpr hz)]
            exact abs_lt.mpr ⟨hy', hy⟩
          simp [q, hzero (-Real.log y) (by linarith)]
      exact (continuousAt_const.congr hev.symm).continuousWithinAt
    · exact ((hgc.continuousAt.comp (Real.continuousAt_log h0.ne').neg).div continuousAt_id
        h0.ne').continuousWithinAt
  obtain ⟨p, hp⟩ := exists_polynomial_near_of_continuousOn 0 1 q hq (ε / 2) (half_pos hε)
  refine ⟨p, ?_⟩
  have hgp : ∀ x ∈ Ioi (0 : ℝ), |exponentials p x - g x| ≤ ε / 2 * Real.exp (-x) := by
    intro x hx
    have hx0 : (0 : ℝ) < x := hx
    have hy : Real.exp (-x) ∈ Set.Icc (0 : ℝ) 1 :=
      ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.mpr (by linarith)⟩
    have h := hp _ hy
    have hgx : g x = Real.exp (-x) * q (Real.exp (-x)) := by
      simp only [q, Real.log_exp, neg_neg]
      field_simp
    rw [exponentials_eq, hgx, ← mul_sub, abs_mul, abs_of_pos (Real.exp_pos _), mul_comm]
    exact mul_le_mul_of_nonneg_right h.le (Real.exp_pos _).le
  have i1 := integrable_exponentials p
  have i2 : IntegrableOn g (Ioi 0) := hgi.integrableOn
  calc ∫ x in Ioi 0, |exponentials p x - f x|
      ≤ ∫ x in Ioi 0, (ε / 2 * Real.exp (-x) + |f x - g x|) := by
        refine setIntegral_mono_on (i1.sub hf).abs
          ((integrable_exp.const_mul _).add (hf.sub i2).abs) measurableSet_Ioi fun x hx => ?_
        have := abs_sub_le (exponentials p x) (g x) (f x)
        rw [abs_sub_comm (g x) (f x)] at this
        linarith [hgp x hx]
    _ = ε / 2 + ∫ x in Ioi 0, |f x - g x| := by
        have i3 : IntegrableOn (fun x => |f x - g x|) (Ioi 0) := (hf.sub i2).abs
        have i4 : IntegrableOn (fun x : ℝ => ε / 2 * Real.exp (-x)) (Ioi 0) :=
          integrable_exp.const_mul _
        rw [integral_add i4 i3, integral_const_mul, integral_exp_neg_Ioi_zero, mul_one]
    _ ≤ ε / 2 + ε / 2 := by
        gcongr
        refine le_trans ?_ hgn
        rw [← integral_indicator measurableSet_Ioi]
        refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => ?_)
          (hF.sub hgi).norm (Filter.Eventually.of_forall fun x => ?_)
        · exact indicator_nonneg (fun _ _ => abs_nonneg _) _
        · by_cases hx : x ∈ Ioi (0 : ℝ)
          · simp [indicator_of_mem hx]
          · simp [indicator_of_notMem hx]
    _ = ε := by ring

omit [Fintype ι] in
theorem prod_off (s : Finset ι) (a b : ι → ℝ) {η : ℝ} (h0 : ∀ i, 0 ≤ a i) (h1 : ∀ i, a i ≤ 1)
    (hb : ∀ i, 0 ≤ b i) (hη : ∀ i, b i ≤ η) :
    ∏ i ∈ s, (a i + b i) - ∏ i ∈ s, a i ≤ (1 + η) ^ s.card - 1 := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    rw [prod_insert hi, prod_insert hi, card_insert_of_notMem hi, pow_succ]
    have h2 : ∏ j ∈ s, (a j + b j) ≤ (1 + η) ^ s.card := by
      rw [← prod_const]
      exact prod_le_prod₀ (fun j _ => add_nonneg (h0 j) (hb j)) fun j _ => add_le_add (h1 j) (hη j)
    have h3 : ∏ j ∈ s, a j ≤ ∏ j ∈ s, (a j + b j) :=
      prod_le_prod₀ (fun j _ => h0 j) fun j _ => by linarith [hb j]
    have h4 : 0 ≤ ∏ j ∈ s, (a j + b j) := prod_nonneg fun j _ => add_nonneg (h0 j) (hb j)
    have h5 : b i * ∏ j ∈ s, (a j + b j) ≤ η * (1 + η) ^ s.card :=
      mul_le_mul (hη i) h2 h4 ((hb i).trans (hη i))
    have h6 : a i * (∏ j ∈ s, (a j + b j) - ∏ j ∈ s, a j)
        ≤ ∏ j ∈ s, (a j + b j) - ∏ j ∈ s, a j :=
      mul_le_of_le_one_left (sub_nonneg.mpr h3) (h1 i)
    nlinarith

/-- **It converges.** For units of any lives (their densities `f`) and any chances of whatever else
is left to them (`other`: of a switch, of a start), there are sums of exponentials for which every
answer is right to within `δ`: whatever the rule by which the group goes on, and at every time. -/
theorem converges {C : Type*} [MeasurableSpace C] (other : ι → Measure C)
    [∀ i, IsProbabilityMeasure (other i)] {f : ι → ℝ → ℝ} (hf : ∀ i, IntegrableOn (f i) (Ioi 0))
    (whole : ∀ i, ∫ x in Ioi 0, |f i x| ≤ 1) {δ : ℝ} (hδ : 0 < δ) :
    ∃ p : ι → ℝ[X], ∀ does : (ι → ℝ × C) → ℝ, Measurable does → (∀ x, |does x| ≤ 1) →
      |answer (fun i => (volume.restrict (Ioi 0)).prod (other i)) does
            (fun i x => exponentials (p i) x.1)
          - answer (fun i => (volume.restrict (Ioi 0)).prod (other i)) does fun i x => f i x.1|
        ≤ δ := by
  obtain ⟨η, hη, hle⟩ : ∃ η : ℝ, 0 < η ∧ (1 + η) ^ Fintype.card ι - 1 ≤ δ := by
    have hc : Continuous fun η : ℝ => (1 + η) ^ Fintype.card ι - 1 := by fun_prop
    have h0 : (fun η : ℝ => (1 + η) ^ Fintype.card ι - 1) 0 < δ := by simpa using hδ
    obtain ⟨r, hr, hb⟩ := Metric.eventually_nhds_iff.mp
      (hc.continuousAt.eventually_lt continuousAt_const h0)
    refine ⟨r / 2, half_pos hr, (hb ?_).le⟩
    rw [dist_zero_right, Real.norm_eq_abs, abs_of_pos (half_pos hr)]
    linarith
  choose p hp using fun i => followed (hf i) hη
  refine ⟨p, fun does hd h1 => ?_⟩
  have key : ∀ i (h : ℝ → ℝ), ∫ x : ℝ × C, h x.1 ∂(volume.restrict (Ioi 0)).prod (other i)
      = ∫ x in Ioi 0, h x := by
    intro i h
    rw [integral_fun_fst]
    simp
  refine (near_as_the_lives _ hd h1 (fun i => (hf i).comp_fst (other i))
    fun i => (integrable_exponentials (p i)).comp_fst (other i)).trans (le_trans ?_ hle)
  rw [← card_univ]
  refine prod_off univ _ _ (fun i => integral_nonneg fun _ => abs_nonneg _) (fun i => ?_)
    (fun i => integral_nonneg fun _ => abs_nonneg _) fun i => ?_
  · rw [key i fun x => |f i x|]
    exact whole i
  · rw [key i fun x => |exponentials (p i) x - f i x|]
    exact hp i

end Repyability.Formula
