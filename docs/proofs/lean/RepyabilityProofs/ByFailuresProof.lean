import RepyabilityProofs.ByFailures

/-!
# The density by when each unit has failed is the right one

Two theorems at the end say it. `shared_load` is about units that share a load: what the group comes
to on average, as it is drawn, is the integral over the times of the failures of a sum taken a unit
at a time. `standby` says the same of units with spares, whatever they are.

On the way there the units are first averaged over with the group as it goes, failure by failure
(`mean_drawn`): those that run are known to have lasted so far, and the one that fails next is as
    old
as its life is long. The integrals are then taken out in front (`mean_times`). What is left at given
times is a sum over every order in which the units may fail, which is the sum over which failures
    are
whose (`dense_load`, `dense_standby`).
-/

namespace Repyability.ByFailures

open MeasureTheory Set Finset Function
open scoped ENNReal

variable {ι : Type*} [DecidableEq ι] (g : Group ι)

/-! ### What the group comes to, failure by failure -/

/-- What a call at `u` comes to on average over the spares. (`ended` counts the units that still
run.) -/
noncomputable def Group.called (goesOn : State ι → ℝ≥0∞) (ended : ℝ≥0∞) (u : ℝ)
    (running : Finset ι) (age : ι → ℝ) : List ι → ℝ≥0∞
  | [] => if g.needs ≤ running.card then goesOn ⟨u, running, age, []⟩ else ended
  | s :: spares =>
    ((g.units s).life (Iic (g.waits * u)) + (g.units s).life (Ioi (g.waits * u)) *
        ((g.units s).works * (1 - (g.units s).starts))) * Group.called goesOn ended u running age
            spares
      + (g.units s).life (Ioi (g.waits * u)) * (1 - (g.units s).works) * ended
      + (g.units s).works * (g.units s).starts *
        goesOn ⟨u, insert s running, update age s (g.waits * u), spares⟩

/-- The chance that some units last longer than they have. -/
noncomputable def Group.lasting (running : Finset ι) (age : ι → ℝ) : ℝ≥0∞ :=
  ∏ i ∈ running, (g.units i).life (Ioi (age i))

/-- What the group comes to on average, over the units that have lasted so far. -/
noncomputable def Group.mean (φ : ℝ → ℝ≥0∞) : ℕ → State ι → ℝ≥0∞
  | 0, _ => 0
  | n + 1, st => ∫⁻ u in Ioi st.now, ∑ i ∈ st.running,
      (g.units i).density (g.ages st u i) * ENNReal.ofReal (g.pace i st.running) *
        g.called (Group.mean φ n)
          (if n = 0 then φ u * g.lasting (st.running.erase i) (g.ages st u) else 0) u
          (st.running.erase i) (g.ages st u) st.spares

/-! ### Everything can be integrated -/

theorem measurable_put {Ω : Type*} [MeasurableSpace Ω] {a : Ω → ι → ℝ} (ha : Measurable a)
    {b : Ω → ℝ} (hb : Measurable b) (s : ι) : Measurable fun ω => update (a ω) s (b ω) := by
  refine measurable_pi_iff.2 fun j => ?_
  by_cases h : j = s
  · subst h; simpa only [update_self] using hb
  · simpa only [update_of_ne h] using measurable_pi_iff.1 ha j

theorem measurable_call {Ω : Type*} [MeasurableSpace Ω] {X : Ω → ι → Draw} (hX : Measurable X)
    {go : Ω → State ι → ℝ≥0∞} (hgo : ∀ (c : Ω → ℝ) (a : Ω → ι → ℝ) R q, Measurable c → Measurable a
        →
      Measurable fun ω => go ω ⟨c ω, R, a ω, q⟩)
    {ended : Ω → ℝ≥0∞} (hended : Measurable ended) {u : Ω → ℝ} (hu : Measurable u) (R : Finset ι)
    {a : Ω → ι → ℝ} (ha : Measurable a) (q : List ι) :
    Measurable fun ω => g.call (X ω) (go ω) (ended ω) (u ω) R (a ω) q := by
  classical
  induction q with
  | nil =>
    simp only [Group.call]
    split_ifs
    · exact hgo _ _ _ _ hu ha
    · exact hended
  | cons s q ih =>
    simp only [Group.call]
    have h1 : Measurable fun ω => (X ω s).1 := ((measurable_pi_apply s).comp hX).fst
    have h2 : Measurable fun ω => (X ω s).2.1 := ((measurable_pi_apply s).comp hX).snd.fst
    have h3 : Measurable fun ω => (X ω s).2.2 := ((measurable_pi_apply s).comp hX).snd.snd
    refine Measurable.ite (measurableSet_le h1 (hu.const_mul _)) ih
      (Measurable.ite (h2 (measurableSet_singleton true))
          (Measurable.ite (h3 (measurableSet_singleton true)) ?_ ih) hended)
    refine hgo _ _ _ _ hu (measurable_put ha (hu.const_mul _) s)

omit [DecidableEq ι] in
theorem measurable_fails {Ω : Type*} [MeasurableSpace Ω] {X : Ω → ι → Draw} (hX : Measurable X)
    {c : Ω → ℝ} (hc : Measurable c) {a : Ω → ι → ℝ} (ha : Measurable a) (R q) (i : ι) :
    Measurable fun ω => g.fails ⟨c ω, R, a ω, q⟩ (X ω) i := by
  simp only [Group.fails]
  exact hc.add ((((measurable_pi_apply i).comp hX).fst.sub
    ((measurable_pi_apply i).comp ha)).div_const _)

omit [DecidableEq ι] in
theorem measurable_ages {Ω : Type*} [MeasurableSpace Ω]
    {c : Ω → ℝ} (hc : Measurable c) {a : Ω → ι → ℝ} (ha : Measurable a) (R q)
    {u : Ω → ℝ} (hu : Measurable u) :
    Measurable fun ω => g.ages ⟨c ω, R, a ω, q⟩ (u ω) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [Group.ages]
  exact ((measurable_pi_apply i).comp ha).add ((hu.sub hc).const_mul _)

theorem measurable_drawn {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) {Ω : Type*} [MeasurableSpace Ω]
    {X : Ω → ι → Draw} (hX : Measurable X) (n : ℕ) (c : Ω → ℝ) (a : Ω → ι → ℝ) (R : Finset ι)
        (q : List ι)
    (hc : Measurable c) (ha : Measurable a) :
    Measurable fun ω => g.drawn φ (X ω) n ⟨c ω, R, a ω, q⟩ := by
  classical
  induction n generalizing c a R q with
  | zero => simp only [Group.drawn]; exact measurable_const
  | succ n ih =>
    simp only [Group.drawn]
    refine Finset.measurable_sum _ fun i _ => ?_
    have hf := measurable_fails g hX hc ha R q
    refine Measurable.ite ?_ ?_ measurable_const
    · have : {ω | ∀ j ∈ R, j ≠ i → g.fails ⟨c ω, R, a ω, q⟩ (X ω) i < g.fails ⟨c ω, R, a ω, q⟩
        (X ω) j}
          = ⋂ j ∈ R, {ω | j ≠ i → g.fails ⟨c ω, R, a ω, q⟩ (X ω) i < g.fails ⟨c ω, R, a ω, q⟩ (X ω)
              j} := by
        ext; simp
      rw [this]
      refine Finset.measurableSet_biInter _ fun j _ => ?_
      by_cases h : j = i
      · simp [h]
      · simpa [h] using measurableSet_lt (hf i) (hf j)
    · refine measurable_call g hX (fun c a R q hc ha => ih c a R q hc ha) ?_ (hf i) _
        (measurable_ages g hc ha R q (hf i)) _
      split_ifs
      · exact hφ.comp (hf i)
      · exact measurable_const

theorem measurable_called {Ω : Type*} [MeasurableSpace Ω]
    {go : Ω → State ι → ℝ≥0∞} (hgo : ∀ (c : Ω → ℝ) (a : Ω → ι → ℝ) R q, Measurable c → Measurable a
        →
      Measurable fun ω => go ω ⟨c ω, R, a ω, q⟩)
    {ended : Ω → ℝ≥0∞} (hended : Measurable ended) {u : Ω → ℝ} (hu : Measurable u) (R : Finset ι)
    {a : Ω → ι → ℝ} (ha : Measurable a) (q : List ι) :
    Measurable fun ω => g.called (go ω) (ended ω) (u ω) R (a ω) q := by
  induction q with
  | nil =>
    simp only [Group.called]
    split_ifs
    · exact hgo _ _ _ _ hu ha
    · exact hended
  | cons s q ih =>
    simp only [Group.called]
    have h1 : Measurable fun ω => (g.units s).life (Iic (g.waits * u ω)) :=
      Measurable.comp (g := fun y => (g.units s).life (Iic y))
        (Monotone.measurable fun _ _ h => measure_mono (Iic_subset_Iic.2 h)) (hu.const_mul _)
    have h2 : Measurable fun ω => (g.units s).life (Ioi (g.waits * u ω)) :=
      Measurable.comp (g := fun y => (g.units s).life (Ioi y))
        (Antitone.measurable fun _ _ h => measure_mono (Ioi_subset_Ioi h)) (hu.const_mul _)
    refine (((h1.add (h2.mul_const _)).mul ih).add ((h2.mul_const _).mul hended)).add
      ((hgo _ _ _ _ hu (measurable_put ha (hu.const_mul _) s)).const_mul _)

omit [DecidableEq ι] in
theorem measurable_lasting {Ω : Type*} [MeasurableSpace Ω] (R : Finset ι)
    {a : Ω → ι → ℝ} (ha : Measurable a) : Measurable fun ω => g.lasting R (a ω) := by
  unfold Group.lasting
  refine Finset.measurable_prod _ fun i _ => ?_
  exact Measurable.comp (g := fun y => (g.units i).life (Ioi y))
        (Antitone.measurable fun _ _ h => measure_mono (Ioi_subset_Ioi h))
            ((measurable_pi_apply i).comp ha)

theorem measurable_mean {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) (n : ℕ) (R : Finset ι) (q : List ι) :
    Measurable fun p : ℝ × (ι → ℝ) => g.mean φ n ⟨p.1, R, p.2, q⟩ := by
  induction n generalizing R q with
  | zero => simp only [Group.mean]; exact measurable_const
  | succ n ih =>
    simp only [Group.mean]
    simp_rw [← lintegral_indicator measurableSet_Ioi]
    refine Measurable.lintegral_prod_right' (f := fun p : (ℝ × (ι → ℝ)) × ℝ =>
      (Ioi p.1.1).indicator (fun u => ∑ i ∈ R,
      (g.units i).density (g.ages ⟨p.1.1, R, p.1.2, q⟩ u i) * ENNReal.ofReal (g.pace i R) *
        g.called (g.mean φ n)
          (if n = 0 then φ u * g.lasting (R.erase i) (g.ages ⟨p.1.1, R, p.1.2, q⟩ u) else 0) u
          (R.erase i) (g.ages ⟨p.1.1, R, p.1.2, q⟩ u) q) p.2) ?_
    simp only [Set.indicator_apply, Set.mem_Ioi]
    refine Measurable.ite (measurableSet_lt measurable_fst.fst measurable_snd) ?_ measurable_const
    refine Finset.measurable_sum _ fun i _ => ?_
    have ha : Measurable fun p : (ℝ × (ι → ℝ)) × ℝ => g.ages ⟨p.1.1, R, p.1.2, q⟩ p.2 :=
      measurable_ages g measurable_fst.fst measurable_fst.snd R q measurable_snd
    refine (((g.units i).measurable.comp ((measurable_pi_apply i).comp ha)).mul_const _).mul
      (measurable_called g (fun c a R q hc ha => (ih R q).comp (hc.prodMk ha)) ?_ measurable_snd _
          ha _)
    split_ifs
    · exact (hφ.comp measurable_snd).mul (measurable_lasting g _ ha)
    · exact measurable_const

/-! ### One coin, one unit -/

theorem lintegral_coin (p : ℝ≥0∞) (f : Bool → ℝ≥0∞) :
    ∫⁻ b, f b ∂coin p = p * f true + (1 - p) * f false := by
  simp [coin]

instance (unit : Unit) : IsProbabilityMeasure unit.life := by
  constructor
  rw [Unit.life, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, unit.whole]

theorem coin_prob {p : ℝ≥0∞} (hp : p ≤ 1) : IsProbabilityMeasure (coin p) := by
  constructor
  simp only [coin, FunLike.coe_add, FunLike.coe_smul, Pi.add_apply, Pi.smul_apply, measure_univ,
    smul_eq_mul, mul_one]
  exact add_tsub_cancel_of_le hp

instance (unit : Unit) : IsProbabilityMeasure (coin unit.works) := coin_prob unit.works_le
instance (unit : Unit) : IsProbabilityMeasure (coin unit.starts) := coin_prob unit.starts_le
instance (unit : Unit) : IsProbabilityMeasure unit.draw := by unfold Unit.draw; infer_instance

theorem lintegral_draw (unit : Unit) {f : Draw → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ d, f d ∂unit.draw = ∫⁻ y, (unit.works * (unit.starts * f (y, true, true)
        + (1 - unit.starts) * f (y, true, false))
      + (1 - unit.works) * (unit.starts * f (y, false, true)
        + (1 - unit.starts) * f (y, false, false))) ∂unit.life := by
  rw [Unit.draw, lintegral_prod _ hf.aemeasurable]
  refine lintegral_congr fun y => ?_
  rw [lintegral_prod _ (by fun_prop)]
  simp only [lintegral_coin]

theorem lintegral_draw_life (unit : Unit) {f : ℝ → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ d, f d.1 ∂unit.draw = ∫⁻ y, f y ∂unit.life := by
  rw [Unit.draw, lintegral_prod _ (Measurable.aemeasurable (by fun_prop))]
  simp

/-- What a unit's age comes to, in place of its life. -/
theorem lintegral_paced {f : ℝ → ℝ≥0∞} (a c : ℝ) {p : ℝ} (hp : 0 < p) :
    ∫⁻ y, f y = ∫⁻ u, ENNReal.ofReal p * f (a + p * (u - c)) := by
  have hinj : InjOn (fun u : ℝ => a + p * (u - c)) Set.univ := by
    intro x _ y _ h
    have : p * (x - c) = p * (y - c) := by simpa using h
    have := mul_left_cancel₀ hp.ne' this
    linarith
  have hd : ∀ x ∈ (Set.univ : Set ℝ), HasDerivWithinAt (fun u : ℝ => a + p * (u - c)) p Set.univ x
    := by
    intro x _
    have := (((hasDerivAt_id x).sub_const c).const_mul p).const_add a
    exact (this.congr_deriv (mul_one p)).hasDerivWithinAt
  have himg : (fun u : ℝ => a + p * (u - c)) '' (Set.univ : Set ℝ) = Set.univ := by
    refine Set.eq_univ_of_forall fun y => ⟨c + (y - a) / p, Set.mem_univ _, ?_⟩
    simp only [add_sub_cancel_left]
    field_simp; ring
  have := lintegral_image_eq_lintegral_abs_deriv_mul MeasurableSet.univ hd hinj f
  rw [himg, Measure.restrict_univ] at this
  rw [this]
  simp [abs_of_pos hp]

/-! ### Many units at once -/

/-- Averages over some units are the same if what is averaged is, with the others as they are. -/
theorem lmarginal_congr' {δ : Type*} {X : δ → Type*} [∀ i, MeasurableSpace (X i)] [DecidableEq δ]
    (μ : ∀ i, Measure (X i)) {S : Finset δ} {f f' : (∀ i, X i) → ℝ≥0∞} {y : ∀ i, X i}
    (h : ∀ z, (∀ j ∉ S, z j = y j) → f z = f' z) :
    lmarginal μ S f y = lmarginal μ S f' y := by
  unfold lmarginal
  refine lintegral_congr fun w => h _ fun j hj => ?_
  simp [updateFinset, hj]

/-- What is drawn for each unit. -/
noncomputable abbrev Group.law (i : ι) : Measure Draw := (g.units i).draw

open Classical in
/-- An amount, if each of some units lasts longer than it has. -/
noncomputable def ifAlive (R : Finset ι) (a : ι → ℝ) (x : ι → Draw) (e : ℝ≥0∞) : ℝ≥0∞ :=
  if ∀ j ∈ R, a j < (x j).1 then e else 0

omit [DecidableEq ι] in
theorem measurable_ifAlive {Ω : Type*} [MeasurableSpace Ω] {X : Ω → ι → Draw} (hX : Measurable X)
    (R : Finset ι) {a : Ω → ι → ℝ} (ha : Measurable a) {e : Ω → ℝ≥0∞} (he : Measurable e) :
    Measurable fun ω => ifAlive R (a ω) (X ω) (e ω) := by
  unfold ifAlive
  refine Measurable.ite ?_ he measurable_const
  have : {ω | ∀ j ∈ R, a ω j < (X ω j).1} = ⋂ j ∈ R, {ω | a ω j < (X ω j).1} := by ext; simp
  rw [this]
  exact Finset.measurableSet_biInter _ fun j _ =>
    measurableSet_lt (measurable_pi_iff.1 ha j) (measurable_pi_iff.1 hX j).fst

/-- The chance that they all do. -/
theorem lmarginal_lasting (a : ι → ℝ) (e : ℝ≥0∞) (S : Finset ι) :
    ∀ R ⊆ S, ∀ y, lmarginal g.law S (fun x => ifAlive R a x e) y = e * g.lasting R a := by
  induction S using Finset.induction_on with
  | empty =>
    intro R hR y
    obtain rfl := Finset.subset_empty.1 hR
    simp [ifAlive, Group.lasting]
  | insert s S hs ih =>
    intro R hR y
    have hm : Measurable fun x : ι → Draw => ifAlive R a x e :=
      measurable_ifAlive measurable_id R measurable_const measurable_const
    rw [lmarginal_insert _ hm hs]
    have hsub : R.erase s ⊆ S := by
      intro j hj; have := hR (Finset.mem_of_mem_erase hj)
      exact (Finset.mem_insert.1 this).resolve_left (Finset.ne_of_mem_erase hj)
    have key : ∀ d : Draw, lmarginal g.law S (fun x => ifAlive R a x e) (update y s d)
        = if s ∈ R → a s < d.1 then e * g.lasting (R.erase s) a else 0 := by
      intro d
      rw [← ih (R.erase s) hsub (update y s d)]
      split_ifs with h
      · refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hs
        unfold ifAlive
        congr 1
        refine propext ⟨fun H j hj => H j (Finset.mem_of_mem_erase hj), fun H j hj => ?_⟩
        by_cases hj' : j = s
        · subst hj'; rw [hzs]; exact h hj
        · exact H j (Finset.mem_erase.2 ⟨hj', hj⟩)
      · have : lmarginal g.law S (fun x => ifAlive R a x e) (update y s d)
            = lmarginal g.law S (fun _ => 0) (update y s d) := by
          refine lmarginal_congr' _ fun z hz => ?_
          have hzs : z s = d := by simpa using hz s hs
          unfold ifAlive
          rw [ite_eq_right]
          intro H; apply h; intro hsR; rw [← hzs]; exact H s hsR
        rw [this]; simp [lmarginal]
    simp only [key]
    by_cases hsR : s ∈ R
    · simp only [hsR, true_implies]
      rw [lintegral_draw_life (g.units s) (f := fun y => if a s < y then e * g.lasting (R.erase s)
        a else 0)
        (Measurable.ite measurableSet_Ioi measurable_const measurable_const)]
      have : (fun y => if a s < y then e * g.lasting (R.erase s) a else 0)
          = (Ioi (a s)).indicator fun _ => e * g.lasting (R.erase s) a := by
        ext y; simp [Set.indicator_apply]
      rw [this, lintegral_indicator_const measurableSet_Ioi, Group.lasting, Group.lasting,
        ← Finset.mul_prod_erase R _ hsR]
      ring
    · simp [hsR]

/-! ### What the drawn value looks at -/

theorem call_congr {x x' : ι → Draw} {go go' : State ι → ℝ≥0∞} (e : ℝ≥0∞) (u : ℝ)
    (h : ∀ st : State ι, (∀ j ∈ st.running, (x j).1 = (x' j).1) → (∀ j ∈ st.spares, x j = x' j) →
      go st = go' st) (R : Finset ι) (a : ι → ℝ) (q : List ι)
    (hR : ∀ j ∈ R, (x j).1 = (x' j).1) (hq : ∀ j ∈ q, x j = x' j) :
    g.call x go e u R a q = g.call x' go' e u R a q := by
  induction q with
  | nil =>
    simp only [Group.call]
    split_ifs
    · exact h _ hR (by simp)
    · rfl
  | cons s q ih =>
    have hs : x s = x' s := hq s (by simp)
    have hq' : ∀ j ∈ q, x j = x' j := fun j hj => hq j (by simp [hj])
    simp only [Group.call, hs, ih hq']
    split_ifs
    · rfl
    · refine h _ (fun j hj => ?_) hq'
      rcases Finset.mem_insert.1 hj with rfl | hj
      · rw [hs]
      · exact hR j hj
    all_goals rfl

theorem drawn_congr (φ : ℝ → ℝ≥0∞) {x x' : ι → Draw} (n : ℕ) (st : State ι)
    (hR : ∀ j ∈ st.running, (x j).1 = (x' j).1) (hq : ∀ j ∈ st.spares, x j = x' j) :
    g.drawn φ x n st = g.drawn φ x' n st := by
  induction n generalizing st with
  | zero => simp [Group.drawn]
  | succ n ih =>
    simp only [Group.drawn]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hf : ∀ j ∈ st.running, g.fails st x j = g.fails st x' j := fun j hj => by
      simp [Group.fails, hR j hj]
    have : (∀ j ∈ st.running, j ≠ i → g.fails st x i < g.fails st x j)
        ↔ (∀ j ∈ st.running, j ≠ i → g.fails st x' i < g.fails st x' j) :=
      forall₂_congr fun j hj => by rw [hf i hi, hf j hj]
    refine if_congr this ?_ rfl
    rw [hf i hi]
    exact call_congr g _ _ (fun st h1 h2 => ih st h1 h2) _ _ _
      (fun j hj => hR j (Finset.mem_of_mem_erase hj)) hq

/-! ### The calls on spares -/

omit [DecidableEq ι] in
theorem lintegral_called (A B : ℝ≥0∞) {h : ℝ → ℝ≥0∞} (hh : Measurable h) (s : ι) (b : ℝ) :
    ∫⁻ y, ((g.units s).works * ((g.units s).starts * (if y ≤ b then A else h y)
        + (1 - (g.units s).starts) * A)
      + (1 - (g.units s).works) * (if y ≤ b then A else B)) ∂(g.units s).life
    = ((g.units s).life (Iic b) + (g.units s).life (Ioi b) *
        ((g.units s).works * (1 - (g.units s).starts))) * A
      + (g.units s).life (Ioi b) * (1 - (g.units s).works) * B
      + (g.units s).works * (g.units s).starts *
        ∫⁻ y, (if b < y then h y else 0) ∂(g.units s).life := by
  set w := (g.units s).works
  set p := (g.units s).starts
  have hw : w + (1 - w) = 1 := add_tsub_cancel_of_le (g.units s).works_le
  have hp : p + (1 - p) = 1 := add_tsub_cancel_of_le (g.units s).starts_le
  have hm : Measurable fun y => if b < y then h y else 0 :=
    Measurable.ite measurableSet_Ioi hh measurable_const
  have : ∀ y, w * (p * (if y ≤ b then A else h y) + (1 - p) * A) + (1 - w) *
    (if y ≤ b then A else B)
      = (Iic b).indicator (fun _ => A) y
        + (Ioi b).indicator (fun _ => w * (1 - p) * A + (1 - w) * B) y
        + w * p * (if b < y then h y else 0) := by
    intro y
    by_cases hy : y ≤ b
    · have : ¬ b < y := not_lt.2 hy
      simp only [hy, ite_true, Set.indicator_apply, Set.mem_Iic, Set.mem_Ioi, this, ite_false,
        mul_zero, add_zero]
      calc w * (p * A + (1 - p) * A) + (1 - w) * A = (w * (p + (1 - p)) + (1 - w)) * A := by ring
        _ = A := by rw [hp, mul_one, hw, one_mul]
    · have h' : b < y := not_le.1 hy
      simp only [hy, ite_false, Set.indicator_apply, Set.mem_Iic, Set.mem_Ioi, h', ite_true]
      ring
  simp_rw [this]
  rw [lintegral_add_right _ (hm.const_mul _), lintegral_add_right _
    (measurable_const.indicator measurableSet_Ioi),
    lintegral_indicator_const measurableSet_Iic, lintegral_indicator_const measurableSet_Ioi,
    lintegral_const_mul _ hm]
  ring

/-- What a call comes to on average, if that is known of what the group goes on to. -/
theorem lmarginal_call {go : (ι → Draw) → State ι → ℝ≥0∞} {Go : State ι → ℝ≥0∞}
    (hgo : ∀ (c : (ι → Draw) → ℝ) (a : (ι → Draw) → ι → ℝ) R q, Measurable c → Measurable a →
      Measurable fun x => go x ⟨c x, R, a x, q⟩)
    (hcongr : ∀ (x x' : ι → Draw) (st : State ι), (∀ j ∈ st.running, (x j).1 = (x' j).1) →
      (∀ j ∈ st.spares, x j = x' j) → go x st = go x' st)
    (hGo : ∀ u R a q, q.Nodup → (∀ j ∈ q, j ∉ R) → ∀ y,
      lmarginal g.law (R ∪ q.toFinset) (fun x => ifAlive R a x (go x ⟨u, R, a, q⟩)) y = Go
          ⟨u, R, a, q⟩)
    (e : ℝ≥0∞) (u : ℝ) (q : List ι) :
    ∀ R a, q.Nodup → (∀ j ∈ q, j ∉ R) → ∀ y,
      lmarginal g.law (R ∪ q.toFinset) (fun x => ifAlive R a x (g.call x (go x) e u R a q)) y
        = g.called Go (e * g.lasting R a) u R a q := by
  induction q with
  | nil =>
    intro R a hq hR y
    simp only [Group.call, Group.called]
    split_ifs
    · exact hGo u R a [] (by simp) (by simp) y
    · exact lmarginal_lasting g a e _ R (by simp) y
  | cons s q ih =>
    intro R a hq hR y
    have hsq : s ∉ q := (List.nodup_cons.1 hq).1
    have hq' : q.Nodup := (List.nodup_cons.1 hq).2
    have hsR : s ∉ R := hR s (by simp)
    have hR' : ∀ j ∈ q, j ∉ R := fun j hj => hR j (by simp [hj])
    set S := R ∪ q.toFinset with hS
    have hsS : s ∉ S := by simp [hS, hsR, hsq]
    have hins : R ∪ (s :: q).toFinset = insert s S := by ext j; simp [hS]
    have hins' : insert s R ∪ q.toFinset = insert s S := by ext j; simp [hS]
    have hR'' : ∀ j ∈ q, j ∉ insert s R := fun j hj h => by
      rcases Finset.mem_insert.1 h with rfl | h
      · exact hsq hj
      · exact hR' j hj h
    set st' : State ι := ⟨u, insert s R, update a s (g.waits * u), q⟩ with hst
    have hgm : Measurable fun x => go x st' := hgo (fun _ => u) (fun _ => _) _ _ measurable_const
      measurable_const
    have hmc : Measurable fun x : ι → Draw => ifAlive R a x (g.call x (go x) e u R a (s :: q)) :=
      measurable_ifAlive measurable_id R measurable_const
        (measurable_call g measurable_id (fun c a R q hc ha => hgo c a R q hc ha) measurable_const
          measurable_const R measurable_const _)
    have hmg : Measurable fun x : ι → Draw => ifAlive R a x (go x st') :=
      measurable_ifAlive measurable_id R measurable_const hgm
    set H : Draw → ℝ≥0∞ := fun d => lmarginal g.law S (fun x => ifAlive R a x (go x st'))
      (update y s d) with hH
    have hHm : Measurable H := (hmg.lmarginal g.law).comp (measurable_update y)
    have hHc : ∀ d, H d = H (d.1, true, true) := by
      intro d
      simp only [hH, lmarginal]
      refine lintegral_congr fun w => ?_
      have hsw : ∀ d', updateFinset (update y s d') S w s = d' := fun d' => by simp
        [updateFinset, hsS]
      have hne : ∀ d' j, j ≠ s → updateFinset (update y s d') S w j = updateFinset y S w j := fun
        d' j hj => by
        simp [updateFinset, update_of_ne hj]
      have h1 : ∀ j ∈ R, updateFinset (update y s d) S w j = updateFinset
        (update y s (d.1, true, true)) S w j :=
        fun j hj => by
          have : j ≠ s := fun h => hsR (h ▸ hj)
          rw [hne _ _ this, hne _ _ this]
      unfold ifAlive
      refine if_congr (forall₂_congr fun j hj => by rw [h1 j hj]) ?_ rfl
      refine hcongr _ _ _ (fun j hj => ?_) fun j hj => ?_
      · rcases Finset.mem_insert.1 hj with rfl | hj
        · rw [hsw, hsw]
        · rw [h1 j hj]
      · have : j ≠ s := fun h => hsq (h ▸ hj)
        rw [hne _ _ this, hne _ _ this]
    have hGo' : Go st' = ∫⁻ v, (if g.waits * u < v then H (v, true, true) else 0) ∂(g.units s).life
      := by
      have hm2 : Measurable fun x : ι → Draw => ifAlive (insert s R) (update a s (g.waits * u)) x
        (go x st') :=
        measurable_ifAlive measurable_id _ measurable_const hgm
      rw [← hGo u (insert s R) (update a s (g.waits * u)) q hq' hR'' y, hins', lmarginal_insert _
        hm2 hsS,
        ← lintegral_draw_life (g.units s) (f := fun v => if g.waits * u < v then H (v, true, true)
            else 0)
          (Measurable.ite measurableSet_Ioi (hHm.comp (by fun_prop)) measurable_const)]
      refine lintegral_congr fun d => ?_
      rw [← hHc d]
      split_ifs with hd
      · refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hsS
        unfold ifAlive
        refine if_congr ⟨fun h j hj => ?_, fun h j hj => ?_⟩ rfl rfl
        · have hjs : j ≠ s := fun h => hsR (h ▸ hj)
          simpa [update_of_ne hjs] using h j (Finset.mem_insert_of_mem hj)
        · rcases Finset.mem_insert.1 hj with rfl | hj
          · simpa [hzs] using hd
          · have hjs : j ≠ s := fun h => hsR (h ▸ hj)
            simpa [update_of_ne hjs] using h j hj
      · rw [← show lmarginal g.law S (fun _ => 0) (update y s d) = 0 by simp [lmarginal]]
        refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hsS
        unfold ifAlive
        rw [ite_eq_right]
        intro h; apply hd
        simpa [hzs] using h s (Finset.mem_insert_self _ _)
    have key : ∀ d : Draw, lmarginal g.law S (fun x => ifAlive R a x
      (g.call x (go x) e u R a (s :: q)))
        (update y s d) = if d.1 ≤ g.waits * u then g.called Go (e * g.lasting R a) u R a q
          else if d.2.1 = true then (if d.2.2 = true then H d else g.called Go (e * g.lasting R a)
              u R a q)
          else e * g.lasting R a := by
      intro d
      have hA := ih R a hq' hR' (update y s d)
      have hB := lmarginal_lasting g a e S R (by simp [hS]) (update y s d)
      split_ifs with h1 h2 h3
      · rw [← hA]
        refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hsS
        simp only [Group.call, hzs, h1, ite_true]
      · refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hsS
        simp only [Group.call, hzs, h1, h2, h3, ite_true, ite_false, hst]
      · rw [← hA]
        refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hsS
        simp only [Group.call, hzs, h1, h2, h3, ite_true, ite_false]
        simp
      · rw [← hB]
        refine lmarginal_congr' _ fun z hz => ?_
        have hzs : z s = d := by simpa using hz s hsS
        simp only [Group.call, hzs, h1, h2, ite_false]
        simp
    rw [hins, lmarginal_insert _ hmc hsS]
    simp only [key]
    rw [lintegral_draw]
    · simp only [ite_true, ite_false, Bool.false_eq_true]
      have := lintegral_called g (g.called Go (e * g.lasting R a) u R a q) (e * g.lasting R a)
        (h := fun v => H (v, true, true)) (hHm.comp (by fun_prop)) s (g.waits * u)
      rw [← hGo'] at this
      simp only [Group.called]
      rw [← this]
      refine lintegral_congr fun v => ?_
      have hw : (g.units s).starts + (1 - (g.units s).starts) = 1 := add_tsub_cancel_of_le
        (g.units s).starts_le
      simp only [ite_self, ← add_mul, hw, one_mul]
    · refine Measurable.ite (measurableSet_le measurable_fst measurable_const) measurable_const
        (Measurable.ite (measurable_snd.fst (measurableSet_singleton true))
          (Measurable.ite (measurable_snd.snd (measurableSet_singleton true)) hHm measurable_const)
              measurable_const)

/-! ### The group -/

/-- What the group comes to on average, from any state, over the units that have lasted so far. -/
theorem lmarginal_drawn {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) (n : ℕ) :
    ∀ (c : ℝ) R a q, q.Nodup → (∀ j ∈ q, j ∉ R) → ∀ y,
      lmarginal g.law (R ∪ q.toFinset) (fun x => ifAlive R a x (g.drawn φ x n ⟨c, R, a, q⟩)) y
        = g.mean φ n ⟨c, R, a, q⟩ := by
  induction n with
  | zero => intro c R a q _ _ y; simp [Group.drawn, Group.mean, ifAlive, lmarginal]
  | succ n ih =>
    intro c R a q hq hR y
    set st : State ι := ⟨c, R, a, q⟩ with hst
    have hf := fun i => measurable_fails g (measurable_id (α := ι → Draw))
      (measurable_const (a := c))
      (measurable_const (a := a)) R q i
    -- One unit at a time fails first.
    set T : ι → (ι → Draw) → ℝ≥0∞ := fun i x => ifAlive R a x (open Classical in
      if ∀ j ∈ R, j ≠ i → g.fails st x i < g.fails st x j then
        g.call x (g.drawn φ x n) (if n = 0 then φ (g.fails st x i) else 0) (g.fails st x i)
          (R.erase i) (g.ages st (g.fails st x i)) q
      else 0) with hT
    have hTm : ∀ i, Measurable (T i) := by
      intro i
      refine measurable_ifAlive measurable_id R measurable_const
        (Measurable.ite ?_ ?_ measurable_const)
      · have : {x | ∀ j ∈ R, j ≠ i → g.fails st x i < g.fails st x j}
            = ⋂ j ∈ R, {x | j ≠ i → g.fails st x i < g.fails st x j} := by ext; simp
        rw [this]
        refine Finset.measurableSet_biInter _ fun j _ => ?_
        by_cases h : j = i
        · simp [h]
        · simpa [h] using measurableSet_lt (hf i) (hf j)
      · refine measurable_call g measurable_id
          (fun c a R q hc ha => measurable_drawn g hφ measurable_id n c a R q hc ha) ?_ (hf i) _
          (measurable_ages g measurable_const measurable_const R q (hf i)) _
        split_ifs
        · exact hφ.comp (hf i)
        · exact measurable_const
    have hsum : (fun x => ifAlive R a x (g.drawn φ x (n + 1) st)) = fun x => ∑ i ∈ R, T i x := by
      ext x
      by_cases h : ∀ j ∈ R, a j < (x j).1
      · simp only [hT, ifAlive, ite_eq_left h]; rfl
      · simp only [hT, ifAlive, ite_eq_right h, Finset.sum_const_zero]
    have hleft : lmarginal g.law (R ∪ q.toFinset) (fun x => ∑ i ∈ R, T i x) y
        = ∑ i ∈ R, lmarginal g.law (R ∪ q.toFinset) (T i) y := by
      simp only [lmarginal]
      exact lintegral_finsetSum _ fun i _ => (hTm i).comp measurable_updateFinset
    -- What each then adds.
    set K : ι → ℝ → ℝ≥0∞ := fun i u => g.called (g.mean φ n)
      (if n = 0 then φ u * g.lasting (R.erase i) (g.ages st u) else 0) u (R.erase i) (g.ages st u)
          q with hK
    have hKm : ∀ i, Measurable (K i) := by
      intro i
      have ha : Measurable fun u : ℝ => g.ages st u :=
        measurable_ages g (measurable_const (a := c)) (measurable_const (a := a)) R q measurable_id
      refine measurable_called g (fun c a R q hc ha => (measurable_mean g hφ n R q).comp
        (hc.prodMk ha)) ?_ measurable_id _ ha _
      split_ifs
      · exact hφ.mul (measurable_lasting g _ ha)
      · exact measurable_const
    have hright : g.mean φ (n + 1) st = ∑ i ∈ R, ∫⁻ u in Ioi c,
        (g.units i).density (g.ages st u i) * ENNReal.ofReal (g.pace i R) * K i u := by
      simp only [Group.mean, hst, hK]
      refine lintegral_finsetSum _ fun i _ => ?_
      have ha : Measurable fun u : ℝ => g.ages ⟨c, R, a, q⟩ u :=
        measurable_ages g measurable_const measurable_const R q measurable_id
      exact (((g.units i).measurable.comp (measurable_pi_iff.1 ha i)).mul_const _).mul (hKm i)
    rw [hsum, hleft, hright]
    refine Finset.sum_congr rfl fun i hi => ?_
    set S := R.erase i ∪ q.toFinset with hS
    have hiq : i ∉ q := fun h => hR i h hi
    have hiS : i ∉ S := by simp [hS, hiq]
    have hins : R ∪ q.toFinset = insert i S := by
      rw [hS, ← Finset.insert_union, Finset.insert_erase hi]
    have hp := g.pace_pos i R
    -- It fails when it is as old as its life is long.
    have key : ∀ d : Draw, lmarginal g.law S (T i) (update y i d)
        = (fun v => if a i < v then K i (c + (v - a i) / g.pace i R) else 0) d.1 := by
      intro d
      set u := c + (d.1 - a i) / g.pace i R with hu
      have hlt : a i < d.1 ↔ c < u := by
        rw [hu, lt_add_iff_pos_right, div_pos_iff_of_pos_right hp, sub_pos]
      have hz : ∀ z : ι → Draw, (∀ j ∉ S, z j = update y i d j) → T i z
          = if a i < d.1 then ifAlive (R.erase i) (g.ages st u) z (g.call z (g.drawn φ z n)
              (if n = 0 then φ u else 0) u (R.erase i) (g.ages st u) q) else 0 := by
        intro z hz
        have hzi : z i = d := by simpa using hz i hiS
        have hfi : g.fails st z i = u := by simp [Group.fails, hzi, hu, hst]
        have hfj : ∀ j, u < g.fails st z j ↔ g.ages st u j < (z j).1 := by
          intro j
          have hpj := g.pace_pos j R
          simp only [Group.fails, Group.ages, hst]
          rw [← sub_lt_iff_lt_add', lt_div_iff₀ hpj, lt_sub_iff_add_lt', mul_comm]
        simp only [hT, hfi, ifAlive, hfj]
        by_cases hd : a i < d.1
        · have hcu := hlt.1 hd
          simp only [hd, ite_true]
          by_cases hall : ∀ j ∈ R.erase i, g.ages st u j < (z j).1
          · have h1 : ∀ j ∈ R, a j < (z j).1 := by
              intro j hj
              by_cases hji : j = i
              · subst hji; rw [hzi]; exact hd
              · refine lt_of_le_of_lt ?_ (hall j (Finset.mem_erase.2 ⟨hji, hj⟩))
                have : 0 ≤ g.pace j R * (u - c) := mul_nonneg (g.pace_pos j R).le
                  (sub_nonneg.2 hcu.le)
                simpa [Group.ages, hst] using this
            have h2 : ∀ j ∈ R, j ≠ i → g.ages st u j < (z j).1 := fun j hj hji =>
              hall j (Finset.mem_erase.2 ⟨hji, hj⟩)
            rw [ite_eq_left h1, ite_eq_left h2, ite_eq_left hall]
          · have h2 : ¬ ∀ j ∈ R, j ≠ i → g.ages st u j < (z j).1 := fun h =>
              hall fun j hj => h j (Finset.mem_of_mem_erase hj) (Finset.ne_of_mem_erase hj)
            rw [ite_eq_right hall, ite_eq_right h2, ite_self]
        · have : ¬ ∀ j ∈ R, a j < (z j).1 := fun h => hd (by simpa [hzi] using h i hi)
          rw [ite_eq_right this, ite_eq_right hd]
      rw [lmarginal_congr' _ hz]
      by_cases hd : a i < d.1
      · simp only [hd, ite_true]
        have := lmarginal_call g (go := fun x st => g.drawn φ x n st) (Go := g.mean φ n)
          (fun c a R q hc ha => measurable_drawn g hφ measurable_id n c a R q hc ha)
          (fun x x' st h1 h2 => drawn_congr g φ n st h1 h2) ih (if n = 0 then φ u else 0) u q
          (R.erase i) (g.ages st u) hq (fun j hj h => hR j hj (Finset.mem_of_mem_erase h))
              (update y i d)
        rw [this, hK]
        simp only [ite_mul, zero_mul]
        rfl
      · simp [hd, lmarginal]
    have hkm : Measurable fun v => if a i < v then K i (c + (v - a i) / g.pace i R) else 0 :=
      Measurable.ite measurableSet_Ioi ((hKm i).comp (by fun_prop)) measurable_const
    rw [hins, lmarginal_insert _ (hTm i) hiS]
    simp only [key]
    rw [lintegral_draw_life (g.units i) hkm, Unit.life,
      lintegral_withDensity_eq_lintegral_mul _ (g.units i).measurable hkm,
      lintegral_paced (a i) c hp, ← lintegral_indicator measurableSet_Ioi]
    refine lintegral_congr fun u => ?_
    have h1 : a i < a i + g.pace i R * (u - c) ↔ c < u := by
      rw [lt_add_iff_pos_right, mul_pos_iff_of_pos_left hp, sub_pos]
    have h2 : c + (a i + g.pace i R * (u - c) - a i) / g.pace i R = u := by
      field_simp; ring
    simp only [Pi.mul_apply, h1, h2, Set.indicator_apply, Set.mem_Ioi]
    split_ifs
    · simp only [Group.ages, hst]; ring
    · simp

/-- What a new group comes to on average, as it is drawn. -/
theorem mean_drawn [Fintype ι] {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) (n : ℕ) (R : Finset ι)
    (q : List ι)
    (hq : q.Nodup) (hR : ∀ j ∈ q, j ∉ R) :
    ∫⁻ x, g.drawn φ x n ⟨0, R, fun _ => 0, q⟩ ∂Measure.pi (fun i => (g.units i).draw)
      = g.mean φ n ⟨0, R, fun _ => 0, q⟩ := by
  classical
  set st : State ι := ⟨0, R, fun _ => 0, q⟩
  have hm : Measurable fun x : ι → Draw => ifAlive R (fun _ => 0) x (g.drawn φ x n st) :=
    measurable_ifAlive measurable_id R measurable_const
      (measurable_drawn g hφ measurable_id n _ _ R q measurable_const measurable_const)
  have hpos : ∀ᵐ x ∂Measure.pi (fun i => (g.units i).draw), ∀ j ∈ R, (0 : ℝ) < (x j).1 := by
    have h1 : ∀ j, ∀ᵐ x ∂Measure.pi (fun i => (g.units i).draw), (0 : ℝ) < (x j).1 := by
      intro j
      have h2 : ∀ᵐ d ∂(g.units j).draw, (0 : ℝ) < d.1 := by
        have h3 : ∀ᵐ v ∂(g.units j).life, (0 : ℝ) < v := by
          rw [Unit.life, ae_withDensity_iff (g.units j).measurable]
          exact Filter.Eventually.of_forall fun v hv => by
            by_contra h; exact hv ((g.units j).not_before v (not_lt.1 h))
        exact Measure.quasiMeasurePreserving_fst.ae h3
      exact (measurePreserving_eval (fun i => (g.units i).draw) j).quasiMeasurePreserving.ae h2
    filter_upwards [ae_all_iff.2 h1] with x hx j _ using hx j
  have h0 : ∫⁻ x, g.drawn φ x n st ∂Measure.pi (fun i => (g.units i).draw)
      = ∫⁻ x, ifAlive R (fun _ => 0) x (g.drawn φ x n st) ∂Measure.pi (fun i => (g.units i).draw)
          := by
    refine lintegral_congr_ae ?_
    filter_upwards [hpos] with x hx
    unfold ifAlive
    rw [ite_eq_left hx]
  have y : ι → Draw := fun _ => (0, true, true)
  rw [h0, lintegral_eq_lmarginal_univ y]
  set S := R ∪ q.toFinset
  have hu : (Finset.univ : Finset ι) = (Finset.univ \ S) ∪ S := by simp
  rw [hu, lmarginal_union _ _ hm Finset.sdiff_disjoint]
  have : lmarginal (fun i => (g.units i).draw) S (fun x => ifAlive R (fun _ => 0) x
    (g.drawn φ x n st))
      = fun _ => g.mean φ n st := funext fun z => lmarginal_drawn g hφ n 0 R _ q hq hR z
  rw [this]
  simp [lmarginal]

/-! ### At given times -/

/-- What the group's failing at given times comes to: a sum over which unit fails next. -/
noncomputable def Group.dense : ℕ → (ℕ → ℝ) → State ι → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, v, st => ∑ i ∈ st.running,
      (g.units i).density (g.ages st (v 0) i) * ENNReal.ofReal (g.pace i st.running) *
        g.called (Group.dense n fun j => v (j + 1))
          (if n = 0 then g.lasting (st.running.erase i) (g.ages st (v 0)) else 0) (v 0)
          (st.running.erase i) (g.ages st (v 0)) st.spares

theorem measurable_after : Measurable fun p : ℝ × (ℕ → ℝ) => after p.1 p.2 := by
  refine measurable_pi_iff.2 fun j => ?_
  cases j with
  | zero => exact measurable_fst
  | succ j => exact measurable_pi_iff.1 measurable_snd j

theorem measurable_times (n : ℕ) : ∀ {Ω : Type*} [MeasurableSpace Ω] {c : Ω → ℝ}
    {h : Ω → (ℕ → ℝ) → ℝ≥0∞}, Measurable c → Measurable (fun p : Ω × (ℕ → ℝ) => h p.1 p.2) →
      Measurable fun ω => times n (c ω) (h ω) := by
  induction n with
  | zero => intro Ω _ c h _ hh; exact hh.comp (measurable_id.prodMk measurable_const)
  | succ n ih =>
    intro Ω _ c h hc hh
    simp only [times]
    simp_rw [← lintegral_indicator measurableSet_Ioi]
    refine Measurable.lintegral_prod_right' (f := fun p : Ω × ℝ =>
      (Ioi (c p.1)).indicator (fun u => times n u fun v => h p.1 (after u v)) p.2) ?_
    simp only [Set.indicator_apply, Set.mem_Ioi]
    refine Measurable.ite (measurableSet_lt (hc.comp measurable_fst) measurable_snd) ?_
      measurable_const
    refine ih (c := fun p : Ω × ℝ => p.2) (h := fun p v => h p.1 (after p.2 v)) measurable_snd ?_
    exact hh.comp (measurable_fst.fst.prodMk (measurable_after.comp
      (measurable_fst.snd.prodMk measurable_snd)))

theorem measurable_times_after (n : ℕ) {h : (ℕ → ℝ) → ℝ≥0∞} (hh : Measurable h) :
    Measurable fun u => times n u fun v => h (after u v) :=
  measurable_times n (h := fun u v => h (after u v)) measurable_id (hh.comp measurable_after)

theorem measurable_after_right (u : ℝ) : Measurable (after u) :=
  measurable_after.comp (measurable_const.prodMk measurable_id)

theorem times_add (n : ℕ) (c : ℝ) {f h : (ℕ → ℝ) → ℝ≥0∞} (hf : Measurable f) (hh : Measurable h) :
    times n c (fun v => f v + h v) = times n c f + times n c h := by
  induction n generalizing c f h with
  | zero => rfl
  | succ n ih =>
    simp only [times]
    rw [← lintegral_add_left (measurable_times_after n hf)]
    exact lintegral_congr fun u => ih u (hf.comp (measurable_after_right u))
      (hh.comp (measurable_after_right u))

theorem times_mul (n : ℕ) (c : ℝ) (k : ℝ≥0∞) {h : (ℕ → ℝ) → ℝ≥0∞} (hh : Measurable h) :
    times n c (fun v => k * h v) = k * times n c h := by
  induction n generalizing c h with
  | zero => rfl
  | succ n ih =>
    simp only [times]
    rw [← lintegral_const_mul _ (measurable_times_after n hh)]
    exact lintegral_congr fun u => ih u (hh.comp (measurable_after_right u))

theorem times_zero (n : ℕ) (c : ℝ) : times n c (fun _ => 0) = 0 := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih => simp [times, ih]

theorem times_sum {κ : Type*} (s : Finset κ) (n : ℕ) (c : ℝ) {h : κ → (ℕ → ℝ) → ℝ≥0∞}
    (hh : ∀ i, Measurable (h i)) :
    times n c (fun v => ∑ i ∈ s, h i v) = ∑ i ∈ s, times n c (h i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [times_zero]
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    rw [times_add n c (hh a) (Finset.measurable_sum _ fun i _ => hh i), ih]

theorem measurable_dense (n : ℕ) : ∀ {Ω : Type*} [MeasurableSpace Ω] {v : Ω → ℕ → ℝ} (c : Ω → ℝ)
    (a : Ω → ι → ℝ) (R : Finset ι) (q : List ι), Measurable v → Measurable c → Measurable a →
      Measurable fun ω => g.dense n (v ω) ⟨c ω, R, a ω, q⟩ := by
  induction n with
  | zero => intros; simp only [Group.dense]; exact measurable_const
  | succ n ih =>
    intro Ω _ v c a R q hv hc ha
    simp only [Group.dense]
    have h0 := measurable_pi_iff.1 hv 0
    have hA := measurable_ages g hc ha R q h0
    refine Finset.measurable_sum _ fun i _ => ?_
    refine (((g.units i).measurable.comp (measurable_pi_iff.1 hA i)).mul_const _).mul
      (measurable_called g (fun c a R q hc ha => ih c a R q
        (measurable_pi_iff.2 fun j => measurable_pi_iff.1 hv (j + 1)) hc ha) ?_ h0 _ hA _)
    split_ifs
    · exact measurable_lasting g _ hA
    · exact measurable_const

theorem called_congr {go go' : State ι → ℝ≥0∞} (e u : _)
    (h : ∀ st : State ι, st.now = u → go st = go' st)
    (R : Finset ι) (a : ι → ℝ) (q : List ι) : g.called go e u R a q = g.called go' e u R a q := by
  induction q with
  | nil => simp only [Group.called]; split_ifs <;> [exact h _ rfl; rfl]
  | cons s q ih => simp only [Group.called, ih, h ⟨u, insert s R, update a s (g.waits * u), q⟩ rfl]

theorem called_mul (k : ℝ≥0∞) (go : State ι → ℝ≥0∞) (e : ℝ≥0∞) (u : ℝ) (R : Finset ι) (a : ι → ℝ)
    (q : List ι) : g.called (fun st => k * go st) (k * e) u R a q = k * g.called go e u R a q := by
  induction q with
  | nil => simp only [Group.called]; split_ifs <;> rfl
  | cons s q ih => simp only [Group.called, ih]; ring

theorem called_times (n : ℕ) {go : (ℕ → ℝ) → State ι → ℝ≥0∞}
    (hgo : ∀ st, Measurable fun v => go v st)
    (u : ℝ) (R : Finset ι) (a : ι → ℝ) (q : List ι) :
    times n u (fun v => g.called (go v) 0 u R a q)
      = g.called (fun st => times n u fun v => go v st) 0 u R a q := by
  have hm : ∀ q, Measurable fun v => g.called (go v) 0 u R a q := by
    intro q
    induction q with
    | nil => simp only [Group.called]; split_ifs <;> [exact hgo _; exact measurable_const]
    | cons s q ih =>
      simp only [Group.called]
      exact ((ih.const_mul _).add measurable_const).add ((hgo _).const_mul _)
  induction q with
  | nil => simp only [Group.called]; split_ifs <;> [rfl; exact times_zero n u]
  | cons s q ih =>
    simp only [Group.called, mul_zero, add_zero]
    rw [times_add n u ((hm q).const_mul _) ((hgo _).const_mul _), times_mul n u _ (hm q),
      times_mul n u _ (hgo _), ih]

/-- The integrals, in front of the sums. -/
theorem mean_times {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) (n : ℕ) (st : State ι) :
    g.mean φ (n + 1) st = times (n + 1) st.now fun v => φ (v n) * g.dense (n + 1) v st := by
  induction n generalizing st with
  | zero =>
    rw [Group.mean, times]
    refine lintegral_congr fun u => ?_
    simp only [times, Group.dense, after, ite_true]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := called_mul g (φ u) (fun _ => 0) (g.lasting (st.running.erase i) (g.ages st u)) u
      (st.running.erase i) (g.ages st u) st.spares
    rw [mul_left_comm, ← this]
    congr 1
    exact called_congr g _ _ (fun st _ => by simp [Group.mean]) _ _ _
  | succ n ih =>
    rw [Group.mean, times]
    refine lintegral_congr fun u => ?_
    have hm : ∀ st, Measurable fun v : ℕ → ℝ => φ (v n) * g.dense (n + 1) v st := fun st =>
      (hφ.comp (measurable_pi_apply n)).mul
        (measurable_dense g (n + 1) (fun _ => st.now) (fun _ => st.age) st.running st.spares
            measurable_id
          measurable_const measurable_const)
    have hc : ∀ i, Measurable fun v : ℕ → ℝ => g.called (fun st => φ (v n) * g.dense (n + 1) v st)
      0 u
        (st.running.erase i) (g.ages st u) st.spares := fun i =>
      measurable_called g (fun c a R q hc ha => (hφ.comp (measurable_pi_apply n)).mul
        (measurable_dense g (n + 1) c a R q measurable_id hc ha)) measurable_const measurable_const
            _
        measurable_const _
    have : ∀ v : ℕ → ℝ, φ (after u v (n + 1)) * g.dense (n + 1 + 1) (after u v) st
        = ∑ i ∈ st.running, (g.units i).density (g.ages st u i) * ENNReal.ofReal
            (g.pace i st.running) *
          g.called (fun st => φ (v n) * g.dense (n + 1) v st) 0 u
            (st.running.erase i) (g.ages st u) st.spares := by
      intro v
      rw [Group.dense, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [after, Nat.succ_ne_zero, ite_false]
      have := called_mul g (φ (v n)) (g.dense (n + 1) v) 0 u (st.running.erase i) (g.ages st u)
        st.spares
      rw [mul_zero] at this
      rw [this, mul_left_comm]
    simp only [this, Nat.succ_ne_zero, ite_false]
    rw [times_sum _ _ _ fun i => (hc i).const_mul _]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [times_mul _ _ _ (hc i), called_times g (n + 1) hm]
    congr 1
    exact called_congr g _ _ (fun st' h => by rw [ih st', h]) _ _ _

/-! ### A unit at a time -/

/-- With no failure, all of them last. -/
theorem withAll_empty (lasts : ι → ℝ≥0∞) (fails : ι → ℕ → ℝ≥0∞) (units : List ι) (h : units.Nodup) :
    withAll lasts fails units ∅ = ∏ i ∈ units.toFinset, lasts i := by
  induction units with
  | nil => simp [withAll, noUnits]
  | cons i units ih =>
    have := List.nodup_cons.1 h
    rw [List.toFinset_cons, Finset.prod_insert (by simpa using this.1), ← ih this.2]
    simp [withAll, withUnit, mul_comm]

/-- One of the failures is some unit's own. -/
theorem withAll_first (lasts : ι → ℝ≥0∞) (fails : ι → ℕ → ℝ≥0∞) (units : List ι) (h : units.Nodup)
    (j : ℕ) : ∀ J, j ∈ J → withAll lasts fails units J
      = ∑ i ∈ units.toFinset, fails i j * withAll lasts fails (units.erase i) (J.erase j) := by
  induction units with
  | nil =>
    intro J hj
    have : J ≠ ∅ := Finset.ne_empty_of_mem hj
    simp [withAll, noUnits, this]
  | cons i units ih =>
    intro J hj
    obtain ⟨hi, hn⟩ := List.nodup_cons.1 h
    have hi' : i ∉ units.toFinset := by simpa using hi
    rw [List.toFinset_cons, Finset.sum_insert hi', List.erase_cons_head]
    have h1 : withAll lasts fails (i :: units) J = withAll lasts fails units J * lasts i
        + (withAll lasts fails units (J.erase j) * fails i j
          + ∑ l ∈ J.erase j, withAll lasts fails units (J.erase l) * fails i l) := by
      rw [Finset.add_sum_erase J (fun l => withAll lasts fails units (J.erase l) * fails i l) hj]
      rfl
    have h2 : ∀ i' ∈ units.toFinset, withAll lasts fails ((i :: units).erase i') (J.erase j)
        = withAll lasts fails (units.erase i') (J.erase j) * lasts i
          + ∑ l ∈ J.erase j, withAll lasts fails (units.erase i') ((J.erase j).erase l) * fails i l
              := by
      intro i' hi''
      have : i ≠ i' := fun h => hi' (h ▸ hi'')
      rw [List.erase_cons_tail (by simpa using this)]
      rfl
    have h3 : ∀ l ∈ J.erase j, withAll lasts fails units (J.erase l) = ∑ i' ∈ units.toFinset,
        fails i' j * withAll lasts fails (units.erase i') ((J.erase j).erase l) := by
      intro l hl
      rw [ih hn (J.erase l) (Finset.mem_erase.2 ⟨(Finset.ne_of_mem_erase hl).symm, hj⟩),
        Finset.erase_right_comm]
    have h4 : ∑ l ∈ J.erase j, withAll lasts fails units (J.erase l) * fails i l
        = ∑ i' ∈ units.toFinset, ∑ l ∈ J.erase j,
          fails i' j * withAll lasts fails (units.erase i') ((J.erase j).erase l) * fails i l := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun l hl => by rw [h3 l hl, Finset.sum_mul]
    have h5 : ∑ i' ∈ units.toFinset, fails i' j * withAll lasts fails ((i :: units).erase i')
      (J.erase j)
        = ∑ i' ∈ units.toFinset, (fails i' j * withAll lasts fails (units.erase i') (J.erase j) *
            lasts i
          + ∑ l ∈ J.erase j,
            fails i' j * withAll lasts fails (units.erase i') ((J.erase j).erase l) * fails i l) :=
                by
      refine Finset.sum_congr rfl fun i' hi'' => ?_
      rw [h2 i' hi'', mul_add, mul_assoc, Finset.mul_sum]
      simp only [mul_assoc]
    rw [h1, h4, h5, ih hn J hj, Finset.sum_add_distrib, Finset.sum_mul]
    ring

/-- The failures after the first, counted from it. -/
noncomputable def later (sets : Finset ℕ → ℝ≥0∞) (J : Finset ℕ) : ℝ≥0∞ := sets
    (J.map ⟨Nat.succ, Nat.succ_injective⟩)

theorem later_withUnit (lasts : ℝ≥0∞) (fails : ℕ → ℝ≥0∞) (sets : Finset ℕ → ℝ≥0∞) :
    later (withUnit lasts fails sets) = withUnit lasts (fun j => fails (j + 1)) (later sets) := by
  ext J
  simp only [later, withUnit, Finset.sum_map, Finset.map_erase]
  rfl

omit [DecidableEq ι] in
theorem later_withAll (lasts : ι → ℝ≥0∞) (fails : ι → ℕ → ℝ≥0∞) (units : List ι) :
    later (withAll lasts fails units) = withAll lasts (fun i j => fails i (j + 1)) units := by
  induction units with
  | nil => ext J; simp [later, withAll, noUnits]
  | cons i units ih =>
    have : withAll lasts fails (i :: units) = withUnit (lasts i) (fails i)
      (withAll lasts fails units) := rfl
    rw [this, later_withUnit, ih]; rfl

omit [DecidableEq ι] in
theorem withAll_congr {lasts lasts' : ι → ℝ≥0∞} {fails fails' : ι → ℕ → ℝ≥0∞} (units : List ι)
    (h : ∀ i ∈ units, lasts i = lasts' i ∧ ∀ j, fails i j = fails' i j) :
    withAll lasts fails units = withAll lasts' fails' units := by
  induction units with
  | nil => rfl
  | cons i units ih =>
    have h1 := h i (by simp)
    have : withAll lasts fails (i :: units) = withUnit (lasts i) (fails i)
      (withAll lasts fails units) := rfl
    rw [this, ih fun j hj => h j (by simp [hj]), h1.1, funext h1.2]; rfl

theorem range_later (m : ℕ) : (Finset.range (m + 1)).erase 0
    = (Finset.range m).map ⟨Nat.succ, Nat.succ_injective⟩ := by
  ext j; cases j <;> simp

theorem toFinset_erase {units : List ι} (h : units.Nodup) (i : ι) :
    (units.erase i).toFinset = units.toFinset.erase i := by
  ext j; simp [h.mem_erase_iff]

/-! ### Units that share a load -/

theorem aged_succ (rate : ℕ → ℝ) (age now : ℝ) (v : ℕ → ℝ) (j : ℕ) :
    aged rate age now v (j + 1)
      = aged (fun l => rate (l + 1)) (age + rate 0 * (v 0 - now)) (v 0) (fun l => v (l + 1)) j := by
  induction j with
  | zero => rfl
  | succ j ih => rw [aged, ih]; rfl

/-- Units that share a load: of `m + k` units of which `k` are needed, at the times `v` of the
`m + 1` failures that end the group. -/
theorem dense_load (rate : ι → ℕ → ℝ) (hrate : ∀ i running, g.pace i running = rate i running.card)
    (hk : 0 < g.needs) (m : ℕ) : ∀ (v : ℕ → ℝ) (c : ℝ) (a : ι → ℝ) (units : List ι), units.Nodup →
      units.length = m + g.needs →
      g.dense (m + 1) v ⟨c, units.toFinset, a, []⟩
        = withAll (fun i => (g.units i).life (Ioi (aged (fun l => rate i (m + g.needs - l)) (a i) c
            v m)))
          (fun i j => (g.units i).density (aged (fun l => rate i (m + g.needs - l)) (a i) c v j)
            * ENNReal.ofReal (rate i (m + g.needs - j))) units (Finset.range (m + 1)) := by
  induction m with
  | zero =>
    intro v c a units hn hl
    have hcard : units.toFinset.card = g.needs := by
      rw [List.toFinset_card_of_nodup hn, hl, zero_add]
    rw [withAll_first _ _ units hn 0 _ (by simp), Group.dense]
    refine Finset.sum_congr rfl fun i hi => ?_
    have h1 : ¬ g.needs ≤ (units.toFinset.erase i).card := by
      rw [Finset.card_erase_of_mem hi, hcard]; omega
    simp only [Group.called, h1, ite_false, ite_true, hrate, hcard, Group.ages]
    have h2 : (Finset.range (0 + 1)).erase 0 = ∅ := by simp
    rw [h2, withAll_empty _ _ _ (hn.erase i), toFinset_erase hn]
    simp [Group.lasting, aged, Group.ages, hrate, hcard]
  | succ m ih =>
    intro v c a units hn hl
    have hcard : units.toFinset.card = m + 1 + g.needs := by rw [List.toFinset_card_of_nodup hn, hl]
    rw [withAll_first _ _ units hn 0 _ (by simp), Group.dense]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi' : i ∈ units := by simpa using hi
    have h1 : g.needs ≤ (units.toFinset.erase i).card := by
      rw [Finset.card_erase_of_mem hi, hcard]; omega
    simp only [Group.called, h1, ite_true]
    rw [← toFinset_erase hn,
      ih _ _ _ _ (hn.erase i) (by rw [List.length_erase_of_mem hi', hl]; omega),
      range_later]
    simp only [hrate, hcard, Group.ages]
    congr 1
    change _ = later (withAll _ _ _) _
    rw [later_withAll]
    refine congrFun (withAll_congr _ fun l _ => ?_) _
    have h3 : ∀ n, m + 1 + g.needs - (n + 1) = m + g.needs - n := fun n => by omega
    refine ⟨?_, fun j => ?_⟩
    · rw [aged_succ]; simp only [h3, Nat.sub_zero]
    · rw [aged_succ]; simp only [h3, Nat.sub_zero]

/-! ### Standby -/

/-- One unit more, whose own the first failure is not. -/
theorem withUnit_first {κ : Type*} (I : Finset κ) (k : κ → ℝ≥0∞) {sets : Finset ℕ → ℝ≥0∞}
    {each : κ → Finset ℕ → ℝ≥0∞} (lasts : ℝ≥0∞) {fails : ℕ → ℝ≥0∞} (h0 : fails 0 = 0)
    (h : ∀ J, 0 ∈ J → sets J = ∑ i ∈ I, k i * each i (J.erase 0)) (J : Finset ℕ) (hJ : 0 ∈ J) :
    withUnit lasts fails sets J = ∑ i ∈ I, k i * withUnit lasts fails (each i) (J.erase 0) := by
  have h1 : ∀ j ∈ J.erase 0, sets (J.erase j) * fails j
      = ∑ i ∈ I, k i * (each i ((J.erase 0).erase j) * fails j) := by
    intro j hj
    rw [h _ (Finset.mem_erase.2 ⟨(Finset.ne_of_mem_erase hj).symm, hJ⟩), Finset.erase_right_comm,
      Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp only [withUnit]
  rw [← Finset.add_sum_erase J _ hJ, h0, mul_zero, zero_add, Finset.sum_congr rfl h1, h J hJ,
    Finset.sum_comm, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [mul_add, Finset.mul_sum, mul_assoc]

omit [DecidableEq ι] in
/-- The first failure aside, which is some unit's own. -/
theorem withSpares_later {κ : Type*} (I : Finset κ) (k : κ → ℝ≥0∞) (m : ℕ) (v : ℕ → ℝ)
    (spares : List ι) :
    ∀ (call : ℕ) (sets : Finset ℕ → ℝ≥0∞) (each : κ → Finset ℕ → ℝ≥0∞),
      (∀ J, 0 ∈ J → sets J = ∑ i ∈ I, k i * each i (J.erase 0)) →
      g.withSpares (m + 1) v spares (call + 1) sets
        = ∑ i ∈ I, k i * g.withSpares m (fun j => v (j + 1)) spares call (later (each i)) := by
  induction spares with
  | nil =>
    intro call sets each h
    simp only [Group.withSpares, Nat.add_right_cancel_iff]
    split_ifs
    · rw [h _ (by simp), range_later]; rfl
    · simp
  | cons s spares ih =>
    intro call sets each h
    simp only [Group.withSpares, Nat.add_right_cancel_iff]
    rw [ih call sets each h]
    split_ifs with hc
    · rw [h _ (by simp), range_later]
      simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
      congr 1
      · exact Finset.sum_congr rfl fun i _ => by ring
      · exact Finset.sum_congr rfl fun i _ => by simp only [later]; ring
    · set lasts := (g.units s).life (Ioi (g.waits * v (call + 1) + (v (m + 1) - v (call + 1))))
        with hl
      set fails : ℕ → ℝ≥0∞ := fun j => if call + 1 < j then
        (g.units s).density (g.waits * v (call + 1) + (v j - v (call + 1))) else 0 with hf
      rw [ih (call + 1) (withUnit lasts fails sets) (fun i => withUnit lasts fails (each i)) ?_]
      · simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
        congr 1
        · exact Finset.sum_congr rfl fun i _ => by ring
        · refine Finset.sum_congr rfl fun i _ => ?_
          rw [later_withUnit]
          simp only [hf, Nat.add_lt_add_iff_right]
          ring
      · exact withUnit_first I k _ (by simp [hf]) h

/-- Standby: `k` units run, whatever the spares, at the times `v` of the `m + 1` failures of
which the last ends the group. -/
theorem dense_standby (hpace : ∀ i running, g.pace i running = 1) (hk : 0 < g.needs) (m : ℕ) :
    ∀ (v : ℕ → ℝ) (c : ℝ) (a : ι → ℝ) (units spares : List ι), units.Nodup → spares.Nodup →
      (∀ j ∈ spares, j ∉ units) → units.length = g.needs →
      g.dense (m + 1) v ⟨c, units.toFinset, a, spares⟩
        = g.withSpares m v spares 0
          (withAll (fun i => (g.units i).life (Ioi (a i + (v m - c))))
            (fun i j => (g.units i).density (a i + (v j - c))) units) := by
  induction m with
  | zero =>
    intro v c a units spares hn _ _ hl
    have hcard : units.toFinset.card = g.needs := by rw [List.toFinset_card_of_nodup hn, hl]
    have h1 : ∀ i ∈ units.toFinset, ¬ g.needs ≤ (units.toFinset.erase i).card := fun i hi => by
      rw [Finset.card_erase_of_mem hi, hcard]; omega
    have hages : g.ages ⟨c, units.toFinset, a, spares⟩ (v 0) = fun i => a i + (v 0 - c) :=
      funext fun i => by simp [Group.ages, hpace]
    have hw : withAll (fun i => (g.units i).life (Ioi (a i + (v 0 - c))))
            (fun i j => (g.units i).density (a i + (v j - c))) units (Finset.range (0 + 1))
        = ∑ i ∈ units.toFinset, (g.units i).density (a i + (v 0 - c)) *
          g.lasting (units.toFinset.erase i) (fun i => a i + (v 0 - c)) := by
      rw [withAll_first _ _ units hn 0 _ (by simp)]
      refine Finset.sum_congr rfl fun i _ => ?_
      have h2 : (Finset.range (0 + 1)).erase 0 = ∅ := by simp
      rw [h2, withAll_empty _ _ _ (hn.erase i), toFinset_erase hn]
      rfl
    rw [Group.dense]
    simp only [ite_true, hpace, ENNReal.ofReal_one, mul_one, hages]
    generalize withAll (fun i => (g.units i).life (Ioi (a i + (v 0 - c))))
            (fun i j => (g.units i).density (a i + (v j - c))) units = sets at hw ⊢
    have key : ∀ q : List ι, ∑ i ∈ units.toFinset, (g.units i).density (a i + (v 0 - c)) *
        g.called (g.dense 0 fun j => v (j + 1)) (g.lasting (units.toFinset.erase i) fun i => a i +
            (v 0 - c))
          (v 0) (units.toFinset.erase i) (fun i => a i + (v 0 - c)) q = g.withSpares 0 v q 0 sets
              := by
      intro q
      induction q with
      | nil =>
        simp only [Group.withSpares, ite_true, hw, Group.called]
        exact Finset.sum_congr rfl fun i hi => by rw [ite_eq_right (h1 i hi)]
      | cons s q ih =>
        simp only [Group.withSpares, ite_true, hw, Group.called, ← ih, Group.dense, mul_zero,
          add_zero]
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by simp only [Group.passed, Group.stuck]; ring
    exact key spares
  | succ m ih =>
    intro v c a units spares hn hs hd hl
    have hcard : units.toFinset.card = g.needs := by rw [List.toFinset_card_of_nodup hn, hl]
    have h1 : ∀ i ∈ units.toFinset, ¬ g.needs ≤ (units.toFinset.erase i).card := fun i hi => by
      rw [Finset.card_erase_of_mem hi, hcard]; omega
    rw [Group.dense]
    simp only [Nat.succ_ne_zero, ite_false, hpace, ENNReal.ofReal_one, mul_one]
    set lasts : ι → ℝ≥0∞ := fun i => (g.units i).life (Ioi (a i + (v (m + 1) - c))) with hlasts
    set fails : ι → ℕ → ℝ≥0∞ := fun i j => (g.units i).density (a i + (v j - c)) with hfails
    have hages : ∀ i, g.ages ⟨c, units.toFinset, a, spares⟩ (v 0) i = a i + (v 0 - c) := fun i => by
      simp [Group.ages, hpace]
    have key : ∀ q : List ι, q.Nodup → (∀ j ∈ q, j ∉ units) →
        ∑ i ∈ units.toFinset, (g.units i).density (g.ages ⟨c, units.toFinset, a, spares⟩ (v 0) i) *
          g.called (g.dense (m + 1) fun j => v (j + 1)) 0 (v 0) (units.toFinset.erase i)
            (g.ages ⟨c, units.toFinset, a, spares⟩ (v 0)) q
          = g.withSpares (m + 1) v q 0 (withAll lasts fails units) := by
      intro q
      induction q with
      | nil =>
        intro _ _
        simp only [Group.withSpares, Group.called]
        rw [ite_eq_right (by omega)]
        exact Finset.sum_eq_zero fun i hi => by rw [ite_eq_right (h1 i hi), mul_zero]
      | cons s q ihq =>
        intro hq hd
        obtain ⟨hsq, hq'⟩ := List.nodup_cons.1 hq
        have hsu : s ∉ units := hd s (by simp)
        simp only [Group.withSpares, Group.called, ← ihq hq' fun j hj => hd j (by simp [hj])]
        rw [ite_eq_right (by omega)]
        set spare := withUnit ((g.units s).life (Ioi (g.waits * v 0 + (v (m + 1) - v 0))))
          (fun j => if 0 < j then (g.units s).density (g.waits * v 0 + (v j - v 0)) else 0) with
              hspare
        rw [withSpares_later g units.toFinset (fun i => fails i 0) m v q 0 _
          (fun i => spare (withAll lasts fails (units.erase i))) ?_]
        · rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun i hi => ?_
          have hi' : i ∈ units := by simpa using hi
          have hsi : s ∉ units.erase i := fun h => hsu (List.mem_of_mem_erase h)
          have hset : insert s (units.toFinset.erase i) = (s :: units.erase i).toFinset := by
            rw [List.toFinset_cons, toFinset_erase hn]
          rw [hset, ih _ _ _ (s :: units.erase i) q (List.nodup_cons.2 ⟨hsi, hn.erase i⟩) hq' ?_ ?_]
          · have h3 : withAll (fun i' => (g.units i').life
              (Ioi (update (g.ages ⟨c, units.toFinset, a, spares⟩
                  (v 0)) s (g.waits * v 0) i' + (v (m + 1) - v 0))))
                (fun i' j => (g.units i').density (update
                    (g.ages ⟨c, units.toFinset, a, spares⟩ (v 0)) s
                  (g.waits * v 0) i' + (v (j + 1) - v 0))) (s :: units.erase i)
                = later (spare (withAll lasts fails (units.erase i))) := by
              have h4 : ∀ l ∈ units.erase i, l ≠ s := fun l hl h => hsi (h ▸ hl)
              rw [hspare, later_withUnit, later_withAll]
              simp only [withAll, List.foldr_cons, update_self, Nat.succ_pos, ite_true]
              congr 1
              refine withAll_congr _ fun l hl => ?_
              rw [update_of_ne (h4 l hl), hages]
              refine ⟨?_, fun j => ?_⟩
              · simp only [hlasts]; congr 2; ring
              · simp only [hfails]; congr 1; ring
            rw [h3, hages]
            simp only [Group.passed, hfails, mul_zero, add_zero]
            ring
          · intro j hj h
            rcases List.mem_cons.1 h with rfl | h
            · exact hsq hj
            · exact hd j (by simp [hj]) (List.mem_of_mem_erase h)
          · rw [List.length_cons, List.length_erase_of_mem hi', hl]; omega
        · exact withUnit_first _ _ _ (by simp) (withAll_first lasts fails units hn 0)
    exact key spares hs hd

/-! ### The two theorems -/

/-- **Units that share a load.** `m + needs` units start together, and each ages at a `rate` that
goes by how many run. The group ends at its failure `m`, counted from 0. On average `φ` of when it
does, as it is drawn, is the integral over the times `v` of the failures, one after another, of `φ`
of the last times a sum taken a unit at a time: each unit lasts beyond the last failure, or fails at
one of them, at the age that it has then come to. -/
theorem shared_load [Fintype ι] {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ) (rate : ι → ℕ → ℝ)
    (hrate : ∀ i running, g.pace i running = rate i running.card) (hk : 0 < g.needs) (m : ℕ)
    (units : List ι) (hn : units.Nodup) (hl : units.length = m + g.needs) :
    ∫⁻ x, g.drawn φ x (m + 1) ⟨0, units.toFinset, fun _ => 0, []⟩
        ∂Measure.pi (fun i => (g.units i).draw)
      = times (m + 1) 0 fun v => φ (v m) *
        let age i := aged (fun l => rate i (m + g.needs - l)) 0 0 v
        withAll (fun i => (g.units i).life (Ioi (age i m)))
          (fun i j => (g.units i).density (age i j) * ENNReal.ofReal (rate i (m + g.needs - j)))
          units (Finset.range (m + 1)) := by
  rw [mean_drawn g hφ _ _ _ (by simp) (by simp), mean_times g hφ]
  simp only [dense_load g rate hrate hk m _ _ _ units hn hl]

/-- **Standby.** `needs` units start, and each failure calls on the next of the `spares`. On average
`φ` of when the group ends, if that is at its failure `m` (counted from 0), as it is drawn, is the
integral over the times `v` of the failures of `φ` of the last times a sum taken a unit at a time:
over the units that start, and then over the spares, each of which is passed over or answers a call
and then lasts or fails. -/
theorem standby [Fintype ι] {φ : ℝ → ℝ≥0∞} (hφ : Measurable φ)
    (hpace : ∀ i running, g.pace i running = 1) (hk : 0 < g.needs) (m : ℕ) (units spares : List ι)
    (hn : units.Nodup) (hs : spares.Nodup) (hd : ∀ j ∈ spares, j ∉ units)
    (hl : units.length = g.needs) :
    ∫⁻ x, g.drawn φ x (m + 1) ⟨0, units.toFinset, fun _ => 0, spares⟩
        ∂Measure.pi (fun i => (g.units i).draw)
      = times (m + 1) 0 fun v => φ (v m) * g.withSpares m v spares 0
          (withAll (fun i => (g.units i).life (Ioi (v m))) (fun i j => (g.units i).density (v j))
            units) := by
  rw [mean_drawn g hφ _ _ _ hs (by simpa using hd), mean_times g hφ]
  simp only [dense_standby g hpace hk m _ _ _ units spares hn hs hd hl, sub_zero, zero_add]

end Repyability.ByFailures
