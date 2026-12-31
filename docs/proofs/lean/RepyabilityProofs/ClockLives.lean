import Mathlib

/-!
# A life that depends on when the unit is put in

One unit runs at a time. When it fails it is repaired, and then a new one goes in. How long a unit
lasts depends on when it goes in, because the load it runs under changes with the clock.

`fails s u` is when a unit put in at `s` fails, where `u : υ` is whatever chance decides about it.
Each unit has a `u` of its own and a repair of its own, independent of the others'.

This file proves the equations that the expected number of failures and the chance of being in
repair are worked out from. Times are real numbers: a unit that never fails is one that fails past
any time that is asked about.
-/

namespace Repyability.Clock

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

variable {υ : Type*}

/-- When each unit is put in: the first at 0, and each later one when the repair of the one before
it is over. Unit `n` has the chance `(x n).1`, and the repair that follows it takes `(x n).2`. -/
def putIn (fails : ℝ → υ → ℝ) (x : ℕ → υ × ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => fails (putIn fails x n) (x n).1 + (x n).2

/-- When unit `n` fails. -/
def failure (fails : ℝ → υ → ℝ) (x : ℕ → υ × ℝ) (n : ℕ) : ℝ := fails (putIn fails x n) (x n).1

/-- How many units have failed by `t`. -/
noncomputable def failuresBy (fails : ℝ → υ → ℝ) (t : ℝ) (x : ℕ → υ × ℝ) : ℝ≥0∞ :=
  ∑' n, if failure fails x n ≤ t then 1 else 0

/-- How many units have been put in by `t`, not counting the first. -/
noncomputable def putInBy (fails : ℝ → υ → ℝ) (t : ℝ) (x : ℕ → υ × ℝ) : ℝ≥0∞ :=
  ∑' n, if putIn fails x (n + 1) ≤ t then 1 else 0

/-- How many units have failed by `t` whose repair is not over: 1 if a repair is under way at `t`,
and otherwise 0. -/
noncomputable def inRepair (fails : ℝ → υ → ℝ) (t : ℝ) (x : ℕ → υ × ℝ) : ℝ≥0∞ :=
  ∑' n, if failure fails x n ≤ t ∧ t < putIn fails x (n + 1) then 1 else 0

variable [MeasurableSpace υ] {Ω : Type*} [MeasurableSpace Ω]

/-- The chance that a unit put in at `s` has failed by `t`. -/
noncomputable def failedBy (fails : ℝ → υ → ℝ) (life : Measure υ) (s t : ℝ) : ℝ≥0∞ :=
  life {u | fails s u ≤ t}

/-- The units put in after the first, as a measure: how many are expected in any span of time. -/
noncomputable def expectedPutIn (fails : ℝ → υ → ℝ) (P : Measure Ω) (X : ℕ → Ω → υ × ℝ) :
    Measure ℝ :=
  .sum fun n => P.map fun ω => putIn fails (X · ω) (n + 1)

/-- The failures, in the same way. -/
noncomputable def expectedFailures (fails : ℝ → υ → ℝ) (P : Measure Ω) (X : ℕ → Ω → υ × ℝ) :
    Measure ℝ :=
  .sum fun n => P.map fun ω => failure fails (X · ω) n

/-! ### What is needed on the way -/

variable {fails : ℝ → υ → ℝ}

theorem measurable_putIn (hf : Measurable fun p : ℝ × υ => fails p.1 p.2) (n : ℕ) :
    Measurable fun x : ℕ → υ × ℝ => putIn fails x n := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have hx : Measurable fun x : ℕ → υ × ℝ => x n := measurable_pi_apply n
    exact (hf.comp (ih.prodMk hx.fst)).add hx.snd

omit [MeasurableSpace υ] in
/-- When unit `n` is put in rests on the units before it alone. -/
theorem putIn_congr {x y : ℕ → υ × ℝ} : ∀ {n : ℕ}, (∀ i < n, x i = y i) →
    putIn fails x n = putIn fails y n
  | 0, _ => rfl
  | n + 1, h => by
    have := putIn_congr (n := n) fun i hi => h i (by omega)
    simp only [putIn, this, h n (by omega)]

theorem measurable_failedBy (hf : Measurable fun p : ℝ × υ => fails p.1 p.2) (life : Measure υ)
    [SFinite life] (t : ℝ) : Measurable fun s => failedBy fails life s t :=
  measurable_measure_prodMk_left (hf measurableSet_Iic)

variable {P : Measure Ω} [IsProbabilityMeasure P] {X : ℕ → Ω → υ × ℝ} {life : Measure υ}
  {repair : Measure ℝ} [IsProbabilityMeasure life] [IsProbabilityMeasure repair]

/-- What unit `n` does is independent of all that went before, and of when it is put in. -/
theorem mean_of_next (hf : Measurable fun p : ℝ × υ => fails p.1 p.2) (hX : ∀ n, Measurable (X n))
    (hi : iIndepFun X P) (hl : ∀ n, P.map (X n) = life.prod repair) (n : ℕ)
    {h : (range n → υ × ℝ) × ℝ × υ × ℝ → ℝ≥0∞} (hh : Measurable h) :
    ∫⁻ ω, h (fun i => X i ω, putIn fails (X · ω) n, X n ω) ∂P =
      ∫⁻ ω, ∫⁻ x, h (fun i => X i ω, putIn fails (X · ω) n, x) ∂life.prod repair ∂P := by
  have : Nonempty (υ × ℝ) := nonempty_of_isProbabilityMeasure (life.prod repair)
  -- When it is put in, as a function of the units before it.
  let all (z : range n → υ × ℝ) (i : ℕ) : υ × ℝ :=
    if hi : i ∈ range n then z ⟨i, hi⟩ else Classical.arbitrary _
  have hall : Measurable all := Measurable.of_eval fun i => by
    by_cases hi : i ∈ range n
    · simp only [all, dite_eq_left hi]
      exact measurable_pi_apply _
    · simp only [all, dite_eq_right hi]
      exact measurable_const
  let past (ω : Ω) (i : range n) := X i ω
  have hp : Measurable past := Measurable.of_eval fun i => hX i
  have at_ : ∀ ω, putIn fails (X · ω) n = putIn fails (all (past ω)) n := fun ω =>
    putIn_congr fun i hi => by simp [all, past, hi]
  have hg : Measurable fun p : (range n → υ × ℝ) × υ × ℝ =>
      h (p.1, putIn fails (all p.1) n, p.2) :=
    hh.comp (measurable_fst.prodMk
      ((((measurable_putIn hf n).comp hall).comp measurable_fst).prodMk measurable_snd))
  have apart : IndepFun past (X n) P :=
    (hi.indepFun_finset (range n) {n} (by simp) hX).comp measurable_id
      (measurable_pi_apply (⟨n, by simp⟩ : ({n} : Finset ℕ)))
  have joint : P.map (fun ω => (past ω, X n ω)) = (P.map past).prod (life.prod repair) := by
    rw [(indepFun_iff_map_prod_eq_prod_map_map hp.aemeasurable (hX n).aemeasurable).1 apart, hl]
  have : IsProbabilityMeasure (P.map past) := (Measure.isProbabilityMeasure_map_iff hp.aemeasurable).2 ‹_›
  calc ∫⁻ ω, h (past ω, putIn fails (X · ω) n, X n ω) ∂P
      = ∫⁻ p, h (p.1, putIn fails (all p.1) n, p.2) ∂P.map fun ω => (past ω, X n ω) := by
        rw [lintegral_map hg (hp.prodMk (hX n))]
        simp only [at_]
    _ = ∫⁻ ω, ∫⁻ x, h (past ω, putIn fails (X · ω) n, x) ∂life.prod repair ∂P := by
        rw [joint, lintegral_prod _ hg.aemeasurable, lintegral_map hg.lintegral_prod_right' hp]
        simp only [at_]

/-- What happens to unit `n`, put in at the time that its distribution says. -/
theorem mean_at (hf : Measurable fun p : ℝ × υ => fails p.1 p.2) (hX : ∀ n, Measurable (X n))
    (hi : iIndepFun X P) (hl : ∀ n, P.map (X n) = life.prod repair) (n : ℕ)
    {h : ℝ × υ × ℝ → ℝ≥0∞} (hh : Measurable h) :
    ∫⁻ ω, h (putIn fails (X · ω) n, X n ω) ∂P =
      ∫⁻ ω, ∫⁻ x, h (putIn fails (X · ω) n, x) ∂life.prod repair ∂P :=
  mean_of_next hf hX hi hl n (h := fun p => h p.2) (hh.comp measurable_snd)

omit [IsProbabilityMeasure P] in
/-- How many of a list of times are expected by `t`. -/
theorem mean_count {T : ℕ → Ω → ℝ} (hT : ∀ n, Measurable (T n)) (t : ℝ) :
    ∫⁻ ω, ∑' n, (if T n ω ≤ t then (1 : ℝ≥0∞) else 0) ∂P =
      Measure.sum (fun n => P.map (T n)) (Set.Iic t) := by
  rw [lintegral_tsum fun n => (Measurable.ite (measurableSet_le (hT n) measurable_const)
    measurable_const measurable_const).aemeasurable, Measure.sum_apply _ measurableSet_Iic]
  refine tsum_congr fun n => ?_
  rw [Measure.map_apply (hT n) measurableSet_Iic, ← lintegral_indicator_one (hT n measurableSet_Iic)]
  exact lintegral_congr fun ω => by simp [Set.indicator]

omit [IsProbabilityMeasure P] in
theorem expectedFailures_Iic (hf : Measurable fun p : ℝ × υ => fails p.1 p.2)
    (hX : ∀ n, Measurable (X n)) (t : ℝ) :
    expectedFailures fails P X (Set.Iic t) = ∫⁻ ω, failuresBy fails t (X · ω) ∂P :=
  (mean_count (fun n => hf.comp (((measurable_putIn hf n).comp (Measurable.of_eval hX)).prodMk
    (hX n).fst)) t).symm

/-! ### The results -/

/-- When the next unit is put in depends on the past through when this one was, and on nothing else.
Whatever is known of the units before it (`past`), the chance that the next goes in within `A` is
that of one unit put in at that time. -/
theorem next_depends_on_last (hf : Measurable fun p : ℝ × υ => fails p.1 p.2)
    (hX : ∀ n, Measurable (X n)) (hi : iIndepFun X P) (hl : ∀ n, P.map (X n) = life.prod repair)
    (n : ℕ) {past : Set (range n → υ × ℝ)} (hpast : MeasurableSet past) {A : Set ℝ}
    (hA : MeasurableSet A) :
    P {ω | (fun i : range n => X i ω) ∈ past ∧ putIn fails (X · ω) (n + 1) ∈ A} =
      ∫⁻ ω in {ω | (fun i : range n => X i ω) ∈ past},
        (life.prod repair) {x | fails (putIn fails (X · ω) n) x.1 + x.2 ∈ A} ∂P := by
  have hp : MeasurableSet {ω | (fun i : range n => X i ω) ∈ past} :=
    (Measurable.of_eval fun i : range n => hX i) hpast
  have hnext : Measurable fun p : (range n → υ × ℝ) × ℝ × υ × ℝ =>
      fails p.2.1 p.2.2.1 + p.2.2.2 := by fun_prop
  have hput : Measurable fun ω => putIn fails (X · ω) (n + 1) :=
    (measurable_putIn hf (n + 1)).comp (Measurable.of_eval hX)
  have key := mean_of_next (X := X) hf hX hi hl n
    (h := (Prod.fst ⁻¹' past ∩ {p | fails p.2.1 p.2.2.1 + p.2.2.2 ∈ A}).indicator 1)
    (measurable_one.indicator ((measurable_fst hpast).inter (hnext hA)))
  refine (lintegral_indicator_one (hp.inter (hput hA))).symm.trans ?_
  rw [← lintegral_indicator hp]
  refine Eq.trans ?_ (key.trans (lintegral_congr fun ω => ?_))
  · exact lintegral_congr fun ω => rfl
  · by_cases h : (fun i : range n => X i ω) ∈ past
    · have hs : MeasurableSet {x : υ × ℝ | fails (putIn fails (X · ω) n) x.1 + x.2 ∈ A} :=
        (hnext.comp (measurable_const (a := fun i : range n => X i ω) |>.prodMk
          (measurable_const (a := putIn fails (X · ω) n) |>.prodMk measurable_id))) hA
      rw [Set.indicator_of_mem (by exact h), ← lintegral_indicator_one hs]
      refine lintegral_congr fun x => ?_
      simp only [Set.indicator]
      congr 1
      exact propext (and_iff_right h)
    · simp [Set.indicator, h]

/-- **The failures.** The expected number by `t` is the chance that the first unit has failed, and
for each unit put in after it, at `s`, the chance that one put in at `s` has. -/
theorem expected_failures (hf : Measurable fun p : ℝ × υ => fails p.1 p.2)
    (hX : ∀ n, Measurable (X n)) (hi : iIndepFun X P) (hl : ∀ n, P.map (X n) = life.prod repair)
    (t : ℝ) :
    ∫⁻ ω, failuresBy fails t (X · ω) ∂P =
      failedBy fails life 0 t + ∫⁻ s, failedBy fails life s t ∂expectedPutIn fails P X := by
  have hall : Measurable fun ω => (X · ω) := Measurable.of_eval hX
  have hby : Measurable fun p : ℝ × υ × ℝ => if fails p.1 p.2.1 ≤ t then (1 : ℝ≥0∞) else 0 :=
    Measurable.ite (measurableSet_le (by fun_prop) measurable_const) measurable_const
      measurable_const
  have each (n : ℕ) : ∫⁻ ω, (if failure fails (X · ω) n ≤ t then (1 : ℝ≥0∞) else 0) ∂P =
      ∫⁻ ω, failedBy fails life (putIn fails (X · ω) n) t ∂P := by
    refine (mean_at hf hX hi hl n hby).trans (lintegral_congr fun ω => ?_)
    have hs : MeasurableSet {u | fails (putIn fails (X · ω) n) u ≤ t} :=
      measurableSet_le (by fun_prop) measurable_const
    refine (lintegral_prod _ ?_).trans ?_
    · exact (hby.comp measurable_prodMk_left).aemeasurable
    rw [failedBy, ← lintegral_indicator_one hs]
    refine lintegral_congr fun u => ?_
    by_cases h : fails (putIn fails (X · ω) n) u ≤ t <;> simp [Set.indicator, h]
  unfold failuresBy expectedPutIn
  rw [lintegral_tsum fun n => ?_, tsum_congr each, tsum_eq_zero_add' CompleteLattice.summable,
    lintegral_sum_measure]
  · congr 1
    · simp [putIn]
    · exact tsum_congr fun n => (lintegral_map (measurable_failedBy hf life t)
        ((measurable_putIn hf (n + 1)).comp hall)).symm
  · exact (hby.comp (((measurable_putIn hf n).comp hall).prodMk (hX n))).aemeasurable

/-- **The repairs.** The chance of being in repair at `t` is, for each failure by then, at `v`, the
chance that a repair takes longer than `t - v`. -/
theorem expected_in_repair (hf : Measurable fun p : ℝ × υ => fails p.1 p.2)
    (hX : ∀ n, Measurable (X n)) (hi : iIndepFun X P) (hl : ∀ n, P.map (X n) = life.prod repair)
    (t : ℝ) :
    ∫⁻ ω, inRepair fails t (X · ω) ∂P =
      ∫⁻ v in Set.Iic t, repair (Set.Ioi (t - v)) ∂expectedFailures fails P X := by
  have hall : Measurable fun ω => (X · ω) := Measurable.of_eval hX
  have hput (n : ℕ) := (measurable_putIn hf n).comp hall
  have hfail (n : ℕ) : Measurable fun ω => failure fails (X · ω) n :=
    hf.comp ((hput n).prodMk (hX n).fst)
  have hat : Measurable fun p : ℝ × υ × ℝ => fails p.1 p.2.1 := by fun_prop
  have hgo : Measurable fun p : ℝ × υ × ℝ =>
      if fails p.1 p.2.1 ≤ t ∧ t < fails p.1 p.2.1 + p.2.2 then (1 : ℝ≥0∞) else 0 :=
    Measurable.ite ((measurableSet_le hat measurable_const).inter
      (measurableSet_lt measurable_const (hat.add measurable_snd.snd))) measurable_const
      measurable_const
  have hlong : MeasurableSet {p : ℝ × ℝ | t - p.1 < p.2} :=
    measurableSet_lt (measurable_const.sub measurable_fst) measurable_snd
  have hover : Measurable fun v => repair (Set.Ioi (t - v)) := measurable_measure_prodMk_left hlong
  have hlate : Measurable fun p : ℝ × υ × ℝ =>
      (Set.Iic t).indicator (fun v => repair (Set.Ioi (t - v))) (fails p.1 p.2.1) :=
    (hover.indicator measurableSet_Iic).comp hat
  have each (n : ℕ) : ∫⁻ ω, (if failure fails (X · ω) n ≤ t ∧ t < putIn fails (X · ω) (n + 1)
      then (1 : ℝ≥0∞) else 0) ∂P =
      ∫⁻ v in Set.Iic t, repair (Set.Ioi (t - v)) ∂P.map fun ω => failure fails (X · ω) n := by
    rw [← lintegral_indicator measurableSet_Iic,
      lintegral_map (hover.indicator measurableSet_Iic) (hfail n)]
    refine (mean_at hf hX hi hl n hgo).trans (Eq.trans (lintegral_congr fun ω => ?_)
      (mean_at hf hX hi hl n hlate).symm)
    refine (lintegral_prod _ ?_).trans (Eq.trans (lintegral_congr fun u => ?_)
      (lintegral_prod _ ?_).symm)
    · exact (hgo.comp measurable_prodMk_left).aemeasurable
    rotate_left
    · exact (hlate.comp measurable_prodMk_left).aemeasurable
    by_cases h : fails (putIn fails (X · ω) n) u ≤ t
    · simp only [h, true_and, Set.indicator, Set.mem_Iic, ite_true, lintegral_const, measure_univ,
        mul_one]
      rw [← lintegral_indicator_one measurableSet_Ioi]
      exact lintegral_congr fun r => by simp [Set.indicator, sub_lt_iff_lt_add']
    · simp [h, Set.indicator]
  unfold inRepair expectedFailures
  rw [lintegral_tsum fun n => ?_, tsum_congr each, Measure.restrict_sum _ measurableSet_Iic,
    lintegral_sum_measure]
  exact (hgo.comp ((hput n).prodMk (hX n))).aemeasurable

omit [IsProbabilityMeasure P] [IsProbabilityMeasure life] [IsProbabilityMeasure repair] in
/-- **The units put in.** Each failure by `t` is still being repaired, or the repair is over and the
next unit is in. -/
theorem failures_are_repairs (hr : ∀ᵐ r ∂repair, 0 ≤ r)
    (hf : Measurable fun p : ℝ × υ => fails p.1 p.2) (hX : ∀ n, Measurable (X n))
    (hl : ∀ n, P.map (X n) = life.prod repair) (t : ℝ) :
    ∫⁻ ω, failuresBy fails t (X · ω) ∂P =
      expectedPutIn fails P X (Set.Iic t) + ∫⁻ ω, inRepair fails t (X · ω) ∂P := by
  have hall : Measurable fun ω => (X · ω) := Measurable.of_eval hX
  have hput (n : ℕ) : Measurable fun ω => putIn fails (X · ω) (n + 1) :=
    (measurable_putIn hf (n + 1)).comp hall
  have hby (n : ℕ) : Measurable fun ω => if putIn fails (X · ω) (n + 1) ≤ t then (1 : ℝ≥0∞) else 0 :=
    Measurable.ite (measurableSet_le (hput n) measurable_const) measurable_const measurable_const
  have hin : ∫⁻ ω, putInBy fails t (X · ω) ∂P = expectedPutIn fails P X (Set.Iic t) :=
    mean_count hput t
  have hnot : ∀ᵐ ω ∂P, ∀ n, 0 ≤ (X n ω).2 := ae_all_iff.2 fun n => by
    have : ∀ᵐ x ∂life.prod repair, 0 ≤ x.2 := Measure.quasiMeasurePreserving_snd.ae hr
    rw [← hl n] at this
    exact ae_of_ae_map (hX n).aemeasurable this
  have hone : Measurable fun ω => putInBy fails t (X · ω) := Measurable.tsum hby
  rw [← hin, ← lintegral_add_left hone]
  refine lintegral_congr_ae (hnot.mono fun ω h => ?_)
  simp only [failuresBy, putInBy, inRepair]
  rw [← tsum_add]
  refine tsum_congr fun n => ?_
  have : failure fails (X · ω) n ≤ putIn fails (X · ω) (n + 1) :=
    le_add_of_nonneg_right (h n)
  by_cases h₁ : putIn fails (X · ω) (n + 1) ≤ t
  · simp [h₁, this.trans h₁, not_lt.2 h₁]
  · simp [h₁, not_le.1 h₁]

end Repyability.Clock
