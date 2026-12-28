import Mathlib

/-!
# Maintenance that restores a unit only partly

A unit is maintained each time that it has worked `I` hours. A task does not make it new: it takes
it back to some *virtual age*, and what is left of its life then is what is left to a unit of that
age. A failure ends its life: the next is a new unit.

How old a unit is after its tasks looks as if it depended on chance. It does not: a unit that has
come through `n` tasks has worked exactly `I` hours before each. So its life falls into phases, one
after another, each from an age known beforehand, and the chance that it lasts is a product.

The first part says what the unit does, drawn as the simulation draws it, and is the one to compare
with the guide. The package works out a unit's values from `works_chance`, `comes_chance` and
`mean_hours` in the long run, and from `first_failure` over time.
-/

namespace Repyability.Partial

open MeasureTheory ProbabilityTheory Set Filter Finset
open scoped ENNReal Topology

/-! ### What the unit does -/

/-- The chance that a new unit works for more than `a` hours. -/
noncomputable def reliability (life : Measure ℝ) (a : ℝ) : ℝ := life.real (Ioi a)

/-- How much longer a unit of virtual age `v` works, for a draw `u` between 0 and 1: the time after
which the share `u` of the units that reach the age `v` still work. -/
noncomputable def left (life : Measure ℝ) (v u : ℝ) : ℝ :=
  sInf {x | 0 ≤ x ∧ reliability life (v + x) ≤ u * reliability life v}

/-- The draws: any number of them, independent, each uniform between 0 and 1. -/
noncomputable def draws : Measure (ℕ → ℝ) :=
  Measure.infinitePi fun _ => volume.restrict (Ioo (0 : ℝ) 1)

/-- A unit in service: its virtual age when it was last put back, and how many tasks it has had
since it was new. -/
structure Unit where
  age : ℝ
  tasks : ℕ

/-- A new unit. -/
def Unit.new : Unit := ⟨0, 0⟩

/-- What a task does to a unit that has worked `x` hours since it was last put back. By the rule
`restore` its age `v` becomes `restore v x`; but the `every`-th task replaces it (`0`: none does). -/
def Unit.maintained (restore : ℝ → ℝ → ℝ) (every : ℕ) (x : ℝ) (unit : Unit) : Unit :=
  if unit.tasks + 1 = every then Unit.new else ⟨restore unit.age x, unit.tasks + 1⟩

variable (life : Measure ℝ) (restore : ℝ → ℝ → ℝ) (every : ℕ) (I : ℝ)

/-- Whether the unit comes through `n` more tasks and then works for more than `x` hours. In each
phase what is left of its life is drawn anew, for the age it then has. It comes to the next task if
that is more than `I`. (A failure at the instant of a task comes first.) -/
def Works : ℕ → Unit → (ℕ → ℝ) → ℝ → Prop
  | 0, unit, u, x => x < left life unit.age (u 0)
  | n + 1, unit, u, x => I < left life unit.age (u 0) ∧
      Works n (unit.maintained restore every I) (fun i => u (i + 1)) x

/-- Whether the unit fails after just `n` more tasks and by the time `t`, where the tasks take the
times `d`: each phase starts once the task before it is over. -/
def Fails : ℕ → Unit → (ℕ → ℝ) → (ℕ → ℝ) → ℝ → Prop
  | 0, unit, u, _, t => left life unit.age (u 0) ≤ min t I
  | n + 1, unit, u, d, t => I < left life unit.age (u 0) ∧
      Fails n (unit.maintained restore every I) (fun i => u (i + 1)) (fun i => d (i + 1))
        (t - I - d 0)

/-- How many hours a new unit works in its phase after `n` tasks: none, if it does not come to it. -/
noncomputable def hours (n : ℕ) (u : ℕ → ℝ) : ℝ≥0∞ :=
  ∫⁻ x in Ico 0 I, {x | Works life restore every I n Unit.new u x}.indicator 1 x

/-! ### Its virtual ages -/

/-- The virtual age after `n` tasks and no failure. -/
def virtualAge (n : ℕ) : ℝ := ((Unit.maintained restore every I)^[n] Unit.new).age

/-- The chance that a new unit comes through `n` tasks. -/
noncomputable def reaches (n : ℕ) : ℝ :=
  ∏ j ∈ range n, reliability life (virtualAge restore every I j + I)
    / reliability life (virtualAge restore every I j)

/-- Kijima's first rule: a share `q` of what the unit has worked since the last stays. -/
def kijima1 (q v x : ℝ) : ℝ := v + q * x

/-- Kijima's second rule: a share `q` of its whole age stays. -/
def kijima2 (q v x : ℝ) : ℝ := q * (v + x)

theorem kijima1_ages (q : ℝ) (n : ℕ) : virtualAge (kijima1 q) 0 I n = n * (q * I) := by
  have : (Unit.maintained (kijima1 q) 0 I)^[n] Unit.new = ⟨n * (q * I), n⟩ := by
    induction n with
    | zero => simp [Unit.new]
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      simp [Unit.maintained, kijima1]; ring
  rw [virtualAge, this]

theorem kijima2_ages (q : ℝ) (n : ℕ) :
    virtualAge (kijima2 q) 0 I n = (∑ j ∈ range n, q ^ (j + 1)) * I := by
  have : (Unit.maintained (kijima2 q) 0 I)^[n] Unit.new
      = ⟨(∑ j ∈ range n, q ^ (j + 1)) * I, n⟩ := by
    induction n with
    | zero => simp [Unit.new]
    | succ n ih =>
      rw [Function.iterate_succ_apply', ih]
      simp only [Unit.maintained, kijima2, Nat.add_eq_zero_iff, one_ne_zero, and_false, ite_false,
        Unit.mk.injEq, and_true]
      rw [sum_range_succ', ← add_one_mul, ← mul_assoc, mul_add, mul_sum]
      simp [pow_succ']
  rw [virtualAge, this]

theorem restoredTo_ages (a : ℝ) (n : ℕ) : virtualAge (fun _ _ => a) 0 I (n + 1) = a := by
  rw [virtualAge, Function.iterate_succ_apply']
  simp [Unit.maintained]

/-- With each `every`-th task a replacement, the ages repeat. -/
theorem virtualAge_mod {every : ℕ} (h : 0 < every) (n : ℕ) :
    virtualAge restore every I n = virtualAge restore 0 I (n % every) := by
  have before : ∀ n < every, (Unit.maintained restore every I)^[n] Unit.new
      = (Unit.maintained restore 0 I)^[n] Unit.new ∧
        ((Unit.maintained restore 0 I)^[n] Unit.new).tasks = n := by
    intro n
    induction n with
    | zero => simp [Unit.new]
    | succ n ih =>
      intro hn
      obtain ⟨same, count⟩ := ih (by omega)
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply', same]
      simp [Unit.maintained, count, hn.ne]
  have again : (Unit.maintained restore every I)^[every] Unit.new = Unit.new := by
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero h.ne'
    obtain ⟨same, count⟩ := before m (by omega)
    rw [Function.iterate_succ_apply', same]
    simp [Unit.maintained, count]
  have : (Unit.maintained restore every I)^[n] Unit.new
      = (Unit.maintained restore every I)^[n % every] Unit.new := by
    conv_lhs => rw [← Nat.mod_add_div n every, Function.iterate_add_apply, Function.iterate_mul]
    rw [Function.iterate_fixed again]
  rw [virtualAge, virtualAge, this, (before _ (Nat.mod_lt n h)).1]

/-! ### What is left of a life -/

variable {life}

theorem reliability_nonneg (a : ℝ) : 0 ≤ reliability life a := measureReal_nonneg

variable [IsProbabilityMeasure life]

theorem reliability_eq (a : ℝ) : reliability life a = 1 - cdf life a := by
  rw [reliability, cdf_eq_real, ← compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic]

theorem reliability_anti : Antitone (reliability life) := fun a b h => by
  rw [reliability_eq, reliability_eq]
  linarith [monotone_cdf life h]

theorem lt_left_iff {v u x : ℝ} (hu : 0 < u) (hx : 0 ≤ x) :
    x < left life v u ↔ u * reliability life v < reliability life (v + x) := by
  have below : BddBelow {x | 0 ≤ x ∧ reliability life (v + x) ≤ u * reliability life v} :=
    ⟨0, fun _ h => h.1⟩
  constructor
  · intro h
    by_contra hc
    exact absurd (csInf_le below ⟨hx, not_lt.1 hc⟩) (not_le.2 h)
  · intro h
    have hv : 0 < reliability life v := by
      refine (reliability_nonneg v).lt_of_ne fun h0 => ?_
      have := reliability_anti (life := life) (show v ≤ v + x by linarith)
      rw [← h0] at h this
      linarith
    -- Some units always fail in the end.
    have ends : Tendsto (fun y => reliability life (v + y)) atTop (𝓝 0) := by
      have := (tendsto_cdf_atTop life).const_sub 1
      simp only [sub_self] at this
      simp only [reliability_eq]
      exact this.comp (tendsto_atTop_add_const_left _ v tendsto_id)
    obtain ⟨y, hy, hy0⟩ :=
      ((ends.eventually (gt_mem_nhds (mul_pos hu hv))).and (eventually_ge_atTop 0)).exists
    -- And a little after `x` as many still work, but for as few as may be.
    have right : ContinuousWithinAt (reliability life) (Ioi (v + x)) (v + x) := by
      have := ((cdf life).right_continuous (v + x)).mono Ioi_subset_Ici_self
      rw [funext fun a => reliability_eq (life := life) a]
      exact this.const_sub 1
    obtain ⟨z, hz, hxz⟩ :=
      ((right.eventually (lt_mem_nhds h)).and self_mem_nhdsWithin).exists
    have hxz : v + x < z := hxz
    refine (show x < z - v by linarith).trans_le (le_csInf ⟨y, hy0, hy.le⟩ ?_)
    rintro w ⟨_, hw⟩
    by_contra hc
    have := reliability_anti (life := life) (show v + w ≤ z by linarith)
    linarith

omit [IsProbabilityMeasure life] in
theorem left_nonneg (v u : ℝ) : 0 ≤ left life v u := Real.sInf_nonneg fun _ h => h.1

theorem measurable_left (v : ℝ) : Measurable (left life v) := by
  refine measurable_of_Ioi fun x => ?_
  by_cases hx : 0 ≤ x
  · have : left life v ⁻¹' Ioi x
        = (left life v ⁻¹' Ioi x ∩ {0}) ∪
          (Ioi 0 ∩ {u | u * reliability life v < reliability life (v + x)}) := by
      ext u
      rcases lt_trichotomy u 0 with hu | rfl | hu
      · have : left life v u = 0 := by
          rcases (reliability_nonneg (life := life) v).eq_or_lt with h0 | h0
          · refine le_antisymm (csInf_le ⟨0, fun _ h => h.1⟩ ⟨le_rfl, ?_⟩) (left_nonneg v u)
            simp [← h0]
          · rw [left, show {x | 0 ≤ x ∧ reliability life (v + x) ≤ u * reliability life v} = ∅ from
              eq_empty_of_forall_notMem fun y hy => by
                linarith [hy.2, reliability_nonneg (life := life) (v + y),
                  mul_neg_of_neg_of_pos hu h0], Real.sInf_empty]
        simp [this, hu.ne, hu.not_gt, not_lt.2 hx]
      · simp
      · simp [lt_left_iff hu hx, hu, hu.ne']
    rw [this]
    refine (Set.Subsingleton.measurableSet ?_).union
      (measurableSet_Ioi.inter (measurableSet_lt (by fun_prop) measurable_const))
    exact subsingleton_singleton.anti inter_subset_right
  · convert MeasurableSet.univ
    exact eq_univ_of_forall fun u => (not_le.1 hx).trans_le (left_nonneg v u)

theorem measurable_draw {β : Type*} [MeasurableSpace β] (v : ℝ) (j : ℕ) :
    Measurable fun p : (ℕ → ℝ) × β => left life v (p.1 j) :=
  (measurable_left v).comp ((measurable_pi_apply j).comp measurable_fst)

/-- A unit of virtual age `v` works for more than `x` hours with the chance that a new one that is
known to have reached the age `v` reaches `v + x`. -/
theorem left_chance (v : ℝ) {x : ℝ} (hx : 0 ≤ x) :
    volume.restrict (Ioo (0 : ℝ) 1) {u | x < left life v u}
      = ENNReal.ofReal (reliability life (v + x) / reliability life v) := by
  rw [Measure.restrict_apply' measurableSet_Ioo]
  have fewer := reliability_anti (life := life) (show v ≤ v + x by linarith)
  have : {u | x < left life v u} ∩ Ioo 0 1
      = Ioo 0 (reliability life (v + x) / reliability life v) := by
    ext u
    simp only [mem_inter_iff, mem_ofPred_eq, Set.mem_Ioo]
    rcases (reliability_nonneg (life := life) v).eq_or_lt with h0 | h0
    · have : reliability life (v + x) = 0 := le_antisymm (h0 ▸ fewer) (reliability_nonneg _)
      constructor
      · rintro ⟨h, h1, _⟩
        rw [lt_left_iff h1 hx, this, ← h0] at h
        simp at h
      · rintro ⟨h1, h2⟩
        rw [this, zero_div] at h2
        exact absurd h1 h2.not_gt
    · rw [lt_div_iff₀ h0]
      constructor
      · rintro ⟨h, h1, _⟩
        exact ⟨h1, (lt_left_iff h1 hx).1 h⟩
      · rintro ⟨h1, h2⟩
        refine ⟨(lt_left_iff h1 hx).2 h2, h1, ?_⟩
        by_contra hc
        nlinarith [not_lt.1 hc]
  rw [this, Real.volume_Ioo, sub_zero]

/-! ### The reduction -/

instance : IsProbabilityMeasure (volume.restrict (Ioo (0 : ℝ) 1)) := ⟨by simp⟩

instance : IsProbabilityMeasure draws := by unfold draws; infer_instance

variable (life)

/-- The unit after `n` tasks. -/
def after (n : ℕ) (unit : Unit) : Unit := (Unit.maintained restore every I)^[n] unit

omit [IsProbabilityMeasure life] in
theorem works_iff (n : ℕ) (unit : Unit) (u : ℕ → ℝ) (x : ℝ) :
    Works life restore every I n unit u x ↔
      (∀ j < n, I < left life (after restore every I j unit).age (u j)) ∧
        x < left life (after restore every I n unit).age (u n) := by
  induction n generalizing unit u with
  | zero => simp [Works, after]
  | succ n ih =>
    rw [Works, ih, Nat.forall_lt_succ_left', and_assoc]
    simp [after]

omit [IsProbabilityMeasure life] in
theorem fails_iff (n : ℕ) (unit : Unit) (u d : ℕ → ℝ) (t : ℝ) :
    Fails life restore every I n unit u d t ↔
      (∀ j < n, I < left life (after restore every I j unit).age (u j)) ∧
        left life (after restore every I n unit).age (u n)
          ≤ min (t - n * I - ∑ j ∈ range n, d j) I := by
  induction n generalizing unit u d t with
  | zero => simp [Fails, after]
  | succ n ih =>
    rw [Fails, ih, Nat.forall_lt_succ_left', and_assoc]
    have : t - I - d 0 - n * I - ∑ j ∈ range n, d (j + 1)
        = t - ((n + 1 : ℕ) : ℝ) * I - ∑ j ∈ range (n + 1), d j := by
      rw [sum_range_succ']; push_cast; ring
    simp [after, this]

/-- A run of phases, each of which has its own draw. -/
theorem phases (n : ℕ) {A : ℕ → Set ℝ} {B : Set ℝ} (hA : ∀ j, MeasurableSet (A j))
    (hB : MeasurableSet B) :
    draws {u | (∀ j < n, u j ∈ A j) ∧ u n ∈ B}
      = (∏ j ∈ range n, volume.restrict (Ioo (0 : ℝ) 1) (A j))
        * volume.restrict (Ioo (0 : ℝ) 1) B := by
  have : {u : ℕ → ℝ | (∀ j < n, u j ∈ A j) ∧ u n ∈ B}
      = Set.pi (range (n + 1) : Finset ℕ) fun j => if j < n then A j else B := by
    ext u
    simp only [mem_ofPred_eq, Set.mem_pi, Finset.coe_range, Set.mem_Iio, Nat.forall_lt_succ_right,
      lt_irrefl, ite_false]
    exact and_congr_left' (forall₂_congr fun j hj => by simp [hj])
  rw [this, draws, Measure.infinitePi_pi _ fun j _ => by split_ifs <;> simp [hA, hB],
    prod_range_succ]
  congr 1
  · exact prod_congr rfl fun j hj => by simp [Finset.mem_range.1 hj]
  · simp

variable {I}

omit [IsProbabilityMeasure life] in
theorem reaches_nonneg (n : ℕ) : 0 ≤ reaches life restore every I n :=
  prod_nonneg fun _ _ => div_nonneg (reliability_nonneg _) (reliability_nonneg _)

theorem prod_reaches (hI : 0 ≤ I) (n : ℕ) :
    ∏ j ∈ range n, volume.restrict (Ioo (0 : ℝ) 1)
        {u | I < left life (after restore every I j Unit.new).age u}
      = ENNReal.ofReal (reaches life restore every I n) := by
  rw [reaches, ENNReal.ofReal_prod_of_nonneg fun j _ =>
    div_nonneg (reliability_nonneg _) (reliability_nonneg _)]
  exact prod_congr rfl fun j _ => left_chance _ hI

/-- **The chance that a unit lasts is a product**: that it comes through `n` tasks, and works for
more than `x` hours after them, is the chance of coming through each phase from the age that is
known for it, one after another, and of `x` hours in the last. -/
theorem works_chance (hI : 0 ≤ I) (n : ℕ) {x : ℝ} (hx : 0 ≤ x) :
    draws.real {u | Works life restore every I n Unit.new u x}
      = reaches life restore every I n
        * (reliability life (virtualAge restore every I n + x)
          / reliability life (virtualAge restore every I n)) := by
  have := phases n (A := fun j => {u | I < left life (after restore every I j Unit.new).age u})
    (B := {u | x < left life (after restore every I n Unit.new).age u})
    (fun j => measurableSet_lt measurable_const (measurable_left _))
    (measurableSet_lt measurable_const (measurable_left _))
  simp only [mem_ofPred_eq] at this
  simp only [Measure.real, works_iff, this, prod_reaches life restore every hI, left_chance _ hx,
    ENNReal.toReal_mul]
  rw [ENNReal.toReal_ofReal (reaches_nonneg life restore every n), ENNReal.toReal_ofReal (div_nonneg (reliability_nonneg _) (reliability_nonneg _))]
  rfl

/-- So it comes to its next task with the chance that `reaches` gives for one phase more. -/
theorem comes_chance (hI : 0 ≤ I) (n : ℕ) :
    draws.real {u | Works life restore every I n Unit.new u I}
      = reaches life restore every I (n + 1) := by
  rw [works_chance life restore every hI n hI, reaches, reaches, prod_range_succ]

/-- **The hours it works**, on average, in the phase after `n` tasks: the chance that it comes to
that phase, and the mean time that a unit of that age works within `I` hours. -/
theorem mean_hours (hI : 0 ≤ I) (n : ℕ) :
    ∫⁻ u, hours life restore every I n u ∂draws
      = ENNReal.ofReal (reaches life restore every I n)
        * ∫⁻ x in Ico 0 I, ENNReal.ofReal (reliability life (virtualAge restore every I n + x)
          / reliability life (virtualAge restore every I n)) := by
  have both : MeasurableSet {p : (ℕ → ℝ) × ℝ | Works life restore every I n Unit.new p.1 p.2} := by
    simp only [works_iff, ofPred_and, ofPred_forall]
    refine MeasurableSet.inter ?_ (measurableSet_lt measurable_snd (measurable_draw (life := life) _ n))
    exact MeasurableSet.iInter fun j => MeasurableSet.iInter fun _ =>
      measurableSet_lt measurable_const (measurable_draw (life := life) _ j)
  have one : Measurable fun p : (ℕ → ℝ) × ℝ =>
      {p : (ℕ → ℝ) × ℝ | Works life restore every I n Unit.new p.1 p.2}.indicator
        (1 : (ℕ → ℝ) × ℝ → ℝ≥0∞) p := measurable_one.indicator both
  have swap := lintegral_lintegral_swap (μ := draws) (ν := volume.restrict (Ico 0 I))
    (f := fun u x => {p : (ℕ → ℝ) × ℝ | Works life restore every I n Unit.new p.1 p.2}.indicator
        (1 : (ℕ → ℝ) × ℝ → ℝ≥0∞) (u, x)) one.aemeasurable
  have each : ∀ x ∈ Ico 0 I, ∫⁻ u, {p : (ℕ → ℝ) × ℝ |
        Works life restore every I n Unit.new p.1 p.2}.indicator (1 : (ℕ → ℝ) × ℝ → ℝ≥0∞) (u, x) ∂draws
      = ENNReal.ofReal (reaches life restore every I n)
        * ENNReal.ofReal (reliability life (virtualAge restore every I n + x)
          / reliability life (virtualAge restore every I n)) := by
    intro x hx
    rw [← ENNReal.ofReal_mul (reaches_nonneg life restore every n),
      ← works_chance life restore every hI n hx.1, Measure.real,
      ENNReal.ofReal_toReal (measure_ne_top _ _)]
    exact lintegral_indicator_one (measurable_prodMk_right both)
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← setLIntegral_congr_fun measurableSet_Ico
    each, ← swap]
  rfl

/-! ### Over time -/

/-- The chance that it fails after just `n` tasks, no later than `y` hours into that phase. -/
noncomputable def failsIn (n : ℕ) (y : ℝ) : ℝ :=
  if 0 ≤ y then reaches life restore every I n
    * (1 - reliability life (virtualAge restore every I n + min y I)
      / reliability life (virtualAge restore every I n)) else 0

theorem fails_chance (hI : 0 ≤ I) (n : ℕ) (d : ℕ → ℝ) (t : ℝ) :
    draws {u | Fails life restore every I n Unit.new u d t}
      = ENNReal.ofReal
        (failsIn life restore every (I := I) n (t - n * I - ∑ j ∈ range n, d j)) := by
  set y := t - n * I - ∑ j ∈ range n, d j with hy
  have := phases n (A := fun j => {u | I < left life (after restore every I j Unit.new).age u})
    (B := {u | left life (after restore every I n Unit.new).age u ≤ min y I})
    (fun j => measurableSet_lt measurable_const (measurable_left _))
    (measurableSet_le (measurable_left _) measurable_const)
  simp only [mem_ofPred_eq] at this
  simp only [fails_iff, ← hy, this, prod_reaches life restore every hI]
  rw [failsIn]
  split_ifs with h0
  · rw [ENNReal.ofReal_mul (reaches_nonneg life restore every n)]
    congr 1
    have : {u | left life (after restore every I n Unit.new).age u ≤ min y I}
        = {u | min y I < left life (after restore every I n Unit.new).age u}ᶜ := by
      ext u; simp
    rw [this, prob_compl_eq_one_sub (measurableSet_lt measurable_const (measurable_left _)),
      left_chance _ (le_min h0 hI), ENNReal.ofReal_sub _
        (div_nonneg (reliability_nonneg _) (reliability_nonneg _)), ENNReal.ofReal_one]
    rfl
  · have : {u | left life (after restore every I n Unit.new).age u ≤ min y I} = ∅ :=
      eq_empty_of_forall_notMem fun u hu =>
        h0 ((left_nonneg _ u).trans (le_trans hu (min_le_left _ _)))
    rw [this, measure_empty, mul_zero, ENNReal.ofReal_zero]

/-- **The time of the first failure**, the tasks before it among it: with tasks of any times, that
do not depend on the lives, a unit has failed by `t` with the sum of the chances that it does in
each phase, each over the times that the tasks before it take. It is the life of a plain unit, one
that is put in new at each failure. -/
theorem first_failure (hI : 0 ≤ I) (D : Measure (ℕ → ℝ)) [IsProbabilityMeasure D] (t : ℝ) :
    (draws.prod D) {p | ∃ n, Fails life restore every I n Unit.new p.1 p.2 t}
      = ∑' n : ℕ, ∫⁻ d, ENNReal.ofReal
          (failsIn life restore every (I := I) n (t - n * I - ∑ j ∈ range n, d j)) ∂D := by
  have each : ∀ n, MeasurableSet
      {p : (ℕ → ℝ) × (ℕ → ℝ) | Fails life restore every I n Unit.new p.1 p.2 t} := by
    intro n
    simp only [fails_iff, ofPred_and, ofPred_forall]
    have by_then : Measurable fun p : (ℕ → ℝ) × (ℕ → ℝ) =>
        min (t - n * I - ∑ j ∈ range n, p.2 j) I := by fun_prop
    refine MeasurableSet.inter ?_
      (measurableSet_le (measurable_draw (life := life) _ n) by_then)
    exact MeasurableSet.iInter fun j => MeasurableSet.iInter fun _ =>
      measurableSet_lt measurable_const (measurable_draw (life := life) _ j)
  have once : Pairwise (Function.onFun Disjoint fun n =>
      {p : (ℕ → ℝ) × (ℕ → ℝ) | Fails life restore every I n Unit.new p.1 p.2 t}) := by
    have earlier : ∀ m n, m < n → Disjoint
        {p : (ℕ → ℝ) × (ℕ → ℝ) | Fails life restore every I m Unit.new p.1 p.2 t}
        {p : (ℕ → ℝ) × (ℕ → ℝ) | Fails life restore every I n Unit.new p.1 p.2 t} := by
      intro m n hmn
      rw [Set.disjoint_left]
      intro p hm hn
      simp only [mem_ofPred_eq, fails_iff] at hm hn
      exact absurd (hm.2.trans (min_le_right _ _)) (not_le.2 (hn.1 m hmn))
    intro m n hmn
    rcases hmn.lt_or_gt with h | h
    · exact earlier m n h
    · exact (earlier n m h).symm
  rw [ofPred_exists, measure_iUnion once each]
  refine tsum_congr fun n => ?_
  rw [Measure.prod_apply_symm (each n)]
  exact lintegral_congr fun d => fails_chance life restore every hI n d t

end Repyability.Partial
