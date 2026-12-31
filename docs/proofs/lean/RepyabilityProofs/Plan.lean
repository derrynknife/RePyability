import RepyabilityProofs.Groups
import Mathlib.Data.List.GetD

/-!
# Decision diagrams: a list of steps, and its replay

A plan is what `shannon._shannon_plan` and `bdd.build` return. Slot 0 is the system failing, slot 1
the system working, and step `i`, a term with the slots of its two branches, fills slot `i + 2`.
-/

namespace Repyability

/-- The steps, each `(term, active slot, inactive slot)`, and the slot with the answer. -/
structure Plan (X : Type*) where
  steps : List (X × ℕ × ℕ)
  root : ℕ

/-- The value of every slot, filled one step after another: `f` gives a step's value from its term
and the values of its two branches. -/
def slots {X A : Type*} (f : X → A → A → A) (fail work : A) (steps : List (X × ℕ × ℕ)) : List A :=
  steps.foldl (fun values step =>
    values ++ [f step.1 (values.getD step.2.1 fail) (values.getD step.2.2 fail)]) [fail, work]

/-- `shannon.replay`: each step's value is `works * active + fails * inactive`. `fail` and `work`
are the values of the two ends; the unreliability is the same replay with them swapped. -/
def Plan.replay {X K : Type*} [CommSemiring K] (plan : Plan X) (works fails : X → K)
    (fail work : K) : K :=
  (slots (fun x active inactive => works x * active + fails x * inactive) fail work
    plan.steps).getD plan.root fail

/-- What a plan decides: from its root, each step goes on to its active branch if its term works,
and to its inactive branch if not; the system works if this ends in slot 1. -/
def Plan.Decides {X : Type*} (plan : Plan X) (works : X → Prop) : Prop :=
  (slots (fun x active inactive => (works x ∧ active) ∨ (¬ works x ∧ inactive)) False True
    plan.steps).getD plan.root False

/-- No route from this slot meets a part twice, and `used` are the parts that the routes meet. -/
inductive OnceOnly {P : Type*} [DecidableEq P] (steps : List (Term P × ℕ × ℕ)) :
    ℕ → Finset P → Prop
  | fail : OnceOnly steps 0 ∅
  | work : OnceOnly steps 1 ∅
  | step (i : ℕ) (t : Term P) (active inactive : ℕ) (used used' : Finset P) :
      steps[i]? = some (t, active, inactive) → active < i + 2 → inactive < i + 2 →
      OnceOnly steps active used → OnceOnly steps inactive used' →
      t.Sound → t.parts.Nodup → (∀ j ∈ t.parts, j ∉ used ∧ j ∉ used') →
      OnceOnly steps (i + 2) (t.parts.toFinset ∪ (used ∪ used'))

variable {P K : Type*} [DecidableEq P] [CommSemiring K]

/-- The two replays of a plan, from its terms' chances of working and of failing: the system's. -/
def Plan.valuesBy {X : Type*} (v : X → K × K) (plan : Plan X) : K × K :=
  (plan.replay (fun t => (v t).1) (fun t => (v t).2) 0 1,
   plan.replay (fun t => (v t).1) (fun t => (v t).2) 1 0)

/-- The two replays of a plan over terms: the chances of working and of failing. -/
def Plan.values (p q : P → K) (plan : Plan (Term P)) : K × K := plan.valuesBy (Term.values p q)

/-! ### The value of a slot -/

section Slots

variable {X A : Type*} {f : X → A → A → A} {fail work : A}

theorem slots_append {steps : List (X × ℕ × ℕ)} {s : X × ℕ × ℕ} :
    slots f fail work (steps ++ [s]) = slots f fail work steps ++
      [f s.1 ((slots f fail work steps).getD s.2.1 fail)
        ((slots f fail work steps).getD s.2.2 fail)] := by
  simp [slots]

theorem slots_length {steps : List (X × ℕ × ℕ)} :
    (slots f fail work steps).length = steps.length + 2 := by
  induction steps using List.reverseRecOn with
  | nil => simp [slots]
  | append_singleton steps s ih => rw [slots_append, List.length_append, ih]; simp

/-- More steps change no slot that is filled. -/
theorem slots_more {steps : List (X × ℕ × ℕ)} (more : List (X × ℕ × ℕ)) {i : ℕ}
    (hi : i < steps.length + 2) :
    (slots f fail work (steps ++ more)).getD i fail = (slots f fail work steps).getD i fail := by
  induction more using List.reverseRecOn with
  | nil => simp
  | append_singleton more s ih =>
    rw [← List.append_assoc, slots_append, List.getD_append _ _ _ _ (by
      rw [slots_length, List.length_append]; omega), ih]

theorem slots_zero (steps : List (X × ℕ × ℕ)) :
    (slots f fail work steps).getD 0 fail = fail := by
  simpa [slots] using slots_more (f := f) (fail := fail) (work := work) (steps := []) steps
    (i := 0) (by simp)

theorem slots_one (steps : List (X × ℕ × ℕ)) :
    (slots f fail work steps).getD 1 fail = work := by
  simpa [slots] using slots_more (f := f) (fail := fail) (work := work) (steps := []) steps
    (i := 1) (by simp)

/-- A step fills its slot from those of its branches. -/
theorem slots_step {steps : List (X × ℕ × ℕ)} {i : ℕ} {x : X} {a b : ℕ}
    (h : steps[i]? = some (x, a, b)) (ha : a < i + 2) (hb : b < i + 2) :
    (slots f fail work steps).getD (i + 2) fail =
      f x ((slots f fail work steps).getD a fail) ((slots f fail work steps).getD b fail) := by
  obtain ⟨hi, e⟩ := List.getElem?_eq_some_iff.1 h
  have hl : (steps.take i).length = i := by simp; omega
  have split : steps = (steps.take i ++ [(x, a, b)]) ++ steps.drop (i + 1) := by
    rw [← e]; simp
  have split' : steps = steps.take i ++ ([(x, a, b)] ++ steps.drop (i + 1)) := by
    rw [← List.append_assoc]; exact split
  have ea : (slots f fail work steps).getD a fail =
      (slots f fail work (steps.take i)).getD a fail := by
    conv_lhs => rw [split']
    exact slots_more _ (by omega)
  have eb : (slots f fail work steps).getD b fail =
      (slots f fail work (steps.take i)).getD b fail := by
    conv_lhs => rw [split']
    exact slots_more _ (by omega)
  rw [ea, eb]
  conv_lhs => rw [split]
  rw [slots_more _ (by simp; omega), slots_append, List.getD_append_right _ _ _ _ (by
    rw [slots_length]; omega), slots_length, hl]
  simp

end Slots

/-- What the steps decide from a slot. -/
def DecidesAt {X : Type*} (steps : List (X × ℕ × ℕ)) (slot : ℕ) (works : X → Prop) : Prop :=
  (Plan.mk steps slot).Decides works

theorem decidesAt_zero {X : Type*} (steps : List (X × ℕ × ℕ)) (works : X → Prop) :
    ¬ DecidesAt steps 0 works := by
  rw [DecidesAt, Plan.Decides, slots_zero]
  exact id

theorem decidesAt_one {X : Type*} (steps : List (X × ℕ × ℕ)) (works : X → Prop) :
    DecidesAt steps 1 works := by
  rw [DecidesAt, Plan.Decides, slots_one]
  trivial

theorem decidesAt_step {X : Type*} {steps : List (X × ℕ × ℕ)} {i : ℕ} {x : X} {a b : ℕ}
    (h : steps[i]? = some (x, a, b)) (ha : a < i + 2) (hb : b < i + 2) (works : X → Prop) :
    DecidesAt steps (i + 2) works ↔
      (works x ∧ DecidesAt steps a works) ∨ (¬ works x ∧ DecidesAt steps b works) := by
  simp only [DecidesAt, Plan.Decides]
  rw [slots_step h ha hb]

theorem decidesAt_more {X : Type*} {steps : List (X × ℕ × ℕ)} (more : List (X × ℕ × ℕ)) {i : ℕ}
    (hi : i < steps.length + 2) (works : X → Prop) :
    DecidesAt (steps ++ more) i works ↔ DecidesAt steps i works := by
  simp only [DecidesAt, Plan.Decides]
  rw [slots_more more hi]

theorem OnceOnly.dependsOn {steps : List (Term P × ℕ × ℕ)} {slot : ℕ} {used : Finset P}
    (h : OnceOnly steps slot used) :
    DependsOn (fun works => DecidesAt steps slot fun t => t.Works works) used := by
  induction h with
  | fail => exact fun _ _ _ => iff_of_false (decidesAt_zero _ _) (decidesAt_zero _ _)
  | work => exact fun _ _ _ => iff_of_true (decidesAt_one _ _) (decidesAt_one _ _)
  | step i t a b used used' h ha hb _ _ _ _ _ iha ihb =>
    intro works works' hw
    simp only [decidesAt_step h ha hb]
    have ht := t.works_congr fun j hj => hw j (by simp [hj])
    have h1 := iha works works' fun j hj => hw j (by simp [hj])
    have h2 := ihb works works' fun j hj => hw j (by simp [hj])
    simp only at h1 h2
    rw [ht, h1, h2]

/-- **The decision diagram is right** wherever its terms' chances are, and nothing shared straddles
one of them: if no route through the steps meets a part twice, the replay is the chance that what
the steps decide works, and the swapped replay the chance that it fails. -/
theorem Plan.valuesBy_eq (L : Law P K) {v : Term P → K × K} {steps : List (Term P × ℕ × ℕ)}
    {root : ℕ} {used : Finset P} (once : OnceOnly steps root used)
    (hv : ∀ step ∈ steps, step.1.Sound → step.1.parts.Nodup → step.1.parts.toFinset ⊆ used →
      L.whole step.1.parts.toFinset ∧
        v step.1 = (L.chance step.1.Works, L.chance fun works => ¬ step.1.Works works)) :
    L.whole used ∧ (Plan.mk steps root).valuesBy v =
      (L.chance fun works => (Plan.mk steps root).Decides fun t => t.Works works,
       L.chance fun works => ¬ (Plan.mk steps root).Decides fun t => t.Works works) := by
  induction once with
  | fail =>
    have h3 : ∀ works : P → Prop, ¬ (Plan.mk steps 0).Decides fun t => t.Works works :=
      fun _ => decidesAt_zero _ _
    refine ⟨L.whole_empty, ?_⟩
    simp only [h3, not_false_eq_true, L.true, L.false]
    simp only [Plan.valuesBy, Plan.replay, slots_zero]
  | work =>
    have h3 : ∀ works : P → Prop, (Plan.mk steps 1).Decides fun t => t.Works works :=
      fun _ => decidesAt_one _ _
    refine ⟨L.whole_empty, ?_⟩
    simp only [h3, not_true_eq_false, L.true, L.false]
    simp only [Plan.valuesBy, Plan.replay, slots_one]
  | step i t a b used used' h ha hb hA hB sound once apart iha ihb =>
    obtain ⟨ht, hv'⟩ := hv _ (List.mem_of_getElem? h) sound once Finset.subset_union_left
    obtain ⟨wa, iha⟩ := iha fun s hs h1 h2 h3 => hv s hs h1 h2
      (h3.trans (Finset.subset_union_left.trans Finset.subset_union_right))
    obtain ⟨wb, ihb⟩ := ihb fun s hs h1 h2 h3 => hv s hs h1 h2
      (h3.trans (Finset.subset_union_right.trans Finset.subset_union_right))
    have hv := Prod.ext_iff.1 hv'
    refine ⟨L.whole_union ht (L.whole_union wa wb), ?_⟩
    have iha := Prod.ext_iff.1 iha
    have ihb := Prod.ext_iff.1 ihb
    simp only [Plan.valuesBy, Plan.replay] at iha ihb hv ⊢
    rw [slots_step h ha hb, slots_step h ha hb, iha.1, iha.2, ihb.1, ihb.2, hv.1, hv.2]
    have dA := hA.dependsOn
    have dB := hB.dependsOn
    have disA : Disjoint t.parts.toFinset used :=
      Finset.disjoint_left.2 fun j hj => (apart j (by simpa using hj)).1
    have disB : Disjoint t.parts.toFinset used' :=
      Finset.disjoint_left.2 fun j hj => (apart j (by simpa using hj)).2
    have e := fun works : P → Prop => decidesAt_step h ha hb fun t => t.Works works
    have fold : ∀ r works, (Plan.mk steps r).Decides works = DecidesAt steps r works :=
      fun _ _ => rfl
    simp only [fold]
    refine Prod.ext ?_ ?_ <;> dsimp only
    · rw [← L.and ht wa t.dependsOn dA disA, ← L.and ht wb t.dependsOn.not dB disB, ← L.or]
      · exact L.congr fun works => (e works).symm
      · tauto
    · rw [← L.and ht wa t.dependsOn dA.not disA, ← L.and ht wb t.dependsOn.not dB.not disB,
        ← L.or]
      · refine L.congr fun works => ?_
        rw [e works]
        by_cases h1 : t.Works works <;> simp [h1]
      · tauto

/-- **The decision diagram is right.** If no route through the steps meets a part twice, the replay
is the sum over the combinations in which what the steps decide works, and the swapped replay the
sum over those in which it fails. -/
theorem Plan.values_eq {U : Finset P} {p q : P → K} (hpq : ∀ i ∈ U, p i + q i = 1)
    {plan : Plan (Term P)} {used : Finset P} (once : OnceOnly plan.steps plan.root used)
    (hU : used ⊆ U) :
    plan.values p q =
      (total U p q fun works => plan.Decides fun t => t.Works works,
       total U p q fun works => ¬ plan.Decides fun t => t.Works works) := by
  exact (Plan.valuesBy_eq (Law.ofParts U p q hpq) once fun step _ sound once h =>
    ⟨trivial, Term.values_eq hpq sound once fun i hi => hU (h (by simpa using hi))⟩).2

end Repyability
