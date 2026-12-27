import RepyabilityProofs.Groups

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

/-- The two replays of a plan over terms: the chances of working and of failing. -/
def Plan.values (p q : P → K) (plan : Plan (Term P)) : K × K :=
  (plan.replay (fun t => (t.values p q).1) (fun t => (t.values p q).2) 0 1,
   plan.replay (fun t => (t.values p q).1) (fun t => (t.values p q).2) 1 0)

/-- **The decision diagram is right.** If no route through the steps meets a part twice, the replay
is the sum over the combinations in which what the steps decide works, and the swapped replay the
sum over those in which it fails. -/
theorem Plan.values_eq {U : Finset P} {p q : P → K} (hpq : ∀ i ∈ U, p i + q i = 1)
    {plan : Plan (Term P)} {used : Finset P} (once : OnceOnly plan.steps plan.root used)
    (hU : used ⊆ U) :
    plan.values p q =
      (total U p q fun works => plan.Decides fun t => t.Works works,
       total U p q fun works => ¬ plan.Decides fun t => t.Works works) := sorry

end Repyability
