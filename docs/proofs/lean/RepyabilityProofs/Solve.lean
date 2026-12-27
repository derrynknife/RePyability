import RepyabilityProofs.Plan

/-!
# Solving each state once

`shannon._shannon_plan` and `bdd.search` are one search over different states: a state is an
outcome, or it is branched on, its active branch first, and each state is solved once.
-/

namespace Repyability

/-- What a state comes to: an outcome, or a term to branch on and the states it leads to. -/
inductive Look (S X : Type*)
  | fails
  | works
  | branch (x : X) (active inactive : S)

/-- The steps made so far, and the slot of each state solved so far. -/
structure Solved (S X : Type*) where
  steps : List (X × ℕ × ℕ)
  slot : S → Option ℕ

open Classical in
/-- The slot of a step. `bdd.search` (`share`) drops a branch whose outcomes agree and makes each
step once; `shannon._shannon_plan` does neither. -/
noncomputable def makeStep {X : Type*} (share : Bool) (steps : List (X × ℕ × ℕ))
    (step : X × ℕ × ℕ) : List (X × ℕ × ℕ) × ℕ :=
  if share ∧ step.2.1 = step.2.2 then (steps, step.2.1)
  else if share ∧ step ∈ steps then (steps, steps.idxOf step + 2)
  else (steps ++ [step], steps.length + 2)

open Classical in
/-- Solve a state, down to `depth` branches: its slot, and all that has been solved by then. -/
noncomputable def solve {S X : Type*} (look : S → Look S X) (share : Bool) :
    ℕ → S → Solved S X → Solved S X × ℕ
  | depth, state, solved =>
    match look state with
    | .fails => (solved, 0)
    | .works => (solved, 1)
    | .branch x active inactive =>
      match solved.slot state, depth with
      | some slot, _ => (solved, slot)
      | none, 0 => (solved, 0)
      | none, depth + 1 =>
        let one := solve look share depth active solved
        let two := solve look share depth inactive one.1
        let made := makeStep share two.1.steps (x, one.2, two.2)
        ({ steps := made.1, slot := Function.update two.1.slot state (some made.2) }, made.2)

/-- The plan of a state. -/
noncomputable def planOf {S X : Type*} (look : S → Look S X) (share : Bool) (depth : ℕ)
    (start : S) : Plan X :=
  let out := solve look share depth start { steps := [], slot := fun _ => none }
  { steps := out.1.steps, root := out.2 }

end Repyability
