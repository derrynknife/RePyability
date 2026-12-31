import RepyabilityProofs.Calculate
import RepyabilityProofs.CommonCauseProof

/-!
# The calculator with common causes

For each combination of what the groups' causes do, the calculator on the diagram with the parts
that they fail failed. Slow, but it is what is meant and nothing else: `calculateWith_eq`.
-/

namespace Repyability

variable {V P K : Type*} [DecidableEq V] [DecidableEq P] [CommSemiring K]

/-- **The calculator with common causes.** `one` is what a part's two chances add up to: 1, or on
whole numbers what they are counted in. -/
def calculateWith (D : Diagram V P) (one : K) (p q : P → K) (gs : List (SharedCause P K))
    (le : Counted P → Counted P → Bool) (order : List V) : K × K :=
  let all := (combinations gs).map fun o =>
    let given := calculate D (setTo o.2 0 p) (setTo o.2 one q) le order
    (o.1 * given.1, o.1 * given.2)
  ((all.map (·.1)).sum, (all.map (·.2)).sum)

/-- **It is right**: what conditioning on every combination of every group's outcomes gives. -/
theorem calculateWith_eq (D : Diagram V P) {one : K} {p q : P → K}
    (hpq : ∀ i ∈ D.parts, p i + q i = one) (gs : List (SharedCause P K))
    (le : Counted P → Counted P → Bool) {order : List V} (h : D.Topological order) :
    calculateWith D one p q gs le order =
      (chanceWith D.parts p q gs D.Works, chanceWith D.parts p q gs fun works => ¬ D.Works works) := by
  simp only [calculateWith, List.map_map, Function.comp_def, calculate_eq D _ _ le h, chanceWith,
    Diagram.reliability, Diagram.unreliability, total_struck _ hpq]

end Repyability
