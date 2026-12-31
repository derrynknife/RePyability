import RepyabilityProofs.Total

/-!
# Chances of events

What the formulas for groups and decision diagrams need of the chances they are given. The sum over
every combination of independent parts has it (`Law.ofParts`), and so has that sum with common
causes (`CommonCauseProof.lean`), so the formulas are proven once for both.
-/

namespace Repyability

/-- The chances of events, and the sets of parts that nothing shared straddles: the events of two
such sets are independent. -/
structure Law (P K : Type*) [DecidableEq P] [CommSemiring K] where
  /-- The chance of an event. -/
  chance : ((P → Prop) → Prop) → K
  /-- What is shared is shared within this set of parts, or not with it at all. -/
  whole : Finset P → Prop
  whole_empty : whole ∅
  whole_union : ∀ {A B}, whole A → whole B → whole (A ∪ B)
  true : chance (fun _ => True) = 1
  false : chance (fun _ => False) = 0
  /-- The chances of two events that exclude each other add up. -/
  or : ∀ {E F : (P → Prop) → Prop}, (∀ works, E works → ¬ F works) →
    chance (fun works => E works ∨ F works) = chance E + chance F
  /-- The chances of independent events multiply. -/
  and : ∀ {E F : (P → Prop) → Prop} {A B : Finset P}, whole A → whole B → DependsOn E A →
    DependsOn F B → Disjoint A B →
      chance (fun works => E works ∧ F works) = chance E * chance F

variable {P K : Type*} [DecidableEq P] [CommSemiring K]

theorem Law.congr (L : Law P K) {E F : (P → Prop) → Prop} (h : ∀ works, E works ↔ F works) :
    L.chance E = L.chance F := by
  congr 1
  ext works
  exact h works

theorem Law.compl (L : Law P K) (E : (P → Prop) → Prop) :
    L.chance (fun works => ¬ E works) + L.chance E = 1 := by
  rw [← L.or (fun _ h h' => h h'), ← L.true]
  exact L.congr fun works => by simp [em']

/-- **Independent parts**: the sum over every combination of them. -/
noncomputable def Law.ofParts (U : Finset P) (p q : P → K) (hpq : ∀ i ∈ U, p i + q i = 1) :
    Law P K where
  chance := total U p q
  whole := fun _ => True
  whole_empty := trivial
  whole_union := fun _ _ => trivial
  true := total_true hpq
  false := total_false
  or := total_or
  and := fun _ _ => total_and hpq

end Repyability
