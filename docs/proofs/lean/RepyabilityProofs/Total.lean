import RepyabilityProofs.Definitions
import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
import Mathlib.Tactic.Ring

/-!
# Sums over every combination

One part at a time, independent events, and parts that make no difference.
-/

namespace Repyability

variable {P K : Type*} [DecidableEq P] [CommSemiring K] {U : Finset P} {p q : P → K}

open Classical in
/-- The same sum with a condition outside, for induction. -/
theorem total_eq (E : (P → Prop) → Prop) :
    total U p q E = ∑ s ∈ U.powerset, if E (· ∈ s) then chance U p q s else 0 := by
  rw [total, Finset.sum_filter]

/-- The combination with part `a` decided as `on`. -/
def given (a : P) (on : Prop) (works : P → Prop) : P → Prop := fun i => if i = a then on else works i

/-- One part more: it works or it fails. -/
theorem total_insert {a : P} (ha : a ∉ U) (E : (P → Prop) → Prop) :
    total (insert a U) p q E =
      p a * total U p q (fun works => E (given a True works)) +
        q a * total U p q (fun works => E (given a False works)) := by
  classical
  simp only [total_eq]
  rw [Finset.sum_powerset_insert ha, add_comm, Finset.mul_sum, Finset.mul_sum]
  congr 1
  all_goals
    refine Finset.sum_congr rfl fun s hs => ?_
    have hs' : a ∉ s := fun h => ha (Finset.mem_powerset.1 hs h)
  · have e : (· ∈ insert a s) = given a True (· ∈ s) := by
      ext i; by_cases h : i = a <;> simp [given, h]
    rw [e, mul_ite, mul_zero]
    congr 1
    rw [chance, Finset.prod_insert ha, chance]
    congr 1
    · simp
    · refine Finset.prod_congr rfl fun i hi => ?_
      have : i ≠ a := fun h => ha (h ▸ hi)
      simp [this]
  · have e : (· ∈ s) = given a False (· ∈ s) := by
      ext i; by_cases h : i = a <;> simp [given, h, hs']
    rw [← e, mul_ite, mul_zero]
    congr 1
    rw [chance, Finset.prod_insert ha, chance]
    simp [hs']

@[simp] theorem total_empty (E : (P → Prop) → Prop) [Decidable (E fun _ => False)] :
    total (∅ : Finset P) p q E = if E (fun _ => False) then 1 else 0 := by
  simp only [total_eq, Finset.powerset_empty, Finset.sum_singleton, chance, Finset.prod_empty,
    Finset.notMem_empty]

theorem total_congr {E F : (P → Prop) → Prop} (h : ∀ works, E works ↔ F works) :
    total U p q E = total U p q F := by
  congr 1
  ext works
  exact h works

/-- An event that depends on the parts `A` alone. -/
def DependsOn (E : (P → Prop) → Prop) (A : Finset P) : Prop :=
  ∀ works works', (∀ i ∈ A, (works i ↔ works' i)) → (E works ↔ E works')

omit [CommSemiring K] in
theorem DependsOn.given {E : (P → Prop) → Prop} {A : Finset P} (h : DependsOn E A) (a : P)
    (on : Prop) : DependsOn (fun works => E (given a on works)) A := by
  intro w w' hw
  refine h _ _ fun i hi => ?_
  by_cases e : i = a <;> simp [Repyability.given, e, hw i hi]

theorem DependsOn.given_iff {E : (P → Prop) → Prop} {A : Finset P} (h : DependsOn E A) {a : P}
    (ha : a ∉ A) (on : Prop) (works : P → Prop) : E (Repyability.given a on works) ↔ E works := by
  refine h _ _ fun i hi => ?_
  have : i ≠ a := fun e => ha (e ▸ hi)
  simp [Repyability.given, this]

omit [DecidableEq P] in
theorem DependsOn.mono {E : (P → Prop) → Prop} {A B : Finset P} (h : DependsOn E A)
    (hAB : A ⊆ B) : DependsOn E B := fun w w' hw => h w w' fun i hi => hw i (hAB hi)

omit [DecidableEq P] in
theorem DependsOn.not {E : (P → Prop) → Prop} {A : Finset P} (h : DependsOn E A) :
    DependsOn (fun w => ¬ E w) A := fun w w' hw => not_congr (h w w' hw)

theorem DependsOn.and {E F : (P → Prop) → Prop} {A B : Finset P} (h : DependsOn E A)
    (h' : DependsOn F B) : DependsOn (fun w => E w ∧ F w) (A ∪ B) := fun w w' hw =>
  and_congr (h w w' fun i hi => hw i (Finset.mem_union_left _ hi))
    (h' w w' fun i hi => hw i (Finset.mem_union_right _ hi))

/-- Two events that exclude each other. -/
theorem total_or {E F : (P → Prop) → Prop} (h : ∀ works, E works → ¬ F works) :
    total U p q (fun works => E works ∨ F works) = total U p q E + total U p q F := by
  classical
  simp only [total_eq, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hE : E (· ∈ s)
  · simp [hE, h _ hE]
  · simp [hE]

/-- Independent events: their chances multiply. -/
theorem total_and (hpq : ∀ i ∈ U, p i + q i = 1) : ∀ {E F : (P → Prop) → Prop} {A B : Finset P},
    DependsOn E A → DependsOn F B → Disjoint A B →
    total U p q (fun works => E works ∧ F works) = total U p q E * total U p q F := by
  classical
  induction U using Finset.induction_on with
  | empty =>
    intro E F A B _ _ _
    simp only [total_empty]
    split_ifs <;> simp_all
  | insert a U ha ih =>
    intro E F A B hE hF hAB
    have ih := @ih fun i hi => hpq i (Finset.mem_insert_of_mem hi)
    have hpa := hpq a (Finset.mem_insert_self a U)
    rw [total_insert ha, total_insert ha, total_insert ha,
      ih (hE.given a True) (hF.given a True) hAB, ih (hE.given a False) (hF.given a False) hAB]
    by_cases h : a ∈ A
    · have hB : a ∉ B := fun hb => Finset.disjoint_left.1 hAB h hb
      rw [total_congr (hF.given_iff hB True), total_congr (hF.given_iff hB False), ← add_mul, hpa,
        one_mul]
      ring
    · rw [total_congr (hE.given_iff h True), total_congr (hE.given_iff h False), ← add_mul, hpa,
        one_mul]
      ring

theorem total_true (hpq : ∀ i ∈ U, p i + q i = 1) : total U p q (fun _ => True) = 1 := by
  classical
  induction U using Finset.induction_on with
  | empty => simp
  | insert a U ha ih =>
    rw [total_insert ha, ih fun i hi => hpq i (Finset.mem_insert_of_mem hi), mul_one, mul_one,
      hpq a (Finset.mem_insert_self a U)]

theorem total_false : total U p q (fun _ => False) = 0 := by simp [total_eq]

/-- One part. -/
theorem total_part (hpq : ∀ i ∈ U, p i + q i = 1) {a : P} (ha : a ∈ U) :
    total U p q (fun works => works a) = p a ∧ total U p q (fun works => ¬ works a) = q a := by
  rw [← Finset.insert_erase ha]
  have h : ∀ i ∈ U.erase a, p i + q i = 1 := fun i hi => hpq i (Finset.mem_of_mem_erase hi)
  constructor <;> rw [total_insert (Finset.notMem_erase a U)] <;>
    simp [given, total_true h, total_false]

end Repyability
