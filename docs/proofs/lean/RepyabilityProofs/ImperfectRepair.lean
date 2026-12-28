import Mathlib

/-!
# Repairs that undo part of a unit's wear

A unit fails and is repaired, again and again. Kijima gave two ways in which a repair undoes some of
its wear, and leaves it as good as a unit of some age: its virtual age. Under his first, a repair
takes away a share `1 - q` of the age added since the last. Under his second, the same share of all
of it.

This file says what that means. `ImperfectRepairProof.lean` proves that either way a unit's history
can be followed with a single number, and works out the mean of that number, for a Weibull life,
under the second.
-/

namespace Repyability.Repairs

open MeasureTheory ProbabilityTheory Finset

/-- The virtual age after `n` repairs under Kijima's first model: `x i` is the time the unit ran
before its failure `i`, counted from 0. -/
def ageOne (q : ℝ) (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ageOne q x n + q * x n

/-- The virtual age after `n` repairs under Kijima's second model. -/
def ageTwo (q : ℝ) (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => q * (ageTwo q x n + x n)

/-- The time the unit has run by its failure `n`, counted from 0. -/
def ran (x : ℕ → ℝ) (n : ℕ) : ℝ := ∑ i ∈ range (n + 1), x i

/-- The virtual age, under Kijima's second model, at which the unit fails for the `n`-th time,
counted from 0. -/
def failsAt (q : ℝ) (x : ℕ → ℝ) (n : ℕ) : ℝ := ageTwo q x n + x n

/-- The cumulative hazard of a Weibull life of scale `α` and shape `β`. -/
noncomputable def hazard (α β t : ℝ) : ℝ := (t / α) ^ β

/-- The age at which a Weibull life has the cumulative hazard `h`. -/
noncomputable def ageOf (α β h : ℝ) : ℝ := α * h ^ β⁻¹

/-- How long a unit of virtual age `v` runs, where chance gives it the hazard `e` to use up before
it fails. -/
noncomputable def lasts (α β v e : ℝ) : ℝ := ageOf α β (hazard α β v + e) - v

/-- The virtual age after `n` repairs of a unit with a Weibull life under Kijima's second model,
where chance gives it the hazards `e 0`, `e 1`, … to use up, one before each failure. -/
noncomputable def ageAfter (α β q : ℝ) (e : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => q * (ageAfter α β q e n + lasts α β (ageAfter α β q e n) (e n))

/-- How long that unit runs before its failure `n`, counted from 0. -/
noncomputable def runs (α β q : ℝ) (e : ℕ → ℝ) (n : ℕ) : ℝ := lasts α β (ageAfter α β q e n) (e n)

/-- The mean virtual age at which the unit fails for the `n`-th time, counted from 0, in closed
form. -/
noncomputable def meanAge (α β q : ℝ) (n : ℕ) : ℝ :=
  α * Real.Gamma (1 + β⁻¹) * ∏ j ∈ range n, (1 - q * (q ^ β) ^ (j + 1)) / (1 - (q ^ β) ^ (j + 1))

end Repyability.Repairs
