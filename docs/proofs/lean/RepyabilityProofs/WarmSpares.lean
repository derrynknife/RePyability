import Mathlib

/-!
# Several units running, with spares waiting

`k` places each run a unit, and spares wait in line. When a unit fails, the next spare takes its
place. The group ends at the first failure that no spare is left for.

This file says what that means and what its reliability is. `WarmSparesProof.lean` proves that,
where the spares are alike, it can be worked out one place at a time.

A place is described by a value `c : α`, with `ends c` the time its unit ends. A spare is described
by a value `x : β`: its life, and whatever else chance decides about it. `next c x` is the place
after spare `x` is called to it.
-/

namespace Repyability.Spares

open MeasureTheory Finset

variable {α β τ : Type*} [LinearOrder τ] {k : ℕ} [NeZero k]

theorem exists_first (ends : α → τ) (places : Fin k → α) :
    (univ.filter fun i => ∀ j, ends (places i) ≤ ends (places j)).Nonempty := by
  obtain ⟨i, hi⟩ := Finite.exists_min fun i => ends (places i)
  exact ⟨i, by simpa using hi⟩

/-- The place whose unit ends first: the first in the list, if several end together. -/
def firstToEnd (ends : α → τ) (places : Fin k → α) : Fin k :=
  (univ.filter fun i => ∀ j, ends (places i) ≤ ends (places j)).min' (exists_first ends places)

/-- When the group ends. With no spare left, that is when the first of its places does. Otherwise
the next spare is called to that place, and the group goes on with one spare fewer. -/
def life (ends : α → τ) (next : α → β → α) : (s : ℕ) → (Fin k → α) → (Fin s → β) → τ
  | 0, places, _ => ends (places (firstToEnd ends places))
  | s + 1, places, spares =>
    let i := firstToEnd ends places
    life ends next s (Function.update places i (next (places i) (spares 0))) (Fin.tail spares)

/-- The reliability of the group at `t` with `s` spares: the chance that it ends after `t`. The
first units are independent of each other and may differ (`first i`), and the spares are independent
and alike (`spare`). -/
noncomputable def lasts [MeasurableSpace α] [MeasurableSpace β] (ends : α → τ) (next : α → β → α)
    (first : Fin k → Measure α) (spare : Measure β) (t : τ) (s : ℕ) : ℝ :=
  ((Measure.pi first).prod (Measure.pi fun _ : Fin s => spare)).real
    {p | t < life ends next s p.1 p.2}

/-- The chance that a place, all by itself, runs at `t` having called on exactly `n` spares: its
reliability with `n` spares less its reliability with one fewer. -/
noncomputable def onSpare [MeasurableSpace α] [MeasurableSpace β] (ends : α → τ)
    (next : α → β → α) (first : Measure α) (spare : Measure β) (t : τ) : ℕ → ℝ
  | 0 => lasts ends next (fun _ : Fin 1 => first) spare t 0
  | n + 1 => lasts ends next (fun _ : Fin 1 => first) spare t (n + 1)
      - lasts ends next (fun _ : Fin 1 => first) spare t n

/-- Every way in which `k` places can call on `s` spares or fewer between them. -/
def shares (k s : ℕ) : Finset (Fin k → ℕ) := (range (s + 1)).biUnion fun m => piAntidiag univ m

/-! ### Spares that age as they wait -/

/-- When a place ends whose unit ended at `c` and to which a spare is called. A waiting spare uses
up its life `x` at `κ` times the rate of a running one, from time 0. If less than `κ * c` it died
as it waited, and the place still needs one. Otherwise it runs for what is left. -/
noncomputable def warm (κ c x : ℝ) : ℝ := if x < κ * c then c else c + (x - κ * c)

/-- The same, where the switch or the start of the spare may fail. The place is a time, and whether
its switch has failed, after which nothing helps. The spare is its life, whether its switch works,
and whether it starts. One that died as it waited is passed over without a switch. One that does not
start is lost, and the place needs the next. -/
noncomputable def warmOrNot (κ : ℝ) (c : ℝ × Bool) (x : ℝ × Bool × Bool) : ℝ × Bool :=
  if c.2 = true ∨ x.1 < κ * c.1 then c
  else if x.2.1 = true then if x.2.2 = true then (warm κ c.1 x.1, false) else c
  else (c.1, true)

/-- When a single place ends that has `n` warm spares, as a distribution. -/
noncomputable def endsAt (κ : ℝ) (first spare : Measure ℝ) (n : ℕ) : Measure ℝ :=
  ((Measure.pi fun _ : Fin 1 => first).prod (Measure.pi fun _ : Fin n => spare)).map
    fun p => life id (warm κ) n p.1 p.2

end Repyability.Spares
