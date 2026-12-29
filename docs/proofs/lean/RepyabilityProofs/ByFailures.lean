import Mathlib

/-!
# Groups worked out by when each unit has failed

Several units run at once, and each ages on a clock of its own. In a group that shares a load they
age faster the fewer are left. On standby a spare waits, ageing slowly or not at all, until a
failure calls on it. In between two failures nothing about them is left to chance: how old each is
follows from when the failures before were.

The first part says what the group does with what chance decides, as the simulation draws it. The
second is the density that the package integrates. `ByFailuresProof.lean` proves that they agree:
`shared_load` and `standby` are the two theorems.
-/

namespace Repyability.ByFailures

open MeasureTheory Set Finset Function
open scoped ENNReal

/-! ### What chance decides -/

/-- What is drawn for a unit: how long its life is, and, if it is a spare, whether the switch to it
works and whether it starts. -/
abbrev Draw := ℝ × Bool × Bool

/-- A unit: the density of its life, which starts at 0 and ends, and the chances that its switch
works and that it starts. -/
structure Unit where
  density : ℝ → ℝ≥0∞
  measurable : Measurable density
  not_before : ∀ x ≤ 0, density x = 0
  whole : ∫⁻ x, density x = 1
  works : ℝ≥0∞
  starts : ℝ≥0∞
  works_le : works ≤ 1
  starts_le : starts ≤ 1

/-- How long it lives, as a distribution. -/
noncomputable def Unit.life (unit : Unit) : Measure ℝ := volume.withDensity unit.density

/-- True with chance `p`. -/
noncomputable def coin (p : ℝ≥0∞) : Measure Bool :=
  p • Measure.dirac true + (1 - p) • Measure.dirac false

/-- What is drawn for it: the three are independent. -/
noncomputable def Unit.draw (unit : Unit) : Measure Draw :=
  unit.life.prod ((coin unit.works).prod (coin unit.starts))

/-! ### What the group does with it -/

/-- A group: its units, how fast each ages (`pace`) while some of them run, how fast a spare ages as
it waits, and how many units it needs. -/
structure Group (ι : Type*) where
  units : ι → Unit
  pace : ι → Finset ι → ℝ
  pace_pos : ∀ i running, 0 < pace i running
  waits : ℝ
  needs : ℕ

/-- How the group stands just after a failure (or at the start): when that was, which units run and
how old each was then, and the spares that have not been called on, in their order. -/
structure State (ι : Type*) where
  now : ℝ
  running : Finset ι
  age : ι → ℝ
  spares : List ι

variable {ι : Type*} [DecidableEq ι] (g : Group ι)

/-- How old unit `i` is at the time `u`, if none has failed since. -/
noncomputable def Group.ages (st : State ι) (u : ℝ) (i : ι) : ℝ :=
  st.age i + g.pace i st.running * (u - st.now)

/-- When unit `i` fails, if none does before it: when it is as old as its life is long. -/
noncomputable def Group.fails (st : State ι) (x : ι → Draw) (i : ι) : ℝ :=
  st.now + ((x i).1 - st.age i) / g.pace i st.running

open Classical in
/-- What follows a failure at `u`. The next spare is called on. If it died as it waited it is passed
over; if its switch fails the group has `ended`; if it does not start it is lost, and the next is
called on. If it runs, the group `goesOn`. With no spare left it goes on if enough units still run,
and has `ended` if not. -/
noncomputable def Group.call (x : ι → Draw) (goesOn : State ι → ℝ≥0∞) (ended : ℝ≥0∞) (u : ℝ)
    (running : Finset ι) (age : ι → ℝ) : List ι → ℝ≥0∞
  | [] => if g.needs ≤ running.card then goesOn ⟨u, running, age, []⟩ else ended
  | s :: spares =>
    if (x s).1 ≤ g.waits * u then Group.call x goesOn ended u running age spares
    else if (x s).2.1 = true then
      if (x s).2.2 = true then goesOn ⟨u, insert s running, update age s (g.waits * u), spares⟩
      else Group.call x goesOn ended u running age spares
    else ended

open Classical in
/-- `φ` of the time that the group ends, if it does so at the `n`-th failure from now, and 0 if not.
(With `φ` 1 up to a time `t` and 0 after it, its average is the chance that the group ends so by
`t`.) The next to fail is the unit that fails before every other that runs. -/
noncomputable def Group.drawn (φ : ℝ → ℝ≥0∞) (x : ι → Draw) : ℕ → State ι → ℝ≥0∞
  | 0, _ => 0
  | n + 1, st => ∑ i ∈ st.running,
      if ∀ j ∈ st.running, j ≠ i → g.fails st x i < g.fails st x j then
        g.call x (Group.drawn φ x n) (if n = 0 then φ (g.fails st x i) else 0) (g.fails st x i)
          (st.running.erase i) (g.ages st (g.fails st x i)) st.spares
      else 0

/-! ### What the package works out -/

/-- A time, and those after it. -/
def after (u : ℝ) (v : ℕ → ℝ) : ℕ → ℝ
  | 0 => u
  | j + 1 => v j

/-- The integral of `h` over the times of `n` failures, each later than the one before and the first
later than `c`. (`h` is given a sequence, 0 after those.) -/
noncomputable def times : ℕ → ℝ → ((ℕ → ℝ) → ℝ≥0∞) → ℝ≥0∞
  | 0, _, h => h fun _ => 0
  | n + 1, c, h => ∫⁻ u in Ioi c, times n u fun v => h (after u v)

/-- How old a unit is at each of the failures, if it was `age` old at `now` and has aged at a `rate`
that goes by how many had failed. -/
noncomputable def aged (rate : ℕ → ℝ) (age now : ℝ) (v : ℕ → ℝ) : ℕ → ℝ
  | 0 => age + rate 0 * (v 0 - now)
  | j + 1 => aged rate age now v j + rate (j + 1) * (v (j + 1) - v j)

/-- What some units came to, by which of the failures are theirs (`with_unit` in the Python), with
one unit more: it `lasts`, or one of those failures is its own. -/
noncomputable def withUnit (lasts : ℝ≥0∞) (fails : ℕ → ℝ≥0∞) (sets : Finset ℕ → ℝ≥0∞)
    (J : Finset ℕ) : ℝ≥0∞ :=
  sets J * lasts + ∑ j ∈ J, sets (J.erase j) * fails j

/-- What no units come to: no failures. -/
noncomputable def noUnits (J : Finset ℕ) : ℝ≥0∞ := if J = ∅ then 1 else 0

/-- What a list of units come to, taken a unit at a time. -/
noncomputable def withAll (lasts : ι → ℝ≥0∞) (fails : ι → ℕ → ℝ≥0∞) (units : List ι) :
    Finset ℕ → ℝ≥0∞ :=
  units.foldr (fun i => withUnit (lasts i) (fails i)) noUnits

/-- The chance that a spare called on at `u` does not come to run, so that the next is asked. -/
noncomputable def Group.passed (s : ι) (u : ℝ) : ℝ≥0∞ :=
  (g.units s).life (Iic (g.waits * u)) + (g.units s).life (Ioi (g.waits * u)) *
    ((g.units s).works * (1 - (g.units s).starts))

/-- The chance that its switch fails, which ends the group. -/
noncomputable def Group.stuck (s : ι) (u : ℝ) : ℝ≥0∞ :=
  (g.units s).life (Ioi (g.waits * u)) * (1 - (g.units s).works)

/-- What the units that start, whose `sets` are given, come to with the spares after them, taken in
turn. The failures are at the times `v`, the `m`-th (from 0 on) the group's last, and each calls for
a spare. A spare asked at a `call` is passed over, or runs from then on, and the next is asked at
the next call. At the last call none comes to run: a switch fails, or no spare is left. -/
noncomputable def Group.withSpares (m : ℕ) (v : ℕ → ℝ) :
    List ι → ℕ → (Finset ℕ → ℝ≥0∞) → ℝ≥0∞
  | [], call, sets => if call = m then sets (Finset.range (m + 1)) else 0
  | s :: spares, call, sets =>
    g.passed s (v call) * Group.withSpares m v spares call sets +
      if call = m then g.stuck s (v call) * sets (Finset.range (m + 1))
      else (g.units s).works * (g.units s).starts * Group.withSpares m v spares (call + 1)
        (withUnit ((g.units s).life (Ioi (g.waits * v call + (v m - v call))))
          (fun j => if call < j then (g.units s).density (g.waits * v call + (v j - v call)) else 0)
          sets)

end Repyability.ByFailures
