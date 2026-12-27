import RepyabilityProofs.Definitions
import Mathlib.Data.List.Sort

/-!
# The calculator

It goes through the vertices in a topological order. A state says how many reached predecessors
the output and each vertex still to come have so far (up to its `k`), and which of the parts still
to appear again work. The calculator keeps the total chance of each state.
-/

namespace Repyability

variable {V P K : Type*} [DecidableEq V] [DecidableEq P] [CommSemiring K]

/-- The counts of the vertices still to come and then of the output, and the parts known to work
that are still to appear again. -/
abbrev Counted (P : Type*) := List ℕ × List P

/-- Add up neighbours with equal states. -/
def addUp {S : Type*} [DecidableEq S] : List (S × K) → List (S × K)
  | [] => []
  | [a] => [a]
  | a :: b :: rest =>
    if a.1 = b.1 then addUp ((a.1, a.2 + b.2) :: rest) else a :: addUp (b :: rest)
  termination_by l => l.length

/-- What is still to be decided: the vertices to come and then the output. -/
def toCome (later : List V) : List (Target V) := later.map .vertex ++ [.output]

/-- The state after a vertex whose part works (`on`) or not. `feeds` says, for each target still to
come, whether the vertex feeds it, and its `k`. -/
def nextState (k : ℕ) (x : P) (again : Bool) (feeds : List (Bool × ℕ)) (on : Bool)
    (state : Counted P) : Counted P :=
  (if on && decide (k ≤ state.1.headD 0) then
      List.zipWith (fun f c => if f.1 then min f.2 (c + 1) else c) feeds state.1.tail
    else state.1.tail,
   if on && again then x :: state.2.filter (· ≠ x) else state.2.filter (· ≠ x))

/-- Go through the vertices `todo`; the parts `seen` have been decided. -/
def goThrough (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool) :
    List V → List P → List (Counted P × K) → List (Counted P × K)
  | [], _, states => states
  | v :: later, seen, states =>
    let x := D.part v
    let next := nextState (D.k (.vertex v)) x (decide (x ∈ later.map D.part))
      ((toCome later).map fun w => (decide (.vertex v ∈ D.pred w), D.k w))
    let moved :=
      if x ∈ seen then states.map fun a => (next (decide (x ∈ a.1.2)) a.1, a.2)
      else states.flatMap fun a => [(next true a.1, a.2 * p x), (next false a.1, a.2 * q x)]
    goThrough D p q le later (x :: seen) (addUp (moved.mergeSort fun a b => le a.1 b.1))

/-- **The calculator**: the reliability and the unreliability of a diagram, from a topological
order of its vertices. `le` is any way to sort states; it matters only to the speed. -/
def calculate (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool)
    (order : List V) : K × K :=
  let start : Counted P :=
    ((toCome order).map fun w => if .input ∈ D.pred w then min (D.k w) 1 else 0, [])
  let states := goThrough D p q le order [] [(start, 1)]
  let good := fun a : Counted P × K => decide (D.k .output ≤ a.1.1.headD 0)
  (((states.filter good).map (·.2)).sum, ((states.filter fun a => !good a).map (·.2)).sum)

/-- The check of an order that the program makes: each vertex new, and after its predecessors. -/
def orderedFrom (D : Diagram V P) : List V → List V → Bool
  | before, [] => decide (∀ u ∈ D.pred .output, u = .input ∨ u ∈ before.map .vertex)
  | before, v :: later =>
    decide (v ∉ before) && decide (∀ u ∈ D.pred (.vertex v), u = .input ∨ u ∈ before.map .vertex)
      && orderedFrom D (v :: before) later

/-- The order lists the vertices of the diagram, and is topological. -/
def isOrdered (D : Diagram V P) (order : List V) : Bool :=
  decide (order.toFinset = D.vertices) && orderedFrom D [] order

/-- What the program checks is that the order is topological. -/
theorem topological_of_isOrdered {D : Diagram V P} {order : List V} (h : isOrdered D order) :
    D.Topological order := sorry

/-- **The calculator is right**: for every diagram, every topological order of it and any weights,
in any commutative semiring, it gives the sums over every combination. -/
theorem calculate_eq (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool)
    {order : List V} (h : D.Topological order) :
    calculate D p q le order = (D.reliability p q, D.unreliability p q) := sorry

end Repyability
