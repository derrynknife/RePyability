import RepyabilityProofs.Rules
import RepyabilityProofs.Solve

/-!
# The steps made from the graph

`bdd.search`: the vertices are decided in a topological order, and each state is solved once.
-/

namespace Repyability

variable {V X P : Type*} [DecidableEq V]

/-- A state: the vertices still to be decided, how many reached predecessors each target has so far
(up to its `k`), and the values of what has been decided and is still to appear again. -/
structure Search (V X : Type*) where
  todo : List V
  count : Target V → ℕ
  held : X → Option Prop

namespace Search

open Classical in
/-- Decide the first vertex, `v`: `on` if what it stands for works. Its count goes, each target
that it reaches counts one more, and a value is held while it is still to appear again. -/
noncomputable def decide (D : Diagram V X) (state : Search V X) (v : V) (later : List V)
    (on : Prop) : Search V X where
  todo := later
  count w :=
    if w = .vertex v then 0
    else if (on ∧ D.k (.vertex v) ≤ state.count (.vertex v)) ∧ .vertex v ∈ D.pred w ∧
        (w = .output ∨ w ∈ later.map .vertex) then
      min (D.k w) (state.count w + 1)
    else state.count w
  held x :=
    if x ∉ later.map D.part then none
    else if x = D.part v then some on
    else state.held x

/-- The output has enough reached predecessors. -/
def Won (D : Diagram V X) (state : Search V X) : Prop := D.k .output ≤ state.count .output

/-- Nothing still to be decided has a reached predecessor, or nothing is still to be decided. -/
def Lost (state : Search V X) : Prop :=
  state.todo = [] ∨ (state.count .output = 0 ∧ ∀ v ∈ state.todo, state.count (.vertex v) = 0)

open Classical in
/-- Decide vertices for as long as there is no outcome and nothing to choose. A vertex is branched
on if what it stands for appears here first, and either appears again later or has enough reached
predecessors here. -/
noncomputable def settle (D : Diagram V X) : List V → Search V X → Search V X
  | [], state => state
  | v :: later, state =>
    if state.Won D ∨ state.Lost then state
    else match state.held (D.part v) with
      | none =>
        if D.part v ∈ later.map D.part ∨ D.k (.vertex v) ≤ state.count (.vertex v) then state
        else settle D later (state.decide D v later False)
      | some on => settle D later (state.decide D v later on)

/-- `settle`, for the state's own vertices. -/
noncomputable def settled (D : Diagram V X) (state : Search V X) : Search V X :=
  settle D state.todo state

open Classical in
/-- What a settled state comes to. -/
noncomputable def look (D : Diagram V X) (state : Search V X) : Look (Search V X) X :=
  if state.Won D then .works
  else if state.Lost then .fails
  else match state.todo with
    | [] => .fails
    | v :: later => .branch (D.part v) ((state.decide D v later True).settled D)
        ((state.decide D v later False).settled D)

open Classical in
/-- The start: the input is reached, and nothing else yet. -/
noncomputable def start (D : Diagram V X) (order : List V) : Search V X where
  todo := order
  count w := if .input ∈ D.pred w ∧ (w = .output ∨ w ∈ order.map .vertex) then 1 else 0
  held _ := none

end Search

/-- `bdd.build`. -/
noncomputable def planOfGraph (D : Diagram V X) (order : List V) : Plan X :=
  planOf (Search.look D) true order.length ((Search.start D order).settled D)

/-- **The steps from the graph decide the diagram**, for any topological order, and no route
through them meets a part twice. -/
theorem planOfGraph_decides [DecidableEq P] {D : Diagram V (Term P)} (hs : D.Separate)
    (hD : D.Valid) {order : List V} (ho : D.Topological order) :
    let plan := planOfGraph D order
    (∀ works, (plan.Decides fun t => t.Works works) ↔ D.TermsWork works) ∧
      ∃ used, OnceOnly plan.steps plan.root used ∧
        used ⊆ D.vertices.biUnion fun v => (D.part v).parts.toFinset := sorry

end Repyability
