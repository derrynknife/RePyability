import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Powerset
import Mathlib.Data.Finset.Image

/-!
# What a reliability diagram means

This is the file to compare with RePyability's guide. Everything else rests on it.

A diagram has an input, an output and vertices between them. A vertex stands for a part, and
several vertices may stand for the same one. For a given set of working parts the input is
reached; a vertex is reached if its part works and at least `k` of its predecessors are reached;
and the system works if at least the output's `k` of its predecessors are reached.

The reliability is the sum, over every combination of working and failed parts in which the
system works, of the product of each part's chance.
-/

namespace Repyability

/-- Where an edge can start: at the input or at a vertex. -/
inductive Source (V : Type*)
  | input
  | vertex (v : V)
  deriving DecidableEq

/-- Where an edge can end: at the output or at a vertex. -/
inductive Target (V : Type*)
  | output
  | vertex (v : V)
  deriving DecidableEq

/-- A reliability diagram whose vertices are named by `V` and whose parts are named by `P`. -/
structure Diagram (V P : Type*) where
  /-- The vertices, without the input and the output. -/
  vertices : Finset V
  /-- What has an edge to a vertex, or to the output. -/
  pred : Target V → Finset (Source V)
  /-- How many of its predecessors a vertex, or the output, needs. -/
  k : Target V → ℕ
  /-- The part that a vertex stands for. Two vertices may stand for the same part. -/
  part : V → P

namespace Diagram

variable {V P K : Type*}

/-- What is reached when the parts with `works` work, and no others. -/
inductive Reached (D : Diagram V P) (works : P → Prop) : Source V → Prop
  | input : Reached D works .input
  | vertex (v : V) (some : Finset (Source V)) :
      works (D.part v) → some ⊆ D.pred (.vertex v) → D.k (.vertex v) ≤ some.card →
      (∀ u ∈ some, Reached D works u) → Reached D works (.vertex v)

/-- The system works: at least the output's `k` of its predecessors are reached. -/
def Works (D : Diagram V P) (works : P → Prop) : Prop :=
  ∃ some ⊆ D.pred .output, D.k .output ≤ some.card ∧ ∀ u ∈ some, D.Reached works u

/-- The output and the vertices: all that an edge can end at. -/
def targets [DecidableEq V] (D : Diagram V P) : Finset (Target V) :=
  insert .output (D.vertices.image .vertex)

/-- The parts of a diagram. A part that is drawn in several places is one part. -/
def parts [DecidableEq P] (D : Diagram V P) : Finset P := D.vertices.image D.part

/-- A diagram that RePyability accepts. -/
structure Valid [DecidableEq V] (D : Diagram V P) : Prop where
  /-- Every edge starts at the input or at a vertex of the diagram. -/
  closed : ∀ w ∈ D.targets, ∀ u, .vertex u ∈ D.pred w → u ∈ D.vertices
  /-- Every `k` is from 1 to the number of predecessors. -/
  one_le_k : ∀ w ∈ D.targets, 1 ≤ D.k w
  k_le : ∀ w ∈ D.targets, D.k w ≤ (D.pred w).card
  /-- Every vertex has an edge to something. -/
  feeds : ∀ v ∈ D.vertices, ∃ w ∈ D.targets, .vertex v ∈ D.pred w
  /-- There are no cycles: the vertices can be numbered so that every edge goes up. -/
  acyclic : ∃ rank : V → ℕ, ∀ v ∈ D.vertices, ∀ u, .vertex u ∈ D.pred (.vertex v) → rank u < rank v

end Diagram

section Chance

variable {V P K : Type*} [DecidableEq P] [CommSemiring K]

/-- The chance that, of the parts `U`, those in `s` work and the others fail: the product of
`p i` for each part that works and `q i` for each that fails. -/
def chance (U : Finset P) (p q : P → K) (s : Finset P) : K :=
  ∏ i ∈ U, if i ∈ s then p i else q i

open Classical in
/-- The sum of the chances of every combination of the parts `U` in which `event` happens. -/
noncomputable def total (U : Finset P) (p q : P → K) (event : (P → Prop) → Prop) : K :=
  ∑ s ∈ U.powerset with event (· ∈ s), chance U p q s

/-- **The right reliability**: the sum over every combination in which the system works. -/
noncomputable def Diagram.reliability (D : Diagram V P) (p q : P → K) : K :=
  total D.parts p q D.Works

/-- **The right unreliability**: the sum over every combination in which the system fails. -/
noncomputable def Diagram.unreliability (D : Diagram V P) (p q : P → K) : K :=
  total D.parts p q fun works => ¬ D.Works works

end Chance

namespace Diagram

variable {V P : Type*}

/-- `order` lists every vertex once, each after all of its predecessors. -/
structure Topological [DecidableEq V] (D : Diagram V P) (order : List V) : Prop where
  nodup : order.Nodup
  all : order.toFinset = D.vertices
  after : ∀ before v later, order = before ++ v :: later →
    ∀ u, .vertex u ∈ D.pred (.vertex v) → u ∈ before
  output : ∀ u, .vertex u ∈ D.pred .output → u ∈ order

end Diagram

end Repyability
