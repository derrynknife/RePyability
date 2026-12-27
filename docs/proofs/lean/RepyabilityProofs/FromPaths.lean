import RepyabilityProofs.Rules
import RepyabilityProofs.Solve
import Mathlib.Data.Finset.Pi

/-!
# The steps made from the minimal path sets

`min_path_sets.min_path_sets`, `modular._from_path_sets` and `shannon._shannon_plan`.
-/

namespace Repyability

section Sets

variable {X : Type*} [DecidableEq X]

/-- The sets that hold no other of the family. -/
def minimal (family : Finset (Finset X)) : Finset (Finset X) :=
  family.filter fun S => ∀ T ∈ family, ¬ T ⊂ S

/-- Every way to choose `k` of the `places`, and one of the sets of each: the unions. -/
def combine {Y : Type*} [DecidableEq Y] (k : ℕ) (places : Finset Y) (sets : Y → Finset (Finset X)) :
    Finset (Finset X) :=
  (places.powersetCard k).biUnion fun chosen =>
    (chosen.pi sets).image fun choice => chosen.attach.biUnion fun u => choice u.1 u.2

/-- What `_shannon_plan` does with a family of sets of which one must work whole. `pivot` is any
choice of an element of them. -/
def lookAtSets (pivot : Finset (Finset X) → X) (family : Finset (Finset X)) :
    Look (Finset (Finset X)) X :=
  if family = ∅ then .fails
  else if ∅ ∈ family then .works
  else .branch (pivot family) (family.image (·.erase (pivot family)))
    (family.filter (pivot family ∉ ·))

/-- `pivot` chooses an element of one of the sets, where there is one. -/
def Pivots (pivot : Finset (Finset X) → X) : Prop :=
  ∀ family : Finset (Finset X), family.Nonempty → ∅ ∉ family → pivot family ∈ family.biUnion id

/-- `_shannon_plan`. -/
noncomputable def planOfSets (pivot : Finset (Finset X) → X) (family : Finset (Finset X)) :
    Plan X :=
  planOf (lookAtSets pivot) false (family.biUnion id).card family

end Sets

section Diagrams

variable {V X P : Type*} [DecidableEq V] [DecidableEq X] [DecidableEq P]

/-- The minimal path sets up to a vertex, as sets of vertices, from those of its predecessors. -/
inductive PathSets (D : Diagram V X) : Source V → Finset (Finset V) → Prop
  | input : PathSets D .input {∅}
  | vertex (v : V) (sets : Source V → Finset (Finset V)) :
      (∀ u ∈ D.pred (.vertex v), PathSets D u (sets u)) →
      PathSets D (.vertex v)
        (minimal ((combine (D.k (.vertex v)) (D.pred (.vertex v)) sets).image (insert v)))

/-- The minimal path sets of the system. -/
def SystemPathSets (D : Diagram V X) (family : Finset (Finset V)) : Prop :=
  ∃ sets : Source V → Finset (Finset V), (∀ u ∈ D.pred .output, PathSets D u (sets u)) ∧
    family = minimal (combine (D.k .output) (D.pred .output) sets)

/-- With what each vertex stands for in its place: a part drawn in several places is one. -/
def named (D : Diagram V X) (family : Finset (Finset V)) : Finset (Finset X) :=
  minimal (family.image fun S => S.image D.part)

/-- **The steps from the path sets decide the diagram**, whichever elements are pivoted on, and no
route through them meets a part twice. -/
theorem planOfSets_decides {D : Diagram V (Term P)} (hs : D.Separate) (hD : D.Valid)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    {family : Finset (Finset V)} (h : SystemPathSets D family) :
    let plan := planOfSets pivot (named D family)
    (∀ works, (plan.Decides fun t => t.Works works) ↔ D.TermsWork works) ∧
      ∃ used, OnceOnly plan.steps plan.root used ∧
        used ⊆ D.vertices.biUnion fun v => (D.part v).parts.toFinset := sorry

end Diagrams

end Repyability
