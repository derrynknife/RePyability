import RepyabilityProofs.FromPaths
import RepyabilityProofs.FromGraph
import Mathlib.Data.Finset.Option
import Mathlib.Data.List.ReduceOption

/-!
# The whole method

`modular.decompose`: the rules, and then what they leave. `modular.fold`: parts that always work.
-/

namespace Repyability

variable {V P K : Type*} [DecidableEq V] [DecidableEq P] [CommSemiring K]

/-- A group that needs all of its `n` members is a series group. (`modular._tree`) -/
def Term.tidy : Term P → Term P
  | part i => part i
  | group kind members =>
    group (if kind = .koon members.length then .series else kind) (members.map tidy)

/-- The diagram with its terms tidied. -/
def Diagram.tidied (D : Diagram V (Term P)) : Diagram V (Term P) :=
  { D with part := fun v => (D.part v).tidy }

/-- `modular.Decomposition`: a system that always works, one term, the path sets of a core, or a
core's steps. -/
inductive Decomposition (P : Type*)
  | always
  | one (t : Term P)
  | paths (family : Finset (Finset (Term P)))
  | graph (plan : Plan (Term P))

/-- `Decomposition.probabilities`: the reliability and the unreliability. -/
noncomputable def Decomposition.values (pivot : Finset (Finset (Term P)) → Term P) (p q : P → K) :
    Decomposition P → K × K
  | always => (1, 0)
  | one t => t.values p q
  | paths family => (planOfSets pivot family).values p q
  | graph plan => plan.values p q

/-- `modular.decompose`: any rules, in any order; then, if no vertex is left, the system always
works; if one is left and no rule applies any more, the system is that vertex's term; and in any
case the steps can be made from the path sets, or from the graph in any topological order. -/
inductive Decomposes (D : Diagram V P) : Decomposition P → Prop
  | always (D' : Diagram V (Term P)) : Rules D.asTerms D' → D'.vertices = ∅ →
      Decomposes D .always
  | one (D' : Diagram V (Term P)) (v : V) : Rules D.asTerms D' → D'.vertices = {v} →
      (∀ D'', ¬ Rule D' D'') → Decomposes D (.one (D'.tidied.part v))
  | paths (D' : Diagram V (Term P)) (family : Finset (Finset V)) : Rules D.asTerms D' →
      SystemPathSets D'.tidied family → Decomposes D (.paths (named D'.tidied family))
  | graph (D' : Diagram V (Term P)) (order : List V) : Rules D.asTerms D' →
      D'.tidied.Topological order → Decomposes D (.graph (planOfGraph D'.tidied order))

/-! ### Parts that always work -/

/-- The term that works when `k` of `members` do; `none` if that is always. -/
def needing (members : List (Term P)) (k : ℕ) : Option (Term P) :=
  if k = 0 then none
  else match members with
    | [t] => some t
    | _ =>
      if k = 1 then some (.group .parallel (opened .parallel members))
      else if k = members.length then some (.group .series (opened .series members))
      else some (.group (.koon k) members)

/-- How many of the `rest` members left a group needs, once the others of its `n` always work. -/
def Kind.needOfRest : Kind → ℕ → ℕ → ℕ
  | .series, _, rest => rest
  | .parallel, n, rest => if rest = n then 1 else 0
  | .koon k, n, rest => k - (n - rest)

/-- A term without the parts `perfect`, which always work; `none` if it always works. -/
def Term.fold (perfect : Finset P) : Term P → Option (Term P)
  | part i => if i ∈ perfect then none else some (part i)
  | group kind members =>
    needing (members.map (fold perfect)).reduceOption
      (kind.needOfRest members.length (members.map (fold perfect)).reduceOption.length)

/-- The steps without the parts `perfect`: the steps kept, and the slot that each old slot is. -/
def foldSteps (perfect : Finset P) (steps : List (Term P × ℕ × ℕ)) :
    List (Term P × ℕ × ℕ) × List ℕ :=
  steps.foldl (fun state step =>
    let active := state.2.getD step.2.1 0
    let inactive := state.2.getD step.2.2 0
    match step.1.fold perfect with
    | none => (state.1, state.2 ++ [active])
    | some t =>
      if active = inactive then (state.1, state.2 ++ [active])
      else (state.1 ++ [(t, active, inactive)], state.2 ++ [state.1.length + 2])) ([], [0, 1])

/-- `modular.fold`. -/
noncomputable def Decomposition.fold (perfect : Finset P) : Decomposition P → Decomposition P
  | always => always
  | one t => match t.fold perfect with
    | none => always
    | some t => one t
  | paths family => paths (minimal (family.image fun S => S.biUnion fun t =>
      (t.fold perfect).toFinset))
  | graph plan =>
    let folded := foldSteps perfect plan.steps
    graph { steps := folded.1, root := folded.2.getD plan.root 0 }

end Repyability
