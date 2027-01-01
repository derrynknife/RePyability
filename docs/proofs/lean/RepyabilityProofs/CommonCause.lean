import RepyabilityProofs.Method
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# Common causes

`ccf.py` and `_ccf_modules.py`: groups of parts that a shared cause can fail together.

First what is meant (`chanceWith`): every combination of what the groups' causes do, and in each the
sum over every combination of the parts that they have left working. Then the two ways in which the
package works it out: each group within the smallest group of the diagram that holds its members
(`Decomposition.valuesWith`), and the causes written out as parts of their own (`written`), with
causes that exclude each other taken as independent ones that do the same (`apiece`).

`CommonCauseProof.lean`, `UnionsProof.lean` and `WrittenProof.lean` prove that these give what is
meant: `common_causes_eq`, `unions_mean` and `apiece_mean`, `written_out_eq`.
-/

namespace Repyability

/-- A common-cause group: its members, and what its shared causes may do. One of the outcomes
happens, each with its chance, and fails the members in its set. (`CCFGroup`; `Outcome`) -/
structure SharedCause (P K : Type*) where
  members : Finset P
  outcomes : List (K × Finset P)

section Defs

variable {V P K : Type*} [DecidableEq P] [CommSemiring K]

/-- The outcomes fail members only, and one of them happens. -/
structure SharedCause.Right (g : SharedCause P K) : Prop where
  members : ∀ o ∈ g.outcomes, o.2 ⊆ g.members
  one : (g.outcomes.map (·.1)).sum = 1

/-- The parts that work once those in `S` have been failed. -/
def struck (S : Finset P) (works : P → Prop) : P → Prop := fun i => works i ∧ i ∉ S

/-- Every combination of the groups' outcomes: its chance, and the parts that it fails. -/
def combinations : List (SharedCause P K) → List (K × Finset P)
  | [] => [(1, ∅)]
  | g :: gs => g.outcomes.flatMap fun o => (combinations gs).map fun c => (o.1 * c.1, o.2 ∪ c.2)

/-- **What is meant**: the chance of an event with common causes. Each part fails on its own with
`q`, independently; the groups' causes do what they do, independently of that and of each other. -/
noncomputable def chanceWith (U : Finset P) (p q : P → K) (gs : List (SharedCause P K))
    (event : (P → Prop) → Prop) : K :=
  ((combinations gs).map fun o => o.1 * total U p q fun works => event (struck o.2 works)).sum

/-! ### Each group within the smallest group of the diagram that holds its members -/

/-- The parts' chances with those in `S` at `x`. -/
def setTo (S : Finset P) (x : K) (p : P → K) : P → K := fun i => if i ∈ S then x else p i

/-- Two values worked out given each combination of the groups' outcomes, times its chance, summed.
(`Evaluation._combinations` and `_mix`) -/
def conditioned (gs : List (SharedCause P K)) (p q : P → K) (f : (P → K) → (P → K) → K × K) :
    K × K :=
  (((combinations gs).map fun o => o.1 * (f (setTo o.2 0 p) (setTo o.2 1 q)).1).sum,
   ((combinations gs).map fun o => o.1 * (f (setTo o.2 0 p) (setTo o.2 1 q)).2).sum)

/-- The terms that a term is a group of. -/
def Term.members : Term P → List (Term P)
  | part _ => []
  | group _ members => members

/-- `t` is the smallest term that holds every member the diagram has of `g`, which has some. `inside`
are the diagram's parts. (`Conditioned._smallest`) -/
def Owns (inside : Finset P) (t : Term P) (g : SharedCause P K) : Prop :=
  (g.members ∩ inside).Nonempty ∧ g.members ∩ inside ⊆ t.parts.toFinset ∧
    ∀ c ∈ t.members, ¬ g.members ∩ inside ⊆ c.parts.toFinset

/-- No term of the core holds every member that the diagram has of `g`. (`SYSTEM`) -/
def SystemOwns (inside : Finset P) (terms : Finset (Term P)) (g : SharedCause P K) : Prop :=
  (g.members ∩ inside).Nonempty ∧ ∀ t ∈ terms, ¬ g.members ∩ inside ⊆ t.parts.toFinset

open Classical in
/-- A term's chances of working and of failing, each group conditioned on where it is owned.
(`Evaluation._pass`) -/
noncomputable def Term.valuesWith (gs : List (SharedCause P K)) (inside : Finset P) :
    Term P → (P → K) → (P → K) → K × K
  | part i, p, q => conditioned (gs.filter fun g => Owns inside (part i) g) p q fun p q => (p i, q i)
  | group kind members, p, q =>
      conditioned (gs.filter fun g => Owns inside (group kind members) g) p q fun p q =>
        kind.values (members.map fun t => t.valuesWith gs inside p q)

/-- The terms that a decomposition ends in. -/
noncomputable def Decomposition.terms : Decomposition P → Finset (Term P)
  | always => ∅
  | one t => {t}
  | paths family => family.biUnion id
  | graph plan => (plan.steps.map (·.1)).toFinset

/-- The parts of a decomposition. -/
noncomputable def Decomposition.parts (d : Decomposition P) : Finset P :=
  d.terms.biUnion fun t => t.parts.toFinset

open Classical in
/-- `Evaluation.system`: the reliability and the unreliability with common causes. -/
noncomputable def Decomposition.valuesWith (pivot : Finset (Finset (Term P)) → Term P)
    (gs : List (SharedCause P K)) (p q : P → K) (d : Decomposition P) : K × K :=
  let core (plan : Plan (Term P)) :=
    conditioned (gs.filter fun g => SystemOwns d.parts d.terms g) p q fun p q =>
      plan.valuesBy fun t => t.valuesWith gs d.parts p q
  match d with
  | always => (1, 0)
  | one t => t.valuesWith gs d.parts p q
  | paths family => core (planOfSets pivot family)
  | graph plan => core plan

/-! ### Independent causes, and the parts that they fail between them -/

/-- A shared cause: the members it fails, its chance of firing and that of not. (`ccf.Causes`) -/
structure Cause (P K : Type*) where
  strikes : Finset P
  fires : K
  holds : K

/-- The sets of parts that some of the causes fail between them, and the chance of each: one cause
after another, which fires or does not. (`ccf._union_outcomes`) -/
def unions (causes : List (Cause P K)) : Finset (Finset P) × (Finset P → K) :=
  causes.foldl (fun state c =>
    (state.1 ∪ state.1.image (· ∪ c.strikes), fun T =>
      (if T ∈ state.1 then state.2 T * c.holds else 0) +
        ∑ S ∈ state.1 with S ∪ c.strikes = T, state.2 S * c.fires))
    ({∅}, fun _ => 1)

/-- A group whose shared causes are independent: what they may fail between them. -/
noncomputable def SharedCause.ofIndependent (members : Finset P) (causes : List (Cause P K)) :
    SharedCause P K where
  members := members
  outcomes := (unions causes).1.toList.map fun T => ((unions causes).2 T, T)

end Defs

/-! ### Causes that exclude each other, as independent ones -/

section Exclusive

variable {P : Type*} [DecidableEq P]

/-- A group whose shared causes exclude each other: each fails its set with its own chance, and
otherwise nothing is failed. (`_outcomes_of`) -/
noncomputable def SharedCause.ofExclusive (members : Finset P) (sets : Finset (Finset P))
    (chance : Finset P → ℝ) : SharedCause P ℝ where
  members := members
  outcomes := (1 - ∑ S ∈ sets, chance S, ∅) :: sets.toList.map fun S => (chance S, S)

/-- `h` of `ccf._as_independent`: `log (1 + p / none)`, where `p` is the chance that some set
within `T` is failed and `none` that none at all is. -/
noncomputable def logWithin (sets : Finset (Finset P)) (chance : Finset P → ℝ) (T : Finset P) : ℝ :=
  Real.log (1 + (∑ S ∈ sets with S ⊆ T, chance S) / (1 - ∑ S ∈ sets, chance S))

/-- `ccf._alternating`: the sum over the subsets of `S`, with alternating signs. -/
noncomputable def alternating (h : Finset P → ℝ) (S : Finset P) : ℝ :=
  ∑ R ∈ S.powerset, (-1) ^ (S.card - R.card) * h R

/-- `ccf._as_independent`: an independent cause for each set, that fire as often between them. -/
noncomputable def apiece (sets : Finset (Finset P)) (chance : Finset P → ℝ) : List (Cause P ℝ) :=
  sets.toList.map fun S =>
    let rate := alternating (logWithin sets chance) S
    { strikes := S, fires := 1 - Real.exp (-rate), holds := Real.exp (-rate) }

end Exclusive

/-! ### The causes written out as parts of their own -/

section Written

variable {V P K C : Type*}

/-- Where what a vertex feeds is fed from once causes are written out: the last of its chain. -/
def Diagram.tail (D : Diagram V P) (strikes : P → List C) : Source V → Source (V × ℕ)
  | .input => .input
  | .vertex u => .vertex (u, (strikes (D.part u)).length)

/-- `NonRepairableRBD._ccf_expanded`: after each place of a part, a chain of one place for each
cause that strikes it, and what the place fed, the last of the chain feeds. The place `(v, 0)` is
`v`'s own, and `(v, j + 1)` its `j`-th cause's. -/
def Diagram.written [DecidableEq V] (D : Diagram V P) (strikes : P → List C) :
    Diagram (V × ℕ) (P ⊕ C) where
  vertices := D.vertices.biUnion fun v =>
    (Finset.range ((strikes (D.part v)).length + 1)).image fun j => (v, j)
  pred
    | .output => (D.pred .output).image (D.tail strikes)
    | .vertex (v, 0) => (D.pred (.vertex v)).image (D.tail strikes)
    | .vertex (v, j + 1) => {.vertex (v, j)}
  k
    | .output => D.k .output
    | .vertex (v, 0) => D.k (.vertex v)
    | .vertex (_, _ + 1) => 1
  part
    | (v, 0) => .inl (D.part v)
    | (v, j + 1) => match (strikes (D.part v))[j]? with
      | some c => .inr c
      | none => .inl (D.part v)

/-- The causes that strike a part, in their order. -/
def strikers [DecidableEq P] (causes : C → Cause P K) (all : List C) (i : P) : List C :=
  all.filter fun c => i ∈ (causes c).strikes

/-- The parts that work once the causes that fired have struck. -/
def afterCauses (strikes : P → List C) (works : P ⊕ C → Prop) : P → Prop := fun i =>
  works (.inl i) ∧ ∀ c ∈ strikes i, works (.inr c)

/-- The same group in the diagram with causes written out. -/
def SharedCause.lift (g : SharedCause P K) : SharedCause (P ⊕ C) K where
  members := g.members.map .inl
  outcomes := g.outcomes.map fun o => (o.1, o.2.map .inl)

end Written

end Repyability
