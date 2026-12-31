import RepyabilityProofs.Method

/-!
# Minimal path sets and cut sets

A path set is a set of parts that make the system work all by themselves, and a cut set one that
stops it all by themselves. They are minimal when no smaller one within them does.

The first part says what they are. The second is how RePyability lists them:
`modular.Decomposition.path_sets` and `cut_sets`, `bdd.path_sets` and `shannon._minimal_cut_sets`.
`CutSetsProof.lean` proves that the lists are right: `sets_eq`, `works_iff_path_set`,
`fails_iff_cut_set` and, with parts that always work folded out, `fold_sets_eq`; and that the counts
are: `count_eq`.
-/

namespace Repyability

/-! ### What they are -/

section Meaning

variable {P : Type*}

/-- **A minimal path set**: the system works with these parts alone, and with no fewer of them. -/
def IsMinPath (E : (P → Prop) → Prop) (S : Finset P) : Prop :=
  E (· ∈ S) ∧ ∀ T ⊂ S, ¬ E (· ∈ T)

/-- **A minimal cut set**: the system fails with these parts alone failed, and with no fewer. -/
def IsMinCut (E : (P → Prop) → Prop) (S : Finset P) : Prop :=
  ¬ E (· ∉ S) ∧ ∀ T ⊂ S, E (· ∉ T)

end Meaning

/-! ### How they are listed

Each is written once for both, `paths` saying which: `modular._families(paths)`. -/

section Lists

variable {X P : Type*} [DecidableEq X] [DecidableEq P]

/-- `modular._joint`: one set from each family, joined, in every combination. -/
def joint (C : Finset X) (sets : X → Finset (Finset P)) : Finset (Finset P) :=
  (C.pi sets).image fun choice => C.attach.biUnion fun t => choice t.1 t.2

/-- Every way to choose `k` of the families (`itertools.combinations`), and one set from each. -/
def combos : ℕ → List (Finset (Finset P)) → Finset (Finset P)
  | 0, _ => {∅}
  | _ + 1, [] => ∅
  | k + 1, family :: rest =>
    (family.biUnion fun S => (combos k rest).image (S ∪ ·)) ∪ combos (k + 1) rest

/-- How many members a set of the group needs one of: to work, as many as the group does, and to
stop it, enough to leave too few. -/
def Kind.size (paths : Bool) (kind : Kind) (n : ℕ) : ℕ :=
  if paths then kind.need n else n - kind.need n + 1

/-- `modular._families`: a term's sets. (The Python writes out the cases of one member, whose sets
are the members' together, and of every member.) -/
def Term.sets (paths : Bool) : Term P → Finset (Finset P)
  | part i => {{i}}
  | group kind members => combos (kind.size paths members.length) (members.map (sets paths))

/-- What a step makes of the sets of its branches: those of the one as they are, and those of the
other with the step's own term, but for the ones that are there already. -/
def grown (x : X) (other same : Finset (Finset X)) : Finset (Finset X) :=
  same ∪ (other \ same).image (insert x)

/-- `bdd.path_sets` and `shannon._minimal_cut_sets`: the sets of terms, step by step. -/
def Plan.sets (paths : Bool) (plan : Plan X) : Finset (Finset X) :=
  if paths then (slots grown ∅ {∅} plan.steps).getD plan.root ∅
  else (slots (fun x active inactive => grown x inactive active) {∅} ∅ plan.steps).getD
    plan.root {∅}

/-- `modular.Decomposition._sets`: a core's sets of terms, with every combination of the sets of
those terms in their place. -/
noncomputable def Decomposition.sets (pivot : Finset (Finset (Term P)) → Term P) (paths : Bool) :
    Decomposition P → Finset (Finset P)
  | always => if paths then {∅} else ∅
  | one t => t.sets paths
  | .paths family =>
    (if paths then family else (planOfSets pivot family).sets false).biUnion fun C =>
      joint C (Term.sets paths)
  | graph plan => (plan.sets paths).biUnion fun C => joint C (Term.sets paths)

/-! ### How they are counted, without listing them -/

/-- The products of every `k` of the numbers, summed. -/
def chooseSum : ℕ → List ℕ → ℕ
  | 0, _ => 1
  | _ + 1, [] => 0
  | k + 1, n :: rest => n * chooseSum k rest + chooseSum (k + 1) rest

/-- `modular.Decomposition.count_sets`, for a term. -/
def Term.count (paths : Bool) : Term P → ℕ
  | part _ => 1
  | group kind members => chooseSum (kind.size paths members.length) (members.map (count paths))

/-- `modular.Decomposition.count_sets`. -/
noncomputable def Decomposition.count (pivot : Finset (Finset (Term P)) → Term P) (paths : Bool) :
    Decomposition P → ℕ
  | always => if paths then 1 else 0
  | one t => t.count paths
  | .paths family => ∑ C ∈ if paths then family else (planOfSets pivot family).sets false,
      ∏ t ∈ C, t.count paths
  | graph plan => ∑ C ∈ plan.sets paths, ∏ t ∈ C, t.count paths

end Lists

end Repyability
