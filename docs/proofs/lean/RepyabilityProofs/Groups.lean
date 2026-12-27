import RepyabilityProofs.Definitions

/-!
# Groups of parts and their formulas

What `modular.Decomposition` calls terms: a part, or a group of terms in series, in parallel or
`k` out of `n`. `Term.values` is `Decomposition._forward`.
-/

namespace Repyability

/-- The kinds of group: `SERIES`, `PARALLEL` and `KOON` in `modular.py`. -/
inductive Kind
  | series
  | parallel
  | koon (k : ℕ)
  deriving DecidableEq

/-- A part, or a group of terms. -/
inductive Term (P : Type*)
  | part (i : P)
  | group (kind : Kind) (members : List (Term P))

/-- Two terms are the same or not. (Nothing that the calculator runs uses this.) -/
noncomputable instance {P : Type*} : DecidableEq (Term P) := Classical.decEq _

/-- How many of its `n` members a group needs: all of them, one, or `k`. -/
def Kind.need : Kind → ℕ → ℕ
  | .series, n => n
  | .parallel, _ => 1
  | .koon k, _ => k

open Classical in
/-- How many of the propositions hold. -/
noncomputable def howMany (l : List Prop) : ℕ := l.countP fun a => decide a

namespace Term

variable {P K : Type*}

/-- A part works if it is among the working ones; a group if as many members work as it needs. -/
noncomputable def Works (works : P → Prop) : Term P → Prop
  | part i => works i
  | group kind members => kind.need members.length ≤ howMany (members.map (Works works))

/-- The parts of a term, as often as they appear in it. -/
def parts : Term P → List P
  | part i => [i]
  | group _ members => (members.map parts).flatten

end Term

section Values

variable {P K : Type*} [CommSemiring K]

/-- One member more of a `k`-out-of-`n` group: `below j` is the chance that exactly `j` of the
members so far work (`j < k`), and `above` that at least `k` do. -/
def oneMore (k : ℕ) (state : (ℕ → K) × K) (r : K × K) : (ℕ → K) × K :=
  (fun j => if j = 0 then state.1 0 * r.2 else state.1 j * r.2 + state.1 (j - 1) * r.1,
   state.2 + state.1 (k - 1) * r.1)

/-- A group's chances of working and of failing, from those of its members, as
`Decomposition._forward` works them out: sums of products, side by side, nothing subtracted. -/
def Kind.values : Kind → List (K × K) → K × K
  | .series, [] => (1, 0)
  | .series, first :: rest => rest.foldl (fun a r => (a.1 * r.1, a.2 + a.1 * r.2)) first
  | .parallel, [] => (0, 1)
  | .parallel, first :: rest => rest.foldl (fun a r => (a.1 + a.2 * r.1, a.2 * r.2)) first
  | .koon k, members =>
    let state := members.foldl (oneMore k) (fun j => if j = 0 then 1 else 0, 0)
    (state.2, ∑ j ∈ Finset.range k, state.1 j)

/-- A term's chances of working and of failing. -/
def Term.values (p q : P → K) : Term P → K × K
  | part i => (p i, q i)
  | group kind members => kind.values (members.map (values p q))

/-- Every `k` in the term is from 1 to the number of members. -/
def Term.Sound {P : Type*} : Term P → Prop
  | part _ => True
  | group kind members => (∀ k, kind = .koon k → 1 ≤ k ∧ k ≤ members.length) ∧ ∀ a ∈ members.map Sound, a

/-- **The groups' formulas are right.** If no part appears twice in a term, its formulas are the
sums over the combinations in which it works, and in which it fails. -/
theorem Term.values_eq [DecidableEq P] {U : Finset P} {p q : P → K}
    (hpq : ∀ i ∈ U, p i + q i = 1) {t : Term P} (ht : t.Sound) (once : t.parts.Nodup)
    (hU : ∀ i ∈ t.parts, i ∈ U) :
    t.values p q = (total U p q t.Works, total U p q fun works => ¬ t.Works works) := sorry

end Values

end Repyability
