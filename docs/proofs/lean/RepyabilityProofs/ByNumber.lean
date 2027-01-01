import RepyabilityProofs.CommonCause
import Mathlib.Algebra.Field.Basic

/-!
# Large common-cause groups: how many members are struck, and not which

`_ccf_counted.py`. A group's causes treat its members alike: each set of `u` members is the one that
they strike between them with the same chance, whichever members it holds (`SharedCause.Alike`). So
the package keeps the chance of each number of members struck, `m + 1` chances for `m` members, and
not that of each of the `2 ^ m` sets.

Where the causes exclude each other, the chances are what is given (`SharedCause.ofEach`). Where they
are independent, `struckJust` is how the chances follow from theirs, one member after another
(`struck_counts`). `byNumber` is how a diagram is worked out from them, its parts decided in turn
(`Layers.back`). `ByNumberProof.lean` proves that these give what is meant: `struckJust_alike` and
`byNumber_eq`.
-/

namespace Repyability

section Defs

variable {P G K : Type*} [DecidableEq P] [DecidableEq G]

/-- The group's causes treat its members alike: what they strike between them is each set of `u`
members with the chance `each u`. -/
def SharedCause.Alike [CommSemiring K] (g : SharedCause P K) (each : ℕ → K) : Prop :=
  ∀ f : Finset P → K,
    (g.outcomes.map fun o => o.1 * f o.2).sum = ∑ S ∈ g.members.powerset, each S.card * f S

/-- A group whose causes exclude each other: each set of `u` of its members is the one struck with the
chance `each u`, and none is with `each 0`. (`_SpecificSets._split`) -/
noncomputable def SharedCause.ofEach (members : Finset P) (each : ℕ → K) : SharedCause P K where
  members := members
  outcomes := members.powerset.toList.map fun S => (each S.card, S)

/-- The independent causes of a group: one for each set of its members, which has not struck with the
chance `holds k` where the set is of `k`. (That of no member strikes nothing.) -/
noncomputable def causesAlike [CommRing K] (holds : ℕ → K) (members : Finset P) :
    List (Cause P K) :=
  members.powerset.toList.map fun S =>
    { strikes := S, fires := 1 - holds S.card, holds := holds S.card }

/-- How many pairs of sets, of `a` and of `b` of `n` members, hold all `n` of them between them.
(`_covers`) -/
def covers (n a b : ℕ) : ℕ := if n ≤ a + b then n.choose a * a.choose (a + b - n) else 0

/-- The chance that the causes of `v` given members still to be taken, and of any of the `n` taken,
strike `u` given ones of these, and no other. (`struck_counts`, its `just[v, u]`) -/
def struckJust [CommRing K] (holds : ℕ → K) : ℕ → ℕ → ℕ → K
  | 0, _, _ => 1
  | n + 1, v, u =>
    if u ≤ n then
      struckJust holds n v u * ∏ j ∈ Finset.range (n + 1), holds (v + 1 + j) ^ n.choose j
    else
      ∑ a ∈ Finset.range (n + 1), struckJust holds n v a *
        ∑ b ∈ Finset.range (n + 1), covers n a b *
          (struckJust holds n (v + 1) b * if b = 0 then 1 - holds (v + 1) else 1)

/-- How many of a group's members are among some parts. -/
def among (group : P → Option G) (g : G) (parts : List P) : ℕ := parts.countP (group · = some g)

open Classical in
/-- **The parts decided in turn.** Each works with `p` and fails with `q` on its own, and fails where
its group's causes strike it. `spared g` members of a group still to be decided are not struck: the
next is one of them with the chance `spared g / left`, which leaves one fewer. At the first of a
group's members to be decided, what comes is summed over how many are not struck, `chances g n` the
chance of `n`. (`Layers._steps`) -/
noncomputable def byNumber [Field K] (group : P → Option G) (size : G → ℕ) (chances : G → ℕ → K)
    (p q : P → K) : List P → ((P → Prop) → Prop) → (G → ℕ) → K
  | [], event, _ => if event fun _ => False then 1 else 0
  | i :: rest, event, spared =>
    let works := byNumber group size chances p q rest fun on => event (given i True on)
    let fails := byNumber group size chances p q rest fun on => event (given i False on)
    match group i with
    | none => p i * works spared + q i * fails spared
    | some g =>
      let left := among group g rest + 1
      let of (n : ℕ) :=
        (n / left : K) * (p i * works (Function.update spared g (n - 1)) +
          q i * fails (Function.update spared g (n - 1))) +
        (1 - n / left) * fails (Function.update spared g n)
      if left = size g then ∑ n ∈ Finset.range (size g + 1), chances g n * of n else of (spared g)

end Defs

end Repyability
