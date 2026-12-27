import RepyabilityProofs.Groups
import Mathlib.Logic.Relation
import Mathlib.Data.List.Chain

/-!
# The four rules of `modular._Reduction`

Each vertex of a reduced diagram stands for a term. A rule puts one vertex in place of a group of
them, or leaves out one that can never matter.
-/

namespace Repyability

variable {V P : Type*} [DecidableEq V]

namespace Diagram

/-- The diagram with a term in place of each part. -/
def asTerms (D : Diagram V P) : Diagram V (Term P) :=
  { vertices := D.vertices, pred := D.pred, k := D.k, part := fun v => .part (D.part v) }

/-- The system works, for a diagram of terms. -/
def TermsWork (D : Diagram V (Term P)) (works : P → Prop) : Prop :=
  D.Works fun t => t.Works works

/-- What a vertex has an edge to. -/
def succ {X : Type*} (D : Diagram V X) (v : V) : Finset (Target V) :=
  D.targets.filter fun w => .vertex v ∈ D.pred w

/-- Vertex `m` in place of the vertices `gone`, with the predecessors and the `k` of vertex `a`:
whatever one of them fed, `m` feeds. (`_Reduction._replace`) -/
def replace {X : Type*} (D : Diagram V X) (gone : List V) (m a : V) (x : X) : Diagram V X where
  vertices := insert m (D.vertices.filter (· ∉ gone))
  pred w :=
    if w = .vertex m then D.pred (.vertex a)
    else if ∃ g ∈ gone, .vertex g ∈ D.pred w then
      insert (.vertex m) ((D.pred w).filter fun u => ∀ g ∈ gone, u ≠ .vertex g)
    else D.pred w
  k w := if w = .vertex m then D.k (.vertex a) else D.k w
  part v := if v = m then x else D.part v

/-- The diagram without vertex `v`. -/
def without {X : Type*} (D : Diagram V X) (v : V) : Diagram V X :=
  { D with
    vertices := D.vertices.erase v
    pred := fun w => (D.pred w).erase (.vertex v) }

/-- The diagram with another `k` at `w`. -/
def withK {X : Type*} (D : Diagram V X) (w : Target V) (k : ℕ) : Diagram V X :=
  { D with k := fun w' => if w' = w then k else D.k w' }

/-- No other vertex has a part of `v`'s term. (A part drawn in several places is never alone:
`_Reduction.pinned`.) -/
def Alone (D : Diagram V (Term P)) (v : V) : Prop :=
  ∀ u ∈ D.vertices, u ≠ v → ∀ i ∈ (D.part v).parts, i ∉ (D.part u).parts

end Diagram

/-- The members of a new series or parallel group: a member that is itself a group of that kind
gives its members. (`_Reduction._module`) -/
def opened (kind : Kind) (terms : List (Term P)) : List (Term P) :=
  terms.flatMap fun
    | .part i => [.part i]
    | .group kind' members => if kind' = kind then members else [.group kind' members]

open Diagram in
/-- One use of one rule, on any vertices that meet its condition. `m` is a new vertex. -/
inductive Rule : Diagram V (Term P) → Diagram V (Term P) → Prop
  /-- A vertex can never matter if its only predecessor also feeds everything it feeds, each of
  which needs one predecessor. (`_bypass`) -/
  | bypass (D : Diagram V (Term P)) (v : V) (u : Source V) : v ∈ D.vertices →
      D.pred (.vertex v) = {u} → (∀ w ∈ D.succ v, D.k w = 1 ∧ u ∈ D.pred w) →
      Rule D (D.without v)
  /-- A chain: each vertex's only successor has it as its only predecessor. (`_series`) -/
  | series (D : Diagram V (Term P)) (a : V) (rest : List V) (m : V) : m ∉ D.vertices →
      (a :: rest).Nodup → (∀ v ∈ a :: rest, v ∈ D.vertices ∧ D.Alone v) →
      (a :: rest).IsChain (fun u v => D.succ u = {.vertex v} ∧ D.pred (.vertex v) = {.vertex u}) →
      Rule D (D.replace (a :: rest) m a
        (.group .series (opened .series ((a :: rest).map D.part))))
  /-- Vertices with the same predecessors, successors and `k`, whose successors each need one.
  (`_parallel`) -/
  | parallel (D : Diagram V (Term P)) (a : V) (rest : List V) (m : V) : m ∉ D.vertices →
      (a :: rest).Nodup → (∀ v ∈ a :: rest, v ∈ D.vertices ∧ D.Alone v) →
      (∀ v ∈ rest, D.pred (.vertex v) = D.pred (.vertex a) ∧ D.succ v = D.succ a ∧
        D.k (.vertex v) = D.k (.vertex a)) →
      (∀ w ∈ D.succ a, D.k w = 1) →
      Rule D (D.replace (a :: rest) m a
        (.group .parallel (opened .parallel ((a :: rest).map D.part))))
  /-- All the predecessors of `w`, with the same predecessors and `k`, that feed only `w`.
  (`_koon`) -/
  | koon (D : Diagram V (Term P)) (a : V) (rest : List V) (m : V) (w : Target V) :
      m ∉ D.vertices → w ∈ D.targets → (a :: rest).Nodup →
      (∀ v ∈ a :: rest, v ∈ D.vertices ∧ D.Alone v) →
      D.pred w = ((a :: rest).map Source.vertex).toFinset →
      (∀ v ∈ a :: rest, D.pred (.vertex v) = D.pred (.vertex a) ∧ D.succ v = {w} ∧
        D.k (.vertex v) = D.k (.vertex a)) →
      Rule D ((D.replace (a :: rest) m a
        (.group (.koon (D.k w)) ((a :: rest).map D.part))).withK w 1)

/-- Any rules, in any order, any number of times. -/
abbrev Rules : Diagram V (Term P) → Diagram V (Term P) → Prop := Relation.ReflTransGen Rule

/-- What holds of the terms at every point of a reduction. No part appears twice in a term, and
two vertices have the same single part or no part in common. -/
structure Diagram.Separate (D : Diagram V (Term P)) : Prop where
  sound : ∀ v ∈ D.vertices, (D.part v).Sound
  once : ∀ v ∈ D.vertices, (D.part v).parts.Nodup
  apart : ∀ u ∈ D.vertices, ∀ v ∈ D.vertices,
    D.part u = D.part v ∨ ∀ i ∈ (D.part u).parts, i ∉ (D.part v).parts

/-- **The rules change nothing.** Whatever rules are applied to a valid diagram, in any order, the
system works in exactly the same combinations. What is left is a valid diagram too, and its terms
are separate. -/
theorem rules_change_nothing {D : Diagram V P} (hD : D.Valid) {D' : Diagram V (Term P)}
    (h : Rules D.asTerms D') :
    (∀ works, D'.TermsWork works ↔ D.Works works) ∧ D'.Valid ∧ D'.Separate := sorry

end Repyability
