import RepyabilityProofs.ByNumberProof
import RepyabilityProofs.Calculate
import RepyabilityProofs.FoldProof
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Tactic.NormNum

/-!
# Small diagrams, worked through

Each with the way in which `decompose` ends for it, and its value. They show that every way of
ending is one that a diagram comes to, so that no theorem speaks of nothing.
-/

namespace Repyability

/-! ### When no rule applies -/

section NoRule

variable {V P : Type*} [DecidableEq V] [DecidableEq P]

omit [DecidableEq P] in
/-- With one vertex left, only the bypass could apply. -/
theorem no_rule_of_single {D : Diagram V (Term P)} {v : V} (h : D.vertices = {v})
    (bypass : ∀ u ∈ D.pred (.vertex v), ∃ w ∈ D.succ v, ¬ (D.k w = 1 ∧ u ∈ D.pred w)) :
    ∀ D', ¬ Rule D D' := by
  have two : ∀ (a : V) (rest : List V), rest ≠ [] → (a :: rest).Nodup →
      (∀ x ∈ a :: rest, x ∈ D.vertices ∧ D.Alone x) → False := by
    intro a rest hne hn hg
    obtain ⟨b, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
    have ha := (hg a (by simp)).1
    have hb := (hg b (by simp)).1
    rw [h, Finset.mem_singleton] at ha hb
    exact (List.nodup_cons.1 hn).1 (by simp [ha, hb])
  intro D' hr
  cases hr with
  | bypass x u hx hu hw =>
    rw [h, Finset.mem_singleton] at hx
    subst hx
    obtain ⟨w, h1, h2⟩ := bypass u (by simp [hu])
    exact h2 (hw w h1)
  | series a rest m _ hne hn hg _ => exact two a rest hne hn hg
  | parallel a rest m _ hne hn hg _ _ => exact two a rest hne hn hg
  | koon a rest m w _ _ hne hn hg _ _ => exact two a rest hne hn hg

/-- What it takes for no rule to apply to a diagram as drawn. A computer can look it through. -/
def Meshed (D : Diagram V P) : Prop :=
  (∀ v ∈ D.vertices, ∀ u ∈ D.pred (.vertex v), D.pred (.vertex v) = {u} →
    ∃ w ∈ D.succ v, ¬ (D.k w = 1 ∧ u ∈ D.pred w)) ∧
  ∀ a ∈ D.vertices, ∀ b ∈ D.vertices, a ≠ b →
    (∀ u ∈ D.vertices, u ≠ a → D.part u ≠ D.part a) →
    (∀ u ∈ D.vertices, u ≠ b → D.part u ≠ D.part b) →
    ¬ (D.succ a = {.vertex b} ∧ D.pred (.vertex b) = {.vertex a}) ∧
    ¬ (D.pred (.vertex b) = D.pred (.vertex a) ∧ D.succ b = D.succ a)

set_option synthInstance.maxSize 1000 in
set_option synthInstance.maxHeartbeats 200000 in
instance (D : Diagram V P) : Decidable (Meshed D) := by unfold Meshed; infer_instance

omit [DecidableEq P] in
theorem no_rule_of_meshed {D : Diagram V P} (h : Meshed D) : ∀ D', ¬ Rule D.asTerms D' := by
  have two : ∀ (a : V) (rest : List V), rest ≠ [] → (a :: rest).Nodup →
      (∀ x ∈ a :: rest, x ∈ D.asTerms.vertices ∧ D.asTerms.Alone x) →
      ∃ b rest', rest = b :: rest' ∧
        ¬ (D.succ a = {.vertex b} ∧ D.pred (.vertex b) = {.vertex a}) ∧
        ¬ (D.pred (.vertex b) = D.pred (.vertex a) ∧ D.succ b = D.succ a) := by
    intro a rest hne hn hg
    obtain ⟨b, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
    have alone : ∀ x ∈ a :: b :: rest, ∀ u ∈ D.vertices, u ≠ x → D.part u ≠ D.part x := by
      intro x hx u hu hux e
      exact (hg x hx).2 u hu hux (D.part x) (by simp [Diagram.asTerms, Term.parts])
        (by simp [Diagram.asTerms, Term.parts, e])
    refine ⟨b, rest, rfl, h.2 a (hg a (by simp)).1 b (hg b (by simp)).1 ?_ (alone a (by simp))
      (alone b (by simp))⟩
    rintro rfl
    simp at hn
  intro D' hr
  cases hr with
  | bypass x u hx hu hw =>
    obtain ⟨w, h1, h2⟩ := h.1 x hx u (by
      change u ∈ D.asTerms.pred (.vertex x)
      simp [hu]) hu
    exact h2 (hw w h1)
  | series a rest m _ hne hn hg hc =>
    obtain ⟨b, rest', rfl, h1, -⟩ := two a rest hne hn hg
    exact h1 (List.isChain_cons_cons.1 hc).1
  | parallel a rest m _ hne hn hg hs _ =>
    obtain ⟨b, rest', rfl, -, h2⟩ := two a rest hne hn hg
    exact h2 ⟨(hs b (by simp)).1, (hs b (by simp)).2.1⟩
  | koon a rest m w _ _ hne hn hg _ hs =>
    obtain ⟨b, rest', rfl, -, h2⟩ := two a rest hne hn hg
    exact h2 ⟨(hs b (by simp)).1, (hs b (by simp)).2.1.trans (hs a (by simp)).2.1.symm⟩

end NoRule

/-! ### The diagrams

Vertices and parts are numbers; a vertex stands for the part of its own number, but where a part is
drawn twice. -/

namespace Examples

/-- The input feeds 0, which feeds 1, which feeds the output. -/
def twoInSeries : Diagram ℕ ℕ where
  vertices := {0, 1}
  pred
    | .vertex 0 => {.input}
    | .vertex 1 => {.vertex 0}
    | .output => {.vertex 1}
    | _ => ∅
  k _ := 1
  part := id

/-- 0 and 1 side by side. -/
def twoInParallel : Diagram ℕ ℕ where
  vertices := {0, 1}
  pred
    | .vertex 0 => {.input}
    | .vertex 1 => {.input}
    | .output => {.vertex 0, .vertex 1}
    | _ => ∅
  k _ := 1
  part := id

/-- The output needs 2 of 0, 1 and 2. -/
def twoOfThree : Diagram ℕ ℕ where
  vertices := {0, 1, 2}
  pred
    | .vertex 0 => {.input}
    | .vertex 1 => {.input}
    | .vertex 2 => {.input}
    | .output => {.vertex 0, .vertex 1, .vertex 2}
    | _ => ∅
  k
    | .output => 2
    | _ => 1
  part := id

/-- The input feeds 0 and the output, and 0 feeds the output, which needs `k` of the two. -/
def pastOne (k : ℕ) : Diagram ℕ ℕ where
  vertices := {0}
  pred
    | .vertex 0 => {.input}
    | .output => {.input, .vertex 0}
    | _ => ∅
  k
    | .output => k
    | _ => 1
  part := id

/-- 0 and 1 side by side, then 3 and 4, and 2 in the middle: 0 feeds 2 and 3, 1 feeds 2 and 4, and 2
feeds 3 and 4. -/
def bridge : Diagram ℕ ℕ where
  vertices := {0, 1, 2, 3, 4}
  pred
    | .vertex 0 => {.input}
    | .vertex 1 => {.input}
    | .vertex 2 => {.vertex 0, .vertex 1}
    | .vertex 3 => {.vertex 0, .vertex 2}
    | .vertex 4 => {.vertex 1, .vertex 2}
    | .output => {.vertex 3, .vertex 4}
    | _ => ∅
  k _ := 1
  part := id

/-- Part 0 before part 1, or part 0 before part 2: part 0 is drawn twice, at 0 and at 3. -/
def drawnTwice : Diagram ℕ ℕ where
  vertices := {0, 1, 2, 3}
  pred
    | .vertex 0 => {.input}
    | .vertex 1 => {.vertex 0}
    | .vertex 3 => {.input}
    | .vertex 2 => {.vertex 3}
    | .output => {.vertex 1, .vertex 2}
    | _ => ∅
  k _ := 1
  part v := if v = 3 then 0 else v

/-- `Valid`, for diagrams over numbers whose edges all go up: a computer can look it through. -/
theorem valid_of_up {P : Type*} {D : Diagram ℕ P}
    (h : (∀ w ∈ D.targets, ∀ u ∈ D.pred w, u = .input ∨ ∃ v ∈ D.vertices, u = .vertex v) ∧
      (∀ w ∈ D.targets, 1 ≤ D.k w ∧ D.k w ≤ (D.pred w).card) ∧
      ∀ v ∈ D.vertices, ∃ w ∈ D.targets, .vertex v ∈ D.pred w) (rank : ℕ → ℕ)
    (up : ∀ v ∈ D.vertices, ∀ u ∈ D.vertices, .vertex u ∈ D.pred (.vertex v) → rank u < rank v) :
    D.Valid := by
  have closed : ∀ w ∈ D.targets, ∀ u, .vertex u ∈ D.pred w → u ∈ D.vertices := by
    intro w hw u hu
    rcases h.1 w hw _ hu with e | ⟨v, hv, e⟩
    · cases e
    · exact Source.vertex.inj e ▸ hv
  exact ⟨closed, fun w hw => (h.2.1 w hw).1, fun w hw => (h.2.1 w hw).2, h.2.2, rank,
    fun v hv u hu => up v hv u (closed _ (by simpa using hv) u hu) hu⟩

example : twoInSeries.Valid := valid_of_up (by decide) id (by decide)
example : twoInParallel.Valid := valid_of_up (by decide) id (by decide)
example : twoOfThree.Valid := valid_of_up (by decide) id (by decide)
example : (pastOne 1).Valid := valid_of_up (by decide) id (by decide)
example : (pastOne 2).Valid := valid_of_up (by decide) id (by decide)
theorem bridge_valid : bridge.Valid := valid_of_up (by decide) id (by decide)
theorem drawnTwice_valid : drawnTwice.Valid :=
  valid_of_up (by decide) (fun v => if v = 3 then 0 else v + 1) (by decide)

/-- A vertex of a diagram as drawn is alone if no other stands for its part. -/
theorem alone {D : Diagram ℕ ℕ} {l : List ℕ}
    (h : ∀ v ∈ l, v ∈ D.vertices ∧ ∀ u ∈ D.vertices, u ≠ v → D.part u ≠ D.part v) :
    ∀ v ∈ l, v ∈ D.asTerms.vertices ∧ D.asTerms.Alone v := by
  refine fun v hv => ⟨(h v hv).1, fun u hu huv i hi hi' => (h v hv).2 u hu huv ?_⟩
  simp only [Diagram.asTerms, Term.parts, List.mem_singleton] at hi hi'
  rw [← hi, ← hi']

/-! ### How each ends -/

theorem twoInSeries_ends :
    Decomposes twoInSeries (.one (.group .series [.part 0, .part 1])) := by
  have h := Decomposes.one (D := twoInSeries) _ 2
    (.single (.series twoInSeries.asTerms 0 [1] 2 (by decide) (by simp) (by simp)
      (alone (by decide)) (by simpa using by decide)))
    (by decide) (no_rule_of_single (v := 2) (by decide) (by decide))
  simpa [Diagram.tidied, Diagram.replace, Diagram.asTerms, opened, Term.tidy, twoInSeries] using h

theorem twoInParallel_ends :
    Decomposes twoInParallel (.one (.group .parallel [.part 0, .part 1])) := by
  have h := Decomposes.one (D := twoInParallel) _ 2
    (.single (.parallel twoInParallel.asTerms 0 [1] 2 (by decide) (by simp) (by simp)
      (alone (by decide)) (by decide) (by decide)))
    (by decide) (no_rule_of_single (v := 2) (by decide) (by decide))
  simpa [Diagram.tidied, Diagram.replace, Diagram.asTerms, opened, Term.tidy, twoInParallel] using h

theorem twoOfThree_ends :
    Decomposes twoOfThree (.one (.group (.koon 2) [.part 0, .part 1, .part 2])) := by
  have h := Decomposes.one (D := twoOfThree) _ 3
    (.single (.koon twoOfThree.asTerms 0 [1, 2] 3 .output (by decide) (by decide) (by simp)
      (by simp) (alone (by decide)) (by decide) (by decide)))
    (by decide) (no_rule_of_single (v := 3) (by decide) (by decide))
  simpa [Diagram.tidied, Diagram.replace, Diagram.withK, Diagram.asTerms, opened, Term.tidy,
    twoOfThree] using h

/-- The output needs one of the input and 0: 0 can never matter. -/
theorem pastOne_ends_always : Decomposes (pastOne 1) .always :=
  .always _ (.single (.bypass (pastOne 1).asTerms 0 .input (by decide) (by decide) (by decide)))
    (by decide)

/-- The output needs both: no rule applies, and 0 is the system. -/
theorem pastOne_ends_one : Decomposes (pastOne 2) (.one (.part 0)) := by
  have h := Decomposes.one (D := pastOne 2) (pastOne 2).asTerms 0 .refl (by decide)
    (no_rule_of_meshed (by decide))
  simpa [Diagram.tidied, Diagram.asTerms, Term.tidy, pastOne] using h

/-- No rule applies to a bridge, and it ends in both of the ways for a core. -/
theorem bridge_ends : (∀ D', ¬ Rule bridge.asTerms D') ∧
    (∃ family, SystemPathSets bridge.asTerms.tidied family ∧
      Decomposes bridge (.paths (named bridge.asTerms.tidied family))) ∧
    Decomposes bridge (.graph (planOfGraph bridge.asTerms.tidied [0, 1, 2, 3, 4])) := by
  refine ⟨no_rule_of_meshed (by decide), ?_, .graph _ _ .refl (topological_of_isOrdered ?_)⟩
  · obtain ⟨-, family, h⟩ := exists_order_and_paths bridge_valid .refl
    exact ⟨family, h, .paths _ _ .refl h⟩
  · decide

/-- Nor does any to a part drawn twice before two others: neither place can go into a group. -/
theorem drawnTwice_ends : (∀ D', ¬ Rule drawnTwice.asTerms D') ∧
    (∃ family, SystemPathSets drawnTwice.asTerms.tidied family ∧
      Decomposes drawnTwice (.paths (named drawnTwice.asTerms.tidied family))) ∧
    Decomposes drawnTwice (.graph (planOfGraph drawnTwice.asTerms.tidied [0, 1, 3, 2])) := by
  refine ⟨no_rule_of_meshed (by decide), ?_, .graph _ _ .refl (topological_of_isOrdered ?_)⟩
  · obtain ⟨-, family, h⟩ := exists_order_and_paths drawnTwice_valid .refl
    exact ⟨family, h, .paths _ _ .refl h⟩
  · decide

/-! ### And what it gives -/

section Values

variable {K : Type*} [CommSemiring K] (pivot : Finset (Finset (Term ℕ)) → Term ℕ) (p q : ℕ → K)

example : (Decomposition.one (.group .series [.part 0, .part 1])).values pivot p q =
    (p 0 * p 1, q 0 + p 0 * q 1) := by
  simp [Decomposition.values, Term.values, Kind.values]

example : (Decomposition.one (.group .parallel [.part 0, .part 1])).values pivot p q =
    (p 0 + q 0 * p 1, q 0 * q 1) := by
  simp [Decomposition.values, Term.values, Kind.values]

example : (Decomposition.one (.group (.koon 2) [.part 0, .part 1, .part 2])).values pivot p q =
    (p 0 * p 1 + (q 0 * p 1 + p 0 * q 1) * p 2,
      q 0 * q 1 * q 2 + ((q 0 * p 1 + p 0 * q 1) * q 2 + q 0 * q 1 * p 2)) := by
  simp [Decomposition.values, Term.values, Kind.values, oneMore, Finset.sum_range_succ]
  ring_nf
  simp

example : (Decomposition.always).values pivot p q = (1, 0) := rfl

example : (Decomposition.one (.part 0)).values pivot p q = (p 0, q 0) := by
  simp [Decomposition.values, Term.values]

end Values

/-- Every part of the bridge with chance 9/10: both ways give 0.97848. -/
theorem bridge_value {pivot : Finset (Finset (Term ℕ)) → Term ℕ} (hp : Pivots pivot)
    {d : Decomposition ℕ} (h : Decomposes bridge d) :
    d.values pivot (fun _ => (9 / 10 : ℚ)) (fun _ => 1 / 10) = (97848 / 100000, 2152 / 100000) := by
  obtain ⟨h1, h2⟩ := eq_back (K := ℚ) (p := fun _ => 9 / 10) (q := fun _ => 1 / 10)
    (topological_of_isOrdered (D := bridge) (order := [0, 1, 2, 3, 4]) (by decide))
  rw [values_eq bridge_valid h hp fun _ _ => by norm_num, h1, h2]
  decide +kernel

/-- And of the diagram with a part drawn twice: 0.9 (1 - 0.1 ^ 2) = 0.891. -/
theorem drawnTwice_value {pivot : Finset (Finset (Term ℕ)) → Term ℕ} (hp : Pivots pivot)
    {d : Decomposition ℕ} (h : Decomposes drawnTwice d) :
    d.values pivot (fun _ => (9 / 10 : ℚ)) (fun _ => 1 / 10) = (891 / 1000, 109 / 1000) := by
  obtain ⟨h1, h2⟩ := eq_back (K := ℚ) (p := fun _ => 9 / 10) (q := fun _ => 1 / 10)
    (topological_of_isOrdered (D := drawnTwice) (order := [0, 1, 3, 2]) (by decide))
  rw [values_eq drawnTwice_valid h hp fun _ _ => by norm_num, h1, h2]
  decide +kernel

/-! ### Counting how many are struck -/

/-- Two of three parts are needed. Each fails on its own with chance 1/10, and a cause strikes any
given two of them with 1/50, and all three with 1/25. So none is struck with 9/10, one alone never
is, and with two struck or three the system is down: 9/10 (0.9 ^ 3 + 3 0.9 ^ 2 0.1) = 0.8748. -/
theorem counted_value :
    byNumber (fun _ : Fin 3 => some ()) (fun _ => 3) (fun _ n => [1 / 25, 3 / 50, 0, 9 / 10].getD n 0)
      (fun _ => (9 / 10 : ℚ)) (fun _ => 1 / 10) [0, 1, 2]
      (fun works => works 0 ∧ works 1 ∨ works 0 ∧ works 2 ∨ works 1 ∧ works 2) (fun _ => 0) =
      8748 / 10000 := by
  simp [byNumber, among, given, Finset.sum_range_succ]
  norm_num

end Examples

end Repyability
