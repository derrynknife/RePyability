import RepyabilityProofs.Definitions
import Mathlib.Data.List.Sort

/-!
# Counting reached predecessors

`Reached` and `Works` as counts, and what a pass through a topological order keeps.
-/

namespace Repyability

namespace Diagram

variable {V P : Type*} {D : Diagram V P} {works : P → Prop}

open Classical in
/-- How many of the predecessors of `w` have `R`. -/
noncomputable def among (D : Diagram V P) (R : Source V → Prop) (w : Target V) : ℕ :=
  ((D.pred w).filter R).card

theorem among_congr {R R' : Source V → Prop} {w : Target V}
    (h : ∀ u ∈ D.pred w, (R u ↔ R' u)) : D.among R w = D.among R' w := by
  classical
  unfold among
  congr 1
  exact Finset.filter_congr h

theorem exists_iff_le_among {R : Source V → Prop} {w : Target V} {k : ℕ} :
    (∃ some ⊆ D.pred w, k ≤ some.card ∧ ∀ u ∈ some, R u) ↔ k ≤ D.among R w := by
  classical
  constructor
  · rintro ⟨S, hS, hk, h⟩
    exact hk.trans (Finset.card_le_card fun u hu => Finset.mem_filter.2 ⟨hS hu, h u hu⟩)
  · intro h
    exact ⟨_, Finset.filter_subset _ _, h, fun u hu => (Finset.mem_filter.1 hu).2⟩

theorem reached_vertex {v : V} : D.Reached works (.vertex v) ↔
    works (D.part v) ∧ D.k (.vertex v) ≤ D.among (D.Reached works) (.vertex v) := by
  rw [← exists_iff_le_among]
  constructor
  · intro h
    cases h with
    | vertex _ S hw hS hk h => exact ⟨hw, S, hS, hk, h⟩
  · rintro ⟨hw, S, hS, hk, h⟩
    exact .vertex v S hw hS hk h

theorem works_iff : D.Works works ↔ D.k .output ≤ D.among (D.Reached works) .output :=
  exists_iff_le_among

theorem mem_targets [DecidableEq V] {w : Target V} :
    w ∈ D.targets ↔ w = .output ∨ ∃ v ∈ D.vertices, w = .vertex v := by
  simp [targets, eq_comm]

@[simp] theorem output_mem_targets [DecidableEq V] : (.output : Target V) ∈ D.targets := by
  simp [mem_targets]

@[simp] theorem vertex_mem_targets [DecidableEq V] {v : V} :
    .vertex v ∈ D.targets ↔ v ∈ D.vertices := by
  simp [mem_targets]

/-- What is reached is the only answer to the equations that a diagram without cycles gives. -/
theorem reached_unique [DecidableEq V] (hD : D.Valid) {R : Source V → Prop} (hin : R .input)
    (hv : ∀ v ∈ D.vertices,
      (R (.vertex v) ↔ works (D.part v) ∧ D.k (.vertex v) ≤ D.among R (.vertex v))) :
    ∀ v ∈ D.vertices, (R (.vertex v) ↔ D.Reached works (.vertex v)) := by
  obtain ⟨rank, hr⟩ := hD.acyclic
  intro v
  induction h : rank v using Nat.strong_induction_on generalizing v with
  | _ n ih =>
    intro hvD
    rw [hv v hvD, reached_vertex, among_congr]
    rintro (_ | u) hu
    · exact iff_of_true hin .input
    · exact ih _ (h ▸ hr v hvD u hu) u rfl (hD.closed _ (by simpa using hvD) u hu)

/-- And so is whether the system works. -/
theorem works_unique [DecidableEq V] (hD : D.Valid) {R : Source V → Prop} (hin : R .input)
    (hv : ∀ v ∈ D.vertices,
      (R (.vertex v) ↔ works (D.part v) ∧ D.k (.vertex v) ≤ D.among R (.vertex v))) :
    D.k .output ≤ D.among R .output ↔ D.Works works := by
  rw [works_iff, among_congr]
  rintro (_ | u) hu
  · exact iff_of_true hin .input
  · exact reached_unique hD hin hv u (hD.closed _ (by simp) u hu)

/-! ### A pass through the vertices -/

/-- How many of the predecessors of `w` are reached, of the input and the vertices `done`. -/
noncomputable def soFar (D : Diagram V P) (works : P → Prop) (done : List V) (w : Target V) : ℕ :=
  D.among (fun u => D.Reached works u ∧ (u = .input ∨ ∃ v ∈ done, u = .vertex v)) w

theorem soFar_nil [DecidableEq V] {w : Target V} :
    D.soFar works [] w = if .input ∈ D.pred w then 1 else 0 := by
  classical
  unfold soFar among
  split_ifs with h
  · rw [Finset.card_eq_one]
    refine ⟨.input, ?_⟩
    ext u
    simp only [Finset.mem_filter, List.not_mem_nil, false_and, exists_false, or_false,
      Finset.mem_singleton]
    exact ⟨fun h => h.2.2, fun e => by subst e; exact ⟨h, .input, rfl⟩⟩
  · rw [Finset.card_eq_zero]
    ext u
    simp only [Finset.mem_filter, List.not_mem_nil, false_and, exists_false, or_false,
      Finset.notMem_empty, iff_false, not_and]
    rintro hu - rfl
    exact h hu

open Classical in
theorem soFar_cons {done : List V} {v : V} (hv : v ∉ done) {w : Target V} :
    D.soFar works (v :: done) w = D.soFar works done w +
      if .vertex v ∈ D.pred w ∧ D.Reached works (.vertex v) then 1 else 0 := by
  unfold soFar among
  split_ifs with h
  · rw [← Finset.card_insert_of_notMem (a := Source.vertex v)]
    · congr 1
      ext u
      simp only [Finset.mem_filter, List.mem_cons, Finset.mem_insert]
      constructor
      · rintro ⟨hu, hr, rfl | ⟨x, rfl | hx, rfl⟩⟩
        · exact .inr ⟨hu, hr, .inl rfl⟩
        · exact .inl rfl
        · exact .inr ⟨hu, hr, .inr ⟨x, hx, rfl⟩⟩
      · rintro (rfl | ⟨hu, hr, rfl | ⟨x, hx, rfl⟩⟩)
        · exact ⟨h.1, h.2, .inr ⟨v, .inl rfl, rfl⟩⟩
        · exact ⟨hu, hr, .inl rfl⟩
        · exact ⟨hu, hr, .inr ⟨x, .inr hx, rfl⟩⟩
    · simp [hv]
  · rw [add_zero]
    congr 1
    ext u
    simp only [Finset.mem_filter, List.mem_cons]
    constructor
    · rintro ⟨hu, hr, rfl | ⟨x, rfl | hx, rfl⟩⟩
      · exact ⟨hu, hr, .inl rfl⟩
      · exact absurd ⟨hu, hr⟩ h
      · exact ⟨hu, hr, .inr ⟨x, hx, rfl⟩⟩
    · rintro ⟨hu, hr, rfl | ⟨x, hx, rfl⟩⟩
      · exact ⟨hu, hr, .inl rfl⟩
      · exact ⟨hu, hr, .inr ⟨x, .inr hx, rfl⟩⟩

theorem soFar_eq {done : List V} {w : Target V} (h : ∀ u, .vertex u ∈ D.pred w → u ∈ done) :
    D.soFar works done w = D.among (D.Reached works) w := by
  refine among_congr ?_
  rintro (_ | u) hu
  · simp
  · simp [h u hu]

theorem reached_iff_soFar {done : List V} {v : V}
    (h : ∀ u, .vertex u ∈ D.pred (.vertex v) → u ∈ done) :
    D.Reached works (.vertex v) ↔
      works (D.part v) ∧ D.k (.vertex v) ≤ D.soFar works done (.vertex v) := by
  rw [reached_vertex, soFar_eq h]

theorem works_iff_soFar {done : List V} (h : ∀ u, .vertex u ∈ D.pred .output → u ∈ done) :
    D.Works works ↔ D.k .output ≤ D.soFar works done .output := by
  rw [works_iff, soFar_eq h]

/-- What is left of a topological order, `done` being decided. -/
def Remaining (D : Diagram V P) : List V → List V → Prop
  | done, [] => ∀ u, .vertex u ∈ D.pred .output → u ∈ done
  | done, v :: later => v ∉ done ∧ (∀ u, .vertex u ∈ D.pred (.vertex v) → u ∈ done) ∧
      Remaining D (v :: done) later

theorem Remaining.notMem {later : List V} : ∀ {done : List V}, D.Remaining done later →
    ∀ v ∈ later, v ∉ done := by
  induction later with
  | nil => simp
  | cons a l ih =>
    rintro done ⟨h, -, hl⟩ v hv
    rcases List.mem_cons.1 hv with rfl | hv
    · exact h
    · exact fun hd => ih hl v hv (List.mem_cons_of_mem _ hd)

theorem Remaining.nodup {later : List V} : ∀ {done : List V}, D.Remaining done later →
    later.Nodup := by
  induction later with
  | nil => simp
  | cons a l ih =>
    rintro done ⟨h, -, hl⟩
    exact List.nodup_cons.2 ⟨fun ha => hl.notMem a ha (by simp), ih hl⟩

theorem Topological.remaining [DecidableEq V] {order : List V} (h : D.Topological order) :
    D.Remaining [] order := by
  suffices ∀ later before, order = before ++ later → D.Remaining before.reverse later from
    this order [] rfl
  intro later
  induction later with
  | nil =>
    rintro before rfl u hu
    simpa using h.output u hu
  | cons v l ih =>
    rintro before rfl
    refine ⟨?_, fun u hu => by simpa using h.after before v l rfl u hu, ?_⟩
    · have := h.nodup
      rw [List.nodup_append] at this
      intro hv
      exact this.2.2 v (by simpa using hv) v (by simp) rfl
    · simpa using ih (before ++ [v]) (by simp)

theorem Remaining.topological [DecidableEq V] {order : List V} (h : D.Remaining [] order)
    (all : order.toFinset = D.vertices) : D.Topological order := by
  have key : ∀ later done, D.Remaining done later →
      (∀ before v l, later = before ++ v :: l →
        ∀ u, .vertex u ∈ D.pred (.vertex v) → u ∈ done ∨ u ∈ before) ∧
      ∀ u, .vertex u ∈ D.pred .output → u ∈ done ∨ u ∈ later := by
    intro later
    induction later with
    | nil => exact fun done h => ⟨by simp, fun u hu => .inl (h u hu)⟩
    | cons a l ih =>
      rintro done ⟨-, ha, hl⟩
      obtain ⟨h1, h2⟩ := ih _ hl
      refine ⟨?_, fun u hu => ?_⟩
      · rintro (_ | ⟨b, before⟩) v l' e u hu
        · simp only [List.nil_append, List.cons.injEq] at e
          exact .inl (ha u (e.1 ▸ hu))
        · simp only [List.cons_append, List.cons.injEq] at e
          have := h1 before v l' e.2 u hu
          rw [← e.1]
          simp only [List.mem_cons] at this ⊢
          tauto
      · have := h2 u hu
        simp only [List.mem_cons] at this ⊢
        tauto
  obtain ⟨h1, h2⟩ := key order [] h
  exact ⟨h.nodup, all, fun b v l e u hu => by simpa using h1 b v l e u hu,
    fun u hu => by simpa using h2 u hu⟩

end Diagram

end Repyability
