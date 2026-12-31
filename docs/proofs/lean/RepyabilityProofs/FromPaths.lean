import RepyabilityProofs.RulesProof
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

/-! ### The path sets are right -/

/-- Leaving out the sets that hold another changes nothing. -/
theorem minimal_iff {family : Finset (Finset X)} {h : X → Prop} :
    (∃ S ∈ minimal family, ∀ x ∈ S, h x) ↔ ∃ S ∈ family, ∀ x ∈ S, h x := by
  constructor
  · rintro ⟨S, hS, hh⟩
    exact ⟨S, (Finset.mem_filter.1 hS).1, hh⟩
  · rintro ⟨S, hS, hh⟩
    induction hn : S.card using Nat.strong_induction_on generalizing S with
    | _ n ih =>
      by_cases hm : ∃ T ∈ family, T ⊂ S
      · obtain ⟨T, hT, hTS⟩ := hm
        exact ih _ (hn ▸ Finset.card_lt_card hTS) T hT (fun x hx => hh x (hTS.1 hx)) rfl
      · push Not at hm
        exact ⟨S, Finset.mem_filter.2 ⟨hS, hm⟩, hh⟩

theorem combine_iff {Y : Type*} [DecidableEq Y] {k : ℕ} {places : Finset Y}
    {sets : Y → Finset (Finset X)} {h : X → Prop} :
    (∃ S ∈ combine k places sets, ∀ x ∈ S, h x) ↔
      ∃ chosen ⊆ places, k ≤ chosen.card ∧ ∀ u ∈ chosen, ∃ S ∈ sets u, ∀ x ∈ S, h x := by
  simp only [combine, Finset.mem_biUnion, Finset.mem_powersetCard, Finset.mem_image,
    Finset.mem_pi]
  constructor
  · rintro ⟨_, ⟨chosen, ⟨hc, hk⟩, choice, hch, rfl⟩, hh⟩
    refine ⟨chosen, hc, hk.ge, fun u hu => ⟨choice u hu, hch u hu, fun x hx => hh x ?_⟩⟩
    exact Finset.mem_biUnion.2 ⟨⟨u, hu⟩, Finset.mem_attach _ _, hx⟩
  · rintro ⟨some, hs, hk, hh⟩
    obtain ⟨chosen, hc, hk⟩ := Finset.exists_subset_card_eq hk
    choose choice h1 h2 using fun u (hu : u ∈ chosen) => hh u (hc hu)
    refine ⟨_, ⟨chosen, ⟨hc.trans hs, hk⟩, choice, h1, rfl⟩, fun x hx => ?_⟩
    obtain ⟨u, -, hx⟩ := Finset.mem_biUnion.1 hx
    exact h2 u.1 u.2 x hx

theorem mem_combine {Y : Type*} [DecidableEq Y] {k : ℕ} {places : Finset Y}
    {sets : Y → Finset (Finset X)} {S : Finset X} (h : S ∈ combine k places sets) {x : X}
    (hx : x ∈ S) : ∃ u ∈ places, ∃ T ∈ sets u, x ∈ T := by
  simp only [combine, Finset.mem_biUnion, Finset.mem_powersetCard, Finset.mem_image,
    Finset.mem_pi] at h
  obtain ⟨chosen, ⟨hc, -⟩, choice, hch, rfl⟩ := h
  obtain ⟨u, -, hx⟩ := Finset.mem_biUnion.1 hx
  exact ⟨u.1, hc u.2, _, hch u.1 u.2, hx⟩

omit [DecidableEq X] in
theorem pathSets_iff {D : Diagram V X} {works : X → Prop} {u : Source V}
    {family : Finset (Finset V)} (h : PathSets D u family) :
    D.Reached works u ↔ ∃ S ∈ family, ∀ v ∈ S, works (D.part v) := by
  induction h with
  | input => exact iff_of_true .input ⟨∅, by simp⟩
  | vertex v sets hsets ih =>
    have e : (∃ S ∈ (combine (D.k (.vertex v)) (D.pred (.vertex v)) sets).image (insert v),
        ∀ x ∈ S, works (D.part x)) ↔ works (D.part v) ∧
          ∃ S ∈ combine (D.k (.vertex v)) (D.pred (.vertex v)) sets, ∀ x ∈ S, works (D.part x) := by
      simp only [Finset.exists_mem_image, Finset.forall_mem_insert]
      tauto
    rw [minimal_iff (h := fun x => works (D.part x)), e, combine_iff (h := fun x => works (D.part x)),
      Diagram.reached_vertex, ← Diagram.exists_iff_le_among]
    refine and_congr_right fun _ => exists_congr fun some => and_congr_right fun hs =>
      and_congr_right fun _ => forall₂_congr fun u hu => ih u (hs hu)

omit [DecidableEq X] in
theorem systemPathSets_iff {D : Diagram V X} {works : X → Prop} {family : Finset (Finset V)}
    (h : SystemPathSets D family) :
    D.Works works ↔ ∃ S ∈ family, ∀ v ∈ S, works (D.part v) := by
  obtain ⟨sets, hsets, rfl⟩ := h
  rw [minimal_iff (h := fun x => works (D.part x)), combine_iff (h := fun x => works (D.part x))]
  exact exists_congr fun some => and_congr_right fun hs =>
    and_congr_right fun _ => forall₂_congr fun u hu => pathSets_iff (hsets u (hs hu))

omit [DecidableEq X] in
theorem pathSets_subset {D : Diagram V X} (hD : D.Valid) {u : Source V}
    {family : Finset (Finset V)} (h : PathSets D u family)
    (hu : ∀ v, u = .vertex v → v ∈ D.vertices) : ∀ S ∈ family, S ⊆ D.vertices := by
  induction h with
  | input => simp
  | vertex v sets hsets ih =>
    have hv := hu v rfl
    intro S hS x hx
    obtain ⟨T, hT, rfl⟩ := Finset.mem_image.1 (Finset.mem_filter.1 hS).1
    rcases Finset.mem_insert.1 hx with rfl | hx
    · exact hv
    · obtain ⟨u, hu, T', hT', hx⟩ := mem_combine hT hx
      exact ih u hu (fun y e => hD.closed (.vertex v) (by simpa using hv) y (e ▸ hu)) T' hT' hx

omit [DecidableEq X] in
theorem systemPathSets_subset {D : Diagram V X} (hD : D.Valid) {family : Finset (Finset V)}
    (h : SystemPathSets D family) : ∀ S ∈ family, S ⊆ D.vertices := by
  obtain ⟨sets, hsets, rfl⟩ := h
  intro S hS x hx
  obtain ⟨u, hu, T, hT, hx⟩ := mem_combine (Finset.mem_filter.1 hS).1 hx
  exact pathSets_subset hD (hsets u hu)
    (fun y e => hD.closed .output (by simp) y (e ▸ hu)) T hT hx

omit [DecidableEq V] in
theorem named_iff {D : Diagram V X} {family : Finset (Finset V)} {works : X → Prop} :
    (∃ S ∈ named D family, ∀ x ∈ S, works x) ↔ ∃ S ∈ family, ∀ v ∈ S, works (D.part v) := by
  rw [named, minimal_iff]
  simp only [Finset.exists_mem_image, Finset.forall_mem_image]

/-! ### And so are the steps made from them -/

/-- What holds of the terms that the sets are of. -/
structure Distinct (terms : Finset (Term P)) : Prop where
  sound : ∀ t ∈ terms, t.Sound
  once : ∀ t ∈ terms, t.parts.Nodup
  apart : ∀ t ∈ terms, ∀ t' ∈ terms, t = t' ∨ ∀ i ∈ t.parts, i ∉ t'.parts

theorem lookAtSets_faithful {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    {terms : Finset (Term P)} (ht : Distinct terms) :
    Faithful (lookAtSets pivot) (fun family => family.biUnion id ⊆ terms)
      (fun family works => ∃ S ∈ family, ∀ t ∈ S, works t)
      (fun family => (family.biUnion id).biUnion fun t => t.parts.toFinset)
      (fun family => (family.biUnion id).card) := by
  have branch : ∀ family x a b, lookAtSets pivot family = .branch x a b →
      x ∈ family.biUnion id ∧ a = family.image (·.erase x) ∧ b = family.filter (x ∉ ·) := by
    intro family x a b h
    rw [lookAtSets] at h
    split_ifs at h with h1 h2
    obtain ⟨rfl, rfl, rfl⟩ := Look.branch.inj h
    exact ⟨hp family (Finset.ne_empty_iff_nonempty.1 h1) h2, rfl, rfl⟩
  have sub : ∀ family x a b, lookAtSets pivot family = .branch x a b →
      a.biUnion id ⊆ (family.biUnion id).erase x ∧ b.biUnion id ⊆ (family.biUnion id).erase x := by
    intro family x a b h
    obtain ⟨-, rfl, rfl⟩ := branch family x a b h
    constructor
    · intro t ht
      simp only [Finset.mem_biUnion, Finset.mem_image, id, exists_exists_and_eq_and,
        Finset.mem_erase] at ht ⊢
      obtain ⟨S, hS, h1, h2⟩ := ht
      exact ⟨h1, S, hS, h2⟩
    · intro t ht
      simp only [Finset.mem_biUnion, Finset.mem_filter, id, Finset.mem_erase] at ht ⊢
      obtain ⟨S, ⟨hS, h1⟩, h2⟩ := ht
      exact ⟨fun e => h1 (e ▸ h2), S, hS, h2⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro family _ h works
    rw [lookAtSets] at h
    split_ifs at h with h1
    simp [h1]
  · intro family _ h works
    rw [lookAtSets] at h
    split_ifs at h with h1 h2
    exact ⟨∅, h2, by simp⟩
  · intro family x a b hi h
    obtain ⟨h1, h2⟩ := sub family x a b h
    exact ⟨(h1.trans (Finset.erase_subset _ _)).trans hi,
      (h2.trans (Finset.erase_subset _ _)).trans hi⟩
  · intro family x a b _ h
    obtain ⟨h1, h2⟩ := sub family x a b h
    have hx := Finset.card_erase_lt_of_mem (branch family x a b h).1
    exact ⟨(Finset.card_le_card h1).trans_lt hx, (Finset.card_le_card h2).trans_lt hx⟩
  · intro family x a b _ h works
    obtain ⟨-, rfl, rfl⟩ := branch family x a b h
    simp only [Finset.exists_mem_image, Finset.mem_erase, Finset.mem_filter]
    constructor
    · rintro ⟨S, hS, h⟩
      by_cases hx : works x
      · exact .inl ⟨hx, S, hS, fun t ht => h t ht.2⟩
      · exact .inr ⟨hx, S, ⟨hS, fun h' => hx (h x h')⟩, h⟩
    · rintro (⟨hx, S, hS, h⟩ | ⟨-, S, hS, h⟩)
      · refine ⟨S, hS, fun t ht => ?_⟩
        by_cases e : t = x
        · exact e ▸ hx
        · exact h t ⟨e, ht⟩
      · exact ⟨S, hS.1, h⟩
  · intro family x a b hi h
    have := hi (branch family x a b h).1
    exact ⟨ht.sound x this, ht.once x this⟩
  · intro family x a b hi h
    obtain ⟨h1, h2⟩ := sub family x a b h
    have hx := (branch family x a b h).1
    have key : ∀ c : Finset (Finset (Term P)), c.biUnion id ⊆ (family.biUnion id).erase x →
        ∀ i ∈ x.parts, i ∉ (c.biUnion id).biUnion fun t => t.parts.toFinset := by
      intro c hc i hix hic
      obtain ⟨t, htc, hit⟩ := Finset.mem_biUnion.1 hic
      obtain ⟨hne, htf⟩ := Finset.mem_erase.1 (hc htc)
      exact (ht.apart x (hi hx) t (hi htf)).elim (fun e => hne e.symm)
        fun h => h i hix (by simpa using hit)
    refine ⟨Finset.biUnion_subset_biUnion_of_subset_left _ (h1.trans (Finset.erase_subset _ _)),
      Finset.biUnion_subset_biUnion_of_subset_left _ (h2.trans (Finset.erase_subset _ _)),
      fun i hix => ⟨Finset.mem_biUnion.2 ⟨x, hx, by simpa using hix⟩, key a h1 i hix,
        key b h2 i hix⟩⟩

/-- The steps made from any sets of such terms decide whether one of the sets works whole. -/
theorem planOfSets_right {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    {family : Finset (Finset (Term P))} (ht : Distinct (family.biUnion id)) :
    let plan := planOfSets pivot family
    (∀ works, plan.Decides works ↔ ∃ S ∈ family, ∀ t ∈ S, works t) ∧
      ∃ used, OnceOnly plan.steps plan.root used ∧
        used ⊆ (family.biUnion id).biUnion fun t => t.parts.toFinset :=
  planOf_right (lookAtSets_faithful hp ht) false (Finset.Subset.refl _) le_rfl

/-- The terms of the steps are those of the sets. -/
theorem planOfSets_terms {pivot : Finset (Finset X) → X} (hp : Pivots pivot)
    {family : Finset (Finset X)} :
    ∀ step ∈ (planOfSets pivot family).steps, step.1 ∈ family.biUnion id := by
  refine planOf_terms (Inv := fun f : Finset (Finset X) => f.biUnion id ⊆ family.biUnion id)
    (fun f x a b h hl => ?_) false _ (Finset.Subset.refl _)
  rw [lookAtSets] at hl
  split_ifs at hl with h1 h2
  obtain ⟨rfl, rfl, rfl⟩ := Look.branch.inj hl
  refine ⟨h (hp f (Finset.ne_empty_iff_nonempty.1 h1) h2), fun t ht => h ?_, fun t ht => h ?_⟩
  · simp only [Finset.mem_biUnion, Finset.mem_image, id, exists_exists_and_eq_and,
      Finset.mem_erase] at ht ⊢
    obtain ⟨S, hS, -, h2⟩ := ht
    exact ⟨S, hS, h2⟩
  · simp only [Finset.mem_biUnion, Finset.mem_filter, id] at ht ⊢
    obtain ⟨S, ⟨hS, -⟩, h2⟩ := ht
    exact ⟨S, hS, h2⟩

omit [DecidableEq V] [DecidableEq P] in
theorem Diagram.Separate.distinct {D : Diagram V (Term P)} (hs : D.Separate) :
    Distinct (D.vertices.image D.part) := by
  refine ⟨?_, ?_, ?_⟩
  · simpa using hs.sound
  · simpa using hs.once
  · simpa using hs.apart

omit [DecidableEq P] in
theorem Distinct.mono {terms terms' : Finset (Term P)} (h : Distinct terms) (h' : terms' ⊆ terms) :
    Distinct terms' :=
  ⟨fun t ht => h.sound t (h' ht), fun t ht => h.once t (h' ht),
    fun t ht t' ht' => h.apart t (h' ht) t' (h' ht')⟩

omit [DecidableEq P] in
theorem named_subset {D : Diagram V (Term P)} (hD : D.Valid) {family : Finset (Finset V)}
    (h : SystemPathSets D family) :
    (named D family).biUnion id ⊆ D.vertices.image D.part := by
  intro t ht
  obtain ⟨S, hS, ht⟩ := Finset.mem_biUnion.1 ht
  obtain ⟨T, hT, rfl⟩ := Finset.mem_image.1 (Finset.mem_filter.1 hS).1
  exact Finset.image_subset_image (systemPathSets_subset hD h T hT) ht

/-- **The steps from the path sets decide the diagram**, whichever elements are pivoted on, and no
route through them meets a part twice. -/
theorem planOfSets_decides {D : Diagram V (Term P)} (hs : D.Separate) (hD : D.Valid)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    {family : Finset (Finset V)} (h : SystemPathSets D family) :
    let plan := planOfSets pivot (named D family)
    (∀ works, (plan.Decides fun t => t.Works works) ↔ D.TermsWork works) ∧
      ∃ used, OnceOnly plan.steps plan.root used ∧
        used ⊆ D.vertices.biUnion fun v => (D.part v).parts.toFinset := by
  have hsub := named_subset hD h
  obtain ⟨h1, used, h2, h3⟩ := planOfSets_right hp (hs.distinct.mono hsub)
  refine ⟨fun works => ?_, used, h2, h3.trans ?_⟩
  · rw [h1, named_iff, Diagram.TermsWork, systemPathSets_iff h]
  · refine (Finset.biUnion_subset_biUnion_of_subset_left _ hsub).trans ?_
    rw [Finset.image_biUnion]

end Diagrams

end Repyability
