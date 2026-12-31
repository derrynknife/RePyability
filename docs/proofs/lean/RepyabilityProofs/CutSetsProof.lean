import RepyabilityProofs.CutSets
import RepyabilityProofs.Coherent
import RepyabilityProofs.FoldProof
import Mathlib.Data.Fintype.BigOperators

/-!
# The path sets and cut sets listed are the minimal ones, and all of them
-/

namespace Repyability

/-! ### Minimal path sets -/

section Paths

variable {P : Type*} {E : (P → Prop) → Prop} {S T U : Finset P}

theorem IsMinPath.congr {F : (P → Prop) → Prop} (h : ∀ works, E works ↔ F works) :
    IsMinPath E S ↔ IsMinPath F S :=
  and_congr (h _) (forall₂_congr fun _ _ => not_congr (h _))

/-- Within a path set there is a minimal one. -/
theorem exists_minPath (h : E (· ∈ S)) : ∃ T ⊆ S, IsMinPath E T := by
  induction S using Finset.strongInduction with
  | H S ih =>
    by_cases hm : ∃ T, T ⊂ S ∧ E (· ∈ T)
    · obtain ⟨T, hT, hE⟩ := hm
      obtain ⟨T', h1, h2⟩ := ih T hT hE
      exact ⟨T', h1.trans hT.1, h2⟩
    · push Not at hm
      exact ⟨S, Finset.Subset.refl _, h, hm⟩

theorem IsMinPath.eq_of_subset (h : IsMinPath E S) (hT : T ⊆ S) (hE : E (· ∈ T)) : T = S := by
  by_contra hne
  exact h.2 T (Finset.ssubset_iff_subset_ne.2 ⟨hT, hne⟩) hE

/-- A minimal path set is made of parts that matter. -/
theorem IsMinPath.subset [DecidableEq P] (h : IsMinPath E S) (hE : DependsOn E U) : S ⊆ U := by
  have := h.eq_of_subset (T := S ∩ U) Finset.inter_subset_left
    ((hE _ _ fun i hi => by simp [hi]).1 h.1)
  exact fun i hi => (Finset.mem_inter.1 (this ▸ hi)).2

/-- **The system works when all of some minimal path set do.** -/
theorem works_iff_minPath (hc : Coherent E) (hE : DependsOn E U) (works : P → Prop) :
    E works ↔ ∃ S, IsMinPath E S ∧ ∀ i ∈ S, works i := by
  classical
  constructor
  · intro h
    obtain ⟨T, hT, hm⟩ := exists_minPath (E := E) (S := U.filter works)
      ((hE _ _ fun i hi => by simp [hi]).1 h)
    exact ⟨T, hm, fun i hi => (Finset.mem_filter.1 (hT hi)).2⟩
  · rintro ⟨S, hS, h⟩
    exact hc _ _ h hS.1

/-- What stops the system, seen as what makes it work: the parts that have failed. -/
def dual (E : (P → Prop) → Prop) (works : P → Prop) : Prop := ¬ E fun i => ¬ works i

theorem isMinCut_iff : IsMinCut E S ↔ IsMinPath (dual E) S := by
  simp only [IsMinCut, IsMinPath, dual, not_not]

theorem Coherent.dual (h : Coherent E) : Coherent (dual E) := fun _ _ hw hE hE' =>
  hE (h _ _ (fun i hi hw' => hi (hw i hw')) hE')

theorem DependsOn.dual (h : DependsOn E U) : DependsOn (dual E) U := fun _ _ hw =>
  not_congr (h _ _ fun i hi => not_congr (hw i hi))

/-- An event, or its dual. -/
def seen (paths : Bool) (E : (P → Prop) → Prop) : (P → Prop) → Prop :=
  if paths then E else dual E

theorem seen_congr (paths : Bool) {F : (P → Prop) → Prop} (h : ∀ works, E works ↔ F works)
    (works : P → Prop) : seen paths E works ↔ seen paths F works := by
  cases paths
  · exact not_congr (h _)
  · exact h _

theorem Coherent.seen (h : Coherent E) (paths : Bool) : Coherent (seen paths E) := by
  cases paths
  · exact h.dual
  · exact h

theorem DependsOn.seen (h : DependsOn E U) (paths : Bool) : DependsOn (seen paths E) U := by
  cases paths
  · exact h.dual
  · exact h

end Paths

/-! ### A system of systems that share no part -/

section Compose

variable {X P : Type*} [DecidableEq X] [DecidableEq P]

/-- Systems that share no part, each of which can work and can fail. -/
structure Apart (terms : Finset X) (f : X → (P → Prop) → Prop) (parts : X → Finset P) : Prop where
  coherent : ∀ t ∈ terms, Coherent (f t)
  dependsOn : ∀ t ∈ terms, DependsOn (f t) (parts t)
  apart : ∀ t ∈ terms, ∀ t' ∈ terms, t ≠ t' → Disjoint (parts t) (parts t')
  fails : ∀ t ∈ terms, ¬ f t fun _ => False

omit [DecidableEq X] in
theorem mem_joint [DecidableEq X] {C : Finset X} {sets : X → Finset (Finset P)} {S : Finset P} :
    S ∈ joint C sets ↔ ∃ choice : X → Finset P, (∀ t ∈ C, choice t ∈ sets t) ∧
      S = C.biUnion choice := by
  simp only [joint, Finset.mem_image, Finset.mem_pi]
  constructor
  · rintro ⟨choice, h, rfl⟩
    refine ⟨fun t => if ht : t ∈ C then choice t ht else ∅, fun t ht => ?_, ?_⟩
    · simpa [ht] using h t ht
    · ext i
      simp only [Finset.mem_biUnion, Finset.mem_attach, true_and, Subtype.exists]
      refine exists_congr fun t => ⟨fun ⟨ht, hi⟩ => ⟨ht, by simpa [ht] using hi⟩,
        fun ⟨ht, hi⟩ => ⟨ht, by simpa [ht] using hi⟩⟩
  · rintro ⟨choice, h, rfl⟩
    refine ⟨fun t _ => choice t, h, ?_⟩
    ext i
    simp

/-- **Path sets of a system of systems.** A minimal path set of the whole is a minimal set of the
systems that make it work, with a minimal path set of each in its place, and any such is one. -/
theorem minPath_compose {terms : Finset X} {f : X → (P → Prop) → Prop} {parts : X → Finset P}
    (A : Apart terms f parts) {φ : (X → Prop) → Prop} (hφ : Coherent φ) (hd : DependsOn φ terms)
    (S : Finset P) :
    IsMinPath (fun works => φ fun t => f t works) S ↔
      ∃ C, IsMinPath φ C ∧ ∃ choice : X → Finset P, (∀ t ∈ C, IsMinPath (f t) (choice t)) ∧
        S = C.biUnion choice := by
  -- Any such set is a minimal path set of the whole.
  have built : ∀ C, IsMinPath φ C → ∀ choice : X → Finset P,
      (∀ t ∈ C, IsMinPath (f t) (choice t)) →
        IsMinPath (fun works => φ fun t => f t works) (C.biUnion choice) := by
    intro C hC choice hch
    have hCt : C ⊆ terms := hC.subset hd
    have hsub : ∀ t ∈ C, choice t ⊆ parts t := fun t ht =>
      (hch t ht).subset (A.dependsOn t (hCt ht))
    -- What it holds of one of the systems.
    have own : ∀ t ∈ C, ∀ i ∈ parts t, (i ∈ C.biUnion choice ↔ i ∈ choice t) := by
      intro t ht i hi
      refine ⟨fun h => ?_, fun h => Finset.mem_biUnion.2 ⟨t, ht, h⟩⟩
      obtain ⟨t', ht', hi'⟩ := Finset.mem_biUnion.1 h
      by_cases e : t = t'
      · exact e ▸ hi'
      · exact absurd (hsub t' ht' hi')
          (Finset.disjoint_left.1 (A.apart t (hCt ht) t' (hCt ht') e) hi)
    have none : ∀ t ∈ terms, t ∉ C → ∀ i ∈ parts t, i ∉ C.biUnion choice := by
      intro t ht hn i hi h
      obtain ⟨t', ht', hi'⟩ := Finset.mem_biUnion.1 h
      exact Finset.disjoint_left.1 (A.apart t ht t' (hCt ht') fun e => hn (e ▸ ht')) hi
        (hsub t' ht' hi')
    have fails : ∀ T ⊆ C.biUnion choice, ∀ t ∈ terms, t ∉ C → ¬ f t (· ∈ T) := by
      intro T hT t ht hn h
      exact A.fails t ht ((A.dependsOn t ht _ _ fun i hi =>
        iff_of_false (fun h => none t ht hn i hi (hT h)) id).1 h)
    refine ⟨?_, fun T hT h => ?_⟩
    · refine (hd _ _ fun t ht => ?_).1 hC.1
      by_cases h : t ∈ C
      · refine iff_of_true h ?_
        exact (A.dependsOn t ht _ _ fun i hi => own t h i hi).2 (hch t h).1
      · exact iff_of_false h (fails _ (Finset.Subset.refl _) t ht h)
    · -- With one part fewer one of the systems fails, and without it the whole does.
      obtain ⟨i, hi, hiT⟩ := Finset.exists_of_ssubset hT
      obtain ⟨t, ht, hi⟩ := Finset.mem_biUnion.1 hi
      have hft : ¬ f t (· ∈ T) := by
        intro hw
        refine (hch t ht).2 (T ∩ parts t) ?_ ((A.dependsOn t (hCt ht) _ _ fun j hj => by
          simp [hj]).1 hw)
        refine Finset.ssubset_iff_subset_ne.2 ⟨fun j hj => ?_, fun e => hiT ?_⟩
        · obtain ⟨h1, h2⟩ := Finset.mem_inter.1 hj
          exact (own t ht j h2).1 (hT.1 h1)
        · exact (Finset.mem_inter.1 (e ▸ hi)).1
      refine hC.2 (C.erase t) (Finset.erase_ssubset ht) ?_
      refine hφ (fun t' => t' ∈ terms ∧ f t' (· ∈ T)) _ (fun t' ⟨h1, h2⟩ => ?_)
        ((hd _ _ fun t' h' => (and_iff_right h').symm).1 h)
      refine Finset.mem_erase.2 ⟨fun e => hft (e ▸ h2), ?_⟩
      by_contra hn
      exact fails T hT.1 t' h1 hn h2
  constructor
  · intro hS
    classical
    obtain ⟨C, hCS, hC⟩ := exists_minPath (E := φ) (S := terms.filter fun t => f t (· ∈ S))
      ((hd _ _ fun t ht => by simp [ht]).1 hS.1)
    have hch : ∀ t, ∃ c : Finset P, t ∈ C → c ⊆ S ∧ IsMinPath (f t) c := by
      intro t
      by_cases ht : t ∈ C
      · obtain ⟨c, h1, h2⟩ := exists_minPath (Finset.mem_filter.1 (hCS ht)).2
        exact ⟨c, fun _ => ⟨h1, h2⟩⟩
      · exact ⟨∅, fun h => absurd h ht⟩
    choose choice hch using hch
    refine ⟨C, hC, choice, fun t ht => (hch t ht).2, ?_⟩
    refine (hS.eq_of_subset ?_ (built C hC choice fun t ht => (hch t ht).2).1).symm
    exact Finset.biUnion_subset.2 fun t ht => (hch t ht).1
  · rintro ⟨C, hC, choice, hch, rfl⟩
    exact built C hC choice hch

omit [DecidableEq X] [DecidableEq P] in
/-- The same of what stops them. -/
theorem Apart.seen {terms : Finset X} {f : X → (P → Prop) → Prop} {parts : X → Finset P}
    (A : Apart terms f parts) (works : ∀ t ∈ terms, f t fun _ => True) (paths : Bool) :
    Apart terms (fun t => seen paths (f t)) parts where
  coherent t ht := (A.coherent t ht).seen paths
  dependsOn t ht := (A.dependsOn t ht).seen paths
  apart := A.apart
  fails t ht := by
    cases paths
    · simpa [Repyability.seen, dual] using works t ht
    · exact A.fails t ht

omit [DecidableEq X] [DecidableEq P] in
theorem seen_compose (paths : Bool) (φ : (X → Prop) → Prop) (f : X → (P → Prop) → Prop)
    (works : P → Prop) : seen paths (fun works => φ fun t => f t works) works ↔
      seen paths φ fun t => seen paths (f t) works := by
  cases paths
  · simp [seen, dual]
  · exact Iff.rfl

end Compose

/-! ### Groups -/

section Groups

variable {X P : Type*} [DecidableEq X] [DecidableEq P]

omit [DecidableEq X] in
theorem mem_combos [DecidableEq X] {sets : X → Finset (Finset P)} {S : Finset P} :
    ∀ {l : List X}, l.Nodup → ∀ {k : ℕ}, S ∈ combos k (l.map sets) ↔
      ∃ C ⊆ l.toFinset, C.card = k ∧ ∃ choice : X → Finset P, (∀ t ∈ C, choice t ∈ sets t) ∧
        S = C.biUnion choice := by
  intro l
  induction l generalizing S with
  | nil =>
    rintro - (_ | k)
    · simp only [combos, Finset.mem_singleton, List.toFinset_nil, Finset.subset_empty,
        Finset.card_eq_zero]
      constructor
      · rintro rfl
        exact ⟨∅, rfl, rfl, fun _ => ∅, by simp, by simp⟩
      · rintro ⟨C, rfl, -, choice, -, rfl⟩
        simp
    · simp only [combos, List.map_nil, Finset.notMem_empty, List.toFinset_nil,
        Finset.subset_empty, false_iff]
      rintro ⟨C, rfl, h, -⟩
      simp at h
  | cons a l ih =>
    intro hn k
    rw [List.nodup_cons] at hn
    rcases k with _ | k
    · simp only [combos, Finset.mem_singleton, Finset.card_eq_zero]
      constructor
      · rintro rfl
        exact ⟨∅, by simp, rfl, fun _ => ∅, by simp, by simp⟩
      · rintro ⟨C, -, rfl, choice, -, rfl⟩
        simp
    · rw [List.map_cons, combos, Finset.mem_union, ih hn.2, Finset.mem_biUnion]
      have hal : a ∉ l.toFinset := by simpa using hn.1
      constructor
      · rintro (⟨A, hA, h⟩ | ⟨C, hC, hk, h⟩)
        · obtain ⟨B, hB, rfl⟩ := Finset.mem_image.1 h
          obtain ⟨C, hC, rfl, choice, hch, rfl⟩ := (ih hn.2).1 hB
          have ha : a ∉ C := fun h => hal (hC h)
          refine ⟨insert a C, ?_, Finset.card_insert_of_notMem ha, Function.update choice a A,
            fun t ht => ?_, ?_⟩
          · rw [List.toFinset_cons]
            exact Finset.insert_subset_insert a hC
          · rcases Finset.mem_insert.1 ht with rfl | ht
            · rwa [Function.update_self]
            · have hne : t ≠ a := fun e => ha (e ▸ ht)
              rw [Function.update_of_ne hne]
              exact hch t ht
          · rw [Finset.biUnion_insert, Function.update_self]
            congr 1
            refine Finset.biUnion_congr rfl fun t ht => ?_
            have hne : t ≠ a := fun e => ha (e ▸ ht)
            rw [Function.update_of_ne hne]
        · refine ⟨C, hC.trans ?_, hk, h⟩
          rw [List.toFinset_cons]
          exact Finset.subset_insert _ _
      · rintro ⟨C, hC, hk, choice, hch, rfl⟩
        rw [List.toFinset_cons] at hC
        by_cases ha : a ∈ C
        · refine .inl ⟨choice a, hch a ha, Finset.mem_image.2
            ⟨(C.erase a).biUnion choice, (ih hn.2).2 ⟨C.erase a, ?_, ?_, choice, fun t ht =>
              hch t (Finset.mem_of_mem_erase ht), rfl⟩, ?_⟩⟩
          · exact fun t ht => (Finset.mem_insert.1 (hC (Finset.mem_of_mem_erase ht))).resolve_left
              (Finset.ne_of_mem_erase ht)
          · rw [Finset.card_erase_of_mem ha, hk, Nat.add_sub_cancel]
          · rw [← Finset.biUnion_insert, Finset.insert_erase ha]
        · exact .inr ⟨C, fun t ht => (Finset.mem_insert.1 (hC ht)).resolve_left
            fun e => ha (e ▸ ht), hk, choice, hch, rfl⟩

omit [DecidableEq P] in
/-- How many of a list without repeats are in a set. -/
theorem howMany_mem [DecidableEq P] {l : List P} (hl : l.Nodup) (C : Finset P) :
    howMany (l.map (· ∈ C)) = (l.toFinset ∩ C).card := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.nodup_cons] at hl
    rw [List.map_cons, howMany_cons, ih hl.2, List.toFinset_cons]
    by_cases ha : a ∈ C
    · rw [Finset.insert_inter_of_mem ha, Finset.card_insert_of_notMem (by simp [hl.1])]
      simp [ha]
    · rw [Finset.insert_inter_of_notMem ha]
      simp [ha]

/-- The minimal sets of members that a group which needs `k` works with: any `k` of them. -/
theorem minPath_howMany {l : List P} (hl : l.Nodup) {k : ℕ} {C : Finset P} :
    IsMinPath (fun works => k ≤ howMany (l.map works)) C ↔ C ⊆ l.toFinset ∧ C.card = k := by
  have key : ∀ T : Finset P, k ≤ howMany (l.map (· ∈ T)) ↔ k ≤ (l.toFinset ∩ T).card := fun T => by
    rw [howMany_mem hl]
  constructor
  · intro h
    have h1 := (key C).1 h.1
    obtain ⟨T, hT, hk⟩ := Finset.exists_subset_card_eq h1
    have hTC : T ⊆ C := hT.trans Finset.inter_subset_right
    have hTl : T ⊆ l.toFinset := hT.trans Finset.inter_subset_left
    have := h.eq_of_subset hTC ((key T).2 (by rw [Finset.inter_eq_right.2 hTl, hk]))
    exact this ▸ ⟨hTl, hk⟩
  · rintro ⟨hC, hk⟩
    refine ⟨(key C).2 (by rw [Finset.inter_eq_right.2 hC, hk]), fun T hT h => ?_⟩
    have h1 := (key T).1 h
    have h2 := Finset.card_le_card (Finset.inter_subset_right (s₁ := l.toFinset) (s₂ := T))
    have h3 := Finset.card_lt_card hT
    omega

theorem howMany_not {X : Type*} {f : X → Prop} (l : List X) :
    howMany (l.map fun t => ¬ f t) + howMany (l.map f) = l.length := by
  classical
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, howMany_cons, List.length_cons]
    by_cases h : f a <;> simp only [h, not_true_eq_false, not_false_eq_true, ite_true, ite_false] <;>
      omega

omit [DecidableEq X] in
/-- What stops a group which needs `k` of `n` members: that `n - k + 1` of them have failed. -/
theorem seen_howMany (paths : Bool) {kind : Kind} {l : List X}
    (h : kind.need l.length ≤ l.length) (works : X → Prop) :
    seen paths (fun works => kind.need l.length ≤ howMany (l.map works)) works ↔
      kind.size paths l.length ≤ howMany (l.map works) := by
  cases paths
  · have := howMany_not (f := works) l
    simp only [seen, dual, Kind.size, Bool.false_eq_true, ite_false]
    omega
  · simp [seen, Kind.size]

theorem Term.apart {terms : Finset (Term P)} (ht : Distinct terms) :
    Apart terms (fun t : Term P => t.Works) fun t => t.parts.toFinset where
  coherent t _ := t.works_coherent
  dependsOn t _ := t.dependsOn
  apart t h t' h' hne := by
    rw [Finset.disjoint_left]
    intro i hi hi'
    exact ((ht.apart t h t' h').resolve_left hne) i (by simpa using hi) (by simpa using hi')
  fails t h := Term.none_work (ht.sound t h) fun _ _ => id

omit [DecidableEq P] in
/-- The members of a group share no part, and none is listed twice. -/
theorem Term.members_distinct {kind : Kind} {members : List (Term P)}
    (hs : (Term.group kind members).Sound) (hn : (Term.group kind members).parts.Nodup) :
    Distinct members.toFinset ∧ members.Nodup := by
  have hs := (Term.sound_group.1 hs).2
  rw [Term.parts, List.nodup_flatten] at hn
  obtain ⟨h1, h2⟩ := hn
  have h2 : members.Pairwise fun t t' => ∀ i ∈ t.parts, i ∉ t'.parts := by
    rw [List.pairwise_map] at h2
    exact h2.imp fun h i hi hi' => h hi hi'
  have hnd : members.Nodup := by
    refine h2.imp_of_mem fun {t t'} ht _ h e => ?_
    subst e
    obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ (Term.parts_ne_nil (hs t ht))
    exact h i hi hi
  refine ⟨⟨fun t ht => hs t (by simpa using ht), fun t ht => ?_, fun t ht t' ht' => ?_⟩, hnd⟩
  · exact h1 _ (List.mem_map_of_mem (by simpa using ht))
  · by_cases e : t = t'
    · exact .inl e
    · refine .inr ?_
      have sym : Std.Symm fun t t' : Term P => ∀ i ∈ t.parts, i ∉ t'.parts :=
        ⟨fun t t' h i hi hi' => h i hi' hi⟩
      exact h2.forall (by simpa using ht) (by simpa using ht') e

/-- **A term's sets are its minimal ones, and all of them.** -/
theorem Term.sets_eq (paths : Bool) {t : Term P} (hs : t.Sound) (hn : t.parts.Nodup)
    {S : Finset P} : S ∈ t.sets paths ↔ IsMinPath (seen paths t.Works) S := by
  induction t using Term.induct generalizing S with
  | part i =>
    have e : ∀ works : P → Prop, seen paths (Term.part i).Works works ↔ works i := fun works => by
      cases paths <;> simp [seen, dual, Term.works_part]
    rw [IsMinPath.congr e, Term.sets, Finset.mem_singleton]
    constructor
    · rintro rfl
      refine ⟨by simp, fun T hT h => ?_⟩
      rw [Finset.ssubset_singleton_iff.1 hT] at h
      exact Finset.notMem_empty _ h
    · exact fun h => (h.eq_of_subset (Finset.singleton_subset_iff.2 h.1) (by simp)).symm
  | group kind members ih =>
    obtain ⟨hd, hnd⟩ := Term.members_distinct hs hn
    have hb := Term.need_bounds hs
    have A := (Term.apart hd).seen (fun t ht => Term.all_work (hd.sound t ht) fun _ _ => trivial)
      paths
    have e : ∀ works : P → Prop, seen paths (Term.group kind members).Works works ↔
        kind.size paths members.length ≤ howMany (members.map fun t => seen paths t.Works works) := by
      intro works
      rw [← seen_howMany paths hb.2, ← seen_compose paths
        (fun works => kind.need members.length ≤ howMany (members.map works))]
      exact seen_congr paths (fun _ => Term.works_group) works
    have hc : Coherent fun works : Term P → Prop =>
        kind.size paths members.length ≤ howMany (members.map works) :=
      fun _ _ h hk => hk.trans (howMany_more fun t _ => h t)
    have hdep : DependsOn (fun works : Term P → Prop =>
        kind.size paths members.length ≤ howMany (members.map works)) members.toFinset := by
      intro w w' h
      dsimp only
      rw [List.map_congr_left fun t ht => propext (h t (by simpa using ht))]
    rw [IsMinPath.congr e, minPath_compose A hc hdep, Term.sets, mem_combos hnd]
    refine exists_congr fun C => ?_
    rw [minPath_howMany hnd, and_assoc]
    refine and_congr_right fun hC => and_congr_right fun _ => exists_congr fun choice =>
      and_congr_left fun _ => forall₂_congr fun t ht => ?_
    have ht := hC ht
    exact ih t (by simpa using ht) (hd.sound t ht) (hd.once t ht)

end Groups

/-! ### The steps of a decision diagram -/

section Steps

variable {X : Type*} [DecidableEq X]

/-- **What a step makes of its branches' sets is its own.** -/
theorem mem_grown {E A B : (X → Prop) → Prop} {x : X} {U U' : Finset X}
    (step : ∀ works, E works ↔ (works x ∧ A works) ∨ (¬ works x ∧ B works))
    (hA : DependsOn A U) (hB : DependsOn B U') (hx : x ∉ U) (hx' : x ∉ U')
    (le : ∀ works, B works → A works) {a b : Finset (Finset X)}
    (ha : ∀ C, C ∈ a ↔ IsMinPath A C) (hb : ∀ C, C ∈ b ↔ IsMinPath B C) (C : Finset X) :
    C ∈ grown x a b ↔ IsMinPath E C := by
  have withx : ∀ T : Finset X, E (· ∈ insert x T) ↔ A (· ∈ T) := fun T => by
    rw [step]
    simp only [Finset.mem_insert_self, true_and, not_true_eq_false, false_and, or_false]
    refine hA _ _ fun i hi => ?_
    have : i ≠ x := fun e => hx (e ▸ hi)
    simp [this]
  have without : ∀ T : Finset X, x ∉ T → (E (· ∈ T) ↔ B (· ∈ T)) := fun T hT => by
    rw [step]
    simp [hT]
  simp only [grown, Finset.mem_union, Finset.mem_image, Finset.mem_sdiff, ha, hb]
  constructor
  · rintro (h | ⟨D, ⟨h, hn⟩, rfl⟩)
    · have hC : x ∉ C := fun hC => hx' (h.subset hB hC)
      exact ⟨(without C hC).2 h.1, fun T hT hE => h.2 T hT ((without T fun hh => hC (hT.1 hh)).1 hE)⟩
    · have hD : x ∉ D := fun hD => hx (h.subset hA hD)
      refine ⟨(withx D).2 h.1, fun T hT hE => ?_⟩
      by_cases hxT : x ∈ T
      · refine h.2 (T.erase x) ?_ ((withx _).1 (by rwa [Finset.insert_erase hxT]))
        refine Finset.ssubset_iff_subset_ne.2 ⟨fun i hi => ?_, fun e => hT.2 ?_⟩
        · exact (Finset.mem_insert.1 (hT.1 (Finset.mem_of_mem_erase hi))).resolve_left
            (Finset.ne_of_mem_erase hi)
        · rw [← e, Finset.insert_erase hxT]
      · -- It works without the step's term, so the set is one of the other branch.
        have hTD : T ⊆ D := fun i hi => (Finset.mem_insert.1 (hT.1 hi)).resolve_left
          fun e => hxT (e ▸ hi)
        have hBT := (without T hxT).1 hE
        obtain rfl := h.eq_of_subset hTD (le _ hBT)
        exact hn ⟨hBT, fun T' hT' h' => h.2 T' hT' (le _ h')⟩
  · intro h
    by_cases hC : x ∈ C
    · refine .inr ⟨C.erase x, ⟨⟨(withx _).1 (by rw [Finset.insert_erase hC]; exact h.1),
        fun T hT hT' => ?_⟩, fun hB' => ?_⟩, Finset.insert_erase hC⟩
      · refine h.2 (insert x T) ?_ ((withx T).2 hT')
        obtain ⟨i, hi, hiT⟩ := Finset.exists_of_ssubset hT
        refine Finset.ssubset_iff_subset_ne.2 ⟨fun j hj => ?_, fun e => ?_⟩
        · rcases Finset.mem_insert.1 hj with rfl | hj
          · exact hC
          · exact Finset.mem_of_mem_erase (hT.1 hj)
        · rcases Finset.mem_insert.1 (e ▸ Finset.mem_of_mem_erase hi) with e' | h'
          · exact Finset.ne_of_mem_erase hi e'
          · exact hiT h'
      · exact h.2 _ (Finset.erase_ssubset hC) ((without _ (Finset.notMem_erase x C)).2 hB'.1)
    · refine .inl ⟨(without C hC).1 h.1, fun T hT hT' => ?_⟩
      exact h.2 T hT ((without T fun hh => hC (hT.1 hh)).2 hT')

omit [DecidableEq X] in
theorem minPath_true {C : Finset X} : IsMinPath (fun _ => True) C ↔ C = ∅ := by
  constructor
  · exact fun h => (h.eq_of_subset (Finset.empty_subset C) trivial).symm
  · rintro rfl
    exact ⟨trivial, fun T hT => absurd hT (Finset.not_ssubset_empty T)⟩

/-- **The sets worked out step by step are the minimal ones, and all of them.** -/
theorem Plan.sets_eq (paths : Bool) {plan : Plan X} {used : Finset X}
    (ho : Ordered plan.steps plan.root used) (hc : Coherent (DecidesAt plan.steps plan.root))
    (C : Finset X) :
    C ∈ plan.sets paths ↔ IsMinPath (seen paths (DecidesAt plan.steps plan.root)) C := by
  have none : ∀ {E : (X → Prop) → Prop}, (∀ works, ¬ E works) → ∀ C, ¬ IsMinPath E C :=
    fun h C hC => h _ hC.1
  cases paths
  · refine ho.coherent_induct (C := fun slot => ∀ C, C ∈
      (slots (fun x active inactive => grown x inactive active) {∅} ∅ plan.steps).getD slot {∅} ↔
        IsMinPath (seen false (DecidesAt plan.steps slot)) C) ?_ ?_ ?_ hc C
    · intro C
      rw [slots_zero, Finset.mem_singleton, ← minPath_true]
      exact IsMinPath.congr fun works => iff_of_true trivial (decidesAt_zero _ _)
    · intro C
      rw [slots_one]
      exact iff_of_false (Finset.notMem_empty _) (none (fun works h => h (decidesAt_one _ _)) C)
    · intro i x a b U U' hs ha hb dA dB hx hx' le cA cB iha ihb C
      rw [slots_step hs ha hb]
      refine mem_grown (A := seen false (DecidesAt plan.steps b))
        (B := seen false (DecidesAt plan.steps a)) (fun works => ?_) (dB.seen false) (dA.seen false)
        hx' hx (fun works h h' => h (le _ h')) ihb iha C
      simp only [seen, dual, Bool.false_eq_true, ite_false, decidesAt_step hs ha hb]
      by_cases h : works x <;> simp [h]
  · refine ho.coherent_induct (C := fun slot => ∀ C, C ∈
      (slots grown ∅ {∅} plan.steps).getD slot ∅ ↔
        IsMinPath (seen true (DecidesAt plan.steps slot)) C) ?_ ?_ ?_ hc C
    · intro C
      rw [slots_zero]
      exact iff_of_false (Finset.notMem_empty _) (none (fun works => decidesAt_zero _ _) C)
    · intro C
      rw [slots_one, Finset.mem_singleton, ← minPath_true]
      exact IsMinPath.congr fun works => iff_of_true trivial (decidesAt_one _ _)
    · intro i x a b U U' hs ha hb dA dB hx hx' le cA cB iha ihb C
      rw [slots_step hs ha hb]
      exact mem_grown (decidesAt_step hs ha hb) dA dB hx hx' le iha ihb C

/-- The sets of a family that hold no other are its minimal path sets. -/
theorem mem_minimal {family : Finset (Finset X)} {C : Finset X} :
    C ∈ minimal family ↔ IsMinPath (fun works => ∃ S ∈ family, ∀ x ∈ S, works x) C := by
  rw [minimal, Finset.mem_filter]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨⟨C, h1, fun _ => id⟩, fun T hT ⟨S, hS, h⟩ => h2 S hS ?_⟩
    exact Finset.ssubset_of_subset_of_ssubset h hT
  · intro h
    obtain ⟨S, hS, hSC⟩ := h.1
    obtain rfl := h.eq_of_subset hSC ⟨S, hS, fun _ => id⟩
    exact ⟨hS, fun T hT hTS => h.2 T hTS ⟨T, hT, fun _ => id⟩⟩

end Steps

/-! ### The whole decomposition -/

section Whole

variable {V P : Type*} [DecidableEq V] [DecidableEq P]

/-- The path sets that a core is given by hold none of the others. -/
def Decomposition.Least : Decomposition P → Prop
  | .paths family => minimal family = family
  | _ => True

theorem minimal_minimal {X : Type*} [DecidableEq X] (family : Finset (Finset X)) :
    minimal (minimal family) = minimal family := by
  refine Finset.filter_true_of_mem fun S hS T hT => ?_
  exact (Finset.mem_filter.1 hS).2 T (Finset.mem_filter.1 hT).1

omit [DecidableEq P] in
theorem decomposes_least {D : Diagram V P} {d : Decomposition P} (h : Decomposes D d) :
    d.Least := by
  cases h with
  | always => trivial
  | one => trivial
  | paths => exact minimal_minimal _
  | graph => trivial

theorem Decomposition.Least.fold {perfect : Finset P} {d : Decomposition P} (h : d.Least) :
    (d.fold perfect).Least := by
  cases d with
  | always => trivial
  | one t => rw [Decomposition.fold]; split <;> trivial
  | paths => exact minimal_minimal _
  | graph => trivial

/-- A core's sets of terms, with the sets of those terms in their place. -/
theorem mem_core {paths : Bool} {terms : Finset (Term P)} (ht : Distinct terms)
    {φ : (Term P → Prop) → Prop} (hc : Coherent φ) (hd : DependsOn φ terms)
    {core : Finset (Finset (Term P))} (h : ∀ C, C ∈ core ↔ IsMinPath (seen paths φ) C)
    {S : Finset P} :
    S ∈ (core.biUnion fun C => joint C (Term.sets paths)) ↔
      IsMinPath (seen paths fun works => φ fun t => t.Works works) S := by
  have A := (Term.apart ht).seen (fun t h => Term.all_work (ht.sound t h) fun _ _ => trivial) paths
  rw [IsMinPath.congr (seen_compose paths φ _), minPath_compose A (hc.seen paths) (hd.seen paths),
    Finset.mem_biUnion]
  refine exists_congr fun C => ?_
  rw [h, mem_joint]
  refine and_congr_right fun hC => exists_congr fun choice => and_congr_left fun _ =>
    forall₂_congr fun t htC => ?_
  have := hC.subset (hd.seen paths) htC
  exact Term.sets_eq paths (ht.sound t this) (ht.once t this)

theorem Decomposition.sets_eq {U : Finset P} {pivot : Finset (Finset (Term P)) → Term P}
    (hp : Pivots pivot) {d : Decomposition P} (h : d.Ready U) (hl : d.Least)
    (hc : Coherent fun works => d.Works works) (paths : Bool) {S : Finset P} :
    S ∈ d.sets pivot paths ↔ IsMinPath (seen paths fun works => d.Works works) S := by
  cases d with
  | always =>
    cases paths
    · simp only [sets, Bool.false_eq_true, ite_false]
      exact iff_of_false (Finset.notMem_empty _) fun h => h.1 trivial
    · simp only [sets, ite_true, Finset.mem_singleton]
      exact minPath_true.symm
  | one t => exact Term.sets_eq paths h.1 h.2.1
  | paths family =>
    obtain ⟨hd, -⟩ := h
    have hcX : Coherent fun works : Term P → Prop => ∃ S ∈ family, ∀ t ∈ S, works t :=
      fun w w' h ⟨S, hS, h'⟩ => ⟨S, hS, fun t ht => h t (h' t ht)⟩
    have hdep : DependsOn (fun works : Term P → Prop => ∃ S ∈ family, ∀ t ∈ S, works t)
        (family.biUnion id) := fun w w' h =>
      exists_congr fun S => and_congr_right fun hS => forall₂_congr fun t ht =>
        h t (Finset.mem_biUnion.2 ⟨S, hS, ht⟩)
    refine mem_core hd hcX hdep fun C => ?_
    cases paths
    · obtain ⟨h1, used, h2, -⟩ := planOfSets_right hp hd
      have hsub : (((planOfSets pivot family).steps.map (·.1)).toFinset) ⊆ family.biUnion id := by
        intro t ht
        obtain ⟨step, hs, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 ht)
        exact planOfSets_terms hp step hs
      obtain ⟨terms, ho, -, -⟩ := h2.ordered
      simp only [Bool.false_eq_true, ite_false]
      rw [Plan.sets_eq false ho (hcX.congr h1)]
      exact IsMinPath.congr (seen_congr false h1)
    · simp only [ite_true]
      exact (Iff.of_eq (by rw [show minimal family = family from hl])).symm.trans mem_minimal
  | graph plan =>
    obtain ⟨hd, used, -, ho⟩ := h
    obtain ⟨terms, ho, hsub, -⟩ := ho.ordered
    have hcX : Coherent (DecidesAt plan.steps plan.root) :=
      coherent_of_parts (hd.mono hsub) ho.dependsOn hc
    exact mem_core (hd.mono hsub) hcX ho.dependsOn fun C => Plan.sets_eq paths ho hcX C

/-- **The lists are right.** For every valid diagram, however it is decomposed, the path sets listed
are its minimal path sets and the cut sets its minimal cut sets: none is missing, and none holds a
part that it could do without. -/
theorem sets_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) (S : Finset P) :
    (S ∈ d.sets pivot true ↔ IsMinPath D.Works S) ∧
      (S ∈ d.sets pivot false ↔ IsMinCut D.Works S) := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  have key := fun paths => (Decomposition.sets_eq hp h2 (decomposes_least h)
    (D.works_coherent.congr h1) paths (S := S)).trans (IsMinPath.congr (seen_congr paths h1))
  exact ⟨key true, (key false).trans isMinCut_iff.symm⟩

/-- **The system works when all the parts of some path set listed do.** -/
theorem works_iff_path_set {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    (works : P → Prop) : D.Works works ↔ ∃ S ∈ d.sets pivot true, ∀ i ∈ S, works i := by
  rw [works_iff_minPath D.works_coherent (Diagram.works_dependsOn hD)]
  simp only [(sets_eq hD h hp _).1]

/-- **The system fails when all the parts of some cut set listed have.** -/
theorem fails_iff_cut_set {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    (works : P → Prop) : ¬ D.Works works ↔ ∃ S ∈ d.sets pivot false, ∀ i ∈ S, ¬ works i := by
  have := works_iff_minPath D.works_coherent.dual (Diagram.works_dependsOn hD).dual
    fun i => ¬ works i
  simp only [dual, not_not] at this
  rw [this]
  simp only [(sets_eq hD h hp _).2, isMinCut_iff]

/-- With the parts that always work folded out, a system works as it does with them working. -/
theorem fold_works_iff {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    (perfect : Finset P) (w : P → Prop) :
    (d.fold perfect).Works w ↔ D.Works fun i => i ∈ perfect ∨ w i := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  obtain ⟨h3, h4⟩ := fold_right (perfect := perfect) h2
  -- What is left has none of those parts.
  have free : (d.fold perfect).Works w ↔ (d.fold perfect).Works fun i => i ∈ perfect ∨ w i := by
    have term : ∀ {t t' : Term P}, t.fold perfect = some t' →
        (t'.Works w ↔ t'.Works fun i => i ∈ perfect ∨ w i) := fun e =>
      Term.works_congr _ fun i hi => (or_iff_right ((fold_parts e).2.1 i hi)).symm
    cases d with
    | always => exact Iff.rfl
    | one t =>
      rw [Decomposition.fold]
      rcases hf : t.fold perfect with _ | t'
      · exact Iff.rfl
      · exact term hf
    | paths family =>
      refine exists_congr fun S' => and_congr_right fun hS' => forall₂_congr fun t' ht' => ?_
      obtain ⟨S, -, rfl⟩ := Finset.mem_image.1 (Finset.mem_filter.1 hS').1
      obtain ⟨t, -, e⟩ := Finset.mem_biUnion.1 ht'
      exact term (by simpa [Option.mem_toFinset] using e)
    | graph plan =>
      obtain ⟨hd, used, -, ho⟩ := h3
      obtain ⟨terms, ho, hsub, -⟩ := ho.ordered
      refine ho.dependsOn _ _ fun t' ht' => ?_
      obtain ⟨t, -, e⟩ := foldSteps_terms t' (List.mem_toFinset.1 (hsub ht'))
      exact term e
  exact free.trans ((h4 _ fun i _ hi => .inl hi).trans (h1 _))

/-- **Parts that always work are in no list.** With them folded out, the sets listed are the minimal
ones of the system in which they work whatever happens. -/
theorem fold_sets_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) (perfect S : Finset P) :
    let works := fun w : P → Prop => D.Works fun i => i ∈ perfect ∨ w i
    (S ∈ (d.fold perfect).sets pivot true ↔ IsMinPath works S) ∧
      (S ∈ (d.fold perfect).sets pivot false ↔ IsMinCut works S) := by
  intro works
  have key := fold_works_iff hD h perfect
  have hc : Coherent works := fun w w' hw =>
    D.works_coherent _ _ fun i hi => hi.imp_right (hw i)
  have all := fun paths => (Decomposition.sets_eq hp (fold_right (decomposes_right hD h).2).1
    (decomposes_least h).fold (hc.congr key) paths (S := S)).trans
      (IsMinPath.congr (seen_congr paths key))
  exact ⟨all true, (all false).trans (isMinCut_iff (E := works)).symm⟩

end Whole

/-! ### The counts -/

section Counts

variable {X P : Type*} [DecidableEq X] [DecidableEq P]

omit [DecidableEq X] in
theorem combos_subset {f : X → Finset (Finset P)} {parts : X → Finset P} {l : List X}
    (h : ∀ t ∈ l, ∀ S ∈ f t, S ⊆ parts t) : ∀ {k : ℕ} {S : Finset P}, S ∈ combos k (l.map f) →
      ∀ i ∈ S, ∃ t ∈ l, i ∈ parts t := by
  induction l with
  | nil =>
    rintro (_ | k) S hS i hi
    · simp only [combos, Finset.mem_singleton] at hS
      simp [hS] at hi
    · simp [combos] at hS
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    rintro (_ | k) S hS i hi
    · simp only [combos, Finset.mem_singleton] at hS
      simp [hS] at hi
    · rw [List.map_cons, combos, Finset.mem_union, Finset.mem_biUnion] at hS
      rcases hS with ⟨A, hA, hS⟩ | hS
      · obtain ⟨T, hT, rfl⟩ := Finset.mem_image.1 hS
        rcases Finset.mem_union.1 hi with hi | hi
        · exact ⟨a, by simp, h.1 A hA hi⟩
        · obtain ⟨t, ht, hi⟩ := ih h.2 hT i hi
          exact ⟨t, by simp [ht], hi⟩
      · obtain ⟨t, ht, hi⟩ := ih h.2 hS i hi
        exact ⟨t, by simp [ht], hi⟩

omit [DecidableEq X] in
theorem card_combos {f : X → Finset (Finset P)} {parts : X → Finset P} {l : List X}
    (h : ∀ t ∈ l, ∀ S ∈ f t, S ⊆ parts t ∧ S.Nonempty)
    (hl : l.Pairwise fun t t' => Disjoint (parts t) (parts t')) :
    ∀ k, (combos k (l.map f)).card = chooseSum k (l.map fun t => (f t).card) := by
  induction l with
  | nil => rintro (_ | k) <;> simp [combos, chooseSum]
  | cons a l ih =>
    rw [List.pairwise_cons] at hl
    rw [List.forall_mem_cons] at h
    rintro (_ | k)
    · simp [combos, chooseSum]
    · have rest : ∀ {k} {T : Finset P}, T ∈ combos k (l.map f) → ∀ i ∈ T, i ∉ parts a := by
        intro k T hT i hi hia
        obtain ⟨t, ht, hit⟩ := combos_subset (fun t ht S hS => (h.2 t ht S hS).1) hT i hi
        exact Finset.disjoint_left.1 (hl.1 t ht) hia hit
      have e : ((f a).biUnion fun S => (combos k (l.map f)).image (S ∪ ·)) =
          (f a ×ˢ combos k (l.map f)).image fun p => p.1 ∪ p.2 := by
        ext S
        simp only [Finset.mem_biUnion, Finset.mem_image, Finset.mem_product, Prod.exists]
        constructor
        · rintro ⟨A, hA, T, hT, rfl⟩
          exact ⟨A, T, ⟨hA, hT⟩, rfl⟩
        · rintro ⟨A, T, ⟨hA, hT⟩, rfl⟩
          exact ⟨A, hA, T, hT, rfl⟩
      rw [List.map_cons, List.map_cons, combos, chooseSum, Finset.card_union_of_disjoint, e,
        Finset.card_image_of_injOn, Finset.card_product, ih h.2 hl.2, ih h.2 hl.2]
      · -- What is `a`'s of a union tells the one set, and what is not tells the other.
        rintro ⟨A, T⟩ hp ⟨A', T'⟩ hp' heq
        simp only [Finset.coe_product, Set.mem_prod, Finset.mem_coe] at hp hp' heq
        have own : ∀ i, (i ∈ A ↔ i ∈ A') ∧ (i ∈ T ↔ i ∈ T') := by
          intro i
          have h1 := (Finset.ext_iff.1 heq) i
          simp only [Finset.mem_union] at h1
          have h2 := rest hp.2 i
          have h3 := rest hp'.2 i
          have h4 := @(h.1 A hp.1).1 i
          have h5 := @(h.1 A' hp'.1).1 i
          tauto
        exact Prod.ext (Finset.ext fun i => (own i).1) (Finset.ext fun i => (own i).2)
      · rw [Finset.disjoint_left]
        intro S hS hS'
        obtain ⟨A, hA, hS⟩ := Finset.mem_biUnion.1 hS
        obtain ⟨T, -, rfl⟩ := Finset.mem_image.1 hS
        obtain ⟨hsub, i, hi⟩ := h.1 A hA
        exact rest hS' i (Finset.mem_union_left _ hi) (hsub hi)

/-- The sets of a term are of its own parts, and none is empty. -/
theorem Term.sets_own (paths : Bool) {t : Term P} (hs : t.Sound) (hn : t.parts.Nodup)
    {S : Finset P} (h : S ∈ t.sets paths) : S ⊆ t.parts.toFinset ∧ S.Nonempty := by
  have h := (Term.sets_eq paths hs hn).1 h
  refine ⟨h.subset (t.dependsOn.seen paths), Finset.ne_empty_iff_nonempty.1 ?_⟩
  rintro rfl
  have h := h.1
  cases paths
  · exact h (Term.all_work hs fun i _ => by simp)
  · exact Term.none_work hs (fun i _ => by simp) h

/-- **A term's count is how many sets it has.** -/
theorem Term.count_eq (paths : Bool) {t : Term P} (hs : t.Sound) (hn : t.parts.Nodup) :
    t.count paths = (t.sets paths).card := by
  induction t using Term.induct with
  | part i => simp [Term.count, Term.sets]
  | group kind members ih =>
    obtain ⟨hd, hnd⟩ := Term.members_distinct hs hn
    rw [Term.count, Term.sets, card_combos (parts := fun t : Term P => t.parts.toFinset)]
    · congr 1
      exact List.map_congr_left fun t ht =>
        ih t ht (hd.sound t (by simpa using ht)) (hd.once t (by simpa using ht))
    · exact fun t ht S hS =>
        Term.sets_own paths (hd.sound t (by simpa using ht)) (hd.once t (by simpa using ht)) hS
    · exact hnd.imp_of_mem fun {t t'} ht ht' hne =>
        (Term.apart hd).apart t (by simpa using ht) t' (by simpa using ht') hne

/-- The count of a core: over its sets of terms, the products of the terms' own. -/
theorem card_core {core : Finset (Finset X)} {terms : Finset X} {sets : X → Finset (Finset P)}
    {parts : X → Finset P} (hc : ∀ C ∈ core, C ⊆ terms)
    (h : ∀ t ∈ terms, ∀ S ∈ sets t, S ⊆ parts t ∧ S.Nonempty)
    (apart : ∀ t ∈ terms, ∀ t' ∈ terms, t ≠ t' → Disjoint (parts t) (parts t')) :
    (core.biUnion fun C => joint C sets).card = ∑ C ∈ core, ∏ t ∈ C, (sets t).card := by
  -- A union tells which set of terms it is of, and each term's own set.
  have tells : ∀ C ∈ core, ∀ choice : X → Finset P, (∀ t ∈ C, choice t ∈ sets t) →
      ∀ t ∈ terms, ∀ i ∈ parts t, (i ∈ C.biUnion choice ↔ t ∈ C ∧ i ∈ choice t) := by
    intro C hC choice hch t ht i hi
    refine ⟨fun hS => ?_, fun ⟨h1, h2⟩ => Finset.mem_biUnion.2 ⟨t, h1, h2⟩⟩
    obtain ⟨t', ht', hi'⟩ := Finset.mem_biUnion.1 hS
    by_cases e : t = t'
    · exact e ▸ ⟨ht', hi'⟩
    · exact absurd ((h t' (hc C hC ht') _ (hch t' ht')).1 hi')
        (Finset.disjoint_left.1 (apart t ht t' (hc C hC ht') e) hi)
  rw [Finset.card_biUnion]
  · refine Finset.sum_congr rfl fun C hC => ?_
    rw [joint, Finset.card_image_of_injOn, Finset.card_pi]
    intro choice hch choice' hch' heq
    simp only [Finset.mem_coe, Finset.mem_pi] at hch hch'
    funext t ht
    ext i
    have key : ∀ c : ∀ t ∈ C, Finset P, (∀ t (ht : t ∈ C), c t ht ∈ sets t) →
        (i ∈ c t ht ↔ i ∈ parts t ∧ i ∈ C.attach.biUnion fun u => c u.1 u.2) := by
      intro c hc'
      constructor
      · intro hi
        exact ⟨(h t (hc C hC ht) _ (hc' t ht)).1 hi,
          Finset.mem_biUnion.2 ⟨⟨t, ht⟩, Finset.mem_attach _ _, hi⟩⟩
      · rintro ⟨hi, hi'⟩
        obtain ⟨⟨t', ht'⟩, -, hi'⟩ := Finset.mem_biUnion.1 hi'
        by_cases e : t = t'
        · subst e
          exact hi'
        · exact absurd ((h t' (hc C hC ht') _ (hc' t' ht')).1 hi')
            (Finset.disjoint_left.1 (apart t (hc C hC ht) t' (hc C hC ht') e) hi)
    rw [key choice hch, key choice' hch']
    dsimp only at heq
    rw [heq]
  · intro C hC C' hC' hne
    rw [Function.onFun, Finset.disjoint_left]
    intro S hS hS'
    obtain ⟨choice, h1, rfl⟩ := mem_joint.1 hS
    obtain ⟨choice', h2, e⟩ := mem_joint.1 hS'
    refine hne (Finset.ext fun t => ?_)
    have one : ∀ A ∈ core, ∀ c : X → Finset P, (∀ t ∈ A, c t ∈ sets t) →
        (t ∈ A ↔ t ∈ terms ∧ ∃ i ∈ parts t, i ∈ A.biUnion c) := by
      intro A hA c hA'
      constructor
      · intro ht
        obtain ⟨hsub, i, hi⟩ := h t (hc A hA ht) _ (hA' t ht)
        exact ⟨hc A hA ht, i, hsub hi, Finset.mem_biUnion.2 ⟨t, ht, hi⟩⟩
      · rintro ⟨ht, i, hi, hi'⟩
        exact ((tells A hA c hA' t ht i hi).1 hi').1
    rw [one C hC choice h1, one C' hC' choice' h2, e]

end Counts

section CountWhole

variable {V P : Type*} [DecidableEq V] [DecidableEq P]

theorem Decomposition.count_eq {U : Finset P} {pivot : Finset (Finset (Term P)) → Term P}
    (hp : Pivots pivot) {d : Decomposition P} (h : d.Ready U) (hl : d.Least)
    (hc : Coherent fun works => d.Works works) (paths : Bool) :
    d.count pivot paths = (d.sets pivot paths).card := by
  have core : ∀ {terms : Finset (Term P)}, Distinct terms → ∀ {family : Finset (Finset (Term P))},
      (∀ C ∈ family, C ⊆ terms) → ∑ C ∈ family, ∏ t ∈ C, t.count paths =
        (family.biUnion fun C => joint C (Term.sets paths)).card := by
    intro terms ht family hf
    rw [card_core hf (fun t h S hS => Term.sets_own paths (ht.sound t h) (ht.once t h) hS)
      (Term.apart ht).apart]
    exact Finset.sum_congr rfl fun C hC => Finset.prod_congr rfl fun t htC =>
      Term.count_eq paths (ht.sound t (hf C hC htC)) (ht.once t (hf C hC htC))
  cases d with
  | always => cases paths <;> simp [count, sets]
  | one t => exact Term.count_eq paths h.1 h.2.1
  | paths family =>
    obtain ⟨hd, -⟩ := h
    refine core hd fun C hC => ?_
    cases paths
    · obtain ⟨h1, used, h2, -⟩ := planOfSets_right hp hd
      obtain ⟨terms, ho, hsub, -⟩ := h2.ordered
      have hcX : Coherent fun works : Term P → Prop => ∃ S ∈ family, ∀ t ∈ S, works t :=
        fun w w' h ⟨S, hS, h'⟩ => ⟨S, hS, fun t ht => h t (h' t ht)⟩
      have hC := (Plan.sets_eq false ho (hcX.congr h1) C).1 (by simpa using hC)
      refine (hC.subset (ho.dependsOn.seen false)).trans (hsub.trans fun t ht => ?_)
      obtain ⟨step, hs, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 ht)
      exact planOfSets_terms hp step hs
    · exact fun t ht => Finset.mem_biUnion.2 ⟨C, by simpa using hC, ht⟩
  | graph plan =>
    obtain ⟨hd, used, -, ho⟩ := h
    obtain ⟨terms, ho, hsub, -⟩ := ho.ordered
    have hcX : Coherent (DecidesAt plan.steps plan.root) :=
      coherent_of_parts (hd.mono hsub) ho.dependsOn hc
    exact core (hd.mono hsub) fun C hC =>
      ((Plan.sets_eq paths ho hcX C).1 hC).subset (ho.dependsOn.seen paths)

/-- **The counts are right**, wherever in the diagram a part is drawn, and however often. -/
theorem count_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) (paths : Bool) :
    d.count pivot paths = (d.sets pivot paths).card := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  exact Decomposition.count_eq hp h2 (decomposes_least h) (D.works_coherent.congr h1) paths

/-- So are they with the parts that always work folded out. -/
theorem fold_count_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) (perfect : Finset P)
    (paths : Bool) :
    (d.fold perfect).count pivot paths = ((d.fold perfect).sets pivot paths).card := by
  have hc : Coherent fun w : P → Prop => D.Works fun i => i ∈ perfect ∨ w i := fun w w' hw =>
    D.works_coherent _ _ fun i hi => hi.imp_right (hw i)
  exact Decomposition.count_eq hp (fold_right (decomposes_right hD h).2).1
    (decomposes_least h).fold (hc.congr (fold_works_iff hD h perfect)) paths

end CountWhole

end Repyability
