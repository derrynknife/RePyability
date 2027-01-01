import RepyabilityProofs.MethodProof

/-!
# Parts that always work can be folded out
-/

namespace Repyability

section Terms

variable {P : Type*} [DecidableEq P] {perfect : Finset P} {works : P → Prop}

omit [DecidableEq P] in
/-- The three ways to put together more than one member. -/
theorem needing_cases {members : List (Term P)} {k : ℕ} (h0 : k ≠ 0) :
    (∃ t, members = [t] ∧ needing members k = some t) ∨
    (k = 1 ∧ needing members k = some (.group .parallel (opened .parallel members))) ∨
    (k = members.length ∧ needing members k = some (.group .series (opened .series members))) ∨
    (k ≠ 1 ∧ k ≠ members.length ∧ needing members k = some (.group (.koon k) members)) := by
  unfold needing
  rw [ite_eq_right h0]
  split
  · next t => exact .inl ⟨t, rfl, rfl⟩
  · by_cases h1 : k = 1
    · exact .inr (.inl ⟨h1, ite_eq_left h1⟩)
    · rw [ite_eq_right h1]
      by_cases h2 : k = members.length
      · exact .inr (.inr (.inl ⟨h2, ite_eq_left h2⟩))
      · exact .inr (.inr (.inr ⟨h1, h2, ite_eq_right h2⟩))

omit [DecidableEq P] in
theorem needing_parts {members : List (Term P)} {k : ℕ} {t : Term P}
    (h : needing members k = some t) : k ≠ 0 ∧ t.parts = (members.map Term.parts).flatten := by
  have h0 : k ≠ 0 := by
    rintro rfl
    simp [needing] at h
  refine ⟨h0, ?_⟩
  rcases needing_cases (members := members) h0 with
    ⟨t', rfl, e⟩ | ⟨-, e⟩ | ⟨-, e⟩ | ⟨-, -, e⟩ <;> rw [e] at h <;> obtain rfl := Option.some.inj h
  · simp
  · rw [Term.parts, opened_parts]
  · rw [Term.parts, opened_parts]
  · rw [Term.parts]

omit [DecidableEq P] in
/-- What is left of a group is the group of what is left. -/
theorem needing_right {members : List (Term P)} {k : ℕ} (hk : k ≤ members.length)
    {t : Term P} (h : needing members k = some t) :
    (t.Works works ↔ k ≤ howMany (members.map (Term.Works works))) ∧
      ((∀ a ∈ members, a.Sound) → t.Sound) := by
  have h0 := (needing_parts h).1
  have hm : members ≠ [] := by
    rintro rfl
    exact h0 (by simpa using hk)
  rcases needing_cases (members := members) h0 with
    ⟨t', rfl, e⟩ | ⟨h1, e⟩ | ⟨h1, e⟩ | ⟨h1, -, e⟩ <;> rw [e] at h <;>
    obtain rfl := Option.some.inj h
  · have : k = 1 := by
      simp only [List.length_singleton] at hk
      omega
    subst this
    refine ⟨?_, fun h => h _ (by simp)⟩
    by_cases ht : t'.Works works <;> simp [howMany_cons, ht]
  · subst h1
    refine ⟨?_, fun h => Term.sound_group.2 ⟨⟨opened_ne_nil h hm, by simp⟩, opened_sound h⟩⟩
    rw [parallel_works rfl, opened_parallel, one_le_howMany]
  · subst h1
    refine ⟨?_, fun h => Term.sound_group.2 ⟨⟨opened_ne_nil h hm, by simp⟩, opened_sound h⟩⟩
    rw [series_works rfl, opened_series, length_le_howMany]
  · refine ⟨by rw [Term.works_group, Kind.need], fun h => Term.sound_group.2 ⟨⟨hm, ?_⟩, h⟩⟩
    rintro k' e
    obtain rfl := Kind.koon.inj e
    omega

theorem fold_group (kind : Kind) (members : List (Term P)) :
    (Term.group kind members).fold perfect =
      needing (members.map (Term.fold perfect)).reduceOption (kind.needOfRest members.length
        (members.map (Term.fold perfect)).reduceOption.length) := by
  rw [Term.fold]

theorem fold_length (members : List (Term P)) :
    (members.map (Term.fold perfect)).reduceOption.length ≤ members.length :=
  (List.reduceOption_length_le _).trans (by simp)

/-- The members that are left, and those that always work. -/
theorem fold_howMany {members : List (Term P)}
    (h : ∀ t ∈ members, match t.fold perfect with
      | none => t.Works works
      | some t' => (t'.Works works ↔ t.Works works)) :
    howMany (members.map (Term.Works works)) =
      howMany ((members.map (Term.fold perfect)).reduceOption.map (Term.Works works)) +
        (members.length - (members.map (Term.fold perfect)).reduceOption.length) := by
  induction members with
  | nil => simp [List.reduceOption]
  | cons t members ih =>
    rw [List.forall_mem_cons] at h
    have ih := ih h.2
    have hl := fold_length (perfect := perfect) members
    have ht := h.1
    rcases hf : t.fold perfect with _ | t'
    · rw [hf] at ht
      simp only [List.map_cons, hf, List.reduceOption_cons_of_none, howMany_cons, ht, ite_true, ih,
        List.length_cons]
      omega
    · rw [hf] at ht
      simp only at ht
      simp only [List.map_cons, hf, List.reduceOption_cons_of_some, howMany_cons, ht, ih,
        List.length_cons]
      omega

theorem needOfRest_le (kind : Kind) {n rest : ℕ} (hr : rest ≤ n)
    (h0 : n ≠ 0) (h : ∀ k, kind = .koon k → 1 ≤ k ∧ k ≤ n) : kind.needOfRest n rest ≤ rest := by
  rcases kind with _ | _ | k
  · exact le_rfl
  · simp only [Kind.needOfRest]
    split_ifs <;> omega
  · have := h k rfl
    simp only [Kind.needOfRest]
    omega

theorem needOfRest_iff (kind : Kind) {n rest c : ℕ} (hr : rest ≤ n) :
    kind.needOfRest n rest ≤ c ↔ kind.need n ≤ c + (n - rest) := by
  rcases kind with _ | _ | k <;> simp only [Kind.needOfRest, Kind.need]
  · omega
  · split_ifs <;> omega
  · omega

/-- **A term without its perfect parts works when the term does**, if those parts work. -/
theorem fold_works {t : Term P} (ht : t.Sound) (hw : ∀ i ∈ t.parts, i ∈ perfect → works i) :
    match t.fold perfect with
    | none => t.Works works
    | some t' => (t'.Works works ↔ t.Works works) := by
  induction t using Term.induct with
  | part i =>
    rw [Term.fold]
    by_cases h : i ∈ perfect
    · rw [ite_eq_left h]
      exact Term.works_part.2 (hw i (by simp [Term.parts]) h)
    · rw [ite_eq_right h]
  | group kind members ih =>
    rw [Term.sound_group] at ht
    have count := fold_howMany fun t h => ih t h (ht.2 t h) fun i hi =>
      hw i (Term.mem_parts_group.2 ⟨t, h, hi⟩)
    have hl := fold_length (perfect := perfect) members
    rw [fold_group, Term.works_group, count, ← needOfRest_iff kind hl]
    split
    · next e =>
      by_cases h0 : kind.needOfRest members.length
          (members.map (Term.fold perfect)).reduceOption.length = 0
      · omega
      · rcases needing_cases (members := (members.map (Term.fold perfect)).reduceOption) h0 with
          ⟨t', -, e'⟩ | ⟨-, e'⟩ | ⟨-, e'⟩ | ⟨-, -, e'⟩ <;> rw [e'] at e <;> cases e
    · next t' e => exact (needing_right (needOfRest_le kind hl (by simpa using ht.1.1) ht.1.2) e).1

/-- What is left has only parts of the term, none of them perfect, and is as sound. -/
theorem fold_parts {t t' : Term P} (h : t.fold perfect = some t') :
    t'.parts.Sublist t.parts ∧ (∀ i ∈ t'.parts, i ∉ perfect) ∧ (t.Sound → t'.Sound) := by
  induction t using Term.induct generalizing t' with
  | part i =>
    rw [Term.fold] at h
    split_ifs at h with hi
    obtain rfl := Option.some.inj h
    exact ⟨List.Sublist.refl _, by simpa [Term.parts] using hi, id⟩
  | group kind members ih =>
    have mem : ∀ t' ∈ (members.map (Term.fold perfect)).reduceOption,
        ∃ t ∈ members, t.fold perfect = some t' := by
      intro t' ht'
      rw [List.reduceOption_mem_iff, List.mem_map] at ht'
      exact ht'
    have sub : ((members.map (Term.fold perfect)).reduceOption.map Term.parts).flatten.Sublist
        (members.map Term.parts).flatten := by
      clear h mem
      induction members with
      | nil => simp
      | cons t members ih' =>
        have ih' := ih' fun t ht => ih t (List.mem_cons_of_mem _ ht)
        rcases hf : t.fold perfect with _ | t'
        · simp only [List.map_cons, hf, List.reduceOption_cons_of_none, List.flatten_cons]
          exact ih'.trans (List.sublist_append_right _ _)
        · simp only [List.map_cons, hf, List.reduceOption_cons_of_some, List.flatten_cons]
          exact (ih t (by simp) hf).1.append ih'
    rw [fold_group] at h
    refine ⟨by rw [(needing_parts h).2, Term.parts]; exact sub, ?_, fun hs => ?_⟩
    · intro i hi
      rw [(needing_parts h).2] at hi
      simp only [List.mem_flatten, List.mem_map, exists_exists_and_eq_and] at hi
      obtain ⟨t, ht, hi⟩ := hi
      obtain ⟨u, hu, e⟩ := mem t ht
      exact (ih u hu e).2.1 i hi
    · rw [Term.sound_group] at hs
      refine (needing_right (works := fun _ => True)
        (needOfRest_le kind (fold_length members) (by simpa using hs.1.1) hs.1.2) h).2 fun t ht => ?_
      obtain ⟨u, hu, e⟩ := mem t ht
      exact (ih u hu e).2.2 (hs.2 u hu)

end Terms

/-! ### The steps -/

section Steps

variable {P : Type*} [DecidableEq P] {perfect : Finset P}

/-- One step more to fold. -/
def foldOne (perfect : Finset P) (state : List (Term P × ℕ × ℕ) × List ℕ)
    (step : Term P × ℕ × ℕ) : List (Term P × ℕ × ℕ) × List ℕ :=
  match step.1.fold perfect with
  | none => (state.1, state.2 ++ [state.2.getD step.2.1 0])
  | some t =>
    if state.2.getD step.2.1 0 = state.2.getD step.2.2 0 then
      (state.1, state.2 ++ [state.2.getD step.2.1 0])
    else (state.1 ++ [(t, state.2.getD step.2.1 0, state.2.getD step.2.2 0)],
      state.2 ++ [state.1.length + 2])

theorem foldSteps_append {steps : List (Term P × ℕ × ℕ)} {step : Term P × ℕ × ℕ} :
    foldSteps perfect (steps ++ [step]) = foldOne perfect (foldSteps perfect steps) step := by
  rw [foldSteps, List.foldl_append]
  rfl

/-- What is known of a slot `i + 2` of the steps folded: it is that of its active branch, or it is
a step kept. -/
def Folded (perfect : Finset P) (state : List (Term P × ℕ × ℕ) × List ℕ) (i : ℕ) (t : Term P)
    (a b : ℕ) : Prop :=
  match t.fold perfect with
  | none => state.2.getD (i + 2) 0 = state.2.getD a 0
  | some t' => (state.2.getD a 0 = state.2.getD b 0 ∧ state.2.getD (i + 2) 0 = state.2.getD a 0) ∨
      ∃ j, state.2.getD (i + 2) 0 = j + 2 ∧
        state.1[j]? = some (t', state.2.getD a 0, state.2.getD b 0) ∧
        state.2.getD a 0 < j + 2 ∧ state.2.getD b 0 < j + 2

theorem foldSteps_right (steps : List (Term P × ℕ × ℕ)) :
    (foldSteps perfect steps).2.length = steps.length + 2 ∧
    (∀ n ∈ (foldSteps perfect steps).2, n < (foldSteps perfect steps).1.length + 2) ∧
    (foldSteps perfect steps).2.getD 0 0 = 0 ∧ (foldSteps perfect steps).2.getD 1 0 = 1 ∧
    ∀ i t a b, steps[i]? = some (t, a, b) → a < i + 2 → b < i + 2 →
      Folded perfect (foldSteps perfect steps) i t a b := by
  induction steps using List.reverseRecOn with
  | nil => simp [foldSteps]
  | append_singleton steps step ih =>
    obtain ⟨h1, h2, h3, h4, h5⟩ := ih
    rw [foldSteps_append]
    generalize foldSteps perfect steps = state at *
    obtain ⟨kept, slot⟩ := state
    dsimp only at h1 h2 h3 h4
    have small : ∀ n, slot.getD n 0 < kept.length + 2 := by
      intro n
      by_cases hn : n < slot.length
      · rw [List.getD_eq_getElem _ _ hn]
        exact h2 _ (List.getElem_mem hn)
      · rw [List.getD_eq_default _ _ (not_lt.1 hn)]
        omega
    have old : ∀ (last : ℕ) (n : ℕ), n < steps.length + 2 →
        (slot ++ [last]).getD n 0 = slot.getD n 0 :=
      fun last n hn => List.getD_append _ _ _ _ (by omega)
    have new : ∀ last : ℕ, (slot ++ [last]).getD (steps.length + 2) 0 = last := by
      intro last
      rw [List.getD_append_right _ _ _ _ (by omega), h1]
      simp
    -- What the last step adds: a slot, and perhaps a step.
    obtain ⟨more, last, e, hlast, hfold⟩ : ∃ more last,
        foldOne perfect (kept, slot) step = (kept ++ more, slot ++ [last]) ∧
        last < (kept ++ more).length + 2 ∧
        (step.2.1 < steps.length + 2 → step.2.2 < steps.length + 2 →
          Folded perfect (kept ++ more, slot ++ [last]) steps.length step.1 step.2.1 step.2.2) := by
      obtain ⟨t, a, b⟩ := step
      have ha := small a
      have hb := small b
      rcases hf : t.fold perfect with _ | t'
      · refine ⟨[], slot.getD a 0, by simp [foldOne, hf], by simpa using ha, fun h _ => ?_⟩
        simp only [Folded, hf, new, old _ a h]
      · by_cases hab : slot.getD a 0 = slot.getD b 0
        · refine ⟨[], slot.getD a 0, by simp only [foldOne, hf, hab, ite_true, List.append_nil],
            by simpa using ha, fun h h' => ?_⟩
          simp only [Folded, hf, new, old _ a h, old _ b h']
          exact .inl ⟨hab, trivial⟩
        · refine ⟨[(t', slot.getD a 0, slot.getD b 0)], kept.length + 2,
            by simp only [foldOne, hf, hab, ite_false], by simp, fun h h' => ?_⟩
          simp only [Folded, hf, new, old _ a h, old _ b h']
          exact .inr ⟨kept.length, rfl, by simp, ha, hb⟩
    rw [e]
    refine ⟨by simp [h1], ?_, by rw [old _ _ (by omega), h3], by rw [old _ _ (by omega), h4], ?_⟩
    · intro n hn
      dsimp only at hn ⊢
      rcases List.mem_append.1 hn with hn | hn
      · have := h2 n hn
        rw [List.length_append]
        omega
      · rw [List.mem_singleton.1 hn]
        exact hlast
    · intro i t a b hi ha hb
      rcases lt_trichotomy i steps.length with h | rfl | h
      · rw [List.getElem?_append_left h] at hi
        have := h5 i t a b hi ha hb
        unfold Folded at this ⊢
        dsimp only at this ⊢
        rw [old _ (i + 2) (by omega), old _ a (by omega), old _ b (by omega)]
        rcases hf : t.fold perfect with _ | t'
        · rwa [hf] at this
        · rw [hf] at this
          refine this.imp id ?_
          rintro ⟨j, h6, h7, h8⟩
          refine ⟨j, h6, ?_, h8⟩
          rw [List.getElem?_append_left (List.getElem?_eq_some_iff.1 h7).1, h7]
      · simp only [List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero,
          Option.some.injEq] at hi
        subst hi
        exact hfold ha hb
      · rw [List.getElem?_eq_none (by simp; omega)] at hi
        simp at hi

/-- The steps kept decide what the steps did, where the perfect parts work, and still meet no part
twice. -/
theorem foldSteps_answers {steps : List (Term P × ℕ × ℕ)} {slot : ℕ} {used : Finset P}
    (h : OnceOnly steps slot used) :
    (∃ used' ⊆ used, OnceOnly (foldSteps perfect steps).1
      ((foldSteps perfect steps).2.getD slot 0) used') ∧
    ∀ works : P → Prop, (∀ i ∈ used, i ∈ perfect → works i) →
      (DecidesAt (foldSteps perfect steps).1 ((foldSteps perfect steps).2.getD slot 0)
        (fun t => t.Works works) ↔ DecidesAt steps slot fun t => t.Works works) := by
  obtain ⟨-, -, h0, h1, all⟩ := foldSteps_right (perfect := perfect) steps
  induction h with
  | fail =>
    rw [h0]
    exact ⟨⟨∅, by simp, .fail⟩, fun _ _ => iff_of_false (decidesAt_zero _ _) (decidesAt_zero _ _)⟩
  | work =>
    rw [h1]
    exact ⟨⟨∅, by simp, .work⟩, fun _ _ => iff_of_true (decidesAt_one _ _) (decidesAt_one _ _)⟩
  | step i t a b used used' h ha hb _ _ sound once apart iha ihb =>
    obtain ⟨⟨u, hu, ou⟩, su⟩ := iha
    obtain ⟨⟨u', hu', ou'⟩, su'⟩ := ihb
    have key := all i t a b h ha hb
    have sub : used ⊆ t.parts.toFinset ∪ (used ∪ used') := fun j hj => by simp [hj]
    have sub' : used' ⊆ t.parts.toFinset ∪ (used ∪ used') := fun j hj => by simp [hj]
    have tw := fun (works : P → Prop)
      (hw : ∀ j ∈ t.parts.toFinset ∪ (used ∪ used'), j ∈ perfect → works j) =>
      fold_works (perfect := perfect) sound fun j hj => hw j (by simp [hj])
    unfold Folded at key
    rcases hf : t.fold perfect with _ | t'
    · simp only [hf] at key tw
      rw [key]
      refine ⟨⟨u, hu.trans sub, ou⟩, fun works hw => ?_⟩
      rw [su works fun j hj => hw j (sub hj), decidesAt_step h ha hb]
      simp [tw works hw]
    · simp only [hf] at key tw
      obtain ⟨p1, -, p3⟩ := fold_parts hf
      rcases key with ⟨hab, key⟩ | ⟨j, key, hj, ha', hb'⟩
      · rw [key]
        refine ⟨⟨u, hu.trans sub, ou⟩, fun works hw => ?_⟩
        have s1 := su works fun j hj => hw j (sub hj)
        have s2 := su' works fun j hj => hw j (sub' hj)
        rw [← hab, s1] at s2
        rw [s1, decidesAt_step h ha hb, ← s2]
        tauto
      · rw [key]
        refine ⟨⟨_, ?_, .step j t' _ _ u u' hj ha' hb' ou ou' (p3 sound) (p1.nodup once)
          fun l hl => ⟨fun h => (apart l (p1.subset hl)).1 (hu h),
            fun h => (apart l (p1.subset hl)).2 (hu' h)⟩⟩, fun works hw => ?_⟩
        · refine Finset.union_subset_union ?_ (Finset.union_subset_union hu hu')
          intro l hl
          rw [List.mem_toFinset] at hl ⊢
          exact p1.subset hl
        · rw [decidesAt_step hj ha' hb', decidesAt_step h ha hb,
            su works fun j hj => hw j (sub hj), su' works fun j hj => hw j (sub' hj), tw works hw]

/-- The terms of the steps kept are what is left of terms of the steps. -/
theorem foldSteps_terms {steps : List (Term P × ℕ × ℕ)} :
    ∀ t' ∈ (foldSteps perfect steps).1.map (·.1),
      ∃ t ∈ (steps.map (·.1)).toFinset, t.fold perfect = some t' := by
  induction steps using List.reverseRecOn with
  | nil => simp [foldSteps]
  | append_singleton steps step ih =>
    have ih : ∀ t' ∈ (foldSteps perfect steps).1.map (·.1),
        ∃ t ∈ ((steps ++ [step]).map (·.1)).toFinset, t.fold perfect = some t' := by
      intro t' ht'
      obtain ⟨t, ht, e⟩ := ih t' ht'
      exact ⟨t, by simp only [List.mem_toFinset, List.map_append, List.mem_append] at ht ⊢; exact .inl ht, e⟩
    rw [foldSteps_append, foldOne]
    split
    · exact ih
    · next t e =>
      split_ifs
      · exact ih
      · intro t' ht'
        rw [List.map_append, List.mem_append] at ht'
        rcases ht' with ht' | ht'
        · exact ih t' ht'
        · obtain rfl : t' = t := by simpa using ht'
          exact ⟨step.1, by simp, e⟩

/-- What is left of terms that share no part are terms that share none. -/
theorem Distinct.fold {terms terms' : Finset (Term P)} (h : Distinct terms)
    (mem : ∀ t' ∈ terms', ∃ t ∈ terms, t.fold perfect = some t') : Distinct terms' := by
  refine ⟨?_, ?_, ?_⟩
  · intro t' ht'
    obtain ⟨t, ht, e⟩ := mem t' ht'
    exact (fold_parts e).2.2 (h.sound t ht)
  · intro t' ht'
    obtain ⟨t, ht, e⟩ := mem t' ht'
    exact (fold_parts e).1.nodup (h.once t ht)
  · intro t1 ht1 t2 ht2
    obtain ⟨u1, hu1, e1⟩ := mem t1 ht1
    obtain ⟨u2, hu2, e2⟩ := mem t2 ht2
    rcases h.apart u1 hu1 u2 hu2 with rfl | h
    · exact .inl (Option.some.inj (e1.symm.trans e2))
    · exact .inr fun i hi hi' => h i ((fold_parts e1).1.subset hi) ((fold_parts e2).1.subset hi')

end Steps

/-! ### The decomposition -/

section Whole

variable {V P K : Type*} [DecidableEq P] [CommSemiring K] {perfect : Finset P}

theorem fold_right {U : Finset P} {d : Decomposition P} (h : d.Ready U) :
    (d.fold perfect).Ready U ∧ ∀ works : P → Prop, (∀ i ∈ U, i ∈ perfect → works i) →
      ((d.fold perfect).Works works ↔ d.Works works) := by
  cases d with
  | always => exact ⟨trivial, fun _ _ => Iff.rfl⟩
  | one t =>
    obtain ⟨h1, h2, h3⟩ := h
    have tw := fun (works : P → Prop) (hw : ∀ i ∈ U, i ∈ perfect → works i) =>
      fold_works (perfect := perfect) h1 fun i hi => hw i (h3 i hi)
    rw [Decomposition.fold]
    rcases hf : t.fold perfect with _ | t' <;> simp only [hf] at tw ⊢
    · exact ⟨trivial, fun works hw => iff_of_true trivial (tw works hw)⟩
    · obtain ⟨p1, -, p3⟩ := fold_parts hf
      exact ⟨⟨p3 h1, p1.nodup h2, fun i hi => h3 i (p1.subset hi)⟩, tw⟩
  | paths family =>
    obtain ⟨h1, h2⟩ := h
    have mem : ∀ t' ∈ (minimal (family.image fun S => S.biUnion fun t =>
        (t.fold perfect).toFinset)).biUnion id,
        ∃ t ∈ family.biUnion id, t.fold perfect = some t' := by
      intro t' ht'
      obtain ⟨S', hS', ht'⟩ := Finset.mem_biUnion.1 ht'
      obtain ⟨S, hS, rfl⟩ := Finset.mem_image.1 (Finset.mem_filter.1 hS').1
      obtain ⟨t, ht, ht'⟩ := Finset.mem_biUnion.1 ht'
      exact ⟨t, Finset.mem_biUnion.2 ⟨S, hS, ht⟩, by simpa [Option.mem_toFinset] using ht'⟩
    refine ⟨⟨h1.fold mem, ?_⟩, ?_⟩
    · intro t' ht' i hi
      obtain ⟨t, ht, e⟩ := mem t' ht'
      exact h2 t ht i ((fold_parts e).1.subset hi)
    · intro works hw
      simp only [Decomposition.fold, Decomposition.Works]
      rw [minimal_iff (h := fun t : Term P => t.Works works)]
      simp only [Finset.exists_mem_image, Finset.mem_biUnion, forall_exists_index, and_imp]
      refine exists_congr fun S => and_congr_right fun hS => ?_
      have each : ∀ t ∈ S, ((∀ t' ∈ (t.fold perfect).toFinset, t'.Works works) ↔ t.Works works) := by
        intro t ht
        have ht : t ∈ family.biUnion id := Finset.mem_biUnion.2 ⟨S, hS, ht⟩
        have := fold_works (perfect := perfect) (h1.sound t ht) fun i hi => hw i (h2 t ht i hi)
        rcases hf : t.fold perfect with _ | t' <;> simp only [hf] at this ⊢
        · simp [this]
        · simp [this]
      constructor
      · exact fun h t ht => (each t ht).1 fun t' ht' => h t' t ht ht'
      · exact fun h t' t ht ht' => (each t ht).2 (h t ht) t' ht'
  | graph plan =>
    obtain ⟨h1, used, hU, h⟩ := h
    obtain ⟨⟨used', hu, ho⟩, hs⟩ := foldSteps_answers (perfect := perfect) h
    exact ⟨⟨h1.fold fun t' ht' => foldSteps_terms t' (List.mem_toFinset.1 ht'), used', hu.trans hU, ho⟩, fun works hw => hs works fun i hi => hw i (hU hi)⟩

/-- Combinations in which a part that always works fails have no chance. -/
theorem total_of_perfect {U : Finset P} {p q : P → K} {E F : (P → Prop) → Prop}
    (hperfect : ∀ i ∈ perfect, p i = 1 ∧ q i = 0)
    (h : ∀ works : P → Prop, (∀ i ∈ U, i ∈ perfect → works i) → (E works ↔ F works)) :
    total U p q E = total U p q F := by
  classical
  simp only [total_eq]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hs : ∀ i ∈ U, i ∈ perfect → i ∈ s
  · simp only [h (· ∈ s) hs]
  · push Not at hs
    obtain ⟨i, hi, hp, his⟩ := hs
    have : chance U p q s = 0 := Finset.prod_eq_zero hi (by simp [his, (hperfect i hp).2])
    simp [this]

variable [DecidableEq V]

/-- **Parts that always work can be folded out.** What is left gives the same answers. -/
theorem fold_values_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    {perfect : Finset P} {p q : P → K} (hpq : ∀ i ∈ D.parts, p i + q i = 1)
    (hperfect : ∀ i ∈ perfect, p i = 1 ∧ q i = 0) :
    (d.fold perfect).values pivot p q = (D.reliability p q, D.unreliability p q) := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  obtain ⟨h3, h4⟩ := fold_right (perfect := perfect) h2
  rw [Decomposition.values_eq hpq hp h3, Diagram.reliability, Diagram.unreliability]
  refine Prod.ext ?_ ?_
  · exact total_of_perfect hperfect fun works hw => (h4 works hw).trans (h1 works)
  · exact total_of_perfect hperfect fun works hw => not_congr ((h4 works hw).trans (h1 works))

end Whole

end Repyability
