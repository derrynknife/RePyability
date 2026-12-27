import RepyabilityProofs.MethodProof

/-!
# Parts that always work can be folded out
-/

namespace Repyability

section Terms

variable {P : Type*} [DecidableEq P] {perfect : Finset P} {works : P → Prop}

omit [DecidableEq P] in
/-- What is left of a group is the group of what is left. -/
theorem needing_right {members : List (Term P)} {k : ℕ} (hk : k ≤ members.length ∨ k ≤ 1) :
    (needing members k = none → k = 0) ∧
    ∀ t, needing members k = some t → 1 ≤ k ∧
      (t.Works works ↔ k ≤ howMany (members.map (Term.Works works))) ∧
      t.parts = (members.map Term.parts).flatten ∧ ((∀ a ∈ members, a.Sound) → t.Sound) := by
  unfold needing
  split_ifs with h0
  · simp [h0]
  · split
    · next t =>
      refine ⟨by simp, fun t' e => ?_⟩
      obtain rfl := Option.some.inj e
      have : k = 1 := by simp at hk; omega
      subst this
      refine ⟨le_rfl, ?_, by simp, fun h => h _ (by simp)⟩
      by_cases ht : t.Works works <;> simp [howMany_cons, ht]
    · split_ifs with h1 h2
      · refine ⟨by simp, fun t e => ?_⟩
        obtain rfl := Option.some.inj e
        subst h1
        refine ⟨le_rfl, ?_, by rw [Term.parts, opened_parts], fun h =>
          Term.sound_group.2 ⟨by simp, opened_sound h⟩⟩
        rw [parallel_works rfl, opened_parallel, one_le_howMany]
      · refine ⟨by simp, fun t e => ?_⟩
        obtain rfl := Option.some.inj e
        subst h2
        refine ⟨by omega, ?_, by rw [Term.parts, opened_parts], fun h =>
          Term.sound_group.2 ⟨by simp, opened_sound h⟩⟩
        rw [series_works rfl, opened_series, length_le_howMany]
      · refine ⟨by simp, fun t e => ?_⟩
        obtain rfl := Option.some.inj e
        refine ⟨by omega, by rw [Term.works_group, Kind.need], by rw [Term.parts], fun h =>
          Term.sound_group.2 ⟨?_, h⟩⟩
        rintro k' e
        obtain rfl := Kind.koon.inj e
        omega

theorem fold_group (kind : Kind) (members : List (Term P)) :
    (Term.group kind members).fold perfect =
      needing (members.map (Term.fold perfect)).reduceOption (match kind with
        | .series => (members.map (Term.fold perfect)).reduceOption.length
        | .parallel =>
          if members.length - (members.map (Term.fold perfect)).reduceOption.length = 0 then 1 else 0
        | .koon k => k - (members.length - (members.map (Term.fold perfect)).reduceOption.length)) := by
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
  | nil => simp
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

theorem fold_bound (kind : Kind) (members : List (Term P))
    (h : ∀ k, kind = .koon k → 1 ≤ k ∧ k ≤ members.length) :
    (match kind with
      | .series => (members.map (Term.fold perfect)).reduceOption.length
      | .parallel =>
        if members.length - (members.map (Term.fold perfect)).reduceOption.length = 0 then 1 else 0
      | .koon k => k - (members.length - (members.map (Term.fold perfect)).reduceOption.length)) ≤
      (members.map (Term.fold perfect)).reduceOption.length ∨
    (match kind with
      | .series => (members.map (Term.fold perfect)).reduceOption.length
      | .parallel =>
        if members.length - (members.map (Term.fold perfect)).reduceOption.length = 0 then 1 else 0
      | .koon k => k - (members.length - (members.map (Term.fold perfect)).reduceOption.length)) ≤
      1 := by
  rcases kind with _ | _ | k
  · exact .inl le_rfl
  · refine .inr ?_
    dsimp only
    split_ifs <;> omega
  · have := h k rfl
    exact .inl (by dsimp only; omega)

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
    have hc := howMany_le ((members.map (Term.fold perfect)).reduceOption.map (Term.Works works))
    rw [List.length_map] at hc
    obtain ⟨h1, h2⟩ := needing_right (works := works) (fold_bound (perfect := perfect) kind members ht.1)
    rw [fold_group, Term.works_group, count]
    split
    · next e =>
      have := h1 e
      rcases kind with _ | _ | k <;> simp only [Kind.need] at this ⊢
      · omega
      · split_ifs at this
        omega
      · omega
    · next t' e =>
      obtain ⟨h3, h4, -⟩ := h2 t' e
      rw [h4]
      rcases kind with _ | _ | k <;> simp only [Kind.need] at h3 ⊢
      · omega
      · split_ifs at h3 ⊢
        omega
      · omega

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
    -- (Only what a group is made of is needed here, so `k` may be anything.)
    have made : t'.parts = ((members.map (Term.fold perfect)).reduceOption.map Term.parts).flatten ∧
        ((∀ k, kind = .koon k → 1 ≤ k ∧ k ≤ members.length) →
          (∀ a ∈ (members.map (Term.fold perfect)).reduceOption, a.Sound) → t'.Sound) := by
      constructor
      · unfold needing at h
        split_ifs at h with h0
        split at h
        · obtain rfl := Option.some.inj h
          simp_all
        · split_ifs at h <;> obtain rfl := Option.some.inj h
          · rw [Term.parts, opened_parts]
          · rw [Term.parts, opened_parts]
          · rw [Term.parts]
      · intro hk
        exact ((needing_right (works := fun _ => True)
          (fold_bound (perfect := perfect) kind members hk)).2 t' h).2.2.2
    refine ⟨by rw [made.1, Term.parts]; exact sub, ?_, fun hs => ?_⟩
    · intro i hi
      rw [made.1] at hi
      simp only [List.mem_flatten, List.mem_map, exists_exists_and_eq_and] at hi
      obtain ⟨t, ht, hi⟩ := hi
      obtain ⟨u, hu, e⟩ := mem t ht
      exact (ih u hu e).2.1 i hi
    · rw [Term.sound_group] at hs
      refine made.2 hs.1 fun t ht => ?_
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
    -- What the last step adds: a slot, and perhaps a step.
    obtain ⟨more, last, e, hlast, hmore⟩ : ∃ more last,
        foldOne perfect (kept, slot) step = (kept ++ more, slot ++ [last]) ∧
        last < (kept ++ more).length + 2 ∧
        Folded perfect (kept ++ more, slot ++ [last]) steps.length step.1 step.2.1 step.2.2 ∨
        ¬ (step.2.1 < steps.length + 2 ∧ step.2.2 < steps.length + 2) ∧ False := by
      sorry
    sorry

end Steps

end Repyability
