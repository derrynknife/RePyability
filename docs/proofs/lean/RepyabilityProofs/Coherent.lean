import RepyabilityProofs.MethodProof

/-!
# One part more never does harm

A diagram that works goes on working when one part more does. What holds of the system then holds
of every step of its decision diagram.
-/

namespace Repyability

section Events

variable {P : Type*}

/-- An event that goes on happening when more parts work. -/
def Coherent (E : (P → Prop) → Prop) : Prop :=
  ∀ works works', (∀ i, works i → works' i) → E works → E works'

/-- Two events that are one: what holds of the one holds of the other. -/
theorem Coherent.congr {E F : (P → Prop) → Prop} (h : Coherent E) (e : ∀ works, F works ↔ E works) :
    Coherent F := fun w w' hw hF => (e w').2 (h w w' hw ((e w).1 hF))

end Events

section Diagrams

variable {V P : Type*} {D : Diagram V P}

theorem Diagram.Reached.more {works works' : P → Prop} (h : ∀ i, works i → works' i) {u : Source V}
    (hu : D.Reached works u) : D.Reached works' u := by
  induction hu with
  | input => exact .input
  | vertex v some hv hs hk _ ih => exact .vertex v some (h _ hv) hs hk ih

/-- **A diagram is coherent.** -/
theorem Diagram.works_coherent (D : Diagram V P) : Coherent D.Works := by
  rintro w w' h ⟨some, hs, hk, hr⟩
  exact ⟨some, hs, hk, fun u hu => (hr u hu).more h⟩

/-- Whether a diagram works depends on its own parts alone. -/
theorem Diagram.works_dependsOn [DecidableEq V] [DecidableEq P] (hD : D.Valid) :
    DependsOn D.Works D.parts := by
  have key : ∀ w w' : P → Prop, (∀ i ∈ D.parts, (w i ↔ w' i)) → ∀ u, D.Reached w u →
      (∀ v, u = .vertex v → v ∈ D.vertices) → D.Reached w' u := by
    intro w w' h u hu
    induction hu with
    | input => exact fun _ => .input
    | vertex v some hv hs hk _ ih =>
      intro hin
      have hvD := hin v rfl
      refine .vertex v some ((h _ (Finset.mem_image_of_mem _ hvD)).1 hv) hs hk fun u hu =>
        ih u hu fun x e => ?_
      exact hD.closed (.vertex v) (by simpa using hvD) x (e ▸ hs hu)
  have one : ∀ w w' : P → Prop, (∀ i ∈ D.parts, (w i ↔ w' i)) → D.Works w → D.Works w' := by
    rintro w w' h ⟨some, hs, hk, hr⟩
    exact ⟨some, hs, hk, fun u hu => key w w' h u (hr u hu) fun x e =>
      hD.closed .output (by simp) x (e ▸ hs hu)⟩
  exact fun w w' h => ⟨one w w' h, one w' w fun i hi => (h i hi).symm⟩

end Diagrams

section Terms

variable {P : Type*}

theorem howMany_more {X : Type*} {l : List X} {f g : X → Prop} (h : ∀ t ∈ l, f t → g t) :
    howMany (l.map f) ≤ howMany (l.map g) := by
  classical
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    simp only [List.map_cons, howMany_cons]
    have := ih h.2
    by_cases hf : f a
    · simp only [hf, h.1 hf, ite_true]; omega
    · simp only [hf, ite_false]; omega

theorem Term.works_coherent (t : Term P) : Coherent t.Works := by
  intro w w' h
  induction t using Term.induct with
  | part i => simpa [Term.works_part] using h i
  | group kind members ih =>
    dsimp only
    rw [Term.works_group, Term.works_group]
    exact fun hk => hk.trans (howMany_more ih)

/-- A group that is asked for one member or more, and no more than it has. -/
theorem Term.need_bounds {kind : Kind} {members : List (Term P)}
    (h : (Term.group kind members).Sound) :
    1 ≤ kind.need members.length ∧ kind.need members.length ≤ members.length := by
  have h := (Term.sound_group.1 h).1
  have h0 : 1 ≤ members.length := List.length_pos_iff.2 h.1
  rcases kind with _ | _ | k
  · exact ⟨h0, le_rfl⟩
  · exact ⟨le_rfl, h0⟩
  · exact h.2 k rfl

/-- A term works when all of its parts do. -/
theorem Term.all_work {works : P → Prop} {t : Term P} (ht : t.Sound)
    (h : ∀ i ∈ t.parts, works i) : t.Works works := by
  induction t using Term.induct with
  | part i => exact Term.works_part.2 (h i (by simp [Term.parts]))
  | group kind members ih =>
    rw [Term.works_group]
    refine (Term.need_bounds ht).2.trans (length_le_howMany.2 fun t hm => ?_)
    exact ih t hm ((Term.sound_group.1 ht).2 t hm) fun i hi =>
      h i (Term.mem_parts_group.2 ⟨t, hm, hi⟩)

/-- A term fails when none of its parts works. -/
theorem Term.none_work {works : P → Prop} {t : Term P} (ht : t.Sound)
    (h : ∀ i ∈ t.parts, ¬ works i) : ¬ t.Works works := by
  induction t using Term.induct with
  | part i => exact fun hw => h i (by simp [Term.parts]) (Term.works_part.1 hw)
  | group kind members ih =>
    rw [Term.works_group]
    intro hk
    obtain ⟨t, hm, hw⟩ := one_le_howMany.1 ((Term.need_bounds ht).1.trans hk)
    exact ih t hm ((Term.sound_group.1 ht).2 t hm)
      (fun i hi => h i (Term.mem_parts_group.2 ⟨t, hm, hi⟩)) hw

/-- A term has a part. -/
theorem Term.parts_ne_nil {t : Term P} (ht : t.Sound) : t.parts ≠ [] := fun e =>
  Term.none_work (works := fun _ => True) ht (by simp [e]) (Term.all_work ht (by simp [e]))

end Terms

/-! ### The steps of a decision diagram -/

section Steps

variable {X : Type*} [DecidableEq X]

/-- No route from this slot meets a term twice, and `used` are the terms that the routes meet. -/
inductive Ordered (steps : List (X × ℕ × ℕ)) : ℕ → Finset X → Prop
  | fail : Ordered steps 0 ∅
  | work : Ordered steps 1 ∅
  | step (i : ℕ) (x : X) (active inactive : ℕ) (used used' : Finset X) :
      steps[i]? = some (x, active, inactive) → active < i + 2 → inactive < i + 2 →
      Ordered steps active used → Ordered steps inactive used' → x ∉ used → x ∉ used' →
      Ordered steps (i + 2) (insert x (used ∪ used'))

theorem Ordered.dependsOn {steps : List (X × ℕ × ℕ)} {slot : ℕ} {used : Finset X}
    (h : Ordered steps slot used) : DependsOn (DecidesAt steps slot) used := by
  induction h with
  | fail => exact fun _ _ _ => iff_of_false (decidesAt_zero _ _) (decidesAt_zero _ _)
  | work => exact fun _ _ _ => iff_of_true (decidesAt_one _ _) (decidesAt_one _ _)
  | step i x a b used used' h ha hb _ _ _ _ iha ihb =>
    intro w w' hw
    rw [decidesAt_step h ha hb, decidesAt_step h ha hb, hw x (by simp),
      iha w w' fun y hy => hw y (by simp [hy]), ihb w w' fun y hy => hw y (by simp [hy])]

/-- **A step of a coherent system is coherent**: so are both of its branches, and what works with
its term failed works with it working. -/
theorem coherent_branches {E A B : (X → Prop) → Prop} {x : X} {U U' : Finset X} (hE : Coherent E)
    (step : ∀ works, E works ↔ (works x ∧ A works) ∨ (¬ works x ∧ B works))
    (hA : DependsOn A U) (hB : DependsOn B U') (hx : x ∉ U) (hx' : x ∉ U') :
    Coherent A ∧ Coherent B ∧ ∀ works, B works → A works := by
  have eA : ∀ w, A w ↔ E (given x True w) := fun w => by
    rw [step, hA.given_iff hx]
    simp [given]
  have eB : ∀ w, B w ↔ E (given x False w) := fun w => by
    rw [step, hB.given_iff hx']
    simp [given]
  refine ⟨fun w w' h => ?_, fun w w' h => ?_, fun w => ?_⟩
  · rw [eA, eA]
    refine hE _ _ fun i => ?_
    by_cases e : i = x <;> simp [given, e]
    exact h i
  · rw [eB, eB]
    refine hE _ _ fun i => ?_
    by_cases e : i = x <;> simp [given, e]
    exact h i
  · rw [eA, eB]
    refine hE _ _ fun i => ?_
    by_cases e : i = x <;> simp [given, e]

/-- What holds of the two ends, and of a step once it holds of its branches, holds of every slot
of a coherent system's decision diagram. -/
theorem Ordered.coherent_induct {steps : List (X × ℕ × ℕ)} {C : ℕ → Prop} (fail : C 0) (work : C 1)
    (step : ∀ (i : ℕ) (x : X) (a b : ℕ) (used used' : Finset X), steps[i]? = some (x, a, b) →
      a < i + 2 → b < i + 2 → DependsOn (DecidesAt steps a) used →
      DependsOn (DecidesAt steps b) used' → x ∉ used → x ∉ used' →
      (∀ works, DecidesAt steps b works → DecidesAt steps a works) →
      Coherent (DecidesAt steps a) → Coherent (DecidesAt steps b) → C a → C b → C (i + 2))
    {slot : ℕ} {used : Finset X} (h : Ordered steps slot used)
    (hc : Coherent (DecidesAt steps slot)) : C slot := by
  induction h with
  | fail => exact fail
  | work => exact work
  | step i x a b used used' h ha hb oa ob hx hx' iha ihb =>
    obtain ⟨c1, c2, c3⟩ := coherent_branches hc (decidesAt_step h ha hb) oa.dependsOn ob.dependsOn
      hx hx'
    exact step i x a b used used' h ha hb oa.dependsOn ob.dependsOn hx hx' c3 c1 c2 (iha c1)
      (ihb c2)

end Steps

section Realise

variable {P : Type*} [DecidableEq P]

/-- Terms that share no part can work and fail in any combination: the parts of the terms in it
work, and no others. -/
def partsWorking (terms : Finset (Term P)) (works : Term P → Prop) (i : P) : Prop :=
  ∃ t ∈ terms, works t ∧ i ∈ t.parts

omit [DecidableEq P] in
theorem works_partsWorking {terms : Finset (Term P)} (ht : Distinct terms) {works : Term P → Prop}
    {t : Term P} (h : t ∈ terms) : t.Works (partsWorking terms works) ↔ works t := by
  constructor
  · intro hw
    by_contra hn
    refine Term.none_work (ht.sound t h) (fun i hi => ?_) hw
    rintro ⟨t', h', hw', hi'⟩
    rcases ht.apart t h t' h' with rfl | e
    · exact hn hw'
    · exact e i hi hi'
  · exact fun hw => Term.all_work (ht.sound t h) fun i hi => ⟨t, h, hw, hi⟩

omit [DecidableEq P] in
/-- If a system of terms that share no part is coherent in its parts, it is in its terms. -/
theorem coherent_of_parts {terms : Finset (Term P)} (ht : Distinct terms)
    {E : (Term P → Prop) → Prop} (hE : DependsOn E terms)
    (h : Coherent fun works : P → Prop => E fun t => t.Works works) : Coherent E := by
  intro w w' hw
  have e : ∀ w : Term P → Prop, E w ↔ E fun t => t.Works (partsWorking terms w) := fun w =>
    hE _ _ fun t h => (works_partsWorking ht h).symm
  rw [e w, e w']
  exact h _ _ fun i ⟨t, h, hwt, hi⟩ => ⟨t, h, hw t hwt, hi⟩

/-- A route that meets no part twice meets no term twice. -/
theorem OnceOnly.ordered {steps : List (Term P × ℕ × ℕ)} {slot : ℕ} {used : Finset P}
    (h : OnceOnly steps slot used) :
    ∃ terms : Finset (Term P), Ordered steps slot terms ∧ terms ⊆ (steps.map (·.1)).toFinset ∧
      ∀ t ∈ terms, ∀ i ∈ t.parts, i ∈ used := by
  induction h with
  | fail => exact ⟨∅, .fail, by simp, by simp⟩
  | work => exact ⟨∅, .work, by simp, by simp⟩
  | step i t a b used used' h ha hb _ _ hs _ apart iha ihb =>
    obtain ⟨U, o, s, m⟩ := iha
    obtain ⟨U', o', s', m'⟩ := ihb
    obtain ⟨j, hj⟩ := List.exists_mem_of_ne_nil _ (Term.parts_ne_nil hs)
    have hmem : t ∈ (steps.map (·.1)).toFinset := by
      simpa using ⟨a, b, List.mem_of_getElem? h⟩
    refine ⟨_, .step i t a b U U' h ha hb o o' (fun hU => (apart j hj).1 (m t hU j hj))
      (fun hU => (apart j hj).2 (m' t hU j hj)), ?_, ?_⟩
    · exact Finset.insert_subset hmem (Finset.union_subset s s')
    · intro t' ht' i hi
      rcases Finset.mem_insert.1 ht' with rfl | ht'
      · exact Finset.mem_union_left _ (by simpa using hi)
      · refine Finset.mem_union_right _ ?_
        rcases Finset.mem_union.1 ht' with ht' | ht'
        · exact Finset.mem_union_left _ (m t' ht' i hi)
        · exact Finset.mem_union_right _ (m' t' ht' i hi)

end Realise

end Repyability
