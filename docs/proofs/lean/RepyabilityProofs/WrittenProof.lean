import RepyabilityProofs.UnionsProof

/-!
# The diagram with its causes written out

`written_works`: it works when the diagram does with the parts that no cause that fired has struck.
`written_out_eq`: whatever groups are written out, and the others conditioned on where they are
owned, the diagram is worth what is meant.
-/

namespace Repyability

section Diagrams

variable {V P C : Type*} [DecidableEq V] {D : Diagram V P} {strikes : P → List C}

omit [DecidableEq V] in
theorem tail_injective : Function.Injective (D.tail strikes) := by
  rintro (_ | u) (_ | v) h
  · rfl
  · simp [Diagram.tail] at h
  · simp [Diagram.tail] at h
  · simp only [Diagram.tail, Source.vertex.injEq, Prod.mk.injEq] at h
    rw [h.1]

theorem mem_written {v : V} {j : ℕ} : (v, j) ∈ (D.written strikes).vertices ↔
    v ∈ D.vertices ∧ j ≤ (strikes (D.part v)).length := by
  simp only [Diagram.written, Finset.mem_biUnion, Finset.mem_image, Finset.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨v', hv, j', hj, rfl, rfl⟩
    exact ⟨hv, by omega⟩
  · rintro ⟨hv, hj⟩
    exact ⟨v, hv, j, by omega, rfl, rfl⟩

theorem written_valid (hD : D.Valid) : (D.written strikes).Valid where
  closed := by
    have key : ∀ w ∈ D.targets, ∀ x : V × ℕ,
        .vertex x ∈ (D.pred w).image (D.tail strikes) → x ∈ (D.written strikes).vertices := by
      intro w hw x hx
      obtain ⟨_ | u, hu, e⟩ := Finset.mem_image.1 hx
      · simp [Diagram.tail] at e
      · simp only [Diagram.tail, Source.vertex.injEq] at e
        subst e
        exact mem_written.2 ⟨hD.closed w hw u hu, le_rfl⟩
    rintro (_ | ⟨v, _ | j⟩) hw x hx
    · exact key .output (by simp) x hx
    · exact key (.vertex v) (by simpa using (mem_written.1 (by simpa using hw)).1) x hx
    · have h := mem_written.1 (Diagram.vertex_mem_targets.1 hw)
      have hx : (Source.vertex x) ∈ ({.vertex (v, j)} : Finset (Source (V × ℕ))) := hx
      simp only [Finset.mem_singleton, Source.vertex.injEq] at hx
      subst hx
      exact mem_written.2 ⟨h.1, by omega⟩
  one_le_k := by
    rintro (_ | ⟨v, _ | j⟩) hw
    · exact hD.one_le_k .output (by simp)
    · exact hD.one_le_k (.vertex v) (by simpa using (mem_written.1 (by simpa using hw)).1)
    · exact le_rfl
  k_le := by
    rintro (_ | ⟨v, _ | j⟩) hw
    · exact (hD.k_le .output (by simp)).trans_eq
        (Finset.card_image_of_injective _ tail_injective).symm
    · exact (hD.k_le (.vertex v) (by simpa using (mem_written.1 (by simpa using hw)).1)).trans_eq
        (Finset.card_image_of_injective _ tail_injective).symm
    · exact (Finset.card_singleton _).ge
  feeds := by
    rintro ⟨v, j⟩ hvj
    obtain ⟨hv, hj⟩ := mem_written.1 hvj
    rcases hj.lt_or_eq with hj | rfl
    · exact ⟨.vertex (v, j + 1), by simpa using mem_written.2 ⟨hv, hj⟩, Finset.mem_singleton_self _⟩
    · obtain ⟨_ | w, hw, h⟩ := hD.feeds v hv
      · exact ⟨.output, by simp, Finset.mem_image.2 ⟨_, h, rfl⟩⟩
      · refine ⟨.vertex (w, 0), ?_, Finset.mem_image.2 ⟨_, h, rfl⟩⟩
        simpa using mem_written.2 ⟨by simpa using hw, Nat.zero_le _⟩
  acyclic := by
    obtain ⟨rank, hr⟩ := hD.acyclic
    let N := (D.vertices.sup fun v => (strikes (D.part v)).length) + 1
    refine ⟨fun x => rank x.1 * N + x.2, ?_⟩
    rintro ⟨v, _ | j⟩ hv x hx
    · obtain ⟨_ | u, hu, e⟩ := Finset.mem_image.1 hx
      · simp [Diagram.tail] at e
      · simp only [Diagram.tail, Source.vertex.injEq] at e
        subst e
        have hvD := (mem_written.1 hv).1
        have huD := hD.closed (.vertex v) (by simpa using hvD) u hu
        have h1 : (strikes (D.part u)).length < N := Nat.lt_succ_of_le
          (Finset.le_sup (f := fun v => (strikes (D.part v)).length) huD)
        have h2 : (rank u + 1) * N ≤ rank v * N := Nat.mul_le_mul_right _ (hr v hvD u hu)
        dsimp only
        rw [Nat.add_mul, Nat.one_mul] at h2
        omega
    · have hx : (Source.vertex x) ∈ ({.vertex (v, j)} : Finset (Source (V × ℕ))) := hx
      simp only [Finset.mem_singleton, Source.vertex.injEq] at hx
      subst hx
      simp

/-- **The diagram with causes written out** works when the diagram itself does, with the parts that
work and that no cause that fired has struck. -/
theorem written_works (hD : D.Valid) (works : P ⊕ C → Prop) :
    (D.written strikes).Works works ↔ D.Works (afterCauses strikes works) := by
  classical
  -- A place is reached if its part works, enough before it is reached, and no cause so far fired.
  let R : Source (V × ℕ) → Prop := fun
    | .input => True
    | .vertex (v, j) => (works (.inl (D.part v)) ∧
        D.k (.vertex v) ≤ D.among (D.Reached (afterCauses strikes works)) (.vertex v)) ∧
        ∀ c ∈ (strikes (D.part v)).take j, works (.inr c)
  have tail : ∀ u, R (D.tail strikes u) ↔ D.Reached (afterCauses strikes works) u := by
    rintro (_ | u)
    · exact iff_of_true trivial .input
    · rw [Diagram.reached_vertex]
      simp only [R, Diagram.tail, List.take_length, afterCauses]
      tauto
  have count : ∀ S : Finset (Source V), ((S.image (D.tail strikes)).filter R).card =
      (S.filter (D.Reached (afterCauses strikes works))).card := by
    intro S
    rw [Finset.filter_image, Finset.card_image_of_injective _ tail_injective]
    congr 1
    exact Finset.filter_congr fun u _ => tail u
  rw [← Diagram.works_unique (written_valid hD) (R := R) trivial]
  · rw [Diagram.works_iff]
    change D.k .output ≤ (((D.pred .output).image (D.tail strikes)).filter R).card ↔ _
    rw [count]
    rfl
  · rintro ⟨v, _ | j⟩ hv
    · change _ ↔ works (.inl (D.part v)) ∧
        D.k (.vertex v) ≤ (((D.pred (.vertex v)).image (D.tail strikes)).filter R).card
      rw [count]
      simp only [R, List.take_zero, List.not_mem_nil, false_implies, implies_true, and_true]
      rfl
    · obtain ⟨-, hj⟩ := mem_written.1 hv
      have e : (strikes (D.part v))[j]? = some (strikes (D.part v))[j] := List.getElem?_eq_getElem hj
      have part : (D.written strikes).part (v, j + 1) = .inr (strikes (D.part v))[j] := by
        simp only [Diagram.written, e]
      have one : 1 ≤ ((({.vertex (v, j)} : Finset (Source (V × ℕ)))).filter R).card ↔
          R (.vertex (v, j)) := by
        rw [Finset.filter_singleton]
        split_ifs with h <;> simp [h]
      change _ ↔ works ((D.written strikes).part (v, j + 1)) ∧
        1 ≤ ((({.vertex (v, j)} : Finset (Source (V × ℕ)))).filter R).card
      rw [one, part]
      simp only [R, List.take_succ_eq_append_getElem hj, List.mem_append, List.mem_singleton]
      constructor
      · rintro ⟨h, h'⟩
        exact ⟨h' _ (.inr rfl), h, fun c hc => h' c (.inl hc)⟩
      · rintro ⟨h, h', h''⟩
        refine ⟨h', fun c hc => ?_⟩
        rcases hc with hc | rfl
        · exact h'' c hc
        · exact h

end Diagrams

/-! ### What it is worth -/

section Chances

variable {P K : Type*} [DecidableEq P] [CommSemiring K] {U : Finset P} {p q : P → K}
  {gs gs' : List (SharedCause P K)}

/-- The order of the groups does not matter. -/
theorem chanceWith_perm (h : gs.Perm gs') : ∀ E : (P → Prop) → Prop,
    chanceWith U p q gs E = chanceWith U p q gs' E := by
  induction h with
  | nil => exact fun _ => rfl
  | cons g _ ih =>
    intro E
    rw [chanceWith_cons, chanceWith_cons]
    congr 1
    exact List.map_congr_left fun o _ => by rw [ih]
  | swap g g' l =>
    intro E
    simp only [chanceWith_cons, ← sum_mul_left]
    rw [sum_swap]
    congr 1
    refine List.map_congr_left fun o _ => ?_
    congr 1
    refine List.map_congr_left fun o' _ => ?_
    simp only [struck_struck, Finset.union_comm o'.2]
    ring
  | trans _ _ ih ih' => exact fun E => (ih E).trans (ih' E)

theorem fired_sum {A : Type*} (cs : List (Cause P K)) (l : List A) (x : A → K)
    (f : A → Finset P → K) :
    fired cs (fun S => (l.map fun a => x a * f a S).sum) =
      (l.map fun a => x a * fired cs (f a)).sum := by
  induction l with
  | nil => simp [fired_zero]
  | cons a l ih => simp only [List.map_cons, List.sum_cons, fired_linear, ih]

/-- The groups whose causes do between them what the groups do can be taken as those causes. -/
theorem chanceWith_fired {rest : List (SharedCause P K)} {of : SharedCause P K → List (Cause P K)}
    (h : ∀ g ∈ gs, g.Means (of g)) : ∀ E : (P → Prop) → Prop,
      chanceWith U p q (gs ++ rest) E =
        fired (gs.flatMap of) fun S => chanceWith U p q rest fun works => E (struck S works) := by
  induction gs with
  | nil => intro E; simp [fired, struck_empty]
  | cons g gs ih =>
    intro E
    have ih := ih fun g' h' => h g' (by simp [h'])
    rw [List.cons_append, chanceWith_cons, List.flatMap_cons, fired_append,
      h g (by simp) fun S => chanceWith U p q (gs ++ rest) fun works => E (struck S works)]
    simp only [ih, struck_struck]

variable {C : Type*} [DecidableEq C]

theorem total_left (P' Q' : P ⊕ C → K) (U : Finset P) : ∀ E : (P → Prop) → Prop,
    total (U.map .inl) P' Q' (fun works => E fun i => works (.inl i)) =
      total U (fun i => P' (.inl i)) (fun i => Q' (.inl i)) E := by
  classical
  induction U using Finset.induction_on with
  | empty => intro E; simp only [Finset.map_empty, total_empty]
  | insert a U ha ih =>
    intro E
    have ha' : (Sum.inl a : P ⊕ C) ∉ U.map .inl := by simpa using ha
    have e : ∀ on (works : P ⊕ C → Prop), (fun i => given (.inl a) on works (.inl i)) =
        given a on fun i => works (.inl i) := by
      intro on works
      funext i
      simp [given]
    rw [Finset.map_insert, total_insert ha, ← ih, ← ih]
    exact (total_insert ha' _).trans (by simp only [e])

/-- The parts and the causes, each of which fires or does not: what the causes do between them, and
the parts that they leave. -/
theorem total_causes {causes : C → Cause P K} {cs : List C} (hn : cs.Nodup) :
    ∀ E : (P → Prop) → Prop,
      total (U.map .inl ∪ cs.toFinset.map .inr) (Sum.elim p fun c => (causes c).holds)
          (Sum.elim q fun c => (causes c).fires)
          (fun works => E (afterCauses (strikers causes cs) works)) =
        fired (cs.map causes) fun S => total U p q fun works => E (struck S works) := by
  induction cs with
  | nil =>
    intro E
    have e : ∀ works : P ⊕ C → Prop, afterCauses (strikers causes []) works =
        fun i => works (.inl i) := by
      intro works
      funext i
      simp [afterCauses, strikers]
    simp only [e, List.toFinset_nil, Finset.map_empty, Finset.union_empty, List.map_nil, fired,
      struck_empty]
    exact total_left _ _ U E
  | cons c cs ih =>
    intro E
    obtain ⟨hc, hn⟩ := List.nodup_cons.1 hn
    have ih := ih hn
    have hc' : (Sum.inr c : P ⊕ C) ∉ U.map .inl ∪ cs.toFinset.map .inr := by simpa using hc
    have e : U.map .inl ∪ (c :: cs).toFinset.map .inr =
        insert (Sum.inr c : P ⊕ C) (U.map .inl ∪ cs.toFinset.map .inr) := by
      ext x
      simp only [Finset.mem_union, Finset.mem_map, List.mem_toFinset, List.mem_cons, Finset.mem_insert]
      constructor
      · rintro (h | ⟨c', rfl | h, rfl⟩)
        · exact .inr (.inl h)
        · exact .inl rfl
        · exact .inr (.inr ⟨c', h, rfl⟩)
      · rintro (rfl | h | ⟨c', h, rfl⟩)
        · exact .inr ⟨c, .inl rfl, rfl⟩
        · exact .inl h
        · exact .inr ⟨c', .inr h, rfl⟩
    -- One that has not fired changes nothing; one that has strikes what it strikes.
    have holds : ∀ works : P ⊕ C → Prop,
        afterCauses (strikers causes (c :: cs))
          (given (.inr c) True works) =
          afterCauses (strikers causes cs) works := by
      intro works
      funext i
      simp only [afterCauses, strikers, given, List.mem_filter, List.mem_cons, eq_iff_iff, Sum.inr.injEq,
        reduceCtorEq, ite_false, decide_eq_true_eq]
      refine and_congr_right fun _ => ⟨fun h c' hc'' => ?_, fun h c' hc'' => ?_⟩
      · have := h c' ⟨.inr hc''.1, hc''.2⟩
        rwa [ite_eq_right (fun e : c' = c => hc (e ▸ hc''.1))] at this
      · split_ifs with e
        exact h c' ⟨hc''.1.resolve_left e, hc''.2⟩
    have fires : ∀ works : P ⊕ C → Prop,
        afterCauses (strikers causes (c :: cs))
          (given (.inr c) False works) = struck (causes c).strikes
            (afterCauses (strikers causes cs) works) := by
      intro works
      funext i
      simp only [afterCauses, strikers, struck, given, List.mem_filter, List.mem_cons, eq_iff_iff,
        Sum.inr.injEq, reduceCtorEq, ite_false, decide_eq_true_eq, and_assoc]
      refine and_congr_right fun _ => ⟨fun h => ⟨fun c' hc'' => ?_, fun hi => ?_⟩,
        fun h c' hc'' => ?_⟩
      · have := h c' ⟨.inr hc''.1, hc''.2⟩
        rwa [ite_eq_right (fun e : c' = c => hc (e ▸ hc''.1))] at this
      · simpa using h c ⟨.inl rfl, hi⟩
      · have ne : c' ≠ c := fun e => h.2 (e ▸ hc''.2)
        rw [ite_eq_right ne]
        exact h.1 c' ⟨hc''.1.resolve_left ne, hc''.2⟩
    rw [e, total_insert hc']
    simp only [holds, fires, Sum.elim_inr, List.map_cons, fired]
    rw [ih, ih fun works => E (struck (causes c).strikes works), add_comm]
    simp only [struck_struck]

omit [CommSemiring K] [DecidableEq P] [DecidableEq C] in
theorem afterCauses_struck (strikes : P → List C) (S : Finset P) (works : P ⊕ C → Prop) :
    afterCauses strikes (struck (S.map .inl) works) = struck S (afterCauses strikes works) := by
  funext i
  simp only [afterCauses, struck, eq_iff_iff]
  simp
  tauto

/-- The same with the other groups conditioned on. -/
theorem chanceWith_causes {causes : C → Cause P K} {cs : List C} (hn : cs.Nodup) :
    ∀ E : (P → Prop) → Prop,
      chanceWith (U.map .inl ∪ cs.toFinset.map .inr) (Sum.elim p fun c => (causes c).holds)
          (Sum.elim q fun c => (causes c).fires) (gs.map SharedCause.lift)
          (fun works => E (afterCauses (strikers causes cs) works)) =
        fired (cs.map causes) fun S => chanceWith U p q gs fun works => E (struck S works) := by
  induction gs with
  | nil => intro E; simpa using total_causes hn E
  | cons g gs ih =>
    intro E
    rw [List.map_cons, chanceWith_cons]
    simp only [chanceWith_cons, SharedCause.lift, List.map_map, Function.comp_def,
      afterCauses_struck]
    rw [fired_sum]
    congr 1
    refine List.map_congr_left fun o _ => ?_
    rw [ih fun works => E (struck o.2 works)]
    simp only [struck_struck, Finset.union_comm o.2]

omit [DecidableEq P] [DecidableEq C] in
theorem SharedCause.Right.lift {g : SharedCause P K} (h : g.Right) :
    (g.lift : SharedCause (P ⊕ C) K).Right where
  members := by
    intro o ho
    obtain ⟨o', ho', rfl⟩ := List.mem_map.1 ho
    exact Finset.map_subset_map.2 (h.members o' ho')
  one := by simpa [SharedCause.lift, Function.comp_def] using h.one

end Chances

section Whole

variable {V P K C : Type*} [DecidableEq V] [DecidableEq P] [DecidableEq C] [CommSemiring K]

/-- The parts of the diagram with causes written out: its own and the causes. -/
theorem written_parts {D : Diagram V P} {causes : C → Cause P K} {cs : List C}
    (hc : ∀ c ∈ cs, (causes c).fires + (causes c).holds = 1 ∧
      ∃ i ∈ D.parts, i ∈ (causes c).strikes) :
    (D.written (strikers causes cs)).parts = D.parts.map .inl ∪ cs.toFinset.map .inr := by
  ext x
  simp only [Diagram.parts, Finset.mem_image, Finset.mem_union, Finset.mem_map, Prod.exists,
    mem_written, List.mem_toFinset]
  constructor
  · rintro ⟨v, _ | j, ⟨hv, hj⟩, rfl⟩
    · exact .inl ⟨D.part v, ⟨v, hv, rfl⟩, rfl⟩
    · refine .inr ⟨_, List.mem_of_mem_filter (List.getElem_mem hj), ?_⟩
      simp only [Diagram.written, List.getElem?_eq_getElem hj]
      rfl
  · rintro (⟨_, ⟨v, hv, rfl⟩, rfl⟩ | ⟨c, hcs', rfl⟩)
    · exact ⟨v, 0, ⟨hv, Nat.zero_le _⟩, rfl⟩
    · obtain ⟨-, i, hi, hs⟩ := hc c hcs'
      obtain ⟨v, hv, rfl⟩ := Finset.mem_image.1 hi
      have mem : c ∈ strikers causes cs (D.part v) :=
        List.mem_filter.2 ⟨hcs', by simpa using hs⟩
      obtain ⟨j, hj, e⟩ := List.getElem_of_mem mem
      refine ⟨v, j + 1, ⟨hv, hj⟩, ?_⟩
      simp only [Diagram.written, List.getElem?_eq_getElem hj, e]
      rfl

/-- What the causes that are written out, and the other groups, are worth together. -/
theorem written_chance {D : Diagram V P} {p q : P → K}
    {gs chosen rest : List (SharedCause P K)} (hgs : gs.Perm (chosen ++ rest))
    {causes : C → Cause P K} {of : SharedCause P K → List C} (hn : (chosen.flatMap of).Nodup)
    (hm : ∀ g ∈ chosen, g.Means ((of g).map causes))
    (hc : ∀ c ∈ chosen.flatMap of, (causes c).fires + (causes c).holds = 1 ∧
      ∃ i ∈ D.parts, i ∈ (causes c).strikes) (E : (P → Prop) → Prop) :
    chanceWith (D.written (strikers causes (chosen.flatMap of))).parts
        (Sum.elim p fun c => (causes c).holds) (Sum.elim q fun c => (causes c).fires)
        (rest.map SharedCause.lift)
        (fun works => E (afterCauses (strikers causes (chosen.flatMap of)) works)) =
      chanceWith D.parts p q gs E := by
  rw [written_parts hc, chanceWith_causes hn, chanceWith_perm hgs, chanceWith_fired hm,
    List.map_flatMap]

theorem written_sum {D : Diagram V P} {p q : P → K} (hpq : ∀ i ∈ D.parts, p i + q i = 1)
    {causes : C → Cause P K} {cs : List C}
    (hc : ∀ c ∈ cs, (causes c).fires + (causes c).holds = 1 ∧
      ∃ i ∈ D.parts, i ∈ (causes c).strikes) :
    ∀ i ∈ (D.written (strikers causes cs)).parts,
      Sum.elim p (fun c => (causes c).holds) i + Sum.elim q (fun c => (causes c).fires) i = 1 := by
  rw [written_parts hc]
  intro x hx
  rcases Finset.mem_union.1 hx with hx | hx
  · obtain ⟨i, hi, rfl⟩ := Finset.mem_map.1 hx
    exact hpq i hi
  · obtain ⟨c, hc', rfl⟩ := Finset.mem_map.1 hx
    exact (add_comm _ _).trans (hc c (List.mem_toFinset.1 hc')).1

omit [DecidableEq P] [DecidableEq C] in
theorem lift_right {rest : List (SharedCause P K)} (hg : ∀ g ∈ rest, g.Right) :
    ∀ g ∈ rest.map SharedCause.lift, (g : SharedCause (P ⊕ C) K).Right := by
  intro g h
  obtain ⟨g', h', rfl⟩ := List.mem_map.1 h
  exact (hg g' h').lift

/-- **Causes can be written out.** Take any groups (`chosen`) whose causes do between them what the
groups do, write those causes out as parts of their own after each place of a part that they strike,
and condition on the other groups where they are owned in that diagram: however it is decomposed, it
gives what conditioning on every combination of every group's outcomes does. -/
theorem written_out_eq {D : Diagram V P} (hD : D.Valid) {p q : P → K}
    (hpq : ∀ i ∈ D.parts, p i + q i = 1) {gs chosen rest : List (SharedCause P K)}
    (hgs : gs.Perm (chosen ++ rest)) (hg : ∀ g ∈ rest, g.Right) (causes : C → Cause P K)
    (of : SharedCause P K → List C) (hn : (chosen.flatMap of).Nodup)
    (hm : ∀ g ∈ chosen, g.Means ((of g).map causes))
    (hc : ∀ c ∈ chosen.flatMap of, (causes c).fires + (causes c).holds = 1 ∧
      ∃ i ∈ D.parts, i ∈ (causes c).strikes)
    {d : Decomposition (P ⊕ C)}
    (h : Decomposes (D.written (strikers causes (chosen.flatMap of))) d)
    {pivot : Finset (Finset (Term (P ⊕ C))) → Term (P ⊕ C)} (hp : Pivots pivot) :
    d.valuesWith pivot (rest.map SharedCause.lift) (Sum.elim p fun c => (causes c).holds)
        (Sum.elim q fun c => (causes c).fires) =
      (chanceWith D.parts p q gs D.Works, chanceWith D.parts p q gs fun works => ¬ D.Works works) := by
  rw [common_causes_eq (written_valid hD) h hp (written_sum hpq hc) (lift_right hg),
    chanceWith_congr (written_works hD),
    chanceWith_congr fun works => not_congr (written_works hD works),
    written_chance hgs hn hm hc D.Works, written_chance hgs hn hm hc fun works => ¬ D.Works works]

/-- So can they with the parts that always work folded out: no cause strikes one of those. -/
theorem fold_written_out_eq {D : Diagram V P} (hD : D.Valid) {p q : P → K}
    (hpq : ∀ i ∈ D.parts, p i + q i = 1) {gs chosen rest : List (SharedCause P K)}
    (hgs : gs.Perm (chosen ++ rest)) (hg : ∀ g ∈ rest, g.Right) (causes : C → Cause P K)
    (of : SharedCause P K → List C) (hn : (chosen.flatMap of).Nodup)
    (hm : ∀ g ∈ chosen, g.Means ((of g).map causes))
    (hc : ∀ c ∈ chosen.flatMap of, (causes c).fires + (causes c).holds = 1 ∧
      ∃ i ∈ D.parts, i ∈ (causes c).strikes)
    {d : Decomposition (P ⊕ C)}
    (h : Decomposes (D.written (strikers causes (chosen.flatMap of))) d)
    {pivot : Finset (Finset (Term (P ⊕ C))) → Term (P ⊕ C)} (hp : Pivots pivot)
    {perfect : Finset P} (none : ∀ c ∈ chosen.flatMap of, Disjoint (causes c).strikes perfect) :
    let works := fun w : P → Prop => D.Works fun i => i ∈ perfect ∨ w i
    (d.fold (perfect.map .inl)).valuesWith pivot (rest.map SharedCause.lift)
        (Sum.elim p fun c => (causes c).holds) (Sum.elim q fun c => (causes c).fires) =
      (chanceWith D.parts p q gs works, chanceWith D.parts p q gs fun w => ¬ works w) := by
  intro works
  have key : ∀ w : P ⊕ C → Prop,
      (D.written (strikers causes (chosen.flatMap of))).Works
          (fun x => x ∈ perfect.map .inl ∨ w x) ↔
        works (afterCauses (strikers causes (chosen.flatMap of)) w) := by
    intro w
    rw [written_works hD]
    refine iff_of_eq (congrArg D.Works (funext fun i => propext ?_))
    simp only [afterCauses, Finset.mem_map, Function.Embedding.inl_apply, Sum.inl.injEq,
      exists_eq_right, reduceCtorEq, and_false, exists_false, false_or]
    by_cases hi : i ∈ perfect
    · have : strikers causes (chosen.flatMap of) i = [] :=
        List.filter_eq_nil_iff.2 fun c hc' h' =>
          Finset.disjoint_left.1 (none c hc') (by simpa using h') hi
      simp [hi, this]
    · simp [hi]
  have e := fold_common_causes_eq (written_valid hD) h hp (perfect.map .inl)
    (written_sum (p := p) (q := q) hpq hc) (lift_right hg)
  dsimp only at e
  rw [e, chanceWith_congr key, chanceWith_congr fun w => not_congr (key w),
    written_chance hgs hn hm hc works, written_chance hgs hn hm hc fun w => ¬ works w]

end Whole

end Repyability
