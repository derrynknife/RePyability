import RepyabilityProofs.Method
import Mathlib.Basic.Real.Basic

/-!
# The method is right

What `decompose` gives works in the same combinations as the diagram, and its parts are met once.
-/

namespace Repyability

section Diagrams

variable {V X Y : Type*} [DecidableEq V]

/-! ### An order and path sets always exist -/

theorem exists_topological {D : Diagram V X} (hD : D.Valid) : ∃ order, D.Topological order := by
  obtain ⟨rank, hr⟩ := hD.acyclic
  let le := fun a b : V => decide (rank a ≤ rank b)
  let order := D.vertices.toList.mergeSort le
  have perm : order.Perm D.vertices.toList := List.mergeSort_perm _ _
  have sorted : order.Pairwise fun a b => le a b := by
    refine List.pairwise_mergeSort ?_ ?_ _
    · intro a b c h1 h2
      simp only [le, decide_eq_true_eq] at *
      omega
    · intro a b
      simp only [le, Bool.or_eq_true, decide_eq_true_eq]
      omega
  have mem : ∀ v, v ∈ order ↔ v ∈ D.vertices := fun v => by rw [perm.mem_iff]; simp
  refine ⟨order, perm.nodup_iff.2 D.vertices.nodup_toList, ?_, ?_, ?_⟩
  · ext v
    simp [mem]
  · intro before v later e u hu
    have hv : v ∈ D.vertices := (mem v).1 (by rw [e]; simp)
    have hlt := hr v hv u hu
    have hu' := (mem u).2 (hD.closed _ (by simpa using hv) u hu)
    rw [e, List.mem_append, List.mem_cons] at hu'
    rcases hu' with h | rfl | h
    · exact h
    · exact absurd hlt (lt_irrefl _)
    · rw [e, List.pairwise_append] at sorted
      have := (List.pairwise_cons.1 sorted.2.1).1 u h
      simp only [le, decide_eq_true_eq] at this
      omega
  · exact fun u hu => (mem u).2 (hD.closed .output (by simp) u hu)

theorem exists_pathSets {D : Diagram V X} (hD : D.Valid) :
    ∃ sets : Source V → Finset (Finset V), ∀ w ∈ D.targets, ∀ u ∈ D.pred w,
      PathSets D u (sets u) := by
  classical
  obtain ⟨rank, hr⟩ := hD.acyclic
  have key : ∀ n, ∀ v ∈ D.vertices, rank v < n → ∃ family, PathSets D (.vertex v) family := by
    intro n
    induction n with
    | zero => intro v _ h; omega
    | succ n ih =>
      intro v hv hn
      have h : ∀ u ∈ D.pred (.vertex v), ∃ family, PathSets D u family := by
        rintro (_ | u) hu
        · exact ⟨_, .input⟩
        · exact ih u (hD.closed _ (by simpa using hv) u hu)
            (by have := hr v hv u hu; omega)
      choose! sets hs using h
      exact ⟨_, .vertex v sets hs⟩
  have h : ∀ u : Source V, (∃ w ∈ D.targets, u ∈ D.pred w) → ∃ family, PathSets D u family := by
    rintro (_ | u) ⟨w, hw, hu⟩
    · exact ⟨_, .input⟩
    · exact key _ u (hD.closed w hw u hu) (Nat.lt_succ_self _)
  choose! sets hs using h
  exact ⟨sets, fun w hw u hu => hs u ⟨w, hw, hu⟩⟩

omit [DecidableEq V] in
/-- Whether a system works depends on what its vertices do. -/
theorem works_of_part {D : Diagram V X} {part : V → Y} {works : X → Prop} {works' : Y → Prop}
    (h : ∀ v, works (D.part v) ↔ works' (part v)) :
    ({ vertices := D.vertices, pred := D.pred, k := D.k, part := part } : Diagram V Y).Works works' ↔
      D.Works works := by
  have : ∀ u, ({ vertices := D.vertices, pred := D.pred, k := D.k, part := part } :
      Diagram V Y).Reached works' u ↔ D.Reached works u := by
    intro u
    constructor
    · intro hu
      induction hu with
      | input => exact .input
      | vertex v S hw hS hk _ ih => exact .vertex v S ((h v).2 hw) hS hk ih
    · intro hu
      induction hu with
      | input => exact .input
      | vertex v S hw hS hk _ ih => exact .vertex v S ((h v).1 hw) hS hk ih
  simp only [Diagram.Works, this]

end Diagrams

/-! ### Tidying -/

section Tidy

variable {V P : Type*} [DecidableEq V]

theorem Term.tidy_parts (t : Term P) : t.tidy.parts = t.parts := by
  induction t using Term.induct with
  | part i => rw [Term.tidy]
  | group kind members ih =>
    rw [Term.tidy, Term.parts, Term.parts, List.map_map]
    congr 1
    exact List.map_congr_left ih

theorem Term.tidy_works {works : P → Prop} (t : Term P) : t.tidy.Works works ↔ t.Works works := by
  induction t using Term.induct with
  | part i => rw [Term.tidy]
  | group kind members ih =>
    have e : (members.map tidy).map (Works works) = members.map (Works works) := by
      rw [List.map_map]
      exact List.map_congr_left fun t ht => propext (ih t ht)
    rw [Term.tidy, Term.works_group, Term.works_group, e, List.length_map]
    split_ifs with h
    · rw [h]; rfl
    · rfl

theorem Term.tidy_sound {t : Term P} (h : t.Sound) : t.tidy.Sound := by
  induction t using Term.induct with
  | part i => rwa [Term.tidy]
  | group kind members ih =>
    rw [Term.sound_group] at h
    rw [Term.tidy, Term.sound_group, List.forall_mem_map, List.length_map]
    refine ⟨⟨by simpa using h.1.1, fun k hk => ?_⟩, fun t ht => ih t ht (h.2 t ht)⟩
    split_ifs at hk
    exact h.1.2 k hk

variable {D : Diagram V (Term P)}

omit [DecidableEq V] in
theorem tidied_works {works : P → Prop} : D.tidied.TermsWork works ↔ D.TermsWork works :=
  works_of_part fun v => ((D.part v).tidy_works).symm

theorem tidied_valid (h : D.Valid) : D.tidied.Valid :=
  ⟨h.closed, h.one_le_k, h.k_le, h.feeds, h.acyclic⟩

omit [DecidableEq V] in
theorem tidied_separate (h : D.Separate) : D.tidied.Separate := by
  refine ⟨fun v hv => Term.tidy_sound (h.sound v hv), fun v hv => ?_, fun u hu v hv => ?_⟩
  · simpa only [Diagram.tidied, Term.tidy_parts] using h.once v hv
  · simp only [Diagram.tidied, Term.tidy_parts]
    exact (h.apart u hu v hv).imp (fun e => by rw [e]) id

end Tidy

/-! ### Every part of a reduced diagram is the diagram's -/

section Parts

variable {V P : Type*} [DecidableEq V]

theorem rule_parts {D D' : Diagram V (Term P)} (h : Rule D D') :
    ∀ v ∈ D'.vertices, ∀ i ∈ (D'.part v).parts, ∃ u ∈ D.vertices, i ∈ (D.part u).parts := by
  have group : ∀ (gone : List V) (m a : V) (x : Term P), (∀ g ∈ gone, g ∈ D.vertices) →
      x.parts = ((gone.map D.part).map Term.parts).flatten →
      ∀ v ∈ (D.replace gone m a x).vertices, ∀ i ∈ ((D.replace gone m a x).part v).parts,
        ∃ u ∈ D.vertices, i ∈ (D.part u).parts := by
    intro gone m a x hg hx v hv i hi
    simp only [Diagram.replace, Finset.mem_insert, Finset.mem_filter] at hv hi
    split_ifs at hi with e
    · rw [hx] at hi
      simp only [List.map_map, List.mem_flatten, List.mem_map, Function.comp_apply,
        exists_exists_and_eq_and] at hi
      obtain ⟨g, hgg, hi⟩ := hi
      exact ⟨g, hg g hgg, hi⟩
    · exact ⟨v, (hv.resolve_left e).1, hi⟩
  cases h with
  | bypass v u hv hu h => exact fun x hx i hi => ⟨x, Finset.mem_of_mem_erase hx, hi⟩
  | series a rest m hm _ hn hg hc =>
    exact group _ m a _ (fun g h => (hg g h).1) (by rw [Term.parts, opened_parts])
  | parallel a rest m hm _ hn hg hs hk =>
    exact group _ m a _ (fun g h => (hg g h).1) (by rw [Term.parts, opened_parts])
  | koon a rest m w hm hw _ hn hg hp hs =>
    exact group _ m a _ (fun g h => (hg g h).1) (by rw [Term.parts])

theorem rules_parts [DecidableEq P] {D : Diagram V P} {D' : Diagram V (Term P)}
    (h : Rules D.asTerms D') : ∀ v ∈ D'.vertices, ∀ i ∈ (D'.part v).parts, i ∈ D.parts := by
  induction h with
  | refl =>
    intro v hv i hi
    simp only [Diagram.asTerms, Term.parts, List.mem_singleton] at hv hi
    exact Finset.mem_image.2 ⟨v, hv, hi.symm⟩
  | tail _ h ih =>
    intro v hv i hi
    obtain ⟨u, hu, hi⟩ := rule_parts h v hv i hi
    exact ih u hu i hi

end Parts

/-! ### What a decomposition says, and that its parts are met once -/

section Decompositions

variable {V P K : Type*} [DecidableEq V] [DecidableEq P] [CommSemiring K]

/-- The system that a decomposition describes works. -/
def Decomposition.Works (works : P → Prop) : Decomposition P → Prop
  | always => True
  | one t => t.Works works
  | paths family => ∃ S ∈ family, ∀ t ∈ S, t.Works works
  | graph plan => plan.Decides fun t => t.Works works

/-- Its parts are among `U`, and none is met twice. The terms of a core share no part. -/
def Decomposition.Ready (U : Finset P) : Decomposition P → Prop
  | always => True
  | one t => t.Sound ∧ t.parts.Nodup ∧ ∀ i ∈ t.parts, i ∈ U
  | paths family => Distinct (family.biUnion id) ∧ ∀ t ∈ family.biUnion id, ∀ i ∈ t.parts, i ∈ U
  | graph plan => Distinct (plan.steps.map (·.1)).toFinset ∧
      ∃ used ⊆ U, OnceOnly plan.steps plan.root used

theorem Decomposition.values_eq {U : Finset P} {p q : P → K} (hpq : ∀ i ∈ U, p i + q i = 1)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) {d : Decomposition P}
    (h : d.Ready U) :
    d.values pivot p q =
      (total U p q fun works => d.Works works, total U p q fun works => ¬ d.Works works) := by
  cases d with
  | always => simp [values, Works, total_true hpq, total_false]
  | one t => exact Term.values_eq hpq h.1 h.2.1 h.2.2
  | paths family =>
    obtain ⟨h1, used, h2, h3⟩ := planOfSets_right hp h.1
    have hU : used ⊆ U := by
      intro i hi
      obtain ⟨t, ht, hi⟩ := Finset.mem_biUnion.1 (h3 hi)
      exact h.2 t ht i (by simpa using hi)
    rw [values, Plan.values_eq hpq h2 hU]
    simp only [h1, Works]
  | graph plan =>
    obtain ⟨-, used, hU, h⟩ := h
    exact Plan.values_eq hpq h hU

omit [DecidableEq P] in
/-- A diagram with nothing left between its ends always works. -/
theorem works_of_empty {D : Diagram V (Term P)} (hD : D.Valid) (h : D.vertices = ∅)
    (works : P → Prop) : D.TermsWork works := by
  refine ⟨D.pred .output, Finset.Subset.refl _, hD.k_le _ (by simp), ?_⟩
  rintro (_ | u) hu
  · exact .input
  · have := hD.closed .output (by simp) u hu
    simp [h] at this

omit [DecidableEq P] in
/-- One vertex left, to which no rule applies, is the system. -/
theorem works_of_single {D : Diagram V (Term P)} (hD : D.Valid) {v : V} (h : D.vertices = {v})
    (hr : ∀ D', ¬ Rule D D') (works : P → Prop) :
    D.TermsWork works ↔ (D.part v).Works works := by
  obtain ⟨rank, hrank⟩ := hD.acyclic
  have hv : v ∈ D.vertices := by simp [h]
  have hvt : .vertex v ∈ D.targets := by simpa using hv
  have hself : .vertex v ∉ D.pred (.vertex v) := fun e => lt_irrefl _ (hrank v hv v e)
  have hpred : D.pred (.vertex v) = {.input} := by
    have sub : ∀ u ∈ D.pred (.vertex v), u = .input := by
      rintro (_ | u) hu
      · rfl
      · have := hD.closed _ hvt u hu
        rw [h, Finset.mem_singleton] at this
        exact absurd (this ▸ hu) hself
    refine Finset.eq_singleton_iff_nonempty_unique_mem.2 ⟨Finset.card_pos.1 ?_, sub⟩
    exact (hD.one_le_k _ hvt).trans (hD.k_le _ hvt)
  have reached : D.Reached (fun t => t.Works works) (.vertex v) ↔ (D.part v).Works works := by
    rw [Diagram.reached_vertex, hD.k_eq_one hvt hpred, Diagram.one_le_among, hpred]
    exact and_iff_left ⟨.input, by simp, .input⟩
  have hout : .vertex v ∈ D.pred .output := by
    obtain ⟨w, hw, hvw⟩ := hD.feeds v hv
    rcases w with _ | x
    · exact hvw
    · rw [Diagram.vertex_mem_targets, h, Finset.mem_singleton] at hw
      exact absurd (hw ▸ hvw) (hw ▸ hself)
  have ends : ∀ u ∈ D.pred .output, u = .input ∨ u = .vertex v := by
    rintro (_ | u) hu
    · exact .inl rfl
    · have := hD.closed .output (by simp) u hu
      rw [h, Finset.mem_singleton] at this
      exact .inr (by rw [this])
  rw [← reached]
  constructor
  · rintro ⟨S, hS, hk, hall⟩
    by_contra hn
    have sub : S ⊆ {.input} := by
      intro u hu
      rcases ends u (hS hu) with rfl | rfl
      · simp
      · exact absurd (hall _ hu) hn
    have hc := Finset.card_le_card sub
    rw [Finset.card_singleton] at hc
    have h1 := hD.one_le_k .output (by simp)
    have hS' : S = {.input} := Finset.eq_of_subset_of_card_le sub (by
      rw [Finset.card_singleton]; omega)
    refine hr _ (.bypass D v .input hv hpred fun w hw => ?_)
    obtain ⟨hw, hvw⟩ := Diagram.mem_succ.1 hw
    rcases w with _ | x
    · exact ⟨by omega, hS (by simp [hS'])⟩
    · rw [Diagram.vertex_mem_targets, h, Finset.mem_singleton] at hw
      exact absurd (hw ▸ hvw) (hw ▸ hself)
  · intro hv'
    refine ⟨D.pred .output, Finset.Subset.refl _, hD.k_le _ (by simp), fun u hu => ?_⟩
    rcases ends u hu with rfl | rfl
    · exact .input
    · exact hv'

/-- **What `decompose` gives is the diagram's structure**, and its parts are met once. -/
theorem decomposes_right {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) : (∀ works, d.Works works ↔ D.Works works) ∧ d.Ready D.parts := by
  have tidy : ∀ D' : Diagram V (Term P), Rules D.asTerms D' →
      (∀ works, D'.tidied.TermsWork works ↔ D.Works works) ∧ D'.tidied.Valid ∧
        D'.tidied.Separate ∧ ∀ v ∈ D'.vertices, ∀ i ∈ (D'.tidied.part v).parts, i ∈ D.parts := by
    intro D' hr
    obtain ⟨h1, h2, h3⟩ := rules_change_nothing hD hr
    refine ⟨fun works => tidied_works.trans (h1 works), tidied_valid h2, tidied_separate h3, ?_⟩
    intro v hv i hi
    rw [Diagram.tidied, Term.tidy_parts] at hi
    exact rules_parts hr v hv i hi
  cases h with
  | always D' hr he =>
    obtain ⟨h1, h2, -⟩ := rules_change_nothing hD hr
    exact ⟨fun works => iff_of_true trivial ((h1 works).1 (works_of_empty h2 he works)), trivial⟩
  | one D' v hr he hn =>
    obtain ⟨-, -, h3, h4⟩ := tidy D' hr
    obtain ⟨h1, h2, -⟩ := rules_change_nothing hD hr
    have hv : v ∈ D'.vertices := by simp [he]
    refine ⟨fun works => ?_, h3.sound v hv, h3.once v hv, h4 v hv⟩
    exact (Term.tidy_works _).trans ((works_of_single h2 he hn works).symm.trans (h1 works))
  | paths D' family hr hf =>
    obtain ⟨h1, h2, h3, h4⟩ := tidy D' hr
    have sub := named_subset h2 hf
    refine ⟨fun works => ?_, h3.distinct.mono sub, fun t ht => ?_⟩
    · rw [← h1, Diagram.TermsWork, systemPathSets_iff hf, Decomposition.Works, named_iff]
    · obtain ⟨v, hv, rfl⟩ := Finset.mem_image.1 (sub ht)
      exact h4 v hv
  | graph D' order hr ho =>
    obtain ⟨h1, h2, h3, h4⟩ := tidy D' hr
    obtain ⟨h5, used, h6, h7⟩ := planOfGraph_decides h3 h2 ho
    refine ⟨fun works => (h5 works).trans (h1 works), h3.distinct.mono fun t ht => ?_, used,
      h7.trans fun i hi => ?_, h6⟩
    · obtain ⟨step, hs, rfl⟩ := List.mem_map.1 (List.mem_toFinset.1 ht)
      exact planOfGraph_terms ho step hs
    obtain ⟨v, hv, hi⟩ := Finset.mem_biUnion.1 hi
    exact h4 v hv i (by simpa using hi)

omit [DecidableEq P] in
/-- Every valid diagram has an order and path sets, whatever rules have been applied. -/
theorem exists_order_and_paths {D : Diagram V P} (hD : D.Valid) {D' : Diagram V (Term P)}
    (h : Rules D.asTerms D') :
    (∃ order, D'.tidied.Topological order) ∧ ∃ family, SystemPathSets D'.tidied family := by
  obtain ⟨-, h2, -⟩ := rules_change_nothing hD h
  obtain ⟨order, ho⟩ := exists_topological (tidied_valid h2)
  obtain ⟨sets, hs⟩ := exists_pathSets (tidied_valid h2)
  exact ⟨⟨order, ho⟩, _, sets, hs .output (by simp), rfl⟩

omit [DecidableEq P] in
/-- Every rule leaves fewer vertices. -/
theorem rule_card {D D' : Diagram V (Term P)} (h : Rule D D') :
    D'.vertices.card < D.vertices.card := by
  have group : ∀ (a : V) (rest : List V) (m : V) (x : Term P), rest ≠ [] → (a :: rest).Nodup →
      (∀ g ∈ a :: rest, g ∈ D.vertices) →
      (D.replace (a :: rest) m a x).vertices.card < D.vertices.card := by
    intro a rest m x hne hn hg
    have e : D.vertices.filter (· ∉ a :: rest) = D.vertices \ (a :: rest).toFinset := by
      ext v; simp
    have sub : (a :: rest).toFinset ⊆ D.vertices := fun v hv => hg v (by simpa using hv)
    have c := Finset.card_sdiff_add_card_eq_card sub
    rw [List.toFinset_card_of_nodup hn, List.length_cons] at c
    have := List.length_pos_iff.2 hne
    have := Finset.card_insert_le m (D.vertices.filter (· ∉ a :: rest))
    rw [e] at this
    change (insert m (D.vertices.filter (· ∉ a :: rest))).card < _
    rw [e]
    omega
  cases h with
  | bypass v u hv hu h => exact Finset.card_erase_lt_of_mem hv
  | series a rest m hm hne hn hg hc => exact group a rest m _ hne hn fun g h => (hg g h).1
  | parallel a rest m hm hne hn hg hs hk => exact group a rest m _ hne hn fun g h => (hg g h).1
  | koon a rest m w hm hw hne hn hg hp hs =>
    exact group a rest m (.group (.koon (D.k w)) ((a :: rest).map D.part)) hne hn fun g h => (hg g h).1

omit [DecidableEq P] in
/-- The rules stop: they can be used until none applies. -/
theorem exists_reduced (D : Diagram V (Term P)) : ∃ D', Rules D D' ∧ ∀ D'', ¬ Rule D' D'' := by
  induction hn : D.vertices.card using Nat.strong_induction_on generalizing D with
  | _ n ih =>
    by_cases h : ∃ D', Rule D D'
    · obtain ⟨D', h⟩ := h
      obtain ⟨D'', h1, h2⟩ := ih _ (hn ▸ rule_card h) D' rfl
      exact ⟨D'', .head h h1, h2⟩
    · push Not at h
      exact ⟨D, .refl, h⟩

omit [DecidableEq P] in
/-- **Every valid diagram can be decomposed.** The rules can be used until none applies, and what is
left then ends in the way that is meant for it: with no vertex, the system always works; with one,
it is that vertex's term; and with more, it has both path sets and steps from the graph. -/
theorem exists_decomposes {D : Diagram V P} (hD : D.Valid) :
    ∃ D', Rules D.asTerms D' ∧ (∀ D'', ¬ Rule D' D'') ∧
      ((D'.vertices = ∅ ∧ Decomposes D .always) ∨
        (∃ v, D'.vertices = {v} ∧ Decomposes D (.one (D'.tidied.part v))) ∨
        (2 ≤ D'.vertices.card ∧
          (∃ family, SystemPathSets D'.tidied family ∧
            Decomposes D (.paths (named D'.tidied family))) ∧
          ∃ order, D'.tidied.Topological order ∧
            Decomposes D (.graph (planOfGraph D'.tidied order)))) := by
  obtain ⟨D', h, hn⟩ := exists_reduced D.asTerms
  refine ⟨D', h, hn, ?_⟩
  rcases Nat.lt_or_ge D'.vertices.card 2 with hc | hc
  · rcases Nat.lt_or_ge D'.vertices.card 1 with h0 | h1
    · have e := Finset.card_eq_zero.1 (Nat.lt_one_iff.1 h0)
      exact .inl ⟨e, .always D' h e⟩
    · obtain ⟨v, e⟩ := Finset.card_eq_one.1 (show D'.vertices.card = 1 by omega)
      exact .inr (.inl ⟨v, e, .one D' v h e hn⟩)
  · obtain ⟨⟨order, ho⟩, family, hf⟩ := exists_order_and_paths hD h
    exact .inr (.inr ⟨hc, ⟨family, hf, .paths D' family h hf⟩, order, ho, .graph D' order h ho⟩)

/-- **The method is right.** For every valid diagram, however it is decomposed, the reliability
worked out is the sum over the combinations in which the system works, and the unreliability the
sum over the others. -/
theorem values_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) {p q : P → K}
    (hpq : ∀ i ∈ D.parts, p i + q i = 1) :
    d.values pivot p q = (D.reliability p q, D.unreliability p q) := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  rw [Decomposition.values_eq hpq hp h2, Diagram.reliability, Diagram.unreliability,
    total_congr h1, total_congr fun works => not_congr (h1 works)]

omit [DecidableEq P] in
/-- There is a way to choose the elements to pivot on. -/
theorem exists_pivots : ∃ pivot : Finset (Finset (Term P)) → Term P, Pivots pivot := by
  classical
  refine ⟨fun family => if h : (family.biUnion id).Nonempty then h.choose else .group .series [],
    fun family hn h0 => ?_⟩
  obtain ⟨S, hS⟩ := hn
  obtain ⟨t, ht⟩ : S.Nonempty := Finset.ne_empty_iff_nonempty.1 fun e => h0 (e ▸ hS)
  have h : (family.biUnion id).Nonempty := ⟨t, Finset.mem_biUnion.2 ⟨S, hS, ht⟩⟩
  simp only [h, dite_true]
  exact h.choose_spec

/-- The same for real numbers, with `1 - p` for a part's chance of failing. -/
theorem values_eq_real {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    (p : P → ℝ) :
    d.values pivot p (fun i => 1 - p i) =
      (D.reliability p fun i => 1 - p i, D.unreliability p fun i => 1 - p i) :=
  values_eq hD h hp fun i _ => by ring

end Decompositions

end Repyability
