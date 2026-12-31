import RepyabilityProofs.RulesProof
import RepyabilityProofs.Solve

/-!
# The steps made from the graph

`bdd.search`: the vertices are decided in a topological order, and each state is solved once.
-/

namespace Repyability

variable {V X P : Type*} [DecidableEq V]

/-- A state: the vertices still to be decided, how many reached predecessors each target has so far
(up to its `k`), and the values of what has been decided and is still to appear again. -/
structure Search (V X : Type*) where
  todo : List V
  count : Target V → ℕ
  held : X → Option Prop

namespace Search

open Classical in
/-- Decide the first vertex, `v`: `on` if what it stands for works. Its count goes, each target
that it reaches counts one more, and a value is held while it is still to appear again. -/
noncomputable def decide (D : Diagram V X) (state : Search V X) (v : V) (later : List V)
    (on : Prop) : Search V X where
  todo := later
  count w :=
    if w = .vertex v then 0
    else if (on ∧ D.k (.vertex v) ≤ state.count (.vertex v)) ∧ .vertex v ∈ D.pred w ∧
        (w = .output ∨ w ∈ later.map .vertex) then
      min (D.k w) (state.count w + 1)
    else state.count w
  held x :=
    if x ∉ later.map D.part then none
    else if x = D.part v then some on
    else state.held x

/-- The output has enough reached predecessors. -/
def Won (D : Diagram V X) (state : Search V X) : Prop := D.k .output ≤ state.count .output

/-- Nothing still to be decided has a reached predecessor, or nothing is still to be decided. -/
def Lost (state : Search V X) : Prop :=
  state.todo = [] ∨ (state.count .output = 0 ∧ ∀ v ∈ state.todo, state.count (.vertex v) = 0)

open Classical in
/-- Decide vertices for as long as there is no outcome and nothing to choose. A vertex is branched
on if what it stands for appears here first, and either appears again later or has enough reached
predecessors here. -/
noncomputable def settle (D : Diagram V X) : List V → Search V X → Search V X
  | [], state => state
  | v :: later, state =>
    if state.Won D ∨ state.Lost then state
    else match state.held (D.part v) with
      | none =>
        if D.part v ∈ later.map D.part ∨ D.k (.vertex v) ≤ state.count (.vertex v) then state
        else settle D later (state.decide D v later False)
      | some on => settle D later (state.decide D v later on)

/-- `settle`, for the state's own vertices. -/
noncomputable def settled (D : Diagram V X) (state : Search V X) : Search V X :=
  settle D state.todo state

open Classical in
/-- What a settled state comes to. -/
noncomputable def look (D : Diagram V X) (state : Search V X) : Look (Search V X) X :=
  if state.Won D then .works
  else if state.Lost then .fails
  else match state.todo with
    | [] => .fails
    | v :: later => .branch (D.part v) ((state.decide D v later True).settled D)
        ((state.decide D v later False).settled D)

open Classical in
/-- The start: the input is reached, and nothing else yet. -/
noncomputable def start (D : Diagram V X) (order : List V) : Search V X where
  todo := order
  count w := if .input ∈ D.pred w ∧ (w = .output ∨ w ∈ order.map .vertex) then 1 else 0
  held _ := none

end Search

/-- `bdd.build`. -/
noncomputable def planOfGraph (D : Diagram V X) (order : List V) : Plan X :=
  planOf (Search.look D) true order.length ((Search.start D order).settled D)

/-! ### The states are right -/

namespace Search

variable {D : Diagram V X} {works : X → Prop}

/-- What a vertex's part does, from a state: its held value, or its own. -/
def turns (D : Diagram V X) (works : X → Prop) (state : Search V X) (v : V) : Prop :=
  match state.held (D.part v) with
  | none => works (D.part v)
  | some on => on

/-- The system works at the end, from this state, when what has `works` works. -/
def Run (D : Diagram V X) (works : X → Prop) : List V → Search V X → Prop
  | [], state => state.Won D
  | v :: later, state => Run D works later (state.decide D v later (turns D works state v))

theorem won_decide {state : Search V X} {v : V} {later : List V} {on : Prop}
    (h : state.Won D) : (state.decide D v later on).Won D := by
  unfold Won at h ⊢
  simp only [decide, reduceCtorEq, ite_false]
  split_ifs
  · omega
  · exact h

theorem run_of_won {l : List V} : ∀ {state : Search V X}, state.Won D → Run D works l state := by
  induction l with
  | nil => exact fun h => h
  | cons v later ih => exact fun h => ih (won_decide h)

theorem not_run_of_lost {l : List V} (hk : 1 ≤ D.k .output) (hl : ∀ v ∈ l, 1 ≤ D.k (.vertex v)) :
    ∀ {state : Search V X}, state.count .output = 0 → (∀ v ∈ l, state.count (.vertex v) = 0) →
      ¬ Run D works l state := by
  induction l with
  | nil =>
    intro state h _ h'
    simp only [Run, Won, h] at h'
    omega
  | cons v later ih =>
    intro state h hc
    have h0 := hc v (by simp)
    have h1 := hl v (by simp)
    have no : ∀ on, ¬ (on ∧ D.k (.vertex v) ≤ state.count (.vertex v)) := by
      rintro on ⟨-, h⟩
      omega
    refine ih (fun u hu => hl u (List.mem_cons_of_mem _ hu)) ?_ fun u hu => ?_
    · simp [decide, no, h]
    · simp only [decide, no, false_and, ite_false]
      split_ifs
      · rfl
      · exact hc u (List.mem_cons_of_mem _ hu)

open Classical in
/-- A vertex that is not branched on: whatever its part does comes to the same. -/
theorem decide_skip {state : Search V X} {v : V} {later : List V}
    (hx : D.part v ∉ later.map D.part) (hk : ¬ D.k (.vertex v) ≤ state.count (.vertex v))
    (on on' : Prop) : state.decide D v later on = state.decide D v later on' := by
  have : ∀ x, (if x ∉ later.map D.part then none else if x = D.part v then some on
      else state.held x) = if x ∉ later.map D.part then none else if x = D.part v then some on'
      else state.held x := by
    intro x
    by_cases h : x ∈ later.map D.part
    · have : x ≠ D.part v := fun e => hx (e ▸ h)
      simp [h, this]
    · simp only [h, not_false_eq_true, ite_true]
  unfold decide
  simp only [hk, and_false, false_and, ite_false, this]

/-- Nothing is left to settle: there is an outcome, or the first vertex is to be branched on. -/
def IsSettled (D : Diagram V X) (state : Search V X) : Prop :=
  state.Won D ∨ state.Lost ∨ ∃ v later, state.todo = v :: later ∧ state.held (D.part v) = none

/-- The terms still to be decided. -/
def Open (D : Diagram V X) (state : Search V X) (x : X) : Prop :=
  x ∈ state.todo.map D.part ∧ state.held x = none

theorem open_decide {state : Search V X} {v : V} {later : List V} {on : Prop}
    (h : state.todo = v :: later) {x : X} (hx : (state.decide D v later on).Open D x) :
    state.Open D x ∧ x ≠ D.part v := by
  obtain ⟨h1, h2⟩ := hx
  change x ∈ later.map D.part at h1
  simp only [decide, h1, not_true_eq_false, ite_false] at h2
  split_ifs at h2 with e
  exact ⟨⟨by rw [h, List.map_cons]; exact List.mem_cons_of_mem _ h1, h2⟩, e⟩

theorem settle_right : ∀ (l : List V) (state : Search V X), state.todo = l →
    let s := settle D l state
    IsSettled D s ∧ (∀ works, Run D works s.todo s ↔ Run D works l state) ∧
      s.todo.Sublist l ∧ ∀ x, s.Open D x → state.Open D x := by
  intro l
  induction l with
  | nil =>
    intro state h
    exact ⟨.inr (.inl (.inl h)), fun works => by simp [settle, h], by simp [settle, h],
      fun x h => h⟩
  | cons v later ih =>
    intro state h
    have stay : IsSettled D state → IsSettled D state ∧
        (∀ works, Run D works state.todo state ↔ Run D works (v :: later) state) ∧
        state.todo.Sublist (v :: later) ∧ ∀ x, state.Open D x → state.Open D x :=
      fun hs => ⟨hs, fun works => by rw [h], by rw [h], fun x hx => hx⟩
    have go : ∀ on, (∀ works, state.decide D v later on =
        state.decide D v later (turns D works state v)) →
        let s := settle D later (state.decide D v later on)
        IsSettled D s ∧ (∀ works, Run D works s.todo s ↔ Run D works (v :: later) state) ∧
          s.todo.Sublist (v :: later) ∧ ∀ x, s.Open D x → state.Open D x := by
      intro on hon
      obtain ⟨h1, h2, h3, h4⟩ := ih (state.decide D v later on) rfl
      refine ⟨h1, fun works => ?_, h3.trans (List.sublist_cons_self _ _),
        fun x hx => (open_decide h (h4 x hx)).1⟩
      rw [h2 works, hon works]
      rfl
    rw [settle]
    by_cases h1 : state.Won D ∨ state.Lost
    · rw [ite_eq_left h1]
      exact stay (h1.imp id .inl)
    · rw [ite_eq_right h1]
      rcases hh : state.held (D.part v) with _ | on
      · dsimp only
        by_cases h2 : D.part v ∈ later.map D.part ∨ D.k (.vertex v) ≤ state.count (.vertex v)
        · rw [ite_eq_left h2]
          exact stay (.inr (.inr ⟨v, later, h, hh⟩))
        · rw [ite_eq_right h2]
          push Not at h2
          exact go False fun works => decide_skip h2.1 (not_le.2 h2.2) _ _
      · dsimp only
        exact go on fun works => by simp [turns, hh]

theorem settled_right (state : Search V X) :
    IsSettled D (state.settled D) ∧
      (∀ works, Run D works (state.settled D).todo (state.settled D) ↔
        Run D works state.todo state) ∧
      (state.settled D).todo.Sublist state.todo ∧
      ∀ x, (state.settled D).Open D x → state.Open D x :=
  settle_right state.todo state rfl

theorem run_iff {later : List V} :
    ∀ (done : List V) (state : Search V X), D.Remaining done later →
      (∀ w, (w = .output ∨ w ∈ later.map .vertex) →
        state.count w = min (D.k w) (D.soFar works done w)) →
      (∀ x ∈ later.map D.part, state.held x = none ∨ state.held x = some (works x)) →
      (Run D works later state ↔ D.Works works) := by
  induction later with
  | nil =>
    intro done state hr hc _
    rw [Run, Won, hc _ (.inl rfl), Diagram.works_iff_soFar hr]
    simp
  | cons v later ih =>
    rintro done state ⟨hv, hpred, hr⟩ hc hh
    have on : turns D works state v = works (D.part v) := by
      rcases hh (D.part v) (by simp) with h | h <;> simp [turns, h]
    have reached : (works (D.part v) ∧ D.k (.vertex v) ≤ state.count (.vertex v)) ↔
        D.Reached works (.vertex v) := by
      rw [Diagram.reached_iff_soFar hpred, hc _ (.inr (by simp))]
      simp
    rw [Run, on]
    refine ih (v :: done) _ hr ?_ ?_
    · intro w hw
      have hwv : w ≠ .vertex v := by
        rintro rfl
        have : v ∈ later := by simpa using hw
        exact hr.notMem v this (by simp)
      have hc' := hc w (hw.imp id fun h => by
        rw [List.map_cons]; exact List.mem_cons_of_mem _ h)
      rw [Diagram.soFar_cons hv]
      simp only [decide, hwv, ite_false]
      by_cases h1 : D.Reached works (.vertex v) ∧ .vertex v ∈ D.pred w
      · rw [ite_eq_left ⟨reached.2 h1.1, h1.2, hw⟩, ite_eq_left ⟨h1.2, h1.1⟩, hc']
        omega
      · rw [ite_eq_right fun h => h1 ⟨reached.1 h.1, h.2.1⟩, ite_eq_right fun h => h1 ⟨h.2, h.1⟩,
          hc', add_zero]
    · intro x hx
      simp only [decide, hx, not_true_eq_false, ite_false]
      split_ifs with e
      · exact .inr (by rw [e])
      · exact hh x (by rw [List.map_cons]; exact List.mem_cons_of_mem _ hx)

theorem run_start (hD : D.Valid) {order : List V} (ho : D.Topological order) :
    Run D works order (start D order) ↔ D.Works works := by
  refine run_iff [] _ ho.remaining ?_ fun x _ => .inl rfl
  · intro w hw
    have : 1 ≤ D.k w := by
      refine hD.one_le_k w ?_
      rcases hw with rfl | hw
      · simp
      · obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hw
        rw [Diagram.vertex_mem_targets, ← ho.all]
        simpa using hv
    rw [Diagram.soFar_nil]
    simp only [start, hw, and_true]
    split_ifs
    · omega
    · simp

end Search

section Look

variable [DecidableEq P] {D : Diagram V (Term P)}

open Classical in
/-- The parts still to be decided in a state. -/
noncomputable def openParts (D : Diagram V (Term P)) (state : Search V (Term P)) : Finset P :=
  ((state.todo.map D.part).toFinset.filter fun t => state.held t = none).biUnion
    fun t => t.parts.toFinset

omit [DecidableEq V] in
theorem mem_openParts {state : Search V (Term P)} {i : P} :
    i ∈ openParts D state ↔ ∃ t, state.Open D t ∧ i ∈ t.parts := by
  simp only [openParts, Finset.mem_biUnion, Finset.mem_filter, List.mem_toFinset, Search.Open]

theorem look_faithful (hs : D.Separate) (hD : D.Valid) :
    Faithful (Search.look D)
      (fun state => state.IsSettled D ∧ ∀ v ∈ state.todo, v ∈ D.vertices)
      (fun state works => Search.Run D works state.todo state) (openParts D)
      (fun state => state.todo.length) := by
  have one : ∀ v ∈ D.vertices, 1 ≤ D.k (.vertex v) := fun v hv => hD.one_le_k _ (by simpa using hv)
  -- What a branch is.
  have branch : ∀ state x a b, state.IsSettled D → Search.look D state = .branch x a b →
      ∃ v later, state.todo = v :: later ∧ state.held (D.part v) = none ∧ x = D.part v ∧
        a = (state.decide D v later True).settled D ∧
        b = (state.decide D v later False).settled D := by
    intro state x a b hset h
    rw [Search.look] at h
    split_ifs at h with h1 h2
    rcases ht : state.todo with _ | ⟨v, later⟩
    · exact absurd (.inl ht) h2
    · rw [ht] at h
      obtain ⟨rfl, rfl, rfl⟩ := Look.branch.inj h
      refine ⟨v, later, rfl, ?_, rfl, rfl, rfl⟩
      rcases hset with h | h | ⟨v', later', e, h⟩
      · exact absurd h h1
      · exact absurd h h2
      · rw [ht] at e
        obtain ⟨rfl, rfl⟩ := List.cons.inj e
        exact h
  -- What is still open after it.
  have after : ∀ (state : Search V (Term P)) v later on, state.todo = v :: later → ∀ i,
      i ∈ openParts D ((state.decide D v later on).settled D) →
        ∃ t, state.Open D t ∧ t ≠ D.part v ∧ i ∈ t.parts := by
    intro state v later on h i hi
    obtain ⟨t, ht, hi⟩ := mem_openParts.1 hi
    obtain ⟨h1, h2⟩ := Search.open_decide h ((Search.settled_right _).2.2.2 t ht)
    exact ⟨t, h1, h2, hi⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rintro state ⟨hset, hin⟩ h works hr
    rw [Search.look] at h
    split_ifs at h with h1 h2
    · rcases h2 with h2 | ⟨h2, h3⟩
      · rw [h2] at hr
        exact h1 hr
      · exact Search.not_run_of_lost (hD.one_le_k _ (by simp)) (fun v hv => one v (hin v hv))
          h2 h3 hr
    · rcases ht : state.todo with _ | ⟨v, later⟩
      · exact h2 (.inl ht)
      · simp [ht] at h
  · rintro state ⟨hset, hin⟩ h works
    rw [Search.look] at h
    split_ifs at h with h1 h2
    · exact Search.run_of_won h1
    · rcases ht : state.todo with _ | ⟨v, later⟩ <;> simp [ht] at h
  · rintro state x a b ⟨hset, hin⟩ h
    obtain ⟨v, later, ht, -, -, rfl, rfl⟩ := branch state x a b hset h
    have key : ∀ on, ∀ u ∈ ((state.decide D v later on).settled D).todo, u ∈ D.vertices := by
      intro on u hu
      have := (Search.settled_right (state.decide D v later on)).2.2.1.subset hu
      exact hin u (by rw [ht]; exact List.mem_cons_of_mem _ this)
    exact ⟨⟨(Search.settled_right _).1, key _⟩, ⟨(Search.settled_right _).1, key _⟩⟩
  · rintro state x a b ⟨hset, hin⟩ h
    obtain ⟨v, later, ht, -, -, rfl, rfl⟩ := branch state x a b hset h
    have key : ∀ on, ((state.decide D v later on).settled D).todo.length < state.todo.length := by
      intro on
      have := (Search.settled_right (D := D) (state.decide D v later on)).2.2.1.length_le
      have e : (state.decide D v later on).todo = later := rfl
      rw [e] at this
      rw [ht, List.length_cons]
      omega
    exact ⟨key _, key _⟩
  · rintro state x a b ⟨hset, hin⟩ h works
    obtain ⟨v, later, ht, hh, rfl, rfl, rfl⟩ := branch state x a b hset h
    rw [(Search.settled_right _).2.1, (Search.settled_right _).2.1, ht]
    simp only [Search.Run, Search.turns, hh]
    change Search.Run D works later _ ↔ (_ ∧ Search.Run D works later _) ∨
      (_ ∧ Search.Run D works later _)
    by_cases hx : works (D.part v) <;> simp [hx]
  · rintro state x a b ⟨hset, hin⟩ h
    obtain ⟨v, later, ht, -, rfl, -, -⟩ := branch state x a b hset h
    have hv := hin v (by simp [ht])
    exact ⟨hs.sound v hv, hs.once v hv⟩
  · rintro state x a b ⟨hset, hin⟩ h
    obtain ⟨v, later, ht, hh, rfl, rfl, rfl⟩ := branch state x a b hset h
    have hv := hin v (by simp [ht])
    have sub : ∀ on, openParts D ((state.decide D v later on).settled D) ⊆ openParts D state := by
      intro on i hi
      obtain ⟨t, h1, -, h3⟩ := after state v later on ht i hi
      exact mem_openParts.2 ⟨t, h1, h3⟩
    have apart : ∀ on, ∀ i ∈ (D.part v).parts,
        i ∉ openParts D ((state.decide D v later on).settled D) := by
      intro on i hi hi'
      obtain ⟨t, h1, h2, h3⟩ := after state v later on ht i hi'
      obtain ⟨u, hu, rfl⟩ := List.mem_map.1 h1.1
      exact (hs.apart v hv u (hin u hu)).elim (fun e => h2 e.symm) fun h => h i hi h3
    exact ⟨sub _, sub _, fun i hi =>
      ⟨mem_openParts.2 ⟨D.part v, ⟨by simp [ht], hh⟩, hi⟩, apart _ i hi, apart _ i hi⟩⟩

omit [DecidableEq P] in
/-- The terms of the steps are those of the diagram's vertices. -/
theorem planOfGraph_terms {D : Diagram V (Term P)} {order : List V} (ho : D.Topological order) :
    ∀ step ∈ (planOfGraph D order).steps, step.1 ∈ D.vertices.image D.part := by
  have hin : ∀ v ∈ order, v ∈ D.vertices := fun v hv => by rw [← ho.all]; simpa using hv
  refine planOf_terms (Inv := fun state : Search V (Term P) => ∀ v ∈ state.todo, v ∈ D.vertices)
    (fun state x a b h hl => ?_) true order.length
    (fun v hv => hin v ((Search.settled_right (D := D) (Search.start D order)).2.2.1.subset hv))
  rw [Search.look] at hl
  split_ifs at hl
  rcases ht : state.todo with _ | ⟨v, later⟩ <;> rw [ht] at hl <;> cases hl
  rw [ht, List.forall_mem_cons] at h
  exact ⟨Finset.mem_image_of_mem _ h.1, fun u hu => h.2 u ((Search.settled_right _).2.2.1.subset hu),
    fun u hu => h.2 u ((Search.settled_right _).2.2.1.subset hu)⟩

end Look

/-- **The steps from the graph decide the diagram**, for any topological order, and no route
through them meets a part twice. -/
theorem planOfGraph_decides [DecidableEq P] {D : Diagram V (Term P)} (hs : D.Separate)
    (hD : D.Valid) {order : List V} (ho : D.Topological order) :
    let plan := planOfGraph D order
    (∀ works, (plan.Decides fun t => t.Works works) ↔ D.TermsWork works) ∧
      ∃ used, OnceOnly plan.steps plan.root used ∧
        used ⊆ D.vertices.biUnion fun v => (D.part v).parts.toFinset := by
  obtain ⟨h1, h2, h3, h4⟩ := Search.settled_right (D := D) (Search.start D order)
  have hin : ∀ v ∈ order, v ∈ D.vertices := fun v hv => by rw [← ho.all]; simpa using hv
  obtain ⟨h5, used, h6, h7⟩ := planOf_right (look_faithful hs hD) true
    ⟨h1, fun v hv => hin v (h3.subset hv)⟩ h3.length_le
  refine ⟨fun works => ?_, used, h6, h7.trans fun i hi => ?_⟩
  · exact (h5 _).trans ((h2 _).trans (Search.run_start hD ho))
  · obtain ⟨t, h8, hi⟩ := mem_openParts.1 hi
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 (h4 t h8).1
    exact Finset.mem_biUnion.2 ⟨v, hin v hv, by simpa using hi⟩

end Repyability
