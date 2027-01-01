import RepyabilityProofs.Plan

/-!
# Solving each state once

`shannon._shannon_plan` and `bdd.search` are one search over different states: a state is an
outcome, or it is branched on, its active branch first, and each state is solved once.
-/

namespace Repyability

/-- What a state comes to: an outcome, or a term to branch on and the states it leads to. -/
inductive Look (S X : Type*)
  | fails
  | works
  | branch (x : X) (active inactive : S)

/-- The steps made so far, and the slot of each state solved so far. -/
structure Solved (S X : Type*) where
  steps : List (X × ℕ × ℕ)
  slot : S → Option ℕ

open Classical in
/-- The slot of a step. `bdd.search` (`share`) drops a branch whose outcomes agree and makes each
step once; `shannon._shannon_plan` does neither. -/
noncomputable def makeStep {X : Type*} (share : Bool) (steps : List (X × ℕ × ℕ))
    (step : X × ℕ × ℕ) : List (X × ℕ × ℕ) × ℕ :=
  if share ∧ step.2.1 = step.2.2 then (steps, step.2.1)
  else if share ∧ step ∈ steps then (steps, steps.idxOf step + 2)
  else (steps ++ [step], steps.length + 2)

open Classical in
/-- Solve a state, down to `depth` branches: its slot, and all that has been solved by then. -/
noncomputable def solve {S X : Type*} (look : S → Look S X) (share : Bool) :
    ℕ → S → Solved S X → Solved S X × ℕ
  | depth, state, solved =>
    match look state with
    | .fails => (solved, 0)
    | .works => (solved, 1)
    | .branch x active inactive =>
      match solved.slot state, depth with
      | some slot, _ => (solved, slot)
      | none, 0 => (solved, 0)
      | none, depth + 1 =>
        let one := solve look share depth active solved
        let two := solve look share depth inactive one.1
        let made := makeStep share two.1.steps (x, one.2, two.2)
        ({ steps := made.1, slot := Function.update two.1.slot state (some made.2) }, made.2)

/-- The plan of a state. -/
noncomputable def planOf {S X : Type*} (look : S → Look S X) (share : Bool) (depth : ℕ)
    (start : S) : Plan X :=
  let out := solve look share depth start { steps := [], slot := fun _ => none }
  { steps := out.1.steps, root := out.2 }

section Unfold

variable {S X : Type*} {look : S → Look S X} {share : Bool} {depth : ℕ} {s : S}
  {solved : Solved S X}

theorem solve_fails (hl : look s = .fails) : solve look share depth s solved = (solved, 0) := by
  rw [solve.eq_def]
  simp only [hl]

theorem solve_works (hl : look s = .works) : solve look share depth s solved = (solved, 1) := by
  rw [solve.eq_def]
  simp only [hl]

theorem solve_known {x : X} {one two : S} (hl : look s = .branch x one two) {slot : ℕ}
    (hs : solved.slot s = some slot) : solve look share depth s solved = (solved, slot) := by
  rw [solve.eq_def]
  simp only [hl, hs]

open Classical in
theorem solve_new {x : X} {active inactive : S} (hl : look s = .branch x active inactive)
    (hs : solved.slot s = none) : solve look share (depth + 1) s solved =
      let one := solve look share depth active solved
      let two := solve look share depth inactive one.1
      let made := makeStep share two.1.steps (x, one.2, two.2)
      ({ steps := made.1, slot := Function.update two.1.slot s (some made.2) }, made.2) := by
  conv_lhs => rw [solve.eq_def]
  simp only [hl, hs]

end Unfold

/-! ### The search is right -/

variable {S P : Type*} [DecidableEq P]

/-- What the search needs of the states. `Inv` holds of every state met, `sem` says whether the
system works from it, `below` are the parts still to be decided and `size` bounds the branches. -/
structure Faithful (look : S → Look S (Term P)) (Inv : S → Prop)
    (sem : S → (Term P → Prop) → Prop) (below : S → Finset P) (size : S → ℕ) : Prop where
  fails : ∀ s, Inv s → look s = .fails → ∀ works, ¬ sem s works
  works : ∀ s, Inv s → look s = .works → ∀ works, sem s works
  inv : ∀ s x a b, Inv s → look s = .branch x a b → Inv a ∧ Inv b
  size : ∀ s x a b, Inv s → look s = .branch x a b → size a < size s ∧ size b < size s
  sem : ∀ s x a b, Inv s → look s = .branch x a b → ∀ works,
    (sem s works ↔ (works x ∧ sem a works) ∨ (¬ works x ∧ sem b works))
  term : ∀ s x a b, Inv s → look s = .branch x a b → x.Sound ∧ x.parts.Nodup
  below : ∀ s x a b, Inv s → look s = .branch x a b →
    below a ⊆ below s ∧ below b ⊆ below s ∧
      ∀ i ∈ x.parts, i ∈ below s ∧ i ∉ below a ∧ i ∉ below b

theorem OnceOnly.lt {steps : List (Term P × ℕ × ℕ)} {slot : ℕ} {used : Finset P}
    (h : OnceOnly steps slot used) : slot < steps.length + 2 := by
  cases h with
  | fail => omega
  | work => omega
  | step i t a b used used' h =>
    have := (List.getElem?_eq_some_iff.1 h).1
    omega

theorem OnceOnly.more {steps : List (Term P × ℕ × ℕ)} (more : List (Term P × ℕ × ℕ)) {slot : ℕ}
    {used : Finset P} (h : OnceOnly steps slot used) : OnceOnly (steps ++ more) slot used := by
  induction h with
  | fail => exact .fail
  | work => exact .work
  | step i t a b used used' h ha hb _ _ s o d iha ihb =>
    refine .step i t a b used used' ?_ ha hb iha ihb s o d
    rw [List.getElem?_append_left (List.getElem?_eq_some_iff.1 h).1, h]

section Search

variable {look : S → Look S (Term P)} {Inv : S → Prop} {sem : S → (Term P → Prop) → Prop}
  {below : S → Finset P} {size : S → ℕ}

/-- The steps decide a state from this slot, and no route from it meets a part twice. -/
def Answers (sem : S → (Term P → Prop) → Prop) (below : S → Finset P)
    (steps : List (Term P × ℕ × ℕ)) (slot : ℕ) (s : S) : Prop :=
  (∃ used ⊆ below s, OnceOnly steps slot used) ∧ ∀ works, DecidesAt steps slot works ↔ sem s works

theorem Answers.more {steps : List (Term P × ℕ × ℕ)} (more : List (Term P × ℕ × ℕ)) {slot : ℕ}
    {s : S} (h : Answers sem below steps slot s) : Answers sem below (steps ++ more) slot s := by
  obtain ⟨⟨used, hu, ho⟩, hs⟩ := h
  exact ⟨⟨used, hu, ho.more more⟩, fun works => (decidesAt_more more ho.lt works).trans (hs works)⟩

/-- Every step refers to earlier ones. -/
def Backward {X : Type*} (steps : List (X × ℕ × ℕ)) : Prop :=
  ∀ i x a b, steps[i]? = some (x, a, b) → a < i + 2 ∧ b < i + 2

/-- All that has been solved is right. -/
def Right (Inv : S → Prop) (sem : S → (Term P → Prop) → Prop) (below : S → Finset P)
    (solved : Solved S (Term P)) : Prop :=
  Backward solved.steps ∧
    ∀ s slot, solved.slot s = some slot → Inv s → Answers sem below solved.steps slot s

theorem answers_at (F : Faithful look Inv sem below size) {s : S} {x : Term P} {one two : S}
    (hi : Inv s) (hl : look s = .branch x one two) {steps : List (Term P × ℕ × ℕ)} {a b i : ℕ}
    (ha : Answers sem below steps a one) (hb : Answers sem below steps b two)
    (h : steps[i]? = some (x, a, b)) (hai : a < i + 2) (hbi : b < i + 2) :
    Answers sem below steps (i + 2) s := by
  obtain ⟨⟨u, hu, ou⟩, su⟩ := ha
  obtain ⟨⟨u', hu', ou'⟩, su'⟩ := hb
  obtain ⟨h1, h2, h3⟩ := F.below s x one two hi hl
  refine ⟨⟨_, ?_, .step i x a b u u' h hai hbi ou ou' (F.term s x one two hi hl).1
    (F.term s x one two hi hl).2 fun j hj =>
      ⟨fun hh => (h3 j hj).2.1 (hu hh), fun hh => (h3 j hj).2.2 (hu' hh)⟩⟩, fun works => ?_⟩
  · refine Finset.union_subset (fun j hj => (h3 j (by simpa using hj)).1)
      (Finset.union_subset (hu.trans h1) (hu'.trans h2))
  · rw [decidesAt_step h hai hbi, su, su', F.sem s x one two hi hl]

theorem makeStep_right (F : Faithful look Inv sem below size) (share : Bool) {s : S} {x : Term P}
    {one two : S} (hi : Inv s) (hl : look s = .branch x one two)
    {steps : List (Term P × ℕ × ℕ)} (hb : Backward steps) {a b : ℕ}
    (h1 : Answers sem below steps a one) (h2 : Answers sem below steps b two) :
    Backward (makeStep share steps (x, a, b)).1 ∧
      (∃ more, (makeStep share steps (x, a, b)).1 = steps ++ more) ∧
      Answers sem below (makeStep share steps (x, a, b)).1 (makeStep share steps (x, a, b)).2 s := by
  rw [makeStep]
  split_ifs with h h'
  · refine ⟨hb, ⟨[], by simp⟩, ?_⟩
    obtain ⟨-, rfl : a = b⟩ := h
    obtain ⟨⟨u, hu, ou⟩, su⟩ := h1
    refine ⟨⟨u, hu.trans (F.below s x one two hi hl).1, ou⟩, fun works => ?_⟩
    dsimp only
    rw [F.sem s x one two hi hl, ← su, ← h2.2]
    tauto
  · refine ⟨hb, ⟨[], by simp⟩, ?_⟩
    have hx : steps[steps.idxOf (x, a, b)]? = some (x, a, b) := by
      rw [List.getElem?_eq_getElem (List.idxOf_lt_length_iff.2 h'.2), List.getElem_idxOf]
    obtain ⟨ha, hb'⟩ := hb _ _ _ _ hx
    exact answers_at F hi hl h1 h2 hx ha hb'
  · have hx : (steps ++ [(x, a, b)])[steps.length]? = some (x, a, b) := by simp
    have ha := h1.1.choose_spec.2.lt
    have hb' := h2.1.choose_spec.2.lt
    refine ⟨?_, ⟨_, rfl⟩, answers_at F hi hl (h1.more _) (h2.more _) hx ha hb'⟩
    intro i y c d hy
    rcases lt_trichotomy i steps.length with hi | hi | hi
    · rw [List.getElem?_append_left hi] at hy
      exact hb i y c d hy
    · subst hi
      rw [hx] at hy
      simp only [Option.some.injEq, Prod.mk.injEq] at hy
      omega
    · rw [List.getElem?_eq_none (by simp; omega)] at hy
      simp at hy

theorem solve_right (F : Faithful look Inv sem below size) (share : Bool) : ∀ (depth : ℕ) (s : S)
    (solved : Solved S (Term P)), Inv s → size s ≤ depth → Right Inv sem below solved →
    Right Inv sem below (solve look share depth s solved).1 ∧
      (∃ more, (solve look share depth s solved).1.steps = solved.steps ++ more) ∧
      Answers sem below (solve look share depth s solved).1.steps
        (solve look share depth s solved).2 s := by
  classical
  intro depth
  induction depth with
  | zero =>
    intro s solved hi hd hr
    rcases hl : look s with _ | _ | ⟨x, one, two⟩
    · rw [solve_fails hl]
      exact ⟨hr, ⟨[], by simp⟩, ⟨∅, by simp, .fail⟩, fun works =>
        iff_of_false (decidesAt_zero _ _) (F.fails s hi hl works)⟩
    · rw [solve_works hl]
      exact ⟨hr, ⟨[], by simp⟩, ⟨∅, by simp, .work⟩, fun works =>
        iff_of_true (decidesAt_one _ _) (F.works s hi hl works)⟩
    · have := (F.size s x one two hi hl).1
      omega
  | succ depth ih =>
    intro s solved hi hd hr
    rcases hl : look s with _ | _ | ⟨x, one, two⟩
    · rw [solve_fails hl]
      exact ⟨hr, ⟨[], by simp⟩, ⟨∅, by simp, .fail⟩, fun works =>
        iff_of_false (decidesAt_zero _ _) (F.fails s hi hl works)⟩
    · rw [solve_works hl]
      exact ⟨hr, ⟨[], by simp⟩, ⟨∅, by simp, .work⟩, fun works =>
        iff_of_true (decidesAt_one _ _) (F.works s hi hl works)⟩
    · rcases hs : solved.slot s with _ | slot
      · rw [solve_new hl hs]
        dsimp only
        obtain ⟨i1, i2⟩ := F.inv s x one two hi hl
        obtain ⟨s1, s2⟩ := F.size s x one two hi hl
        obtain ⟨r1, ⟨m1, e1⟩, a1⟩ := ih one solved i1 (by omega) hr
        obtain ⟨r2, ⟨m2, e2⟩, a2⟩ := ih two _ i2 (by omega) r1
        have a1 := a1.more m2
        rw [← e2] at a1
        obtain ⟨b3, ⟨m3, e3⟩, a3⟩ := makeStep_right F share hi hl r2.1 a1 a2
        refine ⟨⟨b3, ?_⟩, ⟨m1 ++ (m2 ++ m3), ?_⟩, a3⟩
        · intro s' slot hs' hi'
          dsimp only at hs' ⊢
          by_cases e : s' = s
          · subst e
            rw [Function.update_self, Option.some.injEq] at hs'
            exact hs' ▸ a3
          · rw [Function.update_of_ne e] at hs'
            rw [e3]
            exact (r2.2 s' slot hs' hi').more m3
        · rw [e3, e2, e1]
          simp
      · rw [solve_known hl hs]
        exact ⟨hr, ⟨[], by simp⟩, hr.2 s slot hs hi⟩

theorem planOf_right (F : Faithful look Inv sem below size) (share : Bool) {depth : ℕ} {s : S}
    (hi : Inv s) (hd : size s ≤ depth) :
    let plan := planOf look share depth s
    (∀ works, plan.Decides works ↔ sem s works) ∧
      ∃ used, OnceOnly plan.steps plan.root used ∧ used ⊆ below s := by
  obtain ⟨-, -, ⟨u, hu, ho⟩, h⟩ := solve_right F share depth s
    { steps := [], slot := fun _ => none } hi hd ⟨by simp [Backward], by simp⟩
  exact ⟨h, u, ho, hu⟩

/-- The terms of the steps are those that states are branched on. -/
theorem planOf_terms {S X : Type*} {look : S → Look S X} {Inv : S → Prop} {C : X → Prop}
    (h : ∀ s x a b, Inv s → look s = .branch x a b → C x ∧ Inv a ∧ Inv b) (share : Bool)
    (depth : ℕ) {s : S} (hi : Inv s) : ∀ step ∈ (planOf look share depth s).steps, C step.1 := by
  classical
  suffices ∀ (depth : ℕ) (s : S) (solved : Solved S X), Inv s → (∀ step ∈ solved.steps, C step.1) →
      ∀ step ∈ (solve look share depth s solved).1.steps, C step.1 from
    this depth s _ hi (by simp)
  intro depth
  induction depth with
  | zero =>
    intro s solved _ hs
    rcases hl : look s with _ | _ | ⟨x, one, two⟩
    · rwa [solve_fails hl]
    · rwa [solve_works hl]
    · rw [solve.eq_def]
      simp only [hl]
      rcases solved.slot s with _ | _ <;> exact hs
  | succ depth ih =>
    intro s solved hi hs
    rcases hl : look s with _ | _ | ⟨x, one, two⟩
    · rwa [solve_fails hl]
    · rwa [solve_works hl]
    · rcases e : solved.slot s with _ | slot
      · obtain ⟨hx, h1, h2⟩ := h s x one two hi hl
        have h3 := ih two _ h2 (ih one solved h1 hs)
        rw [solve_new hl e]
        dsimp only
        rw [makeStep]
        split_ifs
        · exact h3
        · exact h3
        · simp only [List.forall_mem_append, List.forall_mem_singleton]
          exact ⟨h3, hx⟩
      · rwa [solve_known hl e]

end Search

end Repyability
