import RepyabilityProofs.Reached
import RepyabilityProofs.Total

/-!
# The calculator

It goes through the vertices in a topological order. A state says how many reached predecessors
the output and each vertex still to come have so far (up to its `k`), and which of the parts still
to appear again work. The calculator keeps the total chance of each state.
-/

namespace Repyability

variable {V P K : Type*} [DecidableEq V] [DecidableEq P] [CommSemiring K]

/-- The counts of the vertices still to come and then of the output, and the parts known to work
that are still to appear again. -/
abbrev Counted (P : Type*) := List ℕ × List P

/-- Add up neighbours with equal states. -/
def addUp {S : Type*} [DecidableEq S] : List (S × K) → List (S × K)
  | [] => []
  | [a] => [a]
  | a :: b :: rest =>
    if a.1 = b.1 then addUp ((a.1, a.2 + b.2) :: rest) else a :: addUp (b :: rest)
  termination_by l => l.length

/-- What is still to be decided: the vertices to come and then the output. -/
def toCome (later : List V) : List (Target V) := later.map .vertex ++ [.output]

/-- The state after a vertex whose part works (`on`) or not. `feeds` says, for each target still to
come, whether the vertex feeds it, and its `k`. -/
def nextState (k : ℕ) (x : P) (again : Bool) (feeds : List (Bool × ℕ)) (on : Bool)
    (state : Counted P) : Counted P :=
  (if on && decide (k ≤ state.1.headD 0) then
      List.zipWith (fun f c => if f.1 then min f.2 (c + 1) else c) feeds state.1.tail
    else state.1.tail,
   if on && again then x :: state.2.filter (· ≠ x) else state.2.filter (· ≠ x))

/-- Go through the vertices `todo`; the parts `seen` have been decided. -/
def goThrough (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool) :
    List V → List P → List (Counted P × K) → List (Counted P × K)
  | [], _, states => states
  | v :: later, seen, states =>
    let x := D.part v
    let next := nextState (D.k (.vertex v)) x (decide (x ∈ later.map D.part))
      ((toCome later).map fun w => (decide (.vertex v ∈ D.pred w), D.k w))
    let moved :=
      if x ∈ seen then states.map fun a => (next (decide (x ∈ a.1.2)) a.1, a.2)
      else states.flatMap fun a => [(next true a.1, a.2 * p x), (next false a.1, a.2 * q x)]
    goThrough D p q le later (x :: seen) (addUp (moved.mergeSort fun a b => le a.1 b.1))

/-- **The calculator**: the reliability and the unreliability of a diagram, from a topological
order of its vertices. `le` is any way to sort states; it matters only to the speed. -/
def calculate (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool)
    (order : List V) : K × K :=
  let start : Counted P :=
    ((toCome order).map fun w => if .input ∈ D.pred w then min (D.k w) 1 else 0, [])
  let states := goThrough D p q le order [] [(start, 1)]
  let good := fun a : Counted P × K => decide (D.k .output ≤ a.1.1.headD 0)
  (((states.filter good).map (·.2)).sum, ((states.filter fun a => !good a).map (·.2)).sum)

/-- The check of an order that the program makes: each vertex new, and after its predecessors. -/
def orderedFrom (D : Diagram V P) : List V → List V → Bool
  | before, [] => decide (∀ u ∈ D.pred .output, u = .input ∨ u ∈ before.map .vertex)
  | before, v :: later =>
    decide (v ∉ before) && decide (∀ u ∈ D.pred (.vertex v), u = .input ∨ u ∈ before.map .vertex)
      && orderedFrom D (v :: before) later

/-- The order lists the vertices of the diagram, and is topological. -/
def isOrdered (D : Diagram V P) (order : List V) : Bool :=
  decide (order.toFinset = D.vertices) && orderedFrom D [] order

section Proof

omit [DecidableEq P] in
theorem remaining_of_orderedFrom {D : Diagram V P} {later : List V} : ∀ {before : List V},
    orderedFrom D before later → D.Remaining before later := by
  induction later with
  | nil =>
    intro before h u hu
    simpa using of_decide_eq_true h _ hu
  | cons v l ih =>
    intro before h
    simp only [orderedFrom, Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨h.1.1, fun u hu => by simpa using h.1.2 _ hu, ih h.2⟩

/-! ### What the list of states adds up to -/

/-- The sum over the states of a value for each. -/
def worth (f : Counted P → K) (states : List (Counted P × K)) : K :=
  (states.map fun a => a.2 * f a.1).sum

theorem addUp_sum {S : Type*} [DecidableEq S] (f : S → K) (l : List (S × K)) :
    ((addUp l).map fun a => a.2 * f a.1).sum = (l.map fun a => a.2 * f a.1).sum := by
  induction l using addUp.induct with
  | case1 => simp [addUp]
  | case2 a => simp [addUp]
  | case3 a b rest h ih =>
    rw [addUp, ite_eq_left h, ih]
    simp [h, add_mul, add_assoc]
  | case4 a b rest h ih =>
    rw [addUp, ite_eq_right h, List.map_cons, List.sum_cons, ih]
    simp

/-- The step from a state, as `goThrough` makes it. -/
def step (D : Diagram V P) (v : V) (later : List V) : Bool → Counted P → Counted P :=
  nextState (D.k (.vertex v)) (D.part v) (decide (D.part v ∈ later.map D.part))
    ((toCome later).map fun w => (decide (.vertex v ∈ D.pred w), D.k w))

/-- The value of a state now, from its value `f` at the end. -/
def back (D : Diagram V P) (p q : P → K) (f : Counted P → K) :
    List V → List P → Counted P → K
  | [], _, state => f state
  | v :: later, seen, state =>
    if D.part v ∈ seen then
      back D p q f later (D.part v :: seen) (step D v later (decide (D.part v ∈ state.2)) state)
    else
      p (D.part v) * back D p q f later (D.part v :: seen) (step D v later true state) +
        q (D.part v) * back D p q f later (D.part v :: seen) (step D v later false state)

theorem worth_goThrough (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool)
    (f : Counted P → K) (todo : List V) : ∀ (seen : List P) (states : List (Counted P × K)),
    worth f (goThrough D p q le todo seen states) =
      worth (back D p q f todo seen) states := by
  induction todo with
  | nil => intro seen states; rfl
  | cons v later ih =>
    intro seen states
    rw [goThrough, ih, worth, addUp_sum,
      ((List.mergeSort_perm _ _).map _).sum_eq]
    change ((if D.part v ∈ seen then
      states.map fun a => (step D v later (decide (D.part v ∈ a.1.2)) a.1, a.2)
      else states.flatMap fun a => [(step D v later true a.1, a.2 * p (D.part v)),
        (step D v later false a.1, a.2 * q (D.part v))]).map _).sum = _
    by_cases h : D.part v ∈ seen
    · simp [h, worth, back, Function.comp_def]
    · simp only [h, ite_false, worth, back]
      induction states with
      | nil => simp
      | cons a l ihl =>
        simp only [List.flatMap_cons, List.map_append, List.sum_append, ihl, List.map_cons,
          List.sum_cons, List.map_nil, List.sum_nil]
        ring

/-! ### What a state leads to -/

open Classical in
/-- The system works at the end, from this state, when the parts with `works` work. -/
def Leads (D : Diagram V P) (works : P → Prop) : List V → List P → Counted P → Prop
  | [], _, state => D.k .output ≤ state.1.headD 0
  | v :: later, seen, state =>
    Leads D works later (D.part v :: seen)
      (step D v later (if D.part v ∈ seen then decide (D.part v ∈ state.2)
        else decide (works (D.part v))) state)

/-- The parts still to be decided. -/
def fresh (D : Diagram V P) (later : List V) (seen : List P) : Finset P :=
  (later.map D.part).toFinset \ seen.toFinset

omit [CommSemiring K] in
open Classical in
theorem leads_dependsOn (D : Diagram V P) (later : List V) : ∀ (seen : List P) (state : Counted P),
    DependsOn (fun works => Leads D works later seen state) (fresh D later seen) := by
  induction later with
  | nil => intro seen state works works' _; rfl
  | cons v l ih =>
    intro seen state works works' h
    simp only [Leads]
    have h' : ∀ i ∈ fresh D l (D.part v :: seen), (works i ↔ works' i) := by
      intro i hi
      refine h i ?_
      simp only [fresh, Finset.mem_sdiff, List.mem_toFinset, List.mem_cons, not_or,
        List.map_cons] at hi ⊢
      exact ⟨.inr hi.1, hi.2.2⟩
    by_cases hv : D.part v ∈ seen
    · simp only [hv, ite_true]
      exact ih _ _ _ _ h'
    · have e : decide (works (D.part v)) = decide (works' (D.part v)) := by
        simp [h (D.part v) (by simp [fresh, hv])]
      simp only [hv, ite_false, e]
      exact ih _ _ _ _ h'

open Classical in
theorem back_eq (D : Diagram V P) (p q : P → K) (g : Prop → Prop) (todo : List V) :
    ∀ (seen : List P) (state : Counted P),
    back D p q (fun s => if g (D.k .output ≤ s.1.headD 0) then 1 else 0) todo seen state =
      total (fresh D todo seen) p q fun works => g (Leads D works todo seen state) := by
  induction todo with
  | nil =>
    intro seen state
    simp [back, fresh, Leads]
  | cons v l ih =>
    intro seen state
    by_cases hv : D.part v ∈ seen
    · have : fresh D (v :: l) seen = fresh D l (D.part v :: seen) := by
        ext i
        simp only [fresh, Finset.mem_sdiff, List.mem_toFinset, List.mem_cons, not_or,
          List.map_cons]
        constructor
        · rintro ⟨rfl | h, h'⟩
          · exact absurd hv h'
          · exact ⟨h, fun e => h' (e ▸ hv), h'⟩
        · exact fun h => ⟨.inr h.1, h.2.2⟩
      rw [back, ite_eq_left hv, ih, this]
      simp only [Leads, hv, ite_true]
    · have h' : D.part v ∉ fresh D l (D.part v :: seen) := by simp [fresh]
      have : fresh D (v :: l) seen = insert (D.part v) (fresh D l (D.part v :: seen)) := by
        ext i
        simp only [fresh, Finset.mem_sdiff, List.mem_toFinset, List.mem_cons, not_or,
          List.map_cons, Finset.mem_insert]
        by_cases e : i = D.part v
        · simp [e, hv]
        · simp [e]
      rw [back, ite_eq_right hv, ih, ih, this, total_insert h']
      simp only [Leads, hv, ite_false]
      congr 2 <;> refine total_congr fun works => ?_ <;>
        rw [(leads_dependsOn D l _ _).given_iff h'] <;> simp [given]

/-! ### The states are what is reached -/

omit [CommSemiring K] in
theorem leads_iff (D : Diagram V P) (works : P → Prop) (later : List V) :
    ∀ (done : List V) (seen : List P) (state : Counted P), D.Remaining done later →
      state.1 = (toCome later).map (fun w => min (D.k w) (D.soFar works done w)) →
      (∀ i, i ∈ seen → i ∈ later.map D.part → (i ∈ state.2 ↔ works i)) →
      (Leads D works later seen state ↔ D.Works works) := by
  classical
  induction later with
  | nil =>
    intro done seen state hr hc _
    rw [Leads, hc, Diagram.works_iff_soFar hr]
    simp [toCome]
  | cons v l ih =>
    rintro done seen state ⟨hv, hpred, hr⟩ hc hs
    rw [Leads]
    set on := if D.part v ∈ seen then decide (D.part v ∈ state.2) else decide (works (D.part v))
      with hon
    have on_iff : on = true ↔ works (D.part v) := by
      by_cases h : D.part v ∈ seen
      · simp [hon, h, hs _ h (by simp)]
      · simp [hon, h]
    have reached : (on && decide (D.k (.vertex v) ≤ state.1.headD 0)) = true ↔
        D.Reached works (.vertex v) := by
      rw [Diagram.reached_iff_soFar hpred, Bool.and_eq_true, on_iff, hc]
      simp [toCome]
    refine ih (v :: done) _ _ hr ?_ ?_
    · have ht : state.1.tail =
          (toCome l).map (fun w => min (D.k w) (D.soFar works done w)) := by
        simp [hc, toCome]
      simp only [step, nextState, ht]
      by_cases h : D.Reached works (.vertex v)
      · rw [ite_eq_left (reached.2 h), List.zipWith_map, List.zipWith_self]
        refine List.map_congr_left fun w _ => ?_
        rw [Diagram.soFar_cons hv]
        by_cases hw : Source.vertex v ∈ D.pred w
        · simp only [hw, h]
          simp
          omega
        · simp [hw]
      · rw [ite_eq_right (mt reached.1 h)]
        refine List.map_congr_left fun w _ => ?_
        rw [Diagram.soFar_cons hv]
        simp [h]
    · intro i hi hl
      simp only [step, nextState]
      by_cases e : i = D.part v
      · subst e
        by_cases h : works (D.part v)
        · simp [on_iff.2 h, h, hl]
        · have : on = false := by simpa using mt on_iff.1 h
          simp [this, h]
      · have hi' : i ∈ seen := by simpa [e] using hi
        have := hs i hi' (by simp only [List.map_cons, List.mem_cons]; exact .inr hl)
        split_ifs <;> simp [e, this]

omit [DecidableEq V] [DecidableEq P] in
theorem sum_filter_eq (good : Counted P × K → Bool) (g : Counted P → K)
    (h : ∀ a, (if good a then 1 else 0) = g a.1) (l : List (Counted P × K)) :
    ((l.filter good).map (·.2)).sum = worth g l := by
  induction l with
  | nil => simp [worth]
  | cons a l ih =>
    simp only [worth, List.map_cons, List.sum_cons] at ih ⊢
    rw [← h a]
    by_cases ha : good a
    · simp [ha, ih]
    · simp [ha, ih]

end Proof

omit [DecidableEq P] in
/-- What the program checks is that the order is topological. -/
theorem topological_of_isOrdered {D : Diagram V P} {order : List V} (h : isOrdered D order) :
    D.Topological order := by
  simp only [isOrdered, Bool.and_eq_true, decide_eq_true_eq] at h
  exact (remaining_of_orderedFrom h.2).topological h.1

/-- The right answers as sums over what a state leads to, one part at a time and nothing added up on
the way: slow, but short enough for Lean to work out small diagrams by itself. -/
theorem eq_back {D : Diagram V P} {p q : P → K} {order : List V} (h : D.Topological order) :
    let start : Counted P :=
      ((toCome order).map fun w => if .input ∈ D.pred w then min (D.k w) 1 else 0, [])
    D.reliability p q =
        back D p q (fun s => if D.k .output ≤ s.1.headD 0 then 1 else 0) order [] start ∧
      D.unreliability p q =
        back D p q (fun s => if D.k .output ≤ s.1.headD 0 then 0 else 1) order [] start := by
  have hparts : fresh D order [] = D.parts := by
    ext i
    simp [fresh, Diagram.parts, ← h.all]
  have hstart : ∀ works, Leads D works order []
      ((toCome order).map fun w => if .input ∈ D.pred w then min (D.k w) 1 else 0, []) ↔
      D.Works works := by
    intro works
    refine leads_iff D works order [] _ _ h.remaining ?_ (by simp)
    refine List.map_congr_left fun w _ => ?_
    rw [Diagram.soFar_nil]
    split_ifs <;> simp
  constructor
  · have := back_eq D p q id order []
      ((toCome order).map fun w => if .input ∈ D.pred w then min (D.k w) 1 else 0, [])
    rw [Diagram.reliability, ← hparts, ← total_congr hstart]
    simp only [id] at this
    rw [← this]
    congr 1
    funext s
    by_cases hs : D.k .output ≤ s.1.headD 0 <;> simp only [hs, ite_true, ite_false]
  · have := back_eq D p q Not order []
      ((toCome order).map fun w => if .input ∈ D.pred w then min (D.k w) 1 else 0, [])
    rw [Diagram.unreliability, ← hparts, ← total_congr fun works => not_congr (hstart works),
      ← this]
    congr 1
    funext s
    by_cases hs : D.k .output ≤ s.1.headD 0 <;>
      simp only [hs, not_true_eq_false, not_false_eq_true, ite_true, ite_false]

/-- **The calculator is right**: for every diagram, every topological order of it and any weights,
in any commutative semiring, it gives the sums over every combination. -/
theorem calculate_eq (D : Diagram V P) (p q : P → K) (le : Counted P → Counted P → Bool)
    {order : List V} (h : D.Topological order) :
    calculate D p q le order = (D.reliability p q, D.unreliability p q) := by
  obtain ⟨h1, h2⟩ := eq_back (p := p) (q := q) h
  rw [calculate]
  refine Prod.ext ?_ ?_ <;> dsimp only
  · rw [sum_filter_eq _ (fun s => if D.k .output ≤ s.1.headD 0 then 1 else 0)
      (fun a => by simp), worth_goThrough, h1]
    simp [worth]
  · rw [sum_filter_eq _ (fun s => if D.k .output ≤ s.1.headD 0 then 0 else 1)
      (fun a => by
        by_cases hs : D.k .output ≤ a.1.1.headD 0 <;>
          simp only [hs, decide_true, decide_false, Bool.not_true, Bool.not_false,
            Bool.false_eq_true, ite_true, ite_false]), worth_goThrough, h2]
    simp [worth]

end Repyability
