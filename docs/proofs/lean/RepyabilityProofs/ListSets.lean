import RepyabilityProofs.Calculate
import RepyabilityProofs.CutSetsProof

/-!
# The calculator's lists of minimal path sets and cut sets

Written apart from how RePyability lists them (`CutSets.lean`): it goes through the vertices in a
topological order and keeps, for each, the minimal sets of parts that reach it (or, for cut sets,
that stop it from being reached). A set of parts is a whole number: part `i` is in it if bit `i` is
1. `listSets_eq` says that what it ends with is every minimal set, each once.
-/

namespace Repyability

/-- Every part of `a` is in `b`. -/
def within (a b : ℕ) : Bool := a &&& b == a

/-- Add a set to a list of minimal ones: not if one of them is within it, and then without those
that it is within. -/
def addMinimal (sets : List ℕ) (m : ℕ) : List ℕ :=
  if sets.any (within · m) then sets else m :: sets.filter fun a => !within m a

def minimals (sets : List ℕ) : List ℕ := sets.foldl addMinimal []

/-- The minimal sets that have one of `k` or more of the families; or none if there are more than
`cap` to look through at some step. -/
def atLeast (cap : ℕ) : ℕ → List (List ℕ) → Option (List ℕ)
  | 0, _ => some [0]
  | _ + 1, [] => some []
  | k + 1, F :: rest => do
    let with_ ← atLeast cap k rest
    let without ← atLeast cap (k + 1) rest
    if cap < F.length * with_.length + without.length then none
    else some (minimals ((F.flatMap fun a => with_.map (a ||| ·)) ++ without))

section Pass

variable {V : Type*} [DecidableEq V]

/-- The families of what feeds a target: the input's (always reached), and those of the vertices
`before` that do. -/
def feeding (D : Diagram V ℕ) (paths : Bool) (before : List V) (table : V → List ℕ)
    (w : Target V) : List (List ℕ) :=
  (if .input ∈ D.pred w then [if paths then [0] else []] else []) ++
    (before.filter fun u => .vertex u ∈ D.pred w).map table

/-- How many of those it takes: to reach a target its `k`, and to stop it enough to leave fewer. -/
def needed (D : Diagram V ℕ) (paths : Bool) (w : Target V) : ℕ :=
  if paths then D.k w else (D.pred w).card + 1 - D.k w

/-- Go through the vertices still to come. -/
def listFrom (D : Diagram V ℕ) (paths : Bool) (cap : ℕ) :
    List V → List V → (V → List ℕ) → Option (List ℕ)
  | [], before, table => atLeast cap (needed D paths .output) (feeding D paths before table .output)
  | v :: later, before, table => do
    let fed ← atLeast cap (needed D paths (.vertex v)) (feeding D paths before table (.vertex v))
    let own := 2 ^ D.part v
    let sets := minimals (if paths then fed.map (own ||| ·) else own :: fed)
    listFrom D paths cap later (v :: before) fun u => if u = v then sets else table u

/-- **The lists**: the minimal path sets (`paths`) or cut sets of a diagram, from a topological
order of its vertices; or none where there are too many. -/
def listSets (D : Diagram V ℕ) (paths : Bool) (cap : ℕ) (order : List V) : Option (List ℕ) :=
  listFrom D paths cap order [] fun _ => []

end Pass

/-! ### What a list of sets says -/

/-- Every part of some set of the list is one of those that `works` has. -/
def Has (sets : List ℕ) (works : ℕ → Prop) : Prop := ∃ m ∈ sets, ∀ i, m.testBit i → works i

/-- No set of the list is within another, or there twice. -/
def Apiece (sets : List ℕ) : Prop := sets.Pairwise fun a b => ¬ within a b ∧ ¬ within b a

theorem within_iff {a b : ℕ} : within a b ↔ ∀ i, a.testBit i → b.testBit i := by
  simp only [within, beq_iff_eq]
  constructor
  · intro h i hi
    rw [← h, Nat.testBit_and, Bool.and_eq_true] at hi
    exact hi.2
  · intro h
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_and]
    have := h i
    cases ha : a.testBit i <;> simp_all

theorem within_self (a : ℕ) : within a a := within_iff.2 fun _ h => h

theorem Apiece.eq_of_within {sets : List ℕ} (h : Apiece sets) {a b : ℕ} (ha : a ∈ sets)
    (hb : b ∈ sets) (hab : within a b) : a = b := by
  induction sets with
  | nil => simp at ha
  | cons c l ih =>
    obtain ⟨h1, h2⟩ := List.pairwise_cons.1 h
    rcases List.mem_cons.1 ha with ea | ha' <;> rcases List.mem_cons.1 hb with eb | hb'
    · exact ea.trans eb.symm
    · exact absurd hab (ea ▸ (h1 b hb').1)
    · exact absurd hab (eb ▸ (h1 a ha').2)
    · exact ih h2 ha' hb'

theorem has_addMinimal {sets : List ℕ} {m : ℕ} {works : ℕ → Prop} :
    Has (addMinimal sets m) works ↔ Has sets works ∨ ∀ i, m.testBit i → works i := by
  unfold addMinimal
  split_ifs with hs
  · refine ⟨.inl, fun h' => h'.elim id fun hm => ?_⟩
    obtain ⟨a, ha, h⟩ := List.any_eq_true.1 hs
    exact ⟨a, ha, fun i hi => hm i (within_iff.1 h i hi)⟩
  · constructor
    · rintro ⟨a, ha, h⟩
      rcases List.mem_cons.1 ha with rfl | ha
      · exact .inr h
      · exact .inl ⟨a, (List.mem_filter.1 ha).1, h⟩
    · rintro (⟨a, ha, h⟩ | h)
      · by_cases hm : within m a
        · exact ⟨m, List.mem_cons_self, fun i hi => h i (within_iff.1 hm i hi)⟩
        · exact ⟨a, List.mem_cons_of_mem _ (List.mem_filter.2 ⟨ha, by simpa using hm⟩), h⟩
      · exact ⟨m, List.mem_cons_self, h⟩

theorem apiece_addMinimal {sets : List ℕ} (h : Apiece sets) (m : ℕ) :
    Apiece (addMinimal sets m) := by
  unfold addMinimal
  split_ifs with hm
  · exact h
  · refine List.pairwise_cons.2 ⟨fun a ha => ?_, h.filter _⟩
    obtain ⟨ha, h'⟩ := List.mem_filter.1 ha
    exact ⟨by simpa using h', fun h'' => hm (List.any_eq_true.2 ⟨a, ha, h''⟩)⟩

theorem has_foldl {works : ℕ → Prop} : ∀ {l sets : List ℕ},
    Has (l.foldl addMinimal sets) works ↔ Has sets works ∨ Has l works := by
  intro l
  induction l with
  | nil => intro sets; simp [Has]
  | cons m l ih =>
    intro sets
    rw [List.foldl_cons, ih, has_addMinimal, or_assoc]
    refine or_congr_right ?_
    simp [Has]

theorem has_minimals {l : List ℕ} {works : ℕ → Prop} : Has (minimals l) works ↔ Has l works := by
  rw [minimals, has_foldl]
  simp [Has]

theorem apiece_minimals (l : List ℕ) : Apiece (minimals l) := by
  suffices ∀ sets, Apiece sets → Apiece (l.foldl addMinimal sets) from this [] List.Pairwise.nil
  induction l with
  | nil => exact fun _ h => h
  | cons m l ih => exact fun sets h => ih _ (apiece_addMinimal h m)

theorem or_bits {a b : ℕ} {works : ℕ → Prop} : (∀ i, (a ||| b).testBit i → works i) ↔
    (∀ i, a.testBit i → works i) ∧ ∀ i, b.testBit i → works i := by
  simp only [Nat.testBit_or, Bool.or_eq_true]
  exact ⟨fun h => ⟨fun i hi => h i (.inl hi), fun i hi => h i (.inr hi)⟩,
    fun h i hi => hi.elim (h.1 i) (h.2 i)⟩

theorem atLeast_right {cap : ℕ} {families : List (List ℕ)} : ∀ {k : ℕ} {sets : List ℕ},
    atLeast cap k families = some sets → Apiece sets ∧
      ∀ works, Has sets works ↔ k ≤ howMany (families.map fun F => Has F works) := by
  induction families with
  | nil =>
    rintro (_ | k) sets h
    · obtain rfl : [0] = sets := by simpa [atLeast] using h
      simp [Apiece, Has]
    · obtain rfl : [] = sets := by simpa [atLeast] using h
      simp [Apiece, Has, howMany]
  | cons F rest ih =>
    rintro (_ | k) sets h
    · obtain rfl : [0] = sets := by simpa [atLeast] using h
      simp [Apiece, Has]
    · simp only [atLeast, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨A, hA, B, hB, h⟩ := h
      split_ifs at h
      obtain rfl := Option.some.inj h
      refine ⟨apiece_minimals _, fun works => ?_⟩
      have h1 := (ih hA).2 works
      have h2 := (ih hB).2 works
      have h3 : Has ((F.flatMap fun a => A.map (a ||| ·)) ++ B) works ↔
          (Has F works ∧ Has A works) ∨ Has B works := by
        constructor
        · rintro ⟨m, hm, h⟩
          rcases List.mem_append.1 hm with hm | hm
          · obtain ⟨a, ha, hm⟩ := List.mem_flatMap.1 hm
            obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hm
            have := or_bits.1 h
            exact .inl ⟨⟨a, ha, this.1⟩, b, hb, this.2⟩
          · exact .inr ⟨m, hm, h⟩
        · rintro (⟨⟨a, ha, h⟩, b, hb, h'⟩ | ⟨m, hm, h⟩)
          · exact ⟨a ||| b, List.mem_append_left _ (List.mem_flatMap.2
              ⟨a, ha, List.mem_map.2 ⟨b, hb, rfl⟩⟩), or_bits.2 ⟨h, h'⟩⟩
          · exact ⟨m, List.mem_append_right _ hm, h⟩
      rw [has_minimals, h3, h1, h2, List.map_cons, howMany_cons]
      by_cases hF : Has F works <;> simp only [hF, true_and, false_and, false_or, ite_true,
        ite_false] <;> omega

/-! ### What the pass keeps -/

section Pass

variable {V : Type*} [DecidableEq V] {D : Diagram V ℕ}

/-- What each family stands for: the vertex is reached, or (for cut sets) it is not, `works` being
then the parts that have failed. -/
def Shown (D : Diagram V ℕ) (paths : Bool) (works : ℕ → Prop) (u : Source V) : Prop :=
  seen paths (fun works => D.Reached works u) works

open Classical in
theorem howMany_feeding {paths : Bool} {before : List V} (hn : before.Nodup) {table : V → List ℕ}
    {works : ℕ → Prop} (ht : ∀ u ∈ before, (Has (table u) works ↔ Shown D paths works (.vertex u)))
    {w : Target V} (hw : ∀ u, .vertex u ∈ D.pred w → u ∈ before) :
    howMany ((feeding D paths before table w).map fun F => Has F works) =
      D.among (Shown D paths works) w := by
  have count : ∀ l : List V, l.Nodup → (∀ u ∈ l, u ∈ before) →
      howMany (((l.filter fun u => .vertex u ∈ D.pred w).map table).map fun F => Has F works) =
        ((l.toFinset.filter fun u => .vertex u ∈ D.pred w ∧ Shown D paths works (.vertex u))).card := by
    intro l
    induction l with
    | nil => intro _ _; simp [howMany]
    | cons a l ih =>
      intro hl hb
      obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
      have ih := ih hl fun u hu => hb u (List.mem_cons_of_mem _ hu)
      have ha' := ht a (hb a List.mem_cons_self)
      rw [List.toFinset_cons, Finset.filter_insert]
      by_cases h1 : .vertex a ∈ D.pred w
      · rw [List.filter_cons_of_pos (by simpa using h1), List.map_cons, List.map_cons, howMany_cons,
          ih]
        by_cases h2 : Shown D paths works (.vertex a)
        · rw [ite_eq_left (ha'.2 h2), ite_eq_left ⟨h1, h2⟩,
            Finset.card_insert_of_notMem (by simp [ha])]
        · rw [ite_eq_right (fun h => h2 (ha'.1 h)), ite_eq_right (fun h => h2 h.2)]
          omega
      · rw [List.filter_cons_of_neg (by simpa using h1), ih, ite_eq_right (fun h => h1 h.1)]
  have split : (D.pred w).filter (Shown D paths works) =
      ((D.pred w).filter fun u => u = .input ∧ Shown D paths works u) ∪
        (before.toFinset.filter fun u => .vertex u ∈ D.pred w ∧
          Shown D paths works (.vertex u)).map ⟨.vertex, fun _ _ h => by injection h⟩ := by
    ext (_ | u)
    · simp
    · simp only [Finset.mem_filter, Finset.mem_union, reduceCtorEq, false_and, and_false,
        Finset.mem_map, List.mem_toFinset, false_or]
      constructor
      · exact fun h => ⟨u, ⟨hw u h.1, h⟩, rfl⟩
      · rintro ⟨u', ⟨-, h⟩, e⟩
        have e : u' = u := by injection e
        exact e ▸ h
  rw [Diagram.among, split, Finset.card_union_of_disjoint, Finset.card_map, ← count before hn
    fun _ h => h, feeding, List.map_append, howMany_append]
  · congr 1
    have input : Shown D paths works .input ↔ paths = Bool.true := by
      cases paths
      · simp only [Shown, seen, dual, Bool.false_eq_true, ite_false, iff_false, not_not]
        exact .input
      · exact iff_of_true .input rfl
    by_cases h : .input ∈ D.pred w
    · rw [ite_eq_left h]
      cases paths
      · have e : (D.pred w).filter (fun u => u = .input ∧ Shown D false works u) = ∅ := by
          refine Finset.filter_eq_empty_iff.2 fun u _ h' => ?_
          have := input.1 (h'.1 ▸ h'.2)
          simp at this
        simp [e, Has, howMany]
      · have e : (D.pred w).filter (fun u => u = .input ∧ Shown D true works u) = {.input} := by
          ext u
          simp only [Finset.mem_filter, Finset.mem_singleton]
          exact ⟨fun h' => h'.2.1, fun e => by subst e; exact ⟨h, rfl, input.2 rfl⟩⟩
        simp [e, Has, howMany]
    · rw [ite_eq_right h]
      have e : (D.pred w).filter (fun u => u = .input ∧ Shown D paths works u) = ∅ :=
        Finset.filter_eq_empty_iff.2 fun u hu h' => h (h'.1 ▸ hu)
      simp [e, howMany]
  · rw [Finset.disjoint_left]
    intro u hu hu'
    obtain ⟨v, -, e⟩ := Finset.mem_map.1 hu'
    have := (Finset.mem_filter.1 hu).2.1
    subst this
    simp at e

omit [DecidableEq V] in
/-- Enough of what feeds a target are reached, or enough are not to leave too few. -/
theorem needed_iff {paths : Bool} {works : ℕ → Prop} {w : Target V} :
    needed D paths w ≤ D.among (Shown D paths works) w ↔
      seen paths (fun works => D.k w ≤ D.among (D.Reached works) w) works := by
  classical
  cases paths
  · have := Finset.card_filter_add_card_filter_not (s := D.pred w)
      (D.Reached fun i => ¬ works i)
    have e : D.among (Shown D false works) w =
        ((D.pred w).filter fun u => ¬ D.Reached (fun i => ¬ works i) u).card := by
      unfold Diagram.among
      exact congrArg Finset.card (Finset.filter_congr fun u _ => Iff.rfl)
    have e' : D.among (D.Reached fun i => ¬ works i) w =
        ((D.pred w).filter (D.Reached fun i => ¬ works i)).card := by
      unfold Diagram.among
      congr 1
    simp only [needed, seen, dual, Bool.false_eq_true, ite_false, e, e']
    omega
  · exact Iff.rfl

theorem listFrom_right {paths : Bool} {cap : ℕ} : ∀ {later before : List V} {table : V → List ℕ}
    {sets : List ℕ}, D.Remaining before later → before.Nodup →
    (∀ u ∈ before, ∀ works, (Has (table u) works ↔ Shown D paths works (.vertex u))) →
    listFrom D paths cap later before table = some sets →
      Apiece sets ∧ ∀ works, Has sets works ↔ seen paths D.Works works := by
  intro later
  induction later with
  | nil =>
    intro before table sets hr hn ht h
    obtain ⟨h1, h2⟩ := atLeast_right h
    refine ⟨h1, fun works => ?_⟩
    rw [h2, howMany_feeding hn (fun u hu => ht u hu works) hr, needed_iff]
    exact seen_congr paths (fun _ => Diagram.works_iff.symm) works
  | cons v later ih =>
    intro before table sets hr hn ht h
    simp only [listFrom, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨fed, hf, h⟩ := h
    obtain ⟨-, h2⟩ := atLeast_right hf
    refine ih hr.2.2 (List.nodup_cons.2 ⟨hr.1, hn⟩) (fun u hu works => ?_) h
    by_cases e : u = v
    · subst e
      rw [ite_eq_left rfl]
      have h2 := h2 works
      rw [howMany_feeding hn (fun u hu => ht u hu works) hr.2.1, needed_iff] at h2
      have bit : ∀ i, (2 ^ D.part u).testBit i ↔ i = D.part u := fun i => by
        rw [Nat.testBit_two_pow]
        simp [eq_comm]
      have own : (∀ i, (2 ^ D.part u).testBit i → works i) ↔ works (D.part u) := by
        simp only [bit, forall_eq]
      rw [has_minimals]
      cases paths
      · simp only [Bool.false_eq_true, ite_false]
        have e : Has (2 ^ D.part u :: fed) works ↔ works (D.part u) ∨ Has fed works := by
          simp only [Has, List.mem_cons, exists_eq_or_imp, own]
        rw [e, h2]
        simp only [Shown, seen, dual, Bool.false_eq_true, ite_false, Diagram.reached_vertex]
        tauto
      · simp only [ite_true]
        have e : Has (fed.map (2 ^ D.part u ||| ·)) works ↔ works (D.part u) ∧ Has fed works := by
          simp only [Has, List.mem_map]
          constructor
          · rintro ⟨_, ⟨m, hm, rfl⟩, h⟩
            have := or_bits.1 h
            exact ⟨own.1 this.1, m, hm, this.2⟩
          · rintro ⟨h, m, hm, h'⟩
            exact ⟨_, ⟨m, hm, rfl⟩, or_bits.2 ⟨own.2 h, h'⟩⟩
        rw [e, h2]
        exact Diagram.reached_vertex.symm
    · rw [ite_eq_right e]
      exact ht u ((List.mem_cons.1 hu).resolve_left e) works

omit [DecidableEq V] in
/-- The minimal sets are those of a list that says the same, where none is within another. -/
theorem minPath_of_has {E : (ℕ → Prop) → Prop} {sets : List ℕ} (h1 : Apiece sets)
    (h2 : ∀ works, Has sets works ↔ E works) {S : Finset ℕ} :
    IsMinPath E S ↔ ∃ m ∈ sets, ∀ i, i ∈ S ↔ m.testBit i := by
  -- A set of the list, as a set.
  have bits : ∀ m : ℕ, ∃ T : Finset ℕ, ∀ i, i ∈ T ↔ m.testBit i := fun m =>
    ⟨(Finset.range m).filter fun i => m.testBit i, fun i => by
      simp only [Finset.mem_filter, Finset.mem_range, and_iff_right_iff_imp]
      exact fun h => i.lt_two_pow_self.trans_le (Nat.ge_two_pow_of_testBit h)⟩
  constructor
  · intro h
    obtain ⟨m, hm, hS⟩ := (h2 _).2 h.1
    obtain ⟨T, hT⟩ := bits m
    have : T = S := h.eq_of_subset (fun i hi => hS i ((hT i).1 hi))
      ((h2 _).1 ⟨m, hm, fun i hi => (hT i).2 hi⟩)
    exact ⟨m, hm, this ▸ hT⟩
  · rintro ⟨m, hm, hS⟩
    refine ⟨(h2 _).1 ⟨m, hm, fun i hi => (hS i).2 hi⟩, fun T hT hE => ?_⟩
    obtain ⟨m', hm', h⟩ := (h2 _).2 hE
    -- The one that is within `T` is within `m`, so it is `m`.
    have hw : within m' m := within_iff.2 fun i hi => (hS i).1 (hT.1 (h i hi))
    obtain rfl := h1.eq_of_within hm' hm hw
    exact hT.2 fun i hi => h i ((hS i).1 hi)

/-- **The lists are right**: every minimal path set, or cut set, and nothing else. -/
theorem listSets_eq {order : List V} (h : D.Topological order) {paths : Bool} {cap : ℕ}
    {sets : List ℕ} (hs : listSets D paths cap order = some sets) (S : Finset ℕ) :
    (if paths then IsMinPath D.Works S else IsMinCut D.Works S) ↔
      ∃ m ∈ sets, ∀ i, i ∈ S ↔ m.testBit i := by
  obtain ⟨h1, h2⟩ := listFrom_right h.remaining List.nodup_nil (by simp) hs
  rw [← minPath_of_has h1 h2]
  cases paths
  · exact isMinCut_iff
  · exact Iff.rfl

/-- And each is there once. -/
theorem listSets_nodup {order : List V} (h : D.Topological order) {paths : Bool} {cap : ℕ}
    {sets : List ℕ} (hs : listSets D paths cap order = some sets) : sets.Nodup :=
  (listFrom_right h.remaining List.nodup_nil (by simp) hs).1.imp fun h e =>
    h.1 (by rw [e]; exact within_self _)

end Pass

end Repyability
