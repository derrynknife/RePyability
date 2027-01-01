import RepyabilityProofs.Law

/-!
# Groups of parts and their formulas

What `modular.Decomposition` calls terms: a part, or a group of terms in series, in parallel or
`k` out of `n`. `Term.values` is `Decomposition._forward`.
-/

namespace Repyability

/-- The kinds of group: `SERIES`, `PARALLEL` and `KOON` in `modular.py`. -/
inductive Kind
  | series
  | parallel
  | koon (k : ℕ)
  deriving DecidableEq

/-- A part, or a group of terms. -/
inductive Term (P : Type*)
  | part (i : P)
  | group (kind : Kind) (members : List (Term P))

/-- Two terms are the same or not. (Nothing that the calculator runs uses this.) -/
noncomputable instance {P : Type*} : DecidableEq (Term P) := Classical.decEq _

/-- How many of its `n` members a group needs: all of them, one, or `k`. -/
def Kind.need : Kind → ℕ → ℕ
  | .series, n => n
  | .parallel, _ => 1
  | .koon k, _ => k

open Classical in
/-- How many of the propositions hold. -/
noncomputable def howMany (l : List Prop) : ℕ := l.countP fun a => decide a

namespace Term

variable {P K : Type*}

/-- A part works if it is among the working ones; a group if as many members work as it needs. -/
noncomputable def Works (works : P → Prop) : Term P → Prop
  | part i => works i
  | group kind members => kind.need members.length ≤ howMany (members.map (Works works))

/-- The parts of a term, as often as they appear in it. -/
def parts : Term P → List P
  | part i => [i]
  | group _ members => (members.map parts).flatten

end Term

section Values

variable {P K : Type*} [CommSemiring K]

/-- One member more of a `k`-out-of-`n` group: `below j` is the chance that exactly `j` of the
members so far work (`j < k`), and `above` that at least `k` do. -/
def oneMore (k : ℕ) (state : (ℕ → K) × K) (r : K × K) : (ℕ → K) × K :=
  (fun j => if j = 0 then state.1 0 * r.2 else state.1 j * r.2 + state.1 (j - 1) * r.1,
   state.2 + state.1 (k - 1) * r.1)

/-- A group's chances of working and of failing, from those of its members, as
`Decomposition._forward` works them out: sums of products, side by side, nothing subtracted. -/
def Kind.values : Kind → List (K × K) → K × K
  | .series, [] => (1, 0)
  | .series, first :: rest => rest.foldl (fun a r => (a.1 * r.1, a.2 + a.1 * r.2)) first
  | .parallel, [] => (0, 1)
  | .parallel, first :: rest => rest.foldl (fun a r => (a.1 + a.2 * r.1, a.2 * r.2)) first
  | .koon k, members =>
    let state := members.foldl (oneMore k) (fun j => if j = 0 then 1 else 0, 0)
    (state.2, ∑ j ∈ Finset.range k, state.1 j)

/-- A term's chances of working and of failing. -/
def Term.values (p q : P → K) : Term P → K × K
  | part i => (p i, q i)
  | group kind members => kind.values (members.map (values p q))

/-- Every group in the term has a member, and every `k` is from 1 to the number of members. -/
def Term.Sound {P : Type*} : Term P → Prop
  | part _ => True
  | group kind members =>
    (members ≠ [] ∧ ∀ k, kind = .koon k → 1 ≤ k ∧ k ≤ members.length) ∧
      ∀ a ∈ members.map Sound, a

end Values

/-! ### Terms, one level at a time -/

/-- What holds of every part, and of a group once it holds of its members, holds of every term. -/
theorem Term.induct {P : Type*} {C : Term P → Prop} (part : ∀ i, C (.part i))
    (group : ∀ kind members, (∀ t ∈ members, C t) → C (.group kind members)) : ∀ t, C t
  | .part i => part i
  | .group kind members => group kind members fun t _ => Term.induct part group t

section Lemmas

variable {P : Type*}

@[simp] theorem howMany_nil : howMany [] = 0 := by simp [howMany]

open Classical in
theorem howMany_cons (a : Prop) (l : List Prop) :
    howMany (a :: l) = howMany l + if a then 1 else 0 := by
  simp [howMany, List.countP_cons]

theorem howMany_append (l l' : List Prop) : howMany (l ++ l') = howMany l + howMany l' := by
  simp [howMany]

theorem howMany_le (l : List Prop) : howMany l ≤ l.length := by
  classical
  exact List.countP_le_length

theorem howMany_perm {l l' : List Prop} (h : l.Perm l') : howMany l = howMany l' := by
  classical
  exact h.countP_eq _

theorem length_le_howMany {X : Type*} {l : List X} {f : X → Prop} :
    l.length ≤ howMany (l.map f) ↔ ∀ t ∈ l, f t := by
  classical
  have h := howMany_le (l.map f)
  rw [List.length_map] at h
  have : howMany (l.map f) = l.length ↔ ∀ t ∈ l, f t := by
    simp [howMany, List.countP_map, List.countP_eq_length]
  rw [← this]
  omega

theorem one_le_howMany {X : Type*} {l : List X} {f : X → Prop} :
    1 ≤ howMany (l.map f) ↔ ∃ t ∈ l, f t := by
  classical
  simp [howMany, Nat.succ_le_iff, List.countP_map, List.countP_pos_iff]

theorem Term.works_part {works : P → Prop} {i : P} : (Term.part i).Works works ↔ works i := by
  rw [Term.Works]

theorem Term.works_group {works : P → Prop} {kind : Kind} {members : List (Term P)} :
    (Term.group kind members).Works works ↔
      kind.need members.length ≤ howMany (members.map (Term.Works works)) := by
  rw [Term.Works]

theorem Term.mem_parts_group {kind : Kind} {members : List (Term P)} {i : P} :
    i ∈ (Term.group kind members).parts ↔ ∃ t ∈ members, i ∈ t.parts := by
  simp [Term.parts]

theorem Term.sound_group {kind : Kind} {members : List (Term P)} :
    (Term.group kind members).Sound ↔
      (members ≠ [] ∧ ∀ k, kind = .koon k → 1 ≤ k ∧ k ≤ members.length) ∧
        ∀ t ∈ members, t.Sound := by
  rw [Term.Sound, List.forall_mem_map]

/-- Whether a term works depends on its parts alone. -/
theorem Term.works_congr {works works' : P → Prop} : ∀ t : Term P,
    (∀ i ∈ t.parts, (works i ↔ works' i)) → (t.Works works ↔ t.Works works') := by
  refine Term.induct (fun i h => ?_) fun kind members ih h => ?_
  · simpa [Term.works_part] using h i (by simp [Term.parts])
  · rw [Term.works_group, Term.works_group]
    have : members.map (Term.Works works) = members.map (Term.Works works') :=
      List.map_congr_left fun t ht =>
        propext (ih t ht fun i hi => h i (Term.mem_parts_group.2 ⟨t, ht, hi⟩))
    rw [this]

end Lemmas

/-! ### The formulas -/

section Formulas

variable {P K : Type*} [DecidableEq P] [CommSemiring K] {U : Finset P} {p q : P → K}

theorem Term.dependsOn (t : Term P) : DependsOn t.Works t.parts.toFinset :=
  fun _ _ h => t.works_congr fun i hi => h i (by simpa using hi)

/-- The parts of a list of terms. -/
def partsOf (ts : List (Term P)) : Finset P := (ts.map Term.parts).flatten.toFinset

theorem howMany_dependsOn (ts : List (Term P)) (E : ℕ → Prop) :
    DependsOn (fun works => E (howMany (ts.map (Term.Works works)))) (partsOf ts) := by
  intro works works' h
  have : ts.map (Term.Works works) = ts.map (Term.Works works') :=
    List.map_congr_left fun t ht => propext (t.works_congr fun i hi => h i (by
      simp only [partsOf, List.mem_toFinset, List.mem_flatten, List.mem_map]
      exact ⟨_, ⟨t, ht, rfl⟩, hi⟩))
  simp only [this]

theorem partsOf_cons (t : Term P) (ts : List (Term P)) :
    partsOf (t :: ts) = t.parts.toFinset ∪ partsOf ts := by
  simp [partsOf]

/-- One member more of a group, independent of those before: the chance that a number of them work
is that of so many without it, or of one fewer with it. -/
theorem Law.howMany_append (L : Law P K) {ts : List (Term P)} {t : Term P}
    (hts : L.whole (partsOf ts)) (ht : L.whole t.parts.toFinset)
    (h : Disjoint (partsOf ts) t.parts.toFinset) (E : ℕ → Prop) :
    L.chance (fun works => E (howMany ((ts ++ [t]).map (Term.Works works)))) =
      L.chance (fun works => E (howMany (ts.map (Term.Works works)))) *
          L.chance (fun works => ¬ t.Works works) +
        L.chance (fun works => E (howMany (ts.map (Term.Works works)) + 1)) *
          L.chance t.Works := by
  rw [← L.and hts ht (howMany_dependsOn ts E) t.dependsOn.not h,
    ← L.and hts ht (howMany_dependsOn ts fun n => E (n + 1)) t.dependsOn h, ← L.or]
  · refine L.congr fun works => ?_
    rw [List.map_append, Repyability.howMany_append]
    by_cases ht : t.Works works <;> simp [howMany_cons, ht]
  · tauto

/-- The members of a group share no part, nothing shared straddles one of them, and `v` gives each
one's chances of working and of failing. -/
structure Independent (L : Law P K) (v : Term P → K × K) (ts : List (Term P)) : Prop where
  once : (ts.map Term.parts).flatten.Nodup
  whole : ∀ t ∈ ts, L.whole t.parts.toFinset
  works : ∀ t ∈ ts, (v t).1 = L.chance t.Works
  fails : ∀ t ∈ ts, (v t).2 = L.chance fun works => ¬ t.Works works

variable {L : Law P K} {v : Term P → K × K}

theorem Independent.partsOf {ts : List (Term P)} (h : ∀ t ∈ ts, L.whole t.parts.toFinset) :
    L.whole (partsOf ts) := by
  induction ts with
  | nil => simpa [Repyability.partsOf] using L.whole_empty
  | cons t ts ih =>
    rw [partsOf_cons]
    exact L.whole_union (h t (by simp)) (ih fun t' ht => h t' (by simp [ht]))

theorem Independent.init {ts : List (Term P)} {t : Term P} (h : Independent L v (ts ++ [t])) :
    Independent L v ts ∧ L.whole (Repyability.partsOf ts) ∧ L.whole t.parts.toFinset ∧
      Disjoint (Repyability.partsOf ts) t.parts.toFinset := by
  have := h.once
  rw [List.map_append, List.flatten_append, List.nodup_append] at this
  have hw : ∀ t' ∈ ts, L.whole t'.parts.toFinset := fun t' ht => h.whole t' (by simp [ht])
  refine ⟨⟨this.1, hw, fun t' ht => h.works t' (by simp [ht]),
    fun t' ht => h.fails t' (by simp [ht])⟩, Independent.partsOf hw, h.whole t (by simp), ?_⟩
  rw [Finset.disjoint_left]
  intro i hi hi'
  exact this.2.2 i (by simpa [Repyability.partsOf] using hi) i (by simpa using hi') rfl

theorem series_values {ts : List (Term P)} (h : Independent L v ts) :
    Kind.values .series (ts.map v) =
      (L.chance fun works => ∀ t ∈ ts, t.Works works,
       L.chance fun works => ¬ ∀ t ∈ ts, t.Works works) := by
  induction ts using List.reverseRecOn with
  | nil => simp [Kind.values, L.true, L.false]
  | append_singleton ts t ih =>
    obtain ⟨h', hw, hw', hd⟩ := h.init
    have ht1 := h.works t (by simp)
    have ht2 := h.fails t (by simp)
    cases ts with
    | nil => simp [Kind.values, ht1, ht2, Prod.ext_iff]
    | cons a ts =>
      have ih := ih h'
      simp only [List.map_cons, Kind.values] at ih
      simp only [List.cons_append, List.map_cons, List.map_append, List.map_nil, Kind.values,
        List.foldl_append, ih, List.foldl_cons, List.foldl_nil, ht1, ht2]
      rw [← List.cons_append]
      have dep := howMany_dependsOn (a :: ts) fun n => (a :: ts).length ≤ n
      simp only [length_le_howMany] at dep
      refine Prod.ext ?_ ?_
      · dsimp only
        rw [← L.and hw hw' dep t.dependsOn hd]
        exact L.congr fun works => by simp only [List.forall_mem_append, List.forall_mem_singleton]
      · dsimp only
        rw [← L.and hw hw' dep t.dependsOn.not hd, ← L.or]
        · refine L.congr fun works => ?_
          simp only [List.forall_mem_append, List.forall_mem_singleton]
          tauto
        · tauto

theorem parallel_values {ts : List (Term P)} (h : Independent L v ts) :
    Kind.values .parallel (ts.map v) =
      (L.chance fun works => ∃ t ∈ ts, t.Works works,
       L.chance fun works => ¬ ∃ t ∈ ts, t.Works works) := by
  induction ts using List.reverseRecOn with
  | nil => simp [Kind.values, L.true, L.false]
  | append_singleton ts t ih =>
    obtain ⟨h', hw, hw', hd⟩ := h.init
    have ht1 := h.works t (by simp)
    have ht2 := h.fails t (by simp)
    cases ts with
    | nil => simp [Kind.values, ht1, ht2, Prod.ext_iff]
    | cons a ts =>
      have ih := ih h'
      simp only [List.map_cons, Kind.values] at ih
      simp only [List.cons_append, List.map_cons, List.map_append, List.map_nil, Kind.values,
        List.foldl_append, ih, List.foldl_cons, List.foldl_nil, ht1, ht2]
      rw [← List.cons_append]
      have dep := howMany_dependsOn (a :: ts) fun n => 1 ≤ n
      simp only [one_le_howMany] at dep
      have e : ∀ works, (∃ t' ∈ (a :: ts) ++ [t], t'.Works works) ↔
          (∃ t' ∈ a :: ts, t'.Works works) ∨ t.Works works := by
        intro works
        simp only [List.mem_append, List.mem_singleton, or_and_right, exists_or, exists_eq_left]
      refine Prod.ext ?_ ?_
      · dsimp only
        rw [← L.and hw hw' dep.not t.dependsOn hd, ← L.or]
        · refine L.congr fun works => ?_
          rw [e]
          generalize (∃ t' ∈ a :: ts, t'.Works works) = A
          generalize t.Works works = B
          tauto
        · exact fun works h1 h2 => h2.1 h1
      · dsimp only
        rw [← L.and hw hw' dep.not t.dependsOn.not hd]
        refine L.congr fun works => ?_
        rw [e]
        generalize (∃ t' ∈ a :: ts, t'.Works works) = A
        generalize t.Works works = B
        tauto

theorem koon_values {ts : List (Term P)} (h : Independent L v ts) {k : ℕ} (hk : 1 ≤ k) :
    Kind.values (.koon k) (ts.map v) =
      (L.chance fun works => k ≤ howMany (ts.map (Term.Works works)),
       L.chance fun works => ¬ k ≤ howMany (ts.map (Term.Works works))) := by
  have key : (ts.map v).foldl (oneMore k) (fun j => if j = 0 then 1 else 0, 0) =
      (fun j => L.chance fun works => howMany (ts.map (Term.Works works)) = j,
       L.chance fun works => k ≤ howMany (ts.map (Term.Works works))) := by
    induction ts using List.reverseRecOn with
    | nil =>
      have hk' : ¬ k ≤ 0 := by omega
      simp only [List.map_nil, List.foldl_nil, howMany_nil, hk', L.false]
      refine Prod.ext (funext fun j => ?_) rfl
      by_cases hj : j = 0
      · simp [hj, L.true]
      · simp [hj, Ne.symm hj, L.false]
    | append_singleton ts t ih =>
      obtain ⟨h', hw, hw', hd⟩ := h.init
      have ht1 := h.works t (by simp)
      have ht2 := h.fails t (by simp)
      rw [List.map_append, List.foldl_append, ih h', List.map_singleton, List.foldl_cons,
        List.foldl_nil, oneMore, ht1, ht2]
      refine Prod.ext (funext fun j => ?_) ?_
      · dsimp only
        rw [L.howMany_append hw hw' hd fun n => n = j]
        rcases j with _ | j
        · simp [L.false]
        · simp
      · dsimp only
        rw [L.howMany_append hw hw' hd fun n => k ≤ n]
        have e : (L.chance fun works => k ≤ howMany (ts.map (Term.Works works)) + 1) =
            (L.chance fun works => k ≤ howMany (ts.map (Term.Works works))) +
              L.chance fun works => howMany (ts.map (Term.Works works)) = k - 1 := by
          rw [← L.or fun works h1 h2 => by omega]
          exact L.congr fun works => by omega
        rw [e, add_mul, ← add_assoc, ← mul_add, L.compl, mul_one]
  rw [Kind.values, key]
  refine Prod.ext rfl ?_
  dsimp only
  clear key
  have : ∀ m, ∑ j ∈ Finset.range m,
      (L.chance fun works => howMany (ts.map (Term.Works works)) = j) =
        L.chance fun works => ¬ m ≤ howMany (ts.map (Term.Works works)) := by
    intro m
    induction m with
    | zero => simp [L.false]
    | succ m ih =>
      rw [Finset.sum_range_succ, ih, ← L.or fun works h1 h2 => by omega]
      exact L.congr fun works => by omega
  exact this k

/-- **A group's formulas are right** wherever its members are independent. -/
theorem Kind.values_eq {kind : Kind} {members : List (Term P)} (h : Independent L v members)
    (hk : ∀ k, kind = .koon k → 1 ≤ k) :
    kind.values (members.map v) = (L.chance (Term.group kind members).Works,
      L.chance fun works => ¬ (Term.group kind members).Works works) := by
  simp only [Term.works_group]
  rcases kind with _ | _ | k
  · simp only [Kind.need, length_le_howMany, series_values h]
  · simp only [Kind.need, one_le_howMany, parallel_values h]
  · simp only [Kind.need, koon_values h (hk k rfl)]

end Formulas

/-- **The groups' formulas are right.** If no part appears twice in a term, its formulas are the
sums over the combinations in which it works, and in which it fails. -/
theorem Term.values_eq {P K : Type*} [CommSemiring K] [DecidableEq P] {U : Finset P} {p q : P → K}
    (hpq : ∀ i ∈ U, p i + q i = 1) {t : Term P} (ht : t.Sound) (once : t.parts.Nodup)
    (hU : ∀ i ∈ t.parts, i ∈ U) :
    t.values p q = (total U p q t.Works, total U p q fun works => ¬ t.Works works) := by
  induction t using Term.induct with
  | part i =>
    have := total_part hpq (hU i (by simp [Term.parts]))
    simp only [Term.values, Term.works_part, this]
  | group kind members ih =>
    rw [Term.sound_group] at ht
    rw [Term.parts] at once
    have ind : Independent (Law.ofParts U p q hpq) (Term.values p q) members := by
      have : ∀ t ∈ members, t.values p q =
          (total U p q t.Works, total U p q fun works => ¬ t.Works works) := fun t h =>
        ih t h (ht.2 t h) ((List.nodup_flatten.1 once).1 _ (List.mem_map_of_mem h))
          fun i hi => hU i (Term.mem_parts_group.2 ⟨t, h, hi⟩)
      exact ⟨once, fun _ _ => trivial, fun t h => by rw [this t h]; rfl,
        fun t h => by rw [this t h]; rfl⟩
    rw [Term.values]
    exact Kind.values_eq ind fun k e => (ht.1.2 k e).1

end Repyability
