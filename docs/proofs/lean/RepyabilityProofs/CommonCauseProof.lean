import RepyabilityProofs.CommonCause
import RepyabilityProofs.CutSetsProof

/-!
# Common causes are worked out as they are meant

`common_causes_eq`: conditioning on each group within the smallest group of the diagram that holds
its members gives what conditioning on every combination of every group's outcomes does.
-/

namespace Repyability

/-! ### Sums over lists -/

section Lists

variable {A B K : Type*} [CommSemiring K]

theorem sum_mul_left (l : List A) (f : A → K) (x : K) :
    (l.map fun a => x * f a).sum = x * (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih, mul_add]

theorem sum_swap (l : List A) (l' : List B) (f : A → B → K) :
    (l.map fun a => (l'.map fun b => f a b).sum).sum =
      (l'.map fun b => (l.map fun a => f a b).sum).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih, List.sum_map_add]

theorem sum_flatMap (l : List A) (f : A → List K) :
    (l.flatMap f).sum = (l.map fun a => (f a).sum).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

end Lists

section Chances

variable {P K : Type*} [DecidableEq P] [CommSemiring K] {U : Finset P} {p q : P → K}

omit [DecidableEq P] in
theorem struck_empty (works : P → Prop) : struck ∅ works = works := by
  funext i; simp [struck]

theorem struck_struck (S T : Finset P) (works : P → Prop) :
    struck S (struck T works) = struck (S ∪ T) works := by
  funext i
  simp only [struck, Finset.mem_union, not_or, eq_iff_iff]
  tauto

theorem setTo_sum {S : Finset P} (hpq : ∀ i ∈ U, p i + q i = 1) :
    ∀ i ∈ U, setTo S 0 p i + setTo S 1 q i = 1 := by
  intro i hi
  by_cases h : i ∈ S <;> simp [setTo, h, hpq i hi]

/-- Parts that surely fail are parts that have been failed. -/
theorem total_struck (S : Finset P) (hpq : ∀ i ∈ U, p i + q i = 1) :
    ∀ E : (P → Prop) → Prop, total U (setTo S 0 p) (setTo S 1 q) E =
      total U p q fun works => E (struck S works) := by
  classical
  induction U using Finset.induction_on with
  | empty =>
    intro E
    have : struck S (fun _ => False) = fun _ => False := by funext i; simp [struck]
    simp only [total_empty, this]
  | insert a U ha ih =>
    intro E
    have ih := ih fun i hi => hpq i (Finset.mem_insert_of_mem hi)
    have hpa := hpq a (Finset.mem_insert_self a U)
    rw [total_insert ha, total_insert ha, ih, ih]
    by_cases h : a ∈ S
    · have e : ∀ on works, struck S (given a on works) = given a False (struck S works) := by
        intro on works
        funext i
        by_cases hi : i = a
        · subst hi; simp [struck, given, h]
        · simp [struck, given, hi]
      simp only [e, setTo, h, ite_true, zero_mul, one_mul, zero_add]
      rw [← add_mul, hpa, one_mul]
    · have e : ∀ on works, struck S (given a on works) = given a on (struck S works) := by
        intro on works
        funext i
        by_cases hi : i = a
        · subst hi; simp [struck, given, h]
        · simp [struck, given, hi]
      simp only [e, setTo, h, ite_false]

omit [DecidableEq P] in
theorem DependsOn.struck {E : (P → Prop) → Prop} {A : Finset P} (h : DependsOn E A)
    (S : Finset P) : DependsOn (fun works => E (struck S works)) A := fun _ _ hw =>
  h _ _ fun i hi => and_congr_left fun _ => hw i hi

omit [DecidableEq P] in
theorem DependsOn.struck_iff {E : (P → Prop) → Prop} {A S : Finset P} (h : DependsOn E A)
    (hd : Disjoint S A) (works : P → Prop) : E (Repyability.struck S works) ↔ E works :=
  h _ _ fun _ hi => and_iff_left fun hS => Finset.disjoint_left.1 hd hS hi

/-! ### What is meant, one group at a time -/

theorem combinations_cons_sum (g : SharedCause P K) (gs : List (SharedCause P K))
    (f : Finset P → K) :
    ((combinations (g :: gs)).map fun o => o.1 * f o.2).sum =
      (g.outcomes.map fun o =>
        o.1 * ((combinations gs).map fun c => c.1 * f (o.2 ∪ c.2)).sum).sum := by
  rw [combinations, List.map_flatMap, sum_flatMap]
  congr 1
  refine List.map_congr_left fun o _ => ?_
  rw [← sum_mul_left, List.map_map]
  congr 1
  exact List.map_congr_left fun c _ => by simp [mul_assoc]

variable {gs : List (SharedCause P K)}

@[simp] theorem chanceWith_nil (E : (P → Prop) → Prop) :
    chanceWith U p q [] E = total U p q E := by
  simp [chanceWith, combinations, struck_empty]

/-- One group more: one of its outcomes happens. -/
theorem chanceWith_cons (g : SharedCause P K) (E : (P → Prop) → Prop) :
    chanceWith U p q (g :: gs) E =
      (g.outcomes.map fun o =>
        o.1 * chanceWith U p q gs fun works => E (struck o.2 works)).sum := by
  rw [chanceWith, combinations_cons_sum g gs fun S => total U p q fun works => E (struck S works)]
  simp only [chanceWith, struck_struck]

theorem chanceWith_congr {E F : (P → Prop) → Prop} (h : ∀ works, E works ↔ F works) :
    chanceWith U p q gs E = chanceWith U p q gs F := by
  congr 1
  ext works
  exact h works

theorem chanceWith_or : ∀ {E F : (P → Prop) → Prop}, (∀ works, E works → ¬ F works) →
    chanceWith U p q gs (fun works => E works ∨ F works) =
      chanceWith U p q gs E + chanceWith U p q gs F := by
  intro E F h
  simp only [chanceWith, ← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun o _ => ?_
  rw [total_or fun works => h _, mul_add]

theorem chanceWith_false : chanceWith U p q gs (fun _ => False) = 0 := by
  simp [chanceWith, total_false]

/-- A group that fails none of the parts an event depends on changes nothing. -/
theorem chanceWith_free {g : SharedCause P K} (hg : g.Right) {E : (P → Prop) → Prop} {A : Finset P}
    (h : DependsOn E A) (hd : Disjoint g.members A) :
    chanceWith U p q (g :: gs) E = chanceWith U p q gs E := by
  rw [chanceWith_cons]
  have : ∀ o ∈ g.outcomes, o.1 * chanceWith U p q gs (fun works => E (struck o.2 works)) =
      chanceWith U p q gs E * o.1 := fun o ho => by
    rw [chanceWith_congr (h.struck_iff (Finset.disjoint_of_subset_left (hg.members o ho) hd)),
      mul_comm]
  rw [List.map_congr_left this, sum_mul_left, hg.one, mul_one]

theorem chanceWith_true (hpq : ∀ i ∈ U, p i + q i = 1) (hg : ∀ g ∈ gs, g.Right) :
    chanceWith U p q gs (fun _ => True) = 1 := by
  induction gs with
  | nil => rw [chanceWith_nil, total_true hpq]
  | cons g gs ih =>
    rw [chanceWith_free (hg g (by simp)) (A := ∅) (fun _ _ _ => Iff.rfl) (by simp),
      ih fun g' h => hg g' (by simp [h])]

/-- Events with no group in common are independent. -/
theorem chanceWith_and (hpq : ∀ i ∈ U, p i + q i = 1) (hg : ∀ g ∈ gs, g.Right)
    {A B : Finset P} (hAB : Disjoint A B)
    (hd : ∀ g ∈ gs, Disjoint g.members A ∨ Disjoint g.members B) :
    ∀ {E F : (P → Prop) → Prop}, DependsOn E A → DependsOn F B →
      chanceWith U p q gs (fun works => E works ∧ F works) =
        chanceWith U p q gs E * chanceWith U p q gs F := by
  induction gs with
  | nil =>
    intro E F hE hF
    simp only [chanceWith_nil, total_and hpq hE hF hAB]
  | cons g gs ih =>
    intro E F hE hF
    have ih := @ih (fun g' h => hg g' (by simp [h])) fun g' h => hd g' (by simp [h])
    have hr := hg g (by simp)
    rcases hd g (by simp) with h | h
    · rw [chanceWith_free hr hE h, chanceWith_cons, chanceWith_cons, ← sum_mul_left]
      congr 1
      refine List.map_congr_left fun o ho => ?_
      rw [ih (hE.struck o.2) (hF.struck o.2), chanceWith_congr (hE.struck_iff
        (Finset.disjoint_of_subset_left (hr.members o ho) h)), mul_left_comm]
    · rw [chanceWith_free hr hF h, chanceWith_cons, chanceWith_cons, mul_comm, ← sum_mul_left]
      congr 1
      refine List.map_congr_left fun o ho => ?_
      rw [ih (hE.struck o.2) (hF.struck o.2), chanceWith_congr (hF.struck_iff
        (Finset.disjoint_of_subset_left (hr.members o ho) h))]
      ring

/-- Which groups are taken matters only for those that fail parts an event depends on. -/
theorem chanceWith_filter (hg : ∀ g ∈ gs, g.Right) {A : Finset P} {a b : SharedCause P K → Bool}
    (hab : ∀ g ∈ gs, a g = b g ∨ Disjoint g.members A) :
    ∀ {E : (P → Prop) → Prop}, DependsOn E A →
      chanceWith U p q (gs.filter a) E = chanceWith U p q (gs.filter b) E := by
  induction gs with
  | nil => intro E _; rfl
  | cons g gs ih =>
    intro E hE
    have ih := @ih (fun g' h => hg g' (by simp [h])) fun g' h => hab g' (by simp [h])
    have hr := hg g (by simp)
    have free := fun gs' => chanceWith_free (U := U) (p := p) (q := q) (gs := gs') hr hE
    have step : chanceWith U p q (g :: gs.filter a) E = chanceWith U p q (g :: gs.filter b) E := by
      rw [chanceWith_cons, chanceWith_cons]
      congr 1
      exact List.map_congr_left fun o _ => by rw [ih (hE.struck o.2)]
    rcases hab g (by simp) with h | h
    · rw [List.filter_cons, List.filter_cons, ← h]
      by_cases ha : a g
      · simpa [ha] using step
      · simpa [ha] using ih hE
    · rw [List.filter_cons, List.filter_cons]
      split_ifs <;> simp only [free _ h, ih hE]

/-- Some groups can be taken first, and the others given what those do. -/
theorem chanceWith_split (hpq : ∀ i ∈ U, p i + q i = 1) {a b c : SharedCause P K → Bool}
    (h : ∀ g ∈ gs, c g = (a g || b g) ∧ ¬ (a g ∧ b g)) : ∀ E : (P → Prop) → Prop,
      ((combinations (gs.filter a)).map fun o =>
        o.1 * chanceWith U (setTo o.2 0 p) (setTo o.2 1 q) (gs.filter b) E).sum =
          chanceWith U p q (gs.filter c) E := by
  -- What has been failed is the same as what surely fails.
  have key : ∀ (S : Finset P) (l : List (SharedCause P K)) (E : (P → Prop) → Prop),
      chanceWith U (setTo S 0 p) (setTo S 1 q) l E =
        chanceWith U p q l fun works => E (struck S works) := by
    intro S l E
    simp only [chanceWith, total_struck S hpq, struck_struck]
    simp only [Finset.union_comm S]
  simp only [key]
  induction gs with
  | nil => intro E; simp [combinations, struck_empty]
  | cons g gs ih =>
    intro E
    have ih := ih fun g' h' => h g' (by simp [h'])
    obtain ⟨h1, h2⟩ := h g (by simp)
    rw [List.filter_cons, List.filter_cons, List.filter_cons, h1]
    by_cases ha : a g
    · have hb : b g = false := by simpa [ha] using h2
      simp only [ha, hb, Bool.or_false, ite_true, Bool.false_eq_true, ite_false]
      rw [combinations_cons_sum g _ fun S =>
        chanceWith U p q (gs.filter b) fun works => E (struck S works), chanceWith_cons]
      congr 1
      refine List.map_congr_left fun o _ => ?_
      rw [← ih fun works => E (struck o.2 works)]
      simp only [struck_struck]
    · by_cases hb : b g
      · simp only [ha, hb, Bool.or_true, ite_true, Bool.false_eq_true, ite_false, chanceWith_cons]
        simp only [← sum_mul_left]
        rw [sum_swap]
        congr 1
        refine List.map_congr_left fun o _ => ?_
        rw [← ih fun works => E (struck o.2 works), ← sum_mul_left]
        congr 1
        refine List.map_congr_left fun c' _ => ?_
        simp only [struck_struck, Finset.union_comm o.2]
        ring
      · simpa [ha, hb] using ih E

/-- The chances with common causes: a set of parts is whole if each group has all of its members
`inside` in it, or none of its members. -/
noncomputable def Law.withCauses (U : Finset P) (p q : P → K) (hpq : ∀ i ∈ U, p i + q i = 1)
    (gs : List (SharedCause P K)) (hg : ∀ g ∈ gs, g.Right) (inside : Finset P) : Law P K where
  chance := chanceWith U p q gs
  whole := fun A => A ⊆ inside ∧ ∀ g ∈ gs, Disjoint g.members A ∨ g.members ∩ inside ⊆ A
  whole_empty := ⟨by simp, fun _ _ => .inl (by simp)⟩
  whole_union := fun {A B} hA hB => ⟨Finset.union_subset hA.1 hB.1, fun g h => by
    rcases hA.2 g h with h1 | h1
    · rcases hB.2 g h with h2 | h2
      · exact .inl (Finset.disjoint_union_right.2 ⟨h1, h2⟩)
      · exact .inr (h2.trans Finset.subset_union_right)
    · exact .inr (h1.trans Finset.subset_union_left)⟩
  true := chanceWith_true hpq hg
  false := chanceWith_false
  or := chanceWith_or
  and := fun {E F A B} hA hB hE hF hAB => by
    refine chanceWith_and hpq hg hAB (fun g h => ?_) hE hF
    rcases hA.2 g h with h1 | h1
    · exact .inl h1
    · refine .inr (Finset.disjoint_left.2 fun i hi hiB => ?_)
      exact Finset.disjoint_left.1 hAB (h1 (Finset.mem_inter.2 ⟨hi, hB.1 hiB⟩)) hiB

/-! ### The method -/

theorem conditioned_eq (hpq : ∀ i ∈ U, p i + q i = 1) {a b c : SharedCause P K → Bool}
    (h : ∀ g ∈ gs, c g = (a g || b g) ∧ ¬ (a g ∧ b g)) {f : (P → K) → (P → K) → K × K}
    {E : (P → Prop) → Prop}
    (hf : ∀ p' q' : P → K, (∀ i ∈ U, p' i + q' i = 1) → f p' q' =
      (chanceWith U p' q' (gs.filter b) E, chanceWith U p' q' (gs.filter b) fun works => ¬ E works)) :
    conditioned (gs.filter a) p q f =
      (chanceWith U p q (gs.filter c) E, chanceWith U p q (gs.filter c) fun works => ¬ E works) := by
  rw [← chanceWith_split hpq h, ← chanceWith_split hpq h, conditioned]
  simp only [hf _ _ (setTo_sum hpq)]

/-- `t` holds every member that the diagram has of `g`, which has some. -/
def Within (inside : Finset P) (t : Term P) (g : SharedCause P K) : Prop :=
  (g.members ∩ inside).Nonempty ∧ g.members ∩ inside ⊆ t.parts.toFinset

/-- The groups that some member of a group, or some term of a core, holds. -/
def Below (inside : Finset P) (terms : List (Term P)) (g : SharedCause P K) : Prop :=
  ∃ t ∈ terms, Within inside t g

omit [CommSemiring K] in
/-- A term is whole for the groups that the terms beside it hold, or it holds. -/
theorem whole_of_below {inside : Finset P} {terms : List (Term P)} {t : Term P} (ht : t ∈ terms)
    (hin : t.parts.toFinset ⊆ inside)
    (apart : ∀ t ∈ terms, ∀ t' ∈ terms, t ≠ t' → Disjoint t.parts.toFinset t'.parts.toFinset)
    {g : SharedCause P K} (h : Below inside terms g) :
    Within inside t g ∨ Disjoint g.members t.parts.toFinset := by
  obtain ⟨t', ht', hg⟩ := h
  by_cases e : t = t'
  · exact .inl (e ▸ hg)
  · refine .inr (Finset.disjoint_left.2 fun i hi hi' => ?_)
    exact Finset.disjoint_left.1 (apart t ht t' ht' e) hi'
      (hg.2 (Finset.mem_inter.2 ⟨hi, hin hi'⟩))

open Classical in
/-- One of several terms that share no part, once the groups that none of them holds are settled. -/
theorem term_right (hpq : ∀ i ∈ U, p i + q i = 1) (hg : ∀ g ∈ gs, g.Right) {inside : Finset P}
    {terms : List (Term P)} (hin : ∀ t ∈ terms, t.parts.toFinset ⊆ inside)
    (apart : ∀ t ∈ terms, ∀ t' ∈ terms, t ≠ t' → Disjoint t.parts.toFinset t'.parts.toFinset)
    {t : Term P} (ht : t ∈ terms) {v : K × K}
    (hv : v = (chanceWith U p q (gs.filter fun g => Within inside t g) t.Works,
      chanceWith U p q (gs.filter fun g => Within inside t g) fun works => ¬ t.Works works)) :
    let L := Law.withCauses U p q hpq (gs.filter fun g => Below inside terms g)
      (fun g h => hg g (List.mem_filter.1 h).1) inside
    L.whole t.parts.toFinset ∧
      v = (L.chance t.Works, L.chance fun works => ¬ t.Works works) := by
  intro L
  have side : ∀ g ∈ gs, decide (Within inside t g) = decide (Below inside terms g) ∨
      Disjoint g.members t.parts.toFinset := by
    intro g _
    by_cases hb : Below inside terms g
    · exact (whole_of_below ht (hin t ht) apart hb).imp_left fun h => by simp [h, hb]
    · exact .inl (by simp [hb, show ¬ Within inside t g from fun h => hb ⟨t, ht, h⟩])
  refine ⟨⟨hin t ht, fun g h => ?_⟩, ?_⟩
  · have hb : Below inside terms g := by simpa using (List.mem_filter.1 h).2
    exact (whole_of_below ht (hin t ht) apart hb).symm.imp_right (·.2)
  · rw [hv, chanceWith_filter hg side t.dependsOn, chanceWith_filter hg side t.dependsOn.not]
    rfl

open Classical in
omit [CommSemiring K] in
/-- The groups that a term holds are its own, and those that its members hold. -/
theorem owned_or_below (inside : Finset P) (t : Term P) (g : SharedCause P K) :
    decide (Within inside t g) =
      (decide (Owns inside t g) || decide (Below inside t.members g)) ∧
        ¬ (decide (Owns inside t g) = Bool.true ∧ decide (Below inside t.members g) = Bool.true) := by
  have sub : Below inside t.members g → Within inside t g := by
    rintro ⟨c, hc, h1, h2⟩
    refine ⟨h1, h2.trans fun i hi => ?_⟩
    cases t with
    | part => simp [Term.members] at hc
    | group kind members =>
      exact List.mem_toFinset.2 (Term.mem_parts_group.2 ⟨c, hc, List.mem_toFinset.1 hi⟩)
  have own : Owns inside t g ↔ Within inside t g ∧ ¬ Below inside t.members g := by
    constructor
    · rintro ⟨h1, h2, h3⟩
      exact ⟨⟨h1, h2⟩, fun ⟨c, hc, h⟩ => h3 c hc h.2⟩
    · rintro ⟨⟨h1, h2⟩, h3⟩
      exact ⟨h1, h2, fun c hc h => h3 ⟨c, hc, h1, h⟩⟩
  by_cases h1 : Within inside t g <;> by_cases h2 : Below inside t.members g <;>
    simp_all

open Classical in
/-- **A term is worked out right**: its groups are those that it holds, wherever within it. -/
theorem Term.valuesWith_eq (hg : ∀ g ∈ gs, g.Right) {inside : Finset P}
    {t : Term P} (hU : t.parts.toFinset ⊆ U) (hs : t.Sound) (hn : t.parts.Nodup) (hin : t.parts.toFinset ⊆ inside) :
    ∀ {p q : P → K}, (∀ i ∈ U, p i + q i = 1) →
      t.valuesWith gs inside p q =
        (chanceWith U p q (gs.filter fun g => Within inside t g) t.Works,
         chanceWith U p q (gs.filter fun g => Within inside t g) fun works => ¬ t.Works works) := by
  induction t using Term.induct with
  | part i =>
    intro p q hpq
    rw [Term.valuesWith]
    refine conditioned_eq hpq (fun g _ => owned_or_below inside _ g) fun p' q' h' => ?_
    have none : (gs.filter fun g => decide (Below inside (Term.part i).members g)) = [] := by
      simp [Below, Term.members]
    have := total_part h' (hU (by simp [Term.parts] : i ∈ (Term.part i).parts.toFinset))
    simp only [none, chanceWith_nil, Term.works_part, this]
  | group kind members ih =>
    intro p q hpq
    rw [Term.sound_group] at hs
    have hn' := hn
    rw [Term.parts] at hn'
    have hin' : ∀ t ∈ members, t.parts.toFinset ⊆ inside := fun t ht i hi =>
      hin (List.mem_toFinset.2 (Term.mem_parts_group.2 ⟨t, ht, List.mem_toFinset.1 hi⟩))
    have apart : ∀ t ∈ members, ∀ t' ∈ members, t ≠ t' →
        Disjoint t.parts.toFinset t'.parts.toFinset := fun t ht t' ht' =>
      (Term.apart (Term.members_distinct (Term.sound_group.2 hs) hn).1).apart
        t (by simpa using ht) t' (by simpa using ht')
    rw [Term.valuesWith]
    refine conditioned_eq hpq (fun g _ => owned_or_below inside _ g) fun p' q' h' => ?_
    have sub : ∀ t ∈ members, t.parts.toFinset ⊆ U := fun t ht i hi =>
      hU (List.mem_toFinset.2 (Term.mem_parts_group.2 ⟨t, ht, List.mem_toFinset.1 hi⟩))
    have right := fun t (ht : t ∈ members) => term_right h' hg hin' apart ht
      (ih t ht (sub t ht) (hs.2 t ht)
        ((List.nodup_flatten.1 hn').1 _ (List.mem_map_of_mem ht)) (hin' t ht) h')
    exact Kind.values_eq ⟨hn', fun t ht => (right t ht).1,
      fun t ht => congrArg Prod.fst (right t ht).2, fun t ht => congrArg Prod.snd (right t ht).2⟩
      fun k e => (hs.1.2 k e).1

open Classical in
/-- The steps of a core are worked out right, given what the groups that no term holds do. -/
theorem core_right (hpq : ∀ i ∈ U, p i + q i = 1) (hg : ∀ g ∈ gs, g.Right)
    {terms : Finset (Term P)} (hd : Distinct terms) {plan : Plan (Term P)} {used : Finset P}
    (once : OnceOnly plan.steps plan.root used) (hused : used ⊆ U)
    (hsub : ∀ step ∈ plan.steps, step.1 ∈ terms) :
    let inside := terms.biUnion fun t => t.parts.toFinset
    conditioned (gs.filter fun g => SystemOwns inside terms g) p q (fun p q =>
        plan.valuesBy fun t => t.valuesWith gs inside p q) =
      (chanceWith U p q gs fun works => plan.Decides fun t => t.Works works,
       chanceWith U p q gs fun works => ¬ plan.Decides fun t => t.Works works) := by
  intro inside
  have hin : ∀ t ∈ terms, t.parts.toFinset ⊆ inside := fun t ht =>
    Finset.subset_biUnion_of_mem (fun t : Term P => t.parts.toFinset) ht
  -- The groups that the diagram has members of are the core's, and those that its terms hold.
  have split : ∀ g ∈ gs, decide (g.members ∩ inside).Nonempty =
      (decide (SystemOwns inside terms g) || decide (Below inside terms.toList g)) ∧
        ¬ (decide (SystemOwns inside terms g) = Bool.true ∧
          decide (Below inside terms.toList g) = Bool.true) := by
    intro g _
    have own : SystemOwns inside terms g ↔
        (g.members ∩ inside).Nonempty ∧ ¬ Below inside terms.toList g := by
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨h1, fun ⟨t, ht, h⟩ => h2 t (by simpa using ht) h.2⟩
      · rintro ⟨h1, h2⟩
        exact ⟨h1, fun t ht h => h2 ⟨t, by simpa using ht, h1, h⟩⟩
    have sub : Below inside terms.toList g → (g.members ∩ inside).Nonempty := fun ⟨_, _, h⟩ => h.1
    by_cases h1 : (g.members ∩ inside).Nonempty <;> by_cases h2 : Below inside terms.toList g <;>
      simp_all
  have steps : ∀ p' q' : P → K, ∀ h' : ∀ i ∈ U, p' i + q' i = 1, _ := fun p' q' h' =>
    Plan.valuesBy_eq (Law.withCauses U p' q' h' (gs.filter fun g => Below inside terms.toList g)
      (fun g h => hg g (List.mem_filter.1 h).1) inside) once
      (v := fun t => t.valuesWith gs inside p' q') fun step hs h1 h2 h3 =>
        term_right h' hg (fun t ht => hin t (by simpa using ht))
          (fun t ht t' ht' => (Term.apart hd).apart t (by simpa using ht) t' (by simpa using ht'))
          (by simpa using hsub step hs)
          (Term.valuesWith_eq hg (h3.trans hused) h1 h2 (hin _ (hsub step hs)) h')
  rw [conditioned_eq hpq split (E := fun works => plan.Decides fun t => t.Works works)
    fun p' q' h' => (steps p' q' h').2]
  -- A group that the diagram has no member of changes nothing.
  have dep := once.dependsOn.mono (steps p q hpq).1.1
  have free : ∀ g ∈ gs, decide (g.members ∩ inside).Nonempty = Bool.true ∨
      Disjoint g.members inside := by
    intro g _
    by_cases h : (g.members ∩ inside).Nonempty
    · exact .inl (by simpa using h)
    · exact .inr (Finset.disjoint_iff_inter_eq_empty.2 (Finset.not_nonempty_iff_eq_empty.1 h))
  have all : gs.filter (fun _ => Bool.true) = gs := by simp
  have h1 := chanceWith_filter (U := U) (p := p) (q := q) hg free dep
  have h2 := chanceWith_filter (U := U) (p := p) (q := q) hg free dep.not
  rw [all] at h1 h2
  exact Prod.ext h1 h2

/-- **Each decomposition is worked out right** with common causes, wherever its groups' members
are. -/
theorem Decomposition.valuesWith_eq (hpq : ∀ i ∈ U, p i + q i = 1) (hg : ∀ g ∈ gs, g.Right)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) {d : Decomposition P}
    (h : d.Ready U) :
    d.valuesWith pivot gs p q =
      (chanceWith U p q gs fun works => d.Works works,
       chanceWith U p q gs fun works => ¬ d.Works works) := by
  classical
  cases d with
  | always => simp [valuesWith, Works, chanceWith_true hpq hg, chanceWith_false]
  | one t =>
    have e : (Decomposition.one t).parts = t.parts.toFinset := by simp [parts, terms]
    have hU : t.parts.toFinset ⊆ U := fun i hi => h.2.2 i (List.mem_toFinset.1 hi)
    simp only [valuesWith, e, Works]
    rw [Term.valuesWith_eq hg hU h.1 h.2.1 subset_rfl hpq]
    have free : ∀ g ∈ gs, decide (Within t.parts.toFinset t g) = Bool.true ∨
        Disjoint g.members t.parts.toFinset := by
      intro g _
      by_cases h : (g.members ∩ t.parts.toFinset).Nonempty
      · exact .inl (by simp [Within, h])
      · exact .inr (Finset.disjoint_iff_inter_eq_empty.2 (Finset.not_nonempty_iff_eq_empty.1 h))
    have all : gs.filter (fun _ => Bool.true) = gs := by simp
    rw [chanceWith_filter hg free t.dependsOn, chanceWith_filter hg free t.dependsOn.not, all]
  | paths family =>
    obtain ⟨h1, used, h2, h3⟩ := planOfSets_right hp h.1
    have hU : used ⊆ U := by
      intro i hi
      obtain ⟨t, ht, hi⟩ := Finset.mem_biUnion.1 (h3 hi)
      exact h.2 t ht i (by simpa using hi)
    refine (core_right hpq hg h.1 h2 hU (planOfSets_terms hp)).trans ?_
    simp only [h1, Works]
  | graph plan =>
    obtain ⟨h1, used, hU, h2⟩ := h
    exact core_right hpq hg h1 h2 hU fun step hs => by
      simpa using ⟨step.2.1, step.2.2, hs⟩

end Chances

section Whole

variable {V P K : Type*} [DecidableEq V] [DecidableEq P] [CommSemiring K]

/-- **Common causes are worked out right.** For every valid diagram, however it is decomposed, and
any groups of its parts: conditioning on each group within the smallest group of the diagram that
holds its members gives what conditioning on every combination of every group's outcomes does. -/
theorem common_causes_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    {p q : P → K} (hpq : ∀ i ∈ D.parts, p i + q i = 1) {gs : List (SharedCause P K)}
    (hg : ∀ g ∈ gs, g.Right) :
    d.valuesWith pivot gs p q =
      (chanceWith D.parts p q gs D.Works, chanceWith D.parts p q gs fun works => ¬ D.Works works) := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  rw [Decomposition.valuesWith_eq hpq hg hp h2, chanceWith_congr h1,
    chanceWith_congr fun works => not_congr (h1 works)]

/-- So are they with the parts that always work folded out. -/
theorem fold_common_causes_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P}
    (h : Decomposes D d) {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot)
    (perfect : Finset P) {p q : P → K} (hpq : ∀ i ∈ D.parts, p i + q i = 1)
    {gs : List (SharedCause P K)} (hg : ∀ g ∈ gs, g.Right) :
    let works := fun w : P → Prop => D.Works fun i => i ∈ perfect ∨ w i
    (d.fold perfect).valuesWith pivot gs p q =
      (chanceWith D.parts p q gs works, chanceWith D.parts p q gs fun w => ¬ works w) := by
  intro works
  have key := fold_works_iff hD h perfect
  rw [Decomposition.valuesWith_eq hpq hg hp (fold_right (decomposes_right hD h).2).1,
    chanceWith_congr key, chanceWith_congr fun w => not_congr (key w)]

end Whole

end Repyability
