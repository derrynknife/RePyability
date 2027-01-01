import RepyabilityProofs.CommonCauseProof

/-!
# Independent causes

`unions_mean`: the outcomes worked out for independent causes are what those do between them.
-/

namespace Repyability

section Fired

variable {P K : Type*} [DecidableEq P] [CommSemiring K]

/-- What a list of independent causes is worth: each fires or does not, and `f` is what the set
that they fail between them is worth. -/
def fired : List (Cause P K) → (Finset P → K) → K
  | [], f => f ∅
  | c :: cs, f => c.fires * fired cs (fun S => f (c.strikes ∪ S)) + c.holds * fired cs f

/-- A group's outcomes are what its independent causes do between them. -/
def SharedCause.Means (g : SharedCause P K) (causes : List (Cause P K)) : Prop :=
  ∀ f : Finset P → K, (g.outcomes.map fun o => o.1 * f o.2).sum = fired causes f

theorem fired_append (cs cs' : List (Cause P K)) (f : Finset P → K) :
    fired (cs ++ cs') f = fired cs fun S => fired cs' fun T => f (S ∪ T) := by
  induction cs generalizing f with
  | nil => simp [fired]
  | cons c cs ih => simp only [List.cons_append, fired, ih, Finset.union_assoc]

theorem unions_append (cs : List (Cause P K)) (c : Cause P K) :
    unions (cs ++ [c]) = ((unions cs).1 ∪ (unions cs).1.image (· ∪ c.strikes), fun T =>
      (if T ∈ (unions cs).1 then (unions cs).2 T * c.holds else 0) +
        ∑ S ∈ (unions cs).1 with S ∪ c.strikes = T, (unions cs).2 S * c.fires) := by
  rw [unions, List.foldl_append]
  rfl

/-- The sets listed for independent causes, and their chances, are what the causes do. -/
theorem unions_sum (cs : List (Cause P K)) (f : Finset P → K) :
    ∑ T ∈ (unions cs).1, (unions cs).2 T * f T = fired cs f := by
  induction cs using List.reverseRecOn generalizing f with
  | nil => simp [unions, fired]
  | append_singleton cs c ih =>
    rw [fired_append]
    simp only [fired, Finset.union_empty]
    rw [← ih, unions_append]
    dsimp only
    generalize (unions cs).1 = sets
    generalize (unions cs).2 = chance
    simp only [add_mul, Finset.sum_add_distrib, mul_add, ite_mul, zero_mul]
    rw [add_comm]
    congr 1
    · -- What the causes before fail, and this one with it.
      simp only [Finset.sum_mul]
      rw [Finset.sum_comm' (t' := sets) (s' := fun S => {S ∪ c.strikes})]
      · refine Finset.sum_congr rfl fun S _ => ?_
        rw [Finset.sum_singleton]
        ring
      · intro T S
        simp only [Finset.mem_union, Finset.mem_image, Finset.mem_filter, Finset.mem_singleton]
        constructor
        · rintro ⟨-, h, e⟩
          exact ⟨e.symm, h⟩
        · rintro ⟨rfl, h⟩
          exact ⟨.inr ⟨S, h, rfl⟩, h, rfl⟩
    · rw [← Finset.sum_filter]
      refine Finset.sum_congr ?_ fun S _ => by ring
      ext T
      simp only [Finset.mem_filter, Finset.mem_union]
      tauto

/-- **Independent causes**: the outcomes worked out for a group are what its causes do. -/
theorem unions_mean (members : Finset P) (causes : List (Cause P K)) :
    (SharedCause.ofIndependent members causes).Means causes := by
  intro f
  rw [← unions_sum, SharedCause.ofIndependent, List.map_map, Finset.sum_map_toList]
  rfl

/-- The chance worked out for no cause at all having fired is the product of theirs of not firing.
(`_no_shock`) -/
theorem unions_none {causes : List (Cause P K)} (h : ∀ c ∈ causes, c.strikes.Nonempty) :
    ∅ ∈ (unions causes).1 ∧ (unions causes).2 ∅ = (causes.map (·.holds)).prod := by
  induction causes using List.reverseRecOn with
  | nil => simp [unions]
  | append_singleton cs c ih =>
    obtain ⟨h1, h2⟩ := ih fun c hc => h c (by simp [hc])
    have hc := h c (by simp)
    rw [unions_append]
    refine ⟨Finset.mem_union_left _ h1, ?_⟩
    have none : (unions cs).1.filter (fun S => S ∪ c.strikes = ∅) = ∅ := by
      refine Finset.filter_eq_empty_iff.2 fun S _ e => ?_
      exact hc.ne_empty (Finset.union_eq_empty.1 e).2
    dsimp only
    rw [none]
    simp [h1, h2]

/-- Such a group is as it should be: its outcomes fail members, and one of them happens. -/
theorem SharedCause.ofIndependent_right {members : Finset P} {causes : List (Cause P K)}
    (h : ∀ c ∈ causes, c.strikes ⊆ members ∧ c.fires + c.holds = 1) :
    (SharedCause.ofIndependent members causes).Right where
  members := by
    have : ∀ T ∈ (unions causes).1, T ⊆ members := by
      induction causes using List.reverseRecOn with
      | nil => simp [unions]
      | append_singleton cs c ih =>
        have ih := ih fun c hc => h c (by simp [hc])
        rw [unions_append]
        intro T hT
        rcases Finset.mem_union.1 hT with hT | hT
        · exact ih T hT
        · obtain ⟨S, hS, rfl⟩ := Finset.mem_image.1 hT
          exact Finset.union_subset (ih S hS) (h c (by simp)).1
    intro o ho
    obtain ⟨T, hT, rfl⟩ := List.mem_map.1 ho
    exact this T (by simpa using hT)
  one := by
    have e := unions_mean members causes fun _ => 1
    simp only [mul_one] at e
    rw [e]
    clear e
    induction causes with
    | nil => rfl
    | cons c cs ih =>
      rw [fired, ih fun c hc => h c (by simp [hc]), mul_one, mul_one]
      exact (h c (by simp)).2

/-- The outcomes of a group add up to what its independent causes, which do the same, do. -/
theorem fired_linear (cs : List (Cause P K)) (f g : Finset P → K) (x : K) :
    fired cs (fun S => x * f S + g S) = x * fired cs f + fired cs g := by
  induction cs generalizing f g with
  | nil => rfl
  | cons c cs ih => simp only [fired, ih]; ring

theorem fired_zero (cs : List (Cause P K)) : fired cs (fun _ => 0) = 0 := by
  induction cs with
  | nil => rfl
  | cons c cs ih => simp only [fired, ih, mul_zero, add_zero]

theorem fired_congr {members : Finset P} {cs : List (Cause P K)}
    (h : ∀ c ∈ cs, c.strikes ⊆ members) {f g : Finset P → K} (hfg : ∀ S ⊆ members, f S = g S) :
    fired cs f = fired cs g := by
  induction cs generalizing f g with
  | nil => exact hfg ∅ (Finset.empty_subset _)
  | cons c cs ih =>
    have ih := @ih fun c hc => h c (by simp [hc])
    rw [fired, fired, ih hfg, ih fun S hS => hfg _ (Finset.union_subset (h c (by simp)) hS)]

/-- The chance that independent causes fail nothing outside `T` between them: that of every other
one not firing. -/
theorem fired_within (T : Finset P) {cs : List (Cause P K)} (h : ∀ c ∈ cs, c.fires + c.holds = 1) :
    fired cs (fun S => if S ⊆ T then 1 else 0) =
      (cs.map fun c => if c.strikes ⊆ T then 1 else c.holds).prod := by
  induction cs with
  | nil => simp [fired]
  | cons c cs ih =>
    have ih := ih fun c hc => h c (by simp [hc])
    rw [fired, ih, List.map_cons, List.prod_cons]
    by_cases hc : c.strikes ⊆ T
    · simp only [Finset.union_subset_iff, hc, true_and, ite_true, ih]
      rw [← add_mul, h c (by simp)]
    · simp only [Finset.union_subset_iff, hc, false_and, ite_false, fired_zero, mul_zero, zero_add]

end Fired

end Repyability
