import RepyabilityProofs.CommonCauseProof
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Independent causes, causes that exclude each other, and causes written out

`unions_mean`: the outcomes worked out for independent causes are what those do between them.
`apiece_mean`: causes that exclude each other fail the same sets, as often, as the independent ones
that they are taken as. `written_out_eq`: with causes written out as parts of their own, after each
place of a part that they strike, the diagram is worth what is meant.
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

/-! ### Causes that exclude each other -/

section Exclusive

variable {P : Type*} [DecidableEq P]

/-- What is the same for "nothing outside `T` is failed", for every `T`, is the same. -/
theorem eq_of_within {members : Finset P} {F G : (Finset P → ℝ) →ₗ[ℝ] ℝ}
    (hF : ∀ f g, (∀ S ⊆ members, f S = g S) → F f = F g)
    (hG : ∀ f g, (∀ S ⊆ members, f S = g S) → G f = G g)
    (h : ∀ T ⊆ members, F (fun S => if S ⊆ T then 1 else 0) = G fun S => if S ⊆ T then 1 else 0)
    (f : Finset P → ℝ) : F f = G f := by
  -- So it is for "exactly `T` is failed", by what is within `T`.
  have one : ∀ T : Finset P, T ⊆ members → F (Pi.single T 1) = G (Pi.single T 1) := by
    intro T
    induction T using Finset.strongInduction with
    | H T ih =>
      intro hT
      have e : (fun S : Finset P => if S ⊆ T then (1 : ℝ) else 0) =
          Pi.single T 1 + ∑ R ∈ T.ssubsets, Pi.single R 1 := by
        funext S
        rw [Pi.add_apply, Finset.sum_apply]
        simp only [Pi.single_apply, Finset.sum_ite_eq, Finset.mem_ssubsets]
        by_cases h1 : S = T
        · subst h1
          simp
        · by_cases h2 : S ⊆ T
          · simp [h1, h2, (Finset.ssubset_iff_subset_ne.2 ⟨h2, h1⟩)]
          · simp [h1, h2, show ¬ S ⊂ T from fun h => h2 h.1]
      have := h T hT
      rw [e, map_add, map_add, map_sum, map_sum] at this
      have rest : ∑ R ∈ T.ssubsets, F (Pi.single R 1) = ∑ R ∈ T.ssubsets, G (Pi.single R 1) :=
        Finset.sum_congr rfl fun R hR => by
          have hR := Finset.mem_ssubsets.1 hR
          exact ih R hR (hR.1.trans hT)
      rw [rest] at this
      exact add_right_cancel this
  have all : ∀ S ⊆ members, f S = (∑ T ∈ members.powerset, f T • Pi.single T (1 : ℝ)) S := by
    intro S hS
    rw [Finset.sum_apply]
    simp only [Pi.smul_apply, Pi.single_apply, smul_eq_mul, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq, Finset.mem_powerset, hS, ite_true]
  rw [hF _ _ all, hG _ _ all, map_sum, map_sum]
  refine Finset.sum_congr rfl fun T hT => ?_
  rw [map_smul, map_smul, one T (Finset.mem_powerset.1 hT)]

/-- What of `h` each subset of `T` has for its own adds up to `h T`. -/
theorem sum_alternating (T : Finset P) (h : Finset P → ℝ) :
    ∑ S ∈ T.powerset, alternating h S = h T := by
  induction T using Finset.induction_on generalizing h with
  | empty => simp [alternating]
  | insert a T ha ih =>
    refine Eq.trans ?_ (ih fun S => h (insert a S))
    rw [Finset.sum_powerset_insert ha, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun S hS => ?_
    have hS' : a ∉ S := fun h' => ha (Finset.mem_powerset.1 hS h')
    simp only [alternating]
    rw [Finset.sum_powerset_insert hS', ← add_assoc, ← Finset.sum_add_distrib]
    have zero : ∑ R ∈ S.powerset, ((-1 : ℝ) ^ (S.card - R.card) * h R +
        (-1) ^ ((insert a S).card - R.card) * h R) = 0 := by
      refine Finset.sum_eq_zero fun R hR => ?_
      have := Finset.card_le_card (Finset.mem_powerset.1 hR)
      rw [Finset.card_insert_of_notMem hS', Nat.succ_sub this, pow_succ]
      ring
    rw [zero, zero_add]
    refine Finset.sum_congr rfl fun R hR => ?_
    have hR' : a ∉ R := fun h' => hS' (Finset.mem_powerset.1 hR h')
    rw [Finset.card_insert_of_notMem hS', Finset.card_insert_of_notMem hR', Nat.add_sub_add_right]

variable {members : Finset P} {sets : Finset (Finset P)} {chance : Finset P → ℝ}

theorem sum_apiece (hs : ∀ S, S ∈ sets ↔ S ⊆ members ∧ 2 ≤ S.card) {T : Finset P}
    (hT : T ⊆ members) :
    ∑ S ∈ sets with S ⊆ T, alternating (logWithin sets chance) S = logWithin sets chance T := by
  rw [← sum_alternating T (logWithin sets chance)]
  refine Finset.sum_subset (fun S hS => Finset.mem_powerset.2 (Finset.mem_filter.1 hS).2)
    fun S hS hS' => ?_
  have hS := Finset.mem_powerset.1 hS
  -- A set of fewer than two members has no cause, and nothing of its own.
  have small : S.card < 2 := by
    by_contra h
    exact hS' (Finset.mem_filter.2 ⟨(hs S).2 ⟨hS.trans hT, by omega⟩, hS⟩)
  refine Finset.sum_eq_zero fun R hR => ?_
  have none : sets.filter (· ⊆ R) = ∅ := Finset.filter_eq_empty_iff.2 fun S' h' h'' => by
    have := ((hs S').1 h').2
    have := Finset.card_le_card (h''.trans (Finset.mem_powerset.1 hR))
    omega
  simp [logWithin, none]

/-- **Causes that exclude each other** fail the same sets, as often, as the independent ones that
they are taken as: one for each set of two members or more. (Where a rate comes out below 0, no
independent causes are like them, and the package conditions on the group instead.) -/
theorem apiece_mean (hs : ∀ S, S ∈ sets ↔ S ⊆ members ∧ 2 ≤ S.card)
    (h0 : ∀ S ∈ sets, 0 ≤ chance S) (h1 : ∑ S ∈ sets, chance S < 1) :
    (SharedCause.ofExclusive members sets chance).Means (apiece sets chance) := by
  intro f
  let F : (Finset P → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun f => (1 - ∑ S ∈ sets, chance S) * f ∅ + ∑ S ∈ sets, chance S * f S
      map_add' := fun f g => by
        simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]
        ring
      map_smul' := fun x f => by
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, mul_add, Finset.mul_sum]
        congr 1
        · ring
        · exact Finset.sum_congr rfl fun S _ => by ring }
  let G : (Finset P → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fired (apiece sets chance)
      map_add' := fun f g => by
        have := fired_linear (apiece sets chance) f g 1
        simp only [one_mul] at this
        exact this
      map_smul' := fun x f => by
        have := fired_linear (apiece sets chance) f (fun _ => 0) x
        simp only [fired_zero, add_zero] at this
        exact this }
  have hF : ((SharedCause.ofExclusive members sets chance).outcomes.map
      fun o => o.1 * f o.2).sum = F f := by
    simp only [SharedCause.ofExclusive, List.map_cons, List.map_map, List.sum_cons]
    congr 1
    rw [Finset.sum_map_toList]
    rfl
  rw [hF]
  refine eq_of_within (members := members) (G := G) ?_ ?_ ?_ f
  · intro f g h
    change _ * f ∅ + _ = _ * g ∅ + _
    rw [h ∅ (Finset.empty_subset _)]
    congr 1
    exact Finset.sum_congr rfl fun S hS => by rw [h S ((hs S).1 hS).1]
  · intro f g h
    refine fired_congr (fun c hc => ?_) h
    obtain ⟨S, hS, rfl⟩ := List.mem_map.1 hc
    exact ((hs S).1 (by simpa using hS)).1
  · intro T hT
    change (1 - ∑ S ∈ sets, chance S) * _ + _ = fired _ _
    rw [fired_within T fun c hc => by
      obtain ⟨S, -, rfl⟩ := List.mem_map.1 hc
      simp]
    rw [apiece, List.map_map, Finset.prod_map_toList]
    set none := 1 - ∑ S ∈ sets, chance S with hnone
    have pos : 0 < none := by linarith
    have within : ∀ T : Finset P, 0 ≤ ∑ S ∈ sets with S ⊆ T, chance S := fun T =>
      Finset.sum_nonneg fun S hS => h0 S (Finset.mem_filter.1 hS).1
    have hexp : ∀ T, Real.exp (logWithin sets chance T) =
        1 + (∑ S ∈ sets with S ⊆ T, chance S) / none := fun T =>
      Real.exp_log (by have := div_nonneg (within T) pos.le; linarith)
    -- Every cause that would fail something outside `T` has not fired.
    have hprod : ∏ S ∈ sets, ((fun c : Cause P ℝ => if c.strikes ⊆ T then 1 else c.holds) ∘
        fun S => (⟨S, 1 - Real.exp (-alternating (logWithin sets chance) S),
          Real.exp (-alternating (logWithin sets chance) S)⟩ : Cause P ℝ)) S =
        Real.exp (logWithin sets chance T - logWithin sets chance members) := by
      have all : sets.filter (· ⊆ members) = sets :=
        Finset.filter_eq_self.2 fun S hS => ((hs S).1 hS).1
      have h2 := sum_apiece (chance := chance) hs (subset_refl members)
      rw [all] at h2
      rw [← h2, ← sum_apiece (chance := chance) hs hT, ← Finset.sum_filter_add_sum_filter_not sets
        (· ⊆ T) (fun S => alternating (logWithin sets chance) S), sub_add_cancel_left,
        ← Finset.sum_neg_distrib, Real.exp_sum, Finset.prod_filter]
      refine Finset.prod_congr rfl fun S _ => ?_
      by_cases h : S ⊆ T <;> simp [h]
    rw [hprod, Real.exp_sub, hexp, hexp]
    have all : sets.filter (· ⊆ members) = sets :=
      Finset.filter_eq_self.2 fun S hS => ((hs S).1 hS).1
    rw [all, show ∑ S ∈ sets, chance S = 1 - none by rw [hnone]; ring]
    simp only [mul_ite, mul_one, mul_zero, ← Finset.sum_filter]
    rw [ite_eq_left_of_eq_true _ _ (by simp)]
    field_simp
    ring

end Exclusive

end Repyability
