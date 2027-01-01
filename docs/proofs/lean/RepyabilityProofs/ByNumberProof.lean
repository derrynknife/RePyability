import RepyabilityProofs.ByNumber
import RepyabilityProofs.UnionsProof
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.CharZero.Defs
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-!
# Counting how many members are struck gives what is meant

`struckJust_alike`: the chances of `struckJust` are those with which a group's independent causes
strike each set of its members between them. `byNumber_eq`: the parts decided in turn, with how many
of each group's members are struck counted, give the chance that is meant (`chanceWith`), for any
event, groups and order.
-/

namespace Repyability

/-! ### The chance of each number struck -/

section Struck

variable {P K : Type*} [DecidableEq P] [CommRing K]

/-- The chance that none of the causes has struck. -/
def noneFired (cs : List (Cause P K)) : K := (cs.map (·.holds)).prod

/-- The causes, each of which strikes `x` too. -/
def withToo (x : P) (cs : List (Cause P K)) : List (Cause P K) :=
  cs.map fun c => { c with strikes := insert x c.strikes }

/-- Causes that all strike `x` strike nothing if none fires, and else `x` and what they would have
struck without it. -/
theorem fired_withToo (x : P) (cs : List (Cause P K)) (f : Finset P → K) :
    fired (withToo x cs) f =
      fired cs (fun S => f (insert x S)) + noneFired cs * (f ∅ - f {x}) := by
  induction cs generalizing f with
  | nil => simp [fired, withToo, noneFired]
  | cons c cs ih =>
    have e : ∀ S, insert x c.strikes ∪ insert x S = insert x (c.strikes ∪ S) := fun S => by
      ext i; simp only [Finset.mem_union, Finset.mem_insert]; tauto
    have e' : insert x c.strikes ∪ {x} = insert x c.strikes := by
      ext i; simp only [Finset.mem_union, Finset.mem_insert, Finset.mem_singleton]; tauto
    change c.fires * fired (withToo x cs) _ + c.holds * fired (withToo x cs) f = _
    rw [ih, ih]
    simp only [fired, noneFired, List.map_cons, List.prod_cons, Finset.union_empty, e, e',
      sub_self, mul_zero, add_zero]
    ring

/-- The order that causes are taken in makes no difference. -/
theorem fired_perm {cs cs' : List (Cause P K)} (h : cs.Perm cs') (f : Finset P → K) :
    fired cs f = fired cs' f := by
  induction h generalizing f with
  | nil => rfl
  | cons c _ ih => simp only [fired, ih]
  | swap c d l =>
    simp only [fired]
    have e : ∀ S, d.strikes ∪ (c.strikes ∪ S) = c.strikes ∪ (d.strikes ∪ S) := fun S => by
      ext i; simp only [Finset.mem_union]; tauto
    simp only [e]
    ring
  | trans _ _ h1 h2 => rw [h1, h2]

/-- The causes of `v` given members still to be taken and of any of those in `A`, by the ones in `A`
that they strike. -/
noncomputable def causesOf (holds : ℕ → K) (v : ℕ) (A : Finset P) : List (Cause P K) :=
  A.powerset.toList.map fun S =>
    { strikes := S, fires := 1 - holds (v + S.card), holds := holds (v + S.card) }

omit [DecidableEq P] in
theorem causesOf_within (holds : ℕ → K) (v : ℕ) (A : Finset P) :
    ∀ c ∈ causesOf holds v A, c.strikes ⊆ A := by
  intro c hc
  obtain ⟨S, hS, rfl⟩ := List.mem_map.1 hc
  simpa using hS

omit [DecidableEq P] in
theorem noneFired_causesOf (holds : ℕ → K) (v : ℕ) (A : Finset P) :
    noneFired (causesOf holds v A) =
      ∏ j ∈ Finset.range (A.card + 1), holds (v + j) ^ A.card.choose j := by
  rw [noneFired, causesOf, List.map_map, Finset.prod_map_toList]
  exact congrArg Additive.toMul
    (Finset.sum_powerset_apply_card (α := Additive K) (fun j => .ofMul (holds (v + j))))

/-- One member more is taken: some of the causes hold it. -/
theorem causesOf_insert (holds : ℕ → K) (v : ℕ) {A : Finset P} {x : P} (hx : x ∉ A)
    (f : Finset P → K) :
    fired (causesOf holds v (insert x A)) f =
      fired (causesOf holds v A) fun S =>
        fired (withToo x (causesOf holds (v + 1) A)) fun T => f (S ∪ T) := by
  rw [← fired_append]
  refine fired_perm ?_ f
  have h : (insert x A).powerset.toList.Perm
      (A.powerset.toList ++ A.powerset.toList.map (insert x)) := by
    refine (List.perm_ext_iff_of_nodup (Finset.nodup_toList _) ?_).2 fun S => ?_
    · refine List.Nodup.append (Finset.nodup_toList _) ?_ ?_
      · refine List.Nodup.map_on ?_ (Finset.nodup_toList _)
        intro S hS T hT e
        have hS : x ∉ S := fun h => hx ((by simpa using hS : S ⊆ A) h)
        have hT : x ∉ T := fun h => hx ((by simpa using hT : T ⊆ A) h)
        rw [← Finset.erase_insert hS, e, Finset.erase_insert hT]
      · intro S hS hS'
        obtain ⟨T, -, rfl⟩ := List.mem_map.1 hS'
        exact hx ((by simpa using hS : insert x T ⊆ A) (Finset.mem_insert_self x T))
    · simp only [Finset.mem_toList, Finset.powerset_insert, Finset.mem_union, List.mem_append,
        Finset.mem_image, List.mem_map]
  have h := h.map fun S : Finset P =>
    ({ strikes := S, fires := 1 - holds (v + S.card), holds := holds (v + S.card) } : Cause P K)
  rw [List.map_append, List.map_map] at h
  refine h.trans (List.Perm.of_eq ?_)
  rw [causesOf, causesOf, withToo, List.map_map]
  congr 1
  refine List.map_congr_left fun S hS => ?_
  have hS : x ∉ S := fun h => hx ((by simpa using hS : S ⊆ A) h)
  simp only [Function.comp_apply, Finset.card_insert_of_notMem hS, Nat.add_comm S.card 1,
    Nat.add_assoc]

/-- What causes do, by the set that they strike between them. -/
theorem fired_by_set {members : Finset P} {cs : List (Cause P K)}
    (h : ∀ c ∈ cs, c.strikes ⊆ members) (f : Finset P → K) :
    fired cs f = ∑ S ∈ members.powerset, fired cs (fun T => if T = S then 1 else 0) * f S := by
  have sum : ∀ s : Finset (Finset P), fired cs (fun T => ∑ S ∈ s, if T = S then f S else 0) =
      ∑ S ∈ s, fired cs (fun T => if T = S then 1 else 0) * f S := by
    intro s
    induction s using Finset.induction_on with
    | empty => simp [fired_zero]
    | insert S s hS ih =>
      simp only [Finset.sum_insert hS]
      rw [← ih, mul_comm, ← fired_linear]
      congr 1
      funext T
      by_cases e : T = S <;> simp [e]
  rw [← sum]
  refine fired_congr h fun T hT => ?_
  rw [Finset.sum_ite_eq, ite_eq_left_of_eq_true _ _ (by simpa using hT)]

/-- Sets that hold all of `B` together with a given one of its subsets, `S`. -/
theorem sum_covering {B S : Finset P} (hS : S ⊆ B) (f : ℕ → K) :
    ∑ T ∈ B.powerset, f T.card * (if S ∪ T = B then 1 else 0) =
      ∑ b ∈ Finset.range (B.card + 1),
        ((if B.card ≤ S.card + b then S.card.choose (S.card + b - B.card) else 0 : ℕ) : K) * f b := by
  have hcard := Finset.card_le_card hS
  have hrest : (B \ S).card = B.card - S.card := Finset.card_sdiff_of_subset hS
  simp only [mul_ite, mul_one, mul_zero]
  rw [← Finset.sum_filter]
  have e : B.powerset.filter (fun T => S ∪ T = B) = S.powerset.image (· ∪ (B \ S)) := by
    ext T
    simp only [Finset.mem_filter, Finset.mem_powerset, Finset.mem_image]
    constructor
    · rintro ⟨hT, h⟩
      refine ⟨S ∩ T, Finset.inter_subset_left, ?_⟩
      subst h
      ext i
      have := @hT i
      simp only [Finset.mem_union, Finset.mem_inter, Finset.mem_sdiff]
      tauto
    · rintro ⟨R, hR, rfl⟩
      constructor
      · exact Finset.union_subset (hR.trans hS) Finset.sdiff_subset
      · ext i
        have h1 := @hS i
        have h2 := @hR i
        simp only [Finset.mem_union, Finset.mem_sdiff]
        tauto
  have inj : Set.InjOn (· ∪ (B \ S)) (S.powerset : Set (Finset P)) := by
    intro R hR R' hR' h
    have hR : R ⊆ S := by simpa using hR
    have hR' : R' ⊆ S := by simpa using hR'
    ext i
    have h1 := Finset.ext_iff.1 h i
    have h2 := @hR i
    have h3 := @hR' i
    simp only [Finset.mem_union, Finset.mem_sdiff] at h1
    tauto
  rw [e, Finset.sum_image inj]
  have each : ∀ R ∈ S.powerset, f (R ∪ (B \ S)).card = f (R.card + (B.card - S.card)) := by
    intro R hR
    have hR := Finset.mem_powerset.1 hR
    rw [Finset.card_union_of_disjoint (Finset.disjoint_of_subset_left hR Finset.disjoint_sdiff),
      hrest]
  rw [Finset.sum_congr rfl each,
    Finset.sum_powerset_apply_card (fun r => f (r + (B.card - S.card)))]
  simp only [nsmul_eq_mul]
  have cut : ∑ b ∈ Finset.range (B.card + 1),
      ((if B.card ≤ S.card + b then S.card.choose (S.card + b - B.card) else 0 : ℕ) : K) * f b =
      ∑ b ∈ (Finset.range (B.card + 1)).filter (fun b => B.card ≤ S.card + b),
        (S.card.choose (S.card + b - B.card) : K) * f b := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun b _ => ?_
    split_ifs <;> simp
  rw [cut]
  refine Finset.sum_nbij' (· + (B.card - S.card)) (· - (B.card - S.card)) ?_ ?_ ?_ ?_ ?_
  · intro r hr
    simp only [Finset.mem_filter, Finset.mem_range] at hr ⊢
    omega
  · intro b hb
    simp only [Finset.mem_filter, Finset.mem_range] at hb ⊢
    omega
  · intro r _
    simp
  · intro b hb
    simp only [Finset.mem_filter, Finset.mem_range] at hb
    omega
  · intro r _
    have : S.card + (r + (B.card - S.card)) - B.card = r := by omega
    simp only [this]

/-- No cause has struck any member: none has fired, whatever the one of no member does. -/
theorem noneFired_eq (holds : ℕ → K) (v : ℕ) (A : Finset P) :
    noneFired (causesOf holds v A) =
      fired (causesOf holds v A) (fun S => if S = ∅ then 1 else 0) * holds v := by
  have h := fired_within ∅ (cs := causesOf holds v A) (by
    intro c hc
    obtain ⟨S, -, rfl⟩ := List.mem_map.1 hc
    simp)
  simp only [Finset.subset_empty] at h
  rw [h, noneFired, causesOf, List.map_map, List.map_map, Finset.prod_map_toList,
    Finset.prod_map_toList, ← Finset.mul_prod_erase _ _ (Finset.empty_mem_powerset A),
    ← Finset.mul_prod_erase _ _ (Finset.empty_mem_powerset A), mul_comm]
  simp only [Function.comp_apply, Finset.card_empty, add_zero, ite_true, one_mul]
  congr 1
  refine Finset.prod_congr rfl fun S hS => ?_
  simp [Finset.ne_of_mem_erase hS]

/-- **The chance of each number struck**: the causes of `v` given members still to be taken, and of
any of those in `A`, strike just the ones in `U` of these with the chance worked out. -/
theorem struckJust_eq (holds : ℕ → K) : ∀ (n v : ℕ) (A : Finset P), A.card = n → ∀ U ⊆ A,
    fired (causesOf holds v A) (fun S => if S = U then 1 else 0) = struckJust holds n v U.card := by
  intro n
  induction n with
  | zero =>
    intro v A hA U hU
    obtain rfl := Finset.card_eq_zero.1 hA
    obtain rfl := Finset.subset_empty.1 hU
    simp [causesOf, fired, struckJust]
  | succ n ih =>
    intro v A hA U hU
    by_cases hUA : U = A
    · -- All of those taken: the last of them, `x`, by a cause that holds it.
      subst hUA
      obtain ⟨x, hx⟩ : U.Nonempty := Finset.card_pos.1 (by omega)
      obtain ⟨B, hxB, rfl⟩ : ∃ B, x ∉ B ∧ U = insert x B :=
        ⟨U.erase x, Finset.notMem_erase x U, (Finset.insert_erase hx).symm⟩
      have hB : B.card = n := by rw [Finset.card_insert_of_notMem hxB] at hA; omega
      rw [causesOf_insert holds v hxB, hA, struckJust, ite_eq_right (by omega)]
      have inner : ∀ S ⊆ B, fired (withToo x (causesOf holds (v + 1) B))
          (fun T => if S ∪ T = insert x B then 1 else 0) =
          ∑ b ∈ Finset.range (n + 1),
            ((if n ≤ S.card + b then S.card.choose (S.card + b - n) else 0 : ℕ) : K) *
              struckJust holds n (v + 1) b -
            noneFired (causesOf holds (v + 1) B) * (if S = B then 1 else 0) := by
        intro S hS
        have hxS : x ∉ S := fun h => hxB (hS h)
        rw [fired_withToo]
        have e1 : ¬ S ∪ ∅ = insert x B := fun h => by
          rw [Finset.union_empty] at h
          exact hxS (h ▸ Finset.mem_insert_self x B)
        have e2 : S ∪ {x} = insert x B ↔ S = B := by
          rw [Finset.union_comm, ← Finset.insert_eq]
          constructor
          · intro h
            rw [← Finset.erase_insert hxS, h, Finset.erase_insert hxB]
          · rintro rfl
            rfl
        rw [ite_eq_right e1]
        simp only [e2]
        have e3 : fired (causesOf holds (v + 1) B)
            (fun T => if S ∪ insert x T = insert x B then 1 else 0) =
            fired (causesOf holds (v + 1) B) fun T => if S ∪ T = B then (1 : K) else 0 := by
          refine fired_congr (causesOf_within holds (v + 1) B) fun T hT => ?_
          have hxT : x ∉ T := fun h => hxB (hT h)
          congr 1
          rw [Finset.union_insert, eq_iff_iff]
          have hxST : x ∉ S ∪ T := by simp [hxS, hxT]
          constructor
          · intro h
            rw [← Finset.erase_insert hxST, h, Finset.erase_insert hxB]
          · rintro rfl
            rfl
        rw [e3, fired_by_set (causesOf_within holds (v + 1) B)]
        have e4 := sum_covering hS (struckJust holds n (v + 1))
        rw [hB] at e4
        rw [← e4, Finset.sum_congr rfl fun T hT => by
          rw [ih (v + 1) B hB T (Finset.mem_powerset.1 hT)]]
        ring
      rw [fired_congr (causesOf_within holds v B) inner,
        fired_by_set (causesOf_within holds v B),
        Finset.sum_congr rfl fun S hS => by rw [ih v B hB S (Finset.mem_powerset.1 hS)]]
      simp only [mul_sub, Finset.sum_sub_distrib]
      have last : ∑ S ∈ B.powerset, struckJust holds n v S.card *
          (noneFired (causesOf holds (v + 1) B) * if S = B then 1 else 0) =
          struckJust holds n v n * (struckJust holds n (v + 1) 0 * holds (v + 1)) := by
        rw [noneFired_eq, ih (v + 1) B hB ∅ (Finset.empty_subset B)]
        simp only [mul_ite, mul_one, mul_zero]
        rw [Finset.sum_ite_eq' , ite_eq_left (Finset.mem_powerset_self B), hB, Finset.card_empty]
      rw [last, Finset.sum_powerset_apply_card (fun a => struckJust holds n v a *
        ∑ b ∈ Finset.range (n + 1), ((if n ≤ a + b then a.choose (a + b - n) else 0 : ℕ) : K) *
          struckJust holds n (v + 1) b), hB]
      have split : ∀ a ∈ Finset.range (n + 1),
          struckJust holds n v a * ∑ b ∈ Finset.range (n + 1), (covers n a b : K) *
            (struckJust holds n (v + 1) b * if b = 0 then 1 - holds (v + 1) else 1) =
          n.choose a • (struckJust holds n v a * ∑ b ∈ Finset.range (n + 1),
            ((if n ≤ a + b then a.choose (a + b - n) else 0 : ℕ) : K) *
              struckJust holds n (v + 1) b) -
          if a = n then struckJust holds n v n * (struckJust holds n (v + 1) 0 * holds (v + 1))
            else 0 := by
        intro a ha
        have ha := Finset.mem_range.1 ha
        rw [Finset.sum_range_succ', Finset.sum_range_succ' _ n]
        simp only [Nat.succ_ne_zero, ite_false, ite_true, mul_one, add_zero, nsmul_eq_mul, covers]
        have : ∀ b, ((if n ≤ a + b then n.choose a * a.choose (a + b - n) else 0 : ℕ) : K) =
            n.choose a * ((if n ≤ a + b then a.choose (a + b - n) else 0 : ℕ) : K) := fun b => by
          split_ifs <;> simp
        have this0 := this 0
        simp only [add_zero] at this0
        simp only [this, this0, mul_assoc, ← Finset.mul_sum]
        by_cases h : a = n
        · subst h
          simp
          ring
        · rw [ite_eq_right (show ¬ n ≤ a by omega), ite_eq_right h]
          simp
          ring
      rw [Finset.sum_congr rfl split, Finset.sum_sub_distrib, Finset.sum_ite_eq',
        ite_eq_left (Finset.mem_range.2 (Nat.lt_succ_self n))]
    · -- One of those taken, `x`, is not struck: none of the causes that hold it has fired.
      obtain ⟨x, hx, hxU⟩ := Finset.exists_of_ssubset (Finset.ssubset_iff_subset_ne.2 ⟨hU, hUA⟩)
      obtain ⟨B, hxB, rfl⟩ : ∃ B, x ∉ B ∧ A = insert x B :=
        ⟨A.erase x, Finset.notMem_erase x A, (Finset.insert_erase hx).symm⟩
      have hB : B.card = n := by rw [Finset.card_insert_of_notMem hxB] at hA; omega
      have hUB : U ⊆ B := fun i hi =>
        (Finset.mem_insert.1 (hU hi)).resolve_left fun h => hxU (h ▸ hi)
      have hn : U.card ≤ n := hB ▸ Finset.card_le_card hUB
      rw [causesOf_insert holds v hxB, struckJust, ite_eq_left hn, ← ih v B hB U hUB]
      have inner : (fun S => fired (withToo x (causesOf holds (v + 1) B))
          (fun T => if S ∪ T = U then 1 else 0)) =
          fun S => noneFired (causesOf holds (v + 1) B) * (if S = U then 1 else 0) + 0 := by
        funext S
        have no : ∀ T, x ∈ T → ¬ S ∪ T = U := fun T hT h =>
          hxU (h ▸ Finset.mem_union_right S hT)
        rw [fired_withToo, ite_eq_right (no {x} (Finset.mem_singleton_self x))]
        simp only [no _ (Finset.mem_insert_self x _), ite_false, fired_zero, Finset.union_empty]
        ring
      rw [inner, fired_linear, fired_zero, add_zero, noneFired_causesOf, hB, mul_comm]

/-- **A group of independent causes** strikes each set of its members with the chance that is worked
out for a set of so many. (`struck_counts`) -/
theorem struckJust_alike (holds : ℕ → K) {g : SharedCause P K}
    (h : g.Means (causesAlike holds g.members)) :
    g.Alike (struckJust holds g.members.card 0) := by
  intro f
  have e : causesAlike holds g.members = causesOf holds 0 g.members := by
    simp only [causesAlike, causesOf, Nat.zero_add]
  rw [h f, e, fired_by_set (causesOf_within holds 0 g.members)]
  exact Finset.sum_congr rfl fun S hS => by
    rw [struckJust_eq holds _ 0 _ rfl S (Finset.mem_powerset.1 hS)]

/-- So it is for the outcomes that independent causes come to between them. -/
theorem SharedCause.ofIndependent_alike (holds : ℕ → K) (members : Finset P) :
    (SharedCause.ofIndependent members (causesAlike holds members)).Alike
      (struckJust holds members.card 0) :=
  struckJust_alike holds (unions_mean members _)

end Struck

/-- **A group whose causes exclude each other** strikes each set of its members with the chance that
it is given. -/
theorem SharedCause.ofEach_alike {P K : Type*} [DecidableEq P] [CommSemiring K] (members : Finset P)
    (each : ℕ → K) : (SharedCause.ofEach members each).Alike each := by
  intro f
  rw [SharedCause.ofEach, List.map_map, Finset.sum_map_toList]
  rfl

/-! ### The parts decided in turn -/

section InTurn

variable {P G K : Type*} [DecidableEq P] [DecidableEq G]

/-- Those of some parts that are in the group `g`. -/
def inGroup (group : P → Option G) (g : G) (T : Finset P) : Finset P :=
  T.filter fun i => group i = some g

/-- Those of some parts that are in a group. -/
def grouped (group : P → Option G) (parts : List P) : Finset P :=
  parts.toFinset.filter fun i => group i ≠ none

theorem card_inGroup {group : P → Option G} {parts : List P} (h : parts.Nodup) (g : G) :
    (inGroup group g (grouped group parts)).card = among group g parts := by
  have e : inGroup group g (grouped group parts) =
      (parts.filter fun i => group i = some g).toFinset := by
    ext i
    simp only [inGroup, grouped, Finset.mem_filter, List.mem_toFinset, List.mem_filter,
      decide_eq_true_eq]
    constructor
    · rintro ⟨⟨h1, -⟩, h2⟩
      exact ⟨h1, h2⟩
    · rintro ⟨h1, h2⟩
      exact ⟨⟨h1, by simp [h2]⟩, h2⟩
  rw [e, List.toFinset_card_of_nodup (h.filter _), among, List.countP_eq_length_filter]

variable [Field K] [CharZero K]

/-- The chance that the members of `g` not struck, of the `left` still to be decided, are just those
in `T`: given that there are `n`, or from the start. -/
noncomputable def weight (group : P → Option G) (size : G → ℕ) (each : G → ℕ → K) (g : G)
    (left n : ℕ) (T : Finset P) : K :=
  if left = size g then each g (size g - (inGroup group g T).card)
  else if (inGroup group g T).card = n then ((left.choose n : ℕ) : K)⁻¹ else 0

/-- The next member is one of those not struck. -/
theorem spared_one {r n t : ℕ} (hn : n ≤ r + 1) :
    (n / ((r + 1 : ℕ) : K)) * (if t = n - 1 then ((r.choose (n - 1) : ℕ) : K)⁻¹ else 0) =
      if t + 1 = n then (((r + 1).choose n : ℕ) : K)⁻¹ else 0 := by
  cases n with
  | zero => simp
  | succ m =>
    by_cases h : t = m
    · subst h
      have h1 : ((r.choose t : ℕ) : K) ≠ 0 :=
        Nat.cast_ne_zero.2 (Nat.choose_pos (by omega)).ne'
      have h2 : (((r + 1).choose (t + 1) : ℕ) : K) ≠ 0 :=
        Nat.cast_ne_zero.2 (Nat.choose_pos hn).ne'
      have h3 : ((r + 1 : ℕ) : K) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero r)
      have e : ((r + 1 : ℕ) : K) * r.choose t = (r + 1).choose (t + 1) * ((t + 1 : ℕ) : K) := by
        exact_mod_cast Nat.add_one_mul_choose_eq r t
      simp only [Nat.add_sub_cancel, ite_true]
      field_simp
      linear_combination -e
    · simp [h]

/-- The next member is struck. -/
theorem struck_one {r n t : ℕ} (ht : t ≤ r) :
    (1 - n / ((r + 1 : ℕ) : K)) * (if t = n then ((r.choose n : ℕ) : K)⁻¹ else 0) =
      if t = n then (((r + 1).choose n : ℕ) : K)⁻¹ else 0 := by
  by_cases h : t = n
  · subst h
    have h1 : ((r.choose t : ℕ) : K) ≠ 0 := Nat.cast_ne_zero.2 (Nat.choose_pos ht).ne'
    have h2 : (((r + 1).choose t : ℕ) : K) ≠ 0 :=
      Nat.cast_ne_zero.2 (Nat.choose_pos (by omega)).ne'
    have h3 : ((r + 1 : ℕ) : K) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero r)
    have e : ((r.choose t : ℕ) : K) * ((r + 1 : ℕ) : K) =
        ((r + 1).choose t : ℕ) * (((r + 1 : ℕ) : K) - t) := by
      rw [← Nat.cast_sub (by omega : t ≤ r + 1)]
      exact_mod_cast Nat.choose_mul_succ_eq r t
    simp only [ite_true]
    field_simp
    linear_combination -e
  · simp [h]

omit [DecidableEq G] [Field K] [CharZero K] in
theorem struck_given_true {a : P} {S : Finset P} (h : a ∉ S) (works : P → Prop) :
    struck S (given a True works) = given a True (struck S works) := by
  funext i
  by_cases e : i = a <;> simp [struck, given, e, h]

omit [DecidableEq G] [Field K] [CharZero K] in
theorem struck_given_false (a : P) (S : Finset P) (works : P → Prop) :
    struck S (given a False works) = given a False (struck S works) := by
  funext i
  by_cases e : i = a <;> simp [struck, given, e]

omit [DecidableEq G] [Field K] [CharZero K] in
theorem struck_given_insert (a : P) (on : Prop) (S : Finset P) (works : P → Prop) :
    struck (insert a S) (given a on works) = given a False (struck S works) := by
  funext i
  by_cases e : i = a <;> simp [struck, given, e]

variable [Fintype G] {group : P → Option G} {size : G → ℕ} {chances each : G → ℕ → K} {p q : P → K}

/-- What `byNumber` is at each of its steps: every set of the members still to be decided that may
not be struck, with its chance. -/
theorem byNumber_step (hsize : ∀ g, 0 < size g)
    (hchances : ∀ g, ∀ n ≤ size g, chances g n = (size g).choose n * each g (size g - n)) :
    ∀ (parts : List P), parts.Nodup → (∀ i ∈ parts, p i + q i = 1) →
      ∀ (event : (P → Prop) → Prop) (spared : G → ℕ),
      (∀ g, among group g parts ≤ size g) →
      (∀ g, among group g parts < size g → spared g ≤ among group g parts) →
      byNumber group size chances p q parts event spared =
        ∑ T ∈ (grouped group parts).powerset,
          (∏ g, weight group size each g (among group g parts) (spared g) T) *
            total parts.toFinset p q fun works =>
              event (struck (grouped group parts \ T) works) := by
  classical
  intro parts
  induction parts with
  | nil =>
    intro _ _ event spared _ hspared
    have hw : ∀ g, weight group size each g (among group g []) (spared g) ∅ = 1 := by
      intro g
      have h0 : among group g [] = 0 := rfl
      have h1 : spared g = 0 := Nat.le_zero.1 (hspared g (hsize g))
      rw [weight, h0, h1, ite_eq_right (hsize g).ne]
      simp [inGroup]
    simp [byNumber, grouped, struck_empty, hw]
  | cons i parts ih =>
    intro hnd hpq event spared hleft hspared
    obtain ⟨hi, hnd⟩ := List.nodup_cons.1 hnd
    have hpq' : ∀ j ∈ parts, p j + q j = 1 := fun j hj => hpq j (List.mem_cons_of_mem _ hj)
    have ih := ih hnd hpq'
    have hi' : i ∉ parts.toFinset := by simpa using hi
    rw [List.toFinset_cons, byNumber]
    cases hg : group i with
    | none =>
      have same : ∀ g, among group g (i :: parts) = among group g parts := fun g => by
        simp [among, hg]
      have e : grouped group (i :: parts) = grouped group parts := by
        simp [grouped, Finset.filter_insert, hg]
      simp only [same] at hleft hspared ⊢
      rw [e, ih _ spared hleft hspared, ih _ spared hleft hspared, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun T _ => ?_
      have hiS : i ∉ grouped group parts \ T := fun h =>
        hi' (Finset.mem_filter.1 (Finset.mem_sdiff.1 h).1).1
      rw [total_insert hi']
      simp only [struck_given_true hiS, struck_given_false]
      ring
    | some g =>
      dsimp only
      have same : ∀ h, h ≠ g → among group h (i :: parts) = among group h parts := fun h hh => by
        simp [among, hg, hh.symm]
      have more : among group g (i :: parts) = among group g parts + 1 := by
        simp [among, hg]
      have e : grouped group (i :: parts) = insert i (grouped group parts) := by
        simp [grouped, Finset.filter_insert, hg]
      have hiR : i ∉ grouped group parts := fun h => hi' (Finset.mem_filter.1 h).1
      have hr : among group g parts + 1 ≤ size g := more ▸ hleft g
      have hleft' : ∀ h, among group h parts ≤ size h := fun h => by
        by_cases hh : h = g
        · subst hh; omega
        · exact same h hh ▸ hleft h
      set r := among group g parts with hrdef
      -- What the set of the members not struck is worth, where the next works and where it fails.
      set a : Finset P → K := fun T => total parts.toFinset p q fun works =>
        event (given i True (struck (grouped group parts \ T) works)) with ha
      set b : Finset P → K := fun T => total parts.toFinset p q fun works =>
        event (given i False (struck (grouped group parts \ T) works)) with hb
      -- And the chance of the other groups' members in it.
      set others : Finset P → K := fun T =>
        ∏ h ∈ Finset.univ.erase g, weight group size each h (among group h parts) (spared h) T
        with hothers
      have small : ∀ T ∈ (grouped group parts).powerset, (inGroup group g T).card ≤ r := by
        intro T hT
        rw [hrdef, ← card_inGroup hnd g]
        exact Finset.card_le_card (Finset.filter_subset_filter _ (Finset.mem_powerset.1 hT))
      have open' : ∀ m ≤ r, ∀ on : Prop, byNumber group size chances p q parts
          (fun works => event (given i on works)) (Function.update spared g m) =
          ∑ T ∈ (grouped group parts).powerset, others T *
            (if (inGroup group g T).card = m then ((r.choose m : ℕ) : K)⁻¹ else 0) *
              total parts.toFinset p q fun works =>
                event (given i on (struck (grouped group parts \ T) works)) := by
        intro m hm on
        rw [ih _ _ hleft' fun h hh => ?_]
        · refine Finset.sum_congr rfl fun T _ => ?_
          congr 1
          rw [← Finset.prod_erase_mul _ _ (Finset.mem_univ g)]
          congr 1
          · refine Finset.prod_congr rfl fun h hh => ?_
            rw [Function.update_of_ne (Finset.ne_of_mem_erase hh)]
          · rw [Function.update_self, weight, ite_eq_right (by omega : ¬ among group g parts = _)]
        · by_cases hhg : h = g
          · subst hhg
            rw [Function.update_self]
            exact hm
          · rw [Function.update_of_ne hhg]
            exact same h hhg ▸ hspared h (by rw [same h hhg]; exact hh)
      -- One member is taken, so many of those left not being struck.
      have step : ∀ n ≤ r + 1,
          (n / ((r + 1 : ℕ) : K)) * (p i * byNumber group size chances p q parts
              (fun works => event (given i True works)) (Function.update spared g (n - 1)) +
            q i * byNumber group size chances p q parts
              (fun works => event (given i False works)) (Function.update spared g (n - 1))) +
          (1 - n / ((r + 1 : ℕ) : K)) * byNumber group size chances p q parts
              (fun works => event (given i False works)) (Function.update spared g n) =
          ∑ T ∈ (grouped group parts).powerset, others T *
            ((if (inGroup group g T).card + 1 = n then (((r + 1).choose n : ℕ) : K)⁻¹ else 0) *
                (p i * a T + q i * b T) +
              (if (inGroup group g T).card = n then (((r + 1).choose n : ℕ) : K)⁻¹ else 0) *
                b T) := by
        intro n hn
        have second : (1 - n / ((r + 1 : ℕ) : K)) * byNumber group size chances p q parts
              (fun works => event (given i False works)) (Function.update spared g n) =
            ∑ T ∈ (grouped group parts).powerset, others T *
              ((if (inGroup group g T).card = n then (((r + 1).choose n : ℕ) : K)⁻¹ else 0) *
                b T) := by
          rcases Nat.lt_or_ge r n with h | h
          · obtain rfl : n = r + 1 := by omega
            rw [div_self (Nat.cast_ne_zero.2 (Nat.succ_ne_zero r)), sub_self, zero_mul]
            refine (Finset.sum_eq_zero fun T hT => ?_).symm
            rw [ite_eq_right (by have := small T hT; omega), zero_mul, mul_zero]
          · rw [open' n h False, Finset.mul_sum]
            refine Finset.sum_congr rfl fun T hT => ?_
            rw [← struck_one (small T hT)]
            ring
        rw [second, open' (n - 1) (by omega) True, open' (n - 1) (by omega) False, Finset.mul_sum,
          Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun T _ => ?_
        rw [← spared_one hn]
        ring
      -- The same sum with the next member in the set, or not.
      have worth : ∀ n, (∑ T ∈ (grouped group (i :: parts)).powerset,
          (∏ h, weight group size each h (among group h (i :: parts)) (Function.update spared g n h)
            T) *
            total (insert i parts.toFinset) p q fun works =>
              event (struck (grouped group (i :: parts) \ T) works)) =
          ∑ T ∈ (grouped group parts).powerset, others T *
            ((if r + 1 = size g then each g (size g - ((inGroup group g T).card + 1))
                else if (inGroup group g T).card + 1 = n then (((r + 1).choose n : ℕ) : K)⁻¹
                else 0) * (p i * a T + q i * b T) +
              (if r + 1 = size g then each g (size g - (inGroup group g T).card)
                else if (inGroup group g T).card = n then (((r + 1).choose n : ℕ) : K)⁻¹
                else 0) * b T) := by
        intro n
        rw [e, Finset.sum_powerset_insert hiR, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun T hT => ?_
        have hiT : i ∉ T := fun h => hiR (Finset.mem_powerset.1 hT h)
        have apart : ∀ T', (∀ h, h ≠ g → inGroup group h T' = inGroup group h T) →
            ∏ h, weight group size each h (among group h (i :: parts))
              (Function.update spared g n h) T' =
            others T * weight group size each g (r + 1) n T' := by
          intro T' h'
          rw [← Finset.prod_erase_mul _ _ (Finset.mem_univ g), Function.update_self, more]
          congr 1
          refine Finset.prod_congr rfl fun h hh => ?_
          have hh := Finset.ne_of_mem_erase hh
          rw [Function.update_of_ne hh, same h hh, weight, weight, h' h hh]
        have hin : inGroup group g (insert i T) = insert i (inGroup group g T) := by
          simp [inGroup, Finset.filter_insert, hg]
        have hcard : (inGroup group g (insert i T)).card = (inGroup group g T).card + 1 := by
          rw [hin, Finset.card_insert_of_notMem (s := inGroup group g T) fun h =>
            hiT (Finset.mem_filter.1 h).1]
        have hout : ∀ h, h ≠ g → inGroup group h (insert i T) = inGroup group h T := fun h hh => by
          simp [inGroup, Finset.filter_insert, hg, hh.symm]
        have e1 : insert i (grouped group parts) \ T = insert i (grouped group parts \ T) :=
          Finset.insert_sdiff_of_notMem _ hiT
        have e2 : insert i (grouped group parts) \ insert i T = grouped group parts \ T := by
          ext j
          simp only [Finset.mem_sdiff, Finset.mem_insert]
          constructor
          · rintro ⟨h1, h2⟩
            exact ⟨h1.resolve_left fun h => h2 (.inl h), fun h => h2 (.inr h)⟩
          · rintro ⟨h1, h2⟩
            refine ⟨.inr h1, fun h => h.elim (fun h => hiR (h ▸ h1)) h2⟩
        have hiS : i ∉ grouped group parts \ T := fun h => hiR (Finset.mem_sdiff.1 h).1
        rw [apart T fun _ _ => rfl, apart (insert i T) hout, e1, e2, total_insert hi',
          total_insert hi']
        simp only [struck_given_insert]
        simp only [struck_given_true hiS, struck_given_false, weight, hcard]
        have one := hpq i (List.mem_cons_self ..)
        have : p i * b T + q i * b T = b T := by rw [← add_mul, one, one_mul]
        change others T * _ * (p i * b T + q i * b T) + others T * _ * (p i * a T + q i * b T) = _
        rw [this]
        ring
      have self : ∀ h, spared h = Function.update spared g (spared g) h := fun h => by
        rw [Function.update_eq_self]
      rw [show (fun T => (∏ h, weight group size each h (among group h (i :: parts)) (spared h) T) *
          total (insert i parts.toFinset) p q fun works =>
            event (struck (grouped group (i :: parts) \ T) works)) =
          fun T => (∏ h, weight group size each h (among group h (i :: parts))
            (Function.update spared g (spared g) h) T) *
          total (insert i parts.toFinset) p q fun works =>
            event (struck (grouped group (i :: parts) \ T) works) from by
          rw [Function.update_eq_self], worth (spared g)]
      by_cases hfirst : r + 1 = size g
      · -- The first of the group: what comes is summed over the numbers not struck.
        rw [ite_eq_left hfirst]
        rw [Finset.sum_congr rfl fun n hn => by
          rw [step n (by have := Finset.mem_range.1 hn; omega)]]
        simp only [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun T hT => ?_
        have ht := small T hT
        have pick : ∀ t ≤ size g, ∑ n ∈ Finset.range (size g + 1), chances g n *
            (if t = n then (((r + 1).choose n : ℕ) : K)⁻¹ else 0) = each g (size g - t) := by
          intro t ht
          simp only [mul_ite, mul_zero]
          rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_range.2 (by omega)), hchances g t ht, hfirst]
          have : (((size g).choose t : ℕ) : K) ≠ 0 :=
            Nat.cast_ne_zero.2 (Nat.choose_pos ht).ne'
          field_simp
        rw [ite_eq_left hfirst, ite_eq_left hfirst, ← pick _ (by omega), ← pick _ (by omega),
          Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun n _ => ?_
        ring
      · rw [ite_eq_right hfirst, step (spared g) (by
          have := hspared g (by omega)
          omega)]
        refine Finset.sum_congr rfl fun T _ => ?_
        rw [ite_eq_right hfirst, ite_eq_right hfirst]

omit [CharZero K] in
/-- A sum over the subsets of two sets with nothing in common, one after the other. -/
theorem sum_powerset_union {A B : Finset P} (h : Disjoint A B) (f : Finset P → K) :
    ∑ S ∈ (A ∪ B).powerset, f S = ∑ S ∈ A.powerset, ∑ T ∈ B.powerset, f (S ∪ T) := by
  induction A using Finset.induction_on generalizing f with
  | empty => simp
  | insert a A ha ih =>
    have hB : a ∉ B := Finset.disjoint_left.1 h (Finset.mem_insert_self a A)
    have hA : Disjoint A B := Finset.disjoint_of_subset_left (Finset.subset_insert a A) h
    rw [Finset.insert_union, Finset.sum_powerset_insert (by simp [ha, hB]), ih hA, ih hA,
      Finset.sum_powerset_insert ha]
    simp only [Finset.insert_union]

omit [CharZero K] [Fintype G] in
/-- What is meant, for groups whose causes treat their members alike: each set of their members
struck, with its chance. -/
theorem combinations_alike {causes : G → SharedCause P K} {parts : List P}
    (hmembers : ∀ g, (causes g).members = inGroup group g parts.toFinset)
    (halike : ∀ g, (causes g).Alike (each g)) :
    ∀ gs : List G, gs.Nodup → ∀ f : Finset P → K,
      ((combinations (gs.map causes)).map fun o => o.1 * f o.2).sum =
        ∑ S ∈ (parts.toFinset.filter fun i => ∃ g ∈ gs, group i = some g).powerset,
          (gs.map fun g => each g (inGroup group g S).card).prod * f S := by
  intro gs
  induction gs with
  | nil => intro _ f; simp [combinations]
  | cons g gs ih =>
    intro hnd f
    obtain ⟨hg, hnd⟩ := List.nodup_cons.1 hnd
    set rest := parts.toFinset.filter fun i => ∃ h ∈ gs, group i = some h with hrest
    have e : (parts.toFinset.filter fun i => ∃ h ∈ g :: gs, group i = some h) =
        inGroup group g parts.toFinset ∪ rest := by
      ext i
      simp only [hrest, inGroup, Finset.mem_filter, Finset.mem_union, List.mem_cons,
        exists_eq_or_imp]
      tauto
    have hdisj : Disjoint (inGroup group g parts.toFinset) rest := by
      refine Finset.disjoint_left.2 fun i h1 h2 => ?_
      obtain ⟨h, hh, h3⟩ := (Finset.mem_filter.1 h2).2
      have h4 := (Finset.mem_filter.1 h1).2
      rw [h3] at h4
      exact hg (Option.some.inj h4 ▸ hh)
    rw [List.map_cons, combinations_cons_sum, halike g fun S =>
      ((combinations (gs.map causes)).map fun c => c.1 * f (S ∪ c.2)).sum, hmembers g, e,
      sum_powerset_union hdisj]
    refine Finset.sum_congr rfl fun A hA => ?_
    have hA := Finset.mem_powerset.1 hA
    rw [ih hnd fun T => f (A ∪ T), Finset.mul_sum]
    refine Finset.sum_congr rfl fun B hB => ?_
    have hB := Finset.mem_powerset.1 hB
    have h1 : inGroup group g (A ∪ B) = A := by
      ext i
      simp only [inGroup, Finset.mem_filter, Finset.mem_union]
      constructor
      · rintro ⟨h | h, h'⟩
        · exact h
        · obtain ⟨h, hh, h3⟩ := (Finset.mem_filter.1 (hB h)).2
          rw [h3] at h'
          exact absurd (Option.some.inj h' ▸ hh) hg
      · exact fun h => ⟨.inl h, (Finset.mem_filter.1 (hA h)).2⟩
    have h2 : ∀ h ∈ gs, inGroup group h (A ∪ B) = inGroup group h B := by
      intro h hh
      ext i
      simp only [inGroup, Finset.mem_filter, Finset.mem_union]
      constructor
      · rintro ⟨h3 | h3, h4⟩
        · have h5 := (Finset.mem_filter.1 (hA h3)).2
          rw [h4] at h5
          exact absurd (Option.some.inj h5 ▸ hh) hg
        · exact ⟨h3, h4⟩
      · exact fun h3 => ⟨.inr h3.1, h3.2⟩
    rw [List.map_cons, List.prod_cons, h1, mul_assoc]
    congr 2
    exact congrArg List.prod (List.map_congr_left fun h hh => by rw [h2 h hh])

/-- **Counting is right.** The parts decided in turn, in any order, with how many members of each
group are struck counted, give the chance of any event that is meant: every combination of what the
groups' causes do, and in each every combination of the parts that they have left working. The
groups hold no part in common, as each part is in one group at most, and each group's causes treat
its members alike. -/
theorem byNumber_eq {causes : G → SharedCause P K} {parts : List P} (hnd : parts.Nodup)
    (hpq : ∀ i ∈ parts, p i + q i = 1)
    (hmembers : ∀ g, (causes g).members = inGroup group g parts.toFinset)
    (hsome : ∀ g, (causes g).members.Nonempty) (halike : ∀ g, (causes g).Alike (each g))
    (hchances : ∀ g, ∀ n ≤ (causes g).members.card, chances g n =
      (causes g).members.card.choose n * each g ((causes g).members.card - n))
    (event : (P → Prop) → Prop) (spared : G → ℕ) :
    byNumber group (fun g => (causes g).members.card) chances p q parts event spared =
      chanceWith parts.toFinset p q (Finset.univ.toList.map causes) event := by
  classical
  have hin : ∀ g, inGroup group g (grouped group parts) = (causes g).members := fun g => by
    rw [hmembers g]
    ext i
    simp only [inGroup, grouped, Finset.mem_filter]
    constructor
    · exact fun h => ⟨h.1.1, h.2⟩
    · exact fun h => ⟨⟨h.1, by simp [h.2]⟩, h.2⟩
  have hsize : ∀ g, among group g parts = (causes g).members.card := fun g => by
    rw [← card_inGroup hnd g, hin g]
  rw [byNumber_step (each := each) (fun g => Finset.card_pos.2 (hsome g)) hchances parts hnd hpq
    event spared (fun g => (hsize g).le) (fun g h => absurd (hsize g) h.ne), chanceWith,
    combinations_alike hmembers halike _ (Finset.nodup_toList _) fun S =>
      total parts.toFinset p q fun works => event (struck S works)]
  have e : (parts.toFinset.filter fun i => ∃ g ∈ (Finset.univ : Finset G).toList,
      group i = some g) = grouped group parts := by
    refine Finset.filter_congr fun i _ => ?_
    simp only [Finset.mem_toList, Finset.mem_univ, true_and]
    cases group i <;> simp
  rw [e]
  refine Finset.sum_nbij' (grouped group parts \ ·) (grouped group parts \ ·) ?_ ?_ ?_ ?_ ?_
  · exact fun T _ => Finset.mem_powerset.2 Finset.sdiff_subset
  · exact fun T _ => Finset.mem_powerset.2 Finset.sdiff_subset
  · exact fun T hT => Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.1 hT)
  · exact fun T hT => Finset.sdiff_sdiff_eq_self (Finset.mem_powerset.1 hT)
  · intro T hT
    have hT := Finset.mem_powerset.1 hT
    rw [Finset.prod_map_toList]
    congr 1
    refine Finset.prod_congr rfl fun g _ => ?_
    rw [weight, ite_eq_left (hsize g)]
    congr 1
    have hsub : inGroup group g T ⊆ inGroup group g (grouped group parts) :=
      Finset.filter_subset_filter _ hT
    rw [← hin g, ← Finset.card_sdiff_of_subset hsub]
    congr 1
    ext i
    simp only [inGroup, Finset.mem_filter, Finset.mem_sdiff]
    tauto

end InTurn

end Repyability
