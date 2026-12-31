import RepyabilityProofs.Coherent
import Mathlib.Basic.ENNReal.Inv
import Mathlib.Data.List.Sort

/-!
# How long a system lasts

Each part has a life: a time, or `∞` for one that never fails. It is alive at `t` if its life is
longer than `t`, and it is not repaired. The system lasts until the first moment at which the parts
still alive do not make it work.

`Decomposition.life` is what RePyability's simulation works out from the lives it draws
(`modular.Decomposition.lifetime` and `bdd.lifetime`): shortest and longest lives, group by group.
-/

open scoped ENNReal NNReal

namespace Repyability

section Life

variable {P : Type*}

/-- **How long a system lasts**: until the first moment at which the parts still alive do not make
it work (`∞` if there is none). `E` says which combinations of working parts do. -/
noncomputable def lastsUntil (E : (P → Prop) → Prop) (T : P → ℝ≥0∞) : ℝ≥0∞ :=
  sInf {t | ¬ E fun i => t < T i}

/-- How long the system of a diagram lasts. -/
noncomputable def Diagram.life {V : Type*} (D : Diagram V P) (T : P → ℝ≥0∞) : ℝ≥0∞ :=
  lastsUntil D.Works T

/-- How long a group lasts, from its members' lives: a series group until its first failure, a
parallel one until its last, and one that needs `k` until the `k`-th longest life is over. -/
noncomputable def Kind.life : Kind → List ℝ≥0∞ → ℝ≥0∞
  | .series, lives => lives.foldr min ∞
  | .parallel, lives => lives.foldr max 0
  | .koon k, lives => (lives.mergeSort (· ≤ ·)).getD (lives.length - k) 0

/-- How long a term lasts. -/
noncomputable def Term.life (T : P → ℝ≥0∞) : Term P → ℝ≥0∞
  | part i => T i
  | group kind members => kind.life (members.map (life T))

/-- How long the system lasts, as the simulation works it out: from the shortest life in each path
set, or step by step (with a step's term alive the system lasts as its active branch does, and once
the term has failed as its inactive one). -/
noncomputable def Decomposition.life (T : P → ℝ≥0∞) : Decomposition P → ℝ≥0∞
  | always => ∞
  | one t => t.life T
  | paths family => family.sup fun S => S.inf (Term.life T)
  | graph plan => (slots (fun t active inactive => max (min (t.life T) active) inactive) 0 ∞
      plan.steps).getD plan.root 0

end Life

/-! ### Alive at a time -/

section Alive

variable {P : Type*} {E : (P → Prop) → Prop} {T : P → ℝ≥0∞}

/-- **The system has lasted past `t` when the parts still alive then make it work.** -/
theorem lt_lastsUntil (hE : Coherent E) {U : Finset P} (hU : DependsOn E U) (t : ℝ≥0) :
    (t : ℝ≥0∞) < lastsUntil E T ↔ E fun i => (t : ℝ≥0∞) < T i := by
  classical
  constructor
  · intro h
    by_contra hn
    exact absurd (sInf_le (show (t : ℝ≥0∞) ∈ {t | ¬ E fun i => t < T i} from hn)) (not_le.2 h)
  · intro h
    -- Until the next failure after `t`, the same parts are alive.
    let next : ℝ≥0∞ := U.inf fun i => if (t : ℝ≥0∞) < T i then T i else ∞
    have hnext : (t : ℝ≥0∞) < next := by
      refine (Finset.lt_inf_iff ENNReal.coe_lt_top).2 fun i _ => ?_
      split_ifs with hi
      · exact hi
      · exact ENNReal.coe_lt_top
    refine hnext.trans_le (le_sInf fun u hu => ?_)
    by_contra hlt
    refine hu ?_
    refine (hU (fun i => (t : ℝ≥0∞) < T i ∨ u < T i) _ fun i hi => ?_).1
      (hE _ _ (fun i hi => .inl hi) h)
    refine ⟨fun h => h.elim (fun hi' => ?_) id, .inr⟩
    refine (not_le.1 hlt).trans_le ((Finset.inf_le hi).trans ?_)
    rw [ite_eq_left hi']

/-- Two lives that last past the same times are the same. -/
theorem life_ext {a b : ℝ≥0∞} (h : ∀ t : ℝ≥0, (t : ℝ≥0∞) < a ↔ (t : ℝ≥0∞) < b) : a = b :=
  le_antisymm (ENNReal.le_of_forall_nnreal_lt fun t ht => ((h t).1 ht).le)
    (ENNReal.le_of_forall_nnreal_lt fun t ht => ((h t).2 ht).le)

theorem lt_foldr_min {l : List ℝ≥0∞} (t : ℝ≥0) :
    (t : ℝ≥0∞) < l.foldr min ∞ ↔ ∀ a ∈ l, (t : ℝ≥0∞) < a := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

theorem lt_foldr_max {l : List ℝ≥0∞} (t : ℝ≥0) :
    (t : ℝ≥0∞) < l.foldr max 0 ↔ ∃ a ∈ l, (t : ℝ≥0∞) < a := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

/-- In a list in order, the entry with `k` from it to the end is past `t` when `k` entries are. -/
theorem lt_getD_of_sorted {l : List ℝ≥0∞} (hs : l.Pairwise (· ≤ ·)) {k : ℕ} (h1 : 1 ≤ k)
    (hk : k ≤ l.length) (t : ℝ≥0∞) :
    t < l.getD (l.length - k) 0 ↔ k ≤ howMany (l.map (t < ·)) := by
  induction l with
  | nil => simp at hk; omega
  | cons a l ih =>
    rw [List.pairwise_cons] at hs
    rw [List.map_cons, howMany_cons]
    rcases Nat.lt_or_ge l.length k with h | h
    · -- All of them are needed, and the first is the shortest.
      obtain rfl : k = l.length + 1 := by simp at hk; omega
      simp only [List.length_cons, Nat.sub_self, List.getD_cons_zero]
      have hle := howMany_le (l.map (t < ·))
      rw [List.length_map] at hle
      constructor
      · intro ha
        have : l.length ≤ howMany (l.map (t < ·)) :=
          length_le_howMany.2 fun b hb => ha.trans_le (hs.1 b hb)
        simp only [ha, ite_true]
        omega
      · intro h'
        by_contra ha
        simp only [ha, ite_false] at h'
        omega
    · have e : (a :: l).length - k = (l.length - k) + 1 := by simp; omega
      rw [e, List.getD_cons_succ, ih hs.2 h]
      constructor
      · omega
      · intro h'
        by_contra hn
        have ha : t < a := by
          by_contra ha
          simp only [ha, ite_false] at h'
          omega
        exact hn (h.trans (length_le_howMany.2 fun b hb => ha.trans_le (hs.1 b hb)))

/-- A group has lasted past `t` when as many of its members as it needs have. -/
theorem Kind.lt_life {kind : Kind} {l : List ℝ≥0∞} (h : 1 ≤ kind.need l.length)
    (h' : kind.need l.length ≤ l.length) (t : ℝ≥0) :
    (t : ℝ≥0∞) < kind.life l ↔ kind.need l.length ≤ howMany (l.map ((t : ℝ≥0∞) < ·)) := by
  rcases kind with _ | _ | k
  · rw [Kind.life, lt_foldr_min, Kind.need, length_le_howMany]
  · rw [Kind.life, lt_foldr_max, Kind.need, one_le_howMany]
  · have p : (l.mergeSort (· ≤ ·)).Perm l := List.mergeSort_perm _ _
    have s : (l.mergeSort (· ≤ ·)).Pairwise (· ≤ ·) := List.pairwise_mergeSort' _ _
    rw [Kind.life, ← howMany_perm (p.map _), ← p.length_eq]
    exact lt_getD_of_sorted s h (by rw [p.length_eq]; exact h') t

/-- **The lives drawn for a group's members are put together rightly.** -/
theorem Term.lt_life {t : Term P} (ht : t.Sound) (T : P → ℝ≥0∞) (u : ℝ≥0) :
    (u : ℝ≥0∞) < t.life T ↔ t.Works fun i => (u : ℝ≥0∞) < T i := by
  induction t using Term.induct with
  | part i => rw [Term.life, Term.works_part]
  | group kind members ih =>
    have hb := Term.need_bounds ht
    have e : members.length = (members.map (Term.life T)).length := by simp
    rw [Term.life, Term.works_group, Kind.lt_life (e ▸ hb.1) (e ▸ hb.2), ← e, List.map_map]
    have : members.map (((u : ℝ≥0∞) < ·) ∘ Term.life T) =
        members.map (Term.Works fun i => (u : ℝ≥0∞) < T i) :=
      List.map_congr_left fun t hm => propext (ih t hm ((Term.sound_group.1 ht).2 t hm))
    rw [this]

end Alive

/-! ### The simulation's life is the system's -/

section Simulated

variable {V P : Type*} [DecidableEq V] [DecidableEq P]

theorem Decomposition.lt_life {U : Finset P} {d : Decomposition P} (h : d.Ready U)
    (hc : Coherent fun works => d.Works works) (T : P → ℝ≥0∞) (u : ℝ≥0) :
    (u : ℝ≥0∞) < d.life T ↔ d.Works fun i => (u : ℝ≥0∞) < T i := by
  cases d with
  | always => simp [life, Works]
  | one t => exact Term.lt_life h.1 T u
  | paths family =>
    rw [life, Finset.lt_sup_iff, Works]
    refine exists_congr fun S => and_congr_right fun hS => ?_
    rw [Finset.lt_inf_iff ENNReal.coe_lt_top]
    exact forall₂_congr fun t ht =>
      Term.lt_life (h.1.sound t (Finset.mem_biUnion.2 ⟨S, hS, ht⟩)) T u
  | graph plan =>
    obtain ⟨hd, used, hU, ho⟩ := h
    obtain ⟨terms, ho, hsub, -⟩ := ho.ordered
    have hd' := hd.mono hsub
    have hcX : Coherent (DecidesAt plan.steps plan.root) :=
      coherent_of_parts hd' ho.dependsOn hc
    -- The same life, slot by slot, on the terms' own lives.
    refine (ho.coherent_induct (C := fun slot => (u : ℝ≥0∞) <
        (slots (fun t active inactive => max (min (Term.life T t) active) inactive) 0 ∞
          plan.steps).getD slot 0 ↔
        DecidesAt plan.steps slot fun t => t.Works fun i => (u : ℝ≥0∞) < T i) ?_ ?_ ?_ hcX)
    · rw [slots_zero]
      exact iff_of_false (by simp) (decidesAt_zero _ _)
    · rw [slots_one]
      exact iff_of_true (by simp) (decidesAt_one _ _)
    · intro i t a b _ _ hs ha hb _ _ _ _ hle _ _ iha ihb
      have ht : t.Sound := hd.sound t (by simpa using ⟨a, b, List.mem_of_getElem? hs⟩)
      rw [slots_step hs ha hb, decidesAt_step hs ha hb, lt_max_iff, lt_min_iff, iha, ihb,
        Term.lt_life ht T u]
      have := hle fun t => t.Works fun i => (u : ℝ≥0∞) < T i
      tauto

/-- **The simulation puts the drawn lives together rightly**: what it works out is how long the
diagram lasts. -/
theorem life_eq {D : Diagram V P} (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    (T : P → ℝ≥0∞) : d.life T = D.life T := by
  obtain ⟨h1, h2⟩ := decomposes_right hD h
  refine life_ext fun t => ?_
  rw [Decomposition.lt_life h2 (D.works_coherent.congr h1), h1, Diagram.life,
    lt_lastsUntil D.works_coherent (Diagram.works_dependsOn hD)]

end Simulated

end Repyability
