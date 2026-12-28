import RepyabilityProofs.RoundedEnds
import RepyabilityProofs.WarmSparesProof

namespace Repyability.Spares

open MeasureTheory Finset

variable {k : ℕ} [NeZero k]

theorem ends_first_le {α : Type*} (ends : α → ℝ) (p : Fin k → α) (j : Fin k) :
    ends (p (firstToEnd ends p)) ≤ ends (p j) := by
  have := min'_mem _ (exists_first ends p)
  exact (mem_filter.1 this).2 j

theorem warm_mono {κ : ℝ} (h1 : κ ≤ 1) {c c' : ℝ} (x : ℝ) (h : c ≤ c') (h0 : 0 ≤ κ) :
    warm κ c x ≤ warm κ c' x := by
  have hm : κ * c ≤ κ * c' := mul_le_mul_of_nonneg_left h h0
  unfold warm
  split_ifs with h2 h3 h3
  · exact h
  · linarith
  · nlinarith
  · nlinarith

/-- `a` has failed for good, no later than any place of `b` ends; or no switch of `b` has failed,
and the places of the two, in some order, end no later in `a` than in `b`. -/
def Sooner (a b : Fin k → ℝ × Bool) : Prop :=
  (∃ m, (a m).2 = true ∧ ∀ j, (a m).1 ≤ (b j).1) ∨
    ((∀ j, (b j).2 = false) ∧ ∃ σ : Equiv.Perm (Fin k), ∀ i, (a i).1 ≤ (b (σ i)).1)

theorem Sooner.first {a b : Fin k → ℝ × Bool} (h : Sooner a b) (j : Fin k) :
    (a (firstToEnd Prod.fst a)).1 ≤ (b j).1 := by
  rcases h with ⟨m, _, h⟩ | ⟨_, σ, h⟩
  · exact (ends_first_le _ a m).trans (h j)
  · simpa using (ends_first_le _ a (σ.symm j)).trans (h (σ.symm j))

theorem Sooner.step {κ : ℝ} (h0 : 0 ≤ κ) (h1 : κ ≤ 1) {lo hi : ℝ → ℝ} (hl : ∀ y, lo y ≤ y)
    (hh : ∀ y, y ≤ hi y) {a b : Fin k → ℝ × Bool} (h : Sooner a b) (x : ℝ × Bool × Bool) :
    Sooner (Function.update a (firstToEnd Prod.fst a) (rounded lo κ (a (firstToEnd Prod.fst a)) x))
      (Function.update b (firstToEnd Prod.fst b)
        (rounded hi κ (b (firstToEnd Prod.fst b)) x)) := by
  set i := firstToEnd Prod.fst a with hia
  set j := firstToEnd Prod.fst b with hjb
  have later : ∀ l, (b l).1 ≤ (Function.update b j (rounded hi κ (b j) x) l).1 := by
    intro l
    by_cases hlj : l = j
    · rw [hlj, Function.update_self]
      exact (le_warmOrNot κ (b j) x).trans (hh _)
    · rw [Function.update_of_ne hlj]
  have first := h.first
  rw [← hia] at first
  -- Once `a` has failed for good, it stays so, and no place of `b` ends sooner than it did.
  have failed : (rounded lo κ (a i) x).2 = true → (rounded lo κ (a i) x).1 ≤ (a i).1 →
      Sooner (Function.update a i (rounded lo κ (a i) x))
        (Function.update b j (rounded hi κ (b j) x)) := fun h2 h3 =>
    Or.inl ⟨i, by simpa using h2, fun l => by
      simpa using h3.trans ((first l).trans (later l))⟩
  have stays : (a i).2 = true → Sooner (Function.update a i (rounded lo κ (a i) x))
      (Function.update b j (rounded hi κ (b j) x)) := fun h2 => by
    have h3 : warmOrNot κ (a i) x = a i := by simp [warmOrNot, h2]
    exact failed (by rw [rounded, h3]; exact h2) (by rw [rounded, h3]; exact hl _)
  rcases h with ⟨m, hm, h⟩ | ⟨hb, σ, h⟩
  · by_cases hmi : m = i
    · exact stays (hmi ▸ hm)
    · exact Or.inl ⟨m, by simpa [Function.update_of_ne hmi] using hm, fun l => by
        simpa [Function.update_of_ne hmi] using (h l).trans (later l)⟩
  -- The places are paired as they were, but for the two that spare `x` is called to.
  have paired : (warmOrNot κ (b j) x).2 = false →
      (warmOrNot κ (a i) x).1 ≤ (warmOrNot κ (b j) x).1 →
      Sooner (Function.update a i (rounded lo κ (a i) x))
        (Function.update b j (rounded hi κ (b j) x)) := fun h2 h3 => by
    refine Or.inr ⟨fun l => ?_, σ.trans (Equiv.swap (σ i) j), fun m => ?_⟩
    · by_cases hlj : l = j
      · rw [hlj, Function.update_self]; exact h2
      · rw [Function.update_of_ne hlj]; exact hb l
    · by_cases hmi : m = i
      · subst hmi
        simpa [rounded] using (hl _).trans (h3.trans (hh _))
      · have hs : σ m ≠ σ i := fun h4 => hmi (σ.injective h4)
        rw [Function.update_of_ne hmi, Equiv.trans_apply]
        by_cases hmj : σ m = j
        · have hij : σ i ≠ j := fun h4 => hs (hmj.trans h4.symm)
          rw [hmj, Equiv.swap_apply_right, Function.update_of_ne hij]
          exact ((h m).trans_eq (by rw [hmj])).trans (ends_first_le Prod.fst b _)
        · rw [Equiv.swap_apply_of_ne_of_ne hs hmj, Function.update_of_ne hmj]
          exact h m
  by_cases ha : (a i).2 = true
  · exact stays ha
  have hc : (a i).1 ≤ (b j).1 := first j
  have hm := mul_le_mul_of_nonneg_left hc h0
  have hw := warm_mono h1 x.1 hc h0
  by_cases h2 : x.1 < κ * (a i).1
  · have h3 : x.1 < κ * (b j).1 := h2.trans_le hm
    exact paired (by simp [warmOrNot, h3, hb]) (by simpa [warmOrNot, h2, h3] using hc)
  by_cases h4 : x.2.1 = true
  · refine paired ?_ ?_
    · by_cases h3 : x.1 < κ * (b j).1 <;> by_cases h5 : x.2.2 = true <;>
        simp [warmOrNot, h3, h4, h5, hb]
    · by_cases h3 : x.1 < κ * (b j).1 <;> by_cases h5 : x.2.2 = true
      · simpa [warmOrNot, warm, ha, h2, h3, h4, h5] using hw
      · simpa [warmOrNot, h2, h3, h4, h5] using hc
      · simpa [warmOrNot, ha, h2, h3, h4, h5, hb] using hw
      · simpa [warmOrNot, h2, h3, h4, h5] using hc
  · exact failed (by simp [rounded, warmOrNot, ha, h2, h4])
      (by simpa [rounded, warmOrNot, ha, h2, h4] using hl _)

/-- The group with its ends rounded one way ends no later than with them rounded the other. -/
theorem Sooner.life_le {κ : ℝ} (h0 : 0 ≤ κ) (h1 : κ ≤ 1) {lo hi : ℝ → ℝ} (hl : ∀ y, lo y ≤ y)
    (hh : ∀ y, y ≤ hi y) (s : ℕ) : ∀ {a b : Fin k → ℝ × Bool}, Sooner a b →
      ∀ x : Fin s → ℝ × Bool × Bool,
        life Prod.fst (rounded lo κ) s a x ≤ life Prod.fst (rounded hi κ) s b x := by
  induction s with
  | zero => exact fun h _ => h.first _
  | succ s ih => exact fun h x => ih (h.step h0 h1 hl hh (x 0)) (Fin.tail x)

theorem rounded_id (κ : ℝ) : rounded id κ = warmOrNot κ := rfl

theorem groupEnds_le {κ : ℝ} (h0 : 0 ≤ κ) (h1 : κ ≤ 1) {lo hi : ℝ → ℝ} (hl : ∀ y, lo y ≤ y)
    (hh : ∀ y, y ≤ hi y) (s : ℕ) (y : Fin k → ℝ) (x : Fin s → ℝ × Bool × Bool) :
    groupEnds lo κ s y x ≤ groupEnds hi κ s y x :=
  Sooner.life_le h0 h1 hl hh s
    (Or.inr ⟨fun _ => rfl, Equiv.refl _, fun _ => (hl _).trans (hh _)⟩) x

/-- **Round every end down, or up, and the group's reliability is no more, or no less.** The units
may differ (`first i`, `spare j`), however they are distributed. -/
theorem reliability_between {κ : ℝ} (h0 : 0 ≤ κ) (h1 : κ ≤ 1) {down up : ℝ → ℝ}
    (hd : ∀ y, down y ≤ y) (hu : ∀ y, y ≤ up y) (s : ℕ) (first : Fin k → Measure ℝ)
    (spare : Fin s → Measure (ℝ × Bool × Bool)) (t : ℝ) :
    let lasts := fun r : ℝ → ℝ =>
      ((Measure.pi first).prod (Measure.pi spare)) {p | t < groupEnds r κ s p.1 p.2}
    lasts down ≤ lasts id ∧ lasts id ≤ lasts up :=
  ⟨measure_mono fun p hp => lt_of_lt_of_le hp (groupEnds_le h0 h1 hd (fun _ => le_rfl) s p.1 p.2),
    measure_mono fun p hp => lt_of_lt_of_le hp (groupEnds_le h0 h1 (fun _ => le_rfl) hu s p.1 p.2)⟩

end Repyability.Spares
