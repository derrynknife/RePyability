import RepyabilityProofs.WarmSpares

namespace Repyability.Spares

open MeasureTheory Finset
open scoped ENNReal

theorem mem_shares {k s : ℕ} {n : Fin k → ℕ} : n ∈ shares k s ↔ ∑ i, n i ≤ s := by
  simp [shares]

theorem sum_shares_succ {k : ℕ} (s : ℕ) (i : Fin k) (f : (Fin k → ℕ) → ℝ≥0∞)
    (h : ∀ n, n i = 0 → f n = 0) :
    ∑ n ∈ shares k (s + 1), f n = ∑ n ∈ shares k s, f (Function.update n i (n i + 1)) := by
  symm
  refine sum_bij_ne_zero (fun n _ _ => Function.update n i (n i + 1)) ?_ ?_ ?_ ?_
  · intro n hn _
    rw [mem_shares] at hn ⊢
    rw [sum_update_of_mem (mem_univ i)]
    have := add_sum_erase univ n (mem_univ i)
    rw [erase_eq] at this
    omega
  · intro a _ _ b _ _ hab
    funext j
    have := congrFun hab j
    by_cases hj : j = i
    · subst hj; simpa using this
    · simpa [Function.update_of_ne hj] using this
  · intro n hn hf
    have hi : n i ≠ 0 := fun h0 => hf (h n h0)
    have hu : Function.update (Function.update n i (n i - 1)) i (n i - 1 + 1) = n := by
      funext j
      by_cases hj : j = i
      · subst hj; simp; omega
      · simp [Function.update_of_ne hj]
    refine ⟨Function.update n i (n i - 1), ?_, ?_, ?_⟩
    · rw [mem_shares] at hn ⊢
      rw [sum_update_of_mem (mem_univ i)]
      have := add_sum_erase univ n (mem_univ i)
      rw [erase_eq] at this
      omega
    · simpa [hu] using hf
    · simpa using hu
  · intro n _ _; rfl

variable {α β τ : Type*} [LinearOrder τ] {k : ℕ} [NeZero k]

theorem firstToEnd_le (ends : α → τ) (places : Fin k → α) (j : Fin k) :
    ends (places (firstToEnd ends places)) ≤ ends (places j) := by
  have h := min'_mem _ (exists_first ends places)
  rw [mem_filter] at h
  exact h.2 j

theorem firstToEnd_eq_iff (ends : α → τ) (places : Fin k → α) (i : Fin k) :
    firstToEnd ends places = i ↔ (∀ j, ends (places i) ≤ ends (places j)) ∧
      ∀ l < i, ¬ ∀ j, ends (places l) ≤ ends (places j) := by
  constructor
  · rintro rfl
    refine ⟨firstToEnd_le ends places, fun l hl hall => ?_⟩
    exact absurd (min'_le _ l (by simpa using hall)) (not_le.2 hl)
  · rintro ⟨hi, hl⟩
    refine le_antisymm (min'_le _ i (by simpa using hi)) ?_
    by_contra hlt
    exact hl _ (not_le.1 hlt) (firstToEnd_le ends places)

theorem lt_first_iff {ends : α → τ} {places : Fin k → α} {t : τ} :
    t < ends (places (firstToEnd ends places)) ↔ ∀ i, t < ends (places i) :=
  ⟨fun h i => h.trans_le (firstToEnd_le ends places i), fun h => h _⟩

theorem lt_life {ends : α → τ} {next : α → β → α} (later : ∀ c x, ends c ≤ ends (next c x))
    {t : τ} : ∀ (s : ℕ) (places : Fin k → α) (spares : Fin s → β),
      (∀ i, t < ends (places i)) → t < life ends next s places spares
  | 0, _, _, h => h _
  | s + 1, places, spares, h => by
    refine lt_life later s _ _ fun i => ?_
    by_cases hi : i = firstToEnd ends places
    · subst hi; simpa using (h _).trans_le (later _ _)
    · simpa [Function.update_of_ne hi] using h i

variable [MeasurableSpace α] [MeasurableSpace β]

/-- The chance that the group runs at `t`, one spare after another. -/
noncomputable def runs (ends : α → τ) (next : α → β → α) (μ : Measure β) (t : τ) :
    ℕ → (Fin k → α) → ℝ≥0∞
  | 0, places => if ∀ i, t < ends (places i) then 1 else 0
  | s + 1, places =>
    if ∀ i, t < ends (places i) then 1
    else
      let i := firstToEnd ends places
      ∫⁻ x, runs ends next μ t s (Function.update places i (next (places i) x)) ∂μ

/-- The chance that one place runs at `t` on exactly its `n`-th spare. -/
noncomputable def takes (ends : α → τ) (next : α → β → α) (μ : Measure β) (t : τ) :
    ℕ → α → ℝ≥0∞
  | 0, c => if t < ends c then 1 else 0
  | n + 1, c => if t < ends c then 0 else ∫⁻ x, takes ends next μ t n (next c x) ∂μ

variable {ends : α → τ} {next : α → β → α} {μ : Measure β} {t : τ}

theorem measurable_takes [SFinite μ] (hends : MeasurableSet {c | t < ends c})
    (hnext : Measurable fun p : α × β => next p.1 p.2) :
    ∀ n, Measurable (takes ends next μ t n)
  | 0 => Measurable.ite hends measurable_const measurable_const
  | n + 1 => by
    refine Measurable.ite hends measurable_const ?_
    exact ((measurable_takes hends hnext n).comp hnext).lintegral_prod_right'

theorem runs_eq [SFinite μ] (hends : MeasurableSet {c | t < ends c})
    (hnext : Measurable fun p : α × β => next p.1 p.2) :
    ∀ (s : ℕ) (places : Fin k → α),
      runs ends next μ t s places
        = ∑ n ∈ shares k s, ∏ i, takes ends next μ t (n i) (places i) := by
  have still : ∀ (s : ℕ) (places : Fin k → α), (∀ i, t < ends (places i)) →
      ∑ n ∈ shares k s, ∏ i, takes ends next μ t (n i) (places i) = 1 := by
    intro s places h
    rw [sum_eq_single (0 : Fin k → ℕ)]
    · simp [takes, h]
    · intro n _ hn
      obtain ⟨i, hi⟩ : ∃ i, n i ≠ 0 := by
        by_contra hc; push Not at hc; exact hn (funext hc)
      obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero hi
      exact prod_eq_zero (mem_univ i) (by rw [hm]; simp [takes, h i])
    · intro h0; exact absurd (mem_shares.2 (by simp)) h0
  intro s
  induction s with
  | zero =>
    intro places
    by_cases h : ∀ i, t < ends (places i)
    · rw [still 0 places h]; simp [runs, h]
    · have : shares k 0 = {0} := by
        ext n; rw [mem_shares, mem_singleton]
        constructor
        · intro hn; funext i
          have := single_le_sum (fun j _ => Nat.zero_le (n j)) (mem_univ i)
          simp only [Pi.zero_apply]; omega
        · rintro rfl; simp
      obtain ⟨i, hi⟩ := not_forall.1 h
      rw [this, sum_singleton, prod_eq_zero (mem_univ i) (by simp [takes, hi])]
      simp [runs, h]
  | succ s ih =>
    intro places
    by_cases h : ∀ i, t < ends (places i)
    · rw [still _ places h]; simp [runs, h]
    · have hrun : runs ends next μ t (s + 1) places
          = ∫⁻ x, runs ends next μ t s (Function.update places (firstToEnd ends places)
              (next (places (firstToEnd ends places)) x)) ∂μ := by
        simp only [runs, h, ite_false]
      rw [hrun]
      set i := firstToEnd ends places with hidef
      have hi : ¬ t < ends (places i) := fun hlt => h (lt_first_iff.1 hlt)
      have hzero : ∀ n : Fin k → ℕ, n i = 0 →
          ∏ j, takes ends next μ t (n j) (places j) = 0 := fun n hn =>
        prod_eq_zero (mem_univ i) (by simp [hn, takes, hi])
      rw [sum_shares_succ s i _ hzero]
      simp_rw [ih]
      have hm := measurable_takes (μ := μ) hends hnext
      have hx : ∀ n : ℕ, Measurable fun x => takes ends next μ t n (next (places i) x) :=
        fun n => (hm n).comp (hnext.comp measurable_prodMk_left)
      have split : ∀ (n : Fin k → ℕ) (x : β),
          ∏ j, takes ends next μ t (n j) (Function.update places i (next (places i) x) j)
            = (∏ j ∈ univ.erase i, takes ends next μ t (n j) (places j))
              * takes ends next μ t (n i) (next (places i) x) := by
        intro n x
        rw [← mul_prod_erase univ _ (mem_univ i), mul_comm]
        congr 1
        · exact prod_congr rfl fun j hj => by rw [Function.update_of_ne (ne_of_mem_erase hj)]
        · simp
      simp_rw [split]
      rw [lintegral_finsetSum _ fun n _ => (hx (n i)).const_mul _]
      refine sum_congr rfl fun n _ => ?_
      rw [lintegral_const_mul _ (hx (n i)), ← mul_prod_erase univ _ (mem_univ i), mul_comm]
      congr 1
      · simp [takes, hi]
      · exact prod_congr rfl fun j hj => by rw [Function.update_of_ne (ne_of_mem_erase hj)]

/-! ### From the played-out life to those chances -/

theorem lintegral_split {k : ℕ} (ν : Fin (k + 1) → Measure α) [∀ i, SigmaFinite (ν i)]
    (a : α → ℝ≥0∞) (b : (Fin k → α) → ℝ≥0∞) (ha : Measurable a) (hb : Measurable b) :
    ∫⁻ x, a (x 0) * b (Fin.tail x) ∂Measure.pi ν
      = (∫⁻ c, a c ∂ν 0) * ∫⁻ y, b y ∂Measure.pi (Fin.tail ν) := by
  have e := measurePreserving_piFinSuccAbove ν 0
  have : ∀ i, SigmaFinite (Fin.tail ν i) := fun i => inferInstanceAs (SigmaFinite (ν i.succ))
  rw [← lintegral_prod_mul ha.aemeasurable hb.aemeasurable]
  have hp : Measurable fun p : α × (Fin k → α) => a p.1 * b p.2 :=
    (ha.comp measurable_fst).mul (hb.comp measurable_snd)
  exact e.lintegral_comp hp

theorem lintegral_pi_prod {k : ℕ} {ν : Fin k → Measure α} [∀ i, SigmaFinite (ν i)]
    {f : Fin k → α → ℝ≥0∞} (hf : ∀ i, Measurable (f i)) :
    ∫⁻ x, ∏ i, f i (x i) ∂Measure.pi ν = ∏ i, ∫⁻ c, f i c ∂ν i := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hg : Measurable fun y : Fin k → α => ∏ i, f i.succ (y i) :=
      Finset.measurable_prod _ fun i _ => (hf i.succ).comp (measurable_pi_apply i)
    simp_rw [Fin.prod_univ_succ]
    have h := lintegral_split ν (f 0) _ (hf 0) hg
    have t : ∀ i, SigmaFinite (Fin.tail ν i) := fun i => inferInstanceAs (SigmaFinite (ν i.succ))
    rw [ih (ν := Fin.tail ν) fun i => hf i.succ] at h
    exact h

section Measurable

variable [TopologicalSpace τ] [OrderClosedTopology τ] [SecondCountableTopology τ]
  [MeasurableSpace τ] [OpensMeasurableSpace τ]

theorem measurableSet_first (hends : Measurable ends) (i : Fin k) :
    MeasurableSet {places : Fin k → α | firstToEnd ends places = i} := by
  have hle : ∀ l j : Fin k, MeasurableSet {p : Fin k → α | ends (p l) ≤ ends (p j)} := fun l j =>
    measurableSet_le (hends.comp (measurable_pi_apply l)) (hends.comp (measurable_pi_apply j))
  have hall : ∀ l : Fin k, MeasurableSet {p : Fin k → α | ∀ j, ends (p l) ≤ ends (p j)} := by
    intro l
    have : {p : Fin k → α | ∀ j, ends (p l) ≤ ends (p j)}
        = ⋂ j, {p : Fin k → α | ends (p l) ≤ ends (p j)} := by ext p; simp
    rw [this]; exact MeasurableSet.iInter fun j => hle l j
  have : {places : Fin k → α | firstToEnd ends places = i}
      = {p : Fin k → α | ∀ j, ends (p i) ≤ ends (p j)} ∩
        ⋂ l, ⋂ (_ : l < i), {p : Fin k → α | ∀ j, ends (p l) ≤ ends (p j)}ᶜ := by
    ext p; simp [firstToEnd_eq_iff]
  rw [this]
  exact (hall i).inter
    (MeasurableSet.iInter fun l => MeasurableSet.iInter fun _ => (hall l).compl)

theorem measurableSet_life (hends : Measurable ends)
    (hnext : Measurable fun p : α × β => next p.1 p.2) : ∀ s : ℕ,
    MeasurableSet {p : (Fin k → α) × (Fin s → β) | t < life ends next s p.1 p.2}
  | 0 => by
    have : {p : (Fin k → α) × (Fin 0 → β) | t < life ends next 0 p.1 p.2}
        = ⋂ i, (fun p : (Fin k → α) × (Fin 0 → β) => ends (p.1 i)) ⁻¹' Set.Ioi t := by
      ext p; simp [life, lt_first_iff]
    rw [this]
    exact MeasurableSet.iInter fun i =>
      (hends.comp ((measurable_pi_apply i).comp measurable_fst)) measurableSet_Ioi
  | s + 1 => by
    have : {p : (Fin k → α) × (Fin (s + 1) → β) | t < life ends next (s + 1) p.1 p.2}
        = ⋃ i, (Prod.fst ⁻¹' {places | firstToEnd ends places = i}) ∩
          (fun p : (Fin k → α) × (Fin (s + 1) → β) =>
            (Function.update p.1 i (next (p.1 i) (p.2 0)), Fin.tail p.2)) ⁻¹'
              {q | t < life ends next s q.1 q.2} := by
      ext p; simp [life]
    rw [this]
    refine MeasurableSet.iUnion fun i => ?_
    refine (measurable_fst (measurableSet_first hends i)).inter ?_
    refine Measurable.prodMk ?_ ?_ (measurableSet_life hends hnext s)
    · have hx : Measurable fun p : (Fin k → α) × (Fin (s + 1) → β) => (p.1 i, p.2 0) :=
        ((measurable_pi_apply i).comp measurable_fst).prodMk
          ((measurable_pi_apply 0).comp measurable_snd)
      exact measurable_update'.comp (measurable_fst.prodMk (hnext.comp hx))
    · exact measurable_pi_iff.2 fun j => (measurable_pi_apply j.succ).comp measurable_snd

theorem measure_life [IsProbabilityMeasure μ] (hends : Measurable ends)
    (hnext : Measurable fun p : α × β => next p.1 p.2)
    (later : ∀ c x, ends c ≤ ends (next c x)) : ∀ (s : ℕ) (places : Fin k → α),
    (Measure.pi fun _ : Fin s => μ) {x | t < life ends next s places x}
      = runs ends next μ t s places
  | 0, places => by
    by_cases h : ∀ i, t < ends (places i)
    · have : {x : Fin 0 → β | t < life ends next 0 places x} = Set.univ := by
        ext x; simp [life, lt_first_iff, h]
      rw [this, measure_univ]; simp [runs, h]
    · have : {x : Fin 0 → β | t < life ends next 0 places x} = ∅ := by
        ext x; simp [life, lt_first_iff, h]
      rw [this, measure_empty]; simp [runs, h]
  | s + 1, places => by
    by_cases h : ∀ i, t < ends (places i)
    · have : {x : Fin (s + 1) → β | t < life ends next (s + 1) places x} = Set.univ := by
        ext x; simpa using lt_life later (s + 1) places x h
      rw [this, measure_univ]; simp [runs, h]
    · simp only [runs, h, ite_false]
      set i := firstToEnd ends places with hidef
      set A : Set (β × (Fin s → β)) := {q | t < life ends next s
        (Function.update places i (next (places i) q.1)) q.2} with hA
      have hAm : MeasurableSet A := by
        refine Measurable.prodMk ?_ measurable_snd (measurableSet_life hends hnext s)
        have hx : Measurable fun q : β × (Fin s → β) => (places i, q.1) :=
          measurable_const.prodMk measurable_fst
        exact measurable_update'.comp (measurable_const.prodMk (hnext.comp hx))
      have hset : {x : Fin (s + 1) → β | t < life ends next (s + 1) places x}
          = MeasurableEquiv.piFinSuccAbove (fun _ => β) 0 ⁻¹' A := by
        ext x
        simp only [life, Set.mem_ofPred_eq, Set.mem_preimage, hA, ← hidef]
        rfl
      rw [hset, (measurePreserving_piFinSuccAbove (fun _ : Fin (s + 1) => μ) 0).measure_preimage
        hAm.nullMeasurableSet, Measure.prod_apply hAm]
      exact lintegral_congr fun x => measure_life hends hnext later s
        (Function.update places i (next (places i) x))

variable {first : Fin k → Measure α} [∀ i, IsProbabilityMeasure (first i)]
  [IsProbabilityMeasure μ]

theorem lasts_eq (hends : Measurable ends) (hnext : Measurable fun p : α × β => next p.1 p.2)
    (later : ∀ c x, ends c ≤ ends (next c x)) (s : ℕ) :
    lasts ends next first μ t s
      = ∑ n ∈ shares k s, ∏ i, (∫⁻ c, takes ends next μ t (n i) c ∂first i).toReal := by
  have hA := measurableSet_life (k := k) (t := t) hends hnext s
  have ht := measurable_takes (μ := μ) (t := t) (hends measurableSet_Ioi) hnext
  have hle : ∀ (n : ℕ) (c : α), takes ends next μ t n c ≤ 1 := by
    intro n
    induction n with
    | zero => intro c; simp only [takes]; split <;> simp
    | succ n ih =>
      intro c; simp only [takes]; split
      · simp
      · exact (lintegral_mono fun x => ih _).trans (by simp)
  have hfin : ∀ (n : ℕ) (i : Fin k), ∫⁻ c, takes ends next μ t n c ∂first i ≠ ⊤ := fun n i =>
    ((lintegral_mono fun c => hle n c).trans_lt (by simp)).ne
  rw [lasts, Measure.real, Measure.prod_apply hA]
  have : ∀ places : Fin k → α, (Measure.pi fun _ : Fin s => μ)
      (Prod.mk places ⁻¹' {p | t < life ends next s p.1 p.2})
        = ∑ n ∈ shares k s, ∏ i, takes ends next μ t (n i) (places i) := fun places =>
    (measure_life hends hnext later s places).trans (runs_eq (hends measurableSet_Ioi) hnext s _)
  simp_rw [this]
  rw [lintegral_finsetSum _ fun n _ => Finset.measurable_prod _ fun i _ =>
    (ht (n i)).comp (measurable_pi_apply i)]
  simp_rw [lintegral_pi_prod fun i => ht _]
  rw [ENNReal.toReal_sum fun n _ => ENNReal.prod_ne_top fun i _ => hfin (n i) i]
  exact sum_congr rfl fun n _ => ENNReal.toReal_prod _ _

omit [NeZero k] in
theorem onSpare_eq (hends : Measurable ends) (hnext : Measurable fun p : α × β => next p.1 p.2)
    (later : ∀ c x, ends c ≤ ends (next c x)) (i : Fin k) (n : ℕ) :
    onSpare ends next (first i) μ t n = (∫⁻ c, takes ends next μ t n c ∂first i).toReal := by
  have one : ∀ n : ℕ, lasts ends next (fun _ : Fin 1 => first i) μ t n
      = ∑ m ∈ range (n + 1), (∫⁻ c, takes ends next μ t m c ∂first i).toReal := by
    intro n
    rw [lasts_eq hends hnext later]
    refine sum_nbij' (fun m => m 0) (fun m _ => m) ?_ ?_ ?_ ?_ ?_
    · intro m hm; rw [mem_shares] at hm; simp at hm ⊢; omega
    · intro m hm; rw [mem_shares]; simp at hm ⊢; omega
    · intro m _; funext j; rw [Subsingleton.elim j 0]
    · intro m _; rfl
    · intro m _; simp
  cases n with
  | zero => simp [onSpare, one]
  | succ n => rw [onSpare, one, one, sum_range_succ]; ring

/-- **A group is its places, one at a time.** -/
theorem group_is_its_places (hends : Measurable ends)
    (hnext : Measurable fun p : α × β => next p.1 p.2)
    (later : ∀ c x, ends c ≤ ends (next c x)) (s : ℕ) :
    lasts ends next first μ t s
      = ∑ n ∈ shares k s, ∏ i, onSpare ends next (first i) μ t (n i) := by
  rw [lasts_eq hends hnext later]
  exact sum_congr rfl fun n _ => prod_congr rfl fun i _ =>
    (onSpare_eq hends hnext later i (n i)).symm

end Measurable

/-! ### Warm spares -/

theorem measurable_warm (κ : ℝ) : Measurable fun p : ℝ × ℝ => warm κ p.1 p.2 := by
  unfold warm
  exact Measurable.ite (measurableSet_lt measurable_snd (measurable_fst.const_mul κ))
    measurable_fst (by fun_prop)

theorem le_warm (κ c x : ℝ) : c ≤ warm κ c x := by
  unfold warm; split
  · exact le_rfl
  · linarith

theorem measurable_warmOrNot (κ : ℝ) :
    Measurable fun p : (ℝ × Bool) × (ℝ × Bool × Bool) => warmOrNot κ p.1 p.2 := by
  have hb : ∀ {f : (ℝ × Bool) × (ℝ × Bool × Bool) → Bool}, Measurable f →
      MeasurableSet {x | f x = true} := fun hf => hf (measurableSet_singleton true)
  have hc : Measurable fun p : (ℝ × Bool) × (ℝ × Bool × Bool) => p.1.1 := by fun_prop
  have hx : Measurable fun p : (ℝ × Bool) × (ℝ × Bool × Bool) => p.2.1 := by fun_prop
  unfold warmOrNot
  refine Measurable.ite ?_ measurable_fst (Measurable.ite ?_ (Measurable.ite ?_ ?_ ?_) ?_)
  · exact (hb (by fun_prop)).union (measurableSet_lt hx (hc.const_mul κ))
  · exact hb (by fun_prop)
  · exact hb (by fun_prop)
  · exact ((measurable_warm κ).comp (hc.prodMk hx)).prodMk measurable_const
  · exact measurable_fst
  · exact hc.prodMk measurable_const

theorem le_warmOrNot (κ : ℝ) (c : ℝ × Bool) (x : ℝ × Bool × Bool) : c.1 ≤ (warmOrNot κ c x).1 := by
  unfold warmOrNot
  split_ifs
  · exact le_rfl
  · exact le_warm κ _ _
  · exact le_rfl
  · exact le_rfl

/-- **Warm spares.** With spares alike, that age as they wait at any rate, the reliability of the
group is a sum of products of its places', each worked out all by itself. -/
theorem warm_spares (κ : ℝ) (first : Fin k → Measure ℝ) [∀ i, IsProbabilityMeasure (first i)]
    (spare : Measure ℝ) [IsProbabilityMeasure spare] (t : ℝ) (s : ℕ) :
    lasts id (warm κ) first spare t s
      = ∑ n ∈ shares k s, ∏ i, onSpare id (warm κ) (first i) spare t (n i) :=
  group_is_its_places measurable_id (measurable_warm κ) (le_warm κ) s

/-- **Warm spares whose switch or start may fail.** The same, the chances being the same of every
spare. -/
theorem warm_spares_or_not (κ : ℝ) (first : Fin k → Measure (ℝ × Bool))
    [∀ i, IsProbabilityMeasure (first i)] (spare : Measure (ℝ × Bool × Bool))
    [IsProbabilityMeasure spare] (t : ℝ) (s : ℕ) :
    lasts Prod.fst (warmOrNot κ) first spare t s
      = ∑ n ∈ shares k s, ∏ i, onSpare Prod.fst (warmOrNot κ) (first i) spare t (n i) :=
  group_is_its_places measurable_fst (measurable_warmOrNot κ) (le_warmOrNot κ) s

/-! ### One place -/

omit [MeasurableSpace β] in
theorem life_one {next : ℝ → β → ℝ} : ∀ (n : ℕ) (place : Fin 1 → ℝ) (xs : Fin (n + 1) → β),
    life id next (n + 1) place xs
      = next (life id next n place (Fin.init xs)) (xs (Fin.last n))
  | 0, place, xs => by
    have h : ∀ i : Fin 1, i = 0 := fun i => Subsingleton.elim _ _
    simp [life, h]
  | n + 1, place, xs => by
    have ih := life_one (next := next) n (Function.update place (firstToEnd id place)
      (next (place (firstToEnd id place)) (xs 0))) (Fin.tail xs)
    rw [life, ih, life, ← Fin.tail_init_eq_init_tail]
    rfl

theorem measurable_life {n : ℕ} (κ : ℝ) :
    Measurable fun p : (Fin 1 → ℝ) × (Fin n → ℝ) => life id (warm κ) n p.1 p.2 :=
  measurable_of_Ioi fun _ => measurableSet_life measurable_id (measurable_warm κ) n

theorem warm_le_iff {κ c x t : ℝ} : warm κ c x ≤ t ↔ c ≤ t ∧ x ≤ t - (1 - κ) * c := by
  unfold warm; split
  · constructor
    · intro h; exact ⟨h, by linarith⟩
    · exact fun h => h.1
  · constructor
    · intro h; constructor <;> linarith
    · rintro ⟨_, h⟩; linarith

/-- A place without a spare ends with its first unit. -/
theorem endsAt_zero (κ : ℝ) (first spare : Measure ℝ) [IsProbabilityMeasure first]
    [IsProbabilityMeasure spare] :
    endsAt κ first spare 0 = first := by
  have h : ∀ i : Fin 1, i = 0 := fun i => Subsingleton.elim _ _
  have : (fun p : (Fin 1 → ℝ) × (Fin 0 → ℝ) => life id (warm κ) 0 p.1 p.2)
      = (fun x : Fin 1 → ℝ => x 0) ∘ Prod.fst := by
    funext p; simp [life, h]
  rw [endsAt, this, ← Measure.map_map (measurable_pi_apply 0) measurable_fst,
    show ((Measure.pi fun _ : Fin 1 => first).prod (Measure.pi fun _ : Fin 0 => spare)).map Prod.fst
      = Measure.pi fun _ : Fin 1 => first from Measure.fst_prod]
  exact (measurePreserving_eval (fun _ : Fin 1 => first) 0).map_eq

/-- **One place.** With one spare more it has ended by `t` if it called on that spare at some
`c ≤ t`, and the spare's life is no more than `t - (1 - κ) * c`: an integral over `c`. -/
theorem endsAt_succ (κ : ℝ) (first spare : Measure ℝ) [IsProbabilityMeasure first]
    [IsProbabilityMeasure spare] (n : ℕ) (t : ℝ) :
    endsAt κ first spare (n + 1) (Set.Iic t)
      = ∫⁻ c in Set.Iic t, spare (Set.Iic (t - (1 - κ) * c)) ∂endsAt κ first spare n := by
  set A : Set (ℝ × ℝ) := {q | warm κ q.1 q.2 ≤ t} with hA
  have hAm : MeasurableSet A := (measurable_warm κ) measurableSet_Iic
  have hlife := measurable_life (n := n) κ
  have hslice : ∀ c, spare (Prod.mk c ⁻¹' A)
      = (Set.Iic t).indicator (fun c => spare (Set.Iic (t - (1 - κ) * c))) c := by
    intro c
    by_cases h : c ≤ t
    · rw [Set.indicator_of_mem (by exact h)]
      congr 1; ext x; simp [hA, warm_le_iff, h]
    · rw [Set.indicator_of_notMem (by exact h)]
      have : Prod.mk c ⁻¹' A = ∅ := by ext x; simp [hA, warm_le_iff, h]
      rw [this, measure_empty]
  rw [endsAt, Measure.map_apply (measurable_life κ) measurableSet_Iic,
    ← lintegral_indicator measurableSet_Iic]
  simp_rw [← hslice]
  have hg : Measurable fun p : (Fin 1 → ℝ) × (Fin n → ℝ) =>
      spare (Prod.mk (life id (warm κ) n p.1 p.2) ⁻¹' A) :=
    (measurable_measure_prodMk_left hAm).comp hlife
  rw [endsAt, lintegral_map (measurable_measure_prodMk_left hAm) hlife,
    lintegral_prod _ hg.aemeasurable,
    Measure.prod_apply ((measurable_life κ) measurableSet_Iic)]
  refine lintegral_congr fun place => ?_
  set B : Set (ℝ × (Fin n → ℝ)) := {q | warm κ (life id (warm κ) n place q.2) q.1 ≤ t} with hB
  have hBm : MeasurableSet B := by
    have : Measurable fun q : ℝ × (Fin n → ℝ) => (life id (warm κ) n place q.2, q.1) :=
      (hlife.comp (measurable_const.prodMk measurable_snd)).prodMk measurable_fst
    exact this hAm
  have hset : Prod.mk place ⁻¹' ((fun p : (Fin 1 → ℝ) × (Fin (n + 1) → ℝ) =>
        life id (warm κ) (n + 1) p.1 p.2) ⁻¹' Set.Iic t)
      = MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last n) ⁻¹' B := by
    ext xs
    simp only [Set.mem_preimage, Set.mem_Iic, life_one]
    have : (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last n) xs)
        = (xs (Fin.last n), Fin.init xs) := by
      refine Prod.ext rfl (funext fun j => ?_)
      simp [MeasurableEquiv.piFinSuccAbove, Fin.init]
    rw [this]; rfl
  rw [hset, (measurePreserving_piFinSuccAbove (fun _ : Fin (n + 1) => spare)
    (Fin.last n)).measure_preimage hBm.nullMeasurableSet, Measure.prod_apply_symm hBm]
  rfl

/-- What `onSpare` takes for a place is that distribution's. -/
theorem lasts_one (κ : ℝ) (first spare : Measure ℝ) [IsProbabilityMeasure first]
    [IsProbabilityMeasure spare] (n : ℕ) (t : ℝ) :
    lasts id (warm κ) (fun _ : Fin 1 => first) spare t n
      = 1 - (endsAt κ first spare n).real (Set.Iic t) := by
  have h := measurable_life (n := n) κ
  have : IsProbabilityMeasure (endsAt κ first spare n) :=
    ⟨by rw [endsAt, Measure.map_apply h MeasurableSet.univ]; simp⟩
  rw [← probReal_compl_eq_one_sub measurableSet_Iic, Set.compl_Iic, lasts, Measure.real, Measure.real,
    endsAt, Measure.map_apply h measurableSet_Ioi]
  rfl

end Repyability.Spares
