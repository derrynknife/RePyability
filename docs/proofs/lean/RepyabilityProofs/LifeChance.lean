import Mathlib
import RepyabilityProofs.LifeOverTime
import RepyabilityProofs.WarmSparesProof

/-!
# The chances of a system's life

The parts' lives are left to chance, independently of each other. Then the reliability that
RePyability works out from each part's chance of lasting past `t` is the system's chance of lasting
past `t`. The mean life is the area under it, and the failure density is the sum, over the parts,
of each part's own density times how much hangs on it.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

namespace Repyability

section Events

variable {P Ω : Type*} [DecidableEq P] {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
  {β : P → Type*} {m : ∀ i, MeasurableSpace (β i)} {X : ∀ i, Ω → β i}

/-- An event that depends on finitely many parts can be measured if each part can. -/
theorem measurableSet_of_dependsOn {U : Finset P} {E : (P → Prop) → Prop} (hE : DependsOn E U)
    {A : P → Set Ω} (hA : ∀ i ∈ U, MeasurableSet (A i)) :
    MeasurableSet {ω | E fun i => ω ∈ A i} := by
  classical
  have e : {ω | E fun i => ω ∈ A i} =
      ⋃ s ∈ U.powerset, {ω | E (· ∈ s)} ∩ ⋂ i ∈ U, if i ∈ s then A i else (A i)ᶜ := by
    ext ω
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_inter_iff, Set.mem_iInter,
      Finset.mem_powerset, exists_prop]
    constructor
    · intro h
      refine ⟨U.filter fun i => ω ∈ A i, Finset.filter_subset _ _, ?_, fun i hi => ?_⟩
      · exact (hE _ _ fun i hi => by simp [hi]).1 h
      · by_cases h : ω ∈ A i <;> simp [hi, h]
    · rintro ⟨s, -, h, h'⟩
      refine (hE _ _ fun i hi => ?_).1 h
      have := h' i hi
      by_cases hs : i ∈ s <;> simp_all
  rw [e]
  refine Finset.measurableSet_biUnion _ fun s _ => (MeasurableSet.const _).inter ?_
  refine Finset.measurableSet_biInter _ fun i hi => ?_
  split_ifs
  · exact hA i hi
  · exact (hA i hi).compl

/-- **What is left to chance independently is weighed as the calculator weighs it.** Part `i` works
when its value is in `B i`. The chance of an event is the sum over the combinations in which it
happens of the product of each part's chance. -/
theorem chance_eq_total (hX : iIndepFun X μ) (hm : ∀ i, Measurable (X i)) {B : ∀ i, Set (β i)}
    (hB : ∀ i, MeasurableSet (B i)) {U : Finset P} {E : (P → Prop) → Prop} (hE : DependsOn E U) :
    μ {ω | E fun i => X i ω ∈ B i} =
      total U (fun i => μ (X i ⁻¹' B i)) (fun i => μ (X i ⁻¹' (B i)ᶜ)) E := by
  classical
  have e : {ω | E fun i => X i ω ∈ B i} = ⋃ s ∈ U.powerset.filter fun s => E (· ∈ s),
      ⋂ i ∈ U, X i ⁻¹' (if i ∈ s then B i else (B i)ᶜ) := by
    ext ω
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion, Set.mem_iInter, Finset.mem_filter,
      Finset.mem_powerset, exists_prop, Set.mem_preimage]
    constructor
    · intro h
      refine ⟨U.filter fun i => X i ω ∈ B i, ⟨Finset.filter_subset _ _, ?_⟩, fun i hi => ?_⟩
      · exact (hE _ _ fun i hi => by simp [hi]).1 h
      · by_cases h : X i ω ∈ B i <;> simp [hi, h]
    · rintro ⟨s, ⟨-, h⟩, h'⟩
      refine (hE _ _ fun i hi => ?_).1 h
      have := h' i hi
      by_cases hs : i ∈ s <;> simp_all
  have hset : ∀ s : Finset P, ∀ i, MeasurableSet (if i ∈ s then B i else (B i)ᶜ) := by
    intro s i
    split_ifs
    · exact hB i
    · exact (hB i).compl
  rw [e, measure_biUnion_finset, total_eq, ← Finset.sum_filter]
  · refine Finset.sum_congr (by ext; simp) fun s _ => ?_
    rw [(iIndepFun_iff_measure_inter_preimage_eq_mul.1 hX) U fun i _ => hset s i, chance]
    refine Finset.prod_congr rfl fun i _ => ?_
    split_ifs <;> rfl
  · -- Two combinations differ in a part, which both works and fails in neither.
    intro s hs s' hs' hne
    rw [Function.onFun, Set.disjoint_left]
    intro ω h h'
    simp only [Set.mem_iInter, Set.mem_preimage] at h h'
    refine hne (Finset.ext fun i => ?_)
    simp only [Finset.coe_filter, Finset.mem_powerset, Set.mem_ofPred_eq] at hs hs'
    by_cases hi : i ∈ U
    · have h1 := h i hi
      have h2 := h' i hi
      by_cases a : i ∈ s <;> by_cases b : i ∈ s' <;> simp_all
    · exact iff_of_false (fun h => hi (hs.1 h)) fun h => hi (hs'.1 h)
  · exact fun s _ => Finset.measurableSet_biInter _ fun i _ => (hm i) (hset s i)

end Events

/-! ### Lasting past a time -/

section Lasting

variable {V P Ω : Type*} [DecidableEq V] [DecidableEq P] {mΩ : MeasurableSpace Ω} {μ : Measure Ω}
  {T : P → Ω → ℝ≥0∞} {D : Diagram V P}

theorem Diagram.lt_life (hD : D.Valid) (T : P → ℝ≥0∞) (t : ℝ≥0) :
    (t : ℝ≥0∞) < D.life T ↔ D.Works fun i => (t : ℝ≥0∞) < T i :=
  lt_lastsUntil D.works_coherent (Diagram.works_dependsOn hD) t

/-- **The reliability at `t` is the chance that the system lasts past `t`.** The parts' lives are
independent, and `T i` is the life of part `i`. -/
theorem chance_of_lasting (hD : D.Valid) (hT : iIndepFun T μ) (hm : ∀ i, Measurable (T i))
    (t : ℝ≥0) :
    μ {ω | (t : ℝ≥0∞) < D.life fun i => T i ω} =
      D.reliability (fun i => μ {ω | (t : ℝ≥0∞) < T i ω}) fun i => μ {ω | T i ω ≤ t} := by
  have := chance_eq_total hT hm (B := fun _ => Set.Ioi (t : ℝ≥0∞)) (fun _ => measurableSet_Ioi)
    (Diagram.works_dependsOn hD)
  simp only [Diagram.lt_life hD]
  rw [Set.compl_Ioi] at this
  exact this

/-- And the unreliability is the chance that it has failed by then. -/
theorem chance_of_failing (hD : D.Valid) (hT : iIndepFun T μ) (hm : ∀ i, Measurable (T i))
    (t : ℝ≥0) :
    μ {ω | (D.life fun i => T i ω) ≤ t} =
      D.unreliability (fun i => μ {ω | (t : ℝ≥0∞) < T i ω}) fun i => μ {ω | T i ω ≤ t} := by
  have := chance_eq_total hT hm (B := fun _ => Set.Ioi (t : ℝ≥0∞)) (fun _ => measurableSet_Ioi)
    (Diagram.works_dependsOn hD).not
  have e : {ω | (D.life fun i => T i ω) ≤ t} = {ω | ¬ D.Works fun i => (t : ℝ≥0∞) < T i ω} := by
    ext ω
    exact not_lt.symm.trans (not_congr (Diagram.lt_life hD _ t))
  rw [Set.compl_Ioi] at this
  rw [e]
  exact this

/-- **What RePyability works out at `t`**, by any of its decompositions, is the chance that the
system lasts past `t` and the chance that it has failed by then. -/
theorem values_over_time (hD : D.Valid) {d : Decomposition P} (h : Decomposes D d)
    {pivot : Finset (Finset (Term P)) → Term P} (hp : Pivots pivot) [IsProbabilityMeasure μ]
    (hT : iIndepFun T μ) (hm : ∀ i, Measurable (T i)) (t : ℝ≥0) :
    d.values pivot (fun i => μ {ω | (t : ℝ≥0∞) < T i ω}) (fun i => μ {ω | T i ω ≤ t}) =
      (μ {ω | (t : ℝ≥0∞) < D.life fun i => T i ω}, μ {ω | (D.life fun i => T i ω) ≤ t}) := by
  rw [chance_of_lasting hD hT hm, chance_of_failing hD hT hm]
  refine values_eq hD h hp fun i _ => ?_
  have : {ω | T i ω ≤ t} = {ω | (t : ℝ≥0∞) < T i ω}ᶜ := by ext; simp
  rw [this]
  exact prob_add_prob_compl (measurableSet_lt measurable_const (hm i))

/-- How long a system lasts can be measured. -/
theorem measurable_life (hD : D.Valid) (hm : ∀ i, Measurable (T i)) :
    Measurable fun ω => D.life fun i => T i ω := by
  refine measurable_of_Ioi fun c => ?_
  have key : ∀ t : ℝ≥0, MeasurableSet {ω | (t : ℝ≥0∞) < D.life fun i => T i ω} := fun t => by
    simp only [Diagram.lt_life hD]
    exact measurableSet_of_dependsOn (Diagram.works_dependsOn hD)
      (A := fun i => {ω | (t : ℝ≥0∞) < T i ω}) fun i _ => measurableSet_lt measurable_const (hm i)
  induction c using ENNReal.recTopCoe with
  | top => simp
  | coe t => exact key t

/-- A life is as long as the time that it lasts. -/
theorem life_eq_area (a : ℝ≥0∞) :
    a = ∫⁻ t in Set.Ioi (0 : ℝ), {t : ℝ | ENNReal.ofReal t < a}.indicator 1 t := by
  have hm : MeasurableSet {t : ℝ | ENNReal.ofReal t < a} :=
    measurableSet_lt ENNReal.measurable_ofReal measurable_const
  rw [lintegral_indicator_one hm, Measure.restrict_apply hm]
  induction a using ENNReal.recTopCoe with
  | top => simp
  | coe a =>
    have : {t : ℝ | ENNReal.ofReal t < a} ∩ Set.Ioi 0 = Set.Ioo 0 (a : ℝ) := by
      ext t
      simp only [Set.mem_inter_iff, Set.mem_ofPred_eq, Set.mem_Ioi, Set.mem_Ioo]
      rw [and_comm]
      refine and_congr_right fun ht => ?_
      rw [← ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_lt_ofReal_iff_of_nonneg ht.le]
    rw [this, Real.volume_Ioo, sub_zero, ENNReal.ofReal_coe_nnreal]

/-- **The mean life is the area under the reliability.** -/
theorem mean_life (hD : D.Valid) [SFinite μ] (hT : iIndepFun T μ) (hm : ∀ i, Measurable (T i)) :
    ∫⁻ ω, D.life (fun i => T i ω) ∂μ =
      ∫⁻ t in Set.Ioi (0 : ℝ), D.reliability (fun i => μ {ω | ENNReal.ofReal t < T i ω})
        fun i => μ {ω | T i ω ≤ ENNReal.ofReal t} := by
  have hL := measurable_life hD hm
  have hmeas : MeasurableSet {p : Ω × ℝ | ENNReal.ofReal p.2 < D.life fun i => T i p.1} :=
    measurableSet_lt (ENNReal.measurable_ofReal.comp measurable_snd) (hL.comp measurable_fst)
  calc ∫⁻ ω, D.life (fun i => T i ω) ∂μ
      = ∫⁻ ω, (∫⁻ t in Set.Ioi (0 : ℝ), {p : Ω × ℝ | ENNReal.ofReal p.2 <
          D.life fun i => T i p.1}.indicator (1 : Ω × ℝ → ℝ≥0∞) (ω, t)) ∂μ :=
        lintegral_congr fun ω => life_eq_area _
    _ = ∫⁻ t in Set.Ioi (0 : ℝ), (∫⁻ ω, {p : Ω × ℝ | ENNReal.ofReal p.2 <
          D.life fun i => T i p.1}.indicator (1 : Ω × ℝ → ℝ≥0∞) (ω, t) ∂μ) :=
        lintegral_lintegral_swap (measurable_one.indicator hmeas).aemeasurable
    _ = _ := lintegral_congr fun t => by
        have := chance_of_lasting hD hT hm t.toNNReal
        rw [show ((t.toNNReal : ℝ≥0) : ℝ≥0∞) = ENNReal.ofReal t from rfl] at this
        rw [← this, ← lintegral_indicator_one (measurableSet_lt measurable_const hL)]
        rfl

end Lasting

/-! ### Parts that are systems themselves -/

section Groups

variable {V P : Type*} [DecidableEq V] [Fintype P] [DecidableEq P] {D : Diagram V P}

/-- **A part may be a group of units.** All that is drawn for part `i` is `ω i` (the lives of a
group's units, or whatever else decides how long it lasts), and `L i` is how long it lasts then. The
system's reliability is the diagram's, at each part's own chance of lasting. -/
theorem groups_in_a_diagram (hD : D.Valid) {Ω : P → Type*} {m : ∀ i, MeasurableSpace (Ω i)}
    {ν : ∀ i, Measure (Ω i)} [∀ i, IsProbabilityMeasure (ν i)] {L : ∀ i, Ω i → ℝ≥0∞}
    (hL : ∀ i, Measurable (L i)) (t : ℝ≥0) :
    Measure.pi ν {ω | (t : ℝ≥0∞) < D.life fun i => L i (ω i)} =
      D.reliability (fun i => ν i {x | (t : ℝ≥0∞) < L i x}) fun i => ν i {x | L i x ≤ t} := by
  have one : ∀ i, ∀ A : Set (Ω i), MeasurableSet A → Measure.pi ν {ω | ω i ∈ A} = ν i A :=
    fun i A hA => (measurePreserving_eval ν i).measure_preimage hA.nullMeasurableSet
  rw [chance_of_lasting hD (iIndepFun_pi fun i => (hL i).aemeasurable)
    fun i => (hL i).comp (measurable_pi_apply i)]
  congr 1 <;> funext i
  · exact one i _ (measurableSet_lt measurable_const (hL i))
  · exact one i _ (measurableSet_le (hL i) measurable_const)

/-- **A diagram within a diagram.** Part `i` is a diagram itself, whose units' lives are independent
with the distributions `ν i`. -/
theorem diagram_in_a_diagram (hD : D.Valid) {V' P' : P → Type*} [∀ i, DecidableEq (V' i)]
    [∀ i, Fintype (P' i)] [∀ i, DecidableEq (P' i)] {inner : ∀ i, Diagram (V' i) (P' i)}
    (hi : ∀ i, (inner i).Valid) {ν : ∀ i, P' i → Measure ℝ≥0∞}
    [∀ i j, IsProbabilityMeasure (ν i j)] (t : ℝ≥0) :
    (Measure.pi fun i => Measure.pi (ν i)) {ω | (t : ℝ≥0∞) < D.life fun i => (inner i).life (ω i)} =
      D.reliability
        (fun i => (inner i).reliability (fun j => ν i j (Set.Ioi t)) fun j => ν i j (Set.Iic t))
        fun i => (inner i).unreliability (fun j => ν i j (Set.Ioi t)) fun j => ν i j (Set.Iic t) := by
  have own : ∀ i, iIndepFun (fun j (ω : P' i → ℝ≥0∞) => ω j) (Measure.pi (ν i)) := fun i =>
    iIndepFun_pi (X := fun _ => id) fun _ => aemeasurable_id
  have one : ∀ i j, ∀ A : Set ℝ≥0∞, MeasurableSet A → Measure.pi (ν i) {ω | ω j ∈ A} = ν i j A :=
    fun i j A hA => (measurePreserving_eval (ν i) j).measure_preimage hA.nullMeasurableSet
  rw [groups_in_a_diagram hD (L := fun i => (inner i).life)
    fun i => measurable_life (hi i) fun j => measurable_pi_apply j]
  congr 1 <;> funext i
  · rw [chance_of_lasting (hi i) (own i) fun j => measurable_pi_apply j]
    congr 1 <;> funext j
    · exact one i j _ measurableSet_Ioi
    · exact one i j _ measurableSet_Iic
  · rw [chance_of_failing (hi i) (own i) fun j => measurable_pi_apply j]
    congr 1 <;> funext j
    · exact one i j _ measurableSet_Ioi
    · exact one i j _ measurableSet_Iic

omit [Fintype P] in
/-- The same sum in real numbers. -/
theorem toReal_total {U : Finset P} {p q : P → ℝ≥0∞} (hp : ∀ i, p i ≠ ∞) (hq : ∀ i, q i ≠ ∞)
    (E : (P → Prop) → Prop) :
    (total U p q E).toReal = total U (fun i => (p i).toReal) (fun i => (q i).toReal) E := by
  classical
  have h : ∀ (s : Finset P) (i : P), (if i ∈ s then p i else q i) ≠ ∞ := fun s i => by
    split_ifs
    · exact hp i
    · exact hq i
  have h' : ∀ s : Finset P, chance U p q s ≠ ∞ := fun s => ENNReal.prod_ne_top fun i _ => h s i
  rw [total, total, ENNReal.toReal_sum fun s _ => h' s]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [chance, ENNReal.toReal_prod, chance]
  exact Finset.prod_congr rfl fun i _ => by split_ifs <;> rfl

/-- **Groups with spares in a diagram.** Part `i` has `k i` units running and `s i` spares alike,
that age as they wait at `κ i` times the rate of a running one (a plain part has one running and no
spares). The system's reliability is the diagram's, at what `warm_spares` gives for each group. -/
theorem spares_in_a_diagram (hD : D.Valid) {k s : P → ℕ} [∀ i, NeZero (k i)] (κ : P → ℝ)
    (first : ∀ i, Fin (k i) → Measure ℝ) [∀ i j, IsProbabilityMeasure (first i j)]
    (spare : P → Measure ℝ) [∀ i, IsProbabilityMeasure (spare i)] (t : ℝ≥0) :
    (Measure.pi fun i => (Measure.pi (first i)).prod (Measure.pi fun _ : Fin (s i) => spare i)).real
        {ω | (t : ℝ≥0∞) < D.life fun i =>
          ENNReal.ofReal (Spares.life id (Spares.warm (κ i)) (s i) (ω i).1 (ω i).2)} =
      let lasts := fun i => ∑ n ∈ Spares.shares (k i) (s i),
        ∏ j, Spares.onSpare id (Spares.warm (κ i)) (first i j) (spare i) t (n j)
      D.reliability lasts fun i => 1 - lasts i := by
  have hm : ∀ i, Measurable fun x : (Fin (k i) → ℝ) × (Fin (s i) → ℝ) =>
      Spares.life id (Spares.warm (κ i)) (s i) x.1 x.2 := fun i =>
    measurable_of_Ioi fun _ =>
      Spares.measurableSet_life measurable_id (Spares.measurable_warm (κ i)) (s i)
  have e : ∀ x : ℝ, (t : ℝ≥0∞) < ENNReal.ofReal x ↔ (t : ℝ) < x := fun x => by
    rw [← ENNReal.ofReal_coe_nnreal, ENNReal.ofReal_lt_ofReal_iff_of_nonneg t.coe_nonneg]
  have g := groups_in_a_diagram hD (Ω := fun i => (Fin (k i) → ℝ) × (Fin (s i) → ℝ))
    (ν := fun i => (Measure.pi (first i)).prod (Measure.pi fun _ : Fin (s i) => spare i))
    (L := fun i x => ENNReal.ofReal (Spares.life id (Spares.warm (κ i)) (s i) x.1 x.2))
    (fun i => (hm i).ennreal_ofReal) t
  rw [Measure.real, g, Diagram.reliability, toReal_total (fun i => measure_ne_top _ _) fun i => measure_ne_top _ _]
  dsimp only
  have h1 : ∀ i, (((Measure.pi (first i)).prod (Measure.pi fun _ : Fin (s i) => spare i))
      {x | (t : ℝ≥0∞) < ENNReal.ofReal (Spares.life id (Spares.warm (κ i)) (s i) x.1 x.2)}).toReal =
        ∑ n ∈ Spares.shares (k i) (s i),
          ∏ j, Spares.onSpare id (Spares.warm (κ i)) (first i j) (spare i) t (n j) := fun i => by
    rw [← Spares.warm_spares]
    simp only [e]
    rfl
  have h2 : ∀ i, (((Measure.pi (first i)).prod (Measure.pi fun _ : Fin (s i) => spare i))
      {x | ENNReal.ofReal (Spares.life id (Spares.warm (κ i)) (s i) x.1 x.2) ≤ t}).toReal =
        1 - ∑ n ∈ Spares.shares (k i) (s i),
          ∏ j, Spares.onSpare id (Spares.warm (κ i)) (first i j) (spare i) t (n j) := fun i => by
    rw [← h1 i]
    have := probReal_compl_eq_one_sub (μ := (Measure.pi (first i)).prod
      (Measure.pi fun _ : Fin (s i) => spare i))
      (measurableSet_lt (measurable_const (a := (t : ℝ≥0∞))) (hm i).ennreal_ofReal)
    rw [← Measure.real, ← Measure.real, ← this]
    congr 1
    ext x
    simp
  simp only [h1, h2]
  rfl

end Groups

/-! ### The density and the failure rate -/

section Density

variable {P : Type*} [DecidableEq P]

theorem given_comm {a b : P} (h : a ≠ b) (on on' : Prop) (works : P → Prop) :
    given a on (given b on' works) = given b on' (given a on works) := by
  funext i
  by_cases ha : i = a
  · subst ha
    simp [given, h]
  · simp [given, ha]

/-- How a sum over the combinations changes as the parts' chances do. -/
theorem hasDerivAt_total {R F : P → ℝ → ℝ} {f : P → ℝ} {t : ℝ} {U : Finset P}
    (hR : ∀ i ∈ U, HasDerivAt (R i) (-f i) t) (hF : ∀ i ∈ U, HasDerivAt (F i) (f i) t) :
    ∀ E : (P → Prop) → Prop, HasDerivAt (fun x => total U (R · x) (F · x) E)
      (∑ i ∈ U, f i * (total (U.erase i) (R · t) (F · t) (fun works => E (given i False works)) -
        total (U.erase i) (R · t) (F · t) fun works => E (given i True works))) t := by
  classical
  induction U using Finset.induction_on with
  | empty => intro E; simpa [total_eq, chance] using hasDerivAt_const t _
  | insert a U ha ih =>
    intro E
    have ih := ih (fun i hi => hR i (Finset.mem_insert_of_mem hi))
      fun i hi => hF i (Finset.mem_insert_of_mem hi)
    have h1 := ((hR a (Finset.mem_insert_self a U)).mul (ih fun works => E (given a True works))).add
      ((hF a (Finset.mem_insert_self a U)).mul (ih fun works => E (given a False works)))
    simp only [total_insert ha]
    refine h1.congr_deriv ?_
    rw [Finset.sum_insert ha, Finset.erase_insert ha]
    have each : ∀ i ∈ U, ∀ on : Prop,
        total ((insert a U).erase i) (R · t) (F · t) (fun works => E (given i on works)) =
          R a t * total (U.erase i) (R · t) (F · t) (fun works => E (given a True (given i on works))) +
          F a t * total (U.erase i) (R · t) (F · t)
            fun works => E (given a False (given i on works)) := by
      intro i hi on
      have hne : i ≠ a := fun e => ha (e ▸ hi)
      rw [Finset.erase_insert_of_ne hne.symm, total_insert fun h => ha (Finset.mem_of_mem_erase h)]
      simp only [given_comm hne]
    have others : ∑ i ∈ U, f i *
        (total ((insert a U).erase i) (R · t) (F · t) (fun works => E (given i False works)) -
          total ((insert a U).erase i) (R · t) (F · t) fun works => E (given i True works)) =
        R a t * ∑ i ∈ U, f i *
          (total (U.erase i) (R · t) (F · t) (fun works => E (given a True (given i False works))) -
            total (U.erase i) (R · t) (F · t)
              fun works => E (given a True (given i True works))) +
        F a t * ∑ i ∈ U, f i *
          (total (U.erase i) (R · t) (F · t) (fun works => E (given a False (given i False works))) -
            total (U.erase i) (R · t) (F · t)
              fun works => E (given a False (given i True works))) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [each i hi, each i hi]
      ring
    rw [others]
    ring

variable {V : Type*} {D : Diagram V P}

/-- How much hangs on a part: the reliability were it sure to work, less that were it sure to
fail. -/
noncomputable def Diagram.hangsOn (D : Diagram V P) (p q : P → ℝ) (i : P) : ℝ :=
  D.reliability (Function.update p i 1) (Function.update q i 0) -
    D.reliability (Function.update p i 0) (Function.update q i 1)

theorem total_congr_parts {U : Finset P} {p q p' q' : P → ℝ} (h : ∀ i ∈ U, p i = p' i ∧ q i = q' i)
    (E : (P → Prop) → Prop) : total U p q E = total U p' q' E := by
  simp only [total_eq]
  refine Finset.sum_congr rfl fun s _ => ?_
  have : chance U p q s = chance U p' q' s :=
    Finset.prod_congr rfl fun i hi => by rw [(h i hi).1, (h i hi).2]
  rw [this]

/-- **The failure density is a sum over the parts**: each part's own density times how much hangs on
it. `R i` and `F i` are the chances that part `i` has and has not lasted, and `f i` its density. -/
theorem density_eq {R F : P → ℝ → ℝ} {f : P → ℝ} {t : ℝ}
    (hR : ∀ i ∈ D.parts, HasDerivAt (R i) (-f i) t) (hF : ∀ i ∈ D.parts, HasDerivAt (F i) (f i) t) :
    HasDerivAt (fun x => D.reliability (R · x) (F · x))
      (-∑ i ∈ D.parts, f i * D.hangsOn (R · t) (F · t) i) t := by
  refine (hasDerivAt_total hR hF D.Works).congr_deriv ?_
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have split : ∀ x y : ℝ, D.reliability (Function.update (R · t) i x) (Function.update (F · t) i y) =
      x * total (D.parts.erase i) (R · t) (F · t) (fun works => D.Works (given i True works)) +
        y * total (D.parts.erase i) (R · t) (F · t) fun works => D.Works (given i False works) := by
    intro x y
    have h : ∀ j ∈ D.parts.erase i, Function.update (R · t) i x j = R j t ∧
        Function.update (F · t) i y j = F j t := fun j hj => by
      simp [Finset.ne_of_mem_erase hj]
    rw [Diagram.reliability]
    conv_lhs => rw [← Finset.insert_erase hi]
    rw [total_insert (Finset.notMem_erase i _), total_congr_parts h, total_congr_parts h]
    simp
  rw [Diagram.hangsOn, split, split]
  ring

/-- **The failure rate is the density over the reliability**: at that rate the reliability's
logarithm falls. -/
theorem failure_rate_eq {R F : P → ℝ → ℝ} {f : P → ℝ} {t : ℝ}
    (hR : ∀ i ∈ D.parts, HasDerivAt (R i) (-f i) t) (hF : ∀ i ∈ D.parts, HasDerivAt (F i) (f i) t)
    (h0 : D.reliability (R · t) (F · t) ≠ 0) :
    HasDerivAt (fun x => -Real.log (D.reliability (R · x) (F · x)))
      ((∑ i ∈ D.parts, f i * D.hangsOn (R · t) (F · t) i) / D.reliability (R · t) (F · t)) t := by
  refine ((density_eq hR hF).log h0).neg.congr_deriv ?_
  ring

end Density

end Repyability
