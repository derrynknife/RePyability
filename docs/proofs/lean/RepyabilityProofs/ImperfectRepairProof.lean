import RepyabilityProofs.ImperfectRepair

namespace Repyability.Repairs

open MeasureTheory ProbabilityTheory Finset Set

theorem ageOne_eq (q : ℝ) (x : ℕ → ℝ) (n : ℕ) : ageOne q x (n + 1) = q * ran x n := by
  induction n with
  | zero => simp [ageOne, ran]
  | succ n ih => rw [ageOne, ih, ran, ran, Finset.sum_range_succ _ (n + 1)]; ring

theorem ageTwo_eq (q : ℝ) (x : ℕ → ℝ) (n : ℕ) : ageTwo q x (n + 1) = q * failsAt q x n := rfl

theorem ran_eq (q : ℝ) (x : ℕ → ℝ) (n : ℕ) :
    ran x n = failsAt q x n + (1 - q) * ∑ i ∈ Finset.range n, failsAt q x i := by
  induction n with
  | zero => simp [ran, failsAt, ageTwo]
  | succ n ih =>
    rw [ran, Finset.sum_range_succ, ← ran, ih, Finset.sum_range_succ _ n, failsAt,
      failsAt, ageTwo_eq, failsAt]
    ring

/-! ### the numbers of the mixture -/

/-- The weights with which the hazard used up is a mixture of exponential ones. -/
noncomputable def weight (r : ℝ) : ℕ → ℕ → ℝ
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, 0 => 1 + ∑ k ∈ Finset.range (n + 1), weight r n k * (r ^ (k + 1) / (1 - r ^ (k + 1)))
  | n + 1, k + 1 => -(weight r n k * (r ^ (k + 1) / (1 - r ^ (k + 1))))

noncomputable def generating (r : ℝ) (n : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range (n + 1), weight r n k * x ^ k

theorem generating_succ (r : ℝ) (n : ℕ) (x : ℝ) :
    generating r (n + 1) x = 1 + ∑ k ∈ Finset.range (n + 1),
      weight r n k * (r ^ (k + 1) / (1 - r ^ (k + 1))) * (1 - x ^ (k + 1)) := by
  rw [generating, Finset.sum_range_succ']
  simp only [weight, pow_zero, mul_one, mul_sub, Finset.sum_sub_distrib, neg_mul,
    Finset.sum_neg_distrib]
  ring

variable {r : ℝ}

theorem one_sub_pow_pos (h0 : 0 ≤ r) (h1 : r < 1) (j : ℕ) : 0 < 1 - r ^ (j + 1) :=
  sub_pos.2 (pow_lt_one₀ h0 h1 (Nat.succ_ne_zero j))

theorem generating_sub (h0 : 0 ≤ r) (h1 : r < 1) (n : ℕ) (x : ℝ) :
    generating r (n + 1) x - generating r (n + 1) (r * x) = -(r * x) * generating r n (r * x) := by
  rw [generating_succ, generating_succ, generating, Finset.mul_sum, add_sub_add_left_eq_sub,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have := (one_sub_pow_pos h0 h1 k).ne'
  field_simp
  ring

theorem product_sub (h0 : 0 ≤ r) (h1 : r < 1) (n : ℕ) (x : ℝ) :
    ∏ j ∈ Finset.range (n + 1), (1 - x * r ^ (j + 1)) / (1 - r ^ (j + 1))
      - ∏ j ∈ Finset.range (n + 1), (1 - r * x * r ^ (j + 1)) / (1 - r ^ (j + 1))
    = -(r * x) * ∏ j ∈ Finset.range n, (1 - r * x * r ^ (j + 1)) / (1 - r ^ (j + 1)) := by
  simp only [Finset.prod_div_distrib]
  rw [Finset.prod_range_succ' (fun j => 1 - x * r ^ (j + 1)),
    Finset.prod_range_succ (fun j => 1 - r * x * r ^ (j + 1)),
    Finset.prod_range_succ (fun j => 1 - r ^ (j + 1))]
  have e : ∀ j, 1 - x * r ^ (j + 1 + 1) = 1 - r * x * r ^ (j + 1) := fun j => by ring
  simp only [e]
  have := (one_sub_pow_pos h0 h1 n).ne'
  have p : (∏ j ∈ Finset.range n, (1 - r ^ (j + 1))) ≠ 0 :=
    Finset.prod_ne_zero_iff.2 fun j _ => (one_sub_pow_pos h0 h1 j).ne'
  field_simp
  ring

theorem generating_eq (h0 : 0 ≤ r) (h1 : r < 1) (n : ℕ) (x : ℝ) :
    generating r n x = ∏ j ∈ Finset.range n, (1 - x * r ^ (j + 1)) / (1 - r ^ (j + 1)) := by
  induction n generalizing x with
  | zero => simp [generating, weight]
  | succ n ih =>
    set P : ℝ → ℝ := fun x => ∏ j ∈ Finset.range (n + 1), (1 - x * r ^ (j + 1)) / (1 - r ^ (j + 1))
    set D : ℝ → ℝ := fun x => generating r (n + 1) x - P x
    have step : ∀ x, D x = D (r * x) := fun x => by
      have a := generating_sub h0 h1 n x
      have b := product_sub h0 h1 n x
      rw [ih] at a
      simp only [D, P]
      linarith
    have many : ∀ (m : ℕ) x, D (r ^ m * x) = D x := fun m => by
      induction m with
      | zero => simp
      | succ m hm => intro x; rw [pow_succ', mul_assoc, ← step, hm]
    have cont : Continuous D := by
      simp only [D, P, generating]
      fun_prop
    have zero : ∀ x, D x = D 0 := fun x => by
      have : Filter.Tendsto (fun m : ℕ => D (r ^ m * x)) Filter.atTop (nhds (D (0 * x))) :=
        (cont.tendsto _).comp ((tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const x)
      simp only [many, zero_mul] at this
      exact tendsto_nhds_unique tendsto_const_nhds this
    have one : D 1 = 0 := by
      simp only [D, P, generating_succ, one_pow, sub_self, mul_zero, Finset.sum_const_zero,
        add_zero, one_mul]
      rw [Finset.prod_eq_one, sub_self]
      exact fun j _ => div_self (one_sub_pow_pos h0 h1 j).ne'
    exact sub_eq_zero.1 ((zero x).trans ((zero 1).symm.trans one))

/-! ### the law of the hazard used up -/

theorem integral_expMeasure (f : ℝ → ℝ) :
    ∫ x, f x ∂expMeasure 1 = ∫ x in Ioi 0, Real.exp (-x) * f x := by
  have h : Measurable (gammaPDF 1 1) := (measurable_gammaPDFReal 1 1).ennreal_ofReal
  rw [expMeasure, gammaMeasure, integral_withDensity_eq_integral_toReal_smul h
    (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top), ← integral_Ici_eq_integral_Ioi,
    ← integral_indicator measurableSet_Ici]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  by_cases hx : 0 ≤ x
  · simp [gammaPDF_of_nonneg hx, hx, Real.exp_nonneg, ENNReal.toReal_ofReal]
  · simp [gammaPDF_of_neg (not_le.1 hx), hx]

/-- The hazard that a unit has used up when it fails for the `n`-th time, counted from 0, where a
repair gives back all but a share `r` of it. -/
def used (r : ℝ) (e : ℕ → ℝ) : ℕ → ℝ
  | 0 => e 0
  | n + 1 => r * used r e n + e (n + 1)

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

theorem add_apply {Z E : Ω → ℝ} (hZ : Measurable Z) (hE : Measurable E)
    (law : P.map E = expMeasure 1) (free : IndepFun Z E P) (r z : ℝ) :
    P.real {ω | z < r * Z ω + E ω}
      = ∫ x in Ioi 0, Real.exp (-x) * P.real {ω | z < r * Z ω + x} := by
  rw [← integral_expMeasure fun x => P.real {ω | z < r * Z ω + x}]
  have pair := (indepFun_iff_map_prod_eq_prod_map_map hZ.aemeasurable hE.aemeasurable).1 free
  have hs : MeasurableSet {p : ℝ × ℝ | z < r * p.1 + p.2} :=
    measurableSet_lt measurable_const (by fun_prop)
  have := isProbabilityMeasure_expMeasure one_pos
  have at_x : ∀ x, P.map Z ((fun y => (y, x)) ⁻¹' {p : ℝ × ℝ | z < r * p.1 + p.2})
      = P {ω | z < r * Z ω + x} := fun x => by
    rw [Measure.map_apply hZ (measurable_prodMk_right hs)]
    rfl
  have e : P {ω | z < r * Z ω + E ω}
      = ∫⁻ x, P {ω | z < r * Z ω + x} ∂expMeasure 1 := by
    have : {ω | z < r * Z ω + E ω}
        = (fun ω => (Z ω, E ω)) ⁻¹' {p : ℝ × ℝ | z < r * p.1 + p.2} := rfl
    rw [this, ← Measure.map_apply (hZ.prodMk hE) hs, pair, law, Measure.prod_apply_symm hs]
    exact lintegral_congr at_x
  have m : Measurable fun x => P {ω | z < r * Z ω + x} := by
    simpa only [at_x] using measurable_measure_prodMk_right (μ := P.map Z) hs
  simp only [Measure.real, e]
  rw [integral_toReal m.aemeasurable (Filter.Eventually.of_forall fun x => measure_lt_top _ _)]

theorem integral_mixture {z b : ℝ} (hz : 0 ≤ z) (hb : 1 < b) :
    ∫ x in Ioc 0 z, Real.exp (-x) * Real.exp (-((z - x) * b))
      = (Real.exp (-z) - Real.exp (-(z * b))) / (b - 1) := by
  have h : b - 1 ≠ 0 := by linarith
  rw [← intervalIntegral.integral_of_le hz]
  have d : ∀ x ∈ Set.uIcc 0 z, HasDerivAt
      (fun x => Real.exp (-x) * Real.exp (-((z - x) * b)) / (b - 1))
      (Real.exp (-x) * Real.exp (-((z - x) * b))) x := fun x _ => by
    have h1 : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-x) * -1) x :=
      (hasDerivAt_neg x).exp
    have h2 : HasDerivAt (fun x : ℝ => -((z - x) * b)) (b) x := by
      have := (((hasDerivAt_id x).const_sub z).mul_const b).fun_neg
      simpa using this
    convert (h1.mul h2.exp).div_const (b - 1) using 1
    field_simp
    ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (by
    apply Continuous.intervalIntegrable; fun_prop)]
  simp
  ring

theorem used_congr {e f : ℕ → ℝ} : ∀ {n : ℕ}, (∀ i ≤ n, e i = f i) → used r e n = used r f n
  | 0, h => h 0 le_rfl
  | n + 1, h => by
    rw [used, used, used_congr fun i hi => h i (hi.trans n.le_succ), h _ le_rfl]

theorem measurable_used : ∀ n : ℕ, Measurable fun e : ℕ → ℝ => used r e n
  | 0 => measurable_pi_apply 0
  | n + 1 => ((measurable_used n).const_mul r).add (measurable_pi_apply (n + 1))

variable {E : ℕ → Ω → ℝ}

omit [IsProbabilityMeasure P] in
theorem used_free (meas : ∀ n, Measurable (E n)) (free : iIndepFun E P) (n : ℕ) :
    IndepFun (fun ω => used r (fun i => E i ω) n) (E (n + 1)) P := by
  classical
  have h := free.indepFun_finset (Finset.range (n + 1)) {n + 1} (by simp) meas
  let f : (Finset.range (n + 1) → ℝ) → ℝ := fun x =>
    used r (fun i => if h : i ∈ Finset.range (n + 1) then x ⟨i, h⟩ else 0) n
  let g : (({n + 1} : Finset ℕ) → ℝ) → ℝ := fun x => x ⟨n + 1, by simp⟩
  have hf : Measurable f := by
    refine (measurable_used n).comp (Measurable.of_eval fun i => ?_)
    by_cases h : i ∈ Finset.range (n + 1)
    · simpa [h] using measurable_pi_apply _
    · simp [h]
  have := h.comp hf (measurable_pi_apply _ : Measurable g)
  convert this using 1
  · ext ω
    refine used_congr fun i hi => ?_
    simp [Nat.lt_succ_of_le hi]
  · rfl

omit [IsProbabilityMeasure P] in
theorem exp_tail {X : Ω → ℝ} (hX : Measurable X) (law : P.map X = expMeasure 1) {z : ℝ}
    (hz : 0 ≤ z) : P.real {ω | z < X ω} = Real.exp (-z) := by
  have := isProbabilityMeasure_expMeasure one_pos
  have e : P.real {ω | z < X ω} = (expMeasure 1).real (Iic z)ᶜ := by
    rw [← law, map_measureReal_apply hX measurableSet_Iic.compl, compl_Iic]
    rfl
  rw [e, probReal_compl_eq_one_sub measurableSet_Iic, ← cdf_eq_real, cdf_expMeasure_eq one_pos]
  simp [hz]

/-- The hazard used up by a failure is a mixture of exponential ones, some with negative
weights. -/
theorem used_tail (h0 : 0 < r) (h1 : r < 1) (meas : ∀ n, Measurable (E n))
    (law : ∀ n, P.map (E n) = expMeasure 1) (free : iIndepFun E P) (n : ℕ) :
    ∀ z, 0 ≤ z → P.real {ω | z < used r (fun i => E i ω) n}
      = ∑ k ∈ Finset.range (n + 1), weight r n k * Real.exp (-(z * (r ^ k)⁻¹)) := by
  induction n with
  | zero => intro z hz; simpa [used, weight] using exp_tail (meas 0) (law 0) hz
  | succ n ih =>
    intro z hz
    have mZ : Measurable fun ω => used r (fun i => E i ω) n :=
      (measurable_used n).comp (Measurable.of_eval meas)
    have whole : ∀ y < 0, P.real {ω | y < used r (fun i => E i ω) n} = 1 := fun y hy => by
      refine le_antisymm measureReal_le_one ?_
      have := ih 0 le_rfl
      have g := generating_eq h0.le h1 n 1
      rw [Finset.prod_eq_one fun j _ => by
        rw [one_mul]; exact div_self (one_sub_pow_pos h0.le h1 j).ne'] at g
      simp only [generating, one_pow, mul_one] at g
      simp only [zero_mul, neg_zero, Real.exp_zero, mul_one, g] at this
      rw [← this]
      exact measureReal_mono fun ω (hω : 0 < _) => hy.trans hω
    have shift : ∀ x, {ω | z < r * used r (fun i => E i ω) n + x}
        = {ω | (z - x) / r < used r (fun i => E i ω) n} := fun x => by
      ext ω; simp only [Set.mem_ofPred_eq, div_lt_iff₀ h0, mul_comm r]
      constructor <;> intro h <;> linarith
    have early : ∀ x ∈ Ioc 0 z, Real.exp (-x) * P.real {ω | z < r * used r (fun i => E i ω) n + x}
        = ∑ k ∈ Finset.range (n + 1), weight r n k *
          (Real.exp (-x) * Real.exp (-((z - x) * (r ^ (k + 1))⁻¹))) := fun x hx => by
      rw [shift, ih _ (div_nonneg (sub_nonneg.2 hx.2) h0.le), Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [pow_succ, mul_inv, div_eq_mul_inv]
      ring_nf
    have late : ∀ x ∈ Ioi z, Real.exp (-x) * P.real {ω | z < r * used r (fun i => E i ω) n + x}
        = Real.exp (-x) := fun x (hx : z < x) => by
      rw [shift, whole _ (div_neg_of_neg_of_pos (sub_neg.2 hx) h0), mul_one]
    have cont : ∀ k, IntegrableOn (fun x => weight r n k *
          (Real.exp (-x) * Real.exp (-((z - x) * (r ^ (k + 1))⁻¹)))) (Ioc 0 z) := fun k =>
      (Continuous.integrableOn_Icc (by fun_prop)).mono_set Ioc_subset_Icc_self
    simp only [used]
    rw [add_apply mZ (meas (n + 1)) (law (n + 1)) (used_free meas free n),
      ← Ioc_union_Ioi_eq_Ioi hz, setIntegral_union Ioc_disjoint_Ioi_same measurableSet_Ioi
        ((integrableOn_congr_fun early measurableSet_Ioc).2
          (integrable_finsetSum _ fun k _ => cont k))
        ((integrableOn_congr_fun late measurableSet_Ioi).2 (integrableOn_exp_neg_Ioi z)),
      setIntegral_congr_fun measurableSet_Ioc early, setIntegral_congr_fun measurableSet_Ioi late,
      integral_exp_neg_Ioi, integral_finsetSum _ fun k _ => cont k, Finset.sum_range_succ' _ (n + 1)]
    simp only [integral_const_mul, weight, pow_zero, inv_one, mul_one, add_mul, one_mul,
      Finset.sum_mul]
    rw [add_comm (Real.exp (-z)), ← add_assoc, ← Finset.sum_add_distrib]
    congr 1
    refine Finset.sum_congr rfl fun k _ => ?_
    have p : 0 < r ^ (k + 1) := pow_pos h0 _
    have q := one_sub_pow_pos h0.le h1 k
    rw [integral_mixture hz ((one_lt_inv₀ p).2 (sub_pos.1 q))]
    have : (r ^ (k + 1))⁻¹ - 1 = (1 - r ^ (k + 1)) / r ^ (k + 1) := by field_simp
    rw [this]
    field_simp
    ring

/-! ### the mean age -/

theorem used_pos (h0 : 0 < r) (h1 : r < 1) (meas : ∀ n, Measurable (E n))
    (law : ∀ n, P.map (E n) = expMeasure 1) (free : iIndepFun E P) (n : ℕ) :
    ∀ᵐ ω ∂P, 0 < used r (fun i => E i ω) n := by
  have mZ : Measurable fun ω => used r (fun i => E i ω) n :=
    (measurable_used n).comp (Measurable.of_eval meas)
  have one := used_tail h0 h1 meas law free n 0 le_rfl
  have g := generating_eq h0.le h1 n 1
  rw [Finset.prod_eq_one fun j _ => by
    rw [one_mul]; exact div_self (one_sub_pow_pos h0.le h1 j).ne'] at g
  simp only [generating, one_pow, mul_one] at g
  simp only [zero_mul, neg_zero, Real.exp_zero, mul_one, g] at one
  have : P {ω | 0 < used r (fun i => E i ω) n} = 1 := by
    rw [← ENNReal.toReal_eq_one_iff]; exact one
  exact (prob_compl_eq_zero_iff (measurableSet_lt measurable_const mZ)).2 this

/-- The mean of a power of the hazard used up. -/
theorem used_moment (h0 : 0 < r) (h1 : r < 1) (meas : ∀ n, Measurable (E n))
    (law : ∀ n, P.map (E n) = expMeasure 1) (free : iIndepFun E P) (n : ℕ) {s : ℝ} (hs : 0 < s) :
    Integrable (fun ω => used r (fun i => E i ω) n ^ s) P ∧
    ∫ ω, used r (fun i => E i ω) n ^ s ∂P = Real.Gamma (1 + s) * generating r n (r ^ s) := by
  set Z : Ω → ℝ := fun ω => used r (fun i => E i ω) n
  have mZ : Measurable Z := (measurable_used n).comp (Measurable.of_eval meas)
  have pos : 0 ≤ᵐ[P] Z := (used_pos h0 h1 meas law free n).mono fun _ h => h.le
  have each : ∀ k, IntegrableOn (fun t => weight r n k *
      (t ^ (s - 1) * Real.exp (-((r ^ k)⁻¹ * t)))) (Ioi 0) := fun k => by
    have := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := s - 1) (b := (r ^ k)⁻¹)
      (by linarith) one_pos (by positivity)
    simp only [Real.rpow_one, neg_mul] at this
    exact this.const_mul _
  have tail : ∀ t ∈ Ioi (0 : ℝ), P.real {ω | t < Z ω} * t ^ (s - 1)
      = ∑ k ∈ Finset.range (n + 1), weight r n k *
        (t ^ (s - 1) * Real.exp (-((r ^ k)⁻¹ * t))) := fun t (ht : 0 < t) => by
    rw [used_tail h0 h1 meas law free n t ht.le, Finset.sum_mul]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mul_comm t]
    ring
  have int : IntegrableOn (fun t => P.real {ω | t < Z ω} * t ^ (s - 1)) (Ioi 0) :=
    (integrableOn_congr_fun tail measurableSet_Ioi).2 (integrable_finsetSum _ fun k _ => each k)
  have value : ∫ t in Ioi 0, P.real {ω | t < Z ω} * t ^ (s - 1)
      = Real.Gamma s * generating r n (r ^ s) := by
    rw [setIntegral_congr_fun measurableSet_Ioi tail, integral_finsetSum _ fun k _ => each k,
      generating, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [integral_const_mul, Real.integral_rpow_mul_exp_neg_mul_Ioi hs (by positivity), one_div,
      inv_inv, ← Real.rpow_natCast r k, ← Real.rpow_mul h0.le, ← Real.rpow_natCast (r ^ s) k,
      ← Real.rpow_mul h0.le, mul_comm (k : ℝ)]
    ring
  have lint : ∫⁻ ω, ENNReal.ofReal (Z ω ^ s) ∂P
      = ENNReal.ofReal (Real.Gamma (1 + s) * generating r n (r ^ s)) := by
    rw [lintegral_rpow_eq_lintegral_meas_lt_mul P pos mZ.aemeasurable hs]
    have : ∀ t ∈ Ioi (0 : ℝ), P {ω | t < Z ω} * ENNReal.ofReal (t ^ (s - 1))
        = ENNReal.ofReal (P.real {ω | t < Z ω} * t ^ (s - 1)) := fun t ht => by
      rw [ENNReal.ofReal_mul measureReal_nonneg, ofReal_measureReal]
    rw [setLIntegral_congr_fun measurableSet_Ioi this, ← ofReal_integral_eq_lintegral_ofReal int
      ((ae_restrict_iff' measurableSet_Ioi).2 (Filter.Eventually.of_forall fun t ht =>
        mul_nonneg measureReal_nonneg (Real.rpow_nonneg (le_of_lt ht) _))),
      value, ← ENNReal.ofReal_mul hs.le, ← mul_assoc, add_comm, Real.Gamma_add_one hs.ne']
  have nonneg : 0 ≤ᵐ[P] fun ω => Z ω ^ s := pos.mono fun ω h => Real.rpow_nonneg h _
  have mp : AEStronglyMeasurable (fun ω => Z ω ^ s) P := (mZ.pow_const s).aestronglyMeasurable
  constructor
  · refine ⟨mp, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal nonneg, lint]
    exact ENNReal.ofReal_lt_top
  · rw [integral_eq_lintegral_of_nonneg_ae nonneg mp, lint, ENNReal.toReal_ofReal]
    refine mul_nonneg (Real.Gamma_pos_of_pos (by linarith)).le ?_
    rw [generating_eq h0.le h1]
    refine Finset.prod_nonneg fun j _ => div_nonneg ?_ (one_sub_pow_pos h0.le h1 j).le
    have a := Real.rpow_le_one h0.le h1.le hs.le
    have b := one_sub_pow_pos h0.le h1 j
    nlinarith [pow_nonneg h0.le (j + 1), Real.rpow_nonneg h0.le s]

/-! ### in a unit's own time -/

variable {α β q : ℝ}

theorem ageTwo_runs (e : ℕ → ℝ) (n : ℕ) : ageTwo q (runs α β q e) n = ageAfter α β q e n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [ageTwo, ih, ageAfter, runs]

theorem failsAt_runs (hα : 0 < α) (hβ : 0 < β) (hq : 0 < q) {e : ℕ → ℝ} (n : ℕ)
    (he : ∀ m < n, 0 ≤ used (q ^ β) e m) :
    failsAt q (runs α β q e) n = ageOf α β (used (q ^ β) e n) := by
  rw [failsAt, ageTwo_runs, runs, lasts, add_sub_cancel]
  cases n with
  | zero => simp [ageAfter, hazard, used, Real.zero_rpow hβ.ne']
  | succ n =>
    have ih := failsAt_runs hα hβ hq n fun m hm => he m (hm.trans n.lt_succ_self)
    rw [failsAt, ageTwo_runs, runs] at ih
    rw [ageAfter, ih, used]
    congr 2
    have := he n n.lt_succ_self
    rw [hazard, ageOf, mul_left_comm, mul_div_cancel_left₀ _ hα.ne',
      Real.mul_rpow hq.le (Real.rpow_nonneg this _), Real.rpow_inv_rpow this hβ.ne']

/-- What `lasts` means: a unit of virtual age `v` runs for longer than `x` with the chance that a
new unit which has reached the age `v` does. -/
theorem lasts_tail (hα : 0 < α) (hβ : 0 < β) {v x : ℝ} (hv : 0 ≤ v) (hx : 0 ≤ x) :
    (expMeasure 1).real {e | x < lasts α β v e}
      = Real.exp (-hazard α β (v + x)) / Real.exp (-hazard α β v) := by
  have := isProbabilityMeasure_expMeasure one_pos
  have grows : hazard α β v ≤ hazard α β (v + x) := by
    unfold hazard; gcongr; linarith
  have h : (expMeasure 1).real {e | x < lasts α β v e}
      = (expMeasure 1).real {e | hazard α β (v + x) - hazard α β v < e} := by
    refine measureReal_congr ?_
    have pos : ∀ᵐ e ∂expMeasure 1, 0 < e := by
      have := exp_tail (P := expMeasure 1) measurable_id Measure.map_id le_rfl
      simp only [id, neg_zero, Real.exp_zero] at this
      refine (prob_compl_eq_zero_iff measurableSet_Ioi).2 ?_
      rw [← ENNReal.toReal_eq_one_iff]; exact this
    filter_upwards [pos] with e he
    have hh : 0 ≤ hazard α β v := Real.rpow_nonneg (div_nonneg hv hα.le) _
    change x < α * (hazard α β v + e) ^ β⁻¹ - v ↔ ((v + x) / α) ^ β - hazard α β v < e
    rw [lt_sub_iff_add_lt, sub_lt_iff_lt_add', ← div_lt_iff₀' hα, add_comm x,
      Real.lt_rpow_inv_iff_of_pos (by positivity) (by positivity) hβ]
  have tail := exp_tail (P := expMeasure 1) measurable_id Measure.map_id (sub_nonneg.2 grows)
  simp only [id] at tail
  rw [h, tail, ← Real.exp_sub]
  congr 1; ring

theorem share_bounds (hβ : 0 < β) (h0 : 0 < q) (h1 : q < 1) : 0 < q ^ β ∧ q ^ β < 1 :=
  ⟨Real.rpow_pos_of_pos h0 _, Real.rpow_lt_one h0.le h1 hβ⟩

theorem mean_failsAt' (hα : 0 < α) (hβ : 0 < β) (h0 : 0 < q) (h1 : q < 1)
    (meas : ∀ n, Measurable (E n)) (law : ∀ n, P.map (E n) = expMeasure 1) (free : iIndepFun E P)
    (n : ℕ) : Integrable (fun ω => failsAt q (runs α β q fun i => E i ω) n) P ∧
      ∫ ω, failsAt q (runs α β q fun i => E i ω) n ∂P = meanAge α β q n := by
  obtain ⟨r0, r1⟩ := share_bounds hβ h0 h1
  have pos : ∀ᵐ ω ∂P, ∀ m, 0 < used (q ^ β) (fun i => E i ω) m :=
    ae_all_iff.2 fun m => used_pos r0 r1 meas law free m
  have same : (fun ω => failsAt q (runs α β q fun i => E i ω) n)
      =ᵐ[P] fun ω => α * used (q ^ β) (fun i => E i ω) n ^ β⁻¹ :=
    pos.mono fun ω h => failsAt_runs hα hβ h0 n fun m _ => (h m).le
  obtain ⟨int, mean⟩ := used_moment r0 r1 meas law free n (inv_pos.2 hβ)
  refine ⟨(integrable_congr same).2 (int.const_mul α), ?_⟩
  rw [integral_congr_ae same, integral_const_mul, mean, Real.rpow_rpow_inv h0.le hβ.ne',
    generating_eq r0.le r1, meanAge, mul_assoc]

/-- The mean age at which a unit with a Weibull life fails for the `n`-th time, counted from 0,
under Kijima's second model. -/
theorem mean_failsAt (hα : 0 < α) (hβ : 0 < β) (h0 : 0 < q) (h1 : q < 1)
    (meas : ∀ n, Measurable (E n)) (law : ∀ n, P.map (E n) = expMeasure 1) (free : iIndepFun E P)
    (n : ℕ) : ∫ ω, failsAt q (runs α β q fun i => E i ω) n ∂P = meanAge α β q n :=
  (mean_failsAt' hα hβ h0 h1 meas law free n).2

/-- The mean time that it has run by then. -/
theorem mean_ran (hα : 0 < α) (hβ : 0 < β) (h0 : 0 < q) (h1 : q < 1)
    (meas : ∀ n, Measurable (E n)) (law : ∀ n, P.map (E n) = expMeasure 1) (free : iIndepFun E P)
    (n : ℕ) : ∫ ω, ran (runs α β q fun i => E i ω) n ∂P
      = meanAge α β q n + (1 - q) * ∑ i ∈ Finset.range n, meanAge α β q i := by
  have each := mean_failsAt' hα hβ h0 h1 meas law free
  simp only [ran_eq q]
  rw [integral_add (each n).1 ((integrable_finsetSum _ fun i _ => (each i).1).const_mul _),
    integral_const_mul, integral_finsetSum _ fun i _ => (each i).1, (each n).2]
  simp only [(each _).2]

theorem multipliable_ages (h0 : 0 < r) (h1 : r < 1) (q : ℝ) :
    Multipliable fun j : ℕ => (1 - q * r ^ j) / (1 - r ^ (j + 1)) := by
  have e : (fun j : ℕ => (1 - q * r ^ j) / (1 - r ^ (j + 1)))
      = fun j => 1 + (r - q) * r ^ j / (1 - r ^ (j + 1)) := by
    ext j
    have := (one_sub_pow_pos h0.le h1 j).ne'
    field_simp
    ring
  rw [e]
  refine Real.multipliable_one_add_of_summable ?_
  refine Summable.of_norm_bounded (g := fun j => |r - q| / (1 - r) * r ^ j)
    ((summable_geometric_of_lt_one h0.le h1).mul_left _) fun j => ?_
  have p := one_sub_pow_pos h0.le h1 j
  have p1 : 0 < 1 - r := sub_pos.2 h1
  have le : r ^ (j + 1) ≤ r := by
    rw [pow_succ]; exact mul_le_of_le_one_left h0.le (pow_le_one₀ h0.le h1.le)
  rw [Real.norm_eq_abs, abs_div, abs_mul, abs_of_pos p, abs_of_pos (pow_pos h0 j),
    div_mul_eq_mul_div]
  gcongr

/-- In the long run, the mean time from a failure to the next. -/
theorem long_run (hα : 0 < α) (hβ : 0 < β) (h0 : 0 < q) (h1 : q < 1)
    (meas : ∀ n, Measurable (E n)) (law : ∀ n, P.map (E n) = expMeasure 1)
    (free : iIndepFun E P) :
    Filter.Tendsto (fun n : ℕ => (∫ ω, ran (runs α β q fun i => E i ω) n ∂P) / (n + 1))
      Filter.atTop (nhds (α * Real.Gamma (1 + β⁻¹) *
        ∏' j : ℕ, (1 - q * (q ^ β) ^ j) / (1 - (q ^ β) ^ (j + 1)))) := by
  obtain ⟨r0, r1⟩ := share_bounds hβ h0 h1
  set r := q ^ β
  set c := α * Real.Gamma (1 + β⁻¹)
  set f : ℕ → ℝ := fun j => (1 - q * r ^ j) / (1 - r ^ (j + 1))
  have partials : ∀ n, (1 - q) * meanAge α β q n
      = c * (∏ j ∈ Finset.range (n + 1), f j) * (1 - r ^ (n + 1)) := fun n => by
    have a : (∏ j ∈ Finset.range n, (1 - r ^ (j + 1))) ≠ 0 :=
      Finset.prod_ne_zero_iff.2 fun j _ => (one_sub_pow_pos r0.le r1 j).ne'
    have b := (one_sub_pow_pos r0.le r1 n).ne'
    simp only [meanAge, f, Finset.prod_div_distrib]
    rw [Finset.prod_range_succ' (fun j => 1 - q * r ^ j),
      Finset.prod_range_succ (fun j => 1 - r ^ (j + 1)), pow_zero, mul_one]
    have same : q ^ β = r := rfl
    change (1 - q) * (c * _) = _
    simp only [same]
    field_simp
  have power : Filter.Tendsto (fun n : ℕ => 1 - r ^ (n + 1)) Filter.atTop (nhds (1 - 0)) :=
    ((tendsto_pow_atTop_nhds_zero_of_lt_one r0.le r1).comp (Filter.tendsto_add_atTop_nat 1)).const_sub
      1
  have ages : Filter.Tendsto (fun n => (1 - q) * meanAge α β q n) Filter.atTop
      (nhds (c * ∏' j, f j)) := by
    simp only [partials]
    have := (((multipliable_ages r0 r1 q).hasProd.tendsto_prod_nat.comp
      (Filter.tendsto_add_atTop_nat 1)).const_mul c).mul power
    rw [sub_zero, mul_one] at this
    exact this
  have mean := (ages.cesaro).comp (Filter.tendsto_add_atTop_nat 1)
  have last : Filter.Tendsto (fun n : ℕ => (1 - q) * meanAge α β q n * (q / (1 - q))
      * ((n : ℝ) + 1)⁻¹) Filter.atTop (nhds (c * (∏' j, f j) * (q / (1 - q)) * 0)) := by
    refine (ages.mul_const _).mul ?_
    simpa using tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
  have both := mean.add last
  rw [mul_zero, add_zero] at both
  refine both.congr fun n => ?_
  have := (sub_pos.2 h1).ne'
  have m : (n : ℝ) + 1 ≠ 0 := by positivity
  simp only [Function.comp]
  rw [mean_ran hα hβ h0 h1 meas law free, Finset.sum_range_succ, ← Finset.mul_sum]
  push_cast
  field_simp
  ring

end Repyability.Repairs
