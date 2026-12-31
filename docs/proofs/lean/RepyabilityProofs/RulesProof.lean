import RepyabilityProofs.Rules
import RepyabilityProofs.Reached

/-!
# The rules change nothing

First one vertex in place of a group in general, then that each rule is such a case.
-/

namespace Repyability

namespace Diagram

variable {V X : Type*} [DecidableEq V] {D : Diagram V X} {works : X → Prop}

omit [DecidableEq V] in
theorem one_le_among {R : Source V → Prop} {w : Target V} :
    1 ≤ D.among R w ↔ ∃ u ∈ D.pred w, R u := by
  classical
  simp [among, Nat.succ_le_iff, Finset.card_pos, Finset.Nonempty]

theorem Valid.k_eq_one (hD : D.Valid) {w : Target V} (hw : w ∈ D.targets) {u : Source V}
    (h : D.pred w = {u}) : D.k w = 1 := by
  have h1 := hD.one_le_k w hw
  have h2 := hD.k_le w hw
  rw [h, Finset.card_singleton] at h2
  omega

theorem mem_succ {v : V} {w : Target V} :
    w ∈ D.succ v ↔ w ∈ D.targets ∧ .vertex v ∈ D.pred w := by simp [succ]

/-- What a numbering that shows that there are no cycles has. -/
def Up (D : Diagram V X) (rank : V → ℕ) : Prop :=
  ∀ v ∈ D.vertices, ∀ u, .vertex u ∈ D.pred (.vertex v) → rank u < rank v

/-! ### One vertex in place of a group -/

/-- `replace`, with any `k` for what the group fed. -/
def put (D : Diagram V X) (gone : List V) (m a : V) (x : X) (kk : Target V → ℕ) : Diagram V X :=
  { D.replace gone m a x with k := fun w => if w = .vertex m then D.k (.vertex a) else kk w }

/-- A target that a vertex of the group feeds. -/
def Meets (D : Diagram V X) (gone : List V) (w : Target V) : Prop :=
  ∃ g ∈ gone, .vertex g ∈ D.pred w

/-- What the new vertex is, and what the others are, when these parts work. -/
def newReached (D : Diagram V X) (m a : V) (x : X) (works : X → Prop) : Source V → Prop
  | .input => True
  | .vertex v => if v = m then works x ∧ D.k (.vertex a) ≤ D.among (D.Reached works) (.vertex a)
      else D.Reached works (.vertex v)

/-- What a group has to be for `put` to change nothing. -/
structure Fits (D : Diagram V X) (gone : List V) (m a : V) (kk : Target V → ℕ) : Prop where
  new : m ∉ D.vertices
  inside : ∀ g ∈ gone, g ∈ D.vertices
  first : a ∈ gone
  /-- What feeds the first vertex is outside the group, and nothing else outside feeds it. -/
  enter : ∀ g ∈ gone, .vertex g ∉ D.pred (.vertex a)
  only : ∀ g ∈ gone, ∀ u, u ∉ gone → .vertex u ∈ D.pred (.vertex g) →
    .vertex u ∈ D.pred (.vertex a)
  /-- One vertex, not before the first, feeds all that the group feeds. -/
  last : ∃ b ∈ gone, (∀ rank, D.Up rank → rank a ≤ rank b) ∧
    ∀ w ∈ D.targets, (∀ g ∈ gone, w ≠ .vertex g) → D.Meets gone w → .vertex b ∈ D.pred w
  leave : ∃ w ∈ D.targets, (∀ g ∈ gone, w ≠ .vertex g) ∧ D.Meets gone w
  others : ∀ w, ¬ D.Meets gone w → kk w = D.k w
  one_le : ∀ w ∈ D.targets, (∀ g ∈ gone, w ≠ .vertex g) → D.Meets gone w → 1 ≤ kk w
  le_card : ∀ w ∈ D.targets, (∀ g ∈ gone, w ≠ .vertex g) → D.Meets gone w →
    kk w ≤ (insert (Source.vertex m) ((D.pred w).filter fun u => ∀ g ∈ gone, u ≠ .vertex g)).card

section Put

variable {gone : List V} {m a : V} {x : X} {kk : Target V → ℕ}

theorem put_pred_new : (D.put gone m a x kk).pred (.vertex m) = D.pred (.vertex a) := by
  simp [put, replace]

theorem put_pred_meets {w : Target V} (hw : w ≠ .vertex m) (h : D.Meets gone w) :
    (D.put gone m a x kk).pred w =
      insert (.vertex m) ((D.pred w).filter fun u => ∀ g ∈ gone, u ≠ .vertex g) := by
  have h' : ∃ g ∈ gone, .vertex g ∈ D.pred w := h
  simp only [put, replace, hw, ite_false, h', ite_true]

theorem put_pred_other {w : Target V} (hw : w ≠ .vertex m) (h : ¬ D.Meets gone w) :
    (D.put gone m a x kk).pred w = D.pred w := by
  have h' : ¬ ∃ g ∈ gone, .vertex g ∈ D.pred w := h
  simp only [put, replace, hw, ite_false, h']

theorem put_mem_vertices {v : V} :
    v ∈ (D.put gone m a x kk).vertices ↔ v = m ∨ (v ∈ D.vertices ∧ v ∉ gone) := by
  simp [put, replace]

theorem Fits.targets_iff (h : D.Fits gone m a kk) {w : Target V} :
    w ∈ (D.put gone m a x kk).targets ↔
      w = .vertex m ∨ (w ∈ D.targets ∧ w ≠ .vertex m ∧ ∀ g ∈ gone, w ≠ .vertex g) := by
  rcases w with _ | v
  · simp
  · rw [vertex_mem_targets, put_mem_vertices, vertex_mem_targets]
    simp only [Target.vertex.injEq, ne_eq]
    constructor
    · rintro (h' | ⟨h1, h2⟩)
      · exact .inl h'
      · exact .inr ⟨h1, fun e => h.new (e ▸ h1), fun g hg e => h2 (e ▸ hg)⟩
    · rintro (h' | ⟨h1, -, h2⟩)
      · exact .inl h'
      · exact .inr ⟨h1, fun hv => h2 v hv rfl⟩

theorem Fits.new_target (h : D.Fits gone m a kk) {w : Target V} (hw : w ∈ D.targets) :
    w ≠ .vertex m := by
  rintro rfl
  exact h.new (vertex_mem_targets.1 hw)

theorem Fits.notMem_pred (h : D.Fits gone m a kk) (hD : D.Valid) {w : Target V}
    (hw : w ∈ D.targets) : .vertex m ∉ D.pred w := fun hm => h.new (hD.closed w hw m hm)

theorem Fits.a_target (h : D.Fits gone m a kk) : .vertex a ∈ D.targets :=
  vertex_mem_targets.2 (h.inside a h.first)

theorem Fits.valid (h : D.Fits gone m a kk) (hD : D.Valid) : (D.put gone m a x kk).Valid where
  closed := by
    intro w hw u hu
    rw [put_mem_vertices]
    rcases h.targets_iff.1 hw with rfl | ⟨hw, hm, hg⟩
    · rw [put_pred_new] at hu
      exact .inr ⟨hD.closed _ h.a_target u hu, fun hg => h.enter u hg hu⟩
    · by_cases hM : D.Meets gone w
      · rw [put_pred_meets hm hM] at hu
        simp only [Finset.mem_insert, Source.vertex.injEq, Finset.mem_filter, ne_eq] at hu
        rcases hu with rfl | ⟨hu, hn⟩
        · exact .inl rfl
        · exact .inr ⟨hD.closed w hw u hu, fun hg => hn u hg rfl⟩
      · rw [put_pred_other hm hM] at hu
        exact .inr ⟨hD.closed w hw u hu, fun hg => hM ⟨u, hg, hu⟩⟩
  one_le_k := by
    intro w hw
    rcases h.targets_iff.1 hw with rfl | ⟨hw, hm, hg⟩
    · simpa [put] using hD.one_le_k _ h.a_target
    · simp only [put, hm, ite_false]
      by_cases hM : D.Meets gone w
      · exact h.one_le w hw hg hM
      · rw [h.others w hM]
        exact hD.one_le_k w hw
  k_le := by
    intro w hw
    rcases h.targets_iff.1 hw with rfl | ⟨hw, hm, hg⟩
    · rw [put_pred_new]
      simpa [put] using hD.k_le _ h.a_target
    · by_cases hM : D.Meets gone w
      · rw [put_pred_meets hm hM]
        simpa only [put, hm, ite_false] using h.le_card w hw hg hM
      · rw [put_pred_other hm hM]
        simpa only [put, hm, ite_false, h.others w hM] using hD.k_le w hw
  feeds := by
    intro v hv
    rcases put_mem_vertices.1 hv with rfl | ⟨hv, hg⟩
    · obtain ⟨w, hw, hg, hM⟩ := h.leave
      refine ⟨w, h.targets_iff.2 (.inr ⟨hw, h.new_target hw, hg⟩), ?_⟩
      rw [put_pred_meets (h.new_target hw) hM]
      exact Finset.mem_insert_self _ _
    · obtain ⟨w, hw, hvw⟩ := hD.feeds v hv
      by_cases hwg : ∃ g ∈ gone, w = .vertex g
      · obtain ⟨g, hgg, rfl⟩ := hwg
        refine ⟨.vertex m, h.targets_iff.2 (.inl rfl), ?_⟩
        rw [put_pred_new]
        exact h.only g hgg v hg hvw
      · push Not at hwg
        refine ⟨w, h.targets_iff.2 (.inr ⟨hw, h.new_target hw, hwg⟩), ?_⟩
        by_cases hM : D.Meets gone w
        · rw [put_pred_meets (h.new_target hw) hM]
          simp only [Finset.mem_insert, Finset.mem_filter, ne_eq, Source.vertex.injEq]
          exact .inr ⟨hvw, fun g hgg e => hg (e ▸ hgg)⟩
        · rwa [put_pred_other (h.new_target hw) hM]
  acyclic := by
    obtain ⟨rank, hr⟩ := hD.acyclic
    obtain ⟨b, hb, hab, hbw⟩ := h.last
    refine ⟨fun v => if v = m then rank b else rank v, ?_⟩
    intro v hv u hu
    dsimp only
    rcases put_mem_vertices.1 hv with rfl | ⟨hv, hg⟩
    · rw [put_pred_new] at hu
      have hum : u ≠ v := fun e => h.notMem_pred hD h.a_target (e ▸ hu)
      simp only [hum, ite_false, ite_true]
      exact (hr a (h.inside a h.first) u hu).trans_le (hab rank hr)
    · have hvm : v ≠ m := fun e => h.new (e ▸ hv)
      have hvt : .vertex v ∈ D.targets := vertex_mem_targets.2 hv
      simp only [hvm, ite_false]
      by_cases hM : D.Meets gone (.vertex v)
      · rw [put_pred_meets (h.new_target hvt) hM] at hu
        simp only [Finset.mem_insert, Source.vertex.injEq, Finset.mem_filter] at hu
        rcases hu with hum | ⟨hu, -⟩
        · simp only [hum, ite_true]
          exact hr v hv b (hbw _ hvt (fun g hgg e => hg (Target.vertex.inj e ▸ hgg)) hM)
        · have hum : u ≠ m := fun e => h.notMem_pred hD hvt (e ▸ hu)
          simp only [hum, ite_false]
          exact hr v hv u hu
      · rw [put_pred_other (h.new_target hvt) hM] at hu
        have hum : u ≠ m := fun e => h.notMem_pred hD hvt (e ▸ hu)
        simp only [hum, ite_false]
        exact hr v hv u hu

omit [DecidableEq V] in
theorem among_eq_zero {R : Source V → Prop} {w : Target V} (h : ∀ u ∈ D.pred w, ¬ R u) :
    D.among R w = 0 := by
  classical
  rw [among, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  exact fun {u} hu => h u hu

theorem among_eq_howMany {R : Source V → Prop} {w : Target V} {l : List V} (hn : l.Nodup)
    (h : D.pred w = (l.map Source.vertex).toFinset) :
    D.among R w = howMany (l.map fun v => R (.vertex v)) := by
  classical
  rw [among, h]
  clear h
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.nodup_cons] at hn
    rw [List.map_cons, List.toFinset_cons, Finset.filter_insert, List.map_cons, howMany_cons,
      ← ih hn.2]
    split_ifs with hR
    · rw [Finset.card_insert_of_notMem (by simp [hn.1])]
    · rfl

open Classical in
/-- Counting over the predecessors that a target has once the group is one vertex. -/
theorem Fits.among_put (h : D.Fits gone m a kk) (hD : D.Valid) {w : Target V}
    (hw : w ∈ D.targets) (hM : D.Meets gone w) :
    (D.put gone m a x kk).among (D.newReached m a x works) w =
      D.among (fun u => D.Reached works u ∧ ∀ g ∈ gone, u ≠ .vertex g) w +
        if D.newReached m a x works (.vertex m) then 1 else 0 := by
  have hm := h.notMem_pred hD hw
  have e : ((D.pred w).filter fun u => ∀ g ∈ gone, u ≠ .vertex g).filter
      (D.newReached m a x works) =
      (D.pred w).filter fun u => D.Reached works u ∧ ∀ g ∈ gone, u ≠ .vertex g := by
    ext u
    simp only [Finset.mem_filter]
    rcases u with _ | u
    · simp [newReached, Reached.input]
    · by_cases hu : u = m
      · subst hu; simp [hm]
      · simp only [newReached, hu, ite_false]
        tauto
  rw [among, put_pred_meets (h.new_target hw) hM, Finset.filter_insert]
  split_ifs with hn
  · rw [Finset.card_insert_of_notMem (by simp [hm])]
    rw [among, e]
    congr!
  · rw [among, e, add_zero]
    congr!

/-- **One vertex in place of a group changes nothing**, if what the group fed cannot tell. -/
theorem Fits.works_iff (h : D.Fits gone m a kk) (hD : D.Valid)
    (same : ∀ w ∈ D.targets, (∀ g ∈ gone, w ≠ .vertex g) → D.Meets gone w →
      (kk w ≤ (D.put gone m a x kk).among (D.newReached m a x works) w ↔
        D.k w ≤ D.among (D.Reached works) w)) :
    (D.put gone m a x kk).Works works ↔ D.Works works := by
  have hv := h.valid (x := x) hD
  have other : ∀ w ∈ D.targets, ¬ D.Meets gone w →
      (D.put gone m a x kk).among (D.newReached m a x works) w =
        D.among (D.Reached works) w := by
    intro w hw hM
    classical
    rw [among, put_pred_other (h.new_target hw) hM, among]
    congr 1
    refine Finset.filter_congr ?_
    rintro (_ | u) hu
    · simp [newReached, Reached.input]
    · have : u ≠ m := fun e => h.notMem_pred hD hw (e ▸ hu)
      simp [newReached, this]
  have all : ∀ w ∈ D.targets, (∀ g ∈ gone, w ≠ .vertex g) →
      ((D.put gone m a x kk).k w ≤ (D.put gone m a x kk).among (D.newReached m a x works) w ↔
        D.k w ≤ D.among (D.Reached works) w) := by
    intro w hw hg
    simp only [show (D.put gone m a x kk).k w = kk w by simp [put, h.new_target hw]]
    by_cases hM : D.Meets gone w
    · exact same w hw hg hM
    · rw [other w hw hM, h.others w hM]
  rw [← works_unique hv (R := D.newReached m a x works) trivial, all .output (by simp) (by simp),
    Diagram.works_iff]
  intro v hv
  rcases put_mem_vertices.1 hv with rfl | ⟨hv, hg⟩
  · have ea : (D.put gone v a x kk).among (D.newReached v a x works) (.vertex v) =
        D.among (D.Reached works) (.vertex a) := by
      classical
      rw [among, put_pred_new, among]
      congr 1
      refine Finset.filter_congr ?_
      rintro (_ | u) hu
      · simp [newReached, Reached.input]
      · have : u ≠ v := fun e => h.notMem_pred hD h.a_target (e ▸ hu)
        simp [newReached, this]
    rw [ea]
    simp [newReached, put, replace]
  · have hvm : v ≠ m := fun e => h.new (e ▸ hv)
    have hvt : .vertex v ∈ D.targets := vertex_mem_targets.2 hv
    rw [all (.vertex v) hvt fun g hgg e => hg (Target.vertex.inj e ▸ hgg)]
    simp only [newReached, hvm, ite_false]
    rw [reached_vertex]
    simp [put, replace, hvm]

/-- Where one is enough, before and after. -/
theorem Fits.same_of_one (h : D.Fits gone m a kk) (hD : D.Valid) {w : Target V}
    (hw : w ∈ D.targets) (hM : D.Meets gone w) (hk : D.k w = 1) (hkk : kk w = 1)
    (hx : D.newReached m a x works (.vertex m) ↔
      ∃ g ∈ gone, .vertex g ∈ D.pred w ∧ D.Reached works (.vertex g)) :
    kk w ≤ (D.put gone m a x kk).among (D.newReached m a x works) w ↔
      D.k w ≤ D.among (D.Reached works) w := by
  classical
  rw [h.among_put hD hw hM, hk, hkk, one_le_among]
  have e : 1 ≤ D.among (fun u => D.Reached works u ∧ ∀ g ∈ gone, u ≠ .vertex g) w ↔
      ∃ u ∈ D.pred w, D.Reached works u ∧ ∀ g ∈ gone, u ≠ .vertex g := one_le_among
  constructor
  · intro h1
    by_cases hn : D.newReached m a x works (.vertex m)
    · obtain ⟨g, -, h2, h3⟩ := hx.1 hn
      exact ⟨_, h2, h3⟩
    · rw [ite_eq_right hn, add_zero, e] at h1
      obtain ⟨u, h1, h2, -⟩ := h1
      exact ⟨u, h1, h2⟩
  · rintro ⟨u, hu, hr⟩
    by_cases hg : ∃ g ∈ gone, u = .vertex g
    · obtain ⟨g, hg, rfl⟩ := hg
      rw [ite_eq_left (hx.2 ⟨g, hg, hu, hr⟩)]
      omega
    · push Not at hg
      have := e.2 ⟨u, hu, hr, hg⟩
      omega

/-- Where the group fed `w` through its vertex `b` alone, and `k` is as before. -/
theorem Fits.same_of_last (h : D.Fits gone m a kk) (hD : D.Valid) {w : Target V}
    (hw : w ∈ D.targets) (hM : D.Meets gone w) (hkk : kk w = D.k w) {b : V} (hb : b ∈ gone)
    (hbw : ∀ g ∈ gone, (.vertex g ∈ D.pred w ↔ g = b))
    (hx : D.newReached m a x works (.vertex m) ↔ D.Reached works (.vertex b)) :
    kk w ≤ (D.put gone m a x kk).among (D.newReached m a x works) w ↔
      D.k w ≤ D.among (D.Reached works) w := by
  classical
  rw [h.among_put hD hw hM, hkk]
  suffices D.among (D.Reached works) w =
      D.among (fun u => D.Reached works u ∧ ∀ g ∈ gone, u ≠ .vertex g) w +
        if D.newReached m a x works (.vertex m) then 1 else 0 by rw [this]
  simp only [hx, among]
  have split : (D.pred w).filter (D.Reached works) =
      (D.pred w).filter (fun u => D.Reached works u ∧ ∀ g ∈ gone, u ≠ .vertex g) ∪
        if D.Reached works (.vertex b) then {.vertex b} else ∅ := by
    ext u
    simp only [Finset.mem_filter, Finset.mem_union]
    constructor
    · rintro ⟨hu, hr⟩
      by_cases hg : ∃ g ∈ gone, u = .vertex g
      · obtain ⟨g, hg, rfl⟩ := hg
        obtain rfl := (hbw g hg).1 hu
        exact .inr (by simp [hr])
      · push Not at hg
        exact .inl ⟨hu, hr, hg⟩
    · rintro (⟨hu, hr, -⟩ | hu)
      · exact ⟨hu, hr⟩
      · split_ifs at hu with hr
        · obtain rfl := Finset.mem_singleton.1 hu
          exact ⟨(hbw b hb).2 rfl, hr⟩
        · simp at hu
  rw [split, Finset.card_union_of_disjoint]
  · congr 1
    · congr!
    · split_ifs <;> simp
  · rw [Finset.disjoint_left]
    intro u hu hu'
    split_ifs at hu'
    · obtain rfl := Finset.mem_singleton.1 hu'
      exact (Finset.mem_filter.1 hu).2.2 b hb rfl
    · simp at hu'

end Put

/-! ### Leaving out a vertex that can never matter -/

theorem without_pred {v : V} {w : Target V} : (D.without v).pred w = (D.pred w).erase (.vertex v) :=
  rfl

theorem without_targets {v : V} {w : Target V} :
    w ∈ (D.without v).targets ↔ w ∈ D.targets ∧ w ≠ .vertex v := by
  rcases w with _ | u
  · simp
  · simp [without, and_comm]

theorem without_valid (hD : D.Valid) {v : V} {u : Source V} (hv : v ∈ D.vertices)
    (hu : D.pred (.vertex v) = {u}) (h : ∀ w ∈ D.succ v, D.k w = 1 ∧ u ∈ D.pred w) :
    (D.without v).Valid := by
  obtain ⟨rank, hr⟩ := hD.acyclic
  have huv : u ≠ .vertex v := by
    rintro rfl
    exact lt_irrefl _ (hr v hv v (by simp [hu]))
  refine ⟨?_, ?_, ?_, ?_, rank, ?_⟩
  · intro w hw x hx
    rw [without_pred, Finset.mem_erase] at hx
    exact Finset.mem_erase.2 ⟨fun e => hx.1 (by rw [e]),
      hD.closed w (without_targets.1 hw).1 x hx.2⟩
  · exact fun w hw => hD.one_le_k w (without_targets.1 hw).1
  · intro w hw
    have hw := (without_targets.1 hw).1
    rw [without_pred]
    by_cases hvw : .vertex v ∈ D.pred w
    · obtain ⟨h1, h2⟩ := h w (mem_succ.2 ⟨hw, hvw⟩)
      change D.k w ≤ _
      rw [h1]
      exact Finset.card_pos.2 ⟨u, Finset.mem_erase.2 ⟨huv, h2⟩⟩
    · rw [Finset.erase_eq_of_notMem hvw]
      exact hD.k_le w hw
  · intro x hx
    obtain ⟨hxv, hx⟩ := Finset.mem_erase.1 hx
    have hxv' : Source.vertex x ≠ .vertex v := by simpa using hxv
    obtain ⟨w, hw, hxw⟩ := hD.feeds x hx
    by_cases e : w = .vertex v
    · subst e
      rw [hu, Finset.mem_singleton] at hxw
      obtain ⟨w, hw', hvw⟩ := hD.feeds v hv
      refine ⟨w, without_targets.2 ⟨hw', ?_⟩, ?_⟩
      · rintro rfl
        exact lt_irrefl _ (hr v hv v hvw)
      · rw [without_pred, Finset.mem_erase, hxw]
        exact ⟨huv, (h w (mem_succ.2 ⟨hw', hvw⟩)).2⟩
    · exact ⟨w, without_targets.2 ⟨hw, e⟩, Finset.mem_erase.2 ⟨hxv', hxw⟩⟩
  · exact fun x hx y hy => hr x (Finset.mem_of_mem_erase hx) y (Finset.mem_of_mem_erase hy)

theorem without_works (hD : D.Valid) {v : V} {u : Source V} (hv : v ∈ D.vertices)
    (hu : D.pred (.vertex v) = {u}) (h : ∀ w ∈ D.succ v, D.k w = 1 ∧ u ∈ D.pred w) :
    (D.without v).Works works ↔ D.Works works := by
  obtain ⟨rank, hr⟩ := hD.acyclic
  have huv : u ≠ .vertex v := by
    rintro rfl
    exact lt_irrefl _ (hr v hv v (by simp [hu]))
  have all : ∀ w ∈ D.targets, (D.k w ≤ (D.without v).among (D.Reached works) w ↔
      D.k w ≤ D.among (D.Reached works) w) := by
    intro w hw
    by_cases hvw : .vertex v ∈ D.pred w
    · obtain ⟨h1, h2⟩ := h w (mem_succ.2 ⟨hw, hvw⟩)
      rw [h1, one_le_among, one_le_among]
      simp only [without_pred, Finset.mem_erase]
      constructor
      · rintro ⟨x, ⟨-, hx⟩, hr⟩
        exact ⟨x, hx, hr⟩
      · rintro ⟨x, hx, hr⟩
        by_cases e : x = .vertex v
        · subst e
          have h3 := (reached_vertex.1 hr).2
          rw [hD.k_eq_one (vertex_mem_targets.2 hv) hu, one_le_among, hu] at h3
          obtain ⟨y, hy, hr⟩ := h3
          obtain rfl := Finset.mem_singleton.1 hy
          exact ⟨y, ⟨huv, h2⟩, hr⟩
        · exact ⟨x, ⟨e, hx⟩, hr⟩
    · rw [among, among, without_pred, Finset.erase_eq_of_notMem hvw]
  rw [← works_unique (without_valid hD hv hu h) (R := D.Reached works) .input,
    Diagram.works_iff, ← all .output (by simp)]
  · rfl
  · intro x hx
    rw [reached_vertex, ← all (.vertex x) (by simpa using Finset.mem_of_mem_erase hx)]
    rfl

/-! ### The three groups -/

/-- The vertices of a group in series. -/
abbrev Link (D : Diagram V X) (u v : V) : Prop :=
  D.succ u = {.vertex v} ∧ D.pred (.vertex v) = {.vertex u}

theorem chain_facts (hD : D.Valid) : ∀ (a : V) (rest : List V),
    (∀ v ∈ a :: rest, v ∈ D.vertices) → (a :: rest).IsChain D.Link →
    ∃ b ∈ a :: rest,
      (∀ g ∈ a :: rest, g = b ∨ ∃ g' ∈ a :: rest, D.succ g = {.vertex g'}) ∧
      (∀ g ∈ a :: rest, g = a ∨ ∃ g' ∈ a :: rest, D.pred (.vertex g) = {.vertex g'}) ∧
      (∀ rank, D.Up rank → ∀ g ∈ a :: rest, rank a ≤ rank g ∧ rank g ≤ rank b) ∧
      ∀ works, D.Reached works (.vertex b) ↔
        D.Reached works (.vertex a) ∧ ∀ g ∈ rest, works (D.part g) := by
  intro a rest
  induction rest generalizing a with
  | nil => exact fun _ _ => ⟨a, by simp⟩
  | cons c rest ih =>
    intro hin hc
    rw [List.isChain_cons_cons] at hc
    obtain ⟨⟨h1, h2⟩, hc⟩ := hc
    obtain ⟨b, hb, hs, hp, hrank, hR⟩ := ih c (fun v hv => hin v (List.mem_cons_of_mem _ hv)) hc
    have hcv : c ∈ D.vertices := hin c (by simp)
    have hac : ∀ rank, D.Up rank → rank a < rank c := fun rank hr => hr c hcv a (by simp [h2])
    refine ⟨b, List.mem_cons_of_mem _ hb, ?_, ?_, ?_, ?_⟩
    · intro g hg
      rcases List.mem_cons.1 hg with rfl | hg
      · exact .inr ⟨c, by simp, h1⟩
      · exact (hs g hg).imp id fun ⟨g', hg', e⟩ => ⟨g', List.mem_cons_of_mem _ hg', e⟩
    · intro g hg
      rcases List.mem_cons.1 hg with rfl | hg
      · exact .inl rfl
      · rcases hp g hg with rfl | ⟨g', hg', e⟩
        · exact .inr ⟨a, by simp, h2⟩
        · exact .inr ⟨g', List.mem_cons_of_mem _ hg', e⟩
    · intro rank hr g hg
      have := hac rank hr
      rcases List.mem_cons.1 hg with rfl | hg
      · have := hrank rank hr c (by simp)
        omega
      · have := hrank rank hr g hg
        omega
    · intro works
      rw [hR, reached_vertex, hD.k_eq_one (by simpa using hcv) h2, one_le_among, h2]
      simp only [Finset.mem_singleton, exists_eq_left, List.forall_mem_cons]
      tauto

end Diagram

/-! ### Terms of a new group -/

section Terms

variable {P : Type*} {works : P → Prop}

theorem series_works {kind : Kind} {ts : List (Term P)} (h : kind.need ts.length = ts.length) :
    (Term.group kind ts).Works works ↔ ∀ t ∈ ts, t.Works works := by
  rw [Term.works_group, h, length_le_howMany]

theorem parallel_works {kind : Kind} {ts : List (Term P)} (h : kind.need ts.length = 1) :
    (Term.group kind ts).Works works ↔ ∃ t ∈ ts, t.Works works := by
  rw [Term.works_group, h, one_le_howMany]

theorem opened_cons {kind : Kind} {t : Term P} {ts : List (Term P)} :
    opened kind (t :: ts) = opened kind [t] ++ opened kind ts := by
  simp [opened]

theorem opened_series {ts : List (Term P)} :
    (∀ t ∈ opened .series ts, t.Works works) ↔ ∀ t ∈ ts, t.Works works := by
  induction ts with
  | nil => simp [opened]
  | cons t ts ih =>
    rw [opened_cons, List.forall_mem_append, ih, List.forall_mem_cons]
    refine and_congr_left fun _ => ?_
    rcases t with i | ⟨kind, members⟩
    · simp [opened]
    · by_cases h : kind = .series
      · subst h
        simp [opened, series_works (kind := .series) rfl]
      · simp [opened, h]

theorem opened_parallel {ts : List (Term P)} :
    (∃ t ∈ opened .parallel ts, t.Works works) ↔ ∃ t ∈ ts, t.Works works := by
  induction ts with
  | nil => simp [opened]
  | cons t ts ih =>
    rw [opened_cons]
    simp only [List.mem_append, List.mem_cons, or_and_right, exists_or, ih, exists_eq_left]
    refine or_congr_left ?_
    rcases t with i | ⟨kind, members⟩
    · simp [opened]
    · by_cases h : kind = .parallel
      · subst h
        simp [opened, parallel_works (kind := .parallel) rfl]
      · simp [opened, h]

theorem opened_parts {kind : Kind} {ts : List (Term P)} :
    ((opened kind ts).map Term.parts).flatten = (ts.map Term.parts).flatten := by
  induction ts with
  | nil => simp [opened]
  | cons t ts ih =>
    rw [opened_cons, List.map_append, List.flatten_append, ih, List.map_cons, List.flatten_cons]
    congr 1
    rcases t with i | ⟨kind', members⟩
    · simp [opened]
    · by_cases h : kind' = kind <;> simp [opened, h, Term.parts]

theorem opened_sound {kind : Kind} {ts : List (Term P)} (h : ∀ t ∈ ts, t.Sound) :
    ∀ t ∈ opened kind ts, t.Sound := by
  induction ts with
  | nil => simp [opened]
  | cons t ts ih =>
    rw [opened_cons, List.forall_mem_append]
    rw [List.forall_mem_cons] at h
    refine ⟨?_, ih h.2⟩
    rcases t with i | ⟨kind', members⟩
    · simpa [opened] using h.1
    · by_cases e : kind' = kind
      · simpa [opened, e] using (Term.sound_group.1 h.1).2
      · simpa [opened, e] using h.1

theorem opened_ne_nil {kind : Kind} {ts : List (Term P)} (h : ∀ t ∈ ts, t.Sound) (hn : ts ≠ []) :
    opened kind ts ≠ [] := by
  obtain ⟨t, ts, rfl⟩ := List.exists_cons_of_ne_nil hn
  rw [opened_cons]
  refine List.append_ne_nil_of_left_ne_nil ?_ _
  rcases t with i | ⟨kind', members⟩
  · simp [opened]
  · have := (Term.sound_group.1 (h (.group kind' members) (by simp))).1.1
    by_cases e : kind' = kind <;> simp [opened, e, this]

end Terms

namespace Diagram

variable {V P : Type*} [DecidableEq V] {D : Diagram V (Term P)} {gone : List V} {m a : V}
  {x : Term P} {kk : Target V → ℕ}

/-- The terms stay separate when the group's vertices are alone and the new term has their
parts. -/
theorem Separate.put (hS : D.Separate) (hn : gone.Nodup)
    (hg : ∀ v ∈ gone, v ∈ D.vertices ∧ D.Alone v) (hx : x.Sound)
    (parts : x.parts = ((gone.map D.part).map Term.parts).flatten) :
    (D.put gone m a x kk).Separate := by
  have part : ∀ v, (D.put gone m a x kk).part v = if v = m then x else D.part v := fun v => rfl
  have mem : ∀ i, i ∈ x.parts → ∃ g ∈ gone, i ∈ (D.part g).parts := by
    intro i hi
    rw [parts] at hi
    simpa using hi
  refine ⟨?_, ?_, ?_⟩
  · intro v hv
    rw [part]
    split_ifs with e
    · exact hx
    · exact hS.sound v ((put_mem_vertices.1 hv).resolve_left e).1
  · intro v hv
    rw [part]
    split_ifs with e
    · rw [parts, List.nodup_flatten]
      refine ⟨by simpa using fun g h => hS.once g (hg g h).1, ?_⟩
      rw [List.map_map, List.pairwise_map]
      refine hn.imp_of_mem fun {u v} hu hv huv i hi hi' => ?_
      exact (hg u hu).2 v (hg v hv).1 (Ne.symm huv) i hi hi'
    · exact hS.once v ((put_mem_vertices.1 hv).resolve_left e).1
  · intro u hu v hv
    rw [part, part]
    split_ifs with e e' e'
    · exact .inl rfl
    · refine .inr fun i hi hi' => ?_
      obtain ⟨g, h, hi⟩ := mem i hi
      have := (put_mem_vertices.1 hv).resolve_left e'
      exact (hg g h).2 v this.1 (fun h' => this.2 (h' ▸ h)) i hi hi'
    · refine .inr fun i hi' hi => ?_
      obtain ⟨g, h, hi⟩ := mem i hi
      have := (put_mem_vertices.1 hu).resolve_left e
      exact (hg g h).2 u this.1 (fun h' => this.2 (h' ▸ h)) i hi hi'
    · exact hS.apart u ((put_mem_vertices.1 hu).resolve_left e).1 v
        ((put_mem_vertices.1 hv).resolve_left e').1

theorem reached_new {works : P → Prop} :
    D.newReached m a x (fun t => t.Works works) (.vertex m) ↔ x.Works works ∧
      D.k (.vertex a) ≤ D.among (D.Reached fun t => t.Works works) (.vertex a) := by
  simp [newReached]

theorem series_rule (hD : D.Valid) {rest : List V} (hm : m ∉ D.vertices)
    (hg : ∀ v ∈ a :: rest, v ∈ D.vertices ∧ D.Alone v)
    (hc : (a :: rest).IsChain D.Link) :
    let D' := D.put (a :: rest) m a
      (.group .series (opened .series ((a :: rest).map D.part))) D.k
    (∀ works, D'.TermsWork works ↔ D.TermsWork works) ∧ D'.Valid := by
  obtain ⟨b, hb, hs, hp, hrank, hR⟩ := chain_facts hD a rest (fun v hv => (hg v hv).1) hc
  obtain ⟨rank, hr⟩ := hD.acyclic
  have out : ∀ w ∈ D.targets, (∀ g ∈ a :: rest, w ≠ .vertex g) → ∀ g ∈ a :: rest,
      .vertex g ∈ D.pred w → g = b := by
    intro w hw hwg g hgg hgw
    rcases hs g hgg with rfl | ⟨g', hg', e⟩
    · rfl
    · have := mem_succ.2 ⟨hw, hgw⟩
      rw [e, Finset.mem_singleton] at this
      exact absurd this (hwg g' hg')
  have fits : D.Fits (a :: rest) m a D.k := by
    refine ⟨hm, fun v hv => (hg v hv).1, by simp, ?_, ?_, ⟨b, hb, ?_, ?_⟩, ?_, fun _ _ => rfl, ?_, ?_⟩
    · intro g hgg h
      have := hr a (hg a (by simp)).1 g h
      have := (hrank rank hr g hgg).1
      omega
    · intro g hgg u hu h
      rcases hp g hgg with rfl | ⟨g', hg', e⟩
      · exact h
      · rw [e, Finset.mem_singleton] at h
        exact absurd (Source.vertex.inj h ▸ hg') hu
    · exact fun rank hr => (hrank rank hr a (by simp)).2
    · rintro w hw hwg ⟨g, hgg, h⟩
      exact out w hw hwg g hgg h ▸ h
    · obtain ⟨w, hw, h⟩ := hD.feeds b (hg b hb).1
      refine ⟨w, hw, ?_, b, hb, h⟩
      rintro g hgg rfl
      have := hr g (hg g hgg).1 b h
      have := (hrank rank hr g hgg).2
      omega
    · exact fun w hw _ _ => hD.one_le_k w hw
    · intro w hw hwg _
      refine (hD.k_le w hw).trans ?_
      have hmw : .vertex m ∉ D.pred w := fun h => hm (hD.closed w hw m h)
      rw [Finset.card_insert_of_notMem (by simp [hmw])]
      refine (Finset.card_le_card (t := insert (.vertex b)
        ((D.pred w).filter fun u => ∀ g ∈ a :: rest, u ≠ .vertex g)) ?_).trans
        (Finset.card_insert_le _ _)
      intro u hu
      by_cases h : ∃ g ∈ a :: rest, u = .vertex g
      · obtain ⟨g, hgg, rfl⟩ := h
        rw [out w hw hwg g hgg hu]
        exact Finset.mem_insert_self _ _
      · push Not at h
        exact Finset.mem_insert_of_mem (Finset.mem_filter.2 ⟨hu, h⟩)
  refine ⟨fun works => fits.works_iff hD ?_, fits.valid hD⟩
  intro w hw hwg hM
  refine fits.same_of_last hD hw hM rfl hb (fun g hgg => ⟨out w hw hwg g hgg, ?_⟩) ?_
  · rintro rfl
    obtain ⟨g', hgg', h⟩ := hM
    exact out w hw hwg g' hgg' h ▸ h
  · rw [reached_new, series_works rfl, opened_series, hR, reached_vertex, List.forall_mem_map,
      List.forall_mem_cons]
    tauto

theorem parallel_rule (hD : D.Valid) {rest : List V} (hm : m ∉ D.vertices)
    (hg : ∀ v ∈ a :: rest, v ∈ D.vertices ∧ D.Alone v)
    (hs : ∀ v ∈ rest, D.pred (.vertex v) = D.pred (.vertex a) ∧ D.succ v = D.succ a ∧
      D.k (.vertex v) = D.k (.vertex a))
    (hk : ∀ w ∈ D.succ a, D.k w = 1) :
    let D' := D.put (a :: rest) m a
      (.group .parallel (opened .parallel ((a :: rest).map D.part))) D.k
    (∀ works, D'.TermsWork works ↔ D.TermsWork works) ∧ D'.Valid := by
  obtain ⟨rank, hr⟩ := hD.acyclic
  have hs : ∀ v ∈ a :: rest, D.pred (.vertex v) = D.pred (.vertex a) ∧ D.succ v = D.succ a ∧
      D.k (.vertex v) = D.k (.vertex a) := by
    rw [List.forall_mem_cons]
    exact ⟨⟨rfl, rfl, rfl⟩, hs⟩
  have enter : ∀ g ∈ a :: rest, .vertex g ∉ D.pred (.vertex a) := by
    intro g hgg h
    rw [← (hs g hgg).1] at h
    exact lt_irrefl _ (hr g (hg g hgg).1 g h)
  have fed : ∀ w ∈ D.targets, D.Meets (a :: rest) w → w ∈ D.succ a := by
    rintro w hw ⟨g, hgg, h⟩
    rw [← (hs g hgg).2.1]
    exact mem_succ.2 ⟨hw, h⟩
  have fits : D.Fits (a :: rest) m a D.k := by
    refine ⟨hm, fun v hv => (hg v hv).1, by simp, enter, ?_, ⟨a, by simp, fun _ _ => le_rfl, ?_⟩,
      ?_, fun _ _ => rfl, fun w hw _ _ => hD.one_le_k w hw, ?_⟩
    · exact fun g hgg u _ h => (hs g hgg).1 ▸ h
    · exact fun w hw _ hM => (mem_succ.1 (fed w hw hM)).2
    · obtain ⟨w, hw, h⟩ := hD.feeds a (hg a (by simp)).1
      refine ⟨w, hw, ?_, a, by simp, h⟩
      rintro g hgg rfl
      exact enter a (by simp) ((hs g hgg).1 ▸ h)
    · intro w hw _ hM
      rw [hk w (fed w hw hM)]
      exact Finset.card_pos.2 ⟨_, Finset.mem_insert_self _ _⟩
  refine ⟨fun works => fits.works_iff hD ?_, fits.valid hD⟩
  intro w hw hwg hM
  have h1 := hk w (fed w hw hM)
  refine fits.same_of_one hD hw hM h1 h1 ?_
  rw [reached_new, parallel_works rfl, opened_parallel]
  simp only [List.mem_map, exists_exists_and_eq_and]
  constructor
  · rintro ⟨⟨g, hgg, h⟩, he⟩
    refine ⟨g, hgg, ?_, ?_⟩
    · have := fed w hw hM
      rw [← (hs g hgg).2.1] at this
      exact (mem_succ.1 this).2
    · rw [reached_vertex, (hs g hgg).2.2, among, (hs g hgg).1]
      exact ⟨h, he⟩
  · rintro ⟨g, hgg, -, h⟩
    rw [reached_vertex, (hs g hgg).2.2, among, (hs g hgg).1] at h
    exact ⟨⟨g, hgg, h.1⟩, h.2⟩

theorem koon_rule (hD : D.Valid) {rest : List V} {w : Target V} (hm : m ∉ D.vertices)
    (hw : w ∈ D.targets) (hn : (a :: rest).Nodup)
    (hg : ∀ v ∈ a :: rest, v ∈ D.vertices ∧ D.Alone v)
    (hp : D.pred w = ((a :: rest).map Source.vertex).toFinset)
    (hs : ∀ v ∈ a :: rest, D.pred (.vertex v) = D.pred (.vertex a) ∧ D.succ v = {w} ∧
      D.k (.vertex v) = D.k (.vertex a)) :
    let D' := D.put (a :: rest) m a (.group (.koon (D.k w)) ((a :: rest).map D.part))
      fun w' => if w' = w then 1 else D.k w'
    (∀ works, D'.TermsWork works ↔ D.TermsWork works) ∧ D'.Valid := by
  obtain ⟨rank, hr⟩ := hD.acyclic
  have enter : ∀ g ∈ a :: rest, .vertex g ∉ D.pred (.vertex a) := by
    intro g hgg h
    rw [← (hs g hgg).1] at h
    exact lt_irrefl _ (hr g (hg g hgg).1 g h)
  have fed : ∀ w' ∈ D.targets, D.Meets (a :: rest) w' → w' = w := by
    rintro w' hw' ⟨g, hgg, h⟩
    have := mem_succ.2 ⟨hw', h⟩
    rw [(hs g hgg).2.1] at this
    exact Finset.mem_singleton.1 this
  have mem : ∀ g ∈ a :: rest, .vertex g ∈ D.pred w := by
    intro g hgg
    rw [hp, List.mem_toFinset]
    exact List.mem_map_of_mem hgg
  have fits : D.Fits (a :: rest) m a fun w' => if w' = w then 1 else D.k w' := by
    refine ⟨hm, fun v hv => (hg v hv).1, by simp, enter, ?_, ⟨a, by simp, fun _ _ => le_rfl, ?_⟩,
      ⟨w, hw, ?_, a, by simp, mem a (by simp)⟩, ?_, ?_, ?_⟩
    · exact fun g hgg u _ h => (hs g hgg).1 ▸ h
    · exact fun w' hw' _ hM => fed w' hw' hM ▸ mem a (by simp)
    · rintro g hgg rfl
      exact enter a (by simp) ((hs g hgg).1 ▸ mem a (by simp))
    · intro w' hM
      have : w' ≠ w := by
        rintro rfl
        exact hM ⟨a, by simp, mem a (by simp)⟩
      simp [this]
    · intro w' hw' _ hM
      simp [fed w' hw' hM]
    · intro w' hw' _ hM
      simp only [fed w' hw' hM, ite_true]
      exact Finset.card_pos.2 ⟨_, Finset.mem_insert_self _ _⟩
  refine ⟨fun works => fits.works_iff hD ?_, fits.valid hD⟩
  intro w' hw' hwg hM
  obtain rfl := fed w' hw' hM
  classical
  have none : D.among (fun u => D.Reached (fun t => t.Works works) u ∧
      ∀ g ∈ a :: rest, u ≠ .vertex g) w' = 0 := by
    refine among_eq_zero fun u hu h => ?_
    rw [hp, List.mem_toFinset, List.mem_map] at hu
    obtain ⟨g, hgg, rfl⟩ := hu
    exact h.2 g hgg rfl
  have count : D.among (D.Reached fun t => t.Works works) w' =
      if D.k (.vertex a) ≤ D.among (D.Reached fun t => t.Works works) (.vertex a) then
        howMany (((a :: rest).map D.part).map (Term.Works works)) else 0 := by
    have each : ∀ g ∈ a :: rest, (D.Reached (fun t => t.Works works) (.vertex g) ↔
        (D.part g).Works works ∧
          D.k (.vertex a) ≤ D.among (D.Reached fun t => t.Works works) (.vertex a)) := by
      intro g hgg
      rw [reached_vertex, (hs g hgg).2.2, among, (hs g hgg).1]
      rfl
    split_ifs with he
    · rw [among_eq_howMany hn hp, List.map_map]
      congr 1
      refine List.map_congr_left fun g hgg => propext ?_
      rw [each g hgg]
      exact and_iff_left he
    · refine among_eq_zero fun u hu h => ?_
      rw [hp, List.mem_toFinset, List.mem_map] at hu
      obtain ⟨g, hgg, rfl⟩ := hu
      exact he ((each g hgg).1 h).2
  have h1 := hD.one_le_k w' hw
  rw [fits.among_put hD hw' hM, none, zero_add, count, reached_new, Term.works_group, Kind.need]
  simp only [ite_true]
  split_ifs with h2 h3 h3
  · exact iff_of_true le_rfl h2.1
  · exact absurd h2.2 h3
  · exact iff_of_false (by omega) fun h => h2 ⟨h, h3⟩
  · exact iff_of_false (by omega) (by omega)

/-- One rule changes nothing. -/
theorem rule_changes_nothing {D' : Diagram V (Term P)} (hD : D.Valid) (hS : D.Separate)
    (h : Rule D D') :
    (∀ works, D'.TermsWork works ↔ D.TermsWork works) ∧ D'.Valid ∧ D'.Separate := by
  have sound : ∀ (l : List V), (∀ v ∈ l, v ∈ D.vertices ∧ D.Alone v) →
      ∀ t ∈ l.map D.part, t.Sound := by
    intro l hl
    rw [List.forall_mem_map]
    exact fun v hv => hS.sound v (hl v hv).1
  cases h with
  | bypass v u hv hu h =>
    refine ⟨fun works => without_works hD hv hu h, without_valid hD hv hu h, ?_⟩
    exact ⟨fun x hx => hS.sound x (Finset.mem_of_mem_erase hx),
      fun x hx => hS.once x (Finset.mem_of_mem_erase hx),
      fun x hx y hy => hS.apart x (Finset.mem_of_mem_erase hx) y (Finset.mem_of_mem_erase hy)⟩
  | series a rest m hm _ hn hg hc =>
    obtain ⟨h1, h2⟩ := series_rule hD hm hg hc
    exact ⟨h1, h2, hS.put hn hg (Term.sound_group.2
      ⟨⟨opened_ne_nil (sound _ hg) (by simp), by simp⟩, opened_sound (sound _ hg)⟩)
      (by rw [Term.parts, opened_parts])⟩
  | parallel a rest m hm _ hn hg hs hk =>
    obtain ⟨h1, h2⟩ := parallel_rule hD hm hg hs hk
    exact ⟨h1, h2, hS.put hn hg (Term.sound_group.2
      ⟨⟨opened_ne_nil (sound _ hg) (by simp), by simp⟩, opened_sound (sound _ hg)⟩)
      (by rw [Term.parts, opened_parts])⟩
  | koon a rest m w hm hw _ hn hg hp hs =>
    have e : ((D.replace (a :: rest) m a
        (.group (.koon (D.k w)) ((a :: rest).map D.part))).withK w 1) =
        D.put (a :: rest) m a (.group (.koon (D.k w)) ((a :: rest).map D.part))
          fun w' => if w' = w then 1 else D.k w' := by
      have hwm : w ≠ .vertex m := by
        rintro rfl
        exact hm (vertex_mem_targets.1 hw)
      simp only [withK, put, replace, Diagram.mk.injEq, true_and, and_true]
      funext w'
      by_cases h : w' = w
      · subst h; simp [hwm]
      · simp [h]
    rw [e]
    obtain ⟨h1, h2⟩ := koon_rule hD hm hw hn hg hp hs
    refine ⟨h1, h2, hS.put hn hg (Term.sound_group.2 ⟨⟨by simp, ?_⟩, sound _ hg⟩)
      (by rw [Term.parts])⟩
    rintro k h
    obtain rfl := Kind.koon.inj h
    refine ⟨hD.one_le_k w hw, (hD.k_le w hw).trans ?_⟩
    rw [hp]
    exact (List.toFinset_card_le _).trans (by simp)

end Diagram

section All

variable {V P : Type*} [DecidableEq V]

omit [DecidableEq V] in
theorem asTerms_works {D : Diagram V P} {works : P → Prop} :
    D.asTerms.TermsWork works ↔ D.Works works := by
  have : ∀ u, D.asTerms.Reached (fun t => t.Works works) u ↔ D.Reached works u := by
    intro u
    constructor
    · intro h
      induction h with
      | input => exact .input
      | vertex v S hw hS hk _ ih => exact .vertex v S (Term.works_part.1 hw) hS hk ih
    · intro h
      induction h with
      | input => exact .input
      | vertex v S hw hS hk _ ih => exact .vertex v S (Term.works_part.2 hw) hS hk ih
  simp only [Diagram.TermsWork, Diagram.Works, this]
  rfl

theorem asTerms_valid {D : Diagram V P} (hD : D.Valid) : D.asTerms.Valid :=
  ⟨hD.closed, hD.one_le_k, hD.k_le, hD.feeds, hD.acyclic⟩

omit [DecidableEq V] in
theorem asTerms_separate {D : Diagram V P} : D.asTerms.Separate where
  sound _ _ := by simp [Diagram.asTerms, Term.Sound]
  once _ _ := by simp [Diagram.asTerms, Term.parts]
  apart u _ v _ := by
    by_cases h : D.part u = D.part v
    · exact .inl (by simp [Diagram.asTerms, h])
    · exact .inr (by simpa [Diagram.asTerms, Term.parts] using h)

/-- **The rules change nothing.** Whatever rules are applied to a valid diagram, in any order, the
system works in exactly the same combinations. What is left is a valid diagram too, and its terms
are separate. -/
theorem rules_change_nothing {D : Diagram V P} (hD : D.Valid) {D' : Diagram V (Term P)}
    (h : Rules D.asTerms D') :
    (∀ works, D'.TermsWork works ↔ D.Works works) ∧ D'.Valid ∧ D'.Separate := by
  induction h with
  | refl => exact ⟨fun _ => asTerms_works, asTerms_valid hD, asTerms_separate⟩
  | tail _ h ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    obtain ⟨h4, h5, h6⟩ := Diagram.rule_changes_nothing h2 h3 h
    exact ⟨fun works => (h4 works).trans (h1 works), h5, h6⟩

end All

end Repyability
