import RepyabilityProofs.Examples
import RepyabilityProofs.PartialMaintenance
import RepyabilityProofs.WarmSparesProof

/-!
# What the main theorems rest on

Lean's three standard axioms and nothing else. A `sorry` or an axiom of our own anywhere below one
of them would show here, and the build would stop.
-/

/-- info: 'Repyability.topological_of_isOrdered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.topological_of_isOrdered

/-- info: 'Repyability.calculate_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.calculate_eq

/-- info: 'Repyability.rules_change_nothing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.rules_change_nothing

/-- info: 'Repyability.Term.values_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Term.values_eq

/-- info: 'Repyability.Plan.values_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Plan.values_eq

/-- info: 'Repyability.planOfSets_decides' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.planOfSets_decides

/-- info: 'Repyability.planOfGraph_decides' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.planOfGraph_decides

/-- info: 'Repyability.exists_decomposes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.exists_decomposes

/-- info: 'Repyability.decomposes_right' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.decomposes_right

/-- info: 'Repyability.values_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.values_eq

/-- info: 'Repyability.fold_values_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fold_values_eq

/-- info: 'Repyability.fold_parts' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fold_parts

/-- info: 'Repyability.exists_pivots' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.exists_pivots

/-- info: 'Repyability.values_eq_real' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.values_eq_real

/-- info: 'Repyability.exists_reduced' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.exists_reduced

/-- info: 'Repyability.Examples.bridge_value' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Examples.bridge_value

/-- info: 'Repyability.Examples.drawnTwice_value' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Examples.drawnTwice_value

/-- info: 'Repyability.Examples.bridge_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Examples.bridge_ends

/-- info: 'Repyability.Examples.drawnTwice_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Examples.drawnTwice_ends

/-- info: 'Repyability.Spares.warm_spares' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.warm_spares

/-- info: 'Repyability.Spares.warm_spares_or_not' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.warm_spares_or_not

/-- info: 'Repyability.Spares.group_is_its_places' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.group_is_its_places

/-- info: 'Repyability.Spares.endsAt_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.endsAt_zero

/-- info: 'Repyability.Spares.endsAt_succ' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.endsAt_succ

/-- info: 'Repyability.Spares.lasts_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.lasts_one

/-- info: 'Repyability.Partial.kijima1_ages' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.kijima1_ages

/-- info: 'Repyability.Partial.kijima2_ages' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.kijima2_ages

/-- info: 'Repyability.Partial.restoredTo_ages' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.restoredTo_ages

/-- info: 'Repyability.Partial.virtualAge_mod' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.virtualAge_mod

/-- info: 'Repyability.Partial.works_chance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.works_chance

/-- info: 'Repyability.Partial.comes_chance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.comes_chance

/-- info: 'Repyability.Partial.mean_hours' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.mean_hours

/-- info: 'Repyability.Partial.first_failure' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Partial.first_failure
