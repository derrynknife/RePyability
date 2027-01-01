import RepyabilityProofs.Examples
import RepyabilityProofs.LifeChance
import RepyabilityProofs.CutSetsProof
import RepyabilityProofs.WrittenProof
import RepyabilityProofs.CausesCalculator
import RepyabilityProofs.ListSets
import RepyabilityProofs.PartialMaintenance
import RepyabilityProofs.WarmSparesProof
import RepyabilityProofs.RoundedEndsProof
import RepyabilityProofs.ImperfectRepairProof
import RepyabilityProofs.ClockLives
import RepyabilityProofs.ByFailuresProof
import RepyabilityProofs.Formula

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

/-- info: 'Repyability.Spares.reliability_between' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Spares.reliability_between

/-- info: 'Repyability.Repairs.ageOne_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.ageOne_eq

/-- info: 'Repyability.Repairs.ageTwo_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.ageTwo_eq

/-- info: 'Repyability.Repairs.ran_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.ran_eq

/-- info: 'Repyability.Repairs.lasts_tail' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.lasts_tail

/-- info: 'Repyability.Repairs.mean_failsAt' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.mean_failsAt

/-- info: 'Repyability.Repairs.mean_ran' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.mean_ran

/-- info: 'Repyability.Repairs.long_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Repairs.long_run

/-- info: 'Repyability.Clock.next_depends_on_last' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Clock.next_depends_on_last

/-- info: 'Repyability.Clock.expected_failures' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Clock.expected_failures

/-- info: 'Repyability.Clock.expected_in_repair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Clock.expected_in_repair

/-- info: 'Repyability.Clock.failures_are_repairs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Clock.failures_are_repairs

/-- info: 'Repyability.Clock.expectedFailures_Iic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Clock.expectedFailures_Iic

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

/-- info: 'Repyability.ByFailures.shared_load' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.ByFailures.shared_load

/-- info: 'Repyability.ByFailures.standby' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.ByFailures.standby

/-- info: 'Repyability.Formula.superposition' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Formula.superposition

/-- info: 'Repyability.Formula.near_as_the_lives' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Formula.near_as_the_lives

/-- info: 'Repyability.Formula.share_of_itself' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Formula.share_of_itself

/-- info: 'Repyability.Formula.followed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Formula.followed

/-- info: 'Repyability.Formula.converges' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.Formula.converges

/-- info: 'Repyability.life_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.life_eq

/-- info: 'Repyability.values_over_time' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.values_over_time

/-- info: 'Repyability.mean_life' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.mean_life

/-- info: 'Repyability.density_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.density_eq

/-- info: 'Repyability.failure_rate_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.failure_rate_eq

/-- info: 'Repyability.groups_in_a_diagram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.groups_in_a_diagram

/-- info: 'Repyability.diagram_in_a_diagram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.diagram_in_a_diagram

/-- info: 'Repyability.spares_in_a_diagram' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.spares_in_a_diagram

/-- info: 'Repyability.sets_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.sets_eq

/-- info: 'Repyability.works_iff_path_set' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.works_iff_path_set

/-- info: 'Repyability.fails_iff_cut_set' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fails_iff_cut_set

/-- info: 'Repyability.fold_sets_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fold_sets_eq

/-- info: 'Repyability.count_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.count_eq

/-- info: 'Repyability.fold_count_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fold_count_eq

/-- info: 'Repyability.common_causes_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.common_causes_eq

/-- info: 'Repyability.fold_common_causes_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fold_common_causes_eq

/-- info: 'Repyability.unions_mean' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.unions_mean

/-- info: 'Repyability.struckJust_alike' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.struckJust_alike

/-- info: 'Repyability.byNumber_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.byNumber_eq

/-- info: 'Repyability.written_out_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.written_out_eq

/-- info: 'Repyability.fold_written_out_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.fold_written_out_eq

/-- info: 'Repyability.calculateWith_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.calculateWith_eq

/-- info: 'Repyability.listSets_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.listSets_eq

/-- info: 'Repyability.listSets_nodup' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms Repyability.listSets_nodup
