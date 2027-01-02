# RePyability

[![actions](https://github.com/derrynknife/RePyability/actions/workflows/actions.yml/badge.svg)](https://github.com/derrynknife/RePyability/actions/workflows/actions.yml)
[![docs](https://github.com/derrynknife/RePyability/actions/workflows/docs.yml/badge.svg)](https://derrynknife.github.io/RePyability/)

Reliability engineering tools, open source, for students through to
practising professionals.

RePyability builds and analyses systems as reliability block diagrams (RBDs),
taking already-fitted lifetime models (from
[surpyval](https://github.com/derrynknife/SurPyval) or anything exposing
`sf`/`ff`) as its components:

- **Fault trees**: static fault trees (OR, AND and VOTE gates, repeated
  events) evaluated exactly, with common-cause groups, cut sets, importance
  measures, the mean time to the top event, B-lives and hazard, parameter
  sensitivities, uncertainty from fitted event models, and conversion to
  and from block diagrams; NOT gates (exact, with prime implicants),
  dynamic gates (priority AND, cold, warm and hot spares, sequences and
  functional dependencies: the top event probability over time, integrated
  where each is an independent module, simulated otherwise), over repaired
  events and with limited repair crews too; components that wear through
  several levels before they fail; and export to Open-PSA.
- **Reliability**: exact system reliability, hazard and conditional survival;
  the exact MTTF (or simulated, with confidence intervals); B*X* life;
  uncertainty intervals on the reliability, MTTF, B*X* life and time to a
  reliability from uncertain (fitted) component models.
- **Networks**: networks whose links fail, undirected or directed: the
  exact reliability of the connection between two terminals, several, or
  every node (K-terminal and all-terminal reliability), by a decision
  diagram that keeps meshed networks fast; with repaired links, the
  connection's availability over time and in the long run, and how often
  it is lost; with link capacities, the distribution of the maximum flow
  between two terminals (at a time, in the long run and over a window),
  links and nodes that lose part of their capacity before all of it, and
  which loss costs a demand most.
- **Phased missions**: missions through phases (take-off, cruise,
  landing), each with its own diagram over the same components: the exact
  mission reliability and the chance of failing in each phase, with
  common-cause groups whose causes fail their members from the phase they
  strike in, blocks used by how many times a phase calls on them (a gear
  lowered once, a life in cycles), blocks waiting on standby and blocks
  repaired while the mission runs; and how sure each value is, from the
  fits of the lives.
- **Importance**: Birnbaum, improvement potential, RAW, RRW, criticality,
  Fussell–Vesely, structural importance and parameter sensitivity, on
  repairable systems in the long run or over time.
- **Sensitivity, the Greeks**: how far the system moves with each
  component (delta) and with each lever, a life, a repair, the maintenance
  or a crew; the shares of a change, which add up (differential
  importance); whether two improvements are complements or substitutes
  (gamma); which component is moving the availability now, and which
  caused the failures (theta, Barlow–Proschan); and whose parameter
  uncertainty widens the answer (vega).
- **Live state**: reliability, remaining life and importance given each
  component's current age, and covariate-dependent components.
- **Redundancy and dependence**: cold, warm and hot standby; repeated nodes;
  load sharing; junctions (a vote point that never fails); beta-factor,
  MGL and alpha-factor common-cause groups, splitting a probability or a failure rate, in
  block diagrams, repairable systems and fault trees; components that need
  others (a power supply, a network) and stop, fail or run on without them,
  and components that wear faster while others are down (one pump left with
  the whole flow, a drive without its fan)
  ([the guide](docs/guide/dependencies.md)).
- **Campaigns**: legs of repeated phased missions or operating periods
  for a fleet's members, from each member's component ages, with a kit
  of spares (`Campaign`, `Leg`): the chance each leg and the campaign is
  completed, the expected failures and part demands by leg, and the
  state handed from one leg to the next
  ([the guide](docs/guide/campaigns.md)).
- **Mission programmes**: a fleet that repeats a phased mission, with so
  many missions due a day (`MissionProgramme`, `ProgrammeTask`): the
  parts used by period, exact, where every mission is flown; and, played
  out with the turnaround, repairs, scheduled tasks, checks for hidden
  failures, crews and spares on order, the missions flown, completed and
  lost, the time the fleet is fit to fly, and the spares to hold for a
  target ([the guide](docs/guide/programmes.md)).
- **Event trees**: an initiating event's frequency through the success
  or failure of each barrier to each outcome's frequency (`EventTree`),
  barriers given as fault trees that share events or as protection layers
  (LOPA), exact, with each event's importance to an outcome, what moves
  it, how sure it is, what the outcomes cost (the expected consequence and
  the frequency of N or more), and Open-PSA files read and written
  ([the guide](docs/guide/event-trees.md)).
- **Markov models**: a whole system given as its states and the rates
  between them (`MarkovModel`, IEC 61165): the states' probabilities over
  time and in the long run, the visits to each, the availability, the
  failures, the first failure, what it costs and delivers, and how far
  each value moves with each rate, exact
  ([the guide](docs/guide/markov-models.md)).
- **Safety functions**: voted channels (M-out-of-N, votes of votes,
  1oo2D) with proof tests, diagnostics, repair and common cause
  (`SafetyFunction`): the PFDavg, the PFH, the spurious-trip rate and
  the SIL band from one call, exact, the SIL the architecture allows, and
  IEC 61508-6 Annex B's simplified formulas beside them
  ([the guide](docs/guide/safety-functions.md)).
- **Repairable systems**: exact long-run availability, failure frequency and
  MUT/MDT/MTBF; exact availability over time and over a mission, and the
  unavailability to its own precision (a PFD of 1e-17); simulated
  histories with criticality measures; shared repair crews, exact for
  exponential components in the long run and numerical over time, with
  their importance, that may take time to come or work shifts; repairable
  standby groups (a duty unit and its spares,
  each repaired on its own); imperfect repair (Kijima's virtual age), with
  replacement at the N-th failure; repair again or replace for a fleet
  whose units differ (a joint frailty model of repairs and write-offs:
  the best rule for a new unit, and each unit's decision from its
  frailty); and uncertainty intervals on the
  availability and the cost rate from uncertain (fitted) models of the
  lives, repairs and maintenance.
- **Capacity**: how much a system delivers, from its components'
  capacities (with several levels, or degrading through stages): the exact
  distribution of its capacity at a time or in the long run, the
  probability of meeting a demand, the production availability, and what
  is delivered against a demand that varies over time, through a tank
  between two stages if there is one.
- **Spares**: how many spares each component uses over a horizon, for a
  system or a fleet, and the stock that meets a fill rate or a stock-out
  target for a replenishment lead time, with interchangeable components'
  spares pooled on one shelf. For a fleet at several bases with a depot,
  the stock of each site for a budget or an availability, with the modules
  inside each part, emergency orders, and spares sent from base to base;
  and whether each part is best repaired at the base, at the depot or
  thrown away.
- **Timelines**: up/down histories, from outage logs or simulated, with
  their measures (time up, failures and who caused them, first failure);
  merged as a diagram's structure, so a system's history follows from its
  components', with the component behind each of its outages.
- **Schedules on the calendar** (`repyability.schedule`): which dates a
  rule gives (every so many days, weeks, months or years; named weekdays;
  the first Saturday or the last Friday of the month; the first Tuesday of
  November every year; given dates; with seasons and excluded dates), and
  when tasks fall due on them, with two limits, crew visits, and the work
  by month; which of an asset's tasks to do together, and how often. Plain
  data in and out, no clock read.
- **Simulation**: seeded Monte-Carlo run to a tolerance, antithetic pairs,
  control variates from the system's exact twin, parallel runs, runs split
  across machines and merged, or sharded through any executor (Ray, Dask,
  a batch system), comparisons of
  designs with common random numbers, and small failure probabilities by
  rare-event simulation (subset simulation, cross-entropy importance
  sampling); repairable systems simulated compiled, with numba installed.
- **Cost, design and maintenance**: exact and simulated running costs,
  including scheduled (age or block) preventive replacement at system level,
  replacement on condition at periodic inspections (by age or by a measured
  level), opportunistic maintenance of grouped components at each other's
  stops, shutdowns, preventive maintenance that restores a unit only
  partly, and tasks counted in running hours, with the downtime split into
  planned and unplanned,
  with its intervals chosen for a cost or availability target, hidden
  failures found by periodic inspection, with the test intervals chosen for a
  PFDavg target, the total cost of ownership, discounted to a present
  value from new or in the long run, optimal redundancy allocation (for the
  lowest total cost of a repairable system, too, with whole trains given
  copies together), reliability allocation by the classic named methods
  (equal and ARINC-style apportionment, minimum effort, cost-based, AGREE,
  feasibility of objectives), availability allocation to
  MTTF and MTTR targets, and age-replacement and overhaul policies, with
  how sure the best interval is when the life behind it was fitted to data.
- **Saving**: diagrams to and from JSON, seeded results that repeat, and
  every result as plain data (`to_dict()`, ready for `json.dumps`).

```python
import surpyval as surv
from repyability import NonRepairableRBD

rbd = NonRepairableRBD(
    [("s", "pump1"), ("s", "pump2"), ("pump1", "valve"), ("pump2", "valve"), ("valve", "t")],
    {
        "pump1": surv.Weibull.from_params([100, 2]),
        "pump2": surv.Weibull.from_params([100, 2]),
        "valve": surv.Weibull.from_params([200, 1.5]),
    },
)
rbd.sf(50)                     # 0.839: system reliability at t = 50
rbd.birnbaum_importance(50)    # which component matters most
```

New to reliability engineering? The documentation includes
[Learn](https://derrynknife.github.io/RePyability/learn/), a short course
that teaches system reliability from a single part's lifetime to designing
and maintaining whole systems, working every idea out by hand and then with
RePyability, with exercises and worked answers.

## Install

RePyability needs Python 3.11 or later. Install it from
[PyPI](https://pypi.org/project/repyability/):

```bash
pip install repyability
```

Repairable systems simulate about ten times as fast with the optional
compiled engine, which needs [numba](https://numba.pydata.org) (available for
64-bit Linux, macOS on Apple silicon and Windows):

```bash
pip install "repyability[fast]"
```

## What each model can do

The analyses each model type has, and how each family of them is worked
out for each kind of node or component: the gaps are where a cell says
— or ✗. The tables are made from the code (`python -m
repyability.tests.capabilities` writes them, and a test checks they are
current).

<!-- capabilities:start -->

Which analyses each model type has (the method; — where it has none):

| | `NonRepairableRBD` | `RepairableRBD` | `FaultTree` | `Network` | `PhasedMission` | `EventTree` | `MarkovModel` |
|---|---|---|---|---|---|---|---|
| **Reliability and lifetime** | | | | | | | |
| Reliability R(t) | `sf` | — | `sf` | `sf` | `sf` | — | — |
| Unreliability F(t) | `ff` | — | `ff` | `ff` | `ff` | — | — |
| Density, hazard, cumulative hazard | `df` | — | `df` | `df` | `df` | — | — |
| Mean time to (first) failure | `mean` | — | `mean` | `mean` | `mean_time_to_failure` | — | — |
| Each node's own R(t), F(t) and MTTF | `node_sf` | — | — | — | — | — | — |
| B-life, time to a reliability | `bx_life` | — | `bx_life` | `bx_life` | `bx_life` | — | — |
| Given the system's age | `cs` | — | — | — | — | — | — |
| Given the components' ages or states | `sf_given_state` | — | — | — | — | — | — |
| Mean residual and remaining life | `mean_residual_life` | — | — | — | — | — | — |
| Random lifetimes | `random` | — | `random` | `random` | — | — | — |
| Top event probability | — | — | `top_event_probability` | — | — | — | — |
| Every gate's probability | — | — | `gate_probabilities` | — | — | — | — |
| Each phase's failure probability | — | — | — | — | `phase_failure_probabilities` | — | — |
| Reliability over a mission's time | — | — | — | — | `reliability_over_time` | — | — |
| Expected time a mission runs (to failure or its end) | — | — | — | — | `expected_mission_time` | — | — |
| A mission's results from one run | — | — | — | — | `summary` | — | — |
| **Availability and outages** | | | | | | | |
| Reliability and mean time to the first failure | — | `first_failure_sf` | — | `first_failure_sf` | — | — | `first_failure_sf` |
| Long-run availability | — | `mean_availability` | — | `mean_availability` | — | — | `mean_availability` |
| Inherent, achieved and operational availability | — | `availability_kinds` | — | — | — | — | — |
| Each node's availability | — | `node_availability` | — | — | — | — | — |
| Availability over time | — | `point_availability` | `point_unavailability` | `point_availability` | — | — | `point_availability` |
| Over a mission | — | `mission_availability` | — | `mission_availability` | — | — | `mission_availability` |
| Unavailability (precise when small) | — | `mean_unavailability` | `mean_unavailability` | `mean_unavailability` | — | — | `mean_unavailability` |
| Failure frequency, MTBF | — | `system_failure_frequency` | `system_failure_frequency` | `system_failure_frequency` | — | — | `system_failure_frequency` |
| Failure frequency at a time | — | `failure_frequency` | `failure_frequency` | `failure_frequency` | — | — | `failure_frequency` |
| Vesely rate (conditional failure intensity) | — | `vesely_rate` | `vesely_rate` | `vesely_rate` | — | — | `vesely_rate` |
| Mean up and down times | — | `mean_up_time` | — | — | — | — | `mean_up_time` |
| Each state's probability, time in it and visits to it | — | — | — | — | — | — | `state_probabilities` |
| Expected failures and events in a window | — | `expected_events` | `expected_failures` | `expected_failures` | — | — | `expected_failures` |
| Simulated availability (distribution) | — | `availability` | `availability` | `availability` | — | — | — |
| Simulated histories | — | `simulate_timelines` | — | — | — | — | — |
| Each simulation's values, common random numbers | — | `simulation_samples` | — | — | — | — | — |
| Repair crews' jobs and chain | — | `crew_jobs` | — | — | — | — | — |
| Compare two designs | `compare` | `compare` | `compare` | `compare` | `compare` | `compare` | — |
| **Costs and spares** | | | | | | | |
| Long-run cost rate | — | `expected_cost_rate` | — | — | — | — | `expected_cost_rate` |
| Expected cost in a window | — | `expected_cost` | — | — | — | — | `expected_cost` |
| Expected net present value | — | `expected_npv` | — | — | — | — | — |
| A plan against what happened | — | `plan_vs_actual` | — | — | — | — | — |
| What a plan is worth now, and what each event did to it | — | `value_now` | — | — | — | — | — |
| What each next planned replacement is worth now | — | `next_actions` | — | — | — | — | — |
| Simulated net present value (distribution) | — | `npv_distribution` | — | — | — | — | — |
| Best time to switch blocks' running (simulated NPV) | — | `best_switch_time` | — | — | — | — | — |
| Two plans' net present values compared | — | `compare_npv` | — | — | — | — | — |
| Least spend for a bad run's downtime (simulated) | — | `least_spend_for_downtime` | — | — | — | — | — |
| Cost in each of a run of windows | — | `cost_by_window` | — | — | — | — | — |
| Simulated cost (distribution) | — | `cost` | — | — | — | — | — |
| Total cost of ownership | — | `total_cost` | — | — | — | — | — |
| Each component's actions per unit time | — | `node_action_rates` | — | — | — | — | — |
| A replaced component's renewal cycle | — | `replacement_cycle` | — | — | — | — | — |
| Planned and unplanned downtime, failures the plan avoids | — | `maintenance_effect` | — | — | — | — | — |
| Spares demand and stock | — | `spares_demand` | — | — | — | — | — |
| Repairable spares over bases and a depot | — | `spares_front` | — | — | — | — | — |
| Where each part is best repaired, or thrown away | — | `repair_levels` | — | — | — | — | — |
| **Structure** | | | | | | | |
| Minimal path and cut sets | `minimal_cut_sets` | `minimal_cut_sets` | `minimal_cut_sets` | `minimal_cut_sets` | `minimal_cut_sets` | — | — |
| Prime implicants (NOT gates) | — | — | `prime_implicants` | — | — | — | — |
| Each path set's probability | `path_set_probabilities` | `path_set_probabilities` | — | — | — | — | — |
| Cut sets ranked by probability, with their shares | — | — | `ranked_cut_sets` | — | — | — | — |
| Irrelevant components | `find_irrelevant_components` | `find_irrelevant_components` | — | — | — | — | — |
| Structure sizes (counts, depth, core) | `structure_summary` | `structure_summary` | — | — | — | — | — |
| The core that does not reduce | `core_structure` | `core_structure` | — | — | — | — | — |
| Junctions (drawing nodes) | `junctions` | `junctions` | — | — | — | — | — |
| Convert to and from an RBD | — | — | `to_rbd` | `to_rbd` | `from_diagram` | — | — |
| Capacity distribution | `capacity_distribution` | `capacity_distribution` | — | `capacity_distribution` | — | — | `capacity_distribution` |
| Capacity over time | — | `point_capacity` | — | `point_capacity` | — | — | `point_capacity` |
| What each loss of capacity does to a demand | — | — | — | `capacity_importance` | — | — | — |
| Delivered against a demand that varies over time | — | `delivery` | — | — | — | — | — |
| How each analysis is computed | `analysis_routes` | `analysis_routes` | `analysis_routes` | `analysis_routes` | `analysis_routes` | `analysis_routes` | `analysis_routes` |
| Rebuild it with a change to its arguments | `spec` | `spec` | — | — | — | — | — |
| Save and load (dict, JSON) | `to_dict` | `to_dict` | `to_dict` | `to_dict` | `to_dict` | `to_dict` | `to_dict` |
| Export to Open-PSA (MEF) | — | — | `to_open_psa` | — | — | `to_open_psa` | — |
| Import from Open-PSA (MEF) | — | — | `from_open_psa` | — | — | `from_open_psa` | — |
| **Event trees (an initiating event through its barriers)** | | | | | | | |
| Each sequence's probability and frequency | — | — | — | — | — | `sequence_probabilities` | — |
| Each outcome's frequency | — | — | — | — | — | `outcome_frequencies` | — |
| Expected consequence (total risk), each outcome's share | — | — | — | — | — | `expected_consequence` | — |
| Frequency of a consequence of N or more (F-N curve) | — | — | — | — | — | `exceedance_frequencies` | — |
| Each sequence as one fault tree (its prime implicants) | — | — | — | — | — | `sequence_tree` | — |
| **Safety functions (voted channels, proof tests, diagnostics)** | | | | | | | |
| PFDavg, and where it comes from | — | `SafetyFunction.pfd_avg` | — | — | — | — | — |
| PFH (frequency of a dangerous failure) | — | `SafetyFunction.pfh` | — | — | — | — | — |
| Spurious-trip rate | — | `SafetyFunction.spurious_trip_rate` | — | — | — | — | — |
| SIL band, safe failure fraction | — | `SafetyFunction.sil` | — | — | — | — | — |
| Architectural constraints: the SIL that may be claimed | — | `SafetyFunction.architectural_constraints` | — | — | — | — | — |
| Every result in one call, votes in series | — | `SafetyFunction.results` | — | — | — | — | — |
| Votes of votes (2oo4 as 1oo2 of 2oo2) | — | `SafetyFunction.vote` | — | — | — | — | — |
| A result over uncertain failure rates and betas | — | `SafetyFunction.measure_uncertainty` | — | — | — | — | — |
| Levers: rates, repairs, proof tests and betas, set | — | `SafetyFunction.levers` | — | — | — | — | — |
| Saving and loading (dict, JSON) | — | `SafetyFunction.to_dict` | — | — | — | — | — |
| IEC 61508-6's simplified formulas, to compare | — | `SafetyFunction.simplified_formulas` | — | — | — | — | — |
| How each result is computed | — | `SafetyFunction.analysis_routes` | — | — | — | — | — |
| **Campaigns (legs of repeated missions or periods, a fleet, a kit)** | | | | | | | |
| Each leg and the campaign completed | — | — | — | — | `Campaign.completion` | — | — |
| Expected missions completed by leg | — | — | — | — | `Campaign.missions_completed` | — | — |
| Expected failures and part demands by leg | — | — | — | — | `Campaign.failures` | — | — |
| How sure each is, from the fits of the lives | — | — | — | — | `Campaign.completion_uncertainty` | — | — |
| The state at each leg's end, and handed on | — | — | — | — | `Campaign.states` | — | — |
| How each result is computed | — | — | — | — | `Campaign.analysis_routes` | — | — |
| **Mission programmes (a fleet's missions over time, its ground work and spares)** | | | | | | | |
| Missions flown, completed and lost, and time fit to fly | — | — | — | — | `MissionProgramme.simulate` | — | — |
| Parts used by period, every mission flown | — | — | — | — | `MissionProgramme.spares_demand` | — | — |
| Spares to hold for a share flown, completed or fit | — | — | — | — | `MissionProgramme.spares_stock` | — | — |
| How each result is computed | — | — | — | — | `MissionProgramme.analysis_routes` | — | — |
| **Importance measures** | | | | | | | |
| Birnbaum | `birnbaum_importance` | `birnbaum_importance` | `birnbaum_importance` | `birnbaum_importance` | `birnbaum_importance` | `birnbaum_importance` | — |
| Structural | `structural_importance` | `structural_importance` | `structural_importance` | `structural_importance` | `structural_importance` | — | — |
| Improvement potential | `improvement_potential` | `improvement_potential` | `improvement_potential` | `improvement_potential` | `improvement_potential` | `improvement_potential` | — |
| Risk achievement worth | `risk_achievement_worth` | `risk_achievement_worth` | `risk_achievement_worth` | `risk_achievement_worth` | `risk_achievement_worth` | `risk_achievement_worth` | — |
| Risk reduction worth | `risk_reduction_worth` | `risk_reduction_worth` | `risk_reduction_worth` | `risk_reduction_worth` | `risk_reduction_worth` | `risk_reduction_worth` | — |
| Criticality | `criticality_importance` | `criticality_importance` | `criticality_importance` | `criticality_importance` | `criticality_importance` | `criticality_importance` | — |
| Fussell-Vesely | `fussell_vesely` | `fussell_vesely` | `fussell_vesely` | `fussell_vesely` | `fussell_vesely` | `fussell_vesely` | — |
| Differential (DIM) | `differential_importance` | `differential_importance` | `differential_importance` | `differential_importance` | `differential_importance` | — | — |
| Joint (second order) | `joint_importance` | `joint_importance` | `joint_importance` | `joint_importance` | `joint_importance` | — | — |
| Barlow-Proschan | `barlow_proschan_importance` | `barlow_proschan_importance` | `barlow_proschan_importance` | `barlow_proschan_importance` | `barlow_proschan_importance` | — | — |
| Shares of a safety function's PFDavg, common cause apart | — | `pfd_breakdown` | — | — | — | — | — |
| Each block's part in each phase's failures | — | — | — | — | `failure_drivers` | — | — |
| Rate of change over time | `reliability_rate` | `availability_rate` | — | — | — | — | — |
| Uncertainty importance | `uncertainty_importance` | `uncertainty_importance` | — | — | `uncertainty_importance` | — | — |
| Every measure in one call | `importances` | `importances` | `importances` | `importances` | `importances` | `importances` | — |
| All measures given a state | `importances_given_state` | — | — | — | — | — | — |
| Top event given each event | — | — | `conditional_probabilities` | — | — | — | — |
| Parameter sensitivity, levers | `parameter_sensitivity` | `parameter_sensitivity` | `parameter_sensitivity` | `parameter_sensitivity` | `parameter_sensitivity` | `parameter_sensitivity` | `parameter_sensitivity` |
| Tornado data (each lever at its low and high) | `tornado` | `tornado` | `tornado` | `tornado` | `tornado` | `tornado` | `tornado` |
| **Uncertainty** | | | | | | | |
| Of the reliability or availability | `sf_uncertainty` | `mean_availability_uncertainty` | `sf_uncertainty` | `sf_uncertainty` | `sf_uncertainty` | — | — |
| Of the top event probability | — | — | `top_event_probability_uncertainty` | — | — | — | — |
| Of the MTTF | `mean_uncertainty` | — | `mean_uncertainty` | `mean_uncertainty` | `mean_time_to_failure_uncertainty` | — | — |
| Of the B-life | `bx_life_uncertainty` | — | `bx_life_uncertainty` | `bx_life_uncertainty` | `bx_life_uncertainty` | — | — |
| Of each phase's failure probability | — | — | — | — | `phase_failure_probabilities_uncertainty` | — | — |
| Of the expected time a mission runs | — | — | — | — | `expected_mission_time_uncertainty` | — | — |
| Of each sequence's and outcome's frequency | — | — | — | — | — | `sequence_frequencies_uncertainty` | — |
| Of the expected consequence | — | — | — | — | — | `expected_consequence_uncertainty` | — |
| Of the cost rate | — | `expected_cost_rate_uncertainty` | — | — | — | — | — |
| Of the net present value | — | `expected_npv_uncertainty` | — | — | — | — | — |
| **Design and maintenance** | | | | | | | |
| Reliability allocation | `simple_allocation` | `simple_allocation` | — | — | — | — | — |
| Availability, MTTF and MTTR allocation | — | `availability_allocation` | — | — | — | — | — |
| Redundancy allocation | `allocate_redundancy` | `allocate_redundancy` | — | — | — | — | — |
| Reliability-redundancy allocation | `allocate_reliability_redundancy` | — | — | — | — | — | — |
| Cost-reliability front | `redundancy_front` | — | — | — | — | — | — |
| Optimal replacement intervals | — | `optimal_replacement_intervals` | — | — | — | — | — |
| Optimal proof-test intervals | — | `optimal_inspection_intervals` | — | — | — | — | — |

How each family of analyses is worked out on a diagram with each kind of node or component: **E** exact, **N** numerical (to a stated accuracy), **S** simulated, **✗** refused as not worked out (naming the methods, or counting them, where only some are), – where the diagram has nothing the analysis works on. Made from `analysis_routes()` on the test catalogue's diagrams.

<details><summary><code>NonRepairableRBD</code>, by node</summary>

| | Reliability | MTTF | B-life | Given a state | Importance | Sensitivity | Uncertainty | Allocation | Capacity | Simulation |
|---|---|---|---|---|---|---|---|---|---|---|
| A surpyval model | E | N | N | E N | E N | E N | S | E N | – | S |
| A fitted model (with its covariance) | E | N | N | E N | E N | E N | S | E N | – | S |
| A fit with a cure share and zero-inflation | E | N | N | E N | E N | E N | S | E N | – | S |
| A probability per demand | E | – | – | E | E | E N | S | E N | – | S |
| A mixture (`MixtureModel`) | E | N | N | E N | E N | E N | S | E N | – | S |
| A regression node (covariates) | E | N | N | E N | E N | E N | S | E N | – | S |
| A joint model's unit, given its readings | N | N | N | N | N | N | S | N | – | S |
| A degrading node | N | N | N | N | N | N | S | N | N | S |
| A fitted degradation process | E | N | N | E N | E N | E N | S | E N | – | S |
| Cold standby, units not exponential | N | N | N | N | N | N | S | N | – | S |
| Standby with no reliability of its own | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | N; ✗ `allocate_redundancy` | – | S |
| A Markov component with a lifetime | E | N | N | E N | E N | E N | S | E N | – | S |
| Load sharing | E | N | N | E N | E N | E N | S | E N | – | S |
| A repeated node | E | N | N | E N | E N | E N | S | E N | – | S |
| A repeated standby node | N | N | N | N | N | N | S | N | – | S |
| A nested RBD | E | N | N | E N | E N | E N | S | E N | – | S |
| A junction | E | N | N | E N | E N | E N | S | E N | – | S |
| A beta-factor common-cause group | E | ✗ | N | ✗ | E N | E N | S; ✗ `mean_uncertainty` | E N | – | S |
| An MGL common-cause group | E | ✗ | N | ✗ | E N | E N | S; ✗ `mean_uncertainty` | E N | – | S |
| An alpha-factor common-cause group | E | ✗ | N | ✗ | E N | E N | S; ✗ `mean_uncertainty` | E N | – | S |
| Components that need others | E | N | N | E N | E N | E N | S | E N | – | S |
| Capacities | E | N | N | E N | E N | E N | S | E N | E | S |
| A structure too meshed to work out | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | – | S |

</details>

<details><summary><code>RepairableRBD</code>, by component</summary>

| | Long run | Frequency | Over time | Costs | Importance | Sensitivity | Uncertainty | Allocation | Intervals | Spares | Capacity | Simulation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Any life and repair | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| A fitted life | E | E | N | N | E N | E N | S | E | – | N | – | S |
| A fitted Crow-AMSAA process | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A fitted G1, ARA or ARI process | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A probability per demand | ✗ | ✗ | ✗ | ✗ `expected_npv` | ✗ | ✗ | ✗ `mean_availability_uncertainty`, `expected_npv_uncertainty` | ✗ | – | N; ✗ `spares_stock` | ✗ `capacity_distribution` | S |
| A probability per demand, with a demand rate | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| A probability per demand, at set times | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A probability per demand, on a demand plan | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A life with a demand mode beside it | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| A life with demands at set times beside it | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A life with a demand plan beside it | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A mixture life | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| A fitted degradation process life | E | E | N | N | E N | E N | S | E | – | N | – | S |
| Operated part of the time (duty) | N | N | N | N | N | N | S | N | – | N | – | S |
| Tasks counted in running hours (duty) | N | N | N | N | N | N | S | N | N | N | – | S |
| A standby or load-sharing life, simulated | ✗ | ✗ | ✗ | ✗ `expected_npv` | ✗ | ✗ | ✗ `mean_availability_uncertainty`, `expected_npv_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| A delay before the repair | N | N | N | N | N | N | S | N | – | N | – | S |
| k-out-of-n | E | E | N | N | E N | E N | S | E | – | N | – | S |
| A nested RBD | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| A junction | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| Capacities | E | E | N | N | E N | E N | S | E | – | N | E N | S |
| Age replacement | N | N | N | N | N | N | S | N | N | N | – | S |
| Block replacement | N | N | N | N | N | N | S | N | – | N | – | S |
| Opportunistic maintenance | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ `optimal_replacement_intervals` | ✗ | ✗ `capacity_distribution` | S |
| Replacement on condition | N | N | N | N | N | N | S | N | – | ✗ | – | S |
| Replacement on condition by level | N | N | N | N | N | N | S | N | – | ✗ | – | S |
| Hidden failures, tested | N | N | N | N | N | N | S | N | – | N | – | S |
| Tests that take time | N | N | N | N | N | N | S | N | – | N | – | S |
| Tests that can miss a failure | N | N | N | N | N | N | S | N | – | N | – | S |
| An upgrade (another life from a time) | E | E | N | E N | E N | E N | S | E; ✗ `allocate_redundancy` | – | ✗ | – | S |
| An upgrade, age-replaced | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_replacement_intervals` | ✗ | – | S |
| An upgrade, tested | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_inspection_intervals` | ✗ | – | S |
| An upgrade, the unit in service kept | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_replacement_intervals` | ✗ | – | S |
| An upgrade, block-replaced, the unit in service kept | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | – | ✗ | – | S |
| An upgrade, tested, the unit in service kept | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_inspection_intervals` | ✗ | – | S |
| An upgrade, tests that take time | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_inspection_intervals` | ✗ | – | S |
| An upgrade, tests of varying length | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_inspection_intervals` | ✗ | – | S |
| An upgrade, tests that take time, the unit in service kept | N | N | N | N | N | N | S | N; ✗ `allocate_redundancy` | ✗ `optimal_inspection_intervals` | ✗ | – | S |
| A shelf of spares | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| Imperfect repair by Kijima I | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| Imperfect repair by Kijima I, replaced at the *N*-th failure | N | N | ✗ | N; ✗ `expected_cost`, `expected_npv` | N; ✗ `availability_rate` | N | S; ✗ `expected_npv_uncertainty` | N | – | ✗ | – | S |
| Imperfect repair by Kijima II | E | E | ✗ | E; ✗ `expected_cost`, `expected_npv` | E; ✗ `availability_rate` | E N | S; ✗ `expected_npv_uncertainty` | E | – | ✗ | – | S |
| Minimal repair | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| Minimal repair, repairs that take time | ✗ | ✗ | N | N; ✗ `expected_cost_rate` | N; ✗ 10 of 11 | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_cost_rate_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| Limited repair crews | N | N | N | N | N | N | S | ✗ | – | ✗ | – | S |
| Limited repair crews, lives that wear, repairs at one rate | E | E | N | E N | E N | E N | S | E; ✗ `availability_allocation` | – | ✗ | E N | S |
| Limited repair crews, asked for after a delay | ✗ | ✗ | ✗ | ✗ `expected_npv` | ✗ | ✗ | ✗ `mean_availability_uncertainty`, `expected_npv_uncertainty` | ✗ | – | ✗ | ✗ `capacity_distribution` | S |
| Repair crews with a delay before they start | E | E | N | E N | E N | E N | S | ✗ | – | ✗ | – | S |
| Repair crews that work shifts | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ `optimal_replacement_intervals` | ✗ | ✗ | S |
| A standby group | E | E | N | E N | E N | E N | S | E | – | ✗ | – | S |
| Components that stop for want of others | E | E | N | E N | E N | E N | S | E | – | ✗ | – | S |
| Components that fail with others, limited repair crews | E | E | N | E N | E N | E N | S | ✗ | – | ✗ | – | S |
| Components that fail with others, not exponential | N | N | N | N | N | N | S | N | – | ✗ | – | S |
| Components that run on without what they need | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| Components that wear faster while others are down | E | E | N | E N | E N | E N | S | E | – | ✗ | E N | S |
| Those, limited repair crews | E | E | N | E N | E N | E N | S | ✗ | – | ✗ | – | S |
| Those, not exponential | N | N | N | N | N | N | S | N | – | ✗ | – | S |
| Those, not exponential, limited repair crews | N | N | N | N | N | N | S | ✗ | – | ✗ | – | S |
| A Markov component (states and rates) | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| A Markov component with a capacity in each state | E | E | N | N | E N | E N | S | E | – | N | E N | S |
| A beta-factor group, revealed failures | E | E | N | N | E N | E N | S | E | – | N | – | S |
| A beta-factor group, revealed failures, repairs not exponential | N | N | N | N | N | N | S | N | – | ✗ | – | S |
| A beta-factor group, tested | E | E | N | E N | E N | E N | S | E | – | N | – | S |
| An alpha-factor group, revealed failures | E | E | N | N | E N | E N | S | E | – | N | – | S |
| A group whose tests take time | N | N | N | N | N | N | S | N | – | N | – | S |
| A structure too meshed to work out | ✗ | ✗ | ✗ | E; ✗ `expected_cost`, `expected_npv` | ✗ | ✗ | S; ✗ `mean_availability_uncertainty`, `expected_npv_uncertainty` | ✗ | – | N | – | S |

</details>

<details><summary><code>NonRepairable</code>, one part, by its life</summary>

| | Failures over a window | Long-run availability | Best age, and its cost | The next replacement | Counts and costs by window | Policies on opportunities |
|---|---|---|---|---|---|---|
| A surpyval model that wears out | N | E | N | N | N | N |
| An exponential life | N | E | E N | N | N | N |
| A life some units of which never fail | N | E | E N | N | N | N |
| A life with units dead on arrival | N | E | N | N | N | N |
| A fitted degradation process | N | E | N | N | N | N |
| A non-parametric estimate | – | – | E N | ✗ | ✗ | N |
| A nested RBD (a subassembly) | N | N | N | N | N | N |
| A standby or degrading life | N | N | N | ✗ | N | N |
| A standby life, only simulated | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Replaced over a time, not at once | N | E | N | N | – | N |

</details>

<!-- capabilities:end -->

## When is a simulation needed?

[How each node is worked out](docs/nodes.md) has one short table of every kind
of node: exact, numerical or simulated. This section has the detail.

RePyability computes exactly by default: by closed forms, or by
deterministic numerical methods (quadrature, renewal equations, chains) that
give the same answer every run, to a small stated error. It simulates only
when

- the answer is itself random: sampled lifetimes or histories, or the
  spread of an outcome over a window (a cost's percentiles, how many
  failures);
- components depend on each other in a way no exact method solves in
  general; or
- an exact method could exist but has not been written yet.

**Exact or numerical, in any architecture** (series, parallel,
*k*-out-of-*n*, bridges and other meshed diagrams, components in several
places, nested diagrams):

- **components:** surpyval lifetime distributions, degradation processes
  (Wiener and gamma, as the time to their threshold) and fixed
  probabilities (a diagram refuses a non-parametric fit, such as
  Kaplan–Meier: fit a parametric distribution in surpyval); a unit of a
  surpyval joint model of readings and failures, given its readings
  (`JointNode`, from now); repeated nodes; a component given as a Markov chain
  (`MarkovComponent`: its states, the rates between them and the states
  it works in, with a lifetime or restored by its own transitions);
  standby, cold, warm or hot, with spares that may fail to switch in or to
  start: with any number of units operating where every unit is Exponential,
  where the spares are all alike, or where up to five that differ wait; with
  one or two operating, whatever the spares; and with three, up to 16 that
  differ (for a few kinds of lives fewer: the table below); load sharing of
  Exponential units, of identical ones, or of different ones of which up to
  five can be lost;
  common-cause groups, for the system's reliability,
  importance, sensitivity and redundancy allocation (and, splitting the
  failure rate, its MTTF and the analyses given its members' one age:
  [wear-out lives and ages](docs/guide/common-cause-ages.md));
- **non-repairable questions:** reliability, hazard, MTTF, B*X* life and
  importance measures at any time, also given each component's current age;
  the distribution of the system's capacity;
- **repairable questions,** for independent components repaired when they
  fail, replaced on age or block schedules or on condition at inspections,
  or tested for hidden failures (any life, the tests and repairs instant or
  taking time, the tests finding every failure or missing some): the
  long-run availability,
  failure frequency, MUT/MDT/MTBF and cost rate; the availability over time
  and over a mission, and the expected failures, outages, downtime and cost
  over a window, from new or from the components' current states (their
  ages, the repairs going on, where they are in their calendars, the
  chance that each starts when called on, or the long run); the capacity
  distribution in the long run and over time, with the production
  availability of a window; and the spares used over a horizon, and the
  stock to hold for a lead time (but for a component replaced on condition,
  whose spares are counted by simulation). Common-cause groups of
  members with exponential lives, tested or repaired, take nothing away:
  the long-run values, importance and allocations stay exact, and the
  values over time from new numerical;
- **fault trees of repaired or tested events** (repeated events, VOTE and
  NOT gates included), beside fixed probabilities and lives that are not
  repaired: the top event's unavailability over time, its average over a
  window and in the long run (with no life that is not repaired), and,
  for a coherent tree, its failure frequency and expected occurrences,
  from the tree's own decision diagram over the events' curves, and the
  importance measures at a time; with common-cause groups of repaired
  events with exponential lives, the groups' chains conditioned on
  module by module, for the measures and the failure frequency at a
  time too.

**Simulated**, or refused with the simulation to run instead:

| Situation | Today | Must it be simulated? |
|---|---|---|
| **What you ask** | | |
| Sampled lifetimes or histories, and distributions or percentiles of an outcome over a window | Simulated (from new, or from the components' current states); each simulation's histories, the system's and its components', kept whole as timelines by `simulate_timelines` (from new) | Yes: the answer is a sample. Its mean over a window (failures, outages, downtime, cost, the capacity delivered) is exact, from new or from a state: `expected_events`, `expected_cost`, `mission_capacity`. |
| The reliability and mean time to the first failure of a repairable system with maintenance on condition, in groups or at shutdowns, or with too many lives and repairs that are not exponential in one redundant part | Simulated on request (`first_failure_sf(method="simulate")`); bracketed without simulating, wherever the expected events are worked out, by `first_failure_bounds` (between one less the expected system failures and one less the unavailability; the upper bound is 1 where the system takes planned outages), and the mean bounded below by `mean_time_to_first_failure_bound`. A redundant part of Weibull, gamma, lognormal or other units is worked out without simulating while it is small enough (four such units with repairs, or a few more that are alike, and exponential ones beside them; the [guide](docs/guide/repairable.md#reliability-until-the-first-failure-exact) says which sizes): how far each life and repair has gone is followed over time, to `rtol`. Tests and planned replacements are followed from date to date. Common-cause and standby groups of exponential units are in the chain, exactly, and standby groups of up to some three units that wear, numerically | Maintenance on condition, in groups or at shutdowns: until it is followed too. What is followed grows with the number of different units that are not exponential, so larger redundant parts need another method. The lower bound is close while the expected failures are well under 1. |
| Comparing two designs (`compare`) | Exact where both designs' expected values are (their MTTFs; a repairable system's mission availability and expected cost), with no simulation (#236); otherwise, or on request (`method="simulate"`, `control_variate=False`), simulated with common random numbers | Only where a design's own values are simulated. |
| What is delivered against a demand that varies over time (`delivery`) | Over a window, numerical wherever the capacity over time is: the time spent at each capacity in each of the demand's steps. In the long run, exact as the capacity's distribution there is; a demand that repeats beside components tested or replaced on a calendar is refused, naming a window. Where the capacity over time is refused, simulated over a window, each simulation's capacity against the demand; and with a tank between two stages (`storage`), its level followed through each simulation | Only where the capacity over time is. Beside a calendar the long run could be averaged over a period common to both. With a tank, yes, but for the long run of units that fail and are repaired at constant rates, whose equations could be solved. |
| The uncertainty from fitted component parameters (`sf_uncertainty`, `mean_uncertainty`, `bx_life_uncertainty`, `time_to_reliability_uncertainty`; for a repairable system `mean_availability_uncertainty`, `point_availability_uncertainty`, `mission_availability_uncertainty`, `expected_cost_rate_uncertainty`; for a mission `sf_uncertainty`, `phase_failure_probabilities_uncertainty`, `bx_life_uncertainty`, `mean_time_to_failure_uncertainty`, `expected_mission_time_uncertainty`; for a campaign `completion_uncertainty`, `missions_completed_uncertainty`, `failures_uncertainty`) | Sampled over the parameters, randomly or quasi-randomly (`sampling="sobol"`), each draw exact or numerical as the diagram's own value is; refused for a mission or a campaign whose own value is simulated | Sampling is the method. |
| Small failure probabilities, with a node only simulations take | Rare-event simulation (`unreliability_interval`); `ff` refused | Only while the node has no reliability of its own: an exact diagram gives `ff` directly, to full precision however small, and one with a numerical node, such as a cold-standby group of non-exponential units, to the [accuracy standard](docs/accuracy.md) however small. |
| **Components** | | |
| A probability of failing per demand (fail to start) in a repairable diagram | With a `"demand_rate"` (demands arriving as a Poisson process, each failing the unit with the probability): an exponential life of rate the demand rate times the probability, so exact or numerical on every route, as that life is. With `"demand_times"` (demands at set times, a recurrence rule's through `rule_times`): its values over a window exact (a sum over the demands), the long run, mean lives and importances refused, the rest simulated. With a `"demand_plan"` (a rate that changes): an exponential life in demands on the plan's clock, as a duty plan that changes, so its values over a window from new numerical, for a unit repaired as new with no task, tests or shutdown, else simulated. Without any: simulated (a unit fails at once with the probability, or never), the exact and numerical analyses refused, naming the key. Beside a life that wears out (`"demand": {"probability": p, "rate": d}`): competing risks renewed together, a life of the life's hazard plus `d p`, so exact or numerical on every route, as a life taken by its functions is. Beside a life, at set `"times"` or on a `"plan"` of rates in place of the `"rate"`: competing risks renewed together on the diagram's clock: its values over a window numerical (a renewal equation on the clock, solved forward on a grid), the long run, mean lives and importances refused, the rest simulated (the Python engine) | Partly: with demands at a rate, its failures are a Poisson process; demands at set times end, so they have no long run; on a plan that changes each unit's life depends on when it is put in, so there is no long run either. A life with demands at set times or on a plan beside it is renewed with them, but they are not, so each unit's life depends on when it is put into service, and set times end: no long run. |
| Standby with four or more units operating and more than five spares that differ, of non-exponential units, and load sharing of different units of which more than five can be lost | Simulated in the system's simulations; the analyses that need the group's reliability refused | Only in practice: given when each unit that has failed did, the others are independent (which is [proven](docs/proofs/lean/README.md)), so the group's reliability is an integral over those times, one more for each unit it may lose. It is worked out so for up to five, whichever units operate and wait, cold or warm, with spares that may fail to switch in or start; more would take hours, and so would four or five with several guaranteed periods, which are simulated too. With two or three units operating it is worked out for many more (up to 16 behind three), each unit's life written as a sum of exponentials, unless three operate and a life has a guaranteed period, a step or an end, or is all but fixed. Spares all alike are numerical however many (each operating position can be worked out by itself), and so are one or two units operating whatever the spares, and identical units that share a load; hot standby (k-out-of-*n*) is exact, and Exponential units, in standby or sharing a load, too (a Markov chain). A life that ends in steps (a fixed length, a Uniform) is simulated where three or more units operate with spares that differ. |
| Anything such a node is part of | Simulated in the system's simulations; the analyses that need the node's reliability refused | Only while the node has no reliability of its own. |
| Common-cause groups: analyses given ages for members of different ages or a group splitting a failure probability, and the MTTF of such a group | Refused (a simulated MTTF leaves a probability split out) | No. A group splitting the failure rate (`basis="rate"`) is exact given its members' one age, as a share of their hazard is one hazard only then, and a shock at its own rate that fails members of any lives and ages is an exponential node in series with them, and `shock_nodes` writes out shocks that fail each member with a probability ([the guide](docs/guide/common-cause-ages.md)). A group splitting the failure rate has an exact MTTF, and the simulations draw its shared shocks. Importance, parameter sensitivity and redundancy allocation are exact with groups (a beta-factor member's copies join its group), and parameter uncertainty is sampled with them. |
| **Architecture and maintenance** | | |
| Phased missions and networks too large for their decision diagrams | Refused, pointing to `method="simulate"` | Only in practice: the diagrams grow with the phases' and the network's width rather than their paths, so meshed missions and networks are exact (a network grid of 100 nodes in a few seconds); one of 121 nodes passes the limit, `repyability.network.MAX_STATES`, which can be raised. |
| Phased missions with blocks repaired during their phases, or on standby | Exact (`reliability`, `phase_failure_probabilities`, the measures a block is held in) where every life has a constant failure rate in every phase and every repair is exponential; simulated otherwise (`reliability_interval`, `summary`, `method="simulate"`), the exact routes refusing | Not for wear-out lives: a block's age then matters to when it is back or called on. Exponential lives and repairs are a Markov chain over the blocks' states, carried through the phases, a phase's down states absorbing. |
| Campaigns: legs that swap failed components from a stock or repair them between missions | Exact where nothing feeds back: the completion where no leg swaps or repairs anything, and the expected failures, the states, the stock and the expected missions completed a place at a time, where each part in stock is fitted at one place (or nothing is swapped) and no repair can overrun its window. Otherwise refused, pointing to `method="simulate"`, which plays the campaigns by the hand-off's rules and gives each value with its confidence interval | Not for the failures and the stock of a kit several places share: the places and the stock left are a chain from mission to mission, which grows with the places and has not been written. Yes, in general, for the completion with swaps or repairs: a component swapped or repaired comes back, so a phase working at its last occurrence no longer says it worked at the others, and with repairs the missions depend on each other through the units' ages. Not for repairs that can overrun: a member's jobs wait for each other, a chain not written. |
| Mission programmes: a fleet's missions over time, its ground work and its spares | The parts used by period where every mission is flown exact (each component a renewal count on its own missions), but for blocks on standby and hidden failures that wait for a check, refused; the missions flown, completed and lost, the time fit to fly, the waits for spares and the stock that meets a target simulated | Yes, in general, with a fleet of any size: which member is ready turns on every member's failures, repairs, crews and spares together. Not for the parts used with blocks on standby or hidden failures: a member's blocks are then a chain from mission to mission, not written. |
| Fault trees whose repaired events are under dynamic gates, or wait for a repair crew | Exact (the unavailability and the failure frequency, over time and in the long run) where every life and repair is exponential; simulated otherwise (`availability`, `top_event_probability(method="simulate")`), the exact routes refusing | In general, yes: what happens next then turns on how long each event has been up or under repair. Exponential lives and repairs are a Markov chain over which events are down, in what order, and the units the spare gates run on. |
| Block diagrams too meshed for their decision diagrams | Simulated (lifetimes, availability, cost and timelines, in Python); the exact and numerical analyses refused | Only in practice: the diagram grows with how wide the mesh is rather than with its paths, so most meshes are exact (a 10 × 10 grid in a fraction of a second, a random mesh of 60 nodes and 345 links in a few seconds); one of 70 nodes and 485 links passes the limit, `repyability.rbd.bdd.STEP_LIMIT`, which can be raised. |
| Common-cause groups in a repairable diagram | For exponential lives, tested or repaired: the long run, importance and the allocations exact (a beta-factor member's copies join its group, and the availability allocations keep the members' availability), and numerical where the repairs of revealed failures are not exponential (how far each has gone is followed beside the members' states, for a few members) and where the members' tests and repairs take time (#220): a fixed or an exponential time exactly, any other length on pieces of the time since the test (#106); the values over time numerical (the groups' Markov chains), from new, from the members' states or from the long run (#106), and the simulations draw the shared causes, from new or from the members' states, in Python. Shocks at a rate of their own (`Shocks`: each failing each member with a probability, the members of any lives, each then repaired or found at its test on its own): for exponential members, tested or repaired, of rates, repairs and tests of their own, exact as the groups that split the rate are (the long run, importance, the values over time, a member's own availability and spares, and with repair crews); for a few members of any lives and repairs, whose failures are revealed, numerical (how far each has gone is followed too); and simulated, in Python, for members of any lives that are tested, maintained on a schedule, repaired imperfectly or in a maintenance group, from a state too (a tested member perhaps failed, unseen, by a shock since its last test). Members of other lives in the groups that split the rate refused, as are copies of members whose tests or repairs take time or are not exponential, tests and repairs that can run into the next test, and members held | Other lives: a shared cause has no one rate for members of different ages, so they need a model first. Shocks at their own rate are that model for members of any lives: worked out but for many members that wear, whose ages take too many states, and for those that are tested or maintained. Without repairs, [the guide](docs/guide/common-cause-ages.md) has a second: a share of the hazard of members of one age. |
| Shared repair crews | For exponential lives and repairs, the long run and importance exact, and the values over time numerical (the same Markov chain, followed by uniformization; past 200,000 states it is followed without its longest queues, numerical, as far as that leaves every value within the accuracy standard, and refused beyond), the long run exact for lives of any shape too where every repair is exponential at one rate, first come, first served, and the redundancy allocation exact (each design's chain, its copies queueing for the crews), but the allocations of availability targets; common-cause groups in the same chain, a strike's members queueing in the diagram's order; other lives and repairs numerical for a few components (how far each has gone is followed beside the chain's states, as the first failure follows it: [how many](docs/guide/repairable.md#how-many-components-that-wear)), and refused beyond; maintenance and tests, and a delay of a component's own before its repair asks for a crew (`"repair_delay"`), simulated. The maintenance and test intervals are chosen as if every repair started at once on request (`assume_unlimited_crews=True`), for a plan to simulate with the crews. A delay before a crew starts (`crew_delay`, a call-out crew's `"delay"`) that is exponential, or a Gamma time of a whole shape, is followed in stages by the same chain, one of any other length, a fixed time too, as other repairs are; crews that work shifts (`crew_hours`) are simulated | Other lives: only for more than a few components, and not in the long run where the repairs are all at one rate (only the mean of each life counts then). A component's own delay before it asks for a crew: no, an exponential one would be a state more for each component in the same chain. Shifts: no, for exponential lives and repairs the chain could be followed from one shift's edge to the next. |
| Standby groups (a duty unit and its spares, repaired) | For exponential units, the long run and importance exact, and the values over time numerical (the units' Markov chain, followed by uniformization); other units numerical, a pair (one needed) by a way of its own: a cold one with one repair at a time by its cycle, in the long run and over time (a renewal equation on a grid, two with a switch that can fail; repairs of a fixed length too); a cold one with both repaired at once by a Markov renewal process on the other unit's elapsed repair in the long run, and on what it has left over time; a warm one with one repair at a time by a Markov renewal process on its operating unit's used life (and, with a switch that can fail, on the waiting spare's), and with both repaired at once by one on those and a repair's time left, in the long run; and over time, with a sure switch, by one on how long its unit runs (and, with both repaired at once, on what a repair has left); any other group (a warm pair's values over time with a switch that can fail, three units or more, more than one needed) as a chain of its units, each life and repair in a few stages, up to some two thousand states: three units of any lives, or four | Only a group too large for that, or with units dead on arrival or of a fixed life, or over time of a fixed repair. |
| Markov components (states and the rates between them) | The long run, importance and long-run capacity exact (the chain's long-run distribution), and the values over time, the expected events and costs over a window and the capacity over time numerical (the chain followed from its start by uniformization); the simulations draw its times in each state and its next states, and follow the capacity of the state it is in. It takes no repair crew: the diagram's crews serve the other components, their chain beside its own. Refused: membership of a common-cause group, maintenance, tests and a shelf of spares on it (write them as states and rates). Its failures are counted as spares along its chain (numerical), and its costs for ever are discounted from one linear system | No: the chain is exact (the first failure of a diagram with one takes its chain in, its failed states absorbing, beside the crews' chain too). |
| Components that stop or fail for want of others (`FunctionalDependency`), or wear faster without them (`Cascade`) | For exponential lives, and repairs that are exponential or take no time, exact: the long run, importance, capacity and first failure from the Markov chain of the components tied together (the crews' own, with limited repair crews), and numerical over time; for other lives and repairs all of these numerical, for a few components tied together (how far each has gone is followed beside the chain's states), and refused beyond; a trigger that is maintained, tested, a standby group, a nested diagram or in a common-cause group, simulated. Those that run on without what they need, and any that need others in a non-repairable diagram, are as exact as the diagram is without the dependency (the supply is in series with them, wherever they are drawn) | Other lives: only for more than a few components tied together, as what is left of a life depends on when the others failed. |
| Opportunistic maintenance (renewals at a group's stops) | Simulated | Yes: each member's renewals depend on the others' ages. |
| Imperfect repair (Kijima), with or without replacement at the *N*-th failure | Kijima I, minimal repair included (`q = 1`, or a fitted Crow-AMSAA, Duane or Cox-Lewis process), is numerical over a window from new while it is not replaced, and in the long run where it is, at the *N*-th failure or at an age (minimal repair's exact, a renewal cycle; Cox-Lewis's with a failure limit by quadrature, #402); without a replacement its long run is refused. Kijima II with `q` below 1 is worked out in the long run, replaced at the *N*-th failure or not at all (exact for a Weibull life never replaced), and simulated over a window or replaced at an age. With tests or from a state: simulated | In part: a repair does not renew the unit, but its past counts through one number, its virtual age, and its failures are followed one after another in it. Values over time with replacement could be numerical, as a renewal of its cycle; Kijima II over time would need its age and its operating time together. |
| Preventive maintenance that restores a unit only partly (Kijima), with or without replacement at every *N*-th task | By age, where a failure is repaired as new: numerical, in the long run and from new (its spares and best intervals too), as its age after its tasks does not depend on chance (which is [proven](docs/proofs/lean/README.md)). On the calendar or on condition, with imperfect repair too, or from the unit's virtual age: simulated (availability, cost, timelines and the spares used, in Python); the exact and numerical analyses refused | The rest, no: the virtual age could be followed from one task to the next on a grid, as a measured degradation level is. That is not built. |
| Shutdowns: outages that hold the system or some blocks off line for a fixed time, the blocks' work done in them | On a period, over blocks that fail independently: exact or numerical as the blocks' own values are (the long run, the values over time, the expected events, costs and NPV), "older than" numerical; the simulations follow the windows, in Python. At given times (outages on a timeline), the same over a horizon where the blocks worked on are renewed at each, or kept unless due (numerical, stretch by stretch), and no long run (refused: the outages end); so too a block renewed at several shutdowns, each renewal its own shut's length. With a restoration at a shut, a block tested at given times, or with blocks tied together (crews, common causes, maintenance groups): simulated. The importance measures, capacities, first failure, spares, allocations, parameter uncertainty and interval searches refused for now | A block tested at given times: no, its recursion could take the times as the renewed and the kept block's do. A restoration: yes (the unit's virtual age is not a renewal's). The rest are not taken in yet. |
| Planned against unplanned downtime, and the failures a plan avoids (`maintenance_effect`) | Exact or numerical where the diagram's and its run-to-failure twin's values over a window are, over blocks that fail independently: each block's probability of having failed over time, beside its downtime, from its curve (maintenance and timed tests at age or on a calendar, shuts on a period or at given times, nested RBDs), in the long run too (where there is one); the simulations follow it path by path, on both engines. With planned outages and limited repair crews or common-cause groups, or with partial restoration: simulated | Crews and common-cause groups, no: their chains could keep a block in planned work apart from one in a repair, as a single block's curve does. |
| Replacement on condition by a measured degradation level | Numerical, from new, from a state (a level measured now, new on its calendar, or in a repair or replacement) and in the long run: the values over time and the long run follow the level's distribution on a grid of levels from one inspection to the next, as replacement on condition by age follows ages; the simulations (in Python) give the spread | No: between inspections the level is a Markov process. |
| An upgraded part (another life from a time) | Numerical over a horizon (the availability, expected events, costs and NPV), from new or from a state, on its own or with block or age replacement, or with tests on a period of their own: the unit in service replaced at the upgrade (with tests or repairs that take time, or tests that miss failures, once the test or repair under way is over, of a fixed length or what is left of one of varying length); kept in service until its next failure or due replacement (`"replace_in_service": False`) on its own, with age or block replacement, or with tests of any kind, each unit with the life in service when it is put in; the simulations follow it, in Python; the long run is that once upgraded. Tests on a calendar of their own (given times, or operating time): simulated, the values over a horizon refused | Yes, for tests on a calendar of their own: the tested unit's model takes its tests on a period. |
| A load that changes with the clock (a covariate schedule or path), or a duty plan that changes and repairs that take time | Over a window from new, numerical, for a unit repaired as new with no task, tests or shutdown: the time that each unit goes in depends on the past only through the one before, so a renewal equation in that time follows them ([proven](docs/proofs/lean/README.md#a-load-that-changes)). With any of those, or from a state, simulated. The long run is refused | Only in part: tasks and tests at set times could be followed in the same way. |
| A shelf of spares (a component's `"spares"`: a stock reordered one for one, each order arriving a lead time later) | Simulated (availability, cost, timelines, the spares used and the stock to hold, in Python; the compiled engine refuses it); the exact and numerical analyses refuse the node, but those of the node probabilities given or of the structure alone | Yes, in general: a repair that finds the shelf empty waits for the next order to arrive, so each unit's downtime depends on the demands before it. A unit replaced at a constant rate with no stock is a renewal with its repair lengthened by the lead time, and a stock that never runs out is no shelf. |
| Spares with repair crews, standby groups, opportunistic maintenance, imperfect repair or partial restoration | Refused, pointing to `spares_demand(method="simulate")`, as are the spares of a component replaced on condition. Otherwise numerical, demand and stock: partial restoration by age, with tasks in no time or a fixed one; block-replaced components', whether their repairs and block replacements take time or not, and tested components', whatever their tests and repairs take and whether their tests miss failures (for the stock, a fleet's together, on the same dates) | Yes, in general: a crew's queue, a group's switching or stops, an imperfect repair and a partial restoration make the replacements depend on more than each unit's own lives. |

Where a system's expected values over a window are exact,
`availability()` and `cost()` give them by default, with no error, and the
simulations give their spread. Where a system needs simulating for a few of
its nodes (a standby group of other lives, a nested RBD sharing a crew, a
unit repaired by Kijima II or restored partly on the calendar), their mean intervals by default take each
simulation's expected values given those nodes' histories, every other node
exact given their states: a fraction of the error of the simulations' own.
`conditional=True` simulates only those nodes, for the same means in less
time.

For your own diagram, `analysis_routes()` says how each analysis will be
computed (exact, numerical, simulated or refused) and why, without running
anything; a refusal's message names the simulation to run instead. The
[guide](https://derrynknife.github.io/RePyability/guide/saving/#what-is-exact-and-what-is-simulated)
lists every method's route.

## Documentation
The full documentation — tutorial, user guide, concepts and API reference — is
hosted at
**[derrynknife.github.io/RePyability](https://derrynknife.github.io/RePyability/)**.

It is built with [MkDocs](https://www.mkdocs.org/) from the sources in `docs/`
and `mkdocs.yml`, and published to GitHub Pages on every push to `main`. To
build and serve it locally:

```bash
pip install -e .[docs]
mkdocs serve            # then open http://127.0.0.1:8000
```

The source lives in `docs/` and `mkdocs.yml`; start with `docs/index.md`.

## User stories

[`stories/`](stories/README.md) holds the questions users and agents should
be able to answer with RePyability, with how we will know they are answered.
Questions and bug reports are welcome in the
[issue tracker](https://github.com/derrynknife/RePyability/issues).

## Related

[Reliafy](https://reliafy.com) is a hosted, browser-based app built on RePyability and SurPyval, for building reliability block diagrams and analysing their reliability and availability without writing code.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): setting up, the checks a change
needs (`scripts/check.sh`), and the parts of the package that must agree
with each other.
