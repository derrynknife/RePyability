# Model Atlas: the system reliability landscape

> **Status: reference, not a roadmap.** This is a map of the space of
> system models RePyability covers or *could* cover, and of how each
> question is worked out today. It is for placing a new model or analysis
> consistently and for seeing what the whole landscape looks like; a gap
> listed here is not scheduled work. Brought up to date with `dev` on 30
> Dec 2026 (0.23). The counts in "How it is worked out"
> are made by `python -m repyability.tests.atlas`; every public class is
> named in "What exists", which `test_model_atlas.py` checks.

A system question is placed by picking a value on each of the axes below.
RePyability's analyses take fitted lifetime models as they are (fitting
is surpyval's), so the axes are about systems, dependence, maintenance and
the questions asked of them, not about estimation.

## The axes

```
1. System form              # how the components make up the system
   ├── single unit          # one part or unit and its plan (NonRepairable,
   │                        #   Repairable, UnitPlan, the RCM functions)
   ├── block diagram        # series, parallel, k-out-of-n, bridge and any
   │                        #   meshed diagram; nested diagrams; repeated nodes
   ├── fault tree           # static gates (AND, OR, VOTE, NOT); dynamic gates
   │                        #   (PAND, SPARE, SEQ); functional dependency (FDEP);
   │                        #   a component at a level or worse (LEVEL)
   ├── event tree           # an initiator through barriers to outcomes
   ├── network              # two-terminal, K-terminal, all-terminal; directed;
   │                        #   link capacities (maximum flow)
   ├── phased mission       # phases, each its own diagram over one set of blocks;
   │                        #   its missions as a campaign's legs, or as a fleet's
   │                        #   programme
   ├── safety function      # voted channels with proof tests and diagnostics
   │                        #   (IEC 61508's PFDavg, PFH, SIL)
   ├── Markov / state model # a whole system given as states and rates
   └── Petri net            # out of scope (maintainer, 30 Nov 2026)

2. Component behaviour      # what one block does on its own
   ├── non-repairable       # a life; or a probability per demand
   ├── repairable           # perfect repair (renewal), minimal repair,
   │                        #   imperfect repair (Kijima I/II, G1, ARA, ARI)
   ├── standby              # cold, warm, hot; switching and starting that can fail
   ├── on demand            # a probability per demand: at a rate, at set times,
   │                        #   on a plan, so many to a mission's phase; beside
   │                        #   a life; or a life counted in demands
   ├── degrading            # stages (DegradingNode), a degradation process to a
   │                        #   threshold, a level read at inspections
   ├── multi-state          # capacities per node or per state, Markov states
   └── conditioned          # covariates, a covariate or duty schedule, a joint
                            #   model's unit given its readings, a Bayesian
                            #   predictive

3. Dependence               # how components affect each other
   ├── independent
   ├── common cause         # beta factor, MGL, alpha factor; shocks at a rate
   ├── shared crews         # limited repair crews, priorities, call-out crews,
   │                        #   a delay before they start, shifts
   ├── shared spares        # a shelf of spares; spares over bases and a
   │                        #   depot, or sent from base to base
   ├── load sharing         # survivors carry the load (AFT units)
   ├── functional dependency# what is of no use without another (FDEP): it
   │                        #   stops, fails or runs on (a supply's loads)
   ├── cascading            # a failure that others wear faster for, while it
   │                        #   lasts (a load taken over, a fan lost)
   └── maintenance groups   # members stopped together; the site's shutdowns

4. Maintenance & logistics  # what is done to the components
   ├── corrective           # repair or replace at failure
   ├── age / block          # replacement at an age, an interval, given times
   ├── calendar             # tasks on dates and rules; duty plans; shutdowns
   │                        #   and opportunities on real dates
   ├── inspection           # proof tests for hidden failures (failure finding),
   │                        #   tests that take time or miss
   ├── on-condition         # replace when a warning or a measured level is seen
   ├── opportunistic        # renew at a stop if old enough
   ├── restoration          # partial (Kijima), to an age, upgrades
   ├── spares               # stock for a lead time; repairable spares over
   │                        #   echelons (METRIC, VARI-METRIC) and the
   │                        #   modules in them; emergency orders
   └── crews                # how many, their priorities and costs, how soon
                            #   they start and when they work

5. Question asked
   ├── mission reliability  # R(t), MTTF, B-life, given a state
   ├── availability         # point, over an interval, long run; unavailability
   ├── frequency            # failure frequency, Vesely rate, MTBF, MUT/MDT,
   │                        #   expected events
   ├── safety               # PFDavg, PFH, spurious trips, SIL; sequence and
   │                        #   outcome frequencies
   ├── cost / value         # cost rate, cost over a window, NPV and its spread
   ├── capacity             # capacity distribution, production availability,
   │                        #   what is delivered against a demand that varies,
   │                        #   through a tank between two stages
   ├── importance           # Birnbaum, criticality, FV, RAW, RRW, DIM, joint, ...
   ├── allocation / optimisation # reliability, redundancy, availability,
   │                        #   intervals, spares stock, where each part is
   │                        #   repaired, policies
   ├── uncertainty          # from fitted parameters
   └── sensitivity          # levers, tornado, rates of change

6. Method (per cell)        # analysis_routes() says which, without running
   ├── exact                # closed forms, decision diagrams, Markov chains
   ├── numerical            # quadrature, integrals over tables of times,
   │                        #   renewal equations, to a stated accuracy, the
   │                        #   same every run
   ├── simulated            # Monte Carlo, seeded
   └── refused              # a NotImplementedError naming what to use instead,
                            #   or nothing to work on (routes.Refused)

7. Time
   ├── model time           # the models' own unit, from new, from a state
   │                        #   (ages, repairs going on), or the long run
   └── calendar             # dates, rules, duty plans and periods through
                            #   repyability.schedule
```

Changes from a first sketch of these axes, and why:

- **Single unit, event tree and safety function are system forms of their
  own.** Much of the package answers questions about one unit and its plan
  (the maintenance use cases), and `EventTree` and `SafetyFunction` are
  public model types with their own `analysis_routes()`, though both are
  built on fault trees and repairable diagrams.
- **Markov / state is a system form and a component.** `MarkovModel` is a
  whole system given as states and rates, `MarkovComponent` a node given
  so, and both are one chain; the chains for crews, standby, common cause
  and missions are internal methods.
- **"Conditioned" is a component behaviour.** Covariates, schedules, joint
  models and Bayesian fits change how a node's life is obtained, and are
  routed differently (exact, numerical or simulated) because of it.
- **Maintenance groups and shutdowns are a kind of dependence.** They tie
  components' renewals together, which is what makes the exact long-run
  methods refuse them.
- **Time has an origin as well as a clock.** From new, from a state and the
  long run are different questions with different routes.

## What exists

Every public class of `repyability` and `repyability.schedule` is named
in this section. The first table places the model classes on the axes;
the second groups the classes that are inputs, plans and results by the
question they serve.

### Models

| Class | System form | Component behaviour | Dependence | Maintenance & logistics | Questions | Time |
|---|---|---|---|---|---|---|
| `RBD` | block diagram (the base of the two below) | — | — | — | structure: path and cut sets, structure summary, core | — |
| `NonRepairableRBD` | block diagram, any architecture; nested; a life wherever a life is taken | non-repairable, standby, on demand (a probability), degrading, multi-state, conditioned | independent, common cause, load sharing | — | mission reliability, MTTF, B-life, given a state, capacity, importance, allocation, uncertainty, sensitivity | model time, from new or from ages |
| `RepairableRBD` | block diagram, any architecture; nested | repairable (perfect, minimal, imperfect), standby, on demand, degrading, multi-state, conditioned | independent, common cause, shared crews, shared spares, load sharing, maintenance groups, shutdowns | every kind in axis 4 | availability, frequency, cost and value, capacity, importance, allocation, intervals, spares, uncertainty, sensitivity, simulated histories | model time from new, a state or the long run; calendar through `CalendarContext` |
| `FaultTree` | fault tree: static, dynamic (over repaired events too), FDEP, level gates; Open-PSA import and export | non-repairable, repaired or tested events, probabilities, spares, degrading, multi-state | independent, common cause, functional dependency, shared crews | corrective, inspection | top event probability, unavailability, frequency, prime implicants, importance, uncertainty, sensitivity | model time |
| `EventTree` | event tree, headings as fault trees or probabilities; Open-PSA import and export | as `FaultTree` | shared events between headings | — | sequence and outcome frequencies, expected consequence, the frequency of N or more, importance, uncertainty, sensitivity | long run |
| `Network` | network: two-, K- and all-terminal, directed, capacities | non-repairable, repaired, tested, probabilities | independent | corrective, inspection | reliability, availability, frequency, capacity, importance, uncertainty, sensitivity | model time |
| `PhasedMission` | phased mission | non-repairable, standby, on demand (a probability or a life in demands, so many to a phase), repaired in phases | common cause, shocks | corrective (during phases) | mission and phase reliability, expected mission time, density, B-life, mean time to failure of the missions that fail, drivers, importance (structural too), sensitivity, tornado, how sure each is from the fits | model time |
| `Campaign` | campaign: legs (`Leg`) of repeated phased missions or operating periods, for a fleet's members | non-repairable, swapped from stock or repaired between missions | a shared stock of spares, a crew per member | spares (a kit, no resupply), repairs between missions | each leg's and the campaign's completion, expected missions completed, expected failures and part demands by leg, the state at each leg's end and handed from leg to leg, how sure they are from the fits | model time, from ages |
| `MissionProgramme` | programme: a phased mission that falls due again and again, shared by a fleet | non-repairable in the mission (standby, on demand, a life that changes by phase), replaced by a new unit on the ground; failures that do not show | shared crews, shared spares | corrective, tasks (`ProgrammeTask`) by hours, missions or the calendar, checks for hidden failures, spares (a stock reordered one for one, a lead time), crews | missions flown, completed, aborted and lost, the time members are fit, parts used by period, the spares to hold for a target | model time, from ages |
| `MarkovModel` | Markov / state: the whole system's states and the rates between them | multi-state, repairable by its own transitions | whatever the states say | corrective (its own transitions) | state probabilities and visits, availability, frequency, first failure, capacity, cost and present value, sensitivity, tornado | model time, from any state, and the long run |
| `SafetyFunction` | safety function (voted channels, 1oo2D, votes in series, votes of votes) | repairable, tested, detected and undetected failures | common cause (beta) | inspection (proof tests, staggered, imperfect), corrective | PFDavg, PFH, spurious trips, SIL, safe failure fraction, uncertainty, sensitivity | long run and over time |
| `NonRepairable` | single unit | non-repairable, renewed by replacement | — | corrective, age/block, calendar and opportunities, visits | cost rate, failures from an age, next replacement, opportunity policy, cost spread, NPV | model time and dates |
| `Repairable` | single unit | minimal or imperfect repair (power law) | — | overhaul, failure limit, overhaul-replace | cost rate, optimal policies | model time |
| `RepairOrReplace` | single unit in a fleet | repairable with a frailty (a joint frailty fit) | — | repair or replace at an age or count | fleet policy, a unit's decision | model time |
| `UnitPlan` | single unit (its one-node diagram) | as a `RepairableRBD` component | — | every kind in axis 4 but crews and spares | NPV, cash flows, cost, intervals, plan against actual, by period | model time and calendar |
| `StandbyModel` | block (one node) | standby: cold, warm, hot; switching and starting that can fail | dependent within the group | — | node reliability, MTTF | model time |
| `RepeatedStandbyNode` | block (one node) | cold standby of identical copies | dependent within the group | — | node reliability, MTTF | model time |
| `RepeatedNode` | block (one node) | copies in series or parallel | independent | — | node reliability | model time |
| `LoadSharingModel` | block (one node) | load sharing of AFT units | load sharing | — | node reliability, MTTF | model time |
| `DegradingNode` | block (one node) | degrading through stages, a capacity in each | — | — | node reliability, stage probabilities, capacity | model time |
| `MarkovComponent` | block (one node); Markov / state | multi-state, repairable by its own transitions | independent | corrective (its own transitions) | reliability, availability, frequency, capacity | model time |
| `RegressionNode` | block (one node) | conditioned: covariates | — | — | node reliability | model time |
| `JointNode` | block (one node) | conditioned: a joint model's unit given its readings | — | — | node reliability | model time from the unit's age |
| `PosteriorPredictive` | block (one node) | conditioned: a Bayesian fit's predictive | — | — | node reliability | model time |
| `PerfectReliability`, `PerfectUnreliability` | block (one node): a junction or a failed branch | never fails, always failed | — | — | — | — |
| `FunctionalDependency` | a `NonRepairableRBD` or a `RepairableRBD` (`dependencies=`), and a mission of the first | — | functional dependency: what a component needs (all, or some, of its triggers) in series with it wherever it is drawn; in a repairable diagram it stops, fails or runs on while it is without | — | every question of the diagram | — |
| `Cascade` | a `RepairableRBD` (`dependencies=`) | the lives of the components named run a factor times as fast while a trigger is out | cascading: a load taken over, a shared environment | — | every question of the diagram | — |
| `CCFGroup`, `BetaFactor`, `MGL`, `AlphaFactor`, `Shocks` | any diagram, tree or mission | — | common cause: a split of the failure rate or probability, or shocks at a rate | — | every question of the diagram | — |
| `ComponentOption` | block diagram | a candidate component | — | — | redundancy allocation | — |
| `SafetyChannel` | safety function | one channel's rates, repair and proof test | — | inspection | — | — |
| `Timeline`, `Timelines` | single unit or system | up/down histories | — | — | availability and counts of a history | model time |

The functions place the same way: `stress_strength` and
`stress_strength_over_time` are interference reliability of one part;
`shock_nodes` writes shocks into a diagram; `minimal_repair_time_to_nth_failure`
is a single unit under minimal repair; `run_to_failure`,
`scheduled_replacement`, `failure_finding`, `failure_finding_window`,
`on_condition` and their optimisers are RCM's per-failure-mode decisions;
`optimal_layered_visits`, `layered_cost_rate`, `operating_schedule_value`
and `best_switch_time` are single-unit plans; `total_cost_by_window` adds
up independent parts' costs by window; `sil_band` is a safety
function's SIL, and `architectural_sil` the highest its architecture
allows; and `repyability.schedule`'s `work_by_period`,
`events_by_period`, `failures_by_period`, `shutdown_spec` and `task_value`
are the calendar side.

### Inputs, plans and results, by question

| Question or role | Classes |
|---|---|
| A diagram's settings | `NodeState` (a node's state now), `PlanEvent` (a thing that has happened to one, for a plan's value now), `MissionPhase`, `BlockSetting` (a mission drawn as one diagram) |
| A unit's maintenance plan (UC-63) | `AgePolicy`, `BlockPolicy`, `ConditionPolicy`, `CalendarReplacement`, `AtShutdown`, `OnRule`, `Inspection`, `ImperfectRepair`, `Restoration`, `Upgrade`, `Prices` |
| Opportunities and shutdowns | `Opportunity`, `Opportunities`, `OpportunityPrice`, `OpportunityPrices`, `ShutdownRoute` (0.19's `Calendar`, `Shutdown`, `Shutdowns` went in 0.21) |
| A single part's policies and decisions | `MaintenancePolicy`, `FailureLimitPolicy`, `OverhaulReplacePolicy`, `RepairOrReplacePolicy`, `UnitDecision`, `CalendarPolicy`, `ShutdownPolicy`, `ReplacementRule`, `RuleCost`, `PlannedReplacement`, `NextReplacement`, `ReplacementChoice`, `NextReplacementOnDates`, `DatedReplacement`, `DatedChoice`, `ReplacementComparison`, `OptionValue`, `SkipValue`, `DelayEffect`, `SlackEffect`, `AgeReplacementValue` |
| A single part's failures and costs over a window, a fleet's counts and several parts' total | `InspectionRounds` (when a part is inspected for a warning), `FailureForecast`, `RenewalForecast`, `CostDistribution`, `WindowCosts`, `CountDistribution`, `WindowCounts`, `TotalCostDistribution`, `TotalWindowCosts` |
| RCM per failure mode, visits, operating schedules | `RunToFailure`, `ScheduledReplacement`, `FailureFinding`, `FailureFindingWindow`, `OnCondition`, `LayeredVisits`, `RatioChoice`, `ScheduleValue`, `SwitchTime`, `SlowSolverWarning` (a warning a policy's solver gives) |
| How each analysis is worked out | `AnalysisRoute`, `AnalysisRoutes` |
| Structure | `StructureSummary`, `CoreStructure`, `RankedCutSet`, `PrimeImplicant`, `ConditionalProbabilities` |
| Availability and outages | `AvailabilityResult`, `AvailabilityKinds`, `ItemAvailability` and `UpAndDownTimes` (inherent, achieved and operational), `ExpectedEvents`, `EventsByWindow`, `FirstFailureBounds`, `MaintenanceEffect`, `NodeActionRates`, `ReplacementCycle`, `CrewJob`, `CrewStates` |
| Simulation and its control | `ConfidenceInterval`, `ControlVariate`, `ConditionalRun`, `SimulationSamples`, `SimulationChunk`, `TimelineSimulation`, `Criticalities`, `UpDownImportance`, `FailureCriticalityIndex`, `RestorationCriticalityIndex` |
| Cost and value | `CostResult`, `ExpectedCost`, `CostByWindow`, `ExpectedNPV`, `NPVDistribution`, `NPVComparison`, `NPVUncertainty`, `PlanVsActual`, `ValueNow` and its `ValueChange`s, `NextActions` and its `ActionValue`s (what a component's next planned replacement is worth), `SimulatedSwitchTime`, `DowntimeDesign`, `DowntimeRiskResult`, `AvailabilityContract`, `ValueSchedule` |
| Capacity | `CapacityDistribution`, `DemandSchedule`, `Delivery` |
| Markov models | `ExpectedVisits`, `MarkovCost` |
| Phased missions | `MissionSummary`, `MissionPhaseSummary`, `MissionDrivers` |
| Campaigns | `CampaignState`, `CampaignCompletion`, `CampaignMissions`, `CampaignFailures`, `CampaignStates` |
| Mission programmes | `ProgrammeTask`, `ProgrammeSpares`, `ProgrammeResult`, `ProgrammeStock` |
| Safety | `PFDBreakdown`, `SafetyFunctionResult`, `SILBand`, `ArchitecturalConstraints`, `SimplifiedSafetyFormulas`, `SequenceProbabilities`, `SequenceFrequencies`, `OutcomeFrequencies`, `ExpectedConsequence`, `ExceedanceFrequencies` |
| Importance and sensitivity | `ImportanceTable`, `RateBreakdown`, `Lever`, `ModelParameters`, `TornadoResult`, `TornadoRow` |
| Allocation and optimisation | `RedundancyAllocation`, `ReliabilityRedundancyAllocation`, `TotalCostAllocation`, `ReliabilityAllocation`, `AvailabilityAllocation`, `MaintenancePlan`, `PlanRobustness` |
| Uncertainty | `UncertaintyResult`, `UncertaintyImportance` |
| Spares | `SparesDemand`, `SparesStock`, `SimulatedSparesStock`, `SparesAllocation`, `RepairLevels` |
| Stress-strength | `StressStrengthResult`, `StressStrengthCurve` |
| Calendar: the frame and duty plans (`repyability.schedule`) | `CalendarContext`, `DutyPlan`, `Continuous`, `Shifts`, `Roster`, `Runs`, `Rate`, `UsageForecast`, `Stretch`, `DutySchedule`, `Readings`, `Crossing`, `Usage`, `UsageDue`, `PeriodUsage` |
| Calendar: rules and tasks | `Recurrence`, `RecurrenceNotes`, `Season`, `Task`, `TaskDue`, `LongRunValue` |
| Calendar: what a task does, and its value | `Replaces`, `Finds`, `Inspects`, `Services`, `Condition`, `HazardRatio`, `TaskValue` |
| Calendar: by period | `WorkByPeriod`, `EventsByPeriod`, `FailuresByPeriod` |
| Calendar: packages and a strategy of several on one asset | `Package`, `PackageTask`, `Strategy`, `StrategyVisits`, `Stop`, `Visit`, `StrategyTotals`, `PackageSummary`, `StrategyByPeriod`, `Change`, `Alignment`, `PairAlignment`, `TaskChoice`, `BestPackages` |

The use cases these answer, with who asks and how each is solved, are in
[`repyability/maintenance/README.md`](repyability/maintenance/README.md)
(model time) and
[`repyability/schedule/README.md`](repyability/schedule/README.md) (the
calendar). Which analysis each model type has, and how each family of
analyses is worked out by kind of node, are the README's capability
matrices.

## How it is worked out

For each model type with `analysis_routes()`, every analysis on every
diagram of the test catalogue (`repyability/tests/catalogue.py`, and the
networks and missions `test_analysis_routes.py` checks) is a cell: worked
out exactly, numerically or by simulation, or refused. A refusal is a gap
when the method raises `NotImplementedError` (the analysis is not worked
out for that diagram), and not one when it raises `routes.Refused` (the
diagram has nothing the analysis works on: nothing priced, no
capacities). The catalogue holds a diagram of every kind of node, spec
key, policy and option (`test_the_catalogue_has_every_kind`), so the
counts weigh kinds, not how often they are used.

<!-- atlas:start -->

| Model type | Diagrams | Analyses | Cells | Exact | Numerical | Simulated | Refused: not worked out | Refused: nothing to work on |
|---|---|---|---|---|---|---|---|---|
| `NonRepairableRBD` | 37 | 59 | 2183 | 836 | 680 | 277 | 199 | 191 |
| `RepairableRBD` | 166 | 93 | 15438 | 2123 | 5069 | 2582 | 3295 | 2369 |
| `FaultTree` | 30 | 39 | 1170 | 272 | 254 | 71 | 409 | 164 |
| `Network` | 20 | 51 | 1020 | 297 | 243 | 82 | 132 | 266 |
| `PhasedMission` | 19 | 33 | 627 | 280 | 79 | 114 | 154 | 0 |
| `SafetyFunction` | 11 | 10 | 110 | 35 | 70 | 0 | 5 | 0 |
| `EventTree` | 10 | 18 | 180 | 124 | 10 | 22 | 0 | 24 |
| `MarkovModel` | 5 | 26 | 130 | 109 | 0 | 0 | 0 | 21 |
| **All** | 298 | 329 | 20858 | 4076 | 6405 | 3148 | 4194 | 3035 |

Why the cells refused as not worked out are refused, by the first clause of the method's own message (`…` stands for a name, a list or a method), with the number of cells:

<details><summary><code>NonRepairableRBD</code>: 199 cells</summary>

| Cells | Reason |
|---|---|
| 92 | The diagram is too meshed to work out exactly |
| 79 | This StandbyModel has no exact or numerical reliability |
| 12 | Condition-based evaluation does not take common-cause group …, which splits a probability of failing |
| 9 | The exact MTTF does not account for common-cause groups that split a failure probability |
| 3 | The simulated lifetimes leave out common-cause groups that split a failure probability, so they do not estimate this diagram's unreliability |
| 2 | No importance measure can be worked out here |
| 1 | Estimating a small unreliability needs every node's lifetime drawn from uniforms |
| 1 | This StandbyModel has no exact or numerical mean life |

</details>

<details><summary><code>RepairableRBD</code>: 3295 cells</summary>

| Cells | Reason |
|---|---|
| 272 | This diagram has shutdowns, which … does not take in yet |
| 245 | Component … draws on a shelf of spares, whose waits for a spare the exact methods do not take |
| 218 | Component … is repaired imperfectly, so a repair does not renew it |
| 148 | Common-cause group … |
| 133 | Component … runs on a duty plan that changes over time on the diagram's clock, so it has no reliability or mean life of its own |
| 133 | With n repair crew for n components, a component can wait for a crew, and the exact long-run values come from a Markov chain of the components' states and the repair queue |
| 119 | The diagram is too meshed to work out exactly |
| 98 | Component … is restored only partly by its preventive maintenance, and its tasks fall on the calendar, whenever it was last put right |
| 97 | Component … is replaced on a calendar policy, at times that depend on when each unit was put in, so its long-run values and its availability over time have no exact value here |
| 91 | Component … runs on a covariate schedule on the diagram's clock, so it has no reliability or mean life of its own |
| 75 | Shutdown … is at given times, which end, so the diagram has no long run with it |
| 74 | Component … has hidden failures |
| 57 | Component … is a standby group, whose units' failures depend on each other |
| 55 | Component … is repaired imperfectly, so its replacements are not a renewal process of lives as new |
| 51 | Component … is repaired imperfectly, and it is replaced at its failure n since it was renewed |
| 50 | Component … is upgraded at a time, from which its units have another life, which its replacements are not counted across yet |
| 49 | Component … is renewed early at the stops of its maintenance group …, which depend on the other members, so its long-run values and its availability over time have no exact value here |
| 49 | Component … is restored only partly by its preventive maintenance, and its repairs do not renew it either |
| 45 | Component … |
| 42 | With n repair crew for n components, a component can wait for a crew, so the components no longer fail and recover independently, which the spares' demand assumes |
| 40 | The repair cost of component … is charged at events the simulated histories do not record |
| 38 | Component … is called on at set times on the diagram's clock, so it has no reliability, mean life or long run of its own |
| 38 | Component … is called on by a demand plan that changes over time on the diagram's clock, so it has no reliability or mean life of its own |
| 38 | Component … runs on a covariate path on the diagram's clock, so it has no reliability or mean life of its own |
| 38 | Component … wears out and is called on at set times on the diagram's clock, so it has no reliability, mean life or long run of its own |
| 38 | Component … wears out and is called on by a demand plan that changes over time on the diagram's clock, so it has no reliability, mean life or long run of its own |
| 34 | Component … is repaired imperfectly, and the age a Kijima II repair leaves it does not follow from the time it has run |
| 34 | With n repair crew for n components, a component can wait for a crew, so the components no longer fail and recover independently, which the allocations of availability targets assume |
| 32 | Component … is replaced at the times of a plan, which ends, so the diagram has no long run with it |
| 31 | Component … is a block of identical units, whose exact long-run values come from a Markov chain of its units, which needs their lives and repair times exponential, or from its cycle |
| 29 | … takes each part waited for as a system down, at the diagram's downtime_cost_rate, and this diagram can do without some of its parts |
| 28 | Component … is restored only partly by its preventive maintenance, and its tasks are done at a shutdown |
| 28 | This StandbyModel has no exact or numerical mean life |
| 27 | Component … is upgraded at n, so the diagram has no long run with it |
| 25 | Component … is upgraded at n, counted from n, which the rest from today is not valued with yet |
| 24 | Component … is a standby group |
| 24 | Component … may have to wait for a repair crew |
| 24 | This StandbyModel has no exact or numerical reliability |
| 22 | The preventive cost of component … is charged at events the simulated histories do not record |
| 21 | Component … is on a duty plan that changes over time, counted from n, which the rest from today is not valued with yet |
| 20 | Component … is a nested RBD |
| 20 | Component … is repaired imperfectly |
| 20 | The exact values, beside tests or planned replacements, do not cover an upgrade, which component … has |
| 19 | Component … is replaced, or inspected, on a calendar |
| 18 | The exact values do not cover imperfect repair, which component … has |
| 18 | With n repair crew for n components, a component can wait for a crew, so the components no longer fail and recover independently, which the spares counts assume |
| 18 | With n repair crew for n components, a component can wait for a crew, so the components no longer fail and recover independently, which the stock levels assume |
| 17 | Component … is a block of identical units, whose values over time come from a Markov chain of its units, which needs their lives and repair times exponential, or from its cycle's renewal equation |
| 17 | Component … is repaired imperfectly, and its fitted model's repairs are followed only by the simulation, failure by failure |
| 16 | Component … is in a common-cause group, whose values from a current state are not worked out |
| 16 | Component … is tied to others by dependencies, whose states decide when it can fail |
| 16 | This diagram has shutdowns, which stepping a simulation event by event does not take in yet |
| 13 | Component … has planned replacements that take no time, which leave no mark in its log |
| 13 | Component … is restored only partly by its maintenance |
| 13 | Shutdown … renews components opportunistically, each one only if it is old enough then, which ties its renewals to its age at each shut |
| 12 | Component … is in common-cause group …, whose shocks fail it too, at a rate of their own, so its own life does not give its failures |
| 12 | Maintenance group … has a set-up cost, charged at each of its stops, which a history of its components' events does not tell apart |
| 12 | The exact values, beside tests or planned replacements, do not cover maintenance groups, which stop their members together |
| 11 | Component … is a standby pair whose lives or repairs are not exponential |
| 11 | With n repair crew for n components and their copies, a component can wait for a crew, and the exact long-run values come from a Markov chain of the components' states and the repair queue |
| 10 | Component … is replaced on a calendar policy, at times that depend on when each unit was put in |
| 10 | Component … is replaced on condition, at inspections on a calendar that do not renew it |
| 10 | Component … is restored only partly by its preventive maintenance, and its tasks fall on the calendar, whenever it was last put right, with which its replacements are not counted |
| 10 | Node … is a sub-system, whose parts' levels are not weighed yet |
| 10 | Node … take their capacity from their models, which the simulation does not follow |
| 10 | The exact values, beside tests or planned replacements, do not cover maintenance that restores a unit partly, which component … has |
| 10 | The inspection cost of component … is charged at events the simulated histories do not record |
| 9 | Component … is a block of identical units, whose units' failures depend on each other |
| 9 | Component … is a load-sharing group, whose units' failures depend on each other |
| 9 | Component … is in the common-cause group …, whose states decide when it can fail |
| 8 | A maintenance group's set-up cost is charged at events the simulated histories do not record |
| 8 | The first failure |
| 8 | The life of component … may never end, or has no mean, so its demand has no long run |
| 8 | The replace cost of component … is charged at events the simulated histories do not record |
| 6 | Component … has tests that take time, and its achieved availability, with those tests but each failure found as it happens, is not worked out |
| 6 | The exact values, beside tests or planned replacements, do not cover imperfect repair, which component … has |
| 6 | The exact values, beside tests or planned replacements, do not cover repairs that wait for a crew |
| 5 | A shard carries the system as JSON, and this one cannot be saved |
| 5 | Antithetic and common random numbers need every component's draws to be replayable |
| 5 | Component … is renewed early at the stops of its maintenance group, which depend on the other members |
| 5 | Component … is replaced at the times of a plan, not on a period, which its replacements are not counted for exactly yet |
| 5 | Component … is restored only partly by its preventive maintenance, and its repairs do not renew it either, with which its replacements are not counted |
| 5 | Component … is restored only partly by its preventive maintenance, and its tasks take a time that varies, with which its replacements are not counted |
| 5 | The stock over echelons takes a base's availability from the diagram at each part's chance of a hole |
| 4 | Component … is a load-sharing group |
| 4 | Component … is repaired but not renewed, in repairs that take time |
| 4 | The call-out crew's fee and rate are charged when it is called and while it is engaged, which the simulated histories do not record |
| 4 | The exact values, beside tests or planned replacements, do not cover replacement on condition, which component … has |
| 4 | The replacement cost of component … is charged at every so many of its tasks, which the histories do not count |
| 4 | The runs of this plan cannot be matched with the other plan's |
| 3 | Component … is a MarkovComponent |
| 3 | Component … is a block of identical units |
| 3 | Component … is called on at set times, or on a plan that changes |
| 3 | Component … is replaced at the times of a plan, counted from n, which the rest from today is not valued with yet |
| 3 | Component … is replaced on condition by its measured degradation level, which its log does not give |
| 3 | Components … of maintenance group … are replaced on a clock, so their replacements can fall at the same instants and share a set-up, which the exact cost rate does not count |
| 3 | With n repair crew a copy is one more job that can wait for a crew, so each design is worked out from the crews' Markov chain, which does not take copies beside components whose lives depend on others |
| 3 | With n repair crew a copy is one more job that can wait for a crew, so each design is worked out from the crews' Markov chain, which does not take the crews' delay before they start |
| 2 | A structure that is not a series does not follow a life with a share of units dead on arrival, as component … has |
| 2 | Component draws on a shelf of spares, whose waits for a spare the exact methods do not take |
| 2 | Component n may have to wait for a repair crew |
| 2 | Component … degrades through stages, and its log does not say which it is in |
| 2 | Component … has a repair_delay before it asks for one of the limited repair crews, which stepping a simulation event by event does not draw apart from the repair |
| 2 | Component … is replaced on a calendar policy, whose state its log does not give |
| 2 | Component … is replaced on condition, by what each of its inspections finds, which a history of events does not follow |
| 2 | Its Markov chain has more than the n states it is solved for |
| 2 | No importance measure can be worked out here |
| 2 | The achieved availability is this diagram's with nothing to wait for, which is not worked out |
| 2 | The exact values cover a common-cause group that splits its members' failure rate only of members with exponential lives, which that of member … is not |
| 2 | The exact values do not cover a delay before a repair asks for one of the limited crews, which component … has |
| 2 | The exact values do not cover a nested diagram beside repair crews that jobs wait for, which its components' repairs, drawn into the diagram, would wait for too |
| 2 | The exact values do not cover a nested diagram with repair crews, which tie its components together |
| 2 | The exact values, beside a group of units that wear, do not cover a delay before a repair crew comes |
| 2 | The exact values, beside tests or planned replacements, do not cover replacement by a policy, which component … has |
| 2 | The first failure of components … |
| 1 | Component … is renewed at several shutdowns, whose renewals the long-run methods do not follow |
| 1 | No node has a capacity |
| 1 | With n repair crew a copy is one more job that can wait for a crew, so each design is worked out from the crews' Markov chain, which does not take a Markov component, which takes no crew and has a chain of its own |
| 1 | With n repair crew a copy is one more job that can wait for a crew, so each design is worked out from the crews' Markov chain, which does not take copies of the diagram's common-cause groups' members, which would join their groups |
| 1 | With n repair crew for n components, a component can wait for a crew, so the components no longer fail and recover independently, which the exact long-run values the intervals are chosen by assume |

</details>

<details><summary><code>FaultTree</code>: 409 cells</summary>

| Cells | Reason |
|---|---|
| 152 | … needs a time to the top event, which a tree of repaired events does not have |
| 94 | … is not available for a tree with dynamic gates yet |
| 21 | … assumes a coherent tree, where an event occurring can only make the top event more likely |
| 20 | … is not available for a tree of repaired events yet |
| 20 | … is not available for a tree with level gates |
| 18 | … is not available for a tree of repaired events |
| 18 | … needs a time to the top event, which a tree with NOT gates does not have |
| 10 | The tree's dynamic gates cannot all be integrated |
| 10 | With n repair crew for n repaired events, an event can wait for a crew, so the events no longer fail and are repaired independently, which … assumes |
| 8 | The dynamic gates under … are over repaired events, and the exact values come from a Markov chain of the events' states |
| 8 | … is not available for a tree with dynamic gates over repaired events |
| 6 | … needs minimal cut or path sets, which a tree with NOT gates does not have |
| 5 | No importance measure can be worked out here |
| 5 | … goes through a block diagram, or plays events, that are each up or down, and level gates tell several levels of a component apart |
| 4 | … is not available for a tree with NOT gates |
| 2 | The exact mean time to the top event does not account for common-cause groups that split a failure probability |
| 2 | … is not available for a tree with NOT gates yet |
| 2 | … works through the tree's block diagram, which cannot hold a NOT gate |
| 1 | Event … are lives that are not repaired, so the tree has no long run |
| 1 | Event … is a Markov component, restored by its own transitions, which the tree does not follow under a dynamic gate |
| 1 | The tests of event … take time, which the simulation of the tree does not take |
| 1 | … simulates each event on its own, without the common-cause groups |

</details>

<details><summary><code>Network</code>: 132 cells</summary>

| Cells | Reason |
|---|---|
| 120 | … needs a time at which the terminals part for good, which a network of repaired elements does not have |
| 6 | Element … are probabilities or lives that are not repaired, and the simulation and the first loss follow repaired elements |
| 5 | Element … are lives that are not repaired, so the network has no long run |
| 1 | Node … take their capacity from their models, which the simulation does not follow |

</details>

<details><summary><code>PhasedMission</code>: 154 cells</summary>

| Cells | Reason |
|---|---|
| 21 | The importance measures of a mission with blocks on standby are worked out from its Markov chain, as its reliability is |
| 18 | The ranges over the lives' uncertainty of a mission with blocks on standby are worked out from each draw's Markov chain, as its reliability is |
| 15 | Blocks on standby start when the phase needs them, which depends on the other blocks' failures |
| 7 | The importance measures of a mission with blocks on standby and blocks repaired during its phases are worked out from its Markov chain, as its reliability is |
| 7 | The importance measures of a mission with blocks repaired during its phases are worked out from its Markov chain, as its reliability is |
| 6 | The ranges over the lives' uncertainty of a mission with blocks on standby and blocks repaired during its phases are worked out from each draw's Markov chain, as its reliability is |
| 6 | The ranges over the lives' uncertainty of a mission with blocks repaired during its phases are worked out from each draw's Markov chain, as its reliability is |
| 5 | A mission with blocks on standby has its Barlow-Proschan importance not worked out |
| 5 | A mission with blocks on standby has its Fussell-Vesely importance not worked out |
| 5 | Blocks on standby start when the phase needs them, and repaired ones come back while the mission runs, which depends on when they and the other blocks failed |
| 5 | Blocks repaired during the phases come back while the mission runs, which depends on when they and the other blocks failed |
| 5 | No importance measure can be worked out here |
| 5 | The structural importance of a mission with blocks on standby is not worked out |
| 3 | A mission with blocks on standby and blocks repaired during its phases has its Barlow-Proschan importance not worked out |
| 3 | A mission with blocks on standby and blocks repaired during its phases has its Fussell-Vesely importance not worked out |
| 3 | A mission with blocks repaired during its phases has its Barlow-Proschan importance not worked out |
| 3 | A mission with blocks repaired during its phases has its Fussell-Vesely importance not worked out |
| 3 | The B-life of a mission with blocks on standby is worked out from its Markov chain, as its reliability over time is |
| 3 | The density of a mission with blocks on standby is worked out from its Markov chain, as its reliability over time is |
| 3 | The mean time to failure of a mission with blocks on standby is worked out from its Markov chain, as its reliability over time is |
| 3 | The parameter sensitivities of a mission with blocks on standby are worked out from its Markov chain, as its reliability is |
| 3 | The structural importance of a mission with blocks on standby and blocks repaired during its phases is not worked out |
| 3 | The structural importance of a mission with blocks repaired during its phases is not worked out |
| 3 | The tornado values of a mission with blocks on standby are worked out from its Markov chain, as its reliability is |
| 1 | The B-life of a mission with blocks on standby and blocks repaired during its phases is worked out from its Markov chain, as its reliability over time is |
| 1 | The B-life of a mission with blocks repaired during its phases is worked out from its Markov chain, as its reliability over time is |
| 1 | The Barlow-Proschan importance shares out the mission's failures as time passes, and phase … has no duration, so the demands on its blocks all come at one instant |
| 1 | The density of a mission with blocks on standby and blocks repaired during its phases is worked out from its Markov chain, as its reliability over time is |
| 1 | The density of a mission with blocks repaired during its phases is worked out from its Markov chain, as its reliability over time is |
| 1 | The mean time to failure of a mission with blocks on standby and blocks repaired during its phases is worked out from its Markov chain, as its reliability over time is |
| 1 | The mean time to failure of a mission with blocks repaired during its phases is worked out from its Markov chain, as its reliability over time is |
| 1 | The parameter sensitivities of a mission with blocks on standby and blocks repaired during its phases are worked out from its Markov chain, as its reliability is |
| 1 | The parameter sensitivities of a mission with blocks repaired during its phases are worked out from its Markov chain, as its reliability is |
| 1 | The tornado values of a mission with blocks on standby and blocks repaired during its phases are worked out from its Markov chain, as its reliability is |
| 1 | The tornado values of a mission with blocks repaired during its phases are worked out from its Markov chain, as its reliability is |

</details>

<details><summary><code>SafetyFunction</code>: 5 cells</summary>

| Cells | Reason |
|---|---|
| 1 | IEC n Annex B gives no simplified formula for a 2oo4 vote |
| 1 | The simplified formulas are for one vote of channels, and this function votes on votes |
| 1 | The simplified formulas are for one vote, and this function has several in series |
| 1 | The simplified formulas take constant failure rates, and the undetected failures' life has none |
| 1 | The simplified formulas take the channels alike |

</details>

<!-- atlas:end -->

## Gaps

What the code itself says is missing, from the refusals above and from
the axes' values no class models. Some refusals are not gaps but
questions with no answer (a repaired system has no time to its first
failure for good; given times end, so there is no long run); those are
left out here.

### Cells that exist but are not worked out

- **Imperfect repair is worked out in part.** Kijima I (minimal repair
  included) over time from new and, replaced at its failures or at an age, in
  the long run; Kijima II in the long run. Kijima I over time where it is
  replaced, Kijima II over time or replaced at an age, both with tests or from
  a state, and fitted G1, ARA and ARI processes are simulated only, as are the
  spares they use.
- **Partial restoration is worked out in part.** Tasks by age
  (`"policy": "age"`) that restore partly a unit which a failure renews are
  numerical from new and in the long run, as its age after each is known. On
  the calendar or on condition, with imperfect repair too or from a state,
  Kijima restorations and `restore_to` are simulated only.
- **Many components of lives or repairs that are not exponential that share
  repair crews, or are tied together** (dependencies, cascades, shocks). How
  far each life and repair has gone is followed beside the chain's states, so
  four different ones, or some seven alike, are the most in the long run, and
  fewer over time; beyond that the values refuse, as do the spares counts
  with crews of any such. (In the long run, lives of any shape where every
  repair is at one exponential rate, first come, first served, need no
  following.) Crews beside maintenance, tests, imperfect repair or a delay of a
  component's own before it asks for one (`repair_delay`) are simulated.
- **Standby, load sharing and blocks of identical units that are not
  exponential in a repairable diagram** (but cold and warm pairs, which
  are numerical): their values over time and in the long run come from a
  Markov chain of exponential units. In a non-repairable diagram, more than
  five spares that differ behind four or more units operating (or behind
  three, where a life has a guaranteed period, a step or an end, or is all
  but fixed; or fewer, where many have guaranteed periods), and load
  sharing of different units of which more than five can be lost, have no
  exact or numerical reliability.
- **Common-cause groups** whose members are not exponential (repairable),
  have scheduled maintenance, or are asked for values from a current
  state; and the exact MTTF of a group that splits a probability of
  failing. Groups of more members than published parameters cover (16, for
  an `MGL` or `AlphaFactor` model), or more than ten that shocks fail.
- **Scheduled maintenance, inspections and maintenance groups in the
  first failure's chain**, which follows the lives and repairs of units
  that are run to failure.
- **A life on the diagram's clock** (a covariate schedule, a duty plan or
  demand plan that changes over time, demands at set times beside a wear-out
  life): no long run, mean life or importance.
- **Calendar policies, opportunistic renewal at shutdowns and a shelf of
  spares**: their long-run values and values over time are simulated only.
- **Shutdowns** are not taken in by the importance measures, allocations,
  interval optimisers, capacity over time, spares and uncertainty methods.
- **Upgrades**: replacements are not counted across an upgrade; the long
  run is the diagram after it.
- **Spares over echelons** do not weigh a sub-system's parts, and a part
  with modules takes no emergency orders and is not sent between bases. The
  levels of repair are weighed with neither, nor with a price on downtime
  where a system can do without a part.
- **Simulated costs** charged at events the histories do not record
  (standby units' failures, planned replacements in no time, a call-out
  crew's fee) refuse in the cost methods that read histories.
- **Fault trees with dynamic gates** give the top event probability over
  time only: no importance, sensitivity, uncertainty, MTTF or B-life, and
  dynamic gates that share events with the rest of the tree are not
  integrated exactly. **Over repaired events, or with too few repair
  crews**, they give the values over time and in the long run, exactly for
  constant rates and simulated otherwise, but no importance or sensitivity,
  and take no common-cause groups.
- **Fault trees with level gates** take no dynamic gates, common-cause
  groups, repair crews, tests or uncertain numbers beside them, and are no
  heading of an event tree.
- **Fault trees of repaired events, and networks of repaired elements**,
  have no parameter sensitivity, tornado or reliability uncertainty yet
  (convert to a `RepairableRBD`); a tree with NOT gates has no frequency.
- **Phased missions with standby or repaired blocks** have no
  Fussell-Vesely or Barlow-Proschan importance, and their importance,
  sensitivity and ranges over uncertain lives need a Markov chain of
  exponential blocks. **A campaign** has such ranges only of what is exact
  for it, and no importance or sensitivity, and **a programme** none of the
  three.
- **Diagrams too meshed for a decision diagram** (`bdd.STEP_LIMIT`) are
  simulated only.
- **Large common-cause groups**: one whose sets of members each have a cause
  takes up to 16 members, and a `Shocks` process up to ten. Several large ones
  that meet in one part of a structure are refused where counting the members
  struck would keep more than eight million values.
- **On the calendar:** the value for ever of a service whose failures are
  simulated, and a system's discounted ranges where a cost falls at no
  event the runs count (a call-out crew's fee, a set-up, a calendar
  policy's prices).

### Kinds no class models

- **A system given whole as a semi-Markov model** (`MarkovModel` takes
  constant rates; a time of any other shape is split into stages by hand).
- **Cascading failures without repair**, in a `NonRepairableRBD`, a fault tree
  or a mission (a `RepairableRBD`'s first failure answers for a diagram, its
  repairs far longer than the mission), and in a network, whose flows would
  say what each line then carries.
- **Multi-state components with degraded performance in a network**
  (a link carries all of its capacity or none).
- **Human reliability and software reliability** as node kinds (a fitted
  model can stand in; neither has its own node).

### Benchmark gaps

What users of the standards (IEC 61078, 61025, 61165, 62551, 61508/61511,
60300-3-11, ISO 14224/IEC 61703, SAE JA1011, MIL-HDBK-338) and of the
commercial system-reliability tools would look for and not find, checked
against the code on 30 Nov 2026. The tools' feature lists are from their
published descriptions as known then, not re-checked against current
vendor pages. "Wanted" is how often such users would ask; size is small
(days), medium (a use case or two) or large (a new engine or module). The
recommendations are proposals: the maintainer decides build or drop.

| Gap | Where it is expected | Wanted | Size | Recommendation |
|---|---|---|---|---|
| Phased missions. Built: repair during a mission that has a block on standby (UC-150), how sure each value is from the fits (UC-151), the density, B-life, mean time to failure of the missions that fail, structural importance and `tornado` (UC-80), repair between missions (UC-83), a maintenance stop inside a mission as a campaign's legs of one mission each (the campaigns guide's recipe), the expected missions completed (UC-86), and blocks used by how many times a phase calls on them | BlockSim phase diagrams; RWB phases; MIL-HDBK-338 mission profiles | high | medium | **Built** |
| Campaigns (#628's later list): resupply and stock at several places, kit targets, k of the members needed, robbing parts between members, clocks other than operating time (landings, starts), phases on repairable diagrams, covariates or a life that change by leg | BlockSim phase diagrams; MIL-HDBK-338 mission profiles | low to medium | medium each | **Drop** for 1.0 (struck): each is a use case of its own, none asked for; a campaign started from a leg's `hand_off` state covers a change of covariates or kit between legs (the ages rescaled where the covariates rescale time, as the refusal says) |
| A fleet on a programme of missions. Built: the parts used by period when every mission is flown, the missions flown and completed with the turnaround, repairs, tasks, checks, crews and spares on order, and the spares to hold for a target (UC-152 to UC-155). Not built: taking parts from one grounded member for another, a mission put off or flown again, several kinds of mission, supply times that vary, how sure each value is from the fits | Sortie generation models (the US Air Force's LCOM) | medium | large | **Built** |
| Event trees: uncertainty, sensitivity, tornado, `compare`, the importance measures and consequences (the risk total, F-N data as numbers) | SAPHIRE; RWB event trees; IEC 61511-3 (LOPA) | medium | small to medium | **Built**, on the fault tree's machinery |
| Availability by its named kinds: inherent, achieved, operational, with the delay before a repair starts (logistic, administrative) as its own input | ISO 14224, IEC 61703, MIL-HDBK-338; every tool's results page | high | small | **Built**: `RepairableRBD.availability_kinds` and a component's `"repair_delay"` (UC-130, UC-131) |
| A plan part way through: what it is worth now, and what each failure, repair and planned replacement did to that | The regular review of a plan that was signed off at a net present value | medium | medium | **Built**: `RepairableRBD.value_now` (UC-132), with no simulation, for units repaired as new and replaced at an age or on dates. Refused: hidden failures, standby groups, nested diagrams, Markov components, imperfect repair, replacement on condition, common-cause groups, limited crews |
| Vesely rate (conditional failure intensity), over time and in the long run | IEC 61703; KITT and the fault tree codes since | medium | small | **Built.** `vesely_rate` of a `RepairableRBD`, a `FaultTree` and a `Network`, beside `failure_frequency` at a time |
| Architectural constraints: the SIL a vote may claim from its hardware fault tolerance and safe failure fraction (Route 1H), or from HFT alone (Route 2H, IEC 61511) | IEC 61508-2, IEC 61511-1; RWB's IEC 61508 module | medium | small | **Built**: `architectural_sil` beside `sil_band`, and `SafetyFunction.architectural_constraints` for each vote and the SIL claimed |
| 1oo2D architecture | IEC 61508-6 Annex B | low to medium | small to medium | **Built**: `SafetyFunction(..., switching_efficiency=K)`, drawn in the two diagrams as the other votes are |
| Crews with a delay before work starts, working hours, and more than one kind of crew or tool | BlockSim crews (logistic delay, limits); AWB labour and equipment | medium | medium | **Built** the delay (`crew_delay`, and a call-out crew's own; exact in stages, UC-170) and the working hours (`crew_hours`, simulated, UC-171). **Drop** skills matrices until asked |
| Storage and buffers in production availability: a tank that rides through an upstream outage; backlog made up later | AWB (buffers); BlockSim throughput (backlog); ISO 20815 | medium | large | **Built** (UC-173), simulated: one tank between two stages (`delivery(storage=)`), its stages ageing or not while they wait, and a backlog as a tank at the end. **Drop** an exact route, and several tanks, until asked |
| A nested `RepairableRBD`'s costs counted in the diagram it is a node of | BlockSim subdiagrams; AWB life-cycle cost | medium | small to medium | **Built** (0.21), exact and simulated, each cost labelled with where it falls (the costs guide's "A subsystem's costs") |
| Event probabilities with a lognormal error factor (median, EF); Open-PSA uncertainty deviates | SAPHIRE; RWB; IEC 61025 uncertainty analysis | medium | small | **Built.** `error_factor`, a fault or event tree's `uncertainty` and `top_event_probability_uncertainty`; the Open-PSA reader and writer take the deviates, but for a histogram and one inside arithmetic |
| A task interval for a tolerable probability of failure (safety consequences), for age replacement and on-condition | SAE JA1011, IEC 60300-3-11; RCM++ | medium | small | **Built.** Age replacement (a chance per cycle, a rate), failure finding (a rate of multiple failures) and on-condition (a rate of failures) take `target_*` limits (UC-79, UC-82), and a part's latest replacement from its age (UC-85) |
| Allocation by AGREE and feasibility of objectives | MIL-HDBK-338; RWB and Item allocation modules | low to medium | small | **Built**: `agree_allocation` and `feasibility_allocation`, beside the other named methods |
| Open-PSA reader: event trees, `iff`, `imply`, `cardinality` | SAPHIRE and other PRA tools' exchange | low | small to medium | **Built** event trees, read and written: forks of two complementary paths, branches, linked event trees; the instructions that change a fault tree along a path are refused by name. **Drop** the rest |
| Spares: emergency orders; parts within parts (MOD-METRIC); cannibalisation; lateral supply; where each part is best repaired (LORA) | BlockSim spare pools; AWB; MIL-HDBK-338; MIL-STD-1390 | low to medium | small; large; large; large; large | **Built** (UC-140 to UC-144): `spares_stock`'s and a part's `emergency_time`, a part's `"modules"`, `cannibalise=`, `pools=` and `repair_levels` |
| Dynamic fault trees: shared spares; a spare or sequence member forced by an FDEP | IEC 61025 Annex; Galileo-style tools | low | medium | **Drop** until asked. The refusal names the diagram route |
| Networks: elements take no preventive maintenance, crews or costs; no parameter uncertainty when repaired | AWB network models | low | medium | **Drop.** `to_rbd()` is the route; say so in the refusal |
| Reliability to first failure of a redundant repairable system with general lives, tests or groups: exact | IEC 61703 (MTTFF); RWB | medium | large | **Built** for general lives and repairs (UC-183), with tests and planned replacements (UC-220, UC-221) and with standby groups of units that wear (UC-222), in redundant parts of a few units. **Drop** maintenance on condition, in groups and at shutdowns: bounds and simulation exist and are documented |
| Schedule candidates: financial years and quarters, an `.ics` feed, the dates when only some runs go ahead | Schedule README's own list | low | small each | **Built** financial periods (UC-78) and the dates (UC-10). **Dropped** the feed (Reliafy) |
| Values on dates for missed tests and on-condition tasks; a part's failure costs for ever | Schedule README, "not built yet" | low to medium | medium | **Built** missed tests (UC-89), the value for ever (UC-87, UC-88) and on-condition on dates (UC-90) |

Expected by those users, but not RePyability's:

| Asked for | Where | Wanted | Recommendation |
|---|---|---|---|
| Petri nets | IEC 62551; GRIF | low | **Drop.** The event loop and `MarkovComponent` answer the same questions. A net is a modelling language, not an analysis |
| Semi-Markov models as a user input | IEC 61165 | low | **Drop.** Lives that are not exponential enter the first failure's chain as they are |
| FMEA and FMECA worksheets, RPN, criticality matrices | MIL-STD-1629, RCM++, RWB, Item | high | **Reliafy.** They are records. The per-mode numbers exist |
| RCM decision logic and task records | JA1011, RCM++ | high | **Reliafy.** RePyability keeps the four task calculations |
| Failure-rate prediction handbooks (MIL-HDBK-217, Telcordia, NSWC) | RWB, Item | high | **Drop.** Data tables that give a rate, which a node already takes |
| Maintainability prediction (MIL-HDBK-472) | Item MainTain | low | **Drop.** A repair time is an input |
| Human reliability (SPAR-H, THERP, HEART) | SAPHIRE | medium | **Drop.** It gives a probability |
| Seismic and other external-event fragility | SAPHIRE | low | **Drop.** `stress_strength` gives one fragility's probability |
| Cut-set truncation, min-cut upper bound, recovery rules, flag sets | SAPHIRE, RWB | medium | **Drop.** The decision diagram is exact; `method="rare_event"` reconciles with those tools; `with_levers` and `compare` do change sets |
| Life-data fitting, growth, accelerated tests, demonstration | BlockSim's Weibull++ link, RWB Weibull | high | **SurPyval** |
| Plots, diagram drawing, bow-ties, reports, FRACAS | all | high | **Reliafy** |
| State-change triggers between arbitrary blocks | BlockSim | low | **Drop.** Standby groups, FDEP, opportunities and shutdowns are the named cases |

Checked and found built (so not gaps): House events, XOR/NAND/NOR, NOT gates and prime implicants, dynamic gates, Open-PSA both ways; beta, MGL, alpha and binomial-failure-rate common cause; PFDavg, PFH, spurious trips, SIL, architectural constraints, 1oo2D votes, proof-test coverage with a full test (partial stroke), test offsets (staggering), demand modes; Markov components with state probabilities and capacities; K-terminal and directed networks, repaired, with flow; multi-state capacity; echelon spares; crews with priorities and call-out; P-F interval and failure finding; layered visits (task packaging); equal, ARINC, minimum-effort, cost-based, AGREE and feasibility-of-objectives allocation; units read from the models; life-cycle cost and NPV; rare-event simulation; Sobol sampling.

## Out of scope

- **Distribution and lifetime fitting**: surpyval's. RePyability takes
  fitted models (and anything with a life's functions) as node inputs, and
  has no fitting API.
- **Plotting, dashboards and reporting**: the Reliafy app's. Results are
  plain data (`to_dict()`); a tornado's numbers, not its chart.
- **Records and workflow**: Reliafy's. Tasks, readings, work orders, the
  asset hierarchy and RCM's records live there; RePyability takes the
  state, dates and plans as plain data and never reads the clock or stores
  anything.
- **Physics of failure**: a model of how a part fails from its materials
  and loads. A fitted life (with covariates) stands for it;
  `stress_strength` takes fitted stress and strength distributions.
- **Petri nets**: not built (maintainer, 30 Nov 2026). A net is a way of
  describing a system, not an analysis: solved exactly where its timings
  make it a Markov chain, simulated otherwise, as the diagrams already are.
  Interactions a user needs are added as named features (crews, standby,
  shutdowns, functional dependency, buffers) from a use case.
