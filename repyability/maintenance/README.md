# Maintenance: use cases

This is the working record of RePyability's maintenance questions (#319),
built **one use case at a time**: each use case is a question someone
actually asks, written down before any code, with how it is answered and
what was learned.

**RePyability computes; Reliafy records** (the scope note in
`CLAUDE.md`). Every use case here is asked in model time, from a state:
ages, how far into an interval, windows of time from now. The use cases
on the calendar (tasks on dates, monthly and yearly rules, operating
schedules and meters read by date) are recorded in
`repyability/schedule/README.md`, under the same numbers (UC-2, UC-3,
UC-4 and UC-10 there). The caller (the Reliafy app, or anyone) holds the
records and decides what "today" is.

**Money has one home**, `repyability.value`: discounting (continuous, at
a rate per unit of the clock the money falls on; a yearly rate converted
to it in one place), escalation and real rates, `ValueSchedule`, the
cost categories and the cash-flow table. The use cases here that value a
plan (UC-19, UC-21, UC-44, UC-46, UC-57 and the others with a
`discount_rate`) and the calendar's in `repyability/schedule/README.md`
all go through it.

## Layers

Which module answers which question (the layering in `CLAUDE.md`,
Architecture):

| Question | Where | Use cases |
|---|---|---|
| What is an amount at a time worth now; how do prices grow; what is the cash-flow table? | `repyability.value` | UC-19, UC-57 |
| What is one unit's plan (life, repairs, tasks, prices, salvage, growth, retirement)? | `repyability.maintenance.UnitPlan` | UC-63 |
| What is that plan worth alone, its cash flows, spread, plan against actual, long-run cost and best interval? | `UnitPlan`'s methods, each through its one-node diagram | UC-65 |
| A single part's policies (age, block, calendar, opportunities, next replacement, slack, layered visits) | `NonRepairable` and the functions of this package | UC-5 to UC-18, UC-44, UC-45 |
| The discounted cost per year of age replacement | `_options.cycle_eac`, one definition for a part and a diagram's component | UC-44 |
| A unit whose life is a subassembly | a `NonRepairableRBD` as the life | UC-66 |
| What happens on dates: rules, duty plans, each unit's plan on the calendar | `repyability.schedule` (its README) | UC-10, UC-39, UC-64 there |
| What belongs to the system: structure, system downtime and value, crews, spares, site shutdowns, common-cause groups | `RepairableRBD` | UC-21, UC-23, UC-46, UC-59 |
| What does a fleet get out of its missions: legs flown whatever fails, with a kit; or a demand met by the members that are ready, with work on the ground and spares on order? | `Campaign`; `MissionProgramme`, each flying its missions through `PhasedMission`'s player | UC-77; UC-152 to UC-155 |
| How bad a bad run is (a quantile or tail mean of a priced outcome, with its bound) | `repyability.value._risk` | UC-68 |

Not yet single:
- the calendar's present values (`failures_by_period`) still bracket their discounting where the diagram's are exact.

## The use cases, by number

| # | The question here, in model time | State |
|---|---|---|
| UC-1 | A system's expected maintenance work in each of a run of windows from its state | **Built**: `RepairableRBD.expected_events_by_window` (#375) |
| UC-2, UC-3, UC-4 | Tasks on dates and monthly rules | **Built** in `repyability.schedule` (its README) |
| UC-5 | A part's chance of failing, expected failures and their cost over a window, from its age | **Built**: `NonRepairable.failures` |
| UC-6 | Right after a failure, the value of skipping the next planned replacement; and, from any state, replace, defer, move to a shut or skip compared | **Built**: `NonRepairable.skip_next_replacement`, and `NonRepairable.compare_replacement_options` |
| UC-7 | The cheapest replacement policy when replacing at a shut is cheaper than between shuts | Built as `replacement_policies`, then removed: UC-13 answers it |
| UC-8 | Each policy's cost over a window from a state, and its spread | **Built** for a part: `NonRepairable.cost_distribution` (run to failure, age and block replacement, and a calendar policy, `calendar=`); a system's simulated by `RepairableRBD.cost_by_window` |
| UC-9 | The cost in each of a run of windows from a state, and how often each outcome happens | **Built** for a part: `NonRepairable.cost_by_window` (the same policies); a system's simulated by `RepairableRBD.cost_by_window` (#375) |
| UC-10 | Tasks by use on an operating schedule | In `repyability.schedule` (its README) |
| UC-11 | A part renewed at every service and at failure: its risk before each service, from its state, in running hours | **Built**: `NonRepairable.renewal_forecast` |
| UC-14 | The best visit interval and depth ratio for a layered package of visits | **Built**: `optimal_layered_visits` |
| UC-15 | The cost and risk of letting a task slip by a tolerance | **Built**: `NonRepairable.slack_effect` |
| UC-16 | The extra risk and cost of rounding a due replacement up to the next visit | **Built**: `NonRepairable.cost_of_waiting_for_visit` |
| UC-18 | The numbers behind each maintenance decision for a failure mode: run to failure, scheduled replacement, failure finding, on condition | **Built**: `run_to_failure`, `scheduled_replacement`, `failure_finding`, `on_condition` |
| UC-17 | The risk added when a visit is missed and its work waits | **Built**: `NonRepairable.cost_of_missed_visit` (and `delay_effect`) |
| UC-12 | When to replace this part next: now, at a scheduled outage, at a planned replacement, or at its failure? | **Built**: `NonRepairable.optimal_next_replacement` |
| UC-13 | The long-run optimal replacement policy over a calendar of shuts with prices of their own | **Built**: `NonRepairable.optimal_opportunity_policy` (0.14's `optimal_calendar_policy`, removed in 0.21), the prices on the part since UC-45 |
| UC-19 | What a plan is worth over a horizon at a discount rate, and as a yearly cost | **Built**: `RepairableRBD.expected_npv`, `NonRepairable.age_replacement_value` (value over time and escalation: UC-57) |
| UC-20 | One unit run on an operating schedule (covariates and value by stretch, in model time): the value earned, the failures' cost and the NPV, and the best time to switch from one way of running to another | **Built** (one unit, numerical): `operating_schedule_value`, `best_switch_time`; (a diagram, simulated): `RepairableRBD.best_switch_time` |
| UC-21 | A plan against its outage log: expected and actual cash flows so far, the variance, and the plan re-valued from the states now | **Built**: `RepairableRBD.plan_vs_actual` |
| UC-46 | The spread of a plan's net present value: each simulated run's NPV, its percentiles, the chance of missing a hurdle and the average of the worst runs | **Built**: `RepairableRBD.npv_distribution` (with `contract=`), `compare_npv` |
| UC-22 | Overhauls that restore a unit only partly (a Kijima restoration factor), every Nth replacing it: availability, failures and cost per year against overhauls that renew it, and the cheapest interval | **Built**: a `"preventive"` spec's `"restoration"`, `"replace_every"` and `"replacement_cost"`, simulated (#398) |
| UC-23 | The line is shut 3 days every 12 months, every block gets its PM then and the bearing is replaced if older than X: availability, the shut's share of the downtime and cost, failures between shuts, and whether a 9- or 18-month shut is cheaper | **Built**: `RepairableRBD(shutdowns=...)`, tasks bound with `"shutdown"` and `"older_than"`; exact and numerical; the shuts given as the site's `Opportunities` in model time (each opportunity a shutdown, `shut_costs` their costs) or as dicts, its shorthand |
| UC-24 | Outages on a timeline: shuts at given times with a duration and a scope (renew some blocks, restore others), the plan's cost by window and its NPV | **Built**: the same `shutdowns` at `"times"`; over a horizon, exact or numerical where every job renews its block (`expected_npv`, `expected_cost`, `expected_events_by_window`), simulated where a job restores part-way; no long run |
| UC-51 | A part replaced at a list of times in model time (8,000, 14,000 and 26,000 hours) rather than on one interval: its plan's availability, failures, cost and NPV over a horizon | **Built**: a `"preventive"` spec's `"replace_at"`; numerical over a horizon (`expected_npv`, `expected_cost`, `expected_events`, `mission_availability`, `point_availability`), simulated too; the long run refused |
| UC-52 | Is a mid-life upgrade worth its capital cost, should the system be retired before the horizon, and what is it worth with a salvage value at the end? | **Built**: a component spec's `"upgrade"` (numerical over a horizon, and simulated: `npv_distribution`, `compare_npv`), and `expected_npv(retire_at=, salvage=)` |
| UC-53 | A protective device tested for a hidden failure at given times (not one interval), from its age, over a window: what each test finds, the time it is failed, the demands that meet it failed, and the plan's cost and present value; and the same never tested | **Built**: `failure_finding_window` (exact at the tests where only a test finds a failure, numerical where a demand shows it; to a stated precision) |
| UC-25 | How much of the downtime and lost production is planned and how much is from failures, and how many failures the plan avoids against running to failure | **Built**: `RepairableRBD.maintenance_effect`, and the split in `ExpectedEvents`, `EventsByWindow`, `AvailabilityResult` and `CostResult`; exact where the blocks fail independently, simulated otherwise |
| UC-26 | A pump run part of the time with its overhaul counted in running hours: availability and cost, and at another duty | **Built**: a `"preventive"` or `"inspection"` spec's `"basis": "operating"`, put on the calendar through the block's `"duty"` |
| UC-43 | A site's shuts on real dates (rules, one-offs, plain periods, a use on a meter) in one record, the best rule for a part there, worked out by a route that is always named and never chosen silently, given back as dates; the unit in service, its cost's spread, and a diagram's outages from the same record | **Built**: `Opportunities` of `Opportunity` on real dates (0.19's `Shutdowns` and `Shutdown`, deprecated), `optimal_opportunity_policy(site, ...)` returning a `ShutdownPolicy`, `Opportunities.route`, `opportunity_policy_cost(site, ...)`, `optimal_next_replacement(..., site=)`, `cost_distribution`/`cost_by_window(policy=)`, `Opportunities.on_diagram` |
| UC-44 | The best replacement policy in the long run at a discount rate: age replacement, a calendar of shuts in model time and a site on real dates, by the least equivalent annual cost | **Built**: `discount_rate=` of `find_optimal_replacement`, `optimal_replacement_policy` and `optimal_opportunity_policy` (`discount_rate=` in model time, and `discount=` without a horizon on real dates) |
| UC-45 | One record of a site's opportunities (stops and shuts) for every part, each part bringing its own prices (at an opportunity, on any other day, at a failure, and per opportunity) and the length of its job, so an opportunity too short for the job is not used; and the prices worked out from a replacement's cost and the plant's downtime | **Built**: `Opportunity`, `Opportunities`, `NonRepairable(opportunity_cost=, opportunity_costs=, job_duration=)`, the policy's `prices` (`OpportunityPrices`), `NonRepairable.opportunity_prices` |
| UC-55 | How sure an NPV and a choice of intervals are: the NPV's change with the discount rate, its spread over the fitted models' uncertainty with each input's share, and how often the chosen replacement intervals stay the best | **Built**: `expected_npv(rate_sensitivity=True)`, `RepairableRBD.expected_npv_uncertainty`, `optimal_replacement_intervals(robust=True or "reoptimise")` |
| UC-56 | At each planned outage, also replace the parts close enough to their own replacement, since the plant is down anyway: what the scope adds, by outage, and what the plan then costs | **Built** (simulated): a shutdown's `"opportunistic"`, the count by outage in `AvailabilityResult.outage_jobs`; the exact methods refuse, naming the simulation |
| UC-57 | What a plan is worth when the price it earns steps up, its costs escalate at their own rates, and the rate is real or nominal; and the same escalation on dates | **Built**: `expected_npv(value_rate=ValueSchedule(...), escalation=, rates=, inflation=)`; `escalation=` beside `discount=` in `repyability.schedule` |
| UC-58 | An outage's overhaul that leaves a part as if a given age, not by a Kijima factor | **Built** (simulated): a `"preventive"` spec's `"restore_to"`; `restore_to=0` is a renewal (exact where renewals are) |
| UC-62 | A service that does harm: a fitted restoration factor above 1, each service leaving the unit older than it was. What does it do to the failures, and is the service worth stopping? | **Built** (simulated): a `"preventive"` `"restoration"` with `q` above 1; `compare_npv` against no service |
| UC-63 | One pump's plan: its life and repairs, its tasks each in its own clock, and its prices, held as one object that a diagram's node takes | **Built**: `UnitPlan` with `AgePolicy`, `BlockPolicy`, `ConditionPolicy`, `CalendarReplacement`, `AtShutdown`, `Inspection`, `Upgrade`, `Restoration`, `ImperfectRepair` and `Prices`; a spec dict is its shorthand (`UnitPlan.from_spec`, `plan.spec()`) |
| UC-65 | One pump's plan valued alone: its NPV over eight years at 7%, its cash flows by year, its spread, its plan against what happened, its long-run cost and best interval; with its salvage, its prices' growth and its retirement on the plan | **Built**: `UnitPlan.expected_npv`, `cash_flows`, `npv_distribution`, `plan_vs_actual`, `expected_cost`, `expected_cost_rate`, `events_by_period`, `failures_by_period`, `optimal_replacement_interval`, `optimal_inspection_interval` and `analysis_routes`, each its one-node diagram's (`UnitPlan.diagram`), on a `CalendarContext` if given; `UnitPlan(salvage=, escalation=, retire_at=)` and the spec keys of the same names |
| UC-59 | A part renewed at a short stop every month and again at the long yearly overhaul, each renewal as long as its shut | **Built**: a `"preventive"` spec's `"shutdown"` as a list of shutdowns, exact over a horizon |
| UC-60 | A part upgraded in year 3 and block-replaced before and after, the new model on the same interval | **Built**: an `"upgrade"` with a `"preventive"` block policy, numerical over a horizon and simulated |
| UC-72 | A part upgraded in year 3 that is age-replaced or tested, swapped at the upgrade or kept in service until it next comes out | **Built**: an `"upgrade"` with a `"preventive"` age policy or an `"inspection"`, numerical over a horizon (tests and repairs of any length, tests that miss too) and simulated; `"replace_in_service": False` numerical over a horizon with no task, age or block replacement, or tests |
| UC-66 | A pump whose seal is a redundant pair, replaced whole when both have failed: its life is a diagram | **Built**: a `NonRepairableRBD` as a life wherever a life is taken (`UnitPlan`, a spec's `"reliability"`, `NonRepairable`), by its functions; `NonRepairableRBD.qf` inverts its `ff` to near machine precision |
| UC-64 | What a part costs per year once upgraded: the long run of the diagram with the new life, the time before the upgrade ignored | **Built**: the long-run methods of a diagram with an `"upgrade"` give the values of the diagram after it |
| UC-68 | "95% sure": the least spend that keeps a bad year's downtime (hours or cost) under a limit, with the frontier and both planned and unplanned downtime | **Built** (simulated): `RepairableRBD.least_spend_for_downtime` and `UnitPlan.least_spend_for_downtime`, with redundancy, interval, test-interval, upgrade, crew and call-out levers, and parameter uncertainty (`uncertainty=`); risk measures in `repyability.value._risk` |
| UC-27 | A fleet whose units differ (lemons fail more and are written off sooner): the cheapest rule for a new unit (keep repairing, replace at an age, replace at a count of failures), and for one unit that has just failed, repair it again or replace it | **Built**: `RepairOrReplace` (`fleet_policy`, `unit_decision`, `break_even_frailty`), from a surpyval joint frailty model; numerical, bands from parameter draws |
| UC-73 | A unit that fails on demand, called on at set times (planned starts, a recurrence rule) or at a rate that changes over the year: its availability, failures and cost over a window | **Built**: a spec's (and a `UnitPlan`'s) `"demand_times"`, exact over a window and simulated; `"demand_plan"`, exact over a window where repairs take no time and simulated otherwise; `"demand_basis"` for demands counted in operating time |
| UC-74 | Repairable spares for a fleet at several bases with a depot behind them: each site's stock of each part for a fleet availability target at the least spend, and the whole front of spend against availability | **Built**: `RepairableRBD.spares_front` and `spares_allocation` (a series diagram; METRIC and VARI-METRIC) |
| UC-75 | The same fleet with redundant parts (two pumps, either enough): a missing part that need not ground the system, and the stock chosen by the availability it buys | **Built**: `spares_front` and `spares_allocation` on any diagram without a sub-system, and `objective="availability"` |
| UC-76 | A remote base that repairs less itself and waits longer for the depot: a base's own repair fraction, repair time and ship time | **Built**: a part's `"base_repair_fraction"`, `"base_repair_time"` and `"ship_time"` as `{base: value}` |
| UC-77 | A campaign: legs of repeated missions or operating periods for a fleet, from each member's ages, with a kit of spares: the chance each leg and the campaign is completed, the expected failures and part demands by leg, and the state at each leg's end | **Built**: `Campaign` and `Leg`, `hand_off`, `completion`, `failures`, `states` (#628), exact where nothing feeds back and simulated (`method="simulate"`) with a shared kit |
| UC-79 | The longest replacement age, or failure-finding interval, that keeps a safety failure mode's risk within a tolerable limit (a chance in each cycle, a rate, a rate of multiple failures), with the risk at it | **Built**: `scheduled_replacement(target_failure_probability=, target_failure_rate=)`, `optimal_failure_finding_interval(target_multiple_failure_rate=)` |
| UC-80 | A phased mission's life over its profile: the time by which a share of missions has failed, the density of failures within the phases, the mean time to failure of those that fail, the tornado and the structural importance | **Built**: `PhasedMission.df`, `bx_life`, `mean_time_to_failure`, `tornado`, `structural_importance` |
| UC-82 | The longest on-condition inspection interval that keeps the warnings missed within a tolerable rate of failures | **Built**: `optimal_on_condition_interval(target_failure_rate=)` |
| UC-83 | A campaign's legs repaired between missions, a fixed time a job, one job at a time: the chance each leg's missions fly whole and each leg completes, the failures and states with the repairs | **Built**: `Leg(repair_time=...)`; failures and states exact where no repair can overrun, completion simulated with `ready` |
| UC-85 | The latest replacement of a part from its age that keeps the chance of a failure first, or the expected cost of failures, within a limit | **Built**: `NonRepairable.failures(age=, target_failure_probability=, target_expected_cost=)` |
| UC-86 | A campaign's expected missions completed by leg and member | **Built**: `Campaign.missions_completed`, exact wherever the places are each their own affair, simulated otherwise |
| UC-96 | A hidden failure whose test takes the device off line for a while, or leaves it as new whatever it finds: how often the device is down when it is needed, the longest interval for a target (or the least unavailability there is), and the cheapest | **Built**: `failure_finding(test_duration=, renewed_at_test=)`, `optimal_failure_finding_interval(test_duration=, renewed_at_test=)` |
| UC-97 | How sure a best interval is (a replacement age, an overhaul interval, a test interval), when the life or failure process behind it was fitted to a few failures: its spread over the models the data allow | **Built**: `uncertainty="fit"` (or a list of models, or a life's parameters' distributions) on `NonRepairable.optimal_replacement_policy`, `Repairable.optimal_overhaul_policy` and `optimal_failure_finding_interval` |
| UC-98 | How many failures and planned replacements to expect in each of a run of windows, and how widely they vary, with no prices: for one part from its age, and for a fleet of units of many ages; and the range of a machine's total spend over its different parts | **Built**: `NonRepairable.counts_by_window` (`age=` and `units=` lists for a fleet), `total_cost_by_window` |
| UC-125 | A hidden failure's test at given times that sees only some failures, and takes the device off line for a while: what each test finds, how long the device cannot act, and the plan's cost, over a window from its age | **Built**: `failure_finding_window(coverage=, test_duration=)` |
| UC-126 | The same test in the long run, where a demand shows the failures it misses: how often the device is failed, the longest interval for a target (or what no interval can beat), and the cheapest | **Built**: `failure_finding(coverage=, demands_reveal=)`, `optimal_failure_finding_interval(coverage=, demands_reveal=)`; exact for an exponential life, numerical otherwise |
| UC-130 | The availability on the maker's sheet, on the engineer's and on the plant's own report: inherent, achieved and operational, for each component and the system, with the up and down times each is made of | **Built**: `RepairableRBD.availability_kinds`; exact or numerical, as the long run is |
| UC-131 | A repair that waits before work on it starts (a fitter sent for, a permit, a part): the delay as an input of its own, beside the repair's own time | **Built**: a spec's (and a `UnitPlan`'s) `"repair_delay"`, a fixed time or a model; exact and numerical wherever a repair time is, and simulated before a limited crew |
| UC-132 | A plan part way through: what it is worth now, given what has happened, and what each failure, repair and planned replacement did to it, line by line, with the time in which nothing happened | **Built**: `RepairableRBD.value_now`, a history of `PlanEvent`s; exact or numerical, as `expected_npv` is |
| UC-133 | What the next planned replacement is worth now, done at once, when due, later or not at all, in the plan's value from the state the history gives | **Built**: `RepairableRBD.next_actions(defer_by=)`; `NodeState(due_in=)`, a planned replacement moved, for every method that takes a state |
| UC-140 | Emergency orders: a spare had in days for a price when the shelf is empty. How often, what it costs a year, and how many spares that leaves worth holding, at one site and at bases with a depot | **Built**: `spares_stock(emergency_time=, emergency_cost=)`, and a part's `"emergency_time"`, `"emergency_cost"`, `"depot_emergency_time"` and `"depot_emergency_cost"` in `spares_front` and `spares_allocation` |
| UC-141 | Parts within parts: a pump is repaired by changing a module in it, and the modules are stocked too. How much of the money goes on whole pumps, and how much on cartridges and motors | **Built**: a part's `"modules"` in `spares_front` and `spares_allocation` |
| UC-142 | Parts taken from systems already down: the availability with a base's holes gathered into as few systems as can be, and the stock for a target with that | **Built**: `cannibalise=True` in `spares_front` and `spares_allocation` |
| UC-143 | Spares sent from base to base: the availability of a stock where bases that share it send each other a part they are out of, the stock for a target with that, and what the sending costs | **Built**: `pools=` in `spares_front` and `spares_allocation`, with a part's `"transfer_time"` and `"transfer_cost"` |
| UC-144 | Where each part is best repaired: at the bases, at the depot, or thrown away, with the test equipment that several parts share, the spares each level needs and what waiting costs | **Built**: `RepairableRBD.repair_levels` |
| UC-145 | The stock a fleet already holds at its bases and depot: the availability and backorders it gives, for this fleet or another | **Built**: `spares_allocation(depot_stock=, base_stock=)` |
| UC-150 | A mission on which one block stands by for another, and the crew repairs whichever fails: the chance the mission is completed, exactly for steady failure and repair rates, simulated for others | **Built**: `PhasedMission.from_diagram(repairability=)` with blocks on standby |
| UC-151 | How sure a mission's or a campaign's answer is, when the lives and repairs behind it were fitted to a few failures: the range of each value over the lives that the records allow, and whose record to add to first | **Built**: `PhasedMission.sf_uncertainty`, and the same for each phase, the B-life and the mean times; `PhasedMission.uncertainty_importance`; `Campaign.completion_uncertainty`, `missions_completed_uncertainty` and `failures_uncertainty` |
| UC-152 | The parts a fleet uses on a programme of missions when every one is flown: how many of each to expect by period, and how widely that varies | **Built**: `MissionProgramme.spares_demand`, exact, and left to the simulation with blocks on standby, hidden failures that wait for a check, or a check on the ground that may find a new unit dead on arrival |
| UC-153 | Whether a fleet can meet a demand for missions with the turnaround, the repairs, the crews and the spares there are: the missions flown, completed, aborted and lost, and the time members are fit | **Built** (simulated): `MissionProgramme.simulate` |
| UC-154 | Work on a schedule between missions: services and replacements by hours, by missions or on the calendar, and checks that find on the ground a failure that does not show | **Built**: `ProgrammeTask`, and `MissionProgramme(hidden=)` |
| UC-155 | The cheapest stock on which enough of the missions are flown, or the fleet is fit enough of the time | **Built** (simulated): `MissionProgramme.spares_stock` |
| UC-160 | A pump with a standby of its own, or one standby for two pumps, each repaired while the other runs: how much of the time there is no flow and how often that begins, inside a fault tree | **Built**: a `FaultTree`'s `spare` gate over repaired events |
| UC-161 | A protection that only helps if it was working when the hazard came, each put right after it goes: how often the hazard finds it out | **Built**: a `FaultTree`'s `pand` gate over repaired events |
| UC-162 | A fault tree whose failed parts wait for one repair crew, the more important first | **Built**: `FaultTree(repair_crews=)`, an event's `"priority"` |
| UC-163 | The same trees where lives wear out and repairs are not exponential: the time out and the number of outages over a year | **Built**: `FaultTree.availability`, `top_event_probability(method="simulate")` |
| UC-164 | A pump that wears before it fails, in a fault tree: at 60% it is enough on most days, and no hazard until the day is hot | **Built**: a `FaultTree`'s `level` gate, over a component given by its levels, a `DegradingNode` or a `MarkovComponent` |
| UC-165 | A road that is down to one lane one day in ten, and a ferry with one boat out: how much gets through between two places, and which loss costs the demand most | **Built**: a `Network`'s links and nodes at several levels, and `Network.capacity_importance` |
| UC-166 | What matters more, that the pump wears or that it then fails? | **Built**: a tree's importance measures, by level |
| UC-170 | A contractor who needs a day to get there: what the time before a repair crew starts does to how often both of two pumps are down, before every repair or only when he is called | **Built**: `RepairableRBD(crew_delay=)`, and a call-out crew's own `"delay"` |
| UC-171 | Fitters who work days: how much longer a machine is down when work stops at the end of the shift, or runs over it | **Built**: `RepairableRBD(crew_hours=)` |
| UC-172 | What a supply fails to deliver of a demand that follows the day and the week, and for how many hours | **Built**: `RepairableRBD.delivery(demand, t)` with a `DemandSchedule` |
| UC-173 | A tank (a stockpile, a buffer) between two stages: how much of the demand it saves when the first stage stops, how often it is empty or full, and what a bigger one would save | **Built**: `RepairableRBD.delivery(demand, t, storage=)`, simulated |
| UC-180 | A system known by its states and the rates between them, not by its components' lives: how often it is down and fails, over time and in the long run, when it first fails, what it costs and delivers, and which rate matters | **Built**: `MarkovModel` (`steady_state`, `state_probabilities`, `expected_visits`, a `RepairableRBD`'s methods by the same names, `parameter_sensitivity`), exact |
| UC-181 | What a supply feeds, wherever it is drawn: how often is the system down when everything on a board stops with it, and what does the loss do to the pumps on it (nothing, a stop, a failure of their own)? | **Built**: `FunctionalDependency` (`dependencies=` of both block diagrams), exact through the structure, or as a chain for exponential components that stop or fail with it, and simulated |
| UC-182 | One of two pumps is down and the other carries the whole flow; a drive runs hot without its fan: how often is the system down when the loss of one makes others wear faster? | **Built**: `Cascade` (`dependencies=` of a `RepairableRBD`), exact as a chain for exponential components, and simulated |
| UC-200 | How sure a network's availability is, when its lines' lives and repairs were fitted to a few records | **Built**: `Network.mean_availability_uncertainty`, `point_availability_uncertainty`, `mission_availability_uncertainty` |
| UC-201 | What a network of repaired lines delivers over a year, history by history, and how that varies, when it is too large to work out exactly | **Built** (simulated): `Network.availability(demand=)` with link capacities |
| UC-202 | What a network delivers when a station on the way passes only so much, whatever its lines carry | **Built**: `Network(capacity={node: amount})` |
| UC-203 | What a network delivers with a line out for the season, or with one that is not allowed to fail | **Built**: `Network.capacity_distribution`, `point_capacity` and `mission_capacity` with `working_nodes=` and `broken_nodes=` |
| UC-204 | Whether a signal sent out along one-way links reaches every node of a large network | **Built**: `Network(directed=True, terminals="all")`, exact by the network's width, not its number of nodes |
| UC-205 | A new pump and its cold spare, a fitter for each: how much of the first year there is no flow, and how often it stops, where lives wear out and repairs vary | **Built**: `RepairableRBD.point_unavailability`, `mission_unavailability`, `expected_events` and the costs over a window, numerical, for a cold pair with a crew each |
| UC-206 | The same first year where the spare is in place and ages as it waits, and one fitter mends whichever has failed | **Built**: the same methods, numerical, for a warm or hot pair with `repair_crews=1` and a sure switch |
| UC-207 | A spare that ages as it waits, a fitter for each unit, and a changeover that does not always work: how much of the time there is no flow, and how often it stops | **Built**: `RepairableRBD.mean_unavailability`, `system_failure_frequency`, `expected_cost_rate`, numerical, in the long run |
| UC-114 | Two pumps installed together, the spare turning over, and a fitter for each: what does the first year look like? | **Built**: `RepairableRBD.point_unavailability`, `mission_unavailability`, `expected_events` and the costs over a window, numerical, for a warm or hot pair with a crew each and a sure switch |
| UC-115 | The spare is on the shelf, and the workshop turns a pump round in twelve days, always: when in the first year are we without flow? | **Built**: the same methods, numerical, for a cold pair with `repair_crews=1`, a repair of a fixed length and no units dead on arrival |
| UC-210 | A pump known by its states, found degraded this morning: the failures and the time down to expect from there | **Built**: `NodeState(state=)`, for every analysis that takes `state=` |
| UC-211 | The cheapest replacement age at a discount rate for the parts beside a pump known by its states: the plan's cost for ever | **Built**: `optimal_replacement_intervals(objective="eac")` and the other interval choices, exact for the pump |
| UC-212 | How many pumps, known by their states, a fleet uses in a year, and how many to hold for a lead time | **Built**: `spares_demand`, `spares_stock`, counted along the chain |
| UC-213 | A pump known by its states, half way through its plan: the plan against its log, and the rest from its state now | **Built**: `plan_vs_actual`, `Timeline(end_state=)` |
| UC-214 | A pump that degrades and is put right, or fails and is mended in a time of any shape: how long it delivers full flow, half flow and none | **Built**: a `MarkovComponent` with a capacity in each state as a spec's `"reliability"` |
| UC-215 | Long runs of a line with a pump known by its states: the spread of its costs, in seconds and not minutes | **Built**: numba's loop takes a `MarkovComponent` |
| UC-220 | Two pumps, each replaced every 4,000 hours: how long until both are down together | **Built**: `first_failure_sf`, `mean_time_to_first_failure` with `"preventive"` |
| UC-221 | A protection of two channels, tested every year: how long until neither would work | **Built**: the same, with `"inspection"` |
| UC-222 | A duty pump and its standby, which wear: how long until neither runs | **Built**: `first_failure_sf`, `mean_time_to_first_failure` with `"standby"` or `"load_sharing"` units of any lives, and with a `Shocks` group's |
| UC-223 | Three pumps, two needed, the third on the bench: how often are we short of one, and for how much of the time | **Built**: the long-run and the over-time values of a `"standby"` group of more than two units |
| UC-224 | A warm standby whose changeover valve may stick: the first year, not only the long run | **Built**: the same, over time |
| UC-230 | A base that works its systems harder than the others: the stock when each base asks for spares at a rate of its own | **Built**: `"demand_rate"` by base, `"demand_factor"` |
| UC-231 | A base that waits for two parts in every system it has: the first spares to send it, by availability | **Built**: `spares_front` takes a step of several parts at once |
| UC-232 | A small fleet, or few spares: the stock when a system that waits for a part asks for no more | **Built**: `spares_front(waiting_demand=)`, `spares_allocation(waiting_demand=)` |
| UC-233 | Spares over bases for systems drawn with sub-systems | **Built**: a part's `"nodes"` as `(node, component)` |
| UC-234 | The most available stock that a sum of money buys for one base, and be sure of it | **Built**: `spares_front(objective="log-availability")` |
| UC-235 | A shelf of spares with work found by inspection, done at a group's stop or by a crew that also tests: what waits for a spare, and what does not | **Built**: a component's `"spares"` with these, simulated |
| UC-236 | One bin of spares for pumps drawn at several levels, and a sub-system's own tasks, tests and crews with a shelf | **Built**: `spares_stock(method="simulate", parts=)`, a component's `"spares"` at any level |
| UC-237 | Sizing a shelf by simulation in seconds and not minutes | **Built**: numba's loop takes the shelves of plain components |
| UC-238 | The most that a budget buys, when it falls between two points of the front | **Built**: `spares_allocation(budget=)` spends what is left |
| UC-250 | Overhauls by running hours that restore a unit only partly: availability, failures, cost, spares and the best interval, without a simulation | **Built**: UC-22's keys under `"policy": "age"`, worked out where a failure renews the unit |
| UC-251 | A unit whose load changes with the calendar: how often it fails, and when, without a simulation | **Built**: `"covariates"`, and a duty plan that changes, in the values over time from new |
| UC-252 | A pump whose repairs undo part of the wear since the last one: how often it fails and how long it is down over the first years, and at which failure or age to replace it | **Built**: a `"repair"` by Kijima I in the values over time and, replaced, in the long run and the best age, numerical |
| UC-253 | A pump whose repairs undo part of all its wear: where it settles, and whether to replace it after so many failures | **Built**: a `"repair"` by Kijima II in the long run, in closed form for a Weibull life |

## How a use case is added

1. **Write it down first**, using the template below, with the status
   *proposed*. Say who asks, in their own words, what they know and what
   they want back.
2. **Answer it by hand with what RePyability has today**, if it can be
   answered at all. Record the script and its output under *Today*. This
   shows exactly what is missing, and gives the numbers the new code must
   reproduce.
3. **Decide how it is solved**: the method, and whether it is exact,
   numerical or simulated (exact by default, simulation on request, as
   everywhere in RePyability). Note the choices made and why.
4. **Build the smallest thing that answers it**, with tests that check it
   against the hand-worked answer and an independent check (a closed
   form, the simulation, or a sum that must hold). Mark it *built*, with
   the pull request.

Keep to the project's rules (`CLAUDE.md`):
- Models come in already fitted; fitting stays in surpyval.
- Results are plain data (`results._ResultMapping`, with `to_dict()`),
  never plots: the Reliafy app draws them.
- Model time, not dates: dates go through `repyability.schedule`, whose
  use cases are in its own README.
- Inputs are checked where they are given (`utils.checks`).

## Template

```markdown
### UC-n: <the question, in the asker's words>

- **Status:** proposed | answered by hand | built (#PR)
- **Who asks, and why:**
- **What they know:** (the diagram, the components' states now, the plan, costs, ...)
- **What they want back:** (the shape of the answer: a table by window, a number)
- **How it is solved:** (the method; exact, numerical or simulated; the existing code it builds on)
- **Today:** (how close RePyability gets now: a script and its output)
- **Checks:** (how we know the answer is right)
- **Learned / open questions:**
```

## Use cases

### UC-1: "What maintenance work is coming on this system, in each of the next twelve windows of 730 hours, from its state now?"

(First asked month by month; months, as dates, are Reliafy's, and a
window of 730 hours stands for a month here.)

- **Status:** built: `RepairableRBD.expected_events_by_window(ends, state=)`
  and `EventsByWindow` (#375), each window's counts in one call (the
  differences below, a hair below 0 shown as 0). The record below is
  the hand-worked answer it was checked against.
- **Who asks, and why:** a planner building the next year's work and
  budget for one system already in service.
- **What they know:** the system's diagram, each component's fitted life
  and repair models and its maintenance (age replacement, block
  replacement, proof tests of hidden failures), and each component's
  state now: its age, and how far it is into its block or test interval.
- **What they want back:** in each window, the expected number of
  preventive replacements, corrective repairs and tests, by component,
  and of planned system outages.
- **How it is solved:** `RepairableRBD.expected_events(t, state=...)`
  gives each count over `[0, t)` from the state, exactly (no simulation),
  counting the events due at exact times (an age, a block replacement)
  exactly. A window's expected count is the difference of the counts at
  its two ends, as expectations add over windows.
- **Today (by hand):**

  ```python
  import numpy as np
  import surpyval as surv
  from repyability import NodeState, RepairableRBD

  window = 730.0  # hours
  fixed = surv.ExactEventTime.from_params
  rbd = RepairableRBD(
      [("s", "pump"), ("pump", "valve"), ("valve", "sensor"), ("sensor", "t")],
      {
          "pump": {   # replaced at age 6000 h, 4 h of work
              "reliability": surv.Weibull.from_params([9000.0, 2.5]),
              "repairability": surv.LogNormal.from_params([np.log(8.0), 0.5]),
              "preventive": {"interval": 6000.0, "duration": fixed([4.0])},
          },
          "valve": {  # replaced every 8760 h whatever happens, 6 h of work
              "reliability": surv.Weibull.from_params([20000.0, 1.5]),
              "repairability": surv.Exponential.from_params([1 / 12.0]),
              "preventive": {"interval": 8760.0, "policy": "block",
                             "duration": fixed([6.0])},
          },
          "sensor": { # hidden failures, proof-tested every 4380 h
              "reliability": surv.Exponential.from_params([1 / 50000.0]),
              "repairability": "instant",
              "inspection": {"interval": 4380.0},
          },
      },
  )
  state = {
      "pump": NodeState(age=5200.0),
      "valve": NodeState(age=7000.0, since_scheduled=7000.0),
      "sensor": NodeState(age=3000.0, since_scheduled=3000.0),
  }
  ends = window * np.arange(1, 13)
  events = rbd.expected_events(ends, state=state)
  by_window = lambda cumulative: np.diff(cumulative, prepend=0.0)
  by_window(events.node_preventive["pump"])
  ```

  Expected counts in each window of 730 hours (rounded):

  | Window | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Pump replaced (age 6000 h) | 0 | 0.90 | 0 | 0 | 0 | 0 | 0 | 0 | 0.05 | 0.65 | 0.00 | 0.01 |
  | Valve replaced (block) | 0 | 0 | 1.00 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
  | Sensor tested | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
  | Pump repaired | 0.09 | 0.01 | 0.01 | 0.02 | 0.03 | 0.04 | 0.05 | 0.07 | 0.07 | 0.03 | 0.01 | 0.02 |
  | Valve repaired | 0.03 | 0.03 | 0.02 | 0.01 | 0.01 | 0.02 | 0.02 | 0.02 | 0.02 | 0.03 | 0.03 | 0.03 |
  | Sensor failure found at a test | 0 | 0.08 | 0 | 0 | 0 | 0 | 0 | 0.08 | 0 | 0 | 0 | 0 |
  | System planned outages | 0 | 0.83 | 0.99 | 0 | 0 | 0 | 0 | 0 | 0.05 | 0.63 | 0.00 | 0.01 |

  How to read it:
  - **The pump** reaches age 6000 h in window 2 and is replaced then,
    unless it failed first: 0.90 is the chance it survives the 800 h from
    5200 h to 6000 h. Its replacement then reaches 6000 h in windows 9
    to 12, depending on when it was put in.
  - **The valve** is replaced every 8760 hours whatever happens (block
    replacement), so its replacement is certain, in window 3.
  - **The sensor** is tested in windows 2 and 8.
- **Checks:** the windows add up to `expected_events` over the whole
  span. The block replacements and tests land where their phases put
  them, worked out by hand. The age replacement's first chance matches
  `R(6000) / R(5200)`.
- **Learned / open questions:**
  - **A task and a system outage are different counts.** In window 2 the
    pump's replacement is 0.90 likely, but the system's planned outages
    are 0.83. The sensor's failures are hidden, so with probability about
    0.07 it has already failed unseen, and the series system is already
    down when the pump work starts: that work causes no new outage. The
    forecast must say which it reports, and explain this.
  - **Differencing a numerical count can give tiny negatives**
    (`-1e-12`) in a window with no events, to be shown as 0, without
    changing the sums.
  - By hand it means differencing and picking the node dictionaries
    apart. What RePyability could give is the counts in consecutive
    windows from a state in one call; months, as dates, are Reliafy's.


### UC-5: "My bearing is 224 days old and is replaced when it fails. What's the chance it fails in the next 82 days, how many replacements should I expect, and at $400 each, what will they cost?"

(First asked with dates: installed on 1 March 2026, from 11 October to
the end of 2026. Turning dates into an age and a window is Reliafy's; the
question here is the model-time one it becomes.)

- **Status:** built: `NonRepairable(..., unplanned_cost=)` and its
  `failures(t, age=)`, giving a `FailureForecast`.
- **Who asks, and why:** a planner with a non-repairable part (a bearing)
  run to failure and replaced, budgeting ahead.
- **What they know:** the bearing's life, a Weibull with a scale of 365
  days and a shape of 2 (fitted in surpyval); the current one is 224
  days old and working; a failed one is replaced with a new one, for
  $400.
- **The answer:** over the next 82 days, **a 27.8% chance it fails, 0.283
  replacements expected (a new bearing can fail too), $113.20.**
- **How it is solved:** in model time:
  - the chance it fails: the life conditioned on the age reached,
    `1 - R(age + t) / R(age)`, exact;
  - the expected replacements: the renewal count from that age, as
    `RepairableRBD.expected_events` works it out for the part as a
    component started from its state (exact, to about 1e-7; each
    replacement taking the part's `time_to_replace`).
- **As built:**

  ```python
  bearing = NonRepairable(surv.Weibull.from_params([365.0, 2.0]), unplanned_cost=400.0)
  forecast = bearing.failures(82.0, age=224.0)
  forecast.probability, forecast.expected_failures, forecast.expected_cost
  # 0.2784, 0.2830, 113.20
  ```

  First built with dates, as a `Component` (a name, a life, an installed
  date and a cost each failure); that overlapped `NonRepairable`, which
  is the part (its life, replacement time and costs), and dates are
  Reliafy's, so it became a method of the part in model time, and
  `NonRepairable` takes `planned_cost` and `unplanned_cost` by name.
- **Checks:** `test_non_repairable_failures.py`: the UC-5 answers against
  the closed form and a plain simulation; an exponential life (its rate
  times the window, whatever its age); Weibull units of several ages and
  windows, and replacements that take time, against the simulation;
  several windows at once; the input checks and the costs.

### UC-6: "Right after a failure, what's the NPV of skipping the next planned replacement?"

- **Status:** built: `NonRepairable.skip_next_replacement` and
  `SkipValue` (`repyability/maintenance/_skip.py`, #350).
- **Who asks, and why:** the planner of UC-5, now replacing the bearing on
  a plan as well as when it fails. A planned replacement costs less than
  an unplanned one, but replaces a working bearing. Right after a
  failure, the new bearing makes the next planned replacement look
  wasteful: is it worth skipping?
- **What they know (the maintainer chose these numbers):** the bearing of
  UC-5 (Weibull, scale 365 days, shape 2); a plan every 180 days; $150
  for a planned replacement and $400 for one at a failure; a discount
  rate of 8% a year. It is asked right after a failure, a new bearing
  just in.
- **What they want back:** the two options compared, each a
  present-value cost, and the NPV of skipping, as what it saves
  (positive: skip it), net of the failures it adds.
- **The option the maintainer named: does the plan reset?**
  - **The plan resets** (age replacement): the next planned replacement
    is an interval after the last replacement, planned or not, so right
    after a failure it is 180 days away. Skipping it, the bearing runs
    to a failure or to 360 days. Every replacement starts the same
    process afresh, so the two choices are the same process from the
    bearing's replacement on, but at different times: the NPV needs the
    discounted value of the plan from new.
  - **The plan does not reset** (fixed intervals, block replacement):
    planned replacements fall every 180 days whatever happens. Right
    after a failure, the next may be any number of days away, up to 180;
    a failure just before it leaves a nearly new bearing to be replaced.
    Skipping it, the bearing runs on to a failure or the following one.
    Both choices replace at the following one, so they differ only
    before it.
- **The answer:**
  - **Resetting plan: skipping saves $26.56.**
  - **Plan on fixed intervals:** it depends on the days to the next
    planned replacement:

    | Days to the next planned replacement | 1 | 10 | 30 | 60 | 90 | 120 | 150 | 180 |
    |---|---|---|---|---|---|---|---|---|
    | NPV of skipping ($) | 149.06 | 140.73 | 123.08 | 99.06 | 78.21 | 60.68 | 46.42 | 35.26 |

  Skipping pays every time: a 180-day plan is too frequent for this
  bearing. `NonRepairable.optimal_replacement_policy()` puts the best
  age at about 298 days (undiscounted). On a plan every 365 days the
  answer changes sign: skipping pays when the next is less than
  about 261 days away (the failure came at least about 104 days after
  the last planned replacement), and costs up to about $2 otherwise.
- **How it is solved:** exactly, with no simulation:
  - **Resetting:** renewal-reward with discounting. With `M(s)` the
    expected discounted length of a cycle cut off at age `s` (the
    integral of `exp(-r x) R(x)` to `s`) and `A(s)` its expected
    discounted cost, the plan from new is worth `A(T) / (r M(T))`, and
    `NPV = A(T) - A(2T) + A(T) (M(2T) - M(T)) / M(T)`. The discount rate
    cancels from the last term, so it holds undiscounted too (the
    classic comparison: the cycle cost saved, less the cost rate over
    the time added). `M` is integrated by the Gauss-Kronrod rule that
    the MTTF uses (`_mean_lifetime._integrate`).
  - **Fixed intervals:** `NPV = planned exp(-r d) + exp(-r d) F(T) - (F(d + T) -
    F(d))`, `d` the days to the next planned replacement and `F(t)` the expected
    discounted cost of a new bearing's failures (and its replacements')
    in `[0, t)`: `RepairableRBD.expected_cost(t, discount_rate=r)`.
  - **The two costs compared.** On fixed intervals, each choice's cost
    to the following planned replacement: done, `planned exp(-r d) +
    exp(-r d) F(T) + F(d)`; skipped, `F(d + T)`. On a resetting plan with
    a discount rate, the present value of the whole future under each:
    done, the plan from new, `A(T) / (r M(T))`; skipped, the longer first
    cycle and then the plan from new, `A(2T) + (1 - r M(2T)) A(T) / (r
    M(T))`. Undiscounted those are infinite, and `replace` and `skip`
    are `inf` (one meaning for the fields whatever the rate: the whole
    future's present value; from the 0.14 persona review, where they
    had shown the first cycles' comparison terms, 0 and -26.33); only
    the NPV is finite, the classic comparison: each first cycle's cost
    less its length at the plan's cost rate `g = A(T) / M(T)`, `A(T) -
    g M(T)` (0, the plan's own) against `A(2T) - g M(2T)`. Either way
    the difference is the NPV above. A rate that discounts the costs
    away (0.08 given as a rate a day) is warned of on both plans, by
    the check a `RepairableRBD`'s costs make (#231).
  - **The discount rate** is continuous, per unit of the life's time, as
    `RepairableRBD.expected_cost` takes it (0 by default): for 8% a year
    with a life in days, `r = log(1.08) / 365.25`, so a cost a year away
    is worth `1 / 1.08`. Reliafy turns a rate a year into it.
- **Today (before this use case):** the fixed-interval plan by hand from three
  `expected_cost` calls and the formula above; the resetting plan not
  at all (`NonRepairable` prices age replacement only in the long run,
  undiscounted).
- **Design, as built:** a method of the part, in the life's time unit,
  with the part's own costs:

  ```python
  import math
  from repyability import NonRepairable

  bearing = NonRepairable(surv.Weibull.from_params([365.0, 2.0]), planned_cost=150, unplanned_cost=400)
  a_day = math.log(1.08) / 365.25
  value = bearing.skip_next_replacement(180, resets=True, discount_rate=a_day)
  value.replace, value.skip, value.npv, value.best      # 5735.39, 5708.84, 26.56, "skip"

  value = bearing.skip_next_replacement(180, resets=False, time_to_next=30, discount_rate=a_day)
  value.npv                                             # 123.08
  ```

  `resets` has no default: the two plans answer differently, so it is
  always said. A plan on fixed intervals needs `time_to_next`; a
  resetting one refuses it (its next planned replacement is always
  `every` away). `SkipValue` carries `resets`, `every`, `time_to_next`,
  `discount_rate`, `replace`, `skip`, `npv = replace - skip` and `best`.
  It was first built as a `ReplacementPlan(life, every, planned_cost,
  unplanned_cost, resets=)` with a `skip_next(discount_rate,
  days_to_next=)` in days and a rate a year, and reworked before release
  (#350): UC-12's `optimal_next_replacement` answers the long-run,
  undiscounted question of a part with no plan in force, and UC-6 the
  discounted one about a plan in force, so each keeps a method of the
  part.
- **Checks:** `test_maintenance_skip.py` checks:
  - the answers against plain simulations of both plans (the resetting
    one over 300 years, each choice's present value too);
  - the two costs of a fixed plan against the part's failures over the
    windows, and of a resetting plan against an exponential life's closed
    forms;
  - an exponential life against both plans' closed forms, at 0%, 8% and
    50% a year;
  - the resetting plan with no discounting against the classic
    undiscounted comparison, and a tiny rate next to it;
  - the 180-day plan's NPVs falling with the time to the next one, and
    the 365-day plan's change of sign;
  - the same answer with the life in hours and the rate an hour;
  - the input checks, and that the costs are the part's own.
- **Learned / open questions:**
  - **The plan itself may be the question.** With these costs a 180-day
    plan is too frequent, so skipping always pays. Comparing the plan
    with the best one (discounted), or the latest day at which skipping
    a fixed-interval replacement still pays, are natural next use cases.
  - **Model time, not dates.** "Right after a failure" needs only the
    time to the next planned replacement; dates, and a rate a year, are
    Reliafy's.
  - **Replacements take no time.**
  - **The API** (#350): the maintainer did not like `skip_next` on a plan
    object of its own. It is now a comparison of the two options, each a
    present-value cost, from an explicit state (right after a failure),
    on the part (`NonRepairable`). Deferring, or moving to a shut, are
    UC-12's and UC-13's.

- **Extended (compared from any state):**
  `NonRepairable.compare_replacement_options(age, due_in, every, *,
  defer_by=, shuts=, discount_rate=)` replaces the one-purpose
  comparison with every option side by side, as present-value costs from
  the part's age now, on a plan of fixed times: replace as planned,
  replace now, defer by given amounts, move to a shut (a time and its own
  price), or skip. Each is costed to the following planned replacement,
  where every option has a new part in: `F_age(u) + exp(-r u) (price +
  F_0(horizon - u))`, with `F_a(t)` a part `a` old's failures' discounted
  cost (exact, a `RepairableRBD` component). For a new part it agrees with
  `skip_next_replacement` to 1e-9 (the table above), and every option
  matches a seeded simulation of that plan within four standard errors.
  Replacements that reset (age replacement) are not compared here: the
  options shift the later replacements, which `skip_next_replacement`
  (`resets=True`) works out. This is the first RCM calculator
  (`NonRepairable.compare_replacement_options` and `scheduled_replacement`
  share its numbers).

### UC-7: "Replacing the bearing at a shut (every 180 days) costs $100, a planned replacement between shuts $150, and one at a failure $400. Which replacement policy is cheapest in the long run?"

- **Status:** built as `replacement_policies(life, shut_every=,
  shut_cost=, planned_cost=, failure_cost=)` (#339), then removed before
  release: UC-13's `NonRepairable.optimal_calendar_policy` answers it (one
  shut type, a planned replacement on any day, a failure), finding the best
  policy of any form rather than the best of four families. The record
  below is kept for what it found.
- **Who asks, and why:** the planner of UC-6. The plant shuts every 180
  days; replacing in a shut is cheaper than a planned replacement that
  needs its own outage, which is cheaper than a failure.
- **What they know:** the bearing of UC-5 (Weibull, scale 365 days,
  shape 2), the shut interval and the three prices.
- **What they want back:** each policy's long-run cost a day, and the
  best.
- **The policies** (the last holds the others):
  1. run to failure;
  2. age replacement between shuts at age τ (the plan resets);
  3. at every shut, or every second shut (block replacement);
  4. at each shut, only if the bearing is at least *a* days old;
  5. both: at a shut if at least *a* old, or between shuts at age τ.
- **The answer:**

  | Policy | Cost a day |
  |---|---|
  | Run to failure | 1.237 |
  | Age replacement between shuts, best τ about 300 days | 1.117 |
  | Every second shut | 1.098 |
  | Every shut | 1.056 |
  | **At each shut, if at least about 138 days old** | **0.990** |

  Any *a* from 120 to 180 days costs within 0.1% of the best. A
  replacement between shuts never pays at these prices (policy 5's best
  τ is "never"): the shuts come often enough.
- **How it is solved:**
  - policies 1 to 3: a one-component `RepairableRBD`'s
    `expected_cost_rate()`, exact;
  - policy 4: exactly too, through replacement on condition, which
    replaces at an inspection a unit more likely than a threshold to fail
    before the next. For a hazard that rises (as this Weibull's), that is
    a unit at least *a* old, at the threshold `1 - R(a + 180) / R(a)`;
    the best *a* by a one-dimensional search;
  - policy 5: simulated by hand (RePyability's policies do not combine a
    condition at shuts with an age between them).
- **Checks:** every cost rate against a plain simulation of the policy
  (which runs about 0.001 a day low, from stopping at 150,000 days: run
  to failure 1.2354 against the exact 1.2366).
- **Learned:**
  - **It agrees with UC-6.** With the shut price, UC-6's value of
    skipping the next shut right after a failure changes sign when the
    shut is about 145 days away (discounted at 0.021% a day, 8% a year;
    142 undiscounted), next to the best *a*.
  - **An age, not a condition.** A rule "at least *a* old at a shut"
    should be given as an age for any life: where the hazard does not
    rise, an age and a condition threshold differ.
  - Policy 5 exactly needs a Markov chain on how far into the shut
    interval each new bearing went in, on a grid, if a case needs it.
- **As built:** the maintainer asked for the tools to find the best policy
  of four families: run to failure, every *d* days between shuts, every
  *z*-th shut, and every *x*-th shut as long as older than *y*.

  ```python
  import surpyval as surv
  from repyability import replacement_policies

  found = replacement_policies(
      surv.Weibull.from_params([365.0, 2.0]),
      shut_every=180.0, shut_cost=100.0, planned_cost=150.0, failure_cost=400.0,
  )
  found.run_to_failure      # 1.2366 a day
  found.between_shuts       # at age 297.6, 1.1170
  found.every_shut          # every shut (z = 1), 1.0555
  found.at_a_shut_if_older  # every shut (x = 1) if at least 137.9 old, 0.9903
  found.best                # the last; found.saving, 0.2463 a day
  ```

  - **One calculation for the shut families:** replacement on condition at
    inspections every *x* shuts, its rule an age (`older_than`, new to
    `_condition_replacement.condition_cycle`; 0 for every shut), exact for
    any life, not only one whose hazard rises. Between shuts:
    `NonRepairable.optimal_replacement_policy` at the planned price.
  - **The search:** every number of shuts, and for each the age on a grid
    of 8 a shut interval, refined around the best, up to the age a unit
    outlives with a chance of 0.1%. About 10 seconds for the bearing.
  - **Learned while building:** a rule that seldom replaces (every sixth
    shut, if older than 1,080 days) has cycles of many thousands of
    failures, and its cost a day is good only to a few parts in 10,000.
    With a shut dearer than a failure, such a rule "beat" running to
    failure by 0.01%, which cannot be (a planned replacement dearer than
    a failure never pays). So a planned policy is chosen only if it saves
    more than 0.1% against running to failure.
  - **Checks** (`test_maintenance_shuts.py`): the UC-7 figures; every shut
    against RePyability's block replacement (to 1e-6); three shut
    policies against a plain simulation; the age rule against the
    threshold rule for a rising hazard; an exponential life (no planned
    replacement pays); a shut dearer than a failure; the answer the same
    in days and in hours; JSON; the input checks.

### UC-8: "From the bearing's state now, what will each policy cost over the next *t* days, and how much could that vary?"

(First asked over a timeline of dates; the windows here are the days
from now to the end of each quarter, as Reliafy would turn them.)

- **Status:** built for one part under run to failure, age replacement
  and block replacement: `NonRepairable.cost_distribution(window, every,
  *, resets, age=, since_renewal=)` and `CostDistribution` (numerical by
  default, `method="simulate"` as the check); and under a calendar policy
  such as UC-7's best (at a shut if at least 138 days old), the
  `CalendarPolicy` of `optimal_calendar_policy`: `cost_distribution(window,
  calendar=policy, age=)`, numerical too. The answer by hand below is the
  check.
- **Who asks, and why:** the planner of UC-7: a long-run cost a day says
  which policy is cheapest, but a budget starts from the bearing as it
  is, and needs to know how far the spend can stray from the mean.
- **What they know:** UC-7's bearing, prices and policies; its state: 224
  days old, the next shut in 21 days (159 days into the 180-day shut
  interval).
- **What they want back:** the cost over windows of 82, 447, 813 and 1,086
  days from now: its mean and its spread (10th, 50th, 90th percentiles).
- **The answer by hand** (dollars, 20,000 simulations):

  **The best policy** (at a shut if at least 138 days old):

  | Window (days) | Mean | 10% | 50% | 90% |
  |---|---|---|---|---|
  | 82 | 133 | 100 | 100 | 100 |
  | 447 | 487 | 300 | 300 | 900 |
  | 813 | 846 | 500 | 800 | 1,400 |
  | 1,086 | 1,090 | 600 | 1,000 | 1,600 |

  **Over 1,086 days:**

  | Policy | Mean | 10% to 90% | Long run, a year |
  |---|---|---|---|
  | At a shut if at least 138 days old | 1,090 | 600 to 1,600 | 362 |
  | Every shut | 1,155 | 600 to 1,800 | 386 |
  | Run to failure | 1,373 | 800 to 2,000 | 452 |

  - **The first window costs more than the long run** (about $590 a year
    over the first 82 days, against $362): the bearing is old, and is
    almost sure to be replaced at the shut in 21 days.
  - **The spend comes in steps** ($100 at a shut, $400 at a failure), so
    the percentiles jump.
  - **The best policy lowers the mean more than the spread.**
- **How it was solved by hand:**
  - **the mean:** `RepairableRBD.expected_cost(t, state=...)`, exact, from
    `NodeState(age=224, since_scheduled=159)`;
  - **the spread:** simulated: `RepairableRBD.cost(t, state=...,
    seed=...)` for each window with one seed. Simulation *r* draws the
    same lives whatever the window, so the runs to each window are the
    same histories cut off there.
- **How it is solved, as built:** the cost over the window is `cu N_f +
  cp N_p`, the failures and the planned replacements in it, so the joint
  distribution of the two counts gives everything: the mean, the standard
  deviation, every percentile, each outcome's chance and the chance of
  exceeding a budget.
  - **Age replacement and run to failure.** The part's history is a run
    of cycles, each ending in a failure (before age *T*) or a planned
    replacement (at exactly *T*); the part in now has a first cycle of its
    own, from its age. A planned cycle has a fixed length, so *i* failure
    cycles and *j* planned ones take the failure cycles' total plus *jT*
    whatever their order: the chance of *(i, j)* is a binomial count of
    orders times the chance that the failure cycles' total, shifted by
    *jT*, ends when it does and the part it puts in lasts to the window's
    end, added up over when (`_window_cycles.py`). Every term is a chance,
    so a small one keeps its digits and what cannot happen has none. The
    totals are convolutions of the failure cycle, on a grid sized from the
    lives' spread, never in absolute time: each cell's failures are shared
    between its ends so as to keep their mean age, and the error falls as
    the step squared. (Put at the cells' middles, the first failures of a
    life with a shape below 1 came half a step late, and common counts were
    out by up to 1%.) Run to failure is *T* infinite.
  - **Block replacement.** The planned replacements fall at fixed times,
    so their number is known, and between them the part runs to failure
    from new: the failures are a sum of independent counts, one for each
    stretch (the first from the part's age), and their distribution is the
    stretches' convolved. The times need not be evenly apart:
    `replace_at=` takes them (the schedule README's UC-105).
  - **Precision.** The first step goes a few times into the shortest time
    that a chance turns on: of a year, a part replaced 364 days old leaves
    a day and a quarter, in which all the failures come of those that have
    one planned replacement in it too. It is then halved until each chance,
    by Richardson's step from two grids, changes by no more than 1e-4 of
    itself (of 1e-11, for one below it); the largest change, plus what the
    chances lack of 1, is reported as `precision`. A chance that the finest
    grid leaves unsure (its last change is more than 0.1% of itself) is
    warned of: the likeliest such, and how far off it may be. (From a first
    step longer than that short time, two grids in a row agreed on next to
    nothing: a gamma life of shape 0.7 and mean 1,000 h, replaced 100 h
    old, over 1,200.1 h, had 12 replacements and two failures 12% off, and
    four 40%, with no warning.)
  - **Simulated** (`method="simulate"`, seeded): the part's cycles drawn
    from its life, each count's share of the simulations.
- **As built** (the bearing, 224 days old, the next shut in 21 days):

  ```python
  bearing = NonRepairable(surv.Weibull.from_params([365.0, 2.0]),
                          planned_cost=100.0, unplanned_cost=400.0)
  shuts = bearing.cost_distribution(1086.0, 180.0, resets=False,
                                    age=224.0, since_renewal=159.0, budget=1500.0)
  shuts.mean, shuts.percentiles, shuts.probability_above_budget
  # 1155.0, [600, 1000, 1800], 0.151
  ```

  | Window (days) | Every shut: mean | 10% | 50% | 90% | Run to failure: mean | 10% | 50% | 90% |
  |---|---|---|---|---|---|---|---|---|
  | 82 | 139.6 | 100 | 100 | 100 | 113.2 | 0 | 0 | 400 |
  | 447 | 521.5 | 300 | 300 | 700 | 583.6 | 400 | 400 | 800 |
  | 813 | 903.9 | 500 | 900 | 1,300 | 1,035.3 | 800 | 1,200 | 1,600 |
  | 1,086 | 1,155.0 | 600 | 1,000 | 1,800 | 1,372.9 | 800 | 1,200 | 2,000 |

  Over 1,086 days, the shut policy makes six planned replacements for
  certain, and 0, 1, 2 or 3 failures with chances 22%, 36%, 26% and 11%;
  the chance of spending more than $1,500 is 15% with the shuts and 44%
  run to failure.
- **Checks:** by hand, the simulated means agreed with the exact ones
  within $2 (20,000 simulations each). As built
  (`test_maintenance_cost_spread.py`): the figures by hand over 1,086 days
  (the means and percentiles of every shut and of run to failure);
  an exponential life run to failure (failures Poisson(λW) from any age:
  each probability within the precision reported, the mean, variance, P90
  and the chance of exceeding a budget); an exponential life under age
  replacement with no chance of a planned replacement in the window
  (Poisson) and with exactly one (`P(k, 1) = exp(-λτ) pois(k, λ(W - τ))`,
  `P(k, 0) = pois(k, λW) - P(k, 1)`); a life close to fixed (Weibull of
  shape 60: two failures nearly surely); from an aged start, the chance of
  a failure is the conditional life's, and `P(0, 0) = R(a + W) / R(a)`
  under each policy; the mean against the module's expected cost
  (`failures` and a one-component `RepairableRBD`'s `expected_cost`) for
  each policy, at three ages and two windows (to 2e-6); the simulation
  against the numerical route (every probability within four standard
  errors); the same probabilities with time in units from 1e-6 to 1e6;
  JSON; the input checks.
- **Learned:**
  - **The steps matter.** Every shut's 90th percentile over 447 days is
    $700, three planned replacements and one failure, while the median
    is three replacements alone: a budget range from the percentiles
    alone hides the jump, which the outcomes show.
  - **By hand,** each window's spread had to come from the same
    simulations, or the 90th percentiles of longer windows need not even
    rise; the seeded streams gave that for free. As built, each window is
    worked out exactly on its own, so the percentiles rise with the
    window by construction.
- **The best policy, as built** (UC-7's: a calendar policy). The asker
  has the policy from `optimal_calendar_policy` and wants the range its
  budget should carry, as for the simpler policies.
  - **Why the other policies' method does not carry over.** Under age
    replacement every cycle of a new part has one distribution, so the
    counts are convolutions of it. Under a calendar policy a part put in
    at time `s` is next replaced as planned at a time `pi(s)` the policy
    fixes (the first opportunity at which it is at least the threshold),
    so cycles differ by when they start.
  - **How it is solved:** on a grid of the policy's own step, the parts
    put in about each grid time are kept by the counts so far: failures,
    and planned replacements by kind of opportunity (their prices
    differ). Those of a count pass their planned replacements to the
    count with one more of its kind, and their failures to the count with
    one more failure, so the counts are taken in order, none needing a
    sweep in time: a count's failures by cell are one convolution of the
    parts put in for each value `pi(s)` takes, cut there. Before the
    window nothing is counted, and the parts are followed event by event.
    A failure in a cell puts in half a part at each end of it (the
    trapezoidal rule), and each half keeps its side of the grid time:
    where a shut replaces a part of any age, one put in just before it is
    replaced at it and one put in at it or just after waits for the next,
    and more are put in before it, where the parts are old, than after.
    (The two sides taken together, half of each, common counts were 0.1%
    off.) Where a part put in later in a cell is too young for the shut
    that one put in sooner is replaced at, the cell is cut there. (A cell
    taken whole, by its middle, put the bearing's chance of two failures
    and four shuts in two years 0.13% off.) The step is halved until each
    chance settles, as under the other policies, and `precision` is
    theirs. A policy that replaces nothing by the windows' end runs the
    part to failure. Numerical; simulated with `method="simulate"` (each
    cycle's planned time asked of the policy, as a `RepairableRBD` asks
    it).
  - **The answer** (the policy worked out by `optimal_calendar_policy` for
    a shut every 180 days, the next in 21, at $100, a failure at $400):

    ```python
    plant = Opportunities([Opportunity("shut", period=180.0, offset=21.0)],
                          any_day=False)
    bearing.opportunity_cost = 100.0                  # its price at a shut
    best = bearing.optimal_opportunity_policy(plant)  # at a shut if >= 138 days
    spend = bearing.cost_distribution(1086.0, calendar=best, age=224.0,
                                      budget=1500.0)
    spend.mean, spend.percentiles, spend.probability_above_budget
    # 1090.0, [600, 1000, 1600], 0.150
    ```

    | Window (days) | Mean | 10% | 50% | 90% | By hand: mean |
    |---|---|---|---|---|---|
    | 82 | 132.7 | 100 | 100 | 100 | 133 |
    | 447 | 486.5 | 300 | 300 | 900 | 487 |
    | 813 | 845.8 | 500 | 800 | 1,400 | 846 |
    | 1,086 | 1,090.0 | 600 | 1,000 | 1,600 | 1,090 |

    Every percentile is the one by hand. Over 1,086 days the most likely
    outcomes are one failure and five shut replacements ($900, 26%) and
    six shut replacements alone ($600, 22%); `outcomes()` lists them by
    kind of opportunity, `{"failures": 1, "planned": {"shut": 5}, ...}`.
    Under half a second a window.
  - **Checks** (`test_maintenance_calendar_spread.py`): the figures by
    hand; an exponential life (no planned replacement pays, so the policy
    never replaces: Poisson failures in every window, within the
    precision); a part due at the next shut (`S(21)` of no event, then a
    replacement there); every chance over 400 days, down to 1e-12, to
    0.1% of itself against each part put in followed on its own; a policy
    that replaces at every stop against replacements on the stops' dates,
    for a life that wears out and one of which a tenth fail early; the
    method's own simulation, and a one-component `RepairableRBD` on the
    same policy simulated by its event loop (every probability within
    four standard errors; seeds repeat); a calendar
    of two kinds (each outcome priced by kind, the counts by kind adding
    up to the counts); the same probabilities in hours; JSON; refusals (a
    policy with `every`, one for another life; a policy worked out by
    integration has no grid, so only `method="simulate"`).
  - **Learned:** the calendar policy's spread is about as wide as every
    shut's (10% to 90%, $600 to $1,600 against $600 to $1,800) for a mean
    $65 lower; and, as with every shut, the steps decide it: a 90th
    percentile of $900 over 447 days is one failure on top of the planned
    shuts.

### UC-9: "What will the bearing cost in each of a run of consecutive windows from now, and how often does each outcome happen in each?"

(First asked by financial year, July to June, from 11 October 2026; the
windows here, 0 to 263, 263 to 629, 629 to 994 and 994 to 1,359 days
from now, are those years as Reliafy would turn them. Summing by
financial year is Reliafy's.)

- **Status:** built for one part under run to failure, age replacement,
  block replacement and a calendar policy such as UC-7's best:
  `NonRepairable.cost_by_window(ends, every, *, resets, age=,
  since_renewal=, calendar=)` and `WindowCosts`, numerical by default
  (`method="simulate"` as the check). A system's windows are simulated:
  `RepairableRBD.cost_by_window` and `CostByWindow` (#375) give each
  window's exact mean (the simulations' own where `expected_cost` refuses
  the diagram) and its simulated spread, outcomes and chance of
  exceeding a budget from one run. The answer by hand below (the best
  policy, simulated) is the check of the calendar policy's.
- **Who asks, and why:** the planner of UC-8, passing a budget on: each
  window's own spend, not the running total, and what could happen in
  it.
- **What they know:** UC-8's bearing, its state and the best policy of
  UC-7.
- **The answer:** the share of simulations with each outcome in each
  window (1,000,000 plain simulations; RePyability's own agree within
  about 0.3 points):

  | What happens in the window | Cost | 0–263 | 263–629 | 629–994 | 994–1,359 |
  |---|---|---|---|---|---|
  | No failure, one shut replacement | $100 | – | 0.9% | 1.2% | 1.5% |
  | No failure, two shut replacements | $200 | 70.7% | 59.1% | 58.6% | 58.2% |
  | One failure, no shut replacement | $400 | – | 0.5% | 0.7% | 0.8% |
  | One failure, one shut replacement | $500 | 22.1% | 27.2% | 26.9% | 26.4% |
  | One failure, two shut replacements | $600 | 3.0% | 2.9% | 3.2% | 3.5% |
  | Two failures, no shut replacement | $800 | 1.4% | 4.8% | 4.6% | 4.5% |
  | Two failures, one shut replacement | $900 | 2.5% | 3.5% | 3.6% | 3.8% |
  | Three or more failures, or two and both shuts | $1,000+ | 0.3% | 1.2% | 1.2% | 1.2% |
  | Mean (exact) | | $307 | $359 | $359 | $359 |

  The chance of more than $200 (any failure) is 29% in the first window
  and 40% in each full one; of more than $600, 4% and 9%.
- **How it was solved by hand:** as UC-8, at each window's end: the means by
  differencing `expected_cost(t, state=...)`, exact; each simulation's
  cost in a window as its cost to the window's end less its cost to its
  start, from one seed (`cost(...).samples`), so every window's outcomes
  are of the same histories.
- **Checks by hand:** no simulation spends less than $0 in a window; the
  simulated means agree with the exact ones within $4.
- **Learned:**
  - **Costs in steps need their outcomes, not percentiles.** Here the
    10th, 50th and 90th percentiles read $200, $200, $600, and hide that
    60% of full windows cost exactly $200: give each outcome and its
    share, and the chance of exceeding a budget.
  - **Ranges do not add.** The four windows' 90th percentiles sum to
    $2,300; the 90th percentile of their total is $2,000.
  - What RePyability could give: each simulation's cost in each of a run
    of windows, from one run (by hand it took a run per window's end).
- **How it is solved, as built:** each window from the process through
  every earlier one, exactly: the windows are dependent (a failure in one
  renews the part for the next), so a window's distribution is not that
  of a part started afresh at its start.
  - **Run to failure and age replacement.** What happens in a window
    depends on the past only through its first event: after it a new
    part is in, and the rest is UC-8's cycles of new parts. The first
    event is the part's in service at the window's start, put in at the
    last renewal before it: the part in now (never renewed), the last of
    the planned replacements' chain from now (no failure yet: an atom of
    known time and chance), or a renewal after a failure, spread by the
    renewal measure (the expected number of renewals by each time, the
    same sums of cycle totals as UC-8's counts). UC-8's formulas then
    give the window's counts with that first cycle.
  - **Block replacement.** The planned replacements in each window are
    known; the failures are the stretch run to failure from the last
    planned replacement before the window, seen from its start as above,
    then each stretch after a planned replacement in it, from new,
    independent.
  - **Outcome classes:** nothing; planned work only (no failure: known
    work at a known price); one failure; several failures (each whatever
    the planned work beside it). They are what a planner acts on (the
    failures are the unplanned spend and the crew call-outs), and the
    full table of counts is there beside them (`outcomes(window)`).
  - The whole span's own distribution is given too (`total`, UC-8's),
    since ranges do not add.
- **As built** (the bearing of UC-8 replaced at every shut, and run to
  failure, over the four windows):

  ```python
  years = bearing.cost_by_window([263.0, 629.0, 994.0, 1359.0], 180.0,
                                 resets=False, age=224.0, since_renewal=159.0,
                                 budget=600.0)
  years.mean, years.outcome_probabilities, years.probability_above_budget
  ```

  | Every shut | 0–263 | 263–629 | 629–994 | 994–1,359 |
  |---|---|---|---|---|
  | Planned only (two shuts, $200) | 70.8% | 61.3% | 61.3% | 61.3% |
  | One failure ($600) | 26.2% | 32.4% | 32.3% | 32.3% |
  | Several failures ($1,000+) | 3.1% | 6.3% | 6.3% | 6.4% |
  | Mean | $330.0 | $382.3 | $382.1 | $382.2 |
  | 10%, 50%, 90% | 200, 200, 600 | 200, 200, 600 | 200, 200, 600 | 200, 200, 600 |

  | Run to failure | 0–263 | 263–629 | 629–994 | 994–1,359 |
  |---|---|---|---|---|
  | Nothing | 24.6% | 15.9% | 15.7% | 15.7% |
  | One failure ($400) | 62.6% | 58.2% | 58.6% | 58.6% |
  | Several failures ($800+) | 12.8% | 25.9% | 25.7% | 25.7% |
  | Mean | $355.7 | $451.9 | $451.6 | $451.3 |

  Over the whole span, every shut costs $1,476.5 on average, 10% to 90%
  from $800 to $2,000, where the windows' 90th percentiles sum to $2,400;
  run to failure $1,710.5, $1,200 to $2,400 (the windows' sum: $3,200).
- **Checks** (`test_maintenance_window_outcomes.py`): an exponential life
  run to failure (independent Poisson(λ w) windows from any age, and the
  outcome classes' closed forms), and under block replacement (Poisson
  failures, the planned ones known, one at the end of a window falling in
  the next); for each policy, the windows' means adding up to the whole
  span's (to 2e-6), the total being UC-8's, each window's and each
  outcome row's chances adding up to 1, and the first window being UC-8's
  within the precisions; each window's expected failures and planned
  replacements against a one-component `RepairableRBD`'s
  `expected_events` differenced (another method, through the windows'
  dependence); the first window from an aged start, `R(a + e_1) / R(a)`;
  the simulation, window by window and in total, within four standard
  errors; units from 1e-6 to 1e6; JSON; the windows' input checks.
- **The best policy, as built** (`calendar=`, UC-8's method window by
  window: each window's counts start from the renewals the process
  brings to its start, uncounted before it):

  ```python
  years = bearing.cost_by_window([263.0, 629.0, 994.0, 1359.0],
                                 calendar=best, age=224.0, budget=600.0)
  ```

  | What happens in the window | Cost | 0–263 | 263–629 | 629–994 | 994–1,359 |
  |---|---|---|---|---|---|
  | No failure, one shut replacement | $100 | – | 0.9% | 1.2% | 1.5% |
  | No failure, two shut replacements | $200 | 70.8% | 59.0% | 58.6% | 58.2% |
  | One failure, no shut replacement | $400 | – | 0.5% | 0.7% | 0.8% |
  | One failure, one shut replacement | $500 | 22.1% | 27.2% | 26.9% | 26.4% |
  | One failure, two shut replacements | $600 | 3.1% | 2.9% | 3.2% | 3.5% |
  | Two failures, no shut replacement | $800 | 1.4% | 4.8% | 4.6% | 4.5% |
  | Two failures, one shut replacement | $900 | 2.4% | 3.5% | 3.6% | 3.7% |
  | Mean | | $306.9 | $358.7 | $358.9 | $359.0 |

  Every share is within 0.1 points of the million simulations by hand,
  and every mean within $0.3 of the exact means by hand. The chance of
  more than $600 is 4.1% in the first window and 9.5% in each full one;
  over the whole span the mean is $1,383.5 and its 90th percentile
  $2,000, where the windows' 90th percentiles sum to $2,300, as by hand.
  Checks (`test_maintenance_calendar_spread.py`): the means by hand; the
  windows' means adding up to the span's; the first window being
  `cost_distribution`'s; the outcome classes adding up to 1; the
  simulation, window by window and in total; the exponential's
  independent Poisson windows.

### UC-11: "My pump's seal is replaced at every 500-hour service and whenever it fails. It has run 340 hours, and the next service is in 160. What's the chance it fails before each service, what will failures and replacements cost over the next 944 running hours, and is replacing it at every service worth it?"

(It comes from Reliafy's side: the pump's on and off times give its
running hours, so the seal's age (340 h, since it went in at the last
service), how far the pump is into its service interval (340 of 500 h)
and, through the operating schedule, how many running hours lie ahead
(944 h to the end of the year, at 16 hours a weekday). Turning the
answers back into dates is Reliafy's too.)

- **Status:** built: `NonRepairable.renewal_forecast(window, every, *,
  resets, age=, since_renewal=)` and `RenewalForecast` (see *As built*).
- **Who asks, and why:** a planner whose part is renewed by the
  maintenance as well as at failures, so its risk starts again at each
  service: what is the risk before the next one, and is the plan right?
- **What they know:**
  - the seal's life in running hours, fitted in surpyval from the pump's
    history: a Weibull with a scale of 6,000 h and a shape of 2.2;
  - the plan: a new seal at every service, every 500 running hours on
    the pump's meter (block replacement: the services do not move when a
    seal fails), for $200; a new seal at a failure, at once, for $900;
  - the state: the seal is 340 h old, and the next service is in 160 h.
- **What they want back:** the chance it fails before each service, the
  expected failures, replacements and cost over the hours ahead, and
  whether the plan is worth it.
- **The answer:**
  - **Before the next service** (160 h): a **0.24%** chance it fails,
    `1 - R(500) / R(340)`.
  - **Before each later service:** a new seal goes in at each, so the
    chance is the same in every interval, **0.42%**, `1 - R(500)`.
  - **Over the next 944 running hours** (two services): **0.0078 failures
    expected, 2 seals at services, $407** ($7 of failures, $400 of
    planned seals).
  - **Without the replacements at services**, the same seal from 340 h
    would fail in those 944 h with a chance of 3.1% ($28 expected); over
    5,000 h, 54%.
  - **The plan is not worth it.** Renewing at every service costs $0.41 a
    running hour; the best age replacement (`NonRepairable(...,
    planned_cost=200, unplanned_cost=900).optimal_replacement_policy()`)
    replaces at about 3,180 h, for $0.12 a running hour. With services
    every 500 h, the natural policy is UC-7's: renew at a service only if
    the seal is older than some age.
- **How it is solved:** in running hours, by today's methods:
  - the chances: the life conditioned on the age, exact;
  - the expected failures, planned replacements and cost: a
    one-component `RepairableRBD` with a block replacement every 500 h
    (`"preventive": {"interval": 500, "policy": "block", "cost": 200}`),
    `replace_cost` 900, started from `NodeState(age=340, since_scheduled=340)`:
    `expected_events(944, state=...)` and `expected_cost(944, state=...)`,
    exact;
  - the long-run cost: its `expected_cost_rate()`.
- **Today (by hand):**

  ```python
  import surpyval as surv
  from repyability import NodeState, RepairableRBD

  life = surv.Weibull.from_params([6000.0, 2.2])            # running hours
  rbd = RepairableRBD(
      [("s", "seal"), ("seal", "t")],
      {"seal": {"reliability": life, "repairability": "instant",
                "replace_cost": 900.0,
                "preventive": {"interval": 500.0, "policy": "block", "cost": 200.0}}},
  )
  state = {"seal": NodeState(age=340.0, since_scheduled=340.0)}
  rbd.expected_events(944.0, state=state).node_failures      # {'seal': 0.0078}
  rbd.expected_cost(944.0, state=state).mean                 # 407.06
  1 - life.sf(500) / life.sf(340)                            # 0.0024, before the next service
  ```

- **Checks:** the expected failures over 944 h against a plain simulation
  of the seal and its services (0.0080 ± 0.0001, against 0.0078).
- **Proposed design (to agree with the maintainer):** a part's risk and
  costs under a plan that renews it, on the part, in model time, beside
  `failures`: the plan (renew every so many hours, keeping to the
  interval or resetting at each renewal) and the state (the part's age,
  how far into the interval), giving the chance of a failure before each
  of the next renewals, and the expected failures, renewals and cost
  over a window. It shares its open questions with UC-6's rework (the
  plan as arguments or an object, the state given explicitly).
- **Learned:**
  - **Renewal at each service resets the risk:** the chance before a
    service is small and the same each time, where without it the risk
    grows with the seal's age.
  - **The answer can show the plan is wrong:** here a renewal at every
    service costs over three times the best age replacement, which is
    the question to ask next (UC-7's shape, at services).
  - **History in, risk out:** Reliafy's history gives the age and the
    time since the last service in running hours, RePyability the risk
    and cost in running hours, and the schedule turns them into dates.

- **As built (UC-11):** `NonRepairable.renewal_forecast` takes the
  window, the service interval, `resets` (said every time, as for UC-6:
  `False` keeps the services to fixed times, block replacement; `True`
  starts each interval at the last renewal, planned or not), the age and,
  for fixed times, how far into the interval the part is. It gives the
  chance of a failure before each service (the first from the age, each
  later one from a part new at the service before: `1 - R(every)`), the
  expected failures, renewals and cost over the window (on fixed times, the
  sum of `NonRepairable.failures` over the stretches between services, each
  from new; resetting, a one-component `RepairableRBD`; exact either way),
  the same without renewals, the plan's long-run
  cost rate against running to failure and against the best age
  replacement, and `worth_it`. The seal's numbers above are the test:
  0.0024 and 0.0042, 0.00785 failures, 2 renewals, $407.06, 0.4076 a
  hour against 0.1198 at the best age, 3,179 h. Its expected failures
  match a seeded simulation of both plans (fixed and resetting) within
  four standard errors.

### UC-12: "The bearing is 200 days old. Replacing it now costs $150; a planned replacement any time costs $150 too, and one at a failure $400. Outages are scheduled in 150 and 330 days, at which replacing it costs $100. Do I replace it now?"

- **Status:** built: `NonRepairable.optimal_next_replacement(age,
  now_cost=, scheduled_outages=, policy=)` (see *As built*); `policy=`,
  the baseline as a `CalendarPolicy`, added by #348.
- **Who asks, and why:** a planner deciding on one part, today, from its
  age and the outages scheduled. The maintainer asked for this first, as
  the clean starting point for the shut questions (UC-7's policies are
  rules for every part; this is one decision for this part).
- **What they know:**
  - the part's life (UC-5's bearing: Weibull, scale 365 days, shape 2)
    and its age now;
  - the price of replacing it now (an outage today, an opportunity, or a
    planned job), of a planned replacement at any time, and of one at a
    failure;
  - the scheduled outages (shuts, turnarounds), each as a time from now
    and what replacing the part at it costs (Reliafy turns the dates
    into times).
- **What they want back:** replace now or not; what each choice costs;
  and the age at which replacing now becomes the best choice.
- **The choices**, for this part only: replace it now; keep it to one
  of the scheduled outages and replace it there; keep it to a planned
  replacement at a time between (the best time, found continuously);
  or run it to failure. In each, a failure first means a replacement at
  the failure price.
- **How it is solved:** each choice's expected cost until this part is
  replaced, less the value of the days it serves:

  `cost(u, price) = price · S(u) + failure · (1 - S(u)) - g · ∫₀ᵘ S`,

  where `S(u) = R(age + u) / R(age)` is the chance it is still working
  `u` from now, and `g`, the **baseline**, is what a day of the part's
  service is worth: the long-run cost a day of how the position is run.
  By default the age replacement's
  (`optimal_replacement_policy().cost_rate`, 1.117 a day for the
  bearing); given `policy=`, a `CalendarPolicy` (UC-13) or a
  `MaintenancePolicy`, its `cost_rate` (#348). Replacing now costs its
  price, and serves no days of this part. The best choice is the
  smallest.
- **Why the days are valued:** keeping the part means a new one, and
  every part after it, starts later; the days the old one serves are days
  a new one would otherwise serve, at the baseline's cost a day. Without
  `g`, a bearing 6 days old would be replaced: kept to the outage in 150
  days, 83% reach it ($100) and 17% fail ($400), $150 on average, as
  replacing now costs. With it, the 141 days it serves on average are
  worth 141 × 1.117 = $157.5, so keeping it costs -$7.5 against $150.
- **With no outages it is the textbook age replacement.** The best later
  replacement of a part of age *a* is at 297.6 - *a* days from now, and
  replacing now is the best from 297.6 days old: the optimal interval
  exactly. The baseline is that calculation's own cost rate: the optimal
  interval is the age at which a day's added risk, (400 - 150) × hazard,
  reaches it.
- **The answer:**

  | Choice | Age 100 | Age 200 | Age 300 |
  |---|---|---|---|
  | Replace now ($150) | 150.0 | 150.0 | **150.0** |
  | At the outage in 150 days ($100) | **55.3** | **110.0** | 154.7 |
  | At the outage in 330 days ($100) | 84.5 | 156.5 | 206.4 |
  | Planned, at the best time ($150) | 86.3 (in 198 days) | 133.9 (in 98) | 150.0 (now) |
  | Run to failure | 128.0 | 186.1 | 226.0 |

  At 200 days old: **keep it to the outage in 150 days**.

  Each later choice has its own break-even age, past which replacing now
  beats it; replacing now is the best once it beats them all:

  | Replacing now beats... | from age |
  |---|---|
  | running to failure | 133.3 days |
  | the outage in 330 days | 189.3 days |
  | the outage in 150 days | 288.4 days |
  | a planned replacement later | 297.6 days |

  So **replace now from 297.6 days old**, the optimal age (from 288.4,
  a planned replacement within days is cheaper by very little).
- **When cheap shuts keep coming, the baseline is the calendar policy's
  (#348).** With a shut every 180 days at $100 (UC-13's
  `optimal_calendar_policy`), a day of the bearing's service is worth
  0.990 rather than 1.117, so keeping it is dearer at every age and
  replacing now beats each later choice from a younger age. At 200 days
  old the outage in 150 days is still the best (124.6, against 150.0
  now, 178.5 at the outage in 330 days, 142.8 planned in 64 days and
  210.4 run to failure); the break-even ages:

  | Replacing now beats... | from age, age replacement's rate | with the shuts' |
  |---|---|---|
  | running to failure | 133.3 days | 86.4 days |
  | the outage in 330 days | 189.3 days | 153.0 days |
  | the outage in 150 days | 288.4 days | 256.1 days |
  | a planned replacement later | 297.6 days | 263.9 days |

  So with the shuts kept coming, **replace now from 263.9 days old**.
  The policy of a calendar with no opportunities (replacement on any
  day at the planned price) is age replacement, and gives the answer
  above: its rate is exact for its grid, and the break-even ages agree
  to 1e-4 days.
- **As built:**

  ```python
  import surpyval as surv
  from repyability import NonRepairable

  bearing = NonRepairable(
      surv.Weibull.from_params([365.0, 2.0]),
      planned_cost=150.0, unplanned_cost=400.0,
  )
  found = bearing.optimal_next_replacement(
      200.0, scheduled_outages=[(150.0, 100.0), (330.0, 100.0)]
  )
  found.best              # the outage in 150 days, 110.0
  found.now               # False
  found.choices           # now, each outage, planned (in 97.6 days), failure
  found.replace_from_age  # 297.6: replacing now beats every later choice
  found.cost_rate         # 1.117 a day: the baseline

  from repyability import Opportunities, Opportunity

  bearing.opportunity_cost = 100.0       # its price at a shut
  shuts = bearing.optimal_opportunity_policy(
      Opportunities([Opportunity("shut", period=180.0)])
  )
  found = bearing.optimal_next_replacement(
      200.0, scheduled_outages=[(150.0, 100.0), (330.0, 100.0)],
      policy=shuts,
  )
  found.cost_rate         # 0.990 a day: the shuts' policy's
  found.replace_from_age  # 263.9
  ```

  - **The maintainer's choices:** the name (`optimal_replacement_policy`
    is the rule for a part in general, a hypothetical one, and
    `optimal_next_replacement` the next replacement of the one in
    service); the outages as `scheduled_outages`, (time from now, price)
    pairs and nothing else; and the baseline the optimal policy: the
    replacement policy's, or the policy given (`policy=`, a
    `CalendarPolicy` or a `MaintenancePolicy`; its cost rate alone is
    refused, naming the policy to give; #348). A first version also
    took the regular shuts (`shut_every=`, `shut_cost=`) to value a day
    at `replacement_policies`' best (0.990 a day with shuts every 180
    days, which moves the break-even against the outage in 150 days to
    256 days): that doubled up on the outages, and assumed what comes
    after the listed ones; UC-13's calendar policy now says what the
    shuts are worth, and the outages listed stay the ones scheduled.
  - `now_cost` is the planned price unless given (an outage today, or a
    chance while the machine is apart, is cheaper). **A planned
    replacement is one later than now** (from the 0.14 persona review):
    where no later time beats replacing at once (a part past its
    optimal age), replacing at once is replacing now, at `now_cost`, so
    the planned choice is then replacing now (time 0, at `now_cost`,
    never the planned price at time 0 that `now_cost` contradicts),
    `now` is True exactly when the best choice is at time 0, and
    `replace_from_age` follows. A part 400 days old with `now_cost=500`
    runs to failure (254.5, against 500 now, from no age); with
    `now_cost=100` it is replaced now. A planned replacement with a
    lead time is a scheduled outage at that time.
  - **Each choice's break-even age** (`ReplacementChoice.break_even_age`)
    is the youngest at which replacing now a part that works costs no
    more than it, up to the age a new part reaches with a chance of 0.1%;
    `replace_from_age` is the largest. A planned replacement's best time
    is the cheapest of the few ages worth waiting for and of running to
    failure (then its time is `inf`). Those ages are the same whatever
    the part's age: they are found once, working back over ages spaced to
    the life, 50 a decade with its knots, and refined.
  - **Lives:** those with a survival function in closed form (surpyval's
    parametric distributions, mixtures, degradation processes); a
    non-parametric estimate or a `StandbyModel` is refused. A new part
    (age 0) may be dead on arrival; one of any other age works. Where
    some units never fail, the costs are the same at a discount. With
    none, sooner or later a unit that never fails is in, so the baseline
    is 0 and running to failure is the best at every age: it costs
    `cu (1 - 1 / R(a))`, less than a new part by what a unit that fails
    before `a` costs.
  - **Checks** (`test_maintenance_next.py`): the figures above; with no
    outages, the best planned time is the optimal age less the part's,
    and replacing now the best from the optimal age (to 1e-4); every
    choice against a plain simulation of it, at either baseline; the
    policy of a calendar with no opportunities gives the default's
    answer (to 1e-3), the shuts' policy the figures above, every choice
    dearer and beaten younger, and a break-even age is where the choice
    costs what replacing now does; the age replacement policy given is
    the default; a cost rate, a calendar or anything but a policy is
    refused; an exponential life (each
    outage's cost `price · exp(-λu)`, running to failure 0 and best);
    a planned replacement at once is replacing now, at `now_cost` above
    and below the planned price, and `now` is True exactly when the
    best choice is at time 0; a
    cheaper chance now breaks even younger; the answer the same in days
    and in hours; JSON; the input checks; a long life in hours and one
    of two modes against sums written out; units dead on arrival and
    units that never fail, with a discount and without, against the
    costs counted unit by unit.
- **Learned / open questions:**
  - It is a break-even age for each later choice, as the maintainer
    framed it: the decision is "replace now" once the part is older than
    the largest.
  - **Still to check:** the decision against the timeline calculation
    (the best decision for every age and day, worked back from past the
    last scheduled outage), to measure what valuing a new part the same
    whenever it is fitted leaves out.

### UC-13: "Replacing the bearing costs 1 in the annual shut, 2 in a quarterly shut, 3 at a weekly stop, 4 on any other day and 20 at a failure. What is the best replacement policy in the long run?"

- **Status:** built (the maintainer's brief, "long-run optimal replacement
  policy over an outage calendar"): `NonRepairable.optimal_calendar_policy`,
  `calendar_policy_cost`, `Opportunity`, `Calendar`, `CalendarPolicy`.
  Since UC-45 (0.20) the prices come with the part, and the names are
  `optimal_opportunity_policy`, `opportunity_policy_cost` and
  `Opportunities` (the old ones deprecated, with the same numbers).
  Decisions to take or verify: `repyability/maintenance/CALENDAR_DECISIONS.md`.
- **In the 0.20 API:**

  ```python
  plant = Opportunities([
      Opportunity("weekly", period=7.0),
      Opportunity("quarterly", period=91.0),
      Opportunity("annual", period=364.0),
  ])                                         # any_day=True: 4 on any other day
  bearing = NonRepairable(
      surv.Weibull.from_params([1000.0, 2.5]),
      planned_cost=4.0, unplanned_cost=20.0,
      opportunity_costs={"weekly": 3.0, "quarterly": 2.0, "annual": 1.0},
  )
  policy = bearing.optimal_opportunity_policy(plant)   # 0.006943 a day
  bearing.opportunity_policy_cost(plant, {"annual": 0.0})
  ```
- **Who asks, and why:** a reliability engineer setting a part's
  replacement rule in a plant whose shuts make replacing cheap at some
  times and dear at others. Age replacement assumes one planned price at
  every moment; here the price depends on the time.
- **What they know:** the part's life (Weibull, scale 1000 days, shape
  2.5); the shuts, each with its period, offset (or dates) and price; the
  price on any other day (or none); the price at a failure.
- **What they want back:** the long-run cost a day and what it is made
  of (replacements and cost by kind of shut, and failures), which shuts
  the policy uses and the age from which each replaces, when the unit in
  service will be replaced, and what simpler rules cost.
- **How it is solved:** the state is the time and the age; dynamic
  programming on a grid (relative value iteration over a periodic
  calendar's cycle, exact for the grid; a long finite horizon otherwise),
  integration between opportunities in continuous time (no replacement on
  any day), and, for a cycle too long to sweep, the cost rate sampled over
  times of the cycle, each a window solved exactly.
- **The answer:** 0.006943 a day (25.27 over ten years); the annual shut
  replaces a unit of 88 days or more, the quarterly shuts one of 222, 324
  and 574 days (the last a quarter before the annual), the weekly stops
  older ones still, and no unit kept reaches the age the dearer day would
  replace it at. Every annual shut costs 25.48 over ten years, age
  replacement on any day 50.41, running to failure 82.05.
- **Checks** (`test_maintenance_calendar.py`,
  `test_maintenance_calendar_methods.py`): age replacement with no
  opportunities (to 1e-5); the cycle's rate against a long horizon's
  (to 1e-6); the policy simulated plainly (within 2 standard errors); the
  phase effect; skipping a young unit; the policy over 10, 20 and 40
  years (the same) and 5 (within 10 days); the simple policies; a life
  whose replacing ages are no threshold (flagged); repeated plans against
  the periodic calendar; integration against the grid, the daily limit
  (age replacement to 1e-6) and long gaps; sampling against the exact
  rate, a co-prime calendar, its determinism; the routes; units.
- **Learned:**
  - The brief's recursion renews a failed unit at the next step, low by
    about half a step a failure (1.7e-4 for this bearing at a step of a
    day). Renewing it half a step on average (as new or a step old, half
    each) makes the error second order (1.3e-7).
  - **The grid finds the ages; what they cost is worked out apart**
    (`_rule_cost.py`, `test_rule_cost.py`). A stop laid at the grid time
    nearest it makes a part old enough, or too young, that is not: up to
    0.6% of the cost at stops on real dates, and 0.36% for a life of shape
    0.7, whose failures crowd the start of a step. A part's future depends
    only on when it was put in, so a rule's cost is one equation in one
    function of time, with the stops at their own times: exact to about a
    part in a million, in hundredths of a second. The best rule is found
    from each rule's own values (Howard's policy iteration) rather than by
    sweeping the cycle until it settles: stops every 153 days for a part
    that hardly wears took minutes, and take a tenth of a second.
  - At prices like these the annual shut does nearly all the work: the
    quarterly and weekly stops matter only for a unit a failure renewed
    early in the year, so a calendar with a dearer failure (40) is the
    one that tells the methods apart.
  - **What the policy does, rather than a threshold for every time** (the
    maintainer, after seeing it used): `threshold(t)` and `replace(t,
    age)` were dropped as of no use (most times' thresholds, the weekly
    stops' and the dearer day's, are never reached). In their place:
    `replacement_rates` and `cost_rates` by kind (the long-run chance of
    each step's replacement, forward from a new unit until the ages at a
    cycle's start settle; exact for the grid, the costs summing to the
    cost rate to 1e-11, and for the quadrature with integration);
    `schedule()` gives each shut's long-run chance of a replacement (0 for
    a shut never used); and `next_replacement(age, now)` says when the
    unit in service will be replaced, at which shut and price. For the
    plant: 0.962 replacements a year at the annual shut, 0.078 failures,
    no other kind used.
  - **From the 0.14 persona review** (a planner using the bearing of
    UC-12, with shuts every 180 days at 100):
    - **The step is sized from the periods, not the offsets.** A shut at
      an offset of 0.1234 days (three hours into the day, what a date
      turned into model time gives) had the step sized from the gcd of
      the period and the offset, 1/5000, far below the life's step, so
      the life-sized step was taken, which does not divide 180: the
      calendar lost its period, `"auto"` sampled it (57 s for 0.5 s,
      the cost rate 0.04% off, no period) and the schedule drifted
      (0.0, 180.17, 360.03). The step is now a whole fraction of the
      periods (and a plan's repeat), the offsets and dates on it too
      only where that keeps it near the life's; an offset off the grid
      is laid at the grid time nearest it (within half a step, with the
      warning), and the policy is the aligned calendar's: the same step,
      cost rate, thresholds and chances, `dp`, exact, period 180.
    - **`"auto"` says when it samples** (the cycle has more than 20,000
      steps; `mc_samples` sets the cost), and the docs say that a
      sampled policy's rates by kind and the schedule's chances are
      estimates from a unit run in with no standard error (they move by
      some 10% between seeds at 8 samples); only `cost_rate_se` has one.
    - **A calendar allowing no planned replacement is refused**
      (`Calendar()` on a part with no `planned_cost`, or
      `Calendar(anytime=None)`), as `optimal_replacement_policy` refuses
      with no costs, rather than return running to failure.
    - **A unit past the oldest age worked out is replaced at the next
      opportunity** (`next_replacement(5000.0, now=0.0)` gives the shut
      at 0, not `inf`): it is past every threshold.
    - **The policy carries the life it was worked out for** (`life`, its
      saved form), and a `RepairableRBD` component with another life is
      refused, naming both: a policy worked out for the Weibull(1000,
      2.5) bearing given to the Weibull(365, 2) one simulated at a cost
      rate 19% off the one worked out for it, silently.


### UC-43: "Our shuts are on real dates: every Saturday, the first Tuesday of November, two turnarounds, and the truck's service every 15,000 km. What is the best rule for this part, on those dates, and how was it worked out?"

- **In the 0.20 API** (the prices on the part, UC-45): the plant of
  the answers below is

  ```python
  plant = Opportunities(
      [
          Opportunity("weekly stop", Recurrence.weekly("Sat"), duration="8h"),
          Opportunity("quarterly shut", Recurrence.monthly(
              weekday="Sunday", nth=1, every=3, anchor="2026-12-06"),
              duration="1d"),
          Opportunity("annual shut", Recurrence.yearly(
              month="November", weekday="Tuesday", nth=1), duration="3d"),
          Opportunity("turnaround", dates=["2027-03-03", "2028-09-09"],
                      duration="14d"),
      ],
      time_zone="Australia/Brisbane",
  )
  pump_bearing = NonRepairable(
      surv.Weibull.from_params([20_000, 2.5]),
      planned_cost=4.0, unplanned_cost=40.0,
      opportunity_costs={"weekly stop": 3.0, "quarterly shut": 2.0,
                         "annual shut": 1.0, "turnaround": 0.5},
  )
  pump_bearing.optimal_opportunity_policy(
      plant, method="averaged", plan=shifts, now="2026-11-16",
      unit="hours", age=3100,
  )
  ```

  and Example 6 is `optimal_opportunity_policy(Opportunities(),
  unit="days")` for a part with `planned_cost=1`.
- **Status:** built (as `Opportunities` and `optimal_opportunity_policy`
  since UC-45; the 0.19 names below went in 0.21):
  `Shutdowns([Shutdown(...)], any_day=, time_zone=)`,
  `NonRepairable.optimal_calendar_policy(site, plan=, now=, readings=,
  age=, unit=, method=, horizon=, discount=, failure_timing=)` returning a
  `ShutdownPolicy`, `Shutdowns.route(...)` (a `ShutdownRoute`),
  `calendar_policy_cost(site, rule, ...)` (a `RuleCost`),
  `optimal_next_replacement(age, site=, ...)` (a
  `NextReplacementOnDates`), `cost_distribution(until=, policy=)` and
  `cost_by_window(dates, policy=)`, `Shutdowns.on_diagram(start, end)`
  for a `RepairableRBD`'s outages, and a `ShutdownPolicy` as a diagram
  component's `"calendar"` policy.
- **Who asks, and why:** UC-13's engineer, whose shuts are not periods
  in the part's clock but rules on dates ("every Saturday", "the first
  Tuesday of November"), one-off dates, plain periods, or a use ("every
  15,000 km or 6 months"); and the planner who keeps the site's shuts as
  one record that gives the diagrams their outages too. UC-40 laid one
  rule's dates on the part's clock as given times; that answered the
  policy but said nothing about the assumption a plan of given dates
  makes past its end (it was repeated), and kept the diagram's outages
  (`shutdown_spec`, UC-41) a separate record.
- **What they know:** the part's life (in calendar time, operating hours,
  km, landings: one clock); its failure price (`unplanned_cost`, always:
  the site prices only planned replacements); each shut's rule and price
  (and duration, for diagrams); the price of a planned replacement on any
  other day, or none; how the equipment runs (a `DutyPlan`), the meters
  now, the day answers count from.
- **What they want back:** the best rule ("replace at the annual shut if
  older than ..."), its cost a year (or its net present cost to a
  horizon), how it was worked out in words, the next replacement of the
  part in service as a date, the schedule of planned replacements by
  date, the replacements a year by kind, and what simpler rules cost.
- **How it is solved:** the shuts are laid on the part's clock (calendar
  time since `now`'s midnight in the life's unit, or a meter of the plan's
  forecast), over 28 years ahead (after which weekdays fall on the same
  dates again). Whether they *truly repeat in that clock* is checked on
  those model times (the fewest shuts `p` after which each is a fixed
  length on, within 1e-9, seen at least twice over), not assumed from the
  rule. Four routes, the result naming its route, solver and measure:
  1. **exact**: the shuts repeat on a cycle short enough to work out in
     about a minute (the estimate: relative value iteration's steps at
     about 12 µs a step and 5.5 ns an age): UC-13's calendar policy over
     the shuts as a repeating calendar (a kind with several shuts a
     cycle, as Saturdays on weekday shifts are not, is laid as one
     opportunity a shut), on the grid (`failure_timing="half_step"`) or
     by UC-13's quadrature (`"exact"`). A use on the life's own meter is
     exact whatever the duty: its shuts fall every 15,000 km in the
     gearbox's km.
  2. **a long cycle**: refused without `method="exact"` (said
     beforehand, with the time) or `method="sampling"` (UC-13's sampled
     windows, with the standard error).
  3. **averaged** (`method="averaged"`): the renewal-reward formula with
     each kind's timing spread evenly within its usual gaps: with
     thresholds `a_k` a kind and `a_0` for any other day, the planned
     replacement comes at `P = min(a_0, min_k a_k + U_k)`, `U_k` the
     equilibrium residual of kind `k`'s gaps (density `Pr(G_k > x) /
     E[G_k]`, the gaps those the rule gives in the part's clock over 28
     years), independent. Fixed dates are never averaged (5).
     Then a cycle lasts `∫ R Q`, kind `k` replaces with `∫ R q_k`, any
     other day with `R(a_0) Q(a_0)`, a failure the rest: integrals of `R`
     times piecewise polynomials, by Gauss-Legendre on the pieces (the
     closed form). The thresholds minimise the rate (each in turn over a
     scan and Brent's method, against never; then Nelder-Mead). After
     Dekker & Dijkstra (1992), NRL 39(2):175-190, and Dekker & Smeitink
     (1991), EJOR 53(1):46-63. With no shuts it is plain age replacement,
     route 1.
  4. **horizon** (`horizon=`, `discount=`, both required, 0% allowed;
     never refused, and named with a ready value by every refusal, UC-44):
     the backward dynamic programme over the real shuts to the horizon,
     each grid step discounted by the calendar time it spans (or UC-13's
     quadrature, each gap discounted at its own rate); the policy is
     worked out again to a horizon at least 5 years (or 3 life spans)
     later, and the first decision that differs is named: from about then
     on, decisions depend on where the horizon ends.
  5. **dated then long run** (`"dated_then_long_run"`, the default where
     a kind has fixed `dates=` from now on, or `dated_until=` is given;
     a decision of 15 Nov 2026): a dated window from now to the last
     fixed date (or `dated_until`), in which every shut, the recurring
     kinds' too, is on its real dates, so fixed dates and rules combine
     freely; after it only the recurring shuts remain (a kind with
     `then_every="4 years"` recurring at that gap from its last date),
     and their long-run average, by the route they take on their own
     (1-3, `method` applying to them, a choice asked for as there; with
     none recurring and no other day, running to failure), values
     everything beyond. Undiscounted, the long run's cost a year adds the
     same to every choice in the window, so the window's decisions turn
     on its relative values: the backward programme of 4 at 0%, over the
     recurring shuts on their real dates past the window's end, run on 5
     years (or 3 life spans) and doubled until two runs give the window
     the same decisions (to a grid step and 0.1%). After the window a
     part is replaced by the long run's own rule. `cost` is the long
     run's a year, `dated_cost` the expected cost to the window's end,
     and the rule is in two phases (`rule.dated`: each fixed date's own
     threshold). Fixed dates all before now are left out. With
    `discount=` and no horizon (UC-44) the window and its run-on are
    discounted (the programme of 4 at that rate), so what lies past the
    window is valued by the recurring shuts' discounted long run, not by
    undiscounted relative values; `cost` is then the long run's
    equivalent annual cost and `dated_cost` the present value to the
    window's end.

  Results are dated through the layout: a shut's own date, a planned
  replacement on any other day at the first moment the part's clock
  reaches its time.
- **The answers, by hand** (the part Weibull(1000, 2.5) days, planned 1,
  failure 5, unless said):
  - Example 1, no site: 493.05 days, 0.003462 a day (the textbook;
    `optimal_replacement_policy`). Example 6, `Shutdowns([], any_day=1)`:
    route 1, closed form, **493.05 days and 0.0034620 a day**, $1.26 a
    year.
  - Example 2, a monthly stop every 30 days, no other day: the same
    as UC-13's `Calendar([Opportunity("m", 1, period=30)],
    anytime=None)`: **0.0034635 a day** ($1.27 a year), replace at a stop
    once **478.3 days** old. Averaged (one kind, equal gaps): 0.0034628,
    within 0.02% (see *Learned*).
  - UC-13's quarterly (91 days, 3) and annual (364 days, 1) shuts at a
    failure price of 20, laid from 16 November 2026: route 1,
    **0.0069430 a day**, UC-13's own figure; by quadrature 0.0069430
    (1.6e-6 apart). To 2046 and 2066 at 0%: net present costs 49.84 and
    100.68, so 0.006959 a day between them (0.2% from route 1: the two
    horizons end at different points of the 364-day cycle), and decisions
    in the first 18 years are the same either way.
  - The 7, 93 and 400-day shuts at 3, 2 and 1, any other day 4, failure
    40, the part Weibull(1000, 5): one cycle is 260,400 days; exactly
    (method="exact", 15 s) **1.2801 a year**; sampled, 48 windows, 1.2766
    ± 0.0192 and 1.2588 ± 0.0176 (seeds 2 and 3).
  - The plant (Mon-Fri 06:00-22:00 in Brisbane, the bearing Weibull(20,000
    h, 2.5), failure 40, aged 3,100 h on 16 November 2026; a weekly stop on Saturday at 3, a
    quarterly shut on the first Sunday of every third month at 2, the
    first Tuesday of November at 1, turnarounds on 3 March 2027 and 9
    September 2028 at 0.50, any other day 4): the route check gives the
    dated window to 9 September 2028 and refuses to choose the long run
    (the quarterly shut falls 84 to 98 days apart, the annual 364 or 371).
    Averaged long run: **$1.90 a year** after the window (the recurring
    shuts' own figure); in the window replace at the turnaround of 3
    March 2027 if older than 1,534 h and at that of 9 September 2028 if
    older than 796.6 h; after it at the annual shut if older than 1,949
    h; the part in service next at the turnaround of 3 March 2027, 4,332
    h old; $3.31 expected to 9 September 2028. To 16 November 2036 at 7%:
    $12.30, the turnaround of 3 March 2027 next, then the annual shuts,
    decisions from about 29 May 2034 depending on the horizon. (Before 15
    Nov 2026 the averaged route took the two turnarounds as one every 18
    months: $1.50 a year, all at turnarounds that stop after 2028.)
  - The truck (Example 4: 400 km a day, the gearbox Weibull(180,000 km,
    2.2), failure 40,000, the service every 15,000 km or 6 months at 9,000,
    any other day 14,000, the odometer at 212,000 km): route 1 whatever
    the 6-month limit, which never bites at 37.5 days a service; replace
    at a service once 88,878 km old, $26,113 a year; services on 18
    December 2026, 25 January, 3 March, 10 April, 17 May 2027 (every 37.5
    days). At 50 km a day the 6-month limit always bites, and the
    services repeat every 9,131 km in the gearbox's clock: still route 1.
- **Checks** (`test_maintenance_shutdowns.py`): route 1 against the
  textbook (no shuts; a shut every day; one kind against UC-13's
  `Calendar`); sampling within its error of exact on 7/93/400; averaged
  against exact on one kind with equal gaps, its statement listing every
  kind with its gaps, and its formula against a plain simulation of its
  own assumption; the horizon to a long one at 0% against route 1's rate,
  its early decisions the same for 10 and 20 years, grid against
  quadrature; one record moving both a diagram's outages and the policy's
  opportunities; every refusal with its wording; saving and loading; the
  old model-time API unchanged. The dated window
  (`test_maintenance_shutdowns_dated.py`): the plant's turnarounds before
  September 2028 and annual shuts after; the long-run figure the
  recurring shuts' alone; the window's decisions those of a horizon 40
  years out at 0%, and by quadrature close to the grid's; a monthly rule
  with two fixed dates the same as all of them fixed dates; `then_every`
  the same as adding the recurring kind; the route check's words; the
  part in service seeing the turnarounds ahead; `dated_until`.
- **Learned:**
  - **"Averaged equals exact when the gaps are equal" holds closely for
    one kind, not exactly, and not for several.** The averaged formula
    takes each part as meeting the shuts at a random phase; on a truly
    repeating calendar a part fitted at a shut meets the next at a fixed
    phase, and kinds that coincide (a quarterly shut on the annual) are
    not independent. One kind every 30 days: 0.0034628 against 0.0034635
    (0.02%); UC-13's quarterly and annual shuts: 0.0071122 against
    0.0069430 (2.4%). So the averaged route says its assumption on every
    result, and is offered only by request.
  - **Averaging one-off dates over their gaps was too strong an
    assumption, so it went.** Two turnarounds 18 months apart were
    averaged as a turnaround every 18 months; at $0.50 the averaged rule
    replaced only at turnarounds, which stop after the second. Since 15
    Nov 2026 fixed dates take the dated window (route 5): the turnarounds
    as they come, then the recurring shuts' long run, with no horizon or
    discount to choose.
  - **The short-cycle limit is about work, not years.** 7/93/400 days is
    a 713-year cycle, but on a day's grid it is about 50 s of work for the
    textbook part (route 1, by the one-minute limit) and longer for a
    part needing a finer grid (route 2). The route check gives the
    estimate either way.
  - **A time zone with daylight saving breaks "repeats" for a life in
    calendar time:** a weekly stop at midnight is 167 or 169 hours apart
    across the changes. The route says so; `time_zone=None` takes clock
    times as they are, if that is what is meant.


### UC-44: "Money spent later is worth less to us (7% a year). What replacement age, or rule at our shuts, is cheapest in the long run at that rate?"

- **Status:** built.
- **In the 0.20 API:**

  ```python
  stops = Opportunities([Opportunity("stop", period=28.0)], any_day=False)
  part = NonRepairable(surv.Weibull.from_params([1000.0, 2.5]),
                       unplanned_cost=20.0, opportunity_cost=3.0)
  part.optimal_opportunity_policy(stops, discount_rate=math.log(1.07) / 365.25)
  site = Opportunities([Opportunity("stop", Recurrence.every(4, "weeks", "2026-11-21"))],
                       any_day=False)
  part.optimal_opportunity_policy(site, unit="days", now="2026-11-16", discount=0.07)
  # Where nothing repeats exactly, a horizon (the refusal names one):
  part.optimal_opportunity_policy(stops, discount_rate=math.log(1.07) / 365.25,
                                  horizon=112000)
  part.optimal_opportunity_policy(site, unit="days", now="2026-11-16",
                                  discount=0.07, horizon="2333-11-16")
  ```
- **Who asks, and why:** a reliability or maintenance engineer whose
  finance team discounts costs: the long-run cost rate (UC-13, age
  replacement) treats a dollar in ten years as a dollar now, which
  replaces earlier than their own figures would.
- **What they know:** the part's life and prices, as for age replacement,
  UC-13 or UC-43, and a discount rate: continuous, per unit of the
  life's time (`discount_rate=`) in model time; yearly (`discount=`,
  0.07 for 7%) on a site's real dates, as a horizon takes it.
- **What they want back:** the age, or the rule at each shut, with the
  least equivalent annual cost (EAC), that cost, and the present value
  of every replacement from now on, forever (`npv`); the undiscounted
  long-run figures of the rule chosen (`cost_rate`, the rates by kind)
  stay beside them.
- **How it is solved:**
  - **Age replacement** (Fox, 1966): `EAC(T) = [cu (1 - exp(-r T) R(T) -
    r M(T)) + cp exp(-r T) R(T)] / M(T)`, `M` the integral of `exp(-r t)
    R(t)` to `T` (the cost rate at `r = 0`), scanned on a log grid of
    ages by the trapezoidal rule up to where the part has all but surely
    failed or a cost is discounted to `exp(-40)`, the best refined by a
    bounded search on the cost by quadrature (`age_replacement_value`'s);
    against running to failure, `cu (1 - r M) / M` with `M` to infinity.
    A non-parametric estimate is scanned on its own grid.
  - **A calendar in model time**, periodic, short cycle: each rule's own
    discounted values give the next (`_rule_cost.best_rule`), each grid
    step discounted by `exp(-r step)` (or each gap of the quadrature at
    `r`). `npv` is a new part's at time 0, and the rule so chosen is priced
    undiscounted too.
  - **A site:** `discount=` with no horizon takes the exact routes
    discounted (the yearly rate as `ln(1 + d)` over the part's units a
    year), plain age replacement on any day by Fox's formula, and the
    dated window discounted with the recurring shuts' discounted long run
    after it (UC-43, route 5). `cost` is the EAC a year, `ln(1 + d)`
    times `npv`.
  - **The rule (the maintainer, 16 Nov 2026): "Exact by default; refuse
    what can't be done exactly; `horizon=` never refuses."**
    - **Exact by default:** with no `horizon=`, the exact repeating
      cycle's answer, discounted or not, wherever the opportunities
      repeat within `MAX_CYCLE` steps (the routes above, unchanged).
    - **Refused, with a ready answer:** a cycle longer than `MAX_CYCLE`,
      given dates in model time, shuts that drift on real dates, a duty
      plan, sampling or averaged gaps with a discount, and pricing a rule
      where nothing repeats. Each refusal names a horizon worked out from
      the inputs: with a discount, where costs are discounted to under
      one part in a billion (`ln(1e9) / ln(1 + d)` years, 307 at 7%: from
      16 Nov 2026, `horizon='2333-11-16'`; in model time `ln(1e9) / r`,
      rounded up to three figures: 112,000 days at 7% a year); with none,
      the full cycle and three of the part's life spans (at most two
      million grid steps). Where sampling applies (undiscounted) it names
      `method='sampling'` too.
    - **`horizon=` never refuses for those reasons:** a backward sweep
      from the horizon (`_horizon.backward`, `_replacement._sweep` with
      each step discounted), on the real dates (through a duty plan's
      forecast) or in model time (`horizon=` a number, with
      `discount_rate=`; given dates as they are, nothing assumed after
      them). It gives the net present cost (`npv`, or a site's `cost`)
      and the equivalent annual cost (`eac`: `r NPC / (1 - exp(-r H))`);
      undiscounted, the total to the horizon (and it over `H`).
    - **A given rule** (`opportunity_policy_cost(..., discount_rate=)`
      in model time, `discount=` on a site, a site's `compare()`) is
      priced over the exact discounted long run as the optimiser's is,
      with the decisions fixed (`_discounted_values(fixed=)`, or the
      quadrature's); where nothing repeats, the rules above.
    - **`method="auto"`** in model time sampled a cycle too long to
      sweep, undiscounted, with a `FutureWarning` in 0.20; from 0.21 it
      refuses, naming the ready horizon and `method='sampling'`.
    - **`optimal_next_replacement`** with a discounted policy discounts
      its own choices at the policy's rate, its baseline the policy's
      EAC (`_next`): each choice's present value and the policy's after
      it, less the policy's from now, `price e^(-ru) S(u) + cu (1 -
      e^(-ru) S(u) - r M(u)) - EAC M(u)`, `M(u) = ∫₀ᵘ e^(-rt) S(t) dt`;
      at rate 0, the undiscounted cost as before.
  - **The five cases once refused, before and after** (7% a year;
    `A_DAY = ln(1.07) / 365.25`):
    - (a) shuts every 7, 93 and 401 days at 3, 2 and 1, any day 4,
      failure 40, Weibull(1000, 5), `discount_rate=A_DAY`: refused ("give
      opportunities whose periods share a shorter cycle, or ... a site");
      now refused with `horizon=112000`, and with it NPC 18.31, 1.239 a
      year, the next replacement at the 401-day shut (4.7 s).
    - (b) given model-time dates [100, 400] at 1, any day 4, failure 20,
      Weibull(1000, 2.5): refused ("give its shuts as a site"); now
      `horizon=112000`: NPC 69.84, 4.73 a year.
    - (c) an annual shut on the first Tuesday of November (364 or 371
      days apart) at 1, failure 20, `discount=0.07`: refused ("give
      horizon= with discount="); now with `horizon='2333-11-16'`: $36.69
      to then, $2.48 a year, replace at the shut if older than 89.6 to
      91.4 days, next on 2 November 2027.
    - (d) a stop every 4 weeks on `DutyPlan(Shifts("Mon-Fri", "06:00",
      "22:00"))`, the bearing Weibull(20,000 h, 2.5), failure 40:
      refused (steady pace); now `horizon='2333-11-16'`: $25.60, $1.73 a
      year, at a stop from 3,815 to 3,833 hours.
    - (e) pricing `{"annual shut": 400}` at (c)'s site: refused ("not yet
      at a discount over the long run"); now refused only because the
      shut drifts, with `horizon='2333-11-16'`: $61.03, $4.13 a year. On
      the 28-day stop, which repeats, it is priced exactly: `{"stop":
      419}` at $4.22 a year, the optimiser's own EAC to 1e-9.
- **Horizon against exact** (the 28-day stop below, model time): the
  horizon's EAC a year 4.0275 at 10 years, 4.1521 at 20, 4.2100 at 50,
  4.21625 at 100, 4.2164614 at 200 and 4.2164617 at 307 (the ready
  horizon), against the exact 4.2164617 (gaps 4.5%, 1.5%, 0.15%, 5e-5,
  6e-8, 3e-11); the threshold at the first stop 418.85 days from 50
  years on (410.4 at 10 years, where the end is a part's life away).
- **Today:** the Weibull(1000 h, 2.5) bearing at `cp = 1`, `cu = 5`:
  493.0 h undiscounted; 493.2 h at 5% a year and 493.4 h at 10%, the
  life in hours (8,760 a year), where a cycle is a few weeks and
  discounting hardly matters; with the life in days, 497.7 and 502.3
  days. A shut every 28 days at 3, a failure at 20, Weibull(1000 days,
  2.5): the stop's threshold 414 days undiscounted, 419 at 7% and 433.5 at
  30% a year.
- **Checks:** `test_discounted_long_run.py`: rate 0 the undiscounted
  answers unchanged; the age against Fox's cost from the density by
  quadrature, and its present value against a simulation of the
  discounted renewal costs; a later age as the rate rises for a part
  that wears out; the rate going to 0 coming to the cost-rate optimum;
  running to failure winning at a high rate; a calendar's present value
  against a plain backward sweep over many cycles, grid against
  quadrature; a site's against the horizon route's net present cost to
  50 years, and the dated window's decisions against a long discounted
  horizon's.
- **Checks** (`test_exact_or_horizon.py`): rate 0 and the exact routes
  bit for bit as before; the horizon's EAC coming to the exact one as it
  lengthens, its first decisions within a step; each of (a)-(e) refused
  with its ready horizon, which works and gives the same to 1e-8 doubled;
  a fixed rule's discounted price against a plain backward sweep over
  many cycles and a seeded simulation of its discounted costs, and the
  optimiser's rule at its own EAC (grid and quadrature); the next
  replacement's discounted choices against present values from the
  density; the `FutureWarning` with its ready horizon.
- **Learned / open questions:** the exact EAC of the 28-day stop is
  4.2165 a year, not the 4.202 once quoted; its threshold 418.8 days. A
  site's horizon lays the shuts on a grid sized from the life alone, the
  exact route's on the shuts, so the two differ by about 1.5e-5 there.
  Not yet discounted: the repairable unit's overhaul, failure-limit and
  overhaul-replace policies, failure finding and on-condition intervals,
  and `RepairableRBD.optimal_replacement_intervals`. A rule's undiscounted
  price over a long cycle in model time is still differenced over a long
  finite horizon, not refused.


### UC-45: "One list of our stops and shuts serves every part. Each part's replacement costs differently, and some jobs don't fit in a short stop. What is each part's best rule, and what did it price each stop at?"

- **Status:** built (the maintainer's decision, 16 Nov 2026; see
  `CALENDAR_DECISIONS.md`, G): `Opportunity`, `Opportunities`,
  `NonRepairable(opportunity_cost=, opportunity_costs=, job_duration=)`,
  `optimal_opportunity_policy` and `opportunity_policy_cost` (the policy's
  `prices`, an `OpportunityPrices`), and `NonRepairable.opportunity_prices`.
- **Who asks, and why:** a planner who keeps one record of the site's
  stops and shuts, and an engineer setting rules for many parts against
  it. Until 0.20 the price was on the opportunity (`Opportunity(name,
  cost)`, `Shutdown(replace_cost=)`), so each part needed its own copy of
  the site; and a model-time `Calendar` and a real-date `Shutdowns` were
  two ways to say the same thing.
- **What they know:** the site's opportunities (when, how long, what each
  takes down); for each part its replacement's price at an opportunity,
  on any other day and at a failure (or a replacement's cost, its
  duration and the plant's downtime cost an hour, from which those
  follow), any opportunity priced differently, and how long the job takes.
- **What they want back:** each part's policy, as UC-13 and UC-43, with
  the price each opportunity was given and where it came from, and the
  opportunities not used and why ("the 6 h job doesn't fit in the 4 h
  stop").
- **How it is solved:** no new method. The part's prices are laid on the
  opportunities (`_opportunities.resolve`): at each opportunity the part's
  `opportunity_costs` for it (by name, or the `Opportunity` itself), else
  its `opportunity_cost`, else its `planned_cost` (an opportunity priced
  as any other day); on any other day its `planned_cost` where
  `any_day=True`; at a failure its `unplanned_cost`. An opportunity shorter
  than `job_duration` (either length unsaid: used), or with `where=` one
  whose `takes_down` leaves that label out, is dropped. The result is the
  solvers' own record (a model-time `Calendar`, or a site), solved as
  UC-13 and UC-43 solve it. A key of `opportunity_costs` naming no
  opportunity of the collection is refused, listing those it has. The
  0.14 and 0.19 forms, with their prices taken as the part's overrides
  for those opportunities, were deprecated in 0.20 and went in 0.21
  (`test_removed_in_0_21.py`). `opportunity_prices` works
  out the prices: at a fitting opportunity the replacement alone, on any
  day the replacement and its downtime, at a failure the failure's cost
  and its downtime; `apply(part)` gives the part those prices (the
  downtime cost is the system's, not kept on the part).
- **The answers, by hand:** a replacement of 1,200 taking 6 h, the plant
  down at 2,500 an hour, a failure of 4,200 with 18 h down: 1,200 at a
  stop of 8 h; not at a stop of 4 h; 1,200 + 2,500 x 6 = 16,200 on any
  other day; 4,200 + 2,500 x 18 = 49,200 at a failure. UC-13's plant as a
  part with `planned_cost=4`, `unplanned_cost=20` and overrides 3, 2 and
  1: 0.006943 a day, the `Calendar`'s figure bit for bit.
- **Checks** (`test_opportunities.py`): the part's prices laid on the
  solvers' own records, bit for bit, in model time, on a site with and
  without fixed dates, and discounted both ways; overrides by name and by object; a misspelt name
  refused with the names; a stop too short skipped, said, and the same as
  the site without it; the price with no `opportunity_cost`; the helper
  against the hand-worked prices, and applied; one record serving two
  parts, each its own calendar's policy; `where=`; saving and loading the
  opportunities and the part's prices (each old form's warning in 0.20,
  its refusal from 0.21).
- **Learned / open:** `takes_down` is recorded and filters a policy by
  `where=`; a diagram does not read it yet (a shut's `scope` is still
  given to `on_diagram`). The results keep the names `ShutdownPolicy`
  and `ShutdownRoute`.


### UC-14: "A cheap task every visit and a deeper one every few visits: how often should we visit, and how deep?"

- **Status:** built: `optimal_layered_visits(light, deep, *, visit_cost=,
  max_ratio=)` and `layered_cost_rate`.
- **Who asks, and why:** a planner bundling the tasks of several parts
  into visits that each cost something: more visits mean fewer failures
  but more visit cost, and a part that lives long should be renewed at
  every few visits only.
- **What they know:** two parts with lives and prices, what a visit costs
  by itself.
- **What they want back:** the visit interval, the depth ratio `k` (the
  deep part at every `k`-th visit), the cost rate and its parts.
- **How it is solved:** the cost rate of a part renewed every `P` is
  `(planned + unplanned M(P)) / P` with `M` the renewal count (exact,
  `NonRepairable.failures`); the package is `visit_cost / T +
  rate_light(T) + rate_deep(k T)`; for each `k` the best `T` is found on
  a grid and refined, every count read from one curve of each part. One
  layer without a visit cost is the optimal
  block-replacement interval.
- **Checks:** the cost rate against the closed form for exponential
  lives and a seeded simulation of the plan; the optimum and each
  ratio's best rate against a dense scan using a renewal function solved
  here by a separate discretisation (within 0.4%).
- **Learned:** with a cheap failure, ratio 1 wins; the ratio only pays
  when the light part's failures are dear (a failure of 1,000 against a
  renewal of 20 gives a ratio of 10 at every 30 days). Layers are
  independent here: a failure replaces its part but does not move the
  visits.

### UC-15: "This task is due every 300 days but may slip by up to 60. What does the slip cost?"

- **Status:** built: `NonRepairable.slack_effect(interval, slack)`.
- **How it is solved:** age replacement at `T` and at `T + slack`:
  the chance of a failure first and the long-run cost rate
  (`(planned R + unplanned (1 - R)) / integral of R`), their
  differences, and the rate with every replacement late by a time of its
  own, any up to the slack as likely: the mean cost of a cycle over its
  mean length (not the mean of the rates at each lateness, which counts
  a short cycle as much as a long one).
- **Checks:** both rates against a seeded simulation of the cycles;
  the risk against the survival function; the rate of the late
  replacements against closed forms for an exponential life and a
  Weibull of shape 2.
- **Learned:** below the optimal age a slip can lower the cost rate
  (a negative `added_cost_rate`): the tolerance is then free.

### UC-16: "The replacement comes due in 10 days but the crew visits weekly. What does waiting for the visit cost?"

- **Status:** built: `NonRepairable.cost_of_waiting_for_visit(age, due_in,
  visits)`, with `visits` an `Opportunity` or a list of times.
- **How it is solved:** the first visit at or after the due time, then
  `delay_effect` from the due time to it: one cycle to the replacement,
  `cost(u) = planned exp(-r u) S(u) + unplanned (1 - exp(-r u) S(u) - r
  M(u))`, `S(u) = R(age + u) / R(age)`.
- **Checks:** the exponential closed form (`added_cost = (unplanned -
  planned) (exp(-lam d1) - exp(-lam d2))`) and a seeded simulation of
  the cycle, discounted and not.

### UC-17: "If we miss the visit, how much risk does the delay add?"

- **Status:** built: `NonRepairable.cost_of_missed_visit(age, visit_in,
  next_visit_in, miss_probability=)` and `delay_effect`.
- **How it is solved:** as UC-16 with the next visit as the new time,
  weighted by the chance the visit is missed for the expected added risk
  and cost. Skipping and deferring a replacement for a whole interval
  are UC-6's; this is one cycle.


### UC-18: "For this failure mode, what do the four ways of managing it each cost and prevent?"

- **Status:** built: `run_to_failure(part)`, `scheduled_replacement(part,
  interval=None)`, `failure_finding(device, test_interval, ...)` with
  `optimal_failure_finding_interval`, and `on_condition(pf_interval,
  inspection_interval, ...)` with `optimal_on_condition_interval`. The
  option compared at a planned replacement is UC-6's
  `compare_replacement_options`. Limits on the risk in place of a cost
  are UC-79's.
- **Who asks, and why:** someone choosing the task for one failure mode
  who needs the numbers to compare: how often it fails, what it costs a
  unit of time, and how much risk is left.
- **How each is solved (exact, model time):**
  - *Run to failure:* `1 / (MTTF + replacement time)` failures a unit of
    time, at the unplanned cost.
  - *Scheduled replacement at age `T`:* the cycle is the life cut off at
    `T`: failures `(1 - R(T)) / M(T)`, planned replacements `R(T) /
    M(T)`, cost `(planned R + unplanned (1 - R)) / M(T)`, `M` the
    integral of `R`; the cheapest `T` is `optimal_replacement_policy`'s.
  - *Failure finding:* a hidden failure found at a test, every `tau`, and
    repaired as new; a working device carries its age on. A cycle ends at
    the test that finds the failure, so the mean unavailability is `1 -
    MTTF / (tau sum R(j tau))`, which for an exponential life is `1 - (1 -
    exp(-lambda tau)) / (lambda tau)`, near `lambda tau / 2`. Demands at
    a rate `d` meet a failed device at `d U`. The interval comes from a
    target on `U` (the longest meeting it) or from the cost rate of tests,
    repairs and the consequence of multiple failures.
  - *On condition:* a warning precedes the failure by the P-F interval
    `X`; inspections every `tau` at a random phase find it with
    probability `p` each. A warning of length `x` is missed with
    probability `q^floor(x/tau) (1 - p frac(x/tau))`, `q = 1 - p`; the
    chance it is found is one less its mean over `X`. A fixed warning is
    inspected best as often as it is long.
- **Checks:** closed forms for an exponential life (each), and seeded
  simulations of the plans themselves (cycles with tests; warnings with
  random phase) that do not use the formulas, within four standard
  errors; the intervals against dense scans.
- **Learned / left:** repair times are taken as nil, and a test's by
  default (UC-96 takes one, and a device every test leaves as new); one
  device's hidden failure is independent of the demand; the detection
  probability does not change as the warning grows. The system-level
  consequence of a failure is a diagram's, not here. On-condition
  inspections on dates, from a part's age over a window, are UC-90 of
  the schedule README (`task_value` with `Inspects`).


### UC-19: "What is this plan worth over ten years at 8%, and what is it as a yearly cost?"

- **Status:** built (the first part of a net present value valuation):
  `RepairableRBD.expected_npv(horizon, discount_rate=, value_rate=,
  periods=)` and `NonRepairable.age_replacement_value(age,
  discount_rate=)`.
- **Who asks, and why:** someone who must justify a plan (an interval, a
  spare, a repair crew, a redundant unit) at the cost of capital: what the
  plant earns while it works, less what it costs to buy and run, each
  amount counted at what it is worth now, and the same cost as a steady
  yearly figure to compare plans of different lives.
- **How it is solved (exact, model time):** by the linearity of
  expectation, the expected present value of a cost charged at events is
  its price times the discounted expected number of events, and of a value
  earned per unit time the discounted expected time up: `integral exp(-r t)
  A(t) dt`. The costs are `expected_cost(discount_rate=)`, which discounts
  each event at its own time (a block replacement or a test at its exact
  time); the value is that integral of the system's point availability,
  summed on the same pieces as the mission availability, with the settled
  level or period after it in closed form. The acquisition cost is paid at
  the start. The equivalent annual cost is the cost over the annuity
  factor `(1 - exp(-r H)) / r` (`H / 1` with no discounting), which tends
  to the cost rate over a long horizon. For one part replaced at an age or
  at a failure for ever, Fox (1966): `PV = [cu A + cp exp(-r T) R(T)] /
  (r M(T))`, `A = 1 - exp(-r T) R(T) - r M(T)` the discounted chance of
  failing first, `M` the integral of `exp(-r t) R(t)` to `T`.
- **The answer:** the net present value, its value and cost, the
  equivalent annual cost, the undiscounted totals, and a cash-flow table
  by period, category and component, in model time (which period is which
  financial year is the caller's).
- **Checks:** `test_expected_npv.py`: an exponential pump's value against
  the closed form of its availability, discounted; its repair cost as `cost
  x lambda x` the time up; no discounting against `mission_availability` and
  `expected_cost`; block replacements at exact times; an age replacement
  over a long horizon against Fox's formula integrated independently; the
  table adding up to the total; the cost rate as the rate goes to 0.
- **Not yet:** value that varies in time, escalation, plans of actions at
  given times, crews as cash flows, and NPV as
  the objective of the optimisers other than age replacement and the
  calendar policies (UC-44).


### UC-20: "If we run at 70 °C instead of 30 °C we make more, but the bearings wear out faster. Does it pay?"

- **Status:** built for one unit: `operating_schedule_value(model, times,
  covariates, value_rates, horizon, failure_cost=, down_time=,
  discount_rate=, age=)` and `best_switch_time(model, covariates,
  value_rates, horizon, ...)`. Built for a diagram, simulated:
  `RepairableRBD.best_switch_time(covariates, value_rates, horizon, *,
  discount_rate=, mc_samples=, seed=, scan=, engine=, state=)`, whose
  switching blocks run on covariate schedules (a spec's `"covariates"`);
  each candidate switch time is the diagram with those schedules,
  simulated from one seed (common random numbers) and priced as
  `npv_distribution` prices its runs, the value split at the switch.
- **Who asks, and why:** an operations manager who can raise output at
  the cost of faster wear, and wants to know whether the extra output
  pays for the extra failures, and when to change.
- **What they know:** the unit's life against its covariates (a fitted
  surpyval regression model: accelerated failure time, proportional
  hazards or odds, additive hazards); the operating schedule in model
  time from 0 (when each stretch starts, its covariates, and what the unit
  earns per unit of time up in it: the calendar is the caller's, who turns
  it into model time); the cost of a failure and how long a replacement
  takes; the discount rate; the horizon.
- **What they want back:** the NPV of each schedule with the value earned
  and the failures' cost apart, the expected failures and time up, a table
  by stretch, and the switch time that maximises the NPV, with the NPV of
  never switching and of switching at once beside it.
- **How it is solved (numerical, model time):** the unit is replaced by a
  new one at each failure; a unit put in at time `v` runs along the rest
  of the schedule, so its life is the model's `sf_tvc` along the schedule
  shifted by `v`, and its failures and replacements form a renewal process
  whose life depends on when each unit was put in. Its expected failures
  and chance of being up solve a renewal equation in the plant's time, on
  a grid sized from the lives with the schedule's changes at cell edges:
  within the stretch a unit was put in, its life is that stretch's
  fixed-covariate life averaged exactly over the cell; past it, the life
  along the path of a unit put in at the cell's middle; a replacement's
  end follows from the down time's distribution integrated exactly over
  the cell. The value is the discounted integral of the value rate times
  the chance of being up, the cost the discounted failures times their
  cost. The grid is halved until every total agrees with the halved
  grid's to a tolerance (1e-6 relative by default). The best switch time
  is searched on 41 switch times across the horizon (the NPV need not have
  one peak), then polished by Brent's method between the best one's
  neighbours.
- **Today:** a constant schedule is a one-component `RepairableRBD` whose
  life is the model's at the fixed covariates (a Weibull of scale
  `alpha / exp(beta z)` for the guide's Weibull AFT bearing), which
  `expected_npv` values exactly. Over 20,000 hours at 8% a year, 150,000
  a failure, 24 hours down and value 30 or 70 an hour: cool (30 °C), NPV
  177,051 (value 548,462, cost 371,411); hot (70 °C), NPV 391,649 (value
  1,274,025, cost 882,376). `operating_schedule_value` gives the same to
  the unit. The guide's schedule (cool for 2000 hours, then hot) has no
  such model: a `RepairableRBD` refuses a `RegressionNode` as a life, so
  it could be answered only by simulating the process by hand, as the
  checks below do. It is NPV 368,081 (value 1,195,407, cost 827,326).
- **Checks:** `test_operating_schedule.py`: exponential lives and repairs
  against the two-state Markov chain stretch by stretch; an accelerated
  life with instant replacement against the baseline's renewal function
  at the accumulated exposure (from `NonRepairable.failures`); a constant
  schedule against a one-component `RepairableRBD`'s `expected_npv` and
  `expected_events`; proportional hazards (where time does not rescale)
  against a hand-written seeded simulation drawing each life along its
  shifted path, with a unit aged at 0 and log-normal down times; the best
  switch time against a fine scan, with an end best each way; results
  scaling with the unit of time from 1e-6 to 1e6 and with the
  covariate's unit; the refusals, JSON and `help()`.
  `test_switch_time_diagram.py`: a one-block diagram against the one-unit
  answer (its choice, each end's NPV within its interval, the gain over
  switching at once within the interval on the difference); a block the
  load does not touch in series, which leaves the switch time; seeded
  searches repeat and their intervals narrow with the runs; the value
  rates split at the switch against a closed form; the refusals.
- **Learned / left:** each unit put in before the last change has its own
  life, so the work grows with the cells before it (one evaluation of the
  model along a path each); `best_switch_time` values each switch time to
  a looser tolerance by default (1e-4) for that reason. A diagram's search
  simulates each candidate; drawing a life along a schedule calls the
  model's cumulative hazard a few times per draw, which is most of its
  time. Left: a schedule
  that varies continuously (a `CovariatePath`), and value that depends on
  more than the stretch.

### UC-21: "We've had two years on this plan. How does what happened compare with what we expected, and what's the plan worth now?"

- **Status:** built: `RepairableRBD.plan_vs_actual(timelines, now,
  horizon, discount_rate=, value_rate=, periods=, state=)`.
- **Who asks, and why:** an engineer (or an agent) reviewing a plan part
  way through: where the plan's assumptions were wrong, and what the plan
  is worth from today, knowing what happened.
- **What they know:** the diagram with its costs (the plan), the outage
  log of each component (`Timeline`s, planned outages flagged) on the
  diagram's clock from the start of the plan to `now`, and, where the log
  does not give it, a component's state now.
- **How it is solved (exact, model time):** the expected side is
  `expected_npv`'s cash-flow table, its periods cut at `now`. The actual
  side prices the log with the same costs: each failure its repair and
  replace costs at its instant, each planned outage its preventive cost,
  each down span its downtime rate, the system's down and up spans (merged
  from the components' through the structure, as `system_timeline` does)
  its downtime rate and its value, each discounted exactly (`exp(-r t)` at
  an event, `(exp(-r a) - exp(-r b)) / r` over a span). A cost the log
  does not determine (tests that find nothing, a hidden failure's repair,
  a standby group's units, replacements that take no time, calendar
  prices, set-up and acquisition costs) is compared on neither side and
  listed with its reason. The states now are read off the logs where the
  diagram's rules let it (a unit renewed at each repair, or replaced at an
  age, on a block calendar or on condition by maintenance that takes time:
  its age since its last restoration, or how long it has been down and
  why, and where it is on its calendar); elsewhere it refuses and asks for
  `state=`. The rest is `expected_npv` from those states, discounted back
  to the start, without the purchase.
- **The answer:** the expected, actual and variance tables to `now` by
  period, category and component (a positive variance in the plan's
  favour), what is not compared and why, the states used, and the plan's
  value now (what happened so far, the uncompared costs as planned, and
  the rest from today) beside its original value.
- **Checks:** `test_plan_vs_actual.py`: a pump's log priced by hand
  (each discount factor written out) and its variance against
  `expected_npv`'s table; the states read off logs by hand, and each
  refusal; simulated histories (`simulate_timelines`) priced as logs
  averaging to the plan's exact table, cell by cell, for a redundant pair
  and for age and block replacement; and the tower property, the mean of
  what happened so far plus the rest valued from each history's state
  equal to the plan's value, for the same diagrams.
- **Learned / open questions:** the actual prices paid are not used (the
  log is priced at the plan's mean prices; a cost drawn from a
  distribution at its mean); the states the log does not give are asked
  for; and the spread of the expected side (is the actual inside what the
  plan allowed for?) is not given for a diagram yet: the comparison is
  against the plan's expectation.

### UC-46: "The expected NPV of these two plans is close. How bad could a run of each be, and how likely are we to miss our hurdle?"

- **Status:** built: `RepairableRBD.npv_distribution(horizon,
  discount_rate=, value_rate=, mc_samples=, seed=, hurdle=, tail=,
  contract=)` and `compare_npv(other, horizon, ...)`.
- **Who asks, and why:** someone choosing between plans whose expected
  NPVs (UC-19) are close: the mean hides the risk, and a plan with a
  slightly lower mean and a much better worst case is often the one to
  choose.
- **What they know:** the diagram with its costs and value per unit time
  while it works, the horizon and the discount rate; optionally a hurdle
  the NPV must reach and the share of worst runs to average.
- **How it is solved (simulated, model time):** the runs are the
  histories `simulate_timelines` makes (the event loop's, on either
  engine, by seed). Each is priced as UC-21 prices a log, with the
  diagram's costs at the times they fell (`rbd/_pricing.py`, which
  `plan_vs_actual` shares): each failure its repair and replace costs,
  each planned outage its preventive cost, each down span its downtime
  rate, the system's up spans their value, each discounted exactly; the
  acquisition costs are paid at 0 in every run. Only the runs' present
  values are kept, made in parts of 2,000. A cost the histories do not
  record (a standby group's units' failures, tests, replacements that
  take no time, calendar prices, set-up costs, a partial restoration's
  replacement) refuses the diagram, naming the cost and
  what to run instead, rather than being left out. The summaries are
  plain: the mean with its normal interval, percentiles as order
  statistics (the `ceil(p n)`-th lowest) with binomial intervals, the
  share below the hurdle, and the CVaR as the mean of the `ceil(tail n)`
  lowest.
- **The answer:** each run's NPV, value and cost; the mean, its interval
  and the split of value and cost by category and component as in
  `ExpectedNPV`; P10, P50 and P90; the chance below the hurdle; the CVaR.
- **Contracts and two plans (part 2):** an `AvailabilityContract` pays,
  in each period, `bonus_per_point` for each percentage point of the
  run's availability above `target` and charges `penalty_per_point` for
  each below, at most `cap` either way, at the period's end; a period's
  availability is the share of it covered by the system's up spans in
  that run. `compare_npv` prices both plans' runs from one seed; each
  component draws from its own named streams, so one in the same place
  in both plans draws the same numbers (as `compare`), and each run's
  difference comes from how the plans differ. A plan with a component
  whose draws are not streamed is refused, naming it.
- **Checks:** `test_npv_distribution.py`: the mean against `expected_npv`
  (an exponential pump, an age-replaced Weibull unit, a crew-limited
  pair); with no discounting, each run against the simulation's own cost
  (`cost().samples`) and uptime, also for crews with Weibull lives, which
  the exact methods refuse; the engines run for run; a run made in parts
  equal to one made whole; the percentiles, CVaR and a binomial interval
  by hand. `test_npv_contracts.py`: a target of 0 pays nothing; a
  system that never fails paid in closed form (a capped bonus each
  month); each run's payments against its own availability by period,
  and the periods' uptime against the run's; identical plans differ by
  exactly 0, with and without a contract; the difference's variance
  below the sum of the plans' (about half the independent standard
  error with a contract, whose thresholds pay on small differences in a
  period's uptime the plans do not share).
- **Learned / open questions:** a cost given as a distribution is charged
  at its mean (`priced_at_mean`), so the spread is that of the events
  alone; the costs the histories do not record could come from the event
  loop's own records, which would change both engines.

### UC-55: "The plan's NPV rests on a discount rate we argue about and on lives fitted to a few failures. How much does each move it, and would the intervals we chose still be the best?"

- **Status:** built: `expected_npv(..., rate_sensitivity=True)`,
  `RepairableRBD.expected_npv_uncertainty(horizon, uncertainty, ...)`
  and `optimal_replacement_intervals(..., robust=True | "reoptimise",
  uncertainty=, n_draws=, seed=)`.
- **Who asks, and why:** an owner signing off a plan valued by UC-19 and
  chosen by `optimal_replacement_intervals`. The finance team's rate is
  a range, not a number, and the lives came from a few dozen failures:
  a choice made on point estimates can be the wrong one once that is
  counted, and they want to know how often, and what it would cost.
- **What they know:** the diagram, its costs and value rate, the horizon
  and the rate; which models are fitted (their covariance, or a Bayesian
  posterior), or distributions over parameters given by hand.
- **What they want back:** `d NPV / d r` with its error; an interval on
  the NPV, which inputs make it wide, and what was held fixed; for a
  choice of intervals, the share of plausible models under which it is
  still the best and the expected regret where it is not.
- **How it is solved:**
  - *The rate (numerical):* the NPV is analytic in `r`, each amount at
    `t` weighed by `exp(-r t)`. Its derivative is Richardson's
    extrapolation of differences on steps `h = 0.01 / T` and `2h`
    (`T` the time valued, so the steps follow the unit of time), central
    where the rate stays at least 0 and one-sided from it otherwise; a
    third of the two steps' difference is the stated error. Weighting
    each cash flow by `-t exp(-r t)` through every integral would be
    exact, but would add a second weighted path to each of the cost
    integrals; four more valuations do it with the code that values the
    plan.
  - *The models (sampled):* the draws are those of
    `expected_cost_rate_uncertainty` (`_repairable_uncertainty.draws`
    and `build`), each draw valued by `expected_npv` exactly. The shares
    are the delta method's, as `uncertainty_importance(method="delta")`
    gives them: the NPV's derivatives in each drawn parameter (a central
    difference of 1% of the lever, the step `parameter_sensitivity` takes
    over time) against the parameters' covariance. Models no input draws
    are listed as held fixed.
  - *The choice (sampled):* under each draw, the choice and its
    neighbours (each interval one step either way: the next allowed
    interval, or a quarter longer or shorter in a continuous search) are
    scored by the plan's own objective and target, all under the same
    draw, so their differences are not blurred by draws they do not
    share; the share in which the choice wins and its mean regret
    follow. Choosing again under each draw (`"reoptimise"`) is offered,
    slower; its share of draws with the same choice is given only for
    allowed intervals, as a continuous search never lands on the same
    point twice.
- **Today:** `expected_npv` at two rates by hand gave a difference
  quotient; the uncertainty methods gave the availability and the cost
  rate, not the NPV; nothing scored a choice under other models.
- **Checks:** `test_npv_uncertainty.py`: the rate sensitivity against a
  closed form for an exponential pump at 8% a year, at 0 and just above
  it (to 1e-6, inside the stated error), against a small change of rate,
  and a salvage's part against `-T exp(-r T) S`; each draw's NPV against
  the closed form at its drawn rate; the delta method's variance against
  the closed form's derivative and the fit's `lambda^2 / n`, and the
  draws' variance against it; seeded draws repeat; a choice built to flip
  under one of two lives is the best in exactly the draws of the other,
  with the regret the other life's own choice saves, and the same by
  re-optimising.
- **Learned / open questions:** the neighbours' regret is a lower bound
  on the regret against each draw's own optimum; the two agree where the
  optimum moves at most one step. The delta method's shares assume the
  NPV close to linear over the spread: the draws' variance beside
  `delta_variance` says whether it is.

### UC-56: "We have outages planned at 800, 1,500 and 2,500 hours. The pump is replaced every 1,200 hours anyway; at an outage, we'd rather change it if it's past 500. How many pumps does each outage take, and what does that save?"

- **Status:** built (simulated): a shutdown's `"opportunistic": {node:
  age}` (or one age for every block in its scope under age
  replacement).
- **Who asks, and why:** the planner setting an outage's scope. The
  plant is down anyway, so a part close to its own replacement is
  changed then rather than on its own downtime later: that is how real
  shutdown scopes are set, and it changes what the plan costs and is
  worth.
- **What they know:** the diagram; the part's own age replacement (its
  interval, cost and duration); the outages (UC-24: times or a period, a
  duration, a scope); for each part, the age past which it is changed at
  an outage.
- **What they want back:** for each outage, how many parts it is
  expected to take, with a confidence interval; the plan's availability
  and cost with the rule, against without it.
- **How it is solved (simulated):** at each start of the shut, the
  Python event loop renews each listed part that is working and at
  least that old (its time since it was put in), as a stop of a
  maintenance group renews a member early (`_event_loop._stop`): the
  failure or replacement it had ahead is cancelled, the renewal takes
  the part's own preventive cost and duration, and its next age
  replacement counts from then. A part in such a shut's scope is worked
  on there, so a shut that stands idle blocks still does not stand it
  still. The runs count each outage's renewals (and their squares), so
  `outage_jobs` gives each outage's mean count, standard error and 95%
  interval; `opportunistic_renewals` gives each part's total, and the
  renewals are charged as the part's preventive work. An age of `inf`
  renews nothing, so the rule is then the plan without it, seed for
  seed. A shut in no time with the rule is a moment that renews parts
  and holds nothing.
- **Exact routes:** refused: a part's renewal at an outage depends on
  its age then, which ties its renewals to the outages' times in a way
  the curves over time (each part's renewal process on its own
  calendar) do not follow. The message names `availability()` and
  `cost()`. numba's loop does not run it: `_compiled.unsupported` names
  the shutdowns, and the Python loop runs them (as for any shut that
  takes time, costs or falls at given times).
- **Today:** `"older_than"` on a task bound to a shutdown renews a part
  with no schedule of its own at a shut once that old; a part with its
  own age replacement could not be renewed at an outage.
- **Checks:** `test_outage_opportunistic.py`: an age of `inf` gives the
  plan without the rule to the last bit (and the exact methods the same
  value); with the age of the first outage's time, the count there is
  the chance the part never failed, `R(800)`, within its interval, with
  the binomial standard error; the counts by outage add up to the
  part's renewals; the renewals cut the cost and are charged as
  preventive work; a single age is the dict of every age-replaced part
  in scope; chunks merged give the run's counts; saving; the refusals
  and the checks of the rule. The catalogue's "outages renewing
  opportunistically" runs every analysis against its route.
- **Learned / open questions:** the renewals are charged in the
  `"preventive"` category, as a group's opportunistic renewals are,
  rather than a category of their own (which would widen every cost
  table and both engines' arrays); their cost is the count times the
  part's preventive cost. `npv_distribution` prices them (UC-61).

### UC-57: "Our selling price steps up next year, labour rises 4% a year and parts 2%, and finance quotes a real rate of 5% with 3% inflation. What is the plan worth, and does it matter whether we work in real or nominal money?"

- **Status:** built: `expected_npv(..., value_rate=ValueSchedule(times,
  rates), escalation={stream: g}, rates="nominal" | "real",
  inflation=)`; on dates, `escalation=` beside `discount=` in
  `repyability.schedule` (`Task.due`, `Task.long_run_value`,
  `work_by_period`, `failures_by_period`, `events_by_period`,
  `task_value`).
- **Who asks, and why:** the analyst valuing a plan over ten years. A
  constant price and constant costs (UC-19) overstate a plan whose
  costs rise faster than what it earns, and a rate quoted in real terms
  applied to nominal prices (or the other way round) is the commonest
  error in an NPV.
- **What they know:** the diagram, its costs (`repair_cost`, ...,
  `downtime_cost_rate`, the lost production) and what it earns while it
  works (`value_rate`), each in today's money; how each stream grows; the
  rate and whether it is real or nominal, and inflation.
- **What they want back:** the NPV, its cash-flow table with every
  stream grown (nominal, or real), and the basis stated on the result.
- **How it is solved (as exact as `expected_npv` is):**
  - *What the plant earns:* `value_rate` is a number or a
    `ValueSchedule(times, rates)`, steps in model time (plain data, so a
    valuation can be saved and made again; a function of time is
    refused). A step `v` on `[a, b)` with growth `g` adds `v * integral
    exp(-(r - g) t) A(t) dt`, the uptime integral `expected_npv` already
    takes at the rate `r - g`, differenced at the steps' ends.
  - *Escalation:* each stream (a cost category: `repair`, `replace`,
    `preventive`, `inspection`, `component_downtime`, `system_downtime`,
    `setup`, `shutdown`, `crews`; a component, which takes precedence
    over its categories; `"value"`; `"salvage"`) takes a continuous
    growth `g`: an amount at `t` is its price times `exp(g t)`, so its
    present value is the cost discounted at `r - g`, worked out once for
    each distinct `r - g` by the existing discounted cost
    (`_windows.expected_cost`, or `_windows._discounted_cost` for a
    rate below 0, which is valid over a horizon); the undiscounted
    column is at `-g`. The downtime cost rate and the value rate are the
    streams `system_downtime`/`component_downtime` and `value`: no
    second notion of either. The acquisition is paid at 0 and does not
    grow.
  - *Real or nominal:* `rates="nominal"` (the default) takes the rate
    and growths as given. `rates="real"` takes them in real terms; with
    `inflation=i`, every amount is made nominal (the rate `r + i`, every
    stream's growth `g + i`, a stream with none `i`), which leaves every
    present value as it is and makes the undiscounted columns nominal.
    The result states `rate_basis`, `inflation`, `escalation` and
    `value_schedule`, and its `discount_rate` is the rate given, so the
    equivalent annual cost is the level annuity in the basis given: a
    level real annuity with real rates.
  - *On dates:* `escalation=` is an effective yearly rate (0.03 for 3% a
    year) beside the yearly `discount=`: a cost `y` years after the start
    is worth `((1 + e) / (1 + d)) ** y` of its price today, so every
    present value (and the equivalent annual cost) is taken at the net
    yearly rate `(1 + d) / (1 + e) - 1`, which may be below 0 over a
    window; for ever (`Task.long_run_value`) it must be above 0. The
    expected costs by period stay in today's prices, as the note says.
- **Today:** a constant `value_rate` and no growth; a schedule had to be
  valued as runs over sub-horizons and added up by hand.
- **Checks:** `test_npv_escalation.py`: an exponential unit with a
  value growing at `g` against the closed form; a schedule of two steps
  against the sum of the steps valued apart; a stream's escalation
  against the cost discounted at `r - g`, also with `g > r`; the
  real/nominal identity (every stream lifted by inflation leaves the NPV
  unchanged); no growth and a number for the value give every field
  unchanged to the last bit; a component's growth taking precedence over
  its category's; a salvage grown at its own rate; the refusals. On
  dates (the same file): a task's present value with
  escalation against the factor worked by hand, `events_by_period`
  against `expected_npv` with the matching continuous rates, and for
  ever refused when the escalation reaches the rate.
- **The spread and the log (part 2):** `npv_distribution`,
  `compare_npv` and `plan_vs_actual` take the same `value_rate`,
  `escalation`, `rates` and `inflation` (and `best_switch_time` the
  last three, its value being its two rates). A run or a log is priced
  as UC-46 and UC-21 price it (`rbd/_pricing.py`), each amount at `t`
  its price times `exp(g t)` for its stream, so discounted at `r - g`:
  an event `p exp(-(r - g) t)`, a rate over a span `v * integral
  exp(-(r - g) t) dt` in closed form, and an up span cut at each step of
  the schedule, each piece at its step's rate. A contract's payments
  grow only with the inflation of real rates. `plan_vs_actual`'s plan is
  `expected_npv` with the same arguments; the rest from now is valued on
  its own clock with the schedule's steps from now (the step in force
  then from 0), and each of its rows grown to now (`exp(g now)`) and
  discounted to the start (`exp(-r now)`), so a stream's present value
  is `exp(-(r - g) now)` of the rest's. Checks in
  `test_npv_value_runs.py`: each run's value and cost against a
  reference written out from its history (to 1e-12); the runs' mean
  against `expected_npv` with the same schedule and growths (4,000
  runs, a 99.99% interval); one step and no growth equal to the rate
  alone to the last bit; inflation leaving the present values (1e-12)
  and lifting the undiscounted; two plans with an escalation that names
  a component of only one; a pump that all but never fails, whose rest
  from now is the plan after now row by row (1e-6), and whose log is
  priced by hand; so far plus the rest averaging to the plan with a
  step inside the rest (the tower property, 60 histories); the switch
  time's present values unchanged by inflation; a JSON request.
- **Learned / open questions:** a contract's payments are no stream of
  `escalation` (they grow with inflation alone): terms that index them
  would be a contract's own option.

### UC-58: "At the outage the pump is overhauled, and leaves as if 3,000 hours old whatever it was before. What does that do to the plan?"

- **Status:** built (simulated): a `"preventive"` spec's `"restore_to":
  age`, for a task at a shutdown (UC-24) or on the part's own calendar.
- **Who asks, and why:** the planner whose overhaul contractor states
  the result as an age ("as good as 3,000 hours"), not as a share of the
  age taken away, which is what a Kijima factor (`"restoration"`) says.
- **What they know:** the diagram, the outages and their scope, the part's
  life, and the age the overhaul leaves it at.
- **What they want back:** the plan's availability, failures, costs and
  their spread, as for any simulated plan.
- **How it is solved (simulated):** the task sets the unit's virtual age
  to the age given, whatever it was (`_ImperfectComponent.maintained`,
  beside Kijima I and II, `_Restoration` with `kijima="to_age"`); the
  unit's next life is drawn given that age from the end of the task
  (`_aged_life`, the virtual age's own stream), as a Kijima restoration
  draws it. `restore_to=0` is a renewal: it is taken as no restoration at
  all, so it is exact wherever a renewal is and the same simulation, seed
  for seed. A part restored to an age is refused by the exact methods, as
  a Kijima restoration is ("restored only partly ... to a virtual age of
  3000"), naming `availability()` and `cost()`; numba's loop leaves it to
  Python (`_compiled.unsupported`: a restoration, and a dated shut).
  `"restore_to"` and `"restoration"` are one or the other. The age is a
  number, the life's own: with a `"duty"`, operating time, whatever the task
  is counted in (a duty of one share puts it on the diagram's clock with the
  life). An age that depends on the age before is a Kijima factor already.
- **Today:** a Kijima factor only, whose age left depends on the age
  before.
- **Checks:** `test_restore_to.py`: `restore_to=0` the renewal's run to
  the last bit, and its exact values; a memoryless part unchanged by any
  age (against the renewal's exact availability, within the run's
  error); a Weibull part whose repair outlasts the window (so it fails at
  most once) against its survival from the age given, `R(TAU) R(a + t -
  TAU - D) / R(a)`, integrated, at two ages, and far from the renewal's; one
  that runs half the time, against its survival in running hours;
  the refusals; saving. The catalogue's "outages restoring to an age"
  runs every analysis against its route.
- **Learned / open questions:** an age that is a function of the age at
  the outage was left out; Kijima II is the proportional one.

### UC-62: "Our 250-hour service is invasive: the fit of the pump's history says each one leaves it older than it was (Kijima II, q = 1.1). What does that do to the failures, and is the service worth stopping?"

**Who asks.** A reliability engineer whose fitted restoration factor
(surpyval's `GeneralizedRenewal` on the pump's repair and service history)
came out above 1: services that disturb a working unit (a seal reseated,
a bearing reassembled) and make an early failure more likely.

**What they know.** The pump's life (Weibull, scale 1,000 h, shape 2.5),
replaced at a failure for 400; the service every 250 h, 4 h long, 20 a
time; the fitted factor, Kijima II, `q = 1.1`.

**What they want back.** The failures with and without the service, and
the value of the service against not doing it, at 7% a year over a year.

**How it is solved.** A `"preventive"` task with a `"restoration"` whose
`q` is above 1: Kijima's definitions hold for any `q` from 0, a service
after an operating time `x` since the last action taking the virtual age
`v` to `v + q x` (Kijima I) or `q (v + x)` (Kijima II). Below 1 the task
takes age away; at 1 it leaves the unit as old as it was; above 1 it adds
age. Only a task may do that: a repair's `q` stays in [0, 1], as a
repair restores a failed unit. The simulation takes it as it takes any
restoration (the compiled engine hands a restoring task to the Python
loop, as before), and `compare_npv` values the plan with the service
against the plan without it, run by run on the same random numbers.

**The hand-worked answer.** With no failure, tasks at 250, 500 and 750 h
leave the virtual age at 275, 577.5 and 910.25 h under Kijima II with
`q = 1.1` (275, 550 and 825 h under Kijima I), against 250, 500 and 750 at
`q = 1`. The chance of no failure by 1,000 h is `exp(-sum of H over the
four pieces)`, `H(t) = (t / 1000)^2.5`: 0.295142 under Kijima II and
0.326487 under Kijima I with `q = 1.1`, and `exp(-1) = 0.367879` at
`q = 1`, which is the pump with no service at all (each piece of `H`
continues where the last stopped). At `q = 0.5` it is 0.703789 (II) and
0.618741 (I): a good service.

Simulated (4,000 runs, seed 8, instant repairs, services in no time),
the failures over 3,000 h are 2.974 at `q = 1` (the renewal function
without service: 2.973), and under Kijima II 3.233 at 1.1 and 3.488 at
1.2 (standard errors 0.013). With the 400 failure cost, the 20 service
and 4 h service outages, over a year at 7% (4,000 runs, seed 3), the
service at `q = 1.1` is worth -918.97 (standard error 11.67) against no
service, worse in 87% of the runs: worth stopping. At `q = 0.5` it is
worth +1,528.85 (standard error 13.00).

**Checks.** At `q = 1` the chance of surviving the pieces equals the
pump without service, exactly, and Kijima I and II give the same runs to
the bit (`v + 1 x` and `1 (v + x)` are the same number); the survival
chance with `q = 1.1` against the closed form above; failures and cost
rise with `q` above 1; a repair's `q` above 1 is refused, saying only a
task's may be.

**What was learned.** Nothing new was needed in the engines: Kijima's
arithmetic was already right for any `q`; only the check on the spec
held it to [0, 1]. A factor above 1 is how harmful or invasive
maintenance is modelled, and the NPV comparison is how a plan shows that
a task is worth stopping.

### UC-63: "One pump's plan: what are its tasks and prices, and how does the diagram take it?"

**Who asks.** Anyone who writes a unit's maintenance down once and uses
it in several places: on a diagram today, valued alone or on the
calendar later. And a caller (the Reliafy app) that keeps a unit's plan
as a record and hands it over, rather than assembling a spec dict.

**What they know.** The pump's life (Weibull, scale 1,000 h, shape 2.5)
and its repair time (exponential, mean 10 h); a service every 4,000
operating hours that renews it, 20 a time, taking a fixed 4 h; a repair
costs 400 and its own downtime 5 an hour. It runs 60% of the time.

**What they want back.** One object that says all of that, each task in
its own clock (4,000 operating hours is kept as operating hours, a
task at the site's shutdowns as a binding to them by name, a calendar
policy as the policy), that a `RepairableRBD` node takes as it takes
the spec dict, and that saves and loads.

**How it is solved.** `UnitPlan(life, repair, tasks=(...),
prices=Prices(...))`, frozen plain data. Each task is its own object:
`AgePolicy`, `BlockPolicy` (on an interval or at given times),
`ConditionPolicy` (a threshold or a measured level), `CalendarReplacement`
(a `CalendarPolicy` or `ShutdownPolicy`), `AtShutdown` (bound to the
site's shutdowns by name), `Inspection` and `Upgrade`; a task that
restores partly carries a `Restoration` (Kijima, to an age, or a fitted
process; every so many tasks a replacement), and imperfect repairs an
`ImperfectRepair`. A task's own price is the task's (`cost`), as each
task has its own; the unit's prices (repair, replace, its own downtime,
acquisition) are `Prices`. A task counted in operating time says so
(`basis="operating"`). What belongs to the system stays on the diagram:
structure, system downtime and value, crews, spares, the site's
shutdowns and common-cause groups (a plan only names its maintenance
group and its place in the crews' queue).

The spec dict is the plan's shorthand: `UnitPlan.from_spec(spec)`
reads one, and `plan.spec()` writes the spec the diagram's engines read.
A node given a plan is the node given its spec, so every analysis, the
routes, the levers and saving take it unchanged; `RepairableRBD.plans`
reads each spec node back as a plan.

**The hand-worked answer.** The plan above and the spec

```
{"reliability": Weibull(1000, 2.5), "repairability": Exponential(0.1),
 "repair_cost": 400, "downtime_cost": 5, "duty": 0.6,
 "preventive": {"policy": "age", "interval": 4000, "basis": "operating",
                "cost": 20, "duration": ExactEventTime(4)}}
```

are one node: `plan.spec()` is that dict, and `from_spec` of it is the
plan. Seeded, a diagram of plans and the same diagram of specs give the
same runs to the last bit, on both engines; their routes are the same.

**Checks.** Every spec of the test catalogue reads into a plan and back
to the same spec (up to keys at their defaults, such as an `"age"`
policy or an `"instant"` duration); a reader that met a key it does not
place refuses, so a new spec key cannot be dropped quietly. Diagrams of
plans against diagrams of specs, seeded, to the bit, on both engines; a
plan node in the catalogue; a plan saves and loads; a plan with two
preventive tasks is refused, saying a spec holds one (bind it to several
shutdowns instead).

**What was learned.** The spec's keys already were a unit's plan; what
the plan adds is a name for each task and its clock, and one place a
unit's maintenance is written down. Salvage, a unit's own escalation and
retirement were the analyses' arguments (`expected_npv(salvage=,
retire_at=, escalation=)`); they joined the plan when a plan was valued
alone (UC-65).

### UC-65: "What is this pump's plan worth alone over eight years at 7%, and its cash flows by year?"

**Who asks.** The planner of UC-63, who has written the pump's plan down
once and wants it valued without drawing a diagram around it: its net
present value, a yearly table to put beside the budget, how bad a run
could be, how the plan has gone so far, and its cost per year in the
long run. The caller (the Reliafy app) values a unit's plan alone as it
values a system.

**What they know.** The pump's life (Weibull, scale 20,000 h, shape
2.5) and repairs (exponential, mean 24 h, 6,000 each); a renewal at
12,000 h of age for 1,500; bought for 40,000 and worth 5,000 when it
goes; eight years of 8,760 h at 7% a year.

**What they want back.** The NPV, the cash flows by year and category,
and the other valuations a diagram has, with the salvage (and, where
given, the growth of its prices and its retirement) held by the plan.

**How it is solved.** A plan alone is the diagram of its one node,
`UnitPlan.diagram()` (the node named `UnitPlan.NODE`, `"unit"`), and
each valuation of the plan is that diagram's method with the same
arguments: `expected_npv`, `cash_flows` (its table), `npv_distribution`,
`plan_vs_actual` (one `Timeline`), `expected_cost`,
`expected_cost_rate`, `events_by_period` and `failures_by_period` (the
diagram's events on the calendar), the optimisers and `analysis_routes`.
There is no second route: the diagram's exact methods are already the
single unit's (its renewal curves, age and block replacement, the tested
unit's model), so a plan alone and a diagram holding it agree by
construction, exact where the diagram is exact and simulated where it
simulates. A `calendar` (a `schedule.CalendarContext` whose duty names
`"unit"`) puts the diagram on it first, as `CalendarContext.diagram`
does.

The unit's own money moves onto the plan: `salvage` (a number or a
function of the age of the unit in service), `escalation` (one growth
rate for all its prices) and `retire_at`. They are spec keys of the same
names, so a diagram holding the plan takes them too: `expected_npv`
takes each as its argument of the same name for the node, an argument
given for the node taking precedence (a system's salvage, a number, is
added to the units' own). A unit retiring is the system's retirement
only where it is the diagram's only unit; in a diagram of several it
retires alone (`expected_npv(retire_at={node: t}, retired=)`): from `t`
it is held failed (its paths lost, the default, which never invents
availability) or as a junction, its own costs stop, the system's go on
(its value and downtime as the diagram held so), and its salvage is
credited at `t`. Each stretch between retirements is the diagram with
the units retired so far held, which holds because the units are
independent: a unit tied to the others (shared crews, a maintenance
group, a common cause, a shutdown) is refused. The runs and
`plan_vs_actual` refuse a unit retiring alone, pointing to
`expected_npv`. The valuations of
runs (`npv_distribution`, `compare_npv`) end at a plan's retirement and
credit every run its salvage at the end (a number; a salvage by age as
`worth(age)` of each run's own unit in service at the end, if it is up:
a unit that keeps a virtual age (imperfect repair, a fitted process, a
task that restores it partly) at its virtual age; one tested for hidden
failures credited nothing if failed unseen, else at its age since it
was put in, less its tests off line; a group's units each at its own
age, a spare's the life it used up waiting; a nested diagram's
components each by their own salvage; a unit with a duty, a share of the
time or a plan that changes, at its operating age; only a fitted ARI
process, which keeps no virtual age, is refused),
as `expected_npv` does, and so do `best_switch_time` (every
candidate credited alike, the candidates up to the retirement) and a
service's `task_value` (each side's runs to the plan's retirement, its
salvage in the period it falls in, no service after it).
`plan_vs_actual` values the plan and the rest from today to the
retirement, the salvage credited there as `expected_npv` credits it
(by age, from the unit's state today); a log past the retirement is
refused.

**The hand-worked answer, today.** The diagram of the one pump,
`RepairableRBD([("s", "p"), ("p", "t")], {"p": spec})`, valued by
`expected_npv(8 * 8760, discount_rate=log(1.07) / 8760, salvage={"p":
5000}, periods=8)`: an NPV of -48,719 (the purchase 40,000, the repairs
and renewals, the salvage's 5,000 worth 2,910 now), an equivalent
annual cost of 8,357 a year, and eight yearly rows by category. The
plan alone gives the same numbers to the last bit.

**Checks.** `test_plan_alone.py`: over every plan of the catalogue that
stands alone (no maintenance group, site shutdown or standby group), the
plan's `expected_npv`, `expected_cost_rate` and `npv_distribution` equal
a diagram holding it, drawn and named otherwise, to 1e-12 (or both
refuse alike), and their routes agree; on a calendar of one share and
of weekday shifts, the plan's runs, expected NPV and events by week
equal its diagram on that calendar; the plan's salvage (a number and by
age), escalation and retirement equal the arguments for the node, the
arguments win, a retirement past the horizon is the horizon, a unit's
retirement in a diagram of several retires it alone (and
`test_retire_units.py`: a pair's NPV with one retired against the
closed form of the exponential units' availabilities, to 1e-6, failed
and as a junction; at the horizon nothing changes; at 0 it is the
diagram with it held broken; a salvage at its retirement is worth
`value * exp(-r t)`), the runs refuse a
salvage by age, and the terms save and load; each run of a plan with a
salvage or retirement is the run of the plan without, to the
retirement, plus the salvage `expected_npv` credits
(`test_npv_runs_own_end.py`); the exact NPV is the mean of
4,000 seeded runs within four standard errors.

**What was learned.** The diagram is already the single unit's engine;
what a plan alone needed was a name for its one-node diagram and the
unit's money on the plan. The simulated runs then took a salvage given
as a number and a retirement, then a salvage by age, each run's unit
in service at the end (`test_salvage_by_age_runs.py`: a memoryless unit
against `E[min(X, H)]`, a plain one against `expected_npv`, within four
standard errors; then the units whose age is more than the time since
they were put in, `test_salvage_by_age_cases.py`: each age by hand from
its run's histories, and closed forms for hidden failures, standby
pairs, identical units, nested units and a duty plan), and
`expected_npv` one unit's retirement within a
system (`test_retire_units.py`); the switch times, logs and services' values took the plan's
own end next (`test_npv_runs_own_end.py`).

### UC-59: "A stop every month renews the bearing; a long overhaul every year renews the pump and the bearing. What is the plan worth over two years, and how available is the line?"

- **Status:** built: a `"preventive"` spec's `"shutdown"` given as a
  list of the diagram's shutdowns, valued over a horizon by
  `point_availability`, `mission_availability`, `expected_events`,
  `expected_cost`, `expected_npv` and the windows, with no simulation.
- **Who asks, and why:** the planner of a line with more than one kind
  of outage (a short stop on a period, a long overhaul, outages at given
  times), where a part is renewed at each and the renewal takes as long
  as the outage it is done in. A task naming one shutdown could not say
  this.
- **What they know:** a line of a pump (Weibull 20,000 h and 2.5,
  repairs lognormal, 6,000 each, renewed only at the overhaul for 2,500)
  and a bearing (repairs exponential, 12 h mean, 1,500 each, renewed at
  both for 200); 400 an hour down; a stop every 730 h for 4 h (300 each)
  and an overhaul every 8,760 h from 365 for 48 h (5,000 each).
- **What they want back:** the plan's cost and value over two years at
  8% a year, the failures and renewals to expect, and the availability.
- **How it is solved:** numerically, as a plan of replacements is
  (UC-51): the part's renewal times are its shutdowns' starts merged, up
  to the first after the horizon, and the part is followed stretch by
  stretch between them (`_block_replacement.plan_availability`), each
  stretch's grid taking the length of the renewal that starts it (its
  own shut's) and the shutdowns' windows holding it off line
  (`MaskedCurve`). The simulation (Python only) renews it at the first
  start of any of its shutdowns, for that shut's length
  (`_Preventive.due`, `duration_at`). The renewals repeat on no interval
  of the part's own, so the long-run methods refuse and name the values
  over a horizon; a long-run state, or a state in a renewal (whose shut
  and time left are unknown), is refused. Two of the shutdowns may not
  start at one time (which renewal is done there would not be said),
  and a task kept unless due or restoring part-way is at one shutdown.
- **Today (by hand, before it was built):** only by simulation, the
  bearing drawn as a block renewed at each of two shuts not being
  something a task could say. By hand for an exponential bearing alone
  (rate 1/3,000, repair rate 1/12), its two-state chain between
  renewals of their own lengths (4 h, 48 h) gives its availability at
  1,000 h and 9,200 h as 0.996016 and 0.996423; the built curve gives the
  same to 1e-6. The line, as built:

  ```python
  plan = line(bearing_life)   # the diagram above
  value = plan.expected_npv(2 * 8760.0, discount_rate=np.log(1.08) / 8760.0)
  # exponential bearing (mean 3,000 h): 141,458 undiscounted, 132,815
  #   discounted; availability 0.98508; bearing failures 5.75, renewals 24.90
  # Weibull bearing (3,000 h, 2.0): 113,611 and 106,994; availability
  #   0.98810; bearing failures 1.31, renewals 24.96
  ```

  The simulation (`cost(2 * 8760, mc_samples=4000, seed=1,
  control_variate=False, conditional=False)`) gives 141,834 ± 318 and
  113,493 ± 175.
- **Checks:** `test_shutdowns_several.py`: a list of one shutdown its
  shutdown's values to 1e-10 (on a period and at given times); two
  shutdowns of one length one shutdown at the merged times, to 1e-10; an
  exponential block against its chain between renewals of two lengths
  written out by hand; the simulation from new, from an age and from a
  repair going on, 20,000 seeded runs within four standard errors; the
  refusals; saving. The catalogue's "a block renewed at several
  shutdowns" runs every analysis against its route.
- **Learned / open questions:**
  - A block kept unless due, or tested, at shutdowns at given times is
    still simulated: its recursion keeps the units by age on a grid of
    one step from one inspection to the next, which stretches of
    different lengths do not share.
  - The same block drawn as two blocks in series is a different system
    (each renewed at only its own shut), not this one.

### UC-22: "A pump's 6-monthly overhaul restores it only partly (a fitted Kijima restoration factor), and every third overhaul replaces it. What availability, failures and cost per year, against overhauls that renew it, and which overhaul interval is cheapest?"

- **Status:** built (#398): a `"preventive"` spec's `"restoration"` (Kijima's
  model and `q`, or a fitted `GeneralizedRenewal`), `"replace_every"` and
  `"replacement_cost"`, simulated by `availability`, `cost`,
  `simulate_timelines`, `cost_by_window` and
  `spares_demand(method="simulate")`. The record below is the
  hand-worked answer it was checked against.
- **Who asks, and why:** a reliability engineer who has fitted a
  generalised renewal process (Kijima I, restoration factor `q = 0.3`)
  to the overhaul history of a fleet of pumps, and finds an overhaul
  takes away only 70% of the age the pump gained since its last one. The
  plan has always been priced as if each overhaul renewed the pump.
- **What they know:** the pump's life in operating hours (Weibull,
  `alpha = 9000`, `beta = 2.5`); a failure is repaired by replacing the
  pump (as new; exponential repair, mean 24 h; 20,000 a failure, lost
  production included); an overhaul every 6 months (4380 h, on the
  calendar, skipped while the pump is down), 24 h long, 2,500 each;
  every third overhaul replaces the pump instead, at 9,000; a horizon of
  10 years (87,600 h), from new. Model time only: hours, no dates.
- **What they want back:** per year, the expected failures, overhauls
  that restore and overhauls that replace, the cost, and the
  availability; the same with overhauls that renew (today's plan); and
  the cost per year at overhaul intervals of 3, 4, 6, 9 and 12 months.
- **How it is solved:** simulated (a partial restoration does not renew
  the unit, so its failures are not a renewal process's and the exact
  methods do not apply). The overhaul keeps the unit's virtual age
  (Kijima I: `v <- v + q x`; Kijima II: `v <- q (v + x)`, `x` the
  operating time since the last action), and the next life is drawn
  given it, as an imperfect repair's is; every Nth overhaul since the
  unit was last put in as new replaces it. The event loop's imperfect
  repair stand-in keeps the virtual age, so it is extended to the
  overhaul; `availability`, `cost`, `simulate_timelines` and
  `cost_by_window` then answer. The interval is chosen by simulating each
  candidate with the same seed.
- **Today (by hand):** RePyability takes an overhaul only as a renewal.
  The overhauls that renew are exact; the partial restoration is
  simulated directly, written out from Kijima's definition in numpy
  (`direct` below, 4,000 runs a case).

  ```python
  import numpy as np
  import surpyval as surv
  from repyability import RepairableRBD

  ALPHA, BETA, YEAR = 9000.0, 2.5, 8760.0
  HORIZON = 10 * YEAR
  COSTS = dict(failure=20000.0, overhaul=2500.0, replacement=9000.0)

  def as_new(interval):  # today: the overhaul renews the pump
      return RepairableRBD(
          [("s", "pump"), ("pump", "t")],
          {"pump": {
              "reliability": surv.Weibull.from_params([ALPHA, BETA]),
              "repairability": surv.Exponential.from_params([1 / 24.0]),
              "repair_cost": COSTS["failure"],
              "preventive": {
                  "interval": interval, "policy": "block",
                  "duration": surv.ExactEventTime.from_params([24.0]),
                  "cost": COSTS["overhaul"],
              },
          }},
      )

  def direct(interval, q, kijima, every, n, seed):
      """Per year: failures, restoring and replacing overhauls, cost;
      and the availability, simulated from Kijima's definition."""
      rng = np.random.default_rng(seed)
      out = np.zeros((n, 5))
      for r in range(n):
          t = v = up = 0.0
          count = fails = restored = replaced = 0
          while t < HORIZON:
              # A life from virtual age v: H(v + X) = H(v) + E.
              life = ALPHA * ((v / ALPHA) ** BETA + rng.exponential()) ** (1 / BETA) - v
              due = (np.floor(t / interval) + 1.0) * interval
              if t + life <= due:  # fails first: repaired as new
                  if t + life >= HORIZON:
                      up += HORIZON - t
                      break
                  up += life
                  fails += 1
                  t += life + rng.exponential(24.0)
                  v, count = 0.0, 0
                  continue
              if due >= HORIZON:
                  up += HORIZON - t
                  break
              x = due - t  # operated since the last action
              up += x
              if every is not None and count + 1 >= every:
                  v, count, replaced = 0.0, 0, replaced + 1
              else:
                  v = v + q * x if kijima == "kijima1" else q * (v + x)
                  count, restored = count + 1, restored + 1
              t = due + 24.0  # down, not ageing, for the overhaul
          cost = (fails * COSTS["failure"] + restored * COSTS["overhaul"]
                  + replaced * COSTS["replacement"])
          out[r] = (fails, restored, replaced, cost, up / HORIZON)
      return out.mean(axis=0), out.std(axis=0, ddof=1) / np.sqrt(n)
  ```

  Per year (± one standard error of the simulated ones):

  | Overhaul every 6 months | Failures | Restoring | Replacing | Cost | Availability |
  |---|---|---|---|---|---|
  | Renews (today, exact) | 0.3055 | 1.896 | 0 | 10,851 | 0.99397 |
  | Renews (`direct`, `q = 0`) | 0.3015 ± 0.0026 | 1.896 | 0 | 10,771 ± 52 | 0.99398 |
  | `q = 0.3`, never replaced | 0.6819 ± 0.0024 | 1.895 | 0 | 18,375 ± 47 | 0.99296 |
  | `q = 0.3`, every third replaces | 0.4976 ± 0.0029 | 1.498 | 0.397 | 17,273 ± 51 | 0.99345 |
  | `q = 1` (as bad as old) | 1.0495 ± 0.0023 | 1.894 | 0 | 25,726 ± 46 | 0.99194 |

  The interval, with `q = 0.3` and every third overhaul replacing (seed
  2), against overhauls that renew (exact):

  | Interval | 3 months | 4 months | 6 months | 9 months | 12 months |
  |---|---|---|---|---|---|
  | Cost per year, `q = 0.3`, every third | 21,530 ± 37 | 18,577 ± 45 | **17,259 ± 51** | 18,117 ± 52 | 19,046 ± 50 |
  | Availability | 0.98876 | 0.99123 | 0.99346 | 0.99453 | 0.99526 |
  | Cost per year, renewing | 11,991 | **10,685** | 10,851 | 13,166 | 15,565 |

  Priced as renewals the plan costs about 10,900 a year; with the fitted
  restoration it costs about 17,300, and the failures more than double.
  Replacing at every third overhaul pays (17,300 against 18,400 for
  never replacing), and 6 months stays the cheapest interval, where the
  renewal model put it at 4.

- **Built:** the overhaul's `"restoration"` and every third replacing,
  simulated (4,000 runs, seed 1):

  ```python
  def restored(interval, q, every=None):  # as as_new, the overhaul partial
      preventive = {
          "interval": interval, "policy": "block",
          "duration": surv.ExactEventTime.from_params([24.0]),
          "cost": COSTS["overhaul"],
          "restoration": {"model": "kijima1", "q": q},  # or the fitted
      }                                                 # GeneralizedRenewal
      if every is not None:
          preventive["replace_every"] = every
          preventive["replacement_cost"] = COSTS["replacement"]
      return RepairableRBD(
          [("s", "pump"), ("pump", "t")],
          {"pump": {
              "reliability": surv.Weibull.from_params([ALPHA, BETA]),
              "repairability": surv.Exponential.from_params([1 / 24.0]),
              "repair_cost": COSTS["failure"],
              "preventive": preventive,
          }},
      )

  run = restored(YEAR / 2, 0.3, every=3).availability(
      HORIZON, mc_samples=4000, seed=1, control_variate=False
  )
  run.cost.by_category["repair"] / COSTS["failure"] / 10   # failures a year
  run.cost.mean / 10, run.mean_availability
  ```

  | Overhaul every 6 months | Failures a year | Cost a year | Availability | `direct` |
  |---|---|---|---|---|
  | `q = 0.3`, never replaced | 0.6785 | 18,308 | 0.99294 | 0.6819 ± 0.0024, 18,375 ± 47 |
  | `q = 0.3`, every third replaces | 0.4960 | 17,247 | 0.99344 | 0.4976 ± 0.0029, 17,273 ± 51 |
  | `q = 1` | 1.0454 | 25,642 | 0.99194 | 1.0495 ± 0.0023, 25,726 ± 46 |

  The interval, as the guide's example runs it (2,000 runs, seed 1):
  21,550, 18,574, **17,292**, 18,176 and 18,961 a year at 3, 4, 6, 9 and
  12 months, against `direct`'s 21,530, 18,577, 17,259, 18,117 and
  19,046 (± about 50).
- **Checks:** `test_pm_restoration.py`: the simulation against a direct
  simulation written in the test from Kijima's definition (failures,
  tasks that restore and that replace, up time) for Kijima I and II,
  the block, age and condition policies, every third replacing, and
  tasks and repairs that take time, within four standard errors; from a
  virtual age; with minimal repairs and Kijima II overhauls in no time,
  every second replacing, the cost over whole cycles is
  `Repairable.overhaul_replace_cost_rate`'s, which is exact; `q = 1` with
  instant tasks fails as often as with no task at all (the renewal
  function, exact); `q = 0` is today's diagram to the last bit, with its
  exact routes; the replacement's cost and spares; the refusals.
- **Learned / open questions:**
  - Priced as renewals the plan understates the failures by more than
    half and the cost by 60%, and puts the cheapest interval at 4 months
    instead of 6.
  - Kijima I with `q = 0` is a renewal only while the unit's repairs
    renew it: after imperfect repairs the unit is older than new at its
    task, and Kijima I takes away only the age since the last action.
    Only the exact renewals are taken as no restoration.
  - From a state, a unit restored partly takes its virtual age at its
    last action and its age since, and the age policy's clock is taken
    to start at that action (true when its repairs renew it; with
    imperfect repairs too, a state is refused, as for imperfect repair
    alone). With `"replace_every"` a state is refused: it does not say
    how many tasks the unit has had since it was renewed.
  - Not built: with a calendar policy (worked out for a unit put in as
    new), a degradation level (not a virtual age) or an opportunity (an
    early renewal at a group's stop); imperfect repair under the
    condition policy stays refused (the same code may take it, but it
    needs checks of its own).
  - Exact routes for a restoration that is clearly a renewal or clearly
    nothing are open: `q = 1` with instant tasks is no task at all (the
    unit's own renewal process), which the exact methods could take.

### UC-23: "The line is shut 3 days every 12 months (in hours); every block gets its PM then, and the bearing is replaced if it is older than 18 months. What availability, how much of the downtime and cost is the shut's, how many failures between shuts, and is a 9- or 18-month shut cheaper?"

- **Status:** built: `RepairableRBD(..., shutdowns={"line": {"period",
  "offset", "duration", "scope", "cost", "idle_ageing"}})`, and the work
  given on each block (`"preventive": {"shutdown": "line"}`, with
  `"older_than"`; `"inspection": {"shutdown": "line"}`). Exact and
  numerical by default, simulated on request.
- **Who asks, and why:** a maintenance planner whose line stops for an
  annual shutdown: every block's PM is done in it, the bearing is changed
  only if it has run long enough, and the shutdown itself costs (crews,
  scaffolding) and loses production. They want to know what the shut
  costs against what it buys, and whether to shut more or less often.
- **What they know:** three blocks in series: a pump (Weibull 30,000 h,
  shape 2), a motor (Weibull 60,000 h, shape 1.5) and a bearing (Weibull
  20,000 h, shape 3), each repaired in about 24 h (exponential) at 20,000
  a failure; PM at the shut 3,000, 2,000 and 1,500; the shut every 8,760 h
  for 72 h, 10,000 each; lost production 500 an hour; the bearing
  replaced at a shut once older than 13,140 h (18 months). Model time
  only: hours from new, no dates.
- **What they want back:** the long-run availability and cost a year;
  how much of the downtime and of the cost is the shut's; the failures a
  year (between shuts); the same at 9- and 18-month shuts; and over 10
  years the cost by category, with the shut's own.
- **How it is solved:** a task bound to a periodic shut *is* today's
  schedule aligned with it: a block renewed at every shut is block
  replacement with the shut's period, its offset (the time of the first
  shut, a new field of `_Preventive`, which numba's loop takes too) and
  a fixed duration; a test at every shut an inspection likewise (which
  has its offset already). They are translated so at construction, and
  every exact method takes them as it is. The shut's windows are a
  deterministic mask: the blocks in scope held at 0 inside them (the
  long run's grid and the integrals' pieces get the windows' edges), each
  start a planned outage at an exact time, and their Birnbaum importance
  0 while held. "Older than X" is replacement on condition with the
  decision on the age (`_condition_replacement`'s recursion, the rule
  generalised; numerical). The simulation has the windows as events of
  their own, the scope masked from the structure while the blocks' own
  processes go on (`"idle_ageing"`), or a paused block's pending event
  shifted by the shut's length.
- **Today (by hand):** equal block schedules approximate the shut: each
  block replaced every 8,760 h for 72 h (the bearing every 17,520 h,
  whatever its age), and the shut's cost added by hand:

  ```python
  def today(months, bearing_every=2):
      fixed = surv.ExactEventTime.from_params([72.0])
      blocks = {}
      for name, life in LIVES.items():
          every = bearing_every if name == "bearing" else 1
          blocks[name] = {
              "reliability": life,
              "repairability": E([1 / 24.0]),
              "repair_cost": 20000.0,
              "preventive": {
                  "interval": every * months * YEAR / 12, "policy": "block",
                  "duration": fixed, "cost": PM[name],
              },
          }
      return RepairableRBD(EDGES, blocks, downtime_cost_rate=500.0)

  rbd = today(12)
  rbd.mean_availability()                                  # 0.99072
  rbd.expected_cost_rate() * YEAR + 10000                  # 64,137 a year
  rbd.system_failure_frequency() * YEAR                    # 0.3869
  ```

  | Shut every | 9 months | 12 months | 18 months |
  |---|---|---|---|
  | Availability | 0.98830 | 0.99072 | 0.99306 |
  | Cost a year (shut's cost by hand) | 77,721 | 64,137 | 51,624 |
  | Failures a year | 0.2726 | 0.3869 | 0.5344 |

  Its shortcomings: the bearing is replaced every second block time
  whatever its age (one renewed by a repair a week before is changed
  anyway), so "older than X" cannot be said; the shut's cost is outside
  the model, and its downtime is the blocks' own (a block in scope with
  no PM of its own is not held down, and its failures in the shut count
  against the system); the shut's share of the downtime cannot be read
  off; shuts at given times cannot be said at all.
- **Built:**

  ```python
  def line(months, older_than=1.5 * YEAR):
      blocks = {}
      for name, life in LIVES.items():
          preventive = {"shutdown": "line", "cost": PM[name]}
          if name == "bearing":
              preventive["older_than"] = older_than
          blocks[name] = {"reliability": life, "repairability": E([1 / 24.0]),
                          "repair_cost": 20000.0, "preventive": preventive}
      return RepairableRBD(
          EDGES, blocks,
          shutdowns={"line": {"period": months * YEAR / 12, "duration": 72.0,
                              "cost": 10000.0}},
          downtime_cost_rate=500.0,
      )
  ```

  | Shut every | 9 months | 12 months | 18 months |
  |---|---|---|---|
  | Availability | 0.98795 | 0.99062 | 0.99303 |
  | Cost a year | 81,269 | 65,009 | **51,778** |
  | Failures a year (between shuts) | 0.4004 | 0.4237 | 0.5464 |

  At 12 months the unavailability is 0.00938, of which the shut's 72 h a
  year (0.00822) is 88%; of 65,009 a year, the shut's own cost and its
  lost production (10,000 + 36,000) are 71%. Over 10 years from new
  (`expected_cost(87600)`): 594,093, of which repairs 82,334, PM 48,672,
  lost production 373,087 and the shuts 90,000; 9 shuts, 8.98 planned
  outages, 4.10 failures. Simulated (2,000 runs, seed 1): 592,899 ±
  1,331, availability 0.991480 against the exact 0.991482, 4.04 failures
  and 8.99 planned outages. The 18-month shut is the cheapest: the
  shuts' downtime and cost fall faster than the failures between them
  rise.
- **Checks:** `test_shutdowns.py`: closed forms for one exponential
  block shut every period (long-run availability `(1 - D/P) mu/(lam +
  mu)`, the point availability in and out of a shut, the planned outages
  `sum A(s-)`, the failures, the costs and the NPV's discounting); a
  block renewed at a shut in no time against block replacement from the
  matching state, and a test at a shut against an inspection with its
  offset; a block renewed at each shut (instant repair) against
  `lam (1 - D/P)`; a paused block against its own curve shifted by the
  shuts' time; "older than" between renewing at every shut and never;
  the simulation against all of these, and the catalogue's diagrams
  exact against simulated (`test_catalogue.py`); both engines to the last
  bit on tasks at a shut in no time (`test_simulation_engines.py`);
  units (`test_units.py`); saving; the refusals.
- **Learned / open questions:**
  - A block's age at a shut is its age since it was put in service: one
    renewed at the last shut is `period - duration` old at the next, so
    "older than 12 months" at 12-month shuts replaces it every *other*
    shut.
  - In this example the 18-month shut is cheapest, though the failures
    between shuts rise by a third; the "today" approximation agreed on
    the ranking but not the failures (it changes the bearing on a fixed
    count of shuts, whatever its age).
  - Not built: the masked windows in numba's loop (it runs shuts in no
    time that cost nothing, which are their tasks alone); shuts of
    different calendars that overlap; standing still a block with a
    calendar of its own, inspected and kept at a shut, nested, in a
    standby or common-cause group, a maintenance group or behind limited
    repair crews (refused); importance measures, capacities, the first
    failure, spares, allocations, parameter uncertainty, the interval
    searches, `plan_vs_actual` and the crews' chain with shutdowns
    (refused, in plain words); adding the shut's period to
    `optimal_replacement_intervals`.

### UC-24: "Our outages are planned at given times, each with a duration and a scope: some blocks are renewed in them, others restored. What does the plan cost by window, and what is it worth?"

- **Status:** built: the same `shutdowns`, at `"times"` with a
  `"scope"`, and the work on each block (`"preventive": {"shutdown":
  ..., "restoration": ...}`). Where every job renews its block,
  `expected_npv`, `expected_cost`, `expected_events_by_window` and the
  other values over a horizon are worked out (numerical, as block
  replacement is); a job that restores part-way (UC-22) is simulated by
  `availability` and `cost`, and the exact methods say so. The outages
  end, so the long run is refused.
- **Who asks, and why:** a planner laying out the next four years of
  outages, irregularly spaced, who wants the plan's cash flows.
- **What they know:** the line of UC-23; outages at 3,000, 12,000 and
  26,000 h, 72 h each, holding the pump and motor off line, 10,000 each;
  the pump renewed in each, the motor restored (Kijima I, `q = 0.5`).
- **What they want back:** the cost in each year, and its present value.
- **How it is solved:** a block renewed at the outages is a block
  replaced at their times (UC-51's stretches, each replacement taking
  the outage's length), the blocks in scope are held off line by the
  same mask as on a period, at the given windows, and each outage's
  cost is an event at its start. Simulated: the windows at their times,
  the tasks bound to them at those times (`_Preventive.due` and
  `_Inspection.due` read the times). A list of different outages is
  several shutdowns, each with its times, duration, scope and cost; no
  second record (an `Outage` class) was added beside `shutdowns` and
  `Opportunities.on_diagram`, which writes them.
- **Today (by hand, and as built):** the cost to each year's end by
  `cost(..., seed=1)`, differenced (2,000 runs each):

  ```python
  ends = YEAR * np.arange(1, 5)
  runs = np.vstack([rbd.cost(float(t), mc_samples=2000, seed=1).samples
                    for t in ends])
  np.diff(runs, axis=0, prepend=0.0).mean(axis=1)
  # [56,733, 68,541, 78,070, 21,466]  (± 317, 489, 577, 525)
  ```

  Discounted at 8% a year at each year's middle, about 195,400. The
  shutdowns' own cost is 10,000 at each of the three, and each run's
  `shutdowns` is 3.
- **As built, renewing both blocks** (the motor renewed too, at 2,000):

  ```python
  value = rbd.expected_npv(4 * YEAR, discount_rate=np.log(1.08) / YEAR,
                           periods=4)
  # by year: 56,310, 69,046, 76,488, 19,447; in all 221,292
  value.cost                              # 193,053.8 at 8% a year
  value.cost_by_category["shutdown"]      # 26,697.2 (10,000 at each)
  rbd.mission_availability(4 * YEAR)      # 0.99238
  rbd.cost(4 * YEAR, mc_samples=4000, seed=1, control_variate=False)
  # 220,643 ± 551, simulated
  ```

  `maintenance_effect(4 * YEAR)` splits the 267.0 h down into 215.8
  planned and 51.3 unplanned, exactly (215.8 and 50.8 simulated).
- **Checks:** `test_shutdowns.py`: outages at a period's times against
  the shutdown on that period (to 1e-10); one outage renewing a unit
  against its replacement at that time and the window by hand; the
  simulation, from new and from a state; the outages' count and cost;
  the long run's refusal and what is left to the simulation.
- **Learned / open questions:**
  - A shut at time 0 holds its blocks but does no work on them (a
    task falls due after 0, as in the simulation).
  - A block is worked on at one shutdown's times: one renewed in
    outages of different lengths or scopes (two shutdowns) is not said
    yet. Nor is a restoration to a given virtual age: a job restores by
    a Kijima factor (UC-22).
  - A block kept unless it is due (`"older_than"`, on condition) at
    outages at given times is numerical too: its recursion runs stretch
    by stretch, the kept units' ages moved onto each stretch's grid
    keeping their mass and mean age. Equally spaced times give the
    period's values (within 1.1e-8), a threshold of 0 renewing at every
    outage, and an age past the horizon no task, to the grid's
    first-order error (2.2e-7 at 2,000 steps a stretch, halving as the
    steps double). One tested at them is simulated: its recursion is on
    a period.
  - `expected_npv` could take the simulated mean where the exact one
    refuses, as `cost_by_window` does now (with the schedule README's
    UC-106).

### UC-51: "The pump is replaced at 8,000, 14,000 and 26,000 hours, not on one interval. What will that plan cost over four years, what is it worth at 8%, and how available is the line?"

- **Status:** built: a `"preventive"` spec's `"replace_at"`, valued over
  a horizon by `expected_npv`, `expected_cost`, `expected_events`,
  `mission_availability` and `point_availability`, with no simulation.
- **Who asks, and why:** a planner whose jobs are a list of times (the
  outages there are, the budget's years), not one interval; every later
  question about a plan on a timeline (outages with a scope, upgrades,
  re-planning from today) starts from this one.
- **What they know:** a line of a pump (Weibull life, 12,000 h and shape
  2.5; repairs lognormal, 9,000 each) and a motor (Weibull 40,000 h and
  1.5; 15,000 each), 400 an hour while the line is down; the pump
  replaced at 8,000, 14,000 and 26,000 h if it is up, at 3,000 and about
  12 hours each.
- **What they want back:** the cost in each year and its present value,
  the replacements and failures to expect, and the availability.
- **How it is solved:** numerically, as block replacement is, which it is
  at any list of times: the unit is followed stretch by stretch, from
  one time to the next, each on a grid of its own length
  (`_block_replacement.plan_availability`), the repairs and replacements
  still going on at a time carried onto the next stretch's grid; each
  replacement is an event at its exact time, counted and discounted
  there. After the last time the unit is replaced no more. From a state
  the times are counted from now.
- **Today (by hand, before it was built):** only by simulation (the
  times given to a shutdown of no length, the pump's task bound to it),
  or, for equal gaps, block replacement on a period. As built (its own
  simulation, `cost(4 * 8760, mc_samples=4000, seed=1,
  control_variate=False)`, gives 91,867 ± 657):

  ```python
  plan = line({"replace_at": [8_000.0, 14_000.0, 26_000.0],
               "duration": LN([2.5, 0.3]), "cost": 3_000.0})
  value = plan.expected_npv(4 * 8760.0, discount_rate=np.log(1.08) / 8760.0,
                            periods=4)
  value.undiscounted_cost, value.cost   # 91,650.6 and 77,679.1
  # by year: 19,886, 20,116, 32,597, 19,052
  plan.expected_events(4 * 8760.0)      # pump: 1.586 failures, 2.990 replacements
  plan.mission_availability(4 * 8760.0) # 0.99588
  ```

  Block replacement every 8,000 h costs 78,144.8 at the same rate.
- **Checks:** `test_replace_at.py`: equally spaced times against block
  replacement on that period (to 1e-10); an exponential unit against its
  two-state chain between replacements that take a fixed time, and a
  Weibull unit that fails once at most, in closed form; replacements
  discounted at their times; uneven stretches against grids four times
  as fine; the simulation, from new and from a state; the refusals.
- **Learned / open questions:**
  - A plan ends, so there is no long run to ask for: the long-run
    methods refuse and say to ask for a horizon.
  - The stretch after the last time is as long as the horizon needs, on
    the other stretches' step, up to 80,000 steps: a horizon tens of
    times the plan's longest gap past its last time is followed more
    coarsely.
  - A stretch far shorter than the repairs cannot be followed on its
    grid (as a block interval cannot) and refuses.
  - `plan_vs_actual` values the rest from today on the same diagram,
    where a plan's times would be counted again: refused for now; the
    rest is `expected_npv(state=)` on a diagram with the times still to
    come.
  - The compiled engine leaves a plan to the Python loop.

### UC-52: "The pump is worn. Is upgrading it at 2,000 hours for 30,000 worth it, or should we retire it at 6,000 hours and sell it for 8,000?"

- **Status:** built: a component spec's `"upgrade"`, and `retire_at=`
  and `salvage=` on `expected_npv`.
- **Who asks, and why:** whoever holds the capital budget: an upgrade, a
  retirement and a resale are what a net present value is for.
- **What they know:** a pump failing every 500 h on average, repaired in
  50 at 2,000 a repair, earning 40 an hour while it works; an upgrade at
  2,000 h, for 30,000, to a pump failing every 2,000 h; or its sale for
  8,000 at 6,000 h; 8% a year, over 8,000 h.
- **What they want back:** each plan's net present value, with the
  capital and the salvage in the cash flows.
- **How it is solved:** an upgrade is a replacement at its time by a unit
  of another life (UC-51's stretches, the stretches from the upgrade on
  with the new life), the capital cost an event at that time. A
  retirement cuts the valuation at its time. A salvage is credited at
  the end and discounted from there; by age, its expected value over the
  age of the unit in service (never failed, or put in at the end of a
  repair and up since), for a plain component from new.
- **Today (by hand, before it was built):** the two-state chains either
  side of the upgrade, integrated against `exp(-r t)` in closed form
  (the test's `worth`): 252,977.9 kept as it is, 253,936.5 upgraded,
  199,015.8 retired at 6,000 h with the sale. As built:

  ```python
  kept = pump().expected_npv(8000.0, discount_rate=r, value_rate=40.0)
  upgraded = pump(upgrade={"at": 2000.0, "reliability": E([1 / 2000.0]),
                           "cost": 30000.0}).expected_npv(
      8000.0, discount_rate=r, value_rate=40.0)
  retired = pump().expected_npv(8000.0, discount_rate=r, value_rate=40.0,
                                retire_at=6000.0, salvage=8000.0)
  kept.npv, upgraded.npv, retired.npv  # 252,977.9, 253,936.5, 199,015.8
  ```
- **Checks:** `test_upgrade_retire_salvage.py`: an upgrade to the same
  life at no cost against a replacement at that time (to 1e-10);
  memoryless units either side of an upgrade, and a Weibull unit that
  fails once at most, in closed form; the capital cost at its time;
  retirement at the horizon (nothing changes) and before it (the shorter
  valuation); a constant salvage, `value * exp(-r T)`; a salvage by age
  of a memoryless unit against its age's closed form.
- **Learned / open questions:**
  - Simulated too (`availability`, `cost`, `npv_distribution`,
    `compare_npv`, in Python): a life that starts at or after the
    upgrade's time is the upgrade's, turned from the same uniform of the
    component's `FAILURE` stream as the old life would have been
    (`_event_loop._UpgradedComponent`), so an upgrade to the same life is
    a replacement at its time draw for draw, and `compare_npv` against
    keeping the old pump matches the runs. The capital cost is charged
    at its time in every run that reaches it. For the pump above,
    `compare_npv(kept, 8000, mc_samples=10000, seed=1)` gives the
    upgrade 864 ± 107 more (958.6 exact), better in 51% of the runs; its
    own runs' NPV has p10 240,386 and p90 266,604.
  - An upgraded component takes no maintenance or tests of its own yet,
    and the long run, the spares counts and `plan_vs_actual` refuse it.
  - A salvage by age is a plain component's from new; any other takes a
    number.
  - A retirement is the system's; a component's is not said yet.

### UC-60: "The pump is block-replaced every 4,000 hours. In year 3 we fit a better model and keep replacing it on the same interval. What is that worth over eight years?"

- **Status:** built: a component spec's `"upgrade"` with a
  `"preventive"` of `"policy": "block"` on its own interval.
- **Who asks, and why:** the capital planner whose upgrade does not end
  the maintenance plan: the new model is serviced as the old one was.
- **What they know:** a pump (Weibull 6,000 h and 2.0; repairs
  exponential, 24 h mean, 5,000 each), replaced every 4,000 h in 12 h
  for 2,500; 400 an hour down; an upgrade at 26,280 h (year 3) to a
  Weibull of 12,000 h and 2.0, for 40,000; 8% a year over 8 years.
- **What they want back:** the plan's cost and value with and without
  the upgrade, and how sure the difference is.
- **How it is solved:** the upgrade is one more replacement of the
  block policy, at its time, at the policy's cost and in its time, beside
  the capital cost; the units put into service from it have the new
  life. Over a horizon its block times and the upgrade are a plan's
  times (UC-51's stretches, the lives switching at the upgrade); the
  simulation draws each life from the life in service when it starts
  (UC-52). An upgrade at a block time is that block replacement. The
  calendar counts from now (a `since_scheduled` is refused), and there
  is no long run (refused, naming the values over a horizon).
- **Today (by hand, before it was built):** an upgrade refused any task
  of its own; a plan of `replace_at` times with a second diagram for the
  new life, joined by hand. A memoryless unit's chain between
  replacements, its rate changing at the upgrade, is the test's
  reference. As built: kept, 220,736.8 undiscounted and 163,830.7
  discounted, availability 0.99482; upgraded, 223,084.5 and 171,592.5,
  0.99571. `compare_npv(kept, mc_samples=4000, seed=1)` gives the
  upgrade -7,251 ± 308 (-7,761.8 exact): it does not pay over 8 years.
- **Checks:** `test_upgrade_maintenance.py`: an upgrade to the same life
  at a block time is block replacement (curve and events to 1e-10; its
  NPV equals the same plan of block times to 1e-10, and block
  replacement's to 2.5e-10, integrated on other pieces); between block
  times, one more replacement (a plan at the merged times, to 1e-10); a
  memoryless unit against its chain; the simulation from new and from
  an age (20,000 runs, four standard errors); the refusals. The
  catalogue's "upgraded at a time, block-replaced".
- **Learned / open questions:** age replacement and tests on an upgraded
  part (built: UC-72), its long run after the upgrade, its spares and
  `plan_vs_actual`,
  and retiring a single part (`retire_at={node: t}`) are left for a
  later use case.

### UC-66: "Our pump's seals are a redundant pair, and the cartridge is replaced whole once both have failed. What is its plan worth?"

**Who asks.** The planner of UC-65, whose unit is a subassembly: a
seal cartridge with two seals in parallel, each with its own fitted
life, replaced as one part when it fails.

**What they know.** Each seal's life (exponential, 0.01 a day); the
cartridge's repair (exponential, mean 2 days) and prices.

**What they want back.** The plan's values with the cartridge's life
being the diagram of its seals, worked out exactly where the diagram's
functions allow and simulated otherwise, as for any life.

**How it is solved.** A `NonRepairableRBD` whose reliability changes
with time is taken by its functions, as any surpyval model with a
life's functions is (`_model_utils.by_functions`, `is_diagram_life`):
its `sf`, `ff`, `df`, `hf`, `Hf` and `mean` are the diagram's own, and
`qf` (new) inverts `ff` for a share up to a half and `sf` above, on
logarithms, by false position kept to a bracket, so a draw is seeded
from the streams as a model's is. So `UnitPlan(life=diagram)`, a spec's
`"reliability"` and `NonRepairable(diagram)` take it, saving takes it,
and every route treats it as a smooth life.

**The hand-worked answer.** The pair's life is `(1 - exp(-0.01 t))^2`
failed, a mean of `1/0.01 + 1/0.02 = 150` days, so repaired in a mean
of 2 days the cartridge is up `150 / 152 = 0.98684` of the time, which
`UnitPlan(pair, repair).diagram().mean_availability()` gives.

**Checks.** `test_diagram_life.py`: the parallel pair's `qf` against
its closed form, and a series pair of Weibulls of shape 2 against the
one Weibull it is, each to 1e-13 over shares from 1e-14 to 1 - 1e-9; a
unit whose life is the series pair against the unit of that one
Weibull, exact (long run, over time, NPV) and simulated (seeded
availability and NPV runs), to 1e-12; the parallel pair's availability
against `150 / 152`; a diagram taken by `NonRepairable` and a spec,
saved and loaded. A catalogue kind holds a diagram as a life.

**What was learned.** Nothing but the quantile was missing: a diagram
already had a life's functions. A nested `RepairableRBD`'s costs are
counted in the diagram it is a node of too, since 0.21.

### UC-64: "Once the pump is upgraded, what does it cost per year?"

- **Status:** built: the long-run methods of a diagram with an
  `"upgrade"` (`mean_availability`, `expected_cost_rate`, the importance
  measures by default, `replacement_cycle`, ...) give the long run once
  upgraded.
- **Who asks, what they know, what they want back:** the planner of
  UC-60, who has the upgrade over a horizon and wants the steady state
  after it: the availability and cost rate the plant settles to with
  the new model, to set a budget per year.
- **How it is solved:** after its upgrade a component has the new life
  for ever, so the long run is that of the diagram built with the new
  life (its block replacement kept), the time before the upgrade and
  its capital cost ignored. The long-run methods are asked of that
  diagram, which the diagram builds once. Asked over time (`x`,
  `window` or `state`), the measures follow the upgrade as before.
  `total_cost(horizon)`, the long-run rate times a horizon from 0,
  stays refused: the horizon starts before the upgrade.
- **Today (by hand, before it was built):** the long run was refused;
  the second diagram, built by hand with the new life, gave it.
- **Checks:** `test_upgrade_long_run.py`: each long-run method equals
  the diagram built with the new life (to 1e-12), with and without
  block replacement; a memoryless unit's `mu / (lambda' + mu)`; the
  routes say so; values over time still follow the upgrade.
- **Learned / open questions:** age replacement and tests on an
  upgraded part, its spares counts and `plan_vs_actual` across the
  upgrade, and retiring a single part are still open.

### UC-68: "I want to be 95% sure I don't lose more than x on downtime this year. What is the least I need to pay to make that happen?"

**Who asks.** An owner whose contracts, budgets and insurance are set on
a bad year, not the average one. Every optimiser so far takes expected
values; a bad year matters as much.

**What they know.** The system's diagram (or one unit's plan), its
repairs and tasks; the levers they could pull, each at its own price:
copies of a unit in parallel (redundancy), and a unit's maintenance
interval; a limit `x` on the year's downtime, in hours or in cost; how
sure (95%).

**What they want back.** The cheapest design whose bad year (95th
percentile) stays under `x`; the frontier of spend against the bad
year's downtime, so they see what each extra dollar buys; both the
planned and the unplanned downtime of every design (the mean and the bad
year's, in hours and cost), so the trade-off shows; and, when the levers
cannot reach `x`, which floor stopped them.

**Decisions (the owner's, 21 Nov 2026).**
- The target is **downtime only**: the system's hours down, or their cost
  (the diagram's `downtime_cost_rate` and any `value_rate` lost). Not
  total cost: spending to cut downtime raises the maintenance part.
- Spend is the decision and has no bound unless `budget=` is given.
- By default all system downtime counts; `downtime="unplanned"` counts
  failures only (the split of UC-25: down unplanned when it would still
  be down with every planned task finished).
- The risk measure is the downtime's quantile at `level` (0.95), or the
  mean of the worst share beyond it (`objective="cvar"`). The randomness
  is that of failures and repairs, the models taken as known (their
uncertainty is an option, `uncertainty=`, added after).
- "Sure" despite simulation noise: a design meets `x` only when an upper
  confidence bound on its percentile is under it (an order statistic,
  the binomial method, exact; the tail mean's bound is normal, and says
  so).

**How it is solved.** The risk measures sit in the money module
(`repyability.value._risk`), on priced outcomes. Each design is run by
`availability` on one seed (common random numbers), and each run's
downtime is `horizon - uptime`, its unplanned part the engines' own
(kept per run), the rest planned. The search is the allocations'
marginal analysis: from the diagram as given, each step takes the move
that lowers the bad year's downtime most per extra spend: a copy of a
node (drawn as `allocate_redundancy` draws a train of one node), or a
node's interval moved to a later candidate (any later one, as a
quantile can stay put over one step); its spend is the copies' prices
plus the change in the expected preventive cost. It stops at the first
design that meets `x`, or when no move lowers the downtime. (Its moves are
ranked by the bound, which is what meets `x`.) Every design that may be
cheaper than the cheapest found is then tried, up to 200 of them, and the
result's `cheapest` says whether they all were. The
frontier is the designs evaluated that no other beats on both spend and
downtime. Floors: the budget, the levers' caps, or planned task downtime
at or over the limit alone (shorter intervals add to it, and copies with
the same tasks do not remove it). A plan alone takes its one-node
diagram's method (`UnitPlan.least_spend_for_downtime`).

**The hand-worked answer.** A pump with exponential lives (mean 1,000 h)
and repairs (mean 50 h), up at the start, over 8,760 h: its downtime is
an alternating renewal process's occupation time, whose distribution is
exact by uniformisation (given `n` jumps at rate `L = max(λ, μ)`, the
`n + 1` spacings are Dirichlet(1, ..., 1), so `k` spent down sum to
`T × Beta(k, n + 1 - k)`). Its 95th percentile is **766.35 h** (median
393.08 h; no downtime at all with chance `exp(-8.76) = 0.000157`). 4,000
runs give 761.7 h (bound 783.3). A second pump at 5,000 brings the bad
year under 100 h (80.6 h, bound 90.2, from 1,000 runs); limits of 200,
50, 10 and 1 h are each met by copies, at a spend that rises as the
limit falls.

The trade-off: a wearing unit (Weibull, scale 4,000 h, shape 3; repairs
of mean 72 h) with an 8 h task every 8,000 h. To be 95% sure of under 10
h of *unplanned* downtime the interval must come down to 500 h (1,000
runs): the bad year's unplanned downtime falls from 347 h to 0, and
planned downtime rises from none to 136 h. With all downtime counted,
10 h cannot be reached by intervals: the planned task downtime is the
floor, and the answer says so.

**Checks.** `test_downtime_risk.py`: the single pump's percentile against
the exact distribution (within four of the quantile's standard errors,
seed fixed beforehand), and the distribution's ends; the quantile bound
against the binomial definition; level 0.5 on a symmetric loss is its
median; redundancy meets every limit at a rising spend; the frontier
never rises with spend; along the unplanned frontier planned downtime
rises; the planned floor and the budget floor named; seeded repeats and
cost as hours times the rate; a plan alone equal to its diagram; the
refusals. The bound's coverage at its stated rate is
`scripts/downtime_bound_coverage.py`, a study with fixed seeds: run on
25 November 2026, the 95% bound covered the exact 95th percentile
(766.35 h) in 970 of 1,000 repeats of 500 runs, 0.970 (99% interval
0.953 to 0.982), so it passes, a little conservative, as an order
statistic's bound is.

**What was learned.** The engines already split each run's downtime into
planned and unplanned, and then summed it; keeping it per run was all
the risk needed. Spares, crews and call-out, upgrades and parameter
uncertainty are levers still to add (filed).

**Crews and call-out (added after).** Who asks: the same owner, whose
downtime is jobs waiting for a crew. What they know: the crews they have
(`repair_crews`), what a crew costs (its salary at the `crew_cost_rate`,
and a price besides), and call-out contracts on offer (a fee per call,
a rate while engaged). Solved in the same search: `crews={"price": p,
"max": m}` adds a crew a step, at `p` and its salary; `call_out=[...]`
tries the contracts in order, each priced by its expected fees and time
engaged from its own runs. A design's spend now counts the change in
its expected inspection and crew costs, as well as its preventive cost.
Hand-worked answer: two pumps in parallel, each failing every 50 h on
average and repaired in 50 h, one crew. Both are down 0.4 of the time
(the chain on the pumps down has shares 1 : 2 : 2): 3,504 h a year. A
second crew, or a call-out at the first job waiting, makes the pumps
independent: both down a quarter of the time, 2,190 h; a third crew does
nothing more, and the search stops there. A group of units (standby,
load-sharing, identical) is one node to the levers: a copy is a second
group in parallel, and its units' repairs are the crews' jobs. Checks:
`test_downtime_risk.py`, the crew and call-out designs against the
diagram built with them on the same seed, their mean downtime against
the chain, the spend against the runs' crew cost, each kind of group,
and the refusals.

**Test intervals (added after).** For a unit whose failures hide until
a test finds them, `inspections={node: [intervals]}` moves its test
interval through the candidates, each at its tests' expected cost.
Hand-worked answer: a failure every 1,000 h on average, 20 h repairs,
a test at 50 every 2,000 h: 4,784 h down in a year (the exact value
over the horizon); every 1,000, 500, 250 and 100 h, 3,210, 1,925,
1,127 and 573 h, at 200, 650, 1,550 and about 4,150 more a year. The
simulated designs agree within four standard errors. A bad year stays
over 300 h even at 100 h: the levers' cap is named.

**Upgrades (added after).** "A better pump costs 3,000 more: is it the
cheapest way to stay under 400 h?" `upgrades={node: {"reliability":
better_life, "cost": price}}` (or a list of offers, tried in order)
gives the node's units the better life from the start, at the price
for each unit: a copy of an upgraded node is an upgraded unit too, and
pays it. Hand-worked answer: the pump of the first answer, its failures
every 4,000 h instead of 1,000, has its bad year's downtime exact by the
same uniformisation; 4,000 runs agree within four standard errors. An
upgrade at a later time (the spec's own `"upgrade"`) is not a lever
yet: a node that has one is refused. A load-sharing group's better life
must take the load, as its own does; one that cannot is refused before
the search.

**Parameter uncertainty (added after).** "The pump's life is fitted to
30 failures: how sure is 95% sure?" `uncertainty=True` (or the inputs
as `expected_npv_uncertainty` takes them) runs each design over
`n_draws` draws of the fitted models, the same draws and seeds for
every design (common random numbers still), the `mc_samples` runs
shared among the draws and pooled: the bad year is that of the
predictive distribution, and the result's `uncertainty` says what was
drawn, what was held as given (an upgrade's life among them), and that
the bound is approximate, as runs sharing a draw are not independent.
Hand-worked answer: the pump of the first answer, its rate fitted to 30
failures (1.2e-3 an hour); over 50 draws its downtime is the mixture of
each drawn rate's exact distribution, whose 95th percentile is 914.9 h;
4,000 runs give 917.2 h, against 846 h with the fitted rate taken as
known.

**Spares on the shelf (added after).** "Spares take a month to come:
how many do we hold to be 95% sure a bad year loses under 300 h, and how
many to be 90% sure no repair waits for one?" Who asks: the same owner,
and the stores planner. What they know: each part's lead time, what a
spare costs to hold, the spares held now. The analytic `spares_stock`
gave the long run with the demand taken as going on while a repair waits
(since corrected: a unit waiting for a spare makes no demand, a finite
source, exact for a constant rate replaced in no time); neither the stock's effect on downtime nor the chance of getting through
a horizon with no stock-out was answered. Solved with a shelf in the
Python event loop (`rbd/_shelves.py`): a stock `S`, each spare used
reordered at once and arriving `L` later, first in first out, so the
`k`-th demand's spare is ready at `max(t_k, t_{k-S} + L)` and its repair
starts then. A replacement takes a spare (as `spares_demand` counts
them: a failure repaired as new, a group's unit failures); a failure
repaired imperfectly takes one only if the shelf says so (`repairs`).
The draws are the run's without a shelf, so an unused stock changes
nothing. The compiled engine refuses a shelf (`_compiled.unsupported`),
as it must not differ. `least_spend_for_downtime(spares={node:
{"price": p, "lead_time": L, "max": m, "stock": s}})` adds spares a step
at `p` each, every design run with the shelf (the node's copies draw on
it); `spares_stock(method="simulate", horizon=, no_stockout=)` runs
stocks 0, 1, ... on one seed until the chance of no stock-out over the
horizon has its lower Clopper-Pearson bound over the target.
Hand-worked answers: (1) no stock and a lead time of 100 h on a unit
failing every 1,000 h with 10 h repairs is the unit with repairs of
`100 + Exp(0.1)`, exact over 10,000 h at 0.901396; 4,000 runs give
0.901192 (-0.4 standard errors). (2) With nothing ordered arriving in
the window, a bad window's downtime is under `Y` while the `(S + 1)`-th
failure is after `T - Y`: `P(Poisson(λ(T - Y)) <= S)`, 0.815 at 4 and
0.916 at 5 for a mean of 3, and at 90% the lever finds 5; the chance of
no stock-out is `P(N(T) <= S)`, which the simulated stock matches at
every stock. (3) One spare, 300 h lead time, a unit failing every
1,000 h repaired in no time: the long-run fill rate is `exp(-0.3) =
0.7408`, but a repair that waits keeps the unit down, so fewer demands
find the shelf empty: the chain of the waits, `w' = max(0, L - w - U)`,
gives 0.76923, and the simulation 0.76926. At three spares, where
stock-outs are rare, the long-run fill rate and stock-out probability
(0.99820 and 0.00229) and the simulation (0.99836, 0.00228) agree within
two standard errors. Checks: `test_spares_shelf.py`, these, a stock no
run uses up equal to no shelf bit for bit on each kind of node (plain,
imperfect repair, standby and identical groups, common cause, beside a
sub-system), the demands against `spares_demand`'s count, the bound's
coverage (under the true chance in 184 of 200 seeded repeats at 90%),
the refusals (repair crews, preventive tasks, tests, a sub-system's
components, a fleet). Still to add: a shelf with crews, tasks and tests,
and for a sub-system's components.

**The shelf with crews, tasks and tests (added after).** "Our pumps have
a 1,000 h task, a crew of one and spares that take 300 h: is the stock
still enough?" Rules, each the simplest that keeps the unit's own
process as it was: (a) with repair crews, a repair waiting for its spare
falls due as a crew's job only once the spare is in (an `Arrival` taken
among the failures at its instant), so no crew is held while a spare is
on its way; (b) a task that replaces the unit takes a spare, and with
the shelf empty is put off until it is in, the unit running on as it is:
should it fail first (its life was drawn when it was put in, so the loop
knows when), the failure takes the task's spare and waits for it, and
the task, its spare used, is not done; (c) a test that finds a hidden
failure takes a spare, the repair starting once the test is over and
the spare is in. Hand-worked answers: (1) age replacement at 500 h in
no time, failures at 1/1,000 h replaced in no time, no stock and 300 h
lead time: from each renewal, a failure before 500 h is down 300 h in a
cycle of `X + 300`, and otherwise the cycle is 800 h long, down
`(800 - X)+`: the long-run availability is 0.79408, and 400 runs of
200,000 h give 0.79536 (+1.8 standard errors); taken down to wait, it
would be 0.567. (2) Tests every 200 h in no time, the same lead: a cycle
is `200 / (1 - exp(-0.2)) + 200` long, up 1,000 h of it, 0.76726
against 0.76832 simulated (+1.4 standard errors). (3) A unit `p`
repaired in no time but waiting 200 h for its spare, and a unit `q`
with 20 h repairs, one crew: `q` never waits for `p`, so its uptime is
the run with no crews' (to 1e-12), and `p` is down `200 + π_q / μ` per
failure, `π_q = 2λ / (2λ + μ)` being `q`'s share under repair when the
spare comes. Checks: `test_spares_shelf.py`. Still refused, with the
reason: with crews, units a shutdown pauses. (Replacement on condition,
maintenance groups, early renewals at shutdowns, and tested units with crews
are UC-235.)

**The shelf in the diagram (added after).** "Our pump holds two spares
with a 12-week lead time: what is its availability and cost over the
year, and its timelines?" Who asks: the owner who has a shelf, not one
to size. What they know: the stock held and the lead time. Before, the
shelf lived only in `spares_stock(method="simulate")` and the `spares`
lever, so every other simulation took a spare as always at hand. Solved
as a spec key, `"spares": {"stock", "lead_time", "repairs"}`, held as
the diagram's shelves (each node's own, a sub-system's component's in
the sub-system's loop) and drawn on by every simulation through the
same loop; the routes that try their own shelves put theirs over the
spec's. The risk is an exact method that ignores the shelf: one check,
`_requirements._require_no_shelf`, sits in the checks of a node's
models that the exact routes make, in each unit's curve over time, and
(for every node at once) in the long-run grid and the crews' and
common-cause groups' chains, so all refuse but those of the given
probabilities or the structure alone. Building it showed the checks of
the models were not enough alone: a standby group's or a tested unit's
values over time, a block-replaced unit's long run and the chains do
not make them, and refused nothing until the check was put there too;
a test now runs every method on each kind of node a shelf takes. What the shelf is not
simulated for is refused when the diagram is built, with what to do; a
unit a shutdown pauses with crews is refused by the shutdowns' own
check first. Hand-worked answer: the spec's shelf is the shelf given to
the loop, bit for bit, on every kind of node it takes, so (1) of the
first shelf answer holds for it (0.901396 exact). Checks:
`test_spares_shelf.py`, and the catalogue's two diagrams with a shelf
(`test_analysis_routes.py`, `test_catalogue.py`). (A shelf across
levels is UC-236, and the compiled engine's UC-237.)

### UC-61: "Our plan has two outages a year that cost 300 each, and at each we renew the pump if it is past 500 hours. The expected NPV is fine; how bad could a run be?"

- **Status:** built: `npv_distribution`, `compare_npv` and
  `best_switch_time` take a diagram with `shutdowns`.
- **Who asks, and why:** the planner of UC-46 whose plan has planned
  outages (UC-23, UC-24) or renews parts at them (UC-56): the spread of
  the NPV was refused, though `cost()` gave the undiscounted spread and
  `expected_npv` the mean where it is exact.
- **What they know:** the diagram, its shutdowns (times or a period, a
  duration, a scope, a cost, opportunistic renewals), the value rate,
  the horizon and the rate.
- **What they want back:** UC-46's answer: each run's NPV, its
  percentiles, the chance below a hurdle, the CVaR; two plans compared
  run for run.
- **How it is solved (simulated):** the runs are priced as UC-46's,
  with three things the histories alone got wrong. A shut's cost is
  deterministic: charged at each of its starts in the window, in every
  run, discounted exactly. A component a shut holds off line shows a
  planned change down in its history, which is no task: the Python loop
  (the only engine that holds anything; numba's runs shuts in no time
  that cost nothing) marks each hold, and it is not charged. And the
  changes a hold hides (a failure while idle in the shut, a renewal made
  in it: a task at the shut that comes after the hold, an opportunistic
  renewal) are recorded beside the histories, each with its time and
  whether planned, and charged as a recorded change is. The public
  timelines are unchanged: what the system and a component's downtime
  saw is still the held view.
- **Today (by hand, before it was built):** refused, naming
  `expected_npv` and `cost()`. Pricing the histories as they were, the
  outage diagram of `test_shutdowns.py` (800 h, 300 runs) charged 393 a run of
  preventive work for 128 done (each hold taken as a task) and missed
  failures in the shuts; with the holds and hidden changes, each run's
  undiscounted cost is `cost().samples`' to 1e-10. Building it showed
  that a shut in no time with a cost was not charged by the simulation at
  all (0 against `expected_cost`'s 45 over 10 shuts); it is now.
- **Checks:** `test_npv_shutdowns.py`: at no discounting, each run
  against the simulation's own cost and uptime, and each category
  against `cost()`, for outages at given times (one standing a part
  still), opportunistic renewals in long shuts, a shut in no time and a
  part with its own tasks held by shuts that do no work on it; that
  those cases have holds and hidden changes to price; the mean against
  `expected_npv` (4,000 runs, a 99.99% interval) and the shuts' cost
  against its calendar sum to 1e-12; identical plans differ by exactly
  0; the shut in no time charged by `cost()`.
- **Learned / open questions:** the hidden changes could be the
  component's own history (its process under the hold) recorded in
  full; only the charged changes are needed, so only those are kept.
  `plan_vs_actual` still refuses shutdowns: a log given by hand would
  need its holds marked.

### UC-72: "The pump is age-replaced at 4,000 hours, and the trip is tested monthly. In year 3 each gets a better model. Do we swap the unit in service then, or fit the new one when the old comes out?"

- **Status:** built: a component spec's `"upgrade"` with a
  `"preventive"` of `"policy": "age"`, or with an `"inspection"`; and the
  upgrade's `"replace_in_service"` (True by default; False keeps the unit
  in service).
- **Who asks, and why:** the capital planner whose part is maintained by
  its age or found failed by tests, not on a calendar (UC-60's): the
  upgrade has to fit the plan the part is already on, and the new part
  may be bought now and fitted when the old one comes out.
- **What they know:** a pump (Weibull 6,000 h and 2.0; repairs
  exponential, 24 h mean, 5,000 each), replaced at 4,000 h of age in 12 h
  for 2,500; 400 an hour down; an upgrade at 26,280 h (year 3) to a
  Weibull of 12,000 h and 2.0, for 40,000; 8% a year over 8 years. A
  trip tested every month, found failed only by its tests.
- **What they want back:** the plan's availability, cost and value with
  the upgrade, swapped at its time or fitted when the old unit comes out,
  and how sure the difference is.
- **How it is solved:** by default the unit in service at the upgrade
  is replaced then. Under age replacement the unit up then is replaced
  as at its age (at the task's cost and in its time, beside the capital
  cost; a replacement due at that time is the same one), and every unit
  put in from then has the new life, its age counted from when it was
  put in; a unit in a repair or a replacement then is back with the new
  life once it is over. Over a horizon, the old life's renewal equation
  is solved up to the upgrade (the diagram before its upgrades), and from
  there the new life's from the states the unit may be in then: up, and
  so replaced; in a repair, with what is left of it; or in a replacement
  (`_curves._upgraded_curve`). What is left of the repairs and
  replacements going on at the upgrade comes from the failures and
  replacements before it, at their rate on cells back from it and at
  their exact times (`_curves._ongoing`). With tests, the unit in
  service, working or failed unseen, is replaced in no time (a test due
  then is not done), and the new unit is tested on the same calendar:
  the old life's tests' model up to the upgrade and a new unit's from
  it. With tests or repairs that take time, or tests that miss
  failures (`TestedUnit` on each side), the unit is replaced as the
  simulation replaces it: up, or failed unseen, at the upgrade; off
  line for a test, once the test is over (a preventive action then); in
  the test that found it failed or in its repair, once that is over.
  The tests and repairs being of fixed lengths, each of those is a test
  before the upgrade, with its row's chances (`TestedCurve.under_way`),
  and the curve from each a new unit's put into service then
  (`TestedUnit.curve`'s `("back", left)`); of varying length, what is
  left of each is a distribution (the test's, or the test's and the
  repair's together, given that they are not over by the upgrade,
  `_hidden_tests._Spread`), and the units back from all of one kind
  are one mixture, put into service by it. With
  `"replace_in_service": False`
  the unit stays until its next failure or due replacement (its age,
  its block time, or a test that finds it failed), and the unit put in
  then has the new life. Over a horizon, with no task or under age
  replacement, that is one renewal equation whose kernel depends on
  when each unit is put in (`_point_availability.unit_curve`'s
  `switch`): the renewals before the upgrade are the old life's alone,
  and those from it solve the new life's equation, driven by what the
  units put in before it bring (their failures and replacements after
  it, the repairs and replacements under way at it). A grid point's
  renewals are spread over its hat, the share before the upgrade taken
  as the old life's; the units that each reach their age one after
  another are followed apart (`ChainDips`, or exact times in no time),
  each with the life it surely has, the grid taking the rest from the
  first whose start may fall either side. Under block replacement only
  the block stretch holding the upgrade is split
  (`_block_replacement.plan_availability`'s `switch`): its values are
  its own life's, less what the units started from the upgrade bring
  with the old life, plus what they bring with the new (the renewal
  equations being linear in their starts), those starts being the
  stretch's own from the upgrade on and the next put-in of each unit
  put in before it (`_switched_starts`); every later stretch's units
  have the new life. With tests and repairs in no time that find every
  failure, the renewals are at the tests: the component's own curve,
  less the renewal curve of the renewals from the upgrade whose unit
  was put in before it with the old life, plus theirs with the new
  (`_curves._kept_tested_curve`, `SwitchedCurve`). With tests or
  repairs that take time, or tests that miss, the same holds of the
  first unit of each line put into service from the upgrade on: up to
  it the component is its own tested unit, and from it a new unit's
  line, of the old life or the new (`_curves._kept_timed_curve`).
  Those units are what the tests before the upgrade that found
  failures put in after it, and what the tests after it that find a
  unit put in before it put in; the tests after it that find failures,
  `r_n`, less the first cycles of the former and the cycles from
  earlier such tests, are the latter (`_hidden_tests.kept_starts`). The simulation draws each life from the
  life in service when it starts (UC-52); with tests, the unit put in
  before the upgrade is replaced at the upgrade or, off line for a test
  then, once the test is over (`_event_loop._swapped_at`). The long run
  is the diagram once upgraded (UC-64); the calendar of an age
  replacement counts from now (a `since_scheduled` is refused), a
  tested part's calendar is its own.
- **Today (by hand, before it was built):** an upgrade refused age
  replacement and tests, so the analyst ran two diagrams, one each side
  of the upgrade, and joined them by hand, guessing the state at the
  join. As built, the pump: 0.99613 available over eight years for
  204,836.6 (age replacement alone: 0.99543 for 194,980.0); the
  simulation (4,000 runs) 0.996132 ± 0.000013 and 204,898 ± 428.
  Fitting the new pump when the old one comes out instead,
  `compare_npv(kept, mc_samples=2000, seed=1)` gives swapping -1,258
  ± 114 (at 8%): fitting it when the old one comes out is worth some
  1,260 more. Over a horizon (as built for a unit kept, below), the
  kept pump is 0.99616 available for 203,504.0, and swapping is worth
  -1,228.8 against keeping (`expected_npv` of each at 8%); the
  simulation of the kept pump (4,000 runs) costs 203,474 ± 428.
- **Checks:** `test_upgrade_age_tests.py`: a memoryless unit upgraded
  to its own life and replaced in no time is age replacement (to 1e-6),
  its replacements those before the upgrade, the one at it and from
  there a unit's new or in a repair (to 1e-6 relative); a unit kept in
  service upgraded to its own life is the component without its upgrade,
  run for run (age replacement, tests, no task), and over a horizon
  (no task, age replacement in no time or a fixed time: to rounding,
  1e-12, from new, an age, a repair and a replacement; a replacement
  of an exponential time to 1e-6 of the cost, its later replacements
  on the grid); a memoryless unit kept in service against its
  three-state chain (1e-6); the unit kept, simulated from new and from
  states, 20,000 runs within four standard errors; a memoryless unit
  against its two-state chain, its rate changing at the upgrade (1e-6),
  and tested against its closed form (1e-9); the simulation from new and
  from states (up at an age, in a repair, in a replacement, on its tests'
  calendar), 20,000 runs within four standard errors: age-replaced
  0.96988 exact against 0.96979 ± 0.00015, 109.98 against 109.97 ± 0.03;
  tested 0.96449 against 0.96431 ± 0.00019; a unit kept in service fails
  as its own life says (lives of exactly 300 and, from the upgrade at
  400, 1,000: two failures kept, one swapped); the refusals name the
  simulation. Kept under block replacement (from new, an age, a repair
  and a replacement, upgraded inside a stretch or before the first
  block time) and with tests in no time (from new and on its tests'
  calendar, at a test and between tests), to the same life it is the
  component to rounding (1e-12; a plan of equal stretches is block
  replacement to rounding, the tested renewals followed to 1e-13); a
  memoryless unit kept with its tests against its closed form (1e-12);
  replaced with tests that miss, a memoryless unit is a new one from
  the upgrade (1e-12, the integral to the quadrature's 1e-8); the
  simulation, 20,000 runs within four standard errors, kept under block
  replacement and with tests, and replaced with tests and repairs of
  fixed lengths (upgraded in a test) and with tests that miss (largest
  |z| 2.7). The catalogue's "upgraded at a time, age-replaced",
  "upgraded at a time, tested", "upgraded at a time, the unit in
  service kept", "upgraded at a time, block-replaced, the unit in
  service kept", "upgraded at a time, tested, the unit in service kept"
  and "upgraded at a time, tests that take time", "upgraded at a time,
  tests of varying length" and "upgraded at a time, tests that take
  time, the unit kept". Kept with tests or repairs that take time, or
  tests that miss, to the same life it is the component to 1e-12; a
  memoryless unit kept with repairs of 7 against its chain test by test
  (1e-8, from the walk's split restarts, `(lambda h)^2 / 8` each); the
  simulation, 20,000 runs within four standard errors, replaced with a
  test (and a repair) of varying length and kept with both varying, with
  fixed lengths and with tests that miss, from new, an age and a repair
  (largest |z| 2.9, the same seed's draw as the component's own without
  the upgrade, -3.0).
- **Learned / open questions:**
  - The default is Derryn's: the unit in service at the upgrade is
    replaced then; the option keeps it.
  - A unit kept in service is worked out over a horizon with no task or
    under age replacement as one renewal equation whose kernel changes
    with the start, not by restarting from the distribution of its age
    at the upgrade: nothing about the state at the upgrade is needed,
    and to the same life it is the component's own curve. Under block
    replacement and with tests in no time the same holds by linearity:
    the component's own values, with the starts from the upgrade's
    curves swapped from the old life to the new.
  - Tests that take time, or miss failures, on an upgraded part that is
    swapped are followed on each side of the upgrade with tests and
    repairs of fixed lengths; of varying length, what is left of them at
    the upgrade is a distribution, taken as a spread restart, as a
    repair under way at 0 is. A unit kept with such tests follows by
    linearity from the first unit of each line put in from the upgrade:
    those units come from the tests that find failures, the ones before
    the upgrade (a few restarts cut at it) and those after it that find
    a unit put in before it (`r_n` less what the units put in from the
    upgrade make up).
  - Building this found that a mixture of curves from the upgrade
    (`MixedCurve`) took itself to settle to a constant, though a tested
    unit's repeats every test interval: a memoryless tested unit's
    integrals past its settling were wrong (0.954 for 0.936 over 1,000
    hours of the check's unit). It now settles as its parts do.

### UC-53: "The trip is tested at 6 and 12 months and then at 2 years, not on one interval. Over the next 3 years, what will each test find, how long is the trip failed, and what does the plan cost against never testing it?"

- **Status:** built: `failure_finding_window(device, test_times, window,
  age=, test_cost=, repair_cost=, demand_rate=, consequence_cost=,
  discount_rate=, demands_reveal=True)` returning a
  `FailureFindingWindow`.
- **Who asks:** UC-18's engineer, whose tests are at times of their own
  (dates laid on the device's clock, UC-54 of the schedule README), from
  a device that is not new, over a budget's window, and who wants the
  side "never tested" to set against it.
- **What they know:** a trip failing hidden at a constant 0.1 a year,
  working now; tests at 0.5, 1 and 2 years, $200 each; a failure repaired
  as new for $1,500; a demand once in 2 years (0.5 a year), which costs
  $50,000 if it meets the trip failed, and which shows the failure, so
  the trip is repaired then.
- **Today:** `failure_finding(device, tau, ...)` gives the long run of
  one even interval from new, undiscounted, with a failure found only by
  a test: no list of times, no window, no age, no "never tested" (its
  unavailability is 1 in the long run), no discount.
- **The answer, by hand:** between two tests the trip is a two-state
  chain: working, it fails at 0.1; failed, a demand shows it at 0.5. From
  a test (or the start) the chance it is failed after `s` years is `0.1 /
  0.6 (1 - exp(-0.6 s))`. So the tests find it failed with chance
  **0.0432** (after 0.5 years), **0.0432** and **0.0752** (after 1 year):
  0.1616 failures found. The time failed is `0.1 / 0.6 (s - (1 - exp(-0.6
  s)) / 0.6)` over each stretch (0.5, 0.5, 1 and 1 years): 0.01133 +
  0.01133 + 0.04134 + 0.04134 = **0.10535 years** (a mean unavailability
  of 0.0351), so 0.0527 demands meet it failed. Cost: 3 tests $600;
  repairs $1,500 x (0.1616 + 0.0527) = $321.40; consequences $50,000 x
  0.0527 = $2,633.75: **$3,555.15**. *Never tested:* one stretch of 3
  years: failed for 0.26814 years (0.0894), 0.1341 demands on a failed
  trip, $201.10 of repairs and $6,703.46 of consequences: **$6,904.57**.
  The three tests save $3,349.
- **How it is solved:** the device is working at an age since it was
  last made new, or failed unseen. A test of a working device leaves its
  age; one that finds it failed makes it new, in no time. `A(t)`, the
  chance it is working, is the sum over the times it was made new of the
  chance of that and of surviving since: `A(t) = R(age + t) / R(age) +
  sum_k q_k R(t - t_k) + d integral_0^t U(s) R(t - s) ds`, `U = 1 - A`,
  with `q_k = U(t_k)` just before test `k` (what it finds) and the last
  term the devices a demand showed failed. Where only a test finds a
  failure the last term is not there and `A` is exact at any time (a
  table of the tests so far). With it, this is a Volterra equation of
  the second kind, solved by the trapezoid rule on a grid of each stretch
  between tests. The failed time (and its discounted integral) is the
  trapezoid rule's on the same grid either way; the whole is worked out
  on one grid and on one twice as fine, each number taken from the two
  by Richardson's step, and the grid halved until the two agree to
  `tolerance` (1e-6 of the failed time and of the failures found, by
  default). The step is taken where both grids have values: each time
  the chance of being failed is asked for is on them, as is each time a
  device put in at the start or at a test can first fail, since it rises
  from there as any power of the time, which no curve between a grid's
  points follows. Their difference, in money, is `precision`. A test and the
  repair of what it finds are discounted from the test's time; the
  demands' cost inside the integral.
- **Decisions (defaults):**
  - **A demand that meets the device failed shows the failure**, which is
    repaired as new then, at `repair_cost` (`demands_reveal=True`). This
    is what makes "never tested" a finite number. `demands_reveal=False`
    is `failure_finding`'s convention: only a test finds a failure, and
    every demand until then costs the consequence.
  - Tests and repairs take no time, a test never misses a failure and a
    working device keeps its age through it, as `failure_finding` has it
    by default (a test that takes time or misses some: UC-125).
  - The device is working at the window's start (a test at time 0 only
    costs). `test_times=()` is "never tested".
  - Demands are a Poisson process at `demand_rate`, independent of the
    device.
  - `discount_rate` is per unit of the device's time, continuously
    compounded, as `expected_npv`'s; dates and a yearly rate are the
    schedule module's (UC-54).
  - At most 2,000 tests in a window (the work grows with their square),
    refused naming `failure_finding` for the long run.
- **Checks** (`test_failure_finding_window.py`):
  `test_uc53_trip_tested_at_uneven_times` (the numbers above),
  `test_exponential_closed_form` (the two-state chain's closed form,
  with and without demands revealing, with and without a discount, and
  the curve), `test_even_tests_reproduce_the_long_run` (even tests, no
  discount, only tests finding: `failure_finding`'s unavailability, cost
  rate and failures found, for a constant rate on any whole number of
  intervals and for a Weibull life over 400 mean lives),
  `test_weibull_against_a_simulation` (a wearing device 4 old, tested at
  uneven times and never, with and without demands revealing, within
  four standard errors of a seeded simulation of the plan),
  `test_never_tested_without_reveal_is_the_life_itself`,
  `test_a_test_at_the_start_finds_nothing`,
  `test_the_unit_of_time_does_not_matter`, `test_refusals`; and just
  after a start, where the chance of being failed is small
  (`test_until_a_test_a_device_has_failed_as_its_life_says`,
  `test_just_after_a_test_or_an_offset_s_end`,
  `test_just_after_an_offset_s_end_where_demands_show_failures`).
- **Learned / left:** the precision given is the two grids' difference,
  which is several times the error of the extrapolated numbers (1e-15
  against 4e-7 of the cost for the trip above); a life with an infinite
  density at 0 (a Weibull shape under 1) converges more slowly and takes
  the finest grid. A test that can miss a failure, and one that takes
  time, came later (UC-125); a repair that takes longer than its test is
  a `RepairableRBD`'s, on a period. The best times for the tests are not
  searched for.

**A unit that fails on demand, in the diagram (added after).** "Our
standby pump fails to start on 2% of demands, and it is called on about
once every two days: how available is the line, and what does its repair
cost a year?" Who asks: the reliability engineer with OREDA's
fail-to-start probability. What they know: the probability per demand,
how often demands come, and the repair time. Before, a `RepairableRBD`
took the probability only in its simulations and refused the exact
methods, as a probability says nothing about time. Solved as a spec key
(and a `UnitPlan`'s `demand_rate`): demands a Poisson process at
`demand_rate`, as `failure_finding` takes them, each failing a working
unit with the probability, so its failures are an exponential life of
rate `demand_rate * p`, built once when the diagram is, which every
route then takes. Hand-worked: one pump repaired in 2 days on average is
available `0.5 / (0.5 + 0.5 * 0.02) = 0.98039`. Checks
(`test_demand_rate.py`): every method against the diagram given that
life, to the bit, seeded runs included; the closed form; the levers,
saving, units and refusals. Left: a unit that wears out and may also
fail on a demand (two components in series for now), and demands at
fixed times.

**A unit that wears out and fails on demand, in one component (added
after).** "Our pump wears (a Weibull life), and it also fails to start on
2% of its demands, about one every two days: how available is it?" Who
asks: the same engineer, with a fitted life and OREDA's fail-to-start
probability. Before, a demand rate on a life was refused, and the two
modes had to be drawn as two components in series, which renews each on
its own at a repair. Solved as a spec key (and a `UnitPlan`'s `demand`):
`"demand": {"probability": p, "rate": d}` beside the life, the two
competing and renewed together, so the unit's hazard is the life's plus
`d p` (`_demands.LifeWithDemands`: its `Hf` the sum, its quantile the
inverse of `Hf` by Newton's steps kept in a bracket), a life every route
takes by its functions. Hand-worked: with an exponential life of rate
0.004 and `d p = 0.005`, it is the exponential of rate 0.009; from new,
it is the life and an exponential of rate `d p` in series. Checks
(`test_life_with_demands.py`): the functions against `R(t) exp(-d p t)`,
the quantile and the draws, a draw at a virtual age, the mean against
quadrature; every method against the summed exponential, to the bit;
the series diagram from new; the seeded simulation against the exact
values; the levers, saving, `UnitPlan`, units, duty and refusals. Left:
demands at set times or on a plan beside a life (two components in
series for now).

**Demands at set times or on a plan beside a wearing life (added
after).** "The fire pump wears (a Weibull life), and it is started at the
weekly tests, or more often in summer: how available is it?" Who asks:
the same engineer, with the test dates as model times (a rule's
`rule_times`) or the expected starts by season. Before, the two modes
were drawn as two components in series, renewed apart. Solved as the
same spec key with `"times"` or `"plan"` in place of `"rate"`
(`_demands.LifeWithPlannedDemands`, a life on the diagram's clock): the
modes compete and are renewed together, but the demands stay on the
calendar, so a unit put in at `t0` at age `a` fails when the life's
`H(a + s) - H(a)`, plus `-log(1 - p)` a demand met (or `p` times the
plan's expected demands), reaches its draw `-log u`; each piece between
demands (or plan times) is the life's draw at that piece's constant
demand rate. It is no renewal process, so it is simulated (Python
engine) and the exact methods refuse it. Hand-worked: Weibull(40, 1.5),
one demand at 50 failing it with 0.3, repairs of exactly 35, over 68: at
most two failures, the second only after a life failure before 33, by a
new unit meeting the demand if back before 50; its expected downtime is
two nested integrals. Checks (`test_life_with_planned_demands.py`): from
new against the life and the set-times component in series (1e-12) and
the plan's; the life left by hand after a repair and at an age; each
draw inverting the summed hazard, and the draws' survival from several
start times; the hand-worked case against 4000 seeded simulations; set
times converging to the constant rate; a plan of one rate as the rate;
routes, saving, `UnitPlan`, the lever, units and refusals. Left: its
values over a window exactly (a renewal equation on the clock).

**Its values over a window without simulating (added after).** The same
engineer wants the pump's availability over the year, its expected
failures and repair costs, as the other components' are worked out,
without a simulation's noise. Solved as a renewal equation on the
diagram's clock (`_demand_renewal.PlannedDemandsCurve`): a unit put in
at `u` survives `s` more with chance `R(s) E(u, u + s)`, the demands'
`E` from `u`, so the kernel depends on `u` and the equation is solved
forward, cell by cell, on a grid whose points take in the demands (or
the plan's times) and the ends of fixed repairs from them; each cell's
failures and renewals kept by their mass and mean, and those within a
cell found by substitution. At set times each demand fails it with `p`
less `p` times its chance of being in a repair (one ending then is not
called on): the failures at the demands are atoms, their repairs exact
at any time. From new or up at an age; down, long in service, a task,
tests, a group, a shutdown or an imperfect repair refused (simulated).
Hand-worked: the case above, its downtime two nested integrals. Error
second order in the step, about `(h / s)^2` of the chances moved, `h`
the step and `s` the life's typical up time. Checks
(`test_life_with_planned_demands.py`): a life that never fails against
the set-times component (1e-12, every value); a plan of one rate against
the rate's own renewal equation; the hand-worked case within `4 (h /
s)^2`; seeded simulations at set times, on a plan and from an age within
4 standard errors; routes and refusals. Left: the long run and mean
lives (none: the demands end, or the plan is no renewal process).

**Long windows (added after).** Weekly tests over many years of a unit
that lasts a few weeks: the grid's direct sums were `O(n^2)`, so a
window of more than about 80 typical up times was refused. The grid's
uniform points are now a lattice whose step makes every demand, plan
time and fixed repair end a point where they share a common step (as
weekly tests do); from a lattice point to a lattice cell what the life
and the repair carry depends on the steps between alone, and the
demands' survival is a ratio of the clock's values, so the sums are
convolutions, by FFT in blocks (`O(n log n)`); a point off the lattice
is integrated for, as before. Up to `2**17` steps, so about 2,600
typical up times at the coarsest step (a 50th of one). The shared
renewal grid (`unit_curve`) cannot take it: it inverts a power series,
which needs a kernel that is one convolution, and the demands make
this one depend on when each unit starts. Found on the way: a fixed
repair put each share of failures' renewals at one point, before or
after a demand there where its mass is on both sides, an error first
order in the step (3.6e-5 on the hand-worked case, 3.7e-4 on expected
failures with a repair of 3.3); a share now carries a fixed repair as
its hat, and the demands' failures, exact times, are repaired exactly,
a repair that ends at a point in service after the demands there.
Checks: windows of 2000 (120 up times) against 2000 seeded simulations
at tests every 7 with repairs of 7, and on a plan, within 4 standard
errors; a life that never fails over them, against the set-times
component to 1e-12; the blocks' size changing nothing (1e-12); a
demand off the lattice by a 1e5th of a step against it on (1e-7); the
error falling as the step squared with a fixed repair; and the
coarsest grid's refusal.

### UC-73: "The standby generator is started at three planned outages next year, and it fails to start on 10% of starts. How available is it, how many failed starts do we expect, and what do the repairs cost? And the fire pump, called on more in summer than in winter?"

- **Status:** built: a component spec's `"demand_times"` (a list of
  times, such as `CalendarContext.rule_times(rule)` of a recurrence
  rule) or `"demand_plan"` (demands per unit of time from given times),
  on a `"reliability"` that is a `surpyval.FixedEventProbability`, with
  `"demand_basis"` saying whether the plan is on the diagram's clock
  (the default) or in the block's operating time; a `UnitPlan`'s fields
  of the same names.
- **Who asks:** the reliability engineer of the previous paragraph, whose
  demands do not come at random at a steady rate: a standby unit started
  at planned outages or proof runs, on dates the plan fixes, or a pump
  called on by a season (more fires in summer, fewer starts at
  weekends).
- **What they know:** the probability `p` of failing per demand, the
  dates of the demands (or the expected demands per day through the
  year), and the repair time.
- **Today:** a `"demand_rate"` makes the demands a Poisson process at
  one rate, so a demand plan has to be averaged into a rate, which puts
  the risk at the wrong times: a window between two outages sees
  failures it cannot have.
- **The answer, by hand:** demands at 10, 20 and 30 days, `p = 0.1`, a
  failed start repaired in exactly 15 days. A demand meets the generator
  working unless a repair is under way. The first fails it with chance
  `f1 = 0.1`; at day 20 the repair from day 10 (to day 25) is under way
  if there was one, so `f2 = 0.1 (1 - 0.1) = 0.09`; at day 30 that one
  is over and only day 20's (to day 35) can be under way, so `f3 = 0.1
  (1 - 0.09) = 0.091`. **0.281** failed starts; over days 0 to 50 the
  generator is down for `15 x 0.281 = 4.215` days, available **0.9157**;
  at day 22 it is down if day 10's or day 20's start failed, available
  `1 - 0.19 = 0.81`.
- **How it is solved:** demands at set times are a life that can end
  only at them, which does not restart with a repair: the plan is on the
  calendar. A unit is up for demand `k` unless one of its earlier
  failures is still being repaired, and at most one is, so the chance
  that demand `k` fails it is `f_k = p (1 - sum_{j<k} f_j P(R >= t_k -
  t_j))`, `R` the repair time, and the point availability `A(t) = 1 -
  sum_{t_k <= t} f_k P(R > t - t_k)`: exact at every time, the expected
  failures `sum f_k` over a window, and a window's integrals on pieces
  broken at the demands and the repair's quantiles. A unit repaired at
  `t0` meets the demands after `t0` (one repaired at a demand's instant
  is not called on by it). The simulation draws, for a unit put into
  service, the number of demands it survives, geometric, from its own
  failure stream, and takes the demand that many on. A rate that changes
  is the duty plans' machinery: the expected demands `Λ(t)` by time `t`,
  piecewise linear, and the life `Exponential(p)` counted in demands,
  put on the diagram's clock by `Λ⁻¹` (survival `exp(-p Λ(t))` from
  new); a constant rate is `"demand_rate"` itself.
- **The clock:** a demand plan is on the diagram's clock by default, and
  then a `"duty"` is refused (it would stretch the demands as though
  they came only while the block runs). With `"demand_basis":
  "operating"`, the plan is in the block's operating time, and the duty
  puts it on the calendar: the times `t_k` at `D⁻¹(t_k)`, a rate
  `λ(D(t)) D'(t)`, a `"demand_rate"` `d` times the share. This settles
  the refusal of a demand rate with a duty.
- **Checks** (`test_demand_plans.py`): the hand-worked generator to
  1e-12 (point availability, failures and availability over windows),
  and a seeded simulation (its design fixed before it ran) within four
  standard errors; demands equally spaced at `h` with `p = λ h`
  converging on the exponential life of rate `λ` as `h` shrinks; a rate
  that changes against `exp(-p Λ(t))`, simulated with no repair and
  exactly in a repair of no time; seeded runs of a diagram's other nodes
  unchanged by a plan on one; the routes, catalogue kinds, levers,
  saving and refusals.
- **Learned / left:** the long-run analyses are refused (a list of
  times ends, so its long run is that of a unit never called on), as are
  imperfect repair and tasks (the curve has no place for them), which the
  simulations take. A rate that changes is exact where its repairs
  and tasks take no time, as duty plans are, and worked out from new where its
  repairs take time and it has no task (UC-251); else simulated. A unit with
  a life and a demand mode in one component is a separate use case.


### UC-25: "How much of our downtime and lost production is planned and how much is from failures, and how many failures does the plan avoid each year against running to failure?"

- **Status:** built: `RepairableRBD.maintenance_effect(t=None,
  state=..., method=None)` returning a `MaintenanceEffect`; the split
  natively in `ExpectedEvents` and `EventsByWindow`
  (`system_planned_downtime`, `system_unplanned_downtime`,
  `node_planned_downtime`, `node_unplanned_downtime`),
  `AvailabilityResult` (`system_planned_downtime`,
  `system_unplanned_downtime`) and `CostResult`
  (`lost_production_planned`, `lost_production_unplanned`).
- **Who asks, and why:** the planner of UC-23, reporting to operations:
  of the hours the line is down, how many are the plan's own (which they
  scheduled and can move) and how many are breakdowns; and whether the
  plan earns its keep, the failures it avoids against what it costs.
- **What they know:** the line of UC-23 (pump, motor and bearing in
  series, shut 72 h every 12 months at 10,000 a shut, every block's PM
  done in it, the bearing changed only once older than 18 months, 500 an
  hour of lost production). Model time only.
- **What they want back:** a year's downtime split into planned and
  unplanned hours, and the lost production likewise; the failures a year
  with the plan and running to failure, and the difference; the cost a
  year either way.
- **How it is solved:** the definition, in plain words: the system is
  down *unplanned* if it would still be down with every planned task,
  test and shut in progress finished; *planned* otherwise. A block in a
  repair, waiting for a crew or failed unseen is failed (unplanned, also
  while a shut holds it); one in maintenance or a test of a working unit
  that takes time, or held by a shut, is in planned work. With
  independent blocks, `P(down unplanned at t) = 1 - phi(P(block not
  failed at t))`, so each exact route that tells a block's failed state
  from its planned work gives the split: the renewal grid of age
  replacement keeps its repairs' part apart (`GridCurve.failed_at`), a
  block-replaced unit's replacement in progress is the share replaced at
  the block time not yet back (`BlockCurve.failed_at`), a tested unit's
  test of a working unit is its rows' `tested` share not yet over
  (`TestedCurve.failed_at`), a shut's mask is planned, the block's own
  process underneath (`MaskedCurve.failed_at`), and a nested RBD's is its
  own structure's (`SystemCurve.failed_at`); the long run over the long
  run's grid likewise. Running to failure is the diagram rebuilt without
  `"preventive"`, shutdowns and maintenance groups (its tests kept: a test
  avoids no failure). The simulation follows each block's failed state
  path by path, the system's unplanned downtime added up as it changes,
  on both engines (`_unplanned`, `_kernel`); a nested RBD running ahead
  of its parent passes up whether it is down unplanned, and each change
  of that while it is down, taken in time order. Crews and common-cause
  groups with planned outages (whose chains do not tell planned work
  from a repair) are simulated.
- **Today (by hand):** the twin with zero-length planned work that some
  callers use: the same line with a shut that takes no time (so its
  tasks too), its unavailability read as the unplanned part:

  ```python
  today = shut_line(12, duration=0.0)
  today.mean_unavailability() * 8760          # 10.29 h a year
  annual.mean_unavailability() * 8760         # 82.14 h a year in all
  ```

  so 71.85 h planned and 10.29 unplanned. It is not the same thing: with
  no shut the blocks are in service for 72 h more each year, and fail
  more (0.4285 times a year). Failures avoided needed a second diagram
  drawn by hand without the tasks and shut.
- **Built:**

  ```python
  effect = annual.maintenance_effect()        # per hour, the long run
  ```

  | A year | With the plan | Running to failure | The plan's effect |
  |---|---|---|---|
  | Downtime | 82.14 h: 71.94 planned, 10.20 unplanned | 23.52 h | 58.62 h more |
  | Lost production | 41,070: 35,969 planned, 5,101 unplanned | 11,759 | |
  | Failures | 0.4237 | 0.9791 | 0.5553 avoided |
  | Cost | 65,009 | 31,372 | 33,636 more |

  The shut's 72 h a year are 71.94 h planned: the rest is failures that
  start or carry on in it (the blocks keep ageing through it). Over 10
  years from new (`maintenance_effect(87600.0)`): 746.2 h down, 647.5
  planned and 98.7 unplanned; 4.10 failures against 8.73, 4.62 avoided;
  simulated (2,000 runs, seed 1) 647.4 and 98.9 h, 4.70 avoided, and the
  cost saved -312,190 ± 1,440 against the exact -314,500. At a 9-month
  shut 95.9 h planned and 9.7 unplanned a year, at 18 months 47.9 and
  13.1.
- **Checks:** `test_planned_split.py`: one block under age replacement
  (planned `E[PM time] / E[cycle]`, unplanned `E[repair time] /
  E[cycle]`), a parallel pair (unplanned `f^2`, planned `(f + m)^2 -
  f^2`), one unit in maintenance and the other failed (planned), a
  periodic shut of the whole system (unplanned `q`, planned `D / P (1 -
  q)`, ageing or standing still), a timed test of a hidden failure
  (planned `w D / T`); exact against simulated on a nested diagram and on
  the catalogue's (`test_catalogue.py`); both engines to the last bit
  (`test_simulation_engines.py` compares every field); the parts adding up
  to the downtime in every result; failures avoided against two runs
  differenced and two diagrams' exact values; units; saving to JSON.
- **Learned / open questions:**
  - By the definition, a parallel pair with one unit in maintenance and
    the other failed is down *planned* (it would be up with the
    maintenance over), though the change that took it down was a
    failure: `system_failures` and `system_planned_outages` count by that
    change, the split by the state.
  - Here the plan avoids more than half the failures but costs more than
    it saves: the shut's lost production dominates. The split shows where
    to look (moving the shut, or shortening it).
  - Not built: the split through the crews' and common-cause groups'
    chains (they could keep a block in planned work apart from one in a
    repair), and shuts at given times exactly (as UC-24).

### UC-26: "Our pump runs 60% of the time and its overhaul is every 4,000 running hours: what does that do to availability and cost, and what if it ran 80%?"

- **Status:** built: a `"preventive"` or `"inspection"` spec's `"basis":
  "operating"`, with the block's `"duty"`.
- **Who asks, and why:** a reliability engineer whose maintenance plan
  counts the pump's tasks by its hour meter, as the maker's manual does,
  while the plant is planned on the calendar. Production wants to run
  the pump harder (80% of the time): what does that cost?
- **What they know:** the pump's life fitted in running hours (a Weibull
  of scale 5,000 h and shape 2.5), its share of the time running (60%),
  the overhaul every 4,000 running hours (24 h, 8,000; it renews the
  pump), a failure's repair (48 h) and cost (30,000). Model time only.
  (Not UC-10: there the duty follows an operating schedule on dates,
  Reliafy's; here it is one average share.)
- **What they want back:** the availability, the failures and the cost a
  year, the downtime split into planned and unplanned, at 60% and at
  80%; and the best overhaul interval, in running hours.
- **How it is solved:** at construction. A block of duty `d` ages only
  while it runs, so its life on the diagram's clock is `R(d t)` (the
  `"duty"` already did this); a task counted in running hours falls due
  every `N` of them, every `N / d` hours on the clock, so its times
  (`interval`, `opportunity`, `older_than`; a test's `interval`,
  `offset`, `full_test`) are divided by `d`. Every exact route, both
  engines and the planned split then take the converted schedule as
  they take any other: no new code in the analyses. The spec as given
  keeps the running hours, for saving, the levers, `with_intervals` and
  the interval choices (`optimal_replacement_intervals` takes and gives
  the intervals in running hours). Refused: a task in running hours with
  no duty (say what share of the time the block runs, or give the
  interval on the calendar), at a shut (on the calendar; since UC-113 of
  the schedule README, only the age it replaces the block from,
  `older_than`, is counted so there), or under a `"calendar"` policy
  (whose thresholds are its own).
- **Today (by hand):** the life and the interval converted by hand,
  `5000 / 0.6` and `4000 / 0.6` calendar hours. The trap is to convert
  the life and not the task (an overhaul every 4,000 calendar hours,
  about 2,400 running hours):

  | A year | By running hours (6,667 h on the calendar) | Every 4,000 calendar hours |
  |---|---|---|
  | Availability | 0.99403 | 0.99285 |
  | Failures | 0.6616 | 0.3354 |
  | Cost | 26,699 | 25,566 |
  | Downtime, planned + unplanned | 20.55 h + 31.76 h | 46.51 h + 16.10 h |

- **Built:**

  ```python
  pump = {
      "reliability": W([5000.0, 2.5]),        # running hours
      "repairability": FIXED([48.0]),
      "replace_cost": 30000.0,
      "duty": 0.6,
      "preventive": {
          "interval": 4000.0, "basis": "operating",
          "duration": FIXED([24.0]), "cost": 8000.0,
      },
  }
  ```

  | A year | 60% of the time | 80% of the time |
  |---|---|---|
  | Availability | 0.99403 | 0.99205 |
  | Failures | 0.6616 | 0.8804 |
  | Cost | 26,699 | 35,529 |
  | Downtime, planned + unplanned | 20.55 h + 31.76 h | 27.35 h + 42.26 h |
  | Best overhaul interval | 2,870 running hours | 2,868 running hours |

  The 60% figures are the hand conversion's to the last bit (the same
  objects). Running harder costs a third more a year, almost all of it
  the pump's own running: per running hour nothing changed. The best
  interval in running hours hardly moves with the duty (only the repair
  and overhaul times, on the calendar, weigh differently).
- **Checks:** `test_duty_tasks.py`: every task in running hours against
  the same block given on the calendar by hand (age, block and condition
  policies, an opportunity, tests with an offset and full tests, a
  restoring task, a shut with the block ageing or standing still), exact
  values and seeded simulations equal, both engines to the last bit; the
  planned split exact against simulated; the levers and the interval
  choices in running hours (a sensitivity per running hour is the
  calendar's over `d`); saving keeps the running hours and the basis;
  the refusals. `test_units.py`: tasks in running hours scale with the
  unit.
- **Learned / open questions:**
  - A shut is on the calendar, so a task bound to one was refused in
    running hours, `"older_than"` with it too. "Replace at the shut if it
    has run more than X hours" reads naturally, and a caller had to give
    it as `older_than` over `d`: UC-113 of the schedule README takes it.
  - A starting state (`NodeState`) stays on the diagram's clock: an age
    and a time since the last task in calendar hours.

### UC-27: "Our pumps that fail often also seem to get scrapped sooner. This one has just failed again: do we repair it, or replace it? And for a new pump, when should we stop repairing?"

- **Status:** built: `RepairOrReplace(model, repair_cost=,
  replacement_cost=, failure_cost=, write_off_cost=, discount_rate=)`,
  with `fleet_policy`, `unit_decision`, `unit_decisions` and
  `break_even_frailty`.
- **Who asks, and why:** a reliability or fleet engineer whose repair
  records show that some units are lemons: they fail more often and are
  written off (beyond economic repair) sooner. Each failure is a choice:
  pay for another repair, or buy a new unit.
- **What they know:** a joint frailty model fitted in surpyval
  (`surpyval.JointFrailty.fit`) to the fleet's failures and write-offs,
  with each unit's frailty (`model.frailties`); the unit's age now and
  whether it has just failed; a repair's cost, a failure's downtime cost,
  a new unit's cost and a write-off's cost; optionally a discount rate.
  Model time only (ages in the model's unit).
- **What they want back:** for a new unit, the cost rate of keeping on
  repairing it until it is written off, of replacing it at the best age,
  and of replacing it at the best count of failures, with the cheapest;
  for one unit, which of these to follow from now (or to replace it now),
  what that saves, and the frailty at which the answer turns. Each cost
  rate with its 90% two-sided band.
- **How it is solved (numerical):** given its frailty `u` a unit's
  failures are minimal repairs at the rate `u r(t)` and its write-off has
  the hazard `u**alpha h(t)`, independent of each other. A rule's cost
  rate is the expected cost of a cycle (new until replaced or written
  off) over its expected length (each discounted at a continuous rate,
  the equivalent cost rate, as in UC-19). The cycle's integrals are over
  age (Gauss-Legendre on pieces even in the logarithm of age) and, for a
  new unit, over the frailty (Gauss-Hermite on its normal score), of the
  model's `iif`, `cif`, `hf` and `Hf` at each frailty; a count of failures
  through the Poisson probabilities of the expected failures. For one
  unit, the frailty is taken as known (its estimate), and each rule is
  valued against replacing now with what follows a replacement priced at
  the fleet's cost rate (the relative value: the rule's cost less the
  fleet's cost rate times its time, less the replacement's cost); a
  failure just had adds its repair to every rule that keeps the unit.
  The bands draw the fitted parameters from their covariance (on the log
  scale for the positive ones) and recompute each rule's cost rate at its
  fitted best age or count.
- **Today:** `Repairable` refuses the model (#404), as its `cif` counts
  repairs as if no unit were ever written off, which overstates them.
- **Checks:** `test_repair_or_replace.py`: with no frailty variance, every
  rule against direct quadrature of minimal repair and an independent
  write-off (to 1e-8), keep repairing against its closed form for
  shapes alike, constant rates against `(cr + cf) / a + cw / b` and no age
  rule paying; a small variance tends to none, a small discount rate to
  none; the frailty nodes against the model's population `sf`; an age rule
  against the model's `mcf`, `ff` and `sf`, and against its `random`; a
  count rule against a simulation written from the model's definition; a
  new unit like the fleet saving exactly the replacement; a unit's
  numbers against quadrature from its age; break-even frailty: units
  above it replaced now, below it kept, and it falls with age; every cost
  rate rising with each cost; the answers scaling with the unit of time;
  covariates as rescaled baselines; seeded bands; the refusals.
- **Learned / open questions:**
  - Counting failures pays for two reasons: a unit with many failures is
    likely a lemon, and replacing at a failure saves that failure's
    repair. The second holds with no frailty variance at all.
  - A unit's frailty is a plug-in (surpyval gives each unit's posterior
    mean, not its distribution); its failures from now would change the
    estimate, which the decision does not foresee. Decide again with a
    refitted model.
  - The gap time scale (each failure renews the rate) is refused:
    surpyval (0.27 to 0.35) has no expected count of failures for it and
    cannot simulate a unit of a given frailty.
  - surpyval's joint frailty model is experimental (its design decisions
    are proposed), with Weibull baselines and no bootstrap: the bands are
    Wald draws.

### UC-74: "We run 20 systems from two bases, 12 and 8, with a depot behind them. A failed part is swapped from the base's shelf and repaired, at the base if it can be and at the depot if not. How many of each part should each base and the depot hold so that 95% of the fleet is not waiting for a part, at the least spend, and what does each dollar more buy?"

- **Status:** built: `RepairableRBD.spares_front` and
  `spares_allocation` (`rbd/_echelons.py`), numerical.
- **Who asks, and why:** the support planner of a fleet, buying its
  repairable spares. A spare at the depot shortens every base's wait a
  little, a spare at a base only that base's but by more, and a dear
  part's spare buys less per dollar than a cheap one's: the stock is
  chosen for the system, not part by part to a fill rate (Sherbrooke,
  *Optimal Inventory Modeling of Systems*, 2nd ed., ch. 2 and 3: METRIC
  and VARI-METRIC).
- **What they know:** the bases, each with how many systems it runs; the
  depot. For each part: how often a system needs one (by default the
  diagram's long-run replacement rate, as `spares_stock` takes it), how
  many a system has, the chance a failure is repaired at the base, the
  base's and the depot's repair times, the time to order one from the
  depot and ship it to a base, and its price. Every part is needed: a
  system missing one is down. Here, in hours:

  | Part | Per system | Failures per system | Repaired at the base | Base repair | Depot repair | Order and ship | Price |
  |---|---|---|---|---|---|---|---|
  | pump | 1 | 1 in 2,000 h | 30% | 48 h | 600 h | 72 h | 12,000 |
  | valve | 1 | 1 in 5,000 h | 50% | 24 h | 400 h | 72 h | 3,000 |
  | controller | 2 | 2 in 8,000 h | 10% | 72 h | 900 h | 120 h | 25,000 |

- **What they want back:** the front of spend against fleet
  availability, each point with every site's stock of every part, the
  expected backorders (parts a system is waiting for) and each base's
  availability; and from it, the cheapest stock for a target, or the
  best within a budget.
- **How it is solved (exact pipelines, an approximation where the two
  echelons meet):** stock is replenished one for one. By Palm's theorem
  the parts in a repair shop are Poisson with mean the demand times the
  mean repair time, whatever the repair times' distribution.
  - *The depot.* It takes the failures the bases cannot repair, `m0 =
    sum of m_j (1 - r_j)`, so its pipeline is Poisson with mean `m0 T0`;
    with `s0` held its expected backorders are `EBO0 = E[(X - s0)+]` and
    its variance of backorders `VBO0`, and a base's order waits `EBO0 /
    m0` for it on average.
  - *A base.* Its pipeline (in its own repair, or on order from the
    depot) has mean `m_j [r_j T_j + (1 - r_j)(O_j + EBO0 / m0)]`. METRIC
    takes it as Poisson. That understates the backorders, since the
    depot's delays come in runs: VARI-METRIC (the default) gives the
    pipeline its variance, `m_j [r_j T_j + (1 - r_j) O_j] + f_j (1 -
    f_j) EBO0 + f_j^2 VBO0` with `f_j` the base's share of the depot's
    demand, and a negative binomial of that mean and variance. With `s`
    held the base's expected backorders are `E[(X - s)+]`.
  - *Availability.* A base's is the product over parts of `(1 - EBO /
    (N Z))^Z` (`N` systems, `Z` of the part in each: each of its `N Z`
    places holds a part with that chance), and the fleet's the bases'
    weighed by their systems.
  - *The front.* For each part and each count held in all, the best
    split between the depot and the bases is found (for each depot
    stock, the bases' spares in the order of the backorders each
    removes, which is optimal as a base's backorders are convex in its
    stock; then the least over the depot stocks), and the counts on the
    lower convex hull of backorders against count are kept. The parts'
    hull steps are then taken in the order of backorders removed per
    dollar. Each point has the fewest backorders of any stock at its
    spend or less.
- **Today:** `spares_stock` is one site with one fixed lead time: with
  the depot's turnaround as the lead time it gives the depot's shelf,
  and with a base's repair time a base that repairs everything itself,
  but nothing joins the two or weighs one part against another. By hand
  (a script of sums over `scipy.stats.poisson` and `nbinom`):
  - *With nothing held:* the pumps' depot pipeline is `20 / 2000 x 0.7
    x 600 = 4.2`; a base order waits the 600 h; the north base's
    pipeline is `12 / 2000 x (0.3 x 48 + 0.7 x 672) = 2.9088`, all of it
    backorders. Over the three parts 10.466 parts are owed, and the
    availability is 0.5631 at both bases.
  - *One pump at the depot:* `EBO0 = 3.214996`, `VBO0 = 4.088808`, and
    an order waits 459.29 h; the north base's pipeline has mean 2.317797
    and variance 2.632370, and with one pump there its backorders are
    1.431583 (METRIC: 1.416288).
  - *The front (VARI-METRIC)* starts with a valve at the depot (spend
    3,000, availability 0.5794), then pumps at the depot. The cheapest
    stock on it for 95% costs 246,000:

    | Part | Depot | North | South |
    |---|---|---|---|
    | pump | 4 | 2 | 1 |
    | valve | 2 | 1 | 1 |
    | controller | 4 | 1 | 1 |

    with 0.85627 backorders and an availability of 0.95778 (north
    0.95986, south 0.95466). The step before it (221,000, a controller
    fewer at the depot) gives 0.94155.
  - *METRIC* would stop at 218,000 (one valve and one controller fewer
    at the depot), calling it 0.95004; by VARI-METRIC that stock gives
    0.93958.
- **Checks:** the hand-worked numbers above; the expected backorders
  against the Poisson closed form, and the depot's delay against its
  definition; one base with no depot against `spares_stock`'s spares on
  order with the demand going on; every point of the front against a
  search of every stock vector on a small case; the backorders falling
  and the spend rising along the front; a seeded simulation of the two
  echelons written in the test from this definition (Poisson demands, a
  shelf at each site, first come first served at the depot): the depot's
  backorders and delay, and a base's backorders where its resupply
  times are independent (everything repaired at the base; nothing held
  at the depot with a fixed depot repair time), within four standard
  errors, and elsewhere VARI-METRIC closer to it than METRIC; times and
  rates scale with the unit.
  The runs (2,000, fixed before running, each 20,000 h after 6,000 h
  of warm-up) gave, for the pumps with 3 at the depot and 2 and 1 at the
  bases: the depot's backorders 1.4931 (standard error 0.0091) against
  1.5032, an order's wait 212.2 h (1.1) against 214.7, and the bases'
  backorders 0.2767 (0.0031) and 0.3270 (0.0030) against VARI-METRIC's
  0.2735 and 0.3248, and METRIC's 0.1959 and 0.2834.
- **Learned / open questions:** the demand is taken as going on while a
  system waits, as METRIC takes it, where `spares_stock` slows it (a
  system waiting for a part makes no demand): close where backorders are
  few, which is where a target puts the stock. A count of a part off
  the hull (cheaper than the next point, but with fewer backorders
  removed per dollar than it) is not on the front, as in the textbook's
  marginal analysis; one on the hull's line is kept. The split of a
  part's count is not nested from one point to the next (a valve at the
  depot at 27,000 is two at the bases at 30,000). The availability's
  product over parts is exact, given the backorders, for one of each
  part in a system; with several of a part it takes a system's places
  as independent. The methods are on the diagram for its demand rates
  and refuse one that is not a series system. Left for later, each its own use case: parts
  within parts (MOD-METRIC), a redundant diagram (a missing part that
  need not ground the system), cannibalisation, lateral supply between
  bases, and a base with repair times or a ship time of its own. (A
  redundant diagram is UC-75, and a base's own times UC-76.)


### UC-75: "Each system has two pumps and runs on either. A pump owed to a system does not ground it, so why would I stock pumps as if it did? What should each site hold for 95% of the fleet, and what does the redundancy save?"

- **Status:** built: `spares_front` and `spares_allocation` on a diagram
  that is not a series system, and their `objective` (`rbd/_echelons.py`),
  numerical.
- **Who asks, and why:** UC-74's planner, whose systems have redundancy.
  UC-74 takes every part as needed, so it refused any diagram but a
  series one, and its front buys what removes the most backorders per
  dollar: a backorder of a redundant part is counted as one of a part
  that grounds the system.
- **What they know:** UC-74's, and the diagram: which parts stand in for
  each other. Here UC-74's fleet (12 and 8 systems, the same valve and
  two controllers, each needed) with two pumps in each system, either
  enough, each failing once in 2,000 h.
- **What they want back:** UC-74's, with the availability that of the
  diagram, and the stock chosen by the availability each dollar buys.
- **How it is solved (the pipelines as UC-74; a part's places that
  stand in for each other taken together):** each part's backorders at a
  base are UC-74's. A base's `P = N Z` places of a part are each empty
  with chance `q = EBO / P`, and its availability is the diagram's
  chance of working (the diagram's own structure, as
  `system_probability` works it out). A component the system needs is
  taken on its own, with chance `1 - q`, as the textbook takes every
  place: for a series system that is UC-74's product, unchanged. A part
  given by its `"demand_rate"` and not drawn in the diagram is needed by
  every system.
  - *A part's components the system can do without* (two or more of
    them) are taken together. The base's `B` backorders are holes in
    `min(B, P)` places drawn evenly from the `P`, so a set of `j` places
    is empty with chance `E[B (B - 1) ... (B - j + 1)] / (P (P - 1) ...
    (P - j + 1))` (`B` capped at `P`), not `q^j`: a pair has both empty
    with chance `E[B (B - 1)] / (P (P - 1))`. The holes among a
    system's `z` such places are hypergeometric given `B`, and the
    diagram's chance of working given `h` of them empty, placed evenly,
    comes from the diagram worked out with each empty on its own at the
    chances `0, 1/z, ..., 1`: a function of the places' states is a
    polynomial of degree `z` in that chance, and those `z + 1` values
    give its coefficients on the binomial chances of `h` holes. Several
    such parts are independent of each other (every combination of
    their chances). The matrix that gives the coefficients has a
    condition number that grows about 2.6-fold a place (2.3 for a pair,
    3.6e6 for 16), so the availability is within `cond * eps`: a few
    1e-16 for a pair, 1e-9 for 16 places, past which the part is
    refused.
  - *The front by availability* (`objective="availability"`; the default,
    `"auto"`, takes it for a diagram that is not a series system, and
    backorders for one that is, as UC-74). A part's loss is the fleet
    availability its holes cost with the other parts at the stocks they
    have reached. For each count of the part the best split between the
    depot and the bases is found as in UC-74, by that loss; the counts on
    the lower convex hull of the loss from the count reached are kept,
    and the step that buys the most availability per dollar, over the
    parts, is taken. Every part's hull is then drawn again, as its loss
    depends on the others' stocks.
- **Today:** by hand (UC-74's script, the pumps' demand doubled):
  - *With nothing held:* the north base's pumps in the pipeline are
    Poisson of mean 5.8176, all of them owed, in 24 places: a pair has
    both empty with chance `5.8176^2 / (24 * 23) = 0.06131` (a Poisson's
    `E[B (B - 1)]` is its mean squared; the chance of more than 24 owed
    is 3e-9), where places empty on their own give `0.2424^2 =
    0.05876`. The south's is `3.8784^2 / (16 * 15) = 0.06267`. With the
    valve's 0.9504 and the controllers' `0.88435^2` the bases'
    availabilities are 0.69771 and 0.69670, and the fleet's 0.69731
    (0.69961 with the holes independent; as needed parts, the pumps
    alone would leave `0.7576^2 = 0.574`).
  - *For 95%, by availability:* 210,000, with no pump at a base:

    | Part | Depot | North | South |
    |---|---|---|---|
    | pump | 4 | 0 | 0 |
    | valve | 2 | 1 | 1 |
    | controller | 4 | 1 | 1 |

    for an availability of 0.95114 (north 0.94866, south 0.95485; the
    same stock gave 0.95444 with the holes independent), with 6.2541
    backorders, most of them pumps a system does without.
  - *By backorders* (UC-74's front on this diagram) the first stock to
    reach 95% costs 278,000: twelve pumps (seven at the depot), a valve
    fewer at the depot and a controller fewer, for 0.95475 and 1.5051
    backorders. The redundancy is worth 68,000 of spares here, and
    backorders do not see it.
- **Checks:** the hand-worked numbers; every point of both fronts, both
  methods, against the model written out with the pair's `E[B (B - 1)] /
  (P (P - 1))` term by term; k-out-of-n stages (1 of 2, 2 of 3, 2 of 4,
  1 of 5, 5 of 6), two parts' places on a diagram that is not
  series-parallel with a third place the system needs, and components of
  two places each, against every placing of the base's holes counted
  (bound fixed before running from the condition number, 71 at six
  places: 1e-12); 1 of 16 against the hypergeometric written out (1e-9);
  a series diagram's fronts before and after the places were taken
  together, compared in full (20 fronts, both methods and every
  objective, a base's own times and three of a part to a system:
  identical to the last bit);
  a diagram that is not series-parallel against every state of its places;
  a series diagram worked out through its structure against the product;
  one part's front by availability, on a pair and on series systems,
  against a search of every stock vector (nothing at a point's spend or
  less is more available), and two parts' on a pair the same; UC-74's
  results unchanged to the last bit (its fronts before and after,
  compared in full); the unit of time.
  *The pair's holes*, by a seeded simulation: in UC-74's exact setting
  (nothing at the depot, fixed depot repairs), two pumps at the north
  base and one at the south, a pair is down with chance 0.02993 and
  0.03852 (the model's, to 1e-12 of the form above; places each empty on
  their own give 0.02561 and 0.03283). The simulation (2,000 runs as
  UC-74's, the holes placed by a seeded draw at the end of each; bound
  fixed before running: four standard errors) gave 0.02950 (standard
  error 0.00119) and 0.03606 (0.00155).
- **Learned / open questions:** taking each place on its own, as this
  use case first did, understates a pair's chance of being down, here
  by 14 to 15% of it (0.004 to 0.006 of a base's availability; 0.0023
  of the fleet's with nothing held and 0.0033 at the stock for 95%,
  which stays the same stock): backorders vary more than their mean
  says, and two holes at once are likelier for it. For places the
  system needs the same holes err the other way and by less (both
  empty at once is one outage, not two: the textbook's `(1 - q)^Z` is
  below the chance of no hole among `Z` places by about the same
  difference, a small part of `Z q`), and they are left as the
  textbook's, so that a series system's values stay UC-74's. Where a
  base is owed more than it has places the availability a pair's stock
  buys is not convex in the count (the first parts fill places whose
  partners are empty too), and the hull skips those counts: a front
  within a small budget can then be its first point alone. The holes'
  law takes the pipeline's whole distribution, which is METRIC's or
  VARI-METRIC's fit of it, exact only where UC-74's is. The front by availability has UC-74's
  guarantee for one part where a base's loss is convex in its stock (a
  part the system needs, a pair); with several parts each step is the
  best per dollar from the stock reached, which does not prove that
  nothing at a point's spend does better. On UC-74's small case of two
  needed parts one point of five was 0.0018 of availability short of
  the best stock at its spend (VARI-METRIC; none with METRIC, nor on the
  pair). On a series system the two objectives differ with several
  parts (the availability is their product) or where a part is owed
  more than a base has places; `"backorders"` stays the default there,
  as the textbook's and UC-74's. Where two
  parts are each owed in every place of a base, no one part's spares
  raise its availability from 0 and the front by availability is
  refused, naming `objective="backorders"`. A sub-system is still
  refused. Along a front by availability the split of every part is
  chosen again at each point.

### UC-76: "Our south base is remote: it repairs fewer pumps itself, takes longer when it does, and waits ten days for the depot where the north waits three. What does that do to the stock?"

- **Status:** built: a part's `"base_repair_fraction"`,
  `"base_repair_time"` and `"ship_time"` as `{base: value}`
  (`rbd/_echelons.py`), numerical.
- **Who asks, and why:** UC-74's planner, whose bases differ. UC-74
  took one repair fraction, one base repair time and one ship time for
  every base.
- **What they know:** UC-74's, with the south base's own: 10% of its
  pumps repaired there (the north 30%) in 96 h (48 h), and an order
  arriving in 240 h for pumps and valves (72 h) and 360 h for
  controllers (120 h).
- **What they want back:** UC-74's.
- **How it is solved:** UC-74's model is written per base, so only its
  inputs change: the depot's demand is `m0 = sum of m_j (1 - r_j)`, a
  base's share of it `f_j = m_j (1 - r_j) / m0`, and its pipeline has
  mean `m_j [r_j T_j + (1 - r_j)(O_j + EBO0 / m0)]` and VARI-METRIC's
  variance `m_j [r_j T_j + (1 - r_j) O_j] + f_j (1 - f_j) EBO0 + f_j^2
  VBO0`. The depot's repair time stays one number.
- **Today:** by hand:
  - *The pumps' depot* takes `12 / 2000 x 0.7 + 8 / 2000 x 0.9 = 0.0078`
    an hour, a pipeline of 4.68; the north's share is 0.5385. With
    nothing held the pipelines are 2.9088 (north, as UC-74) and `8 /
    2000 x (0.1 x 96 + 0.9 x 840) = 3.0624` (south, from 1.9392).
  - *One pump at the depot:* `EBO0 = 3.689279`, `VBO0 = 4.602341`, an
    order waits 472.98 h; the north's pipeline has mean 2.375335 and
    variance 2.640069, the south's 2.605144 and 2.799643.
  - *With nothing held* the south's availability is 0.42355 (0.56311 as
    UC-74), and UC-74's stock for 95% (246,000) now gives 0.91961 (the
    south 0.86331).
  - *The cheapest stock on the front for 95%* costs 295,000:

    | Part | Depot | North | South |
    |---|---|---|---|
    | pump | 4 | 2 | 3 |
    | valve | 2 | 1 | 1 |
    | controller | 3 | 2 | 2 |

    for 0.96183 (north 0.96502, south 0.95705): the stock moves from the
    depot to the bases, and to the south.
- **Checks:** the hand-worked numbers; the same value for every base as
  `{base: value}` against one number (every point of the front, equal in
  full); every point of the front against a search of every stock
  vector on a small case with a base's own values; UC-74's simulation
  with each base's own times: where resupply times are independent
  (nothing at the depot, fixed depot repairs; two pumps at each base)
  the depot's backorders 4.6780 (standard error 0.0084) against 4.68 and
  the bases' 1.1757 (0.0056) and 1.2939 (0.0066) against 1.1765 and
  1.2992; with three at the depot, its backorders 1.8797 (0.0101)
  against 1.8963, an order's wait 240.4 h (1.0) against 243.1, and the
  bases' 0.3183 (0.0033) and 0.4605 (0.0041) against VARI-METRIC's
  0.3167 and 0.4657 and METRIC's 0.2425 and 0.4162 (bounds as UC-74's,
  fixed before running: four standard errors where exact, VARI-METRIC
  closer than METRIC elsewhere).
- **Learned / open questions:** the depot is one site. (A base's own
  demand is UC-230.)

### UC-77: "Three aircraft ferry to a remote site (three flights each), fly a sortie a day there for 60 days with a kit of one engine and two generators and no resupply, then ferry home. Each starts with its real component ages. What is the chance each leg, and the whole campaign, is completed; how many failures and part demands should we expect in each leg; and what state is each aircraft in at the end of each leg?"

- **Status:** built: `Campaign`, `Leg`, `Campaign.hand_off`,
  `completion`, `failures` and `states` (#628), exact where nothing
  feeds back and simulated (`method="simulate"`) for a kit shared
  between places.
- **Who asks, and why:** the planner of a deployment, deciding whether
  the aircraft chosen and the kit packed will get through it. The same
  question is a plant's that runs a high-duty season and then a low-duty
  one: a run of *legs*, each one way of operating, the state at the end
  of one being the state the next starts from.
- **What they know:** the hierarchy is **phase, mission, leg,
  campaign**. A phase and a mission are `PhasedMission`'s. A *leg* is a
  mission flown a number of times (at a cadence, which only sets how
  much calendar time the leg takes), or a diagram operated for a period
  at a duty; a *campaign* is the legs in order, for one or more
  *members* (systems of one design), from each member's state. Here, in
  flying hours:

  | Component | Part | Life |
  |---|---|---|
  | `e1`, `e2` | engine | Weibull, scale 2,000 h, shape 1.5 |
  | `g1`, `g2` | generator | exponential, 1 in 600 h |
  | `nav` | nav unit | exponential, 1 in 2,500 h |

  | Mission | Phase | Hours | Needs |
  |---|---|---|---|
  | ferry flight (6 h) | take-off | 0.2 | both engines, a generator |
  | | cruise | 5.5 | an engine, a generator, the nav unit |
  | | landing | 0.3 | both engines, a generator |
  | sortie (3 h) | take-off | 0.2 | both engines, a generator |
  | | task | 2.0 | an engine, a generator, the nav unit |
  | | recovery | 0.8 | both engines, a generator |

  | Leg | Missions | Cadence | Draws on the kit |
  |---|---|---|---|
  | ferry out | 3 ferry flights | | no |
  | deployed | 60 sorties | one every 24 h | yes |
  | ferry home | 3 ferry flights | | no |

  | Aircraft | `e1` | `e2` | `g1` | `g2` | `nav` (ages, h) |
  |---|---|---|---|---|---|
  | A | 300 | 300 | 100 | 400 | 500 |
  | B | 1,200 | 50 | 0 | 0 | 2,000 |
  | C | 0 | 0 | 800 | 800 | 0 |

  and the kit: one engine and two generators, for the fleet.
- **What they want back:** for each member and leg, the chance that
  every mission of the leg succeeds, and that every mission up to the
  leg's end does (the last leg's is the campaign's); the same for every
  member at once; the expected failures of each component in each leg,
  and so the demands on each part; and the state at each leg's end:
  each component's chance of being failed then and the age of the unit
  fitted, the stock left, the flying hours and the calendar time.
- **How it is solved:** the rules first, as a first step states them.
  - *Nothing feeds back.* Every mission of every leg is flown by every
    member whatever has failed: a mission that fails is not completed,
    and the flying goes on. A component's clock runs through every
    mission (as it runs through every phase of a `PhasedMission`), so a
    leg of `n` missions of `T` hours ages each fitted unit `n T` hours;
    a period of length `L` at duty `d` ages it `d L`. That is every
    component of the campaign, in every leg: one that a leg's diagrams
    do not use still ages, can fail and is swapped from the stock in
    that leg (as a component a phase does not use ages through that
    phase of a `PhasedMission`). A mission succeeds
    as `PhasedMission` says: each phase's diagram works to the phase's
    end. On the calendar a leg of `n` missions, one every `E`, takes
    `n E`: the idle time after its last mission is the leg's too (the
    next leg starts a whole `E` after that mission's start); with no
    cadence it takes its operating time, `n T`, and a period its length
    `L`.
  - *The hand-off.* A component failed at a leg's end is failed at the
    next leg's start; its age stops. Members start from a
    `NodeState` each (`age`, `alive`).
  - *Stock.* A leg either draws on the campaign's stock or does not.
    One that does swaps failed components for new ones (age 0), each
    taking one of its part from the stock, before its first mission and
    after each of its missions (a period: at its start and its end);
    where the stock runs short, members are served in the order given
    and a member's components in the missions' order. A swap takes no
    time. A component with no part in stock stays failed. What is left
    is the next leg's stock.
  - *A new unit may be dead on arrival* (a life with `f0`): one of age 0
    as the campaign starts, or one fitted since. It has failed as it is
    fitted, a failure of that leg (of the first for one that starts new),
    and gives way at the next swap or repair. One of any other age works.
  - *Exact where nothing is swapped.* A component then fails once, so
    every occurrence of a phase succeeds if its last does, and a leg of
    `n` missions is its last mission with `(n - 1) T` hours before it:
    the campaign is one `PhasedMission` of the legs' last missions, each
    component's life taken from its age (`R(a + t) / R(a)`), worked out
    exactly as any mission is. The members are independent, so the
    chance all complete is the product. A component's expected failures
    in a leg are `[F(a + t1) - F(a + t0)] / R(a)`, its age at the end `a
    + t1` and its chance of being failed `[F(a + t1) - F(a)] / R(a)` (a
    new one's are `F(t1)` in its first leg, and `F(t1)`).
  - *Exact failures and stock where each stocked part has one place.*
    A part fitted in one place of one member has a line of its own:
    what it does depends on nothing else, as the flying goes on
    whatever fails. Its unit is then new at one of the swaps (or the
    one the campaign started with), and the chances of each (which
    swap fitted the unit now in place, or since when it has been
    failed, and the stock left) are carried from mission to mission:
    exact sums of the life's survival at the missions' ends. The
    completion with swaps is not exact (a component comes back, so a
    phase's last occurrence no longer stands for the others), nor are
    the failures of a part with several places (two engines, or one
    kit for three aircraft): those are simulated.
  - *Simulated otherwise:* each fitted unit's life drawn (from its age
    for those the campaign starts with), the legs played mission by
    mission with the swaps, seeded, each value with its confidence
    interval.
- **Today:**
  - *Without a kit, from new,* `PhasedMission` takes every phase of
    every flight as a phase of one mission (198 phases):

    ```python
    import surpyval as surv
    from repyability import NonRepairableRBD, PhasedMission

    engine = surv.Weibull.from_params([2000.0, 1.5])
    generator = surv.Exponential.from_params([1 / 600.0])
    nav = surv.Exponential.from_params([1 / 2500.0])
    parts = {"e1": engine, "e2": engine, "g1": generator, "g2": generator,
             "nav": nav}

    def diagram(edges):
        used = {n for edge in edges for n in edge} - {"s", "t"}
        return NonRepairableRBD(edges, {n: parts[n] for n in used})

    both = diagram([("s", "e1"), ("e1", "e2"), ("e2", "g1"), ("e2", "g2"),
                    ("g1", "t"), ("g2", "t")])
    either = diagram([("s", "e1"), ("s", "e2"), ("e1", "g1"), ("e1", "g2"),
                      ("e2", "g1"), ("e2", "g2"), ("g1", "nav"),
                      ("g2", "nav"), ("nav", "t")])
    ferry = [("take-off", 0.2, both), ("cruise", 5.5, either),
             ("landing", 0.3, both)]
    sortie = [("take-off", 0.2, both), ("task", 2.0, either),
              ("recovery", 0.8, both)]
    legs = [("ferry out", ferry, 3), ("deployed", sortie, 60),
            ("ferry home", ferry, 3)]
    whole = PhasedMission([
        ((leg, k, name), hours, rbd)
        for leg, mission, n in legs for k in range(n)
        for name, hours, rbd in mission
    ])
    whole.reliability()                     # 0.7763788
    failing = whole.phase_failure_probabilities()
    # summed by leg: 0.0096150, 0.1906531, 0.0233531
    ```

    It has no way to start from the aircraft's ages, to say what failed,
    or to swap anything.
  - *Without a kit, from the ages, by hand.* Every phase needs a
    generator, every mission ends needing both engines, and the nav
    unit is last needed at the end of the last cruise or task, so an
    aircraft gets through a leg ending at `t` flying hours (the nav
    unit last needed at `t'`) with probability `R_e1 R_e2 [1 - (1 -
    R_g1)(1 - R_g2)] R_nav(t')`, each `R` from its component's age. The
    legs end at 18, 198 and 216 h, with `t'` = 17.7, 197.2 and 215.7:

    | | through ferry out | through deployed | the campaign |
    |---|---|---|---|
    | A | 0.981605 | 0.745656 | 0.720337 |
    | B | 0.979448 | 0.725756 | 0.699315 |
    | C | 0.990385 | 0.799732 | 0.776379 |
    | all three | 0.952187 | 0.432786 | 0.391095 |

    (C, new but for its generators, whose lives have no memory, is the
    mission from new above.) The expected failures, summed over the
    fleet by part:

    | | ferry out | deployed | ferry home |
    |---|---|---|---|
    | engine | 0.0250 | 0.3160 | 0.0357 |
    | generator | 0.1773 | 1.5091 | 0.1275 |
    | nav unit | 0.0215 | 0.2069 | 0.0199 |

    For one component: B's `e1`, 1,200 h old, fails in the three legs
    with 0.01044, 0.10233 and 0.00999, and is failed at their ends with
    0.01044, 0.11277 and 0.12276, 1,416 h old if not.
  - *With the kit,* a plain simulation of the rules above (20,000
    campaigns, fixed before running, seed 628; standard errors to
    0.0035 on the chances):

    | | deployed, every sortie | ferry home, every flight | through deployed | the campaign |
    |---|---|---|---|---|
    | A | 0.8049 | 0.8726 | 0.7952 | 0.7746 |
    | B | 0.7865 | 0.8734 | 0.7749 | 0.7538 |
    | C | 0.8590 | 0.8810 | 0.8572 | 0.8385 |
    | all three | | | 0.5304 | 0.4914 |

    The same code with an empty kit gave 0.7208, 0.6958 and 0.7754 for
    the campaign, and 0.3876 for all three, against the exact values
    above. The kit takes the fleet's chance of flying every mission
    from 0.39 to 0.49. It cannot do much more for a sortie, which ends
    needing both engines (an engine lost in a sortie fails that sortie
    whatever is in the kit), but an aircraft that lost a generator
    keeps its pair for the days after, and one that failed a sortie is
    whole again for the flights home (0.87 to 0.88 fly all three,
    where 0.70 to 0.78 would without the kit). The fleet's
    expected generator failures in the deployed leg rise to 1.76 (from
    1.51: a swapped unit can fail too), the engines' stay at 0.32, and
    at the end of the deployed leg the kit holds 0.70 engines and 0.54
    generators on average, the generators gone in 59% of campaigns.
  - *A part with a line of its own, by hand.* Aircraft A alone with one
    spare nav unit: the unit's rate is `λ` = 1/2,500 an hour. It fails
    in the ferry out with `p = 1 - exp(-18 λ)` = 0.007174, and is
    swapped on arrival. A unit new at the start of the deployed leg
    fails in it with `q = 1 - exp(-180 λ)`, in sortie `K` with
    `exp(-3 λ (K - 1)) (1 - exp(-3 λ))`, and the spare fitted after
    sortie `K` then fails in the `60 - K` sorties left with `1 -
    exp(-3 λ (60 - K))`, which summed over `K` is `r` = 0.0024307. So
    the expected failures in the deployed leg are `p q + (1 - p)(q +
    r)` = 0.071882, the spare is used by its end with `p + (1 - p) q` =
    0.076145, the unit is failed at its end with `p q + (1 - p) r` =
    0.0029116, and the expected failures in the ferry home are
    0.0071533.
- **Checks:** the exact completion against the closed form above and
  against `PhasedMission` of every phase of every flight, from new and
  (with each life taken from its age) from the ages; a leg of one
  mission against the mission; a period against the diagram's `sf` and
  `sf_given_state`; the expected failures and the states against the
  closed forms; the line of its own against the sum above, and against
  the simulation for a Weibull life with two spares; the simulation
  against every exact value (within four standard errors, the runs and
  seeds fixed before running) and, with the kit, against the plain
  simulation above; the times scale with the unit.
- **Learned / open questions:** "nothing feeds back" is what makes the
  exact values possible, and it is a choice: an aircraft that fails a
  mission keeps flying here, where a planner may want its campaign to
  stop (or the mission flown again). Stopping changes no completion
  chance, only the failures and states after the first failed mission.
  The chance a leg is completed says little of how much of it was
  (58 sorties of 60): the expected missions completed is the next
  question. Not in this first step (#628's later list): repairs and
  turnarounds that take time, resupply, stock at several places, kit
  targets, phases on repairable diagrams, clocks other than time, k
  of the members needed, robbing parts between members, covariates
  (or a life model) that change from leg to leg, saving and loading a
  campaign, a simulation run to a tolerance, and a campaign's levers
  for a sensitivity. Nor a
  mission with blocks on standby, repairs during its phases or
  common-cause groups as a leg's mission, or a component that fails on
  demand: a leg refuses them.

### UC-79: "This seal's failure has safety consequences. What is the longest replacement age that keeps its failures under 1 in 10,000 hours, or its chance of failing in each cycle under 1%? And the trip demanded once in 10 years: what test interval keeps a demand meeting it failed under 1 in 100,000 years?"

- **Status:** built: `scheduled_replacement(part,
  target_failure_probability=, target_failure_rate=)` and
  `optimal_failure_finding_interval(target_multiple_failure_rate=,
  demand_rate=)`.
- **Who asks, and why:** the RCM analyst choosing a task for a failure
  mode with safety or environmental consequences. Such a mode has no
  cost to trade against (SAE JA1011, IEC 60300-3-11): it has a
  tolerable risk, stated as a rate (once in so many hours or years) or
  as a chance in each cycle, and the task must keep it there. For an
  evident failure the task is a scheduled replacement; for a hidden one
  (a trip, a relief valve) it is failure finding, and the tolerable
  rate is of the multiple failure, a demand meeting the device failed.
- **What they know:** the part's fitted life (the seal a Weibull of
  scale 5,000 hours and shape 3; the trip failing hidden at 0.001 a
  year), the limit (1e-4 failures an hour, or 1% a cycle; 1e-5
  multiple failures a year) and, for the trip, the demand rate (0.1 a
  year). No prices.
- **What they want back:** the longest interval meeting the limit, and
  the risk at it (the chance in a cycle and the rate), so the record
  shows the limit is met; or, where none meets it, why.
- **How it is solved (exact, model time):**
  - *Chance in each cycle:* `F(T)` rises with the age, so the longest
    age within `p` is the life's quantile, `T = F^-1(p)`: the last
    number with `F(T) <= p`, by bisection (`utils.roots.last_within`).
  - *Rate:* UC-18's `F(T) / M(T)`, `M` the integral of `R` to `T`. As
    `T` grows it tends to `1 / MTTF`: at or below the limit, running to
    failure meets it and no age is needed (refused, saying so). Above,
    `F(T) / M(T) >= F(T) / MTTF`, so no age past `F^-1(r MTTF)` meets
    it, and the longest that does is the last crossing of `r` below that
    age: found on a grid of ages (down to 1e-12 of it) and then
    to the root, each dip on the grid followed to its least and a rate
    still falling at the grid's first age followed towards 0; the root is
    halved (`last_within`) to the last number within the limit, so the
    age given meets it. Its derivative has the sign of `h(T) M(T) - F(T)`,
    which rises where the hazard does: for a rising hazard there is one
    crossing, for a bathtub the crossing on its rising side, and for a
    falling hazard none (refused, with the least rate any age gives).
  - *Both limits:* the shorter age.
  - *Failure finding:* the multiple failures are `d U`, so a limit `L`
    on them is UC-18's target on the mean unavailability, `U <= L / d`,
    and the interval the last number within it (`last_within`).
- **Today:** the numbers come by hand, giving the part prices it does
  not have (`scheduled_replacement` needs them) and finding the root:

  ```python
  seal = NonRepairable(surv.Weibull.from_params([5000.0, 3.0]), planned_cost=1.0, unplanned_cost=2.0)
  age = brentq(lambda t: scheduled_replacement(seal, t).failure_rate - 1e-4, 1000.0, 5000.0, xtol=1e-9)
  round(age, 1), round(scheduled_replacement(seal, age).failure_probability, 4)   # (3721.6, 0.3379)
  round(float(seal.reliability.qf(0.01)), 1)                                      # 1079.0
  trip = NonRepairable(surv.Exponential.from_params([0.001]))
  round(optimal_failure_finding_interval(trip, target_unavailability=1e-5 / 0.1).interval, 5)   # 0.20001
  ```

  The seal is replaced at 1,079 hours for 1% a cycle, or at 3,722 hours
  for 1e-4 an hour (a third of the cycles then end in a failure, but a
  cycle averages 3,379 hours); both limits, 1,079 hours. The trip is
  tested every 0.20001 years, about 73 days (for an exponential life
  `1 - (1 - e^-x) / x = 1e-4`, `x = lambda tau`, near `2e-4`).
- **Checks:** the quantile against the Weibull's closed form `eta (-ln(1
  - p))^(1/beta)`; the rate's age against `F / M` worked by quadrature
  in the test and a dense scan of ages; a bathtub life (an early-failure
  life and a wear-out one in series, a diagram) whose rate dips and rises, against the scan's last crossing; the refusals
  (a falling hazard, an exponential above the limit, running to failure
  within it, a limit given with an interval); the trip's interval
  against the exponential's closed form and against
  `target_unavailability` at `L / d`; the costs given with a limit when
  the part has prices, and None when it has none.
- **Learned:** a limit is a `target_*` keyword on the function that
  already takes the task, as failure finding had it, not a new function.
  The rate per cycle and the rate per unit time answer different
  questions: a long age keeps the rate low while most cycles end in a
  failure, so the record should state which limit was meant. Prices are
  not needed for a limit, so a result's costs are None without them.
  Failure finding's unavailability is `1 - MTTF / (tau sum R(j tau))`,
  good to about 2e-16 absolute (about 1e-9 of a target of 1e-7): summing
  its excess as itself, `sum of the integral of F(x) - F(j tau)` over
  each interval, takes F's integral over every interval (some twenty
  passes of the sum) for that floor alone, and would not shorten the
  sum, which needs as many terms as intervals in the life either way;
  it is left as it is.

### UC-80: "By when have 10% of missions failed, and when is a failure most likely?"

- **Status:** built: `PhasedMission.df`, `bx_life`,
  `mean_time_to_failure`, `tornado` and `structural_importance`, exact
  (or numerical) wherever `reliability_over_time` is, and refused with
  the reason elsewhere.
- **Who asks, and why:** a mission analyst whose requirement is written
  as a life over the mission's profile ("no more than 1% of missions
  lost in the first 10 hours", "B10 after the cruise") or as a mean time
  to failure, and who wants to know where in the profile the losses
  fall, which parameter moves the mission most, and, before any life
  data, which component the profile leans on. `PhasedMission` gives the
  reliability over the mission's time, but not the density, a B-life,
  a mean, a tornado or a structural importance, which a diagram has
  (MODEL_ATLAS's gap row).
- **What they know:** the mission and its components. Here a
  twin-engined aircraft: each engine exponential at `λ` = 1/200 an
  hour; take-off (0.5 h) and landing (0.5 h) need both engines, the
  cruise (20 h) either.
- **What they want back:** the time by which `x`% of missions have
  failed (a B-life); the density of the time to failure within the
  phases, with the steps at a phase's start that the reliability
  already shows; the mean time to failure of the missions that fail;
  the tornado of the mission's reliability over its levers; and each
  component's structural importance over the mission.
- **How it is solved:** each is a function of the reliability over the
  mission's time, `R(t)` (`reliability_over_time`), which is right
  continuous: it falls through a phase as the blocks fail and may step
  down at a phase's start, where the phase needs a block that has
  already failed (a time at a boundary belongs to the phase starting
  then).
  - *The density* `f(t) = -dR/dt` within the phase under way at `t`:
    the mission decision diagram's derivative by each component's
    segment of that phase, over its reliability at the phase's start,
    times its density, summed (the parts of the Barlow-Proschan
    importance); with blocks on standby or repaired, the Markov chain's
    flow into its failed states. A step at a phase's start is a
    probability, not a density: it is `R` just before less `R` at the
    start, which `phase_failure_probabilities` and
    `reliability_over_time` give. A phase of no duration has none.
  - *The B-life* `inf {t : R(t) <= 1 - x/100}`: the phase whose start
    or span takes `R` past the target is found from `R` at the phases'
    starts and ends; a target passed in a step is that phase's start,
    one passed within a phase is found there, from `1 - R` where that is
    the smaller (`_measures.first_times`). A target below `R` at the
    mission's end is never reached (the mission does not lose that
    many), and is refused with what it does lose.
  - *The mean time to failure* of the missions that fail: `E[T | T <=
    D] = (E[min(T, D)] - D R(D)) / (1 - R(D))`, `E[min(T, D)]` being
    `expected_mission_time` (a mission that succeeds has no time to
    failure, so the unconditional mean does not exist).
  - *The tornado*: the mission rebuilt with each lever (a component's
    parameter, a phase's duration) at its low and at its high, its
    exact reliability, as a diagram's `tornado` does with its own
    levers.
  - *The structural importance*: a component's state over the mission
    is the phase it fails in, or none (a phase in which it is
    guaranteed is not one it can fail in). The structural importance
    of `i` is the fraction of the other components' states in which
    `i` is pivotal: the mission succeeds with `i` working throughout
    and fails with it failed from the start (from the first phase it
    can fail in: a block guaranteed in a phase is up in it). It is the Birnbaum
    importance with each of the others' states equally likely (in its
    `r`-th phase it can fail in, of `m`, it fails with `1 / (m + 2 -
    r)` given it got there), worked out by the mission's decision
    diagram. With one phase it is the diagram's
    `structural_importance`. A common-cause group's causes are held
    working (they do not change it, as on a diagram). Blocks on standby
    or repaired have states that are not a phase of failure: refused.
- **Today:** by hand, with `p(t) = exp(-λ t)` and `p0 = p(0.5)`:
  - `R(t) = p(t)^2` in the take-off, `2 p0 p(t) - p(t)^2` in the cruise
    (both engines up at 0.5 h, at least one at `t`), and `p(t)^2` again
    in the landing. So `R(0.5) = 0.995012`, `R` just before 20.5 h is
    0.986002, `R(20.5) = 0.814647` (a step of 0.171354: an engine lost
    in the cruise fails the landing), and `R(21) = 0.810584`.
  - The density is `2 λ p(t)^2` in the take-off (0.01 at 0), `2 λ
    p(t) (p0 - p(t))` in the cruise (0 at its start, 0.000440 at 10 h,
    0.000838 at 20 h) and `2 λ p(t)^2` in the landing (0.008146 at its
    start). A failure is most likely at the landing's start: 17% of
    missions are lost there at once.
  - B0.1 is in the take-off: `-ln(0.999) / (2 λ)` = 0.100050 h. B1 is in
    the cruise: `p = p0 - sqrt(p0^2 - 0.99)`, `t = -ln(p) / λ` =
    15.224159 h. B10 and B15 are the landing's start, 20.5 h. B20 is
    never reached: 18.94% of missions fail.
  - `E[min(T, 21)]` is the integral of `R`: `(1 - p0^2) / (2 λ) + 2 p0
    (p0 - p(20.5)) / λ - (p0^2 - p(20.5)^2) / (2 λ) + (p(20.5)^2 -
    p(21)^2) / (2 λ)` = 20.743725 h, so the mean time to failure of the
    missions that fail is `(20.743725 - 21 R(21)) / (1 - R(21))` =
    19.647026 h.
  - `R(21) = exp(-21 (λ1 + λ2))` (both engines must last to land), so
    with each lever moved a tenth either way: the cruise's duration
    (18 to 22 h) swings `R` from 0.826959 to 0.794534 (0.032426), each
    engine's rate from 0.819140 to 0.802118 (0.017023), and the
    take-off's or landing's duration 0.000811.
  - The mission succeeds only if both engines last to its end, so `e1`
    is pivotal only where `e2` never fails: 1 of its 4 states (fails in
    the take-off, the cruise, the landing, or never), a structural
    importance of 1/4 each, where each phase's diagram gives 1/2.
  - Today these take `reliability_over_time` on a grid, differences by
    hand, a root finder and `expected_mission_time`; the tornado and the
    structural importance cannot be had at all.
- **Checks:** each value against the closed forms above; a mission of
  one phase against its diagram's `df`, `bx_life`, `tornado` and
  `structural_importance`; the density integrated over the phases, with
  the steps, against the unreliability; a cold standby pair (by the
  mission's Markov chain) against `R(t) = exp(-λ t) (1 + λ t)`; a
  common-cause group leaving the structural importance as it was; the
  refusals against their routes; the values scale with the unit of
  time.
- **Learned / open questions:** the B-life of a phased mission often
  sits on a phase's start, where the losses come at once; a density
  alone hides them, so the density is of the losses within the phases
  and the steps are named beside it. The structural importance counts
  the phases as states, so splitting a phase in two, or adding one of
  no duration or one a component is not used in, changes it though the
  mission's logic does not: it is of the profile as given. With blocks
  on standby or repaired, the reliability's complement loses its digits
  where little fails, so the density is the chain's flow into its
  failed states and the integral of the unreliability each phase's
  bordered exponential, both exact (a quadrature of `1 - R` did not
  converge at small rates). Likewise a difference of `F(t)` loses the
  density's digits late in a mission, where `F` is large against it,
  so the density is the diagram's derivative, not a difference. Holding
  a block "failed from the start" for an importance must respect a
  phase in which it is guaranteed: the Birnbaum importance had held it
  failed there too, and gave a block that no phase it can fail in
  needs an importance near 1; it now fails from the first phase it can
  fail in.

### UC-82: "The warning lasts about 3 months and an inspection finds it 9 times in 10. How often must we inspect to miss no more than 1 failure in 1,000 years?"

- **Status:** built: `optimal_on_condition_interval(...,
  target_failure_rate=)`.
- **Who asks, and why:** the RCM analyst choosing an on-condition task
  for a failure mode with safety or environmental consequences, which
  has a tolerable rate of failures rather than a cost to trade (SAE
  JA1011): the inspection interval must keep the warnings missed within
  it.
- **What they know:** the P-F interval (a fixed 0.25 years, or a fitted
  model of it), the chance an inspection finds a warning that is there
  (0.9), how often warnings start (once in 5 years, 0.2 a year), and the
  limit (1e-3 failures a year). No prices.
- **What they want back:** the longest interval within the limit, and
  the failures and the chance of finding a warning at it.
- **How it is solved (exact, model time):** the failures are the onset
  rate times UC-18's chance a warning is missed. For a fixed warning
  `x` it is `q^floor(k) (1 - p frac(k))`, `k = x / tau`, `q = 1 - p`:
  continuous (at whole `k` both sides are `q^k`) and falling as `k`
  grows, so rising with the interval; a spread warning is a mixture of
  such terms, rising too. The longest interval is then the root of
  `onset (1 - detection(tau)) = limit`, bracketed outward from the
  warning's mean (halving or doubling) and halved (`last_within`) to
  the last number within the limit, so the interval given meets it. A limit at or above the onset
  rate needs no inspection, and one no interval meets (warnings of
  length 0, always missed) is refused, each saying so. Prices are optional and
  give the cost rate.
- **Today:** by hand, with `on_condition` and a root finder:

  ```python
  def missed(tau):
      return on_condition(0.25, tau, onset_rate=0.2, detection_probability=0.9).failure_rate
  round(brentq(lambda t: missed(t) - 1e-3, 0.01, 1.0, xtol=1e-12), 6)   # 0.097826
  ```

  By hand: a miss may be at most `1e-3 / 0.2 = 0.005`; with two whole
  inspections in the warning, `0.1^2 (1 - 0.9 f) = 0.005` gives `f =
  5/9`, so `k = 23/9` and `tau = 0.25 * 9 / 23 = 9/92` years, 0.097826,
  about 36 days.
- **Checks:** the fixed warning's `9/92` exactly; a Weibull warning
  against the miss probability integrated by quadrature in the test and
  against a seeded simulation of inspections at a random phase; the
  interval a little longer misses more than the limit; limits near the
  onset rate (an interval far past the warnings, `0.9 E[X] / tau`
  found) and far below it (an exponential warning, `2 tau` missed);
  the refusals.
- **Learned:** the same `target_failure_rate` spelling as UC-79's
  scheduled replacement. A spread warning needs a shorter interval than
  a fixed one: 0.047 years for a Weibull of scale 0.25 and shape 3 (a
  mean of 0.22 years), as the short warnings are the ones missed. A
  small detection probability on a spread warning is slow (about 15 s
  at `p = 0.01`): the miss is a sum over about `37 / p` inspection
  intervals, each taking its own quadrature of the warning's survival.
  The algorithmic fix is plain: take the survival's integral over every
  interval at once (one vectorised quadrature over the knots `k tau`,
  as `_mean_lifetime._integrate` does), so a call is one pass; left for
  its own change, as nothing asked here needs it.

### UC-83: "Between sorties the ground crew repairs what failed, 4 hours a job, one job at a time, 21 hours to the next sortie. What chance does each sortie fly on time, and the leg complete?"

- **Status:** built: `Leg(repair_time=...)`, its rules in
  `_campaign_play.play`; `failures` and `states` exact a place at a
  time where no repair can overrun its window, simulated otherwise;
  `completion` simulated, with `ready`, the chance every repair window
  of a leg closes with nothing left to repair.
- **Who asks, and why:** UC-77's deployment planner, with or without a
  kit. UC-77 left a failed component failed until a swap from the
  kit; on the deployment the ground crew repairs between sorties
  (UC-77's "learned": repairs between missions that take time).
- **What they know:** UC-77's campaign, and on the deployed leg (a
  sortie of 3 h every 24 h, so 21 h between sorties) each failed
  component is repaired by the aircraft's own crew, one job at a time,
  4 h a job, the repaired unit as new. And a surge: a sortie every 6 h
  (3 h between).
- **What they want back:** UC-77's values with the repairs: the chance
  each leg and the campaign is completed, the expected failures and the
  state at each leg's end; and the chance each sortie flies whole, every
  repair done by its start (on time).
- **How it is solved:** the rules first, stated once in
  `_campaign_play.play`. After each mission of a leg with a
  `repair_time` (and after its swap, which takes no time and comes
  first), each member's crew works in the window to the next mission's
  start (`every` less the mission's duration) on its failed components
  one job at a time: one left unfinished from the window before first,
  then the others in the campaign's order. A job takes `repair_time` of
  the window, and the unit repaired is new. A job unfinished when the
  window closes leaves its unit failed for the next mission (nothing
  feeds back: the sortie flies on time without it) and goes on in the
  next window; one unfinished at the leg's end is dropped, the unit
  handed on failed. Units do not age in a window. A crew is a member's
  own, so the members stay independent.
  - *Exact a place at a time where no repair can overrun:* with every
    component of a member failed at once, `n` jobs of `repair_time`,
    within the window, every failed unit is new by the next mission
    whatever else failed, so each place is its own affair, as UC-77's
    line: its unit after each window is the one fitted then (`_line`).
    `ready` is then 1.
  - *Completion is simulated* (`method="simulate"`; the exact route
    refuses, naming it). A repaired unit comes back, so a phase's last
    occurrence no longer stands for the others. Where no repair can
    overrun every mission starts whole, but the missions' successes
    still depend on each other through the units' ages: a Weibull engine
    that lasted one sortie is older for the next, and one that failed
    in a sortie the aircraft still completed (the other engine carried
    the task) is new for the next. The chance every sortie succeeds is
    then a sum over the members' joint histories: a chain whose state is
    every place's age at a mission's start (the mission it was last
    renewed at), `(n + 1)^c` states for `c` components over `n`
    missions (61^5, some 845 million, for UC-77's sortie leg). The
    places are independent, but the event "every mission succeeds" ties
    them within each mission, so the chain does not split into one per
    place, as the failures and states do.
  - *Simulated otherwise*, as UC-77's, the repaired units' lives drawn
    in `play`'s order after the swaps' (by member, the job under way
    first, then the campaign's order).
- **Today:** none of it: UC-77 has no repair. By hand:
  - A generator (1 in 600 h) that may have failed in the ferry out
    (18 h) fails in the deployed leg with `exp(-18 λ) (1 - exp(-3 λ)) +
    59 (1 - exp(-3 λ))` expected failures (each sortie after the first
    starts new), 0.299104 for each, against 0.251522 (A's `g1`, UC-77)
    with no repair; the fleet's six give 1.7946. In the ferry home every
    unit is whole again, a generator failing with `1 - exp(-18 λ)` =
    0.029554. B's 1,200-hour engine fails in the deployed leg with
    0.103688 and is failed at its end with 0.
  - In the surge (3 h between sorties) no 4 h job is done by the next
    sortie, so a leg's windows all close empty only if nothing has
    failed by its end (a failure from the ferry out counts: its job
    waits for the deployed leg's first window): `ready` is `prod R(a +
    198) / R(a)` over the aircraft's components, 0.418319 (A), 0.407155
    (B) and 0.448656 (C).
  - The completion, by the simulation of the rules (20,000 campaigns,
    seed 628; an independent simulation of 200,000 gave the same within
    its error): through the deployed leg 0.8212 (A), 0.8014
    (B), 0.8807 (C), all three 0.5782, and the campaign 0.5447, against
    0.39 with no kit and no repair and 0.49 with UC-77's kit. In the
    surge the campaign falls to 0.5085.
- **Checks:** the exact failures and states against the hand sums
  above, and against the simulation; `ready` in the surge against its
  product; the simulation against a plain one written in the test, and
  against `R^60` for a leg of exponential units from new (each sortie
  then starts new, and independent); `hand_off` with a repair against
  the state worked out by hand (a unit repaired is new, one whose job
  overran is failed); a leg of no repairs plays as before (the seeded
  values of UC-77's guide unchanged); the routes.
- **Learned / open questions:** no exact completion holds in general
  where repairs cannot overrun (above), but two special cases would:
  every life exponential (each mission after the first then starts new
  and the missions are independent: the first's chance times the
  mission's reliability from new to the power `n - 1`), and every
  mission series at its end in every component that can fail (a
  failure then fails the leg, so completing it means no repair was
  needed: the closed form of UC-77). Neither is UC-83's (its engines are
  Weibull, its mission redundant in the task), so neither is built; the
  expected missions completed (UC-86) is exact where these are not,
  being a sum of each mission's own chance. A crew per member keeps the
  members independent; a crew for the fleet (one job at a time across the
  aircraft) would tie them, and is not built. A repair time is fixed: a
  distribution of repair times, a repair that needs a part from the
  stock, and a sortie delayed until its repairs are done (which feeds
  back on the clock) are later steps.

### UC-85: "This seal is 3,000 hours old. What is the latest I can replace it and keep the chance of a failure before then under 2%? And the expected consequence of failures under 2,500?"

- **Status:** built: `NonRepairable.failures(age=,
  target_failure_probability=, target_expected_cost=)`.
- **Who asks, and why:** the planner of UC-12 with a risk limit in
  place of a cost: a failure of this seal has safety or environmental
  consequences, the replacement is to be planned, and the question is
  how long it may wait.
- **What they know:** the life (a Weibull of scale 5,000 hours and shape
  3), the unit's age (3,000 hours), the consequence of a failure (50,000
  as its `unplanned_cost`) and the limit: a 2% chance of a failure
  first, or an expected consequence of 2,500.
- **What they want back:** the longest window from now within the
  limit, with UC-5's forecast over it (the chance, the expected failures
  and their cost), so the record shows the limit is met.
- **How it is solved (model time, from the state):** the chance the
  unit fails in a window `t` is `(F(a + t) - F(a)) / R(a)`, rising with
  `t`: the window ends where the survival reaches `R(a) (1 - p)`,
  first guessed on the survival's side (`isf`), then bracketed and
  halved on exactly the chance `failures` reports. That chance is taken
  from `F` where it is under a half and from `R` above, so a tiny
  chance or a large age (`R(a)` of 1e-55) keeps its digits, and the
  chance reported never passes the limit; exact. The expected cost is the unplanned cost times UC-5's expected
  failures (the unit's and its replacements', a renewal count), rising
  with `t` too: its window is bracketed from a typical life (halving or
  doubling) and halved the same way. Both halve until the window and
  the next number up straddle the limit, so the window is the last
  number within it, as exact as `failures` itself. A limit the unit
  meets however long it runs (some units never fail: the expected
  failures come to at most the unit's chance of ever failing over the
  share that never does; or no unplanned cost) leaves the window to the
  other limit, and with none is refused, saying so; a cost above the
  limit just after 0 (units dead on arrival) is refused too, naming
  that floor.
- **Today:** by hand, with `failures` and a root finder:

  ```python
  seal = NonRepairable(surv.Weibull.from_params([5000.0, 3.0]), unplanned_cost=50_000.0)
  chance = brentq(lambda t: seal.failures(t, age=3000.0).probability - 0.02, 1.0, 2000.0, xtol=1e-9)
  cost = brentq(lambda t: seal.failures(t, age=3000.0).expected_cost - 2500.0, 1.0, 2000.0, xtol=1e-9)
  round(chance, 2), round(cost, 1), round(seal.failures(cost, age=3000.0).probability, 4)   # (90.76, 220.8, 0.05)
  ```

  By hand: `R(3000) = exp(-0.6^3) = 0.80574`; the window for 2% has `R(a
  + t) = 0.98 R(3000)`, so `a + t = 5000 (0.216 - ln 0.98)^(1/3) =
  3090.76`: replace within 90.76 hours. An expected cost of 2,500 is
  0.05 failures, nearly all the current unit's (a new one fails within
  220.8 hours with a chance of 8.6e-5): 220.8 hours.
- **Checks:** the window against the Weibull's closed form; the chance
  and the expected cost at it within the limit and at the next number
  up past it; the cost's window against `failures` scanned; a life some units of
  which never fail, against its bound; large ages and a tiny chance
  against the cumulative hazard's closed form; a life of infinite mean;
  both limits with one never reached; the refusals (no limit and no
  window, both, a cost limit without an unplanned cost, a limit met
  however long).
- **A mismatch found, mended in its own change:** for a life with units
  dead on arrival (`f0`) at age 0, `failures` gave a chance conditioned
  on `R(0)`, leaving them out, while its expected failures count them
  (`f0 / (1 - f0)` at once). From new the chance is now `F(t) = 1 -
  R(t)`, and a limit at or below `f0` is refused (no window meets
  it).
- **Learned:** the state's limit is a `target_*` keyword on the method
  that forecasts the window, as for the tasks of UC-79 and UC-82; the
  window it gives is the latest replacement, and the forecast over it is
  the risk to record.

### UC-86: "How many of the 60 sorties should I expect to fly?"

- **Status:** built: `Campaign.missions_completed()`, exact wherever
  `failures` is (a place at a time) and simulated otherwise.
- **Who asks, and why:** UC-77's deployment planner, whose stated next
  question it was: the chance a leg is completed says little of how
  much of it was (58 sorties of 60 is a failed leg). With UC-83's
  repairs, most sorties fly even where the leg as a whole is unlikely
  to.
- **What they know:** UC-77's campaign; with no kit, with UC-77's kit,
  or with UC-83's repairs.
- **What they want back:** for each member and leg, the expected
  number of the leg's missions that succeed, and its sum over the
  fleet.
- **How it is solved:** every mission is flown whatever has failed, so
  the expected count is the sum of each mission's chance of
  succeeding, and a mission's chance needs only the state at its start.
  Where the places are each their own affair (UC-77's line: no part in
  stock fitted at several places, and no repair that can overrun,
  UC-83), the places are independent at every mission's start, and each
  one's unit is new at one of the swaps or repairs before it (or the
  one the campaign started with) or failed, with the chances `_line`
  carries. The mission's chance is then that of a `PhasedMission` whose
  components' lives are those mixtures (`R(t) = sum_o w_o R(a_o + t) /
  R(a_o)`, the rest of the mass failed at the start), worked out
  exactly as any mission is. Otherwise each simulated campaign counts
  its missions that succeed (`play`), and the mean is taken.
- **Today:** by hand, with nothing swapped: a sortie ends needing both
  engines and a generator, and the nav unit is last needed 0.8 h
  before its end, so sortie `k` of the deployed leg, ending at `t_k = 18
  + 3 k` flying hours, succeeds with `R_e1(t_k) R_e2(t_k) [1 - (1 -
  R_g1(t_k))(1 - R_g2(t_k))] R_nav(t_k - 0.8)`, each `R` from the
  component's age. Summed over the 60 sorties: 51.987022 (A) and
  54.170866 (C); and over the three ferry flights home 2.186152 (A)
  and 2.352378 (C). The fleet's expected sorties flown are 157.42 of
  180. With UC-77's kit, simulated (20,000 campaigns, seed 628), 170.30
  (95%: 170.03 to 170.56; 200,000 campaigns give 170.61 ± 0.08);
  with UC-83's repairs, exact, 179.47 (A 59.808, B 59.784, C 59.876).
- **Checks:** the exact values against the sums above; against the
  simulation for every catalogue campaign whose places are each their
  own affair; a leg of one exponential unit flown `n` times against
  `sum_k exp(-λ T k)`; the simulated count against the simulated
  completion (all `n` flown exactly when the leg is completed); the
  routes.
- **Learned / open questions:** the expected count is linear, so it is
  exact wherever the state at each mission's start is, even where the
  chance of completing a leg (a joint event) is not: with UC-83's
  repairs it is exact though the completion is simulated. Stopping a
  member at its first failed mission (which UC-77 left open) changes
  the count to `sum_k P(first k all succeed)`, a joint chance; no use
  case asks for it yet, and it is not built. A maintenance stop inside
  one mission (an outbound flight, a stop where the crew repairs, a
  return) is a campaign of legs of one mission each, the first with
  its repairs: the campaigns guide gives the recipe, so it is not a
  feature of its own.

### UC-96: "The trip's proof test takes it out of service for 8 hours, and the relief valve is overhauled at every test whatever the test finds. How often are they down when they are needed, and how far apart can the tests be?"

- **Status:** built: `failure_finding(device, test_interval, ...,
  test_duration=0.0, renewed_at_test=False)` and
  `optimal_failure_finding_interval` with the same two keywords, used
  apart or together. The result says which it is (`test_duration`,
  `renewed_at_test`) and gives the tests' own share
  (`test_unavailability`).
- **Who asks, and why:** UC-79's RCM analyst, with two hidden failures
  whose tests are not UC-18's (done in no time, and leaving a device
  found working at its age). The trip is bypassed while it is tested, so
  testing it more often also leaves the plant without it more often. The
  valve goes to the workshop at every test, is stripped and comes back as
  new (or is swapped for an overhauled one).
- **What they know:** each device's fitted life (the trip a Weibull of
  scale 200,000 hours and shape 2, the valve one of scale 40,000 hours
  and shape 2.5); how long the trip's test takes (8 hours) and that it
  leaves the trip at its age, where the valve's leaves it new; and a
  target (a mean unavailability of 1%), or prices (a test of the trip at
  500, a demand once in 100,000 hours, 1,000,000 for one it does not
  meet).
- **What they want back:** UC-18's numbers for each, the unavailability
  whole (failed, or off line for a test) and the tests' own share of it;
  the longest interval that meets the target or, where testing takes the
  device off line too much for any to meet it, the least unavailability
  there is and its interval; and the cheapest interval, with the demands
  that come during a test counted.
- **How it is solved (exact, model time):**
  - *A test that takes time* `d`, by the convention of a tested component
    of a `RepairableRBD` (its inspection's `"duration"`): a test starts at
    every multiple of the interval `tau`; the device is off line for it
    and does not age, and one found failed is back, as new, when it is
    over. The device is then in service `s = tau - d` between tests. A
    cycle, from new to the end of the test that finds the failure, is
    `tau sum_{j>=0} R(j s)` long and the device works one life in it, so
    `U = 1 - MTTF / (tau sum R(j s))`, which is `d / tau + (s / tau)
    U0(s)`, `U0` UC-18's at the interval `s`: the tests' own share, and
    the rest, two parts that add with no digits lost.
  - *As new after every test*, whatever it found: each interval is a
    cycle of its own, so `U = (d + integral_0^s F) / tau`, the failures
    are found at `F(s) / tau`, and each has lain hidden `integral_0^s F /
    F(s)` on average. No mean life is needed, so a life of infinite mean
    has an answer too. The integral is `F`'s own, so a tiny one keeps its
    digits. For an exponential life, which does not age, it is the same
    as keeping the age.
  - *In both*, the mean unavailability is the failures found per unit
    time, times the mean time each lies hidden, plus `d / tau`.
  - *The longest interval for a target `p`:* with a test that takes time
    the unavailability is near 1 for an interval near `d` and falls
    before it rises, so a target is met on a middle stretch or not at
    all.
    - As new at each test: `d + integral_0^s F - p (s + d)` is at or
      below 0 where the target is met, and its derivative is `F(s) - p`,
      so it is least at the life's quantile at `p`. The target is met
      there or nowhere, and the longest interval is the one crossing
      past it.
    - Keeping its age: a life that ends in a narrow range of ages gives
      the unavailability several dips (a test just after most lives end
      finds the failures fresh), so the search comes down from above.
      The time the device works between two tests, `tau (1 - U(tau)) =
      MTTF / sum R(j s)`, never falls as the tests are put further
      apart, and is at most a mean life: no interval above `MTTF / (1 -
      p)` meets the target, and, below an interval `b`, none above `b (1
      - U(b)) / (1 - p)`. Nor does one whose failures wait longer for
      the next test than `MTTF p / (1 - p)` on average. Between two
      tests, the life's density over the last `u` is on average no more
      than over the whole and `1 - u / tau` of its rise there. So, with
      `V` its rise past age 0 in all (its peak, for a life with one), the
      share of failures less than `u` before a test is at most `u / tau +
      u (1 - u / tau) V`, and their mean wait at least `tau / 2 (R(0) -
      tau V / 3)`, which rises with `tau` up to `R(0) / V` and is no less
      beyond: for a target of 1%, a limit within 5% of the answer for
      most lives. Each step down is to the lowest of these, or 1% of the
      interval where that is less, and a dip between three steps is
      followed to its least.
  - *The cheapest:* with the whole unavailability: a demand during a
    test costs its consequence, so a test costs its price and
    `d` times the demand rate times the consequence. The cost has the
    unavailability's dips, near the mean life over 1, 2, 3, ..., so it is
    looked at down from long intervals, a fifth of a test a life apart,
    to where the tests alone cost more than the best found, and each dip
    seen is followed. Where no interval costs less than leaving the
    device failed (its consequences at the demand rate), the interval is
    `inf`, with the numbers of leaving it so, as an inspection or a
    replacement that never pays has it.
- **Today:** by hand, from UC-18's at the time in service between tests,
  and UC-53's over one interval from new:

  ```python
  trip = NonRepairable(surv.Weibull.from_params([200_000.0, 2.0]))
  failure_finding(trip, 4380.0).mean_unavailability                         # 0.0122050, a test in no time
  8 / 4380 + 4372 / 4380 * failure_finding(trip, 4372.0).mean_unavailability   # 0.0139872
  tested = {
      "reliability": trip.reliability,
      "repairability": "instant",
      "inspection": {"interval": 4380.0, "duration": 8.0},
  }
  RepairableRBD([("in", "trip"), ("trip", "out")], {"trip": tested}).mean_unavailability()   # 0.0139872
  valve = NonRepairable(surv.Weibull.from_params([40_000.0, 2.5]))
  failure_finding(valve, 17_520.0).mean_unavailability                      # 0.1976096, keeping its age
  failure_finding_window(valve, [17_520.0], 17_520.0, demands_reveal=False).mean_unavailability   # 0.0349716
  ```

  Tested every six months (4,380 hours) the trip is down 1.40% of the
  time, 0.18% of it for the tests. Within 1% it can be tested every 1,198
  to 2,390 hours, so the longest is 2,390 (3,581 if a test took no time);
  more often than every 1,692 hours, where the least is 0.943%, testing
  costs more protection than it gives, and no interval meets 0.9%. The
  cheapest is 4,593 hours, against 4,261 for a test in no time. The valve
  overhauled every two years (17,520 hours) is failed 3.50% of the time,
  against 19.8% tested and left at its age: with `z = (17520 /
  40000)^2.5 = 0.12697`, `U = z (1/3.5 - z/12 + z^2/51 - ...)` and the
  chance a test finds it failed is `1 - exp(-z) = 0.11924`, each failure
  hidden for 5,139 hours. Within 1% it can go 10,507 hours between
  overhauls.
- **Checks:** the closed forms of an exponential life, with a test that
  takes time and without, and of a uniform one renewed at each test; the
  diagram's exact long-run unavailability with the same test, for an
  exponential and a Weibull life; a seeded simulation of the plan where
  no diagram says it (as new at each test); the intervals against fine
  scans, for a target met on a middle stretch, one met on several, one
  met on none, and the cheapest; a duration of 0 against UC-18's numbers.
- **Learned / open questions:**
  - *The unavailability is not one valley.* For a device that keeps its
    age, a Weibull life of shape 10 has five, near its mean life over 1,
    2, 3, ..., the lowest at the longest interval where a test takes 5%
    of a mean life. So neither the longest interval for a target nor the
    cheapest can be found by following the first valley met. UC-18's own
    searches did, for a test in no time: 595 hours within 20% where 1,184
    is too (a Weibull life of scale 1,000 and shape 10), and a cheapest
    interval 29% dearer than the best (a normal life of 1,000 hours, 10
    either way). The cheapest also stopped at a ten-thousandth of a mean
    life however dear a failure, and at 20 where testing never pays. So
    every kind of test is searched the same way. The bounds above (the
    time a device works between two tests, and the least its failures
    wait for one) are what keep the search for the longest short. For the
    cheapest, a life whose ages spread by 2% of its mean or less, tested
    more than 25 times a life, may be given a dip beside the lowest,
    within 0.2% of its cost. For the longest, one whose ages spread by
    less than 0.5% of its mean has its dips closer together than the
    steps where the target is below 0.5%, and may be given an interval
    up to a tenth short of the longest, still within the target.
  - *A unit dead on arrival* (a life with `f0`) is found by the next
    test, and lies failed until then, however long a test takes: UC-18's
    sum starts at 1, not at `R(0)`, and the `F` of a device renewed at
    every test starts at `f0`. (0.21 had a test in no time find it as it
    was put in, as a diagram's simulation then did and its worked-out
    values did not: 22.0% for the 29.7% of a Weibull life of 1,000 hours,
    shape 2, 2 in 10 dead on arrival, tested every 500 hours.)
  - *Renewing at each test is not always for the better.* It lowers the
    unavailability of a device that wears out, changes nothing for an
    exponential life, and raises it for a life of early failures.
  - *Left:* renewal at each test is not UC-53's window's; a repair that
    takes longer than the test is a diagram's in the long run. A test
    that misses failures came later (UC-126).

### UC-97: "The best age to replace the pump is 493 hours. How sure is that, with only 20 failures behind it?"

- **Status:** built (`uncertainty=`, `n_draws=` and `seed=` of
  `NonRepairable.optimal_replacement_policy`,
  `Repairable.optimal_overhaul_policy` and
  `optimal_failure_finding_interval`; the spread is the result's
  `uncertainty`, an `UncertaintyResult` for each of its numbers).
- **Who asks, and why:** a maintenance engineer who has fitted a life (or
  a repairable unit's failure process) to data and been given one number.
  Twenty failures do not pin a life down, so they do not pin the best age
  down either. Before the plan is changed they want to know whether the
  data say "between 420 and 580 hours" or "somewhere between 100 hours and
  never". The same is asked of an overhaul interval and of a hidden
  failure's test interval, which often rests on three failures or fewer.
- **What they know:** the fitted model, which carries how sure it is (its
  parameters' covariance; an offset fit, its refits to resampled data; a
  Bayesian fit, its posterior), and the question they asked: the costs of
  a planned and an unplanned replacement (1 and 5), of a repair and an
  overhaul (1 and 20), or a target (a mean unavailability of 1%). These
  are given, not estimated.
- **What they want back:** the answer they have today, with, beside it, the
  range the data allow for the interval (say 90%) and for what the plan
  then costs; and the chance that the answer is "never", or that there is
  no answer at all.
- **How it is solved (the same search for each draw):** draw plausible
  models as the diagrams' `*_uncertainty` methods do
  (`repyability.rbd.uncertainty`), ask each the same question, and give
  the spread of the answers.
  - *The parameters are drawn together.* A fit's parameters are
    correlated, and an interval can depend on them in ways that cancel:
    moving one at a time, or drawing each apart, gives a wrong band (2.6
    times too wide for the compressors below).
  - *What is drawn* is the one fitted model the answer rests on: the life,
    or the failure process. A replacement takes no time in an
    age-replacement cost, nor a repair in failure finding, so
    `time_to_replace` does not enter and is not drawn.
  - *A draw that says "never"* (a shape at or below 1, say) counts, at
    infinity. The upper end of the band may then be infinite, which is
    what the data say.
  - *A draw with no answer* (a target that no test interval meets) is
    kept, as undefined, counted, and warned of: the percentiles are over
    the draws that have an interval, and the count says how many have
    none. A draw that meets the target however long it goes untested has
    an interval of infinity.
  - *A simulated search* (a process of imperfect repairs) uses the same
    simulation seed for the answer and for every draw, so that the spread
    is the parameters' as far as it can be.
- **Today:** by hand. The delta method says how far the interval moves
  when the parameters do:

  ```python
  pump = surv.Weibull.fit([261, 377, 458, 525, 585, 640, 692, 742, 791, 839,
                           888, 938, 990, 1044, 1102, 1166, 1239, 1325, 1439, 1626])   # 995.0, 2.714
  def best(scale, shape):
      life = surv.Weibull.from_params([scale, shape])
      return NonRepairable(life, planned_cost=1, unplanned_cost=5).optimal_replacement_policy().interval
  scale, shape = pump.params
  age = best(scale, shape)                                                  # 493.05
  slope = np.array([age / scale, (best(scale, shape + 0.01) - best(scale, shape - 0.01)) / 0.02])   # 0.4955, 18.48
  sd = math.sqrt(slope @ pump.covariance() @ slope)                         # 46.4
  age * math.exp(-1.645 * sd / age), age * math.exp(1.645 * sd / age)       # 422, 576
  ```

  - *The pump:* the scale is known to 86.4 hours and the shape to 0.478,
    correlated by 0.32. The age goes with the scale (0.4955 of an hour an
    hour) and hardly with the shape (18.5 hours a unit), so its standard
    deviation is the root of `42.8^2 + 8.8^2 + 2 (0.316) (42.8) (8.8)`,
    46.4 hours. The best age is 493 hours, with 90% from 422 to 576.
  - *Two compressors*, repaired at each of their 28 failures over 3,000
    hours, an overhaul costing 20 repairs: the Crow-AMSAA fit has the
    scale 437.3 and the shape 1.730, known to 117.5 and 0.231, correlated
    by 0.958. The best interval is `alpha (20 / (beta - 1))^(1 / beta)`,
    2,962 hours, whose slopes are 6.772 and -5,617. They have opposite
    signs, so the correlation takes most of the spread away: 583 hours,
    and 90% from 2,142 to 4,095. Each parameter apart would give 1,523
    hours, and 1,271 to 6,902.
  - *A trip* with three failures in 2,000,000 hours: `lambda` is 1.5e-6,
    and its logarithm is known to `1 / sqrt(3)`. For an exponential life
    the longest interval that meets a target goes as `1 / lambda`, so
    within 1% it is 13,423 hours, with 90% from `13,423 / 2.585 = 5,193`
    to `13,423 x 2.585 = 34,699`. Where each test takes the trip off line
    for 8 hours it is 12,580, and no interval meets 1% once `lambda` is
    over 6.334e-6: 0.63% of the draws have no answer.
- **Checks:** every draw against its closed form (Crow-AMSAA and Duane; an
  exponential device's target and cheapest interval), or its equation
  solved in the test (Cox-Lewis; a Weibull life's replacement age, with a
  discount and without; an exponential device off line for its tests);
  the variance of many draws against the exact variance over parameters
  drawn together, by a margin that parameters drawn apart would miss;
  every kind of fit, a posterior and a list of models, each draw against
  the function's own answer for it; a seed gives the same spread again;
  and with no uncertainty asked for, the answer as it was.
- **Learned / open questions:**
  - *The delta method is a guide.* It follows the answer along a straight
    line. As a share of the scale the pump's best age is least for a shape
    near 2.5 and rises on either side, so the shape's spread adds to the
    age more than it takes away: over many draws the 90% is 431 to 585
    hours, where the delta method has 422 to 576. Where the parameters
    are so correlated that their straight-line effects nearly cancel, what
    is left is mostly the curve: for a process of 400 failures the
    variance is 12% more than the delta method's.
  - *Drawing each parameter apart* hardly matters for the pump (432 to
    581), whose age hardly depends on the shape, and is wrong by a factor
    for the compressors. Nothing in the answer says which case it is.
  - *The choice of distribution is not drawn.* A lognormal and a gamma life
    fit these pumps about as well as the Weibull does and give 414 and 442
    hours, as far from 493 as the parameters' spread. A list of the fits
    is drawn from in place of one.
  - *A simulated interval moves with the simulation too.* The cost is flat
    near its least, so for a process of imperfect repairs fitted to 673
    failures, and simulated 1,000 times, the interval moves as much from
    seed to seed (324 to 372, eight seeds) as over the processes the data
    allow (345 to 397, twelve draws at one seed). So one seed serves every
    draw, and a wide range calls for more histories as well as more data.
  - *Time* (1,000 draws, one core of a busy machine): under a second for
    an overhaul of minimal repairs, and a minute for a simulated search of
    1,000 histories. A replacement age, with a discount or without, takes
    3 seconds for a Weibull life and 4 to 11 for a lognormal or a gamma
    one; an offset fit takes one to two minutes, most of it for its
    refits. A test interval takes under 1 to 4 seconds for an exponential
    device and 4 to 22 for a Weibull one, the longest where many draws
    have none; half a minute to four minutes for a lognormal or a gamma
    one; and a quarter of an hour to an hour for a log-logistic one, whose
    long tail is integrated again at every interval tried.
  - *The cheapest interval of UC-18's tests* (done in no time, a working
    device left at its age) is looked for up to 20 lives apart and never
    says "never", so its draws do not either: one for which testing never
    pays is given a long interval that costs more than not testing. With
    `test_duration` or `renewed_at_test` (UC-96) it says "never".
  - *Left:* what the plan loses if the truth is another draw (its regret),
    which a diagram's `optimal_replacement_intervals(robust=...)` gives;
    and the other policies, whose answers have no spread yet
    (`optimal_on_condition_interval`, `scheduled_replacement`'s limits,
    the failure limit, the repair, overhaul and replace policy).

### UC-98: "How many failures and how many planned replacements should we expect each quarter, for this pump and for all 240 of them, and how many pumps must the store hold? And what range will the whole machine's spend have?"

- **Status:** built: `NonRepairable.counts_by_window(ends, every, *,
  width=, count=, resets=, age=0.0, units=1, since_renewal=, calendar=,
  policy=, levels=, method=, mc_samples=, seed=)` gives a `WindowCounts` of
  `CountDistribution`s, for a part or, with `age` a list and `units` how
  many are at each, a fleet; and `total_cost_by_window(parts, *, budget=,
  levels=)` adds up several parts' `cost_by_window` into a
  `TotalWindowCosts` of `TotalCostDistribution`s.
- **Who asks, and why:**
  1. A planner who staffs a workshop and stocks its parts. The work comes
     as failures and as planned replacements, so the plan needs how many of
     each to expect in each window ahead, and how widely each can vary: for
     one part from its age now, with no prices, which they do not have and
     which do not matter to the question.
  2. The same planner, for the fleet: 240 pumps of 35 different ages, one
     fitted life, one policy. How many failures, how many planned
     replacements, and how many pumps in all: a failure takes one from the
     store as a planned replacement does, so the two together are what it
     must hold.
  3. The budget holder of a machine of several different parts, each with
     its own life, policy and prices, who has UC-9's range of spend for
     each and needs the machine's. Ranges do not add.
- **What they know:** the pump's fitted life (a Weibull of scale 30,000
  hours and shape 2.4), its policy (replaced at 15,000 hours of age, and at
  a failure) and the pumps' ages: 420, 840, ..., 14,700 hours, seven pumps
  of each of the first 30 and six of each of the last five. The planner's
  windows are the next eight quarters of 2,190 hours. The machine, over the
  next four:

  | Part | Life (Weibull scale, shape) | Age | Policy | A failure | A planned replacement |
  |---|---|---|---|---|---|
  | Bearing | 24,000 h, 2.2 | 7,000 h | replaced at 12,000 h of age | 6,400 | 950 |
  | Seal | 9,000 h, 1.4 | 2,500 h | run to failure | 2,150 | |
  | Coupling | 40,000 h, 3.0 | 21,000 h | run to failure | 3,800 | |
  | Belt | 6,000 h, 3.5 | 1,000 h | replaced every 4,380 h, on fixed times | 1,250 | 180 |
  | Motor | 60,000 h, 1.1 | 15,000 h | run to failure | 14,500 | |

- **What they want back:** for each window and for the whole span, the
  chance of each number of failures and of planned replacements, for one
  pump or the fleet, with the expected numbers and the percentiles of the
  failures, of the planned replacements and of the two together. For the
  machine, the distribution of its total spend in each window and over the
  span: mean, standard deviation, percentiles, the chance of exceeding a
  budget, and the expected failures and planned replacements in it.
- **How it is solved (numerical, model time):**
  - *One part.* UC-9 already works out the chance of `i` failures and `j`
    planned replacements in each window, and prices it. The counts are that
    step on its own, so there is one computation: `cost_by_window` is
    these counts, priced.
  - *A fleet.* The units are independent, so the fleet's counts are the
    sum of the units': its distribution is the convolution of theirs, over
    the pairs (failures, planned). Units of one age (and, under block
    replacement, at one point of the interval) are worked out once and
    summed by repeated squaring, and the ages' sums are then added in
    pairs. The expected numbers are the units' added up.
    - The table kept is the counts that have a chance, not every count
      from 0: at each step the counts at either end whose chance is
      together below 1e-13 are left out, and what is left out is counted
      in the precision reported.
    - A convolution by Fourier transform is off by about 1e-16 of its
      largest term in every term, so a tail below that is noise. At 1e-13
      it is still sure, and no percentile a planner asks for is near it.
    - The precision is found as one part's is: the whole sum is worked out
      again from each unit's counts on a grid twice as coarse, and the
      largest change of a probability is reported.
  - *Several parts.* The machine's spend is the sum of its parts'
    independent spends, planned work included, since UC-9's costs have it.
    Each part's spend comes in steps, so its distribution is a list of
    amounts and their chances, and the sum's is every total of one amount
    from each part, with equal totals put together. While there are at most
    some thousands of different totals the answer is exact. With prices that
    have no common step they multiply with each part, so past that, totals
    that lie close together are put at their weighted mean, and the furthest
    any amount was moved is reported. Every total then lies within that of
    the true one it stands for, so no percentile is off by more. The mean
    and the variance are the parts' added up, exact either way.
- **Today:** by hand, with made-up prices on the pump (a failure 10,000, a
  planned replacement 1) so that `cost_by_window` runs, reading its
  `probabilities`; each age's tables convolved unit by unit in numpy; and
  the machine's parts' `costs` and `cost_probabilities` combined in a
  dictionary of totals.

  One pump, 9,000 hours old:

  | Quarter | Expected failures | Expected planned | Neither |
  |---|---|---|---|
  | 1 | 0.0375 | 0 | 96.3% |
  | 2 | 0.0474 | 0 | 95.3% |
  | 3 | 0.0414 | 0.8747 | 8.4% |
  | 4 | 0.0043 | 0 | 99.6% |
  | 8 | 0.0376 | 0.0323 | 93.0% |
  | All eight | 0.2285 | 0.9111 | 0.0% |

  The fleet of 240 (10th, 50th and 90th percentiles):

  | Quarter | Failures: mean | 10%, 50%, 90% | Planned: mean | 10%, 50%, 90% | Pumps in all: mean | 10%, 50%, 90% |
  |---|---|---|---|---|---|---|
  | 1 | 6.6 | 4, 6, 10 | 29.1 | 28, 29, 30 | 35.7 | 33, 36, 39 |
  | 2 | 6.5 | 3, 6, 10 | 32.2 | 30, 32, 34 | 38.8 | 35, 39, 42 |
  | 4 | 6.3 | 3, 6, 10 | 36.0 | 33, 36, 39 | 42.3 | 38, 42, 46 |
  | 8 | 6.6 | 3, 6, 10 | 30.0 | 26, 30, 34 | 36.6 | 32, 37, 41 |
  | All eight | 51.4 | 43, 51, 60 | 245.6 | 239, 246, 252 | 296.9 | 292, 297, 302 |

  The machine:

  | Quarter | Mean | Standard deviation | 10%, 50%, 90% | The parts' 90% added | More than 10,000 |
  |---|---|---|---|---|---|
  | 1 | 1,638 | 3,329 | 0, 0, 5,050 | 3,400 | 3.8% |
  | 2 | 2,089 | 3,447 | 180, 180, 6,580 | 3,580 | 3.9% |
  | 3 | 2,409 | 3,203 | 950, 950, 4,750 | 4,350 | 3.7% |
  | 4 | 1,854 | 3,203 | 180, 180, 3,980 | 3,580 | 3.7% |
  | The year | 7,989 | 6,336 | 2,560, 5,960, 17,960 | 30,610 | 24.3% |

- **Checks:** closed forms (an exponential life run to failure and under
  block replacement: independent Poisson failures in every window from any
  age; under age replacement, the joint chances from the gaps between the
  Poisson failures); plain simulations written in the tests, for a Weibull
  life under each policy, a fleet of mixed ages and a sum over parts; a
  fleet against its units convolved one by one; the sum over parts against
  every combination enumerated in fractions, and a cut one against the uncut;
  `cost_by_window` against these counts; units of time.
- **As built:**

  ```python
  pump = NonRepairable(surv.Weibull.from_params([30_000.0, 2.4]))
  fleet = pump.counts_by_window(
      width=2190.0, count=8, every=15_000.0, resets=True,
      age=[420.0 * k for k in range(1, 36)], units=[7] * 30 + [6] * 5,
  )
  fleet.replacement_percentiles[0].tolist()        # [33, 36, 39]
  fleet.total.replacement_percentiles.tolist()     # [292, 297, 302]
  year = total_cost_by_window(parts, budget=10_000.0)   # each part's cost_by_window
  year.total.percentiles.tolist()                  # [2560.0, 5960.0, 17960.0]
  round(year.total.probability_above_budget, 3)    # 0.243
  ```

  Every figure in the tables above is theirs, to the digits shown
  (`test_maintenance_window_counts.py`). The fleet takes about a second and
  its `precision` is 2e-9; the machine's year has 1,870 different totals,
  so none is moved.
- **Learned / open questions:**
  - *One computation, one set of faults.* `cost_by_window` prices these
    counts, so what the checks found in the counts was in the costs too,
    and is corrected for both:
    - A planned replacement on a window's edge is the next window's. The
      two times are sums and multiples of their own, and in a unit in
      which they round apart it was counted in the window before, or the
      ones after it were not counted (a part of scale 5 replaced every
      0.7, windows ending at 2.1, 4.9, 7 and 10.5: 0.88 planned
      replacements in the last, where there are 4.98, as in sevens). The
      times are now the plan's own, whole intervals from the first, and an
      edge that only rounding tells from one of them is at it
      (`_window_cost.Due`). So is a failure of a life that is always the
      same: windows that end as the third and the seventh fail have 2 and 4
      of them, where they had 2.8 and 5.0.
    - On dates it can be the window's that ends there: a month whose last
      run stops as a replacement falls due has it done then, in the month.
      Each edge says whether the part's clock had stood there
      (`_Plan.stood`), and the new part has run exactly nothing by it. A
      moment is not nothing: 3 in 100 of a gamma life of shape 0.2 and mean
      500 h fail within a fifth of a second.
    - With thousands of the policy's intervals in the span, a failure can
      come after any of thousands of planned replacements, and a tail left
      out for each added up: to a `precision` of 0.04 where it was seen,
      and, for a part due at once, to 0.4 failures of 34.6 with a
      `precision` of 1e-6. Past 30 intervals the tails are now followed
      over every order there can be, on a grid of the interval's own.
  - *What the time goes with:* the failures there can be, not the planned
    replacements (20,000 of them take 0.1 s), and for a fleet the number of
    different ages times the windows, some 5 ms each: 1,000 units of 100
    ages over 60 months take half a minute, 1,000 units of four ages two
    seconds.
  - *Percentiles add up to nothing.* Not the failures' and the planned
    replacements' to the pumps' (10 and 30, against 39 in the first
    quarter), nor the quarters' to the span's, nor the parts' to the
    machine's, which can be far below their sum (17,960 against 30,610 over
    the year) or above it (5,050 against 3,400 in the first quarter, when
    each part is unlikely to fail, and one of the five failing is not so
    unlikely).
  - *The cut is needed unless the prices have a large step in common.* A
    dozen parts priced in hundreds have 1,649 likely totals over a year,
    and none is moved. Priced to the cent they have 60,000 or more. Up to
    50,000 are kept, those past that put together in cells a share of the
    amount wide: in cells all as wide, a low percentile was 0.5% off, as the
    cells span every total there is any chance of. A percentile that may be
    0.1% off is warned of.
  - *A sum takes every pair of amounts.* Two parts of dozens of failures
    each at awkward prices have thousands of amounts of their own, and
    their 25 million pairs took 2 GB: the second's are cut first, so that a
    sum is 5 million pairs at most, 0.4 GB and a second or two.
  - *A simulated part* gives shares of its simulations, not chances, so a
    total with one in it says `"simulated"`, has no `precision`, and has
    the standard error of its mean from the simulated parts', taken as
    independent (each its own seed).
  - *A calendar policy's* planned replacements are counted together,
    whatever their kind, with the expected number of each kind beside
    them: the joint chances by kind are `cost_by_window`'s `outcomes()`.
  - *Left:* counts are added up over units of one life on one policy;
    those of a machine's different parts, or of a fleet on two policies,
    are not (their costs are).

### UC-125: "The trip's test is a partial one: it sees 9 failures in 10, and takes the trip off line for a day. What do the tests at 6, 12 and 24 months find now, how long can the trip not act, and what does the plan cost?"

- **Status:** built: `failure_finding_window(..., coverage=1.0,
  test_duration=0.0)`; the result repeats both and gives the tests' own
  share of the unavailability (`test_unavailability`).
- **Who asks, and why:** UC-53's engineer. The proof test on the drawing
  is not the one that is done: it strokes the valve part way, and the
  trip is bypassed for the day. On dates UC-89 of the schedule README
  answers it; this engineer has the tests at times on the device's own
  clock, and no calendar.
- **What they know:** UC-53's trip (0.1 failures a year, a demand once in
  2 years that shows a failure, $200 a test, $1,500 a repair, $50,000 a
  demand not met), the share of its failures the test can see, and how
  long it takes.
- **The answer, by hand:** the trip is failed in one of two ways, seen or
  not. Between tests, with `k = 0.6`, the chance it is failed goes from
  `U0` to `U(s) = 1/6 + (U0 - 1/6) exp(-k s)`; the part a test can see
  starts at 0 after each test and is `S = 0.9 (U(s) - exp(-0.5 s) U0)`
  (what failed since, less what a demand has shown), and the test leaves
  `U0 = U(s) - S`. In service for 0.5 years, then 0.49726 (the first test
  took a day of it), 0.99726 and 0.99726 years:

  | Up to | in service | failed before it | found | left failed |
  |---|---|---|---|---|
  | test 1 | 0.5 | 0.043197 | 0.038877 | 0.004320 |
  | test 2 | 0.49726 | 0.046199 | 0.038547 | 0.007652 |
  | test 3 | 0.99726 | 0.079254 | 0.067146 | 0.012108 |
  | the end | 0.99726 | 0.081704 | | |

  The time failed is each stretch's `s/6 + (U0 - 1/6) (1 - exp(-k s)) /
  k`: 0.011338 + 0.013078 + 0.046873 + 0.050218 = **0.121507 years**,
  and three days under test bring the time it cannot act to 0.129721
  years: a mean unavailability of **0.0432**, where a perfect test in no
  time gave 0.0351. Demands that find it so: 0.5 x 0.129721 = 0.064860.
  Cost: 3 tests $600; repairs $1,500 x (0.144571 found + 0.5 x 0.121507
  shown) = $307.99; consequences $50,000 x 0.064860 = $3,243.02:
  **$4,151.00** (against $3,555.15).
- **Today:** the same numbers come from `task_value` with
  `Finds(coverage=, duration=)` on dates that fall at those times, which
  the engineer has to make up.
- **How it is solved:** UC-89's dated model already takes both, in model
  time: the devices in the state no test sees are followed as a second
  kind of failure, and the times are laid on the clock the device ages
  by, which stops while it is off line. What was the calendar's
  (`_value._OffLine`) is moved beside the model
  (`_finding_window._Tested`), and both the calendar and this function
  read it: one model, one conversion between the clocks.
- **Decisions (defaults):**
  - *A demand during a test* costs the consequence, as the device cannot
    act, and shows nothing: the device may be working, and is being
    looked at. So it is in `demands_on_failed`, as UC-96 has it, and
    discounted as it comes.
  - *A failure found* is found at the test's start and is repaired, as
    new, when the test is over; its price falls at the start (the rule
    of a tested component of a diagram).
  - *A test in another's time* is refused: "Tests closer than a test's
    duration". A test that runs past the window counts in it as far as it
    goes.
- **Checks** (`test_failure_finding_that_misses.py`): the numbers above;
  a device of one and of three exponential stages (so that it wears out),
  4 cases of coverage and duration, with demands that show failures and
  without, its tests at uneven times, one at the start and one running
  past the end, against the device followed from state to state by a
  chain that has nothing of the package's in it: what is found, the time
  failed, the time under test, the cost, and the chance it cannot act at
  ten times; the money's discounting by hand; the calendar's own numbers
  for the same tests; even tests against UC-96's long run. Sixty random
  windows of an exponential device agree with the closed form to 2 parts
  in 10^12.
- **Learned / left:** a device that every test leaves as new
  (`renewed_at_test`) is the long run's alone.

### UC-126: "The trip is called on every five years or so, and that is when we learn of a failure its yearly partial test cannot see. How often is it failed, in the long run? Would testing twice as often help, or a better test?"

- **Status:** built: `failure_finding(..., coverage=1.0,
  demands_reveal=False)` and `optimal_failure_finding_interval` with the
  same two keywords. The result repeats both and gives the failures the
  demands show (`failures_shown_rate`) beside those the tests find.
- **Who asks, and why:** UC-79's RCM analyst, choosing between a partial
  test and a full one, and an interval for each. UC-18 and UC-96 take
  only a test that sees every failure, and take a failure to wait for the
  next test even when a demand has already shown it.
- **What they know:** the trip's life (here 1 failure in 20 years, at
  random), the demands (1 in 5 years), the share of failures the test can
  see (0.9); and prices ($400 a test, $250,000 for a demand not met) or a
  target.
- **What they want back:** UC-18's numbers; the best interval for each
  test; and what the failures the test cannot see cost, whatever the
  interval, so that they know when to stop testing more often.
- **The answer, by hand:** the two-state chain between tests, `k = 0.25`.
  With `s = 1` between tests, a test finds the share `rho = 0.9 a / (0.1 +
  0.9 a) = 0.620` of the failures there when it starts, `a = 1 -
  exp(-0.2)`: the kind it cannot see builds up over the tests, so that by
  then it is nearly 4 in 10 of them. From `U0 = (1 - rho) U(s)` and
  `U(s) = 0.2 + (U0 - 0.2) exp(-0.25)`: `U(s) = 0.06284`, `U0 =
  0.02388`, and the mean over the year is **0.0442**. A test that sees
  everything gives 0.0230. However often it is tested, 1 failure in 10
  waits 5 years: 0.5 in every 20.5 years, or **0.0244**. So with this test
  the trip is failed at least 2.4% of the time, twice as often tested or
  not. At the prices the cheapest interval is **0.644 years** at $2,496 a
  year for the partial test, and 0.594 years at $1,380 for the full one:
  the test, not the interval, is what is worth changing.
- **Today:** `failure_finding` refuses nothing here, as it does not know:
  a full test's 0.0246 at one year, with a failure left for the next test
  whatever the demands do. `failure_finding_window` over a long window
  gives 0.0442 a year at a time, but no best interval.
- **How it is solved:** the pattern repeats from test to test, so the
  chance of being failed satisfies one linear equation over one interval
  between tests. For an exponential life it is the chain above, in closed
  form. For any other it is a convolution round the interval, so on a
  grid a Fourier transform solves it, one wave at a time, with no table
  or matrix; grids twice as fine until Richardson's value settles
  (`_finding_cycle.py`, whose notes have the equation).
  - *The longest interval for a target:* the search of UC-96, on the one
    fact it rests on: the time worked between two tests never falls as
    they are put further apart. It holds here too. Lay the lives and the
    waits for a demand end to end: an interval takes the device on along
    them by its length, and a test that finds it in a wait takes it to
    the end of that. The further of two devices stays the further, so
    the one tested at longer intervals has started at least as many
    lives after any number of tests.
  - *What no interval can beat* is the unseen share's alone, `(1 - c) /
    (d m + 1 - c)` with `d` the demand rate and `m` the mean life. A
    target at or below it is refused with that number.
  - *Never testing* now has a finite cost: a failure lasts until a
    demand, so the device is failed `1 / (1 + d m)` of the time, and an
    interval of `inf` says so.
- **Decisions (defaults):**
  - *Only a test finds a failure by default* (`demands_reveal=False`),
    unlike `failure_finding_window`, so that no answer of UC-18's or
    UC-96's changes.
  - *A coverage below 1 needs something to find the rest*, or the device
    is failed for good in the long run. It is refused without
    `demands_reveal=True`, naming that and the other way there is: a full
    test every so often, which a tested component of a `RepairableRBD`
    has.
  - *As new at each test* with demands that show failures is refused:
    each interval is then the same, so `failure_finding_window` over one
    is the answer.
  - *A unit dead on arrival* (a life with `f0`), put in at a test or when a
    demand showed the last failure, lies failed until the next of either,
    as UC-96 has it. The chance `P` that a life has ended then falls at
    each test by `R(0)`, not by 1, and nothing else changes.
- **Checks** (`test_failure_finding_that_misses.py`): the closed form
  for an exponential device, with a test that takes a day; devices of
  one, three and six stages against their chain's own long run, at
  intervals from a seventh of a life to four, demands from rare to nine
  a life, with a test's time and without, up to half of them dead on
  arrival, to 1 in 10^6; a Weibull device's long run against its
  window's 40th to 80th test; the cheapest interval against a plain
  search of the closed form; the longest against 60 longer ones, for a
  life with many dips too; the time worked between tests at random pairs
  of intervals; the least unavailability and its refusal; each draw of
  an uncertain life its own answer.
- **Learned / open questions:**
  - *The failures a test cannot see pile up.* They are 1 in 10 of those
    that happen and nearly 4 in 10 of those there at a test, since every
    test clears the others.
  - *The equation needs no matrix.* It was first solved as a linear
    system over the grid, whose work grows with the cube of the points;
    round the interval it is a convolution, and the two agree to the
    last digit. That made a grid of 65,000 steps cheap enough for a life
    of infinite density at 0 (a Weibull shape below 1), which converges
    more slowly.
  - *What takes time* is a very wide life (a Weibull shape of 0.5)
    demanded 50 times a life with a target: half a minute, as the search
    tries hundreds of intervals, each followed over thousands of tests.

### UC-130: "The maker's sheet says 99% available. Our own report says 70%. Who is right, and what would we have to change to get there?"

- **Status:** built: `RepairableRBD.availability_kinds()`. The result has
  the `system`'s and each of its `nodes`' three availabilities, each with
  its unavailability, mean up time and mean down time, and the kinds'
  `definitions` with their sources.
- **Who asks, and why:** a fleet's maintenance manager, holding a maker to
  a contract, and the reliability engineer who has to say which
  availability the contract means. The three differ only in the downtime
  they count, and each has a name: *inherent* (repairs alone), *achieved*
  (repairs and planned work) and *operational* (with what the work waits
  for).
- **What they know:** the plan as it is: each component's life, its repairs
  and what they wait for (UC-131), its planned work, the crews.
- **What they want back:** the three side by side, for the system and for
  each component, so that they see where the difference comes from: the
  work, the plan or the waiting.
- **The answer, by hand:** a published case (the US Department of Defense's
  primer DoD 3235.1-H, 3rd edition, March 1982, Case Study 4-2, pages 4-10
  and 4-11). In 5,000 hours of operation a vehicle that fails every 50
  hours has 100 failures: 50 hours of repair at half an hour each, and
  2,000 of waiting at 20. Ten hours of planned work in every 1,000 hours of
  operation make 50 more. So the inherent availability is 5000 / 5050 =
  **0.990**, the achieved 5000 / 5100 = **0.980** and the operational 5000 /
  7100 = **0.704**: the maker and the plant are both right, and 2,000 of
  the 2,100 hours down are the waiting. As a component: an exponential life
  of 50 hours, `"repairability"` fixed at 0.5 and `"repair_delay"` at 20,
  replaced at age `50 ln 21` in 10 hours, which 1 unit in 21 reaches, so
  that a unit's mean time in service is 50 * 20 / 21 and planned work comes
  once in 1,000 hours of operation.
- **Today:** three diagrams built by hand, one for each kind, and their
  long-run values set side by side; with no input for the delay, which had
  to be worked into the repair time first.
- **How it is solved:** each kind is the long run of a diagram, by the
  methods that already work it out: the diagram as it is (operational), and
  built again with what the kind leaves out taking no time. For *achieved*
  every wait goes: the components' `"repair_delay"`, the limits on the
  crews, and the tests of hidden failures (a failure found as it happens
  waits for no test). For *inherent* the planned tasks and the shutdowns
  are then also given no time. A system's three follow from its structure
  over its components' of the same kind, nested diagrams in turn. So
  nothing is worked out in a new way: `mean_availability`,
  `mean_unavailability`, `mean_up_time` and `mean_down_time` for the
  system, and each component's long-run unavailability over its outages per
  unit time.
- **Decisions (defaults):**
  - *The definitions are the primer's and MIL-HDBK-338B's* (section
    10.4), as every tool's results page has them. The guide says where the
    handbook's section 5.7.1, ISO 14224 and IEC 60050-192 differ.
  - *Planned work is done in the inherent kind too, in no time*: its
    failures are then those of the plan as it runs, and only the time
    counted changes from one kind to the next. With no planned work at all
    the failures would be others: `maintenance_effect` answers that.
  - *A hidden failure's wait for its test is waiting*, so it is in the
    operational kind alone.
  - *The long run only.* The names are the names of long-run ratios. Over a
    window the same three come from `mission_availability` on the diagrams
    the kinds stand for.
  - *Refused with the long run*, and for a component whose tests take time
    of their own: it would be off line for tests that, in the achieved
    kind, find nothing.
  - *Planned work's own delay* has no input of its own: a planned task's
    parts and people are there when it starts, or the time lost is in its
    `"duration"`.
- **Checks** (`test_availability_kinds.py`, and
  `tests/accuracy/availability_kinds.py`): the primer's case; a Weibull
  unit's cycle by quadrature; series and parallel systems by their
  products; two units and one crew by their birth and death chain; hidden
  failures by their closed form; units that wait, are replaced on dates and
  are tested against three chains, one a kind, with every value of every
  component; every diagram of the catalogue: the operational kind is
  `mean_availability` to the last digit, no kind is above the one before
  it, and `analysis_routes` says what the method does.
- **Learned / open questions:**
  - *Two handbooks, and one of them twice.* MIL-HDBK-338B's section 5.7.1
    calls "achieved" what its section 10.4 calls operational. A name alone
    does not say what is counted, so each result carries its definition.
  - *Ready time.* The primer and the handbook count the time an item stands
    ready but unused as time up in the operational kind. A diagram has no
    such time; a component used part of the time has a `"duty"`.
  - *What was read, and what was not.* The definitions and the worked case
    were checked against the primer's and the handbook's own text. ISO
    14224:2016 (Annex C) and IEC 60050-192 were not read: of the first there
    was only the chapter of J. T. Selvik and E. P. Ford that the guide cites,
    which uses the standard's terms but names no clause for its formulas, and
    of the second a search that quoted its entries (192-08-02 in part, of
    192-08-03 the term alone). So nothing rests on either: the
    `definitions` cite the handbook and the primer alone, and whoever has the
    two standards should hold what the guide says of them against their text.

### UC-131: "When a pump fails, nothing happens for two days: the fitter has to come over from the mainland. How do I put that in, without calling it repair time?"

- **Status:** built: a component's `"repair_delay"` beside its
  `"repairability"`, and `UnitPlan(repair_delay=)`: a fixed time or a model
  of a time.
- **Who asks, and why:** the plant's planner, whose records keep the time a
  job waited apart from the time spent on it. The two are cut down in
  different ways (a spare in the store, a fitter on site; a better tool, a
  simpler part), so they must stay apart in the plan too.
- **What they know:** the pump's life (here 2,000 hours on average, at
  random), the hours of work a repair takes (a lognormal of mean 8.37), and
  what it waits for: always 48 hours; or a part that is in the store 4
  times in 5 and takes three days to come otherwise.
- **What they want back:** every answer the diagram gives, with the pump
  down for the delay and then for the repair; and what a shorter delay is
  worth against a shorter repair.
- **The answer, by hand:** the pump is down 48 + 8.37 = 56.37 hours a
  failure, so its availability is 2000 / 2056.37 = **0.9726**; with the
  part, 0.2 * 72 + 8.37 = 22.77 hours, and **0.9887**.
- **Today:** the delay worked into the repair time by hand: an offset for a
  fixed one (`gamma=`), and nothing for any other, since the sum of two
  times is no distribution surpyval has. And with a limited crew the repair
  time holds the crew while it waits: three pumps of which two must run,
  each failing every 200 hours, waiting 24 hours and repaired in 8 by one
  crew (all at random), would be up **0.906** of the time if the crew
  waited too, and are up **0.945** as it does not (by the chain of how many
  wait and how many ask for the crew, 10 states).
- **How it is solved:** the delay and the repair are one time down, a model
  of their sum (`_repair_delay.DelayedRepair`) that every exact and
  numerical method takes as it takes any repair time.
  - *Its functions.* Each of the two is taken as shares of fixed times and
    of a time with a density. A fixed time only shifts the other, and two
    exponential times have a closed form; any other two are added by
    quadrature (`_two_times`). No share is worked out as one less another,
    so a small chance keeps its digits on both sides.
  - *Its draws.* A simulation draws the delay and the repair from streams
    of their own, so that a delay changes no other draw.
  - *With limited crews* the job falls due, and asks for its crew, once the
    delay is over, by the event a job that waited for its spare already
    had. The crews' chain has no place for it, so such a diagram is
    simulated.
  - *Down at the start*, just failed or as it did not start, the component
    has its whole delay ahead of it and holds no crew yet, so more may be
    down than there are crews: each asks for one as its delay ends.
- **Decisions (defaults):**
  - *An input of the component's*, not of the crew's: it is what this
    component's repairs wait for, whoever does them.
  - *Repairs alone wait.* A planned task is planned, so what it needs is
    there; time it does lose is part of its `"duration"`.
  - *The spare first, then the delay, then the crew*, for a component with
    a shelf of spares too.
  - *Refused:* down for a while at the start before a limited crew, which
    does not say whether it waits, asks or is being mended; a delay that may
    never end or that is a probability; and one with no density that is not
    a fixed time (a non-parametric estimate).
- **Checks** (`test_repair_delay.py`, and
  `tests/accuracy/availability_kinds.py`): the sum's distribution against
  closed forms (two exponentials to 1 in 10^9, two gammas, shares with no
  delay), and of any other shapes against an integral over the delay; a
  fixed delay against a repair with surpyval's own offset, under each kind
  of maintenance; delays in stages against chains with states more, over
  time and in the long run; one crew against the 10-state chain; and that a
  delay changes no other draw.
- **Learned / open questions:**
  - *A repair that is a mixture of fixed times* could not be simulated
    before; it now can.
  - *The chain of the crews* could take exponential delays, a state more
    for each component. No one has asked for it yet.

### UC-132: "We are two years into the plan. What is it worth now, and what did each thing that happened do to it?"

- **Status:** built: `RepairableRBD.value_now(history, now, horizon, ...)`
  (and `UnitPlan.value_now`), given the history as a list of `PlanEvent`s.
- **Who asks, and why:** the asset manager who signed the plan off at a net
  present value, and is asked every month where it stands. `plan_vs_actual`
  says how the money differs from the plan's, by category. This is the
  other half: the plan's value today as one number, and the list of what
  moved it there, one line an event, in the order it happened.
- **What they know:** the plan (the diagram, its prices, its horizon); what
  has happened since it started, from the work orders: each failure, when it
  was back in service, each planned replacement done, moved or skipped, what
  was paid where that was not the plan's price, and an age read off a meter;
  and the date, on the plan's clock.
- **What they want back:** what has been spent and earned so far, and what
  the rest is expected to be worth from the components as they are now; and
  each event's effect on the total, so that the effects add up to the whole
  change since the plan, with the time in which nothing happened a line of
  its own.
- **The answer, by hand:** a pump bought for 2,000 fails at random, once in
  1,000 hours, and is mended in no time for 500. Over 5,000 hours the plan is
  worth -2000 - 5 * 500 = **-4,500**. It has failed once by now, at 800
  hours, and that repair cost 620. At 2,000 hours:

  | From | To | What happened | Effect | Value then |
  |---|---|---|---|---|
  | 0 | 800 | nothing: 0.8 failures not had | +400 | -4,100 |
  | 800 | | it failed; 620 paid | -620 | -4,720 |
  | 800 | 2,000 | nothing: 1.2 failures not had | +600 | **-4,120** |

  2,620 is spent and the 3,000 hours left are expected to cost 1,500. Time
  in which nothing fails is good news, as every hour of the plan allowed for
  some of a failure; a failure is bad news by what it costs. (This pump does
  not age. One that wears out is worth more once it has failed and is as new,
  and less with every hour on it, and both are in the effects.)
- **Today:** `expected_npv` once for the plan and once from the state now
  (`state=`), the state worked out from the history by hand; the money spent
  added up and discounted by hand; and two more valuations by hand for every
  event.
- **How it is solved:** the value at a time is what has been spent and
  earned by then, plus `expected_npv` over the time left from the components'
  states then, on the plan's clock. Each event is valued just before it (the
  state time alone has brought) and just after (the state it leaves), and
  each effect is the difference of two values one after the other, so they
  add up to the whole change whatever happened. The money so far is priced as
  `plan_vs_actual` prices a log. Nothing is stored: the same history gives
  the same answer whenever it is asked, and an event that is reported late
  goes in its place by its time.
- **Decisions (defaults):**
  - *Six things can happen to a component:* it `"failed"`, it was
    `"restored"` (its repair, or its planned work, is over), it was
    `"replaced"` as planned, that replacement was `"rescheduled"` or
    `"skipped"`, or its age was read (`"aged"`). Money paid for nothing of
    these is `"paid"`.
  - *A price not given is the plan's*: a failure's repair and replacement
    costs, a planned replacement's cost, each grown as the plan has it. A
    price given is the money of its day.
  - *A planned replacement that is overdue is taken as done now.* So
    doing it when it is due has no effect on the value, doing it late has the
    effect of the delay (in the line of the time that passed), and leaving it
    out has an effect only once it is recorded as skipped.
  - *Work that has taken longer than the plan has it ever take* (a repair
    planned at 10 hours, still going on after 14) *is taken as over now.*
  - *Refused, with why:* components whose state such a history does not give
    (hidden failures, standby groups, nested diagrams, Markov components,
    imperfect repair, measured levels, common-cause groups, repair crews to
    wait for), and replacements at shutdowns, on condition or at the times of
    a plan. `plan_vs_actual` takes a state given for some of them.
- **Checks** (`test_value_now.py`, and `tests/accuracy/value_now.py`): this
  pump, and one whose repairs take time, by their closed forms; drawn systems
  whose value at every line is a chain's from the state then; the money so
  far against `plan_vs_actual`'s; and that at every moment the two kinds of
  line balance: the value gained in an hour in which nothing fails is the
  chance of a failure in it times what a failure would lose.
- **Learned / open questions:**
  - *Two valuations an event.* A year of a plant's work orders is some
    hundreds, each as long as one `expected_npv`.
  - *A date at the plan's very end* (monthly replacements over a year) is
    outside the plan, but reckoned from a day in between it is another number
    by its last digits, and could come to just before the end: one
    replacement too many in the rest, here and in `plan_vs_actual`. The rest
    now has it on the side of the end that the plan has it on.

### UC-133: "The pump's planned replacement is due in 200 hours. Do it now, do it then, put it off, or leave it out: what is each worth?"

- **Status:** built: `RepairableRBD.next_actions(history, now, horizon,
  defer_by=, ...)` (and `UnitPlan.next_actions`); on a component's state,
  `NodeState(due_in=)`: when its next planned replacement is due, where that
  is not when its policy has it.
- **Who asks, and why:** the planner, each week, about the work that comes
  next. `compare_replacement_options` answers it for a part alone, mended in
  no time, to the following planned replacement. A component of a plant is
  repaired in a time that costs money, may be backed up by another, and is
  valued to the plan's horizon.
- **What they know:** what UC-132 takes, and by how long the work could be
  put off.
- **What they want back:** for each component with a planned replacement
  ahead, the plan's value if it is done now, when it is due, later, or not at
  all, and what each is worth against doing it when due.
- **The answer, by hand:** a part lasts anything from 0 to 1,000 hours, each
  as likely; it is 600 hours old and is to be replaced at 800 for 100. A
  failure costs 1,000, and there are 400 hours left to value. A new part
  fails `exp(t / 1000) - 1` times on average in its first `t` hours (up to
  1,000), so from now, failing at a rate of 1 / 400 an hour while it lasts:

  | The replacement | Expected cost of the 400 hours | Worth |
  |---|---|---|
  | now | 100 + 1000 (e^0.4 - 1) = 591.82 | **+244.93** |
  | when due, in 200 hours | 2500 (e^0.4 - e^0.2) + (1/2) (100 + 1000 (e^0.2 - 1)) = 836.76 | 0 |
  | 100 hours late | 2500 (e^0.4 - e^0.1) + (1/4) (100 + 1000 (e^0.1 - 1)) = 1,017.93 | **-181.17** |
  | not at all | 2500 (e^0.4 - 1) = 1,229.56 | **-392.81** |

- **Today:** the diagram valued from a state in which the part is new (for
  "now"); nothing for the other two, as a state had no place for a
  replacement moved.
- **How it is solved:** each choice is an event of UC-132 that has not
  happened yet: its worth is the effect it would have if it were recorded
  now, so what this says beforehand and what `value_now` says afterwards
  agree. A replacement moved is a component's state with `due_in`, which
  every method that takes a state takes: under age replacement the first
  unit's replacement is due then; on a calendar the dates before it are left
  out and those after it stay.
- **Decisions (defaults):**
  - *Moved once.* After it the policy goes on: an age from each new unit, a
    calendar's dates where they were. So a date moved to before the
    calendar's next one is two times in `due_in`: it, and the one that would
    have come after the date it was moved from.
  - *Due now and still to be done is a state*, apart from one just done: on a
    calendar `since_scheduled` is the whole interval (0: just done), and one
    moved to now has `due_in=0`. It is done at 0, where the component is up
    then. So a plan reviewed on the day of a replacement
    (`plan_vs_actual`) still has it to come, or, where its log has an outage
    that starts that day, has it in the rest all the same: what falls at a
    window's end is the next window's.
  - *Left out* means the next one after it is done: a calendar's next date,
    or for an age another interval on (as `skip_next_replacement` has it).
  - *One component at a time*, the others as planned.
  - *Each at the plan's price.* A price for doing it at a given time is
    added by hand: it comes off the worth.
- **Checks** (`test_next_actions.py`, `test_moved_replacement.py`,
  `test_due_now.py`, and `tests/accuracy/value_now.py`): the part above; a
  calendar's choices against `compare_replacement_options`, and leaving one
  out, the next at another interval on, against `skip_next_replacement`;
  `due_in` in the exact methods against closed forms, the diagram given every
  date and the simulation; what is due now against a moment before; and each
  choice's worth against `value_now` with that event recorded.
- **Learned / open questions:**
  - *Which set of moves is best for the whole plant* (work done together in
    one stop) is a search over these, and no one has asked for it here.

### UC-140: "A pump takes three months to come, or three days if we pay for it. How often will we pay, what does that cost a year, and how many should we still hold?"

- **Status:** built: `spares_stock(emergency_time=, emergency_cost=)`
  (`SparesStock.emergency_probability`, `emergency_rate`,
  `emergency_cost_rate`; exact, or simulated with the shelf in the runs),
  and a part's `"emergency_time"`, `"emergency_cost"`,
  `"depot_emergency_time"` and `"depot_emergency_cost"` in `spares_front`
  and `spares_allocation` (`rbd/_supply.py`, numerical, an
  approximation).
- **Who asks, and why:** a site's storekeeper, whose supplier can send a
  part by air; and UC-74's planner, whose bases can be sent one from the
  depot by a faster way, or from outside.
- **What they know:** at the site, four pumps, each failing every 8,000 h,
  2,160 h for a spare to come, 72 h and 6,500 for an emergency one, and
  2,400 a year to hold a spare. Over the bases, UC-74's fleet, with 24 h
  and 5,000 for a pump from outside (or 10 h and 800 from the depot).
- **What they want back:** the chance that an order is an emergency, how
  many to expect a year and their cost, at each stock.
- **How it is solved:** a demand takes the first spare free, on the shelf
  or on order; if that is later than `E` from now it places an emergency
  order instead of an ordinary one. *One site:* an ordinary order is
  "late" for `L - E` and then "soon" for `E`, an emergency soon only.
  With `i` late (at most the stock `S`) and `j` soon, and a demand rate
  `r a_k` at `k = i + j` on order (`a_k` the share of the units not
  waiting), the chance of the state is in proportion to
  `(R (L - E))^i / i!  (R E)^j / j!  a_0 a_1 ... a_(k-1)`,
  whatever the times' distributions, and an order is an emergency in the
  states with `i = S` (Moinzadeh and Schmidt 1991, for a finite source).
  *Bases and a depot:* Özkan, van Houtum and Serin (2015): each base an
  Erlang loss system, the depot a birth and death process, and the wait
  at the depot the one at which they agree.
- **Today:** by hand, before it was built:
  - *One site* (4 pumps):

    | Held | Fill rate | An emergency | A year | Cost a year | With holding |
    |---|---|---|---|---|---|
    | 0 | 0 | 1 | 4.3409 | 28,216 | 28,216 |
    | 1 | 0.47417 | 0.50852 | 2.2170 | 14,411 | 16,811 |
    | 2 | 0.77654 | 0.20900 | 0.9136 | 5,939 | 10,739 |
    | 3 | 0.92517 | 0.06768 | 0.2962 | 1,926 | 9,126 |

    Four cost 10,094: hold three.
  - *Two at the depot, two at the north and one at the south* (pumps
    alone, emergencies from outside): an order waits 184.463 h at the
    depot, which owes 0.880983; the bases' fill rates are 0.761688 and
    0.563159; 0.034317 and 0.041937 pumps are waited for; and 27.83
    emergency orders a year. With the depot sending some too, 206.882 h,
    0.740568 and 0.543931.
- **Checks:** *one site:* the chain of every order's own stage, solved
  (each time in 1 to 4 exponential stages: the same values whatever the
  number, to 1e-9); fixed times played out unit by unit, 40 runs of a
  million demands (every value within 1.2 standard errors; a first look,
  10 runs of 200,000, had one 2.5 off, and the longer one, on seeds of
  its own, settled it); Erlang's loss formula with an emergency order
  that takes no time, when no unit is ever down; the shelf in the runs. *Bases:* the paper's own 64 symmetric cases, all 192
  numbers to the four places printed; its equations by plain
  substitution, with bases that repair some themselves; Erlang's formula
  where no depot is used; the split of each count against every split
  (420 counts of 60 drawn parts).
- **Learned / open questions:**
  - The rule that waits for an ordinary order due sooner than the
    emergency would be is the cheaper one, and no harder than "empty,
    so send for one": only the states change.
  - Over the bases the split of a part between two bases no longer
    separates (a base's empty shelf spares the depot an order), so a
    count's split is found a spare at a time.
  - The approximation overstates what the depot can send in an emergency
    with few bases, as the depot is short just when they are. The paper's
    simulations put a base's fill rate within 0.031, and the depot's
    share within 0.080.
  - A front still steps by the backorders removed per dollar of stock. The
    cheapest year is a point of it, found by the caller, who knows what
    holding costs.

### UC-141: "Most of our pumps' repairs are a new cartridge or a new motor. Why are we buying whole pumps?"

- **Status:** built: a part's `"modules"` in `spares_front` and
  `spares_allocation` (`rbd/_echelons.py`, numerical), each stocked as
  `(part, module)`.
- **Who asks, and why:** UC-74's planner, whose spare pumps wait in the
  shop for a part that costs a sixth of a pump.
- **What they know:** UC-74's, and of each module its price, the share of
  the pump's repairs that change it, and where, and how long, the module
  itself is repaired. The pump's own repair times are the work alone.
- **What they want back:** UC-74's front, with the modules' stock at each
  site beside the pumps'.
- **How it is solved:** Sherbrooke's equations for two indentures (ch. 5;
  with METRIC's variance, Muckstadt's MOD-METRIC of 1973). A module is a
  part of its own, with a base's demand `q m_b r_b` and the depot's
  `sum q m_b r_b (1 - R_b) + q m_0`. Every pipeline is its own work,
  Poisson, and a share `f` of what each source owes, which adds `f E` to
  its mean and `f (1 - f) E + f^2 V` to its variance: the depot's
  backorders of a pump to a base's pumps, a module's at the depot to the
  bases' modules and to the pumps in the depot's shop, and a module's at
  a base, all of it, to the pumps repaired there (`_delayed`, the one
  statement). The front: the modules' own, by the repairs kept from
  waiting per dollar; the pumps' curve with each point of it; the best
  step over them all; and then modules moved between sites for as long as
  that helps.
- **Today:** by hand, before it was built (12 and 8 systems, a pump every
  2,000 h at 12,000, 30% repaired at the base in 12 h of work, the depot's
  120 h, orders 72 h; 60% of the repairs a cartridge at 2,000, 500 h at
  the depot, and 30% a motor at 4,500, 700 h):

  | Pumps at the depot, north, south | Cartridges, motors at the depot | Spend | Waiting (north, south) | Availability |
  |---|---|---|---|---|
  | 0, 0, 0 | 0, 0 | 0 | 4.00464, 2.66976 | 0.66628 |
  | 2, 2, 1 | 0, 0 | 60,000 | 1.172645, 1.067156 | 0.88801 |
  | 1, 2, 1 | 3, 2 | 63,000 | 0.224665, 0.289692 | 0.97428 |

  95% takes 47,500 with modules (a pump at each base, five cartridges
  and three motors at the depot) and 96,000 in whole pumps.
- **Checks:** the equations summed term by term, on drawn fleets of one to
  three bases and one to three modules, both methods; no pump held, where
  it is exact (Little's law and Poisson sums); a chain of one base's
  modules and pumps under repair, solved; simulations, demand by demand,
  of 40 drawn fleets; every stock tried, for the front's points; modules
  always in hand (a plain part), and never (their repair written into the
  pump's); and the pipelines' statement taken down a published tree of
  three levels (Rustenburg, van Houtum and Zijm 2003, whose exact
  availability of 89.71% it gives within 0.05%).
- **Learned / open questions:**
  - VARI-METRIC's backorders are 0.8% off the simulated ones on average
    and 4% low at the most (7% for one stock of these pumps); METRIC's 4%
    and 30%, always low: repairs that wait for a module wait together.
  - The modules' own front counts a repair that waits as the same
    wherever it is. A pump on the shelf there hides it, so the best place
    for a module depends on the pumps. Taking the modules as they came
    left a few points up to 24% from the best stock. Moving modules
    between the sites after each step found the best at all of 207
    points tried; it is not proved to.
  - The paper's kind of part shared by two others (a pump in both units)
    is not taken: each part's modules are its own.

### UC-142: "When two aircraft are down, one for a pump and one for a valve, we swap the valve and fly one. How many spares does that save?"

- **Status:** built: `cannibalise=True` in `spares_front` and
  `spares_allocation`, with `availability_in_place` beside
  `availability` (numerical; exact given the pipelines).
- **Who asks, and why:** UC-74's planner, whose crews take parts from the
  aircraft in the hangar; and whoever must say what the fleet's
  availability would be without that.
- **What they know:** UC-74's.
- **What they want back:** the availability with a base's holes gathered
  into as few of its systems as can be, beside the one with each hole left
  where it opened, and the front and the target by the first.
- **How it is solved:** Sherbrooke (2004, ch. 8): `u` of a base's `N`
  systems can be up when each part has no more than `N Z - u K` of its
  places empty, so the mean number up is `sum over u of prod over parts of
  P(B <= N Z - u K)`, `B` the part's backorders there and `K` of its `Z`
  places those a system needs. On a diagram that is not a series system
  `K` is the fewest in a path set, where one path set has the fewest of
  every part; a system that can trade one part for another is refused.
- **Today:** by hand, before it was built, every joint number of missing
  pumps, valves and controllers counted: UC-74's stock for 95% (246,000)
  gives the north 0.968687 and the south 0.960835, 0.965546 in all,
  against 0.957783 with the holes left where they opened. Nothing held,
  0.72889 against 0.56312.
- **Checks:** every joint number of holes counted, on drawn fleets (one to
  three parts, one or two in a system, both or either needed); two in each
  system, `E[X] / 2 + P(X odd) / 2` systems down; one system, a Poisson
  chance; one part with one in a system, where there is nothing to gather;
  every stock tried, for the front's points.
- **Learned / open questions:**
  - 95% with parts taken costs 218,000, and gives 0.9392 where they are
    not: the result says both.
  - It is an upper bound, as Sherbrooke warns: moving a part takes no
    time here, and breaks none.

### UC-143: "North has a pump on the shelf and south has a system down for one, eight hours' drive away. Why hold two?"

- **Status:** built: `pools=` in `spares_front` and `spares_allocation`,
  with a part's `"transfer_time"` and `"transfer_cost"`; `transfer_rate`,
  the pool's part in `met_from` and `supply_cost_rate`, and the
  approximation named in `models` (numerical).
- **Who asks, and why:** UC-74's planner, whose bases already ring each
  other for a part; and whoever decides whether a second base needs its
  own.
- **What they know:** UC-74's, which bases send each other spares, how
  long one takes from one to another and what sending it costs.
- **What they want back:** UC-74's front and target with that, how often
  each base is sent another's spare, and what the sending costs a year.
- **How it is solved:** a base with none is sent the next base's that has
  one; with none on any shelf of the pool, the next to come back to any of
  them goes to its system that has waited longest. The failed part is
  repaired as its own base's and makes good the shelf that served, so the
  pool has on order what one shelf of all its stock would, and UC-74's
  pipeline is its own: how often it has none, and how many wait. Each
  base's part of that is an approximation: how often its own shelf has one
  by Axsäter (1990) as Kranenburg (2006, ch. 6) adapted it, each shelf an
  Erlang loss system asked by the others too; and whose systems wait by the
  chance that a system is sent the very part it failed, with exponential
  times of each base's own mean.
- **Today:** by hand, from the pipelines of UC-74, for its stock of
  246,000 with the bases eight hours apart: no pump on either shelf 0.2221
  of the time, 0.6213 parts waited for in all (0.8563 apart), an
  availability of 0.969257 (0.957783 apart).
- **Checks:** the thesis's Tables 6.1 to 6.3, 26 pools, to the printed
  digits; every state of a pool of two or three bases followed, whose times
  are alike or not (how often it has none, how many of each base's systems
  wait: exact; the share from another's shelf within 0.01); all the stock
  at one base, where every share is exact; a pool behind a depot played
  demand by demand; with emergency orders, Erlang's formula; a base in no
  pool as it was, to the last bit; every split of a count tried.
- **Learned / open questions:**
  - 95% costs 218,000 with the bases eight hours apart, and 43 spares are
    sent a year.
  - Sent only at the moment a part fails (Lee 1987, Axsäter 1990), with a
    system that finds none waiting for its own base's order, the
    approximations tried had 4% to 17% too many waiting, or 6% to 70% too
    few. Sent to the longest wait, the pool is one shelf, and only its
    split between the bases is approximate.
  - Splitting those that wait by the bases' demand alone was up to a third
    out at a base whose parts come back much sooner than the others'; by
    each base's own mean time it is a sixth at most, and 3% on average.
  - Behind a depot that is often out, the bases run short together, and
    the shelves' share of the demand is up to 0.06 out: the split takes
    them as independent.

### UC-144: "The pumps go to the depot and back to be repaired. Should each base have a test bench of its own instead, and is a valve worth repairing at all?"

- **Status:** built: `RepairableRBD.repair_levels`, which returns a
  `RepairLevels` (`rbd/_repair_levels.py`; numerical).
- **Who asks, and why:** whoever sets up the support of a fleet, before
  the equipment is bought: a repair-level analysis (level of repair
  analysis, LORA). UC-74's planner takes the levels as given; here they
  are what is asked.
- **What they know:** UC-74's, with every level each part (and each module
  in it) could be at: how long one takes there, what one costs, a trip's
  cost and the equipment it needs; what each piece of equipment costs to
  buy and keep; how long the fleet is kept; and what a system waiting for
  a part costs.
- **What they want back:** the level of each part, what the whole comes
  to, what it would be with a part at another level, the equipment of each
  site and the spares to hold.
- **How it is solved:** each way to handle a part (its level, with each
  module's) has costs of its own: the failures a year times the work, the
  trips and the new parts; and the spares that cost the least with the
  waiting they leave, by UC-74's backorders (a part thrown away is one the
  depot has back when a new one is delivered; with modules, a search of the
  depot's stock, each base's own best beside it). Only the equipment is
  shared, so the choice is one of what to buy: branch and bound on that,
  where a part takes its cheapest way with what is bought or might be,
  the price of a piece still open shared among the parts that may want it.
  That bounds every choice along the branch, so the least found is the
  least there is.
- **Today:** by hand, for UC-74's pumps alone, each away 48 h in its
  base's repair at 900, or 600 h at the depot at 700 and two trips of 150,
  or thrown away for a new one in 1,000 h; a bench at each site at
  150,000; ten years, in which 876 pumps fail:

  | Level | Repairs and trips | Benches | Spares and waiting at 200 an hour | In all |
  |---|---|---|---|---|
  | Base | 788,400 | 300,000 | 72,000 + 5,117 | 1,165,517 |
  | Depot | 876,000 | 150,000 | 225,012 | 1,251,012 |
  | Thrown away | 10,643,400 | none | 293,984 | 10,937,384 |

  On the repairs and the benches alone the depot is the cheaper, 1,026,000
  against 1,088,400: the spares for a pump's 672 h away turn it.
- **Checks:** published totals: Basten, Schutten and van der Heijden's two
  examples of shared fixed costs (2009, Tables 1, 3 and 4: 2 and 200), and
  Godshall's 19 items of a radio (1990, Appendix C), four schemes to the
  digits printed and the cheapest of every choice; drawn fleets of one to
  three parts, each other level's cost too, against every choice of levels
  and every stock, each failure followed, and so a part with a module at
  one or two bases; the stock of a part with modules against every stock,
  where marginal analysis's is dearer; the search of levels against every
  choice (200 problems) and an integer program (40 parts, 12 pieces at 3
  sites).
- **Learned / open questions:**
  - Shared equipment changes a level often: on its own a valve of 600 is
    thrown away, and beside pumps with a bench at each base it is repaired
    there.
  - The spares belong in the question. Chosen first on the rest and
    stocked afterwards, the pumps above go to the depot, 7% dearer.
  - Marginal analysis's stock (UC-141's) is not always the least for a
    part with modules: of 1,800 parts drawn it was dearer for 37, by 5.7%
    at most (of the spares and the waiting). A module more or fewer may
    pay only with a unit fewer beside it, or with one at the depot in place
    of one at each of two bases; changing a few at a time mends most of
    those and can still stop short. The search that is used has a proof:
    what a base holds matters to no other once the depot's stock is given,
    and a pipeline owes no less than one of a smaller mean at no more than
    its scale. (The mean alone is not enough: with a negative binomial a
    wait added can lower a far tail.)
  - Not asked yet: how many of a piece of equipment a busy site needs, a
    repair that may fail and be passed on, and levels that differ from
    base to base.

### UC-145: "We hold what we hold. What availability does it give us, and what would it give if the south base became a remote one?"

- **Status:** built: `spares_allocation(depot_stock=, base_stock=)`, which
  values a stock rather than choosing one, numerical as the front is.
- **Who asks, and why:** UC-74's planner, before buying anything; and
  whoever compares two ways of running a fleet (bases that differ,
  emergency orders, bases that share) on the stock already there.
- **What they know:** UC-74's, and each site's stock of each part.
- **What they want back:** the same result as a point of the front.
- **How it is solved:** the front's own values at that stock; nothing is
  searched. The arguments have a result's own names, so that one's
  `depot_stock` and `base_stock` go straight into the other.
- **Today:** by hand, UC-76's figure: UC-74's stock for 95% (246,000)
  valued with the south base remote gives 0.91961, the south 0.86331.
- **Checks:** a stock the front found is valued exactly as the front has
  it; UC-76's hand-worked figures; with nothing at the depot, Poisson
  pipelines summed by hand (three pumps at the north and two at the south
  give 0.94369).
- **Learned / open questions:** a part or base left out holds none. Stock
  at a depot that repairs none of a part would never reach a base, and is
  refused.

### UC-150: "On watch one cooling pump runs and a second stands by, and the engineer repairs whichever fails. What is the chance that we have cooling for the whole 500 hours?"

- **Status:** built: `PhasedMission.from_diagram(..., repairability=)`
  takes blocks on standby beside blocks repaired.
- **Who asks, and why:** whoever sends out a ship, a rig or a crew that
  carries both a spare and somebody to repair what fails. A mission with
  either could be worked out, and one with both was refused, though each
  makes the other worth more: the spare buys the repair its time.
- **What they know:** each pump's failure rate, one in 100 hours; how
  long a repair takes, ten hours on average; and the mission's phases, in
  each of which some block may stand by for another.
- **What they want back:** what any mission gives (its reliability, by
  phase and over time, its mean times, what drives the failures, how
  often the spare is started), and to know who runs when.
- **How it is solved:** the rules come first (the phased missions guide's
  "Repair with blocks on standby"), because a repaired block that comes
  back beside a running spare can be taken two ways. It waits: the spare
  runs on until it fails or the phase ends, and the repaired block is the
  first to be called on. Two changes over for each failure would risk
  more starts, and the crew has no reason to stop a pump that runs.
  - *Exact*, where every life and repair has a constant rate: the Markov
    chain of standby missions and that of repaired ones were already one
    chain, so a block's state gains one value (failed idle, and not yet
    found), and the chain what a repaired block does when it is back.
  - *Simulated* otherwise: one loop plays every mission, jumping from one
    instant to the next at which a diagram stops working or a block is
    back. The missions with a spare or with repairs draw as they did.
- **Today** (by hand): without a repair the cooling lasts while at most
  one failure comes, `6 e^-5` = 0.040428. With them, state 1 is a pump
  running and one ready, state 2 a pump running and one under repair; it
  is lost by a failure in state 2. With `l` = 0.01 and `m` = 0.1, `R'' +
  (2 l + m) R' + l^2 R = 0`, so `R(t) = (s1 e^(s2 t) - s2 e^(s1 t)) / (s1
  - s2)` with `s` = -0.0008392 and -0.1191608: `R(500)` = 0.661971, and
  the mean time to its loss `(2 l + m) / l^2` = 1,200 hours, against 200
  for the pair unrepaired.
- **Checks:** the pair above, for repairs from slow to quick; the first
  failure of standby groups of two to four units
  (`RepairableRBD.first_failure_sf`); a warm spare that may not start, in
  two phases, against its chain written out; each simulated mission
  against the same mission played one event at a time from the guide's
  words, with times on a grid so that events fall together; drawn
  missions of three and four blocks with every state followed
  (`tests/accuracy/missions_repairs.py`), and the pair with repairs of a
  fixed length, which has a closed form of its own.
- **Learned / open questions:**
  - *A failure while idle is found late.* Nobody repairs what nobody
    knows has failed, so a warm spare that failed idle starts its repair
    when it is called on, or when a phase starts that runs it. Testing
    spares on the way is not modelled.
  - *Other rules exist.* A pump that takes over again as soon as it is
    repaired (one preferred, the other always its stand-in) gives other
    numbers, as published tables for "preferred" pairs do. Nothing here
    asks for it yet.
  - *Each repair has its own crew*, as for repairs without a spare.

### UC-151: "You tell us that 82% of our shifts will finish without a breakdown. The pump's life came from forty failures. How far off could that be?"

- **Status:** built: `PhasedMission.sf_uncertainty`,
  `phase_failure_probabilities_uncertainty`, `bx_life_uncertainty`,
  `mean_time_to_failure_uncertainty`, `expected_mission_time_uncertainty`
  and `uncertainty_importance`; `Campaign.completion_uncertainty`,
  `missions_completed_uncertainty` and `failures_uncertainty`.
- **Who asks, and why:** whoever promises a mission or a campaign on the
  strength of a number, and whoever is asked to accept the promise. The
  same 82% from four hundred failures and from eight are not equally safe
  to sign for, and nothing said so.
- **What they know:** the mission or the campaign, as for its value; the
  lives and the repair times as surpyval fitted them, or, for a part with
  no record, what a parameter may be (a maker's range), or a list of
  refits.
- **What they want back:** beside each value the range it may lie in, and
  where that is too wide, whose record to add to first.
- **How it is solved:** as a diagram's ranges are, by the same functions.
  Each draw takes a plausible model for everything uncertain (one draw for
  all the blocks that hold one fit), and the mission or the campaign is
  worked out exactly with them; the spread of the draws is the range. Only
  the parameters are drawn, so what is itself simulated has no such range,
  and refuses. A mission's decision diagrams do not change with its lives,
  so the draws share them. A campaign's ranges come with its own result,
  laid out as its values are. The shares of the variance are a diagram's
  too: from the slopes in each lever and each record's own spread, or by
  drawing (Sobol's indices) where a slope does not say enough.
- **Today** (by hand): a pump of mean life 100 hours, run for a shift of
  20, comes through with probability `e^-0.2` = 0.8187. A rate fitted to
  `n` failures has a logarithm with a standard deviation of `1 / sqrt(n)`,
  0.1581 for forty, so nine draws in ten are within a factor of
  `e^(1.645 x 0.1581)` = 1.297 of the estimate. The reliability only falls
  as the rate rises: from `e^(-0.2 x 1.297)` = 0.7715 to `e^(-0.2 /
  1.297)` = 0.8571. From eight failures the factor is 1.789, and the range
  0.699 to 0.894.
- **Checks:** that closed form, for each of the values and for a campaign
  of one pump; a Weibull fit's percentiles against an integral over its
  shape; two pumps side by side, of one record or of two; missions and
  campaigns with one other set of lives to draw, every state counted
  (`tests/accuracy/missions_ranges.py`); the shares against each block's
  own slope and record; and the diagrams' ranges the same to the last
  digit as before they shared their functions.
- **Learned / open questions:**
  - *A value a draw does not have.* In some draws fewer than `x` percent
    of the missions fail: the B-life is then `inf`. A draw whose missions
    cannot fail has no mean time to failure: it is left out and counted.
  - *A B-life can stand still*: on the start of a phase that many missions
    fail at, small changes of the lives do not move it, so slopes say that
    nothing matters. Drawing (`method="sobol"`) does say.
  - *A simulated mission or campaign* would mix the simulation's own
    scatter into the range. Its refusal gives the way round (draw the
    lives, and simulate one of each); taking the two apart is not built.
  - *`missions_completed_uncertainty` can be slow*: every flight of every
    member is worked out for each draw, some minutes for a thousand draws
    of a campaign of 200 flights.

### UC-152: "Twelve aircraft will fly 40 sorties a day for a month. How many generators, starters and tyres will that use, and how many do we send to be safe 19 times in 20?"

- **Status:** built: `MissionProgramme.spares_demand` (`rbd/programme.py`,
  worked out in `rbd/_programme_exact.py`).
- **Who asks, and why:** whoever sends a fleet away with its parts, or
  budgets for them. The usual answer, the hours flown times the failure
  rate, holds only for a part that does not wear and is never replaced on
  a schedule, and gives no range.
- **What they know:** the mission and the aircraft's diagram; the lives; how
  many missions are due and when; each aircraft's component ages; what is
  replaced on a schedule. Here a sortie of 1.5 hours; a generator that
  fails once in 900 hours; a starter that fails once in 400 starts; a tyre
  changed after 40 landings.
- **What they want back:** for each part and period, how many to expect
  (after a failure, and by a task), the range nine periods in ten fall in,
  and how many cover the use with a given chance.
- **How it is solved** (exactly): if every mission is flown, the members
  taking turns, it is known before the start which missions each member
  flies. Each component of each member is then a renewal count of its own:
  its unit fails in a mission with the chance that its life ends between
  the ages it starts and ends it at (through the mission's phases, on the
  clock the mission player reads), and a new one is fitted after it. The
  chance that the unit now fitted went in after mission *b* and that *n*
  have been used is carried from mission to mission; the members' and the
  places' counts are independent and add up. A sum of products of chances,
  so that a small one keeps its digits, a unit dead on arrival fails in the
  phase that first runs it, and one that never fails never does.
- **Today** (by hand): 1,200 sorties. The generator fails in one with the
  chance `1 - e^(-1.5/900)` = 0.00166528, whatever its age, so the count is
  binomial: 1.99833 expected (hours times rate say 2), no more than 4 in
  94.8% of months and no more than 5 in 98.4%: send 5. The starter: 3
  expected, 5 are enough in 91.6% and 6 in 96.7%: send 6. The tyres: 100
  landings an aircraft, changed at the 40th and the 80th: 24, always.
- **Checks:** those counts; random programmes of a few missions with every
  outcome counted (tasks, ages, dead on arrival, never failing, safe until
  an age); lives known to the hour, played out by hand; the renewal rate of
  age replacement over a long programme; the simulation with aircraft and
  spares to spare, within its standard errors; a published worked example
  of the spares for 20 units over three months.
- **Learned / open questions:**
  - *It is the operation as planned.* With too few aircraft, or work on the
    ground that outlasts the gap to the next mission, others fly more and
    the count shifts a little: near the end of an interval, whether a unit
    reaches it can turn on one mission. `simulate` counts what is used
    then.
  - *A block on standby, or a hidden failure*, ties components together: a
    chain over a member's blocks could count them, and has not been
    written.
  - *A component that is a probability of failing* takes it in every
    mission, so its count is binomial. One made of several, as a diagram, is
    refused: which of its parts have failed would carry over from mission to
    mission, and the diagram's life cannot say.

### UC-153: "We have four aircraft and six sorties a day to fly. Landing to take-off is an hour at best, a failure is hours of work, and some spares are ten days away. How many of the sorties will we fly?"

- **Status:** built: `MissionProgramme.simulate`, the rules stated once in
  `rbd/_programme_play.py`.
- **Who asks, and why:** whoever has promised a number of missions a day and
  has the fleet that is there. Neither the reliability of one mission nor
  the availability of one aircraft says it: aircraft cover for each other,
  wait for the same crews and the same shelf, and age only as they fly.
- **What they know:** the mission; the fleet and its ages; the demand; the
  turnaround, the repair times, the crews, the shelf and the lead times.
- **What they want back:** by period, the missions flown, completed,
  aborted and lost; the share of the demand met; the share of the time an
  aircraft is fit to fly, and of the time it waits for a spare; the parts
  used, how many are found on the shelf and how many are waited for; and
  how sure each value is.
- **How it is solved** (simulated): the programme is followed from mission
  to mission, many programmes side by side. Each mission is flown by the
  same player that plays any phased mission, from the state of the member
  that flies it. The programme adds what a mission has not: a clock, a
  turn, jobs on the ground that wait for a crew or a spare, and a shelf
  that is reordered one for one. The choices, each the simplest that a
  reader can check by hand: a mission nobody is ready for is lost; one that
  fails is not flown again; every failure that shows is put right before
  the member goes again; spares are first come, first served.
- **Today** (by hand), one aircraft and one component:
  - *A repair costs the next sortie* (3-hour sorties every 4 hours, 3 hours
    to repair, a radio that fails once in 250 hours): of `1/q` sorties
    flown between failures one is lost after each, so the share flown is
    `1 / (1 + q)` = 0.988212, with `q` = 1 - e^(-3/250).
  - *A repair costs the next five* (six 2-hour sorties a day, a failure in
    20 hours, 21 hours to repair): the chance that all aircraft are out is
    followed over which of the last five sorties failed. Over 60 sorties
    one aircraft flies 0.6885 of them, two 0.9419, three 0.9940.
  - *No spare, and none to come*: sortie `n` is flown if none before it
    failed, so of 60 with `r = e^-0.2`, `(1 - r^60) / (1 - r)` = 5.5167.
- **Checks:** those, and the same with a spare; two aircraft that land
  together with one crew; the spares on order with aircraft to spare
  (binomial over the last lead time); random programmes, each simulated one
  followed one event at a time by the guide's words on the same draws; the
  parts used against UC-152's.
- **Learned / open questions:**
  - *Which rule at one instant* matters more than it looks: demands fall on
    round hours and so do landings. A member that is ready at the very time
    a mission is due flies it.
  - *A failure that does not stop the mission* is repaired all the same
    before the next one, which a real operation may put off.
  - *Taking a part from an aircraft that is grounded anyway* would shorten
    the waits; it is a rule of its own (whose part, whose time) and is not
    modelled.

### UC-154: "The back-up pump could be dead for weeks before anyone knew. If we test it before every sortie, how many sorties do we save, and what does the testing cost us?"

- **Status:** built: `ProgrammeTask` (`checks=`, `replaces=`, or neither: a
  service), and `MissionProgramme(hidden=)`.
- **Who asks, and why:** whoever writes the maintenance schedule of a fleet.
  A check, a service or a planned change keeps an aircraft on the ground
  while it is done; what it buys is sorties that do not fail, or failures
  put right where that is cheap.
- **What they know:** each task's interval, in hours flown, in missions or
  on the calendar, how long it takes, and what it replaces or checks; and
  which components' failures do not show.
- **What they want back:** what UC-153 gives, with the tasks and without.
- **How it is solved:** in UC-153's simulation a task due is one more job
  of the member. By hours or missions it is done at the last landing before
  the interval would be passed; on the calendar when due, or on landing. A
  hidden failure stays until a check finds it, or a mission fails, after
  which everything failed is found. Planned replacements are in UC-152's
  exact count too (a unit's last mission before its interval is known), and
  so is a hidden component that is checked after every mission. (A check on
  the calendar as well can find a new unit dead on arrival before it has
  flown, and then the next one: that is left to the simulation.)
- **Today** (by hand): two pumps, each failing in a sortie with the chance
  `p` = 1 - e^(-3/150) = 0.0198013, either enough. Checked after each
  sortie, one fails with the chance `p^2` = 0.00039209, 0.39 in a thousand.
  Once the back-up is dead unseen, the next sorties each fail with `p`.
  Followed over the 250 sorties of each of four aircraft (dead or not, one
  number), a thousand have 1.44 aborts with a check after every seven, and
  9.02 with none.
- **Checks:** those three; a check that takes longer than the gap to the
  next sortie, which then costs it (three of four flown); services by hours
  and on the calendar counted by hand; a part that is good for ten sorties
  and no more, replaced after ten and after eleven; the walk of UC-153 with
  all three kinds of task.
- **Learned / open questions:**
  - *Without a check the fleet looks fitter than it is*: a member with a
    hidden failure counts as fit, and spends no time on the repair. The
    aborts show it, not the fitness.
  - *An aborted mission is what finds the failures nobody looked for*,
    since the member is then looked over. Were it not, a pair with a dead
    back-up would fly on as one pump.
  - *A check runs the unit*, so it finds one that was dead on arrival, and
    one that has passed it was not. With four new pumps in ten dead, a check
    before each flight beside the one after it uses more pumps and loses
    fewer flights than the one after it alone.

### UC-155: "We fly 95% of our sorties or we lose the contract. What is the least we can have on the shelf?"

- **Status:** built: `MissionProgramme.spares_stock`
  (`rbd/_programme_stock.py`).
- **Who asks, and why:** whoever buys the spares of an operation. A fill
  rate for each part, `RepairableRBD.spares_stock`, says how often a part
  is there when asked for, and not what a missing one costs the operation:
  that depends on how many aircraft there are to cover, and on every other
  part's shelf.
- **What they know:** the programme, each part's lead time and price, and
  the target: the share of the missions flown, or completed, or of the time
  the fleet is to be fit.
- **What they want back:** how many of each part to hold for the least
  money, what that gives, and what every part at hand would.
- **How it is solved** (simulated, every stock on the same draws): do no
  spares at all meet the target? With every part at hand, is it within
  reach? What is the fewest of each part with the others at hand? No stock
  that meets the target has fewer. From there the spare that the fleet waits
  for most for its price is added, until the target is met. Then every stock
  that costs less, and has no more of everything than one that has failed,
  is tried, nearest first: with none left, the stock is the cheapest on
  these draws, and the result says so.
- **Today** (by hand): one aircraft that flies an hour every hour it can,
  its one part failing once in 100 hours and 300 hours to come. In the long
  run it is `RepairableRBD.spares_stock`'s shelf, a loss system of offered
  load 3: the shelf is empty with all `s` on order, and a sortie is lost
  only with the aircraft's own unit on order too, `s + 1` in all. With
  Erlang's formula `B(n, 3)`, 95% of demands met from the shelf (`1 - B(s,
  3)`) needs 7 spares (0.9781), and 95% of the sorties flown (`1 - B(s + 1,
  3)`) needs 6 (0.9781; 5 give 0.9478).
- **Checks:** that shelf in the simulation; one aircraft and a lead time of
  12 missions, followed over which of the last 12 failed; three parts with
  every stock up to 5 of each tried, at several prices and targets; the
  search on made-up shares of up to four parts, against every stock; and a
  part that fails in every flight, by hand.
- **Learned / open questions:**
  - *The stock of each part is not found on its own.* With an engine at ten
    times the price of a pump, the cheapest stock can be more pumps and no
    engine, the pumps making up the sorties that the engine loses.
  - *Near the target the answer is as sure as the simulation*: the result
    gives the share's standard error, and another seed can find one spare
    more or fewer.
  - *Each stock is a simulation*, so a long programme with many parts takes
    a while.
  - *One more spare can do harm*, though the search takes it to do none. A
    part that fails in every flight, 10 hours to fit and one to come, leaves
    an aircraft with flights due at 0 and 12 fit for 13 of 24 hours with no
    spares, and for 4 with any: it then flies twice. And a spare may go to
    an aircraft that stays down for another part, where the next could have
    flown with it. Against the exact shares of small programmes, 7 targets
    in 661 for the time fit are missed so, and none for the missions flown
    (382) or completed (167).

### UC-160: "The duty pump has a standby, and we repair whichever is down. How much of the time is there no flow?"

- **Status:** built: a `FaultTree`'s `("spare", ...)` gate takes repaired
  events, a spare shared by several gates too.
- **Who asks, and why:** whoever keeps a plant's fault tree and has pumps,
  power supplies or controllers that stand by for each other. The tree took
  the standby only where nothing is repaired, and an AND gate over two
  repaired pumps counts the one in reserve as wearing while it waits.
- **What they know:** each pump's failure and repair rates; whether one in
  reserve ages (cold, warm or hot); which gates want which spare, in what
  order.
- **What they want back:** the share of the time without flow, how often it
  begins, both at a time, over a window and in the long run, and the same
  of the top event above it.
- **How it is solved:** rules first (a repaired primary takes over at once,
  the spare goes back to reserve with its age, a freed spare goes to the
  gate listed first), then a Markov chain of the events under the smallest
  independent part of the tree: which are down, and which unit each gate
  runs on. The static tree above takes that part as one event.
- **Today** (by hand): two pumps of 1000 hours' mean life and 50 hours'
  repair, the standby cold. With `r = 50 / 1000`, none, one or both are down
  in the proportions `1 : r : r^2 / 2`, so there is no flow for `0.00125 /
  1.05125` = 0.001189 of the time.
- **Checks:** histories with nothing left to chance, worked by hand; the
  chain written out for unlike units, cold, warm and hot; a diagram's
  standby group for alike units; and every state counted by the rules'
  words, for gates that share a spare, nest or stand under a PAND
  (`tests/accuracy/dynamic.py`).
- **Learned / open questions:**
  - *The published rules differ*, and the guide says which are used and
    what others say. A diagram's standby group keeps the spare running once
    the primary is repaired; a tree's gate changes back. For alike units of
    constant rates the two agree.
  - *Not taken:* a switch that can fail (a diagram's standby group has
    one), and importance measures with such a gate.

### UC-161: "The overspeed trip only matters if it was dead before the overspeed. How often is that?"

- **Status:** built: a `FaultTree`'s `("pand", ...)` gate takes repaired
  events.
- **Who asks, and why:** whoever counts the demands that a dead protection
  meets. An AND gate counts the overspeeds in progress when the trip failed
  as well, which did no harm.
- **What they know:** the failure and repair rates of the protection, and
  how often the hazard comes and how long it stays.
- **What they want back:** how often the hazard comes with the protection
  out, and how much of the time it is so.
- **How it is solved:** the gate is in effect while every input is down and
  went down in order; the first repair ends it, and an input that fails
  again counts from that failure. The chain of UC-160 keeps the order of
  the inputs that are down.
- **Today** (by hand): a guard of 2000 hours' mean life, out for 50, and an
  overspeed every 500 hours that lasts 10. One begins `1 / 510` times an
  hour, and the guard is out `50 / 2050` of the time: 4.782e-5 an hour, a
  sixth less than an AND gate's 5.739e-5.
- **Checks:** an integral of exponentials at any time, in 40 digits; five
  inputs in the long run, where each order's chance is a product of ratios
  of repair rates; two repairs of a fixed length, by renewal (simulated).
- **Learned / open questions:** some count from an input's *first* failure,
  or keep the gate in effect until its *last* input is back; the guide gives
  the sources.

### UC-162: "We have one electrician for all of it."

- **Status:** built: `FaultTree(repair_crews=)`, and an event's
  `"priority"`.
- **Who asks, and why:** whoever has seen two failures in one week-end wait
  for one person. With a repairer for each event the tree is too kind.
- **What they know:** the tree, how many can be repaired at once, and what
  goes first.
- **What they want back:** the tree's values as before, with the waiting.
- **How it is solved:** as a `RepairableRBD`'s crews: a failed event waits
  by priority, then in the order they failed. One waiting event can hold up
  any other, so the whole tree is one chain, of the events and the queue.
- **Today** (by hand): UC-160's pumps with one repairer: `r^2 / (1 + r +
  r^2)` = 0.002375, twice as much without flow.
- **Checks:** the same tree as a diagram that shares its crews, exactly
  and history by history; two events and one crew written out; every state
  counted.
- **Learned / open questions:** the measures that take the events as
  independent (importance, cut sets' probabilities) refuse once events
  wait. A chain of more than 15,000 states refuses and says to simulate.

### UC-163: "The bearings wear out, and a repair takes a day or a fortnight."

- **Status:** built: `FaultTree.availability`, and
  `top_event_probability` and `gate_probabilities` with
  `method="simulate"`.
- **Who asks, and why:** whoever has UC-160 to UC-162 with lives fitted to
  records, which are seldom exponential.
- **What they know:** each event's life and repair times, of any shape.
- **What they want back:** over a year, the time out and the number of
  outages, and how sure the estimate is.
- **How it is solved:** histories of the whole tree by the same rules, each
  event with random numbers of its own, so that a change to one event
  leaves the others' lives as they were.
- **Today** (by hand): two machines repaired in fixed times of 30 and 20
  hours, the second to go down counting only if the first was out: late, by
  renewal, the two are so for `m1 m2 (20 x 10 + 20^2 / 2)` of the time,
  `m1` and `m2` how often each fails.
- **Checks:** that closed form; the chain's values for exponential lives;
  a diagram's own simulation, history by history; every state counted for
  lives in stages, some dead on arrival and some that never fail.
- **Learned / open questions:**
  - *A cold spare dead on arrival* is found so when it is called on, not
    before, as in a diagram's standby group, and its repair starts then; a
    warm or hot one is found at once.
  - *Two repairs that end at one instant* end one at a time: a unit that
    comes back dead has failed again before the next is back, which counts
    an outage more. A diagram's simulation does the same, and holds the
    tree's to it.
  - *A tree of which nothing is repaired* was simulated by other code, which
    disagreed on what falls at one instant. Every way that a few lives of
    whole hours can be, in twenty trees, now gives both the same times.
  - *Two alike pumps, some dead on arrival, are not a diagram's standby
    group* when the reserve is cold: the tree's repaired primary takes over,
    and is found dead, at once; the group's waits in reserve, found dead
    only when the other fails.
  - *Tests* are taken only where they take no time and find every failure,
    and not of a spare (the gate would run on a unit whose failure nobody
    has seen).

### UC-164: "At 60% the pump is enough, except on a hot day."

- **Status:** built: the gate `("level", 60, ["pump"])` of a `FaultTree`,
  over an event given as `{level: probability}`, as a `DegradingNode` (its
  own, or the `"reliability"` of a repaired spec) or as a `MarkovComponent`
  with a `capacity` for each state.
- **Who asks, and why:** whoever has a part that gets worse before it fails,
  and a plant that bears some of it. The tree had one event for the pump,
  so "worn" and "failed" were drawn as two that happen apart, which they do
  not: a pump is at one level at a time.
- **What they know:** the chance of each level, or how long the part stays
  at each, from which it is put right, and how fast; what each level is too
  little for.
- **What they want back:** the top event as for any tree, at a time, over a
  window and in the long run; and which level of which part it takes
  (UC-166).
- **How it is solved:** "at 60 or worse" and "failed" are nested, so they
  are written as steps: worn, and then failed given that it is worn, of
  chance `q_0 / q_60`. The steps are independent, and the tree's decision
  diagram over them is exact. Over time each has the component's own curve:
  its chain with the states at the level or below as its failed ones, or a
  life that ends as the first stage at the level begins and a repair that
  lasts the rest.
- **Today** (by hand): a pump at 100, 60 or 0 with chances 0.9, 0.07 and
  0.03; one day in five is hot, and a valve fails with chance 0.01. No
  cooling: `1 - 0.99 (1 - 0.03 - 0.07 x 0.2)` = 0.05356. Drawn as two events
  apart, 0.0589.
- **Checks:** every state of forty drawn trees counted in fractions, one in
  four with NOT gates and one in four with an FDEP, some levels a millionth
  likely; the chain of a pump, a valve and a spare written out; a pump of
  fixed stages by hand; every state followed for drawn stages, rates and
  repairs (`tests/accuracy/levels.py`).
- **Learned / open questions:**
  - *A repair starts at the failure, not at the wear,* for a `DegradingNode`.
    A part put right while it is worn is a `MarkovComponent`.
  - *Refused, with the way round:* dynamic gates, common causes, repair
    crews, tests and error factors beside level gates, and such a tree as an
    event tree's heading. A block diagram's node is up or down, so such a
    tree has none, nor an Open-PSA form.
  - Two levels of one part in a cut set are one: the worse. The cut sets are
    those of the steps with the ones that are implied left out.

### UC-165: "With one lane shut the road still takes half. How often do we get our 90 a minute through?"

- **Status:** built: a link or a node of a `Network` given as `{level:
  probability}`, as a model that has levels (a `DegradingNode`, its own or
  repaired; a `MarkovComponent` with a `capacity` for each state; a diagram
  with capacities), or with its levels while it works in `capacity=`; and
  `Network.capacity_importance(demand)`.
- **Who asks, and why:** whoever moves something between two places over
  roads, pipes or lines that lose part of what they carry before they lose it
  all, and has a demand to meet.
- **What they know:** how the links join; what each carries at each level,
  and the chance of it, or how long it stays there and how it is put right;
  the demand.
- **What they want back:** how likely each amount is to get through, at a
  time, over a window and in the long run; the share of the demand
  delivered; and which loss to put right first.
- **How it is solved:** the maximum flow, as for links that work or have
  failed, but over ranges of levels: a branch says of a link that it is at a
  level or better, or worse, and ends once the flow is the same with every
  link at the bottom of its range as with all at the top. A node with levels
  is two places joined by an arc. Each end's chance is a product over the
  links of the chance of their ranges, so the distribution is exact. A
  level's importance is the chance of meeting the demand with the link one
  level better, less that with it there, the others as they are (Griffith,
  1980).
- **Today** (by hand): a main road of 100 a minute, down to 50 with chance
  0.10 and shut with 0.02, beside an old one of 40 that is shut with chance
  0.05. Ninety get through with `0.88 + 0.10 x 0.95` = 0.975; the mean is
  `0.88 x 100 + 0.10 x 50 + 0.95 x 40` = 131. From shut to one lane, the main
  road meets the demand if the old one is open (0.95), and from one lane to
  both if it is shut (0.05).
- **Checks:** random networks of two to four nodes, their links and nodes at
  up to four levels, every state counted in fractions with the least of its
  cuts; a published bridge (Zhang, Huang, Bai and Tao, 2023, with its
  distribution from George-Williams, Patelli and Lee, 2016); repaired links
  against the chain of every state, and against the block diagram of a
  network that can be drawn; every state followed for drawn stages, rates and
  repairs (`tests/accuracy/levels.py`).
- **Learned / open questions:**
  - A link given no capacity had no limit, whatever its model; one whose
    model has levels now carries them, as a diagram's node does.
  - *Whether the terminals are joined* does not turn on the levels: a link at
    half joins its nodes.
  - *Refused, with the way round:* the capacity of a network with a tested
    link that wears, or a repaired link whose life is a diagram with
    capacities, unless it is given one; and more than two terminals.

### UC-166: "Is it the wear that costs us, or the failures?"

- **Status:** built: `FaultTree`'s importance measures, whose events are
  `(component, level)` for a component with level gates.
- **Who asks, and why:** whoever has UC-164 and money for one thing: an
  overhaul that keeps the pump from wearing, or a spare for when it fails.
- **What they know:** UC-164's tree.
- **What they want back:** each level's share of the top event, as numbers
  that add up.
- **How it is solved:** two families are in the literature, and each measure
  has the one it follows. By one step (W. Griffith, 1980): the component at
  the level against one level better, for Birnbaum's and those made of it.
  By the levels left (Levitin, Podofillini and Zio, 2003): the component
  known to be at the level or worse, or better, for the conditional
  probabilities and the risk worths.
- **Today** (by hand): in UC-164's tree, wearing costs `0.99 x 0.2` = 0.198
  and failing once worn `0.99 x 0.8` = 0.792. Times the chances of being
  there, 0.1 and 0.03, over 0.05356: 0.3697 and 0.4436, together 0.8133,
  which is what a pump that never wears would save, `1 - 0.01 / 0.05356`.
- **Checks:** every state counted for every measure; a published example of
  two components of three levels (Huseby, Kalinowska and Abrahamsen, 2020);
  and that a component's criticality importances add up to what its never
  wearing would save.
- **Learned / open questions:** a step skipped by a repair or a failure (from
  100 to 0 at once) counts under both levels, as the component is then at
  60 or worse too.

### UC-170: "We have one maintenance contractor, and he needs a day to get here. What does that do to how often both pumps are down?"

- **Status:** built: `RepairableRBD(crew_delay=)`, and `call_out`'s
  `"delay"`.
- **Who asks, and why:** whoever sets up the repair contract of a site with
  nobody on it. The contract offers a price for each time to site, and a
  repair time taken from the job sheets leaves the travel out.
- **What they know:** how often each pump fails, 1 in 1,000 hours; how long
  a repair takes, 12 hours on average; how long he takes to come, 24 hours
  on average; and whether he goes home after each repair or stays for the
  next when it waits.
- **What they want back:** how much of the time both pumps are down, how
  often that starts, and what a quicker contractor would be worth.
- **How it is solved:** the delay is a stage of the job, between the moment a
  crew takes it and the start of its work, and the crew is held through it.
  - *Exact* where the crews' Markov chain is (exponential lives and
    repairs), the delay followed in stages: one for an exponential delay,
    `k` for a Gamma time of whole shape `k`. A state then says which stage
    each crew's job is in. In the long run, over time and until the first
    failure.
  - *Simulated* for any other delay, a fixed one included: each job draws
    its own, from a stream of its own, so that the lives and repairs of a
    run are those of the same run without it.
- **Today** (by hand): with `l` = 1/1000 a pump's failure rate, `d` = 1/24
  and `m` = 1/12, the states are both up, one down (he is coming, `c1`, or
  at work, `w1`) and both down (`c2`, `w2`). Before every job: `w1 = 2 l /
  m` = 0.024, `c1 = (m + l) w1 / d` = 0.048576, `c2 = l c1 / d` = 0.0011658
  and `w2 = (l w1 + d c2) / m` = 0.0008709, each with both up as 1. Both
  pumps are down for `(c2 + w2) / (1 + c1 + w1 + c2 + w2)` = 0.0018953 of
  the time, 16.6 hours a year. If he goes straight on to a pump that waits,
  `c1 = 2 l / (d + l)` = 0.046875 and it is 0.0018414; if he lived on site,
  0.0002812.
- **Checks:** those states, in exact fractions; a published example of a
  crew with a delay (ReliaSoft, *System Analysis Reference*, "Illustrating
  Crew Use"), its four repairs to the hour; drawn diagrams of one to four
  units with priorities, two crews, call-out crews and delays of up to four
  stages against a chain written apart (`tests/accuracy/crews_buffers.py`);
  the simulation against the exact values.
- **Learned / open questions:**
  - *What the delay is before.* A failure is not planned, so its crew has
    to come. Planned maintenance is booked, and has no delay: a site whose
    planned work waits for a permit too can count it in the task's
    `"duration"`.
  - *A crew stood down.* When the plant's crew comes free while the call-out
    crew is on its way, it takes over that job as it stands, the travel
    included. Starting at once instead would need the call cancelled, and a
    rule for what a cancelled call costs.
  - *A component's own delay* (a permit, a part to be fetched) is no crew's:
    it comes before a crew is asked for, and holds none.
  - *How much of the work is done* is not known of a repair that was under
    way at the start, so `down_for` is refused with a delay.
- **A standby pair and a contractor.** The delay comes again before each
  repair, on site or not, so that a repair of one of the two pumps is the delay
  and then the work, and the pair is worked out as with one longer repair
  (`_crews._delay_in_repair`): `test_standby_crew_delay.py` holds every
  analysis to the pair with the two added up beforehand, and
  `accuracy/standby_pairs.py` to its states. Called only when idle, one
  contractor goes straight on to the pump that waited: two repair times, which
  is simulated.

### UC-171: "Our fitters work days. A machine that breaks at three in the afternoon stands until the morning. How much does that cost us, and what would finishing the job save?"

- **Status:** built: `RepairableRBD(crew_hours=)`.
- **Who asks, and why:** whoever plans the shifts of a workshop. The job
  sheets say four hours, the log says that the machine was down for twenty.
- **What they know:** the hours of each shift, in a day or a week; the hours
  of work a repair takes; whether a job is left at the end of the shift or
  finished; and what the machine costs while it is down.
- **What they want back:** how long the machine is down, and what a longer
  shift, a second one or overtime would save.
- **How it is solved:** by simulation. The shifts are intervals of a period
  that repeats from time 0. A crew takes a job on shift only, and the job's
  work adds up over the shifts until it is done; at the start of a shift the
  free crews take the jobs that wait, in turn. A shift's start is an event of
  its own only when a job waits for it, so a run without such a wait is the
  run without hours. Planned maintenance that takes time and falls due off
  shift is put off to the next, the component working on until then.
- **Today** (by hand): a failure is as likely at any hour of the day. A shift
  of 8 hours in 24 and 4 hours' work: 16 hours in 24 it fails off shift and
  waits 8 on average; 4 in 24 it fails too late in the shift to be finished,
  and stands 16 hours more. The machine is down for `4 + 16/24 x 8 + 4/24 x
  16` = 12 hours a failure, three times the job sheet's. Finishing the job
  makes it `4 + 16/24 x 8` = 9.33, and a second shift, 0 to 16, `4 + 8/24 x
  4 + 4/24 x 8` = 6.67.
- **Checks:** a machine that fails after 14 hours' running, followed by hand
  for days, its work left overnight or finished; the hours themselves
  against a clock walked a quarter at a time, for drawn shifts; units with
  exponential times against a chain whose shifts start and end at set times
  (`tests/accuracy/crews_buffers.py`); the same in minutes and in years.
- **Learned / open questions:**
  - *No exact method follows it.* The answer depends on the time of day for
    good, as a calendar of tests does. For exponential lives and repairs the
    crews' chain could be followed from one edge of a shift to the next,
    which nobody has asked for.
  - *The delay runs at night.* A contractor who drives, drives on; and if he
    arrives before the shift he waits for it.
  - *Not followed, and refused by name:* a call-out crew (does it come at
    night?), shutdowns, opportunistic maintenance, and tests and
    replacements on condition that take time.

### UC-172: "The town takes twice as much by day as by night. How much of what it asks for do we fail to deliver in a year, and for how many hours?"

- **Status:** built: `RepairableRBD.delivery(demand, t)`, with a
  `DemandSchedule`; `CapacityDistribution.meets` and `delivered_fraction`
  take a demand for each time.
- **Who asks, and why:** whoever signs for a supply (water, power, gas,
  compressed air) whose demand follows the day and the week. Against its
  peak all year a plant seems to lose far more than it does, and against its
  mean far less.
- **What they know:** each unit's capacity, how often it fails and how long a
  repair takes; and the demand hour by hour, of a day or a week that repeats.
- **What they want back:** what is not delivered, in a year and as a share of
  what is asked for; how many hours the demand is not met; and the chance of
  meeting it at a given hour.
- **How it is solved:** at every instant the plant delivers the lesser of its
  capacity and the demand, so the time it spends at each capacity in each of
  the demand's steps says it all. `mission_capacity` at the steps' ends gives
  that time over a window, and `capacity_distribution`, with each demand's
  share of the period, in the long run: nothing new is integrated, and the
  values are as exact as those are. A diagram that `mission_capacity` refuses
  is simulated: `simulate_timelines`' histories, and each state's capacity
  for as long as it lasts.
- **Today** (a published example: P. F. Albrecht and others, *Reliability
  Indexes for Power Systems*, EPRI EL-1773, 1981, appendix B): three
  generating units of 100, 150 and 200 MW, out for 1%, 2% and 3% of the time,
  against the 168 hourly loads of a week that peaks at 400 MW. At the first
  hour 238 MW are asked for: 200 MW are there for 0.01 x 0.02 x 0.97 of the
  time, 150 for 0.01 x 0.98 x 0.03, 100 for 0.99 x 0.02 x 0.03 and nothing for
  0.01 x 0.02 x 0.03, so the hour lacks 38 x 0.000194 + 88 x 0.000294 + 138 x
  0.000594 + 238 x 0.000006 = 0.1166 MWh on average. Over the week 3.804
  hours are short, of 228.4 MWh in all: 0.536% of the 42,619 asked for.
  Against the peak all week it would be 1,185 MWh, five times as much, and
  against the mean load 40, a sixth.
- **Checks:** that example, hour by hour and by day; one unit's closed form,
  down to failure rates of one in a billion hours; drawn systems and demands
  against a chain written apart (`tests/accuracy/crews_buffers.py`); units of
  fixed lives and repairs walked an hour at a time; the simulation against
  the exact values, and against `availability`'s for a demand that never
  changes.
- **Learned / open questions:**
  - *A method of its own.* `mission_capacity` keeps the time spent at each
    capacity and not when, so no demand that varies can be asked of its
    result; and `availability`'s demand is one number for a whole run.
  - *On the diagram's clock.* The demand starts at 0 with the window. A
    window that starts at noon takes a demand that does.
  - *In the long run with tests or replacements on a calendar* (or with
    lives and repairs that are all fixed times) it matters at which hour of
    the demand's day they fall. That is refused, naming a window, which takes
    both as they are.
  - *Not simulated:* capacities that come from a component's own model (a
    degrading component's stages, a Markov component's states), which a
    history of ups and downs does not tell. Those diagrams are worked out.

### UC-173: "When the intake stops, the raw water tank keeps the treatment going for a few hours. How much does the tank save us, and would a bigger one pay?"

- **Status:** built: `RepairableRBD.delivery(demand, t, storage={"tank":
  {"size": ..., "level": ...}})`, simulated.
- **Who asks, and why:** whoever runs two stages in line with something held
  between them: a tank between the intake and the treatment, a stockpile
  between the crusher and the mill, a buffer between two machines. A diagram
  with no tank says that the works stop whenever either stage does. In truth
  the second runs on from the tank while the first is mended, and the first
  fills the tank again afterwards, if it can make more than the second takes.
- **What they know:** each stage's units, with their lives, repairs and
  capacities; the tank's size and what is in it now; what is asked for.
- **What they want back:** the share of the demand that is delivered with this
  tank, and with one of another size; the level over time; how much of the
  time the tank is empty (the second stage has nothing to work on) and how
  much full (the first has nowhere to put what it makes).
- **How it is solved:** between changes the level moves in a straight line.
  The second stage takes the lesser of its capacity and the demand, the first
  makes all it can, and the tank takes up the difference, until it is empty
  (then the second gets only what the first makes) or full (then the first
  makes only what is taken). So the simulated histories of the components
  (`simulate_timelines`) are followed from change to change, with nothing
  approximated between: the only error is that of the number of histories.
- **Today** (a published example, worked by hand: S. B. Gershwin's line of two
  machines with a buffer, in continuous material, *Manufacturing Systems
  Engineering*, 1994, chapter 3): each machine makes 1 a minute, runs for a
  minute on average before it fails and takes a minute to mend, both
  exponential, and one with nothing to work on, or nowhere to put it, does not
  fail. Let the buffer hold `c`, and let `g` be the density of the level, over
  0 to `c`, in each of the four states of the machines (the same in all four,
  as the four rates are the same). The level falls while the second machine
  alone runs, so it reaches 0 `g` times a minute; the second machine then has
  nothing to work on until the first is mended, and both run with the buffer
  still empty until either fails. In balance the first of these takes `2g` of
  the time and the other `g`; and so at the top. The shares add up to 1, `4gc +
  6g = 1`, and the line makes what the second machine does while it runs, `2gc
  + 2g = (1 + c)/(3 + 2c)`: 0.375, 0.4 and 0.4286 a minute for buffers of 0.5,
  1 and 2, which are the values in M. C. Fu and X. Xie, *Gradient Estimation of
  Two-Stage Continuous Transfer Lines*, University of Maryland T.R. 98-57,
  1998, table 1. With no buffer it makes a third, and with one that never fills
  a half, what one machine does alone. Machines that may fail while they stand
  waiting make less: `(1 + 2c)/(4 + 4c)`, 0.375 with a buffer of 1 and a
  quarter with none, as two units in series.
- **Checks:** that line; drawn lines of several units and speeds, in the long
  run solved from Gershwin's equations written apart, and with fixed lives and
  repairs followed from event to event in exact fractions, one history against
  a demand in steps (`tests/accuracy/crews_buffers.py`); a supply of
  exponential ups and downs against its closed form; stops, a day's demand and
  a backlog worked by hand; a tank of size 0 against the plain delivery.
- **Learned / open questions:**
  - *Does a stage that stands waiting age?* The published lines say not, and
    RePyability's units otherwise age whatever the system does. Both, then:
    ageing as elsewhere unless told not to (`"idle_ageing": False`, the name
    the shutdowns use). A stage that runs slowed ages by the share of its
    capacity that is used, as the published lines have it. That needs
    components of a life and a repair alone: their recorded lives are played
    back at the stage's own pace.
  - *Where it is given.* The failures do not depend on the tank (unless waiting
    units do not age), so a tank is a question asked of a diagram, not a part
    of it: another size is the same histories asked again.
  - *Production made up later* needs nothing new: a tank at the end that starts
    full, its size the most that may be owed.
  - *No exact long run.* For constant rates the level and the units' states
    solve one set of linear equations (the accuracy problem does it), which
    could be a route of its own if someone asks.

### UC-180: "We know the states our power supply can be in and how fast it moves between them. How often is it dark, when is it first dark, what does it cost us, and which of those rates should we work on?"

- **Status.** Built: `MarkovModel`.
- **Who asks, and why.** An engineer who has been given, or has drawn, a
  state diagram of the whole system (IEC 61165): two generators and how
  they are repaired, a protection system that recovers from most faults, a
  plant with a half-load state. There is no diagram of components to draw,
  or the rules are none a diagram has.
- **What they know.** The states; the rate of each move; the states the
  system is up in, or what it delivers in each; where it starts; what an
  hour in a state costs and what a move costs.
- **What they want back.** The share of time in each state and the visits
  to it; the availability at a time, over a mission and in the long run;
  the chance of a first failure by a time, and the mean time to it; the
  cost a year, and its present value; and how far each of these moves with
  each rate.
- **How it is solved.** The chain is the one a `MarkovComponent` has, so
  both rest on `rbd/_markov_chain.py`: the long run and the mean times by
  eliminating a state at a time, the values over time by doubling the
  time, the derivatives by the time spent in the state a move leaves times
  what the move is worth. Nothing is subtracted from a number near it.
- **Today (by hand).** Two generators, each failing every 2,000 h and
  repaired in 200 h by a team of its own; either carries the load. Each is
  down 200 h in 2,200, 1/11 of the time, so both are for (1/11)^2 = 1/121 =
  0.008264. One of the two works for 2 x 1/11 x 10/11 = 20/121 of the time,
  and then the other fails at 1/2,000 an hour: a dark spell every 121/20 x
  2,000 = 12,100 h, of 100 h (two teams at 1/200), with 12,000 h between.
  From both working, the first is after 13,000 h on average: with `m1` from
  one working and `m2` from both, `m2 = 1000 + m1` and `m1 = 1 / (1/200 +
  1/2000) + (10/11) m2`, so `m2 / 11 = 1000 + 181.8`. At 2,000 an hour dark
  and 1,500 a repair, the long run costs 2,000 / 121 + 1,500 x (100/121 /
  1,000 + 20/121 / 2,000) = 16.53 + 1.36 = 17.89 an hour. A
  `RepairableRBD` of the two in parallel gives the availability and the
  frequency; it has no place for a state diagram that is no such pair.
- **Checks.** `test_markov_model.py`: the pair above against these numbers
  and its closed forms over time; ReliaSoft's two generators and NASA
  RP-1348's triad as they are printed; a system that ends in one of two
  states; costs and their present value against integrals done by hand;
  every derivative against exact fractions; three repaired components
  written out as eight states against the diagram; states listed in any
  order. `accuracy/chains.py`: random systems of up to five states against
  the matrix exponential in 150 digits.
- **Learned / open questions.**
  - A long chain listed from its least likely state overflowed: the
    elimination now takes the state that is left fastest first.
  - Mean times between failures of a system that may end in one of several
    sets of states have no one value, and are refused.
  - A time to the next move that is not exponential (a semi-Markov model)
    is not taken: split the state into stages, as the guide says.

### UC-181: "Two switchboards each feed a pump and a fan. When a board is lost, what is on it stops. How often is the station down, and do the pumps have to be repaired too?"

- **Status.** Built: `FunctionalDependency`, given to a block diagram as
  `dependencies=[...]`.
- **Who asks, and why.** An engineer whose diagram shows the pumps and the
  fans, two of each, and looks doubly safe; but pump A and fan A are on one
  board. The board is in two places of the diagram or in none, and what
  its loss does is not one thing: some loads coast on, most just stop, and
  a few (a compressor, a hot furnace) are damaged by it.
- **What they know.** Which components need which (one supply, or one of
  two), each one's own life and repair, and what the loss does to those
  fed: they `"runs"` on (age and are repaired as if nothing had happened),
  they `"stops"`, or they `"fails"` and need repairs of their own.
- **What they want back.** Everything a diagram gives: availability in the
  long run and over time, the first failure, what each component adds, the
  costs. And each component's own numbers: how often the pump itself fails.
- **How it is solved.** For the system, what a component needs is in series
  with it, wherever it is drawn: the supply is a repeated component, and
  its loss is counted once. That is all of it for a non-repairable diagram,
  and for loads that run on. Where a load stops or fails with its supply,
  the two lives are tied together: with exponential lives and repairs the
  tied components are one Markov chain (the crews' chain, given the rules),
  and any others are simulated. The rules are written once, in
  `rbd/dependencies.py`, and both take them from there.
- **Today (by hand).** *The station.* Each pump is down 50 h in 1,050 and
  each fan 100 h in 2,100: 1/21 of the time, both. A board fails every
  4,000 h for 20 h: it is up 200/201 of the time. Loads that run on, both
  boards up: `(200/201)^2 (1 - 1/21^2)^2 = 0.985589`. One board up, its pump
  and its fan both needed: `2 (200/201)(1/201)(20/21)^2 = 0.008980`. The
  station is up 0.994570 of the time; drawn without its boards it would be
  0.995470, and with both boards in series 0.985589.
  *One pump on its board*, the board failing at `s` and repaired at `r`, the
  pump at `l` and `m`. It runs on: `A_s m / (l + m) = 0.947643`, `A_s = r /
  (s + r)`. It stops: the pump fails only while the board is up, and a
  board that fails while the pump is being repaired saves it nothing, so
  both are up `m A_s c / (l + m c)`, `c = 1 + s / (m + r)`: 0.947803, and
  the pump fails 8.30 times a year. It fails with the board: 0.939839, and
  10.29 times a year. *A line of machines that all stop when one does*
  (Barlow and Proschan, 1973): `1 / (1 + the sum of each MTTR / MTTF)`,
  whatever the lives: for these two, 1 / 1.055 = 0.947867.
- **Checks.** `test_dependencies.py`: these numbers; Barlow and Proschan's
  formula with Weibull lives, simulated; crews that take time to come or
  work in shifts, by hand; the simulation against the exact chain, over time
  and in the long run; the order of events at one instant, by hand; units
  dead on arrival, that never fail and that are safe until they have run for
  a time; saving and loading. `accuracy/chains.py`: NASA's fault tree
  handbook's memory units reached through interface units, a published
  system of ten subsystems that stop together, and random diagrams with
  random dependencies, each state's rules written out there a second time
  (`accuracy/tied.py`).

### UC-182: "Either pump is enough, but one alone carries the whole flow and does not last as long. How safe is the pair, really? And what do the cooling fans do for us?"

- **Status.** Built: `Cascade(trigger, dependents, factor)`, given to a
  `RepairableRBD` among its `dependencies=[...]`.
- **Who asks, and why.** An engineer whose diagram has the two pumps
  independent, which is why it says so little time is lost. In the plant the
  one that is left runs at full flow, and fails sooner just when it is
  needed. The same goes for a drive whose fan has failed, or a switchboard
  whose air conditioning is off: it still works, but not for as long. The
  fan is in no diagram, as the system does not need it.
- **What they know.** Which component's loss is felt by which others, and how
  many times as fast those wear while it is down (from the maker's
  temperature or load curves, or the failures counted when it was down).
  Several may have to be down before it matters: two fans of which one is
  enough.
- **What they want back.** All that the diagram gives for components that
  are independent, with this in it, and how much difference it makes.
- **How it is solved.** An hour with the trigger down uses up `factor` hours
  of a dependent's life, whatever its distribution, and what is used stays
  used. For exponential lives the failure rate is `factor` times as high
  meanwhile, and the components tied so are one Markov chain, as for a
  functional dependency; other lives are simulated, each running at the
  speed of the moment, and followed in phases to the first failure. The rules
  are written once, in `rbd/dependencies.py`. The structure does not change:
  what a cascade alone names is of no use to the system.
- **Today (by hand).** *Two pumps*, each failing every 1,000 h and repaired
  in 50, one left alone failing three times as fast: with both up as 1, one
  is down `2 / 20 = 0.1`, and both `0.1 x 0.003 / 0.04 = 0.0075`. Both are
  down 0.0075 / 1.1075 = 0.677% of the time, 59.3 h a year; as independent
  pumps `(50 / 1050)^2`, 19.9 h. They are lost `0.1 / 1.1075 x 0.003 x 8760 =
  2.37` times a year, and 0.79. The first time, from new, comes after
  `(2 l + 3 l + m) / (2 l x 3 l)` = 4,167 h on average (`l` the rate of
  failure, `m` of repair), and 11,500. *A drive and its fan*: the drive
  fails every 2,000 h (40 h to repair) and five times as fast without its
  fan, which fails every 5,000 h (100 h). With `A` and `B` the chance that
  the drive is up with and without the fan, `(l + a + m) A - b B = m b / (a
  + b)` and `(5 l + b + m) B - a A = m a / (a + b)`: up 0.960769 + 0.018196
  = 0.978965 of the time, not 0.980392, and repaired 4.61 times a year, not
  4.29. The first repair comes after 1,881 h on average, not 2,000.
- **Checks.** `test_cascades.py`: these numbers; the times of each failure
  with lives of fixed length, by hand, with a repair, planned work, a supply
  of its own or a crew behind the loss; a load-sharing group's own answers;
  capacities, costs, levers, saving. `accuracy/chains.py`: two published
  load-sharing pairs whose lives are Weibull, and random pairs, one of them
  of any life, to when both have failed, by quadrature; and random diagrams
  with random cascades among their dependencies, exact and simulated, each
  state's rates written out there a second time (`accuracy/tied.py`).
- **Learned / open questions.**
  - The factor is on the speed of the life and not on its hazard. They are
    the same for exponential lives. For others the speed is what a
    load-sharing group and the accelerated-life models fitted to test data
    have, and it says what an hour under load leaves behind.
  - A diagram without repairs takes no cascade, as its results are those of
    independent components; its answer is a `RepairableRBD`'s
    `first_failure_sf` with repairs far longer than the mission.

### UC-183: "Our pumps wear out, and a repair takes what it takes. How likely is it that we lose both this year, and when will we first?"

- **Status.** Built: `first_failure_sf` and `mean_time_to_first_failure` of
  a `RepairableRBD` for lives and repairs of any kind, from new or from the
  units' ages now, in redundant parts of a few units.
- **Who asks, and why.** An engineer with two or three redundant units whose
  lives are fitted Weibull's and whose repairs are a lognormal's from the
  work orders. Availability is not the question: losing all of them once is
  the accident. Told to take exponential lives instead, they get a chance
  that is far off for new units and for old ones; told to simulate, they
  need a thousand million histories to see a chance of 1e-5 to 1%.
- **What they know.** Each unit's life and repair, as fitted; how old each
  is, or since when it has been in the workshop; how many crews there are.
- **What they want back.** The chance that the system has failed at all by a
  time, however small, and the mean time until it does.
- **How it is solved.** The states are those of the repair crews' chain,
  while the system is up. How far each life and each repair under way has
  gone is followed beside them: the one a unit has at the start by its own
  distribution, and those that follow as sums of a few exponentials, as many
  as make it as close as asked (`rbd/_exponentials.py`). Units that are
  alike are counted. The equations are solved a step at a time, each as long
  as the chances allow (`rbd/_any_lives.py`), at one level of closeness after
  another until two agree.
- **Today (by hand).** Two pumps, lives Weibull (50,000 h, shape 1.5), repairs
  lognormal with a median of 24 h and a mean of 28.73 h. Early on a pump
  fails at the rate `h(t) = 1.5 / 50000 (t / 50000)^0.5`, and the other
  within its repair with the chance `28.73 h(t)`: by a year `28.73 (1.5 /
  50000)^2 8760^2 / 50000 = 3.97e-5`, where 3.83e-5 is right, as a pump once
  repaired is new again. Later on each fails once in 45,137 h, and the pair
  once in `45137^2 / (2 x 28.73)` = 35.45 million hours; from new it takes
  35.50 million. From today, with both pumps 40,000 h old, the year's chance
  is 3.34e-4, and 8.76e-4 with one just gone to the workshop.
- **Checks.** `test_first_failure_phases.py`: these numbers; fixed repairs
  near their length, by plain integration; and repair crews, priorities,
  shared causes, dependencies and starts of every kind against the exact
  chains of times made of stages, which the solver is not told of.
  `accuracy/chains.py`: random units of any life and repair beside one that
  fails at random, by transforms; random systems of units that need others,
  against every state of their stages; and closed forms.
- **Learned / open questions.**
  - What a value is held to is itself: a chance of 1e-9 is as close as one
    of a half, since what is lost by a known life is worked out from its own
    distribution and not as one less what is left.
  - A few alike units go a long way (four in seconds); it is different ones
    that multiply. The guide says which sizes work.
  - Not taken: planned tasks and tests, common-cause and standby groups of
    such units, and units dead on arrival in a redundant part. They are
    simulated on request, and bracketed (`first_failure_bounds`).

### UC-200: "You say the hospital's supply is up all but a minute a year. We have had nine line failures. How sure are you?"

- **Status.** Built: `Network.mean_availability_uncertainty`,
  `point_availability_uncertainty` and `mission_availability_uncertainty`.
- **Who asks, and why.** A network planner whose links' lives and repairs
  were fitted to a few records, and who has to defend the availability.
- **What they know.** The network, its repaired links and nodes; for some of
  their models a fit with its covariance, a range for a rate, or a few
  models it could be. Lines of one type share what is unknown.
- **What they want back.** The availability at a time, over a window and in
  the long run, and the range it lies in over the models that the records
  allow.
- **Today (by hand).** Two lines side by side, each failing at `f` an hour
  and repaired in 2 h: both are down `(f / (f + 0.5))^2` of the time. At `f
  = 0.01` that is `(1/51)^2 = 0.000384`; if `f` may be 0.005 or 0.015 for
  both, `(1/101)^2 = 0.000098` or `(3/103)^2 = 0.000848`: the availability
  is from 0.99915 to 0.99990.
- **How it is solved.** The models are drawn as a diagram's are
  (`_repairable_uncertainty`), and one of an element that is not repaired as
  its life. The network's decision diagram does not depend on the models, so
  it is built once, and each draw's values are the network's own, worked out
  with the draw's models.
- **Checks.** `test_network_uncertainty.py`: a bridge with every state
  counted at each draw's models; the closed form over a mission; a network
  that can be drawn, whose draws are its diagram's, for fits, tests, a fitted
  process and Sobol points; units that are not repaired, dead on arrival,
  never failing or safe until an age. `accuracy/networks.py`: random networks
  against the chain of every state.
- **Learned / open questions.**
  - A draw starts from new: a network's elements have no other state at 0,
    so the diagram's `state` is not taken.

### UC-201: "I am not paid for being connected, I am paid for what gets through. Play me the year."

- **Status.** Built (simulated): `Network.availability(demand=)`.
- **Who asks, and why.** A pipeline or grid operator with a contract to
  deliver an amount. The exact distribution says what is met on average; the
  year's shortfall varies, and a large network has too many states for it.
- **What they know.** The network, each line's rating, life and repair, and
  the demand.
- **What they want back.** The mean amount delivered at each time, the time
  at each amount, and the share of the demand met in each history.
- **Today (by hand).** Two lines of 60 each, up 50/51 of the time, for a
  demand of 100: with one down 60 is met, with both none. In the long run
  that loses `0.4 x 2 x (50/51)(1/51) + (1/51)^2 = 0.01576` of it, so
  0.98424 is met; over the first 100 h from new, a little more: 0.98455.
- **How it is solved.** The simulation of a diagram with capacities asks what
  is carried in each state it comes to. A network answers with the maximum
  flow through the elements that are up (`_network_capacity`), so the
  histories and the exact distribution share one definition of what a state
  delivers.
- **Checks.** `test_network_capacity.py`: every state of small networks
  against its least cut, every cut listed; the time at each level and the
  share met against the exact ones; a network that can be drawn against its
  diagram's own histories. `accuracy/networks.py`: random networks.
- **Learned / open questions.**
  - A network that can be drawn is not simulated as its diagram once it has
    capacities. A diagram works out all that its nodes could pass at once: a
    5-by-5 grid of one-way lines had not finished after 100 s, where the flow
    of each state took a second.

### UC-202: "The lines could carry 120. The transformers at the station could not."

- **Status.** Built: a node in a `Network`'s `capacity`.
- **Who asks, and why.** A planner whose limit is a station, not the lines
  that meet at it.
- **What they know.** What each station passes at most, and what each line
  carries.
- **What they want back.** The distribution of what is delivered, as with
  the lines' limits alone, exactly and simulated.
- **Today (by hand).** Two lines of 60 into a station that passes 80, one
  line of 100 out, each line working with chance 0.9: with both lines in, 80
  gets through, and with one, 60. So 80 with chance `0.9^3 = 0.729`, 60 with
  `2 x 0.9 x 0.1 x 0.9 = 0.162`, and nothing otherwise.
- **How it is solved.** The node is split into the side that its links reach
  and the side that they leave, joined by an arc of its capacity, and the
  maximum flow is found as before. A link that works both ways and meets
  such a node becomes an arc each way: a flow both ways at once is no more
  than one of the two less the other.
- **Checks.** `test_network_capacity.py`: every state of small networks
  against the least total of links and nodes whose loss parts the terminals,
  every set tried, in fractions. `accuracy/networks.py`: the same of random
  networks.
- **Learned / open questions.**
  - A node may share a link's name where it cannot fail. Its capacity is
    then the link's, as it was before nodes had any.

### UC-203: "Line 4 is out until spring. What gets through without it?"

- **Status.** Built: `working_nodes=` and `broken_nodes=` in the capacity
  methods.
- **Who asks, and why.** An operator with a line out for a long time, or one
  who asks what it would be worth never to lose a line.
- **What they know.** The network, and which links and nodes are held.
- **What they want back.** The distribution of what is delivered with them
  held, at a time, over a window and in the long run.
- **Today (by hand).** Lines of 60 and 40 side by side, each up 50/51 of the
  time: with the 60 out, 40 for 50/51 of the time. With it never failing,
  100 for 50/51 of the time and 60 for the rest.
- **How it is solved.** A held element's chance of working is 1 or 0 at every
  time. The states that matter are the ones already found.
- **Checks.** Every state enumerated with the held elements certain; the
  closed forms above; `accuracy/networks.py`.
- **Learned / open questions.**
  - The arguments have the names a diagram's methods give them, though a
    network's are links as well as nodes.

### UC-204: "The alarm goes round 150 stations. What is the chance that every one of them hears it?"

- **Status.** Built: `Network(directed=True, terminals="all")`.
- **Who asks, and why.** Whoever designs a broadcast or a one-way feed to
  many places. The network was refused for its number of nodes, however
  simple it was.
- **What they know.** The links, which way each works, and each one's chance
  of working or its life and repair.
- **What they want back.** The chance that every node is reached, exactly.
- **Today (by hand).** 150 stations, each called by the centre and by the
  station before it round a ring; a call from the centre fails 2 times in
  100, one from a neighbour 30. Every station hears where each has one link
  in that works, but for the ring's own links alone going round and round:
  `(1 - 0.02 x 0.3)^150 - (0.02 x 0.7)^150 = 0.4055`.
- **How it is solved.** Two things made the decision diagram follow more
  nodes than it had to. A terminal not reached yet was followed until it was,
  though another terminal not reached yet leads to it, and must be reached
  itself: it is now dropped. And the links were decided in one order: now in
  the one of a few that follows the fewest nodes, counted before the diagram
  is built, with that order to fall back on, so no network that was answered
  is refused.
- **Checks.** `test_network_directed.py`: every state of small networks
  enumerated in fractions, for the links in any order; the closed form of
  the ring and of 300 branches side by side; a long network fed in the middle
  against the undirected one, whose diagram is another.
  `accuracy/networks.py`.
- **Learned / open questions.**
  - Dropping the terminals mattered more than the order: with a ring of 30
    nodes and links 3 ahead, 172,659 states became 2,546 in the same order.
  - What is left grows with the width. A ring of 200 with links 7 ahead is
    still refused, in every order tried: the links that close the ring are
    open to the end, and with the seven beside the front they make 13 nodes
    whose reaching of each other a state must say.

### UC-205: "We are starting up with a new pump and a new spare on the shelf, and a fitter for each if both go. How much flow do we lose in the first year?"

- **Status.** Built: `RepairableRBD`'s values over a window for a cold
  `"standby"` pair with no `repair_crews` limit.
- **Who asks, and why.** Whoever plans the first year of a new line. The
  long run says 8 hours down in 1,000, but a new pair does not fail in its
  first months, and the first failures then come together.
- **What they know.** The pump's life and its repair time, fitted, of any
  shape; whether the changeover can fail; that two repairs can go on at once.
- **What they want back.** The chance of no flow at a time, the share of
  the year without flow, the stops and the repairs to pay for.
- **How it is solved.** The pair starts afresh each time a pump fails with
  the other ready (`_standby_cycle`'s renewal equation). Between two such
  times both may be in repair by turns: that part is followed from one start
  of a pump to the next, by the time the other has left of its repair
  (`_standby_both_cycle`). The rest of the equation is the one that is used
  for one repair at a time.
- **Today** (by hand). A pump that fails every 1,000 h at a steady rate,
  repaired in 100 h on average at a steady rate, 50 h after the start: two
  failures in turn are due by then with the chance `1 - e^-x (1 + x)`, `x =
  0.05`, 0.00121; less those already repaired. The chain of three states
  gives 0.00075. In the long run the pair is down for `r^2 / 2 / (1 + r +
  r^2 / 2)`, `r = 0.1`: 0.00452, six times as
  often as at 50 h.
- **Checks.** `test_standby_both_window.py`: the chain of steady rates, from
  minutes to 100 lives; two lives in turn by hand, before any repair is over;
  the simulation; the long run. `accuracy/standby_pairs.py`: random pairs
  whose lives and repairs are up to 60 stages, some dead on arrival or never
  failing, their switch failing or not, against every state followed; and
  pairs whose lives have a guaranteed time, just after each multiple of it.
- **Learned / open questions.**
  - Lives with a guaranteed time start to fail together again after each
    multiple of it, from nothing: each of those times needs a grid as fine as
    the start of the first year does. With a fitter each and units dead on
    arrival too this is not told apart, and it warns.
  - Following the time a repair has *left* loses no digits where a repair is
    long; the time it has run so far did.
  - The chance that a cycle ends must not be cut off at 0 where rounding
    takes it just below: a share of 0.00006 a cycle grew to 0.8% in 90
    lives.
  - A fixed life or repair time is refused (its failures fall at exact
    times), and simulated. (A fixed repair with one fitter: UC-115.)

### UC-206: "Our spare pump is piped in and turning over, so it wears too, and we have one fitter. What does the first year look like?"

- **Status.** Built: `RepairableRBD`'s values over a window for a
  `"standby"` pair with a `"dormancy_factor"` above 0, a sure switch and
  `repair_crews=1`.
- **Who asks, and why.** Whoever asks UC-205 of a spare that is not on a
  shelf. Two pumps started together wear together, so the first bad spell
  comes sooner than the long run, or a cold spare, would say.
- **What they know.** The pump's life, the pace the spare ages at beside one
  that works, the repair time; that failures wait for the one fitter.
- **What they want back.** The chance of no flow at a time, the share of the
  year without flow, the stops, and the repairs, the spare's among them.
- **How it is solved.** From when one pump runs as the other's repair starts,
  the other is on its own until the first fails: mended, waiting, failing as
  it waits, mended again. How that ends depends only on how long the first
  ran (`_standby_warm_window`). So the pair is followed from one such run to
  the next, by its length, and through the times down between them.
- **Today** (by hand). A pump that fails every 1,000 h at a steady rate in
  use and half as often as it waits, no repair over yet: the first of the two
  to fail does at 1.5 in 1,000 h, the other after it at 1. By 50 h both have
  with the chance `1 - (1.5 e^-0.05 - e^-0.075) / 0.5` = 0.0018, against
  0.0012 for a cold spare.
- **Checks.** `test_standby_warm_window.py`: the chain of steady rates; the
  first hours by hand; lives and repairs of 24 stages against every state
  followed; the simulation; the long run by its own method.
  `accuracy/standby_pairs.py`: random pairs, cold to hot, some dead on
  arrival or never failing.
- **Learned / open questions.**
  - What a run ends in must add up to one, however it is rounded: 0.06% of
    the runs lost was 0.5% of the pair in 100 lives.
  - Runs that all begin at one time (at 0, or soon after two units dead on
    arrival) are followed at every time, not by cells of their length.
  - A life with a time that it cannot end before has the pair's first
    failures begin at an instant, which the cells of a run's length blur: 1%
    for some hours after it. The solutions do not agree there, and it warns.
  - A switch that can fail is left to the simulation over time: after a failed
    switch the spare goes on ageing from where it was, which is a second number
    to follow. (A crew each: UC-114.)

### UC-207: "The changeover to the spare fails one time in ten. We have the men to mend both pumps at once. How often are we without flow?"

- **Status.** Built: the long-run values of a warm `"standby"` pair with a
  `"switching_probability"` below 1 and no `repair_crews` limit.
- **Who asks, and why.** Whoever weighs a better changeover against a better
  pump. With one fitter this was worked out, and a cold spare's was too; only
  the pair of both was left to simulate.
- **What they know.** As in UC-206, with the chance that a changeover works.
- **What they want back.** The share of the time without flow, the stops a
  year and the repairs to pay for.
- **How it is solved.** `_standby_warm_both` follows a pair by the life its
  running unit has used as a repair starts, and by what is left of the
  other's repair as a unit starts. A changeover that fails adds a third: a
  unit that starts beside a spare that has waited, by the life that the spare
  has used.
- **Today** (by hand). Take steady rates, a pump that fails every 1,000 h,
  running or waiting, repairs of 1,000 h, and a changeover that never works.
  The pair runs beside a ready spare (`A`) or one in repair (`B`), or is down
  beside a ready spare (`C`) or with both in repair (`D`). In units of 1,000
  h, `A` goes to `B` and to `C`, `B` to `A` and to `D`, `C` to `A` and to
  `D`, each at a rate of 1, and `D` to `B` at 2. What goes in goes out: `2 A
  = B + C`, `2 C = A` and `2 D = B + C`, so they are as 2, 3, 1 and 2: down
  3/8 of the time, with a stop at each failure in use, 5/8 every 1,000 h.
- **Checks.** `test_standby_warm_both.py`: the chain of steady rates, for
  changeovers from never to nearly always; lives and repairs in stages, some
  dead on arrival, against every state followed; a changeover that hardly
  fails against a sure one; the simulation. `accuracy/standby_pairs.py`:
  random pairs of every kind in the long run.
- **Learned / open questions.**
  - The spare may fail while the pair is down for its changeover. Its repair
    starts then, with the pump's some way on: that is a time down as after two
    failures, but no second stop.

### UC-114: "Both our pumps were installed together and the spare turns over all the time. If both go down we have a fitter for each. What does the first year look like?"

- **Status.** Built: `RepairableRBD`'s values over a window for a `"standby"`
  pair with a `"dormancy_factor"` above 0, a sure switch and no `repair_crews`
  limit.
- **Who asks, and why.** Whoever asks UC-206 with a second fitter on call: is
  the second one worth having in the first year, before the pumps are out of
  step?
- **What they know, and want back.** As in UC-206.
- **How it is solved.** With a fitter each, nothing that one pump does matters
  to the other while it is known what the one does: it works until it fails, or
  it is in repair until that ends. The other is then a pump on its own, which
  fails and is mended in turn. So the pair is followed from one such time to
  the next, by how long it is, in four kinds: a run, and a repair, with the
  other's repair just begun or the other new (`_standby_warm_both_window`). The
  parts are those of UC-206.
- **Today** (by hand). Until a first repair is over a second fitter changes
  nothing: UC-206's 0.0018 at 50 h, of pumps that fail every 1,000 h in use and
  half as often as they wait. With hot spares at steady rates the pumps are two
  on their own: with repairs of 100 h on average each is down at `t` with the
  chance `(1 - e^(-0.011 t)) / 11`, and the pair with its square, 0.00153 at 50
  h.
- **Checks.** `test_standby_warm_both_window.py`: a hot pair against its two
  units on their own, of any lives; the first hours by hand; lives and repairs
  in stages against every state followed; the simulation; the long run by its
  own method; never worse than one fitter. `accuracy/standby_pairs.py`: random
  pairs, warm and hot, some dead on arrival or never failing.
- **Learned / open questions.**
  - What a repair of a small part of a step leaves is read between the grid's
    points by cubics: on a line it is out by as much as the step, which the
    halving does not see as it should.
  - A life that cannot end before some time, a switch that can fail, and fixed
    times are as in UC-206.

### UC-115: "The workshop takes twelve days to turn a pump round, every time, one at a time. We have one spare on the shelf. When in the first year are we without flow?"

- **Status.** Built: `RepairableRBD`'s values over a window for a cold
  `"standby"` pair with `repair_crews=1` and a repair of a fixed length (an
  `ExactEventTime`, or a fixed `crew_delay` and one).
- **Who asks, and why.** Whoever has a turn-round time from a contract and no
  spread for it. A repair drawn about the same mean says something else: the
  pair is down as a second pump fails within the twelve days, never after them.
- **What they know, and want back.** As in UC-205, the repair one number.
- **How it is solved.** As with any repair, one at a time (`_standby_cycle`): a
  repair is only asked for its distribution. What changes at its end changes
  all at once, so the grid's points fall there; and where many units fail soon
  after they start, what follows each end is told apart on a grid of its own,
  as what follows the lives' guaranteed time is.
- **Today** (by hand). Pumps that fail every 1,000 h at a steady rate, 288 h a
  repair. Until 288 h no repair is over: the pair is down at `t` with the
  chance of two failures in turn, `1 - e^-x (1 + x)`, `x = t / 1000`: 0.0341 at
  288 h.
- **Checks.** `test_standby_fixed_repair.py`: by hand; the Laplace transforms
  of what follows each repair (`accuracy/waves.py`); the simulation; the long
  run by its own quadrature. `accuracy/standby_pairs.py`: random pairs, repairs
  from a hundred-thousandth of a life to three.
- **Learned / open questions.**
  - What goes on until the end of a repair, taken as what always goes on less
    what does from then on, keeps the end sharp but cancels: an outage of 1e-12
    was lost in it. It is only done where the lives' density has no bound.
  - Units dead on arrival make the pair's values jump at every multiple of the
    repair: refused, and simulated. So are a fitter each and an ageing spare.

### UC-210: "The round this morning found the feed pump degraded. What does that do to the month?"

- **Status.** Built: `NodeState(state=)`.
- **Who asks, and why.** The planner of a line in which one component is a
  `MarkovComponent`: it works, runs degraded (and is put right, or fails) or
  is failed. Its state is seen on a round. The other components have a
  `NodeState`; this one was refused one, and the way out, building it again
  with another `start=`, cannot start it in a state from which another is
  never reached, and changes the diagram to say what today is.
- **What they know.** The state's name. Not how long it has been in it,
  which says nothing: its moves are at constant rates.
- **What they want back.** What every analysis from a state gives: the
  availability, the failures, the costs, the capacity and the first failure
  from now, exact and simulated.
- **Today** (by hand). Degraded at 0.05 an hour, put right at 0.2, failing
  from degraded at 0.1 and repaired at 0.4. The mean time to its failure is
  `w` from working and `m` from degraded: `w = 20 + m` and `m = 1 / 0.3 +
  (2 / 3) w`, so `m = 50` and `w = 70` hours.
- **How it is solved.** The chain from another distribution at 0 (the named
  state for sure): the exact curves, the first failure's chain and the
  simulation's `_MarkovUnit` all take it from `MarkovComponent._starting`.
  Whether the component is up at 0 is worked out once, where the states are
  checked (`_placed`), so whatever asks a state's `alive` is told right.
- **Checks.** `test_markov_in_diagrams.py`: each state's values against
  matrix exponentials and the means above; every analysis to the last bit
  against the component built with that `start=`; beside a repair crew
  against the crew's chain written out; the simulation against the chain;
  a sharded run and plain data with states named by pairs.
  `accuracy/markov_nodes.py`: random chains from a random state against the
  matrix exponential in 150 digits.
- **Learned / open questions.**
  - Any other field with a state is refused: an age or a time down says
    nothing of a chain, and a planner who gives one has another model in
    mind.
  - A state that is not known for sure is not taken here (a chance of each
    is what `start=` takes).

### UC-211: "The seal beside that pump is replaced at an age. Which age is cheapest for good, with money at 8% a year?"

- **Status.** Built.
- **Who asks, and why.** The engineer who chooses a replacement age by the
  equivalent annual cost in a line with a `MarkovComponent`. The choice was
  refused: the component has no renewal cycle, which the others' discounted
  costs are worked out from.
- **What they know.** The seal's life and prices, the pump's states, rates
  and prices (a failure's, an hour down's), the discount rate.
- **What they want back.** The cheapest age and what the whole line costs a
  year, for ever, discounted.
- **Today** (by hand). A pump of two states, failing at `lam` and repaired at
  `mu`, from up, at a rate `r`: its discounted time down is `D = lam / (r (r
  + lam + mu))` and up `1 / r - D`, so its cost as a steady one is `r (c lam
  (1 / r - D) + d D)`. With 0.02, 0.5, `r = 0.01`, `c = 40` and `d = 7`: `D =
  3.7736`, up `96.2264`, and `0.01 (76.981 + 26.415) = 1.03396` an hour.
- **How it is solved.** The time in each state, each moment counted for
  `exp(-r t)`, is the time in it before the chain is ended at the rate `r`
  wherever it is: one linear system, solved by eliminating a state at a time
  (`_markov_chain.stays`, which `MarkovModel` discounts with too). Each
  state's time costs its failures' rate times their price, and its hours
  down.
- **Checks.** `test_markov_in_diagrams.py`: the closed form above; a rate
  that all but vanishes against the long-run cost rate; `expected_npv` over
  a horizon at which the rest is worth `exp(-40)`, from each state.
  `accuracy/markov_nodes.py`: random chains against linear equations in 150
  digits, beside a pump replaced at an age in closed form.
- **Learned / open questions.** `expected_npv` takes a finite horizon for
  every diagram; a present value for ever is the equivalent annual cost over
  the rate.

### UC-212: "Every failure of that pump takes a seal kit. How many a year, and how many on the shelf?"

- **Status.** Built.
- **Who asks, and why.** The stores: one kit for each failure, a lead time to
  get another.
- **What they know.** The pump's states and rates, the fleet, the lead time,
  the share of demands to meet from the shelf.
- **What they want back.** The distribution of the number used over a
  horizon, and the stock.
- **Today** (by hand). A pump that fails at 0.02 an hour from each of two
  working states, repaired at once, uses a Poisson number: over 100 hours, 2
  on average, none with a chance of `exp(-2) = 0.1353`.
- **How it is solved.** The count goes beside the chain's state: a failure
  adds one. The chances of each number over a span, from each state to each,
  are followed over a span twice as long at each step
  (`_markov_chain.counts`), nothing being subtracted, so a chance of 1e-15
  keeps its digits. The demand is counted from the component's start; a
  lead time's at a random time from the long run; and before a demand from
  the states a failure leaves it in, as failures seen from one of them are
  alike in either direction of time.
- **Checks.** Matrix exponentials of the chain with its count written out;
  the Poisson pump to 1e-6 of chances of 1e-10; the simulation's own count;
  shelves pooled with another component's; `accuracy/markov_nodes.py`.
- **Learned / open questions.** A shelf in the simulation is refused: the
  rates take in any wait for a part, which is a state of its own. So where
  the demand in a lead time is large, the stock stays the approximation, and
  its `reason` says so.

### UC-213: "We are two years into the plan. The log says when the pump was down. What is the rest worth?"

- **Status.** Built.
- **Who asks, and why.** Whoever has UC-21 with a `MarkovComponent` in the
  line.
- **What they know.** The log, up and down, and the state it was last seen
  in.
- **What they want back.** What UC-21 gives: the variance so far, and the
  rest from the states now.
- **Today** (by hand). A failure on the log at 40 and two hours down at 7 an
  hour: 54 so far.
- **How it is solved.** The log names the state at its end
  (`Timeline(end_state=)`), and the rest starts there (UC-210). A log that
  leaves it down in its only failed state, or up in its only working one,
  says enough. Any other is refused, naming the two ways out.
- **Checks.** The log above; the rest against the expected failures and time
  down from the named state; what is given in `state=` against the same
  named in the log; a name that contradicts the log refused.
- **Learned / open questions.** The states in between are not asked for: no
  price depends on them.

### UC-214: "Degraded, the pump gives 60%. It fails now and then, and the repair takes about a day. How long are we at 100, 60 and nothing?"

- **Status.** Built.
- **Who asks, and why.** A planner who knows a pump's states up to its
  failure, and its repairs as a distribution of times: not one rate, as a
  chain's own way back has.
- **What they know.** The states, the rates between them, what the pump gives
  in each, and the repair times.
- **What they want back.** The share of time at each capacity, at a time,
  over a window and for good.
- **Today** (by hand). It degrades at 0.05 an hour, is put right at 0.2 and
  fails at 0.1. Before a failure it is `w = 20 (1 + 0.2 d)` hours at 100 and
  `d = 0.05 w / 0.3` at 60: 60 and 10. With repairs of 2.5 hours on average,
  the shares are 60, 10 and 2.5 in 72.5: 82.76%, 13.79% and 3.45%. A
  `DegradingNode` had stages in a row alone, never put right.
- **How it is solved.** As a `DegradingNode`'s stages are: the renewal
  equation says when units start, and the chain how likely each state is at
  an age (`stage_probabilities`) and what share of a life it takes
  (`stage_fractions`).
- **Checks.** `test_markov_in_diagrams.py`: repaired at a constant rate it is
  one chain, whose matrix exponential gives the capacity at times, over a
  window, in the long run and from an age; every kind of component that a
  repair does not start again refused. `accuracy/markov_nodes.py`: random
  lives of two to four working states.
- **Learned / open questions.**
  - A state left in a thousandth of the life was 2% off in its small share:
    the later units' chances of a state were taken at the grid's points, and
    are now integrated over its cells.
  - A life may fail at one rate from each state it works in. It is then
    exponential, and takes routes made for lives with no stages (the repair
    crews' chain): these refuse its capacities by name.

### UC-215: "The mean I have. I want the bad years, and a hundred thousand of them take the evening."

- **Status.** Built.
- **Who asks, and why.** Whoever wants the spread of a line's costs
  (`cost`, `npv_distribution`) or of the flow it delivers
  (`availability(demand=)`) and has one `MarkovComponent` in it: the whole
  diagram then ran in Python.
- **What they know.** The diagram, and the seed of a run they have.
- **What they want back.** The same numbers, to the last bit, sooner.
- **How it is solved.** A move is one event of the compiled loop's heap, as a
  failure or a restoration at its instant; its time and its next state are
  one draw each of the component's own two streams, in the Python loop's
  order. With a capacity in each state, the capacity's trace holds the state
  in bits beside the components up.
- **Checks.** `test_simulation_engines.py`: the two engines to the last bit,
  held, antithetic, on threads, to a tolerance and by cut sets, on systems
  with priced components, crews, a nested diagram, a standby group and tests;
  their histories; and capacities by state, one of them unlimited.
- **Learned / open questions.** One that may start failed, or that starts in
  a named state, is left to the Python loop: the compiled one starts from
  arrays that say each component is up.

### UC-220: "Each of the two pumps is replaced every 4,000 hours. How long until we lose both at once?"

- **Status.** Built.
- **Who asks, and why.** Whoever answers for a plant that a redundant pair
  keeps up, and for whom the first time that both are down is the one that
  counts: the availability says how often in the long run, and not how long
  they have.
- **What they know.** The pumps' lives and repairs, the plan (at an age or on
  dates), and how long a replacement takes one off line.
- **What they want back.** The chance of no such failure by a time, and the
  mean time to it.
- **Today** (by hand, mended at once or not at all). One pump alone, replaced
  in no time at the age `T`, lasts to `t` with the chance `R(T)^n R(t - nT)`,
  and `integral of R to T / F(T)` on average. Of two, mended in a mean time
  `r`, the first pump to fail is joined by the other with a chance of about
  `r h(a)`, `h` the hazard at the age they share: `2 r` times the integral of
  `f h` over `[0, T]` in each interval. With lives of 20,000 h and shape 3,
  `T` = 4,000 h and `r` = 30.7 h that is one in a million intervals, of 4.1
  billion hours. Off line for `D` = 8 h each, not together, one more way in:
  each fails while the other is out, but only once their dates have parted.
- **How it is solved.** Between two dates the system is a Markov chain, every
  life and repair under way in a few stages; on a date each state goes at once
  to another. The unit that has not failed since the start keeps its dates,
  and one put in after a failure is replaced as its life reaches the age, a
  second way out of its stages. Dates that repeat together make a cycle, whose
  matrix is doubled for a time far ahead, and summed for the mean.
- **Checks.** `test_first_failure_dates.py`: closed forms, a unit followed
  cell by cell of its ages, a Markov chain written out, the simulation on 25
  systems. `accuracy/first_failures_on_dates.py`: every state of random
  systems followed.
- **Learned / open questions.**
  - Planned work is no failure, even where it takes the system down: so work
    that takes time ties every part of the system to the rest, as what fails
    while it is off line for another is no failure of the system.
  - A unit put in after a failure reaches its age at a time as spread as its
    failure was, but for a sharp edge: none fails before the unit is put in
    and many just before a replacement. The stages blur it, so a time asked
    for just after such an edge may not settle to 0.1% where the work takes
    time, though the mean does. It is refused then.
  - Three units each replaced at their own age, in time, take more states than
    are worth working out.

### UC-221: "The trip has two channels, each tested every year. How long until a year in which it would not have worked?"

- **Status.** Built.
- **Who asks, and why.** The owner of a protection, for whom the first time
  that it is down unseen is a year in which nothing stood behind the process.
- **What they know.** The channels' lives, when each is tested, how long a
  test takes and what share of the failures it finds, and how often a full one
  is done.
- **What they want back.** As in UC-220.
- **Today** (by hand). Both failing at random at the rate `lambda`, tested
  together and mended at once, each year is a new start: both fail in it with
  the chance `q = (1 - exp(-lambda T))^2`, so it lasts `n` years with the
  chance `(1 - q)^n`, and the mean is the integral of
  `1 - (1 - exp(-lambda t))^2` over a year, over `q`. At one failure in 50,000
  h and 8,760 h between tests: `q` is 0.0258, 10 years pass without one with
  the chance 0.770, and the mean is 336,000 h.
- **How it is solved.** As UC-220. A failure waits for the next test, or for
  the next full one, which is settled as it fails: one chance for all that a
  shared cause fails.
- **Checks.** The above, to the last digits; channels that wear, over how many
  years old each is, every outcome of each year followed by hand; tests that
  miss, take time and are staggered, against a Markov chain written out.
- **Learned / open questions.** A channel off line for its test, its partner
  failed unseen, leaves the trip down by planned work: no failure, as the
  simulation has it, though the process stands as bare.

### UC-222: "The duty pump has a standby. How long until neither runs?"

- **Status.** Built, from new.
- **Who asks, and why.** Whoever answers for the first loss of flow, where the
  availability and how often it is lost in the long run were worked out
  already.
- **What they know.** The pumps' lives and repairs, how the spare ages, the
  chance that the changeover works, and how many are repaired at once.
- **What they want back.** The chance of no loss of flow by a time, and the
  mean time to the first.
- **Today** (by hand). A cold pair, a repair at a time: after the first pump
  has failed, each later one lasts longer than the other's repair with the
  chance `p = P(X > R)`, or the flow is lost with it. So the mean is
  `E[X] + E[X] / (1 - p)`: the first life, and as many more as it takes. With
  lives and repairs at the steady rates `l` and `m` that is
  `1 / l + (l + m) / l^2`, as the pair's Markov chain has it.
- **How it is solved.** Each life and each repair in a few stages, the group's
  Markov chain with its stages (`_standby_stages`), a part of the first
  failure's chain as a component is.
- **Checks.** `test_first_failure_groups.py`: the above, the simulation.
  `accuracy/standby_groups_that_wear.py`: every state followed.
- **Learned / open questions.** From the long run (`state="stationary"`) it is
  refused: the state then is of units part way through their lives and repairs
  given that the group works, and a queue for the crews as well.

### UC-223: "Three pumps, of which two must run, and the third is on the bench. How often are we short?"

- **Status.** Built, for units of any lives and repairs, up to three or so.
- **Who asks, and why.** The operator of a plant with an installed spare for
  several duties, the commonest arrangement there is after the pair.
- **What they know.** As in UC-222, and how many must run.
- **What they want back.** The share of the time short of a pump, how often
  that starts, and each over a window from new.
- **Today** (by hand). At steady rates, a cold spare and a crew each, the
  number failed goes from 0 to 1 to 2 at the rate `2 l`, on to 3 at `l` (the
  one that is left runs on), and back at `m`, `2 m` and `3 m`. With
  `r = l / m` it is 0, 1, 2 or 3 as `1`, `2 r`, `2 r^2` and `2 r^3 / 3` are to
  their sum, and short at the last two. Pumps that wear fail less at random, so theirs is
  less where the repairs are short beside the lives.
- **How it is solved.** As UC-222, by the chain's balance in the long run and
  its matrix's powers over time. Alike units are counted, so that three take
  hundreds of states and not tens of thousands.
- **Checks.** `test_standby_stages.py`: the chain of steady rates, to the last
  digits; the pairs' own methods; a chain that tells every unit apart; the
  simulation, on groups of two to four, cold and warm, with one crew and more,
  with a switch that can fail and with a load that is shared.
- **Learned / open questions.**
  - A small chance soon after new is of units that fail young, which stages
    fitted to a whole life follow badly: so they are fitted to what a life does
    by the time asked for, one stretch of time after another.
  - What a repair has left matters by more than its mean, as the units that run
    meanwhile wear: three moments of it are kept.
  - Four units of lives and repairs of any kind take more states than are
    worth working out. A unit dead on arrival would be one more failure at the
    instant of another, and is refused, as is a life of a fixed length.

### UC-224: "The standby's changeover valve may stick. What does the first year look like?"

- **Status.** Built, by UC-223's chain.
- **Who asks, and why.** Whoever had the pair's long run with that valve, and
  its first year with one that never sticks, and not both.
- **What they know, and what they want back.** As in UC-223.
- **Today** (by hand). At steady rates, a chain of the pumps ready, one under
  repair, one under repair with the other still waiting (the valve stuck, the
  flow lost), and both under repair.
- **How it is solved, and the checks.** As UC-223: the chain has the stuck
  valve as a place of its own, which a repair leaves.
- **Learned / open questions.** Within 0.1% of the simulation and the chain of
  steady rates, so no method of the pair's own was needed.

### UC-230: "The south flies its aircraft twice as hard as the north. Why does the stock say they are alike?"

- **Status.** Built: a part's `"demand_rate"` by base, and its
  `"demand_factor"`.
- **Who asks, and why.** UC-74's planner (UC-76 left it open): a base that
  works its systems harder asks for more of every part.
- **What they know.** UC-74's, and how hard each base works its systems
  beside the rest, or each base's own failures per system.
- **What they want back.** UC-74's.
- **How it is solved.** UC-74's sums take each base's demand already, so
  only `m_j = N_j x rate x factor_j` changes. The factor multiplies the rate
  that the diagram's lives give (or the `"demand_rate"`): a unit run twice as
  hard is replaced twice as often.
- **Today** (by hand). UC-74's fleet, the south at twice the north: the
  pumps' depot has `(12 + 16) / 2000 x 0.7 x 600 = 5.88` in repair and not
  4.2, and with nothing held the south waits for `16 / 2000 x (0.3 x 48 +
  0.7 x 672) = 3.8784` pumps, twice what it did. The stock for 95% (246,000)
  then gives 0.8733, the south 0.7845.
- **Checks.** The numbers above; every value again from the model written out
  term by term with each base's systems counted by how hard they are worked;
  a front against a search of every stock; the same for every base against
  one number, equal in full; a base that asks for none, alone, in a pool and
  with emergency orders. `accuracy/spares.py`, `bases_worked_harder`.
- **Learned / open questions.** For 95% the fleet needs 332,000, and so it
  does with both bases at the average, 1.4. But that stock is then in the
  wrong place: it leaves the south at 0.9047.

### UC-231: "We are buying the first spares for a new base. It says that it cannot be done by availability."

- **Status.** Built.
- **Who asks, and why.** UC-75's planner, for a base so short of two parts
  that every system waits for both. One more of either then brings none back,
  and the front by availability, which takes one part's spares at a step,
  ended with an error.
- **What they know, and want back.** As in UC-75.
- **How it is solved.** Where no one part's spares gain anything, the front
  takes a step of several parts at once. Take the parts one at a time with
  the others all there: the logarithm of a base's availability is the sum of
  theirs where every part is needed, so the best way on for that base is
  marginal analysis on the logarithms, from the first stock at which it is up
  at all. The step goes to the stock along that way which gains the most
  availability per unit of spend, within the budget and no further past the
  target than it must.
- **Today** (by hand). Two systems, two parts at 1 each, each Poisson with
  mean 3 in repair. A place holds one with chance `1 - EBO(s) / 2`: 0 with
  one held, 0.3755 with two, 0.6639 with three, 0.8403 with four. Its square
  over the `2 s` spent is greatest at four of each: 8 spent, 0.7061.
- **Checks.** The numbers above; forty drawn fleets against every stock; a
  pair, modules, emergency orders, pools and cannibalising.
- **Learned / open questions.**
  - The step of several was first taken only once no one part's step was left,
    so that a base which was up had everything spent on it first. It is now
    weighed from the start wherever a base is never up. Each step is the best
    for its money, which is no proof of the whole (UC-238 has how far off).
  - A step of several is a long one. Taken at once it left nothing listed at the
    spends that it passed, where the front was up to 0.39 worse than before, so
    the steps of one part that cost less are listed on the way to it. The share
    of a front's points that are the best does not show this: the front must be
    compared at every spend. On 1,328 drawn fleets of two or three bases,
    at 34,528 spends, it is now better than steps of one part alone at 874, by
    0.26 on average, and worse at 41, by 0.06 at most.
  - Weighing the two by what they gain per dollar was worse than running the
    steps of one part as far as the step of several costs, and comparing there
    (317 of 400 budgets the best and not 330, 0.21 short at most and not 0.09).
  - Ten bases and ten parts, one base so short, take 11 s and not 5; five and
    six, two so short, 6 s and not 1.7. With none it takes what it did.
  - One base alone that starts so, whose systems need every part, has the front
    by the logarithm (UC-234), which is sure.
  - The first spares at a base gain it nothing and the next ones do, so the
    spares of one part must not be shared out one at a time between bases:
    every split is now weighed. Fronts by availability of one part, which are
    promised to be the best, were up to 0.015 short for want of it.

### UC-232: "We have four aircraft. When one is down for a pump it is not wearing out another. Is your stock counting pumps for aircraft that are not flying?"

- **Status.** Built: `waiting_demand="part"` or `"system"`, by default
  `"full"`.
- **Who asks, and why.** UC-74's planner with a small fleet or few spares.
  METRIC's demand goes on however many systems wait, which overstates it.
- **What they know, and want back.** As in UC-74.
- **How it is solved.** A base's demand for a part is that of its places that
  do not wait. Where parts come back independently, a pipeline's chances are
  then the old ones, each times the share of places still asking at every
  smaller number: `p(k) c(0) ... c(k - 1)`, `c(j) = 1 - (j - s)+ / P`. That is
  a machine repairman's formula, exact whatever the repair times'
  distributions. Behind a depot with stock the same is taken of VARI-METRIC's
  pipeline. The depot's demand rests on how much less every base asks for, and
  that on the depot: repeated until it stays. For a system that asks for
  nothing while it is down, each part's demand is also that of the systems that
  wait for no other part, which is found the same way.
- **Today** (by hand). UC-74's north with nothing held, for pumps alone: 12
  systems and a load of `(0.3 x 48 + 0.7 x 672) / 2000 = 0.2424` each. A
  system is up `1 / 1.2424 = 0.8049` of the time, where METRIC has `1 - 0.2424
  = 0.7576`.
- **Checks.** `test_spares_waiting_demand.py`: the machine repairman's closed
  form; `spares_stock`'s shelf at one site; nothing at the depot, every base
  by its closed form; a pair by hand; twelve bases behind a depot with stock
  and twelve with two parts against every state of their chains; ten finite
  fleets of each kind simulated. `accuracy/spares.py`,
  `bases_that_ask_for_less_as_they_wait`.
- **Learned / open questions.**
  - At UC-74's stock for 95%, 0.9578, it is 0.9618 with `"part"` and 0.9648
    with `"system"`: the backorders are 10% and 18% fewer. For 95% `"system"`
    needs 218,000, not 246,000. With nothing held 0.5631 becomes 0.6161 and
    0.6565.
  - A fixed point on each base's mean demand alone (its pipeline then as
    METRIC has it) was tried first. It was off by 0.002 on average and 0.010 at
    most in 67 bases behind a depot with stock, where the pipelines slowed
    number by number are off by 0.001 and 0.005; and it is not exact where they
    are.
  - A base's own demand on the depot must be the full one in its own pipeline:
    slowed there as well it was slowed twice, by up to 0.022.

### UC-233: "Our diagram has the pump skid as a block of its own. You want it drawn out again to stock its seals?"

- **Status.** Built.
- **Who asks, and why.** UC-74's planner, with a diagram drawn for something
  else, in which a skid that comes twice is a `RepairableRBD` in it.
- **What they know, and want back.** As in UC-75, the parts named as
  `spares_demand` names them: `(node, component)`.
- **How it is solved.** The components of every sub-system stand among the
  diagram's own. Each one's demand is its long-run replacement rate in its own
  diagram; a system works if the diagram does, a sub-system's chance worked out
  first from its components'. One part may have places at the top and inside.
- **Today** (by hand). One system, two of three pumps needed, two of the three
  in a skid of which one is enough, 900 h each to repair and 2,000 h to fail:
  1.35 are waited for on average. The pump at the top is missing with chance
  1.35 / 3 = 0.45 and both in the skid with `E[h (h - 1)] / 6`, `h` the empty
  places of the three.
- **Checks.** The numbers above; a valve and two skids, one enough, against the
  same drawn flat, by every objective, cannibalised and with a demand that
  falls; UC-74's fleet with its controllers two levels down;
  `accuracy/spares.py`, `one_base_s_best_stocks`. A sub-system named as a part
  and one with repair crews of its own are refused.
- **Learned / open questions.** `repair_levels` still refuses a sub-system: it
  prices a system's downtime, and a sub-system may have a price of its own.

### UC-234: "I have 150,000 for the new base's first spares. Is this really the best that it buys?"

- **Status.** Built: `objective="log-availability"`.
- **Who asks, and why.** UC-74's planner, whose stock someone will check. A
  front by backorders is the best by backorders; one by availability takes the
  best next step, which need not lead to the best stock (UC-75).
- **What they know, and want back.** As in UC-74.
- **How it is solved.** Where every part is needed a base's availability is a
  product over its parts, so its logarithm is a sum, and marginal analysis on
  it is sure of the best at each point, as it is for backorders. A stock with
  which the base is never up has no logarithm: the front goes from nothing held
  to the cheapest stock that brings it up (UC-231). With several bases the sum
  is of the bases' logarithms, by their systems: the best product of their
  availabilities, not the best mean.
- **Today** (by hand). UC-231's base: with `1 - EBO(s) / 2` of 0.3755, 0.6639
  and 0.8403 at two, three and four held, 4 buys `0.3755^2 = 0.1410`, 5 buys
  `0.3755 x 0.6639 = 0.2493` and 6 `0.6639^2 = 0.4408`.
- **Checks.** Every point against every stock at 25 drawn bases of two parts,
  in the tests, and 1,181 points outside them; with two bases, the products
  against every stock at each; `accuracy/spares.py`,
  `one_base_s_best_stocks`.
- **Learned / open questions.** For several bases nothing sure is claimed of the
  fleet's availability. By the logarithms no base may be left down, which costs
  the fleet's mean 0.05 on average where little is held; by the availability a
  base may be, where another gains more.

### UC-235: "The seal was found worn on Monday and there was none in the store. What does your model do on Tuesday?"

- **Status.** Built: a component's `"spares"` with replacement on condition,
  maintenance groups, a shutdown's early renewals, and tests with repair
  crews. Simulated, in Python.
- **Who asks, and why.** The owner of a shelf, whose diagram was refused as
  soon as its maintenance was one of these.
- **What they know.** The diagram, its stock and its lead time.
- **What they want back.** Every simulated value, as with a shelf before.
- **How it is solved.** What a maintainer would do, on the rule there was
  (planned work waits for its spare with the unit running, a failure waits
  down):
  - *Found due by an inspection*: a spare is taken then. With none, one is
    ordered and the unit runs on until it comes, or until it fails, which
    takes that spare. It is not inspected again meanwhile: what the next one
    would say is known. The inspection is paid for on its day, whether the
    replacement comes or the failure does.
  - *A stop of a group, or a shutdown*: the units old enough are renewed
    with the spares there are, in the group's order. One with none is left as
    it is and nothing is ordered for it, as it is not due: it has its own date,
    or the next stop. Work that *is* due orders its spare and waits for it, as
    alone; when that is done it opens a stop of its own.
  - *Tested by a crew*: the crew that finds a failure goes on with the repair
    if the spare is in by the end of the test. Otherwise it leaves, and the
    repair asks for a crew when the spare comes.
- **Today** (by hand, with lives of fixed lengths). A life of 1,000 h looked at
  every 300 h, replaced if it is likely to fail before the next look, nothing
  held. At 900 it is found due. With a lead time of 80 h it is replaced at 980.
  With 250 h it fails at 1,000 and is down until 1,150. The next, looked at
  300 h later and on, is found due at 2,100, 950 h old, and is down from 2,150 to
  2,350.
- **Checks.** `test_spares_shelf_walked.py`: histories by hand, as above, of
  each rule, with what they cost; and 19 drawn systems, each walked one event at
  a time by a program written from these words, every unit's time down within 5
  standard errors. `test_spares_shelf.py`: a stock no run uses up is the run
  with no shelf, bit for bit.
- **Learned / open questions.**
  - By its measured level, a unit kept waiting for its spare is past its limit,
    so its failure is drawn afresh from the level found.
  - An early renewal was first thought of as work that waits for its spare too.
    Done weeks after the stop, it takes the system down again for a unit that is
    not due, which is what the stop was to save.

### UC-236: "The skid's pumps and the transfer pump are the same model. They come out of the same bin. You want a bin for each?"

- **Status.** Built, simulated.
- **Who asks, and why.** The planner of UC-233's kind of diagram, sizing or
  running with a shelf: one across levels was refused, as was a sub-system's
  with tasks, tests or crews of its own, and one two levels down.
- **What they know, and want back.** As for a shelf before.
- **How it is solved.** A sub-system's simulation is a loop of its own. Its
  parent asks it for its next change of state, and it runs ahead to that, with
  whatever its components took on the way: so a shelf shared with the parent
  would see a demand of next month before one of today. Such a sub-system now
  goes in step. It tells its parent when the next event inside it is, whatever
  that is, and stops; the parent's queue comes to that time in its turn, and the
  sub-system goes on from there. Its own rules are the top level's.
- **Today** (by hand). A pump at the top and one in a skid both last 1,000 h,
  with one spare and 300 h for the next. The top's is taken first, and the
  skid's pump is down from 1,000 to 1,300.
- **Checks.** `test_spares_shelf_levels.py`: with every time fixed, a system's
  history is one list of dates, and the nested system's is the flat system's to
  the last date: 72 drawn systems with their three units in a sub-system and two
  levels down, and 72 more with six units over three levels, off one shelf, for
  each kind of maintenance. With lives that vary, a sub-system made to go in step
  gives bit for bit the runs of one that runs ahead, and the shared shelf's time
  up is within 5 standard errors of the flat system's.
- **Learned / open questions.**
  - No redesign was needed: the parent already asked for the time of a
    sub-system's next change, and is now told of a time at which nothing need
    change.
  - Only sub-systems that share a shelf go in step, as each event inside one is
    then an event of the parent's too.
  - A stop of a group must take its own failure's spare before it renews the
    others early. The first version of the sub-system's loop had these the other
    way round, which the exact histories showed. And how a sub-system's downtime
    splits into planned and not was once told to its parent an event late, two
    levels down, in 2 of 400 systems.

### UC-237: "Ten stocks, ten thousand years each, and I change the lead time and start again. Can it take less than my coffee?"

- **Status.** Built.
- **Who asks, and why.** Whoever sizes a shelf by simulation: each stock tried
  is a run, and one shelf put the whole diagram on the Python loop.
- **What they know.** The diagram, and the seed of a run they have.
- **What they want back.** The same numbers, to the last bit, sooner.
- **How it is solved.** The compiled loop takes the plain cases: components of
  the system itself, whose failures are seen, plain or replaced at an age or on
  a block, with a crew for each repair. A demand is `_shelves._Stock.take` over
  arrays (`_kernel._take`), and a task that finds no spare is put back in the
  heap for when one is in, or for the unit's failure. What each shelf saw is not
  worked out in the loop: it keeps the dates of the demands, from which the
  shelf's own code gives its record when that is asked for.
- **Measured first.** What a port could save, from the same runs with no shelf:
  a pump and a seal for a year 1.50 s in Python and 0.05 s compiled (10,000
  runs), 16 pumps under age replacement for five years 12.7 s and 2.2 s, and 20
  systems off two shelves 4.0 s and 0.3 s (4,000 runs each). With the shelves
  compiled they take 0.06, 2.3 and 0.35 s: 19, 5 and 10 times as fast. Sizing the
  pump's shelf and the seal's, 4.6 s and 1.5 s.
- **Checks.** `test_simulation_engines.py`: six systems on both engines to the
  last bit, held, antithetic, on threads, to a tolerance and by cut sets, with
  costs, capacities and planned downtime; what each shelf saw in every
  simulation; their histories; and `spares_stock`'s table of stocks. The runs
  with no shelf take as long as before.
- **Learned / open questions.** The rest is left to Python: crews, tests,
  inspections, groups, sub-systems' shelves and emergency orders.

### UC-238: "I have 80,000 to spend. It tells me to buy nothing."

- **Status.** Built.
- **Who asks, and why.** UC-74's planner with a fixed sum. The front's points are
  the best for their money, and may be far apart: a budget between two of them
  bought the first and left the rest.
- **What they know, and want back.** As in UC-74, and the sum. The best stock that
  it pays for.
- **How it is solved.** From the front's last point within the budget, by the
  same steps over fewer stocks: each part's hull is drawn over the counts that
  what is left pays for, and a step of several parts within it too, until none
  gains anything. Where the front's best step was one of several parts past the
  budget, the front goes on by single parts and what is left is spent from where
  they part; the better of the two is given. A part with modules may also take one
  module or unit more than it holds, as its kits come in steps of their own.
- **Today** (by hand). Bases of 5 and 3 systems, METRIC, 0.146 and 2.161 of two
  parts asked for by a system in a repair time, at 33 and 8 each, with 80.1 to
  spend: the front has nothing to buy, and an availability near 0; ten of the
  second part give 0.35.
- **Checks.** `test_spares_budget.py`: that fleet; drawn ones against every
  stock; one part, the best at every budget; every kind of part and objective,
  where no one spare more that still fits gains anything; never over the budget
  nor worse than the front. On drawn fleets of two bases of one to five systems,
  by availability, before and after (best of all budgets; short on average; at
  most):
    - two parts at prices from 1 to 39, a base never up at the start (424
      budgets): 250 and 392; 0.063 and 0.002; 0.71 and 0.15;
    - the same, every base up at the start (376): 289 and 350; 0.0018 and 0.0004;
      0.06 and 0.02;
    - two or three parts at prices from 1 to 3, a base never up at the start
      (400): 330 and 370; 0.0026 and 0.0009; 0.09 and 0.09.
- **Learned / open questions.**
  - The front's step of several was looked for within the budget, so that the
    front's points depended on it. They do not now, and `spares_front` ends
    before a step that costs more than is left.
  - Ten bases and ten parts take 5 s, as before, and with one base never up 15 s
    and not 9, as a step of several is looked for within what is left too.
  - With several parts nothing is promised: which spares fill what is left best
    is a knapsack.
  - Where the budget cannot bring every base up, `"log-availability"` has nothing
    to choose by (the product is 0), and brings up the bases that it can.

### UC-250: "The overhaul takes off half the wear. You gave me 17,700 give or take 44, and I am comparing plans that differ by 30. Which one is it?"

- **Status.** Built.
- **Who asks, and why.** UC-22's reliability engineer, with overhauls counted in
  running hours since the last. The plans they compare (when to overhaul, and
  whether each second or third should replace) differ by less than what a
  simulation leaves in doubt, and a search over intervals simulates every one.
- **What they know, and want back.** As in UC-22, but for `"policy": "age"`: the
  life, what an overhaul leaves of the age (Kijima's rules, or an age it restores
  to), what it takes and costs, which one replaces, and that a failure is
  repaired as new. The availability, failures and costs over a horizon from new
  and in the long run; the spares; the best interval.
- **How it is solved.** A unit that has come through `n` overhauls has run
  exactly the interval before each, so its virtual age after them is known. From
  new to its failure, or to the overhaul that replaces it, it goes through phases,
  each from a known age, and comes to the next with the chance `R(v + I) / R(v)`.
  That is one life made of pieces, and what a plan with it is worth in the long
  run is a sum over them. Over time it is a plain unit whose life is the time from
  when it is put in to its first failure, its overhauls among it.
  `docs/proofs/lean`'s `PartialMaintenance` proves the reduction.
- **Today** (by hand). A life evenly between 0 and 100 hours; a task of 1 hour
  once it has run 40 leaves half of its age, and the next replaces it; repairs of
  10 hours; 5 for a repair, 2 for a task and 7 for the one that replaces. It comes
  to the first with the chance 0.6, 32 hours after it is put in on average, and is
  then as if 20 hours old. Of the 0.8 that outlast 20 hours 0.4 outlast 60, so it
  comes to the second with the chance 0.3, after 0.6 of 30 hours more. A cycle is 50
  hours up, 0.7 failures and 0.9 tasks, 57.9 hours in all: up 0.86356 of the time,
  at `(5 * 0.7 + 2 * 0.6 + 7 * 0.3) / 57.9 = 0.11744` an hour. By 45 hours from
  new it has failed 0.49388 times.
- **Built:** the same numbers, to ten digits in the long run and to six over
  time. UC-22's pump overhauled every 4,380 running hours with `q = 0.3`: 17,732
  a year over ten years where 4,000 runs give 17,686 with a standard error of 44,
  and with every third a replacement 16,763 (16,766 and 49). The best interval,
  4,223 hours at 17,303 a year in the long run, takes a tenth of a second.
- **Checks.** `test_partial_maintenance.py`: the cycle above; the first failures of
  a Weibull unit summed phase by phase; a task that restores nothing is no task,
  and each third a replacement is age replacement at three times the interval, its
  prices and spares too; a constant failure rate; the unit of time; the best
  interval against its neighbours; the simulation; the refusals.
  `accuracy/restored.py`: units of stages of any life in the standard's range,
  their delay equations solved by a matrix exponential, alone and in systems.
- **Learned / open questions.**
  - Tasks can come many times in a life, each phase from an age of its own. The
    first units are followed phase by phase while they are at known times, and the
    rest on the grid that every unit's curve has.
  - Refused still, over time: a life that may end at an exact time, and
    `"replace_every"` with a unit that may be dead on arrival.
  - Not built: overhauls on the calendar or on condition, where the age that a task
    finds is a matter of chance; imperfect repair with them; the first failure; and
    a start from a state.

### UC-252: "The workshop does a fair job, not a new pump. How bad does it get, and when do I stop repairing it?"

- **Status.** Built.
- **Who asks, and why.** Whoever keeps a pump that wears out and is repaired in
  about a day, each repair making good part of the wear since the last. Its
  first years had to be simulated, and so had the age to replace it at.
- **What they know, and what they want back.** The life, the repair times, the
  share `q` of the wear that a repair leaves (Kijima I). The share of the time it
  is up, the failures and the cost, by any date; and once it is replaced at a
  failure or at an age, the same in the long run and the best age.
- **Today** (by hand). The time to the second failure of a unit with instant
  repairs is one integral over the first, `F(s)`: `P(S_2 <= t) = integral of (1 -
  R(q s + t - s) / R(q s)) dF(s)`. At `q = 0` it is the renewal's, at `q = 1` a
  Poisson process's, `1 - exp(-H) (1 + H)`.
- **How it is solved.** After every repair the pump's virtual age is `q` times
  the hours it has run, so its failures are a chain in that one number, in
  running hours. The repairs do not touch it: they are added after, as for minimal
  repair (#318's sum over the failures so far, `_minimal_repair`). The chain is
  followed on lines laid closely where its chances change, at three steps
  (`_virtual_age.FailureTimes`), and far on, where it fails so often that its age
  hardly moves between failures, by a formula that is checked against the chain.
  Replaced, a cycle ends at the `N`-th failure or the age.
- **Proof.** `docs/proofs/lean`, `ImperfectRepair.lean`: the virtual age, and the
  chance of running on given the last failure.
- **Checks.** `test_virtual_age.py`; the accuracy problems `undone_in_part` and
  `undone_in_part_for_good`, which work each failure's density out from the last's
  by the trapezoidal rule.
- **Learned / open questions.** A life that cannot end before a set time has each
  failure begin at a time of its own, and lines spaced by the hazard alone missed
  the second's by 2%. Over time a pump that is also replaced is still simulated: it
  is a renewal of its cycle. A few hundred failures in a window take seconds.

### UC-253: "The overhaul takes years off it, whatever its age. So where does it settle?"

- **Status.** Built.
- **Who asks, and why.** As UC-252, where each repair makes good a share of all the
  wear and not only of the last stretch's (Kijima II).
- **What they know, and what they want back.** As UC-252; the long run's share of
  the time up, failures and cost, repaired for ever or replaced at a failure.
- **Today** (by hand). For a Weibull life in units of its cumulative hazard, the
  next failure's is `q**beta` times the last's and an exponential's of mean 1
  more: at `beta = 1` the unit fails at its rate, whatever `q`; at `q = 0` it is as
  new; and between them the mean time between failures is `alpha Gamma(1 + 1 /
  beta)` times the product over `j` of `(1 - q r**j) / (1 - r**(j + 1))`, `r =
  q**beta`.
- **How it is solved.** The age it fails at is a chain of its own, and in the long
  run it runs `(1 - q)` times that age's mean between failures
  (`_virtual_age.AgesAtFailure`). A Weibull life has the closed form, and any other
  the chain on lines of age.
- **Proof.** `ImperfectRepair.lean`: the chain, the mean time between failures and
  the closed form.
- **Checks.** As UC-252.
- **Learned / open questions.** Over time, and replaced at an age, it is simulated:
  the time it has run does not tell its age, and both would have to be followed.
### UC-251: "From March the pump runs at 85% and not at 60%. How often will it stop, and in which months?"

- **Status.** Built.
- **Who asks, and why.** A process engineer whose throughput is going up, on a
  date that is known. The pump's life was fitted against its load, and the
  repairs and the spares of the year are to be budgeted by month.
- **What they know, and want back.** The fitted regression, the loads and from
  when each is in force (once, or every day or season over and over), and how
  long a repair takes. The failures and the time down in each month, from new:
  numbers to budget by, not means of runs that move with the seed.
- **How it is solved.** What a unit does depends on when it goes in, and on
  nothing that went before, so with `F(s, t)` the chance that one put in at `s`
  has failed by `t`, the expected failures `N` follow from the units put in, `V`:
  `N(t) = F(0, t) + integral F(s, t) dV(s)`, and `V(t) = N(t) - D(t)`, `D(t) =
  integral P(repair > t - v) dN(v)` the chance of being down. That is proven in
  Lean (`docs/proofs/lean`, `ClockLives.lean`). It is solved forward on the
  clock, in cells cut where the load changes (`rbd/_clock_renewal.py`). A duty
  plan or a demand plan that changes, with repairs that take time, is the same
  equation with another `F`.
- **Today** (by hand). A life at random of 1,000 h at the first load and 250 h
  at the second, from 2,000 h on, and repairs at random of 24 h on average: two
  states. The chance of being down settles at `0.001 / (0.001 + 1/24)` = 0.0234
  by 2,000 h and at `0.004 / (0.004 + 1/24)` = 0.0876 by the year's end. The
  failures are the rate times the time up: 0.001 x 1,953.7 + 0.004 x 6,169.3 =
  1.95 + 24.68 = 26.63 in 8,760 h, and it is up for 0.92728 of them.
- **Checks.** `test_clock_renewal.py`: lives of 1 to 30 stages under loads and on
  a duty plan, against every stage followed; a load that rises evenly, against
  its differential equations; a load that stays the same, against the diagram
  without it; a system against its simulation; any unit of time. The accuracy
  problem `under_a_pace_that_changes`: loads and duties drawn, for good or up to
  300 times over.
- **Learned / open questions.**
  - `_demand_renewal` solves an equation of the same shape for demands on a plan
    beside a life. Its sums over the units put in before are convolutions, as a
    unit's survival there is a function of its age times one of the clock; under
    a load that changes it is no such product, so its solver does not take it.
  - A window with thousands of changes that never repeat (a load recorded every
    hour for a year) takes too long and is refused; one that repeats is worked
    out for one period and used again.
  - There is no long run yet for a load that repeats: the same equation over
    one period, whose start is what its end leaves, would give it.
  - Tasks and tests at set times on such a unit are left to the simulation. They
    are more times at which units go in, and the equation could take them.
