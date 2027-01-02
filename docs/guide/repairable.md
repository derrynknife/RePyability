# Repairable systems

!!! tip "Learning this for the first time?"
    This page is the reference. The ideas behind it are taught step by step,
    with worked examples and exercises, in [Lesson
    6](../learn/availability.md) (repair and availability).

A [`RepairableRBD`][repyability.RepairableRBD] models a system whose
components are repaired when they fail. The question changes from "has it
failed yet?" to "is it up?": **availability**. Long-run quantities have exact
closed forms, and the availability over time is exact too, from new or from
the components' [current states](#from-the-plant-as-it-is-now), and so are
the expected failures, downtime and cost over a window; the histories
behind them (how much those counts and costs vary) and a family of
criticality measures come from a discrete-event simulation.
Theory: [Concepts](../concepts.md#availability).

## Components

Each component needs a reliability (time-to-failure) model and a
repairability (time-to-repair) model. A life is a surpyval distribution,
fitted or built with `from_params`, or a surpyval `MixtureModel` (a
population of two or more modes, such as infant mortality and wear-out),
whose lives the simulations draw by inverting its distribution function:

```python
import numpy as np
import surpyval as surv
from repyability import NonRepairable, RepairableRBD

def unit(failure_rate, repair_rate):
    return {
        "reliability": surv.Exponential.from_params([failure_rate]),
        "repairability": surv.Exponential.from_params([repair_rate]),
    }

#   s -> (A | B) -> C -> t        MTTF 10 / MTTR 1 pumps, MTTF 50 / MTTR 2 valve
edges = [("s", "A"), ("s", "B"), ("A", "C"), ("B", "C"), ("C", "t")]
plant = RepairableRBD(edges, {"A": unit(0.1, 1.0), "B": unit(0.1, 1.0), "C": unit(0.02, 0.5)})
```

A component can be given as:

- a dict with `"reliability"` and `"repairability"`, plus optional costs
  (`"repair_cost"`, `"replace_cost"`, `"downtime_cost"`, and the one-off
  `"acquisition_cost"`; see [Costs](costs.md)),
  what a repair waits for before work on it starts (`"repair_delay"`; see
  [below](#a-delay-before-the-repair-starts)),
  scheduled preventive replacement (`"preventive"`; see
  [Maintaining a system](system-maintenance.md#preventive-maintenance)), for a component whose
  failures are hidden until a proof test finds them, periodic inspection
  (`"inspection"`; see [Maintaining a
  system](system-maintenance.md#hidden-failures-and-inspection)),
  its place in the queue for a repair crew (`"priority"`; see
  [below](#repair-crews)), imperfect repair (`"repair"` and
  `"replace_after"`; see [below](#imperfect-repair)), and the share of the
  time it operates (`"duty"`; see [below](#operating-part-of-the-time)),
  and when demands come on a probability of failing per demand
  (`"demand_rate"`, `"demand_times"`, `"demand_plan"` and
  `"demand_basis"`; see [below](#failing-on-demand)).
  Any other key raises
  `ValueError`, so a mistyped cost key is never silently priced at zero;
- `"repairability": "instant"` for a component repaired in zero time (see
  [below](#instantly-repaired-components));
- a [`NonRepairable`][repyability.NonRepairable]`(reliability,
  time_to_replace)` object. The RBD keeps its own copy for each node, so one
  object can stand for several identical parts;
- another `RepairableRBD`, nested as a subsystem (see
  [below](#nested-repairable-rbds));
- [`PerfectReliability`][repyability.PerfectReliability] itself, for a
  *junction*: a node that never fails, such as the point where two of three
  trains must deliver (see [below](#junctions)). A spec whose
  `"reliability"` is `PerfectReliability`, or a probability of failing of 0
  (`FixedEventProbability` at 0), is one too: a what-if of a part that
  never fails.

A life (`"reliability"`) or repair (`"repairability"`) is any surpyval
model with a life's functions of time alone (`sf`, `ff`, `df`, `hf`, `Hf`,
`qf` and `mean`): a distribution (with an offset, a limited failure
population or zero inflation too), a `MixtureModel`, a Bayesian fit (its
posterior predictive; see [Building](building.md#a-bayesian-fit-as-a-life)),
a degradation process, a Royston-Parmar fit, a destructive degradation
model, a regression at one unit's covariates (`regression.at(Z)`, surpyval's
`LifeAtCovariates`), or any other surpyval model with those functions. Such a
model is taken by what it can do, not by its class: the exact methods
integrate it through its functions and the simulations draw it through its
quantile function, from the component's own random stream, so a seed gives
the same run on either engine. It saves with the diagram in surpyval's own
format (a regression at its covariates as the regression and the row).
What lacks a function is refused, saying which and why: a regression
without its covariates (give `model.at(Z)`), a Cox model at its covariates
or a non-parametric estimate (their curves end at the data, so they have
no mean), a joint model's prediction (see [Condition-based](condition-based.md)).

```python
import numpy as np
import surpyval as surv
from repyability import RepairableRBD

lives = 500 * np.random.default_rng(7).weibull(1.5, 40)
spline = surv.RoystonParmar.fit(lives)        # no single distribution
rbd = RepairableRBD(
    [("s", "pump"), ("pump", "t")],
    {"pump": {"reliability": spline,
              "repairability": surv.Exponential.from_params([0.05])}},
)
round(rbd.mean_availability(), 4)            # -> 0.9555   MTTF / (MTTF + 20)
```

The constructor also takes `k`, `input_node`, `output_node` and
`on_infeasible_rbd` exactly as for a
[`NonRepairableRBD`](building.md), `downtime_cost_rate` (see
[Costs](costs.md)) and `repair_crews` (see [below](#repair-crews)). Every
time is in the models' unit (see [Units](building.md#units)).

Every repair restores a component to as good as new (unless it is repaired
imperfectly), components fail and are repaired independently of each other
(unless they wait for a repair crew), and a component keeps its own
failure/repair cycle whether or not the system is up.

### A delay before the repair starts

**In plain words:** work on a failure seldom starts as it happens. Someone
has to report it, raise the permit, find the fitter, bring the part. Give
that time as `"repair_delay"`, beside the repair itself: after a failure the
component is down for the delay and then for the repair.

It is a time like any other: a number for one that is always the same, or a
model of it (hours here). A valve that waits two days for a fitter, and the
same valve if it is the part that is waited for, in the store for 4 failures
in 5 and three days away for the other:

```python
valve = {"reliability": surv.Exponential.from_params([1 / 2000]),
         "repairability": surv.LogNormal.from_params([2.0, 0.5]),   # 8.37 hours of work
         "repair_delay": 48.0}                                      # hours before it starts
rbd = RepairableRBD([("s", "valve"), ("valve", "t")], {"valve": valve})
rbd.mean_down_time()        # -> 56.37    48 + 8.37
rbd.mean_availability()     # -> 0.9726   2000 / (2000 + 56.37)

part = surv.MixtureModel.from_params(
    surv.ExactEventTime, [[0.0], [72.0]], [0.8, 0.2])               # hours, and shares
rbd = RepairableRBD([("s", "valve"), ("valve", "t")],
                    {"valve": {**valve, "repair_delay": part}})
rbd.mean_down_time()        # -> 22.77    0.2 * 72 + 8.37
```

- **What it does.** The delay and the repair are one time down, whose
  distribution is that of their sum, and every method takes it as it takes
  any repair time: exact or numerical where it was, with no simulation
  needed. A simulation draws the two apart, so that a delay changes no
  other draw. The delay is a lever (`levers()`, `parameter_sensitivity`), can
  be [uncertain](#uncertain-component-models) and is saved with the diagram,
  as a repair is; [`UnitPlan`][repyability.UnitPlan] has it as
  `repair_delay=`.
- **Down at the start.** A component that has just failed, or that may not
  start (`NodeState`), has its whole delay ahead of it, and asks for a crew
  when that is over. Before limited crews, one that has been down for a while
  (`down_for`) is refused, as that does not say how far its repair is.
- **Which part of the downtime it is.** The [availability by its named
  kinds](#availability-by-its-named-kinds) tells the delay from the repair.
- **A planned task has no such delay**: it is planned, so what it needs is
  there. Time that a task does lose before it starts goes in its
  `"duration"`.
- **It is not a wait for a crew, or for a spare from a stock**, which last
  as long as the other failures make them. For those, give `repair_crews`
  ([below](#repair-crews)) and `"spares"` (see
  [Spares](spares.md#a-shelf-in-the-diagram)). They come in turn: the
  spare, the delay, and then the crew, which is asked for only when the
  delay is over. A delay before one of a limited number of crews is
  simulated, as no exact method here follows both.

### Operating part of the time

**In plain words:** a block that runs only part of the time (a duty pump,
a standby generator's monthly runs) ages only while it runs. Give its
`"duty"`, the share of the time it runs, and its life in running hours:
the diagram, which runs on the calendar, stretches the life to match. A
task counted in running hours (an overhaul every 4,000 hours on the hour
meter) says so with `"basis": "operating"`, and is stretched the same
way. Everything else stays on the calendar: repairs and their times, tasks
given without a basis, and shutdowns. (An age that a task restores the block
to, `"restore_to"`, is one of its life's: in running hours.)

`"duty"`, the fraction `d` of the time the block operates (in `(0, 1]`),
puts its life on the calendar: its life there is its operating life over
`d`, `R(d t)`, the same kind of distribution with its scale moved, which
every exact method and simulation then takes. Its levers and saved spec
keep the life as given, in operating time. A
[state](#from-the-plant-as-it-is-now)'s `age` is on the diagram's clock:
the calendar time since it was put into service (an operating age `a`
is `NodeState(age=a / d)`).

```python
pump = {"reliability": surv.Weibull.from_params([1000, 2]),       # operating hours
        "repairability": surv.Exponential.from_params([1 / 8])}
always = RepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
part = RepairableRBD([("s", "p"), ("p", "t")], {"p": {**pump, "duty": 0.4}})
always.mean_availability()                   # -> 0.99105
part.mean_availability()                     # -> 0.9964
part.system_failure_frequency() * 8760       # -> 3.94   failures a year, against 9.796
```

**Tasks counted in running hours.** A `"preventive"` or `"inspection"`
spec's `"basis"` says what its times are counted in: `"calendar"` (the
default) or `"operating"`, the block's running hours. A task every `N`
running hours falls due every `N / d` hours on the calendar, so its times
(a task's `"interval"`, `"opportunity"` and `"older_than"`, a test's
`"interval"`, `"offset"` and `"full_test"`) are divided by the duty when the
diagram is
built, and every method takes the schedule on the calendar as it would
one given there. The spec keeps the running hours: saving, the levers,
[`with_intervals`][repyability.RepairableRBD.with_intervals] and the
interval choices
([`optimal_replacement_intervals`][repyability.RepairableRBD.optimal_replacement_intervals],
[`optimal_inspection_intervals`][repyability.RepairableRBD.optimal_inspection_intervals])
take and give its intervals in running hours.

A pump that runs 60% of the time, overhauled every 4,000 running hours:

```python
FIXED = surv.ExactEventTime.from_params

def overhauled(duty):
    return RepairableRBD([("s", "p"), ("p", "t")], {"p": {
        "reliability": surv.Weibull.from_params([5000, 2.5]),   # running hours
        "repairability": FIXED([48.0]),
        "replace_cost": 30000.0,
        "duty": duty,
        "preventive": {"interval": 4000.0, "basis": "operating",
                       "duration": FIXED([24.0]), "cost": 8000.0},
    }})

sixty, eighty = overhauled(0.6), overhauled(0.8)
4000.0 / 0.6                                 # -> 6666.67   hours on the calendar
round(sixty.mean_availability(), 5)          # -> 0.99403
round(sixty.expected_cost_rate() * 8760)     # -> 26699   a year
round(eighty.mean_availability(), 5)         # -> 0.99205
round(eighty.expected_cost_rate() * 8760)    # -> 35529   a year at 80%
```

Run 80% of the time, it fails and is overhauled more often on the
calendar, at the same rate per running hour. Without `"basis"` the
interval would be 4,000 calendar hours, about 2,400 running hours.

A task in running hours needs the block's duty (else give the interval in
calendar time), and is refused under a `"calendar"` policy (whose
thresholds are its own). A [shutdown](system-maintenance.md#shutdowns) is
on the calendar, so of a task done there only the age it replaces the block
from can be in running hours: `{"shutdown": "stop", "older_than": 1000,
"basis": "operating"}` changes a seal at a stop once it has run 1,000 hours.
A block with a duty idle in a shut keeps ageing on its calendar life, at its
duty on average (`"idle_ageing"`, the default), or stands still.

The life must be a surpyval parametric distribution of a time; a
probability per demand, a mixture, a degradation process or a nested
diagram is refused (give its life on the calendar instead). The duty is a
fixed share of the time: a component that runs only while the system runs,
or ages while idle too, needs that modelled in its life.

### Failing on demand

**In plain words:** a standby pump, valve or breaker may fail to start
when it is called on, with a probability per demand (ISO 14224's "fail to
start on demand"). On its own, that probability says nothing about time,
so a repairable diagram cannot say how often the unit is down. Say how
often the demands come with `"demand_rate"`, and it can.

With `"reliability"` a `surpyval.FixedEventProbability` of `p` and
`"demand_rate"` `d`, the demands arrive as a Poisson process of rate `d`
(per unit of the diagram's time), and each fails a working unit with
probability `p`. Its failures are then a Poisson process of rate `d p`:
the unit has an exponential life of that rate, which every exact,
numerical and simulated analysis takes, on both engines, as the diagram
given that life would. A single unit repaired at rate `mu` is available
`mu / (mu + d p)` in the long run.

```python
import surpyval as surv
from repyability import RepairableRBD

pump = {
    "reliability": surv.FixedEventProbability.from_params(0.02),
    "demand_rate": 0.5,  # demands per day
    "repairability": surv.Exponential.from_params([1 / 2.0]),
}
rbd = RepairableRBD([("s", "pump"), ("pump", "t")], {"pump": pump})
rbd.mean_availability()  # -> 0.98039
```

The spec keeps the probability and the rate as given: they are saved,
listed by `levers()` (`reliability.p` in `[0, 1]`, `demand_rate` above
0) and moved by `parameter_sensitivity`. A probability of 0 never fails,
and the node is a [junction](#junctions). Without a demand rate, a
probability per demand is simulated only (a unit fails at once with the
probability, or never), and the exact analyses refuse it, naming the key.

#### Demands at set times, or at a rate that changes

Demands that do not come at random at a steady rate (a standby generator
started at planned outages, a fire pump called on more in summer) are a
demand plan:

- `"demand_times"`: the times the unit is called on (after 0; a
  recurrence rule's through `CalendarContext.rule_times(rule)`). Each
  demand that meets the unit working fails it with probability `p`, so its
  life can end only at them; the plan is on the calendar, so a repaired
  unit meets the demands after its repair (one repaired at a demand's
  instant is not called on by it). Its values over a window
  (`point_availability`, `mission_availability`, `expected_failures`,
  `expected_cost`) are exact: demand `k` fails it with chance `f_k = p (1 -
  sum_{j<k} f_j P(R >= t_k - t_j))`, `R` its repair time, and it is down
  at `t` with chance `sum_{t_k <= t} f_k P(R > t - t_k)`. A list of times
  ends, so the long-run analyses are refused; a task, tests, a
  maintenance group or a shutdown on it are simulated.
- `"demand_plan"`: the expected demands per unit of time from each of its
  times, `{"times": [0, ...], "rates": [...]}` (or a
  `schedule.DutySchedule`, its shares the rates). The unit's life is
  exponential at rate `p` counted in demands, put on the diagram's clock
  by the expected demands `Λ(t)`, as a [duty plan that changes over
  time](#operating-part-of-the-time) is: new at 0 it survives to `t` with
  `exp(-p Λ(t))`. Its values over a window from new are worked out. A
  plan of one rate is that `"demand_rate"`.

```python
generator = {
    "reliability": surv.FixedEventProbability.from_params(0.1),
    "demand_times": [10.0, 20.0, 30.0],  # days
    "repairability": surv.ExactEventTime.from_params([15.0]),
}
rbd = RepairableRBD([("s", "gen"), ("gen", "t")], {"gen": generator})
rbd.expected_failures(50.0)  # -> 0.281 = 0.1 + 0.09 + 0.091
rbd.mission_availability(50.0)  # -> 0.9157
```

A demand plan (`"demand_rate"`, `"demand_times"` or `"demand_plan"`; one
of them) is on the diagram's clock, and a `"duty"` is then refused, as it
would stretch the demands as though they came only while the unit runs.
With `"demand_basis": "operating"` the plan is counted in the unit's
operating time, and its duty puts it on the calendar: a rate times the
share, each time at the calendar time the unit reaches it, a plan's
rates through the duty plan's operating time. A task counted in
operating time is refused with set times or a plan (give its times on
the calendar).

A unit that wears out while it runs and may also fail on a demand (a
pump that wears, and may fail to start) is two failure modes in one
component. Give its life as `"reliability"` and the demand mode beside it
as `"demand": {"probability": p, "rate": d}`. The two compete and are
renewed together at a repair: the unit's hazard is its life's plus `d p`,
its survival `R(t) exp(-d p t)`, a life that every exact, numerical and
simulated analysis takes as it takes any life given by its functions
(with an exponential life of rate `λ`, it is the exponential of rate
`λ + d p`, to the bit). From new, it is the life and the demand mode as
two components in series; once repaired it differs, as the two modes are
renewed at once.

```python
pump = {
    "reliability": surv.Weibull.from_params([2000.0, 2.0]),  # days
    "demand": {"probability": 0.02, "rate": 0.5},
    "repairability": surv.Exponential.from_params([1 / 2.0]),
}
rbd = RepairableRBD([("s", "pump"), ("pump", "t")], {"pump": pump})
rbd.mean_availability()  # -> 0.98030
```

The probability and the rate are saved, held by a `UnitPlan`'s `demand`,
and listed by `levers()` as `demand.probability` (in `[0, 1]`) and
`demand.rate` (above 0); a probability of 0 leaves the life alone. The
demands are on the diagram's clock: a `"duty"` moves the life alone,
unless `"demand_basis": "operating"` counts the demands in its operating
time, which the duty then moves too (a duty plan that changes over time
needs that).

In place of the `"rate"`, the demands beside a life may come at set
`"times"` (`"demand": {"probability": p, "times": [...]}`) or on a
`"plan"` of rates that changes (`{"times": [...], "rates": [...]}`, as a
`"demand_plan"`). They still compete with the life and are renewed with
it, but they stay on the calendar: a unit put into service at `t0` at
age `a` survives `s` more with chance `exp(-G)`, `G` its life's
`H(a + s) - H(a)` plus `-log(1 - p)` for each demand in `(t0, t0 + s]`
(or `p` times the plan's expected demands then). From new its survival
is `R(t) (1 - p)^N(t)` (or `R(t) exp(-p Λ(t))`), the life and the
demands as two components in series; but each unit's life depends on
when it is put into service, so it has no reliability, mean life or
long run of its own. Its values over a window (`point_availability`,
`mission_availability`, `expected_failures`, `expected_cost`) are
numerical: a renewal equation on the diagram's clock, solved forward on
a grid whose points take in the demands (or the plan's times), from new
or up at an age, when it is repaired as new with no task, tests,
maintenance group or shutdown, and none of its units is dead on arrival;
the failures at set demands are exact atoms, the rest second order in the
grid's step (about `(h / s)^2`, `s` its life's typical up time). The
simulations take it whatever it has (`availability`, `cost`,
`simulate_timelines`, on the Python engine).
Its lever is
`demand.probability`; a duty and a `"demand_basis"` are refused with it
(give the life and the demands on the calendar). A plan of one rate is
that rate. A demand mode on a group of units is not modelled: draw it as
a component of its own in series. A spare that may fail to
start when a unit of its standby group fails is the group's
`"switching_probability"` (see [Standby groups](#standby-groups)).

### Covariates that change over time

**In plain words:** a block whose life depends on how hard it is run (a
pump's load, a motor's temperature) can be run under a load that changes
over time: 60% for the first 2,000 hours, say, then 85%. Fit a
regression model in surpyval, then give the block the load as a
schedule on the diagram's clock with `"covariates"`. The schedule is the
system's, not the unit's: the pump fitted at hour 2,500 is new, but runs
at 85% from its first hour. A repair or replacement resets the unit's age
as it always does (a replacement makes it new, imperfect repair leaves it
a virtual age), and the load keeps following the clock. (At covariates
that never change, give the life at them, `model.at(Z)`, instead: an
ordinary block, which every method takes.)

`"covariates"` takes a surpyval `StepSchedule` that says the covariates
from 0 on: built with `StepSchedule.from_changepoints` (its last value
held on) or `StepSchedule.cyclic` (a pattern repeated, such as a day
shift and a night shift). The `"reliability"` is the fitted regression
model, of one of these kinds:

- **Proportional or additive hazards** (`WeibullPH`, `ExponentialAH`,
  ...): the unit's hazard at any moment is the model's at its age and the
  covariates in force then, `h0(a) exp(beta Z(t))` for proportional
  hazards. Within a step, where `Z` is constant, the cumulative hazard
  from age `a` to `b` is `Hf(b, Z) - Hf(a, Z)`.
- **Accelerated failure time or accelerated life** (`WeibullAFT`, ...):
  the covariates speed the unit's clock up or slow it down (the
  cumulative exposure model). At each change it carries its cumulative
  hazard over, at the age with that hazard under the new covariates. A
  virtual age has no one meaning on a clock that changes speed, so such
  a block takes no imperfect repair, no partial restoration and no start
  at an age.
- Proportional odds and other kinds have no hazard that follows the
  covariates in force alone, and are refused.

Each life is drawn from when the unit is put into service: from one
uniform `u`, the time at which its cumulative hazard along the steps
reaches `-log(1 - u)`, found within its step to the last bits. A first
life from 0 is the one surpyval's `sf_tvc` gives along the path.

```python
import numpy as np

# Field data: hours to failure and the load (share of rated) each pump ran at.
rng = np.random.default_rng(3)
load = rng.uniform(0.5, 0.9, size=200)
hours = 3000 * rng.weibull(1.8, size=200) * np.exp(-3.0 * (load - 0.6))
model = surv.WeibullPH.fit(hours, Z=load.reshape(-1, 1))

# 60% load for the first 2,000 hours, then 85% from then on.
duty = surv.StepSchedule.from_changepoints([0, 2000], [[0.6], [0.85]])
pump = {"reliability": model,
        "repairability": surv.Exponential.from_params([1 / 24]),
        "covariates": duty}
rbd = RepairableRBD([("s", "p"), ("p", "t")], {"p": pump})
rbd.mission_availability(8760.0)             # -> 0.9838
rbd.expected_failures(8760.0)                # -> 5.94   in the year
# At 60% all year: 0.9926 and 2.71 failures.
```

**Which methods take it.** A unit's life depends on when it starts, so
the block is no renewal process, and has no reliability, mean life or long
run of its own. Its values over a window from new are worked out
(`point_availability`, `mission_availability`, `expected_events`,
`expected_cost`, `failure_frequency`, the capacity over time, ...). What a
unit put in at `s` does depends on `s`, and on nothing that happened before,
so the expected failures `N` and the units put in later `V` follow from the
chance `F(s, t)` that a unit put in at `s` has failed by `t`, `N(t) =
F(0, t) + ∫ F(s, t) dV(s)`, solved forward on the clock
([proven](https://github.com/derrynknife/RePyability/tree/main/docs/proofs/lean#a-load-that-changes);
the solution is numerical). That takes a block repaired as new, in any time
or none, with no task, tests, maintenance group or shutdown. A window with
several thousand changes that never repeat (a load recorded by the hour for a
year) is refused, as following it takes too long.

The simulations take the rest: `availability`, `cost` and
`simulate_timelines` (in Python; the compiled engine leaves it to the event
loop), with maintenance, tests, repair crews and Kijima repair as for any
block, and a start from a state (a proportional or additive hazards unit at
an age draws what is left of its life at the covariates in force from 0).
The long-run methods (`mean_availability`, `system_failure_frequency`, the
allocations, ...) and the exact first failure refuse it, saying so, as
`analysis_routes()` reports. Not taken with a schedule: a `"duty"` (give
the covariates the block runs at on the calendar instead), a standby or
common-cause group, replacement on condition by a threshold, and a
shutdown that stands the block still.

### Junctions

A k-out-of-n vote needs a node to vote at, and that node is often no part
at all, only the point where the trains meet. Give it
`PerfectReliability`: it always works, so it passes on whatever reaches
it, and `k` says how many of its inputs it needs. Votes can then sit
anywhere, here two 2-of-3 stages in series:

```python
from repyability import PerfectReliability

#   s -> 3 trains (x) -> h1 (2 of 3) -> 3 trains (y) -> h2 (2 of 3) -> t
xs, ys = ["x0", "x1", "x2"], ["y0", "y1", "y2"]
station = RepairableRBD(
    [("s", x) for x in xs] + [(x, "h1") for x in xs]
    + [("h1", y) for y in ys] + [(y, "h2") for y in ys] + [("h2", "t")],
    {x: unit(0.1, 1.0) for x in xs}
    | {y: unit(0.02, 0.5) for y in ys}
    | {"h1": PerfectReliability, "h2": PerfectReliability},
    k={"h1": 2, "h2": 2},
)
station.mean_availability()   # -> 0.9725   (3p² − 2p³ for each stage, multiplied)
```

A junction is no component: every analysis leaves it out (it is never in a
path or cut set, has no importance, and cannot be held working or broken),
the simulations draw nothing for it, and the capacity analysis lets it pass
whatever reaches it, up to a capacity if it is given one. It may take a
repair model, never used, but no costs or maintenance.

### Components that depend on others

A pump is of no use without its power supply, or a sensor without its
network. Say so with `dependencies=[FunctionalDependency("board", ["pump"],
effect)]`, and whether a pump that loses its board stops with it, fails with
it or runs on. Or it works on and wears faster, as when one pump of two is
left with the whole flow: `dependencies=[Cascade("pump A", ["pump B"],
factor)]`. Both are in [Components that depend on others](dependencies.md).

## Long-run availability and frequencies (exact)

```python
plant.mean_availability()           # -> 0.9536   long-run fraction of time up
plant.mean_unavailability()         # -> 0.04641
plant.node_availability()           # {'A': 0.9091, 'B': 0.9091, 'C': 0.9615}
plant.system_failure_frequency()    # -> 0.03497  system failures per unit time
plant.mean_up_time()                # -> 27.27    MUT: mean length of an up period
plant.mean_down_time()              # -> 1.327    MDT: mean length of an outage
plant.mean_time_between_failures()  # -> 28.6     MTBF = MUT + MDT = 1 / frequency
```

A component's availability is `MTTF / (MTTF + MTTR)`; the system's is the
exact system computation at those availabilities. A component some of whose
units never fail (a surpyval model with `p < 1`) sooner or later gets one of
them, and is then up for good: its long-run availability is 1 and its
failure frequency 0 (ask `point_availability()` or `mission_availability()`
for the years before). So it is for a component whose mean life is infinite,
as a log-logistic's of shape 1 or less is; one whose mean repair time is
infinite is down in the long run, and one with both has no long-run values,
and is refused. The failure frequency is the Birnbaum/Vesely formula: each
node's Birnbaum importance times its own failure frequency
`1 / (MTTF + MTTR)`, summed.

These take the components as independent, which chance makes them in the end
however they started. Components whose cycles are made of **fixed times
alone** (a life known exactly, with a repair of a fixed length or none) never
lose step with each other, nor with tests or replacements on a calendar: two
that both run 10 hours and take 2 to mend, side by side and new together, are
down together for ever, 2 hours in 12. Their long-run values are then the
average over every way they could be in step (up 0.972 of the time, where
these two are up 0.833), and say so in a warning. Ask over a window instead,
from the state they start in: `mission_availability` for the time up and
`expected_events` for the failures, which take each of these failures at its
exact time. (Where a cycle lasts one of several fixed times, by chance, only
the first failure is taken so, and they warn: count those by simulation.)

All of the values above accept
`working_nodes`/`broken_nodes`, and `mean_availability` accepts
`method="p"/"c"`:

```python
plant.mean_availability(working_nodes=["A"])        # -> 0.9615   only C can fail now
plant.system_failure_frequency(working_nodes=["A"]) # -> 0.01923
```

A forced node never changes state, so it contributes no failures. The
importance measures on a repairable system are covered on
[Importance measures](importance.md#on-a-repairable-system).

## Availability by its named kinds

**In plain words:** the maker's sheet says 99%, the plant's own report 70%,
and both can be right: they do not count the same downtime. Three kinds of
availability have names, each counting more of the downtime than the one
before, and [`availability_kinds`][repyability.RepairableRBD.availability_kinds]
gives them side by side, for the system and for each component:

| Kind | The downtime it counts | The formula |
| --- | --- | --- |
| **Inherent** (or intrinsic) | Repairs, each started as its failure happens | MTBF / (MTBF + MTTR) |
| **Achieved** | Repairs, and planned work that takes time | MTBM / (MTBM + M) |
| **Operational** | All of it: those, and what they wait for before work starts | MTBM / (MTBM + MDT) |

MTBF is the mean time up between failures, and MTTR the mean time to repair
one. MTBM is the mean time up between outages of either kind, a failure or
planned work, M the mean time working on one, and MDT the mean time down,
its waits included. The first is the design's; the second the design's with
its maintenance; the third is what the users see, and is
`mean_availability()`.

A published example (the US Department of Defense's primer DoD 3235.1-H,
1982, Case Study 4-2): in 5,000 hours of operation a vehicle fails every 50
hours, each failure takes half an hour to repair after about 20 hours of
waiting, and every 1,000 hours of operation bring 10 hours of planned work.
With exponential lives, a replacement at the age that 1 unit in 21 reaches
comes once in 1,000 hours of operation:

```python
vehicle = RepairableRBD([("s", "v"), ("v", "t")], {"v": {
    "reliability": surv.Exponential.from_params([1 / 50]),
    "repairability": surv.ExactEventTime.from_params([0.5]),
    "repair_delay": 20.0,
    "preventive": {"interval": 50 * np.log(21), "duration": 10.0},
}})
kinds = vehicle.availability_kinds()
kinds.system.inherent.availability       # -> 0.9901   5000 / 5050
kinds.system.achieved.availability       # -> 0.9804   5000 / 5100
kinds.system.operational.availability    # -> 0.7042   5000 / 7100
kinds.system.operational.mean_up_time    # -> 47.62    MTBM: 5000 hours, 105 outages
kinds.system.operational.mean_down_time  # -> 20.0     MDT:  2100 hours, 105 outages
```

In a system it shows where to look. Two pumps, either of which is enough,
and a valve that both need:

```python
pump = {"reliability": surv.Weibull.from_params([4000, 2.5]),
        "repairability": surv.LogNormal.from_params([2.0, 0.5]),
        "repair_delay": 48.0,
        "preventive": {"interval": 3000.0, "duration": 12.0}}
valve = {"reliability": surv.Exponential.from_params([1 / 20000]),
         "repairability": surv.Exponential.from_params([1 / 6]),
         "repair_delay": surv.Exponential.from_params([1 / 24])}
line = RepairableRBD(
    [("s", "p1"), ("s", "p2"), ("p1", "valve"), ("p2", "valve"), ("valve", "t")],
    {"p1": pump, "p2": pump, "valve": valve})
kinds = line.availability_kinds()
kinds.system.inherent.unavailability              # -> 0.0003014
kinds.system.operational.unavailability           # -> 0.001617
kinds.nodes["valve"].operational.unavailability   # -> 0.001498
kinds.nodes["p1"].operational.unavailability      # -> 0.01092
```

The line is down five times as long as its design would have it, nearly all
of it the valve, whose 6 hours of work wait a day for their start: a valve in
the store is worth more than a faster repair or a third pump.

- **Each kind is the long run of a diagram**: this one, or this one with the
  time its kind leaves out taking none. So the failures are those of the
  plan as it is, its planned work included, which the inherent kind takes to
  be done in no time. How the plant would run with no planned work at all,
  and how much of its downtime is planned as the plan runs, are other
  questions, which
  [`maintenance_effect`](system-maintenance.md#planned-and-unplanned-downtime)
  answers.
- **What counts as waiting**: a component's `"repair_delay"`, a wait for one
  of the limited `repair_crews` (that crew's `crew_delay` and the hours it is
  off shift included), and a hidden failure's wait for the test that finds
  it.
- **How it is worked out**: exactly or numerically, as the long-run values of
  the three diagrams are, and refused where one of them is, or where a
  component's tests take time of their own (`analysis_routes()` says why).
  Where the long run is only simulated (a `"repair_delay"` before a limited
  crew, say),
  the share of the time up is the simulated operational availability; take
  the other two from the diagram without its delays and crews. A
  [Markov component](#markov-components)'s down states do not say what they
  are, so all their time counts as repair, in each kind.
- **Other sources divide the downtime differently**, so say which definition
  a figure follows. These are the DoD primer's (equations 4.2 to 4.5) and
  those of MIL-HDBK-338B, section 10.4 (10.18, 10.21 and 10.22);
  `kinds.definitions` gives each with its sources.
    - Both also count the time an item stands by, ready but not used, as time
      up in the operational one; a diagram has no such time.
    - The handbook's own section 5.7.1 calls "achieved" what has the delays
      in it.
    - J. T. Selvik and E. P. Ford, who set out the terms of ISO 14224 ("Down
      Time Terms and Information Used for Assessment of Equipment Reliability
      and Maintenance Performance", in *System Reliability*, IntechOpen, 2017,
      section 2.7), have beside the operational one an "intrinsic" one, MTTF /
      (MTTF + MTTRes), with no planned work but with the waits for a repair in
      its time to restore (MTTRes): this diagram's, its delays kept and its
      planned work given no duration.
    - IEC 60050-192 has an inherent one without the delays (192-08-02), as
      here, and the operational one (192-08-03), but no "achieved" one.

## Availability over time (exact)

With every component new at time 0, the probability that the system is up
at a time `t`, its **point availability** `A(t)`, is exact, and so is its
mean over a mission `[0, t]`:

```python
plant.point_availability([0.0, 1.0, 5.0, 50.0])   # array([1.    , 0.9808, 0.9565, 0.9536])
plant.point_availability(1.0)                      # -> 0.9808
plant.mission_availability(100.0)                  # -> 0.9544   mean over [0, 100]
plant.mission_availability([10.0, 100.0, 1000.0]) # array([0.962 , 0.9544, 0.9537])
```

Each component's `A(t)` follows from the distributions of its up and down
times by the renewal equation, solved numerically from
the first minutes on, however short the repairs are against the life (a
component with an exponential life and an exponential repair, new at 0,
has it in closed form; [Accuracy](../accuracy.md) says how close); the
components fail and are repaired independently, so the system's is the
exact system computation at theirs, at each time (see
[Concepts](../concepts.md#availability)). The curve starts at 1 (less any
units dead on arrival) and settles at `mean_availability()`, and a mission
average differs from the long-run value by about `b / t`, for a constant `b`
of the components' up and down times. `b` is positive unless the lives vary
more than exponential ones do, and largest for components that wear out,
which fail less early on. A mission of decades costs no more than one of
hours: past the time the components have settled, the integral is extended
exactly.

Both take `working_nodes`, `broken_nodes` and `method` as
`mean_availability` does, and cover what it covers: age and block
replacement, nested RBDs, and hidden failures, for any life, tested and
repaired in no time or not, with tests that find every failure or miss
some (see [a life that wears out](system-maintenance.md#a-life-that-wears-out) and
[tests and repairs that take
time](system-maintenance.md#tests-and-repairs-that-take-time)). A test that can last as
long as its interval raises `NotImplementedError`; simulate it. Each component's curve is
computed on a grid of 1,000 steps over its typical up time, and on finer ones
in its first hours. What happens at an exact time, such as a scheduled
replacement, is followed from that time on. So a point value just after one is
as close as at any other time, however short the repair then under way.

A small unavailability, a redundant safety function's `1e-16`, say, is lost
below one less a number next to 1: `1 - point_availability(t)` cannot hold
it. `point_unavailability` and `mission_unavailability` (#237) work it out
in its own right, as `mean_unavailability` does in the long run: from each
component's own chance of being down, whatever its maintenance, tests and
state at the start (in closed form for one with an exponential life and
repair, and no maintenance or tests, new at 0):

```python
valve = {
    "reliability": surv.Exponential.from_params([1e-9]),
    "repairability": surv.Exponential.from_params([1 / 8]),
}
pair = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": valve, "b": valve}
)
1 - pair.point_availability(1000.0)   # -> 1.11e-16   the floor of a float
pair.point_unavailability(1000.0)     # -> 6.4e-17    (8e-9 squared)
pair.mission_unavailability(8760.0)   # -> 6.391e-17  from new, over a year
```

!!! note "A window's length, by its name"
    The methods name a window's length for what it is to them: `t`, the
    times (or missions' lengths) of the exact values over time
    (`point_availability`, `mission_availability`, `expected_events`,
    `expected_cost`); `t_simulation`, the window a simulation runs over
    (`availability`, `cost`, `compare`, `simulate_timelines`); `horizon`,
    the time a count or a cost is totalled over (`spares_demand`,
    `total_cost`, `allocate_redundancy`); and `window`, the window an
    importance measure is averaged over (#235). Each runs from 0, every
    component new, unless a `state` is given.

## Reliability until the first failure (exact)

Availability answers "is it up at time `t`?" Often the question is harder: "will it run to `t` **without a single system failure**?" A repair in between does not help a customer who has already seen an outage. This is the **reliability of the first failure**, `first_failure_sf`, and its mean, `mean_time_to_first_failure` (the mean time to the first system failure, MTTFF).

For a redundant system it is not the non-repairable diagram's reliability: a unit that fails can be repaired while its partner carries the load, so the pair lasts longer than the same pair without repairs. For a series system the two agree, since the first failure of any component is the system's.

```python
rate, repair = 0.01, 0.1          # per hour
part = {
    "reliability": surv.Exponential.from_params([rate]),
    "repairability": surv.Exponential.from_params([repair]),
}
duo = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": part, "b": part}
)
duo.first_failure_sf([100.0, 300.0, 1000.0])   # array([0.8663, 0.6345, 0.2133])
duo.mean_time_to_first_failure()               # -> 650.0
(3 * rate + repair) / (2 * rate**2)            # -> 650.0   closed form
```

The last line is the textbook mean for a repaired pair, `(3 lam + mu) / (2 lam^2)`. Without repairs the same pair would last `1.5 / lam` = 150 hours on average.

It is worked out without simulating in four cases, the first two exactly
(`analysis_routes()["first_failure_sf"].solver` names the one a diagram
takes: `"series"`, `"chain"`, `"phases"` or `"dates"`):

- **A series structure**: the product of each component's survival, from its state. Any life distributions work, and the repair times do not matter.
- **Exponential lives and repairs** (or instant repairs), with any `repair_crews`: the components' states form a Markov chain, as for [repair crews](#repair-crews). The states in which the system is down are made absorbing, so the reliability is the chain's chance of not being absorbed by `t`, and the mean time is one linear solve. A chain of up to 512 states (nine units, with a crew each) takes any rates and any time; a larger one is followed step by step, and refuses a time too long for its fastest rate. A unit whose repair is `"instant"` is never seen down, but its failure is the system's first if the system is down at that instant: beside a unit under repair, say.

- **Any other lives and repairs** (Weibull, gamma, lognormal, a fitted model), in the same chain. A chain's states hold no clock, so how far each life and each repair under way has gone is followed beside them: one that a component has at the start by its own distribution, and each later one as a sum of a few exponentials that is as close to it as asked. They are followed closer and closer until two levels in a row agree to `rtol`: by default 1e-3 of each probability of failing by a time, or of not failing by it, whichever is less, and of the mean for `mean_time_to_first_failure`. All the times asked for are read from the same run. A gamma life of whole shape (an Erlang) is a chain's own already, and exact.

```python
part = {
    "reliability": surv.Weibull.from_params([1000, 2]),
    "repairability": surv.LogNormal.from_params([np.log(10), 0.5]),
}
wear = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": part, "b": part}
)
wear.first_failure_sf([300.0, 1000.0, 2000.0])  # array([0.99927, 0.98477, 0.95649])
wear.mean_time_to_first_failure()               # -> 35541
```

Each series factor of the structure is chained on its own (the first failure of independent parts in series is the first of theirs), and components that are alike are counted rather than told apart. So what limits this route is the largest redundant part, and how many of its components that are not exponential differ:

| The redundant part | Time taken |
|---|---|
| Two units, alike or different | 1 s |
| Three units, alike or different | 2 to 4 s |
| Four units that are alike | 3 to 4 s |
| Four different units | 7 to 21 s |
| Three needed of five alike, or four of six | 5 to 12 s |
| Two trains of six different components each, one in each train wearing out, the others exponential | 8 to 10 s |
| Three trains of three different components each, one in each train wearing out, the others exponential | 16 to 23 s |

Each unit here has a Weibull life and a lognormal repair of its own (the trains' repairs are exponential), and the times are one processor core's for three values of `first_failure_sf`, or for the mean. A coupling between the units (limited repair crews, dependencies) and lives of very wide spread take longer.

A part too large refuses. So do values that do not settle to `rtol`, saying how far they agree (a looser `rtol` takes them); lives of so wide a spread that they would take minutes to follow; and a chance of lasting so tiny that it comes of a few lives far longer than the rest. `analysis_routes()` says so in the route's `may_refuse`, as this depends on the times and `rtol` asked.

- **Tests and planned replacements at an interval**, whatever the lives. Each date is known, and between two of them the system follows the same chain as above, so it is followed from date to date: on one a failure nobody saw is found, a unit goes off line, or a new one is put in. Tests may take time, miss failures and be staggered (`offset`), and replacements may go by age, by block dates or by a list of dates, and take time or none. Dates that repeat together are followed by doubling their cycle, so forty years of weekly tests take no longer than one.

```python
pump = {
    "reliability": surv.Weibull.from_params([20000, 3]),
    "repairability": surv.LogNormal.from_params([np.log(24), 0.7]),
}
eight_hours = surv.ExactEventTime.from_params([8.0])


def pair(**work):
    unit = {**pump, **work}
    return RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": unit, "b": unit}
    )


year = 8760.0
pair().mean_time_to_first_failure() / year   # -> 595.8   years, never replaced before they fail
at_an_age = pair(preventive={"interval": 4000.0})
at_an_age.mean_time_to_first_failure() / year / 1000   # -> 467.3   thousand years, at 4,000 h, in no time
off_line = pair(preventive={"interval": 4000.0, "duration": eight_hours})
off_line.mean_time_to_first_failure() / year / 1000    # -> 14.05   and with 8 h off line each time
```

Nearly every failure of the last pair is one pump failing in the 8 hours that the other is being replaced. A system that planned work takes down has *not* failed, and what fails while it is down for it is no failure of the system: both are the simulation's rules, and those of `first_failure_bounds`. Two such units take up to some seconds, and three sometimes; a larger part is mostly refused. So is a time just after one at which many units are due together at an age, where the levels do not agree closely enough (a looser `rtol` takes it). A single unit whose planned work or tests take a time that varies is followed the same way, so it too may be refused where hardly any last so long (its mean is given).

Common-cause groups and standby groups (load-sharing groups and blocks of identical units too) are in the chain, exactly when their units have exponential lives and repairs: a group's shared causes strike its members together, as the simulation's do, and a standby group's own chain of its units goes beside the rest, from every unit ready or, with `state="stationary"`, from its long-run state. Units of any other lives and repairs are followed as above, from new: the members of a [`Shocks`](common-cause.md) group (and of any other whose lives are exponential, whatever their repairs), and the units of a [standby group](#standby-groups), of two, three or, mostly, no more.

```python
from repyability import BetaFactor, CCFGroup

duo_part = {
    "reliability": surv.Exponential.from_params([0.01]),
    "repairability": surv.Exponential.from_params([0.1]),
}
tied = RepairableRBD(     # the exponential pair above, a tenth of its failures shared
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
    {"a": duo_part, "b": duo_part},
    ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1))],
)
tied.mean_time_to_first_failure()   # -> 441.4 (650 without the common cause)
```

A sub-system (a nested `RepairableRBD`) is drawn into the diagram in its place for these, its components each as `(node, component)`, so it takes the same route as the system drawn flat, unless something couples it (repair crews that jobs wait for, in it or beside it; common-cause, maintenance or shutdown groups in it) or it is given a state. Anything else (replacement on condition, maintenance groups and shutdowns; a redundant part with units that may be dead on arrival and no dates; a standby group of units that are not exponential from its long-run state; a coupled sub-system; a redundant part too large) refuses and says why. `method="simulate"` then estimates it from simulated histories (the share with no failure by `t`; the mean needs a `t_simulation` and is a lower bound if some runs do not fail by then). Pass `state` to start from the plant as it is now, as `point_availability` does; a unit that is down is in a repair.

### Bounds where the exact values refuse

Two values worked out without simulating bracket the first failure wherever the expected events are (maintenance on condition, and redundant parts too large for the exact values included). The system has failed by `t` at least as often as it is down at `t`, and no more often than its expected number of failures in `[0, t)`, plus the chance `D` that the `state` it starts from has it down already (none from new: a unit dead on arrival is a failure at 0). With `Q` the unavailability and `W(t)` the expected failures, `1 - D - W(t) <= R(t) <= 1 - Q(t)`. `first_failure_bounds` returns both, with the values they come from:

```python
part = {
    "reliability": surv.Weibull.from_params([1000, 2]),
    "repairability": surv.Exponential.from_params([0.1]),
}
wear = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": part, "b": part}
)
bounds = wear.first_failure_bounds([1000.0, 5000.0, 20000.0])
bounds.lower                       # array([0.9865, 0.8864, 0.5129])
bounds.upper                       # array([0.9999, 0.9999, 0.9999])
wear.first_failure_sf(             # array([0.9868, 0.8939, 0.6079])
    [1000.0, 5000.0, 20000.0], method="simulate", mc_samples=20_000, seed=1
)
wear.mean_time_to_first_failure_bound()   # -> 20519.2 (simulated: about 40,000)
```

The lower bound is close while `W(t)` is well under 1: at 1000 hours it is a few parts in ten thousand below the simulated value; at 20,000 hours, where about half a failure is expected, the lower bound says little, and the upper bound, the availability, says less (the pair is rarely down, but often has been). The upper bound is 1 where the system can be down for planned work (maintenance, tests or shuts that take time), as it can then be down without having failed (`bounds.planned_outages`). `mean_time_to_first_failure_bound` integrates the lower bound to where it reaches 0: a lower bound of the mean, close where failures are rare before the first is likely. Where the first failure is exact, it lies within the bracket.

## Expected events over a window (exact)

From the same curves, the expected number of system failures in a window
`[0, t)` from new is exact, and so is everything else the simulation counts
on average:

```python
plant.expected_failures([10.0, 100.0, 1000.0])   # array([ 0.3384,  3.4853, 34.9538])
window = plant.expected_events(100.0)
window.system_failures    # -> 3.485   the simulation below finds 3.508
window.system_downtime    # -> 4.556   = 100 * (1 - plant.mission_availability(100))
window.node_failures      # {'A': 9.099, 'B': 9.099, 'C': 1.925}
window.node_downtime      # {'A': 9.008, 'B': 9.008, 'C': 3.772}
```

A component's failure takes the system down if the component is critical
then, which, the components being independent, it is with probability its
Birnbaum importance at their availabilities at that time. So the system's
expected failures are the time-dependent form of the Birnbaum/Vesely
formula,

```text
E[system failures in [0, t)] = ∫₀ᵗ Σᵢ I_B,i(s) dMᵢ(s)
```

with `Mᵢ(s)` component *i*'s expected failures by `s`, which its renewal
equation gives on the grid of its point availability (in closed form for an
exponential life and repair). In the long run they come at
`system_failure_frequency()`: `3.497` per 100 here.
[`ExpectedEvents`][repyability.ExpectedEvents] holds the system's expected
failures, planned outages and downtime, and each component's failures,
corrective actions (at which its repair and replace costs are charged: its
failures, or for hidden failures those a test finds), preventive replacements,
tests and downtime.

- **Events at exact times are counted exactly.** An event at `t` itself
  falls after the window, as in the simulation, so windows one after
  another add up; components replaced at the same age or block times, or
  dead on arrival together, take the system down once.
- **They cover what `point_availability` covers** (age and block
  replacement, nested RBDs, hidden failures),
  take `working_nodes`, `broken_nodes` and
  `method`, and take an array of windows as well as one. A window of decades
  costs no more than a few years: past the time the components settle, the
  counts grow at their long-run rates.
- **Only the means are exact.** How much the counts vary, and the chance of
  no failure in the window, come from the simulation.

`expected_cost` prices the same events (see
[Costs](costs.md#the-expected-cost-of-a-window-exact)).

## How often it fails at a time, and while it is up (exact)

`expected_failures` counts the failures of a window. Two rates say how often
they come at a time `x`: `failure_frequency(x)`, the failures per unit of time
then, and `vesely_rate(x=x)`, the failures per unit of the time the system is
up. Each has a long-run value:

```python
plant.failure_frequency([0.0, 1.0, 10.0, 100.0])   # array([0.02  , 0.0308, 0.035 , 0.035 ])
plant.system_failure_frequency()                   # -> 0.03497
plant.vesely_rate(x=[0.0, 1.0, 10.0, 100.0])       # array([0.02  , 0.0314, 0.0367, 0.0367])
plant.vesely_rate()                                # -> 0.03667   = 1 / plant.mean_up_time()
```

From new, only the valve can stop the plant, at 0.02 an hour. A pump does too
once the other is in repair, and within ten hours that happens as often as it
ever will. Each component's own failures count where it is critical, `w(x) =
Σᵢ I_B,i(x) wᵢ(x)`, the integrand of the formula above. A component's own are
its life's density for the unit in service at 0, with the failures of the
units that have followed it, from its renewal equation (for a constant
failure rate, that rate times its availability); with repair crews and
common-cause groups, their chains' rates in each state.

The second is the first over the availability, `λ_V(x) = w(x) / A(x)`: the
**Vesely rate**, or conditional failure intensity. Of the plants found up at
`x`, it is the share that fails, per unit of time. The standard's names for
these rates (IEC 61703), and the methods that give them:

| IEC 61703 | Here |
|---|---|
| instantaneous (unconditional) failure intensity, `w(t)` | `failure_frequency(t)` |
| asymptotic failure intensity | `system_failure_frequency()` |
| mean failure intensity over `[0, t]` | `expected_failures(t) / t` |
| conditional failure intensity, or Vesely failure rate, `λ_V(t)` | `vesely_rate(x=t)` |
| instantaneous failure rate (the hazard rate) | `hf(t)`, of a diagram that is not repaired |

**The Vesely rate is not a hazard rate.** A hazard rate is given that the
system has not failed since the start; the Vesely rate, only that it is up now,
however often it has failed and been repaired. The two are the same for a
system that is not repaired, and a single component of constant failure rate
has that rate at every time by either. For a redundant system that is repaired
they are close while its failures are rare, and no more. For the exponential
pair of [the first failure](#reliability-until-the-first-failure-exact),
`exp(-∫λ_V)` is an estimate of the chance of no failure by 1000 hours, which
`first_failure_sf` gives exactly:

```python
duo.vesely_rate()                                             # -> 0.0016667   2 rate**2 / (repair + 2 rate)
hours = np.arange(0.5, 1000.0)
np.exp(-1000.0 * np.mean(duo.vesely_rate(x=hours)))           # -> 0.1916   the estimate
duo.first_failure_sf(1000.0)                                  # -> 0.2133   exactly
```

- **They take what `expected_failures` takes**, `state=` too, but for
  components replaced on a calendar (block replacement, on condition at
  inspections, planned shutdowns) or repaired but not renewed in repairs that
  take time, and some standby pairs, demands and upgraded parts, whose
  failures are counted but not followed at an instant. There they refuse, saying so: the
  difference of `expected_failures` over a short window gives the rate, and
  the long-run values stand.
- **A failure at an exact time has no rate**: a unit dead on arrival at the
  start, a life known exactly. `expected_failures` and the long-run values
  count it, and the rates at a time leave it out. At the time of a replacement
  they are the rates just after it.
- **Where the system never settles** (periodic tests, planned outages), the
  long-run values are means over the period: `vesely_rate()` is then the
  failures per unit of the time spent up, which is `1 / mean_up_time()` only
  where no outage is planned.

## From the plant as it is now

The analyses over time above start with every component new. Given the
components' current states instead, the same methods answer the
condition-based question: *given the plant as it is today, what are its
availability, failures, cost and capacity over the next month?* Pass
`state={node: NodeState(...)}` (see [`NodeState`][repyability.NodeState]):

- **up, at an age:** `NodeState(age=420.0)`, the time since the unit was
  put into service as new. What is left of its life has the survival
  function `R(a + s) / R(a)`, and under age replacement it is replaced when
  it reaches the age, `T - a` from now (at once if it already has);
- **down:** `NodeState(alive=False, down_for=6.0)`, how long it has been
  down so far, in a repair or (`maintenance=True`) in its preventive
  maintenance. What is left of that has the survival function
  `G(r + s) / G(r)`, and the unit is then new;
- **on a calendar:** `since_scheduled`, the time since its last block
  replacement or test, so that the next falls `interval - since_scheduled`
  from now: 0 where one has just been done, the whole `interval` where one is
  due now and still to be done. Give the unit's `age` with it, as the one
  does not say the other: `NodeState(age=420.0, since_scheduled=120.0)`, or
  `age=0` for a unit put in just now, between two dates. A unit with
  hidden failures is known to have been up only at its last test (or when
  put into service, if that was since): it may have failed since, unseen,
  and the next test finds it. So its age alone is refused too: a valve put in
  2,000 days ago and last tested 500 days ago is
  `NodeState(age=2000.0, since_scheduled=500.0)`;
- **its next planned replacement moved:** `due_in`, the time from now to it,
  where that is not when its policy has it. `NodeState(age=700.0,
  due_in=300.0)` is a pump replaced at 800 hours whose replacement has been
  put off by 200, `due_in=0.0` one that is to be replaced now, and
  `due_in=math.inf` one that is to run until it fails.
  The policy goes on after it: at an age, the next unit is due at its own; on
  block dates, those before the time given are left out and the rest stay
  where they are. There `due_in` may also be the times of the next few, in
  order: `(50.0, 900.0)` brings the date in 100 hours forward to 50, and keeps
  the one after it, on a calendar of 800;
- **repaired imperfectly, at a virtual age:** `NodeState(age=a,
  virtual_age=v)`, its virtual age `v` at its last repair and its operating
  time `a` since (#269); its life left is drawn from virtual age `v + a`,
  and its next repair takes the virtual age on from `v` by the whole `a`
  plus that life. One down is at virtual age `v` once its repair is over.
  For a unit of a fitted surpyval `GeneralizedRenewal`, `unit_states()`
  gives its `virtual_age` now and `since_failure`: give
  `age=since_failure` and `virtual_age=virtual_age - since_failure`. The
  simulations take it (not the exact methods), for a component with no
  `replace_after`, maintenance or tests;
- **called on now, and it may not start:** `NodeState(age=300.0,
  start_probability=0.97)`: with that chance it starts, and is as the rest
  of the state says; otherwise it is down from now, its repair just begun
  (see [below](#a-window-that-begins-with-a-call));
- **a [Markov component](#markov-components), in one of its states:**
  `NodeState(state="degraded")`, by the state's name. How long it has been in
  it does not matter, as its moves are at constant rates;
- **a nested RBD:** a dict of its own components' states;
- **long in service, state unknown:** `state="stationary"` puts every
  component in its long-run state (one on a calendar at its
  `since_scheduled`; for one component, `NodeState(stationary=True,
  since_scheduled=...)`).

A component left out starts new, and every component's later units are new,
as from new.

```python
from repyability import NodeState

pump = {
    "reliability": surv.Weibull.from_params([1000.0, 2.5]),
    "repairability": surv.LogNormal.from_params([3.0, 0.5]),
    "preventive": {"interval": 500.0, "duration": surv.Weibull.from_params([8.0, 3.0])},
}
pumps = RepairableRBD([("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": pump, "b": pump})
now = {"a": NodeState(age=420.0), "b": NodeState(alive=False, down_for=6.0)}

pumps.point_availability([0.0, 12.0, 24.0], state=now)  # array([1.    , 0.9952, 0.9972])
month = pumps.expected_events(720.0, state=now)
month.system_failures                 # -> 0.0195   a failing while b is repaired
month.system_planned_outages          # -> 0.0188
month.node_preventive                 # {'a': 1.781, 'b': 0.8497}   a's due in 80 h
pumps.mission_availability(720.0, state=now)           # -> 0.9996
pumps.mission_availability(720.0)                      # -> 0.9942   from new
pumps.expected_events(720.0).system_planned_outages    # -> 0.7304   both reach 500 h together
pumps.mission_availability(720.0, state="stationary")  # -> 0.9996   = mean_availability()

# The replacement of a put off, from 80 hours from now to 300:
later = {**now, "a": NodeState(age=420.0, due_in=300.0)}
put_off = pumps.expected_events(720.0, state=later)
month.node_failures["a"]              # -> 0.2345
put_off.node_failures["a"]            # -> 0.3961
put_off.node_preventive["a"]          # -> 0.8641   was 1.781
```

From new, both pumps reach their replacement age at once, and most of
those months' outages are the two being maintained together; as the plant
is, they are out of step, and the month's risk is the old pump failing
before the other is back.

- **The exact methods** (`point_availability`, `mission_availability`,
  `expected_failures`, `failure_frequency`, `expected_events`,
  `expected_cost`, `point_capacity` and `mission_capacity`) take `state=`
  wherever they work from new. Under block replacement, the unit's own curve runs to its first
  block time, and the interval-by-interval solution from there. A unit
  whose hidden failures are repaired at once cannot be down in them.
- **The simulation** (`availability`, `cost`, `compare`, `simulate_chunk`,
  `shards` and `initialize_event_queue`) takes the same states. A component started
  from one draws what is left of its life, repair or maintenance from one
  uniform of a stream of its own, by the inverse transform of its
  conditional distribution, so a seeded run is reproducible and a run from
  new is unchanged; it is simulated in Python. A simulation does not take
  the long-run start: give each component's state. With repair crews, a
  component down at the start holds a crew, so no more can be down than
  there are crews.
- **With repair crews**, the exact methods start the crews' Markov chain
  (see [below](#repair-crews)) from the components' states: each up, or
  down in a repair (how old it is, and how long it has been down, do not
  matter, as its life and repair are exponential), so no more can be down
  than there are crews; or every component in its long-run state
  (`state="stationary"`), not one alone, as the queue ties them together.
- **Not taken:** the state of a standby group (but its long-run state,
  `NodeState(stationary=True)`), and, by the exact methods, that of an
  imperfectly repaired component; leave them out (new).

### A window that begins with a call

**In plain words:** an emergency system stands by until it is called on,
and any of its components may then fail to start. How likely is it to be
up through the hours that follow, and how long will it be down?

Give each component its chance of starting with `start_probability`. The
components start or fail to start independently of each other. One that
starts is as the rest of its state says. One that does not is down from 0
with its repair just begun, as `NodeState(alive=False)` is. Each value is
then the mean of the values from every combination of starts, weighted by
their chances. Here a generator, a pump and a valve are all needed, for 72
hours:

```python
emergency = RepairableRBD(
    [("s", "generator"), ("generator", "pump"), ("pump", "valve"), ("valve", "t")],
    {
        "generator": {
            "reliability": surv.Weibull.from_params([1500.0, 1.4]),
            "repairability": surv.LogNormal.from_params([2.0, 0.6]),
        },
        "pump": {
            "reliability": surv.Exponential.from_params([1 / 2500.0]),
            "repairability": surv.Exponential.from_params([1 / 12.0]),
        },
        "valve": {
            "reliability": surv.Exponential.from_params([1 / 8000.0]),
            "repairability": surv.Exponential.from_params([1 / 4.0]),
        },
    },
)
call = {
    "generator": NodeState(age=300.0, start_probability=0.97),
    "pump": NodeState(start_probability=0.99),
    "valve": NodeState(start_probability=0.995),
}

emergency.point_availability([0.0, 8.0, 72.0], state=call)   # array([0.9555, 0.9751, 0.9902])
emergency.first_failure_sf(72.0, state=call)   # -> 0.8867   all start, and run 72 h without a failure
window = emergency.expected_events(72.0, state=call)
window.system_downtime    # -> 1.0076   0.6125 if they were sure to start
window.system_failures    # -> 0.0727   failures to start not among them
```

At the call the system is up with probability `0.97 × 0.99 × 0.995`, that
all three start; it then recovers as those that did not are repaired.

- **A failure to start is not one of the window's failures**, of the
  component or of the system, and its repair is not charged: like any
  component down in the state, it is in a repair that the window finds
  under way. The time it takes is downtime, unplanned, with its costs, and
  a system it leaves down has had its first failure at 0. To charge for
  those repairs too, add `1 - start_probability` times the repair's cost.
- **The exact methods** take it for every component that they take down at
  0, and work the combinations out together, not one by one: an
  independent component's curve is the mean of its two, and a Markov chain
  (of repair crews, a common-cause group, or the first failure) starts
  from the chance of each of its states. With limited crews, no more
  components may be down at 0, or fail to start, than there are crews.
- **A simulation** draws which components start, one uniform each from a
  stream of its own, and goes on as the simulation from the states it
  drew.
- A call later in the window is one of the component's
  [`"demand_times"`](#demands-at-set-times-or-at-a-rate-that-changes).

## Uncertain component models

The components' models are estimated from data, so the availability worked
out from them is uncertain too: *epistemic* uncertainty, about what the
models are, as opposed to the variability they describe.
`mean_availability_uncertainty`, `point_availability_uncertainty(x)`,
`mission_availability_uncertainty(t)` and `expected_cost_rate_uncertainty`
carry it to the system, as `sf_uncertainty` does for a [system that is not
repaired](reliability.md#uncertainty-in-the-component-models): each draw
gives the uncertain models plausible parameters, and the diagram, rebuilt
with them, its value, worked out as the diagram's own is. Here the pumps'
repairs are fitted to 20 repair times, and the valve's life to 15 failures:

```python
E = surv.Exponential.from_params
pump_repair = surv.LogNormal.fit(np.exp(np.linspace(-0.8, 0.8, 20)))   # fitted in surpyval
valve_life = surv.Weibull.fit(surv.Weibull.from_params([55.0, 1.5]).qf(np.linspace(0.05, 0.95, 15)))
fitted_plant = RepairableRBD(
    edges,
    {
        "A": {"reliability": E([0.1]), "repairability": pump_repair},
        "B": {"reliability": E([0.1]), "repairability": pump_repair},
        "C": {"reliability": valve_life, "repairability": E([0.5])},
    },
)
spread = fitted_plant.mean_availability_uncertainty(n_draws=1000, seed=0)
spread.nominal         # -> 0.9505   with the fitted models
spread.interval(0.9)   # (0.9396, 0.9596)
```

By default every model that is a surpyval fit with a parameter covariance
is drawn, from the normal approximation of its fit (and every Bayesian fit,
a life or a repair, from its posterior: a [credible
band](building.md#its-credible-band-carried-to-the-system)), and the nodes that hold
the same fitted object share its draws: here the pumps' repair, one input
keyed `("A", "B")`, and the valve's life. A component has several models,
its roles: its life (`"reliability"`), its repair (`"repairability"`), and
the durations of its preventive maintenance and of its tests
(`"preventive.duration"`, `"inspection.duration"`), named as
`parameter_sensitivity`'s levers. `uncertainty=` says which are uncertain,
and how, by node, by a tuple of the nodes of one population, or by
common-cause group (its model's parameters):

```python
import scipy.stats as st

known = {
    ("A", "B"): {
        "reliability": {"failure_rate": st.uniform(0.08, 0.04)},   # known to within 20%
        "repairability": "fit",
    },
    "C": "fit",   # every fitted model of the valve's
}
fitted_plant.mean_availability_uncertainty(known, n_draws=1000, seed=0).interval(0.9)
# (0.9385, 0.9600)
```

A role's uncertainty is given as a non-repairable node's is: `"fit"`,
distributions over its parameters, or a list of models (refits to bootstrap
resamples, say); one given without a role is the life's. Every draw of a
population, or of a common-cause group's members, gives them all the same
models.

The values over time take the components' states (`state=`), each draw starting
from them. A state that gives its unit a [model of its
own](condition-based.md#a-units-own-model) is refused, as the draws would take
that model as certain. Leave it out, and the draws are of the node's own life;
or work `mission_availability(t, state=...)` out once for each of a number of
models drawn from the unit's own fit.

**Whose uncertainty widens the interval.** `uncertainty_importance` splits
the variance among the inputs: by the delta method by default
(`parameter_sensitivity`'s derivatives, with the parameters' covariance),
whose shares add up to 1, or by Sobol indices estimated from draws
(`method="sobol"`):

```python
vega = fitted_plant.uncertainty_importance(uncertainty=known)
vega.first_order["C"]          # -> 0.81
vega.first_order[("A", "B")]   # -> 0.19
```

The valve's life is most of it, so more valve failures would narrow the
interval most. `of=` picks the quantity: the long-run availability (the
default), the availability at the times `x` (`"point_availability"`) or
over missions of the lengths `x` (`"mission_availability"`), from new or
from `state=`, or the cost rate (`"expected_cost_rate"`). See
[Sensitivities](greeks.md#vega-whose-uncertainty-widens-the-answer) for a
station with maintenance.

- **One evaluation a draw.** In the long run a draw takes a fraction of a
  millisecond; over time, the components' curves, tens of milliseconds for
  one that wears out.
- **Quasi-random draws.** `sampling="sobol"` takes the draws from a
  scrambled Sobol sequence rather than from random numbers: points that
  fill the parameters' range evenly, so the mean and the percentiles settle
  with fewer draws. Here 256 such draws put the mean availability within
  about `3e-5` of what many thousands settle on, and 256 random draws some
  `3e-4` away.
  The non-repairable methods take it too.
- **What the diagram refuses, the draws do.** Each draw's value is worked
  out as the diagram's own, so the uncertainty is refused where the value
  is, and `analysis_routes()` says so.
- **More draws do not narrow the interval**, they only place its ends more
  precisely. More failure data, refitted in surpyval, narrows it.

## Availability over time (simulated)

`availability(t_simulation, ...)` runs `mc_samples` independent simulations of the
system from time 0 (everything new, except any `broken_nodes`, or from the
components' [current states](#from-the-plant-as-it-is-now) with `state=`) to
`t_simulation`, and averages them: the same curve as `point_availability`,
with the histories behind it, which also give the failure counts, downtime,
costs and criticality measures over the window:

```python
result = plant.availability(t_simulation=100.0, mc_samples=2_000, seed=0)
result.timeline[:3]       # array([0.    , 0.0577, 0.0624])  times the mean availability changes
result.availability[:3]   # array([1.    , 0.9995, 0.999 ])  mean availability at those times
result.availability[-1]   # -> 0.9600   at t = 100
np.interp(50, result.timeline, result.availability)   # -> 0.9553   at t = 50
```

| Argument | Meaning |
|---|---|
| `t_simulation` | The length of each simulated history. |
| `mc_samples` | The number of histories `N` (default 10 000). Error shrinks like `1/√N`. |
| `seed` | Seeds the run for reproducibility: each component draws from random streams of its own (see [Random streams](simulation.md#random-streams)). numpy's global RNG is left as it was. |
| `working_nodes`, `broken_nodes` | Components that never fail, or that are down throughout. |
| `method` | `"p"` or `"c"`, for deciding whether the system is up; same result. |
| `verbose` | Show a progress bar. |
| `tolerance`, `confidence`, `max_samples` | Simulate until the mean availability over the window is known to within `tolerance` (see [Simulation precision and speed](simulation.md#simulating-to-a-tolerance)). |
| `antithetic` | Simulate in antithetic pairs, for a more precise mean from the same `mc_samples` (see [Antithetic pairs](simulation.md#antithetic-pairs)). |
| `n_jobs` | Run the simulations on several CPUs, with the same result as on one (see [Parallel runs](simulation.md#parallel-runs)). |
| `engine` | `"python"`, `"numba"` (compiled) or `"auto"`, the default: the same results, faster compiled (see [The compiled engine](simulation.md#the-compiled-engine)). |
| `demand` | With node capacities, the demand the delivered fraction is measured against (see [System capacity](capacity.md#over-a-window-simulated)). |
| `control_variate`, `conditional` | How the mean over the window is estimated: by default exactly where the exact methods take the system, and given the histories of the few nodes they do not take otherwise (see [Exact or simulated?](simulation.md#exact-or-simulated)); `control_variate=False` keeps the simulations' own mean. |

The curve starts at 1 and settles towards the long-run availability
(`0.9536` here). Its sampling error is available pointwise:

```python
result.availability_se[-1]                            # -> 0.004382   standard error at t = 100
lower, upper = result.availability_interval(confidence=0.95)   # Wilson band
lower[-1], upper[-1]                                  # (0.950, 0.9677)
```

`lower`/`upper` align with `result.timeline`, ready to draw as a band. The
mean availability over the whole window, the fraction of it the system was
up, has an interval of its own. This plant's components fail and are
repaired independently, so its mean over the window is exact
(`plant.mission_availability(100.0)`), and by default the interval is that
value, with no error; `control_variate=False` keeps the simulations' own:

```python
result.mean_availability_interval().estimate    # -> 0.9544   exact
own = plant.availability(t_simulation=100.0, mc_samples=2_000, seed=0,
                         control_variate=False)
window = own.mean_availability_interval(confidence=0.95)
window.estimate                   # -> 0.9543   simulated
window.lower, window.upper        # (0.9526, 0.9559)
```

To compare two designs, `faster.compare(plant, t_simulation)` gives how
much more of the window one is up than the other: exactly where both
designs' mission availabilities are worked out, and otherwise by simulating
them with common random numbers, far more precisely than two separate runs
(see [Comparing two designs](simulation.md#comparing-two-designs)).

### What the result holds

`availability()` returns an [`AvailabilityResult`][repyability.AvailabilityResult]:

| Attribute | Meaning |
|---|---|
| `timeline`, `availability` | The mean availability curve. |
| `availability_se`, `availability_interval(confidence)` | Its sampling error. |
| `uptimes`, `mean_availability_interval(confidence)` | Each history's up time, and the interval of the mean availability over the window. |
| `antithetic` | Whether the histories ran in antithetic pairs. |
| `system_uptime`, `system_downtime` | Total up and down time over all histories. |
| `system_failures`, `system_restorations` | Counts over all histories. |
| `system_planned_outages` | The times preventive maintenance or a test took the system down (not failures). |
| `node_uptime`, `node_downtime` | Per-node totals. |
| `mean_up_time`, `mean_down_time`, `failure_frequency` | Simulation estimates of the exact MUT, MDT and frequency above. |
| `n_simulations`, `time_simulated_to` | `mc_samples` and `t_simulation`. |
| `criticalities` | The criticality measures (below). |
| `cost` | The simulated costs, or `None` when nothing is priced (see [Costs](costs.md#the-simulated-cost-distribution)). |
| `capacity_timeline`, `capacity`, `capacity_time`, `mean_capacity`, `demand`, `delivered`, `delivered_fraction`, `sample_delivered_fraction`, `delivered_fraction_interval(confidence)`, `delivered_control` | With node capacities: the mean capacity over time, the time at each capacity, and the fraction of the demand delivered, exact where `mission_capacity` works it out, as `mean_availability` is (see [System capacity](capacity.md#over-a-window-simulated)). `None` without capacities. |

```python
result.mean_up_time      # -> 28.08    against the exact 27.27
result.failure_frequency # -> 0.033985 against the exact 0.03497
```

Its values are attributes and properties; what takes a confidence level,
an interval, is a method. The result also behaves as a read-only mapping
(`result["availability"]`, `result.keys()`, `dict(result)`), so dict-style
code keeps working, and `result.to_dict()` gives it as plain data, ready for
`json.dumps` (#235).

### Criticality measures

`result.criticalities` holds four measures computed from the simulated
histories. Each has an "up" and a "down" (or a "system" and a "component")
view:

```python
c = result.criticalities
c.operational_criticality_index.down   # {'A': 0.2407, 'B': 0.2405, 'C': 0.8334}
c.failure_criticality_index.per_system_failure   # {'A': 0.2247, 'B': 0.2238, 'C': 0.5516}
c.failure_criticality_index.per_system_failure["C"]   # -> 0.5516
```

| Measure | `up` / `by_system` / `per_system_failure` | `down` / `by_component` / `per_component_failure` |
|---|---|---|
| `operational_criticality_index` | Time node and system were both up, over system uptime. | Time node and system were both down, over system downtime. |
| `iou` | Intersection over union of the node's and the system's up time. | Same for down time. |
| `failure_criticality_index` | Fraction of system failures this node's failure caused. | Fraction of this node's failures that failed the system. |
| `restoration_criticality_index` | Fraction of system restorations this node's repair caused. | Fraction of this node's repairs that restored the system. |

Here the valve caused 55% of system failures although it fails a fifth as
often as a pump, and 99% of its failures took the system down: the pumps are
redundant and it is not. A node's failure "causes" a system failure when it
is the event that takes the system from up to down.

To keep each simulation's histories whole rather than these totals, every
component's and the system's with the component behind each system
failure, use `simulate_timelines` (see [Timelines](timelines.md)).

## Repair crews

By default every failed component is repaired at once, as though each had a
crew of its own. `repair_crews` limits how many repairs can proceed at once.
A plant with one technician repairs one pump while the next waits, so it is
down more often, and for longer:

```python
pump = {"reliability": surv.Exponential.from_params([0.1]),     # MTTF 10 h
        "repairability": surv.Exponential.from_params([0.5])}   # MTTR 2 h
three = [("s", p) for p in "xyz"] + [(p, "t") for p in "xyz"]
one_crew = RepairableRBD(three, {p: dict(pump) for p in "xyz"}, repair_crews=1)
one_crew.mean_availability()    # -> 0.9746
result = one_crew.availability(20_000.0, mc_samples=40, seed=1)
result.system_uptime / (40 * 20_000.0)          # -> 0.9750   simulated
RepairableRBD(three, {p: dict(pump) for p in "xyz"}).mean_availability()   # -> 0.9954   a crew each
```

(With one crew the number of pumps down is the machine-repair model's
birth-death chain, and the system is down when all three are.)

- **What needs a crew.** Every job that brings a component back up: a repair
  or replacement, preventive maintenance that takes time, and a test that
  takes time (with the repair of any failure it finds). The component is
  down from when the job falls due until it is done. Maintenance or a test
  in no time needs no crew. A repair with [a delay before it
  starts](#a-delay-before-the-repair-starts) asks for its crew once the
  delay is over, so the delay keeps no crew from other work; such a diagram
  is simulated.
- **The queue.** A job that finds every crew busy waits. The next crew to
  finish takes the waiting job of the highest `"priority"` (a component
  spec key, by default 0), and of those the one that fell due first, and
  stays with it until it is done. A test that waits keeps the component
  off-line, and it does not age. A job with `"instant"` repair takes a crew
  for no time: it waits only when every crew is busy.
- **Nested RBDs** have crews of their own: a nested `RepairableRBD`'s
  components are repaired by its `repair_crews`, not by its parent's.
- **What the crews cost.** `crew_cost_rate=` pays each crew per unit time,
  busy or not, in every cost result under `"crews"` (see
  [paying the repair crews](costs.md#paying-the-repair-crews)).
- **A call-out crew.** `call_out={"when_waiting": k, "fee": f, "rate": c}`
  is one crew more that comes when a job is the `k`-th waiting and leaves
  at the first end of a job that leaves a crew with none to take, at a fee
  each time and a rate while engaged; the chain below and the simulations
  have it (see [a call-out crew](costs.md#a-call-out-crew)).
- **A delay, and working hours.** `crew_delay=` is the time a crew takes to
  start on a repair, and `crew_hours=` the shifts it works: see [crews that
  take time to come](#crews-that-take-time-to-come) and [crews that work
  shifts](#crews-that-work-shifts).
- **Exact long-run values.** With fewer crews than components, components
  wait for each other, so they no longer fail and recover independently
  (`crews_couple()` says whether that is so of a diagram).
  When the components the crews work on all have exponential lives and
  exponential (or instant) repairs, with no scheduled maintenance or
  inspection, the system is a Markov chain: its state is which components
  are under repair and which are waiting, in the order the crews will take
  them. `mean_availability`, `node_availability`,
  `system_failure_frequency`, `mean_up_time`, `mean_down_time`,
  `mean_time_between_failures`, `expected_cost_rate`, `total_cost` and
  `capacity_distribution` solve it exactly. ([How large such a system may
  be](#how-large-a-system-the-crews-may-have) is below.) A
  component held working or broken (`working_nodes`, `broken_nodes`) needs
  no crew, and the others share them. The chain takes
  [common-cause groups](common-cause.md) in too: a shared cause fails the
  members it names that are up at once, and they join the queue in the
  diagram's order, as the simulation takes [events at one
  instant](simulation.md#events-at-one-instant), however many a cause
  strikes.
- **Over time.** From new, or from the components' states, the same chain
  is followed over time by uniformization: its state after a Poisson
  number of steps of a discrete chain, taken until it has settled at its
  long run. (A chain of up to 64 states takes a short time
  so, and then doubles it, so its rates may be as far apart as you like.)
  `point_availability`, `mission_availability`,
  `expected_failures`, `failure_frequency`, `expected_events`,
  `expected_cost`, `point_capacity` and `mission_capacity` come from it. A nested RBD, with crews of its own,
  is independent of the chain: the availability over time is worked out for
  each pattern of the nested RBDs up and down, weighted by their own
  availabilities. Their failures count as another node's would, each at
  its importance over the chain and the other nested RBDs' patterns, and
  the capacity is worked out for each combination of their levels, the
  integrals by quadrature (#162).
- **Importance.** Under dependence the textbook formulas, products of the
  components' availabilities, no longer hold, so the measures are taken
  from their definitions: Birnbaum's is the system's long-run availability
  with the component held working less that with it held failed, each from
  the chain solved without it (held, it needs no crew), and the improvement
  potential, RAW and RRW are built on the same values; the criticality and
  Fussell-Vesely measures are probabilities over the chain's states. Here a
  pump held down leaves the other two to share the crew, so it matters
  about twice as much as with a crew each. With a crew for each component
  they are the independent ones.
- **Lives that wear, and repairs of any kind.** How far each life and each
  repair has gone is then followed beside the chain's states, as [the first
  failure](#reliability-until-the-first-failure-exact) follows it: each as a
  sum of a few exponentials, closer and closer until two levels in a row
  agree. So the same methods work the same values out, in the long run, over
  time and from a state, with priorities, a call-out crew, a delay before the
  crews start and common causes too; numerically, to the [accuracy
  standard](../accuracy.md). It suits a few components ([how
  many](#how-many-components-that-wear) is below). One case needs none of
  that: in the long run, where every repair is exponential, all at one rate,
  and is taken first come, first served, only the mean of each life counts (a
  result of Baskett, Chandy, Muntz and Palacios, 1975), and the chain is that
  of exponential lives.
- **What is simulated.** Scheduled maintenance, inspections, imperfect repair,
  standby groups, crews that work shifts, a component's own `"repair_delay"`,
  lives that wear of which a share are dead on arrival, and chains that are
  too large make the exact values refuse,
  with the reason. The allocations of availability targets assume independent
  components, so they refuse whenever a job can wait;
  `allocate_redundancy` works each design out from the chain, its copies
  queueing with the rest, wherever `max_units` lets the copies and the
  components together outnumber the crews: one pump with one crew has a
  crew of its own, and its spare then waits for it (see
  [Costs](costs.md#buying-redundancy)). The simulations (`availability`, `cost`,
  `compare`) follow the queue whatever the components, in Python. With at
  least as many crews as components, nothing waits (but for a crew's delay
  or its hours), and every result is as without crews.

```python
one_crew.point_availability(5.0)       # -> 0.9865   five hours in
one_crew.mission_availability(24.0)    # -> 0.9805   over the first day
one_crew.birnbaum_importance()["x"]    # -> 0.0541   (0.0278 with a crew each)
routes = one_crew.analysis_routes()
routes["mean_availability"].route     # 'exact'
routes["point_availability"].route    # 'numerical'
routes["birnbaum_importance"].route   # 'exact'
```

### How large a system the crews may have

The chain's size is set by the queue. First come, first served, every order
in which the waiting components can have failed is a state of its own: seven
components with one crew make 13,700 states, eight make 109,601 and nine
986,410. Priorities fix much of the order: with a priority each, eight
components and two crews make 1,801 states, not 54,805. Up to 200,000 states
are followed, in a few seconds at most.

Past that the longest queues are left out, as they have next to no chance:
however many components there are, only so many are followed down at once, and
one that fails past them is mended at once. Ten pumps, of which nine are
needed, and two crews:

```python
ten = range(10)
duty = {"reliability": surv.Exponential.from_params([1 / 2000]),   # MTTF 2000 h
        "repairability": surv.Exponential.from_params([1 / 10])}   # MTTR 10 h
station = RepairableRBD(
    [("s", p) for p in ten] + [(p, "vote") for p in ten] + [("vote", "t")],
    {**{p: dict(duty) for p in ten}, "vote": PerfectReliability},
    k={"vote": 9}, repair_crews=2)
station.mean_unavailability()           # -> 0.001092
station.birnbaum_importance()[0]        # -> 0.0430
station.analysis_routes()["mean_unavailability"].route      # 'numerical'
```

How far off that can put a probability is worked out with it, and as many are
followed down at once as it takes for that to be at most 0.05% of the chance of
the rarest event that a value turns on. (That event is, for the component that
matters least, all of a minimal cut set that it is in being down: of its cut
sets, the likeliest.) What it leaves is mostly far less. The reason that
`analysis_routes()` gives says how many are followed. Where even 200,000 states
cannot hold it to that, the exact values refuse, and say so: a system of ten or
more components under a heavy load (its repairs a tenth as long as its lives,
say), or one that fails only with nearly all of them down. `crew_states` and the
capacities, which need every state, refuse a chain of more than 200,000 states.

### How many components that wear

Where lives or repairs are not exponential, the states also say how far each
has gone, so there are far more of them for each component. Components that are
alike (the same life, repair and priority) are counted rather than told apart.
Two of three pumps that wear, and one crew:

```python
wears = {"reliability": surv.Weibull.from_params([1100, 2.5]),
         "repairability": surv.LogNormal.from_params([2.0, 0.9])}
three = RepairableRBD(
    [("s", p) for p in "abc"] + [(p, "vote") for p in "abc"] + [("vote", "t")],
    {**{p: dict(wears) for p in "abc"}, "vote": PerfectReliability},
    k={"vote": 2}, repair_crews=1)
three.mean_unavailability()               # -> 0.000842
three.point_unavailability([500, 1000])   # -> array([0.000278, 0.000968])
three.birnbaum_importance()["a"]          # -> 0.0222
```

At first the three are new and seldom fail; at 1,000 hours they are all about
as worn as each other and fail close together, so the queue is longer than it
is in the long run, once their ages have drifted apart.

What limits this is how many components with such a life or repair there are,
and how many of them differ:

| The components | The long run | Over time |
|---|---|---|
| Two, alike or different | under 1 s | 2 to 4 s |
| Three, alike or different | 1 s | 4 to 8 s |
| Five alike | 1 s | 10 to 20 s |
| Four different | 3 to 10 s | 15 to 60 s, or refused |
| Seven alike | 4 s | refused |
| Five different | refused | refused |

(Each has a Weibull life and a lognormal repair; the times are one processor
core's, for the system's availability. The same sizes hold for components that
share a load, or need what another supplies, or that a common cause strikes.)
What comes of more states than it has room for is refused, and so is a value
on which two levels do not come to agree. This is known only once it has been
tried, so `analysis_routes()` says it in the route's `may_refuse`. And as the
values over time may take a minute, what simulates by default (`availability`,
`cost`, `compare`) does so of such a system: ask `mission_availability`,
`expected_events` or `expected_cost` for them.

`parameter_sensitivity` works such a system out four times or more for each
lever: some seconds for two components in the long run, and up to a few minutes
over time. Its slopes are right to about a ten-thousandth of the value they are
of. One that is much smaller than the value is known less well for its size, and
a warning says how well: what a change gains and what it loses then all but
cancel, as for the shape of a Weibull life of about 2, whose mean is next to the
least that any shape gives.

### Crews that take time to come

A repair often starts with a wait for whoever does it: a contractor drives
out, a crew is called in from home, a permit is written. `crew_delay` is the
time from when a crew takes a repair until its work starts: a number for a
fixed time, or a model of the time. Two pumps, either of them enough, and
one contractor who needs a day to get there and half a day to repair:

```python
duty = {"reliability": surv.Exponential.from_params([1 / 1000]),
        "repairability": surv.Exponential.from_params([1 / 12])}

def pumps(**crews):
    return RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": dict(duty), "b": dict(duty)}, repair_crews=1, **crews)

a_day = surv.Exponential.from_params([1 / 24])     # 24 hours on average
pumps().mean_unavailability()                      # -> 0.000281   he lives on site
pumps(crew_delay=a_day).mean_unavailability()      # -> 0.001895
```

Both pumps are down seven times as often. The delay counts twice: each pump
is down for longer, and he is held through it, so the pump that fails second
waits for the first one's delay and repair, and then for its own.

- **Before every job, or only when he is called.** By default the delay comes
  before every repair, as travel or a permit does. With
  `{"time": a_day, "per": "call"}` it comes only when an idle crew is called
  to a job: one that finishes a repair and finds another waiting goes
  straight on to it.
- **What it comes before.** Repairs: of a failure, or of one that a test
  found. Planned maintenance and tests have their crew booked for the date,
  so they start on it if a crew is free. A
  component that starts failed (`state=`) has its crew called at 0.
- **A call-out crew's own.** `call_out={"when_waiting": 1, "delay": a_day}`
  is a call-out crew that takes a day to come; without a `"delay"` it comes
  as the other crews do. If one of those comes free meanwhile and finds
  nothing else waiting, the call-out crew is stood down and the crew that
  came free takes over its job as it stands: it starts when the call-out
  crew would have.
- **What is exact.** The crews' Markov chain follows the delay in stages, so
  a delay whose model is exponential, or a Gamma of a whole shape (so many
  equal exponential stages, one after another), is exact in everything the
  chain gives, the first failure too. Of any other delay, a fixed time
  included, how far it has gone is followed, as of [repairs of any
  kind](#how-many-components-that-wear), and the values are numerical. Where
  the crews have only a [standby](#standby-groups) pair to work on, a delay
  before every repair, of any kind, is a part of the repair, and the pair's
  values are numerical as they are without it. (With `"per": "call"` that
  holds with a crew for each unit; one crew goes on to a repair that waited
  with no delay, and is simulated.)

```python
pumps(crew_delay={"time": a_day, "per": "call"}).mean_unavailability()     # -> 0.001841
pumps(crew_delay=24.0).mean_unavailability()                               # -> 0.001368   exactly a day
pumps(crew_delay=surv.LogNormal.from_params([3.0, 0.6])).mean_unavailability()   # -> 0.001601   as his log of past calls
```

What a quicker contractor is worth is the delay's sensitivity
(`parameter_sensitivity()[None]`), or the same diagram with the delay he
offers.

### Crews that work shifts

A repair time is usually the hours of work a repair takes, and a crew that
works days needs more than that by the clock. `crew_hours` gives the hours
the crews work, as a pattern that repeats from time 0: a `"period"`, and the
shifts `"on"` in it, each a start and an end. A machine that fails at any
hour and takes 4 hours' work:

```python
def machine(**crews):
    return RepairableRBD(
        [("s", "m"), ("m", "t")],
        {"m": {"reliability": surv.Exponential.from_params([1 / 1000]),
               "repairability": surv.ExactEventTime.from_params([4.0])}},
        repair_crews=1, **crews)

days = {"period": 24.0, "on": [(8.0, 16.0)]}       # 8 to 16, every day
run = machine(crew_hours=days).availability(100_000.0, mc_samples=50, seed=1)
run.system_downtime / run.system_failures          # ~> 12.0   hours a failure

late = machine(crew_hours={**days, "run_over": True})
run = late.availability(100_000.0, mc_samples=50, seed=1)
run.system_downtime / run.system_failures          # ~> 9.33
```

By hand, a failure off shift (16 hours of the 24) waits 8 hours on average
for the next, and one in the last 4 hours of a shift is left overnight, 16
hours more: `4 + 16/24 × 8 + 4/24 × 16 = 12`. A week of five days is
`{"period": 168.0, "on": [(8, 16), (32, 40), (56, 64), (80, 88), (104, 112)]}`
with time 0 at midnight before Monday.

- **On shift** a crew takes the jobs that wait and works on them; **off
  shift** it takes none. Work under way at a shift's end stops, and goes on
  in the next from where it was; with `"run_over": True` it goes on until it
  is done, and the crew then takes nothing until its next shift. Jobs that
  fell due in between are taken in turn when the shift starts.
- **A `crew_delay`** starts when a crew takes the job, on shift, and passes
  day and night: a contractor called at 15 with 10 hours to drive starts at
  8 the next morning.
- **Planned maintenance that takes time** and falls due off shift is done at
  the start of the next, the component working on until then. Maintenance and
  tests in no time need no crew, and keep their dates.
- **Enough crews for every component** can still work shifts: give as many
  `repair_crews` as there are components.

The hours make the answer depend on the time of day, which none of the exact
methods follow, so they refuse (but for the first failure of components in
series, which no repair comes before) and the simulations do the work, in
Python. `crew_hours` is refused, by name, beside a call-out crew, shutdowns,
opportunistic maintenance, and tests and replacements on condition that take
time; and, as with a delay, a component that has been down for a while at the
start (`down_for`), whose work already done nobody has said.

## Standby groups

A duty pump with a standby is not two pumps in parallel: the standby waits,
unused, until the duty pump fails, and may fail to start. Give a component
spec a `"standby"` dict and the node becomes a group of identical units,
`"k"` of them operating and the rest waiting as spares:

```python
pump = {"reliability": surv.Exponential.from_params([0.01]),     # MTTF 100 h
        "repairability": surv.Exponential.from_params([0.1]),    # MTTR 10 h
        "standby": {"units": 2, "switching_probability": 0.98}}
pumps = RepairableRBD([("s", "pumps"), ("pumps", "t")], {"pumps": pump},
                      repair_crews=1)
pumps.mean_availability()    # -> 0.9894
pumps.mean_down_time()       # -> 10.0   hours: until the first repair ends
pumps.point_availability(10.0)    # -> 0.9963   ten hours from new
result = pumps.availability(50_000.0, mc_samples=40, seed=1)
result.system_uptime / (40 * 50_000.0)          # -> 0.9889   simulated
```

(One pump alone is up 0.9091 of the time; with a switch that always works,
the pair is up 0.9910.)

- **The units.** `"units"` (by default 2) identical units, `"k"` (by default
  1) of which must operate for the group to be up. Each fails and is
  repaired as the spec's `"reliability"` and `"repairability"` say, and
  comes back as new.
- **Spares.** A spare ages at `"dormancy_factor"` of an operating unit's
  rate: 0 (the default) for cold standby, 1 for hot, anything between for
  warm. A spare that fails in standby is found at once, and repaired.
- **Switching.** When an operating unit fails, the spare that has waited
  longest is switched in, which works with `"switching_probability"` (by
  default 1). A failed switch leaves the position empty until a repaired
  unit fills it; the spare waits on. With a probability of 0, a cold
  standby group is a single unit.
- **Repairs.** Each failed unit is repaired on its own: a job for the
  RBD's repair crews (see [above](#repair-crews)) at the group's
  `"priority"`, so the group's units and the other components wait for the
  same crews. A repaired unit fills an empty position, or joins the spares.
- **Costs.** `"repair_cost"` and `"replace_cost"` are charged at each unit's
  failure, and `"downtime_cost"` while the group is down.
- **Exact values.** When the units' lives and repair times are exponential,
  the group is a small Markov chain (how many units operate, wait and are
  under repair), and its long-run availability, failure frequency and costs
  are exact. They enter the RBD's exact long-run values, and the importance
  measures, like any component's. They stay exact with limited crews while
  the group's units are the crews' only jobs (the textbook "one repairman"
  case, as here); crews shared with other components tie the group to them,
  and the exact values refuse. Over time, from new (every unit ready) or
  from its long-run state, the same chain is followed by uniformization (see
  [above](#repair-crews)): the availability over time and over a mission,
  and the expected failures and repairs, are numerical.
- **A cold standby pair with any lives and repairs.** Two units, one needed,
  a spare that does not age and always switches in, repaired one at a time
  (`repair_crews=1`): the pair starts afresh each time a unit fails with the
  other ready, so a cycle lasts `max(X, R)` (the operating unit's life, the
  other's repair) and is down `(R - X)+` of it. Its long-run availability,
  failure frequency and repairs (and so its costs) are worked out from that
  cycle by quadrature, for Weibull wear-out lives as for
  any: Weibull(1,000 h, 2.5) lives and Weibull(300 h, 1.5) repairs give
  0.98830, and 400 runs of 1,000,000 h 0.98834 (+0.4 standard errors).
  With both units repaired at once (a crew each, the default) the pair is
  not afresh after a down period: the unit still under repair is some way
  into it. Each time a unit starts to operate, what follows depends only
  on how long the other's repair has run, so the pair is a Markov renewal
  process on that time, and its equation is solved on a grid, halved
  until two solutions agree. The same lives and repairs give
  0.991724 (down 0.0083 of the time against 0.0117 with one crew), and
  400 runs of 1,000,000 h 0.991722 (0.0 standard errors). A pair under
  repair nearly all the time (lives a small fraction of the repairs) may
  warn that the grid did not settle, or be refused.
  Over time, from new (both units ready), the pair with one repair at a
  time is followed too: it first starts afresh when the first unit fails,
  and then after each cycle, so its unavailability and its expected
  failures and repairs solve a renewal equation, on a grid as a single
  unit's are. `point_availability`, `mission_availability`,
  `expected_failures`, the expected costs and the other values over a
  window take it, and `availability()` reports its exact mean. The pair
  above is up 0.99225 of its first 2,500 h and has failed 0.1279 times by
  then; 400,000 runs give 0.99231 (+1.3 standard errors) and 0.1275
  (-0.7).
  A switch that can fail (`"switching_probability"` below 1) is in the
  long-run values of both: after a failed switch the pair is down while
  the failed unit is repaired, which then operates again with the spare
  still waiting, so the pair has a second state it starts afresh in. The
  same pair with a switch that works nine times in ten is up 0.96204 of
  the time with one crew (400 runs of 1,000,000 h: 0.96209, +0.3 standard
  errors) and 0.96494 with a crew each (0.96522, +1.8).
  A warm spare (`"dormancy_factor"` above 0: it ages at that share of an
  operating unit's rate while it waits, and can fail in standby) is in
  the long-run values with one repair at a time. Each
  time a unit starts its repair, what follows depends only on how much
  of its life the operating unit has used, so the pair is a Markov
  renewal process on that, solved on a grid halved until two solutions
  agree. The pair above with a spare ageing at half the rate is
  up 0.95318 of the time (400 runs of 1,000,000 h: 0.95300, -1.0
  standard errors), against 0.98830 cold and 0.92219 hot. Lives whose
  hazard falls steeply from 0 (a Weibull shape below 1) settle slowly,
  and may warn with how nearly they did.
  Its switch can fail too: the spare then goes on ageing while the
  failed unit is repaired, so the pair is also followed on how much of
  its life a waiting spare has used when a unit starts to operate. With
  a switch that works nine times in ten the same pair is up 0.92583 of
  the time, and 0.90116 with one that works eight times in ten (400 runs
  of 1,000,000 h: 0.90089, -1.1 standard errors).
  With a crew each (no `repair_crews`) the warm pair is in the long-run
  values too: it is followed as well on how long the
  other unit's repair has left each time a unit starts to operate after
  the pair was down. The same pair with a spare ageing at half the rate
  is then up 0.96728 of the time (400 runs of 1,000,000 h: 0.96727,
  -0.1 standard errors), against 0.95318 with one crew. With a switch that
  works nine times in ten it is up 0.93960 of the time (1,600 runs: 0.93958,
  -0.2), against 0.92583.
  Over time, with one repair at a time, a switch that can fail is followed too:
  the pair then starts afresh in two states (the other unit starting its
  repair, or ready), whose renewal equations are solved together on the same
  grid. With the switch working nine times in ten the pair above is up 0.97116
  of its first 2,500 h and has failed 0.3365 times by then (20,000 runs:
  0.97092, -0.6 standard errors, and 0.3388, +0.6). With a crew each it is
  followed over time as well, with a switch that can fail or not: from one
  start of a unit to the next, by how long the other has left of its repair (it
  warns where that does not settle). The pair above, with a sure switch, is
  then up 0.99434 of its first 2,500 h and has failed 0.1261 times by then
  (100,000 runs: 0.99441, +1.1 standard errors, and 0.1263, +0.2). A warm pair
  is followed over time with a sure switch. With one repair at a time it is
  from one unit's run to the next, by how long it lasts (or it warns). Its
  spare ageing at half the rate, the pair above is up
  0.96242 of its first 2,500 h and has failed 0.5222 times by then (60,000
  runs: 0.96252, +0.4 standard errors, and 0.5220, -0.1). With a crew each it
  is followed by how long a repair has left as well: the same pair is then up
  0.97351 and has failed 0.5217 times (400,000 runs: 0.97356, +0.8 standard
  errors, and 0.5222, +0.4). A life that
  cannot end before some time (a `gamma`) usually warns: the pair's first
  failures then come all at once. A repair of a fixed length is taken over time
  for a cold pair with one repair at a time and no units dead on arrival: with
  repairs of 300 h each the pair is up 0.99644 of its first 2,500 h and has
  failed 0.1037 times (60,000 runs: 0.99638, -1.2 standard errors, and 0.1050,
  +0.9). A life of a fixed length is not.
- **Any other group, with any lives and repairs.** Three units or more, more
  than one needed, and over time a warm pair whose switch can fail: each life
  and each repair is written as a few *stages* that pass into one another, so
  that the group is a Markov chain again, of who is running, waiting and in
  repair and how far each has come, with alike units counted and not told
  apart. The chain is made finer until two in a row agree to 0.1%, and it
  warns, with how far apart they were, where they do not. Three pumps of which
  two must run, the third cold on the bench, each lasting 8,000 hours or so
  and mended in about 120:

  ```python
  duty = {
      "reliability": surv.Weibull.from_params([8000, 2.5]),
      "repairability": surv.LogNormal.from_params([np.log(120), 0.7]),
  }
  trio = RepairableRBD(
      [("s", "pumps"), ("pumps", "t")],
      {"pumps": {**duty, "standby": {"units": 3, "k": 2}}},
  )
  trio.mean_unavailability()                  # -> 0.000469
  trio.system_failure_frequency() * 8760      # -> 0.0536    a year
  trio.mean_time_to_first_failure() / 8760    # -> 18.68     years
  ```

  400 runs of 2,000,000 h find 0.000477 (+0.9 standard errors). Over time,
  they are short of a pump with the chance 0.00055 a year from new, by when
  that has happened 0.0308 times (400,000 runs: 0.0307, -0.6 standard
  errors). A value in the long run takes under a second, and one over time
  some seconds for a pair and up to a minute for three units. So what
  simulates by default (`availability`, `cost`, `compare`, `delivery`,
  `maintenance_effect`) still simulates these groups: ask for the worked-out
  value by its own method (`mission_availability`, `expected_events`,
  `expected_cost`), or give `delivery` or `maintenance_effect`
  `method="exact"`. A range over time from how uncertain such a group's own
  models are (`mission_availability_uncertainty`) is refused, as it would
  follow the group again for every draw. The chain has
  2,400 states at the most: enough for three units of most lives and repairs,
  or four where the lives or the repairs are exponential. A larger group is
  refused, and so are units dead on arrival, lives of a fixed length and, over
  time, repairs of one. `parameter_sensitivity` has the slope in how long the
  lives and repairs are, and in how the spares wait and are switched in; one in
  what shapes a life or a repair (a Weibull's `beta`) is `nan`, with a warning,
  as a few stages do not follow so small a change (`tornado` takes a larger
  one).
- **Simulation.** `availability`, `cost` and `compare` simulate groups
  whatever their units' models, in Python.

## Load-sharing groups

Two pumps that share a duty are not two independent pumps: while both
run, each carries half the flow; when one fails, the other carries all of
it and wears faster until its partner is back. Give a component spec a
`"load_sharing"` dict and the node becomes a group of identical units that
share a load, each repaired on its own. Its `"reliability"` is a fitted
accelerated-failure-time model with the load as its one covariate, as a
non-repairable [`LoadSharingModel`](redundancy-models.md#load-sharing) takes.
(Units that differ, or a loss felt elsewhere in the diagram, are for a
[`Cascade`](dependencies.md#when-a-failure-loads-the-others).)

```python
x = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
load = np.array([[1.0], [1.0], [1.0], [2.0], [2.0], [2.0]])
pump = surv.ExponentialAFT.fit(x, Z=load)   # life 100 h at load 1, 25 h at 2
pumps = RepairableRBD(
    [("s", "pumps"), ("pumps", "t")],
    {"pumps": {"reliability": pump,
               "repairability": surv.Exponential.from_params([0.1]),
               "load_sharing": {"units": 2, "k": 1, "load": 2.0}}},
)
pumps.mean_availability()           # -> 0.9677
pumps.system_failure_frequency()    # -> 0.00645  group failures per hour
pumps.point_availability(10.0)      # -> 0.9861   ten hours from new
```

By hand: both running, each fails at 0.01 an hour; one running, it fails
at 0.04; each repair takes 10 hours on average. The chance of one pump
down is 0.2 of both up (0.02 / 0.1), and of both down 0.2 of one down
(0.04 / 0.2), so the pair is down 0.04 / 1.24 = 3.2% of the time. Two pumps
that did not share the load, each failing at 0.01, would be down 0.8% of
the time (0.0909 squared): the load shared makes the survivor the weak
point.

- **The units.** `"units"` (by default 2) identical units, every one that
  is up working; the group is up while at least `"k"` (by default 1, at
  most `"units"`) work. `"load"` is the total the working units share.
- **Ageing.** While `s` units work, each carries `load / s` and uses up
  its life at the model's `phi(load / s)`. A unit's life is drawn from the
  model's baseline (its life at no acceleration), so a unit that has run
  at half load and then alone has used up the exposure of both spells
  (the cumulative-exposure model).
- **Repairs.** Each failed unit is repaired on its own, a job for the
  repair crews at the group's `"priority"`. It comes back as new, and the
  load is shared again.
- **Costs.** `"repair_cost"` and `"replace_cost"` are charged at each
  unit's failure, and `"downtime_cost"` while the group is down.
- **Exact values.** With an exponential baseline and exponential repairs,
  the group is a Markov chain on how many units work (a birth-death
  chain), and its long-run values are exact and its values over time
  numerical, as for a standby group (with limited crews too, while the
  group's units are the crews' only jobs). With any other life (a Weibull
  baseline, say) or repair they are numerical too, from the chain of its
  units' stages (see [standby groups](#standby-groups)), up to three units or
  so.
- **Simulation.** `availability`, `cost` and `compare` simulate a group of any
  lives and repairs, in Python.
- **Not taken yet:** maintenance or tests, imperfect repair, a duty,
  covariates over time, an upgrade, a maintenance group, a common-cause
  group, or an `"instant"` repair.

## Blocks of identical units

Three filters in parallel, any two enough, each repaired on its own, can be
one node: give a spec an `"identical"` dict of `"units"` and `"k"` (both
needed). The block is up while at least `"k"` of its units are, so `"k"`
equal to `"units"` puts them in series and 1 in parallel. The units are
independent: the block is the diagram with its units drawn out, each a
component of its own, as one node (a
[`RepeatedNode`](redundancy-models.md#repeated-nodes-n-identical-copies)'s arrangement with each copy
repaired).

```python
filters = RepairableRBD(
    [("s", "filters"), ("filters", "t")],
    {"filters": {"reliability": surv.Exponential.from_params([0.01]),
                 "repairability": surv.Exponential.from_params([0.1]),
                 "identical": {"units": 3, "k": 2}}},
)
filters.mean_availability()    # -> 0.9767   at least 2 of 3 up
```

Each filter is up 0.1 / 0.11 = 0.9091 of the time, and two or three of
three are up with probability 3 (0.9091)² (0.0909) + 0.9091³ = 0.9767.
Costs, repairs and crews are as for a load-sharing group, and so is what a
block does not take yet. With exponential lives and repairs its values are
exact from its chain; with others it is simulated, in Python, with its units
drawn out as the simulation's exact twin (see
[an exact twin](simulation.md#an-exact-twin)), which then gives the exact values over
a window.

## Markov components

Some components are not a life and a repair: a pump that degrades and
can be restored before it fails, a failure that is detected or not, a
unit that stands by and runs. Where you know the states and the rates
between them, give them as a
[`MarkovComponent`](../api/nodes.md#repyability.MarkovComponent): the
states, the rate of each transition, and the states it works in (`up`)
or each state's capacity. It is a component like any other, independent
of the rest of the diagram. (A whole system given by its states is a
[`MarkovModel`](markov-models.md).)

```python
from repyability import MarkovComponent

pump = MarkovComponent(
    ["working", "degraded", "failed"],
    {
        ("working", "degraded"): 0.01,   # it degrades
        ("degraded", "working"): 0.2,    # is restored in time,
        ("degraded", "failed"): 0.05,    # or fails
        ("failed", "working"): 0.5,      # and is repaired
    },
    up=["working", "degraded"],
)
pump.mean_availability()                 # -> 0.99617
pump.failure_frequency()                 # -> 0.0019157   failures per hour

valve = {"reliability": surv.Exponential.from_params([0.002]),
         "repairability": surv.Exponential.from_params([0.5])}
line = RepairableRBD(
    [("s", "pump"), ("pump", "valve"), ("valve", "t")],
    {"pump": pump, "valve": valve},
)
line.mean_availability()                 # -> 0.9922
line.mission_availability(100.0)         # -> 0.9925   over the first 100 hours
line.expected_failures(100.0)            # -> 0.382
```

Its long-run values come from the chain's long-run distribution
(exact), and its values over time from the chain followed from its start,
as the standby groups' and repair crews' chains are; the unavailability is
summed over the failed states, so a small one keeps its digits. The
simulations draw its time in each state and its next state from
streams of its own, so adding one to a diagram changes no other component's
draws.

It starts in its first state; `start=` gives another, or the probability
of each (`start={"degraded": 0.5, "failed": 0.5}`), for the values over
time and the simulations. To ask from the state it is in today, name the
state in [`state=`](#from-the-plant-as-it-is-now), as for any component:

```python
from repyability import NodeState

today = {"pump": NodeState(state="degraded")}
line.expected_failures(24.0, state=today)            # -> 0.2762
line.expected_failures(24.0)                         # -> 0.0862   from new
line.mean_time_to_first_failure(state=today)         # -> 207.0
line.mean_time_to_first_failure()                    # -> 255.9
```

Costs go in a spec around it, per failure (a
move from a working state to a failed one) and per unit of its down
time: `{"reliability": pump, "repair_cost": 5.0, "downtime_cost": 2.0}`.
Each rate is a lever, named `reliability.rate:<from>-><to>`, for
`parameter_sensitivity`, `tornado` and `with_levers`, and an uncertain
parameter by the same name (`{"pump": {"reliability":
{"rate:failed->working": <its distribution>}}}`).

With a capacity in each state in place of `up`, it works in the states
with a capacity above 0, and the capacity analyses take each state's
level:

```python
pump = MarkovComponent(
    pump.states, pump.rates,
    capacity={"working": 100, "degraded": 60, "failed": 0},
)
line = RepairableRBD(
    [("s", "pump"), ("pump", "valve"), ("valve", "t")],
    {"pump": pump, "valve": valve},
)
shares = line.capacity_distribution()
shares.levels.tolist()                   # -> [0.0, 60.0, 100.0]
shares.probabilities[1]                  # -> 0.03816   the time at 60
```

`point_capacity` and `mission_capacity` follow the states over time, and
the simulations (`availability()`) follow the state it is in, at that
state's level: the capacity's time at each level, its mean and the
demand delivered.

A Markov component is restored by its own transitions, so it takes no
`"repairability"`, maintenance, tests, shelf of `"spares"` or maintenance
group (write them as states and rates), and is no member of a common-cause
group. It
takes no repair crew either: a diagram's `repair_crews` serve its other
components, whose chain goes beside the component's own (as a nested
`RepairableRBD` with crews of its own does), exactly, in the long run,
over time and to the first failure. The first failure takes its chain
in, its failed states absorbing, and `analysis_routes()` says how
everything else is worked out.

Each of its failures takes a part, so
[`spares_demand` and `spares_stock`](spares.md#how-it-is-computed) count its
moves from a working state to a failed one, along its chain:

```python
used = line.spares_demand(8760.0, nodes=["pump"])["pump"]
used.mean, used.std                      # -> (16.77, 4.05)
used.stock(0.95)                         # -> 24
stock = line.spares_stock(500.0, nodes=["pump"], fill_rate=0.95)["pump"]
stock.stock, stock.exact                 # -> (4, False)   it warns of that
```

In [`plan_vs_actual`](costs.md#a-plan-against-what-happened), a log says
when it was up and down, not which of its states it is in now: name that in
the log, `Timeline([310.0, 312.0], end=720.0, end_state="degraded")` (or in
`state=`). Where it has one state it is failed in, a log that leaves it down
says enough.

A chain with no way back from its failed states has a lifetime instead:
`sf`, `ff`, `df`, `mean`, `qf` and `random`, as any life has. It is then
a node of a `NonRepairableRBD`, or the `"reliability"` of a spec with
repair times of its own:

```python
wear = MarkovComponent(
    ["new", "worn", "failed"],
    {("new", "worn"): 0.5, ("worn", "failed"): 0.5},
    up=["new", "worn"],
)
wear.mean()                              # -> 4.0   an Erlang life of two stages
float(wear.sf(4.0))                      # -> 0.406   3 exp(-2)
```

With a capacity in each state, the capacity analyses follow such a life's
states through its repairs, each of which starts it again, as they follow a
[`DegradingNode`](../api/nodes.md#repyability.DegradingNode)'s stages:

```python
wear = MarkovComponent(
    wear.states, wear.rates, capacity={"new": 100, "worn": 40, "failed": 0}
)
worn = RepairableRBD(
    [("s", "wear"), ("wear", "t")],
    {"wear": {"reliability": wear, "repairability": surv.Weibull.from_params([1.0, 2.0])}},
)
worn.capacity_distribution().probabilities   # -> array([0.1814, 0.4093, 0.4093])   at 0, 40 and 100
worn.point_capacity(1.0).probabilities       # -> array([0.0762, 0.3046, 0.6192])
```

They are not followed under planned maintenance or tests, an imperfect
repair, limited repair crews, in a standby or common-cause group, or by the
simulations: give the node a capacity of its own there.

## Imperfect repair

A patched pump is still an old pump. By default every repair renews a
component, as good as new; a spec's `"repair"` makes its repairs imperfect,
by Kijima's virtual-age models (as surpyval's `GeneralizedRenewal` and
[`Repairable`](maintenance.md#imperfect-repair-repairable) do):

| Key | Meaning |
|---|---|
| `"repair"` | `{"model": "kijima1" or "kijima2", "q": q}`. A repair after the unit has operated `x` since the last one takes its virtual age from `v` to `v + q x` (Kijima I: the repair undoes a fraction `1 - q` of the age added since the last) or `q (v + x)` (Kijima II: of all of it). `q = 0` renews it (the default), `q = 1` is minimal repair, "as bad as old". |
| `"replace_after"` | `N`: the `N`-th failure since the unit was renewed replaces it, as new, instead of repairing it. |

Each life is drawn given the unit's virtual age `v`, `H(v + X) = H(v) +
E` with `E` exponential, as surpyval draws it. A pump that wears out,
repaired in about 23 h, with lost production at 500 an hour, over five
years from new:

```python
def pump(**repair):
    return {"reliability": surv.Weibull.from_params([1000, 2.5]),     # MTTF 887 h
            "repairability": surv.LogNormal.from_params([3.0, 0.5]),  # 23 h
            "repair_cost": 500.0, "replace_cost": 5000.0, **repair}

def line(**repair):
    return RepairableRBD([("s", "p"), ("p", "t")], {"p": pump(**repair)},
                         downtime_cost_rate=500.0)

one_year = 8760.0
patched = line(repair={"model": "kijima1", "q": 0.5})
line().mission_availability(one_year)           # -> 0.9760   as new
patched.mission_availability(one_year)          # -> 0.8524   Kijima I, over the year
patched.expected_failures(one_year)             # -> 56.98
settled = line(repair={"model": "kijima2", "q": 0.5})
settled.mean_availability()                     # -> 0.9565   Kijima II, in the long run
```

The same pump, over five years from new and in the long run:

| Repair | Over | Up | Failures a year | Cost an hour |
|---|---|---|---|---|
| As new (`q = 0`) | five years | 0.975 | 9.5 | 18.4 |
| Kijima I, `q = 0.25` | five years | 0.680 | 123 | 167 |
| Kijima I, `q = 0.5` | five years | 0.527 | 182 | 247 |
| Minimal (`q = 1`) | five years | 0.387 | 236 | 320 |
| As new (`q = 0`) | the long run | 0.975 | 9.6 | 18.5 |
| Kijima II, `q = 0.5` | the long run | 0.957 | 16.7 | 22.7 |
| Kijima II, `q = 0.9` | the long run | 0.886 | 43.9 | 59.5 |
| Kijima I, `q = 0.5`, replaced at the 2nd failure | the long run | 0.969 | 11.9 | 19.5 |
| Kijima I, `q = 0.5`, replaced at the 4th failure | the long run | 0.959 | 15.6 | 23.4 |

Under Kijima I the virtual age only grows, so a unit that is never renewed
fails ever more often; under Kijima II it settles. Replacing the unit
every few failures (or on a preventive schedule) bounds it.

**What is worked out, and what is simulated.** A repair does not renew the
unit, but all that its past says about its next life is one number, its
virtual age. Its failures are followed one after another in that number,
numerically, for any life and any repair times, and no simulation is
needed:

| | Over a window from new | In the long run |
|---|---|---|
| Kijima I, minimal repair included, never replaced | worked out | refused: it fails ever more often |
| Kijima I, replaced at its *N*-th failure, at an age, or at whichever comes first | simulated | worked out, and so is the best age |
| Kijima II, `q` below 1, never replaced or at its *N*-th failure | simulated | worked out |
| Kijima II, `q` below 1, replaced at an age | simulated | simulated |

The window's values are `point_availability`, `mission_availability`,
`expected_failures`, `expected_events` and `expected_cost`, and the mean of a
run of `availability` or `cost` is then theirs by default. With tests, a
start from a state or a preventive task that restores it only partly, the unit
is simulated, and so are its spares. Two facts make it possible, both proven in
Lean (`docs/proofs/lean`):

- After a **Kijima I** repair the virtual age is `q` times the time the unit
  has run. If it failed last after running `s`, it runs past `u` with
  probability `R(q s + u - s) / R(q s)`, and the repairs' lengths do not
  enter.
- After a **Kijima II** repair it is `q` times the virtual age that the unit
  failed at, `e`, and the next failure comes past the age `y` with probability
  `R(y) / R(q e)`. In the long run the unit runs `(1 - q) E[e]` between
  failures. For a Weibull life that is in closed form, with `r = q**beta`:
  `alpha Gamma(1 + 1 / beta)` times the product over `j = 0, 1, 2, ...` of
  `(1 - q r**j) / (1 - r**(j + 1))`.

A window over which the unit fails several hundred times takes some seconds
(the five years above, five to ten).

**A model fitted to the unit's history.** A spec's `"reliability"` may be
what surpyval fits to a repairable unit's failure times (#269), and the
component is then the life and repair that model is:

- a Poisson process, `CrowAMSAA`, `Duane`, `CoxLewis` or `HPP`, is minimal
  repair of the life whose cumulative hazard is the process's cumulative
  intensity (Crow-AMSAA's `(t / alpha) ** beta` is a Weibull life,
  Cox-Lewis's `exp(alpha) * (exp(beta * t) - 1) / beta` a life of that
  cumulative hazard, and a homogeneous process an exponential one), so with
  repairs in no time its expected failures are the process's own;
- a `GeneralizedRenewal` (Kijima I or II) is its life distribution with the
  `"repair"` of its Kijima model and restoration factor `q`;
- a `GeneralizedOneRenewal` (G1), `ARA` or `ARI` repairs the unit by its
  own rule, which the simulation follows with the fitted model itself:
  the unit's first life is the model's life from new, and after each
  failure surpyval gives its state after the repair (`advance`) and the
  time to its next failure from that state (`next_failure_qf`, at a
  uniform from the unit's own stream, so a seed gives the same run).

```python
from surpyval import CrowAMSAA

gearbox = CrowAMSAA.from_params([1500, 0.9])
rbd = RepairableRBD([("s", "g"), ("g", "t")],
                    {"g": {"reliability": gearbox, "repairability": "instant"}})
rbd.expected_failures(8760.0)   # -> 4.8952, gearbox.cif(8760.0)
```

[`process_spec`][repyability.process_spec] gives that life and repair for a
fitted model, as the keys a spec takes:

```python
from repyability import process_spec

process_spec(gearbox)["repair"]   # -> {'model': 'kijima1', 'q': 1.0}   minimal repair
```

A spec with a fitted model takes no `"repair"` of its own, and is saved as
the life and repair it is (a G1, ARA or ARI as the fitted model). A G1, ARA
or ARI unit is taken only by the simulations (`availability`, `cost`,
`simulate_timelines`, in Python): the exact methods refuse it, and each of
its failures takes some
tenths of a millisecond to simulate, many times a plain unit's, the price of
stepping the fitted model. It may be started from its age (the time it has run since
new without a failure), not from a virtual age, and its preventive
maintenance replaces it (a partial `"restoration"` is refused).

```python
from surpyval import ARA

pump = ARA.from_params([1000, 2.0], 0.5)
rbd = RepairableRBD([("s", "p"), ("p", "t")],
                    {"p": {"reliability": pump, "repairability": "instant"}})
run = rbd.availability(t_simulation=5000.0, mc_samples=1000, seed=1)
```

- **Costs and spares.** A repair is charged its `"repair_cost"`; a
  replacement, at the `N`-th failure or at any failure of a unit renewed by
  its repairs, its `"repair_cost"` and `"replace_cost"`, and uses a spare
  (see [Spares](spares.md)).
- **Maintenance.** A preventive replacement renews the unit; under age
  replacement its age is its operating time since it was renewed, which
  repairs do not reset. Proof tests find its hidden failures as for any
  component, and a found failure is repaired imperfectly too. A standby
  group, or replacement on condition, cannot be repaired imperfectly.
- **The simulations** (`availability`, `cost` and `compare`) follow it in
  Python, with its own streams (seeds, antithetic pairs and common random
  numbers work as for any component). `q = 0`, and `replace_after=1`
  whatever `q`, are the component renewed at every failure, draw for draw.
- **Minimal repair in no time is exact over a window.** Repaired minimally
  (`q = 1`) and instantly, with no `"replace_after"`, preventive maintenance
  or tests, the unit is up throughout, and its failures are a Poisson
  process whose rate is its life's hazard at its age: it fails `H(t)` times
  by `t` on average, `H` the life's cumulative hazard, exactly. The values
  over a window from new (`point_availability`, `mission_availability`,
  `expected_failures`, `expected_events`, `expected_cost`) take it in, as
  numerical as any component's; its long-run values still refuse, as its
  rate of failures need not settle.

```python
patched = RepairableRBD(
    [("s", "p"), ("p", "t")],
    {"p": {"reliability": surv.Weibull.from_params([1000, 2.5]),
           "repairability": "instant",
           "repair": {"model": "kijima1", "q": 1.0},
           "repair_cost": 500.0}},
)
patched.expected_failures(8760.0)     # -> 227.12   = (8760 / 1000) ** 2.5
patched.expected_cost(8760.0).mean    # -> 113561   500 a repair
```

- **Minimal repair whose repairs take time is numerical over a window** (#318).
  The unit then fails at its life's hazard at its *operating* age, the time it
  has been up, which its repairs leave as it is, and is down for each repair.
  Its failures by operating age `a` are Poisson with mean `H(a)`, and the
  repairs so far make reaching that age take `a` plus their total, a compound
  Poisson sum: its availability and expected failures at each time are sums
  over the number of repairs so far of that Poisson probability against the
  distribution of their total, worked out on a grid of its operating age (about
  1,000 steps over a life). A fitted Crow-AMSAA, Duane or HPP process with a
  repair time is this component. The values over a window from new take it in,
  as numerical as any component's, and a run's means are theirs by default; its
  long-run values still refuse, as before. The grid is followed to the window's
  end, a few FFTs of it for each repair the unit can have in the window: a
  window of a few lives takes well under a second, one of twenty lives of a
  fast-wearing unit a few.

```python
repaired = RepairableRBD(
    [("s", "p"), ("p", "t")],
    {"p": {"reliability": surv.Weibull.from_params([1000, 2.5]),
           "repairability": surv.LogNormal.from_params([3.0, 0.5]),
           "repair": {"model": "kijima1", "q": 1.0},
           "repair_cost": 500.0}},
)
repaired.expected_failures(8760.0)      # -> 103.85   fewer: it is down for each repair
repaired.mission_availability(8760.0)   # -> 0.7310
```

- **Minimal repair with replacement has exact long-run values** (#402).
  Repaired minimally (`q = 1`, or a fitted Crow-AMSAA, Duane or Cox-Lewis
  process) and replaced as new at its `N`-th failure (`"replace_after"`),
  at an operating age (age replacement), or whichever comes first, the
  unit starts afresh at each replacement, so its long run is that of one
  replacement cycle (renewal-reward). Between replacements its failures
  are a Poisson process in its operating age with `H(t)` expected by `t`,
  so the `N`-th comes after `t` with probability `Q(N, H(t))`, the chance
  of fewer than `N` failures. A cycle then runs, on average,
  `integral from 0 to T of Q(N, H(t)) dt` of operating time (`T` the
  age), has `E[min(N(T), N)]` failures, and ends at a failure with
  probability `P(N, H(T)) = 1 - Q(N, H(T))`; its length adds a repair's
  mean time for each failure (the `N`-th's too, which replaces it) and
  the replacement's mean time at the age. The availability is the
  operating time over the length, the failure frequency the failures
  over it, and the cost rate charges each failure its `"repair_cost"`,
  the `N`-th its `"replace_cost"` too, and each replacement at the age
  its preventive `"cost"`. For a power law (Crow-AMSAA, Duane, a Weibull
  life) it is in closed form, `E[T_N] = alpha Gamma(N + 1 / beta) /
  Gamma(N)`; for Cox-Lewis's intensity the operating time is a
  quadrature (numerical); age replacement alone is exact for any
  intensity (`T` and `H(T)`). The component then joins any diagram
  (series, parallel, k-out-of-*n*, nested) through its long-run
  availability, as any other does, and the importance measures and the
  interval searches take it. A falling intensity (Cox-Lewis with `beta`
  below 0) may never reach its `N`-th failure, and with no age is
  refused. Its values over time stay simulated.

```python
from scipy.special import gammaln

pump = CrowAMSAA.from_params([1000, 2.5])
replaced = RepairableRBD(
    [("s", "p"), ("p", "t")],
    {"p": {"reliability": pump,
           "repairability": surv.LogNormal.from_params([3.0, 0.5]),  # 22.76 h
           "replace_after": 4,
           "repair_cost": 500.0, "replace_cost": 5000.0}},
)
up = 1000 * np.exp(gammaln(4.4) - gammaln(4))   # E[T_4], 1689.35 h
cycle = up + 4 * np.exp(3.125)                  # four repairs
replaced.mean_availability()                    # -> 0.94887  = up / cycle
replaced.expected_cost_rate()                   # -> 3.9317   = (4 * 500 + 5000) / cycle
```

## Instantly repaired components

When repairs are much faster than the time scale of interest, or there is no
repair-time data, give `"repairability": "instant"`. The component still
fails (and any repair or replacement cost is charged), but every outage has
zero length, so its availability is exactly 1:

```python
fuse = RepairableRBD(
    [("s", "f"), ("f", "t")],
    {"f": {"reliability": surv.Exponential.from_params([0.1]),
           "repairability": "instant"}},
)
fuse.mean_availability()                                     # -> 1.0
fuse.availability(50.0, mc_samples=100, seed=0).availability.min()    # -> 1.0
```

Invisible to availability, visible to cost: see [Costs](costs.md).

## Nested repairable RBDs

A `RepairableRBD` can be a component of another. The nested RBD runs its own
simulation on the same clock, and the outer system sees it change state when
its own system state changes. The exact quantities recurse:

```python
pair = RepairableRBD(
    [("s", "A"), ("s", "B"), ("A", "t"), ("B", "t")],
    {"A": unit(0.1, 1.0), "B": unit(0.1, 1.0)},
)
nested = RepairableRBD(
    [("s", "pumps"), ("pumps", "C"), ("C", "t")],
    {"pumps": pair, "C": unit(0.02, 0.5)},
)
nested.mean_availability()         # -> 0.9536   the same system as `plant`
nested.system_failure_frequency()  # -> 0.03497
nested.availability(t_simulation=100.0, mc_samples=2_000, seed=0).availability[-1]   # -> 0.959
```

The costs recurse too: a nested diagram's costs are counted in the outer
one's, by category, each labelled with its path (`("pumps", "A")`), exactly
and simulated (see [Costs](costs.md#a-subsystems-costs)). So do the spares: `spares_demand` and
`spares_stock` count a nested diagram's components, each by its path (see
[Spares](spares.md)). What does not recurse: its levers and parameter
uncertainty are its own components' (a nested diagram's fits are not
drawn). Take those from the nested diagram's own methods. In
`expected_events` a nested node's failures and preventive actions are its
system's failures and planned outages, as the simulation counts them for
the node.

Use one `RepairableRBD` object per place it appears: a nested diagram
carries its simulation state, so the same object given for two nodes is
refused when the outer diagram is built (`copy.deepcopy` it for nodes
alike). (One `NonRepairable` object *can* be reused; each node gets its own
copy.)

```python
pump = NonRepairable(surv.Weibull.from_params([30, 1.5]), surv.Exponential.from_params([0.5]))
twin_pumps = RepairableRBD(
    [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], {"a": pump, "b": pump}
)
twin_pumps.components["a"] is twin_pumps.components["b"]   # False: separate copies
twin_pumps.mean_availability()                             # -> 0.9953
```

## Stepping a simulation by hand

`initialize_event_queue(t_simulation)` sets up one history, and each call to
`next_event()` advances it to the next change in the *system* state,
returning `(time, system_is_up)`. At the end of the window it returns
`(t_simulation, state)`; calling it again raises `ValueError` until the queue
is initialised again.

```python
np.random.seed(3)
plant.initialize_event_queue(100.0)
events = [plant.next_event()]
while events[-1][0] < 100.0:
    events.append(plant.next_event())
events[0]   # (17.18..., False): the plant first went down at t = 17.19
```

`initialize_event_queue(t_simulation, state=...)` starts the history from
the components' [current states](#from-the-plant-as-it-is-now), as
`availability(state=...)` does.

This is the interface a nested RBD presents to its parent; `availability()`
drives the same machinery, with each component drawing from its own random
streams. Stepped by hand, the components draw from numpy's global RNG as it
is (there is no `seed` argument), so a history stepped by hand is not one of
`availability()`'s.

The same analysis runs in the browser in
[Reliafy](https://reliafy.com/guides/repairable-availability).
