# Saving, reproducibility and performance

## Saving and loading

An RBD round-trips to a plain, JSON-friendly structure, so it can be saved,
shared, version-controlled, and loaded wherever the analysis runs:

```python
import surpyval as surv
from surpyval import FixedEventProbability
from repyability import RBD, NonRepairableRBD

rbd = NonRepairableRBD(
    [("s", 1), (1, 2), (2, "t"), ("s", 3), (3, "t")],
    {1: surv.Weibull.from_params([100, 2]),
     2: FixedEventProbability.from_params(0.01),
     3: surv.Weibull.from_params([80, 2])},
)
data = rbd.to_dict()            # a JSON-friendly dict
text = rbd.to_json(indent=2)    # a JSON string (keyword arguments go to json.dumps)

clone = NonRepairableRBD.from_json(text)
clone.sf(30) == rbd.sf(30)      # True
```

As surpyval's models do, `to_json` writes to a file given a path (or a file
opened for writing), and `from_json` reads a path as well as the text:

```python
import tempfile
from pathlib import Path

path = Path(tempfile.mkdtemp()) / "plant.json"
rbd.to_json(path)                       # written; returns None
NonRepairableRBD.from_json(path).sf(30) == rbd.sf(30)   # True
type(RBD.from_dict(data)).__name__   # 'NonRepairableRBD': the base class dispatches on type
data["type"], data["repyability_version"]   # ('NonRepairableRBD', '0.23')
```

What is saved:

- the structure: edges, `k`, input and output nodes, `on_infeasible_rbd`,
  repeated components and nested RBDs (of either kind);
- common-cause groups, and for a `RepairableRBD` every cost, including cost
  distributions and acquisition costs, preventive and inspection schedules,
  maintenance groups and their set-up costs, `"instant"` repairs and
  `NonRepairable` components;
- the node models: surpyval's parametric models (including
  `FixedEventProbability`), in surpyval's own format (`model.to_dict()`, loaded with `surpyval.from_dict`),
  so everything surpyval keeps round-trips: an offset, a
  limited-failure-population or zero-inflation parameter, and a fit's
  covariance, so parameter uncertainty can still be propagated after
  loading; `PerfectReliability` and `PerfectUnreliability`; and the standby,
  repeated, repeated-standby, load-sharing, regression and `NonRepairable`
  wrappers recursively. Files saved before 0.10.0, which stored a
  parametric model by name and parameters, still load.

String, integer and tuple node names all survive JSON (JSON turns a tuple
into a list, and loading turns it back). Loading with the wrong class
(`NonRepairableRBD.from_dict` on a `RepairableRBD` document) raises
`ValueError`; `RBD.from_dict` and `RBD.from_json` always pick the right one.

!!! note "One limit"
    **Models surpyval does not know** (your own class with an `sf`) cannot
    be saved: `to_dict` raises `NotImplementedError`. Standby and
    load-sharing nodes are saved by their inputs (units, `k`,
    `dormancy_factor`, switching, load) and reload exactly, those only a
    simulation works out included: they hold no fitted curve.

Condition-based state (`NodeState`) is not part of the RBD and is not saved.

A `FaultTree` saves the same way (`to_dict`, `to_json`, `from_dict`,
`from_json`: its gates, events (a repaired event's spec as a diagram's
component's), common-cause groups, repair crews and the uncertainty it
carries, whose distributions must be surpyval's; a tree with an uncertainty
or with crews saves as a later version of the form, which RePyability 0.21
and earlier load without them), and so does a
`Network` (#315): its terminals, each link's two nodes, model and capacity, and the
failing nodes' models, the models as a diagram's nodes' are saved (a
repaired element's spec as a diagram's component's), under
`"type": "Network"` (one with a node's capacity, or an element at several
levels, is version 2 of the form, which RePyability 0.21 and earlier do not
read). An `EventTree` saves its initiating event, its
headings (each fault tree as a `FaultTree` saves), its paths with their
outcomes, the outcomes' consequences and the uncertainty it was given (with
either of these two as version 2 of the form, which RePyability 0.21 and
earlier load without them). A model given as a probability is saved as the
`FixedEventProbability` it is taken as; one that is not surpyval's cannot
be saved. A `PhasedMission` saves under `"type": "PhasedMission"`: each
phase's name, duration and diagram, or, for a mission drawn as one diagram
(`from_diagram`), the diagram once and each phase's name, duration, blocks'
settings (states, covariates, models, start probabilities and dormancy),
vote counts and demands on its blocks.

## The same diagram with a change

`spec()` gives an RBD's constructor arguments as it was given them, its
models the same objects, so a diagram with one thing changed is built from
the one you have:

```python
three_way = NonRepairableRBD(**{**rbd.spec(), "k": {"t": 2}})   # both branches needed
three_way.sf(30) < rbd.sf(30)     # True
```

The lists and dicts are copies: changing them leaves `rbd` as it is. To
move the numbers a diagram has (a life's parameter, an interval, a price)
use `with_levers` instead, which names them (see
[Sensitivities](greeks.md)).

## Reproducibility

Every Monte-Carlo method takes a `seed`:

| Where | Methods |
|---|---|
| `NonRepairableRBD` | `random`, `mean`, `mean_time_to_failure` and `compare` with `method="simulate"`, `mean_time_to_failure_interval` |
| `RepairableRBD` | `availability`, `cost`, `compare` with `control_variate=False` (or where the exact methods do not reach), `spares_demand` and `maintenance_effect` with `method="simulate"` (or, over a window, where the exact methods do not reach) |
| Node models | `RepeatedNode.random`, `RepeatedNode.mean` with `method="simulate"`, `RepeatedStandbyNode.random`, `StandbyModel.random`, `LoadSharingModel.random`, `DegradingNode.random`, `MarkovComponent.random`, and the `mean` of a `StandbyModel`, `LoadSharingModel` or `DegradingNode` with `method="simulate"` (or with `mc_samples` or `seed`, where it has no exact mean) |
| `PhasedMission` | `reliability`, `unreliability`, `phase_failure_probabilities` and `expected_mission_time` with `method="simulate"`, `reliability_interval`, the `*_uncertainty` methods |
| `Campaign` | `completion`, `missions_completed`, `failures` and `states` with `method="simulate"`, the `*_uncertainty` methods |
| `Network` | `sf`, `ff`, `mean`, `capacity_distribution`, `point_capacity` and `mission_capacity` with `method="simulate"`, `random`, `sf_uncertainty`, `mean_uncertainty` |
| `Repairable` | every simulation-backed method |

surpyval samples from numpy's **global** random number generator, so a seed
is applied to it for the duration of the call and the caller's generator
state is restored afterwards. Seeded calls are reproducible without
disturbing the surrounding program; unseeded calls draw from wherever the
global generator is. A `RepairableRBD`'s simulations draw from random
streams of their own instead, one for each component and quantity, seeded
from `seed` (see [Random streams](simulation.md#random-streams)); an
unseeded run takes its seed from the global generator.

```python
(rbd.random(1_000, seed=0) == rbd.random(1_000, seed=0)).all()   # True
```

A seed reproduces a result on the same platform. numpy's mathematical
functions can differ in the last bit between operating systems and
processors. So on another machine, the same seed can give times that differ
in their last digits, and rarely a different count, where two events
nearly coincide.

The simulations draw the same random numbers in the same order however they
are computed internally (in blocks for speed, or one at a time), so seeded
results do not depend on which internal path a model takes. A parallel run of a `NonRepairableRBD` (`n_jobs`)
seeds each block of simulations in turn from `seed`, so its results do not
depend on the number of processes; they differ from a run without
`n_jobs`. A `RepairableRBD`'s results are the same with `n_jobs` or
without, and with either engine (see [Parallel
runs](simulation.md#parallel-runs)).

## What is exact and what is simulated

Each analysis is computed one of four ways:

- **exact**: closed forms, or the exact structure function over exact node
  values;
- **numerical**: deterministic numerical methods, which give the same result
  every time, to a small, stated error;
- **simulated**: Monte Carlo, reproducible with a seed;
- **refused**: the method raises, and says why.

The [README](https://github.com/derrynknife/RePyability#when-is-a-simulation-needed)
sums this up by what you ask, the components and the maintenance, and says
which of the simulated analyses must be simulated and which could be made
exact.

On a diagram of plain components (surpyval distributions, with no preventive
maintenance or hidden failures):

| Quantity | Route | How it is computed |
|---|---|---|
| `sf`, `ff`, `Hf`, `cs`, `birnbaum_importance` and the other importance measures (`differential_importance` and `joint_importance` among them), `sf_given_state`, `structural_importance` | exact | From the node reliabilities. |
| `df`, `hf`, `reliability_rate` | exact | Each node's Birnbaum importance times its own failure density, added up; `reliability_rate` gives each node's part. |
| `time_to_reliability`, `bx_life`, `remaining_life` | numerical | The exact reliability, inverted by root-finding. |
| `parameter_sensitivity` | numerical | The exact Birnbaum importance times the slope of the node's own probability in each parameter, by differences; a repairable diagram's likewise where a component stands apart from the others, with limited repair crews from one more solution of their chain (the long-run availability's), else of the whole diagram's value, rebuilt with the lever moved. |
| `NonRepairableRBD.barlow_proschan_importance` | numerical | Each node's Birnbaum importance, integrated against its own failures over time. |
| `mean`, `mean_time_to_failure` | numerical | The exact reliability, integrated over time by quadrature. |
| `random`, `mean_time_to_failure_interval` | simulated | Monte Carlo. |
| `mean_availability`, `system_failure_frequency`, `vesely_rate`, `mean_up_time`, `mean_down_time`, `mean_time_between_failures`, `expected_cost_rate`, `total_cost`, and the repairable importance measures (`RepairableRBD.barlow_proschan_importance` among them, from the failure frequency's terms) | exact | From the long-run node availabilities. (`vesely_rate` at times, `x`, is numerical: `failure_frequency` over `point_availability`.) |
| `availability_kinds` | exact | The long-run values of the diagram, and of it with the time that each kind leaves out taking none. |
| `capacity_distribution`, `system_capacity` | exact | From the node reliabilities (at a time) or long-run availabilities. |
| `point_capacity`, `mission_capacity` | numerical | The capacity distribution at each component's availability over time from new or from its state (each solved on a grid), and its mean over a window. |
| `delivery` | numerical | The time spent at each capacity in each step of the demand: `mission_capacity`'s at the steps' ends over a window, `capacity_distribution`'s in the long run; simulated over a window where `mission_capacity` refuses, and with a `storage`. |
| `point_availability`, `mission_availability` | numerical | Each component's renewal equation, from new or from its state, solved numerically, and the system at its components' availabilities at each time; with repair crews, and for a standby group, a Markov chain followed by uniformization. |
| `availability_rate` | numerical | Each component's point availability differentiated on the grid it is solved on, times its Birnbaum importance; the jumps at scheduled events split along the path between the values either side. With limited repair crews or common-cause groups, their chains' transitions split by the component or cause that makes each (exact), and a hidden group's tests' jumps by the Shapley value. |
| `expected_failures`, `expected_events` | numerical | Each component's expected events from its renewal equation, on the grid of its availability, and the system's failures by the time-dependent Birnbaum/Vesely formula; `expected_cost` prices them, numerically when anything is priced. |
| `failure_frequency` | numerical | Each component's failures per unit of time where it is critical: its life's density for the units put into service at exact times, and its renewal equation's rate, on the grid of its availability, for the others. |
| `maintenance_effect` | numerical | The diagram's and its run-to-failure twin's `expected_events` and `expected_cost` over a window (their long-run values with no window), the downtime split into planned and unplanned by each block's probability of having failed (all of a plain component's downtime); simulated, both from one seed, where the exact methods do not reach. |
| `expected_npv`, `plan_vs_actual`, `value_now` | numerical | The expected events and time up of `expected_events` and `mission_availability`, priced and discounted, from new or from the states that a log or a history gives; `next_actions` is too, where a planned replacement is ahead. |
| `availability` (with the capacity over time and the delivered fraction), `cost` | simulated | Discrete-event simulation. |
| `compare` | numerical | The difference of the two designs' expected values: their MTTFs (`mean`), or a repairable system's mission availability and expected cost (#236); with `method="simulate"` (`control_variate=False` for a repairable one), both simulated with common random numbers. |
| `spares_demand`, `spares_stock` | numerical | Each component's replacements, a renewal process, counted on a grid; `spares_demand(method="simulate")` counts them in simulations instead. |
| `spares_front`, `spares_allocation` | numerical | Each part's demand its components' long-run replacement rates; the pipelines of METRIC and VARI-METRIC, a base's availability the diagram's at each part's chance of a hole, and the stocks by marginal analysis; emergency orders and spares sent from base to base by the published approximations the result's `models` names. |
| `repair_levels` | numerical | Each part's costs at each level from its components' long-run replacement rates, its spares by the backorders of `spares_front` (an approximation); the cheapest levels together, their equipment shared, found exactly by branch and bound. Refused with a `downtime_cost_rate` on a diagram that can do without a part. |
| `allocate_redundancy` (both kinds of RBD) | exact | Exact scoring: `method="exact"` is a proven optimum, `"greedy"` a heuristic. Cold standby (`strategy="cold"` or `"choose"`) is scored from its `StandbyModel`, numerical for units that are not Exponential. |

The nodes can change a route:

- **Standby and load-sharing nodes.** Their reliability is exact or
  numerical where one can be worked out (see [Redundancy
  models](redundancy-models.md#how-the-survival-function-is-obtained)).
  Otherwise the node is simulated (`is_simulated`): it refuses `sf`, `ff`,
  `cs` and `mean()`, and so do the exact and numerical analyses of a
  diagram that holds it, saying why, while its lifetimes are still drawn,
  so the simulations take it (`random`, `mean(method="simulate")` and
  `unreliability_interval`, or a repairable diagram's `availability` and
  `cost`). Until 0.12 its reliability was fitted to simulated lifetimes.
- **Maintenance.** Preventive maintenance makes the long-run values numerical,
  and the values over time too, replacement on condition (`"policy":
  "condition"`) among it (#161), by age or by a measured degradation
  level (#271). The exact
  values refuse a component renewed early at its maintenance group's stops
  (an `"opportunity"`). A group's set-up cost is
  exact when no member is renewed early, unless two members are replaced on
  a clock (block replacement, or never failing before an instant age
  replacement): their replacements can share a stop, and `cost()` counts
  that. Maintenance that [restores a unit only
  partly](system-maintenance.md#planned-maintenance-that-restores-partly) is
  numerical too where it goes by age and a failure renews the unit; the exact
  methods refuse it otherwise.
- **Hidden failures.** Their values are exact in closed form for a
  constant failure rate and tests and repairs in no time, and numerical
  otherwise: summed over the test intervals for any other life, and, with
  tests or repairs that take time or tests that miss failures, the cycle
  from one test that finds a failure to the next followed test by test on
  a grid (#159). A test that can last as long as its interval makes the
  exact methods refuse.
- **Standby groups.** A group's long-run values are exact from its own Markov
  chain when its units' lives and repair times are exponential, and its values
  over time numerical, from the same chain followed by uniformization. A group
  of units with any other lives and repairs is numerical, in the long run and
  over time (see [Standby groups](repairable.md#standby-groups)); one of too
  many units, mostly four or more, is refused.
- **Repair crews.** Fewer `repair_crews` than components make components wait
  for each other. With exponential lives and repairs, the long-run values
  and the importance measures are then exact from a Markov chain of the
  components' states and the repair queue (up to 200,000 states, and past
  that with [its longest queues left
  out](repairable.md#how-large-a-system-the-crews-may-have)), and the
  values over time numerical, the chain followed by uniformization, around
  nested RBDs too (#162); otherwise they refuse. (In the long run lives of any
  shape are taken, by their means, where every repair is exponential at one
  rate, first come, first served.) `allocate_redundancy`
  takes the queue in, exactly, from each design's chain; the allocations of
  availability targets refuse; and the simulations follow the queue, in
  Python.
- **Components that depend on others.** One that stops or fails with what it
  needs ([`FunctionalDependency`](dependencies.md)), or wears faster while
  another is down ([`Cascade`](dependencies.md#when-a-failure-loads-the-others)),
  is not independent of it: with exponential lives, and repairs that are
  exponential or take no time, the whole set of components so tied is one
  Markov chain, exact in the long run and numerical over time; otherwise the
  exact methods refuse, but for the first failure, and the simulations follow
  the same rules, in Python. One that runs on without what it needs changes
  no route.
- **A load or a duty that changes with the clock.** A component under a
  covariate schedule or path, or on a duty plan that changes, has a life that
  depends on when each unit goes in. Its values over time are numerical from
  new, where it is repaired as new and has no task, tests, maintenance group or
  shutdown (on a duty plan, also with tasks in no time counted in operating
  time, where its repairs take none). The long run, the exact first failure and
  the spares counts refuse it, and the simulations take it (see [Covariates
  that change over time](repairable.md#covariates-that-change-over-time)).
- **Spares.** The spares counts need each component's replacements to be a
  renewal process, or to fall on a calendar: under block replacement they
  are counted block interval by block interval, and with hidden failures on
  the tests that find them, whatever the tests and repairs take (with tests
  that can miss a failure, over where each cycle starts between the full
  tests). For the stock (#160), a fleet's units so replaced or tested are on
  the same dates, and are counted together. A Markov component's failures are
  counted along its chain. Standby groups, renewals at a
  maintenance group's stops and waiting for repair crews make them refuse,
  and `spares_demand(method="simulate")` counts them instead.
- **Imperfect repair.** `Repairable`'s costs and overhaul policies are
  analytic for a power-law process and numerical for imperfect repair, whose
  failure limits are simulated.

**For your own diagram, ask it.** `analysis_routes()` gives each analysis's
route, the reason and the nodes that decide it, without running any of them.
For a refusal, the reason is the message the method would raise. For a
repairable simulation, it also gives the engine `engine="auto"` would use:

```python
import surpyval as surv
from repyability import RepairableRBD

tested = RepairableRBD(
    [("s", "pump"), ("pump", "t")],
    {
        "pump": {
            "reliability": surv.Weibull.from_params([500, 1.5]),
            "repairability": "instant",
            "inspection": {
                "interval": 720,
                "duration": surv.Exponential.from_params([0.001]),  # 1,000 h on average
            },
        }
    },
)
routes = tested.analysis_routes()
routes["mean_availability"].route  # 'refused': a test can outlast its interval
routes["mean_availability"].nodes  # ('pump',)
routes["availability"].route       # 'simulated'
routes["availability"].engine      # with numba installed 'numba', else 'python'
```

**A single part, a repaired unit and a life say so too.** A
[`NonRepairable`](maintenance.md), a `Repairable`, a `RepairOrReplace` and
every life RePyability works out itself (a `StandbyModel`, `DegradingNode`,
`LoadSharingModel`, `MarkovComponent` and the others) have the same
`analysis_routes()`. What it says follows from the part's life, its time to
replace and the costs you gave it:

```python
from repyability import NonRepairable, StandbyModel

bearing = surv.Weibull.from_params([1000, 2.5])
pair = NonRepairable(StandbyModel([bearing, bearing]), planned_cost=1, unplanned_cost=5)
routes = pair.analysis_routes()
routes["optimal_replacement_policy"].route   # -> 'numerical'
routes["cost_distribution"].route            # -> 'numerical'
spares = [surv.Weibull.from_params([800 + 20 * i, 1.5]) for i in range(6)]    # four running, six spares that differ
StandbyModel([bearing] * 4 + spares, k=4, dormancy_factor=0.5).analysis_routes()["sf"].route   # -> 'refused'
```

## Performance

- **The exact engine is fast and cached.** On construction it reduces the
  diagram's series, parallel and *k*-out-of-*n* parts to modules with closed
  forms, and decomposes whatever is left once; every evaluation replays the
  result, so importance measures, allocation searches and array-valued times
  are cheap. Minimal path and cut sets are derived once per RBD, on first
  use.
- **Structure size.** Series-parallel diagrams stay fast at any size: they
  reduce to a single module, and their path sets are never listed. Thirty
  duplicated stages in series have `2**30` minimal path sets, yet `sf` over
  400 times takes milliseconds. The cost is in the part that does not reduce
  (bridges, cross-ties, shared nodes), the *core*: a core with few minimal
  path sets is pivoted on them, and one with more is decided by a decision
  diagram (below). Its minimal path and cut sets multiply with meshing, and
  only `get_min_path_sets()`, `path_set_probabilities` and
  `fussell_vesely(fv_type="p")` list every path set, and
  `get_min_cut_sets()` and `fussell_vesely(method="rare_event")` every cut
  set. They are read off the core's plan, one lookup each, so the 40,000
  minimal cut sets of a ladder of a hundred bridges take about a second.
  `get_all_path_sets()` lists every simple path: avoid it on large
  redundant diagrams. The exact `fussell_vesely` lists no cut sets: on
  first use it builds from the core's plan, for each node, the decision
  diagram of some minimal cut set through the node having failed (kept for
  later calls), so a ladder of thirty bridges, with 3,600 minimal cut sets,
  takes a fraction of a second.
- **Meshed diagrams: a decision diagram.** A part that does not reduce
  and may have more than a hundred minimal path sets is decided by a
  binary decision diagram built from its graph instead, without listing
  them: its nodes are decided one at a time, in an order that keeps the
  mesh's frontier narrow, and each sub-problem is known by how many
  working inputs each node still to come already has. Its size grows with
  how wide the mesh is, not with how many paths it has. Six bridges in
  series (4,096 minimal path sets) take some milliseconds this way and many
  times that by their path sets, which each bridge more multiplies; fifty
  bridges, or a 10 × 10 grid of nodes, take well under a second, and a
  random mesh of 60 nodes and 345 links a few seconds. Every result is the
  same to rounding either way. To force
  one, set `repyability.rbd.modular.CORE_METHOD` to `"paths"` or `"bdd"`
  (by default `"auto"`) before building the RBD. Path sets that would take
  more than `repyability.rbd.shannon.STEP_LIMIT` steps to work out (25
  million, about seven seconds) give way to the decision diagram by
  themselves, and are refused only where they were asked for.
- **Too meshed to work out.** A core whose decision diagram would take
  more than `repyability.rbd.bdd.STEP_LIMIT` steps to build (25 million,
  some seconds: a random mesh of 70 nodes and 485 links needs more)
  is not worked out. The RBD is still built, with
  `structure_check["is_too_meshed"]` set, and its simulations follow the
  graph itself, a node working while it has not failed and enough of its
  inputs work: a `NonRepairableRBD`'s `random`, `mean(method="simulate")`
  and `unreliability_interval`, and a `RepairableRBD`'s `availability`,
  `cost` and `simulate_timelines`, on the Python engine. The exact and
  numerical analyses refuse, saying why (`analysis_routes()` lists them).
  Raise the limit to try harder: the mesh of 70 nodes takes a minute or so.
  With numba installed (`pip install "repyability[fast]"`), a large
  decision diagram is built, and its probabilities and their gradient
  worked out, compiled, with the same plan and the same values to the
  last bit: on a 12 × 24 grid (288 nodes, 86,566 decisions) it is some
  five times as fast to build and to give the reliability at many times,
  and ten or more for the importances and the mean time to failure.
- **Simulations** are vectorised where the models allow it: `mean()` of a
  system of parametric components draws 100 000 lifetimes in well under a
  second. Availability simulations step through events, so their cost grows
  with `mc_samples` times the number of failures and repairs in the window; with
  numba installed (`pip install "repyability[fast]"`) they run compiled,
  about ten times as fast (see [The compiled
  engine](simulation.md#the-compiled-engine)).
- **Monte-Carlo error** shrinks like `1/√N`: use the confidence intervals
  (`mean_time_to_failure_interval`, `mean_availability_interval`,
  `availability_interval`, `CostResult.mean_interval`) to judge `mc_samples`, or pass
  a `tolerance` to simulate until they are narrow enough. Antithetic pairs
  and common random numbers (`compare`) get more precision from each
  simulation, and `n_jobs` spreads the simulations over several CPUs: see
  [Simulation precision and speed](simulation.md).

!!! note "Known limit: long paths through a mesh"
    The minimal path sets of the part of a diagram that does not reduce are
    found recursively, one level per node along its longest path, so a
    non-series-parallel part with a path of about a thousand or more nodes
    exceeds Python's default recursion limit of 1,000 and raises
    `RecursionError`. Raise the limit before building such an RBD:
    `sys.setrecursionlimit(10_000)` handles paths of several thousand nodes.
    A mesh with more than a hundred minimal path sets is decided by its
    decision diagram (above), which builds without recursion: four hundred
    bridges in series, 2,000 nodes, take well under a second. Series chains and
    parallel groups are reduced first, so long chains and wide systems are
    not affected.
