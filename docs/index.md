# RePyability

Reliability engineering tools for Python.

RePyability is the **computational reliability engine** for building and
analysing systems as [Reliability Block Diagrams
(RBDs)](https://en.wikipedia.org/wiki/Reliability_block_diagram). It consumes
already-fitted lifetime models (from
[surpyval](https://github.com/derrynknife/SurPyval) or any equivalent that
exposes `sf`/`ff`) as node inputs and computes system reliability,
availability, importance measures, costs, and more.

Scope notes:

- **Fitting lives in surpyval, not here.** RePyability consumes fitted models;
  fit your failure data in surpyval and pass the models in.
- **Visualisation lives in the Reliafy app, not here.** RePyability returns
  numbers and typed result objects; plotting and dashboards are a separate
  layer. [Reliafy](https://reliafy.com) is a hosted, browser-based app built
  on RePyability and SurPyval, for building reliability block diagrams and
  analysing their reliability and availability without writing code.

## Install

```bash
pip install repyability
```

## Quickstart

### System reliability over time

```python
import surpyval as surv
from repyability import NonRepairableRBD

# Two pumps in parallel feeding a valve in series:
#   start -> (pump1 | pump2) -> valve -> end
edges = [
    ("start", "pump1"), ("start", "pump2"),
    ("pump1", "valve"), ("pump2", "valve"),
    ("valve", "end"),
]
reliabilities = {
    "pump1": surv.Weibull.from_params([100, 2]),
    "pump2": surv.Weibull.from_params([100, 2]),
    "valve": surv.Weibull.from_params([200, 1.5]),
}
rbd = NonRepairableRBD(edges, reliabilities)

rbd.sf(50)                          # -> 0.8393   system reliability at t = 50
rbd.ff([50, 100])                   # system unreliability at t = 50, 100 (an array)
rbd.mean_time_to_failure()          # -> 93.82    mean time to failure, exactly
rbd.birnbaum_importance(50)         # per-node Birnbaum importance at t = 50
```

Minimal path and cut sets are available too, listed smallest first:

```python
rbd.minimal_path_sets()
# [frozenset({'pump1', 'valve'}), frozenset({'pump2', 'valve'})]
rbd.minimal_cut_sets()
# [frozenset({'valve'}), frozenset({'pump1', 'pump2'})]
```

You can force nodes working or failed to explore conditional behaviour:

```python
rbd.sf(50, working_nodes=["pump1"])   # -> 0.8825   given pump1 is perfect
rbd.sf(50, broken_nodes=["valve"])    # -> 0.0      given the valve has failed
```

### Repairable systems: availability

For repairable systems, give each component a reliability **and** a
repairability (time-to-repair) distribution:

```python
from repyability import RepairableRBD

components = {
    "A": {
        "reliability": surv.Exponential.from_params([0.1]),
        "repairability": surv.Exponential.from_params([1.0]),
    },
    "B": {
        "reliability": surv.Exponential.from_params([0.2]),
        "repairability": surv.Exponential.from_params([1.0]),
    },
}
plant = RepairableRBD([("s", "A"), ("s", "B"), ("A", "t"), ("B", "t")], components)

plant.mean_availability()    # -> 0.9848   long-run availability, exact

result = plant.availability(t_simulation=100.0, mc_samples=2_000, seed=0)
result.availability          # mean availability at each event time
result.timeline              # the event times
result.criticalities.iou.up  # intersection-over-union importance (system up)
```

`availability()` returns a typed
[`AvailabilityResult`][repyability.AvailabilityResult]; see
[Repairable systems](guide/repairable.md).

## What it does

| Area | Capabilities | Guide |
|---|---|---|
| Structure | Series, parallel, *k*-out-of-*n*, junctions, shared components, nested subsystems, path and cut sets, validation | [Building an RBD](guide/building.md) |
| Fault trees | OR, AND and VOTE gates with repeated events; exact top event probability, minimal cut sets ranked by probability, importance measures, common-cause groups; conversion to and from block diagrams; NOT gates with prime implicants; dynamic gates (PAND, SPARE, SEQ, FDEP) over time, over repaired events too; components that wear before they fail; repair crews; Open-PSA export | [Fault trees](guide/fault-trees.md) |
| Event trees | An initiating event's frequency through barriers, given as fault trees that share events or as protection layers (LOPA), to each outcome's frequency, exact; importance measures, sensitivities, uncertainty intervals, the expected consequence and the frequency of N or more; Open-PSA files read and written | [Event trees](guide/event-trees.md) |
| Markov models | A whole system given as its states and the rates between them (IEC 61165): the states' probabilities over time and in the long run, the visits to each, the availability, the failures, the first failure, what it costs and delivers, and how far each value moves with each rate, exact | [Markov models](guide/markov-models.md) |
| Reliability | Exact `sf`/`ff`, density, hazard, conditional survival, the exact MTTF (or simulated, with confidence intervals), B*X* life; uncertainty intervals from uncertain component models | [Reliability of a system](guide/reliability.md) |
| Phased missions | Missions through phases with their own durations and diagrams over the same components, with common-cause groups, blocks on standby, repair during the phases and blocks that a phase calls on a number of times: the exact mission reliability and the chance of failing in each phase, or simulated, and how sure they are, from the fits | [Phased missions](guide/phased-missions.md) |
| Networks | Undirected or directed networks with failing links and nodes: the exact reliability of the connection between two terminals, several or all of them, minimal paths and cuts, link importance and mean time to disconnection, or simulated; with repaired links, the connection's availability and how often it is lost; the capacity between two terminals, with links that lose part of it | [Networks](guide/networks.md) |
| Importance | Birnbaum, improvement potential, RAW, RRW, criticality, Fussell–Vesely, structural importance, parameter sensitivity | [Importance measures](guide/importance.md) |
| Sensitivity | The Greeks: how far the system moves with each component and lever (delta), the shares of a change, complements and substitutes (gamma), what is moving it now and what caused its failures (theta), and whose parameter uncertainty widens the answer (vega) | [Sensitivities: the Greeks](guide/greeks.md) |
| Live state | Reliability, remaining life and importance given each component's age; covariate-dependent components and load schedules | [Condition-based evaluation](guide/condition-based.md) |
| Redundancy | Cold, warm and hot standby, imperfect switching, repeated nodes, load sharing | [Redundancy models](guide/redundancy-models.md) |
| Dependence | Beta-factor, Multiple Greek Letter and alpha-factor common-cause groups, splitting a probability or a failure rate, in block diagrams, repairable systems and fault trees | [Common-cause failures](guide/common-cause.md) |
| What feeds what, and what loads what | Components that need others to work (a power supply, a network), wherever they are drawn, and that stop, fail or run on without them, in block diagrams and repairable systems; components that wear faster while others are down (a shared load, a cooling fan), in repairable systems | [Components that depend on others](guide/dependencies.md) |
| Availability | Long-run availability, failure frequency, MUT/MDT/MTBF; exact availability over time and over a mission, and the unavailability to its own precision; simulated histories with criticality measures; shared repair crews, exact for exponential components in the long run and numerical over time and for a few of any other lives, which may take time to come or work shifts; repairable standby groups | [Repairable systems](guide/repairable.md) |
| Capacity | The exact distribution of how much a system can deliver, from its components' capacities (with several levels, or degrading through stages over time), at a time or in the long run; the probability of meeting a demand, the expected capacity and the production availability; what is delivered against a demand that varies over time, and through a tank between two stages | [System capacity](guide/capacity.md) |
| Cost | Exact long-run cost rate; simulated cost distributions with percentiles; costs drawn from distributions; total cost of ownership, discounted to a present value, and the redundancy that minimises it, whole trains among it | [Costs](guide/costs.md) |
| Maintaining a system | Scheduled preventive maintenance (age or block replacement) priced exactly at system level, and its intervals chosen for a cost or availability target; replacement on condition at periodic inspections, numerical in the long run and over time; opportunistic maintenance; hidden failures found by periodic inspection (PFDavg) | [Maintaining a system](guide/system-maintenance.md) |
| Spares | The distribution of each component's replacements over a horizon, for a system or a fleet, and the stock that meets a fill rate or a stock-out target for a replenishment lead time; interchangeable components' spares pooled on one shelf; for bases with a depot, the stock of each site for a budget or an availability, and where each part is best repaired | [Spares](guide/spares.md) |
| Design | Optimal redundancy allocation within a budget (of one or several resources) or to a target, with a choice of component types, k-out-of-n nodes and cold standby spares, and the whole cost-reliability trade-off; reliability-redundancy allocation; reliability allocation by equal and ARINC-style apportionment, minimum effort (Albert), cost-based (Mettas), AGREE and feasibility-of-objectives methods; availability allocation, to MTTF and MTTR targets or the cheapest mix of the two | [Design and allocation](guide/design.md) |
| Maintenance | Age replacement; overhaul under minimal or imperfect repair; replace at the *N*-th failure; how sure a best interval is, from the fit behind it | [Maintenance policies](guide/maintenance.md) |
| Schedules | Which dates a rule gives (every so many days, weeks, months or years; weekday patterns in a month or a named month; given dates; seasons and excluded dates), when tasks fall due on them, and the work by period | [Schedules on the calendar](guide/schedule.md) |
| Simulation | Simulating to a tolerance, antithetic pairs, parallel runs, and comparing designs with common random numbers | [Simulation precision and speed](guide/simulation.md) |
| Persistence | JSON round-trips, every result as plain data (`to_dict()`), seeded reproducibility | [Saving, reproducibility and performance](guide/saving.md) |

## Where to next

- **[Learn](learn/index.md)**: a short course in system reliability
  engineering, from a single part's lifetime to designing and maintaining
  whole systems. Each lesson works the ideas out by hand and then with
  RePyability, with exercises and worked answers. Start here if the theory is
  new to you.
- **[Tutorial](tutorial.md)**: a start-to-finish worked example. Model a
  system, find its weak link, price extra redundancy, read its remaining life
  from live state, and cost it.
- **[User guide](guide/index.md)**: every capability, argument and return
  contract, with runnable examples.
- **[Concepts](concepts.md)**: the theory: path and cut sets, the exact engine,
  choosing an importance measure, conditioning, standby and load sharing,
  common cause, availability, cost, allocation and maintenance models.
- **[How each node is worked out](nodes.md)**: one table of every kind of node,
  and whether its values are exact, numerical or simulated.
- **[API reference](api/index.md)**: every public class and method.
