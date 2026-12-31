# Spares

Every failure uses a spare, and so does every preventive replacement. How
many will a fleet use in a year, and how many should the store hold when a
spare takes twelve weeks to arrive? `RepairableRBD.spares_demand` and
`RepairableRBD.spares_stock` answer both for each component of a diagram,
from the models behind its availability and costs. (For systems that are
flown on missions, so many a day, by whichever of a fleet is ready, see
[mission programmes](programmes.md#the-spares-to-hold).)

For a fleet at several [bases with a depot](#bases-and-a-depot),
`spares_front` and `spares_allocation` give the stock of each site, and
`repair_levels` [where each part is best
repaired](#where-each-part-is-repaired).

## Demand over a horizon

A pump that wears out (Weibull, MTTF 1,775 hours) and takes about 8 hours to
replace, and a seal with a constant failure rate, replaced in no time, in
each of a fleet of 20 systems:

```python
import surpyval as surv
from repyability import RepairableRBD

pump = {"reliability": surv.Weibull.from_params([2000.0, 2.5]),      # MTTF 1,775 h
        "repairability": surv.LogNormal.from_params([2.0, 0.5])}     # about 8 h
seal = {"reliability": surv.Exponential.from_params([1 / 4000.0]),   # MTTF 4,000 h
        "repairability": "instant"}
edges = [("s", "pump"), ("pump", "seal"), ("seal", "t")]
rbd = RepairableRBD(edges, {"pump": pump, "seal": seal})
demand = rbd.spares_demand(8760.0, fleet=20)    # a year, from new
demand["pump"].mean            # -> 90.17
demand["pump"].std             # -> 4.47
demand["pump"].stock(0.95)     # -> 98   pumps last the year with probability 0.95
demand["seal"].mean            # -> 43.80   Poisson: 20 x 8,760 / 4,000
demand["seal"].stock(0.95)     # -> 55
```

Each result is the distribution of the spares used: `probabilities` (of 0,
1, 2, ... spares) with its `mean` and `std` (properties), `covered(s)`, the
probability that `s` spares last the horizon, and `stock(p)`, the fewest
that last it with probability `p`. The components are counted from new, and
a fleet's systems independently; `nodes` picks the components (by default
all of them). A sub-system (a nested `RepairableRBD`) is counted by its
components, each as `(node, component)`, exactly through its own models,
the same as the system drawn flat, or by simulation from its own runs on
the same seed (nothing in the parent changes them, but a shutdown that
stands it still or a group that renews it, refused). A part may pool
spares across levels (`parts={"seal": ["p", ("q", "a")]}`): their demands
are independent, so its count is their sum. (So does the simulated shelf,
[below](#how-many-to-hold-to-be-sure); the long-run stock still refuses a part
across levels.)

The seals' count is Poisson, as for any constant failure rate with instant
replacement. The pumps' is not:

- **New pumps rarely fail young.** The fleet uses 90.2 pumps in its first
  year, against 98.3 a year in the long run (20 × 8,760 / 1,783, a pump's
  cycle being its life and its replacement).
- **Worn pumps fail at regular intervals.** The count's standard deviation
  is 4.5, against 9.5 for a Poisson count with the same mean, so 98 pumps
  last the year with probability 0.95 where a Poisson estimate would hold
  106.

Preventive replacement uses spares too. Replacing each pump at 1,000 hours
of age nearly doubles the pumps used (see
[Costs](system-maintenance.md#preventive-maintenance) for whether it pays):

```python
renewed = dict(pump, preventive={"interval": 1000.0,
                                 "duration": surv.Exponential.from_params([1 / 4.0])})
maintained = RepairableRBD(edges, {"pump": renewed, "seal": seal})
maintained.spares_demand(8760.0, fleet=20, nodes=["pump"])["pump"].mean   # -> 172.34
```

## Stock with a lead time

A store that reorders each spare as it is used, and receives it a lead time
later (one-for-one, or `(S − 1, S)`, replenishment), holds its stock `S`
less the spares on order: those used in the last lead time. `spares_stock`
finds the fewest to hold, in the long run, for a `fill_rate` (the fraction
of demands met from the shelf), a `stockout_probability` (the fraction of
time the shelf is empty), or both:

```python
stock = rbd.spares_stock(2016.0, fill_rate=0.95, fleet=20)   # 12 weeks to arrive
stock["pump"].stock                   # -> 28
stock["pump"].fill_rate               # -> 0.9737
stock["pump"].stockout_probability    # -> 0.0380
stock["seal"].stock                   # -> 16
```

Each result holds the distribution of the spares on order at a random time
were the demand to go on while a repair waits (`on_order`: 22.6 pumps on
average) and as a demand finds them (`on_order_at_demand`), and
`fill_rate_for(s)` and `stockout_probability_for(s)` give what any other
stock achieves:

```python
stock["pump"].fill_rate_for(26)       # -> 0.8942
```

- **A unit waiting for a spare makes no demand.** It is down until the
  spare comes, so when the shelf is empty fewer units can fail and the
  demand slows: of the 20 seals, `k - S` are waiting when `k > S` are on
  order. The values for a stock take that in, as a finite source (a
  machine-repairman model), and `on_order_for(s)` is the distribution
  then. For units with one constant failure rate, replaced in no time,
  as the seals, it is exact (`exact` is True): one spare for one such
  unit with `λL = 0.3` meets `1 / 1.3 = 76.9%` of demands, where the
  demand going on would say `exp(-0.3) = 74.1%`. Otherwise, as for the
  pumps, it is an approximation (`exact` is False), which a warning and the
  result's `reason` say. It is close where stock-outs are rare, and several
  percent off where they are common: short of the shelf's fill rate (on the
  side of holding more) for wear-out lives, by much with a lead time of
  several lives, and past it for lives that fail early (0.70 where the shelf
  meets 0.67). Get the shelf's own with `method="simulate"` (below), over a
  horizon of many lead times.
- **Poisson demand**, as the seals', would find the shelf as it is at a
  random time; with the waiting units, a demand comes less often while
  the shelf is empty, so its fill rate (0.9530) is a little more than one
  minus its stock-out probability (0.0493).
- **Wear-out demand is steadier.** A Poisson estimate at the pumps' rate
  would hold 32 pumps, where 28 meet the fill rate. And a demand finds
  fewer on order than a random time does (a pump that has just failed is
  unlikely to have failed shortly before), so the pumps' fill rate is
  higher than one minus their stock-out probability.
- **The lead time** is fixed: a supplier's delivery, or, for a repairable
  spare sent to a repair shop and back to the shelf, the shop's turnaround.
- **A fleet** shares one store, its systems' independent demands adding
  up. Those replaced or tested on a calendar are so [on the same
  dates](#a-fleets-stock-on-the-same-dates).

## Emergency orders

A spare that takes three months by the ordinary route can often be had in
three days for a price. With an `emergency_time`, a demand that would wait
longer than that for a spare (none on the shelf, and none on order due so
soon) places an emergency order in place of its ordinary one. Four pumps
failing every 8,000 hours, 2,160 hours to get a spare, and 72 hours and
6,500 for an emergency one:

```python
site = RepairableRBD(
    [("s", "pump"), ("pump", "t")],
    {"pump": {"reliability": surv.Exponential.from_params([1 / 8000]),
              "repairability": "instant"}})
urgent = site.spares_stock(
    2160.0, fill_rate=0.9, fleet=4,
    emergency_time=72.0, emergency_cost=6500.0)["pump"]
urgent.stock                          # -> 3
urgent.fill_rate                      # -> 0.9252
urgent.emergency_probability          # -> 0.0677   an order is an emergency
8760 * urgent.emergency_rate          # -> 0.2962   emergency orders a year
8760 * urgent.emergency_cost_rate     # -> 1925.5   what they cost a year
```

`emergency_rate_for(s)` and `emergency_probability_for(s)` give any other
stock's, so the stock can be weighed against the orders it saves. With
2,400 a year to hold a spare, three are the cheapest:

```python
def yearly(stock):
    orders = 8760 * urgent.emergency_rate_for(stock)
    return 2400.0 * stock + 6500.0 * orders

[round(yearly(stock)) for stock in range(5)]   # [28216, 16811, 10739, 9126, 10094]
min(range(20), key=yearly)            # -> 3
```

- **What is exact.** For units with one constant failure rate, replaced
  in no time, these are exact, the units that wait making no demand. They
  depend on the two times only, not on how either varies. (The model is
  Moinzadeh and Schmidt's, 1991, with a finite number of units.)
- **Other lives** (wear-out, repairs that take time, schedules) are
  refused, and simulated instead: `method="simulate"` with a `horizon`
  takes the same `emergency_time` and `emergency_cost`, and gives
  `emergency_probability` and `mean_emergencies` (in a run, from new) with
  their standard errors.

## One shelf for interchangeable parts

The same part often serves several positions: the seals of a station's
three pumps come from one bin. `parts={part: [nodes]}` pools their spares
under the part's name (#183), for `spares_demand` and `spares_stock` alike.
A pooled shelf needs fewer spares than one for each position, as the
positions seldom all draw on it at once:

```python
seal = {"reliability": surv.Weibull.from_params([4000.0, 1.8]),
        "repairability": surv.LogNormal.from_params([2.0, 0.5])}
station = RepairableRBD(
    [("s", f"seal{i}") for i in (1, 2, 3)] + [(f"seal{i}", "t") for i in (1, 2, 3)],
    {f"seal{i}": dict(seal) for i in (1, 2, 3)}, k={"t": 2})   # 2 of 3 trains
six_weeks = 6 * 168.0
each = station.spares_stock(six_weeks, fill_rate=0.95, fleet=13)
sum(s.stock for s in each.values())   # -> 21   7 for each position
shelf = station.spares_stock(six_weeks, fill_rate=0.95, fleet=13,
                             parts={"seal": ["seal1", "seal2", "seal3"]})
shelf["seal"].stock                   # -> 17
shelf["seal"].fill_rate               # -> 0.9714
```

The positions' demands are independent, so a part's is their sum: for its
stock, a demand comes from position `i` with its share of the long-run
replacement rates, and finds `i`'s spares on order as its own demands do
and the others' as at a random time. The positions may differ, one under
age replacement and the others not. A node is in one part at most, and a
part is named apart from the components; given with `parts`, `nodes` (by
default none then) still counts components on their own. Two members of
one common-cause group are refused, as their shared causes replace them
together.

## How many to hold to be sure

The stock above is the long run's. To be *sure* of getting through a year
(or any horizon) without a repair waiting, ask `spares_stock` to simulate
the shelf, `method="simulate"`: each run starts with `S` on the shelf, a
spare used is reordered at once and arrives the lead time later, and a
repair that finds the shelf empty waits for the next to arrive, the unit
down meanwhile (so its next failure comes later). Stocks 0, 1, 2, ... are
run on one seed until each meets its target:

```python
sure = rbd.spares_stock(2016.0, method="simulate", horizon=8760.0,
                        no_stockout=0.9, mc_samples=10000, seed=1)
sure["pump"].stock                # -> 3
sure["pump"].no_stockout          # -> 0.9927
sure["pump"].no_stockout_bound    # -> 0.9911
sure["pump"].by_stock[2]["no_stockout"]   # -> 0.8169
```

- **`no_stockout`** is the chance of no stock-out at all over the
  horizon, from new with a full shelf. The target is met by its lower
  confidence bound (Clopper-Pearson, at `confidence=0.95` by default), so
  three pumps are "90% sure, with 95% confidence"; two get through only
  82% of years. `fill_rate` and `stockout_probability` can be asked for
  too, over the horizon (their estimates), and every stock tried is in
  `by_stock`.
- **What takes a spare:** each replacement, as `spares_demand` counts
  them (a failure repaired as new, a group's unit failures). A failure
  repaired imperfectly (the spec's `"repair"`) is a repair, and takes one
  only with `repairs=True`.
- **When the lead time is longer than the horizon**, nothing ordered
  arrives in it, and the chance is exact without simulating:
  `spares_demand(horizon)[node].covered(S)`.
- **With repair crews**, a repair that waits for its spare queues for a
  crew only once the spare is in: no crew is held while it is on its way.
- **A preventive task** that replaces the unit takes a spare too. With the
  shelf empty the task is put off until the spare is in, the unit running
  on as it is; should it fail first, the failure takes the spare ordered
  for the task, and waits for it.
- **An inspection that finds a unit due** (replacement on condition) takes a
  spare. With the shelf empty the unit runs on until one comes, or until it
  fails, with no inspection between; the inspection is paid for on its day.
- **A maintenance group's stop**, or a shutdown that renews units early,
  renews those that are old enough with the spares on the shelf, in the
  group's order. One with none is left as it is: nothing is ordered for it, as
  it is not due, and it keeps its own date. Work that is due waits for its own
  spare as above, whatever the others do, and opens a stop when it is done.
- **A test that finds a hidden failure** takes a spare, and the repair
  starts once the test is over and the spare is in. With repair crews, the
  crew that tests it goes on with the repair if the spare is in by then.
  Otherwise it leaves, and the repair asks for one once the spare is in.
- **A fleet** (`fleet=20`) draws on one shelf: its systems are run as one
  diagram of their components (refused where repair crews, maintenance or
  common-cause groups, shutdowns or sub-systems would couple them).
- **A sub-system's components** each have a shelf of their own, keyed
  `(node, component)`, run in the sub-system's own loop with its own tasks,
  tests and crews. With `parts=` one shelf serves components at several
  levels, each demand met in its turn. At one instant the failures of the top
  level are taken first, and then the sub-systems in the diagram's order. Three
  pumps, one at the top and two in a skid, for a year in which each fails once
  on average and a spare takes twelve weeks:

  ```python
  swapped = {"reliability": surv.Exponential.from_params([1 / 8760.0]),
             "repairability": "instant"}
  skid = RepairableRBD([("s", "p1"), ("p1", "p2"), ("p2", "t")],
                       {"p1": swapped, "p2": swapped})
  plant = RepairableRBD([("s", "p"), ("p", "skid"), ("skid", "t")],
                        {"p": swapped, "skid": skid})
  plant.spares_stock(
      2016.0, method="simulate", horizon=8760.0, no_stockout=0.9, seed=1,
      parts={"pump": ["p", ("skid", "p1"), ("skid", "p2")]})["pump"].stock   # -> 3
  ```
- `parts=` pools shelves. A shelf is not simulated yet, with repair crews,
  for a unit a shutdown pauses, which is refused with the reason.
- **How fast.** With numba, the [compiled
  loop](simulation.md#the-compiled-engine) runs the shelves of a system's own
  components, plain or replaced at an age or on a block, to the same results.
  Shelves with crews, tests, inspections, groups, sub-systems or emergency
  orders run in Python.

To keep a bad year's *downtime* under a limit rather than avoid every
stock-out, the spares are a lever of `least_spend_for_downtime` (see
[Costs](costs.md#downtime-you-can-be-sure-of)): each spare more on a
node's shelf at its holding price, every design run with the shelf.

```python
found = rbd.least_spend_for_downtime(
    8760.0, 200.0,
    spares={"pump": {"price": 1500.0, "lead_time": 2016.0},
            "seal": {"price": 50.0, "lead_time": 2016.0}},
    mc_samples=2000, seed=1)
found.design.spares["pump"], found.design.spares["seal"]   # (3, 3)
found.design.spend    # -> 4650.0
```

## A shelf in the diagram

The shelf can be part of the diagram itself, a component's `"spares"`:
its `"stock"` at the start, its `"lead_time"`, and optionally
`"repairs"` (whether a failure repaired imperfectly takes a spare). Every
simulation then runs with it: `availability()`, `cost()`,
`simulate_timelines()`, `spares_demand(method="simulate")` and the rest,
on the rules above.

```python
stocked = dict(pump, spares={"stock": 2, "lead_time": 2016.0})
kept = RepairableRBD(edges, {"pump": stocked, "seal": seal})
kept.availability(8760.0, mc_samples=2000, seed=1).mean_availability   # -> 0.9854
```

The pumps' waits for a spare take the year's availability from 0.9957,
with a pump always on hand, to 0.9854.

- **The exact and numerical analyses refuse the node** (the long run,
  the values over time, the expected events and costs, the importance
  measures, the spares used exactly, ...), saying to simulate: none of
  them takes the waits for a spare. `analysis_routes()` says which.
- **`spares_stock(method="simulate")` and the `spares` lever** try shelves
  of their own on the nodes they are given; the other nodes keep their
  own. The lever starts from the node's shelf: its stock, lead time and
  `repairs` are the lever's defaults, so `spares={"pump": {"price":
  1500.0}}` is enough. A node's copies draw on its shelf.
- **A sub-system's component** keeps its shelf in the sub-system's own
  loop, as `(node, component)` above, with the sub-system's own tasks, tests
  and crews, at any depth.
- **What it does not take** is refused when the diagram is built, saying
  what to do. The diagram saves and loads with its shelves.

## Bases and a depot

A fleet's repairable spares are held where its systems run and at a depot
behind them. A failed part is swapped for one from the base's shelf and
repaired: at the base if it can be, or else at the depot, the base
ordering a replacement from the depot at once. Every shelf is replenished
one for one. A system with no part to fit waits for one, a *backorder*,
and the question is the system's: how many of each part at each site for
the most availability per dollar. `spares_front` gives the spend against
the fleet's availability, and `spares_allocation` the stock for a target
or a budget (Sherbrooke's METRIC and VARI-METRIC).

Twenty systems at two bases, each with a pump, a valve and two
controllers, every one needed:

```python
E = surv.Exponential.from_params
swap = lambda mttf: {"reliability": E([1 / mttf]), "repairability": "instant"}
names = ["pump", "valve", "c1", "c2"]
system = RepairableRBD(
    list(zip(["s"] + names, names + ["t"])),
    {"pump": swap(2000.0), "valve": swap(5000.0),
     "c1": swap(8000.0), "c2": swap(8000.0)})
bases = {"north": 12, "south": 8}
parts = {
    "pump": {"price": 12000.0, "base_repair_fraction": 0.3,
             "base_repair_time": 48.0, "depot_repair_time": 600.0,
             "ship_time": 72.0},
    "valve": {"price": 3000.0, "base_repair_fraction": 0.5,
              "base_repair_time": 24.0, "depot_repair_time": 400.0,
              "ship_time": 72.0},
    "controller": {"price": 25000.0, "nodes": ["c1", "c2"],
                   "base_repair_fraction": 0.1, "base_repair_time": 72.0,
                   "depot_repair_time": 900.0, "ship_time": 120.0},
}
held = system.spares_allocation(bases, parts, target_availability=0.95)
held.spend                           # -> 246000.0
held.availability                    # -> 0.9578
held.backorders                      # -> 0.8563
held.depot_stock                     # {'pump': 4, 'valve': 2, 'controller': 4}
held.base_stock["north"]             # {'pump': 2, 'valve': 1, 'controller': 1}
held.base_stock["south"]             # {'pump': 1, 'valve': 1, 'controller': 1}
held.base_availability["south"]      # -> 0.9547
held.depot_delay["pump"]             # -> 128.37   hours an order waits at the depot
```

A part's spec gives its `"price"`, the chance a failure is repaired at
the base (`"base_repair_fraction"`, by default 1: no depot), the mean
repair times at the base and the depot, and the `"ship_time"` from a
base's order to its arrival once the depot has one to send. Its demand
is, by default, the long-run replacement rate of its components in the
diagram (its `"nodes"`, or the component of its name), as `spares_stock`
counts them, and its `"quantity"` in a system the number of those nodes;
`"demand_rate"` (failures per system per unit time) gives it directly. The
systems are taken to ask for their spares one at a time: where they are swapped
or tested on the same dates, and ask all at once, it warns, as it then holds too
little for a date ([one site's stock](#a-fleets-stock-on-the-same-dates) counts
them together).

`spares_front` returns every point on the way, from nothing held, until
a `budget` or a `target_availability` is reached:

```python
front = system.spares_front(bases, parts, budget=60000.0)
len(front)                           # -> 8
front[0].availability                # -> 0.5631
front[-1].spend                      # -> 57000.0
front[-1].availability               # -> 0.7217
```

- **The pipelines.** With Poisson demand, the parts in a repair shop are
  Poisson with mean the demand times the mean repair time, whatever the
  repair times' distribution (Palm's theorem). The depot's pipeline is
  exactly that, and a base's order waits the depot's expected backorders
  over its demand. A base's pipeline (its own repairs and its orders) has
  a known mean; `method="metric"` takes it as Poisson, which understates
  the backorders, as the depot's delays come in runs. The default,
  `"vari-metric"`, gives the pipeline its variance too and a negative
  binomial of that mean and variance. Here METRIC would stop at 218,000
  and call it 0.9500, a stock VARI-METRIC puts at 0.9396.
- **Availability.** A base's is the product over parts of `(1 − EBO /
  (N Z))^Z`: `EBO` its expected backorders of the part, `N` its systems
  and `Z` the part's number in each. The fleet's is the bases' weighed by
  their systems. That is every part needed, a series system; on any
  other diagram, see [redundant parts](#redundant-parts) below.
- **The front.** For each part, the best split of each count between the
  depot and the bases is found, and the counts on the lower convex hull
  of backorders against count are kept; the parts' steps are then taken
  in the order of backorders removed per dollar (marginal analysis). Each
  point has the fewest expected backorders of any stock at its spend or
  less. A count off the hull is not on the front, and the split of a
  part's count may change from one point to the next (a valve moves from
  the depot to the bases at 30,000 above).
- **The demand goes on** while a system waits, as METRIC takes it, where
  `spares_stock` slows it (a system waiting makes no demand): the two
  agree where backorders are few, which is where a target puts the stock.
  With one base that repairs everything itself, the base's pipeline is
  `spares_stock`'s `on_order` for a constant failure rate. To slow it here
  too, see [below](#demand-while-systems-wait).

- **A front by availability that is sure.** With one base whose systems need
  every part, the logarithm of the availability is a sum over the parts, so
  marginal analysis on it is sure of the best:
  `objective="log-availability"` gives points each with the highest
  availability of any stock at its spend or less. A stock between two of its
  points may still be cheaper for a target between theirs. The other
  objectives' points were not always the best: of 1,846 by `"availability"`
  on drawn single bases of two parts 56 fell short, and of 2,693 by
  `"backorders"` 300, by up to 0.34 and 0.11. With several bases what is sure
  is the product of the bases' availabilities, each as often as it has systems: the most at each spend. No
  base is left down for another's sake, and the *fleet's* availability is then
  often short of what another stock gives, by 0.05 on average in 1,119 points
  on drawn pairs of bases: take `"availability"` for that, which was 0.002
  short on average, and at worst 0.20. Nothing here is sure of the best
  availability of several bases together.

### A base's own times

Bases differ: a remote one repairs fewer parts itself and waits longer
for the depot. A part's `"base_repair_fraction"`, `"base_repair_time"`
and `"ship_time"` each take one number, or `{base: value}` naming every
base (the depot's repair time is the depot's, one number). The fleet
above, with the south base repairing 10% of its pumps in 96 hours and
waiting 240 hours for an order (360 for a controller):

```python
own = {
    "pump": {**parts["pump"],
             "base_repair_fraction": {"north": 0.3, "south": 0.1},
             "base_repair_time": {"north": 48.0, "south": 96.0},
             "ship_time": {"north": 72.0, "south": 240.0}},
    "valve": {**parts["valve"],
              "ship_time": {"north": 72.0, "south": 240.0}},
    "controller": {**parts["controller"],
                   "ship_time": {"north": 120.0, "south": 360.0}},
}
remote = system.spares_allocation(bases, own, target_availability=0.95)
remote.spend                         # -> 295000.0
remote.availability                  # -> 0.9618
remote.depot_stock                   # {'pump': 4, 'valve': 2, 'controller': 3}
remote.base_stock["south"]           # {'pump': 3, 'valve': 1, 'controller': 2}
```

The stock moves from the depot to the bases, and to the south. The
stock found for bases alike would give this fleet less, which is what
`depot_stock` and `base_stock` are for: given, a stock is valued rather
than chosen.

```python
as_before = system.spares_allocation(
    bases, own, depot_stock=held.depot_stock, base_stock=held.base_stock)
as_before.spend                      # -> 246000.0
as_before.availability               # -> 0.9196
as_before.base_availability["south"]  # -> 0.8633
```

A base may work its systems harder than the others too. A part's
`"demand_factor"` multiplies its demand, for every base or by base, and a
`"demand_rate"` may be given by base. With the south flying twice as much:

```python
harder = {name: {**part, "demand_factor": {"north": 1.0, "south": 2.0}}
          for name, part in parts.items()}
as_before = system.spares_allocation(
    bases, harder, depot_stock=held.depot_stock, base_stock=held.base_stock)
as_before.base_availability["south"]  # -> 0.7845
more = system.spares_allocation(bases, harder, target_availability=0.95)
more.spend                           # -> 332000.0
more.base_stock["south"]             # {'pump': 2, 'valve': 1, 'controller': 2}
```

### Demand while systems wait

A system that waits for a pump fails no more pumps. Where a fleet is small or
spares are few that matters: the demand taken as going on is more than there
is. `waiting_demand` says what a system goes on asking for while it waits:
every part (`"full"`, the default), every part but those it waits for
(`"part"`), or, being down, nothing (`"system"`):

```python
stock = {"depot_stock": held.depot_stock, "base_stock": held.base_stock}
for said in ("full", "part", "system"):
    print(system.spares_allocation(bases, parts, waiting_demand=said, **stock)
          .availability)             # 0.9578, 0.9618, 0.9648
system.spares_front(bases, parts, budget=0.0)[0].availability   # -> 0.5631
system.spares_front(bases, parts, budget=0.0,
                    waiting_demand="system")[0].availability     # -> 0.6565
fewer = system.spares_allocation(
    bases, parts, target_availability=0.95, waiting_demand="system")
fewer.spend                          # -> 218000.0
```

At a stock for 95% the demand going on hides 0.4 to 0.7 of a percent of
availability, and here the last 28,000 of the spend. With nothing held it
hides 9 percent.

- **How it is worked out.** With `k` of a part in a base's pipeline and `s`
  held, `(k − s)+` of the base's `P` places wait, and the other `P − (k − s)+`
  ask. Where parts come back independently of one another, the chance of `k` is
  then that at the full demand times `1 − (j − s)+ / P` for every `j` below
  `k`, scaled to add up to 1, whatever the times' distributions. That is exact
  for a constant failure rate where nothing is held at the depot or a base
  repairs all of its own (a machine repairman's formula, `spares_stock`'s at
  one site). Behind a depot with stock it is taken of VARI-METRIC's pipeline
  as well, and the depot is asked for the less that the bases ask for on
  average.
- **`"system"`** is for a system that needs every part. One that waits is then
  down and fails nothing else, so it waits for one part alone, and the
  availability is one less the systems that wait, not a product over the
  parts. Each part's demand comes from the systems that wait for no other.
- **How far off it is.** Behind a depot with stock, the availability of 12
  single bases was off by 0.002 on average and 0.011 at most, against the chain
  of every state of each (with the demand going on, by up to 0.19). Where a
  grounded system asks for nothing it is exact for a base with no depot stock
  that holds nothing itself, and approximate once some is held: at 111 drawn
  bases of one to eight systems, each asking for up to 6 parts in a repair
  time, it was off by 0.0005 on average, and by 0.006 at most, at a base of one
  system. For 20 bases in 10 simulated fleets it was off by 0.002 on average
  for `"part"` and 0.004 for `"system"`, the simulations' own error in that.
- **The front** adds one spare at a time to the base where it leaves the
  fewest waiting, for each stock at the depot, which is not a proof of the
  fewest. For `"system"` its stocks are those that `"part"` chooses, valued as
  `"system"`. The results' `models` say that the demand was slowed.
- Not with parts within parts, emergency orders, spares sent between bases or
  `cannibalise=True` (refused). An emergency order is there so that no system
  waits for long.

### Redundant parts

On a diagram that is not a series system a missing part need not ground
a system. A base's availability is then the diagram's own. A place the
system needs is empty with chance `EBO / (N Z)`, on its own, as in a
series system. A part's places that stand in for each other are taken
together: a base's `B` backorders are holes in places drawn evenly from
its `P = N Z`, so two pumps, either enough, are both missing with chance
`E[B (B − 1)] / (P (P − 1))`, which is more than the square of `EBO / P`
(backorders vary more than their mean says). And the stock is chosen by
what it buys:
`objective="availability"` takes, at each step, the spares that add the
most fleet availability per dollar from the stock reached, where
`"backorders"` counts a backorder of a pump a system does without as one
that grounds it. The default, `"auto"`, is `"availability"` for a diagram
that is not a series system and `"backorders"` for one that is.

The same fleet with two pumps in each system:

```python
paired = RepairableRBD(
    [("s", "p1"), ("s", "p2"), ("p1", "valve"), ("p2", "valve"),
     ("valve", "c1"), ("c1", "c2"), ("c2", "t")],
    {"p1": swap(2000.0), "p2": swap(2000.0), "valve": swap(5000.0),
     "c1": swap(8000.0), "c2": swap(8000.0)})
pairs = {**parts, "pump": {**parts["pump"], "nodes": ["p1", "p2"]}}
held = paired.spares_allocation(bases, pairs, target_availability=0.95)
held.objective                       # 'availability'
held.spend                           # -> 210000.0
held.availability                    # -> 0.9511
held.depot_stock                     # {'pump': 4, 'valve': 2, 'controller': 4}
held.base_stock["north"]             # {'pump': 0, 'valve': 1, 'controller': 1}
owed = paired.spares_allocation(
    bases, pairs, target_availability=0.95, objective="backorders")
owed.spend                           # -> 278000.0
```

- **Holes that stand in for each other.** Up to 16 of a part's places
  in a system that the system can do without are taken together, their
  holes placed evenly among the base's places given its backorders;
  a part with more is refused (give its components as parts of their
  own). Taking each place on its own would understate a pair's chance of
  both being missing by about a seventh of it in the cases checked (here
  an availability of 0.9544 for the stock above, not 0.9511). Places the
  system needs are each taken on their own, as the textbook takes them,
  and different parts' holes are independent.
- **The front by availability** has the front by backorders' guarantee
  for one part (no stock at a point's spend or less is more available).
  With several parts each step is the best per dollar from the stock
  reached, which is not a proof for the whole stock; and the split of
  every part between the depot and the bases is chosen again at each
  point.
- **A base that is never up**, as it waits for two parts in every place it
  has, gains nothing from the spares of one of them. While a base is so, a
  step of several parts at once is looked for: the one that gains the most per
  dollar of those along the best way to bring such a base up. It is taken unless
  the steps of one part, which are listed as far as they cost less, gain more
  for the same money. With one base alone that starts so, whose systems need
  every part, every point is the best, as by `"log-availability"`. With several
  that is not promised (see the next point for how far off it was). It takes
  time: 11 s for ten bases and ten parts, one base so, and 5 s with none.
- **A budget between two points** of the front is spent: where the front's next
  step costs more than what is left, `spares_allocation(budget=...)` goes on with
  the best steps that do not, until none gains anything. `spares_front` gives
  the points that are the best for their money whatever the budget, so its last
  one within a budget may leave some of it, or all where its first step is a
  long one. With one part, `spares_allocation` buys the best there is at every
  budget. With several that is not promised. By availability, against every
  stock, on drawn fleets of two bases of one to five systems:
    - two parts with prices from 1 to 39, a base never up at the start: 2,249
      of 2,504 budgets bought the best there is, and the stock was 0.003 less
      available than that on average, and 0.21 at most;
    - the same with every base up at the start: 350 of 376, 0.0004 and 0.02;
    - two or three parts with prices from 1 to 3, a base never up at the start:
      370 of 400, 0.001 and 0.09.
- A part given by its `"demand_rate"` that is no component of the
  diagram is needed by every system. A part's `"nodes"` say where it
  sits; with a `"demand_rate"` too, that replaces the nodes' own rates.
- **A sub-system's parts** (a nested `RepairableRBD`'s) are named `(node,
  component)`, in a part's `"nodes"` or as its name, as `spares_demand` names
  them: `"nodes": ["p3", ("skid", "p1"), ("skid", "p2")]`. The values are those
  of the system drawn flat. A sub-system two levels down is `(node, (node,
  component))`.

### Emergency orders over echelons

With an `"emergency_time"` in a part's spec, a base that finds its shelf
empty is sent one from outside in that time, at the `"emergency_cost"`, in
place of its ordinary order (the failed part goes back in exchange). With
a `"depot_emergency_time"` too, the depot sends it by a faster way
whenever it has one. The fleet above, each part to be had in 24 hours:

```python
costs = {"pump": 5000.0, "valve": 1500.0, "controller": 4000.0}
flown = {name: {**part, "emergency_time": 24.0,
                "emergency_cost": costs[name]}
         for name, part in parts.items()}
front = system.spares_front(bases, flown, budget=600000.0)
front[0].availability                # -> 0.9774   with nothing held
8760 * front[0].supply_cost_rate     # -> 665760.0 a year, every failure an emergency
```

A system is never down for long, so the stock is there to save the
orders. With a quarter of a spare's price a year to hold it, the cheapest
of the front's points is

```python
def yearly(point):
    return 0.25 * point.spend + 8760 * point.supply_cost_rate

best = min(front, key=yearly)
best.spend                           # -> 387000.0
yearly(best)                         # -> 109107
best.met_from["south"]["pump"]["shelf"]   # -> 0.9903
8760 * best.emergency_rate["south"]["pump"]   # -> 0.3399 a year
```

- **An approximation**, of Özkan, van Houtum and Serin (2015): each base's
  shelf is an Erlang loss system, the depot a birth and death process,
  and the two are made to agree on how long an order waits at the depot.
  The result says so (`models`). It takes the depot's stock and a base's
  as independent, and a base is empty more often when the depot is.
- **How far off it is.** Against the paper's simulations of 64 cases of
  2 to 20 like bases, the share met from a base's shelf is off by 0.0067
  on average and 0.031 at most; the depot's share by 0.013 and 0.080 (it
  is overstated, most with two bases and one or two at the depot), and
  that from outside by 0.011 and 0.058.
- **The front** gives, for each count of a part, the split found by adding
  one spare at a time where it leaves the fewest waiting, for each stock
  at the depot. (Every one of 420 checked was the best of all splits.)

### Parts within parts

A pump is seldom repaired as a whole. A module in it is changed, the
module goes to be repaired, and what the pump waits for is a module, which
costs less to hold than a pump. A part's `"modules"` name the parts
inside it: each has its `"price"`, the `"share"` of the part's repairs
that change it (at most 1 over them all: the rest change none), and its
own `"base_repair_fraction"`, repair times and `"ship_time"`. The part's
own repair times are then the work alone, without the wait for a module.

The pumps above, opened: 60% of their repairs change a cartridge and 30%
a motor, both repaired at the depot.

```python
opened = {**parts["pump"], "base_repair_time": 12.0,
          "depot_repair_time": 120.0,
          "modules": {
              "cartridge": {"price": 2000.0, "share": 0.6,
                            "base_repair_fraction": 0.0,
                            "depot_repair_time": 500.0, "ship_time": 72.0},
              "motor": {"price": 4500.0, "share": 0.3,
                        "base_repair_fraction": 0.0,
                        "depot_repair_time": 700.0, "ship_time": 72.0}}}
held = system.spares_allocation(
    bases, {**parts, "pump": opened}, target_availability=0.95)
held.spend                               # -> 233500.0
held.availability                        # -> 0.9646
held.depot_stock["pump"]                 # -> 1
held.depot_stock["pump", "cartridge"]    # -> 5
held.depot_stock["pump", "motor"]        # -> 3
held.base_stock["north"]["pump"]         # -> 2
held.base_backorders["north"]["pump", "motor"]   # -> 0.0842   pumps waiting for one there
```

Each module is stocked as `(part, module)`. With whole pumps alone each
repair waits for its module's: 630 hours at the depot on average, and 587
at a base. The same target then takes

```python
whole = {**parts["pump"], "base_repair_time": 586.8,
         "depot_repair_time": 630.0}
system.spares_allocation(
    bases, {**parts, "pump": whole}, target_availability=0.95
).spend                                  # -> 282000.0
```

- **The pipelines** are those of [bases and a
  depot](#bases-and-a-depot), at two levels (Muckstadt's MOD-METRIC with
  `method="metric"`, Sherbrooke's VARI-METRIC by default). A module is a
  part of its own, whose demand is the repairs that need it, at the bases
  and in the depot's own shop. The repairs waiting for one there lengthen
  the pump's pipeline at that site, in its mean and its variance.
- **An approximation.** It is exact where no pump is held and modules
  only at the depot, the waits then being those of Poisson pipelines
  (Palm's theorem); elsewhere a pipeline is given a negative binomial of
  its mean and variance. Against simulations of 40 drawn fleets of two
  bases, with two modules, the default's backorders were 0.8% off on
  average and 4% too few at the most (7% with some stocks of the pumps
  above); METRIC's 4% on average and 30% too few at the most, as it takes
  no account of repairs that wait together.
- **The front.** The modules have a front of their own, the repairs kept
  from waiting per dollar. Each step takes the best stock of pumps with
  any point of it, and then moves modules between the sites for as long as
  that leaves fewer systems waiting. That is not a proof of the best stock:
  in 20 drawn fleets it was, at every one of 207 points, against every
  stock of the same spend or less.
- **What a module is not.** A repair changes one module at most, a module
  has none of its own, and a part with modules has no emergency orders
  (refused). A module thrown away when it fails is one whose repair time
  is that of having a new one delivered.

### Parts taken from systems already down

One system waits for a pump and another for a valve. Move the good valve
across and one is down instead of two. With `cannibalise=True` a base does
that whenever it helps, so that its holes are gathered into as few of its
systems as can be. `availability` is then what that gives, for a target
too, and `availability_in_place` what the same stock gives with each hole
left in the system it opened in:

```python
gathered = system.spares_allocation(
    bases, parts, target_availability=0.95, cannibalise=True)
gathered.spend                   # -> 218000.0
gathered.availability            # -> 0.9541
gathered.availability_in_place   # -> 0.9392
```

The 246,000 of stock that gives 0.9578 above gives 0.9655 so.

- **How it is worked out.** Of a base's `N` systems, `u` can be up when
  each part has the places for them: no more than `N Z − u K` of its `N Z`
  empty, `K` of the `Z` in a system being needed (both controllers; one
  of two pumps where either is enough). The parts are waited for
  independently, so that is the product of the parts' chances, and the
  number up on average the sum of it over `u = 1, ..., N`. Nothing is
  approximated but the pipelines, as before.
- **An upper bound.** Moving a part is taken to need no time and to break
  nothing, and to be done whenever it helps. A stock chosen for it does
  worse where it is not done, which is why both numbers are given.
- **The front** goes by the availability with the holes gathered, by
  default. In 38 drawn fleets of up to three parts, 115 of 116 points were
  the most available stock at their spend or less, against every stock,
  and the other was 0.0008 short.
- A system that can run on more of one part and fewer of another (one
  pump and two valves, or two pumps and one valve) is refused: how many
  of its systems a base can make up then depends on how it shares both.

### Spares sent from base to base

Bases near one another need not each hold a spare of their own. `pools`
lists the groups of bases that send each other spares, and a part's
`"transfer_time"` and `"transfer_cost"` say how long one takes and what it
costs to send. A base with none on its shelf is sent one by the next base
of its pool that has one, asked in turn from the one after it. With none on
any of their shelves, the next to come back to any of them goes to the
pool's system that has waited longest. The two bases above, eight hours
apart:

```python
alone = system.spares_allocation(bases, parts, target_availability=0.95)
sent = {name: {**part, "transfer_time": 8.0, "transfer_cost": 300.0}
        for name, part in parts.items()}
pools = [["north", "south"]]
shared = system.spares_allocation(
    bases, sent, pools=pools,
    depot_stock=alone.depot_stock, base_stock=alone.base_stock)
alone.availability                   # -> 0.9578
shared.availability                  # -> 0.9693   with the same stock
cheaper = system.spares_allocation(
    bases, sent, pools=pools, target_availability=0.95)
alone.spend                          # -> 246000.0
cheaper.spend                        # -> 218000.0
8760 * cheaper.supply_cost_rate      # -> 12843   a year, 43 spares sent
```

The stock costs 28,000 less, once, and sending the spares 12,843 every year:
worth it where a spare costs much to hold or little to send. `met_from` says
how each base's demands are met:

```python
south = shared.met_from["south"]["pump"]
south["shelf"]                       # -> 0.5087   from its own shelf
south["pool"]                        # -> 0.2692   from the north's
south["wait"]                        # -> 0.2221   the next to come back
```

With [emergency orders](#emergency-orders-over-echelons) too, a base sends
for one from outside when no shelf of its pool has one, and no system waits
for the next to come back. The cheapest of that front's points, 109,107 a
year above, is then

```python
both = {name: {**part, "transfer_time": 8.0, "transfer_cost": 300.0}
        for name, part in flown.items()}
best = min(system.spares_front(bases, both, budget=400000.0, pools=pools),
           key=yearly)
best.spend                           # -> 335000.0
yearly(best)                         # -> 92726
```

- **One shelf.** Whichever base's shelf serves a system, the failed part is
  repaired as its own base's and makes good that shelf. The pool then has
  on order what one shelf of all its stock would for all its demand, so how
  often none of them has one, and how many systems wait, are worked out as
  a single base's are, with nothing more approximated.
- **A base's own share of it is approximate** (the result's `models` says
  `"lateral supply"`). How often its own shelf has one is by Axsäter's
  approximation (1990) as Kranenburg adapted it (2006): each shelf an
  Erlang loss system, its demand its own base's and what the others ask of
  it. Which of the systems that wait are a base's follows from how soon its
  own parts come back on average, exactly where the times are exponential.
- **How far off it is.** The share sent from another base's shelf was off
  by 0.005 on average and 0.039 at most in 393 pools of two or three bases
  with no depot, against every state of each followed. Behind a depot,
  whose delays leave the bases short together, it was off by 0.010 on
  average and 0.061 at most in 80 pools of two to four bases, each
  simulated. In those, the number waiting in a pool was 2% off on average
  and 10% at most (METRIC's 15% and 63%), and at one base 3% and 17%, where
  it was above 0.05.
- **It is the fleet that gains.** A base that holds more than its share of
  a part is short of it more often in a pool than on its own. And what is
  gained falls with the time between the bases: a day apart, the 246,000 of
  stock gives 0.9658. A `"transfer_time"` as long as a base's own wait for
  a part, when the depot has one, is refused: nothing would be gained.
- **The front** adds one spare at a time to the base where it leaves the
  fewest waiting, for each stock at the depot, as with emergency orders.
  (Every one of 560 counts checked was the best of all splits.)
- **Another rule** (Lee's, 1987, and Axsäter's) sends a spare only at the
  moment a part fails: a system that finds none in the pool then waits for
  its own base's order. Here what comes back goes to whichever system has
  waited longest, which leaves fewer waiting and needs each base to know of
  the others' shortages.
- A part with modules is not sent between bases (refused).

### Where each part is repaired

A pump repaired at its base makes no trip to the depot and needs few spares
to cover it. But each base then needs the test bench, where one bench at the
depot does for them all. `repair_levels` weighs the two for each part, and
throwing it away, over a horizon (a repair-level analysis, or LORA). A part's
spec gives the time of each level it can be at and what one costs there:

| level | its time | its cost, each | the equipment it needs |
| --- | --- | --- | --- |
| at the base | `"base_repair_time"` | `"base_repair_cost"` | `"base_needs"` |
| at the depot | `"depot_repair_time"` | `"depot_repair_cost"`, and two trips | `"depot_needs"` |
| thrown away | `"lead_time"` of a new one | its `"price"`, `"discard_cost"`, and one trip | `"discard_needs"` |

`"ship_cost"` is one trip between a base and the depot. A level whose time is
left out is not weighed. The fleet above, a system down now costing 200 an
hour, over ten years:

```python
priced = RepairableRBD(
    list(zip(["s"] + names, names + ["t"])),
    {"pump": swap(2000.0), "valve": swap(5000.0),
     "c1": swap(8000.0), "c2": swap(8000.0)},
    downtime_cost_rate=200.0)
repaired = {
    "pump": {"price": 12000.0, "ship_time": 72.0, "ship_cost": 150.0,
             "base_repair_time": 48.0, "base_repair_cost": 900.0,
             "base_needs": ["bench"],
             "depot_repair_time": 600.0, "depot_repair_cost": 700.0,
             "depot_needs": ["bench"]},
    "valve": {"price": 600.0, "ship_time": 72.0, "ship_cost": 30.0,
              "base_repair_time": 24.0, "base_repair_cost": 250.0,
              "base_needs": ["bench"],
              "depot_repair_time": 400.0, "depot_repair_cost": 200.0,
              "depot_needs": ["bench"], "lead_time": 700.0},
    "controller": {"price": 25000.0, "nodes": ["c1", "c2"],
                   "ship_time": 120.0, "ship_cost": 60.0,
                   "base_repair_time": 72.0, "base_repair_cost": 1500.0,
                   "base_needs": ["tester"],
                   "depot_repair_time": 900.0, "depot_repair_cost": 1600.0,
                   "depot_needs": ["tester"]},
}
equipment = {"bench": {"price": 100000.0, "cost_rate": 0.5},
             "tester": {"price": 400000.0, "cost_rate": 1.0}}
found = priced.repair_levels(bases, repaired, 87600.0, equipment=equipment)
found.levels               # {'pump': 'base', 'valve': 'base', 'controller': 'depot'}
found.total_cost           # -> 2867800
found.base_equipment       # {'north': ['bench'], 'south': ['bench']}
found.depot_equipment      # ['tester']
found.stock.spend          # -> 424400.0
found.stock.availability   # -> 0.9999
```

`alternatives` is what the fleet would cost with a part at another level,
the others then at their best:

```python
found.alternatives["controller"]["base"]    # -> 3010536
found.alternatives["valve"]["discard"]      # -> 3006529
found.part_costs["controller"]["spares"]    # -> 350000.0
```

The parts are weighed together because they share the equipment. On its own a
valve is not worth a bench, and is thrown away. Beside the pumps, whose
benches are at the bases already, it is repaired there:

```python
alone = priced.repair_levels(
    bases, {"valve": repaired["valve"]}, 87600.0, equipment=equipment)
alone.levels                                # {'valve': 'discard'}
alone.alternatives["valve"]["discard"]      # -> 229433
alone.alternatives["valve"]["base"]         # -> 378304
```

A part's `"modules"` are weighed with it, each at a level of its own. If nine
in ten of the controller's repairs change a board, which takes no tester, and
the board is what the tester is for, then the controllers are repaired at the
bases and the boards sent to the depot:

```python
repaired["controller"] = {
    **repaired["controller"],
    "base_repair_time": 24.0, "base_repair_cost": 200.0, "base_needs": [],
    "depot_repair_time": 240.0, "depot_repair_cost": 300.0, "depot_needs": [],
    "modules": {"board": {
        "price": 8000.0, "share": 0.9, "ship_time": 120.0, "ship_cost": 40.0,
        "base_repair_time": 72.0, "base_repair_cost": 1300.0,
        "base_needs": ["tester"],
        "depot_repair_time": 900.0, "depot_repair_cost": 1300.0,
        "depot_needs": ["tester"], "lead_time": 2000.0}}}
opened = priced.repair_levels(bases, repaired, 87600.0, equipment=equipment)
opened.levels["controller"]                 # 'base'
opened.levels["controller", "board"]        # 'depot'
opened.total_cost                           # -> 2557240
```

- **What a level costs** is its equipment, bought once for each site the work
  is done at, whatever number of parts it is for; the work, the trips and the
  new parts of every failure; the spares; and the systems that wait. A spare
  is held while it saves more waiting than it costs, so a part away for
  longer has more. The equipment and the spares are bought at the start, and
  the rest is a steady rate over the horizon (at its present value with a
  `discount_rate`).
- **The levels are the cheapest there are,** given what each costs: a search
  of what equipment to buy (branch and bound) that ends only once no other
  choice can cost less.
- **The spares** come from the backorders of [bases and a
  depot](#bases-and-a-depot), an approximation. By those they are the stock
  that costs the least with the waiting it leaves, a part's modules weighed
  with it: that search too ends only once no other stock can cost less.
- **The price of waiting** is the diagram's `downtime_cost_rate` and the
  component's own `"downtime_cost"`. A system that waits for two parts is
  charged for each, so this is for a fleet that is seldom down. For a target
  availability, raise the price until `stock.availability` meets it. With no
  price no spares are held, and the levels are weighed on the rest.
- **What is taken as given.** One level for the whole fleet; every repair
  succeeds; one of each piece of equipment is enough for a site. With a
  `"base_repair_fraction"` below 1, the parts a base cannot repair go on to
  the depot. A module is handled where its part is repaired or beyond, and
  goes with a part thrown away. Emergency orders and spares sent between
  bases are refused: give the level found to `spares_front`.
- **How long it takes.** A part with modules is weighed at every way its level
  and theirs go together (6 with one module, 14 with two, 36 with three),
  each with its own stock: a second or two with one module at up to five
  bases, several seconds with two modules at two bases, and a minute or more
  with three, or with two in a fleet whose parts fail ten times as often.
  Leaving out a level that is out of the question saves the most.

## Block replacement and proof tests

Two kinds of component replace on a calendar, and are counted their own way
(#147):

- **Block replacement** renews the unit at every multiple of its
  interval, whatever its age, unless it is down then (being repaired or
  replaced), when that replacement is skipped. Replacing the pumps every
  1,000 hours of the calendar, in about 4 hours, uses more pumps than
  replacing each at 1,000 hours of its age, since young pumps are replaced
  too:

  ```python
  blocked = dict(pump, preventive={"interval": 1000.0, "policy": "block",
                                   "duration": surv.Exponential.from_params([1 / 4.0])})
  calendar = RepairableRBD(edges, {"pump": blocked, "seal": seal})
  calendar.spares_demand(8760.0, fleet=20, nodes=["pump"])["pump"].mean   # -> 187.32
  ```

- **Hidden failures found by proof tests**, tested and repaired in no time,
  use a spare at each test that finds a failure. A valve that wears out
  (MTTF about 15 years), tested yearly, in a fleet of 50 over 20 years, and
  its stock for a lead time of 26 weeks:

  ```python
  valve = {"reliability": surv.Weibull.from_params([150_000.0, 2.5]),
           "repairability": "instant",
           "inspection": {"interval": 8760.0}}
  valves = RepairableRBD([("s", "v"), ("v", "t")], {"v": valve})
  used = valves.spares_demand(20 * 8760.0, fleet=50)["v"]
  used.mean         # -> 41.21
  used.stock(0.95)  # -> 48
  valves.spares_stock(26 * 7 * 24.0, fill_rate=0.95, fleet=50)["v"].stock   # -> 5
  ```

### A fleet's stock on the same dates

The stock of such components is worked out too (#160), with the whole fleet
on one calendar: its pumps are swapped, and its valves tested, on the same
dates. Pumps swapped in no time every 1,000 hours of the calendar need far
more on the shelf than the 46 for pumps swapped at 1,000 hours of their age:

```python
swapped = dict(pump, repairability="instant",
               preventive={"interval": 1000.0, "policy": "block"})
shelf = RepairableRBD(edges, {"pump": swapped, "seal": seal})
stock = shelf.spares_stock(2016.0, fill_rate=0.95, fleet=20, nodes=["pump"])["pump"]
stock.stock               # -> 67
stock.fill_rate           # -> 0.9647
stock.fill_rate_for(52)   # -> 0.3653
```

All 20 ask for a pump at once. The first finds the 40 on order that were
swapped on the two dates in the 12 weeks before, and those that failed since;
the last finds the 19 before it too.

These values are an approximation of another kind (`stock.method`, and a
warning says so): what each demand finds is worked out date by date, but a pump
that waits for its spare is taken to go on asking for more. So they err on the
side of holding more: by little at a target like this one (the shelf simulated
meets 0.966 with 67) and by more where stock-outs are common (0.386 with 52).

Swapping the pumps in turn, each on dates of its own, spreads the demand. What
one pump has on order then adds up as for any units, at a random time and as
its own demand finds it (any target will do to ask for them):

```python
import functools
import numpy as np

alone = shelf.spares_stock(2016.0, fill_rate=0.999, nodes=["pump"])["pump"]
found = functools.reduce(np.convolve, [alone.on_order] * 19, alone.on_order_at_demand)
int(np.argmax(np.cumsum(found) >= 0.95)) + 1   # -> 52
```

When repairs or block replacements take time, a pump down at a block time is
not swapped there, and one still being repaired or swapped carries over into
the next interval, which then need not start with a new pump. The `calendar`
pumps above, repaired in about 8 hours and swapped in about 4:

```python
stock = calendar.spares_stock(2016.0, fill_rate=0.95, fleet=20, nodes=["pump"])["pump"]
stock.stock       # -> 67
stock.fill_rate   # -> 0.9699
```

Their time out of service lowers their demand a little (1.160 replacements
every 1,000 hours, against 1.165), and the same stock fills more of it.

- **Components that share a part** and one interval are on the same dates too,
  and are counted so. Two on block schedules of different intervals are
  refused, as their block times keep step with each other; two tested on
  different dates are taken as independent.
- **A unit dead on arrival** fails as it is put in, so with repairs and block
  replacements in no time its replacements come several at one instant, each a
  demand (#322).
- **A tested component's** spares are counted whatever its tests and repairs
  take, and whether or not its tests can miss a failure: the replacements still
  fall on the tests that find failures (#159).

## How it is computed

A component is replaced at each failure and each preventive replacement, then
repaired or maintained, and starts again as new: its replacements are a renewal
process. Where its repairs and replacements take no time, they are the
replacements of a [single part](maintenance.md) in a window, and
`spares_demand` counts them as that does (in closed form at a constant failure
rate). Otherwise its new units are followed one after another, each put in a
whole cycle after the one before (an up time, the shorter of its life and its
replacement age, then a repair or maintenance time). Just `n` replacements fall
within the horizon if the unit put in after the `n`-th is up to its end, or if
the one before is replaced within it and is not back by then. Nothing is taken
from 1 on the way, so a small chance is as close as a large one. The count is
over `[0, horizon)`, as the simulation counts: a replacement at the horizon
itself falls after it, so that horizons one after another add up.

`spares_stock` counts the same way in a lead time in the long run. A random
time finds a unit with what is left of an up time, or of a repair or
maintenance. The stock-out probability is that of `S` or more replacements in
a lead time from a random time; the fill rate, that of fewer than `S` in the
lead time before a replacement. Both methods report `numerical` in
[`analysis_routes`](saving.md#what-is-exact-and-what-is-simulated).

The cycles are followed on a grid of time with the replacement age (or the
block times) on it. A replacement at the age, and a unit put in at once, are
kept on its points in full. Nothing else is rounded to it: a life, or a repair
far shorter than a step, moves what follows it on by the steps either side of
it, in the shares that keep its mean. The error falls as the square of the
step, so a grid of half the step and a third of what changed on it takes most
of the error away; the step is halved until no chance moves by more than a few
parts in ten thousand (see [Accuracy](../accuracy.md)). Swaps of minutes counted
over years can ask for more steps than it takes: it then warns, naming the
component.

Under block replacement, a new unit's next replacement is at its failure,
if that comes before the next block time, and at the block time otherwise.
So each replacement's time follows from the one before, block interval by
block interval, on a grid with the block times on it. A repair or
replacement still going on at a block time carries the next unit's start
past it, as in the simulation. A horizon on a block time is read just
before it, where the replacements' distributions start afresh.

With proof tests, every replacement falls on a test, and the count is that
of a discrete renewal process on the tests. Tested and repaired in no time,
it is exact, with no grid: a unit renewed at a test is renewed again `k`
tests later with probability `R((k − 1)τ) − R(kτ)`. With tests or repairs
that take time, the chances of each cycle's length in tests come from the
cycle followed test by test on a grid (see [tests and repairs that take
time](system-maintenance.md#tests-and-repairs-that-take-time)). With tests
that can miss a failure, but a full test every so often that finds every one, a
cycle's length depends on where the test that starts it falls between the full
tests: the replacements are a Markov renewal process over those places, counted
the same way, each test's place known from the first's.

In a lead time in the long run, units on the same dates are taken together.
Between the dates each goes its own way: in a window of time that opens at a
given place in the interval they are independent, so what the fleet uses in it
is what one unit does, added up. A random time's lead time is such a window,
its place anywhere in the interval. The demands come of the same windows. Move
the end of one on over some demands, however many: one of them finds just `k`
on order if no more than `k` were used up to where it was and more than `k` up
to where it is, and none does otherwise. So how many demands find `k` is a
difference of two chances, and no demand of a date is taken as if it came
alone.

What one unit uses in a window depends on its place in the interval alone. For
a tested unit it is the replacements at so many tests one after another, the
first of which ends the cycle then in progress. For a block-replaced one it is
counted on a grid of the interval. With its work in no time, each interval
starts with a new unit, so the window is cut at its dates, each piece counted
on its own. With work that takes time, intervals are followed one after another
until each is as the one before, which gives where a unit is at any place, and
its replacements are followed from there. The `calendar` pumps' stock takes a
few seconds, the `shelf` pumps' a fraction of one.

A unit that its maintenance [restores only
partly](system-maintenance.md#planned-maintenance-that-restores-partly), by
age, takes a spare at each failure and at each task that replaces it. Both the
demand and the stock are worked out where its tasks take no time or a fixed
one.

A [Markov component](repairable.md#markov-components)'s replacements are its
chain's moves from a working state to a failed one. The chance of each number
of them is followed along the chain, beside the state it is in, over a span
twice as long at each step, with no grid: from its start for
the demand, from its long-run distribution for a random time, and from the
states that a failure leaves it in for a demand. Its rates take in any wait
for a part, so it draws on no simulated shelf: write the wait as a state.

Some components' replacements are not counted this way, and the counts
refuse, with the reason:

- a component with **hidden failures** whose tests can last as long as
  their interval;
- a **standby group**, whose units' failures depend on each other;
- a component that its maintenance **restores only partly** in a time that
  varies, or by any policy but `"age"`;
- any component while **repair crews** can keep components waiting.

`spares_demand(method="simulate")` counts their spares in simulations of
the whole system instead: `mc_samples` of them (by default 10,000), seeded
with `seed`. A duty pump with a cold standby that does not age while it
waits uses about as many pumps as a single pump, a few more as the standby
takes over at once:

```python
paired = RepairableRBD(edges, {"pump": dict(pump, standby={"units": 2}), "seal": seal})
used = paired.spares_demand(8760.0, fleet=20, method="simulate", seed=1)
used["pump"].mean      # -> 90.80   simulated
```

The long-run stock of these components is refused too. Their stock over a
horizon from new is simulated: `spares_stock(method="simulate", horizon=...)`
takes a standby group, and a diagram with repair crews (see [how many to hold
to be sure](#how-many-to-hold-to-be-sure)).
