# Components that depend on others

A pump needs its power supply, and a sensor its network switch. When the
supply goes, everything on it goes, however redundant the diagram looks.
A [`FunctionalDependency`][repyability.FunctionalDependency] says so once,
wherever the components are drawn, and says what the loss does to them.

Or a loss leaves the others running, but harder: one pump of two carries
the whole flow, and wears out sooner. That is a
[`Cascade`](#when-a-failure-loads-the-others).

| Use | When |
|---|---|
| A `FunctionalDependency` | Some components are of no use without another: a supply, a network, cooling, a controller |
| A [`Cascade`](#when-a-failure-loads-the-others) | Some components wear faster while another is down: they take over its load, or run hot without it |
| A [load-sharing group](repairable.md#load-sharing-groups), or a [`LoadSharingModel`](redundancy-models.md#load-sharing) where nothing is repaired | The components are alike and share one load equally, and you have their life against load |
| A [repeated component](building.md#one-component-in-several-places) | You would rather draw the supply yourself, in each place it is needed. In a `NonRepairableRBD` the two are the same |
| A [common-cause group](common-cause.md) | Something fails several components *at once* and is then over (a surge, a maintenance error): each is repaired on its own, and nothing is left to wait for |

## Two pumps, two boards

Either of two pumps is enough. Each is fed by a board of its own, which is
not drawn: it is given a model, and named as the pump's trigger.

```python
from surpyval import FixedEventProbability
from repyability import FunctionalDependency, NonRepairableRBD

pumps = [("in", "pump A"), ("in", "pump B"), ("pump A", "out"), ("pump B", "out")]
pump, board = FixedEventProbability.from_params(0.1), FixedEventProbability.from_params(0.05)

apart = NonRepairableRBD(
    pumps,
    {"pump A": pump, "pump B": pump, "board A": board, "board B": board},
    dependencies=[
        FunctionalDependency("board A", ["pump A"]),
        FunctionalDependency("board B", ["pump B"]),
    ],
)
together = NonRepairableRBD(
    pumps,
    {"pump A": pump, "pump B": pump, "board": board},
    dependencies=[FunctionalDependency("board", ["pump A", "pump B"])],
)
NonRepairableRBD(pumps, {"pump A": pump, "pump B": pump}).ff()   # -> 0.01   no boards
apart.ff()      # -> 0.021025   (1 - 0.95 × 0.9)²
together.ff()   # -> 0.0595     1 - 0.95 × (1 - 0.1²): the one board is most of it
together.get_min_cut_sets()   # {frozenset({'board'}), frozenset({'pump A', 'pump B'})}
```

What a component needs is in series with it, in each place the component is
drawn, and one supply that feeds several fails once for all of them. The
results are as exact as if you had drawn it so, and name only the
components you gave. A supply may need another in turn (a board its
transformer, a pump two or three things), and several supplies may do for
each other: `k` is how many of the triggers are needed.

```python
either = NonRepairableRBD(
    pumps,
    {"pump A": pump, "pump B": pump, "board A": board, "board B": board},
    dependencies=[
        FunctionalDependency(["board A", "board B"], ["pump A", "pump B"], k=1)
    ],
)
either.ff()   # -> 0.012475   both pumps, or both boards: 1 - (1 - 0.1²)(1 - 0.05²)
```

That is the whole story where nothing is repaired: once lost, a supply
stays lost, and what its loads would have done without it does not matter.

## What the loss does

Where things are repaired it does matter, and you say it with `effect`:

| `effect` | While the trigger is out, a dependent | When the trigger is back |
|---|---|---|
| `"stops"` (the default) | stands still: it does not age or fail. A repair under way goes on, and once repaired it waits, as new | it runs on, at the age it had |
| `"fails"` | the same, but one that is running when the trigger fails **fails with it**, and needs a repair of its own | it runs once it has been repaired too |
| `"runs"` | ages, fails and is repaired as if the trigger were there | nothing: it was running all along |

A pump fails every 1,000 h on average and takes 50 h to repair; the board
it is on fails every 4,000 h and takes 20 h.

```python
import surpyval as surv
from repyability import RepairableRBD

E = surv.Exponential.from_params
units = {
    "pump": {"reliability": E([1 / 1000]), "repairability": E([1 / 50])},
    "board": {"reliability": E([1 / 4000]), "repairability": E([1 / 20])},
}

def station(effect):
    return RepairableRBD(
        [("in", "pump"), ("pump", "out")],
        units,
        dependencies=[FunctionalDependency("board", ["pump"], effect)],
    )

station("runs").mean_availability()    # -> 0.947643   (1000 / 1050) × (4000 / 4020)
station("stops").mean_availability()   # -> 0.947803
station("fails").mean_availability()   # -> 0.939839
```

And how often the pump itself has to be repaired, in a year of 8,760 h:

```python
8760 * station("runs").node_action_rates()["pump"].corrective    # -> 8.343
8760 * station("stops").node_action_rates()["pump"].corrective   # -> 8.303
8760 * station("fails").node_action_rates()["pump"].corrective   # -> 10.291
```

The pump that stops fails a little less often, as it runs a little less.
The one that fails with its board has the board's 2.2 failures a year to be
repaired from as well, and the station is down for the longer of the two
repairs.

The rules, in full:

- A component is **out** while it is down itself (failed, under repair, or
  off line for planned work), or while something it needs is out. That goes
  through others: what needs the pump is out with the board too.
- `"fails"` is for a trigger that fails. Planned work on it stops the
  dependents and fails none of them, and so does a trigger that is down
  when the simulation or the window starts.
- A dependent that stood still already (for another trigger) is not failed.
- At one instant, failures come first. If the pump's own failure is due just
  as its board goes, the pump fails.
- A component's own numbers are of its own state. While a pump is out for
  its board alone it is not *down*: its `node_availability`, its failures
  and its downtime costs do not count that time, which is the board's.
- Two components can need each other. When one is down both are out, and
  both are back with its repair.

## A line that stops as one

In many lines every machine stops as soon as one does: nothing ages while
the line stands. That is each machine stopping for want of any of the
others. Only one can then be down at a time, and Barlow and Proschan's
formula for the series in *suspended animation* has its availability,
whatever the lives and repairs are:

```python
import math

lives = {"feeder": (1000, 30), "press": (900, 30), "oven": (800, 25)}   # MTTF, MTTR in h
names = list(lives)
line = RepairableRBD(
    list(zip(["in"] + names, names + ["out"])),
    {
        name: {"reliability": E([1 / mttf]), "repairability": E([1 / mttr])}
        for name, (mttf, mttr) in lives.items()
    },
    dependencies=[
        FunctionalDependency([other for other in names if other != name], [name])
        for name in names
    ],
)
line.mean_availability()   # -> 0.913590
1 / (1 + sum(mttr / mttf for mttf, mttr in lives.values()))           # -> 0.913590
math.prod(mttf / (mttf + mttr) for mttf, mttr in lives.values())      # -> 0.911084
```

(R. E. Barlow and F. Proschan, *Availability theory for multicomponent
systems*, in Multivariate Analysis III, 1973.) The last number is for
machines that run on while another is down: each is up its own share of the
time, and the line for the product of the three. It loses more, as they
wear on for nothing.

## When a failure loads the others

Either of two pumps is enough. Each fails every 1,000 h on average and takes
50 h to repair, while the two share the flow. When one is down the other
carries all of it, and wears three times as fast.

A [`Cascade`][repyability.Cascade] says whose loss is felt, by which
components, and how many times as fast their lives run meanwhile:

```python
from repyability import Cascade

pair = [("in", "A"), ("in", "B"), ("A", "out"), ("B", "out")]
apart = RepairableRBD(pair, {"A": units["pump"], "B": units["pump"]})
loaded = RepairableRBD(
    pair,
    {"A": units["pump"], "B": units["pump"]},
    dependencies=[Cascade("A", ["B"], 3), Cascade("B", ["A"], 3)],
)

8760 * (1 - apart.mean_availability())     # -> 19.86   hours a year with neither pump
8760 * (1 - loaded.mean_availability())    # -> 59.32
8760 * apart.system_failure_frequency()    # -> 0.795   times a year
8760 * loaded.system_failure_frequency()   # -> 2.373
apart.mean_time_to_first_failure()         # -> 11500   hours, from new
loaded.mean_time_to_first_failure()        # -> 4166.7
```

By hand, against the time with both pumps up: one of them is down 2 / 20 =
0.1 of it, and both 0.1 × 0.003 / 0.04 = 0.0075. So neither runs for 0.0075
/ 1.1075 = 0.68% of the time. The pair taken as independent looks three times
as good as it is.

What wears the faster may be a component the system needs, and what it wears
faster without one that is in no diagram. A drive fails every 2,000 h and
takes 40 h to repair; without its cooling fan, which fails every 5,000 h and
takes 100 h, it wears five times as fast:

```python
drive = RepairableRBD(
    [("in", "drive"), ("drive", "out")],
    {
        "drive": {"reliability": E([1 / 2000]), "repairability": E([1 / 40])},
        "fan": {"reliability": E([1 / 5000]), "repairability": E([1 / 100])},
    },
    dependencies=[Cascade("fan", ["drive"], 5)],
)
drive.mean_availability()            # -> 0.978965   (0.980392 with a fan that never fails)
drive.mean_time_to_first_failure()   # -> 1881.5     (2000)
```

The rules:

- The trigger is out as [above](#what-the-loss-does): while it is down for
  whatever reason, or something it needs is out.
- An hour meanwhile uses up `factor` hours of the dependent's life. What is
  used stays used: when the trigger is back, the life runs on at its own
  speed from the age it has come to.
- The factor is on the speed of the life, which is what tests at a higher
  load or temperature give (an accelerated-life model's). It is not on the
  failure rate at an age. For an exponential life the two are the same. A
  Weibull life of shape `β` that runs `factor` times as fast from new has
  `factor ** β` times the failure rate.
- Repairs take as long as ever, and nobody is put out: the dependents work on.
- Several cascades on one component multiply. A factor under 1 slows a
  life, as for a pump with less to do.
- With several triggers, `k` is how many are needed, as above. So a load
  may rise with each loss: of three pumps, `Cascade(["B", "C"], ["A"], 1.5,
  k=2)` counts while at least one other is out, and `Cascade(["B", "C"],
  ["A"], 2, k=1)` on top of it while both are, when `A` wears 1.5 × 2 = 3 times
  as fast.

The factors are [levers](greeks.md): `parameter_sensitivity()` says how much
each matters, by its place among the dependencies.

```python
drive.parameter_sensitivity()[None]["dependencies.0.factor"]   # -> -0.000338
```

**Which one to use.** A component that is of no use without another, but
wears as ever, is a `FunctionalDependency` with `effect="runs"`; one that
works on but wears faster takes a `Cascade`; and one that both stops working
and wears faster takes both. Alike units that share one load equally are
better given as a load-sharing group: it takes the load itself, and a life
fitted against load, and counts its units instead of telling them apart, so
it can have many. The two agree where both apply: a pair is two cascades,
whose factor is the speed of the life at the whole load over that at half.

**Where nothing is repaired.** A `NonRepairableRBD` takes no cascade: its
results are those of components that fail apart. Alike units go in a
`LoadSharingModel`. For others, ask a `RepairableRBD` for its first failure,
with repairs far longer than the mission. Two units, for example, carry a
quarter and three quarters of a load, and each carries all of it once it is
alone. Their lives are as long as they would be under the whole load, over
the share they carry:

```python
weibull, never = surv.Weibull.from_params, E([1e-12])
shares = RepairableRBD(
    pair,
    {
        "A": {"reliability": weibull([1000 / 0.25, 1.5]), "repairability": never},
        "B": {"reliability": weibull([2000 / 0.75, 2.0]), "repairability": never},
    },
    dependencies=[
        Cascade("B", ["A"], 1 / 0.25),
        Cascade("A", ["B"], 1 / 0.75),
    ],
)
shares.first_failure_sf(1500)   # -> 0.8569
```

(ReliaSoft, *System Analysis Reference*, "Time-Dependent System Reliability
(Analytical)", Load Sharing, prints the same 0.8569.)

## What is exact, and what is simulated

| | `"runs"` | `"stops"`, `"fails"` and a `Cascade` |
|---|---|---|
| `NonRepairableRBD` | exact | exact (the same as `"runs"`: nothing comes back); it takes no `Cascade` |
| `RepairableRBD`, exponential lives, exponential or instant repairs | exact | exact, with or without limited repair crews |
| `RepairableRBD`, other lives or repairs | as exact as without it | numerical, with or without limited repair crews, for a few components ([how many](repairable.md#how-many-components-that-wear)) |
| The trigger is maintained, tested, a standby group, a nested diagram, in a common-cause group, ... | as exact as without it | simulated |

"Exact" here is without simulating: the long run, its costs and its importances
exactly; and numerically, to the [accuracy standard](../accuracy.md), the
values over time from new or from a state, the first failure, net present
values and sensitivities. A component that stops, fails or wears faster with
the loss of others is not independent of them, so the whole set (it, all it
depends on, and whatever else is tied to those) is solved as one Markov chain,
and put together with the rest of the diagram as a common-cause group is. A set
can have some 13 components in the long run (15,000 states) and 11 over time
(4,096 states at most, and fewer where some rates are far faster than others).
Where lives or repairs are not exponential, how far each has gone is followed
too, so a set can have fewer: four or five components, or more that are
alike. Beyond that, simulate. `analysis_routes()` says which way each result of
your diagram is worked out.

```python
repairs = surv.LogNormal.from_params([3.5, 0.8])
wearing = RepairableRBD(
    [("in", "pump"), ("pump", "out")],
    {
        "pump": {"reliability": surv.Weibull.from_params([1100, 2]), "repairability": repairs},
        "board": units["board"],
    },
    dependencies=[FunctionalDependency("board", ["pump"], "fails")],
)
wearing.analysis_routes()["mean_availability"].route   # 'numerical'
wearing.mean_availability()                            # -> 0.947369
wearing.point_availability([500, 1000])                # -> array([0.95949, 0.94734])
```

Simulations follow the same rules, for any number of components of any lives
and repairs, in the Python loop (the compiled engine hands such a diagram
over).

A component that stops, fails or wears faster with the loss of others is a
plain unit: a life and a repair of its own, and no more. One with scheduled
maintenance, tests, imperfect repair, a standby group or a nested diagram in
its place, or in a common-cause group, is refused, as the rules do not say
what those do meanwhile; give it `effect="runs"`, or leave it out of the
cascade. What it depends on may be any of these.

Beside such dependents:

- **Limited [repair crews](repairable.md#repair-crews)** are in the same
  chain, one queue for every component, and so are crews that take a while
  to come (`crew_delay`). Crews that work shifts are simulated.
- **A common-cause group** that strikes what they depend on is in the chain
  with limited crews, and simulated with a crew for every job.
- **A [shutdown](system-maintenance.md#shutdowns)** is simulated. The blocks
  it does not work on keep ageing (`idle_ageing`, as by default), but for
  one whose supply is off line too: that one stands still.
- **Copies and spares.** `allocate_redundancy` adds copies of the
  components that are in no dependency, around those that are.
  `spares_demand` and `spares_stock` count the spares of one that does by
  simulation (`method="simulate"`).

## Capacities, missions and fault trees

- What others need has no [capacity](capacity.md): it carries nothing. Where
  it is drawn too and carries some of the flow, put its capacity on a
  junction after it. The pumps of a cascade may have capacities.
- In a [phased mission](phased-missions.md) a phase that does not need a
  block does not need what the block needs. Blocks age through a mission
  whatever they have lost, so a mission that repairs a supply takes its
  dependents as `"runs"`, and refuses the others.
- A [fault tree](fault-trees.md#dynamic-gates)'s functional dependency gate,
  `("fdep", trigger, dependents)`, is `effect="runs"`, over repaired events
  too: the dependents are back with the trigger, having aged as if it had
  been there.
