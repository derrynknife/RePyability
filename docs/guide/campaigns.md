# Campaigns

Three aircraft ferry to a remote site, fly a sortie a day there for two
months with the spares they brought, and ferry home. Each flight is a
[phased mission](phased-missions.md); a campaign is what happens to the
aircraft, and to the kit, over all of them. The hierarchy is **phase,
mission, leg, campaign**:

- a **phase** and a **mission** are `PhasedMission`'s;
- a **leg** is one way of operating: a mission flown a number of times,
  or a diagram operated for a period at a duty;
- a **campaign** is the legs in order, for one or more **members**
  (systems of one design), from each member's state. The state at the
  end of one leg is the state the next starts from: each component's age
  and whether it has failed, and the stock of spare parts.

The same structure is a plant that runs a high-duty season and then a
low-duty one.

## Legs and a campaign

```python
import surpyval as surv
from repyability import Campaign, Leg, NodeState, NonRepairableRBD, PhasedMission

engine = surv.Weibull.from_params([2000.0, 1.5])
generator = surv.Exponential.from_params([1 / 600.0])
nav = surv.Exponential.from_params([1 / 2500.0])
models = {"e1": engine, "e2": engine, "g1": generator, "g2": generator,
          "nav": nav}

def diagram(edges):
    used = {n for edge in edges for n in edge} - {"s", "t"}
    return NonRepairableRBD(edges, {n: models[n] for n in used})

# Both engines and a generator; an engine, a generator and the nav unit.
both = diagram([("s", "e1"), ("e1", "e2"), ("e2", "g1"), ("e2", "g2"),
                ("g1", "t"), ("g2", "t")])
either = diagram([("s", "e1"), ("s", "e2"), ("e1", "g1"), ("e1", "g2"),
                  ("e2", "g1"), ("e2", "g2"), ("g1", "nav"), ("g2", "nav"),
                  ("nav", "t")])
ferry = PhasedMission([("take-off", 0.2, both), ("cruise", 5.5, either),
                       ("landing", 0.3, both)])
sortie = PhasedMission([("take-off", 0.2, both), ("task", 2.0, either),
                        ("recovery", 0.8, both)])

legs = [
    Leg("ferry out", ferry, count=3, spares=False),
    Leg("deployed", sortie, count=60, every=24.0),
    Leg("ferry home", ferry, count=3, spares=False),
]
legs[1].operating_time    # -> 180.0   flying hours
legs[1].elapsed           # -> 1440.0  sixty days
```

A leg takes a mission with `count` (and `every`, the time from one
mission's start to the next's, which only sets how long the leg takes: a
component does not age between missions), or a diagram with a `duration`
and a `duty`, the share of the period it operates for:

```python
season = Leg("low season", either, duration=2000.0, duty=0.25)
season.operating_time     # -> 500.0
```

A campaign gives each member its components' states, an age or a
`NodeState(age=, alive=)`, a component left out being new; the stock, by
part; and which components are one part:

```python
campaign = Campaign(
    legs,
    members={
        "A": {"e1": 300.0, "e2": 300.0, "g1": 100.0, "g2": 400.0, "nav": 500.0},
        "B": {"e1": 1200.0, "e2": 50.0, "nav": 2000.0},
        "C": {"g1": 800.0, "g2": 800.0},
    },
    stock={"engine": 1, "generator": 2},
    parts={"e1": "engine", "e2": "engine", "g1": "generator", "g2": "generator"},
)
campaign.stock            # -> {'engine': 1, 'generator': 2, 'nav': 0}
```

## The rules

- **Nothing feeds back.** Every mission of every leg is flown by every
  member, whatever has failed: a mission that fails is not completed,
  and the flying goes on. A component's clock runs through every mission
  (as it runs through every phase of a mission), so a leg of `count`
  missions of `T` hours ages each unit fitted `count * T` hours. That
  is every component of the campaign: one that a leg's diagrams do not
  use still ages through that leg, can fail in it and is swapped in it.
- **A failed component stays failed** from one mission to the next and
  from one leg to the next, until it is swapped.
- **A leg that draws on the stock** (`spares=True`, the default) swaps
  failed components for new ones, each taking one of its part, before
  its first mission and after each of its missions (a period: at its
  start and its end). A swap takes no time. Where the stock runs short,
  the members are served in the order given, and a member's components
  in the legs' order. A leg with `spares=False` swaps nothing: here the
  kit is at the remote site, not on the ferry flights.

## The state handed from leg to leg

`hand_off` gives the state at a leg's end from the state at its start
and what failed in it: for each member and component, the operating time
into the leg at which it failed.

```python
arrived = campaign.hand_off("ferry out", failed={"B": {"e1": 7.5}})
arrived.members["B"]["e1"]    # -> NodeState(age=1207.5, alive=False)
arrived.members["B"]["e2"]    # -> NodeState(age=68.0)
arrived.operated, arrived.elapsed    # -> (18.0, 18.0)
```

The ferry out draws on no stock, so B arrives with its engine failed. The
deployed leg swaps it before the first sortie. A generator of A's then
fails 4 hours in, during the second sortie, and is swapped after it; the
unit fitted fails 100 hours on and is swapped too:

```python
left = campaign.hand_off(
    "deployed", failed={"A": {"g1": [4.0, 106.0]}}, state=arrived
)
left.members["B"]["e1"]       # -> NodeState(age=180.0)
left.members["A"]["g1"]       # -> NodeState(age=72.0)
left.stock                    # -> {'engine': 0, 'generator': 0, 'nav': 0}
left.elapsed                  # -> 1458.0
```

A state is plain data (`to_dict()`), and its members and stock are in
the shape a campaign takes them, so the legs still to come are a campaign
from it:

```python
home = Campaign(legs[2:], left.members, stock=left.stock, parts=campaign.parts)
```

`hand_off` refuses a failure that could not have happened: of a component
already failed, with no part in stock (or no swap since) to fit a new
unit.

## Not modelled yet

Repairs and turnarounds that take time, resupply, stock at several
places, a campaign that stops at a failed mission, k of the members
needed, and clocks other than operating time (landings, starts). A leg's
mission is one built from a diagram for each phase: one with blocks on
standby or guaranteed, repairs during its phases or common-cause groups
is refused, as is a component that fails on demand.
