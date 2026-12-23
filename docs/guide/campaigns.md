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
low-duty one. Where one mission falls due again and again, and is flown by
whichever member is ready, with spares on order and work on the ground that
takes time, take a [programme](programmes.md#a-campaign-or-a-programme).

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
- **A new unit may be dead on arrival**, where its life gives a chance of
  it (surpyval's `f0`). It has failed as it is fitted, which counts as a
  failure in that leg (for one the campaign starts with, in the first), and
  gives way at the next swap or repair. A unit given an age has run, and
  works.

## The state handed from leg to leg

`hand_off` gives the state at a leg's end from the state at its start
and what failed in it: for each member and component, the operating time
into the leg at which it failed.

```python
arrived = campaign.hand_off("ferry out", failed={"B": {"e1": 7.5}})
arrived.members["B"]["e1"]    # -> NodeState(age=1207.5, alive=False)
arrived.members["B"]["e2"]    # -> NodeState(age=68.0)
arrived.operated, arrived.elapsed    # (18.0, 18.0)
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

## The chance each leg is completed

A member completes a leg when every mission of the leg succeeds.
`completion()` gives, for each member and leg, the chance of that
(`leg`) and of completing every leg up to and including it (`through`,
whose last value is the campaign's), and the same for every member at
once:

```python
bare = Campaign(legs, campaign.members, parts=campaign.parts)   # no kit
done = bare.completion()
done.through["A"][1]      # -> 0.745656   A flies every flight to the end of the deployed leg
done.campaign["A"]        # -> 0.720337
done.campaign["C"]        # -> 0.776379
done.every_through[-1]    # -> 0.391095   all three fly every mission
```

It is exact where nothing is swapped. A component then fails once, so a
phase that works at the end of its last occurrence worked at the end of
every one before: a leg of `count` missions is its last mission, with
the others' flying time before it. The legs so written are one
`PhasedMission`, each component's life taken from its age (`R(a + t) /
R(a)`), and worked out exactly as any mission is, by its decision
diagram. The members are independent, so the chance all complete is the
product. Here every phase needs a generator, every mission ends needing
both engines, and the nav unit is last needed at the end of a leg's last
cruise or task, which gives a closed form to check it by:

```python
def left(model, age, t):
    return float(model.sf(age + t) / model.sf(age))

generators = 1 - (1 - left(generator, 100.0, 198.0)) * (1 - left(generator, 400.0, 198.0))
left(engine, 300.0, 198.0) ** 2 * generators * left(nav, 500.0, 197.2)   # -> 0.745656
```

`leg` takes no account of the legs before: every mission is flown
whatever has failed, so it is the chance the leg's own missions all
succeed. With nothing swapped it is `through` unless a leg needs less
than the legs before it did.

With swaps the completion is not exact: a component swapped comes back,
so a phase working at its last occurrence no longer says it worked at
the others. `completion()` then refuses, naming the simulation
([below](#simulating-a-campaign)), and `analysis_routes()` says so
without running anything:

```python
campaign.analysis_routes()["completion"].route    # -> 'refused'
bare.analysis_routes()["completion"].route        # -> 'exact'
```

## Expected failures and part demands

`failures()` gives each component's expected failures in each leg, their
sum by part (`demands`: the parts asked for, in stock or not) and the
units taken from the stock (`issued`):

```python
found = bare.failures()
found.failures["B"]["e1"][1]     # -> 0.102327   B's old engine, in the deployed leg
found.demands["generator"][1]    # -> 1.509131   over the fleet's six
found.demands["engine"][1]       # -> 0.316026
```

`states()` gives the state at each leg's end as chances and expected
values: each component's chance of being failed, the mean age of the
unit fitted if it works, the stock left (its mean, and the chance of
each count), and the operating and elapsed time:

```python
at = bare.states()
at.failed["B"]["e1"][1]          # -> 0.112769
at.age["B"]["e1"][1]             # -> 1398.0
at.operated[1], at.elapsed[1]    # (198.0, 1458.0)
```

Both are exact *a place at a time* (a place is a member's component).
The missions are flown whatever fails, so a place whose part is never
swapped, or is fitted nowhere else, depends on nothing but itself. Its
unit is the one the campaign started with or one fitted at a swap, and
the chances of each, with the stock left, are carried from mission to
mission: sums of the life's values at the missions' ends, with no
integral. With nothing swapped they are closed forms: a component of age
`a` fails in a leg from `t0` to `t1` operating hours with `[F(a + t1) -
F(a + t0)] / R(a)`, and a new one in its first leg with `F(t1)`.

A spare nav unit for aircraft A alone is a part with a place of its own:

```python
alone = Campaign(legs, {"A": campaign.members["A"]}, stock={"nav": 1},
                 parts=campaign.parts)
found = alone.failures()
found.failures["A"]["nav"][1]    # -> 0.071882   a swapped unit can fail too
found.issued["nav"][1]           # -> 0.076145   the chance the spare is used
at = alone.states()
at.failed["A"]["nav"][1]         # -> 0.002912   failed with no spare left
at.stock_distribution["nav"][1]  # [0.076145, 0.923855]
```

A part in stock that is fitted at several places (two engines of one
aircraft, or one kit for three aircraft) ties those places together:
which gets the last spare depends on the others. `failures()` and
`states()` then refuse, naming the parts, and the simulation answers.

## Simulating a campaign

Each of the three takes `method="simulate"`, with `mc_samples`
campaigns, a `seed` and a `confidence`. A simulated campaign is played
by the rules above (the code that `hand_off` runs for one campaign):
each unit's life is drawn from its model given its age, and each new
unit's when it is fitted. The exact methods stay the default, and
refuse rather than simulate unasked.

With the kit of one engine and two generators:

```python
options = {"method": "simulate", "mc_samples": 20_000, "seed": 628}
done = campaign.completion(**options)
done.method                           # -> 'simulated'
done.every_through                    # [0.95065, 0.52615, 0.4896]
done.intervals["every_through"][0]    # [0.947561, 0.519226, 0.482675]
done.intervals["every_through"][1]    # [0.953566, 0.533064, 0.496529]
done.campaign                         # -> {'A': 0.7761, 'B': 0.75365, 'C': 0.8359}
```

The kit takes the campaign from 0.391 for all three aircraft to about
0.49. `intervals` holds each value's confidence interval (95% by
default) as its lower and upper ends, laid out as the values are: a
Wilson interval for a chance, a normal one for a mean.

```python
found = campaign.failures(**options)
found.demands["generator"][1]         # -> 1.7577   more than with no kit: a swapped unit can fail too
found.issued["generator"][1]          # -> 1.45045  of the two packed
at = campaign.states(**options)
at.stock["engine"][1]                 # -> 0.70565  engines left, on average
at.stock_distribution["generator"][1] # [0.58815, 0.27415, 0.1377]
```

The generators are gone in 59% of deployments. One seed gives the three
methods the same campaigns (each call draws them again from the seed,
and nothing is kept on the campaign), so their values belong together:
the stock gone is the units issued. The simulation's time is in the samples more than the missions:
these 20,000 campaigns of 198 missions take a fraction of a
second.

A life is drawn through its model's inverse survival function (`isf`,
or `qf` where a model has none). A component whose model gives neither,
such as a `StandbyModel` as a component, cannot be drawn and is refused
by name.

## Repairs between missions

On the deployment the ground crew repairs what failed between sorties:
`repair_time` is how long a job takes. After each mission (and its swap
from the stock, which comes first and takes no time) each aircraft's
crew works in the time to the next sortie's start, `every` less the
mission's duration, one job at a time, and a repaired unit is new. A
job not done by the next sortie leaves its unit failed for that sortie,
which flies on time without it, and goes on after it; one still open at
the leg's end is dropped.

```python
repaired = [legs[0],
            Leg("deployed", sortie, count=60, every=24.0, repair_time=4.0),
            legs[2]]
crewed = Campaign(repaired, campaign.members, parts=campaign.parts)
found = crewed.failures()
found.failures["A"]["g1"][1]     # -> 0.299104   each sortie after the first starts new
found.demands["generator"][1]    # -> 1.794623
crewed.states().failed["B"]["e1"][1]    # -> 0.0
```

Five jobs of 4 hours fit in the 21 hours between sorties, so every
sortie after the first starts whole whatever failed: each place is then
its own affair, and `failures()` and `states()` are exact. The
completion is simulated (a repaired unit comes back, and an engine that
survived a sortie is older for the next, so the sorties' successes
depend on each other):

```python
done = crewed.completion(**options)
done.every_through                    # [0.95065, 0.5782, 0.5447]
done.ready["A"]                       # [1.0, 1.0, 1.0]
```

`ready` is the chance every window of a leg (the one after its last
sortie included) closes with nothing left to repair, so that each
sortie flies whole and the leg hands every unit on working. In a surge of a sortie every 6
hours no 4-hour job is done in time, and it is the chance nothing
failed:

```python
surge = Campaign(
    [legs[0], Leg("deployed", sortie, count=60, every=6.0, repair_time=4.0),
     legs[2]],
    campaign.members, parts=campaign.parts,
)
surge.completion(**options).ready["A"][1]    # -> 0.4173
surge.analysis_routes()["failures"].route    # -> 'refused'
```

With repairs that can overrun, a member's components wait for each
other's jobs, so `failures()` and `states()` are simulated too. A
crew is an aircraft's own, and a repair takes a fixed time.

## Expected missions completed

The chance a leg is completed says little of how much of it was: 58
sorties of 60 is a leg failed. Every mission is flown whatever has
failed, so the expected number completed is the sum of each mission's
chance, and `missions_completed()` gives it for each member and leg,
and over the fleet (`every`):

```python
flown = bare.missions_completed()
flown.completed["A"][1]          # -> 51.987022   of the 60 sorties
flown.every[1]                   # -> 157.421944  of the fleet's 180
crewed.missions_completed().every[1]    # -> 179.468161   with the repairs
with_kit = campaign.missions_completed(**options)
with_kit.every[1]                # -> 170.2971   with the kit, simulated
low, high = with_kit.intervals["every"]
(low[1], high[1])                # (170.031646, 170.562554)   its 95% interval; 200,000 campaigns give 170.61
```

A mission's chance needs only the state at its start. It is exact
wherever `failures()` is, each place (a member's component) its own
affair: its unit is then new at one of the swaps or repairs before the
mission, or the one the campaign started with, or failed, with chances
carried from mission to mission, and the mission is worked out as a
`PhasedMission` of those lives. So with the repairs it is exact, though
the completion is simulated. Elsewhere (a kit shared between places) it
is simulated.

## A maintenance stop inside a mission

A mission with a stop on the way, where the crew repairs what failed,
is a campaign of legs of one mission each: the outbound flight, with
the repairs in the stop (`every` is the flight and the stop), and the
return. The mission is completed when every leg is:

```python
outbound = PhasedMission([("take-off", 0.2, both), ("cruise", 5.5, either)])
inbound = PhasedMission([("cruise", 5.5, either), ("landing", 0.3, both)])
stopping = Campaign(
    [Leg("out", outbound, every=5.7 + 20.0, repair_time=4.0),
     Leg("back", inbound)],
    {"A": campaign.members["A"]},
)
flights = stopping.missions_completed().completed["A"]
flights[0], flights[1]           # (0.997515, 0.994311)
stopping.completion(**options).campaign["A"]   # -> 0.99105
```

Each flight's chance is exact (five jobs of 4 hours fit in the 20-hour
stop), and the whole mission's is simulated, as any completion with
repairs is: 0.991, where without the stop's repairs it is 0.988.

## How sure the answer is

The lives are fitted to records, or known only to within a range.
`completion_uncertainty`, `missions_completed_uncertainty` and
`failures_uncertainty` give each method's own result with, as its
`uncertainty`, the range of each value over what the lives may be, laid out
as the values are. The lives are drawn as [a
mission's](phased-missions.md#how-sure-the-answer-is) are: by default every
one fitted by surpyval, from its fit, or those given. A draw gives a
component one life, in every aircraft and every leg, and the campaign is
worked out exactly with it. The low season, its generators known from 25
failures in 15,000 running hours:

```python
import scipy.stats as st

known = {("g1", "g2"): {"failure_rate": st.gamma(25, scale=1 / 15_000)}}
draws = {"n_draws": 1024, "sampling": "sobol", "seed": 1}
quiet = Campaign([season], campaign.members, parts=campaign.parts)
done = quiet.completion_uncertainty(known, **draws)
done.campaign["A"]                    # -> 0.5395
lower, upper = done.uncertainty["through"]["A"].interval(0.9)
lower[0], upper[0]                    # (0.432, 0.64)   the 5th to 95th percentile
found = quiet.failures_uncertainty(known, **draws)
found.demands["generator"][0]         # -> 3.392   over the fleet's six
lower, upper = found.uncertainty["demands"]["generator"].interval(0.9)
lower[0], upper[0]                    # (2.64, 4.05)
```

By hand: a generator fails in the season's 500 running hours with
probability `1 - exp(-500 l)`, whose mean over that gamma distribution of
the rate `l` is `1 - (1 + 500 / 15000) ** -25`:

```python
found.uncertainty["failures"]["A"]["g1"].mean[0]    # -> 0.5595
1 - (1 + 500 / 15_000) ** -25                       # -> 0.5595
```

A value that is simulated (a kit several places share, the completion with
swaps or repairs) has no range of this kind and refuses it: draw the lives
yourself, and simulate a campaign of each to see how far its values move.

## Not modelled yet

A crew shared by the members, repair times that vary and resupply (a
[programme](programmes.md) of one mission has these three), a sortie
delayed until its repairs are done, stock at several places, a campaign
that stops at a failed mission, k of the members needed, and clocks other
than operating time (landings, starts). A leg's mission is one built from a
diagram for each phase: one with blocks on
standby or guaranteed, a block whose life changes by phase (a phase's
own model or covariates), blocks used by how many times a phase calls on
them (`demands`), repairs during its phases or common-cause groups is
refused, as is a component that fails on demand.
