# Mission programmes

Four patrol aircraft are to fly six sorties a day. Can they? How many
engines and pumps will a month of it take, and how many should be on the
shelf? The sortie is a [phased mission](phased-missions.md). A
**programme** is the operation around it: the mission falls due again and
again, a fleet takes turns at it, and each member back from one is turned
round, repaired and serviced before it can go again. Trucks on a daily
round and ships on patrol are programmes too.

`MissionProgramme` answers three questions:

| Question | Method | How |
|---|---|---|
| How many parts are used if every mission is flown? | `spares_demand` | worked out exactly |
| How many of the missions are flown, with the spares, the crews and the time on the ground that there are? | `simulate` | simulated, each value with its standard error |
| How many spares must be held for enough of them to be flown? | `spares_stock` | simulated |

## A fleet and its missions

The aircraft needs its engine and either of two pumps all the way, and its
radio on patrol. Its lives are in hours:

```python
import surpyval as surv
from repyability import (
    MissionProgramme, NonRepairableRBD, PhasedMission, ProgrammeTask
)

pump = surv.Exponential.from_params([1 / 150.0])
lives = {"engine": surv.Weibull.from_params([400.0, 2.5]),    # wears out
         "main": pump, "backup": pump,
         "radio": surv.Exponential.from_params([1 / 250.0])}

def aircraft(edges):
    used = {name for edge in edges for name in edge if name in lives}
    return NonRepairableRBD(edges, {name: lives[name] for name in used})

pumps = [("s", "engine"), ("engine", "main"), ("engine", "backup")]
flying = aircraft(pumps + [("main", "t"), ("backup", "t")])
patrol = aircraft(pumps + [("main", "radio"), ("backup", "radio"), ("radio", "t")])
sortie = PhasedMission([("out", 0.5, flying), ("patrol", 2.0, patrol),
                        ("back", 0.5, flying)])
sortie.reliability()      # -> 0.98966
```

A programme is the mission, the fleet and when missions fall due:

```python
fleet = {"A": {"engine": 250.0}, "B": {"engine": 120.0}, "C": {},
         "D": {"engine": 60.0}}
waves = [8.0, 8.0, 8.0, 14.0, 14.0, 14.0]    # three at 08:00, three at 14:00
parts = {"main": "pump", "backup": "pump"}   # one part, fitted in two places
planned = MissionProgramme(sortie, fleet, waves, per=24.0, parts=parts)
```

- `fleet` gives each member's components their ages (one left out is new;
  `NodeState(age=, alive=False)` is one that has failed), or is simply how
  many members there are, all new.
- `demand` is when missions fall due within each `per` (a day), or how many
  do, evenly spread (`demand=6`). Without `per`, the times given are the
  whole programme.
- Times start from 0 and are in the unit of the lives.

## The parts used when every mission is flown

```python
month = planned.spares_demand(720.0)
month.used                              # -> {'engine': 0.9145, 'pump': 7.1285, 'radio': 2.1471}
month.percentiles["pump"].tolist()      # -> [3.0, 12.0]   nine months in ten lie between
month.demand["pump"].stock(0.95)        # -> 12   pumps last the month 95 times in 100
```

Nothing is simulated. The aircraft take turns, so each flies 45 of the 180
sorties, and each component's failures are counted on its own 135 hours of
running, from its age. For the radio this is easily done by hand: whatever
its age, it fails in a 3-hour sortie with the same chance.

```python
import math

180 * (1 - math.exp(-3 / 250))          # -> 2.1471
```

Periods one after another come as arrays, with their sum in `total`:

```python
weeks = planned.spares_demand(width=168.0, count=4)
weeks.used["engine"].round(4).tolist()  # -> [0.1633, 0.1859, 0.2318, 0.2539]   they wear out
weeks.total.used["engine"]              # -> 0.8349
```

This is what the operation uses if it goes as planned: every mission flown,
each member in its turn, all work on the ground over by its next mission. A
fleet too small for that, whatever fails, is refused.

## How many of the missions are flown

On the ground, an aircraft takes an hour to turn round, and a failed part
some time to change:

```python
ground = {"parts": parts, "turnaround": 1.0,
          "repair_time": {"engine": 24.0, "main": 5.0, "backup": 5.0,
                          "radio": 2.0}}
programme = MissionProgramme(sortie, fleet, waves, per=24.0, **ground)
result = programme.simulate(720.0, seed=1)
result.demanded                         # -> 180
result.flown, result.not_flown          # (179.749, 0.251)
result.completed, result.aborted        # (176.929, 2.82)
result.flown_share                      # -> 0.9986
result.standard_errors["flown_share"]   # -> 0.0001
result.fit_share                        # -> 0.9198
```

`flown_share` is the share of the demand met. `fit_share` is the share of
the time an aircraft is fit to fly: in the air or ready to go. The values
are means over 1,000 simulated months (`mc_samples`), each with its standard
error, and `flown_percentiles` says how a month can vary. A repair's time
can be a model instead of a number (`surv.LogNormal.from_params([1.5,
0.5])`).

One aircraft can be checked by hand. With a sortie every 4 hours and 3 hours
to change its radio, each failure costs the next sortie, so between
failures it flies `1 / q` sorties and misses one:

```python
radio = NonRepairableRBD([("s", "radio"), ("radio", "t")], {"radio": lives["radio"]})
lone = MissionProgramme(PhasedMission([("sortie", 3.0, radio)]), fleet=1,
                        demand=6, per=24.0, repair_time=3.0)
found = lone.simulate(2160.0, seed=1)
found.flown_share, found.standard_errors["flown_share"]    # (0.98857, 0.00014)
1 / (1 + (1 - math.exp(-3 / 250)))      # -> 0.98821
```

## Spares that have to be ordered

So far a spare was always at hand. A part with a `lead_time` is taken from
the shelf, where `stock` says how many there are, and each one taken is
ordered again at once:

```python
ordered = {"engine": 480.0, "pump": 240.0, "radio": 240.0}    # 20 and 10 days
def stocked(**stock):
    return MissionProgramme(sortie, fleet, waves, per=24.0, lead_time=ordered,
                            stock=stock, **ground)

bare = stocked().simulate(720.0, seed=1)
bare.flown_share                        # -> 0.6411   nothing on the shelf
result = stocked(engine=1, pump=3, radio=2).simulate(720.0, seed=1)
result.flown_share                      # -> 0.9653
result.fill_rates["pump"]               # -> 0.706    the share of pumps found on the shelf
result.backorders["pump"]               # -> 0.222    pumps waited for, on average
result.waiting_share                    # -> 0.0746   of the time, an aircraft waits for a spare
result.spares.used["pump"]              # -> 6.874
```

A lead time of `math.inf` is a part that never comes: a kit taken along.

## The spares to hold

`spares_stock` finds the cheapest stock on which a share of the missions is
flown (or `completed`, or on which the fleet is `fit` for a share of the
time). With an engine at 50,000, a pump at 4,000 and a radio at 6,000:

```python
prices = {"engine": 50.0, "pump": 4.0, "radio": 6.0}
held = stocked().spares_stock(720.0, flown=0.95, prices=prices,
                              mc_samples=300, seed=1)
held.stock                              # -> {'engine': 0, 'pump': 4, 'radio': 2}
held.spend, held.cheapest               # (28.0, True)
held.share, held.standard_error         # (0.957, 0.004)
held.at_hand.flown_share                # -> 0.999   with every part at hand
```

Without prices every spare costs the same, and the fewest are found: one
engine, three pumps and a radio. They would cost 68,000 where 28,000 will
do.

Each stock tried is a simulation on the same draws, so that two stocks
differ by the spares and not by luck. A part is first bounded from below:
the fewest of it that meet the target with every other part at hand. From
there the spare the fleet waits for most for its price is added until the
target is met, and then every cheaper stock that could still meet it is
tried. `cheapest` is False if there were more of those than `tries`
allows. Near the target, another seed may find a spare more or fewer:
compare `share` with its `standard_error`.

All this takes one more spare to do no harm. Now and then it does: a member
that waits for a part does not fly, and so neither fails nor takes the spare
that another needs. It shows most in how long a fleet is `fit`.

## Scheduled work

A `ProgrammeTask` is done on each member every so often, counted in hours
flown (`"operating"`), in `"missions"`, or in the programme's time whatever
is flown (`"calendar"`). One that `replaces` components fits new ones. Here
an engine is changed after 300 hours:

```python
change = ProgrammeTask("engine change", 300.0, "operating",
                       replaces=["engine"], duration=24.0)
changed = MissionProgramme(sortie, fleet, waves, per=24.0, tasks=[change], **ground)
month = changed.spares_demand(720.0)
month.failures["engine"], month.planned["engine"]    # (0.6365, 0.8435)   without: 0.9145 and none
```

A weekly inspection of 12 hours takes the aircraft out of the line. With one
crew, all four due on the same morning queue for it. Started at different
points of the week (`since`: how far into the interval each one is), they do
not:

```python
def inspected(since):
    weekly = ProgrammeTask("inspection", 168.0, "calendar", duration=12.0,
                           since=since)
    return MissionProgramme(sortie, fleet, waves, per=24.0, tasks=[weekly],
                            repair_crews=1, **ground)

inspected(0.0).simulate(720.0, seed=1).flown_share    # -> 0.857
turns = {"A": 0.0, "B": 42.0, "C": 84.0, "D": 126.0}
inspected(turns).simulate(720.0, seed=1).flown_share  # -> 0.989
```

`repair_crews` is how many jobs, repairs and tasks, can be under way at once
over the fleet. By default there is no limit.

## Failures that do not show

A pump that fails while the other carries on may leave no sign. Name such a
component in `hidden`, and its failure stays until a task that `checks` it
finds it, or until a mission fails, when the aircraft is looked over. Two
pumps on 1,000 sorties of 3 hours:

```python
pair = NonRepairableRBD([("s", "main"), ("s", "backup"), ("main", "t"), ("backup", "t")],
                        {"main": pump, "backup": pump})
def looked_at(every):
    look = ProgrammeTask("look", every, "missions", checks=["backup"])
    return MissionProgramme(PhasedMission([("sortie", 3.0, pair)]), 4, 8,
                            per=24.0, hidden=["backup"], tasks=[look])

each = looked_at(1).simulate(3000.0, seed=1)
each.flown, each.aborted                # (1000.0, 0.406)
rarely = looked_at(1000).simulate(3000.0, seed=1)
rarely.aborted                          # -> 9.213
p = 1 - math.exp(-3 / 150)
1000 * p * p                            # -> 0.392   by hand: both in one sortie
```

Checked after every sortie, the pair fails only if both pumps do in one.
Never checked (each aircraft flies only 250), the backup is found dead when
the main pump fails, and 23 times as many sorties are lost.

A block on [standby](phased-missions.md#a-pumping-mission-start-up-duty-standby) that fails while
idle is found the same way, and also when it is called on.

## The rules

- **Dispatch.** Each mission is flown by the next member that is ready, in
  the fleet's order from the one that flew last. With none ready it is not
  flown, and is lost: it is not flown later.
- **Flight.** A mission takes its planned time whether it succeeds or not,
  and every component runs to its end. One that fails is *aborted*: it was
  flown, was not completed, and is not flown again.
- **On landing** the member is turned round, every failure that shows is put
  right (also of a component the mission could do without) and the tasks due
  are done. It is ready when the last of these is over. Components do not
  age on the ground.
- **A repair** fits a new unit. It starts once a spare is in hand (and the
  check that found the failure is over) and takes the component's
  `repair_time`.
- **Spares** are asked for as the member lands, and handed out first come,
  first served (to one member's components in the order of
  `programme.components`).
- **Crews** take the job that could start first. A job that takes no time
  needs none.
- **Tasks by hours or missions** are done at the last landing before the
  interval would be passed. One that replaces components counts from when
  each was fitted. Calendar tasks are done when due, or on landing if the
  member is away then.
- **What a hidden failure does.** The mission runs without the component. The
  member counts as fit, since nobody knows better.
- **A new unit may be dead on arrival**, where its life gives a chance of it
  (surpyval's `f0`). It has then failed as a phase first runs it, unless that
  phase guarantees it. A check finds it whether it has flown or not. A unit
  given an age has run, and works.
- **A probability of failing** (`surv.FixedEventProbability`) is a
  component's chance in each mission, whatever it has flown before.
- **At one instant** calendar tasks come first, then landings, then the
  missions due: a member that is ready at the very time a mission is due
  flies it.
- **Periods.** A mission counts in the period it is due in, and so do the
  parts used after it. What is due at a period's end is in the next one.

## Missions on dates

A programme works in model time. Which days a mission is flown on belongs to
[schedules](schedule.md): a rule's dates become times from the calendar's
start, here weekdays only over four weeks:

```python
from repyability.schedule import CalendarContext, Recurrence, UsageForecast

march = CalendarContext(UsageForecast.calendar("2027-03-01", "2027-03-28"),
                        unit="hours")
weekdays = Recurrence.weekly(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
times = [t for clock in ("08:00", "14:00")
         for t in march.rule_times(weekdays, at=clock)]
busy = MissionProgramme(sortie, fleet, 3 * times, **ground)    # three aircraft each time
busy.spares_demand(672.0).used["radio"]    # -> 1.4314   120 sorties
```

## A campaign or a programme?

Both carry a fleet's components from one mission into the next.

| | [`Campaign`](campaigns.md) | `MissionProgramme` |
|---|---|---|
| Missions | legs of different missions or periods, in order | one mission, again and again |
| A mission with something failed | is flown all the same, and fails | waits for the repair, or for another member |
| Time on the ground | repairs done in the gap between two missions, or running on into the next | turnaround, repairs, tasks and checks, each taking its time, with crews in common |
| Spares | a kit, nothing coming back | a shelf that is reordered, each part with its lead time |
| The answer | the chance that a leg, and the whole campaign, is completed | the share of the missions that is flown and completed, and the stock to hold |

Take a campaign for a deployment that has to go through: a list of flights
each member makes, with what it carries. Take a programme for an operation
that goes on: a demand to be met from a fleet and a store.

## What is worked out, and what is simulated

`analysis_routes()` says for a programme how each method gets its values,
without running it:

```python
routes = programme.analysis_routes()
routes["spares_demand"].route, routes["simulate"].route    # ('exact', 'simulated')
looked_at(1000).analysis_routes()["spares_demand"].route   # -> 'refused'
```

`spares_demand` is refused with a block on standby, or with a hidden failure
that can outlast a mission: the units used then turn on what else fails. It
is refused too where a check on the calendar may find a new unit dead on
arrival before it has flown. The `spares` of `simulate` count them.

## Not modelled yet

Taking a working part from one grounded member to mend another
(cannibalisation), a mission that is put off until a member is ready,
re-flying a failed one, several kinds of mission in one programme, repairs
that restore a unit only partly, spares that arrive after a time that
varies, and components that age on the ground. The mission itself can have
blocks on standby or guaranteed in some phases, blocks used by how many
times a phase calls on them, and lives that change by phase, but no repairs
during its phases and no common-cause groups.
