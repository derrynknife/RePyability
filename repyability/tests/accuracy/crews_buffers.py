"""Repair crews with a delay before they start and with working hours,
and what is delivered against a demand that varies over time: against
published and hand-worked cases and the chain of the units' states, the
crews' delays followed in stages, their shifts switched on and off on the
clock, and each state's flow set against each step of the demand."""

import functools
import itertools
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Hashable, NamedTuple, Optional, Tuple

import numpy as np
import surpyval as surv

from repyability import DemandSchedule, NodeState, RepairableRBD
from repyability.tests.accuracy import repairable
from repyability.tests.accuracy.parts import (
    Change,
    Diagram,
    Part,
    failing,
    fixed,
)
from repyability.tests.accuracy.repairable import FAR, drawn_times
from repyability.tests.accuracy.shared import (
    SHAPES,
    a_component,
    a_mean,
    a_shape,
    compared,
    estimated,
)
from repyability.tests.accuracy.standard import Answer, drawn, often, problem
from repyability.tests.accuracy.system_results import (
    a_capacity,
    first_failure,
    of_any_kind,
)
from repyability.tests.accuracy.systems import Stages

HOW = repairable.HOW


class Hours(NamedTuple):
    """Working hours, in whole steps: the shifts ``on``, each a start and
    an end, in every ``period``."""

    period: int
    on: Tuple[Tuple[int, int], ...]
    run_over: bool = False


@dataclass(frozen=True)
class Called(Part):
    """Units that fail at constant rates (``fails``), each repaired by one
    of ``crews`` repair crews in the stages of its ``repairs`` (None: in no
    time).

    A crew has the ``delay`` before it starts on a repair (None: no delay):
    before every one, or with ``each`` False only when it was idle and is
    called to it. With ``call`` a call-out crew comes when that many wait,
    after its ``own`` delay (None: as the others do), and leaves when a crew
    finds nothing to take. A crew that is free takes the waiting unit of the
    highest ``priority``, then the first to fail.

    With ``hours`` a crew takes a unit, and works, on shift only, while the
    delay passes at any hour; at the end of a shift the work stops, or runs
    over it until it is done.

    A state is ``(on shift, the units a crew has, the waiting)``: each unit
    a crew has with what it is doing and the stages it has left, and the
    waiting in the order they failed."""

    fails: Dict[Hashable, float]
    repairs: Dict[Hashable, Optional[Stages]]
    crews: int
    delay: Optional[Stages] = None
    each: bool = True
    call: Optional[int] = None
    own: Optional[Stages] = None
    hours: Optional[Hours] = None
    priority: Dict[Hashable, float] = field(default_factory=dict)
    down: Tuple[Hashable, ...] = ()

    @property
    def names(self):
        return tuple(self.fails)

    def specs(self, step):
        return {
            name: {
                "reliability": surv.Exponential.from_params([rate]),
                "repairability": (
                    "instant"
                    if self.repairs[name] is None
                    else self.repairs[name].model()
                ),
                "priority": self.priority.get(name, 0),
            }
            for name, rate in self.fails.items()
        }

    def options(self, step: float) -> dict:
        """The crews as RePyability's diagram is given them."""
        found: Dict[str, Any] = {"repair_crews": self.crews}
        if self.delay is not None:
            found["crew_delay"] = self.delay.model()
            if not self.each:
                found["crew_delay"] = {
                    "time": found["crew_delay"],
                    "per": "call",
                }
        if self.call is not None:
            found["call_out"] = {"when_waiting": self.call}
            if self.own is not None:
                found["call_out"]["delay"] = self.own.model()
        if self.hours is not None:
            found["crew_hours"] = {
                "period": self.hours.period * step,
                "on": [(a * step, b * step) for a, b in self.hours.on],
                "run_over": self.hours.run_over,
            }
        return found

    def begins(self):
        on = self.hours is None or self.hours.on[0][0] == 0
        state = (on, frozenset(), ())
        for name in self.down:
            state = self.falls_due(state, name)
        return [(1.0, state, {})]

    def up(self, state):
        _, had, waiting = state
        return frozenset(self.names) - {name for name, *_ in had} - {*waiting}

    def moves(self, state):
        on, had, waiting = state
        for name in self.up(state):
            after = self.falls_due(state, name)
            yield Change(
                self.fails[name], after, failing([name]), frozenset([name])
            )
        for job in had:
            name, doing, left = job
            others = had - {job}
            if doing == "coming":
                which, more = left
                time = self.own if which == "own" else self.delay
                rate = time.routes[0][2]
                after = (
                    (on, others | {(name, doing, (which, more - 1))}, waiting)
                    if more > 1
                    else self.arrives((on, others, waiting), name)
                )
            elif doing == "working" and (on or self.hours.run_over):
                rate = self.repairs[name].routes[0][2]
                after = (
                    (on, others | {(name, doing, left - 1)}, waiting)
                    if left > 1
                    else self.freed((on, others, waiting))
                )
            else:
                continue  # stopped until the next shift
            yield Change(rate, after, by=name)

    def falls_due(self, state, name):
        """The repair of ``name`` falls due."""
        on, had, waiting = state
        if on and len(had) < self.crews:
            return self.taken((on, had, waiting), name, self.delay)
        waiting = (*waiting, name)
        if self.call == len(waiting) and len(had) == self.crews:
            own = self.delay if self.own is None else self.own
            called, waiting = self.next_of(waiting)
            state = (on, had, waiting)
            return self.taken(state, called, own, "own" if self.own else "")
        return on, had, waiting

    def next_of(self, waiting):
        """The next to be taken of those ``waiting``, and the others."""
        name = max(waiting, key=lambda each: self.priority.get(each, 0))
        return name, tuple(each for each in waiting if each != name)

    def taken(self, state, name, delay, which=""):
        """A crew takes ``name``, with a ``delay`` ahead of it."""
        if delay is None:
            return self.arrives(state, name)
        on, had, waiting = state
        coming = (name, "coming", (which, delay.routes[0][1]))
        return on, had | {coming}, waiting

    def arrives(self, state, name):
        """The crew is there for ``name``: it works, on shift."""
        on, had, waiting = state
        if not on:
            return on, had | {(name, "ready", 0)}, waiting
        if self.repairs[name] is None:
            return self.freed(state)
        stages = self.repairs[name].routes[0][1]
        return on, had | {(name, "working", stages)}, waiting

    def freed(self, state):
        """A crew has done its work: it goes on to the next that waits, if
        it is on shift."""
        on, had, waiting = state
        if not on or not waiting:
            return state
        name, waiting = self.next_of(waiting)
        delay = self.delay if self.each else None
        return self.taken((on, had, waiting), name, delay)

    # The shifts, on the clock.

    def period(self):
        return self.hours and self.hours.period

    def times(self, until):
        if self.hours is None:
            return set()
        edges = {t % self.hours.period for on in self.hours.on for t in on}
        return {t for t in range(1, until + 1) if t % self.period() in edges}

    def due(self, t):
        if self.hours is None:
            return None
        within = t % self.hours.period
        if within in (start for start, _ in self.hours.on):
            return self.opens
        if within in (end % self.hours.period for _, end in self.hours.on):
            return lambda state: [Change(1.0, (False, *state[1:]))]
        return None

    def opens(self, state):
        """A shift starts: the free crews take those that wait, and work
        starts where a crew came between shifts."""
        on, had, waiting = state
        if on:
            return [Change(1.0, state)]
        ready = [name for name, doing, _ in had if doing == "ready"]
        state = (
            True,
            frozenset(job for job in had if job[1] != "ready"),
            waiting,
        )
        for _ in range(self.crews - len(had)):
            if state[2]:
                name, waiting = self.next_of(state[2])
                state = self.taken((True, state[1], waiting), name, self.delay)
        for name in ready:
            state = self.arrives(state, name)
        return [Change(1.0, state)]


@problem(
    "published: ReliaSoft Corporation, System Analysis Reference, 'Using "
    "Pools and Crews', section 'Illustrating Crew Use', "
    "https://help.reliasoft.com/reference/system_analysis/sa/"
    "using_pools_and_crews.html"
)
def one_crew_and_its_delay():
    """Four units in series, one crew that takes 20 hours to come to every
    repair and works on one at a time. Unit A fails at 100 and is back at
    130; B fails at 150 and is back at 190; C fails at 170, waits until 190
    and is back at 230; D fails at 210 and is up at 260."""
    # A unit there does not age while the system is down, and here it does:
    # each fails at the time the example says, and A again after 100 hours.
    fails = {"A": 100.0, "B": 150.0, "C": 170.0, "D": 210.0}
    lasts = {"A": 10.0, "B": 20.0, "C": 20.0, "D": 10.0}
    until = 230.0  # just as A fails again
    rbd = RepairableRBD(
        list(itertools.pairwise(["s", *fails, "t"])),
        {
            name: {
                "reliability": fixed(life),
                "repairability": fixed(lasts[name]),
            }
            for name, life in fails.items()
        },
        repair_crews=1,
        crew_delay=20.0,
    )
    down = {"A": 30.0, "B": 40.0, "C": 60.0, "D": until - 210.0}
    run = rbd.availability(until, mc_samples=2, seed=1)
    for name, hours in down.items():
        yield Answer(
            "RepairableRBD.availability node_downtime",
            run.node_downtime[name] / run.n_simulations,
            hours,
        )
    # Down from 100 to 130, and from 150 until D is back.
    yield Answer(
        "RepairableRBD.availability mean_availability",
        run.mean_availability,
        1 - (30.0 + until - 150.0) / until,
    )


@problem("closed form: the balance of the five states, in exact fractions")
def a_contractor_who_takes_a_day():
    """Two alike pumps, either of them enough, and one contractor who takes
    24 hours to come and 12 to mend one: how often both are down, whether he
    leaves after each repair or stays for the one that waits."""
    fails, comes, mends = (
        Fraction(1, 1000),
        Fraction(1, 24),
        Fraction(1, 12),
    )
    for per in ("job", "call"):
        # One pump down: he is coming, or working. Both down: the same.
        # Each is found from the ones before, with neither down as 1.
        if per == "job":
            working = 2 * fails / mends
            coming = (mends + fails) * working / comes
        else:
            coming = 2 * fails / (comes + fails)
            working = 2 * fails / mends
        both_coming = fails * coming / comes
        both_working = (fails * working + comes * both_coming) / mends
        total = 1 + coming + working + both_coming + both_working
        both = float((both_coming + both_working) / total)
        one = float((coming + working) / total)
        rbd = RepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
            {n: a_component(float(fails), float(mends)) for n in "ab"},
            repair_crews=1,
            crew_delay={
                "time": surv.Exponential.from_params([float(comes)]),
                "per": per,
            },
        )
        for method, right in (
            ("mean_unavailability", both),
            ("system_failure_frequency", float(fails) * one),
        ):
            yield Answer(
                f"RepairableRBD.{method}", getattr(rbd, method), right
            )
        yield Answer(
            "RepairableRBD.node_availability",
            lambda rbd=rbd: rbd.node_availability()["a"],
            1 - both - one / 2,
        )


@problem("closed form: each failure and its repair on a clock, by hand")
def a_crew_that_works_days():
    """A machine that fails after 14 hours' running and takes 4 hours'
    work, and a crew that works from 8 to 16. The first failure, at 14, is
    back at 10 the next day, and from the fourth on it fails at 2 every
    night and is back at 12. A crew that finishes what it started has the
    first back at 18."""
    for run_over, down in (
        (False, [(14, 34), (48, 60), (74, 84)]),
        (True, [(14, 18), (32, 36), (50, 60), (74, 84)]),
    ):
        # Every day after is as the last of these.
        while down[-1][1] + 14 < 240:
            down.append((down[-1][0] + 24, down[-1][1] + 24))
        rbd = RepairableRBD(
            [("s", "machine"), ("machine", "t")],
            {"machine": {"reliability": fixed(14), "repairability": fixed(4)}},
            repair_crews=1,
            crew_hours={"period": 24, "on": [(8, 16)], "run_over": run_over},
        )
        run = rbd.availability(240.0, mc_samples=2, seed=1)
        hours = sum(min(end, 240) - start for start, end in down)
        yield Answer(
            "RepairableRBD.availability mean_availability",
            run.mean_availability,
            1 - hours / 240,
        )


def a_delay(rng, mean, most=4) -> Stages:
    """A crew's delay: steady, or the nearer to a fixed time the more
    stages it has."""
    k = int(rng.integers(1, most + 1))
    return Stages(((1.0, k, k / mean),))


def called(rng, most=4) -> Called:
    """One to four units and one or two crews with a delay: some repairs in
    no time, some first by priority, at times a call-out crew with a delay
    of its own; from new, or from some units down."""
    names, _, _ = a_shape(rng, 1, most)
    fails, repairs = {}, {}
    for name in names:
        mean = a_mean(rng)
        fails[name] = 1 / mean
        repairs[name] = None
        if rng.random() < 0.85:
            repair = mean * 10 ** rng.uniform(-4, 0)
            repairs[name] = Stages(((1.0, 1, 1 / repair),))
    # Those that may be found down: not one repaired in no time.
    slow = [name for name in names if repairs[name] is not None]
    crews = int(rng.integers(1, 3))
    longest = 3 if len(names) > 3 else 4
    delay = own = call = None
    if len(names) > crews and rng.random() < 0.4:
        call = int(rng.integers(1, len(names) - crews + 1))
        if rng.random() < 0.7:
            own = a_delay(rng, 1000 * 10 ** rng.uniform(-3, 0), longest)
    if own is None or rng.random() < 0.7:
        delay = a_delay(rng, 1000 * 10 ** rng.uniform(-3, 0), longest)
    return Called(
        fails,
        repairs,
        crews,
        delay,
        each=bool(rng.random() < 0.5),
        call=call,
        own=own,
        priority=(
            {name: int(rng.integers(3)) for name in names}
            if rng.random() < 0.5
            else {}
        ),
        down=(
            tuple(slow[: int(rng.integers(1, crews + 1))])
            if rng.random() < 0.3
            else ()
        ),
    )


def with_crews(rng, units: Called, step: float) -> Diagram:
    """``units`` in an arrangement of as many."""
    names = units.names
    fitting = [s for s in SHAPES.values() if tuple(s[0]) == names]
    _, edges, votes = fitting[rng.integers(len(fitting))]
    state = {name: NodeState(alive=False) for name in units.down} or None
    options = units.options(step)
    return Diagram([units], edges, votes, step, options, state)


@drawn(HOW)
def crews_with_a_delay(rng):
    """Units whose repair crews take time to come, the time followed in
    stages: over time, in the long run and until the first failure."""
    units = called(rng)
    diagram = with_crews(rng, units, 1 / 64)
    yield from compared(diagram, drawn_times(rng, FAR, diagram.step))
    if diagram.working(tuple(s for _, s, _ in units.begins())):
        yield from first_failure(
            diagram, drawn_times(rng, 5_000, diagram.step), area=False
        )
    chain, together = diagram.chain(), {}
    for state, share in chain.long_run(diagram.step).items():
        if state in chain.index:
            up = diagram.up(state)
            together[up] = together.get(up, 0.0) + share

    def said():
        found = diagram.rbd().crew_states()
        shares = dict.fromkeys(together, 0.0)
        for k, share in enumerate(found.probabilities):
            up = (n for n in diagram.units if found.node_availability[n][k])
            shares[frozenset(up)] += share
        return np.array(list(shares.values()))

    if units.crews < len(units.names):
        yield Answer(
            "RepairableRBD.crew_states",
            said,
            np.array(list(together.values())),
        )


RUNS = 400


def some_hours(rng, step: float) -> Hours:
    """A day of one or two shifts, in whole steps."""
    day = round(24 / step)
    edges = np.sort(rng.choice(np.arange(day + 1), 4, replace=False))
    shifts = [(int(edges[0]), int(edges[1])), (int(edges[2]), int(edges[3]))]
    if rng.random() < 0.6:
        shifts = [(int(edges[0]), int(edges[-1]))]
    return Hours(day, tuple(shifts), bool(rng.random() < 0.5))


@drawn(HOW + "; each estimate held to its own standard error")
def crews_on_shifts(rng):
    """Units whose crews work shifts, with a delay or none, simulated over
    3,000 hours: how long the system and each unit is up, and at what
    times."""
    units = called(rng, most=3)
    # Often enough down for the simulations to say.
    fails = {name: 3 * rate for name, rate in units.fails.items()}
    kept = {"call": None, "own": None, "fails": fails}
    if rng.random() < 0.4:
        kept["delay"] = None
    units = Called(
        **{
            **{f: getattr(units, f) for f in Called.__dataclass_fields__},
            **kept,
            "hours": some_hours(rng, 1 / 4),
        }
    )
    diagram = with_crews(rng, units, 1 / 4)
    until = 12_000
    at_times = np.unique(rng.integers(1, until, 3))
    at = diagram.chain().follow(
        [*at_times, until], diagram.step, diagram.schedule(until)
    )
    if not often(RUNS * at.count("failures")[-1]):
        yield from crews_on_shifts(rng)  # draw another
        return
    run = functools.partial(
        diagram.rbd().availability,
        until * diagram.step,
        mc_samples=RUNS,
        seed=int(rng.integers(2**31)),
        state=diagram.state,
    )()
    yield estimated(
        "RepairableRBD.availability mean_availability_interval",
        run.mean_availability_interval(),
        1 - at.count("downtime")[-1] / (until * diagram.step),
    )
    down = at.probability(lambda state: not diagram.working(state))[:-1]
    for due, q in zip(at_times * diagram.step, down):
        if often(RUNS * min(q, 1 - q)):
            i = np.searchsorted(run.timeline, due, side="right") - 1
            yield Answer(
                "RepairableRBD.availability availability",
                run.availability[i],
                1 - q,
                standard_error=run.availability_se[i],
            )


# A demand that varies over time.

#: What each hour of a day asks for, from midnight, and the peak of each
#: day of a week, from Monday, in hundredths.
HOURLY = (70, 65, 60, 60, 55, 65, 75, 80, 85, 90, 90, 90)
HOURLY += (95, 95, 95, 100, 100, 100, 95, 90, 80, 75, 75, 70)
DAILY = (85, 100, 95, 85, 75, 60, 45)


@problem(
    "published: P. F. Albrecht, L. L. Garver, G. A. Jordan, A. D. Patton "
    "and P. R. Van Horne, Reliability Indexes for Power Systems, Electric "
    "Power Research Institute, EPRI EL-1773, March 1981, appendix B, "
    "tables B.1 to B.12"
)
def a_week_of_loads():
    """Three generating units of 100, 150 and 200 MW, out for 1%, 2% and 3%
    of the time in repairs of 2, 2 and 2.5 days, against the 168 hourly
    loads of a week that peaks at 400 MW: how many hours of the week are
    short on average, and of how much energy, in all and on each day."""
    units = {"A": (100, 1, 48), "B": (150, 2, 48), "C": (200, 3, 60)}
    rbd = RepairableRBD(
        [edge for name in units for edge in (("s", name), (name, "t"))],
        {
            name: a_component(out / (mended * (100 - out)), 1 / mended)
            for name, (_, out, mended) in units.items()
        },
        capacity={name: size for name, (size, _, _) in units.items()},
    )
    loads = [4 * day * hour / 100 for day in DAILY for hour in HOURLY]
    week = DemandSchedule(np.arange(168.0), loads, period=168.0)
    ever = functools.cache(lambda: rbd.delivery(week))
    said = "RepairableRBD.delivery"
    yield Answer(
        f"{said} time_short", lambda: 168 * ever().time_short, 3.803962
    )
    yield Answer(f"{said} shortfall", lambda: 168 * ever().shortfall, 228.4124)
    yield Answer(f"{said} demanded", lambda: 168 * ever().demanded, 42_619.0)
    # Each day alone, the units as they are in the long run.
    days = (
        (0.731986, 34.08158),
        (1.010788, 80.52168),
        (0.914552, 63.30018),
        (0.731986, 34.08158),
        (0.374414, 13.89716),
        (0.022902, 1.77767),
        (0.017334, 0.75254),
    )
    for k, (hours, energy) in enumerate(days):
        day = DemandSchedule(np.arange(24.0), loads[24 * k : 24 * k + 24])
        given = functools.cache(
            lambda day=day: rbd.delivery(day, 24.0, state="stationary")
        )
        yield Answer(
            f"{said} time_short", lambda given=given: given().time_short, hours
        )
        yield Answer(
            f"{said} shortfall", lambda given=given: given().shortfall, energy
        )


def a_demand(rng, step):
    """Up to five steps of a demand, which repeat every 40 to 4,000 hours or
    last: where each starts and what it asks for, and the period, or None.
    (The times are whole numbers of ``step``.)"""
    period = round(40 * 100 ** rng.random() / step)
    count = int(rng.integers(1, 6))
    later = rng.choice(np.arange(1, period), count - 1, replace=False)
    asked = rng.choice([0, 10, 20, 50, 75, 100, 140], count).tolist()
    if not any(asked):
        asked[0] = 30
    repeats = rng.random() < 0.7
    return [0, *sorted(later.tolist())], asked, period if repeats else None


def in_steps(starts, asked, period, until):
    """The steps of a demand up to ``until``: where each ends, and what it
    asks for."""
    steps = list(zip(starts, asked))
    if period is not None:
        cycles = range(until // period + 1)
        steps = [(c * period + at, ask) for c in cycles for at, ask in steps]
    steps = [(at, ask) for at, ask in steps if at < until]
    ends = [at for at, _ in steps[1:]] + [until]
    return ends, [ask for _, ask in steps]


@drawn(HOW + "; in each state, the lesser of what flows and what is asked")
def a_demand_that_varies(rng):
    """What a system delivers against a demand in steps, which may repeat,
    and how long and by how much it falls short: over windows and in the
    long run, worked out, and over a window simulated."""
    diagram = of_any_kind(rng)
    carrying = [name for name in diagram.units if rng.random() < 0.8]
    diagram.capacity = {
        name: a_capacity(rng) for name in carrying or diagram.units[:1]
    }
    rbd, state, step = diagram.rbd(), diagram.state, diagram.step
    starts, asked, period = a_demand(rng, step)
    demand = DemandSchedule(
        [step * at for at in starts], asked, period and step * period
    )

    def flows(state):
        return {("at", a): p for a, p in diagram.carried(state).items()}

    chain = diagram.chain(also=flows)
    amounts = sorted({a for s in chain.states for a in diagram.carried(s)})

    def over(until):
        """The time spent at each amount in each step of the demand."""
        ends, asks = in_steps(starts, asked, period, until)
        at = chain.follow([0, *ends], step, diagram.schedule(until))
        spent = [np.diff(at.count(("at", amount))) for amount in amounts]
        return right_of(amounts, asks, spent, until * step), at

    for t in sorted({int(t) for t in drawn_times(rng, FAR, step) if t}):
        right, _ = over(t)
        given = functools.cache(
            lambda t=t: rbd.delivery(demand, t * step, state=state)
        )
        yield from said_of_a_delivery(given, right)
    if diagram.period is None or period is None:
        ever = chain.long_run(
            step, diagram.period, diagram.schedule(diagram.period or 0)
        )
        lasts = np.diff([*starts, period]) / period if period else [1.0]
        asks = asked if period else asked[-1:]
        spent = [ever.get(("at", a), 0.0) * np.array(lasts) for a in amounts]
        yield from said_of_a_delivery(
            functools.cache(lambda: rbd.delivery(demand)),
            right_of(amounts, asks, spent, 1.0),
        )
    if diagram.steady:
        return  # (A simulation starts from given states.)
    until = round(5_000 / step)
    right, at = over(until)
    if often(RUNS * at.count("failures")[-1]):
        run = rbd.delivery(
            demand,
            until * step,
            state=state,
            method="simulate",
            mc_samples=RUNS,
            seed=int(rng.integers(2**31)),
        )
        yield from said_of_a_delivery(lambda: run, right, run.standard_errors)


def right_of(amounts, asks, spent, whole):
    """What a system delivers that is at ``amounts[i]`` for ``spent[i][k]``
    of a ``whole`` time while ``asks[k]`` is asked of it."""
    amount, ask = np.array(amounts)[:, None], np.array(asks, dtype=float)
    spent, short = np.array(spent), amount < ask
    right = {
        "delivered": np.sum(np.minimum(amount, ask) * spent),
        "shortfall": np.sum(np.where(short, ask - amount, 0.0) * spent),
        "time_short": np.sum(short * spent),
        "met": np.sum(~short * spent) / whole,
    }
    asked = right["delivered"] + right["shortfall"]
    if asked:
        right["delivered_fraction"] = right["delivered"] / asked
    return right


def said_of_a_delivery(given, right, errors=None):
    """What a ``Delivery`` says beside the ``right`` values; a simulated one
    by its own standard ``errors``, but for a value with none."""
    for name, value in right.items():
        error = errors and errors[name]
        if error is not None and error <= 1e-12 * abs(value):
            error = None
        yield Answer(
            f"RepairableRBD.delivery {name}",
            lambda name=name: getattr(given(), name),
            value,
            None,
            error,
        )
