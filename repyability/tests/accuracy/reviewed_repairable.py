"""Repairable systems as an independent review of this check found them
unwatched: started from what a component is known to be in now, over the
whole of the times promised, of lives that vary the most, with shares dead
on arrival in the nodes of several units, replaced by a measured level, and
simulated, whose standard errors are themselves measured.

Each right answer is a closed form, a renewal function by its own series,
or the chain of every state (``chain.Chain``) with its rules written out
here; none comes from the package."""

import copy
import dataclasses
import functools
import itertools
import math
from typing import Any, Dict, Hashable, Optional

import numpy as np
import surpyval as surv
from scipy import linalg, stats

from repyability import (
    MGL,
    BetaFactor,
    CCFGroup,
    NodeState,
    NonRepairable,
    Opportunities,
    Opportunity,
    RepairableRBD,
    Shocks,
)
from repyability.maintenance import AgePolicy, BlockPolicy, Prices, UnitPlan
from repyability.schedule import DutySchedule
from repyability.tests.accuracy import chains, repairable, shared
from repyability.tests.accuracy.chain import Chain, exponential
from repyability.tests.accuracy.crews_buffers import Called, Hours
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.engines import loops
from repyability.tests.accuracy.parts import (
    Alone,
    Crewed,
    Degrading,
    Diagram,
    Group,
    Inside,
    Judged,
    Markov,
    Struck,
    fixed,
    times_due,
)
from repyability.tests.accuracy.repairable import a_time, drawn_times
from repyability.tests.accuracy.shared import a_component, a_mean, steady
from repyability.tests.accuracy.standard import Answer, drawn, often, problem
from repyability.tests.accuracy.system_results import (
    carried,
    first_failure,
    followed,
    long_run,
    rates_of_change,
    whose_failures,
)
from repyability.tests.accuracy.systems import Stages, System, Unit
from repyability.tests.accuracy.unrepaired import shared_shares

HOW = repairable.HOW
SAID = "RepairableRBD."
ONE: list = [("s", "a"), ("a", "t")]
BESIDE: list = [*ONE, ("s", "b"), ("b", "t")]


def exponential_life(mean, **shares):
    return surv.Exponential.from_params([1 / mean], **shares)


# From what a component is known to be in now.


@dataclasses.dataclass(frozen=True)
class Now(Alone):
    """A unit as it is found at 0: up at its age, or down in a repair (or
    with ``maintained`` in a replacement) that has gone on for ``down_for``;
    its calendar's last date ``since`` steps before 0. One with hidden
    failures and up is known to have been so at its last test only, or when
    it was put into service, if since."""

    down_for: Optional[float] = None
    maintained: bool = False
    since: int = 0
    #: The length of a step.
    step: float = 1.0

    @property
    def state(self) -> NodeState:
        since: Any = {}
        if self.unit.replaced or self.unit.tested:
            since = {"since_scheduled": self.since * self.step}
        if self.down_for is None:
            return NodeState(age=self.unit.age, **since)
        return NodeState(
            alive=False,
            down_for=self.down_for,
            maintenance=self.maintained,
            **since,
        )

    def begins(self):
        unit = self.unit
        if self.down_for is not None:
            time: Any = unit.repair
            doing = "repair"
            if self.maintained:
                assert unit.replaced is not None
                time, doing = unit.replaced[1], "task"
            return [(c, (doing, s), {}) for c, s in time.begins(self.down_for)]
        up = super().begins()
        if not unit.tested or not unit.age:
            return up
        known = unit.age - min(unit.age, self.since * self.step)
        kept = unit.life.outlasts(unit.age) / unit.life.outlasts(known)
        return [
            *((kept * c, s, counts) for c, s, counts in up),
            (1 - kept, ("hidden", True), {}),
        ]

    def due(self, t):
        return super().due(t + self.since)

    def times(self, until):
        every = times_due(self.unit, until + self.since)
        return {t - self.since for t in every if t > self.since}


class Found(Diagram):
    """A diagram as it is found at 0. Planned work under way by then stopped
    it before 0, so is no outage of the time from now on."""

    def begins(self):
        return [
            (chance, state, counts | {"planned outages": 0.0})
            for chance, state, counts in super().begins()
        ]


def found_in_a_state(rng, step=1 / 4) -> Diagram:
    """One to three units, each replaced on dates, tested for hidden
    failures or neither, and each found up at an age or down for some time
    already."""
    names, edges, votes = shared.a_shape(rng, 1, 3)
    parts, tested = [], rng.random() < 0.3
    dates = max(8, int(a_mean(rng) * 10 ** rng.uniform(-0.7, 0.3) / step))
    for name in names:
        mean = a_mean(rng)
        life = a_time(rng, mean, 4, one=True)
        repair = a_time(rng, mean * 10 ** rng.uniform(-3, -0.5), 3, one=True)
        every = dates * int(rng.integers(1, 3))
        since, tests = 0, None
        replaced: Any = None
        if tested:
            time = None
            if rng.random() < 0.5:
                time = steady(1 / (every * step * 10 ** rng.uniform(-3, -1.5)))
            repair = steady(1 / (every * step * 10 ** rng.uniform(-3, -1)))
            tests = (every, every, time, 1.0, 1)
        elif rng.random() < 0.6:
            time = a_time(
                rng, every * step * 10 ** rng.uniform(-3, -1), 3, one=True
            )
            replaced = (every, time)
        if tests or replaced:
            since = int(rng.integers(1, every))
        unit = Unit(life, repair, replaced=replaced, tested=tests)
        if rng.random() < 0.5:
            maintained = bool(replaced and rng.random() < 0.6)
            time = replaced[1] if maintained else repair
            down_for = float(time.mean * rng.uniform(0.2, 1.5))
            part = Now(name, unit, False, down_for, maintained, since, step)
        else:
            age = float(mean * rng.uniform(0.05, 1.5))
            unit = dataclasses.replace(unit, age=age)
            part = Now(name, unit, since=since, step=step)
        parts.append(part)
    state = {part.name: part.state for part in parts}
    return Found(parts, edges, votes, step, state=state)


@drawn(HOW + ", from the state each is found in")
def units_as_they_are_found(rng):
    """Units up at an age or down for some time already, in a repair or in
    planned work, their dates or their tests under way: from now on."""
    diagram = found_in_a_state(rng)
    soon = np.exp(rng.uniform(0, np.log(200), 3)) / diagram.step
    times = np.union1d(
        drawn_times(rng, 10_000, diagram.step), soon.astype(int)
    )
    yield from shared.compared(diagram, times, long_run=False)


@problem(HOW + ", from the state it is found in")
def every_way_a_unit_is_found():
    """A unit of a life of three stages, alone: down for 30 hours already in
    a repair, or for 20 in its replacement; up at 700 hours, 300 past its
    last date or its last test; put in 200 hours ago, 300 past that test; or
    down for 30 in the repair of a failure that test found."""
    life = Stages(((1.0, 3, 3 / 900),))
    repair = Stages(((1.0, 2, 2 / 60),))
    takes = Stages(((1.0, 3, 3 / 36),))
    dates = Unit(life, repair, replaced=(500, takes))
    tests = Unit(life, repair, tested=(500, 500, steady(1 / 6), 1.0, 1))
    at_once = Unit(life, tested=(500, 500, None, 1.0, 1))
    steps = Unit(steady(1 / 900), tested=(500, 500, None, 1.0, 1))
    alone = Unit(life, repair)
    ages = dataclasses.replace
    for part in (
        Now("a", alone, down_for=30.0),
        Now("a", dates, down_for=30.0, since=300),
        Now("a", dates, down_for=20.0, maintained=True, since=300),
        Now("a", ages(dates, age=700.0), since=300),
        Now("a", tests, down_for=30.0, since=300),
        Now("a", ages(tests, age=700.0), since=300),
        Now("a", ages(tests, age=200.0), since=300),
        Now("a", ages(at_once, age=700.0), since=300),
        Now("a", ages(at_once, age=200.0), since=300),
        Now("a", ages(steps, age=700.0), since=300),
    ):
        diagram = Found([part], ONE, state={"a": part.state})
        times = [5, 40, 150, 199, 200, 210, 300, 800, 2000]
        yield from shared.compared(diagram, times, long_run=False)
        at = diagram.chain().follow([250], schedule=diagram.schedule(250))
        run = diagram.rbd().availability(
            250.0,
            mc_samples=1_000,
            seed=1,
            state=diagram.state,
            control_variate=False,
        )
        yield shared.estimated(
            SAID + "availability mean_availability",
            run.mean_availability_interval(),
            1 - at.count("downtime")[0] / 250,
        )


@problem("closed form: the first unit's chance of reaching each date")
def a_replacement_put_off():
    """A unit of a Weibull life at the age of 300 hours, replaced at 800 in
    a time that varies, 24 hours on average, and mended in no time: its next
    replacement is moved to 200 hours from now, or to 700."""
    life, takes, age, interval = (1000.0, 2.0), 24.0, 300.0, 800.0
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params(list(life)),
                "repairability": "instant",
                "preventive": {
                    "policy": "age",
                    "interval": interval,
                    "duration": exponential_life(takes),
                },
            }
        },
    )

    def reaches(x):
        return math.exp((age / life[0]) ** 2 - ((age + x) / life[0]) ** 2)

    for due in (200.0, 700.0):
        state = {"a": NodeState(age=age, due_in=due)}
        after = np.array([1.0, 12.0, 60.0])
        yield Answer(
            SAID + "point_unavailability",
            lambda due=due, state=state, after=after: rbd.point_unavailability(
                due + after, state=state
            ),
            reaches(due) * np.exp(-after / takes),
        )
        yield Answer(
            SAID + "expected_events node_preventive",
            lambda due=due, state=state: rbd.expected_events(
                due + 60.0, state=state
            ).node_preventive["a"],
            reaches(due),
        )
        # Simulated: up until it fails, from which it is as new.
        run = rbd.availability(
            due + 60.0,
            mc_samples=4_000,
            seed=1,
            state=state,
            control_variate=False,
        )
        yield shared.estimated(
            SAID + "availability mean_availability moved",
            run.mean_availability_interval(),
            1 - reaches(due) * takes * -math.expm1(-60 / takes) / (due + 60.0),
        )


@problem("closed form: a renewal process long under way fails at its rate")
def units_long_in_service():
    """Two units in parallel whose lives and repairs take stages, long in
    service at 0: from then on each is as often down, and fails as often,
    as on average."""
    times = {"a": (3, 1000.0, 2, 80.0), "b": (2, 600.0, 3, 45.0)}
    rbd = RepairableRBD(
        repairable.SHAPES["parallel"][1],
        {
            name: {
                "reliability": surv.Gamma.from_params([float(k), k / up]),
                "repairability": surv.Gamma.from_params([float(m), m / down]),
            }
            for name, (k, up, m, down) in times.items()
        },
    )
    q = {name: down / (up + down) for name, (_, up, _, down) in times.items()}
    often = {name: 1 / (up + down) for name, (_, up, _, down) in times.items()}
    t = np.array([1.0, 50.0, 2000.0])
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t, state="stationary"),
        np.full(3, q["a"] * q["b"]),
    )

    @functools.cache
    def events():
        return rbd.expected_events(t, state="stationary")

    for name in times:
        yield Answer(
            SAID + "expected_events node_failures",
            lambda name=name: events().node_failures[name],
            often[name] * t,
        )
    yield Answer(
        SAID + "expected_events system_failures",
        lambda: events().system_failures,
        (often["a"] * q["b"] + often["b"] * q["a"]) * t,
    )


@drawn(HOW)
def first_failures_from_an_age(rng):
    """The first failure of units that are not new: each of a life of a
    shape of its own, at an age."""
    names, edges, votes = shared.a_shape(rng, 1, 2)
    parts = []
    for name in names:
        mean = a_mean(rng)
        unit = Unit(
            a_time(rng, mean, 3, one=True),
            a_time(rng, mean * 10 ** rng.uniform(-3, -0.3), 2, one=True),
            age=float(mean * rng.uniform(0.1, 1.5)),
        )
        parts.append(Alone(name, unit))
    state = {part.name: NodeState(age=part.unit.age) for part in parts}
    diagram = Diagram(parts, edges, votes, 1 / 64, state=state)
    times = drawn_times(rng, 5_000, diagram.step)
    yield from first_failure(diagram, times, area=False)


@problem("closed form: a run of dead units, one at an instant")
def dead_units_mended_at_once():
    """A unit of a constant rate, three in ten of those put in dead on
    arrival, mended in no time: each time one is put in, so many more fail
    at that instant. And the same replaced on dates, in no time too."""
    rate, dead = 1 / 1000, 0.3
    unit = {
        "reliability": exponential_life(1 / rate, f0=dead),
        "repairability": "instant",
    }
    t = np.array([0.5, 20.0, 700.0, 5000.0])
    rbd = RepairableRBD(ONE, {"a": unit})
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(t).node_failures["a"],
        (dead + rate * t) / (1 - dead),
    )
    task = {"policy": "age", "interval": 600.0, "duration": "instant"}
    replaced = RepairableRBD(ONE, {"a": {**unit, "preventive": task}})
    # Failures at the constant rate, and the dead among all that are put in.
    lasts = math.exp(-rate * 600.0)
    due = 600.0 + 0.01
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: replaced.expected_events(due).node_failures["a"],
        (dead + rate * due + lasts * dead) / (1 - dead),
    )
    # And tested every 400 hours: one put in dead waits for the next test.
    # As often as a test finds one failed, one has failed since the last.
    every = 400.0
    tested = RepairableRBD(
        ONE, {"a": {**unit, "inspection": {"interval": every}}}
    )
    lasts = math.exp(-rate * every)
    finds = (1 - lasts) / (1 - dead * lasts)
    for method, right in (
        ("system_failure_frequency", finds / every),
        (
            "mean_unavailability",
            1 - (1 - finds * dead) * (1 - lasts) / (rate * every),
        ),
    ):
        yield Answer(SAID + method, getattr(tested, method), right)


@problem("closed form: up or in a repair, by whether it started")
def a_pump_that_may_not_start():
    """Two pumps called on at 0, which start nine times in ten and seven in
    ten, or are then in a repair: either is enough."""
    rates = {"a": (1 / 900, 1 / 40, 0.9), "b": (1 / 500, 1 / 15, 0.7)}
    rbd = RepairableRBD(
        repairable.SHAPES["parallel"][1],
        {n: a_component(up, down) for n, (up, down, _) in rates.items()},
    )
    state = {
        n: NodeState(start_probability=starts)
        for n, (_, _, starts) in rates.items()
    }
    t = np.array([0.0, 3.0, 40.0, 1000.0])
    q: Any = 1.0
    for fails, mended, starts in rates.values():
        ever = fails / (fails + mended)
        q = q * (ever + (1 - starts - ever) * np.exp(-(fails + mended) * t))
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t, state=state),
        q,
    )
    for name, (fails, mended, starts) in rates.items():
        yield Answer(
            SAID + "expected_events node_failures",
            lambda name=name: rbd.expected_events(
                800.0, state=state
            ).node_failures[name],
            starts * shared.failures_by(800.0, fails, mended)
            + (1 - starts) * shared.failures_by(800.0, fails, mended, True),
        )
    # Until both are down, of two alike: from both up, from one, or at once.
    fails, mended = 1 / 1000, 1 / 100
    alike = RepairableRBD(
        repairable.SHAPES["parallel"][1],
        dict.fromkeys("ab", a_component(fails, mended)),
    )
    both = (3 * fails + mended) / (2 * fails**2)
    yield Answer(
        SAID + "mean_time_to_first_failure",
        lambda: alike.mean_time_to_first_failure(state=state),
        0.9 * 0.7 * both + (0.9 * 0.3 + 0.1 * 0.7) * (both - 1 / (2 * fails)),
    )


@problem("closed form: each unit up or down, but for the days it is shut")
def a_line_shut_every_month():
    """Two units in series, up or in a repair whatever the site does, and a
    site shut for 36 hours of every 730, first at 200."""
    fails, mended = 1 / 400, 1 / 12
    period, first, shut = 730.0, 200.0, 36.0
    rbd = RepairableRBD(
        repairable.SHAPES["series"][1],
        dict.fromkeys("ab", a_component(fails, mended)),
        shutdowns={
            "month": {"period": period, "offset": first, "duration": shut}
        },
    )
    both = fails + mended
    q = fails / both

    def up(t):
        return (1 - q * -np.expm1(-both * t)) ** 2

    def up_for(a, b):
        """The integral of ``up`` from ``a`` to ``b``."""

        def by(t):
            return (
                (1 - q) ** 2 * t
                - 2 * (1 - q) * q * math.exp(-both * t) / both
                - q**2 * math.exp(-2 * both * t) / (2 * both)
            )

        return by(b) - by(a)

    t = np.array([100.0, 200.0, 220.0, 236.0, 950.0, 1000.0])
    is_shut = np.array([False, True, True, False, True, False])
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        np.where(is_shut, 1.0, 1 - up(t)),
    )
    down = 1000.0 - up_for(0, 200) - up_for(236, 930) - up_for(966, 1000)
    yield Answer(
        SAID + "mission_unavailability",
        lambda: rbd.mission_unavailability(1000.0),
        down / 1000.0,
    )
    yield Answer(
        SAID + "mean_unavailability",
        rbd.mean_unavailability,
        1 - (1 - shut / period) * (1 - q) ** 2,
    )


@problem("closed form: up or in a repair, begun again at the upgrade")
def a_better_pump_from_a_date():
    """A pump that fails every 300 hours, and one that fails every 2,000 put
    in its place after 1,000: how likely it is to be down, before and
    after."""
    fails, better, mended, at = 1 / 300, 1 / 2000, 1 / 25, 1000.0
    unit = a_component(fails, mended)
    unit["upgrade"] = {"at": at, "reliability": exponential_life(1 / better)}
    rbd = RepairableRBD(ONE, {"a": unit})

    def down(rate, since, first):
        """After ``since`` at a rate, from down with the chance ``first``."""
        ever = rate / (rate + mended)
        return ever + (first - ever) * np.exp(-(rate + mended) * since)

    before = down(fails, at, 0.0)
    t = np.array([10.0, 500.0, 1001.0, 1050.0, 3000.0])
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        np.where(t < at, down(fails, t, 0.0), down(better, t - at, before)),
    )
    # Its failures: at each rate, while it is up.
    both = better + mended
    late = 2000.0
    ever = better / both
    passed = (1 - ever) * late + (before - ever) * math.expm1(
        -both * late
    ) / both
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(at + late).node_failures["a"],
        shared.failures_by(at, fails, mended) + better * passed,
    )


@problem("closed form: a unit mended as it was fails at its hazard")
def a_pump_mended_as_it_was():
    """A Weibull life of shape 2.5 whose failures are mended in no time and
    leave the unit as old as it was: its failures by a time are its
    cumulative hazard."""
    scale, shape = 1000.0, 2.5
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": "instant",
                "repair": {"model": "kijima1", "q": 1.0},
            }
        },
    )
    t = np.array([50.0, 800.0, 3000.0])
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(t).node_failures["a"],
        (t / scale) ** shape,
    )


@problem("closed form: renewals by the Weibull life's own series")
def on_its_calendar_long_since():
    """A unit replaced every 900 hours in no time, and mended in no time,
    long in service and 250 hours past its last replacement: its failures
    from now on."""
    scale, shape, every, since = 1000.0, 2.0, 900.0, 250.0
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": "instant",
                "preventive": {
                    "policy": "block",
                    "interval": every,
                    "duration": "instant",
                },
            }
        },
    )
    state = {"a": NodeState(stationary=True, since_scheduled=since)}
    renewals = weibull_renewals(shape)

    def by(x):
        """Its failures by ``x`` after a replacement."""
        whole, part = divmod(x, every)
        return whole * renewals(every / scale) + renewals(part / scale)

    t = np.array([100.0, 649.0, 1000.0, 3000.0])
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(t, state=state).node_failures["a"],
        [by(x + since) - by(since) for x in t],
    )


@drawn(HOW)
def tests_that_miss_failures(rng):
    """Units of constant rates, tested in no time by tests that miss a share
    of the failures but for a full one now and then, and mended at once."""
    names, edges, votes = shared.a_shape(rng, 1, 3)
    every = max(20, int(a_mean(rng) * 10 ** rng.uniform(-1.5, 0.3)))
    parts = []
    for i, name in enumerate(names):
        first = every * (i + 1) // len(names)
        if rng.random() < 0.5:
            first = every
        found, full = float(rng.uniform(0.2, 0.95)), int(rng.integers(2, 6))
        tested = (every, first, None, found, full)
        unit = Unit(steady(1 / a_mean(rng)), tested=tested)
        parts.append(Alone(name, unit))
    diagram = Diagram(parts, edges, votes)
    times = repairable.and_after_tests(
        rng, drawn_times(rng, 20_000, 1), (every, every)
    )
    yield from shared.compared(diagram, times)


@problem("closed form: the timeline, by hand")
def what_falls_at_one_instant():
    """A unit that lasts just as long as the time between its tests, and one
    that lasts just to the age it is replaced at: a failure is taken before
    what is due at its instant, so the test finds it, and the replacement is
    one of a failed unit. Simulated."""
    runs: Any = {"mc_samples": 2, "seed": 1}
    # It fails at 100, is found then and back at 110; fails at 210, is found
    # at 300 and back at 310; and so on every 200 hours.
    tested = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": fixed(100.0),
                "repairability": fixed(10.0),
                "inspection": {"interval": 100.0},
            }
        },
    )
    run = tested.availability(1110.0, control_variate=False, **runs)
    yield Answer(
        SAID + "availability mean_availability",
        run.mean_availability,
        1 - (10 + 5 * 100) / 1110,
    )
    # It fails at 100 and at every 130 after.
    replaced = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": fixed(100.0),
                "repairability": fixed(30.0),
                "preventive": {
                    "policy": "age",
                    "interval": 100.0,
                    "duration": fixed(5.0),
                },
            }
        },
    )
    run = replaced.availability(1300.0, control_variate=False, **runs)
    yield Answer(
        SAID + "availability mean_availability",
        run.mean_availability,
        100 / 130,
    )


@drawn(HOW + ", from the state each is found in; simulated")
def simulated_as_they_are_found(rng):
    """Units as they are found, up at an age or down for some time already,
    in series, their dates or tests under way, or tested units that a common
    cause may have failed unseen since: how long they are up, simulated from
    now on."""
    found, up = rng.random() < 0.5, 0.0
    # Seldom enough up, or down, a few hundred simulations say nothing.
    while not 0.02 < up < 0.98:
        if found:
            diagram = found_in_a_state(rng)
        else:
            diagram, _, _ = shared.tested_with_common_causes(rng)
        diagram = Diagram(
            diagram.parts,
            list(itertools.pairwise(["s", *diagram.units, "t"])),
            step=diagram.step,
            options=diagram.options,
            state=diagram.state,
        )
        steps = round(float(rng.uniform(300, 1500)) / diagram.step)
        at = diagram.chain().follow(
            [steps], diagram.step, diagram.schedule(steps)
        )
        until = steps * diagram.step
        if diagram.state:
            up = 1 - at.count("downtime")[0] / until
    run = diagram.rbd().availability(
        until,
        mc_samples=600,
        seed=int(rng.integers(2**31)),
        state=diagram.state,
        control_variate=False,
    )
    yield shared.estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        up,
    )


@problem(HOW + ", from its last test on")
def a_pair_a_cause_may_have_failed_unseen():
    """Two units in parallel, last tested 300 hours ago and next in 200,
    nine failures in ten of a cause that fails both: worked out and
    simulated from now."""
    rate, share, since, every = 1 / 1000, 0.9, 300, 500

    def unit(own, first):
        tested = (every, first, None, 1.0, 1)
        return Unit(steady(own), steady(1 / 20), tested=tested)

    group = Struck(
        dict.fromkeys("ab", unit((1 - share) * rate, every - since)),
        ((share * rate, ("a", "b")),),
        dict.fromkeys("ab", unit(rate, every)),
        dict.fromkeys("ab", float(since)),
    )
    now = NodeState(age=700.0, since_scheduled=float(since))
    diagram = Diagram(
        [group],
        repairable.SHAPES["parallel"][1],
        options={"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(share))]},
        state={"a": now, "b": now},
    )
    times = [1, 150, 250, 1000]
    yield from shared.compared(diagram, times, long_run=False)
    down = diagram.chain().follow([250], schedule=diagram.schedule(250))
    run = diagram.rbd().availability(
        250.0,
        mc_samples=2_000,
        seed=1,
        state=diagram.state,
        control_variate=False,
    )
    yield shared.estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        1 - down.count("downtime")[0] / 250,
    )


@problem("closed form: the first unit's life, given its age or its level")
def a_unit_of_a_life_of_its_own():
    """A unit whose own life is known apart from the others', and one whose
    wear has been measured, each out for 1,000 hours once it fails."""
    from surpyval.degradation import GammaProcessModel

    t = np.array([5.0, 100.0, 600.0, 999.0])

    def asked(life, state):
        rbd = RepairableRBD(
            ONE, {"a": {"reliability": life, "repairability": fixed(1000.0)}}
        )
        return lambda: rbd.point_unavailability(t, state={"a": state})

    age, scale, shape = 400.0, 900.0, 1.8
    own = NodeState(age=age, model=surv.Weibull.from_params([scale, shape]))
    yield Answer(
        SAID + "point_unavailability",
        asked(surv.Weibull.from_params([3000.0, 2.5]), own),
        -np.expm1((age / scale) ** shape - ((age + t) / scale) ** shape),
    )
    # It rises by gamma amounts, of a shape of 0.01 an hour, from 6 to 10.
    wears = GammaProcessModel(alpha=0.01, beta=1.0, threshold=10.0)
    yield Answer(
        SAID + "point_unavailability",
        asked(wears, NodeState(age=age, level=6.0)),
        [
            float(mpmath.gammainc(0.01 * x, 4.0, mpmath.inf, regularized=True))
            for x in t
        ],
    )


@problem(HOW)
def what_a_plan_leaves_unplanned():
    """A unit replaced every 400 hours, in 12 on average, whose repairs take
    50, beside another: how much of the system's downtime is planned and how
    much is not, in the long run and over 5,000 hours."""
    planned = Unit(
        Stages(((1.0, 2, 2 / 700),)),
        steady(1 / 50),
        replaced=(400, steady(1 / 12)),
    )
    other = Unit(steady(1 / 2000), steady(1 / 30))
    diagram = Diagram(
        [Alone("a", planned), Alone("b", other)],
        repairable.SHAPES["series"][1],
    )
    rbd, chain = diagram.rbd(), diagram.chain()
    ever = chain.long_run(1.0, 400, diagram.schedule(400))
    at = chain.follow([5000], schedule=diagram.schedule(5000))
    for name, given, values in (
        ("", functools.cache(rbd.maintenance_effect), ever),
        (
            " window",
            functools.partial(rbd.maintenance_effect, 5000.0),
            {
                count: at.count(count)[0]
                for count in ("downtime", "planned downtime")
            },
        ),
    ):
        down, meant = values["downtime"], values["planned downtime"]
        for field, right in (
            ("system_planned_downtime", meant),
            ("system_unplanned_downtime", down - meant),
        ):
            yield Answer(
                f"{SAID}maintenance_effect {field}{name}",
                lambda given=given, field=field: getattr(given(), field),
                right,
            )


@problem(HOW + "; in each state, the least that a cut can carry")
def a_station_beside_a_crew():
    """Two pipes that share one crew, beside a station of two pumps, each
    way with a capacity of its own: how much the two ways carry."""
    station = Diagram(
        [Alone(n, Unit(steady(1 / 300), steady(1 / 40))) for n in "ab"],
        repairable.SHAPES["series"][1],
        step=1 / 4,
    )
    rates: Any = {"p": 1 / 400, "q": 1 / 250}
    pipes = Crewed(
        ("p", "q"),
        tuple((rate, (name,)) for name, rate in rates.items()),
        {"p": 1 / 30, "q": 1 / 60},
        1,
        rates=rates,
    )
    edges = [("s", "in"), ("in", "t"), ("s", "p"), ("s", "q")]
    diagram = Diagram(
        [Inside("in", station), pipes],
        [*edges, ("p", "t"), ("q", "t")],
        step=1 / 4,
        options={"repair_crews": 1},
        capacity={"in": 60.0, "p": 30.0, "q": 50.0},
    )
    rbd, times = diagram.rbd(), [40, 400, 8000]
    t = np.array(times) / 4
    for name, given, when in (
        ("point_capacity", functools.partial(rbd.point_capacity, t), "x"),
        (
            "mission_capacity",
            functools.partial(rbd.mission_capacity, t),
            "window",
        ),
    ):
        part = followed(diagram, diagram.carried, when, times)
        yield from carried(name, functools.cache(given), diagram, part)


@problem(HOW + "; simulated")
def a_node_that_starts_in_either_state():
    """A node of three states that starts degraded as often as not,
    simulated over 60 hours."""
    rates: Any = {
        ("good", "worn"): 1 / 500,
        ("worn", "failed"): 1 / 40,
        ("failed", "good"): 1 / 100,
    }
    node = Markov(
        "a",
        rates,
        frozenset(["good", "worn"]),
        {"good": 0.5, "worn": 0.5},
    )
    diagram = Diagram([node], ONE)
    at = diagram.chain().follow([60])
    run = diagram.rbd().availability(
        60.0, mc_samples=2_000, seed=1, control_variate=False
    )
    yield shared.estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        1 - at.count("downtime")[0] / 60,
    )


@problem(HOW + "; by the spread of the runs")
def failures_given_a_group_s_history():
    """How often a system fails, of the runs that simulate one of its nodes
    and work out the rest."""
    diagram, until = two_warm_spares(), 400.0
    right = diagram.chain().follow([until]).count("failures")[0]
    rbd = diagram.rbd()
    found = [
        rbd.availability(
            until, mc_samples=200, seed=n, conditional=True
        ).system_failures
        / 200
        for n in range(60)
    ]
    yield Answer(
        SAID + "availability system_failures conditional",
        float(np.mean(found)),
        right,
        standard_error=float(np.std(found, ddof=1)) / math.sqrt(len(found)),
    )


@problem(HOW)
def a_switch_that_may_fail_and_two_crews():
    """A unit and its cold spare, of lives and repairs in stages, a switch
    that works seven times in ten and a crew for each: in the long run."""
    pair = Group(
        "a",
        Stages(((1.0, 3, 3 / 1000),)),
        Stages(((1.0, 2, 2 / 100),)),
        2,
        switching=0.7,
    )
    diagram = Diagram([pair], ONE)
    yield from long_run(diagram.rbd(), diagram, {})


@problem(HOW)
def replacements_that_take_most_of_the_interval():
    """A unit inspected every 400 hours and replaced, in just 300 hours, if
    it is then more than 450 old: a new one is 100 old at the next."""
    unit = Unit(
        Stages(((1.0, 3, 3 / 900),)),
        steady(1 / 50),
        on_condition=(400, 450, 300),
    )
    system = System({"a": unit}, ONE)
    yield from repairable.compared(system, [0, 500, 1250, 1500, 9000])


@drawn("closed form: a sum over the tests a unit is found up at")
def a_guaranteed_life_tested(rng):
    """Units guaranteed for a time, often a whole number of tests, whose
    failures then come early, tested and renewed in no time: how often one
    fails in the long run, and how often two beside each other, tested
    together, are both down."""
    every = float(rng.choice([50, 168, 400]))
    parts, found, means = {}, [], []
    for name in "ab":
        scale, shape = 1000.0, float(rng.uniform(0.45, 0.95))
        safe = every * float(rng.choice([1, 2, 5, rng.uniform(0.1, 3)]))
        parts[name] = {
            "reliability": surv.Weibull.from_params(
                [scale, shape], gamma=safe
            ),
            "repairability": "instant",
            "inspection": {"interval": every},
        }
        # A unit lasts a test more for each that finds it up.
        last = safe + scale * 40 ** (1 / shape)
        ages = np.maximum(np.arange(every, last, every) - safe, 0.0)
        found.append(1 / (1 + np.exp(-((ages / scale) ** shape)).sum()))
        means.append(safe + scale * math.gamma(1 + 1 / shape))
    one = RepairableRBD(ONE, {"a": parts["a"]})
    often = found[0] / every
    for method, right in (
        ("system_failure_frequency", often),
        ("mean_time_between_failures", 1 / often),
        ("mean_up_time", means[0]),
    ):
        yield Answer(SAID + method, getattr(one, method), right)
    # Both are down from the second failure between two tests to the next.
    both = RepairableRBD(BESIDE, parts)
    yield Answer(
        SAID + "system_failure_frequency",
        both.system_failure_frequency,
        found[0] * found[1] / every,
    )


# The ends of the range.


@problem(HOW)
def planned_work_that_takes_minutes():
    """A unit replaced every 400 hours, in 3 minutes on average, whose
    repairs take 200 hours: the little of its downtime that is planned,
    measured by itself."""
    unit = Unit(
        Stages(((1.0, 2, 2 / 900),)),
        steady(1 / 200),
        replaced=(400, steady(20.0)),
    )
    diagram = Diagram([Alone("a", unit)], ONE)
    times = np.array([401, 1000, 5000])
    at = diagram.chain().follow(times, schedule=diagram.schedule(5000))
    yield Answer(
        SAID + "expected_events system_planned_downtime",
        lambda: diagram.rbd()
        .expected_events(times.astype(float))
        .system_planned_downtime,
        at.count("planned downtime"),
    )


@problem("closed form: one unit's life, then its repair")
def soon_after_a_guaranteed_life():
    """Units guaranteed for 900 hours that then fail every 1,000, and are
    back in half an hour: how likely one is to be down from minutes after
    its guarantee on, before another can have run out."""
    safe, life, repair = 900.0, 1000.0, 0.5
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": exponential_life(life, gamma=safe),
                "repairability": exponential_life(repair),
            }
        },
    )
    s = np.array([0.05, 0.2, 1.0, 3.0, 50.0, 800.0])
    fast, slow = 1 / repair, 1 / life
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(safe + s),
        slow
        / (fast - slow)
        * np.exp(-slow * s)
        * -np.expm1(-(fast - slow) * s),
    )


@drawn(HOW)
def to_a_hundred_lives(rng):
    """Systems of every kind, asked of times up to a hundred mean lives."""
    make = (
        shared.crewed,
        shared.with_common_causes,
        shared.with_spares,
        shared.with_a_pair,
        shared.with_a_degrading_unit,
        found_in_a_state,
    )[rng.integers(6)]
    diagram = make(rng)
    # The longest mean life any of these draws.
    longest = 100 * 1000 * math.e
    late = (longest * rng.uniform(0.5, 1.0, 2) / diagram.step).astype(int)
    times = np.union1d(drawn_times(rng, longest, diagram.step), late)
    yield from shared.compared(diagram, times, long_run=False)


@functools.cache
def weibull_renewals(shape: float, terms: int = 400):
    """The expected renewals by ``t`` (in scales) of a Weibull life of this
    shape: Smith and Leadbetter's power series in ``t ** shape``, whose
    digits lost to its alternating signs are kept."""
    with mpmath.workdps(400):
        b = mpmath.mpf(shape)
        gammas = [
            mpmath.gamma(n * b + 1) / mpmath.factorial(n)
            for n in range(terms + 1)
        ]
        A = [mpmath.mpf(0)]
        for n in range(1, terms + 1):
            A.append(
                gammas[n]
                - mpmath.fsum(gammas[j] * A[n - j] for j in range(1, n))
            )
        each = [
            (-1) ** (n - 1) * A[n] / mpmath.gamma(n * b + 1)
            for n in range(1, terms + 1)
        ]

    def renewals(t: float) -> float:
        with mpmath.workdps(400):
            x = mpmath.mpf(t) ** b
            powers = [a * x**n for n, a in enumerate(each, 1)]
            total = mpmath.fsum(powers)
            assert abs(powers[-1]) < 1e-12 * abs(total)
            return float(total)

    return renewals


def weibull_shape(spread: float) -> float:
    """The shape of a Weibull life of this spread."""
    with mpmath.workdps(20):
        return float(
            mpmath.findroot(
                lambda b: mpmath.gamma(1 + 2 / b)
                / mpmath.gamma(1 + 1 / b) ** 2
                - 1
                - mpmath.mpf(spread) ** 2,
                spread**-1.0,
            )
        )


@drawn(
    "published: W. L. Smith and M. R. Leadbetter, 'On the Renewal Function "
    "for the Weibull Distribution', Technometrics 5(3), 1963, 393-396: its "
    "series, in 400 digits"
)
def early_failures_replaced_on_dates(rng):
    """A unit whose Weibull life varies up to three times its mean, mended
    in no time, and replaced on dates in no time: how often it fails."""
    spread = float(np.exp(rng.uniform(np.log(0.5), np.log(3.0))))
    shape, scale = weibull_shape(spread), 1000.0
    mean = scale * math.gamma(1 + 1 / shape)
    renewals = weibull_renewals(shape)
    every = float(mean * 10 ** rng.uniform(-2, 0))
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": "instant",
                "preventive": {
                    "policy": "block",
                    "interval": every,
                    "duration": "instant",
                },
            }
        },
    )
    n = rng.integers(0, 40, 4)
    part = rng.uniform(0.02, 0.98, 4)
    whole = renewals(every / scale)
    right = [k * whole + renewals(s * every / scale) for k, s in zip(n, part)]
    t = (n + part) * every
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(t).node_failures["a"],
        right,
    )
    yield Answer(
        SAID + "node_action_rates",
        lambda: rbd.node_action_rates()["a"].corrective,
        whole / every,
    )


@problem("closed form: up, or in its replacement, from one date to the next")
def a_replacement_as_long_as_its_interval():
    """A unit mended in no time and replaced every 200 hours, which takes
    200 hours: back just after the next date is taken, it misses that one,
    so it is up and down in turn, 200 hours each."""
    T, shape, scale = 200.0, 2.0, 1000.0
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": "instant",
                "preventive": {
                    "policy": "block",
                    "interval": T,
                    "duration": fixed(T),
                },
            }
        },
    )
    run = rbd.availability(5 * T, mc_samples=4, seed=1, control_variate=False)
    yield Answer(
        SAID + "availability mean_availability", run.mean_availability, 3 / 5
    )
    t = np.array([100.0, 300.0, 450.0, 1050.0, 1999.0])
    for field, right in (
        ("node_downtime", [0.0, 100.0, 200.0, 450.0, 999.0]),
        ("node_preventive", [0.0, 1.0, 1.0, 3.0, 5.0]),
    ):
        yield Answer(
            f"{SAID}expected_events {field}",
            lambda field=field: getattr(rbd.expected_events(t), field)["a"],
            right,
        )
    yield Answer(SAID + "mean_unavailability", rbd.mean_unavailability, 0.5)
    yield Answer(
        SAID + "node_action_rates",
        lambda: rbd.node_action_rates()["a"].corrective,
        weibull_renewals(shape)(T / scale) / (2 * T),
    )


@problem("closed form: no unit has failed or been replaced before the date")
def at_an_inspection_s_own_date():
    """A unit inspected every 0.7 years and replaced, in 0.14 on average, if
    it is too likely to fail before the next inspection: asked at one date
    alone, which a computer rounds. New units are kept through the first
    two inspections and all replaced at the third."""
    T, shape, scale, takes = 0.7, 3.0, 6.0, 0.14
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": "instant",
                "preventive": {
                    "policy": "condition",
                    "interval": T,
                    "threshold": 0.05,
                    "duration": exponential_life(takes),
                },
            }
        },
    )

    def hazard(x):
        return (x / scale) ** shape

    # Kept at one interval old, and replaced at three, for its chance of
    # failing in the next. (At two: 1 - exp(-19 (T / 6) ** 3) is 0.030.)
    for n, kept in ((1, True), (2, True), (3, False)):
        next_one = hazard((n + 1) * T) - hazard(n * T)
        assert (-math.expm1(-next_one) <= 0.05) == kept
    # A unit that fails before the third inspection leaves one too young at
    # it, but for the few in 100,000 that fail in their first hours.
    fails = weibull_renewals(shape)
    due = math.exp(-hazard(3 * T))
    assert -math.expm1(-(hazard(3 * T) - hazard(2 * T))) <= 0.05
    for when in (1, 2, 3):
        yield Answer(
            SAID + "point_unavailability",
            lambda when=when: rbd.point_unavailability(when * T),
            due * (when == 3),
        )
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(3 * T).node_failures["a"],
        fails(3 * T / scale),
    )


# In the nodes of several units, and by a measured level.


@drawn("closed form: the balance of the pair's three states, by hand")
def spares_dead_on_arrival(rng):
    """A unit and its spare, cold or warm, a share of all units put in dead
    on arrival, and one crew: how often both are down in the long run. A
    dead unit fails as it is put in service (a warm spare, as it is put on
    standby)."""
    mean, dead = a_mean(rng), float(rng.uniform(0.02, 0.5))
    repair = mean * 10 ** rng.uniform(-3, 0)
    warm = float(rng.uniform(0.1, 1)) if rng.random() < 0.5 else 0.0
    fails, mended, good = 1 / mean, 1 / repair, 1 - dead
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": exponential_life(mean, f0=dead),
                "repairability": exponential_life(repair),
                "standby": {"units": 2, "k": 1, "dormancy_factor": warm},
            }
        },
        repair_crews=1,
    )
    # A unit up and its spare ready; the spare in its repair; both failed.
    if warm:
        # A repaired unit joins the pair if it is good, and is else mended
        # again; one failure of a ready pair leaves the other unit good.
        ready = mended * good / (fails * (1 + warm))
        last = fails / (mended * good)
        stops = fails + last * mended * dead
    else:
        # The spare is found dead as it is switched in, one unit then
        # mended first and the other after it.
        ready = mended / fails
        last = (fails + ready * fails * dead) / (mended * good)
        stops = fails + ready * fails * dead + last * mended * dead
    total = ready + 1 + last
    for method, right in (
        ("mean_unavailability", last / total),
        ("system_failure_frequency", stops / total),
    ):
        yield Answer(SAID + method, getattr(rbd, method), right)


@problem("closed form: Erlang's stages, the pair followed by hand from 0")
def a_pair_with_a_dead_unit_at_first():
    """A cold pair of exponential units, a third dead on arrival, and one
    crew: how likely it is to be down in its first hours."""
    fails, mended, dead = 1 / 400, 1 / 30, 0.3
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": exponential_life(1 / fails, f0=dead),
                "repairability": exponential_life(1 / mended),
                "standby": {"units": 2, "k": 1},
            }
        },
        repair_crews=1,
    )

    def moves(state):
        """By how many units are not failed."""
        if state == 2:
            yield fails * (1 - dead), 1, {}
            yield fails * dead, 0, {}
        elif state == 1:
            yield fails, 0, {}
            yield mended, 2, {}
        else:
            yield mended * (1 - dead), 1, {}

    # The first dead, its spare is switched in, and may be dead too.
    start: Dict[Hashable, float] = {
        2: 1 - dead,
        1: dead * (1 - dead),
        0: dead**2,
    }
    chain = Chain(start, moves, lambda s: {"down": float(s == 0)})
    times = [1, 64, 640, 6400, 64_000]
    at = chain.follow(times, 1 / 64)
    t = np.array(times) / 64
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        at.probability(lambda s: s == 0),
    )
    yield Answer(
        SAID + "mission_unavailability",
        lambda: rbd.mission_unavailability(t),
        at.count("down") / t,
    )


@drawn(
    "closed form: a gamma process whose shape grows by one an inspection "
    "rises by an exponential amount from each to the next, so its levels "
    "there are a Poisson process's points"
)
def replaced_by_a_measured_level(rng):
    """A unit whose level is measured at every inspection, and that is
    replaced at once if it is past a limit; one that fails is not back
    within the time asked about."""
    from surpyval.degradation import GammaProcessModel

    T = float(rng.uniform(50, 200))
    # In mean rises: how far it fails, and how far it is replaced.
    fails = float(rng.uniform(6, 12))
    limit = float(fails * rng.uniform(0.4, 0.95))
    rise = float(10 ** rng.uniform(-1, 1))
    last = int(fails) + 1
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": GammaProcessModel(
                    alpha=1 / T, beta=1 / rise, threshold=fails * rise
                ),
                "repairability": fixed(last * T),
                "preventive": {
                    "policy": "condition",
                    "interval": T,
                    "level": limit * rise,
                    "duration": "instant",
                },
            }
        },
    )
    # The inspections a new unit takes to pass the limit: one, and one for
    # each point below it. It then has failed if it is as far as that too.
    failed = math.exp(limit - fails)
    passes = [0.0] + [
        math.exp(-limit) * limit**j / math.factorial(j) for j in range(last)
    ]
    new = [1.0]
    for n in range(1, last):
        new.append(
            sum(new[n - j] * passes[j] for j in range(1, n + 1)) * (1 - failed)
        )
    lost = np.cumsum(
        [
            sum(new[n - j] * passes[j] for j in range(1, n + 1)) * failed
            for n in range(last)
        ]
    )
    at = np.arange(1, last)
    t = (at + 1e-6) * T

    @functools.cache
    def events():
        return rbd.expected_events(t)

    yield Answer(
        SAID + "expected_events node_preventive",
        lambda: events().node_preventive["a"],
        np.cumsum(new)[at] - 1,
    )
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: events().node_failures["a"],
        lost[at],
        size=lost[at] + 1e-6,
    )
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(at * T),
        lost[at],
    )
    # Simulated: the chance that it has failed by the last of them.
    chance, runs = lost[at[-1]], 500
    if often(runs * min(chance, 1 - chance)):
        run = rbd.availability(
            t[-1],
            mc_samples=runs,
            seed=int(rng.integers(2**31)),
            control_variate=False,
        )
        yield Answer(
            SAID + "availability system_failures by level",
            run.system_failures / runs,
            chance,
            standard_error=math.sqrt(chance * (1 - chance) / runs),
        )


# Results that had no problem of their own.


@drawn(HOW + ", the failures it makes in each")
def how_often_at_each_time(rng):
    """How often a system fails at each time, per unit of time, and that
    given that it is up (``vesely_rate``)."""
    make = (shared.crewed, shared.with_common_causes, shared.with_spares)
    if rng.random() < 0.5:
        names, edges, votes = shared.a_shape(rng, 1, 3)
        parts = []
        for name in names:
            mean = a_mean(rng)
            repair = mean * 10 ** rng.uniform(-3, -0.3)
            unit = Unit(a_time(rng, mean, 3), a_time(rng, repair, 2))
            parts.append(Alone(name, unit))
        diagram = Diagram(parts, edges, votes, 1 / 64)
    else:
        diagram = make[rng.integers(3)](rng)
    rbd, chain = diagram.rbd(), diagram.chain()
    times = drawn_times(rng, 10_000, diagram.step)
    times = times[times > 0]
    n = len(chain.states)
    rows = chain.follow(times, diagram.step).rows[:, :n]
    fails = chain.rates[:n, n + chain.names["failures"]]
    up = np.array([diagram.working(s) for s in chain.states], dtype=float)
    t, state = times * diagram.step, diagram.state
    yield Answer(
        SAID + "failure_frequency",
        lambda: rbd.failure_frequency(t, state=state),
        rows @ fails,
    )
    yield Answer(
        SAID + "vesely_rate x",
        lambda: rbd.vesely_rate(x=t, state=state),
        rows @ fails / (rows @ up),
    )
    ever = chain.long_run(diagram.step)
    working = math.fsum(ever[s] for s in chain.states if diagram.working(s))
    yield Answer(
        SAID + "vesely_rate", rbd.vesely_rate, ever["failures"] / working
    )


@problem("closed form: the best interval by its first-order condition")
def how_often_to_test_a_pair():
    """A valve whose failures are hidden, at 40 a test and 2 an hour of
    downtime, renewed in no time: the cost of the interval chosen is the
    least there is."""
    rate, test, hour = 1 / 8000, 40.0, 2.0
    unit = {
        "reliability": exponential_life(1 / rate),
        "repairability": "instant",
        "inspection": {"interval": 1000.0, "cost": test},
    }
    rbd = RepairableRBD(ONE, {"a": unit}, downtime_cost_rate=hour)

    def cost(T):
        return test / T + hour * (1 + np.expm1(-rate * T) / (rate * T))

    # Where it is flat: 1 - (1 + x) exp(-x) = test rate / hour.
    low, high = 1e-6, 50.0
    for _ in range(200):
        x = 0.5 * (low + high)
        if 1 - (1 + x) * math.exp(-x) < test * rate / hour:
            low = x
        else:
            high = x
    best = cost(low / rate)
    plan = functools.cache(rbd.optimal_inspection_intervals)
    yield Answer(
        SAID + "optimal_inspection_intervals achieved",
        lambda: cost(plan().intervals["a"]),
        best,
    )
    yield Answer(
        SAID + "optimal_inspection_intervals cost_rate",
        lambda: plan().cost_rate,
        best,
    )


@problem("closed form: the mean over the lives that may be")
def one_of_three_lives():
    """A unit whose mean life is 500, 1,000 or 2,000 hours, each as likely:
    how often it is up, on average over them, in the long run, at a time and
    over a time, and what it costs; by its draws' own error."""
    mended, price, draws = 1 / 100, 7.0, 400
    lives = [500.0, 1000.0, 2000.0]
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": exponential_life(1000.0),
                "repairability": exponential_life(1 / mended),
                "repair_cost": price,
            }
        },
    )
    given = {"a": {"reliability": [exponential_life(m) for m in lives]}}
    t = 150.0

    def values(mean):
        fails = 1 / mean
        both = fails + mended
        gone = -math.expm1(-both * t)
        return (
            mended / both,
            1 - fails / both * gone,
            1 - fails / both * (1 - gone / (both * t)),
            price * fails * mended / both,
        )

    each = np.array([values(mean) for mean in lives])
    for name, asked, right in zip(
        ("mean", "point", "mission", "cost"),
        (
            rbd.mean_availability_uncertainty,
            functools.partial(rbd.point_availability_uncertainty, t),
            functools.partial(rbd.mission_availability_uncertainty, t),
            rbd.expected_cost_rate_uncertainty,
        ),
        each.T,
    ):
        result = {"cost": "expected_cost_rate"}.get(
            name, f"{name}_availability"
        )
        found = asked(given, n_draws=draws, seed=5)
        yield Answer(
            f"{SAID}{result}_uncertainty mean",
            float(np.mean(found.samples)),
            right.mean(),
            standard_error=right.std() / math.sqrt(draws),
        )


# What the simulations say of themselves.


def two_pumps(**options):
    """Two alike pumps in parallel, of which one is down now and then."""
    unit = a_component(1 / 100, 1 / 60, repair_cost=1.0)
    return RepairableRBD(
        repairable.SHAPES["parallel"][1],
        dict.fromkeys("ab", unit),
        downtime_cost_rate=1.0,
        **options,
    )


def two_warm_spares() -> Diagram:
    """A unit and its two warm spares, of lives that wear, in series with
    another unit: over time, simulated given the group's own history (of
    two units, with one spare, it would be worked out); with its chain."""
    group = Group(
        "group",
        Stages(((1.0, 2, 2 / 100),)),
        Stages(((1.0, 2, 2 / 300),)),
        3,
        dormancy=0.5,
    )
    plain = Alone("unit", Unit(steady(1 / 200), steady(1 / 20)))
    return Diagram(
        [group, plain],
        [("s", "group"), ("group", "unit"), ("unit", "t")],
    )


@problem(
    "closed form: an estimate less the right answer, over its standard "
    "error, is squared 1 on average"
)
def what_the_standard_errors_are_worth():
    """Runs of a hundred simulations each, on seeds of their own: how
    far each estimate is from the right answer, in its own standard errors.
    One given ten times too large would never be caught far off."""
    runs, sims, until, when = 80, 100, 400.0, 200.0
    rbd = two_pumps()
    fails, both = 1 / 100, 1 / 100 + 1 / 60
    q = fails / both
    down = [
        # The mean of the square of q (1 - exp(-both t)).
        q**2
        * (
            1
            + 2 * math.expm1(-both * until) / (both * until)
            - math.expm1(-2 * both * until) / (2 * both * until)
        ),
        (q * -math.expm1(-both * when)) ** 2,
    ]
    # One unit, of which antithetic draws make the most, up to ``until``.
    one = RepairableRBD(ONE, {"a": a_component(1 / 260, 1 / 800)})
    x = (1 / 260 + 1 / 800) * until
    one_down = 800 / 1060 * (1 + math.expm1(-x) / x)
    repairs = 2 * shared.failures_by(until, fails, 1 / 60)
    plain = {"control_variate": False}

    def at(run):
        i = np.searchsorted(run.timeline, when, side="right") - 1
        return run.availability[i], run.availability_se[i]

    def of(interval):
        return interval.estimate, interval.standard_error

    group = two_warm_spares()
    chain = group.chain().follow([when, until])
    group_up = 1 - chain.count("downtime")[1] / until
    group_at = chain.probability(group.working)[0]
    group = group.rbd()
    asked = [
        (
            "availability mean_availability_interval",
            1 - down[0],
            rbd,
            plain,
            lambda run: of(run.mean_availability_interval()),
        ),
        (
            "cost mean_interval",
            repairs + until * down[0],
            rbd,
            plain,
            lambda run: of(run.cost.mean_interval()),
        ),
        ("availability availability_se", 1 - down[1], rbd, plain, at),
        (
            "availability mean_availability_interval antithetic",
            1 - one_down,
            one,
            {**plain, "antithetic": True},
            lambda run: of(run.mean_availability_interval()),
        ),
        (
            "availability mean_availability_interval conditional",
            group_up,
            group,
            {"conditional": True},
            lambda run: of(run.mean_availability_interval()),
        ),
        (
            "availability availability_se conditional",
            group_at,
            group,
            {"conditional": True},
            at,
        ),
    ]
    kept: dict = {}
    for name, right, system, way, read in asked:
        key = id(system), *way
        if key not in kept:
            kept[key] = [
                system.availability(until, mc_samples=sims, seed=n, **way)
                for n in range(runs)
            ]
        found = np.array([read(run) for run in kept[key]])
        z = (found[:, 0] - right) / found[:, 1]
        yield Answer(
            f"{SAID}{name}: its error squared",
            float(np.mean(z**2)),
            1.0,
            standard_error=math.sqrt(2 / runs),
        )


@problem("closed form: the balance of two pumps up or in repair")
def a_run_in_pieces():
    """A run simulated in three pieces and put together."""
    rbd, until = two_pumps(), 400.0
    chunks = [
        rbd.simulate_chunk(until, a, b, seed=3)
        for a, b in ((0, 500), (500, 700), (700, 1500))
    ]
    run = rbd.availability_from_chunks(chunks, control_variate=False)
    both = 1 / 100 + 1 / 60
    q, x = 1 / 100 / both, both * until
    down = 1 + 2 * math.expm1(-x) / x - math.expm1(-2 * x) / (2 * x)
    yield shared.estimated(
        SAID + "availability_from_chunks mean_availability",
        run.mean_availability_interval(),
        1 - q**2 * down,
    )
    # And one that goes on until it is as sure as it is asked to be.
    run = rbd.availability(
        until,
        tolerance=0.004,
        max_samples=20_000,
        seed=7,
        control_variate=False,
    )
    yield shared.estimated(
        SAID + "availability mean_availability to a tolerance",
        run.mean_availability_interval(),
        1 - q**2 * down,
    )


def one_rule_each():
    """Systems in each of which one rule of the simulation makes much of
    the difference: ``(what, the diagram, whether numba's loop takes it)``."""
    wears = Stages(((1.0, 3, 3 / 200),))
    dead = dataclasses.replace(wears, at_once=0.4)

    def tested(life, repair, time, found=1.0, full=1):
        return Unit(life, repair, tested=(100, 100, time, found, full))

    for what, unit in (
        # One put in at a test, and dead, waits for the next test.
        ("a unit dead at a test", tested(dead, None, None)),
        # It does not age while it is tested.
        ("a long test", tested(wears, steady(1 / 5), steady(1 / 20))),
        # A failure that a test misses waits for the full one.
        ("tests that miss", tested(steady(1 / 200), None, None, 0.3, 5)),
        ("a long replacement", Unit(wears, steady(0.1), (100, wears))),
    ):
        yield what, Diagram([Alone("a", unit)], ONE), True
    rates: Any = {"a": 1 / 40, "b": 1 / 60, "c": 1 / 80}
    own = tuple((rate, (name,)) for name, rate in rates.items())
    repairs: Any = {"a": 1 / 20, "b": 1 / 30, "c": 1 / 40}

    def crewed(edges, options, step=1.0, **more):
        units = Crewed(tuple(rates), own, repairs, 1, rates=rates, **more)
        return Diagram([units], edges, step=step, options=options)

    # The unit "c", or the other two together.
    either = [("s", "c"), ("c", "t"), ("s", "a"), ("a", "b"), ("b", "t")]
    line = list(itertools.pairwise(["s", *rates, "t"]))
    first = {"a": 2, "b": 1, "c": 0}
    options: dict = {"repair_crews": 1}
    yield "one unit first", crewed(either, options, priority=first), True
    call = options | {"call_out": {"when_waiting": 1}}
    yield "a crew called out", crewed(line, call, call=1), False
    # A cause that strikes both does nothing to one that is down.
    causes = ((0.004, ("a",)), (0.004, ("b",)), (0.006, ("a", "b")))
    alike: Any = dict.fromkeys("ab", 0.01)
    units = Crewed(("a", "b"), causes, alike, rates=alike)
    groups = {"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(0.6))]}
    edges = repairable.SHAPES["parallel"][1]
    yield "a common cause", Diagram([units], edges, options=groups), False
    # Two crews start together as a shift does.
    fails: Any = dict.fromkeys("abc", 1 / 60)
    takes: Any = dict.fromkeys("abc", steady(1 / 10))
    called = Called(fails, takes, 2, hours=Hours(24, ((8, 16),)))
    shifts = Diagram([called], line, options=called.options(1.0))
    yield "two crews on shifts", shifts, False


@problem(HOW)
def the_queue_for_a_crew():
    """A crew called out as soon as one waits; and a crew to whom a shock
    that fails two units at once leaves the diagram's first to be mended
    first, which is the sooner done."""
    called = {what: each for what, each, _ in one_rule_each()}
    lives: Any = {"a": 1 / 5000, "b": 1 / 5000}
    causes = (
        *((rate, (n,)) for n, rate in lives.items()),
        (0.002, ("a", "b")),
    )
    units = Crewed(
        ("a", "b"), causes, {"a": 1 / 5, "b": 1 / 80}, 1, rates=lives
    )
    shocked = Diagram(
        [units],
        repairable.SHAPES["parallel"][1],
        options={
            "repair_crews": 1,
            "ccf_groups": [CCFGroup(["a", "b"], Shocks(0.002, 1.0))],
        },
    )
    for diagram in (called["a crew called out"], shocked):
        yield from shared.compared(diagram, [10, 100, 1000])
    # Three failed by one shock are one call, at its fee, and so are the
    # last two of them: a crew for the first, the other for the second.
    fails, mended, shock, fee = 1 / 3000, 1 / 60, 0.002, 100.0
    rbd = RepairableRBD(
        list(itertools.pairwise(["s", *"abc", "t"])),
        dict.fromkeys("abc", a_component(fails, mended)),
        repair_crews=1,
        call_out={"when_waiting": 1, "fee": fee},
        ccf_groups=[CCFGroup(list("abc"), Shocks(shock, 1.0))],
    )

    def moves(down):
        """By how many are down: the crew called out is there while two
        are, or three."""
        if down < 3:
            calls = float(down == 1)
            yield (3 - down) * fails, down + 1, {"calls": calls}
            yield shock, 3, {"calls": float(down < 2)}
        if down:
            yield min(down, 2) * mended, down - 1, {}

    yield Answer(
        SAID + "expected_cost_rate",
        rbd.expected_cost_rate,
        fee * Chain({0: 1.0}, moves).long_run()["calls"],
    )


@problem(HOW + "; each loop of the simulation by its own standard error")
def each_rule_of_the_simulation():
    """One rule of the simulation at a time, in each of its loops, over
    1,000 hours."""
    until = 1000
    for what, diagram, compiled in one_rule_each():
        at = diagram.chain().follow(
            [until], diagram.step, diagram.schedule(until)
        )
        rbd = diagram.rbd()
        for loop in loops() if compiled else ["python"]:
            run = rbd.availability(
                float(until),
                mc_samples=20_000 if loop == "numba" else 3_000,
                seed=1,
                engine=loop,
                control_variate=False,
            )
            yield shared.estimated(
                f"{SAID}availability mean_availability {what}, {loop}",
                run.mean_availability_interval(),
                1 - at.count("downtime")[0] / until,
            )


@drawn(HOW + "; each loop of the simulation by its own standard error")
def in_each_loop(rng):
    """A system simulated in each of the simulation's loops: units tested
    for hidden failures, replaced on dates, sharing crews or a common cause,
    or standing by for each other."""
    kind = rng.choice(["tested", "dates", "crews", "causes", "spares"])
    if kind in ("tested", "dates"):
        names, edges, votes = shared.a_shape(rng, 1, 3)
        every, parts = int(rng.integers(100, 400)), []
        for name in names:
            mean = float(rng.uniform(200, 800))
            life = a_time(rng, mean, 3, one=True)
            if rng.random() < 0.5:
                share = float(rng.uniform(0.1, 0.5))
                life = dataclasses.replace(life, at_once=share)
            repair = steady(1 / (every * rng.uniform(0.05, 0.3)))
            time = steady(1 / (every * rng.uniform(0.02, 0.1)))
            plan: Any = {"replaced": (every, time)}
            if kind == "tested":
                found, full = float(rng.uniform(0.3, 1)), 3
                first = int(rng.integers(1, every + 1))
                plan = {"tested": (every, first, time, found, full)}
            parts.append(Alone(name, Unit(life, repair, **plan)))
        diagram = Diagram(parts, edges, votes)
    else:
        diagram = {
            "crews": shared.crewed,
            "causes": shared.with_common_causes,
            "spares": shared.with_a_pair,
        }[kind](rng)
        for i, part in enumerate(diagram.parts):
            if getattr(part, "down", ()):
                diagram.parts[i] = part.__class__(**{**vars(part), "down": ()})
    # In series, so that the system is down with any of them.
    line = ["s", *diagram.units, "t"]
    diagram = Diagram(
        diagram.parts,
        list(itertools.pairwise(line)),
        step=diagram.step,
        options=diagram.options,
    )
    until = 4000
    steps = round(until / diagram.step)
    at = diagram.chain().follow([steps], diagram.step, diagram.schedule(steps))
    rbd, seed = diagram.rbd(), int(rng.integers(2**31))
    # numba's loop takes no common causes and no call-out crew.
    alone = {"ccf_groups", "call_out"} & set(diagram.options)
    for loop in ["python"] if alone else loops():
        run = rbd.availability(
            float(until),
            mc_samples=20_000 if loop == "numba" else 300,
            seed=seed,
            engine=loop,
            control_variate=False,
        )
        yield shared.estimated(
            f"{SAID}availability mean_availability {loop}",
            run.mean_availability_interval(),
            1 - at.count("downtime")[0] / until,
        )


# In lengths that are not whole, where a computer's rounding shows.


def an_odd_step(rng) -> float:
    """The length of the clock's step: no whole number, nor any share of
    one that a float holds."""
    return float(rng.uniform(0.6, 1.4))


def lengths(rng, mean, most=3) -> Stages:
    """A time of stages, all in turn."""
    k = int(rng.integers(1, most + 1))
    return Stages(((1.0, k, k / mean),))


def simulated_too(rng, diagram, steps, every_loop=False, sims=600):
    """The diagram's mean availability over ``steps``, simulated in each of
    the loops that take it, beside the chain's."""
    until = steps * diagram.step
    at = diagram.chain().follow([steps], diagram.step, diagram.schedule(steps))
    for loop in loops() if every_loop else ["python"]:
        run = diagram.rbd().availability(
            until,
            mc_samples=20 * sims if loop == "numba" else sims,
            seed=int(rng.integers(2**31)),
            engine=loop,
            state=diagram.state,
            control_variate=False,
        )
        yield shared.estimated(
            f"{SAID}availability mean_availability {loop}",
            run.mean_availability_interval(),
            1 - at.count("downtime")[0] / until,
        )


def on_a_calendar(rng, step, kind=None) -> Unit:
    """A unit on a calendar of odd lengths: replaced on dates, tested in no
    time or for some, or tested by tests that miss failures; a share of
    some dead on arrival or never failing, where that is worked out."""
    kind = kind or rng.choice(["dates", "tests", "long tests", "missing"])
    mean = float(rng.uniform(200, 1500))
    every = max(5, int(mean * 10 ** rng.uniform(-1, 0.3) / step))
    life = lengths(rng, mean)
    repair = lengths(rng, every * step * 10 ** rng.uniform(-2, -0.7), 2)
    time = lengths(rng, every * step * 10 ** rng.uniform(-3, -1.6), 1)
    if kind == "dates":
        if rng.random() < 0.3:
            share = float(rng.uniform(0.01, 0.5))
            life = dataclasses.replace(life, never=share)
        return Unit(life, repair, replaced=(every, time))
    if kind == "tests":
        if rng.random() < 0.5:
            share = float(rng.uniform(0.01, 0.5))
            life = dataclasses.replace(life, at_once=share)
        return Unit(life, tested=(every, every, None, 1.0, 1))
    if kind == "missing":
        found, full = float(rng.uniform(0.3, 0.95)), int(rng.integers(2, 5))
        return Unit(life, repair, tested=(every, every, time, found, full))
    return Unit(life, repair, tested=(every, every, time, 1.0, 1))


def between_dates(steps, every, since=0):
    """The ``steps`` that are none of a calendar's dates, where something
    changes too suddenly to have a rate."""
    steps = np.unique(steps)
    return steps[(steps > 0) & ((steps + since) % every > 0)]


def and_a_date(steps, every, since=0):
    """The ``steps``, and the calendar's date that comes next after the
    middle one, ``since`` its last one. (A date is a number of intervals and
    a time a number of steps, which a computer may round apart: they are one
    instant.)"""
    steps = np.unique(steps)
    steps = steps[steps > 0]
    date = -(-(int(np.median(steps)) + since) // every) * every - since
    return np.union1d(steps, [date])


def at_its_dates(diagram, every, dates):
    """A diagram asked at each of some ``dates`` alone, so many intervals of
    ``every`` steps on, or at a rounding before one: the last time asked,
    and the end of what counts."""
    rbd, interval = diagram.rbd(), every * diagram.step
    steps = np.asarray(dates) * every
    at = diagram.chain().follow(
        steps, diagram.step, diagram.schedule(steps.max())
    )
    down = at.probability(lambda s: not diagram.working(s))
    events = functools.cache(rbd.expected_events)
    for i, n in enumerate(dates * (1 - np.arange(len(dates)) % 2 * 4e-16)):
        yield Answer(
            SAID + "point_unavailability",
            lambda n=n: rbd.point_unavailability(n * interval),
            down[i],
        )
        for field, count in (
            ("node_failures", "failures"),
            ("node_preventive", "preventive"),
            ("node_inspections", "inspections"),
            ("node_downtime", "downtime"),
        ):
            yield Answer(
                f"{SAID}expected_events {field}",
                lambda n=n, field=field: getattr(events(n * interval), field)[
                    "a"
                ],
                at.count(("a", count))[i],
            )


@drawn(HOW)
def on_odd_calendars(rng):
    """A unit on a calendar of odd lengths, asked at its own dates, each the
    last time asked, as well as between them; and simulated."""
    step = an_odd_step(rng)
    unit = on_a_calendar(rng, step)
    diagram = Diagram([Alone("a", unit)], ONE, step=step)
    every = (unit.replaced or unit.tested)[0]
    yield from at_its_dates(diagram, every, rng.integers(1, 30, 3))
    times = between_dates(rng.integers(1, 30 * every, 5), every)
    yield from shared.compared(diagram, times)
    yield from simulated_too(rng, diagram, 10 * every, every_loop=True)


@drawn(HOW)
def kept_on_condition_at_odd_lengths(rng):
    """A unit that wears, inspected at odd lengths and replaced if it is too
    likely to fail before the next, asked at the inspections themselves;
    and simulated."""
    step, k = an_odd_step(rng), int(rng.integers(2, 6))
    mean = float(rng.uniform(200, 1500))
    old = max(3, int(mean * 10 ** rng.uniform(-0.5, 0.2) / step))
    every = max(5, int(old * 10 ** rng.uniform(-0.8, 0.5)))
    old += old % every == 0
    time = lengths(rng, every * step * 10 ** rng.uniform(-2, -1), 1)
    unit = Unit(
        Stages(((1.0, k, k / mean),)),
        lengths(rng, mean * 10 ** rng.uniform(-2, -0.7), 2),
        replaced=(every, time),
    )
    diagram = Diagram([Judged("a", unit, old)], ONE, step=step)
    yield from at_its_dates(diagram, every, rng.integers(1, 25, 3))
    times = between_dates(rng.integers(1, 25 * every, 5), every)
    yield from shared.compared(diagram, times)
    yield from simulated_too(rng, diagram, 12 * every)


@drawn(HOW + ", long after it began")
def long_in_service_on_a_calendar(rng):
    """A unit on a calendar of odd lengths, long in service and some way
    past its last date: down as often, and failing as often, as one that
    began hundreds of dates ago."""
    step = an_odd_step(rng)
    unit = on_a_calendar(
        rng, step, rng.choice(["dates", "tests", "long tests"])
    )
    diagram = Diagram([Alone("a", unit)], ONE, step=step)
    every = (unit.replaced or unit.tested)[0]
    since = int(rng.integers(1, every))
    steps = and_a_date(rng.integers(1, 4 * every, 5), every, since)
    # (A thousand dates on, or as many as settle a unit that never fails.)
    began = 1000 * every + since
    asked = np.r_[began, began + steps]
    at = diagram.chain().follow(asked, step, diagram.schedule(asked[-1]))
    rbd = diagram.rbd()
    state = {"a": NodeState(stationary=True, since_scheduled=since * step)}
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(steps * step, state=state),
        at.probability(lambda s: not diagram.working(s))[1:],
    )
    events = functools.cache(
        lambda: rbd.expected_events(steps * step, state=state)
    )
    for field, count in (
        ("node_failures", "failures"),
        ("node_downtime", "downtime"),
    ):
        by = at.count(("a", count))
        yield Answer(
            f"{SAID}expected_events {field}",
            lambda field=field: getattr(events(), field)["a"],
            by[1:] - by[0],
        )


@drawn(HOW + ", by its two starts")
def called_on_and_may_not_start(rng):
    """A unit of any life called on at 0, on a calendar or none, that starts
    so often and is otherwise in a repair just begun."""
    step, chance = an_odd_step(rng), float(rng.uniform(0.3, 0.99))
    kind = rng.choice(["none", "dates", "long tests"])
    if kind == "none":
        mean = float(rng.uniform(200, 1500))
        repair = lengths(rng, mean * 10 ** rng.uniform(-2, 0), 3)
        unit, since = Unit(lengths(rng, mean), repair), 0
        every = int(mean / step)
    else:
        unit = on_a_calendar(rng, step, kind)
        every = (unit.replaced or unit.tested)[0]
        since = int(rng.integers(1, every))
    age = min(since * step, 100.0) if since else 0.0
    unit = dataclasses.replace(unit, age=age)
    ways = [
        Diagram([Now("a", unit, False, down, False, since, step)], ONE)
        for down in (None, 0.0)
    ]
    steps = and_a_date(rng.integers(1, 5 * every, 5), every, since)
    share = np.array([chance, 1 - chance])
    each = []
    for diagram in ways:
        diagram.step = step
        each.append(
            diagram.chain().follow(steps, step, diagram.schedule(steps[-1]))
        )
    state = {
        "a": dataclasses.replace(
            ways[0].parts[0].state, start_probability=chance  # type: ignore
        )
    }
    rbd = ways[0].rbd()
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(steps * step, state=state),
        share @ [at.probability(lambda s: s[0][0] != "up") for at in each],
    )
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(steps * step, state=state).node_failures[
            "a"
        ],
        share @ [at.count(("a", "failures")) for at in each],
    )
    until = float(steps[-1] * step)
    run = rbd.availability(
        until, mc_samples=600, seed=1, state=state, control_variate=False
    )
    yield shared.estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        1 - share @ [at.count("downtime")[-1] for at in each] / until,
    )


# Mechanisms that no problem entered.


@drawn(HOW)
def an_upgrade_among_its_plans(rng):
    """A unit upgraded at a time to another life, alone, replaced on dates
    or tested: the unit in service then is replaced, in the time its own
    replacement takes, or kept until its failure or its next replacement."""
    step, mean = an_odd_step(rng), float(rng.uniform(200, 1500))
    plan = str(rng.choice(["none", "dates", "tests"]))
    kept = bool(rng.random() < 0.4)
    old = lengths(rng, mean)
    new = lengths(rng, mean * float(rng.uniform(1.2, 4)))
    repair = lengths(rng, mean * 10 ** rng.uniform(-2, -0.7), 2)
    every = max(5, int(mean * 10 ** rng.uniform(-0.5, 0.2) / step))
    time = steady(1 / (every * step * 10 ** rng.uniform(-2, -1)))
    at = int(every * rng.uniform(0.3, 6))
    at += at % every == 0
    if plan == "tests":
        repair = None
    lives = (old, new)

    def put_in(upgraded):
        life = lives[upgraded]
        return [(c, (upgraded, "up", s, upgraded)) for c, s in life.begins()]

    def moves(state):
        upgraded, doing, stage, which = state
        if doing == "hidden":
            return
        times = {"up": lives[which], "repair": repair, "task": time}[doing]
        rate, (route, left) = times.rate(stage), stage
        if left > 1:
            yield rate, (upgraded, doing, (route, left - 1), which), {}
        elif doing != "up":
            for c, then in put_in(upgraded):
                yield rate * c, then, {}
        elif plan == "tests":
            yield rate, (upgraded, "hidden", None, 0), {"failures": 1.0}
        else:
            for c, s in repair.begins():
                yield rate * c, (upgraded, "repair", s, 0), {"failures": 1.0}

    def replaced(state, instant):
        upgraded, doing, _, _ = state
        if doing != "up":
            return [(1.0, state, {})]
        if instant:
            return [(c, s, {}) for c, s in put_in(upgraded)]
        counts = {"preventive": 1.0}
        return [
            (c, (upgraded, "task", s, 0), counts) for c, s in time.begins()
        ]

    def upgrade(state):
        state = (1, *state[1:])
        if kept:
            return [(1.0, state, {})]
        if state[1] == "hidden":
            return [(c, s, {}) for c, s in put_in(1)]
        return replaced(state, instant=plan != "dates")

    def date(state):
        if plan == "dates":
            return replaced(state, instant=False)
        if state[1] != "hidden":
            return [(1.0, state, {})]
        return [(c, s, {}) for c, s in put_in(state[0])]

    chain = Chain(
        dict((s, c) for c, s in put_in(0)),
        moves,
        lambda s: {"downtime": float(s[1] != "up")},
        {"upgrade": upgrade, "date": date},
    )
    # (Just after a test that takes no time next to none are down, and a
    # rounding later some 1e-15.)
    steps = between_dates(
        np.r_[rng.integers(1, 3 * at, 4), at, at + 1, 3 * at + 1], every
    )
    schedule = [(at, "upgrade")]
    if plan != "none":
        schedule += [(k, "date") for k in range(every, 3 * at + 2, every)]
    found = chain.follow(steps, step, schedule)
    unit: Any = {
        "reliability": old.model(),
        "repairability": repair.model() if repair else "instant",
        "upgrade": {
            "at": at * step,
            "reliability": new.model(),
            "replace_in_service": not kept,
        },
    }
    if plan == "dates":
        unit["preventive"] = {
            "policy": "block",
            "interval": every * step,
            "duration": time.model(),
        }
    elif plan == "tests":
        unit["inspection"] = {"interval": every * step}
    rbd, t = RepairableRBD(ONE, {"a": unit}), steps * step
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        found.probability(lambda s: s[1] != "up"),
    )
    events = functools.cache(lambda: rbd.expected_events(t))
    for field, count in (
        ("node_failures", "failures"),
        ("node_preventive", "preventive"),
        ("node_downtime", "downtime"),
    ):
        if plan == "dates" or count != "preventive":
            yield Answer(
                f"{SAID}expected_events {field}",
                lambda field=field: getattr(events(), field)["a"],
                found.count(count),
            )
    run = rbd.availability(
        t[-1], mc_samples=600, seed=1, control_variate=False
    )
    yield shared.estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        1 - found.count("downtime")[-1] / t[-1],
    )


@drawn("closed form: Poisson counts at the hazard of the hours run")
def mended_as_it_was_in_a_fixed_time(rng):
    """A Weibull life whose repairs take a fixed time and leave the unit as
    old as it was: the ``n``-th failure comes once it has run so long, and
    ``n - 1`` repairs later. Worked out, and simulated."""
    scale = float(rng.uniform(200, 1500))
    shape = float(np.exp(rng.uniform(np.log(0.6), np.log(8))))
    takes = scale * 10 ** rng.uniform(-3, -0.7)
    rbd = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": fixed(takes),
                "repair": {"model": "kijima2", "q": 1.0},
            }
        },
    )
    most = 5 ** (1 / shape)  # five failures or so
    t = np.sort(scale * rng.uniform(0.05, most, 4))

    def by(x, n):
        """The chance of ``n`` failures within ``x`` hours run."""
        return stats.poisson.sf(n - 1, (np.maximum(x, 0.0) / scale) ** shape)

    n = np.arange(1, 80)[:, None]
    fails = by(t - (n - 1) * takes, n).sum(axis=0)
    back = by(t - n * takes, n).sum(axis=0)
    yield Answer(
        SAID + "expected_events node_failures",
        lambda: rbd.expected_events(t).node_failures["a"],
        fails,
    )
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        fails - back,
        size=np.maximum(fails - back, 1e-6 * fails),
    )
    runs = 1_500
    run = rbd.availability(
        t[-1], mc_samples=runs, seed=1, control_variate=False
    )
    # The failures' own spread, all but that of a Poisson count at most.
    yield Answer(
        SAID + "availability system_failures",
        run.system_failures / runs,
        fails[-1],
        standard_error=math.sqrt(fails[-1] / runs),
    )


@drawn(HOW + ", its rates the plan's at each time")
def on_a_plan_of_running_hours(rng):
    """A unit that runs a share of the time that changes from time to time:
    its life is used as it runs. Mended in no time it is worked out, and
    with repairs simulated."""
    life = lengths(rng, float(rng.uniform(200, 900)))
    ends = np.cumsum(rng.uniform(80, 700, 4))
    shares = rng.uniform(0.05, 1.0, 4)
    if rng.random() < 0.5:
        shares[rng.integers(1, 4)] = 0.0
    plan = DutySchedule(
        "hours",
        (0.0, *(float(x) for x in ends[:-1])),
        tuple(float(x) for x in shares),
    )
    for repair in (None, lengths(rng, float(rng.uniform(5, 80)), 2)):
        unit = Unit(life, repair)
        row, now, right = None, 0.0, []
        chains = []
        for share in shares:

            def moves(state, share=share):
                pace = share if state[0] == "up" else 1.0
                for rate, after, counts in unit.moves(state):
                    if pace:
                        yield rate * pace, after, counts
                    else:
                        yield 1e-300, after, counts

            chains.append(
                Chain(
                    {state: chance for chance, state, _ in unit.new()},
                    moves,
                    lambda s: {"downtime": float(s[0] != "up")},
                )
            )
        for chain, end in zip(chains, ends):
            row = chain.start if row is None else row
            row, now = row @ exponential(chain.rates, end - now), end
            right.append(row[len(chain.states) + chain.names["failures"]])
        spec = {"reliability": life.model(), "duty": plan}
        spec["repairability"] = repair.model() if repair else "instant"
        rbd = RepairableRBD(ONE, {"a": spec})
        if repair is None:
            yield Answer(
                SAID + "expected_events node_failures",
                lambda rbd=rbd: rbd.expected_events(ends).node_failures["a"],
                right,
            )
            continue
        down = row[len(chain.states) + chain.names["downtime"]] / ends[-1]
        for loop in loops():
            run = rbd.availability(
                float(ends[-1]),
                mc_samples=20_000 if loop == "numba" else 1_000,
                seed=1,
                engine=loop,
                control_variate=False,
            )
            yield shared.estimated(
                f"{SAID}availability mean_availability {loop}",
                run.mean_availability_interval(),
                1 - down,
            )


@drawn(HOW)
def causes_and_tests_of_other_lengths(rng):
    """Two units that a common cause may fail together, tested at odd
    lengths, whose tests and repairs take stages: neither a fixed time nor
    of a constant rate."""
    step, mean = an_odd_step(rng), float(rng.uniform(300, 1500))
    every = max(60, int(mean * 10 ** rng.uniform(-0.7, 0.2) / step))
    share = float(rng.uniform(0.02, 0.5))
    time = Stages(((1.0, 2, 2 / (every * step / 150)),))
    repair = Stages(((1.0, 3, 3 / (every * step / 40)),))
    offset = every if rng.random() < 0.5 else int(rng.integers(1, every))

    def unit(rate, first):
        return Unit(steady(rate), repair, tested=(every, first, time, 1.0, 1))

    firsts = {"a": every, "b": offset}
    group = Struck(
        {n: unit((1 - share) / mean, first) for n, first in firsts.items()},
        ((share / mean, ("a", "b")),),
        {n: unit(1 / mean, first) for n, first in firsts.items()},
    )
    diagram = Diagram(
        [group],
        repairable.SHAPES[rng.choice(["series", "parallel"])][1],
        step=step,
        options={"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(share))]},
    )
    soon = offset + rng.integers(1, max(2, every // 20), 2)
    times = and_a_date(np.r_[soon[:1], rng.integers(1, 6 * every, 2)], every)
    times = and_a_date(times, every, every - offset)
    yield from shared.compared(diagram, times, tells=False)


@drawn(HOW)
def groups_soon_after_their_tests(rng):
    """Two or three units that a common cause may fail together, found by
    tests in no time or in stages, and mended in stages: how fast the
    availability then changes, and by whose failures and repairs; and how
    likely the system is to be down."""
    step, mean = an_odd_step(rng), float(rng.uniform(300, 1500))
    every = max(60, int(mean * 10 ** rng.uniform(-0.7, 0.2) / step))
    share, size = float(rng.uniform(0.02, 0.5)), int(rng.integers(2, 4))
    stages, time = int(rng.integers(2, 4)), None
    if size == 2 and rng.random() < 0.5:
        time = Stages(((1.0, 2, 2 / (every * step / 100)),))
    repair = Stages(((1.0, stages, stages / (every * step / 30)),))
    names, edges, votes = repairable.SHAPES[
        (
            rng.choice(["series", "parallel"])
            if size == 2
            else rng.choice(["two of three", "pair and one"])
        )
    ]
    firsts = dict.fromkeys(names, every)
    if rng.random() < 0.3:
        firsts["a"] = int(rng.integers(every // 4, every))

    def unit(rate, first):
        return Unit(steady(rate), repair, tested=(every, first, time, 1.0, 1))

    group = Struck(
        {n: unit((1 - share) / mean, first) for n, first in firsts.items()},
        ((share / mean, tuple(names)),),
        {n: unit(1 / mean, first) for n, first in firsts.items()},
    )
    diagram = Diagram(
        [group],
        edges,
        votes,
        step=step,
        options={"ccf_groups": [CCFGroup(names, BetaFactor(share))]},
    )
    soon = every * rng.integers(1, 4, 4) + rng.integers(1, every // 10, 4)
    times = and_a_date(np.r_[soon, rng.integers(1, 3 * every)], every)
    for answer in rates_of_change(diagram, times):
        # (How far it jumps at a test is told for units that are independent.)
        if not answer.result.endswith("jumps"):
            yield answer
    yield from shared.compared(diagram, times, tells=False)


@drawn(HOW)
def pairs_of_every_arrangement(rng):
    """A unit and its spare, cold or warm, one crew or a crew each, a switch
    that is sure or not, their lives and repairs in stages: in the long run,
    and over time where that is worked out; and simulated."""
    warm, crews = rng.random() < 0.5, 1 if rng.random() < 0.5 else None
    mean = float(rng.uniform(200, 1500))
    pair = Group(
        "a",
        lengths(rng, mean),
        lengths(rng, mean * 10 ** rng.uniform(-2, 0)),
        2,
        1,
        float(rng.uniform(0.1, 1)) if warm else 0.0,
        1.0 if warm and crews is None else float(rng.uniform(0.5, 1)),
        crews,
    )
    diagram = Diagram(
        [pair],
        ONE,
        step=1 / 16,
        options={} if crews is None else {"repair_crews": 1},
    )
    yield from long_run(diagram.rbd(), diagram, {})
    times = drawn_times(rng, 10_000, diagram.step)
    yield from shared.compared(diagram, times, long_run=False)
    steps = round(5 * mean / diagram.step)
    yield from simulated_too(rng, diagram, steps, every_loop=True)


@drawn(HOW + "; simulated")
def nodes_of_several_units(rng):
    """A node of units that share a load, or of states of its own,
    simulated."""
    make = (shared.with_a_shared_load, shared.with_a_node_of_states)
    diagram = make[rng.integers(2)](rng)
    diagram = Diagram(
        diagram.parts,
        list(itertools.pairwise(["s", *diagram.units, "t"])),
        step=diagram.step,
        options=diagram.options,
    )
    yield from simulated_too(rng, diagram, round(3000 / diagram.step))


@problem(HOW + "; simulated")
def what_a_group_s_history_lets_through():
    """How much a system of a group and another unit delivers, of the
    runs that simulate the group and work out the rest."""
    diagram, until, demand = two_warm_spares(), 400, 50.0
    diagram.capacity = {"group": 40.0, "unit": 60.0}

    def also(state):
        flows = diagram.carried(state)
        return {"met": sum(min(a / demand, 1) * p for a, p in flows.items())}

    at = diagram.chain(also=also).follow([until])
    run = diagram.rbd().availability(
        float(until), mc_samples=2_000, seed=1, conditional=True, demand=demand
    )
    yield shared.estimated(
        SAID + "availability delivered_fraction conditional",
        run.delivered_fraction_interval(),
        at.count("met")[0] / until,
    )


@problem("closed form: up or in a repair, but for the days it is shut")
def a_line_shut_every_month_simulated():
    """A unit up or in a repair whatever the site does, and a site shut for
    36.5 hours of every 730.5, first at 200.3: simulated."""
    fails, mended, until = 1 / 400, 1 / 30, 2000.0
    period, first, shut = 730.5, 200.3, 36.5
    rbd = RepairableRBD(
        ONE,
        {"a": a_component(fails, mended)},
        shutdowns={
            "month": {"period": period, "offset": first, "duration": shut}
        },
    )
    both = fails + mended
    q = fails / both

    def up_for(a, b):
        return (1 - q) * (b - a) - q / both * (
            math.exp(-both * b) - math.exp(-both * a)
        )

    starts = [first + k * period for k in range(3)]
    up = up_for(0, until) - sum(up_for(a, a + shut) for a in starts)
    run = rbd.availability(
        until, mc_samples=3_000, seed=1, control_variate=False
    )
    yield shared.estimated(
        SAID + "availability mean_availability",
        run.mean_availability_interval(),
        up / until,
    )


# Rules that only a simulation takes: a unit restored partly, renewed at
# another's stop, or kept waiting for a spare. Each is followed here a small
# step of time at a time, or is a closed form.


def failing_within(life, age, steps):
    """The chances that a unit of an ``age`` fails in each of some steps of
    time, given by their ends, and that it outlasts them all."""
    left = life.sf(age + steps) / life.sf(age)
    return -np.diff(left), left[-1]


class Restored:
    """The failures expected of a unit whose task every ``every`` leaves it
    the share ``q`` of its age: of all of it (``"kijima2"``), or of what it
    gained since the last task or failure (``"kijima1"``). Every ``renewed``th
    task replaces it, and a failure does, in no time."""

    cells = 400

    def __init__(self, life, every, model, q, renewed=None):
        self.life, self.every, self.renewed = life, every, renewed
        self.model, self.q = model, q
        self.steps = np.linspace(0.0, every, self.cells + 1)

    def left(self, age, ran):
        if self.model == "kijima2":
            return self.q * (age + ran)
        return age + self.q * ran

    def on_dates(self, intervals: int) -> float:
        """Over so many intervals from new, the tasks on fixed dates (the
        last at the end). (With ``renewed`` the count of the tasks since it
        was new would be a state too: not taken here.)"""
        assert self.renewed is None
        ages = np.linspace(0.0, 1.0, 801) * intervals * self.every
        after = np.zeros(len(ages))
        for _ in range(intervals):
            # A new unit with each time left to the next task.
            new = np.interp(self.left(0.0, self.steps), ages, after)
            fails = -np.diff(self.life.sf(self.steps))
            count = np.zeros(self.cells + 1)
            count[0] = new[0]
            for k in range(1, self.cells + 1):
                # The failure falls half way along its step.
                rest = (count[k - 1 :: -1][:k] + count[k:0:-1]) / 2
                known = 1 + rest
                known[0] = 1 + count[k - 1] / 2
                total = (
                    fails[:k] @ known + self.life.sf(self.steps[k]) * new[k]
                )
                count[k] = total / (1 - fails[0] / 2)
            rest = (count[:-1] + count[1:])[::-1] / 2
            before = np.empty(len(ages))
            for i, age in enumerate(ages):
                fails_, lasts = failing_within(self.life, age, self.steps)
                then = np.interp(self.left(age, self.every), ages, after)
                before[i] = fails_ @ (1 + rest) + lasts * then
            after = before
        return float(after[0])

    def on_its_age(self, intervals: float) -> float:
        """Over so many intervals from new, each task as the unit has run
        one since the last task or failure."""
        return float(self.by_each_step(intervals)[-1])

    def by_each_step(self, intervals: float) -> np.ndarray:
        """The same, by the end of every step up to then."""
        n, size = self.cells, round(intervals * self.cells)
        ages, stages = [0.0], self.renewed or math.ceil(intervals) + 1
        while len(ages) < stages:
            ages.append(self.left(ages[-1], self.every))
        chances = [failing_within(self.life, age, self.steps) for age in ages]
        count = np.zeros((stages, size + 1))
        for r in range(1, size + 1):
            m = min(r, n)
            # The rest after a failure in each step, from new; the first
            # step's own end is not known yet.
            ends = count[0][r - np.arange(m + 1)]
            rest = (ends[:-1] + ends[1:]) / 2
            for k in range(stages - 1, -1, -1):
                fails, lasts = chances[k]
                count[k][r] = fails[:m] @ (1 + rest)
                if r >= n:
                    then = (k + 1) % stages
                    count[k][r] += lasts * count[then][r - n]
            first = chances[0][0][0] / 2
            count[0][r] /= 1 - first
            for k in range(1, stages):
                count[k][r] += chances[k][0][0] / 2 * count[0][r]
        return count[0]


def counted(result, rbd, until, right, rng, sims=1500):
    """What a run costs, where each thing counted costs 1."""
    run = rbd.cost(
        until,
        mc_samples=sims,
        seed=int(rng.integers(2**31)),
        control_variate=False,
    )
    return shared.estimated(SAID + result, run.mean_interval(), right)


def wearing(rng, mean, least=1.2):
    """A Weibull life that wears."""
    shape = float(rng.uniform(least, 4))
    return surv.Weibull.from_params([mean / math.gamma(1 + 1 / shape), shape])


@drawn("a renewal equation solved in small steps; simulated")
def overhauled_but_not_as_new(rng):
    """A unit whose maintenance takes away a part of its age, or does harm,
    by each of Kijima's models: on dates, and as it has run so long; often
    enough that few fail between several tasks. A failure renews it."""
    for model, on_dates in itertools.product(
        ("kijima1", "kijima2"), (True, False)
    ):
        mean = float(rng.uniform(200, 1500))
        life = wearing(rng, mean, 2)
        every = mean * float(rng.uniform(0.15, 0.4))
        q = float(rng.uniform(0.2, 1.1))
        renewed = None
        if not on_dates and rng.random() < 0.5:
            renewed = int(rng.integers(2, 5))
        task: Dict[str, Any] = {
            "interval": every,
            "policy": "block" if on_dates else "age",
            "duration": "instant",
            "cost": 0.0,
            "restoration": {"model": model, "q": q},
        }
        if renewed:
            task |= {"replace_every": renewed, "replacement_cost": 0.0}
        unit = {
            "reliability": life,
            "repairability": "instant",
            "repair_cost": 1.0,
            "preventive": task,
        }
        exact = Restored(life, every, model, q, renewed)
        if on_dates:
            spans = float(rng.integers(5, 9))
            right = exact.on_dates(int(spans))
            until = spans * every
        else:
            spans = round(float(rng.uniform(5, 9)) * exact.cells) / exact.cells
            right, until = exact.on_its_age(spans), spans * every
        rbd = RepairableRBD(ONE, {"a": unit})
        yield counted("cost restoration", rbd, until, right, rng, 2500)


@drawn("closed form: failures mended as they were are a Poisson process")
def overhauled_and_mended_as_it_was(rng):
    """A unit whose repairs leave its age as it was, and whose overhauls, in
    a fixed time, take a part of it away: every one the same, so its age at
    each is known; at what they all cost."""
    mean = float(rng.uniform(200, 1500))
    life, every = wearing(rng, mean), mean * float(rng.uniform(0.3, 1.2))
    takes = every * float(rng.uniform(0.01, 0.4))
    q, renewed = float(rng.uniform(0.05, 1.1)), int(rng.integers(2, 5))
    price, dear = (float(rng.uniform(0.1, 2)) for _ in "ab")
    unit = {
        "reliability": life,
        "repairability": "instant",
        "repair_cost": 1.0,
        "repair": {"model": "kijima2", "q": 1.0},
        "preventive": {
            "interval": every,
            "policy": "block",
            "duration": surv.ExactEventTime.from_params([takes]),
            "cost": price,
            "restoration": {"model": "kijima2", "q": q},
            "replace_every": renewed,
            "replacement_cost": dear,
        },
    }
    tasks, age, right = int(rng.integers(3, 8)), 0.0, 0.0
    for n in range(tasks):
        ran = every if n == 0 else every - takes
        right += float(life.Hf(age + ran) - life.Hf(age))
        replaces = (n + 1) % renewed == 0
        right += dear if replaces else price
        age = 0.0 if replaces else q * (age + ran)
    until = tasks * every + takes / 2
    rbd = RepairableRBD(ONE, {"a": unit})
    yield counted("cost restoration", rbd, until, right, rng)


def renewed_early(life, interval, chance_by, until, cells=4000):
    """The failures expected by ``until`` of a unit renewed as it fails, at
    an age ``interval``, and before that with the chance ``chance_by(age)``
    of a chance to by that age, in small steps."""
    steps = np.linspace(0.0, until, cells + 1)
    at = np.minimum(steps, interval)
    kept = np.where(steps < interval, 1 - chance_by(at), 0.0)
    fails = -np.diff(life.sf(at))
    middle = 1 - chance_by((at[:-1] + at[1:]) / 2)
    failed = np.r_[0.0, np.cumsum(fails * middle)]
    cycle = np.diff(1 - life.sf(at) * kept)
    count = np.zeros(cells + 1)
    for k in range(1, cells + 1):
        rest = (count[k - 1 :: -1] + count[k:0:-1]) / 2
        count[k] = (failed[k] + cycle[:k] @ rest) / (1 - cycle[0] / 2)
    return float(count[-1])


@drawn("a renewal equation solved in small steps; simulated")
def renewed_at_another_s_stop(rng):
    """A unit replaced at an age, or at the first failure after a lesser age
    of another that is maintained with it."""
    mean = float(rng.uniform(200, 1500))
    life, interval = wearing(rng, mean), mean * float(rng.uniform(0.5, 1.5))
    early = interval * float(rng.uniform(0.1, 0.9))
    rate = 10 ** float(rng.uniform(-0.5, 1)) / mean

    def spec(reliability, cost, interval, opportunity):
        return {
            "reliability": reliability,
            "repairability": "instant",
            "repair_cost": cost,
            "preventive": {
                "policy": "age",
                "interval": interval,
                "opportunity": opportunity,
                "duration": "instant",
                "cost": 0.0,
            },
            "group": "together",
        }

    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": spec(life, 1.0, interval, early),
            "b": spec(exponential_life(1 / rate), 0.0, math.inf, math.inf),
        },
        maintenance_groups={"together": {"setup_cost": 0.0}},
    )
    until = mean * float(rng.uniform(2, 8))
    right = renewed_early(
        life,
        interval,
        lambda age: -np.expm1(-rate * np.maximum(age - early, 0)),
        until,
    )
    yield counted("cost opportunity", rbd, until, right, rng)


@drawn("the next replacement of a unit put in at each time, in small steps")
def renewed_at_a_shutdown(rng):
    """A unit replaced at an age, or at the first of the plant's shutdowns
    after a lesser age, each in no time."""
    cells = 300
    mean = float(rng.uniform(200, 1500))
    shuts = mean * float(rng.uniform(0.1, 0.5))
    step = shuts / cells
    after, early = int(rng.integers(300, 1500)), int(rng.integers(1, 900))
    # (Half a step off, so that none falls on a shutdown.)
    interval, least = (after + 0.5) * step, (early + 0.5) * step
    size = round(mean * float(rng.uniform(2, 6)) / step)
    life = wearing(rng, mean, 2)
    unit = {
        "reliability": life,
        "repairability": "instant",
        "repair_cost": 1.0,
        "preventive": {
            "policy": "age",
            "interval": interval,
            "duration": "instant",
            "cost": 0.0,
        },
    }
    rbd = RepairableRBD(
        ONE,
        {"a": unit},
        shutdowns={
            "shut": {
                "period": shuts,
                "duration": 0.0,
                "opportunistic": {"a": least},
            }
        },
    )
    left = life.sf(step * np.arange(size + 2))
    fails = -np.diff(left)
    # A unit put in half way along each step: what it is yet to see.
    count = np.zeros(size + 1)
    for at in range(size - 1, -1, -1):
        shut = math.ceil((at + early + 1) / cells) * cells
        lasts = min(shut - at, after + 1, size - at)
        rest = (count[at : at + lasts] + count[at + 1 : at + lasts + 1]) / 2
        known = fails[:lasts] @ (1 + rest) + left[lasts] * count[at + lasts]
        count[at] = known / (1 - fails[0] / 2)
    yield counted(
        "cost opportunistic", rbd, size * step, float(count[0]), rng, 4000
    )


@drawn("closed form: Erlang's loss formula, whatever the lead time's law")
def waiting_for_a_spare(rng):
    """A unit replaced at once if a spare is on the shelf, of which each one
    used is ordered again: down while more than the stock are on order."""
    stock, lead = int(rng.integers(0, 4)), float(rng.uniform(5, 200))
    load = 10 ** float(rng.uniform(-0.7, 0.7))
    unit = a_component(
        load / lead, 1.0, spares={"stock": stock, "lead_time": lead}
    ) | {"repairability": "instant"}
    terms = [load**k / math.factorial(k) for k in range(stock + 2)]
    run = RepairableRBD(ONE, {"a": unit}).availability(
        2000 * lead,
        mc_samples=40,
        seed=int(rng.integers(2**31)),
        control_variate=False,
    )
    yield shared.estimated(
        SAID + "availability spares",
        run.mean_availability_interval(),
        1 - terms[-1] / sum(terms),
    )


@drawn("closed form: the time down in a cycle over its length")
def replaced_when_its_spare_is_in(rng):
    """A unit replaced at an age, with no spare held: one is ordered as it
    fails or comes to the age, and until it is in the unit runs on."""
    mean = float(rng.uniform(200, 1500))
    life, interval = wearing(rng, mean), mean * float(rng.uniform(0.2, 1.2))
    lead = mean * 10 ** float(rng.uniform(-1.5, 0))
    unit = {
        "reliability": life,
        "repairability": "instant",
        "preventive": {
            "policy": "age",
            "interval": interval,
            "duration": "instant",
        },
        "spares": {"stock": 0, "lead_time": lead},
    }
    x = np.linspace(0, interval, 4001)
    cycle = np.trapezoid(life.sf(x), x) + lead
    x = np.linspace(interval, interval + lead, 4001)
    down = np.trapezoid(life.ff(x), x)
    run = RepairableRBD(ONE, {"a": unit}).availability(
        3000 * mean,
        mc_samples=20,
        seed=int(rng.integers(2**31)),
        control_variate=False,
    )
    yield shared.estimated(
        SAID + "availability spares",
        run.mean_availability_interval(),
        1 - down / cycle,
    )


@problem(HOW)
def a_run_sent_out_in_shards():
    """A run whose simulations are worked out in shards, plainly and given
    one node's histories."""
    diagram, until = two_warm_spares(), 400.0
    right = 1 - diagram.chain().follow([until]).count("downtime")[0] / until
    for conditional in (False, True):
        run = diagram.rbd().availability(
            until,
            mc_samples=3000,
            seed=11,
            shard_map=map,
            control_variate=False,
            conditional=conditional,
        )
        yield shared.estimated(
            f"{SAID}availability mean_availability in shards",
            run.mean_availability_interval(),
            right,
        )


@drawn(HOW)
def tested_for_ever_so_long(rng):
    """A unit tested in no time, whose state now is that of one long in
    service, some time after its last test."""
    step, mean = float(rng.uniform(0.3, 2)), float(rng.uniform(200, 1500))
    every = max(5, int(mean * 10 ** rng.uniform(-1, 0.3) / step))
    unit = Unit(lengths(rng, mean), tested=(every, every, None, 1.0, 1))
    diagram = Diagram([Alone("a", unit)], ONE, step=step)
    since = int(rng.integers(1, every))
    steps = and_a_date(rng.integers(1, 5 * every, 5), every, since)
    settled = math.ceil(40 * mean / step / every) * every + since
    long = np.r_[settled, settled + steps]
    at = diagram.chain().follow(long, step, diagram.schedule(long.max()))
    down = at.probability(lambda s: not diagram.working(s))
    rbd = diagram.rbd()
    state = {"a": NodeState(stationary=True, since_scheduled=since * step)}
    given = functools.cache(
        lambda: rbd.point_unavailability(steps * step, state=state)
    )
    for i in range(len(steps)):
        yield Answer(
            SAID + "point_unavailability stationary",
            lambda i=i: given()[i],
            down[i + 1],
        )
    for name, count in (("failures", "failures"), ("downtime", "downtime")):
        yield Answer(
            f"{SAID}expected_events node_{name} stationary",
            lambda name=name: getattr(
                rbd.expected_events(steps[-1] * step, state=state),
                "node_" + name,
            )["a"],
            at.count(("a", count))[-1] - at.count(("a", count))[0],
        )


@drawn("closed form: a chain of how many of the two are down")
def what_a_pair_a_cause_strikes_carries(rng):
    """The chance of each capacity of two alike units that a common cause
    may fail together: at each time, and in the long run."""
    mean, share = float(rng.uniform(200, 1500)), float(rng.uniform(0.05, 0.9))
    fails, mended = 1 / mean, 10 ** float(rng.uniform(0, 2.5)) / mean
    amount = float(rng.uniform(1, 100))
    own = (1 - share) * fails
    rates = np.array(
        [
            [0.0, 2 * own, share * fails],
            [mended, 0.0, fails],
            [0.0, 2 * mended, 0.0],
        ]
    )
    np.fill_diagonal(rates, -rates.sum(axis=1))
    unit = a_component(fails, mended)
    rbd = RepairableRBD(
        repairable.SHAPES["parallel"][1],
        {"a": unit, "b": unit},
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(share))],
        capacity={"a": amount, "b": amount},
    )

    def chances(found):
        return np.array(
            [
                found.probabilities[
                    np.isclose(found.levels, (2 - n) * amount)
                ].sum()
                for n in range(3)
            ]
        )

    for t in mean * 10 ** rng.uniform(-3, 1, 3):
        yield Answer(
            SAID + "point_capacity probabilities",
            lambda t=t: chances(rbd.point_capacity(t)),
            linalg.expm(rates * t)[0],
        )
    balance = np.vstack([rates.T, np.ones(3)])
    yield Answer(
        SAID + "capacity_distribution probabilities",
        lambda: chances(rbd.capacity_distribution()),
        np.linalg.lstsq(balance, [0, 0, 0, 1], rcond=None)[0],
    )


@drawn("the matrix exponential, in 150 digits, of how many parts work")
def large_groups(rng):
    """Nine to sixteen alike parts that fail together, or up to ten that
    shocks fail, so many of them needed: each repaired as it fails, or all of
    those down as they are tested together."""
    outside, tested = rng.random() < 0.3, rng.random() < 0.4
    size = int(rng.integers(9, 11 if outside else 17))
    k, mean = int(rng.integers(1, size + 1)), float(rng.uniform(300, 3000))
    alone, hits = 1 / mean, [0.0] * size
    rate, chance, lethal = 0.0, 0.0, 0.0
    model: Any
    if outside:
        rate, lethal = 0.3 / mean, float(rng.choice([0.0, 0.01])) / mean
        chance = float(rng.uniform(0.1, 0.9))
        model = Shocks(rate, chance, lethal)
    else:
        if rng.random() < 0.3:
            kind, numbers = "beta", [float(rng.uniform(0.01, 0.3))]
            model = BetaFactor(*numbers)
        else:
            kind, numbers = "mgl", rng.uniform(0.05, 0.5, size - 1).tolist()
            model = MGL(*numbers, basis="rate")
        # How often a cause of just so many parts strikes.
        hits = [c / mean for c in shared_shares(kind, numbers, size)]
        alone = 0.0
    mended, interval = 10 ** float(rng.uniform(0, 2.5)) / mean, 0.2 * mean
    rates = {}
    for n in range(size + 1):
        if n < size and not tested:
            rates[n, n + 1] = (size - n) * mended
        for h in range(1, n + 1):
            # Of so many at work it fails just h, and of the rest any.
            shared = math.fsum(
                hits[h + j - 1] * math.comb(size - n, j)
                for j in range(size - n + 1)
            )
            shock = rate * chance**h * (1 - chance) ** (n - h)
            rates[n, n - h] = (
                math.comb(n, h) * (shared + shock)
                + (n * alone if h == 1 else 0)
                + (lethal if h == n else 0)
            )
    amount = float(rng.integers(1, 100))
    system = chains.States(
        rates,
        [n * amount if n >= k else 0.0 for n in range(size + 1)],
        [0.0] * size + [1.0],
    )
    names = [f"a{i}" for i in range(size)]
    unit: Dict[str, Any] = {"reliability": exponential_life(mean)}
    if tested:
        unit["inspection"] = {"interval": interval}
        unit["repairability"] = "instant"
    else:
        unit["repairability"] = surv.Exponential.from_params([mended])
    rbd = RepairableRBD(
        [e for name in names for e in (("s", name), (name, "t"))],
        dict.fromkeys(names, unit),
        k={"t": k},
        ccf_groups=[CCFGroup(names, model)],
        capacity=dict.fromkeys(names, amount),
    )
    times = (1.0 if tested else 2.0) * interval * rng.uniform(0.01, 0.99, 3)
    window = interval if tested else 2.0 * interval
    with mpmath.workdps(chains.DIGITS):
        at = [system.followed(time)[0] for time in times]
        spent = system.followed(window)[1]
        # (Tested, every test begins the same again.)
        share = (
            [time / mpmath.mpf(window) for time in spent]
            if tested
            else system.settled()
        )
        levels = system.by_level(share)
        then = system.by_level(at[-1])
        down, often = float(system.failed(share)), system.failures(share)
        if not tested:
            # One chosen part works, or not, as likely as any other.
            works, fails = (
                mpmath.fsum(p * given(n) for n, p in enumerate(share) if on(n))
                / mpmath.fsum(p * given(n) for n, p in enumerate(share))
                for given, on in (
                    (lambda n: n, lambda n: n < k),
                    (lambda n: size - n, lambda n: n < k),
                )
            )
            gained = float(fails - works)
    later = times + (2 * interval if tested else 0.0)
    said = SAID + "{} of a large group"
    yield Answer(
        said.format("mean_unavailability"), rbd.mean_unavailability, down
    )
    yield Answer(
        said.format("system_failure_frequency"),
        rbd.system_failure_frequency,
        float(often),
    )
    yield Answer(
        said.format("capacity_distribution probabilities"),
        lambda: chains.shares_at([*levels], rbd.capacity_distribution()),
        [*levels.values()],
    )
    yield Answer(
        said.format("point_unavailability"),
        lambda: rbd.point_unavailability(later),
        [float(system.failed(p)) for p in at],
    )
    yield Answer(
        said.format("point_capacity probabilities"),
        lambda: chains.shares_at([*then], rbd.point_capacity(later[-1])),
        [*then.values()],
    )
    yield Answer(
        said.format("expected_events system_failures"),
        lambda: rbd.expected_events(window).system_failures,
        float(system.failures(spent)),
    )
    if not tested:
        yield Answer(
            said.format("birnbaum_importance"),
            lambda: rbd.birnbaum_importance()["a0"],
            gained,
        )


@problem(HOW)
def a_warm_pair_with_a_crew_each():
    """A unit and its spare, which ages at three tenths of the pace, of
    lives and repairs in stages, each repaired as it fails: in the long
    run."""
    pair = Group(
        "a",
        Stages(((1.0, 3, 3 / 1000),)),
        Stages(((1.0, 2, 2 / 300),)),
        2,
        dormancy=0.3,
    )
    diagram = Diagram([pair], ONE)
    yield from long_run(diagram.rbd(), diagram, {})


@drawn(HOW + "; each change is whose failure or repair it is")
def how_fast_it_changes(rng):
    """How fast the availability of a unit on a calendar, beside one that is
    not, is changing at times between its dates; or that of units as they
    are found."""
    if rng.random() < 0.4:
        diagram = found_in_a_state(rng)
        every = max(diagram.period or 0, 200)
        dates = diagram.schedule(5 * every)
        kept = [t for t, _ in dates]
        times = np.setdiff1d(rng.integers(1, 5 * every, 4), kept)
    else:
        # (A step a computer adds up without rounding.)
        step = int(rng.integers(3, 20)) / 8
        unit = on_a_calendar(rng, step)
        every = (unit.replaced or unit.tested)[0]
        diagram = Diagram(
            [
                Alone("a", unit),
                Alone("b", Unit(steady(1 / 900), steady(1 / 70))),
            ],
            repairable.SHAPES["parallel"][1],
            step=step,
        )
        times = between_dates(rng.integers(1, 5 * every, 5), every)
    if len(times):
        yield from rates_of_change(diagram, times)


@drawn("a renewal equation solved in small steps; simulated")
def still_through_a_shutdown(rng):
    """A unit that wears and is renewed as it fails, and stands still while
    the plant is shut: it fails as often as in the time the plant runs."""
    mean = float(rng.uniform(200, 1500))
    life = wearing(rng, mean, 2)
    period = mean * float(rng.uniform(0.2, 1))
    lasts = period * float(rng.uniform(0.1, 0.6))
    shuts = int(rng.integers(2, 7))
    until = (shuts + float(rng.uniform(0.7, 0.99))) * period
    unit = {
        "reliability": life,
        "repairability": "instant",
        "repair_cost": 1.0,
    }
    rbd = RepairableRBD(
        ONE,
        {"a": unit},
        shutdowns={
            "shut": {"period": period, "duration": lasts, "idle_ageing": False}
        },
    )
    ran = until - shuts * lasts
    right = renewed_early(life, math.inf, np.zeros_like, ran)
    yield counted("cost idle", rbd, until, right, rng, 2500)


@drawn("a renewal equation, or the chain, on the clock of the hours run")
def tended_by_the_hours_it_runs(rng):
    """A unit that runs a share of the time that changes, mended in no time
    and replaced, or tested, each so many running hours: what it does by a
    time is what one that always runs does by the hours run."""
    spans, eighths = 8 * rng.integers(10, 80, 4), rng.integers(1, 9, 4)
    shares = eighths / 8
    ends, ran = np.cumsum(spans), np.cumsum(spans * eighths // 8)
    plan = DutySchedule(
        "hours",
        (0.0, *(float(x) for x in ends[:-1])),
        tuple(float(x) for x in shares),
    )
    mean = float(ran[-1] * rng.uniform(0.1, 0.8))
    life, every = wearing(rng, mean), mean * float(rng.uniform(0.3, 1.2))
    counted_in = {"basis": "operating", "duration": "instant"}
    unit = {
        "reliability": life,
        "repairability": "instant",
        "duty": plan,
        "preventive": {"policy": "age", "interval": every, **counted_in},
    }
    replaced = RepairableRBD(ONE, {"a": unit})

    def first(x):
        """The first unit's failures by ``x``."""
        return life.ff(np.minimum(x, every))

    exact = Restored(life, every, "kijima2", 0.0)
    count = exact.by_each_step(math.ceil(ran[-1] / every))
    steps = every / exact.cells * np.arange(len(count))
    yield Answer(
        SAID + "expected_events node_failures running hours",
        lambda: replaced.expected_events(ends.astype(float)).node_failures[
            "a"
        ],
        first(ran) + np.interp(ran, steps, count - first(steps)),
    )
    # Two tests in three may miss a failure.
    found = float(rng.uniform(0.2, 0.9))
    tests = max(2, int(mean * rng.uniform(0.1, 1)))
    kept = Unit(lengths(rng, mean), tested=(tests, tests, None, found, 3))
    system = System({"a": kept}, ONE)
    at = system.chain().follow(ran, 1.0, system.schedule(int(ran[-1])))
    # Down for longer the less of the time it runs.
    down = math.fsum(np.diff(np.r_[0.0, at.count("downtime")]) / shares)
    tested = RepairableRBD(
        ONE,
        {
            "a": {
                "reliability": kept.life.model(),
                "repairability": "instant",
                "duty": plan,
                "inspection": {
                    "interval": float(tests),
                    "coverage": found,
                    "full_test": 3.0 * tests,
                    **counted_in,
                },
            }
        },
    )
    run = tested.availability(
        float(ends[-1]),
        mc_samples=1_500,
        seed=int(rng.integers(2**31)),
        control_variate=False,
    )
    yield shared.estimated(
        SAID + "availability mean_availability running hours",
        run.mean_availability_interval(),
        1 - down / ends[-1],
    )


class InRepair(Struck):
    """Units of which the first has been under repair for ``so_far``."""

    so_far = 0.0

    def begins(self):
        first, *others = self.units.values()
        return [
            (
                math.prod(chance for chance, *_ in each),
                tuple(state for _, state, _ in each),
                {},
            )
            for each in itertools.product(
                [
                    (chance, ("repair", stage), {})
                    for chance, stage in first.repair.begins(self.so_far)
                ],
                *(unit.new() for unit in others),
            )
        ]


@drawn(HOW)
def a_cause_and_a_repair_under_way(rng):
    """Two units that a common cause may fail together, tested, the first in
    a repair for some time already, which takes stages."""
    mean = float(rng.uniform(300, 1500))
    every = max(60, int(mean * 10 ** rng.uniform(-0.7, 0.2)))
    share = float(rng.uniform(0.05, 0.5))
    repair = Stages(((1.0, 3, 3 / (every / rng.uniform(15, 60))),))
    since = int(rng.integers(0, every // 2))

    def unit(rate, first=every):
        return Unit(steady(rate), repair, tested=(every, first, None, 1.0, 1))

    group = InRepair(
        dict.fromkeys("ab", unit((1 - share) / mean, every - since)),
        ((share / mean, ("a", "b")),),
        dict.fromkeys("ab", unit(1 / mean)),
    )
    so_far = float(repair.mean * rng.uniform(0.2, 1.5))
    group.__dict__["so_far"] = so_far
    diagram = Diagram(
        [group],
        repairable.SHAPES[rng.choice(["series", "parallel"])][1],
        options={"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(share))]},
        state={
            "a": NodeState(
                alive=False, down_for=so_far, since_scheduled=float(since)
            ),
            "b": NodeState(age=0.0, since_scheduled=float(since)),
        },
    )
    soon = rng.integers(1, max(2, int(repair.mean)) + 1, 2)
    times = and_a_date(
        np.r_[soon, rng.integers(1, 5 * every, 3)], every, since
    )
    yield from shared.compared(diagram, times, long_run=False, tells=False)


@drawn(HOW + ", the failures it makes in each")
def how_often_between_dates(rng):
    """How often a system fails at times between the dates of its units:
    one on a calendar beside one that is not; units as they are found; a
    unit replaced on condition; or one that is a system of its own."""
    step = int(rng.integers(3, 20)) / 8
    plain = Alone("b", Unit(steady(1 / 900), steady(1 / 70)))
    edges = repairable.SHAPES[rng.choice(["series", "parallel"])][1]
    for kind in ("calendar", "found", "condition", "inside"):
        if kind == "found":
            diagram = found_in_a_state(rng)
        elif kind == "calendar":
            parts = [Alone("a", on_a_calendar(rng, step)), plain]
            diagram = Diagram(parts, edges, step=step)
        elif kind == "condition":
            old = int(rng.integers(100, 600))
            every = int(old * rng.uniform(0.3, 0.9))
            old += old % every == 0
            unit = Unit(
                Stages(((1.0, 3, 3 / 500),)),
                steady(1 / 30),
                replaced=(every, steady(1 / 10)),
            )
            diagram = Diagram([Judged("a", unit, old), plain], edges)
        else:
            within = Diagram(
                [
                    Alone("a", Unit(lengths(rng, 700.0), steady(1 / 60))),
                    dataclasses.replace(plain, name="b"),
                ],
                edges,
            )
            other = dataclasses.replace(plain, name="c")
            diagram = Diagram(
                [Inside("in", within), other],
                [("s", "in"), ("in", "c"), ("c", "t")],
            )
        until = 3 * (diagram.period or 600)
        times = np.unique(rng.integers(1, until, 5))
        kept = [t for t, _ in diagram.schedule(until)]
        times = np.setdiff1d(times, kept)
        chain = diagram.chain()
        n = len(chain.states)
        if not len(times) or "failures" not in chain.names:
            continue
        at = chain.follow(times, diagram.step, diagram.schedule(until))
        fails = chain.rates[:n, n + chain.names["failures"]]
        rbd, t = diagram.rbd(), times * diagram.step
        yield Answer(
            f"{SAID}failure_frequency {kind}",
            lambda rbd=rbd, t=t, state=diagram.state: rbd.failure_frequency(
                t, state=state
            ),
            at.rows[:, :n] @ fails,
        )


@problem("closed form: one task on each date")
def one_task_on_each_date():
    """Units that hardly ever fail, replaced in no time at 1 a time on dates
    whose intervals a computer rounds: over six and a half of them each has
    been replaced six times."""
    for every in (247.47301339000353, 863.3157434275367, 100.0):
        task = {
            "policy": "block",
            "interval": every,
            "duration": "instant",
            "cost": 1.0,
        }
        unit = {
            "reliability": surv.Weibull.from_params([1e9, 3.0]),
            "repairability": "instant",
            "preventive": task,
        }
        rbd = RepairableRBD(ONE, {"a": unit})
        run = rbd.cost(
            6.5 * every, mc_samples=2, seed=1, control_variate=False
        )
        yield Answer(SAID + "cost on dates", run.mean, 6.0)


# What is paid by the date, and what is left at the end.


@drawn("the next replacement of a unit put in at each time, in small steps")
def replaced_at_a_calendar_s_prices(rng):
    """A unit replaced at a plant's stops, dear and cheap ones, once it is
    as old as a policy asks at each, and at each failure for more: what it
    costs, given the ages of the policy."""
    cells = 150
    mean = float(rng.uniform(300, 1500))
    life = wearing(rng, mean, 2)
    period = 5.0 * int(mean * rng.uniform(0.1, 0.5) / 5)
    many, fails = int(rng.integers(2, 5)), float(rng.uniform(8, 30))
    prices = {"often": float(rng.uniform(1.5, 4)), "rare": 1.0}
    part = NonRepairable(
        life, unplanned_cost=fails, opportunity_costs=dict(prices)
    )
    stops = [
        Opportunity("often", period=period),
        Opportunity("rare", period=many * period),
    ]
    policy = part.optimal_opportunity_policy(
        Opportunities(stops, any_day=False)
    )
    # The age it asks at each stop of a cycle, and the price there.
    asks = {
        round(time / period) % many: (age, prices[kind])
        for time, kind, age, _ in policy.schedule()
    }
    step = period / cells
    size = round(float(rng.uniform(2, 5)) * mean / step)
    size += size % cells == 0
    left = life.sf(step * np.arange(size + 2))
    gone = -np.diff(left)
    cost = np.zeros(size + 1)
    for at in range(size - 1, -1, -1):
        stop, price = at // cells + 1, 0.0
        while stop * cells < size:
            age, price = asks.get(stop % many, (math.inf, 0.0))
            if (stop * cells - at) * step >= age - 1e-9 * step:
                break
            stop += 1
        lasts = min(stop * cells, size) - at
        planned = price if stop * cells < size else 0.0
        rest = (cost[at : at + lasts] + cost[at + 1 : at + lasts + 1]) / 2
        known = gone[:lasts] @ (fails + rest)
        known += left[lasts] * (planned + cost[at + lasts])
        cost[at] = known / (1 - gone[0] / 2)
    unit = {
        "reliability": life,
        "repairability": "instant",
        "replace_cost": fails,
        "preventive": {"policy": "calendar", "calendar": policy},
    }
    rbd = RepairableRBD(ONE, {"a": unit})
    yield counted(
        "cost by the calendar", rbd, size * step, float(cost[0]), rng, 1000
    )


@drawn("a renewal equation solved in small steps; simulated")
def worth_by_its_age_at_the_end(rng):
    """What a unit renewed in no time is worth at the end, which falls with
    its age, in the runs' present value: left alone, replaced at an age, and
    replaced on dates."""
    mean = float(rng.uniform(200, 1500))
    life, new = wearing(rng, mean, 1), float(rng.uniform(10, 1000))
    fades, rate = float(rng.uniform(0.5, 3)) / mean, 0.1 / 8760
    interval = mean * float(rng.uniform(0.3, 1.2))
    # In whole steps, a thousandth of the interval each.
    whole, step = 1000, interval / 1000
    size = round(mean * float(rng.uniform(1.5, 4)) / step)
    size += size % whole == 0
    until = size * step
    for policy in (None, "age", "block"):
        cells, tasks = size, ()
        if policy == "age":
            tasks = (AgePolicy(interval, duration="instant"),)
        elif policy == "block":
            cells = size % whole
            tasks = (BlockPolicy(interval, duration="instant"),)
        # What one put in with so long to go is worth in the end.
        x = step * np.arange(cells + 1)
        left = life.sf(x)
        gone, kept = -np.diff(left), new * np.exp(-fades * x) * left
        most = whole if policy == "age" else cells + 1
        worth = np.zeros(cells + 1)
        worth[0] = new
        for k in range(1, cells + 1):
            m = min(k, most)
            ends = worth[k - np.arange(m + 1)]
            worth[k] = gone[1:m] @ (ends[1:-1] + ends[2:]) / 2
            worth[k] += gone[0] * ends[1] / 2
            worth[k] += left[most] * worth[k - most] if k > most else kept[k]
            worth[k] /= 1 - gone[0] / 2
        plan = UnitPlan(
            life,
            "instant",
            tasks=tasks,
            # (Something has to have a price: it is never down.)
            prices=Prices(downtime=1.0),
            salvage=lambda age: new * np.exp(-fades * age),
        )
        seed = int(rng.integers(2**31))
        run = shared.Asked(
            lambda plan=plan, seed=seed: plan.npv_distribution(
                until, discount_rate=rate, mc_samples=2000, seed=seed
            )
        )
        yield run.estimated(
            f"UnitPlan.npv_distribution mean salvage {policy}",
            lambda it: it.mean_interval(),
            math.exp(-rate * until) * worth[-1],
        )


class Planned(Diagram):
    """A diagram with work at given times and none after them: asked of no
    time as late as its ``period``."""

    period = 10**7


@drawn(HOW + "; each change is whose failure or repair it is")
def how_fast_other_plans_change(rng):
    """How fast the availability is changing, and how often the system
    fails, between the times that a unit is replaced at and no more after,
    or of a node that is a system of its own."""
    step, mean = int(rng.integers(3, 20)) / 8, float(rng.uniform(200, 1500))
    dates = np.cumsum(rng.integers(5, max(6, int(mean / step)), 3)).tolist()
    planned = Unit(
        lengths(rng, mean),
        lengths(rng, mean * 10 ** rng.uniform(-2, -0.7), 2),
        replaced=(
            tuple(dates),
            lengths(rng, mean * 10 ** rng.uniform(-2, -1), 1),
        ),
    )
    plain = Alone("b", Unit(steady(1 / 900), steady(1 / 70)))
    within = Diagram(
        [
            Alone("a", Unit(lengths(rng, mean), steady(1 / 60))),
            plain,
        ],
        repairable.SHAPES["parallel"][1],
        step=step,
    )
    other = Alone("c", Unit(steady(1 / 500), steady(1 / 30)))
    diagrams = [
        Planned(
            [Alone("a", planned), plain],
            repairable.SHAPES["parallel"][1],
            step=step,
        ),
        Diagram(
            [Inside("in", within), other],
            [("s", "in"), ("in", "c"), ("c", "t")],
            step=step,
        ),
    ]
    for diagram in diagrams:
        times = np.unique(rng.integers(1, 2 * dates[-1], 5))
        times = np.setdiff1d(times, dates)
        yield from rates_of_change(diagram, times)


@drawn(HOW)
def on_hours_that_change(rng):
    """A unit mended in no time whose hours change, whose failures a test
    finds, beside another: how likely the system is to be down, and how
    fast that is changing."""
    spans, eighths = 8 * rng.integers(10, 80, 4), rng.integers(1, 9, 4)
    ends, ran = np.cumsum(spans), np.cumsum(spans * eighths // 8)
    plan = DutySchedule(
        "hours",
        (0.0, *(float(x) for x in ends[:-1])),
        tuple(float(x) for x in eighths / 8),
    )
    life = lengths(rng, float(ran[-1] * rng.uniform(0.1, 0.8)))
    fails, mended = 1 / 300, 1 / 40
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": {
                "reliability": life.model(),
                "repairability": "instant",
                "duty": plan,
            },
            "b": a_component(fails, mended),
        },
    )
    # A step after each change of its hours, and what it has run by then.
    i = np.arange(4)
    t = (ends - spans + 3)[i].astype(float)
    x = np.r_[0, ran[:-1]] + 3 * eighths / 8
    chain = System({"a": Unit(life)}, ONE).chain()
    at = chain.follow(np.rint(8 * x).astype(int), 1 / 8)
    n = len(chain.states)
    rate = at.rows[:, :n] @ chain.rates[:n, n + chain.names["failures"]]
    both = fails + mended
    up = 1 - fails / both * -np.expm1(-both * t)
    yield Answer(
        SAID + "failure_frequency running hours",
        lambda: rbd.failure_frequency(t),
        rate * eighths / 8 * up + fails * up,
    )
    yield Answer(
        SAID + "expected_events node_failures running hours",
        lambda: rbd.expected_events(t).node_failures["a"],
        at.count(("a", "failures")),
    )


def of_each_kind_together(rng):
    """Systems whose units depend on each other, one of each kind: few repair
    crews, beside a system of its own; a common cause, revealed or found by
    tests; and spares."""
    while True:
        found = shared.with_a_system_inside(rng)
        if found.options and not found.state:
            break
    yield "crews and a system", found
    while True:
        found = shared.with_common_causes(rng, 3)
        if "repair_crews" not in found.options and not found.state:
            break
    yield "a common cause", found
    found, _, _ = shared.tested_with_common_causes(rng)
    yield "a common cause and tests", found
    yield "spares", shared.with_spares(rng)


@drawn(HOW + "; each change is whose failure or repair it is")
def whose_changes_when_together(rng):
    """How fast each kind's availability is changing, and by whose failures
    and repairs; and whose failures fail it."""
    for kind, diagram in of_each_kind_together(rng):
        until = 3 * (diagram.period or round(1000 / diagram.step))
        kept = [t for t, _ in diagram.schedule(until)]
        times = np.setdiff1d(rng.integers(1, until, 4), kept)
        for answer in rates_of_change(diagram, times):
            # (Who has what part in a jump is for units apart.)
            if "jumps" not in answer.result:
                yield dataclasses.replace(
                    answer, result=f"{answer.result}, {kind}"
                )
        if not diagram.steady and "tests" not in kind:
            yield from whose_failures(diagram, times)


@drawn(HOW)
def stages_of_one_found_down(rng):
    """How much a unit carries that wears through stages, called on now
    with a chance that it does not start, or down for some time already."""
    mean = float(rng.uniform(200, 1500))
    stages = tuple(
        (level, lengths(rng, mean * float(rng.uniform(0.2, 0.6)), 2))
        for level in (100.0, 60.0)
    )
    repair = lengths(rng, mean * 10 ** rng.uniform(-1.5, -0.5), 2)
    unit = Degrading("a", stages, repair)
    down_for = float(repair.mean * rng.uniform(0.2, 1.5))
    chance = float(rng.uniform(0.2, 0.95))
    new = {s: c for c, s, _ in unit.begins()}
    under_way = {("repair", s): c for c, s in repair.begins(down_for)}
    failed = {("repair", s): c for c, s in repair.begins()}
    mixed = {s: chance * c for s, c in new.items()}
    mixed |= {s: (1 - chance) * c for s, c in failed.items()}
    rbd = Diagram([unit], ONE).rbd()
    t = np.unique(rng.integers(1, int(3 * mean), 4))
    chain = Diagram([unit], ONE).chain()
    for state, start in (
        (NodeState(alive=False, down_for=down_for), under_way),
        (NodeState(start_probability=chance), mixed),
    ):
        row = np.zeros_like(chain.start)
        for own, c in start.items():
            # A diagram's state is a tuple of its parts'.
            row[chain.index[own if own in chain.index else (own,)]] += c
        begun = copy.copy(chain)
        begun.start = row
        at = begun.follow(t)
        for level, _ in stages:
            yield Answer(
                SAID + "point_capacity probabilities, from a state",
                lambda level=level, state=state: _chance_of(
                    rbd.point_capacity(t.astype(float), state={"a": state}),
                    level,
                ),
                at.probability(
                    lambda s, level=level: s[0][0] == "up"
                    and stages[s[0][1]][0] == level
                ),
            )


def _chance_of(found, level):
    return found.probabilities[np.asarray(found.levels) == level].sum(axis=0)
