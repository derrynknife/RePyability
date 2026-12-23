"""Repairable diagrams, against the chain of their states."""

import functools

import numpy as np

from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Stages, System, Unit

HOW = "every state followed (chain.Chain), its rules from the guide"

SHAPES = {
    "one": (["a"], [("s", "a"), ("a", "t")], {}),
    "series": (["a", "b"], [("s", "a"), ("a", "b"), ("b", "t")], {}),
    "parallel": (
        ["a", "b"],
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {},
    ),
    "two of three": (
        ["a", "b", "c"],
        [("s", i) for i in "abc"] + [(i, "v") for i in "abc"] + [("v", "t")],
        {"v": 2},
    ),
    "pair and one": (
        ["a", "b", "c"],
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {},
    ),
}


def a_time(rng, mean, most=5, one=False, spread=3.0) -> Stages:
    """A time of the mean given, its shape drawn: steady or wearing, and
    unless ``one`` distribution is asked for, a mixture with early ends;
    its spread up to ``spread``."""
    kind = rng.choice(["steady", "wears", "early", "mixed"][: 2 if one else 4])
    if kind == "steady" or most == 1:
        return Stages(((1.0, 1, 1 / mean),))
    k = int(rng.integers(2, most + 1))
    if kind == "wears":
        return Stages(((1.0, k, k / mean),))
    # Two routes: a share of short ones, the rest making up the mean.
    share, short = rng.uniform(0.05, 0.5), rng.uniform(0.02, 0.5)
    long = (1 - share * short) / (1 - share)
    k = 1 if kind == "early" else k
    drawn = Stages(
        ((share, 1, 1 / (short * mean)), (1 - share, k, k / (long * mean)))
    )
    return drawn if drawn.spread <= spread else a_time(rng, mean, most)


def compared(system: System, times, long_run=True):
    """Everything a diagram says over time and in the long run, beside the
    chain's."""
    rbd, chain = system.rbd(), system.chain()
    times = np.asarray(times)
    at = chain.follow(times, system.step, system.schedule(int(times.max())))
    t, state = times * system.step, system.state

    def down(s):
        return not system.working(s)

    q = at.probability(down)
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t, state=state),
        q,
    )
    yield Answer(
        "RepairableRBD.mission_unavailability",
        lambda: rbd.mission_unavailability(t[t > 0], state=state),
        at.count("downtime")[t > 0] / t[t > 0],
    )
    said = "RepairableRBD.expected_events "

    @functools.cache
    def events():
        return rbd.expected_events(t, state=state)

    def event(field, name=None):
        if name is None:
            return lambda: getattr(events(), field)
        return lambda: getattr(events(), field).get(name, 0.0)

    for field, count in (
        ("system_failures", "failures"),
        ("system_planned_outages", "planned outages"),
        ("system_downtime", "downtime"),
    ):
        yield Answer(said + field, event(field), at.count(count))
    # The part of the downtime that is planned is measured by the whole.
    yield Answer(
        said + "system_planned_downtime",
        event("system_planned_downtime"),
        at.count("planned downtime"),
        size=at.count("downtime"),
    )
    for field, count in (
        ("node_failures", "failures"),
        ("node_corrective", "corrective"),
        ("node_preventive", "preventive"),
        ("node_inspections", "inspections"),
        ("node_downtime", "downtime"),
    ):
        for name in system.units:
            yield Answer(
                said + field, event(field, name), at.count((name, count))
            )
    if long_run:
        period = system.period
        ever = chain.long_run(
            system.step, period, system.schedule(period or 0)
        )
        yield Answer(
            "RepairableRBD.mean_unavailability",
            rbd.mean_unavailability,
            ever.get("downtime", 0.0),
        )
        yield Answer(
            "RepairableRBD.system_failure_frequency",
            rbd.system_failure_frequency,
            ever.get("failures", 0.0),
        )


def drawn_times(rng, longest, steps):
    """Times from soon after the start to ``longest``, in whole steps."""
    few = np.exp(rng.uniform(np.log(2.0), np.log(longest / steps), 9))
    return np.unique(np.r_[0, 1, few.astype(int)])


@drawn(HOW)
def repaired_units(rng):
    """Up to three units, each with a life and a repair of a shape of its
    own, in a drawn arrangement."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        repair = a_time(rng, mean * 10 ** rng.uniform(-5, 0), 3)
        units[name] = Unit(a_time(rng, mean, 4), repair)
    system = System(units, edges, votes, step=1 / 64)
    yield from compared(system, drawn_times(rng, 20_000, system.step))


def an_interval(rng, mean):
    """A planned interval in whole hours: a hundredth of the mean life to
    ten times it."""
    return max(1, int(mean * 10 ** rng.uniform(-2, 1)))


@drawn(HOW)
def replaced_units(rng):
    """Units replaced on dates (block replacement), each in no time or in a
    drawn time, some of them sharing their dates."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = an_interval(rng, mean)
    for name in names:
        time = None
        if rng.random() < 0.7:
            time = a_time(rng, every * 10 ** rng.uniform(-4, -1), 2, one=True)
        units[name] = Unit(
            a_time(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 4, one=True),
            a_time(rng, mean * 10 ** rng.uniform(-4, -1), 2, one=True),
            replaced=(every * int(rng.integers(1, 4)), time),
        )
    system = System(units, edges, votes)
    yield from compared(system, drawn_times(rng, 20 * mean, 1))


@drawn(HOW)
def units_replaced_at_given_times(rng):
    """Units replaced at given times and no more after the last, each in no
    time or in a drawn time, some of them sharing their times."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    gaps = [an_interval(rng, mean) for _ in range(rng.integers(1, 6))]
    dates = np.cumsum(gaps).tolist()
    for name in names:
        time = None
        if rng.random() < 0.7:
            time = a_time(rng, mean * 10 ** rng.uniform(-5, -1), 2, one=True)
        own = tuple(t for t in dates if rng.random() < 0.7) or (dates[0],)
        units[name] = Unit(
            a_time(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 4, one=True),
            a_time(rng, mean * 10 ** rng.uniform(-4, -1), 2, one=True),
            replaced=(own, time),
        )
    system = System(units, edges, votes)
    times = drawn_times(rng, 20 * mean, 1)
    # Soon after some of the times too.
    soon = rng.choice(dates, 3) + rng.integers(1, 50, 3)
    yield from compared(system, np.union1d(times, soon), long_run=False)


@drawn(HOW)
def units_replaced_on_condition(rng):
    """Units inspected at intervals, and replaced at an inspection that finds
    them likely to fail before the next, each in no time or in a drawn
    time."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    interval = 1 + an_interval(rng, mean)
    for name in names:
        time = None
        if rng.random() < 0.7:
            longest = interval * 10 ** rng.uniform(-4, -1)
            time = a_time(rng, longest, 2, one=True)
        every = interval * int(rng.integers(1, 3))
        age = int(every * (rng.integers(0, 3) + rng.uniform(0, 1)))
        k = int(rng.integers(2, 5))
        units[name] = Unit(
            Stages(((1.0, k, k / (mean * np.exp(rng.uniform(-0.5, 0.5)))),)),
            a_time(rng, mean * 10 ** rng.uniform(-4, -1), 2, one=True),
            on_condition=(every, age + (age % every == 0), time),
        )
    system = System(units, edges, votes)
    yield from compared(system, drawn_times(rng, 20 * mean, 1))


@drawn(HOW)
def units_rarely_inspected(rng):
    """Units replaced on condition, inspected no more than once in one to ten
    mean lives, each in no time, in a fixed one or in one that varies."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    units, step = {}, 1 / 16
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = int(mean * 10 ** rng.uniform(0, 1) / step)
    for name in names:
        # From a hundredth of the mean life to nearly the interval.
        age = int(
            mean
            / 100
            * (0.99 * every * step / mean * 100) ** rng.random()
            / step
        )
        longest = mean * 10 ** rng.uniform(-5, 0)
        time = a_time(rng, longest, 3, one=True)
        if rng.random() < 0.2:
            time = None
        elif rng.random() < 0.3:
            time = int(min(longest / step, every / 2)) + 1
            age += (age + time) % every == 0
        # Its age is told by its chance of lasting to the next inspection,
        # which a threshold within rounding of 1 has no digits of: a life of
        # as many stages as leave it some.
        for k in range(int(rng.integers(2, 5)), 1, -1):
            life = Stages(((1.0, k, k / mean),))
            if life.outlasts((age + every) * step) > 1e-9:
                break
        repair = a_time(rng, mean * 10 ** rng.uniform(-5, 0), 3, one=True)
        units[name] = Unit(life, repair, on_condition=(every, age, time))
    system = System(units, edges, votes, step=step)
    times = drawn_times(rng, 20 * mean, step)
    # Soon after some of the inspections too.
    soon = every * rng.integers(1, 4, 3) + (every ** rng.random(3)).astype(int)
    yield from compared(system, np.union1d(times, soon))


@drawn(HOW)
def tested_units(rng):
    """Units whose failures are hidden until a test finds them: tests in no
    time or a drawn time, staggered, and missing some failures."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = max(2, int(mean * 10 ** rng.uniform(-1, 0.5)))
    for name in names:
        time = repair = None
        if rng.random() < 0.5:
            time = a_time(rng, every * 10 ** rng.uniform(-4, -1.5), 1)
        if rng.random() < 0.7:
            repair = a_time(rng, every * 10 ** rng.uniform(-4, -1), 1)
        first = every if rng.random() < 0.6 else int(rng.integers(1, every))
        found, full = 1.0, 1
        if rng.random() < 0.4:
            found, full = float(rng.uniform(0.3, 0.99)), int(
                rng.integers(2, 5)
            )
        units[name] = Unit(
            a_time(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True),
            repair,
            tested=(every, first, time, found, full),
        )
    system = System(units, edges, votes)
    yield from compared(system, drawn_times(rng, 20 * mean, 1))


@drawn(HOW)
def units_of_an_age(rng):
    """Repaired units, up at ages of their own at the start."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        units[name] = Unit(
            a_time(rng, mean, 4),
            a_time(rng, mean * 10 ** rng.uniform(-4, -0.5), 2),
            age=float(mean * rng.uniform(0, 2)) if rng.random() < 0.8 else 0,
        )
    system = System(units, edges, votes, step=1 / 16)
    times = drawn_times(rng, 20_000, system.step)
    yield from compared(system, times, long_run=False)
