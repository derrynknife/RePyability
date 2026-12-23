"""Repairable diagrams, against the chain of their states."""

import functools
from dataclasses import replace

import numpy as np

from repyability.tests.accuracy.standard import SMALLEST, Answer, drawn
from repyability.tests.accuracy.systems import Stages, System, Unit
from repyability.tests.accuracy.unrepaired import slopes_beside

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


def a_life(rng, mean, most=5, one=False) -> Stages:
    """A life of the mean given, of a shape drawn; at times, a share of the
    units are dead on arrival, or never fail."""
    life, what = a_time(rng, mean, most, one), rng.random()
    if what > 0.3 or len(life.routes) > 1:
        return life
    share = float(rng.uniform(0.01, 0.5))
    return replace(life, **{"at_once" if what < 0.15 else "never": share})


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
        "RepairableRBD.point_availability",
        lambda: rbd.point_availability(t, state=state),
        at.probability(system.working),
    )
    x = t[t > 0]
    down_for = at.count("downtime")[t > 0]
    yield Answer(
        "RepairableRBD.mission_unavailability",
        lambda: rbd.mission_unavailability(x, state=state),
        down_for / x,
    )
    yield Answer(
        "RepairableRBD.mission_availability",
        lambda: rbd.mission_availability(x, state=state),
        (x - down_for) / x,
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
        yield from _for_ever(rbd, system, chain)


def _for_ever(rbd, system: System, chain):
    """What a diagram says of the long run, beside the chain's."""
    period = system.period
    ever = chain.long_run(system.step, period, system.schedule(period or 0))
    down, fails = ever.get("downtime", 0.0), ever.get("failures", 0.0)
    right = {
        "mean_unavailability": down,
        "mean_availability": 1 - down,
        "system_failure_frequency": fails,
    }
    if fails > SMALLEST:
        right["mean_time_between_failures"] = 1 / fails
    stops = fails + ever.get("planned outages", 0.0)
    if stops > SMALLEST:
        right["mean_up_time"] = (1 - down) / stops
        right["mean_down_time"] = down / stops
    for method, value in right.items():
        yield Answer(f"RepairableRBD.{method}", getattr(rbd, method), value)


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
        units[name] = Unit(a_life(rng, mean, 4), repair)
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
            a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 4, one=True),
            a_time(rng, mean * 10 ** rng.uniform(-4, -1), 2, one=True),
            replaced=(every * int(rng.integers(1, 4)), time),
        )
    system = System(units, edges, votes)
    yield from compared(system, drawn_times(rng, 20 * mean, 1))


def a_first_test(rng, every):
    """When the first of the tests comes: at an interval, as often as not,
    or before it, however soon after the start."""
    return every if rng.random() < 0.5 else int(every ** rng.random())


def and_after_tests(rng, times, tested):
    """The ``times``, and some soon after a test (``tested``: how often,
    and the first), where what a test and its repair take shows."""
    every, first = tested
    tests = first + every * rng.integers(0, 1 + times[-1] // every, 4)
    return np.unique(
        np.r_[times, tests, tests + (every ** rng.random(4)).astype(int)]
    )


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
    """Units whose failures are hidden until a test finds them: all tested
    and renewed in no time, or the tests and repairs taking time, and some
    of the tests missing failures; staggered or not."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = max(2, int(mean * 10 ** rng.uniform(-1, 0.5)))
    timed = rng.random() < 0.6
    for name in names:
        time = repair = None
        if timed and rng.random() < 0.7:
            time = a_time(rng, every * 10 ** rng.uniform(-4, -1.5), 1)
        if timed and rng.random() < 0.8:
            repair = a_time(rng, every * 10 ** rng.uniform(-4, -1), 1)
        first = a_first_test(rng, every)
        found, full = 1.0, 1
        if timed and rng.random() < 0.6:
            found = float(rng.uniform(0.3, 0.99))
            full = int(rng.integers(2, 5))
        units[name] = Unit(
            a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True),
            repair,
            tested=(every, first, time, found, full),
        )
    system = System(units, edges, votes)
    times = and_after_tests(
        rng, drawn_times(rng, 20 * mean, 1), (every, first)
    )
    yield from compared(system, times)


@drawn(HOW)
def a_tested_unit_that_wears(rng):
    """One unit of a life that hardly varies, tested from soon after it is
    new or not, the tests and the repairs taking time or none."""
    mean, stages = 1000.0, int(np.exp(rng.uniform(np.log(4), np.log(100))))
    every = int(mean * 10 ** rng.uniform(-1, 0.3))
    first = a_first_test(rng, every)

    def takes():
        mean = every * 10 ** rng.uniform(-4, -1.5)
        return a_time(rng, mean, 2, one=True) if rng.random() < 0.75 else None

    time, repair = takes(), takes()
    names, edges, votes = SHAPES["one"]
    unit = Unit(
        Stages(((1.0, stages, stages / mean),)),
        repair,
        tested=(every, first, time, 1.0, 1),
    )
    times = and_after_tests(
        rng, drawn_times(rng, 20 * mean, 1), (every, first)
    )
    yield from compared(System({"a": unit}, edges, votes), times)


@drawn(HOW)
def units_of_an_age(rng):
    """Repaired units, up at ages of their own at the start."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        units[name] = Unit(
            a_life(rng, mean, 4),
            a_time(rng, mean * 10 ** rng.uniform(-4, -0.5), 2),
            age=float(mean * rng.uniform(0, 2)) if rng.random() < 0.8 else 0,
        )
    system = System(units, edges, votes, step=1 / 16)
    times = drawn_times(rng, 20_000, system.step)
    yield from compared(system, times, long_run=False)


# -- how each result moves with each number -----------------------------------


def priced(rng, system: System) -> System:
    """The ``system`` at prices drawn: of each unit's repairs, tasks, tests
    and time down, and of the system's own time down."""
    prices = {"downtime": float(10 ** rng.uniform(0, 3))}
    for name, unit in system.units.items():
        due = {
            "corrective": True,
            "downtime": True,
            "preventive": unit.replaced,
            "inspections": unit.tested,
        }
        for count in filter(due.get, due):
            prices[name, count] = float(10 ** rng.uniform(1, 4))
    return replace(system, prices=prices)


def moved(system: System, times=None):
    """How a system's results move with each number of each unit, beside the
    chain's, in proportion, so the same in any unit: its unavailability at
    the ``times``, or, for one time, that over the window to it and its cost
    per hour, or both in the long run for none. Each slope is held to a
    hundredth of the value that it is a slope of at least."""
    rbd, state = system.rbd(), system.state
    last = 0 if times is None else int(np.max(times))

    def down(state):
        return not system.working(state)

    def values(system):
        """What is asked, one after another."""
        if times is None:
            period = system.period
            schedule = system.schedule(period or 0)
            ever = system.chain().long_run(system.step, period, schedule)
            cost = system.spent(lambda count: ever.get(count, 0.0))
            return np.array([ever.get("downtime", 0.0), cost])
        at = system.chain(until=last).follow(
            np.atleast_1d(times), system.step, system.schedule(last)
        )
        if np.ndim(times):
            return at.probability(down)
        cost = system.spent(at.count)
        return np.r_[at.count("downtime"), cost] / (last * system.step)

    asked: dict = {"of": ("availability", "cost_rate")}
    results = ["window", "window cost_rate"]
    if times is None:
        results = ["long run", "long run cost_rate"]
    elif np.ndim(times):
        asked = {"x": np.asarray(times) * system.step, "state": state}
        results = ["at times"]
    else:
        asked |= {"window": last * system.step, "state": state}
    slopes = system.slopes(values)
    right = np.array([*slopes.values()])

    @functools.cache
    def given():
        """The package's, as ``values`` has them: of the unavailability, not
        of the availability."""
        found = rbd.parameter_sensitivity(**asked)
        found = found if "of" in asked else {"availability": found}
        rows = []
        for unit, name in slopes:
            by = system.units[unit].numbers(system.step)[name].value
            each = [of[unit][name] for of in found.values()]
            rows.append(by * np.hstack([-each[0], *each[1:]]))
        return np.array(rows)

    size = slopes_beside(right, values(system), 1e-2)
    parts = [slice(None)] if len(results) == 1 else [0, 1]
    for result, part in zip(results, parts):
        yield Answer(
            f"RepairableRBD.parameter_sensitivity {result}",
            lambda part=part: given()[:, part],
            right[:, part],
            size=size[:, part],
        )


def asked_when(rng, times):
    """Some of the ``times``, or one, for a window, or none, for the long
    run."""
    few = np.sort(rng.choice(times, 4, replace=False))
    return [few, int(times[-1]), None][rng.integers(3)]


@drawn(HOW)
def numbers_moved(rng):
    """How the results move with the rates and shares of a unit's or two
    units' lives and repairs."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        repair = a_time(rng, mean * 10 ** rng.uniform(-5, 0), 3, one=True)
        units[name] = Unit(a_life(rng, mean, 4, one=True), repair)
    system = priced(rng, System(units, edges, votes, step=1 / 64))
    times = drawn_times(rng, 10_000, system.step)
    yield from moved(system, asked_when(rng, times))


@drawn(HOW)
def plans_moved(rng):
    """How they move with the numbers of planned replacements and of the
    tests that find hidden failures: how often, when the first is, how long
    each takes and what share of the failures a test finds."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    step, mean = 1e-4, 1000 * np.exp(rng.uniform(-1, 1))
    every = an_interval(rng, mean / np.sqrt(10)) / step
    for_ever = rng.random() < 1 / 3

    def takes(share, at_times_none):
        if rng.random() < at_times_none:
            return None
        longest = every * step * 10 ** rng.uniform(-4, share)
        return a_time(rng, longest, 2, one=True)

    units, dates = {}, []
    for name in names:
        life = a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True)
        # In the long run, the others' dates are averaged over: see
        # ``shared_dates_moved``.
        kinds = ["plain"] if for_ever and units else ["tested", "replaced"]
        kind, own = rng.choice(kinds), int(every * rng.integers(1, 3))
        first = own
        if kind == "plain":
            units[name] = Unit(life, takes(-1, 0.0))
            continue
        if kind == "replaced":
            units[name] = Unit(
                life, takes(-1, 0.0), replaced=(own, takes(-1.5, 0.3))
            )
        else:
            first = a_first_test(rng, own)
            found, full = 1.0, 1
            if rng.random() < 0.5:
                found, full = float(rng.uniform(0.3, 0.99)), 3
            plan = own, first, takes(-1.5, 0.3), found, full
            units[name] = Unit(life, takes(-1, 0.2), tested=plan)
        dates.append((own, first % own))
    system = priced(rng, System(units, edges, votes, step=step))
    if for_ever:
        yield from moved(system)
        return
    # Up to 30 intervals on, not where a small move takes a date past.
    times = every * rng.uniform(0.1, 30, 40)
    for own, first in dates:
        since = (times - first) % own / own
        times = times[(since > 0.002) & (since < 0.998)]
    few = np.sort(times[:4]).astype(int)
    yield from moved(system, few if rng.random() < 0.5 else int(few[-1]))
