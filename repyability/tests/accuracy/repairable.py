"""Repairable diagrams, against the chain of their states."""

import functools
import math
from dataclasses import replace

import numpy as np
import surpyval as surv

from repyability import PerfectReliability, RepairableRBD
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    problem,
    within,
)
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


def an_arrangement(rng):
    """One unit half the time (each unit takes its own), or up to three."""
    others = len(SHAPES) - 1
    return SHAPES[rng.choice(list(SHAPES), p=[0.5, *[0.5 / others] * others])]


def a_time(rng, mean, most=5, one=False, spread=3.0) -> Stages:
    """A time of the mean given, its shape drawn: steady or wearing, and
    unless ``one`` distribution is asked for, a mixture with early ends;
    its spread up to ``spread``."""
    kinds = ["steady", "wears", "early", "mixed"]
    kind = rng.choice(kinds[: 2 if one or spread <= LEAST_MIXED else 4])
    if kind == "steady" or most == 1:
        return Stages(((1.0, 1, 1 / mean),))
    k = int(rng.integers(2, most + 1))
    if kind == "wears":
        return Stages(((1.0, k, k / mean),))
    return a_mixture(rng, mean, 1 if kind == "early" else k, spread)


#: The spread of a mixture is at least this.
LEAST_MIXED = 1.05


def a_mixture(rng, mean, k, spread) -> Stages:
    """A share of short times and the rest longer, of ``k`` stages, of the
    mean given and a spread drawn from a little over 1 to ``spread``."""
    square = 1 + LEAST_MIXED**2 * (spread / LEAST_MIXED) ** (2 * rng.random())
    # The rest are few enough for the spread, the short ones being no time;
    # then the short ones' mean is what makes it so.
    rest = (k + 1) / k / square * rng.uniform(0.3, 0.95)
    share = 1 - rest
    a = 2 * share + (k + 1) / k * share**2 / rest
    b = (k + 1) / k * share / rest
    c = (k + 1) / k / rest - square
    short = c / (b + math.sqrt(b**2 - a * c))
    long = (1 - share * short) / rest
    return Stages(
        ((share, 1, 1 / (short * mean)), (rest, k, k / (long * mean)))
    )


def a_life(rng, mean, most=5, one=False) -> Stages:
    """A life of the mean given, of a shape drawn; at times, a share of the
    units are dead on arrival, or never fail, or some of each."""
    life, what = a_time(rng, mean, most, one), rng.random()
    if what > 0.35 or len(life.routes) > 1:
        return life
    shares = {}
    if what < 0.15 or what > 0.3:
        shares["at_once"] = float(rng.uniform(0.01, 0.45))
    if what > 0.15:
        shares["never"] = float(rng.uniform(0.01, 0.5))
    return replace(life, **shares)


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
    # (Working is one less failed: asked at one time, as each takes the
    # package as long again.)
    one = len(t) // 2
    yield Answer(
        "RepairableRBD.point_availability",
        lambda: rbd.point_availability(t[one], state=state),
        at.probability(system.working)[one],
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
        lambda: rbd.mission_availability(t[one], state=state),
        1 - at.count("downtime")[one] / t[one],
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


#: Hours, some ten to a hundred of the mean lives drawn.
FAR = 36_000


def on_dates(mean, every):
    """The last time to ask of units with work every so often: a hundred
    mean lives, or as many dates as are worked out in good time."""
    return min(100 * mean, 300 * every)


def drawn_times(rng, longest, steps):
    """Times from soon after the start to ``longest``, in whole steps."""
    few = np.exp(rng.uniform(np.log(2.0), np.log(longest / steps), 5))
    return np.unique(np.r_[0, 1, few.astype(int)])


@drawn(HOW)
def repaired_units(rng):
    """Up to three units, each with a life and a repair of a shape of its
    own, in a drawn arrangement."""
    names, edges, votes = an_arrangement(rng)
    units, longest = {}, 0.0
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        longest = max(longest, mean)
        repair = a_time(rng, mean * within(rng, TAKES), 3)
        units[name] = Unit(a_life(rng, mean, 4), repair)
    system = System(units, edges, votes, step=1 / 64)
    yield from compared(system, drawn_times(rng, 100 * longest, system.step))


def an_interval(rng, mean):
    """A planned interval in whole hours: a hundredth of the mean life to
    ten times it."""
    return max(1, int(mean * within(rng, "planned interval, in mean lives")))


#: How long a repair, a replacement or a test takes.
TAKES = "mean repair or task, as a share of the mean life"


def a_length(rng, mean, most):
    """How long a repair or a task takes on average, up to ``most``: one that
    lasts over many dates takes the package minutes, and a test is to be over
    by the next."""
    return min(mean * within(rng, TAKES), most)


@drawn(HOW)
def replaced_units(rng):
    """Units replaced on dates (block replacement), each in no time or in a
    drawn time, some of them sharing their dates."""
    names, edges, votes = an_arrangement(rng)
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = an_interval(rng, mean)
    for name in names:
        time = None
        if rng.random() < 0.7:
            time = a_time(rng, a_length(rng, mean, every), 2, one=True)
        units[name] = Unit(
            a_life(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 4, one=True),
            a_time(rng, a_length(rng, mean, 3 * every), 2, one=True),
            replaced=(every * int(rng.integers(1, 4)), time),
        )
    system = System(units, edges, votes)
    times = drawn_times(rng, on_dates(mean, every), 1)
    yield from compared(system, and_on_dates(rng, times, every))


@drawn("the state's delay equations (by_age)")
def replaced_units_at_work_at_first(rng):
    """One or two units, each replaced at an age of its own, that start in a
    repair or in a replacement that has taken some time, or new: how long each
    takes is fixed or varies, and a share of some units is dead on
    arrival."""
    from repyability.tests.accuracy.by_age import ByAge, BySteps, compared

    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    units, visits = {}, []
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-0.5, 0.5))
        life = a_life(rng, mean, one=True)
        # In parts of the time that come to the exact times as floats do.
        part = 2.0 ** np.round(np.log2(mean * 10 ** rng.uniform(-1, 0.5)) - 8)
        at = int(rng.integers(180, 360))
        works = []
        fixed = rng.random(2) < 0.5
        for each in fixed:
            if each:
                works.append(int(at ** rng.uniform(0, 1)))
            elif fixed.any():
                longest = 2 * part * at ** rng.uniform(0, 1)
                works.append(a_time(rng, longest, 2, one=True))
            else:
                longest = mean * 10 ** rng.uniform(-5, -0.5)
                works.append(a_time(rng, longest, 2, one=True))
        if rng.random() < 0.3:
            works[1] = 0 if fixed.any() else None
        down, rest = None, 0.0
        what = rng.choice(["repair", "task", "new"], p=[0.4, 0.4, 0.2])
        work = works[what == "task"]
        if what != "new" and work:
            if isinstance(work, int):
                down = str(what), int(rng.integers(0, work)) * part
                rest = work * part - down[1]
            else:
                down = str(what), float(work.mean * rng.uniform(0, 2))
        if fixed.any():
            unit = BySteps(life, works[0], at, works[1], 0, down, part)
        else:
            unit = ByAge(life, works[0], at * part, works[1], down=down)
        units[name] = unit
        busy = [w * part if isinstance(w, int) else w.mean for w in works if w]
        # When the first comes to the age, if the clock says, and others.
        every = unit.every + busy[1] if works[1] else unit.every
        visits.append((rest + unit.every, every, busy))
    # Near the first few visits of the one replaced most often.
    first, every, busy = min(visits, key=lambda visit: visit[1])
    visit = first + every * rng.integers(0, 3, 4)
    longest = 4 * every
    t = np.r_[
        longest * 10 ** rng.uniform(-4, 0, 4),
        visit + rng.choice(busy, 4) * 10 ** rng.uniform(-2, 0.5, 4),
        visit - rng.choice(busy, 4) * 10 ** rng.uniform(-2, 0.5, 4),
        # (Where the clock ends all their times: the other reference counts
        # what falls on a time as before it.)
        visit[: 4 * all(isinstance(u, BySteps) for u in units.values())],
    ]
    t = np.unique(t[(t > 0) & (t < longest)])
    yield from compared(units, edges, votes, t)


def a_first_test(rng, every, soonest=1000):
    """When the first of the tests comes: at an interval, as often as not,
    or before it, as soon as that share of one after the start."""
    if rng.random() < 0.5:
        return every
    return int(every / min(every, soonest) ** rng.random())


def and_on_dates(rng, times, every):
    """The ``times``, and some of the dates of work done ``every`` so often:
    a value there is the one just after it, and a window that ends there is
    without it."""
    dates = every * rng.integers(1, 2 + times[-1] // every, 3)
    return np.union1d(times, dates)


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
    names, edges, votes = an_arrangement(rng)
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    gaps = [an_interval(rng, mean) for _ in range(rng.integers(1, 6))]
    dates = np.cumsum(gaps).tolist()
    for name in names:
        time = None
        if rng.random() < 0.7:
            time = a_time(rng, mean * within(rng, TAKES), 2, one=True)
        own = tuple(t for t in dates if rng.random() < 0.7) or (dates[0],)
        units[name] = Unit(
            a_time(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 4, one=True),
            a_time(rng, mean * within(rng, TAKES), 2, one=True),
            replaced=(own, time),
        )
    system = System(units, edges, votes)
    times = drawn_times(rng, 100 * mean, 1)
    # Soon after some of the times too, and at some of them.
    soon = rng.choice(dates, 3) + rng.integers(1, 50, 3)
    times = np.unique(np.r_[times, soon, rng.choice(dates, 2)])
    yield from compared(system, times, long_run=False)


@drawn(HOW)
def units_replaced_again_soon(rng):
    """Units replaced after a long wait and then again before the repairs
    that were under way are over, asked soon after each."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    step, mean = 1 / 64, 1000 * np.exp(rng.uniform(-1, 1))
    takes = mean * 10 ** rng.uniform(-3, -1.5)
    wait = an_interval(rng, mean) / step
    gaps = takes * rng.uniform(0.3, 6, rng.integers(1, 4)) / step
    dates = np.cumsum([wait, *np.maximum(gaps, 1)]).astype(int)
    units = {}
    for name in names:
        time = None
        if rng.random() < 0.4:
            time = a_time(rng, takes * 10 ** rng.uniform(-1, 0.3), 2, one=True)
        units[name] = Unit(
            a_time(rng, mean * np.exp(rng.uniform(-0.5, 0.5)), 4, one=True),
            a_time(rng, takes * np.exp(rng.uniform(-0.5, 0.5)), 3, one=True),
            replaced=(tuple(dates.tolist()), time),
        )
    soon = rng.choice(dates, 8) + takes * rng.uniform(0, 4, 8) / step
    system = System(units, edges, votes, step=step)
    yield from compared(system, np.unique(soon.astype(int)), long_run=False)


def one_that_wears(rng, mean, interval, dead):
    """A life that wears, of units that may be dead on arrival with the
    chance ``dead``; how often it is inspected, and the age at which it is
    found likely to fail before the next."""
    every = interval * int(rng.integers(1, 3))
    age = int(every * (rng.integers(0, 3) + rng.uniform(0, 1)))
    age += age % every == 0
    k, own = int(rng.integers(2, 5)), mean * np.exp(rng.uniform(-0.5, 0.5))
    life = Stages(
        ((1.0, k, k / own),),
        at_once=rng.uniform(0.01, 0.5) if rng.random() < dead else 0.0,
    )
    # Its age is told by its chance of lasting to the next inspection,
    # which a threshold within rounding of 1 has no digits of: a life of
    # fewer stages, and then a longer one, until it has some.
    while life.outlasts(age + every) <= 1e-9 * life.outlasts(age):
        k, own = (k - 1, own) if k > 2 else (k, 2 * own)
        life = replace(life, routes=((1.0, k, k / own),))
    return life, (every, age)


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
            longest = a_length(rng, mean, interval)
            time = a_time(rng, longest, 2, one=True)
        life, (every, age) = one_that_wears(rng, mean, interval, 0.3)
        units[name] = Unit(
            life,
            a_time(rng, a_length(rng, mean, 3 * interval), 2, one=True),
            on_condition=(every, age, time),
        )
    system = System(units, edges, votes)
    times = drawn_times(rng, on_dates(mean, interval), 1)
    yield from compared(system, and_on_dates(rng, times, interval))


@drawn(HOW)
def work_that_may_take_no_time(rng):
    """Units of which a share of the repairs, the replacements or the tests
    take no time at all: replaced on dates or on condition, tested, or only
    repaired."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    interval = 1 + an_interval(rng, mean)

    def some_take(longest, most=2):
        time = a_time(rng, a_length(rng, mean, longest), most, one=True)
        if rng.random() < 0.3:
            return time
        return replace(time, at_once=float(rng.uniform(0.01, 0.6)))

    units = {}
    for name in names:
        own = mean * np.exp(rng.uniform(-0.5, 0.5))
        kind = rng.choice(["on dates", "on condition", "tested", "repaired"])
        if kind == "on dates":
            life = replace(a_life(rng, own, 4, one=True), at_once=0.0)
            every = interval * int(rng.integers(1, 3))
            work = {"replaced": (every, some_take(interval))}
        elif kind == "on condition":
            life, when = one_that_wears(rng, mean, interval, 0.0)
            work = {"on_condition": (*when, some_take(interval))}
        else:
            life, work = a_life(rng, own, 3, one=True), {}
            if kind == "tested":
                time = some_take(interval / 30, 1)
                work["tested"] = (interval, interval, time, 1.0, 1)
        # (A repair over many tests takes the package long: ``tested_units``.)
        longest, most = (1, 1) if kind == "tested" else (3, 2)
        units[name] = Unit(life, some_take(longest * interval, most), **work)
    system = System(units, edges, votes)
    times = drawn_times(rng, on_dates(mean, interval), 1)
    yield from compared(system, and_on_dates(rng, times, interval))


@drawn(HOW)
def units_put_in_until_one_works(rng):
    """Units repaired in no time, some of them dead on arrival, so that one
    after another is put in until one works: as each fails, and as it is
    replaced on dates, at given times or on condition, in no time or in a
    drawn one."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    interval = 1 + an_interval(rng, mean)
    gaps = [an_interval(rng, mean) for _ in range(rng.integers(1, 6))]
    dates, how = np.cumsum(gaps).tolist(), rng.integers(3)
    units = {}
    for name in names:
        time = None
        if rng.random() < 0.6:
            longest = interval * 10 ** rng.uniform(-4, -1)
            time = a_time(rng, longest, 2, one=True)
        own = mean * np.exp(rng.uniform(-0.5, 0.5))
        life = a_life(rng, own, 4, one=True)
        life = replace(life, at_once=rng.uniform(0.01, 0.5))
        every = interval * int(rng.integers(1, 3))
        planned = {"replaced": (every, time)}
        if how == 1:
            some = tuple(t for t in dates if rng.random() < 0.7)
            planned = {"replaced": (some or (dates[0],), time)}
        elif how == 2:
            age = int(every * (rng.integers(0, 3) + rng.uniform(0, 1)))
            age += age % every == 0
            k = int(rng.integers(2, 5))
            life = replace(life, routes=((1.0, k, k / own),), never=0.0)
            while life.outlasts(age + every) <= 1e-9 * life.outlasts(age):
                k, own = (k - 1, own) if k > 2 else (k, 2 * own)
                life = replace(life, routes=((1.0, k, k / own),))
            planned = {"on_condition": (every, age, time)}
        units[name] = Unit(life, **planned)
    system = System(units, edges, votes)
    times = drawn_times(rng, on_dates(mean, interval), 1)
    # At some of the times, and soon after them, too.
    some = rng.choice(dates if how == 1 else interval * np.arange(1, 9), 3)
    times = np.unique(np.r_[times, some, some + rng.integers(1, 50, 3)])
    yield from compared(system, times, long_run=how != 1)


def a_model(rng, mean, spread, **shares):
    """A life or a repair of a kind drawn, and its chances but for the
    ``shares`` of units dead on arrival or that never fail."""
    kind = rng.choice(["Weibull", "LogNormal", "Gamma", "Exponential"])
    params = [1.0 / mean]
    if kind == "Weibull":
        shape = min(max(1.0 / spread, 0.45), 6.0)
        params = [mean / math.gamma(1.0 + 1.0 / shape), shape]
    elif kind == "LogNormal":
        params = [math.log(mean) - 0.5 * spread**2, spread]
    elif kind == "Gamma":
        params = [max(spread, 0.2) ** -2, max(spread, 0.2) ** -2 / mean]
    model = getattr(surv, kind).from_params
    return model(params, **shares), model(params)


@drawn("what has happened once by then: all but nothing has twice")
def units_in_their_first_moments(rng):
    """A unit asked about so soon after it is new that hardly any live one
    has failed, and hardly any repair is over, however soon that is."""
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    dead, ever = 0.0, 1.0
    if rng.random() < 0.7:
        dead = within(rng, "share dead on arrival")
    if rng.random() < 0.3:
        ever -= within(rng, "share that never fails")
    ever = max(ever, dead)
    shares = {"f0": dead, "lfp_p": ever}
    life, lasts = a_model(rng, mean, rng.uniform(0.1, 2.0), **shares)
    takes = mean * within(rng, TAKES)
    repair, over = a_model(rng, takes, rng.uniform(0.1, 3.0))
    soon = min(float(lasts.qf(1e-6)), float(over.qf(1e-6)))
    how = rng.choice(["varies", "fixed", "instant"], p=[0.7, 0.15, 0.15])
    if how == "fixed":
        repair = surv.ExactEventTime.from_params([takes])
        soon = min(float(lasts.qf(1e-6)), 0.9 * takes)
    elif how == "instant":
        repair = "instant"
        soon = float(lasts.qf(1e-6))
    spec = {"reliability": life, "repairability": repair}
    if rng.random() < 0.3:
        every = mean * rng.uniform(0.1, 3.0)
        spec["preventive"] = {"policy": "age", "interval": every}
        soon = min(soon, 0.5 * every)
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    times = soon * 10.0 ** -rng.uniform(0.0, 12.0, 4)

    def failed(t):
        """The chance that a live unit put in at 0 has failed."""
        return (ever - dead) * np.asarray(lasts.ff(t), dtype=float)

    failures, down = dead + failed(times), dead + failed(times)
    # (The time of its failure, a square, and what is left of the window.)
    x, w = np.polynomial.legendre.leggauss(100)
    x, w = 0.5 * (1.0 + x), 0.5 * w
    at = np.outer(times, x**2)
    downtime = times * (dead + failed(at) @ (2.0 * x * w))
    if how == "instant":
        # One after another is put in until one works.
        down = downtime = 0.0 * times
        failures = (dead + failed(times) / (1.0 - dead)) / (1.0 - dead)
    asked = [functools.partial(rbd.expected_events, float(t)) for t in times]
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: [rbd.point_unavailability(float(t)) for t in times],
        down,
    )
    yield Answer(
        "RepairableRBD.expected_events node_failures",
        lambda: [ask().node_failures["a"] for ask in asked],
        failures,
    )
    yield Answer(
        "RepairableRBD.expected_events node_downtime",
        lambda: [ask().node_downtime["a"] for ask in asked],
        downtime,
        whole=times,
    )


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
        longest = mean * within(rng, TAKES)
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
        repair = a_time(rng, mean * within(rng, TAKES), 3, one=True)
        units[name] = Unit(life, repair, on_condition=(every, age, time))
    system = System(units, edges, votes, step=step)
    times = drawn_times(rng, 100 * mean, step)
    # Soon after some of the inspections too.
    soon = every * rng.integers(1, 4, 3) + (every ** rng.random(3)).astype(int)
    yield from compared(
        system, and_on_dates(rng, np.union1d(times, soon), every)
    )


@drawn(HOW)
def tested_units(rng):
    """Units whose failures are hidden until a test finds them: all tested
    and renewed in no time, or the tests and repairs taking time, and some
    of the tests missing failures; staggered or not."""
    names, edges, votes = an_arrangement(rng)
    units = {}
    mean = 1000 * np.exp(rng.uniform(-1, 1))
    every = max(2, an_interval(rng, mean))
    timed = rng.random() < 0.6
    for name in names:
        time = repair = None
        if timed and rng.random() < 0.7:
            time = a_time(rng, a_length(rng, mean, every / 30), 1)
        if timed and rng.random() < 0.8:
            repair = a_time(rng, a_length(rng, mean, 3 * every), 1)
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
        rng, drawn_times(rng, on_dates(mean, every), 1), (every, first)
    )
    yield from compared(system, times)


@drawn(HOW)
def a_tested_unit_that_wears(rng):
    """One unit of a life that hardly varies, tested from soon after it is
    new or not, the tests and the repairs taking time or none."""
    mean, stages = 1000.0, int(np.exp(rng.uniform(np.log(4), np.log(100))))
    every = an_interval(rng, mean)
    first = a_first_test(rng, every)

    def takes(most):
        longest = a_length(rng, mean, most)
        return (
            a_time(rng, longest, 2, one=True) if rng.random() < 0.75 else None
        )

    time, repair = takes(every / 30), takes(3 * every)
    names, edges, votes = SHAPES["one"]
    unit = Unit(
        Stages(((1.0, stages, stages / mean),)),
        repair,
        tested=(every, first, time, 1.0, 1),
    )
    times = and_after_tests(
        rng, drawn_times(rng, on_dates(mean, every), 1), (every, first)
    )
    yield from compared(System({"a": unit}, edges, votes), times)


@drawn(HOW)
def units_of_an_age(rng):
    """Repaired units, up at ages of their own at the start."""
    names, edges, votes = an_arrangement(rng)
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        units[name] = Unit(
            a_life(rng, mean, 4),
            a_time(rng, mean * within(rng, TAKES), 2),
            age=float(mean * rng.uniform(0, 2)) if rng.random() < 0.8 else 0,
        )
    system = System(units, edges, votes, step=1 / 16)
    times = drawn_times(rng, FAR, system.step)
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


def moved(system: System, times=None, network=None):
    """How a system's results move with each number of each unit, beside the
    chain's, in proportion, so the same in any unit: its unavailability at
    the ``times``, or, for one time, that over the window to it and its cost
    per hour, or both in the long run for none; for a ``network`` of its
    units, its unavailability alone. Each slope is held to itself, or to a
    hundredth of the value that it is a slope of where that is more."""
    whose = system.rbd() if network is None else network
    last = 0 if times is None else int(np.max(times))
    priced = network is None and not np.ndim(times)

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

    asked: dict = {"of": ("availability", "cost_rate")} if priced else {}
    if np.ndim(times):
        asked["x"], when = np.asarray(times) * system.step, "at times"
    elif times is not None:
        asked["window"], when = last * system.step, "window"
    else:
        when = "long run"
    if times is not None and network is None:
        asked["state"] = system.state
    # (Over a window each takes the package seconds: a few are enough.)
    few = 3 if priced and times is not None else None
    slopes = system.slopes(values, few)
    if not slopes:  # mixtures alone have no number that is moved
        return
    right = np.array([*slopes.values()])
    if few:
        asked["unit_costs"] = dict.fromkeys(slopes, 1.0)

    @functools.cache
    def given():
        """The package's, as ``values`` has them: of the unavailability, not
        of the availability."""
        found = whose.parameter_sensitivity(**asked)
        found = found if priced else {"availability": found}
        rows = []
        for unit, name in slopes:
            by = system.units[unit].numbers(system.step)[name].value
            each = [of[unit][name] for of in found.values()]
            rows.append(by * np.hstack([-each[0], *each[1:]]))
        # Where there is no slope it is to say so.
        rows = np.array(rows)
        return np.where(np.isnan(right) & np.isnan(rows), 0.0, rows)

    right_ = np.where(np.isnan(right), 0.0, right)
    size = slopes_beside(right_, values(system))
    parts = {when: 0, when + " cost_rate": 1} if priced else {when: 0}
    if np.ndim(times):
        parts = {when: slice(None)}
    for result, part in parts.items():
        yield Answer(
            f"{type(whose).__name__}.parameter_sensitivity {result}",
            lambda part=part: given()[:, part],
            right_[:, part],
            size=size[:, part],
        )


def asked_when(rng, times):
    """Some of the ``times``, or one, for a window, or none, for the long
    run."""
    few = np.sort(rng.choice(times, 4, replace=False))
    return [few, int(times[-1]), None][rng.integers(3)]


def clear_of(times, plans):
    """The ``times`` that are not near a date of the ``plans``, each
    ``(every, first)``: there a small move of either takes it past."""
    for every, first in plans:
        since = (times - first) % every / every
        times = times[(since > 0.002) & (since < 0.998)]
    return times


@drawn(HOW)
def numbers_moved(rng):
    """How the results move with the rates and shares of a unit's or two
    units' lives and repairs."""
    names, edges, votes = SHAPES[rng.choice(["one", "series", "parallel"])]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-1, 1))
        repair = a_time(rng, mean * within(rng, TAKES), 3, one=True)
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
            # (A slope asks for many values, and one soon after an early
            # first test takes long.)
            first = a_first_test(rng, own, 20)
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
    # Up to 30 intervals on.
    few = np.sort(clear_of(every * rng.uniform(0.1, 30, 40), dates)[:2])
    few = few.astype(int)
    yield from moved(system, few if rng.random() < 0.5 else int(few[-1]))


@problem("closed forms, worked by hand")
def many_tests_on():
    """A unit tested every 100 h, up to eight hundred tests on. A failure
    found is mended at once, so it is down for one since the last test
    alone: with the chance ``1 - exp(-rate * (t - tests * every))``."""
    rate, every = 1e-4, 100.0
    t = np.array([50.0, 150.0, 1050.0, 5003.0, 5050.0, 10_003.0, 80_020.0])
    tests, since = np.divmod(t, every)
    lasts = np.exp(-rate * since)
    unit = {
        "reliability": surv.Exponential.from_params([rate]),
        "repairability": "instant",
        "inspection": {"interval": every},
    }
    rbd = RepairableRBD(SHAPES["one"][1], {"a": unit})
    slopes = functools.cache(lambda: rbd.parameter_sensitivity(x=t)["a"])
    said = "RepairableRBD.parameter_sensitivity many tests on"
    for name, by, right in (
        ("inspection.interval", every, tests * rate * lasts),
        ("reliability.failure_rate", rate, -since * lasts),
    ):
        yield Answer(
            said,
            lambda name=name, by=by: by * slopes()[name],
            by * right,
            size=slopes_beside(by * right, -np.expm1(-rate * since)),
        )


@problem("closed forms, worked by hand and differentiated by mpmath")
def of_fixed_lengths():
    """A window over one test and the repair after it, each of a fixed
    length, which move the times that the unit goes down and comes back at.

    A constant rate has no memory, so the unit starts as new after its test,
    and after the repair that follows it if it had failed."""
    names = {
        "reliability.failure_rate": 1e-3,
        "repairability.T": 5.0,
        "inspection.interval": 100.0,
        "inspection.duration.T": 2.0,
    }
    window, price, repair, lost = 170.0, 3.0, 40.0, 7.0

    def answers(rate, mending, every, testing):
        """The mean unavailability, and the cost per unit time."""

        def failed(t):
            return 1 - mpmath.exp(-rate * t)

        def down(t):  # its integral, up to t from new
            return t - failed(t) / rate

        left, bad = window - every - testing, failed(every)
        after = bad * (mending + down(left - mending)) + (1 - bad) * down(left)
        whole = down(every) + testing + after
        spent = price + bad * repair + lost * whole
        return whole / window, spent / window

    rate, mending, every, testing = names.values()
    unit = {
        "reliability": surv.Exponential.from_params([rate]),
        "repairability": surv.ExactEventTime.from_params([mending]),
        "inspection": {
            "interval": every,
            "duration": surv.ExactEventTime.from_params([testing]),
            "cost": price,
        },
        "repair_cost": repair,
    }
    rbd = RepairableRBD(SHAPES["one"][1], {"a": unit}, downtime_cost_rate=lost)
    of = "availability", "cost_rate"
    given = functools.cache(
        lambda: rbd.parameter_sensitivity(window=window, of=of)
    )
    said = "RepairableRBD.parameter_sensitivity of fixed lengths"
    for q, quantity in enumerate(of):
        value = float(answers(*names.values())[q])
        for i, (name, by) in enumerate(names.items()):
            with mpmath.workdps(30):
                turn = [int(i == j) for j in range(len(names))]
                slope = mpmath.diff(
                    lambda *v, q=q: answers(*v)[q],
                    tuple(map(mpmath.mpf, names.values())),
                    turn,
                )
            right = by * float(slope) * (1 if q else -1)
            yield Answer(
                f"{said} {quantity}",
                lambda q=quantity, n=name, by=by: by * given()[q]["a"][n],
                right,
                size=slopes_beside(right, value),
            )


@drawn("its stages from inspection to inspection, by hand, and mpmath")
def condition_moved(rng):
    """How the availability of a unit replaced on condition moves with the
    numbers of its plan and with its life's rate, in proportion.

    Its life has two stages of the same rate and a failure is mended at once,
    so only its replacements, a fixed time each, keep it down. It fails at the
    rate times the chance that it is at its second stage: ``(1 - exp(-2 rate
    t)) / 2``, a time ``t`` after it was at the first, or ``(1 + exp(-2 rate
    t)) / 2`` after the second. An inspection leaves alone a unit younger than
    an age, at which it is as likely as the threshold to fail before the next:
    one that has failed since the inspection before."""
    rate = 2 / (1000 * np.exp(rng.uniform(-1, 1)))
    every = 2 / rate * 10 ** rng.uniform(-1, 0.3)
    taking = every * 10 ** rng.uniform(-2.5, -0.7)
    age = (every - taking) * rng.uniform(0.05, 0.95)

    def lasts(t):
        return np.exp(-rate * t) * (1 + rate * t)

    names = {
        "reliability.beta": rate,
        "preventive.interval": every,
        "preventive.threshold": 1 - lasts(age + every) / lasts(age),
        "preventive.duration.T": taking,
    }

    def left_alone(rate, every, threshold, taking):
        """The chances that an inspection leaves the unit alone at each stage,
        for one left at the first stage at the inspection before, left at the
        second, and replaced there: the integral over the ages of the rate of
        failing that long before, times the chance of being at the stage."""
        grown = (1 - threshold) * mpmath.exp(rate * every) - 1
        z = rate * every / grown - 1  # the rate by the age

        def chances(sign, since):
            faded = sign * mpmath.exp(-2 * rate * since)
            return (
                (1 - mpmath.exp(-z) + faded * (mpmath.exp(z) - 1)) / 2,
                (
                    1
                    - mpmath.exp(-z) * (1 + z)
                    + faded * (1 + mpmath.exp(z) * (z - 1))
                )
                / 2,
            )

        return (
            chances(-1, every),
            chances(1, every),
            chances(-1, every - taking),
        )

    def replaced(most, *numbers):
        """The chance of a replacement at each inspection, from new."""
        moves = left_alone(*numbers)
        stages, out = moves[0], []
        for _ in range(most):
            out.append(1 - sum(stages))
            now = *stages, out[-1]
            stages = [
                sum(p * m[i] for p, m in zip(now, moves)) for i in (0, 1)
            ]
        return out

    def in_the_long_run(*numbers):
        one, two, new = left_alone(*numbers)
        stay = mpmath.matrix([[1 - one[0], -two[0]], [-one[1], 1 - two[1]]])
        kept = mpmath.lu_solve(stay, mpmath.matrix(new))
        return numbers[-1] / numbers[1] / (1 + kept[0] + kept[1])

    tests = np.sort(rng.integers(1, 40, 3))
    window = float((tests[-1] + rng.uniform(0.2, 0.9)) * every)
    asked = {
        "at times": (
            {"x": tests * every + taking * rng.uniform(0.1, 0.9, 3)},
            lambda *v: [replaced(int(k), *v)[-1] for k in tests],
        ),
        "window": (
            {"window": window},
            lambda *v: [sum(replaced(int(tests[-1]), *v)) * v[-1] / window],
        ),
        "long run": ({}, lambda *v: [in_the_long_run(*v)]),
    }
    unit = {
        "reliability": surv.Gamma.from_params([2.0, rate]),
        "repairability": "instant",
        "preventive": {
            "policy": "condition",
            "interval": every,
            "threshold": names["preventive.threshold"],
            "duration": surv.ExactEventTime.from_params([taking]),
        },
    }
    rbd = RepairableRBD(SHAPES["one"][1], {"a": unit})
    when = rng.choice(list(asked))
    at, down = asked[when]
    with mpmath.workdps(30):
        here = [mpmath.mpf(v) for v in names.values()]
        value = np.array(down(*here), dtype=float)
        slopes = [
            [
                now
                * mpmath.diff(
                    lambda v, i=i, k=k: down(*here[:i], v, *here[i + 1 :])[k],
                    now,
                )
                for k in range(len(value))
            ]
            for i, now in enumerate(here)
        ]
        right = np.array(slopes, dtype=float)

    def given():
        found = rbd.parameter_sensitivity(**at)["a"]
        return np.array(
            [-by * np.atleast_1d(found[name]) for name, by in names.items()]
        )

    yield Answer(
        f"RepairableRBD.parameter_sensitivity on condition {when}",
        given,
        right,
        size=slopes_beside(right, value),
    )


@problem("what the answer does not turn on, by the guide's rules")
def what_does_not_matter():
    """A number that changes nothing has a slope of 0 itself: when the first
    test is, in the long run; how often the later ones are and how long a
    repair takes, before the first; and the numbers of a unit beside one that
    never fails."""
    tested = {
        "reliability": surv.Weibull.from_params([900.0, 1.7]),
        "repairability": surv.Weibull.from_params([20.0, 1.3]),
        "inspection": {"interval": 100.0, "offset": 30.0},
    }
    one = RepairableRBD(SHAPES["one"][1], {"a": tested})
    beside = RepairableRBD(
        SHAPES["parallel"][1],
        {"a": tested, "b": {"reliability": PerfectReliability}},
    )
    said, t = "RepairableRBD.parameter_sensitivity of nothing", [10.0, 25.0]
    yield Answer(
        said, lambda: one.parameter_sensitivity()["a"]["inspection.offset"], 0
    )
    early = functools.cache(lambda: one.parameter_sensitivity(x=t)["a"])
    for name in "inspection.interval", "inspection.offset":
        yield Answer(said, lambda name=name: early()[name], [0, 0])
    for name in "repairability.alpha", "repairability.beta":
        yield Answer(said, lambda name=name: early()[name], [0, 0])
    for asked in {}, {"x": 500.0}, {"window": 500.0}:
        yield Answer(
            said,
            lambda asked=asked: [
                *beside.parameter_sensitivity(**asked)["a"].values()
            ],
            np.zeros(6),
        )
