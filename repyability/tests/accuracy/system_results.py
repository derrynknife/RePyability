"""What is said of a whole repairable system, against the chain of its
states: when it first fails, how long it is then up and down, which of its
units matter, how fast it is changing and how much it carries; and what the
simulations say of the same, each held to its own standard error."""

import functools
import itertools
import math
import warnings
from dataclasses import replace

import numpy as np

from repyability import NodeState, RepairableRBD
from repyability.tests.accuracy import repairable, shared
from repyability.tests.accuracy.chain import averages, exponential
from repyability.tests.accuracy.parts import CALLED_OUT, Alone, Diagram
from repyability.tests.accuracy.repairable import FAR, drawn_times
from repyability.tests.accuracy.shared import (
    SHAPES,
    a_component,
    a_mean,
    a_plain_unit,
    a_shape,
    estimated,
    of_other_lives,
    steady,
)
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    often,
    problem,
)
from repyability.tests.accuracy.systems import Unit

HOW = repairable.HOW


def of_constant_rates(rng, most=5) -> Diagram:
    """A diagram of units of constant rates: independent of each other,
    sharing repair crews or a common cause, or some of them the units of
    one node, which stand by for each other or share a load."""
    kind = rng.choice(["alone", "crews", "causes", "spares", "load"])
    if kind == "crews":
        return shared.crewed(rng, most)
    if kind == "causes":
        return shared.with_common_causes(rng, most)
    if kind == "spares":
        return shared.with_spares(rng)
    if kind == "load":
        return shared.with_a_shared_load(rng)
    return of_independent_units(rng, most)


def of_independent_units(rng, most=5) -> Diagram:
    """A diagram of independent units of constant rates, all new or some
    of them in a repair at 0."""
    names, edges, votes = a_shape(rng, 1, most)
    failed = []
    if rng.random() < 0.3:
        failed = [name for name in names if rng.random() < 0.5]
    parts = [Alone(n, a_plain_unit(rng), n in failed) for n in names]
    state = {name: NodeState(alive=False) for name in failed} or None
    return Diagram(parts, edges, votes, 1 / 64, state=state)


# The first failure.


def mean_time_to_failure(chain) -> float:
    """The mean time to ``"failed"``, of a chain followed no further. One
    begun again each time it fails, as it began the first, fails once in
    that time on average."""
    n, failed = len(chain.states), chain.index["failed"]
    left = [i for i in range(n) if i != failed]
    start, fails = chain.start[left], chain.rates[left, failed]
    if not start.any():
        return 0.0
    again = chain.rates[np.ix_(left, left)]
    again = again + np.outer(fails, start / start.sum())
    with np.errstate(divide="ignore"):  # one that may never fail
        return start.sum() / averages(again, fails[:, None])[0]


def down_as_given(diagram) -> float:
    """The chance that the system is down in the state it is given, before
    anything happens at 0."""
    return math.fsum(
        chance
        for chance, state, counts in diagram.begins()
        if not diagram.works(diagram.given(state, counts))
    )


#: So many doublings of an hour, and nothing more is to happen.
ENDLESS = 60


def area_over_failures(diagram) -> float:
    """The area under ``1 - D - W(t)`` to where it reaches 0, ``D`` the
    chance that the system is down as it is given and ``W(t)`` the failures
    expected by ``t``, those at 0 of units dead on arrival among them:
    without end if it never does."""
    chain = diagram.chain()
    n = len(chain.states)
    up = 1 - down_as_given(diagram)
    if up == 0.0:
        return 0.0
    # Beside the states, W and its own sum over time.
    counted = np.r_[:n, n + chain.names["failures"]]
    rates = np.zeros((n + 2, n + 2))
    rates[:n, : n + 1] = chain.rates[np.ix_(range(n), counted)]
    rates[n, n + 1] = 1.0
    row, passed = np.r_[chain.start[counted], 0.0], 0.0

    def whole(matrix, time):
        """``matrix`` over ``time`` with its shares adding up to 1, and W
        kept as it is: what rounding took would double with the steps."""
        matrix[:n] /= matrix[:n, :n].sum(axis=1, keepdims=True)
        matrix[n:, n:] = [[1.0, time], [0.0, 1.0]]
        return matrix

    # Steps that double until W is past ``up``, then every one that is not.
    step = 1.0
    steps = [whole(exponential(rates, step), step)]
    while (row @ steps[-1])[n] < up:
        if len(steps) > ENDLESS:
            return math.inf
        steps.append(whole(steps[-1] @ steps[-1], 2.0 ** len(steps)))
    for _ in range(30 - len(steps)):
        step /= 2
        steps.insert(0, exponential(rates, step))
    for k in range(len(steps) - 1, -1, -1):
        then = row @ steps[k]
        if then[n] <= up:
            row, passed = then, passed + step * 2**k
    return up * passed - row[n + 1]


def finite(result, given, right, **more) -> Answer:
    """An ``Answer`` some of whose right values may be infinite: what is
    given should be infinite there too."""
    endless = np.isinf(right)

    def asked():
        said = np.asarray(given(), float)
        return np.where(endless & (said == right), 1.0, said)

    return Answer(result, asked, np.where(endless, 1.0, right), **more)


def first_failure(diagram, times, area=True):
    """What the diagram says of its first failure, beside the chain's
    (``area``: of the bound on its mean time too)."""
    rbd, state = diagram.rbd(), diagram.state
    t = np.asarray(times) * diagram.step
    stopped = diagram.chain(stop=True)
    at = stopped.follow(times, diagram.step)
    failed = at.probability(lambda s: s == "failed")
    lasts = at.probability(lambda s: s != "failed")

    @functools.cache
    def given():
        return rbd.first_failure_sf(t, state=state)

    yield Answer("RepairableRBD.first_failure_sf", given, lasts)
    # As its guide measures it: the chance of having failed, or a
    # thousandth of the largest asked for.
    yield Answer(
        "RepairableRBD.first_failure_sf 1 - sf",
        lambda: 1 - given(),
        failed,
        size=np.maximum(failed, failed.max() / 1000),
    )
    yield Answer(
        "RepairableRBD.mean_time_to_first_failure",
        lambda: rbd.mean_time_to_first_failure(state=state),
        mean_time_to_failure(stopped),
    )
    yield from bracketed(diagram, rbd, times, lasts)
    if area:
        yield Answer(
            "RepairableRBD.mean_time_to_first_failure_bound",
            lambda: rbd.mean_time_to_first_failure_bound(state=state),
            area_over_failures(diagram),
        )


def bracketed(diagram, rbd, times, lasts):
    """What brackets the first failure: that it does, and that each bound
    is what the guide says it is."""
    t, state = np.asarray(times) * diagram.step, diagram.state
    chain = diagram.chain()
    at = chain.follow(times, diagram.step)
    down = at.probability(lambda s: not diagram.working(s))
    failures = at.count("failures")
    # (At 0 itself, none is counted yet: those of that instant are.)
    begun = chain.start[len(chain.states) + chain.names["failures"]]
    most = down_as_given(diagram) + np.maximum(failures, begun)

    @functools.cache
    def bounds():
        return rbd.first_failure_bounds(t, state=state)

    said = "RepairableRBD.first_failure_bounds "
    yield Answer(
        said + "bracket",
        lambda: np.clip(lasts, bounds().lower, bounds().upper),
        lasts,
    )
    for field, right in (
        ("lower", np.maximum(1 - most, 0.0)),
        ("upper", 1 - np.maximum.accumulate(down)),
        ("expected_failures", failures),
        ("unavailability", down),
    ):
        yield Answer(
            said + field, lambda field=field: getattr(bounds(), field), right
        )


@problem("closed form: the pair's two states before it fails, by hand")
def two_units_until_both_are_down():
    """A pair of alike units, each needed only while the other is down:
    both operating with a crew each, or one waiting as a spare that ages at
    0.3 of its rate, with one crew; or both operating and one of them mended
    in no time, so that the system fails, if only for an instant, when that
    one fails while the other is down."""
    fails, mended = 1 / 500, 1 / 20
    both = RepairableRBD(
        SHAPES["parallel"][1],
        dict.fromkeys("ab", a_component(fails, mended)),
    )
    standby = {"units": 2, "k": 1, "dormancy_factor": 0.3}
    spare = RepairableRBD(
        [("s", "pair"), ("pair", "t")],
        {"pair": a_component(fails, mended, standby=standby)},
        repair_crews=1,
    )
    at_once = RepairableRBD(
        SHAPES["parallel"][1],
        {
            "a": {**a_component(fails, mended), "repairability": "instant"},
            "b": a_component(fails, mended),
        },
    )
    t = np.array([0.1, 1.0, 10.0, 100.0, 1e4, 1e5])
    for rbd, first in (
        (both, 2 * fails),
        (spare, 1.3 * fails),
        (at_once, fails),
    ):
        # Both up, one in repair, both down: the two rates at which the
        # chance of having failed settles are the roots r of
        # r^2 - (first + mended + fails) r + first fails.
        total = first + mended + fails
        fast = (total + math.sqrt(total**2 - 4 * first * fails)) / 2
        slow = first * fails / fast
        failed = (slow * np.expm1(-fast * t) - fast * np.expm1(-slow * t)) / (
            fast - slow
        )
        yield Answer(
            "RepairableRBD.first_failure_sf 1 - sf",
            lambda rbd=rbd: 1 - rbd.first_failure_sf(t),
            failed,
            size=np.maximum(failed, failed.max() / 1000),
        )
        yield Answer(
            "RepairableRBD.mean_time_to_first_failure",
            rbd.mean_time_to_first_failure,
            (first + fails + mended) / (first * fails),
        )


@drawn(HOW)
def first_failures(rng):
    """The first failure of units of constant rates, which may depend on
    each other."""
    diagram = of_constant_rates(rng)
    yield from first_failure(diagram, drawn_times(rng, FAR, diagram.step))


@drawn(HOW)
def first_failures_of_other_lives(rng):
    """The first failure of one to three independent units, each of a life
    and a repair of a shape of its own, a share of the repairs of a third
    of them over at once."""
    diagram = of_other_lives(rng, most=3 if rng.random() < 0.2 else 2)
    if rng.random() < 1 / 3:
        parts = []
        for part in diagram.parts:
            life, repair = part.unit.life, part.unit.repair
            # (``Alone`` has none both dead on arrival and mended at once,
            # and surpyval's mixtures have no such share.)
            if not life.at_once and len(repair.routes) == 1:
                share = float(rng.uniform(0.01, 0.6))
                unit = replace(
                    part.unit, repair=replace(repair, at_once=share)
                )
                part = replace(part, unit=unit)
            parts.append(part)
        diagram = Diagram(parts, diagram.edges, diagram.votes, diagram.step)
    times = drawn_times(rng, FAR, diagram.step)
    yield from first_failure(diagram, times, area=False)


@drawn(HOW)
def bounds_where_units_never_fail(rng):
    """The bound on the mean time to the first failure of one or two units,
    some of each never to fail, new or up at an age: they take the others'
    places in the end, and the failures expected may never come to 1."""
    diagram = of_other_lives(rng, most=2)
    parts, state = [], {}
    for part in diagram.parts:
        # (Of one distribution: surpyval's mixtures have no such share.)
        life = repairable.a_time(rng, part.unit.life.mean, 3, one=True)
        life = replace(life, never=float(rng.uniform(0.05, 0.9)))
        unit = replace(part.unit, life=life)
        if rng.random() < 0.4:
            age = float(rng.uniform(0, 2)) * life.mean
            unit = replace(unit, age=age)
            state[part.name] = NodeState(age=age)
        parts.append(replace(part, unit=unit))
    diagram = Diagram(
        parts, diagram.edges, diagram.votes, diagram.step, state=state or None
    )
    rbd = diagram.rbd()
    yield finite(
        "RepairableRBD.mean_time_to_first_failure_bound, some never fail",
        lambda: rbd.mean_time_to_first_failure_bound(state=diagram.state),
        area_over_failures(diagram),
    )


# In the long run.


def tested_in_turn(rng) -> Diagram:
    """Up to three units of constant rates whose failures are hidden, each
    tested at a time of its own for a time that takes it off line."""
    names, edges, votes = a_shape(rng, 1, 3)
    every = max(20, int(a_mean(rng) * 10 ** rng.uniform(-1, 0.3)))
    parts = []
    for i, name in enumerate(names):
        time = repair = None
        if rng.random() < 0.7:
            time = steady(1 / (every * 10 ** rng.uniform(-4, -1.6)))
        if rng.random() < 0.7:
            repair = steady(1 / (every * 10 ** rng.uniform(-4, -1)))
        first = every * (i + 1) // len(names)
        tested = (every, first, time, 1.0, 1)
        life = steady(1 / a_mean(rng))
        parts.append(Alone(name, Unit(life, repair, tested=tested)))
    return Diagram(parts, edges, votes)


def late_times(rng, longest, step, count=5):
    """Times from an hour to ``longest``, in whole steps."""
    late = np.exp(rng.uniform(0.0, math.log(longest), count)) / step
    return np.unique(late.astype(int))


def of_any_kind(rng) -> Diagram:
    """A diagram of units of constant rates, which may depend on each other,
    of other lives, or tested for hidden failures."""
    kind = rng.choice(["rates", "lives", "tests"], p=[0.6, 0.2, 0.2])
    if kind == "rates":
        return of_constant_rates(rng)
    if kind == "lives":
        return of_other_lives(rng, stages=2)
    return tested_in_turn(rng)


@problem("closed form: a unit up or in a repair, begun in the repair")
def a_unit_in_its_repair_at_first():
    """A unit in its repair at 0: how often it fails, and how long it is
    down, by times from half a minute on."""
    fails, mended = 1 / 1000, 1 / 50
    both = fails + mended
    rbd = RepairableRBD(SHAPES["one"][1], {"a": a_component(fails, mended)})
    state = {"a": NodeState(alive=False)}
    t = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    # Up for this long by then: the balance's share of the time, less what
    # is still to come of it.
    late = np.where(
        both * t < 0.01,
        both * t**2 / 2 * (1 - both * t / 3 + (both * t) ** 2 / 12),
        t + np.expm1(-both * t) / both,
    )
    up = mended / both * late

    @functools.cache
    def events():
        return rbd.expected_events(t, state=state)

    said = "RepairableRBD.expected_events "
    yield Answer(
        said + "system_failures", lambda: events().system_failures, fails * up
    )
    yield Answer(
        said + "system_downtime", lambda: events().system_downtime, t - up
    )


@drawn(HOW)
def times_up_and_down(rng):
    """How often a system fails in the long run, and how long it is then up
    and down; at times with one of its independent units held up or
    down."""
    diagram = of_any_kind(rng)
    rbd, held = diagram.rbd(), {}
    yield from long_run(rbd, diagram, held)
    alone = [part for part in diagram.parts if isinstance(part, Alone)]
    if len(diagram.units) > 1 and alone:
        name = alone[rng.integers(len(alone))].name
        works = bool(rng.random() < 0.5)
        given = {"working_nodes" if works else "broken_nodes": [name]}
        yield from long_run(rbd, diagram.holding({name: works}), given)


def long_run(rbd, diagram, given):
    """What the diagram says of the long run, beside the chain's."""
    period, chain = diagram.period, diagram.chain()
    ever = chain.long_run(diagram.step, period, diagram.schedule(period or 0))
    down, fails = ever.get("downtime", 0.0), ever.get("failures", 0.0)
    up = math.fsum(ever[s] for s in chain.states if diagram.working(s))
    stops = fails + ever.get("planned outages", 0.0)
    for name, right in (
        ("mean_availability", up),
        ("mean_unavailability", down),
        ("system_failure_frequency", fails),
        ("mean_time_between_failures", 1 / fails if fails else math.inf),
        ("mean_up_time", up / stops if stops else math.inf if up else 0.0),
        ("mean_down_time", down / stops if stops else 0.0 if up else math.inf),
    ):
        yield finite(
            f"RepairableRBD.{name}",
            functools.partial(getattr(rbd, name), **given),
            right,
        )
    if not given:
        for name in diagram.units:
            yield Answer(
                "RepairableRBD.node_availability",
                lambda name=name: rbd.node_availability()[name],
                1 - ever.get((name, "downtime"), 0.0),
            )
            yield Answer(
                "RepairableRBD.node_action_rates",
                lambda name=name: rbd.node_action_rates()[name].corrective,
                ever.get((name, "corrective"), 0.0),
            )


@drawn(HOW)
def windows_in_turn(rng):
    """The events of each of a run of windows, one after another, and the
    availability itself, at times and over windows."""
    diagram = of_any_kind(rng)
    rbd, state = diagram.rbd(), diagram.state
    times = late_times(rng, 20_000, diagram.step)
    t, schedule = times * diagram.step, diagram.schedule(max(times))
    at = diagram.chain().follow(times, diagram.step, schedule)

    @functools.cache
    def windows():
        return rbd.expected_events_by_window(t, state=state)

    def said(field, given, count):
        """What each window adds to a count: held to its own size, or to a
        ten millionth of the count's, near which it is mostly rounding."""
        by = at.count(count)
        each = np.diff(by, prepend=0.0)
        size = np.abs(each) + 1e-7 * by
        name = f"RepairableRBD.expected_events_by_window {field}"
        return Answer(name, given, each, size=size)

    for field, count in (
        ("system_failures", "failures"),
        ("system_downtime", "downtime"),
    ):
        yield said(field, lambda field=field: getattr(windows(), field), count)
    for field, count in (
        ("node_failures", "failures"),
        ("node_corrective", "corrective"),
        ("node_downtime", "downtime"),
    ):
        for name in diagram.units:
            yield said(
                field,
                lambda field=field, name=name: getattr(windows(), field)[name],
                (name, count),
            )
    for name, right in (
        ("expected_failures", at.count("failures")),
        ("point_availability", at.probability(diagram.working)),
        ("mission_availability", 1 - at.count("downtime") / t),
    ):
        yield Answer(
            f"RepairableRBD.{name}",
            functools.partial(getattr(rbd, name), t, state=state),
            right,
        )


# Which units matter.


def subsets(names):
    """Every set of some of ``names``, the smallest first."""
    for size in range(1, len(names) + 1):
        yield from map(frozenset, itertools.combinations(names, size))


def minimal(sets) -> list:
    """Those of ``sets``, given smallest first, that hold no other."""
    found: list = []
    for each in sets:
        if not any(other <= each for other in found):
            found.append(each)
    return found


class Weighed:
    """What the importance measures are made of, by their definitions: what
    each state of a diagram adds to each part (``parts``).

    The parts are the system down (``"down"``); for a unit ``i``, that it
    is down itself, that the system is down with it held up (``"down
    with"``) or held down (``"down without"``), that it is critical (the
    system works if and only if it does), and then down or up itself, and
    how many minimal cut sets and path sets that hold it are wholly down;
    and for a pair, the system's working in each of the four states the
    two can be held in, added and taken off as the joint measure does."""

    def __init__(self, diagram):
        self.diagram, self.names = diagram, diagram.units
        works, names = diagram.works, frozenset(diagram.units)
        self.pairs = list(itertools.combinations(self.names, 2))
        self.sets = {
            "cut": minimal(s for s in subsets(names) if not works(names - s)),
            "path": minimal(s for s in subsets(names) if works(s)),
        }
        self._known: dict = {}

    def matters(self) -> np.ndarray:
        """For each unit, the share of the states the others can be in where
        the system works if and only if it does."""
        works, found = self.diagram.works, []
        for i in self.names:
            states = [frozenset(), *subsets(set(self.names) - {i})]
            critical = [works(up | {i}) and not works(up) for up in states]
            found.append(np.mean(critical))
        return np.array(found)

    def parts(self, state) -> dict:
        up = self.diagram.up(state)
        if up not in self._known:
            self._known[up] = self._of(up)
        return self._known[up]

    def _of(self, up) -> dict:
        works = self.diagram.works
        found = {"down": not works(up)}
        for i in self.names:
            with_it, without = works(up | {i}), works(up - {i})
            critical = with_it and not without
            found["is down", i] = i not in up
            found["down with", i] = not with_it
            found["down without", i] = not without
            found["critical", i] = critical
            found["critical, down", i] = critical and i not in up
            found["critical, up", i] = critical and i in up
            for kind, sets in self.sets.items():
                lost = sum(i in each and not up & each for each in sets)
                found[kind, i], found[kind + "s", i] = lost > 0, lost
        for i, j in self.pairs:
            net = works(up | {i, j}) + works(up - {i, j})
            net -= works((up | {i}) - {j}) + works((up | {j}) - {i})
            found["joint", (i, j)] = max(net, 0)
            found["joint, off", (i, j)] = max(-net, 0)
        return {key: float(value) for key, value in found.items() if value}


def followed(diagram, parts, when, times):
    """What ``parts`` gives for each state, ``{key: value}``, on average:
    at each of ``times`` (``"x"``), over windows of those lengths
    (``"window"``), or in the long run (None). A function of the key."""
    chain = diagram.chain(also=parts)
    if when is None:
        period = diagram.period
        schedule = diagram.schedule(period or 0)
        ever = chain.long_run(diagram.step, period, schedule)
        return lambda key: ever.get(key, 0.0)
    at = chain.follow(times, diagram.step, diagram.schedule(max(times)))
    if when == "window":
        return lambda key: at.count(key) / (np.asarray(times) * diagram.step)
    return lambda key: at.probability(lambda s: parts(s).get(key, 0.0))


def held(diagram, weighed, when, times):
    """The parts with each unit held up or down, the units independent, so
    that the others are as they are."""
    return followed(diagram, weighed.parts, when, times)


def held_from_crews(diagram, weighed, when, times):
    """As ``held``, with fewer repair crews than units: a unit held up or
    down needs no crew, and the others are followed without it. What is
    asked of the units as they are is asked of the whole."""
    whole = held(diagram, weighed, when, times)

    @functools.cache
    def down(*kept):
        one = diagram.holding(dict(kept))

        def parts(state):
            return {} if one.working(state) else {"down": 1.0}

        return followed(one, parts, when, times)("down")

    def part(key):
        if key == "down" or key[0] in ("is down", "cut", "cuts"):
            return whole(key)
        kind, i = key
        if kind == "joint":
            i, j = i
            return down((i, True), (j, False)) + down((i, False), (j, True))
        if kind == "joint, off":
            i, j = i
            return down((i, True), (j, True)) + down((i, False), (j, False))
        if kind == "down with":
            return down((i, True))
        if kind == "down without":
            return down((i, False))
        if kind == "critical":
            return down((i, False)) - down((i, True))
        if kind == "gain":
            return whole("down") - down((i, True))
        return whole(key)

    return part


def given_states(diagram, weighed, when, times):
    """As ``held``, where a common cause fails several units: each measure
    given that the unit is up, or down, at each time."""
    chain = diagram.chain()
    n = len(chain.states)
    works = np.array([diagram.working(s) for s in chain.states])
    up = {
        i: np.array([i in diagram.up(s) for s in chain.states])
        for i in weighed.names
    }
    listed = [weighed.parts(s) for s in chain.states]
    keys = {
        key: np.array([each.get(key, 0.0) for each in listed])
        for key in ["down"]
        + [
            (kind, i)
            for kind in ("is down", "cut", "cuts", "path", "paths")
            for i in weighed.names
        ]
    }

    def parts(rows) -> dict:
        """The parts, for rows of the states' probabilities."""

        def down_given(which):
            return rows @ (which & ~works) / (rows @ which)

        found = {key: rows @ each for key, each in keys.items()}
        for i in weighed.names:
            with_it, without = down_given(up[i]), down_given(~up[i])
            found["down with", i], found["down without", i] = with_it, without
            critical = found["critical", i] = without - with_it
            found["critical, down", i] = critical * found["is down", i]
            found["critical, up", i] = critical * (rows @ up[i])
        for i, j in weighed.pairs:
            found["joint", (i, j)] = down_given(up[i] & ~up[j])
            found["joint", (i, j)] += down_given(~up[i] & up[j])
            found["joint, off", (i, j)] = down_given(up[i] & up[j])
            found["joint, off", (i, j)] += down_given(~up[i] & ~up[j])
        return found

    if when == "x":
        schedule = diagram.schedule(max(times))
        rows = chain.follow(times, diagram.step, schedule).rows[:, :n]
        return parts(rows).__getitem__
    if when == "window":
        each = [
            averaged(chain, chain.start[:n], t * diagram.step, parts)
            for t in times
        ]
        return lambda key: np.array([found[key] for found in each])
    if diagram.period is None:
        ever = chain.long_run(diagram.step)
        row = np.array([[ever[s] for s in chain.states]])
        found = parts(row)
        return lambda key: found[key][0]
    raise NotImplementedError


def averaged(chain, start, length, parts) -> dict:
    """``parts`` of the states' probabilities, averaged over a ``length``
    of time from ``start``: by Gauss and Legendre's rule on the later half
    of it, on the later half of what is before that, and so on; and then on
    all that is left before them (a system that starts down is down then)."""
    nodes, weights = np.polynomial.legendre.leggauss(8)
    n, halves = len(chain.states), 24
    rates = chain.rates[:n, :n]
    each = [
        exponential(rates, length * (3 + node) / 4 / 2**halves)
        for node in nodes
    ]
    first = [
        exponential(rates, length * (1 + node) / 4 / 2**halves)
        for node in nodes
    ]
    total: dict = {}

    def add(each, k):
        found = parts(np.array([start @ passed for passed in each]))
        for key, values in found.items():
            share = weights @ values / 4 / 2**k
            total[key] = total.get(key, 0.0) + share

    add(first, halves)
    for k in range(halves, -1, -1):
        add(each, k)
        each = [passed @ passed for passed in each]
    return total


def importances(diagram, when=None, times=()):
    """Every importance measure of a diagram's units, from its definition:
    at ``times``, over windows of those lengths or in the long run."""
    rbd, names = diagram.rbd(), diagram.units
    weighed = Weighed(diagram)
    ways = {"repair_crews": held_from_crews, "ccf_groups": given_states}
    way = next((ways[key] for key in ways if key in diagram.options), held)
    part = way(diagram, weighed, when, times)
    given: dict = {}
    if when:
        given = {when: np.asarray(times) * diagram.step}
        given["state"] = diagram.state

    def each(kind, of=names):
        return np.array([part((kind, i)) for i in of])

    def shares(values):
        return values / values.sum(axis=0)

    def said(name, right, of=names, size=None, **more):
        def asked():
            try:
                with np.errstate(all="ignore"):
                    found = getattr(rbd, name)(**given, **more)
            except ValueError:
                # An error, and no refusal: no answer, which is a miss.
                return np.nan
            return np.array([found[i] for i in of])

        field = " ".join(["", *map(str, more.values()), when or ""]).rstrip()
        return finite(f"RepairableRBD.{name}{field}", asked, right, size=size)

    down, critical = part("down"), each("critical")
    yield said("birnbaum_importance", critical)
    if not when:
        yield said("structural_importance", weighed.matters())
    if way is held_from_crews:
        gain = each("gain")
    else:
        gain = each("critical, down")
    # A difference of two values is held to its own size, or to a ten
    # millionth of theirs, near which it is mostly their rounding.
    yield said("improvement_potential", gain, size=gain + 1e-7 * down)
    pairs = weighed.pairs
    if pairs:
        joint = each("joint", pairs) - each("joint, off", pairs)
        yield said("joint_importance", joint, pairs)
    if np.any(critical.sum(axis=0) == 0):
        return
    yield said("differential_importance", shares(critical))
    working = each("critical, up")
    yield said("criticality_importance", working / (1 - down), kind="success")
    if np.any(down == 0):
        return
    failed = each("critical, down")
    yield said("criticality_importance", failed / down)
    yield said(
        "differential_importance", shares(failed), change="proportional"
    )
    with np.errstate(divide="ignore"):
        yield said("risk_reduction_worth", down / each("down with"))
    yield said("risk_achievement_worth", each("down without") / down)
    yield said("fussell_vesely", each("cut") / down)
    yield said("fussell_vesely", each("path") / down, fv_type="p")
    yield said("fussell_vesely", each("cuts") / down, method="rare_event")


@problem("closed form: the definitions, on two units in parallel")
def a_pair_with_one_down():
    """Two alike units in parallel, one of them in a repair at 0, with a
    crew each or one crew between them: with either held up the pair never
    fails, so both are behind all of its downtime."""
    fails, mended = 1 / 500, 1 / 20
    units = dict.fromkeys("ab", a_component(fails, mended))
    state = {"a": NodeState(alive=False)}
    for options in ({}, {"repair_crews": 1}):
        rbd = RepairableRBD(SHAPES["parallel"][1], units, **options)
        for when in ("x", "window"):
            given = {when: 1_000.0, "state": state}

            def asked(name, given=given, rbd=rbd):
                try:
                    with np.errstate(all="ignore"):
                        return list(getattr(rbd, name)(**given).values())
                except ValueError:
                    # An error, and no refusal: no answer, which is a miss.
                    return np.nan

            for name, right in (
                ("joint_importance", -1.0),
                ("risk_reduction_worth", math.inf),
                ("criticality_importance", 1.0),
                ("fussell_vesely", 1.0),
            ):
                yield finite(
                    f"RepairableRBD.{name} {when}",
                    functools.partial(asked, name),
                    right,
                )


@drawn(HOW + "; each measure from its definition")
def importance_of_units(rng):
    """The importance measures of one to five units that are independent, of
    constant rates or of other lives, tested for hidden failures, or that
    share repair crews or a common cause: in the long run, and at times
    or over windows."""
    kind = rng.choice(["alone", "lives", "tests", "crews", "causes"])
    if kind == "crews":
        diagram = shared.crewed(rng, 4)
    elif kind == "causes":
        diagram = shared.with_common_causes(rng, 4)
    elif kind == "lives":
        diagram = of_other_lives(rng, stages=2)
    elif kind == "tests":
        diagram = tested_in_turn(rng)
    else:
        diagram = of_independent_units(rng)
    yield from importances(diagram)
    late = late_times(rng, 20_000, diagram.step)
    # At a test's own time all may be known to be up, and none matter.
    busy = [due for due, _ in diagram.schedule(late.max())]
    times = np.setdiff1d(late, busy)
    if len(times):
        when = str(rng.choice(["x", "window"]))
        yield from importances(diagram, when, times)


@drawn(HOW)
def systems_inside_systems(rng):
    """A node that is a diagram of its own, beside plain units: over time
    and in the long run, when the whole first fails, and which of its nodes
    matter."""
    diagram = shared.with_a_system_inside(rng)
    times = drawn_times(rng, FAR, diagram.step)
    yield from shared.compared(diagram, times)
    yield from first_failure(diagram, times)
    yield from importances(diagram)


# Who makes it change, and how fast.


def whose(diagram) -> list:
    """All that make a change of their own: the units, and the causes that
    fail several, by the tuple of all that they may fail."""
    shared = [part.together for part in diagram.parts if part.together]
    return [*diagram.units, *shared]


@problem(HOW)
def the_hours_after_a_test():
    """A unit of a mean life of 50,000 hours, tested once a year, in 2 hours
    on average, and mended in 8 when it is found failed: in the two days
    after its first test. And a pair tested every 100 hours, in 1 hour on
    average, and mended in half a minute: how much of the time it is
    down."""
    test = steady(1 / 2)
    yearly = Unit(
        steady(1 / 50_000),
        steady(1 / 8),
        tested=(8_760, 8_760, test, 1.0, 1),
    )
    diagram = Diagram([Alone("a", yearly)], SHAPES["one"][1])
    times = 8_760 + np.array([1, 2, 4, 8, 16, 24, 48])
    at = diagram.chain().follow(times, 1.0, diagram.schedule(max(times)))
    rbd = diagram.rbd()
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(times.astype(float)),
        at.probability(lambda state: not diagram.working(state)),
    )
    yield from rates_of_change(diagram, times)
    often = Unit(
        steady(1 / 1000), steady(100.0), tested=(100, 100, steady(1.0), 1.0, 1)
    )
    names, edges, votes = SHAPES["parallel"]
    pair = Diagram([Alone(name, often) for name in names], edges, votes)
    ever = pair.chain().long_run(1.0, 100, pair.schedule(100))
    yield Answer(
        "RepairableRBD.mean_unavailability",
        lambda: pair.rbd().mean_unavailability(),
        ever["downtime"],
    )


@drawn(HOW + "; each change is whose failure or repair it is")
def whose_changes(rng):
    """How fast a system's availability is changing, and by which of its
    units (``availability_rate``); and by whose failures the system fails
    (``barlow_proschan_importance``)."""
    diagram = of_any_kind(rng)
    longest = 3 * diagram.period if diagram.period else 20_000
    times = late_times(rng, longest, diagram.step)
    yield from rates_of_change(diagram, times)
    yield from whose_failures(diagram, times)


def rates_of_change(diagram, times):
    """The rate at which the availability changes at each time, and each
    one's part in it: what its repairs bring back less what its failures
    take away, and measured by the two together."""
    rbd, state = diagram.rbd(), diagram.state
    t, said = np.asarray(times) * diagram.step, "availability_rate"

    @functools.cache
    def given():
        return rbd.availability_rate(t, state=state)

    @functools.cache
    def flows(at):
        """What each takes away or brings back in a state."""
        works = diagram.working(at)
        found: dict = {}
        for by, change, then in diagram.changes(at):
            if diagram.working(then) != works:
                key = ("lost" if works else "back", by)
                found[key] = found.get(key, 0.0) + change.size
        return found

    part = followed(diagram, flows, "x", times)
    names = whose(diagram)
    net = {by: part(("back", by)) - part(("lost", by)) for by in names}
    size = {by: part(("back", by)) + part(("lost", by)) for by in names}
    yield Answer(
        f"RepairableRBD.{said} rate",
        lambda: given().rate,
        sum(net.values()),
        size=sum(size.values()),
    )
    for by in names:
        yield Answer(
            f"RepairableRBD.{said} node_rate",
            lambda by=by: given().node_rate[by],
            net[by],
            size=size[by],
        )
    schedule = diagram.schedule(max(times))
    if schedule:
        yield from jumps(diagram, schedule, given)


def jumps(diagram, schedule, given):
    """How far the availability jumps at each test, and each unit's part in
    it, the units independent: a difference, measured by the chances of being
    down just before it and just after."""
    chain, names = diagram.chain(), diagram.units
    dates = [due * diagram.step for due, _ in schedule]
    parts, size = [], []
    for n, (due, _) in enumerate(schedule):
        sides = [
            chain.follow([due], diagram.step, schedule[:done])
            for done in (n, n + 1)
        ]
        before, after = (
            {
                name: at.probability(lambda s: name in diagram.up(s))[0]
                for name in names
            }
            for at in sides
        )
        parts.append(shared_out(diagram, before, after))
        down = (
            at.probability(lambda s: not diagram.working(s)) for at in sides
        )
        size.append(math.fsum(chance[0] for chance in down))

    def listed(values):
        """Those given at the dates, and any at other times."""
        found = dict(zip(given().jump_times, values))
        at = [found.pop(date, 0.0) for date in dates]
        return [*at, sum(map(abs, found.values()))]

    size.append(1.0)
    yield Answer(
        "RepairableRBD.availability_rate jumps",
        lambda: listed(given().jumps),
        [math.fsum(part.values()) for part in parts] + [0.0],
        size=size,
    )
    for name in names:
        yield Answer(
            "RepairableRBD.availability_rate node_jumps",
            lambda name=name: listed(given().node_jumps[name]),
            [part[name] for part in parts] + [0.0],
            size=size,
        )


def shared_out(diagram, before, after) -> dict:
    """How far the chance that the system works moves as each unit's own
    goes from ``before`` to ``after``, the units independent: each one's
    part is what it moves it, on average over every order in which they
    may go (Shapley's value)."""
    names = diagram.units
    working = [each for each in subsets(names) if diagram.works(each)]

    def works(p):
        return math.fsum(
            math.prod(p[i] if i in each else 1 - p[i] for i in names)
            for each in working
        )

    orders = list(itertools.permutations(names))
    parts = dict.fromkeys(names, 0.0)
    for order in orders:
        now = dict(before)
        for name in order:
            was, now[name] = works(now), after[name]
            parts[name] += (works(now) - was) / len(orders)
    return parts


def whose_failures(diagram, times):
    """The share of the system's failures that are each one's: over windows
    of the lengths ``times``, and in the long run."""
    rbd, state = diagram.rbd(), diagram.state
    t, said = times * diagram.step, "RepairableRBD.barlow_proschan_importance"
    chain, period = diagram.chain(), diagram.period
    at = chain.follow(times, diagram.step, diagram.schedule(max(times)))
    ever = chain.long_run(diagram.step, period, diagram.schedule(period or 0))

    @functools.cache
    def over():
        return rbd.barlow_proschan_importance(window=t, state=state)

    in_the_long_run = functools.cache(rbd.barlow_proschan_importance)
    # (Units that may never fail come to a system that fails no more.)
    lasting = ever["failures"] * max(t) > SMALLEST
    for by in whose(diagram):
        cause = (by, "fails the system")
        yield Answer(
            f"{said} window",
            lambda by=by: over()[by],
            at.count(cause) / at.count("failures"),
        )
        if not lasting:
            continue
        yield Answer(
            said,
            lambda by=by: in_the_long_run()[by],
            ever.get(cause, 0.0) / ever["failures"],
        )


@drawn(HOW + "; the unavailability written out as a sum of products")
def where_a_pfd_comes_from(rng):
    """Each unit's share, and each common cause's, of a system's average
    probability of failure on demand (``pfd_breakdown``): units tested for
    hidden failures, that a common cause may fail together, or units
    repaired at once that one may."""
    kind = rng.choice(["tested", "tested, causes", "causes"])
    if kind == "tested":
        diagram = tested_in_turn(rng)
    elif kind == "causes":
        diagram = shared.with_common_causes(rng, 4)
    else:
        diagram, _, _ = shared.tested_with_common_causes(rng)
        while diagram.state:  # which would set the tests' times
            diagram, _, _ = shared.tested_with_common_causes(rng)
    rbd, names = diagram.rbd(), diagram.units
    # The chance that the system is down, the units independent, is a sum
    # of products of their own: each product's coefficient by its units.
    terms: dict = {}
    for each in subsets(names):
        less = sum(terms[other] for other in terms if other < each)
        terms[each] = (not diagram.works(set(names) - each)) - less
    apart = diagram.apart()

    def all_down(state):
        up = apart.up(state)
        return {each: 1.0 for each in terms if not up & each}

    whole = followed(diagram, lambda state: {}, None, ())("downtime")
    ever = followed(apart, all_down, None, ())
    alone = ever("downtime")
    given = functools.cache(rbd.pfd_breakdown)
    said = "RepairableRBD.pfd_breakdown"
    yield Answer(f"{said} pfd_avg", lambda: given().pfd_avg, whole)
    yield Answer(f"{said} independent", lambda: given().independent, alone)
    for name in names:
        # Each product goes to its units in equal shares.
        own = math.fsum(
            count * ever(each) / len(each)
            for each, count in terms.items()
            if name in each
        )
        yield Answer(
            f"{said} components",
            lambda name=name: given().components[name],
            own,
        )
        yield Answer(
            f"{said} fractions",
            lambda name=name: given().fractions[name],
            own / whole,
        )
    for by in whose(diagram)[len(names) :]:
        yield Answer(
            f"{said} groups",
            lambda by=by: given().groups[by],
            whole - alone,
        )


# How much it carries.


def a_capacity(rng):
    """How much a unit carries: so much, or at times one of two levels."""
    most = float(rng.integers(20, 101))
    if rng.random() < 0.8:
        return most
    share = float(rng.uniform(0.5, 0.95))
    return {most: share, float(rng.integers(5, 20)): 1 - share}


@drawn(HOW + "; in each state, the least that a cut can carry")
def capacities(rng):
    """How much a system carries, in the long run, at times and over
    windows: units that each carry so much, which may depend on each
    other, and nodes that carry less in some states or stages."""
    kind = rng.choice(["any", "states", "stages"], p=[0.6, 0.2, 0.2])
    if kind == "states":
        diagram = shared.with_a_node_of_states(rng, carries=True)
    elif kind == "stages":
        diagram = shared.with_a_degrading_unit(rng)
    else:
        diagram = of_any_kind(rng)
    limited = [name for name in diagram.units if name != "node"]
    diagram.capacity = {
        name: a_capacity(rng) for name in limited if rng.random() < 0.8
    } or dict.fromkeys(limited[:1], 50.0)
    rbd, state = diagram.rbd(), diagram.state
    times = drawn_times(rng, FAR, diagram.step)
    t = times[times > 0] * diagram.step
    for name, given, when in (
        ("capacity_distribution", rbd.capacity_distribution, None),
        ("point_capacity", lambda: rbd.point_capacity(t, state=state), "x"),
        (
            "mission_capacity",
            lambda: rbd.mission_capacity(t, state=state),
            "window",
        ),
    ):
        part = followed(diagram, diagram.carried, when, times[times > 0])
        yield from carried(name, functools.cache(given), diagram, part)


def carried(name, given, diagram, part):
    """What one of the capacities' distributions says, beside the chance
    ``part`` gives of each level."""
    said = f"RepairableRBD.{name}"
    states = diagram.chain().states
    levels = sorted({level for s in states for level in diagram.carried(s)})
    chances = np.array([part(level) for level in levels])

    def listed():
        """The chances given to the levels, and to any other."""
        has, rows = given().levels, given().probabilities
        each = [rows[has == level].sum(axis=0) for level in levels]
        return np.array([*each, rows[~np.isin(has, levels)].sum(axis=0)])

    yield Answer(
        f"{said} probabilities",
        listed,
        np.array([*chances, 0.0 * chances[0]]),
    )
    amounts = np.array(levels)
    most = amounts[np.isfinite(amounts)].max()
    for demand in (most, most / 2):
        yield Answer(
            f"{said} meets",
            lambda demand=demand: given().meets(demand),
            chances[amounts >= demand].sum(axis=0),
        )
        if demand:
            yield Answer(
                f"{said} delivered_fraction",
                lambda demand=demand: given().delivered_fraction(demand),
                np.minimum(amounts / demand, 1.0) @ chances,
            )
    if np.isfinite(amounts).all():
        yield Answer(f"{said} mean", lambda: given().mean, amounts @ chances)


# What the simulations say.

RUNS = 300


@drawn(HOW + "; each estimate held to its own standard error")
def simulated(rng):
    """A system simulated over 5,000 hours: how long it is up, and at what
    times, what its repairs and its downtime cost and how much it delivers,
    for a run as it is or made more precise, with exact values in place of
    its own where there are any; and its first failure, or another system
    beside it."""
    kinds = shared.with_a_pair, shared.with_other_lives, of_any_kind
    diagram = kinds[rng.choice(3, p=[0.25, 0.25, 0.5])](rng)
    if diagram.steady:
        diagram.state, diagram.steady = None, False
    carries = {name: a_capacity(rng) for name in diagram.units}
    diagram.capacity = carries if rng.random() < 0.5 else {}
    prices = {n: float(rng.integers(1, 100)) for n in diagram.units}
    lost, demand = float(rng.integers(1, 10)), float(rng.integers(20, 101))
    until = round(5_000 / diagram.step)
    times = np.unique(rng.integers(1, until + 1, 3))

    def parts(state):
        flows = diagram.carried(state) if diagram.capacity else {}
        met = sum(min(a / demand, 1.0) * p for a, p in flows.items())
        found = {"delivered": met} if met else {}
        if any(p.called_out(s) for p, s in zip(diagram.parts, state) if call):
            found["called out"] = 1.0
        return found

    call = diagram.options.get("call_out")
    chain = diagram.chain(also=parts)
    at = chain.follow([*times, until], diagram.step, diagram.schedule(until))
    down = at.probability(lambda state: not diagram.working(state))[:-1]
    repairs = {n: at.count((n, "corrective"))[-1] for n in diagram.units}
    paid = math.fsum(prices[n] * repairs[n] for n in diagram.units)
    if call:
        paid += call["fee"] * at.count(CALLED_OUT)[-1]
        paid += call["rate"] * at.count("called out")[-1]
    if not often(RUNS * at.count("failures")[-1]):
        yield from simulated(rng)  # draw another
        return
    rbd = diagram.rbd(
        {name: {"repair_cost": price} for name, price in prices.items()},
        downtime_cost_rate=lost,
    )
    run = functools.partial(
        rbd.availability,
        5_000.0,
        mc_samples=RUNS,
        seed=int(rng.integers(2**31)),
        state=diagram.state,
        **({"demand": demand} if diagram.capacity else {}),
    )
    as_it_is = shared.Asked(lambda: run(control_variate=False))
    ways = [{}, {"antithetic": True, "control_variate": False}]
    ways += [{"control_variate": True}, {"conditional": True}]
    way = ways[rng.integers(len(ways))]
    runs = [
        ("", as_it_is),
        (
            " ".join([" with", *way]) if way else "",
            shared.Asked(lambda: run(**way)),
        ),
    ]
    values = [
        (
            "availability mean_availability_interval",
            lambda result: result.mean_availability_interval(),
            1 - at.count("downtime")[-1] / 5_000,
        ),
        (
            "cost mean_interval",
            lambda result: result.cost.mean_interval(),
            paid + lost * at.count("downtime")[-1],
        ),
    ]
    if diagram.capacity:
        values.append(
            (
                "availability delivered_fraction_interval",
                lambda result: result.delivered_fraction_interval(),
                at.count("delivered")[-1] / 5_000,
            )
        )
    for how, result in runs:
        for name, interval, right in values:
            yield result.estimated(
                f"RepairableRBD.{name}{how}", interval, right
            )
    for due, q in zip(times * diagram.step, down):
        if often(RUNS * min(q, 1 - q)):

            def seen(result, what, due=due):
                i = np.searchsorted(result.timeline, due, side="right") - 1
                return getattr(result, what)[i]

            yield Answer(
                "RepairableRBD.availability availability",
                as_it_is.of(functools.partial(seen, what="availability")),
                1 - q,
                standard_error=seen(as_it_is.value, "availability_se"),
            )
    if diagram.state or rng.random() < 0.5:
        yield from first_failures_seen(rng, diagram, times)
    else:
        yield from side_by_side(rng, diagram)


def first_failures_seen(rng, diagram, times):
    """The first failures of a run's simulations; one with none in the
    5,000 hours counts as failing at their end."""
    rbd, until = diagram.rbd(), round(5_000 / diagram.step)
    stopped = diagram.chain(
        stop=True,
        also=lambda state: {} if state == "failed" else {"lasts": 1.0},
    )
    at = stopped.follow([*times, until], diagram.step, diagram.schedule(until))
    lasts = at.probability(lambda state: state != "failed")[:-1]
    given = {
        "state": diagram.state,
        "method": "simulate",
        "mc_samples": 4 * RUNS,
        "seed": int(rng.integers(2**31)),
    }
    kept = [i for i, p in enumerate(lasts) if often(4 * RUNS * min(p, 1 - p))]
    if kept:
        t = times[kept] * diagram.step
        yield Answer(
            "RepairableRBD.first_failure_sf simulate",
            lambda: rbd.first_failure_sf(t, t_simulation=5_000.0, **given),
            lasts[kept],
            standard_error=np.sqrt(
                lasts[kept] * (1 - lasts[kept]) / (4 * RUNS)
            ),
        )
    with warnings.catch_warnings():
        # It says how many had none.
        warnings.simplefilter("ignore")
        mean = rbd.mean_time_to_first_failure(t_simulation=5_000.0, **given)
    yield estimated(
        "RepairableRBD.mean_time_to_first_failure simulate",
        mean,
        at.count("lasts")[-1],
    )


def side_by_side(rng, diagram):
    """The system beside another one, both new and simulated on the same
    draws; and its simulations' own values."""
    other = of_any_kind(rng)
    while other.state:
        other = of_any_kind(rng)
    ups, both = [], (diagram, other)
    for each in both:
        until = round(5_000 / each.step)
        at = each.chain().follow([until], each.step, each.schedule(until))
        ups.append(1 - at.count("downtime")[0] / 5_000)
    one, other = (each.rbd() for each in both)
    seed = int(rng.integers(2**31))
    for how, more in ((" simulated", {"control_variate": False}), ("", {})):
        yield estimated(
            f"RepairableRBD.compare{how}",
            one.compare(other, 5_000.0, mc_samples=RUNS, seed=seed, **more),
            ups[0] - ups[1],
            size=2 - sum(ups),
        )
    each = one.simulation_samples(5_000.0, RUNS, seed=seed).availability
    yield Answer(
        "RepairableRBD.simulation_samples availability",
        each.mean(),
        ups[0],
        standard_error=each.std(ddof=1) / math.sqrt(RUNS),
    )
