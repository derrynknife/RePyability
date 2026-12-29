"""Diagrams that are not repaired, against every state of their parts."""

import functools
import itertools
import math
from dataclasses import replace
from statistics import NormalDist
from typing import List

import numpy as np
import surpyval as surv
from scipy import special

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    DegradingNode,
    LoadSharingModel,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    RepeatedNode,
    RepeatedStandbyNode,
    Shocks,
    StandbyModel,
    Timeline,
    stress_strength,
    stress_strength_over_time,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.lives import drawn_again
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    problem,
)
from repyability.tests.accuracy.systems import Stages
from repyability.tests.accuracy.unrepaired import (
    NODES,
    Aged,
    Counted,
    Failed,
    Life,
    System,
    Works,
    a_diagram,
    a_life,
    area,
    by_shared_cause,
    drawn_times,
    log_of,
    most_through,
    pieces,
    rising,
    shared_shares,
    shares,
    slopes_beside,
    some_shares,
    together,
    when,
)

HOW = "every state of the parts counted, each life's formula written out"
SAID = "NonRepairableRBD."
#: A step along i, which gives a slope as the imaginary part, of no
#: difference.
STEP = 1e-30j


def built(diagram, models, **more) -> NonRepairableRBD:
    """RePyability's diagram of ``diagram``, its parts given ``models``."""
    junctions = {name: PerfectReliability for name in diagram.votes}
    return NonRepairableRBD(
        diagram.edges,
        {**models, **junctions, **diagram.same},
        k=diagram.votes,
        **more,
    )


def a_system(rng, fewest=1, most=7, mean=None):
    """A system drawn, and RePyability's diagram of it. The times are in
    hours or, now and then, in years or millions of hours."""
    diagram = a_diagram(rng, int(rng.integers(fewest, most + 1)))
    if mean is None:
        mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    lives = {
        part: a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        for part in diagram.parts
    }
    system = System(diagram, lives)
    return system, built(diagram, models(system))


def times_for(rng, system, count=6) -> np.ndarray:
    """Times by which a trillionth to all but a millionth of those that
    fail have: a ratio of smaller chances is not asked for."""
    few = np.exp(rng.uniform(np.log(1e-12), np.log(0.5), count - count // 3))
    most = 1 - np.exp(rng.uniform(np.log(1e-6), np.log(0.5), count // 3))
    times = [system.failed_by(share) for share in ever(system, few, most)]
    return np.maximum(times, 1e-6 * system.longest)


def ever(system, *shares) -> np.ndarray:
    """Those ``shares`` of the systems that fail, but not at once, with the
    ones that do: what have failed by the same times."""
    least = float(system.fails(0.0))
    return least + np.concatenate(shares) * (1 - system.never - least)


def densities(said, asked, system, t, density):
    """How fast failures come, at ``t`` and as the failures of some parts
    begin, just after which is meant. A density is per unit of time, so it is
    taken with the time: the same in any unit (and above 0)."""
    for name, at in (said, t[t > 0]), (
        said + " as a life begins",
        system.begins,
    ):
        if len(at):
            yield Answer(
                name, lambda at=at: at * asked.df(at), at * density(at)
            )


def or_nan(ask):
    """``ask``, giving nan where it raises an error in place of a result."""

    def found():
        try:
            return ask()
        except (ValueError, ArithmeticError):
            return math.nan

    return found


def rows(keys, ask, *given, **options):
    """A function that gives what ``ask`` does, a dict, a row for each of
    its ``keys``."""

    def found():
        results = ask(*given, **options)
        return np.array([results[key] for key in keys])

    return found


@drawn(HOW)
def values(rng):
    """Up to seven parts, their lives of any kind, in a drawn diagram."""
    system, rbd = a_system(rng)
    t = drawn_times(rng, system.longest)
    p, q = system.at(t)
    works, fails = system.counted.chances(p, q)
    yield Answer(SAID + "sf", lambda: rbd.sf(t), works)
    yield Answer(SAID + "ff", lambda: rbd.ff(t), fails)
    yield Answer(SAID + "sf by cuts", lambda: rbd.sf(t, method="c"), works)
    yield Answer(SAID + "ff by cuts", lambda: rbd.ff(t, method="c"), fails)
    parts = system.parts
    yield Answer(SAID + "node_sf", rows(parts, rbd.node_sf, t), [*p.values()])
    yield Answer(SAID + "node_ff", rows(parts, rbd.node_ff, t), [*q.values()])
    yield from densities(SAID + "df", rbd, system, t, system.density)
    # The rest are of those that still work.
    some = (works > 1e-200) & (t > 0)
    if some.any():
        s = t[some]
        yield Answer(
            SAID + "hf",
            lambda: s * rbd.hf(s),
            s * system.density(s) / works[some],
        )
        hazard = -log_of(works, fails)[some]
        yield Answer(SAID + "Hf", lambda: rbd.Hf(s), hazard)
        more = drawn_times(rng, system.longest, len(s))
        yield Answer(
            SAID + "cs",
            lambda: rbd.cs(more, s),
            system.works(s + more) / works[some],
        )


@drawn(HOW)
def held_parts(rng):
    """A diagram with some of its parts held working or failed."""
    system, rbd = a_system(rng, fewest=2)
    t = drawn_times(rng, system.longest)
    p, q = system.at(t)
    held = {}
    for part in rng.permutation(system.parts)[1:]:
        if rng.random() < 0.5:
            held[str(part)] = up = bool(rng.random() < 0.7)
            p[part], q[part] = np.full(len(t), up), np.full(len(t), not up)
    given = {
        "working_nodes": [part for part, up in held.items() if up],
        "broken_nodes": [part for part, up in held.items() if not up],
    }
    works, fails = system.counted.chances(p, q)
    yield Answer(SAID + "sf", lambda: rbd.sf(t, **given), works)
    yield Answer(SAID + "ff", lambda: rbd.ff(t, **given), fails)
    critical = system.counted.birnbaum(p, q)
    yield Answer(
        SAID + "birnbaum_importance",
        rows(system.parts, rbd.birnbaum_importance, t, **given),
        [critical[part] for part in system.parts],
    )


@drawn(HOW)
def lives(rng):
    """The mean life and the times by which given shares have failed."""
    system, rbd = a_system(rng)
    yield from how_long(SAID, rng, system, rbd)
    yield Answer(
        SAID + "node_mttf",
        rows(system.parts, rbd.node_mttf),
        [
            math.inf if life.never else (1 - life.at_once) * life.mean
            for life in system.lives.values()
        ],
    )


def how_long(said, rng, system, asked):
    """The mean life and the times by which given shares have failed."""
    yield Answer(said + "mean", asked.mean, system.mean)
    shares = drawn_shares(rng, system)
    times = [system.failed_by(share) for share in shares]
    yield Answer(said + "bx_life", lambda: asked.bx_life(100 * shares), times)
    if hasattr(asked, "qf"):
        yield Answer(said + "qf", lambda: asked.qf(shares), times)
    yield Answer(
        said + "time_to_reliability",
        lambda: asked.time_to_reliability(1 - shares),
        times,
    )


def drawn_shares(rng, system) -> np.ndarray:
    """Shares that fail by some time: few, some and most, each rounded so
    that what is left tells it too. (Next to a share that fails at once, as
    few as the smallest chance would be lost in its rounding.)"""
    few = 1e-6 if system.fails(0.0) else SMALLEST
    ranges = (few, 0.1), (0.1, 0.9), (0.9, 0.9999)
    drawn = [math.exp(rng.uniform(*np.log(each))) for each in ranges]
    return 1 - (1 - ever(system, drawn))


@drawn(HOW)
def importances(rng):
    """Every measure of a part's importance."""
    system, rbd = a_system(rng, fewest=2, most=6)
    yield from measures(SAID, rbd, system, times_for(rng, system))


def measures(said, asked, system, t):
    """The measures at ``t`` that ``asked`` gives, by their definitions."""
    parts, counted = system.parts, system.counted
    p, q = system.at(t)
    works, fails = counted.chances(p, q)
    critical = counted.birnbaum(p, q)

    def compared(name, right, **options):
        return Answer(
            " ".join([said + name, *map(str, options.values())]),
            rows(parts, getattr(asked, name), t, **options),
            [right[part] for part in parts],
        )

    yield compared("birnbaum_importance", critical)
    missed = {part: critical[part] * q[part] for part in parts}
    yield compared("improvement_potential", missed)
    # The chance of having failed with a part sure to work, or failed.
    sure, not_so = np.ones(len(t)), np.zeros(len(t))
    up, down = (
        {
            part: counted.chances({**p, part: a}, {**q, part: b})[1]
            for part in parts
        }
        for a, b in ((sure, not_so), (not_so, sure))
    )
    yield compared(
        "risk_achievement_worth", {n: down[n] / fails for n in parts}
    )
    with np.errstate(divide="ignore"):
        yield compared(
            "risk_reduction_worth", {n: fails / up[n] for n in parts}
        )
    yield compared(
        "criticality_importance", {n: missed[n] / fails for n in parts}
    )
    kept = {part: critical[part] * p[part] for part in parts}
    if (works > 0).all():
        yield compared(
            "criticality_importance",
            {n: kept[n] / works for n in parts},
            kind="success",
        )
    weights = counted.weights(p, q)
    for kind, sets in ("c", counted.cuts), ("p", counted.paths):
        failed = {
            each: ~counted.up[:, [parts.index(n) for n in each]].any(1)
            for each in sets
        }
        some_set, summed = {}, {}
        for part in parts:
            mine = [failed[each] for each in sets if part in each]
            any_of = np.any([np.zeros(len(weights), bool), *mine], axis=0)
            some_set[part] = weights[any_of].sum(0) / fails
            summed[part] = sum(weights[one].sum(0) for one in mine) / fails
        yield compared("fussell_vesely", some_set, fv_type=kind)
        yield compared(
            "fussell_vesely", summed, fv_type=kind, method="rare_event"
        )
    for change, kind, moved in (
        ("uniform", "failure", critical),
        ("proportional", "failure", missed),
        ("proportional", "success", kept),
    ):
        whole = sum(moved.values())
        yield compared(
            "differential_importance",
            {part: moved[part] / whole for part in parts},
            change=change,
            kind=kind,
        )
    half = {part: 0.5 for part in parts}
    structural = counted.birnbaum(half, half)
    yield Answer(
        said + "structural_importance",
        rows(parts, asked.structural_importance),
        [structural[part] for part in parts],
    )


def table(said, asked, system_lives, keys, answers, *given):
    """What the one table of every measure says of two of them, the
    ``answers`` of which are given. It has the shares of the failures too,
    so it is asked for only where these do not take it long."""
    if any(life.rushes for life in system_lives.values()):
        return
    found = functools.cache(lambda: asked.importances(*given).measures)
    right = {answer.result: answer.right for answer in answers}
    for name in "birnbaum_importance", "criticality_importance":
        yield Answer(
            said + "importances " + name,
            rows(keys, lambda name=name: found()[name]),
            right[said + name],
        )


@drawn(HOW)
def pairs_of_parts(rng):
    """How much two parts' importance rests on each other's."""
    system, rbd = a_system(rng, fewest=2, most=6)
    yield pairs(SAID, rbd, system, times_for(rng, system))


def pairs(said, asked, system, t) -> Answer:
    """The joint importance of each two parts at ``t``."""
    parts, counted = system.parts, system.counted
    p, q = system.at(t)
    sure, right, size = np.ones(len(t)), {}, {}
    works = counted.works.astype(int)
    for i, a in enumerate(parts):
        for j, b in enumerate(parts[:i]):
            both = counted.up[:, i] & counted.up[:, j]
            no_a, no_b = counted.failing(a), counted.failing(b)
            net = works - works[no_a] - works[no_b] + works[no_a[no_b]]
            weights = counted.weights({**p, a: sure, b: sure}, q)[both]
            right[frozenset((a, b))] = net[both] @ weights
            size[frozenset((a, b))] = np.abs(net[both]) @ weights

    def given():
        found = asked.joint_importance(t)
        return {frozenset(pair): value for pair, value in found.items()}

    return Answer(
        said + "joint_importance",
        rows(right, given),
        [*right.values()],
        size=[*size.values()],
    )


@drawn(HOW)
@drawn_again
def causes_of_failure(rng):
    """Which part's failing fails the system: its rate at a time, and its
    share of the failures by a time and over the whole life."""
    system, rbd = a_system(rng, fewest=2, most=6)
    parts = system.parts
    t = times_for(rng, system, 4)
    rates = system.rates(t)
    yield Answer(
        SAID + "reliability_rate",
        lambda: t * rbd.reliability_rate(t).rate,
        -t * sum(rates.values()),
    )
    yield Answer(
        SAID + "reliability_rate node_rate",
        lambda: t * rows(parts, lambda: rbd.reliability_rate(t).node_rate)(),
        [-t * rates[part] for part in parts],
    )
    yield from shares_of_failures(SAID, rbd, system, t[:2])


def shares_of_failures(said, asked, system, t):
    """Each part's share of the failures by ``t``, and of them all."""
    parts = system.parts

    def failed_by(x):
        """The chance of having failed by ``x`` by each part's failing."""
        return area(
            lambda s: np.array([*system.rates(s).values()]).T,
            [mark for mark in system.pieces if mark < x] + [x],
            # (A time just after an offset is only so far from it, as a float.)
            tolerance=1e-5,
        )

    ways = np.array([failed_by(x) for x in t])
    yield Answer(
        said + "barlow_proschan_importance",
        rows(parts, asked.barlow_proschan_importance, t),
        (ways / ways.sum(1, keepdims=True)).T,
    )
    ever = failed_by(system.pieces[-1])
    yield Answer(
        said + "barlow_proschan_importance ever",
        rows(parts, asked.barlow_proschan_importance),
        ever / ever.sum(),
    )


@drawn(HOW)
def numbers_moved(rng):
    """How the reliability moves with each number of each life."""
    system, rbd = a_system(rng, most=5)
    lives = system.lives
    named = [(part, name) for part in lives for name in lives[part].names]
    if not named:
        return
    t = times_for(rng, system, 4)
    yield sensitivity(SAID, rbd, system, named, t)
    slopes = slopes_of(system, named, t)
    moved = slopes * sizes_of(system, named)
    # Shares of a change too small to follow are not asked for.
    some = np.abs(moved).sum(0) > 1e-12
    for change, by in ("uniform", slopes), ("proportional", moved):
        for improving in (False, True) if some.any() else ():
            shares = (np.abs(by) if improving else by)[:, some]
            whole = shares.sum(0)
            yield Answer(
                SAID + "differential_importance parameters",
                rows(
                    named,
                    rbd.differential_importance,
                    t[some],
                    over="parameters",
                    change=change,
                    improving=improving,
                ),
                shares / whole,
                size=np.abs(shares).sum(0) / np.abs(whole),
            )


def sizes_of(system, named) -> np.ndarray:
    """What each ``(part, number)`` of ``named`` is moved in proportion to:
    its value, or 1 for the mean of a logarithm."""
    return np.array(
        [
            [1.0 if name == "mu" else system.lives[part].number(name)]
            for part, name in named
        ]
    )


def sensitivity(said, asked, system, named, t) -> Answer:
    """How the reliability at ``t`` moves with each ``(part, number)`` of
    ``named``: for a change in proportion, so the same in any unit."""
    sizes = sizes_of(system, named)
    given = rows(named, by_name(asked.parameter_sensitivity), t)
    right, fails = sizes * slopes_of(system, named, t), system.fails(t)
    return Answer(
        said + "parameter_sensitivity",
        lambda: sizes * given(),
        right,
        size=slopes_beside(right, np.minimum(fails, 1 - fails)),
    )


def slopes_of(system, named, t) -> np.ndarray:
    """How fast the reliability at ``t`` rises with each ``(part, number)``
    of ``named``."""
    critical = system.counted.birnbaum(*system.at(t))
    return np.array(
        [
            critical[part] * system.lives[part].slope(name, t)
            for part, name in named
        ]
    )


def by_name(ask):
    """``ask``, its results ``{part: {number: value}}`` in one dict."""
    return lambda *given: {
        (part, name): value
        for part, each in ask(*given).items()
        for name, value in each.items()
    }


@drawn(HOW)
def ranges_of_numbers(rng):
    """The reliability with each number of each life at its low and high."""
    system, rbd = a_system(rng, most=5)
    x = float(times_for(rng, system, 3)[rng.integers(3)])
    yield from ranges(SAID, rbd, system, x)


def ranges(said, asked, system, x):
    """The reliability at ``x`` with each number at each end of its range."""
    p, q = system.at(x)
    moved = asked.tornado(x).rows
    named = [(n, name) for n in system.lives for name in system.lives[n].names]
    if named:
        sizes = dict(zip(named, sizes_of(system, named)[:, 0]))
        yield ends_of_ranges(
            said, moved, sizes, lambda n, name: system.lives[n].number(name)
        )
    for end in "low", "high":
        right = []
        for row in moved:
            life = system.lives[row.key].moved(row.name, getattr(row, end))
            right.append(
                system.counted.chances(
                    {**p, row.key: life.lasts(x)},
                    {**q, row.key: life.fails(x)},
                )[0]
            )
        yield Answer(
            said + "tornado",
            [getattr(row, f"value_{end}") for row in moved],
            right,
        )


def ends_of_ranges(said, moved, sizes, number) -> Answer:
    """The two ends of each range of a tornado's rows, ``moved``: a tenth of
    its size, of ``sizes``, either side of its ``number(part, name)``, and a
    share no more than 1."""
    right = []
    for (part, name), size in sizes.items():
        most = 1.0 if name in ("f0", "lfp_p") else math.inf
        now = number(part, name)
        right.append([now - size / 10, min(now + size / 10, most)])

    def ends():
        found = {(row.key, row.name): [row.low, row.high] for row in moved}
        return [found.pop(each) for each in sizes] + [*found.values()]

    return Answer(
        said + "tornado ranges",
        ends,
        right,
        size=np.array([*sizes.values()])[:, None],
    )


@drawn(HOW)
def from_a_state(rng):
    """A diagram whose parts are at ages of their own, and some failed."""
    system, rbd = a_system(rng, most=6)
    state, left = {}, dict(system.lives)
    for part, life in system.lives.items():
        age = float(life.mean * rng.uniform(0, 2))
        without = [n for n in left if left[n] != Failed() and n != part]
        if rng.random() < 0.15 and system.diagram.works(without):
            state[part], left[part] = NodeState(alive=False), Failed()
        elif rng.random() < 0.7 and life.lasts(age) > 1e-12:
            state[part], left[part] = NodeState(age=age), Aged(life, age)
    now = System(system.diagram, left)
    parts, counted = now.parts, now.counted
    t = times_for(rng, now, 5)
    p, q = now.at(t)
    works, fails = counted.chances(p, q)
    yield Answer(
        SAID + "sf_given_state", lambda: rbd.sf_given_state(t, state), works
    )
    critical = counted.birnbaum(p, q)

    def measure(name, **options):
        return lambda: rbd.importances_given_state(t, state, **options)[name]

    yield Answer(
        SAID + "importances_given_state birnbaum",
        rows(parts, measure("birnbaum")),
        [critical[part] for part in parts],
    )
    for kind, chance, whole in ("failure", q, fails), ("success", p, works):
        if (whole > 0).all():
            yield Answer(
                SAID + f"importances_given_state criticality {kind}",
                rows(parts, measure("criticality", kind=kind)),
                [critical[part] * chance[part] / whole for part in parts],
            )
    yield Answer(
        SAID + "mean_residual_life",
        lambda: rbd.mean_residual_life(state),
        now.mean,
    )
    shares = drawn_shares(rng, now)
    yield Answer(
        SAID + "remaining_life",
        lambda: rbd.remaining_life(1 - shares, state),
        [now.failed_by(share) for share in shares],
    )


def known_today(rng, system):
    """What is known of some of a ``system``'s parts today, as the methods
    take it, and the system from now: a part held working, or failed, or
    working at an age, but one that is as new; and the parts of an age."""
    left, state = dict(system.lives), {}
    held: dict = {"working_nodes": [], "broken_nodes": []}
    for part in map(str, rng.permutation(system.parts)[1:]):
        life, how = left[part], rng.random()
        without = [n for n in left if left[n] != Failed() and n != part]
        age = float(life.mean * rng.uniform(0, 2))
        if how < 0.2:
            held["working_nodes"].append(part)
            left[part] = Works()
        elif how < 0.4 and system.diagram.works(without):
            held["broken_nodes"].append(part)
            left[part] = Failed()
        elif how < 0.8 and life.lasts(age) > 1e-12:
            state[part], left[part] = NodeState(age=age), Aged(life, age)
    return System(system.diagram, left), state, held


def nearest(given, right) -> np.ndarray:
    """The one of ``right`` that each of the ``given`` is nearest to."""
    with np.errstate(invalid="ignore"):
        apart = np.abs(np.subtract.outer(given, right))
    apart[np.equal.outer(given, right)] = 0.0
    return np.asarray(right)[np.nanargmin(apart, axis=1)]


@drawn(HOW)
def lives_from_today(rng):
    """The mean life and the times by which given shares have failed, few
    ones too, of a system some of whose parts are known to work, to have
    failed or to be of an age; and of each life that one of them may have."""
    system, rbd = a_system(rng, fewest=2, most=6)
    now, state, held = known_today(rng, system)
    yield Answer(
        SAID + "mean_residual_life held",
        lambda: rbd.mean_residual_life(state, **held),
        now.mean,
    )
    new = System(
        system.diagram,
        {
            part: life if part not in state else system.lives[part]
            for part, life in now.lives.items()
        },
    )
    yield Answer(SAID + "mean held", lambda: rbd.mean(**held), new.mean)
    if now.never == 1:
        return  # it cannot fail
    few = [math.exp(rng.uniform(math.log(1e-9), math.log(1e-6)))]
    shares = np.r_[ever(now, few), drawn_shares(rng, now)]
    times = [now.failed_by(share) for share in shares]
    yield Answer(
        SAID + "qf from a state",
        lambda: rbd.qf(shares, state=state, **held),
        times,
    )
    yield Answer(
        SAID + "remaining_life held",
        lambda: rbd.remaining_life(1 - shares[1:], state, **held),
        times[1:],
    )
    # One of the parts that is not held may have any of three lives.
    free = [p for p in now.parts if now.lives[p] not in (Works(), Failed())]
    part = str(rng.choice(free))
    given = [system.lives[part].scaled(by) for by in (0.7, 1.0, 1.6)]
    some = {part: [life.model() for life in given]}
    each = [
        System(
            now.diagram,
            {
                **now.lives,
                part: life.aged(state[part].age) if part in state else life,
            },
        )
        for life in given
    ]
    how = dict(n_draws=20, seed=3, state=state, **held)
    drawn_ = np.unique(rbd.mean_uncertainty(some, **how).samples)
    yield Answer(
        SAID + "mean_uncertainty from a state",
        drawn_,
        nearest(drawn_, [one.mean for one in each]),
    )
    asked = shares[2]
    if all(one.fails(0.0) < asked < 1 - one.never for one in each):
        drawn_ = np.unique(
            rbd.bx_life_uncertainty(100 * asked, some, **how).samples
        )
        yield Answer(
            SAID + "bx_life_uncertainty from a state",
            drawn_,
            nearest(drawn_, [one.failed_by(asked) for one in each]),
        )


def models(system) -> dict:
    """The surpyval models of a system's parts."""
    return {part: life.model() for part, life in system.lives.items()}


@drawn(HOW)
def parts_in_two_places(rng):
    """A diagram with some parts drawn twice, and one a diagram itself."""
    diagram = a_diagram(rng, int(rng.integers(2, 6)), int(rng.integers(1, 3)))
    given = {part: a_life(rng) for part in diagram.parts}
    inner, inner_rbd = a_system(rng, fewest=2, most=3, mean=1000.0)
    system = System(diagram, {**given, diagram.parts[0]: inner})
    rbd = built(
        diagram,
        {part: life.model() for part, life in given.items()}
        | {diagram.parts[0]: inner_rbd},
    )
    t = times_for(rng, system)
    p, q = system.at(t)
    works, fails = system.counted.chances(p, q)
    yield Answer(SAID + "sf", lambda: rbd.sf(t), works)
    yield Answer(SAID + "ff", lambda: rbd.ff(t), fails)
    yield Answer(SAID + "mean", rbd.mean, system.mean)
    critical = system.counted.birnbaum(p, q)
    yield Answer(
        SAID + "birnbaum_importance",
        rows(system.parts, rbd.birnbaum_importance, t),
        [critical[part] for part in system.parts],
    )


@drawn("every state of the parts counted, and the least cut of each")
def capacities(rng):
    """How much a diagram can carry, each part up to its capacity or, by
    chance, up to one of two."""
    system, _ = a_system(rng, fewest=2, most=5)
    carried = {}
    for part in system.parts:
        most = 10.0 * int(rng.integers(1, 6))
        less = float(rng.uniform(0.1, 0.9))
        carried[part] = most
        if rng.random() < 0.3:
            carried[part] = {most: 1 - less, most / 2: less}
    rbd = built(system.diagram, models(system), capacity=carried)
    t = times_for(rng, system)
    p, q = system.at(t)
    outcomes = [
        [(0.0, q[part])]
        + [
            (level, share * p[part])
            for level, share in (
                each if isinstance(each, dict) else {each: 1.0}
            ).items()
        ]
        for part, each in carried.items()
    ]
    chance: dict = {}
    for state in itertools.product(*outcomes):
        levels = dict(zip(carried, (level for level, _ in state)))
        carries = most_through(system.diagram, levels)
        chance[carries] = chance.get(carries, 0.0) + math.prod(
            share for _, share in state
        )
    found = functools.cache(lambda: rbd.capacity_distribution(t))
    said = SAID + "capacity_distribution "

    def chances():
        """The chance of each level: one that it leaves out has none."""
        given = dict(zip(found().levels, found().probabilities))
        return [given.get(level, np.zeros(len(t))) for level in chance]

    yield Answer(said + "probabilities", chances, [*chance.values()])
    demand = float(rng.uniform(1, max(chance) + 1))
    yield Answer(
        said + "meets",
        lambda: found().meets(demand),
        sum(share for level, share in chance.items() if level >= demand),
    )
    yield Answer(
        said + "mean",
        lambda: found().mean,
        sum(level * share for level, share in chance.items()),
    )
    yield Answer(
        said + "delivered_fraction",
        lambda: found().delivered_fraction(demand),
        sum(min(level / demand, 1) * share for level, share in chance.items()),
    )


def a_split(rng, size):
    """How alike parts' failures are split among causes: RePyability's
    model, and the kind, numbers and way of ``by_shared_cause``."""
    kind = str(rng.choice(["beta", "mgl", "alpha", "alpha at once"]))
    how = str(rng.choice(["rate", "exclusive", "independent"]))
    given = {"basis": "rate"} if how == "rate" else {"shocks": how}
    if kind == "beta":
        numbers = [float(rng.uniform(0.01, 0.3))]
        given = {} if how != "rate" else given
        return BetaFactor(*numbers, **given), kind, numbers, how
    if kind == "mgl":
        numbers = [float(x) for x in rng.uniform(0.05, 0.5, size - 1)]
        return MGL(*numbers, **given), kind, numbers, how
    more = [float(x) for x in 10 ** rng.uniform(-3, -1, size - 1)]
    numbers = [1 - math.fsum(more), *more]
    testing = "staggered" if kind == "alpha" else "non-staggered"
    model = AlphaFactor(numbers, testing=testing, **given)
    return model, kind, numbers, how


@drawn("every set of causes that have struck and every state counted")
def common_causes(rng):
    """Alike parts that fail together, their failures split among causes of
    their own and shared ones."""
    system, _ = a_system(rng, fewest=3, most=6)
    parts, counted = system.parts, system.counted
    size = int(rng.integers(2, min(4, len(parts)) + 1))
    members = [str(m) for m in rng.choice(parts, size, replace=False)]
    others = [part for part in parts if part not in members]
    model, kind, numbers, how = a_split(rng, size)
    first = system.lives[members[0]]
    if how != "rate":
        # Such a split is meant for chances of failing up to a tenth.
        first = a_life(rng, first.mean, plain=True)
    system = System(
        system.diagram, {**system.lives, **{m: first for m in members}}
    )
    rbd = built(
        system.diagram,
        models(system),
        ccf_groups=[CCFGroup(members, model)],
    )
    t = times_for(rng, system)
    if how != "rate":
        shares = np.exp(rng.uniform(np.log(1e-7), np.log(0.1), len(t)))
        t = np.array([when(first.fails, share) for share in shares])

    def weights(p, q, numbers=numbers):
        shares = shared_shares(kind, numbers, size)
        one = members[0]
        failed = by_shared_cause(members, shares, p[one], q[one], how)
        return counted.weights(p, q, members, failed)

    p, q = system.at(t)
    # Given that a part has failed that cannot have yet: as if it just can.
    q = {part: np.maximum(chance, 1e-100) for part, chance in q.items()}
    chance = weights(p, q)
    works, fails = (
        chance[on].sum(0) for on in (counted.works, ~counted.works)
    )
    yield Answer(SAID + "sf", lambda t=t: rbd.sf(t), works)
    yield Answer(SAID + "ff", lambda t=t: rbd.ff(t), fails)
    density = functools.partial(rising, system, weights)
    yield from densities(SAID + "df common cause", rbd, system, t, density)
    # A ratio of smaller chances is not asked for, nor what follows from the
    # failure of a member when none can have failed.
    some = (fails > 1e-12) & (np.min([*p.values()], axis=0) > 1e-9)
    some &= first.fails(t) > 0
    if not some.any():
        return
    t, chance, works, fails = (
        t[some],
        chance[:, some],
        works[some],
        fails[some],
    )
    p, q = ({n: each[some] for n, each in by.items()} for by in (p, q))

    # The measures, given that a part works or has failed.
    is_up = {part: counted.up[:, i] for i, part in enumerate(parts)}

    def given(*known):
        """The chance of having failed, and of not, given ``known``."""
        those = np.all(known, axis=0)
        some = chance[those]
        left = counted.works[those]
        whole = some.sum(0)
        return some[~left].sum(0) / whole, some[left].sum(0) / whole

    up = {part: given(is_up[part]) for part in parts}
    down = {part: given(~is_up[part]) for part in parts}
    critical = {
        n: np.where(fails < 0.5, down[n][0] - up[n][0], up[n][1] - down[n][1])
        for n in parts
    }
    gone = {part: chance[~is_up[part]].sum(0) for part in parts}
    cuts = {
        cut: np.all([~is_up[part] for part in cut], axis=0)
        for cut in counted.cuts
    }
    for name, right in {
        "birnbaum_importance": critical,
        "improvement_potential": {n: critical[n] * gone[n] for n in parts},
        "risk_achievement_worth": {n: down[n][0] / fails for n in parts},
        "criticality_importance": {
            n: critical[n] * gone[n] / fails for n in parts
        },
        "fussell_vesely": {
            n: chance[
                np.any([cuts[cut] for cut in cuts if n in cut], axis=0)
            ].sum(0)
            / fails
            for n in parts
        },
    }.items():
        yield Answer(
            SAID + name + " common cause",
            rows(parts, getattr(rbd, name), t),
            [right[part] for part in parts],
        )
    pairs = [*itertools.combinations(parts, 2)]
    side = np.where(fails < 0.5, 0, 1)
    right, sizes = [], []
    for a, b in pairs:
        each = [
            np.where(side, *given(on_a, on_b)[::-1])
            for on_a in (is_up[a], ~is_up[a])
            for on_b in (is_up[b], ~is_up[b])
        ]
        net = each[0] - each[1] - each[2] + each[3]
        right.append(np.where(side, net, -net))
        sizes.append(sum(each))

    def joint():
        found = rbd.joint_importance(t)
        return {frozenset(pair): value for pair, value in found.items()}

    yield Answer(
        SAID + "joint_importance common cause",
        rows([frozenset(pair) for pair in pairs], joint),
        right,
        size=sizes,
    )

    # How it moves with a chance or a number, by a step along i.
    def moves(names, by, numbers=numbers):
        """The rise of the chance of failing as those of ``names`` do."""
        p_, q_ = dict(p), dict(q)
        for name in names:
            p_[name] = p[name] - 1e-30j * by
            q_[name] = q[name] + 1e-30j * by
        moved = weights(p_, q_, numbers)
        rise = moved[~counted.works].sum(0).imag
        fall = moved[counted.works].sum(0).imag
        return np.where(side, -fall, rise) / 1e-30

    rates = {tuple(members): moves(members, first.density(t))}
    for part in others:
        rates[part] = moves([part], system.lives[part].density(t))
    yield Answer(
        SAID + "reliability_rate node_rate common cause",
        lambda: t * rows(rates, lambda: rbd.reliability_rate(t).node_rate)(),
        [-t * rate for rate in rates.values()],
    )
    letters = ["ccf_beta", "ccf_gamma", "ccf_delta"][: len(numbers)]
    first_letter = 0
    if kind.startswith("alpha"):
        letters = [f"ccf_alpha_{k}" for k in range(2, size + 1)]
        first_letter = 1
    slopes = {
        name: moves(members, -first.slope(name, t)) for name in first.names
    }
    for k, name in enumerate(letters, first_letter):
        moved = [complex(number) for number in numbers]
        moved[k] += 1e-30j
        if first_letter:
            moved[0] -= 1e-30j
        slopes[name] = moves([], 0.0, moved)
    # For a change in proportion.
    by = [1.0 if n == "mu" else first.number(n) for n in first.names]
    by = np.array([by + numbers[first_letter:]]).T
    moved = -by * [*slopes.values()]
    asked = rows(slopes, lambda: rbd.parameter_sensitivity(t)[tuple(members)])
    yield Answer(
        SAID + "parameter_sensitivity common cause",
        lambda: by * asked(),
        moved,
        size=slopes_beside(moved, np.minimum(works, fails)),
    )
    if how == "rate":

        def lasts(t):
            return weights(*system.at(t))[counted.works].sum(0)

        never = lasts(1e9 * system.longest)
        mean = math.inf
        if never < 1e-15:
            mean = area(lasts, system.pieces)
        yield Answer(SAID + "mean common cause", rbd.mean, mean)
        # Its members all at one age, the others new.
        age = float(first.mean * rng.uniform(0.01, 1.5))
        while first.lasts(age) < 1e-3:
            age /= 2
        old = {**system.lives, **{m: Aged(first, age) for m in members}}
        aged = System(system.diagram, old)

        def then(t, works=True):
            """The chance of working ``t`` from now, or of having failed."""
            sets = counted.works if works else ~counted.works
            return weights(*aged.at(t))[sets].sum(0)

        state = {m: NodeState(age=age) for m in members}
        yield Answer(
            SAID + "sf_given_state common cause",
            lambda: rbd.sf_given_state(t, state),
            then(t),
        )
        yield Answer(
            SAID + "mean_residual_life common cause",
            lambda: rbd.mean_residual_life(state),
            area(then, aged.pieces) if never < 1e-15 else math.inf,
        )
        least, most = float(then(0.0, False)), float(then(1e30, False))
        shares = least + np.array([1e-6, 0.1, 0.9]) * (most - least)
        yield Answer(
            SAID + "qf common cause from a state",
            lambda: rbd.qf(shares, state=state),
            [when(lambda t: then(t, False), share) for share in shares],
        )


@drawn("every set of causes that have struck and every state counted")
def outside_shocks(rng):
    """Parts of lives of their own that shocks from outside fail too."""
    system, _ = a_system(rng, fewest=2, most=5)
    parts, counted = system.parts, system.counted
    size = int(rng.integers(2, min(4, len(parts)) + 1))
    members = [str(m) for m in rng.choice(parts, size, replace=False)]
    rate, lethal = 10 ** rng.uniform(-3, 0, 2) / system.longest
    fails = float(rng.uniform(0.05, 1.0))
    rbd = built(
        system.diagram,
        models(system),
        ccf_groups=[CCFGroup(members, Shocks(rate, fails, lethal))],
    )

    def used(some, t):
        """How far the shocks that fail ``some`` have come by ``t``."""
        k = len(some)
        each = rate * fails**k * (1 - fails) ** (size - k)
        return (each + lethal * (k == size)) * t

    shocks = [
        some
        for k in range(1, size + 1)
        for some in itertools.combinations(members, k)
    ]

    def chances(t, held=None, moved=None, by=0.0):
        """The chances of working and of having failed at ``t``, with the
        own failures of one member ``held`` off, or sure, or the chance
        that one part, or one kind of shock, has ``moved`` up ``by`` so
        much of a step along i."""
        p, q = system.at(t)
        if held:
            p[held[0]], q[held[0]] = held[1] + 0 * t, 1 - held[1] + 0 * t
        if moved in p:
            p[moved], q[moved] = p[moved] - by * STEP, q[moved] + by * STEP
        causes = [({member}, p[member], q[member]) for member in members]
        for some in shocks:
            rise = by * STEP if some == moved else 0.0
            spent = used(some, t)
            lasts, strikes = np.exp(-spent) - rise, rise - np.expm1(-spent)
            causes.append((some, lasts, strikes))
        failed = together((frozenset(c), a, b) for c, a, b in causes)
        chance = counted.weights(p, q, members, failed)
        return (
            chance[counted.works].sum(0),
            chance[~counted.works].sum(0),
        )

    t = times_for(rng, system)
    yield Answer(SAID + "sf shocks", lambda: rbd.sf(t), chances(t)[0])
    yield Answer(SAID + "ff shocks", lambda: rbd.ff(t), chances(t)[1])
    without = [chances(t, (member, 0.0))[1] for member in members]
    sure = [chances(t, (member, 1.0))[1] for member in members]
    yield Answer(
        SAID + "risk_achievement_worth shocks",
        rows(members, rbd.risk_achievement_worth, t),
        np.array(without) / chances(t)[1],
    )
    yield Answer(
        SAID + "risk_reduction_worth shocks",
        rows(members, rbd.risk_reduction_worth, t),
        chances(t)[1] / np.array(sure),
    )
    # What each number and each kind of shock's rate moves, in proportion.
    right = {}
    for part, life in system.lives.items():
        for name in life.names:
            by = 1.0 if name == "mu" else life.number(name)
            by = -by * life.slope(name, t)
            right[part, name] = chances(t, moved=part, by=by)[0].imag
    for some in shocks:
        by = used(some, t) * np.exp(-used(some, t))
        right[some, "rate"] = chances(t, moved=some, by=by)[0].imag

    def slopes():
        found = {}
        for key, each in rbd.parameter_sensitivity(t).items():
            if key[0] == "shock":
                in_a_unit = used(key[1], 1.0)
                found[key[1], "rate"] = in_a_unit * each["failure_rate"]
                continue
            for name, slope in each.items():
                by = 1.0 if name == "mu" else system.lives[key].number(name)
                found[key, name] = by * slope
        return found

    right = {key: each / STEP.imag for key, each in right.items()}
    yield Answer(
        SAID + "parameter_sensitivity shocks",
        rows(right, slopes),
        [*right.values()],
        size=slopes_beside([*right.values()], np.minimum(*chances(t))),
    )
    if float(chances(1e9 * system.longest)[0]) > 1e-15:
        yield Answer(SAID + "mean shocks", rbd.mean, math.inf)
    else:
        # Until both the shocks and the parts' own lives have ended it: parts
        # that no shock fails may last long after those that one does.
        end = 50 / (rate * fails**size + lethal)
        yield Answer(
            SAID + "mean shocks",
            rbd.mean,
            area(lambda x: chances(x)[0], [*system.pieces, end]),
        )


def one_node(model) -> NonRepairableRBD:
    """A diagram of one node, for what only a diagram works out."""
    return NonRepairableRBD([("s", "a"), ("a", "t")], {"a": model})


@functools.cache
def _loaded(kind):
    """A fitted model whose life depends on a load, to give numbers to."""
    fitter = {
        "exponential": surv.ExponentialAFT,
        "weibull": surv.WeibullAFT,
        "gamma": surv.GammaAFT,
        "lognormal": surv.LogNormalAFT,
    }[kind]
    lives = np.array([50.0, 100.0, 150.0, 12.5, 25.0, 37.5])
    return fitter.fit(lives, Z=np.repeat([[1.0], [2.0]], 3, axis=0))


def under_load(life, effect):
    """A unit of the ``life`` given that ages ``exp(effect * load)`` times
    as fast under a load."""
    return _loaded(life.kind).with_params([*life.numbers, effect])


def ended(chain, on=lambda state: state is not None) -> float:
    """The mean time until a chain leaves the states that are ``on``."""
    on = [i for i, state in enumerate(chain.states) if on(state)]
    time_in = np.linalg.solve(-chain.rates[np.ix_(on, on)].T, chain.start[on])
    return float(time_in.sum())


def simulated(result, ask, right) -> Answer:
    """What ``ask()`` estimates, held to its own standard error (a mean that
    is infinite has none, and is to be given as it is)."""
    found = functools.cache(ask)
    return Answer(
        result,
        lambda: found().estimate,
        right,
        standard_error=lambda given: (
            found().standard_error if math.isfinite(right) else 0.0
        ),
    )


def ending(at, moves) -> np.ndarray:
    """How fast a chain ``at`` some times comes to its end, the state
    ``None``."""
    return at.probability(
        lambda state: sum(
            rate for rate, after, _ in moves(state) if after is None
        )
    )


def compared(said, model, t, works, fails, density, mean):
    """A node's values, its own and as a diagram's one node, or, where it
    is only drawn, a simulated mean's."""
    if model.is_simulated:
        asked = one_node(model).mean_time_to_failure_interval
        yield simulated(
            SAID + "mean_time_to_failure_interval " + said,
            lambda: asked(3_000, seed=0),
            mean,
        )
        return
    for name, asked in (said, model), (SAID[:-1], one_node(model)):
        yield Answer(name + ".sf", functools.partial(asked.sf, t), works)
        yield Answer(name + ".ff", functools.partial(asked.ff, t), fails)
        yield Answer(name + ".mean", asked.mean, mean)
    yield Answer(said + ".df", functools.partial(model.df, t), density)
    size = 1_000
    lifetimes = functools.cache(lambda: model.random(size, seed=1))
    yield Answer(
        said + ".random",
        lambda: [np.mean(lifetimes() <= x) for x in t],
        fails,
        # At least that of one of them.
        standard_error=np.maximum(np.sqrt(fails * works / size), 1 / size),
    )
    # From the last of the times that one in ten or more lasts to.
    order = np.argsort(t)
    lasting = int(np.sum(works >= 0.1))
    if 0 < lasting < len(t):
        since, later = order[lasting - 1], order[lasting:]
        yield Answer(
            said + ".cs",
            lambda: model.cs(t[later] - t[since], t[since]),
            works[later] / works[since],
        )


def lengths(rng, count) -> List[float]:
    """The mean lives of ``count`` parts, of about 1,000 each but, half the
    time, for one of them, a thousandth of that, say."""
    means = 1000 * np.exp(rng.uniform(-1, 1, count))
    if rng.random() < 0.5:
        means[rng.integers(count)] *= 10 ** rng.uniform(-4, -1)
    return means.tolist()


def steps_for(rng, count=6) -> np.ndarray:
    """Times from very soon to twenty mean lives of 1,000, in thousandths."""
    few = np.exp(rng.uniform(0, math.log(2e7), count))
    return np.unique(few.astype(int))


def effect_of(rng) -> float:
    """What a load does to a life, in the log: a little or, now and then,
    enough to make it a thousandth as long."""
    return float(rng.uniform(0, 2 if rng.random() < 0.7 else 7))


@drawn("every state followed (chain.Chain), its rules from the docstring")
def shared_loads(rng):
    """Two to four units that share a load, those left taking it up: alike
    ones of exponential or Erlang lives, or different exponential ones."""
    count = int(rng.integers(2, 5))
    needed = int(rng.integers(1, count + 1))
    load = float(rng.uniform(0.5, 4.0))
    alike, stages = rng.random() < 0.7, int(rng.integers(1, 5))
    if alike:
        mean = 1000 * math.exp(rng.uniform(-1, 1))
        lives = [Life("gamma", (float(stages), stages / mean))] * count
        if stages == 1:
            lives = [Life("exponential", (1 / mean,))] * count
        effects = [effect_of(rng) / load] * count
    else:
        stages = 1
        lives = [
            Life("exponential", (1 / mean,)) for mean in lengths(rng, count)
        ]
        effects = [effect_of(rng) / load for _ in range(count)]
    model = LoadSharingModel(
        [under_load(life, e) for life, e in zip(lives, effects)],
        load=load,
        k=needed,
    )
    rates = [stages / life.mean for life in lives]

    def moves(state):
        """``state``: the stages each unit has left, 0 once it failed."""
        for i, left in enumerate(state or ()):
            if left:
                each = load / sum(map(bool, state))
                after = (*state[:i], left - 1, *state[i + 1 :])
                after = tuple(sorted(after)) if alike else after
                works = sum(map(bool, after)) >= needed
                yield (
                    rates[i] * math.exp(effects[i] * each),
                    after if works else None,
                    {},
                )

    chain = Chain({(stages,) * count: 1.0}, moves)
    steps = steps_for(rng)
    at = chain.follow(steps, step=1e-3)
    yield from compared(
        "LoadSharingModel",
        model,
        steps * 1e-3,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ending(at, moves),
        ended(chain),
    )


@drawn("both units' lives integrated over when the first fails")
def a_loaded_pair(rng):
    """Two alike units of any one kind of life that share a load."""
    life = a_life(rng, plain=True)
    while life.kind == "mixture":
        life = a_life(rng, plain=True)
    load, effect = 2.0, effect_of(rng)
    shared, alone = math.exp(effect), math.exp(2 * effect)
    model = LoadSharingModel([under_load(life, effect)] * 2, load=load)

    def chances(t):
        """The chance that one of them lasts to ``t``, that of not and its
        density: the first fails at an age ``x``, the other unless it is
        past ``y``."""

        def after(x):
            y = x + alone * (t - x / shared)
            lost = np.where(
                life.fails(x) < 0.5,
                life.fails(y) - life.fails(x),
                life.lasts(x) - life.lasts(y),
            )
            now = alone * life.density(y)
            return (2 * life.density(x) * [life.lasts(y), lost, now]).T

        both = life.lasts(shared * t) ** 2
        return area(after, [0, shared * t], ends=True) + [both, 0, 0]

    t = life.mean / shared * 10 ** rng.uniform(-3, 2, 4)
    works, fails, density = np.array([chances(x) for x in t]).T
    first = area(lambda x: life.lasts(x) ** 2, pieces(life))
    # The second life to end: both, less the first.
    yield from compared(
        "LoadSharingModel",
        model,
        t,
        works,
        fails,
        density,
        first / shared + 2 * (life.mean - first) / alone,
    )


@drawn("every state followed (chain.Chain), its rules from the docstring")
def unlike_loads(rng):
    """Two to six units of exponential or Erlang lives, each its own, that
    share a load and can lose one to three of them, or five of six where
    each is exponential."""
    count = int(rng.integers(2, 7))
    needed = max(count - int(rng.integers(1, 4)), 1)
    load = float(rng.uniform(0.5, 4.0))
    stages = tuple(
        int(n) for n in rng.integers(1, 4 if count < 5 else 3, count)
    )
    if count > 4 and rng.random() < 0.5:
        needed, stages = 1, (1,) * count
    lives = [
        Life("gamma", (float(n), n / mean))
        for n, mean in zip(stages, lengths(rng, count))
    ]
    effects = [effect_of(rng) / load for _ in range(count)]
    model = LoadSharingModel(
        [under_load(life, e) for life, e in zip(lives, effects)],
        load=load,
        k=needed,
    )
    rates = [n / life.mean for n, life in zip(stages, lives)]

    def moves(state):
        """``state``: the stages each unit has left, 0 once it failed."""
        for i, left in enumerate(state or ()):
            if left:
                each = load / sum(map(bool, state))
                after = (*state[:i], left - 1, *state[i + 1 :])
                works = sum(map(bool, after)) >= needed
                rate = rates[i] * math.exp(effects[i] * each)
                yield rate, after if works else None, {}

    chain = Chain({stages: 1.0}, moves)
    steps = steps_for(rng)
    at = chain.follow(steps, step=1e-3)
    yield from compared(
        "LoadSharingModel",
        model,
        steps * 1e-3,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ending(at, moves),
        ended(chain),
    )


@drawn("the units' lives integrated over when the first of them fails")
def an_unlike_pair(rng):
    """Two units of any kinds of life, each its own, that share a load."""
    lives = []
    while len(lives) < 2:
        life = a_life(rng, plain=True)
        if life.kind != "mixture":
            lives.append(life)
    if rng.random() < 0.3:
        lives[0] = lives[0].scaled(10 ** rng.uniform(-3, 0))
    effects = [effect_of(rng) for _ in lives]
    # How fast each ages while both run, and alone.
    both, alone = np.exp(effects), np.exp(2 * np.array(effects))
    model = LoadSharingModel(
        [under_load(life, effect) for life, effect in zip(lives, effects)],
        load=2.0,
    )
    first, last = (0, 1), (1, 0)

    def chances(t):
        """The chance that one of them lasts to ``t``, that of not and its
        density: the one fails at ``u``, the other later or by ``t``."""

        def after(u):
            out = np.zeros((len(u), 3))
            for i, j in zip(first, last):
                x = both[j] * u
                y = x + alone[j] * (t - u)
                lost = np.where(
                    lives[j].fails(x) < 0.5,
                    lives[j].fails(y) - lives[j].fails(x),
                    lives[j].lasts(x) - lives[j].lasts(y),
                )
                now = alone[j] * lives[j].density(y)
                found = np.array([lives[j].lasts(y), lost, now])
                fails = both[i] * lives[i].density(both[i] * u)
                out += (fails * found).T
            return out

        neither = np.prod(
            [life.lasts(pace * t) for life, pace in zip(lives, both)]
        )
        middles = [life.mean / pace for life, pace in zip(lives, both)]
        marks = [0, *(m for m in middles if m < t), t]
        return area(after, marks, ends=True) + [neither, 0, 0]

    soonest = min(life.mean / pace for life, pace in zip(lives, both))
    t = soonest * 10 ** rng.uniform(-2, 2, 4)
    works, fails, density = np.array([chances(x) for x in t]).T

    def of_either(u):
        """The chance at ``u`` that neither has failed; and of each, to its
        age, that it has not and the other has."""
        lasts = [life.lasts(pace * u) for life, pace in zip(lives, both)]
        gone = [life.fails(pace * u) for life, pace in zip(lives, both)]
        on_its_own = [
            lasts[j] * gone[i] * both[j] / alone[j]
            for i, j in zip(first, last)
        ]
        return lasts[0] * lasts[1] + sum(on_its_own)

    ends = [
        at / pace for life, pace in zip(lives, both) for at in pieces(life)
    ]
    yield from compared(
        "LoadSharingModel",
        model,
        t,
        works,
        fails,
        density,
        area(of_either, sorted(ends)),
    )


def sometimes(rng) -> float:
    """A chance of working when called on: sure, half the time."""
    return 1.0 if rng.random() < 0.5 else float(rng.uniform(0.5, 1))


@drawn("both units' lives integrated over when the first fails")
def a_spare(rng):
    """A unit and a spare of any kinds of life: cold, warm or hot, whose
    switch may fail and which may not start."""
    first, spare = (a_life(rng, mean) for mean in lengths(rng, 2))
    ageing = float(rng.choice([0.0, rng.uniform(0.01, 0.99), 1.0]))
    switches, starts = sometimes(rng), sometimes(rng)
    model = StandbyModel(
        [first.model(), spare.model()],
        switching_probability=switches,
        dormancy_factor=ageing,
        start_probability=starts,
    )
    ready = switches * starts

    def after(x, left):
        """Whether the spare, called on at ``x``, lasts for the time
        ``left`` or not, and how likely it is to fail then."""
        age = ageing * x + left
        lost = 1 - ready + ready * spare.fails(age)
        return np.array(
            [ready * spare.lasts(age), lost, ready * spare.density(age)]
        )

    def chances(t):
        """The chance of lasting to ``t``, that of not and its density."""
        # How long before t a spare called on can first fail at t.
        begins = []
        if ageing < 1:
            begins = [(spare.offset - ageing * t) / (1 - ageing)]
        # Told by when the first fails up to t / 2, and by how long before t
        # it does after that: each density is followed to its own start.
        half = [0, t / 2]
        early = area(
            lambda x: (first.density(x) * after(x, t - x)).T,
            np.clip([*half, first.offset, *(t - s for s in begins)], *half),
            ends=True,
        )
        late = area(
            lambda s: (first.density(t - s) * after(t - s, s)).T,
            np.clip([*half, t - first.offset, *begins], *half),
            ends=True,
        )
        # The first may fail then, and nothing take over.
        ends = first.density(t) * after(t, 0.0)[1]
        alone = [first.lasts(t), 0, ends]
        return first.at_once * after(0.0, t) + early + late + alone

    t = drawn_times(rng, first.mean + spare.mean, 5, 1e-6)
    works, fails, density = np.array([chances(x) for x in t]).T
    mean = math.inf
    if not first.never and not spare.never:
        marks = pieces(first)
        if ageing:
            marks += [spare.offset / ageing] * (spare.offset > 0)
        more = area(
            lambda x: first.density(x) * spare.ahead(ageing * x),
            [x for x in marks if x <= pieces(first)[-1]],
        )
        more += first.at_once * spare.ahead(0.0)
        mean = (1 - first.at_once) * first.mean + ready * float(more)
    yield from compared("StandbyModel", model, t, works, fails, density, mean)
    if not ageing and ready == 1:
        # Or a part that wears through the one and then the other.
        stages = [(2.0, first.model()), (1.0, spare.model())]
        yield from compared(
            "DegradingNode",
            DegradingNode(stages),
            t,
            works,
            fails,
            density,
            mean,
        )


def onward(values) -> np.ndarray:
    """The integral from each of the points of ``shares`` to the end of the
    last cell, of what ``values`` give each point."""
    whole = values.sum(axis=1)
    later = np.append(np.cumsum(whole[:0:-1])[::-1], 0.0)
    # Within a cell, that of Legendre's polynomials through its points.
    p = np.polynomial.legendre.legvander(NODES, len(NODES))
    rest = np.c_[np.ones(len(p)), p[:, :-2]] - p[:, 1:]
    return later[:, None] + values @ (rest @ p[:, :-1].T / 2).T


def both_ends(each=1.0) -> tuple:
    """Points of ``(0, 1)``, what is left to 1 from each and what each
    stands for: those of ``shares`` from either end to the middle."""
    near, weight = shares(each)
    far = 1 - near / 2
    x = np.concatenate((near / 2, far[::-1, ::-1]))
    rest = np.concatenate((far, near[::-1, ::-1] / 2))
    return x, rest, np.concatenate((weight, weight[::-1, ::-1])) / 2


@drawn("the units' lives integrated over, by when each is called on")
def three_in_turn(rng):
    """Three units of any kinds of life, one of them running and two spares,
    cold or warm, whose switches may fail."""
    lives = [a_life(rng, mean, plain=True) for mean in lengths(rng, 3)]
    first, second, third = lives
    ageing = float(rng.choice([0.0, rng.uniform(0.01, 0.99)]))
    once, twice = sometimes(rng), sometimes(rng)
    model = StandbyModel(
        [life.model() for life in lives],
        switching_probability=[once, twice],
        dormancy_factor=ageing,
    )
    pieces_of = functools.cache(both_ends)

    def after(called, left):
        """The chance that the third unit lasts, called on at a time with
        some ``left``, and that it does not."""
        age = ageing * called + left
        return twice * np.array(
            [third.lasts(age), third.fails(age) + 1 / twice - 1]
        )

    def chances(t, each=1.0):
        """The chance of lasting to ``t``, and of not: worked out on
        smaller pieces until the two make up one."""
        x, rest, weight = (values.ravel() for values in pieces_of(each))
        # The first fails at u. The second has died waiting, or it runs and
        # fails a share x of what is left later, or lasts.
        u, left = t * x, t * rest
        aged = ageing * u
        ran = left * x[:, None]
        then = weight[:, None] * left * second.density(aged + ran)
        out = second.fails(aged) * after(u, left)
        out += once * (then * after(u + ran, left * rest[:, None])).sum(1)
        out[0] += once * second.lasts(aged + left)
        out[1] += (1 - once) * second.lasts(aged)
        out = (out * t * weight * first.density(u)).sum(1)
        if abs(out.sum() + first.lasts(t) - 1) > 1e-6:
            assert each > 0.05
            return chances(t, each / 2)
        return out + [first.lasts(t), 0]

    t = drawn_times(rng, sum(life.mean for life in lives), 4, 1e-6)
    works, fails = np.array([chances(x) for x in t]).T
    yield Answer("StandbyModel.sf", lambda: model.sf(t), works)
    yield Answer("StandbyModel.ff", lambda: model.ff(t), fails)


@drawn("the units' lives integrated over, by which fail first")
def two_running(rng):
    """Four units of any kinds of life, two of them running and two cold
    spares, alike or not, whose switches may fail."""
    lives = [a_life(rng, mean, plain=True) for mean in lengths(rng, 4)]
    a, b, c, d = lives
    if rng.random() < 0.3:
        d = c
    once, twice = sometimes(rng), sometimes(rng)
    model = StandbyModel(
        [life.model() for life in (a, b, c, d)],
        k=2,
        switching_probability=[once, twice],
    )

    pieces_of = functools.cache(both_ends)

    def chances(t, each=1.0):
        """The chance of lasting to ``t``, and of not: worked out on
        smaller pieces until the two make up one."""
        x, rest, weight = pieces_of(each)
        # One of the first two fails at t x, and c takes over for as long
        # as it lasts; where the other lasts to t, d takes over from c.
        left = t * rest
        until = left.reshape(-1, 1)
        then = until * weight.ravel() * c.density(until * x.ravel())
        until = until * rest.ravel()
        lasts = c.lasts(left) + twice * (then * d.lasts(until)).sum(
            axis=1
        ).reshape(left.shape)
        lost = (then * (1 - twice + twice * d.fails(until))).sum(axis=1)
        lost = lost.reshape(left.shape)
        works, fails = a.lasts(t) * b.lasts(t), 0.0
        for one, other in (a, b), (b, a):
            fail, after = (t * weight * y.density(t * x) for y in (one, other))
            works += once * other.lasts(t) * (fail * lasts).sum()
            fails += once * other.lasts(t) * (fail * lost).sum()
            # Where the other fails too, d takes its place, if c still runs.
            works += once * np.sum(
                fail * c.lasts(left) * onward(after * twice * d.lasts(left))
            )
            fails += once * np.sum(
                fail * c.fails(left) * onward(after)
                + fail
                * c.lasts(left)
                * onward(after * (1 - twice + twice * d.fails(left)))
            )
            fails += (1 - once) * (
                fail * (other.lasts(t) + onward(after))
            ).sum()
        if abs(works + fails - 1) > 1e-6:
            assert each > 0.2
            return chances(t, each / 2)
        return works, fails

    t = drawn_times(rng, sum(life.mean for life in lives) / 2, 4, 1e-6)
    works, fails = np.array([chances(x) for x in t]).T
    yield Answer("StandbyModel.sf", lambda: model.sf(t), works)
    yield Answer("StandbyModel.ff", lambda: model.ff(t), fails)


@drawn("closed forms: powers, and sums of gamma lives, which are gamma")
def alike_copies(rng):
    """A part repeated as one node: in series, in parallel, and as spares
    of itself."""
    life, copies = a_life(rng), int(rng.integers(2, 6))
    t = drawn_times(rng, life.mean, 4)

    def some(p, q):
        """The chance of at least one of ``copies`` things of chance ``p``."""
        none = np.where(p < 0.5, np.log1p(-np.minimum(p, 0.5)), np.log(q))
        return -np.expm1(copies * none)

    with np.errstate(divide="ignore"):
        lasts, fails = life.lasts, life.fails
        for kind, works, failed in (
            (
                "series",
                lambda x: lasts(x) ** copies,
                some(fails(t), lasts(t)),
            ),
            (
                "parallel",
                lambda x: some(lasts(x), fails(x)),
                fails(t) ** copies,
            ),
        ):
            mean = math.inf
            if not life.never:
                mean = area(works, pieces(life))
            model = RepeatedNode(life.model(), copies, kind)
            yield from (
                Answer(
                    "RepeatedNode.sf", functools.partial(model.sf, t), works(t)
                ),
                Answer(
                    "RepeatedNode.ff", functools.partial(model.ff, t), failed
                ),
                Answer("RepeatedNode.mean", model.mean, mean),
            )
    shape, mean = math.exp(rng.uniform(math.log(0.2), math.log(9))), life.mean
    one = Life("gamma", (shape, shape / mean))
    switches = [sometimes(rng) for _ in range(copies - 1)]
    t = drawn_times(rng, copies * mean, 5, 1e-2)
    works, fails, density, mean = 0.0, 0.0, 0.0, 0.0
    left = 1.0
    for n, works_next in enumerate([*switches, 0.0], 1):
        # The switch after the n-th life fails, or no spare is left.
        ends = left * (1 - works_next)
        left *= works_next
        whole = Life("gamma", (n * shape, shape / one.mean))
        works = works + ends * whole.lasts(t)
        fails = fails + ends * whole.fails(t)
        density = density + ends * whole.density(t)
        mean += ends * whole.mean
    for name, model in {
        "RepeatedStandbyNode": RepeatedStandbyNode(
            one.model(), copies, switching_probability=switches
        ),
        "StandbyModel": StandbyModel(
            [one.model()] * copies, switching_probability=switches
        ),
    }.items():
        yield Answer(name + ".sf", functools.partial(model.sf, t), works)
        yield Answer(name + ".ff", functools.partial(model.ff, t), fails)
        yield Answer(name + ".df", functools.partial(model.df, t), density)
        yield Answer(name + ".mean", model.mean, mean)


def stages_of_life(rng, mean, most=3) -> Stages:
    """A life of exponential stages: steady, wearing out, or with early
    failures; now and then some dead on arrival, or that never fail."""
    kind = rng.choice(["steady", "wears", "early"])
    if kind == "wears" and most > 1:
        count = int(rng.integers(2, most + 1))
        return Stages(((1.0, count, count / mean),), **some_shares(rng))
    if kind == "early":
        share, short = rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)
        long = (1 - share * short) / (1 - share)
        return Stages(
            (
                (float(share), 1, 1 / (short * mean)),
                (float(1 - share), 1, 1 / (long * mean)),
            )
        )
    return Stages(((1.0, 1, 1 / mean),), **some_shares(rng))


def taking_over(lives, kinds, needed, switches, starts, ageing):
    """The chain of the ``needed`` units running and the others waiting,
    and its moves: None once too few are left. Unit ``i`` is of the kind
    ``kinds[i]``, the index of its life, and units of one kind are not told
    apart."""

    def called(running, waiting):
        """``(chance, state)`` once the spares ``waiting`` are called on,
        in order, until enough are ``running``."""
        if len(running) == needed:
            yield 1.0, (tuple(sorted(running, key=repr)), waiting)
        elif not waiting:
            yield 1.0, None
        else:
            (unit, stage), *rest = waiting
            works, begins = switches[unit - needed], starts[unit - needed]
            yield 1 - works, None
            for chance, after in called(running, tuple(rest)):
                yield works * (1 - begins) * chance, after
            for chance, after in called(
                (*running, (unit, stage)), tuple(rest)
            ):
                yield works * begins * chance, after

    def moves(state):
        running, waiting = state or ((), ())
        for i, (unit, stage) in enumerate(running):
            others, (route, left) = running[:i] + running[i + 1 :], stage
            rate = lives[unit].rate(stage)
            if left > 1:
                after = tuple(
                    sorted((*others, (unit, (route, left - 1))), key=repr)
                )
                yield rate, (after, waiting), {}
                continue
            for chance, after in called(others, waiting):
                yield rate * chance, after, {}
        for i, (unit, stage) in enumerate(waiting):
            # One that dies as it waits is passed over.
            route, left = stage
            still = ((unit, (route, left - 1)),) if left > 1 else ()
            yield (
                ageing * lives[unit].rate(stage),
                (running, waiting[:i] + still + waiting[i + 1 :]),
                {},
            )

    start: dict = {}
    for drawn_ in itertools.product(*(begun(lives[i]) for i in kinds)):
        units = tuple(
            (i, stage) for i, (_, stage) in zip(kinds, drawn_) if stage
        )
        chance = math.prod(share for share, _ in drawn_)
        state = (units[:needed], units[needed:])
        state = state if len(units) >= needed else None
        start[state] = start.get(state, 0.0) + chance
    return Chain(start, moves), moves


@drawn("every state followed (chain.Chain), its rules from the docstring")
def spares(rng):
    """Two to four units, some of them spares: cold, warm or hot, whose
    switches may fail and which may not start."""
    count = int(rng.integers(2, 5))
    needed = int(rng.integers(1, count))
    ageing = float(rng.choice([0.0, 0.0, rng.uniform(0.01, 0.99), 1.0]))
    most = 1 if count == 4 and rng.random() < 0.5 else 3
    lives = [stages_of_life(rng, mean, most) for mean in lengths(rng, count)]
    if rng.random() < 0.5:
        lives = [lives[0]] * count
    # (Whether one dead on arrival is switched in is only the same as whether
    # it is passed over where every switch works.)
    sure = any(life.at_once for life in lives)
    switches, starts = (
        [1.0 if sure else sometimes(rng) for _ in range(count - needed)]
        for _ in range(2)
    )
    model = StandbyModel(
        [life.model() for life in lives],
        k=needed,
        switching_probability=switches,
        dormancy_factor=ageing,
        start_probability=starts,
    )

    chain, moves = taking_over(
        lives, range(count), needed, switches, starts, ageing
    )
    steps = steps_for(rng)
    at = chain.follow(steps, step=1e-3)
    yield from compared(
        "StandbyModel",
        model,
        steps * 1e-3,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ending(at, moves),
        (
            math.inf
            if sum(life.never > 0 for life in lives) >= needed
            else ended(chain)
        ),
    )


@drawn("every state followed (chain.Chain), its rules from the docstring")
def spares_that_differ(rng):
    """Two to four units running and two or three spares, no two of them of
    one kind: cold, warm or hot, whose switches may fail and which may not
    start."""
    needed, count = int(rng.integers(2, 5)), int(rng.integers(2, 4))
    ageing = float(rng.choice([0.0, rng.uniform(0.01, 0.99), 1.0]))
    # (Few of more than one stage, so that the states stay few.)
    lives = [
        stages_of_life(rng, mean, 3 if i in (0, needed) else 1)
        for i, mean in enumerate(lengths(rng, needed + count))
    ]
    sure = any(life.at_once for life in lives)
    switches, starts = (
        [1.0 if sure else sometimes(rng) for _ in range(count)]
        for _ in range(2)
    )
    model = StandbyModel(
        [life.model() for life in lives],
        k=needed,
        switching_probability=switches,
        dormancy_factor=ageing,
        start_probability=starts,
    )
    chain, moves = taking_over(
        lives, range(len(lives)), needed, switches, starts, ageing
    )
    steps = steps_for(rng)
    at = chain.follow(steps, step=1e-3)
    ever = sum(life.never > 0 for life in lives) >= needed
    yield from compared(
        "StandbyModel",
        model,
        steps * 1e-3,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ending(at, moves),
        math.inf if ever else ended(chain),
    )


def onwards(units, since, to):
    """Of ``units`` that all run at the time ``since`` (each its life and how
    old it is at 0), the chances that they do and still do at the time
    ``to``, that they do and one is lost by then, and that one's density
    then."""
    still, gone, falls = 1.0, 0.0, 0.0
    for life, age in units:
        lasts, lost = life.lasts(age + since), life.fails(age + since)
        then = life.lasts(age + to)
        fell = np.where(lost < 0.5, life.fails(age + to) - lost, lasts - then)
        gone = gone * lasts + still * fell
        falls = falls * then + still * life.density(age + to)
        still = still * then
    return still, gone, falls


def between(low, marks, high, each):
    """Points from each of ``low`` to ``high`` that close in on both and on
    the ``marks`` between them (the logistic of a hyperbolic sine): from
    which of ``low`` each is, where it is and what it stands for."""
    s = np.arange(-3.0, 3.0 + each / 2, each)
    x = special.expit(np.pi * np.sinh(s))
    weight = each * np.pi * np.cosh(s) * x * special.expit(-np.pi * np.sinh(s))
    ends = [np.broadcast_to(mark, low.shape) for mark in (low, *marks, high)]
    ends = np.sort(np.clip(np.stack(ends, axis=1), low[:, None], high), axis=1)
    which, piece = np.nonzero(np.diff(ends, axis=1) > 0.0)
    first, last = ends[which, piece, None], ends[which, piece + 1, None]
    at = np.minimum(first + (last - first) * x, last)
    return (
        np.repeat(which, len(x)),
        at.ravel(),
        ((last - first) * weight).ravel(),
    )


def sudden(life) -> List[float]:
    """The ages between which a life does nothing sudden."""
    ages = life.offset + life.mean * np.geomspace(1e-9, 1e4, 4000)
    gone = np.maximum.accumulate(life.fails(ages))
    return [life.offset, *np.interp([1e-4, 0.05, 0.95], gone, ages)]


def with_two_spares(lives, ageing, switches, starts, t, each) -> np.ndarray:
    """The chance that units and two spares, the last two of the ``lives``,
    last to ``t``, that of not, and the density then: integrated over when
    the first unit fails, and the second, by points ``each`` apart."""
    *first, a, b = lives
    after = max(1 - ageing, 1e-300)

    def called(which, at):
        """The chances that a spare, called on at a time, leaves it to the
        next, and that its switch fails; and of coming to run (each but the
        last with its chance of having lasted till then)."""
        works, begins = switches[which], starts[which]
        lasts, gone = (a, b)[which].lasts, (a, b)[which].fails
        passed = gone(ageing * at) + lasts(ageing * at) * works * (1 - begins)
        return passed, lasts(ageing * at) * (1 - works), works * begins

    marks = [x for life in first for x in sudden(life)]
    marks += [x / ageing for y in (a, b) for x in sudden(y) if ageing]
    # When b is to be called on to be of such an age at t.
    late = [(t - x) / after for x in sudden(b)]
    whole = [*marks, *late, *((t - x) / after for x in sudden(a))]
    _, u, weight = between(np.zeros(1), whole, t, each)
    now = [(life, 0.0) for life in first]
    lasts, _, falls = onwards(now, 0.0, t)
    (pass_a, fail_a, run_a), (pass_b, fail_b, run_b) = (
        called(which, t) for which in (0, 1)
    )
    unmet = fail_b + pass_b
    out = np.array([lasts, 0.0, falls * (fail_a + pass_a * unmet)])
    for one in range(len(first)):
        # One of the first fails at u: neither spare comes; b does, a having
        # been passed over; or a does.
        left = [unit for i, unit in enumerate(now) if i != one]
        dense = weight * first[one].density(u)
        up = math.prod(life.lasts(u) for life, _ in left)
        (passed, fails, _), (passed_b, fails_b, _) = (
            called(which, u) for which in (0, 1)
        )
        none = fails + passed * (fails_b + passed_b)
        out[1] += (dense * up * none).sum()
        behind = (ageing - 1) * u
        last = onwards([*left, (b, behind)], u, t)
        out += [(dense * passed * run_b * value).sum() for value in last]
        units = [*left, (a, behind)]
        lasts, _, falls = onwards(units, u, t)
        out[0] += (dense * run_a * lasts).sum()
        out[2] += (dense * run_a * falls).sum() * unmet
        # Another, or a itself, fails at v, and b comes or not.
        own = [x - behind for x in sudden(a)]
        which, v, to = between(u, [*marks, *late, *own], t, each)
        to = to * dense[which] * run_a
        passed, fails, _ = called(1, v)
        units = [*left, (a, behind[which])]
        for i, (life, age) in enumerate(units):
            some = to * life.density(age + v)
            rest = [unit for j, unit in enumerate(units) if j != i]
            up = math.prod(x.lasts(y + v) for x, y in rest)
            out[1] += (some * up * (passed + fails)).sum()
            last = onwards([*rest, (b, (ageing - 1) * v)], v, t)
            out += [(some * run_b * value).sum() for value in last]
    return out


@drawn("the units' lives integrated over when the first two of them fail")
def two_spares_that_differ(rng):
    """Two or three units running, of any kinds of life and half of them
    with an offset before which none fails, and two spares that differ: cold,
    warm or hot, whose switches may fail and which may not start."""
    lives = []
    for mean in lengths(rng, int(rng.integers(4, 6))):
        life = a_life(rng, mean, plain=True)
        # (Not one of which some fail sooner than a float tells from now.)
        while life.kind == "mixture" or life.fails(1e-14 * mean) > 1e-6:
            life = a_life(rng, mean, plain=True)
        # (Not so late that what is left spreads less than the range does.)
        fifth = life.fails(life.mean / 5) > 1e-6
        if rng.random() < 0.5 and fifth:
            life = replace(life, offset=mean * float(rng.uniform(0.01, 1)))
        lives.append(life)
    ageing = float(rng.choice([0.0, rng.uniform(0.01, 0.99), 1.0]))
    switches, starts = ([sometimes(rng), sometimes(rng)] for _ in range(2))
    model = StandbyModel(
        [life.model() for life in lives],
        k=len(lives) - 2,
        switching_probability=switches,
        dormancy_factor=ageing,
        start_probability=starts,
    )

    def chances(t):
        """Worked out at finer points until lasting and not make up one."""
        for each in (0.2, 0.1, 0.05):
            found = with_two_spares(lives, ageing, switches, starts, t, each)
            if abs(found[0] + found[1] - 1) < 1e-6:
                return found
        raise ArithmeticError("The right answer's integral did not settle.")

    first = min(life.mean for life in lives)
    t = first * 10 ** rng.uniform(-1, 1.5, 4)
    works, fails, density = np.array([chances(x) for x in t]).T
    yield Answer("StandbyModel.sf", lambda: model.sf(t), works)
    yield Answer("StandbyModel.ff", lambda: model.ff(t), fails)
    yield Answer("StandbyModel.df", lambda: model.df(t), density)


def enough_left(lasts, fails, needed: int) -> np.ndarray:
    """The chances that so many are ``needed`` and left, of units that each
    last, or fail, with chances of their own (a row a unit), and that not; and
    of each unit, that so many are left without it, but not one more."""

    def left(units):
        # By how many are left (a row each).
        out = np.ones((1, lasts.shape[1]))
        for i in units:
            nil = np.zeros((1, lasts.shape[1]))
            out = np.vstack([out, nil]) * fails[i] + (
                np.vstack([nil, out]) * lasts[i]
            )
        return out

    every = range(len(lasts))
    whole = left(every)
    return np.array(
        [whole[needed:].sum(axis=0), whole[:needed].sum(axis=0)]
        + [left([j for j in every if j != i])[needed - 1] for i in every]
    )


@drawn("the chance that enough are left, each unit lasting by itself")
def units_that_fail_apart(rng):
    """Three to six units, two or three of them needed, of any kinds of life
    each: spares that run all along but may not start (one that does not is as
    good as dead on arrival), or units that a load does nothing to. Half of
    the spares and of what they stand by for have an offset before which none
    fails, and now and then some are dead on arrival or never fail."""
    needed, more = int(rng.integers(2, 4)), int(rng.integers(1, 4))
    loaded = rng.random() < 0.3
    lives = []
    for mean in lengths(rng, needed + more):
        life = a_life(rng, mean, plain=True)
        # (Not one of which some fail sooner than a float tells from now.)
        while life.kind == "mixture" or life.fails(1e-14 * mean) > 1e-6:
            life = a_life(rng, mean, plain=True)
        # (Not so late that what is left spreads less than the range does.)
        fifth = life.fails(life.mean / 5) > 1e-6
        if not loaded:
            offset = mean * float(rng.uniform(0.01, 1))
            late = rng.random() < 0.5 and fifth
            life = replace(
                life, offset=offset if late else 0.0, **some_shares(rng)
            )
        lives.append(life)
    if loaded:
        said = "LoadSharingModel"
        model = LoadSharingModel(
            [under_load(life, 0.0) for life in lives], load=2.0, k=needed
        )
    else:
        said, starts = "StandbyModel", [sometimes(rng) for _ in range(more)]
        model = StandbyModel(
            [life.model() for life in lives],
            k=needed,
            dormancy_factor=1.0,
            start_probability=starts,
        )
        for i, chance in enumerate(starts, needed):
            never = lives[i].never * chance
            later = chance * (1 - lives[i].at_once) - never
            lives[i] = replace(
                lives[i], at_once=1 - never - later, never=never
            )

    def at(t):
        lasts, fails = (
            np.array([getattr(life, which)(t) for life in lives])
            for which in ("lasts", "fails")
        )
        return enough_left(lasts, fails, needed)

    # Some of the times soon after one of them may start to fail.
    first = min(life.mean for life in lives)
    starts = [life.offset for life in lives if life.offset] or [first]
    t = np.append(
        first * 10 ** rng.uniform(-2, 1.5, 4),
        rng.choice(starts, 2) * (1 + 10 ** rng.uniform(-3, 0, 2)),
    )
    works, fails, *without = at(t)
    density = sum(life.density(t) * rest for life, rest in zip(lives, without))
    ever = sum(life.never > 0 for life in lives) >= needed
    mean = math.inf if ever else area(lambda u: at(u)[0], pieces(*lives))
    yield from compared(said, model, t, works, fails, density, mean)


@drawn("every state followed (chain.Chain), its rules from the docstring")
def many_spares_alike(rng):
    """Two to four units running, of any kinds, and two to five spares all
    alike: cold, warm or hot, with one chance that a switch works and one
    that a spare starts."""
    needed, count = int(rng.integers(2, 5)), int(rng.integers(2, 6))
    ageing = float(rng.choice([0.0, rng.uniform(0.01, 0.99), 0.5, 1.0]))
    # (Few stages where many run, so that the states stay few.)
    lives = [stages_of_life(rng, m, 1) for m in lengths(rng, needed)]
    if needed == 2:
        lives[0] = stages_of_life(rng, 1.0, 3)
    lives.append(stages_of_life(rng, 1.0, 5 - needed))
    sure = any(life.at_once for life in lives)
    works, begins = (1.0 if sure else sometimes(rng) for _ in range(2))
    model = StandbyModel(
        [life.model() for life in lives[:needed]]
        + [lives[needed].model()] * count,
        k=needed,
        switching_probability=works,
        dormancy_factor=ageing,
        start_probability=begins,
    )
    kinds = [*range(needed), *[needed] * count]
    chain, moves = taking_over(lives, kinds, needed, [works], [begins], ageing)
    steps = steps_for(rng)
    at = chain.follow(steps, step=1e-3)
    ever = sum(lives[i].never > 0 for i in kinds) >= needed
    yield from compared(
        "StandbyModel",
        model,
        steps * 1e-3,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ending(at, moves),
        math.inf if ever else ended(chain),
    )


@drawn("every state followed (chain.Chain), its rules from the docstring")
def many_spares_that_differ(rng):
    """Two or three units running and three to six spares, each unit's life
    its own: cold, warm or hot, whose switches may fail and which may not
    start."""
    needed = int(rng.integers(2, 4))
    count = 2 * needed + int(rng.integers(1, 5 - needed))
    ageing = float(rng.choice([0.0, rng.uniform(0.01, 0.99), 1.0]))
    # (Few stages where the spares' are followed too.)
    most = [1] * count
    for i in rng.choice(count, 3 if ageing and count > 5 else 5, False):
        most[i] = 2 if ageing else 3
    lives = [
        stages_of_life(rng, mean, stages)
        for mean, stages in zip(lengths(rng, count), most)
    ]
    sure = any(life.at_once for life in lives)
    switches, starts = (
        [1.0 if sure else sometimes(rng) for _ in range(count - needed)]
        for _ in range(2)
    )
    model = StandbyModel(
        [life.model() for life in lives],
        k=needed,
        switching_probability=switches,
        dormancy_factor=ageing,
        start_probability=starts,
    )
    chain, moves = taking_over(
        lives, range(count), needed, switches, starts, ageing
    )
    steps = steps_for(rng)
    at = chain.follow(steps, step=1e-3)
    ever = sum(life.never > 0 for life in lives) >= needed
    yield from compared(
        "StandbyModel",
        model,
        steps * 1e-3,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ending(at, moves),
        math.inf if ever else ended(chain),
    )


@drawn("the chance that enough are left, each unit lasting by itself")
def many_units_that_fail_apart(rng):
    """Two or three units running, and three to eight spares that run all along
    but may not start (one that does not is as good as dead on arrival): each
    unit of any kind of life that is not all but fixed, now and then with some
    dead on arrival or that never fail."""
    needed = int(rng.integers(2, 4))
    more = int(rng.integers(needed + 1, 9 if needed == 2 else 7))
    lives = []
    for mean in lengths(rng, needed + more):
        life = a_life(rng, mean, plain=True)
        # (Not one of which some fail sooner than a float tells from now.)
        while (
            life.kind == "mixture"
            or life.fails(1e-14 * mean) > 1e-6
            or life.fails(life.mean / 2) < 0.1
        ):
            life = a_life(rng, mean, plain=True)
        lives.append(replace(life, offset=0.0, **some_shares(rng)))
    starts = [sometimes(rng) for _ in range(more)]
    model = StandbyModel(
        [life.model() for life in lives],
        k=needed,
        dormancy_factor=1.0,
        start_probability=starts,
    )
    for i, chance in enumerate(starts, needed):
        never = lives[i].never * chance
        later = chance * (1 - lives[i].at_once) - never
        lives[i] = replace(lives[i], at_once=1 - never - later, never=never)

    def at(t):
        lasts, fails = (
            np.array([getattr(life, which)(t) for life in lives])
            for which in ("lasts", "fails")
        )
        return enough_left(lasts, fails, needed)

    t = min(life.mean for life in lives) * 10 ** rng.uniform(-2, 2, 6)
    works, fails, *without = at(t)
    density = sum(life.density(t) * rest for life, rest in zip(lives, without))
    ever = sum(life.never > 0 for life in lives) >= needed
    mean = math.inf if ever else area(lambda u: at(u)[0], pieces(*lives))
    yield from compared("StandbyModel", model, t, works, fails, density, mean)


def begun(life: Stages):
    """``(chance, stage)`` for a new unit of a ``life``: None for one dead on
    arrival."""
    if life.at_once:
        yield life.at_once, None
    for share, stage in life.begins():
        yield (1 - life.at_once) * share, stage


@drawn("every state followed (chain.Chain), its rules from the docstring")
def wearing_down(rng):
    """A part that wears through two to four stages, each of a capacity of
    its own, alone and with another alike beside it."""
    count = int(rng.integers(2, 5))
    stages = [stages_of_life(rng, mean) for mean in lengths(rng, count)]
    carries = np.sort(rng.choice(np.arange(1, 9), len(stages), False))[::-1]
    model = DegradingNode(
        [(10.0 * c, stage.model()) for c, stage in zip(carries, stages)]
    )

    def begins(n):
        """``(chance, state)`` as the stage ``n`` begins."""
        if n == len(stages):
            yield 1.0, None
            return
        for share, left in begun(stages[n]):
            if left:
                yield share, (n, left)
                continue
            for chance, state in begins(n + 1):
                yield share * chance, state

    def moves(state):
        if state is None:
            return
        n, (route, left) = state
        rate = stages[n].rate((route, left))
        after = [(1.0, (n, (route, left - 1)))] if left > 1 else begins(n + 1)
        for share, then in after:
            yield rate * share, then, {}

    start: dict = {}
    for share, state in begins(0):
        start[state] = start.get(state, 0.0) + share
    chain = Chain(start, moves)
    steps = steps_for(rng, 5)
    t = steps * 1e-3
    at = chain.follow(steps, step=1e-3)
    works = at.probability(lambda state: state is not None)
    fails = at.probability(lambda state: state is None)
    in_each = [
        at.probability(lambda state: state is not None and state[0] == n)
        for n in range(len(stages))
    ]
    yield from compared(
        "DegradingNode",
        model,
        t,
        works,
        fails,
        ending(at, moves),
        math.inf if any(each.never for each in stages) else ended(chain),
    )
    yield Answer(
        "DegradingNode.stage_probabilities",
        lambda: model.stage_probabilities(t),
        in_each,
    )
    means = np.array([(1 - each.at_once) * each.mean for each in stages])
    never = np.array([each.never for each in stages])
    if never.any():
        # In the end, each is in the stage that it never leaves.
        means = never * np.cumprod(np.r_[1.0, 1 - never[:-1]])
    yield Answer(
        "DegradingNode.stage_fractions",
        model.stage_fractions,
        means / means.sum(),
    )
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": model, "b": model},
    )
    one = dict(zip(10.0 * carries, in_each)) | {0.0: fails}
    demand = 10.0 * int(rng.integers(1, 2 * carries[0] + 1))
    yield Answer(
        SAID + "capacity_distribution meets DegradingNode",
        lambda: pair.capacity_distribution(t).meets(demand),
        sum(one[a] * one[b] for a in one for b in one if a + b >= demand),
    )


@drawn("each draw's reliability by itself, and integrated over the numbers")
def uncertain_numbers(rng):
    """A diagram with a part whose life may be any of three, and one whose
    scale is known only so well."""
    system, rbd = a_system(rng, fewest=2, most=5)
    t = yield from any_of_lives(SAID, rbd, system, rng)

    # A number of a normal log about its value.
    named = [
        (n, life.names[0]) for n, life in system.lives.items() if life.names
    ]
    if not named:
        return
    part, name = named[0]
    life, x = system.lives[part], float(t[-1])
    value, about = life.number(name), float(rng.uniform(0.01, 0.2))
    if name == "mu":
        value, known = 0.0, surv.Normal.from_params([value, about])
    else:
        known = surv.LogNormal.from_params([math.log(value), about])

    def moved(z):
        """The system's reliability, the number ``z`` of its spreads off."""
        by = about * z
        now = life.number(name) + by if name == "mu" else value * np.exp(by)
        return System(
            system.diagram, {**system.lives, part: life.moved(name, now)}
        ).works(x)

    z, heights = np.polynomial.hermite_e.hermegauss(60)
    whole = math.fsum(
        h * float(moved(v)) for v, h in zip(z, heights / heights.sum())
    )
    found = functools.cache(
        lambda: rbd.sf_uncertainty(
            x, {part: {name: known}}, n_draws=4_000, seed=0
        )
    )
    yield Answer(
        SAID + "sf_uncertainty mean",
        lambda: found().mean,
        whole,
        standard_error=lambda given: found().std / math.sqrt(4_000),
    )

    # The share of them within the interval, by the numbers at its ends. (An
    # end that is the right one but for rounding has the right share: it
    # cannot be read back where the number moves the reliability by no more
    # than that, as where the part has all but surely failed.)
    def held(number, share):
        ends = [float(moved(v)) for v in (-6.0, 6.0)]
        rising = ends[1] > ends[0]
        z = NormalDist().inv_cdf(share if rising else 1 - share)
        if math.isclose(number, float(moved(z)), rel_tol=1e-12):
            return share
        low, high = -6.0, 6.0
        for _ in range(50):
            middle = (low + high) / 2
            if (float(moved(middle)) < number) == rising:
                low = middle
            else:
                high = middle
        below = 0.5 * math.erfc(-low / math.sqrt(2))
        return below if rising else 1 - below

    if abs(float(moved(1.0)) / float(moved(-1.0)) - 1) > 1e-6:
        yield Answer(
            SAID + "sf_uncertainty interval",
            lambda: list(map(held, found().interval(0.9), (0.05, 0.95))),
            [0.05, 0.95],
            standard_error=math.sqrt(0.05 * 0.95 / 4_000),
        )


def any_of_lives(said, asked, system, rng):
    """What ``asked`` makes of a part whose life may be any of three."""
    part = system.parts[0]
    lives = [a_life(rng, system.lives[part].mean) for _ in range(3)]
    t = times_for(rng, system)
    t = t[system.works(t) > 1e-12]
    some = {part: [life.model() for life in lives]}
    draws = functools.cache(
        lambda: asked.sf_uncertainty(t, some, n_draws=30, seed=0)
    )
    yield Answer(
        said + "sf_uncertainty nominal",
        lambda: draws().nominal,
        system.works(t),
    )
    each = [
        System(system.diagram, {**system.lives, part: life}) for life in lives
    ]

    def by_life(drawn_, right):
        """What each of the lives' draws gave, those of the life that it
        is nearest to of all."""
        apart = np.abs(np.log(drawn_ / np.asarray(right)[:, None]))
        return drawn_[apart.argmin(1)]

    works = np.array([one.works(t) for one in each])
    apart = np.abs(np.diff(np.sort(works, 0), axis=0)).min(0).argmax()
    yield Answer(
        said + "sf_uncertainty samples",
        lambda: by_life(draws().samples[:, apart], works[:, apart]),
        works[:, apart],
    )
    means = np.array([one.mean for one in each])
    if np.isfinite(means).all():
        yield Answer(
            said + "mean_uncertainty samples",
            lambda: by_life(
                asked.mean_uncertainty(some, n_draws=30, seed=0).samples, means
            ),
            means,
        )
    share = float(drawn_shares(rng, system)[1])
    if all(one.fails(0.0) < share < 1 - one.never for one in each):
        ages = np.array([one.failed_by(share) for one in each])
        yield Answer(
            said + "time_to_reliability_uncertainty samples",
            lambda: by_life(
                asked.time_to_reliability_uncertainty(
                    1 - share, some, n_draws=30, seed=0
                ).samples,
                ages,
            ),
            ages,
        )
        yield Answer(
            said + "bx_life_uncertainty samples",
            lambda: by_life(
                asked.bx_life_uncertainty(
                    100 * share, some, n_draws=30, seed=0
                ).samples,
                ages,
            ),
            ages,
        )
    return t


@drawn(HOW)
def whose_uncertainty(rng):
    """How much of the reliability's variance comes from each part's
    numbers, each known only so well: its slopes squared."""
    system, rbd = a_system(rng, fewest=2, most=5)
    lives = {n: life for n, life in system.lives.items() if life.names}
    if not lives:
        return
    known, spreads = {}, {}
    for part, life in lives.items():
        for name in life.names[:2]:
            value = life.number(name)
            by = float(rng.uniform(0.001, 0.05)) * abs(value)
            spreads[part, name] = by
            known.setdefault(part, {})[name] = surv.Normal.from_params(
                [value, by]
            )
    t = times_for(rng, system, 4)
    critical = system.counted.birnbaum(*system.at(t))
    parts = {
        part: sum(
            (critical[part] * lives[part].slope(name, t) * spreads[part, name])
            ** 2
            for name in known[part]
        )
        for part in known
    }
    whole = sum(parts.values())
    # Not of next to nothing beside the chance itself.
    chance = np.minimum(*system.counted.chances(*system.at(t)))
    some = np.sqrt(whole) > 1e-9 * chance
    if some.any():
        found = functools.cache(
            lambda: rbd.uncertainty_importance(t[some], known)
        )
        yield Answer(
            SAID + "uncertainty_importance deviation",
            lambda: np.sqrt(found().variance),
            np.sqrt(whole[some]),
        )
        shares = np.array(
            [part[some] / whole[some] for part in parts.values()]
        )
        yield Answer(
            SAID + "uncertainty_importance first_order",
            rows(parts, lambda: found().first_order),
            shares,
            # One of less than a millionth, as a millionth.
            size=np.maximum(shares, 1e-6),
        )


@drawn(HOW)
def simulations(rng):
    """Lifetimes drawn, and what is estimated from them."""
    system, rbd = a_system(rng, fewest=2, most=5)
    size = 2_000
    lifetimes = functools.cache(lambda: rbd.random(size, seed=1))
    t = np.array([system.failed_by(s) for s in drawn_shares(rng, system)[1:]])
    fails = system.fails(t)
    yield Answer(
        SAID + "random",
        lambda: [np.mean(lifetimes() <= x) for x in t],
        fails,
        standard_error=np.sqrt(fails * (1 - fails) / size),
    )
    if all(life.kind != "mixture" for life in system.lives.values()):
        # Which takes a while to draw so many of.
        yield Answer(
            SAID + "random_block",
            lambda: np.mean(rbd.random_block(1, seed=5)[:, None] <= t, axis=0),
            fails,
            standard_error=np.sqrt(fails * (1 - fails) / 10_000),
        )
    if not system.never:
        yield simulated(
            SAID + "mean_time_to_failure_interval",
            lambda: rbd.mean_time_to_failure_interval(size, seed=2),
            system.mean,
        )
        other, other_rbd = a_system(rng, fewest=1, most=3, mean=system.mean)
        if not other.never:
            apart = system.mean - other.mean
            yield Answer(
                SAID + "compare",
                lambda: rbd.compare(other_rbd).estimate,
                apart,
                size=system.mean + other.mean,
            )
            yield simulated(
                SAID + "compare",
                lambda: rbd.compare(
                    other_rbd, size, seed=3, method="simulate"
                ),
                apart,
            )
    x = system.failed_by(float(ever(system, [10 ** rng.uniform(-5, -1)])[0]))
    yield simulated(
        SAID + "unreliability_interval",
        lambda: rbd.unreliability_interval(x, seed=4),
        float(system.fails(x)),
    )


@drawn("closed forms, and one's chance over the other's density")
def strength_over_stress(rng):
    """A strength against the largest of some stresses, of any kinds."""
    loads = int(rng.choice([1, 1, 10, 1000]))
    if rng.random() < 0.5:
        # Two normals, or two lognormals: their margin is one too.
        means, spreads = rng.uniform(100, 500, 2), rng.uniform(5, 80, 2)
        index = (means[0] - means[1]) / math.hypot(*spreads)
        works, fails = (
            0.5 * math.erfc(x / math.sqrt(2)) for x in (-index, index)
        )
        strength, stress = (
            surv.Normal.from_params([float(m), float(d)])
            for m, d in zip(means, spreads)
        )
        if rng.random() < 0.5:
            strength, stress = (
                surv.LogNormal.from_params([float(m) / 100, float(d) / 100])
                for m, d in zip(means, spreads)
            )
        loads = 1
    else:
        lives = a_life(rng, 100.0), a_life(rng, 100.0, plain=True)
        lives = lives[0].scaled(math.exp(rng.uniform(-0.5, 2))), lives[1]
        strength, stress = (life.model() for life in lives)

        def both(x):
            # The largest of the stresses is x, and the strength is above.
            largest = (
                loads * lives[1].density(x) * lives[1].fails(x) ** (loads - 1)
            )
            return np.array([lives[0].lasts(x), lives[0].fails(x)]).T * (
                largest[:, None]
            )

        works, fails = area(both, pieces(*lives))
        index = None
    asked = functools.cache(
        lambda: stress_strength(strength, stress, n_loads=loads)
    )
    said = "stress_strength "
    yield Answer(said + "reliability", lambda: asked().reliability, works)
    yield Answer(
        said + "failure_probability",
        lambda: asked().failure_probability,
        fails,
    )
    if index is not None:
        yield Answer(
            said + "reliability_index",
            lambda: asked().reliability_index,
            index,
            size=1 + abs(index),
        )
    again = functools.partial(stress_strength, strength, stress, loads)
    if index is not None:
        yield Answer(
            said + "failure_probability numerical",
            lambda: again(method="numerical").failure_probability,
            fails,
        )
        curve = functools.partial(
            stress_strength_over_time, lambda t: strength, stress, [0.0, 1.0]
        )
        yield Answer(
            "stress_strength_over_time",
            lambda: curve().reliability,
            [works, works],
        )
    if min(works, fails) > 1e-3:
        yield Answer(
            said + "reliability",
            or_nan(
                lambda: again(
                    method="simulate", mc_samples=2_000, seed=0
                ).reliability
            ),
            works,
            standard_error=math.sqrt(works * fails / 2_000),
        )


@drawn(HOW)
def tables(rng):
    """Every measure at once, and the chance of each way of working."""
    system, rbd = a_system(rng, fewest=2, most=4)
    parts, counted = system.parts, system.counted
    t = times_for(rng, system, 3)[1:2]
    p = system.at(t)[0]
    each = measures(SAID, rbd, system, t)
    yield from table(SAID, rbd, system.lives, parts, each, t)
    for name, sets in ("path", counted.paths), ("cut", counted.cuts):
        ask = getattr(rbd, f"minimal_{name}_sets")
        yield Answer(
            SAID + f"minimal_{name}_sets",
            lambda ask=ask, sets=sets: float(
                {*map(frozenset, ask())} == {*sets}
            ),
            1.0,
        )
    chances = {
        path: math.prod(p[part] for part in path) for path in counted.paths
    }
    yield Answer(
        SAID + "path_set_probabilities",
        lambda: np.sort(rbd.path_set_probabilities(p), axis=0),
        np.sort([*chances.values()], axis=0),
    )


@drawn("every state of the parts counted, and followed as they change")
def states_given(rng):
    """What it makes of its parts' states: which of them work, how likely
    each is to, what each carries, and when each went down and came back."""
    diagram = a_diagram(rng, int(rng.integers(1, 7)))
    parts, counted = diagram.parts, Counted(diagram.parts, diagram.works)
    carries = {part: 10.0 * int(rng.integers(1, 6)) for part in parts}
    even = surv.FixedEventProbability.from_params(0.5)
    rbd = built(diagram, dict.fromkeys(parts, even), capacity=carries)
    p = {part: rng.uniform(0, 1, 3) for part in parts}
    q = {part: 1 - p[part] for part in parts}
    # A junction always works.
    sure = dict.fromkeys(diagram.votes, np.ones(3))
    joined = dict.fromkeys(diagram.votes, True)
    for way in "pc":
        yield Answer(
            SAID + "is_system_working",
            lambda way=way: [
                float(
                    rbd.is_system_working(
                        {**joined, **dict(zip(parts, up))}, way
                    )
                )
                for up in counted.up
            ],
            counted.works.astype(float),
        )
        yield Answer(
            SAID + "system_probability",
            functools.partial(rbd.system_probability, {**p, **sure}, way),
            counted.chances(p, q)[0],
        )
    up, *down = (str(part) for part in rng.permutation(parts)[:2])
    held = {**p, up: np.ones(3), **{part: np.zeros(3) for part in down}}
    yield Answer(
        SAID + "held_probabilities",
        lambda: rbd.system_probability(
            rbd.held_probabilities({**p, **sure}, [up], down)
        ),
        counted.chances(held, {part: 1 - held[part] for part in parts})[0],
    )
    flows = np.array(
        [
            most_through(
                diagram, {n: carries[n] * on for n, on in zip(parts, state)}
            )
            for state in counted.up
        ]
    )
    demand = float(rng.uniform(1, flows.max() + 1))
    yield Answer(
        SAID + "system_capacity",
        lambda: rbd.system_capacity({**p, **sure}).meets(demand),
        counted.weights(p, q)[flows >= demand].sum(0),
    )
    yield Answer(
        SAID + "structure_summary",
        lambda: [
            rbd.structure_summary().n_path_sets,
            rbd.structure_summary().n_cut_sets,
            rbd.count_minimal_path_sets(),
            rbd.count_minimal_cut_sets(),
        ],
        [len(counted.paths), len(counted.cuts)] * 2,
    )
    changes = {n: np.sort(rng.uniform(0, 100, rng.integers(7))) for n in parts}
    begins = {part: bool(rng.random() < 0.8) for part in parts}
    times = np.r_[0.0, np.sort(np.concatenate([*changes.values()])), 100.0]
    works = []
    for x in (times[:-1] + times[1:]) / 2:
        turned = {part: int((changes[part] < x).sum()) for part in parts}
        on = [part for part in parts if begins[part] ^ turned[part] % 2]
        works.append(diagram.works(on))
    followed = functools.cache(
        lambda: rbd.system_timeline(
            {n: Timeline(changes[n], 100.0, begins[n]) for n in parts}
        )
    )
    yield Answer(
        SAID + "system_timeline",
        lambda: [followed().uptime, followed().failures],
        [
            math.fsum(np.diff(times)[works]),
            sum(a and not b for a, b in zip(works, works[1:])),
        ],
    )


@problem(
    "published: ReliaSoft HotWire 21, 'Determining the Reliability of a "
    "System with Standby Redundancy', its table of results at 1,000 hours"
)
def published_standby():
    """Two units of Weibull lives of shape 1.5 and scale 1,000 hours, the
    second hot, warm (its scale 2,000 as it waits) or cold."""
    unit = surv.Weibull.from_params([1000.0, 1.5])
    for ageing, right in (1.0, 0.6004), (0.5, 0.7057), (0.0, 0.8212):
        model = StandbyModel([unit, unit], dormancy_factor=ageing)
        yield Answer(
            "StandbyModel.sf", functools.partial(model.sf, 1000.0), right
        )


@problem("closed forms, worked by hand")
def by_hand():
    """Alike or proportional lives, for which each result is a formula."""
    # In series, with hazards that are always in one proportion, each part
    # causes its share of the failures, whatever the time.
    scales, t = np.array([1000.0, 2000.0, 500.0]), np.array([10.0, 600.0])
    for shape in 0.9, 2.5:
        series = NonRepairableRBD(
            [("s", 0), (0, 1), (1, 2), (2, "t")],
            {
                n: surv.Weibull.from_params([scale, shape])
                for n, scale in enumerate(scales)
            },
        )
        share = scales**-shape / (scales**-shape).sum()
        yield Answer(
            SAID + "barlow_proschan_importance series",
            rows(range(3), series.barlow_proschan_importance, t),
            np.outer(share, [1, 1]),
        )
        whole = (scales**-shape).sum() ** (-1 / shape)
        yield Answer(
            SAID + "mean", series.mean, whole * math.gamma(1 + 1 / shape)
        )
    # Two alike units of rate a: a spare whose switch works with chance p
    # lasts exp(-at)(1 + pat); and half a load each, then all of it.
    a, p, t = 1e-3, 0.95, np.array([1e-3, 1.0, 100.0, 5000.0])
    unit, x = surv.Exponential.from_params([a]), a * t
    spare = StandbyModel([unit, unit], switching_probability=p)
    kept, lost = np.exp(-x), p * special.gammainc(2, x) - (1 - p) * np.expm1(
        -x
    )
    yield from (
        Answer("StandbyModel.sf", lambda: spare.sf(t), kept * (1 + p * x)),
        Answer("StandbyModel.ff", lambda: spare.ff(t), lost),
        Answer(
            "StandbyModel.df", lambda: spare.df(t), a * kept * (1 - p + p * x)
        ),
        Answer("StandbyModel.mean", spare.mean, (1 + p) / a),
    )
    life = Life("exponential", (a,))
    pair = LoadSharingModel([under_load(life, math.log(3) / 2)] * 2, load=2.0)
    # Each fails at sqrt(3)a, the last one at 3a.
    first, last = 2 * math.sqrt(3) * a, 3 * a
    yield Answer(
        "LoadSharingModel.sf",
        lambda: pair.sf(t),
        (first * np.exp(-last * t) - last * np.exp(-first * t))
        / (first - last),
    )
    yield Answer(
        "LoadSharingModel.df",
        lambda: pair.df(t),
        first
        * np.exp(-last * t)
        * -np.expm1((last - first) * t)
        * last
        / (first - last),
    )
    yield Answer("LoadSharingModel.mean", pair.mean, 1 / first + 1 / last)
    # Two alike parts in parallel, a share of whose rate fails both.
    b = 0.1
    alike = NonRepairableRBD(
        [("s", 0), ("s", 1), (0, "t"), (1, "t")],
        {0: unit, 1: unit},
        ccf_groups=[CCFGroup([0, 1], BetaFactor(b, basis="rate"))],
    )
    alone = -np.expm1(-(1 - b) * x)
    yield Answer(
        SAID + "ff",
        lambda: alike.ff(t),
        alone**2 * np.exp(-b * x) - np.expm1(-b * x),
    )
    yield Answer(SAID + "mean", alike.mean, (2 - 1 / (2 - b)) / a)


@problem("closed forms: a Weibull life of shape a half, and what is left")
def known_and_heavy_tailed():
    """Two parts in parallel whose lives have a heavy tail, of shape a half:
    ``R(t) = exp(-sqrt(t / 1000))``. One that has lasted to ``a`` lasts
    another ``2 (1 + sqrt(a / 1000))`` thousand hours on average."""
    shape, kilo = 0.5, 1000.0
    part = surv.Weibull.from_params([kilo, shape])
    edges = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    pair = NonRepairableRBD(edges, {"a": part, "b": part})
    yield Answer(SAID + "mean heavy tail", pair.mean, 3.5 * kilo)
    yield Answer(
        SAID + "mean held", lambda: pair.mean(broken_nodes=["b"]), 2 * kilo
    )
    yield Answer(
        SAID + "mean held", lambda: pair.mean(working_nodes=["b"]), math.inf
    )
    # Alone at an age of 4,000 hours.
    state = {"a": NodeState(age=4 * kilo), "b": NodeState(alive=False)}
    p = np.array([1e-9, 1e-3, 0.1, 0.5, 0.99])
    left = -np.log1p(-p) * (4 - np.log1p(-p)) * kilo
    yield Answer(
        SAID + "mean_residual_life held",
        lambda: pair.mean_residual_life({"a": 4 * kilo}, broken_nodes=["b"]),
        6 * kilo,
    )
    yield Answer(
        SAID + "qf from a state", lambda: pair.qf(p, state=state), left
    )
    # Both at that age: past u = sqrt(a + t) - sqrt(a) each lasts with
    # chance exp(-u), so the mean is of (1 - (1 - exp(-u))^2) 2 (u + 2).
    yield Answer(
        SAID + "mean_residual_life held",
        lambda: pair.mean_residual_life({"a": 4 * kilo, "b": 4 * kilo}),
        2 * (2 * (1 + 2) - (1 / 4 + 2 / 2)) * kilo,
    )
    # A twentieth of each never fails.
    some = surv.Weibull.from_params([kilo, shape], lfp_p=0.95)
    lasting = NonRepairableRBD(edges, {"a": some, "b": some})
    yield Answer(SAID + "mean heavy tail", lasting.mean, math.inf)
    # Rates that may be either of two, the other part having failed.
    either = [surv.Exponential.from_params([rate]) for rate in (1e-3, 4e-3)]
    draws = dict(n_draws=64, seed=0, broken_nodes=["b"])
    found = functools.cache(
        lambda: pair.mean_uncertainty({("a", "b"): either}, **draws)
    )
    yield Answer(
        SAID + "mean_uncertainty from a state",
        lambda: np.unique(found().samples),
        [250.0, 1000.0],
    )
    yield Answer(
        SAID + "bx_life_uncertainty from a state",
        lambda: np.unique(
            pair.bx_life_uncertainty(10, {("a", "b"): either}, **draws).samples
        ),
        -math.log(0.9) * np.array([250.0, 1000.0]),
    )


@problem("closed forms: a sum over the steps taken at the fastest rate")
def three_stages():
    """A part that wears through two stages of one rate and a slower one."""
    a, b, t = 4.5e-3, 7e-4, np.array([0.5, 7.4, 300.0, 5000.0])
    model = DegradingNode(
        [
            (carries, surv.Exponential.from_params([rate]))
            for carries, rate in ((3, a), (2, a), (1, b))
        ]
    )
    # Taking steps at the rate a all along, it leaves the last stage at each
    # with the chance b / a: it has by the n-th unless none of n - 2 did.
    n, each = np.arange(3.0, 200.0), a * t[:, None]
    taken = np.exp(n * np.log(each) - each - special.gammaln(n + 1))
    yield Answer(
        "DegradingNode.ff",
        lambda: model.ff(t),
        taken @ -np.expm1((n - 2) * math.log1p(-b / a)),
    )
    begun = special.gammainc(2, (a - b) * t) * (a / (a - b)) ** 2
    yield Answer(
        "DegradingNode.df", lambda: model.df(t), b * np.exp(-b * t) * begun
    )
    yield Answer("DegradingNode.mean", model.mean, 2 / a + 1 / b)


@problem("closed forms: the chance that one is above the other")
def strengths():
    """Strengths and stresses that have formulas, against many loads too."""
    said = "stress_strength failure_probability"
    # Weibulls of one shape, and exponentials, which are such: against the
    # largest of n stresses, n B(n, 1 + r).
    for shape, n in (1.0, 1), (1.0, 100), (3.0, 1), (3.0, 50):
        kind = surv.Exponential if shape == 1 else surv.Weibull
        strength, stress = 100.0, 12.0
        ratio = (stress / strength) ** shape
        given = [
            kind.from_params([1 / x] if shape == 1 else [x, shape])
            for x in (strength, stress)
        ]
        lasts = n * special.beta(n, 1 + ratio)
        found = functools.partial(stress_strength, *given, n_loads=n)
        yield Answer(
            said,
            lambda found=found: found().failure_probability,
            # Less than 1 by a sum that cancels nothing: 1 - prod(k/(k+r)).
            -math.expm1(
                -math.fsum(math.log1p(ratio / k) for k in range(1, n + 1))
            ),
        )
        yield Answer(
            "stress_strength reliability",
            lambda found=found: found().reliability,
            lasts,
        )
    normal = functools.partial(
        stress_strength,
        surv.Normal.from_params([500, 40]),
        surv.Normal.from_params([200, 30]),
    )
    yield Answer(
        said, lambda: normal().failure_probability, special.ndtr(-6.0)
    )
    yield Answer(
        "stress_strength reliability_index",
        lambda: normal().reliability_index,
        6.0,
    )
