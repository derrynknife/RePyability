"""Diagrams that are not repaired, against every state of their parts."""

import functools
import itertools
import math

import numpy as np
import surpyval as surv

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    CCFGroup,
    LoadSharingModel,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    Shocks,
    StandbyModel,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Stages
from repyability.tests.accuracy.unrepaired import (
    Aged,
    Diagram,
    Failed,
    Life,
    System,
    a_diagram,
    a_life,
    area,
    by_shared_cause,
    drawn_times,
    most_through,
    shared_shares,
    together,
    when,
)

HOW = "every state of the parts counted, each life's formula written out"
SAID = "NonRepairableRBD."


def built(diagram, models, **more) -> NonRepairableRBD:
    """RepyAbility's diagram of ``diagram``, its parts given ``models``."""
    junctions = {name: PerfectReliability for name in diagram.votes}
    return NonRepairableRBD(
        diagram.edges,
        {**models, **junctions, **diagram.same},
        k=diagram.votes,
        **more,
    )


def a_system(rng, fewest=1, most=7, mean=None):
    """A system drawn, and RepyAbility's diagram of it. The times are in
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
    # Per unit of time, so taken with the time: the same in any unit.
    density = t * sum(system.rates(t).values())
    yield Answer(SAID + "df", lambda: t * rbd.df(t), density)
    # The rest are of those that still work.
    some = works > 1e-200
    if some.any():
        s = t[some]
        yield Answer(
            SAID + "hf", lambda: s * rbd.hf(s), density[some] / works[some]
        )
        hazard = np.where(fails < 0.5, -np.log1p(-fails), -np.log(works))
        yield Answer(SAID + "Hf", lambda: rbd.Hf(s), hazard[some])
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
    yield Answer(SAID + "mean", rbd.mean, system.mean)
    yield Answer(
        SAID + "node_mttf",
        rows(system.parts, rbd.node_mttf),
        [
            math.inf if life.never else (1 - life.at_once) * life.mean
            for life in system.lives.values()
        ],
    )
    shares = drawn_shares(rng, system)
    times = [system.failed_by(share) for share in shares]
    yield Answer(SAID + "bx_life", lambda: rbd.bx_life(100 * shares), times)
    yield Answer(SAID + "qf", lambda: rbd.qf(shares), times)
    yield Answer(
        SAID + "time_to_reliability",
        lambda: rbd.time_to_reliability(1 - shares),
        times,
    )


def drawn_shares(rng, system) -> np.ndarray:
    """Shares that fail by some time: few, some and most."""
    ranges = (1e-6, 0.1), (0.1, 0.9), (0.9, 0.9999)
    return ever(
        system, [math.exp(rng.uniform(*np.log(each))) for each in ranges]
    )


@drawn(HOW)
def importances(rng):
    """Every measure of a part's importance."""
    system, rbd = a_system(rng, fewest=2, most=6)
    parts, counted = system.parts, system.counted
    t = times_for(rng, system)
    p, q = system.at(t)
    works, fails = counted.chances(p, q)
    critical = counted.birnbaum(p, q)

    def compared(name, right, **options):
        return Answer(
            " ".join([SAID + name, *map(str, options.values())]),
            rows(parts, getattr(rbd, name), t, **options),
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
        SAID + "structural_importance",
        rows(parts, rbd.structural_importance),
        [structural[part] for part in parts],
    )


@drawn(HOW)
def pairs_of_parts(rng):
    """How much two parts' importance rests on each other's."""
    system, rbd = a_system(rng, fewest=2, most=6)
    parts, counted = system.parts, system.counted
    t = times_for(rng, system)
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
        found = rbd.joint_importance(t)
        return {frozenset(pair): value for pair, value in found.items()}

    yield Answer(
        SAID + "joint_importance",
        rows(right, given),
        [*right.values()],
        size=[*size.values()],
    )


@drawn(HOW)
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

    def failed_by(x):
        """The chance of having failed by ``x`` by each part's failing."""
        return area(
            lambda s: np.array([*system.rates(s).values()]).T,
            [mark for mark in system.pieces if mark < x] + [x],
        )

    ways = np.array([failed_by(x) for x in t])
    yield Answer(
        SAID + "barlow_proschan_importance",
        rows(parts, rbd.barlow_proschan_importance, t),
        (ways / ways.sum(1, keepdims=True)).T,
    )
    ever = failed_by(system.pieces[-1])
    yield Answer(
        SAID + "barlow_proschan_importance ever",
        rows(parts, rbd.barlow_proschan_importance),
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
    critical = system.counted.birnbaum(*system.at(t))
    slopes = np.array(
        [critical[part] * lives[part].slope(name, t) for part, name in named]
    )

    def given():
        found = rbd.parameter_sensitivity(t)
        return {(part, name): found[part][name] for part, name in named}

    yield Answer(SAID + "parameter_sensitivity", rows(named, given), slopes)
    # In proportion to its value, or by as much where it is a logarithm.
    moved = np.array(
        [
            slope * (1.0 if name == "mu" else lives[part].number(name))
            for slope, (part, name) in zip(slopes, named)
        ]
    )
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


@drawn(HOW)
def ranges_of_numbers(rng):
    """The reliability with each number of each life at its low and high."""
    system, rbd = a_system(rng, most=5)
    x = float(times_for(rng, system, 3)[rng.integers(3)])
    p, q = system.at(x)
    moved = rbd.tornado(x).rows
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
            SAID + "tornado",
            [getattr(row, f"value_{end}") for row in moved],
            right,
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
    yield Answer(
        said + "probabilities",
        rows(chance, lambda: dict(zip(found().levels, found().probabilities))),
        [*chance.values()],
    )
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
    """How alike parts' failures are split among causes: RepyAbility's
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
    yield Answer(SAID + "sf", lambda: rbd.sf(t), works)
    yield Answer(SAID + "ff", lambda: rbd.ff(t), fails)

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
    yield Answer(
        SAID + "df common cause",
        lambda: t * rbd.df(t),
        t * sum(rates.values()),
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
    yield Answer(
        SAID + "parameter_sensitivity common cause",
        rows(slopes, lambda: rbd.parameter_sensitivity(t)[tuple(members)]),
        [-slope for slope in slopes.values()],
    )
    if how == "rate":

        def lasts(t):
            return weights(*system.at(t))[counted.works].sum(0)

        never = lasts(1e9 * system.longest)
        mean = math.inf
        if never < 1e-15:
            mean = area(lasts, system.pieces)
        yield Answer(SAID + "mean common cause", rbd.mean, mean)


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

    def chances(t, held=None):
        """The chances of working and of having failed at ``t``, with the
        own failures of one member ``held`` off, or sure."""
        p, q = system.at(t)
        if held:
            p[held[0]], q[held[0]] = held[1] + 0 * t, 1 - held[1] + 0 * t
        causes = [({member}, p[member], q[member]) for member in members]
        for k in range(1, size + 1):
            each = rate * fails**k * (1 - fails) ** (size - k)
            used = (each + lethal * (k == size)) * t
            for some in itertools.combinations(members, k):
                causes.append((some, np.exp(-used), -np.expm1(-used)))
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
    if not system.never or lethal:
        end = 50 / (rate * fails**size + lethal)
        pieces = [x for x in system.pieces if x < end]
        yield Answer(
            SAID + "mean shocks",
            rbd.mean,
            area(lambda x: chances(x)[0], [*pieces, end]),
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


def ended(chain) -> float:
    """The mean time until a chain reaches the state None, and stays."""
    n = len(chain.states)
    on = [i for i in range(n) if chain.states[i] is not None]
    time_in = np.linalg.solve(-chain.rates[np.ix_(on, on)].T, chain.start[on])
    return float(time_in.sum())


def simulated(result, ask, right) -> Answer:
    """What ``ask()`` estimates, held to its own standard error."""
    found = functools.cache(ask)
    return Answer(
        result,
        lambda: found().estimate,
        right,
        standard_error=lambda given: found().standard_error,
    )


def compared(said, model, t, works, fails, mean):
    """A node's values, its own and as a diagram's one node, or, where it
    is only drawn, a simulated mean's."""
    if model.is_simulated:
        asked = one_node(model).mean_time_to_failure_interval
        yield simulated(
            SAID + "mean_time_to_failure_interval " + said,
            lambda: asked(20_000, seed=0),
            mean,
        )
        return
    for name, asked in (said, model), (SAID[:-1], one_node(model)):
        yield Answer(name + ".sf", functools.partial(asked.sf, t), works)
        yield Answer(name + ".ff", functools.partial(asked.ff, t), fails)
        yield Answer(name + ".mean", asked.mean, mean)


@drawn("every state followed (chain.Chain), its rules from the docstring")
def shared_loads(rng):
    """Two to four units that share a load, those left taking it up: alike
    ones of exponential or Erlang lives, or different exponential ones."""
    count = int(rng.integers(2, 5))
    needed = int(rng.integers(1, count + 1))
    load = float(rng.uniform(0.5, 4.0))
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    alike, stages = rng.random() < 0.7, int(rng.integers(1, 5))
    if alike:
        lives = [Life("gamma", (float(stages), stages / mean))] * count
        if stages == 1:
            lives = [Life("exponential", (1 / mean,))] * count
        effects = [float(rng.uniform(0, 2) / load)] * count
    else:
        stages = 1
        lives = [
            Life("exponential", (math.exp(rng.uniform(-1, 1)) / mean,))
            for _ in range(count)
        ]
        effects = [float(e) for e in rng.uniform(0, 2, count) / load]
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
    steps = np.unique(np.exp(rng.uniform(0, np.log(2e4), 6)).astype(int))
    at = chain.follow(steps, step=mean / 2000)
    yield from compared(
        "LoadSharingModel",
        model,
        steps * mean / 2000,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ended(chain),
    )


@drawn("both units' lives integrated over when the first fails")
def a_loaded_pair(rng):
    """Two alike units of any one kind of life that share a load."""
    life = a_life(rng, plain=True)
    while life.kind == "mixture":
        life = a_life(rng, plain=True)
    load, effect = 2.0, float(rng.uniform(0, 1))
    shared, alone = math.exp(effect), math.exp(2 * effect)
    model = LoadSharingModel([under_load(life, effect)] * 2, load=load)

    def fails(t):
        """The first fails at an age ``x``, the second by ``y``."""

        def both(x):
            y = x + alone * (t - x / shared)
            lost = np.where(
                life.fails(x) < 0.5,
                life.fails(y) - life.fails(x),
                life.lasts(x) - life.lasts(y),
            )
            return 2 * life.density(x) * lost

        return area(both, [0, shared * t / 2, shared * t])

    t = np.array([life.mean * 10 ** rng.uniform(-3, 1) for _ in range(4)])
    chance = np.array([fails(x) for x in t])
    end = System(Diagram(["a"]), {"a": life}).pieces[-1]
    first = area(lambda x: life.lasts(x) ** 2, [0, end])
    # The second life to end: both, less the first.
    yield from compared(
        "LoadSharingModel",
        model,
        t,
        1 - chance,
        chance,
        first / shared + 2 * (life.mean - first) / alone,
    )


def stages_of_life(rng, mean, most=3) -> Stages:
    """A life of exponential stages: steady, wearing out, or with early
    failures."""
    kind = rng.choice(["steady", "wears", "early"])
    if kind == "wears" and most > 1:
        count = int(rng.integers(2, most + 1))
        return Stages(((1.0, count, count / mean),))
    if kind == "early":
        share, short = rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.5)
        long = (1 - share * short) / (1 - share)
        return Stages(
            (
                (float(share), 1, 1 / (short * mean)),
                (float(1 - share), 1, 1 / (long * mean)),
            )
        )
    return Stages(((1.0, 1, 1 / mean),))


@drawn("every state followed (chain.Chain), its rules from the docstring")
def spares(rng):
    """Two to four units, some of them spares: cold, warm or hot, whose
    switches may fail and which may not start."""
    count = int(rng.integers(2, 5))
    needed = int(rng.integers(1, count))
    ageing = float(rng.choice([0.0, 0.0, rng.uniform(0.01, 0.99), 1.0]))
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    most = 1 if count == 4 and rng.random() < 0.5 else 3
    lives = [
        stages_of_life(rng, mean * math.exp(rng.uniform(-1, 1)), most)
        for _ in range(count)
    ]
    if rng.random() < 0.5:
        lives = [lives[0]] * count
    switches, starts = (
        [
            1.0 if rng.random() < 0.5 else float(rng.uniform(0.5, 1))
            for _ in range(count - needed)
        ]
        for _ in range(2)
    )
    model = StandbyModel(
        [life.model() for life in lives],
        k=needed,
        switching_probability=switches,
        dormancy_factor=ageing,
        start_probability=starts,
    )

    def called(running, waiting):
        """``(chance, state)`` once the spares ``waiting`` are called on,
        in order, until enough are ``running``."""
        if len(running) == needed:
            yield 1.0, (tuple(sorted(running)), waiting)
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
                after = tuple(sorted((*others, (unit, (route, left - 1)))))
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

    start = {}
    for drawn_ in itertools.product(*(life.begins() for life in lives)):
        units = tuple((i, stage) for i, (_, stage) in enumerate(drawn_))
        chance = math.prod(share for share, _ in drawn_)
        start[units[:needed], units[needed:]] = chance
    chain = Chain(start, moves)
    steps = np.unique(np.exp(rng.uniform(0, np.log(2e4), 6)).astype(int))
    at = chain.follow(steps, step=mean / 1000)
    yield from compared(
        "StandbyModel",
        model,
        steps * mean / 1000,
        at.probability(lambda state: state is not None),
        at.probability(lambda state: state is None),
        ended(chain),
    )
