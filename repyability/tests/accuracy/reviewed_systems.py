"""What a review of December 2026 found that no other problem asks: each of
these was added because the package could be broken there and nothing said
so. Systems that are not repaired, fault and event trees, networks,
missions, programmes and safety functions.

No right answer here comes from repyability: they are closed forms, every
state counted, or a chain of every state (``chain.Chain``)."""

import functools
import itertools
import math
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise
from unittest import mock

import numpy as np
import scipy.stats as st
import surpyval as surv

from repyability import (
    BetaFactor,
    BlockSetting,
    Campaign,
    CCFGroup,
    ComponentOption,
    DegradingNode,
    EventTree,
    FaultTree,
    Leg,
    MissionPhase,
    MissionProgramme,
    Network,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RepairableRBD,
    RepeatedStandbyNode,
    SafetyChannel,
    SafetyFunction,
    Shocks,
    StandbyModel,
    stress_strength,
)
from repyability.rbd import bdd
from repyability.tests.accuracy import (
    event_trees,
    fault_trees,
    networks,
    parts,
    safety_functions,
    shared,
    system_results,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.chains import floats
from repyability.tests.accuracy.diagrams import (
    a_split,
    a_system,
    built,
    measures,
    models,
    pairs,
    rows,
)
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.flown import Followed, Set, Stepped
from repyability.tests.accuracy.lives import drawn_again
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.unrepaired import (
    Aged,
    Diagram,
    System,
    a_diagram,
    a_life,
    area,
    by_shared_cause,
    drawn_times,
    shared_shares,
    when,
)

SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]


def exponential(rate, **more):
    return surv.Exponential.from_params([rate], **more)


# Systems that are not repaired.


def drawn_three_ways(edges, given):
    """Two parts as a diagram, a fault tree and a network, by name."""
    joined = {"a": ("x", "y"), "b": ("y", "z")}
    gate, ends = "or", ("x", "z")
    if edges is PARALLEL:
        joined, gate, ends = dict.fromkeys("ab", ("x", "z")), "and", ("x", "z")
    return {
        "NonRepairableRBD.": NonRepairableRBD(edges, given),
        "FaultTree.": FaultTree({"top": (gate, ["a", "b"])}, given),
        "Network.": Network({n: (*joined[n], given[n]) for n in "ab"}, *ends),
    }


@problem("closed form: a rate that starts at an offset, just after it")
def as_failures_begin():
    """Two parts in series, neither of which can fail before 1,000 hours:
    how fast they fail at that very time, and soon after."""
    rate, begins = 1e-3, 1000.0
    life = exponential(rate, gamma=begins)
    t = begins * np.array([1.0, 1 + 1e-9, 1 + 1e-7, 1.001])
    for said, asked in drawn_three_ways(
        SERIES, {"a": life, "b": life}
    ).items():
        yield Answer(
            said + "df",
            functools.partial(asked.df, t),
            2 * rate * np.exp(-2 * rate * (t - begins)),
        )
        yield Answer(said + "hf", functools.partial(asked.hf, t), 2 * rate)


@problem("closed form: two Weibull lives' densities, each written out")
def when_few_are_left_to_fail():
    """Two parts in series, half of the one and three in ten of the other
    never failing: how fast the last of the rest still fail."""
    scale, shape, some = 1000.0, 1.5, np.array([0.5, 0.7])
    given = {
        n: surv.Weibull.from_params([scale, shape], lfp_p=float(share))
        for n, share in zip("ab", some)
    }
    t = np.array([1000.0, 5000.0, 7000.0, 8000.0, 9000.0])
    used = (t / scale) ** shape
    works = 1 - some[:, None] * -np.expm1(-used)
    each = some[:, None] * shape * used * np.exp(-used)
    density = each[0] * works[1] + each[1] * works[0]
    for said, asked in drawn_three_ways(SERIES, given).items():
        yield Answer(said + "df", lambda f=asked.df: t * f(t), density)
        yield Answer(
            said + "hf",
            lambda f=asked.hf: t * f(t),
            density / works.prod(0),
        )


@drawn("closed forms: each part's chance at 0, and its rate then")
def at_the_start(rng):
    """Two parts of constant rates, some of them dead on arrival, in series
    or in parallel, at 0 itself."""
    rates = 10 ** rng.uniform(-6, 0, 2)
    dead = [float(d) for d in 0.5 * 10 ** rng.uniform(-3, 0, 2)]
    dead[1] *= rng.random() < 0.7
    given = {
        n: exponential(r, **({"f0": d} if d else {}))
        for n, r, d in zip("ab", rates, dead)
    }
    fresh = [(1 - d) * r for d, r in zip(dead, rates)]
    for edges in SERIES, PARALLEL:
        if edges is SERIES:
            fails = 1 - (1 - dead[0]) * (1 - dead[1])
            density = fresh[0] * (1 - dead[1]) + fresh[1] * (1 - dead[0])
        else:
            fails = dead[0] * dead[1]
            density = fresh[0] * dead[1] + fresh[1] * dead[0]
        size = sum(fresh)
        for said, asked in drawn_three_ways(edges, given).items():
            for t in 0.0, [0.0, 0.0]:
                for name, right, by in (
                    ("ff", fails, None),
                    ("sf", 1 - fails, None),
                    ("df", density, size if not density else None),
                    (
                        "hf",
                        density / (1 - fails),
                        size if not density else None,
                    ),
                    ("Hf", -math.log1p(-fails), None),
                ):
                    ask = functools.partial(getattr(asked, name), t)
                    yield Answer(said + name + " at 0", ask, right, size=by)


@problem("closed form: each part's share of the series' cumulative hazard")
def early_shares_from_a_state():
    """Two new parts that wear out, in series, very soon after: which is
    the likelier to have failed."""
    scales, shape = np.array([1000.0, 2000.0]), 3.0
    asked = NonRepairableRBD(
        SERIES,
        {
            n: surv.Weibull.from_params([scale, shape])
            for n, scale in zip("ab", scales)
        },
    )
    share = scales**-shape / (scales**-shape).sum()
    for t in 1.0, 0.1, 0.01, 1e-3:
        yield Answer(
            "NonRepairableRBD.importances_given_state criticality",
            rows(
                "ab",
                lambda t=t: asked.importances_given_state(t, {})[
                    "criticality"
                ],
            ),
            share,
        )


@drawn("every state counted, a unit called on now working if it starts")
def called_on_now(rng):
    """Parts at ages of their own, some of which may not start."""
    diagram = a_diagram(rng, int(rng.integers(1, 6)))
    lives = {part: a_life(rng, plain=True) for part in diagram.parts}
    state, left, starts = {}, {}, {}
    for part, life in lives.items():
        age = float(life.mean * rng.uniform(0, 1))
        while life.lasts(age) < 1e-3:
            age /= 2
        starts[part] = 1.0
        if rng.random() < 0.7:
            starts[part] = float(rng.uniform(0.5, 1))
        left[part] = Aged(life, age)
        state[part] = NodeState(age=age, start_probability=starts[part])
    system = System(diagram, lives)
    asked = built(diagram, models(system))
    t = drawn_times(rng, system.longest, 4, 1e-4, 1.0)
    p = {part: starts[part] * left[part].lasts(t) for part in lives}
    q = {
        part: 1 - starts[part] + starts[part] * left[part].fails(t)
        for part in lives
    }
    yield Answer(
        "NonRepairableRBD.sf_given_state start_probability",
        lambda: asked.sf_given_state(t, state),
        system.counted.chances(p, q)[0],
    )


class Held(System):
    """A system some of whose parts are ``held`` working (True) or failed,
    and RePyability asked with them so."""

    def __init__(self, diagram, lives, held, asked):
        super().__init__(diagram, lives)
        self.held, self.asked = held, asked
        self.given = {
            "working_nodes": [n for n, up in held.items() if up],
            "broken_nodes": [n for n, up in held.items() if not up],
        }

    def at(self, t):
        p, q = super().at(t)
        for part, up in self.held.items():
            p[part] = np.full(np.shape(t), float(up))
            q[part] = 1 - p[part]
        return p, q

    def __getattr__(self, name):
        method = getattr(self.asked, name)
        if name == "structural_importance":
            return method
        return functools.partial(method, **self.given)


@drawn("every state of the parts counted, each life's formula written out")
@drawn_again
def measures_with_parts_held(rng):
    """Every measure of a part's importance, some of the parts held working
    or failed."""
    diagram = a_diagram(rng, int(rng.integers(3, 7)))
    lives = {
        part: a_life(rng, 1000 * math.exp(rng.uniform(-1, 1)))
        for part in diagram.parts
    }
    held = {
        str(part): bool(rng.random() < 0.6)
        for part in rng.permutation(diagram.parts)[: int(rng.integers(1, 3))]
    }
    asked = built(diagram, models(System(diagram, lives)))
    system = Held(diagram, lives, held, asked)
    t = system.longest * np.sort(10 ** rng.uniform(-1.5, 0.3, 3))
    p, q = system.at(t)
    works, fails = system.counted.chances(p, q)
    if min(works.min(), fails.min()) < 1e-12:
        return
    said, shares = "NonRepairableRBD.", "differential_importance"
    for answer in measures(said, system, system, t):
        if answer.method != said + shares:
            yield answer
    # By the guide a part that is held has no share, nor has its pairs.
    critical = system.counted.birnbaum(p, q)
    own = {n: critical[n] * (n not in held) for n in system.parts}
    if sum(own.values()).min() > 1e-9:
        yield Answer(
            said + shares + " held",
            rows(system.parts, getattr(system, shares), t),
            [own[n] / sum(own.values()) for n in system.parts],
        )
    joint = pairs(said, system, system, t)
    free = [
        not {a, b} & {*held}
        for i, a in enumerate(system.parts)
        for b in system.parts[:i]
    ]
    yield Answer(
        said + "joint_importance held",
        joint.given,
        [x if on else 0 * x for x, on in zip(joint.right, free)],
        size=joint.size,
    )


@drawn("every state of the parts counted, each life's formula written out")
def played_out_on_request(rng):
    """The same parts as a diagram, a tree and a network, drawn in place of
    worked out, against their own error."""
    size, mean = 5_000, 1000 * math.exp(rng.uniform(-1, 1))
    lives = {
        n: a_life(rng, mean * math.exp(rng.uniform(-0.5, 0.5)), plain=True)
        for n in "ab"
    }
    given = {n: life.model() for n, life in lives.items()}
    edges = PARALLEL if rng.random() < 0.5 else SERIES
    system = System(Diagram(["a", "b"], edges), lives)
    t = mean * np.array([0.3, 1.0])
    lasts = system.works(t)
    # The scatter of a life, from the area under t times its reliability.
    square = 2 * area(lambda x: x * system.works(x), system.pieces)
    spread = math.sqrt(square - system.mean**2)
    how = {"method": "simulate", "mc_samples": size, "seed": 1}
    for said, asked in drawn_three_ways(edges, given).items():
        yield Answer(
            said + "mean",
            functools.partial(asked.mean, **how),
            system.mean,
            standard_error=spread / math.sqrt(size),
        )
        if said == "Network.":
            yield Answer(
                said + "sf",
                functools.partial(asked.sf, t, **how),
                lasts,
                standard_error=np.sqrt(
                    np.maximum(lasts * (1 - lasts), 10 / size) / size
                ),
            )


def turns(x, never, sure):
    """Units used one after another, each failing at one constant rate, of
    which ``x`` failures are expected of one always replaced, or never with
    a chance each ``never``; and each but the first takes over with its
    chance ``sure``: the chance that each is the one running, and that all
    is over."""
    running, over, reached = [], 0.0, 1.0
    for n, (stays, works) in enumerate(zip(never, [*sure, 0.0])):
        # Just n failures so far, or as many and then one that never does.
        just = st.poisson.pmf(n, x)
        more = st.gamma.cdf(x, n + 1)
        running.append(reached * (just + stays * more))
        reached *= 1 - stays
        over = over + reached * (1 - works) * more
        reached *= works
    return running, over


@drawn("closed forms: sums of exponential lives, which are gamma")
def in_turn_or_never(rng):
    """Three or four units one after another, or a part's stages, each of
    which may never end: whether one of them still runs, and which."""
    count, mean = int(rng.integers(3, 5)), 1000 * math.exp(rng.uniform(-1, 1))
    never = [float(p) for p in rng.uniform(0.01, 0.4, count)]
    lives = [exponential(1 / mean, lfp_p=1 - p) for p in never]
    t = drawn_times(rng, mean, 6, 1e-2, 100.0)
    sure = [float(s) for s in rng.uniform(0.6, 1, count - 1)]
    running, over = turns(t / mean, never, sure)
    spares = StandbyModel(lives, switching_probability=sure)
    yield Answer("StandbyModel.sf", lambda: spares.sf(t), sum(running))
    yield Answer("StandbyModel.ff", lambda: spares.ff(t), over)
    running, over = turns(t / mean, never, [1.0] * (count - 1))
    part = DegradingNode([(count - i, life) for i, life in enumerate(lives)])
    yield Answer(
        "DegradingNode.stage_probabilities",
        lambda: part.stage_probabilities(t),
        running,
    )
    yield Answer("DegradingNode.ff", lambda: part.ff(t), over)
    caught = np.cumprod([1.0, *(1 - np.array(never[:-1]))]) * never
    yield Answer(
        "DegradingNode.stage_fractions",
        part.stage_fractions,
        caught / caught.sum(),
    )


@drawn("closed forms: how many of each place's lives have ended")
def two_running_or_for_ever(rng):
    """Two units running and one to three spares, all alike, of which some
    never fail, and whose switches may."""
    spares, mean = int(rng.integers(1, 4)), 1000 * math.exp(rng.uniform(-1, 1))
    never, sure = float(rng.uniform(0.01, 0.5)), float(rng.uniform(0.6, 1))
    unit = exponential(1 / mean, lfp_p=1 - never)
    model = StandbyModel(
        [unit] * (2 + spares), k=2, switching_probability=sure
    )
    t = drawn_times(rng, mean, 6, 1e-2, 100.0)
    x, some = t / mean, 1 - never

    def just(n):
        """The chance that a place has had just ``n`` failures."""
        later = st.gamma.cdf(x, n + 1)
        return some**n * (st.poisson.pmf(n, x) + never * later)

    counts = [
        sum(just(i) * just(n - i) for i in range(n + 1))
        for n in range(spares + 1)
    ]
    # More than there are spares for: the first place has had n of them, and
    # the other all that is left or more.
    beyond = some ** (spares + 1) * st.gamma.cdf(x, spares + 1)
    for n in range(spares + 1):
        m = spares + 1 - n
        beyond = beyond + just(n) * some**m * st.gamma.cdf(x, m)
    works = sum(sure**n * c for n, c in enumerate(counts))
    fails = beyond + sum((1 - sure**n) * c for n, c in enumerate(counts))
    yield Answer("StandbyModel.sf", lambda: model.sf(t), works)
    yield Answer("StandbyModel.ff", lambda: model.ff(t), fails)


SORRY = "every state followed (chain.Chain), its rules from the docstring"


@drawn(SORRY)
def sorry_spares_alike(rng):
    """Two units that wear out running and two or three cold spares, all
    alike, any of whose switches may fail and which may not start."""
    yield from sorry_spares(rng, alike=True)


@drawn(SORRY)
def sorry_spares_of_all_kinds(rng):
    """The same with spares that differ."""
    yield from sorry_spares(rng, alike=False)


def sorry_spares(rng, alike):
    """Two running and their spares, beside the chain of their states."""
    spares, mean = int(rng.integers(2, 4)), 1000 * math.exp(rng.uniform(-1, 1))
    count = 2 + spares
    stages = [int(k) for k in rng.integers(1, 3, count)]
    stages[0] = 2
    rates = [k / (mean * math.exp(rng.uniform(-0.5, 0.5))) for k in stages]
    if alike:
        stages[2:], rates[2:] = [2] * spares, [2 / mean] * spares
    sure, starts = rng.uniform(0.5, 1, (2, spares)).tolist()
    model = StandbyModel(
        [
            surv.Gamma.from_params([float(k), rate])
            for k, rate in zip(stages, rates)
        ],
        k=2,
        switching_probability=sure,
        start_probability=starts,
    )

    def called(running, unit):
        """The chance of each state once spares from ``unit`` on are called
        on until two units run."""
        if len(running) == 2:
            yield 1.0, (tuple(sorted(running)), unit)
        elif unit == count:
            yield 1.0, None
        else:
            works, begins = sure[unit - 2], starts[unit - 2]
            yield 1 - works, None
            for share, on in (
                (begins, (*running, (unit, stages[unit]))),
                (1 - begins, running),
            ):
                for chance, after in called(on, unit + 1):
                    yield works * share * chance, after

    def moves(state):
        running, following = state or ((), 0)
        for i, (unit, left) in enumerate(running):
            other = (running[1 - i],)
            if left > 1:
                after = tuple(sorted((*other, (unit, left - 1))))
                yield rates[unit], (after, following), {}
                continue
            for chance, then in called(other, following):
                yield rates[unit] * chance, then, {}

    begun = ((0, stages[0]), (1, stages[1])), 2
    steps = np.unique(np.exp(rng.uniform(0, np.log(1e4), 5)).astype(int))
    at = Chain({begun: 1.0}, moves).follow(steps, step=mean / 1000)
    t = steps * mean / 1000
    yield Answer(
        "StandbyModel.sf",
        lambda: model.sf(t),
        at.probability(lambda s: s is not None),
    )
    yield Answer(
        "StandbyModel.ff",
        lambda: model.ff(t),
        at.probability(lambda s: s is None),
    )


@drawn(SORRY)
def warm_spares_of_all_kinds(rng):
    """Two units that wear out running and two warm or hot spares that
    differ, which wear as they wait, whose switches may fail and which may
    not start."""
    mean, idle = 1000 * math.exp(rng.uniform(-1, 1)), rng.uniform(0.05, 1)
    if rng.random() < 0.2:
        idle = 1.0
    stages = [int(k) for k in rng.integers(1, 4, 4)]
    stages[0] = 2
    rates = [k / (mean * math.exp(rng.uniform(-0.7, 0.7))) for k in stages]
    sure, starts = rng.uniform(0.6, 1, (2, 2)).tolist()
    model = StandbyModel(
        [
            surv.Gamma.from_params([float(k), rate])
            for k, rate in zip(stages, rates)
        ],
        k=2,
        dormancy_factor=idle,
        switching_probability=sure,
        start_probability=starts,
    )

    def called(running, waiting):
        """The chance of each state once spares are called on until two units
        run: a unit is its number and how many stages it has left."""
        if len(running) == 2:
            yield 1.0, (tuple(sorted(running)), waiting)
        elif not waiting:
            yield 1.0, None
        else:
            (unit, left), *rest = waiting
            if left == 0:  # It has died waiting, and is passed over.
                yield from called(running, tuple(rest))
                return
            works, begins = sure[unit - 2], starts[unit - 2]
            yield 1 - works, None
            for share, on in (
                (begins, (*running, (unit, left))),
                (1 - begins, running),
            ):
                for chance, after in called(on, tuple(rest)):
                    yield works * share * chance, after

    def moves(state):
        running, waiting = state or ((), ())
        for i, (unit, left) in enumerate(running):
            other = (running[1 - i],)
            if left > 1:
                after = tuple(sorted((*other, (unit, left - 1))))
                yield rates[unit], (after, waiting), {}
                continue
            for chance, then in called(other, waiting):
                yield rates[unit] * chance, then, {}
        for i, (unit, left) in enumerate(waiting):
            if left > 0:
                aged = (*waiting[:i], (unit, left - 1), *waiting[i + 1 :])
                yield idle * rates[unit], (running, aged), {}

    units = tuple(enumerate(stages))
    steps = np.unique(np.exp(rng.uniform(0, np.log(6e3), 5)).astype(int))
    at = Chain({(units[:2], units[2:]): 1.0}, moves).follow(
        steps, step=mean / 1000
    )
    t = steps * mean / 1000
    works = at.probability(lambda s: s is not None)
    fails = at.probability(lambda s: s is None)
    yield Answer("StandbyModel.sf", lambda: model.sf(t), works)
    yield Answer("StandbyModel.ff", lambda: model.ff(t), fails)


@drawn("every state of the units counted, each life's formula written out")
def hot_spares(rng):
    """Two to four units that all run, of any lives, so many of them
    needed."""
    count = int(rng.integers(2, 5))
    names = [f"p{i}" for i in range(count)]
    k = int(rng.integers(1, count + 1))
    system = System(
        Diagram(
            names,
            [("s", n) for n in names]
            + [(n, "v") for n in names]
            + [("v", "t")],
            {"v": k},
        ),
        {n: a_life(rng) for n in names},
    )
    model = StandbyModel([*models(system).values()], k=k, dormancy_factor=1.0)
    t = drawn_times(rng, system.longest, 6, 1e-3)
    yield Answer("StandbyModel.sf", lambda: model.sf(t), system.works(t))
    yield Answer("StandbyModel.ff", lambda: model.ff(t), system.fails(t))
    yield Answer(
        "StandbyModel.df", lambda: t * model.df(t), t * system.density(t)
    )


# Several common-cause groups.


def states_of(counted, groups, p, q):
    """The chance of each state of ``counted``'s parts, of which each of
    ``groups``, ``(members, the chance of each set of them having failed)``,
    fails together, apart from the others."""
    grouped = {m for members, _ in groups for m in members}
    found = []
    for row in counted.up:
        out = {n for n, on in zip(counted.parts, row) if not on}
        chance = 1.0
        for members, failed in groups:
            chance = chance * failed.get(frozenset(out & {*members}), 0.0)
        for part in {*counted.parts} - grouped:
            chance = chance * (q if part in out else p)[part]
        found.append(chance)
    return np.array(np.broadcast_arrays(*found))


def trains(rng):
    """Four trains of two stages, so many of them needed, and the parts of
    each stage: a group each."""
    first, second = ([f"{x}{i}" for i in range(4)] for x in "ab")
    edges = [("s", a) for a in first] + [*zip(first, second)]
    edges += [(b, "v") for b in second] + [("v", "t")]
    diagram = Diagram([*first, *second], edges, {"v": int(rng.integers(1, 5))})
    return diagram, [first, second]


@drawn("every set of causes that have struck and every state counted")
def several_groups(rng):
    """Two groups of parts that fail together, in one diagram and as a
    fault tree: of two or three parts each, or of the four trains' parts at
    each of two stages."""
    if rng.random() < 0.5:
        diagram, of = trains(rng)
        trees = {
            f"train {i}": ("or", [a, b]) for i, (a, b) in enumerate(zip(*of))
        }
        k = 5 - diagram.votes["v"]
        kind = {1: ("or",), 4: ("and",)}.get(k, ("vote", k))
        gates = {"top": (*kind, [*trees]), **trees}
    else:
        diagram, gates = a_diagram(rng, int(rng.integers(5, 8))), None
        names = [str(n) for n in rng.permutation(diagram.parts)]
        size = int(rng.integers(2, 4))
        of = [names[:size], names[size : size + 2]]
    mean = 1000 * math.exp(rng.uniform(-1, 1))
    lives = {
        part: a_life(rng, mean * math.exp(rng.uniform(-0.5, 0.5)), plain=True)
        for part in diagram.parts
    }
    splits = []
    for members in of:
        splits.append(a_split(rng, len(members)))
        lives |= dict.fromkeys(members, lives[members[0]])
    system = System(diagram, lives)
    # A split of a probability is meant for one of up to a tenth.
    shortest = min(
        when(lives[members[0]].fails, 0.1)
        for members, (*_, how) in zip(of, splits)
    )
    t = shortest * np.sort(10 ** rng.uniform(-2, 0, 4))
    p, q = system.at(t)
    groups = [
        (
            members,
            by_shared_cause(
                members,
                shared_shares(kind, numbers, len(members)),
                p[members[0]],
                q[members[0]],
                how,
            ),
        )
        for members, (_, kind, numbers, how) in zip(of, splits)
    ]
    counted = system.counted
    chance = states_of(counted, groups, p, q)
    fails = ~counted.works
    given = [CCFGroup(m, split[0]) for m, split in zip(of, splits)]
    asked = {
        "NonRepairableRBD.": built(diagram, models(system), ccf_groups=given)
    }
    if gates:
        asked["FaultTree."] = FaultTree(
            gates, models(system), ccf_groups=given
        )
    top = chance[fails].sum(0)
    one = [members[0] for members in of]
    down = np.array([~counted.up[:, counted.parts.index(m)] for m in one])
    for said, each in asked.items():
        yield Answer(
            said + "ff several groups", functools.partial(each.ff, t), top
        )
        yield Answer(
            said + "sf several groups",
            functools.partial(each.sf, t),
            chance[~fails].sum(0),
        )
        # (Given that a part has failed, once one can have.)
        if (top > 1e-12).all() and (down @ chance > 0).all():
            yield Answer(
                said + "risk_achievement_worth several groups",
                rows(one, each.risk_achievement_worth, t),
                (down & fails) @ chance / (down @ chance) / top,
            )


@drawn("a count of how many of the parts work, in 80 digits")
def large_groups(rng):
    """Nine to sixteen alike parts that fail together, or up to ten that
    shocks fail: one group of which so many are needed, or lines of a part of
    each of two."""
    outside = rng.random() < 0.3
    size = int(rng.integers(9, 11 if outside else 17))
    k, groups = int(rng.integers(1, size + 1)), 1 + (rng.random() < 0.3)
    scale = 1000 * math.exp(rng.uniform(-1, 1))
    shape = 1.0 if outside else rng.choice([1.0, rng.uniform(0.7, 3.0)])
    life = surv.Weibull.from_params([scale, shape])
    share = np.sort(np.exp(rng.uniform(np.log(1e-5), np.log(0.1), 3)))
    t = scale * (-np.log1p(-share)) ** (1 / shape)

    if outside:
        rate, each = 0.3 / scale, float(rng.uniform(0.1, 0.9))
        lethal = float(rng.choice([0.0, 0.01])) / scale
        model = Shocks(rate, each, lethal)
    else:
        model, kind, numbers, how = a_split(rng, size)
        # What a cause of so many has of a part's failures.
        each = shared_shares(kind, numbers, size)

    def last(j, x):
        """The chance that ``j`` of a group all work, whatever the rest do."""
        gone = (x / mpmath.mpf(scale)) ** mpmath.mpf(shape)
        if outside:
            hit = 1 - (1 - mpmath.mpf(each)) ** j
            come = rate * hit + (lethal if j else 0)
            return mpmath.exp(-j * gone - come * x)
        q = -mpmath.expm1(-gone)
        # How many causes of so many parts there are that take one of them.
        causes = [
            math.comb(size, n) - math.comb(size - j, n)
            for n in range(1, size + 1)
        ]
        if how == "rate":
            return mpmath.exp(-gone * mpmath.fdot(causes, each))
        alone = (1 - each[0] * q) ** causes[0]
        if how == "exclusive":
            return alone * (1 - q * mpmath.fdot(causes[1:], each[1:]))
        return alone * mpmath.fprod(
            (1 - c * q) ** n for c, n in zip(each[1:], causes[1:])
        )

    def exactly(n, x, lines=size):
        """The chance that just ``n`` of so many lines work."""
        return math.comb(lines, n) * mpmath.fsum(
            (-1) ** j * math.comb(lines - n, j) * last(n + j, x) ** groups
            for j in range(lines - n + 1)
        )

    def fails(x):
        return mpmath.fsum(exactly(n, x) for n in range(k))

    def given_failed(x):
        """The chance that it has failed where a given part has: a cause may
        have failed that one, and others with it. But the causes that shocks
        are are parts of the diagram, and the part has failed on its own."""
        if outside:
            return mpmath.fsum(exactly(n, x, size - 1) for n in range(k))
        return mpmath.fsum(
            exactly(n, x) * (size - n) / size for n in range(k)
        ) / (1 - last(1, x))

    names = [[f"{x}{i}" for i in range(size)] for x in "ab"[:groups]]
    lines = [*zip(*names)]
    lives = {name: life for of in names for name in of}
    given = [CCFGroup(of, model) for of in names]
    gates = {f"line {i}": ("or", [*line]) for i, line in enumerate(lines)}
    gates["top"] = ("vote", size - k + 1, [*gates])
    asked = {
        "NonRepairableRBD.": NonRepairableRBD(
            [e for line in lines for e in pairwise(("s", *line, "t"))],
            lives,
            k={"t": k},
            ccf_groups=given,
        ),
    }
    if not outside:
        asked["FaultTree."] = FaultTree(gates, lives, ccf_groups=given)
    with mpmath.workdps(80):
        x = [mpmath.mpf(float(at)) for at in t]
        right = [fails(at) for at in x]
        works = floats(1 - chance for chance in right)
        density = floats(at * mpmath.diff(fails, at) for at in x)
        raised = floats(
            given_failed(at) / chance for at, chance in zip(x, right)
        )
        right = floats(right)
    for said, each_of in asked.items():
        said += "{} of a large group"
        yield Answer(
            said.format("ff"), functools.partial(each_of.ff, t), right
        )
        yield Answer(
            said.format("sf"), functools.partial(each_of.sf, t), works
        )
        yield Answer(
            said.format("df"), lambda one=each_of: t * one.df(t), density
        )
        if groups == 1:
            yield Answer(
                said.format("risk_achievement_worth"),
                rows(["a0"], each_of.risk_achievement_worth, t),
                [raised],
            )


@problem("closed form: a sum of exponential times of different rates")
def warm_spares_alike():
    """One of four alike units runs and three wait, failing half as fast or
    a fifth: each failure leaves one fewer to fail next."""
    rate, count = 1e-3, 4
    unit = exponential(rate)
    t = np.array([10.0, 500.0, 3000.0, 10_000.0])
    for idle in 0.5, 0.2:
        model = StandbyModel([unit] * count, dormancy_factor=idle)
        each = [rate * (1 + idle * waiting) for waiting in range(count)]
        # In partial fractions, in 40 digits, as they cancel.
        with mpmath.workdps(40):
            left = [
                float(
                    mpmath.fsum(
                        mpmath.exp(-mpmath.mpf(a) * x)
                        * mpmath.fprod(
                            mpmath.mpf(b) / (mpmath.mpf(b) - a)
                            for b in each
                            if b != a
                        )
                        for a in each
                    )
                )
                for x in t.tolist()
            ]
        yield Answer("StandbyModel.sf", functools.partial(model.sf, t), left)
        yield Answer("StandbyModel.mean", model.mean, sum(1 / a for a in each))


@problem("closed form: integrals of exponentials")
def whose_failure_it_is():
    """Two alike pumps in parallel that a shared cause fails together at
    times, and their power supply: which of the two brings the system down,
    by some times and ever; and lifetimes drawn."""
    a, c, beta = 1e-3, 2e-4, 0.1
    given = {"a": exponential(a), "b": exponential(a), "c": exponential(c)}
    group = CCFGroup(["a", "b"], BetaFactor(beta, basis="rate"))
    asked = {
        "NonRepairableRBD.": NonRepairableRBD(
            [("s", "c"), ("c", "a"), ("c", "b"), ("a", "t"), ("b", "t")],
            given,
            ccf_groups=[group],
        ),
        "FaultTree.": FaultTree(
            {"top": ("or", ["both", "c"]), "both": ("and", ["a", "b"])},
            given,
            ccf_groups=[group],
        ),
    }
    # Either pump lasts to t with chance 2 exp(-a t) - exp(-(2 - beta) a t).
    terms = (2.0, a), (-1.0, (2 - beta) * a)

    def by(t, weight):
        """The integral to ``t`` of the terms weighed, the supply up."""
        return sum(
            weight(x, rate) * -np.expm1(-(rate + c) * t) / (rate + c)
            for x, rate in terms
        )

    t = np.array([1.0, 500.0, 5000.0])
    for said, each in asked.items():
        for when_, x in ((t, t), (None, 1e9)):
            pair = by(x, lambda w, rate: w * rate)
            supply = by(x, lambda w, rate: w * c)
            yield Answer(
                said + "barlow_proschan_importance common cause",
                rows(
                    [("a", "b"), "c"], each.barlow_proschan_importance, when_
                ),
                np.array([pair, supply]) / (pair + supply),
            )
    size = 20_000
    lasts = sum(w * np.exp(-(rate + c) * t[1:]) for w, rate in terms)
    lifetimes = functools.cache(
        lambda: asked["NonRepairableRBD."].random(size, seed=1)
    )
    yield Answer(
        "NonRepairableRBD.random common cause",
        lambda: [np.mean(lifetimes() > x) for x in t[1:]],
        lasts,
        standard_error=np.sqrt(lasts * (1 - lasts) / size),
    )


# How sure the numbers are.


@problem("closed form: the variance of a product of functions of each input")
def whose_uncertainty_by_draws():
    """Two parts in series whose rates may be anything between two: how much
    of the reliability's variance goes once each is known, from draws. Their
    error is what 24 runs apart show."""
    x, ranges = 1000.0, {"a": (1e-4, 9e-4), "b": (1e-4, 21e-4)}
    asked = NonRepairableRBD(
        SERIES, {n: exponential(sum(r) / 2) for n, r in ranges.items()}
    )
    known = {
        n: {"failure_rate": st.uniform(low, high - low)}
        for n, (low, high) in ranges.items()
    }
    mean, square = {}, {}
    for n, (low, high) in ranges.items():
        u, v = low * x, high * x
        mean[n] = (math.exp(-u) - math.exp(-v)) / (v - u)
        square[n] = (math.exp(-2 * u) - math.exp(-2 * v)) / (v - u) / 2
    whole = math.prod(square.values()) - math.prod(mean.values()) ** 2
    alone = {n: square[n] - mean[n] ** 2 for n in ranges}
    first = [
        alone[n] * mean[o] ** 2 / whole for n, o in (("a", "b"), ("b", "a"))
    ]
    total = [alone[n] * square[o] / whole for n, o in (("a", "b"), ("b", "a"))]

    @functools.cache
    def runs():
        return [
            asked.uncertainty_importance(
                x, known, method="sobol", n_draws=500, seed=seed
            )
            for seed in range(24)
        ]

    for field, right in ("first_order", first), ("total", total):

        def each(field=field):
            return np.array(
                [
                    [float(getattr(run, field)[n]) for n in "ab"]
                    for run in runs()
                ]
            )

        yield Answer(
            f"NonRepairableRBD.uncertainty_importance sobol {field}",
            lambda each=each: each().mean(0),
            right,
            standard_error=lambda _, each=each: each().std(0, ddof=1)
            / math.sqrt(24),
        )


@problem("closed form: the log-odds of two rates, each log-normal")
def a_margin_on_record():
    """A strength and a stress, exponential, each fitted to its own number of
    tests: the ends of the reliability's interval. A rate fitted to ``n`` of
    them is drawn log-normal, its logarithm's deviation ``1 / sqrt(n)``."""
    counts, means = (100, 60), (1000.0, 100.0)
    fitted = []
    for n, mean in zip(counts, means):
        lives = -np.log1p(-(np.arange(n) + 0.5) / n)
        fitted.append(surv.Exponential.fit(mean * lives / lives.mean()))
    spread, draws = math.sqrt(sum(1 / n for n in counts)), 4_000
    found = functools.cache(
        lambda: stress_strength(
            *fitted, uncertainty="fit", n_draws=draws, confidence=0.8, seed=1
        )
    )
    odds = math.log(means[0] / means[1])
    for name, share in ("lower", 0.1), ("upper", 0.9):
        z = st.norm.ppf(share)
        right = 1 / (1 + math.exp(-(odds + spread * z)))
        error = math.sqrt(share * (1 - share) / draws) / st.norm.pdf(z)
        yield Answer(
            f"stress_strength {name}",
            lambda name=name: getattr(found(), name),
            right,
            standard_error=error * spread * right * (1 - right),
        )


@problem("closed form: exponential against exponential, by share")
def a_strength_that_never_gives():
    """A strength of which some never give way, whatever the stress, and
    some have none to begin with, against the largest of three stresses:
    drawn, and worked out."""
    never, none, strength, stress, loads = 0.1, 0.05, 200.0, 50.0, 3
    given = exponential(1 / strength, lfp_p=1 - never, f0=none)
    ratio, size = stress / strength, 20_000
    lasts = math.prod(k / (k + ratio) for k in range(1, loads + 1))
    right = never + (1 - never - none) * lasts
    ask = functools.partial(
        stress_strength, given, exponential(1 / stress), n_loads=loads
    )
    yield Answer(
        "stress_strength reliability", lambda: ask().reliability, right
    )

    def simulated():
        try:
            found = ask(method="simulate", mc_samples=size, seed=1)
        except ValueError:
            return math.nan
        return found.reliability

    yield Answer(
        "stress_strength reliability",
        simulated,
        right,
        standard_error=math.sqrt(right * (1 - right) / size),
    )


@problem("closed form: the scatter of an exponential life and of a count")
def how_sure_it_says_it_is():
    """The standard errors that simulated results come with: a mean life's,
    a mission's reliability's and a number of missions'. Too large a one
    would hide any miss."""
    rate, hours, size, count = 1e-3, 300.0, 20_000, 10
    alone = NonRepairableRBD(
        [("s", "a"), ("a", "t")], {"a": exponential(rate)}
    )
    flight = PhasedMission([("flight", hours, alone)])
    works = math.exp(-rate * hours)
    spread = math.sqrt(works * (1 - works))
    programme = MissionProgramme(flight, 1, count, per=5000.0)
    # How far the scatter of so many is off, itself, by the fourth moment
    # of one: 9 for an exponential life, and so on.
    fourth = (1 - 3 * spread**2) / spread**2
    for result, ask, right, moment in (
        (
            "NonRepairableRBD.mean_time_to_failure_interval",
            lambda: alone.mean_time_to_failure_interval(
                size, seed=1
            ).standard_error,
            1 / rate,
            9.0,
        ),
        (
            "PhasedMission.reliability_interval",
            lambda: flight.reliability_interval(size, seed=1).standard_error,
            spread,
            fourth,
        ),
        (
            "MissionProgramme.simulate completed",
            lambda: programme.simulate(
                5000.0, mc_samples=size, seed=1
            ).standard_errors["completed"],
            spread * math.sqrt(count),
            3 + (fourth - 3) / count,
        ),
    ):
        right /= math.sqrt(size)
        yield Answer(
            result + " standard error",
            ask,
            right,
            standard_error=right * math.sqrt((moment - 1) / size) / 2,
        )


# Fault trees and event trees.


@problem("closed form: one fails before the other since the last test")
def an_order_that_tests_find():
    """A guard and the hazard it is for, both failing unseen until a test
    of both, which puts them right at once: the chance that the hazard is
    there and the guard failed before it, simulated."""
    guard, hazard, every, size = 1 / 300, 1 / 200, 100.0, 20_000

    def tested(rate):
        return {
            "reliability": exponential(rate),
            "repairability": "instant",
            "inspection": {"interval": every},
        }

    tree = FaultTree(
        {"harm": ("pand", ["guard", "hazard"])},
        {"guard": tested(guard), "hazard": tested(hazard)},
    )
    since = np.array([90.0, 60.0, 99.0])
    both = guard + hazard
    right = guard / both * -np.expm1(-both * since) + np.exp(
        -hazard * since
    ) * np.expm1(-guard * since)
    yield Answer(
        "FaultTree.top_event_probability tested",
        lambda: tree.top_event_probability(
            since + [0.0, every, 2 * every],
            method="simulate",
            mc_samples=size,
            seed=1,
        ),
        right,
        standard_error=np.sqrt(right * (1 - right) / size),
    )


@problem("closed form: the pump's own share of the time, by chance")
def a_backup_that_may_be_dead():
    """A pump that is repaired, and a backup whose turn comes when the pump
    first fails and that is then dead for good, or never fails, by chance:
    how much of the time, late, both are down in that order."""
    fails, mends, dead = 1 / 100, 1 / 10, 0.3
    tree = FaultTree(
        {"no flow": ("seq", ["pump", "backup"])},
        {
            "pump": {
                "reliability": exponential(fails),
                "repairability": exponential(mends),
            },
            "backup": dead,
        },
    )
    often = dead * fails * mends / (fails + mends)
    yield Answer(
        "FaultTree.mean_unavailability",
        lambda: tree.mean_unavailability(),
        often / mends,
    )
    yield Answer(
        "FaultTree.system_failure_frequency",
        lambda: tree.system_failure_frequency(),
        often,
    )


@drawn("closed forms: integrals of exponentials, and those dead at 0 apart")
def dead_from_the_start_in_order(rng):
    """Two events of constant rates, some of each occurred from the start,
    under a gate that minds their order and as a unit and its cold spare:
    two at one instant are in order."""
    a, b = rates = 10 ** rng.uniform(-4, -2, 2)
    dead = [float(d) for d in rng.uniform(0.05, 0.5, 2)]
    events = {n: exponential(r, f0=d) for n, r, d in zip("ab", rates, dead)}
    t = 10 ** rng.uniform(1, 4, 4)
    first, second = -np.expm1(-a * t), -np.expm1(-b * t)
    alive = [1 - d for d in dead]
    # Neither from the start: the first fails at s, and the second later.
    later = a / (a + b) * -np.expm1(-(a + b) * t) - (1 - second) * first
    in_order = dead[0] * (dead[1] + alive[1] * second)
    in_order += math.prod(alive) * later
    # One after the other, the spare new when the first fails.
    both = 1 - (b * np.exp(-a * t) - a * np.exp(-b * t)) / (b - a)
    in_turn = dead[0] * (dead[1] + alive[1] * second)
    in_turn += alive[0] * (dead[1] * first + alive[1] * both)
    for gate, right in (
        (("pand", ["a", "b"]), in_order),
        (("spare", ["a", "b"]), in_turn),
    ):
        tree = FaultTree({"top": gate}, events)
        yield Answer(f"FaultTree.ff {gate[0]}", lambda x=tree: x.ff(t), right)
        yield Answer(
            f"FaultTree.sf {gate[0]}", lambda x=tree: x.sf(t), 1 - right
        )


@drawn(fault_trees.CHAIN)
def common_causes_repaired(rng):
    """Five repaired events, two to four of them alike with causes that fail
    several of these at once: every gate at a time, and what rests on a
    member and on another event."""
    tree, size = fault_trees.a_tree(rng, 5), int(rng.integers(2, 5))
    members = [str(m) for m in rng.choice(tree.parts, size, replace=False)]
    model, causes = shared.a_model(rng, members)
    fails = {event: 1 / shared.a_mean(rng) for event in tree.parts}
    mended = {e: rate / 10 ** rng.uniform(-3, 0) for e, rate in fails.items()}
    one = members[0]
    fails |= dict.fromkeys(members, fails[one])
    mended |= dict.fromkeys(members, mended[one])
    struck = [(share * fails[one], some) for share, some in causes]
    struck += [(fails[e], (e,)) for e in tree.parts if e not in members]
    units = parts.Crewed(
        tuple(tree.parts), tuple(struck), mended, None, rates=fails
    )
    system = fault_trees.Under(tree, [units], 1 / 64)
    asked = tree.given(
        units.specs(system.step), ccf_groups=[CCFGroup(members, model)]
    )
    steps = system_results.late_times(rng, 20_000, system.step)
    at, t = system.chain().follow(steps, system.step), steps * system.step

    def chance(holds):
        """The chance of the states whose events down ``holds`` of."""
        return at.probability(
            lambda s: holds({*tree.parts} - {*units.up(s[0])})
        )

    yield Answer(
        "FaultTree.gate_probabilities common cause",
        rows(tree.gates, asked.gate_probabilities, t),
        [chance(functools.partial(tree.occurs, gate)) for gate in tree.gates],
    )
    top = chance(functools.partial(tree.occurs, "top"))
    some = [one, *(e for e in tree.parts if e not in members)][:2]
    worth, critical, size_ = [], [], []
    for event in some:
        own = chance(lambda down: event in down)
        both = chance(lambda down: event in down and tree.occurs("top", down))
        other = chance(
            lambda down: event not in down and tree.occurs("top", down)
        )
        rest = chance(lambda down: event not in down)
        worth.append(both / own / top)
        critical.append((both / own - other / rest) * own / top)
        size_.append((both / own + other / rest) * own / top)
    yield Answer(
        "FaultTree.risk_achievement_worth common cause",
        rows(some, asked.risk_achievement_worth, t),
        worth,
    )
    yield Answer(
        "FaultTree.criticality_importance common cause",
        rows(some, asked.criticality_importance, t),
        critical,
        size=size_,
    )


@drawn("every state of the events counted, each life's formula written out")
def outcomes_over_time(rng):
    """Headings that share events of any lives: how often each outcome is
    reached by some times, what rests on each event then, and what the
    outcomes cost, counted in lives and in money."""
    formulas = [event_trees.a_formula(rng, list("abcd")) for _ in range(2)]
    paths = event_trees.paths_over(rng, 2)
    each = {e: a_life(rng) for e in event_trees.events_of(formulas)}
    t = drawn_times(rng, max(life.mean for life in each.values()), 3, 1e-2, 10)
    chances = {
        e: tuple(
            np.array([Fraction(float(x)) for x in by(t)])
            for by in (life.lasts, life.fails)
        )
        for e, life in each.items()
    }

    def reached(**held):
        """How often each outcome is, the events ``held`` as they are."""
        counted = event_trees.counted(formulas, paths, {**chances, **held})
        return {
            o: np.asarray(x, float) * np.ones(len(t))
            for o, x in event_trees.by_outcome(counted, paths).items()
        }

    right, rate = reached(), 0.25
    prices = {
        o: {"lives": float(i), "money": float(10 ** rng.uniform(0, 3))}
        for i, o in enumerate(right, 1)
    }
    tree = EventTree(
        rate,
        [
            (
                f"H{i}",
                event_trees.fault_tree(
                    f, {e: life.model() for e, life in each.items()}
                ),
            )
            for i, f in enumerate(formulas)
        ],
        paths,
        prices,
    )
    yield Answer(
        "EventTree.outcome_frequencies over time",
        rows(right, lambda: tree.outcome_frequencies(t).frequencies),
        [rate * x for x in right.values()],
    )
    for of in "lives", "money":
        yield Answer(
            f"EventTree.expected_consequence {of}",
            lambda of=of: tree.expected_consequence(t, of=of).total,
            rate * sum(prices[o][of] * x for o, x in right.items()),
        )
        dearest = max(price[of] for price in prices.values())
        yield Answer(
            f"EventTree.exceedance_frequencies {of}",
            lambda of=of, x=dearest: tree.exceedance_frequencies(t, of=of).at(
                x
            ),
            rate
            * sum(x for o, x in right.items() if prices[o][of] >= dearest),
        )
    outcome = str(rng.choice([*right]))
    whole = right[outcome]
    if (whole < 1e-12).any():
        return
    one, none = (
        {e: reached(**{e: (1 - sure, sure)})[outcome] for e in each}
        for sure in (Fraction(1), Fraction(0))
    )
    q = {e: life.fails(t) for e, life in each.items()}
    worth = {e: one[e] - none[e] for e in each}
    size = np.array([one[e] + none[e] for e in each])
    chance = np.array([*q.values()])
    for name, value, by in (
        ("birnbaum_importance", [rate * w for w in worth.values()], rate),
        ("risk_achievement_worth", [one[e] / whole for e in each], None),
        (
            "criticality_importance",
            [worth[e] * q[e] / whole for e in each],
            chance / whole,
        ),
        (
            "improvement_potential",
            [rate * worth[e] * q[e] for e in each],
            rate * chance,
        ),
    ):
        yield Answer(
            f"EventTree.{name} over time",
            rows(each, getattr(tree, name), outcome, t),
            value,
            size=None if by is None else by * size,
        )


@problem("by hand: nothing changes what always happens")
def what_always_happens():
    """An event tree whose one heading nobody asks: every start of it is
    seen, whatever the alarm does."""
    tree = EventTree(0.2, [("alarm", 0.1)], {(None,): "seen"})
    yield Answer(
        "EventTree.outcome_frequencies",
        tree.outcome_frequencies().frequencies["seen"],
        0.2,
    )
    for name, right in (
        ("birnbaum_importance", 0.0),
        ("risk_achievement_worth", 1.0),
        ("risk_reduction_worth", 1.0),
    ):
        given = getattr(tree, name)("seen")
        yield Answer(f"EventTree.{name}", [*given.values()], right)


# Networks.


@drawn("every state of the links and nodes counted, and its least cut")
def capacities_drawn(rng):
    """What a network can carry, estimated from the states drawn."""
    joined = networks.a_network(rng, most=6, two=True)
    most = networks.some_capacities(rng, joined)
    lives = {part: a_life(rng) for part in joined.parts}
    system, size = System(joined, lives), 4_000
    network = joined.given(models(system), capacity=most)
    t = np.array(
        [
            system.failed_by(
                system.fails(0.0)
                + 0.3 * (1 - system.never - system.fails(0.0))
            )
        ]
    )
    right = defaultdict(float)
    weights = system.counted.weights(*system.at(t))
    for row, chance in zip(system.counted.up, weights):
        up = itertools.compress(joined.parts, row)
        right[joined.carries(up, most)] += float(chance[0])

    def found():
        said = network.capacity_distribution(
            t, method="simulate", mc_samples=size, seed=1
        )
        given = dict(zip(said.levels, said.probabilities[:, 0]))
        return [given.get(level, 0.0) for level in right]

    chances = np.array([*right.values()])
    yield Answer(
        "Network.capacity_distribution",
        found,
        chances,
        standard_error=np.sqrt(
            np.maximum(chances * (1 - chances), 10 / size) / size
        ),
    )


@problem("closed form: averages of exponentials over the tests' interval")
def two_tested_lines():
    """Two lines from one node to another, each failing unseen until a test
    of both, which puts them right at once: how much of the time both, one
    and neither carry, in the long run; and what an array and a number of a
    time give."""
    rates, every = np.array([1 / 1000, 1 / 300]), 400.0
    network = Network(
        {
            n: (
                "x",
                "y",
                {
                    "reliability": exponential(rate),
                    "repairability": "instant",
                    "inspection": {"interval": every},
                },
            )
            for n, rate in zip("ab", rates)
        },
        "x",
        "y",
        capacity={"a": 10.0, "b": 5.0},
    )

    def mean(rate):
        return -math.expm1(-rate * every) / (rate * every)

    a, b = map(mean, rates)
    both = mean(rates.sum())
    yield Answer(
        "Network.capacity_distribution tested",
        lambda: network.capacity_distribution().probabilities,
        [1 - a - b + both, b - both, a - both, both],
    )


@problem("closed form: a node that fails and is repaired, before a sure link")
def a_source_that_fails():
    """A station that feeds one line, which hardly ever fails: how long they
    are joined for, played out."""
    fails, mends, hours, size = 1 / 200, 1 / 50, 2000.0, 2_000

    def unit(rate, repair):
        return {
            "reliability": exponential(rate),
            "repairability": exponential(repair),
        }

    network = Network(
        {"line": ("x", "y", unit(1e-7, 1.0))},
        "x",
        "y",
        nodes={"x": unit(fails, mends)},
    )
    whole = fails + mends
    down = fails / whole * (1 + math.expm1(-whole * hours) / (whole * hours))
    played = functools.cache(
        lambda: network.availability(hours, mc_samples=size, seed=1)
    )
    yield Answer(
        "Network.availability source",
        lambda: played().sample_mean_availability,
        1 - down,
        standard_error=lambda _: np.std(played().uptimes)
        / hours
        / math.sqrt(size),
    )


# Missions and programmes.


@problem("closed form: one life on the combined clock of hours and starts")
def used_harder_then_less():
    """A pump that ages by its hours and its starts, through phases that
    start it more and less often."""
    scale, shape, worth = 9000.0, 1.5, 20.0
    life = surv.WeibullEquivalence.from_params(
        [scale, shape, worth], clocks=("hours", "starts")
    )
    lengths, often = [336.0, 1824.0, 500.0], [0.25, 1 / 12, 1.0]
    at = [life.at_usage(rate) for rate in often]
    diagram = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": at[0]})
    mission = PhasedMission.from_diagram(
        diagram,
        [
            MissionPhase(j, hours, blocks={"a": BlockSetting(model=model)})
            for j, (hours, model) in enumerate(zip(lengths, at))
        ],
    )
    worn = np.cumsum([x * (1 + worth * r) for x, r in zip(lengths, often)])
    left = np.exp(-((worn / scale) ** shape))
    yield Answer("PhasedMission.reliability", mission.reliability, left[-1])
    yield Answer(
        "PhasedMission.reliability_over_time",
        lambda: mission.reliability_over_time(np.cumsum(lengths)[:-1]),
        left[:-1],
    )


@drawn("closed form: each cause's share of the hazard of every demand")
def called_on_together(rng):
    """Two alike breakers, one of them enough, that phases call on so many
    times, and whose failures a cause they share brings about at times."""
    chance, beta = float(10 ** rng.uniform(-3, -1)), float(
        rng.uniform(0.05, 0.5)
    )
    lengths = rng.uniform(1, 10, 3)
    calls = [int(n) for n in rng.integers(1, 10, 3)]
    unit = surv.FixedEventProbability.from_params(chance)
    if rng.random() < 0.5:
        unit = exponential(-math.log1p(-chance))
    mission = PhasedMission.from_diagram(
        NonRepairableRBD(PARALLEL, {"a": unit, "b": unit}),
        [
            MissionPhase(j, float(x), demands={"a": n, "b": n})
            for j, (x, n) in enumerate(zip(lengths, calls))
        ],
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(beta, basis="rate"))],
    )
    used = -math.log1p(-chance) * np.cumsum(calls)
    alone = -np.expm1(-(1 - beta) * used)
    fails = alone**2 * np.exp(-beta * used) - np.expm1(-beta * used)
    yield Answer(
        "PhasedMission.unreliability", mission.unreliability, fails[-1]
    )
    yield Answer(
        "PhasedMission.phase_failure_probabilities",
        rows(range(3), mission.phase_failure_probabilities),
        np.diff(fails, prepend=0.0),
    )


@drawn("every state followed (chain.Chain), its rules from the guide")
def spares_that_stand_down(rng):
    """A pump, or a drive and either of two others that it drives, all three
    on standby and any of them failing to start: where all start one is not
    needed, and it starts again for certain."""
    mean, steps = 1000 * math.exp(rng.uniform(-1, 1)), 64
    step = mean * 10 ** rng.uniform(-1, 0.5) / steps
    rates = {n: math.exp(rng.uniform(-2, 2)) / mean for n in "abcd"}
    idle = {n: float(rng.choice([0.0, 1.0])) for n in "bcd"}
    starts = {n: float(rng.uniform(0.5, 1)) for n in "bcd"}

    def works(up):
        return "a" in up or "d" in up and bool({"b", "c"} & up)

    sets = {"a": Set("working", rates["a"])}
    sets |= {n: Set("standby", rates[n], starts[n], idle[n]) for n in "bcd"}
    right = Followed(
        [Stepped("run", steps, works, sets)], dict.fromkeys("abcd", 1), step
    ).fails.sum()
    diagram = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("s", "c"), ("b", "d"), ("c", "d")]
        + [("a", "t"), ("d", "t")],
        {n: exponential(rate) for n, rate in rates.items()},
    )
    blocks = {
        n: BlockSetting(
            state="standby",
            start_probability=starts[n],
            dormancy_factor=idle[n],
        )
        for n in "bcd"
    }
    mission = PhasedMission.from_diagram(
        diagram, [MissionPhase("run", steps * step, blocks=blocks)]
    )
    yield Answer("PhasedMission.unreliability", mission.unreliability, right)
    size = 20_000
    yield Answer(
        "PhasedMission.unreliability",
        lambda: mission.unreliability(
            method="simulate", mc_samples=size, seed=1
        ),
        right,
        standard_error=math.sqrt(max(right * (1 - right), 10 / size) / size),
    )


@problem("closed form: the first phase that calls on it finds it dead")
def dead_until_it_is_called_on():
    """A starter that may be dead on arrival, on a mission whose first phase
    does not call on it."""
    dead, each, size = 0.2, 0.01, 20_000
    unit = exponential(-math.log1p(-each), f0=dead)
    mission = PhasedMission.from_diagram(
        NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit}),
        [
            MissionPhase("taxi", 1.0, demands={"a": 0}),
            MissionPhase("out", 2.0, demands={"a": 3}),
            MissionPhase("back", 2.0, demands={"a": 2}),
        ],
    )
    left = (1 - dead) * (1 - each) ** np.array([3, 5])
    right = np.array([0.0, 1 - left[0], left[0] - left[1]])
    names = "taxi", "out", "back"
    yield Answer(
        "PhasedMission.phase_failure_probabilities",
        rows(names, mission.phase_failure_probabilities),
        right,
    )
    yield Answer(
        "PhasedMission.phase_failure_probabilities",
        rows(
            names,
            mission.phase_failure_probabilities,
            method="simulate",
            mc_samples=size,
            seed=1,
        ),
        right,
        standard_error=np.sqrt(
            np.maximum(right * (1 - right), 10 / size) / size
        ),
    )


@problem("closed form: a unit that is new for every mission")
def a_repair_that_just_fits():
    """A pump repaired between flights in all the time that there is, or in
    a little more: always back for the next flight, or for the one after."""
    hours, window, rate, count, size = 4.0, 8.0, 0.05, 6, 20_000
    q = -math.expm1(-rate * hours)
    alone = NonRepairableRBD(
        [("s", "a"), ("a", "t")], {"a": exponential(rate)}
    )
    flight = PhasedMission([("flight", hours, alone)])

    def completed(late):
        """How many flights succeed, and how likely each number is: one
        that fails is the last but ``late`` for a while."""
        found = {0: {0: 1.0}}  # by the next flight, then by the number
        for n in range(count):
            for done, chance in found.pop(n, {}).items():
                for after, more, share in ((1, 1, 1 - q), (1 + late, 0, q)):
                    then = found.setdefault(min(n + after, count), {})
                    then[done + more] = (
                        then.get(done + more, 0.0) + chance * share
                    )
        numbers, chances = zip(*found[count].items())
        return np.array(numbers), np.array(chances)

    for takes, late in (window, 0), (1.5 * window, 1):
        campaign = Campaign(
            [
                Leg(
                    "leg",
                    flight,
                    count=count,
                    every=hours + window,
                    spares=False,
                    repair_time=takes,
                )
            ],
            {"one": {}},
        )
        numbers, chances = completed(late)
        right = numbers @ chances
        if takes == window:
            yield Answer(
                "Campaign.missions_completed",
                campaign.missions_completed().completed["one"],
                right,
            )
        yield Answer(
            "Campaign.missions_completed",
            lambda campaign=campaign: campaign.missions_completed(
                method="simulate", mc_samples=size, seed=1
            ).completed["one"],
            right,
            standard_error=math.sqrt((numbers**2 @ chances - right**2) / size),
        )


@drawn("every number of the members that fail counted, by the crews' queue")
def a_queue_for_the_crews(rng):
    """Up to five members that fly at once, each failing with one chance,
    and too few crews to repair them all at once."""
    members, crews = int(rng.integers(3, 6)), int(rng.integers(1, 3))
    q, takes, size = float(rng.uniform(0.2, 0.8)), 7.0, 10_000
    unit = surv.FixedEventProbability.from_params(q)
    flight = PhasedMission(
        [
            (
                "flight",
                2.0,
                NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit}),
            )
        ]
    )
    programme = MissionProgramme(
        flight,
        members,
        [1.0] * members + [18.0] * members,
        repair_time=takes,
        repair_crews=crews,
    )
    # They land at 3, so the n-th to be repaired is ready at
    # 3 + 7 ceil(n / crews): by 18 with two in turn, and else it misses the
    # second flight, whose repairs are after the end asked about.
    end, unfit, flown = 20.0, 0.0, 0.0
    for failed in range(members + 1):
        share = math.comb(members, failed) * q**failed
        share *= (1 - q) ** (members - failed)
        ready = [
            3 + takes * math.ceil(n / crews) for n in range(1, failed + 1)
        ]
        unfit += share * sum(min(r, end) - 3 for r in ready)
        flown += share * (members - sum(r > 18 for r in ready))
    found = functools.cache(
        lambda: programme.simulate(end, mc_samples=size, seed=1)
    )
    for name, right in (
        ("flown", members + flown),
        ("fit_share", 1 - unfit / (members * end)),
    ):
        yield Answer(
            f"MissionProgramme.simulate {name} crews",
            lambda name=name: getattr(found(), name),
            right,
            standard_error=lambda _, name=name: max(
                float(found().standard_errors[name]), 10**0.5 / size
            ),
        )


@problem("by hand: one more mission is flown for each spare that is held")
def as_many_spares_as_it_takes():
    """Parts that every mission uses up and that cannot be ordered: the
    least number of them on which just so many of 100 missions are flown,
    of one part, and of two at different prices of which each is needed."""
    for lives in {"a": 1.0}, {"a": 1.0, "b": 1.5}:
        flight = PhasedMission(
            [
                (
                    "flight",
                    2.0,
                    # The mission goes on until the last of them fails, so
                    # that each is used up on every one.
                    NonRepairableRBD(
                        [edge for n in lives for edge in (("s", n), (n, "t"))],
                        {
                            n: surv.ExactEventTime.from_params(life)
                            for n, life in lives.items()
                        },
                    ),
                )
            ]
        )
        programme = MissionProgramme(
            flight, 1, [10.0 * n for n in range(100)], lead_time=math.inf
        )
        costs = {"a": 3.0, "b": 1.0}
        for target, spares in (0.9, 89), (0.505, 50), (0.03, 2):
            stock = functools.cache(
                lambda programme=programme, target=target, lives=lives: (
                    programme.spares_stock(
                        1000.0,
                        flown=target,
                        prices={n: costs[n] for n in lives},
                        mc_samples=10,
                        seed=1,
                    ).stock
                )
            )
            yield Answer(
                "MissionProgramme.spares_stock stock",
                lambda stock=stock, lives=lives: [stock()[n] for n in lives],
                [spares] * len(lives),
            )


@problem("counting: how many of the lives drawn are over, by gaps and maxima")
def lives_drawn_of_spares():
    """Lives drawn of spares two at a time, of hot ones that may never fail
    and of ones used in turn, alone and in a diagram."""
    size, a, p = 4_000, 1e-3, 0.8
    t = np.array([200.0, 700.0, 1_500.0, 3_000.0])
    unit = surv.Exponential.from_params([a])

    def gaps(n, rate):
        """The chance that ``n`` failures at ``rate`` have come by ``t``."""
        return st.gamma.cdf(t, n, scale=1 / rate)

    # Two of four run: it ends at the third failure, or at the first after
    # which the switch fails.
    sure = gaps(3, 2 * a)
    unsure = (
        (1 - p) * gaps(1, 2 * a) + p * (1 - p) * gaps(2, 2 * a) + p**2 * sure
    )
    scales, never = (500.0, 900.0, 2_000.0), 0.3
    hot = [
        surv.Weibull.from_params([scale, 2.0], lfp_p=1 - never)
        for scale in scales
    ]
    every = np.prod(
        [(1 - never) * -np.expm1(-((t / scale) ** 2)) for scale in scales],
        axis=0,
    )
    for said, model, over in (
        ("StandbyModel", StandbyModel([unit] * 4, k=2), sure),
        (
            "StandbyModel",
            StandbyModel([unit] * 4, k=2, switching_probability=p),
            unsure,
        ),
        ("StandbyModel", StandbyModel(hot, dormancy_factor=1.0), every),
        ("RepeatedStandbyNode", RepeatedStandbyNode(unit, 3), gaps(3, a)),
    ):
        alone = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": model})
        for name, ask in (
            (said, functools.partial(model.random, size, seed=1)),
            (
                "NonRepairableRBD",
                functools.partial(alone.random, size, seed=2),
            ),
        ):
            yield Answer(
                name + ".random",
                lambda ask=ask: np.mean(np.asarray(ask()) <= t[:, None], 1),
                over,
                standard_error=np.sqrt(over * (1 - over) / size),
            )
    # Each of an antithetic pair is a life like any other, and the two are
    # over together less often than two apart.
    pair = NonRepairableRBD(PARALLEL, {"a": unit, "b": unit})
    over = (-np.expm1(-a * t)) ** 2
    yield Answer(
        "NonRepairableRBD.random",
        lambda: np.mean(
            pair.random(size, seed=3, antithetic=True) <= t[:, None], 1
        ),
        over,
        standard_error=np.sqrt(over * (1 - over) / size),
    )


@drawn("counting: every number of each that the money buys")
def bought_within_a_budget(rng):
    """How many of each of three parts in series to fit, for a budget and
    for a target, one of them of two kinds that may be mixed."""
    t = float(rng.uniform(50, 300))
    rates = rng.uniform(5e-4, 3e-3, 4)
    costs = rng.uniform(1, 4, 4)
    fails = -np.expm1(-rates * t)
    lives = [surv.Exponential.from_params([rate]) for rate in rates]
    system = NonRepairableRBD(
        [*SERIES[:2], ("b", "c"), ("c", "t")], dict(zip("abc", lives))
    )
    prices = {
        "a": float(costs[0]),
        "b": float(costs[1]),
        "c": [
            ComponentOption(kind, lives[i], float(costs[i]))
            for kind, i in (("one", 2), ("other", 3))
        ],
    }
    designs = []
    for a, b, one, other in itertools.product(range(1, 9), repeat=4):
        for kinds in (one, other), (one, 0), (0, other):
            count = np.array([a, b, *kinds])
            down = fails**count
            designs.append(
                (
                    float(count @ costs),
                    (1 - down[0]) * (1 - down[1]) * (1 - down[2] * down[3]),
                    0 in kinds,
                )
            )
    spend, works, alike = map(np.array, zip(*designs))
    budget, target = float(rng.uniform(12, 22)), 0.97
    for mixing in True, False:
        allowed = alike | mixing
        best = works[allowed & (spend <= budget)].max()
        yield Answer(
            "NonRepairableRBD.allocate_redundancy reliability",
            lambda mixing=mixing: system.allocate_redundancy(
                prices, budget=budget, t=t, max_units=8, mixing=mixing
            ).reliability,
            best,
            size=1 - best,
        )
        yield Answer(
            "NonRepairableRBD.allocate_redundancy cost",
            lambda mixing=mixing: system.allocate_redundancy(
                prices, target=target, t=t, max_units=8, mixing=mixing
            ).cost,
            spend[allowed & (works >= target)].min(),
        )


# Safety functions.


@drawn(
    "each formula of the guide written out, the published ones IEC 61508-6's"
)
def simplified_trips(rng):
    """The simplified formulas' spurious trips, and the down times that they
    take, for every vote they are given for."""
    undetected, detected, safe = safety_functions.drawn_rates(rng, 3)
    repair, after = safety_functions.drawn_repairs(rng, 2)
    beta_safe = float(rng.uniform(0, 0.3))
    every, dangerous = safety_functions.YEAR, undetected + detected
    unit = SafetyChannel(
        undetected,
        detected,
        safe,
        repair=repair,
        undetected_repair=after,
        proof_test_interval=every,
    )
    for k, n in (1, 1), (1, 2), (2, 2), (2, 3), (1, 3):
        found = SafetyFunction(
            dict.fromkeys(range(n), unit), k, beta_safe=beta_safe
        ).simplified_formulas()
        # Any k of them trip it, the last while the others are in repair.
        own = safe * (1 - beta_safe) if k > 1 else safe
        trips = math.comb(n, k) * k * own**k * repair ** (k - 1)
        yield Answer(
            "SafetyFunction.simplified_formulas spurious_trip_rate",
            found.spurious_trip_rate,
            trips + (beta_safe * safe if k > 1 else 0.0),
        )
        yield Answer(
            "SafetyFunction.simplified_formulas down_times",
            found.down_times,
            [
                (undetected * (every / (j + 1) + after) + detected * repair)
                / dangerous
                for j in range(1, n - k + 2)
            ],
        )


@drawn("a chain of every state of the channels (chain.py)")
def causes_over_votes_of_votes(rng):
    """Two pairs of channels, a vote of each pair and one of the two, or a
    vote of all four, whose detected failures too have a cause that all four
    share."""
    inner, outer = (int(k) for k in rng.integers(1, 3, 2))
    detected, safe = safety_functions.drawn_rates(rng, 2, most=1.0)
    (repair,) = safety_functions.drawn_repairs(rng, 1)
    beta, beta_safe = (float(b) for b in rng.uniform(0.02, 0.3, 2))
    unit = SafetyChannel(
        0.0,
        detected,
        safe,
        repair=repair,
        proof_test_interval=safety_functions.YEAR,
    )
    k, causes = int(rng.integers(1, 5)), dict(
        beta_detected=beta, beta_safe=beta_safe
    )

    def paired(up):
        pairs = sum(up[:2]) >= inner, sum(up[2:]) >= inner
        return sum(pairs) >= outer

    for acts, function in (
        (
            paired,
            SafetyFunction.vote(
                outer,
                SafetyFunction({"a1": unit, "a2": unit}, inner),
                SafetyFunction({"b1": unit, "b2": unit}, inner),
                **causes,
            ),
        ),
        (
            lambda up: sum(up) >= k,
            SafetyFunction(dict.fromkeys(range(4), unit), k, **causes),
        ),
    ):

        def followed(rate, share, works):
            part = safety_functions.Part("one", (1 - share) * rate, repair)
            return safety_functions.followed(
                [part] * 4, works, [(range(4), share * rate)]
            ).long_run()

        right = followed(detected, beta, acts)
        yield Answer("SafetyFunction.pfd_avg", function.pfd_avg, right["down"])
        yield Answer("SafetyFunction.pfh", function.pfh, right["failures"])
        # It trips once the channels that have tripped are enough to act.
        trips = followed(
            safe,
            beta_safe,
            lambda up, acts=acts: not acts([not u for u in up]),
        )
        yield Answer(
            "SafetyFunction.spurious_trip_rate",
            function.spurious_trip_rate,
            trips["failures"],
        )


# What is asked by its options, and what no other problem reaches.


@drawn("counting every state of the parts, each life's formula written out")
def drawn_as_a_tree(rng):
    """The fault tree that a diagram makes, modules, votes and all: the
    probability of its top event is the diagram's of having failed."""
    system, rbd = a_system(rng, fewest=2, most=6)
    t = drawn_times(rng, system.longest)
    tree = FaultTree.from_rbd(rbd)
    yield Answer("FaultTree.ff", lambda: tree.ff(t), system.fails(t))
    yield Answer("FaultTree.sf", lambda: tree.sf(t), system.works(t))


@problem("closed forms, at the numbers that the levers are set to")
def levers_set():
    """A tree, a network, a mission and a safety function with some of
    their numbers set anew."""
    a, b, t = 3e-4, 7e-4, 500.0
    lives = {n: surv.Exponential.from_params([1.0]) for n in "ab"}
    rates = {("a", "failure_rate"): a, ("b", "failure_rate"): b}
    either = -math.expm1(-(a + b) * t)
    tree = FaultTree({"top": ("or", ["a", "b"])}, lives)
    yield Answer("FaultTree.ff", lambda: tree.with_levers(rates).ff(t), either)
    network = Network(
        {"a": ("s", "m", lives["a"]), "b": ("m", "t", lives["b"])}, "s", "t"
    )
    yield Answer(
        "Network.ff", lambda: network.with_levers(rates).ff(t), either
    )
    rbd = NonRepairableRBD(SERIES, lives)
    mission = PhasedMission([("out", 1.0, rbd), ("back", 2.0, rbd)])
    longer = {**rates, (None, "phase.out.duration"): t - 2.0}
    yield Answer(
        "PhasedMission.unreliability",
        lambda: mission.with_levers(longer).unreliability(),
        either,
    )
    # A failure waits for the next test, and is then repaired at once.
    every = 4_000.0
    channel = SafetyChannel(1.0, repair="instant", proof_test_interval=1.0)
    function = SafetyFunction({"one": channel}, 1)
    set_to = {
        ("one", "dangerous_undetected"): a,
        ("one", "proof_test_interval"): every,
    }
    yield Answer(
        "SafetyFunction.pfd_avg",
        lambda: function.with_levers(set_to).pfd_avg(),
        1 + math.expm1(-a * every) / (a * every),
    )


@problem("the closed form of a pair, integrated over what beta may be")
def how_common_the_cause_is():
    """Two parts of which either will do, and that a shared cause fails, how
    often known only to a range."""
    rate, t, low, high = 1e-3, 400.0, 0.02, 0.4
    unit = surv.Exponential.from_params([rate])
    group = CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))
    pair = NonRepairableRBD(
        PARALLEL, {"a": unit, "b": unit}, ccf_groups=[group]
    )

    def works(beta):
        own = -np.expm1(-(1 - beta) * rate * t)
        return np.exp(-beta * rate * t) * (1 - own**2)

    draws = 2_000
    found = functools.cache(
        lambda: pair.sf_uncertainty(
            t,
            {group: {"beta": surv.Uniform.from_params([low, high])}},
            n_draws=draws,
            seed=1,
        )
    )
    said = "NonRepairableRBD.sf_uncertainty "
    yield Answer(said + "nominal", lambda: found().nominal, works(0.1))
    whole = area(lambda beta: works(beta), [low, high]) / (high - low)
    yield Answer(
        said + "mean",
        lambda: found().mean,
        whole,
        standard_error=lambda _: found().std / math.sqrt(draws),
    )


@problem("counting: when the parts still up last join the two ends")
def too_meshed():
    """The lifetime of a diagram whose decision diagram would take more
    steps than it is allowed, its parts of lives known beforehand."""
    rng, layers, wide = np.random.default_rng(5), 5, 5
    names = [[f"{i}-{j}" for j in range(wide)] for i in range(layers)]
    edges = [("s", n) for n in names[0]] + [(n, "t") for n in names[-1]]
    for before, after in zip(names, names[1:]):
        # Each is fed by the one before it, and by some of the others.
        edges += [
            (a, b)
            for i, a in enumerate(before)
            for j, b in enumerate(after)
            if i == j or rng.random() < 0.6
        ]
    named = [n for layer in names for n in layer]
    with mock.patch.object(bdd, "STEP_LIMIT", 200):
        for order in (rng.permutation(len(named)) for _ in range(4)):
            fails = {n: 1.0 + float(x) for n, x in zip(named, order)}

            def joined(x, fails=fails):
                """Whether those up just after ``x`` join the ends."""
                ahead, seen = ["s"], {"s"}
                while ahead:
                    at = ahead.pop()
                    for a, b in edges:
                        if a == at and b not in seen and fails.get(b, 99) > x:
                            seen.add(b)
                            ahead.append(b)
                return "t" in seen

            rbd = NonRepairableRBD(
                edges,
                {
                    n: surv.ExactEventTime.from_params(x)
                    for n, x in fails.items()
                },
            )
            yield Answer(
                "NonRepairableRBD.random",
                rbd.random(3, seed=1),
                next(x for x in sorted(fails.values()) if not joined(x)),
            )


@problem("closed forms: a pair's mean life, and a normal's quantiles")
def asked_with_options():
    """A mean life drawn in antithetic pairs, until it is close enough and
    by several processes, with an interval as sure as is asked; and an
    unreliability of one in a hundred million by each of its methods."""
    unit = surv.Weibull.from_params([1_000.0, 2.0])
    rbd = NonRepairableRBD(PARALLEL, {"a": unit, "b": unit})
    mean = 1_000 * math.gamma(1.5) * (2 - math.sqrt(0.5))
    asked = rbd.mean_time_to_failure_interval
    said = "NonRepairableRBD.mean_time_to_failure_interval"
    for options in (
        {"mc_samples": 4_000, "antithetic": True},
        {"mc_samples": 1_000, "tolerance": 10.0, "max_samples": 40_000},
        {"mc_samples": 4_000, "n_jobs": 1},
        {"mc_samples": 4_000, "confidence": 0.8},
    ):
        found = asked(seed=1, **options)
        yield Answer(
            said,
            found.estimate,
            mean,
            standard_error=found.standard_error,
        )
        sure = options.get("confidence", 0.95)
        yield Answer(
            said + " bounds",
            [found.lower, found.upper],
            found.estimate
            + st.norm.ppf([(1 - sure) / 2, (1 + sure) / 2])
            * found.standard_error,
        )
        if "tolerance" in options:
            yield Answer(
                said + " tolerance",
                float(found.upper - found.estimate <= 10.0),
                1.0,
            )
    x = 1_000 * math.sqrt(-math.log1p(-1e-4))  # when each has failed by 1e-4
    for method in "auto", "cross_entropy", "subset":
        found = rbd.unreliability_interval(x, method=method, seed=1)
        yield Answer(
            "NonRepairableRBD.unreliability_interval",
            found.estimate,
            1e-8,
            standard_error=found.standard_error,
        )


@drawn("every state followed (chain.Chain), and counted in the long run")
def carried_with_common_causes(rng):
    """Three repaired units of which a shared cause fails two or all, any
    two of them needed or one beside a pair: what they carry in the long
    run, and each one's importance."""
    names, size = ["a", "b", "c"], int(rng.integers(2, 4))
    alike, beta = names[:size], float(rng.uniform(0.01, 0.4))
    fails = dict.fromkeys(names, 10 ** rng.uniform(-4, -2))
    mends = {n: fails["a"] * 10 ** rng.uniform(0, 4) for n in names}
    mends |= dict.fromkeys(alike, mends["a"])
    fails["c"] *= 1.0 if "c" in alike else float(rng.uniform(0.2, 5))
    needs = int(rng.integers(1, 3))

    def moves(up):
        for i, name in enumerate(names):
            own = 1 - beta if name in alike else 1.0
            rate = fails[name] * own if up[i] else mends[name]
            yield rate, (*up[:i], not up[i], *up[i + 1 :]), {}
        yield beta * fails["a"], (*(False,) * size, *up[size:]), {}

    ever = Chain({(True,) * 3: 1.0}, moves).long_run()
    carries = dict(zip(names, 10.0 * rng.integers(1, 6, 3)))
    rbd = RepairableRBD(
        [*(("s", n) for n in names), *((n, "v") for n in names), ("v", "t")],
        {
            n: {
                "reliability": surv.Exponential.from_params([fails[n]]),
                "repairability": surv.Exponential.from_params([mends[n]]),
            }
            for n in names
        }
        | {"v": PerfectReliability},
        k={"v": needs},
        capacity=carries,
        ccf_groups=[CCFGroup(alike, BetaFactor(beta))],
    )

    def chance(holds):
        return math.fsum(ever[up] for up in ever if holds(up))

    def through(up):
        """What it carries: nothing while too few of them work."""
        most = sum(c for c, on in zip(carries.values(), up) if on)
        return most if sum(up) >= needs else 0.0

    demand = float(rng.uniform(1, sum(carries.values())))
    flow = functools.cache(rbd.capacity_distribution)
    said = "RepairableRBD.capacity_distribution "
    yield Answer(
        said + "meets",
        lambda: flow().meets(demand),
        chance(lambda up: through(up) >= demand),
    )
    yield Answer(
        said + "mean",
        lambda: flow().mean,
        math.fsum(ever[up] * through(up) for up in ever),
    )
    down = chance(lambda up: sum(up) < needs)
    cuts = [*itertools.combinations(range(3), 4 - needs)]
    given = []
    for i in range(3):
        each = [
            chance(lambda up, on=on: up[i] == on and sum(up) < needs)
            / chance(lambda up, on=on: up[i] == on)
            for on in (False, True)
        ]
        mine = [cut for cut in cuts if i in cut]
        failed = [[not any(up[j] for j in cut) for cut in mine] for up in ever]
        chances = [*ever.values()]
        given.append(
            (
                each[0] - each[1],
                math.fsum(p for p, has in zip(chances, failed) if any(has))
                / down,
                math.fsum(p * sum(has) for p, has in zip(chances, failed))
                / down,
            )
        )
    for ask, right in zip(
        (
            rbd.birnbaum_importance,
            rbd.fussell_vesely,
            functools.partial(rbd.fussell_vesely, method="rare_event"),
        ),
        zip(*given),
    ):
        name = getattr(ask, "func", ask).__name__
        yield Answer("RepairableRBD." + name, rows(names, ask), right)


@problem(
    "closed form: e^-H, H the hazard of its life from one age to the other"
)
def guaranteed_until_it_is_old():
    """A block that cannot fail for the first two to three of its mean
    lives, and then can."""
    life = surv.Weibull.from_params([100.0, 4.0])
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life})
    for sure in 200.0, 250.0, 300.0:
        mission = PhasedMission.from_diagram(
            rbd,
            [
                MissionPhase("test", sure, blocks={"a": "guaranteed"}),
                MissionPhase("fly", 1.0),
            ],
        )
        spent = ((sure + 1) / 100) ** 4 - (sure / 100) ** 4
        yield Answer(
            "PhasedMission.reliability", mission.reliability, math.exp(-spent)
        )
        yield Answer(
            "PhasedMission.unreliability",
            mission.unreliability,
            -math.expm1(-spent),
        )
