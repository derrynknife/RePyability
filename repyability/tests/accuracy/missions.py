"""Missions through phases, against every phase that each part can fail in."""

import functools
import itertools
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import surpyval as surv

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    BlockSetting,
    Campaign,
    CCFGroup,
    Leg,
    MissionPhase,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RegressionNode,
    Shocks,
)
from repyability.tests.accuracy.diagrams import (
    built,
    by_name,
    ends_of_ranges,
    rows,
    simulated,
    table,
)
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.fleets import Fleet, Flying
from repyability.tests.accuracy.flown import (
    Followed,
    Mission,
    Phase,
    Set,
    Shared,
    Stepped,
    Use,
    chance_of_failing,
)
from repyability.tests.accuracy.lives import drawn_again
from repyability.tests.accuracy.repairable import TAKES
from repyability.tests.accuracy.standard import (
    SMALLEST,
    Answer,
    drawn,
    often,
    problem,
    within,
)
from repyability.tests.accuracy.unrepaired import (
    Diagram,
    Life,
    a_diagram,
    a_life,
    shared_shares,
    slopes_beside,
)

HOW = "every phase each part can fail in counted, each a formula"
SAID = "PhasedMission."

#: The missions that ``PhasedMission`` plays if it is not told how many.
PLAYED = 10_000


def model_of(life):
    """The model of a life, or of a chance of failing."""
    if life.at_once + life.never == 1:
        return surv.FixedEventProbability.from_params(life.at_once)
    return life.model()


@dataclass
class Plan:
    """A mission drawn: each phase's length and diagram, over parts of the
    ``lives`` given."""

    lives: Dict[str, Life]
    lasting: List[float]
    diagrams: List[Diagram]

    def mission(self) -> Mission:
        return Mission(
            [
                Phase(
                    f"phase {j}",
                    lasting,
                    diagram.works,
                    {
                        part: Use(life, lasting)
                        for part, life in self.lives.items()
                    },
                )
                for j, (lasting, diagram) in enumerate(
                    zip(self.lasting, self.diagrams)
                )
            ]
        )

    def given(self, **options) -> PhasedMission:
        models = {part: model_of(life) for part, life in self.lives.items()}
        return PhasedMission(
            [
                (
                    f"phase {j}",
                    lasting,
                    built(
                        diagram, {part: models[part] for part in diagram.parts}
                    ),
                )
                for j, (lasting, diagram) in enumerate(
                    zip(self.lasting, self.diagrams)
                )
            ],
            **options,
        )


def some_lengths(rng, count, longest) -> List[float]:
    """The lengths of ``count`` phases of a mission, from a millionth of the
    ``longest`` mean life to five of them in all; now and then a phase of no
    length, for a check."""
    whole = longest * 10 ** rng.uniform(-6, 2)
    parts = rng.dirichlet(np.full(count, 0.7)) + 1e-4
    checks = rng.random(count) < 0.1
    if checks.all():
        checks[:] = False
    return [0.0 if c else float(whole * p) for c, p in zip(checks, parts)]


def renamed(diagram: Diagram, names) -> Diagram:
    """The ``diagram`` with ``names`` for its parts."""
    called = dict(zip(diagram.parts, names))
    return replace(
        diagram,
        parts=[*names],
        edges=[(called.get(a, a), called.get(b, b)) for a, b in diagram.edges],
    )


def first_used(diagrams) -> List[str]:
    """The parts of the ``diagrams`` in the order that the edges name them."""
    edges = [edge for diagram in diagrams for edge in diagram.edges]
    named = dict.fromkeys(n for edge in edges for n in edge)
    return [n for n in named if any(n in d.parts for d in diagrams)]


def how_many(rng, most):
    """How many parts and phases, for few enough ways to fail."""
    phases = int(rng.integers(1, 6))
    parts = int(rng.integers(1, most + 1))
    while (phases + 1) ** parts > 5_000:
        parts -= 1
    return parts, phases


def a_plan(rng, most=6, chances=0.1) -> Plan:
    """A mission of a diagram a phase, each over some of the parts, which
    are now and then the chance of failing at the start."""
    count, phases = how_many(rng, most)
    names = [f"c{i + 1}" for i in range(count)]
    mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    diagrams = []
    for _ in range(phases):
        some = rng.choice(names, int(rng.integers(1, count + 1)), False)
        diagrams.append(
            renamed(a_diagram(rng, len(some)), [str(name) for name in some])
        )
    used = {name for diagram in diagrams for name in diagram.parts}
    lives = {
        name: (
            chance_of_failing(float(10 ** rng.uniform(-6, -0.5)))
            if rng.random() < chances
            else a_life(rng, mean * math.exp(rng.uniform(-1, 1)))
        )
        for name in names
        if name in used
    }
    lengths = some_lengths(rng, phases, mean)
    return Plan(lives, lengths, diagrams)


def compared(rng, mission: Mission, given: PhasedMission, mean=True, run=True):
    """What a mission says of its success and of when it fails; its mean
    time to failure if ``mean``, and how long it runs if ``run`` (the
    dearest to work out)."""
    chances = mission.chances()
    works, fails = mission.result(chances)
    yield Answer(SAID + "reliability", given.reliability, works)
    yield Answer(SAID + "unreliability", given.unreliability, fails)
    names = [phase.name for phase in mission.phases]
    yield Answer(
        SAID + "phase_failure_probabilities",
        rows(names, given.phase_failure_probabilities),
        mission.failing(),
    )
    inside = [j for j, phase in enumerate(mission.phases) if phase.lasting]
    t = np.array(
        [
            mission.starts[j] + mission.phases[j].lasting * share
            for j, share in zip(
                rng.choice(inside, 5), 10 ** rng.uniform(-3, 0, 5)
            )
        ]
    )
    t = np.sort(np.r_[t, mission.starts[-1]])
    yield Answer(
        SAID + "reliability_over_time",
        lambda: given.reliability_over_time(t),
        mission.works(t),
    )
    # A time at which a phase starts belongs to it.
    ends = np.array([phase.end for phase in given.phases[:-1]])
    if ends.size:
        yield Answer(
            SAID + "reliability_over_time as a phase starts",
            lambda: given.reliability_over_time(ends),
            mission.works(mission.starts[1:-1]),
        )
    if run:
        yield Answer(
            SAID + "expected_mission_time",
            given.expected_mission_time,
            mission.runs,
        )
    if fails < SMALLEST:
        return
    yield in_one(mission, given, t)
    yield Answer(SAID + "df", lambda: t * given.df(t), t * mission.density(t))
    # Not where it has no limit: a part's first use, or 0 itself.
    starts = np.array(mission.starts[1:-1])
    later = np.array([t > 0 and mission.smooth(t) for t in starts], bool)
    if later.any():
        yield Answer(
            SAID + "df as a phase starts",
            lambda: ends[later] * given.df(ends[later]),
            (ends * mission.density(starts))[later],
        )
    if mean:
        yield Answer(
            SAID + "mean_time_to_failure",
            given.mean_time_to_failure,
            mission.failed_at,
        )
    few = math.exp(rng.uniform(math.log(SMALLEST), math.log(fails)))
    shares = np.r_[few, fails * 10 ** rng.uniform(-3, 0, 4)]
    yield Answer(
        SAID + "bx_life",
        lambda: given.bx_life(100 * shares),
        [mission.failed_by(share) for share in shares],
    )


def in_one(mission: Mission, given: PhasedMission, t) -> Answer:
    """What a mission's summary says of its success and of each phase."""
    works, fails = mission.result(mission.chances())
    failing = mission.failing()
    # What still goes as each phase begins, and at the end: added up from the
    # end, so that few keep their digits.
    left = np.cumsum(np.r_[works, failing[::-1]])[::-1]
    # A phase that hardly any reach, or fail in, is not asked for.
    some = (left[:-1] > 1e-9) & (failing > SMALLEST)

    def said():
        found = given.summary(t)
        return np.r_[
            found.reliability,
            found.unreliability,
            found.reliability_over_time,
            np.array(
                [
                    (
                        phase.failure_probability,
                        phase.share,
                        phase.conditional_failure,
                        phase.reliability_at_end,
                    )
                    for phase in found.phases
                ]
            )[some].ravel(),
        ]

    each = [failing, failing / fails, failing / left[:-1], left[1:]]
    return Answer(
        SAID + "summary",
        said,
        np.r_[
            left[-1], fails, mission.works(t), np.array(each).T[some].ravel()
        ],
    )


MA = (
    "published: Y. Ma and K. S. Trivedi (1999), 'An algorithm for "
    "reliability analysis of phased-mission systems', Reliability "
    "Engineering and System Safety 66, "
)


@problem(MA + "Tables 3 and 6 (pp. 164 and 168)")
def three_orders():
    """Three parts and three phases of ten hours: one that needs them all,
    one that needs A and either of the others, and one that needs any."""
    parts = {name: surv.Exponential.from_params([1e-4]) for name in "ABC"}
    ends = [("s", "A"), ("A", "B"), ("A", "C"), ("B", "t"), ("C", "t")]
    needs = {
        "X": [("s", "A"), ("A", "B"), ("B", "C"), ("C", "t")],
        "Y": ends,
        "Z": [("s", n) for n in "ABC"] + [(n, "t") for n in "ABC"],
    }

    def mission(order):
        return PhasedMission(
            [(n, 10.0, NonRepairableRBD(needs[n], parts)) for n in order]
        )

    yxz = mission("YXZ")
    for name, given, right in (
        ("unreliability", mission("Y").unreliability(), 1.00049817e-3),
        # As the second phase starts, and as the third does.
        (
            "reliability_over_time",
            1 - yxz.reliability_over_time([10.0, 20.0]),
            [2.99550450e-3, 5.98203595e-3],
        ),
        ("unreliability", mission("XYZ").unreliability(), 3.99300865e-3),
    ):
        yield Answer(SAID + name, given, right)


@problem(MA + "Fig. 16 and Tables 5 and 6 (pp. 167 to 169)")
def distributed_computer():
    """Processors, buses and memories whose rates of failing and votes are
    each phase's own, one bus idle in the second and four parts idle until
    the last."""
    votes = {"P": "abc", "Q": "abcd", "M": "ab", "R": "abc"}
    groups = list(votes)
    edges = [
        (before, group + unit)
        for before, group in zip(["s", *groups], groups)
        for unit in votes[group]
    ]
    edges += [(g + unit, g) for g in groups for unit in votes[g]]
    edges.append(("R", "t"))
    one = surv.Exponential.from_params([1.0])
    units = {g + unit: one for g in groups for unit in votes[g]}
    diagram = NonRepairableRBD(
        edges,
        {**units, **dict.fromkeys(groups, PerfectReliability)},
        k={"P": 2, "Q": 3, "M": 1, "R": 2},
    )
    phases_ = []
    for name, lasting, k, rates in (
        ("A", 2.0, 3, {"P": 110, "Q": 120, "M": 14}),
        # Two of three buses, the fourth idle and so taken as working.
        ("B", 8.0, 3, {"Q": 310, "M": 5.1}),
        ("C", 9.0, 2, {"Q": 220, "M": 4.1}),
        ("D", 12.0, 3, {"Q": 37, "M": 22, "R": 140}),
    ):
        blocks = {}
        for unit in units:
            rate = 0 if (name, unit) == ("B", "Qd") else rates.get(unit[0], 0)
            blocks[unit] = BlockSetting(
                state="working" if rate else "not_needed",
                model=surv.Exponential.from_params([rate * 1e-6 or 1e-25]),
            )
        phases_.append(MissionPhase(name, lasting, blocks, {"Q": k}))
    given = PhasedMission.from_diagram(diagram, phases_)
    yield Answer(SAID + "unreliability", given.unreliability, 0.127960793e-3)


@problem("closed forms of two units, one on standby or both repaired")
def two_units():
    """Two units of one failure rate: the second on standby, that may fail
    to start; and either of them enough, each repaired as it fails."""
    rate, starts, mends = 1e-3, 0.9, 0.05
    unit = surv.Exponential.from_params([rate])
    diagram = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )
    spare = BlockSetting(state="standby", start_probability=starts)
    for x in rate * np.array([1.0, 500.0, 5000.0]):
        t = float(x / rate)
        given = PhasedMission.from_diagram(
            diagram, [MissionPhase("run", t, {"b": spare})]
        )
        yield Answer(
            SAID + "unreliability",
            given.unreliability,
            1 - math.exp(-x) * (1 + starts * x),
        )
        fix = surv.Exponential.from_params([mends])
        given = PhasedMission(
            [("run", t, diagram)], repairability={"a": fix, "b": fix}
        )
        with mpmath.workdps(40):
            total = mpmath.mpf(3 * rate + mends)
            root = mpmath.sqrt(total**2 - 8 * mpmath.mpf(rate) ** 2)
            slow, fast = (total - root) / 2, (total + root) / 2
            left = fast * mpmath.exp(-slow * t) - slow * mpmath.exp(-fast * t)
            right = float(1 - left / root)
        yield Answer(SAID + "unreliability", given.unreliability, right)


@drawn(HOW)
def phases(rng):
    """Up to five phases, each with a diagram of its own."""
    plan = a_plan(rng)
    mission, given = plan.mission(), plan.given()
    yield from compared(rng, mission, given)
    names = [phase.name for phase in mission.phases]
    cuts = {
        frozenset((part, names[j]) for part, j in cut) for cut in mission.cuts
    }
    yield Answer(
        SAID + "minimal_cut_sets",
        lambda: float({*given.minimal_cut_sets()} == cuts),
        1.0,
    )


def measures(mission: Mission, given: PhasedMission):
    """Every measure of a part's importance over a mission."""
    names, chances = mission.names, mission.chances()
    outcomes, none = mission.outcomes(mission.last), mission.last + 1
    works, fails = mission.result(chances)
    one: Dict[str, Any] = {name: {} for name in names}
    for name in names:
        first, found = mission.parts[name].first, one[name]

        def worth(by, against, name=name):
            """The chance that failing in ``by``, not ``against``, decides
            it."""
            decided = outcomes.decided(name, by, against)
            return float(outcomes.total(chances, decided, (name,))[0])

        share = chances[name][:, 0]
        found["birnbaum"] = worth(none, first)
        found["up"] = math.fsum(
            share[j] * worth(none, j) for j in range(first, none)
        )
        found["down"] = math.fsum(
            share[j] * worth(j, first) for j in range(first + 1, none + 1)
        )
        held = mission.held(chances, failed=[name])
        found["raw"] = mission.result(held)[1] / fails
        held = mission.held(chances, works=[name])
        left = mission.result(held)[1]
        found["rrw"] = fails / left if left else math.inf
        found["falls"] = mission.failing(chances=held)
        found["cuts"] = mission.named_in_cuts(name)

    def of(key):
        return np.array([one[name][key] for name in names])

    right = {
        ("birnbaum_importance", ()): of("birnbaum"),
        ("improvement_potential", ()): of("up"),
        ("risk_achievement_worth", ()): of("raw"),
        ("risk_reduction_worth", ()): of("rrw"),
        ("criticality_importance", ()): of("up") / fails,
        # (None, where it cannot succeed: not asked below.)
        ("criticality_importance", (("kind", "success"),)): of("down")
        / (works or math.nan),
        ("fussell_vesely", ()): of("cuts")[:, 0] / fails,
        ("fussell_vesely", (("method", "rare_event"),)): of("cuts")[:, 1]
        / fails,
    }
    for change, kind, moved in (
        ("uniform", "failure", of("birnbaum")),
        ("proportional", "failure", of("up")),
        ("proportional", "success", of("down")),
    ):
        if moved.sum() > SMALLEST:
            options = (("change", change), ("kind", kind))
            right["differential_importance", options] = moved / moved.sum()
    for (method, options), values in right.items():
        if not works and ("kind", "success") in options:
            continue  # a share of nothing
        yield Answer(
            " ".join([SAID + method, *(str(v) for _, v in options)]),
            rows(names, getattr(given, method), **dict(options)),
            values,
        )
    base = mission.failing()
    phases_ = [phase.name for phase in mission.phases]
    yield Answer(
        SAID + "failure_drivers falls",
        lambda: [
            [given.failure_drivers().falls[name][p] for p in phases_]
            for name in names
        ],
        base - of("falls"),
        size=base + of("falls"),
    )
    yield Answer(
        SAID + "failure_drivers totals",
        rows(names, lambda: given.failure_drivers().totals),
        of("up"),
    )


@drawn(HOW)
def importances(rng):
    """Every measure of a part's importance over the mission."""
    plan = a_plan(rng, most=5)
    mission, given = plan.mission(), plan.given()
    if mission.result(mission.chances())[1] < SMALLEST:
        return
    each = [*measures(mission, given)]
    yield from each
    yield from table(SAID, given, plan.lives, mission.names, each)
    yield pairs(mission, given)
    yield structural(mission, given, mission.names)


def structural(mission: Mission, given: PhasedMission, names) -> Answer:
    """The importance of the parts named with no life looked at: each as
    likely to fail in any phase that it can as in none, a cause that several
    share never striking."""
    even = {}
    for name, part in mission.parts.items():
        can = [name in names and not use.sure for use in part.uses]
        even[name] = (np.array([*can, True]) / (sum(can) + 1))[:, None]
    outcomes = mission.outcomes(mission.last)
    right = []
    for name in names:
        first = mission.parts[name].first
        decided = outcomes.decided(name, mission.last + 1, first)
        right.append(outcomes.total(even, decided, (name,))[0])
    return Answer(
        SAID + "structural_importance",
        rows(names, given.structural_importance),
        right,
    )


def pairs(mission: Mission, given: PhasedMission) -> Answer:
    """The joint importance of each two parts."""
    outcomes, chances = mission.outcomes(mission.last), mission.chances()
    through = (outcomes.ends > mission.last).astype(int)
    none, right, size = mission.last + 1, {}, {}
    for i, a in enumerate(mission.names):
        for b in mission.names[:i]:
            no_a = outcomes.moved(a, mission.parts[a].first)
            no_b = outcomes.moved(b, mission.parts[b].first)
            net = through - through[no_a] - through[no_b] + through[no_a[no_b]]
            both = np.logical_and(
                *(
                    outcomes.fails_in[:, mission.names.index(name)] == none
                    for name in (a, b)
                )
            )
            up, down = (
                float(outcomes.total(chances, both & (net == s), (a, b))[0])
                for s in (1, -1)
            )
            right[frozenset((a, b))] = up - down
            size[frozenset((a, b))] = up + down

    def found():
        pairs = given.joint_importance()
        return {frozenset(pair): value for pair, value in pairs.items()}

    return Answer(
        SAID + "joint_importance",
        rows(right, found),
        [*right.values()],
        size=[*size.values()],
    )


@drawn(HOW)
@drawn_again
def causes_of_failure(rng):
    """Which part's failing, within the phases, fails the mission."""
    plan = a_plan(rng, most=4)
    yield from causes(rng, plan.mission(), plan.given())


def causes(rng, mission: Mission, given: PhasedMission):
    """Each part's share of the failures within the phases, by the end and
    by a time drawn."""
    if mission.result(mission.chances())[1] < SMALLEST:
        return
    for x in None, mission.lasts * float(rng.uniform(0.1, 0.9)):
        ways = mission.caused(x)
        if ways.sum() > SMALLEST:
            yield Answer(
                SAID + "barlow_proschan_importance",
                rows(mission.names, given.barlow_proschan_importance, x),
                ways / ways.sum(),
            )


@drawn(HOW)
def numbers_moved(rng):
    """How the reliability moves with each number of a life and with each
    phase's length, and what a range of it does."""
    plan = a_plan(rng, most=4, chances=0.0)
    mission, given = plan.mission(), plan.given()
    if mission.result(mission.chances())[1] < SMALLEST:
        return
    ends = np.array(mission.starts[1:])
    named, right, sizes = [], [], []
    for name, life in plan.lives.items():
        for number in life.names:
            named.append((name, number))
            size = 1.0 if number == "mu" else life.number(number)
            slope = size * life.slope(number, ends)
            right.append(mission.slopes(name, slope))
            sizes.append(size)
    for j, phase in enumerate(mission.phases):
        named.append((None, f"phase.{phase.name}.duration"))
        after = np.arange(len(ends)) >= j
        slope = {
            name: -phase.lasting * np.where(after, life.density(ends), 0.0)
            for name, life in plan.lives.items()
        }
        right.append(
            sum(mission.slopes(name, slope[name]) for name in plan.lives)
        )
        sizes.append(phase.lasting)
    found = rows(named, by_name(given.parameter_sensitivity))
    yield Answer(
        SAID + "parameter_sensitivity",
        lambda: np.array(sizes) * found(),
        right,
        size=slopes_beside(right, min(mission.result(mission.chances()))),
    )
    moved = given.tornado().rows
    lasts = {
        f"phase.{phase.name}.duration": phase.lasting
        for phase in mission.phases
    }
    yield ends_of_ranges(
        SAID,
        moved,
        # (One of nothing is not moved.)
        {each: size for each, size in zip(named, sizes) if size},
        lambda name, number: (
            lasts[number] if name is None else plan.lives[name].number(number)
        ),
    )
    for end in "low", "high":
        values = []
        for row in moved:
            to = getattr(row, end)
            if row.key is None:
                j = [f"phase.{p.name}.duration" for p in mission.phases].index(
                    row.name
                )
                lasting = [*plan.lasting]
                lasting[j] = to
                changed = replace(plan, lasting=lasting)
            else:
                life = plan.lives[row.key].moved(row.name, to)
                changed = replace(plan, lives={**plan.lives, row.key: life})
            other = changed.mission()
            values.append(other.result(other.chances())[0])
        yield Answer(
            SAID + "tornado",
            [getattr(row, f"value_{end}") for row in moved],
            values,
        )


@functools.cache
def fitted(kind):
    """A regression model on one covariate, for its numbers to be set."""
    rng = np.random.default_rng(1)
    x, z = 1000 * rng.weibull(2.0, 40), rng.uniform(0, 1, (40, 1))
    return getattr(surv, kind).fit(x=x, Z=z)


class Block:
    """A block of the one diagram that phases set: its ``model``, and how
    each phase uses it (``uses``) and is told to (``blocks``,
    ``demands``). An age on its model is ``clock`` times as long on the
    life of its uses."""

    def __init__(self, rng, name, lengths, mean, kind=""):
        self.uses: List[Use] = []
        self.blocks: List[Dict[str, BlockSetting]] = [{} for _ in lengths]
        self.demands: List[Dict[str, int]] = [{} for _ in lengths]
        self.needed = [True] * len(lengths)
        self.name, self.clock = name, 1.0
        kinds = ["runs"] * 4 + ["at covariates", "on demand", "by the demand"]
        self.kind = kind or str(rng.choice(kinds))
        getattr(self, "_" + self.kind.replace(" ", "_"))(rng, lengths, mean)

    def _runs(self, rng, lengths, mean):
        """A life by the hour: now and then guaranteed, not needed, or on
        another life in a phase."""
        life = a_life(rng, mean)
        self.model = life.model()
        self._told(rng, lengths, life, 0.25, mean)

    def _by_chance(self, rng, lengths, _):
        """A chance of having failed as a phase first runs it: now and then
        guaranteed, or not needed."""
        chance = float(10 ** rng.uniform(-6, -0.5))
        self.model = surv.FixedEventProbability.from_params(chance)
        self._told(rng, lengths, chance_of_failing(chance), 0.0, 1.0)

    def _told(self, rng, lengths, life, changes, mean):
        """What each phase makes of a block of the ``life``, and how often
        it changes that for another."""
        # A block that no phase needs is no part of the mission.
        needs = int(rng.integers(len(lengths)))
        for j, lasting in enumerate(lengths):
            state = str(
                rng.choice(
                    ["working", "guaranteed", "not_needed"], p=(0.6, 0.2, 0.2)
                )
            )
            more = {}
            if j == needs:
                state = "working"
            if rng.random() < changes:
                other = a_life(rng, mean)
                more["model"] = other.model()
            self.uses.append(
                Use(other if more else life, lasting, state == "guaranteed")
            )
            self._set(j, state, more)

    def _set(self, phase, state, more):
        self.needed[phase] = state != "not_needed"
        if state != "working" or more:
            setting = BlockSetting(state=state, **more)
            self.blocks[phase][self.name] = setting

    def _at_covariates(self, rng, lengths, mean):
        """A regression model at the covariate of each phase."""
        kind = str(rng.choice(["WeibullPH", "WeibullAFT"]))
        shape = math.exp(rng.uniform(math.log(0.5), math.log(6.0)))
        life = Life("weibull", (mean / math.gamma(1 + 1 / shape), shape))
        coefficient = float(rng.uniform(-1.5, 1.5))
        model = fitted(kind).with_params([*life.numbers, coefficient])
        own = float(rng.uniform(0, 1))
        self.model = RegressionNode(model, covariates=[own])
        for j, lasting in enumerate(lengths):
            z = own
            if rng.random() < 0.6:
                z = float(rng.uniform(0, 1))
                self._set(j, "working", {"covariates": [z]})
            by = math.exp(coefficient * z)
            if kind == "WeibullAFT" and not j:
                self.clock = by
            self.uses.append(
                Use(life, lasting * by)
                if kind == "WeibullAFT"
                else Use(Shared(life, by), lasting)
            )

    def _on_demand(self, rng, lengths, mean):
        """A chance of failing each time that a phase calls on it."""
        chance = float(10 ** rng.uniform(-6, -1))
        self.model = surv.FixedEventProbability.from_params(chance)
        life = Life("exponential", (-math.log1p(-chance),))
        named = rng.random(len(lengths)) < 0.7
        named[int(rng.integers(len(lengths)))] = True
        for j, calls in enumerate(rng.integers(0, 6, len(lengths))):
            count = int(calls) if named[j] else 0
            if named[j]:
                self.demands[j][self.name] = count
            self.uses.append(Use(life, count, not count, idle=not count))

    def _by_the_demand(self, rng, lengths, mean):
        """A life counted in the times that phases call on it."""
        life = a_life(rng, 10 ** rng.uniform(0.5, 3))
        self.model = life.model()
        for j in range(len(lengths)):
            count = int(rng.integers(0, max(2, 3 * life.mean / len(lengths))))
            self.demands[j][self.name] = count
            self.uses.append(Use(life, count, not count, idle=not count))


def one_diagram(rng, most=5):
    """A mission of one diagram whose phases set its blocks and votes."""
    count, phases = how_many(rng, most)
    diagram = a_diagram(rng, count)
    mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    lengths = some_lengths(rng, phases, mean)
    blocks = {
        name: Block(rng, name, lengths, mean * math.exp(rng.uniform(-1, 1)))
        for name in diagram.parts
    }
    followed, given = set_by_phase(rng, diagram, lengths, blocks)
    return Mission(followed), given


def set_by_phase(rng, diagram, lengths, blocks):
    """The phases of a mission of the ``diagram``, each setting its
    ``blocks`` and now and then its votes, and RePyability's mission."""
    branches = {
        vote: sum(b == vote for _, b in diagram.edges)
        for vote in diagram.votes
    }
    followed, given = [], []
    for j, lasting in enumerate(lengths):
        k = {
            vote: int(rng.integers(1, branches[vote] + 1))
            for vote in diagram.votes
            if rng.random() < 0.4
        }
        needs = replace(diagram, votes={**diagram.votes, **k})
        spared = {name for name in blocks if not blocks[name].needed[j]}
        followed.append(
            Phase(
                f"phase {j}",
                lasting,
                lambda up, needs=needs, spared=spared: needs.works(
                    up | spared
                ),
                {name: block.uses[j] for name, block in blocks.items()},
            )
        )
        given.append(
            MissionPhase(
                f"phase {j}",
                lasting,
                blocks={
                    n: s
                    for b in blocks.values()
                    for n, s in b.blocks[j].items()
                },
                k=k,
                demands={
                    n: c
                    for b in blocks.values()
                    for n, c in b.demands[j].items()
                },
            )
        )
    rbd = built(diagram, {name: blocks[name].model for name in blocks})
    return followed, PhasedMission.from_diagram(rbd, given)


@drawn(HOW)
def one_diagram_set(rng):
    """One diagram, each phase setting its blocks: guaranteed, not needed,
    on another life or at covariates of its own, called on so many times;
    and its votes."""
    mission, given = one_diagram(rng)
    yield from compared(rng, mission, given)


@drawn(HOW)
def importances_set(rng):
    """The importances over a mission whose phases set its blocks."""
    mission, given = one_diagram(rng, most=4)
    if mission.result(mission.chances())[1] < SMALLEST:
        return
    yield from measures(mission, given)
    yield pairs(mission, given)
    yield structural(mission, given, mission.names)


@drawn(HOW)
def common_causes(rng):
    """Parts that causes they share fail together: a share of their own
    rate of failing, or shocks from outside."""
    size = int(rng.integers(2, 4))

    def ways(plan):
        """In how many ways the parts and the causes they share can fail."""
        count = len(plan.lives) + 2**size - size - 1
        return (len(plan.lasting) + 1) ** count

    plan = a_plan(rng, most=4, chances=0.0)
    while len(plan.lives) < size or ways(plan) > 7_000:
        plan = a_plan(rng, most=4, chances=0.0)
    names = list(plan.lives)
    members = [str(m) for m in rng.choice(names, size, replace=False)]
    every = [
        some
        for k in range(1, size + 1)
        for some in itertools.combinations(members, k)
    ]
    lives: Dict[Any, Any] = dict(plan.lives)
    if rng.random() < 0.5:
        rate, lethal = 10 ** rng.uniform(-3, 0, 2) / mean_of(plan)
        fails = float(rng.uniform(0.05, 1.0)) if rng.random() < 0.7 else 1.0
        model = Shocks(rate, fails, lethal)
        for some in every:
            k = len(some)
            each = rate * fails**k * (1 - fails) ** (size - k)
            each += lethal * (k == size)
            if each:
                lives["cause", some] = Life("exponential", (each,))
    else:
        first = plan.lives[members[0]]
        while first.kind == "mixture":
            # Which has no share of its rate.
            first = a_life(rng, first.mean)
        first = replace(first, at_once=0.0)
        plan.lives.update({name: first for name in members})
        kind = str(rng.choice(["beta", "mgl", "alpha"]))
        if kind == "alpha":
            numbers = [float(a) for a in rng.dirichlet(np.ones(size))]
            model = AlphaFactor(numbers, basis="rate")
        else:
            count = 1 if kind == "beta" else size - 1
            numbers = [float(b) for b in rng.uniform(0.01, 0.6, count)]
            of = BetaFactor if kind == "beta" else MGL
            model = of(*numbers, basis="rate")
        shares = shared_shares(kind, numbers, size)
        for some in every:
            name = some[0] if len(some) == 1 else ("cause", some)
            if shares[len(some) - 1]:
                lives[name] = Shared(first, shares[len(some) - 1])
    groups = [CCFGroup(members, model)]
    given = plan.given(ccf_groups=groups)
    # A part is up while neither it nor a cause that fails it has failed.
    mission = Mission(
        [
            Phase(
                f"phase {j}",
                lasting,
                lambda up, diagram=diagram: diagram.works(
                    {
                        name
                        for name in names
                        if all(
                            cause in up
                            for cause in lives
                            if cause == name
                            or cause[0] == "cause"
                            and name in cause[1]
                        )
                    }
                ),
                {name: Use(life, lasting) for name, life in lives.items()},
            )
            for j, (lasting, diagram) in enumerate(
                zip(plan.lasting, plan.diagrams)
            )
        ]
    )
    yield from compared(rng, mission, given, mean=len(lives) < 5)
    if mission.result(mission.chances())[1] > SMALLEST:
        yield from measures(mission, given)
        yield structural(mission, given, names)


def mean_of(plan) -> float:
    """The longest of the parts' mean lives."""
    return max(life.mean for life in plan.lives.values())


FOLLOWED = "every state followed (chain.Chain), its rules from the guide"


def some_steps(rng, count) -> List[int]:
    """The lengths of ``count`` phases in steps of the clock, 64 or so in
    all; now and then a phase of no length."""
    steps = 1 + rng.multinomial(64, rng.dirichlet(np.ones(count)))
    checks = rng.random(count) < 0.1
    return [int(n) for n in np.where(checks & ~checks.all(), 0, steps)]


def a_time(stages, rate):
    """The model of a time of exponential stages one after another."""
    if stages == 1:
        return surv.Exponential.from_params([rate])
    return surv.Gamma.from_params([float(stages), rate])


def with_spares(rng, most=1):
    """A mission of one diagram with blocks on standby, their lives of up to
    ``most`` stages: RePyability's, and how to follow it."""
    count, phases = int(rng.integers(2, 5)), int(rng.integers(1, 4))
    diagram = a_diagram(rng, count)
    mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    steps = some_steps(rng, phases)
    step = mean * 10 ** rng.uniform(-4, 2) / sum(steps)
    stages = {name: int(rng.integers(1, most + 1)) for name in diagram.parts}
    rates = {
        name: k / (mean * math.exp(rng.uniform(-1, 1)))
        for name, k in stages.items()
    }
    models = {name: a_time(stages[name], rates[name]) for name in stages}
    legs, given = [], []
    for j, lasting in enumerate(steps):
        sets, blocks = {}, {}
        for name in (str(n) for n in rng.permutation(diagram.parts)):
            states = ["working", "standby", "guaranteed", "not_needed"]
            state = str(rng.choice(states, p=(0.4, 0.35, 0.1, 0.15)))
            if state == "guaranteed" and stages[name] > 1:
                # (A chain of stages has to know the age it is guaranteed at.)
                if any(
                    leg.sets[name].idle != 1
                    and leg.sets[name].state == "standby"
                    for leg in legs
                ):
                    state = "working"
            rate, more = rates[name], {}
            if most == 1 and rng.random() < 0.2:
                rate *= 10 ** rng.uniform(-1, 1)
                more["model"] = a_time(1, rate)
            starts, idle = 1.0, 0.0
            if state == "standby":
                if rng.random() < 0.4:
                    starts = float(rng.uniform(0.5, 1))
                idle = float(rng.choice([0.0, rng.uniform(0, 1), 1.0]))
                more |= {"start_probability": starts, "dormancy_factor": idle}
            sets[name] = Set(state, rate, starts, idle)
            blocks[name] = BlockSetting(state=state, **more)
        branches = {
            vote: sum(b == vote for _, b in diagram.edges)
            for vote in diagram.votes
        }
        k = {vote: int(rng.integers(1, n + 1)) for vote, n in branches.items()}
        needs = replace(diagram, votes=k)
        legs.append(Stepped(f"phase {j}", lasting, needs.works, sets))
        given.append(MissionPhase(f"phase {j}", lasting * step, blocks, k))
    rbd = built(diagram, models)
    return (
        functools.partial(Followed, legs, stages, step),
        PhasedMission.from_diagram(rbd, given),
    )


def with_repairs(rng, most=1):
    """A mission of a diagram a phase, some of its blocks repaired as it
    goes on, their lives and repairs of up to ``most`` stages."""
    count, phases = int(rng.integers(1, 5)), int(rng.integers(1, 4))
    names = [f"c{i + 1}" for i in range(count)]
    mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    steps = some_steps(rng, phases)
    step = mean * 10 ** rng.uniform(-3, 1) / sum(steps)
    diagrams = []
    for _ in steps:
        some = rng.choice(names, int(rng.integers(1, count + 1)), False)
        diagrams.append(
            renamed(a_diagram(rng, len(some)), [str(name) for name in some])
        )
    used = {name for diagram in diagrams for name in diagram.parts}
    stages, rates, repairs = {}, {}, {}
    for name in sorted(used):
        stages[name] = int(rng.integers(1, most + 1))
        lasts = mean * math.exp(rng.uniform(-1, 1))
        rates[name] = stages[name] / lasts
        if rng.random() < 0.75 or name == max(used):
            k = int(rng.integers(1, most + 1))
            repairs[name] = (k, k / (lasts * within(rng, TAKES)))
    models = {name: a_time(stages[name], rates[name]) for name in stages}
    legs, given = [], []
    for j, (lasting, diagram) in enumerate(zip(steps, diagrams)):
        sets = {name: Set("working", rate) for name, rate in rates.items()}
        legs.append(Stepped(f"phase {j}", lasting, diagram.works, sets))
        needed = {name: models[name] for name in diagram.parts}
        given.append((f"phase {j}", lasting * step, built(diagram, needed)))
    mends = {name: a_time(*repair) for name, repair in repairs.items()}
    return (
        functools.partial(Followed, legs, stages, step, repairs),
        PhasedMission(given, repairability=mends),
    )


def spread_of_the_time(mission: Followed, given: PhasedMission) -> float:
    """The standard deviation of the time that a mission runs, to its end or
    till it fails."""
    steps = np.arange(mission.steps + 1)
    gone_on = 1 - mission.failing(mission.at(steps)).sum(0)
    t = np.minimum(steps * mission.step, given.duration)
    mean = mission.at([mission.steps]).count("goes on")[0]
    square = 2 * np.trapezoid(t * gone_on, t)
    return math.sqrt(max(square - mean**2, 0.0))


def estimated(result, ask, right, spread, seen):
    """What ``ask()`` gives from the missions it plays, unless told how many
    (``PLAYED``), each value held to its own error, ``spread`` over them all,
    where they see what it counts often enough: ``seen`` of them a mission."""
    right, spread, seen = np.broadcast_arrays(right, spread, seen)
    some = [often(PLAYED * share) for share in np.ravel(seen)]
    if any(some):
        yield Answer(
            result,
            lambda: np.ravel(ask())[some],
            np.ravel(right)[some],
            standard_error=np.ravel(spread)[some] / math.sqrt(PLAYED),
        )


def played(rng, follow, given: PhasedMission):
    """What a mission followed from state to state says of its success, of
    when it fails, and of each block."""
    mission = follow()
    fails, step = mission.fails, mission.step
    whole = float(fails.sum())
    phases_ = [leg.name for leg in mission.legs]
    # A time at which a phase starts belongs to it.
    starts = [step for step, _ in mission.schedule]
    ends = np.array([phase.end for phase in given.phases[:-1]])
    steps = np.unique(
        np.r_[0, rng.integers(0, mission.steps, 6), mission.steps, starts]
    ).astype(int)
    inside = ~np.isin(steps, starts)
    begun = [int(np.flatnonzero(steps == step)[0]) for step in starts]
    # Its end as it is added up, which the last step may be a rounding past.
    at, t = mission.at(steps), np.minimum(steps * step, given.duration)
    lasting = at.count("goes on")
    gone_on = at.probability(lambda state: state[0] != "failed")
    yield Answer(SAID + "reliability", given.reliability, gone_on[-1])
    yield Answer(SAID + "unreliability", given.unreliability, whole)
    yield Answer(
        SAID + "phase_failure_probabilities",
        rows(phases_, given.phase_failure_probabilities),
        fails,
    )
    # Where there is no chain to work it out from, these are played out.
    routes = given.analysis_routes()
    by_chance = routes["reliability_over_time"].route == "simulated"
    asked = [("", t[inside], gone_on[inside])]
    if starts:
        asked.append((" as a phase starts", ends, gone_on[begun]))
    for when, times, right in asked:
        what = SAID + "reliability_over_time" + when
        over = functools.partial(given.reliability_over_time, times)
        if by_chance:
            spread = np.sqrt(right * (1 - right))
            either = np.minimum(right, 1 - right)
            ask = functools.partial(over, seed=1)
            yield from estimated(what, ask, right, spread, either)
        else:
            yield Answer(what, over, right)
    timed = rng.random() < 0.1
    if timed and by_chance:
        yield from estimated(
            SAID + "expected_mission_time",
            functools.partial(given.expected_mission_time, seed=1),
            lasting[-1],
            spread_of_the_time(mission, given),
            whole,
        )
    elif timed:
        yield Answer(
            SAID + "expected_mission_time",
            given.expected_mission_time,
            lasting[-1],
        )
    if whole < SMALLEST:
        return
    states = len(mission.chain.states)
    density = at.rows[:, :states] @ mission.losing
    within = inside & (steps < mission.steps)
    yield Answer(
        SAID + "df",
        lambda: t[within] * given.df(t[within]),
        (t * density)[within],
    )
    if starts:
        # A phase of no length has none, at the end say.
        goes_on = [mission.steps > step for step in starts]
        yield Answer(
            SAID + "df as a phase starts",
            lambda: ends * given.df(ends),
            ends * density[begun] * goes_on,
        )
    if rng.random() < 0.25:
        yield Answer(
            SAID + "mean_time_to_failure",
            given.mean_time_to_failure,
            t[-1] - at.count("failed")[-1] / whole,
        )
    names = needed(mission)
    works = {name: follow(works=[name]).fails for name in names}
    failed = {name: float(follow(failed=[name]).fails.sum()) for name in names}
    left = {name: float(works[name].sum()) for name in names}
    falls = np.array([fails - works[name] for name in names])
    drivers = functools.cache(functools.partial(given.failure_drivers, seed=1))
    if by_chance:
        for name in names:
            # (Whether each mission is one that it ends.)
            share = whole - left[name]
            if often(PLAYED * min(share, 1 - share)):
                yield Answer(
                    SAID + "failure_drivers totals",
                    lambda name=name: drivers().totals[name],
                    share,
                    standard_error=lambda _, name=name: (
                        drivers().standard_errors[name]
                    ),
                )
    else:
        yield Answer(
            SAID + "failure_drivers falls",
            lambda: [
                [drivers().falls[name][p] for p in phases_] for name in names
            ],
            falls,
            size=np.array([fails + works[name] for name in names]),
        )
    for method, right, size in (
        ("improvement_potential", lambda n: whole - left[n], whole),
        (
            # (A difference no smaller than what the two are rounded to.)
            "birnbaum_importance",
            lambda n: failed[n] - left[n],
            [
                max(abs(failed[n] - left[n]), 1e-9 * (failed[n] + left[n]))
                for n in names
            ],
        ),
        ("risk_achievement_worth", lambda n: failed[n] / whole, None),
        ("criticality_importance", lambda n: 1 - left[n] / whole, 1.0),
    ):
        if min(left.values()) < 1:
            yield Answer(
                SAID + method,
                rows(names, getattr(given, method)),
                [right(name) for name in names],
                size=size,
            )


@drawn(FOLLOWED)
def on_standby(rng):
    """Blocks on standby, cold to hot, that may fail to start: called on in
    turn as each phase's structure needs them."""
    yield from played(rng, *with_spares(rng))


@drawn(FOLLOWED)
def repaired(rng):
    """Blocks that are repaired while the mission goes on."""
    yield from played(rng, *with_repairs(rng))


def fraction(result, ask, right, size) -> Answer:
    """The fraction that ``ask()`` finds of ``size`` missions, against the
    chance ``right``, and its error if at least ten were to show it."""
    chance = np.asarray(right, float)
    error = np.sqrt(np.maximum(chance * (1 - chance), 10 / size) / size)
    return Answer(result, ask, chance, standard_error=error)


@drawn(FOLLOWED)
def simulations(rng):
    """Missions played out: blocks on standby, or repaired, of lives that
    wear, against their own error."""
    size = 4_000
    draw = with_spares if rng.random() < 0.5 else with_repairs
    follow, given = draw(rng, most=3)
    mission, options = follow(), {"mc_samples": size, "seed": 1}
    options["method"] = "simulate"
    fails, whole = mission.fails, float(mission.fails.sum())
    phases_ = [leg.name for leg in mission.legs]
    found = functools.cache(lambda: given.reliability_interval(size, seed=0))
    yield fraction(
        SAID + "reliability_interval",
        lambda: found().estimate,
        1 - whole,
        size,
    )
    if size * min(whole, 1 - whole) > 100:
        yield simulated(SAID + "reliability_interval", found, 1 - whole)
    yield fraction(
        SAID + "unreliability",
        lambda: given.unreliability(**options),
        whole,
        size,
    )
    yield fraction(
        SAID + "phase_failure_probabilities",
        rows(phases_, given.phase_failure_probabilities, **options),
        fails,
        size,
    )
    steps = np.arange(mission.steps + 1)
    gone_on = 1 - mission.failing(mission.at(steps)).sum(0)
    t = np.minimum(steps * mission.step, given.duration)
    some = rng.integers(0, mission.steps + 1, 5)
    yield fraction(
        SAID + "reliability_over_time",
        lambda: given.reliability_over_time(t[some], **options),
        gone_on[some],
        size,
    )
    mean = mission.at([mission.steps]).count("goes on")[0]
    spread = spread_of_the_time(mission, given)
    yield Answer(
        SAID + "expected_mission_time",
        lambda: given.expected_mission_time(**options),
        mean,
        standard_error=max(spread / math.sqrt(size), 1e-3 * mean),
    )
    names = needed(mission)
    left = {name: float(follow(works=[name]).fails.sum()) for name in names}
    drivers = functools.cache(lambda: given.failure_drivers(**options))
    yield Answer(
        SAID + "failure_drivers totals",
        lambda: [drivers().totals[name] for name in names],
        [whole - left[name] for name in names],
        standard_error=lambda _: np.maximum(
            [drivers().standard_errors[name] for name in names],
            math.sqrt(10) / size,
        ),
    )


def played_through(mission: Mission, given: PhasedMission, size):
    """What ``size`` missions played out say of its success."""
    options = {"mc_samples": size, "method": "simulate"}
    yield fraction(
        SAID + "reliability",
        lambda: given.reliability(seed=1, **options),
        mission.result(mission.chances())[0],
        size,
    )
    names = [phase.name for phase in mission.phases]
    yield fraction(
        SAID + "phase_failure_probabilities",
        rows(names, given.phase_failure_probabilities, seed=2, **options),
        mission.failing(),
        size,
    )


@drawn(HOW)
def one_diagram_played(rng):
    """Missions of one diagram whose phases set its blocks, played out."""
    mission, given = one_diagram(rng, most=4)
    yield from played_through(mission, given, 4_000)


@problem("a unit's life given that it works as a phase guarantees it to")
def a_guaranteed_unit():
    """A unit that may be dead on arrival, guaranteed by the first phase that
    runs it, or by a later one: each phase that can fail it does by its
    conditional chance."""
    life = Life("weibull", (1000.0, 2.0), at_once=0.1)
    diagram = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": life.model()})
    lengths, size = [100.0, 150.0, 200.0], 20_000
    ends = np.cumsum(lengths)
    left = life.lasts(np.r_[0.0, ends])
    for sure, right in (
        (0, left[3] / left[1]),
        (1, left[1] * left[3] / left[2]),
        (2, left[2]),
    ):
        given = PhasedMission.from_diagram(
            diagram,
            [
                MissionPhase(
                    j, x, blocks={"a": "guaranteed"} if j == sure else {}
                )
                for j, x in enumerate(lengths)
            ],
        )
        yield Answer(SAID + "sf", given.sf, right)
        yield Answer(SAID + "ff", given.ff, 1 - right)
        yield fraction(
            SAID + "sf",
            functools.partial(given.sf, "simulate", mc_samples=size, seed=1),
            right,
            size,
        )


def old_units(rng, lives) -> Tuple[float, float]:
    """An age for units of the ``lives``, up to 100 of their mean lives, and
    how long to use them from then on that they may well fail: the most
    likely to with a chance drawn, found by halving."""

    def fails(age, use):
        return max(life.aged(age).fails(np.array(use)) for life in lives)

    age, chance = 1000 * 10 ** rng.uniform(0, 2), 10 ** rng.uniform(-6, 0)
    while fails(age, 1e-5 * age) > 0.5:
        age /= 2  # (it lasts no time that its age would tell)
    low, high = math.log(1e-12 * age), math.log(age)
    for _ in range(40):
        middle = (low + high) / 2
        if fails(age, math.exp(middle)) < chance:
            low = middle
        else:
            high = middle
    return age, math.exp(low)


@drawn(HOW)
def old_when_used(rng):
    """Units of an age that next to none may get to, used for a little: as
    a long phase guarantees them till then, now and then on other lives from
    then on; and as a campaign's."""
    diagram = a_diagram(rng, int(rng.integers(1, 4)))
    lives = {part: a_life(rng) for part in diagram.parts}
    others = {part: a_life(rng) for part in lives if rng.random() < 0.3}
    age, use = old_units(rng, [*lives.values(), *others.values()])
    size = 4_000
    rbd = built(diagram, {part: life.model() for part, life in lives.items()})

    def flown(then) -> Mission:
        """The mission of parts on the lives ``then`` from the age on."""
        uses = [
            {part: Use(life, age, sure=True) for part, life in lives.items()},
            *[{part: Use(life, use) for part, life in then.items()}] * 2,
        ]
        return Mission(
            [
                Phase(f"phase {j}", lasting, diagram.works, uses[j])
                for j, lasting in enumerate((age, use, use))
            ]
        )

    given = PhasedMission.from_diagram(
        rbd,
        [
            MissionPhase(
                "phase 0", age, blocks=dict.fromkeys(lives, "guaranteed")
            ),
            *(
                MissionPhase(
                    f"phase {j}",
                    use,
                    blocks={
                        part: BlockSetting(model=life.model())
                        for part, life in others.items()
                    },
                )
                for j in (1, 2)
            ),
        ],
    )
    mission = flown({**lives, **others})
    # (A gamma life's chances are slow to work out so far on.)
    slow = "gamma" in {life.kind for life in lives.values()}
    yield from compared(rng, mission, given, mean=not slow, run=not slow)
    yield from played_through(mission, given, size)

    _, out, back = flown(lives).failing()
    leg = Leg("leg", PhasedMission([("out", use, rbd)]), count=2)
    campaign = Campaign([leg], {"unit": dict.fromkeys(lives, age)})
    failures = [life.aged(age).fails(2 * use) for life in lives.values()]
    simulated = {"method": "simulate", "mc_samples": size, "seed": 1}
    for asked in ({}, simulated):
        for name, ask, right in (
            (
                "completion",
                lambda asked=asked: campaign.completion(**asked).leg["unit"],
                [1 - out - back],
            ),
            (
                "failures",
                lambda asked=asked: [
                    campaign.failures(**asked).failures["unit"][part]
                    for part in lives
                ],
                np.array(failures)[:, None],
            ),
        ):
            yield (
                fraction(CAMPAIGN + name, ask, right, size)
                if asked
                else Answer(CAMPAIGN + name, ask, right)
            )
    yield Answer(
        CAMPAIGN + "missions_completed",
        lambda: campaign.missions_completed().completed["unit"],
        [2 - 2 * out - back],
    )


@drawn(HOW)
def plain_simulations(rng):
    """Missions whose values are exact, played out, and compared."""
    size = 4_000
    plan = a_plan(rng)
    mission, given = plan.mission(), plan.given()
    works, fails = mission.result(mission.chances())
    yield from played_through(mission, given, size)
    other = replace(plan, lasting=[2 * length for length in plan.lasting])
    longer = other.mission()
    more = longer.result(longer.chances())[1]
    yield Answer(
        SAID + "compare",
        lambda: given.compare(other.given()).estimate,
        more - fails,
        size=max(more, fails),
    )
    if size * min(more - fails, works) > 100:
        yield simulated(
            SAID + "compare",
            lambda: given.compare(
                other.given(), size, seed=3, method="simulate"
            ),
            more - fails,
        )


def needed(mission: Followed) -> List[str]:
    """The blocks that some phase needs: the others are no part of the
    mission."""
    return [
        name
        for name in mission.names
        if any(leg.sets[name].state != "not_needed" for leg in mission.legs)
    ]


@dataclass
class Tour:
    """A campaign drawn: RePyability's, and how to follow it."""

    given: Campaign
    fleet: Callable[[], Fleet]
    parts: List[str]

    @property
    def members(self) -> List[str]:
        return list(self.given.members)

    def each(self, of) -> list:
        """What ``of`` gives by member and component, a row for each
        place."""
        return [of[m][c] for m in self.members for c in self.given.components]


def a_tour(rng, how) -> Tour:
    """A campaign of up to three legs, each of missions or a period, from
    the ages that its units have reached. ``how`` it goes on: with nothing
    replaced (``"bare"``), with spares for parts that are fitted once and
    repairs that are always done in time (``"apart"``), or with a stock that
    places share and repairs that may not be (``"shared"``)."""
    size = int(rng.integers(1, 3))
    names = [
        f"c{i + 1}" for i in range(int(rng.integers(1, 4 if size < 2 else 3)))
    ]
    crews, legs = [f"member {i + 1}" for i in range(size)], int(
        rng.integers(1, 4)
    )
    mean = 1000 * 10.0 ** float(rng.choice([0, 0, -4, -6]))
    lives = {
        n: a_life(rng, mean * math.exp(rng.uniform(-1, 1))) for n in names
    }
    models = {name: life.model() for name, life in lives.items()}
    whole = mean * 10 ** rng.uniform(-4, 0.5) * rng.dirichlet(np.ones(legs))
    flying, given, left = [], [], set(names)
    served: Dict[str, None] = {}  # in the order of their first use
    for k, lasts in enumerate(whole):
        phases_ = int(rng.integers(1, 4))
        count = int(rng.integers(1, 4 if how == "bare" else 3))
        period, spares = rng.random() < 0.25, bool(rng.random() < 0.8)
        if period:
            phases_, count = 1, 1
        shares = lasts / count * rng.dirichlet(np.ones(phases_))
        diagrams = []
        for j in range(phases_):
            some = set(
                rng.choice(names, int(rng.integers(1, len(names) + 1)), False)
            )
            if k == legs - 1 and j == phases_ - 1:
                some |= left
            left -= some
            diagrams.append(
                renamed(a_diagram(rng, len(some)), sorted(map(str, some)))
            )
        served |= dict.fromkeys(first_used(diagrams))
        rbds = [built(d, {n: models[n] for n in d.parts}) for d in diagrams]
        over = tuple((float(x), d.works) for x, d in zip(shares, diagrams))
        if period:
            duty = float(rng.uniform(0.1, 1))
            lasting = float(shares[0]) / duty
            flying.append(
                Flying(((duty * lasting, diagrams[0].works),), 1, spares)
            )
            given.append(
                Leg(k, rbds[0], duration=lasting, duty=duty, spares=spares)
            )
            continue
        mission = PhasedMission(
            [
                (j, float(x), rbd)
                for j, (x, rbd) in enumerate(zip(shares, rbds))
            ]
        )
        window, mends = float(sum(shares) * rng.uniform(0.1, 3)), None
        if how != "bare" and rng.random() < 0.6:
            mends = window / len(names) * 10 ** rng.uniform(-1, -0.01)
            if how == "shared":
                mends *= 10 ** rng.uniform(0, 1)
        every = mission.duration + window
        flying.append(
            Flying(over, count, spares, mends, every - mission.duration)
        )
        given.append(
            Leg(
                k,
                mission,
                count=count,
                every=every,
                spares=spares,
                repair_time=mends,
            )
        )
    members, units = {}, {}
    for crew in crews:
        members[crew], units[crew] = {}, {}
        for name, life in lives.items():
            if rng.random() < 0.4:
                continue
            age = life.mean * rng.uniform(0, 1.5)
            while life.lasts(age) < 0.05:
                age /= 2
            dead = rng.random() < 0.1
            members[crew][name] = NodeState(age=float(age), alive=not dead)
            units[crew][name] = None if dead else float(age)
    parts, stock = {name: name for name in names}, {}
    if how == "shared" or (how == "apart" and rng.random() < 0.3):
        parts = {name: str(rng.choice(["p", "q"])) for name in names}
    fitted = [parts[name] for name in names for _ in crews]
    for part in dict.fromkeys(fitted):
        if how == "shared" or (how == "apart" and fitted.count(part) == 1):
            stock[part] = int(rng.integers(0, 4))
    campaign = Campaign(given, members, stock=stock, parts=parts)
    lives = {name: lives[name] for name in served}
    held = {parts[name]: stock.get(parts[name], 0) for name in served}
    return Tour(
        campaign,
        lambda: Fleet(flying, units, lives, held, parts),
        list(held),
    )


CAMPAIGN = "Campaign."


@drawn(HOW)
def campaigns(rng):
    """Campaigns whose every place is its own affair: nothing replaced, or
    spares for one place each and repairs always done in time."""
    how = str(rng.choice(["bare", "bare", "apart"]))
    tour = a_tour(rng, how)
    fleet, given, crews = tour.fleet(), tour.given, tour.members
    # Two members at once are apart where nothing that is shared is swapped.
    if how == "bare":
        done = functools.cache(given.completion)
        for name in ("leg", "through"):
            yield Answer(
                CAMPAIGN + "completion " + name,
                functools.partial(
                    lambda name: [getattr(done(), name)[m] for m in crews],
                    name,
                ),
                [getattr(fleet, name)[m] for m in crews],
            )
        yield Answer(
            CAMPAIGN + "completion every member",
            lambda: [done().every_leg, done().every_through],
            [fleet.every_leg, fleet.every_through],
        )
    flown = functools.cache(given.missions_completed)
    right = [fleet.flown[m] for m in crews]
    yield Answer(
        CAMPAIGN + "missions_completed",
        lambda: [flown().completed[m] for m in crews],
        right,
    )
    yield Answer(
        CAMPAIGN + "missions_completed every",
        lambda: flown().every,
        sum(right),
    )
    states = functools.cache(given.states)
    working = np.array([1 - fleet.failed[p] for p in fleet.places]) > 1e-9
    yield Answer(
        CAMPAIGN + "states failed",
        lambda: tour.each(states().failed),
        [fleet.failed[place] for place in fleet.places],
    )
    yield Answer(
        CAMPAIGN + "states age",
        lambda: np.array(tour.each(states().age))[working],
        np.array([fleet.age[place] for place in fleet.places])[working],
    )
    found = functools.cache(given.failures)
    failures = np.array([fleet.failures[place] for place in fleet.places])
    yield Answer(
        CAMPAIGN + "failures", lambda: tour.each(found().failures), failures
    )
    yield Answer(
        CAMPAIGN + "failures demands",
        lambda: [found().demands[part] for part in tour.parts],
        [
            sum(row for row, p in zip(failures, fleet.part) if p == part)
            for part in range(len(tour.parts))
        ],
    )
    yield Answer(
        CAMPAIGN + "failures issued",
        lambda: [found().issued[part] for part in tour.parts],
        [fleet.issued[part] for part in range(len(tour.parts))],
    )
    for i, part in enumerate(tour.parts):
        yield Answer(
            CAMPAIGN + "states stock_distribution",
            functools.partial(
                lambda part: states().stock_distribution[part], part
            ),
            fleet.held[i],
        )
        yield Answer(
            CAMPAIGN + "states stock",
            functools.partial(lambda part: states().stock[part], part),
            fleet.held[i] @ np.arange(fleet.held[i].shape[1]),
        )


def counted(result, ask, right, size) -> Answer:
    """The mean count that ``ask()`` finds of ``size`` campaigns with its
    interval's ends, against its own error or that of ten seen."""
    known = functools.cache(ask)

    def error(_):
        low, high = (np.asarray(end, float) for end in known()[1])
        return np.maximum((high - low) / 2 / 1.959963985, 10**0.5 / size)

    return Answer(result, lambda: known()[0], right, standard_error=error)


@problem("closed form: a unit's failures in as many missions, binomial")
def a_kit():
    """A unit of a constant failure rate, flown with a kit of two spares:
    each mission fails it with one chance, whatever went before."""
    rate, hours, count, held = 2e-3, 50.0, 12, 2
    unit = surv.Exponential.from_params([rate])
    alone = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    flight = PhasedMission([("flight", hours, alone)])
    away = Leg("away", flight, count=count)
    given = Campaign([away], {"one": {}}, stock={"a": held})
    q = -math.expm1(-rate * hours)
    chances = [
        [math.comb(n, j) * q**j * (1 - q) ** (n - j) for j in range(held + 1)]
        for n in range(count + 1)
    ]
    flown = sum(math.fsum(row) for row in chances[:-1])
    used = [*chances[-1][:held], 1 - math.fsum(chances[-1][:held])]
    found, states = given.failures(), given.states()
    for name, value, right in (
        (
            "missions_completed",
            given.missions_completed().completed["one"],
            flown * (1 - q),
        ),
        ("failures", found.failures["one"]["a"], flown * q),
        ("failures issued", found.issued["a"], used[1] + 2 * used[2]),
        ("states failed", states.failed["one"]["a"], 1 - sum(chances[-1])),
        ("states stock_distribution", states.stock_distribution["a"], used),
    ):
        right = right[::-1] if name.endswith("distribution") else [right]
        yield Answer(CAMPAIGN + name, np.ravel(value), right)


@problem("the hours that each unit has run, added up by hand")
def handed_on():
    """The state that a leg hands to the next, from what failed in it."""
    unit = surv.Weibull.from_params([900.0, 1.8])
    pair = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )
    legs = [
        Leg("out", PhasedMission([("run", 6.0, pair)]), count=3, spares=False),
        Leg("away", PhasedMission([("run", 3.0, pair)]), count=60, every=24.0),
        Leg("season", pair, duration=2000.0, duty=0.25, spares=False),
    ]
    campaign = Campaign(
        legs,
        {"one": {"a": 300.0}, "two": {"a": 1200.0, "b": 50.0}},
        stock={"pump": 2},
        parts={"a": "pump", "b": "pump"},
    )
    # The second's "a" fails on the way out, 7.5 hours in, and is swapped on
    # arrival. Its next unit fails 4 hours in, in the second flight, and is
    # swapped after it with the last spare; the first's "b" fails last.
    out = campaign.hand_off("out", failed={"two": {"a": 7.5}})
    failed = {"two": {"a": 4.0}, "one": {"b": 100.0}}
    away = campaign.hand_off("away", failed=failed, state=out)
    season = campaign.hand_off("season", failed={}, state=away)
    for state, ages, alive, left, clock in (
        (out, [318, 18, 1207.5, 68], [1, 1, 0, 1], 2, [18, 18]),
        (away, [498, 118, 174, 248], [1, 0, 1, 1], 0, [198, 1458]),
        (season, [998, 118, 674, 748], [1, 0, 1, 1], 0, [698, 3458]),
    ):
        units = [state.members[m][c] for m in ("one", "two") for c in "ab"]
        yield Answer(
            CAMPAIGN + "hand_off",
            [
                *(unit.age for unit in units),
                *(float(unit.alive) for unit in units),
                state.stock["pump"],
                state.operated,
                state.elapsed,
            ],
            [*ages, *alive, left, *clock],
        )


@drawn(HOW)
def campaigns_played(rng):
    """Campaigns played out: a stock that places share, repairs that may not
    be done in time, and those whose values are exact."""
    size, how = 4_000, str(rng.choice(["shared", "shared", "apart", "bare"]))
    tour = a_tour(rng, how)
    fleet, given, crews = tour.fleet(), tour.given, tour.members
    options = {"method": "simulate", "mc_samples": size}
    done = functools.cache(lambda: given.completion(seed=1, **options))
    for name in ("leg", "through", "ready"):
        yield fraction(
            CAMPAIGN + "completion " + name,
            functools.partial(
                lambda name: [getattr(done(), name)[m] for m in crews], name
            ),
            [getattr(fleet, name)[m] for m in crews],
            size,
        )
    yield fraction(
        CAMPAIGN + "completion every member",
        lambda: [done().every_leg, done().every_through],
        [fleet.every_leg, fleet.every_through],
        size,
    )
    flown = functools.cache(
        lambda: given.missions_completed(seed=2, **options)
    )
    right = [fleet.flown[m] for m in crews]
    yield counted(
        CAMPAIGN + "missions_completed",
        lambda: (
            [flown().completed[m] for m in crews],
            zip(*(flown().intervals["completed"][m] for m in crews)),
        ),
        right,
        size,
    )
    yield counted(
        CAMPAIGN + "missions_completed every",
        lambda: (flown().every, flown().intervals["every"]),
        sum(right),
        size,
    )
    states = functools.cache(lambda: given.states(seed=3, **options))
    failed = np.array([fleet.failed[place] for place in fleet.places])
    some = failed < 0.9
    ages = np.array([fleet.age[place] for place in fleet.places])[some]

    def error(_):
        """Each mean age's error, by its interval: where nothing was seen to
        happen, that of as rare an age as the oldest."""
        low, high = (
            np.array(end)[some]
            for end in zip(*tour.each(states().intervals["age"]))
        )
        seen = np.maximum((high - low) / 2 / 1.959963985, 1e-3 * ages)
        rare = np.sqrt(ages * ages.max() / size)
        return np.where(high > low, seen, rare)

    if some.any():
        yield Answer(
            CAMPAIGN + "states age",
            lambda: np.array(tour.each(states().age))[some],
            ages,
            standard_error=error,
        )
    yield fraction(
        CAMPAIGN + "states failed",
        lambda: tour.each(states().failed),
        failed,
        size,
    )
    for i, part in enumerate(tour.parts):
        yield fraction(
            CAMPAIGN + "states stock_distribution",
            functools.partial(
                lambda part: states().stock_distribution[part], part
            ),
            fleet.held[i],
            size,
        )
    found = functools.cache(lambda: given.failures(seed=4, **options))
    yield counted(
        CAMPAIGN + "failures",
        lambda: (
            tour.each(found().failures),
            zip(*tour.each(found().intervals["failures"])),
        ),
        [fleet.failures[place] for place in fleet.places],
        size,
    )
    for i, part in enumerate(tour.parts):
        yield counted(
            CAMPAIGN + "failures issued",
            functools.partial(
                lambda part: (
                    found().issued[part],
                    found().intervals["issued"][part],
                ),
                part,
            ),
            fleet.issued[i],
            size,
        )
