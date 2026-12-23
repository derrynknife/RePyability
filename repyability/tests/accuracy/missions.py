"""Missions through phases, against every phase that each part can fail in."""

import functools
import itertools
import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List

import mpmath
import numpy as np
import surpyval as surv

from repyability import (
    MGL,
    AlphaFactor,
    BetaFactor,
    BlockSetting,
    CCFGroup,
    MissionPhase,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    RegressionNode,
    Shocks,
)
from repyability.tests.accuracy.diagrams import (
    built,
    by_name,
    rows,
    simulated,
)
from repyability.tests.accuracy.flown import (
    Followed,
    Leg,
    Mission,
    Phase,
    Set,
    Shared,
    Use,
    chance_of_failing,
)
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.unrepaired import (
    Diagram,
    Life,
    a_diagram,
    a_life,
    shared_shares,
)

HOW = "every phase each part can fail in counted, each a formula"
SAID = "PhasedMission."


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
    whole = longest * 10 ** rng.uniform(-6, 0.7)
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


def compared(rng, mission: Mission, given: PhasedMission):
    """What a mission says of its success and of when it fails."""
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
    every = np.sort(np.r_[t, mission.starts])
    # The density has no limit at the start for some lives.
    later = every[every > 0]
    over_time = mission.works(every)
    yield Answer(
        SAID + "reliability_over_time",
        lambda: given.reliability_over_time(every),
        over_time,
    )
    yield Answer(
        SAID + "expected_mission_time",
        given.expected_mission_time,
        mission.runs,
    )
    if fails < 1e-12:
        return
    yield Answer(
        SAID + "df",
        lambda: later * given.df(later),
        later * mission.density(later),
    )
    yield Answer(
        SAID + "mean_time_to_failure",
        given.mean_time_to_failure,
        mission.failed_at,
    )
    shares = fails * 10 ** rng.uniform(-3, 0, 4)
    yield Answer(
        SAID + "bx_life",
        lambda: given.bx_life(100 * shares),
        [mission.failed_by(share) for share in shares],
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
    yield from compared(rng, plan.mission(), plan.given())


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
        ("criticality_importance", (("kind", "success"),)): of("down") / works,
        ("fussell_vesely", ()): of("cuts")[:, 0] / fails,
        ("fussell_vesely", (("method", "rare_event"),)): of("cuts")[:, 1]
        / fails,
    }
    for change, kind, moved in (
        ("uniform", "failure", of("birnbaum")),
        ("proportional", "failure", of("up")),
        ("proportional", "success", of("down")),
    ):
        if moved.sum() > 1e-12:
            options = (("change", change), ("kind", kind))
            right["differential_importance", options] = moved / moved.sum()
    for (method, options), values in right.items():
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
    if mission.result(mission.chances())[1] < 1e-12:
        return
    yield from measures(mission, given)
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
def causes_of_failure(rng):
    """Which part's failing, within the phases, fails the mission."""
    plan = a_plan(rng, most=4)
    yield from causes(rng, plan.mission(), plan.given())


def causes(rng, mission: Mission, given: PhasedMission):
    """Each part's share of the failures within the phases, by the end and
    by a time drawn."""
    if mission.result(mission.chances())[1] < 1e-12:
        return
    for x in None, mission.lasts * float(rng.uniform(0.1, 0.9)):
        ways = mission.caused(x)
        if ways.sum() > 1e-12:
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
    if mission.result(mission.chances())[1] < 1e-12:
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
    )
    moved = given.tornado().rows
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
    ``demands``)."""

    def __init__(self, rng, name, lengths, mean):
        self.uses: List[Use] = []
        self.blocks: List[Dict[str, BlockSetting]] = [{} for _ in lengths]
        self.demands: List[Dict[str, int]] = [{} for _ in lengths]
        self.needed = [True] * len(lengths)
        self.name = name
        kinds = ["runs"] * 4 + ["at covariates", "on demand", "by the demand"]
        kind = str(rng.choice(kinds))
        getattr(self, "_" + kind.replace(" ", "_"))(rng, lengths, mean)

    def _runs(self, rng, lengths, mean):
        """A life by the hour: now and then guaranteed, not needed, or on
        another life in a phase."""
        life = a_life(rng, mean)
        self.model = life.model()
        for j, lasting in enumerate(lengths):
            state = str(
                rng.choice(
                    ["working", "guaranteed", "not_needed"], p=(0.6, 0.2, 0.2)
                )
            )
            more = {}
            if life.at_once and state == "guaranteed":
                state = "working"
            if not life.at_once and rng.random() < 0.25:
                other = replace(a_life(rng, mean), at_once=0.0)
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
            self.uses.append(Use(life, count, sure=not count))

    def _by_the_demand(self, rng, lengths, mean):
        """A life counted in the times that phases call on it."""
        life = replace(a_life(rng, 10 ** rng.uniform(0.5, 3)), at_once=0.0)
        self.model = life.model()
        for j in range(len(lengths)):
            count = int(rng.integers(0, max(2, 3 * life.mean / len(lengths))))
            self.demands[j][self.name] = count
            self.uses.append(Use(life, count, sure=not count))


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
    return Mission(followed), PhasedMission.from_diagram(rbd, given)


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
    if mission.result(mission.chances())[1] < 1e-12:
        return
    yield from measures(mission, given)
    yield pairs(mission, given)
    yield structural(mission, given, mission.names)


@drawn(HOW)
def common_causes(rng):
    """Parts that causes they share fail together: a share of their own
    rate of failing, or shocks from outside."""
    plan = a_plan(rng, most=4, chances=0.0)
    while len(plan.lives) < 2 or len(plan.lasting) > 3:
        plan = a_plan(rng, most=4, chances=0.0)
    names = list(plan.lives)
    size = int(rng.integers(2, min(3, len(names)) + 1))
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
        first = replace(plan.lives[members[0]], at_once=0.0)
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
    yield from compared(rng, mission, given)
    if mission.result(mission.chances())[1] > 1e-12:
        yield from measures(mission, given)
        yield structural(mission, given, names)
        yield from causes(rng, mission, given)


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
    step = mean * 10 ** rng.uniform(-4, 0.7) / sum(steps)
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
        legs.append(Leg(f"phase {j}", lasting, needs.works, sets))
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
            repairs[name] = (k, k / (lasts * 10 ** rng.uniform(-4, -0.3)))
    models = {name: a_time(stages[name], rates[name]) for name in stages}
    legs, given = [], []
    for j, (lasting, diagram) in enumerate(zip(steps, diagrams)):
        sets = {name: Set("working", rate) for name, rate in rates.items()}
        legs.append(Leg(f"phase {j}", lasting, diagram.works, sets))
        needed = {name: models[name] for name in diagram.parts}
        given.append((f"phase {j}", lasting * step, built(diagram, needed)))
    mends = {name: a_time(*repair) for name, repair in repairs.items()}
    return (
        functools.partial(Followed, legs, stages, step, repairs),
        PhasedMission(given, repairability=mends),
    )


def played(rng, follow, given: PhasedMission):
    """What a mission followed from state to state says of its success, of
    when it fails, and of each block."""
    mission = follow()
    fails, step = mission.fails, mission.step
    whole = float(fails.sum())
    phases_ = [leg.name for leg in mission.legs]
    steps = np.unique(
        np.r_[0, rng.integers(0, mission.steps, 6), mission.steps]
    )
    at, t = mission.at(steps), steps * step
    lasting = at.count("goes on")
    gone_on = at.probability(lambda state: state[0] != "failed")
    yield Answer(SAID + "reliability", given.reliability, gone_on[-1])
    yield Answer(SAID + "unreliability", given.unreliability, whole)
    yield Answer(
        SAID + "phase_failure_probabilities",
        rows(phases_, given.phase_failure_probabilities),
        fails,
    )
    yield Answer(
        SAID + "reliability_over_time",
        lambda: given.reliability_over_time(t),
        gone_on,
    )
    yield Answer(
        SAID + "expected_mission_time",
        given.expected_mission_time,
        lasting[-1],
    )
    if whole < 1e-12:
        return
    n = len(mission.chain.states)
    inside = steps < mission.steps
    yield Answer(
        SAID + "df",
        lambda: t[inside] * given.df(t[inside]),
        (t * (at.rows[:, :n] @ mission.losing))[inside],
    )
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
    yield Answer(
        SAID + "failure_drivers falls",
        lambda: [
            [given.failure_drivers().falls[name][p] for p in phases_]
            for name in names
        ],
        falls,
        size=np.array([fails + works[name] for name in names]),
    )
    for method, right, size in (
        ("improvement_potential", lambda n: whole - left[n], whole),
        ("birnbaum_importance", lambda n: failed[n] - left[n], None),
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
    t, some = steps * mission.step, rng.integers(0, mission.steps + 1, 5)
    yield fraction(
        SAID + "reliability_over_time",
        lambda: given.reliability_over_time(t[some], **options),
        gone_on[some],
        size,
    )
    mean = mission.at([mission.steps]).count("goes on")[0]
    square = 2 * np.trapezoid(t * gone_on, t)
    yield Answer(
        SAID + "expected_mission_time",
        lambda: given.expected_mission_time(**options),
        mean,
        standard_error=max(
            math.sqrt(max(square - mean**2, 0.0) / size), 1e-3 * mean
        ),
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


@drawn(HOW)
def plain_simulations(rng):
    """Missions whose values are exact, played out, and compared."""
    size = 4_000
    plan, options = a_plan(rng), {"mc_samples": size, "method": "simulate"}
    mission, given = plan.mission(), plan.given()
    works, fails = mission.result(mission.chances())
    yield fraction(
        SAID + "reliability",
        lambda: given.reliability(seed=1, **options),
        works,
        size,
    )
    names = [phase.name for phase in mission.phases]
    yield fraction(
        SAID + "phase_failure_probabilities",
        rows(names, given.phase_failure_probabilities, seed=2, **options),
        mission.failing(),
        size,
    )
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
