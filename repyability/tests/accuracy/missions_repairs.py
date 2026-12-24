"""Missions whose blocks are repaired while they run, some with others
standing by: closed forms, and every state followed.

``Mission`` describes one once: ``package()`` gives it to RePyability, and
``follow()`` works it out by a ``Chain`` for each phase, its rules written
from the guide's words ("Repair with blocks on standby", in "Phased
missions")."""

import copy
import math
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import surpyval as surv

from repyability import (
    BlockSetting,
    MissionPhase,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.repairable import a_time
from repyability.tests.accuracy.standard import Answer, drawn, problem, within
from repyability.tests.accuracy.systems import Stages
from repyability.tests.accuracy.unrepaired import some_shares

HOW = "every state followed (chain.Chain), its rules from the guide"

#: Each diagram's blocks, its connections, and whether it works with the
#: blocks ``up`` where its vote (if it has one) needs ``k`` of them.
SHAPES: Dict[str, Tuple[str, list, Callable]] = {
    "vote of three": (
        "abc",
        [e for i in "abc" for e in (("s", i), (i, "v"))] + [("v", "t")],
        lambda up, k: len(up) >= k,
    ),
    "vote of four": (
        "abcd",
        [e for i in "abcd" for e in (("s", i), (i, "v"))] + [("v", "t")],
        lambda up, k: len(up) >= k,
    ),
    "one, or two in line": (
        "abc",
        [("s", "a"), ("a", "t"), ("s", "b"), ("b", "c"), ("c", "t")],
        lambda up, k: "a" in up or {"b", "c"} <= up,
    ),
    "a pair and one": (
        "abc",
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        lambda up, k: "c" in up and bool({"a", "b"} & up),
    ),
}

#: A failed mission, and a block that has failed for good.
LOST = "the mission has failed"
FAILED = ("failed",)


@dataclass(frozen=True)
class Phase:
    """One phase, ``steps`` long. ``standby`` gives each block on standby,
    in the order they are called on, how fast it ages idle and its chance
    of starting."""

    steps: int
    standby: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    guaranteed: FrozenSet[str] = frozenset()
    not_needed: FrozenSet[str] = frozenset()
    k: int = 1


class Mission:
    """A mission of blocks whose lives and repairs (None: not repaired)
    are made of exponential ``Stages``.

    What a block is doing: ``("runs", stage)``, ``("idle", stage, sure)``
    with whether it is known to start, ``("unseen",)`` having failed idle
    with nobody aware, ``("repair", stage)``, or ``FAILED``."""

    def __init__(
        self,
        shape: str,
        lives: Dict[str, Stages],
        repairs: Dict[str, Optional[Stages]],
        phases: List[Phase],
        step: float,
    ):
        self.blocks, self.edges, self.holds = SHAPES[shape]
        self.lives, self.repairs = lives, repairs
        self.phases, self.step = phases, step
        #: The blocks held failed (``holding``).
        self.gone: FrozenSet[str] = frozenset()

    def package(self) -> PhasedMission:
        """The mission as RePyability is given it."""
        models = {b: life.model() for b, life in self.lives.items()}
        vote = "v" in {node for edge in self.edges for node in edge}
        rbd = NonRepairableRBD(
            self.edges,
            models | ({"v": PerfectReliability} if vote else {}),
            k={"v": 1} if vote else None,
        )
        phases = []
        for j, phase in enumerate(self.phases):
            blocks: dict = {
                b: BlockSetting(
                    state="standby", dormancy_factor=f, start_probability=p
                )
                for b, (f, p) in phase.standby.items()
            }
            blocks |= {b: "guaranteed" for b in phase.guaranteed}
            blocks |= {b: "not_needed" for b in phase.not_needed}
            phases.append(
                MissionPhase(
                    f"phase {j}",
                    phase.steps * self.step,
                    blocks=blocks,
                    k={"v": phase.k} if vote else None,
                )
            )
        repairs = {b: time.model() for b, time in self.repairs.items() if time}
        mission = PhasedMission.from_diagram(
            rbd, phases, repairability=repairs
        )
        #: The order that waiting blocks are called on in.
        self.order = list(self.blocks)
        return mission

    # The rules, each outcome a chance and what each block then does.

    def works(self, phase: Phase, doing: dict) -> bool:
        """Whether the phase's diagram works: a block it does not need is
        taken as working."""
        up = {b for b, (what, *_) in doing.items() if what == "runs"}
        return self.holds(up | phase.not_needed, phase.k)

    def failed(self, b: str):
        """A failure that is known: under repair from now, or for good."""
        if self.repairs[b] is None:
            return [(1.0, FAILED)]
        return [(c, ("repair", s)) for c, s in self.repairs[b].begins()]

    def started(self, phase: Phase, b: str, doing: tuple):
        """An idle block called on: it runs, or is found failed, or fails
        to start."""
        if doing[0] == "unseen":
            return self.failed(b)
        _, stage, sure = doing
        p = 1.0 if sure else phase.standby[b][1]
        return [(p, ("runs", stage))] + [
            ((1 - p) * chance, now) for chance, now in self.failed(b) if p < 1
        ]

    def called(self, phase: Phase, doing: dict):
        """Rule 1: idle blocks called on until the diagram works, those
        waiting first; then the ones not needed put back, latest first."""
        if self.works(phase, doing):
            return [(1.0, doing)]
        idle = [b for b in doing if doing[b][0] in ("idle", "unseen")]
        waiting = [b for b in self.order if b in idle]
        waiting = [b for b in waiting if b not in phase.standby]
        spares = [b for b in phase.standby if b in idle]
        down, up = [(1.0, doing, [])], []
        for b in waiting + spares:
            still = []
            for chance, now, fresh in down:
                for share, then in self.started(phase, b, now[b]):
                    after = {**now, b: then}
                    begun = fresh + [b] if then[0] == "runs" else fresh
                    found = up if self.works(phase, after) else still
                    found.append((chance * share, after, begun))
            down = still
        out = [(chance, None) for chance, _, _ in down]
        for chance, now, fresh in up:
            for b in reversed(fresh):
                trial = {**now, b: ("idle", now[b][1], True)}
                if self.works(phase, trial):
                    now = trial
            out.append((chance, now))
        return out

    def back(self, phase: Phase, doing: dict, b: str):
        """Rule 2: a block as good as new after its repair. One dead on
        arrival fails as it runs again, or waits, seen by nobody."""
        out = []
        waits = b in phase.standby or any(
            doing[s][0] == "runs"
            and not self.works(phase, {**doing, s: FAILED})
            and self.works(phase, {**doing, s: FAILED, b: ("runs",)})
            for s in phase.standby
        )
        sure = b not in phase.standby or phase.standby[b][1] == 1
        for chance, stage in self.begins(b):
            now = [(1.0, ("runs", stage))]
            if stage is None:
                now = [(1.0, ("unseen",))] if waits else self.failed(b)
            elif waits:
                now = [(1.0, ("idle", stage, sure))]
            out += [(chance * c, {**doing, b: then}) for c, then in now]
        return out

    def begins(self, b: str):
        """A new block's chance of each stage: None is dead on arrival."""
        dead = self.lives[b].at_once
        alive = [(c * (1 - dead), s) for c, s in self.lives[b].begins()]
        return alive + ([(dead, None)] if dead else [])

    def enters(self, phase: Phase, doing: dict):
        """Rule 4 (and 3): a phase starts. A block held failed is so from
        the first phase that does not guarantee it."""
        out: list = [(1.0, {})]
        for b, (what, *rest) in doing.items():
            now = [(1.0, doing[b])]
            if b in self.gone - phase.guaranteed:
                now = [(1.0, FAILED)]
            elif what in ("runs", "idle"):
                now = [(1.0, ("runs", rest[0]))]
                if b in phase.standby:
                    sure = phase.standby[b][1] == 1
                    now = [(1.0, ("idle", rest[0], sure))]
            elif what == "unseen" and b not in phase.standby:
                now = self.failed(b)
            out = [
                (chance * share, {**d, b: then})
                for chance, d in out
                for share, then in now
            ]
        return [
            (chance * share, then)
            for chance, d in out
            for share, then in self.called(phase, d)
        ]

    def moves(self, phase: Phase, state):
        """What can happen next in a phase, and how fast."""
        if state == LOST:
            return
        doing = dict(state)
        for b, (what, *rest) in doing.items():
            time, pace = self.lives[b], 1.0
            if what == "repair":
                time = self.repairs[b]
            elif what == "idle":
                pace = phase.standby[b][0] if b in phase.standby else 0.0
            elif what != "runs" or b in phase.guaranteed:
                continue
            (route, left), rest = rest[0], rest[1:]
            rate = pace * time.rate((route, left))
            if left > 1:
                after = [(1.0, {**doing, b: (what, (route, left - 1), *rest)})]
            elif what == "repair":
                after = self.back(phase, doing, b)
            elif what == "idle":
                after = [(1.0, {**doing, b: ("unseen",)})]
            else:
                after = [
                    (chance * share, then)
                    for chance, now in self.failed(b)
                    for share, then in self.called(phase, {**doing, b: now})
                ]
            for chance, then in after:
                yield rate * chance, _state(then), {}

    def follow(self, steps) -> "Followed":
        """The mission through its phases, seen at each of ``steps`` from
        its start."""
        steps = np.asarray(steps)
        doing: List[Tuple[float, dict]] = [(1.0, {})]
        for b in self.lives:
            # One dead on arrival is found so as the first phase starts, or
            # once it is called on.
            doing = [
                (
                    chance * share,
                    {
                        **d,
                        b: ("unseen",) if stage is None else ("runs", stage),
                    },
                )
                for chance, d in doing
                for share, stage in self.begins(b)
            ]
        lost, works, density = np.zeros((3, len(steps)))
        found = Followed(lost, works, density, [], 0.0)
        begin, before = 0, 0.0
        for j, phase in enumerate(self.phases):
            start: Dict[object, float] = {LOST: 0.0}
            for chance, d in doing:
                for share, then in self.enters(phase, d):
                    state = _state(then)
                    start[state] = start.get(state, 0.0) + chance * share
            moves = partial(self.moves, phase)
            chain = Chain(start, moves, lambda s: {LOST: float(s == LOST)})
            end = begin + phase.steps
            here = (steps >= begin) & (steps < end)
            if j == len(self.phases) - 1:
                here |= steps == end
            asked = np.r_[steps[here] - begin, phase.steps]
            at = chain.follow(asked, self.step)
            by = at.probability(lambda s: s == LOST)
            lost[here] = before + by[:-1]
            works[here] = at.probability(lambda s: s != LOST)[:-1]
            density[here] = at.probability(
                lambda s: sum(rate for rate, to, _ in moves(s) if to == LOST)
            )[:-1]
            found.in_phase.append(by[-1])
            found.lost_time += before * phase.steps * self.step
            found.lost_time += at.count(LOST)[-1]
            last = at.rows[-1]
            doing = [
                (last[i], dict(state))
                for state, i in chain.index.items()
                if state != LOST
            ]
            begin, before = end, before + by[-1]
        return found

    def holding(self, b: str, works: bool) -> "Mission":
        """The mission with a block held working (it never fails, and
        starts whenever it is called on) or failed, for good."""
        other = copy.copy(self)
        other.lives = {**self.lives, b: Stages((), never=1.0)}
        other.repairs = {**self.repairs, b: None}
        other.gone = frozenset() if works else frozenset({b})
        other.phases = [
            replace(
                phase,
                standby={
                    s: (pace, 1.0 if s == b else chance)
                    for s, (pace, chance) in phase.standby.items()
                },
            )
            for phase in self.phases
        ]
        return other


def _state(doing: Optional[dict]):
    return LOST if doing is None else tuple(doing.items())


@dataclass
class Followed:
    """A mission followed: the probabilities that it has failed by each
    step asked for and that it has not (each from its own states), the
    density of its failure there, the probability of failing in each phase,
    and how long it has been failed for by its end, on average."""

    lost: np.ndarray
    works: np.ndarray
    density: np.ndarray
    in_phase: List[float]
    lost_time: float


def compared(mission: Mission, steps, b: str):
    """What RePyability says of a mission, and of the block ``b`` in it,
    beside every state followed."""
    package = mission.package()
    names = [f"phase {j}" for j in range(len(mission.phases))]
    length = sum(phase.steps for phase in mission.phases)
    right = mission.follow(np.r_[steps, length])
    lost, t = right.lost[-1], np.asarray(steps) * mission.step
    yield Answer("PhasedMission.unreliability", package.unreliability, lost)
    yield Answer(
        "PhasedMission.reliability", package.reliability, right.works[-1]
    )

    def in_phases(values):
        return [values[name] for name in names]

    yield Answer(
        "PhasedMission.phase_failure_probabilities",
        lambda: in_phases(package.phase_failure_probabilities()),
        right.in_phase,
    )
    yield Answer(
        "PhasedMission.reliability_over_time",
        lambda: package.reliability_over_time(t),
        right.works[:-1],
    )
    yield Answer("PhasedMission.df", lambda: package.df(t), right.density[:-1])
    yield Answer(
        "PhasedMission.expected_mission_time",
        package.expected_mission_time,
        length * mission.step - right.lost_time,
    )
    if lost:  # (Not of a mission that cannot fail.)
        yield Answer(
            "PhasedMission.mean_time_to_failure",
            package.mean_time_to_failure,
            length * mission.step - right.lost_time / lost,
        )
    never = mission.holding(b, works=True).follow([length])
    gone = mission.holding(b, works=False).follow([length])
    yield Answer(
        "PhasedMission.birnbaum_importance",
        lambda: package.birnbaum_importance()[b],
        (
            gone.lost[-1] - never.lost[-1]
            if gone.lost[-1] < 0.5
            else never.works[-1] - gone.works[-1]
        ),
    )
    # A fall from one probability to another is measured by the two.
    yield Answer(
        "PhasedMission.failure_drivers",
        lambda: in_phases(package.failure_drivers().falls[b]),
        np.subtract(right.in_phase, never.in_phase),
        size=np.add(right.in_phase, never.in_phase),
    )


def steady(rng) -> Tuple[Mission, np.ndarray]:
    """A mission of blocks of steady lives, any of them standing by or
    repaired, drawn from the range, and steps to see it at: what
    ``standby_and_repair`` says."""
    shape = rng.choice(list(SHAPES))
    blocks = SHAPES[shape][0]
    share = np.exp(rng.uniform(np.log(1e-5), 0))
    means = {b: 1000 * np.exp(rng.uniform(-1, 1)) for b in blocks}
    lives = {b: Stages(((1.0, 1, 1 / means[b]),)) for b in blocks}
    repairs = {
        b: (
            Stages(((1.0, 1, 1 / (share * means[b] * rng.uniform(0.3, 1))),))
            if rng.random() < 0.8
            else None
        )
        for b in blocks
    }
    phases = []
    for j in range(rng.integers(1, 4)):
        standby, sure, not_needed = {}, set(), set()
        for b in rng.permutation(list(blocks)):
            u = rng.random()
            if u < 0.4:
                standby[str(b)] = (
                    float(rng.choice([0.0, 1.0, rng.uniform(0, 1)])),
                    float(rng.choice([1.0, rng.uniform(0.5, 1)])),
                )
            elif u < 0.5 and repairs[b] is None:
                sure.add(str(b))
            elif u < 0.6 and j:
                not_needed.add(str(b))
        phases.append(
            Phase(
                int(rng.integers(20, 100)),
                standby,
                frozenset(sure),
                frozenset(not_needed),
                int(rng.integers(1, len(blocks))),
            )
        )
    length = sum(phase.steps for phase in phases)
    # (One very long for its repairs takes the package minutes.)
    longest = min(100.0, 20_000 * share)
    lasts = 1000 * np.exp(rng.uniform(np.log(1e-3 * longest), np.log(longest)))
    mission = Mission(shape, lives, repairs, phases, lasts / length)
    return mission, np.unique(rng.integers(0, length, 6))


@drawn(HOW)
def standby_and_repair(rng):
    """Up to four blocks of steady lives through up to three phases, each
    setting which stand by, how (warm, or that may not start), which
    cannot fail and which are not needed; most of the blocks repaired, in
    times from a hundred-thousandth of their mean life up to all of it,
    over missions of up to a hundred mean lives, a mission of
    twenty thousand repairs and more left out (it is as well settled as a
    shorter one)."""
    mission, steps = steady(rng)
    yield from compared(mission, steps, str(rng.choice(list(mission.blocks))))


@drawn(HOW)
def simulated(rng):
    """Three blocks whose lives wear, some dead on arrival and some that
    never fail, and whose repairs have shapes of their own, one on standby,
    through two phases: simulated."""
    lives, repairs = {}, {}
    for b in "abc":
        k, mean = int(rng.integers(1, 4)), 1000 * np.exp(rng.uniform(-1, 0))
        lives[b] = Stages(((1.0, k, k / mean),), **some_shares(rng))
        if rng.random() < 0.3:  # or some that fail early, and spread to 3
            lives[b] = a_time(rng, mean, 2)
        mean *= within(rng, "mean repair or task, as a share of the mean life")
        repairs[b] = a_time(rng, mean, 2)
    spare = (float(rng.uniform(0, 1)), float(rng.uniform(0.7, 1)))
    phases = [
        Phase(int(rng.integers(20, 60)), {"c": spare}, k=2),
        Phase(
            int(rng.integers(20, 60)), {"b": spare}, k=int(rng.choice([1, 2]))
        ),
    ]
    mission = Mission("vote of three", lives, repairs, phases, 10.0)
    package = mission.package()
    right = mission.follow([])
    seed = int(rng.integers(1 << 30))
    yield Answer(
        "PhasedMission.reliability_interval",
        lambda: package.reliability_interval(20_000, seed=seed).estimate,
        1 - math.fsum(right.in_phase),
        standard_error=lambda r: math.sqrt(r * (1 - r) / 20_000),
    )


@problem(
    "closed form: the two-unit cold standby with one repair each, "
    "R(t) = (s1 e^(s2 t) - s2 e^(s1 t)) / (s1 - s2), s1 and s2 the roots of "
    "s^2 + (2 l + m) s + l^2"
)
def a_pair_taking_turns():
    """Two pumps, one on and one spare, each failing 1/100 an hour in use
    and repaired in ten hours on average, on a duty of 500 hours."""
    rate, repair, length = 0.01, 0.1, 500.0
    life = surv.Exponential.from_params([rate])
    fix = surv.Exponential.from_params([repair])
    mission = _pair(life, fix, length)
    with mpmath.workdps(40):
        lm, mu = mpmath.mpf("0.01"), mpmath.mpf("0.1")
        half = (2 * lm + mu) / 2
        apart = mpmath.sqrt(half**2 - lm**2)
        s1, s2 = -half + apart, -half - apart

        def lost(t):
            slow, fast = s1 * mpmath.exp(s2 * t), s2 * mpmath.exp(s1 * t)
            return 1 - (slow - fast) / (s1 - s2)

        def density(t):
            return (
                s1 * s2 * (mpmath.exp(s1 * t) - mpmath.exp(s2 * t)) / (s1 - s2)
            )

        area = mpmath.quad(lost, [0, 50, length])
        t = np.array([0.01, 1.0, 20.0, 150.0, 400.0])
        by, at = [[float(f(x)) for x in t] for f in (lost, density)]
        end = lost(length)
        b10 = mpmath.findroot(lambda x: lost(x) - mpmath.mpf("0.1"), 100)
        whole = float(length - area), float(length - area / end)
        ends, b10 = float(end), float(b10)
    yield Answer("PhasedMission.unreliability", mission.unreliability, ends)
    yield Answer(
        "PhasedMission.reliability_over_time",
        lambda: 1 - mission.reliability_over_time(t),
        by,
    )
    yield Answer("PhasedMission.df", lambda: mission.df(t), at)
    yield Answer("PhasedMission.bx_life", lambda: mission.bx_life(10.0), b10)
    yield Answer(
        "PhasedMission.expected_mission_time",
        mission.expected_mission_time,
        whole[0],
    )
    yield Answer(
        "PhasedMission.mean_time_to_failure",
        mission.mean_time_to_failure,
        whole[1],
    )
    # The spare is started once the first pump fails.
    yield Answer(
        "PhasedMission.summary takeovers",
        lambda: mission.summary().phases[0].takeovers["b"],
        -math.expm1(-rate * length),
    )


@problem(
    "closed form: no failure comes within a repair's time c of the one "
    "before, sum over k of e^(-l T) l^k (T - (k - 1) c)^k / k!"
)
def a_pair_repaired_in_a_fixed_time():
    """The same pumps, each back exactly twelve hours after it fails: the
    duty is lost by two failures less than that apart."""
    rate, repair, length = 0.01, 12.0, 500.0
    mission = _pair(
        surv.Exponential.from_params([rate]),
        surv.ExactEventTime.from_params(repair),
        length,
    )
    right = math.fsum(
        math.exp(k * math.log(rate * (length - (k - 1) * repair)))
        / math.factorial(k)
        for k in range(1, 1 + math.ceil(length / repair))
        if length > (k - 1) * repair
    )
    yield Answer(
        "PhasedMission.reliability_interval",
        lambda: mission.reliability_interval(100_000, seed=1).estimate,
        math.exp(-rate * length) * (1 + right),
        standard_error=lambda r: math.sqrt(r * (1 - r) / 100_000),
    )


def _pair(life, repair, length: float) -> PhasedMission:
    """Two blocks alike, one on standby for the other, both repaired."""
    rbd = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": life, "b": life},
    )
    return PhasedMission.from_diagram(
        rbd,
        [MissionPhase("duty", length, blocks={"b": "standby"})],
        repairability={"a": repair, "b": repair},
    )
