"""Components that need others to work, followed from state to state: the
right answers for diagrams with dependencies.

The rules are written here from the guide's words, not from the code's: a
``Plant`` is told what its parts are and what they need, and makes the
``Chain`` of its states (see ``accuracy/chain.py``). A part's life and its
repair are of one or more exponential stages in turn (an Erlang time), and
a new part may be dead on arrival or never fail.
"""

import itertools
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import (
    Any,
    Collection,
    Dict,
    FrozenSet,
    Hashable,
    List,
    Optional,
    Tuple,
)

import surpyval as surv

from repyability import FunctionalDependency, RepairableRBD
from repyability.rbd.helper_classes import PerfectReliability
from repyability.tests.accuracy.chain import Chain

#: What a part's life can be at, beside its stages 0, 1, ...: not begun
#: (put in, and not run yet), without an end, and at its end already.
FRESH, SOUND, DEAD = -1, -2, -3


@dataclass(frozen=True)
class Part:
    """A part: the rate of each stage of its life and of its repair
    (``inf``: mended at once), how many stages each has, and the share of
    new ones ``dead`` on arrival and ``sound`` for ever."""

    fails: float
    mends: float
    stages: int = 1
    mending: int = 1
    dead: float = 0.0
    sound: float = 0.0

    def spec(self) -> Dict[str, Any]:
        """As a ``RepairableRBD``'s component."""

        def time(rate, stages, **more):
            if stages == 1:
                return surv.Exponential.from_params([rate], **more)
            return surv.Gamma.from_params([stages, rate], **more)

        more = {}
        if self.dead:
            more["f0"] = self.dead
        if self.sound:
            more["lfp_p"] = 1.0 - self.sound
        return {
            "reliability": time(self.fails, self.stages, **more),
            "repairability": (
                "instant"
                if self.mends == math.inf
                else time(self.mends, self.mending)
            ),
        }


@dataclass(frozen=True)
class Need:
    """``k`` of the ``triggers`` are needed by each of the ``dependents``;
    without them it ``effect``: "runs" on, "stops" or "fails"."""

    triggers: Tuple[Hashable, ...]
    dependents: Tuple[Hashable, ...]
    effect: str
    k: int


#: A state: whether each part is up, and the stage it is in; and which wait
#: for a crew, the first to be served first.
State = Tuple[Tuple[Tuple[bool, int], ...], Tuple[int, ...]]


@dataclass
class Plant:
    """Parts drawn between ``"in"`` and ``"out"`` by ``edges`` (a node of
    ``votes`` works while so many of those that feed it do), some of which
    need others, with a crew for every job or so many ``crews``. Those
    ``held`` are up (True) or down (False) for good, and no crew's job. A
    shock fails the parts it names that are up, at once, at its rate
    (``shocks``)."""

    edges: List[Tuple[Hashable, Hashable]]
    parts: Dict[Hashable, Part]
    needs: List[Need]
    votes: Dict[Hashable, int] = field(default_factory=dict)
    crews: Optional[int] = None
    held: Dict[Hashable, bool] = field(default_factory=dict)
    shocks: Dict[Tuple[Hashable, ...], float] = field(default_factory=dict)

    def __post_init__(self):
        self.names = list(self.parts)
        self.place = {name: i for i, name in enumerate(self.names)}
        self._usable = lru_cache(maxsize=None)(self.usable)
        self._works = lru_cache(maxsize=None)(self.works)

    def rbd(self, specs: Dict[Hashable, dict] = {}, **more) -> RepairableRBD:
        """The diagram of it, with ``specs`` for its components' other
        keys and ``more`` arguments."""
        return RepairableRBD(
            self.edges,
            {
                **{
                    name: {**part.spec(), **specs.get(name, {})}
                    for name, part in self.parts.items()
                },
                **dict.fromkeys(self.votes, PerfectReliability),
            },
            k=self.votes or None,
            input_node="in",
            output_node="out",
            repair_crews=self.crews,
            dependencies=[
                FunctionalDependency(
                    list(need.triggers), need.dependents, need.effect, need.k
                )
                for need in self.needs
            ],
            **more,
        )

    def holding(self, name: Hashable, up: bool) -> "Plant":
        """The plant with a part held up or down."""
        return replace(self, held={**self.held, name: up})

    # -- what the system has ----------------------------------------------

    def fed(self, need: Need, usable: Collection[Hashable]) -> bool:
        """Whether a need is met by those ``usable`` (what is no part here
        always works)."""
        here = sum(t in usable or t not in self.parts for t in need.triggers)
        return here >= need.k

    def usable(self, up: FrozenSet[Hashable]) -> FrozenSet[Hashable]:
        """Those of use to the system, of those ``up``: the most of them
        that have what they need among themselves. (Any two such sets are
        one together, so there is a largest: all of them together.)"""
        found: set = set()
        for size in range(len(up), 0, -1):
            for some in itertools.combinations(sorted(up, key=str), size):
                if not found.issuperset(some) and all(
                    self.fed(need, some)
                    for need in self.needs
                    if any(d in some for d in need.dependents)
                ):
                    found |= set(some)
        return frozenset(found)

    def works(self, up: FrozenSet[Hashable]) -> bool:
        """Whether the system works with only those ``up`` of its
        parts."""
        usable = self._usable(up)

        def reached(node) -> bool:
            if node == "in":
                return True
            if node in self.parts and node not in usable:
                return False
            feeds = sum(reached(a) for a, b in self.edges if b == node)
            return feeds >= self.votes.get(node, 1)

        return reached("out")

    def cut_sets(self) -> List[FrozenSet[Hashable]]:
        """The smallest sets of parts that take the system down."""
        everyone = frozenset(self.names)
        found: List[FrozenSet[Hashable]] = []
        for size in range(len(everyone) + 1):
            for some in map(
                frozenset, itertools.combinations(self.names, size)
            ):
                if not any(c <= some for c in found) and not self._works(
                    everyone - some
                ):
                    found.append(some)
        return found

    # -- from state to state ----------------------------------------------

    def up(self, state: State) -> FrozenSet[Hashable]:
        return frozenset(
            name for name, (up, _) in zip(self.names, state[0]) if up
        )

    def running(self, state: State) -> FrozenSet[Hashable]:
        """The parts that are up and run: those that do not stand still
        for want of others."""
        up = self.up(state)
        usable = self._usable(up)
        return frozenset(
            name
            for name in up
            if all(
                self.fed(need, usable)
                for need in self.needs
                if need.effect != "runs" and name in need.dependents
            )
        )

    def put(self, state: State, i: int, up: bool, stage: int) -> State:
        """The state with the part at ``i`` up or down, at ``stage``."""
        parts = list(state[0])
        parts[i] = (up, stage)
        return tuple(parts), state[1]

    def failed(self, state: State, names, ran) -> Tuple[State, list]:
        """The state once the parts named have failed, before any is
        mended, and the parts that failed: they, and those of ``ran`` (the
        lives that ran just before) that go with them."""
        before = self._usable(self.up(state))
        gone: List[Hashable] = []
        due = names = [name for name in self.names if name in names]
        while due:
            i = self.place[due[0]]
            gone.append(due[0])
            jobs = set(self.names) - self.up(state) - set(self.held)
            busy = len(jobs) - len(state[1])
            state = self.put(state, i, False, 0)
            if self.crews is not None and busy >= self.crews:
                state = state[0], (*state[1], i)
            usable = self._usable(self.up(state))
            due = [
                part
                for part in self.names
                if part not in gone
                and (
                    part in names
                    or part in ran
                    and any(
                        self.fed(need, before) and not self.fed(need, usable)
                        for need in self.needs
                        if need.effect == "fails" and part in need.dependents
                    )
                )
            ]
        return state, gone

    def mended(self, state: State, i: int) -> State:
        """The state once the repair of the part at ``i`` ends, and its
        crew has taken the next job."""
        return self.put(state, i, True, FRESH)[0], state[1][1:]

    def settled(self, state: State, ran) -> List[Tuple[float, State, dict]]:
        """What the state comes to in no time, each with its probability
        and what it counts: the parts that start (some of them dead), those
        that fail then, and the repairs that take no time, in that order,
        one after another. ``ran``: the lives that ran just before."""
        running = self.running(state)
        for i, (up, stage) in enumerate(state[0]):
            if up and stage == FRESH and self.names[i] in running:
                part = self.parts[self.names[i]]
                if self.names[i] in self.held:
                    continue
                chances = (
                    (1.0 - part.dead - part.sound, 0),
                    (part.sound, SOUND),
                    (part.dead, DEAD),
                )
                return [
                    (chance * p, after, counts)
                    for chance, begins in chances
                    if chance > 0.0
                    for p, after, counts in self.settled(
                        self.put(state, i, True, begins), ran
                    )
                ]
        for i, (up, stage) in enumerate(state[0]):
            if up and stage == DEAD:
                return self.after(state, [self.names[i]], ran)
        for i, (up, _) in enumerate(state[0]):
            name = self.names[i]
            if not (up or i in state[1] or name in self.held):
                if self.parts[name].mends == math.inf:
                    return self.settled(self.mended(state, i), ran)
        return [(1.0, state, {})]

    def after(self, state: State, names, ran, by=None) -> list:
        """What a state comes to as the parts named fail: ``settled``,
        with what the failures count (a system's failure as made by them,
        or by the shock ``by``)."""
        after, gone = self.failed(state, names, ran)
        counts: Dict[Any, float] = {("failures", part): 1.0 for part in gone}
        if self._works(self.up(state)) and not self._works(self.up(after)):
            counts["system failures"] = 1.0
            counts["system failures by", *(by or names)] = 1.0
        out = []
        for p, last, more in self.settled(after, ran - set(gone)):
            both = dict(counts)
            for key, value in more.items():
                both[key] = both.get(key, 0.0) + value
            out.append((p, last, both))
        return out

    def moves(self, state: State) -> list:
        out = []
        running = self.running(state) - set(self.held)
        for i, (up, stage) in enumerate(state[0]):
            name = self.names[i]
            part = self.parts[name]
            if up and name in running and stage != SOUND:
                rate, last = part.fails, stage + 1 == part.stages
                comes = (
                    self.after(state, [name], running)
                    if last
                    else [(1.0, self.put(state, i, True, stage + 1), {})]
                )
            elif not (up or i in state[1] or name in self.held):
                rate, last = part.mends, stage + 1 == part.mending
                comes = (
                    self.settled(self.mended(state, i), running)
                    if last
                    else [(1.0, self.put(state, i, False, stage + 1), {})]
                )
            else:
                continue
            out += [(rate * p, after, counts) for p, after, counts in comes]
        for names, rate in self.shocks.items():
            hit = (set(names) & self.up(state)) - set(self.held)
            if hit:
                comes = self.after(state, hit, running, names)
                out += [(rate * p, after, more) for p, after, more in comes]
        return out

    def gains(self, state: State) -> dict:
        up = self.up(state)
        out = {("down", name): 1.0 for name in self.names if name not in up}
        if not self._works(up):
            out["system down"] = 1.0
        return out

    def begins(self, down: Tuple[Hashable, ...] = ()) -> tuple:
        """The probability of each state at 0, and what the start counts:
        every part new, but for those ``down`` in a repair that starts
        then."""
        down = (*down, *(name for name, up in self.held.items() if not up))
        first = tuple((n not in down, -(n not in down)) for n in self.names)
        start: dict = {}
        begun: dict = {}
        for p, state, counts in self.settled((first, ()), frozenset()):
            start[state] = start.get(state, 0.0) + p
            for key, value in counts.items():
                begun[key] = begun.get(key, 0.0) + p * value
        return start, begun

    def chain(self, down: Tuple[Hashable, ...] = ()) -> Chain:
        """Its states, from every part new or from some ``down``."""
        start, begun = self.begins(down)
        return Chain(start, self.moves, self.gains, begun=begun)

    def until_failure(
        self, down: Tuple[Hashable, ...] = (), again: bool = False
    ) -> Chain:
        """Its states until the system first fails, or is down at the
        start: ``None`` from then on, or, ``again``, the start over
        again, each time counted as an ``"end"``."""
        start: dict = {}
        for state, p in self.begins(down)[0].items():
            key = state if self._works(self.up(state)) else None
            start[key] = start.get(key, 0.0) + p
        alive = {s: p for s, p in start.items() if s is not None}

        def moves(state):
            if state is None:
                return []
            out = []
            for rate, after, counts in self.moves(state):
                if "system failures" not in counts:
                    out.append((rate, after, {}))
                elif again:
                    total = sum(alive.values())
                    out += [
                        (rate * p / total, first, {"ends": 1.0})
                        for first, p in alive.items()
                    ]
                else:
                    out.append((rate, None, {}))
            return out

        return Chain(alive if again else start, moves)

    def mean_until_failure(self, down: Tuple[Hashable, ...] = ()) -> float:
        """The mean time until the system first fails: 0 for the share of
        starts with it down."""
        start = self.begins(down)[0]
        alive = sum(p for s, p in start.items() if self._works(self.up(s)))
        return alive / self.until_failure(down, True).long_run()["ends"]


#: Small systems: their edges, and how many of those that feed a node it
#: needs.
SHAPES: List[Tuple[List[Tuple[str, str]], Dict[str, int]]] = [
    (
        [("in", "a"), ("in", "b"), ("a", "c"), ("b", "c"), ("c", "out")],
        {},
    ),
    (
        [("in", "a"), ("a", "out"), ("in", "b"), ("b", "c"), ("c", "out")],
        {},
    ),
    (
        [("in", "a"), ("in", "b"), ("in", "c")]
        + [("a", "v"), ("b", "v"), ("c", "v"), ("v", "out")],
        {"v": 2},
    ),
    ([("in", "a"), ("a", "b"), ("b", "out")], {}),
]


def draw(rng) -> Plant:
    """A plant drawn at random: a small system, its parts in any order,
    with one or two supplies that are not drawn, and one to three needs of
    any effect, among any of them (rings included). A repair takes 1 to 100
    hours on average, or no time, and a life 1 to 1,000 repairs. Every
    supply feeds something the system has."""
    while True:
        edges, votes = SHAPES[rng.integers(len(SHAPES))]
        names = [n for n in "abc" if any(n in edge for edge in edges)]
        names += ["s", "u"][: rng.integers(1, 3)]
        parts = {}
        for i in rng.permutation(len(names)):
            mends = 10.0 ** rng.uniform(-2, 0)
            fails = mends * 10.0 ** rng.uniform(-3, 0)
            parts[names[i]] = Part(
                fails, math.inf if rng.random() < 0.15 else mends
            )
        needs = []
        for _ in range(rng.integers(1, 4)):
            some = [str(name) for name in rng.permutation(names)]
            first = int(rng.integers(1, 3))
            last = first + min(int(rng.integers(1, 3)), len(some) - first)
            effect = rng.choice(["stops", "fails", "runs"], p=[0.4, 0.4, 0.2])
            needs.append(
                Need(
                    tuple(some[:first]),
                    tuple(some[first:last]),
                    str(effect),
                    int(rng.integers(1, first + 1)),
                )
            )
        crews = [None, None, 1, 2][rng.integers(4)]
        feeds = {node for edge in edges for node in edge}
        for _ in names:
            for need in needs:
                if feeds & set(need.dependents):
                    feeds |= set(need.triggers)
        if feeds.issuperset(parts):
            return Plant(edges, parts, needs, votes, crews)


def generalised(plant: Plant, rng) -> Plant:
    """The plant with lives and repairs of one to three stages, and some
    parts dead on arrival or never failing by chance."""
    return replace(
        plant,
        parts={
            name: replace(
                part,
                stages=int(rng.integers(1, 4)),
                mending=(
                    1 if part.mends == math.inf else int(rng.integers(1, 3))
                ),
                dead=(
                    0.0
                    if part.mends == math.inf
                    else float(rng.choice([0.0, 0.0, 0.2]))
                ),
                sound=float(rng.choice([0.0, 0.0, 0.15])),
            )
            for name, part in plant.parts.items()
        },
    )
