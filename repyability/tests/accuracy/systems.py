"""Repairable systems described once and worked out twice: ``System.rbd()``
builds RePyability's diagram, and ``System.chain()`` writes the same
system's rules for a ``Chain``, from the guide's words.

Every time in one is made of exponential stages (``Stages``), so that the
chain is exact, while RePyability is given an ordinary surpyval model of
it: an exponential, a gamma, or a mixture of gammas.
"""

import math
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from itertools import product
from typing import Dict, Hashable, List, Optional, Tuple

import surpyval as surv

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.chain import Chain


@dataclass(frozen=True)
class Stages:
    """A time made of exponential stages. Each route is ``(share, stages,
    rate)``: taken with that chance, its stages one after another at that
    rate. ``at_once`` is the share of no length (dead on arrival) and
    ``never`` the share that never ends."""

    routes: Tuple[Tuple[float, int, float], ...]
    at_once: float = 0.0
    never: float = 0.0

    @property
    def mean(self) -> float:
        """The mean of those that end, and are not over at once."""
        return sum(share * k / rate for share, k, rate in self.routes)

    @property
    def spread(self) -> float:
        """The standard deviation over the mean."""
        square = sum(s * k * (k + 1) / r**2 for s, k, r in self.routes)
        return math.sqrt(square / self.mean**2 - 1)

    def model(self):
        """The surpyval model with this time."""
        if len(self.routes) > 1:
            return surv.MixtureModel.from_params(
                surv.Gamma,
                [[float(k), rate] for _, k, rate in self.routes],
                [share for share, _, _ in self.routes],
            )
        ((_, k, rate),) = self.routes
        shares = {}
        if self.at_once:
            shares["f0"] = self.at_once
        if self.never:
            shares["lfp_p"] = 1 - self.never
        if k == 1:
            return surv.Exponential.from_params([rate], **shares)
        return surv.Gamma.from_params([float(k), rate], **shares)

    def begins(self, age: float = 0.0):
        """``(chance, stage)`` for one of some length as it starts, or
        having lasted to ``age``. A stage is ``(route, stages left)``."""
        found = []
        never = self.never / (1 - self.at_once)
        for i, (share, k, rate) in enumerate(self.routes):
            for done in range(k if age else 1):
                past = math.exp(-rate * age) * (rate * age) ** done
                past *= (1 - never) * share / math.factorial(done)
                found.append((past, (i, k - done)))
        if never:
            found.append((never, (None, 1)))
        total = math.fsum(chance for chance, _ in found)
        return [(chance / total, stage) for chance, stage in found]

    def rate(self, stage) -> float:
        return 0.0 if stage[0] is None else self.routes[stage[0]][2]


def following(outcomes, counts):
    """``outcomes`` with ``counts`` added to what each counts."""
    return [
        (chance, state, dict(Counter(counts) + Counter(more)))
        for chance, state, more in outcomes
    ]


@dataclass(frozen=True)
class Unit:
    """One component. ``repair`` None mends it in no time. ``replaced``
    is block replacement, ``(every, time)`` with a time of None for one in
    no time. ``tested`` hides its failures until a test finds them,
    ``(every, first, time, found, full)``: the share of failures an
    ordinary test finds, and how many tests apart the full ones are, which
    find them all. What is set on the clock is in whole steps.

    A state is what the unit is doing and the stage it is at: ``("up",
    stage)``, ``("repair", stage)``, ``("task", stage)`` for planned
    maintenance, ``("hidden", seen)`` once failed, until a test sees it,
    and ``("test", stage, state after)``."""

    life: Stages
    repair: Optional[Stages] = None
    replaced: Optional[Tuple[int, Optional[Stages]]] = None
    tested: Optional[Tuple[int, int, Optional[Stages], float, int]] = None
    age: float = 0.0

    def spec(self, step: float) -> dict:
        """The unit as RePyability is given it."""

        def length(time):
            return "instant" if time is None else time.model()

        spec = {
            "reliability": self.life.model(),
            "repairability": length(self.repair),
        }
        if self.replaced:
            every, time = self.replaced
            spec["preventive"] = {
                "policy": "block",
                "interval": every * step,
                "duration": length(time),
            }
        if self.tested:
            every, first, time, found, full = self.tested
            spec["inspection"] = {
                "interval": every * step,
                "duration": length(time),
            }
            if first != every:
                spec["inspection"]["offset"] = first * step
            if found < 1:
                spec["inspection"]["coverage"] = found
                spec["inspection"]["full_test"] = full * every * step
        return spec

    def new(self, age: float = 0.0):
        """What a unit put into service does, or one up at an age: ``(chance,
        state, counts)``. One dead on arrival fails at once."""
        up = [(c, ("up", s), {}) for c, s in self.life.begins(age)]
        dead = 0.0 if age else self.life.at_once
        if not dead:
            return up
        up = [((1 - dead) * chance, *rest) for chance, *rest in up]
        if self.repair is None and not self.tested:
            again = {"failures": dead / (1 - dead)}
            again["corrective"] = again["failures"]
            return [(chance / (1 - dead), s, again) for chance, s, _ in up]
        return up + [(dead * c, s, n) for c, s, n in self.failed()]

    def failed(self):
        """What a failure leads to."""
        if self.tested:
            found = self.tested[3]
            return [
                (chance, ("hidden", seen), {"failures": 1.0})
                for chance, seen in ((found, True), (1 - found, False))
                if chance
            ]
        return following(self.mending(), {"failures": 1.0, "corrective": 1.0})

    def mending(self):
        """What follows as a repair starts."""
        if self.repair is None:
            return self.new()
        return [(c, ("repair", s), {}) for c, s in self.repair.begins()]

    def moves(self, state):
        """``(rate, state after, counts)`` from a state."""
        doing, stage = state[:2]
        if doing == "hidden":
            return []
        time = {
            "up": self.life,
            "repair": self.repair,
            "task": self.replaced and self.replaced[1],
            "test": self.tested and self.tested[2],
        }[doing]
        rate, (route, left) = time.rate(stage), stage
        if not rate:
            return []
        if left > 1:
            return [(rate, (doing, (route, left - 1), *state[2:]), {})]
        if doing == "up":
            after = self.failed()
        elif doing != "test":
            after = self.new()
        elif state[2] == "failed":
            after = self.mending()
        else:
            after = [(1.0, state[2], {})]
        return [(rate * chance, s, counts) for chance, s, counts in after]

    def due(self, t: int):
        """The rule of the work due at step ``t``, if any is."""
        if self.replaced and t % self.replaced[0] == 0:
            return self.replacement
        if self.tested:
            every, first, _, _, full = self.tested
            nth, left = divmod(t - first % every, every)
            if not left:
                return partial(self.test, full=nth % full == 0)
        return None

    def replacement(self, state):
        """What a block replacement does: nothing to one that is down."""
        if state[0] != "up":
            return [(1.0, state, {})]
        time = self.replaced[1]
        if time is None:
            after = self.new()
        else:
            after = [(c, ("task", s), {}) for c, s in time.begins()]
        return following(after, {"preventive": 1.0})

    def test(self, state, full: bool):
        """What a test does; one due in a repair or a test is not done."""
        if state[0] not in ("up", "hidden"):
            return [(1.0, state, {})]
        found = state[0] == "hidden" and (state[1] or full)
        time = self.tested[2]
        if time is None:
            after = self.mending() if found else [(1.0, state, {})]
        else:
            # The unit is off line for the test, and does not age.
            then = "failed" if found else state
            after = [(c, ("test", s, then), {}) for c, s in time.begins()]
        # A failure is found, and its repair charged, at the test's start.
        counts = {"inspections": 1.0, "corrective": float(found)}
        return following(after, counts)


def is_planned(state) -> bool:
    """Whether planned work alone holds a unit off line: a replacement, or
    a test of a working one."""
    return state[0] == "task" or state[0] == "test" and state[2][0] == "up"


@dataclass
class System:
    """Units in a diagram of ``edges`` from ``"s"`` to ``"t"``, with
    ``votes`` (``{node: k}``, junctions that need ``k`` of the branches into
    them). ``step`` is the length of the clock's step."""

    units: Dict[Hashable, Unit]
    edges: List[Tuple[Hashable, Hashable]]
    votes: Dict[Hashable, int] = field(default_factory=dict)
    step: float = 1.0
    crews: Optional[int] = None
    _known: Dict[frozenset, bool] = field(default_factory=dict, repr=False)

    def rbd(self, **options) -> RepairableRBD:
        nodes = {
            name: unit.spec(self.step) for name, unit in self.units.items()
        }
        nodes |= {vote: PerfectReliability for vote in self.votes}
        if self.crews is not None:
            options["repair_crews"] = self.crews
        return RepairableRBD(self.edges, nodes, k=self.votes, **options)

    @property
    def state(self) -> Optional[dict]:
        """The start, for ``state=``: None from new."""
        ages = {
            name: NodeState(age=unit.age)
            for name, unit in self.units.items()
            if unit.age
        }
        return ages or None

    def works(self, up) -> bool:
        """Whether the system works with the units ``up`` working."""
        into: Dict[Hashable, list] = {}
        for a, b in self.edges:
            into.setdefault(b, []).append(a)

        def passes(node) -> bool:
            if node == "s":
                return True
            if node in self.units and node not in up:
                return False
            return sum(map(passes, into[node])) >= self.votes.get(node, 1)

        return passes("t")

    def working(self, state, without=None, planned: bool = False) -> bool:
        """Whether it works in a state of the chain, the unit in place
        ``without`` taken as down, and with ``planned`` those held off line
        by planned work alone taken as up."""
        up = frozenset(
            name
            for i, (name, unit) in enumerate(zip(self.units, state))
            if i != without
            and (unit[0] == "up" or planned and is_planned(unit))
        )
        if up not in self._known:
            self._known[up] = self.works(up)
        return self._known[up]

    def chain(self, stop: bool = False) -> Chain:
        """The system's rules, for a chain whose states list each unit's.
        With ``stop``, it is followed only to its first failure."""
        names = list(self.units)
        units = list(self.units.values())
        works = self.working

        def counts_of(outcome) -> Counter:
            """Each unit's counts, under ``(name, count)``."""
            return Counter(
                {
                    (name, count): amount
                    for name, more in zip(names, outcome)
                    for count, amount in more.items()
                }
            )

        def failures(state, i, more) -> float:
            """The system's failures by those of the unit in place ``i``:
            each is one if the system works with it up, and not without."""
            up = (*state[:i], ("up", None), *state[i + 1 :])
            if more.get("failures") and works(up) and not works(state, i):
                return more["failures"]
            return 0.0

        def moves(state):
            if stop and not works(state):
                return
            for i, unit in enumerate(units):
                for rate, after, more in unit.moves(state[i]):
                    counts = {(names[i], c): v for c, v in more.items()}
                    counts["failures"] = failures(state, i, more)
                    yield rate, (*state[:i], after, *state[i + 1 :]), counts

        def gains(state):
            counts = {
                (name, "downtime"): 1.0
                for name, unit in zip(names, state)
                if unit[0] != "up"
            }
            if not works(state):
                counts["downtime"] = 1.0
                if works(state, planned=True):
                    counts["planned downtime"] = 1.0
            return counts

        def task(due):
            """What happens at a time with these units' work due: each
            unit's rule, or none, by its place."""

            def rule(state):
                if stop and not works(state):
                    return [(1.0, state, {})]
                each = [
                    rule_of(unit) if rule_of else [(1.0, unit, {})]
                    for rule_of, unit in zip(due, state)
                ]
                found = []
                for outcome in product(*each):
                    chances, after, more = zip(*outcome)
                    counts = counts_of(more)
                    # At one instant the units taken off line stop first.
                    now = tuple(
                        then if is_planned(then) else unit
                        for unit, then in zip(state, after)
                    )
                    if works(state) and not works(now):
                        counts["planned outages"] = 1.0
                    # Then those back in no time start, one by one; one
                    # dead on arrival fails before the next is back.
                    for i, then in enumerate(after):
                        counts["failures"] += failures(now, i, more[i])
                        now = (*now[:i], then, *now[i + 1 :])
                    found.append((math.prod(chances), after, counts))
                return found

            return rule

        tasks = {
            t: task([unit.due(t) for unit in units])
            for t in self._times(self.period)
        }
        start: Counter = Counter()
        begun: Counter = Counter()
        for outcome in product(*(unit.new(unit.age) for unit in units)):
            chances, state, more = zip(*outcome)
            chance = math.prod(chances)
            start[state] += chance
            # Those dead on arrival all fail at once.
            counts = counts_of(more)
            counts["failures"] = float(not works(state))
            for count, amount in counts.items():
                begun[count] += chance * amount
        return Chain(start, moves, gains, tasks, begun)

    @property
    def period(self) -> Optional[int]:
        """How long the work set on the clock takes to repeat, in steps
        (None with none)."""
        every = [u.replaced[0] for u in self.units.values() if u.replaced]
        every += [
            u.tested[0] * u.tested[4] for u in self.units.values() if u.tested
        ]
        return math.lcm(*every) if every else None

    def _times(self, until) -> List[int]:
        """When any unit has work due, above 0 and up to ``until``."""
        found: set = set()
        if until is None:
            return []
        for unit in self.units.values():
            if unit.replaced:
                found |= set(
                    range(unit.replaced[0], until + 1, unit.replaced[0])
                )
            if unit.tested:
                every, first = unit.tested[:2]
                found |= set(range(first, until + 1, every))
        return sorted(found)

    def schedule(self, until: int):
        """``(time, task)`` up to ``until``, for ``Chain.follow``."""
        period = self.period
        if period is None:
            return []
        return [(t, (t - 1) % period + 1) for t in self._times(until)]
