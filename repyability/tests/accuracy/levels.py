"""Components at one of several levels, which wear before they fail: what a
fault tree's level gates ask of them. Every state is counted, a component at
each of its levels in turn."""

import functools
import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from repyability import DegradingNode, FaultTree, MarkovComponent
from repyability.tests.accuracy import fault_trees, repairable, shared
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.diagrams import ended, rows
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Stages

HOW = "every level of every component counted"
CHAIN = "every state followed (chain.Chain), its rules from the guide"
SAID = "FaultTree."


@dataclass
class ByLevel:
    """The ``gates`` of a tree, by what their words say, over components
    each at one of its ``levels``, the best first and 0 the last. An event
    that occurs or does not is at 1 until it has occurred."""

    gates: Dict[str, tuple]
    levels: Dict[str, Tuple[float, ...]]
    top: str = "top"

    def occurs(self, name, at) -> bool:
        """Whether a gate or an event is in effect, the components at the
        levels ``at``."""
        if name not in self.gates:
            return at[name] == 0
        kind, *of, inputs = self.gates[name]
        if kind == "level":
            return at[inputs[0]] <= of[0]
        count = sum(self.occurs(each, at) for each in inputs)
        return {
            "or": count >= 1,
            "and": count == len(inputs),
            "vote": bool(of) and count >= of[0],
        }[kind]

    @functools.cached_property
    def states(self):
        """Every state: each component's level, and the gates in effect."""
        found = []
        for each in itertools.product(*self.levels.values()):
            at = dict(zip(self.levels, each))
            found.append((at, {g for g in self.gates if self.occurs(g, at)}))
        return found

    @functools.cached_property
    def asked(self):
        """``{event: (component, level)}`` for each level that the gates ask
        whether a component is at or worse than, by the event's name."""
        found = {}
        for name, levels in self.levels.items():
            at = {
                of[0] if kind == "level" else 0.0
                for kind, *of, inputs in self.gates.values()
                if name in inputs
            }
            for level in sorted(at, reverse=True):
                event = name if levels == (1.0, 0.0) else (name, level)
                found[event] = name, level
        return found

    def chance(self, each, gate=None, **held):
        """The chance of ``gate`` (the top without one), each component at
        each of its levels with the chances ``each`` gives it, and those
        ``held`` at one of the levels given."""
        whole: Any = 0.0
        part: Any = 0.0
        for at, on in self.states:
            if all(at[name] in some for name, some in held.items()):
                chance = math.prod(each[name][at[name]] for name in at)
                whole = whole + chance
                if (gate or self.top) in on:
                    part = part + chance
        return part / whole if held else part

    def beside(self, event):
        """A step better than the level of ``event``: the next that the
        tree asks about, or the best of all."""
        name, level = self.asked[event]
        better = [x for one, x in self.asked.values() if one == name]
        return min(
            (x for x in better if x > level), default=self.levels[name][0]
        )

    def pivotal(self, each, event):
        """The chance that the others leave it to the component of
        ``event``: the top in effect with it at that level, and not with it
        a step better."""
        name, level = self.asked[event]
        better, found = self.beside(event), 0.0
        others = {x: of for x, of in self.levels.items() if x != name}
        for at in itertools.product(*others.values()):
            rest = dict(zip(others, at))
            if self.occurs(self.top, rest | {name: level}) and not (
                self.occurs(self.top, rest | {name: better})
            ):
                found = found + math.prod(each[x][rest[x]] for x in rest)
        return found

    @functools.cached_property
    def cuts(self):
        """The smallest sets of the events that bring the top about: those
        of the states that it is in effect in, and is not once any one of
        its components is a step better."""
        steps = {
            name: [None, *(e for e, (x, _) in self.asked.items() if x == name)]
            for name in self.levels
        }

        def happens(events):
            at = {
                name: self.levels[name][0] if e is None else self.asked[e][1]
                for name, e in zip(steps, events)
            }
            return self.occurs(self.top, at)

        return {
            frozenset(e for e in events if e is not None)
            for events in itertools.product(*steps.values())
            if happens(events)
            and not any(
                happens(
                    (*events[:i], each[each.index(e) - 1], *events[i + 1 :])
                )
                for i, (e, each) in enumerate(zip(events, steps.values()))
                if e is not None
            )
        }


def some_levels(rng, most=4) -> Tuple[float, ...]:
    """Three levels, or up to ``most``, the best first and the last 0."""
    better = rng.choice(np.arange(1, 11), rng.integers(2, most), False)
    return (*(10.0 * np.sort(better)[::-1]), 0.0)


def a_tree(rng, levels) -> ByLevel:
    """A tree that asks about two of the levels of each component that has
    three or more, and whether each of the others has occurred."""
    gates: Dict[str, tuple] = {}
    asks = []
    for name, each in levels.items():
        if len(each) == 2:
            asks.append(name)
            continue
        for level in rng.choice(each[1:], 2, replace=False):
            if level or rng.random() < 0.5:
                asks.append(f"{name} at {level:g}")
                gates[asks[-1]] = "level", float(level), [name]
            else:
                asks.append(name)  # It has failed.
    tree = fault_trees.a_tree(rng, len(asks))
    called = dict(zip(tree.parts, asks))
    for gate, (*kind, inputs) in tree.gates.items():
        gates[gate] = (*kind, [called.get(name, name) for name in inputs])
    return ByLevel(gates, levels)


@problem(
    "published: A. B. Huseby, M. Kalinowska and T. Abrahamsen, Birnbaum "
    "criticality and importance measures for multistate systems with "
    "repairable components, Probability in the Engineering and Informational "
    "Sciences, 2020, Example 4.3, pages 13 and 14"
)
def the_worse_of_two_components():
    """A system at the worse of the levels, 0, 1 or 2, of its two components,
    each at one for 2.5, 3.5 or 4 on average before it changes: the share of
    the time at each level, and the chance that a component's next change
    changes the system, which adds up what each level does."""
    stays = {0: 2.5, 1: 3.5, 2: 4.0}
    for goes, printed in (
        (
            {
                "one": [[0.1, 0.3, 0.6], [0.6, 0.1, 0.3], [0.3, 0.6, 0.1]],
                "two": [[0.7, 0.1, 0.2], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],
            },
            {"one": 0.55425, "two": 0.18475},
        ),
        (
            {
                "one": [[0.0, 0.1, 0.9], [0.9, 0.0, 0.1], [0.1, 0.9, 0.0]],
                "two": [[0.0, 0.9, 0.1], [0.1, 0.0, 0.9], [0.9, 0.1, 0.0]],
            },
            {"one": 0.61175, "two": 0.62575},
        ),
    ):
        parts = {
            name: MarkovComponent(
                [2, 1, 0],
                {
                    (u, v): chance / stays[u]
                    for u, row in enumerate(chances)
                    for v, chance in enumerate(row)
                    if u != v and chance
                },
                capacity={level: float(level) for level in stays},
            )
            for name, chances in goes.items()
        }
        trees = {
            level: FaultTree(
                {
                    "worse": ("or", ["one low", "two low"]),
                    "one low": ("level", level, ["one"]),
                    "two low": ("level", level, ["two"]),
                },
                parts,
            )
            for level in (0, 1)
        }
        yield Answer(
            SAID + "mean_unavailability",
            lambda trees=trees: [
                trees[level].mean_unavailability() for level in trees
            ],
            [1 - 0.75**2, 1 - 0.40**2],
        )
        # (Long after the start, and between two levels what is asked about
        # is the worse of the two.)
        share = {0: 0.25, 1: 0.35, 2: 0.40}

        def changes(name, trees=trees, goes=goes):
            does = {
                level: tree.birnbaum_importance(1e4)[name, level]
                for level, tree in trees.items()
            }
            return sum(
                share[u] * goes[name][u][v] * does[min(u, v)]
                for u in stays
                for v in stays
                if u != v
            )

        for name, right in printed.items():
            yield Answer(
                SAID + "birnbaum_importance",
                functools.partial(changes, name),
                right,
            )


@drawn(HOW)
def what_each_level_does(rng):
    """Two components of three or four levels and two events under a tree
    that asks about two of the levels of each: how likely every gate is,
    what each level does to the top, and the levels that together bring it
    about."""
    levels = {"pump": some_levels(rng), "drum": some_levels(rng)}
    levels |= {"valve": (1.0, 0.0), "peak": (1.0, 0.0)}
    tree, each, given = a_tree(rng, levels), {}, {}
    for name, of in levels.items():
        worse = 10 ** rng.uniform(-6, -0.5, len(of) - 1) / (len(of) - 1)
        each[name] = dict(zip(of, (1 - worse.sum(), *worse)))
        given[name] = each[name] if len(of) > 2 else float(worse[0])
    asked, events = FaultTree(tree.gates, given), [*tree.asked]
    top = tree.chance(each)
    yield Answer(SAID + "top_event_probability", asked.ff, top)
    yield Answer(
        SAID + "gate_probabilities",
        rows(tree.gates, asked.gate_probabilities),
        [tree.chance(each, gate) for gate in tree.gates],
    )
    chance, worse, better, changes = {}, {}, {}, {}
    for event, (name, level) in tree.asked.items():
        at = {x for x in levels[name] if x <= level}
        chance[event] = sum(each[name][x] for x in at)
        worse[event] = tree.chance(each, **{name: at})
        better[event] = tree.chance(each, **{name: {*levels[name]} - at})
        changes[event] = tree.pivotal(each, event)
    known = functools.cache(asked.conditional_probabilities)
    for field, right in (
        ("given_occurred", worse),
        ("given_not_occurred", better),
    ):
        yield Answer(
            SAID + "conditional_probabilities " + field,
            rows(events, lambda field=field: getattr(known(), field)),
            [*right.values()],
        )
    for name, right in {
        "birnbaum_importance": changes,
        "criticality_importance": {
            e: changes[e] * chance[e] / top for e in events
        },
        "risk_achievement_worth": {e: worse[e] / top for e in events},
        "risk_reduction_worth": {
            e: top / better[e] if better[e] else math.inf for e in events
        },
    }.items():
        yield Answer(
            SAID + name,
            rows(events, getattr(asked, name)),
            [right[e] for e in events],
        )
    yield Answer(
        SAID + "minimal_cut_sets",
        lambda: float({*asked.minimal_cut_sets()} == tree.cuts),
        1.0,
    )
    likely = {
        cut: math.prod(chance[event] for event in cut) for cut in tree.cuts
    }
    yield Answer(
        SAID + "ranked_cut_sets probability",
        lambda: [
            next(
                x.probability for x in asked.ranked_cut_sets() if x.events == c
            )
            for c in likely
        ],
        [*likely.values()],
    )


@dataclass(frozen=True)
class Worn:
    """A component that goes from stage to stage, each ``(level, how long)``,
    until the last ends and it has failed; its ``repair``, if it has one,
    makes it new. A state is ``(which stage, how far)``."""

    stages: Tuple[Tuple[float, Stages], ...]
    repair: Optional[Stages] = None

    @property
    def levels(self):
        return (*(level for level, _ in self.stages), 0.0)

    def given(self):
        """The component as RePyability is given it."""
        life: Any = DegradingNode([(x, t.model()) for x, t in self.stages])
        if len(self.stages) == 1:
            life = self.stages[0][1].model()
        if self.repair is None:
            return life
        return {"reliability": life, "repairability": self.repair.model()}

    def begins(self, j=0):
        """``(chance, state)`` as stage ``j`` begins, one over at once left
        behind."""
        if j == len(self.stages):
            left = self.repair.begins() if self.repair else [(1.0, None)]
            return [(chance, (j, stage)) for chance, stage in left]
        time = self.stages[j][1]
        now, on = time.at_once, 1 - time.at_once
        found = [(on * chance, (j, stage)) for chance, stage in time.begins()]
        if now:
            found += [(now * chance, s) for chance, s in self.begins(j + 1)]
        return found

    def at(self, state) -> float:
        """Its level."""
        return self.levels[state[0]]

    def moves(self, state):
        """``(rate, whether it is new, the state after)``."""
        j, stage = state
        if stage is None:
            return
        time = (*(time for _, time in self.stages), self.repair)[j]
        rate, (route, left) = time.rate(stage), stage
        if left > 1:
            yield rate, False, (j, (route, left - 1))
            return
        new = j == len(self.stages)
        for chance, after in self.begins(0 if new else j + 1):
            yield rate * chance, new, after


@dataclass(frozen=True)
class Moving:
    """A component whose state changes at constant ``rates``, ``carries``
    the level of each; it begins in the first."""

    carries: Dict[str, float]
    rates: Dict[Tuple[str, str], float]

    @property
    def levels(self):
        return tuple(sorted({*self.carries.values()}, reverse=True))

    def given(self):
        return MarkovComponent(
            [*self.carries], self.rates, capacity=self.carries
        )

    def begins(self):
        return [(1.0, next(iter(self.carries)))]

    def at(self, state) -> float:
        return self.carries[state]

    def moves(self, state):
        for (one, other), rate in self.rates.items():
            if one == state:
                yield rate, False, other


@dataclass
class OverTime:
    """A ``tree`` over components that change by themselves."""

    tree: ByLevel
    parts: Dict[str, Any]

    def given(self) -> FaultTree:
        return FaultTree(
            self.tree.gates,
            {n: part.given() for n, part in self.parts.items()},
        )

    def on(self, state, **better) -> bool:
        """Whether the top is in effect, with a component at a level
        ``better`` than its own if one is given."""
        parts = zip(self.parts.items(), state)
        at = {name: part.at(now) for (name, part), now in parts}
        return self._on(tuple((at | better).items()))

    @functools.cached_property
    def _on(self):
        return functools.cache(
            lambda at: self.tree.occurs(self.tree.top, dict(at))
        )

    def working(self, state) -> bool:
        return not self.on(state)

    def chain(self) -> Chain:
        """Every component's state, and how often the top begins and how
        long it lasts."""

        def moves(state):
            for i, (name, part) in enumerate(self.parts.items()):
                for rate, new, after in part.moves(state[i]):
                    then = (*state[:i], after, *state[i + 1 :])
                    # One repaired is at its best, if only for an instant.
                    best = {name: part.levels[0]} if new else {}
                    begins = self.on(then) and not self.on(state, **best)
                    yield rate, then, {"failures": float(begins)}

        start, begun = {}, 0.0
        for each in itertools.product(
            *(p.begins() for p in self.parts.values())
        ):
            chance, state = math.prod(c for c, _ in each), tuple(
                s for _, s in each
            )
            start[state] = start.get(state, 0.0) + chance
            begun += chance * self.on(state)
        return Chain(
            start,
            moves,
            lambda state: {"downtime": float(self.on(state))},
            begun={"failures": begun},
        )


def some_stages(rng, mean, repaired=True) -> Worn:
    """A component that wears through two or three stages, some of the first
    over at once at times, and is repaired unless it is not to be."""
    levels = some_levels(rng)[:-1]
    lasting = [mean * math.exp(rng.uniform(-1, 1)) for _ in levels]
    stages = [repairable.a_time(rng, each, 2, one=True) for each in lasting]
    if rng.random() < 0.3:
        _, k, rate = stages[0].routes[0]
        stages[0] = Stages(((1.0, k, rate),), at_once=rng.uniform(0.01, 0.5))
    repair = repairable.a_time(rng, mean * 10 ** rng.uniform(-4, -0.3), 1)
    return Worn(tuple(zip(levels, stages)), repair if repaired else None)


def some_moves(rng, mean, repaired=True) -> Moving:
    """A component of two or three levels above 0 that may go from any to
    any worse, and, if it is ``repaired``, to any better."""
    carries = {f"{x:g}": x for x in some_levels(rng)}
    rates = {}
    for one, other in itertools.permutations(carries, 2):
        worse = carries[other] < carries[one]
        if worse:
            rates[one, other] = 1 / (mean * math.exp(rng.uniform(-1, 1)))
        elif repaired:
            rates[one, other] = 10 ** rng.uniform(0.3, 4) / mean
    return Moving(carries, rates)


def drawn_times(rng, mean, step):
    """Times from a thousandth of a ``mean`` life to twenty of them, in
    whole steps."""
    late = mean * np.exp(rng.uniform(math.log(0.001), math.log(20), 3))
    return np.unique(np.ceil(late / step).astype(int))


@drawn(CHAIN)
def levels_over_time(rng):
    """A component that wears through its stages until it fails and is
    repaired, or may be put right from any state as a second one may, and an
    event that is repaired: the top over time and in the long run, and what
    each level does by then."""
    mean, step = shared.a_mean(rng), 1 / 16
    repair = repairable.a_time(rng, mean * 10 ** rng.uniform(-4, -0.3), 2)
    kind = some_stages if rng.random() < 0.6 else some_moves
    parts = {
        "pump": kind(rng, mean),
        "drum": some_moves(rng, mean),
        "valve": Worn(((1.0, repairable.a_time(rng, mean, 2)),), repair),
    }
    tree = a_tree(rng, {name: part.levels for name, part in parts.items()})
    system, steps = OverTime(tree, parts), drawn_times(rng, mean, step)
    asked, chain, t = system.given(), system.chain(), steps * step
    at = chain.follow(steps, step)
    yield from fault_trees.over_time(
        asked, system, t, chain, at, chain.long_run()
    )
    each = {
        name: {
            level: at.probability(lambda s: part.at(s[i]) == level)
            for level in part.levels
        }
        for i, (name, part) in enumerate(parts.items())
    }
    yield Answer(
        SAID + "gate_probabilities",
        rows(tree.gates, asked.gate_probabilities, t),
        [tree.chance(each, gate) for gate in tree.gates],
    )
    yield Answer(
        SAID + "birnbaum_importance",
        rows(tree.asked, asked.birnbaum_importance, t),
        [tree.pivotal(each, event) + 0 * t for event in tree.asked],
    )


@drawn(CHAIN)
def levels_until_the_top(rng):
    """The same with nothing repaired: how likely the top is by each time,
    and how long it is until then."""
    mean, step = shared.a_mean(rng), 1 / 16
    kind = some_stages if rng.random() < 0.6 else some_moves
    parts = {
        "pump": kind(rng, mean, repaired=False),
        "drum": some_moves(rng, mean, repaired=False),
        "valve": Worn(((1.0, repairable.a_time(rng, mean, 2)),)),
    }
    tree = a_tree(rng, {name: part.levels for name, part in parts.items()})
    system, steps = OverTime(tree, parts), drawn_times(rng, mean, step)
    asked, chain, t = system.given(), system.chain(), steps * step
    at = chain.follow(steps, step)
    yield Answer(SAID + "ff", lambda: asked.ff(t), at.probability(system.on))
    yield Answer(
        SAID + "sf", lambda: asked.sf(t), at.probability(system.working)
    )
    yield Answer(SAID + "mean", asked.mean, ended(chain, system.working))
