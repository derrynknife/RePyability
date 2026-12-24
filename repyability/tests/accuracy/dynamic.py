"""Fault trees whose events are repaired one by one but do not stand alone:
under gates that mind an order or hold spares, or with too few repair crews
for them. Every state is followed by the guide's words."""

import functools
import itertools
import math
from fractions import Fraction
from typing import Any, NamedTuple, Optional, Tuple

import numpy as np
import surpyval as surv

from repyability import FaultTree
from repyability.tests.accuracy import (
    fault_trees,
    repairable,
    shared,
    system_results,
)
from repyability.tests.accuracy.chain import Chain
from repyability.tests.accuracy.diagrams import rows
from repyability.tests.accuracy.digits import mpmath
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Stages

SAID = "FaultTree."
HOW = "every state followed (chain.Chain), its rules from the guide"

#: The stage of a life or a repair with nothing left of it.
OVER = "over"
#: The stage of an event that waits for a repair crew.
WAITS = "waits"
#: The repair of an event that is not repaired.
NEVER = Stages(((1.0, 1, 1.0),), never=1.0)


class Hours(NamedTuple):
    """A time of a whole number of ``hours``, or if None without end; but
    for the share ``at_once``, which is of no length. Of an event's times it
    is set on the clock (``Repaired.hour``), where ``Stages`` go by
    chance."""

    hours: Optional[int]
    at_once: float = 0.0

    def begins(self):
        return [(1.0, (None, 1) if self.hours is None else ("h", self.hours))]

    def model(self):
        """The surpyval model with this time (one without end far longer
        than what is asked)."""
        if self.hours is None:
            return surv.Weibull.from_params([1e12, 2.0], f0=self.at_once)
        return surv.ExactEventTime.from_params(float(self.hours))


class Now(NamedTuple):
    """The state of a tree's events."""

    #: Each event: whether it is up, and the stage of its life or repair.
    own: Tuple[Tuple[bool, Any], ...]
    #: What is down or in effect that a PAND gate takes, by the instant it
    #: began, the earliest first and this very instant last.
    began: Tuple[frozenset, ...]
    #: The unit each SPARE gate runs on.
    using: Tuple[Any, ...]
    #: The events that wait for a crew, the next first.
    queue: Tuple[str, ...]


class Repaired:
    """The ``gates`` of a tree over events that fail and are repaired,
    followed instant by instant.

    ``units`` gives each event's life and repair times, ``Stages`` (a
    repair of None in no time, or ``NEVER``), or the probability of one that
    is down for good or never; the events ``out`` of these are down, in a
    SEQ from when their turn comes. ``crews`` serve the event of the highest
    ``priority`` first, and of those the one that has waited longest.
    """

    def __init__(
        self, gates, units, crews=None, priority={}, top="top", out=()
    ):
        self.gates, self.units, self.events = gates, units, list(units)
        self.crews, self.priority, self.top = crews, priority, top
        self.out = out
        self.spares = [g for g in gates if gates[g][0] == "spare"]
        self.minded = {
            x for kind, *_, xs in gates.values() if kind == "pand" for x in xs
        }

    # What is down, and in effect.

    def happens(self, name, state, was=None) -> bool:
        """Whether an event is down or a gate is in effect. The instants at
        which a PAND gate's inputs began are those of the state ``was``, and
        of any that began since, this one."""
        if name in self.units:
            return not state.own[self.events.index(name)][0]
        kind, *votes, inputs = self.gates[name]
        if kind == "spare":
            return state.using[self.spares.index(name)] is None
        down = [self.happens(x, state, was) for x in inputs]
        if kind == "pand":
            groups = state.began if was is None else was.began

            def began(x):
                before = [i for i, xs in enumerate(groups) if x in xs]
                return before[0] if before else len(groups) - 1

            order = [began(x) for x in inputs]
            return all(down) and order == sorted(order)
        return {
            "or": any(down),
            "and": all(down),
            "seq": all(down),
            "vote": bool(votes) and sum(down) >= votes[0],
            "not": not any(down),
        }[kind]

    def served(self, was, own):
        """The unit that each SPARE gate runs on, the events being ``own``
        now: it leaves one that is down (its primary may be a static gate),
        and the first gate that has a better one to go to goes, until none
        has."""
        state = was._replace(own=tuple(own))
        units = {x for g in self.spares for x in self.gates[g][-1]}
        up = {x for x in units if not self.happens(x, state)}
        using = [unit if unit in up else None for unit in was.using]
        moved = True
        while moved:
            moved = False
            for i, gate in enumerate(self.spares):
                units = self.gates[gate][-1]
                better = units[: units.index(using[i])] if using[i] else units
                free = [x for x in better if x in up and x not in using]
                if free:
                    using[i], moved = free[0], True
                    break
        return tuple(using)

    def judged(self, was, own, queue) -> Now:
        """The state once the events are ``own``, having been ``was``."""
        state = Now(tuple(own), (), self.served(was, own), tuple(queue))
        on = {x for x in self.minded if self.happens(x, state, was)}
        before = [group & on for group in was.began[:-1]]
        now = frozenset(on.difference(*before))
        return state._replace(began=(*filter(None, before), now))

    # What happens at an instant.

    def begun(self, i, up):
        """The stages an event's life (or its repair) may begin with."""
        if not self.has_life(self.events[i]):
            return [(1.0, (None, 1))]
        time = self.units[self.events[i]][0 if up else 1]
        if time is None:
            return [(1.0, OVER)]
        return [((1 - time.at_once) * c, s) for c, s in time.begins()] + [
            (time.at_once, OVER)
        ] * (time.at_once > 0)

    def ages(self, name, state) -> float:
        """How fast an event that is up ages: at a SPARE's dormancy while no
        gate runs on it (one that is a probability does not wait to be
        called on), and in a SEQ only while the one before it is down."""
        for gate, (kind, *dormancy, inputs) in self.gates.items():
            if kind == "spare" and name in inputs[1:]:
                reserve = self.has_life(name) and name not in state.using
                return dormancy[0] if reserve else 1.0
            if kind == "seq" and name in inputs[1:]:
                before = inputs[inputs.index(name) - 1]
                return float(self.happens(before, state))
        return 1.0

    def fail(self, state, failing):
        """The events ``failing``, all at one instant: each takes a crew if
        there is one, and otherwise waits."""
        own, queue, starting = list(state.own), list(state.queue), []
        for name in failing:
            i = self.events.index(name)
            at_work = sum(
                not up and stage != WAITS and self.is_repaired(x)
                for x, (up, stage) in zip(self.events, own)
            )
            own[i] = False, WAITS
            if (
                self.crews is None
                or at_work < self.crews
                or not self.is_repaired(name)
            ):
                own[i] = False, None
                starting.append(i)
            else:
                ahead = [
                    self.priority.get(x, 0) >= self.priority.get(name, 0)
                    for x in queue
                ]
                queue.insert(sum(ahead), name)
        yield from self.with_stages(state, own, queue, starting, False)

    def restore(self, state, name):
        """An event's repair ends: it is as new, and its crew takes the next
        that waits."""
        own, queue = list(state.own), list(state.queue)
        own[self.events.index(name)] = True, None
        starting = [(self.events.index(name), True)]
        if queue:
            i = self.events.index(queue.pop(0))
            own[i] = False, None
            starting.append((i, False))
        for chance, first in self.drawn(own, [starting[0][0]], True):
            for more, both in self.drawn(
                first, [i for i, _ in starting[1:]], False
            ):
                yield chance * more, self.judged(state, both, queue)

    def drawn(self, own, starting, up):
        """The events ``starting`` a life (or a repair), each at the stages
        it may begin with."""
        for each in itertools.product(*(self.begun(i, up) for i in starting)):
            after = list(own)
            for i, (_, stage) in zip(starting, each):
                after[i] = up, stage
            yield math.prod(c for c, _ in each), after

    def with_stages(self, state, own, queue, starting, up):
        for chance, after in self.drawn(own, starting, up):
            yield chance, self.judged(state, after, queue)

    def settled(self, chance, state, losses):
        """What a state comes to at the same instant: the lives that are over
        end, all together, or if none is, the first repair that is over, and
        so on from what that leads to. A life that is over as it begins, of
        an event that does not age (a cold spare, or a SEQ's before its
        turn), ends once it does. ``losses`` counts the top event's
        occurrences."""
        over = [
            (name, up)
            for name, (up, stage) in zip(self.events, state.own)
            if stage == OVER and (not up or self.ages(name, state) > 0)
        ]
        failing = [name for name, up in over if up]
        if not over:
            # The instant is past.
            began = (*filter(None, state.began), frozenset())
            yield chance, state._replace(began=began), losses
            return
        if failing:
            step = self.fail(state, failing)
        else:
            step = self.restore(state, over[0][0])
        for more, after in step:
            yield from self.settled(
                chance * more, after, losses + self.lost(state, after)
            )

    def lost(self, before, after) -> int:
        """1 if the top event begins between two states."""
        return self.happens(self.top, after) and not self.happens(
            self.top, before
        )

    # The chain.

    def has_life(self, name) -> bool:
        return not isinstance(self.units[name], float)

    def is_repaired(self, name) -> bool:
        return self.has_life(name) and self.units[name][1] not in (
            NEVER,
            Hours(None),
        )

    def started(self):
        """The states at the start, as ``settled`` gives them: the events
        that are down for good fail at 0, with those dead on arrival. A top
        event that is in effect from the former alone, or (through a NOT)
        before any has failed, does not come into effect."""
        own = [
            (True, OVER if name in self.out else (None, 1))
            for name in self.events
        ]
        none = Now((), (frozenset(),), (None,) * len(self.spares), ())
        lives = [i for i, e in enumerate(self.events) if self.has_life(e)]
        ((_, _, always),) = self.settled(1.0, self.judged(none, own, ()), 0)
        for chance, first in self.drawn(own, lives, True):
            state = self.judged(none, first, ())
            for share, after, losses in self.settled(chance, state, 0):
                yield share, after, max(losses - always, 0)

    def chain(self) -> Chain:
        """The chain from the start."""
        start: dict = {}
        begun = 0.0
        for share, after, losses in self.started():
            start[after] = start.get(after, 0.0) + share
            begun += share * losses
        return Chain(
            start,
            self.moves,
            lambda s: {"downtime": float(self.happens(self.top, s))},
            begun={"failures": begun},
        )

    def moves(self, state):
        for i, (name, (up, stage)) in enumerate(zip(self.events, state.own)):
            if stage in (WAITS, OVER) or not self.has_life(name):
                continue
            route, left = stage
            rate = self.units[name][0 if up else 1].rate(stage)
            if up:
                rate *= self.ages(name, state)
            if not rate:
                continue
            after = (route, left - 1) if left > 1 else OVER
            own = [*state.own[:i], (up, after), *state.own[i + 1 :]]
            moved = state._replace(own=tuple(own))
            for chance, last, losses in self.settled(1.0, moved, 0):
                yield rate * chance, last, {"failures": float(losses)}

    def hour(self, state) -> Now:
        """A state an hour on, the clocks of its ``Hours`` that run (a life's
        at the full rate or not at all) an hour less from their ends."""
        own = []
        for name, (up, stage) in zip(self.events, state.own):
            runs = not up or self.ages(name, state) > 0
            if stage[0] == "h" and runs:
                stage = ("h", stage[1] - 1) if stage[1] > 1 else OVER
            own.append((up, stage))
        return state._replace(own=tuple(own))

    def tree(self, gates=None) -> FaultTree:
        """RePyability's, its gates given as ``gates`` if they are not
        these."""

        def spec(name):
            if not self.has_life(name):
                return self.units[name]
            life, repair = self.units[name]
            if not self.is_repaired(name):
                return life.model()
            return {
                "reliability": life.model(),
                "repairability": (
                    "instant" if repair is None else repair.model()
                ),
                "priority": self.priority.get(name, 0),
            }

        return FaultTree(
            gates or self.gates,
            {name: spec(name) for name in self.events},
            top=self.top,
            repair_crews=self.crews,
        )


def each_way(system):
    """The ``system`` with the events that are probabilities down or not,
    for each way they may be, and its chance."""
    chances = [e for e in system.events if not system.has_life(e)]
    for held in itertools.product((False, True), repeat=len(chances)):
        shares = (
            system.units[name] if down else 1 - system.units[name]
            for name, down in zip(chances, held)
        )
        out = tuple(itertools.compress(chances, held))
        yield math.prod(shares), Repaired(
            system.gates,
            system.units,
            system.crews,
            system.priority,
            system.top,
            out,
        )


def followed(system, steps, step, for_ever=True) -> dict:
    """What a system comes to at each of ``steps`` and in the long run, by
    name: whether each gate is in effect, and what the top event's
    occurrences and its time in effect have come to. (Not ``for_ever`` of
    one that may settle in more ways than one: a life of several routes
    that never gets its turn stays on its own.)"""
    total: dict = {}
    for share, each in each_way(system):
        chain = each.chain()
        at = chain.follow(steps, step)
        ever = chain.long_run() if for_ever else {}
        n = len(chain.states)
        rate = np.zeros(n)
        if "failures" in chain.names:
            rate = chain.rates[:n, n + chain.names["failures"]]
        found = {
            "rate": at.rows[:, :n] @ rate,
            "up": at.probability(lambda s: not each.happens(each.top, s)),
            **{name: at.count(name) for name in ("failures", "downtime")},
            **{
                ("ever", name): ever.get(name, 0.0)
                for name in ("failures", "downtime")
            },
            **{
                ("gate", g): at.probability(functools.partial(each.happens, g))
                for g in each.gates
            },
        }
        for name, value in found.items():
            total[name] = total.get(name, 0.0) + share * value
    return total


def compared(system, asked, steps, step):
    """What a tree says over time and in the long run, beside the chain's."""
    t, right = steps * step, followed(system, steps, step)
    down = right["gate", system.top]
    yield Answer(
        SAID + "point_unavailability",
        lambda: asked.point_unavailability(t),
        down,
    )
    yield Answer(
        SAID + "top_event_probability",
        lambda: asked.top_event_probability(t),
        down,
    )
    yield Answer(
        SAID + "mean_unavailability",
        lambda: asked.mean_unavailability(t),
        right["downtime"] / t,
    )
    yield Answer(
        SAID + "expected_failures",
        lambda: asked.expected_failures(t),
        right["failures"],
    )
    yield Answer(
        SAID + "failure_frequency",
        lambda: t * asked.failure_frequency(t),
        t * right["rate"],
    )
    # One that is always in effect never comes into it.
    begins = bool(right["up"].all())
    if begins:
        yield Answer(
            SAID + "vesely_rate",
            lambda: t * asked.vesely_rate(t),
            t * right["rate"] / right["up"],
        )
    gates = [g for g in asked.gates if asked.gates[g][0] != "fdep"]
    yield Answer(
        SAID + "gate_probabilities",
        rows(gates, asked.gate_probabilities, t),
        [right["gate", gate] for gate in gates],
    )
    yield Answer(
        SAID + "mean_unavailability",
        asked.mean_unavailability,
        right["ever", "downtime"],
    )
    yield Answer(
        SAID + "system_failure_frequency",
        asked.system_failure_frequency,
        right["ever", "failures"],
    )
    if begins:
        yield Answer(
            SAID + "vesely_rate",
            asked.vesely_rate,
            right["ever", "failures"] / (1 - right["ever", "downtime"]),
        )


def some_gates(rng, small=False):
    """Dynamic gates of a kind drawn, over two to four events, under static
    ones with events of their own, that may share one with them (or, if
    they are to be ``small``, over three at the most, with one other): the
    tree as RePyability takes it, and as its words."""
    kind = str(
        rng.choice(["pand", "spare", "seq", "shared", "nested", "forced"])
    )
    cold = float(rng.choice([0.0, 1.0, rng.uniform()]))
    either = str(rng.choice(["or", "and"]))
    few = ["a", "b", "c"][: int(rng.integers(2, 4))]
    given: dict = {"first": (kind, few)}
    if kind == "spare":
        given["first"] = "spare", cold, few
    elif kind == "shared":
        given["one"] = "spare", cold, ["a", "s"]
        given["two"] = "spare", cold, ["b", "s"]
        if not small and len(few) > 2:
            given["two"][-1].append("c")
        given["first"] = str(rng.choice(["or", "and", "pand"])), ["one", "two"]
    elif kind == "nested":
        given["one"] = "spare", cold, ["a", "s"]
        given["two"] = either, ["b"] if small else ["b", "c"]
        inputs = ["one", "two"] if rng.random() < 0.5 else ["two", "one"]
        given["first"] = "pand", inputs
    elif kind == "forced":
        given["first"] = "pand", ["a", "b"]
    given["top"] = str(rng.choice(["or", "and"])), ["first", "second"]
    given["second"] = either, ["x"]
    if not small:
        given["second"][-1].append("a" if rng.random() < 0.3 else "y")
    words = dict(given)
    if kind == "forced":
        given["power"] = "fdep", "p", ["a", "b"]
        words["a out"], words["b out"] = ("or", ["a", "p"]), ("or", ["b", "p"])
        words["first"] = given["first"][0], ["a out", "b out"]
        second = ["a out" if x == "a" else x for x in given["second"][-1]]
        words["second"] = either, second
    events = sorted(
        {x for *_, xs in words.values() for x in xs if x not in words}
    )
    return given, words, events


def steady_units(rng, events, share=(-4, -0.3)) -> dict:
    """Events of constant rates, the mean repair a drawn share of the mean
    life; at times one repaired in no time, or one a probability."""
    units: dict = {}
    for event in events:
        mean = shared.a_mean(rng)
        repair = shared.steady(1 / (mean * 10 ** rng.uniform(*share)))
        units[event] = shared.steady(1 / mean), repair
    if rng.random() < 0.2:
        event = str(rng.choice(events))
        units[event] = units[event][0], None
    if rng.random() < 0.2:
        units[str(rng.choice(events))] = float(10 ** rng.uniform(-4, -0.3))
    return units


@drawn(HOW)
def dynamic_gates_repaired(rng):
    """Events of constant rates under a PAND, a SPARE, a SEQ, two SPAREs
    that share a spare, a PAND over such gates, or an FDEP, and static gates
    over them: every gate at a time, and the top event over time and in the
    long run."""
    given, words, events = some_gates(rng)
    system = Repaired(words, steady_units(rng, events))
    steps = system_results.late_times(rng, 20_000, 1 / 16)
    yield from compared(system, system.tree(given), steps, 1 / 16)


@drawn(HOW)
def repair_crews(rng):
    """Four or five events of constant rates with one repair crew or two,
    each event with its priority: under static gates, a NOT gate among them
    at times, or under a SPARE and a PAND."""
    if rng.random() < 0.5:
        events = ["a", "b", "c", "d"]
        cold = float(rng.choice([0.0, 1.0, rng.uniform()]))
        gates = {
            "top": (str(rng.choice(["or", "and"])), ["flow", "order"]),
            "flow": ("spare", cold, ["a", "b"]),
            "order": ("pand", ["c", "d"]),
        }
    else:
        tree = fault_trees.a_tree(rng, 5)
        gates, events = tree.gates, tree.parts
    units = steady_units(rng, events, (-2, 0))
    while not all(type(unit) is tuple for unit in units.values()):
        units = steady_units(rng, events, (-2, 0))
    if rng.random() < 0.3 and "g1" in gates:
        gates["not g1"] = "not", ["g1"]
        gates["left"] = *gates["left"][:-1], ["not g1", "g2"]
    system = Repaired(
        gates,
        units,
        int(rng.integers(1, 3)),
        {event: float(rng.integers(0, 3)) for event in events},
    )
    steps = system_results.late_times(rng, 20_000, 1 / 16, 3)
    yield from compared(system, system.tree(), steps, 1 / 16)


def of_other_lives(rng, events) -> dict:
    """Events of lives of any shape, some dead on arrival and some that
    never fail, repaired in times of any shape; at times one is not
    repaired, or is a probability."""
    units: dict = {}
    for event in events:
        mean = shared.a_mean(rng)
        repair = repairable.a_time(rng, mean * 10 ** rng.uniform(-1.5, 0), 2)
        units[event] = repairable.a_life(rng, mean, 2), repair
    event = str(rng.choice(events))
    if rng.random() < 0.3:
        units[event] = float(rng.uniform(0.05, 0.5))
    elif rng.random() < 0.3:
        units[event] = units[event][0], NEVER
    return units


def scatter(played, window) -> float:
    """The standard error of the mean availability of the histories
    ``played``, by their own scatter: it is known to no better than one
    history among them."""
    size = played.n_simulations
    return math.sqrt(np.var(played.uptimes / window) / size + size**-2.0)


@drawn(HOW)
def dynamic_gates_simulated(rng):
    """The same gates over events of other lives and repairs, simulated: the
    chance of each gate at a time, and the histories' time in effect and
    number of occurrences over a window."""
    given, words, events = some_gates(rng, small=True)
    system = Repaired(words, of_other_lives(rng, events))
    tree, size = system.tree(given), 4_000
    steps = np.array([200, 1000, 4000])
    right = followed(system, steps, 1.0, for_ever=False)
    gates = [g for g in given if given[g][0] != "fdep"]
    chance = np.array([right["gate", gate] for gate in gates])
    yield Answer(
        SAID + "gate_probabilities",
        rows(
            gates,
            tree.gate_probabilities,
            steps * 1.0,
            method="simulate",
            mc_samples=size,
            seed=1,
        ),
        chance,
        standard_error=np.sqrt(chance * (1 - chance) / size + size**-2.0),
    )
    window = float(steps[-1])
    played = functools.cache(
        lambda: tree.availability(window, mc_samples=size, seed=2)
    )
    down, fails = right["downtime"][-1], right["failures"][-1]
    yield Answer(
        SAID + "availability",
        lambda: played().sample_mean_availability,
        1 - down / window,
        standard_error=lambda _: scatter(played(), window),
    )
    # As many occurrences as they are, those of one history at most as
    # varied as twice their number.
    yield Answer(
        SAID + "availability",
        lambda: played().system_failures / size,
        fails,
        standard_error=np.sqrt((2 * fails + 1 / size) / size),
    )


@drawn(HOW)
def two_lines_on_one_supply(rng):
    """Two pumps that stop with their power supply, as well as on their own,
    and two standbys for them both: each line, and either or both, where all
    is repaired at constant rates; and where nothing is and any may be dead
    on arrival, simulated."""
    cold = float(rng.choice([0.0, 1.0, rng.uniform()]))
    lines = {
        "top": (str(rng.choice(["or", "and"])), ["line 1", "line 2"]),
        "line 1": ("spare", cold, ["pump 1", "s", "r"]),
        "line 2": ("spare", cold, ["pump 2", "s", "r"]),
    }
    if rng.random() < 0.5:
        lines["line 2"] = "spare", cold, ["pump 2", "r", "s"]
    given = {**lines, "supply": ("fdep", "power", ["pump 1", "pump 2"])}
    words = {
        **lines,
        **{
            f"line {i}": (
                *lines[f"line {i}"][:-1],
                [f"{i} out", *lines[f"line {i}"][-1][1:]],
            )
            for i in (1, 2)
        },
        **{f"{i} out": ("or", [f"pump {i}", "power"]) for i in (1, 2)},
    }
    events = ["pump 1", "pump 2", "power", "s", "r"]
    system = Repaired(words, steady_units(rng, events))
    steps = system_results.late_times(rng, 20_000, 1 / 16)
    yield from compared(system, system.tree(given), steps, 1 / 16)
    mean, size = shared.a_mean(rng), 4_000
    system = Repaired(
        words,
        {
            event: (
                repairable.a_life(rng, mean * rng.uniform(0.3, 3), 1),
                NEVER,
            )
            for event in events
        },
    )
    steps = np.array([200, 1000, 3000])
    at = system.chain().follow(steps, mean / 1000)
    chance = np.array(
        [at.probability(functools.partial(system.happens, g)) for g in lines]
    )
    tree = system.tree(given)
    yield Answer(
        SAID + "gate_probabilities",
        rows(
            [*lines],
            tree.gate_probabilities,
            steps * mean / 1000,
            method="simulate",
            mc_samples=size,
            seed=1,
        ),
        chance,
        standard_error=np.sqrt(chance * (1 - chance) / size + size**-2.0),
    )


def hour_by_hour(system, hours) -> dict:
    """What a system all of whose times are ``Hours`` comes to in each of so
    many hours: the chance that each gate is in effect in it, and how often
    on average the top event begins as it does."""
    chances: dict = {gate: np.zeros(hours) for gate in system.gates}
    begins = np.zeros(hours)
    for share, each in each_way(system):
        now = [(share * c, state, n) for c, state, n in each.started()]
        for hour in range(hours):
            states: dict = {}
            for chance, state, losses in now:
                begins[hour] += chance * losses
                states[state] = states.get(state, 0.0) + chance
            for gate, values in chances.items():
                values[hour] += sum(
                    p
                    for state, p in states.items()
                    if each.happens(gate, state)
                )
            now = [
                after
                for state, chance in states.items()
                for after in each.settled(chance, each.hour(state), 0)
            ]
    return {"gates": chances, "begins": begins}


def in_whole_hours(rng, repaired):
    """Dynamic gates, cold or hot, over events whose lives and repairs (if
    any are ``repaired``) are whole numbers of hours, some of the events
    dead on arrival at each renewal and otherwise lasting, and at times one
    a probability; and a gate more over two of the same events, which sees
    what the dynamic ones make of each. The tree's gates as RePyability takes
    them, and the system."""
    while True:
        given, words, events = some_gates(rng, small=True)
        if all(
            spec[1] in (0.0, 1.0) for spec in words.values() if len(spec) > 2
        ):
            break
    inside = {
        x
        for kind, *_, inputs in words.values()
        if kind in ("pand", "spare", "seq")
        for x in inputs
        if x in events
    }
    if len(inside) > 1:
        seen = str(rng.choice(["or", "and", "pand"])), [
            str(x) for x in rng.choice(sorted(inside), 2, replace=False)
        ]
        for gates in given, words:
            gates["seen"] = seen
            gates["top"] = gates["top"][0], [*gates["top"][1], "seen"]
    units: dict = {}
    for event in events:
        life = Hours(None, float(rng.uniform(0.2, 0.7)))
        if rng.random() < 0.4:
            life = Hours(int(rng.integers(1, 7)))
        units[event] = life, Hours(
            int(rng.integers(1, 5)) if repaired else None
        )
    if rng.random() < 0.3:
        units[str(rng.choice(events))] = float(rng.uniform(0.2, 0.7))
    crews = None
    if repaired and rng.random() < 0.4:
        crews = int(rng.integers(1, 3))
    return given, Repaired(words, units, crews)


def each_gate_by_the_hour(tree, given, right, size):
    """Each gate of a tree in the middle of one hour and another,
    simulated, beside what ``hour_by_hour`` says."""
    gates = [g for g in given if given[g][0] != "fdep"]
    asked = np.array([0, 3, 7, 12])
    chance = np.array([right["gates"][gate][asked] for gate in gates])
    return Answer(
        SAID + "gate_probabilities",
        rows(
            gates,
            tree.gate_probabilities,
            asked + 0.5,
            method="simulate",
            mc_samples=size,
            seed=1,
        ),
        chance,
        standard_error=np.sqrt(chance * (1 - chance) / size + size**-2.0),
    )


@drawn(HOW)
def what_falls_at_one_instant(rng):
    """Dynamic gates over events whose lives and repairs are whole numbers
    of hours, so that several end at one instant, with a crew each, or one
    or two between them. Simulated: each gate in one hour or another, and
    the time in effect and number of occurrences."""
    given, system = in_whole_hours(rng, repaired=True)
    tree, size, hours = system.tree(given), 4_000, 16
    right = hour_by_hour(system, hours)
    yield each_gate_by_the_hour(tree, given, right, size)
    played = functools.cache(
        lambda: tree.availability(float(hours), mc_samples=size, seed=2)
    )
    yield Answer(
        SAID + "availability",
        lambda: played().sample_mean_availability,
        1 - right["gates"][system.top].mean(),
        standard_error=lambda _: scatter(played(), hours),
    )
    often = right["begins"].sum()
    yield Answer(
        SAID + "availability",
        lambda: played().system_failures / size,
        often,
        standard_error=np.sqrt((2 * often + 1 / size) / size),
    )


@drawn(HOW)
def what_falls_at_one_instant_for_good(rng):
    """The same gates where nothing is repaired: each in one hour or
    another, and the times to the top event, simulated."""
    given, system = in_whole_hours(rng, repaired=False)
    tree, size, hours = system.tree(given), 4_000, 16
    right = hour_by_hour(system, hours)
    yield each_gate_by_the_hour(tree, given, right, size)
    asked = np.array([1, 5, 10])
    chance = right["gates"][system.top][asked]
    times = functools.cache(lambda: tree.random(size, seed=2))
    yield Answer(
        SAID + "random",
        lambda: [np.mean(times() <= hour + 0.5) for hour in asked],
        chance,
        standard_error=np.sqrt(chance * (1 - chance) / size + size**-2.0),
    )


# With closed forms.


@problem("closed form: an integral of exponentials, in 40 digits")
def a_guard_that_fails_first():
    """A guard, and the hazard it guards against, each found and put right
    at a constant rate: the chance that the hazard is present, the guard
    having failed before it, at a time and in the long run."""
    guard, mended, hazard, cleared = 1 / 2000, 1 / 50, 1 / 500, 1 / 10
    one = {"reliability": surv.Exponential.from_params([guard])}
    other = {"reliability": surv.Exponential.from_params([hazard])}
    tree = FaultTree(
        {"harm": ("pand", ["guard", "hazard"])},
        {
            "guard": {
                **one,
                "repairability": surv.Exponential.from_params([mended]),
            },
            "hazard": {
                **other,
                "repairability": surv.Exponential.from_params([cleared]),
            },
        },
    )
    with mpmath.workdps(40):
        a, u, b, v = map(mpmath.mpf, (guard, mended, hazard, cleared))

        def out(t, fails, ends):
            return (
                fails / (fails + ends) * (1 - mpmath.exp(-(fails + ends) * t))
            )

        def rate(t):
            return b * (1 - out(t, b, v)) * out(t, a, u)

        def harm(t):
            # It comes at s, the guard down, and both last until t.
            return mpmath.quad(
                lambda s: rate(s) * mpmath.exp(-(u + v) * (t - s)),
                mpmath.linspace(0, t, 5),
            )

        t = [1.0, 20.0, 100.0, 1000.0]
        at = [float(harm(x)) for x in t]
        ever = float(a / (a + u) * b * v / (b + v) / (u + v))
        often = float(a / (a + u) * b * v / (b + v))
        rates = [float(rate(x)) for x in t]
    yield Answer(
        SAID + "point_unavailability", lambda: tree.point_unavailability(t), at
    )
    yield Answer(
        SAID + "failure_frequency", lambda: tree.failure_frequency(t), rates
    )
    yield Answer(SAID + "mean_unavailability", tree.mean_unavailability, ever)
    yield Answer(
        SAID + "system_failure_frequency", tree.system_failure_frequency, often
    )


@problem("closed form: the states in a line, each step's flow in balance")
def pumps_in_reserve():
    """One pump of three runs and the others wait, cold: how much of the
    time none works and how often that comes, with a repair crew for each,
    with two and with one."""
    fails, mended = 1 / 300, 1 / 40
    pump = {
        "reliability": surv.Exponential.from_params([fails]),
        "repairability": surv.Exponential.from_params([mended]),
    }
    for crews in (None, 2, 1):
        tree = FaultTree(
            {"no flow": ("spare", ["a", "b", "c"])},
            dict.fromkeys("abc", pump),
            repair_crews=crews,
        )
        weights = [Fraction(1)]
        for down in range(3):
            at_work = min(down + 1, crews or 3)
            weights.append(weights[-1] * Fraction(40, 300) / at_work)
        none, last = weights[3] / sum(weights), weights[2] / sum(weights)
        yield Answer(
            SAID + "mean_unavailability", tree.mean_unavailability, float(none)
        )
        yield Answer(
            SAID + "system_failure_frequency",
            tree.system_failure_frequency,
            float(last / 300),
        )


@problem("closed form: the overlap of two fixed repairs, by renewal")
def repairs_of_a_fixed_length():
    """Two machines whose lives wear out, each repaired in a fixed time: how
    much of the time, late, the second is down having gone down after the
    first, simulated."""
    first, second = (100.0, 2.0, 30.0), (80.0, 3.0, 20.0)
    tree = FaultTree(
        {"both": ("pand", ["first", "second"])},
        {
            name: {
                "reliability": surv.Weibull.from_params([scale, shape]),
                "repairability": surv.ExactEventTime.from_params(length),
            }
            for name, (scale, shape, length) in {
                "first": first,
                "second": second,
            }.items()
        },
    )
    often = [
        1 / (scale * math.gamma(1 + 1 / shape) + length)
        for scale, shape, length in (first, second)
    ]
    # The second goes down u after the first, and both are until the end of
    # the shorter of what is left of each: u is anything up to 30.
    longer, shorter = first[2], second[2]
    overlap = shorter * (longer - shorter) + shorter**2 / 2
    chance, size = often[0] * often[1] * overlap, 20_000
    yield Answer(
        SAID + "top_event_probability",
        lambda: tree.top_event_probability(
            3000.0, method="simulate", mc_samples=size, seed=1
        ),
        chance,
        standard_error=math.sqrt(chance * (1 - chance) / size),
    )
