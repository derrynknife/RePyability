"""What each of the simulation's two loops says, Python's and numba's:
systems of every kind that numba's loop takes, and systems in which one of
the rules makes much of the difference, so that a loop that broke it would
be many standard errors off.

Each right answer is what the system's chain says (``parts.Diagram``), its
rules written out from the guide's words. numba's loop is asked where numba
is installed and the loop has been compiled (``repyability.warm_up``), and
Python's in its place where not."""

import dataclasses
import importlib.util
import itertools
import math
from typing import Any, List, Tuple

import numpy as np

from repyability import BetaFactor, CCFGroup, RepairableRBD, Shocks
from repyability.schedule import DutySchedule
from repyability.tests.accuracy import repairable, shared
from repyability.tests.accuracy.by_age import ByAge
from repyability.tests.accuracy.crews_buffers import Called, Hours
from repyability.tests.accuracy.parts import (
    Alone,
    Change,
    Crewed,
    Diagram,
    Group,
    Inside,
    Markov,
)
from repyability.tests.accuracy.repairable import a_time
from repyability.tests.accuracy.shared import a_mean, a_shape, steady
from repyability.tests.accuracy.standard import drawn, often
from repyability.tests.accuracy.systems import PRICED, Stages, Unit

HOW = repairable.HOW + "; each loop of the simulation by its standard error"
SAID = "RepairableRBD.availability"
#: How many simulations each loop is asked for, in about as long.
RUNS = {"python": 1_000, "numba": 4_000}


def ready() -> List[str]:
    """numba's loop, where it is installed and has been compiled, which
    takes minutes the first time."""
    if importlib.util.find_spec("numba") is None:
        return []
    from repyability.rbd import _compiled

    return ["numba"] if _compiled.compiled() or _compiled.cached() else []


def loops() -> List[str]:
    """The simulation's loops there are to check."""
    return ["python", *ready()]


def compiled() -> List[str]:
    """numba's loop, or Python's in its place where there is none."""
    return ready() or ["python"]


def priced(diagram) -> dict:
    """Each repair, replacement and test of a diagram's units at a cost of
    1, as their specs give it, and the counts that are then paid for."""
    more: dict = {}
    for part in diagram.parts:
        for name, spec in part.specs(diagram.step).items():
            if not isinstance(spec, dict):
                continue  # a node of its own states, or a diagram
            more[name] = {"repair_cost": 1.0}
            for task in {"preventive", "inspection"} & set(spec):
                more[name][task] = {**spec[task], "cost": 1.0}
    return more


def played(diagram, until, seed, asked, demand=None):
    """What each of the loops ``asked`` says of ``diagram`` over ``until``
    hours: how long it is up, what its repairs and its tasks come to at 1
    each, and how much of a ``demand`` it delivers."""

    def met(state):
        flows = {} if demand is None else diagram.carried(state)
        return {"met": sum(min(a / demand, 1) * p for a, p in flows.items())}

    steps = round(until / diagram.step)
    at = diagram.chain(also=met).follow(
        [steps], diagram.step, diagram.schedule(steps)
    )
    prices = priced(diagram)
    paid = [
        float(at.count((name, count))[0])
        for name in prices
        for count in PRICED
        if count != "downtime"
    ]
    rbd = diagram.rbd(prices)
    given = {} if demand is None else {"demand": demand}
    for loop in asked:
        run = rbd.availability(
            float(until),
            mc_samples=RUNS[loop],
            seed=seed,
            engine=loop,
            control_variate=False,
            **given,
        )
        if often(RUNS[loop] * at.count("failures")[0]):
            yield shared.estimated(
                f"{SAID} mean_availability_interval, {loop}",
                run.mean_availability_interval(),
                1 - at.count("downtime")[0] / until,
            )
            if demand is not None:
                yield shared.estimated(
                    f"{SAID} delivered_fraction_interval, {loop}",
                    run.delivered_fraction_interval(),
                    at.count("met")[0] / until,
                )
        if often(RUNS[loop] * math.fsum(paid)):
            yield shared.estimated(
                f"{SAID} cost, {loop}",
                run.cost.mean_interval(),
                math.fsum(paid),
            )


def a_seed(rng) -> int:
    return int(rng.integers(2**31))


def from_new(diagram) -> Diagram:
    """The same with every unit new at 0, inside its nodes too, and a node
    of states in the first it may start in (numba's loop takes none that may
    start failed)."""
    parts: list = []
    for part in diagram.parts:
        if isinstance(part, Inside):
            part = Inside(part.name, from_new(part.diagram))
        elif isinstance(part, Markov):
            part = dataclasses.replace(part, start={next(iter(part.start)): 1})
        elif getattr(part, "down", ()):
            part = dataclasses.replace(part, down=())
        parts.append(part)
    return Diagram(
        parts, diagram.edges, diagram.votes, diagram.step, diagram.options
    )


# Every kind that numba's loop takes.


@drawn(HOW)
def plain_units(rng):
    """Units of lives and repairs of any shape, some dead on arrival or
    never to fail."""
    diagram = shared.of_other_lives(rng)
    yield from played(diagram, 3000, a_seed(rng), compiled())


@drawn(HOW)
def units_with_tasks(rng):
    """Units replaced on dates, or tested for hidden failures, in time and
    in no time, by tests that may miss one."""
    names, edges, votes = a_shape(rng, 1, 2)
    parts = []
    for name in names:
        every = int(rng.integers(100, 400))
        life = a_time(rng, float(rng.uniform(200, 800)), 3, one=True)
        if rng.random() < 0.5:
            share = float(rng.uniform(0.1, 0.5))
            life = dataclasses.replace(life, at_once=share)
        time = None
        if rng.random() < 0.6:
            time = steady(1 / (every * rng.uniform(0.02, 0.1)))
        repair = steady(1 / (every * rng.uniform(0.05, 0.3)))
        plan: Any = {"replaced": (every, time)}
        if rng.random() < 0.6:
            found, first = 1.0, int(rng.integers(1, every + 1))
            if rng.random() < 0.5:
                found = float(rng.uniform(0.3, 0.9))
            plan = {"tested": (every, first, time, found, 3)}
        parts.append(Alone(name, Unit(life, repair, **plan)))
    yield from played(
        Diagram(parts, edges, votes), 3000, a_seed(rng), compiled()
    )


@drawn("the state's delay equations, solved by a matrix exponential (by_age)")
def a_unit_replaced_at_an_age(rng):
    """A unit replaced once it is so old, in time or in no time."""
    mean, until = a_mean(rng), 5000.0
    unit = ByAge(
        a_time(rng, mean, 4, one=True),
        a_time(rng, mean * rng.uniform(0.05, 0.3), 2, one=True),
        float(mean * rng.uniform(0.3, 1.5)),
        None if rng.random() < 0.3 else steady(1 / (mean * 0.05)),
    )
    _, counts = unit.values([until])
    spec = unit.spec() | {"repair_cost": 1.0}
    spec["preventive"]["cost"] = 1.0
    (loop,) = compiled()
    run = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec}).availability(
        until,
        mc_samples=RUNS[loop],
        seed=a_seed(rng),
        engine=loop,
        control_variate=False,
    )
    yield shared.estimated(
        f"{SAID} mean_availability_interval, {loop}",
        run.mean_availability_interval(),
        1 - counts["downtime"][0] / until,
    )
    yield shared.estimated(
        f"{SAID} cost, {loop}",
        run.cost.mean_interval(),
        counts["failures"][0] + counts["preventive"][0],
    )


@drawn(HOW)
def units_that_wait_for_a_crew(rng):
    """Units that share fewer repair crews than there are of them, some
    first."""
    diagram = from_new(shared.crewed(rng, 4))
    if "call_out" in diagram.options:  # Python's loop alone takes one
        diagram.options = {"repair_crews": diagram.options["repair_crews"]}
        diagram.parts = [dataclasses.replace(diagram.parts[0], call=None)]
    yield from played(diagram, 5000, a_seed(rng), compiled())


@drawn(HOW)
def units_that_stand_by(rng):
    """Units that stand by for each other, cold or warm, with a switch that
    may fail, and few crews at times."""
    kind = shared.with_spares if rng.random() < 0.5 else shared.with_a_pair
    yield from played(from_new(kind(rng)), 5000, a_seed(rng), compiled())


@drawn(HOW)
def systems_inside(rng):
    """A node that is a diagram of its own, whose units may share repair
    crews, or have tasks."""
    inside = shared.crewed(rng, 3)
    while "call_out" in inside.options:
        inside = shared.crewed(rng, 3)
    if rng.random() < 0.5:
        inside = shared.of_other_lives(rng, least=2, stages=2)
    plain, edges, votes = shared.beside(rng, "inside", 2)
    diagram = Diagram([Inside("inside", inside), *plain], edges, votes, 1 / 64)
    yield from played(from_new(diagram), 5000, a_seed(rng), compiled())


@drawn(HOW)
def what_nodes_carry(rng):
    """What a system delivers of a demand, a node of states that each carry
    so much in it."""
    diagram = from_new(shared.with_a_node_of_states(rng, carries=True))
    diagram.capacity = {
        name: float(rng.integers(20, 101))
        for name in diagram.units
        if name != "node"
    }
    demand = float(rng.integers(20, 101))
    yield from played(diagram, 5000, a_seed(rng), compiled(), demand)


@dataclasses.dataclass(frozen=True)
class OnDuty(Alone):
    """A unit that ages only as it runs: from each of ``starts`` on, for so
    great a share of the time. A state is the share's place and the
    unit's."""

    starts: Tuple[int, ...] = (0,)
    shares: Tuple[float, ...] = (1.0,)
    until: int = 0

    def specs(self, step):
        plan = DutySchedule(
            "hours", tuple(step * t for t in self.starts), self.shares
        )
        return {self.name: self.unit.spec(step) | {"duty": plan}}

    def begins(self):
        return [(c, (0, s), counts) for c, s, counts in super().begins()]

    def _placed(self, place, changes):
        return [c._replace(after=(place, c.after)) for c in changes]

    def moves(self, state):
        place, s = state
        share = self.shares[place] if s[0] == "up" else 1.0
        for change in self._placed(place, super().moves(s)):
            yield change._replace(size=share * change.size)

    def up(self, state):
        return super().up(state[1])

    def planned(self, state):
        return super().planned(state[1])

    def due(self, t):
        rule = super().due(t) or (lambda s: [Change(1.0, s)])
        new = self.starts.index(t) if t in self.starts else None
        return lambda state: self._placed(
            state[0] if new is None else new, rule(state[1])
        )

    def period(self):
        return self.until

    def times(self, until):
        return super().times(until) | {t for t in self.starts if t}


@drawn(HOW)
def units_on_a_duty_plan(rng):
    """Units that age as they run, on a plan that changes, with tests or
    replacements on the calendar at times."""
    names, edges, votes = a_shape(rng, 1, 2)
    until, parts = 2000, []
    for name in names:
        changes = np.sort(rng.choice(np.arange(1, 20), 4, replace=False))
        shares = rng.choice([0.0, 0.25, 0.5, 1.0], 5)
        shares[rng.integers(5)] = 1.0
        mean = float(rng.uniform(100, 400))
        plans: list = [
            {},
            {"tested": (100, int(rng.integers(1, 101)), None, 1.0, 1)},
            {"replaced": (int(rng.integers(100, 300)), None)},
        ]
        unit = Unit(
            a_time(rng, mean, 3, one=True),
            steady(1 / (mean * rng.uniform(0.05, 0.5))),
            **plans[rng.integers(3)],
        )
        starts = (0, *(100 * int(t) for t in changes))
        plan = starts, tuple(map(float, shares)), until
        parts.append(OnDuty(name, unit, False, *plan))
    yield from played(
        Diagram(parts, edges, votes), until, a_seed(rng), compiled()
    )


# One rule at a time, in each of the loops that has it.

LINE: list = list(itertools.pairwise(["s", *"abc", "t"]))


@drawn(HOW)
def tests_that_take_long(rng):
    """A unit that wears, tested for a good part of the time: it does not
    age while it is off line for a test."""
    every = int(rng.integers(80, 121))
    unit = Unit(
        Stages(((1.0, 4, 4 / (every * rng.uniform(1.5, 2.5))),)),
        steady(1 / 5),
        tested=(every, every, steady(1 / (0.25 * every)), 1.0, 1),
    )
    diagram = Diagram([Alone("a", unit)], [("s", "a"), ("a", "t")])
    yield from played(diagram, 20 * every, a_seed(rng), loops())


@drawn(HOW)
def tests_that_miss(rng):
    """A failure that most tests miss waits for one that does not."""
    every, found = int(rng.integers(20, 61)), float(rng.uniform(0.2, 0.5))
    unit = Unit(
        steady(1 / (every * rng.uniform(2, 5))),
        None,
        tested=(every, every, None, found, int(rng.integers(4, 7))),
    )
    diagram = Diagram([Alone("a", unit)], [("s", "a"), ("a", "t")])
    yield from played(diagram, 60 * every, a_seed(rng), loops())


@drawn(HOW)
def crews_on_a_shift(rng):
    """Two crews that start on what has failed since the last shift, and
    stop their work at its end or go on over it."""
    first, long = int(rng.integers(0, 13)), int(rng.integers(6, 11))
    fails = {n: 1 / float(rng.uniform(40, 80)) for n in "abc"}
    takes: Any = {n: steady(1 / float(rng.uniform(5, 12))) for n in "abc"}
    for over in (False, True):
        hours = Hours(24, ((first, first + long),), over)
        units = Called(fails, takes, 2, hours=hours)
        diagram = Diagram([units], LINE, options=units.options(1.0))
        yield from played(diagram, 600, a_seed(rng), ["python"])


@drawn(HOW)
def one_repaired_first(rng):
    """One crew, which takes first the unit that can carry the system by
    itself, then one of the two that need each other."""
    rates: Any = {n: 1 / float(rng.uniform(40, 80)) for n in "abc"}
    repairs: Any = {n: 1 / float(rng.uniform(40, 60)) for n in "ab"}
    repairs["c"] = 1 / float(rng.uniform(10, 20))
    units = Crewed(
        tuple("abc"),
        tuple((rate, (name,)) for name, rate in rates.items()),
        repairs,
        1,
        {"a": 0, "b": 1, "c": 2},
        rates=rates,
    )
    # The unit "c", or the other two together.
    edges = [("s", "c"), ("c", "t"), ("s", "a"), ("a", "b"), ("b", "t")]
    diagram = Diagram([units], edges, options={"repair_crews": 1})
    yield from played(diagram, 4000, a_seed(rng), loops())


@drawn(HOW)
def a_cause_that_strikes_one_down(rng):
    """A cause that strikes both does nothing to one that is down: its
    repair goes on, and it fails no more."""
    rate, beta = 1 / float(rng.uniform(60, 100)), float(rng.uniform(0.4, 0.8))
    mended = float(rng.uniform(40, 80))
    causes = (
        *(((1 - beta) * rate, (name,)) for name in "ab"),
        (beta * rate, ("a", "b")),
    )
    takes: Any = dict.fromkeys("ab", Stages(((1.0, 3, 3 / mended),)))
    units = Crewed(("a", "b"), causes, takes, rates=dict.fromkeys("ab", rate))
    groups = {"ccf_groups": [CCFGroup(["a", "b"], BetaFactor(beta))]}
    diagram = Diagram(
        [units], repairable.SHAPES["parallel"][1], options=groups
    )
    yield from played(diagram, 3000, a_seed(rng), ["python"])


@drawn(HOW)
def a_crew_that_comes_late(rng):
    """A crew called out as soon as one unit waits, which takes long to
    come."""
    fails = {n: 1 / float(rng.uniform(50, 100)) for n in "abc"}
    takes: Any = {n: steady(1 / float(rng.uniform(10, 30))) for n in "abc"}
    late = Stages(((1.0, 2, 2 / float(rng.uniform(15, 30))),))
    units = Called(fails, takes, 1, call=1, own=late)
    diagram = Diagram([units], LINE, options=units.options(1.0))
    yield from played(diagram, 2000, a_seed(rng), ["python"])


@drawn(HOW)
def the_first_of_those_a_shock_fails(rng):
    """One crew, and a shock that fails three units at once, two of them
    needed: it takes them in the diagram's order, whatever each takes."""
    alone, shock = 1 / 3000, 1 / float(rng.uniform(150, 250))
    lasts = [rng.uniform(2, 5), rng.uniform(12, 18), rng.uniform(30, 40)]
    names = tuple("abc")
    causes = (*((alone, (name,)) for name in names), (shock, names))
    units = Crewed(
        names,
        causes,
        dict(zip(names, (1 / float(time) for time in rng.permutation(lasts)))),
        1,
        rates=dict.fromkeys(names, alone),
    )
    options = {
        "repair_crews": 1,
        "ccf_groups": [CCFGroup(list(names), Shocks(shock, 1.0))],
    }
    _, edges, votes = repairable.SHAPES["two of three"]
    diagram = Diagram([units], edges, votes, options=options)
    yield from played(diagram, 4000, a_seed(rng), ["python"])


@drawn(HOW)
def a_switch_that_fails(rng):
    """Four units, one needed, whose switch often fails, and two crews: the
    spare that was not switched in waits on until a unit is back from its
    repair."""
    mean = float(rng.uniform(50, 100))
    group = Group(
        "group",
        steady(1 / mean),
        steady(1 / (mean * rng.uniform(0.3, 0.8))),
        4,
        1,
        float(rng.choice([0.0, 0.4])),
        float(rng.uniform(0.4, 0.8)),
        2,
    )
    diagram = Diagram(
        [group],
        [("s", "group"), ("group", "t")],
        options={"repair_crews": 2},
    )
    yield from played(diagram, 3000, a_seed(rng), loops())
