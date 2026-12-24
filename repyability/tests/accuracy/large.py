"""Systems of 30 to 60 parts, whose states are too many to count.

The parts are independent and stand in branches within branches, in series,
in parallel or voted, so the chance that the system works is worked out from
the innermost branches out (``Nested``), in sums and products of chances
alone: nothing is subtracted, and a small one keeps its digits."""

import functools
import math
from typing import Any, Dict

import numpy as np

from repyability import PerfectReliability, RepairableRBD
from repyability.tests.accuracy import diagrams, repairable, systems
from repyability.tests.accuracy.repairable import a_length, a_time
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.transform import agreed
from repyability.tests.accuracy.unrepaired import (
    System,
    a_diagram,
    a_life,
    drawn_times,
)

HOW = "from the innermost branches out, each part worked out by itself"


def among(branches) -> list:
    """The chance of each number of the ``branches`` working, from each
    one's chances of working and of not."""
    found: list = [1.0]
    for works, fails in branches:
        found = [
            less * fails + more * works
            for less, more in zip([*found, 0.0], [0.0, *found])
        ]
    return found


class Nested:
    """What ``unrepaired.Counted`` says of a system, of one put together as
    ``whole`` says (``unrepaired.Diagram``) and of any size."""

    def __init__(self, parts, whole):
        self.parts, self.whole = list(parts), whole

    def chances(self, p, q, whole=None):
        """The chances that the system works and that it has failed."""
        whole = whole or self.whole
        if isinstance(whole, str):
            return p[whole], q[whole]
        needed, branches = whole
        found = among(self.chances(p, q, each) for each in branches)
        return sum(found[needed:]), sum(found[:needed])

    def birnbaum(self, p, q) -> Dict[str, Any]:
        """The chance that the others leave the system up to each part."""
        found = {}

        def within(whole, critical):
            if isinstance(whole, str):
                found[whole] = critical
                return
            needed, branches = whole
            each = [self.chances(p, q, branch) for branch in branches]
            for i, branch in enumerate(branches):
                others = among(each[:i] + each[i + 1 :])
                within(branch, critical * others[needed - 1])

        within(self.whole, np.ones_like(np.asarray(p[self.parts[0]], float)))
        return {part: found[part] for part in self.parts}


class Large(System):
    """An ``unrepaired.System`` of any size."""

    def __init__(self, diagram, lives):
        super().__init__(diagram, lives, Nested(diagram.parts, diagram.whole))


def a_large_one(rng):
    """A diagram of 30 to 60 parts."""
    return a_diagram(rng, int(rng.integers(30, 61)), bridges=False)


@drawn(HOW + ", its life's formula written out")
def unrepaired_parts(rng):
    """A system of 30 to 60 parts of any lives: its reliability and its mean
    life, the times by which given shares have failed, and which parts
    matter."""
    diagram = a_large_one(rng)
    system = Large(
        diagram,
        {
            part: a_life(rng, 1000 * math.exp(rng.uniform(-1, 1)))
            for part in diagram.parts
        },
    )
    rbd = diagrams.built(diagram, diagrams.models(system))
    said, t = diagrams.SAID, drawn_times(rng, system.longest)
    yield Answer(said + "sf", lambda: rbd.sf(t), system.works(t))
    yield Answer(said + "ff", lambda: rbd.ff(t), system.fails(t))
    yield from diagrams.densities(said + "df", rbd, system, t, system.density)
    yield from diagrams.how_long(said, rng, system, rbd)
    few = diagrams.times_for(rng, system, 3)
    yield from measured(said, rbd, system.counted, *system.at(few), [few])


def measured(said, rbd, nested, p, q, given):
    """Which parts matter, by the chances of each's working ``p`` and of its
    having failed ``q``; the package is asked with what is ``given``."""
    parts = nested.parts
    critical = nested.birnbaum(p, q)
    down = nested.chances(p, q)[1]
    held = {
        part: [
            nested.chances(
                {**p, part: 0 * q[part] + up},
                {**q, part: 0 * q[part] + 1 - up},
            )[1]
            for up in (0, 1)
        ]
        for part in parts
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        right = {
            "birnbaum_importance": critical,
            "criticality_importance": {
                part: critical[part] * q[part] / down for part in parts
            },
            "risk_achievement_worth": {
                part: held[part][0] / down for part in parts
            },
            "risk_reduction_worth": {
                part: down / held[part][1] for part in parts
            },
        }
    for name, values in right.items():
        yield Answer(
            said + name,
            diagrams.rows(parts, getattr(rbd, name), *given),
            [values[part] for part in parts],
        )


class Mended:
    """A repaired ``unit`` at whole numbers of steps, up to ``until``: its
    chances of being up and down, and how often it fails."""

    def __init__(self, unit, step: float):
        self.step = step
        alone = systems.System({"it": unit}, [("s", "it"), ("it", "t")])
        self.chain = alone.chain()
        self.up = np.array(
            [float(alone.working(state)) for state in self.chain.states]
        )
        n = len(self.up)
        place = n + self.chain.names[("it", "failures")]
        self.fails = self.chain.rates[:n, place]
        ever = self.chain.long_run()
        self.ever = ever["downtime"], ever[("it", "failures")]

    def at(self, steps) -> tuple:
        """The chances of being up and down, and the failures per unit of
        time."""
        rows = self.chain.follow(steps, self.step).rows[:, : len(self.up)]
        return rows @ self.up, rows @ (1 - self.up), rows @ self.fails


def over(work, until: int, pieces: int = 32) -> float:
    """The integral of ``work(steps)`` up to the ``until``-th step, a power
    of two: Simpson's rule on pieces of steps that double in length from the
    start on, where the repairs begin to show."""
    ends = [
        0,
        *(pieces * 2**i for i in range(int(until / pieces).bit_length())),
    ]
    total = 0.0
    for a, b in zip(ends, ends[1:]):
        at = np.linspace(a, b, pieces + 1).astype(int)
        share = np.r_[1.0, np.tile([4.0, 2.0], pieces // 2)[:-1], 1.0]
        total += float(share @ work(at)) * (b - a) / pieces / 3
    return total


@drawn(HOW + ", every state of its own followed (chain.Chain)")
def repaired_parts(rng):
    """A system of 30 to 60 units of two or three kinds, each kind of a life
    and a repair of its own: how it does over time and in the long run, and
    which units matter."""
    diagram, step = a_large_one(rng), 2.0**-10
    kinds = []
    for _ in range(int(rng.integers(2, 4))):
        mean = 1000 * math.exp(rng.uniform(-1, 1))
        repair = a_time(rng, a_length(rng, mean, mean), 3)
        kinds.append(systems.Unit(repairable.a_life(rng, mean, 4), repair))
    kind_of = {part: int(rng.integers(len(kinds))) for part in diagram.parts}
    rbd = RepairableRBD(
        diagram.edges,
        {part: kinds[kind].spec(step) for part, kind in kind_of.items()}
        | {vote: PerfectReliability for vote in diagram.votes},
        k=diagram.votes,
    )
    nested = Nested(diagram.parts, diagram.whole)
    mended = [Mended(unit, step) for unit in kinds]

    def of_each(values, which) -> dict:
        return {part: values[kind][which] for part, kind in kind_of.items()}

    said = "RepairableRBD."
    steps = np.unique((2 ** rng.uniform(0, 24, 4)).astype(int))
    each, t = [unit.at(steps) for unit in mended], steps * step
    works, fails = nested.chances(of_each(each, 0), of_each(each, 1))
    yield Answer(
        said + "point_availability", lambda: rbd.point_availability(t), works
    )
    yield Answer(
        said + "point_unavailability",
        lambda: rbd.point_unavailability(t),
        fails,
    )

    def rate(steps):
        """How often the system fails."""
        each = [unit.at(steps) for unit in mended]
        critical = nested.birnbaum(of_each(each, 0), of_each(each, 1))
        return sum(
            critical[part] * each[kind][2] for part, kind in kind_of.items()
        )

    until = 2 ** int(rng.integers(12, 24))
    # (Those dead on arrival have failed at 0.)
    first = [np.array(unit.at([0])[:2])[:, 0] for unit in mended]
    count = nested.chances(of_each(first, 0), of_each(first, 1))[1]
    count += step * agreed([over(rate, until, 64)], [over(rate, until)], 1e-4)
    if np.isfinite(count[0]):
        yield Answer(
            said + "expected_events system_failures",
            lambda: rbd.expected_events(until * step).system_failures,
            count[0],
        )

    # In the long run.
    each = [(1 - unit.ever[0], *unit.ever) for unit in mended]
    p, q = of_each(each, 0), of_each(each, 1)
    works, fails = nested.chances(p, q)
    critical = nested.birnbaum(p, q)
    often = math.fsum(
        critical[part] * each[kind][2] for part, kind in kind_of.items()
    )
    for name, right in (
        ("mean_availability", works),
        ("mean_unavailability", fails),
        ("system_failure_frequency", often),
    ):
        yield Answer(said + name, functools.partial(getattr(rbd, name)), right)
    if fails:
        yield from measured(said, rbd, nested, p, q, [])
