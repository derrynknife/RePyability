"""Units replaced at an age, exactly, for times made of exponential stages.

A unit put into service at ``u`` and still up at ``u + T`` is replaced
then, so what leaves for replacement at a time depends on the units put in
``T`` before: the state's equations have a delay. A life may also start with
a time in which no unit fails, a whole number of parts of ``T``: those put in
at ``u`` come to its first stage that much later. Written side by side for
each part (``Z_j(v)``, the state ``v`` into the ``j``-th) they are
ordinary linear equations, each part driven by the ones before it, and
their solution is a matrix exponential. What is put in at a known instant (the
first unit, and those that take its place at once) is followed apart.
"""

from dataclasses import dataclass, replace
from itertools import product
from typing import Optional

import numpy as np
from scipy.linalg import block_diag, expm

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.lives import Life, few_digits
from repyability.tests.accuracy.repairable import SHAPES, a_life, a_time
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Stages, System

HOW = "the state's delay equations, solved by a matrix exponential (by_age)"

#: What is counted along with a unit's state, after its stages.
COUNTS = ("failures", "preventive", "downtime", "planned downtime")


def equations(time: Stages) -> tuple:
    """How the stages of a ``time`` lead to each other, the chance of each as
    it starts, and the rate at which it ends from each: ``(flows, begins,
    ends)``. One that never ends has a stage that it does not leave."""
    routes = [(share, k, rate) for share, k, rate in time.routes]
    if time.never:
        left = 1 - time.never / (1 - time.at_once)
        routes = [(share * left, k, rate) for share, k, rate in routes]
        routes.append((1 - left, 1, 0.0))
    flows = block_diag(
        *(rate * (np.eye(k, k=-1) - np.eye(k)) for _, k, rate in routes)
    )
    begins = np.concatenate([share * np.eye(k)[0] for share, k, _ in routes])
    ends = np.concatenate([rate * np.eye(k)[-1] for _, k, rate in routes])
    return flows, begins, ends


@dataclass(frozen=True)
class ByAge:
    """A unit of a ``life`` and a ``repair``, replaced at the age ``at``
    in the ``time`` given (None: at once), and ``parts`` of ``at`` old at the
    start, counted in parts of which ``at`` has ``whole``. None fails in the
    first ``safe`` parts of its life, whose stages come after them, but one
    dead on arrival. One that is ``down`` at the start is in a repair that
    has lasted that long."""

    life: Stages
    repair: Stages
    at: float
    time: Optional[Stages] = None
    parts: int = 0
    whole: int = 1
    safe: int = 0
    down: Optional[float] = None

    @property
    def state(self) -> Optional[NodeState]:
        """How it is at the start (None: new)."""
        if self.down is not None:
            return NodeState(alive=False, down_for=self.down)
        return NodeState(age=self.age) if self.parts else None

    @property
    def part(self) -> float:
        return self.at / self.whole

    @property
    def age(self) -> float:
        return self.part * self.parts

    @property
    def offset(self) -> float:
        return self.part * self.safe

    def solved(self, length: float):
        """The stacked equations' matrix, for all the parts of ``at`` in
        ``length``, and what the state is in each part at its start."""
        flows, begins, fails = equations(self.life)
        repairs, broken, mended = equations(self.repair)
        tasks, begun, done = np.zeros((0, 0)), np.zeros(0), np.zeros(0)
        if self.time:
            tasks, begun, done = equations(self.time)
        k, m, n = fails.size, mended.size, done.size
        busy, size = k + m + n, k + m + n + len(COUNTS)
        failures, preventive, downtime, planned = range(busy, size)
        own = np.zeros((size, size))
        own[:busy, :busy] = block_diag(flows, repairs, tasks)
        # What a failure, a unit put in that may fail from now on, and one
        # sent for its replacement each add to the state.
        broke, enters, sent = np.zeros((3, size))
        broke[k : k + m], broke[failures] = broken, 1.0
        enters[:k] = begins
        sent[k + m : busy], sent[preventive] = begun, 1.0
        own[:, :k] += np.outer(broke, fails)
        own[downtime, k:busy] = 1.0
        own[planned, k + m : busy] = 1.0
        # The rate at which units are put into service, from the state.
        starts = np.r_[np.zeros(k), mended, done, np.zeros(len(COUNTS))]
        dead, whole, safe = self.life.at_once, self.whole, self.safe
        # Those put in that long ago that are up as they come to the age.
        left = np.zeros(size)
        if safe < whole:
            left[:k] = expm(flows * self.part * (whole - safe)) @ begins
        kept = left.sum() if safe < whole else 1.0
        blocks = int(np.ceil(length / self.part - 1e-9))
        A = np.zeros((blocks, size, blocks, size))
        for j in range(blocks):
            A[j, :, j] = own
            # With replacements at once, those put in are also the ones
            # replaced, who were put in themselves one age before.
            share, lag = 1.0, 0
            while lag <= j and share:
                for more, what in (
                    (0, dead * broke),
                    (safe, (1 - dead) * enters * (safe < whole)),
                    (whole, (1 - dead) * (kept * sent - left)),
                ):
                    if lag + more <= j:
                        A[j, :, j - lag - more] += share * np.outer(
                            what, starts
                        )
                share *= 0.0 if n else (1 - dead) * kept
                lag += whole
        A = A.reshape(blocks * size, blocks * size)
        # What is put in at a known instant: the first unit, and with
        # replacements at once, each that takes the place of one.
        jumps = np.zeros((blocks + 2 * whole + safe + 1, size))

        def put_in(j: int, share: float) -> None:
            while j < blocks and share:
                jumps[j] += share * dead * broke
                share *= 1 - dead
                if safe < whole:
                    jumps[j + safe] += share * enters
                j += whole
                jumps[j] += share * (kept * sent - left)
                share *= 0.0 if n else kept

        if self.down is not None:
            # None is in at the start: one is put in as the repair ends.
            left_in = expm(repairs * self.down) @ broken
            jumps[0, k : k + m] = left_in / left_in.sum()
        elif self.parts:
            # The one in at the start, known to be up at its age.
            old, due = self.parts, whole - self.parts
            now = np.zeros(size)
            now[:k] = begins
            if old > safe:
                now[:k] = expm(flows * self.part * (old - safe)) @ begins
                now /= now.sum()
            reached = now.copy()
            wait = min(due, whole - safe)
            if safe < whole:
                jumps[max(safe - old, 0)] += now
                reached[:k] = expm(flows * self.part * wait) @ now[:k]
                jumps[due] -= reached
            jumps[due] += reached.sum() * sent
            if not n:
                put_in(due, reached.sum())
        else:
            put_in(0, 1.0)
        first, state = np.zeros((blocks, size)), np.zeros(size)
        step = expm(A * self.part)
        for j in range(blocks):
            first[j] = state + jumps[j]
            state = (
                step[j * size : (j + 1) * size, : (j + 1) * size]
                @ first[: j + 1].ravel()
            )
        return A, first

    def values(self, times):
        """The chance of being down at each time, and the ``COUNTS`` by
        then (a dictionary)."""
        times = np.asarray(times, dtype=float)
        A, first = self.solved(float(times.max()) * (1 + 1e-9) + 1e-9)
        size, k = first.shape[1], equations(self.life)[0].shape[0]
        busy = size - len(COUNTS)
        out = np.empty((len(times), size))
        for row, t in enumerate(times):
            j = min(int(t / self.part * (1 + 1e-14)), len(first) - 1)
            upto = (j + 1) * size
            move = expm(A[:upto, :upto] * (t - j * self.part))
            out[row] = move[-size:] @ first[: j + 1].ravel()
        counts = dict(zip(COUNTS, out[:, busy:].T))
        return out[:, k:busy].sum(axis=1), counts

    def model(self):
        """The surpyval model of its life."""
        if not self.safe:
            return self.life.model()
        ((_, k, rate),) = self.life.routes
        kind = ("weibull", 1 / rate, 1.0) if k == 1 else ("gamma", k, rate)
        never, dead = self.life.never, self.life.at_once
        return Life(((1.0, *kind),), self.offset, dead, never).model()

    def spec(self):
        spec = {
            "reliability": self.model(),
            "repairability": self.repair.model(),
            "preventive": {"policy": "age", "interval": self.at},
        }
        if self.time:
            spec["preventive"]["duration"] = self.time.model()
        return spec


def a_unit(rng) -> ByAge:
    """A unit of any life in the standard's range that stages make: early or
    wearing, of two modes, with a time in which none fails (so that they fail
    close together), and with some dead on arrival or that never fail."""
    mean, whole = 1000 * np.exp(rng.uniform(-0.5, 0.5)), int(
        rng.integers(1, 4)
    )
    at = mean * 10 ** rng.uniform(-1.5, 1)
    part, safe = few_digits(at / whole), 0
    life = a_life(rng, mean, 4)
    if len(life.routes) == 1 and rng.random() < 0.5:
        # (At most 0.9 of the mean, whose spread is then a tenth at least.)
        safe = int(min(rng.integers(1, 2 * whole + 1), 0.9 * mean // part))
        life = replace(
            life,
            routes=tuple(
                (share, k, k / (mean - safe * part))
                for share, k, _ in life.routes
            ),
        )
    time = None
    if rng.random() < 0.7:
        time = a_time(rng, mean * 10 ** rng.uniform(-4, -0.5), 2)
    return ByAge(
        life,
        a_time(rng, mean * 10 ** rng.uniform(-4, 0), 2),
        part * whole,
        time,
        int(rng.integers(0, whole)),
        whole,
        safe,
    )


@drawn(HOW)
def replaced_by_age(rng):
    """One to three units, each replaced at an age of its own, from new or
    from an age: the units' values, and the system's chance of being
    down."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {name: a_unit(rng) for name in names}
    # (Each part of an age is followed with all those before it.)
    most = min(5000.0, *(16 * unit.part for unit in units.values()))
    t = most * 10 ** rng.uniform(-3.7, 0, 5)
    # And soon after units of the first one come to the age.
    unit = units[names[0]]
    visit = unit.at * rng.integers(1, 4, 3) - unit.age
    busy = unit.time.mean if unit.time else unit.repair.mean
    t = np.r_[t, visit + busy * 10 ** rng.uniform(-2, 0.5, 3)]
    yield from compared(units, edges, votes, np.sort(t[(t > 0) & (t <= most)]))


def compared(units, edges, votes, t):
    """What a diagram of the ``units`` says of the times ``t``, beside their
    delay equations."""
    names = list(units)
    nodes = {name: unit.spec() for name, unit in units.items()}
    nodes |= {vote: PerfectReliability for vote in votes}
    rbd = RepairableRBD(edges, nodes, k=votes)
    state = {n: unit.state for n, unit in units.items() if unit.state}
    state = state or None
    values = {name: unit.values(t) for name, unit in units.items()}
    system = System(dict.fromkeys(names), edges, votes)
    q = 0.0
    for each in product([True, False], repeat=len(names)):
        if not system.works({n for n, ok in zip(names, each) if ok}):
            down = [values[n][0] for n in names]
            q = q + np.prod(
                [1 - x if ok else x for ok, x in zip(each, down)], axis=0
            )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t, state=state),
        q,
    )
    events = rbd.expected_events(t, state=state)
    for name, (_, counts) in values.items():
        for field, count in (
            ("node_failures", "failures"),
            ("node_preventive", "preventive"),
            ("node_downtime", "downtime"),
        ):
            yield Answer(
                "RepairableRBD.expected_events " + field,
                getattr(events, field)[name],
                counts[count],
            )


@drawn(HOW)
def put_in_late(rng):
    """A unit put in as late as a repair of varying length lasts, so that
    what happens at an age comes as late: one down at first, or one of which
    a share is dead on arrival. Its values about when one put in at once
    comes to its age, and could first fail: before, when nothing is due yet,
    and after."""
    names, edges, votes = SHAPES["one"]
    unit = a_unit(rng)
    while unit.at > unit.offset + unit.life.mean:  # few would reach it
        unit = a_unit(rng)
    unit, late = replace(unit, parts=0), unit.repair.mean
    if len(unit.life.routes) > 1 or rng.random() < 0.5:
        known = rng.choice([0.0, rng.uniform(0.1, 2)])
        unit = replace(unit, down=float(late * known))
    else:
        dead = float(rng.uniform(0.01, 0.45))
        unit = replace(unit, life=replace(unit.life, at_once=dead))
    again = 2 * unit.at + (unit.time.mean if unit.time else 0.0)
    ages = np.array([unit.offset or unit.at] * 3 + [unit.at] * 3 + [again] * 2)
    away = min(late, unit.at / 2) * 10 ** rng.uniform(-2, 0.7, 8)
    t = np.sort(ages + away * [-1, 1, 1, -1, 1, 1, -1, 1])
    t = t[(t > 0) & (t <= 16 * unit.part)]
    yield from compared({names[0]: unit}, edges, votes, t)
