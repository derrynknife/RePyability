"""Units replaced at an age, exactly, for times made of exponential stages.

A unit put into service at ``u`` and still up at ``u + T`` is replaced
then, so what leaves for replacement at a time depends on the units put in
``T`` before: the state's equations have a delay. Written side by side for
each length ``T`` of time (``Z_j(v)``, the state at ``j T + v``) they are
ordinary linear equations, each length driven by the one before it, and
their solution is a matrix exponential. The first unit, put in at 0, is
followed apart: it reaches the age at a known instant.
"""

from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np
from scipy.linalg import expm

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.repairable import SHAPES, a_time
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Stages, System

HOW = "the state's delay equations, solved by a matrix exponential (by_age)"

#: What is counted along with a unit's state, after its stages.
COUNTS = ("failures", "preventive", "downtime", "planned downtime")


@dataclass(frozen=True)
class ByAge:
    """A unit of a ``life`` and a ``repair``, replaced at the age ``at``
    in the ``time`` given (None: at once), each of one route of stages, and
    ``parts`` of ``at`` old at the start, counted in parts of which ``at``
    has ``whole``."""

    life: Stages
    repair: Stages
    at: float
    time: Optional[Stages] = None
    parts: int = 0
    whole: int = 1

    @property
    def age(self) -> float:
        return self.at * self.parts / self.whole

    def _stages(self):
        ((_, k, up),) = self.life.routes
        ((_, m, back),) = self.repair.routes
        ((_, n, done),) = self.time.routes if self.time else ((0, 0, 0.0),)
        return k, up, m, back, n, done

    def _survivors(self, age: float) -> np.ndarray:
        """The chance that a new unit is up at ``age``, in each stage."""
        k, rate, *_ = self._stages()
        stage = np.exp(-rate * age) * np.ones(k)
        for j in range(1, k):
            stage[j] = stage[j - 1] * rate * age / j
        return stage

    def solved(self, length: float):
        """The stacked equations' matrix, for all the parts of ``at`` in
        ``length``, and what the state is in each part at its start."""
        k, up, m, back, n, done = self._stages()
        busy, size = k + m + n, k + m + n + len(COUNTS)
        failures, preventive, downtime, planned = range(busy, size)
        # What each stage leads to, and what it adds to the counts.
        own = np.zeros((size, size))
        for first, count, rate, after in (
            (0, k, up, k),
            (k, m, back, 0),
            (k + m, n, done, 0),
        ):
            for j in range(first, first + count):
                last = j == first + count - 1
                own[j, j] -= rate
                own[after if last else j + 1, j] += rate
        own[failures, k - 1] = up
        own[downtime, k:busy] = 1.0
        own[planned, k + m : busy] = 1.0
        # The rate at which units are put into service, from the state.
        starts = np.zeros(size)
        starts[k + m - 1] = back
        if n:
            starts[busy - 1] = done
        # A unit put in that long ago leaves its stage for a replacement.
        left = self._survivors(self.at)
        leaves = np.zeros(size)
        leaves[:k] = -left
        leaves[k + m if n else 0] += left.sum()
        leaves[preventive] = left.sum()
        blocks = int(np.ceil(length / self.at * self.whole - 1e-9))
        # The units put in are those back from work, and with replacements
        # at once also those replaced: put in themselves one age before.
        A = np.zeros((blocks * size, blocks * size))
        for j in range(blocks):
            A[j * size : (j + 1) * size, j * size : (j + 1) * size] = own
            share = 1.0
            for i in range(j - self.whole, -1, -self.whole):
                A[
                    j * size : (j + 1) * size, i * size : (i + 1) * size
                ] += share * np.outer(leaves, starts)
                share *= 0.0 if n else left.sum()
        # The first unit, and when it (and with replacements at once, each
        # unit that takes its place) reaches the age.
        state = np.zeros(size)
        state[:k] = self._survivors(self.age)
        state /= state.sum()
        due, alive = self.whole - self.parts, state[:k].copy()
        first = np.zeros((blocks, size))
        step = expm(A * self.at / self.whole)
        for j in range(blocks):
            if j == due:
                wait = self._survivors(due * self.at / self.whole)
                reached = np.convolve(alive, wait)[:k]
                reach = reached.sum()
                state[:k] -= reached
                state[k + m if n else 0] += reach
                state[preventive] += reach
            elif j > due and not n and (j - due) % self.whole == 0:
                state[:k] -= reach * left
                reach *= left.sum()
                state[0] += reach
                state[preventive] += reach
            first[j] = state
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
        size, part = first.shape[1], self.at / self.whole
        k, busy = self._stages()[0], size - len(COUNTS)
        out = np.empty((len(times), size))
        for row, t in enumerate(times):
            j = min(int(t / part * (1 + 1e-14)), len(first) - 1)
            upto = (j + 1) * size
            move = expm(A[:upto, :upto] * (t - j * part))
            out[row] = move[-size:] @ first[: j + 1].ravel()
        counts = dict(zip(COUNTS, out[:, busy:].T))
        return out[:, k:busy].sum(axis=1), counts

    def spec(self):
        spec = {
            "reliability": self.life.model(),
            "repairability": self.repair.model(),
            "preventive": {"policy": "age", "interval": self.at},
        }
        if self.time:
            spec["preventive"]["duration"] = self.time.model()
        return spec


@drawn(HOW)
def replaced_by_age(rng):
    """One to three units, each replaced at an age of its own, from new or
    from an age: the units' values, and the system's chance of being
    down."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {}
    for name in names:
        mean = 1000 * np.exp(rng.uniform(-0.5, 0.5))
        time = None
        if rng.random() < 0.7:
            time = a_time(rng, mean * 10 ** rng.uniform(-3, -1), 2, one=True)
        whole = int(rng.integers(1, 4))
        units[name] = ByAge(
            a_time(rng, mean, 5, one=True),
            a_time(rng, mean * 10 ** rng.uniform(-3, -0.5), 2, one=True),
            float(mean * 10 ** rng.uniform(-0.6, 0.4)),
            time,
            int(rng.integers(0, whole)),
            whole,
        )
    nodes = {name: unit.spec() for name, unit in units.items()}
    nodes |= {vote: PerfectReliability for vote in votes}
    rbd = RepairableRBD(edges, nodes, k=votes)
    state = {n: NodeState(age=u.age) for n, u in units.items() if u.age}
    state = state or None
    t = 1000 * 10 ** rng.uniform(-3, 0.7, 5)
    # And soon after units of the first one come to the age.
    unit = units[names[0]]
    visit = unit.at * rng.integers(1, 4, 3) - unit.age
    busy = unit.time.mean if unit.time else unit.repair.mean
    t = np.sort(np.r_[t, visit + busy * 10 ** rng.uniform(-2, 0.5, 3)])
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
