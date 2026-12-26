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

Where a repair or a replacement takes a fixed time there is a delay for it
too (``BySteps``): the time is taken in parts that every delay is a whole
number of, one part after another.
"""

import math
from dataclasses import dataclass, replace
from itertools import product
from typing import Optional, Tuple, Union

import numpy as np
import surpyval as surv
from scipy.linalg import block_diag, expm
from scipy.special import gammainc, gammaincc, gammainccinv, gammaincinv

from repyability import NodeState, PerfectReliability, RepairableRBD
from repyability.tests.accuracy.lives import Life, few_digits
from repyability.tests.accuracy.repairable import SHAPES, a_life, a_time
from repyability.tests.accuracy.standard import Answer, drawn
from repyability.tests.accuracy.systems import Stages, System

HOW = "the state's delay equations, solved by a matrix exponential (by_age)"

#: What is counted along with a unit's state, after its stages.
COUNTS = ("failures", "preventive", "downtime", "planned downtime")


def equations(time) -> tuple:
    """How the stages of a ``time`` lead to each other, the chance of each as
    it starts, and the rate at which it ends from each: ``(flows, begins,
    ends)``. One that never ends has a stage that it does not leave, and one
    that is not made of ``Stages`` has none."""
    if not isinstance(time, Stages):
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0)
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


def lasted(time: Stages, since: float) -> np.ndarray:
    """The chance that a time that is not over ``since`` is at each stage."""
    flows, begins, _ = equations(time)
    stages = expm(flows * since) @ begins
    return stages / stages.sum()


def moved(A, first, j: int, gone: float) -> tuple:
    """A state ``gone`` hours into the ``j``-th part, and how fast it changes
    then: from the parts' matrix ``A`` and what they are ``first``."""
    size, upto = first.shape[1], (j + 1) * first.shape[1]
    parts = expm(A[:upto, :upto] * gone) @ first[: j + 1].ravel()
    return parts[-size:], A[upto - size : upto, :upto] @ parts


def coming_and_going(change, k: int, tasks: bool) -> tuple:
    """How many units come up, go down and fail in a unit of time, from how
    fast each state (a row) changes: its life has ``k`` stages, and those sent
    for replacement go down if the ``tasks`` take time."""
    busy = change.shape[1] - len(COUNTS)
    fails, sent = change[:, busy], change[:, busy + 1]
    down = fails + tasks * sent
    return down - change[:, k:busy].sum(axis=1), down, fails


class Replaced:
    """What ``ByAge`` and ``BySteps`` share: a unit of a ``life`` and a
    ``repair``, replaced at an age (``every`` hours) in the ``time`` given
    (None: at once). At the start it is ``age`` hours old, or ``down``: at
    work, ``("repair", 3.0)`` or ``("task", 3.0)``, for that long."""

    down: Optional[Tuple[str, float]]

    @property
    def state(self) -> Optional[NodeState]:
        """How it is at the start (None: new)."""
        if self.down is None:
            return NodeState(age=self.age) if self.age else None
        what, since = self.down
        return NodeState(
            alive=False, down_for=since, maintenance=what == "task"
        )

    def spec(self) -> dict:
        spec = {
            "reliability": self.model(),
            "repairability": self._time(self.repair),
            "preventive": {"policy": "age", "interval": self.every},
        }
        if self.time is not None:
            spec["preventive"]["duration"] = self._time(self.time)
        return spec


@dataclass(frozen=True)
class ByAge(Replaced):
    """A unit replaced at the age ``at``, its times all made of stages, that
    starts ``parts`` of ``at`` old, counted in parts of which ``at`` has
    ``whole``, or down. None fails in the first ``safe`` parts of its life,
    whose stages come after them, but one dead on arrival."""

    life: Stages
    repair: Stages
    at: float
    time: Optional[Stages] = None
    parts: int = 0
    whole: int = 1
    safe: int = 0
    down: Optional[Tuple[str, float]] = None

    @property
    def every(self) -> float:
        return self.at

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

        if self.down:
            # None is in at the start: one is put in as the work ends.
            what, since = self.down
            if what == "repair":
                jumps[0, k : k + m] = lasted(self.repair, since)
            else:
                jumps[0, k + m : busy] = lasted(self.time, since)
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
            j = self.part_at(t)
            out[row], _ = moved(A, first, j, t - j * self.part)
            if j and math.isclose(t, j * self.part, rel_tol=1e-12):
                # What happens as a part begins is not before it.
                before, _ = moved(A, first, j - 1, self.part)
                out[row, busy:] = before[busy:]
        counts = dict(zip(COUNTS, out[:, busy:].T))
        if self.safe >= self.whole and not self.life.at_once:
            # None is in for long enough to fail (the rest is rounding).
            counts["failures"] = np.zeros(len(times))
        return out[:, k:busy].sum(axis=1), counts

    def part_at(self, t: float) -> int:
        """The part that a time falls in."""
        return int(t / self.part * (1 + 1e-14))

    def rates(self, times):
        """How many units come up, go down and fail in a unit of time at each
        of the ``times``: just after it."""
        A, first = self.solved(float(np.max(times)) * (1 + 1e-9) + 1e-9)
        parts = [self.part_at(t) for t in times]
        changes = [
            moved(A, first, j, t - j * self.part)[1]
            for j, t in zip(parts, times)
        ]
        k = equations(self.life)[0].shape[0]
        return coming_and_going(np.array(changes), k, bool(self.time))

    def model(self):
        """The surpyval model of its life."""
        if not self.safe:
            return self.life.model()
        ((_, k, rate),) = self.life.routes
        kind = ("weibull", 1 / rate, 1.0) if k == 1 else ("gamma", k, rate)
        never, dead = self.life.never, self.life.at_once
        return Life(((1.0, *kind),), self.offset, dead, never).model()

    @staticmethod
    def _time(time: Stages):
        return time.model()


#: The powers of the time that ``BySteps`` keeps in each part.
POWERS = 17


class _Flow:
    """How many come by any time, at a rate that is a power series in each
    ``part`` of the time (``rate[j]``, its powers of the share of the part
    gone by), and so many ``exactly`` as each part begins."""

    def __init__(self, parts: int, part: float):
        self.rate, self.exactly = np.zeros((parts, POWERS)), np.zeros(parts)
        self.part = part

    def by(self, j, gone):
        """So many in part ``j`` before the share ``gone`` of it, but for
        those as it begins, and their mean over the share gone."""
        n = np.arange(1, POWERS + 1)
        powers = gone[:, None] ** n * self.rate[j] * self.part
        return (powers / n).sum(1), (powers * gone[:, None] / n / (n + 1)).sum(
            1
        ) * self.part

    def before(self, j, gone):
        """So many before each time, without those at it, and the integral
        of that up to the time."""
        one = np.ones(len(self.rate))
        whole, area = self.by(np.arange(len(self.rate)), one)
        begun = np.append(0.0, np.cumsum(whole + self.exactly))
        areas = (begun[:-1] + self.exactly) * self.part + area
        areas = np.append(0.0, np.cumsum(areas))
        some, area = self.by(j, gone)
        begun = begun[j] + self.exactly[j] * (gone > 0.0)
        return begun + some, areas[j] + begun * gone * self.part + area

    def lately(self, j, gone, parts: int):
        """So many in the last ``parts`` before each time, with those at it
        and without those at the first of them, and how long they have been
        there, added up."""
        one = np.ones(len(self.rate))
        whole, _ = self.by(np.arange(len(self.rate)), one)
        many = self.by(j, gone)[0]
        for row, (now, share) in enumerate(zip(j, gone)):
            first = now - parts
            many[row] += whole[max(first, 0) : now].sum()
            many[row] += self.exactly[max(first + 1, 0) : now + 1].sum()
            if first >= 0:
                early, _ = self.by(np.array([first]), np.array([share]))
                many[row] -= early[0]
        since = np.maximum(j - parts, 0), np.where(j >= parts, gone, 0.0)
        return many, self.before(j, gone)[1] - self.before(*since)[1]


@dataclass(frozen=True)
class BySteps(Replaced):
    """A unit whose repair and replacement may take a fixed time: a whole
    number of parts of ``part`` hours, as the age ``at`` that it is replaced
    at is, and how ``old`` it is at the start (``time`` 0: at once). A stage
    is to last a part or longer, on the mean.

    What the clock ends in a part began in one before it, at a rate known as
    a power series, and so the state's linear equations have a power series
    for their solution: the method of steps."""

    life: Stages
    repair: Union[Stages, int]
    at: int
    time: Union[Stages, int] = 0
    old: int = 0
    down: Optional[Tuple[str, float]] = None
    part: float = 1.0

    @property
    def every(self) -> float:
        return self.at * self.part

    @property
    def age(self) -> float:
        return self.old * self.part

    def model(self):
        """The surpyval model of its life."""
        return self.life.model()

    def _time(self, time):
        if isinstance(time, Stages):
            return time.model()
        return surv.ExactEventTime.from_params(time * self.part)

    def solved(self, parts: int):
        """The chance of each stage in each part of the time, as a power
        series, and what comes: ``failed``, and ``old``, at the age."""
        dead, h = self.life.at_once, self.part
        L, new, fails = equations(self.life)
        R, breaks, back = equations(self.repair)
        M, stops, done = equations(self.time)
        new = (1.0 - dead) * new
        k, m = len(new), len(breaks)
        size = k + m + len(stops)
        life, repair, task = slice(k), slice(k, k + m), slice(k + m, size)
        own = block_diag(L, R, M)
        own[repair, life] = np.outer(breaks, fails)
        put = np.zeros(size)
        put[life], put[repair] = new, dead * breaks
        over = np.zeros(size)
        over[repair], over[task] = back, done
        begun = np.zeros(size)
        begun[task] = stops
        left = np.zeros(size)
        left[life] = expm(L * self.at * h) @ new
        reach = left.sum()
        put_in, failed, old = (_Flow(parts, h) for _ in range(3))
        # What the clock ends, and how many parts after it began.
        ends = []
        if not isinstance(self.repair, Stages):
            ends.append((failed, self.repair))
        if not isinstance(self.time, Stages):
            ends.append((old, self.time))
        state, first, due = np.zeros(size), np.zeros(size), -1
        if self.down:
            what, since = self.down
            time = self.repair if what == "repair" else self.time
            if isinstance(time, Stages):
                state[repair if what == "repair" else task] = lasted(
                    time, since
                )
            else:
                back = time - round(since / h)
                if back < parts:
                    put_in.exactly[back] = 1.0
        elif self.old:
            state[life] = lasted(self.life, self.age)
            due = self.at - self.old
            first[life] = expm(L * due * h) @ state[life]
        else:
            put_in.exactly[0] = 1.0
        series = np.zeros((parts, POWERS, size))
        for j in range(parts):
            if j >= self.at:
                old.rate[j] = reach * put_in.rate[j - self.at]
                old.exactly[j] = reach * put_in.exactly[j - self.at]
                state = state - put_in.exactly[j - self.at] * left
            if j == due:
                old.exactly[j] += first.sum()
                state = state - first
            known = np.zeros(POWERS)
            for flow, wait in ends:
                if j >= wait:
                    known += flow.rate[j - wait]
                    put_in.exactly[j] += flow.exactly[j - wait]
            failed.exactly[j] = dead * put_in.exactly[j]
            state = state + put_in.exactly[j] * put + old.exactly[j] * begun
            leave = np.outer(old.rate[j], begun - left / reach)
            series[j, 0] = state
            for i in range(POWERS):
                now = series[j, i]
                put_in.rate[j, i] = known[i] + over @ now
                if i + 1 < POWERS:
                    now = own @ now + put_in.rate[j, i] * put + leave[i]
                    series[j, i + 1] = h * now / (i + 1)
            failed.rate[j] = series[j][:, life] @ fails + dead * put_in.rate[j]
            state = series[j].sum(axis=0)
        return series, failed, old, slice(k, k + m), slice(k + m, size)

    def values(self, times):
        """The chance of being down at each time, and the ``COUNTS`` by
        then (a dictionary)."""
        times = np.asarray(times, dtype=float)
        gone, j = np.modf(times / self.part)
        j = j.astype(int)
        series, failed, old, *stages = self.solved(int(j.max()) + 1)
        n = np.arange(POWERS)
        now = (gone[:, None] ** n)[:, :, None] * series[j]
        # Its integral, over the parts before and what is gone of this one.
        whole = (series / (n + 1)[:, None]).sum(axis=1)
        area = np.cumsum(whole, axis=0) - whole
        area = area[j] + (now * (gone[:, None] / (n + 1))[:, :, None]).sum(1)
        q, down_for = [], []
        for where, time, flow, what in zip(
            stages, (self.repair, self.time), (failed, old), ("repair", "task")
        ):
            if isinstance(time, Stages):
                q.append(now.sum(1)[:, where].sum(1))
                down_for.append(area[:, where].sum(1) * self.part)
                continue
            chance, length = flow.lately(j, gone, time)
            if self.down and self.down[0] == what:
                rest = time * self.part - self.down[1]
                chance = chance + (times < rest)
                length = length + np.minimum(times, rest)
            q.append(chance)
            down_for.append(length)
        counts = (
            failed.before(j, gone)[0],
            old.before(j, gone)[0],
            down_for[0] + down_for[1],
            down_for[1],
        )
        return q[0] + q[1], dict(zip(COUNTS, counts))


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
    # And at those times themselves, the first of which many come to.
    t = np.r_[t, visit, unit.at - unit.age]
    t = np.sort(t[(t > 0) & (t <= most)])
    yield from compared(units, edges, votes, t)
    yield from changing(unit, np.r_[0.0, t])


@drawn("replacements late by gamma times, whose sums are gamma times")
def replaced_many_times(rng):
    """A unit replaced at an age that none of them fails before, some hundreds
    of times, each taking a time that varies: the later a replacement, the
    more of those times it is late by. Its values while one of them has hardly
    ever begun yet, or is all but over."""
    mean = 1000 * np.exp(rng.uniform(-0.5, 0.5))
    at = few_digits(mean * 10 ** rng.uniform(-2, -0.3))
    # The spread of a replacement's time is from 0.1 to 3.
    shape = few_digits(10 ** rng.uniform(-0.95, 2))
    each = few_digits(at * 10 ** rng.uniform(-3.5, 0))
    nth, chance = rng.integers(3, 300, 6), 10 ** rng.uniform(-8, -0.3, 6)
    late = np.where(
        rng.random(6) < 0.5,
        gammaincinv((nth - 1) * shape, chance),
        gammainccinv(nth * shape, chance),
    )
    t = np.sort(nth * at + late * each / shape)
    down, tasks, off_line = np.zeros((3, 6))
    for n in range(1, int(t[-1] // at) + 1):
        on = t > n * at
        since = (t[on] - n * at) * shape / each
        (before, late), (over, going) = (
            _gamma(k * shape, since) for k in (n - 1, n)
        )
        down[on] += np.where(over < 0.5, before - over, going - late)
        tasks[on] += before
        # (How long since it began, less how long since it was over.)
        spent = _gamma_integral((n - 1) * shape, since)
        spent -= _gamma_integral(n * shape, since)
        off_line[on] += spent * each / shape
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Weibull.from_params(
                    [mean, 2.0], gamma=1.5 * at
                ),
                "repairability": surv.Exponential.from_params([1 / each]),
                "preventive": {
                    "policy": "age",
                    "interval": at,
                    "duration": surv.Gamma.from_params([shape, shape / each]),
                },
            }
        },
    )
    yield Answer(
        "RepairableRBD.point_unavailability",
        lambda: rbd.point_unavailability(t),
        down,
    )
    events = rbd.expected_events(t)
    for what, given, right in (
        ("node_preventive", events.node_preventive["a"], tasks),
        ("system_planned_outages", events.system_planned_outages, tasks),
        ("node_downtime", events.node_downtime["a"], off_line),
        ("system_failures", events.system_failures, np.zeros(6)),
    ):
        yield Answer(f"RepairableRBD.expected_events {what}", given, right)


def _gamma(shape: float, x: np.ndarray) -> tuple:
    """The chances that a gamma time of this ``shape`` (0: none) is over by
    each ``x``, and that it is not."""
    if shape == 0:
        return np.ones(len(x)), np.zeros(len(x))
    return gammainc(shape, x), gammaincc(shape, x)


def _gamma_integral(shape: float, x: np.ndarray) -> np.ndarray:
    """How long, by each ``x``, a gamma time of this ``shape`` has been
    over, on average."""
    return x * _gamma(shape, x)[0] - shape * gammainc(shape + 1, x)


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
    if len(units) == 1:  # the system's are then the unit's own
        for field in ("failures", "downtime"):
            yield Answer(
                f"RepairableRBD.expected_events system_{field}",
                getattr(events, f"system_{field}"),
                counts[field],
            )


def changing(unit: ByAge, t):
    """How fast a unit's availability changes at the times ``t``, and how
    often it fails: just after each, where some are replaced, or are first
    back, at that very instant."""
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit.spec()})
    state = {"a": unit.state} if unit.state else None
    back, down, fails = unit.rates(t)
    yield Answer(
        "RepairableRBD.failure_frequency",
        lambda: rbd.failure_frequency(t, state=state),
        fails,
    )
    yield Answer(
        "RepairableRBD.availability_rate rate",
        lambda: rbd.availability_rate(t, state=state).rate,
        back - down,
        size=as_a_slope(back + down, 1.0 - unit.values(t)[0], t, unit.part),
    )


def as_a_slope(turnover, up, t, least: float):
    """How large a slope in time is taken to be: for a change in proportion to
    the time (from the ``least`` on), a hundredth of the availability, or of
    what comes back and what goes down."""
    return np.maximum(turnover, 0.01 * up / np.maximum(t, least))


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
        unit = replace(unit, down=("repair", float(late * known)))
    else:
        dead = float(rng.uniform(0.01, 0.45))
        unit = replace(unit, life=replace(unit.life, at_once=dead))
    again = 2 * unit.at + (unit.time.mean if unit.time else 0.0)
    ages = np.array([unit.offset or unit.at] * 3 + [unit.at] * 3 + [again] * 2)
    away = min(late, unit.at / 2) * 10 ** rng.uniform(-2, 0.7, 8)
    t = np.sort(ages + away * [-1, 1, 1, -1, 1, 1, -1, 1])
    most = 16 * unit.part
    t = t[(t > 0) & (t <= most)]
    yield from compared({names[0]: unit}, edges, votes, t)
    ages = np.unique(ages[:6])
    yield from changing(unit, np.sort(np.r_[0.0, t, ages[ages <= most]]))
