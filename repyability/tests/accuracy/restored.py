"""Units that their planned tasks, at an operating age, restore only partly,
exactly, for times made of exponential stages.

A unit that has worked for ``I`` since it was last put back goes for a task,
after which it is of a virtual age known beforehand: the one Kijima's rule
gives from the age before, one given, or 0 after the task that replaces it. A
unit of a life made of stages is, at a virtual age, at each stage with the
chance that a new one still up at that age is. So the units between one task
and the next are of as many kinds as there are tasks behind them, the ages of
each kind known, and those that leave a kind for a task at a time are the ones
that came to it ``I`` before and have not failed since: the state's equations
have one delay. They are solved as those of a unit replaced at an age are
(``by_age``), for all the parts of ``I`` side by side, by a matrix
exponential. A long-run value is the mean of a unit's life, its kinds summed
one by one."""

import itertools
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import surpyval as surv
from scipy.linalg import block_diag, expm

from repyability import PerfectReliability, RepairableRBD
from repyability.tests.accuracy.by_age import (
    changing,
    compared,
    equations,
    lasted,
    moved,
)
from repyability.tests.accuracy.lives import few_digits
from repyability.tests.accuracy.repairable import SHAPES, a_life, a_time
from repyability.tests.accuracy.standard import Answer, drawn, problem
from repyability.tests.accuracy.systems import Stages, System

HOW = "the state's delay equations, solved by a matrix exponential (restored)"
SAID = "RepairableRBD."

#: What is counted along with a unit's state, after its stages.
COUNTS = ("failures", "preventive", "replaced", "downtime", "planned downtime")


@dataclass(frozen=True)
class Restored:
    """A unit of a ``life`` and a ``repair``, each failure of which renews it,
    with a task of a ``time`` (None: at once) each ``every`` hours that it has
    worked, which leaves it by a ``rule`` (Kijima's, or ``"to_age"``) with the
    factor (or at the age) ``q``; and at each ``nth``, new."""

    life: Stages
    repair: Stages
    every: float
    time: Optional[Stages]
    rule: str
    q: float
    nth: Optional[int] = None

    #: It is new at the start.
    state = None

    @property
    def part(self) -> float:
        return self.every

    def ages(self):
        """The virtual age after no task, one, two, ... since it was new."""
        age = 0.0
        for n in itertools.count(1):
            yield age
            if self.nth and n % self.nth == 0:
                age = 0.0
            elif self.rule == "kijima1":
                age += self.q * self.every
            elif self.rule == "kijima2":
                age = self.q * (age + self.every)
            else:
                age = self.q

    def spec(self, **prices) -> dict:
        """The component, as RePyability is given it."""
        task: dict = {"policy": "age", "interval": self.every}
        if self.time is not None:
            task["duration"] = self.time.model()
        if self.rule == "to_age":
            task["restore_to"] = self.q
        else:
            task["restoration"] = {"model": self.rule, "q": self.q}
        if self.nth:
            task["replace_every"] = self.nth
        for key in ("cost", "replacement_cost"):
            if key in prices:
                task[key] = prices.pop(key)
        return {
            "reliability": self.life.model(),
            "repairability": self.repair.model(),
            "preventive": task,
            **prices,
        }

    # Over time.

    def solved(self, length: float):
        """The stacked equations' matrix, for all the parts of ``every`` in
        ``length``, and what the state is in each part at its start."""
        blocks = int(np.ceil(length / self.every - 1e-9))
        kinds = self.nth or (2 if self.rule == "to_age" else blocks)
        flows, _, fails = equations(self.life)
        repairs, broken, mended = equations(self.repair)
        tasks, begun, done = equations(self.time)
        k, m, n = fails.size, mended.size, done.size
        up, busy = k * kinds, k * kinds + m + n * kinds
        size = busy + len(COUNTS)
        failures, preventive, replaced, downtime, planned = range(busy, size)
        own = np.zeros((size, size))
        own[:busy, :busy] = block_diag(
            *[flows] * kinds, repairs, *([tasks] * kinds if n else [])
        )
        broke = np.zeros(size)
        broke[up : up + m], broke[failures] = broken, 1.0
        own[:, :up] += np.outer(broke, np.tile(fails, kinds))
        own[downtime, up:busy] = 1.0
        own[planned, up + m : busy] = 1.0
        # What one put in as each kind adds to the state, and does ``every``
        # hours later; which kind it is then, if its tasks are at once; and how
        # many a unit of time are put in as each, from the state.
        enters, leaves = np.zeros((2, size, kinds))
        then, starts = np.zeros((kinds, kinds)), np.zeros((kinds, size))
        dead = self.life.at_once
        starts[0, up : up + m] = (1 - dead) * mended
        own[:, up : up + m] += dead * np.outer(broke, mended)
        lives = expm(flows * self.every)
        for kind, age in zip(range(kinds), self.ages()):
            follows = kind + 1
            if follows == kinds:
                follows = 0 if self.nth else kinds - 1
            stages = lasted(self.life, age)
            left = lives @ stages
            own_stages = slice(k * kind, k * (kind + 1))
            enters[own_stages, kind] = stages
            leaves[own_stages, kind] = -left
            leaves[preventive, kind] = left.sum()
            if self.nth and follows == 0:
                leaves[replaced, kind] = left.sum()
            if n:
                at = up + m + n * kind
                leaves[at : at + n, kind] = left.sum() * begun
                starts[follows, at : at + n] += done
            else:
                then[follows, kind] = left.sum()
        A = np.zeros((blocks, size, blocks, size))
        jumps, now = np.zeros((blocks + 1, size)), np.eye(kinds)
        jumps[0] = dead * broke
        for j in range(blocks):
            A[j, :, j] = own
        for lag in range(blocks):
            for more, what in ((0, enters), (1, leaves)):
                for j in range(lag + more, blocks):
                    A[j, :, j - lag - more] += what @ now @ starts
                jumps[lag + more] += (1 - dead) * (what @ now)[:, 0]
            now = then @ now
        A = A.reshape(blocks * size, blocks * size)
        first, state = np.zeros((blocks, size)), np.zeros(size)
        step = expm(A * self.every)
        for j in range(blocks):
            first[j] = state + jumps[j]
            state = (
                step[j * size : (j + 1) * size, : (j + 1) * size]
                @ first[: j + 1].ravel()
            )
        return A, first, slice(up, busy)

    def _parts(self, times):
        """The part that each time falls in, and how far into it."""
        times = np.asarray(times, dtype=float)
        parts = (times / self.every * (1 + 1e-14)).astype(int)
        return parts, times - parts * self.every

    def values(self, times):
        """The chance of being down at each time, and the ``COUNTS`` by then
        (a dictionary)."""
        A, first, down = self.solved(float(np.max(times)) * (1 + 1e-9) + 1e-9)
        out = []
        for j, gone in zip(*self._parts(times)):
            now = moved(A, first, j, gone)[0]
            if j and gone <= 1e-12 * j * self.every:
                # What happens as a part begins is not before it.
                before = moved(A, first, j - 1, self.every)[0]
                now[down.stop :] = before[down.stop :]
            out.append(now)
        table = np.array(out)
        counts = dict(zip(COUNTS, table[:, down.stop :].T))
        return table[:, down].sum(axis=1), counts

    def rates(self, times):
        """How many units come up, go down and fail in a unit of time at each
        of the ``times``: just after it."""
        A, first, down = self.solved(float(np.max(times)) * (1 + 1e-9) + 1e-9)
        change = np.array(
            [
                moved(A, first, j, gone)[1]
                for j, gone in zip(*self._parts(times))
            ]
        )
        fails, sent = change[:, down.stop], change[:, down.stop + 1]
        falls = fails + (self.time is not None) * sent
        return falls - change[:, down].sum(axis=1), falls, fails

    # In the long run.

    def life_of_one(self) -> dict:
        """What a unit put in new comes to, on average, until it fails or a
        task replaces it: the time it works (``"up"``), and the first three
        of ``COUNTS``."""
        flows, _, fails = equations(self.life)
        k, dead = len(flows), self.life.at_once
        lives = expm(flows * self.every)
        # Its integral from 0 to ``every``.
        both = np.zeros((2 * k, 2 * k))
        both[:k, :k], both[:k, k:] = flows, np.eye(k)
        lasting = expm(both * self.every)[:k, k:]
        up = tasks = replaced = 0.0
        come, before = 1.0 - dead, None
        for n, age in enumerate(self.ages(), 1):
            stages = lasted(self.life, age)
            works, kept = (lasting @ stages).sum(), (lives @ stages).sum()
            same = before is not None and abs(age - before) <= 1e-15 * age
            if same and not self.nth:
                # Every one after this is the same.
                gone = fails @ lasting @ stages
                up += come * works / gone
                tasks += come * kept / gone
                break
            before = age
            up += come * works
            come *= kept
            tasks += come
            if n == self.nth:
                replaced = come
                break
            if come < 1e-20:
                break
        return {
            "up": up,
            "failures": 1.0 - replaced,
            "preventive": tasks,
            "replaced": replaced,
        }

    def long_run(self) -> dict:
        """The share of the time that it is down and in a task, and the first
        three of ``COUNTS`` per hour."""
        one = self.life_of_one()
        planned = one["preventive"] * (self.time.mean if self.time else 0.0)
        down = one["failures"] * self.repair.mean + planned
        length = one.pop("up") + down
        rates = {what: count / length for what, count in one.items()}
        return rates | {"down": down / length, "planned": planned / length}


def a_unit(rng) -> Restored:
    """A unit of any life in the standard's range that stages make, restored
    by any rule."""
    mean = 1000 * np.exp(rng.uniform(-0.5, 0.5))
    every = few_digits(mean * 10 ** rng.uniform(-1.5, 0.5))
    rule = str(rng.choice(["kijima1", "kijima2", "to_age"]))
    q = float(rng.uniform(0.05, 1.0))
    if rule == "to_age":
        q *= every
    nth = int(rng.integers(2, 6)) if rng.random() < 0.4 else None
    life = a_life(rng, mean, 3)
    if nth or rule == "kijima1":
        # (One replaced by a task may not be dead on arrival; and one never
        # to fail and ever older is in service for good, which
        # ``to_the_last_failure`` has.)
        life = Stages(
            life.routes,
            0.0 if nth else life.at_once,
            life.never if nth else 0.0,
        )
    time = None
    if rng.random() < 0.7:
        time = a_time(rng, every * 10 ** rng.uniform(-3, -0.3), 2)
    repair = a_time(rng, mean * 10 ** rng.uniform(-4, 0), 2)
    return Restored(life, repair, every, time, rule, few_digits(q), nth)


def some_times(rng, unit: Restored, parts: int):
    """Times from soon after the start to so many ``parts`` of the time
    between two tasks, some just after one is due and some as it is."""
    most = parts * unit.every
    t = most * 10 ** rng.uniform(-3.7, 0, 5)
    due = unit.every * rng.integers(1, parts, 2)
    busy = unit.time.mean if unit.time else unit.repair.mean
    t = np.r_[t, due, due + busy * 10 ** rng.uniform(-2, 0.5, 2)]
    return np.unique(t[t <= most])


@drawn(HOW)
def restored_partly_by_age(rng):
    """One to three units, each restored only partly at an age of its own:
    their values from new, and the system's chance of being down."""
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {name: a_unit(rng) for name in names}
    first = units[names[0]]
    parts = 7 if len(names) == 1 else 5
    t = some_times(rng, first, parts)
    t = t[t <= min(parts * unit.every for unit in units.values())]
    yield from compared(units, edges, votes, t)
    yield from changing(first, np.r_[0.0, t])


@drawn(HOW + "; and a mean life of its kinds, summed")
def the_costs_of_partial_maintenance(rng):
    """What a unit restored only partly costs from new and in the long run,
    the task that replaces it at a price of its own; and what a system of such
    units is in the long run."""
    unit = a_unit(rng)
    prices = {
        "cost": 2.0,
        "repair_cost": 3.0,
        "replace_cost": 11.0,
        "downtime_cost": 0.5 / unit.repair.mean,
    }
    if unit.nth:
        prices["replacement_cost"] = float(rng.uniform(0.5, 9))

    def cost(counts, down):
        return (
            14.0 * counts["failures"]
            + 2.0 * (counts["preventive"] - counts["replaced"])
            + prices.get("replacement_cost", 0.0) * counts["replaced"]
            + prices["downtime_cost"] * down
        )

    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit.spec(**prices)})
    t = some_times(rng, unit, 6)
    _, counts = unit.values(t)
    for until, *each in zip(t, *(counts[what] for what in COUNTS)):
        now = dict(zip(COUNTS, each))
        yield Answer(
            SAID + "expected_cost",
            lambda until=until: rbd.expected_cost(until).mean,
            cost(now, now["downtime"]),
        )
    if unit.time is None:
        used = counts["failures"] + counts["replaced"]
        for until, right in zip(t[-3:], used[-3:]):
            yield Answer(
                SAID + "spares_demand mean",
                lambda until=until: rbd.spares_demand(until)["a"].mean,
                right,
            )
    ever = unit.long_run()
    yield Answer(
        SAID + "expected_cost_rate",
        rbd.expected_cost_rate,
        cost(ever, ever["down"]),
    )
    stops = ever["failures"] + (unit.time is not None) * ever["preventive"]
    for method, right in {
        "mean_unavailability": ever["down"],
        "system_failure_frequency": ever["failures"],
        "mean_up_time": (1 - ever["down"]) / stops,
        "mean_down_time": ever["down"] / stops,
    }.items():
        yield Answer(SAID + method, getattr(rbd, method), right)
    names, edges, votes = SHAPES[rng.choice(list(SHAPES))]
    units = {name: a_unit(rng) for name in names}
    nodes: dict = {name: each.spec() for name, each in units.items()}
    nodes |= {vote: PerfectReliability for vote in votes}
    system = System(dict.fromkeys(names), edges, votes)
    down = {name: each.long_run()["down"] for name, each in units.items()}
    q = math.fsum(
        math.prod(1 - down[n] if ok else down[n] for n, ok in zip(names, up))
        for up in itertools.product([True, False], repeat=len(names))
        if not system.works({n for n, ok in zip(names, up) if ok})
    )
    yield Answer(
        SAID + "mean_unavailability",
        RepairableRBD(edges, nodes, k=votes).mean_unavailability,
        q,
    )


@problem("closed form: a uniform life, by hand")
def two_steps_by_hand():
    """A unit that fails evenly over 100 hours, restored by half of its age
    (Kijima II) once it has worked 40, and replaced at the next: up for 32
    hours before the first, which it comes to with the chance 0.6, and 30 more
    before the second, with the chance a half. Repairs take 10 hours and a
    task 1."""
    fixed = surv.ExactEventTime.from_params
    task = {
        "interval": 40.0,
        "duration": fixed([1.0]),
        "cost": 2.0,
        "restoration": {"model": "kijima2", "q": 0.5},
        "replace_every": 2,
        "replacement_cost": 7.0,
    }
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Uniform.from_params([0.0, 100.0]),
                "repairability": fixed([10.0]),
                "preventive": task,
                "repair_cost": 5.0,
            }
        },
    )
    up, failures, tasks, replaced = 50.0, 0.7, 0.9, 0.3
    length = up + 10 * failures + tasks
    yield Answer(
        SAID + "mean_availability", rbd.mean_availability, up / length
    )
    yield Answer(
        SAID + "mean_unavailability",
        rbd.mean_unavailability,
        (10 * failures + tasks) / length,
    )
    yield Answer(
        SAID + "system_failure_frequency",
        rbd.system_failure_frequency,
        failures / length,
    )
    yield Answer(
        SAID + "expected_cost_rate",
        rbd.expected_cost_rate,
        (5 * failures + 2 * (tasks - replaced) + 7 * replaced) / length,
    )
    # By 49 hours: the first unit has failed (evenly in its first 40 hours of
    # work, and then at 1 in 80 of those that came to the task, from 41 on); so
    # has one put in 10 hours after it, and one after that. (With ``x`` hours
    # left once the repairs are over, ``n`` units in a row have all failed with
    # the chance ``(x / 100) ** n / n!``.)
    row = [(0.49 - 0.1 * (n - 1)) ** n / math.factorial(n) for n in (2, 3, 4)]
    fails = 0.4 + 0.6 * 8 / 80 + math.fsum(row)
    events = rbd.expected_events(49.0)
    yield Answer(
        SAID + "expected_events node_failures",
        events.node_failures["a"],
        fails,
    )
    yield Answer(
        SAID + "expected_events node_preventive",
        events.node_preventive["a"],
        0.6,
    )
    # Those down then failed in the last 10 hours; the one in at 0 and still
    # up, not in the hour of its task.
    row = [(0.39 - 0.1 * (n - 1)) ** n / math.factorial(n) for n in (2, 3)]
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability([49.0]),
        [fails - 0.39 - math.fsum(row)],
    )
    # In its task: at 40.5 hours, all of those that came to it.
    row = [(0.405 - 0.1 * (n - 1)) ** n / math.factorial(n) for n in (2, 3, 4)]
    late = [(0.305 - 0.1 * (n - 1)) ** n / math.factorial(n) for n in (2, 3)]
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability([40.5]),
        [0.6 + 0.4 - 0.305 + math.fsum(row) - math.fsum(late)],
    )


@problem("closed form: Kijima's first rule with nothing restored")
def tasks_that_restore_nothing():
    """A task that takes nothing off its age, in no time, does nothing; and
    each third that replaces the unit is a replacement at three times the
    age. The chance that a new unit has failed by a time, before any second
    can have: the Weibull life's own, with a repair that takes 300 hours."""
    life = surv.Weibull.from_params([1000.0, 2.5])
    fixed = surv.ExactEventTime.from_params
    edges = [("s", "a"), ("a", "t")]
    t = np.array([1.0, 90.0, 210.0, 260.0, 299.0])
    right = -np.expm1(-((t / 1000.0) ** 2.5))
    for nth in (None, 5):
        task = {
            "interval": 60.0,
            "restoration": {"model": "kijima1", "q": 1.0},
        }
        if nth:
            task["replace_every"] = nth
        rbd = RepairableRBD(
            edges,
            {
                "a": {
                    "reliability": life,
                    "repairability": fixed([300.0]),
                    "preventive": task,
                }
            },
        )
        yield Answer(
            SAID + "point_unavailability",
            lambda rbd=rbd: rbd.point_unavailability(t),
            right,
        )
        yield Answer(
            SAID + "expected_failures",
            lambda rbd=rbd: rbd.expected_failures(t),
            right,
        )
    # For ever, unless replaced: up for its mean life, then in a repair.
    mean = 1000.0 * math.gamma(1 + 1 / 2.5)
    del task["replace_every"]
    never = RepairableRBD(
        edges,
        {
            "a": {
                "reliability": life,
                "repairability": fixed([300.0]),
                "preventive": task,
            }
        },
    )
    yield Answer(
        SAID + "mean_availability",
        never.mean_availability,
        mean / (mean + 300),
    )
    # And one of a constant failure rate is as good as new after any task.
    rbd = RepairableRBD(
        edges,
        {
            "a": {
                "reliability": surv.Exponential.from_params([1e-3]),
                "repairability": surv.Exponential.from_params([0.1]),
                "preventive": {
                    "interval": 200.0,
                    "restoration": {"model": "kijima2", "q": 0.4},
                },
            }
        },
    )
    later = np.array([0.1, 5.0, 199.0, 200.0, 201.0, 1000.0, 30000.0])
    yield Answer(
        SAID + "point_unavailability",
        lambda: rbd.point_unavailability(later),
        1e-3 / 0.101 * -np.expm1(-0.101 * later),
    )


@problem("closed form: a unit that may never fail, older after each task")
def to_the_last_failure():
    """A unit of which a third never fail, restored by Kijima's first rule:
    the older it is known to be, the surer to be one of those, so in the end
    one is in for good, and off line for its tasks alone."""
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": surv.Weibull.from_params(
                    [100.0, 2.0], lfp_p=2 / 3
                ),
                "repairability": surv.Exponential.from_params([0.1]),
                "preventive": {
                    "interval": 60.0,
                    "duration": surv.Exponential.from_params([0.5]),
                    "restoration": {"model": "kijima1", "q": 0.5},
                },
            }
        },
    )
    yield Answer(SAID + "mean_availability", rbd.mean_availability, 60 / 62)
    yield Answer(SAID + "mean_unavailability", rbd.mean_unavailability, 2 / 62)
