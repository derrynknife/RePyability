"""A mission programme's simulation (``_programme_play``) against a plain
one: random programmes walked one at a time, instant by instant, by the
rules as the guide gives them, on the same draws. Every mission flown and
completed, every part used and every hour on the ground must be the same in
each programme, not only on average.

The walk shares with the package the uniform numbers drawn and nothing
else: it has its own mission, shelf, crews and calendar, written out here.
Its times are multiples of an eighth, so that events at one instant are at
one floating-point number.
"""

import heapq
import math
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BlockSetting,
    MissionPhase,
    MissionProgramme,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PhasedMission,
    ProgrammeTask,
)
from repyability.rbd import _programme_play as play
from repyability.rbd._streams import (
    DURATION,
    FAILURE,
    REPAIR,
    SWITCH,
    entropy_of,
)

HORIZON = [64.0, 160.0, 240.0]


class Draws:
    """The uniform numbers of programme ``i``, asked for one by one."""

    def __init__(self, entropy, i):
        self.entropy, self.i, self.streams = entropy, i, {}

    def __call__(self, name, kind, k):
        key = name, kind
        if key not in self.streams:
            self.streams[key] = play.Stream(self.entropy, name, kind, 0)
        at = np.array([k]), np.array([self.i])
        return float(self.streams[key].at(*at)[0])


class Unit:
    """A component's unit: its ``age``, and the age it is to fail at on the
    ``life`` it is on, ``end``; whether anything has ``run`` it yet; the
    missions it has flown; and whether it has failed unseen."""

    def __init__(self, number, life, end):
        self.number, self.life, self.end = number, life, end
        self.age, self.missions = 0.0, 0.0
        self.run = self.lost = False

    @property
    def dead(self):
        """Whether one who looks at it finds that it has failed: unseen, or
        dead on arrival, with nothing having run it yet."""
        return self.lost or (self.end == 0.0 and not self.run)

    def works(self, age):
        """The chance that its life lasts past ``age``."""
        return float(np.ravel(self.life.sf(age))[0])

    def used(self):
        """The hazard it has used: none before anything has run it."""
        return -math.log(self.works(self.age)) if self.run else 0.0

    def left(self, u):
        """The hazard it has yet to use. Those dead on arrival fail at one
        age, and so do those that never fail: ``u`` says which of them this
        one is, each as likely."""
        if self.end == 0.0:
            works = 1.0 - u * (1.0 - self.works(0.0))
        elif self.end == math.inf:
            works = self.works(1e300) * (1.0 - u)
        else:
            works = self.works(self.end)
        return -math.log(works) - self.used()

    def will_use(self, hazard):
        """Set when it fails: once it has used ``hazard`` more."""
        works = math.exp(-self.used() - hazard)
        self.end = float(np.ravel(self.life.isf(np.array([works])))[0])

    def onto(self, life, u):
        """Go on to a phase's own ``life``, as old, and with the hazard left
        that it had."""
        if life is not self.life:
            left = self.left(u)
            self.life = life
            self.will_use(left)

    def spared(self, adds, u):
        """Run for ``adds`` more, guaranteed: the hazard left is as it was,
        that of a unit dead on arrival too if it is the first to run it."""
        left = self.left(u)
        self.age += adds
        self.run = True
        self.will_use(left)


class Job:
    """Work on a member: it can start once its spare is in (``spare``) and
    the check that led to it, if any, is over."""

    def __init__(self, member, slot, called, spare, takes, check=None):
        self.member, self.slot, self.called = member, slot, called
        self.spare, self.takes, self.check = spare, takes, check
        self.over = math.inf

    @property
    def can_start(self):
        after = -math.inf if self.check is None else self.check.over
        return max(self.spare, after)


class Shelf:
    def __init__(self, stock, lead_time):
        self.lead_time, self.coming = lead_time, [0.0] * stock

    def ask(self, t):
        """The spare asked for at ``t`` is the first of those on the shelf
        or on order, its own order among them."""
        heapq.heappush(self.coming, t + self.lead_time)
        return max(t, heapq.heappop(self.coming))


class Walk:
    """One programme, walked."""

    def __init__(self, programme, structure, draws):
        self.p, self.structure, self.u = programme, structure, draws
        self.nodes = list(programme.components)
        self.length = programme.mission.duration
        self.fleet = list(programme.fleet)
        self.jobs = []
        self.busy = []  # When each crew at work is free.
        self.shelves = {
            part: Shelf(programme.stock[part], time)
            for part, time in programme.lead_time.items()
        }
        self.units = {}
        self.tasks_done = {}
        self.since = {}
        self.owed = {m: set() for m in self.fleet}
        self.away = dict.fromkeys(self.fleet, False)
        self.turned = dict.fromkeys(self.fleet, 0.0)
        self.stays = {m: [] for m in self.fleet}  # Not ready: from, to.
        self.waits = {m: [] for m in self.fleet}  # For a spare: from, to.
        self.short = {part: [] for part in programme.parts.values()}
        self.count = {}

    def tally(self, what, t, by=1):
        period = sum(end <= t for end in HORIZON)
        key = what, period
        self.count[key] = self.count.get(key, 0) + by

    # -- units --------------------------------------------------------------

    def life(self, node):
        """The life a unit is on as a mission starts."""
        return self.structure.phases[0].uses[node].life

    def chance(self, node):
        """The probability a component fails with in each mission, or
        None."""
        life = self.life(node)
        if is_chance(life):
            return float(np.ravel(life.ff(1.0))[0])
        return None

    def new(self, m, node, number):
        life = self.life(node)
        if is_chance(life):
            return Unit(number, life, math.inf)
        u = self.u((m, node), FAILURE, number)
        return Unit(number, life, float(np.ravel(life.qf(np.array([u])))[0]))

    def time(self, value, name, kind, k):
        if isinstance(value, float):
            return value
        return float(np.ravel(value.qf(np.array([self.u(name, kind, k)])))[0])

    # -- the ground ---------------------------------------------------------

    def free_of(self, m, slot, t):
        """Whether member ``m`` has no job ``slot`` that is not over before
        ``t``."""
        return not any(
            j.member == m and j.slot == slot and j.over >= t for j in self.jobs
        )

    def work(self, m, t, counted, found, due):
        """Member ``m`` on the ground at ``t``: the components ``found``
        failed and the tasks ``due``, by name, the parts used counted at
        ``counted``."""
        by_check = {}
        for task in self.p.tasks:
            slot = "task", task.name
            if task.name not in due or task.replaces:
                continue
            if not self.free_of(m, slot, t):
                continue
            k = self.tasks_done.get((m, task.name), 0)
            self.tasks_done[m, task.name] = k + 1
            self.since[m, task.name] = 0.0
            takes = self.time(task.duration, (m, task.name), DURATION, k)
            job = Job(m, slot, t, t, takes)
            self.jobs.append(job)
            for node in task.checks:
                if not self.free_of(m, ("unit", node), t):
                    continue
                if self.units[m, node].dead and node not in found:
                    found = found | {node}
                    by_check[node] = job
                self.units[m, node].run = True
        for node in self.nodes:
            unit = self.units[m, node]
            task = self.replacing(m, node, unit, found, due, t)
            if node not in found and task is None:
                continue
            part = self.p.parts[node]
            spare = self.shelves[part].ask(t) if part in self.shelves else t
            if task is None:
                time = self.p.repair_time[node]
                takes = self.time(time, (m, node), REPAIR, unit.number)
                self.tally(("failures", part), counted)
            else:
                k = self.tasks_done.get((m, task.name), 0)
                self.tasks_done[m, task.name] = k + 1
                name = m, (task.name, node)
                takes = self.time(task.duration, name, DURATION, k)
                self.tally(("planned", part), counted)
            if spare > t:
                self.tally(("short", part), counted)
            self.waits[m].append((t, spare))
            self.short[part].append((t, spare))
            check = by_check.get(node)
            self.jobs.append(Job(m, ("unit", node), t, spare, takes, check))
            self.units[m, node] = self.new(m, node, unit.number + 1)

    def replacing(self, m, node, unit, found, due, t):
        """The task that replaces the unit now, if one does."""
        if node in found:
            return None
        for task in self.p.tasks:
            if node not in task.replaces:
                continue
            if task.basis == "calendar":
                here = self.free_of(m, ("unit", node), t)
                if task.name in due and here:
                    return task
                continue
            mission = 1.0 if task.basis == "missions" else self.length
            if (unit.missions + 1.0) * mission > task.interval:
                return task
        return None

    def due_on_landing(self, m):
        due, self.owed[m] = self.owed[m], set()
        for task in self.p.tasks:
            if task.basis == "calendar" or task.replaces:
                continue
            mission = 1.0 if task.basis == "missions" else self.length
            if self.since[m, task.name] + mission > task.interval:
                due.add(task.name)
        return due

    def crews(self, t):
        """Start the jobs that can at ``t``: the first to be able to, then
        in the fleet's order, a member's units before its tasks."""

        def rank(job):
            kind, name = job.slot
            tasks = [task.name for task in self.p.tasks]
            place = (
                self.nodes.index(name)
                if kind == "unit"
                else len(self.nodes) + tasks.index(name)
            )
            return job.can_start, self.fleet.index(job.member), place

        self.busy = [free for free in self.busy if free > t]
        most = self.p.repair_crews or math.inf
        while True:
            can = [
                job
                for job in self.jobs
                if job.over == math.inf
                and job.can_start <= t
                and (job.takes == 0.0 or len(self.busy) < most)
            ]
            if not can:
                return
            job = min(can, key=rank)
            job.over = t + job.takes
            if job.takes > 0.0:
                self.busy.append(job.over)

    def ready(self, m, t):
        return (
            not self.away[m]
            and self.turned[m] <= t
            and all(j.over <= t for j in self.jobs if j.member == m)
        )

    # -- the day ------------------------------------------------------------

    def go(self):
        p, end = self.p, HORIZON[-1]
        for m in self.fleet:
            for node, state in p.fleet[m].items():
                unit = self.new(m, node, 0)
                if state.age > 0.0:
                    unit.age, unit.run = state.age, True
                    unit.missions = state.age / self.structure.adds(node)
                    if self.chance(node) is None:
                        u = self.u((m, node), FAILURE, 0)
                        left = (1.0 - u) * self.life(node).sf(state.age)
                        unit.end = max(
                            float(np.ravel(self.life(node).isf(left))[0]),
                            state.age,
                        )
                self.units[m, node] = unit
            for task in p.tasks:
                if task.basis != "calendar":
                    self.since[m, task.name] = task.since_of(m)
        due, periods = [], math.ceil(end / p.per) if p.per else 1
        for k in range(periods):
            due += [t + k * (p.per or 0.0) for t in p.demand]
        due = [t for t in due if t < end]
        visits = {}
        for task in p.tasks:
            if task.basis == "calendar":
                for m in self.fleet:
                    t = max(task.interval - task.since_of(m), 0.0)
                    while t < end:
                        visits.setdefault((t, m), set()).add(task.name)
                        t += task.interval
        for m in self.fleet:
            failed = {n for n, s in p.fleet[m].items() if not s.alive}
            due_now = self.due_on_landing(m) | visits.pop((0.0, m), set())
            self.work(m, 0.0, 0.0, failed, due_now)
        # Every instant at which something can happen, in turn.
        instants = sorted(set(due) | {t for t, _ in visits} | {0.0})
        heapq.heapify(instants)
        flying, turn, last = [], 0, None
        while instants:
            t = heapq.heappop(instants)
            if t == last:
                continue
            last = t
            for m in self.fleet:
                self.visit(m, t, visits.get((t, m), set()))
            for flight in [f for f in flying if f[0] == t]:
                flying.remove(flight)
                self.land(t, *flight[1:])
            self.crews(t)
            for n in [n for n, at in enumerate(due) if at == t]:
                order = self.fleet[turn:] + self.fleet[:turn]
                can = [m for m in order if self.ready(m, t)]
                if can:
                    turn = (self.fleet.index(can[0]) + 1) % len(self.fleet)
                    flight = self.fly(can[0], n)
                    flying.append((t + self.length, can[0], t, *flight))
                    heapq.heappush(instants, t + self.length)
                    self.away[can[0]] = True
                    self.tally("flown", t)
                    self.tally("completed", t, int(not flight[0]))
            for job in self.jobs:
                for time in (job.can_start, job.over):
                    if t < time < math.inf:
                        heapq.heappush(instants, time)
        return self

    def visit(self, m, t, tasks):
        if not tasks:
            return
        if self.away[m]:
            self.owed[m] |= tasks
        else:
            self.work(m, t, t, set(), tasks)

    def land(self, t, m, left, aborted, called):
        """Member ``m`` back at ``t`` from the mission it left on at
        ``left``: the units that were ``called`` on and have failed show it,
        but for the hidden ones, and every unit is looked at if it
        ``aborted``."""
        self.away[m] = False
        self.turned[m] = t + self.p.turnaround
        self.stays[m].append((t, self.turned[m]))
        found = set()
        for node in self.nodes:
            unit = self.units[m, node]
            failed = unit.lost or node in called or (aborted and unit.dead)
            shows = aborted or (node in called and node not in self.p.hidden)
            unit.lost = failed and not shows
            unit.run |= aborted
            if failed and shows:
                found.add(node)
        self.work(m, t, left, found, self.due_on_landing(m))

    def fly(self, m, n):
        """Mission ``n`` with member ``m``: whether it fails, and the
        components run, or called on, whose units have failed."""
        units = {}
        for node in self.nodes:
            unit = units[node] = self.units[m, node]
            unit.missions += 1.0
            if self.chance(node) is not None:
                fails = self.u((node,), FAILURE, n) < self.chance(node)
                unit.age, unit.end = 0.0, 0.0 if fails else math.inf
                unit.run = False  # Each mission is as its first.
        for task in self.p.tasks:
            if task.basis != "calendar" and not task.replaces:
                mission = 1.0 if task.basis == "missions" else self.length
                self.since[m, task.name] += mission
        flown = self.structure.fly(units, lambda *of: self.u(of, SWITCH, n))
        for node, unit in units.items():
            if self.chance(node) is not None:
                unit.end = math.inf  # It has a chance to in missions alone.
        return flown

    # -- what is compared ---------------------------------------------------

    def hours(self, kept):
        """The hours in each period in the intervals ``kept``, one taken
        with another."""
        out = np.zeros(len(HORIZON))
        for spans in kept.values():
            points = sorted({x for s in spans for x in s} | {0.0, *HORIZON})
            for low, high in zip(points, points[1:]):
                if high <= HORIZON[-1] and any(
                    a <= low and high <= b for a, b in spans
                ):
                    out[sum(end <= low for end in HORIZON)] += high - low
        return out

    def result(self, names):
        stays = {m: list(spans) for m, spans in self.stays.items()}
        for job in self.jobs:
            stays[job.member].append((job.called, job.over))
        out = {
            name: np.array(
                [self.count.get((name, j), 0) for j in range(len(HORIZON))]
            )
            for name in names
        }
        out["unfit"], out["waiting"] = self.hours(stays), self.hours(
            self.waits
        )
        for part, spans in self.short.items():
            # Each unit's wait counts, whichever others there are.
            each = [self.hours({part: [span]}) for span in spans]
            out["backorders", part] = np.sum(each, axis=0)
            if not each:
                out["backorders", part] = np.zeros(len(HORIZON))
        return out


class Use(NamedTuple):
    """How a phase uses a component: the ``life`` it is on, the hours (or
    demands) of it that an hour of the phase takes, and whether it is
    guaranteed."""

    life: Any
    pace: float
    sure: bool


class Phase(NamedTuple):
    """A phase written out: its length, how it ``uses`` each component, and
    whether it ``works`` with those that are up. In one with a ``spare``,
    ``b`` stands by for ``a``, every other being needed: how fast it ages
    idle, and its chance of starting."""

    hours: float
    uses: Dict[str, Use]
    works: Callable[[set], bool]
    spare: Optional[Tuple[float, float]] = None


class Written:
    """A mission of the ``phases``, played by the guide's rules."""

    def __init__(self, phases):
        self.phases = phases
        #: The components that some phase has on standby.
        self.standby = ("b",) if any(p.spare for p in phases) else ()

    def adds(self, node):
        """What a mission adds to a unit's age."""
        return sum(p.hours * p.uses[node].pace for p in self.phases)

    def fly(self, units, u):
        """Whether the mission fails, and the components run, or called on,
        whose units have failed. A mission that fails goes on to its end,
        but calls on nothing more."""
        failed = {}  # When, from the mission's start.
        start, aborted = 0.0, False
        for j, phase in enumerate(self.phases):
            stop = start + phase.hours
            for node, unit in units.items():
                if j and not unit.lost and node not in failed:
                    use = phase.uses[node]
                    unit.onto(use.life, u("carried", j, node))
            for node, unit in units.items():
                if phase.spare and node == "b":
                    continue
                at = self.runs(j, node, unit, start, u)
                if at <= stop and node not in failed:
                    failed[node] = at
            if phase.spare:
                aborted |= self.stands_by(j, units, failed, start, aborted, u)
            else:
                aborted |= not phase.works(units.keys() - failed.keys())
            start = stop
        for node, unit in units.items():
            if not unit.lost and node not in failed:
                unit.onto(
                    self.phases[0].uses[node].life, u("carried", 0, node)
                )
        return aborted, set(failed)

    def runs(self, j, node, unit, start, u):
        """Run a unit through phase ``j``, which starts at ``start``: when
        it fails."""
        phase = self.phases[j]
        life, pace, sure = phase.uses[node]
        if unit.lost:
            return start
        if not pace:
            return math.inf  # The phase does not use it.
        adds = pace * phase.hours
        if not sure:
            left = unit.end - unit.age
            unit.age, unit.run = unit.age + adds, True
            return start + left / pace if left <= adds else math.inf
        if is_chance(life):
            # Its one chance of failing is taken as it is first run.
            if not unit.run:
                unit.end = math.inf
            unit.run = True
        else:
            unit.spared(adds, u("spared", j, node))
        return math.inf

    def stands_by(self, j, units, failed, start, aborted, u):
        """Phase ``j``, in which ``b`` stands by for ``a``: whether the
        mission fails in it, one that had failed (``aborted``) calling on
        nothing."""
        phase, unit = self.phases[j], units["b"]
        (dormancy, starts), pace = phase.spare, phase.uses["b"].pace
        hours, runs = phase.hours, None
        others = {n: failed.get(n, math.inf) for n in units if n != "b"}
        stops = max(min(others.values()), start)
        fails = False
        if stops <= start + hours and not aborted:
            # It stops working, and the spare is called on.
            idle = pace * dormancy * (stops - start)
            alive = not unit.lost and "b" not in failed
            if pace:  # Else the phase does not use it, and it cannot fail.
                alive = alive and unit.age + idle < unit.end
            if not (alive and (starts == 1.0 or u(j, "b") < starts)):
                failed.setdefault("b", stops)
                fails = True
            else:
                del others["a"]
                next_one = min(others.values(), default=math.inf)
                fails = next_one <= stops
                if not fails:
                    runs = start + hours - stops
                    left = unit.end - unit.age - idle
                    if pace and left <= pace * runs:
                        failed["b"] = stops + left / pace
                    fails = "b" in failed or next_one <= start + hours
        idles = hours - (runs or 0.0)
        unit.age += pace * (dormancy * idles + (runs or 0.0))
        ages = pace > 0.0 and (runs is not None or dormancy > 0.0)
        unit.run |= ages
        if runs is None and "b" not in failed and ages:
            unit.lost |= unit.end <= unit.age
        return fails


def is_chance(life):
    """Whether a component's model is a probability of failing."""
    return life.dist.name == "FixedEventProbability"


def a_life(rng, often):
    """A life of about ``often`` hours, dead on arrival, never failing or
    safe at first now and then."""
    mean = often * 2.0 ** rng.uniform(-1.5, 1.5)
    extra = {}
    if rng.random() < 0.3:
        extra["f0"] = float(rng.choice([0.05, 0.3]))
    if rng.random() < 0.3:
        extra["lfp_p"] = float(rng.choice([0.6, 0.9]))
    kind = rng.integers(4)
    if kind == 0:
        return surv.Weibull.from_params([mean, rng.uniform(0.7, 3.0)], **extra)
    if kind == 1:
        return surv.LogNormal.from_params([math.log(mean), 0.6], **extra)
    if kind == 2:
        return surv.Weibull.from_params([mean, 2.0], gamma=mean / 4.0)
    return surv.Exponential.from_params([1.0 / mean], **extra)


def an_eighth(rng, most):
    return float(rng.integers(0, int(most * 8) + 1)) / 8.0


def a_time(rng, most):
    """A job's time: none, a number of eighths of an hour, or a model."""
    kind = rng.integers(4)
    if kind == 0:
        return 0.0
    if kind == 1:
        return surv.LogNormal.from_params([math.log(most / 3.0), 0.5])
    return an_eighth(rng, most)


def a_mission(rng):
    """A mission, and the same written out here: ``a`` or ``b``, which may
    stand by for it, and then every other, or a vote of them all."""
    nodes = ["a", "b", "c", "d"][: int(rng.integers(1, 5))]
    length = float(rng.choice([1.0, 2.5, 4.0]))
    count = int(rng.integers(1, 4))
    each = length / count if count < 3 else length / 4.0
    lengths = [each] * (count - 1) + [length - each * (count - 1)]
    spares = [None] * count
    if len(nodes) > 1 and rng.random() < 0.5:
        for j in range(count):
            if rng.random() < 0.7:
                spares[j] = (
                    float(rng.choice([0.0, 0.0, 0.25, 1.0])),
                    float(rng.choice([1.0, 0.8])),
                )
    lives, blocks, demands = {}, [{} for _ in lengths], [{} for _ in lengths]
    uses = [{} for _ in lengths]
    for node in nodes:
        # By the hour, or by its demands: some phases may make none.
        calls = [None] * count
        if rng.random() < 0.25:
            calls = [int(rng.integers(0, 4)) for _ in lengths]
            calls[int(rng.integers(count))] += 1
        own = life = a_life(rng, 60.0)
        chance = rng.random() < 0.2
        if chance:
            own = surv.FixedEventProbability.from_params(0.04)
            # Called on n times, it fails with the chance 1 - 0.96 ** n.
            life = surv.Exponential.from_params([-math.log(0.96)])
            life = own if calls[0] is None else life
        lives[node] = own
        for j, hours in enumerate(lengths):
            given, now = {}, life
            if not chance and rng.random() < 0.3:
                now = given["model"] = a_life(rng, 60.0)
            sure = rng.random() < 0.25
            if spares[j] and node == "b":
                sure = False
                given.update(
                    state="standby",
                    dormancy_factor=spares[j][0],
                    start_probability=spares[j][1],
                )
            elif sure:
                given["state"] = "guaranteed"
            if given:
                blocks[j][node] = BlockSetting(**given)
            pace = 1.0
            if calls[j] is not None:
                demands[j][node], pace = calls[j], calls[j] / hours
            uses[j][node] = Use(now, pace, sure)
        if not (node == "b" and any(spares)):
            # A new unit is on the life that it first runs on.
            first = next(j for j in range(count) if uses[j][node].pace)
            for j in range(first):
                uses[j][node] = uses[first][node]._replace(pace=0.0)
    vote = not any(spares) and rng.random() < 0.6
    chain = ["join", *([] if vote else nodes[2:]), "t"]
    first = nodes if vote else nodes[:2]
    edges = [("s", n) for n in first] + [(n, "join") for n in first]
    diagram = NonRepairableRBD(
        edges + list(zip(chain, chain[1:])),
        {**lives, "join": PerfectReliability},
        k={"join": 1},
    )
    phases, written = [], []
    for j, hours in enumerate(lengths):
        k = 1 if spares[j] else int(rng.integers(1, len(first) + 1))

        def works(up, k=k):
            return len(up & set(first)) >= k and up >= set(nodes) - set(first)

        name = f"phase {j}"
        phases.append(
            MissionPhase(
                name, hours, blocks[j], k={"join": k}, demands=demands[j]
            )
        )
        written.append(Phase(hours, uses[j], works, spares[j]))
    return PhasedMission.from_diagram(diagram, phases), Written(written)


def a_programme(rng):
    """A random programme, and its mission written out here."""
    mission, structure = a_mission(rng)
    nodes, length = list(mission.components), mission.duration
    members = [f"m{j}" for j in range(int(rng.integers(1, 4)))]
    fleet = {m: {} for m in members}
    for m in members:
        for node in nodes:
            if rng.random() < 0.25:
                age = float(rng.integers(1, 30)) * structure.adds(node)
                alive = rng.random() < 0.7
                life = structure.phases[0].uses[node].life
                if is_chance(life):
                    age, alive = 0.0, True
                if float(np.ravel(life.sf(age))[0]) > 1e-6:
                    fleet[m][node] = NodeState(age=age, alive=alive)
    hidden = [n for n in nodes if rng.random() < 0.35]
    checked = hidden + [n for n in structure.standby if n not in hidden]
    tasks = []
    for j in range(int(rng.integers(0, 4))):
        basis = str(rng.choice(["operating", "missions", "calendar"]))
        interval = {
            "operating": length * float(rng.integers(1, 12)) + 0.5,
            "missions": int(rng.integers(1, 9)),
            "calendar": 8.0 + an_eighth(rng, 60.0),
        }[basis]
        given = {"duration": a_time(rng, 6.0)}
        what = rng.integers(3)
        if what == 0:
            given["replaces"] = [n for n in nodes if rng.random() < 0.5]
        elif what == 1 and checked:
            given["checks"] = [n for n in checked if rng.random() < 0.8]
        if basis == "calendar" or not given.get("replaces"):
            given["since"] = {
                m: float(rng.integers(0, int(interval) + 2)) for m in members
            }
        tasks.append(ProgrammeTask(f"task {j}", interval, basis, **given))
    parts = {n: "shared" for n in nodes if rng.random() < 0.4}
    names = list(dict.fromkeys(parts.get(n, n) for n in nodes))
    lead_time = {
        part: float(rng.choice([0.0, 6.5, 48.0, math.inf]))
        for part in names
        if rng.random() < 0.7
    }
    if rng.random() < 0.7:
        demand, per = int(rng.choice([1, 2, 3, 4, 6])), 24.0
    else:
        per = float(rng.choice([24.0, 40.0]))
        demand = [an_eighth(rng, 23.0) for _ in range(rng.integers(1, 6))]
        demand += demand[: int(rng.integers(0, 3))]
    programme = MissionProgramme(
        mission,
        fleet,
        demand,
        per=per,
        turnaround=an_eighth(rng, 3.0),
        repair_time={n: a_time(rng, 20.0) for n in nodes},
        tasks=tasks,
        hidden=hidden,
        repair_crews=[None, 1, 2][int(rng.integers(3))],
        lead_time=lead_time,
        stock={p: int(rng.integers(0, 3)) for p in lead_time},
        parts=parts,
    )
    return programme, structure


@pytest.mark.parametrize("case", range(60))
def test_a_random_programme_plays_out_as_it_is_walked(case):
    rng = np.random.default_rng([1524, case])
    programme, structure = a_programme(rng)
    entropy = entropy_of(case)
    plan = programme._plan(np.array(HORIZON))
    tally = play.simulate(programme, plan, programme.stock, 6, entropy)
    for i in range(6):
        walked = Walk(programme, structure, Draws(entropy, i)).go()
        for name, expected in walked.result(tally).items():
            np.testing.assert_allclose(
                tally[name][i], expected, rtol=1e-9, atol=1e-9, err_msg=name
            )
