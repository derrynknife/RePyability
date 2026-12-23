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
    def __init__(self, number, age, end, missions):
        self.number, self.age, self.end = number, age, end
        self.missions, self.lost = missions, False

    @property
    def dead(self):
        return self.lost or self.end <= self.age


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
        """A component's life, in demands where it is called on by them."""
        model = self.p.components[node]
        if self.is_chance(model) and node in self.structure.adds:
            p = float(np.ravel(model.ff(1.0))[0])
            return surv.Exponential.from_params([-math.log(1.0 - p)])
        return model

    @staticmethod
    def is_chance(model):
        return model.dist.name == "FixedEventProbability"

    def chance(self, node):
        """The probability a component fails with in each mission, or
        None."""
        model = self.life(node)
        if self.is_chance(model):
            return float(np.ravel(model.ff(1.0))[0])
        return None

    def new(self, m, node, number):
        if self.chance(node) is not None:
            return Unit(number, 0.0, math.inf, 0.0)
        u = self.u((m, node), FAILURE, number)
        end = float(np.ravel(self.life(node).qf(np.array([u])))[0])
        return Unit(number, 0.0, end, 0.0)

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
                here = self.free_of(m, ("unit", node), t)
                if self.units[m, node].dead and here and node not in found:
                    found = found | {node}
                    by_check[node] = job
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
                    unit.age = state.age
                    adds = self.structure.adds.get(node, self.length)
                    unit.missions = state.age / adds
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
        ``left``: the units that were ``called`` on show their failures,
        but for the hidden ones, and every unit does if it ``aborted``."""
        self.away[m] = False
        self.turned[m] = t + self.p.turnaround
        self.stays[m].append((t, self.turned[m]))
        found = set()
        for node in self.nodes:
            unit = self.units[m, node]
            standby = node in self.structure.standby
            failed = unit.lost or (standby and unit.dead) or called[node]
            shows = aborted or (called[node] and node not in self.p.hidden)
            unit.lost = failed and not shows
            if failed and shows:
                found.add(node)
        self.work(m, t, left, found, self.due_on_landing(m))

    def fly(self, m, n):
        """Mission ``n`` with member ``m``: whether it fails, and by node,
        whether its unit was run or called on and has failed."""
        units = {}
        for node in self.nodes:
            unit = units[node] = self.units[m, node]
            unit.missions += 1.0
            if self.chance(node) is not None:
                fails = self.u((node,), FAILURE, n) < self.chance(node)
                unit.age, unit.end = 0.0, 0.0 if fails else math.inf
        for task in self.p.tasks:
            if task.basis != "calendar" and not task.replaces:
                mission = 1.0 if task.basis == "missions" else self.length
                self.since[m, task.name] += mission
        return self.structure.fly(
            units, lambda j, b: self.u((j, b), SWITCH, n)
        )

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


class Plain:
    """A mission whose blocks all run: each of its phases ends at a time,
    and works at it if the components working by then are ``enough``. An
    hour of a phase spends ``speeds`` hours of a component's life (1 where
    not given), and a mission adds ``adds`` to its age (its length)."""

    standby = ()

    def __init__(self, phases, speeds, adds):
        self.phases, self.speeds, self.adds = phases, speeds, adds

    def fly(self, units, _):
        fails, start = {}, 0.0
        for node, unit in units.items():
            left = 0.0 if unit.lost else unit.end - unit.age
            speeds = self.speeds.get(node, [1.0] * len(self.phases))
            fails[node], start = math.inf, 0.0
            for (end, _), speed in zip(self.phases, speeds):
                spent = speed * (end - start)
                if left <= spent and fails[node] == math.inf and speed:
                    fails[node] = start + left / speed
                left, start = left - spent, end
                unit.age += spent
        aborted = False
        for end, enough in self.phases:
            aborted |= not enough({n for n, x in fails.items() if x > end})
        return aborted, {n: x < math.inf for n, x in fails.items()}


class Pair:
    """A mission of one phase whose block ``b`` stands by for ``a`` (ageing
    at ``dormancy``, starting with the chance ``starts``), with every other
    block needed."""

    standby = ("b",)
    adds: dict = {}

    def __init__(self, length, dormancy, starts):
        self.length, self.dormancy, self.starts = length, dormancy, starts

    def fly(self, units, switch):
        spare, length = units["b"], self.length
        runs = {
            node: 0.0 if unit.lost else unit.end - unit.age
            for node, unit in units.items()
            if node != "b"
        }
        called = {node: x <= length for node, x in runs.items()}
        first = min(runs.values())
        aborted, called["b"], running = False, False, None
        if first <= length:
            # The system stops working, and the spare is called on.
            alive = not spare.lost and (
                spare.age + self.dormancy * first < spare.end
            )
            able = alive and (
                self.starts == 1.0 or switch(0, "b") < self.starts
            )
            others = min(
                (x for node, x in runs.items() if node != "a"),
                default=math.inf,
            )
            called["b"] = not able
            aborted = not able or others <= first
            if not aborted:
                running = first
                left = spare.end - spare.age - self.dormancy * first
                called["b"] = first + left <= length
                aborted = called["b"] or others <= length
        for node, unit in units.items():
            if node != "b":
                unit.age += length
        idle = length if running is None else running
        spare.age += self.dormancy * idle + (length - idle)
        if running is None and not called["b"] and self.dormancy > 0.0:
            spare.lost |= spare.end <= spare.age
        return aborted, called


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
        return surv.Weibull.from_params([mean, rng.uniform(0.7, 4.0)], **extra)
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
    """A mission, and the same written out here."""
    nodes = ["a", "b", "c", "d"][: int(rng.integers(1, 5))]
    length = float(rng.choice([1.0, 2.5, 4.0]))
    lives = {node: a_life(rng, 60.0) for node in nodes}
    if len(nodes) > 1 and rng.random() < 0.4:
        if len(nodes) > 2 and rng.random() < 0.3:
            lives[nodes[-1]] = surv.FixedEventProbability.from_params(0.04)
        chain = ["join", *nodes[2:], "t"]
        edges = [("s", "a"), ("s", "b"), ("a", "join"), ("b", "join")]
        edges += list(zip(chain, chain[1:]))
        rbd = NonRepairableRBD(edges, {**lives, "join": PerfectReliability})
        dormancy = float(rng.choice([0.0, 0.25, 1.0]))
        starts = float(rng.choice([1.0, 0.8]))
        spare = BlockSetting(
            state="standby", dormancy_factor=dormancy, start_probability=starts
        )
        phase = MissionPhase("flight", length, blocks={"b": spare})
        mission = PhasedMission.from_diagram(rbd, [phase])
        return mission, Pair(length, dormancy, starts)

    count = int(rng.integers(1, 4))
    each = length / count if count < 3 else length / 4.0
    lengths = [each] * (count - 1) + [length - each * (count - 1)]
    blocks, demands = [{} for _ in lengths], [{} for _ in lengths]
    speeds, adds = {}, {}
    for node in nodes:
        kind = rng.integers(6)
        rate = 1.0 / 60.0 * 2.0 ** rng.uniform(-1.5, 1.5)
        if kind == 0:  # Harder on it in some phases, and easy in others.
            lives[node] = surv.Exponential.from_params([rate])
            speeds[node] = [1.0]
            for j in range(1, count):
                speeds[node].append(float(rng.choice([0.25, 1.0, 5.0])))
                model = surv.Exponential.from_params([rate * speeds[node][j]])
                blocks[j][node] = BlockSetting(model=model)
        elif kind == 1:  # Guaranteed in some phases, which it lives free.
            lives[node] = surv.Exponential.from_params([rate])
            speeds[node] = [float(rng.integers(0, 2)) for _ in lengths]
            for j, speed in enumerate(speeds[node]):
                if not speed:
                    blocks[j][node] = "guaranteed"
        elif kind == 2:  # Used by its demands.
            uses = [int(rng.integers(0, 4)) for _ in lengths]
            uses[int(rng.integers(count))] += 1
            for j, n in enumerate(uses):
                demands[j][node] = n
            speeds[node] = [n / t for n, t in zip(uses, lengths)]
            adds[node] = float(sum(uses))
            if rng.random() < 0.4:
                lives[node] = surv.FixedEventProbability.from_params(0.02)
        elif kind == 3 and rng.random() < 0.5:
            lives[node] = surv.FixedEventProbability.from_params(0.04)
    edges = [("s", n) for n in nodes] + [(n, "v") for n in nodes]
    diagram = NonRepairableRBD(
        edges + [("v", "t")], {**lives, "v": PerfectReliability}, k={"v": 1}
    )
    phases, written, end = [], [], 0.0
    for j, each in enumerate(lengths):
        k = int(rng.integers(1, len(nodes) + 1))
        end += each
        phases.append(
            MissionPhase(
                f"phase {j}",
                each,
                blocks=blocks[j],
                k={"v": k},
                demands=demands[j],
            )
        )
        written.append((end, lambda up, k=k: len(up) >= k))
    mission = PhasedMission.from_diagram(diagram, phases)
    return mission, Plain(written, speeds, adds)


def a_programme(rng):
    """A random programme, and its mission written out here."""
    mission, structure = a_mission(rng)
    nodes, length = list(mission.components), mission.duration
    members = [f"m{j}" for j in range(int(rng.integers(1, 4)))]
    fleet = {m: {} for m in members}
    for m in members:
        for node in nodes:
            if rng.random() < 0.25:
                adds = structure.adds.get(node, length)
                age = float(rng.integers(1, 30)) * adds
                alive = rng.random() < 0.7
                life = mission.components[node]
                if Walk.is_chance(life):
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
