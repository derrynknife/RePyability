"""A mission programme played out (see ``MissionProgramme``, and UC-153 to
UC-155 of the maintenance README): the one statement of its rules, for many
programmes at once.

**Dispatch.** The missions fall due at given times. Each is flown by the
next member, in the fleet's order from the one after the last that flew,
that is ready; with none ready it is not flown, and is lost.

**Flight.** The mission is played from the member's state by the player of
any phased mission (``_mission_runs.play_from``). It takes its planned time
whether it succeeds or not: a mission that fails (an *abort*) is not flown
again, and its parts run to its planned end, as a campaign's do.

**Landing.** What failed in the mission shows as the member lands, but for
a hidden failure: a component of ``hidden``, or one that failed idle, on
standby, and has not been called on (dead on arrival included). That one
is found by a task that checks the component; or, once a mission has
failed, with everything else that has (the member is then looked over).

**A new unit** may be dead on arrival, by the model that it first runs on.
The first phase to run it finds that out, unless it guarantees the block,
and a check does before. A unit that either has run is new no longer, and
one on standby that nothing has called on or looked at is as new as it was.
A component that is a probability of failing has that chance in each
mission, as the first phase to run it does, and none on the ground.

**On the ground.** Each failed unit is replaced by a new one, as is each
one a task replaces, and each task due is done: these are the member's
*jobs*. A unit's job starts once a spare is in hand and, if a check found
its failure, that check is over; the others as the member lands. With
crews, a job takes one from its start to its end, the job that could start
first being the first served (at one instant, in the fleet's order, a
member's components before its tasks), but for a job that takes no time,
which needs none. The member is ready again when its turnaround and all its
jobs are over. Nothing ages on the ground.

**Spares.** A part with a lead time is taken from its shelf, first asked
for, first served, and each one taken is reordered at once (``Shelf``). The
parts a landing needs are all asked for as the member lands, those for what
a check is about to find included (at one landing in the components' order,
and at one instant in the order the members left). A part with no lead time
is always at hand.

**Tasks.** One counted in missions, or in hours flown, is due when one more
mission would take the member (for a unit it replaces, the unit) past its
interval. One on the calendar is due at set times, and done then, or as the
member lands if it is away; one due while the last is still to be done, or
on a unit still being replaced, is left out. Tasks done together that
replace the same unit use one new one, a failure's if it had failed.

**At one instant**: the tasks due on the calendar, then the landings (a
member that lands then does its tasks as it lands), then the missions due,
which a member ready at that instant flies. Two times within one part in a
million million of each other are one instant.

Each quantity is drawn from a stream of its own (``Stream``), a unit's life
from its place's (its member and component) by how many units the place has
had, so that two stocks of spares are compared on the same lives.
"""

from collections import deque
from typing import (
    Any,
    Deque,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import _campaign_runs, _mission_runs
from repyability.rbd._sampling import (
    RowSampler,
    column,
    lifetime_sampler,
    stream_sampler,
)
from repyability.rbd._streams import (
    DURATION,
    FAILURE,
    REPAIR,
    SWITCH,
    named_key,
)

#: The programmes played together, whose uniforms a stream draws side by
#: side: a programme's draws depend on its number alone, not on how many
#: are asked for.
WIDTH = 1024
#: Two times this close, relatively, are one instant.
SAME = 1e-12

#: What happened in each programme (a row) in each period (a column). By
#: name: ``"flown"`` and ``"completed"``, the missions; ``"unfit"`` and
#: ``"waiting"``, the members' time not ready to fly, summed over the fleet,
#: and that spent with a spare still to come. By name and part:
#: ``"failures"`` and ``"planned"``, the units used after a failure and by a
#: task, ``"short"``, those of them that were not on the shelf, and
#: ``"backorders"``, the time they were waited for, summed over the units.
Tally = Dict[Hashable, np.ndarray]


def instant(time: float) -> float:
    """``time`` to twelve significant digits, so that two times that only
    a computer's rounding tells apart are one."""
    return float(f"{time:.12g}")


class Visit(NamedTuple):
    """The calendar's tasks due on a member at one time: when, the period
    it falls in, the member's number and the tasks'."""

    time: float
    period: int
    member: int
    tasks: Tuple[int, ...]


class Plan(NamedTuple):
    """What of a programme happens at times known beforehand."""

    #: The periods' starts and ends.
    starts: np.ndarray
    ends: np.ndarray
    #: When each mission is due, in order, and the period it falls in.
    due: np.ndarray
    period: np.ndarray
    #: The calendar's tasks, in order.
    visits: List[Visit]


class Flight(NamedTuple):
    """A mission being flown: its number, when it lands, the programmes it
    is flown in and the member that flies it in each; and, played already,
    whether it fails and, by component, whether the unit has failed and
    been called on, and whether it failed idle and has not."""

    number: int
    lands: float
    i: np.ndarray
    m: np.ndarray
    aborted: np.ndarray
    gone: np.ndarray
    unseen: np.ndarray


class Stream:
    """The uniforms of one quantity in a batch of programmes: number ``k``
    of programme ``i`` is row ``k``, column ``i`` of numpy's Philox with
    the stream's key and the batch's counter, drawn as they are asked
    for."""

    def __init__(self, entropy: int, name: tuple, kind: int, batch: int):
        self._rng = np.random.Generator(
            np.random.Philox(
                key=named_key(entropy, name, kind), counter=(0, batch, 0, 0)
            )
        )
        self._rows = np.empty((0, WIDTH))

    def at(self, k: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Uniform number ``k`` of the batch's programme ``i``, for each of
        the two arrays."""
        more = _more(self._rows, k)
        if more:
            self._rows = np.concatenate(
                [self._rows, self._rng.random((more, WIDTH))]
            )
        return self._rows[k, i]

    def next(self) -> np.ndarray:
        """The next uniform of every programme of the batch, for what is
        drawn once a mission."""
        return self._rng.random(WIDTH)

    def draw(
        self, sampler: RowSampler, k: np.ndarray, i: np.ndarray
    ) -> np.ndarray:
        """Draw number ``k`` of programme ``i`` through ``sampler``, which
        takes its ``width`` uniforms a draw."""
        width = sampler.width
        u = np.column_stack([self.at(width * k + j, i) for j in range(width)])
        return np.asarray(sampler.draw(u), dtype=float)


class Shelf:
    """A part's shelf in each of ``size`` programmes: ``stock`` spares,
    each one asked for reordered at once and there ``lead_time`` later. The
    ``k``-th asked for is so in hand once the order made ``stock`` before
    it is there, its own with no stock."""

    def __init__(self, stock: int, lead_time: float, size: int):
        self.stock, self.lead_time = stock, lead_time
        #: How many have been asked for, and when each one's order is there.
        self._asked = np.zeros(size, dtype=np.intp)
        self._there = np.empty((0, size))

    def take(self, which: np.ndarray, t: float) -> np.ndarray:
        """When a spare asked for at ``t`` is in hand, in each of the
        programmes ``which``."""
        k = self._asked[which]
        more = _more(self._there, k)
        if more:
            self._there = np.concatenate(
                [self._there, np.full((more, self._there.shape[1]), np.inf)]
            )
        self._there[k, which] = t + self.lead_time
        self._asked[which] += 1
        before = k - self.stock
        there = self._there[np.maximum(before, 0), which]
        return np.where(before < 0, t, np.maximum(there, t))


def _more(rows: np.ndarray, k: np.ndarray) -> int:
    """How many rows to add to ``rows`` for it to have those numbered
    ``k``: none, or as many again at least."""
    short = int(k.max(initial=-1)) + 1 - len(rows)
    return max(short, len(rows), 4) if short > 0 else 0


class Programmes:
    """A batch of ``WIDTH`` programmes (or the first ``size`` of it) being
    played, holding ``stock`` spares of each part in it (each with a lead
    time), and any other part always at hand."""

    def __init__(
        self,
        programme,
        plan: Plan,
        stock: Dict[Hashable, int],
        entropy: int,
        batch: int,
        size: int,
    ):
        self.programme, self.plan = programme, plan
        self.entropy, self.batch, self.size = entropy, batch, size
        self.mission = programme._played
        self.nodes: List[Hashable] = list(self.mission.components)
        self.members: List[Hashable] = list(programme.fleet)
        self.tasks, self.limits = programme.tasks, programme._limits
        self.rows = np.arange(size)
        # Each place's unit, by component, programme and member: its age
        # and the age it fails at, whether nothing has run it yet, a phase
        # or a check (it may be dead on arrival), whether it has failed and
        # nobody knows, how many units came before it, and the missions it
        # has flown.
        places = (len(self.nodes), size, len(self.members))
        self.age, self.end = np.zeros(places), np.zeros(places)
        self.fresh = np.ones(places, dtype=bool)
        self.lost = np.zeros(places, dtype=bool)
        self.number = np.zeros(places, dtype=np.intp)
        self.missions = np.zeros(places)
        # Each task, by member: the missions since it was done, how often
        # it has been, and whether it fell due while the member was away.
        done = (len(self.tasks), size, len(self.members))
        self.since = np.zeros(done)
        self.times_done = np.zeros(done, dtype=np.intp)
        self.owed = np.zeros(done, dtype=bool)
        # Each member's jobs, one for each component and each task: when it
        # is over (inf until it has a crew).
        jobs = (size, len(self.members), len(self.nodes) + len(self.tasks))
        self.over = np.full(jobs, -np.inf)
        #: When each crew is free, None with no limit on them.
        self.free: Optional[np.ndarray] = None
        if programme.repair_crews is not None:
            self.free = np.zeros((size, programme.repair_crews))
            # A job waiting for a crew: when it can start, how long it
            # takes, and the task whose end it waits for (-1 for none) with
            # when its spare is in.
            self.can_start = np.full(jobs, np.inf)
            self.takes = np.zeros(jobs)
            self.after = np.full(jobs, -1, dtype=np.intp)
            self.spare_in = np.zeros(jobs)
        # Each member: when its turnaround is over, and when it is ready to
        # fly, as far as is known (inf while it is away or a job of its
        # waits for a crew); and since when it has been on the ground (or a
        # calendar task's time since), and when the last spare it waits for
        # is in.
        fleet = (size, len(self.members))
        self.turned, self.ready = np.zeros(fleet), np.zeros(fleet)
        self.down, self.supplied = np.zeros(fleet), np.zeros(fleet)
        self.away = np.zeros(fleet, dtype=bool)
        #: The member whose turn it is.
        self.turn = np.zeros(size, dtype=np.intp)
        self.shelves = {
            part: Shelf(count, programme.lead_time[part], size)
            for part, count in stock.items()
        }
        table = (size, len(plan.ends))
        names: List[Hashable] = ["flown", "completed", "unfit", "waiting"]
        for part in dict.fromkeys(programme.parts.values()):
            names += [("failures", part), ("planned", part)]
            names += [("short", part), ("backorders", part)]
        self.tally: Tally = {name: np.zeros(table) for name in names}
        # Which components hide their failures; the tasks that replace
        # each; what its running clock reads as a mission ends.
        self.hides = np.array([[n in programme.hidden] for n in self.nodes])
        self.replacers = [
            [k for k, task in enumerate(self.tasks) if node in task.replaces]
            for node in self.nodes
        ]
        self.reading = np.array(
            [[programme._played.reading(node)] for node in self.nodes]
        )
        # Where many units may fail at one age, what is drawn beside a life.
        self.places = _mission_runs.places_needed(self.mission, again=True)
        # What draws a unit's life, a repair's time and a task's.
        self.lives = [
            sampler(self.mission._lives[node].at(0)) for node in self.nodes
        ]
        self.repairs = [_time(programme.repair_time[n]) for n in self.nodes]
        self.works = [_time(task.duration) for task in self.tasks]
        self.streams: Dict[Tuple[tuple, int], Stream] = {}

    # -- the draws ----------------------------------------------------------

    def _stream(self, name: tuple, kind: int) -> Stream:
        found = self.streams.get((name, kind))
        if found is None:
            found = Stream(self.entropy, name, kind, self.batch)
            self.streams[name, kind] = found
        return found

    def _lasts(
        self,
        time: Any,
        what: Hashable,
        kind: int,
        k: np.ndarray,
        i: np.ndarray,
        m: np.ndarray,
    ) -> np.ndarray:
        """``time``, a number or what draws one, for each of the arrays:
        number ``k`` of ``what`` on member ``m`` of programme ``i``, each
        member's from its own stream."""
        if not isinstance(time, RowSampler):
            return np.full(i.size, float(time))
        out = np.empty(i.size)
        for member in np.unique(m):
            here = m == member
            stream = self._stream((self.members[member], what), kind)
            out[here] = stream.draw(time, k[here], i[here])
        return out

    def _chances(self) -> Tuple[Dict[Hashable, np.ndarray], Dict, Dict]:
        """What is drawn afresh for each mission due, flown or not: whether
        each component with a probability of failing does, the uniforms of
        whether each block on standby starts if called on, and those of
        ``_mission_runs.places_needed``."""
        fails = {
            node: self._stream((node,), FAILURE).next() < p
            for node, p in self.programme._chances.items()
        }
        starts = {
            (j, node): self._stream((j, node), SWITCH).next()
            for j, setting in enumerate(self.mission._settings)
            for node in setting.standby_order(self.nodes)
        }
        places = {
            place: self._stream(place, SWITCH).next() for place in self.places
        }
        return fails, starts, places

    # -- the units and the jobs ---------------------------------------------

    def _fit(self, c: int, i: np.ndarray, m: np.ndarray) -> None:
        """A new unit of component ``c`` on member ``m`` of each programme
        ``i``: number ``number`` of its place."""
        self.age[c, i, m] = self.missions[c, i, m] = 0.0
        self.fresh[c, i, m], self.lost[c, i, m] = True, False
        node = self.nodes[c]
        self.end[c, i, m] = (
            # Whether it fails is each mission's.
            np.inf
            if node in self.programme._chances
            else self._lasts(
                self.lives[c], node, FAILURE, self.number[c, i, m], i, m
            )
        )

    def _dead_on_arrival(self, i: np.ndarray, m: np.ndarray) -> np.ndarray:
        """For each component (a row), whether its unit on each member ``m``
        is dead on arrival and has yet to be run: by a phase, or a check."""
        return self.fresh[:, i, m] & (self.end[:, i, m] <= 0.0)

    def _job(
        self,
        slot: int,
        i: np.ndarray,
        m: np.ndarray,
        can_start: np.ndarray,
        takes: np.ndarray,
        after: np.ndarray,
    ) -> None:
        """Give member ``m`` of each programme ``i`` its job ``slot``,
        which can start at ``can_start`` and ``takes`` so long, once the
        job ``after`` is over (-1 for none)."""
        if self.free is None:
            over = np.where(after < 0, -np.inf, self.over[i, m, after])
            self.over[i, m, slot] = np.maximum(can_start, over) + takes
            return
        self.over[i, m, slot] = np.inf
        self.takes[i, m, slot] = takes
        self.after[i, m, slot] = after
        self.spare_in[i, m, slot] = can_start
        self.can_start[i, m, slot] = np.where(after < 0, can_start, np.inf)

    def _give_crews(self, now: float) -> None:
        """Give the crews the jobs that can start by ``now``, the first to
        be able to first."""
        if self.free is None:
            return
        slots = self.over.shape[2]
        waiting = self.can_start.reshape(self.size, -1)
        while True:
            first = waiting.min(axis=1)
            i = np.flatnonzero((first <= now) & (first < np.inf))
            if not i.size:
                return
            level = first[i] + SAME * first[i]
            job = (waiting[i] <= level[:, None]).argmax(axis=1)
            m, slot = np.divmod(job, slots)
            begin, takes = waiting[i, job], self.takes[i, m, slot]
            crew = self.free[i].argmin(axis=1)
            works = takes > 0.0
            begin[works] = np.maximum(begin, self.free[i, crew])[works]
            over = begin + takes
            self.free[i[works], crew[works]] = over[works]
            self.can_start[i, m, slot] = np.inf
            self.over[i, m, slot] = over
            # What the job kept waiting (the repairs that a check led to).
            held, later = np.nonzero(self.after[i, m] == slot[:, None])
            at = i[held], m[held], later
            self.after[at] = -1
            self.can_start[at] = np.maximum(self.spare_in[at], over[held])
            self._settle(i, m)

    def _settle(self, i: np.ndarray, m: np.ndarray) -> None:
        """When each member ``m`` is ready, its jobs having changed."""
        jobs = self.over[i, m].max(axis=1, initial=-np.inf)
        self.ready[i, m] = np.maximum(self.turned[i, m], jobs)

    # -- the time on the ground ---------------------------------------------

    def _account(self, i: np.ndarray, m: np.ndarray, until: float) -> None:
        """Count the time the members ``m`` were not ready since ``down``,
        up to ``until``, and start again from there."""
        for name, stop in (
            ("unfit", self.ready[i, m]),
            ("waiting", self.supplied[i, m]),
        ):
            self._spent(name, i, self.down[i, m], np.minimum(stop, until))
        self.down[i, m] = until

    def _spent(
        self, name: Hashable, i: np.ndarray, start: Any, stop: np.ndarray
    ) -> None:
        """Add the time from ``start`` to ``stop`` in each of the
        programmes ``i``, each there once, to ``name``'s, by period."""
        start = np.maximum(np.reshape(start, (-1, 1)), self.plan.starts)
        spent = np.minimum(stop[:, None], self.plan.ends) - start
        self.tally[name][i] += np.maximum(spent, 0.0)

    # -- what happens -------------------------------------------------------

    def _work(
        self,
        t: float,
        period: int,
        i: np.ndarray,
        m: np.ndarray,
        found: np.ndarray,
        hidden: np.ndarray,
        due: np.ndarray,
    ) -> None:
        """The jobs of the members ``m`` on the ground at ``t``: for each
        component (a row) whether its unit has failed and it is known
        (``found``) or not (``hidden``), and for each task whether it is
        ``due``."""
        # The jobs from before that are not over yet.
        still = self.over[i, m] > t - SAME * t
        after = np.full(found.shape, -1)
        for k, task in enumerate(self.tasks):
            slot = len(self.nodes) + k
            now = due[k] & ~still[:, slot]
            if task.replaces or not now.any():
                continue
            here = i[now], m[now]
            takes = self._lasts(
                self.works[k],
                task.name,
                DURATION,
                self.times_done[k][here],
                *here,
            )
            self.times_done[k][here] += 1
            self.since[k][here] = 0.0
            for node in task.checks:
                c = self.nodes.index(node)
                looks = now & ~still[:, c]
                dead = self._dead_on_arrival(i, m)[c]
                finds = looks & ~found[c] & (hidden[c] | dead)
                self.fresh[c, i, m] &= ~looks
                found[c] |= finds
                hidden[c] &= ~finds
                after[c, finds] = slot
            none = np.full(takes.size, -1)
            self._job(slot, *here, np.full(takes.size, t), takes, none)
        for c, node in enumerate(self.nodes):
            swapped, takes = self._replaced(c, i, m, found[c], due, still)
            wants = found[c] | swapped
            self.lost[c, i, m] = hidden[c] & ~wants
            if not wants.any():
                continue
            here = i[wants], m[wants]
            part = self.programme.parts[node]
            spare = np.full(here[0].size, t)
            if part in self.shelves:
                spare = self.shelves[part].take(here[0], t)
            for name, which in (
                ("failures", found[c, wants]),
                ("planned", swapped[wants]),
                ("short", spare > t),
            ):
                self.tally[name, part][here[0], period] += which
            self._spent(("backorders", part), here[0], t, spare)
            self.supplied[here] = np.maximum(self.supplied[here], spare)
            repairs = i[found[c]], m[found[c]]
            takes[found[c]] = self._lasts(
                self.repairs[c],
                node,
                REPAIR,
                self.number[c][repairs],
                *repairs,
            )
            self.number[c][here] += 1
            self._fit(c, *here)
            self._job(c, *here, spare, takes[wants], after[c, wants])
        self._settle(i, m)

    def _replaced(
        self,
        c: int,
        i: np.ndarray,
        m: np.ndarray,
        found: np.ndarray,
        due: np.ndarray,
        still: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Whether a task replaces each unit of component ``c``, which has
        not been found failed, and how long that takes: the first such task
        due, in the order given."""
        swapped, takes = np.zeros(i.size, dtype=bool), np.zeros(i.size)
        for k in self.replacers[c]:
            limit = self.limits[k]
            now = ~found & ~swapped
            if limit is None:  # On the calendar.
                now &= due[k] & ~still[:, c]
            else:
                now &= self.missions[c, i, m] + 1.0 > limit
            if not now.any():
                continue
            swapped |= now
            here = i[now], m[now]
            takes[now] = self._lasts(
                self.works[k],
                (self.tasks[k].name, self.nodes[c]),
                DURATION,
                self.times_done[k][here],
                *here,
            )
            self.times_done[k][here] += 1
        return swapped, takes

    def _due(self, i: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Whether each task is due on the members ``m`` as they land, but
        for one that replaces units by what each has flown."""
        due = self.owed[:, i, m]
        self.owed[:, i, m] = False
        for k, limit in enumerate(self.limits):
            if limit is not None:
                due[k] = self.since[k, i, m] + 1.0 > limit
        return due

    def _begin(self) -> None:
        """The fleet as the programme starts: each member's units at their
        ages, those that have failed replaced first and the tasks due
        done."""
        programme, i = self.programme, self.rows
        for number, (member, states) in enumerate(programme.fleet.items()):
            m = np.full(self.size, number)
            for c, node in enumerate(self.nodes):
                self._fit(c, i, m)
                age = states[node].age
                if not age > 0.0:
                    continue
                self.age[c, :, number] = age
                self.fresh[c, :, number] = False
                self.missions[c, :, number] = programme._flown_by(node, age)
                if node not in programme._chances:
                    u = self._stream((member, node), FAILURE).at(0 * i, i)
                    life = self.mission._lives[node].at(0)
                    left = _campaign_runs.life_left(life, age, 1.0 - u)
                    self.end[c, :, number] = age + left
            for k, task in enumerate(self.tasks):
                self.since[k, :, number] = programme._gone_by(task, member)
            for visit in self.plan.visits:
                if visit.time == 0.0 and visit.member == number:
                    self.owed[list(visit.tasks), :, number] = True
            failed = [[not states[node].alive] for node in self.nodes]
            found = np.repeat(failed, self.size, axis=1)
            hidden = np.zeros(found.shape, dtype=bool)
            self._work(0.0, 0, i, m, found, hidden, self._due(i, m))

    def _fly(
        self, i: np.ndarray, m: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fly the next mission with the members ``m``: whether each fails,
        and for each component whether it has failed and been called on, and
        whether it failed idle and has not."""
        mission, (fails, starts, uniforms) = self.mission, self._chances()
        places = {place: u[i] for place, u in uniforms.items()}
        ends, unseen = self.end[:, i, m], self.lost[:, i, m]
        fresh = self.fresh[:, i, m]
        # What each unit's running clock reads less its age.
        offsets = -self.age[:, i, m]
        for node, fail in fails.items():
            # Each mission is the unit's first, whatever it has flown.
            c = self.nodes.index(node)
            ends[c], offsets[c] = np.where(fail[i], 0.0, np.inf), 0.0
            fresh[c] = True
        state = _mission_runs.State(
            end=dict(zip(self.nodes, ends)),
            offset=dict(zip(self.nodes, offsets)),
            dead={node: np.full(i.size, np.inf) for node in self.nodes},
            unseen=dict(zip(self.nodes, unseen)),
            fresh=dict(zip(self.nodes, fresh)),
        )
        switches = _mission_runs.draw_switches(
            mission, i.size, uniforms=lambda j, node: starts[j, node][i]
        )
        flown = _mission_runs.play_from(
            mission, state, i.size, switches=switches, places=places
        )
        gone = np.array([np.isfinite(state.dead[n]) for n in self.nodes])
        ages = np.where(fresh, 0.0, self.reading - offsets)
        for c, node in enumerate(self.nodes):
            life = mission._lives[node]
            if node in fails:
                ends[c] = np.inf  # On the ground it has no chance to.
            elif life.per_phase is not None:
                # From the last phase's model to the first's.
                works = ~gone[c] & ~unseen[c]
                place = places.get(("carried", 0, node))
                ages[c, works], ends[c, works] = life.carry(
                    0,
                    ages[c, works],
                    ends[c, works],
                    fresh[c, works],
                    None if place is None else place[works],
                )
        self.age[:, i, m], self.end[:, i, m] = ages, ends
        self.fresh[:, i, m] = fresh
        self.missions[:, i, m] += 1.0
        self.since[:, i, m] += 1.0
        return flown.phase < len(mission.phases), gone, unseen

    def _dispatch(self, n: int) -> Optional[Flight]:
        """Send a member on mission ``n`` where one is ready."""
        t, period = float(self.plan.due[n]), int(self.plan.period[n])
        now = t + SAME * t
        self._give_crews(now)
        count = len(self.members)
        order = (np.arange(count) - self.turn[:, None]) % count
        order = np.where(self.ready <= now, order, count)
        member = order.argmin(axis=1)
        i = np.flatnonzero(order[self.rows, member] < count)
        if not i.size:
            self._chances()
            return None
        m = member[i]
        self._account(i, m, t)
        self.away[i, m], self.ready[i, m] = True, np.inf
        self.turn[i] = (m + 1) % count
        aborted, gone, unseen = self._fly(i, m)
        self.tally["flown"][i, period] += 1.0
        self.tally["completed"][i, period] += ~aborted
        lands = instant(t + self.mission.duration)
        return Flight(n, lands, i, m, aborted, gone, unseen)

    def _land(self, flight: Flight) -> None:
        """The members back from a mission."""
        t, i, m = flight.lands, flight.i, flight.m
        self.away[i, m] = False
        self.turned[i, m] = t + self.programme.turnaround
        self.down[i, m] = self.supplied[i, m] = t
        # After a mission that fails, every unit is looked at.
        failed = flight.gone | flight.unseen
        failed |= flight.aborted & self._dead_on_arrival(i, m)
        self.fresh[:, i, m] &= ~flight.aborted
        shows = flight.aborted | (flight.gone & ~self.hides)
        period = int(self.plan.period[flight.number])
        found, hidden = failed & shows, failed & ~shows
        self._work(t, period, i, m, found, hidden, self._due(i, m))

    def _visit(self, visit: Visit) -> None:
        """The calendar's tasks due on a member: done now, or as it lands."""
        t, member = visit.time, visit.member
        away = self.away[:, member]
        for k in visit.tasks:
            self.owed[k, away, member] = True
        i = np.flatnonzero(~away)
        if not i.size:
            return
        m = np.full(i.size, member)
        self._give_crews(t - SAME * t)
        self._account(i, m, t)
        self.supplied[i, m] = np.maximum(self.supplied[i, m], t)
        due = np.zeros((len(self.tasks), i.size), dtype=bool)
        due[list(visit.tasks)] = True
        hidden = self.lost[:, i, m]
        found = np.zeros(hidden.shape, dtype=bool)
        self._work(t, visit.period, i, m, found, hidden, due)

    def play(self) -> Tally:
        """Play the programmes to the last mission's landing."""
        self._begin()
        visits = deque(v for v in self.plan.visits if v.time > 0.0)
        # Every mission takes as long, so they land in the order they left.
        flights: Deque[Flight] = deque()

        def up_to(t: float) -> None:
            """What happens on the ground by ``t``."""
            while flights or visits:
                lands = flights[0].lands if flights else np.inf
                due = visits[0].time if visits else np.inf
                if min(lands, due) > t:
                    return
                if due <= lands:
                    self._visit(visits.popleft())
                else:
                    self._land(flights.popleft())

        for n, t in enumerate(self.plan.due):
            up_to(t)
            flight = self._dispatch(n)
            if flight is not None:
                flights.append(flight)
        up_to(np.inf)
        end = float(self.plan.ends[-1])
        self._give_crews(end)
        for member in range(len(self.members)):
            i = np.flatnonzero(self.down[:, member] < end)
            self._account(i, np.full(i.size, member), end)
        return self.tally


def simulate(
    programme,
    plan: Plan,
    stock: Dict[Hashable, int],
    size: int,
    entropy: int,
) -> Tally:
    """``size`` programmes, with ``stock`` spares of each part in it, and
    any other always at hand."""
    batches = [
        Programmes(
            programme, plan, stock, entropy, batch, min(size - first, WIDTH)
        ).play()
        for batch, first in enumerate(range(0, size, WIDTH))
    ]
    return {
        name: np.concatenate([tally[name] for tally in batches])
        for name in batches[0]
    }


def _time(value: Any) -> Any:
    """A job's time, given as a number or a model of it: the number, or
    what draws one."""
    return value if isinstance(value, float) else sampler(value)


def sampler(model: Any) -> Optional[RowSampler]:
    """What a ``model``'s lives or times are drawn by from uniform numbers:
    a diagram's draw of it, or, like a repairable diagram's, its quantile
    function at one of them. None if it has neither."""
    found, one = lifetime_sampler(model), stream_sampler(model)
    if found is None and one is not None:
        return RowSampler(1, lambda u: column(u, 0, one))
    return found
