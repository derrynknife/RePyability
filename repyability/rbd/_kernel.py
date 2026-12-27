"""The compiled event loop of ``RepairableRBD`` simulations (numba).

``_simulate`` is ``RepairableRBD._replicate`` for components that are
plain ``NonRepairable`` units, standby groups of them, Markov components or
nested RBDs,
under age or block replacement, inspected for hidden failures or neither,
with shelves of spares for the system's own units (``_shelves``),
and with as many repair crews as needed or fewer (#155), operation for
operation, over arrays: the same heap (``heapq``'s algorithm, ordered by
the same key: the time, then at one instant the event's class and its
node's place, see ``_events._EventQueue``), the same arithmetic in the same
order,
and the draws read from the same keyed streams (see ``_streams``). Each
simulation's results go to its own row of the output arrays, so the rows
can be worked out in any order, on any number of threads, and a
simulation that runs out of draws (or of room for its system's changes)
is simply run again once there is more. ``_compiled`` prepares the arrays
and adds the rows to the tally in order. Following the system's capacity,
the loop records each change of a component's state, which
``trace_capacity`` turns into ``_CapacityTrace``'s records.

Importing this module imports numba, which compiles the loop on first use
(or loads it from numba's cache).
"""

import math
import os

import numba
import numpy as np
from numba import njit

from repyability.rbd._events import (
    TALLY_CORRECTIVE,
    TALLY_COUNTED,
    TALLY_FAILURE,
    TALLY_KEPT,
    TALLY_PLANNED,
    TALLY_PREVENTIVE,
    TALLY_TEST,
)
from repyability.utils.vectors import ROUNDED, WITHIN

# The kinds of term of the structure (see ``modular``).
_NODE, _SERIES, _PARALLEL = 0, 1, 2

# The kinds of event: a failure, a restoration, preventive maintenance
# (#155): an outage starting and ending, and a renewal in place (in zero
# time, of a working unit); and a test of a unit with hidden failures: one
# that leaves it up (in zero time, or ending), one that takes it down (off
# line, or finding its failure), and one that misses its failure. An
# event's kind is its state code in the heap.
_FAIL, _RESTORE, _PM_START, _PM_END, _PM_IN_PLACE = 0, 1, 2, 3, 4
_TEST_UP, _TEST_DOWN, _TEST_MISSED = 5, 6, 7
# A standby group's next event, as its entry in the heap (an entry an
# earlier one has superseded is skipped: its tag is not the group's), a
# unit failing or, ``_GROUP_UP``, a unit's repair done; and a unit's repair
# waiting for a repair crew.
_GROUP, _UNIT_JOB, _GROUP_UP = 8, 9, 10
# A Markov component's move, to a state it is failed in or works in (from
# one or the other).
_MOVE_DOWN, _MOVE_UP = 11, 12
# A standby group's units' own events (``_StandbyGroup``): a unit failing
# in operation, a spare failing in standby, a repair done.
_UNIT_FAILS, _SPARE_FAILS, _UNIT_REPAIRED = 0, 1, 2


# Each kind's class at one instant (``_events.tie_class``): 0 a failure, 1
# a planned stop, 2 a restoration (a nested RBD's side heap's states, 1 for
# sound and 0 for failed, are a restoration's and a failure's).
_TIE_CLASS = np.array([0, 2, 1, 2, 2, 2, 1, 1, 0, 2, 2, 0, 2], dtype=np.int64)


@njit(cache=True, inline="always")
def _tie_class(state):
    """The class at one instant of an event of kind ``state``."""
    return _TIE_CLASS[state]


@njit(cache=True, inline="always")
def _comes_first(t, c, state, times, nodes, states, k):
    """Whether ``(t, c, state)`` comes before entry ``k`` of the heap: by
    time, then at one instant by class, then by node (the event queue's
    order, ``_events._EventQueue``). The times are compared first and
    once: a heap's comparisons go either way at random, and only a tie,
    rare and so well predicted, reads the classes and nodes (measured:
    as fast as comparing the times alone)."""
    u = times[k]
    if t == u:  # rare, so the branch is well predicted
        a, b = _TIE_CLASS[state], _TIE_CLASS[states[k]]
        return (a < b) | ((a == b) & (c < nodes[k]))
    return t < u


@njit(cache=True, inline="always")
def _push(heap, size, t, c, state, tag):
    """``heapq.heappush`` of ``(t, c, state, tag)``, ordered by
    ``_comes_first``; ``heap`` is the arrays of the four."""
    times, nodes, states, tags = heap
    pos = size
    while pos > 0:
        parent = (pos - 1) >> 1
        if _comes_first(t, c, state, times, nodes, states, parent):
            times[pos] = times[parent]
            nodes[pos] = nodes[parent]
            states[pos] = states[parent]
            tags[pos] = tags[parent]
            pos = parent
        else:
            break
    times[pos] = t
    nodes[pos] = c
    states[pos] = state
    tags[pos] = tag
    return size + 1


@njit(cache=True, inline="always")
def _pop(heap, size):
    """``heapq.heappop``: the first item, and the heap's new size."""
    times, nodes, states, tags = heap
    t0, c0, state0, tag0 = times[0], nodes[0], states[0], tags[0]
    size -= 1
    if size > 0:
        t, c, state, tag = times[size], nodes[size], states[size], tags[size]
        # Move the smaller child up until reaching a leaf, then the last
        # item up from there (heapq's _siftup and _siftdown).
        pos = 0
        child = 1
        while child < size:
            right = child + 1
            if right < size and not _comes_first(
                times[child],
                nodes[child],
                states[child],
                times,
                nodes,
                states,
                right,
            ):
                child = right
            times[pos] = times[child]
            nodes[pos] = nodes[child]
            states[pos] = states[child]
            tags[pos] = tags[child]
            pos = child
            child = 2 * pos + 1
        while pos > 0:
            parent = (pos - 1) >> 1
            if _comes_first(t, c, state, times, nodes, states, parent):
                times[pos] = times[parent]
                nodes[pos] = nodes[parent]
                states[pos] = states[parent]
                tags[pos] = tags[parent]
                pos = parent
            else:
                break
        times[pos] = t
        nodes[pos] = c
        states[pos] = state
        tags[pos] = tag
    return t0, c0, state0, tag0, size


@njit(cache=True)
def _at_one_time(heap, size, t, c, state, tag):
    """``_events._EventQueue.at_one_time``: the entry just popped and those
    within ``ROUNDED`` of it put at one time, the last of theirs, and the
    first of them then popped (as ``_pop`` gives it). They wait in the
    heap's arrays, past its size, where popping them leaves the room."""
    times, nodes, states, tags = heap
    within = t * WITHIN
    taken = 0
    while True:
        times[size], nodes[size] = t, c
        states[size], tags[size] = state, tag
        taken += 1
        if size == 0 or times[0] > within:
            break
        t, c, state, tag, size = _pop(heap, size)
    for _ in range(taken):
        size = _push(heap, size, t, nodes[size], states[size], tags[size])
    return _pop(heap, size)


@njit(cache=True, inline="always")
def _keep(kept, value, count, down, working, c, state):
    """Bring the structure up to date with component ``c`` now ``state``
    (see ``_compiled._kept``): each term it stands for, and up the tree as
    far as the change goes, then the core's path sets of a top term that
    changed, and the number of its level's path sets that work."""
    (
        kind,
        need,
        parent,
        node_term_start,
        node_term_end,
        node_terms,
        term_path_start,
        term_path_end,
        term_paths,
        path_level,
    ) = kept[:10]
    for e in range(node_term_start[c], node_term_end[c]):
        term = node_terms[e]
        value[term] = state
        works = state
        while True:
            above = parent[term]
            if above < 0:
                break
            members = count[above] + (1 if works else -1)
            count[above] = members
            if kind[above] == _PARALLEL:
                now = 1 if members > 0 else 0
            else:
                # A series term needs all its members, a vote k of them.
                now = 1 if members >= need[above] else 0
            if now == value[above]:
                term = -1
                break
            value[above] = now
            works = now
            term = above
        if term >= 0:
            # A top term changed: the core's path sets it is in.
            for q in range(term_path_start[term], term_path_end[term]):
                p = term_paths[q]
                if works:
                    down[p] -= 1
                    if down[p] == 0:
                        working[path_level[p]] += 1
                else:
                    if down[p] == 0:
                        working[path_level[p]] -= 1
                    down[p] += 1


@njit(cache=True, inline="always")
def _level_works(kept, value, working, L):
    """Whether level ``L`` (the system, or a nested RBD) works, from its
    structure kept up to date (see ``_keep``): its root term's state, or
    whether any of its core's path sets works."""
    root, always = kept[10], kept[11]
    if always[L]:
        return 1
    if root[L] >= 0:
        return value[root[L]]
    return 1 if working[L] > 0 else 0


@njit(cache=True, inline="always")
def _unsound(split, sound, level_ud, c, failed, L, t):
    """Component ``c`` of level ``L`` has ``failed`` (or not) at ``t`` (see
    ``_unplanned._Sound.change``): the levels' structures on the
    components that have not failed kept up to date (``split``'s), the
    system's time down unplanned added up, and a followed nested RBD's
    changes of it recorded for its parent (its trail). Returns -1 when
    the trail has no room, else 0."""
    kept_f, state_f, tracking, trail, acc = (
        split[0],
        split[1],
        split[2],
        split[3],
        split[6],
    )
    now = 0 if failed else 1
    if sound[c] == now:
        return 0
    sound[c] = now
    value_f, count_f, down_f, working_f = state_f
    _keep(kept_f, value_f, count_f, down_f, working_f, c, now)
    ud = 1 - _level_works(kept_f, value_f, working_f, L)
    if ud == level_ud[L]:
        return 0
    level_ud[L] = ud
    if L == 0:
        if ud:
            acc[0] = t
        else:
            acc[1] += t - acc[0]
    elif tracking[L]:
        trail_t, trail_ud, trail_n = trail
        k = trail_n[L]
        if k == trail_t.shape[1]:
            return -1
        trail_t[L, k] = t
        trail_ud[L, k] = ud
        trail_n[L] = k + 1
    return 0


@njit(cache=True, inline="always")
def _catch_up(split, sound, level_ud, status, L, t):
    """Take level ``L``'s nested RBDs' changes at or before ``t`` (see
    ``_unplanned._Sound.catch_up``): each, of a nested RBD that is down,
    as a change of whether it has failed. Returns -1 when out of room,
    else 0."""
    side, side_n = split[4], split[5]
    heap = (side[0][L], side[1][L], side[2][L], side[3][L])
    size = side_n[L]
    while size > 0 and heap[0][0] <= t:
        at, c, sound_now, _, size = _pop(heap, size)
        side_n[L] = size
        if status[c] == 0:
            if _unsound(split, sound, level_ud, c, sound_now == 0, L, at) < 0:
                return -1
    return 0


@njit(cache=True, inline="always")
def _take_trail(split, child, L, c):
    """Queue nested RBD ``c``'s (level ``child``) changes of whether it is
    down unplanned since it last gave them, on its parent's (level
    ``L``) side (see ``_unplanned._Sound.take``). Returns -1 when out of
    room, else 0."""
    trail_t, trail_ud, trail_n = split[3]
    side, side_n = split[4], split[5]
    heap = (side[0][L], side[1][L], side[2][L], side[3][L])
    size = side_n[L]
    for k in range(trail_n[child]):
        if size == heap[0].size:
            return -1
        size = _push(
            heap, size, trail_t[child, k], c, 1 - trail_ud[child, k], 0
        )
    side_n[L] = size
    trail_n[child] = 0
    return 0


# Where ``upkeep`` keeps the duty plans that change over time (see
# ``_compiled._System.upkeep``): each component's plan (-1 for none) and
# whether its preventive task (1) and its tests (2) are counted in
# operating time; each plan's first knot and number of knots in the knots'
# times, shares and operating times (``_duty.PlannedLife``); and the hours in
# a unit of its clock.
_PLAN_OF, _CLOCKED, _PLAN_FIRST, _PLAN_SIZE = 36, 37, 38, 39
_PLAN_TIMES, _PLAN_SHARES, _PLAN_HOURS, _PLAN_UNIT = 40, 41, 42, 43
# The Markov components (``_compiled._chains``).
_CHAINS = 44
# The shelves of spares in the upkeep.
_SHELVES = 45


@njit(cache=True, inline="always")
def _operating(p, x, upkeep):
    """``PlannedLife.operating``: plan ``p``'s operating time ``D(x)``
    (``x`` itself before 0)."""
    if x <= 0.0:
        return x
    times, shares = upkeep[_PLAN_TIMES], upkeep[_PLAN_SHARES]
    k = upkeep[_PLAN_FIRST][p]
    last = k + upkeep[_PLAN_SIZE][p] - 1
    while k < last and times[k + 1] <= x:
        k += 1
    share = shares[k]
    ran = share * (x - times[k]) if share > 0.0 else 0.0
    return upkeep[_PLAN_HOURS][k] + ran


@njit(cache=True, inline="always")
def _inverse(p, y, upkeep):
    """``PlannedLife.inverse``: the first time plan ``p``'s operating time
    reaches ``y`` (``inf`` if it never does; ``y`` itself before 0)."""
    if not y > 0.0:
        return y
    if y == np.inf:
        return np.inf
    times, hours = upkeep[_PLAN_TIMES], upkeep[_PLAN_HOURS]
    k = upkeep[_PLAN_FIRST][p]
    last = k + upkeep[_PLAN_SIZE][p] - 1
    before = y * (1.0 - ROUNDED)
    while k < last and hours[k + 1] < before:
        k += 1
    share = upkeep[_PLAN_SHARES][k]
    if share == 0.0:
        return np.inf
    at = times[k] + (y - hours[k]) / share
    if k < last:
        at = min(at, times[k + 1])
    # (``_duty._on_the_second``.)
    unit = upkeep[_PLAN_UNIT][p]
    second = np.rint(at * 3600.0 * unit) / 3600.0 / unit
    return second if abs(at - second) <= ROUNDED * at else at


@njit(cache=True, inline="always")
def _after(p, t, x, upkeep):
    """When a clock that runs ``x`` on from ``t`` gets there: ``t + x``,
    or on plan ``p`` (``p >= 0``), ``t + PlannedLife.run_on(t, x)``."""
    if p < 0:
        return t + x
    if x == 0.0:
        return t
    at = _inverse(p, _operating(p, t, upkeep) + x, upkeep)
    return t + max(at - t, 0.0)


@njit(cache=True, inline="always")
def _task_due(r, policy, interval, phase):
    """``_Preventive._due`` under age or block replacement: the first after
    ``r``."""
    if policy == 1:
        return r + interval
    # The next multiple of the interval, from a shutdown's first time (its
    # ``phase``, or below 0 for none).
    r = r * WITHIN
    first = max(phase, 0.0)
    k = np.floor((r - first) / interval) + 1.0
    due = first + k * interval
    if due > r:
        return due
    return first + (k + 1.0) * interval


@njit(cache=True, inline="always")
def _renewal(c, t, maintenance, fail, lives, limit, flat, base):
    """``RepairableRBD._renewal`` for a unit under age or block replacement
    put into service as new at ``t``: its life drawn, and its next event,
    its failure or its maintenance, whichever is due first (a failure at
    the same time first). Returns a status code (a stream's number + 1 if
    it ran out of draws), the event's time and its kind, and when the unit
    fails."""
    policy, interval = maintenance[0][c], maintenance[1][c]
    phase = maintenance[32][c]
    s = fail[c]
    k = lives[c]
    if k >= limit[s]:
        return s + 1, 0.0, _FAIL, 0.0
    lives[c] = k + 1
    # On a duty plan that changes over time, the life is in operating
    # time, run on through the plan (and so is the task, counted in it).
    p = maintenance[_PLAN_OF][c]
    life = flat[base[s] + k]
    if p >= 0:
        life = _after(p, t, life, maintenance) - t
    if p >= 0 and (maintenance[_CLOCKED][c] & 1) != 0:
        # (``PlannedLife.next_due``.)
        y = _task_due(_operating(p, t, maintenance), policy, interval, phase)
        due = _inverse(p, y, maintenance)
        if not due > t * WITHIN:
            y = _task_due(y, policy, interval, phase)
            due = _inverse(p, y, maintenance)
    else:
        due = _task_due(t, policy, interval, phase)
    if t + life <= due * WITHIN:
        return 0, t + life, _FAIL, t + life
    if maintenance[2][c] < 0:
        return 0, due, _PM_IN_PLACE, t + life
    return 0, due, _PM_START, t + life


@njit(cache=True, inline="always")
def _take(k, t, shelves, orders):
    """A demand at ``t`` on shelf ``k``: when its spare is in
    (``_shelves._Stock.take``, with no emergency orders). ``orders`` are the
    arrivals of the last ordinary orders on each shelf, the oldest first, as
    many as its stock, laid round from its first place (``ring``)."""
    _, stock, lead, place = shelves
    arrivals, ring = orders
    if stock[k] == 0:
        return t + lead[k]
    ready = t
    if ring[1, k] < stock[k]:
        at = place[k] + ring[1, k]
        ring[1, k] += 1
    else:
        at = place[k] + ring[0, k]
        ready = max(t, arrivals[at])
        ring[0, k] = (ring[0, k] + 1) % stock[k]
    arrivals[at] = t + lead[k]
    return ready


@njit(cache=True, inline="always")
def _test_due(t, interval, offset):
    """``_Inspection.due``: the first test after ``t``."""
    t = t * WITHIN
    if offset == 0.0:
        k = np.floor(t / interval) + 1.0
        due = k * interval
        if due > t:
            return due
        return (k + 1.0) * interval
    k = np.floor((t - offset) / interval) + 1.0
    due = offset + k * interval
    if due > t:
        return due
    return offset + (k + 1.0) * interval


@njit(cache=True, inline="always")
def _test_finding(t, interval, offset):
    """``_Inspection.finds``: the first test at or after ``t``."""
    first = t / WITHIN
    k = np.ceil((first - offset) / interval)
    due = offset + k * interval
    if not due >= first:
        due = offset + (k + 1.0) * interval
    return max(due, t)


@njit(cache=True, inline="always")
def _full_test(t, partial, interval, offset, per_full):
    """``_Inspection.is_full``: whether the test at ``t`` finds every
    failure (``round`` rounds half to even, as ``np.rint`` does)."""
    if not partial:
        return True
    k = int(np.rint((t - offset) / interval))
    return k % per_full == 0


@njit(cache=True, inline="always")
def _test_clock(c, upkeep):
    """The plan component ``c``'s tests are counted on (-1 for the
    diagram's clock)."""
    p = upkeep[_PLAN_OF][c]
    if p >= 0 and (upkeep[_CLOCKED][c] & 2) != 0:
        return p
    return -1


@njit(cache=True, inline="always")
def _next_test(c, t, upkeep):
    """``_Inspection.due`` of component ``c``: its first test after
    ``t`` (in operating time, and back, on a plan)."""
    interval, offset = upkeep[5], upkeep[6]
    p = _test_clock(c, upkeep)
    if p < 0:
        return _test_due(t, interval[c], offset[c])
    y = _test_due(_operating(p, t, upkeep), interval[c], offset[c])
    due = _inverse(p, y, upkeep)
    if due > t * WITHIN:
        return due
    return _inverse(p, _test_due(y, interval[c], offset[c]), upkeep)


@njit(cache=True, inline="always")
def _finding_test(c, t, upkeep):
    """``_Inspection.finds`` of component ``c``: the test that finds a
    failure at ``t``, the first at or after it (on a plan, the first in
    operating time that falls at or after ``t`` itself)."""
    interval, offset = upkeep[5], upkeep[6]
    p = _test_clock(c, upkeep)
    if p < 0:
        return _test_finding(t, interval[c], offset[c])
    at = _test_finding(_operating(p, t, upkeep), interval[c], offset[c])
    found = _inverse(p, at, upkeep)
    if found * WITHIN >= t:
        return max(found, t)
    return _inverse(p, _test_due(at, interval[c], offset[c]), upkeep)


@njit(cache=True, inline="always")
def _is_full(c, t, upkeep):
    """``_Inspection.is_full`` of component ``c``'s test at ``t``."""
    p = _test_clock(c, upkeep)
    if p >= 0:
        t = _operating(p, t, upkeep)
    return _full_test(
        t, upkeep[8][c], upkeep[5][c], upkeep[6][c], upkeep[9][c]
    )


@njit(cache=True, inline="always")
def _tested_next(c, t, upkeep, pending):
    """``RepairableRBD._inspected_next``: a working unit's next event, its
    hidden failure or its next test, whichever comes first (a failure at
    the same time first)."""
    test_time = upkeep[10]
    failure = pending[c]
    due = _next_test(c, t, upkeep)
    if failure <= due * WITHIN:
        return failure, _FAIL
    if test_time[c] < 0:
        return due, _TEST_UP
    return due, _TEST_DOWN


@njit(cache=True, inline="always")
def _tested_new(c, t, life, upkeep, pending):
    """``RepairableRBD._inspected_renewal``: the first event of a unit put
    into service as new at ``t``, of this ``life``: its failure then if it
    fails at that instant (dead on arrival), with none pending."""
    failure = _after(upkeep[_PLAN_OF][c], t, life, upkeep)
    if failure <= t * WITHIN:
        pending[c] = np.nan
        return t, _FAIL
    pending[c] = failure
    return _tested_next(c, t, upkeep, pending)


@njit(cache=True, inline="always")
def _before(rank, due, order, other_rank, other_due, other_order):
    """Whether a waiting job is started before another (``_Crews``'
    order): of higher priority (lower rank), then due first, then queued
    first."""
    if rank != other_rank:
        return rank < other_rank
    if due != other_due:
        return due < other_due
    return order < other_order


@njit(cache=True, inline="always")
def _wait(queue, size, rank, due, order, c, done, kind):
    """Queue component ``c``'s job, due at ``due`` and ending at ``done``
    (an event of ``kind``) if started at once, until a repair crew is free
    (``_Crews.request``); the queue's new size."""
    ranks, dues, orders, nodes, ends, kinds = queue
    pos = size
    while pos > 0:
        parent = (pos - 1) >> 1
        if not _before(
            rank, due, order, ranks[parent], dues[parent], orders[parent]
        ):
            break
        ranks[pos] = ranks[parent]
        dues[pos] = dues[parent]
        orders[pos] = orders[parent]
        nodes[pos] = nodes[parent]
        ends[pos] = ends[parent]
        kinds[pos] = kinds[parent]
        pos = parent
    ranks[pos] = rank
    dues[pos] = due
    orders[pos] = order
    nodes[pos] = c
    ends[pos] = done
    kinds[pos] = kind
    return size + 1


@njit(cache=True, inline="always")
def _start_waiting(queue, size):
    """The waiting job a free crew starts (``_Crews.release``): its
    component, when it fell due, when and how it ends if started then, and
    the queue's new size."""
    ranks, dues, orders, nodes, ends, kinds = queue
    c0, due0, done0, kind0 = nodes[0], dues[0], ends[0], kinds[0]
    size -= 1
    if size > 0:
        rank, due, order = ranks[size], dues[size], orders[size]
        c, done, kind = nodes[size], ends[size], kinds[size]
        pos = 0
        child = 1
        while child < size:
            right = child + 1
            if right < size and _before(
                ranks[right],
                dues[right],
                orders[right],
                ranks[child],
                dues[child],
                orders[child],
            ):
                child = right
            if not _before(
                ranks[child], dues[child], orders[child], rank, due, order
            ):
                break
            ranks[pos] = ranks[child]
            dues[pos] = dues[child]
            orders[pos] = orders[child]
            nodes[pos] = nodes[child]
            ends[pos] = ends[child]
            kinds[pos] = kinds[child]
            pos = child
            child = 2 * pos + 1
        ranks[pos] = rank
        dues[pos] = due
        orders[pos] = order
        nodes[pos] = c
        ends[pos] = done
        kinds[pos] = kind
    return c0, due0, done0, kind0, size


@njit(cache=True, inline="always")
def _release(
    key, t, t_end, n, crew, holding, queue, pending, plan, heap, size
):
    """``_Crews.release`` and ``RepairableRBD._crew_started``: job ``key``
    (a component's, or ``n`` plus a standby unit's) is done at ``t``, and
    its crew starts the next waiting job, if any, which ends as late as it
    waited: a component's end is queued (a unit off line for a test not
    ageing meanwhile), a unit's repair queued by its group. The heap's new
    size, or -1 if it has no room."""
    holding[key] = 0
    if crew[1] == 0:
        crew[0] += 1
        return size
    w, due, done, kind, waiting = _start_waiting(queue, crew[1])
    crew[1] = waiting
    holding[w] = 1
    wait = t - due
    ends = done + wait
    if w < n:
        if not np.isnan(pending[w]):
            pending[w] = pending[w] + wait
        if ends < t_end:
            if size == heap[0].size:
                return -1
            size = _push(heap, size, ends, w, kind, 0)
        return size
    group_node, group_first, group_count, unit_group, units, groups, tags = (
        plan
    )
    u = w - n
    g = unit_group[u]
    _unit_event(u, g, ends, _UNIT_REPAIRED, units, groups)
    if groups[4][g] < 0 or ends < groups[5][g]:
        return _arm(
            g,
            group_node[g],
            t,
            t_end,
            group_first,
            group_count,
            units,
            groups,
            heap,
            size,
            tags,
        )
    return size


@njit(cache=True, inline="always")
def _draw(s, counter, i, limit, flat, base):
    """The next draw of stream ``s``, the ``counter[i]``-th: 0 and the
    draw, or the stream's code (``s + 1``) if the simulation has none
    left."""
    k = counter[i]
    if k >= limit[s]:
        return s + 1, 0.0
    counter[i] = k + 1
    return 0, flat[base[s] + k]


@njit(cache=True, inline="always")
def _choice(begin, stop, shares, u):
    """``_events._chosen``: which of the moves ``begin`` to ``stop`` the
    uniform ``u`` takes, by their ``shares`` summed up."""
    chosen = begin
    while chosen < stop - 1 and shares[chosen] <= u:
        chosen += 1
    return chosen


@njit(cache=True, inline="always")
def _next_move(c, t, chains, at, counters, limit, flat, base):
    """``_events._MarkovUnit._arm``: Markov component ``c`` is in state
    ``at[0, c]`` from ``t``. Its next state is put in ``at[1, c]``; 0 and
    when it moves there, and the kind of event that is, or a stream's code
    (see ``_draw``). (Its times' and moves' draws are counted as a unit's
    lives and repairs are; ``chains`` is ``_compiled._chains``'.)"""
    rows, states, out, targets, shares = chains
    here = at[0, c]
    if out[here] == 0.0:
        return 0, np.inf, _MOVE_DOWN  # a state it never leaves
    code, u = _draw(rows[c, 1], counters[0], c, limit, flat, base)
    if code != 0:
        return code, 0.0, _MOVE_DOWN
    code, v = _draw(rows[c, 2], counters[1], c, limit, flat, base)
    if code != 0:
        return code, 0.0, _MOVE_DOWN
    there = targets[_choice(states[here, 0], states[here, 1], shares, v)]
    at[1, c] = there
    kind = _MOVE_UP if states[there, 2] else _MOVE_DOWN
    return 0, t + -math.log1p(-u) / out[here], kind


@njit(cache=True, inline="always")
def _unit_event(u, g, time, kind, units, groups):
    """``_StandbyGroup._queue``: unit ``u``'s next event (a unit has one at
    a time; a new one supersedes it), ordered after those of its group
    queued before."""
    times, orders, kinds, valid = units[2], units[3], units[4], units[5]
    order = groups[0]
    times[u] = time
    orders[u] = order[g]
    kinds[u] = kind
    valid[u] = 1
    order[g] += 1


@njit(cache=True, inline="always")
def _group_plan(g, upkeep):
    """The duty plan group ``g``'s units age on (-1 for none)."""
    return upkeep[_PLAN_OF][upkeep[17][g]]


@njit(cache=True, inline="always")
def _operate(u, g, t, units, groups, upkeep):
    """``_StandbyGroup._operate``: unit ``u`` operates from ``t``."""
    life, since, operating = units[0], units[1], units[6]
    operating[u] = 1
    groups[1][g] += 1
    since[u] = t
    fails = _after(_group_plan(g, upkeep), t, life[u], upkeep)
    _unit_event(u, g, fails, _UNIT_FAILS, units, groups)


@njit(cache=True, inline="always")
def _stand_by(u, g, t, dormancy, first, units, groups, upkeep):
    """``_StandbyGroup._wait``: unit ``u`` joins the spares at ``t``."""
    spares_n, spares = groups[2], groups[3]
    spares[first[g] + spares_n[g]] = u
    spares_n[g] += 1
    units[1][u] = t
    if dormancy[g] > 0.0:
        fails = _after(
            _group_plan(g, upkeep), t, units[0][u] / dormancy[g], upkeep
        )
        _unit_event(u, g, fails, _SPARE_FAILS, units, groups)


@njit(cache=True, inline="always")
def _group_next(g, first, count, units):
    """The unit of group ``g`` whose event is next, or -1 if none has one:
    its earliest, at one instant a failure before a repair done
    (``_events._unit_tie``), and of those the first queued."""
    times, orders, kinds, valid = units[2], units[3], units[4], units[5]
    best = -1
    for u in range(first[g], first[g] + count[g]):
        if not valid[u]:
            continue
        if best < 0 or times[u] < times[best]:
            best = u
        elif times[u] == times[best]:
            a, b = kinds[u] == _UNIT_REPAIRED, kinds[best] == _UNIT_REPAIRED
            if (a < b) | ((a == b) & (orders[u] < orders[best])):
                best = u
    return best


@njit(cache=True, inline="always")
def _units_at_one_time(g, first, count, units):
    """``_StandbyGroup._at_one_time``: the events of group ``g``'s units
    within ``ROUNDED`` of its earliest put at the last of their times."""
    times, valid = units[2], units[5]
    earliest = np.inf
    for u in range(first[g], first[g] + count[g]):
        if valid[u] and times[u] < earliest:
            earliest = times[u]
    last = earliest
    for u in range(first[g], first[g] + count[g]):
        if valid[u] and last < times[u] <= earliest * WITHIN:
            last = times[u]
    if last > earliest:
        for u in range(first[g], first[g] + count[g]):
            if valid[u] and times[u] <= last:
                times[u] = last


@njit(cache=True, inline="always")
def _arm(g, c, now, t_end, first, count, units, groups, heap, size, tags):
    """``_StandbyGroup._arm``: queue group ``g``'s next event in the heap,
    as node ``c``'s, under a new tag (an earlier entry there is left, and
    skipped), not before ``now``; none if it falls at or after the end. The
    heap's new size, or -1 if it has no room."""
    _units_at_one_time(g, first, count, units)
    best = _group_next(g, first, count, units)
    entry_tag, entry_time = groups[4], groups[5]
    if best < 0 or units[2][best] >= t_end:
        entry_tag[g] = -1
        return size
    if size == heap[0].size:
        return -1
    tags[0] += 1
    entry_tag[g] = tags[0]
    time = max(units[2][best], now)
    entry_time[g] = time
    # Ranked at its instant as its unit's event (see _events._EventQueue).
    kind = _GROUP_UP if units[4][best] == _UNIT_REPAIRED else _GROUP
    return _push(heap, size, time, c, kind, tags[0])


@njit(cache=True, inline="always")
def _up_kind(kind):
    """Whether an event of ``kind`` leaves its component up."""
    return (
        kind == _RESTORE
        or kind == _PM_END
        or kind == _PM_IN_PLACE
        or kind == _TEST_UP
    )


@njit(cache=True, inline="always")
def _level_view(L, state):
    """Nested RBD (level) ``L``'s heap and repair crews (its free crews,
    which components hold one and the jobs waiting), from ``state``."""
    heaps, crew2, holding, queue2 = state[3], state[5], state[7], state[6]
    heap = (heaps[0][L], heaps[1][L], heaps[2][L], heaps[3][L])
    queue = (
        queue2[0][L],
        queue2[1][L],
        queue2[2][L],
        queue2[3][L],
        queue2[4][L],
        queue2[5][L],
    )
    return heap, (crew2[L], holding, queue)


@njit(cache=True)
def _simulate(todo, lo, hi, first, t_end, system, kept, draws, out, upkeep):
    """Simulations ``todo[lo:hi]`` (each into row ``r - first``). Whether
    the system, and each nested RBD, works is kept up to date as
    components change (``kept``, see ``_compiled._kept``). ``upkeep`` is
    the components' preventive maintenance and inspections, the repair
    crews, the standby groups and the nested RBDs (see
    ``_compiled._System.upkeep``): the components of nested RBDs come after
    the system's own, each nested RBD a level with its own heap and crews.
    One loop takes every level's events, the system's to the end and a
    nested RBD's to its next change (as ``RepairableRBD.next_event``) when
    that is wanted where it is a component: a component's events, a
    standby group's and the crews' are written once, whatever their
    level."""
    (
        start,
        active,
        fail,
        repair,
        slot_start,
        slot_end,
        slot_category,
        slot_stream,
        slot_value,
        cost_index,
        has_rate,
        rate,
        has_costs,
        system_rate,
        initial_up,
    ) = system
    flat, offsets, rows, first_block, columns = draws
    (
        uptime_out,
        node_out,
        counts_out,
        system_out,
        change_count,
        change_times,
        change_deltas,
        cost_out,
        category_out,
        node_cost_out,
        status_out,
        cap_start,
        cap_count,
        cap_times,
        cap_masks,
        rec_start,
        rec_count,
        rec_times,
        rec_which,
        rec_planned,
        change_cause,
        change_index,
        change_planned,
        unplanned_out,
        used_count,
        used_times,
        used_shelf,
    ) = out
    # The system's own components, and every level's.
    n = node_out.shape[1]
    n_all = start.size
    streams = columns.size
    room = change_times.shape[1]
    base = np.empty(streams, np.int64)
    limit = np.empty(streams, np.int64)
    status = np.empty(n_all, np.int8)
    lives = np.empty(n_all, np.int64)
    repairs = np.empty(n_all, np.int64)
    charged = np.empty(slot_category.size, np.int64)
    # The components' preventive maintenance and inspections (#155).
    policy, _, duration, pm_charge, pm_amount = upkeep[:5]
    (
        tested,
        test_offset,
        coverage,
        partial,
        per_full,
        test_time,
        test_draw,
        test_charge,
        test_amount,
    ) = upkeep[5:14]
    # The repair crews (-1 for as many as needed) and each component's rank
    # in their queue, and which components hold one, the jobs waiting for
    # one (see ``_wait``) and how many were ever queued.
    level_crews, rank = upkeep[14], upkeep[15]
    # The standby groups (#155; see ``_compiled._System.upkeep``).
    (
        group_of,
        group_node,
        group_first,
        group_count,
        group_k,
        dormancy,
        switching,
        switch,
        unit_fail,
        unit_repair,
        unit_group,
    ) = upkeep[16:27]
    # The Markov components (see ``_next_move``), and each one's state and
    # next state.
    chains = upkeep[_CHAINS]
    chain = chains[0]
    at = np.empty((2, n_all), np.int64)
    # The nested RBDs: each nested node's level, each level's components,
    # and the nested levels, innermost first.
    level_start, level_stop = upkeep[29], upkeep[30]
    # Each component's duty plan that changes over time (-1 for none).
    plan_of = upkeep[_PLAN_OF]
    child_level = upkeep[27]
    levels = level_start.size
    # The shelves of spares (see ``_shelves``): the one each component draws
    # on (-1 for none), and each one's stock and lead time; its orders; and
    # when the spare taken for a component's task put off is in (nan with
    # none), and when each unit with a task is due to fail.
    shelves = upkeep[_SHELVES]
    shelf_of = shelves[0]
    shelving = shelves[1].size > 0
    orders = (
        np.empty(shelves[1].sum()),
        np.empty((2, shelves[1].size), np.int64),
    )
    spare_at = np.empty(n_all)
    ends = np.empty(n_all)
    used_room = used_times.shape[1]
    # Planned against unplanned downtime (see ``_unplanned``), for a
    # diagram that takes planned outages: each level's structure on the
    # components that have not failed (kept up to date as ``kept`` is),
    # whether each level is followed for its parent, each component that
    # has not failed, each level down unplanned, a nested RBD's changes of
    # that for its parent (its trail) and on its parent's side (a heap a
    # level), whether a nested RBD's next change down is unplanned, and the
    # system's last time down unplanned and its time down unplanned.
    split_on = upkeep[33]
    tracking = upkeep[34]
    kept_f = upkeep[35]
    sides = levels if split_on else 0
    m = unit_fail.size
    # Each unit's life left (as of when it last started operating or
    # waiting), that time, its next event's time, order and kind and
    # whether it has one, whether it operates, and its draws of lives and
    # of repairs.
    units = (
        np.empty(m),
        np.empty(m),
        np.empty(m),
        np.empty(m, np.int64),
        np.empty(m, np.int8),
        np.empty(m, np.int8),
        np.empty(m, np.int8),
        np.empty(m, np.int64),
        np.empty(m, np.int64),
    )
    # Each group's events queued so far, units operating, spares (in the
    # order they joined, from the group's first unit's place), entry in
    # the heap (its tag, -1 for none, and time) and draws of switches; and
    # the last tag given.
    g_count = group_count.size
    groups = (
        np.empty(g_count, np.int64),
        np.empty(g_count, np.int64),
        np.empty(g_count, np.int64),
        np.empty(m, np.int64),
        np.empty(g_count, np.int64),
        np.empty(g_count),
        np.empty(g_count, np.int64),
    )
    tags = np.zeros(1, np.int64)
    # Each level's free crews, jobs waiting and jobs ever queued; which
    # components (and units) hold a crew; and each level's jobs waiting
    # (see ``_wait``).
    crew2 = np.empty((levels, 3), np.int64)
    holding = np.empty(n_all + m, np.int8)
    queue2 = (
        np.empty((levels, n_all + m)),
        np.empty((levels, n_all + m)),
        np.empty((levels, n_all + m), np.int64),
        np.empty((levels, n_all + m), np.int64),
        np.empty((levels, n_all + m)),
        np.empty((levels, n_all + m), np.int8),
    )
    maintained = np.empty(n_all, np.int64)
    pm_charged = np.empty(n_all, np.int64)
    # Each unit with hidden failures: when it is due to fail (NaN once it
    # has failed), and its draws of test times, of tests' finding and of
    # inspection charges.
    pending = np.empty(n_all)
    timed = np.empty(n_all, np.int64)
    finding = np.empty(n_all, np.int64)
    test_charged = np.empty(n_all, np.int64)
    counters = (lives, repairs, maintained, timed, finding)
    standby = (
        group_node,
        group_first,
        group_count,
        group_k,
        dormancy,
        switching,
        switch,
        unit_fail,
        unit_repair,
        unit_group,
        units,
        groups,
        tags,
    )
    # Each level's heap: one event a component, and room for standby
    # groups' superseded entries (with the room for the system's changes,
    # which grows when either runs out).
    widest = 0
    for level in range(levels):
        widest = max(widest, level_stop[level] - level_start[level])
    cap = widest + 1 + room
    heaps = (
        np.empty((levels, cap)),
        np.empty((levels, cap), np.int64),
        np.empty((levels, cap), np.int8),
        np.empty((levels, cap), np.int64),
    )
    sizes = np.zeros(levels, np.int64)
    # The instant whose events each level is taking.
    instants = np.empty(levels)
    # Each level's system state; and the levels stepping to their next
    # change (see ``_advance``): their stack, the nested node whose event
    # each is taking, and whether that event changed it, to what, when and
    # if planned.
    level_up = np.empty(levels, np.int8)
    stack = np.empty(levels, np.int64)
    cursor = np.empty(levels, np.int64)
    awaiting = np.empty(levels, np.int64)
    pending_change = (
        np.zeros(levels, np.int8),
        np.zeros(levels, np.int8),
        np.zeros(levels),
        np.zeros(levels, np.int8),
    )
    shared = (
        status,
        counters,
        pending,
        heaps,
        sizes,
        crew2,
        queue2,
        holding,
        standby,
        level_up,
        stack,
        awaiting,
        pending_change,
    )
    plan = (
        group_node,
        group_first,
        group_count,
        unit_group,
        units,
        groups,
        tags,
    )
    changed_, new_, time_, planned_ = pending_change
    # Whether the run follows the system's capacity (#155): the components
    # up at the start, as bits, and each change of a component's state, its
    # time and the components up after it (see ``trace_capacity``).
    tracing = cap_times.shape[1] > 0
    traced_room = cap_times.shape[1]
    # Whether the run records its histories (#157; see
    # ``RepairableRBD.simulate_timelines``): each component's state at the
    # start, each change of one (its time, the component and whether it is
    # a planned change down), and, for each change of the system's, the
    # component whose change made it, which of that one's changes it was,
    # and whether it was planned. A simulation that runs out of room for
    # its components' changes ends with code -2, to be run again with more.
    recording = rec_times.shape[1] > 0
    recorded_room = rec_times.shape[1]
    last = np.empty(n)
    up_at = np.empty(n)
    down_at = np.empty(n)
    seen = np.zeros(n, np.int64)
    value0, count0, down0, working0 = kept[12:16]
    value = np.empty(value0.size, np.int8)
    count = np.empty(count0.size, np.int32)
    down = np.empty(down0.size, np.int32)
    working = np.empty(levels, np.int64)
    value_f0, count_f0, down_f0, working_f0 = kept_f[12:16]
    state_f = (
        np.empty(value_f0.size, np.int8),
        np.empty(count_f0.size, np.int32),
        np.empty(down_f0.size, np.int32),
        np.empty(levels, np.int64),
    )
    sound = np.empty(n_all, np.int8)
    level_ud = np.zeros(levels, np.int8)
    nested_failed = np.zeros(n_all, np.int8)
    acc = np.zeros(2)
    trail = (
        np.empty((sides, room + 1)),
        np.empty((sides, room + 1), np.int8),
        np.zeros(sides, np.int64),
    )
    side = (
        np.empty((sides, room + 1)),
        np.empty((sides, room + 1), np.int64),
        np.empty((sides, room + 1), np.int8),
        np.empty((sides, room + 1), np.int64),
    )
    side_n = np.zeros(sides, np.int64)
    split = (kept_f, state_f, tracking, trail, side, side_n, acc)
    for i in range(lo, hi):
        r = todo[i]
        row = r - first
        # Where this simulation's draws are: its column of each stream.
        for s in range(streams):
            width = columns[s]
            block = r // width - first_block[s]
            limit[s] = rows[s, block]
            base[s] = offsets[s, block] + (r % width) * limit[s]
        node_out[row] = 0.0
        counts_out[row] = 0
        category_out[row] = 0.0
        node_cost_out[row] = 0.0
        status[:] = start
        value[:] = value0
        count[:] = count0
        down[:] = down0
        working[:] = working0
        lives[:] = 0
        repairs[:] = 0
        charged[:] = 0
        maintained[:] = 0
        pm_charged[:] = 0
        pending[:] = np.nan
        timed[:] = 0
        finding[:] = 0
        test_charged[:] = 0
        for level in range(levels):
            crew2[level, 0] = level_crews[level]
            crew2[level, 1] = 0
            crew2[level, 2] = 0
        holding[:] = 0
        sizes[:] = 0
        level_up[:] = 1
        awaiting[:] = -1
        pending_change[0][:] = 0
        units[5][:] = 0
        units[6][:] = 0
        units[7][:] = 0
        units[8][:] = 0
        groups[0][:] = 0
        groups[1][:] = 0
        groups[2][:] = 0
        groups[4][:] = -1
        groups[6][:] = 0
        tags[0] = 0
        orders[1][:] = 0
        spare_at[:] = np.nan
        asked_n = 0
        last[:] = 0.0
        up_at[:] = 0.0
        down_at[:] = 0.0
        cursor[:] = -1
        cursor[0] = 0
        if split_on:
            state_f[0][:] = value_f0
            state_f[1][:] = count_f0
            state_f[2][:] = down_f0
            state_f[3][:] = working_f0
            sound[:] = start
            for level in range(levels):
                level_ud[level] = 1 - _level_works(
                    kept_f, state_f[0], state_f[3], level
                )
            nested_failed[:] = 0
            trail[2][:] = 0
            side_n[:] = 0
            acc[0] = 0.0
            acc[1] = 0.0
        # The system's tallies: whether it works and as of when (every
        # level's structure kept up to date as components change, see
        # ``_compiled._kept``); and its capacity trace's and histories'
        # records.
        up = initial_up
        system_up = 0.0
        system_down = 0.0
        since = 0.0
        failures = 0
        restorations = 0
        planned_n = 0
        changes = 0
        rep_cost = 0.0
        traced = 0
        traced_n = 0
        recorded_n = 0
        # The levels' events, the system's (level 0) to the end: each level
        # starts when its node does, and a nested RBD whose next change is
        # wanted takes its events to it, its level stacked on the one
        # waiting for it (numba's cache keeps no recursive functions).
        code = 0
        instants[:] = -1.0
        time_[:] = 0.0
        stack[0] = 0
        depth = 1
        returned = False
        rt = 0.0
        rs = 0
        rp = False
        L = 0
        heap, (crew, _, queue) = _level_view(L, shared)
        while depth > 0:
            if stack[depth - 1] != L:
                L = stack[depth - 1]
                heap, (crew, _, queue) = _level_view(L, shared)
            limited = level_crews[L] >= 0
            size = sizes[L]
            if returned:
                # The change of the nested RBD whose event L was taking: its
                # next event, queued; and L's own change, if that event made
                # one.
                returned = False
                c = awaiting[L]
                awaiting[L] = -1
                if split_on:
                    # Whether its change is unplanned, and its changes of
                    # that since it last gave them (see _unplanned).
                    nested_failed[c] = level_ud[child_level[c]]
                    if _take_trail(split, child_level[c], L, c) < 0:
                        code = -1
                        break
                # (Not before the event taken: see _event_loop._follow_up.)
                rt = max(rt, time_[L])
                if rt < t_end:
                    if size == heap[0].size:
                        code = -1
                        break
                    if rs:
                        kind_next = _RESTORE
                    elif rp:
                        kind_next = _PM_START
                    else:
                        kind_next = _FAIL
                    size = _push(heap, size, rt, c, kind_next, 0)
                    sizes[L] = size
                if changed_[L]:
                    changed_[L] = 0
                    level_up[L] = new_[L]
                    rt = time_[L]
                    rs = new_[L]
                    rp = planned_[L] != 0
                    depth -= 1
                    returned = True
                    continue
            if cursor[L] >= 0:
                # Level L starts from new (RepairableRBD.
                # initialize_event_queue): each component's first event, in
                # order -- a nested RBD's first change, once its own level has
                # started and taken its events to it -- then its standby
                # groups'.
                while cursor[L] < level_stop[L]:
                    c = cursor[L]
                    cursor[L] = c + 1
                    if not active[c] or group_of[c] >= 0:
                        continue
                    child = child_level[c]
                    if child >= 0:
                        awaiting[L] = c
                        cursor[child] = level_start[child]
                        stack[depth] = child
                        depth += 1
                        break
                    # Its failure, maintenance or test, or its first move.
                    if chain[c, 0] >= 0:
                        begin = chain[c, 4]
                        if chain[c, 3] >= 0:
                            # Its one draw of a state at 0.
                            begin = _choice(
                                begin,
                                chain[c, 5],
                                chains[4],
                                flat[base[chain[c, 3]]],
                            )
                        at[0, c] = chains[3][begin]
                        code, t, kind = _next_move(
                            c, 0.0, chains, at, counters, limit, flat, base
                        )
                    elif policy[c]:
                        code, t, kind, ends[c] = _renewal(
                            c, 0.0, upkeep, fail, lives, limit, flat, base
                        )
                    else:
                        code, t = _draw(fail[c], lives, c, limit, flat, base)
                        kind = _FAIL
                        if code == 0 and tested[c] > 0.0:
                            t, kind = _tested_new(c, 0.0, t, upkeep, pending)
                        elif plan_of[c] >= 0:
                            t = _after(plan_of[c], 0.0, t, upkeep)
                    if code != 0:
                        break
                    if t < t_end:
                        size = _push(heap, size, t, c, kind, 0)
                sizes[L] = size
                if code != 0:
                    break
                if stack[depth - 1] != L:
                    continue  # a nested RBD starts first
                for c in range(level_start[L], level_stop[L]):
                    g = group_of[c]
                    if g < 0:
                        continue
                    # Its units, new, the first k operating, and its first
                    # event (``_StandbyGroup.__init__``).
                    for u in range(
                        group_first[g], group_first[g] + group_count[g]
                    ):
                        code, life = _draw(
                            unit_fail[u], units[7], u, limit, flat, base
                        )
                        if code != 0:
                            break
                        units[0][u] = life
                        if u - group_first[g] < group_k[g]:
                            _operate(u, g, 0.0, units, groups, upkeep)
                        else:
                            _stand_by(
                                u,
                                g,
                                0.0,
                                dormancy,
                                group_first,
                                units,
                                groups,
                                upkeep,
                            )
                    if code != 0:
                        break
                    size = _arm(
                        g,
                        c,
                        0.0,
                        t_end,
                        group_first,
                        group_count,
                        units,
                        groups,
                        heap,
                        size,
                        tags,
                    )
                    if size < 0:
                        code = -1
                        break
                if code != 0:
                    break
                sizes[L] = size
                cursor[L] = -1
                if L == 0:
                    # The system's tallies start.
                    if tracing:
                        for c in range(n):
                            if status[c]:
                                traced |= 1 << c
                            if chain[c, 6] >= 0:
                                traced |= (at[0, c] - chain[c, 0]) << chain[
                                    c, 6
                                ]
                        cap_start[row] = traced
                    if recording:
                        for c in range(n):
                            rec_start[row, c] = status[c]
                            seen[c] = 0
                else:
                    # Its system's state, which is its node's where it is a
                    # component.
                    level_up[L] = _level_works(kept, value, working, L)
                    status[awaiting[stack[depth - 2]]] = level_up[L]
                continue
            if size == 0:
                # No change before the end: its queue is used up (its
                # nested RBDs' changes all taken).
                if split_on and L > 0:
                    if (
                        _catch_up(split, sound, level_ud, status, L, np.inf)
                        < 0
                    ):
                        code = -1
                        break
                rt = t_end
                rs = level_up[L]
                rp = False
                depth -= 1
                returned = True
                continue
            t, c, kind_now, tag_now, size = _pop(heap, size)
            if t != instants[L]:
                # A new instant (see _events._EventQueue).
                if size > 0 and heap[0][0] <= t * WITHIN:
                    t, c, kind_now, tag_now, size = _at_one_time(
                        heap, size, t, c, kind_now, tag_now
                    )
                instants[L] = t
                if t >= t_end / WITHIN:
                    # At the end of the window, so outside it.
                    sizes[L] = 0
                    continue
            sizes[L] = size
            if split_on and split[5][L] > 0:
                # Its nested RBDs' failures up to now (see _unplanned).
                if _catch_up(split, sound, level_ud, status, L, t) < 0:
                    code = -1
                    break
            if (
                shelving
                and shelf_of[c] >= 0
                and (kind_now == _PM_START or kind_now == _PM_IN_PLACE)
            ):
                # A task takes a spare, and with the shelf empty is put off
                # until it is in (_event_loop._put_off): the unit runs on,
                # and should it fail first, the failure takes that spare.
                ready = spare_at[c]
                if np.isnan(ready):
                    if asked_n == used_room:
                        code = -3
                        break
                    used_times[row, asked_n] = t
                    used_shelf[row, asked_n] = shelf_of[c]
                    asked_n += 1
                    ready = _take(shelf_of[c], t, shelves, orders)
                spare_at[c] = np.nan
                if ready > t:
                    spare_at[c] = ready
                    kind_next = kind_now
                    if ends[c] < ready:
                        ready = ends[c]
                        kind_next = _FAIL
                    if ready < t_end:
                        # (In the place of the event just taken.)
                        size = _push(heap, size, ready, c, kind_next, 0)
                        sizes[L] = size
                    continue
            grouped = kind_now >= _GROUP
            broken = False
            if not grouped:
                up_now = _up_kind(kind_now)
            elif kind_now >= _MOVE_DOWN:
                # A Markov component's move (_events._MarkovUnit.advance),
                # charged as a repair if it fails; its next move queued.
                if tracing and L == 0 and chain[c, 6] >= 0:
                    # The capacity trace's record (_CapacityTrace.moved).
                    traced ^= (
                        (at[0, c] - chain[c, 0]) ^ (at[1, c] - chain[c, 0])
                    ) << chain[c, 6]
                    if traced_n == traced_room:
                        code = -1
                        break
                    cap_times[row, traced_n] = t
                    cap_masks[row, traced_n] = traced
                    traced_n += 1
                at[0, c] = at[1, c]
                code, t_next, kind_next = _next_move(
                    c, t, chains, at, counters, limit, flat, base
                )
                if code != 0:
                    break
                if t_next < t_end:
                    if size == heap[0].size:
                        code = -1
                        break
                    size = _push(heap, size, t_next, c, kind_next, 0)
                    sizes[L] = size
                up_now = kind_now == _MOVE_UP
                broken = status[c] == 1 and not up_now
            else:
                # A standby group's own event (RepairableRBD._StandbyGroup.
                # advance): a unit failure, charged as a repair, or a repair's
                # end; its next event queued.
                g = group_of[c]
                if tag_now != groups[4][g]:
                    continue  # superseded by an earlier one
                groups[4][g] = -1
                u = _group_next(g, group_first, group_count, units)
                units[5][u] = 0
                unit_kind = units[4][u]
                if unit_kind == _UNIT_REPAIRED:
                    if limited:
                        size = _release(
                            n_all + u,
                            t,
                            t_end,
                            n_all,
                            crew,
                            holding,
                            queue,
                            pending,
                            plan,
                            heap,
                            size,
                        )
                        sizes[L] = size
                        if size < 0:
                            code = -1
                            break
                    code, life = _draw(
                        unit_fail[u], units[7], u, limit, flat, base
                    )
                    if code != 0:
                        break
                    units[0][u] = life
                    if groups[1][g] < group_k[g]:
                        _operate(u, g, t, units, groups, upkeep)
                    else:
                        _stand_by(
                            u,
                            g,
                            t,
                            dormancy,
                            group_first,
                            units,
                            groups,
                            upkeep,
                        )
                else:
                    if unit_kind == _SPARE_FAILS:
                        # Out of the spares.
                        j = group_first[g]
                        while groups[3][j] != u:
                            j += 1
                        end = group_first[g] + groups[2][g] - 1
                        while j < end:
                            groups[3][j] = groups[3][j + 1]
                            j += 1
                        groups[2][g] -= 1
                    else:
                        units[6][u] = 0
                        groups[1][g] -= 1
                    broken = True
                    # Its repair, drawn now: a job for a crew.
                    code, span = _draw(
                        unit_repair[u], units[8], u, limit, flat, base
                    )
                    if code != 0:
                        break
                    if not limited or crew[0] > 0:
                        if limited:
                            crew[0] -= 1
                            holding[n_all + u] = 1
                        _unit_event(
                            u, g, t + span, _UNIT_REPAIRED, units, groups
                        )
                    else:
                        crew[1] = _wait(
                            queue,
                            crew[1],
                            rank[n_all + u],
                            t,
                            crew[2],
                            n_all + u,
                            t + span,
                            _UNIT_JOB,
                        )
                        crew[2] += 1
                    if unit_kind == _UNIT_FAILS and groups[2][g] > 0:
                        # The spare that has waited longest is switched in, if
                        # the switch works.
                        spare = groups[3][group_first[g]]
                        switched = switching[g] >= 1.0
                        if not switched and switching[g] > 0.0:
                            code, uniform = _draw(
                                switch[g], groups[6], g, limit, flat, base
                            )
                            if code != 0:
                                break
                            switched = uniform < switching[g]
                        if switched:
                            end = group_first[g] + groups[2][g] - 1
                            for j in range(group_first[g], end):
                                groups[3][j] = groups[3][j + 1]
                            groups[2][g] -= 1
                            # It has used up its life at the dormant rate
                            # so far (all of it, at most).
                            units[5][spare] = 0
                            p = _group_plan(g, upkeep)
                            if p < 0:
                                ran = t - units[1][spare]
                            else:
                                ran = _operating(p, t, upkeep) - _operating(
                                    p, units[1][spare], upkeep
                                )
                            used = dormancy[g] * ran
                            units[0][spare] = max(units[0][spare] - used, 0.0)
                            _operate(spare, g, t, units, groups, upkeep)
                size = _arm(
                    g,
                    c,
                    t,
                    t_end,
                    group_first,
                    group_count,
                    units,
                    groups,
                    heap,
                    size,
                    tags,
                )
                sizes[L] = size
                if size < 0:
                    code = -1
                    break
                up_now = groups[1][g] == group_k[g]
            state_now = 1 if up_now else 0
            changed = False
            new = 0
            planned = False
            if L == 0:
                # The system's own component: its tallies.
                if broken:
                    # A standby unit's failure, charged as a repair, and
                    # recording, counted as one, whether its group fails or
                    # not.
                    if recording:
                        if recorded_n == recorded_room:
                            code = -2
                            break
                        rec_times[row, recorded_n] = t
                        rec_which[row, recorded_n] = c
                        rec_planned[row, recorded_n] = (
                            TALLY_KEPT | TALLY_CORRECTIVE
                        )
                        recorded_n += 1
                    for q in range(slot_start[c], slot_end[c]):
                        s = slot_stream[q]
                        if s >= 0:
                            code, charge = _draw(
                                s, charged, q, limit, flat, base
                            )
                            if code != 0:
                                break
                        else:
                            charge = slot_value[q]
                        rep_cost += charge
                        category_out[row, slot_category[q]] += charge
                        node_cost_out[row, cost_index[c]] += charge
                    if code != 0:
                        break
                if grouped and state_now == status[c]:
                    continue
                if (
                    not grouped
                    and kind_now >= _PM_START
                    and state_now == status[c]
                ):
                    # No change of state: maintenance in zero time of a
                    # working unit (renewed in place), a test in zero time
                    # of a working unit, or a test of a failed one, which
                    # finds its failure (charged its repair now) or misses
                    # it. Recording, the event is counted
                    # (``_events.TALLY_*``) as a record that changes
                    # nothing.
                    if recording:
                        if recorded_n == recorded_room:
                            code = -2
                            break
                        if kind_now <= _PM_IN_PLACE:
                            kept_as = TALLY_PREVENTIVE
                        elif not up_now and kind_now != _TEST_MISSED:
                            kept_as = TALLY_TEST | TALLY_CORRECTIVE
                        else:
                            kept_as = TALLY_TEST
                        rec_times[row, recorded_n] = t
                        rec_which[row, recorded_n] = c
                        rec_planned[row, recorded_n] = TALLY_KEPT | kept_as
                        recorded_n += 1
                    if kind_now <= _PM_IN_PLACE:
                        q = pm_charge[c]
                        if q > -2:
                            if q == -1:
                                charge = pm_amount[c]
                            else:
                                code, charge = _draw(
                                    q, pm_charged, c, limit, flat, base
                                )
                                if code != 0:
                                    break
                            rep_cost += charge
                            category_out[row, 2] += charge
                            node_cost_out[row, cost_index[c]] += charge
                    else:
                        q = test_charge[c]
                        if q > -2:
                            if q == -1:
                                charge = test_amount[c]
                            else:
                                code, charge = _draw(
                                    q, test_charged, c, limit, flat, base
                                )
                                if code != 0:
                                    break
                            rep_cost += charge
                            category_out[row, 3] += charge
                            node_cost_out[row, cost_index[c]] += charge
                        if not up_now and kind_now != _TEST_MISSED:
                            # The failure found: its corrective charges,
                            # summed and then added, as the Python loop adds
                            # them.
                            found_cost = 0.0
                            for q in range(slot_start[c], slot_end[c]):
                                s = slot_stream[q]
                                if s >= 0:
                                    code, charge = _draw(
                                        s, charged, q, limit, flat, base
                                    )
                                    if code != 0:
                                        break
                                else:
                                    charge = slot_value[q]
                                category_out[row, slot_category[q]] += charge
                                node_cost_out[row, cost_index[c]] += charge
                                found_cost += charge
                            if code != 0:
                                break
                            rep_cost += found_cost
                else:
                    if up:
                        system_up_t = system_up + (t - since)
                        system_down_t = system_down
                    else:
                        system_up_t = system_up
                        system_down_t = system_down + (t - since)
                    if status[c]:
                        node_out[row, c, 0] += t - last[c]
                        node_out[row, c, 1] += system_up_t - up_at[c]
                    else:
                        node_out[row, c, 2] += system_down_t - down_at[c]
                    last[c] = t
                    up_at[c] = system_up_t
                    down_at[c] = system_down_t
                    status[c] = state_now
                    _keep(kept, value, count, down, working, c, state_now)
                    if tracing and chain[c, 6] < 0:
                        # The capacity trace's record (_CapacityTrace.change).
                        if state_now:
                            traced |= 1 << c
                        else:
                            traced &= ~(1 << c)
                        if traced_n == traced_room:
                            code = -1
                            break
                        cap_times[row, traced_n] = t
                        cap_masks[row, traced_n] = traced
                        traced_n += 1
                    if recording:
                        if recorded_n == recorded_room:
                            code = -2
                            break
                        rec_times[row, recorded_n] = t
                        rec_which[row, recorded_n] = c
                        # A change down is counted (``_events.TALLY_*``):
                        # maintenance or a test off line, planned, or a
                        # failure, a corrective action at once unless a
                        # test is to find it, or it was a standby unit's
                        # (above).
                        if state_now:
                            change_as = 0
                        elif kind_now == _PM_START:
                            change_as = TALLY_PLANNED | TALLY_PREVENTIVE
                        elif kind_now == _TEST_DOWN:
                            change_as = TALLY_PLANNED | TALLY_TEST
                        elif grouped or tested[c] > 0.0:
                            change_as = TALLY_FAILURE
                        else:
                            change_as = TALLY_FAILURE | TALLY_CORRECTIVE
                        rec_planned[row, recorded_n] = change_as
                        recorded_n += 1
                        seen[c] += 1
                    if state_now:
                        counts_out[row, 2, c] += 1
                    elif kind_now == _PM_START:
                        # A planned outage: charged the preventive cost.
                        q = pm_charge[c]
                        if q > -2:
                            if q == -1:
                                charge = pm_amount[c]
                            else:
                                code, charge = _draw(
                                    q, pm_charged, c, limit, flat, base
                                )
                                if code != 0:
                                    break
                            rep_cost += charge
                            category_out[row, 2] += charge
                            node_cost_out[row, cost_index[c]] += charge
                    elif kind_now == _TEST_DOWN:
                        # A test that takes a working unit off line.
                        q = test_charge[c]
                        if q > -2:
                            if q == -1:
                                charge = test_amount[c]
                            else:
                                code, charge = _draw(
                                    q, test_charged, c, limit, flat, base
                                )
                                if code != 0:
                                    break
                            rep_cost += charge
                            category_out[row, 3] += charge
                            node_cost_out[row, cost_index[c]] += charge
                    else:
                        counts_out[row, 0, c] += 1
                        # A hidden failure is charged when a test finds it, a
                        # standby group's at each unit's.
                        if tested[c] == 0.0 and not grouped:
                            for q in range(slot_start[c], slot_end[c]):
                                s = slot_stream[q]
                                if s >= 0:
                                    code, charge = _draw(
                                        s, charged, q, limit, flat, base
                                    )
                                    if code != 0:
                                        break
                                else:
                                    charge = slot_value[q]
                                rep_cost += charge
                                category_out[row, slot_category[q]] += charge
                                node_cost_out[row, cost_index[c]] += charge
                            if code != 0:
                                break
                    works = _level_works(kept, value, working, 0)
                    if state_now != up and works != up:
                        system_up = system_up_t
                        system_down = system_down_t
                        since = t
                        up = 1 - up
                        if changes == room:
                            code = -1
                            break
                        change_times[row, changes] = t
                        if recording:
                            change_cause[row, changes] = c
                            change_index[row, changes] = seen[c] - 1
                            change_planned[row, changes] = 0
                        if up:
                            change_deltas[row, changes] = 1
                            restorations += 1
                            counts_out[row, 3, c] += 1
                        else:
                            change_deltas[row, changes] = -1
                            if _PM_START <= kind_now <= _TEST_MISSED:
                                planned_n += 1
                                if recording:
                                    change_planned[row, changes] = 1
                            else:
                                failures += 1
                                counts_out[row, 1, c] += 1
                        changes += 1
                    if split_on:
                        # Failed, or down for planned work (see
                        # _unplanned): a nested RBD as its change says.
                        if state_now:
                            failed = False
                        elif child_level[c] >= 0:
                            failed = nested_failed[c] == 1
                        else:
                            failed = (
                                kind_now != _PM_START
                                and kind_now != _TEST_DOWN
                            )
                        if (
                            _unsound(split, sound, level_ud, c, failed, 0, t)
                            < 0
                        ):
                            code = -1
                            break
            else:
                # A nested RBD's component: whether its system changes.
                if grouped and state_now == status[c]:
                    continue
                if state_now != status[c]:
                    # (An event of no change, maintenance in zero time say,
                    # leaves the structure as it is.)
                    status[c] = state_now
                    _keep(kept, value, count, down, working, c, state_now)
                    if split_on:
                        if state_now:
                            failed = False
                        elif child_level[c] >= 0:
                            failed = nested_failed[c] == 1
                        else:
                            failed = (
                                kind_now != _PM_START
                                and kind_now != _TEST_DOWN
                            )
                        if (
                            _unsound(split, sound, level_ud, c, failed, L, t)
                            < 0
                        ):
                            code = -1
                            break
                new = level_up[L]
                if state_now != level_up[L]:
                    new = _level_works(kept, value, working, L)
                    changed = new != level_up[L]
                planned = (
                    changed
                    and new == 0
                    and _PM_START <= kind_now <= _TEST_MISSED
                )
            child = child_level[c]
            if child >= 0:
                # A nested RBD's next change, from its own events (no crew
                # works on a nested RBD), once it has taken them.
                awaiting[L] = c
                changed_[L] = 1 if changed else 0
                new_[L] = new
                time_[L] = t
                planned_[L] = 1 if planned else 0
                stack[depth] = child
                depth += 1
                continue
            if not grouped:
                # The component's next event (RepairableRBD._follow_up); a
                # group has queued its own.
                if tested[c] > 0.0:
                    # A unit with hidden failures (RepairableRBD.
                    # _inspected_follow_up).
                    if kind_now == _FAIL:
                        # Failed, unseen: found by the first test at or
                        # after its failure (of a unit dead on arrival,
                        # after it), unless that one can miss it and does.
                        if np.isnan(pending[c]):
                            t_next = _next_test(c, t, upkeep)
                        else:
                            t_next = _finding_test(c, t, upkeep)
                        pending[c] = np.nan
                        kind_next = _TEST_DOWN
                        if not _is_full(c, t_next, upkeep):
                            code, uniform = _draw(
                                test_draw[c], finding, c, limit, flat, base
                            )
                            if code != 0:
                                break
                            if not uniform < coverage[c]:
                                kind_next = _TEST_MISSED
                    elif kind_now == _TEST_MISSED:
                        # Missed: so is the next test, unless it is a full one.
                        t_next = _next_test(c, t, upkeep)
                        kind_next = _TEST_MISSED
                        if _is_full(c, t_next, upkeep):
                            kind_next = _TEST_DOWN
                    elif kind_now == _TEST_UP:
                        t_next, kind_next = _tested_next(c, t, upkeep, pending)
                    elif kind_now == _TEST_DOWN:
                        # A test that takes time: of a failed unit,
                        # repaired once it is done; of a working one, off
                        # line (and not ageing) until then.
                        span = 0.0
                        if test_time[c] >= 0:
                            code, span = _draw(
                                test_time[c], timed, c, limit, flat, base
                            )
                            if code != 0:
                                break
                        if np.isnan(pending[c]):
                            code, took = _draw(
                                repair[c], repairs, c, limit, flat, base
                            )
                            if code != 0:
                                break
                            t_next = t + span + took
                            kind_next = _RESTORE
                        else:
                            pending[c] = pending[c] + span
                            t_next = t + span
                            kind_next = _TEST_UP
                    else:
                        # Repaired: as new, from t.
                        code, life = _draw(
                            fail[c], lives, c, limit, flat, base
                        )
                        if code != 0:
                            break
                        t_next, kind_next = _tested_new(
                            c, t, life, upkeep, pending
                        )
                elif kind_now == _FAIL:
                    code, took = _draw(
                        repair[c], repairs, c, limit, flat, base
                    )
                    if code != 0:
                        break
                    t_next = t + took
                    kind_next = _RESTORE
                    if shelving and shelf_of[c] >= 0:
                        # Its repair starts once its spare is in: the one
                        # already taken for its task, or one taken now.
                        ready = spare_at[c]
                        spare_at[c] = np.nan
                        if np.isnan(ready):
                            if asked_n == used_room:
                                code = -3
                                break
                            used_times[row, asked_n] = t
                            used_shelf[row, asked_n] = shelf_of[c]
                            asked_n += 1
                            ready = _take(shelf_of[c], t, shelves, orders)
                        if ready > t:
                            t_next = t_next + (ready - t)
                elif kind_now == _PM_START:
                    code, took = _draw(
                        duration[c], maintained, c, limit, flat, base
                    )
                    if code != 0:
                        break
                    t_next = t + took
                    kind_next = _PM_END
                elif policy[c]:
                    code, t_next, kind_next, ends[c] = _renewal(
                        c, t, upkeep, fail, lives, limit, flat, base
                    )
                    if code != 0:
                        break
                else:
                    code, life = _draw(fail[c], lives, c, limit, flat, base)
                    if code != 0:
                        break
                    t_next = _after(plan_of[c], t, life, upkeep)
                    kind_next = _FAIL
                waits = False
                if limited:
                    # The repair crews (RepairableRBD._crew_follow_up).
                    if up_now:
                        if holding[c]:
                            # Its job done, its crew starts the next waiting
                            # one, if any.
                            size = _release(
                                c,
                                t,
                                t_end,
                                n_all,
                                crew,
                                holding,
                                queue,
                                pending,
                                plan,
                                heap,
                                size,
                            )
                            sizes[L] = size
                            if size < 0:
                                code = -1
                                break
                    elif _up_kind(kind_next):
                        # A job falls due: started by a free crew, or waiting.
                        if crew[0] > 0:
                            crew[0] -= 1
                            holding[c] = 1
                        else:
                            crew[1] = _wait(
                                queue,
                                crew[1],
                                rank[c],
                                t,
                                crew[2],
                                c,
                                t_next,
                                kind_next,
                            )
                            crew[2] += 1
                            waits = True
                if not waits and t_next < t_end:
                    if size == heap[0].size:
                        code = -1
                        break
                    size = _push(heap, size, t_next, c, kind_next, 0)
                    sizes[L] = size
            if changed:
                level_up[L] = new
                rt = t
                rs = new
                rp = planned
                depth -= 1
                returned = True
        if code == 0 and split_on:
            # The system's nested RBDs' last failures, and its time down
            # unplanned to the end (see _unplanned._Sound.close).
            if _catch_up(split, sound, level_ud, status, 0, np.inf) < 0:
                code = -1
            elif level_ud[0]:
                acc[1] += t_end - acc[0]
        status_out[row] = code
        if code != 0:
            continue
        unplanned_out[row] = acc[1]
        # The system's tallies, to the end.
        if up:
            system_up += t_end - since
        else:
            system_down += t_end - since
        for c in range(n):
            if status[c]:
                node_out[row, c, 0] += t_end - last[c]
                node_out[row, c, 1] += system_up - up_at[c]
            else:
                node_out[row, c, 2] += system_down - down_at[c]
        for c in range(n):
            if has_rate[c]:
                charge = rate[c] * (t_end - node_out[row, c, 0])
                rep_cost += charge
                category_out[row, 4] += charge
                node_cost_out[row, cost_index[c]] += charge
        if has_costs:
            charge = system_rate * (t_end - system_up)
            rep_cost += charge
            category_out[row, 5] += charge
        uptime_out[row] = system_up
        cost_out[row] = rep_cost
        system_out[row, 0] = failures
        system_out[row, 1] = restorations
        system_out[row, 2] = planned_n
        change_count[row] = changes
        cap_count[row] = traced_n
        used_count[row] = asked_n
        if recording:
            rec_count[row] = recorded_n


@njit(cache=True)
def trace_capacity(
    starts, counts, times, masks, visited, indices, t_end, table
):
    """``_CapacityTrace`` for each simulation of a batch, from its record:
    the components up at its start (``starts``, as bits), and the time of
    each change of a component's state and the components up after it
    (``masks``). Each set of components up is one of ``visited``, in the
    state of ``table`` that ``indices`` gives: each state's expected finite
    capacity, whether it can be unlimited, the fraction of the demand it
    delivers, and its levels (as indices into the run's) and their
    chances, from the first of each in ``levels`` and ``chances``.

    With ``_CapacityTrace``'s arithmetic, in its order: the changes of the
    expected capacity (times and changes, the start's included, none of
    them 0), the changes of whether it can be unlimited (likewise), the
    time spent at each level, grouped by level (from ``offsets[k]`` to
    ``offsets[k + 1]`` for level ``k``), and each simulation's fraction of
    the demand delivered. ``starts`` and ``masks`` are overwritten with the
    states."""
    mean, unlimited, delivered, first, length, levels, chances = table
    # The states, and how many times are spent at each level (a first pass,
    # so that each level's times can be put together).
    distinct = 0
    for q in range(levels.size):
        distinct = max(distinct, levels[q] + 1)
    met = np.zeros(distinct, np.int64)
    records = 0
    for i in range(starts.size):
        state = indices[np.searchsorted(visited, starts[i])]
        starts[i] = state
        since = 0.0
        for j in range(counts[i] + 1):
            if j < counts[i]:
                time = times[i, j]
                new = indices[np.searchsorted(visited, masks[i, j])]
                masks[i, j] = new
            else:
                time = t_end
                new = state
            if time - since > 0.0:
                for q in range(first[state], first[state] + length[state]):
                    met[levels[q]] += 1
            since = time
            state = new
        records += counts[i] + 1
    offsets = np.zeros(met.size + 1, np.int64)
    for k in range(met.size):
        offsets[k + 1] = offsets[k] + met[k]
    spent = np.empty(offsets[-1])
    filled = offsets[:-1].copy()
    change_times = np.empty(records)
    change_steps = np.empty(records)
    free_times = np.empty(records)
    free_steps = np.empty(records, np.int64)
    share = np.empty(starts.size)
    made = 0
    freed = 0
    for i in range(starts.size):
        state = starts[i]
        since = 0.0
        total = 0.0
        if mean[state] != 0.0:
            change_times[made] = 0.0
            change_steps[made] = mean[state]
            made += 1
        if unlimited[state] != 0:
            free_times[freed] = 0.0
            free_steps[freed] = unlimited[state]
            freed += 1
        for j in range(counts[i] + 1):
            if j < counts[i]:
                time = times[i, j]
                new = masks[i, j]
            else:
                time = t_end
                new = -1
            span = time - since
            if span > 0.0:
                for q in range(first[state], first[state] + length[state]):
                    k = levels[q]
                    spent[filled[k]] = chances[q] * span
                    filled[k] += 1
                total += delivered[state] * span
            since = time
            if new >= 0:
                step = mean[new] - mean[state]
                limitless = unlimited[new] - unlimited[state]
                if step != 0.0:
                    change_times[made] = time
                    change_steps[made] = step
                    made += 1
                if limitless != 0:
                    free_times[freed] = time
                    free_steps[freed] = limitless
                    freed += 1
                state = new
        share[i] = total / t_end
    return (
        change_times[:made],
        change_steps[:made],
        free_times[:freed],
        free_steps[:freed],
        spent,
        offsets,
        share,
    )


@njit(cache=True)
def group_records(counts, times, which, flags, m, wanted, kept):
    """The records of a batch's simulations (row ``row``'s first
    ``counts[row]`` of ``times``, ``which`` and ``flags``, in the order
    they happened) with any of the bits ``wanted`` in their flags (any
    record for -1), those that change nothing (``TALLY_KEPT``) only if
    ``kept``, by component: component ``c``'s are ``bounds[c]`` to
    ``bounds[c + 1]`` of the times and flags returned, simulation
    ``row``'s from ``offsets[c, row]`` to ``offsets[c, row + 1]`` of those,
    in the order they happened."""
    rows = counts.size
    per = np.zeros((m, rows + 1), np.int64)
    for row in range(rows):
        for k in range(counts[row]):
            if _taken(flags[row, k], wanted, kept):
                per[which[row, k], row + 1] += 1
    bounds = np.zeros(m + 1, np.int64)
    for c in range(m):
        for row in range(rows):
            per[c, row + 1] += per[c, row]
        bounds[c + 1] = bounds[c] + per[c, rows]
    out_times = np.empty(bounds[m])
    out_flags = np.empty(bounds[m], np.int8)
    filled = per[:, :rows].copy()
    for row in range(rows):
        for k in range(counts[row]):
            if not _taken(flags[row, k], wanted, kept):
                continue
            c = which[row, k]
            at = bounds[c] + filled[c, row]
            out_times[at] = times[row, k]
            out_flags[at] = flags[row, k]
            filled[c, row] += 1
    return bounds, per, out_times, out_flags


@njit(cache=True, inline="always")
def _taken(flag, wanted, kept):
    """Whether a record of ``flag`` is one ``group_records`` takes."""
    if not kept and flag & TALLY_KEPT:
        return False
    return wanted < 0 or (flag & wanted) != 0


def changes_and_counted(counts, times, which, flags, m):
    """A batch's records (see ``group_records``) as the components'
    changes (their times and whether each is a planned change down) and
    their counted events (``_timeline_runs.Block.counted``)."""
    bounds, offsets, at, made = group_records(
        counts, times, which, flags, m, -1, False
    )
    counted = group_records(
        counts, times, which, flags, m, TALLY_COUNTED, True
    )
    return (
        (bounds, offsets, at, (made & TALLY_PLANNED) != 0),
        counted[:3] + ((counted[3] & TALLY_COUNTED).astype(np.int8),),
    )


@njit(cache=True, nogil=True)
def run_serial(todo, first, t_end, system, kept, draws, out, upkeep):
    """Simulations ``todo``, one after another (without holding the GIL,
    so that threads can run several at once)."""
    _simulate(
        todo,
        0,
        todo.size,
        first,
        t_end,
        system,
        kept,
        draws,
        out,
        upkeep,
    )


def run_parallel(
    pool,
    todo,
    first,
    t_end,
    system,
    kept,
    draws,
    out,
    chunks,
    upkeep,
):
    """Simulations ``todo``, in ``chunks`` pieces on the threads of
    ``pool``: the one compiled loop of ``run_serial``, which numba
    compiles once (a loop over ``prange`` would be compiled again, as
    long). Each simulation writes its own row, so the pieces run in any
    order."""
    m = todo.size
    pieces = [
        pool.submit(
            run_serial,
            todo[j * m // chunks : (j + 1) * m // chunks],
            first,
            t_end,
            system,
            kept,
            draws,
            out,
            upkeep,
        )
        for j in range(chunks)
    ]
    for piece in pieces:
        piece.result()


def threads(jobs) -> int:
    """The threads a run with ``n_jobs`` resolved to ``jobs`` uses (numba's
    own limit at most)."""
    if jobs is None or jobs <= 1:
        return 1
    return int(min(jobs, numba.config.NUMBA_NUM_THREADS))


def used() -> bool:
    """Whether the loop has been compiled (or loaded) in this process."""
    return bool(run_serial.signatures)


def cached() -> bool:
    """Whether numba's cache on disk holds what a run compiles (the
    loop, ``run_serial``, and what makes histories and capacities of its
    records, ``group_records`` and ``trace_capacity``) for this machine,
    this numba and this source, so that loading them takes a fraction of
    a second rather than the minutes compiling the loop does.

    numba has no public query for it, so each dispatcher's own cache is
    asked as the dispatcher asks it before compiling (names of numba's
    that are not public: ``Dispatcher._cache`` and its index): an entry
    of the index (which numba keeps by its version and the source's
    time stamp) whose key is the one numba would look up now (this
    processor, this bytecode) and whose data file is there. False
    whatever goes wrong in asking: numba does not have those names, or
    an index cannot be read (unpickling one can raise anything, an
    ``ImportError`` for a module it names included). This is a probe of
    another package's private parts, and any failure of it means the
    same thing: the loop is taken as not compiled yet."""
    try:
        return all(
            _in_cache(compiled)
            for compiled in (run_serial, group_records, trace_capacity)
        )
    except Exception:  # see above: any failure is "not known to be there"
        return False


def _in_cache(compiled) -> bool:
    """Whether numba's cache on disk holds an entry of ``compiled`` (a
    dispatcher) that it would load now (see ``cached``)."""
    cache = compiled._cache
    index = cache._cache_file._load_index()
    codegen = compiled.targetctx.codegen()
    return any(
        key == cache._index_key(key[0], codegen)
        and os.path.exists(os.path.join(cache.cache_path, name))
        for key, name in index.items()
    )
