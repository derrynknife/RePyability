"""A hidden failure tested at given times, over a window from the device's
age (UC-53 and UC-125 of this package's ``README.md``).

``failure_finding`` gives the long run of one even interval. Here the
tests are at any times, the device starts working at an age, and the
answer is over a window: the chance each test finds the device failed,
the time it is failed, the demands that meet it failed, and what the
plan costs.

**The model.** The device is working, at an age since it was last made
new, or failed without anyone knowing. A test of a working device leaves
its age; one that finds it failed makes it new, in no time. Demands come
at a rate ``d`` (a Poisson process, independent of the device), and one
that meets the device failed costs the consequence; with
``demands_reveal`` it also shows the failure, which is repaired as new
then.

**How it is worked out.** ``A(t)``, the chance the device is working at
``t``, is the sum over the times it was made new of the chance of that
and of surviving since::

    A(t) = R(age + t) / R(age)
           + sum_{tests t_k < t} q_k R(t - t_k)
           + d integral_0^t U(s) R(t - s) ds,     U = 1 - A,

with ``q_k = U(t_k)`` just before the test (what it finds; with a
``coverage`` below 1, the chance of a failure a test can see, which is
followed beside ``U``), and the last
term only where demands reveal. Without it ``A`` is exact at any time
(a sum over the tests so far; and ``U`` until the first test is the
life's own chance of having failed). With it, this is a Volterra equation
of the second kind, solved on a grid of each stretch between tests by the
trapezoid rule. Either way the integrals of ``U`` are the trapezoid
rule's on that grid, the whole worked out at one grid and at twice as
fine, and every number taken from the two by Richardson's step (``fine +
(fine - coarse) / 3``, the trapezoid's error falling four-fold) where
both have it, the coarse grid's points. The difference of the two
is the precision given, and the grid is halved until that is within the
tolerance, or as close as the work limit allows (``_two_grids``, the one
driver of the dated models worked out on a grid).

Just after a test, or the end of a life's offset, ``U`` starts from
nothing, as any power of the time since: no curve through the points of a
grid follows it there. So the grid has a point wherever a device put in at
the start or at a test can first fail, and at each time that the numbers
are read at (``_edges``). Only what is discounted as it comes is read
between its points as well (``_Solved.failed_time``).

**A test that takes time** takes the device off line for it: the device
does not age then, no demand can show a failure, and one the test finds is
repaired when it is over. So all of the above runs on the clock the device
ages on, the window's less the tests' own time, and is read on the
window's (``_OffLine``, ``_Tested``); a test's own time is down time
besides.
"""

import math
from bisect import bisect
from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Literal, Optional, Tuple

import numpy as np

from repyability.rbd._common import _cdf_from, _cdf_values
from repyability.rbd._model_utils import reached
from repyability.rbd._point_availability import _guaranteed
from repyability.rbd.results import _ResultMapping
from repyability.utils import checks
from repyability.utils.own_models import owns_models
from repyability.utils.roots import last_within
from repyability.utils.vectors import dot, just_after, just_before

from ._decisions import (
    _check_protective,
    _coverage,
    _prices,
    _survival_at,
)
from ._two_grids import (
    PERIOD,
    STEPS,
    TOLERANCE,
    extrapolated,
    period_gap,
    refined,
)

#: The most tests in a window: the work grows with their square.
MAX_TESTS = 2000
#: The least steps after a test, or from when a device can first fail, to
#: the next edge of the grid.
_LEAST = 2
#: How many nodes' survival values are worked out in one call.
_ROWS = 64
_TINY = float(np.finfo(float).tiny)
#: What of a survival value is nothing beside the chances of being failed,
#: which are the rounding of 1 out: well under it.
_NOTHING = 1e-20


@dataclass(frozen=True)
class _Pass:
    """The device's chance of being failed on one grid: at the nodes of
    each stretch between tests (a test's time is the end of one stretch,
    before the test, and the start of the next, after it)."""

    left: np.ndarray  # each step's start and end, and the values there
    right: np.ndarray
    down_left: np.ndarray
    down_right: np.ndarray
    cum_left: np.ndarray  # the failed time to each step's start and end
    cum_right: np.ndarray
    found: np.ndarray  # the chance each test finds the device failed
    nodes: np.ndarray
    weights: np.ndarray
    down: np.ndarray
    stretch: np.ndarray  # which stretch each node is in, from 0


def _solve(
    first: Callable,
    survival: Callable,
    settled: Tuple[float, float],
    dead: float,
    tests: np.ndarray,
    edges: np.ndarray,
    counts: np.ndarray,
    reveal: float,
    coverage: float,
) -> _Pass:
    """One grid's pass: ``counts`` steps between each two of ``edges``, the
    ``tests`` among them. ``first`` is the chance that the device in at the
    start has failed by a time; ``survival`` a new one's of an age, which past
    the first of ``settled`` is the second, whatever the age (those of its
    units that never fail), and ``dead`` that it is dead on arrival;
    ``reveal`` the rate at which a failed device is shown and repaired (the
    demand rate, or 0), and ``coverage`` the share of failures a test can
    see."""
    inside = tests[tests < edges[-1]]
    # Each piece starts at the node the last one ends at, but after a test,
    # which has a node of its own (as the start has).
    new = np.isin(edges[:-1], np.append(0.0, inside))
    stretch = np.repeat(np.cumsum(new) - 1, counts + new)
    nodes = np.concatenate(
        [
            np.linspace(a, b, n + 1)[0 if starts else 1 :]
            for a, b, n, starts in zip(edges[:-1], edges[1:], counts, new)
        ]
    )
    begins = np.diff(stretch, prepend=-1) > 0
    step = np.where(begins, 0.0, np.diff(nodes, prepend=0.0))
    weights = 0.5 * (step + np.append(step[1:], 0.0))
    alone = first(nodes)
    down = np.zeros(nodes.size)
    # The chance of being failed with a failure a test can see: each
    # failure is of that kind with the chance ``coverage``, a test makes
    # it new, and a demand shows either kind. With every failure seen it
    # is the chance of being failed itself.
    seen = np.zeros(nodes.size)
    mass = np.zeros(inside.size)  # the chance of being made new at a test
    flow = np.zeros(nodes.size)  # weights x the rate of being made new
    for i in range(nodes.size):
        m = int(stretch[i])
        value = float(alone[i])
        row = i % _ROWS
        if row == 0:
            # The chance that a device put in at each test, and at each
            # node, before these nodes survives to them.
            at = nodes[i : i + _ROWS, None]
            # Those put in so long ago that no more will fail are counted
            # together.
            tested = int(stretch[i : i + _ROWS][-1])
            long_ago = nodes[i] - settled[0]
            t, j = (np.searchsorted(x, long_ago) for x in (inside, nodes))
            old = settled[1] * float(mass[:t].sum() + flow[:j].sum())
            if tested:
                of_tests = survival(np.maximum(at - inside[t:tested], 0.0))
            if reveal > 0.0 and i + at.size > 1:
                before = nodes[j : i + at.size - 1]
                of_nodes = survival(np.maximum(at - before, 0.0))
        value -= old
        if m > 0:
            value -= dot(mass[t:m], of_tests[row, : m - t])
        if reveal > 0.0 and i > 0:
            value -= dot(flow[j:i], of_nodes[row, : i - j])
            # This node's own half step of the integral.
            value /= 1.0 + 0.5 * reveal * step[i] * (1.0 - dead)
        down[i] = min(max(value, 0.0), 1.0)
        # Just after a test (or at the start) the device is working, or a
        # new one dead on arrival.
        put_in_dead = dead * mass[m - 1] if m > 0 else 0.0
        if begins[i] and coverage == 1.0:
            down[i] = put_in_dead
        if coverage == 1.0:
            # Every failure is seen: the chance of being failed itself.
            seen[i] = down[i]
        elif begins[i]:
            seen[i] = coverage * put_in_dead
        else:
            # The failures in the step (the rise in the chance of being
            # failed, and what demands showed), a share of them seen,
            # less what demands showed of the seen ones: trapezoids.
            kept = 0.5 * reveal * step[i]
            failing = down[i] - down[i - 1] + kept * (down[i] + down[i - 1])
            seen[i] = (
                seen[i - 1] * (1.0 - kept) + coverage * max(failing, 0.0)
            ) / (1.0 + kept)
            seen[i] = min(seen[i], down[i])
        flow[i] = reveal * weights[i] * down[i]
        if i + 1 < nodes.size and begins[i + 1]:
            mass[m] = seen[i]
    inner = np.flatnonzero(stretch[:-1] == stretch[1:])
    areas = 0.5 * (nodes[inner + 1] - nodes[inner])
    areas = areas * (down[inner] + down[inner + 1])
    cum = np.concatenate([[0.0], np.cumsum(areas)])
    found = mass
    if tests.size > inside.size:  # a test at the window's end
        found = np.append(mass, seen[-1])
    return _Pass(
        left=nodes[inner],
        right=nodes[inner + 1],
        down_left=down[inner],
        down_right=down[inner + 1],
        cum_left=cum[:-1],
        cum_right=cum[1:],
        found=found,
        nodes=nodes,
        weights=weights,
        down=down,
        stretch=stretch,
    )


@dataclass(frozen=True)
class _Solved:
    """A device's hidden failures over a window, from two grids."""

    window: float
    tests: np.ndarray
    fine: Optional[_Pass]
    coarse: Optional[_Pass]
    dead: float = 0.0  # the chance that a new one is dead on arrival

    def _both(self, of: Callable[[_Pass], np.ndarray]) -> np.ndarray:
        assert self.fine is not None and self.coarse is not None
        return extrapolated(of(self.fine), of(self.coarse))

    @property
    def found(self) -> np.ndarray:
        """The chance each test finds the device failed."""
        if self.fine is None:
            return np.zeros(self.tests.size)
        # Richardson's step can go below 0 (or past 1) where a find is
        # all but nothing (or certain) on one grid. Each grid's find is
        # from 0 to 1, so the step is then moved by at most a third of
        # their difference, within the precision given (``found_error``).
        return np.clip(self._both(lambda p: p.found), 0.0, 1.0)

    def _step(self, times: np.ndarray, side: Literal["left", "right"]):
        """The coarse step each of ``times`` is in (``side``: which of
        the two at a node), and how far into it, from 0 to 1."""
        assert self.coarse is not None
        left, right = self.coarse.left, self.coarse.right
        k = np.searchsorted(left, times, side=side) - 1
        k = np.clip(k, 0, left.size - 1)
        return k, np.clip((times - left[k]) / (right[k] - left[k]), 0.0, 1.0)

    @cached_property
    def _down(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The chance of being failed at each coarse step's start, middle
        and end: Richardson's step at its two ends, where both grids have
        it, and at its middle, the fine grid's own node, the mean of
        their two corrections."""
        assert self.fine is not None and self.coarse is not None
        first, last = self.fine.down_left[::2], self.fine.down_right[1::2]
        start = extrapolated(first, self.coarse.down_left)
        end = extrapolated(last, self.coarse.down_right)
        middle = self.fine.down_right[::2]
        middle = middle + 0.5 * ((start - first) + (end - last))
        return start, middle, end

    def unavailability(
        self, times, side: Literal["left", "right"] = "left"
    ) -> np.ndarray:
        """The chance the device is failed at each of ``times`` (just
        before a test at a test's time, or with ``side="right"`` just
        after): the parabola through each coarse
        step's three chances. It may leave 0 to 1 where they bend sharply
        (a new device's first step, or the one it can first fail in): the
        chance never does, so the nearest value from 0 to 1 is nearer
        it."""
        times = np.clip(np.asarray(times, float), 0.0, self.window)
        if self.fine is None:
            return np.zeros(times.shape)
        k, s = self._step(times, side)
        start, middle, end = (chance[k] for chance in self._down)
        down = (1.0 - s) * (1.0 - 2.0 * s) * start
        down += 4.0 * s * (1.0 - s) * middle + s * (2.0 * s - 1.0) * end
        if side == "right" and self.window in self.tests[-1:]:
            # (No step follows a test at the end: it leaves what it misses
            # and those put in dead on arrival.)
            repaired = (1.0 - self.dead) * self.found[-1]
            down = np.where(times == self.window, down - repaired, down)
        return np.clip(down, 0.0, 1.0)

    def failed_time(self, times) -> np.ndarray:
        """The expected time failed from 0 to each of ``times``:
        Richardson's step at the coarse steps' ends, where both grids
        have it, and between them the integral of the parabola that
        ``unavailability`` reads (the cubic through the two with the
        chances there as slopes: what the step gives a coarse step is
        that parabola's whole integral, Simpson's rule).

        Neither the time failed nor the time working falls: the slopes
        are kept within three times the step's mean chance of each, which
        a cubic never falls under (Fritsch and Carlson's condition). They
        are within it but where the chance bends sharply, as above."""
        times = np.clip(np.asarray(times, float), 0.0, self.window)
        if self.fine is None or self.coarse is None:
            return np.zeros(times.shape)
        k, s = self._step(times, "right")
        width = self.coarse.right[k] - self.coarse.left[k]
        before, after = (
            extrapolated(fine, coarse)[k]
            for fine, coarse in (
                (self.fine.cum_left[::2], self.coarse.cum_left),
                (self.fine.cum_right[1::2], self.coarse.cum_right),
            )
        )
        mean = (after - before) / width
        least = np.maximum(3.0 * mean - 2.0, 0.0)
        most = np.minimum(3.0 * mean, 1.0)
        start, _, end = (chance[k] for chance in self._down)
        return (
            (2 * s**3 - 3 * s**2 + 1) * before
            + (s**3 - 2 * s**2 + s) * width * np.clip(start, least, most)
            + (3 * s**2 - 2 * s**3) * after
            + (s**3 - s**2) * width * np.clip(end, least, most)
        )

    def discounted_failed_time(
        self, rate: float, behind: Optional[np.ndarray] = None
    ) -> float:
        """The integral of the chance of being failed, discounted at
        ``rate`` a unit of time. ``behind`` is how far, in each stretch
        between tests, the clock here is behind the one that money is
        discounted on."""
        if self.fine is None:
            return 0.0

        def discounted(p: _Pass) -> np.ndarray:
            at = p.nodes if behind is None else p.nodes + behind[p.stretch]
            return np.array(dot(p.weights * np.exp(-rate * at), p.down))

        return float(self._both(discounted))

    @property
    def time_error(self) -> float:
        """How far the failed time over the window can be out."""
        if self.fine is None or self.coarse is None:
            return 0.0
        return float(abs(self.fine.cum_right[-1] - self.coarse.cum_right[-1]))

    @property
    def period_error(self) -> float:
        """How far the failed time in any period of the window can be
        out."""
        if self.fine is None or self.coarse is None:
            return 0.0
        # At the start, where both are 0, and at each coarse step's end.
        fine = np.append(0.0, self.fine.cum_right[1::2])
        return period_gap(fine, np.append(0.0, self.coarse.cum_right))

    @property
    def found_error(self) -> float:
        """How far the failures found, in all, can be out."""
        if self.fine is None or self.coarse is None:
            return 0.0
        return float(np.abs(self.fine.found - self.coarse.found).sum())


def _edges(
    first: Callable, model, tests: np.ndarray, window: float, marks
) -> Tuple[np.ndarray, np.ndarray]:
    """The ends of the grid's pieces, and the least steps in each: the
    window's, the tests, the times a device can first fail at (its life's
    offset after it is put in), and those the numbers are read at
    (``marks``)."""

    def offset(cdf: Callable) -> float:
        dead, times = cdf(np.zeros(1)), np.array([_TINY, window])
        return _guaranteed(lambda x: cdf(x) - dead, (), times)

    put_in = np.append(0.0, tests[tests < window])
    new = offset(lambda x: _cdf_values(model, x))
    can_fail = np.append(offset(first), put_in[1:] + new)
    edges = [*put_in.tolist(), window]
    # One as good as at another needs no point of its own, and leaves no
    # room for steps between the two.
    room = 1e-9 * window
    for time in (*can_fail.tolist(), *np.ravel(marks).tolist()):
        i = bisect(edges, time)
        if i < len(edges) and edges[i - 1] + room < time < edges[i] - room:
            edges.insert(i, time)
    starts = np.isin(edges[:-1], np.append(put_in, can_fail))
    return np.array(edges), np.where(starts, _LEAST, 1)


def _hidden(
    model,
    age: float,
    tests: np.ndarray,
    window: float,
    reveal: float,
    tolerance: float = TOLERANCE,
    coverage: float = 1.0,
    marks=(),
) -> _Solved:
    """The device's hidden failures over ``window`` from ``age``, tested
    at ``tests`` (distinct, increasing, in ``(0, window]``), a failed
    device shown and repaired at the rate ``reveal`` (0: only tests find
    it), a test seeing a share ``coverage`` of the failures (the rest
    wait for a demand to show them). ``marks`` are the times that its
    numbers are to be read at: each is on the grid."""
    tests = np.asarray(tests, float)
    if not window > 0.0:
        return _Solved(float(window), tests, None, None)
    if tests.size > MAX_TESTS:
        raise NotImplementedError(
            f"{tests.size} tests in the window: at most {MAX_TESTS} are "
            "worked out (the work grows with their square). Value a "
            "shorter window, or, for one even interval in the long run, "
            "use failure_finding."
        )

    def survival(times) -> np.ndarray:
        return _survival_at(model, times)

    if not reached(survival(np.array([age]))):
        raise ValueError(
            f"The device has no chance of reaching age={age:g}: give "
            "the age of a working device."
        )
    first = _cdf_from(model, age)
    dead = float(_cdf_values(model, np.zeros(1))[0])
    never = float(survival(np.array([window]))[0])
    settled = last_within(
        lambda x: survival(np.array([x]))[0] - never > _NOTHING, 0.0, window
    )
    edges, least = _edges(first, model, tests, window, marks)
    counts = np.ceil(np.diff(edges) / (window / STEPS)).astype(int)

    def work(steps: np.ndarray) -> float:
        nodes = float(steps.sum() + tests.size + 1)
        return nodes * tests.size + (0.5 * nodes**2 if reveal > 0.0 else 0.0)

    def close(fine: _Pass, coarse: _Pass) -> bool:
        solved = _Solved(float(window), tests, fine, coarse, dead)
        total = float(solved.failed_time(np.array([window]))[0])
        return (
            solved.time_error <= tolerance * total
            and solved.found_error <= tolerance * float(solved.found.sum())
            and solved.period_error <= max(tolerance, PERIOD) * total
        )

    fine, coarse = refined(
        lambda steps: _solve(
            first,
            survival,
            (settled, never),
            dead,
            tests,
            edges,
            steps,
            reveal,
            coverage,
        ),
        np.maximum(counts, least),
        close,
        work,
    )
    return _Solved(float(window), tests, fine, coarse, dead)


class _OffLine:
    """Tests that take the device off line for ``duration`` of its time,
    from each of ``tests`` (increasing), over a ``window``: the clock it
    ages on is the window's less the tests' time before."""

    def __init__(self, tests: np.ndarray, duration: float, window: float):
        if duration > 0.0 and np.any(np.diff(tests) < duration):
            raise ValueError(
                "Two tests are closer than a test's duration "
                f"({duration:g}): a test must be over before the next."
            )
        self.tests, self.duration, self.window = tests, duration, window

    def testing(self, times) -> np.ndarray:
        """The time spent in tests from 0 to each of ``times``."""
        times = np.asarray(times, float)
        if self.duration == 0.0 or not self.tests.size:
            return np.zeros(times.shape)
        spent = np.clip(times[..., None] - self.tests, 0.0, self.duration)
        return spent.sum(axis=-1)

    def each_in_window(self) -> np.ndarray:
        """Each test's time off line inside the window."""
        return np.clip(self.window - self.tests, 0.0, self.duration)

    def under(self, times) -> np.ndarray:
        """Whether a test is under way at each of ``times``: from just
        after it starts to its end."""
        since = np.asarray(times, float)[..., None] - self.tests
        return np.any((since > 0.0) & (since <= self.duration), axis=-1)

    def aged(self, times) -> np.ndarray:
        """``times`` on the clock the device ages on."""
        return np.asarray(times, float) - self.testing(times)

    @property
    def end(self) -> float:
        """The window's end on the clock the device ages on: the last
        test's start where that test is not over by then."""
        last = self.tests[-1:]
        if not np.any(last + self.duration >= self.window):
            last = np.array([self.window])
        return float(self.aged(last)[0])


class _Tested:
    """A device tested over a window: its hidden failures (``_Solved``, on
    the clock it ages on) and its tests' time off line, read at the
    window's own times."""

    def __init__(self, hidden: _Solved, off: _OffLine):
        self.hidden, self.off = hidden, off
        self.time_error = hidden.time_error
        self.period_error = hidden.period_error
        self.found_error = hidden.found_error

    @cached_property
    def found(self) -> np.ndarray:
        """The chance each test finds a failure: none at the window's
        start, when the device is working."""
        found = np.zeros(self.off.tests.size)
        found[self.off.tests > 0.0] = self.hidden.found
        return found

    def failed_time(self, times) -> np.ndarray:
        """The expected time failed, outside the tests, from 0 to each of
        ``times``."""
        return self.hidden.failed_time(self.off.aged(times))

    def down_time(self, times) -> np.ndarray:
        """The expected time failed or under test, from 0 to each of
        ``times``."""
        return self.failed_time(times) + self.off.testing(times)

    def unavailability(self, times) -> np.ndarray:
        """The chance the device cannot act at each of ``times``: that it
        is failed (just before a test, at a test's time), or 1 while it is
        tested."""
        failed = self.hidden.unavailability(self.off.aged(times))
        return np.where(self.off.under(times), 1.0, failed)

    def standing(self, time: float, begun: int) -> float:
        """The chance the device cannot act while its clock stands at
        ``time``, ``begun`` of its tests made or under way: just after the
        last of them, or before the next, where either is at that time."""
        off, now = self.off, float(self.off.aged(time))
        if begun < off.tests.size:
            now = min(now, float(off.aged(off.tests[begun])))
        if begun == 0:
            return float(self.hidden.unavailability(now))
        last = float(off.tests[begun - 1])
        over = last + off.duration
        if over > time and not math.isclose(over, time):
            return 1.0
        made = float(off.aged(last))
        side: Literal["left", "right"] = "right" if made >= now else "left"
        return float(self.hidden.unavailability(max(now, made), side))

    def discounted_failed_time(self, rate: float) -> float:
        """The time failed, outside the tests, discounted at ``rate`` a
        unit of the window's time as it passes."""
        tests, duration = self.off.tests, self.off.duration
        if duration == 0.0:
            return self.hidden.discounted_failed_time(rate)
        started = np.arange(tests.size + 1) + np.sum(tests == 0.0)
        return self.hidden.discounted_failed_time(rate, duration * started)

    def discounted_testing(self, rate: float) -> float:
        """The tests' time off line, discounted as it passes."""
        each = self.off.each_in_window()
        if rate > 0.0:
            each = -np.expm1(-rate * each) / rate
        return dot(np.exp(-rate * self.off.tests), each)


def _tested(
    model,
    age: float,
    tests: np.ndarray,
    window: float,
    reveal: float,
    *,
    tolerance: float = TOLERANCE,
    coverage: float = 1.0,
    duration: float = 0.0,
    marks=(),
) -> _Tested:
    """The device over ``window`` from ``age``, as ``_hidden``, with tests
    that each take it off line for ``duration``: at ``tests`` (distinct,
    increasing, from 0 to ``window``). One at 0 finds nothing, as the
    device is working then, and takes it off line all the same. ``marks``
    are the times of the window that its numbers are to be read at."""
    off = _OffLine(np.asarray(tests, float), duration, window)
    later = off.tests[off.tests > 0.0]
    hidden = _hidden(
        model,
        age,
        off.aged(later),
        off.end,
        reveal,
        tolerance,
        coverage,
        off.aged(marks),
    )
    return _Tested(hidden, off)


# -- the public calculation --------------------------------------------------


@dataclass
class FailureFindingWindow(_ResultMapping):
    """A hidden failure tested at given times, over a window: returned by
    [`failure_finding_window`][repyability.failure_finding_window].

    Attributes
    ----------
    window : float
        The window's length, from now.
    age : float
        The device's age at the window's start (working then).
    test_times : numpy.ndarray
        The times of the tests in the window, from its start.
    demands_reveal : bool
        Whether a demand that meets the device failed shows the failure,
        which is then repaired as new.
    found_at_tests : numpy.ndarray
        The chance each test finds the device failed: the device's
        unavailability just before it or, with a ``coverage`` below 1, the
        part of that from failures a test can see.
    failures_found : float
        The expected failures the tests find (the sum of
        ``found_at_tests``).
    failed_time : float
        The expected time the device is failed in the window, its tests'
        own time not counted.
    mean_unavailability : float
        The average chance the device cannot act when a demand comes: the
        share of the window it is failed or, with a ``test_duration``, off
        line for a test (``test_unavailability``).
    demands_on_failed : float or None
        The expected demands that meet a device that cannot act (the
        demand rate times the window times ``mean_unavailability``); None
        without a demand rate.
    times : numpy.ndarray
        The times the unavailability is given at.
    unavailability : numpy.ndarray
        The chance the device cannot act at each of ``times``: that it is
        failed (at a test's time, just before the test), or 1 while a test
        has it off line.
    tests_cost : float
        The expected cost of the tests, undiscounted.
    repairs_cost : float
        The expected cost of the repairs, of the failures the tests find
        and of those demands show, undiscounted.
    consequence_cost : float
        The expected cost of the demands that meet a device that cannot
        act, undiscounted.
    cost : float
        The sum of the three.
    discount_rate : float
        The discount rate, per unit of time, continuously compounded.
    present_value : float
        ``cost`` discounted to the window's start: each test and the
        repair of what it finds from its time, the demands' cost as it
        accrues. ``cost`` itself at a rate of 0.
    precision : float
        How far ``present_value`` (and ``cost``) can be from the true
        one: the difference between the last two grids' answers.
    coverage : float
        The share of failures a test can see.
    test_duration : float
        How long each test takes the device off line.
    test_unavailability : float
        The tests' own share of ``mean_unavailability``: the share of the
        window the device is off line for one.
    """

    window: float
    age: float
    test_times: np.ndarray
    demands_reveal: bool
    found_at_tests: np.ndarray
    failures_found: float
    failed_time: float
    mean_unavailability: float
    demands_on_failed: Optional[float]
    times: np.ndarray
    unavailability: np.ndarray
    tests_cost: float
    repairs_cost: float
    consequence_cost: float
    cost: float
    discount_rate: float
    present_value: float
    precision: float
    coverage: float = 1.0
    test_duration: float = 0.0
    test_unavailability: float = 0.0

    def __repr__(self) -> str:
        return (
            f"FailureFindingWindow({self.test_times.size} tests over "
            f"{self.window:g}: mean unavailability "
            f"{self.mean_unavailability:.6g}, failures found "
            f"{self.failures_found:.6g}, cost {self.cost:.6g}, present "
            f"value {self.present_value:.6g})"
        )


def _test_times(test_times, window: float) -> np.ndarray:
    """The tests' times, checked: those before the window's end, on which one
    falls outside it, whichever side of it its time rounds to."""
    try:
        times = np.atleast_1d(np.asarray(test_times, dtype=float))
    except (TypeError, ValueError):
        times = np.array([np.nan])
    if np.size(test_times) == 0:
        return np.array([], float)
    ok = (
        times.ndim == 1
        and np.all(np.isfinite(times))
        and np.all(times >= 0.0)
        and np.all(times < just_after(window))
        and np.all(np.diff(times) > 0.0)
    )
    if not ok:
        raise ValueError(
            "test_times must be the tests' times from the window's "
            f"start, increasing, each from 0 to window={window:g} (leave "
            f"out the tests after it); got {test_times!r}."
        )
    return times[times < just_before(window)]


@owns_models
def failure_finding_window(
    protective,
    test_times,
    window,
    *,
    age=0.0,
    test_cost=0.0,
    repair_cost=0.0,
    demand_rate=None,
    consequence_cost=0.0,
    discount_rate=0.0,
    demands_reveal=True,
    coverage=1.0,
    test_duration=0.0,
    times=None,
    tolerance=TOLERANCE,
) -> FailureFindingWindow:
    """A hidden failure tested at given times, over a window from the
    device's age: what each test finds, how long the device is failed,
    the demands that meet it failed, and what the plan costs and is
    worth.

    In plain terms: a protective device (a relief valve, a trip) fails
    without anyone knowing. It is working now, at ``age``, and is tested
    at ``test_times`` from now (any times, not one interval; none for
    "never tested"). A test finds and repairs a failed device as new; a
    working one carries on at its age. Demands come at
    ``demand_rate``, and one that meets the device failed costs
    ``consequence_cost``; with ``demands_reveal`` (the default) it also
    shows the failure, which is repaired as new then, at
    ``repair_cost``. Without it, only a test finds a failure, as
    [`failure_finding`][repyability.failure_finding] has it by default in
    the long run.

    A test sees every failure and takes no time, unless you say otherwise.
    With a ``coverage`` below 1 some failures are of a kind no test sees,
    and wait for a demand to show them. With a ``test_duration`` each test
    takes the device off line for that long, and a demand that comes then
    costs the consequence.

    What each test finds and the unavailability at ``times`` are exact
    where demands do not reveal (or there are none); the rest is
    numerical, to ``precision``.

    Parameters
    ----------
    protective : NonRepairable
        The device: its life (a failure is hidden) as a part. Its own
        costs are not used.
    test_times : array_like
        The tests' times from now, increasing, within the window (one on
        its end is the next window's: neither made nor paid for); empty for a
        device never tested.
    window : float
        How far ahead, more than 0.
    age : float, optional
        The device's age now (it is working), by default 0.
    test_cost : float, optional
        What a test costs, by default 0.
    repair_cost : float, optional
        What repairing a failure costs, found by a test or shown by a
        demand, by default 0.
    demand_rate : float, optional
        How often the protected event comes, per unit time.
    consequence_cost : float, optional
        What a demand met by a failed device costs (needs
        ``demand_rate``), by default 0.
    discount_rate : float, optional
        The discount rate per unit of time, continuously compounded, by
        default 0.
    demands_reveal : bool, optional
        Whether a demand that meets the device failed shows the failure
        and has it repaired, by default True.
    coverage : float, optional
        The share of failures a test can see, more than 0 and at most 1;
        by default 1. One it cannot see waits for a demand to show it
        (without ``demands_reveal``, it stays).
    test_duration : float, optional
        How long each test takes the device off line; by default 0. As for
        [`failure_finding`][repyability.failure_finding]: a test starts at
        its time, the device can neither act nor age while it is tested,
        and one found failed is back, as new, when the test is over. A
        test must be over before the next one.
    times : array_like, optional
        The times to give the unavailability at; by default 101 evenly
        over the window.
    tolerance : float, optional
        How close the failed time and the failures found are worked out,
        as a share of each; by default 1e-6.

    Returns
    -------
    FailureFindingWindow

    Raises
    ------
    NotImplementedError
        The device's life has no survival function in closed form, or
        there are more than 2,000 tests in the window.
    ValueError
        A number out of its range; test times not increasing, outside the
        window or closer than a test takes; a consequence with no demand
        rate.

    Examples
    --------
    A trip failing hidden at 0.1 a year, tested at 6 and 12 months and
    then at 2 years, over 3 years; a demand comes once in 2 years:

    >>> import surpyval as surv
    >>> from repyability import NonRepairable, failure_finding_window
    >>> trip = NonRepairable(surv.Exponential.from_params([0.1]))
    >>> tested = failure_finding_window(
    ...     trip, [0.5, 1.0, 2.0], 3.0, demand_rate=0.5,
    ...     test_cost=200.0, repair_cost=1500.0, consequence_cost=50_000.0,
    ... )
    >>> [round(float(q), 4) for q in tested.found_at_tests]
    [0.0432, 0.0432, 0.0752]
    >>> round(tested.mean_unavailability, 4), round(tested.cost, 2)
    (0.0351, 3555.15)
    >>> never = failure_finding_window(
    ...     trip, [], 3.0, demand_rate=0.5, consequence_cost=50_000.0,
    ...     repair_cost=1500.0,
    ... )
    >>> round(never.mean_unavailability, 4), round(never.cost, 2)
    (0.0894, 6904.57)

    The same tests, seeing 9 failures in 10 and taking the trip off line
    for a day each:

    >>> real = failure_finding_window(
    ...     trip, [0.5, 1.0, 2.0], 3.0, demand_rate=0.5,
    ...     test_cost=200.0, repair_cost=1500.0, consequence_cost=50_000.0,
    ...     coverage=0.9, test_duration=1 / 365.25,
    ... )
    >>> [round(float(q), 4) for q in real.found_at_tests]
    [0.0389, 0.0385, 0.0671]
    >>> round(real.mean_unavailability, 4), round(real.cost, 2)
    (0.0432, 4151.0)
    """
    _check_protective(protective)
    window = checks.finite(window, "window", strict=True)
    age = checks.finite(age, "age")
    test, repair, consequence, demand = _prices(
        test_cost, repair_cost, consequence_cost, demand_rate
    )
    rate = checks.finite(discount_rate, "discount_rate")
    if not isinstance(demands_reveal, (bool, np.bool_)):
        raise ValueError(
            f"demands_reveal must be True or False; got {demands_reveal!r}."
        )
    coverage = _coverage(coverage)
    duration = checks.finite(test_duration, "test_duration")
    if not (checks.is_number(tolerance) and 0.0 < float(tolerance) < 1.0):
        raise ValueError(
            "tolerance must be a share, more than 0 and less than 1 "
            f"(such as 1e-6); got {tolerance!r}."
        )
    tests = _test_times(test_times, window)
    if times is None:
        at = np.linspace(0.0, window, 101)
    else:
        at = checks.real_array(times, "times")
        if np.any(at < 0.0) or np.any(at > just_after(window)):
            raise ValueError(
                f"times must be from 0 to window={window:g}; got {times!r}."
            )
        at = np.minimum(at, window)
    reveal = demand if demands_reveal and demand is not None else 0.0
    tested = _tested(
        protective.reliability,
        age,
        tests,
        window,
        reveal,
        tolerance=float(tolerance),
        coverage=coverage,
        duration=duration,
        marks=at,
    )
    found = tested.found
    end = np.array([window])
    failed = float(tested.failed_time(end)[0])
    down = float(tested.down_time(end)[0])
    met = None if demand is None else demand * down
    each = consequence + (repair if reveal > 0.0 else 0.0)
    factors = np.exp(-rate * tests)
    tests_cost = test * tests.size
    repairs_cost = repair * float(found.sum())
    if reveal > 0.0:
        repairs_cost += repair * reveal * failed
    consequences = 0.0 if met is None else consequence * met
    present = test * float(factors.sum()) + repair * dot(factors, found)
    if demand is not None:
        present += each * demand * tested.discounted_failed_time(rate)
        present += consequence * demand * tested.discounted_testing(rate)
    cost = tests_cost + repairs_cost + consequences
    if rate == 0.0:
        present = cost  # the same sum, to the last bit
    precision = repair * tested.found_error
    if demand is not None:
        precision += each * demand * tested.time_error
    return FailureFindingWindow(
        window=window,
        age=age,
        test_times=tests,
        demands_reveal=bool(demands_reveal),
        found_at_tests=found,
        failures_found=float(found.sum()),
        failed_time=failed,
        mean_unavailability=down / window,
        demands_on_failed=met,
        times=at,
        unavailability=tested.unavailability(at),
        tests_cost=tests_cost,
        repairs_cost=repairs_cost,
        consequence_cost=consequences,
        cost=cost,
        discount_rate=rate,
        present_value=present,
        precision=precision,
        coverage=coverage,
        test_duration=duration,
        test_unavailability=float(tested.off.testing(end)[0]) / window,
    )
