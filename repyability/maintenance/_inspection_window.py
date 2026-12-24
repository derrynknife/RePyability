"""A part inspected for a warning at given times, over a window from its
age (UC-90 of ``repyability/schedule/README.md``): what ``on_condition``
(UC-18) answers for one even interval in the long run, at times of the
caller's own.

**The model.** A part of life ``L`` shows a warning from ``X`` (the P-F
interval) before it fails, or from when it is put in if ``L < X``. An
inspection while the warning shows finds it with chance ``p``; the part
is then replaced by a new one, in no time. A part whose warning no
inspection finds fails, and is replaced by a new one then. The part in
at the start is ``age`` old (put in at ``-age``, its life conditioned on
reaching ``age``), and an inspection at the start can find its warning
(new at the start, ``age`` 0, a warning it shows at once); a part put in
at ``s`` meets the inspections after ``s``.

**How it is worked out.** With the inspections at fixed times this is no
renewal process (what a part meets depends on when it was put in), so it
is worked out forward in time, as ``_finding_window`` works out a tested
device: on a grid whose cells start and end at the inspections and at
each inspection plus ``X``. Then, for a part put in at any ``s`` before a
cell ``(a, b]``, the inspections that could have found its warning before
a failure in the cell are the same throughout it (those after ``s``, at
or before ``a``, at or after ``b - X``), ``n`` of them, so it fails in the
cell with chance exactly ``q^n (R(a - s) - R(b - s))``, ``q = 1 - p``;
it is found at inspection ``t_k`` with chance ``p`` times a sum of such
terms, over the pieces of its failure time in ``(t_k, t_k + X]`` cut at
the earlier inspections plus ``X``. The parts put in by failures within a
cell are taken at its middle, those put in at an inspection at it, and
each cell's failures and each inspection's finds are summed from all
earlier ones (a cell's own, from its middle on, solved for). Taking a
cell's new parts at its middle is right to the square of the step (for a
life whose density is finite at 0; one with a Weibull shape under 1
converges more slowly, and its precision says so): the
whole is worked out on one grid and on one twice as fine, every number
taken from the two by Richardson's step (``fine + (fine - coarse) / 3``),
their difference the precision, the grid halved until that is within
the tolerance, or as close as the work limit allows (``_two_grids``, the
one driver of the dated models worked out on a grid).

**Between the grid's points** the failures by any time are worked out as
those by a cell's end are, the cell cut short at that time (``_Pass.
within``): each part put in before the cell fails in the piece of it with
its own chance, exact at any time, and the cell's own are put in at the
piece's middle. No line is drawn across a cell, on which a period that ends
in one would give the next some of its failures, or take some of theirs
(before the first inspection the failures are the part's run to failure).

**Lives that often end soon** (a Weibull shape well under 1) put many of a
cell's failures in the moment after a new part is, and those of what
replaces them. After each inspection the grid is cut there too, at times
that grow from it (``_soon``).

**Its work.** A cell's failures take the chance that a life has ended by an
age for each part put in before it, and an inspection's finds one for each
such part and each piece of its failure time, one more than the inspections
within ``X`` before it: inspections closer together than ``X`` multiply the
work.
``_work`` counts it, and a window whose two first grids alone would pass
``MOST_WORK`` is refused, saying what to shorten. The halving stops, as
it always has, where twice the last grid's edges, times that and the
inspections, would pass ``WORK`` of ``_two_grids``.
"""

from dataclasses import dataclass
from functools import cached_property, partial
from typing import Callable, Iterator, Optional, Sequence, Tuple

import numpy as np

from repyability.rbd._model_utils import reached
from repyability.rbd._point_availability import _guaranteed
from repyability.utils.roots import last_within

from ._dead_on_arrival import dead_share, working
from ._decisions import _failed_at, _survival_at
from ._two_grids import (
    PERIOD,
    STEPS,
    TOLERANCE,
    extrapolated,
    period_gap,
    refined,
)

#: The most inspections in a window.
MAX_ROUNDS = 2000
#: The most work (ages a life is asked about) the first two grids may take,
#: half a minute's or more: past it the window is refused.
MOST_WORK = 1.0e9
#: The most ages a life is asked about at once (the memory it takes).
_BLOCK = 2_000_000
#: The share of new parts that may fail in the first cell after they are
#: put in, where many fail soon after, and the most quarters of a step
#: looked for (``_soon``).
_SOON = 0.02
_QUARTERS = 60


@dataclass(frozen=True)
class _Pass:
    """One grid's answer: the expected failures to each cell's edge, the
    chance each inspection finds a warning, and ``within(cells, times)``,
    the expected failures from the start of each of ``cells`` to each of
    ``times``, in it."""

    edges: np.ndarray
    failed: np.ndarray  # cumulative, at the edges
    found: np.ndarray
    within: Callable[[np.ndarray, np.ndarray], np.ndarray]

    def with_dead(self, dead: float) -> "_Pass":
        """With those dead on arrival, a chance ``dead`` each: each failure
        of a part that worked is followed by those before the next that
        works, counted with it."""
        if not dead:
            return self
        works = 1.0 - dead
        return _Pass(
            self.edges,
            self.failed / works,
            self.found,
            lambda cells, times: self.within(cells, times) / works,
        )

    def failures(self, times: np.ndarray) -> np.ndarray:
        """The expected failures from 0 to each of ``times``: to the start
        of the cell it is in and, in it, worked out as a whole cell's are
        (its chances are exact to any time in it), not read off a line."""
        cells = np.searchsorted(self.edges, times, side="left") - 1
        failed = self.failed[cells + 1]
        inside = np.flatnonzero(times != self.edges[cells + 1])
        failed[inside] = self.failed[cells[inside]] + self.within(
            cells[inside], times[inside]
        )
        return failed


def _between(before, by) -> np.ndarray:
    """The chance that a life ends between two ages, from the chances that it
    has by each and that it has not: of the first where that is under a half,
    as a small one keeps its digits, and of the second above."""
    (failed, left), (failed_by, left_by) = before, by
    return np.where(failed_by <= 0.5, failed_by - failed, left - left_by)


class _Chances:
    """What becomes of a part put in at ``s`` that meets the inspections
    from ``after`` on: the chance it fails in a cell, and the chance an
    inspection finds its warning. (Its life is taken from new: a part in
    at the start, ``age`` old, takes ``1 / R(age)`` of either.) No part
    gets older than ``longest``."""

    def __init__(
        self,
        model,
        rounds: np.ndarray,
        pf: float,
        p: float,
        longest: float,
    ):
        self.model, self.rounds = model, rounds
        self.pf, self.p, self.q = pf, p, 1.0 - p
        # Each inspection plus ``pf``, the very numbers the cells are cut
        # at, so that which inspections a cell's failures met is decided
        # without rounding (``b - pf`` may miss an inspection by a bit).
        self.ends_of = rounds + pf
        # The age by which half have failed (or one that none here gets to).
        self.half = last_within(
            lambda x: _failed_at(model, x) <= 0.5, 0.0, 2.0 * longest
        )

    def lasts(self, ages: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The chances that a new part has failed by each of ``ages`` and
        that it has not."""
        ages = np.maximum(ages, 0.0)
        return _failed_at(self.model, ages), _survival_at(self.model, ages)

    def by(self, at, s: np.ndarray) -> np.ndarray:
        """The chance that each part has failed ``at`` a time, from new, or
        for one older than ``half`` minus the chance that it has not: of any
        part, what it rises by is the chance that it fails meanwhile
        (``fails``), with a small one's digits."""
        ages = np.maximum(at - s, 0.0)
        told = np.empty(ages.shape)
        old = ages > self.half
        # (Plus 0, as some lives say minus 0 where nothing has failed.)
        told[~old] = _failed_at(self.model, ages[~old]) + 0.0
        told[old] = -_survival_at(self.model, ages[old])
        return told

    def fails(
        self,
        met: int,
        a: float,
        b,
        s: np.ndarray,
        after: np.ndarray,
        begun: np.ndarray,
        ended: np.ndarray,
    ) -> np.ndarray:
        """The chance each part fails in the cell ``(a, b]``, ``met``
        inspections at or before ``a``, from what it is told ``by`` the
        cell's start and its end."""
        # Those at or after b - pf, that each part met (after it was put
        # in), each missed.
        low = np.maximum(np.searchsorted(self.ends_of, b, side="left"), after)
        missed = np.maximum(met - low, 0)
        ends = ended - begun
        # (Those that get to ``half`` in the cell; what is told of one as
        # old is minus 0 at the least.)
        passed = np.signbit(ended) & ~np.signbit(begun)
        if passed.any():
            ages = np.broadcast_to(np.maximum(a - s, 0.0), passed.shape)
            ends[passed] = ended[passed] + _survival_at(
                self.model, ages[passed]
            )
        return self.q**missed * ends

    def fails_at_once(self, length) -> np.ndarray:
        """The chance a part put in ``length`` before its cell's end fails
        in it."""
        return _failed_at(self.model, length)

    def shows(self, k: int, s: np.ndarray, after: np.ndarray) -> np.ndarray:
        """The chance inspection ``k`` meets each part's warning, missed by
        those before it: it finds ``p`` of them."""
        t = self.rounds[k]
        # The earlier inspections within ``pf``: each cuts the failure
        # time in (t, t + pf] at its own time plus pf.
        low = int(np.searchsorted(self.ends_of, t, side="right"))
        n = k - low
        cuts = np.concatenate([[t], self.ends_of[low:k], [t + self.pf]])
        # Failing in (cuts[i], cuts[i + 1]], the warning showed at the
        # inspections low + i to k - 1, those the part met each missed:
        # every piece at once, the parts in blocks.
        piece = np.arange(n + 1)[:, None]
        total = np.zeros(s.size)
        step = max(1, _BLOCK // (n + 2))
        for a0 in range(0, s.size, step):
            part = slice(a0, a0 + step)
            failed, left = self.lasts(cuts[:, None] - s[None, part])
            met = np.clip(
                n - np.maximum(piece, after[None, part] - low), 0, None
            )
            met = np.minimum(met, n - piece)
            # Summed piece by piece, in order, whatever the block's width
            # (np.sum would pair them up in a narrow block).
            ends = _between((failed[:-1], left[:-1]), (failed[1:], left[1:]))
            total[part] = np.cumsum(self.q**met * ends, axis=0)[-1]
        return total


def _in_order(
    rounds: np.ndarray, edges: np.ndarray
) -> Iterator[Tuple[int, Optional[int]]]:
    """The inspections and the cells between ``edges`` in the order they
    come, each with how many inspections come before it: ``(k, None)`` is
    inspection ``k``, ``(met, j)`` cell ``j``. An inspection at a cell's
    edge comes before the cell that starts there."""
    k = 0
    for j in range(edges.size - 1):
        while k < rounds.size and rounds[k] <= edges[j]:
            yield k, None
            k += 1
        yield k, j
    while k < rounds.size:  # an inspection at the window's end
        yield k, None
        k += 1


def _solve(
    model,
    age: float,
    rounds: np.ndarray,
    window: float,
    pf: float,
    p: float,
    edges: np.ndarray,
    dead: float = 0.0,
    once: bool = False,
) -> _Pass:
    """One grid's pass over the cells between ``edges`` (with every
    inspection and every inspection plus ``pf`` in the window among
    them); ``rounds`` the distinct inspection times in ``[0, window]``.
    ``model`` is the life of a part that works as it is put in, and a chance
    ``dead`` that one does not. With ``once``, the first failure ends it: no
    part is put in after one, and ``failed`` is the chance that one that
    worked is the first to fail."""
    chances = _Chances(model, rounds, pf, p, window + age)
    reached = float(_survival_at(model, age))
    cells = edges.size - 1
    mids = 0.5 * (edges[:-1] + edges[1:])
    # The sources, in the order they come: the part in at the start, then
    # each inspection and each cell. ``start`` is when each was put in,
    # ``first`` the index of the first inspection it meets, ``scale`` its
    # life's conditioning and ``weight`` its chance.
    starts = np.empty(1 + rounds.size + cells)
    first = np.empty(starts.size, dtype=int)
    scale = np.ones(starts.size)
    weight = np.zeros(starts.size)
    starts[0], first[0], scale[0], weight[0] = -age, 0, 1.0 / reached, 1.0
    # The chance that what is put in at the start, or at an inspection, is
    # not dead, which with ``once`` ends it.
    works = 1.0 - dead if once else 1.0
    if age == 0.0:
        weight[0] = works
    count = 1
    found = np.zeros(rounds.size)
    failed = np.zeros(cells)
    # How many sources, and how many inspections, come before each cell.
    sources, met_by = np.zeros(cells, dtype=int), np.zeros(cells, dtype=int)

    def add(at: float, after: int, mass: float) -> None:
        nonlocal count
        starts[count], first[count], weight[count] = at, after, mass
        count += 1

    def fail(
        j: int, times: np.ndarray, begun: np.ndarray, ended: np.ndarray
    ) -> np.ndarray:
        """The expected failures from the start of cell ``j`` to each of
        ``times`` in it: of the parts put in before it, by what is told of
        them at its start and at those times (``_Chances.by``), and of its
        own, put in at the middle of what has passed of it."""
        a, n = edges[j], sources[j]
        chance = chances.fails(
            met_by[j], a, times[:, None], starts[:n], first[:n], begun, ended
        )
        each = np.einsum("ij,j->i", chance, weight[:n] * scale[:n])
        if once:
            return each
        return each / (1.0 - chances.fails_at_once(times - 0.5 * (a + times)))

    # What is told of the parts at the last cell's end, the next one's start.
    told = np.empty((1, 0))
    for met, j in _in_order(rounds, edges):
        if j is None:
            shows = chances.shows(met, starts[:count], first[:count])
            w = weight[:count] * scale[:count]
            found[met] = p * float(np.dot(w, shows))
            add(rounds[met], met + 1, found[met] * works)
            continue
        sources[j], met_by[j] = count, met
        since = chances.by(edges[j], starts[None, told.size : count])
        begun = np.concatenate([told, since], axis=1)
        told = chances.by(edges[j + 1], starts[None, :count])
        failed[j] = fail(j, edges[j + 1 : j + 2], begun, told)[0]
        if not once:
            add(mids[j], met, failed[j])

    def within(cells: np.ndarray, times: np.ndarray) -> np.ndarray:
        each = np.empty(times.size)
        for j in np.unique(cells):
            here, put_in = np.flatnonzero(cells == j), starts[: sources[j]]
            at = times[here]
            begun = chances.by(edges[j], put_in)
            each[here] = fail(j, at, begun, chances.by(at[:, None], put_in))
        return each

    run = _Pass(
        edges, np.concatenate([[0.0], np.cumsum(failed)]), found, within
    )
    return run if once else run.with_dead(dead)


@dataclass(frozen=True)
class _Solved:
    """A part's failures and finds over a window, from two grids."""

    window: float
    fine: _Pass
    coarse: _Pass

    def failures(self, times) -> np.ndarray:
        """The expected failures from 0 to each of ``times``."""
        times = np.clip(np.asarray(times, float), 0.0, self.window)
        both = extrapolated(
            self.fine.failures(times.ravel()),
            self.coarse.failures(times.ravel()),
        )
        return both.reshape(times.shape)

    def in_each(self, ends) -> np.ndarray:
        """Those in each stretch, from 0, that ends at one of ``ends``."""
        return np.diff(self.failures(ends), prepend=0.0)

    @property
    def found(self) -> np.ndarray:
        """The chance each inspection finds a warning."""
        # Richardson's step can go below 0 where a find is made only by
        # parts just past the start of their life's support (an offset,
        # ``gamma``: fine 1.2e-11, coarse 6.6e-11), whose error is not in
        # the square of the step. Each grid's find is at least 0, so the
        # step is then moved up by at most ``(coarse - fine) / 3``, within
        # the precision given (``found_error``); and as the chance lies
        # in [0, 1], a convex set, its nearest point is never further
        # from the chance.
        return np.clip(
            extrapolated(self.fine.found, self.coarse.found), 0.0, 1.0
        )

    @property
    def failures_error(self) -> float:
        """How far the failures over the window can be out."""
        return float(abs(self.fine.failed[-1] - self.coarse.failed[-1]))

    @cached_property
    def period_error(self) -> float:
        """How far the failures in any period of the window can be out, from
        the two grids at every fine edge."""
        coarse = self.coarse.failures(self.fine.edges)
        return period_gap(self.fine.failed, coarse)

    @property
    def found_error(self) -> float:
        """How far the finds, in all, can be out."""
        return float(np.abs(self.fine.found - self.coarse.found).sum())

    def cost_errors(self, failed: float, found: float) -> Tuple[float, float]:
        """How far the cost, at ``failed`` a failure and ``found`` a find,
        can be out: over the window, and in any period of it."""
        finds = found * self.found_error
        return (
            failed * self.failures_error + finds,
            failed * self.period_error + finds,
        )


def _soon(model, put_in: np.ndarray, window: float) -> np.ndarray:
    """When the grid is cut besides, for the new parts ``put_in`` at known
    times (increasing, one before 0 for the part in at the start): never, for
    most lives. But where many new parts fail well within a step (a Weibull
    or gamma shape well under 1; a mixture with a few that hardly last), what
    replaces them fails as soon, all in the first cell of an even grid. So
    after each time, from when a new part can first fail, there is a cut at a
    step, at a quarter of it, a quarter of that and so on, to where next to
    none have failed (``_SOON``): cells that grow with the time since."""
    offset = _guaranteed(
        partial(_failed_at, model),
        (),
        np.array([np.finfo(float).tiny, window]),
    )
    since = window / STEPS * 0.25 ** np.arange(_QUARTERS)
    with np.errstate(divide="ignore"):
        hazard = -np.log1p(-_failed_at(model, offset + since))
    # (At random, a quarter of what comes in a time comes in its first
    # quarter.)
    many = (hazard[1:] > hazard[:-1] / 3.0) & (hazard[1:] > _SOON)
    if not many.any():
        return np.array([])
    since = since[: np.flatnonzero(many)[-1] + 2]
    if offset > since[-1]:
        since = np.append(since, 0.0)
    until = np.diff(np.append(put_in, np.inf))
    return np.add.outer(put_in, offset + since)[np.less.outer(since, until).T]


def _cuts(rounds: np.ndarray, window: float, pf: float, also=()):
    """The window cut at the inspections and at each inspection plus
    ``pf`` (and at the times ``also``), and each piece's steps at the
    coarsest grid (about ``window / STEPS`` each)."""
    cuts = np.concatenate([[0.0, window], rounds, rounds + pf, also])
    cuts = np.unique(cuts[(cuts >= 0.0) & (cuts <= window)])
    counts = np.ceil(np.diff(cuts) / (window / STEPS)).astype(int)
    return cuts, np.maximum(1, counts)


def _edges(cuts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    pieces = [
        np.linspace(a, b, n + 1)[:-1]
        for a, b, n in zip(cuts[:-1], cuts[1:], counts)
    ]
    return np.concatenate(pieces + [cuts[-1:]])


def _work(edges: np.ndarray, rounds: np.ndarray, pf: float) -> float:
    """The ages a pass on the cells between ``edges`` takes the life's
    chances at: at each cell's end for the parts put in before it (the one
    at the start, one at each inspection and each cell before it), once more
    at the start of the first of them that it is in for, one for the cell's
    own, and each inspection's for those parts and each piece of its
    failure time (one more than the inspections within ``pf`` before it)."""
    cells = edges.size - 1
    met = np.searchsorted(rounds, edges[:-1], side="right")
    # Each part's age at the cell's end, and the cell's own; and at the first
    # start it is in for (the last cell's end is the next one's start; a part
    # that never runs has no cell).
    work = float(np.sum(2.0 + np.arange(cells) + met)) + cells
    work += float(np.sum(met[-1:]))
    k = np.arange(rounds.size)
    before = np.searchsorted(edges, rounds, side="right") - 1
    near = k - np.searchsorted(rounds + pf, rounds, side="right")
    return work + float(np.sum((near + 2.0) * (1.0 + k + before)))


def _grid(
    model,
    ages: Sequence[float],
    rounds: np.ndarray,
    window: float,
    pf: float,
    also=(),
) -> Tuple[np.ndarray, np.ndarray]:
    """``_cuts``, for parts ``ages`` old at the start: refused where one
    could not be, or where the inspections are too many or take too much
    work."""
    if rounds.size > MAX_ROUNDS:
        raise NotImplementedError(
            f"{rounds.size} inspections in the window: at most "
            f"{MAX_ROUNDS} are worked out. Value a shorter window (an "
            "earlier forecast end) or inspections less often (the task's "
            "every), or, for one even interval in the long run, use "
            "on_condition."
        )
    for age in ages:
        if not reached(_survival_at(model, age)):
            raise ValueError(
                f"The part has no chance of reaching age={age:g}: give the "
                "age of a working part."
            )
    cuts, counts = _cuts(rounds, window, pf, also)

    def work(steps: np.ndarray) -> float:
        return _work(_edges(cuts, steps), rounds, pf)

    first = work(counts) + work(2 * counts)
    if first > MOST_WORK:
        within = (
            float(np.mean(rounds[1:] - rounds[:-1] < pf))
            if rounds.size > 1
            else 0.0
        )
        raise NotImplementedError(
            f"The inspections take some {first:.3g} survival values on the "
            f"first two grids alone, past {MOST_WORK:.3g} (half a minute "
            f"of work or more): {rounds.size} inspections, {within:.0%} "
            f"of them within the P-F interval ({pf:g}) of the next. Value "
            "a shorter window "
            "(an earlier forecast end) or inspections less often (the "
            "task's every), or, for one even interval in the long run, use "
            "on_condition."
        )
    return cuts, counts


def _failed_by(
    model,
    age: float,
    rounds: np.ndarray,
    window: float,
    pf: float,
    p: float,
    times: np.ndarray,
    before: np.ndarray,
) -> np.ndarray:
    """The chance an inspected part fails at least once by each of
    ``times`` in the window, which so many of the inspections come
    ``before``. Exact, on the fewest cells: until the first failure every
    part is put in at the start or at an inspection, none within a cell."""
    life, dead = working(model), dead_share(model)
    cuts, _ = _grid(life, [age], rounds, window, pf, times)
    first = _solve(life, age, rounds, window, pf, p, cuts, dead, once=True)
    if not dead:
        return first.failures(times)
    # Or one put in dead, new at the start or at an inspection.
    at_once = dead * np.append(float(age == 0.0), first.found)
    return first.failures(times) + np.cumsum(at_once)[before]


def _inspected(
    model,
    age: float,
    rounds: np.ndarray,
    window: float,
    pf: float,
    p: float,
    tolerance: float = TOLERANCE,
) -> _Solved:
    """The part's failures and finds over ``window`` from ``age``,
    inspected at ``rounds`` (distinct, increasing, in ``[0, window]``)
    for a warning ``pf`` before a failure, found with chance ``p``."""
    rounds = np.asarray(rounds, float)
    life, dead = working(model), dead_share(model)
    soon = _soon(life, np.append(-age, rounds), window)
    cuts, counts = _grid(life, [age], rounds, window, pf, soon)

    def halving(steps: np.ndarray) -> float:
        # The halving stops as it always has (UC-90's numbers are as
        # they were, to the bit): twice the last grid's edges, times as
        # many more and the rounds. ``_work`` is the refusal's alone.
        cells = float(steps.sum()) + 2.0
        return cells * (cells + rounds.size)

    return solved(
        lambda steps: _solve(
            life, age, rounds, window, pf, p, _edges(cuts, steps), dead
        ),
        counts,
        window,
        halving,
        tolerance,
    )


def solved(
    solve: Callable[[np.ndarray], _Pass],
    counts: np.ndarray,
    window: float,
    work: Callable[[np.ndarray], float],
    tolerance: float = TOLERANCE,
) -> _Solved:
    """``solve``'s passes, the grid halved until the failures over the
    ``window`` and the finds are each within ``tolerance`` of themselves,
    and the failures in any period of it within ``PERIOD`` of them all (or
    the next grid's ``work`` is too much: ``refined``)."""

    found = None

    def close(fine: _Pass, coarse: _Pass) -> bool:
        nonlocal found
        found = _Solved(float(window), fine, coarse)
        failures = float(found.failures(np.array([window]))[0])
        return (
            found.failures_error <= tolerance * failures
            and found.found_error <= tolerance * float(found.found.sum())
            and found.period_error <= max(tolerance, PERIOD) * failures
        )

    refined(solve, counts, close, work)
    assert found is not None  # (the last two grids', with their errors)
    return found
