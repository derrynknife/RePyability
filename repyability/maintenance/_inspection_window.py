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
taken from the two by Richardson's step (``fine + (fine - coarse) / 3``)
where both have it (the failures at the coarse edges, its correction
carried linearly between them onto the fine grid's line), their
difference the precision, the grid halved until that is within
the tolerance, or as close as the work limit allows (``_two_grids``, the
one driver of the dated models worked out on a grid).

**Its work.** A cell's failures take a survival value for each part put
in before it, and an inspection's finds one for each such part and each
piece of its failure time, one more than the inspections within ``X``
before it: inspections closer together than ``X`` multiply the work.
``_work`` counts it, and a window whose two first grids alone would pass
``MOST_WORK`` is refused, saying what to shorten. The halving stops, as
it always has, where twice the last grid's edges, times that and the
inspections, would pass ``WORK`` of ``_two_grids``.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ._decisions import _survival_at
from ._two_grids import (
    STEPS,
    TOLERANCE,
    extrapolated,
    period_gap,
    refined,
)

#: The most inspections in a window.
MAX_ROUNDS = 2000
#: The most work (survival values) the first two grids may take,
#: half a minute's or more: past it the window is refused.
MOST_WORK = 1.0e9
#: The most survival values ``find`` takes at once (its memory).
_BLOCK = 2_000_000


@dataclass(frozen=True)
class _Pass:
    """One grid's answer: the expected failures to each cell's edge, and
    the chance each inspection finds a warning."""

    edges: np.ndarray
    failed: np.ndarray  # cumulative, at the edges
    found: np.ndarray

    def failures(self, times: np.ndarray) -> np.ndarray:
        """The expected failures from 0 to each of ``times``: linear
        within each cell."""
        return np.interp(times, self.edges, self.failed)


def _solve(
    survival: Callable,
    age: float,
    rounds: np.ndarray,
    window: float,
    pf: float,
    p: float,
    edges: np.ndarray,
) -> _Pass:
    """One grid's pass over the cells between ``edges`` (with every
    inspection and every inspection plus ``pf`` in the window among
    them); ``rounds`` the distinct inspection times in ``[0, window]``."""
    q = 1.0 - p
    # Each inspection plus ``pf``, the very numbers the cells are cut at,
    # so that which inspections a cell's failures met is decided without
    # rounding (``b - pf`` may miss an inspection by a bit).
    ends_of = rounds + pf
    reached = float(survival(np.array([age]))[0])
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
    count = 1
    found = np.zeros(rounds.size)
    failed = np.zeros(cells)

    def R(x: np.ndarray) -> np.ndarray:
        return survival(np.maximum(x, 0.0))

    def add(at: float, after: int, mass: float) -> None:
        nonlocal count
        starts[count], first[count], weight[count] = at, after, mass
        count += 1

    def find(k: int) -> float:
        """The chance inspection ``k`` finds a warning, from the sources
        so far (all put in before it)."""
        t = rounds[k]
        s, after = starts[:count], first[:count]
        w = weight[:count] * scale[:count]
        # The earlier inspections within ``pf``: each cuts the failure
        # time in (t, t + pf] at its own time plus pf.
        low = int(np.searchsorted(ends_of, t, side="right"))
        n = k - low
        cuts = np.concatenate([[t], ends_of[low:k], [t + pf]])
        # Failing in (cuts[i], cuts[i + 1]], the warning showed at the
        # inspections low + i to k - 1, those the part met each missed:
        # every piece at once, the parts in blocks.
        piece = np.arange(n + 1)[:, None]
        total = np.zeros(count)
        step = max(1, _BLOCK // (n + 2))
        for a0 in range(0, count, step):
            part = slice(a0, a0 + step)
            alive = R(cuts[:, None] - s[None, part])
            met = np.clip(
                n - np.maximum(piece, after[None, part] - low), 0, None
            )
            met = np.minimum(met, n - piece)
            # Summed piece by piece, in order, whatever the block's width
            # (np.sum would pair them up in a narrow block).
            terms = q**met * (alive[:-1] - alive[1:])
            total[part] = np.cumsum(terms, axis=0)[-1]
        return p * float(np.dot(w, total))

    k = 0
    for j in range(cells):
        a, b = edges[j], edges[j + 1]
        while k < rounds.size and rounds[k] <= a:
            found[k] = find(k)
            add(rounds[k], k + 1, found[k])
            k += 1
        s, after = starts[:count], first[:count]
        # The inspections at or before a, at or after b - pf, that each
        # source met (after it was put in).
        top = int(np.searchsorted(rounds, a, side="right"))
        low = np.maximum(np.searchsorted(ends_of, b, side="left"), after)
        met = np.maximum(top - low, 0)
        chances = q**met * (R(a - s) - R(b - s))
        base = float(np.dot(weight[:count] * scale[:count], chances))
        # The cell's own new parts, from its middle on.
        own = 1.0 - float(R(np.array([b - mids[j]]))[0])
        failed[j] = base / (1.0 - own)
        add(mids[j], top, failed[j])
    while k < rounds.size:  # an inspection at the window's end
        found[k] = find(k)
        k += 1
    return _Pass(edges, np.concatenate([[0.0], np.cumsum(failed)]), found)


@dataclass(frozen=True)
class _Solved:
    """A part's failures and finds over a window, from two grids."""

    window: float
    rounds: np.ndarray
    fine: Optional[_Pass]
    coarse: Optional[_Pass]

    def failures(self, times) -> np.ndarray:
        """The expected failures from 0 to each of ``times``."""
        times = np.clip(np.asarray(times, float), 0.0, self.window)
        if self.fine is None or self.coarse is None:
            return np.zeros(times.shape)
        # Richardson's step where both grids have values, the coarse
        # grid's edges (each a fine edge too), and its correction taken
        # linearly between them onto the fine grid's line.
        edges = self.coarse.edges
        gap = (self.fine.failures(edges) - self.coarse.failed) / 3.0
        both = self.fine.failures(times.ravel()) + np.interp(
            times.ravel(), edges, gap
        )
        return both.reshape(times.shape)

    @property
    def found(self) -> np.ndarray:
        """The chance each inspection finds a warning."""
        if self.fine is None or self.coarse is None:
            return np.zeros(self.rounds.size)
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
        if self.fine is None or self.coarse is None:
            return 0.0
        return float(abs(self.fine.failed[-1] - self.coarse.failed[-1]))

    @property
    def period_error(self) -> float:
        """How far the failures in any period of the window can be out: at
        every fine edge, the coarse grid's line read between its own, as
        a period may end inside a cell. (A period that ends in the one
        cell where a life starts to fail all but at once, a Weibull shape
        well under 1 past its offset, may be out by up to twice this.)"""
        if self.fine is None or self.coarse is None:
            return 0.0
        coarse = self.coarse.failures(self.fine.edges)
        return period_gap(self.fine.failed, coarse)

    @property
    def found_error(self) -> float:
        """How far the finds, in all, can be out."""
        if self.fine is None or self.coarse is None:
            return 0.0
        return float(np.abs(self.fine.found - self.coarse.found).sum())


def _cuts(rounds: np.ndarray, window: float, pf: float):
    """The window cut at the inspections and at each inspection plus
    ``pf``, and each piece's steps at the coarsest grid (about ``window /
    STEPS`` each)."""
    cuts = np.concatenate([[0.0, window], rounds, rounds + pf])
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
    """The survival values a pass on the cells between ``edges`` takes:
    each cell's at its two ends for the parts put in before it (the one
    at the start, one at each inspection and each cell before it), and
    one for its own, and each
    inspection's for those parts and each piece of its failure time (one
    more than the inspections within ``pf`` before it)."""
    cells = edges.size - 1
    met = np.searchsorted(rounds, edges[:-1], side="right")
    # Each part's survival at the cell's two ends, and the cell's own.
    work = float(np.sum(3.0 + 2.0 * (np.arange(cells) + met)))
    k = np.arange(rounds.size)
    before = np.searchsorted(edges, rounds, side="right") - 1
    near = k - np.searchsorted(rounds + pf, rounds, side="right")
    return work + float(np.sum((near + 2.0) * (1.0 + k + before)))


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
    if rounds.size > MAX_ROUNDS:
        raise NotImplementedError(
            f"{rounds.size} inspections in the window: at most "
            f"{MAX_ROUNDS} are worked out. Value a shorter window (an "
            "earlier forecast end) or inspections less often (the task's "
            "every), or, for one even interval in the long run, use "
            "on_condition."
        )
    if not window > 0.0:
        return _Solved(float(window), rounds, None, None)

    def survival(times) -> np.ndarray:
        return _survival_at(model, times)

    if not survival(np.array([age]))[0] > 0.0:
        raise ValueError(
            f"The part has no chance of reaching age={age:g}: give the "
            "age of a working part."
        )
    cuts, counts = _cuts(rounds, window, pf)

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

    def halving(steps: np.ndarray) -> float:
        # The halving stops as it always has (UC-90's numbers are as
        # they were, to the bit): twice the last grid's edges, times as
        # many more and the rounds. ``_work`` is the refusal's alone.
        cells = float(steps.sum()) + 2.0
        return cells * (cells + rounds.size)

    def close(fine: _Pass, coarse: _Pass) -> bool:
        solved = _Solved(float(window), rounds, fine, coarse)
        failures = float(solved.failures(np.array([window]))[0])
        return solved.failures_error <= tolerance * failures and (
            solved.found_error <= tolerance * float(solved.found.sum())
        )

    fine, coarse = refined(
        lambda steps: _solve(
            survival, age, rounds, window, pf, p, _edges(cuts, steps)
        ),
        counts,
        close,
        halving,
    )
    return _Solved(float(window), rounds, fine, coarse)
