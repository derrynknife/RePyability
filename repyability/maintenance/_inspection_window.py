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
the tolerance.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ._decisions import _survival_at

#: How close the failures and the finds are worked out, as a share of
#: each, by default.
TOLERANCE = 1e-6
#: Steps across the window at the coarsest grid.
_STEPS = 32
#: The most inspections in a window: the work grows with their square.
MAX_ROUNDS = 2000
#: The most cells times sources a grid may take (its work); a finer grid
#: is not tried, and the precision says how close the last one is.
_WORK = 4.0e7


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
        near = np.arange(low, k)
        cuts = np.concatenate([[t], ends_of[near], [t + pf]])
        total = np.zeros(count)
        for i in range(cuts.size - 1):
            # Failing in (cuts[i], cuts[i + 1]], the warning showed at the
            # inspections near[i:], those the part met: each missed.
            met = np.maximum(near.size - np.maximum(i, after - low), 0)
            met = np.minimum(met, near.size - i)
            total += q**met * (R(cuts[i] - s) - R(cuts[i + 1] - s))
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
        flat = times.ravel()
        fine = self.fine.failures(flat)
        both = fine + (fine - self.coarse.failures(flat)) / 3.0
        return np.maximum(both, 0.0).reshape(times.shape)

    @property
    def found(self) -> np.ndarray:
        """The chance each inspection finds a warning."""
        if self.fine is None or self.coarse is None:
            return np.zeros(self.rounds.size)
        both = self.fine.found + (self.fine.found - self.coarse.found) / 3.0
        return np.clip(both, 0.0, 1.0)

    @property
    def failures_error(self) -> float:
        """How far the failures over the window can be out."""
        if self.fine is None or self.coarse is None:
            return 0.0
        return float(abs(self.fine.failed[-1] - self.coarse.failed[-1]))

    @property
    def found_error(self) -> float:
        """How far the finds, in all, can be out."""
        if self.fine is None or self.coarse is None:
            return 0.0
        return float(np.abs(self.fine.found - self.coarse.found).sum())


def _cuts(rounds: np.ndarray, window: float, pf: float):
    """The window cut at the inspections and at each inspection plus
    ``pf``, and each piece's steps at the coarsest grid (about ``window /
    _STEPS`` each)."""
    cuts = np.concatenate([[0.0, window], rounds, rounds + pf])
    cuts = np.unique(cuts[(cuts >= 0.0) & (cuts <= window)])
    counts = np.ceil(np.diff(cuts) / (window / _STEPS)).astype(int)
    return cuts, np.maximum(1, counts)


def _edges(cuts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    pieces = [
        np.linspace(a, b, n + 1)[:-1]
        for a, b, n in zip(cuts[:-1], cuts[1:], counts)
    ]
    return np.concatenate(pieces + [cuts[-1:]])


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
            f"{MAX_ROUNDS} are worked out (the work grows with their "
            "square). Value a shorter window, or, for one even interval "
            "in the long run, use on_condition."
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
    coarse = _solve(survival, age, rounds, window, pf, p, _edges(cuts, counts))
    while True:
        counts = 2 * counts
        edges = _edges(cuts, counts)
        fine = _solve(survival, age, rounds, window, pf, p, edges)
        solved = _Solved(float(window), rounds, fine, coarse)
        failures = float(solved.failures(np.array([window]))[0])
        close = solved.failures_error <= tolerance * failures and (
            solved.found_error <= tolerance * float(solved.found.sum())
        )
        cells = 2.0 * edges.size
        if close or cells * (cells + rounds.size) > _WORK:
            return solved
        coarse = fine
