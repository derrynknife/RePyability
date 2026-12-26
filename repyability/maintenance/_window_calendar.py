"""A part's cost over a window from its state now under a calendar policy,
with its spread (UC-8 and UC-9 of this package's ``README.md``).

The policy is a [`CalendarPolicy`][repyability.CalendarPolicy]: at each
opportunity of its calendar it replaces the part if the part is at least
that time's threshold age. So a unit put in new at time ``s`` is next
replaced as planned at a time ``pi(s)`` the policy fixes, at that
opportunity's price, unless it fails first. Unlike age replacement, the
cycles differ by when they start, so the counts are worked out by
following the renewals in time rather than by convolving one cycle's
distribution.

**On a grid.** Time is laid on a grid of step ``h``, the policy's own step
halved some number of times, so the planned replacements fall on it. A
failure in a cell renews the part at a time in it, any as likely as another:
half of a cell's failures put in a part at each end of it (the trapezoidal
rule). Each half keeps the side of the grid time that it came from: at an
opportunity that replaces a part of any age, one put in just before is
replaced and one put in at it, or just after, waits for the next, and more are
put in before it, where the parts are old, than after. Where a part put in
later in a cell is too young for the opportunity that one put in sooner is
replaced at, the cell is cut there, and each piece has a planned time of its
own and its share of the cell's failures.

**Before the window** nothing is counted: the parts put in there are followed
event by event, until what they put in is all inside it.

**In the window** the chance that a part is put in about each grid time is
kept by the counts so far: the failures ``i`` and the planned replacements by
kind ``J``. The parts of ``(i, J)`` pass their planned replacements to ``(i, J
+ 1 of its kind)`` and their failures to ``(i + 1, J)``, so all of a count's
are known once those with fewer events are: the counts are taken in that
order, and none needs a sweep in time. A count's failures, by cell, are a
convolution of the parts put in with a new part's chance of failing in each
cell, cut at their planned replacement: ``pi(s)`` keeps one value over runs of
``s``, so one convolution for each value. The parts that get to the window's
end are the count's chance. Counts whose parts add up to less than ``_TAIL``
are dropped, into the precision.

**Precision.** The error of a chance falls as the square of the step, so it
is taken from grids each half as coarse as the last until it settles, as for
the other policies (``_window_cost.in_the_limit``).

**Where nothing is replaced** by the end of the windows (``replaces``: the
policy of a life whose hazard falls never replaces, and no other does before
the first opportunity it uses), the part is run to failure, which has a
grid of its own for a life that is steep at 0.
"""

import math
from typing import Dict, List, Tuple

import numpy as np

#: Counts whose parts add up to less than this are dropped: a hundredth of the
#: least that a chance is held to, 0.1% of 1e-12.
_TAIL = 1e-17

Counts = Tuple[int, Tuple[int, ...]]
NONE: Counts = (0, ())


def check_policy(part, policy) -> None:
    """The policy, checked: a ``CalendarPolicy`` worked out for this
    part's life."""
    from repyability.maintenance._replacement import (
        CalendarPolicy,
        _saved_life,
    )

    if not isinstance(policy, CalendarPolicy):
        raise TypeError(
            "calendar must be the CalendarPolicy of "
            f"NonRepairable.optimal_opportunity_policy; got {policy!r}."
        )
    if policy.life is not None:
        saved = _saved_life(part)
        if saved is not None and saved != policy.life:
            raise ValueError(
                "The calendar policy was worked out for another life, not "
                "the life of this part: work it out for this part, "
                "part.optimal_opportunity_policy(opportunities)."
            )


def grid_step(policy) -> float:
    """The numerical route's grid step: the policy's own."""
    if policy.step is None:
        raise NotImplementedError(
            "A calendar policy worked out by integration has no grid for "
            "the numerical route: work it out with method='dp', or use "
            "method='simulate'."
        )
    return float(policy.step)


class Kinds:
    """The kinds of planned replacement met, in order, with their prices."""

    def __init__(self):
        self.names: List[str] = []
        self.prices: List[float] = []

    def kind(self, name: str, price: float) -> int:
        if name not in self.names:
            self.names.append(name)
            self.prices.append(price)
        return self.names.index(name)

    def full(self, J: Tuple[int, ...]) -> Tuple[int, ...]:
        """``J`` with a place for every kind."""
        return J + (0,) * (len(self.names) - len(J))


def _plus(J: Tuple[int, ...], k: int) -> Tuple[int, ...]:
    """The counts by kind ``J`` with one more of kind ``k``."""
    out = list(J) + [0] * max(k + 1 - len(J), 0)
    out[k] += 1
    return tuple(out)


#: Where a part is put in about a grid time: for one that failed in the cell
#: that ends there, as planned at it, or for one that failed in the next.
BEFORE, AT, AFTER = range(3)


class Planned:
    """When the parts put in about each time of a grid of step ``h``, before
    ``span``, are next replaced as planned: arrays, in the order of the grid
    times ``s`` and of the ``side`` of them, of the ``weight`` of those (of all
    put in there) next replaced at the grid time ``at`` (-1 for never), and
    its kind."""

    def __init__(self, policy, h: float, kinds: Kinds, span: float):
        self.policy, self.h, self.kinds = policy, h, kinds
        n = max(int(math.ceil(span / h - 1e-9)), 1)
        # In cells: the opportunities, and when the youngest that each
        # replaces were put in.
        index = np.arange(int(math.ceil(span / policy.step)) + 1)
        first, _ = policy._table.at(index)
        used = first >= 0
        opportunities = index[used] * policy.step / h
        youngest = np.unique(opportunities - first[used] * policy.step / h)
        youngest = youngest[(youngest > 0.0) & (youngest < n)]
        cuts = np.union1d(np.arange(n + 1.0), youngest)
        start, end = cuts[:-1], cuts[1:]
        middle = 0.5 * (start + end)
        cell, share = middle.astype(np.int64), end - start
        # (All those put in between two of the youngest go together.)
        ends = np.concatenate([[0.0], youngest, [n]])
        failed = self._after(0.5 * (ends[:-1] + ends[1:]))
        failed = failed[np.searchsorted(youngest, middle)]
        # Planned replacements are at the opportunities alone.
        planned = np.rint(opportunities).astype(np.int64)
        planned = planned[planned <= n]
        self.s = np.concatenate([cell, cell + 1, planned])
        side = np.repeat(
            [AFTER, BEFORE, AT], [cell.size, cell.size, planned.size]
        )
        weight = np.concatenate([share, share, np.ones(planned.size)])
        at, kind = np.vstack([failed, failed, self._after(planned)]).T
        order = np.lexsort((side, self.s))
        self.s, self.side, self.weight, self.at, self.kind = (
            each[order] for each in (self.s, side, weight, at, kind)
        )

    def _after(self, put_in: np.ndarray) -> np.ndarray:
        """``after`` for a part put in at each of an array of times, in
        cells: a row for each."""
        times = (put_in * self.h).tolist()
        found = [self.after(t, t) for t in times]
        return np.array(found, dtype=np.int64).reshape(-1, 2)

    def after(self, put_in: float, now: float) -> Tuple[int, int]:
        """The grid time a part put in at ``put_in`` is next replaced at, as
        from ``now`` (-1 for never), and the kind."""
        time, price, name = self.policy._next_planned(put_in, now)
        if name is None or not math.isfinite(time):
            return -1, -1
        return int(round(time / self.h)), self.kinds.kind(name, float(price))


def _shares(h: float, n: int, edge: float) -> np.ndarray:
    """Each cell ``(t_(c-1), t_c]``'s share before ``edge``, for ``c = 0
    .. n`` (cell 0 is empty)."""
    c = np.arange(n + 1)
    return np.clip((edge - (c - 1) * h) / h, 0.0, 1.0)


#: One of a window's edges: when it is, and whether what is due then is done
#: by it (see ``_window_cost._Plan.stood``).
Edge = Tuple[float, bool]


def _past(edge: Edge, h: float) -> float:
    """The time that the planned replacements before an edge are before, on a
    grid of step ``h``: one at the edge, but for rounding, is before it if it
    is done by it, or after it."""
    at, done = edge
    return at + (1e-9 if done else -1e-9) * h


def replaces(policy, age: float, last: Edge) -> bool:
    """Whether the policy replaces a part ``age`` old now by the ``last``
    edge, if it does not fail. (If not, nor any put in after it: at every
    opportunity they are younger.)"""
    time, *_ = policy._next_planned(-age, 0.0)
    return time < _past(last, grid_step(policy))


class _Window:
    """The counts between two edges on a grid of step ``h``."""

    def __init__(self, life, planned: Planned, first: Edge, last: Edge):
        self.life, self.h, h = life, planned.h, planned.h
        (start, _), (end, _) = first, last
        self.first, self.last = _past(first, h), _past(last, h)
        # Grid times 0 .. n, the last at the window's end or after it, and
        # cells 1 .. n.
        self.n = n = max(int(math.ceil(end / h - 1e-9)), 1)
        self.R = life.R(h * np.arange(n + 1))  # a new part's, by cell
        self.d = self.R[:-1] - self.R[1:]
        self.before_start = _shares(h, n, start)[1:]
        self.before_end = _shares(h, n, end)[1:]
        # When the parts put in about each grid time are replaced (-1: not by
        # the window's end), and their chance of getting to that.
        these = slice(int(np.searchsorted(planned.s, n, "right")))
        self.s, self.side = planned.s[these], planned.side[these]
        self.weight, self.kind = planned.weight[these], planned.kind[these]
        at = planned.at[these]
        self.at = np.where(at * h < self.last, at, -1)
        lasts = self.R[np.maximum(self.at - self.s, 0)]
        to_the_end = self._to_the_end(self.R)[self.s]
        self.chance = np.where(self.at < 0, to_the_end, lasts)
        # Those replaced together, by when.
        order = np.argsort(self.at, kind="stable")
        times, begin = np.unique(self.at[order], return_index=True)
        self.together = list(zip(times.tolist(), np.split(order, begin[1:])))
        self.deposits: Dict[Counts, np.ndarray] = {}
        self.final: Dict[Counts, float] = {}
        self.dropped = 0.0

    def _to_the_end(self, lasts: np.ndarray) -> np.ndarray:
        """The chance that a part put in at each grid time, which survives by
        cell as ``lasts``, does to the window's end: on a line between the
        grid times beside it."""
        cells = np.arange(self.n, -1, -1)
        last = self.before_end[-1]
        before = lasts[np.maximum(cells - 1, 0)]
        return last * lasts[cells] + (1.0 - last) * before

    def _put_in(self, key: Counts) -> np.ndarray:
        """The chance that a part is put in about each grid time (a row for
        each side) with the counts ``key`` so far."""
        if key not in self.deposits:
            self.deposits[key] = np.zeros((3, self.n + 1))
        return self.deposits[key]

    def _fail(self, key: Counts, failed: np.ndarray) -> None:
        """Puts in a part for each of the counts ``key`` that ``failed``, by
        cell, half of a cell's at each end of it."""
        one_more = (key[0] + 1, key[1])
        shares = {one_more: self.before_end}
        if key == NONE:  # (Those before the window are not counted.)
            inside = self.before_end - self.before_start
            shares = {NONE: self.before_start, one_more: inside}
        for counts, share in shares.items():
            half = 0.5 * failed * share
            if half.any():
                into = self._put_in(counts)
                into[AFTER, :-1] += half
                into[BEFORE, 1:] += half

    def _reach(self, key: Counts, at: int, kind: int, chance: float) -> None:
        """Parts of the counts ``key`` get, with ``chance``, to their planned
        replacement at the grid time ``at``, or to the window's end (-1)."""
        if at < 0:
            self.final[key] = self.final.get(key, 0.0) + chance
            return
        if key != NONE or at * self.h >= self.first:
            key = (key[0], _plus(key[1], kind))
        self._put_in(key)[AT, at] += chance

    def _count(self, key: Counts) -> None:
        """Passes on the parts put in with the counts ``key``: their failures,
        and those that get to their planned replacements or to the end."""
        from scipy.signal import convolve

        put_in = self.deposits.pop(key)
        total = float(put_in.sum())
        if total < _TAIL:
            self.dropped += total
            return
        put_in = put_in[self.side, self.s] * self.weight
        failed = np.zeros(self.n)
        for at, these in self.together:
            these = these[put_in[these] > 0.0]
            if not these.size:
                continue
            chance = float((put_in[these] * self.chance[these]).sum())
            self._reach(key, at, int(self.kind[these[0]]), chance)
            by = self.n if at < 0 else at
            these = these[self.s[these] < by]  # (Or put in as it is due.)
            one = self.side[these] == AT
            for e in these[one].tolist():
                s = int(self.s[e])
                failed[s:by] += put_in[e] * self.d[: by - s]
            these = these[~one]
            if these.size:
                low = int(self.s[these[0]])
                sources = np.bincount(self.s[these] - low, put_in[these])
                cells = convolve(sources, self.d[: by - low])[: by - low]
                failed[low:by] += np.maximum(cells, 0.0)
        self._fail(key, failed)

    def run(self, first: Tuple[int, int], lasts: np.ndarray) -> None:
        """Follows the part in now, which survives by cell as ``lasts`` and is
        next replaced at the ``first`` grid time, of its kind, and those
        after it."""
        at, kind = first
        if at * self.h >= self.last:
            at = -1
        by = self.n if at < 0 else at
        failed = np.zeros(self.n)
        failed[:by] = lasts[:by] - lasts[1 : by + 1]
        self._fail(NONE, failed)
        chance = self._to_the_end(lasts)[0] if at < 0 else lasts[at]
        self._reach(NONE, at, kind, float(chance))
        # (Those before the window have no counts, event after event.)
        while self.deposits:
            self._count(
                min(self.deposits, key=lambda c: (c[0], sum(c[1]), c[1]))
            )


def window_counts(
    life, planned: Planned, first: Edge, last: Edge
) -> Tuple[Dict[Tuple[int, ...], np.ndarray], float]:
    """The chance of each count between two edges, on the grid of
    ``planned``: for each vector of planned replacements by kind (in the order
    of ``planned.kinds``, up to the last it has any of) that of each number of
    failures; and what was dropped."""
    window = _Window(life, planned, first, last)
    lasts = life.S(planned.h * np.arange(window.n + 1))
    window.run(planned.after(-life.age, 0.0), lasts)
    final = {key: chance for key, chance in window.final.items() if chance}
    rows = max(i for i, _ in final) + 1
    by_vector: Dict[Tuple[int, ...], np.ndarray] = {}
    for (i, J), chance in sorted(final.items()):
        by_vector.setdefault(J, np.zeros(rows))[i] = chance
    return by_vector, window.dropped
