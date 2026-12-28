"""A unit whose repairs undo part of its wear (Kijima's models, ``0 < q < 1``).

A repair leaves the unit at a *virtual age* ``v``, from which its next life
is drawn: it lasts ``x`` more with probability ``R(v + x) / R(v)``. Under
Kijima I a repair undoes a share ``1 - q`` of the age added since the last
one, so that after failures ``x_1, ..., x_n`` apart

``v = q x_1 + ... + q x_n = q s``,

``s`` the time the unit has run (``FailureTimes``). Under Kijima II it undoes
that share of the whole age, ``v = q (v' + x) = q e``, ``e`` the virtual age
the unit failed at (``AgesAtFailure``). Either way, what comes next depends
on the past through that one number alone, and the failures are a chain in
it, one step a failure, however many have gone before. The repairs' lengths
do not touch it: the chain is followed in the time the unit runs, and the
repairs are added after (``_minimal_repair.later_failures``).

``docs/proofs/lean/ImperfectRepair.lean`` proves both reductions, and the
closed form below. Minimal repair (``q = 1``) is the case of a Poisson
process, and keeps its own closed forms (``_minimal_cycle``).

**Kijima II on a power law.** In units of the life's cumulative hazard
``H(t) = (t / alpha) ** beta``, a unit that failed at ``z = H(e)`` fails next
at ``q ** beta z + E``, ``E`` exponential of mean 1, whatever ``z``. The
``n``-th failure's is then the sum of ``r ** j E_j`` over ``j < n``, ``r = q
** beta``, whose moments are products, and

``E[e_n] = alpha Gamma(1 + 1 / beta) prod_{0 < j < n} (1 - q r ** j) / (1 -
r ** j)``.
"""

import math
import weakref
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline

from ._measures import guaranteed
from ._minimal_cycle import Cycle, power_law
from ._minimal_repair import cumulative_hazard, hazard_rate
from ._model_utils import never_fails

#: A cumulative hazard past which a unit has failed (``exp(-40)`` left).
_SURE = 40.0
#: The cumulative hazard at which the lines of a chain start.
_LEAST = 1e-16
#: The steps the lines are laid at, the first at which two agree taken.
_STEPS = (0.25, 0.125, 0.0625)
#: How close the two coarser of three grids come to what all three give,
#: whose own error is a third of theirs at most (where a chance has a kink
#: between the lines), and some hundredth where it is smooth.
_WITHIN = 2e-3
#: What the failures far on may be off by, as a share of them all.
_DRIFT = 5e-4
#: The lines each of three grids takes of the finest's: one in so many.
_SKIPS = (1, 2, 4)
#: The failures a unit is followed to, where it is not followed to a time.
_OFTEN = 400.0
#: How many of its failures after the first have their first times followed
#: closely, for a life that cannot end before a time.
_BEGINS = 8
#: How often it is followed further for the time to a failure to end.
_MOST_TRIES = 6
#: The most lines of a chain, and the most chances of one failure following
#: another it holds.
_MOST_LINES = 40_000
_MOST_CHANCES = 12_000_000
#: What is left of a chance or a mean once it is negligible.
_NEGLIGIBLE = 1e-14


#: The steps of the lines of ages at a failure (see ``AgesAtFailure``), how
#: close two come to the same means, the most lines, and the share of a mean
#: that may lie past the last.
_AGE_STEPS = (0.2, 0.1, 0.05)
_AGES_WITHIN = 1e-5
_MOST_AGES = 4_000
_TAIL = 1e-9
#: The panels an exponential's mean is taken over, and their nodes.
_PANELS = np.array([0.0, 0.5, 1, 2, 3, 4.5, 6.5, 9, 12, 16, 21, 28, _SURE])
_NODES = 5


class Unsettled(NotImplementedError):
    """A chain whose values do not settle, or that is too long to follow."""


def _too_many(what: str) -> Unsettled:
    return Unsettled(f"{what}, more than the numerical solution follows")


def _extrapolated(fine, middle, coarse) -> Tuple[np.ndarray, np.ndarray]:
    """What values on lines of one step, of twice it and of four times it
    close in on as the step falls, their errors in its even powers, at each
    of the first; and at each of the last, what those two alone do."""
    best = (64.0 * fine[::4] - 20.0 * middle[::2] + coarse) / 45.0
    # What is added to the finest is smooth, and small.
    at = np.arange(len(fine))
    added = CubicSpline(at[::4], best - fine[::4])(at)
    return fine + added, (4.0 * middle[::2] - coarse) / 3.0


class _Chain(NamedTuple):
    """One step of the chain on lines ``u``: ``chances[j, i]`` is the mean
    chance that a unit whose last failure fell between lines ``i - 1`` and
    ``i`` has its next by line ``j``, where that is not sure: it is before
    line ``sure[j]``."""

    chances: sparse.csr_matrix
    sure: np.ndarray

    def next(self, by: np.ndarray) -> np.ndarray:
        """The chance of a failure by each line, given its last's."""
        before = np.concatenate(([0.0], by))
        return self.chances @ np.diff(before) + before[self.sure]

    def total(self, by: np.ndarray) -> np.ndarray:
        """The failures expected by each line, the first's chances ``by``:
        what adds up to itself and the first when it is followed by one
        more (``next``), line by line."""
        ends, held = self.chances.indptr, self.chances.data
        out = np.zeros(len(by) + 1)
        rises = np.zeros(len(by))
        for j, first in enumerate(self.sure):
            chances = held[ends[j] : ends[j + 1]]
            known = by[j] + out[first] + chances[:-1] @ rises[first:j]
            own = chances[-1]
            rises[j] = max(known - out[j], 0.0) / (1.0 - own)
            out[j + 1] = out[j] + rises[j]
        return out[1:]


class _ToFailure(NamedTuple):
    """How a unit goes to its ``n``-th failure, by each line."""

    #: The mean time it has run since the first line, by the log of the time
    #: past its ``begin``.
    runs: Callable
    #: Its mean failures.
    failures: np.ndarray
    #: The chance that the ``n``-th has come, and that it has not.
    nth: np.ndarray
    left: np.ndarray


class FailureTimes:
    """When a unit repaired by Kijima I fails, in the time it runs.

    Having failed last once it had run ``s``, it has not failed again once
    it has run ``u`` with probability ``R(q s + u - s) / R(q s)``: the
    chances ``F_k(u)`` of its ``k``-th failure by ``u`` follow each from the
    one before, by one integral over ``s``. They are kept on lines laid
    evenly in the log of the cumulative hazard while it is small (a small
    chance then keeps its digits) and in the failures expected after, at
    three steps, each twice the one before, whose error in even powers of
    the step is taken out.

    The lines go to ``until``, or without one to where it has failed so
    often that its age hardly moves from a failure to the next (``_OFTEN``
    times). From there its failures come at the rate of its life's hazard
    ``h`` at the age it has between them, ``q u`` after a repair and older by
    ``1 - q`` of the time since, ``1 / h(q u)`` on average, so that

    ``E[N(u)] = H(q u) / q + (1 - q) / q log h(q u) + constant``

    but for what falls as one over the failures (``_far``), which is
    checked on the lines' second half; until it holds, they go further.

    ``begin`` is the time before which its ``life`` cannot fail and ``never``
    the chance that it never does.
    """

    def __init__(
        self,
        life,
        q: float,
        begin: float = 0.0,
        never: float = 0.0,
        until: Optional[float] = None,
    ):
        self.life, self.q, self.begin = life, float(q), float(begin)
        self._never = float(never)
        self._follow(self._often() if until is None else float(until))
        #: Whether it goes on failing past the lines.
        ever = np.array([math.exp(700.0)])
        self._goes_on = float(self.hazard(ever)[0]) > self.q * _OFTEN

    def _follow(self, until: float) -> None:
        """Follow it to ``until``."""
        self.until = until
        while not self.hazard(np.array([self.until]))[0] > 0.0:
            self.until *= 2.0
        self._table = self._laid()
        for step in _STEPS:
            self._lay(step)
            first = _failure(self.hazard(self.lines))
            total, rough = _extrapolated(
                *(c.total(first[::k]) for c, k in zip(self._chains, _SKIPS))
            )
            if np.all(np.abs(total[::4] - rough) <= _WITHIN * total[::4]):
                break
        else:
            raise Unsettled(
                "its failures do not settle to one count as the numerical "
                "solution's steps are made finer"
            )
        self._total = np.maximum.accumulate(total)
        self._logs = CubicSpline(np.arange(len(total)), np.log(self._total))
        self._nth: Dict[int, _ToFailure] = {}

    def _further(self, to: float, why: str) -> None:
        """Follow it ``to`` a time, or say ``why`` that is too far."""
        try:
            self._follow(to)
        except NotImplementedError:
            raise _too_many(why) from None

    def hazard(self, x: np.ndarray) -> np.ndarray:
        """Its life's cumulative hazard at each age ``x``."""
        return cumulative_hazard(self.life, x)

    def _often(self) -> float:
        """The time by which it has failed about ``_OFTEN`` times since its
        repairs left it old, or a few times that while they left it nearly
        new, or by which it has as often as it ever will."""
        u = np.exp(np.linspace(-700.0, 700.0, 14_001))
        renewed, often = self._counts(u)
        most = min(_OFTEN, float(often[-1]) * (1.0 - 1e-12))
        enough = (often >= most) | (renewed >= 4.0 * _OFTEN)
        first = int(np.argmax(enough))
        # (Of a life that ends for sure, no further than it is sure to.)
        return float(u[first if np.isfinite(often[first]) else first - 1])

    def _counts(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """About how often it has failed by each of many times ``u``: while
        its repairs leave it nearly new, its lives as short as new ones, and
        of the age they leave it."""
        with np.errstate(over="ignore"):
            whole, often = self.hazard(u), self.hazard(self.q * u)
            often = np.where(np.isfinite(often), often, np.inf)
            gone, apart = -np.diff(np.exp(-whole)), np.diff(u)
            aged = (whole[1:] > 0.1) & (apart > 0.0)
            fails = max(1.0 - self._never, 1e-300)
            thickest = np.max(gone[aged] / apart[aged], initial=0.0) / fails
            new = np.maximum((np.exp(-often) - self._never) / fails, 0.0)
            renewed = np.cumsum(0.5 * (new[1:] + new[:-1]) * apart)
            renewed = thickest * np.concatenate(([0.0], renewed))
            return renewed, often / self.q

    def _laid(self) -> Tuple[np.ndarray, np.ndarray]:
        """The lines' own scale (see the class) as a table over the times."""
        u = _times(self.hazard, self.begin, self.until)
        renewed, often = self._counts(u)
        if not np.all(np.isfinite(often)):
            raise _too_many("its life ends for sure within the window")
        whole = np.minimum(self.hazard(u), _SURE)
        # Its first failures are followed twice as closely as the rest, and
        # the time as long as it may no longer fail.
        first = -10.0 * np.expm1(-often / 10.0) + np.log(u - self.begin)
        # A life that cannot end before ``begin`` has each failure begin at
        # a time of its own, about which its chance is followed closely.
        begins = np.zeros(len(u))
        soonest, close = self.begin, 1e-4 * self.begin
        for _ in range(_BEGINS if self.begin > 0.0 else 0):
            soonest = self.begin + (1.0 - self.q) * soonest
            since = np.maximum(u - soonest, 0.0)
            begins = begins + np.log1p(since / close)
        return u, 2.0 * (np.log(whole) + renewed) + often + first + begins

    def _lay(self, step: float) -> None:
        u, scale = self._table
        n = 4 * math.ceil((scale[-1] - scale[0]) / (4.0 * step))
        if n > _MOST_LINES:
            raise _too_many("it may fail too often in the window")
        self.lines = _spread(u, scale, n)
        self._chains = [self._chain(self.lines[::skip]) for skip in _SKIPS]

    def _chain(self, u: np.ndarray, lasting: bool = False) -> _Chain:
        """The chain on lines ``u``; ``lasting``, the chances that the next
        failure has not come instead, to their own digits."""
        by_hazard = _no_failure if lasting else _failure
        q, since = self.q, self.hazard(self.q * u)
        new = by_hazard(self.hazard(u))
        sure, columns, chances = np.zeros(len(u), int), [], []
        held, at_once = 0, 0.0 if lasting else 1.0
        for j, now in enumerate(u):
            first = sure[j - 1] if j else 0
            to_go = self.hazard(now - (1.0 - q) * u[first : j + 1])
            to_go = np.maximum(to_go - since[first : j + 1], 0.0)
            to_go[-1] = 0.0
            past = int(np.argmax(to_go < _SURE))
            sure[j] = first + past
            by = by_hazard(to_go[past:])
            before = at_once if sure[j] else new[j]
            chances.append(0.5 * (by + np.concatenate(([before], by[:-1]))))
            columns.append(np.arange(sure[j], j + 1))
            held += len(by)
            if held > _MOST_CHANCES:
                raise _too_many("it may fail too often in the window")
        ends = np.concatenate(([0], np.cumsum([len(c) for c in columns])))
        held_by = np.concatenate(chances), np.concatenate(columns), ends
        return _Chain(sparse.csr_matrix(held_by, (len(u), len(u))), sure)

    def _followed(self) -> Iterator[List[np.ndarray]]:
        """The chance of its ``k``-th failure by each line of each grid for
        ``k`` = 1, 2, ..., until it is negligible."""
        first = _failure(self.hazard(self.lines))
        by = [first[::skip] for skip in _SKIPS]
        while by[0][-1] > _NEGLIGIBLE:
            yield by
            by = [chain.next(b) for chain, b in zip(self._chains, by)]

    def _to_failure(self, n: int) -> "_ToFailure":
        """How it goes to its ``n``-th failure (see ``cycle``), kept."""
        if n not in self._nth:
            chains = [self._chain(self.lines[::k], True) for k in _SKIPS]
            failures = np.zeros(len(self.lines))
            left = _no_failure(self.hazard(self.lines))
            for k, by in enumerate(self._followed(), 1):
                nth = np.clip(_extrapolated(*by)[0], 0.0, 1.0)
                failures += nth
                if k == n:
                    break
                still = [
                    chain.chances @ np.diff(b, prepend=0.0)
                    for chain, b in zip(chains, by)
                ]
                left += np.maximum(_extrapolated(*still)[0], 0.0)
            else:
                nth = np.zeros(len(self.lines))
            # (Even in the log of the time, however long the tail.)
            past = self.lines - self.begin
            runs = CubicSpline(np.log(past), left * past).antiderivative()
            self._nth[n] = _ToFailure(runs, failures, nth, left)
        return self._nth[n]

    def _far(self, x: np.ndarray) -> np.ndarray:
        """Its failures by ``x``, but for a constant, once it fails often."""
        aged = self.q * x
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.log(hazard_rate(self.life, aged))
            return (self.hazard(aged) + (1.0 - self.q) * rate) / self.q

    def _reaches(self, x: np.ndarray) -> None:
        """Follow it until its failures by ``x`` go on as ``_far`` has
        them."""
        most = float(np.max(x, initial=0.0))
        while self._goes_on and most > self.until * (1.0 + 1e-12):
            half = np.searchsorted(self._total, 0.5 * self._total[-1])
            ends = self._total[[half, -1]] - self._far(self.lines[[half, -1]])
            if (
                abs(ends[1] - ends[0]) <= _DRIFT * self._total[-1]
                and np.isfinite(self._far(np.array([most]))).all()
            ):
                return
            self._further(
                min(4.0 * self.until, most),
                "it may fail too often in the window",
            )

    def expected(self, x: np.ndarray) -> np.ndarray:
        """Its expected failures by the time it has run each ``x``."""
        x = np.asarray(x, dtype=float)
        self._reaches(x)
        out = np.array(_failure(self.hazard(x)), dtype=float)
        later = x > self.lines[0]
        out[later] = np.exp(self._logs(self._place(x[later])))
        far = x > self.until
        if self._goes_on and far.any():
            since = self._far(np.array([self.until]))
            out[far] = self._total[-1] + self._far(x[far]) - since
        return out

    def rate(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of the time it runs, at each ``x``."""
        x = np.asarray(x, dtype=float)
        self._reaches(x)
        within = np.clip(x, self.lines[0], self.until)
        u, scale = self._table
        first, last = np.log(u[[0, -1]] - self.begin).tolist()
        logs = np.linspace(first, last, 100_001)
        past = np.exp(logs)
        slope = np.interp(self.begin + past, u, scale)
        slope = np.gradient(slope, logs, edge_order=2) / past
        slope = np.interp(within - self.begin, past, slope)
        slope *= (len(self.lines) - 1) / (scale[-1] - scale[0])
        out = (
            self.expected(within) * slope * self._logs(self._place(within), 1)
        )
        # Before the first line it has not failed, but for next to nothing.
        early = x < self.lines[0]
        out[early] = hazard_rate(self.life, x[early])
        far, near = x > self.until, 1e-4
        if not self._goes_on:
            out[far] = 0.0
        elif far.any():
            ends = [self._far(x[far] * (1.0 + k * near)) for k in (-1, 1)]
            out[far] = (ends[1] - ends[0]) / (2.0 * near * x[far])
        return out

    def later(self, x: np.ndarray) -> Iterator[np.ndarray]:
        """The chance of its second failure by the time it has run each
        ``x`` (to ``until``), of its third, and so on, until it is
        negligible."""
        reads = self._reading(x)
        for k, by in enumerate(self._followed()):
            if k:
                yield np.clip(reads @ _extrapolated(*by)[0], 0.0, 1.0)

    def cycle(
        self, n: Optional[int], age: float
    ) -> Tuple[float, float, float, float]:
        """The mean time it runs to its ``n``-th failure (None for never)
        or ``age``, whichever is first, its mean failures by then, and the
        chances that the failure is first and that the age is."""
        if n is None:
            return age, float(self.expected(np.array([age]))[0]), 0.0, 1.0
        if self._never > 0.0 and not math.isfinite(age):
            raise Unsettled(f"it may never reach its failure {n}")
        to, tries = self._to_failure(n), 0
        while age > self.until and to.left[
            -1
        ] * self.until > _TAIL * self._run(to, self.until):
            tries += 1
            if tries > _MOST_TRIES:
                raise _too_many(f"it may take long to fail {n} times")
            self._further(
                age if math.isfinite(age) else 4.0 * self.until,
                f"it may take long to fail {n} times",
            )
            to = self._to_failure(n)
        if age > self.until:
            return self._run(to, self.until), float(n), 1.0, 0.0
        if age <= self.lines[0]:
            # It has not failed, but for next to nothing.
            return age, 0.0, 0.0, 1.0
        reads = self._reading(np.array([age]))
        failures, nth, left = (
            float((reads @ by)[0]) for by in (to.failures, to.nth, to.left)
        )
        return self._run(to, age), failures, nth, left

    def _run(self, to: _ToFailure, x: float) -> float:
        """The mean time it has run by ``x``, a line or later."""
        return float(self.lines[0] + to.runs(math.log(x - self.begin)))

    def _reading(self, x: np.ndarray) -> sparse.csr_matrix:
        """What reads chances on the lines at each ``x``, by the cubic
        through the four lines about it; 0 before the first."""
        inside = np.flatnonzero(x >= self.lines[0])
        place = self._place(x[inside])
        return _cubic(place, inside, len(x), len(self.lines))

    def _place(self, x: np.ndarray) -> np.ndarray:
        """Where each ``x`` is among the lines, the first at 0 and the next
        at 1."""
        u, scale = self._table
        into = np.interp(x, u, scale) - scale[0]
        return into * (len(self.lines) - 1) / (scale[-1] - scale[0])


def _failure(hazard: np.ndarray) -> np.ndarray:
    """The chance of a failure within a cumulative hazard."""
    return -np.expm1(-hazard)


def _no_failure(hazard: np.ndarray) -> np.ndarray:
    """The chance of none."""
    return np.exp(-hazard)


def _times(hazard: Callable, begin: float, until: float) -> np.ndarray:
    """Times to ``until``, close in the log of what they are past ``begin``,
    from where a cumulative hazard is next to nothing, and of what they are
    before ``until``, where that may be a life's end."""
    # (No nearer to the time it can first fail than its digits tell.)
    low = math.log(1e-12 * begin) if begin > 0.0 else -740.0
    high = last = math.log(until - begin)
    start = min(_LEAST, 1e-4 * float(hazard(np.array([until]))[0]))
    for _ in range(100):
        middle = 0.5 * (low + high)
        least = hazard(np.array([begin + math.exp(middle)]))[0]
        low, high = (middle, high) if least < start else (low, middle)
    rises = begin + np.exp(np.linspace(high, last, 200_001))
    ends = until - (until - begin) * np.exp(np.linspace(-_SURE, -1.0, 20_001))
    u = np.unique(np.concatenate((rises, ends)))
    return u[np.concatenate(([True], np.diff(np.log(u - begin)) > 0.0))]


def _spread(u: np.ndarray, scale: np.ndarray, n: int) -> np.ndarray:
    """``n + 1`` lines from the first of the times ``u`` to the last, evenly
    on a ``scale`` of them."""
    lines = np.interp(np.linspace(scale[0], scale[-1], n + 1), scale, u)
    lines[0], lines[-1] = u[0], u[-1]
    if not np.all(np.diff(lines) > 0.0):
        raise _too_many("its failures crowd up to its life's end")
    return lines


class AgesAtFailure:
    """The virtual ages at which a unit repaired by Kijima II fails.

    Failed last at ``c`` it is as old as ``q c`` after its repair, and fails
    by ``e`` with probability ``1 - R(e) / R(q c)`` (none before ``q c``). So
    with ``X`` exponential of mean 1 and ``T`` the age at which ``H(T) =
    H(e) - X``, the chance ``S_{k + 1}(e)`` that its ``k + 1``-th failure
    finds it older than ``e`` is the mean of ``S_k(T / q)`` (of 1 where ``X``
    is past ``H(e)``): a mean over ``X`` by quadrature, of a chance read
    between lines. In the long run the two are one ``S``.

    ``begin`` is the time before which its ``life`` cannot fail. The lines go
    to where next to none are as old.
    """

    def __init__(self, life, q: float, begin: float = 0.0):
        self.life, self.q, self.begin = life, float(q), float(begin)

    def hazard(self, x: np.ndarray) -> np.ndarray:
        """Its life's cumulative hazard at each age ``x``."""
        return cumulative_hazard(self.life, x)

    def means(self, n: int) -> np.ndarray:
        """Its mean virtual age at each of its first ``n`` failures."""

        def first(step: np.ndarray, sure: np.ndarray, new: np.ndarray):
            out = [new]
            for _ in range(1, n):
                out.append(step @ out[-1] + sure)
            return np.array(out)

        return self._settled(first)

    def long_run(self) -> float:
        """Its mean virtual age at a failure in the long run."""

        def lasting(step: np.ndarray, sure: np.ndarray, new: np.ndarray):
            return np.linalg.solve(np.eye(len(sure)) - step, sure)[None]

        return float(self._settled(lasting)[0])

    def _settled(self, chances: Callable) -> np.ndarray:
        last = None
        for step in _AGE_STEPS:
            means = self._means(chances, step)
            if last is not None and np.all(
                np.abs(means - last) <= _AGES_WITHIN * means
            ):
                return means
            last = means
        raise Unsettled(
            "its age at a failure does not settle to one mean as the "
            "numerical solution's steps are made finer"
        )

    def _means(self, chances: Callable, step: float) -> np.ndarray:
        """The mean ages, ``chances`` (a row each) worked out on lines of a
        ``step``, as far as next to none are older."""
        most = _SURE
        while True:
            top = self._reached(most)
            u = _times(self.hazard, self.begin, top)
            whole = self.hazard(u)
            scale = np.log(whole) + 2.0 * np.sqrt(whole)
            n = math.ceil((scale[-1] - scale[0]) / step)
            if n > _MOST_AGES:
                raise _too_many("its repairs undo next to none of its wear")
            lines = _spread(u, scale, n)
            new = np.exp(-self.hazard(lines))
            left = chances(*self._step(u, whole, scale, lines), new)
            spent = CubicSpline(lines, left, axis=1).antiderivative()
            means = lines[0] + np.asarray(spent(lines[-1]), dtype=float)
            if np.all(left[:, -1] * top <= _TAIL * means):
                return means
            most *= 2.0

    def _reached(self, most: float) -> float:
        """The age by which its cumulative hazard is ``most``."""
        low, high = -740.0, 700.0
        for _ in range(100):
            middle = 0.5 * (low + high)
            at = self.hazard(np.array([self.begin + math.exp(middle)]))[0]
            low, high = (middle, high) if at < most else (low, middle)
        if high >= 700.0:
            raise Unsettled(
                "its hazard falls so that it may never fail again, or its "
                "age at a failure has no finite mean"
            )
        return self.begin + math.exp(low)

    def _step(self, u, whole, scale, lines) -> Tuple[np.ndarray, np.ndarray]:
        """What takes a failure's chances on ``lines`` to the next one's: a
        matrix, and what the chances before the first line, all 1, add."""
        to_go = self.hazard(lines)
        nodes, weights = np.polynomial.legendre.leggauss(_NODES)
        # Panels of X from 0, and ever finer towards H(e), about which a
        # repair that undoes nearly all has the chances rise.
        near = 1.0 - 0.5 ** np.arange(1, 40)
        breaks = np.minimum(_PANELS, to_go[:, None])
        breaks = np.sort(
            np.concatenate((breaks, to_go[:, None] * near), axis=1), axis=1
        )
        breaks = np.minimum(breaks, _SURE)
        half = 0.5 * np.diff(breaks, axis=1)[:, :, None]
        x = breaks[:, :-1, None] + half * (nodes + 1.0)
        share = half * weights * np.exp(-x)
        rows = np.broadcast_to(np.arange(len(lines))[:, None, None], x.shape)
        kept = share > 0.0
        x, share, rows = x[kept], share[kept], rows[kept]
        left = np.maximum(to_go[rows] - x, 0.0)
        with np.errstate(divide="ignore"):
            aged = np.interp(
                np.log(left), np.log(whole), np.log(u - self.begin)
            )
        last = (self.begin + np.exp(aged)) / self.q
        known = (last >= u[0]) & (left >= whole[0])
        sure = np.bincount(rows[~known], share[~known], len(lines))
        sure += np.exp(-to_go)
        known &= last <= u[-1]
        place = np.interp(last[known], u, scale) - scale[0]
        place *= (len(lines) - 1) / (scale[-1] - scale[0])
        read = _cubic(place, np.arange(len(place)), len(place), len(lines))
        shares = sparse.csr_matrix(
            (share[known], (rows[known], np.arange(len(place)))),
            (len(lines), len(place)),
        )
        return (shares @ read).toarray(), sure


def _cubic(place, rows, height: int, width: int) -> sparse.csr_matrix:
    """The matrix whose row ``rows[i]`` reads the cubic through the four
    whole numbers about ``place[i]``."""
    first = np.clip(np.floor(place).astype(int) - 1, 0, width - 4)
    p = place - first
    weights = np.stack(
        (
            -(p - 1.0) * (p - 2.0) * (p - 3.0) / 6.0,
            p * (p - 2.0) * (p - 3.0) / 2.0,
            -p * (p - 1.0) * (p - 3.0) / 2.0,
            p * (p - 1.0) * (p - 2.0) / 6.0,
        )
    )
    columns = first + np.arange(4)[:, None]
    return sparse.csr_matrix(
        (weights.ravel(), (np.tile(rows, 4), columns.ravel())), (height, width)
    )


def power_law_ages(alpha: float, beta: float, q: float, n: int) -> np.ndarray:
    """The mean virtual ages at which a unit of a power law's life repaired
    by Kijima II has its first ``n`` failures (see the module's notes)."""
    j, log_r = np.arange(1, n), beta * math.log(q)
    grow = np.expm1(j * log_r + math.log(q)) / np.expm1(j * log_r)
    logs = np.concatenate(([0.0], np.cumsum(np.log(grow))))
    mean = alpha * math.gamma(1.0 + 1.0 / beta)
    return np.asarray(mean * np.exp(logs))


def power_law_long_run(alpha: float, beta: float, q: float) -> float:
    """The mean of ``power_law_ages`` far on, the product to all ``j``."""
    log_r = beta * math.log(q)
    # Each factor left out is within 2 r ** j of 1.
    n = math.ceil(_SURE / -log_r) + 2
    if n > 10_000_000:
        raise _too_many("its repairs undo next to none of its wear")
    return float(power_law_ages(alpha, beta, q, n)[-1])


#: By life, what is worked out for each ``q`` of a repair, kept while the
#: life is: a search over ages of replacement, and each diagram around the
#: same life, asks for the same.
_KEPT: "weakref.WeakKeyDictionary[Any, Dict[Any, Any]]" = (
    weakref.WeakKeyDictionary()
)


def _kept(life, key, make: Callable[[], Any]) -> Any:
    """``make()``, kept with the ``life`` by ``key``; a refusal too."""
    try:
        kept = _KEPT.setdefault(life, {})
    except TypeError:  # not weakly referenced
        kept = {}
    if key not in kept:
        try:
            kept[key] = make()
        except NotImplementedError as why:
            kept[key] = why
    if isinstance(kept[key], NotImplementedError):
        raise type(kept[key])(*kept[key].args)
    return kept[key]


def failure_times(life, q: float, until: Optional[float] = None):
    """The ``FailureTimes`` of a unit of ``life`` repaired by Kijima I: each
    of them to ``until``, or its failures however long it runs."""

    def made() -> FailureTimes:
        return FailureTimes(
            life, q, guaranteed(life), never_fails(life), until
        )

    return made() if until is not None else _kept(life, ("I", q), made)


def cycle(life, kijima: str, q: float, n: Optional[int], age: float) -> Cycle:
    """The replacement cycle of a unit of ``life`` repaired by a ``kijima``
    model with ``q`` below 1 and replaced at its ``n``-th failure (None:
    never) or once it has run for ``age`` (``inf``: never, as always under
    Kijima II), in the time it runs; under Kijima II, never replaced, what
    it runs from a failure to the next in the long run, a cycle of one
    failure."""
    if kijima == "kijima1":
        runs, failures, replaced, maintained = failure_times(life, q).cycle(
            n, age
        )
        return Cycle(runs, failures, replaced, maintained, "numerical")
    power = power_law(life)
    if power is not None:
        route = "exact"
        if n is None:
            ages = np.array([power_law_long_run(*power, q)])
        else:
            ages = power_law_ages(*power, q, n)
    else:
        route = "numerical"

        def made() -> np.ndarray:
            chain = AgesAtFailure(life, q, guaranteed(life))
            return (
                np.array([chain.long_run()]) if n is None else chain.means(n)
            )

        ages = _kept(life, ("II", q, n), made)
    # It fails at the age e, and runs on from q e: to the next failure's
    # age, in the long run as old on average as at the last.
    if n is None:
        return Cycle((1.0 - q) * float(ages[-1]), 1.0, 0.0, 0.0, route)
    runs = float(ages[-1]) + (1.0 - q) * float(np.sum(ages[:-1]))
    return Cycle(runs, float(n), 1.0, 0.0, route)
