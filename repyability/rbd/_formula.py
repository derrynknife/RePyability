"""Groups of units worked out by a formula: standby with spares, and units
that share a load.

**A life as a sum.** Whatever its distribution, a unit's reliability up to
any age asked about is, as closely as wanted, a sum of a few exponentials,

    ``R(x) = sum_j share_j exp(-rate_j x)``,

as the sine is of its series. (Its transform is then a ratio of two products
of so many factors, and each one more divides what is left out by a number:
ten to thirty give six to ten digits.) The rates and shares are complex, in
conjugate pairs, and are no chances of their own. ``in_exponentials`` finds
them for all of a group's units at once, with the *same rates* for every
unit, from the matrix of the values ``R(x + y)``: its singular values say how
many are needed, and a second one, of the slopes, what the rates are (S. Y.
Kung, *A new identification and model reduction algorithm via singular value
decomposition*, 12th Asilomar Conference on Circuits, Systems and Computers,
1978; G. Beylkin and L. Monzon, *On approximation of functions by exponential
sums*, Applied and Computational Harmonic Analysis 19(1), 2005, 17-48).

**A group of them.** While units run, a product of exponentials is another,
so each integral over when a unit failed is one of an exponential, done by
hand. What is left is algebra. With the same rates for every unit, which of
them runs does not have to be told: ``k`` running units are a polynomial of
degree ``k`` in the rates' variables (``Alike``), whose terms fall at the sum
of their rates; a failure is its derivative, and a unit put in multiplies it
by the sum of its shares. Units that share a load speed up as others fail,
which multiplies the rates; those that answer to the load in the same way
need not be told apart either.

**The answer** is the transform of the group's reliability, so built, at the
points of a circle (``Circle``), whose Fourier transform is the numbers
``g_n`` of a sum at any time,

    ``R(t) = exp((lean - c) t) sum_n g_n L_n(2 c t)``,

with Laguerre's polynomials ``L_n`` (W. T. Weeks, *Numerical inversion of
Laplace transforms using Laguerre functions*, Journal of the ACM 13(3), 1966,
419-429). A spare that ages as it waits has another exponential in the time
that it is called, which moves the transform along by its rate.

**Small chances.** An error is a share of what is written as a sum, so for a
time ``t`` at which little has failed, or little is left, the lives are
weighed by an exponential that evens the group's answer out about ``t``
(``tilt``), and followed only up to such ages as are reached by then. The
times are cut into bands, each with a tilt and sums of its own
(``ByFormula``), and each is worked out with more and more exponentials until
two agree.

That the answer of such a group differs from the exact one by no more than
the lives' sums do from the lives, for any lives, and that there are sums as
close as wanted, is proved in ``docs/proofs/lean`` (``Formula.lean``).
"""

import functools
import math
import warnings
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
from scipy import linalg, sparse

from repyability.utils.wrappers import outside_level

from ._common import _cdf_values, _sf_values
from ._mean_lifetime import model_breaks
from ._measures import _own_density
from ._model_utils import (
    MODEL_ERRORS,
    dead_apart,
    never_fails,
    nonparametric,
)
from ._twice import Complex, Twice, roots, rows

#: Gauss's points on each piece of the ages that a life is asked at.
_POINTS = 16
#: From one level to the next: how closely the lives are followed, on how
#: many numbers the group's answer is, and whether it is worked with twice the
#: digits (from ``_TWICE`` on, as far out its terms all but cancel). How close
#: two levels must come: the chances, as a share of the smaller one (of
#: working or not), and the density, as a share of itself.
_LEVELS = (
    (1e-7, 108, False),
    (1e-9, 162, False),
    (1e-10, 121, True),
    (1e-12, 144, True),
    (1e-13, 200, True),
)
_TWICE = 2
#: How many e-folds the chances change by over a band, with floats and with
#: twice the digits; and how many the time does, at most, before and after
#: the middle.
_WIDE, _LONG = (5.0, 8.0), (0.7, 0.8)
_CLOSE = np.array([5e-5, 3e-4])
#: How far apart the last two may be: beyond, the formula does not tell.
_ALLOWED = np.array([3e-4, 6e-4])
#: How far to the right of all that grows a group's transform is taken, and
#: how many numbers go to the time asked about.
_DAMPED, _SPREAD = 5.0, 0.6
#: The most terms that a group may be in at once.
MOST = 60_000
#: A chance that is as good as none: of working, and of having failed (the
#: first is one less the second where it is read, so has fewer digits); and
#: what is right to within ``_ALLOWED`` of this is right.
_NONE, _LEAST = (1e-13, 1e-16), (3e-9, 3e-12)
#: How little (in e-folds, over as long again) is as good as no change.
_FLAT = 1e-7
#: How narrow a life may be, from when a tenth have ended to when a tenth are
#: left, and how soon that tenth may end: as shares of its median. (A sum of
#: exponentials takes too many terms to follow others.)
_NARROW, _SOON = 0.45, 0.06


class Life(NamedTuple):
    """A unit's life: the chances that it ``works`` and that it has failed
    (``fails``) at an age, and its density (``dense``), each worked out as
    itself, of those of its units that are not ``dead`` on arrival, of which
    a share ``never`` fail; and its ``median``."""

    works: Callable[[np.ndarray], np.ndarray]
    fails: Callable[[np.ndarray], np.ndarray]
    dense: Callable[[np.ndarray], Optional[np.ndarray]]
    dead: float
    never: float
    median: float


def life_of(model) -> Optional[Life]:
    """A ``model`` as a life that a sum of exponentials follows well, or
    None: one with a density that never jumps, neither all but fixed nor
    with many that fail next to at once."""
    if nonparametric(model):
        return None
    live, dead = dead_apart(model)
    at = np.asarray(model_breaks(live), dtype=float)
    if np.any(at[np.isfinite(at)] > 0.0):
        return None
    never = never_fails(live)
    try:
        with np.errstate(all="ignore"):
            early, median, late = np.asarray(
                live.qf((1.0 - never) * np.array([0.1, 0.5, 0.9])), dtype=float
            )
    except MODEL_ERRORS:
        return None
    known = 0.0 < median < math.inf and math.isfinite(late)
    known = known and late - early > _NARROW * median
    if (
        not known
        or early < _SOON * median
        or _own_density(live, np.full(1, median)) is None
    ):
        return None
    return Life(
        functools.partial(_sf_values, live.sf),
        functools.partial(_cdf_values, live),
        functools.partial(_own_density, live),
        dead,
        never,
        float(median),
    )


class Sums(NamedTuple):
    """Lives as sums of exponentials of the same ``rates``: each one's
    ``shares`` (a row)."""

    rates: np.ndarray
    shares: np.ndarray


class Unfollowed(ArithmeticError):
    """A life is no sum of so few exponentials."""


@functools.lru_cache(maxsize=None)
def _ages() -> Tuple[np.ndarray, np.ndarray]:
    """Gauss's points and weights over (0, 1), on pieces that are shorter
    towards 0, where a life may start as any power."""
    x, weights = np.polynomial.legendre.leggauss(_POINTS)
    edges = np.concatenate(
        ([0.0], 2.0 ** -np.arange(24.0, 4.0, -4.0))
        + (np.array([1, 2, 4, 8, 12, 16]) / 16.0,)
    )
    a, b = edges[:-1, None], edges[1:, None]
    points = a + (b - a) * (1.0 + x) / 2.0
    return points.ravel(), ((b - a) * weights / 2.0).ravel()


class Followed:
    """``lives`` up to the age ``end``, weighed by ``exp(-tilt x)``: of the
    chance of having failed with a ``tilt`` above 0, and of that of working
    with any other (see the module's notes)."""

    def __init__(self, lives: Sequence[Life], end: float, tilt: float):
        self.tilt, self.failed = tilt, tilt > 0.0
        points, weights = _ages()
        x, root = points * end / 2.0, np.sqrt(weights)
        ages, where = np.unique(x[:, None] + x, return_inverse=True)
        both = root[:, None] * root
        values, slopes = [], []
        for life in lives:
            value = self._chance(life, ages)
            slope = -np.asarray(life.dense(ages)) * np.exp(-tilt * ages)
            slope -= tilt * value
            value, slope = value[where] * both, slope[where] * both
            size = np.linalg.norm(value)
            if not (size > 0.0 and np.isfinite(slope).all()):
                raise Unfollowed
            values.append(value / size)
            slopes.append(slope / size)
        try:
            self._u, self._size, self._vt = linalg.svd(
                np.concatenate(values), full_matrices=False
            )
        except (np.linalg.LinAlgError, ValueError):
            raise Unfollowed from None
        self._slopes = self._u.T @ np.concatenate(slopes) @ self._vt.T
        self._x, self._root = points * end, root
        self._values = [self._chance(life, self._x) * root for life in lives]

    def _chance(self, life: Life, x: np.ndarray) -> np.ndarray:
        value = -life.fails(x) if self.failed else life.works(x)
        return value * np.exp(-self.tilt * x)

    def as_sums(self, tol: float) -> Sums:
        """Them as sums of exponentials, as close as ``tol`` to each."""
        size = self._size
        without = np.cumsum(size[::-1])[::-1] - size
        kept = int(np.argmax(2.0 * without <= tol * size[0])) + 1
        scale = np.sqrt(size[:kept])
        rates = -np.linalg.eigvals(
            self._slopes[:kept, :kept] / scale[:, None] / scale
        )
        # Each one's shares are those that come closest to it.
        with np.errstate(over="ignore", invalid="ignore"):
            terms = np.exp(-np.outer(self._x, rates)) * self._root[:, None]
        if not np.isfinite(terms).all():
            raise Unfollowed
        terms = np.concatenate([terms.real, -terms.imag], axis=1)
        largest = np.linalg.norm(terms, axis=0)
        largest[largest == 0.0] = 1.0
        found = np.linalg.lstsq(
            terms / largest, np.transpose(self._values), rcond=1e-14
        )[0].T
        found = found / largest
        shares = found[:, :kept] + 1j * found[:, kept:]
        shares = (shares + shares[:, pairs(rates)].conj()) / 2.0
        rates = rates - self.tilt
        if self.failed:  # one less the chance of having failed
            ones = np.ones(len(shares))
            rates = np.append(rates, 0.0)
            shares = np.column_stack([shares, ones])
        return Sums(rates, shares)


def pairs(rates: np.ndarray) -> np.ndarray:
    """Where the conjugate of each of the ``rates`` is among them."""
    return np.argmin(np.abs(rates[:, None] - rates.conj()), axis=0)


class Alike:
    """What ``count`` units may be in, each in one of so many ``terms``,
    whichever is which: the terms of a polynomial of that degree
    (``full``, a row each: its variables, in order), and of the degree
    below (``less``)."""

    def __init__(self, terms: int, count: int):
        self.terms, self.count = terms, count
        self._places = np.array(
            [
                [math.comb(c + m, m + 1) for c in range(terms)]
                for m in range(count)
            ],
            dtype=np.intp,
        ).reshape(count, terms)
        self.full, self.less = self._rows(count), self._rows(count - 1)
        each, every = np.arange(terms), np.arange(len(self.less))
        #: Where each of ``less`` with one more of each term is in ``full``,
        #: and how many of that term it then has.
        self.up = np.array(
            [
                self._place(
                    np.column_stack([self.less, np.full(len(every), j)])
                )
                for j in each
            ]
        )
        self._many = np.array(
            [(self.less == j).sum(axis=1) + 1.0 for j in each]
        )
        self._from = np.broadcast_to(every, self.up.shape)

    def _rows(self, count: int) -> np.ndarray:
        rows = np.zeros((1, 0), dtype=np.intp)
        for i in range(count):
            last = np.tile(np.arange(self.terms), len(rows))
            rows = np.column_stack([np.repeat(rows, self.terms, axis=0), last])
            if i:
                rows = rows[rows[:, -1] >= rows[:, -2]]
        return rows[np.argsort(self._place(rows))]

    def _place(self, rows: np.ndarray) -> np.ndarray:
        """Where each of the ``rows`` of variables is among those in order."""
        out = np.zeros(len(rows), dtype=np.intp)
        for m, column in enumerate(np.sort(rows, axis=1).T):
            out += self._places[m][column]
        return out

    def ends(self, rates: np.ndarray) -> Callable[[Any], Any]:
        """What takes the group (terms by row) to what is left as one of them
        ends, each at its term's rate."""
        size = (len(self.less), len(self.full))
        each = (self._many * rates[:, None]).ravel()
        at = (self._from.ravel(), self.up.ravel())
        by = sparse.csr_array((each, at), shape=size)

        def end(x):
            if isinstance(x, np.ndarray):
                return by @ x
            out = Complex.of(np.zeros((size[0], x.shape[1])))
            for up, many, rate in zip(self.up, self._many, rates):
                out = out + x[up] * many[:, None] * rate
            return out

        return end

    def begin(self, shares: np.ndarray, x):
        """What one fewer (``x``, terms by row) come to as one more begins
        with its ``shares``."""
        size = (len(self.full), len(self.less))
        if isinstance(x, np.ndarray):
            each = np.repeat(shares, len(self.less))
            at = (self.up.ravel(), self._from.ravel())
            return sparse.csr_array((each, at), shape=size) @ x
        out = Complex.of(np.zeros((size[0], x.shape[1])))
        for up, share in zip(self.up, shares):
            out[up] = out[up] + x * share
        return out

    def twins(self, pair: np.ndarray) -> np.ndarray:
        """Where the conjugate of each of ``less`` is among them."""
        if self.count == 1:
            return np.zeros(1, dtype=np.intp)
        return self._place(pair[self.less])


@functools.lru_cache(maxsize=32)
def alike(terms: int, count: int) -> Alike:
    """``Alike``, kept."""
    return Alike(terms, count)


class Circle:
    """Functions of the time as sums ``exp((lean - c) t) sum_n g_n L_n(2 c
    t)`` of so ``many`` numbers, told by their transforms at the points ``s``
    (the upper half of a circle: the lower is its conjugate), whose real part
    is ``lean``; worked with ``twice`` the digits, or with floats."""

    def __init__(self, c: float, lean: float, many: int, twice: bool):
        self.c, self.lean, self.many = c, lean, many
        self.twice = twice
        z = roots(4 * many)[1 : 2 * many : 2]
        if not twice:
            z = z.real.rounded() + 1j * z.imag.rounded()
        self.s = (z + 1.0) / (1.0 - z) * c + lean
        self._weight = 1.0 / (1.0 - z) * (2.0 * c)

    def numbers(self, at_s, twins=None):
        """The numbers of the functions with the transforms ``at_s`` (a row
        each), each of them real, or the conjugate of the one that ``twins``
        says."""
        many, upper = self.many, at_s * self._weight
        lower = (upper if twins is None else upper[twins]).conj()
        if self.twice:
            back = _back(many)
            out = upper @ back + lower @ back.conj()
        else:
            each = np.concatenate([upper, lower[..., ::-1]], axis=-1)
            out = np.fft.fft(each)[..., :many] / (2 * many)
            out = out * np.exp(-0.5j * np.pi * np.arange(many) / many)
        return out.real if twins is None else out

    def transform(self, s):
        """What takes the numbers to the transforms at other points ``s``,
        whose real part is ``lean`` or more (a column each)."""
        off = s - self.lean
        z = (off - self.c) / (off + self.c)
        powers = [(1.0 - z) / (2.0 * self.c)]
        for _ in range(1, self.many):
            powers.append(powers[-1] * z)
        return rows(powers)

    def at(self, numbers, t: np.ndarray) -> np.ndarray:
        """The sum of the ``numbers`` (of one function) at the times ``t``."""
        now = np.exp((self.lean - self.c) * t)
        x = 2.0 * self.c * t
        if self.twice:
            now, x = Twice(now), Twice(t) * (2.0 * self.c)
        before, out = now * 0.0, now * numbers[0]
        for n in range(1, self.many):
            before, now = now, ((2 * n - 1 - x) * now - before * (n - 1)) / n
            out = out + now * numbers[n]
        return out.rounded() if self.twice else out


@functools.lru_cache(maxsize=8)
def _back(many: int) -> Complex:
    """What takes the transforms at the upper points of a ``Circle`` to its
    numbers, with twice the digits."""
    turns = np.outer(2 * np.arange(many) + 1, np.arange(many)) % (4 * many)
    return roots(4 * many)[turns].conj() / float(2 * many)


class Answer(NamedTuple):
    """A group followed about some times: its ``circle``, and the numbers of
    its density and of the chance that it works or, of a tilt above 0, that
    it has failed since 0."""

    circle: Circle
    density: Any
    chance: Any

    def read(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The chance, and the density, at the times ``t``."""
        return self.circle.at(self.chance, t), self.circle.at(self.density, t)


class Band(NamedTuple):
    """The times from ``low`` to ``high``: the ``answer`` there, how far its
    chances and its density were ``apart`` from the level's before, and how
    many of the levels it took."""

    low: float
    high: float
    answer: Optional[Answer]
    apart: np.ndarray
    levels: int


class Edge(NamedTuple):
    """The end of a band: the ``time``, the ``chance`` that is small on that
    side (of having failed since 0, or of working), and how steep it is: how
    many e-folds it changes by in as many of the time (``slope``)."""

    time: float
    chance: float
    slope: float


class ByFormula:
    """The lifetime distribution of a group by the formula (see the module's
    notes), worked out where it is asked for: ``sf``, ``ff``, ``df`` and
    ``mean``. Where two levels do not come to agree (mostly late, where next
    to none are left) the formula does not tell, and the group is read from
    ``otherwise``, which makes its lifetime another way; without one, what is
    read there warns.

    A subclass gives its ``lives``; ``at_once``, the chance that it fails at
    0; ``lasting``, how many units that never fail keep it working for good;
    ``typical``, a length of time on the group's scale; ``hours``, how many
    units age at a time; and ``_solve``."""

    route = "numerical"
    how = ""
    #: Whether its reliability is a formula, and no table of numbers.
    analytic = True
    lives: List[Life]
    at_once: float
    lasting: int
    typical: float
    hours: float
    otherwise: Optional[Callable[[], Any]] = None

    def _solve(
        self, sums: Sums, until: float, tilt: float, many: int, twice: bool
    ):
        """The group's ``Answer`` about ``until``, of its lives as ``sums``,
        weighed by a ``tilt`` in all, on so ``many`` numbers, worked with
        ``twice`` the digits or not."""
        raise NotImplementedError

    @functools.cached_property
    def _other(self) -> Any:
        return None if self.otherwise is None else self.otherwise()

    # -- the bands ---------------------------------------------------------

    @functools.cached_property
    def _middle(self) -> Tuple[Edge, Edge]:
        """The time by which half of the groups that ever fail have, as the
        end of the bands after it and before it."""
        until, (tol, many, twice) = self.typical, _LEVELS[0]
        for _ in range(200):
            t = until * np.linspace(0.02, 1.0, 50)
            sums = Followed(self.lives, 2.0 * until, 0.0).as_sums(tol)
            works, dense = self._solve(sums, until, 0.0, many, twice).read(t)
            if works[-1] < 0.4 or until * dense[-1] < 1e-3 * works[-1]:
                break
            until *= 2.0
        half = 0.5 * (1.0 - self.at_once)
        if works[-1] >= 0.4:
            half += 0.5 * works[-1]
        i = int(np.argmax(works <= half * (1.0 + 1e-9)))
        t0, w, d = float(t[i]), float(works[i]), max(float(dense[i]), 0.0)
        failed = 1.0 - self.at_once - w
        return (
            Edge(t0, w, t0 * d / w),
            Edge(t0, failed, t0 * d / max(failed, 1e-3)),
        )

    def _followed(self, until: float, tilt: float) -> Followed:
        """Its lives about ``until``, up to an age after which what is
        written of them grows no faster than it must (each goes on beyond
        that age as it likes: the group's answer does not depend on it)."""
        best, least = None, math.inf
        for more in (2.0, 4.0, 8.0) if tilt > 0.0 else (2.0, 1.2, 3.0):
            try:
                lives = Followed(self.lives, more * until, tilt / self.hours)
                rates = lives.as_sums(_LEVELS[0][0]).rates
            except Unfollowed:
                continue
            grows = self.hours * until * -rates.real.min() - tilt * until
            if grows < least:
                best, least = lives, grows
            if grows < 2.0:
                break
        if best is None:
            raise Unfollowed
        return best

    def _band(self, low: float, high: float, tilt: float, level: int) -> Band:
        """The band from ``low`` to ``high``, the levels tightened, from
        ``level`` on, until two agree on it."""
        t = np.geomspace(low, high, 9)
        best, apart, before = None, np.full(2, math.inf), None
        try:
            lives = self._followed(high, tilt)
        except Unfollowed:
            return Band(low, high, None, apart, level)
        while level < len(_LEVELS):
            tol, many, twice = _LEVELS[level]
            level += 1
            try:
                sums = lives.as_sums(tol)
                answer = self._solve(sums, high, tilt, many, twice)
            except Unfollowed:
                break
            chance, dense = answer.read(t)
            if not (np.all(chance > 0.0) and np.isfinite(dense).all()):
                before = None
                continue
            if before is not None:
                least = np.minimum(chance, np.maximum(1.0 - chance, 1e-300))
                moved = np.abs(chance - before[0]), np.abs(dense - before[1])
                rate = np.maximum(np.abs(dense), 1e-300)
                floor = _LEAST[tilt > 0.0]
                off = np.array(
                    [
                        np.max(moved[0] / np.maximum(least, floor)),
                        np.max(moved[1] / np.maximum(rate, floor / t)),
                    ]
                )
                if np.max(off / _CLOSE) < np.max(apart / _CLOSE):
                    best, apart = answer, off
                # (Where next to nothing fails, its rate is let be.)
                if np.max(moved[0] / least) <= _CLOSE[0] and (
                    np.max(moved[1] / rate) <= _CLOSE[1]
                    or np.max(moved[1] * t / least) < 1e-9
                ):
                    break
            before = chance, dense
        return Band(low, high, best, apart, level)

    def _edge(self, band: Band, time: float) -> Edge:
        """Where the bands go on from, at an end of the last one."""
        if band.answer is None:
            return Edge(time, 0.0, 0.0)
        chance, dense = (
            float(x[0]) for x in band.answer.read(np.full(1, time))
        )
        slope = time * max(dense, 0.0) / chance if chance > 0.0 else 0.0
        return Edge(time, max(chance, 0.0), slope)

    @functools.cached_property
    def _bands(self) -> Tuple[List[Tuple[Band, Edge]], ...]:
        """The bands so far, after the middle and before it, each with where
        the next goes on from."""
        return [], []

    def _last(self, early: bool) -> Edge:
        bands = self._bands[early]
        return bands[-1][1] if bands else self._middle[early]

    def _told(self, early: bool) -> bool:
        """Whether the formula tells the chances in all the bands so far."""
        bands = self._bands[early]
        return not bands or bands[-1][0].apart[0] <= _ALLOWED[0]

    def _reach(self, t: float, early: bool) -> None:
        """Work out the bands as far as the time ``t``, or as the formula
        tells."""
        while True:
            edge = self._last(early)
            # (Beyond, next to nothing is left, or nothing changes.)
            over = edge.chance < _NONE[early] or edge.slope < _FLAT
            if over or (t >= edge.time if early else t <= edge.time):
                return
            if self.otherwise is not None and not self._told(early):
                return
            bands = self._bands[early]
            twice = bool(bands) and bands[-1][0].levels > _TWICE
            steep, tilt = max(edge.slope, 0.2), -0.7 * edge.slope / edge.time
            if early:
                tilt = 1.2 * steep / edge.time
            level, share = _TWICE if twice else 0, 1.0
            while True:
                on = min(_LONG[early], _WIDE[twice] / steep) * share
                low, high = edge.time, edge.time * math.exp(on)
                if early:
                    low, high = edge.time * math.exp(-on), edge.time
                band = self._band(low, high, tilt, level)
                if band.apart[0] <= _ALLOWED[0] or share < 0.2:
                    break
                level, share = _TWICE, 0.5 * share
            self._bands[early].append(
                (band, self._edge(band, low if early else high))
            )

    # -- what is read from them --------------------------------------------

    def _read(self, x, what: str) -> np.ndarray:
        """``what`` is asked (``sf``, ``ff`` or ``df``) at the times ``x``."""
        t = np.asarray(x, dtype=float)
        flat = t.ravel()
        out = np.where(np.isnan(flat), np.nan, 1.0 if what == "sf" else 0.0)
        if what != "df":
            out[flat >= 0.0] = (
                self.at_once if what == "ff" else 1.0 - self.at_once
            )
        some = flat > 0.0
        if some.any() and self.at_once < 1.0:
            apart = np.zeros(flat.shape)
            try:
                middle = self._middle[0].time
            except Unfollowed:
                apart[some] = math.inf
            else:
                for early in (True, False):
                    here = np.flatnonzero(some & ((flat <= middle) == early))
                    if len(here):
                        out[here], apart[here] = self._side(
                            flat[here], early, what
                        )
            lost = apart > _ALLOWED[int(what == "df")]
            if lost.any() and self._other is not None:
                out[lost] = getattr(self._other, what)(flat[lost])
            elif lost.any():
                self._warn()
        return out.reshape(t.shape)[()]

    @staticmethod
    def _warn() -> None:
        warnings.warn(
            "The reliability of a group of units (standby, or a shared load) "
            "did not settle at some of the times asked: next to none are "
            "left there, or a life is too uneven for its formula. It may be "
            "off by more than docs/accuracy.md allows: check it against draws "
            "(`random`).",
            RuntimeWarning,
            stacklevel=outside_level(),
        )

    def _side(self, t, early, what) -> Tuple[np.ndarray, np.ndarray]:
        """``what`` is asked at the times ``t`` on one side of the middle,
        and how far apart two levels of it are."""
        self._reach(float(t.min() if early else t.max()), early)
        chance, dense, apart = np.zeros((3, len(t)))
        left = np.ones(len(t), dtype=bool)
        for band, _ in self._bands[early]:
            inside = left & ((t > band.low) if early else (t <= band.high))
            if inside.any():
                apart[inside] = band.apart[int(what == "df")]
                if band.answer is not None:
                    chance[inside], dense[inside] = band.answer.read(t[inside])
                left &= ~inside
        if left.any():
            # Beyond the last band, it goes on as it did there.
            edge, x = self._last(early), t[left]
            with np.errstate(all="ignore"):
                if early:
                    on = edge.chance * (x / edge.time) ** edge.slope
                elif edge.slope < _FLAT:
                    on = np.full(x.shape, edge.chance)
                else:
                    more = np.minimum(x / edge.time - 1.0, 1e300)
                    on = edge.chance * np.exp(-edge.slope * more)
                falls = on * edge.slope / (x if early else edge.time)
            chance[left] = on
            dense[left] = np.where(np.isfinite(falls), falls, 0.0)
            if not self._told(early):
                apart[left] = math.inf
        if what == "df":
            return np.maximum(dense, 0.0), apart
        chance = np.clip(chance, 0.0, 1.0 - self.at_once)
        if early:  # of having failed since 0
            chance = self.at_once + chance
        return chance if early == (what == "ff") else 1.0 - chance, apart

    # -- the distribution --------------------------------------------------

    def sf(self, x, *args, **kwargs):
        return self._read(x, "sf")

    def ff(self, x, *args, **kwargs):
        return self._read(x, "ff")

    def df(self, x):
        return self._read(x, "df")

    @functools.cached_property
    def never_fails(self) -> float:
        """The chance that the group never fails."""
        if sum(life.never > 0.0 for life in self.lives) < self.lasting:
            return 0.0
        if self._other is not None:
            return float(self._other.never_fails)
        return float(self.sf(math.inf))

    @functools.cached_property
    def edges(self) -> np.ndarray:
        """The times between the bands, as far as they matter to the mean."""
        self._mean
        times = [self._middle[0].time]
        for bands in self._bands:
            times += [edge.time for _, edge in bands]
        return np.sort(times)

    @functools.cached_property
    def _mean(self) -> float:
        if self.at_once >= 1.0:
            return 0.0
        if self.never_fails > 0.0:
            return math.inf
        x, weights = np.polynomial.legendre.leggauss(24)
        out = self._middle[0].time
        for early in (True, False):
            a = self._middle[0].time
            while True:
                self._reach(a * (0.99 if early else 1.01), early)
                b, chance, slope = self._last(early)
                if b != a:
                    half = 0.5 * abs(b - a)
                    at = min(a, b) + half * (1.0 + x)
                    lost = self._read(at, "ff" if early else "sf")
                    out += half * float(weights @ lost) * (-1 if early else 1)
                rest = chance * b / (1.0 + slope if early else slope or 0.1)
                if rest < 1e-7 * out:
                    break
                if self.otherwise is not None and not self._told(early):
                    return float(self._other.mean())
                if b == a or slope < _FLAT:
                    break
                a = b
            out += -rest - self.at_once * b if early else rest
        return out

    def mean(self, *args, **kwargs) -> float:
        try:
            return self._mean
        except Unfollowed:
            if self._other is None:
                raise
            return float(self._other.mean())


class StandbyFormula(ByFormula):
    """``k`` units running and spares, each called as one that runs fails: a
    spare ages at ``dormancy`` times the rate as it waits, and one that has
    died by then is passed over; else it is switched in with its chance of
    ``switching``, or the group fails, and then starts with its chance of
    ``starting``, or the next is called."""

    how = "a formula: its units' lives as sums of exponentials"

    def __init__(
        self, lives, k, switching, starting, dormancy, otherwise=None
    ):
        self.lives, self.k, self.lasting = list(lives), k, k
        self.otherwise = otherwise
        self.switching, self.starting = list(switching), list(starting)
        self.dormancy = float(dormancy)
        self.typical = sum(life.median for life in self.lives) / k
        self.hours = k + 0.5 * self.dormancy * (len(self.lives) - k)
        self._dead = np.array([life.dead for life in self.lives])
        self.at_once = self._at_once()

    @staticmethod
    def takes(lives, k: int) -> bool:
        """Whether the group is one that the formula works out: each life is
        a sum of exponentials, and no more run than can be followed."""
        return all(lives) and math.comb(20 + k - 1, k) <= MOST

    def _at_once(self) -> float:
        """The chance that it fails at 0, of units dead on arrival."""
        empty, k = np.ones(1), self.k
        for dead in self._dead[:k]:
            empty = np.convolve(empty, [1.0 - dead, dead])
        out = 0.0
        for dead, works, starts in zip(
            self._dead[k:], self.switching, self.starting
        ):
            out += (1.0 - works) * empty[1:].sum()
            in_place = works * starts * (1.0 - dead)
            called = np.append(0.0, empty[1:])
            empty = np.append(empty[0], np.zeros(k))
            empty += called * (works - in_place)
            empty[:-1] += called[1:] * in_place
        return float(out + empty[1:].sum())

    def _solve(self, sums, until, tilt, many, twice):
        k, spares, kappa = self.k, len(self.lives) - self.k, self.dormancy
        rates, shares = sums
        if math.comb(len(rates) + k - 1, k) > MOST:
            raise Unfollowed
        shares = shares * (1.0 - self._dead)[:, None]
        group, each = alike(len(rates), k), rates
        if twice:
            each = Complex.of(rates)
        falls = sum(each[column] for column in group.full.T)[:, None]
        end, twins = group.ends(rates), group.twins(pairs(rates))
        # What there is grows no faster than this, and a waiting spare's
        # chance as much beside it.
        grows = -rates.real.min()
        lean = max(tilt, k * grows + _DAMPED / until)
        moves = kappa * max(grows, 0.0)
        c = _SPREAD * many / until
        last = Circle(c, lean + spares * moves, many, twice)
        starts = self._starts(rates, shares, twice)
        circle = Circle(c, lean, many, twice)
        runs = called = lost = numbers = works = 0.0
        for m in range(spares + 1):
            if starts[m] is not None:
                runs = starts[m] + runs
            runs = runs / (circle.s + falls)
            works = runs.sum(axis=0) + works
            called, lost = end(runs) + called, works * 0.0 + lost
            if m == spares:
                lost = called.sum(axis=0) + lost
            if m == spares or kappa > 0.0:
                # The chance that it works, and its density, on the last.
                both = circle.numbers(rows([works, lost]))
                if circle.lean != last.lean:
                    both = last.numbers(both @ circle.transform(last.s))
                numbers, works, lost = both + numbers, 0.0, 0.0
            if m == spares:
                break
            s, p, share = self.switching[m], self.starting[m], shares[k + m]
            if kappa == 0.0:
                # It is there, new; or dead on arrival, as it is switched in.
                there = called
                runs = group.begin(s * p * share, called)
                called = called * (s * (1.0 - p * (1.0 - self._dead[k + m])))
            else:
                # It has aged since 0: another exponential in the time.
                after = Circle(c, lean + (m + 1) * moves, many, twice)
                points = each[:, None] * kappa + after.s
                points = rows([after.s[None], points], along=True).ravel()
                called = circle.numbers(called, twins) @ (
                    circle.transform(points)
                )
                there, runs = 0.0, runs * 0.0
                for j, (part, up) in enumerate(zip(share, group.up), 1):
                    one = called[:, j * many : (j + 1) * many] * part
                    there = one + there
                    runs[up] = runs[up] + one
                runs = runs * (s * p)
                called = called[:, :many] - there * (1.0 - s * (1.0 - p))
                circle = after
            if s < 1.0:
                lost = there.sum(axis=0) * (1.0 - s) + lost
        works, density = numbers[0], numbers[1]
        if tilt > 0.0:
            at_s = density[None] @ last.transform(last.s)
            works = last.numbers(at_s / last.s)[0]
        return Answer(last, density, works)

    def _starts(self, rates, shares, twice) -> list:
        """What runs from 0 on, by how many of the spares were called then,
        in the place of units dead on arrival."""
        k, one = self.k, np.ones((1, 1), dtype=complex)
        if twice:
            one = Complex.of(one)
        empty = {0: one}  # by how many are missing
        for i in range(k):
            then: Dict[int, Any] = {}
            for missing, x in empty.items():
                more = alike(len(rates), i - missing + 1).begin(shares[i], x)
                then[missing] = more + then.get(missing, 0.0)
                if self._dead[i] > 0.0:
                    also = x * self._dead[i] + then.get(missing + 1, 0.0)
                    then[missing + 1] = also
            empty = then
        out = [empty.pop(0, None)]
        for m, (s, p) in enumerate(zip(self.switching, self.starting)):
            then = {}
            lost = s * (1.0 - p * (1.0 - self._dead[k + m]))
            for missing, x in empty.items():
                more = alike(len(rates), k - missing + 1).begin(
                    s * p * shares[k + m], x
                )
                then[missing - 1] = more + then.get(missing - 1, 0.0)
                if lost > 0.0:
                    then[missing] = x * lost + then.get(missing, 0.0)
            empty = then
            out.append(empty.pop(0, None))
        return out
