"""Hidden failures whose tests or repairs take time, or whose tests can
miss a failure, for any life (#159).

A unit with hidden failures is tested every ``T``. A test of a working unit
takes it off line for a time ``D`` (a planned outage), during which it does
not age. A unit that has failed stays down, unseen, until a test finds it:
that test takes its time ``D``, then the unit is repaired, in a time ``R``,
and a new unit is put into service; the tests that fall in the repair are
not done. A test finds a failure with probability ``coverage``, decided at
the first test after the failure; one it misses stays hidden until the
next full test (every ``per`` tests), which finds every failure.

The tests that find failures are the unit's regeneration points: from one,
a new unit is put into service a time ``rho = D + R`` later, runs through
its tests until it fails, and its failure is found at a later test. That
cycle is followed test by test, by its lags from the test that starts it,
on a grid of step ``h`` across a test interval (``_walk``):

- a unit put into service ``v`` into an interval is of age ``T - v`` at
  the next test;
- a working unit of age ``a`` at a test is off line for the test's time
  ``d``, and of age ``a + T - d`` at the next one;

so its age at its tests is a random walk, whose law (masses ``alpha`` on
the age grid) is followed lag by lag: the unit is working at a test with
probability ``sum_a alpha(a) R(a)``, and has failed ``s`` after it with
probability ``sum_a alpha(a) sum_{d <= s} g(d) (R(a) - R(a + s - d))``, ``g``
the test's time on the grid. Each part of a distribution goes to the two
nearest grid points, its mean kept, and the error of a test's time taken
so falls as ``h ** 2``. A unit goes through its tests in the same way
whichever interval it is put into service in, so one unit's walk is followed
(``_one_unit``), and those put in, over the intervals a repair may last and
the points of each, are convolved with it (``_working``). A
unit with an exponential life needs no ages: it is working, failed or in a
repair at each test, and that chain is followed from test to test instead
(``_Chain``).

In the long run the values follow by renewal-reward over the cycle; with
tests that can miss a failure, over the cycles from each place in the full
tests' period, where the test that ends one falls (a Markov renewal
process). From new, or from a state, the tests that find failures are a
renewal process on the tests, ``r_m = h_m + sum_j r_j q_{m - j}`` (``h`` the
first unit's, ``q`` a cycle's), and the unit's values in each interval
follow from them and the cycle's lags.

When a test is over, and when a unit is back in service, are kept out of
the grid: they are times from a test, exactly, so their CDFs are exact at
any time (a test's time and a repair's together, both spread, by
quadrature: ``_two_times``). In each interval, ``s`` after its test, the
unit is up with probability

``tested * G(s) + sum_l coef[l] * restart.cdf(l, s) - failures(s)``,

``tested`` the probability that it was working at the test, ``G`` the
test's CDF, ``coef[l]`` that the test ``l`` before found a failure (whose
unit is put back into service ``l`` intervals on with ``restart.cdf``),
and ``failures(s)``, on the grid, its expected failures in the interval
by ``s`` (see ``_Rows``). Between the grid's points an exponential life's
failures follow the unit's exposure (``_failed_at``): its rate of failing
is then its rate while it is up, at any time. Any other life's are in
parts, each as smooth as it is: the new units put into service at a fixed
time, by the life's CDF at their exact age; the new units put into
service over a time, by a cubic through their failures on the grid, from
where they start going in (and on a finer grid over the first cells from
there, ``_Restart._fine``); and the units working at the test, by their
failures for each unit of the time they have been back from it, which
changes little, times that time, which is exact (``_Setup.back_by``).

New units' failures on the grid are the life's CDF against when they go
into service (``_Restart.failed``): a density quadratic across each cell
that keeps the cell's probability, mean and spread, against the CDF integrated
over each cell of ages, so that a CDF far from linear across the first
cells of ages (a Weibull's of shape below 1 rises as that power of the
age) is taken as it is. The same density takes them through the test
after and the interval after it (``_Restart.lasting``), where the last
cells' units are still new; from the test after that they are masses on
the age grid, as widely spread as they are (``_Restart.spread``). A unit put
into service at a fixed time is followed on an age grid through its exact
ages.

A share of the units may be dead on arrival, and a share never fail
(``shares``). What is followed is then the life of the others, as a share of
all the units (``_Setup.share``): its walk and its failures are theirs. The
dead ones have failed as they are put into service: they are never up, they
are failures of that instant (an event at an exact time where a unit is put
in at a fixed one: ``TestedCurve.atoms``), and the next test finds them as it
does the interval's others. The units that never fail are up but for their
tests from when they are put in, and end the cycles: the tests that find
failures then die out, and in the long run the unit is one of them.
"""

import math
import weakref
from functools import cached_property, partial
from itertools import islice
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from repyability.utils.vectors import convolved

from . import _near_a_guarantee
from ._block_replacement import (
    _MAX_GRID,
    _MAX_STEPS,
    _MAX_VALUES,
    _UNSUPPORTED,
    _cumulative,
    _Duration,
    _steps,
    _values,
)
from ._common import _cdf_from, _cdf_values
from ._dependent_lifetimes import InTurnSurvival
from ._from_zero import Working, _FromZero, from_zero, some_before_zero
from ._measures import density, life_edges
from ._model_utils import (
    before_nudge,
    distribution_name,
    from_age,
    is_mixture,
    model_mean,
    never_fails,
)
from ._point_availability import (
    _KNOT_PROBABILITIES,
    Atoms,
    Survival,
    _among,
    _beside,
    _cell_integrals,
    _density,
    _events,
    _from,
    _inverted,
    _sf_moments,
    _time_range,
    knots,
)
from ._tabulated import Tabulated, over, tabulated_life
from ._two_times import two_times

#: A unit's chance of still working below which a cycle has ended (its
#: later terms are then exact to rounding).
NEGLIGIBLE = 1e-17
#: The ends of the age walk's masses that hold less than this are dropped,
#: and its masses below the convolutions' rounding, relative to its largest
#: (an FFT's is some 1e-16 of the result's norm, which would otherwise
#: spread the masses by the test's time at every test).
_TRIM = 1e-20
_ROUNDING = 1e-13
#: The most survival values a cycle's walk may take (its lags times the
#: ages each spans) before the values refuse: some seconds' work.
_MAX_EVALUATIONS = 2**27
#: The most tests a unit's replacements are followed over, for its spares.
MAX_RENEWAL_TESTS = 200_000
#: How close the values over time must come to the long run's (a bound on
#: the distance) to be taken to repeat them.
SETTLED = 1e-12
#: And how little of the first unit may be left by then, in service or failed
#: unseen: in the long run there may be all but no unit as old as it is, whose
#: tests and failures are then its own, however few.
_GONE = 1e-16
#: The steps of the grid up to an early first test, at least (within
#: ``_MAX_STEPS`` an interval): a test's time of random length is taken as
#: masses on the grid's points, which is as close as the steps are short
#: against the age of the units tested.
_STEPS_TO_FIRST = 100


def _followed(life) -> bool:
    """Whether a life is one the cycle's grid follows: a surpyval parametric
    distribution with a density, or a mixture of them."""
    name = distribution_name(life)
    fixed = ("ExactEventTime", "FixedEventProbability", "Bernoulli")
    return is_mixture(life) or (name is not None and name not in fixed)


def shares(life) -> Tuple[Any, float, float]:
    """A life with units dead on arrival (``f0``, or that would end before
    0) or that never fail (``lfp_p`` below 1), as the life of its other
    units, and the shares of each; any other as it is."""
    dead, never = _given_shares(life)
    if dead or never:
        whole = {"f0": 0.0, "lfp_p": 1.0}
        none = {name: whole[name] for name in whole if name in life.extras}
        life = from_zero(life.with_params(life.params, **none))
    if isinstance(life, _FromZero):
        life = Working(life)
        dead += (1.0 - dead - never) * life.dead
    return life, dead, never


def _given_shares(life) -> Tuple[float, float]:
    """The shares dead on arrival and that never fail which a life is given
    beside its distribution."""
    if distribution_name(life) is None:
        return 0.0, 0.0
    return float(getattr(life, "f0", 0.0) or 0.0), never_fails(life)


def check(
    life,
    repair,
    test,
    interval: float,
    node=None,
    instead=_UNSUPPORTED,
    upgraded: bool = False,
) -> None:
    """Raise unless a unit with hidden failures has numerical values (see
    ``TestedUnit``): a surpyval parametric life with a density, or a mixture
    of them (with units dead on arrival, or that never fail, unless it is
    ``upgraded``, or the shares are given beside a hazard ratio); a repair
    and a test time each none, fixed or a surpyval parametric model, every
    one ending; and tests over within the interval. Cheap: nothing is
    worked out. ``instead`` ends a refusal, with what to do."""
    where = f"Component {node!r} has hidden failures: their numerical values"
    if not _followed(life):
        raise NotImplementedError(
            f"{where} need a surpyval parametric lifetime with a density, "
            f"and its reliability model is not one. {instead}"
        )
    dead, never = _given_shares(life)
    rated = float(getattr(life, "hr", 1.0) or 1.0) != 1.0
    early = upgraded and some_before_zero(life, interval)
    if (dead or never) and (upgraded or rated) or early:
        some = "are dead on arrival (f0 > 0)" if dead else "never fail (p < 1)"
        if early and not dead:
            some = "are dead on arrival (their life would end before 0)"
        why = "it is upgraded" if upgraded else "its life has a hazard ratio"
        raise NotImplementedError(
            f"{where} do not cover units some of which {some} where {why}. "
            f"{instead}"
        )
    for model, what in ((repair, "repair"), (test, "test")):
        if model is None or distribution_name(model) == "ExactEventTime":
            continue
        if distribution_name(model) is None and not is_mixture(model):
            raise NotImplementedError(
                f"{where} need its {what} time to be a surpyval parametric "
                f"model, which it is not. {instead}"
            )
        if never_fails(model) > 0.0:
            raise NotImplementedError(
                f"{where} need every {what} to end, and some of its never "
                f"do (p < 1). {instead}"
            )
    if test is None:
        return
    duration = _Duration(test, "test", node)
    T = float(interval)
    if not duration.tail() < T:
        chance = 1.0
        if duration.fixed is None:
            chance = float(np.ravel(_values(test.sf, np.array([T])))[0])
        raise NotImplementedError(
            f"{where} need its tests to be over within its test interval "
            "(but for a chance below 1e-12), and they last as long with a "
            f"chance of {chance:.2g}. {instead}"
        )


def _too_long(node, what: str, instead=_UNSUPPORTED) -> NotImplementedError:
    whose = "A tested unit" if node is None else f"Component {node!r}"
    return NotImplementedError(
        f"{whose}: {what}, too long for the numerical values of its hidden "
        f"failures. {instead}"
    )


class _Left:
    """What is left of a repair under way for ``down_for`` (``model`` a
    surpyval model), as a ``_Duration``."""

    fixed = None

    def __init__(self, model, down_for: float):
        self.model = model
        self.down_for = float(down_for)
        self.known = float(
            np.ravel(_values(model.sf, np.array([self.down_for])))[0]
        )

    def sf(self, x) -> np.ndarray:
        return from_age(self.model, self.down_for, self.down_for + x)[0]

    def cdf(self, x) -> np.ndarray:
        return from_age(self.model, self.down_for, self.down_for + x)[1]

    def tail(self) -> float:
        p = 1.0 - 1e-12 * self.known
        q = float(np.ravel(self.model.qf(np.array([p])))[0])
        return max(q - self.down_for, 0.0)


def _survival(duration) -> Callable:
    """``P(duration > x)`` (``duration`` a ``_Duration``, ``_Left`` or
    ``_Spread``), as a function of ``x``."""
    return Survival(duration.sf, duration.cdf)


def _least(duration) -> float:
    """The least time that a ``duration`` takes (0, if some are over at
    once)."""
    if duration.fixed is not None:
        return float(duration.fixed)
    return _time_range(_survival(duration), _bends_of(duration))[0]


class _Spread:
    """A time until a unit is back in service, as a ``_Duration`` (its
    ``sf``, ``cdf`` and ``tail``; ``fixed`` if it is a fixed time),
    built from tests' and repairs' times (see ``total``, ``past`` and
    ``mixed``)."""

    def __init__(
        self,
        sf: Callable,
        tail: float,
        fixed=None,
        cdf: Optional[Callable] = None,
    ):
        self.sf = sf
        self.cdf = (lambda x: 1.0 - sf(x)) if cdf is None else cdf
        self._tail = float(tail)
        self.fixed = None if fixed is None else float(fixed)
        self.model = None

    def tail(self) -> float:
        return self._tail

    @cached_property
    def bends(self) -> np.ndarray:
        """Its quantiles (see ``_bends_of``)."""
        quantiles = _inverted(self.sf, 1.0 - _KNOT_PROBABILITIES)
        return quantiles[np.isfinite(quantiles)]

    @classmethod
    def of(cls, duration) -> "_Spread":
        """A ``_Duration`` (or ``_Left``) as one."""
        if isinstance(duration, cls):
            return duration
        return cls(_survival(duration), duration.tail(), duration.fixed)

    @classmethod
    def total(cls, test, repair) -> "_Spread":
        """A test's time and then a repair's (``_Duration``s): the time
        from a test that finds a failure until the unit is back."""
        if test.fixed is not None and repair.fixed is not None:
            fixed = test.fixed + repair.fixed
            return cls(_at_most(fixed), fixed, fixed)
        tail = test.tail() + repair.tail()
        if test.fixed is not None or repair.fixed is not None:
            shift, spread = (
                (test.fixed, repair)
                if test.fixed is not None
                else (repair.fixed, test)
            )
            sf = _survival(spread)

            def shifted(x):
                x = np.asarray(x, dtype=float)
                return np.where(x < shift, 1.0, sf(np.maximum(x - shift, 0.0)))

            return cls(shifted, tail)
        both = two_times(test.model, repair.model)
        return cls(both.sf, tail, cdf=both.ff)

    def past(self, elapsed: float) -> Tuple[float, "_Spread"]:
        """The chance that it lasts longer than ``elapsed``, and what is
        then left of it (``elapsed`` on, a fixed time at least ``0``)."""
        e = float(elapsed)
        if self.fixed is not None:
            if self.fixed >= e:
                rest = self.fixed - e
                return 1.0, _Spread(_at_most(rest), rest, rest)
            return 0.0, _Spread(_at_most(0.0), 0.0, 0.0)
        sf = self.sf
        known = float(np.ravel(sf(np.array([e])))[0])
        if known <= 0.0:
            return 0.0, _Spread(_at_most(0.0), 0.0, 0.0)

        def left(x):
            x = np.asarray(x, dtype=float)
            return np.clip(sf(e + np.maximum(x, 0.0)) / known, 0.0, 1.0)

        return known, _Spread(left, max(self._tail - e, 0.0))

    @classmethod
    def mixed(cls, parts) -> Tuple[float, Optional["_Spread"]]:
        """``parts``, ``(weight, spread)``, as one: their total weight,
        and their mixture (None if they weigh nothing)."""
        parts = [(float(w), s) for w, s in parts if w > 0.0]
        total = sum(w for w, _ in parts)
        if total <= 0.0:
            return 0.0, None
        if len(parts) == 1:
            return total, parts[0][1]

        def sf(x):
            return sum(w * s.sf(x) for w, s in parts) / total

        return total, cls(sf, max(s.tail() for _, s in parts))


def _at_most(fixed: float) -> Callable:
    """The survival function of a fixed time."""
    return lambda x: (np.asarray(x, dtype=float) < fixed).astype(float)


def _parted(duration) -> Tuple[float, _Spread]:
    """The chance that a ``duration`` that varies takes no time at all, and
    what it takes where it does not."""
    at_once = float(np.ravel(duration.cdf(np.zeros(1)))[0])
    if at_once <= NEGLIGIBLE:
        return 0.0, duration
    lasts, over = duration.sf, duration.cdf
    some = 1.0 - at_once
    rest = _Spread(
        lambda x: lasts(x) / some,
        duration.tail(),
        cdf=lambda x: np.maximum(over(x) - at_once, 0.0) / some,
    )
    bends = _bends_of(duration)
    rest.bends = bends[bends > 0.0]
    return at_once, rest


_GAUSS = np.polynomial.legendre.leggauss(8)


def _bends_of(duration) -> np.ndarray:
    """The times between which a duration's distribution (a ``_Duration``,
    ``_Left`` or ``_Spread`` that is not fixed) is smooth: its quantiles."""
    if isinstance(duration, _Duration):
        return knots(duration.model)
    if isinstance(duration, _Spread):
        return duration.bends
    quantiles = _inverted(duration.sf, 1.0 - _KNOT_PROBABILITIES)
    return quantiles[np.isfinite(quantiles)]


def _shares(duration, cells: int, h: float, shift: float = 0.0, origin=0.0):
    """A time ``shift`` plus a ``duration``, on the grid of step ``h``
    from ``origin``: each of the first ``cells`` cells' probability split
    between its two ends so that its mean is kept, ``left = S(x_c) - (mean
    of S over the cell)`` and ``right = (mean of S) - S(x_{c + 1})``, ``S``
    the time's survival function; and how much less it is spread than those
    masses, ``bend = integral_0^1 (z - 1/2) S(x_c + z h) dz`` (see
    ``_Setup.failed_after`` and ``_Setup.put_in``). Each is a difference of
    values near each other, to rounding (where one from a running integral
    would lose ``h`` against the grid's length); a cell is split where the time
    starts and at its quantiles, as it may be far shorter than one."""
    x = origin + h * np.arange(cells + 1)

    def survival(t):
        t = np.asarray(t, dtype=float)
        since = np.maximum(t - shift, 0.0)
        return np.where(t > shift, np.clip(duration.sf(since), 0.0, 1.0), 1.0)

    S = survival(x)
    splits = shift + np.append(0.0, _bends_of(duration))
    mean, first = _sf_moments(survival, x, x[:-1], h, splits, powers=2) / h
    left = np.maximum(S[:-1] - mean, 0.0)
    right = np.maximum(mean - S[1:], 0.0)
    return left, right, first - 0.5 * mean


class _Entry:
    """Units going into service across a test interval: the probability
    that they have by ``s`` after its test (``cdf``, exact at any time),
    its values at the grid's points (``on_grid``), and how fast they do
    then (``rate``); ``atom``, the time they all do, if it is one, and else
    ``start``, before which none does; and ``bends``, the times across the
    interval it may bend at. ``first``, for new units, is how fast they fail
    in the first moments after it (``_Restart.failing``)."""

    def __init__(
        self,
        cdf: Callable,
        rate: Callable,
        grid: np.ndarray,
        atom,
        start=0.0,
        setup: Optional["_Setup"] = None,
        failures: Optional[np.ndarray] = None,
        near: Optional["_Near"] = None,
        bends=(),
        first: Optional[Callable] = None,
    ):
        self.cdf, self.rate = cdf, rate
        self._first = first
        self.grid = grid
        self.on_grid = np.asarray(cdf(grid), dtype=float)
        self.atom = None if atom is None else float(atom)
        self.start = float(start)
        self.bends = np.asarray(bends, dtype=float)
        self._whole: Dict[float, np.ndarray] = {}
        self._waited: Dict[float, tuple] = {}
        #: For new units (a restart's): those that have failed by each
        #: point of the grid (``_Restart.failed``).
        self.setup, self.failures, self.near = setup, failures, near

    @property
    def parts(self) -> list:
        """Its units by how they go in, weighted (see ``_MixedEntry``)."""
        return [(1.0, self)]

    @cached_property
    def first(self) -> np.ndarray:
        assert self._first is not None
        return self._first()

    @property
    def exact(self) -> Optional["_Entry"]:
        """Those of its units that go in at an exact time, if any."""
        return None if self.atom is None else self

    def before(self, s, by: Callable = np.less) -> np.ndarray:
        """The probability that they have before ``s`` (or ``by`` it): of
        those that go in dead on arrival, that they have failed by then, as
        one put in at ``s`` itself fails then."""
        return self.cdf(s) if self.atom is None else by(self.atom, s)

    def over_time(self, s) -> np.ndarray:
        """``cdf``, but for those that go in at an exact time."""
        return self.cdf(s) if self.atom is None else np.zeros(np.shape(s))

    @property
    def frame(self) -> tuple:
        """What its new units' failures are read on between the grid's
        points (``_read``): where they start going in, and the
        finer grid from there, if any."""
        near = self.near
        if near is None:
            return (max(self.start, 0.0),)
        cells = len(near.values) - 1
        return (max(self.start, 0.0), near.origin, near.step, cells, near.last)

    def failed(self, rate: float, j: np.ndarray, s: np.ndarray, cdf=None):
        """Of the units that go into service after the ``j``-th point of
        the grid, those with a life of constant ``rate`` that have failed
        by ``s``: ``rate`` times the integral, from that point to ``s``,
        of ``exp(-rate (s - u))`` times those in service by ``u``, by
        quadrature between the times its CDF bends at (or from the atom,
        exactly). ``cdf`` is ``self.cdf(s)``, if known."""
        if self.atom is not None:
            cdf = self.cdf(s) if cdf is None else cdf
            age = np.maximum(s - self.atom, 0.0)
            entered = np.maximum(cdf - self.on_grid[j], 0.0)
            return entered * -np.expm1(-rate * age)
        if rate not in self._waited:
            # The integral, times exp(rate (s - point)), up to each edge.
            grid = self.grid
            inside = (self.bends > grid[0]) & (self.bends < grid[-1])
            edges = np.unique(np.concatenate([grid, self.bends[inside]]))
            cell = np.searchsorted(grid, edges[:-1], "right") - 1
            waited = self._waiting(rate, cell, edges[:-1], edges[1:])
            self._waited[rate] = (
                edges,
                np.concatenate([[0.0], np.cumsum(waited)]),
                np.searchsorted(edges, grid),
            )
        edges, total, first = self._waited[rate]
        begin = first[j]
        k = np.maximum(np.searchsorted(edges, s) - 1, begin)
        waited = total[k] - total[begin]
        waited = waited + self._waiting(rate, j, edges[k], s)
        return rate * np.exp(-rate * (s - self.grid[j])) * waited

    def _waiting(self, rate: float, j, a, b) -> np.ndarray:
        """``integral_a^b exp(rate (u - p)) (cdf(u) - cdf(p)) du``, ``p``
        the ``j``-th point of the grid, by 3-point Gauss-Legendre
        quadrature."""
        points, weights = _GAUSS3
        half = 0.5 * np.maximum(b - a, 0.0)
        u = a[:, None] + half[:, None] * (1.0 + points)[None, :]
        entered = np.maximum(self.cdf(u) - self.on_grid[j][:, None], 0.0)
        since = np.exp(rate * (u - self.grid[j][:, None]))
        return half * ((entered * since) @ weights)

    def whole(self, rate: float) -> np.ndarray:
        """``failed`` over each whole cell of the grid."""
        if rate not in self._whole:
            j = np.arange(len(self.grid) - 1)
            self._whole[rate] = self.failed(rate, j, self.grid[1:])
        return self._whole[rate]


_GAUSS3 = np.polynomial.legendre.leggauss(3)

#: New units' failures are worked out again over the first ``_NEAR`` cells
#: from where they start going into service, on a grid ``_FINER`` times
#: finer (see ``_Restart._fine``).
_NEAR, _FINER = 32, 64
#: How fast they fail over the first 16 of those finer steps is worked out as
#: itself (``_Restart.failing``), so many steps after they start going in: four
#: times to each doubling.
_FIRST = 2.0 ** (0.25 * np.arange(-160, 17))
#: How close to a line, on logarithmic scales, a rate is to start at a rate.
_AT_A_RATE = 1e-3


def _between_ends() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where to take what is integrated over a span, as shares of it from its
    start and from its end, and the weights of each: the tanh-sinh rule, for
    what may rise without bound towards either."""
    t = 0.1 * np.arange(-53, 54)
    start, end = (
        1.0 / (1.0 + np.exp(by * np.pi * np.sinh(t))) for by in (-1.0, 1.0)
    )
    return start, end, 0.1 * np.pi * np.cosh(t) * start * end


_SPAN = _between_ends()


class _Near(NamedTuple):
    """New units' failures over the first cells after they start going
    into service (``_Restart._fine``): from ``origin`` in the interval,
    at each ``step`` (``values``), up to the grid's point ``last``;
    ``first`` is the grid's first point from ``origin`` on."""

    origin: float
    step: float
    values: np.ndarray
    first: int
    last: int

    def at(self, s, rate: bool = False) -> np.ndarray:
        """At ``s`` in the interval (from ``origin`` to where it ends)."""
        values = self.values
        return _from_start(
            lambda i: values[i],
            np.asarray(s, dtype=float) - self.origin,
            self.step,
            len(values) - 1,
            0.0,
            rate,
        )


class _ByRow:
    """A restart's new units' failures for intervals each with its
    chances that the tests before found a failure (``_Restart.by_row``):
    by each point of the grid (``on_grid``, a row an interval), but
    those of units put in at a fixed time; and the same in parts, by
    what each lag's are read on between the grid's points
    (``_Entry.frame``): on the grid, and on the finer grid, if any."""

    def __init__(self, on_grid: np.ndarray, members: Dict[tuple, list]):
        #: Each frame's, with their weights: a row an entry.
        self.members = {
            frame: (np.array([w for w, _ in some]).T, [e for _, e in some])
            for frame, some in members.items()
        }
        self.frames = {
            frame: (
                self._sum(frame, lambda entry: entry.failures),
                (
                    self._sum(frame, lambda entry: entry.near.values)
                    if len(frame) > 1
                    else None
                ),
            )
            for frame in members
        }
        self.on_grid = on_grid + sum(each for each, _ in self.frames.values())
        self._first: Dict[tuple, np.ndarray] = {}

    def _sum(self, frame: tuple, of: Callable) -> np.ndarray:
        weights, entries = self.members[frame]
        return weights @ np.array([of(entry) for entry in entries])

    def first(self, frame: tuple) -> np.ndarray:
        """How fast they fail in their first moments (``_Entry.first``)."""
        if frame not in self._first:
            self._first[frame] = self._sum(frame, lambda entry: entry.first)
        return self._first[frame]


class _Restart:
    """When a unit is put into service, on a frame of test intervals from a
    test (or, for a unit in a repair at 0, from the test before 0), each
    ``T`` long on a grid of ``steps`` cells of ``h``; from its
    probability in each cell, split between the cell's two ends so that its
    mean is kept (``left``, ``right``, on the long grid):

    - ``masses[l]``, where in the ``l``-th interval, on its grid points
      (the part at an interval's end is put into service before the test
      there, and so is tested by it);
    - ``pending(l)``, the probability that it is not by the ``l``-th test,
      which, falling in the repair, is not done;
    - ``cdf(l, s)``, the probability that it is in the ``l``-th interval,
      by ``s`` after its start, exactly.

    It is a fixed time (``atom``: one within rounding of a test starts the
    interval after it, whose test is then not done), or a duration from
    ``shift`` on, of which none takes no time (``after``)."""

    def __init__(self, setup: "_Setup", left, right, bend=None):
        self.T, self.steps, self.h = setup.interval, setup.steps, setup.h
        steps = self.steps
        cells = len(left)
        # Every repair ends: what lies past the grid (at most its 1e-12
        # tail) is put back, so that no cycle loses its unit.
        total = float(np.sum(left) + np.sum(right))
        bend = np.zeros(cells) if bend is None else bend
        left, right, bend = left / total, right / total, bend / total
        lags = max(1, -(-cells // steps))
        pad = lags * steps - cells
        left = np.concatenate([left, np.zeros(pad)]).reshape(lags, steps)
        right = np.concatenate([right, np.zeros(pad)]).reshape(lags, steps)
        bend = np.concatenate([bend, np.zeros(pad)]).reshape(lags, steps)
        masses = np.zeros((lags, steps + 1))
        masses[:, :-1] += left
        masses[:, 1:] += right
        #: The same units from a point before each interval to one after it,
        #: each cell's as widely spread as they go in, by its ``bend``:
        #: ``bend`` second differences, the mean of those at its two ends.
        self.spread = np.zeros((lags, steps + 3))
        self.spread[:, 1:-1] = masses
        for shift, sign in enumerate((0.5, -0.5, -0.5, 0.5)):
            self.spread[:, shift : steps + shift] += sign * bend  # noqa: E203
        # The intervals it can fall in.
        in_each = masses.sum(axis=1)
        last = np.flatnonzero(in_each > 0.0)
        count = int(last[-1]) + 1 if last.size else 1
        self.masses, self.spread = masses[:count], self.spread[:count]
        self.setup = setup
        #: Each cell's two shares and bend, by interval, and what they were
        #: divided by to add up to 1.
        self._shares = np.stack([left, right, bend], axis=1)[:count]
        self._total = total
        self._failed: Dict[int, np.ndarray] = {}
        self._lasting: Dict[int, np.ndarray] = {}
        self._near: Dict[int, Optional[_Near]] = {}
        self._by_row: Dict[int, Tuple[Any, _ByRow]] = {}
        share = in_each[:count]
        self._pending = np.concatenate([np.cumsum(share[::-1])[::-1], [0.0]])
        self.atom: Optional[Tuple[int, float]] = None
        self._entries: Dict[int, _Entry] = {}
        self.duration: Any = None
        self.shift = 0.0
        #: Where its CDF bends, on the frame.
        self._knots = np.empty(0)

    @classmethod
    def at(cls, setup: "_Setup", time: float) -> "_Restart":
        """At ``time`` from the frame's start, exactly."""
        h, steps = setup.h, setup.steps
        position = time / h
        cell = int(np.floor(position + 1e-9))
        share = max(position - cell, 0.0)
        left, right = np.zeros(cell + 1), np.zeros(cell + 1)
        left[cell], right[cell] = 1.0 - share, share
        out = cls(setup, left, right)
        lag = cell // steps
        out.atom = (lag, max(time - lag * setup.interval, 0.0))
        out._knots = np.array([time])
        return out

    @classmethod
    def after(cls, setup: "_Setup", shift: float, duration) -> "_Restart":
        """``duration`` (a ``_Duration``, ``_Left`` or ``_Spread``) after
        ``shift``: if some of them take no time, those at that very instant,
        and the others over a time (``_Starts``)."""
        if duration.fixed is not None:
            return cls.at(setup, shift + duration.fixed)
        at_once, rest = _parted(duration)
        if at_once > 0.0:
            now, later = cls.at(setup, shift), cls.after(setup, shift, rest)
            return _Starts(
                setup, [(at_once, now, 0), (1.0 - at_once, later, 0)]
            )
        cells = setup.cells(shift + duration.tail())
        out = cls(setup, *_shares(duration, cells, setup.h, shift))
        out.duration, out.shift = duration, float(shift)
        out._knots = shift + _bends_of(duration)
        return out

    @property
    def lags(self) -> int:
        """The intervals it can fall in."""
        return len(self.masses)

    @property
    def fixed_at(self) -> Optional[float]:
        """How long after a test its units all go into service, if they
        do at one such time (in whichever interval)."""
        return None if self.atom is None else self.atom[1]

    @property
    def parts(self) -> List[Tuple[float, "_Restart", int]]:
        """Itself, as ``_Starts`` takes its parts."""
        return [(1.0, self, 0)]

    @property
    def atoms(self) -> List[Tuple[float, int, float]]:
        """The exact times at which it puts units into service: the share
        that go in at each, the interval it is in and how far into it."""
        return [
            (share, lag + part.atom[0], part.atom[1])
            for share, part, lag in self.parts
            if part.atom is not None
        ]

    def pending(self, lag) -> np.ndarray:
        """``P(not put into service before the lag-th test)``."""
        lag = np.asarray(lag)
        return self._pending[np.clip(lag, 0, len(self._pending) - 1)]

    def failed(self, lag: int) -> np.ndarray:
        """Of the units it puts into service in the ``lag``-th interval,
        those that have failed by each point of the grid: the life's CDF
        against when they go in, taken in each cell as a density quadratic
        across it that keeps the cell's probability, mean and spread, and
        the CDF integrated over each cell of ages (``_Setup.put_in``). So the
        error follows how the entry bends, not the life: a life's CDF that
        rises as a power of the age below 1 is nowhere near linear across the
        first cells of ages, and masses at the grid's points against it were 6%
        of ``F(h)`` off for the units in their first cell (a Weibull life of
        shape 0.8). A fixed time takes the CDF at the exact age; and over the
        first cells from where they start going in, the same is worked out on a
        finer grid (``_fine``), whose values the grid's points there take."""
        if lag not in self._failed:
            self._failed[lag] = self._failed_in(lag)
        return self._failed[lag]

    def _failed_in(self, lag: int) -> np.ndarray:
        setup = self.setup
        steps = setup.steps
        out = np.zeros(steps + 1)
        if lag < 0 or lag >= self.lags:
            return out
        if self.atom is not None:
            if self.atom[0] == lag:
                out = setup.failed_by(setup.grid - self.atom[1])
            return out
        left, right, bend = self._shares[lag]
        out[1:] = setup.put_in(left, right, bend)
        # Those that still work, over this interval and the next.
        works = setup.put_in(left, right, bend, None, 2 * steps, lasting=True)
        self._lasting[lag] = works[steps - 1 :]
        # Of the two, the more are the rest of all those in service: one of
        # the sums alone is out by the rounding, and the quadrature, of 1.
        put_in = setup.share * self.cdf(lag, setup.grid[1:])
        most = out[1:] > 0.5 * put_in
        out[1:][most] = np.maximum(put_in - works[:steps], 0.0)[most]
        near = self._fine(lag)
        if near is not None:
            # On the finer grid's values, made to meet the grid's where
            # the finer grid ends.
            if near.values[-1] > 0.0:
                near = near._replace(
                    values=near.values * (out[near.last] / near.values[-1])
                )
            k = np.arange(near.first, near.last)
            out[k] = near.at(k * setup.h)
        self._near[lag] = near
        return out

    def lasting(self, lag: int) -> np.ndarray:
        """Of the units it puts into service over a time in the ``lag``-th
        interval, those working by each point of the interval after it: from
        the same density across each cell as ``failed`` takes, against the
        life's survival function. So those working at the test between are
        those not failed by the interval's end, however few, and the last
        cells' units, new at that test, fail after it as new units do."""
        self.failed(lag)
        return self._lasting[lag]

    def by_row(self, coef: np.ndarray) -> "_ByRow":
        """Its new units' failures added up for intervals whose tests
        before found a failure with the chances ``coef`` (a row each: see
        ``_Rows``), once for all the times asked of them."""
        known = self._by_row.get(id(coef))
        if known is None or known[0]() is not coef:
            frames: Dict[tuple, list] = {}
            for lag in range(min(self.lags, coef.shape[1])):
                for share, entry in self.entry(lag).parts:
                    if entry.atom is None:
                        those = (share * coef[:, lag], entry)
                        frames.setdefault(entry.frame, []).append(those)
            on_grid = np.zeros((len(coef), self.steps + 1))
            # Kept while the rows are (a curve's, or the long run's).
            known = (weakref.ref(coef), _ByRow(on_grid, frames))
            self._by_row[id(coef)] = known
            weakref.finalize(coef, self._by_row.pop, id(coef), None)
        return known[1]

    def near(self, lag: int) -> Optional["_Near"]:
        """The ``lag``-th interval's new units' failures over the first
        cells after they start going in, on a finer grid (``_Near``)."""
        self.failed(lag)
        return self._near.get(lag)

    def _fine(self, lag: int) -> Optional["_Near"]:
        """``failed`` on a grid ``_FINER`` times finer over the first
        ``_NEAR`` cells from where units start going into service in the
        ``lag``-th interval (its start, or when the time before the
        duration and the least of that are over), to a point of the grid: a
        life's CDF that
        rises as a power of the age makes their failures bend there as
        no cubic through the grid's points follows (as the age to that
        power and one more), and a duration of a few cells is itself
        taken as only so many lines."""
        if self.duration is None:
            return None
        setup = self.setup
        h, steps = setup.h, setup.steps
        begin = lag * self.T
        origin = self._begins(lag)
        if origin / h >= steps - 1e-9:  # (At its end, but for rounding.)
            return None
        first = int(np.ceil(origin / h - 1e-9))
        last = min(first + _NEAR, steps)
        reach = last * h - origin
        cells = _FINER * max(int(round(reach / h)), 1)
        step = reach / cells
        shares = _shares(
            self.duration, cells, step, self.shift, begin + origin
        )
        left, right, bend = (share / self._total for share in shares)
        values = setup.put_in(left, right, bend, step, cells)
        values = np.append(0.0, values)
        return _Near(origin, step, values, first, last)

    def _begins(self, lag: int) -> float:
        """From when in the ``lag``-th interval units go into service over a
        time."""
        return max(self.shift + self._least - lag * self.T, 0.0)

    def failing(self, lag: int) -> np.ndarray:
        """How fast the units it puts into service in the ``lag``-th interval
        fail soon after they start going in there, at ``_FIRST`` of the finer
        steps (``_near``) after that: the integral of how fast they go in
        times how fast they fail by then. Either may start without bound (as
        those of a life of which many fail early do), which no cubic through
        the failures by the points of a grid follows: the rate was up to 48
        times too high as the first of them went in."""
        near = self.near(lag)
        assert near is not None
        start, end, weights = _SPAN
        span = near.step * _FIRST
        into = lag * self.T + near.origin - self.shift
        go_in = self._from(into, np.outer(span, start).ravel())
        fail = self.setup.fails_at(np.outer(span, end).ravel())
        return span * ((go_in * fail).reshape(len(span), -1) @ weights)

    def _from(self, into: float, since: np.ndarray) -> np.ndarray:
        """How fast its duration ends so long ``since`` it has taken ``into``.
        A time so soon after that that it is mostly the rounding of ``into`` is
        told by the chance that it ends within one that is not, which goes as
        some power of the time."""
        ends = _from(_survival(self.duration), into)
        bends = self._knots - self.shift - into
        told = 2.0**20 * np.spacing(into)
        out = _density(ends, np.maximum(since, told), bends[bends > 0.0])
        soon = since < told
        if soon.any():
            now, by, later = ends.ended(told * np.array([0.0, 1.0, 4.0]))
            if by <= now:
                return np.where(soon, 0.0, out)
            power = np.log((later - now) / (by - now)) / np.log(4.0)
            since = since[soon] / told
            out[soon] = power * (by - now) / told * since ** (power - 1.0)
        return out

    def _frame_cdf(self, x: np.ndarray) -> np.ndarray:
        """``P(put into service by x)``, ``x`` from the frame's start."""
        since = np.maximum(x - self.shift, 0.0)
        return np.where(x >= self.shift, self.duration.cdf(since), 0.0)

    def cdf(self, lag: int, s) -> np.ndarray:
        """``P(put into service in the lag-th interval, by s after its
        start)``."""
        s = np.asarray(s, dtype=float)
        if lag < 0 or lag >= self.lags:
            return np.zeros(s.shape)
        if self.atom is not None:
            at_lag, at = self.atom
            return ((lag == at_lag) & (s >= at)).astype(float)
        start = lag * self.T
        base = self._frame_cdf(np.array([start]))[0]
        return np.maximum(self._frame_cdf(start + s) - base, 0.0)

    def rate(self, lag: int, s) -> np.ndarray:
        """How fast it puts units into service in the ``lag``-th interval,
        ``s`` after its start: its duration's density (none for a fixed
        time's, which go in at one instant)."""
        s = np.asarray(s, dtype=float)
        out = np.zeros(s.shape)
        if self.atom is None and 0 <= lag < self.lags:
            begin = self.shift - lag * self.T
            since = _beside(s - begin, self._least, s, begin + self._least)
            on = since >= 0.0
            out[on] = _density(
                _survival(self.duration), since[on], self._knots - self.shift
            )
        return out

    @cached_property
    def _least(self) -> float:
        """The least time that its ``duration`` takes."""
        return _least(self.duration)

    def entry(self, lag: int) -> "_Entry":
        """The units it puts into service in the ``lag``-th interval."""
        if lag not in self._entries:
            atom = None
            if self.atom is not None and self.atom[0] == lag:
                atom = self.atom[1]
            self._entries[lag] = _Entry(
                lambda s: self.cdf(lag, s),
                lambda s: self.rate(lag, s),
                self.h * np.arange(self.steps + 1),
                atom,
                0.0 if self.duration is None else self._begins(lag),
                self.setup,
                self.failed(lag),
                self.near(lag),
                np.concatenate([self.knots(lag), self.starts(lag)]),
                lambda: self.failing(lag),
            )
        return self._entries[lag]

    def integral(self, lag: int) -> float:
        """``integral_0^T cdf(lag, s) ds``: each mass by how long before
        the interval's end it falls (exact, as the masses keep each
        cell's mean)."""
        if lag < 0 or lag >= self.lags:
            return 0.0
        return float(
            self.masses[lag] @ (self.T - self.h * np.arange(self.steps + 1))
        )

    def knots(self, lag: int) -> np.ndarray:
        """Where in the ``lag``-th interval its CDF bends."""
        local = self._knots - lag * self.T
        return local[(local >= 0.0) & (local < self.T)]

    def starts(self, lag: int) -> np.ndarray:
        """Where in the ``lag``-th interval new units start going into
        service: its start, or where the time before the duration is
        over, or the fixed time."""
        if lag < 0 or lag >= self.lags:
            return np.empty(0)
        if self.atom is not None:
            at_lag, at = self.atom
            return np.array([at]) if at_lag == lag else np.empty(0)
        local = max(self.shift - lag * self.T, 0.0)
        return np.array([local]) if local < self.T else np.empty(0)


class _MixedEntry:
    """``_Entry``'s for one interval, weighted (see ``_Starts``): the
    units each puts into service, added; the sum is exact as each is."""

    def __init__(self, parts):
        self.parts = parts
        self.on_grid = sum(w * entry.on_grid for w, entry in parts)
        self.atom = None
        self.failures = sum(w * entry.failures for w, entry in parts)

    @cached_property
    def exact(self) -> Optional["_MixedEntry"]:
        at = [(w, entry) for w, entry in self.parts if entry.atom is not None]
        return _MixedEntry(at) if at else None

    def cdf(self, s) -> np.ndarray:
        return sum(w * entry.cdf(s) for w, entry in self.parts)

    def before(self, s, by: Callable = np.less) -> np.ndarray:
        return sum(w * entry.before(s, by) for w, entry in self.parts)

    def over_time(self, s) -> np.ndarray:
        return sum(w * entry.over_time(s) for w, entry in self.parts)

    def rate(self, s) -> np.ndarray:
        return sum(w * entry.rate(s) for w, entry in self.parts)

    def failed(self, rate: float, j: np.ndarray, s: np.ndarray, cdf=None):
        return sum(w * entry.failed(rate, j, s) for w, entry in self.parts)

    def whole(self, rate: float) -> np.ndarray:
        return sum(w * entry.whole(rate) for w, entry in self.parts)


class _Starts(_Restart):
    """Units put into service at several times, as one ``_Restart`` on
    the frame from a test: ``parts``, ``(weight, restart, lag)``, each a
    ``_Restart`` on the same setup moved on by ``lag`` whole intervals
    (a test's restart from the ``lag``-th test), weighted. It is their
    mixture, its weights made to add up to 1 (``weight`` their total):
    the curves are linear in their starts, so a curve from it, times
    ``weight``, is the parts' curves added (see
    ``_curves._kept_timed_curve``)."""

    def __init__(self, setup: "_Setup", parts):
        parts = [
            (float(w) * share, each, int(lag) + own)
            for w, r, lag in parts
            for share, each, own in r.parts
            if w > 0.0
        ]
        self.weight = sum(w for w, _, _ in parts)
        if self.weight <= 0.0:
            raise ValueError("no units put into service")
        self.T, self.steps, self.h = setup.interval, setup.steps, setup.h
        self.setup = setup
        self._failed, self._near, self._by_row = {}, {}, {}
        self._parts = [(w / self.weight, r, lag) for w, r, lag in parts]
        #: The parts by how long after a test their units all go into
        #: service (to a billionth of a step), None for those whose units
        #: do over a time: each kind is followed on its own ages
        #: (``_walk``).
        self.kinds: Dict[Optional[float], list] = {}
        for part in parts:
            at = part[1].fixed_at
            kind = None if at is None else round(at / self.h, 9) * self.h
            self.kinds.setdefault(kind, []).append(part)
        lags = max(lag + r.lags for _, r, lag in parts)
        masses = np.zeros((lags, self.steps + 1))
        spread = np.zeros((lags, self.steps + 3))
        #: The parts in each interval: (weight, restart, its own lag).
        self._by_lag: List[list] = [[] for _ in range(lags)]
        for w, r, lag in parts:
            share = w / self.weight
            masses[lag : lag + r.lags] += share * r.masses  # noqa: E203
            spread[lag : lag + r.lags] += share * r.spread  # noqa: E203
            for own in range(r.lags):
                self._by_lag[lag + own].append((share, r, own))
        in_each = masses.sum(axis=1)
        last = np.flatnonzero(in_each > 0.0)
        count = int(last[-1]) + 1 if last.size else 1
        self.masses, self.spread = masses[:count], spread[:count]
        self._by_lag = self._by_lag[:count]
        share = in_each[:count]
        self._pending = np.concatenate([np.cumsum(share[::-1])[::-1], [0.0]])
        self.atom = None
        self._entries = {}
        self._mixed: Dict[int, Optional[_MixedEntry]] = {}
        self.duration: Any = None
        self.shift = 0.0

    def cdf(self, lag: int, s) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        if lag < 0 or lag >= self.lags:
            return np.zeros(s.shape)
        out = np.zeros(s.shape)
        for w, r, own in self._by_lag[lag]:
            out = out + w * r.cdf(own, s)
        return out

    @property
    def fixed_at(self) -> Optional[float]:
        (kind,) = self.kinds if len(self.kinds) == 1 else (None,)
        return kind

    @property
    def parts(self) -> List[Tuple[float, "_Restart", int]]:
        """Its parts, their weights made to add up to 1."""
        return self._parts

    def _failed_in(self, lag: int) -> np.ndarray:
        out = np.zeros(self.steps + 1)
        if 0 <= lag < self.lags:
            for w, r, own in self._by_lag[lag]:
                out = out + w * r.failed(own)
        return out

    def lasting(self, lag: int) -> np.ndarray:
        parts = [w * r.lasting(own) for w, r, own in self._by_lag[lag]]
        return sum(parts, np.zeros(self.steps + 1))

    def entry(self, lag: int):
        if lag not in self._mixed:
            parts = []
            if 0 <= lag < self.lags:
                parts = [(w, r.entry(own)) for w, r, own in self._by_lag[lag]]
            self._mixed[lag] = _MixedEntry(parts) if parts else None
        found = self._mixed[lag]
        if found is None:
            return _Entry(
                lambda s: np.zeros(np.shape(s)),
                lambda s: np.zeros(np.shape(s)),
                self.h * np.arange(self.steps + 1),
                None,
                0.0,
                self.setup,
                np.zeros(self.steps + 1),
            )
        return found

    def knots(self, lag: int) -> np.ndarray:
        if lag < 0 or lag >= self.lags:
            return np.empty(0)
        parts = [r.knots(own) for _, r, own in self._by_lag[lag]]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0)

    def starts(self, lag: int) -> np.ndarray:
        if lag < 0 or lag >= self.lags:
            return np.empty(0)
        parts = [r.starts(own) for _, r, own in self._by_lag[lag]]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0)


class _Setup:
    """What a tested unit is followed on: its test interval ``T`` and the
    grid across it (``steps`` of ``h``); the test's time (``test``, its CDF
    exact) and its masses ``g`` on the grid; the ``life`` of the units that
    work as they are put in and fail in the end, its CDF ``F`` on the grid,
    and their ``share`` of all the units (see ``shares``); and ``restart``,
    when a unit is put back into service after a test that finds it failed:
    the test's time, then the repair's."""

    def __init__(
        self,
        life,
        repair,
        test,
        interval: float,
        node=None,
        rate: Optional[float] = None,
        first: Optional[float] = None,
        finer: int = 1,
    ):
        self.life, self.dead, self.never = shares(life)
        self.share = 1.0 - self.dead - self.never
        self.node = node
        #: An exponential life's failure rate, or None.
        self.rate = rate
        self.fix = _Duration(repair, "repair", node)
        self.test = _Duration(test, "test", node)
        #: Whether a test takes a working unit off line (a planned outage,
        #: if only for no time), as a test with a time model does.
        self.timed = test is not None
        T = self.interval = float(interval)
        if not self.test.tail() < T:
            raise NotImplementedError(
                f"Component {node!r}: its tests can last as long as its "
                "test interval, which the numerical values of its hidden "
                f"failures do not take. {_UNSUPPORTED}"
            )
        steps = _steps(shares(before_nudge(life))[0], T)
        if self.test.fixed is None and first is not None:
            wanted = math.ceil(_STEPS_TO_FIRST * T / float(first))
            steps = max(steps, min(wanted, _MAX_STEPS))
        self.steps = steps = steps * finer
        self.h = h = T / steps
        self.grid = h * np.arange(steps + 1)
        D, R = self.test, self.fix
        if D.fixed is not None:
            position = D.fixed / h
            cell = int(np.floor(position + 1e-9))
            g = np.zeros(cell + 2)
            past = max(position - cell, 0.0)
            g[cell], g[cell + 1] = 1.0 - past, past
            self.bend = np.append(np.zeros(cell), 0.5 * past * (past - 1.0))
        else:
            # Up to where it is all but surely over (its far tail would
            # spread the ages a walk follows for nothing).
            cells = min(steps, int(np.ceil(D.tail() / h)) + 1)
            left, right, self.bend = _shares(D, cells, h)
            g = np.concatenate([left, [0.0]]) + np.concatenate([[0.0], right])
            g = g / g.sum()
        nonzero = np.flatnonzero(g)
        #: The test's time as masses on the grid's points.
        self.g = g[: (int(nonzero[-1]) if nonzero.size else 0) + 1]
        self._back_edges: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.F = np.clip(_values(self.life.ff, self.grid), 0.0, 1.0)
        self.F[0] = 0.0
        if D.fixed is not None:
            self.restart = _Restart.after(self, D.fixed, R)
        elif R.fixed is not None:
            self.restart = _Restart.after(self, R.fixed, D)
        else:
            self.restart = _Restart.after(self, 0.0, _Spread.total(D, R))
        #: How long after a test it can first be over, and a unit that it
        #: finds failed be back.
        self.leasts = _least(D), _least(D) + _least(R)
        self._entry: Optional[_Entry] = None
        self._aged: Dict[tuple, Tuple[np.ndarray, ...]] = {}
        #: Where in an interval the test's CDF bends.
        self.test_knots = np.empty(0)
        if D.fixed is not None and D.fixed > 0.0:
            self.test_knots = np.array([D.fixed], dtype=float)
        elif D.fixed is None and D.model is not None:
            q = _bends_of(D)
            self.test_knots = np.unique(q[q > 0.0])
        #: How long a unit working at a test has been back from it by
        #: each point of the grid; and the first point by which that is
        #: more than a thousandth of a step (before it, failures for each
        #: unit of that time would be rounding).
        self.back = self.back_by(self.grid)
        self.back_from = int(np.searchsorted(self.back, 1e-3 * h))

    def failed_by(self, age) -> np.ndarray:
        """The chance that a unit worked as it was put in and has failed by
        each ``age`` (0 before 0)."""
        age = np.asarray(age, dtype=float)
        F = np.clip(_values(self.life.ff, np.maximum(age, 0.0)), 0.0, 1.0)
        return self.share * np.where(age > 0.0, F, 0.0)

    def lasts_by(self, age) -> np.ndarray:
        """The chance that a unit worked as it was put in and still does at
        each ``age``, from 0 on."""
        return self.share * np.clip(_values(self.life.sf, age), 0.0, 1.0)

    def fails_at(self, age: np.ndarray) -> np.ndarray:
        """The density of ``failed_by`` at each ``age`` (at 0, just after a
        unit is put in)."""
        dense = density(self.life, np.maximum(age, 0.0))
        return self.share * np.where(age >= 0.0, dense, 0.0)

    def aged(
        self, step: float, cells: int, lasting: bool
    ) -> Tuple[np.ndarray, ...]:
        """The life's CDF (or, ``lasting``, its survival function) over each
        of the first ``cells`` cells of ages of ``step``, for units that
        reach those ages together: its means there against Legendre's
        polynomials of the place in the cell, 1, ``1/2 - since`` (half the
        first) and the second. The integrals are split at the life's
        quantiles, and the first cell halved towards 0 again and again, where
        a CDF may rise as a power of the age."""
        if (step, cells, lasting) not in self._aged:
            by = self.lasts_by if lasting else self.failed_by
            edges = step * np.arange(cells + 1)
            splits = np.concatenate(
                [knots(self.life), step * 0.5 ** np.arange(1.0, 41.0)]
            )

            def over(place: Callable) -> np.ndarray:
                def weighed(a):
                    cell = np.clip(np.floor(a / step), 0, cells - 1)
                    return by(a) * place(a / step - cell)

                return _cell_integrals(weighed, edges, splits) / step

            self._aged[(step, cells, lasting)] = (
                over(lambda since: 1.0),
                over(lambda since: 0.5 - since),
                over(lambda since: 1.0 - 6.0 * since * (1.0 - since)),
            )
        return self._aged[(step, cells, lasting)]

    def put_in(
        self,
        left: np.ndarray,
        right: np.ndarray,
        bend: np.ndarray,
        step: Optional[float] = None,
        cells: Optional[int] = None,
        lasting: bool = False,
    ) -> np.ndarray:
        """Of units put into service in cells of ``step`` (by default the
        grid's), by the shares and the bend of each (``_shares``), those that
        have failed (or, ``lasting``, still work) by the end of each of the
        first ``cells`` cells (by default the interval's).

        Each cell's units go in at a quadratic density across it that keeps
        their probability, their mean and how far they spread: a repair many
        times shorter than a step puts all of them in at its start, and a
        life that rises steeply tells."""
        step = self.h if step is None else float(step)
        cells = self.steps if cells is None else int(cells)
        flat, slope, curve = self.aged(step, cells, lasting)
        whole = left + right
        # Those still working fall from near 1 to next to nothing, and an
        # FFT's rounding is of the largest: each is the sum of its own terms.
        convolve = convolved if lasting else _convolve
        out = convolve(whole, flat)[:cells]
        out += 6.0 * convolve(right - left, slope)[:cells]
        out += 5.0 * convolve(whole + 12.0 * bend, curve)[:cells]
        return np.maximum(out, 0.0)

    def cells(self, reach: float) -> int:
        """The grid's cells from 0 past ``reach``, and an interval more."""
        if not np.isfinite(reach):
            raise _too_long(self.node, "its repairs can take for ever")
        cells = int(np.ceil(reach / self.h)) + self.steps + 2
        if cells + self.steps > _MAX_GRID:
            raise _too_long(
                self.node,
                "its repairs can take far longer than its test interval",
            )
        return cells

    def G(self, s) -> np.ndarray:
        """``P(the test is over by s after it starts)``."""
        return self.test.cdf(np.asarray(s, dtype=float))

    @cached_property
    def over_at_once(self) -> float:
        """The chance that a test takes no time."""
        return float(self.G(np.zeros(1))[0])

    def back_by(self, s) -> np.ndarray:
        """``integral_0^s G``: how long, of the first ``s`` after a test,
        the test has been over (exact at any time: between the grid's
        points and where the test's CDF bends, by 8-point Gauss-Legendre
        quadrature)."""
        s = np.asarray(s, dtype=float)
        if self.test.fixed is not None:
            return np.maximum(s - self.test.fixed, 0.0)
        if self._back_edges is None:
            edges = np.unique(np.concatenate([self.grid, self.test_knots]))
            edges = edges[edges <= self.interval]
            self._back_edges = edges, _cumulative(self.G, edges)
        edges, total = self._back_edges
        cell = np.clip(np.searchsorted(edges, s, "right") - 1, 0, None)
        cell = np.minimum(cell, len(edges) - 1)
        points, weights = _GAUSS
        half = 0.5 * np.maximum(s - edges[cell], 0.0)
        nodes = (edges[cell] + half)[..., None] + half[..., None] * points
        return total[cell] + half * (self.G(nodes) @ weights)

    def failed_after(self, by_age: np.ndarray) -> np.ndarray:
        """The units working at a test that have failed by each point of
        the grid after it: ``by_age``, those that would have by as much
        more age, at each point, once the test is over.

        The test's time is its masses ``g``, which keep its mean over each
        cell but are spread wider than it: that counts ``by_age`` as a line
        across each cell, and what it bends within one (its second
        difference) is taken off, by ``bend`` (see ``_shares``). By the
        interval's end the count is the masses' (it is then a part in some
        millions from the other), whose ages go on to the next test
        (``_walk``), so that the unit's chances add up."""
        failed = _convolve(self.g, by_age)[: self.steps + 1]
        if not np.any(self.bend) or not failed[-1] > 0.0:
            return np.maximum(failed, 0.0)
        change = np.zeros(self.steps + 1)
        change[1:-1] = by_age[2:] - 2.0 * by_age[1:-1] + by_age[:-2]
        change[0], change[-1] = change[1], change[-2]
        within = 0.5 * (change[1:] + change[:-1])
        less = np.append(0.0, _convolve(self.bend, within)[: self.steps])
        less -= less[-1] * failed / failed[-1]
        return np.maximum(failed + less, 0.0)

    def entry(self) -> "_Entry":
        """The units working at a test, back in service when it is over."""
        if self._entry is None:
            self._entry = _Entry(
                self.G,
                lambda s: _density(_survival(self.test), s, self.test_knots),
                self.grid,
                self.test.fixed,
                bends=self.test_knots,
            )
        return self._entry

    @property
    def test_integral(self) -> float:
        """``integral_0^T G(s) ds``."""
        return float(self.interval - self.test.in_progress(self.grid).sum())


class _Survival:
    """A life's survival function and its CDF on the age grid ``origin + i
    h``, times the share of the units whose life it is (see ``_Setup``), each
    as itself, worked out a block at a time as the ages a walk reaches grow."""

    def __init__(self, setup: _Setup, origin: float):
        self.life, self.share = setup.life, setup.share
        self.origin, self.h, self.node = origin, setup.h, setup.node
        self.lo = 0
        self.values = np.empty((2, 0))
        self.count = 0

    def window(self, lo: int, hi: int) -> np.ndarray:
        """The chances of lasting to the ages from ``lo`` to ``hi`` on the
        grid, and of not (a row each)."""
        if lo < self.lo or hi > self.lo + self.values.shape[1]:
            # As far again as it has come, up to a few windows more.
            stop = hi + min(self.count, 16 * (hi - lo))
            x = self.origin + self.h * np.arange(lo, stop)
            both = np.array(
                [_values(of, x) for of in (self.life.sf, self.life.ff)]
            )
            self.values = self.share * np.clip(both, 0.0, 1.0)
            self.lo = lo
            self.count += stop - lo
            if self.count > _MAX_EVALUATIONS:
                raise _too_long(
                    self.node,
                    "its life lasts so long against its test interval that "
                    "a renewal cycle runs over too many tests",
                )
        return self.values[:, lo - self.lo : hi - self.lo]  # noqa: E203


class _Cycle(NamedTuple):
    """A cycle of a tested unit, lag by lag from the test that starts it
    (see ``_walk``): the probability that the unit is working at the
    ``l``-th test (``p[l]``); its failures in the ``l``-th interval by its
    end (``fail[l]``), and by each point of the grid for the first lags
    (``failures``); and over all its lags, by their remainder on division
    by ``per``, the sums of ``p`` and of the failures (``p_by``,
    ``failures_by``)."""

    p: np.ndarray
    fail: np.ndarray
    failures: np.ndarray
    p_by: np.ndarray
    failures_by: np.ndarray


#: A convolution with an operand this short or shorter is worked out
#: directly, as scipy chooses to, and a longer one by FFT: without scipy's
#: choosing each time, which cost as much as the walk's convolutions in an
#: interval search (#229).
_DIRECT = 64


def _convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a`` convolved with ``b`` (see ``_DIRECT``)."""
    if not (len(a) and len(b)):
        return np.zeros(max(len(a) + len(b) - 1, 0))
    if min(len(a), len(b)) <= _DIRECT:
        return np.convolve(a, b)
    from scipy.signal import fftconvolve

    return fftconvolve(a, b)


def _correlate(a: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``a`` correlated with the shorter ``v``, where ``v`` lies within
    ``a`` (see ``_DIRECT``)."""
    if min(len(a), len(v)) <= _DIRECT:
        return np.correlate(a, v, mode="valid")
    from scipy.signal import fftconvolve

    return fftconvolve(a, v[::-1], mode="valid")


def _trimmed(lo: int, ages: np.ndarray):
    """Masses on the age grid without those below the rounding of the
    convolutions that made them (relative to the largest), and without
    the ends that hold less than ``_TRIM`` between them."""
    if not ages.size:
        return 0, ages
    ages = np.where(ages > _ROUNDING * ages.max(), ages, 0.0)
    ahead = np.cumsum(ages)
    behind = np.cumsum(ages[::-1])
    first = int(np.searchsorted(ahead, _TRIM, side="right"))
    last = len(ages) - int(np.searchsorted(behind, _TRIM, side="right"))
    if first >= last:
        return 0, np.empty(0)
    return lo + first, ages[first:last]


def _one_unit(setup: _Setup, start: float, spread: int):
    """A unit working at a test at the age ``start``, followed through that
    test and those after it: at each, ``(all_, lost)``, the chance that it
    (and, for a unit ``i`` steps younger, up to ``spread`` of them, that it)
    is not working any more by each point of the interval that follows, the
    test not counted, from ``spread`` steps before the test on, out of
    ``all_``. While it probably works that is the chance that it has failed,
    out of its share; and after that less the chance that it works, out of 0:
    of the two, the smaller keeps its digits, and so do its changes. It ends
    with the first test at which it has surely failed."""
    steps, g = setup.steps, setup.g
    reach = len(g) - 1
    lo = int(np.floor(start / setup.h))
    survival = _Survival(setup, start - lo * setup.h)
    ages = np.ones(1)
    while True:
        lasts, failed = survival.window(lo - spread, lo + len(ages) + steps)
        if lasts[-1] > 0.5 * setup.share:
            yield setup.share, _correlate(failed, ages)
        else:
            works = _correlate(lasts, ages)
            yield 0.0, -works
            if works[0] < NEGLIGIBLE:
                return
        lo, ages = _trimmed(
            lo - reach + steps, np.maximum(_convolve(ages, g[::-1]), 0.0)
        )
        # What the trimming dropped, put back: the unit is somewhere.
        ages = ages / float(ages.sum())


def _working(
    setup: _Setup,
    restart: Optional[_Restart] = None,
    alive: Optional[Tuple[float, float]] = None,
):
    """For each test of a cycle (see ``_walk``), ``(all_, lost)``: how many
    of the units in service are not working any more by each point of the
    interval after it, the test not counted, out of how many (see
    ``_one_unit``).

    A unit put into service in one interval goes through its tests as one put
    in as far into any other: what one unit does, from each point of an
    interval on (``_one_unit``), is worked out once, and the units put in are
    convolved with it, over the intervals and the points of each together."""
    steps = setup.steps
    first: List[np.ndarray] = [np.zeros((1, steps + 1))]
    if alive is not None:
        put_in, start, spread = np.array([[alive[1]]]), float(alive[0]), 0
    elif restart is not None and restart.fixed_at is not None:
        # All go in at one time after a test: their ages are exact.
        put_in = restart.masses.sum(axis=1, keepdims=True)
        start, spread = setup.interval - restart.fixed_at, 0
    else:
        assert restart is not None
        # At their first test they are as they went in, over a time
        # (``_Restart.lasting``), and masses on the ages from then on, from
        # a step before the test (``_Restart.spread``).
        spread = int(np.flatnonzero(restart.spread.any(axis=0))[-1])
        put_in, start = restart.spread[:, : spread + 1], setup.interval
        start += setup.h
        lags = range(restart.lags)
        first.append(-np.array([restart.lasting(lag) for lag in lags]))
    unit = _one_unit(setup, start, spread)
    if len(first) > 1:
        next(unit)
    # In turn, by as many of the unit's tests as intervals it may go in in;
    # each adds to the tests after them too.
    lost = np.concatenate(first)
    all_ = np.zeros(len(lost))
    done = len(first)
    yield from zip(all_[:done], lost[:done])
    all_, lost = all_[done:], lost[done:]
    size = max(len(put_in), 64)
    from scipy.signal import fftconvolve

    while True:
        block = list(islice(unit, size))
        if not block:
            break
        out_of, by_unit = (np.array(part) for part in zip(*block))
        more = np.convolve(put_in.sum(axis=1), out_of)
        found = fftconvolve(put_in, by_unit, axes=(0, 1))
        found = found[:, spread : spread + steps + 1]  # noqa: E203
        count = max(len(found), len(lost))
        lost = _padded(lost, count) + _padded(found, count)
        all_ = _padded(all_, count) + _padded(more, count)
        done = len(block)
        yield from zip(all_[:done], lost[:done])
        all_, lost = all_[done:], lost[done:]
    yield from zip(all_, lost)


def _walk(
    setup: _Setup,
    restart: Optional[_Restart] = None,
    alive: Optional[Tuple[float, float]] = None,
    keep: int = 0,
    per: int = 1,
    most: float = np.inf,
) -> _Cycle:
    """A cycle of a tested unit, lag by lag from the test that starts it
    (see the module docstring): of the units ``restart`` puts into
    service, or ``alive``, ``(age, weight)``, a unit working at the first
    test with probability ``weight`` times its survival to that age (from
    a state: on an age grid through it). It is followed until the unit has
    surely failed, or for the ``most`` lags; ``failures`` keeps the first
    ``keep`` lags'."""
    if isinstance(restart, _Starts) and len(restart.kinds) > 1:
        return _walk_each(setup, restart, keep, per, most)
    lags = 2 if restart is None else restart.lags
    p_list: List[float] = []
    fail_list: List[float] = []
    kept: List[np.ndarray] = []
    p_by = np.zeros(per)
    failures_by = np.zeros((per, setup.steps + 1))
    for lag, (all_, lost) in enumerate(_working(setup, restart, alive)):
        p = max(float(all_ - lost[0]), 0.0)
        # Ever more of them, but for the rounding: where none are in service
        # yet, that is all there is, and nothing is to be measured by it.
        by_age = np.maximum.accumulate(np.maximum(lost - lost[0], 0.0))
        failures = setup.failed_after(by_age)
        if restart is not None and lag < restart.lags:
            failures = failures + restart.failed(lag)
        p_list.append(p)
        fail_list.append(float(failures[-1]))
        if lag < keep:
            kept.append(failures)
        p_by[lag % per] += p
        failures_by[lag % per] += failures
        if lag >= lags and p < NEGLIGIBLE or lag + 1 >= most:
            break
    failures_kept = np.zeros((keep, setup.steps + 1))
    if kept:
        failures_kept[: len(kept)] = kept
    return _Cycle(
        np.array(p_list),
        np.array(fail_list),
        failures_kept,
        p_by,
        failures_by,
    )


class _OfAge:
    """The unit in service at 0, or back first after it: from ``begin`` on, in
    the interval after the ``lag``-th test (the 0-th: before the first, at
    ``first``), with the chance ``weight`` and of ``age`` then. Where its tests
    take no time, or a time that is known, so is its age ever after, and it is
    followed on its life alone: no walk, whose ages are on the grid.

    Where its life may start to fail, or has failed by, what it does does not
    go on evenly from one of the grid's points to the next: in the intervals
    ``near`` those times it is read as it is (``by``)."""

    def __init__(
        self,
        setup: _Setup,
        first: float,
        begin: float,
        lag: int,
        age: float,
        weight: float,
    ):
        self.setup, self.first, self.begin = setup, first, begin
        self.lag, self.age, self.weight = lag, age, weight
        assert setup.test.fixed is not None
        #: How long each test keeps it off line, when it does not age.
        self.off = setup.test.fixed
        #: The ages at which its life may start to fail, or has failed by,
        #: and when it comes to each.
        self.edges = _edges(setup, age)
        self.dates, k = _comes_to(setup, first, begin, lag, age)
        self.near = np.union1d(k, k + 1)

    def aged(self, k: np.ndarray) -> np.ndarray:
        """Its age at the ``k``-th test."""
        test = self.first + (k - 1) * self.setup.interval
        return self.age + (test - self.begin) - (k - self.lag - 1) * self.off

    def by(
        self, k: np.ndarray, x: np.ndarray, s: np.ndarray, rate: bool = False
    ):
        """The chance that it works at the ``k``-th test (one after it is put
        in) and has failed by ``x``, ``s`` after it (or with ``rate``, how
        fast it fails then)."""
        setup, start = self.setup, self.aged(k)
        # As old as at the test until that is over.
        age = start + np.maximum(s - self.off, 0.0)
        if len(self.dates):
            age = _among(age, self.edges, x, self.dates)
        if rate:
            fails = np.where(s >= self.off, setup.fails_at(age), 0.0)
        else:
            fails = np.where(
                setup.failed_by(start) <= 0.5 * setup.share,
                setup.failed_by(age) - setup.failed_by(start),
                setup.lasts_by(start) - setup.lasts_by(age),
            )
        return np.where(k > self.lag, self.weight * fails, 0.0)

    def passed(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each of the first ``n`` tests: the chance that it works at it,
        and that it fails in the interval after it, by its end and by each
        point of the grid (see ``_Cycle``)."""
        setup, lag = self.setup, self.lag
        k = np.arange(n)
        works = np.zeros(n)
        works[lag + 1 :] = self.weight * setup.lasts_by(  # noqa: E203
            self.aged(k[lag + 1 :])  # noqa: E203
        )
        on = np.flatnonzero(works >= NEGLIGIBLE)
        failures = np.zeros((n, setup.steps + 1))
        test = self.first + (k[on] - 1) * setup.interval
        x = test[:, None] + setup.grid
        failures[on] = self.by(k[on, None], x, setup.grid)
        return works, failures[:, -1].copy(), failures


class _PutInLater:
    """The units that tests which find a failure put into service, each at a
    time after its test that is known, where their life may start to fail, or
    has failed by: in the intervals ``near`` those times, as many tests after
    the one that found the failure, each by its age (``_OfAge``). On the grid
    all of them would start to fail in the course of a cell."""

    def __init__(self, unit: "TestedUnit"):
        setup = unit.setup
        assert setup.restart.atom is not None
        lag, at = setup.restart.atom
        self.interval = T = setup.interval
        #: One of them, on the frame from the test that finds the failure.
        self.one = _OfAge(setup, T, lag * T + at, lag, 0.0, 1.0)
        self.near = self.one.near[self.one.near > lag].tolist()
        #: How far into an interval they come to those times.
        self.within = np.unique(self.one.dates % T)
        self.unit = unit

    @cached_property
    def walked(self) -> np.ndarray:
        """What the rows have of them, by each point of the grid in the
        intervals after the test that found the failure: the walk's."""
        keep = max(self.near, default=0) + 1
        return self.unit._regular(keep, keep).failures

    def known(self, found: Callable, s: np.ndarray, rate: bool):
        """What is known of them ``s`` after the tests that start intervals,
        as ``_failed_at`` takes it: ``found(n)`` is the chance that the
        ``n``-th test before each of those found a failure."""
        each, out = [(n, found(n)) for n in self.near], np.zeros(len(s))
        for n, share in each:
            some = share > 0.0
            x = n * self.interval + s[some]
            fails = self.one.by(np.array(n), x, s[some], rate)
            out[some] += share[some] * fails

        def by_point(j):
            return sum(share * self.walked[n, j] for n, share in each)

        return by_point, out


def _added(known: list):
    """What is known of several kinds of units (see ``_failed_at``),
    together; None if of none."""
    if not known:
        return None
    return (
        lambda j: sum(by_point(j) for by_point, _ in known),
        sum(by for _, by in known),
    )


class _OfTests:
    """The unit that ``_OfAge`` follows where its tests take a time that
    varies, and so its age does: the walk's (``_walk``), on the grid's step,
    but in the intervals ``near`` the times at which its life may start to
    fail, or has failed by, which the tests' times spread.

    By when it has been off line for ``m`` tests and in service for a life is
    a sum of so many times, as a table (``_tabulated``), which keeps its
    digits from the soonest it can be. So one put in at 0 that works at a test
    with ``m`` before it has failed ``s`` after it if its life and those ``m``
    end so soon after the test that what is left of ``s`` is longer than the
    test takes."""

    def __init__(
        self,
        setup: _Setup,
        first: float,
        begin: float,
        lag: int,
        age: float,
        weight: float,
    ):
        self.setup, self.first, self.begin = setup, first, begin
        self.lag, self.age, self.weight = lag, age, weight
        self._test: Optional[Tabulated] = None
        self._tests: Dict[int, Tabulated] = {}
        self._sums: Dict[int, Tabulated] = {}
        self._fails: Dict[int, Tabulated] = {}
        #: What the chances in each of the intervals are to be taken times to
        #: go on from the walk's before them.
        self._share: Dict[int, float] = {}
        self.near = np.array(sorted(self._near()), dtype=int)

    def _near(self) -> set:
        """The intervals near one of the edges of its life: from the one that
        it may come to it in at the soonest, to the one after that in which it
        has, however long the tests take."""
        setup, lag, T = self.setup, self.lag, self.setup.interval
        near: set = set()
        # (Of many, how far their sum goes past its mean grows as its root.)
        mean, left = setup.test.mean(), _soonest(setup)
        past = setup.test.tail() - mean
        for end, k in zip(
            *_comes_to(setup, self.first, self.begin, lag, self.age)
        ):
            # In service so long by then, and so many tests: more as those
            # it goes through take longer.
            in_service = end - self.begin - (k - lag) * left
            last = int(k)
            while True:
                many = last - lag
                off = many * mean + math.sqrt(many) * past
                by = self.begin + in_service + off
                then = lag + math.ceil((by - self.first - lag * T) / T)
                if then <= last:
                    break
                last = then
            near.update(range(int(k), last + 2))
        return {k for k in near if k > lag}

    def _of(self, tests: int) -> Tabulated:
        """How long so many of its tests take together."""
        if tests not in self._tests:
            half = tests // 2
            self._tests[tests] = (
                self._one
                if tests == 1
                else _then(self._of(tests - half), self._of(half))
            )
        return self._tests[tests]

    @property
    def _one(self) -> Tabulated:
        """How long one takes."""
        if self._test is None:
            self._test = tabulated_life(self.setup.test.model)
        return self._test

    def _gone(self, tests: int) -> Tabulated:
        """When its life ends, with so many tests gone through, from when it
        was new."""
        if tests not in self._sums:
            if tests == 0:
                ends = tabulated_life(self.setup.life)
            elif tests - 1 in self._sums:
                ends = _then(self._sums[tests - 1], self._one)
            else:
                ends = _then(self._gone(0), self._of(tests))
            self._sums[tests] = ends
        return self._sums[tests]

    def _within(self, k: int) -> Tabulated:
        """When one put in and working at the ``k``-th test fails, by its age
        if its tests had not kept it off line, as if the next were not done:
        a table, as it is asked for at many times."""
        if k not in self._fails:
            ends, one = self._gone(k - self.lag - 1), self._one
            start = self._at_test(k)

            def chances(t: np.ndarray) -> np.ndarray:
                by = np.maximum(t, start)
                fails, lasts, pace = over(
                    ends, one, start, by, by, -1.0, pace=True
                )
                if one.now > 0.0:  # some tests take no time
                    before, after = ends.by(start), ends.by(by)
                    late = ends.later(start) - ends.later(by)
                    late = np.where(before < 0.5, after - before, late)
                    fails = fails + one.now * late
                    pace = pace + one.now * by * ends.density(by)
                lasts = lasts + ends.later(by)
                return np.array([np.zeros(len(t)), fails, lasts, pace])

            breaks = np.add.outer(np.append(start, ends.breaks), one.breaks)
            breaks = np.append(start, breaks)
            self._fails[k] = Tabulated(
                chances,
                breaks[breaks >= start],
                0.0,
                ends.times[-1] + one.times[-1],
                float(ends.later(start)),
                settled=ends.settled and one.settled,
            )
        return self._fails[k]

    def _at_test(self, k: int) -> float:
        """What its age would be at the ``k``-th test if none kept it off
        line."""
        test = self.first + (k - 1) * self.setup.interval
        return float(self.age + test - self.begin)

    def by(
        self, k: np.ndarray, x: np.ndarray, s: np.ndarray, rate: bool = False
    ):
        """The same as ``_OfAge.by``, in the intervals ``near``."""
        k, x = np.broadcast_arrays(k, x)
        out = np.zeros(x.shape)
        for one, share in self._share.items():
            on = k == one
            if on.any():
                fails = self._within(one)
                age = self.age + x[on] - self.begin
                out[on] = share * (fails.density if rate else fails.by)(age)
        return out

    def put_into(self, works, fail, failures) -> None:
        """Puts it into the walk's ``works``, ``fail`` and ``failures`` (see
        ``_Cycle``), where it is near those times. What the walk has after them
        goes on from there, so that its chances add up from test to test."""
        setup, n = self.setup, len(works)
        for k in self.near[self.near < n].tolist():
            if works[k] < NEGLIGIBLE:
                continue
            within = self._within(k)
            if within.ever <= 0.0:
                continue
            share = self._share[k] = works[k] / within.ever
            test = self.first + (k - 1) * setup.interval
            x = test + setup.grid
            failures[k] = self.by(np.array(k), x, setup.grid)
            fail[k] = failures[k, -1]
            if k + 1 == n:
                break
            after = share * float(within.later(self._at_test(k + 1)))
            on = after / works[k + 1] if works[k + 1] > 0.0 else 0.0
            works[k + 1 :] *= on  # noqa: E203
            fail[k + 1 :] *= on  # noqa: E203
            failures[k + 1 :] *= on  # noqa: E203
            if on == 0.0:
                works[k + 1] = after


def _then(first: Tabulated, second: Tabulated) -> Tabulated:
    """One time and then another, as a table."""
    return InTurnSurvival([first, second]).life


def _soonest(setup: _Setup) -> float:
    """The least that a test takes."""
    if setup.test.fixed is not None:
        return setup.test.fixed
    takes = life_edges(setup.test.model)
    return 0.0 if takes is None else max([0.0, *takes[:1].tolist()])


def _edges(setup: _Setup, age: float = 0.0) -> np.ndarray:
    """The ages past ``age`` at which its life may start to fail, or has
    failed by."""
    edges = life_edges(setup.life)
    return np.empty(0) if edges is None else np.sort(edges[edges > age])


def _comes_to(
    setup: _Setup, first: float, begin: float, lag: int, age: float
) -> Tuple[np.ndarray, np.ndarray]:
    """When a unit put into service at ``begin``, of ``age`` (see ``_OfAge``),
    may come to each of the ages at which its life may start to fail, or has
    failed by (``life_edges``), at the soonest: a test keeps it off line, not
    ageing. And in the interval after which test that is."""
    left, T = _edges(setup, age) - age, setup.interval
    least = _soonest(setup)
    # (Of the tests, those it goes through before then.)
    after = left - (first + lag * T - begin)
    tests = np.where(after > 0.0, np.ceil(after / (T - least)), 0.0)
    return begin + left + tests * least, lag + tests.astype(int)


def _walk_each(
    setup: _Setup, starts: _Starts, keep: int, per: int, most: float
) -> _Cycle:
    """``_walk`` for units put into service in more than one way (over a
    time, or at one or another fixed time after a test): each kind's
    cycle, weighted and added (a cycle is linear in its start), so that
    each is followed on its own ages."""
    total: Optional[list] = None
    for parts in starts.kinds.values():
        kind = _Starts(setup, parts)
        share = kind.weight / starts.weight
        cycle = [
            share * part for part in _walk(setup, kind, None, keep, per, most)
        ]
        if total is None:
            total = cycle
            continue
        # By lag: the shorter of the two goes on as zeros.
        for i in range(2):
            n = max(len(total[i]), len(cycle[i]))
            total[i] = _padded(total[i], n) + _padded(cycle[i], n)
        for i in range(2, 5):
            total[i] = total[i] + cycle[i]
    assert total is not None
    return _Cycle(*total)


class _Rows(NamedTuple):
    """Test intervals' values, a row each: ``s`` after the test that
    starts one, the unit is up with probability ``tested * G(s) + sum_l
    coef[l] * restart.cdf(l, s) - failures(s)`` and down with ``tested *
    (1 - G(s)) + sum_l coef[l] * (restart.pending(l) - restart.cdf(l, s))
    + failures(s) + missed`` (see the module docstring): ``tested`` the
    probability that it was working at the test (and so off line until the
    test is over), ``coef[l]`` that the test ``l`` before found a failure,
    ``failures`` its expected failures in the interval by each point of the
    grid, ``missed`` that a failure from before the test, which a test
    missed, waits through it; ``inspected`` the probability that the test
    is done (it is not in a repair) and ``found`` that it finds a
    failure."""

    tested: np.ndarray
    coef: np.ndarray
    failures: np.ndarray
    missed: np.ndarray
    inspected: np.ndarray
    found: np.ndarray


def _stacked(*parts: _Rows) -> _Rows:
    parts = tuple(part for part in parts if len(part.tested))
    return _Rows(
        *(np.concatenate([part[i] for part in parts]) for i in range(6))
    )


def _full(per: int, coverage: float, positions: np.ndarray) -> np.ndarray:
    """Whether the tests at ``positions`` in the full tests' period find
    every failure."""
    if coverage >= 1.0 or per == 1:
        return np.ones(np.shape(positions), dtype=bool)
    return np.asarray(positions) % per == 0


def _found(
    fail: np.ndarray, positions: np.ndarray, coverage: float, per: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    """The failures in each interval (``fail[l]``, found or missed at the
    test that ends it, at ``positions[l]`` in the full tests' period):
    the expected failures found at each test (by its index, from 1); those
    missed and waiting through each interval; and the expected tests of a
    failed unit (each test from its failure to the one that finds it)."""
    n = len(fail)
    j = np.arange(1, n + 1)
    full = _full(per, coverage, positions)
    chance = np.where(full, 1.0, coverage)
    wait = np.where(full, 0, (-np.asarray(positions)) % per)
    found = np.bincount(j, fail * chance, n + per + 1)
    found += np.bincount(j + wait, fail * (1.0 - chance), n + per + 1)
    edges = np.bincount(j, fail * (1.0 - chance), n + per + 2)
    edges -= np.bincount(j + wait, fail * (1.0 - chance), n + per + 2)
    missed = np.maximum(np.cumsum(edges)[: n + per + 1], 0.0)
    tests = float(fail @ (chance + (1.0 - chance) * (wait + 1)))
    return found, missed, tests


class _Chain:
    """An exponential life's unit from test to test: at each, the
    probability that it is working (``W``), that it failed since the last
    test (``fresh``) or before it, missed by a test (``missed``), and that
    each of the last tests found a failure whose unit is not yet back in
    service (``history``, by how many tests ago). From these, an
    interval's row (see ``_Rows``) and the next test's state follow."""

    def __init__(self, setup: _Setup, coverage: float, per: int, first=None):
        self.setup, self.coverage, self.per = setup, coverage, per
        F = setup.F
        restart = setup.restart
        self.tf = setup.failed_after(F)
        self.kappa = 1.0 - float(self.tf[-1])
        self.rf = np.array(
            [restart.failed(lag) for lag in range(restart.lags)]
        )
        share = restart.masses.sum(axis=1)
        self.a = share - self.rf[:, -1]
        self.lags = restart.lags
        self.pending = restart.pending(np.arange(self.lags))
        #: A unit in a repair at 0 (from a state): its restart on the frame
        #: from the test before 0.
        self.first = first
        if first is not None:
            self.rf0 = np.array(
                [first.failed(lag) for lag in range(first.lags)]
            )
            self.a0 = first.masses.sum(axis=1) - self.rf0[:, -1]

    def state(self, W: float, fresh: float) -> np.ndarray:
        """A state with nothing missed or in a repair."""
        out = np.zeros(2 + self.lags)
        out[0], out[1] = W, fresh
        return out

    def step(self, x: np.ndarray, position: int, lag: Optional[int] = None):
        """The row of the interval after a test at ``position`` in the full
        tests' period, from the state ``x`` there, and the next test's
        state; ``lag``, the test's index from the test before 0, for the
        first unit's restart."""
        (W, coef, *rest), after = self._to_the_next(x, position, lag)
        failures = W * self.tf + coef @ self.rf
        if self.first is not None and lag is not None:
            if lag < self.first.lags:
                failures = failures + self.rf0[lag]
        return (W, coef, failures, *rest), after

    def _to_the_next(self, x, position: int, lag: Optional[int] = None):
        """``step`` without the interval's failures by each point of the
        grid, of which the next test's state needs but the last."""
        W, fresh, missed = x[0], x[1], x[2]
        history = x[3:]
        full = bool(_full(self.per, self.coverage, np.array([position]))[0])
        chance = 1.0 if full else self.coverage
        found = fresh * chance + (missed if full else 0.0)
        waiting = (0.0 if full else missed) + fresh * (1.0 - chance)
        coef = np.concatenate([[found], history])[: self.lags]
        failed = W * self.tf[-1] + float(coef @ self.rf[:, -1])
        working = W * self.kappa + float(coef @ self.a)
        inspected = 1.0 - float(coef[1:] @ self.pending[1:])
        if self.first is not None and lag is not None:
            if lag < self.first.lags:
                failed += float(self.rf0[lag, -1])
                working += float(self.a0[lag])
            inspected -= float(self.first.pending(lag))
        after = np.concatenate([[working, failed, waiting], coef[:-1]])
        return (W, coef, waiting, inspected, found), after

    def rows(self, x: np.ndarray, positions, first_lag=None, settled=None):
        """The rows from the state ``x`` at the first of the tests at
        ``positions``; and with ``settled``, the long run's state at each
        place in the period, the index of the row from which they are the
        long run's (the state at its test the long run's, and the first
        unit's restart over), the rows stopping there (None if they do not
        get there), else the state after the last."""
        out: list = []
        for k, position in enumerate(positions):
            lag = None if first_lag is None else first_lag + k
            # Within SETTLED of the long run's state, as the walk's rows
            # are: the iterated state settles a few roundings from the
            # stationary one, how few depending on the platform's
            # arithmetic, so a bound at the rounding never met on some.
            if (
                settled is not None
                and (self.first is None or lag >= self.first.lags)
                and np.max(np.abs(x - settled[int(position)])) <= SETTLED
            ):
                return _rows_of(out, self.lags), k
            row, x = self.step(x, int(position), lag)
            out.append(row)
        return _rows_of(out, self.lags), (None if settled is not None else x)

    def long_run(self) -> Tuple[_Rows, list]:
        """The long run's rows, and its states, at each place in the
        period."""
        x = self.stationary()
        states: list = []
        out: list = []
        for position in range(self.per):
            states.append(x)
            row, x = self.step(x, position)
            out.append(row)
        return _rows_of(out, self.lags), states

    def stationary(self) -> np.ndarray:
        """The long-run state at a full test."""
        n = 2 + self.lags
        period = np.eye(n)
        for position in range(self.per):
            period = np.array(
                [self._to_the_next(state, position)[1] for state in period.T]
            ).T
        weights = np.concatenate([[1.0, 1.0, 1.0], self.pending[1:]])
        system = np.vstack([period - np.eye(n), weights])
        rhs = np.concatenate([np.zeros(n), [1.0]])
        x = np.linalg.lstsq(system, rhs, rcond=None)[0]
        for _ in range(20):
            x = period @ x
            x = x / float(weights @ x)
        return np.maximum(x, 0.0)


def _rows_of(rows: list, lags: int) -> _Rows:
    if not rows:
        return _Rows(
            np.empty(0),
            np.empty((0, lags)),
            np.empty((0, 0)),
            np.empty(0),
            np.empty(0),
            np.empty(0),
        )
    tested, coef, failures, missed, inspected, found = zip(*rows)
    return _Rows(
        np.array(tested, dtype=float),
        np.array(coef, dtype=float).reshape(len(rows), lags),
        np.array(failures, dtype=float),
        np.array(missed, dtype=float),
        np.array(inspected, dtype=float),
        np.array(found, dtype=float),
    )


class TestedLongRun:
    """A tested unit in the long run: its values in the interval after a
    test at each place in the full tests' period (``rows``, by position;
    see ``_Rows``), and from them its profile over the period, from a full
    test, its means and its rates of events."""

    def __init__(self, setup: _Setup, rows: _Rows, per: int):
        self.setup, self.rows, self.per = setup, rows, per
        self.interval = setup.interval
        self.period = per * setup.interval
        T = self.interval
        restart = setup.restart
        lags = restart.lags
        G = setup.test_integral
        cdfs = np.array([restart.integral(lag) for lag in range(lags)])
        pend = restart.pending(np.arange(lags))
        # The failures by each time since the test, integrated as they
        # are between the grid's points (``_failed_at``): three Gauss
        # points between the times a row may bend at.
        edges = np.append(_within(setup), T)
        points, shares = _GAUSS3
        middle, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
        s = (middle[:, None] + half[:, None] * points[None, :]).ravel()
        weights = (half[:, None] * shares[None, :]).ravel()
        grid_integral = np.zeros(per)
        for position in range(per):
            index = np.full(len(s), position)
            entered, _ = _entered(setup, rows, index, s)
            failed = _failed_at(setup, rows, index, s, entered)
            grid_integral[position] = float(weights @ failed)
        # A unit dead on arrival is not up once it is in.
        works = 1.0 - setup.dead
        up = rows.tested * G + rows.coef @ (works * cdfs) - grid_integral
        down = (
            rows.tested * (T - G)
            + rows.coef @ (T * pend - works * cdfs)
            + grid_integral
            + T * rows.missed
        )
        #: The mean availability and unavailability over the period (the
        #: latter worked out in its own right).
        self.availability = float(min(1.0, max(0.0, up.sum() / self.period)))
        self.unavailability = float(
            min(1.0, max(0.0, down.sum() / self.period))
        )
        #: Failures, tests done, tests that take a working unit off line
        #: (planned outages) and failures found, per unit time.
        failures = rows.failures[:, -1] + _dead_in(setup, rows)
        self.failures = float(failures.sum() / self.period)
        self.inspections = float(rows.inspected.sum() / self.period)
        self.planned = (
            float(rows.tested.sum() / self.period) if setup.timed else 0.0
        )
        self.corrective = float(rows.found.sum() / self.period)
        #: The chance that each test, by its place in the period, takes a
        #: working unit off line, and that it does for some time.
        self.stopped = rows.tested if setup.timed else np.zeros(per)
        self.off_line = self.stopped * (1.0 - setup.over_at_once)

    @property
    def rate(self) -> float:
        """How fast its availability falls between tests: its failures per
        unit of up time."""
        if self.availability <= 0.0:
            return 1.0 / self.interval
        return self.failures / self.availability

    def _place(self, phase) -> Tuple[np.ndarray, np.ndarray]:
        phase = np.asarray(phase, dtype=float)
        position = np.clip(
            np.floor(phase / self.interval).astype(int), 0, self.per - 1
        )
        return position, np.clip(
            phase - position * self.interval, 0.0, self.interval
        )

    def profile(self, phase) -> Tuple[np.ndarray, np.ndarray]:
        """The probabilities of being up and down at each ``phase``, the
        time since the last full test (from 0 to ``period``)."""
        position, s = self._place(phase)
        up, failed, testing = _values_at(self.setup, self.rows, position, s)
        return up, failed + testing

    def failed_profile(self, phase) -> np.ndarray:
        """The probability of being down unplanned at each ``phase``: down,
        but not off line for a test of a working unit."""
        position, s = self._place(phase)
        return _values_at(self.setup, self.rows, position, s)[1]

    def failed(self, phase, since: np.ndarray) -> np.ndarray:
        """The failures from a test to each time ``since`` it (a row for
        each ``phase`` in the interval after it), units dead on arrival
        included (but for those put in at an exact time: see
        ``arrivals``)."""
        position, _ = self._place(phase)
        s = np.clip(since, 0.0, self.interval)
        index = np.broadcast_to(position[:, None], s.shape)
        entered, _ = _entered(self.setup, self.rows, index, s)
        failed = _failed_at(self.setup, self.rows, index, s, entered)
        for each in entered[1:]:
            dead = self.setup.dead * each.weight
            failed = failed + dead * each.entry.over_time(s)
        return failed

    def intensity(self, phase) -> np.ndarray:
        """The rate of failing at each ``phase``: an exponential life's
        rate while the unit is up, which is as exact as its profile (the
        test's and the restart's CDFs are exact at any time); for any
        other life, the slope of its failures on the grid cell it falls
        in."""
        position, s = self._place(phase)
        if self.setup.rate is not None:
            up = _values_at(self.setup, self.rows, position, s)[0]
            return self.setup.rate * up
        entered, _ = _entered(self.setup, self.rows, position, s)
        rate = _failing(self.setup, self.rows, position, s, entered)
        return np.maximum(rate, 0.0)

    def arrivals(self) -> List[Tuple[float, float]]:
        """The times over the period at which a unit is put in at an exact
        time, and the chance at each that it is dead on arrival."""
        dead = self.setup.dead * self.rows.coef
        return [
            (k * self.interval + at, share * float(dead[k, lag]))
            for share, lag, at in self.setup.restart.atoms
            for k in range(self.per)
        ]

    def edges(self) -> np.ndarray:
        """Over the period, the grid's points and where the test's and the
        restart's CDFs bend: the edges of cells on which the profile is
        smooth."""
        within = _within(self.setup)
        return np.unique(
            (
                self.interval * np.arange(self.per)[:, None] + within[None, :]
            ).ravel()
        )


def _bends(
    setup: _Setup, restart: Optional[_Restart] = None, near: bool = True
) -> list:
    """Where across an interval a row bends other than at its grid's
    points: the test's and the restarts' knots (``restart``, by default
    the setup's), and, for a life that is not exponential, times closing
    in on where new units start going into service, where their rate of
    failing may rise as a power of their age (or fall as one, without
    bound, from a fixed time), and on where their lives' offsets then end
    (``life_edges``): or, without those ``near`` it, just where that is."""
    restart = setup.restart if restart is None else restart
    parts = [setup.test_knots if near else np.array([setup.test.fixed or 0.0])]
    within = restart.knots if near else restart.starts
    parts += [within(lag) for lag in range(restart.lags)]
    if setup.rate is None:
        closing = setup.h * 2.0 ** -np.arange(40.0, -1.0, -1.0)
        closing, T = closing if near else np.empty(0), setup.interval
        for lag in range(restart.lags):
            for start in restart.starts(lag):
                parts.append(start + closing)
                dates, _ = _comes_to(setup, T, lag * T + start, lag, 0.0)
                for at in dates % T:
                    parts += [np.array([at]), at + closing]
    return parts


def _within(setup: _Setup) -> np.ndarray:
    """Where across an interval a row may bend: its grid's points, and
    where else it does (``_bends``)."""
    within = np.unique(np.concatenate([setup.grid[:-1]] + _bends(setup)))
    return within[(within >= 0.0) & (within < setup.interval)]


def _values_at(
    setup: _Setup, rows: _Rows, index, s, first=None, lag=None, known=None
):
    """The probabilities of being up, of being down unplanned (failed:
    unseen, in the test that found it, or in its repair), and of being off
    line for a test of a working unit (planned), in the rows ``index`` at
    ``s`` after their tests (with ``first``, a first unit's restart, at each
    one's ``lag`` from it, and what is ``known`` of one, see ``_failed_at``):
    each a sum of its own, so that a small one keeps its digits beside a
    larger."""
    index = np.asarray(index, dtype=int)
    s = np.asarray(s, dtype=float)
    entered, pending = _entered(setup, rows, index, s, first, lag)
    fails = _failed_at(setup, rows, index, s, entered, known=known)
    # The first of them are the units working at the test.
    tested = entered[0]
    testing = tested.weight * (1.0 - tested.cdf)
    up = tested.weight * tested.cdf
    failed = rows.missed[index] + fails
    works = 1.0 - setup.dead
    for (weight, cdf, _, _), wait in zip(entered[1:], pending[1:]):
        up = up + weight * works * cdf
        failed = failed + weight * (wait - works * cdf)
    return (
        np.clip(up - fails, 0.0, 1.0),
        np.clip(failed, 0.0, 1.0),
        np.clip(testing, 0.0, 1.0),
    )


class _In(NamedTuple):
    """Units going into service in an interval, for each time asked:
    their probability, the chance that they are in service by then and
    their ``_Entry``; and for those the setup's restart puts in, how
    many tests before the interval's the one that found them failed
    was (``back``)."""

    weight: Any
    cdf: Any
    entry: Any
    back: Optional[int] = None


def _entered(setup: _Setup, rows: _Rows, index, s, first=None, lag=None):
    """The units that go into service in the rows ``index``, by ``s``
    after their tests: those working at the test, when it is over, and
    those the tests before found failed (and ``first``, a first unit's
    restart, at each row's ``lag`` from it), each as its probability, the
    chance that it is in service by ``s`` and its ``_Entry``; and for
    each, the chance that it is not by the interval's end."""
    restart = setup.restart
    test = setup.entry()
    entered = [_In(rows.tested[index], test.cdf(s), test)]
    pending = [1.0]
    for back in range(restart.lags):
        coef = rows.coef[index, back]
        if not np.any(coef):
            continue
        entry = restart.entry(back)
        entered.append(_In(coef, entry.cdf(s), entry, back))
        pending.append(float(restart.pending(back)))
    if first is not None:
        for back in np.unique(lag[lag < first.lags]):
            on = lag == back
            entry = first.entry(int(back))
            cdf = np.zeros(s.shape)
            cdf[on] = entry.cdf(s[on])
            entered.append(_In(on.astype(float), cdf, entry))
            pending.append(float(first.pending(back)))
    return entered, pending


def _returning(entered: List[_In], s: np.ndarray) -> np.ndarray:
    """How fast the units ``entered`` (see ``_entered``) go into service at
    ``s`` after their tests."""
    return sum(
        (each.weight * each.entry.rate(s) for each in entered),
        np.zeros(np.shape(s)),
    )


def _failing(setup: _Setup, rows, index, s, entered, known=None) -> np.ndarray:
    """How fast a unit is failing at ``s`` after the tests of the rows
    ``index``, those going into service dead on arrival included (but for
    those that do at an exact time)."""
    rate = _failed_at(setup, rows, index, s, entered, True, known)
    if setup.dead == 0.0:  # (They may go in at a rate without end.)
        return rate
    # (The first of ``entered`` are the units working at the test.)
    return rate + setup.dead * _returning(entered[1:], s)


def _dead_in(setup: _Setup, rows: _Rows) -> np.ndarray:
    """The units dead on arrival put into service in each row's interval."""
    each = setup.restart.masses.sum(axis=1)
    return setup.dead * (rows.coef @ each)


def _failed_at(
    setup: _Setup,
    rows,
    index,
    s,
    entered,
    rate: bool = False,
    known: Optional[Tuple[Callable, np.ndarray]] = None,
):
    """The expected failures of units that worked as they were put in, in
    the intervals ``index`` of ``rows`` (a ``_Rows``, or only its failures by
    each point of the grid, for units no test before found failed) at ``s``
    after their tests.

    Between two points of the grid, an exponential life's failures fall
    as its units are exposed: those up at the cell's start, since then,
    and those ``entered`` in the cell (see ``_entered``), from when each
    goes into service (``_Entry.failed``); as a share of the same over
    the whole cell, whose failures are the grid's. So the failures bend
    within a cell where a test's or a repair's CDF does, and their rate
    is the life's while the unit is up: taken as linear across the cell,
    a system's failures with another unit down in the same repairs were
    1e-6 off.

    Any other life's are in parts, each smooth from where it starts: the
    new units each of ``entered`` puts into service (``_new_failed``:
    exact from a fixed time, and else from where they start going in),
    and the units working at the test, which is what is left of the
    table: their failures for each unit of the time they have been back
    from the test, on the grid, times that time, which is exact at any
    time (``_Setup.back_by``); but for those whose failures are ``known``
    in their own right (``_OfAge``: by each point of the grid, and by ``s``).
    With ``rate``, how fast the unit is failing at ``s``: the same parts'
    rates of change (any other life's only: an exponential life's is its
    rate while it is up)."""
    h, life_rate = setup.h, setup.rate
    s = np.asarray(s, dtype=float)
    shape = s.shape
    s = s.ravel()
    index = np.broadcast_to(np.asarray(index, dtype=int), shape).ravel()
    by_row = None
    if isinstance(rows, _Rows):
        table = rows.failures
        if life_rate is None:
            by_row = setup.restart.by_row(rows.coef)
    else:
        table = rows
    if life_rate is None:
        # The new units: those the tests before found failed, by row
        # (``_Restart.by_row``), and the rest each with its weight at
        # each time.
        new = []
        for weight, _, entry, back in entered:
            if by_row is not None and back is not None:
                entry = entry.exact  # (by_row has the others)
            if entry is None or entry.failures is None or not np.any(weight):
                continue
            new.append((np.broadcast_to(np.ravel(weight), s.shape), entry))
        new_units = _together(
            [(weight, entry.failures) for weight, entry in new],
            None if by_row is None else (by_row.on_grid, index),
        )

        def tested(k):
            others = table[index, k] - new_units(k)
            return others if known is None else others - known[0](k)

        # The units working at the test fail as they are back from it:
        # per unit of the time they have been back by then (the test's
        # CDF, exact at any time, integrated), which changes little.
        back, first = setup.back, setup.back_from

        def per_time(k):
            return tested(k) / back[k]

        level = _through(per_time, s, h, first, setup.steps)
        out = setup.back_by(s) * level
        if rate:
            out = setup.G(s) * level + setup.back_by(s) * _through(
                per_time, s, h, first, setup.steps, rate=True
            )
        out = out + _new_failed(setup, new, s, rate, by_row, index)
        return (out if known is None else out + known[1]).reshape(shape)
    j = np.clip(np.floor(s / h).astype(int), 0, table.shape[1] - 2)
    since = np.clip(s - j * h, 0.0, h)
    start, end = table[index, j], table[index, j + 1]
    up = -start
    for weight, _, entry, _ in entered:
        up = up + np.ravel(weight) * entry.on_grid[j]
    up = np.maximum(up, 0.0)
    part = up * -np.expm1(-life_rate * since)
    whole = up * -np.expm1(-life_rate * h)
    for weight, cdf, entry, _ in entered:
        weight = np.ravel(weight)
        if not np.any(weight):
            continue
        part = part + weight * entry.failed(life_rate, j, s, np.ravel(cdf))
        whole = whole + weight * entry.whole(life_rate)[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(whole > 0.0, part / whole, since / h)
    out = start + (end - start) * np.clip(share, 0.0, 1.0)
    return out.reshape(shape)


def _new_failed(
    setup: _Setup, new: list, s: np.ndarray, rate: bool, by_row, index
):
    """The failures by each ``s`` (or with ``rate``, the rate of failing
    then) of the new units put into service by ``new``, entries each
    with its weight at each ``s``, and by the tests before in the rows
    ``index`` of ``by_row`` (``_Restart.by_row``, if any): each entry
    where it has units, a mixed entry's parts together (``_read``)."""
    out = np.zeros(s.shape)
    if by_row is not None:
        out = _read(setup, [], s, rate, by_row, index)
    for weight, entry in new:
        on = weight != 0.0
        parts = [(1.0, entry)]
        if isinstance(entry, _MixedEntry):
            parts = entry.parts
        members = [(share * weight[on], part) for share, part in parts]
        out[on] += _read(setup, members, s[on], rate)
    return out


def _read(
    setup: _Setup,
    members: list,
    s: np.ndarray,
    rate: bool,
    by_row: Optional[_ByRow] = None,
    index=None,
):
    """New units' failures by each ``s`` (or with ``rate``, their rate of
    failing then): of ``members``, entries each with its weight at each
    ``s``, and of ``by_row``, tables by what they are read on with a row
    for each of several intervals, ``index`` each time's. From a fixed
    time, the life's CDF (or density) at their exact age; else from
    their values on the grid (``_from_start``), and over the first cells
    after they start from those on the finer grid there
    (``_Entry.near``), the rate over the first of its steps being known
    itself (``_Entry.first``). Those read on the same points
    (``_Entry.frame``) are added there first: a cubic through their sum is
    the sum of theirs."""
    h, steps = setup.h, setup.steps
    out = np.zeros(s.shape)
    rows_of = {} if by_row is None else by_row.frames
    frames: Dict[tuple, list] = {frame: [] for frame in rows_of}
    for weight, entry in members:
        if entry.atom is None:
            frames.setdefault(entry.frame, []).append((weight, entry))
            continue
        age = s - entry.atom
        if rate:
            failed = setup.fails_at(age)
        else:
            failed = setup.failed_by(age)
        out += weight * failed
    for frame, together in frames.items():
        on_grid, finer = rows_of.get(frame, (None, None))
        coarse = np.ones(s.shape, dtype=bool)
        if len(frame) > 1:
            start, origin, step, cells, last = frame
            fine = (s >= origin) & (s <= last * h)
            coarse = ~fine
            if rate:
                first = fine & (s - origin <= _FIRST[-1] * step)
                fine &= ~first
                tables = [(w[first], entry.first) for w, entry in together]
                rows = None
                if by_row is not None and frame in rows_of:
                    rows = (by_row.first(frame), index[first])
                out[first] += _at_first(
                    _together(tables, rows), (s[first] - origin) / step
                )
            tables = [(w[fine], entry.near.values) for w, entry in together]
            rows = None if finer is None else (finer, index[fine])
            out[fine] += _from_start(
                _together(tables, rows),
                s[fine] - origin,
                step,
                cells,
                0.0,
                rate,
            )
        tables = [(w[coarse], entry.failures) for w, entry in together]
        rows = None if on_grid is None else (on_grid, index[coarse])
        out[coarse] += _from_start(
            _together(tables, rows), s[coarse], h, steps, frame[0], rate
        )
    return out


def _at_first(rates: Callable, since: np.ndarray) -> np.ndarray:
    """How fast new units fail, ``since`` they start going into service (in
    steps, up to the last of ``_FIRST``), from what it is at those
    (``rates(k)``, see ``_together``): a cubic through the four nearest on
    logarithmic scales, on which a power is a line. Before the first of them
    it goes on as the power it starts as, to its limit at the very start:
    none, or without end, or if that is no power but a rate, that."""
    with np.errstate(divide="ignore", invalid="ignore"):
        place = np.log2(since / _FIRST[0]) / np.log2(_FIRST[1] / _FIRST[0])
        lowest = np.clip(np.floor(place), 1, len(_FIRST) - 3).astype(int) - 1
        near = [np.log(rates(lowest + i)) for i in range(4)]
        t = place - lowest
        level = (
            -near[0] * (t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0
            + near[1] * t * (t - 2.0) * (t - 3.0) / 2.0
            - near[2] * t * (t - 1.0) * (t - 3.0) / 2.0
            + near[3] * t * (t - 1.0) * (t - 2.0) / 6.0
        )
        slope = near[1] - near[0]
        slope = np.where(np.abs(slope) <= _AT_A_RATE, 0.0, slope)
        before = near[0] + np.where(slope == 0.0, 0.0, slope * place)
        level = np.where(place < 0.0, before, level)
        some = np.isfinite(near[0])
    return np.where(some, np.exp(np.where(some, level, 0.0)), 0.0)


def _together(tables: list, by_row=None) -> Callable:
    """Tables on a grid, each with its weight for each time asked, and
    ``by_row``, a table with a row for each of several intervals and
    each time's interval: their weighted sum at the grid's points ``k``
    (one for each time)."""
    weights = np.array([weight for weight, _ in tables])
    values = np.array([table for _, table in tables])

    def on_grid(k):
        out = np.zeros(np.shape(k))
        if tables:
            out = np.einsum("ij,ij->j", weights, values[:, k])
        if by_row is not None:
            out = out + by_row[0][by_row[1], k]
        return out

    return on_grid


def _through(
    on_grid: Callable,
    s: np.ndarray,
    h: float,
    first: int,
    steps: int,
    root: Optional[float] = None,
    rate: bool = False,
) -> np.ndarray:
    """At each ``s``, the cubic through a smooth function's values at
    the four nearest of the grid's points ``k h`` from ``first`` to
    ``steps`` (``on_grid(k)``, for an array of ``k``, each for its own
    ``s``), and through 0 at ``root``, a time before them, if given (the
    polynomial through them all if they are fewer). With ``rate``, the
    cubic's rate of change."""
    s = np.asarray(s, dtype=float)
    extra = 0 if root is None else 1
    count = steps - first + 1 + extra
    size = min(4, count)
    if size <= 0:
        return np.zeros(s.shape)
    cell = np.clip(np.floor(s / h).astype(int), 0, steps - 1)
    # The node at or before each time, and the first of the nodes its
    # cubic goes through.
    at = np.clip(cell - first + extra, 0, count - 1)
    lowest = np.clip(at - 1, 0, count - size)
    # Times are from one of the nodes: the distances between them are then
    # exact beside each other, and a function near 1 keeps the digits of
    # what it is less than 1 by.
    base = first + lowest
    s = s - base * h
    nodes: List[Any] = []
    values: List[np.ndarray] = []
    for i in range(size):
        k = base + i - extra
        if root is None:
            nodes.append(i * h)
            values.append(on_grid(k))
            continue
        inside = lowest + i >= 1
        k = np.maximum(k, first)
        nodes.append(np.where(inside, (k - base) * h, root - first * h))
        values.append(np.where(inside, on_grid(k), 0.0))
    # Lagrange's form: each value times the product of the time's
    # distances from the other nodes over its own node's from them
    # (whole steps, without a root).
    past = [s - node for node in nodes]
    out = np.zeros(s.shape)
    for i in range(size):
        others = [j for j in range(size) if j != i]
        if root is None:
            scale: Any = h ** len(others) * float(
                np.prod([i - j for j in others])
            )
        else:
            scale = _product([nodes[i] - nodes[j] for j in others])
        if not rate:
            term = _product([past[j] for j in others])
        else:
            term = sum(
                _product([past[j] for j in others if j != left_out])
                for left_out in others
            )
        out = out + values[i] * term / scale
    return out


def _product(factors: list):
    """The product of ``factors`` (1 of none)."""
    out: Any = 1.0
    for factor in factors:
        out = out * factor
    return out


def _from_start(
    on_grid: Callable,
    s: np.ndarray,
    h: float,
    steps: int,
    start: float = 0.0,
    rate: bool = False,
) -> np.ndarray:
    """At each ``s``, a function that is 0 until ``start`` and smooth
    from there, from its values at the grid's points (``_through``): the
    cubic through the four points nearest ``s`` from ``start`` on, the
    start itself (where it is 0) one of them unless it is a point of the
    grid. A cubic follows what a line across each cell does not: how a
    rate of failing changes across a cell, which another unit's downtime
    changing there weighs."""
    s = np.asarray(s, dtype=float)
    start = min(max(float(start), 0.0), steps * h)
    first = int(np.ceil(start / h - 1e-9))
    root = None if abs(start - first * h) <= 1e-9 * h else start
    out = _through(on_grid, s, h, first, steps, root, rate)
    return np.where(s >= start, out, 0.0)


def _detections(
    cycle: _Cycle, coverage: float, per: int, n: int, never: float = 0.0
):
    """The tests that find a cycle's failure, for a cycle from a test at
    each place ``q`` in the full tests' period: their distribution over the
    lags, to lag ``n`` (``found[q]``, made to add up to 1, or to 1 less the
    share ``never`` of units that do not fail: the others surely
    fail and are found, but for rounding, which would otherwise leave the
    tests that find failures a renewal process that slowly dies out); the
    failures missed and waiting through each interval (``missed[q]``); and
    the cycle's mean length, in tests (``lengths[q]``)."""
    lags = np.arange(1, len(cycle.fail) + 1)
    found = np.zeros((per, n))
    missed = np.zeros((per, n))
    lengths = np.zeros(per)
    for q in range(per):
        f, m, _ = _found(cycle.fail, (q + lags) % per, coverage, per)
        f = f / (f.sum() / (1.0 - never))
        lengths[q] = float(np.arange(len(f)) @ f)
        found[q], missed[q] = _padded(f, n), _padded(m, n)
    return found, missed, lengths


def _cycle_rows(
    setup: _Setup, cycle: _Cycle, coverage: float, per: int
) -> Tuple[_Rows, np.ndarray, np.ndarray]:
    """The long run's rows, by position, from a cycle (a Markov renewal
    process over where its first test falls in the full tests' period):
    and the long-run chance that a test at each position finds a failure,
    and the cycles' expected lengths, in tests, from each."""
    restart = setup.restart
    n = len(cycle.p) + per + 1
    pend = restart.pending(np.arange(n))
    found, waiting, lengths = _detections(cycle, coverage, per, n)
    moves = np.zeros((per, per))
    missed_by = np.zeros((per, per))
    for q in range(per):
        moves[q] = np.bincount((q + np.arange(n)) % per, found[q], per)
        missed_by[q] = np.bincount(np.arange(n) % per, waiting[q], per)
    if per == 1:
        stationary = np.ones(1)
    else:
        moves = moves / moves.sum(axis=1, keepdims=True)
        system = np.vstack([moves.T - np.eye(per), np.ones(per)])
        rhs = np.concatenate([np.zeros(per), [1.0]])
        stationary = np.linalg.lstsq(system, rhs, rcond=None)[0]
        stationary = np.maximum(stationary, 0.0)
        stationary /= stationary.sum()
    rate = per * stationary / float(stationary @ lengths)
    shift = (np.arange(per)[:, None] - np.arange(per)[None, :]) % per
    tested = (rate[None, :] * cycle.p_by[shift]).sum(axis=1)
    failures = np.einsum("q,pqs->ps", rate, cycle.failures_by[shift])
    missed = np.array(
        [
            sum(rate[q] * missed_by[q, (p_ - q) % per] for q in range(per))
            for p_ in range(per)
        ]
    )
    coef = rate[(np.arange(per)[:, None] - np.arange(restart.lags)) % per]
    inspected = 1.0 - coef[:, 1:] @ pend[1 : restart.lags]  # noqa: E203
    rows = _Rows(tested, coef, failures, missed, inspected, rate.copy())
    return rows, rate, lengths


def _lagged(r: np.ndarray, kernel: np.ndarray, count: int) -> np.ndarray:
    """``out[m] = sum_{j = 1}^{m} r[j] kernel[m - j]`` for ``m`` from 1 to
    ``count`` (``r`` from index 1; ``kernel`` by lag, from 0, its rows
    each an array or a number), as ``out[1:]``."""
    from scipy.signal import fftconvolve

    weights = r[1 : count + 1]  # noqa: E203
    kernel = kernel[:count]
    if len(kernel) < count:
        pad = np.zeros((count - len(kernel),) + kernel.shape[1:])
        kernel = np.concatenate([kernel, pad])
    if kernel.ndim == 1:
        return np.concatenate([[0.0], np.convolve(weights, kernel)[:count]])
    out = np.zeros((count + 1,) + kernel.shape[1:])
    for first in range(0, kernel.shape[1], 512):
        part = kernel[:, first : first + 512]  # noqa: E203
        if count <= 64:
            summed = np.array(
                [weights[: m + 1][::-1] @ part[: m + 1] for m in range(count)]
            )
        else:
            summed = fftconvolve(weights[:, None], part, axes=0)[:count]
        out[1:, first : first + 512] = summed  # noqa: E203
    return out


def _tests_by(
    x: np.ndarray, base: float, k0: int, T: float, strictly: bool
) -> np.ndarray:
    """How many of the tests at ``base + k T``, from the ``k0``-th, fall at or
    before (or ``strictly`` before) each ``x``, against their times as
    scheduled."""
    n = np.floor((x - base) / T)
    time = base + n * T
    n = np.where(time >= x if strictly else time > x, n - 1.0, n)
    later = base + (n + 1.0) * T
    n = np.where(later < x if strictly else later <= x, n + 1.0, n)
    return np.maximum(n - k0 + 1.0, 0.0).astype(np.int64)


class TestedCurve:
    """A tested unit's point availability and expected events from 0 (see
    ``_point_availability``). Its tests are at ``base + n T`` for ``n >=
    k0``, as the simulation schedules them (``k0`` 0 or 1), the ``k``-th at
    ``n = k + k0 - 1``, which finds every failure if ``n`` is a multiple
    of the full tests' ``per``. Before the first test (at ``first``) the
    unit is as ``head`` (its probabilities at given times, as ``_values_at``
    gives them), ``head_failures`` (its failures from 0), ``head_rate``
    (how fast it fails; an exponential life's is not asked) and
    ``head_returning`` (how fast it goes back into service) say; in the
    interval after the ``k``-th, as its ``k``-th row says (see ``_Rows``),
    the rows from ``settle`` on repeating the long run's, by the test's
    place in the period. ``first_restart`` puts the unit in a repair
    at 0 back into service (on the frame from the test before 0: its lag
    ``k`` is the ``k``-th interval). ``stationary``: from its long-run state,
    its ``head`` is the rest of an interval that started at the test before
    0, which may be under way then. ``own`` is the unit in service at 0, or
    back first after it, if its age is known at any time (``_OfAge``), and
    ``own_edges`` are the times at which it may start to fail, or has
    (``_comes_to``), within the first interval or later."""

    def __init__(
        self,
        unit: "TestedUnit",
        rows: _Rows,
        base: float,
        k0: int,
        head: Callable,
        head_failures: Callable,
        settled: bool,
        first_restart: Optional[_Restart] = None,
        stationary: bool = False,
        *,
        back: Optional[float] = None,
        head_rate: Callable,
        head_returning: Callable,
        head_dead: float = 0.0,
        own: Optional[Union[_OfAge, _OfTests]] = None,
        own_edges=(),
    ):
        setup = unit.setup
        self.setup = setup
        #: The same curve, to a time, on a grid of a quarter of the step (see
        #: ``_near_a_guarantee``); None, where it is not worked out.
        self.closer: Optional[Callable[[float], "TestedCurve"]] = None
        self.interval = T = setup.interval
        self.base, self.k0 = float(base), int(k0)
        self.first = self.base + self.k0 * T
        self.k1, self.per = self.k0 % unit.per, unit.per
        self.head, self.head_failures = head, head_failures
        self.head_rate, self.head_returning = head_rate, head_returning
        self.first_restart = first_restart
        #: When the unit in a repair at 0 is back, if that is known.
        self.back = back
        self.stationary = stationary
        #: The chance that the unit in at 0, new, is dead on arrival.
        self.head_dead = head_dead
        self.own = own
        self.own_edges = np.asarray(own_edges, dtype=float)
        self.later = unit.put_in_later
        self.timed = setup.timed
        #: Row 0 stands for the head (unused); rows 1 to ``computed``, then
        #: the long run's by position, if it gets there.
        self.computed = len(rows.tested)
        empty = _Rows(
            np.zeros(1),
            np.zeros((1, setup.restart.lags)),
            np.zeros((1, setup.steps + 1)),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
        )
        then = [unit.long_run.rows] if settled else []
        self.rows = _stacked(empty, rows, *then)
        self.settled = settled
        if settled:
            self.settle = self.first + self.computed * T
            self.period: Optional[float] = self.per * T
        else:
            self.settle = np.inf
            self.period = None
        self.head_total = float(
            np.ravel(head_failures(np.array([self.first])))[0]
        )

    def _index(self, k: np.ndarray) -> np.ndarray:
        """The row of the ``k``-th interval (``k >= 1``)."""
        k = np.asarray(k, dtype=np.int64)
        if not self.settled:
            return np.minimum(k, max(self.computed, 1))
        position = (self.k1 + k - 1) % self.per
        return np.where(k <= self.computed, k, self.computed + 1 + position)

    def _test_time(self, k) -> np.ndarray:
        """When the ``k``-th test is."""
        k = np.asarray(k)
        return self.base + (k + self.k0 - 1) * self.interval

    def _count(self, x: np.ndarray, strictly: bool) -> np.ndarray:
        """How many tests fall at or before (or strictly before) each
        ``x``, against their times as scheduled."""
        return _tests_by(x, self.base, self.k0, self.interval, strictly)

    def _place(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """For times from the first test on: the interval each falls in,
        from 1, and the time since its test: before, at or after when a test
        and a repair can first be over, as ``x`` is."""
        k = np.maximum(self._count(x, False), 1)
        tests = self._test_time(k)
        s = np.asarray(x - tests, dtype=float)
        for at in self.setup.leasts:
            s = _beside(s, at, x, tests + at)
        for _, _, at in self.setup.restart.atoms:
            s = _beside(s, at, x, self._put_in(k, at))
        if self.later is not None:
            for at in self.later.within:
                s = _beside(s, at, x, tests + at)
        if self.back is not None:
            lag, at = self._first_atom
            s = np.where(k == lag, _beside(s, at, x, self.back), s)
        return k, np.clip(s, 0.0, self.interval)

    def _known(
        self, x: np.ndarray, k: np.ndarray, s: np.ndarray, rate: bool = False
    ):
        """What is known, at times ``x``, ``s`` into the ``k``-th intervals,
        of the unit in service at 0, or back first after it, and of those put
        in later (``_PutInLater``), as ``_failed_at`` takes it: if any is near
        where its life may start to fail, or has."""
        own, later = self.own, self.later
        parts = []
        if own is not None and np.isin(k, own.near).any():
            near, test = np.isin(k, own.near), self._test_time(k)

            def by(x, s, rate: bool = False) -> np.ndarray:
                out = np.zeros(len(x))
                out[near] = own.by(k[near], x[near], s[near], rate)
                return out

            def by_point(j) -> np.ndarray:
                since = j * self.setup.h
                return by(test + since, since)

            parts.append((by_point, by(x, s, rate)))
        if later is not None and (self.stationary or k.max() > later.near[0]):
            parts.append(later.known(lambda n: self._found(k - n), s, rate))
        return _added(parts)

    def _found(self, k: np.ndarray) -> np.ndarray:
        """The chance that the ``k``-th test finds a failure: none before
        the first does, but in the long run."""
        if self.stationary:
            k = (k - 1) % self.per + 1
        found = self.rows.found[self._index(np.maximum(k, 1))]
        return np.where(k >= 1, found, 0.0)

    def _tests_before(self, x: np.ndarray) -> np.ndarray:
        """How many tests fall strictly before each ``x``."""
        return self._count(x, True)

    def _whole(self, values: np.ndarray, count: np.ndarray) -> np.ndarray:
        """The sum of ``values`` (one per row of ``rows``) over the
        intervals 1 to ``count``."""
        count = np.asarray(count, dtype=np.int64)
        n = self.computed
        running = np.concatenate([[0.0], np.cumsum(values[1 : n + 1])])
        inside = running[np.clip(count, 0, n)]
        if not self.settled:
            return inside
        later = np.maximum(count - n, 0)
        lr = values[n + 1 :]  # noqa: E203
        # The long run's rows by position, from the interval after the
        # last computed one.
        start = (self.k1 + n) % self.per
        order = lr[(start + np.arange(self.per)) % self.per]
        cycle = np.concatenate([[0.0], np.cumsum(order)])
        whole, rest = np.divmod(later, self.per)
        return inside + whole * cycle[-1] + cycle[rest]

    def _profile(self, x: np.ndarray) -> np.ndarray:
        """Its probabilities at each time ``x``, a row each, of being up,
        of being down unplanned and of being off line for a test of a
        working unit (see ``_values_at``)."""
        closer = _near_a_guarantee.instead(self, x)
        if closer is not None:
            return closer._profile(x)
        x = np.asarray(x, dtype=float)
        flat = x.ravel()
        out = np.empty((3, len(flat)))
        head = flat < self.first
        if head.any():
            out[:, head] = self.head(flat[head])
        if (~head).any():
            k, s = self._place(flat[~head])
            out[:, ~head] = _values_at(
                self.setup,
                self.rows,
                self._index(k),
                s,
                self.first_restart,
                k,
                self._known(flat[~head], k, s),
            )
        return np.clip(out, 0.0, 1.0).reshape((3,) + x.shape)

    def at(self, x: np.ndarray) -> np.ndarray:
        return self._profile(x)[0]

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down at each time ``x``."""
        return np.minimum(self._profile(x)[1:].sum(axis=0), 1.0)

    def failed_at(self, x: np.ndarray) -> np.ndarray:
        """Its probability of being down unplanned at each time ``x``:
        failed (unseen, in a test that found it, or in its repair), down
        but not off line for a test of a working unit (planned)."""
        return self._profile(x)[1]

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """The unit's failures per unit of time at each time ``x``: an
        exponential life's at its rate while the unit is up, and any other
        life's as ``TestedLongRun.intensity`` gives them."""
        x = np.asarray(x, dtype=float)
        if self.setup.rate is not None:
            return self.setup.rate * self.at(x)
        closer = _near_a_guarantee.instead(self, x)
        if closer is not None:
            return closer.intensity(x)
        flat = x.ravel()
        out = np.empty(flat.shape)
        head = flat < self.first
        if head.any():
            out[head] = self.head_rate(flat[head])
        if (~head).any():
            k, s = self._place(flat[~head])
            index, restart = self._index(k), self.first_restart
            entered, _ = _entered(self.setup, self.rows, index, s, restart, k)
            known = self._known(flat[~head], k, s, rate=True)
            out[~head] = _failing(
                self.setup, self.rows, index, s, entered, known
            )
        return np.maximum(out, 0.0).reshape(x.shape)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Its rate of change at each time ``x`` (see
        ``_rates.derivative``): how fast units go back into service, at
        the density of their test's or repair's own time, less how fast
        they fail (``intensity``). Both are known at any time, where its
        differences over a step of the grid miss how they change in it."""
        x = np.asarray(x, dtype=float)
        returning = np.empty(x.shape)
        head = x < self.first
        returning[head] = self.head_returning(x[head])
        if (~head).any():
            k, s = self._place(x[~head])
            entered, _ = _entered(
                self.setup,
                self.rows,
                self._index(k),
                s,
                self.first_restart,
                k,
            )
            returning[~head] = _returning(entered, s)
        return returning - self.intensity(x)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The unit's expected events before each time ``x`` (see
        ``GridCurve.events``): its failures; the tests that take it off
        line, working (planned outages), with a time model; the failures
        the tests find (each repaired, a corrective action); and the tests
        done (none falls in a repair)."""
        x = np.asarray(x, dtype=float)
        flat = x.ravel()
        failures = np.asarray(
            self.head_failures(np.minimum(flat, self.first)), dtype=float
        ).copy()
        later = flat >= self.first
        if later.any():
            k, s = self._place(flat[later])
            rows = self.rows
            index = self._index(k)
            entered, _ = _entered(
                self.setup, rows, index, s, self.first_restart, k
            )
            known = self._known(flat[later], k, s)
            within = _failed_at(
                self.setup, rows, index, s, entered, known=known
            )
            ends = rows.failures[:, -1] + _dead_in(self.setup, rows)
            failures[later] = (
                self.head_total
                + self._whole(ends, k - 1)
                + within
                + self._dead_within(k, s, index)
            )
        tests = self._tests_before(flat)
        planned = self._whole(self.rows.tested, tests) if self.timed else None
        shape = x.shape
        return _events(
            np.maximum(failures, 0.0).reshape(shape),
            None if planned is None else planned.reshape(shape),
            corrective=self._whole(self.rows.found, tests).reshape(shape),
            inspections=self._whole(self.rows.inspected, tests).reshape(shape),
        )

    def _put_in(self, k, at: float) -> np.ndarray:
        """When a unit is put in in the ``k``-th interval, ``at`` into it,
        one of the exact times of ``_Restart.atoms``."""
        # (As ``_breaks`` says when it is.)
        return self._test_time(k) + at

    @property
    def _first_atom(self) -> Tuple[int, float]:
        """The interval in which the unit in a repair at 0 is back, if when
        is known (``back``), and how far into it."""
        assert self.first_restart is not None
        assert self.first_restart.atom is not None
        return self.first_restart.atom

    def _dead_within(self, k, s, index) -> np.ndarray:
        """The units dead on arrival put in before each time, ``s`` into the
        ``k``-th interval (as ``_place`` gives them), since its test (and the
        first unit back from a repair, if it was in an interval before)."""
        setup, out = self.setup, np.zeros(len(s))
        if not setup.dead:
            return out
        first, own = self.first_restart, setup.restart
        if first is not None:
            out += first.pending(1) - first.pending(k)
            for lag in range(first.lags):
                out += (k == lag) * first.entry(lag).before(s)
        coef = self.rows.coef[index].T
        for lag in range(own.lags):
            out += coef[lag] * own.entry(lag).before(s)
        return setup.dead * out

    def under_way(self, at: float) -> List[Tuple[Any, float, bool]]:
        """With tests and repairs of fixed lengths, what is under way at
        ``at`` (after 0) that keeps the unit down past it: for each test
        before ``at`` whose unit is not back by then, ``(left, chance,
        planned)``, the time from ``at`` until a unit is back in service,
        the chance of it, and whether it is a working unit off line for
        its test (``planned``; a test over at ``at`` too, ``left`` 0) or
        a failure the test found, in the test and then its repair; and
        the repair the unit started in, if it is not over by ``at``. Each
        test's chances are its row's (``tested`` and ``found``).

        With a test or a repair of varying length, ``left`` is what is
        left of it (a ``_Spread``), the chance that much less, by the
        chance that it is not over by ``at``."""
        setup = self.setup
        if setup.test.fixed is None or setup.fix.fixed is None:
            return self._spread_under_way(at)
        D = self.setup.test.fixed or 0.0
        R = self.setup.fix.fixed or 0.0
        out: List[Tuple[Any, float, bool]] = []
        if self.back is not None and self.back > at:
            out.append((self.back - at, 1.0, False))
        count = int(self._tests_before(np.array([float(at)]))[0])
        if count < 1:
            return out
        k = np.arange(1, count + 1)
        times = self._test_time(k)
        index = self._index(k)
        for when, row in zip(times, index):
            if self.timed and when + D >= at:
                out.append((when + D - at, float(self.rows.tested[row]), True))
            if when + D + R > at:
                out.append(
                    (when + D + R - at, float(self.rows.found[row]), False)
                )
        return [part for part in out if part[1] > 0.0]

    def _spread_under_way(self, at: float) -> List[Tuple[object, float, bool]]:
        """``under_way`` with a test or a repair of varying length."""
        setup = self.setup
        T = self.interval
        out: List[Tuple[object, float, bool]] = []
        first = self.first_restart
        if first is not None:
            if self.back is None:
                # On the frame from the test before 0.
                frame = T - self.first
                spread = _Spread.of(first.duration)
                chance, left = spread.past(at + frame - first.shift)
                out.append((left, chance, False))
            elif self.back > at:
                out.append((self.back - at, 1.0, False))
        count = int(self._tests_before(np.array([float(at)]))[0])
        test = _Spread.of(setup.test)
        total = _Spread.total(setup.test, setup.fix)
        k = np.arange(1, count + 1)
        for when, row in zip(self._test_time(k), self._index(k)):
            elapsed = at - float(when)
            if elapsed > total.tail():
                continue
            if self.timed:
                chance, left = test.past(elapsed)
                tested = float(self.rows.tested[row]) * chance
                out.append((left, tested, True))
            chance, left = total.past(elapsed)
            out.append((left, float(self.rows.found[row]) * chance, False))
        return [part for part in out if part[1] > 0.0]

    def atoms(self, stop: float) -> Atoms:
        """The tests before ``stop`` that take the unit off line (with a
        time model): each a planned outage of the unit working at it; and the
        units dead on arrival put in at an exact time before it: a new one
        at 0, and those that are back at one after a test."""
        count = int(self._tests_before(np.array([float(stop)]))[0])
        k = np.arange(1, count + 1)
        parts = []
        if self.timed and count:
            planned = self.rows.tested[self._index(k)]
            drop = planned * (1.0 - self.setup.over_at_once)
            parts.append(
                (self._test_time(k), {"planned": planned, "drop": drop})
            )
        if self.head_dead and stop > 0.0:
            dead = np.array([self.head_dead])
            parts.append((np.zeros(1), {"failure": dead, "drop": dead}))
        parts += [
            (times, {"arriving": chance})
            for times, chance in self._dead_at(k, stop)
        ]
        if not parts:
            return Atoms.none()
        times = np.unique(np.concatenate([at for at, _ in parts]))
        out = {name: np.zeros(len(times)) for name in Atoms._fields[1:]}
        for at, events in parts:
            for name, chance in events.items():
                out[name][np.searchsorted(times, at)] += chance
        return Atoms(times, **out)

    def _dead_at(self, k: np.ndarray, stop: float) -> list:
        """The exact times before ``stop`` at which units are put in, after
        the ``k``-th tests, and the chance at each that one is dead on
        arrival."""
        dead = self.setup.dead
        out: list = []
        if not dead:
            return out
        if self.stationary:
            # Back from the interval that started before 0.
            k = np.append(0, k)
        # (Row 0 of the long run's: the test before 0 is a full one.)
        row = np.where(k > 0, self._index(k), self.computed + 1)
        for share, lag, at in self.setup.restart.atoms:
            chance = share * self.rows.coef[row, lag]
            out.append((self._put_in(k, at), dead * chance))
        if self.back is not None:
            out.append((np.array([self.back]), np.array([dead])))
        # (In its long-run state, what falls at 0 has happened.)
        since = np.greater if self.stationary else np.greater_equal
        inside = [since(times, 0.0) & (times < stop) for times, _ in out]
        return [(t[on], p[on]) for (t, p), on in zip(out, inside)]

    def _offsets(self, within: np.ndarray, start: float, stop: float):
        """The times in ``[start, stop]`` that are one of ``within`` after a
        test: the first or a later one, or (``stationary``) that before 0,
        the 0-th."""
        earliest = 0 if self.stationary else 1
        if stop < self._test_time(earliest):
            return np.empty(0)
        lo = max(int(self._count(np.array([start]), False)[0]), earliest)
        hi = int(self._count(np.array([stop]), False)[0])
        if hi < lo:
            return np.empty(0)
        tests = self._test_time(np.arange(lo, hi + 1))
        times = (tests[:, None] + within[None, :]).ravel()
        return times[(times >= start) & (times <= stop)]

    def _head_breaks(
        self, start: float, stop: float, near: bool = True
    ) -> np.ndarray:
        parts = [np.array([0.0, self.first]), self.own_edges]
        if self.back is not None:
            parts.append(np.array([self.back]))
        if near:
            # Closing in on 0, where a new unit's life may not be smooth.
            parts.append(self.first * 2.0 ** -np.arange(40.0, 0.0, -1.0))
        if self.first_restart is not None:
            frame = self.interval - self.first
            parts += [
                bend - frame
                for bend in _bends(self.setup, self.first_restart, near)[1:]
            ]
        times = np.concatenate(parts)
        return times[(times >= start) & (times <= stop) & (times >= 0.0)]

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` between which the curve is
        smooth: the tests, the grid's points after each, and where the
        test's and the restarts' CDFs bend."""
        head = np.linspace(0.0, self.first, 65)
        head = head[(head >= start) & (head <= stop)]
        return np.unique(
            np.concatenate(
                [
                    head,
                    self._head_breaks(start, stop),
                    self._offsets(_within(self.setup), start, stop),
                ]
            )
        )

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """The times in ``[start, stop]`` at which the curve bends other
        than at its grid's points (see ``curve_breaks``): the tests, and
        where the test's and the restarts' CDFs bend after each."""
        return self._breaks(start, stop)

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """Those of its breaks that do not only close in on another (see
        ``curve_jumps``): a value at a test is the one at its start, and not
        a rounding after it."""
        return self._breaks(start, stop, near=False)

    def _breaks(
        self, start: float, stop: float, near: bool = True
    ) -> np.ndarray:
        parts: List[np.ndarray] = [np.zeros(1)]
        parts += _bends(self.setup, near=near)
        within = np.unique(np.concatenate(parts))
        within = within[(within >= 0.0) & (within < self.interval)]
        return np.unique(
            np.concatenate(
                [
                    self._head_breaks(start, stop, near),
                    self._offsets(within, start, stop),
                ]
            )
        )

    def grids(self) -> list:
        """Its grid, in every interval (see ``curve_grids``)."""
        return [(self.setup.h, np.inf)]


def _padded(values: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros((length,) + values.shape[1:])
    n = min(length, len(values))
    out[:n] = values[:n]
    return out


def _with_dead(setup: _Setup, fail: np.ndarray, restart: _Restart):
    """The failures in each interval of a cycle, ``fail``, with those of the
    units that ``restart`` puts in dead on arrival."""
    if not setup.dead:
        return fail
    each = restart.masses.sum(axis=1)
    size = max(len(fail), len(each))
    return _padded(fail, size) + setup.dead * _padded(each, size)


def _never_rows(setup: _Setup, per: int) -> _Rows:
    """The long run's rows of a unit some of whose units never fail, or whose
    mean life is infinite: it is one of those, or one whose life is, on
    average, without end beside a test's interval, working at every test."""
    one, none = np.ones(per), np.zeros(per)
    coef = np.zeros((per, setup.restart.lags))
    failures = np.zeros((per, setup.steps + 1))
    return _Rows(one, coef, failures, none, one, none)


class TestedUnit:
    """A unit with hidden failures, tested every ``interval`` (see the
    module docstring), each test finding a failure with probability
    ``coverage``, but every ``per``-th, which finds every one: its long run
    (``long_run``) and its values over time (``curve``). ``rate`` is its
    failure rate, for an exponential life (its chain needs no ages), or
    None; ``first`` when a new one is first tested, if earlier than an
    interval on."""

    def __init__(
        self,
        life,
        repair,
        test,
        interval: float,
        coverage: float = 1.0,
        per: int = 1,
        node=None,
        rate: Optional[float] = None,
        first: Optional[float] = None,
        finer: int = 1,
    ):
        self.life = life
        given = life, repair, test, interval
        self.setup = _Setup(*given, node, rate, first, finer)
        self._given = *given, coverage, per, node, rate, first
        self.coverage = float(coverage)
        self.per = max(1, int(per)) if self.coverage < 1.0 else 1
        self.rate = rate
        self._long_run: Optional[TestedLongRun] = None
        self._cycle: Optional[_Cycle] = None

    def renewals(
        self, first: float, position: int = 0, instead=_UNSUPPORTED
    ) -> Tuple[Callable[[int], np.ndarray], np.ndarray]:
        """Its replacements as the spares count them, one at each test that
        finds a failure, whatever the test and the repair then take (see
        ``_spares.Tested``): the chances that the unit new at 0, first
        tested at ``first``, is found failed at each of the first ``n``
        tests (``found(n)``), and that a unit put back into service after a
        test that finds a failure is found failed ``1, 2, ...`` tests after
        it (``cycle``). With tests that can miss a failure, ``cycle`` has a
        row for each place in the full tests' period of the test that
        found the failure, and ``position`` is the first test's place.
        ``instead`` ends a refusal.

        Where some units never fail, the chances of the tests that find one
        failed add up to that much less than 1.

        Raises
        ------
        NotImplementedError
            If a unit can last more than ``MAX_RENEWAL_TESTS`` tests.
        """
        # The failures in each interval: the first unit's, from its first
        # test (those before it found or missed there), and a cycle's from
        # the test that finds a failure.
        too_long = partial(
            _too_long,
            self.setup.node,
            "its life lasts so long against its test interval that its "
            f"replacements would be followed over more than "
            f"{MAX_RENEWAL_TESTS} tests",
            instead,
        )
        if self.rate is not None:
            first_fail, fail = self._exponential_renewals(first)
        else:
            # (At once for a unit sure to: twice the tests on, some units
            # put in at the first are still working.)
            far = np.array([2.0 * MAX_RENEWAL_TESTS * self.setup.interval])
            left = self.setup.share * _values(self.setup.life.sf, far)[0]
            if left > 2.0 * NEGLIGIBLE:
                raise too_long()
            fail = self._regular().fail
            start = _walk(self.setup, None, alive=(float(first), 1.0))
            working = float(start.p[1]) if len(start.p) > 1 else 0.0
            failed = 1.0 - working - self.setup.never
            first_fail = np.concatenate([[failed], start.fail[1:]])
        if max(len(fail), len(first_fail)) + self.per > MAX_RENEWAL_TESTS:
            raise too_long()
        first_fail = np.maximum(first_fail, 0.0)
        fail = np.maximum(fail, 0.0)
        fails = 1.0 - self.setup.never
        if self.per == 1:
            first_found, cycle = first_fail, fail / (fail.sum() / fails)
        else:
            per, coverage = self.per, self.coverage
            places = (int(position) + np.arange(len(first_fail))) % per
            first_found = _found(first_fail, places, coverage, per)[0][1:]
            lags = np.arange(1, len(fail) + 1)
            rows = []
            for q in range(per):
                found_q = _found(fail, (q + lags) % per, coverage, per)[0]
                rows.append(found_q[1:] / (found_q.sum() / fails))
            cycle = np.array(rows)

        def found(n: int) -> np.ndarray:
            return _padded(first_found, int(n))

        return found, cycle

    def _exponential_renewals(self, first: float):
        """The failures in each interval for ``renewals``, for an
        exponential life: from the test that finds a failure, the unit is
        put back into service in each interval with the restart's chance,
        and a working one is working at the next test with ``kappa``, the
        chance of lasting an interval less its test."""
        setup = self.setup
        chain = _Chain(setup, 1.0, 1)
        kappa = chain.kappa
        share = setup.restart.masses.sum(axis=1)
        fail = []
        p = 0.0
        for lag in range(chain.lags):
            fail.append(p * (1.0 - kappa) + share[lag] - chain.a[lag])
            p = p * kappa + chain.a[lag]

        def geometric(start: float) -> np.ndarray:
            # The failures between later tests, kappa less each time.
            if start <= NEGLIGIBLE or kappa <= 0.0:
                return np.full(1, start * (1.0 - kappa))
            if kappa >= 1.0:
                return np.zeros(MAX_RENEWAL_TESTS + 1)
            n = int(np.ceil(np.log(NEGLIGIBLE / start) / np.log(kappa))) + 1
            n = min(n, MAX_RENEWAL_TESTS + 1)
            return start * kappa ** np.arange(n) * (1.0 - kappa)

        tail = geometric(p) if p > 0.0 else np.empty(0)
        regular = np.concatenate([fail, tail])
        working = float(
            np.ravel(_values(setup.life.sf, np.array([float(first)])))[0]
        )
        start = np.concatenate([[1.0 - working], geometric(working)])
        return start, regular

    def _regular(self, keep: int = 0, most: float = np.inf) -> _Cycle:
        """The cycle from a test that finds a failure, with its first
        ``keep`` lags' failures; its ``fail`` counts the units dead on
        arrival too. No more of it than its first ``most`` lags is worked
        out: ``fail`` then ends with all that fail later."""
        cycle = self._cycle
        if cycle is None or len(cycle.failures) < keep:
            setup = self.setup
            cycle = _walk(setup, setup.restart, None, keep, self.per, most)
            fail = _with_dead(setup, cycle.fail, setup.restart)
            if len(cycle.p) < most:
                self._cycle = cycle._replace(fail=fail)
                return self._cycle
            later = max(1.0 - setup.never - float(fail.sum()), 0.0)
            cycle = cycle._replace(fail=np.append(fail, later))
        return cycle

    @cached_property
    def put_in_later(self) -> Optional[_PutInLater]:
        """The units its tests put into service, by their age, if that is
        known and there is one at which their life may start to fail."""
        setup = self.setup
        if self.rate is not None or setup.restart.atom is None:
            return None
        return _PutInLater(self) if len(_edges(setup)) else None

    @cached_property
    def _finer(self) -> "TestedUnit":
        """The same unit on a grid of a quarter of the step."""
        return TestedUnit(*self._given, finer=4)

    @cached_property
    def _settled_chain(self) -> Tuple[_Rows, list]:
        """An exponential life's long-run rows, by position, and its chain's
        states at each (``_Chain.long_run``)."""
        return _Chain(self.setup, self.coverage, self.per).long_run()

    @property
    def long_run(self) -> TestedLongRun:
        if self._long_run is None:
            if self.rate is not None:
                rows = self._settled_chain[0]
            elif self.setup.never or math.isinf(model_mean(self.life)):
                rows = _never_rows(self.setup, self.per)
            else:
                rows = _cycle_rows(
                    self.setup, self._regular(), self.coverage, self.per
                )[0]
            self._long_run = TestedLongRun(self.setup, rows, self.per)
        return self._long_run

    def curve(
        self, horizon: float, base: float, k0: int, start=None
    ) -> TestedCurve:
        """Its point availability and events from 0, over ``[0, horizon]``
        (``inf``: until it repeats the long run), tested at ``base + n T``
        for ``n >= k0`` (see ``TestedCurve``); from ``start``: None, new at
        0; ``("alive", age, since)``, up at 0 of age ``age``, known up
        ``since`` before 0 (at its last test, or when put into service);
        ``("down", down_for)``, in a repair under way for ``down_for``;
        ``("back", left)``, down until a new unit is put into service
        ``left`` after 0 (a unit replaced at an upgrade once the test or
        repair it is in is over, see ``TestedCurve.under_way``); or
        ``"stationary"``, in its long-run state.

        Raises
        ------
        NotImplementedError
            If it has not repeated the long run within the intervals the
            grid can keep, when the horizon is longer.
        """
        setup = self.setup
        T = setup.interval
        first = float(base) + int(k0) * T
        k1 = int(k0) % self.per
        if start is not None and start[0] == "stationary":
            # Its last test was T - first before 0.
            phase = T - first
            rows, later = self.long_run.rows, self.put_in_later

            def since_test(x):
                """How long after its last test each time ``x`` is."""
                s = phase + np.asarray(x, dtype=float)
                if later is not None:
                    test = float(base) + (int(k0) - 1) * T
                    for at in later.within:
                        s = _beside(s, at, x, test + at)
                return s

            def of_later(s, rate=False):
                if later is None:
                    return None
                return later.known(
                    lambda n: np.full(len(s), rows.found[-n % self.per]),
                    s,
                    rate,
                )

            def head(x):
                s = since_test(x)
                index = np.zeros(len(s), dtype=int)
                return _values_at(setup, rows, index, s, known=of_later(s))

            def failed(s, by=np.less):
                index = np.zeros(len(s), dtype=int)
                entered, _ = _entered(setup, rows, index, s)
                out = _failed_at(
                    setup, rows, index, s, entered, known=of_later(s)
                )
                for each in entered[1:]:
                    dead = setup.dead * each.weight
                    out = out + dead * each.entry.before(s, by)
                return out

            # What falls at 0 has happened, as the test there has.
            before = float(failed(np.array([phase]), np.less_equal)[0])

            def head_failures(x):
                return np.maximum(failed(since_test(x)) - before, 0.0)

            def head_rate(x):
                s = since_test(x)
                index = np.zeros(len(s), dtype=int)
                entered, _ = _entered(setup, rows, index, s)
                return _failing(
                    setup, rows, index, s, entered, of_later(s, True)
                )

            def head_returning(x):
                s = phase + x
                index = np.zeros(len(s), dtype=int)
                return _returning(_entered(setup, rows, index, s)[0], s)

            empty = _rows_of([], setup.restart.lags)
            return TestedCurve(
                self,
                empty,
                base,
                k0,
                head,
                head_failures,
                settled=True,
                stationary=True,
                head_rate=head_rate,
                head_returning=head_returning,
            )
        cap = max(2, _MAX_VALUES // (setup.steps + 1))
        if np.isfinite(horizon):
            # Up to the one that the curve reads the last time asked for in.
            by_then = _tests_by(np.array([horizon]), base, k0, T, False)
            count = max(int(by_then[0]), 1)
        else:
            count = cap
        needed = count
        count = min(count, cap)
        life = self.life
        first_restart = back_at = None
        alive = None
        if start is None:
            alive = (float(first), 1.0, 0.0, 0.0)
        elif start[0] == "alive":
            age, since = float(start[1]), float(start[2])
            known = 1.0
            if since < age:
                known = float(
                    np.ravel(_values(life.sf, np.array([age - since])))[0]
                )
            alive = (age + float(first), 1.0 / known, age, since)
        elif start[0] == "back":
            frame = T - float(first)
            left = start[1]
            if isinstance(left, _Restart):
                # Already on this frame (see ``_Starts``).
                first_restart = left
            elif isinstance(left, _Spread) and left.fixed is None:
                first_restart = _Restart.after(setup, frame, left)
            else:
                back_at = left.fixed if isinstance(left, _Spread) else left
                assert back_at is not None
                first_restart = _Restart.at(setup, frame + float(back_at))
        else:
            frame = T - float(first)
            repair = setup.fix
            if repair.fixed is not None:
                back_at = max(repair.fixed - float(start[1]), 0.0)
                first_restart = _Restart.at(setup, frame + back_at)
            else:
                first_restart = _Restart.after(
                    setup, frame, _Left(repair.model, float(start[1]))
                )
        head_dead = 0.0
        if alive is not None:
            at_first, weight, age0, since0 = alive
            head_dead = setup.dead if age0 == 0.0 else 0.0
            # Since it was last known up; or since it was put in, new, if
            # it has not been tested yet.
            failed_since: Callable = partial(_cdf_values, life)
            if since0 < age0:
                failed_since = _cdf_from(life, age0 - since0)

            def head(x):
                x = np.asarray(x, dtype=float)
                up = np.clip(weight * _values(life.sf, age0 + x), 0.0, 1.0)
                return up, failed_since(since0 + x), np.zeros(len(x))

            # (Those dead on arrival fail at 0: before any time after it.)
            failed0 = float(np.ravel(_values(life.ff, np.array([age0])))[0])
            failed0 -= head_dead

            def head_failures(x):
                x = np.asarray(x, dtype=float)
                failed = weight * (_values(life.ff, age0 + x) - failed0)
                return np.where(x > 0.0, np.maximum(failed, 0.0), 0.0)

            def head_rate(x):
                return weight * density(life, age0 + x)

            def head_returning(x):
                return np.zeros(len(x))

            # The first test finds every failure since it was last known
            # up: before 0, and before the test.
            working = weight * float(
                np.ravel(_values(life.sf, np.array([at_first])))[0]
            )
            pre = max(1.0 - working, 0.0)
            never = np.full(count + 1, weight * setup.never)
            put_in = [(0.0, 0)]
        else:
            assert first_restart is not None
            frame = T - float(first)
            age0, weight, pre = 0.0, 1.0, 0.0
            put_in = [
                (lag * T + local - frame, lag)
                for lag in range(first_restart.lags)
                for local in first_restart.starts(lag)
            ]
            back = 1.0 - first_restart.pending(np.arange(count + 1))
            never = setup.never * back
        own: Optional[Union[_OfAge, _OfTests]] = None
        positions = (k1 + np.arange(count)) % self.per
        if self.rate is not None:
            chain = _Chain(setup, self.coverage, self.per, first_restart)
            if alive is not None:
                x = chain.state(working, pre)
                head_rows = None
            else:
                x = chain.state(float(chain.a0[0]), float(chain.rf0[0][-1]))
                head_rows = chain.rf0[0]
            rows, settle = chain.rows(
                x, positions, first_lag=1, settled=self._settled_chain[1]
            )
        else:
            # As far as the rows go: no more of a cycle is read.
            n = count + 1
            exactly = alive is not None or back_at is not None
            if exactly:
                ((begin, lag),) = put_in
                if back_at is not None:
                    begin = back_at
            if exactly and setup.test.fixed is not None:
                by_age = own = _OfAge(setup, first, begin, lag, age0, weight)
                works, fail, failures = by_age.passed(n)
                if first_restart is not None and lag < n:
                    failures[lag] = first_restart.failed(lag)
                    fail[lag] = failures[lag, -1]
            elif alive is not None:
                works, fail, failures = _walk(
                    setup, None, (at_first, weight), keep=n, most=n
                )[:3]
            else:
                works, fail, failures = _walk(
                    setup, first_restart, keep=n, most=n
                )[:3]
            if exactly and own is None:
                spread = own = _OfTests(setup, first, begin, lag, age0, weight)
                spread.put_into(works, fail, failures)
            if first_restart is not None:
                fail = _with_dead(setup, fail, first_restart)
            head_rows = failures[0]
            rows, settle = self._walk_rows(
                (works, fail, failures), count, k1, pre, first_restart, never
            )
        if alive is None:
            assert head_rows is not None
            assert first_restart is not None
            failures0 = head_rows[None, :]
            entry = first_restart.entry(0)

            def restarted(s, rate=False):
                """The first unit back in service, working as it was put
                in, and failed since, by ``s`` on its frame (with ``rate``,
                failing then)."""
                index = np.zeros(len(s), dtype=int)
                back = entry.cdf(s)
                failed = _failed_at(
                    setup, failures0, index, s, [_In(1.0, back, entry)], rate
                )
                return (1.0 - setup.dead) * back, failed

            def dead_by(s):
                return setup.dead * entry.before(s)

            before = float(restarted(np.array([frame]))[1][0])

            def head(x):
                back, failed = restarted(frame + np.asarray(x, dtype=float))
                return back - failed, 1.0 - back + failed, np.zeros(len(x))

            def head_failures(x):
                s = frame + np.asarray(x, dtype=float)
                failed = restarted(s)[1] + dead_by(s)
                return np.maximum(failed - before, 0.0)

            def head_rate(x):
                s = frame + x
                failing = restarted(s, rate=True)[1]
                if setup.dead > 0.0:
                    failing = failing + setup.dead * entry.rate(s)
                return failing

            def head_returning(x):
                return entry.rate(frame + x)

        if settle is not None:
            rows = _Rows(*(part[:settle] for part in rows))
        elif needed > count or not np.isfinite(horizon):
            raise _too_long(
                setup.node,
                "its values over time have not settled into their long run "
                f"within {count} test intervals, as far as the grid can "
                "follow them",
            )
        return TestedCurve(
            self,
            rows,
            base,
            k0,
            head,
            head_failures,
            settle is not None,
            first_restart,
            back=back_at,
            head_rate=head_rate,
            head_returning=head_returning,
            head_dead=head_dead,
            own=own,
            own_edges=np.concatenate(
                [
                    _comes_to(setup, first, begin, lag, age0)[0]
                    for begin, lag in put_in
                ]
            ),
        )

    def _walk_rows(
        self,
        first_unit: Tuple[np.ndarray, np.ndarray, np.ndarray],
        count: int,
        k1: int,
        pre: float,
        first_restart: Optional[_Restart],
        never: np.ndarray,
    ) -> Tuple[_Rows, Optional[int]]:
        """The rows of the intervals after the first ``count`` tests, from
        the first unit's cycle (on the frame from the test before 0: its
        ``p``, ``fail`` and ``failures``, see ``_Cycle``) and the cycles the
        tests that find failures start: those tests are a
        renewal process on the tests (see the module docstring); and the
        index of the row from which they are the long run's, if they get
        there. ``never`` is the chance at each test that the first unit is in
        service and one that never fails.

        They have not got there while the first unit may still be working, or
        in its repair: then no more of a later unit's cycle is needed than of
        the first's, nor the long run."""
        setup, per, coverage = self.setup, self.per, self.coverage
        restart = setup.restart
        first_works, first_fail, first_failures = first_unit
        left_on = float(_padded(first_works, count + 1)[-1])
        if first_restart is not None:
            left_on += float(first_restart.pending(count))
        going = left_on > _GONE
        cycle = self._regular(count, count + 1 if going else np.inf)
        n = count + 1
        fail0 = _padded(first_fail, n)
        fail0[0] += pre
        # The test that ends the first unit's l-th interval is the
        # (l + 1)-th, at (k1 + l) in the period.
        first_found, first_missed, _ = _found(
            fail0, (k1 + np.arange(n)) % per, coverage, per
        )
        found_by, missed, _ = _detections(cycle, coverage, per, n, setup.never)
        position = (k1 + np.arange(n) - 1) % per  # of the m-th test
        r = np.zeros(n)
        for m in range(1, n):
            j = np.arange(1, m)
            r[m] = first_found[m] + float(
                r[1:m] @ found_by[position[1:m], m - j]
            )
        pend = restart.pending(np.arange(n)).astype(float)
        p = _padded(cycle.p, n) + setup.never * (1.0 - pend)
        p[0] = 0.0
        tested = _padded(first_works, n) + never + _lagged(r, p, count)
        failures = _padded(first_failures, n) + _lagged(
            r, cycle.failures, count
        )
        waiting = _padded(first_missed, n)
        for q in range(per):
            rq = np.where(position == q, r, 0.0)
            waiting = waiting + _lagged(rq, missed[q], count)
        pend[0] = 0.0
        inspected = 1.0 - _lagged(r, pend, count)
        if first_restart is not None:
            inspected = inspected - first_restart.pending(np.arange(n))
        coef = np.zeros((n, restart.lags))
        for back in range(min(restart.lags, n - 1)):
            coef[back + 1 :, back] = r[1 : n - back]  # noqa: E203
        rows = _Rows(
            tested[1:],
            coef[1:],
            failures[1:],
            waiting[1:],
            inspected[1:],
            r[1:],
        )
        if going:
            return rows, None
        # How far each row can be from the long run's: what is left of the
        # first unit's cycle, the tests that found failures as far from
        # their long-run chance, each times what is left of its cycle that
        # many tests on, and the long run's tests before 0, which the start
        # leaves out.
        settled = self.long_run.rows.found
        whole = len(cycle.p) + per + 1
        pend_all = restart.pending(np.arange(whole)).astype(float)
        p_all = _padded(cycle.p, whole)
        _, missed_all, _ = _detections(cycle, coverage, per, whole)
        left = pend_all + p_all + missed_all.max(axis=0)
        tail = np.concatenate([np.cumsum(left[::-1])[::-1], [0.0]])
        first_left = _padded(first_works, n) + _padded(first_missed, n)
        if first_restart is not None:
            first_left = first_left + first_restart.pending(np.arange(n))
        gap = np.abs(r - settled[position])
        gap[0] = 0.0
        bound = (
            first_left
            + _lagged(gap, left, count)
            + settled.max() * tail[np.minimum(np.arange(n), whole)]
        )
        # From the first row whose bound, and the next ``per`` rows',
        # is within ``SETTLED`` (once the first unit's repair is over, and
        # all but none of it is left).
        after = 0 if first_restart is None else first_restart.lags
        near = (bound <= SETTLED) & (first_left <= _GONE)
        run = np.convolve(near[1:], np.ones(per), "valid")
        ready = np.flatnonzero(run >= per)
        ready = ready[ready >= after]
        return rows, int(ready[0]) if ready.size else None


def kept_starts(unit: TestedUnit, plain: TestedCurve, at: float, stop: float):
    """The units of a tested component put into service from ``at`` on
    (an upgrade that keeps the unit in service, whose units put in from
    then have another life, see ``_curves._kept_timed_curve``), each the
    first of its line put in from ``at``: ``(pre, found, A)``, on the
    frame from the test before 0 of ``plain`` (the component's own curve,
    ``unit``'s, to ``stop``), ``A`` being ``at`` on it.

    - ``pre``, ``(weight, left)``: what the tests before ``at`` that found
      a failure (and the repair the unit started in) put in from ``at``,
      ``left`` after ``A``: each test's chance (its row's ``found``) by the
      chance that its test and repair are not over by then;
    - ``found[n]``, for the tests from ``at`` on: the chance that the
      ``n``-th finds the failure of a unit put in before ``at`` (whose
      repair then puts in the next from ``at``). The tests that find
      failures are ``r_n`` (``plain``'s), of units put in before ``at``
      or from it; those from it are the first cycles of ``pre``'s units
      (``_walk``) and the cycles from the tests from ``at`` that found
      failures, ``sum_{m} r_m q(n - m)``, so ``found[n] = r_n - f_n -
      sum_{J <= m < n} r_m q(n - m)``, ``f`` ``pre``'s."""
    setup = unit.setup
    T = setup.interval
    A = at + T - plain.first
    total = _Spread.total(setup.test, setup.fix)
    pre: List[Tuple[float, _Spread]] = []
    first = plain.first_restart
    if first is not None:
        if first.atom:
            lag, offset = first.atom
            back = lag * T + offset
            if back >= A:
                rest = back - A
                pre.append((1.0, _Spread(_at_most(rest), rest, rest)))
        else:
            pre.append(_Spread.of(first.duration).past(A - first.shift))
    before = int(plain._tests_before(np.array([float(at)]))[0])
    N = max(int(plain._count(np.array([float(stop)]), False)[0]), before)
    k = np.arange(1, N + 1)
    r = np.concatenate([[0.0], plain.rows.found[plain._index(k)]])
    for m in range(1, before + 1):
        elapsed = at - float(plain._test_time(m))
        if elapsed <= total.tail():
            chance, after = total.past(elapsed)
            pre.append((float(r[m]) * chance, after))
    pre = [(w, after) for w, after in pre if w > 0.0]
    found = np.zeros(N + 1)
    if N <= before:
        return pre, found, A
    per, coverage = unit.per, unit.coverage
    reached = np.zeros(N + 1)
    if pre:
        starts = starts_on(setup, pre, found, A)
        fail = _padded(_walk(setup, starts).fail, N + 1) * starts.weight
        positions = (plain.k1 + np.arange(N + 1)) % per
        reached += _found(fail, positions, coverage, per)[0][: N + 1]
    found_by = _detections(unit._regular(), coverage, per, N + 1)[0]
    position = (plain.k1 + np.arange(N + 1) - 1) % per
    for m in range(before + 1, N):
        reached[m + 1 :] += r[m] * found_by[position[m], 1 : N + 1 - m]  # noqa
    found[before + 1 :] = np.maximum(  # noqa: E203
        r[before + 1 :] - reached[before + 1 :], 0.0  # noqa: E203
    )
    return pre, found, A


def starts_on(setup: _Setup, pre, found: np.ndarray, A: float) -> _Starts:
    """``kept_starts``' units, on ``setup`` (a tested unit's of either
    life, on the same tests), as a ``_Starts`` on the frame from the test
    before 0."""
    parts = []
    for weight, left in pre:
        if left.fixed is not None:
            restart = _Restart.at(setup, A + left.fixed)
        else:
            restart = _Restart.after(setup, A, left)
        parts.append((weight, restart, 0))
    for n in np.flatnonzero(found > 0.0):
        parts.append((float(found[n]), setup.restart, int(n)))
    return _Starts(setup, parts)
