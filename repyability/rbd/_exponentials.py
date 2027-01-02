"""A time (a life, or a repair) as a sum of exponentials.

A Markov chain's states hold no clock, so a time that is not exponential is
made of times that are:

    ``R(x) = sum_j share_j exp(-rate_j x)``

is its survival function, a mixture of exponential times. In a chain it is
in one of its terms, begun in each with its share, and ends at that term's
rate. The rates and shares are complex numbers, in conjugate pairs, and a
share may be negative or above 1: a term is no chance of its own, and only
what is summed over a time's terms is. That is what makes them few. A
Weibull life takes some five to ten where a true mixture (of Erlangs, on a
grid of ages) takes hundreds, and one whose spread is a tenth of its mean
some twenty.

They are found in three steps (``exponentials``).

- **Its ages, in pieces.** What has begun passes the ages one after
  another, and at each ends with the chance that the model gives. On each
  piece of ages what is there is a polynomial (a discontinuous Galerkin
  method with Radau's points), which makes a matrix ``S`` of passing on,
  a vector of beginning and one of ending: ``start exp(S x) ends`` is the
  density of the time's end. The pieces are halved until the model's
  distribution function is a polynomial on each, to within the tolerance;
  one starts where the model says that function may jump or bend, and the
  ages before it are at least so many pieces: a fixed time is that many. As
  what begins at 0 passes them all, no piece is longer than one after it: a
  sharp end must arrive sharp. But it may rise within a piece that is a small
  share of its age (``_SHARP``; a larger one for a repair, ``_BLUNT``), as a
  fixed time does: what matters is what else happens in it, and the others'
  lives are spread over far longer. The model's distribution function is all
  that is asked of it, never its density.
- **The few directions that matter.** Of the matrix's space, the directions
  are kept that what has begun comes to and that its end, or what is left
  of it, depends on (balanced truncation; B. C. Moore, *Principal component
  analysis in linear systems*, IEEE Transactions on Automatic Control
  26(1), 1981, 17-32). As transforms, at every frequency, the ends and what
  is left (as a share of the mean) are then within the tolerance of the
  whole's: by twice the sum of the singular values left out (K. Glover, *All
  optimal Hankel-norm approximations of linear multivariable systems*,
  International Journal of Control 39(6), 1984, 1115-1193). They come of the
  roots of two integrals over all time, each found as a root and never squared
  (``_root``), so that the lesser directions are the time's own too, and move
  as little as it does where a slope moves it.
- **Their eigenvalues** are the rates, and what begins and what is left
  along each make its share. Those of a time that passes through alike
  stages, as a Gamma time does, would all but coincide, and shares without
  bound would cancel. So what ends begins again with a chance of a small
  share of the tolerance (in a time as much shorter that the mean is the
  same), which sets them apart. Their mean is then made the time's own, to the
  last digits: in the long run it is the mean that counts for most.

What a chain works out are integrals of these against what else happens,
which come out far closer than the tolerance: a polynomial of degree ``p``
on each piece gives them to the order ``2 p + 1`` in its length. So a fixed
time, whose end no exponentials follow, needs few pieces: with one, a chance
of two failures within a repair is right from several repairs on, and with
three to 1e-4 of itself at any time.

Where only the ages up to a ``last`` matter, the tolerance is a share of what
ends by then, however little that is, and the terms are found from it
straight (``_up_to``): what they say of later ages is nobody's concern, so
four to six of them mostly do. Where they cannot follow it (up to a jump, or
an end that comes of a sudden), they are those of a time that is the model's
own up to that age and passes on slower and slower after, to end soon past
it, or never (``_slowed``).
"""

import functools
import math
import weakref
from functools import partial
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Tuple,
    cast,
)

import numpy as np

from repyability.rbd._common import _cdf_values, _constant_rate, _sf_values
from repyability.rbd._mean_lifetime import model_breaks
from repyability.rbd._measures import density_from
from repyability.rbd._model_utils import (
    before_nudge,
    dead_apart,
    from_age,
    hazard_ratio,
    is_exponential,
    never_fails,
)
from repyability.rbd._phase_type import Phases, Unaffordable, exact
from repyability.rbd._point_availability import knots
from repyability.utils.vectors import to_factorise

#: The points of Gauss's rule that integrals over a piece are taken at.
_GAUSS = 16
#: The most points the ages are written on: beyond, no fit is tried.
MAX_POINTS = 1500
#: How many pieces of the ages before it, for each part, a rise is within at
#: least: a sharp one, and another.
_SHARP, _BLUNT = 16, 4
#: How close the pieces are to a time that exponentials are made of, as a share
#: of the tolerance: what they are off by has directions of its own, and with
#: this few of those are among the ones that matter. (Closer still, and a bend
#: in the time, which the pieces round off, takes more.)
_CLOSER = 3e-2
#: The same for a slope: of directions that are as large as what the pieces are
#: off by, others are kept as the time moves.
_SMOOTH = 3e-4
#: The chance that what ends begins again, as a share of the tolerance.
_AGAIN = 0.1
#: In how many parts the ages up to a ``last`` one are looked at; the most
#: exponentials that a time is followed by up to there; and how fast one may
#: grow in a part, as what a chain's steps are off by would grow with it.
_CELLS, _TERMS, _RISES = 256, 16, 10.0 / 256
#: How many times as much may end soon past a ``last`` age as by it.
_PAST = 10.0
#: The least of a direction that is more than rounding, as a share of the
#: first.
_TOLD = 1e-12
#: The power of its cumulative hazard that a time near to another has, which
#: says what the slopes of the other take (less than 1, so that its pieces go
#: on for as long).
_NEAR = 0.9
#: How many directions more may be kept for a slope, to cut them where the next
#: is far smaller than the last.
_MORE = 6


class Exponentials(NamedTuple):
    """A time's terms (see the module's notes): what each ends at, and what
    share of the times begins in it. The shares add up to 1."""

    rates: np.ndarray
    shares: np.ndarray


class Time(NamedTuple):
    """A life or a repair, or what is left of one at an age: the chances
    ``over(x)`` that it has ended within ``x`` and ``left(x)`` that it has
    not, each worked out as itself; the times at which they may jump or
    bend; the share that never ends; its ``rate`` if it is exponential; a
    ``typical`` length; the ``least`` that can be told of what is left at
    an age, which rounds what is added to it; its density ``dense(x)`` (None
    where it is not asked for); what it ``was`` before a slope moved it a
    little (None where none has); and the exponentials ``found`` of it, kept
    for as long as its model lives (None: not kept)."""

    over: Callable[[np.ndarray], np.ndarray]
    left: Callable[[np.ndarray], np.ndarray]
    breaks: np.ndarray
    never: float
    rate: float
    typical: float
    least: float = 0.0
    dense: Optional[Callable[[np.ndarray], np.ndarray]] = None
    was: Optional["Time"] = None
    found: Optional[Dict[Any, Any]] = None


#: What has been found of each model's time, by its age, while the model
#: lives: one diagram asks for it at each level, and those that a slope, an
#: interval or a draw builds around the same model again.
_FOUND: "weakref.WeakKeyDictionary[Any, Dict[float, dict]]" = (
    weakref.WeakKeyDictionary()
)


def _found_of(model, age: float) -> Optional[dict]:
    """What has been found of a ``model`` of this ``age``, to add to."""
    try:
        return _FOUND.setdefault(model, {}).setdefault(age, {})
    except TypeError:  # not weakly referenced
        return None


def at_rate(rate: float) -> Time:
    """An exponential time: one that ends at a constant ``rate``."""
    return Time(
        lambda x: -np.expm1(-rate * x),
        lambda x: np.exp(-rate * x),
        np.empty(0),
        float(rate == 0.0),
        float(rate),
        1.0 / rate if rate else math.inf,
        dense=lambda x: rate * np.exp(-rate * x),
    )


def time_of(model, age: float = 0.0) -> Time:
    """The time of a ``model``, or what is left of it at an ``age``. One
    that a slope moves is exponential only if it is whatever its parameters,
    so that it is followed in one way wherever they are moved to."""
    before = before_nudge(model)
    was = None if before is model else time_of(before, age)
    rate = 0.0
    if was is None or is_exponential(model):
        rate = _constant_rate(model) or 0.0
    ends = np.asarray(knots(model), dtype=float) - age
    ends = ends[ends > 0.0]
    at = np.asarray(model_breaks(model), dtype=float)
    at = at[(at > age) & np.isfinite(at)]
    # (By each of them, as rounded, the unit is that old.)
    breaks = at - age
    breaks += np.where(age + breaks < at, np.spacing(at), 0.0)
    over: Callable = partial(_cdf_values, model)
    left: Callable = partial(_sf_values, model.sf)
    never = never_fails(model)
    if age > 0.0:
        works = left(np.array([age]))[0]
        never = min(never / works, 1.0) if works > 0.0 else 0.0
        over, left = (
            lambda x: from_age(model, age, age + x)[1],
            lambda x: from_age(model, age, age + x)[0],
        )
    return Time(
        over,
        left,
        breaks,
        never,
        rate,
        float(np.median(ends)) if ends.size else math.inf,
        float(np.spacing(age)) if age > 0.0 else 0.0,
        lambda x: density_from(model, age, age + x, age == 0.0),
        was,
        _found_of(model, age),
    )


def begun(model) -> Tuple[Time, float]:
    """The time of a ``model`` as it begins: that of those that take some,
    and the share that is over at once."""
    live, dead = dead_apart(model)
    time = time_of(live)
    more = float(time.over(np.zeros(1))[0])
    if more == 0.0 or more >= 1.0:
        return time, dead + (1.0 - dead) * more
    whole, dense = time, cast(Callable, time.dense)
    was = None if time.was is None else begun(before_nudge(model))[0]

    def over(x):
        return np.maximum(whole.over(x) - more, 0.0) / (1.0 - more)

    return (
        time._replace(
            over=over,
            left=lambda x: whole.left(x) / (1.0 - more),
            dense=lambda x: dense(x) / (1.0 - more),
            never=min(whole.never / (1.0 - more), 1.0),
            was=was,
            found=whole.found and whole.found.setdefault("begun", {}),
        ),
        dead + (1.0 - dead) * more,
    )


@functools.lru_cache(maxsize=None)
def radau(count: int) -> Tuple[np.ndarray, ...]:
    """Radau's ``count`` points in ``(0, 1]``, the last of them 1; their
    weights; the slope at each point (rows) of the polynomial that is 1 at
    another (columns) and 0 at the rest; and each polynomial's value at 0."""
    legendre = np.polynomial.legendre
    one = np.zeros(count + 1)
    one[[count, count - 1]] = 1.0, -1.0
    x = np.sort(np.real(legendre.legroots(one)))
    x[-1] = 1.0
    last = legendre.legval(x, np.eye(count)[count - 1])
    weights = (1.0 + x) / (count * last) ** 2 / 2.0
    points = (1.0 + x) / 2.0
    apart = points[:, None] - points
    np.fill_diagonal(apart, 1.0)
    scale = 1.0 / apart.prod(axis=1)
    slopes = scale / scale[:, None] / apart
    np.fill_diagonal(slopes, 0.0)
    np.fill_diagonal(slopes, -slopes.sum(axis=1))
    return points, weights, slopes, lagrange(points, np.zeros(1))[:, 0]


def lagrange(points: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The value at each of ``x`` (columns) of the polynomials that are 1
    at one of the ``points`` (rows) and 0 at the others."""
    out = np.ones((len(points), len(x)))
    for i, a in enumerate(points):
        for b in np.delete(points, i):
            out[i] *= (x - b) / (a - b)
    return out


@functools.lru_cache(maxsize=None)
def gauss() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss's points in ``(0, 1)`` and their weights, and the matrix that
    takes a distribution function's values at 0, at the points and at 1 to
    the weights, at the points, of an integral against it: exact for a
    polynomial of a degree below their number, whatever its density."""
    legendre = np.polynomial.legendre
    x, weights = legendre.leggauss(_GAUSS)
    degrees = np.arange(_GAUSS)
    values = legendre.legvander(x, _GAUSS - 1)
    slopes = 2.0 * np.array(
        [
            legendre.legval(x, legendre.legder(np.eye(_GAUSS)[k]))
            for k in degrees
        ]
    )
    weights = weights / 2.0
    # By parts: the ends of the piece, less the slope's integral.
    moments = np.column_stack(
        [-((-1.0) ** degrees), -slopes * weights, np.ones(_GAUSS)]
    )
    against = (weights[:, None] * values * (2 * degrees + 1)) @ moments
    return (1.0 + x) / 2.0, weights, against


def _pieces(
    over: Callable,
    breaks,
    end: float,
    tol: float,
    least: float,
    count: int,
    parts: int,
    sharp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """The edges of the pieces of ages up to ``end``, and the cuts of them
    on each of which the chance ``over`` of having ended is a polynomial of
    degree ``count``, to within ``tol``, none (but by a break) shorter than
    ``least``. A piece is one of these, or part of one; but none need be
    shorter than a share of its age (for each of the ``parts``, ``_SHARP`` if
    a rise is to be ``sharp``, or ``_BLUNT``). The ages before a break are so
    many ``parts`` at least."""
    points = np.append(0.0, radau(count)[0])
    between = (np.arange(2 * count) + 0.5) / (2 * count)
    through = lagrange(points, between)
    cuts = [0.0]
    for b in np.unique([b for b in breaks if 0.0 < b <= end]):
        more = math.ceil(parts * (1.0 - cuts[-1] / b))
        cuts += np.linspace(cuts[-1], b, more + 1)[1:].tolist()
    if cuts[-1] < end:
        cuts.append(end)
    todo, done = list(zip(cuts[:-1], cuts[1:])), []
    while todo:
        a, b = todo.pop()
        at = a + (b - a) * points
        at[-1] = np.nextafter(b, a)
        off = over(at) @ through - over(a + (b - a) * between)
        if b - a > 2.0 * least and np.abs(off).max() > tol:
            middle = 0.5 * (a + b)
            todo += [(a, middle), (middle, b)]
        else:
            done.append((a, b))
    # From the last: none is longer than one after it.
    edges, shortest, must = [end], math.inf, set(cuts)
    for a, b in sorted(done, reverse=True):
        enough = b / ((_SHARP if sharp else _BLUNT) * parts)
        shortest = min(shortest, max(b - a, enough))
        share = (edges[-1] - a) / shortest * (1.0 + 1e-9)
        if share >= 1.0 or a in must:
            more = max(math.ceil(share * (1.0 - 2e-9)), 1)
            edges += np.linspace(edges[-1], a, more + 1)[1:].tolist()
    return np.array(edges[::-1]), np.unique([a for a, _ in done] + edges)


def _passing(
    over: Callable,
    edges: np.ndarray,
    cuts: np.ndarray,
    count: int,
    by_end: float = 1.0,
) -> tuple:
    """``(start, S, ends)`` of a time on pieces of ages, by their ``edges``:
    what has begun passes them by ``S``, whatever ends, and ``ends`` says how
    fast what is at each point would end, integrated between the ``cuts``;
    ``by_end`` have ended by the last edge (all, unless what is left goes
    another way there)."""
    points, weights, slopes, begins = radau(count)
    x, _, against = gauss()
    size = (len(edges) - 1) * count
    matrix, ends = np.zeros((size, size)), np.zeros(size)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        long = b - a
        first, last = k * count, (k + 1) * count - 1
        own = slice(first, last + 1)
        matrix[own, own] = slopes / long
        out = 1.0 / (weights[-1] * long)
        matrix[last, last] -= out
        if last + 1 < size:
            matrix[last, last + 1 : last + 1 + count] = begins * out
        inner = cuts[(cuts >= a) & (cuts <= b)]
        inner[-1] = before = np.nextafter(b, a)
        for c, d in zip(inner[:-1], inner[1:]):
            at = c + (d - c) * x
            by = against @ over(np.concatenate([[c], at, [d]]))
            ends[own] += lagrange(points, (at - a) / long) @ by
        ends[own] /= weights * long
        # What ends at the edge itself: a fixed time's end, or what is left.
        gone = over(np.array([before, b]))
        there = gone[1] if last + 1 < size else by_end
        ends[last] += (there - gone[0]) * out
    start = np.zeros(size)
    start[:count] = begins
    return start, matrix, ends


_TOO_WIDE = (
    "The shortest of a component's lives (or repairs) are too short beside "
    "its longest to follow both"
)


def _root(upper: np.ndarray, put_in: np.ndarray) -> np.ndarray:
    """The ``z``, upper triangular, by which ``z* z`` is the integral over all
    time of ``e* e``, ``e = put_in @ exp(upper t)``, for an ``upper``
    triangular matrix: found a row at a time with nothing squared, as the
    integral would have only half the digits of its lesser directions (S. J.
    Hammarling, *Numerical solution of the stable, non-negative definite
    Lyapunov equation*, IMA Journal of Numerical Analysis 2(3), 1982,
    303-323)."""
    from scipy import linalg

    upper, left = upper.copy(order="F"), put_in.copy()
    root, rates = np.zeros_like(upper), np.diag(upper).copy()
    if rates.real.max() >= 0.0:
        raise Unaffordable(_TOO_WIDE)
    for k, rate in enumerate(rates):
        # The next row, and what it leaves to those after it.
        size = np.linalg.norm(left[:, k])
        if size == 0.0:
            continue
        root[k, k] = here = size / math.sqrt(-2.0 * rate.real)
        if k + 1 == len(rates):
            break
        later = slice(k + 1, None)
        along = left[:, k] / here
        row = here * upper[k, later] + along.conj() @ left[:, later]
        np.fill_diagonal(upper[later, later], rates[later] + rate.conjugate())
        root[k, later] = linalg.solve_triangular(
            upper[later, later], -row, trans="T", check_finite=False
        )
        left[:, later] -= np.outer(along, root[k, later])
    return root


def _roots(
    start: np.ndarray, matrix: np.ndarray, seen: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Square roots ``z`` (each ``z @ z.T``) of what the points of ``matrix``
    come to have held over all time, by what begins at ``start``, and of what
    is ``seen`` of what is at each from then on."""
    from scipy import linalg

    upper, turned = linalg.schur(matrix, output="complex")
    come_to = turned @ _root(upper, start[None] @ turned).conj().T
    # (Turned about, as what is seen goes back from the end.)
    back = upper[::-1, ::-1].conj().T
    looked_at = turned[:, ::-1] @ (
        _root(back, (turned[:, ::-1].conj().T @ seen).conj().T).conj().T
    )

    def real(z):
        # (``z @ z*`` is real, as all that it is the integral of is.)
        both = np.hstack([z.real, z.imag])
        return cast(np.ndarray, np.linalg.qr(both.T, mode="r")).T

    return real(come_to), real(looked_at)


def _directions(
    start: np.ndarray,
    matrix: np.ndarray,
    seen: np.ndarray,
    tol: float,
    kept: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(into, out, sizes)``: what takes to the directions of ``matrix``
    that matter (the first so many ``kept``, if given), and back, for what
    begins at ``start`` and what is ``seen`` of it (columns), and how much
    each direction of them all matters: see the module's notes."""
    from scipy import linalg

    one, other = _roots(start, matrix, seen)
    u, singular, vt = linalg.svd(other.T @ one)
    without = 2.0 * (singular.sum() - np.cumsum(singular))
    told = int(np.count_nonzero(singular > _TOLD * singular[0]))
    if kept:
        kept = min(kept, told)
    else:
        kept = int(np.argmax(without <= tol)) + 1
    scale = np.sqrt(singular[:kept])
    into, out = (u[:, :kept] / scale).T @ other.T, one @ vt[:kept].T / scale
    return into, out, singular


def _slowness(matrix: np.ndarray) -> np.ndarray:
    """The inverse of ``-matrix``: how long is spent at each point."""
    from scipy import linalg

    fast = np.abs(matrix).max(axis=1)
    return -linalg.inv(to_factorise(matrix / fast[:, None])) / fast


def _reduced(
    start, matrix, ends, tol: float, kept: int = 0
) -> Tuple[Exponentials, np.ndarray]:
    """The exponentials of the directions of ``matrix`` that matter (see the
    module's notes), or of so many ``kept``; and how much each direction
    matters."""
    from scipy import linalg

    slowness = _slowness(matrix)
    left = slowness @ ends
    mean = start @ slowness @ left
    seen = np.column_stack([ends, left / mean])
    into, out, sizes = _directions(start, matrix, seen, tol, kept)
    begun, over, going = into @ start, out.T @ ends, out.T @ left
    # What ends begins again with a small chance, in as much less time.
    again = _AGAIN * tol
    passing = into @ matrix.T @ out + again * np.outer(begun, over)
    values, vectors = linalg.eig(passing.T / (1.0 - again))
    if values.real.max() >= 0.0:
        raise Unaffordable(_TOO_WIDE)
    shares = (begun @ vectors) * linalg.solve(vectors, going)
    shares /= shares.sum()
    # Its mean is the time's own, to the last digits.
    rates = values * ((shares / values).sum().real / mean)
    return Exponentials(rates, shares), sizes


def _up_to(
    over: Callable, whole: float, last: float, tol: float, kept: int = 0
) -> Optional[Exponentials]:
    """The fewest exponentials that give the chance ``over`` of having ended
    up to the age ``last``, by which ``whole`` have, to a share ``tol`` of
    those (or so many ``kept``); or None, if so many do not. What ends in each
    of many equal parts of the ages is a sum of powers, whose matrix of sums by
    two ages is of as many directions as it has terms (R. Roy and T. Kailath,
    *ESPRIT*, IEEE Transactions on Acoustics, Speech and Signal Processing
    37(7), 1989, 984-995). What the terms give past the ``last`` age means
    nothing."""
    at = np.linspace(0.0, last, 2 * _CELLS + 1)
    ended = over(at) / whole
    ends = np.diff(ended[::2])
    half = _CELLS // 2
    into, sizes, back = np.linalg.svd(
        ends[np.add.outer(np.arange(half + 1), np.arange(half))]
    )
    kept = min(kept, int(np.count_nonzero(sizes > _TOLD * sizes[0])))
    for terms in [kept] if kept else range(1, _TERMS + 1):
        on = into[:, :terms]
        passing = np.linalg.lstsq(on[:-1], on[1:], rcond=None)[0]
        # What ends begins again with a small chance (see the module's notes).
        begun = sizes[:terms] * back[:terms, 0]
        passing += _AGAIN * tol * np.outer(begun, on[0])
        passed = np.linalg.eigvals(passing).astype(complex)
        if not np.all(passed):
            continue
        rates = -np.log(passed)
        if np.any(np.abs(rates.imag) >= 3.14) or rates.real.min() < -_RISES:
            continue
        got = -np.expm1(np.multiply.outer(-0.5 * np.arange(len(at)), rates))
        most = np.abs(got).max(axis=0)
        shares = np.linalg.lstsq(got / most, ended + 0j, rcond=None)[0] / most
        off = np.abs(np.real(got @ shares) - ended)[2:]
        if kept or off.max() <= tol:
            rates, shares = rates * (_CELLS / last), shares * whole
            return Exponentials(
                np.append(rates, 0.0), np.append(shares, 1.0 - shares.sum())
            )
    return None


def _slowed(
    time: Time, last: float, after: float = 0.0
) -> Tuple[Callable, List[float], float, float]:
    """``time``, its own up to the age ``last`` and slower and slower
    after, so that no more than so many times as much ends as by then: the
    chance that it has ended by an age, that may bend at some, the share
    that ever ends, and how far past the ``last`` age it comes (or so far
    ``after`` it, if given)."""
    by = float(time.over(np.array([last]))[0])
    if by == 0.0:
        return time.over, [], 0.0, last
    given, after = after, after or last
    for _ in range(0 if given else 8):
        whole = float(time.over(np.array([last + after]))[0])
        if whole <= _PAST * by:
            break
        after *= 0.5
    else:
        whole = float(time.over(np.array([last + after]))[0])

    def own(x):
        x = np.asarray(x, dtype=float)
        return np.where(
            x <= last, x, last + after * np.tanh((x - last) / after)
        )

    breaks = [b for b in time.breaks if b <= last] + [last]
    breaks += [
        last + after * math.atanh((b - last) / after)
        for b in time.breaks
        if last < b < last + after
    ]
    return lambda x: time.over(own(x)) / whole, breaks, whole, after


class _Laid(NamedTuple):
    """What a time's exponentials are made on: whether only its ages up to a
    last one matter (``within``), and then how many of them there are
    straight from those (``terms``; 0: not so) or how far past it the time
    comes (``after``); else or after that the ages that it may bend at, its
    ``typical`` length, where its pieces ``end``, their ``edges`` and
    ``cuts``, how many of their directions are ``kept``, and the ``sizes`` of
    them all."""

    within: bool
    terms: int = 0
    after: float = 0.0
    breaks: Tuple[float, ...] = ()
    typical: float = 1.0
    end: float = 1.0
    edges: np.ndarray = np.empty(0)
    cuts: np.ndarray = np.empty(0)
    kept: int = 0
    sizes: np.ndarray = np.empty(0)

    def moved(self, breaks, typical: float) -> Optional[tuple]:
        """The ``edges`` and ``cuts`` for a time that differs a little, by
        where it bends and how long it typically takes; None if it bends at
        more ages, or fewer."""
        if len(breaks) != len(self.breaks):
            return None
        ages = {b: float(c) for b, c in zip(self.breaks, breaks)}
        ages.setdefault(self.end, self.end * typical / self.typical)
        old = [0.0, *sorted(b for b in ages if 0.0 < b <= self.end)]
        new = [0.0, *(ages[b] for b in old[1:])]
        if not np.all(np.diff(new) > 0.0):
            return None
        return tuple(np.interp(x, old, new) for x in (self.edges, self.cuts))


def exponentials(
    time: Time,
    tol: float,
    least: float,
    count: int,
    parts: int,
    last: float = math.inf,
    sharp: bool = True,
) -> Exponentials:
    """The exponentials of a ``time``, as close as ``tol`` (see the module's
    notes), told apart down to an age of ``least``, on pieces of ``count``
    points each, so many ``parts`` at least of the ages before a jump, and
    fine enough for a ``sharp`` rise or not; those of its ages up to ``last``
    where only these matter. Those of a time that a slope moved a little are
    as many, on the same pieces, as those of what it was: what they are off by
    then changes as little as it does."""
    if time.rate:
        return Exponentials(np.array([time.rate + 0j]), np.ones(1, complex))
    how = tol, least, count, parts, last, sharp
    found = {} if time.found is None else time.found
    key = how, time.was is None
    if key not in found:
        laid = None if time.was is None else _for_slopes(time.was, how)
        found[key] = _made(time, laid, *how)[0]
    return found[key]


#: How a time's exponentials are made: what ``exponentials`` is given of it.
_How = Tuple[float, float, int, int, float, bool]


def _for_slopes(was: Time, how: _How) -> _Laid:
    """What the exponentials of a time near to ``was`` are made on, so that
    the slope of theirs is as close as they are: the pieces, and the number,
    that it needs or one a little further off, whichever needs more. One of
    them may have next to nothing of the way it changes: an exponential life
    takes one exponential and long pieces, and a Weibull's slope in its shape
    there many, and short pieces soon after 0, where its rate of failing
    changes fast. They are cut where the next direction is the smallest
    beside the last: two that are nearly as large change places as the time
    moves."""
    found = {} if was.found is None else was.found
    if ("slopes", how) in found:
        return found["slopes", how]
    mid = was.typical
    near = was._replace(
        over=lambda x: was.over(mid * (np.asarray(x) / mid) ** _NEAR),
        breaks=mid * (np.asarray(was.breaks) / mid) ** (1.0 / _NEAR),
    )
    laid = max(
        (_made(each, None, *how, _SMOOTH)[1] for each in (was, near)),
        key=lambda each: (each.kept, each.terms),
    )
    if laid.kept:
        sizes = _made(was, laid, *how)[1].sizes[laid.kept - 1 :][: _MORE + 2]
        gap = int(np.argmax(sizes[:-1] / sizes[1:])) if len(sizes) > 1 else 0
        laid = laid._replace(kept=laid.kept + gap)
    found["slopes", how] = laid
    return laid


def _made(
    time: Time,
    laid: Optional[_Laid],
    tol: float,
    least: float,
    count: int,
    parts: int,
    last: float,
    sharp: bool,
    close: float = _CLOSER,
) -> Tuple[Exponentials, _Laid]:
    """``exponentials`` of a time that has no rate, and what they are made
    on: that of another (``laid``), if given, or pieces so ``close``."""
    whole, over, breaks = 1.0 - time.never, time.over, list(time.breaks)
    typical, after = time.typical, 0.0
    within = last < typical if laid is None else laid.within
    if within:
        by = float(over(np.array([last]))[0])
        straight = by > 1e-300 and not any(b <= last for b in breaks)
        if straight if laid is None else laid.terms:
            few = _up_to(over, by, last, tol, laid.terms if laid else 0)
            if few is not None:
                return few, _Laid(True, len(few.rates) - 1)
            laid = None
        after = laid.after if laid else 0.0
        over, breaks, whole, after = _slowed(time, last, after)
        typical = last
    elif whole < 1.0:
        ever = whole

        def over(x):
            return np.minimum(time.over(x) / ever, 1.0)

    if whole <= 1e-300:
        none = Exponentials(np.zeros(1, complex), np.ones(1, complex))
        return none, _Laid(within, after=after)
    on = laid.moved(breaks, typical) if laid and laid.kept else None
    if laid is not None and on is not None:
        (edges, cuts), kept = on, laid.kept
        end = float(edges[-1])
    else:
        end, kept = typical, 0
        while (1.0 - over(np.array([end]))[0]) * end > 1e-2 * tol * typical:
            end *= 1.25
        if breaks and over(np.array([max(breaks)]))[0] >= 1.0 - 1e-2 * tol:
            end = min(end, max(breaks))
        edges, cuts = _pieces(
            over, breaks, end, close * tol, least, count, parts, sharp
        )
    if len(edges) * count > MAX_POINTS:
        raise Unaffordable(
            "A life or a repair of its components takes "
            f"{len(edges) * count:,} points of ages to follow, more than the "
            f"{MAX_POINTS:,} it is followed on"
        )
    start, matrix, ends = _passing(over, edges, cuts, count)
    found, sizes = _reduced(start, matrix, ends, tol, kept)
    own = _Laid(
        within,
        0,
        after,
        tuple(breaks),
        typical,
        end,
        edges,
        cuts,
        len(found.rates),
        sizes,
    )
    if whole == 1.0:
        return found, own
    return (
        Exponentials(
            np.append(found.rates, 0.0),
            np.append(found.shares * whole, 1.0 - whole),
        ),
        own,
    )


class Stages(NamedTuple):
    """A time as a few stages that it passes through, none a chance of its
    own (see the module's notes): where it ``begins`` among them, how it is
    ``passing`` (a row of what is in each changes by ``row @ passing``), how
    fast it ``ends`` from each and how fast it reaches the age that it is
    ``planned`` to be ended at; and the ``mass`` that each counts for."""

    begins: np.ndarray
    passing: np.ndarray
    ends: np.ndarray
    planned: np.ndarray
    mass: np.ndarray


def one_stage(rate: float) -> Stages:
    """An exponential time's (one that never ends has a rate of 0)."""
    one = np.ones(1)
    return Stages(one, np.array([[-rate]]), rate * one, 0.0 * one, one)


def in_phases(phases: Phases) -> Stages:
    """A time that has phases of its own, each a stage."""
    rates, ends = np.array(phases.rates), np.array(phases.ends)
    count = len(rates)
    passing = np.diag(-rates)
    passing[np.arange(count - 1), np.arange(1, count)] = (
        rates * (1.0 - ends)
    )[:-1]
    begins = np.zeros(count)
    begins[phases.fresh] = 1.0
    return Stages(
        begins, passing, rates * ends, np.zeros(count), np.ones(count)
    )


def own_stages(model) -> Optional[Stages]:
    """The stages of a time that is made of some exactly, those of its units
    that are dead on arrival left out, or None: phases of its own, beside
    which a share of its units may never end."""
    live, _ = dead_apart(model)
    ever = float(getattr(live, "lfp_p", 1.0))
    if ever < 1.0:
        if hazard_ratio(live) != 1.0:
            return None
        live = live.with_params(live.params, lfp_p=1.0)
    phases = exact(live)
    if phases is None:
        return None
    out = in_phases(phases)
    return out if ever == 1.0 else _with_never(out, 1.0 - ever)


def _with_never(each: Stages, never: float) -> Stages:
    """``each``, but for a share that ``never`` ends: a stage more."""
    return Stages(
        np.append(each.begins * (1.0 - never), never),
        np.pad(each.passing, (0, 1)),
        np.append(each.ends, 0.0),
        np.append(each.planned, 0.0),
        np.append(each.mass, 1.0),
    )


def stages(
    time: Time,
    tol: float,
    least: float,
    count: int,
    parts: int,
    last: float = math.inf,
    planned: float = math.inf,
    sharp: bool = True,
    moments: int = 1,
) -> Stages:
    """``time`` in stages, as close as ``exponentials`` has it (with the
    same arguments), one that is ended at the age ``planned`` if it has not
    ended by then. What ends of itself is right to a share of what does,
    however little that is. So is what is left of it, on average and in so
    many ``moments``: how likely another unit, that wears, is to fail before
    it is over goes by the higher ones."""
    if planned == math.inf and time.rate:
        return one_stage(time.rate)
    if planned < math.inf:
        never, over = 0.0, time.over
        breaks = [b for b in time.breaks if b < planned] + [planned]
        end, by_end = planned, float(over(np.array([planned]))[0])
        if by_end <= 1e-300:
            over = np.zeros_like
        size = by_end if by_end > 1e-300 else 1.0
    else:
        whole, over, breaks = 1.0 - time.never, time.over, list(time.breaks)
        typical, by_end = time.typical, 1.0
        if last < typical:
            over, breaks, whole, _ = _slowed(time, last)
            typical = last
        if whole <= 1e-300 or typical == math.inf:
            return one_stage(0.0)
        if last >= time.typical and whole < 1.0:
            ever = whole

            def over(x):
                return np.minimum(time.over(x) / ever, 1.0)

        never, size, end = 1.0 - whole, 1.0, typical
        while (1.0 - over(np.array([end]))[0]) * end > 1e-2 * tol * typical:
            end *= 1.25
        if breaks and over(np.array([max(breaks)]))[0] >= 1.0 - 1e-2 * tol:
            end = min(end, max(breaks))
    edges, cuts = _pieces(
        over, breaks, end, 0.1 * tol * size, least, count, parts, sharp
    )
    if len(edges) * count > MAX_POINTS:
        raise Unaffordable(
            "A life or a repair of its components takes "
            f"{len(edges) * count:,} points of ages to follow, more than the "
            f"{MAX_POINTS:,} it is followed on"
        )
    start, matrix, ends = _passing(over, edges, cuts, count, by_end)
    due = np.zeros(len(start))
    due[-1] = (1.0 - by_end) / (radau(count)[1][-1] * (edges[-1] - edges[-2]))
    slowness = _slowness(matrix)
    left = slowness @ (ends + due)
    mean = start @ slowness @ left
    seen = np.column_stack([ends / size, due, left / mean])
    for _ in range(moments - 1):
        more = slowness @ seen[:, -1]
        seen = np.column_stack([seen, more / (start @ slowness @ more)])
    into, out, _ = _directions(start, matrix, seen, tol)
    passing = out.T @ matrix @ into.T
    if np.linalg.eigvals(passing).real.max() >= 0.0:
        raise Unaffordable(_TOO_WIDE)
    ends, due = out.T @ ends, out.T @ due
    mass = -np.linalg.solve(passing, ends + due)
    # The directions are so long that what is in them goes by the root of the
    # unit of time: made the same in any, the most that one counts for 1.
    most = np.abs(mass).max()
    ends, due, mass = ends / most, due / most, mass / most
    begins = into @ start
    begins = begins / (begins @ mass)
    found = Stages(begins, passing, ends, due, mass)
    return _with_never(found, never) if never else found
