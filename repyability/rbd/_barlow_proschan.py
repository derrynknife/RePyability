"""Which element's failure brings a system down: the Barlow-Proschan
importance (#195).

An element's failure fails the system when it is critical then, which at
time ``t`` it is with probability ``I_B^i(t)``, its Birnbaum importance. So
the system has failed by ``x`` through element ``i`` with probability

``integral from 0 to x of I_B^i(t) dF_i(t)``,

``F_i(t)`` the element's probability of having failed, and the element's
importance is its share of the sum over the elements. The integral is taken
as it is written, against the failures. No density comes into it: a life
whose density is infinite where it starts, one that ends at a fixed time and
one that goes in steps (a non-parametric fit) are lives like any other, and
what is dead on arrival, failed at 0 already, takes no part: what such a
life gains is worked out from its later failures alone (``_later``), as few
of these are lost beside many dead on arrival.

Over a step from one time to another an element's part is what its
probability of having failed gains, times the mean of its importances at the
two times. The members of a common-cause group, which are alike and fail
together, are one element in this: its probability of having failed is each
one's, and its importance how fast the system's rises with theirs. A piece of
the integral is taken in one, two, four and eight steps and extrapolated to
steps of no length (the error is in even powers of the length), and it is
halved until that has settled.

The steps of a piece are even in the logarithm of time, as a probability of
having failed starts from 0 as a power of the time. Between two times with
no number between them (at a failure at a fixed time, or just after an
offset from which a steep life fails) the elements' probabilities are taken
along the straight line from the ones to the others: they fail in step.
"""

import warnings
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd._mean_lifetime import (
    _per_decade,
    model_kinks,
    model_knots,
)
from repyability.rbd._measures import Stretch, SystemValues, gained
from repyability.rbd._model_utils import parametric_spec
from repyability.utils.checks import real_array
from repyability.utils.wrappers import outside_level

#: How closely each piece is taken, relative to the integral by the first
#: time asked for after it.
RTOL = 1e-9
#: The most pieces taken at once.
MOST = 1 << 15
#: The end of the first piece, from 0: as good as no time.
_AT_ONCE = 1e-150
#: A piece's points, as shares of its length: the ends of its eight steps.
_POINTS = np.linspace(0.0, 1.0, 9)
#: The steps of a piece, from one point to another: the whole piece, its
#: halves, its quarters and its eighths; and which are of each length.
_FROM = np.concatenate([np.arange(0, 8, size) for size in (8, 4, 2, 1)])
_TO = _FROM + np.repeat([8, 4, 2, 1], [1, 2, 4, 8])
_LENGTHS = [slice(0, 1), slice(1, 3), slice(3, 7), slice(7, 15)]
#: An element's failures are not spread over a piece, as its steps take them
#: to be, where one of its eighths has more than this share of them.
_CROWDED = 0.2
#: How far rounding may put a system's probability out, relative to it.
_ROUNDING = 16.0 * float(np.finfo(float).eps)


class _Pieces(NamedTuple):
    """Pieces of the integral: each from the time ``a`` to the time ``b``;
    or, where ``high`` is not 0, from the share ``low`` to the share
    ``high`` of the straight line from the elements' probabilities at ``a``
    to those at ``b``."""

    a: np.ndarray
    b: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def halves(self, middle: np.ndarray) -> "_Pieces":
        """Both halves of each, a piece in time's meeting at ``middle``."""
        a, b, low, high = self
        line, half = high > 0.0, 0.5 * (low + high)
        return _Pieces(
            np.concatenate([a, np.where(line, a, middle)]),
            np.concatenate([np.where(line, b, middle), b]),
            np.concatenate([low, half]),
            np.concatenate([half, high]),
        )


class _Found(NamedTuple):
    """What the pieces (a row each) add to the probability that the system
    has failed, through each element and common-cause group (a column each,
    by ``names``): the ``estimates``; their ``errors``, how far each is from
    the same without the shortest steps, and the ``rounding`` that is in it
    whatever the steps; whether it is ``unordered``, saying nothing of which
    element fails first; and what each piece adds in all (``most``), which
    no part of it passes."""

    names: List[Hashable]
    estimates: np.ndarray
    errors: np.ndarray
    rounding: np.ndarray
    unordered: np.ndarray
    most: np.ndarray


def shares(
    values: SystemValues, lives: Mapping, x=None
) -> Dict[Hashable, Any]:
    """Each element's (and common-cause group's) share of the system's
    failures by each time of ``x``, or over its whole life (``x`` None):
    floats for a number or the whole life, else arrays; nan where the system
    cannot have failed after 0. ``lives`` are the models of the elements
    that can fail as time goes on, by name."""
    none, models = np.empty(0), lives.values()
    hints = np.unique(np.concatenate([none, *map(model_knots, models)]))
    kinks = np.concatenate([none, *map(model_kinks, models)])
    if x is None:
        x = _end(values, hints.max(initial=0.0) or 1.0)
    times = real_array(x, "The times")
    if np.any(~np.isfinite(times)) or np.any(times < 0.0):
        raise ValueError(f"Times must be finite and non-negative, got {x!r}.")
    later = {name: _later(model) for name, model in lives.items()}
    return shares_in_turn(
        [Stretch(0.0, np.inf, values)],
        hints,
        kinks,
        times,
        {name: own for name, own in later.items() if own is not None},
    )


def _later(model) -> Optional[Callable]:
    """The chance that a unit has failed by a time, but not at 0, of a
    ``model`` some of whose units are dead on arrival; None for any other,
    whose ``ff`` it is."""
    spec = parametric_spec(model)
    if spec is None or not spec.has_shares:
        return None
    life, ever, at_once = spec.without_shares()
    if not at_once:
        return None
    return lambda t: (ever - at_once) * np.asarray(life.ff(t), dtype=float)


def shares_in_turn(
    stretches: Sequence[Stretch],
    hints: np.ndarray,
    kinks: np.ndarray,
    times: np.ndarray,
    later: Mapping[Hashable, Callable] = {},
) -> Dict[Hashable, Any]:
    """``shares`` by the ``times`` of a system that is one thing after
    another, the ``stretches`` in turn: of its failures within them, not of
    those as one starts, which no element's failure brings about then. A
    piece of the integral starts at each of the ``kinks`` of the elements'
    lives, and at some of the ``hints``, their quantiles. ``later`` gives the
    failures after 0 of the elements of which some are dead on arrival."""
    knots = np.concatenate([_per_decade(np.unique(hints)), kinks])
    names, parts = zip(
        *(
            _parts(
                values,
                start,
                np.clip(times.ravel(), start, end),
                knots,
                later,
            )
            for start, end, values in stretches
        )
    )
    by = np.sum(parts, axis=0)
    whole = by.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        found = np.where(whole > 0.0, by / whole, np.nan)
    return {
        name: (
            float(found[0, j])
            if times.ndim == 0
            else found[:, j].reshape(times.shape)
        )
        for j, name in enumerate(names[0])
    }


def _end(values: SystemValues, last: float) -> float:
    """The time ``last`` of the last of the lives' knots, doubled until what
    is left of the system's failures is negligible: until its probability
    of working is within ``1e-14`` of what it is a million million times
    later, which it never loses."""
    times = last * 2.0 ** np.arange(41)
    works, _ = values.system(*values.elements(times))
    return float(times[np.argmax(works - works[-1] <= 1e-14)])


def _parts(
    values: SystemValues,
    start: float,
    ends: np.ndarray,
    knots: np.ndarray,
    later: Mapping[Hashable, Callable],
) -> Tuple[List[Hashable], np.ndarray]:
    """The probability that the system has failed after ``start`` and by
    each of ``ends`` through each element and common-cause group: their
    names, and a row for each end. A piece starts at each of the ``knots``
    and one ends just before it, as a life may jump there."""
    by = np.unique(ends)
    before = np.nextafter(knots, 0.0)
    edges = np.concatenate([[start, _AT_ONCE], before, knots, by])
    edges = np.unique(edges)
    edges = edges[(edges >= start) & (edges <= by[-1])]
    if len(edges) == 1:  # by the start: a piece of no length
        edges = np.repeat(edges, 2)
    none = np.zeros(len(edges) - 1)
    pieces = _Pieces(edges[:-1], edges[1:], none, none)
    names: List[Hashable] = []
    done = np.empty(0)
    while len(pieces.a):
        a, b, _, high = pieces
        # Along the line from 0, and where no number lies between.
        line = (a == 0.0) | (np.nextafter(a, np.inf) >= b)
        pieces = pieces._replace(high=np.where(line & (high == 0), 1.0, high))
        middle, p, q, own = _points(values, pieces, later)
        found = _found(values, p, q, own)
        if not names:
            names = found.names
            done = np.zeros((len(by), len(names)))
        # Each piece is held to the integral by the first end after it.
        first = np.searchsorted(by, b)
        size = np.abs(done)
        np.add.at(size, first, np.abs(found.estimates))
        allowed = RTOL * np.cumsum(size, axis=0)[first] + found.rounding
        unsettled = (found.errors > allowed) | found.unordered & ~line[:, None]
        left = np.any(unsettled & (found.most[:, None] > allowed), axis=1)
        if 2 * np.count_nonzero(left) > MOST:
            warnings.warn(
                "The Barlow-Proschan importance did not reach its target "
                f"accuracy ({RTOL:g}, relative) within {MOST} pieces of "
                "time; the shares may be less accurate.",
                RuntimeWarning,
                stacklevel=outside_level(),
            )
            left[:] = False
        np.add.at(done, first[~left], found.estimates[~left])
        middle = np.where((middle > a) & (middle < b), middle, a + (b - a) / 2)
        pieces = _Pieces(*(of[left] for of in pieces)).halves(middle[left])
    return names, np.cumsum(done, axis=0)[np.searchsorted(by, ends)]


def _points(
    values: SystemValues, pieces: _Pieces, later: Mapping[Hashable, Callable]
) -> Tuple[np.ndarray, Dict, Dict, Dict]:
    """The middle of each piece, its points even in the logarithm of time,
    and the elements' probabilities of working, of having failed and of
    having failed after 0 at the points (a row a piece): the last for those
    ``later`` gives alone."""
    a, b, low, high = (of[:, None] for of in pieces)
    line = high > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(line, a, a * (b / a) ** _POINTS)
    t[:, 0], t[:, -1] = pieces.a, pieces.b
    along = low + (high - low) * _POINTS
    times, place = np.unique(t, return_inverse=True)

    def there(chances: Dict) -> Dict:
        out = {}
        for name, value in chances.items():
            row = value[place].reshape(t.shape)
            between = (1.0 - along) * row[:, :1] + along * row[:, -1:]
            out[name] = np.where(line, between, row)
        return out

    p, q = values.elements(times)
    own = {name: later[name](times) for name in later if name in q}
    return t[:, 4], there(p), there(q), there(own)


def _found(values: SystemValues, p: Dict, q: Dict, own_later: Dict) -> _Found:
    """What the pieces add to the system's probability of having failed,
    from the elements' probabilities ``p`` of working, ``q`` of having
    failed and ``own_later`` of having failed after 0 at their points."""

    def steps(pair) -> np.ndarray:
        """What a probability of having failed gains over each step."""
        works, fails = pair
        return gained(
            (works[:, _FROM], fails[:, _FROM]), (works[:, _TO], fails[:, _TO])
        )

    shape = np.shape(next(iter(p.values())))
    importances, works, fails = values.importances(
        {name: row.ravel() for name, row in p.items()},
        {name: row.ravel() for name, row in q.items()},
    )
    works, fails = np.reshape(works, shape), np.reshape(fails, shape)
    least = _ROUNDING * np.minimum(works, fails).max(axis=1)
    names, columns, own, rounding = [], [], [], []
    for name, importance in importances.items():
        element = values.element(name)
        ends = np.reshape(importance, shape)
        gain = steps((p[element], own_later.get(element, q[element])))
        names.append(name)
        columns.append(0.5 * (ends[:, _FROM] + ends[:, _TO]) * gain)
        own.append(gain)
        # (A probability of having failed may fall, by its last digit.)
        rounding.append(least * np.abs(gain[:, 0]))
    estimates, errors = zip(*map(_extrapolated, columns))
    # Where two elements have much of their failures over the piece in the
    # same eighth of it, they may fail there at two times that no step tells
    # apart: steps of every length take them half in one order and half in
    # the other, and agree, whichever fails first.
    eighths = _LENGTHS[-1]
    crowded = sum(gain[:, eighths] > _CROWDED * gain[:, :1] for gain in own)
    together = np.any(crowded > 1, axis=1)
    return _Found(
        names,
        np.column_stack(estimates),
        np.column_stack(errors),
        np.column_stack(rounding),
        np.column_stack([together & (gain[:, 0] > 0.0) for gain in own]),
        gained((works[:, 0], fails[:, 0]), (works[:, -1], fails[:, -1])),
    )


def _extrapolated(steps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The integral over each piece (a row) from its ``steps`` of every
    length, extrapolated to steps of no length (Romberg's rule), and how far
    it is from the same without the shortest."""
    before = row = [steps[:, 0]]
    for length in _LENGTHS[1:]:
        before, row = row, [steps[:, length].sum(axis=1)]
        for k, coarser in enumerate(before, 1):
            row.append(row[-1] + (row[-1] - coarser) / (4.0**k - 1.0))
    return row[-1], np.abs(row[-1] - before[-1])
