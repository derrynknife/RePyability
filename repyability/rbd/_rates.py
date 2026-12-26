"""The rate at which a system's availability (or reliability) changes, and
each component's part in it (#195).

With independent components the system's availability is multilinear in
theirs, ``A(t) = h(A_1(t), ..., A_n(t))``, so

``dA/dt = sum_i I_B^i(t) dA_i/dt``

exactly, ``I_B^i`` the Birnbaum importance at the components' availabilities
then: each term is what component ``i`` does to the system, and the terms
add up to the whole. A component's own curve is worked out numerically
(see ``_point_availability``); ``derivative`` takes its rate of change by
differences that keep to its pieces, and the parts the curve keeps off its
grid (its dips: down times that start at a known time, however short)
exactly, each on its own scale (#240).

At a scheduled event (a block replacement or test that takes the unit off
line, a planned outage) a component's availability jumps, and so may the
system's. The jump is split the same way, along the straight path from the
components' values before it to those after: component ``i``'s part is
``dA_i * integral_0^1 I_B^i(A_before + s dA) ds``, which, ``h`` being
multilinear, Gauss-Legendre quadrature with half as many points as there
are components jumping together gives exactly, and which adds up to the
system's jump (``split_jumps``).
"""

from typing import Any, Callable, Dict, Hashable, List, Tuple

import numpy as np

from ._point_availability import curve_breaks, curve_grids, curve_jumps

#: The step of a curve's differences, as a fraction of the times asked
#: for, where it is not linear on a grid.
_RELATIVE_STEP = 1e-6

#: The times at which a rate is taken for its limit at 0, as shares of the
#: last time asked for: so soon that nothing else has happened yet.
_SOON = np.array([1e-40, 1e-80, 1e-120])

#: A curve's change at an instant smaller than this is no jump.
JUMP = 1e-12

#: How many roundings of the last time a curve is read either side of an
#: instant. An end is worked out as its start plus a length, and the curve,
#: which reads the time since that start, may turn a few roundings before or
#: after the sum.
_HAIR = 16
#: Times less than this many hairs apart are one instant (more than the three
#: ``either_side`` reads a curve at).
APART = 4.0


def hair(stop: float) -> float:
    """How far either side of an instant up to ``stop`` a curve is read (see
    ``_HAIR``)."""
    return _HAIR * float(np.spacing(stop))


def derivative(curve, x: np.ndarray, scale: float) -> np.ndarray:
    """``curve``'s rate of change at each time ``x``: after a jump or a
    bend at ``x``, its rate from then on. A curve that knows parts of its
    rate exactly gives it (its ``derivative``: the down times it keeps off
    its grid, which may be far shorter than a step, see ``GridCurve``);
    any other is differenced (``differences``). At 0 it is the limit just
    after, where the curve knows it (``just_after_0``)."""
    x = np.asarray(x, dtype=float).ravel()
    own = getattr(curve, "derivative", None)
    if callable(own):
        out = own(x, scale)
    else:
        out = differences(curve, x, scale)
    if callable(getattr(curve, "soon", None)) and np.any(x == 0.0):
        return np.where(x == 0.0, limit(curve.soon(scale * _SOON)), out)
    return out


def limit(values: np.ndarray) -> float:
    """What the ``values`` of a rate at ``_SOON``'s times go to at 0: nan if
    they grow without end. A rate starts as a constant and a power of the
    time (or as less), whose values are then as far from the constant as the
    terms of a geometric series."""
    first, middle, last = (float(v) for v in values)
    before, since = middle - first, last - middle
    size = max(abs(first), abs(middle), abs(last))
    if not np.isfinite(size):
        return np.nan
    if max(abs(before), abs(since)) <= 1e-9 * size:
        return last
    if abs(since) >= abs(before):
        return np.nan
    ratio = since / before
    found = last + since * ratio / (1.0 - ratio)
    return found if abs(found) > 1e-9 * size else 0.0


#: How long after a time its limit from then on is read, twice: as parts of
#: it (after 0, as times). Both are far less than any time the models tell
#: apart, and the second is far more than the first.
_JUST_AFTER = ((1e-250, 2.0**-44), (1e-150, 2.0**-30))


def limit_after(value: Callable, x: np.ndarray) -> np.ndarray:
    """The limit of ``value``, a function of the time, just after each time
    ``x``, where one of what it is made of is without end while others make up
    for it: a rate falls from there, and a chance rises, as powers of the time
    since, so their product does. It is read at two times since. One that is
    the same at both is the limit; one that grows with the time since starts
    at 0, and one that falls is without end. ``nan`` where that cannot be
    told: one between, or that is no number."""
    with np.errstate(all="ignore"):
        first, later = (
            np.asarray(
                value(np.where(x == 0.0, tiny, x * (1.0 + share))), dtype=float
            )
            for tiny, share in _JUST_AFTER
        )
        growth = np.log(later / first)
    # The same but for the rounding, and the powers of the times beyond
    # the first; or as far apart as other powers of them are.
    limit = np.select(
        [first == 0.0, np.abs(growth) <= 1e-3, growth > 0.05, growth < -0.05],
        [0.0, first, 0.0, np.copysign(np.inf, first)],
        np.nan,
    )
    unknown = np.isnan(first) | np.isnan(later) | np.isinf(first)
    return np.where(unknown, np.nan, limit)


def settled(
    parts: Dict[Hashable, Any], parts_at: Callable, x: np.ndarray
) -> Dict[Hashable, np.ndarray]:
    """The ``parts`` of a rate at each time ``x``, those that are no number
    there (of what is without end, and what makes up for it) as their limit
    just after it (``limit_after``): of ``parts_at``, which gives them at any
    times."""
    out = {key: np.array(part, dtype=float) for key, part in parts.items()}
    for key, part in out.items():
        lost = np.isnan(part)
        if lost.any():
            part[lost] = limit_after(lambda t: parts_at(t)[key], x[lost])
    return out


def just_after_0(
    curves: Dict[Hashable, Any], importances: Callable, scale: float
) -> Dict[Hashable, float]:
    """Each node's part in its system's rate of change just after 0 (nan
    where it has no limit): of its importance there, from the nodes'
    probabilities of being down (``importances``), times its own rate, as
    either may go to 0 as the other grows."""
    t = scale * _SOON
    weights = importances({node: c.down_at(t) for node, c in curves.items()})
    return {
        node: limit(weights[node] * soon(curve, t, scale))
        for node, curve in curves.items()
    }


def soon(curve, t: np.ndarray, scale: float) -> np.ndarray:
    """``curve``'s rate of change at ``_SOON``'s times ``t``: its own, or
    its rate at 0 where it does not say."""
    own = getattr(curve, "soon", None)
    if callable(own):
        return np.asarray(own(t), dtype=float)
    return np.full(t.shape, derivative(curve, np.zeros(1), scale)[0])


def _values(curve, *points: np.ndarray) -> np.ndarray:
    """``curve``'s values at each of the ``points``, a row each, to be
    differenced down the columns: less its probability of being down where
    that is the smaller and the curve gives it, so that a change far
    smaller than 1 keeps its digits."""
    times = np.concatenate(points)
    up = np.asarray(curve.at(times)).reshape(len(points), -1)
    down_at = getattr(curve, "down_at", None)
    if down_at is None:
        return up
    down = np.asarray(down_at(times)).reshape(up.shape)
    return np.where(down.max(axis=0) < 0.5, -down, up)


def differences(
    curve, x: np.ndarray, scale: float, within: Any = np.inf
) -> np.ndarray:
    """``curve``'s rate of change at each time ``x`` by differences of its
    values (see ``derivative``).

    A curve linear on a grid (see ``curve_grids``) is differenced a grid
    step either side, which is second order between its points as at them;
    another over ``1e-6 * scale``; either no further than ``within``. The
    differences keep to the curve's pieces (``curve_breaks``): central where
    its next break either side is more than a step away, else one-sided,
    second order, on the side with more room, its points short of the next
    break. A step is never below a millionth of the grid's, so that a cluster
    of breaks just past ``x`` (the quantiles a down time's quadrature is split
    at) cannot shrink it to rounding: among them, the side is the one with
    more room before the curve may jump (``curve_jumps``). A time at a break,
    or just before it, is taken a ``hair`` from it, on its own side."""
    x = np.asarray(x, dtype=float).ravel()
    out = np.zeros(x.shape)
    if not x.size:
        return out
    step = np.full(x.shape, _RELATIVE_STEP * max(scale, 1e-300))
    for grid in curve_grids(curve):
        on = (x >= grid.start) & (x < grid.until)
        step = np.where(on, grid.step, step)
    step = np.minimum(step, within)
    reach = float(x.max() + 4.0 * step.max())
    breaks = np.unique(
        np.concatenate([[0.0], curve_breaks(curve, 0.0, reach)])
    )
    near = hair(max(float(x.max()), scale))
    after = np.searchsorted(breaks, x, side="right")
    last = breaks[after - 1]
    # (The breaks a few roundings after the last are the same instant.)
    apart = np.maximum(x, last + APART * near)
    following = np.append(breaks, np.inf)[
        np.searchsorted(breaks, apart, side="right")
    ]
    x = np.maximum(x, np.where(last > 0.0, last + near, 0.0))
    x = np.minimum(x, following - near)
    behind, ahead = x - last, following - x
    floor = 1e-6 * step
    # A difference never reaches the next break, where the curve may have
    # jumped already: its points keep a margin short of it.
    central = (behind >= 1.25 * step) & (ahead >= 1.25 * step)
    forward = ~central & (ahead >= behind)
    cramped = ~central & (0.4 * np.maximum(behind, ahead) < floor)
    if cramped.any():
        may_jump = np.sort(curve_jumps(curve, 0.0, reach))
        may_jump = np.concatenate([[0.0], may_jump, [np.inf]])
        here = x[cramped]
        after = np.searchsorted(may_jump, here, side="right")
        forward[cramped] = may_jump[after] - here >= here - may_jump[after - 1]
    backward = ~central & ~forward
    if central.any():
        h = step[central]
        low, high = _values(curve, x[central] - h, x[central] + h)
        out[central] = (high - low) / (2.0 * h)
    for side, room, sign in (
        (forward, ahead, 1.0),
        (backward, behind, -1.0),
    ):
        if not side.any():
            continue
        h = np.maximum(np.minimum(step[side], 0.4 * room[side]), floor[side])
        t = x[side]
        a0, a1, a2 = _values(curve, t, t + sign * h, t + 2.0 * sign * h)
        out[side] = sign * (-3.0 * a0 + 4.0 * a1 - a2) / (2.0 * h)
    return out


def either_side(
    curve, times: np.ndarray, near: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``curve``'s values ``near`` (a ``hair``) before and after each of
    ``times``, and whether it jumps there: changes, where it may
    (``curve_jumps``), by more than ``JUMP``, and by over twice what it does
    in as long just before and just after, as a curve that is only steep does
    not. At any other time it has one value."""
    if not times.size:
        return np.empty(0), np.empty(0), np.zeros(0, dtype=bool)
    own = np.sort(curve_jumps(curve, 0.0, float(times.max()) + near))
    first, last = np.searchsorted(own, [times - near, times + near])
    sides = np.array([-3.0, -1.0, 1.0, 3.0]) * near
    at = times + np.multiply.outer(sides, first < last)
    values = np.asarray(curve.at(np.maximum(at, 0.0).ravel()), dtype=float)
    values = values.reshape(at.shape)
    moved = np.abs(np.diff(values, axis=0))
    steep = 2.0 * np.maximum(moved[0], moved[2])
    return values[1], values[2], moved[1] > np.maximum(steep, JUMP)


def jumps(
    curves: Dict[Hashable, Any], stop: float
) -> Tuple[np.ndarray, Dict[Hashable, np.ndarray], Dict[Hashable, np.ndarray]]:
    """The times in ``(0, stop]`` at which any of ``curves`` jumps, and each
    curve's values just before and just after them. Times a few roundings
    apart are one instant, reached by two sums: the first of them."""
    near = hair(stop)
    candidates = [np.empty(0)]
    for curve in curves.values():
        candidates.append(curve_jumps(curve, 0.0, stop + near))
    times = np.unique(np.minimum(np.concatenate(candidates), stop))
    times = times[times > 0.0]
    lefts: Dict[Hashable, np.ndarray] = {}
    rights: Dict[Hashable, np.ndarray] = {}
    jumping = np.zeros(times.shape, dtype=bool)
    for node, curve in curves.items():
        lefts[node], rights[node], jumped = either_side(curve, times, near)
        jumping |= jumped
    keep: List[int] = []
    for k in np.flatnonzero(jumping):
        if not keep or times[k] - times[keep[-1]] > APART * near:
            keep.append(int(k))
    return (
        times[keep],
        {node: values[keep] for node, values in lefts.items()},
        {node: values[keep] for node, values in rights.items()},
    )


def split_jumps(
    importances: Callable[[Dict[Hashable, np.ndarray]], Dict],
    before: Dict[Hashable, np.ndarray],
    after: Dict[Hashable, np.ndarray],
) -> Dict[Hashable, np.ndarray]:
    """Each component's part in the system's jumps (see the module
    docstring): ``importances(values)`` gives every component's Birnbaum
    importance at the components' ``values`` (1-d arrays of one length),
    and ``before`` and ``after`` are the components' values either side
    of each jump."""
    nodes = list(before)
    if not nodes:
        return {}
    count = len(next(iter(before.values())))
    if count == 0:
        return {node: np.empty(0) for node in nodes}
    change = {node: after[node] - before[node] for node in nodes}
    together = np.sum([np.abs(change[node]) > JUMP for node in nodes], axis=0)
    points, weights = np.polynomial.legendre.leggauss(
        max(1, int(np.ceil(together.max() / 2.0)))
    )
    s = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    # Every jump at every point of the path, in one evaluation.
    values = {
        node: (before[node][:, None] + s[None, :] * change[node][:, None])
        .ravel()
        .clip(0.0, 1.0)
        for node in nodes
    }
    importance = importances(values)
    return {
        node: change[node]
        * (
            np.asarray(importance[node], dtype=float).reshape(count, len(s))
            @ weights
        )
        for node in nodes
    }


#: Gauss-Legendre points and weights on [-1, 1], for each piece of an
#: integral over time (see ``integral``).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
#: The relative accuracy ``integral`` refines to.
RTOL = 1e-9
#: The most pieces ``integral`` may split an integral into.
_MAX_PIECES = 1 << 16


def integral(f: Callable[[np.ndarray], np.ndarray], edges) -> np.ndarray:
    """The integrals of the columns of ``f`` (``f(t)``: one row per time)
    from ``edges[0]`` to ``edges[-1]``: each piece between ``edges`` by
    8-point Gauss-Legendre quadrature, halved while its halves' sum
    differs from it, in any column, by more than ``RTOL`` of the piece's
    share of the columns' total, and by more than that total's rounding.

    A density infinite at one of the ``edges`` (a life of shape below 1,
    where it starts) is closed in on until what is left is lost in that
    rounding, or, from an offset, until its times cannot be told from the
    offset: what it has nearer still is left out."""
    edges = np.unique(np.asarray(edges, dtype=float))
    a, b = edges[:-1], edges[1:]
    if not a.size:
        return np.zeros(np.shape(f(np.zeros(1)))[1])
    span = float(edges[-1] - edges[0])

    def pieces(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        middle, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        t = (middle[:, None] + half[:, None] * _GL_X).ravel()
        values = np.asarray(f(t), dtype=float).reshape(len(lo), len(_GL_X), -1)
        # (A time that rounds to where a density is infinite.)
        values = np.where(np.isinf(values), 0.0, values)
        return np.einsum("pgk,g->pk", values, _GL_W) * half[:, None]

    whole = pieces(a, b)
    done = np.zeros(whole.shape[1])
    while True:
        middle = 0.5 * (a + b)
        left, right = pieces(a, middle), pieces(middle, b)
        halves = left + right
        size = float(np.abs(done).sum() + np.abs(halves).sum())
        error = np.abs(halves - whole).max(axis=1)
        allowed = RTOL * (
            np.abs(halves).sum(axis=1) + size * (b - a) / max(span, 1e-300)
        )
        allowed = np.maximum(allowed, np.finfo(float).eps * size)
        finished = (error <= allowed) | (middle <= a) | (middle >= b)
        done += halves[finished].sum(axis=0)
        if finished.all() or 2 * int((~finished).sum()) > _MAX_PIECES:
            return done + halves[~finished].sum(axis=0)
        keep = ~finished
        a, b, middle = a[keep], b[keep], middle[keep]
        left, right = left[keep], right[keep]
        a, b = np.concatenate((a, middle)), np.concatenate((middle, b))
        whole = np.concatenate((left, right))
