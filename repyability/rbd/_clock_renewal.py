"""Values over time of a unit whose life is on the diagram's clock (a load
that changes with the calendar: ``_covariate_schedule.ScheduledLife``; a
duty plan that changes, with repairs that take time:
``_duty.PlannedLife``), without simulating.

What is left of such a unit's life depends on when it is put into service,
and on nothing else that went before. So the times at which units are put in
are a chain, each depending on the past through the one before it alone (a
Markov renewal process, proven in
``docs/proofs/lean/RepyabilityProofs/ClockLives.lean``), and the expected
number of failures by ``t``, ``N(t)``, follows from the expected number of
units put in by each time before, ``V``:

``N(t) = F(0, t) + integral F(s, t) dV(s)``,

``F(s, t)`` the chance that a unit put in at ``s`` has failed by ``t``. A
unit is in its repair (a time ``R``, independent of the lives) at ``t`` with
the chance

``D(t) = integral P(R > t - v) dN(v)``,

and ``V(t) = N(t) - D(t)``, the units put in after the first being those whose
repairs are over. Both are solved together, forward on the clock.

The clock is cut into cells (``_cells``): at each time the life's hazard may
jump and each time a repair of a fixed length begun then ends, so that
nothing jumps within one, and into ``CELLS`` for a typical up time at what is
in force there. In each, ``N`` and ``V`` are polynomials through their values
at its ``NODES`` (the equations hold there), the integrals are Gauss sums over
the polynomials' rates, and the few unknowns of a cell are the solution of one
small linear system. The cells are shorter where what fails changes faster:
while the first unit's chance of having failed grows from next to nothing
(``_LEAST``), and just after a change, most of all for a life that is steep at
0 (its hazard endless there), as what fails in the instants after a change is
then mostly what was put in in the instants before it. For the same reason the
units put in in a cell are summed at points that gather towards its end
(``FROM``). ``D`` is worked out from its definition at any time asked for
(split at the cells and at the repair's ``_panels``), however short the
repairs are, so its values and its integrals are of one function. Where what
the life runs under repeats, so do the cells, and what the units put in in one
do after it is worked out for one period alone.

``_demand_renewal`` solves the same equation for a unit that wears out with
demands on a plan beside its life: there a unit's survival is its life's
times the demands', which makes the sums over the units put in before
convolutions, and those the calendars it is made for need. Here it is no
product, and each pair of times has its own chance (``ClockLife.failed``).
"""

import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import _demands, _duty
from ._common import _cdf_values, _sf_values
from ._covariate_schedule import PathLife, ScheduledLife, scheduled
from ._model_utils import is_fixed_probability
from ._point_availability import (
    Atoms,
    _atoms,
    _events,
    _inverted,
    _spread_density,
    knots,
    repair_scale,
)

#: Cells for a typical up time (``_step``), at most so many in all, and at most
#: so many that are not those of a period before.
CELLS = 8
MOST_CELLS, _MOST_OWN = 10_000, 4_000
#: Over so much of the middle 80% of a life that is steep at 0.
_STEEP = 2.0
#: The first unit's chance of having failed that its first cell ends at, and
#: how many times as much it may be at the end of each cell after it.
_LEAST, _GROWS = 1e-18, 3.0
#: A new unit's chance of failing goes as less than this power of its age, for
#: a life steep at 0.
_STEEPLY = 0.95
#: The cells after a change, for a life steep at 0: from where a new unit's
#: chance of failing is this share of what it is over a whole cell, each so
#: many times as long as the one before.
_SOON, _RATIO = 1e-4, 3.0
#: How many such cells there are for any other life, after a change before a
#: cell longer than this share of one for its up time.
_NEAR, _SHORT = 2, 0.3
#: The shares of the repairs over by the ends of the cells after a change, if
#: so many of the units that go back in fail again within the longest of them.
_DONE = np.array([0.02, 0.2, 0.5, 0.8, 0.98])
_AGAIN = 3e-3
#: How many repairs one after another are followed, for a life steep at 0,
#: from a change and from 0 (after so many, their ends are spread out).
_NEXT, _FIRST = 2, 4
#: Times closer than this share of them are one end of a cell.
_APART = 1e-9
#: Cells whose units are sent on together (it changes no value).
_TOGETHER = 32
#: The most numbers kept of the cells of a period, for those a period later.
_KEPT = 5e7

#: The points of a cell (as shares of it) at which the equations hold:
#: Chebyshev's, but for its start, from which what is in it is counted.
NODES = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, 5) / 4))
_POWERS = np.arange(1, 5)
#: The coefficients of ``u, u^2, ...`` from the rises to each of ``NODES``.
_COEFFICIENTS = np.linalg.inv(NODES[:, None] ** _POWERS)


def _gauss(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """The ``n``-point Gauss-Legendre rule on (0, 1)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _slopes(u: np.ndarray) -> np.ndarray:
    """The rate (per cell) at each share ``u`` of a cell, as the weights of
    the rises to each of ``NODES`` (on a last axis)."""
    return (_POWERS * u[..., None] ** (_POWERS - 1)) @ _COEFFICIENTS


#: Where in a cell the units put in it are taken from, gathering towards its
#: end, and how many are put in at each, from the rises of ``V``; and the same
#: for those put in before each of ``NODES``.
_at, _w = _gauss(8)
FROM, _w = 1.0 - _at**5, 5.0 * _at**4 * _w
_SENT = _w[:, None] * _slopes(FROM)
_BEFORE = NODES[:, None] * FROM
_SENT_BEFORE = (NODES[:, None] * _w)[..., None] * _slopes(_BEFORE)
#: The rule for the repairs under way, on each piece.
_X, _W = _gauss(5)


class Unfollowed(Exception):
    """Why a unit's life on the clock is not followed, in words."""


def _quantiles(law, *p: float) -> np.ndarray:
    """The ages by which these shares of the units of a life with the
    ``law`` fail."""
    if hasattr(law, "qf"):
        return np.ravel(law.qf(np.array(p)))
    return _inverted(law.sf, 1.0 - np.array(p))


def _step(law) -> float:
    """The cells' length, in units of its age, for units whose life has the
    ``law``: a share of its typical up time, or of its middle 80% if it is
    steep at 0 and that is more; inf for one that never fails."""
    from ._curves import _steep_scale, _up_scale

    scale = _up_scale(law, None)
    if not (np.isfinite(scale) and scale > 0.0):
        return math.inf
    return max(scale, _steep_scale(law) / _STEEP) / CELLS


def _power(law) -> float:
    """The power of its age that a new unit's chance of failing goes as,
    from the first of its failures on."""
    first, few, more = _quantiles(law, 1e-15, 1e-3, 1e-2)
    if not first < few < more < math.inf:
        return math.inf
    return math.log(10.0) / math.log((more - first) / (few - first))


def _reached(life, chances: np.ndarray, stop: float) -> np.ndarray:
    """The first time by which a unit put in at 0 has failed with each of
    ``chances`` (in order; ``stop``, if it has not by then): by bisection
    on the numbers' bits, which are in their order."""
    before = np.zeros(chances.size, dtype=np.int64)
    by = np.full(chances.size, stop).view(np.int64)
    while np.any(by - before > 1):
        middle = before + (by - before) // 2
        over = life.failed(np.zeros(1), middle.view(float))[0] >= chances
        before, by = np.where(over, before, middle), np.where(over, middle, by)
    return by.view(float)


def _begins(life) -> float:
    """How far a unit asked about at 0 alone is followed: a typical life at
    what is in force there (any time, for one that then never fails)."""
    laws, which, pace = life.laws(np.zeros(1))
    found = _step(laws[which[0]]) / (float(pace[0]) or 1.0)
    return found if found < math.inf else 1.0


def _next_to(times: np.ndarray, stop: float, cycle) -> np.ndarray:
    """How near another may be to each of ``times`` for the two to be one:
    in every period after the first as at ``stop``, so that all are alike."""
    if cycle is None:
        return _APART * times
    return _APART * np.where(times < cycle, times, stop)


def _apart(times: np.ndarray, stop: float, cycle) -> np.ndarray:
    """``times``, in order, but for those that are next to one before."""
    times = np.unique(times)
    near = _next_to(times, stop, cycle)
    return times[np.diff(times, prepend=-np.inf) > near]


def _ended(times: np.ndarray, lengths: List[float], many: int) -> np.ndarray:
    """``times``, and when up to ``many`` repairs from each, one after
    another and each of one of ``lengths``, end."""
    found = [times]
    for _ in range(many):
        found.append(np.ravel(np.add.outer(found[-1], lengths)))
    return np.concatenate(found)


def _cuts(life, lengths: List[float], stop: float, cycle) -> np.ndarray:
    """The times, from 0, at which the rate of failing may jump, or turn: as
    the life changes, and as a repair begun then of one of ``lengths`` ends;
    and as the few after it do, for a life steep at 0 (many units of which
    fail as soon as they are put back in)."""
    changes = np.append(0.0, life.changes(stop))
    if cycle is not None:
        changes = np.append(changes, cycle * np.arange(1, stop / cycle))
    steep = _power(life.laws(np.zeros(1))[0][0]) < _STEEPLY
    found = np.append(
        _ended(changes, lengths, _NEXT if steep else 1),
        _ended(np.zeros(1), lengths, _FIRST if steep else 1),
    )
    return _apart(found[found < stop * (1.0 - _APART)], stop, cycle)


def _close(times: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Whether each of ``times``, in order, is nearer than ``width`` to the
    one before it or after it (what is between them needs no cell of its own,
    otherwise)."""
    gaps = np.diff(times, prepend=-np.inf, append=np.inf)
    return np.minimum(gaps[..., :-1], gaps[..., 1:]) < width


def _cells(
    life, repair, cuts: np.ndarray, stop: float, cycle
) -> Tuple[np.ndarray, float]:
    """The cells' ends, from 0 to ``stop``, and the least power that a new
    unit's chance of failing goes as (see the module's docstring)."""
    # The stretches between the times at which what it runs under changes.
    starts = _apart(np.append(cuts, life.bends(stop)), stop, cycle)
    ends = np.append(starts[1:], stop)
    length = ends - starts
    laws, which, pace = life.laws(
        np.concatenate([starts + 1e-6 * length, ends - 1e-6 * length])
    )
    with np.errstate(divide="ignore"):
        steps, soonest = (
            np.min(np.reshape(of[which] / pace, (2, -1)), axis=0)
            for of in (
                np.array([_step(law) for law in laws]),
                np.array([_quantiles(law, _AGAIN)[0] for law in laws]),
            )
        )
    many = np.ceil(length / np.minimum(steps, stop / CELLS) - _APART)
    if many.sum() > MOST_CELLS:
        raise Unfollowed(_TOO_MANY)
    widths = length / many
    inside = [
        start + width * np.arange(n)
        for start, width, n in zip(starts, widths, many)
    ]
    # As the first unit fails: no cell with much more of its chance than the
    # one before it, or that leaves much less of it, nor much longer; where
    # that is shorter than those above.
    rising = _LEAST * _GROWS ** np.arange(math.log(0.1 / _LEAST, _GROWS))
    falling = -np.expm1(-np.arange(1.0, 30.0))
    chances = np.concatenate([[5e-324], rising, falling])
    if not (life.clock or isinstance(life, _duty.PlannedLife)):
        # (And of the chance it would have were its covariates always those
        # there: its hazard may be next to nothing after it was not.)
        ages = np.array([_quantiles(law, *chances[1:]) for law in laws])
        ages = np.minimum(ages, 2.0 * stop)[which[: starts.size]]
        here = (ages > starts[:, None]) & (ages < ends[:, None])
        inside.append(ages[here & _close(ages, widths[:, None])])
    at = _reached(life, chances, stop)
    origin, since = at[0], at[1:] - at[0]
    first = [at if origin > 1e-3 * at[1] else at[1:]]
    for a, b in zip(since[:-1], since[1:]):
        if a > 0.0:
            first.append(origin + _doubling(a, b))
    at = np.unique(np.concatenate(first))
    here = np.searchsorted(starts, at, side="right") - 1
    inside.append(at[_close(at, widths[here])])
    # After each cut, of the length of the cells there (but where that is
    # short already): as units put in then start to fail, at once if they are
    # steep at 0; and as the repairs begun then end, if so many of the units
    # fail again by then as to show.
    here = np.searchsorted(starts, cuts, side="right") - 1
    power, few = min(_power(law) for law in laws), _NEAR
    some = widths[here] > _SHORT * steps[here]
    if power < _STEEPLY:
        few = math.ceil(math.log(_SOON) / -power / math.log(_RATIO))
        some[:] = True
    shares = _RATIO ** -np.arange(1.0, few + 1)
    inside.append(np.outer(widths[here[some]], shares) + cuts[some, None])
    done = knots(repair)
    if done.size:
        over = _cdf_values(repair, done)
        done = done[np.searchsorted(over, _DONE * over[-1])]
        show = done[-1] > soonest[here, None]
        show = show & _close(np.append(0.0, done), widths[here, None])[:, 1:]
        inside.append((cuts[:, None] + done)[show])
    # (The cuts themselves, not what rounding puts next to them.)
    fixed = np.append(cuts, stop)
    found = np.concatenate([np.ravel(times) for times in inside])
    found = found[(found > 0.0) & (found < stop)]
    after = np.searchsorted(fixed, found)
    near = np.minimum(found - fixed[after - 1], fixed[after] - found)
    found = found[near > _next_to(found, stop, cycle)]
    edges = _apart(np.append(fixed, found), stop, cycle)
    if edges.size > MOST_CELLS:
        raise Unfollowed(_TOO_MANY)
    return edges, power


#: Why a window is not followed.
_TOO_MANY = (
    "it would be followed in too many steps over so long a window (ask for a "
    "shorter one)"
)


def _doubling(a: float, b: float) -> np.ndarray:
    """Times between ``a`` and ``b``, each at most twice the one before."""
    n = max(math.ceil(math.log2(b / a)), 1)
    return a * (b / a) ** (np.arange(1, n) / n)


def _panels(sf: Callable, splits: np.ndarray, atoms: list, stop: float):
    """The times that part a repair (survival function ``sf``, quantiles
    ``splits``) into pieces over which it ends as a smooth function does, in
    order from 0, to where next to none is left (or ``stop``)."""
    times = np.unique(splits[(splits > 0.0) & np.isfinite(splits)])
    kept, last, left = [0.0], 0.0, 1.0
    for time, now in zip(times, sf(times)):
        if not last or left - now > 0.12 or now < left / 4 or time > 3 * last:
            if left < 0.3:  # (its tail, whose quantiles are far apart)
                kept.extend(_doubling(last, time))
            kept.append(time)
            last, left = time, now
    if times.size:
        kept.append(times[-1])
    end = kept[-1]
    if float(sf(np.array([end]))[0]) > 1e-12:  # (some never end)
        while end < stop:
            end = 2.0 * end if end > 0.0 else stop
            kept.append(end)
    found = np.unique(kept + [at for at, _ in atoms])
    return np.append(found[found < stop], min(found[-1], stop))


class ClockCurve:
    """A unit's point availability and events, from new at 0 to ``stop``:
    its ``life`` on the diagram's clock (a ``ClockLife``), repaired as new
    in a time with model ``repair`` (see the module's docstring). Raise
    ``Unfollowed`` for a life or a window that is not followed so."""

    settle = np.inf
    period = None

    def __init__(self, life, repair, stop: float):
        self.life = life
        self.repair = repair
        stop = float(stop) or _begins(life)
        why = life.unfollowed(stop)
        if why is not None:
            raise Unfollowed(why)
        cycle = life.cycle
        if cycle is not None:
            # (Whole periods, whose cells are then alike.)
            if stop < 3.0 * cycle:
                cycle = None
            else:
                stop = cycle * math.ceil(stop / cycle)
        splits = knots(repair)

        def over(s: np.ndarray) -> np.ndarray:
            return _cdf_values(repair, s)

        #: The lengths that some repairs are of exactly, with their chances,
        #: and how fast the others end.
        self.exact = _atoms(over, splits, stop)
        self._ending = _spread_density(over, None, splits, stop)
        scale = repair_scale(self._under, splits)
        self.panels = _panels(self._under, splits, self.exact, stop)
        #: No repair kept is longer.
        self.reach = float(self.panels[-1])
        lengths = [at for at, _ in self.exact]
        if scale.ends is not None:
            lengths.append(scale.ends)
        cuts = _cuts(life, lengths, stop, cycle)
        self.edges, self.power = _cells(life, repair, cuts, stop, cycle)
        self.widths = np.diff(self.edges)
        self._solve(cycle)

    def _under(self, s: np.ndarray) -> np.ndarray:
        """The chance that a repair takes longer than ``s``."""
        return _sf_values(self.repair.sf, np.asarray(s, dtype=float))

    # -- the equations, cell by cell ----------------------------------------

    def _solve(self, cycle: Optional[float]) -> None:
        edges, n = self.edges, self.widths.size
        at = edges[:-1, None] + self.widths[:, None] * NODES
        at[:, -1] = edges[1:]
        #: The failures by the start of each cell (and the end), and the
        #: coefficients of their rise in it.
        self.failures = np.zeros(n + 1)
        self.rises = np.zeros((n, NODES.size))
        # The failures by each point of the first unit, and of those put in
        # in the cells done so far.
        gone = self.life.failed(np.zeros(1), at.ravel()).reshape(at.shape)
        same = np.eye(NODES.size)
        down = 0.0
        first, repeat = self._repeats(cycle)
        if min(first + repeat, n) > _MOST_OWN:
            raise Unfollowed(_TOO_MANY)
        kept: Dict[int, tuple] = {}
        for c in range(n):
            # (The cells that repeat take what is kept of the first such.)
            twin = c if c < first + repeat else first + (c - first) % repeat
            if twin not in kept:
                kept = {k: found for k, found in kept.items() if k >= first}
                kept.update(self._sent(twin, at))
            within, sent = kept[twin]
            earlier, own = self._under_way(at[c], c)
            # The rises in the cell of N and of V, to each of its points:
            # N's are ``gone``'s and what fails of V's, and V's are N's but
            # for those still in their repairs, less those let go since the
            # cell's start.
            back, over = same - own, down - earlier
            rises = np.linalg.solve(
                same - within @ back,
                gone[c] - self.failures[c] + within @ over,
            )
            put_in = back @ rises + over
            down = float(earlier[-1] + own[-1] @ rises)
            self.failures[c + 1] = self.failures[c] + rises[-1]
            self.rises[c] = _COEFFICIENTS @ rises
            # And on, those put in in it, to the cells after it.
            sent = sent[:, : n - c - 1]
            to = c + 1 + sent.shape[1]
            gone[c + 1 : to] += np.tensordot(_SENT @ put_in, sent, 1)
            gone[to:] += put_in[-1]

    def _repeats(self, cycle: Optional[float]) -> Tuple[int, int]:
        """The first cell from which on the cells of each ``cycle`` are those
        of the one before, and how many it has; or the number of cells and
        any, where they are not."""
        edges, n = self.edges, self.widths.size
        if cycle is None:
            return n, 1
        many = n - int(np.searchsorted(edges, edges[-1] - 1.5 * cycle))
        many -= n - int(np.searchsorted(edges, edges[-1] - 0.5 * cycle))
        off = np.abs(edges[many:] - edges[: n + 1 - many] - cycle)
        ends = np.append(self.widths, self.widths[-1])[many:]
        other = np.flatnonzero(off > 1e-6 * ends + 1e-15 * edges[-1])
        first = int(other[-1]) + 1 if other.size else 0
        if many * (n - first) * FROM.size * NODES.size > _KEPT:
            return n, 1
        return first, many

    def _sent(self, c: int, at: np.ndarray) -> Dict[int, tuple]:
        """For ``c`` and the ``_TOGETHER`` cells from it: how many of the
        units put in in it have failed by each of its own points, from the
        rises of ``V`` to them; and the chance that one put in at each of
        ``FROM`` in it has by each point of each cell after it, up to the one
        by whose start all of them have."""
        cells = np.arange(c, min(c + _TOGETHER, at.shape[0]))
        starts, widths = self.edges[cells, None], self.widths[cells, None]
        before = (starts + widths * _BEFORE.ravel()).reshape(-1)
        since = (starts + widths * FROM).ravel()
        failed = self.life.failed
        own = failed(before, at[cells].ravel())
        own = own.reshape(cells.size, NODES.size, FROM.size, cells.size, -1)
        ends = self.edges[c + 2 :]
        some = ends.size
        if some:
            over = np.min(failed(since, ends), axis=0)
            some = min(int(np.sum(over < 1.0)) + 1, some)
        after = np.empty((cells.size, FROM.size, some, NODES.size))
        if some:
            to = at[c + 1 : c + 1 + some].ravel()
            after = failed(since, to).reshape(after.shape)
        found = {}
        for k, cell in enumerate(cells.tolist()):
            pairs = np.einsum("imi,imj->ij", own[k, :, :, k], _SENT_BEFORE)
            found[cell] = pairs, after[k, :, k:]
        return found

    # -- the repairs under way ----------------------------------------------

    def _pieces(self, x: np.ndarray, start, stop, left: Callable) -> tuple:
        """The points at which to take the failures between ``start`` and
        ``stop`` for each time of ``x`` (a row each), of which ``left`` of
        how long ago each was is counted, the cell of each, and how much the
        failures' rate at it counts: Gauss points on pieces that end at the
        cells' ends and at the repairs' ``panels`` before ``x``."""
        until = np.minimum(x, stop)
        since = np.minimum(np.maximum(start, x - self.reach), until)
        edges = self.edges
        first = np.searchsorted(edges, since.min(), side="right")
        last = max(np.searchsorted(edges, until.max(), side="left"), first)
        inside = np.broadcast_to(edges[first:last], (x.size, last - first))
        ends = np.concatenate([inside, x[:, None] - self.panels], axis=1)
        ends = np.sort(np.clip(ends, since[:, None], until[:, None]), axis=1)
        width = np.diff(ends, axis=1)[..., None]
        points = ends[:, :-1, None] + width * _X
        middle = 0.5 * (ends[:, :-1] + ends[:, 1:])
        cells = np.searchsorted(edges, middle, side="right") - 1
        cells = np.clip(cells, 0, self.widths.size - 1)[..., None]
        ago = left((x[:, None, None] - points).ravel())
        return points, cells, width * _W * ago.reshape(points.shape)

    def _under_way(self, x: np.ndarray, c: int) -> tuple:
        """At each point ``x`` of cell ``c``, the chance of being in the
        repair of a failure in the cells before it, and of one in it, from
        the rises of the failures to its points."""
        start, width = self.edges[c], self.widths[c]
        ends = self.edges[c + 1]
        points, _, weight = self._pieces(x, start, ends, self._under)
        slopes = _slopes((points - start) / width) / width
        own = np.einsum("ipm,ipmj->ij", weight, slopes)
        if not c:
            return np.zeros(x.size), own
        points, cells, weight = self._pieces(x, 0.0, start, self._under)
        return np.sum(weight * self._rate(points, cells), axis=(1, 2)), own

    def _rate(self, x, cells, order: int = 0) -> np.ndarray:
        """The failures per unit of time at ``x``, in its cells, or (of
        ``order`` 1) how fast that changes."""
        width = self.widths[cells]
        u = (x - self.edges[cells]) / width
        rises = self.rises[cells] * _POWERS
        if order:
            rises, width = rises[..., 1:] * _POWERS[:-1], width**2
        out = rises[..., -1]
        for j in range(rises.shape[-1] - 2, -1, -1):
            out = rises[..., j] + u * out
        return out / width

    # -- the curve ----------------------------------------------------------

    def down_at(self, x) -> np.ndarray:
        """Its probability of being down (in a repair) at each ``x``."""
        x = np.asarray(x, dtype=float)
        out = np.zeros(x.size)
        if self.reach > 0.0 and x.size:
            order = np.argsort(x, axis=None, kind="stable")
            for some in np.array_split(order, 1 + x.size // 128):
                points, cells, weight = self._pieces(
                    x.ravel()[some], 0.0, np.inf, self._under
                )
                rate = self._rate(points, cells)
                out[some] = np.sum(weight * rate, axis=(1, 2))
        return np.clip(out, 0.0, 1.0).reshape(x.shape)

    failed_at = down_at

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Its failures per unit of time just after each ``x``."""
        x = np.asarray(x, dtype=float)
        out = self._rate(x, self._cell(x))
        return np.where(x < self.edges[1], self._first_rate(x), out)

    def _cell(self, x: np.ndarray) -> np.ndarray:
        """The cell that each ``x`` is in, or starts."""
        cells = np.searchsorted(self.edges, x, side="right") - 1
        return np.clip(cells, 0, self.widths.size - 1)

    def _first_rate(self, x: np.ndarray) -> np.ndarray:
        """The first unit's failures per unit of time at each ``x`` in the
        first cell: next to none have failed by then, as a power of the
        time."""
        least = self.edges[1] * 1e-40
        t = np.append(0.5, 1.0) * np.maximum(x, least)[..., None]
        half, by = np.moveaxis(
            self.life.failed(np.zeros(1), t.ravel()).reshape(t.shape), -1, 0
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            power = np.log2(by / half)
            rate = np.where(half > 0.0, power * by / t[..., 1], 0.0)
        # (At 0 it is 0 or endless, if it goes there or grows without end.)
        ends = np.select(
            [power < 1 - 1e-6, power > 1 + 1e-6], [np.inf, 0.0], rate
        )
        return np.where(x > 0.0, rate, ends)

    def soon(self, t: np.ndarray) -> np.ndarray:
        """The rate of change of its chance of being up at each ``t``, so
        soon after 0 that nothing is back."""
        return -float(self._under(np.zeros(1))[0]) * self._first_rate(t)

    def derivative(self, x: np.ndarray, scale: float) -> np.ndarray:
        """The rate of change of its chance of being up just after each
        ``x``: less that of ``down_at``'s integral. The failures of its later
        half count as the integral by parts, of the repairs still under way
        and how the failures' rate changes in each cell and from one to the
        next (as repairs may end at any rate at first); those of its earlier
        half at the rate at which their repairs end."""
        x = np.asarray(x, dtype=float)
        starts = np.arange(self.widths.size)
        jumps = self._rate(self.edges[:-1], starts)
        jumps[1:] -= self._rate(self.edges[1:-1], starts[:-1])
        out = np.zeros(x.size)
        for some in np.array_split(np.arange(x.size), 1 + x.size // 128):
            t = x.ravel()[some]
            half = 0.5 * t
            low = np.searchsorted(self.edges, np.min(half), side="right")
            high = np.searchsorted(self.edges, np.max(t), side="right")
            high = min(int(high), starts.size)
            ends = self.edges[low:high]
            ago = np.maximum(t[:, None] - ends, 0.0)
            counted = (ends > half[:, None]) & (ends <= t[:, None])
            total = np.where(counted, self._under(ago), 0.0) @ jumps[low:high]
            total += self._under(t - half) * self._rate(half, self._cell(half))
            points, cells, weight = self._pieces(t, half, t, self._under)
            total += np.sum(weight * self._rate(points, cells, 1), axis=(1, 2))
            points, cells, weight = self._pieces(t, 0.0, half, self._ending)
            total -= np.sum(weight * self._rate(points, cells), axis=(1, 2))
            for at, chance in self.exact:
                begun = np.maximum(t - at, 0.0)
                ending = chance * self._rate(begun, self._cell(begun))
                total -= np.where((t >= at) & (begun <= half), ending, 0.0)
            out[some] = total
        return -out.reshape(x.shape)

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The expected failures before each ``x``, each a repair."""
        x = np.asarray(x, dtype=float)
        cells = self._cell(x)
        u = np.clip((x - self.edges[cells]) / self.widths[cells], 0.0, 1.0)
        rise = np.sum(self.rises[cells] * u[..., None] ** _POWERS, axis=-1)
        return _events(self.failures[cells] + rise)

    def atoms(self, stop: float) -> Atoms:
        return Atoms.none()

    def knots(self, start: float, stop: float) -> np.ndarray:
        """The cells' ends in ``[start, stop]``, and those two."""
        out = np.append(self.edges, (start, stop))
        return np.unique(out[(out >= start) & (out <= stop)])

    def may_jump(self, start: float, stop: float) -> np.ndarray:
        """Its chances jump nowhere."""
        return np.empty(0)


#: How the values over time are found (an analysis route's phrase).
HOW = (
    "a renewal equation in the time each unit is put into service, as its "
    "life depends on it, solved forward on the diagram's clock"
)


def on_its_clock(rbd, node) -> bool:
    """Whether the life of a component of ``rbd`` is on the diagram's clock
    (under a covariate schedule or path, or on a duty plan that changes) in
    a way that its values over time are to be found here: but for a unit
    that its duty plan only time-changes (``_duty.time_change_blocker``),
    and one called on at set times (``_demands``)."""
    life = scheduled(rbd.components[node])
    if isinstance(life, _duty.PlannedLife):
        return _duty.time_change_blocker(rbd, node) is not None
    return isinstance(life, (ScheduledLife, PathLife))


def blocker(rbd, node) -> Optional[str]:
    """Why the values over time from new of a component of ``rbd`` that is
    ``on_its_clock`` are not ``ClockCurve``'s, in words; None when they are:
    it is repaired as new, with no task, tests, maintenance group or
    shutdown, and its life is one that is followed."""
    if node in rbd._imperfect:
        return "it is repaired imperfectly"
    why = _demands.over_time_blocker(rbd, node)
    if why is not None:
        return why
    component = rbd.components[node]
    life, repair = component.reliability, component.time_to_replace
    if is_fixed_probability(repair):
        return "its repair is a probability, not a time"
    if getattr(repair, "is_simulated", False):
        return "its repair time is one that only simulations take"
    return life.unfollowed()


def refusal(rbd, node, why: str) -> NotImplementedError:
    """The refusal of a component whose values over time are not
    ``ClockCurve``'s (see ``blocker``), for the reason ``why``."""
    life = rbd.components[node].reliability
    if isinstance(life, _duty.PlannedLife):
        # (Nor are they its operating time's.)
        also = _duty.time_change_blocker(rbd, node)
        if also is not None and also != why:
            why = f"{why}, and {also}"
    return NotImplementedError(f"{life._no_reliability()} Here, {why}.")


def on_clock(rbd) -> bool:
    """Whether a component of ``rbd`` has a life on the diagram's clock
    whose values over time only the simulations take (see
    ``on_its_clock``)."""
    return any(
        on_its_clock(rbd, node) and blocker(rbd, node) is not None
        for node in rbd.components
    )


def clock_curve(rbd, node, horizon: float, start=None) -> ClockCurve:
    """The curve to ``horizon`` of a component that is ``on_its_clock``;
    refuse one that is not new at 0, or whose values over time are not its
    (``blocker``)."""
    component = rbd.components[node]
    life = component.reliability
    why = blocker(rbd, node)
    if why is None and start is not None and not start.new:
        why = "it is not new at 0 (its state)"
    if why is None:
        try:
            return ClockCurve(life, component.time_to_replace, horizon)
        except Unfollowed as found:
            why = str(found)
    raise refusal(rbd, node, why)
