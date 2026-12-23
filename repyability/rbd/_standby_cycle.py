"""The long-run values of a cold standby pair with general lives and
repairs (#629, step 1): ``units=2``, ``k=1``, a spare that does not age
(``dormancy_factor`` 0) and switches in surely, and one repair at a time
(``repair_crews`` 1 among the pair's units; both repaired at once is
``_standby_both``).

**The cycle.** The pair regenerates each time a unit fails while the
other is ready: the ready one is switched in, as new (a cold spare does
not age), and the failed one starts its repair, at once. From there,
with ``X`` the operating unit's life (``F``) and ``R`` the other's
repair (``G``):

- ``R < X``: the repaired unit waits; at ``X`` the operating one fails
  with it ready, and the cycle ends after ``X``, up throughout;
- ``R >= X``: the pair is down from ``X`` while the failed unit waits
  for the one crew; at ``R`` the repaired unit operates, as new, and the
  crew starts the other's repair, the cycle's end after ``R``, down
  ``R - X``.

So a cycle lasts ``max(X, R)``, ``E = int (1 - F G)``, with ``E[(R -
X)+] = int F (1 - G)`` of it down and one system failure if ``R >= X``,
``P = int (1 - G) dF``; and one unit's repair in each. By the renewal
reward theorem the long-run unavailability is ``E[(R - X)+] / E``, the
failure frequency ``P / E`` and the units' repairs ``1 / E`` per unit
time. With exponential lives and repairs this is the group's Markov
chain with one crew (``_standby_chain``), which checks it.

The integrals are worked out by ``_mean_lifetime``'s Gauss-Kronrod
halving, on pieces between the models' quantiles, to a relative
``RTOL`` (``_integral``); the down time is integrated as itself, not as
one less the up time, so a small unavailability keeps its digits. A
unit dead on arrival fails as it is put to work: the life's CDF is
above 0 at 0, where its density says nothing, and an integral against
the density takes the CDF itself up to the first quantile.

**A switch that can fail** (``switching_probability`` ``p`` below 1).
When the operating unit fails with the other ready, the switch onto it
works with probability ``p``; if it does not, the pair is down while the
failed unit is repaired, which then operates again, as new, with the
spare still waiting. So the pair has a second state it starts afresh
in, a unit starting to operate with the other *ready*: from it, after
``X``, the switch works (the cycle above begins) or the pair is down
``R`` and is in that state again. A cycle that ends with the other unit
ready (``R < X``) ends likewise with a switch. The long-run values are
the two states' sums weighted by how often each is entered (``p`` to
``(1 - p) P(R < X)``); with ``p = 0`` the spare is never used, and the
pair is one unit. ``switched`` gives what a failed switch adds until
the pair is back at the cycle's start, which ``_standby_both`` adds to
its own equation.

**Over time, from new** (#629, step 2; ``over_time``, a ``PairCurve``).
Both units are ready at 0: the first operates, and the pair first
regenerates when it fails, at ``X`` (``F``). From a regeneration at 0 a
cycle ends before ``s`` with probability ``F(s) G(s)``, and within it
the pair is down at ``s`` if ``X <= s < R``, ``K(s) = F(s) (1 - G(s))``;
it fails (at ``X``, if ``R > X``) by ``s`` with the measure ``(1 - G)
dF``, and a unit fails at ``X``. So with ``u`` the regenerations'
renewal measure from new, ``u = F * (delta_0 + FG + FG * FG + ...)``,
the pair is down at ``t`` with probability ``(u * K)(t)``, has failed
``(u * (1 - G) dF)(t)`` times by then, and its units ``F(t) + (u *
F)(t)`` times. These are worked out on a grid as a unit's are
(``_point_availability``): each distribution a measure on the grid's
points that keeps every cell's mass and mean, the renewals by inverting
the power series ``1 - c`` of the cycle's, and the down periods spread
back over hat functions and integrated against ``K`` exactly, so a
repair far shorter than a step costs nothing. The error falls as the
square of the step, so the values on two grids, one of half the other's
step, are extrapolated at the coarser one's points (the curve is linear
between them).

Within the first steps the curve bends: failures start from nothing, and
after a unit dead on arrival the pair is back within a repair. So what
happens at 0 is kept off the grid (``Pair``: the failures there, and the
chance of being down in the repair of a unit dead at 0, both known at any
time), and the rest is followed on finer and finer grids near 0 until
one more changes nothing (``follow_early``).

With a switch that can fail the pair has two states it starts afresh in
(see above), ``A``, a unit starting to operate as the other starts its
repair, and ``S``, one starting with the other ready, which is where it
is at 0. From ``S`` the unit's life ends with the switch working (``A``,
at ``X``) or not (down for a repair, then ``S``, at ``X + R``); from
``A`` the cycle ends in ``A`` at ``R`` if the repair outlasts the life,
and otherwise at ``X`` with the other unit ready, as from ``S``. So the
two states' renewal measures solve a pair of renewal equations, whose
power series are inverted together, and the pair is down at ``t`` with
each state's measure against the down periods that follow it: a cycle's
own, and the repair after each failed switch.
"""

import math
from functools import partial
from typing import Dict, NamedTuple, Optional

import numpy as np

from repyability.rbd import _point_availability as _grid
from repyability.rbd._mean_lifetime import (
    _FAR,
    RTOL,
    _integrate,
    model_knots,
)
from repyability.rbd._standby_chain import StandbyLongRun

#: The integrals' pieces a decade, at least.
_PER_DECADE = 2
#: The early grids of a curve (see ``follow_early``).
_EARLY_RTOL = 1e-4
_EARLY_ATOL = 1e-15
_EARLY_GRIDS = 16


def why_not(arrangement) -> Optional[str]:
    """Why a standby group is no pair, one needed, whose long-run values
    are worked out by its cycle (see the module's notes), by
    ``_standby_both`` with both units repaired at once, or by
    ``_standby_warm`` with a spare that ages; or None."""
    if arrangement.rates is not None:
        return "it is not a standby group (its units operate together)"
    if arrangement.units != 2 or arrangement.k != 1:
        return (
            f"it has {arrangement.units} units, {arrangement.k} needed, and "
            "they are worked out for a pair, one needed, alone"
        )
    return None


def _values(model, x, name: str) -> np.ndarray:
    return np.ravel(getattr(model, name)(np.asarray(x, dtype=float)))


def _integral(integrand, *models, first=None) -> float:
    """``int_0^inf integrand`` (made of the ``models``' functions, none of
    it negative, and falling past the last of their knots) by
    ``_mean_lifetime._integrate``: on pieces between the knots, two a
    decade or more, so that none is so wide that a rapid fall at its start
    goes unseen, and past the last on pieces that double, until one adds
    nothing. A density may rise without end towards 0: ``first`` then
    gives the integral up to a time, the first knot."""
    cuts = np.unique(np.concatenate([model_knots(m) for m in models]))
    start, end = float(cuts[0]), float(cuts[-1])
    decades = math.log10(end / start)
    filler = np.geomspace(start, end, 2 + int(_PER_DECADE * decades))
    pieces = np.unique([*cuts, *filler])
    if first is None:
        total = _integrate(integrand, np.append(0.0, pieces))
    else:
        total = float(first(start)[0]) + _integrate(integrand, pieces)
    more = math.inf
    while more > RTOL * total and end < _FAR:
        more = _integrate(integrand, np.array([end, 2.0 * end]))
        total, end = total + more, 2.0 * end
    return total


def mean_time(model) -> float:
    """A model's mean time, the integral of its survival function."""
    return _integral(lambda t: _values(model, t, "sf"), model)


def unswitched(life, repair) -> StandbyLongRun:
    """The long-run values of a pair whose switch never works: one unit,
    up for a life and down for a repair in turn (its spare is never
    used)."""
    up, down = mean_time(life), mean_time(repair)
    return StandbyLongRun(
        availability=up / (up + down),
        failure_frequency=1.0 / (up + down),
        unit_failure_frequency=1.0 / (up + down),
        unavailability=down / (up + down),
    )


def switched(repair, switching: float) -> np.ndarray:
    """What a failed switch adds, on average, until a switch next works
    (``switching`` above 0): the units' failures, the down time and the
    system's failures. The pair is down for a repair, and then each life
    of the unit ends with a switch that works, or with another repair:
    ``1 / switching`` lives, each a unit's failure, and as many failures
    of the system and repairs down, this one included."""
    return np.array([1.0, mean_time(repair), 1.0]) / switching


def long_run(life, repair, switching: float = 1.0) -> StandbyLongRun:
    """The long-run values of a cold standby pair with one repair at a
    time, lives ``life`` and repairs ``repair`` (any models with ``ff``,
    ``sf`` and a density ``df``), whose switch works with probability
    ``switching``."""
    if switching <= 0.0:
        return unswitched(life, repair)

    F, S, f = (partial(_values, life, name=n) for n in ("ff", "sf", "df"))
    G, Gbar = (partial(_values, repair, name=n) for n in ("ff", "sf"))
    # 1 - F G = S + F Gbar (each term kept, for their digits).
    cycle = _integral(lambda t: S(t) + F(t) * Gbar(t), life, repair)
    down = _integral(lambda t: F(t) * Gbar(t), life, repair)
    # Up to the first knot nearly no repair ends: it fails in one if at all.
    fails = _integral(lambda t: f(t) * Gbar(t), life, repair, first=F)
    units = 1.0
    if switching < 1.0:
        # A cycle that ends with the other unit ready, and a switch that
        # fails: what follows until a switch works. The lives in it add
        # their own length to the cycle.
        ready = _integral(
            lambda t: f(t) * G(t), life, repair, first=lambda t: F(t) * G(t)
        )
        more_units, more_down, more_fails = (
            (1.0 - switching) * ready * switched(repair, switching)
        )
        cycle += mean_time(life) * more_units + more_down
        down += more_down
        fails += more_fails
        units += more_units
    unavailability = down / cycle
    return StandbyLongRun(
        availability=1.0 - unavailability,
        failure_frequency=fails / cycle,
        unit_failure_frequency=units / cycle,
        unavailability=unavailability,
    )


class Cycle(NamedTuple):
    """What follows a switch that works, from the start of its unit and of
    the other's repair, as measures on a grid (see the module's notes): how
    it leads to the same state again, with a sure switch (``again``); its
    unit's life ending with the other ``ready``, and a failure of the pair
    with it not (``failing``); its units' failures (``units``); and the
    weights of its down periods (``hat``)."""

    again: np.ndarray
    ready: np.ndarray
    failing: np.ndarray
    units: np.ndarray
    hat: np.ndarray


class AtZero:
    """What a standby pair, new at 0, does then by its units dead on arrival:
    its expected ``failures`` and its ``units``', and the probability that it
    is ``down`` at each time ``x`` because of them. ``close`` is how near its
    long-run values its curve comes, as a share of them, where that is less
    near than a unit's does."""

    failures: float
    units: float
    close = 0.0

    def down(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Pair(AtZero):
    """A cold standby pair new at 0, one repair at a time, and what it does
    then by its units dead on arrival: its expected ``failures`` and its
    ``units``'. It goes down if both its units are dead, or if the first is
    and the switch onto the other fails."""

    def __init__(self, life, repair, switching: float = 1.0):
        self.life, self.repair, self.switching = life, repair, switching
        self.splits = np.union1d(_grid.knots(life), _grid.knots(repair))
        self.dead = float(_values(life, np.zeros(1), "ff")[0])
        self.units = self.dead * (1.0 + switching * self.dead)
        self.failures = self.dead * (1.0 - switching * (1.0 - self.dead))

    def down(self, x: np.ndarray) -> np.ndarray:
        """The probability at each time ``x`` that the pair is down in the
        repair of the unit dead at 0: the switch onto the other failed, or
        it has failed since."""
        if not self.dead > 0.0:
            return np.zeros(len(x))
        repaired = _values(self.repair, x, "sf")
        return self.dead * (
            (1.0 - self.switching) * repaired
            + self.switching * self.down_in_cycle(x)
        )

    def down_in_cycle(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down in a cycle, by the time since it
        started."""
        return _values(self.life, x, "ff") * _values(self.repair, x, "sf")

    def cycle(self, t: np.ndarray, convolve, first: np.ndarray) -> Cycle:
        """A cycle on the grid ``t``, ``first`` a life on it."""
        life, repair = self.life, self.repair

        def failures(x):
            return _values(life, x, "ff")

        failing = in_repair(failures, repair, t, self.splits)
        again = _grid._lattice(
            *_grid._cells(
                lambda x: failures(x) * _values(repair, x, "ff"),
                t,
                self.splits,
            )
        )
        hat = _grid._survival_weights(self.down_in_cycle, t, self.splits)[2]
        return Cycle(again, first - failing, failing, first, hat)


def in_repair(failures, repair, t: np.ndarray, splits) -> np.ndarray:
    """The failures of a unit, ``failures(x)`` expected by each time ``x``,
    that come while a repair begun at 0 goes on, the measure ``(1 - G) dM``,
    on the grid ``t``: each cell's mass and mean, by parts (no density of
    the life)."""

    def edge(x):
        return failures(x) * _values(repair, x, "sf")

    def density(x):
        return failures(x) * _values(repair, x, "df")

    n, step, ends = len(t) - 1, t[1], edge(t)
    mass = np.diff(ends) + _grid._cell_integrals(density, t, splits)
    mean = (
        np.diff(t * ends)
        - _grid._cell_integrals(edge, t, splits)
        + _grid._cell_integrals(lambda x: x * density(x), t, splits)
    )
    position = np.full(n, 0.5)
    has = mass > 0.0
    position[has] = (mean[has] / mass[has] - t[:-1][has]) / step
    return _grid._lattice(float(ends[0]), mass, np.clip(position, 0.0, 1.0))


class PairCurve:
    """A cold standby pair with one repair at a time over time, from new
    (see the module's notes, and ``_point_availability`` for what a curve
    gives): on the grid ``times``, the probability that it is ``down``,
    and its expected ``failures`` and its ``units``' failures (the
    repairs it pays for) before each point; linear between them. What the
    ``pair`` does at 0 is apart from these (none is given for one in its
    long-run state from 0). Past the grid's end the curve holds its
    long-run values ``long_run`` if given (it has settled there by then):
    down as often, and the counts growing at their rates. ``early``, if
    given, is the same pair on a finer grid, and the curve up to its end
    (see ``follow_early``)."""

    period = None

    def __init__(
        self,
        step: float,
        down: np.ndarray,
        failures: np.ndarray,
        units: np.ndarray,
        long_run: Optional[StandbyLongRun] = None,
        pair: Optional[AtZero] = None,
    ):
        self.times = step * np.arange(len(down))
        self.down = down
        self.failures = failures
        self.units = units
        self.long_run = long_run
        self.pair = pair
        self.early: Optional["PairCurve"] = None

    def _early(self, x: np.ndarray, out: np.ndarray, value) -> np.ndarray:
        """``out``, the curve's own values at the times ``x``, with the
        finer grid's ``value`` where that is the curve."""
        if self.early is not None:
            inside = x <= self.early.times[-1]
            out[inside] = value(self.early, x[inside])
        return out

    @property
    def settle(self) -> float:
        """The time after which the curve is constant."""
        return np.inf if self.long_run is None else float(self.times[-1])

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down at each time ``x``."""
        x = np.asarray(x, dtype=float)
        out = np.interp(x, self.times, self.down)
        if self.pair is not None:
            out = out + self.pair.down(x)
        if self.long_run is not None:
            out = np.where(
                x > self.times[-1], self.long_run.unavailability, out
            )
        out = np.clip(out, 0.0, 1.0)
        return self._early(x, out, lambda early, at: early.down_at(at))

    def at(self, x: np.ndarray) -> np.ndarray:
        return 1.0 - self.down_at(x)

    def _counted(self, x: np.ndarray, name: str, rate: float):
        out = np.interp(x, self.times, getattr(self, name))
        if self.pair is not None:
            out = out + np.where(x > 0.0, getattr(self.pair, name), 0.0)
        if self.long_run is not None:
            past = np.maximum(x - self.times[-1], 0.0)
            out = out + rate * past
        out = np.maximum(out, 0.0)
        return self._early(
            x, out, lambda early, at: early._counted(at, name, rate)
        )

    def events(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """The pair's expected failures before each time ``x``, and the
        repairs it pays for (its corrective actions)."""
        x = np.asarray(x, dtype=float)
        rates = (0.0, 0.0)
        if self.long_run is not None:
            rates = (
                self.long_run.failure_frequency,
                self.long_run.unit_failure_frequency,
            )
        return _grid._events(
            self._counted(x, "failures", rates[0]),
            corrective=self._counted(x, "units", rates[1]),
        )

    def atoms(self, stop: float) -> "_grid.Atoms":
        """The pair's failure at 0, by its units dead on arrival: every
        other comes at a random time."""
        if self.pair is None or not (self.pair.failures > 0.0 and stop > 0.0):
            return _grid.Atoms.none()
        zero, failure = np.zeros(1), np.array([self.pair.failures])
        return _grid.Atoms(zero, failure, zero, zero, failure, zero)

    def _parts(self) -> list:
        """The curve, and the finer ones near 0."""
        return [self] + (self.early._parts() if self.early else [])

    def knots(self, start: float, stop: float) -> np.ndarray:
        times = np.unique(np.concatenate([p.times for p in self._parts()]))
        return times[(times >= start) & (times <= stop)]

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """The grids' ends (see ``_point_availability.curve_breaks``)."""
        ends = np.unique([p.times[[0, -1]] for p in self._parts()])
        return ends[(ends >= start) & (ends <= stop)]

    def grids(self) -> list:
        """Its grids, each to its end (see ``curve_grids``)."""
        if len(self.times) < 2:
            return []
        return [(float(p.times[1]), float(p.times[-1])) for p in self._parts()]

    def within(self, unavailability: float) -> float:
        """How near its long-run ``unavailability`` it is settled at: as a
        unit's is (``settled_within``), or as its ``pair`` comes to it."""
        close = 0.0 if self.pair is None else self.pair.close
        return max(
            _grid.settled_within(unavailability), close * unavailability
        )

    def settled(self, values: StandbyLongRun) -> bool:
        """Whether the curve has reached the long-run ``values`` over the
        last quarter of its grid: its unavailability (``within``), and its
        counts' rates to 1e-7 of them, or as its ``pair`` comes to them."""
        n = len(self.times) - 1
        tail = slice(n - n // 4, None)
        if len(self.times[tail]) < 3:
            return False
        close = max(1e-7, 0.0 if self.pair is None else self.pair.close)
        within = self.within(values.unavailability)
        down = self.down_at(self.times[tail])
        if np.any(np.abs(down - values.unavailability) >= within):
            return False
        step = self.times[1] - self.times[0]
        for counts, rate in (
            (self.failures, values.failure_frequency),
            (self.units, values.unit_failure_frequency),
        ):
            slope = np.diff(counts[tail]) / step
            if np.any(np.abs(slope - rate) > close * rate):
                return False
        return True


def steady(values: StandbyLongRun) -> PairCurve:
    """A pair long in service: in its long-run state from 0."""
    return PairCurve(
        1.0,
        np.array([values.unavailability]),
        np.zeros(1),
        np.zeros(1),
        values,
    )


def _on_grid(pair: Pair, step: float, n: int):
    """The ``pair``'s probability of being down at each point of the grid
    of ``n`` steps of ``step``, and its expected failures and its units'
    before each (see the module's notes), but for what it does at 0."""
    t = step * np.arange(n + 1)
    convolve = _grid._Spectra(n + 1).convolve
    with np.errstate(divide="ignore", invalid="ignore"):
        first = _grid._lattice(
            *_grid._cells(
                lambda x: _values(pair.life, x, "ff"), t, pair.splits
            )
        )
        cycle = pair.cycle(t, convolve, first)
    hat = cycle.hat
    if pair.switching < 1.0:
        down_at, failures, units, hat = _two_states(
            convolve, t, pair, first, cycle
        )
    else:
        one_minus = -cycle.again
        one_minus[0] += 1.0
        starts = convolve(first, _grid._series_inverse(one_minus, n + 1))
        down_at, failures, units = (
            convolve(starts, hat),
            convolve(starts, cycle.failing),
            first + convolve(starts, cycle.units),
        )
    failures[0] -= pair.failures
    units[0] -= pair.units
    return (
        down_at - pair.dead * hat,
        _grid._running(failures),
        _grid._running(units),
    )


def _two_states(convolve, t, pair: Pair, first: np.ndarray, cycle: Cycle):
    """``_on_grid``'s values for a switch that can fail (see the module's
    notes), the counts as measures on the grid: from a life's end ``first``
    and the ``cycle``. And the weights of the down period that follows a
    unit's failure at 0."""
    switching, ready, hat = pair.switching, cycle.ready, cycle.hat

    def survives(x):
        return _values(pair.repair, x, "sf")

    with np.errstate(divide="ignore", invalid="ignore"):
        repaired = _grid._lattice(
            *_grid._cells(
                lambda x: _values(pair.repair, x, "ff"), t, pair.splits
            )
        )
        # A repair under way, begun about each point.
        repairing = _grid._survival_weights(survives, t, pair.splits)[2]
    unswitched = 1.0 - switching
    # From each state to each, A the other unit starting its repair and
    # S the other ready: a switch that fails ends in S a repair later.
    a_to_a = cycle.again - unswitched * ready
    a_to_s = unswitched * convolve(ready, repaired)
    s_to_a = switching * first
    s_to_s = unswitched * convolve(first, repaired)
    # The states' renewal measures from S at 0: u_S (1 - s_to_s) = 1 +
    # u_A a_to_s and u_A (1 - a_to_a) = u_S s_to_a.
    less_a, less_s = -a_to_a, -s_to_s
    less_a[0] += 1.0
    less_s[0] += 1.0
    inverse = _grid._series_inverse(
        convolve(less_s, less_a) - convolve(s_to_a, a_to_s), len(t)
    )
    in_s = convolve(less_a, inverse)
    in_a = convolve(s_to_a, inverse)
    down = convolve(in_s, unswitched * convolve(first, repairing)) + convolve(
        in_a, hat + unswitched * convolve(ready, repairing)
    )
    failures = convolve(in_s, unswitched * first) + convolve(
        in_a, cycle.failing + unswitched * ready
    )
    return (
        down,
        failures,
        convolve(in_s, first) + convolve(in_a, cycle.units),
        switching * hat + unswitched * repairing,
    )


def followed(pair: Pair, step: float, n: int) -> PairCurve:
    """The ``pair`` on a grid of ``n`` steps of ``step``: the values on it
    and on one of half its step, extrapolated. (Each is worked out to a
    step further on: what is counted before a point is a share of what
    falls about it, on both its sides.)"""
    coarse = _on_grid(pair, step, n + 1)
    fine = _on_grid(pair, 0.5 * step, 2 * n + 2)
    down, failures, units = (
        np.maximum((4.0 * b[::2] - a) / 3.0, 0.0)[:-1]
        for a, b in zip(coarse, fine)
    )
    # What the pair does at 0 is its own (``Pair``).
    down[0] = failures[0] = units[0] = 0.0
    return PairCurve(step, down, failures, units, pair=pair)


def over_time(
    life, repair, step: float, n: int, switching: float = 1.0
) -> PairCurve:
    """A cold standby pair with one repair at a time, from new, on a grid
    of ``n`` steps of ``step`` (see the module's notes), whose switch
    works with probability ``switching``."""
    return followed(Pair(life, repair, switching), step, n)


def follow_early(curve: PairCurve) -> None:
    """Follow a pair more finely near 0, where its curve bends within the
    first steps: its failures start from nothing, and after a unit dead on
    arrival it is back within a repair, which may be far shorter than a
    step. Each of its ``early`` grids has a quarter of the step of the one
    before, and they go on until one more says what the last does, to
    ``_EARLY_RTOL`` or to a probability of ``_EARLY_ATOL``."""
    pair = curve.pair
    assert isinstance(pair, Pair)  # a curve from new
    for _ in range(_EARLY_GRIDS):
        step = float(curve.times[1]) / _grid._EARLY_RATIO
        n = _grid._EARLY_RATIO * (len(curve.times) - 1)
        finer = followed(pair, step, min(n, _grid._EARLY_STEPS))
        x = finer.times[1:]
        read, values = (
            np.array([c.down_at(x), *c.events(x).values()])
            for c in (curve, finer)
        )
        if np.all(abs(read - values) <= _EARLY_RTOL * values + _EARLY_ATOL):
            break
        curve.early = finer
        curve = finer
