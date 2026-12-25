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

**A repair of a fixed length** ``r`` has no density: ``(1 - G) dF`` is the
life's own up to ``r``, and the cycles that a longer repair ends all do then,
``F(r)`` of them. The grid's points fall on ``r`` (``_curves._pair_curve``),
where the values bend. With units dead on arrival they jump, there and at
each multiple of it, and are not worked out.

**Lives with a guaranteed time** (an offset ``g``) start the same again and
again: no unit fails before ``g``, no second one before ``2 g``, and so on,
each time from nothing, and by then the pair may long be back from what
failed before. A grid that knows nothing of it is a few steps' share of
those first failures out. So what starts after each number of lives' waits
(and of the repairs', where these have a long guaranteed time too) is kept
apart, as a series of its own on a grid that starts just then (``Waits``):
each measure of a cycle is what the units dead on arrival do, from 0, and
what the others do, from ``g``, and the renewal equations are solved one wait
after another (``_states``), on finer and finer grids from each as near 0
(``EarlyWaves``). After a number of them the failures no longer start
sharply, and the pair is followed as any other; if the two do not agree
there, it warns.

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

import heapq
import math
import warnings
from functools import cached_property, partial
from typing import (
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from repyability.rbd import _point_availability as _grid
from repyability.rbd._mean_lifetime import (
    _FAR,
    RTOL,
    _integrate,
    model_knots,
)
from repyability.rbd._model_utils import (
    has_density,
    model_mean,
    never_fails,
)
from repyability.rbd._standby_chain import StandbyLongRun
from repyability.utils.roots import last_within
from repyability.utils.wrappers import outside_level

#: The integrals' pieces a decade, at least.
_PER_DECADE = 2
#: How near the end of a guaranteed time an integral starts, as a share of
#: it: far enough for the digits of the time since.
NEAREST = 1e-7
#: The least guaranteed time that is one, as a share of the longest lives.
SLIGHT = 1e-12
#: Lives fail at a rate with no bound as they start if fewer than ``UNBOUNDED``
#: times as many have in twice the time, a share ``EARLY`` of a typical life.
EARLY, UNBOUNDED = 1e-4, 1.95
#: The share of the repairs ending in a cell that their density's quadrature
#: may miss (see ``in_repair``).
ROUGH = 1e-6
#: The early grids of a curve (see ``follow_early``).
_EARLY_RTOL = 1e-4
_EARLY_ATOL = 1e-15
_EARLY_GRIDS = 16
#: The first cells of a grid from new that are read by the lives' own
#: distribution (see ``_from_nothing``).
FIRST_CELLS = 8
#: Lives' guaranteed time is told apart (see ``EarlyWaves``) if it is
#: ``LEAST_STEPS`` steps of the grid or more and a share ``FEW`` of the lives
#: end within the ``FIRST_STEPS`` steps after it; and repairs' if it is over
#: a share ``SHORT_WAIT`` of the lives' too. They are for the first
#: ``MOST_STARTS`` times that something may start again, over ``MOST_STEPS``
#: steps at most. From there on the curve is to be within ``LATER_RTOL`` of
#: itself without it, or it warns.
FIRST_STEPS, FEW = 256, 1e-14
LEAST_STEPS = 4
SHORT_WAIT = 0.5
MOST_STARTS, MOST_STEPS = 16, 2**17
LATER_RTOL = 5e-4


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


def _integral(integrand, *models, first=None, begins=0.0) -> float:
    """``int_0^inf integrand`` (made of the ``models``' functions, none of
    it negative, and falling past the last of their knots) by
    ``_mean_lifetime._integrate``: on pieces between the knots, two a
    decade or more, so that none is so wide that a rapid fall at its start
    goes unseen, and past the last on pieces that double, until one adds
    nothing. A density may rise without end towards the time that it
    ``begins`` at: ``first`` then gives the integral up to a time, the first
    knot after it."""
    cuts = np.unique(np.concatenate([model_knots(m) for m in models]))
    if begins > 0.0:
        # By the time since, whose digits tell how near it is.
        since = cuts - begins
        cuts = np.append(NEAREST * begins, since[since > NEAREST * begins])
    start, end = float(cuts[0]), float(cuts[-1])
    decades = math.log10(end / start)
    filler = np.geomspace(start, end, 2 + int(_PER_DECADE * decades))
    pieces = np.unique([*cuts, *filler])

    def later(x):
        return integrand(begins + x)

    if first is None:
        total = _integrate(later, np.append(0.0, pieces))
    else:
        total = float(first(begins + start)[0]) + _integrate(later, pieces)
    more = math.inf
    while more > RTOL * total and end < _FAR:
        more = _integrate(later, np.array([end, 2.0 * end]))
        total, end = total + more, 2.0 * end
    return total


def guaranteed(model) -> float:
    """The time that all of a ``model``'s units but those dead on arrival
    are sure to last (0 if there is none to speak of, or if it is never
    over)."""
    dead, dense = _values(model, [0.0], "ff")[0], has_density(model)
    late = float(np.max(_grid.knots(model), initial=0.0))

    def lasts(x: float) -> bool:
        # (Beside the units dead on arrival the first failures are lost in
        # rounding; in the density they are not.)
        return not (
            _values(model, [x], "ff")[0] > dead
            or (dense and _values(model, [x], "df")[0] > 0.0)
        )

    if lasts(late) or not lasts(SLIGHT * late):
        return 0.0
    return last_within(lasts, 0.0, late)


def pieces(model) -> np.ndarray:
    """Where to split the grids' cells for what is made of a ``model``'s
    functions: at its quantiles, and between them at ``_PER_DECADE`` times or
    more a decade of the time since it may first end. Few end soon after that
    where it starts with a density that has no bound: from one quantile to the
    next is then many decades of time, too far for one piece."""
    knots, wait = _grid.knots(model), guaranteed(model)
    since = knots - wait
    since = since[since > NEAREST * wait]
    if not since.size:
        return knots
    start, end = float(since.min()), float(since.max())
    more = 2 + int(_PER_DECADE * math.log10(end / start))
    return np.union1d(knots, wait + np.geomspace(start, end, more))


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
    # Up to the first knot after the first can fail, nearly no repair ends.
    # A unit dead on arrival fails before the other's repair is over, even
    # one that takes no time.
    wait = guaranteed(life)
    dead = float(F([0.0])[0])
    fails = _integral(
        lambda t: f(t) * Gbar(t),
        life,
        repair,
        first=lambda t: dead + (F(t) - dead) * Gbar(wait),
        begins=wait,
    )
    units = 1.0
    if switching < 1.0:
        # A cycle that ends with the other unit ready, and a switch that
        # fails: what follows until a switch works. The lives in it add
        # their own length to the cycle.
        ready = _integral(
            lambda t: f(t) * G(t),
            life,
            repair,
            first=lambda t: (F(t) - dead) * G(t),
            begins=wait,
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


#: What happens on a grid, told apart by the wait it follows: ``(i, j)`` for
#: ``i`` lives' guaranteed times and ``j`` repairs' (see ``Waits``).
Key = Tuple[int, int]
Terms = Dict[Key, np.ndarray]


class Waits:
    """The grid ``t`` of the time since each wait ended, for a pair whose
    lives cannot end before ``life`` and repairs not before ``repair`` (0:
    not told apart), followed to ``end``: of a sum of functions, each 0
    until some number of these waits are over, each is kept on its own, as a
    series on the grid from then (``Terms``)."""

    def __init__(self, step: float, n: int, life=0.0, repair=0.0, end=np.inf):
        self.t = step * np.arange(n + 1)
        self.waits, self.end = (life, repair), end
        self.convolve = _grid._Spectra(n + 1).convolve

    def key(self, lives: int, repairs: int) -> Key:
        """That many lives' waits and repairs', those of 0 left out."""
        life, repair = self.waits
        return lives * (life > 0.0), repairs * (repair > 0.0)

    def after(self, key: Key) -> float:
        """When the waits of ``key`` are over."""
        return key[0] * self.waits[0] + key[1] * self.waits[1]

    def measure(self, cdf, key: Key, splits, before: float = 0.0) -> Terms:
        """The measure whose ``cdf`` is ``before`` until ``key``'s waits are
        over, from then on."""
        start = self.after(key)
        cells = _grid._cells(
            lambda x: cdf(start + x) - before, self.t, splits - start
        )
        return {key: _grid._lattice(*cells)}

    def lasting(self, chance, key: Key, splits) -> Terms:
        """The weights of down periods still on with ``chance``, 0 until
        ``key``'s waits are over (see ``_survival_weights``)."""
        start = self.after(key)
        return {
            key: _grid._survival_weights(
                lambda x: chance(start + x), self.t, splits - start
            )[2]
        }

    def at_once(self, chance: float) -> Terms:
        """An event at 0, of that ``chance``."""
        if not chance > 0.0:
            return {}
        out = np.zeros(len(self.t))
        out[0] = chance
        return {(0, 0): out}

    def times(self, a: Terms, b: Terms) -> Terms:
        """``a`` followed by ``b``."""
        return total(
            *(
                {(i + k, j + m): self.convolve(x, y)}
                for (i, j), x in a.items()
                for (k, m), y in b.items()
                if self.after((i + k, j + m)) < self.end
            )
        )


def total(*terms: Terms) -> Terms:
    """The sum of ``terms``."""
    out: Terms = {}
    for each in terms:
        for key, x in each.items():
            out[key] = out[key] + x if key in out else x
    return out


def scaled(share: float, terms: Terms) -> Terms:
    """``share`` of the ``terms`` (none, for a share of 0)."""
    return {key: share * x for key, x in terms.items()} if share else {}


class Cycle(NamedTuple):
    """What follows a switch that works, from the start of its unit and of
    the other's repair, as measures on a grid (see the module's notes): how
    it leads to the same state again, with a sure switch (``again``); its
    unit's life ending with the other ``ready``, and a failure of the pair
    with it not (``failing``); its units' failures (``units``); and the
    weights of its down periods (``hat``)."""

    again: Terms
    ready: Terms
    failing: Terms
    units: Terms
    hat: Terms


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

    def read(self, x: np.ndarray, step: float, values: np.ndarray):
        """The ``values`` of its curve on a grid of steps of ``step`` from 0,
        at each time ``x``."""
        return _between(x, step, values)


class Pair(AtZero):
    """A cold standby pair new at 0, one repair at a time, and what it does
    then by its units dead on arrival: its expected ``failures`` and its
    ``units``'. It goes down if both its units are dead, or if the first is
    and the switch onto the other fails; and again and again then, if its
    repairs take no time, a share ``no_time`` of them."""

    def __init__(self, life, repair, switching: float = 1.0):
        self.life, self.repair, self.switching = life, repair, switching
        self.splits = np.union1d(pieces(life), pieces(repair))
        self.dead = float(_values(life, np.zeros(1), "ff")[0])
        self.no_time = float(_values(repair, np.zeros(1), "ff")[0])
        # How often, on average, a unit is put to work at 0 with the other
        # ready and is dead, by whether the switch then fails; and how often
        # the pair fails in the cycle that begins if it does not.
        again, fails = self.begins()
        lone = self.dead / (1.0 - self.dead * (1 - switching) * self.no_time)
        self.unswitched = lone * (1.0 - switching)
        self.switched = lone * switching / (1.0 - again)
        self.units = lone + self.switched * fails
        self.failures = self.unswitched + self.switched * fails

    def begins(self) -> Tuple[float, float]:
        """What a cycle does as it begins, at 0, by units dead on arrival:
        the chance that it begins again, a repair being of no time, and the
        pair's failures (each a unit's)."""
        return self.dead * self.no_time, self.dead

    def read(
        self, x: np.ndarray, step: float, values: np.ndarray, wait=0.0
    ) -> np.ndarray:
        """``values`` on a grid from 0, or from where a new unit's guaranteed
        time ``wait`` is over, at each time ``x`` since."""

        def failed(x):
            return _values(self.life, wait + x, "ff") - self.dead

        return _from_nothing(x, step, values, failed)

    def waits(self, step: float, end: float) -> Tuple[float, float]:
        """The guaranteed times of its lives and its repairs that a grid of
        ``step`` up to ``end`` has to tell apart: 0 for a life's after which
        next to none fail within the grid's first steps, and for a repair's
        that is short beside the life's (its end is followed on the grids
        from the wait before it). A repair of a fixed length, after which a
        pair that is down starts afresh, is told apart with no such life
        too."""
        life = _told_apart(self.life, step)
        if not has_density(self.repair):
            repair = model_mean(self.repair)
            repair = repair if repair >= LEAST_STEPS * step else 0.0
        else:
            repair = _told_apart(self.repair, step) if life > 0.0 else 0.0
        return life, repair if repair > SHORT_WAIT * life else 0.0

    @cached_property
    def at_once(self) -> bool:
        """Whether its lives' density has no bound where they may first end:
        twice as soon after it, more than half as many of them have."""
        wait = guaranteed(self.life)
        half = 0.5 * (1.0 + self.dead - never_fails(self.life))
        middle = float(_values(self.life, [half], "qf")[0]) - wait
        soon = wait + EARLY * middle * np.array([1.0, 2.0])
        first, second = _values(self.life, soon, "ff") - self.dead
        return bool(second < UNBOUNDED * first)

    def down(self, x: np.ndarray) -> np.ndarray:
        """The probability at each time ``x`` that the pair is down in the
        repair of the unit dead at 0: the switch onto the other failed, or
        it has failed since."""
        if not self.dead > 0.0:
            return np.zeros(len(x))
        repairing = _values(self.repair, x, "sf")
        return self.unswitched * repairing + self.switched * (
            self.down_in_cycle(x)
        )

    def down_in_cycle(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down in a cycle, by the time since it
        started."""
        return _values(self.life, x, "ff") * _values(self.repair, x, "sf")

    def lives(self, on: Waits) -> Terms:
        """A life on a grid: the units dead on arrival, and the others."""
        return total(
            on.at_once(self.dead),
            on.measure(
                lambda x: _values(self.life, x, "ff"),
                on.key(1, 0),
                self.splits,
                self.dead,
            ),
        )

    def repairs(self, on: Waits) -> Terms:
        """A repair on a grid: those that take no time, and the others."""
        return total(
            on.at_once(self.no_time),
            on.measure(
                lambda x: _values(self.repair, x, "ff"),
                on.key(0, 1),
                self.splits,
                self.no_time,
            ),
        )

    def split(self, on: Waits) -> bool:
        """Whether all that goes on until a repair is over is split there: up
        to its fixed length and from then on, told apart on a grid."""
        return (
            on.key(0, 1) != (0, 0)
            and not has_density(self.repair)
            and self.at_once
        )

    def under_repair(self, on: Waits) -> Terms:
        """A repair still on, begun about each point of a grid."""
        if self.split(on):
            always = on.lasting(np.ones_like, (0, 0), self.splits)
            return total(always, {on.key(0, 1): -always[0, 0]})
        return on.lasting(
            lambda x: _values(self.repair, x, "sf"), (0, 0), self.splits
        )

    def cycle(self, on: Waits, first: Terms) -> Cycle:
        """A cycle on a grid, ``first`` a life on it."""
        repair, splits, dead = self.repair, self.splits, self.dead

        def lived(x):
            return _values(self.life, x, "ff") - dead

        no_time = self.no_time

        def repaired(x):
            return _values(repair, x, "ff") - no_time

        def repairing(x):
            return _values(repair, x, "sf")

        # A unit dead on arrival fails at 0, the others after their wait.
        alive, mended = on.key(1, 0), on.key(0, 1)
        both = max(alive, mended, key=on.after)
        again = total(
            scaled(dead, self.repairs(on)),
            scaled(no_time, on.measure(lived, alive, splits)),
            on.measure(lambda x: lived(x) * repaired(x), both, splits),
        )
        if both != alive and self.split(on):
            # All that the repair makes of it changes as it is over: what goes
            # on as if it were not, less that from then on.
            failed = float(lived(np.array([on.after(both)]))[0])
            ready = on.measure(lived, both, splits, failed)
            return Cycle(
                again,
                ready,
                total(first, scaled(-1.0, ready)),
                first,
                total(
                    on.lasting(lived, alive, splits),
                    scaled(-1.0, on.lasting(lived, both, splits)),
                ),
            )
        failing = total(
            on.at_once(dead),  # whatever the repair
            {alive: in_repair(lived, repair, on.t, splits, on.after(alive))},
        )
        return Cycle(
            again,
            total(first, scaled(-1.0, failing)),
            failing,
            first,
            total(
                scaled(dead, on.lasting(repairing, (0, 0), splits)),
                on.lasting(lambda x: lived(x) * repairing(x), alive, splits),
            ),
        )


def _told_apart(model, step: float) -> float:
    """The ``guaranteed`` time of a ``model``, or 0 if a grid of ``step``
    need not tell it apart (see ``FIRST_STEPS``)."""
    wait = guaranteed(model)
    if wait < LEAST_STEPS * step:
        return 0.0
    ended = _values(model, [wait, wait + step * FIRST_STEPS], "ff")
    return wait if ended[1] - ended[0] > FEW else 0.0


def in_repair(
    failures, repair, t: np.ndarray, splits, start: float = 0.0
) -> np.ndarray:
    """The failures of a unit, ``failures(x)`` expected by each time ``x``,
    that come while a repair begun at 0 goes on, the measure ``(1 - G) dM``,
    on the grid ``t`` of the time from ``start`` (before which there are
    none): each cell's mass and mean, by parts (no density of the life). A
    repair with no density is of a fixed length: they come until it is
    over."""
    splits = splits - start
    if not has_density(repair):
        fixed = model_mean(repair) - start
        until = np.append(splits, fixed)
        return _grid._lattice(
            *_grid._cells(
                lambda x: failures(start + np.minimum(x, fixed)), t, until
            )
        )

    def edge(x):
        return failures(start + x) * _values(repair, start + x, "sf")

    def ending(x):
        # (It has no bound where it is infinite: see below.)
        density = _values(repair, start + x, "df")
        return np.where(np.isfinite(density), density, 0.0)

    n, step, ends = len(t) - 1, t[1], edge(t)
    ended = _grid._cell_integrals(
        lambda x: failures(start + x) * ending(x), t, splits
    )
    placed = _grid._cell_integrals(
        lambda x: x * failures(start + x) * ending(x), t, splits
    )
    if not _values(repair, [start + step], "ff")[0] > 0.0:
        # The first repairs end in a later cell, and their density may have no
        # bound there. Where the quadrature does not give those that end in a
        # cell, they are taken at their mean time.
        _, over, place = _grid._cells(
            lambda x: _values(repair, start + x, "ff"), t, splits
        )
        rough = np.abs(_grid._cell_integrals(ending, t, splits) - over) > (
            ROUGH * over
        )
        at = (t[:-1] + step * place)[rough]
        ended[rough] = over[rough] * failures(start + at)
        placed[rough] = at * ended[rough]
    mass = np.diff(ends) + ended
    mean = np.diff(t * ends) - _grid._cell_integrals(edge, t, splits) + placed
    position = np.full(n, 0.5)
    has = mass > 0.0
    position[has] = (mean[has] / mass[has] - t[:-1][has]) / step
    return _grid._lattice(float(ends[0]), mass, np.clip(position, 0.0, 1.0))


def _between(x: np.ndarray, step: float, values: np.ndarray) -> np.ndarray:
    """The ``values`` at the points of a grid of steps of ``step`` from 0,
    read at each time ``x`` (held past its end): on a cubic between two
    points that never leaves the values at them (Fritsch and Butland's
    slopes). A line is too high by a square of how fast a probability grows,
    0.1% and more far out in the lives' tail."""
    n = len(values) - 1
    if n < 1:
        return np.full(len(x), values[0])
    at = np.clip(x / step, 0.0, n)
    k = np.minimum(at.astype(int), n - 1)
    part = at - k
    before, rise, after = (
        values[np.minimum(i + 1, n)] - values[np.maximum(i, 0)]
        for i in (k - 1, k, k + 1)
    )
    # (At the grid's ends, the slope there is the step's own.)
    before = np.where(k > 0, before, rise)
    after = np.where(k < n - 1, after, rise)

    def slope(a, b):
        alike = a * b > 0.0
        return np.divide(2.0 * a * b, a + b, out=np.zeros(len(a)), where=alike)

    left, right = slope(before, rise), slope(rise, after)
    bend = (1.0 - part) * (left - rise) + part * (rise - right)
    return values[k] + part * (rise + (1.0 - part) * bend)


def _from_nothing(
    x: np.ndarray, step: float, values: np.ndarray, failed: Callable
) -> np.ndarray:
    """``_between``, but for the grid's first ``FIRST_CELLS`` cells, where
    what starts from nothing goes as a power of the probability ``failed``
    that a unit put in at the grid's start has failed: once where one failure
    is enough, twice where it takes both units', with a term of one failure
    more beside it (a lower power as it is). That is so however soon after,
    so no grid need be as fine as the times asked for, while a line from 0 is
    out by as much on every grid where units fail at a rate with no bound."""
    out = _between(x, step, values)
    soon = (x > 0.0) & (x < FIRST_CELLS * step)
    if len(values) <= 2 * FIRST_CELLS or not np.any(soon):
        return out
    low, high = values[FIRST_CELLS], values[2 * FIRST_CELLS]
    ends = failed(step * FIRST_CELLS * np.array([1.0, 2.0]))
    if low * high > 0.0 and abs(high) > abs(low) and ends[1] > ends[0] > 0.0:
        power = math.log(high / low) / math.log(ends[1] / ends[0])
        share, ratio = failed(x[soon]) / ends[0], ends[1] / ends[0]
        order, more = math.floor(power + 0.1), 0.0
        if order >= 1:
            more = (high / low / ratio**order - 1.0) / (ratio - 1.0)
            power = order
        out[soon] = low * share**power * (1.0 + more * (share - 1.0))
    return out


class PairCurve:
    """A cold standby pair with one repair at a time over time, from new
    (see the module's notes, and ``_point_availability`` for what a curve
    gives): on the grid ``times``, the probability that it is ``down``,
    and its expected ``failures`` and its ``units``' failures (the
    repairs it pays for) before each point (``_between`` them, a cubic).
    What the ``pair`` does at 0 is apart from these (none is given for one
    in its long-run state from 0). Past the grid's end the curve holds its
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
        self._step = step
        self.down = down
        self.failures = failures
        self.units = units
        self.long_run = long_run
        self.pair = pair
        self.early: Optional[Union["PairCurve", "EarlyWaves"]] = None

    def _early(self, x: np.ndarray, out: np.ndarray, value) -> np.ndarray:
        """``out``, the curve's own values at the times ``x``, with the
        finer grid's ``value`` where that is the curve."""
        if self.early is not None:
            inside = x <= self.early.end
            out[inside] = value(self.early, x[inside])
        return out

    def _read(self, x: np.ndarray, values: np.ndarray) -> np.ndarray:
        """The grid's ``values`` at each time ``x``."""
        if self.pair is None:
            return _between(x, self._step, values)
        return self.pair.read(x, self._step, values)

    @property
    def end(self) -> float:
        """The last of its grid's times."""
        return float(self.times[-1])

    @property
    def settle(self) -> float:
        """The time after which the curve is constant."""
        return np.inf if self.long_run is None else float(self.times[-1])

    def down_at(self, x: np.ndarray) -> np.ndarray:
        """The probability of being down at each time ``x``."""
        x = np.asarray(x, dtype=float)
        out = self._read(x, self.down)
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
        out = self._read(x, getattr(self, name))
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

    def knots(self, start: float, stop: float) -> np.ndarray:
        times = self.times
        if self.early is not None:
            times = np.union1d(times, self.early.knots(start, stop))
        return times[(times >= start) & (times <= stop)]

    def breaks(self, start: float, stop: float) -> np.ndarray:
        """The grids' ends (see ``_point_availability.curve_breaks``)."""
        ends = self.times[[0, -1]]
        if self.early is not None:
            ends = np.union1d(ends, self.early.breaks(start, stop))
        return ends[(ends >= start) & (ends <= stop)]

    def grids(self) -> list:
        """Its grids, each to its end (see ``curve_grids``)."""
        if len(self.times) < 2:
            return []
        finer = self.early.grids() if self.early else []
        return [(float(self.times[1]), self.end), *finer]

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


class Level(NamedTuple):
    """A grid of ``n`` steps of ``step`` from each of a pair's waits, and
    its probability of being ``down``, its expected ``failures`` and its
    ``units``' by each point, those of each wait a row."""

    step: float
    n: int
    down: np.ndarray
    failures: np.ndarray
    units: np.ndarray


class EarlyWaves:
    """The first of a pair's curve, up to ``end``, as the sum of what starts
    at each of ``starts``, the times at which some number of its units'
    waits are over (0 the first): on the finest of its ``levels`` that
    reaches as far from each. Its units are new together, so where their
    lives have a guaranteed time their failures come in waves: the first no
    sooner than that, the next no sooner than twice it, and each may start
    from nothing with the last long over. What the ``pair`` does at 0 is
    apart, as in ``PairCurve``."""

    def __init__(
        self, pair: Pair, starts: np.ndarray, end: float, wait: float = 0.0
    ):
        self.pair, self.starts, self.end = pair, starts, end
        self.wait = wait  # its lives' guaranteed time, if told apart
        self.levels: List[Level] = []

    def _sum(self, x: np.ndarray, name: str) -> np.ndarray:
        """What started at each of ``starts``, by the times ``x``."""
        out = np.zeros(len(x))
        for i, start in enumerate(self.starts):
            since, value = x - start, np.zeros(len(x))
            for level in self.levels:  # the finest last
                here = (since > 0.0) & (since <= level.step * level.n)
                value[here] = self.pair.read(
                    since[here], level.step, getattr(level, name)[i], self.wait
                )
            out += value
        return out

    def down_at(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self._sum(x, "down") + self.pair.down(x), 0.0, 1.0)

    def _counted(self, x: np.ndarray, name: str, rate: float) -> np.ndarray:
        at_once = np.where(x > 0.0, getattr(self.pair, name), 0.0)
        return np.maximum(self._sum(x, name), 0.0) + at_once

    def grids(self) -> list:
        return [
            (level.step, min(start + level.step * level.n, self.end), start)
            for start in self.starts.tolist()
            for level in self.levels
        ]

    def knots(self, start: float, stop: float) -> np.ndarray:
        return np.unique(
            np.concatenate(
                [
                    np.arange(begins, ends + 0.5 * step, step)
                    for step, ends, begins in self.grids()
                ]
            )
        )

    def breaks(self, start: float, stop: float) -> np.ndarray:
        return np.unique([each[1:] for each in self.grids()])


def _on_grid(pair: Pair, on: Waits) -> List[Terms]:
    """The ``pair``'s probability of being down at each point of a grid, and
    its expected failures and its units' before each, but for what it does
    at 0 (see the module's notes): from ``S``, a unit starting to operate
    with the other ready, where it is at 0, and ``A``, one starting as the
    other starts its repair."""
    times, switching = on.times, pair.switching
    unswitched = 1.0 - switching
    repairing: Terms = {}
    repaired: Terms = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        first = pair.lives(on)
        cycle = pair.cycle(on, first)
        if unswitched > 0.0:
            repaired = pair.repairs(on)
            repairing = pair.under_repair(on)
    # From each state to each: a switch that fails ends in S a repair later.
    in_s, in_a = _states(
        on,
        s_to_s=scaled(unswitched, times(first, repaired)),
        s_to_a=scaled(switching, first),
        a_to_s=scaled(unswitched, times(cycle.ready, repaired)),
        a_to_a=total(cycle.again, scaled(-unswitched, cycle.ready)),
    )
    failed_switches = scaled(
        unswitched, total(times(in_s, first), times(in_a, cycle.ready))
    )
    down = total(
        times(failed_switches, repairing),
        times(in_a, cycle.hat),
        scaled(-pair.switched, cycle.hat),
        scaled(-pair.unswitched, repairing),
    )
    failures = total(
        failed_switches,
        times(in_a, cycle.failing),
        scaled(-1.0, on.at_once(pair.failures)),
    )
    units = total(
        times(in_s, first),
        times(in_a, cycle.units),
        scaled(-1.0, on.at_once(pair.units)),
    )
    return [
        down,
        {key: _grid._running(x) for key, x in failures.items()},
        {key: _grid._running(x) for key, x in units.items()},
    ]


def _states(
    on: Waits, s_to_s: Terms, s_to_a: Terms, a_to_s: Terms, a_to_a: Terms
) -> Tuple[Terms, Terms]:
    """The renewal measures of the states ``S`` and ``A`` from ``S`` at 0,
    ``S = 1 + S s_to_s + A a_to_s`` and ``A = S s_to_a + A a_to_a``: after
    each wait in turn, from those after the shorter ones and the inverse of
    what takes no wait."""
    none = np.zeros(len(on.t))

    def split(terms: Terms):
        later = {key: x for key, x in terms.items() if key != (0, 0)}
        return terms.get((0, 0), none), later

    (ss, more_ss), (sa, more_sa), (as_, more_as), (aa, more_aa) = map(
        split, (s_to_s, s_to_a, a_to_s, a_to_a)
    )
    less_s, less_a = -ss, -aa
    less_s[0] += 1.0
    less_a[0] += 1.0
    inverse = _grid._series_inverse(
        on.convolve(less_s, less_a) - on.convolve(sa, as_), len(on.t)
    )
    # From S and from A to each, with no wait.
    through = [
        [on.convolve(x, inverse) for x in row]
        for row in ((less_a, sa), (as_, less_s))
    ]
    in_s: Terms = {}
    in_a: Terms = {}
    # What comes into each state after each wait.
    into: Tuple[Terms, Terms] = (on.at_once(1.0), {})
    while into[0] or into[1]:
        key = min({*into[0], *into[1]}, key=lambda k: (on.after(k), k))
        starts = [
            (i, each.pop(key)) for i, each in enumerate(into) if key in each
        ]
        in_s[key], in_a[key] = (
            np.sum([on.convolve(x, through[i][j]) for i, x in starts], axis=0)
            for j in range(2)
        )
        s, a = {key: in_s[key]}, {key: in_a[key]}
        into = (
            total(into[0], on.times(s, more_ss), on.times(a, more_as)),
            total(into[1], on.times(s, more_sa), on.times(a, more_aa)),
        )
    return in_s, in_a


def _level(
    pair: Pair,
    step: float,
    n: int,
    waits: Tuple[float, float] = (0.0, 0.0),
    keys: Sequence[Key] = ((0, 0),),
    end: float = np.inf,
) -> Level:
    """The ``pair`` on a grid of ``n`` steps of ``step`` from the ends of
    the ``waits`` of each of ``keys``: the values on it and on one of half
    its step, extrapolated. (Each is worked out to a step further on: what is
    counted before a point is a share of what falls about it, on both its
    sides.)"""
    coarse = _on_grid(pair, Waits(step, n + 1, *waits, end))
    fine = _on_grid(pair, Waits(0.5 * step, 2 * n + 2, *waits, end))
    values = []
    for a, b in zip(coarse, fine):
        rows = np.zeros((len(keys), n + 1))
        for row, key in zip(rows, keys):
            if key in a:
                row[:] = ((4.0 * b[key][::2] - a[key]) / 3.0)[:-1]
        if len(keys) == 1:
            np.maximum(rows, 0.0, out=rows)
        # (Those of several waits may cancel: only their sum is a chance.)
        # What the pair does at 0 is its own (``Pair``).
        rows[:, 0] = 0.0
        values.append(rows)
    return Level(step, n, *values)


def followed(pair: Pair, step: float, n: int) -> PairCurve:
    """The ``pair`` from new on a grid of ``n`` steps of ``step`` (see
    ``_level``), its lives' and repairs' guaranteed times as any others."""
    level = _level(pair, step, n)
    return PairCurve(
        step, level.down[0], level.failures[0], level.units[0], pair=pair
    )


def over_time(
    life, repair, step: float, n: int, switching: float = 1.0
) -> PairCurve:
    """A cold standby pair with one repair at a time, from new, on a grid
    of ``n`` steps of ``step`` (see the module's notes), whose switch
    works with probability ``switching``."""
    return followed(Pair(life, repair, switching), step, n)


def _in_turn(pair: Pair, waits, step: float) -> Tuple[List[Key], float]:
    """The numbers of its lives' and repairs' ``waits`` after which something
    may start in a ``pair``, soonest first, and the time up to which these
    are all of them: ``MOST_STARTS`` of them, or those within
    ``FIRST_STEPS`` steps of ``step`` if they are more, and no more than
    ``MOST_STEPS`` steps."""
    life, repair = waits
    shortest = min(wait for wait in waits if wait > 0.0)
    more = [(1, 0)] if life > 0.0 else []
    if repair > 0.0 and (
        repair > life or pair.dead > 0.0 or pair.switching < 1.0
    ):
        more.append((0, 1))
    keys: List[Key] = []
    ahead = [(0.0, (0, 0))]
    while len(keys) < max(MOST_STARTS, FIRST_STEPS * step / shortest):
        _, (i, j) = heapq.heappop(ahead)
        if (i, j) in keys:
            continue
        keys.append((i, j))
        for k, m in more:
            key = (i + k, j + m)
            heapq.heappush(ahead, (key[0] * life + key[1] * repair, key))
    while ahead[0][1] in keys:
        heapq.heappop(ahead)
    end = min(ahead[0][0], step * MOST_STEPS)
    return [k for k in keys if k[0] * life + k[1] * repair < end], end


def _said(curve, x: np.ndarray) -> np.ndarray:
    """All that a ``curve`` says at the times ``x``."""
    return np.array([curve.down_at(x), *curve.events(x).values()])


def follow_early(curve: PairCurve) -> None:
    """Follow a pair more finely near 0, where its curve bends within the
    first steps: its failures start from nothing, and after a unit dead on
    arrival it is back within a repair, which may be far shorter than a
    step. And, likewise, from each time at which its failures may start
    again, with lives that have a guaranteed time or repairs of a fixed one
    (``EarlyWaves``). Each
    level has a quarter of the step of the one before, and they go on until
    one more says what the last does, to ``_EARLY_RTOL`` or to a probability
    of ``_EARLY_ATOL``."""
    pair = curve.pair
    assert isinstance(pair, Pair)  # a curve from new
    step, n = float(curve.times[1]), len(curve.times) - 1
    waits = pair.waits(step, curve.end)
    keys: List[Key] = [(0, 0)]
    if any(waits):
        keys, end = _in_turn(pair, waits, step)
        blind = PairCurve(
            step, curve.down, curve.failures, curve.units, pair=pair
        )
        n = min(n, math.ceil(end / step))
        end = min(end, curve.end)
    else:
        end = min(n * step, 0.25 * step * _grid._EARLY_STEPS)
    starts = np.array([i * waits[0] + j * waits[1] for i, j in keys])
    early = EarlyWaves(pair, starts, end, waits[0])
    if any(waits):
        early.levels.append(_level(pair, step, n, waits, keys, end))
        curve.early = early
    for _ in range(_EARLY_GRIDS):
        step /= _grid._EARLY_RATIO
        n = min(_grid._EARLY_RATIO * n, _grid._EARLY_STEPS)
        level = _level(pair, step, n, waits, keys, end)
        x = np.add.outer(starts, step * np.arange(1, n + 1)).ravel()
        x = x[x <= end]
        read = _said(curve, x)
        early.levels.append(level)
        curve.early = early
        values = _said(curve, x)
        if np.all(abs(read - values) <= _EARLY_RTOL * values + _EARLY_ATOL):
            break
    if any(waits) and end < curve.end:
        # Past the last of them the curve is as good as it is there.
        last = starts[starts >= end - 1.5 * max(waits)]
        steps = np.unique(np.geomspace(1, FIRST_STEPS, 64).round())
        x = np.add.outer(last, curve.times[1] * steps).ravel()
        x = x[x < end]
        read, values = _said(blind, x), _said(curve, x)
        apart = abs(read - values) - 1e-15
        if np.any(apart > LATER_RTOL * values):
            warnings.warn(
                "The values over time of a cold standby pair whose lives "
                "have a guaranteed time, or whose repairs a fixed one, may "
                "be out by up to "
                f"{np.max(apart / np.maximum(values, 1e-300)):.1e} (relative) "
                f"just after each multiple of it past {end:.6g}. Check them "
                "with a simulation (availability()).",
                stacklevel=outside_level(),
            )
