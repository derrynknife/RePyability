"""Lifetimes made of other lifetimes: standby arrangements, parts that run
through stages and units that share a load, worked out without simulation
(#135, #138, #139).

``StandbyModel``, ``DegradingNode``, ``RepeatedStandbyNode`` and
``LoadSharingModel`` use these where no closed form applies:

- :class:`KOutOfNSurvival`, exact: hot standby is active k-out-of-n
  redundancy, so the arrangement works while at least ``k`` units survive,
  each independently. The number of failed units has a Poisson-binomial
  distribution, worked out at each time from the units' own ``sf`` and
  ``ff`` (sums of products, so both tails keep their precision).
- :class:`InTurnSurvival`, numerical: one unit running at a time, each of
  the others called on in turn, cold, warm or hot.
- :class:`AlikeSparesSurvival`, numerical: several units running, with
  spares all alike, cold, warm or hot.

Units that share a load are ``_two_way_tables.LoadSharingSurvival``'s, alike.
Those that differ, and spares that do, are ``_unlike_groups``', and with two or
three units running ``_by_exponentials.ByExponentialsSurvival``'s, or with two
``_rounded_ends.RoundedEndsSurvival``'s.

The numerical ones are tables of when things happen, each worked out from
the ones before (``_tabulated``). Each has ``sf``, ``ff``, ``df`` and
``mean`` and says how it is computed (``route``, ``how``) for
``analysis_routes``.
"""

import functools
import warnings
from typing import Any, List, Sequence, Tuple

import numpy as np

from repyability.utils.roots import last_within
from repyability.utils.wrappers import outside_level

from ._block_replacement import _values
from ._mean_lifetime import (
    mean_lifetime,
    model_breaks,
    model_kinks,
    model_knots,
)
from ._measures import density
from ._tabulated import (
    INSTANT,
    TOLD,
    Tabulated,
    never_ends,
    over,
    tabulated_life,
)

_EPS = np.finfo(float).eps
#: A chance of ending at one instant that is more than a table's rounding.
_JUMP = 1e-4


def _check_density(jumps) -> None:
    """Refuse the density of a life with chances (``jumps``) of ending at
    given instants after 0."""
    if np.any(np.asarray(jumps) > _JUMP):
        raise NotImplementedError(
            "It has no density: it may fail at one given instant (a life it "
            "is made of is always of the same length, say), where its "
            "probability of having failed jumps. Ask for that, ff, instead."
        )


def jumps(model, at) -> bool:
    """Whether a model has a chance of ending at one of the instants ``at``
    after 0."""
    at = np.asarray(at, dtype=float)
    at = at[at > 0.0]
    before = at * (1.0 - 4.0 * INSTANT)
    return bool(np.any(_cdf(model, at) - _cdf(model, before) > _JUMP))


class KOutOfNSurvival:
    """Exact lifetime distribution of an active k-out-of-n group: it works
    while at least ``k`` of its independent units do (hot standby).

    At each time the number of failed units has a Poisson-binomial
    distribution over the units' own probabilities of failing and
    surviving; ``sf`` sums its probabilities of at most ``n - k`` failed,
    and ``ff`` of more, each a sum of products, so a small one keeps its
    precision.
    """

    route = "exact"
    how = "k-out-of-n of its units' lives"

    def __init__(self, models: Sequence, k: int):
        self.models = list(models)
        self.k = int(k)

    def _counts(self, x) -> np.ndarray:
        """The probabilities of 0, 1, ..., n units failed at each of the
        times ``x`` (one row per count)."""
        times = np.ravel(np.asarray(x, dtype=float))
        counts = np.zeros((len(self.models) + 1, times.size))
        counts[0] = 1.0
        for model in self.models:
            q = np.broadcast_to(_cdf(model, times), times.shape)
            p = np.broadcast_to(_sf(model, times), times.shape)
            shifted = np.zeros_like(counts)
            shifted[1:] = counts[:-1] * q
            counts = counts * p + shifted
        return counts

    def _shaped(self, values: np.ndarray, x):
        return values.reshape(np.shape(x))[()]

    def sf(self, x, *args, **kwargs):
        allowed = len(self.models) - self.k
        return self._shaped(self._counts(x)[: allowed + 1].sum(axis=0), x)

    def ff(self, x, *args, **kwargs):
        allowed = len(self.models) - self.k
        return self._shaped(self._counts(x)[allowed + 1 :].sum(axis=0), x)

    def df(self, x):
        """How fast each unit fails, with as many of the others failed as
        the group can lose."""
        at = np.concatenate(
            [f(m) for m in self.models for f in (model_breaks, model_kinks)]
        )
        at = at[at > 0.0]
        _check_density(self.ff(at) - self.ff(at * (1.0 - 4.0 * INSTANT)))
        times = np.ravel(np.asarray(x, dtype=float))
        out = np.zeros(times.shape)
        for i, model in enumerate(self.models):
            others = KOutOfNSurvival(
                self.models[:i] + self.models[i + 1 :], self.k
            )
            critical = others._counts(times)[len(self.models) - self.k]
            some = critical != 0.0
            out[some] += critical[some] * density(model, times[some])
        return self._shaped(out, x)

    def mean(self, *args, **kwargs) -> float:
        return mean_lifetime(
            lambda t: self.sf(t),
            [model_knots(m) for m in self.models],
            [model_kinks(m) for m in self.models],
        )


def _rows(tables) -> int:
    """The rows of chances that ``tables`` make: the pace too, if each was
    given its own."""
    return 4 if all(table.given for table in tables) else 3


def _settled(table: Tabulated) -> Tabulated:
    """The ``table``, with a warning if it did not settle."""
    if not table.settled:
        warnings.warn(
            "A life made of several (units that take over from one another "
            "or share a load, a repair after its delay) did not settle as it "
            "was worked out: one of them is not smooth (it has steps or "
            "noise, is all but fixed or, with two units running and many "
            "spares that differ, starts later than 0), or its ff and sf do "
            "not add up to 1. It may be off by more than docs/accuracy.md "
            "allows: give smooth ones, such as a surpyval distribution's, or "
            "check it against draws (`random`).",
            RuntimeWarning,
            stacklevel=outside_level(),
        )
    return table


class TabulatedLife:
    """A lifetime worked out as a table (``life``) the first time it is
    asked for: ``sf`` and ``ff`` read it, each to its own digits, and
    ``mean`` is the area under it. If the table did not settle, whatever is
    read from it warns, each time.

    A subclass gives ``never_fails``, the chance that the life never ends,
    and ``_ends``, the table of when it does.
    """

    route = "numerical"
    how = ""
    never_fails: float

    def _ends(self) -> Tabulated:
        raise NotImplementedError

    @functools.cached_property
    def _worked_out(self) -> Tabulated:
        """The table, worked out once."""
        return self._ends()

    @property
    def life(self) -> Tabulated:
        """When it ends, if it ever does."""
        return _settled(self._worked_out)

    def sf(self, x, *args, **kwargs):
        return (self.never_fails + self.life.later(x))[()]

    def ff(self, x, *args, **kwargs):
        return self.life.by(x)[()]

    def df(self, x):
        life = self.life
        _check_density(life.jumps[life.where > 0.0])
        if not np.all(life.told(x)):
            warnings.warn(
                "At some of the times asked next to nothing fails, beside how "
                "much has failed by then, and how fast is not told there (for "
                "units that share a load, two running with many spares that "
                "differ, or units with no density of their own): the density "
                "may be off by more than docs/accuracy.md allows. ff and sf "
                "are not affected.",
                RuntimeWarning,
                stacklevel=outside_level(),
            )
        return life.density(x)[()]

    def mean(self, *args, **kwargs) -> float:
        if self.never_fails > 0.0:
            return float("inf")
        life = self.life
        return mean_lifetime(life.later, (), life.times)


class InTurnSurvival(TabulatedLife):
    """Numerical lifetime distribution of units of which one runs at a
    time: the first from 0 and, each time the one running fails, the next
    in the list that can.

    A unit waiting ages at ``dormancy`` times the running rate (0 cold, 1
    hot). Called on at ``u``, it has died waiting if its life was used up
    before (with probability ``F(dormancy * u)``), and is passed over.
    Otherwise it is switched in, which works with probability ``s``
    (``switching``) and ends the arrangement if it does not, and starts with
    probability ``p`` (``starting``), or is lost and the next is called on
    at once. It then runs to ``t`` with probability ``S(t - (1 - dormancy)
    u)``. So, given when a unit is called on, when the next is follows by an
    integral over ``u``, one unit after another (``calls``), and the
    arrangement ends at a switch that fails or once the last unit has.

    A spare whose life is used up at the very instant it is called on is
    switched in, and fails at once: the rule of ``StandbyModel``'s draws.
    """

    how = "a numerical integral over when each of its units is called on"

    def __init__(
        self,
        models: Sequence,
        switching: Sequence[float] = (),
        starting: Sequence[float] = (),
        dormancy: float = 0.0,
    ):
        spares = len(models) - 1
        self.models = list(models)
        self.dormancy = float(dormancy)
        self._works = [1.0, *(switching or [1.0] * spares)]
        self._begins = [1.0, *(starting or [1.0] * spares)]

    @functools.cached_property
    def _never(self) -> List[float]:
        """Each unit's chance of never failing."""
        return [never_ends(model) for model in self.models]

    @functools.cached_property
    def _lives(self) -> List[Tabulated]:
        """Each unit's life, as a table."""
        return [tabulated_life(model) for model in self.models]

    @functools.cached_property
    def calls(self) -> List[Tabulated]:
        """When each unit but the first is called on: the first of them is
        when the first unit fails."""
        calls = self._lives[:1]
        for m in range(1, len(self.models) - 1):
            call, s, p = calls[-1], self._works[m], self._begins[m]
            ever = s * (1.0 - p * self._never[m]) * call.ever
            if s < 1.0:
                died, _ = self._found(m, call, np.array([np.inf]))
                ever += (1.0 - s) * float(died.sum())
            chances = functools.partial(self._next, m, call)
            calls.append(self._table(chances, m, [call], ever))
        return calls

    @functools.cached_property
    def never_fails(self) -> float:  # type: ignore[override]
        """The probability that a unit that never fails comes to run."""
        return self._never_with(len(self.models) - 1)

    def _never_with(self, spares: int) -> float:
        """``never_fails`` with the first ``spares`` of its spares alone."""
        never = self._never[0]
        for m in range(1, spares + 1):
            stays = self._works[m] * self._begins[m] * self._never[m]
            if stays > 0.0:
                never += stays * self.calls[m - 1].ever
        return never

    def _ends(self) -> Tabulated:
        return self.ends_with(len(self.models) - 1)

    def ends_with(self, spares: int) -> Tabulated:
        """When it ends with the first ``spares`` of its spares alone."""
        if spares == 0:
            return self._lives[0]
        ever = 1.0 - self._never_with(spares)
        chances = functools.partial(self._ended, spares)
        return self._table(chances, spares, self.calls[:spares], ever)

    def _table(self, chances, m, calls, ever, low=None, off=0.0) -> Tabulated:
        """The table of something that the end of the ``m``-th unit may
        bring about, or one of the ``calls`` up to its own: from ``low`` on,
        or from when the first unit may fail. The chance that it is later
        may be ``off`` by so much, besides what the units' may."""
        call, life, wait = calls[-1], self._lives[m], self.dormancy
        rows = _rows([call, life])
        breaks = [np.add.outer((1.0 - wait) * call.breaks, life.breaks)]
        breaks += [earlier.breaks for earlier in calls]
        if wait > 0.0:
            breaks.append(life.breaks / wait)
        return Tabulated(
            lambda t: chances(t)[:rows],
            np.concatenate([np.ravel(x) for x in breaks]),
            calls[0].times[0] if low is None else low,
            2.0 * max(call.times[-1], life.times[-1]),
            ever,
            tuple(np.add(call.least, life.least) + [0.0, off]),
            call.settled and life.settled,
        )

    def _found(self, m, call, t) -> Tuple[np.ndarray, np.ndarray]:
        """The chances that the ``m``-th unit is called on at 0, after that
        by ``t``, and later, and at what pace (a row each): having died as it
        waited, and alive."""
        called = call.parts(t)
        if self.dormancy == 0.0:
            return 0.0 * called, called
        # One integral runs through all the times: what lies between each of
        # them and the next is worked out once.
        ends, place = np.unique(np.append(0.0, t), return_inverse=True)
        ends = np.concatenate(([-np.inf], ends, [np.inf]))
        life, low, high = self._lives[m], ends[:-1], ends[1:]
        parts = over(call, life, low, high, 0.0, self.dormancy, True)
        now = np.repeat(parts[:, :1], len(t), axis=1)
        parts[:, 0] = 0.0
        since = np.cumsum(parts, axis=1)[:, place[1:]]
        later = np.cumsum(parts[:, ::-1], axis=1)[:, -2::-1][:, place[1:]]
        pace = called[3] * life.ever * life.at(self.dormancy * t)
        died, alive = np.stack((now, since, later, pace), axis=1)
        # One dead on arrival had died by any time after 0.
        died[1:] += life.now * called[1:]
        return died, alive + self._never[m] * called

    def _next(self, m, call, t) -> np.ndarray:
        """The chances that the unit after the ``m``-th, itself called on
        when ``call`` says, is called on at 0, after that by ``t``, and
        later, and at what pace."""
        s, p = self._works[m], self._begins[m]
        others = s * (1.0 - p) * call.parts(t)
        if s < 1.0:
            others += (1.0 - s) * self._found(m, call, t)[0]
        return self._after(m, call, t, others)

    def _ended(self, last: int, t) -> np.ndarray:
        """The chances that it ends at 0, after that by ``t``, and later: a
        switch failed, or the ``last`` spare it has did not start or
        ended."""
        ready = self._works[last] * self._begins[last]
        others = (1.0 - ready) * self.calls[last - 1].parts(t)
        for m, call in enumerate(self.calls[: last - 1], 1):
            if self._works[m] < 1.0:
                alive = self._found(m, call, t)[1]
                others += (1.0 - self._works[m]) * alive
        return self._after(last, self.calls[last - 1], t, others)

    def _after(self, m, call, t, others) -> np.ndarray:
        """The chances of the ``others`` ways, and that the ``m``-th unit,
        called on when ``call`` says, runs and ends at 0, after that by
        ``t``, and later."""
        ready = self._works[m] * self._begins[m]
        if ready == 0.0:
            return others
        life, rate, called = self._lives[m], self.dormancy - 1.0, call.parts(t)
        # Dead on arrival it ends as it is called on, and so does one that
        # has died as it waited.
        others[:2] += ready * life.now * called[:2]
        others[2] += ready * (1.0 - self._never[m]) * called[2]
        others[3] += ready * life.by(self.dormancy * t) * called[3]
        pace = _rows([call, life]) == 4
        found = ready * over(call, life, -np.inf, t, t, rate, pace=pace)
        others[1 : 1 + len(found)] += found
        return others

    @functools.cached_property
    def _stays(self) -> List[Tabulated]:
        """For each unit but the first, called on by a time, whether it has
        ended by then or is to end later (cold, with every switch and start
        sure)."""
        tables = []
        for m, call in enumerate(self.calls, 1):

            def chances(t, call=call, life=self._lives[m]):
                # Of those not dead on arrival, which are the same share of
                # any: each over the two of them, however few are called on
                # yet.
                ends = life.ever - life.now
                ended, runs = over(call, life, -np.inf, t, t, -1.0)
                called = ended + runs
                none = called == 0.0
                called = np.where(none, 1.0, called)
                runs = np.where(none, 1.0, runs / called)
                now = np.full_like(called, life.now)
                return np.stack((now, ends * ended / called, ends * runs))

            # From when enough are called on for their share to be told, and
            # as far as one more is, beside those called on at 0.
            low = last_within(
                lambda t, call=call: call.by(t) <= TOLD,
                call.times[0],
                call.times[-1],
            )
            off = call.least[0] / call.by(low) if call.least[0] else 0.0
            ever = self._lives[m].ever
            tables.append(self._table(chances, m, [call], ever, low, off))
        return tables

    def running(self, m: int, t) -> np.ndarray:
        """The chance that the ``m``-th unit (from 0) is the one running at
        ``t`` (cold, with every switch and start sure)."""
        if m == 0:
            return _sf(self.models[0], t)
        stays = _settled(self._stays[m - 1]).later(t) + self._never[m]
        return self.calls[m - 1].by(t) * stays


def served_probabilities(
    switching: Sequence[float], starting: Sequence[float]
) -> np.ndarray:
    """The probability that the first ``m`` demands on a list of spares
    are met, for ``m`` from 0 to the number of spares: each spare in turn
    is switched in (which fails with ``1 - s``, and then nothing more is
    met), then starts (with ``p``; else the next is tried). The ``m``-th
    demand is met by spare ``j`` with ``m - 1`` met before it by the
    spares before it, none of whose switches failed."""
    spares = len(switching)
    out = np.zeros(spares + 1)
    out[0] = 1.0
    # The probability of r spares run among those tried, with no switch
    # failed.
    so_far = np.zeros(spares + 1)
    so_far[0] = 1.0
    for s, p in zip(switching, starting):
        out[1:] += so_far[:-1] * s * p
        so_far = np.concatenate(
            (
                [so_far[0] * s * (1.0 - p)],
                so_far[1:] * s * (1.0 - p) + so_far[:-1] * s * p,
            )
        )
    return out


def _in_all(counts, others) -> np.ndarray:
    """What ``others``, the chances of 0, 1, ... failures (rows), make of
    the ``counts`` of those before them."""
    return np.stack(
        [
            (counts[: m + 1] * others[m::-1]).sum(axis=0)
            for m in range(len(counts))
        ]
    )


class AlikeSparesSurvival(TabulatedLife):
    """Numerical lifetime distribution of standby with ``k`` units running
    and spares that are all alike, cold, warm or hot.

    A spare goes into the place of the unit that failed. How long it runs
    there depends on when it is called on, by how much of its life it used
    up as it waited, but not on what happened at the other places. And as
    the spares are alike it does not matter which goes where. So each place
    runs its first unit and then spares, one after another, whatever happens
    at the others: it has taken more than ``a`` spares by ``t`` when with
    ``a`` alone it would have ended by then (:class:`InTurnSurvival`). What
    the places have taken adds up, and the arrangement works while it is no
    more than there are.

    That this is so of any lives, and of any way of taking over that
    depends on the time alone, is proven in Lean (``docs/proofs/lean``,
    ``WarmSpares``).

    A switch that fails, or a spare that does not start, is its place's
    too, where the chances are the same of every spare. Cold spares are
    switched in one by one, whatever their chances, so there it is told
    apart: how many failures were met has the same chance whichever units
    they were (``served_probabilities``). A warm one that has died as it
    waited is passed over with no switch, and so its chances must be the
    others' (:meth:`takes`).
    """

    how = "a numerical integral over its units' lives, one place at a time"

    def __init__(
        self,
        models: Sequence,
        k: int,
        switching: Sequence[float],
        starting: Sequence[float],
        dormancy: float = 0.0,
    ):
        first, waiting, spares = models[:k], models[k:], len(models) - k
        sure = all(p == 1.0 for p in (*switching, *starting))
        self._served = np.ones(spares + 1)
        if dormancy == 0.0:
            self._served, sure = (
                served_probabilities(switching, starting),
                True,
            )

        def ends(unit) -> List[Tabulated]:
            """When a place ends with 0, 1, ... spares and with all."""
            if sure:  # (as the next is called on, were there one more)
                place = InTurnSurvival(
                    [unit, *waiting, waiting[0]], dormancy=dormancy
                )
                return place.calls
            place = InTurnSurvival(
                [unit, *waiting], switching, starting, dormancy
            )
            return [place.ends_with(m) for m in range(spares + 1)]

        places = {id(unit): ends(unit) for unit in first}
        self._places = [places[id(unit)] for unit in first]

    @staticmethod
    def takes(switching, starting, dormancy: float) -> bool:
        """Whether it takes spares, all alike, with these chances that each
        one's switch works and that it starts."""
        return dormancy == 0.0 or (
            len(set(switching)) == 1 and len(set(starting)) == 1
        )

    def _chances(self, t) -> np.ndarray:
        """The chances that it fails at 0, that it does after that by ``t``,
        and that it works (a row each)."""
        most, t = len(self._served), np.append(0.0, t)
        # Those of 0, 1, ... spares taken in all, met or not, and of too
        # many, and how far each has moved since 0.
        counts, moved, rising = np.zeros((3, most, len(t)))
        beyond, more = np.zeros((2, len(t)))
        counts[0] = 1.0
        for place in self._places:
            # Those of so many here or more at 0, of coming to it since, and
            # of fewer.
            now, since, fewer, pace = np.zeros((4, most + 1, len(t)))
            now[0] = 1.0
            for a, call in enumerate(place, 1):
                now[a], since[a], fewer[a], pace[a - 1] = call.parts(t)
                fewer[a] += 1.0 - call.ever
            by = now + since
            more += (moved * now[:0:-1] + counts * since[:0:-1]).sum(axis=0)
            beyond += (counts * by[:0:-1]).sum(axis=0)
            here = np.where(
                by[:-1] < 0.5, by[:-1] - by[1:], fewer[1:] - fewer[:-1]
            )
            moved = _in_all(moved, now[:-1] - now[1:]) + _in_all(
                counts, since[:-1] - since[1:]
            )
            # At what pace so many in all come to be one more.
            rising = _in_all(rising, here) + _in_all(counts, pace[:-1])
            counts = _in_all(counts, here)
        lost = 1.0 - self._served
        now = np.full(len(t), (beyond + lost @ counts)[0])
        ends = self._served - np.append(self._served[1:], 0.0)
        out = (now, more + lost @ moved, self._served @ counts, ends @ rising)
        return np.stack(out)[:, 1:]

    @functools.cached_property
    def never_fails(self) -> float:  # type: ignore[override]
        """The probability that places come to run units that never fail
        before the spares run out."""
        if all(x.ever == 1.0 for place in self._places for x in place):
            return 0.0
        return float(self._chances(np.array([np.inf]))[2][0])

    def _ends(self) -> Tabulated:
        never = self.never_fails
        calls = [x for place in self._places for x in place]
        rows, stays = _rows(calls), np.array([[0.0], [0.0], [never], [0.0]])
        return Tabulated(
            lambda t: (self._chances(t) - stays)[:rows],
            np.concatenate([x.breaks for x in calls]),
            min(x.times[0] for x in calls),
            max(x.times[-1] for x in calls),
            1.0 - never,
            (0.0, _EPS if never > 0.0 else 0.0),
            all(x.settled for x in calls),
        )


def node_density(life, x, continuous: bool) -> Any:
    """A node's ``df``, which is asked as a surpyval model's is: the density
    of its ``life`` at ``x`` and, at 0, the chance that it fails at once if
    it may, unless only the ``continuous`` part is wanted."""
    x = np.asarray(x, dtype=float)
    out = np.asarray(life.df(x), dtype=float)
    if not continuous and np.any(x == 0.0):
        dead = float(np.ravel(life.ff(0.0))[0])
        out = np.where((x == 0.0) & (dead > 0.0), dead, out)
    return out[()]


def _sf(model, x) -> np.ndarray:
    """A model's survival function at ``x``."""
    return _values(model.sf, x)


def _cdf(model, x) -> np.ndarray:
    """A model's distribution function at ``x``: its ``ff``, or ``1 - sf``
    for one with no ``ff``."""
    ff = getattr(model, "ff", None)
    return _values(ff, x) if callable(ff) else 1.0 - _sf(model, x)
