"""Phase 2 of the calendar policy (#319, UC-13): the same problem as the
dynamic programme on a grid (``_replacement``), with continuous time
between opportunities and no replacement on any day (a free boundary
inside a gap, left to the grid).

At opportunity ``k`` (time ``t_k``, price ``c_k``, gap ``Δ`` to the next),
with ``V_{k+1}`` the cost to go at the next by the part's age:

    G(s)   = ∫_s^{t_{k+1}} f(u - s) [c_f + G(u)] du
             + R(t_{k+1} - s) V_{k+1}(t_{k+1} - s)
    W_k(a) = ∫_0^Δ f(a + τ) / R(a) [c_f + G(t_k + τ)] dτ
             + R(a + Δ) / R(a) V_{k+1}(a + Δ)
    V_k(a) = min(W_k(a), c_k + W_k(0))

``G(s)`` is the cost to go of a new unit put in at ``s`` in the gap (after
a failure), a Volterra equation solved backward on ``NODES + 1`` nodes or
more:
each integral by product integration, the distribution's increase over a
piece times the mean of the integrand's ends (exact in the density, so a
density unbounded at 0 is integrated as well as any). ``V_k`` lives on an
age grid of ``AGES`` points, linearly interpolated. A gap's matrices
depend on its length alone, so gaps of one length share them.

Over a periodic calendar the thresholds are improved from the values of a
part of each age under the last ones, until they no longer change, and what
they cost is worked out from them (``_rule_cost``); a plan of given dates
is repeated past its last date. The threshold at an opportunity is where
``W_k(a) = c_k + W_k(0)``, by bisection.
"""

import math
from typing import Dict

import numpy as np

from repyability.maintenance._calendar import (
    ANYTIME,
    _common_multiple,
)
from repyability.maintenance._life import (
    FAR,
    _age_where,
    _mean,
    _survival,
    dead_cost,
    never_failing,
)
from repyability.maintenance._replacement import (
    CalendarPolicy,
    _by_kind,
)
from repyability.maintenance._rule_cost import (
    Rule,
    best_rule,
    discounted_cost,
    long_run_cost,
    run_to_failure,
)

#: Quadrature pieces in each gap between opportunities.
NODES = 32
#: And a mean life, at least.
NODES_A_MEAN = 100
#: The mean lives a piece of a longer gap lasts at most: its matrices grow
#: as the square of it.
PIECE = 4.0
#: Points of the age grid the cost to go is kept on, at least (more where
#: the shortest gap needs them: the spacing is a whole fraction of it).
AGES = 801
#: The most points the age grid may have.
MAX_AGES = 20_000
#: Points of a run of real shuts' age grid (``_horizon._Shuts``) a mean
#: life, at least: its cost to go has a kink at every later shut's
#: threshold, carried back by the gaps to ages off any grid, so linear
#: interpolation between coarse points moves a threshold (by 8% at a
#: turnaround a few days before a dip in the stops' thresholds, at
#: ``AGES`` points); at this density it is within about 1e-4.
AGES_A_MEAN = 4_000
#: The most opportunities a cycle may have.
MAX_OPPORTUNITIES = 20_000
#: Bisection steps for a threshold.
HALVINGS = 60


def run_ages(mean: float, oldest: float) -> int:
    """The age grid's points over a run of real shuts, ages 0 to
    ``oldest``: ``AGES``, or ``AGES_A_MEAN`` a mean life where more, up to
    ``MAX_AGES``."""
    wanted = math.ceil(AGES_A_MEAN * oldest / max(mean, 1e-300)) + 1
    return int(min(MAX_AGES, max(AGES, wanted)))


def _cycle(calendar, repeat) -> tuple:
    """The opportunities over one cycle: its length, and their times in
    ``[0, length)``, prices and kinds (a time with several takes the
    cheapest)."""
    periods = [o.period for o in calendar.opportunities if o.periodic]
    if repeat is not None:
        periods.append(repeat)
    length = _common_multiple(periods)
    times, prices, kinds = [], [], []
    for k, o in enumerate(calendar.opportunities):
        if o.periodic:
            count = round(length / o.period)
            if count > MAX_OPPORTUNITIES:
                raise NotImplementedError(
                    "method='integration' needs a cycle of at most "
                    f"{MAX_OPPORTUNITIES} opportunities; this one has more: "
                    "use method='dp' or 'sampling'."
                )
            local = o.offset % o.period + np.arange(count) * o.period
        else:
            dates = np.asarray(o.dates, float) % repeat
            copies = int(round(length / repeat))
            local = (
                dates[None, :] + repeat * np.arange(copies)[:, None]
            ).ravel()
        local = np.mod(local, length)
        times.append(local)
        prices.append(np.full(local.size, o.cost))
        kinds.append(np.full(local.size, k))
    t = np.concatenate(times)
    c = np.concatenate(prices)
    kind = np.concatenate(kinds)
    order = np.lexsort((c, t))
    t, c, kind = t[order], c[order], kind[order]
    tolerance = 1e-9 * length
    keep = np.concatenate([[True], np.diff(t) > tolerance])
    if t.size > 1 and length - t[-1] + t[0] <= tolerance:
        keep[-1] = False
    names = [o.name for o in calendar.opportunities] + [ANYTIME]
    return length, t[keep], c[keep], kind[keep], names


class _Gap:
    """A gap's quadrature, by its length: the matrices that give ``G`` at
    its nodes and ``W`` on the age grid from the cost to go at its end.

    ``rho`` discounts the values continuously at that rate a unit of time
    (each piece's failures at its middle, the end's at the end)."""

    def __init__(self, length, sf, mean, ages, failure, rho=0.0):
        self.length = length
        self.rho = rho
        self.nodes = m = max(NODES, math.ceil(NODES_A_MEAN * length / mean))
        self.x = x = np.linspace(0.0, length, m + 1)
        # G at node i: a new unit at x_i, to the end at x_m.
        left = x[None, :-1] - x[:, None]
        right = x[None, 1:] - x[:, None]
        weights = np.where(
            left >= 0.0,
            sf(np.clip(left, 0.0, None)) - sf(np.clip(right, 0.0, None)),
            0.0,
        )
        if rho:
            middle = 0.5 * (x[None, :-1] + x[None, 1:]) - x[:, None]
            weights = weights * np.exp(-rho * np.clip(middle, 0.0, None))
        a = np.eye(m + 1)
        a[:m, :m] -= 0.5 * weights[:m]
        a[:m, 1:] -= 0.5 * weights[:m]
        self.a_inverse = np.linalg.inv(a)
        self.failed_new = failure * weights[:m].sum(axis=1)
        self.remaining = length - x[:m]
        self.lasting_new = sf(self.remaining) * np.exp(-rho * self.remaining)
        # W on the age grid: a unit of each age kept through the gap.
        self.ages = ages
        self.failure = failure
        self.sf = sf
        self.q, self.lasting, self.later = self._kept(ages)

    def _kept(self, ages):
        held = self.sf(ages)
        reached = self.sf(ages[:, None] + self.x[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(
                held[:, None] > 0.0, reached / held[:, None], 0.0
            )
        q = scaled[:, :-1] - scaled[:, 1:]
        dead = held <= 0.0
        q[dead] = 0.0
        q[dead, 0] = 1.0
        lasting = scaled[:, -1]
        if self.rho:
            middle = 0.5 * (self.x[:-1] + self.x[1:])
            q = q * np.exp(-self.rho * middle)[None, :]
            lasting = lasting * math.exp(-self.rho * self.length)
        return q, lasting, ages + self.length

    def new_unit(self, after: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """``G`` at the gap's nodes, given the cost to go ``after`` (on
        the age grid ``grid``) at its end."""
        rhs = np.empty(self.nodes + 1)
        rhs[:-1] = self.failed_new + self.lasting_new * np.interp(
            self.remaining, grid, after
        )
        rhs[-1] = after[0]
        return self.a_inverse @ rhs

    def kept(self, g_nodes, after, grid, ages=None) -> np.ndarray:
        """``W`` at ``ages`` (the age grid by default)."""
        if ages is None:
            q, lasting, later = self.q, self.lasting, self.later
        else:
            q, lasting, later = self._kept(ages)
        middle = self.failure + 0.5 * (g_nodes[:-1] + g_nodes[1:])
        return q @ middle + lasting * np.interp(later, grid, after)


def through(gap, width: float, mean: float, after, grid):
    """Back through a gap of ``width`` from the cost to go ``after`` at its
    end, in equal pieces of at most ``PIECE`` mean lives (``gap`` gives the
    ``_Gap`` of a width): the first piece, with ``G`` at its nodes and the
    cost to go at its end; and ``W`` at its start."""
    pieces = math.ceil(width / (PIECE * mean))
    shape = gap(width / pieces)
    w = after
    for _ in range(pieces):
        after = w
        g_nodes = shape.new_unit(after, grid)
        w = shape.kept(g_nodes, after, grid)
    return (shape, g_nodes, after), w


class _OpportunityTable:
    """The thresholds at the opportunities of a cycle, from ``origin``
    (a repeated plan's first date: none before it)."""

    def __init__(
        self,
        length,
        times,
        thresholds,
        kinds,
        names,
        origin=0.0,
        prices=None,
        chance=None,
    ):
        self.length, self.times = length, times
        self.thresholds, self.kinds, self.names = thresholds, kinds, names
        self.origin = origin
        self.prices = (
            np.zeros(times.size) if prices is None else np.asarray(prices)
        )
        self.chance = (
            np.zeros(times.size) if chance is None else np.asarray(chance)
        )

    def _index(self, t) -> np.ndarray:
        """The index in ``times`` of the opportunity at each of ``t``
        (within a tolerance), -1 where none falls, or before
        ``origin``."""
        t = np.asarray(t, float)
        index = np.full(t.shape, -1, np.int64)
        if self.times.size == 0:
            return index
        local = np.mod(t, self.length)
        where = np.searchsorted(self.times, local)
        tolerance = 1e-9 * self.length
        for shift in (0, -1):
            i = np.clip(where + shift, 0, self.times.size - 1)
            hit = np.abs(self.times[i] - local) <= tolerance
            hit |= np.abs(self.times[i] - local - self.length) <= tolerance
            hit |= np.abs(self.times[i] - local + self.length) <= tolerance
            index = np.where(hit, i, index)
        before = t < self.origin - tolerance
        return np.where(before, -1, index)

    def at(self, t):
        index = self._index(t)
        if self.times.size == 0:
            return np.full(index.shape, math.inf), index
        found = index >= 0
        i = np.maximum(index, 0)
        out = np.where(found, self.thresholds[i], math.inf)
        kinds = np.where(found, self.kinds[i], -1)
        return out, kinds

    def price_at(self, t: float) -> float:
        """The price of the opportunity at ``t``, ``inf`` if none falls
        there (this table prices no replacement on any day)."""
        index = int(self._index(t))
        return math.inf if index < 0 else float(self.prices[index])

    def next_planned(self, installed, after, oldest):
        """The first opportunity at or after ``after`` (strictly after, if
        the unit was put in then) at which a unit put in at ``installed``
        is replaced, its price and kind; ``(inf, 0.0, None)`` if none
        does. A unit past ``oldest`` (the oldest age worked out) is past
        every threshold, so the opportunities are searched to where the
        unit reaches that age, or a cycle ahead if it already has."""
        if self.times.size == 0:
            return math.inf, 0.0, None
        start = max(after, self.origin)
        first = math.floor((start - self.times[-1]) / self.length)
        end = max(installed + oldest, start) + self.length
        last = math.ceil((end - self.times[0]) / self.length)
        cycles = np.arange(first, last + 1) * self.length
        times = (cycles[:, None] + self.times[None, :]).ravel()
        thresholds = np.tile(self.thresholds, cycles.size)
        prices = np.tile(self.prices, cycles.size)
        kinds = np.tile(self.kinds, cycles.size)
        tolerance = 1e-9 * self.length
        later = (
            (times > after + tolerance)
            if after <= installed
            else (times >= after - tolerance)
        )
        due = later & (times >= self.origin - tolerance)
        due &= times - installed >= thresholds - tolerance
        if not due.any():
            return math.inf, 0.0, None
        i = int(np.argmax(due))
        return float(times[i]), float(prices[i]), self.names[kinds[i]]

    def schedule(self, until, wanted):
        out = []
        cycles = int(math.ceil(until / self.length))
        for c in range(cycles):
            for t, a, k, p in zip(
                self.times, self.thresholds, self.kinds, self.chance
            ):
                time = c * self.length + t
                name = self.names[k]
                if (
                    time >= until
                    or time < self.origin - 1e-9 * self.length
                    or (wanted is not None and name not in wanted)
                ):
                    continue
                out.append((float(time), name, float(a), float(p)))
        return out


def integrated_policy(
    part,
    calendar,
    failure,
    *,
    max_age=None,
    tail="repeat",
    life=None,
    discount_rate=0.0,
):
    """The calendar policy between opportunities in continuous time (see
    the module's docstring). With ``discount_rate`` (continuous, a unit of
    the calendar's time) the thresholds minimise the present value of every
    replacement from a new part at time 0."""
    sf = _survival(part)
    mean = _mean(part, sf)
    rate = float(discount_rate)
    if not calendar.opportunities and rate > 0.0:
        raise NotImplementedError(
            "With no opportunities and no replacement on any day there is "
            "only running to failure: leave discount_rate at 0, or use "
            "method='dp'."
        )
    if not calendar.opportunities:
        rate = run_to_failure(part, failure, 0.0)[0]
        policy = CalendarPolicy(
            cost_rate=rate,
            cost_rate_se=None,
            replacement_rates={"failure": run_to_failure(part, 1.0, 0.0)[0]},
            cost_rates={"failure": rate},
            method="integration",
            basis="exact",
            step=None,
            period=None,
            determined_until=None,
            threshold_only=True,
            settings={"opportunities": 0},
            life=life,
        )
        table = _OpportunityTable(
            1.0, np.array([]), np.array([]), np.array([], np.int64), [ANYTIME]
        )
        return policy._bind(table, [ANYTIME], None, 0.0)
    repeat = None
    if not calendar.periodic:
        if tail != "repeat":
            raise NotImplementedError(
                "method='integration' repeats a plan of given dates past "
                "its last date; for tail='anytime' use method='dp'."
            )
        repeat = calendar._repeat()
    length, times, prices, kinds, names = _cycle(calendar, repeat)
    oldest = max(_age_where(sf, FAR, mean), float(max_age or 0.0))
    gaps = np.diff(np.concatenate([times, [times[0] + length]]))
    # The age grid's spacing a whole fraction of the shortest gap, so that
    # a gap of a whole number of them lands a kept unit on the grid.
    shortest = float(gaps.min())
    spacing = shortest / math.ceil(shortest / (oldest / (AGES - 1)))
    points = int(math.ceil(oldest / spacing)) + 1
    if points > MAX_AGES:
        raise NotImplementedError(
            "method='integration' needs an age grid of at most "
            f"{MAX_AGES} points; gaps of {shortest:g} over ages to "
            f"{oldest:g} need {points}: use method='dp'."
        )
    grid = np.arange(points) * spacing
    # What each part put in costs first, for those dead on arrival.
    dead = dead_cost(part, failure)
    shapes: Dict[float, _Gap] = {}

    def gap(width):
        key = round(width, 9)
        if key not in shapes:
            shapes[key] = _Gap(width, sf, mean, grid, failure + dead, rate)
        return shapes[key]

    def decide(after):
        stretches: list = [None] * times.size
        for k in range(times.size - 1, -1, -1):
            first, w = through(gap, gaps[k], mean, after, grid)
            price = prices[k] + dead
            stretches[k] = replaced_from(first, w, price, grid)
            after = np.minimum(w, price + w[0])
        limits = np.array([ages[i][0] for ages in stretches for i in (0, -1)])
        return stretches, limits, after

    def rule_of(stretches, origin=times[0]):
        """The rule, timed from ``origin``: the first opportunity's time, as
        the values that decide are."""
        since = np.mod(times - origin, length)
        return Rule.of(
            (since[k], a, b, prices[k], names[kinds[k]], False)
            for k, ages in enumerate(stretches)
            for a, b in ages
        )

    stretches, improved = [[(math.inf, math.inf)]] * times.size, 0
    if rate > 0.0 or not never_failing(sf, mean):
        stretches, improved = best_rule(
            decide, rule_of, part, failure, length, rate, grid
        )
    thresholds = np.array([ages[0][0] for ages in stretches])
    upper = all(len(ages) == 1 for ages in stretches)
    # Priced from 0, or from the plan's first date.
    origin = calendar.plan_start or 0.0
    rule = rule_of(stretches, origin)
    found = long_run_cost(part, rule, failure, length)
    rates, spent = _by_kind(names, None, found)
    discounted: Dict[str, float] = {}
    if rate > 0.0:
        npv = discounted_cost(part, rule, failure, length, rate)
        discounted = {"discount_rate": rate, "npv": npv, "eac": rate * npv}
    policy = CalendarPolicy(
        cost_rate=found.cost,
        cost_rate_se=None,
        replacement_rates=rates,
        cost_rates=spent,
        method="integration",
        basis="exact",
        step=None,
        period=length,
        determined_until=None,
        threshold_only=upper,
        settings={
            "improved": improved,
            "nodes": NODES,
            "ages": int(grid.size),
            "max_age": oldest,
            "opportunities": int(times.size),
            "tail": tail if repeat is not None else None,
            "repeat": repeat,
        },
        life=life,
        **discounted,
    )
    of = np.repeat(np.arange(times.size), [len(ages) for ages in stretches])
    chances = np.bincount(of, found.each, minlength=times.size)
    table = _OpportunityTable(
        length, times, thresholds, kinds, names, origin, prices, chances
    )
    return policy._bind(table, names, None, oldest)


def replaced_from(first, w, price, grid):
    """The ages from and until which replacing at an opportunity (at
    ``price``) beats keeping the part, ``W(a) > price + W(0)``: a pair for
    each stretch of them, by bisection between the age grid's points
    (``first`` and ``w`` are ``through``'s)."""
    shape, g_nodes, after = first
    replace = price + w[0]
    act = replace < w
    edges = []
    for i in np.flatnonzero(np.diff(act, prepend=False)).tolist():
        lo, hi = grid[max(i - 1, 0)], grid[i]
        for _ in range(HALVINGS if i else 0):
            middle = 0.5 * (lo + hi)
            value = shape.kept(g_nodes, after, grid, np.array([middle]))[0]
            if (replace < value) == act[i]:
                hi = middle
            else:
                lo = middle
        edges.append(float(hi))
    if not edges:
        return [(math.inf, math.inf)]
    if len(edges) % 2:
        edges.append(math.inf)
    return list(zip(edges[::2], edges[1::2]))
