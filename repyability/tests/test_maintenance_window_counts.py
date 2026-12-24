"""How many failures and planned replacements fall in each of a run of
windows, for a part or a fleet, and what several parts cost together (UC-98
of ``repyability/maintenance/README.md``): ``NonRepairable.counts_by_window``
and ``total_cost_by_window``.
"""

import json
import math
import warnings
from datetime import date
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import surpyval as surv
from scipy.signal import convolve2d
from scipy.stats import poisson

import repyability.maintenance._window_total as window_total
from repyability import (
    CountDistribution,
    NonRepairable,
    Opportunities,
    Opportunity,
    RepairableRBD,
    TotalCostDistribution,
    TotalWindowCosts,
    WindowCounts,
    total_cost_by_window,
)
from repyability.maintenance import InspectionRounds
from repyability.schedule import Recurrence

EDGES = [263.0, 629.0, 994.0, 1359.0]  # UC-9's four years from now
POLICIES = [
    {},
    {"every": 298.0, "resets": True},
    {"every": 180.0, "resets": False},
]


def weibull(scale, shape, **costs):
    return NonRepairable(surv.Weibull.from_params([scale, shape]), **costs)


def exponential(rate, **costs):
    return NonRepairable(surv.Exponential.from_params([rate]), **costs)


@pytest.fixture
def pump():
    """UC-98's pump: no prices."""
    return weibull(30_000.0, 2.4)


def table(window, rows, columns):
    """The window's chances of ``rows`` failures and ``columns`` planned
    replacements, 0 for those left out."""
    out = np.zeros((len(rows), len(columns)))
    for r, i in enumerate(rows):
        for c, j in enumerate(columns):
            r0, c0 = i - window.failures[0], j - window.planned[0]
            if 0 <= r0 < len(window.failures) and 0 <= c0 < len(
                window.planned
            ):
                out[r, c] = window.probabilities[r0, c0]
    return out


# -- the use case's tables ----------------------------------------------------


def test_the_pump_and_the_fleet_by_hand(pump):
    # By hand: each age's table read off cost_by_window's at made-up
    # prices, and the 240 pumps' convolved one by one.
    kw = {"width": 2190.0, "count": 8, "every": 15_000.0, "resets": True}
    one = pump.counts_by_window(age=9000.0, **kw)
    assert one.expected_failures[[0, 1, 2, 3, 7]] == pytest.approx(
        [0.0375, 0.0474, 0.0414, 0.0043, 0.0376], abs=5e-5
    )
    assert one.expected_planned[[0, 1, 2, 3, 7]] == pytest.approx(
        [0.0, 0.0, 0.8747, 0.0, 0.0323], abs=5e-5
    )
    fleet = pump.counts_by_window(
        age=[420.0 * k for k in range(1, 36)], units=[7] * 30 + [6] * 5, **kw
    )
    assert fleet.units == 240
    for window, failures, planned, pumps in (
        (0, (6.6, 4, 6, 10), (29.1, 28, 29, 30), (35.7, 33, 36, 39)),
        (1, (6.5, 3, 6, 10), (32.2, 30, 32, 34), (38.8, 35, 39, 42)),
        (3, (6.3, 3, 6, 10), (36.0, 33, 36, 39), (42.3, 38, 42, 46)),
        (7, (6.6, 3, 6, 10), (30.0, 26, 30, 34), (36.6, 32, 37, 41)),
        (
            8,
            (51.4, 43, 51, 60),
            (245.6, 239, 246, 252),
            (296.9, 292, 297, 302),
        ),
    ):
        out = (fleet.windows + [fleet.total])[window]
        assert out.failure_percentiles.tolist() == list(failures[1:])
        assert out.planned_percentiles.tolist() == list(planned[1:])
        assert out.replacement_percentiles.tolist() == list(pumps[1:])
        assert [
            round(m, 1)
            for m in (
                out.expected_failures,
                out.expected_planned,
                out.expected_replacements,
            )
        ] == [failures[0], planned[0], pumps[0]]


def test_the_machine_by_hand():
    # By hand: the five parts' costs and chances combined in a dictionary
    # of totals.
    kw = {"width": 2190.0, "count": 4}
    prices = {"planned_cost": 950.0, "unplanned_cost": 6400.0}
    parts = [
        weibull(24_000.0, 2.2, **prices).cost_by_window(
            every=12_000.0, resets=True, age=7000.0, **kw
        ),
        weibull(9000.0, 1.4, unplanned_cost=2150.0).cost_by_window(
            age=2500.0, **kw
        ),
        weibull(40_000.0, 3.0, unplanned_cost=3800.0).cost_by_window(
            age=21_000.0, **kw
        ),
        weibull(
            6000.0, 3.5, planned_cost=180.0, unplanned_cost=1250.0
        ).cost_by_window(every=4380.0, resets=False, age=1000.0, **kw),
        weibull(60_000.0, 1.1, unplanned_cost=14_500.0).cost_by_window(
            age=15_000.0, **kw
        ),
    ]
    machine = total_cost_by_window(parts, budget=10_000.0)
    assert machine.moved == 0.0
    for window, mean, deviation, percentiles, above in zip(
        machine.windows + [machine.total],
        [1637.64, 2088.60, 2408.74, 1854.22, 7989.20],
        [3328.88, 3446.65, 3202.89, 3202.82, 6336.16],
        [
            [0.0, 0.0, 5050.0],
            [180.0, 180.0, 6580.0],
            [950.0, 950.0, 4750.0],
            [180.0, 180.0, 3980.0],
            [2560.0, 5960.0, 17_960.0],
        ],
        [0.0377, 0.0393, 0.0370, 0.0365, 0.2427],
    ):
        assert window.mean == pytest.approx(mean, abs=0.01)
        assert window.standard_deviation == pytest.approx(deviation, abs=0.01)
        assert window.percentiles.tolist() == percentiles
        assert window.probability_above_budget == pytest.approx(
            above, abs=5e-5
        )
    assert machine.total.expected_failures == pytest.approx(2.0959, abs=5e-5)
    assert machine.total.expected_planned == pytest.approx(2.8597, abs=5e-5)


# -- closed forms -------------------------------------------------------------


@pytest.mark.parametrize("age", [0.0, 40.0])
def test_an_exponential_life_run_to_failure_is_poisson(age):
    # With a constant rate the failures in each window are Poisson,
    # whatever the age and the windows before.
    out = exponential(0.01).counts_by_window([100.0, 250.0, 300.0], age=age)
    lengths = [100.0, 150.0, 50.0, 300.0]
    assert out.policy == "run to failure" and out.units == 1
    for window, length in zip(out.windows + [out.total], lengths):
        assert window.planned.tolist() == [0]
        assert window.failures[0] == 0
        expected = poisson.pmf(window.failures, 0.01 * length)
        error = np.abs(window.failure_probabilities - expected).max()
        assert error <= window.precision
        assert window.precision < 1e-5
        assert window.expected_failures == pytest.approx(0.01 * length, 1e-5)
        percentiles = poisson.ppf([0.1, 0.5, 0.9], 0.01 * length)
        assert window.failure_percentiles.tolist() == percentiles.tolist()


def test_a_fleet_of_exponential_units_is_poisson_too():
    # n units of rate r: Poisson(n r w) failures, of any ages. The tails
    # hold to the same absolute error as the middle, and past the counts
    # kept there is less than the precision says.
    fleet = exponential(0.001).counts_by_window(
        width=100.0, count=3, age=[0.0, 70.0, 3000.0], units=[60, 25, 40]
    )
    assert fleet.units == 125
    for window, w in zip(fleet.windows + [fleet.total], [1, 1, 1, 3]):
        mean = 125 * 0.1 * w
        expected = poisson.pmf(window.failures, mean)
        error = np.abs(window.failure_probabilities - expected).max()
        assert error <= window.precision < 1e-6
        outside = 1.0 - expected.sum()
        assert -1e-12 <= outside < window.precision + 1e-12
        assert window.expected_failures == pytest.approx(mean, rel=1e-6)


def test_block_replacement_of_exponential_units():
    # Planned at fixed times, so their number is known; the failures stay
    # Poisson. Planned at 30, 80, 130, ... for 3 units, and at 10, 60, 110,
    # ... for 2: the one at 210 is the last window's, those at 280 none's.
    fleet = exponential(0.01).counts_by_window(
        width=70.0,
        count=4,
        every=50.0,
        resets=False,
        age=[5.0, 9.0],
        units=[3, 2],
        since_renewal=[20.0, 40.0],
    )
    times = np.repeat([30.0, 10.0], [3, 2])[:, None] + 50.0 * np.arange(6)
    planned = [
        int(np.sum((times >= start) & (times < start + 70.0)))
        for start in (0.0, 70.0, 140.0, 210.0)
    ]
    assert [w.planned.tolist() for w in fleet.windows] == [
        [n] for n in planned
    ]
    assert fleet.expected_planned == pytest.approx(planned, rel=1e-12)
    assert fleet.total.planned.tolist() == [sum(planned)]
    for window in fleet.windows:
        expected = poisson.pmf(window.failures, 5 * 0.7)
        error = np.abs(window.failure_probabilities - expected).max()
        assert error <= window.precision < 1e-5
        # The two together: the failures, past the planned ones.
        assert window.replacements.tolist() == (
            (window.failures + window.planned[0]).tolist()
        )


def uniforms(n, x):
    """The chance that ``n`` uniforms on [0, 1) add up to ``x`` or less, in
    fractions (Irwin and Hall)."""
    if n == 0:
        return Fraction(int(x >= 0))
    if x <= 0 or x >= n:
        return Fraction(int(x > 0))
    terms = (
        (-1) ** k * math.comb(n, k) * (x - k) ** n for k in range(int(x) + 1)
    )
    return sum(terms, Fraction(0)) / math.factorial(n)


def gaps(rate, T, age, window, failures, planned):
    """The chance of ``failures`` (rows) and ``planned`` replacements
    (columns) in ``[0, window)`` for an exponential life under age
    replacement at ``T``, from ``age``: exact, in closed form.

    Given ``i`` failures they are uniform over the window, and the planned
    replacements are the whole ``T``s that fit in each of the ``i + 1``
    gaps, the first longer by the age. Take ``j`` whole ``T``s out of the
    gaps, in any of ``C(i + j, i)`` ways, and what is left of each is
    uniform on ``[0, T)``: the first ``i`` add up to what leaves the last
    in ``[0, T)`` too. With none taken from the first, what is left of it
    is the age or more: the ``C(i - 1 + j, i - 1)`` ways with less are
    taken off."""
    out = np.zeros((len(failures), len(planned)))
    here, T, window, age = math.exp(-rate * window), *map(
        Fraction, (T, window, age)
    )
    for r, i in enumerate(failures):
        for c, j in enumerate(planned):
            s = (window + age) / T - j  # what is left, in Ts
            if i == 0:  # (one due at the window's end is the next one's)
                out[r, c] = here * (0 < s <= 1)
                continue
            ways = math.comb(i + j, i) * (uniforms(i, s) - uniforms(i, s - 1))
            less = uniforms(i, s) - uniforms(i, s - age / T)
            ways -= math.comb(i - 1 + j, i - 1) * less
            out[r, c] = here * float(ways) * (rate * float(T)) ** i
    return out


def gaps_later(rate, T, start, window, failures, planned):
    """``gaps`` for the window ``[start, start + window)`` of a part new
    now: over its age at ``start``, which is ``start``'s own past the last
    whole ``T`` if nothing failed, or that of the last failure ``d`` before
    ``start``, of density ``rate exp(-rate d)``."""
    age = start % T
    if min(age, T - age) < 1e-9 * T:  # due just then: this window's
        age = T
    out = math.exp(-rate * start) * gaps(
        rate, T, age, window, failures, planned
    )
    # Between the ages where a term starts or a replacement leaves the
    # window, the chance is smooth: Gauss's rule on each piece.
    cuts = sorted({0.0, start % T, -window % T, T})
    nodes, weights = np.polynomial.legendre.leggauss(8)
    for low, high in zip(cuts, cuts[1:]):
        for x, w in zip(nodes, weights):
            u = low + (high - low) * (x + 1.0) / 2.0
            since = u + T * np.arange(int(start / T) + 1)
            density = rate * np.exp(-rate * since[since < start]).sum()
            if density > 0.0:
                chance = gaps(rate, T, u, window, failures, planned)
                out += w * (high - low) / 2.0 * density * chance
    return out


@pytest.mark.parametrize("age", [0.0, 0.375, 1.0])
def test_age_replacement_of_an_exponential_life_in_closed_form(age):
    part = exponential(0.3)
    rows = range(5)
    window = part.counts_by_window([6.75], 1.0, resets=True, age=age).total
    planned = range(9)
    expected = gaps(0.3, 1.0, age, 6.75, rows, planned)
    assert expected.sum() == pytest.approx(poisson.cdf(4, 2.025), rel=1e-12)
    error = np.abs(table(window, rows, planned) - expected).max()
    assert error <= window.precision < 1e-5


def test_a_later_window_in_closed_form():
    # The part's age at the window's start is one more thing that varies.
    # 7 is a planned time: with no failure the one due then is the third
    # window's.
    out = exponential(0.3).counts_by_window([2.5, 7.0, 9.25], 1.0, resets=True)
    for window in out.windows[1:]:
        expected = gaps_later(
            0.3, 1.0, window.start, window.window, range(4), range(7)
        )
        error = np.abs(table(window, range(4), range(7)) - expected).max()
        assert error <= window.precision < 1e-5


# -- many planned replacements ------------------------------------------------


def test_twenty_thousand_planned_replacements():
    # A part replaced every hour for 20,000 hours, in one window and in
    # several: 2 failures expected, against the closed form.
    part, rate = exponential(1e-4), 1e-4
    ends = [5000.5, 12_000.25, 20_000.0]
    out = part.counts_by_window(ends, 1.0, resets=True)
    rows = range(6)
    for window in out.windows + [out.total]:
        assert len(window.planned) < 40 and len(window.failures) < 25
        last = window.planned[-1]
        planned = range(last - 12, last + 2)
        if window.start == 0.0:
            expected = gaps(rate, 1.0, 0.0, window.window, rows, planned)
        else:
            expected = gaps_later(
                rate, 1.0, window.start, window.window, rows, planned
            )
        error = np.abs(table(window, rows, planned) - expected).max()
        assert error <= window.precision < 1e-5
        # A failure costs the planned replacements some part of an
        # interval, half of one on average.
        assert window.expected_failures == pytest.approx(
            rate * window.window, rel=1e-6
        )
    # ``i`` failures are uniform over the 20,000 intervals, and what is
    # left of the ``i + 1`` gaps between adds up to ``(i + 1) / 2`` of one
    # on average, or to 1 with no failure (the one due at the end is the
    # next window's).
    expected = 20_000.0 - (2.0 + 1.0) / 2.0 - math.exp(-2.0) / 2.0
    assert out.total.expected_planned == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("age", [0.0, 292.0])
def test_many_intervals_have_the_expected_numbers_of_a_diagram(age):
    # The same part as a diagram's one component, worked out by its
    # renewal equation: over 60 intervals the counts lost up to 0.4
    # failures (with a part due now, without a word in the precision).
    T, span = 292.0, 292.0 * 60.37
    life = surv.Weibull.from_params([365.0, 2.0])
    part = NonRepairable(life).counts_by_window(
        [span], T, resets=True, age=age
    )
    diagram = RepairableRBD(
        [("s", "part"), ("part", "t")],
        {
            "part": {
                "reliability": life,
                "repairability": "instant",
                "preventive": {"policy": "age", "interval": T},
            }
        },
    )
    events = diagram.expected_events(span)
    failures = events.node_failures["part"]
    planned = events.node_preventive["part"]
    # Due now, it is replaced at once and is then as from new.
    assert part.total.expected_failures == pytest.approx(failures, abs=1e-3)
    assert part.total.expected_planned == pytest.approx(
        planned + (age > 0.0), abs=1e-3
    )


# -- a plain simulation -------------------------------------------------------


def played(rng, n, scale, shape, ends, *, T=np.inf, resets=True, age=0.0):
    """``n`` histories of one Weibull unit, an event at a time: its
    failures and its planned replacements in each window. Under block
    replacement the unit is its age into the interval."""
    ends = np.asarray(ends, dtype=float)
    counts = np.zeros((2, len(ends) + 1, n), dtype=int)

    def life(used):
        """The life left of units ``used`` old."""
        worn = (used / scale) ** shape + rng.exponential(size=n)
        return scale * worn ** (1.0 / shape) - used

    fails = life(np.full(n, age))
    due = np.full(n, max(T - age, 0.0))
    while (np.minimum(fails, due) < ends[-1]).any():
        failed = fails < due
        when = np.minimum(fails, due)
        window = np.searchsorted(ends, when, side="right")
        counts[np.where(failed, 0, 1), window, np.arange(n)] += 1
        fails = when + life(np.zeros(n))
        due = when + T if resets else np.where(failed, due, due + T)
    return counts[0, :-1], counts[1, :-1]


def close(mean, samples, precision=0.0):
    """Whether ``mean`` is within four standard errors of the samples'."""
    error = np.std(samples, ddof=1) / math.sqrt(len(samples))
    return abs(np.mean(samples) - mean) <= 4.0 * error + precision


def compare(out, failures, planned):
    """The windows' expected numbers and chances (those of 25 histories or
    more) against the simulation's."""
    n = failures.shape[1]
    whole = failures.sum(axis=0), planned.sum(axis=0)
    for window, f, j in zip(
        out.windows + [out.total],
        [*failures, whole[0]],
        [*planned, whole[1]],
    ):
        off = window.precision
        assert close(window.expected_failures, f, 1e-9)
        assert close(window.expected_planned, j, 1e-9)
        assert close(window.expected_replacements, f + j, 1e-9)
        checked = 0
        for r, c in np.argwhere(window.probabilities * n >= 25.0):
            here = (f == window.failures[r]) & (j == window.planned[c])
            p = window.probabilities[r, c]
            assert abs(here.mean() - p) <= (
                4.0 * math.sqrt(p * (1.0 - p) / n) + off
            )
            checked += 1
        assert checked > 0


@pytest.mark.parametrize("policy", POLICIES)
def test_a_part_against_a_plain_simulation(policy):
    out = weibull(365.0, 2.0).counts_by_window(EDGES, age=120.0, **policy)
    failures, planned = played(
        np.random.default_rng(980),
        40_000,
        365.0,
        2.0,
        EDGES,
        T=policy.get("every", np.inf),
        resets=policy.get("resets", True),
        age=120.0,
    )
    compare(out, failures, planned)


def test_many_short_intervals_against_a_plain_simulation():
    # 400 planned replacements between a few failures of a worn life.
    ends = [130.0, 150.5, 400.0]
    out = weibull(100.0, 1.5).counts_by_window(ends, 1.0, resets=True, age=0.4)
    failures, planned = played(
        np.random.default_rng(981), 20_000, 100.0, 1.5, ends, T=1.0, age=0.4
    )
    compare(out, failures, planned)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_fleet_of_mixed_ages_against_a_plain_simulation(policy):
    ages, units = [150.0, 10.0, 75.0], [2, 4, 3]
    out = weibull(365.0, 2.0).counts_by_window(
        EDGES, age=ages, units=units, **policy
    )
    rng = np.random.default_rng(982)
    failures, planned = 0, 0
    for age, number in zip(ages, units):
        for _ in range(number):
            f, j = played(
                rng,
                20_000,
                365.0,
                2.0,
                EDGES,
                T=policy.get("every", np.inf),
                resets=policy.get("resets", True),
                age=age,
            )
            failures, planned = failures + f, planned + j
    assert out.units == 9
    compare(out, failures, planned)


# -- a fleet and its units ----------------------------------------------------


def whole(window):
    """The window's table from no failures and no planned replacements."""
    rows, columns = window.failures[-1] + 1, window.planned[-1] + 1
    return table(window, range(rows), range(columns))


def one_by_one(units):
    """The counts of independent units, each a table from 0, by adding up
    every pair of counts (no FFT): their table, from 0."""
    P = np.ones((1, 1))
    for unit in units:
        P = convolve2d(P, unit)
    return P


@pytest.mark.parametrize("policy", POLICIES)
def test_a_fleet_is_its_units_one_by_one(pump, policy):
    if policy:
        policy = {**policy, "every": 13_140.0}
    ages, units = [1000.0, 6500.0, 12_000.0], [3, 1, 2]
    kw = {"width": 2190.0, "count": 5, **policy}
    fleet = pump.counts_by_window(age=ages, units=units, **kw)
    alone = [pump.counts_by_window(age=age, **kw) for age in ages]
    for k in range(6):
        window = (fleet.windows + [fleet.total])[k]
        each = [(a.windows + [a.total])[k] for a in alone]
        members = [unit for unit, n in zip(each, units) for _ in range(n)]
        P, kept = one_by_one(map(whole, members)), whole(window)
        error = np.abs(kept - P[: kept.shape[0], : kept.shape[1]])
        # (Each unit alone is on a grid of its own.)
        allowed = window.precision + sum(u.precision for u in members)
        assert error.max() <= allowed < 1e-5
        for name in ("expected_failures", "expected_planned"):
            added = sum(n * getattr(u, name) for u, n in zip(each, units))
            assert getattr(window, name) == pytest.approx(added, abs=1e-6)


def test_like_units_are_added_up_as_one_by_one():
    # 90 units of one age, by repeated squaring and FFT, against each pair
    # of counts multiplied (from cost_by_window's whole table of one).
    part = weibull(30_000.0, 2.4, planned_cost=1.0, unplanned_cost=2.0)
    kw = {
        **{"width": 2190.0, "count": 3, "every": 15_000.0},
        **{"resets": True, "age": 11_000.0},
    }
    units = part.cost_by_window(**kw)
    fleet = part.counts_by_window(units=90, **kw)
    # Each time units are added up less than 1e-13 is left out at each of
    # the table's four ends, and what 2, 4, ... 64 of them leave out goes
    # into every such group of the 90.
    most = 4e-13 * sum(90.0 / group for group in (1, 2, 4, 8, 16, 32, 64))
    for one, many in zip(units.windows, fleet.windows):
        P = one_by_one([one.probabilities] * 90)
        left_out = P.sum() - many.probabilities.sum()
        assert left_out < most and left_out <= many.precision
        # No chance is short by more than that, and none is over, but for
        # rounding: a product's by FFT, some 1e-15 (how much depends on the
        # processor), in every one of the up to 90 units added up from it.
        rounding = 90 * 1e-15
        kept = whole(many)
        short = P[: kept.shape[0], : kept.shape[1]] - kept
        inside = kept > 0.0
        assert -rounding < short[inside].min()
        assert short[inside].max() < left_out + rounding
        assert many.expected_failures == 90 * one.expected_failures
        assert many.expected_planned == 90 * one.expected_planned


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("sampled", [False, True])
def test_a_fleet_of_one_is_the_part_to_the_bit(pump, policy, sampled):
    kw = {"width": 100.0, "count": 4, **policy}
    if sampled:
        kw.update(method="simulate", mc_samples=500, seed=98)
    part = pump.counts_by_window(age=70.0, **kw)
    fleet = pump.counts_by_window(age=[70.0], units=[1], **kw)
    assert fleet.to_dict() == part.to_dict()


def test_the_order_and_the_split_of_a_fleet_change_nothing(pump):
    kw = {"width": 2190.0, "count": 2, "every": 15_000.0, "resets": True}
    fleet = pump.counts_by_window(
        age=[9000.0, 2000.0, 7000.0], units=[3, 2, 0], **kw
    )
    again = pump.counts_by_window(
        age=[2000.0, 9000.0, 9000.0, 2000.0], units=[1, 1, 2, 1], **kw
    )
    assert fleet.units == again.units == 5
    assert fleet.to_dict() == again.to_dict()
    # One number of units is that many at each age.
    each = pump.counts_by_window(age=[2000.0, 9000.0], units=2, **kw)
    assert each.units == 4


def test_a_large_fleet_keeps_a_small_table(pump):
    # 1,000 units over 60 months, some 530 failures and 2,550 planned
    # replacements: a table is as large as the counts vary, not as they are.
    fleet = pump.counts_by_window(
        width=730.0,
        count=60,
        every=15_000.0,
        resets=True,
        age=[1000.0, 5000.0, 9000.0, 13_000.0],
        units=250,
    )
    assert fleet.units == 1000
    windows = fleet.windows
    assert sum(w.probabilities.size for w in windows) < 200_000
    total = fleet.total
    for name, counts in (
        ("failure", total.failures),
        ("planned", total.planned),
    ):
        # (A chance of 1e-16 is 8.2 standard deviations of a normal's out.)
        chances = getattr(total, f"{name}_probabilities")
        mean = chances @ counts
        spread = math.sqrt(chances @ (counts - mean) ** 2)
        assert mean > 500.0 and spread < math.sqrt(mean)
        assert counts[0] > mean - 9.0 * spread
        assert counts[-1] < mean + 9.0 * spread
    for w in windows + [total]:
        assert w.probabilities.shape == (len(w.failures), len(w.planned))
        assert w.failure_probabilities == pytest.approx(
            w.probabilities.sum(axis=1)
        )
        # What is left out is in the precision, and next to nothing.
        missing = 1.0 - w.probabilities.sum()
        assert abs(missing) < 1e-9 and missing <= w.precision
        assert w.replacements[0] == w.failures[0] + w.planned[0]
        assert w.replacements[-1] == w.failures[-1] + w.planned[-1]
        # The expected numbers are the units' own, and the table's.
        assert w.failure_probabilities @ w.failures == pytest.approx(
            w.expected_failures, rel=1e-9
        )
        assert w.replacement_probabilities @ w.replacements == pytest.approx(
            w.expected_replacements, rel=1e-9
        )


# -- the counts and the costs -------------------------------------------------


@pytest.mark.parametrize("policy", POLICIES)
def test_cost_by_window_prices_these_counts_to_the_bit(policy):
    # Prices no two outcomes share, so that each chance is its cost's.
    priced = weibull(365.0, 2.0, planned_cost=1.0, unplanned_cost=1000.0)
    bare = weibull(365.0, 2.0)
    kw = {"age": 120.0, **policy}
    costs = priced.cost_by_window(EDGES, **kw)
    counts = bare.counts_by_window(EDGES, **kw)
    planned_cost = 1.0 if policy else 0.0
    for cost, count in zip(
        costs.windows + [costs.total], counts.windows + [counts.total]
    ):
        rows = slice(count.failures[0], count.failures[-1] + 1)
        columns = slice(count.planned[0], count.planned[-1] + 1)
        kept = cost.probabilities[rows, columns]
        assert np.array_equal(kept, count.probabilities)
        assert cost.expected_failures == count.expected_failures
        assert cost.expected_planned == count.expected_planned
        # Less than 1e-13 is left out at each end, and is in the precision
        # with what else is missing from 1.
        assert cost.probabilities.sum() - kept.sum() < 4e-13
        missing, missed = (
            max(1.0 - P.sum(), 0.0) for P in (kept, cost.probabilities)
        )
        assert count.precision == pytest.approx(
            cost.precision + missing - missed, abs=1e-15
        )
        chance = dict(zip(cost.costs, cost.cost_probabilities))
        for r, i in enumerate(count.failures):
            for c, j in enumerate(count.planned):
                amount = 1000.0 * i + planned_cost * j
                assert chance.get(amount, 0.0) == count.probabilities[r, c]


@pytest.mark.parametrize("policy", POLICIES)
def test_simulated_counts_are_the_histories_cost_by_window_prices(policy):
    priced = weibull(365.0, 2.0, planned_cost=1.0, unplanned_cost=10.0)
    kw = {
        **{"age": 120.0, "method": "simulate", "mc_samples": 800, "seed": 5},
        **policy,
    }
    costs = priced.cost_by_window(EDGES, **kw)
    counts = weibull(365.0, 2.0).counts_by_window(EDGES, **kw)
    assert counts.method == "simulated" and counts.n_simulations == 800
    assert counts.precision is None and counts.windows[0].precision is None
    for cost, count in zip(costs.windows, counts.windows):
        rows = slice(count.failures[0], count.failures[-1] + 1)
        columns = slice(count.planned[0], count.planned[-1] + 1)
        kept = cost.probabilities[rows, columns]
        assert np.array_equal(kept, count.probabilities)
        assert cost.expected_failures == pytest.approx(
            count.expected_failures, rel=1e-12
        )


def test_a_simulated_fleet_against_the_numerical():
    part = weibull(365.0, 2.0)
    kw = {
        "every": 298.0,
        "resets": True,
        "age": [150.0, 10.0],
        "units": [3, 4],
    }
    exact = part.counts_by_window(EDGES, **kw)
    drawn = part.counts_by_window(
        EDGES, method="simulate", mc_samples=20_000, seed=983, **kw
    )
    again = part.counts_by_window(
        EDGES, method="simulate", mc_samples=20_000, seed=983, **kw
    )
    assert drawn.to_dict() == again.to_dict()
    assert drawn.units == 7 and drawn.precision is None
    for a, b in zip(
        exact.windows + [exact.total], drawn.windows + [drawn.total]
    ):
        for name in ("failure", "planned", "replacement"):
            expected = name + "s" if name != "planned" else name
            counts = getattr(b, expected)
            chances = getattr(b, f"{name}_probabilities")
            mean = chances @ counts
            error = math.sqrt(chances @ (counts - mean) ** 2 / 20_000)
            assert getattr(b, f"expected_{expected}") == pytest.approx(mean)
            exactly = getattr(a, f"expected_{expected}")
            assert abs(exactly - mean) <= 4.0 * error + 1e-9


# -- a calendar policy --------------------------------------------------------


@pytest.fixture(scope="module")
def on_calendar():
    """A part, and its policy over quarterly stops and a yearly shut."""
    part = weibull(
        1000.0,
        2.5,
        planned_cost=4.0,
        unplanned_cost=20.0,
        opportunity_costs={"quarterly": 3.0, "annual": 1.0},
    )
    stops = Opportunities(
        [
            Opportunity("quarterly", period=91.0, offset=30.0),
            Opportunity("annual", period=364.0, offset=300.0),
        ],
        any_day=False,
    )
    return part, part.optimal_opportunity_policy(stops)


def test_a_calendar_policy_s_counts_and_kinds(on_calendar):
    part, policy = on_calendar
    ends = [400.0, 900.0, 1500.0]
    costs = part.cost_by_window(ends, calendar=policy, age=700.0)
    counts = part.counts_by_window(ends, calendar=policy, age=700.0)
    assert counts.policy == "calendar"
    for cost, count in zip(
        costs.windows + [costs.total], counts.windows + [counts.total]
    ):
        rows = slice(count.failures[0], count.failures[-1] + 1)
        columns = slice(count.planned[0], count.planned[-1] + 1)
        kept = cost.probabilities[rows, columns]
        assert np.array_equal(kept, count.probabilities)
        # Every kind together in the counts; each kind's expected number
        # from the outcomes by kind.
        by_kind = dict.fromkeys(["quarterly", "annual"], 0.0)
        for outcome in cost.outcomes():
            for kind, number in outcome["planned"].items():
                by_kind[kind] += number * outcome["probability"]
        assert set(count.expected_by_kind) == {"quarterly", "annual"}
        assert count.expected_by_kind == pytest.approx(by_kind, abs=1e-9)
        assert sum(count.expected_by_kind.values()) == pytest.approx(
            count.expected_planned, abs=1e-12
        )


def test_a_fleet_on_one_calendar(on_calendar):
    part, policy = on_calendar
    ends = [400.0, 900.0]
    kw = {"calendar": policy}
    fleet = part.counts_by_window(ends, age=[700.0, 0.0], units=[2, 1], **kw)
    old, new = (
        part.counts_by_window(ends, age=age, **kw) for age in (700.0, 0.0)
    )
    for window, a, b in zip(fleet.windows, old.windows, new.windows):
        P = one_by_one(map(whole, [a, a, b]))
        got = table(window, range(P.shape[0]), range(P.shape[1]))
        # (One grid, the policy's; less than 1e-13 left out at each end of
        # each unit's and of each of the two sums.)
        assert np.abs(got - P).max() < 5 * 4e-13
        for kind, expected in window.expected_by_kind.items():
            each = (w.expected_by_kind.get(kind, 0.0) for w in (a, a, b))
            assert expected == pytest.approx(sum(each), abs=1e-12)
    drawn = part.counts_by_window(
        ends,
        age=[700.0, 0.0],
        units=[2, 1],
        method="simulate",
        mc_samples=2000,
        seed=984,
        **kw,
    )
    for a, b in zip(fleet.windows, drawn.windows):
        mean = b.replacement_probabilities @ b.replacements
        spread = b.replacement_probabilities @ (b.replacements - mean) ** 2
        error = math.sqrt(spread / 2000)
        assert abs(a.expected_replacements - mean) <= 4.0 * error + 1e-9
        assert sum(b.expected_by_kind.values()) == pytest.approx(
            b.expected_planned
        )


def test_a_policy_on_real_dates():
    # Windows that end on dates, from the policy's own now and age; a
    # fleet gives its ages.
    part = weibull(730.0, 2.0, planned_cost=100.0, unplanned_cost=400.0)
    shut = Opportunity("shut", Recurrence.yearly(month="March", day=1))
    policy = part.optimal_opportunity_policy(
        Opportunities([shut], any_day=False),
        now="2026-01-01",
        age=200.0,
        unit="days",
    )
    ends = [date(2026, 12, 31), date(2027, 12, 31)]
    costs = part.cost_by_window(ends, policy=policy)
    counts = part.counts_by_window(ends, policy=policy)
    assert counts.ends.tolist() == costs.ends.tolist() == [365.0, 730.0]
    for cost, count in zip(costs.windows, counts.windows):
        assert count.expected_failures == cost.expected_failures
        # (By the opportunity's own name, a leap year's shut or not.)
        assert count.expected_by_kind == {
            "shut": pytest.approx(cost.expected_planned, abs=1e-12)
        }
    assert counts.expected_planned[1] > 0.5
    drawn = part.counts_by_window(
        ends, policy=policy, method="simulate", mc_samples=200, seed=1
    )
    assert set(drawn.windows[1].expected_by_kind) == {"shut"}
    fleet = part.counts_by_window(ends, policy=policy, age=[200.0, 200.0])
    assert fleet.units == 2
    assert fleet.expected_failures.tolist() == [
        2 * w.expected_failures for w in counts.windows
    ]


# -- the unit of time ---------------------------------------------------------


@pytest.mark.parametrize("unit", [1e-6, 1 / 24, 1 / 3, 0.7, 1e6])
@pytest.mark.parametrize("resets", [True, False])
def test_the_unit_of_time_changes_nothing(unit, resets):
    # Quarters, and a policy of every second quarter: each planned
    # replacement falls on a window's end, and so in the window after,
    # however the unit rounds the two.
    def counts(u):
        return weibull(8000.0 * u, 2.2).counts_by_window(
            [2190.0 * u * k for k in (1, 2, 3, 4, 6, 8)],
            4380.0 * u,
            resets=resets,
            age=[0.0, 1000.0 * u],
            units=[2, 3],
            since_renewal=None if resets else 0.0,
        )

    hours, other = counts(1.0), counts(unit)
    for a, b in zip(
        hours.windows + [hours.total], other.windows + [other.total]
    ):
        # (Whether a count of a chance of 1e-16 is listed is rounding's.)
        for name in ("failure", "planned"):
            counts_of = "failures" if name == "failure" else "planned"
            listed = [
                getattr(w, counts_of)[
                    getattr(w, f"{name}_probabilities") > 1e-14
                ].tolist()
                for w in (a, b)
            ]
            assert listed[0] == listed[1]
        kept = tuple(map(min, zip(a.probabilities.shape, whole(b).shape)))
        assert whole(b)[: kept[0], : kept[1]] == pytest.approx(
            whole(a)[: kept[0], : kept[1]], abs=1e-10
        )
        assert b.precision == pytest.approx(a.precision, abs=1e-10)
    if not resets:  # known: at 4,380 and 8,760 (and 13,140) for each unit
        assert other.expected_planned == pytest.approx([0, 0, 5, 0, 5, 5])


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("T", [0.1, 0.3, 1 / 3, 0.6, 0.7])
def test_a_sure_number_of_replacements_in_any_unit(T, sampled):
    # A part that all but never fails: of ``n`` intervals the last
    # replacement is due at the end, so ``n - 1`` are in it, whether the
    # end is ``n T`` or the ``n`` added up (every 0.6 over 48 its whole
    # chance was lost, and the cost raised ZeroDivisionError).
    part = weibull(1e9, 2.5, planned_cost=1.0, unplanned_cost=5.0)
    kw = {"every": T, "resets": True}
    if sampled:
        kw.update(method="simulate", mc_samples=2, seed=1)
    for n in (2, 3, 7, 20, 40, 80, 120):
        for end in (n * T, sum([T] * n)):
            counts = part.counts_by_window([end], **kw).total
            assert counts.planned.tolist() == [n - 1]
            cost = part.cost_distribution(end, **kw)
            assert cost.expected_planned == pytest.approx(n - 1, rel=1e-12)
            assert cost.mean == pytest.approx(n - 1, rel=1e-12)


@pytest.mark.parametrize("method", ["exact", "simulate"])
def test_costs_put_a_replacement_at_an_edge_in_the_next_window(method):
    # In a unit of 0.7 the same windows and interval round apart: a
    # planned replacement fell in the window before its own, or the count
    # of a whole chain of them was cut short.
    def planned(u):
        part = weibull(50.0 * u, 2.0, planned_cost=1.0, unplanned_cost=5.0)
        T = 7.0 * u
        ends = [T * k for k in (3, 7, 10, 15, 21)]
        kw = {"mc_samples": 400, "seed": 6} if method == "simulate" else {}
        out = part.cost_by_window(ends, T, resets=True, method=method, **kw)
        return [w.expected_planned for w in out.windows]

    for unit in (0.1, 1 / 24, 1 / 3, 0.7):
        assert planned(unit) == pytest.approx(planned(1.0), abs=1e-9)


# -- several parts ------------------------------------------------------------


def machine(ends):
    """A seal run to failure, a belt replaced at fixed times and a bearing
    by age, each from its own age."""
    return [
        weibull(9000.0, 1.4, unplanned_cost=2150.0).cost_by_window(
            ends, age=2500.0
        ),
        weibull(
            6000.0, 3.5, planned_cost=180.0, unplanned_cost=1250.0
        ).cost_by_window(ends, 4380.0, resets=False, age=1000.0),
        weibull(
            24_000.0, 2.2, planned_cost=950.0, unplanned_cost=6400.0
        ).cost_by_window(ends, 12_000.0, resets=True, age=7000.0),
    ]


def percentile(totals, chances, q):
    """The least total not exceeded with a chance of ``q`` / 100."""
    reached = 0
    for total, chance in zip(totals, chances):
        reached += chance
        if reached >= q / 100:
            return total
    return totals[-1]


def test_a_total_against_every_combination():
    # The budget is a total there can be in a window (a seal, and the
    # belt's planned replacement), which does not exceed it.
    ends = [4380.0, 8760.0]
    parts = machine(ends)
    spend = total_cost_by_window(
        parts, budget=2330.0, levels=[5, 25, 50, 75, 95, 99]
    )
    assert isinstance(spend, TotalWindowCosts) and spend.parts == 3
    assert spend.method == "numerical" and spend.moved == 0.0
    for k in range(3):
        window = (spend.windows + [spend.total])[k]
        assert isinstance(window, TotalCostDistribution)
        each = [(p.windows + [p.total])[k] for p in parts]
        chance = {}
        for ways in product(
            *(
                [
                    (Fraction(c), Fraction(p))
                    for c, p in zip(d.costs, d.cost_probabilities)
                    if p > 1e-15
                ]
                for d in each
            )
        ):
            total = sum(c for c, _ in ways)
            p = math.prod(p for _, p in ways)
            chance[total] = chance.get(total, 0) + p
        totals = sorted(chance)
        chances = [chance[t] for t in totals]
        # Every total is there with its chance but for what is left out:
        # less than 1e-13 of each part's own, and after each of the sums.
        kept = dict(zip(window.costs, window.cost_probabilities))
        for total, p in chance.items():
            got = kept.pop(float(total), 0.0)
            assert got == pytest.approx(float(p), rel=1e-12, abs=6e-13)
        assert not kept
        for q, got in zip(window.levels, window.percentiles):
            assert got == float(percentile(totals, chances, q))
        assert (2330 in chance) == (k < 2)
        above = sum(p for t, p in chance.items() if t > 2330)
        assert window.probability_above_budget == pytest.approx(
            float(above), abs=1e-12
        )
        mean = sum(t * p for t, p in chance.items()) / sum(chances)
        assert window.mean == pytest.approx(float(mean), rel=1e-12)
        square = sum((t - mean) ** 2 * p for t, p in chance.items())
        deviation = math.sqrt(square / sum(chances))
        assert window.standard_deviation == pytest.approx(deviation, rel=1e-9)
        assert window.expected_failures == pytest.approx(
            sum(d.expected_failures for d in each), rel=1e-15
        )
        assert window.expected_planned == pytest.approx(
            sum(d.expected_planned for d in each), rel=1e-15
        )
        # What is left out, and no more, adds to the parts' precision.
        given = math.prod(d.cost_probabilities.sum() for d in each)
        left_out = given - window.cost_probabilities.sum()
        assert 0.0 < left_out < 5e-13
        assert window.precision == pytest.approx(
            sum(d.precision for d in each) + left_out, rel=0.0, abs=1e-16
        )
    assert spend.mean == pytest.approx([w.mean for w in spend.windows])
    assert spend.mean.sum() == pytest.approx(spend.total.mean, rel=1e-6)


def test_a_total_against_a_plain_simulation():
    ends, n = [4380.0, 8760.0], 40_000
    spend = total_cost_by_window(machine(ends), budget=4000.0)
    rng = np.random.default_rng(985)
    units = [
        (played(rng, n, 9000.0, 1.4, ends, age=2500.0), 2150.0, 0.0),
        (
            played(
                rng, n, 6000.0, 3.5, ends, T=4380.0, resets=False, age=1000.0
            ),
            1250.0,
            180.0,
        ),
        (
            played(rng, n, 24_000.0, 2.2, ends, T=12_000.0, age=7000.0),
            6400.0,
            950.0,
        ),
    ]
    cost = sum(cu * f + cp * j for (f, j), cu, cp in units)
    failures = sum(f for (f, _), _, _ in units)
    planned = sum(j for (_, j), _, _ in units)
    for k, window in enumerate(spend.windows + [spend.total]):
        spent, failed, due = (
            x[k] if k < 2 else x.sum(axis=0) for x in (cost, failures, planned)
        )
        assert close(window.mean, spent, 1e-3)
        assert close(window.expected_failures, failed, 1e-6)
        assert close(window.expected_planned, due, 1e-6)
        assert close(window.probability_above_budget, spent > 4000.0, 1e-6)
        squares = (spent - window.mean) ** 2
        assert close(window.standard_deviation**2, squares, 1.0)


def test_a_total_cut_to_size_is_within_what_it_says(monkeypatch):
    # Prices with no common step: some 30,000 totals in the span, with room
    # for 5,000. Against every combination, uncut.
    monkeypatch.setattr(window_total, "_MOST_TOTALS", 5000)
    rng = np.random.default_rng(986)
    parts = []
    for k in range(4):
        scale = rng.uniform(4000.0, 12_000.0)
        planned, unplanned = rng.uniform(100.0, 900.0), rng.uniform(1e3, 9e3)
        part = weibull(
            scale, 2.0, planned_cost=planned, unplanned_cost=unplanned
        )
        parts.append(
            part.cost_by_window(
                [4000.0, 9000.0], 0.4 * scale, resets=k % 2 == 0
            )
        )
    levels = list(range(1, 100)) + [99.9]
    spend = total_cost_by_window(parts, budget=12_345.0, levels=levels)
    window = spend.total
    assert len(window.costs) <= 5000
    assert 0.0 < window.moved < 0.01 * window.mean
    assert spend.moved == window.moved
    totals, chances = np.zeros(1), np.ones(1)
    for part in parts:
        likely = part.total.cost_probabilities > 1e-15
        costs = part.total.costs[likely]
        chance = part.total.cost_probabilities[likely]
        totals = np.add.outer(totals, costs).ravel()
        chances = np.multiply.outer(chances, chance).ravel()
    order = np.argsort(totals)
    totals, reached = totals[order], np.cumsum(chances[order])
    assert len(np.unique(totals)) > 30_000
    uncut = totals[np.searchsorted(reached, np.array(levels) / 100.0)]
    assert np.abs(window.percentiles - uncut).max() <= window.moved
    # Nor by more than a share of itself (or of a thousandth of them all).
    near = 0.5e-2 * (uncut + 1e-3 * totals[-1])
    assert np.all(np.abs(window.percentiles - uncut) <= near)
    # The mean and the standard deviation are not the cut totals'.
    mean = chances[order] @ totals
    assert window.mean == pytest.approx(mean, rel=1e-9)
    deviation = math.sqrt(chances[order] @ (totals - mean) ** 2)
    assert window.standard_deviation == pytest.approx(deviation, rel=1e-9)
    # Those put together are at their own mean, which theirs is then too.
    cut = window.costs @ window.cost_probabilities
    assert cut == pytest.approx(mean, rel=1e-9)
    # A budget's chance is that of one within ``moved`` of it.
    near = [12_345.0 + window.moved, 12_345.0 - window.moved]
    low, high = (chances[order][totals > b].sum() for b in near)
    assert low - 1e-12 <= window.probability_above_budget <= high + 1e-12
    # With room for all, none is moved, and the answer is the uncut one's.
    monkeypatch.setattr(window_total, "_MOST_TOTALS", 10**6)
    whole = total_cost_by_window(parts, levels=levels).total
    assert whole.moved == 0.0
    assert whole.percentiles == pytest.approx(uncut, rel=1e-12)


def test_totals_put_further_than_the_standard_are_warned_of(monkeypatch):
    ends = [4000.0, 9000.0]
    parts = [
        weibull(
            8000.0, 2.0, planned_cost=100.0 * k, unplanned_cost=1000.0 * k
        ).cost_by_window(ends, 3000.0, resets=True)
        for k in (1.0, math.sqrt(2.0), math.pi)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        whole = total_cost_by_window(parts)
    assert whole.moved == 0.0
    monkeypatch.setattr(window_total, "_MOST_TOTALS", 200)
    with pytest.warns(UserWarning, match="percentile may be up to .*% off"):
        total_cost_by_window(parts)


def test_a_part_of_many_amounts_is_cut_before_it_is_added(monkeypatch):
    # A part that fails and is replaced hundreds of times has thousands of
    # amounts of its own: every pair with another's would be billions.
    rng = np.random.default_rng(989)
    amounts = np.sort(rng.uniform(0.0, 1e6, 40_000))
    chances = rng.dirichlet(np.ones(40_000))
    monkeypatch.setattr(window_total, "_MOST_TOTALS", 5000)
    own = window_total._kept(amounts, chances)
    assert len(own.amounts) <= 5000
    # A cell is a share of an amount wide, as wide for them all.
    assert 0.0 < own.share <= math.expm1(math.log(1001.0) / 4999)
    assert 0.0 < own.moved <= 1.001e6 * own.share
    assert own.chances.sum() == pytest.approx(1.0, abs=1e-12)
    levels = np.linspace(0.001, 0.999, 999)
    cut, uncut = (
        x[np.searchsorted(np.cumsum(p), levels)]
        for x, p in ((own.amounts, own.chances), (amounts, chances))
    )
    assert np.abs(cut - uncut).max() <= own.moved


def test_the_pairs_in_a_sum_are_bounded(monkeypatch):
    # 300 totals so far and a part of 800 amounts, with room for 30,000
    # pairs: the part's are cut to 100 first, against every pair uncut.
    rng = np.random.default_rng(990)
    a, b = (
        window_total._Spend(
            np.sort(rng.uniform(0.0, 1e5, n)),
            rng.dirichlet(np.ones(n)),
            *(0.0, 0.0, 0.0),
        )
        for n in (300, 800)
    )
    pairs, merged = [], window_total._merged

    def counted(amounts, chances):
        pairs.append(len(amounts))
        return merged(amounts, chances)

    monkeypatch.setattr(window_total, "_merged", counted)
    monkeypatch.setattr(window_total, "_MOST_PAIRS", 30_000)
    both = window_total._plus(a, b)
    assert 15_000 < pairs[0] <= 30_000
    # A cell of the part's 100 amounts.
    assert 0.0 < both.moved <= 1.001e5 * math.expm1(math.log(1001.0) / 99)
    totals = np.add.outer(a.amounts, b.amounts).ravel()
    chances = np.multiply.outer(a.chances, b.chances).ravel()
    order = np.argsort(totals)
    levels = np.linspace(0.001, 0.999, 999)
    cut, uncut = (
        x[np.searchsorted(np.cumsum(p), levels)]
        for x, p in (
            (both.amounts, both.chances),
            (totals[order], chances[order]),
        )
    )
    assert np.abs(cut - uncut).max() <= both.moved


def test_how_far_totals_are_moved_adds_up():
    # A total moved in one sum can be moved again in the next.
    once = window_total._Spend(
        np.array([0.0, 1.0]), np.array([0.4, 0.6]), 2.0, 0.1, 0.0
    )
    both = window_total._plus(once, once._replace(moved=3.0, share=0.2))
    assert both.moved == 5.0 and both.share == pytest.approx(0.3)
    assert both.amounts.tolist() == [0.0, 1.0, 2.0]
    assert both.chances == pytest.approx([0.16, 0.48, 0.36])


def test_a_part_given_twice_is_two_parts():
    seal = machine([4380.0])[0]
    twice = total_cost_by_window([seal, seal]).total
    alone = seal.total
    assert twice.mean == 2 * alone.mean
    assert twice.standard_deviation == pytest.approx(
        math.sqrt(2) * alone.standard_deviation
    )
    none = alone.cost_probabilities[0]
    assert twice.cost_probabilities[0] == pytest.approx(none**2)
    one = total_cost_by_window([seal]).total
    assert one.percentiles.tolist() == alone.percentiles.tolist()


def test_a_simulated_part_makes_the_total_an_estimate():
    ends = [4380.0, 8760.0]
    parts = machine(ends)
    seal = weibull(9000.0, 1.4, unplanned_cost=2150.0)
    belt = weibull(6000.0, 3.5, planned_cost=180.0, unplanned_cost=1250.0)
    drawn = [
        seal.cost_by_window(
            ends, age=2500.0, method="simulate", mc_samples=20_000, seed=987
        ),
        belt.cost_by_window(
            ends,
            4380.0,
            resets=False,
            age=1000.0,
            method="simulate",
            mc_samples=20_000,
            seed=988,
        ),
        parts[2],
    ]
    exact = total_cost_by_window(parts, budget=4000.0)
    spend = total_cost_by_window(drawn, budget=4000.0)
    assert spend.method == "simulated" and spend.precision is None
    assert exact.total.standard_error is None
    for a, b in zip(
        exact.windows + [exact.total], spend.windows + [spend.total]
    ):
        assert b.precision is None and b.standard_error > 0.0
        assert abs(a.mean - b.mean) <= 4.0 * b.standard_error
    errors = [p.total.standard_error for p in drawn[:2]]
    assert spend.total.standard_error == pytest.approx(math.hypot(*errors))


# -- the result and the inputs ------------------------------------------------


def test_the_result(pump):
    out = pump.counts_by_window(
        [1000.0, 4000.0, 12_000.0],
        8000.0,
        resets=True,
        age=[500.0, 6000.0],
        units=[3, 2],
        levels=[2.5, 50, 97.5],
    )
    assert isinstance(out, WindowCounts)
    assert all(isinstance(w, CountDistribution) for w in out.windows)
    assert out.starts.tolist() == [0.0, 1000.0, 4000.0]
    assert out.ends.tolist() == [1000.0, 4000.0, 12_000.0]
    assert out.levels == (2.5, 50.0, 97.5)
    assert out.policy == "age replacement" and out.method == "numerical"
    assert out.n_simulations is None
    for name in ("failure", "planned", "replacement"):
        given = getattr(out, f"{name}_percentiles")
        assert given.shape == (3, 3)
        assert given.dtype.kind == "i"
        assert given.tolist() == [
            getattr(w, f"{name}_percentiles").tolist() for w in out.windows
        ]
    for name in ("failures", "planned", "replacements"):
        expected = getattr(out, f"expected_{name}")
        assert expected.tolist() == [
            getattr(w, f"expected_{name}") for w in out.windows
        ]
        # The expected numbers add up over the windows.
        whole = getattr(out.total, f"expected_{name}")
        assert expected.sum() == pytest.approx(whole, abs=1e-6)
    assert out.precision == max(w.precision for w in out.windows + [out.total])
    for w in out.windows + [out.total]:
        assert w.units == 5 and w.expected_by_kind is None
        assert w.replacement_probabilities.sum() == pytest.approx(1.0)
        # The two together, from the table.
        for n, p in zip(w.replacements, w.replacement_probabilities):
            pairs = np.add.outer(w.failures, w.planned) == n
            assert p == pytest.approx(w.probabilities[pairs].sum(), abs=1e-15)
    text = json.dumps(out.to_dict())
    assert json.loads(text)["total"]["units"] == 5
    assert "expected_failures" in repr(out.total)
    assert "probabilities" not in repr(out)


def test_a_total_s_result():
    spend = total_cost_by_window(machine([4380.0, 8760.0]))
    assert spend.budget is None and spend.probability_above_budget is None
    assert spend.total.probability_above_budget is None
    assert spend.percentiles.shape == (2, 3)
    assert spend.levels == (10.0, 50.0, 90.0)
    assert json.loads(json.dumps(spend.to_dict()))["parts"] == 3
    assert "cost_probabilities" not in repr(spend)
    assert "budget" not in repr(spend.total)
    given = total_cost_by_window(machine([4380.0]), budget=1000.0)
    assert "probability_above_budget" in repr(given.total)


def test_no_prices_are_needed(pump):
    # Which cost_by_window still asks for.
    with pytest.raises(ValueError, match="needs the part's unplanned_cost"):
        pump.cost_by_window([100.0])
    unplanned = weibull(365.0, 2.0, unplanned_cost=5.0)
    with pytest.raises(ValueError, match="planned_cost"):
        unplanned.cost_by_window([100.0], 50.0, resets=True)
    for policy in POLICIES:
        assert pump.counts_by_window([100.0], **policy).units == 1


@pytest.mark.parametrize(
    "given, error, message",
    [
        ({"age": -1.0}, ValueError, "age must be a number, at least 0"),
        ({"age": "5"}, ValueError, "age must be a number, at least 0"),
        ({"age": ["5", "6"]}, TypeError, "age must be numbers"),
        ({"age": [5.0, -1.0]}, ValueError, "age must be a number, at least"),
        ({"age": [5.0, math.nan]}, ValueError, "age must be a number, at"),
        ({"age": []}, ValueError, "age must be a number, or a list of them"),
        ({"age": [[5.0]]}, ValueError, "or a list of them"),
        ({"units": 0}, ValueError, "units must count one unit at least"),
        ({"units": -1}, ValueError, "units must be a whole number"),
        ({"units": 1.5}, ValueError, "units must be a whole number"),
        ({"units": True}, ValueError, "units must be a whole number"),
        ({"units": [1, 2]}, ValueError, "units must be one number, or a list"),
        (
            {"age": [5.0, 6.0], "units": [1, 2, 3]},
            ValueError,
            r"one for each age \(2 here\)",
        ),
        ({"age": [5.0, 6.0], "units": [0, 0]}, ValueError, "one unit at"),
        ({"age": [5.0, 6.0], "units": ["1", "2"]}, TypeError, "units must be"),
        ({"since_renewal": 5.0}, ValueError, "Run to failure"),
        (
            {"every": 50.0, "resets": True, "since_renewal": 5.0},
            ValueError,
            "Age replacement counts its interval",
        ),
        (
            {"every": 50.0, "resets": False, "age": [5.0, 60.0]},
            ValueError,
            "The part is 60 into an interval of 50",
        ),
        (
            {
                "every": 50.0,
                "resets": False,
                "age": [5.0, 60.0],
                "since_renewal": [1.0, 2.0, 3.0],
            },
            ValueError,
            "since_renewal must be one number, or a list",
        ),
        ({"every": 50.0}, TypeError, "resets must be True"),
        ({"every": 0.0, "resets": True}, ValueError, "every must be"),
        ({"levels": [50, 101]}, ValueError, "A percentile must be"),
        ({"seed": 1}, ValueError, "are for method='simulate'"),
        ({"method": "guess"}, ValueError, "method must be"),
        (
            {"method": "simulate", "mc_samples": 0},
            ValueError,
            "mc_samples must be a whole number",
        ),
        ({"site": "here"}, ValueError, "go with a site's policy"),
        # So old that no unit is left working: the life left is 0 / 0.
        ({"age": 1e7}, ValueError, "gives no chance of a part working"),
        ({"age": [5.0, 1e7]}, ValueError, "gives no chance of a part"),
    ],
)
def test_what_does_not_make_a_fleet_is_refused(pump, given, error, message):
    with pytest.raises(error, match=message):
        pump.counts_by_window([100.0, 200.0], **given)


def test_a_mixture_is_not_taken_as_dead_on_arrival():
    # 0.7 + 0.2 + 0.1 is just under 1 as floats, and so is the mixture's
    # survival at 0: it was refused as a part that can be dead on arrival.
    scales = [[1500.0, 2.5], [3000.0, 3.0], [900.0, 1.5]]
    life = surv.MixtureModel.from_params(surv.Weibull, scales, [0.7, 0.2, 0.1])
    # And a Normal life's chance of 4e-51 of failing before 0 is none.
    for life in (life, surv.Normal.from_params([1500.0, 100.0])):
        year = NonRepairable(life).counts_by_window([4380.0]).total
        renewed = NonRepairable(life).failures(4380.0).expected_failures
        assert year.expected_failures == pytest.approx(renewed, rel=1e-6)
        none = table(year, [0], [0])[0, 0]
        assert none == pytest.approx(float(life.sf(4380.0)), abs=1e-14)


def test_the_windows_are_checked(pump):
    with pytest.raises(ValueError, match="Give the windows' ends"):
        pump.counts_by_window()
    with pytest.raises(ValueError, match="ends must increase"):
        pump.counts_by_window([2.0, 1.0])
    with pytest.raises(ValueError, match="not both"):
        pump.counts_by_window([2.0], width=1.0, count=2)
    slow = NonRepairable(
        surv.Weibull.from_params([10.0, 2.0]),
        surv.Exponential.from_params([1.0]),
    )
    with pytest.raises(ValueError, match="replaced in no time"):
        slow.counts_by_window([5.0])


def test_a_calendar_takes_no_interval(on_calendar):
    part, policy = on_calendar
    with pytest.raises(ValueError, match="give no every, resets or"):
        part.counts_by_window([100.0], 50.0, resets=True, calendar=policy)
    other = weibull(900.0, 2.5)
    with pytest.raises(ValueError, match="worked out for another life"):
        other.counts_by_window([100.0], calendar=policy)


def test_parts_that_do_not_add_up_are_refused():
    seal, belt, bearing = machine([4380.0, 8760.0])
    with pytest.raises(ValueError, match="of one part at least"):
        total_cost_by_window([])
    with pytest.raises(TypeError, match="NonRepairable.cost_by_window; got"):
        total_cost_by_window([seal, belt.total])
    other = machine([4380.0, 9000.0])[1]
    with pytest.raises(ValueError, match=r"those of parts\[2\] end at \[4380"):
        total_cost_by_window([seal, bearing, other])
    with pytest.raises(ValueError, match="same windows"):
        total_cost_by_window([seal, machine([4380.0])[1]])
    with pytest.raises(ValueError, match="A percentile must be"):
        total_cost_by_window([seal], levels=[-1])
    with pytest.raises(ValueError, match="budget must be a number"):
        total_cost_by_window([seal], budget="1000")
    # Ends that differ by rounding alone are the same windows.
    near = weibull(6000.0, 3.5, unplanned_cost=1.0).cost_by_window(
        [4380.0 * (1 + 1e-15), 8760.0]
    )
    assert total_cost_by_window([seal, near]).parts == 2


def test_a_part_that_hardly_ever_fails_keeps_its_digits():
    # Before anything is done to it a new part's failures are its life's own
    # chance of having failed, however small.
    life = surv.Weibull.from_params([1000.0, 5.0])
    part = NonRepairable(life, planned_cost=1.0, unplanned_cost=1000.0)
    ends = np.array([1.0, 2.0, 4.0])
    right = np.diff(-np.expm1(-((ends / 1000.0) ** 5)), prepend=0.0)
    for policy in (
        {"every": 500.0, "resets": True},
        {"rounds": InspectionRounds([400.0], pf_interval=50.0)},
    ):
        found = part.counts_by_window(ends, **policy)
        np.testing.assert_allclose(
            found.expected_failures, right, rtol=1e-3, atol=1e-18
        )
