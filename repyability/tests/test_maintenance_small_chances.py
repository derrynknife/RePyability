"""The small chances of a window's counts (UC-8, UC-98): each is right to a
share of itself, as the accuracy page promises, down to 1e-12."""

import math
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest
import surpyval as surv
from scipy import integrate
from scipy.signal import lfilter
from scipy.special import comb, gammainc, gammaincc
from scipy.stats import gamma, poisson

from repyability import InspectionRounds, NonRepairable
from repyability.maintenance._window_cost import in_the_limit
from repyability.maintenance._window_outcomes import window_costs

RATE = 0.01


def seal():
    return NonRepairable(
        surv.Exponential.from_params([RATE]),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )


def off(given, right) -> float:
    """How far off the chances are, as shares of themselves or of 1e-12."""
    size = np.maximum(right, 1e-12)
    return float(np.max(np.abs(np.asarray(given) - right) / size))


def cut(n, x, T, a):
    """The volume of the ``n`` gaps in ``[0, T)`` that add up to ``x``, the
    first at least ``a``: Irwin and Hall's."""
    if n == 1:
        return Fraction(int(a <= x < T))
    out = Fraction(0)
    for s in range(n):
        for sign, at in ((1, x - a - s * T), (-1, x - T - s * T)):
            if at > 0:
                ways = (-1) ** s * math.comb(n - 1, s)
                out += sign * ways * at ** (n - 1)
    return out / math.factorial(n - 1)


def replaced(T, end, age, failures, planned) -> np.ndarray:
    """The chance of each number of failures and of planned replacements
    before ``end`` of a seal ``age`` old, replaced ``T`` old: its failures
    come at random, and each gap between one and the next (its age, and what
    is left at the end, among them) holds a planned replacement for each
    whole ``T``."""
    mp = pytest.importorskip("mpmath")
    T, end, age = Fraction(T), Fraction(end), Fraction(age)
    out = np.zeros((failures, planned))
    for i in range(failures):
        for j in range(planned):
            x = end + age - j * T
            volume = Fraction(0)
            if j:  # the first gap has one planned at least
                volume += math.comb(i + j - 1, i) * cut(i + 1, x, T, 0)
            if i or not j:  # it has none
                ways = math.comb(i + j - 1, i - 1) if i else 1
                volume += ways * cut(i + 1, x, T, age)
            chance = mp.mpf(volume.numerator) / volume.denominator
            out[i, j] = chance * mp.mpf(RATE) ** i * mp.exp(-RATE * float(end))
    return out


@pytest.mark.parametrize("ends", [[500.0], [300.0, 500.0], [123.4, 777.7]])
def test_failures_that_come_at_random_run_to_failure(ends):
    got = seal().cost_by_window(ends, age=40.0)
    for window in [*got.windows, got.total]:
        chances = window.failure_probabilities
        right = poisson.pmf(np.arange(chances.size), RATE * window.window)
        assert off(chances, right) < 1e-3


@pytest.mark.parametrize(
    "every, age, end",
    [(40.0, 0.0, 100.0), (40.0, 25.0, 100.0), (300.0, 100.0, 333.0)],
)
def test_failures_that_come_at_random_with_planned_replacements(
    every, age, end
):
    P = (
        seal()
        .cost_distribution(end, every, resets=True, age=age)
        .probabilities
    )
    right = replaced(every, end, age, *P.shape)
    assert right[right > 0.0].min() < 1e-12  # (the least there are)
    assert off(P, right) < 1e-3


@pytest.mark.parametrize("units", [1, 7, 300, 10_000])
def test_a_fleet_s_failures_that_come_at_random(units):
    got = seal().counts_by_window([2.0, 100.0], units=units)
    for window in [*got.windows, got.total]:
        right = poisson.pmf(window.failures, units * RATE * window.window)
        assert off(window.failure_probabilities, right) < 1e-3


def fail_by(n, shape, offset, end):
    """The chance that ``n`` lives in a row, each a gamma's of mean 1,000
    after ``offset``, end by ``end``: they are a gamma of ``n`` times the
    shape."""
    mp = pytest.importorskip("mpmath")
    left = mp.mpf(end) - n * offset
    if left <= 0 or n == 0:
        return mp.mpf(left > 0)
    shape = mp.mpf(repr(shape))
    return mp.gammainc(n * shape, 0, left * shape / 1000, regularized=True)


def failed(shape, offset, dead, never, end, most) -> np.ndarray:
    """The chance of each number of failures before ``end`` of a part run to
    failure from new: a share ``dead`` of the parts is dead on arrival, a
    share ``never`` of the others never fails, and the rest have a gamma's
    life of mean 1,000 after ``offset``."""
    mp = pytest.importorskip("mpmath")
    ends = [
        (1 - mp.mpf(never)) ** n * fail_by(n, shape, offset, end)
        for n in range(most + 1)
    ]
    # (Of those that worked as they were put in, so many have failed.)
    worked = [a - b for a, b in zip(ends[:-1], ends[1:])]
    dead = mp.mpf(dead)
    return np.array(
        [
            float(
                sum(
                    worked[n]
                    * mp.binomial(i, n)
                    * dead ** (i - n)
                    * (1 - dead) ** (n + 1)
                    for n in range(i + 1)
                )
            )
            for i in range(most)
        ]
    )


@pytest.mark.parametrize(
    "shape, offset, dead, never, end",
    [
        (0.111, 0, 0, 0, 3000),
        (0.3, 1000, 0, 0, 2000),
        (0.3, 100, 0.5, 0.25, 5000),
        (0.7, 200, 0, 0.4, 5000),
        (2.5, 0, 0.1, 0.1, 9000),
        (12, 0, 0, 0.3, 9000),
        (40, 0, 0, 0, 20_000),
    ],
)
def test_lives_whose_sums_are_gammas(shape, offset, dead, never, end):
    life = surv.Gamma.from_params(
        [shape, shape / 1000],
        **({"gamma": float(offset)} if offset else {}),
        **({"f0": dead} if dead else {}),
        **({"lfp_p": 1 - never * (1 - dead)} if never else {}),
    )
    got = NonRepairable(life, unplanned_cost=1.0).cost_distribution(end)
    chances = got.failure_probabilities
    right = failed(shape, offset, dead, never, end, chances.size)
    assert off(chances, right) < 1e-3
    expected = np.arange(right.size) @ right
    assert got.expected_failures == pytest.approx(expected, rel=2e-5)


def mean_in(shape, start, end) -> float:
    """The expected failures from ``start`` to ``end`` of a part run to
    failure from new, whose life is a gamma of scale 1."""
    mp = pytest.importorskip("mpmath")
    start, end = mp.mpf(start), mp.mpf(end)
    total, n = mp.mpf(0), 1
    while True:
        each = mp.gammainc(n * mp.mpf(repr(shape)), start, end) / mp.gamma(
            n * mp.mpf(repr(shape))
        )
        total += each
        if each < 1e-18 and n > 1:
            return float(total)
        n += 1


@pytest.mark.parametrize("shape", [0.15, 0.2, 0.3])
def test_the_mean_in_a_short_window_after_steep_infant_mortality(shape):
    part = NonRepairable(
        surv.Gamma.from_params([shape, 1.0]),
        planned_cost=0.5,
        unplanned_cost=1.0,
    )
    right = mean_in(shape, "1.5", "1.6")
    got = part.cost_by_window([1.5, 1.6]).windows[1]
    assert got.mean == pytest.approx(right, rel=1e-4)


def test_many_failures_in_a_short_window_after_steep_infant_mortality():
    # A gamma life of shape 0.111, most of whose failures come in the first
    # instants. The right chances: the renewal density of so many failures,
    # integrated on its own over the window, to 12 digits.
    part = NonRepairable(surv.Gamma.from_params([0.111, 1.0]))
    got = part.counts_by_window([1.5, 1.6]).windows[1].failure_probabilities
    for failures, right in {
        0: 0.756031790161,
        1: 0.0619266096809,
        2: 0.0473452997905,
        5: 0.0199058422437,
        10: 0.00399890782638,
        20: 0.00010549032362,
        30: 1.86990617017e-6,
        40: 2.4796295871e-8,
        44: 4.11581809877e-9,
        50: 2.61527099432e-10,
    }.items():
        assert got[failures] == pytest.approx(right, rel=5e-4)


@pytest.mark.parametrize(
    "every, age, ends",
    [
        # Before the first planned replacement, at it, and after.
        (300.0, 40.0, [100.0, 110.0, 250.0]),
        (300.0, 40.0, [260.0, 280.0, 900.0]),
        # A window with a day left after its last interval.
        (364.0, 0.0, [365.0, 730.0]),
        # Thousands of intervals, in which it hardly ever fails.
        (0.5, 0.0, [1000.0, 3000.0]),
    ],
)
def test_failures_at_random_come_so_whatever_is_replaced(every, age, ends):
    got = seal().cost_by_window(ends, every, resets=True, age=age)
    for window in [*got.windows, got.total]:
        chances = window.failure_probabilities
        right = poisson.pmf(np.arange(chances.size), RATE * window.window)
        assert off(chances, right) < 1e-3


def in_a_row(shape, until, most) -> np.ndarray:
    """The chance of each number of failures by ``until`` of a part run to
    failure, each life a gamma's of mean 1,000: so many in a row are a
    gamma of as many times the shape."""
    lives = shape * np.arange(1, most + 1)
    by = np.append(1.0, gamma.cdf(until, lives, scale=1000 / shape))
    return by[:-1] - by[1:]


def soon_after(shape, every, planned, rest, age, most) -> np.ndarray:
    """The chance of each number of failures and just so many ``planned``
    replacements in a window that ends ``rest`` after the last of them can
    fall: the failures, whichever of the planned ones they come between,
    have that long together, each as if the part were run to failure from
    new. (The part in now is new or, older than ``rest``, is replaced
    first.)"""
    orders = [math.comb(i + planned - (age > 0), i) for i in range(most)]
    last, now = gamma.sf([every, age], shape, scale=1000 / shape)
    return orders * in_a_row(shape, rest, most) * last**planned / now


@pytest.mark.parametrize(
    "shape, every, planned, rest, age",
    [
        (0.3, 30.4375, 12, 0.32, 0.0),
        (0.7, 100.0, 12, 0.1, 0.0),
        (0.7, 100.0, 12, 0.5, 40.0),
        (0.7, 100.0, 4, 0.02, 40.0),
        (1.0, 364.0, 1, 1.25, 0.0),
        (1.96, 169.0, 2, 0.2028, 0.0),
        (2.5, 100.0, 5, 10.0, 30.0),
    ],
)
def test_a_window_that_ends_soon_after_a_planned_replacement(
    shape, every, planned, rest, age
):
    # Of a year and a part replaced 364 days old, a day and a quarter is
    # left, and next to no failures can come in it.
    part = NonRepairable(
        surv.Gamma.from_params([shape, shape / 1000]),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )
    end = planned * every - age + rest
    got = part.cost_distribution(end, every, resets=True, age=age)
    chances = got.probabilities[:, planned]
    right = soon_after(shape, every, planned, rest, age, chances.size)
    assert right.min() < 1e-9
    assert off(chances, right) < 1e-3


def test_a_year_of_a_part_replaced_at_364_days():
    # A lognormal life, whose failures are the rarer the newer it is: the
    # one or two in the day and a quarter that a year leaves.
    life = surv.LogNormal.from_params([6.0, 1.5])
    part = NonRepairable(life, planned_cost=1.0, unplanned_cost=10.0)

    def failing(then, rest):
        """The integral of the density of a failure at each time in
        ``rest``, times the chance of what is ``then`` to come."""
        found = integrate.quad(
            lambda x: life.df(x) * then(rest - x), 0.0, rest, epsabs=0.0
        )
        return found[0]

    def one(rest):
        return failing(life.sf, rest)

    P = part.cost_distribution(365.2425, 364.0, resets=True).probabilities
    last = float(life.sf(364.0))
    assert P[1, 1] == pytest.approx(2 * last * one(1.2425), rel=1e-4)
    two = 3 * last * failing(one, 1.2425)
    assert two == pytest.approx(2.99985e-10, rel=1e-5)
    assert P[2, 1] == pytest.approx(two, rel=1e-3)


def test_a_steep_life_overdue_for_its_replacement():
    # Replaced at once, and then as a new one is. The failures expected, by a
    # renewal sum: each as late, and then as early, as the sixteenth of an
    # hour that it comes in lets it be.
    life = surv.Gamma.from_params([0.111, 0.000111])
    part = NonRepairable(life, planned_cost=1.0, unplanned_cost=10.0)
    ends = np.array([100, 300, 700, 1000, 1400, 1500, 2600])
    windows = part.cost_by_window(ends, 333.0, resets=True, age=400.0).windows
    given = np.array([window.expected_failures for window in windows])
    each = np.diff(life.ff(np.arange(16 * 333 + 1) / 16))
    by_end = []
    for late in (1, 0):
        fails = np.append(each, 0.0)
        fails = np.roll(fails, late)
        others = -fails
        others[0] += 1.0
        others[-1] -= life.sf(333.0)
        new = np.append(1.0, np.zeros(16 * ends[-1]))
        by_end.append(np.cumsum(lfilter(fails, others, new))[16 * ends])
    fewest, most = by_end
    assert np.all(fewest <= np.cumsum(given))
    assert np.all(np.cumsum(given) <= most)
    in_each = np.diff((fewest + most) / 2, prepend=0.0)
    assert given == pytest.approx(in_each, rel=1e-3)


def test_two_steps_past_0_do_not_agree():
    # A chance that grids too coarse for it give far more of: two steps in a
    # row from those overshoot it, to less than nothing.
    def tables(m):
        return [np.array([[1e-6 + math.exp(-(2.0**m))]])]

    (found,) = in_the_limit(tables, lambda m: m == 10)
    assert found.P[0, 0] == pytest.approx(1e-6, rel=1e-3)
    assert found.unsure is None


def test_what_is_not_sure_is_warned_of():
    # Half a minute is left after twelve planned replacements. From now on, its
    # failures are followed over that time alone; from a later start on, the
    # finest grid of the 1,200 hours has too few steps in it for two failures,
    # or more.
    part = NonRepairable(
        surv.Gamma.from_params([0.7, 0.7 / 1000]),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = part.cost_distribution(1200.01, 100.0, resets=True)
    chances = got.probabilities[:, 12]
    right = soon_after(0.7, 100.0, 12, 0.01, 0.0, chances.size)
    assert off(chances, right) < 1e-6
    with pytest.warns(UserWarning, match="is sure to 0.1% of itself") as told:
        later = part.cost_by_window([50.0, 1200.01], 100.0, resets=True)
    (message,) = [str(w.message) for w in told]
    assert "between 50 and 1200.01 is sure" in message
    said = re.findall(r"that is not, (\S+), may be (\S+)% off", message)[0]
    chance, share = float(said[0]), float(said[1]) / 100
    chances = later.windows[1].probabilities[:, 12]
    # All the failures come in the half minute, whichever parts have them: in
    # the window those of any part but the first, which may have had some.
    n = np.arange(40)
    each = soon_after(0.7, 100.0, 12, 0.01, 0.0, 40) / comb(n + 12, 12)
    i = np.arange(chances.size)
    right = comb(i + 11, 11) * [each[k:].sum() for k in i]
    # Those that are likelier are right, and that one within what is said.
    sure = right > 1.1 * chance
    assert sure.sum() == 2
    assert off(chances[sure], right[sure]) < 1e-3
    assert right[2] == pytest.approx(chance, rel=0.2)
    assert abs(chances[2] / right[2] - 1) < share < 1


@pytest.mark.parametrize("shape", [0.3, 2.5])
def test_an_inspected_part_whose_warning_is_never_seen(shape):
    # (Seen once in 1e9: it fails as if it were run to failure.)
    part = NonRepairable(
        surv.Gamma.from_params([shape, shape / 1000]),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )
    rounds = InspectionRounds(
        (100.0,), pf_interval=30.0, detection_probability=1e-9
    )
    got = window_costs(part, np.array([0.0, 200.0]), age=0.0, at=rounds)
    chances = got.total.failure_probabilities
    right = in_a_row(shape, 200.0, chances.size)
    assert right.min() < 1e-9
    assert off(chances, right) < 1e-3


def test_what_only_a_window_s_first_and_last_day_have_room_for():
    # A year, and a part replaced 364 days old: two planned replacements and
    # a failure in it. The first is of a part put in ``v`` before the window
    # reaches its 364 days, as the one in now fails (from day 1 to day 2),
    # and there are then ``2 - v`` days in which its one failure can come:
    # after the first planned replacement or after the second.
    life = surv.Weibull.from_params([1000.0, 1.5])
    part = NonRepairable(life, planned_cost=1.0, unplanned_cost=10.0)

    def f(x):
        return float(life.df(x))

    def R(x):
        return float(life.sf(x))

    def one(rest):
        return integrate.quad(lambda x: f(x) * R(rest - x), 0.0, rest)[0]

    by = integrate.quad(lambda v: f(20 + v) / R(20) * one(2 - v), 1.0, 2.0)[0]
    P = (
        part.cost_by_window([365.0, 730.0], 364.0, resets=True, age=20.0)
        .windows[1]
        .probabilities
    )
    assert P[1, 2] == pytest.approx(2 * R(364) ** 2 * by, rel=1e-3)


def test_a_part_that_lasts_a_fixed_time():
    part = NonRepairable(
        surv.ExactEventTime.from_params(300.0),
        planned_cost=1.0,
        unplanned_cost=10.0,
    )
    ends = [350.0, 950.0, 1000.0]
    failures = part.counts_by_window(ends).expected_failures
    assert failures == pytest.approx([1.0, 2.0, 0.0], abs=1e-12)
    planned = part.counts_by_window(ends, 200.0, resets=True)
    assert planned.expected_failures == pytest.approx(0.0, abs=1e-12)
    assert planned.expected_planned == pytest.approx([1.0, 3.0, 0.0])


def test_failures_in_the_moment_that_the_replacements_leave():
    """A new part of a life that starts steeply, over five intervals and
    0.0085 h: the failures of those that are replaced five times have that
    time together, which sums of gamma lives take in closed form."""
    shape, rate, every, left, planned = 0.115, 0.0008, 22.85, 0.0085, 5
    life = surv.Gamma.from_params([shape, rate])
    given = NonRepairable(
        life, planned_cost=1.0, unplanned_cost=10.0
    ).cost_distribution(planned * every + left, every, resets=True)
    i = np.arange(1, 26)
    by = gammainc(shape * np.arange(1, 27), rate * left)
    right = comb(i + planned, i) * (by[:-1] - by[1:])
    right *= gammaincc(shape, rate * every) ** planned
    assert given.probabilities[1:26, planned] == pytest.approx(
        right, rel=1e-6, abs=0.0
    )
    assert given.probabilities.sum() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("age", [0.0, 30.0, 250.0])
def test_the_most_replacements_of_a_part_of_an_age(age):
    """The part in now is replaced, or is itself one of those that fail (it
    can be where it is younger than the time that is left)."""
    rate, every, left, planned = 0.004, 300.0, 120.0, 3
    life = surv.Exponential.from_params([rate])
    given = NonRepairable(
        life, planned_cost=1.0, unplanned_cost=10.0
    ).cost_distribution(
        planned * every - age + left, every, resets=True, age=age
    )
    i, lasts = np.arange(12), np.exp(-rate * every)
    right = np.exp(rate * age) * lasts**planned * poisson.pmf(i, rate * left)
    right *= comb(i + planned - 1, i)
    if age < left:
        fails = poisson.pmf(i, rate * (left - age)) * lasts**planned
        right += comb(i + planned - 1, planned) * fails
    assert given.probabilities[:12, planned] == pytest.approx(
        right, rel=1e-6, abs=0.0
    )
