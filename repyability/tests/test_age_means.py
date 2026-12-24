"""The failures and planned replacements expected in many windows of a part
replaced at an age (``maintenance._age_means``), which a forecast's present
value is made of: against closed forms, histories played here, and the
windows' whole distributions."""

import datetime

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.maintenance._age_means import AgeMeans
from repyability.schedule import UsageForecast, failures_by_period

W = surv.Weibull.from_params
G = surv.Gamma.from_params
ENDS = np.array([100.0, 300.0, 700.0, 1000.0, 1400.0, 1500.0, 2600.0])


def a_part(life):
    return NonRepairable(life, planned_cost=1.0, unplanned_cost=5.0)


@pytest.mark.parametrize("age", [0.0, 250.0, 700.0, 900.0])
def test_a_constant_rate(age):
    # Failures at one rate whatever its age. The planned replacements are
    # those from now, and one 700 after each part put in at a failure, or
    # after one, that then lasts.
    rate, every = 1 / 400.0, 700.0
    part = a_part(surv.Exponential.from_params([rate]))
    failures, planned = AgeMeans(part, every, age, ENDS)(ENDS)
    lengths = np.diff(ENDS, prepend=0.0)
    assert failures == pytest.approx(rate * lengths, rel=1e-5)
    p, due = np.exp(-rate * every), max(every - age, 0.0)

    def after_failures(t):
        if t <= every:
            return 0.0
        return p * (rate * (t - every) + after_failures(t - every))

    dates = due + every * np.arange(5)
    chances = np.exp(-rate * due) * p ** np.arange(5)
    by = [chances[dates < t].sum() + after_failures(t) for t in ENDS]
    assert np.cumsum(planned) == pytest.approx(by, rel=1e-5)


@pytest.mark.parametrize(
    "life",
    [
        W([1000.0, 0.4]),
        W([1000.0, 3.0]),
        W([1000.0, 12.0]),
        W([500.0, 0.6], gamma=300.0),
        W([1000.0, 2.0], f0=0.1),
        G([4.0, 0.004]),
    ],
    ids=["steep", "wearing", "worn", "guaranteed", "dead", "stages"],
)
@pytest.mark.parametrize("age", [250.0, 123.4567, 800.0])
def test_against_the_windows_distributions(life, age):
    part = a_part(life)
    found = AgeMeans(part, 700.0, age, ENDS)(ENDS)
    windows = part.cost_by_window(ENDS, 700.0, resets=True, age=age).windows
    right = [
        [w.expected_failures for w in windows],
        [w.expected_planned for w in windows],
    ]
    np.testing.assert_allclose(found, right, rtol=3e-4, atol=1e-15)


def test_against_histories_played_an_hour_after_the_changes():
    # Many fail in the first moments after a change, just before two of the
    # windows' edges.
    life, runs = G([0.111, 0.000111]), 100_000
    found, _ = AgeMeans(a_part(life), 333.0, 400.0, ENDS)(ENDS)
    rng = np.random.default_rng(5)
    t, seen = np.zeros(runs), np.zeros((ENDS.size + 1, runs))
    alive = np.arange(runs)
    while alive.size:
        lasts = np.asarray(life.qf(rng.random(alive.size)))
        t[alive] += np.minimum(lasts, 333.0)
        window = np.searchsorted(ENDS, t[alive], "right")
        failed = lasts < 333.0
        np.add.at(seen, (window[failed], alive[failed]), 1)
        alive = alive[window < ENDS.size]
    mean = seen[:-1].mean(axis=1)
    error = seen[:-1].std(axis=1) / np.sqrt(runs)
    assert np.all(np.abs(found - mean) < 4.5 * error)


def test_a_window_that_hardly_any_part_can_fail_in_has_its_own_digits():
    # The 10 hours after a change: a new part's, and those of what was put in
    # at a failure before it, which is no more than 50 old.
    scale, shape = 100.0, 12.0
    ends = np.array([50.0, 60.0])

    def failed(t):
        return -np.expm1(-((t / scale) ** shape))

    x, w = np.polynomial.legendre.leggauss(60)
    x, w = 25.0 * (x + 1.0), 25.0 * w
    density = shape / scale * (x / scale) ** (shape - 1.0)
    density = density * np.exp(-((x / scale) ** shape))
    cut = np.minimum(60.0 - x, 50.0)
    others = w @ (density * (failed(cut) - failed(50.0 - x)))
    right = np.exp(-(0.5**shape)) * failed(10.0) + others
    assert right < 1e-9
    found, _ = AgeMeans(a_part(W([scale, shape])), 50.0, 0.0, ends)(ends)
    assert found[1] == pytest.approx(right, rel=1e-3)


def test_a_present_value_of_a_part_changed_as_the_forecast_starts():
    fails, rate = 1 / 400.0, np.log(1.1) / 365.25
    part = NonRepairable(
        surv.Exponential.from_params([fails]),
        planned_cost=600.0,
        unplanned_cost=700.0,
    )
    end = datetime.date(2026, 1, 1) + datetime.timedelta(90)
    usage = UsageForecast.calendar("2026-01-01", end)
    ends = np.array([0.0, 31.0, 59.0, 90.0])
    right = 700.0 * fails * -np.diff(np.exp(-rate * ends)) / rate
    right[0] += 600.0
    for resets in (True, False):
        state = {} if resets else {"since_renewal": 60.0}
        found = failures_by_period(
            part,
            usage,
            "month",
            every=150.0,
            resets=resets,
            age=150.0,
            unit="days",
            discount=0.1,
            **state,
        )
        due = right.copy()
        if not resets:  # (90 days on, so in none of the months.)
            due[0] -= 600.0
        assert found.expected_npv == pytest.approx(due, rel=2e-5)
