"""A cold standby pair with one repair at a time, each of the same length, over
time from new (UC-115: ``repyability.rbd._standby_cycle``).
``accuracy/standby_pairs.py`` has pairs drawn at random; the right answers are
``accuracy/waves.py``'s."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy import special, stats

from repyability.tests.accuracy import waves
from repyability.tests.accuracy.standby_pairs import the_diagram
from repyability.tests.accuracy.transform import Shape

E = surv.Exponential.from_params
W = surv.Weibull.from_params


def fixed(lasts):
    return surv.ExactEventTime.from_params([lasts])


def said(rbd, t):
    events = rbd.expected_events(t)
    return np.array(
        [
            rbd.point_unavailability(t),
            rbd.mission_unavailability(t) * t,
            events.system_failures,
            events.node_corrective["pair"],
        ]
    )


def test_the_first_outage_by_hand():
    # Before a repair is over the pair is down after two failures in turn. The
    # curve has a corner as the first is over, which the grid rounds by a
    # share of a step.
    rbd = the_diagram(E([1e-3]), fixed(288.0), 1)
    for x, close in (
        (np.array([1e-4, 0.05, 0.28]), 1e-5),
        (np.array([0.2879, 0.288]), 1e-3),
    ):
        two = -np.expm1(-x) - x * np.exp(-x)
        t = 1000 * x
        assert rbd.point_unavailability(t) == pytest.approx(two, rel=close)
        assert rbd.expected_failures(t) == pytest.approx(two, rel=close)


@pytest.mark.parametrize(
    "scale, shape, guarantee, lasts, switches",
    [
        (1000, 2.5, 0, 400, 1.0),
        (1000, 1.0, 0, 300, 0.7),
        # A density with no bound: a cusp as each repair is over.
        (500, 0.6, 0, 50, 1.0),
        (700, 0.4, 0, 190, 0.4),
        # Repairs far shorter than the lives, and longer.
        (1000, 1.5, 0, 0.02, 0.8),
        (500, 2.0, 0, 2000, 0.9),
        # Lives with a guaranteed time, beside each.
        (300, 1.5, 500, 700, 0.7),
        (300, 0.6, 500, 700, 1.0),
        (300, 1.5, 9000, 70, 0.9),
    ],
)
def test_after_each_repair_and_later(scale, shape, guarantee, lasts, switches):
    options = {"gamma": float(guarantee)} if guarantee else {}
    life = W([scale, shape], **options)
    lives = Shape(stats.weibull_min(shape, scale=scale), float(guarantee))
    repairs = Shape(waves.Fixed(), float(lasts))
    t = np.sort(
        np.r_[
            guarantee + lasts * np.array([0.3, 1.0, 2.0, 3.0]) + 1.0,
            2 * guarantee + scale * np.array([0.02, 1.0, 5.0]),
        ]
    )
    right = np.array([waves.values(lives, repairs, switches, x) for x in t])
    keep = np.isfinite(right).all(axis=1)
    assert keep.sum() >= 5
    rbd = the_diagram(life, fixed(lasts), 1, switching_probability=switches)
    assert said(rbd, t[keep]) == pytest.approx(
        right[keep].T, rel=1e-4, abs=1e-15
    )


@pytest.mark.parametrize("lasts", [2.0, 45.4, 187.6, 629.0])
@pytest.mark.parametrize("switches", [1.0, 0.7])
def test_as_each_repair_is_over(lasts, switches):
    # At the corner itself, wherever it is among a grid's steps: between what
    # it is a moment before and after.
    lives = Shape(stats.expon(scale=1000.0))
    repairs = Shape(waves.Fixed(), lasts)
    t, moment = lasts * np.array([1.0, 2.0, 3.0]), 1e-6 * lasts
    right = [
        0.5
        * sum(
            waves.values(lives, repairs, switches, x + side)[0]
            for side in (-moment, moment)
        )
        for x in t
    ]
    rbd = the_diagram(
        E([1e-3]), fixed(lasts), 1, switching_probability=switches
    )
    assert rbd.point_unavailability(t) == pytest.approx(right, rel=6e-4)


@pytest.mark.parametrize("shape", [0.4, 0.45])
def test_a_repair_far_shorter_than_the_lives(shape):
    # The pair is down after a failure with another within the repair ``r``:
    # the units' failures an hour, times the area under F up to ``r`` (whose
    # quadrature took too few pieces where F rises as steeply as this).
    r, t, n = 0.01, 300.0, 200
    life = W([1000, shape])
    # (By a power series of F in (x / 1000) ** shape.)
    k = np.arange(1, 9)
    terms = -((-1.0) ** k) / special.factorial(k)
    terms *= (r / 1000) ** (shape * k) / (shape * k + 1)
    area = r * terms.sum()
    # The failures an hour about t, from their own count.
    rbd = the_diagram(life, fixed(r), 1)
    about = t * np.exp(np.array([-1.0, 1.0]) / n)
    count = np.diff(rbd.expected_events(about).node_corrective["pair"])
    rate = count[0] / np.diff(about)[0]
    assert rbd.point_unavailability(t) == pytest.approx(rate * area, rel=2e-4)


def test_against_the_simulation_and_the_long_run():
    rbd = the_diagram(W([1000.0, 2.5]), fixed(300.0), 1)
    runs, window = 20_000, 2500.0
    run = rbd.availability(
        window,
        mc_samples=runs,
        seed=7,
        control_variate=False,
        conditional=False,
    )
    up = np.asarray(run.uptimes) / window
    exact = rbd.mission_availability(window)
    assert abs(up.mean() - exact) < 4 * up.std(ddof=1) / math.sqrt(runs)
    late = np.array([3e5, 4e5])
    assert rbd.point_unavailability(late) == pytest.approx(
        rbd.mean_unavailability(), rel=1e-7
    )
    assert np.diff(rbd.expected_failures(late))[0] / 1e5 == pytest.approx(
        rbd.system_failure_frequency(), rel=1e-7
    )


def test_a_fixed_delay_and_a_fixed_repair_are_one_longer():
    life, t = W([1000.0, 1.5]), np.array([80.0, 120.0, 2000.0])
    both = the_diagram(life, fixed(76.0), 1, 24.0)
    assert both.point_unavailability(t) == pytest.approx(
        the_diagram(life, fixed(100.0), 1).point_unavailability(t), rel=1e-9
    )


@pytest.mark.parametrize("shape", [0.6, 2.0])
def test_the_unit_of_time_does_not_matter(shape):
    t, found = np.array([10.0, 201.0, 5000.0]), []
    for unit in (1.0, 1e-6, 1e6):
        rbd = the_diagram(W([1000.0 * unit, shape]), fixed(200.0 * unit), 1)
        found.append(rbd.point_unavailability(t * unit))
    assert found[1] == pytest.approx(found[0], rel=1e-6)
    assert found[2] == pytest.approx(found[0], rel=1e-6)


@pytest.mark.parametrize(
    "words, crews, life, repair, options",
    [
        ("dead on arrival", 1, W([1e3, 2.0], f0=0.1), fixed(50.0), {}),
        ("one repair at a time", 2, W([1e3, 2.0]), fixed(50.0), {}),
        (
            "for a cold spare",
            1,
            W([1e3, 2.0]),
            fixed(50.0),
            {"dormancy_factor": 0.5},
        ),
        (
            "every repair takes as long",
            1,
            W([1e3, 2.0]),
            surv.MixtureModel.from_params(
                surv.ExactEventTime, [[10.0], [50.0]], [0.5, 0.5]
            ),
            {},
        ),
    ],
)
def test_what_is_not_followed_is_refused(words, crews, life, repair, options):
    rbd = the_diagram(life, repair, crews, **options)
    with pytest.raises(NotImplementedError, match=words) as error:
        rbd.point_availability([10.0])
    assert "availability()" in str(error.value)
    route = rbd.analysis_routes()["point_availability"]
    assert route.route == "refused" and route.reason == str(error.value)
