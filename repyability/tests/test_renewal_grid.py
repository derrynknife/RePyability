"""The unit's renewal grid (``_point_availability.unit_curve``): the
renewals formed as ``c * (1 - c)^-1`` and the probability of being down
kept as itself, so that their rounding is of themselves, not of 1 (#670);
and a cycle's atom at 0 (a unit dead on arrival, replaced in no time)
taken out of the grid, each start then ``1 / (1 - a0)`` units at that
instant (#673). Against closed forms, values worked out with mpmath (40
digits, recorded here) and a simulation written out here."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, RepairableRBD
from repyability.rbd._point_availability import knots, unit_curve
from repyability.tests import catalogue

W, E = surv.Weibull.from_params, surv.Exponential.from_params


def exponential_unit(lam, mu, step, n):
    """A unit of an exponential life and repair on the grid (the diagrams
    give it its closed form instead)."""
    return unit_curve(
        lambda x: -np.expm1(-lam * np.asarray(x, dtype=float)),
        knots(E([lam])),
        lambda s: np.exp(-mu * np.asarray(s, dtype=float)),
        knots(E([mu])),
        step,
        n,
        counts=True,
    )


def test_a_rarely_failing_unit_is_down_to_its_own_digits():
    # Down with a chance of about 1e-12: lam / (lam + mu) (1 - e^-(lam +
    # mu) t). One less the availability would be good to about 1e-16, 1e-4
    # of it; on the grid's points it is the cells' integrals, exact.
    lam, mu, step = 1e-12, 1.0, 0.25
    curve = exponential_unit(lam, mu, step, 800)
    t = np.array([0.25, 1.0, 5.0, 50.0, 200.0])
    down = lam / (lam + mu) * -np.expm1(-(lam + mu) * t)
    np.testing.assert_allclose(curve.down_at(t), down, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(curve.failed_at(t), down, rtol=1e-9, atol=0.0)


def test_an_exponential_unit_counts_its_closed_form():
    # E[N(t)] = lam mu t / (lam + mu) + lam^2 / (lam + mu)^2 (1 - e^-(lam
    # + mu) t), to the grid's 1e-7.
    lam, mu, step = 1e-3, 1.0, 0.25
    curve = exponential_unit(lam, mu, step, 4000)
    t = np.array([1e-6, 0.25, 5.0, 100.0, 1000.0])
    s = lam + mu
    want = lam * mu * t / s + (lam / s) ** 2 * -np.expm1(-s * t)
    got = curve.events(t)["failures"]
    np.testing.assert_allclose(got, want, rtol=1e-7, atol=0.0)


def test_dead_on_arrival_replaced_at_once_whatever_the_other_times():
    # 30% dead on arrival, replaced at once (#673): just after 0, 0.3 /
    # 0.7 = 3/7 have failed, whatever other times are asked for. By 10
    # hours, with H Weibull(1000, 2)'s CDF, M = 3/7 + 10/7 (H + H * H +
    # H * H * H), by mpmath.
    part = NonRepairable(W([1000.0, 2.0], f0=0.3))
    alone = part.failures(1e-6, 0.0).expected_failures
    got = part.failures(np.array([1e-6, 10.0]), 0.0).expected_failures
    assert alone == pytest.approx(3 / 7, rel=1e-15, abs=0.0)
    assert got[0] == pytest.approx(3 / 7, rel=1e-15, abs=0.0)
    assert got[1] == pytest.approx(0.42871428095253967829, rel=1e-10, abs=0.0)


def test_dead_on_arrival_with_a_repair_sometimes_in_no_time():
    # A unit 30% dead on arrival whose repair takes no time half the
    # time: the cycle's atom at 0 is 0.15, so 1 / 0.85 units start at 0.
    # Just after 0 they have failed 0.3 / 0.85, and are down 0.3 / 0.85
    # times the repair's chance of lasting longer (at 1e-12, so soon that
    # a repair ending by then, with a chance of (x / 2)^1.5, and a life
    # ending, (x / 100)^2, add under 1e-17).
    life, repair = W([100.0, 2.0], f0=0.3), W([2.0, 1.5], f0=0.5)
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {"u": NonRepairable(life, time_to_replace=repair)},
    )
    x = 1e-12
    left = float(repair.sf(x))
    assert rbd.expected_failures([x, 200.0])[0] == pytest.approx(
        0.3 / 0.85, rel=1e-12, abs=0.0
    )
    assert rbd.point_unavailability([x, 200.0])[0] == pytest.approx(
        0.3 / 0.85 * left, rel=1e-12, abs=0.0
    )


def test_dead_on_arrival_with_a_repair_against_a_simulation():
    # The same unit, simulated here: a life dead on arrival with 0.3, a
    # repair in no time with 0.5, else Weibull draws; a failure before t
    # counted, down from a failure until its repair ends. Within four
    # standard errors.
    life, repair = W([100.0, 2.0], f0=0.3), W([2.0, 1.5], f0=0.5)
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {"u": NonRepairable(life, time_to_replace=repair)},
    )
    t = np.array([1.0, 5.0, 50.0, 200.0])
    rng = np.random.default_rng(1)
    n = 400_000
    now = np.zeros(n)
    failures = np.zeros((n, len(t)))
    down = np.zeros((n, len(t)), dtype=bool)
    going = np.ones(n, dtype=bool)
    while going.any():
        k = np.flatnonzero(going)
        lives = np.where(
            rng.random(k.size) < 0.3,
            0.0,
            100.0 * (-np.log(rng.random(k.size))) ** (1 / 2.0),
        )
        repairs = np.where(
            rng.random(k.size) < 0.5,
            0.0,
            2.0 * (-np.log(rng.random(k.size))) ** (1 / 1.5),
        )
        failed = now[k] + lives
        failures[k] += failed[:, None] < t
        down[k] |= (failed[:, None] <= t) & (t < (failed + repairs)[:, None])
        now[k] = failed + repairs
        going[k] = now[k] < t[-1]
    for exact, simulated in (
        (rbd.expected_failures(t), failures),
        (rbd.point_unavailability(t), down),
    ):
        error = simulated.std(axis=0) / np.sqrt(n)
        assert np.all(np.abs(exact - simulated.mean(axis=0)) <= 4.0 * error)


def test_the_instrument_air_vote_is_down_in_proportion_to_its_hazard():
    # #670: the voting nodes of "instrument air" fail at 1e-12 an hour,
    # with a lognormal repair. Their downtime, and their chance of being
    # down, are that hazard times what they are at 1e-11 (to its second
    # order, lam T = 2e-9), where one less the availability was 4e-5 off.
    rbd = catalogue.repairable_kinds()["instrument air"]
    vote = rbd.components["vote"]

    def one(scale):
        return RepairableRBD(
            [("s", "u"), ("u", "t")],
            {"u": NonRepairable(W([scale, 1.0]), vote.time_to_replace)},
        )

    downtime = rbd.expected_events(200.0).node_downtime["vote"]
    tenfold = one(1e11).expected_events(200.0).node_downtime["u"]
    assert downtime == pytest.approx(tenfold / 10.0, rel=1e-8, abs=0.0)
    # Against lam * integral of (T - x) P(R > x) by mpmath (#670): the
    # grid's points are exact and it is read linearly between them, a
    # trapezoid sum of the down probability, whose second derivative
    # integrates to -lam: under by h^2 lam / 12 to its leading term, at
    # most twice that with the rest.
    from repyability.rbd import _curves

    curve = _curves._availability_curves(
        rbd, 200.0, set(), state=_curves._states(rbd, None, set())
    )["vote"]
    assert curve.early is None
    h = curve.times[1]
    exact = 2.215191e-10
    assert abs(downtime / exact - 1.0) <= 2.0 * h * h * 1e-12 / 12.0 / exact
    t = np.array([1.0, 2.0, 50.0, 200.0])
    np.testing.assert_allclose(
        one(1e12).point_unavailability(t),
        one(1e11).point_unavailability(t) / 10.0,
        rtol=1e-8,
        atol=0.0,
    )
    # Past its repair, lam E[R], E[R] = e^(0.1 + 0.1^2 / 2).
    assert one(1e12).point_unavailability([50.0])[0] == pytest.approx(
        1e-12 * np.exp(0.105), rel=1e-8, abs=0.0
    )


def test_an_upgrade_to_the_same_life_within_the_first_step_changes_nothing():
    # Units dead on arrival, replaced in no time half the time, upgraded
    # at 0.2 (inside the grid's first step) to the very same life, the
    # unit in service kept: the same unit as without the upgrade.
    life, repair = W([1000.0, 2.0], f0=0.3), W([2.0, 1.5], f0=0.5)

    def diagram(upgrade):
        spec = {"reliability": life, "repairability": repair}
        if upgrade:
            spec["upgrade"] = {
                "at": 0.2,
                "reliability": life,
                "replace_in_service": False,
            }
        return RepairableRBD([("s", "u"), ("u", "t")], {"u": spec})

    t = np.array([1.0, 100.0, 1000.0, 3000.0])
    plain, upgraded = diagram(False), diagram(True)
    np.testing.assert_allclose(
        upgraded.expected_failures(t), plain.expected_failures(t), rtol=1e-14
    )
    np.testing.assert_allclose(
        upgraded.point_unavailability(t),
        plain.point_unavailability(t),
        rtol=1e-12,
    )


def grid_series(part, horizon):
    """The later units' renewals and the life's CDF that a unit's grids
    convolve for its counts (``_direct``'s arguments), each grid's."""
    from repyability.rbd import _curves
    from repyability.rbd import _point_availability as grid

    taken = []
    summed = grid._direct

    def taking(a, b):
        taken.append((a.copy(), b.copy()))
        return summed(a, b)

    rbd = RepairableRBD([("s", "u"), ("u", "t")], {"u": part})
    states = _curves._states(rbd, None, set())
    try:
        grid._direct = taking
        _curves._availability_curves(
            rbd, horizon, set(), counts=True, state=states
        )
    finally:
        grid._direct = summed
    return taken


@pytest.mark.parametrize(
    "part, horizon",
    [
        (NonRepairable(surv.LogNormal.from_params([7.0, 0.8]), E([0.1])), 1e4),
        (NonRepairable(W([500.0, 1.5]), E([0.5])), 1.0),
        (
            NonRepairable(E([1e-3]), surv.ExactEventTime.from_params([5.0])),
            3000.0,
        ),
        (NonRepairable(W([100.0, 4.0]), E([0.5])), 1000.0),
        (NonRepairable(surv.ExactEventTime.from_params([50.0])), 400.0),
    ],
)
def test_the_counts_terms_are_each_to_their_own_rounding(part, horizon):
    for a, b in grid_series(part, horizon):
        assert_own_rounding(a, b)


def test_a_long_grid_s_counts_terms_are_each_to_their_own_rounding():
    # One grid of 300,000 steps of half an hour, built as it is.
    from repyability.rbd import _point_availability as grid

    taken = []
    summed = grid._direct

    def taking(a, b):
        taken.append((a.copy(), b.copy()))
        return summed(a, b)

    life, repair = W([500.0, 1.5]), E([0.5])
    try:
        grid._direct = taking
        grid._grid_curve(
            lambda x: life.ff(np.asarray(x, dtype=float)),
            knots(life),
            lambda s: repair.sf(np.asarray(s, dtype=float)),
            knots(repair),
            0.5,
            300_000,
            counts=True,
        )
    finally:
        grid._direct = summed
    ((a, b),) = taken
    assert len(a) > 300_000
    assert_own_rounding(a, b)


def assert_own_rounding(a, b):
    """Each term of ``_direct(a, b)`` against its direct sum. A sum of
    ``k + 1`` products in floats is within ``k`` ulps of the sum of their
    absolute values (the standard bound on a recursive sum's rounding,
    ``gamma_k`` to first order), which ``_direct`` keeps each term to, so
    the two differ by at most twice that. Checked at the first 2,000 terms
    and at 2,000 others drawn evenly."""
    from repyability.rbd._point_availability import _direct

    eps = np.finfo(float).eps
    n = len(a)
    got = _direct(a, b)
    at = np.unique(
        np.concatenate(
            [np.arange(min(n, 2000)), np.linspace(0, n - 1, 2000)]
        ).astype(int)
    )
    for k in at:
        terms = a[: k + 1] * b[k::-1]
        direct = float(np.sum(terms))
        own = 2.0 * max(k, 1) * eps * float(np.sum(np.abs(terms)))
        assert abs(got[k] - direct) <= own, (n, k, got[k], direct)


@pytest.mark.parametrize("horizon", [1000.0, 5000.0])
def test_a_weibull_s_early_counts_whatever_the_horizon(horizon):
    # Weibull(100, 4), repaired at 0.5 an hour: a few steps in, the later
    # units add at most F q / (1 - q), q = G F (a failure, a repair and a
    # life within t), whatever the grid's largest count (the review of
    # #670: an FFT's rounding was 1e-4 of these counts).
    from repyability.rbd import _curves

    life = W([100.0, 4.0])
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")], {"u": NonRepairable(life, E([0.5]))}
    )
    curve = _curves._availability_curves(
        rbd,
        horizon,
        set(),
        counts=True,
        state=_curves._states(rbd, None, set()),
    )["u"]
    t = np.array([2.0, 3.0, 5.0]) * curve.times[1]
    first = life.ff(t)
    q = -np.expm1(-0.5 * t) * first
    later = curve.events(t)["failures"] - first
    assert np.all(later >= -1e-15 * first)
    assert np.all(later <= first * q / (1.0 - q) + 1e-15 * first)


def test_a_rarely_failing_exponential_unit_s_downtime_is_its_closed_form():
    # An exponential life at 1e-12 an hour and repair at 1: down in all
    # lam / s (T + (exp(-s T) - 1) / s) hours by T, s = lam + mu. Its
    # curve is its closed form, and the window's integral is refined to
    # 1e-8 of its integrand (_quadrature.TOLERANCE); one less the
    # availability was 2e-5 off.
    lam, mu, horizon = 1e-12, 1.0, 200.0
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")], {"u": NonRepairable(E([lam]), E([mu]))}
    )
    s = lam + mu
    exact = lam / s * (horizon + np.expm1(-s * horizon) / s)
    downtime = rbd.expected_events(horizon).node_downtime["u"]
    assert downtime == pytest.approx(exact, rel=1e-8, abs=0.0)


def test_a_rarely_failing_unit_under_shutdowns_is_down_in_proportion():
    # Held off line by a shutdown, a unit failing at 1e-12 an hour is
    # down in proportion to its hazard, as at 1e-11 (to its second order,
    # lam T = 1.5e-9); one less the availability was 4e-5 off.
    repair = surv.LogNormal.from_params([0.1, 0.1])

    def diagram(scale):
        return RepairableRBD(
            [("s", "u"), ("u", "t")],
            {"u": {"reliability": W([scale, 1.0]), "repairability": repair}},
            shutdowns={
                "x": {
                    "period": 200.0,
                    "duration": 10.0,
                    "scope": ["u"],
                    "idle_ageing": False,
                }
            },
        )

    rare = diagram(1e12).expected_events(150.0).node_downtime["u"]
    tenfold = diagram(1e11).expected_events(150.0).node_downtime["u"]
    assert rare == pytest.approx(tenfold / 10.0, rel=1e-8, abs=0.0)


def test_a_standby_pair_of_exact_lives_is_up_until_both_can_fail():
    # A cold standby pair of 50-hour lives, one repair at a time: the
    # second unit cannot fail before 100, so the pair is down with a
    # chance of exactly 0 before then (the FFT's rounding gave 1e-71).
    from repyability.rbd import _standby_cycle

    curve = _standby_cycle.over_time(
        surv.ExactEventTime.from_params([50.0]), W([2.0, 1.5]), 0.25, 800, 1.0
    )
    down = curve.down_at(np.array([1.0, 10.0, 40.0, 49.0, 60.0]))
    assert np.all(down == 0.0)


def test_a_weibull_unit_s_down_probability_off_the_grid_is_its_own():
    # #677: Weibull(500, 1.5) repaired at 0.5 an hour, down at 1e-6 and
    # 1e-3: the first unit's integral of f(s) exp(-0.5 (t - s)) over
    # [0, t], by mpmath (40 digits). Worked out at t itself, from the
    # life's own density by Gauss-Legendre: to the rounding of a sum over
    # its pieces (some 2,000, so 2,000 eps of the value). The later units
    # add what the grid holds of them: under F(t) q / (1 - q), q = G(t)
    # F(t), past the grid's first cell; within it, the failures at its
    # first point (at most F(h) q(h)) spread over the cell, 2 t / h of
    # them before t. The grid read on a line gave 2.47e-12 at 1e-6, 27
    # times the truth.
    from repyability.rbd import _curves

    life, repair = W([500.0, 1.5]), E([0.5])
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")], {"u": NonRepairable(life, repair)}
    )
    t = np.array([1e-6, 1e-3])
    horizon = 1.0
    exact = np.array([8.9442701211446323365e-14, 2.82786151612496606e-9])
    got = rbd.point_unavailability(np.append(t, horizon))[:2]
    curve = _curves._availability_curves(
        rbd, horizon, set(), state=_curves._states(rbd, None, set())
    )["u"]
    h = curve.times[1]

    def q(x):
        return repair.ff(x) * life.ff(x)

    later = np.where(
        t < h,
        2.0 * t / h * life.ff(h) * q(h),
        life.ff(t) * q(t) / (1.0 - q(t)),
    )
    rounding = 2000 * np.finfo(float).eps * exact
    assert np.all(np.abs(got - exact) <= later + rounding)


def test_a_rarely_failing_unit_inside_its_repair_is_down_as_itself():
    # #677: failing at 1e-9 an hour, repaired in a LogNormal(0.1, 0.1)
    # time, down at times inside the repair's span: the first unit's
    # integral of lam exp(-lam s) P(R > t - s), by mpmath. Worked out at t
    # from the life's own density by Gauss-Legendre (to its rounding,
    # far below the rest); the later units add at most lam t of it (a
    # second failure within t). Read on a line between the grid's points
    # it was 1.4% off.
    lam = 1e-9
    rbd = RepairableRBD(
        [("s", "u"), ("u", "t")],
        {
            "u": NonRepairable(
                W([1.0 / lam, 1.0]), surv.LogNormal.from_params([0.1, 0.1])
            )
        },
    )
    t = np.array([0.8, 1.0, 1.1, 1.2, 1.5])
    exact = np.array(
        [
            7.9998714240941270505e-10,
            9.9203047892718866774e-10,
            1.0610697766860858754e-9,
            1.0961761894805420069e-9,
            1.1106621390323832637e-9,
        ]
    )
    got = rbd.point_unavailability(np.append(t, 200.0))[:-1]
    assert np.all(np.abs(got / exact - 1.0) <= lam * t)
