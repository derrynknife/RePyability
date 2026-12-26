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
from repyability.rbd import _point_availability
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


def first_step(part, horizon, x):
    """The step of the grid that gives a unit's counts at ``x`` (its
    finest early grid that reaches ``x``), for a horizon."""
    from repyability.rbd import _curves

    rbd = RepairableRBD([("s", "u"), ("u", "t")], {"u": part})
    curve = _curves._availability_curves(
        rbd,
        horizon,
        set(),
        counts=True,
        state=_curves._states(rbd, None, set()),
    )["u"]
    while curve.early is not None and curve.early.times[-1] >= x:
        curve = curve.early
    return float(curve.times[1])


def test_dead_on_arrival_replaced_at_once_whatever_the_other_times():
    # 30% dead on arrival, replaced at once (#673): the units at 0 are
    # w = 1 / 0.7, so just after 0, 0.3 w = 3/7 have failed, whatever
    # other times are asked for. Over 3/7, the count at x within the
    # grid's first cell (step h) holds, a priori:
    # - the units at 0's own continuous failures, w F_c(x) (F_c = 0.7 H,
    #   H Weibull(1000, 2)'s CDF);
    # - the renewals the grid holds at its point 0, the units at 0's
    #   continuous failures in the first cell renewed at once (at most
    #   w^2 F_c(h)), each against F_c(x) and against the atom 0.3 by the
    #   share of the point's hat before x, 1 - (1 - x / h)^2;
    # - those at its point 1 (at most w^2 F_c(2 h), the first two
    #   cells'), against the atom by the share of its hat before x,
    #   (x / h)^2 / 2;
    # with 2 ulps for the sums. By 10 hours, M = 3/7 + 10/7 (H + H * H +
    # H * H * H), by mpmath.
    life = W([1000.0, 2.0], f0=0.3)
    part = NonRepairable(life)
    w, x = 1.0 / 0.7, 1e-6

    def continuous(t):
        return 0.7 * W([1000.0, 2.0]).ff(t)

    for times in ([x], [x, 10.0]):
        h = first_step(part, max(times), x)
        r = min(x / h, 1.0)
        bound = (
            w * continuous(x)
            + w
            * w
            * continuous(h)
            * (continuous(x) + 0.3 * (1 - (1 - r) ** 2))
            + w * w * continuous(2 * h) * 0.3 * r * r / 2
        )
        got = part.failures(np.array(times), 0.0).expected_failures
        assert 0.0 <= got[0] - 3 / 7 <= bound + 2 * np.spacing(3 / 7)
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
    """Its downtime against mpmath to the grid's 1e-9: the accuracy of the
    grid's values at its points that ``_point_availability``'s docstring
    states, which product integration keeps between them."""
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
    # Against mpmath (#670, #685, 40 digits): the first unit's downtime,
    # int_0^T sf(u) F(T - u) du with F the life's CDF, and the second's
    # (its failure the sum of two lives and a repair); a third adds
    # (lam T)^2 = 4e-20 of it. Read linearly between its points, the
    # grid's downtime was the trapezoid of its values, under by h^2 lam /
    # 12 (1.4e-5 of it). Integrated exactly between them (product
    # integration), it is as close as its values at its points are: the
    # cells' integrals, to the grid's 1e-9 (as the rarely failing unit's
    # above), and (lam T)^2.
    from repyability.rbd import _curves

    curve = _curves._availability_curves(
        rbd, 200.0, set(), state=_curves._states(rbd, None, set())
    )["vote"]
    h = curve.times[1]
    exact = 2.2151908368375751753e-10 + 2.1844488281475004647e-20
    assert h * h * 1e-12 / 12.0 / exact > 1e-5
    assert downtime == pytest.approx(exact, rel=1e-9 + 4e-20, abs=0.0)
    # And on that grid alone, whatever finer one takes its first cells.
    (alone,) = curve._own_downtime(np.array([200.0]))
    assert alone == pytest.approx(exact, rel=1e-9 + 4e-20, abs=0.0)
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


def test_terms_too_small_to_square_are_each_to_their_own_rounding():
    # As a life's that starts very slowly: from 1e-200, and tilted down
    # further, their squares are 0 as floats, and so was the bound on
    # their products' error, whatever the products were.
    a = 1e-200 * np.exp(np.minimum(np.arange(4000) / 10.0, 300.0))
    b = np.exp(-np.arange(4000) / 50.0)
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


def test_a_grid_s_transforms_go_with_their_series():
    # Of a grid of millions of points, the transforms of what was only on
    # the way to something else took most of 5 GB.
    rng = np.random.default_rng(3)
    a, b, c = rng.random((3, 100))
    spectra = _point_availability._Spectra(100)
    for _ in range(5):
        abc = spectra.convolve(spectra.convolve(a, b), c)
    np.testing.assert_allclose(
        abc, np.convolve(np.convolve(a, b), c)[:100], atol=1e-11
    )
    assert set(spectra._known) == {id(a), id(b), id(c)}
