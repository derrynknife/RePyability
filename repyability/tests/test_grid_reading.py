"""A unit's renewal grid read between its points (#677): its expected
failures and its probability of being down are as close to their closed
forms at any time as at the grid's points, and tiny ones keep their digits
from the first instant; and a system's values over a window, integrated
over times of their own, agree with its units'. Against closed forms and
values worked out with mpmath (40 digits, recorded here)."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, RepairableRBD
from repyability.rbd import _curves

E, W = surv.Exponential.from_params, surv.Weibull.from_params
LN, G = surv.LogNormal.from_params, surv.Gamma.from_params
FIXED, N = surv.ExactEventTime.from_params, surv.Normal.from_params

#: How far into its cell each time read between the points is.
INTO = (0.1, 0.25, 0.5, 0.75, 0.9)


def one(life, repair, **spec):
    unit = {"reliability": life, "repairability": repair, **spec}
    return RepairableRBD([("s", "u"), ("u", "t")], {"u": unit})


def grids_of(rbd, end):
    """The unit's curve to ``end``, and the finer ones it starts with."""
    state = _curves._states(rbd, None, set())
    curves = _curves._availability_curves(
        rbd, end, set(), counts=True, state=state
    )
    grid, grids = curves["u"], []
    while grid is not None:
        grids.append(grid)
        grid = grid.early
    return grids


def furthest_off(curve, read, exact):
    """How far ``read`` is from ``exact``, relatively and at most: at the
    points of ``curve``'s grid past its early ones, and between them."""
    points = curve.times[curve.times > curve.early.times[-1]][:-1]
    at, *between = (
        np.abs(read(t) / exact(t) - 1.0).max()
        for t in (points + s * curve.times[1] for s in (0.0, *INTO))
    )
    return at, max(between)


def test_counts_are_as_close_between_the_points_as_at_them():
    # An Erlang-2 life at rate lam, renewed at once, fails M(t) = lam t / 2
    # - 1/4 + exp(-2 lam t) / 4 times by t. Read on a line between the
    # points the counts were 4.4e-7 off, against 1.8e-7 at them.
    lam = 1.0 / 200.0
    curve = grids_of(one(G([2.0, lam]), "instant"), 4000.0)[0]
    at, between = furthest_off(
        curve,
        lambda t: curve.events(t)["failures"],
        lambda t: lam * t / 2.0 - 0.25 + np.exp(-2.0 * lam * t) / 4.0,
    )
    assert at < 2e-7
    assert between < 1.001 * at


def test_the_chance_of_being_down_is_as_close_between_the_points():
    # An Erlang-2 life at rate lam, repaired at rate mu: three states, down
    # with probability lam^2 / (b - a) ((1 - exp(-a t)) / a - (1 -
    # exp(-b t)) / b), a and b the roots of s^2 - (2 lam + mu) s + lam^2 +
    # 2 lam mu. On a line it was 1.2e-6 off, against 5.2e-7 at the points.
    lam, mu = 1.0 / 200.0, 0.05
    total, product = 2.0 * lam + mu, lam * (lam + 2.0 * mu)
    root = np.sqrt(total * total - 4.0 * product)
    a, b = (total - root) / 2.0, (total + root) / 2.0
    curve = grids_of(one(G([2.0, lam]), E([mu])), 4000.0)[0]
    at, between = furthest_off(
        curve,
        curve.down_at,
        lambda t: (np.expm1(-b * t) / b - np.expm1(-a * t) / a)
        * (lam * lam / (b - a)),
    )
    assert at < 6e-7
    assert between < 1.01 * at


@pytest.mark.parametrize(
    "beta, exact",
    [
        (1.5, [8.9442701211446323365e-14, 2.82786151612496606e-9]),
        (3.0, [7.9999990000001e-27, 7.9990000999916672299e-18]),
    ],
)
def test_a_tiny_chance_of_being_down_keeps_its_digits(beta, exact):
    # int_0^t f(s) exp(-(t - s) / 2) ds, by mpmath, f the density of a
    # Weibull(500, beta): inside the grid's first step (a later unit adds
    # less than 1e-9 of it). On a line from 0 they were 38 times too high
    # at 1e-6 hours for a shape of 1.5, and 1e10 times for one of 3.
    rbd = one(W([500.0, beta]), E([0.5]))
    down = rbd.point_unavailability([1e-6, 1e-3, 10_000.0])
    np.testing.assert_allclose(down[:2], exact, rtol=1e-7, atol=0.0)
    # The one #677 was raised on, to the digits it asks for.
    assert down[0] == pytest.approx(exact[0], rel=1e-10, abs=0.0)


def test_a_unit_that_rarely_fails_is_down_as_its_repair_goes():
    # Failing at 1e-9 an hour with a repair LogNormal(0.1, 0.1): lam int_0^t
    # exp(-lam (t - u)) R(u) du, by mpmath, as the first repairs end. It was
    # 1.4% off at 1.1 hours before the early grids followed the repair of a
    # unit that rarely fails.
    exact = {
        0.8: 7.9998714240941270505e-10,
        0.9: 8.9936033319489259616e-10,
        1.0: 9.9203047892718866774e-10,
        1.1: 1.0610697766860858754e-9,
        1.2: 1.0961761894805420069e-9,
        1.3: 1.1077422449892452075e-9,
        1.5: 1.1106621390323832637e-9,
    }
    # A Weibull of shape 1: an exponential life's closed form is not taken.
    down = one(W([1e9, 1.0]), LN([0.1, 0.1])).point_unavailability(list(exact))
    np.testing.assert_allclose(down, list(exact.values()), rtol=1e-8, atol=0.0)


def test_a_repair_far_shorter_than_a_step():
    # Repairs of some 3 minutes on a life of a year, read between points 8
    # hours apart: down for the rate of failing then times the mean repair,
    # 0.05 e^0.045 hours (the rate moves by 1e-6 of itself in 10 hours).
    rbd = one(W([8760.0, 1.2]), LN([np.log(0.05), 0.3]))
    before, after = rbd.expected_failures([19_990.3, 20_010.3])
    down = rbd.point_unavailability([20_000.3])[0]
    rate = (after - before) / 20.0
    assert down == pytest.approx(rate * 0.05 * np.exp(0.045), rel=2e-6)


def test_a_unit_that_may_be_dead_on_arrival_from_the_first_instant():
    # A constant rate lam with 30% dead on arrival, put right at once half
    # the time and at rate mu else: two states, up and in a repair. A new
    # unit is in a repair at once with probability d = q (1 - p) / (1 - q
    # p), after k = q / (1 - q p) failures; so the unit is down with
    # probability D, dD/dt = a (1 - D) - b D from D(0) = d, a = lam (1 - p +
    # p d) and b = mu (1 - d), and has failed k + integral of (lam (1 + p k)
    # (1 - D) + mu k D) times. The grid's points are off by the square of
    # their step over the repair's width, which the finer grids laid for
    # such a unit keep to the 1e-8 that a line between them would not.
    lam, mu, q, p = 0.01, 0.5, 0.3, 0.5
    d, k = q * (1.0 - p) / (1.0 - q * p), q / (1.0 - q * p)
    a, b = lam * (1.0 - p + p * d), mu * (1.0 - d)
    settled = a / (a + b)

    def down(t):
        return settled + (d - settled) * np.exp(-(a + b) * t)

    def failures(t):
        was = settled * t - (d - settled) * np.expm1(-(a + b) * t) / (a + b)
        return k + lam * (1.0 + p * k) * (t - was) + mu * k * was

    unit = one(E([lam], f0=q), E([mu], f0=p))
    t = np.concatenate([np.geomspace(1e-7, 1.0, 400), np.linspace(1, 60, 400)])
    np.testing.assert_allclose(
        unit.point_unavailability(t), down(t), rtol=5e-8
    )
    np.testing.assert_allclose(
        unit.expected_events(t).node_failures["u"], failures(t), rtol=5e-8
    )


def test_failures_after_an_exact_repair_of_units_dead_on_arrival():
    # A Weibull(100, 2) life with 5% dead on arrival, each repaired in
    # exactly 12 hours: by a time t within the second repair the first unit
    # has failed F(t) times and the one after it F(t - 12 - s), s the first
    # one's failure: at s = 0 with probability q, else at its density (by
    # Gauss-Legendre). The first repairs end most of the way through the
    # finest grid, where a norm that underflowed once let the FFT's
    # rounding through as counts: 1e15 failures by 14.4 hours.
    q, repair = 0.05, 12.0

    def life(x):
        return q - (1.0 - q) * np.expm1(-((x / 100.0) ** 2))

    t = np.arange(122, 240) / 10.0
    u = t - repair
    nodes, weights = np.polynomial.legendre.leggauss(16)
    s = 0.5 * np.multiply.outer(u, 1.0 + nodes)
    density = (1.0 - q) * 2.0 * s / 100.0**2 * np.exp(-((s / 100.0) ** 2))
    after = q * life(u) + 0.5 * u * (
        (density * life(u[:, None] - s)) @ weights
    )
    unit = one(W([100.0, 2.0], f0=q), FIXED([repair]))
    events = unit.expected_events(np.append(t, 60.0))
    np.testing.assert_allclose(
        events.node_failures["u"][:-1], life(t) + after, rtol=1e-7
    )


@pytest.mark.parametrize("end", [1000.0, 1125.0, 1750.0, 3000.7])
def test_a_series_fails_as_often_as_its_units(end):
    # Repaired at once, so that the system fails whenever either does. The
    # system's count is an integral over the window of each unit's, read at
    # the integral's own times; on a line between the grid's points it was
    # up to 4.3e-9 from their sum.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": NonRepairable(W([400.0, 2.0]), "instant"),
            "b": NonRepairable(E([1.0 / 900.0]), "instant"),
        },
    )
    events = rbd.expected_events(end)
    units = sum(events.node_failures.values())
    assert events.system_failures == pytest.approx(units, rel=1e-13)


@pytest.mark.parametrize(
    "life, repair, end",
    [
        (W([100.0, 2.5]), LN([1.0, 0.6]), 333.3),
        (W([100.0, 2.5]), FIXED([4.0]), 333.3),
        (G([3.0, 0.02]), W([20.0, 0.8]), 777.7),
    ],
)
def test_a_system_of_one_unit_is_down_as_long_as_the_unit(life, repair, end):
    # The system's downtime by quadrature of the unit's chance of being
    # down, and the unit's own by product integration.
    events = one(life, repair).expected_events(end)
    unit = events.node_downtime["u"]
    assert events.system_downtime == pytest.approx(unit, rel=1e-9)


@pytest.mark.parametrize(
    "life, repair, end",
    [
        (W([100.0, 2.5]), LN([1.0, 0.6]), 300.0),
        (W([1000.0, 2.0], f0=0.3), W([2.0, 1.5], f0=0.5), 3000.0),
        (N([100.0, 5.0]), E([0.5]), 300.0),
    ],
)
def test_the_reading_has_each_cell_s_own_integral(life, repair, end):
    # Between two points the probability is read so that its integral is
    # the grid's own (``grid_downtime``'s): here by Gauss-Legendre, on
    # halves of each cell. In a grid's first cell it is read closer than
    # the grid has it.
    x, w = np.polynomial.legendre.leggauss(16)
    for grid in grids_of(one(life, repair), end):
        starts, h = grid.times[:-1], float(grid.times[1])
        read = np.zeros(len(starts))
        for half in (0.0, 0.5):
            into = h * (half + 0.25 * (1.0 + x))
            at = grid._grid_down(np.add.outer(starts, into).ravel())
            read += 0.25 * h * (at.reshape(len(starts), -1) @ w)
        running = grid.grid_downtime(grid.times)
        # The first unit's failures across a cell are the life's own CDF,
        # whose integral the grid takes by four Gauss points. A cell's own
        # is the difference of two of a running sum's values, each rounded
        # to an ulp of it.
        rounding = 2.0 * np.finfo(float).eps * running[-1]
        np.testing.assert_allclose(
            read[1:], np.diff(running)[1:], rtol=1e-8, atol=rounding
        )


@pytest.mark.parametrize("repair", [E([0.5]), LN([0.0, 0.5])])
def test_a_window_s_downtime_is_the_integral_of_what_the_curve_reads(repair):
    # Windows that end within a step: of the finest grid's first, where the
    # chance of being down rises as the time to the 2.5, and further on.
    # The integral of the point values themselves, to the window's end, by
    # Gauss-Legendre on the pieces the reading is smooth on (halved
    # towards 0 in the first step).
    curve = one(W([60.0, 2.5]), repair)
    curve = _curves._availability_curves(
        curve,
        1000.0,
        set(),
        counts=True,
        state=_curves._states(curve, None, set()),
    )["u"]
    grids = [curve]
    while grids[-1].early is not None:
        grids.append(grids[-1].early)
    first = float(grids[-1].times[1])
    points = np.unique(np.concatenate([grid.times for grid in grids]))
    points = np.append(first * 0.5 ** np.arange(40, 0, -1), points[1:])
    ends = np.array([1e-3 * first, 0.3 * first, first, 2.7 * first, 33.3])
    nodes, weights = np.polynomial.legendre.leggauss(8)
    for x, got in zip(ends, curve.downtime(ends)):
        edges = np.unique(np.append(points[points < x], [0.0, x]))
        half = 0.5 * np.diff(edges)
        at = edges[:-1, None] + half[:, None] * (1.0 + nodes)
        down = curve.down_at(at.ravel()).reshape(at.shape)
        assert got == pytest.approx(
            float(half @ (down @ weights)), rel=2e-8, abs=0.0
        )


@pytest.mark.parametrize("repair", [LN([0.0, 0.5]), E([1.0])])
def test_a_unit_that_cannot_have_failed_is_never_down(repair):
    # A life that starts at 5 hours: windows that end just before or after
    # it, within the grid's step there, were down for less than no time.
    # By s after it, (s / 10) ** 1.5 of the units have failed, and been
    # down s / 2.5 each; of those, repaired already, at most one in 1 / s
    # (their repairs last an hour or so), read as from the start of the
    # step the 5 hours are in.
    unit = one(W([10.0, 1.5], gamma=5.0), repair)
    assert not unit.point_unavailability([1.0, 4.999, 5.0]).any()
    assert not unit.expected_events([1.0, 4.999, 5.0]).node_downtime["u"].any()
    step = grids_of(unit, 6.0)[-1].times[1]
    late = np.array([1e-4, 5e-4, 1e-3, 2e-3, 4e-3, 6e-3])
    down = unit.expected_events(np.append(5.0 + late, 6.0)).node_downtime["u"]
    failed = (late / 10.0) ** 1.5 * late / 2.5
    off = 1.0 - down[:-1] / failed
    assert np.all(off > -1e-6) and np.all(off < late + step + 1e-6), off


@pytest.mark.parametrize(
    "life",
    [
        FIXED([50.0]),
        N([100.0, 5.0]),
        W([100.0, 60.0]),
        W([100.0, 0.5]),
        W([100.0, 2.0], f0=0.3),
    ],
)
@pytest.mark.parametrize("repair", [E([0.5]), FIXED([3.0]), "instant"])
@pytest.mark.parametrize("age", [None, 80.0])
def test_expected_failures_never_fall(life, repair, age):
    # However narrow the life: at 20 times across each step of each grid.
    spec = {}
    if age is not None:
        spec["preventive"] = {
            "policy": "age",
            "interval": age,
            "duration": E([0.25]),
        }
    for grid in grids_of(one(life, repair, **spec), 500.0):
        x = np.linspace(0.0, grid.times[-1], 20 * len(grid.times) + 1)
        counts = grid.unit_events.events(x)["failures"]
        rounding = 1e-15 * len(grid.times) * counts.max()
        assert np.diff(counts).min() >= -rounding
