"""A unit's renewal grid read between its points (#677): its expected
failures and its probability of being down are as close to their closed
forms at any time as at the grid's points, and tiny ones keep their digits
from the first instant; and a system's values over a window, integrated
over times of their own, agree with its units'. Against closed forms and
values worked out with mpmath (40 digits, recorded here)."""

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.special import gammainc, gammaln

from repyability import NodeState, NonRepairable, RepairableRBD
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
        # to an ulp of it. And that a unit has failed since the start is
        # one of two chances, where some were dead then: as many units more or
        # less, over the cell, as an ulp of those.
        rounding = 2.0 * np.finfo(float).eps * running[-1]
        rounding += h * np.spacing(float(life.ff(np.zeros(1))[0]))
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
    # (their repairs last an hour or so).
    unit = one(W([10.0, 1.5], gamma=5.0), repair)
    assert not unit.point_unavailability([1.0, 4.999, 5.0]).any()
    assert not unit.expected_events([1.0, 4.999, 5.0]).node_downtime["u"].any()
    late = np.array([1e-4, 5e-4, 1e-3, 2e-3, 4e-3, 6e-3])
    down = unit.expected_events(np.append(5.0 + late, 6.0)).node_downtime["u"]
    failed = (late / 10.0) ** 1.5 * late / 2.5
    off = 1.0 - down[:-1] / failed
    assert np.all(off > -1e-6) and np.all(off < late + 1e-6), off


def test_from_the_end_of_a_guaranteed_life():
    # No unit fails before 2,017.5 hours, then at a rate lam, and is back
    # at a rate mu, half an hour on average, guaranteed again: so up to
    # another 2,017.5 hours on, down with probability lam / (mu - lam)
    # (exp(-lam s) - exp(-mu s)), s hours after. The finer grids start
    # there. On those of 2 hours that start at 0, a unit's first hours down
    # from there were 13% too long and those of a pair in parallel 9% too
    # short, 2 hours on, and 6% too long 10 hours on.
    lam, mu, end = 1.0 / 30_000.0, 2.0, 2017.5
    unit = {"reliability": W([1.0 / lam, 1.0], gamma=end)}
    unit["repairability"] = E([mu])
    pair = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": unit, "b": unit},
    )
    s = np.array([0.01, 0.5, 2.0, 10.0, 20.0, 100.0, 1900.0])

    def integral(rate):
        return -np.expm1(-rate * s) / rate

    share = lam / (mu - lam)
    events = pair.expected_events(end + s)
    np.testing.assert_allclose(
        one(unit["reliability"], E([mu])).point_unavailability(end + s),
        share * (np.exp(-lam * s) - np.exp(-mu * s)),
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        events.node_downtime["a"],
        share * (integral(lam) - integral(mu)),
        rtol=1e-8,
    )
    both = integral(2.0 * lam) - 2.0 * integral(lam + mu) + integral(2.0 * mu)
    np.testing.assert_allclose(
        events.system_downtime, share**2 * both, rtol=1e-8
    )


@pytest.mark.parametrize("duration", [None, FIXED([6.0])])
@pytest.mark.parametrize("due", [2100.0, 6000.0])
def test_a_part_within_its_guaranteed_life_is_the_new_part_later(
    duration, due
):
    # Nothing happens to a part before the 2,017.5 hours it cannot fail
    # in: a thousand hours old, it is the new part a thousand hours later,
    # though its grid's points are not.
    spec = {"policy": "age", "interval": due}
    if duration is not None:
        spec["duration"] = duration
    rbd = one(W([9e3, 2.5], gamma=2017.5), LN([1.0, 0.5]), preventive=spec)
    x = np.array([500.0, 1017.0, 1017.6, 1020.0, 1090.0, 1099.0])
    aged = {"state": {"u": NodeState(age=1000.0)}}
    np.testing.assert_allclose(
        rbd.point_unavailability(x, **aged),
        rbd.point_unavailability(1000.0 + x),
        rtol=1e-6,
        atol=0.0,
    )
    old = rbd.expected_events(x, **aged)
    new = rbd.expected_events(1000.0 + x)
    np.testing.assert_allclose(
        old.system_downtime, new.system_downtime, rtol=1e-6, atol=0.0
    )
    np.testing.assert_allclose(
        old.node_failures["u"], new.node_failures["u"], rtol=1e-6, atol=0.0
    )


@pytest.mark.parametrize("due", [None, np.nextafter(100.1, 200.0)])
def test_a_window_that_ends_as_the_guarantee_does(due):
    # To a rounding either side of it, where the grid that starts there
    # has no step of its own left.
    end = 100.1
    spec = {} if due is None else {"preventive": {"interval": due}}
    rbd = one(W([9000.0, 1.0], gamma=end), E([2.0]), **spec)
    for x in (np.nextafter(end, 0.0), end, np.nextafter(end, 200.0)):
        assert rbd.point_unavailability([x])[0] < 1e-15
        events = rbd.expected_events([x])
        assert events.node_failures["u"][0] < 1e-15
        assert events.system_downtime[0] < 1e-15


@pytest.mark.parametrize("duration", [0.0, 6.0])
def test_a_part_replaced_before_its_guaranteed_life_ends(duration):
    # It cannot fail before 270, and is replaced at 100: every replacement
    # falls on its date, those after 270 too, and it is up but for them.
    spec = {"interval": 100.0}
    if duration:
        spec["duration"] = FIXED([duration])
    rbd = one(W([250.0, 2.5], gamma=270.0), E([0.5]), preventive=spec)
    cycle = 100.0 + duration
    x = np.array([99.0, 101.0, 269.0, 271.0, 280.0, 299.0, 320.0, 555.0])
    done = np.floor((x + duration) / cycle)
    events = rbd.expected_events(x)
    np.testing.assert_allclose(events.node_preventive["u"], done, atol=1e-12)
    np.testing.assert_allclose(events.node_failures["u"], 0.0, atol=1e-12)
    replaced = np.floor(x / cycle) * cycle + 100.0 <= x
    np.testing.assert_allclose(
        rbd.point_unavailability(x), replaced * (duration > 0.0), atol=1e-12
    )


def test_a_steep_life_is_down_as_its_failures_until_the_first_repair():
    # Repaired in exactly 24 hours, a unit is down until then if it has
    # failed: here as the fifth power of the time. A step's mean is then
    # under a third of the sum of its ends, as where what is down at a point
    # is back well within the step; taken for that, it was 12% off.
    k, lam = 5.0, 0.005
    rbd = one(G([k, lam]), FIXED([24.0]))
    x = np.geomspace(0.05, 23.9, 300)
    failed = gammainc(k, lam * x)
    down = rbd.point_unavailability(np.append(x, 3000.0))[:-1]
    np.testing.assert_allclose(down, failed, rtol=1e-4)
    hours = x * failed - k / lam * gammainc(k + 1.0, lam * x)
    events = rbd.expected_events(np.append(x, 3000.0))
    np.testing.assert_allclose(
        events.system_downtime[:-1], hours, rtol=1e-4, atol=1e-18
    )


def test_what_is_down_at_a_replacement_age_is_back_within_hours():
    # Replaced at 6,000 hours in no time, on a grid of 6 hours a step; its
    # repairs take half an hour on average, so what was down at 6,000 is
    # back as exp(-2 s), and beside it only the new part's few failures.
    # Read on a line to the next point it was 4 to 7 times too likely 1 to
    # 3 hours on; the parabola with the step's integral falls below 0, and
    # cut there made the system down for longer than its one part.
    rbd = one(W([9000.0, 2.5]), E([2.0]), preventive={"interval": 6000.0})
    s = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0])
    down = rbd.point_unavailability(6000.0 + s)
    before, after = rbd.expected_failures([6000.0, 6050.0])
    new = (after - before) / 50.0 / 2.0
    exact = down[0] * np.exp(-2.0 * s) - new * np.expm1(-2.0 * s)
    assert np.all(np.abs(down / exact - 1.0) < 0.2), down / exact
    events = rbd.expected_events([6003.0, 7000.0, 30_000.0])
    np.testing.assert_allclose(
        events.system_downtime, events.node_downtime["u"], rtol=1e-7
    )


class NoQuantiles:
    """A user's own repair time, with no quantile function."""

    def __init__(self, model):
        self.sf, self.ff, self.mean = model.sf, model.ff, model.mean


@pytest.mark.parametrize(
    "repair",
    [
        NoQuantiles(E([2.0])),
        surv.MixtureModel.from_params(
            surv.ExactEventTime, [[0.5], [4.0]], [0.2, 0.8]
        ),
    ],
)
def test_a_repair_with_no_quantile_function(repair):
    # Failing at a constant rate lam, once settled a unit is down for lam D
    # / (1 + lam D), D its mean repair. With no quantiles to split the
    # integrals of its survival function at, a repair far shorter than the
    # step fell between their points: at 50,000 hours one of half an hour
    # on average was down 98% too rarely, and one of half an hour (one in
    # 5) or 4 hours twice as often as it is.
    lam = 1e-5
    loss = lam * float(repair.mean())
    rbd = one(W([1.0 / lam, 1.0]), repair)
    down = rbd.point_unavailability([100.0, 1000.0, 50_000.0])
    np.testing.assert_allclose(down, loss / (1.0 + loss), rtol=1e-7)


def test_a_repair_that_takes_no_time_most_of_the_time():
    # 99.9% of repairs in no time, the others at a rate mu: up and in a
    # repair are two states, the second entered at a rate lam / 1000. The
    # early grids are to follow the repairs that take time: laid by the
    # quartiles of all of them there were none, and the unit was down 59%
    # too rarely in the first minutes, and 28% 5 hours on.
    lam, mu = 1e-5 / 1000.0, 0.25
    rbd = one(W([1e5, 1.0]), E([mu], f0=0.999))
    s = np.array([1e-3, 0.1, 1.0, 5.0, 20.0, 100.0])
    np.testing.assert_allclose(
        rbd.point_unavailability(np.append(s, 8760.0))[:-1],
        -lam / (lam + mu) * np.expm1(-(lam + mu) * s),
        rtol=1e-4,
    )


#: A repair whose length varies.
E_REPAIR = E([0.5])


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
@pytest.mark.parametrize("repair", [E_REPAIR, FIXED([3.0]), "instant"])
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
    rbd = one(life, repair, **spec)
    if life.dist.name == "ExactEventTime" and repair is not E_REPAIR:
        # Every cycle lasts the same: on no grid, each failure in its turn.
        x = np.linspace(0.0, 500.0, 20_001)
        takes = 0.0 if repair == "instant" else 3.0
        counts = np.ceil(np.maximum(x - 50.0, 0.0) / (50.0 + takes))
        np.testing.assert_array_equal(rbd.expected_failures(x), counts)
        return
    for grid in grids_of(rbd, 500.0):
        x = np.linspace(0.0, grid.times[-1], 20 * len(grid.times) + 1)
        counts = grid.unit_events.events(x)["failures"]
        rounding = 1e-15 * len(grid.times) * counts.max()
        assert np.diff(counts).min() >= -rounding


@pytest.mark.parametrize("sure", [97.0, 300.0, 1000.0])
@pytest.mark.parametrize("stages", [0.111, 0.4, 3.0])
def test_at_whole_multiples_of_a_guaranteed_life(sure, stages):
    # So many gamma lives in a row are a gamma after as many guaranteed
    # times: by k of these, no k-th failure can have come, however many of
    # those that start then fail at once.
    life = surv.Gamma.from_params([stages, stages / 1000.0], gamma=sure)
    k = np.arange(1, 8)
    at = sure * k
    by = np.maximum(at[:, None] - sure * k, 0.0) * stages / 1000.0
    right = gammainc(stages * k, by).sum(axis=1)
    found = NonRepairable(life).failures(at).expected_failures
    np.testing.assert_allclose(found, right, rtol=5e-5)


@pytest.mark.parametrize("sure", [5.0, 97.0, 1000.0, 8000.0])
@pytest.mark.parametrize("age", [0.0, 3.2345])
@pytest.mark.parametrize("stages", [0.111, 0.2, 0.5])
def test_just_after_whole_multiples_of_a_guaranteed_life(stages, age, sure):
    # Many of the k-th failures come as soon as they can, faster than a grid
    # sized by the life follows: as many gamma lives in a row, by hand.
    life = surv.Gamma.from_params([stages, stages / 1000.0], gamma=sure)
    k, since = np.arange(1, 400), np.array([1e-6, 0.01, 0.3, 2.0, 30.0])
    at = (sure * np.arange(1, 5)[:, None] + since).ravel()
    ran = np.maximum(np.round(at[:, None] - sure * k, 9), 0.0)
    right = gammainc(stages * k, ran * stages / 1000.0).sum(axis=1)
    found = NonRepairable(life).failures(at - age, age=age).expected_failures
    np.testing.assert_allclose(found, right, rtol=1e-4)


def test_just_after_a_guaranteed_life_with_units_dead_on_arrival():
    # Each that lasts comes after 1/9 that do not.
    given = {"gamma": 1000.0}
    life = surv.Weibull.from_params([1000.0, 0.4], f0=0.1, **given)
    lasting = surv.Weibull.from_params([1000.0, 0.4], **given)
    at = np.array([1000.2, 2000.0, 2000.3, 2010.0, 3000.5])
    live = NonRepairable(lasting).failures(at).expected_failures
    found = NonRepairable(life).failures(at).expected_failures
    assert found == pytest.approx((live + 0.1) / 0.9, rel=2e-5)


AT_AN_AGE = {
    "preventive": {"policy": "age", "interval": 3500.0, "duration": E([0.1])}
}


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize(
    "stages, takes, age, spec",
    [
        (1.0, 5.0, 0.0, {}),
        (0.6, 5.13, 0.0, {}),
        (1.0, 0.3, 0.0, {}),
        (1.0, 1000.0, 0.0, {}),
        (1.0, 5.0, 1000.0, {}),
        (1.0, 5.0, 0.0, AT_AN_AGE),
    ],
    ids=["even", "early", "quick", "slow", "aged", "at an age"],
)
def test_just_after_it_can_first_have_failed_again(
    stages, takes, age, spec, k
):
    # Lives guaranteed for 1000 h, then gammas of a mean of 100 h, each
    # repaired in as long: the k-th failure comes after so many gammas in a
    # row, and is back a repair later. Soon after that can first be, it is
    # next to all that is down, or fails: a grid sized by the life had 0.3 to
    # 5 times that within its first steps. (None comes to its replacement
    # age of 3500 h before the times asked for here.)
    life = G([stages, stages / 100.0], gamma=1000.0)
    since = np.array([-1.0, 0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 30.0])
    at = k * 1000.0 - age + (k - 1) * takes + since
    j = np.arange(1, 6)
    ran = at[:, None] - (j * 1000.0 - age) - (j - 1) * takes
    a, rate = stages * j, stages / 100.0

    def failed(y):
        return gammainc(a, rate * np.maximum(y, 0.0))

    def failing(y):
        y = np.maximum(y, 1e-300)
        return np.exp(a * np.log(rate * y) - rate * y - gammaln(a)) / y

    def area(y):
        y = np.maximum(y, 0.0)
        return y * failed(y) - a / rate * gammainc(a + 1.0, rate * y)

    back = ran - takes
    rbd = one(life, FIXED(takes), **spec)
    state = {"u": NodeState(age=age)} if age else None
    asked = np.append(at, 4000.0) if spec else at
    events = rbd.expected_events(asked, state=state)
    found = {
        "down": rbd.point_unavailability(asked, state=state),
        "time down": events.node_downtime["u"],
        "failures": events.node_failures["u"],
        "failing": rbd.failure_frequency(asked, state=state),
        "changing": -rbd.availability_rate(asked, state=state).rate,
    }
    right = {
        "down": failed(ran) - failed(back),
        "time down": area(ran) - area(back),
        "failures": failed(ran),
        "failing": failing(ran),
        "changing": failing(ran) - failing(back),
    }
    # (How fast it changes is as many as fail less as many as are back, and
    # passes 0: it is held to a part of those.)
    size = {**right, "changing": failing(ran) + failing(back)}
    for what, exact in right.items():
        off = np.abs(found[what][: len(at)] - exact.sum(axis=1))
        allowed = 1e-4 * size[what].sum(axis=1) + 1e-12
        assert np.all(off <= allowed), (what, off / allowed)


@pytest.mark.parametrize("shape, takes", [(0.5, 1.0), (0.5, 50.0), (0.7, 1.0)])
def test_just_after_a_repair_of_an_exact_time_is_over(shape, takes):
    # Down are those that failed within the last repair time, ``N(x) - N(x -
    # takes)`` of them, ``N`` the failures by then: the first, and a second a
    # repair and another life after it. The first to fail are back as steeply
    # as they failed, within a step of the grid (0.4% off there once).
    life = W([1000.0, shape])
    rbd = one(life, FIXED(takes))

    def second(x):
        if x <= takes:
            return 0.0

        def by(u):
            # The first failed as ``u ** (1 / shape)`` of the time left.
            first = (x - takes) * u ** (1.0 / shape)
            ahead = (first / 1000.0) ** shape
            slope = (x - takes) ** shape / 1000.0**shape
            return life.ff(x - takes - first) * np.exp(-ahead) * slope

        return quad(by, 0.0, 1.0, epsabs=0.0, epsrel=1e-10)[0]

    def failed(x):
        return float(life.ff(x)) + second(x) if x > 0.0 else 0.0

    x = takes * (1.0 + np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2]))
    right = [failed(t) - failed(t - takes) for t in x]
    np.testing.assert_allclose(rbd.point_unavailability(x), right, rtol=1e-4)
    # And the time down until then: ``N`` over the last repair time.
    stop = float(x[-2])
    parts = [stop - takes, 0.5 * takes, takes, stop]
    lost = sum(
        quad(failed, a, b, epsabs=0.0, epsrel=1e-9)[0]
        for a, b in zip(parts, parts[1:])
    )
    found = float(rbd.mission_unavailability(stop)) * stop
    assert found == pytest.approx(lost, rel=1e-5)


def test_dead_on_arrival_in_a_repair_that_none_is_back_from_yet():
    # Of the repairs (e ** 6.8 = 895 h, give or take a tenth), fewer than 1
    # in 1e12 are over by 390 h: down are those dead on arrival, and those
    # that have failed since.
    dead = 0.1
    life = surv.Gamma.from_params([10.0, 0.0057], f0=dead)
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": {"reliability": life, "repairability": LN([6.8, 0.1])}},
    )
    t = np.array([1.0, 200.0, 390.0])
    right = dead + (1.0 - dead) * gammainc(10.0, 0.0057 * t)
    down = rbd.point_unavailability(t)
    np.testing.assert_allclose(down, right, rtol=1e-7)


@pytest.mark.parametrize("down_for", [0.0, 0.0163])
def test_a_unit_starting_in_its_replacement_is_down_as_long_as_it_is(down_for):
    # Its own time down (the integral of its curve as it is read) and its
    # system's (summed on pieces) are one: it lost 0.29 h, where the sum of
    # the replacement and the wait for one that is not dead was split where
    # the first ends, on several grids.
    unit = {
        "reliability": E([0.001], f0=0.2),
        "repairability": E([0.004]),
        "preventive": {"interval": 612.0, "duration": E([22.0])},
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    state = {
        "a": NodeState(age=0, alive=False, down_for=down_for, maintenance=True)
    }
    t = np.array([0.1, 1.0, 3.3, 45.0, 101.0, 611.9, 1125.0, 1800.0])
    events = rbd.expected_events(t, state=state)
    np.testing.assert_allclose(
        events.node_downtime["a"], events.system_downtime, rtol=1e-5
    )
