"""Exact point and mission availability from new (issue #117).

``RepairableRBD.point_availability`` gives the probability that the system
is up at each time, every component new at 0, and ``mission_availability``
its mean over ``[0, t]``. The references are closed forms (exponential up
and down times; a component always up but for its fixed-time replacements;
sums of gamma maintenance times; periodic tests), the long-run values the
curves settle at (``mean_availability``) with the start-up term renewal
theory predicts, grids four times finer, and the simulation
(``availability``) on the benchmark diagrams.
"""

import math

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import comb
from scipy.special import gamma as gamma_function

import repyability.rbd._point_availability as point_availability
from repyability import DegradingNode, NodeState, RepairableRBD, StandbyModel
from repyability.rbd import _curves
from repyability.rbd._point_availability import since_start
from repyability.tests.test_performance_equivalence import (
    instrument_air,
    repairable_rbds,
)

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params
GAMMA = surv.Gamma.from_params
FIXED = surv.ExactEventTime.from_params


def unit(life, repair, **extra):
    return {"reliability": life, "repairability": repair, **extra}


def alone(spec):
    return RepairableRBD([("s", "c"), ("c", "t")], {"c": spec})


def pair(spec_a, spec_b, parallel=True):
    edges = (
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
        if parallel
        else [("s", "a"), ("a", "b"), ("b", "t")]
    )
    return RepairableRBD(edges, {"a": spec_a, "b": spec_b})


def age(interval, duration=None):
    preventive = {"interval": interval, "policy": "age"}
    if duration is not None:
        preventive["duration"] = duration
    return preventive


def block(interval, duration=None):
    preventive = {"interval": interval, "policy": "block"}
    if duration is not None:
        preventive["duration"] = duration
    return preventive


def exponential(lam, mu, t):
    """Up at ``t``: a unit with failure rate ``lam`` and repair rate
    ``mu``, up at 0."""
    t = np.asarray(t, dtype=float)
    return mu / (lam + mu) + lam / (lam + mu) * np.exp(-(lam + mu) * t)


def mean_of(curve, t):
    """The mean of ``curve`` over ``[0, t]``, by adaptive quadrature."""
    return quad(curve, 0.0, t, limit=500, epsabs=1e-13, epsrel=1e-13)[0] / t


def exponential_sum(lam, mu):
    """A unit's point availability as ``{decay rate: coefficient}``."""
    return {0.0: mu / (lam + mu), lam + mu: lam / (lam + mu)}


def times(p, q):
    out: dict = {}
    for c1, a1 in p.items():
        for c2, a2 in q.items():
            out[c1 + c2] = out.get(c1 + c2, 0.0) + a1 * a2
    return out


def plus(p, q, scale=1.0):
    out = dict(p)
    for c, a in q.items():
        out[c] = out.get(c, 0.0) + scale * a
    return out


def value(p, t):
    return sum(a * np.exp(-c * t) for c, a in p.items())


def mean(p, T):
    """The mean over ``[0, T]`` of a sum of exponentials, exactly."""
    total = sum(
        a * (T if c == 0.0 else -np.expm1(-c * T) / c) for c, a in p.items()
    )
    return total / T


# -- Closed forms -------------------------------------------------------------


def test_one_component_with_exponential_times():
    lam, mu = 0.1, 1.0
    rbd = alone(unit(E([lam]), E([mu])))
    t = np.array([0.0, 0.3, 1.0, 2.5, 10.0, 100.0])
    # In closed form (the grid was 8e-7 off).
    assert np.abs(
        rbd.point_availability(t) - exponential(lam, mu, t)
    ).max() < (1e-14)
    windows = np.array([0.5, 1.0, 10.0, 1000.0])
    exact = (
        mu / (lam + mu)
        + lam
        / (lam + mu) ** 2
        * (1.0 - np.exp(-(lam + mu) * windows))
        / windows
    )
    assert np.abs(rbd.mission_availability(windows) - exact).max() < 1e-13


@pytest.mark.parametrize("parallel", [True, False], ids=["parallel", "series"])
def test_time_scales_far_apart(parallel):
    # Failure rates from 1e-2 to 1e-5 and repairs of an hour to twenty:
    # each unit in closed form, the system exact at every time.
    rates = [(0.01, 0.5), (0.001, 0.05), (1e-5, 1.0)]
    specs = [unit(E([lam]), E([mu])) for lam, mu in rates]
    names = ["a", "b", "c"]
    if parallel:
        edges = [("s", n) for n in names] + [(n, "t") for n in names]
    else:
        edges = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")]
    rbd = RepairableRBD(edges, dict(zip(names, specs)))
    system = {0.0: 1.0}
    for lam, mu in rates:
        up = exponential_sum(lam, mu)
        system = times(system, plus({0.0: 1.0}, up, -1.0) if parallel else up)
    if parallel:
        system = plus({0.0: 1.0}, system, -1.0)
    # From half an hour: on a grid, the slowest unit's step was 20 h and
    # more, far longer than its 1 h repairs, so the values held to 3e-7
    # only from 200 h on.
    t = np.array([0.5, 3.0, 40.0, 200.0, 1000.0, 5000.0, 60000.0, 250000.0])
    assert np.abs(rbd.point_availability(t) - value(system, t)).max() < 1e-14
    for window in [1000.0, 20000.0, 300000.0]:
        assert rbd.mission_availability(window) == pytest.approx(
            mean(system, window), abs=1e-13
        )


def test_an_exponential_unit_is_its_closed_form_whatever_else_is_asked():
    # A repair 250 times shorter than the life: a grid sized by the life
    # and the last time asked for was 1.1e-5 off at t = 0.5 asked with
    # t = 1000 (and 6e-14 asked alone), in its mission availability
    # 8.6e-6 and in its expected failures 9.3e-8.
    lam, mu = 0.002, 0.5
    s = lam + mu
    rbd = alone(unit(E([lam]), E([mu])))
    t = np.array([0.5, 3.0, 40.0, 1000.0, 1e5])
    down = lam / s * -np.expm1(-s * t)
    np.testing.assert_allclose(
        rbd.point_availability(t), 1.0 - down, rtol=1e-15
    )
    np.testing.assert_allclose(
        rbd.point_availability(t),
        1.0 - rbd.point_unavailability(t),
        rtol=1e-15,
    )
    assert rbd.point_availability(0.5) == rbd.point_availability(t)[0]
    failures = lam * mu / s * t + (lam / s) ** 2 * -np.expm1(-s * t)
    np.testing.assert_allclose(rbd.expected_failures(t), failures, rtol=1e-12)
    mission = mu / s + lam / s * -np.expm1(-s * t) / (s * t)
    events = rbd.expected_events(t)
    np.testing.assert_allclose(
        np.ravel(events.system_failures), failures, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.ravel(events.system_downtime), t - mission * t, rtol=1e-9
    )
    np.testing.assert_allclose(
        rbd.mission_availability(t), mission, rtol=1e-13
    )
    curve = _curves._node_curve(
        rbd, "c", rbd.components["c"], 1000.0, True, False, False, None
    )
    assert isinstance(curve, point_availability.ExponentialCurve)
    # Repaired at once: never down, failing at its rate.
    instant = alone(unit(E([lam]), FIXED([0.0])))
    np.testing.assert_array_equal(instant.point_availability(t), 1.0)
    np.testing.assert_allclose(
        instant.expected_failures(t), lam * t, rtol=1e-12
    )


def test_only_a_new_exponential_unit_has_the_closed_form():
    # Down at 0, or with another life or repair: the renewal grid, as
    # before. Up at an age, it is as new (a constant rate has no memory).
    def curve(spec, start=None):
        rbd = alone(spec)
        return _curves._node_curve(
            rbd, "c", rbd.components["c"], 100.0, True, False, False, start
        )

    closed = point_availability.ExponentialCurve
    grid = point_availability.GridCurve
    assert isinstance(curve(unit(E([0.01]), E([1.0]))), closed)
    assert isinstance(curve(unit(W([100.0, 1.0]), E([1.0]))), closed)
    assert isinstance(curve(unit(W([100.0, 1.5]), E([1.0]))), grid)
    assert isinstance(curve(unit(E([0.01]), LN([0.0, 0.5]))), grid)
    exponential_unit = unit(E([0.01]), E([1.0]))
    assert isinstance(curve(exponential_unit, NodeState(age=5.0)), closed)
    down = NodeState(alive=False, down_for=0.5)
    assert isinstance(curve(exponential_unit, down), grid)


def test_the_start_up_term():
    # From new, a unit that wears out fails less early on: its expected
    # uptime over [0, T] is A T + b + o(1), with
    # b = A (E[C^2] / 2 E[C] - E[U^2] / 2 E[U]) for up times U and cycles C.
    shape, scale, mu, sigma = 2.5, 100.0, 1.0, 0.6
    rbd = alone(unit(W([scale, shape]), LN([mu, sigma])))
    A = rbd.mean_availability()
    up = scale * gamma_function(1 + 1 / shape)
    up2 = scale**2 * gamma_function(1 + 2 / shape)
    down = math.exp(mu + sigma**2 / 2)
    down2 = math.exp(2 * mu + 2 * sigma**2)
    cycle, cycle2 = up + down, up2 + 2 * up * down + down2
    b = A * (cycle2 / (2 * cycle) - up2 / (2 * up))
    for T in [1e4, 1e5, 1e6]:
        start_up = T * (rbd.mission_availability(T) - A)
        assert start_up == pytest.approx(b, rel=1e-6)
    # And the curve itself settles at the long-run value.
    assert rbd.point_availability(20 * cycle) == pytest.approx(A, abs=1e-10)


def test_the_first_order_system_start_up_term():
    # The check from issue #117: a system's mission average approaches
    # A + sum_i I_i b_i / T, I_i each unit's Birnbaum importance at the
    # long-run availabilities (to first order: the rest are products of
    # the units' small start-up terms). Reliafy's simulation of this
    # sample gave 0.9996857014 +- 4.3e-7 over 600,000 h.
    rbd = instrument_air()
    T = 600_000.0
    A = rbd.mean_availability()
    predicted = 0.0
    for node, component in rbd.components.items():
        life, repair = component.reliability, component.time_to_replace
        if life.dist.name == "Exponential":
            (rate,) = np.ravel(life.params)
            up, up2 = 1 / rate, 2 / rate**2
        else:
            scale, shape = np.ravel(life.params)
            up = scale * gamma_function(1 + 1 / shape)
            up2 = scale**2 * gamma_function(1 + 2 / shape)
        mu, sigma = np.ravel(repair.params)
        down = math.exp(mu + sigma**2 / 2)
        down2 = math.exp(2 * mu + 2 * sigma**2)
        cycle, cycle2 = up + down, up2 + 2 * up * down + down2
        b = up / cycle * (cycle2 / (2 * cycle) - up2 / (2 * up))
        importance = rbd.mean_availability(
            working_nodes=[node]
        ) - rbd.mean_availability(broken_nodes=[node])
        predicted += importance * b / T
    exact = rbd.mission_availability(T) - A
    assert predicted == pytest.approx(3.81e-6, abs=0.01e-6)
    assert exact == pytest.approx(predicted, rel=0.03)
    assert abs(A + exact - 0.9996857014) < 4.3e-7


# -- Age replacement ----------------------------------------------------------


def test_age_replacement_up_to_and_at_the_age():
    life, repair = W([60.0, 2.5]), LN([0.5, 0.5])
    plain = alone(unit(life, repair))
    maintained = alone(
        unit(life, repair, preventive=age(30.0, LN([0.0, 0.3])))
    )
    # Before the age nothing is due: the same as without the schedule.
    t = np.array([1.0, 10.0, 20.0, 29.9])
    assert (
        np.abs(
            maintained.point_availability(t) - plain.point_availability(t)
        ).max()
        < 1e-7
    )
    # At it, the unit that has not failed goes down for its maintenance.
    survive = float(np.ravel(life.sf(np.array([30.0])))[0])
    assert maintained.point_availability(30.0) == pytest.approx(
        plain.point_availability(30.0) - survive, abs=1e-7
    )
    assert maintained.point_availability(5000.0) == pytest.approx(
        maintained.mean_availability(), abs=1e-10
    )


def test_later_age_replacements_are_exact():
    # A unit replaced at age 10 before it can fail is maintained from
    # 10 (n + 1) + T_n for one more maintenance, T_n the sum of n of them:
    # with gamma maintenance times, T_n is gamma too.
    shape, rate, interval = 3.0, 2.0, 10.0
    rbd = alone(
        unit(
            FIXED([2 * interval]),
            E([1.0]),
            preventive=age(interval, GAMMA([shape, rate])),
        )
    )

    def exact(t):
        down = 0.0
        for n in range(12):
            s = t - (n + 1) * interval
            if s < 0:
                break
            done = st.gamma.cdf(s, n * shape, scale=1 / rate) if n else 1.0
            down += done - st.gamma.cdf(s, (n + 1) * shape, scale=1 / rate)
        return 1.0 - down

    t = np.concatenate(
        [
            interval * (n + 1) + n * 1.5 + np.linspace(-2.0, 6.0, 41)
            for n in range(6)
        ]
    )
    exact_values = np.array([exact(x) for x in t])
    assert np.abs(rbd.point_availability(t) - exact_values).max() < 1e-6
    assert rbd.mission_availability(55.0) == pytest.approx(
        mean_of(np.vectorize(exact), 55.0), abs=1e-8
    )


def test_units_replaced_together_go_down_together(monkeypatch):
    # Two units in parallel, both new at 0 and replaced at the same age:
    # their later maintenances nearly coincide, which is when the pair is
    # down. The mission average agrees with a grid four times finer.
    spec = unit(
        W([8000.0, 3.0]),
        LN([math.log(24.0), 0.5]),
        preventive=age(4000.0, LN([0.0, 0.3])),
    )
    rbd = pair(spec, dict(spec))
    windows = [10_000.0, 40_000.0]
    default = rbd.mission_availability(windows)
    monkeypatch.setattr(_curves, "_POINT_STEPS", 4000)
    fine = rbd.mission_availability(windows)
    assert np.abs(default - fine).max() < 2e-8
    # Without the maintenance of units that each reach their age kept off
    # the grid, the pair's downtime would be some 40% short.
    assert 1.0 - default[1] == pytest.approx(4.723e-5, rel=0.001)


def test_age_replacement_matches_the_simulation():
    spec = unit(
        W([40.0, 3.0]),
        LN([0.0, 0.5]),
        preventive=age(20.0, LN([math.log(0.5), 0.3])),
    )
    rbd = pair(spec, dict(spec))
    T = 100.0
    result = rbd.availability(
        T, mc_samples=20_000, seed=5, control_variate=False
    )
    window = result.mean_availability_interval(confidence=0.999)
    assert window.lower <= rbd.mission_availability(T) <= window.upper
    lower, upper = result.availability_interval(confidence=0.999)
    t = np.array([10.0, 20.05, 20.3, 40.4, 41.0, 60.9, 75.0])
    index = np.searchsorted(result.timeline, t, side="right") - 1
    exact = rbd.point_availability(t)
    assert np.all(
        (lower[index] <= exact + 1e-9) & (exact <= upper[index] + 1e-9)
    )


# -- Block replacement --------------------------------------------------------


def test_block_replacement_of_a_unit_that_is_never_down_otherwise():
    # Instant repair: the unit is up but for its replacements, from each
    # block time k T for d, whatever its life.
    T, d = 100.0, 4.0
    rbd = alone(
        unit(W([150.0, 2.0]), "instant", preventive=block(T, FIXED([d])))
    )
    t = np.array([50.0, 99.9, 100.0, 103.9, 104.0, 250.0, 302.0, 304.5])
    assert rbd.point_availability(t).tolist() == pytest.approx(
        [1, 1, 0, 0, 1, 1, 0, 1], abs=1e-12
    )
    windows = np.array([100.0, 102.0, 450.0, 1000.0])
    down = np.array([0.0, 2.0, 4 * d, 9 * d + 0.0])
    assert rbd.mission_availability(windows) == pytest.approx(
        1.0 - down / windows, abs=1e-12
    )


def test_block_replacement_from_new():
    life, repair = W([100.0, 2.5]), LN([1.5, 0.5])
    plain = alone(unit(life, repair))
    rbd = alone(unit(life, repair, preventive=block(60.0, LN([0.5, 0.3]))))
    # The first interval is the unit's own: nothing is due before 60.
    t = np.array([5.0, 30.0, 59.0])
    assert (
        np.abs(rbd.point_availability(t) - plain.point_availability(t)).max()
        < 1e-7
    )
    # At a block time, the unit that is up goes down to be replaced.
    assert rbd.point_availability(60.0) == pytest.approx(0.0, abs=1e-12)
    # Later it repeats from one interval to the next, about its long-run
    # profile, whose mean is the long-run availability.
    late = 60.0 * 40 + np.linspace(0.0, 60.0, 60_001)[:-1] + 0.0005
    values = rbd.point_availability(late)
    assert np.abs(rbd.point_availability(late + 60.0) - values).max() < 1e-12
    assert values.mean() == pytest.approx(rbd.mean_availability(), abs=1e-7)
    A = rbd.mean_availability()
    start_up = [T * (rbd.mission_availability(T) - A) for T in (1e4, 1e6)]
    assert start_up[0] == pytest.approx(start_up[1], abs=1e-4)


def test_block_replaced_units_in_step():
    # Units replaced at the same block times are replaced together: a
    # parallel pair of units always up but for their replacements is down
    # whenever they are.
    T, d = 100.0, 4.0
    spec = unit(E([0.01]), "instant", preventive=block(T, FIXED([d])))
    rbd = pair(spec, dict(spec))
    assert rbd.mission_availability(1000.0) == pytest.approx(
        1.0 - 9 * d / 1000.0, abs=1e-12
    )


# -- Hidden failures ----------------------------------------------------------


def test_hidden_failures_found_by_periodic_tests():
    lam, tau = 0.01, 10.0
    rbd = alone(unit(E([lam]), "instant", inspection={"interval": tau}))
    t = np.array([0.0, 5.0, 9.99, 10.0, 17.5, 1234.5])
    expected = np.exp(-lam * np.mod(t, tau))
    assert np.abs(rbd.point_availability(t) - expected).max() < 1e-12
    k, r = 123, 4.0
    exact = (k * (1 - math.exp(-lam * tau)) + (1 - math.exp(-lam * r))) / (
        lam * (k * tau + r)
    )
    assert rbd.mission_availability(k * tau + r) == pytest.approx(
        exact, abs=1e-12
    )


def test_mission_repeats_its_calendar(monkeypatch):
    # Past the time its units settle, the system's availability repeats
    # with the calendar (a common period of 50 here): integrating one
    # period and repeating it gives what integrating them all does.
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": unit(
                W([100.0, 2.5]),
                LN([1.5, 0.5]),
                preventive=block(25.0, LN([0.5, 0.3])),
            ),
            "b": unit(E([0.002]), "instant", inspection={"interval": 10.0}),
        },
    )
    windows = np.array([333.0, 2000.0, 4321.5])
    repeated = rbd.mission_availability(windows)
    monkeypatch.setattr(_curves, "_settling", lambda curves: (np.inf, None))
    assert rbd.mission_availability(windows) == pytest.approx(
        repeated, abs=1e-12
    )


# -- Structure ----------------------------------------------------------------


def test_forced_nodes():
    lam, mu = 0.1, 1.0
    spec = unit(E([lam]), E([mu]))
    rbd = pair(spec, unit(E([0.05]), E([0.5])))
    t = np.array([0.5, 2.0, 30.0])
    assert rbd.point_availability(t, broken_nodes=["b"]) == pytest.approx(
        exponential(lam, mu, t), abs=2e-7
    )
    assert rbd.point_availability(t, working_nodes=["b"]).tolist() == [1, 1, 1]
    assert rbd.mission_availability(
        30.0, broken_nodes=["a", "b"]
    ) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        rbd.point_availability(t, working_nodes=["x"])
    with pytest.raises(ValueError):
        rbd.mission_availability(30.0, working_nodes=["a"], broken_nodes=["a"])


def test_a_nested_rbd_is_its_own_structure_function():
    a = unit(W([100.0, 2.0]), LN([0.5, 0.5]))
    b = unit(W([80.0, 1.5]), E([0.2]))
    c = unit(E([0.02]), E([0.5]), preventive=block(40.0, FIXED([1.0])))
    inner = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": a, "b": b}
    )
    nested = RepairableRBD(
        [("s", "ab"), ("s", "c"), ("ab", "t"), ("c", "t")],
        {"ab": inner, "c": c},
    )
    flat = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t"), ("s", "c"), ("c", "t")],
        {"a": a, "b": b, "c": c},
    )
    t = np.array([0.0, 3.0, 40.0, 41.0, 150.0, 2000.0])
    assert (
        np.abs(nested.point_availability(t) - flat.point_availability(t)).max()
        < 1e-12
    )
    for method in ["p", "c"]:
        assert nested.mission_availability(
            [100.0, 3000.0], method=method
        ) == pytest.approx(
            flat.mission_availability([100.0, 3000.0]), abs=1e-12
        )


@pytest.mark.parametrize(
    "name",
    sorted(set(repairable_rbds()) - {"inspected"}),
)
def test_matches_the_simulation(name):
    rbd = repairable_rbds()[name]
    T = 200.0
    result = rbd.availability(
        T, mc_samples=4000, seed=11, control_variate=False
    )
    window = result.mean_availability_interval(confidence=0.999)
    assert window.lower <= rbd.mission_availability(T) <= window.upper
    lower, upper = result.availability_interval(confidence=0.999)
    t = np.linspace(0.0, T, 9)
    index = np.searchsorted(result.timeline, t, side="right") - 1
    exact = rbd.point_availability(t)
    assert np.all(
        (lower[index] <= exact + 1e-9) & (exact <= upper[index] + 1e-9)
    )


# -- Models -------------------------------------------------------------------


def test_instant_repair_is_always_up():
    rbd = alone(unit(W([100.0, 2.0]), "instant"))
    assert rbd.point_availability([0.0, 10.0, 1e4]).tolist() == [1, 1, 1]
    # To rounding: the integral of a constant 1 sums the quadrature's
    # weights, exact to a few units of rounding in some numpy versions.
    assert rbd.mission_availability(100.0) == pytest.approx(1.0, abs=1e-15)


def test_units_dead_on_arrival_and_units_that_never_fail():
    dead = alone(unit(W([100.0, 2.0], f0=0.1), E([0.5])))
    assert dead.point_availability(0.0) == pytest.approx(0.9)
    assert dead.point_availability(1e4) == pytest.approx(
        dead.mean_availability(), abs=1e-10
    )
    # With p < 1 some unit eventually never fails: the unit ends up for good.
    lasting = alone(unit(W([100.0, 2.0], lfp_p=0.8), E([0.5])))
    values = lasting.point_availability([0.0, 50.0, 500.0, 5000.0])
    assert values[0] == 1.0 and values[1] < values[2] < values[3]
    assert values[3] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("repairs", [0.1, 0.25, 1.0])
@pytest.mark.parametrize("t", [1e-4, 1e-3, 1.0])
def test_the_first_moments_of_units_dead_on_arrival(repairs, t):
    """One in five is dead on arrival, and none that works fails so soon: it
    is down from 0 for a repair, and for another with each that is dead. (The
    law of so long a time, cut into even parts at the middles of those that
    were not, was cut without end where a part ended just past a bend: at
    0.1 and 0.25 repairs an hour, over 1e-3 hours.)"""
    dead = 0.2
    rbd = alone(unit(W([9e5, 2.0], f0=dead), E([repairs])))
    out = 1.0 - math.exp(-repairs * (1.0 - dead) * t)
    failures = dead + dead**2 / (1.0 - dead) * out
    assert rbd.expected_failures(t) == pytest.approx(failures, rel=1e-8)
    down = dead * (1.0 - out)
    assert rbd.point_unavailability(t) == pytest.approx(down, rel=1e-8)


@pytest.mark.parametrize(
    "dead, repairs", [(0.5, 10.0), (0.2, 7.0), (0.35, 30.0)]
)
def test_the_last_of_the_units_dead_on_arrival_are_back(dead, repairs):
    # Down since 0 are those dead on arrival, and again each time one is put
    # in: fewer and fewer, by a rate less than the repairs'. Here they are
    # next to all that are down for over ten repairs, the last few of them on
    # the grid's own steps once (0.13% too many).
    rbd = alone(unit(W([3e3, 6.0], f0=dead), E([repairs])))
    t = np.array([4.0, 8.0, 12.0, 16.0]) / (repairs * (1.0 - dead))
    right = dead * np.exp(-repairs * (1.0 - dead) * t)
    down = rbd.point_unavailability(np.append(t, 3e4))[:-1]
    np.testing.assert_allclose(down, right, rtol=1e-4)


@pytest.mark.parametrize("shape", [0.5, 0.7, 1.5])
def test_the_first_moments_of_a_unit_replaced_at_an_age(shape):
    # As one never replaced has them, and whatever else is asked for: down
    # are those that have failed. (Asked for with a later time, half of them
    # were missing at 1e-9 h, or there were many times as many.)
    life = W([1000.0, shape])
    replaced = {"interval": 500.0}
    rbd = alone(unit(life, E([0.05]), preventive=replaced))
    t = np.array([1e-10, 1e-8, 1e-6, 1e-4])
    down = rbd.point_unavailability(np.append(t, 5000.0))[:-1]
    np.testing.assert_allclose(down, life.ff(t), rtol=1e-4, atol=1e-18)


def test_a_lifetime_known_exactly():
    # Failing at exactly 10 and repaired at rate 1: up to 10, then down
    # until the first repair ends (the next unit fails after 20).
    rbd = alone(unit(FIXED([10.0]), E([1.0])))
    t = np.array([2.0, 9.9, 10.5, 12.0, 15.0, 19.9])
    expected = np.where(t < 10.0, 1.0, 1.0 - np.exp(-(t - 10.0)))
    assert np.abs(rbd.point_availability(t) - expected).max() < 1e-7


# -- The grid -----------------------------------------------------------------


def test_the_error_falls_as_the_square_of_the_step(monkeypatch):
    rbd = alone(unit(W([100.0, 2.5]), LN([1.0, 0.6])))
    t = np.array([3.0, 40.0, 95.5, 250.0, 700.0])
    windows = np.array([50.0, 300.0, 5000.0])
    points, missions = [], []
    for steps in [500, 2000, 8000]:
        monkeypatch.setattr(_curves, "_POINT_STEPS", steps)
        points.append(rbd.point_availability(t))
        missions.append(rbd.mission_availability(windows))
    # Against the finest, past the early grids (256 steps of the grid,
    # some 20 h on the coarsest): the default grid is some 16 times
    # closer than one of a quarter of its steps.
    late = t > 50.0
    coarse = np.abs(points[0] - points[2])[late].max()
    default = np.abs(points[1] - points[2])[late].max()
    assert coarse / default > 8.0
    # Before that the early grids' steps follow the repair time, whatever
    # the grid's own (the coarsest was 1.5e-7 off at 3 h without them),
    # and so does the start of a mission.
    assert np.abs(points[0] - points[2])[~late].max() < 5e-9
    coarsest = np.abs(missions[0] - missions[2])
    assert coarsest[[0, 2]].max() < 5e-9
    assert np.abs(points[1] - points[2]).max() < 5e-8
    assert np.abs(missions[1] - missions[2]).max() < 5e-9
    # Over 300 h the coarsest grid's mission is as far off as its points
    # are, as the unit's own downtime on that grid is: 5.4e-9, falling as
    # the square of the step too. (Read on a line between the points it was
    # 1.3e-9, the line's own error there being of the other sign.)
    assert coarsest[1] / np.abs(missions[1] - missions[2])[1] > 8.0
    monkeypatch.setattr(_curves, "_POINT_STEPS", 500)
    down = rbd.expected_events(300.0).node_downtime["c"] / 300.0
    assert 1.0 - missions[0][1] == pytest.approx(down, rel=1e-9, abs=0.0)


def _on_one_grid(rbd, horizon, steps, **state):
    """The curve and expected failures of the one component of ``rbd``
    (``c``) on one grid of ``steps`` steps to ``horizon``, with no early
    grids: what ``unit_curve`` is given, worked out by ``_grid_curve``."""
    given = {}
    plain = _curves.unit_curve

    def kept(*arguments, **more):
        given["arguments"], given["more"] = arguments, more
        return plain(*arguments, **more)

    _curves.unit_curve = kept
    try:
        rbd.expected_failures(horizon, **state)
    finally:
        _curves.unit_curve = plain
    models = given["arguments"][:4]
    return point_availability._grid_curve(
        *models, horizon / steps, steps, **given["more"]
    )


SHORT_REPAIRS = {
    "weibull-1.5": (W([500.0, 1.5]), E([0.5]), {}),
    "weibull-0.8": (W([500.0, 0.8]), E([0.5]), {}),
    "lognormal": (E([0.002]), LN([0.5, 0.5]), {}),
    "lognormal-wide": (E([0.002]), LN([0.0, 1.5]), {}),
    "lognormal-narrow": (E([0.002]), LN([0.7, 0.05]), {}),
    "fixed": (E([0.002]), FIXED([2.0]), {}),
    "fixed-short": (E([0.002]), FIXED([0.1]), {}),
    "weibull-fixed": (W([500.0, 3.0]), FIXED([2.0]), {}),
    "down": (E([0.002]), E([0.5]), {"c": NodeState(alive=False)}),
    "aged": (W([500.0, 1.5]), E([0.5]), {"c": NodeState(age=100.0)}),
}


@pytest.mark.parametrize("name", sorted(SHORT_REPAIRS))
def test_a_short_repair_is_resolved_from_the_start(name, monkeypatch):
    # A repair some 250 times shorter than the life, with a life or a
    # repair that is not exponential (or a unit down at 0): the grid's
    # step follows the life and the last time asked for, and the early
    # grids the repair. Against one grid of an 8,192nd of an hour (and,
    # at 1000 h, the grid 16 times finer). Without the early grids the
    # values at 0.1 to 40 h, asked with 1000 h, were 2.4e-6 off (Weibull
    # 1.5), 2.7e-4 (Weibull 0.8), 1.2e-5 and 1.9e-5 (lognormal repairs),
    # 7.7e-5 (a fixed repair, a tenth of an hour before it ends), 2.6e-5
    # (down at 0) and 1.1e-5 (aged); the expected failures up to 2e-7
    # (1.1e-5 down at 0) and a mission's availability up to 3.4e-5. Now
    # 4.5e-9 at most (the failures 1.6e-8).
    life, repair, state = SHORT_REPAIRS[name]
    more = {"state": state} if state else {}
    rbd = alone(unit(life, repair))
    early = np.array([0.1, 0.25, 0.5, 1.0, 1.9, 2.1, 3.0, 4.1, 10.0, 40.0])
    t = np.append(early, 1000.0)
    fine = _on_one_grid(rbd, 64.0, 2**19, **more)
    found = rbd.point_availability(t, **more)
    np.testing.assert_allclose(found[:-1], fine.at(early), atol=2e-8)
    np.testing.assert_allclose(
        np.ravel(rbd.expected_failures(t, **more))[:-1],
        fine.events(early)["failures"],
        atol=2e-8,
    )
    # Whatever else is asked for, and from either side.
    for i in (0, 2, 6):
        alone_ = rbd.point_availability(t[i : i + 1], **more)[0]
        assert alone_ == pytest.approx(found[i], abs=2e-8)
    np.testing.assert_allclose(
        found, 1.0 - rbd.point_unavailability(t, **more), atol=1e-15
    )
    monkeypatch.setattr(_curves, "_POINT_STEPS", 16_000)
    finer = alone(unit(life, repair)).point_availability(t, **more)
    monkeypatch.undo()
    assert found[-1] == pytest.approx(finer[-1], abs=5e-9)
    # A mission from 0 takes the start in.
    step = 64.0 / 2**19
    for end in (3.0, 40.0):
        k = int(round(end / step))
        values = fine.at(fine.times[: k + 1])
        mean = (values.sum() - 0.5 * (values[0] + values[-1])) / k
        assert rbd.mission_availability(np.array([end, 1000.0]), **more)[
            0
        ] == pytest.approx(mean, abs=2e-8)


def test_a_fixed_repair_time_is_on_the_grid():
    # An exponential life repaired in exactly d: down at t <= d if failed
    # by then, and up to 2 d if it failed in the last d (whether up or in
    # a repair d before). The curve bends at d, which the grid has on its
    # points: 7.7e-5 off at 1.9 with d = 2 between two of them.
    lam, d = 0.002, 2.0
    rbd = alone(unit(E([lam]), FIXED([d])))
    t = np.array([0.5, 1.0, 1.9, 2.0, 2.1, 3.0, 3.9, 1000.0])
    a = np.maximum(t - d, 0.0)
    down = np.where(
        t <= d,
        -np.expm1(-lam * t),
        np.exp(-lam * a) * -np.expm1(-lam * d)
        + (-np.expm1(-lam * a) - lam * a * np.exp(-lam * a)),
    )
    np.testing.assert_allclose(
        rbd.point_unavailability(t)[:-1], down[:-1], atol=1e-9
    )
    # With a replacement age of a whole number of repair times, both are.
    aged = alone(unit(E([lam]), FIXED([d]), preventive=age(300.0)))
    np.testing.assert_allclose(
        aged.point_unavailability(t)[:-1], down[:-1], atol=1e-9
    )


def test_the_last_point_of_a_grid_is_as_the_others():
    # A unit down at 0, in closed form: every failure is a later unit's,
    # on the grid, whose last point held half of its renewals (7.1e-7 off
    # at the last time asked for, and 1.6e-5 on a grid of half an hour).
    lam, mu = 0.002, 0.5
    s = lam + mu
    rbd = alone(unit(E([lam]), E([mu])))
    state = {"c": NodeState(alive=False)}
    for t in ([1000.0], [40.0, 1100.0], [3.0, 777.0]):
        t = np.array(t)
        np.testing.assert_allclose(
            rbd.point_availability(t, state=state),
            mu / s * -np.expm1(-s * t),
            atol=2e-9,
        )


def test_later_maintenance_on_a_grid_of_its_own(monkeypatch):
    # The grid of ``ChainDips`` at half and double its resolution: the error
    # falls as the fourth power of its step. (Without the finer ones on which
    # each maintenance starts, which cover these times too.)
    monkeypatch.setattr(point_availability, "_CHAIN_GRIDS", 0)
    rbd = alone(
        unit(
            FIXED([20.0]),
            E([1.0]),
            preventive=age(10.0, GAMMA([3.0, 2.0])),
        )
    )
    t = 10.0 * np.arange(2, 7)[:, None] + np.linspace(5.6, 9.0, 33)[None, :]
    values = []
    for steps in [10, 20, 40]:
        monkeypatch.setattr(point_availability, "_CHAIN_STEPS", steps)
        values.append(rbd.point_availability(t.ravel()))
    ratio = (
        np.abs(values[1] - values[0]).max()
        / np.abs(values[2] - values[1]).max()
    )
    assert ratio > 10.0


@pytest.mark.parametrize("shape, rate", [(1.0, 5.0), (3.0, 2.0), (0.5, 1.0)])
def test_later_maintenance_from_its_start(shape, rate):
    # Units that never fail before they are replaced, at an age of 10, in
    # gamma times: the n-th maintenance starts at 10 n + T, T the sum of n -
    # 1 of them, a gamma time too. The curve bends at each due time, and its
    # values soon after were read across the bend: 36% off a thousandth of
    # an hour after the second.
    rbd = alone(
        unit(
            FIXED([20.0]),
            E([1.0]),
            preventive=age(10.0, GAMMA([shape, rate])),
        )
    )
    after = np.array([1e-6, 1e-4, 1e-2, 0.1, 0.3, 1.0, 3.0, 9.0])
    for n in (2, 3, 6):
        down = np.zeros(len(after))
        for m in range(1, n + 1):
            since = 10.0 * (n - m) + after
            started = st.gamma.cdf(since, shape * (m - 1), scale=1.0 / rate)
            if m == 1:
                started = np.ones(len(after))
            over = st.gamma.cdf(since, shape * m, scale=1.0 / rate)
            waiting = st.gamma.sf(since, shape * (m - 1), scale=1.0 / rate)
            going = st.gamma.sf(since, shape * m, scale=1.0 / rate)
            # From the smaller chances, to keep their digits.
            down += np.where(
                (started < 0.5) | (m == 1), started - over, going - waiting
            )
        # The chances of a sum of times add to 1, each to its rounding.
        np.testing.assert_allclose(
            rbd.point_unavailability(10.0 * n + after),
            down,
            rtol=1e-6,
            atol=1e-15,
        )


@pytest.mark.parametrize("shape", [0.2, 0.4, 1.0, 30.0])
def test_the_two_hundredth_maintenance(shape):
    # The same units, replaced at an age of 100 for 0.2 on average: while the
    # n-th has hardly ever begun yet, and once it is all but over. The grid of
    # a sum of so many times grew too coarse for how each of a small shape
    # begins: 0.02% off by the twentieth, and a chance of 3.7e-9 of the
    # sixtieth was given as none.
    rbd = alone(
        unit(
            FIXED([1000.0]),
            E([1.0]),
            preventive=age(100.0, GAMMA([shape, shape / 0.2])),
        )
    )
    chances = np.array([1e-8, 1e-5, 0.01, 0.5])
    for n in (20, 60, 200):
        late = st.gamma.ppf(chances, shape * (n - 1), scale=0.2 / shape)
        over = st.gamma.isf(chances, shape * n, scale=0.2 / shape)
        t = 100.0 * n + np.sort(np.concatenate([late, over]))
        down = np.zeros(len(t))
        for m in range(1, int(t[-1] // 100.0) + 1):
            since = np.maximum(t - 100.0 * m, 0.0)
            begun = [np.ones(len(t)), np.zeros(len(t))]
            if m > 1:
                law = st.gamma(shape * (m - 1), scale=0.2 / shape)
                begun = [law.cdf(since), law.sf(since)]
            law = st.gamma(shape * m, scale=0.2 / shape)
            early = law.cdf(since) < 0.5
            down += (t > 100.0 * m) * np.where(
                early, begun[0] - law.cdf(since), law.sf(since) - begun[1]
            )
        np.testing.assert_allclose(
            rbd.point_unavailability(t), down, rtol=1e-4
        )


def test_later_maintenance_that_ends_abruptly():
    # As above, in times uniform over [0, 2], whose sums' distribution is
    # Irwin and Hall's. A time that is as likely to be at its longest as at
    # any other is over up to a cell after that for the units that come late
    # in a cell, without which 0.4% of them were lost each time.
    def over(n, s):
        """The chance that ``n`` such times come to ``s`` or less."""
        x, k = np.clip(0.5 * s, 0.0, n)[:, None], np.arange(n + 1)
        terms = (-1.0) ** k * comb(n, k) * np.maximum(x - k, 0.0) ** n
        return terms.sum(axis=1) / math.factorial(n)

    uniform = surv.Uniform.from_params([0.0, 2.0])
    rbd = alone(unit(FIXED([20.0]), E([1.0]), preventive=age(10.0, uniform)))
    after = np.array([0.1, 0.7, 1.3, 1.9, 2.5, 4.1, 5.9])
    for n in (2, 3, 6):
        down = np.zeros(len(after))
        for m in range(1, n + 1):
            since = 10.0 * (n - m) + after
            before = over(m - 1, since) if m > 1 else 1.0
            down += before - over(m, since)
        np.testing.assert_allclose(
            rbd.point_unavailability(10.0 * n + after), down, atol=1e-8
        )


@pytest.mark.parametrize("rate", [235.8, 23.58, 2.358])
def test_maintenance_far_shorter_than_the_repair_at_first(rate):
    # A unit under repair at 0, for an exponential time, and never failing
    # before it is replaced, at an age of 500, in a gamma time: the n-th
    # replacement starts once the repair, n ages and n - 1 of those times are
    # over. The grid that follows the repair is wider than a time of a
    # hundredth of an hour, which lost 8% of the units at each replacement.
    mu, x = 0.0115, np.array([600.0, 1100.0, 1700.0, 2600.0])
    rbd = alone(
        unit(FIXED([1000.0]), E([mu]), preventive=age(500.0, GAMMA([2, rate])))
    )
    started = np.zeros(len(x))
    for n in range(1, 6):
        since, k = np.maximum(x - 500.0 * n, 0.0), 2 * (n - 1)
        if n == 1:
            started += -np.expm1(-mu * since)
            continue
        started += st.gamma.cdf(since, k, scale=1.0 / rate)
        started -= (
            (rate / (rate - mu)) ** k
            * np.exp(-mu * since)
            * st.gamma.cdf(since, k, scale=1.0 / (rate - mu))
        )
    state = {"c": NodeState(alive=False)}
    given = [
        rbd.expected_events(end, state=state).node_preventive["c"] for end in x
    ]
    np.testing.assert_allclose(given, started, rtol=1e-7)


def test_the_instant_that_two_dates_a_rounding_apart_are():
    # 518 is 45 after 473, and so is a date a rounding before 45: what
    # happens at either has happened by then, whichever is the nearer.
    a, b = np.nextafter(45.0, 0.0), 45.0
    given = since_start(np.array([517.0, 518.0, 519.0]), 473.0, [a, b])
    np.testing.assert_array_equal(given, [44.0, 45.0, 46.0])
    # A unit upgraded at 473 as it is replaced, in 45 hours, is back at 518,
    # and so is one whose replacement was under way: neither is down then.
    rbd = alone(
        unit(
            W([1000.0, 4.257], f0=0.4),
            FIXED([4.0]),
            preventive=age(428.0, FIXED([45.0])),
            upgrade={
                "at": 473.0,
                "reliability": W([1500.0, 1.45]),
                "replace_in_service": True,
            },
        )
    )
    just_after = 518.0 * (1.0 + 1e-9)
    at, after = rbd.point_unavailability([518.0, just_after])
    np.testing.assert_allclose(at, after, rtol=1e-6)
    assert at < 1e-3


# -- Arguments ----------------------------------------------------------------


def test_shapes_and_errors():
    rbd = alone(unit(E([0.1]), E([1.0])))
    assert isinstance(rbd.point_availability(1.0), float)
    assert isinstance(rbd.mission_availability(1.0), float)
    grid = np.array([[0.0, 1.0], [2.0, 3.0]])
    assert rbd.point_availability(grid).shape == (2, 2)
    assert rbd.mission_availability(grid).shape == (2, 2)
    assert rbd.point_availability([]).shape == (0,)
    assert rbd.mission_availability(0.0) == rbd.point_availability(0.0) == 1.0
    for bad in [-1.0, np.nan, np.inf, [1.0, -0.5]]:
        with pytest.raises(ValueError):
            rbd.point_availability(bad)
        with pytest.raises(ValueError):
            rbd.mission_availability(bad)


def test_what_it_does_not_cover():
    # Hidden failures found by tests that take time, as for the long run.
    inspected = alone(
        unit(
            W([60.0, 1.5]),
            "instant",
            inspection={"interval": 10.0, "duration": E([1.0])},
        )
    )
    with pytest.raises(NotImplementedError, match="hidden failures"):
        inspected.point_availability(5.0)
    # Block replacement of units some of which are dead on arrival.
    dead = alone(
        unit(W([100.0, 2.0], f0=0.1), E([0.5]), preventive=block(50.0))
    )
    with pytest.raises(NotImplementedError, match="dead on arrival"):
        dead.mission_availability(100.0)
    # A probability rather than a lifetime distribution.
    fixed = alone(unit(surv.FixedEventProbability.from_params(0.1), E([1.0])))
    with pytest.raises(NotImplementedError, match="not a distribution"):
        fixed.point_availability(5.0)


def test_identical_components_share_one_curve(monkeypatch):
    # The same life and repair (equal models, not one object), the same
    # state at 0: one curve, giving what a curve each gives.
    def spec(scale=100.0):
        return unit(W([scale, 1.6]), LN([0.5, 0.6]))

    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {"a": spec(), "b": spec(), "c": spec(120.0)},
    )
    built = []
    plain = _curves._unit_curve

    def counted(rbd, node, *args, **kwargs):
        built.append(node)
        return plain(rbd, node, *args, **kwargs)

    monkeypatch.setattr(_curves, "_unit_curve", counted)
    x = np.array([0.0, 30.0, 300.0])
    shared = (
        rbd.point_availability(x),
        rbd.mission_availability(1000.0),
        rbd.expected_failures(1000.0),
    )
    assert built == ["a", "c"] * 3
    # Another state at 0 is another curve.
    built.clear()
    rbd.point_availability(x, state={"b": NodeState(age=50.0)})
    assert built == ["a", "b", "c"]
    monkeypatch.setattr(_curves, "_curve_twin", lambda *a: None)
    apart = (
        rbd.point_availability(x),
        rbd.mission_availability(1000.0),
        rbd.expected_failures(1000.0),
    )
    np.testing.assert_array_equal(shared[0], apart[0])
    assert shared[1:] == apart[1:]


def test_identical_units_replaced_at_an_age_share_one_curve(monkeypatch):
    # The same life, repair, age and time that a replacement takes: one curve,
    # giving what a curve each gives. Another age, or time, is another curve.
    def spec(age=60.0, takes=0.3, **more):
        return dict(
            unit(W([100.0, 2.5]), LN([0.5, 0.6])),
            preventive={
                "policy": "age",
                "interval": age,
                "duration": takes and LN([takes, 0.3]),
            },
            **more,
        )

    upgrade = {"reliability": W([200.0, 2.5]), "at": 90.0, "cost": 0.0}
    specs = {
        "a": spec(),
        "b": spec(),
        "older": spec(70.0),
        "slower": spec(takes=0.4),
        "at once": spec(takes=None),
        "at once too": spec(takes=None),
        "upgraded": spec(upgrade=upgrade),
    }
    nodes = ["s", *specs, "t"]
    rbd = RepairableRBD(list(zip(nodes[:-1], nodes[1:])), specs)
    x = np.array([0.0, 30.0, 62.0, 300.0])
    curves = _curves._availability_curves(rbd, 300.0, (), True)
    assert curves["a"] is curves["b"]
    assert curves["at once"] is curves["at once too"]
    assert len({id(curve) for curve in curves.values()}) == 5
    monkeypatch.setattr(_curves, "_curve_twin", lambda *a: None)
    for node, curve in _curves._availability_curves(
        rbd, 300.0, (), True
    ).items():
        np.testing.assert_array_equal(
            curves[node].down_at(x), curve.down_at(x)
        )
        for ours, own in zip(curves[node].events(x), curve.events(x)):
            np.testing.assert_array_equal(ours, own)


def test_a_curve_components_share_is_asked_once(monkeypatch):
    # Over a window, the integrals ask each node's curve for its values
    # and its counts at their points: a curve two components share is
    # asked once for both, as often as a curve of one component, and
    # the values are those of asking it for each.
    class Counted:
        def __init__(self, curve, calls):
            self.curve, self.calls = curve, calls

        def at(self, x):
            self.calls.append("at")
            return self.curve.at(x)

        def events(self, x):
            self.calls.append("events")
            return self.curve.events(x)

        def __getattr__(self, name):
            return getattr(self.curve, name)

    def spec(scale=100.0):
        return unit(W([scale, 1.6]), LN([0.5, 0.6]))

    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")],
        {"a": spec(), "b": spec(), "c": spec(120.0)},
        downtime_cost_rate=5.0,
    )
    asked: dict = {}
    plain = _curves._unit_curve

    def counted(rbd, node, *args, **kwargs):
        return Counted(
            plain(rbd, node, *args, **kwargs), asked.setdefault(node, [])
        )

    monkeypatch.setattr(_curves, "_unit_curve", counted)
    shared = (rbd.expected_failures(1000.0), rbd.expected_cost(1000.0))
    assert set(asked) == {"a", "c"}
    assert asked["a"] == asked["c"]
    once = len(asked["a"])
    asked.clear()
    monkeypatch.setattr(_curves, "_curve_twin", lambda *a: None)
    apart = (rbd.expected_failures(1000.0), rbd.expected_cost(1000.0))
    assert [len(asked[node]) for node in "abc"] == [once] * 3
    assert shared == apart


def test_components_that_share_a_curve_have_results_of_their_own():
    # The curve's counts serve both components, but each one's arrays
    # in the result are its own: writing into one leaves the other's.
    def spec():
        return unit(W([100.0, 1.6]), LN([0.5, 0.6]))

    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": spec(), "b": spec()},
    )
    events = rbd.expected_events(np.array([100.0, 1000.0]))
    for name in (
        "node_failures",
        "node_corrective",
        "node_preventive",
        "node_inspections",
        "node_downtime",
    ):
        by_node = getattr(events, name)
        np.testing.assert_array_equal(by_node["a"], by_node["b"])
        assert not np.shares_memory(by_node["a"], by_node["b"])


def test_a_curve_is_followed_about_as_far_as_it_takes_to_settle():
    # Its distance from the long-run value falls cycle by cycle: the curve
    # is followed until it has kept within 1e-10 for a quarter of its
    # length, not four times as far (as before) when it has not yet.
    rbd = alone(unit(W([80.0, 1.6]), LN([0.5, 0.6])))
    curve = _curves._unit_curve(rbd, "c", 5000.0)
    off = np.abs(curve.down_at(curve.times) - curve.long_run_down)
    settled = curve.times[np.flatnonzero(off >= 1e-10)[-1]]
    tail = curve.times[len(curve.times) - len(curve.times) // 4 :]
    assert np.all(np.abs(curve.down_at(tail) - curve.long_run_down) < 1e-10)
    assert curve.times[-1] < 2.0 * settled


@pytest.mark.parametrize(
    "repair",
    [
        surv.LogNormal.from_params([2.0, 0.5]),
        surv.ExactEventTime.from_params(8.0),
        "instant",
    ],
    ids=["lognormal", "fixed", "instant"],
)
def test_a_time_however_short(repair):
    # Those dead on arrival alone have failed: down for a repair that takes
    # time, and for one that takes none replaced until one works.
    dead = 0.1
    life = surv.Weibull.from_params([5000.0, 3.0], f0=dead)
    spec = {"reliability": life, "repairability": repair}
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    instant = repair == "instant"
    for t in (1e-300, 1e-200, 1e-160, 1e-100, 1e-20, 1e-13, 1e-11, 1e-10):
        down = rbd.point_unavailability(np.array([t]))[0]
        assert down == pytest.approx(0.0 if instant else dead, rel=1e-12)
        failures = rbd.expected_events(t).node_failures["a"]
        right = dead / (1.0 - dead) if instant else dead
        assert failures == pytest.approx(right, rel=1e-12)


@pytest.mark.parametrize("kind", ["degrading", "standby"])
def test_a_life_of_several_that_may_never_end_a_hundred_lives_on(kind):
    # Two exponential lives in turn, of which three in twenty of the second
    # never end: the unit fails ever less often as those that will not come
    # in, by a chain of four states (the last for good).
    first, second, mended = 0.01, 0.005, 0.05
    lives = [
        surv.Exponential.from_params([first]),
        surv.Exponential.from_params([second], lfp_p=0.85),
    ]
    rates = np.zeros((4, 4))
    rates[0, 1], rates[0, 3] = 0.85 * first, 0.15 * first
    rates[1, 2], rates[2, 0] = second, mended
    rates -= np.diag(rates.sum(axis=1))
    if kind == "degrading":
        life = DegradingNode([(2.0, lives[0]), (1.0, lives[1])])
    else:
        life = StandbyModel(lives, k=1)
    spec = {
        "reliability": life,
        "repairability": surv.Exponential.from_params([mended]),
    }
    rbd = RepairableRBD([("s", "a"), ("a", "t")], {"a": spec})
    t = 300.0 * np.array([1.0, 20.0, 60.0, 100.0])
    right = [expm(rates * x)[0, 2] for x in t]
    np.testing.assert_allclose(rbd.point_unavailability(t), right, rtol=1e-5)
