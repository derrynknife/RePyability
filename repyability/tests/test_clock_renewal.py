"""The values over time of a unit whose life is on the diagram's clock (under
a covariate schedule or path, or on a duty plan that changes, with repairs
that take time), which a renewal equation in the time each unit is put into
service gives (``rbd/_clock_renewal.py``).

They are checked against exact Markov chains written here (a gamma life of a
whole shape is that many exponential stages, whose rate the load or the duty
changes), against closed forms and the values of other routes where the two
overlap, and against the simulation."""

import json

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

from repyability import NodeState, RepairableRBD
from repyability.rbd import _clock_renewal
from repyability.schedule import DutySchedule

E = surv.Exponential.from_params
W = surv.Weibull.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params
EDGES = [("s", "a"), ("a", "t")]
STEPS = surv.StepSchedule.from_changepoints
#: Loads (log of how much faster a unit then fails), and from when.
STARTS, LOADS = [0.0, 30.0, 90.0, 200.0, 210.0], [0.0, 1.2, -1.0, 0.7, 0.0]
#: Times from next to 0 to ten lives, the changes among them.
TIMES = np.array(
    [1e-3, 0.1, 1.0, 7.0, 20.0, 30.0, 33.0, 50.5, 77.0, 90.0, 120.0]
    + [180.0, 201.0, 209.0, 260.0, 333.0, 400.0, 700.0, 999.0]
)


def regression(cls, *params):
    """The regression ``cls`` of the parameters ``params``: the baseline's,
    then the covariate's coefficient."""
    rng = np.random.default_rng(7)
    load = np.repeat([0.0, 1.0], 30)
    x = 100.0 * rng.weibull(2.0, load.size) * np.exp(-0.3 * load)
    return cls.fit(x, Z=load[:, None]).with_params(list(params))


def steps(starts=STARTS, loads=LOADS, period=None):
    values = np.asarray(loads, dtype=float)[:, None]
    if period is None:
        return STEPS(starts, values)
    return surv.StepSchedule.cyclic(starts, values, period)


def lone(life, mended, **more):
    spec = {"reliability": life, "repairability": mended, **more}
    return RepairableRBD(EDGES, {"a": spec})


def failures(rbd, times):
    """The failures expected of a lone unit by each of ``times``."""
    parts = rbd.expected_events_by_window(times)
    return np.cumsum(parts.node_failures["a"])


def chain(k, rate, m, mended, starts, pace, times):
    """The chance of being in repair at each of ``times``, and the failures
    expected by then, of a unit that fails after ``k`` stages, each ending at
    ``rate`` times the ``pace`` in force (from ``starts`` on), and is repaired
    in ``m`` stages of rate ``mended``: its Markov chain, with a last state
    that counts the failures."""
    n = k + m
    p, t, out = np.eye(n + 1)[0], 0.0, {}
    for at in np.union1d(starts, times):
        if at > t:
            now = rate * pace[np.searchsorted(starts, t, side="right") - 1]
            rates = np.append(np.full(k, now), np.full(m, mended))
            q = np.zeros((n + 1, n + 1))
            q[np.arange(n), np.arange(n)] = -rates
            q[np.arange(n), (np.arange(n) + 1) % n] += rates
            q[k - 1, n] = now
            p, t = p @ expm(q * (at - t)), at
        out[at] = p[k:n].sum(), p[n]
    return np.array([out[at] for at in times]).T


def agrees(rbd, times, down, failed, rtol=1e-4, atol=1e-12):
    """That a lone unit's values are those given."""
    got = rbd.point_unavailability(times)
    np.testing.assert_allclose(got, down, rtol, atol)
    np.testing.assert_allclose(failures(rbd, times), failed, rtol, atol)


# -- against exact chains ----------------------------------------------------


@pytest.mark.parametrize("m, mean", [(1, 8.0), (3, 0.5), (2, 150.0)])
@pytest.mark.parametrize("k", [1, 2, 5, 30])
def test_a_life_in_stages_under_a_load_that_steps(k, m, mean):
    """Under accelerated failure time the load is how fast the unit goes
    through the stages of its life."""
    model = regression(surv.GammaAFT, k, k / 100.0, 1.0)
    rbd = lone(model, G([m, m / mean]), covariates=steps())
    want = chain(k, k / 100.0, m, m / mean, STARTS, np.exp(LOADS), TIMES)
    agrees(rbd, TIMES, *want)


@pytest.mark.parametrize("m, mean", [(1, 8.0), (3, 0.5)])
@pytest.mark.parametrize("k", [1, 2, 5])
def test_a_life_in_stages_on_a_duty_plan_whose_repairs_take_time(k, m, mean):
    """On a duty plan the share is how fast it does: here idle from 90 to
    200, while its repairs go on."""
    shares = (1.0, 0.2, 0.0, 0.7, 0.4)
    plan = DutySchedule("hours", tuple(STARTS), shares)
    rbd = lone(G([k, k / 60.0]), G([m, m / mean]), duty=plan)
    want = chain(k, k / 60.0, m, m / mean, STARTS, shares, TIMES)
    agrees(rbd, TIMES, *want)


def test_a_constant_hazard_under_loads_that_repeat():
    """Proportional hazards on an exponential baseline: two states, over 40
    periods of a load."""
    model = regression(surv.ExponentialPH, 0.01, 1.0)
    starts, loads = np.array([0.0, 8.0, 20.0]), [0.0, 1.5, 0.4]
    rbd = lone(model, E([0.2]), covariates=steps(starts, loads, 24.0))
    times = np.concatenate([TIMES[:7], [100.0, 440.0, 460.0, 950.0]])
    all_starts = np.add.outer(24.0 * np.arange(40), starts).ravel()
    pace = np.tile(np.exp(loads), 40)
    agrees(rbd, times, *chain(1, 0.01, 1, 0.2, all_starts, pace, times))


def test_a_load_that_rises_evenly():
    """Along a path with a kink, against the two states' equation solved by
    scipy."""
    path = surv.CovariatePath.from_points(
        [0.0, 60.0, 300.0], [[0.0], [2], [1]]
    )
    model = regression(surv.ExponentialPH, 0.01, 1.0)

    def rate(t):
        return 0.01 * np.exp(np.interp(t, [0.0, 60.0, 300.0], [0.0, 2.0, 1.0]))

    def flow(t, y):
        return rate(t) * (1.0 - y[0]) - 0.2 * y[0], rate(t) * (1.0 - y[0])

    times = np.array([1.0, 20.0, 60.0, 61.0, 100.0, 290.0, 400.0])
    want = solve_ivp(
        flow, (0.0, 400.0), [0.0, 0.0], "DOP853", times, rtol=1e-11, atol=1e-13
    )
    rbd = lone(model, E([0.2]), covariates=path)
    agrees(rbd, times, *want.y, rtol=1e-5)
    # Repaired in no time, its failures come at its rate.
    at_once = lone(model, "instant", covariates=path)
    due = [
        quad(rate, 0.0, t, points=[60.0], epsabs=0.0, epsrel=1e-10)[0]
        for t in times
    ]
    np.testing.assert_allclose(failures(at_once, times), due, 1e-7)


def test_how_often_it_fails_and_how_fast_its_availability_moves():
    model = regression(surv.GammaAFT, 2, 2 / 100.0, 1.0)
    rbd = lone(model, E([0.1]), covariates=steps())
    times = np.array([1.0, 29.0, 31.0, 95.0, 150.0, 205.0, 300.0])
    h = 1e-3
    by = np.concatenate([times - h, times + h])
    down, failed = chain(
        2, 0.02, 1, 0.1, STARTS, np.exp(LOADS), np.sort(by)
    ).reshape(2, -1, 2)
    rate = np.diff(failed)[:, 0] / (2 * h)
    got = rbd.failure_frequency(times)
    np.testing.assert_allclose(got, rate, 1e-4)
    # (As against what fails and what comes back, whose difference it is.)
    moves = -np.diff(down)[:, 0] / (2 * h)
    size = rate + 0.1 * down.mean(axis=1)
    assert np.all(
        np.abs(rbd.availability_rate(times).rate - moves) < 1e-4 * size
    )


# -- against the package's other routes --------------------------------------


@pytest.mark.parametrize(
    "repair",
    [LN([1.0, 0.8]), FIXED([5.0]), W([3.0, 0.7]), "instant"],
    ids=["lognormal", "fixed", "Weibull", "instant"],
)
@pytest.mark.parametrize("power", [0.5, 1.0, 2.5])
def test_a_load_that_stays_the_same(power, repair):
    """A schedule that changes nothing is the unit at its load, the changes
    that are none cutting the clock all the same."""
    model = regression(surv.WeibullPH, 100.0, power, 1.0)
    schedule = steps([0.0, 30.0, 90.0, 95.0], [0.5] * 4)
    # (The hazard times exp(0.5) is a scale less by a power of it.)
    plain = lone(W([100.0 * np.exp(-0.5 / power), power]), repair)
    rbd = lone(model, repair, covariates=schedule)
    times = TIMES[1:-1]
    agrees(
        rbd,
        times,
        plain.point_unavailability(times),
        failures(plain, times),
        rtol=3e-4,
    )


def test_an_added_hazard_as_demands_on_a_plan():
    """Additive hazards add a rate to a life's, as demands on a plan do."""
    model = regression(surv.WeibullAH, 100.0, 2.0, 0.01)
    loads = np.array([0.5, 2.0, 0.0, 3.0, 1.0])
    rbd = lone(model, LN([1.0, 0.8]), covariates=steps(loads=loads))
    demand = {"probability": 0.1, "plan": {"times": STARTS}}
    demand["plan"]["rates"] = (0.1 * loads).tolist()
    other = lone(W([100.0, 2.0]), LN([1.0, 0.8]), demand=demand)
    times = TIMES[2:15]
    agrees(
        rbd,
        times,
        other.point_unavailability(times),
        failures(other, times),
        rtol=3e-4,
    )


def test_periods_that_repeat_as_if_they_did_not(monkeypatch):
    """What is kept of one period serves the others, and changes nothing."""
    model = regression(surv.WeibullPH, 100.0, 2.0, 1.0)
    schedule = steps([0.0, 6.0, 18.0], [0.0, 1.0, 0.3], 24.0)

    def values():
        rbd = lone(model, FIXED([5.0]), covariates=schedule)
        events = rbd.expected_events(500.0).node_failures["a"]
        return np.append(rbd.point_unavailability(TIMES[:16]), events)

    kept = values()
    monkeypatch.setattr(_clock_renewal, "_KEPT", 0.0)
    np.testing.assert_allclose(kept, values(), 1e-9, 1e-20)


# -- against the simulation --------------------------------------------------


def pumps():
    """Two pumps in parallel, one ageing faster in the last 40 hours of every
    100 and one from hour 150 on, and a drive that runs harder in the second
    month; priced."""
    hot = {
        "reliability": regression(surv.WeibullPH, 100.0, 2.0, np.log(3.0)),
        "repairability": LN([2.0, 0.7]),
        "covariates": steps([0.0, 60.0], [0.0, 1.0], 100.0),
        "repair_cost": 5.0,
    }
    loaded = {
        "reliability": regression(surv.WeibullAFT, 150.0, 1.5, 0.8),
        "repairability": FIXED([12.0]),
        "covariates": steps([0.0, 150.0], [0.0, 1.0]),
        "repair_cost": surv.LogNormal.from_params([2.0, 0.5]),
    }
    drive = {
        "reliability": W([400.0, 2.0]),
        "repairability": W([10.0, 1.5]),
        "duty": DutySchedule("hours", (0.0, 300.0, 500.0), (0.5, 1.0, 0.2)),
        "repair_cost": 20.0,
    }
    edges = [("s", "a"), ("s", "b"), ("a", "c"), ("b", "c"), ("c", "t")]
    return RepairableRBD(
        edges,
        {"a": hot, "b": loaded, "c": drive},
        downtime_cost_rate=2.0,
    )


def test_a_system_against_its_simulation():
    rbd = pumps()
    n = 1000
    run = rbd.availability(600.0, mc_samples=n, seed=1, control_variate=False)
    cost = rbd.cost(600.0, mc_samples=n, seed=1, control_variate=False)
    worked_out = rbd.mission_availability(600.0)
    interval = run.mean_availability_interval(0.999)
    assert interval.lower < worked_out < interval.upper
    interval = cost.mean_interval(0.999)
    assert interval.lower < rbd.expected_cost(600.0).mean < interval.upper
    # What a run gives by default is what is worked out.
    default = rbd.availability(600.0, mc_samples=50, seed=1)
    assert default.mean_availability == pytest.approx(worked_out, rel=1e-9)


def test_the_window_is_the_values_over_it():
    rbd = pumps()
    edges = np.linspace(0.0, 600.0, 7)
    knots = np.unique(np.concatenate([np.linspace(0, 600, 601), [150.0]]))
    x, w = np.polynomial.legendre.leggauss(6)
    width = np.diff(knots)[:, None]
    at = (knots[:-1, None] + 0.5 * width * (x + 1.0)).ravel()
    down = rbd.point_unavailability(at).reshape(-1, 6)
    hours = np.sum(0.5 * width * w * down)
    window = rbd.mission_unavailability(600.0) * 600.0
    assert window == pytest.approx(hours, rel=1e-5)
    parts = rbd.expected_events_by_window(edges[1:])
    whole = rbd.expected_events(600.0)
    for node in "abc":
        assert np.sum(parts.node_failures[node]) == pytest.approx(
            whole.node_failures[node], rel=1e-9
        )


def test_at_0_and_just_after_it():
    """Asked about at 0 alone, or up to a billionth of a life: of a life of
    rate 0.01 at a load of 1, and of a half of the time on duty."""
    loaded = lone(
        regression(surv.ExponentialPH, 0.01, 1.0),
        E([0.125]),
        covariates=steps([0.0, 30.0], [1.0, 0.0]),
    )
    plan = DutySchedule("hours", (0.0, 40.0), (0.5, 1.0))
    on_duty = lone(E([0.01]), E([0.125]), duty=plan)
    soon = 1e-7
    for rbd, rate in ((loaded, 0.01 * np.e), (on_duty, 0.005)):
        assert rbd.point_unavailability(0.0) == 0.0
        assert rbd.point_availability(0.0) == 1.0
        assert rbd.expected_failures(0.0) == 0.0
        assert rbd.failure_frequency(0.0) == pytest.approx(rate, rel=1e-6)
        first = pytest.approx(rate * soon, rel=1e-6)
        assert rbd.expected_failures(soon) == first
        assert rbd.point_unavailability(soon) == first


# -- in any unit of time, saved, and as part of a system ---------------------


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_in_any_unit_of_time(unit):
    def values(scale):
        model = regression(surv.WeibullPH, 100.0 * scale, 2.0, 1.0)
        aft = regression(surv.LogNormalAFT, np.log(90.0 * scale), 0.6, 1.0)
        starts = scale * np.array(STARTS)
        plan = DutySchedule("hours", tuple(starts), (1.0, 0.3, 0.0, 1.0, 0.5))
        repair = LN([1.0 + np.log(scale), 0.8])
        out = []
        for spec in (
            {"reliability": model, "covariates": steps(starts)},
            {"reliability": aft, "covariates": steps(starts)},
            {"reliability": W([90.0 * scale, 1.5]), "duty": plan},
        ):
            rbd = RepairableRBD(
                EDGES, {"a": {**spec, "repairability": repair}}
            )
            out.append(rbd.point_unavailability(scale * TIMES[:16]))
            out.append(rbd.expected_events(333.0 * scale).node_failures["a"])
        return np.hstack(out)

    np.testing.assert_allclose(values(unit), values(1.0), 1e-7, 1e-18)


def test_as_a_sub_system_and_saved():
    rbd = pumps()
    want = rbd.point_unavailability(TIMES)
    again = RepairableRBD.from_dict(json.loads(json.dumps(rbd.to_dict())))
    np.testing.assert_allclose(again.point_unavailability(TIMES), want, 1e-12)
    outer = RepairableRBD([("s", "skid"), ("skid", "t")], {"skid": rbd})
    np.testing.assert_allclose(outer.point_unavailability(TIMES), want, 1e-9)


# -- what is refused ---------------------------------------------------------

LOADED = {"covariates": steps([0.0, 30.0], [0.0, 1.0])}
DUTY = {"duty": DutySchedule("hours", (0.0, 40.0), (1.0, 0.5))}


@pytest.mark.parametrize(
    "more, because",
    [
        ({"preventive": {"interval": 50.0}}, "it has a preventive task"),
        ({"inspection": {"interval": 50.0}}, "tests"),
        ({"repair": {"model": "kijima1", "q": 0.5}}, "repaired imperfectly"),
    ],
    ids=["replacement", "tests", "imperfect repair"],
)
@pytest.mark.parametrize("on", [LOADED, DUTY], ids=["load", "duty"])
def test_what_else_it_has_is_left_to_the_simulation(on, more, because):
    life = W([100.0, 2.0])
    if on is LOADED:
        life = regression(surv.WeibullPH, 100.0, 2.0, 1.0)
    rbd = lone(life, E([0.2]), **on, **more)
    with pytest.raises(NotImplementedError, match=because) as refused:
        rbd.point_availability(np.array([10.0]))
    assert "simulate anything else: availability()" in str(refused.value)
    route = rbd.analysis_routes()["point_availability"]
    assert (route.route, route.reason) == ("refused", str(refused.value))
    run = rbd.availability(50.0, mc_samples=20, seed=1)
    assert 0.0 < run.mean_availability < 1.0


def test_the_long_run_and_a_used_unit_are_refused():
    rbd = lone(regression(surv.WeibullPH, 100.0, 2.0, 1.0), E([0.2]), **LOADED)
    for ask in (
        rbd.mean_availability,
        rbd.system_failure_frequency,
        rbd.mean_time_to_first_failure,
    ):
        with pytest.raises(NotImplementedError, match="simulate"):
            ask()
    with pytest.raises(NotImplementedError, match="not new at 0"):
        rbd.point_availability([10.0], state={"a": NodeState(age=20.0)})


def test_lives_that_are_not_followed_say_why():
    """On a changing plan, a life that cannot end before an age turns at
    times that differ with when each unit goes in; and a window of too many
    changes takes too long."""
    offset = surv.Weibull.from_params([100.0, 2.0], gamma=20.0)
    rbd = lone(offset, E([0.2]), **DUTY)
    with pytest.raises(NotImplementedError, match="cannot before one"):
        rbd.point_availability([10.0])
    # (With repairs in no time it is its operating time's process.)
    done = lone(offset, "instant", **DUTY).expected_events(300.0)
    assert done.node_failures["a"] > 0.0
    model = regression(surv.WeibullPH, 100.0, 2.0, 1.0)
    often = steps([0.0, 0.004], [0.0, 1.0], 0.01)
    busy = lone(model, E([0.2]), covariates=often)
    with pytest.raises(NotImplementedError, match="too many steps"):
        busy.point_availability([5000.0])
    assert 0.0 < busy.point_availability([0.05])[0] < 1.0
