"""The long-run values of a warm standby pair with general lives and
repairs and one repair at a time, from the Markov renewal process on its
operating unit's used life (``repyability.rbd._standby_warm``)."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd import _standby_chain, _standby_cycle, _standby_warm

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params


def pair(life, repair, crews=1, **standby):
    return RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": life,
                "repairability": repair,
                "standby": {"units": 2, "k": 1, **standby},
            }
        },
        repair_crews=crews,
    )


@pytest.mark.parametrize("dormancy", [0.1, 0.5, 1.0])
@pytest.mark.parametrize(
    "lam, mu", [(1e-3, 0.05), (1e-3, 1 / 300), (0.1, 0.1)]
)
def test_exponential_units_are_the_chain(lam, mu, dormancy):
    chain = _standby_chain.long_run(2, 1, lam, mu, dormancy=dormancy, crews=1)
    found = _standby_warm.long_run(E([lam]), E([mu]), dormancy)
    for field in chain._fields:
        assert getattr(found, field) == pytest.approx(
            getattr(chain, field), rel=1e-9
        ), field


def by_hand(lam, repair, dormancy):
    """Exponential lives at rate ``lam`` are memoryless, so the pair
    starts afresh each time a repair starts, whatever the operating unit
    has used. The repair ``R`` ends with the operating unit still up
    with probability ``L = E[exp(-lam R)]``; if not, the pair fails and
    is down until ``R``, ``int (1 - G(s)) (1 - exp(-lam s)) ds`` on
    average. If so, the next repair starts when either unit fails, after
    ``1 / (lam (1 + d))`` more. One unit fails each time."""
    from scipy import integrate

    def survives(s):
        return float(repair.sf(np.array([s]))[0])

    edges = np.ravel(
        repair.qf(np.array([1e-6, 0.01, 0.5, 0.99, 1 - 1e-6, 1 - 1e-12]))
    )

    def integral(f):
        return sum(
            integrate.quad(f, lo, hi, epsabs=0.0, epsrel=1e-12, limit=200)[0]
            for lo, hi in zip([0.0, *edges], [*edges, math.inf])
        )

    mean = integral(survives)
    down = integral(lambda s: survives(s) * -math.expm1(-lam * s))
    # 1 - L = int lam exp(-lam s) (1 - G(s)) ds.
    fails = integral(lambda s: lam * math.exp(-lam * s) * survives(s))
    time = mean + (1.0 - fails) / (lam * (1.0 + dormancy))
    return down / time, fails / time, 1.0 / time


@pytest.mark.parametrize("dormancy", [0.2, 1.0])
@pytest.mark.parametrize("repair", [W([300.0, 1.5]), LN([5.0, 0.6])])
def test_exponential_lives_by_hand(repair, dormancy):
    lam = 1e-3
    unavailability, fails, units = by_hand(lam, repair, dormancy)
    found = _standby_warm.long_run(E([lam]), repair, dormancy)
    assert found.unavailability == pytest.approx(unavailability, rel=1e-8)
    assert found.failure_frequency == pytest.approx(fails, rel=1e-8)
    assert found.unit_failure_frequency == pytest.approx(units, rel=1e-8)
    assert found.availability == pytest.approx(1 - unavailability, rel=1e-9)


# Repairs of about six minutes, a few of them far longer than the rest.
SHORT = {
    "log-normal": LN([math.log(0.1) - 0.5, 1.0]),
    "log-normal, wide": LN([math.log(0.1) - 0.8, 1.27]),
    "weibull": W([0.05, 0.5]),
    "one in twenty is long": surv.MixtureModel.from_params(
        surv.Gamma, [[1.0, 10.0], [2.0, 0.5]], [0.95, 0.05]
    ),
}


@pytest.mark.parametrize("dormancy", [0.2, 1.0])
@pytest.mark.parametrize("repair", SHORT.values(), ids=SHORT)
def test_short_repairs_of_which_a_few_are_long(repair, dormancy):
    # The integral over the repair was cut at its 0.9 quantile and then not
    # again, away from the life's start: up to a quarter was lost.
    lam = 1e-3
    unavailability, fails, units = by_hand(lam, repair, dormancy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = _standby_warm.long_run(E([lam]), repair, dormancy)
    assert found.unavailability == pytest.approx(unavailability, rel=1e-6)
    assert found.failure_frequency == pytest.approx(fails, rel=1e-6)
    assert found.unit_failure_frequency == pytest.approx(units, rel=1e-6)


def test_a_small_unavailability_keeps_its_digits():
    # Repairs of half an hour beside lives of 10,000 h: the pair is down
    # about a billionth of the time, and the grid's step is longer than
    # any repair.
    lam, repair = 1e-4, W([0.5, 1.5])
    unavailability, fails, _ = by_hand(lam, repair, 0.5)
    assert unavailability < 1e-8
    found = _standby_warm.long_run(E([lam]), repair, 0.5)
    assert found.unavailability == pytest.approx(unavailability, rel=1e-6)
    assert found.failure_frequency == pytest.approx(fails, rel=1e-6)


def test_a_spare_that_hardly_ages_is_the_cold_pair():
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    cold = _standby_cycle.long_run(life, repair)
    found = _standby_warm.long_run(life, repair, 1e-9)
    for field in cold._fields:
        assert getattr(found, field) == pytest.approx(
            getattr(cold, field), rel=1e-6
        ), field


def test_a_spare_that_ages_more_fails_more():
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    cold = _standby_cycle.long_run(life, repair)
    warm = [_standby_warm.long_run(life, repair, d) for d in (0.1, 0.5, 1.0)]
    down = [cold.unavailability] + [v.unavailability for v in warm]
    units = [cold.unit_failure_frequency] + [
        v.unit_failure_frequency for v in warm
    ]
    assert down == sorted(down) and units == sorted(units)


def test_a_hot_pair_with_short_repairs_is_two_units():
    # A hot spare ages as the operating unit does, so with repairs a
    # hundred-thousandth of the lives (hardly ever one waiting for the
    # other's) each unit is a life and a repair in turn.
    life, repair = W([1000.0, 2.5]), W([0.01, 1.5])
    up = 1000.0 * math.gamma(1 + 1 / 2.5)
    down = 0.01 * math.gamma(1 + 1 / 1.5)
    found = _standby_warm.long_run(life, repair, 1.0)
    assert found.unit_failure_frequency == pytest.approx(
        2.0 / (up + down), rel=1e-7
    )


def test_the_unit_of_time_does_not_matter():
    hours = _standby_warm.long_run(W([1000.0, 2.5]), W([300.0, 1.5]), 0.5)
    scale = 1e-6
    other = _standby_warm.long_run(
        W([1000.0 * scale, 2.5]), W([300.0 * scale, 1.5]), 0.5
    )
    assert other.unavailability == pytest.approx(
        hours.unavailability, rel=1e-9
    )
    assert other.failure_frequency * scale == pytest.approx(
        hours.failure_frequency, rel=1e-9
    )
    assert other.unit_failure_frequency * scale == pytest.approx(
        hours.unit_failure_frequency, rel=1e-9
    )


@pytest.mark.parametrize(
    "life, repair, dormancy, seed",
    [
        (W([1000.0, 2.5]), W([300.0, 1.5]), 0.5, 13),
        (W([1000.0, 1.5]), LN([5.0, 0.6]), 0.2, 17),
        (W([1000.0, 2.5]), W([300.0, 1.5]), 1.0, 19),
    ],
)
def test_wear_out_pairs_against_the_simulation(life, repair, dormancy, seed):
    # 400 runs of 1,000,000 h: the availability within four standard
    # errors, and the system's and the units' failures within 2%.
    rbd = pair(life, repair, dormancy_factor=dormancy)
    values = _standby_warm.long_run(life, repair, dormancy)
    exact = rbd.mean_availability()
    assert exact == values.availability
    runs, horizon = 400, 1e6
    run = rbd.availability(
        horizon,
        mc_samples=runs,
        seed=seed,
        control_variate=False,
        conditional=False,
    )
    up = np.asarray(run.uptimes) / horizon
    assert abs(up.mean() - exact) < 4 * up.std(ddof=1) / math.sqrt(runs)
    rate = run.system_failures / (runs * horizon)
    assert rate == pytest.approx(values.failure_frequency, rel=0.02)
    route = rbd.analysis_routes()["mean_availability"]
    assert route.route == "numerical" and "warm standby pair" in route.reason


def test_the_pair_costs_its_repairs_and_its_down_time():
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    rbd = RepairableRBD(
        [("s", "p"), ("p", "t")],
        {
            "p": {
                "reliability": life,
                "repairability": repair,
                "standby": {"units": 2, "k": 1, "dormancy_factor": 0.5},
                "repair_cost": 3.0,
            }
        },
        repair_crews=1,
        downtime_cost_rate=5.0,
    )
    values = _standby_warm.long_run(life, repair, 0.5)
    assert rbd.system_failure_frequency() == pytest.approx(
        values.failure_frequency, rel=1e-12
    )
    assert rbd.mean_unavailability() == pytest.approx(
        values.unavailability, rel=1e-12
    )
    assert rbd.expected_cost_rate() == pytest.approx(
        3.0 * values.unit_failure_frequency + 5.0 * values.unavailability,
        rel=1e-12,
    )


def test_a_grid_that_does_not_settle_warns(monkeypatch):
    monkeypatch.setattr(_standby_warm, "MAX_STEPS", 2**9)
    with pytest.warns(UserWarning, match="did not settle"):
        rough = _standby_warm._worked_out(W([1000.0, 2.5]), E([0.01]), 0.5)
    monkeypatch.undo()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fine = _standby_warm._worked_out(W([1000.0, 2.5]), E([0.01]), 0.5)
    assert rough.unavailability == pytest.approx(fine.unavailability, rel=1e-4)


# (Some dead on arrival: others are followed in stages, see
# test_standby_stages.py.)
@pytest.mark.parametrize(
    "words, rbd",
    [
        (
            "2 needed",
            pair(
                W([1000.0, 2.5], f0=0.1),
                E([0.01]),
                units=3,
                k=2,
                dormancy_factor=0.5,
            ),
        ),
        (
            "3 units",
            pair(
                W([1000.0, 2.5], f0=0.1),
                E([0.01]),
                units=3,
                dormancy_factor=0.5,
            ),
        ),
    ],
)
def test_what_is_not_taken_is_refused(words, rbd):
    with pytest.raises(NotImplementedError, match=words) as error:
        rbd.mean_availability()
    route = rbd.analysis_routes()["mean_availability"]
    assert route.route == "refused" and route.reason == str(error.value)
    assert "simulate it with availability()" in route.reason


def test_over_time_such_a_pair_with_some_dead_on_arrival_is_refused():
    rbd = pair(
        W([1000.0, 2.5], f0=0.1),
        W([300.0, 1.5]),
        dormancy_factor=0.5,
        switching_probability=0.9,
    )
    with pytest.raises(NotImplementedError, match="warm spare") as error:
        rbd.point_availability([10.0])
    route = rbd.analysis_routes()["point_availability"]
    assert route.route == "refused" and route.reason == str(error.value)


# A switch that can fail: after a failed switch the spare goes on
# ageing, so the pair has a second family of states (a unit starting to
# operate with the other waiting, having used some of its life).


@pytest.mark.parametrize(
    "dormancy, switching", [(0.1, 0.9), (0.5, 0.5), (1.0, 0.0)]
)
@pytest.mark.parametrize(
    "lam, mu", [(1e-3, 0.05), (1e-3, 1 / 300), (0.1, 0.1)]
)
def test_exponential_units_with_a_failing_switch_are_the_chain(
    lam, mu, dormancy, switching
):
    # To RTOL: the halving ends when two extrapolated limits agree to
    # it, and exponential units are smooth, so the last limit is at
    # least that near.
    chain = _standby_chain.long_run(
        2, 1, lam, mu, dormancy=dormancy, switching=switching, crews=1
    )
    found = _standby_warm.long_run(E([lam]), E([mu]), dormancy, switching)
    for field in chain._fields:
        assert getattr(found, field) == pytest.approx(
            getattr(chain, field), rel=_standby_warm.RTOL
        ), field


def by_hand_switched(lam, repair, dormancy, switching):
    """``by_hand`` with a switch that works with probability ``p``.
    With both units up, the next failure comes after ``1 / (lam (1 +
    d))``, and is the operating unit's with a switch that fails with
    probability ``(1 - p) / (1 + d)``: the pair is then down for a
    repair ``R'``, in which the spare fails with probability ``1 -
    E[exp(-d lam R')]`` (the repaired unit then operates as the spare's
    repair starts), and both are up again otherwise."""
    from scipy import integrate

    def survives(s):
        return float(repair.sf(np.array([s]))[0])

    edges = np.ravel(
        repair.qf(np.array([1e-6, 0.01, 0.5, 0.99, 1 - 1e-6, 1 - 1e-12]))
    )

    def integral(f):
        return sum(
            integrate.quad(f, lo, hi, epsabs=0.0, epsrel=1e-12, limit=200)[0]
            for lo, hi in zip([0.0, *edges], [*edges, math.inf])
        )

    mean = integral(survives)
    down = integral(lambda s: survives(s) * -math.expm1(-lam * s))
    fails = integral(lambda s: lam * math.exp(-lam * s) * survives(s))
    rate = dormancy * lam
    spare_fails = integral(lambda s: rate * math.exp(-rate * s) * survives(s))
    unswitched = (1.0 - switching) / (1.0 + dormancy)
    both_up = (1.0 - fails) / (1.0 - (1.0 - spare_fails) * unswitched)
    failed_switches = both_up * unswitched
    time = mean + both_up / (lam * (1.0 + dormancy)) + failed_switches * mean
    return (
        (down + failed_switches * mean) / time,
        (fails + failed_switches) / time,
        (1.0 + failed_switches) / time,
    )


def test_by_hand_with_a_sure_switch_is_by_hand():
    assert by_hand_switched(1e-3, W([300.0, 1.5]), 0.2, 1.0) == pytest.approx(
        by_hand(1e-3, W([300.0, 1.5]), 0.2), rel=1e-12
    )


@pytest.mark.parametrize("dormancy", [0.2, 1.0])
@pytest.mark.parametrize("repair", [W([300.0, 1.5]), LN([5.0, 0.6])])
def test_exponential_lives_by_hand_with_a_failing_switch(repair, dormancy):
    # To ten times RTOL, as with a sure switch: these repairs' densities
    # are not smooth at 0, so the order the limits are extrapolated at
    # is less sure than for exponential units.
    lam, switching = 1e-3, 0.7
    unavailability, fails, units = by_hand_switched(
        lam, repair, dormancy, switching
    )
    found = _standby_warm.long_run(E([lam]), repair, dormancy, switching)
    assert found.unavailability == pytest.approx(unavailability, rel=1e-8)
    assert found.failure_frequency == pytest.approx(fails, rel=1e-8)
    assert found.unit_failure_frequency == pytest.approx(units, rel=1e-8)


def test_a_switch_that_all_but_surely_works_is_the_sure_one():
    # The two families' equations against the one family's: each to
    # RTOL of the pair's values, which a chance of 1e-12 of a failed
    # switch does not move, so to ten times RTOL of each other.
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    sure = _standby_warm.long_run(life, repair, 0.5)
    found = _standby_warm.long_run(life, repair, 0.5, 1.0 - 1e-12)
    assert found != sure
    for field in sure._fields:
        assert getattr(found, field) == pytest.approx(
            getattr(sure, field), rel=1e-8
        ), field


def test_a_sure_switch_is_as_it_was():
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    assert _standby_warm._worked_out(
        life, repair, 0.5, 1.0
    ) == _standby_warm._worked_out(life, repair, 0.5)


def test_a_spare_that_hardly_ages_is_the_cold_pair_with_a_failing_switch():
    # A spare ageing at 1e-9 of the rate fails in standby about that
    # often in a life: far inside 1e-6, as for a sure switch.
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    cold = _standby_cycle.long_run(life, repair, 0.8)
    found = _standby_warm.long_run(life, repair, 1e-9, 0.8)
    for field in cold._fields:
        assert getattr(found, field) == pytest.approx(
            getattr(cold, field), rel=1e-6
        ), field


def test_a_switch_that_fails_more_is_down_more():
    life, repair = W([1000.0, 2.5]), W([300.0, 1.5])
    down = [
        _standby_warm.long_run(life, repair, 0.5, p).unavailability
        for p in (1.0, 0.9, 0.5, 0.0)
    ]
    assert down == sorted(down) and len(set(down)) == 4


def test_the_unit_of_time_does_not_matter_with_a_failing_switch():
    hours = _standby_warm.long_run(W([1000.0, 2.5]), W([300.0, 1.5]), 0.5, 0.8)
    scale = 1e-6
    other = _standby_warm.long_run(
        W([1000.0 * scale, 2.5]), W([300.0 * scale, 1.5]), 0.5, 0.8
    )
    assert other.unavailability == pytest.approx(
        hours.unavailability, rel=1e-9
    )
    assert other.failure_frequency * scale == pytest.approx(
        hours.failure_frequency, rel=1e-9
    )
    assert other.unit_failure_frequency * scale == pytest.approx(
        hours.unit_failure_frequency, rel=1e-9
    )


def simulated(rbd, seed, batches=8, runs=50, horizon=1e6):
    """Seeded batches of runs: each run's fraction of the time up, and
    each batch's system failures per unit time."""
    up, rates = [], []
    for batch in range(batches):
        run = rbd.availability(
            horizon,
            mc_samples=runs,
            seed=seed + batch,
            control_variate=False,
            conditional=False,
        )
        up.extend(np.asarray(run.uptimes) / horizon)
        rates.append(run.system_failures / (runs * horizon))
    return np.array(up), np.array(rates)


def within(estimates, exact, errors=4.0):
    """Whether the mean of independent ``estimates`` is within
    ``errors`` of its standard errors of ``exact``."""
    error = estimates.std(ddof=1) / math.sqrt(len(estimates))
    return abs(estimates.mean() - exact) < errors * error


@pytest.mark.parametrize(
    "life, repair, dormancy, switching, seed",
    [
        (W([1000.0, 2.5]), W([300.0, 1.5]), 0.5, 0.8, 101),
        (W([1000.0, 1.5]), LN([5.0, 0.6]), 0.2, 0.5, 211),
    ],
)
def test_a_failing_switch_against_the_simulation(
    life, repair, dormancy, switching, seed
):
    # 8 batches of 50 runs of 1,000,000 h (seeds from ``seed``): the
    # availability within four standard errors of the 400 runs', and
    # the system's failures within four of the 8 batches'.
    rbd = pair(
        life,
        repair,
        dormancy_factor=dormancy,
        switching_probability=switching,
    )
    values = _standby_warm.long_run(life, repair, dormancy, switching)
    assert rbd.mean_availability() == values.availability
    up, rates = simulated(rbd, seed)
    assert within(up, values.availability)
    assert within(rates, values.failure_frequency)
    route = rbd.analysis_routes()["mean_availability"]
    assert route.route == "numerical" and "warm standby pair" in route.reason


def test_a_halved_grid_is_as_its_quadrature():
    # Read where the last grid was read closely, and worked out elsewhere: a
    # function that bends, one that does not, and one that jumps.
    class Quadrature:
        asked = 0

        def at(self, x):
            self.asked += len(x)
            return np.array([np.exp(-3 * x), np.where(x < 0.3, 1, 2) + x])

    given = Quadrature()
    halved = _standby_warm._Halved(given)
    for steps in 2 ** np.arange(7, 15):
        x = np.linspace(0.0, 1.0, steps + 1)
        assert halved.on(x) == pytest.approx(Quadrature().at(x), rel=1e-11)
    assert given.asked < 800
