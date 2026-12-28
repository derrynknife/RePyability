"""Repairs that undo part of a unit's wear (Kijima's models, ``0 < q < 1``),
worked out rather than simulated (UC-252, UC-253): under Kijima I over a
window from new, and replaced at an N-th failure or an age in the long run;
under Kijima II in the long run, replaced at an N-th failure or never.

The references are worked out by hand from the models: ``v = q s`` after a
Kijima I repair of a unit that has run ``s``, and ``v = q e`` after a Kijima
II repair of one that failed at the age ``e``."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.special import gammainc, gammaln

from repyability import NodeState, RepairableRBD
from repyability.rbd import _virtual_age
from repyability.rbd import routes as r
from repyability.rbd._virtual_age import (
    AgesAtFailure,
    FailureTimes,
    Unsettled,
    cycle,
    power_law_ages,
    power_law_long_run,
)
from repyability.tests import catalogue

W = surv.Weibull.from_params
E = surv.Exponential.from_params
G = surv.Gamma.from_params
L = surv.LogNormal.from_params
FIXED = surv.ExactEventTime.from_params
EDGES = [("s", "c"), ("c", "t")]


def kijima(number, q):
    return {"model": f"kijima{number}", "q": q}


def single(life, repairs=E([0.1]), **more):
    spec = {"reliability": life, "repairability": repairs, **more}
    return RepairableRBD(EDGES, {"c": spec})


def second_by(life, q, u, begin=0.0):
    """The chance that a unit repaired by Kijima I has failed twice once it
    has run ``u``: having failed first at ``s``, it is as old as ``q s``, and
    must be older than ``begin`` to fail again."""

    def fails(s):
        left = life.sf(np.array([q * s + u - s])) / life.sf(np.array([q * s]))
        return float(life.df(np.array([s]))[0] * (1.0 - left[0]))

    last = min(u, (u - begin) / (1.0 - q))
    if last <= begin:
        return 0.0
    return quad(fails, begin, last, epsabs=0.0, epsrel=1e-11, limit=200)[0]


LIVES = {
    "Weibull 2.5": W([100.0, 2.5]),
    "Weibull 0.7": W([100.0, 0.7]),
    "lognormal": L([4.5, 0.5]),
    "gamma": G([2.0, 0.02]),
    "guaranteed": W([60.0, 2.0], gamma=40.0),
}


# -- Kijima I: a chain in the time the unit has run -------------------------


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("name", LIVES)
def test_the_first_two_failures_by_quadrature(name, q):
    life = LIVES[name]
    begin = 40.0 if name == "guaranteed" else 0.0
    times = FailureTimes(life, q, begin, until=300.0)
    x = np.array([45.0, 80.0, 150.0, 290.0])
    second = next(times.later(x))
    expected = [second_by(life, q, u, begin) for u in x]
    np.testing.assert_allclose(second, expected, rtol=2e-5, atol=1e-8)


@pytest.mark.parametrize("shape", [0.6, 1.0, 2.5, 6.0])
def test_a_repair_that_undoes_nothing_leaves_a_poisson_process(shape):
    # At q = 1 (which the package takes in closed form) the chain is the
    # Poisson process of the life's cumulative hazard.
    times = FailureTimes(W([1.0, shape]), 1.0)
    x = np.array([0.01, 0.3, 1.0, 2.0, 1e4])
    np.testing.assert_allclose(times.expected(x), x**shape, rtol=2e-5)
    np.testing.assert_allclose(
        times.rate(x), shape * x ** (shape - 1.0), rtol=5e-5
    )
    third = [p for _, p in zip(range(2), times.later(x[:4]))][-1]
    np.testing.assert_allclose(third, gammainc(3, x[:4] ** shape), rtol=1e-3)
    # The time to the fifth failure is alpha Gamma(5, 1) ** (1 / shape).
    ran, failures, replaced, kept = times.cycle(5, math.inf)
    mean = math.exp(gammaln(5.0 + 1.0 / shape) - gammaln(5.0))
    assert ran == pytest.approx(mean, rel=1e-6)
    assert (failures, replaced, kept) == (5.0, 1.0, 0.0)


@pytest.mark.parametrize("life", [W([100.0, 2.5]), L([4.5, 0.5])])
def test_a_repair_that_undoes_all_but_nothing_renews(life):
    # q = 1e-6 against the package's renewal of the same unit.
    near = single(life, repair=kijima(1, 1e-6))
    renewed = single(life)
    t = np.array([50.0, 150.0, 400.0])
    np.testing.assert_allclose(
        near.point_availability(t), renewed.point_availability(t), rtol=2e-5
    )
    assert near.expected_failures(400.0) == pytest.approx(
        renewed.expected_failures(400.0), rel=2e-5
    )


def test_a_constant_failure_rate_keeps_no_age():
    # Whatever a repair undoes: failures at 0.02 per hour up, repairs at 0.1.
    rate, mu = 0.02, 0.1
    rbd = single(E([rate]), repair=kijima(1, 0.4))
    t = np.array([5.0, 40.0, 300.0])
    up = mu / (rate + mu) + rate / (rate + mu) * np.exp(-(rate + mu) * t)
    np.testing.assert_allclose(rbd.point_availability(t), up, rtol=1e-5)
    for number in (1, 2):
        # And replaced at its third failure, 3 lives of 50 and repairs of 10.
        rbd = single(E([rate]), repair=kijima(number, 0.4), replace_after=3)
        assert rbd.mean_availability() == pytest.approx(50 / 60, rel=1e-6)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_repairs_of_a_fixed_length_by_hand(unit):
    # A repair takes 60 % of the window, so that no third failure fits: it
    # has failed twice by t if its second, of the time it has run, comes by
    # t less one repair.
    life, takes, t = W([100.0, 2.5]), 60.0, 100.0
    rbd = single(
        W([100.0 * unit, 2.5]), FIXED(takes * unit), repair=kijima(1, 0.5)
    )
    failures = float(life.ff(np.array([t]))[0])
    failures += second_by(life, 0.5, t - takes)
    assert rbd.expected_failures(t * unit) == pytest.approx(failures, 1e-5)
    # Down from its first failure or its second for the repair's length.
    down = np.diff(life.ff(np.array([t - takes, t])))[0]
    down += second_by(life, 0.5, t - takes)
    assert 1.0 - rbd.point_availability([t * unit])[0] == pytest.approx(
        down, rel=2e-5
    )


def test_an_early_chance_keeps_its_digits():
    # Half an hour in, its failures are its first's, some 4e-7, and the
    # second's chance is of the order of that squared.
    life = W([1000.0, 2.0])
    rbd = single(life, "instant", repair=kijima(1, 0.5))
    assert rbd.expected_failures(0.5) == pytest.approx(2.5e-7, rel=1e-6)
    second = next(FailureTimes(life, 0.5).later(np.array([0.5])))[0]
    assert second == pytest.approx(second_by(life, 0.5, 0.5), rel=1e-4)
    assert second < 1e-12


def test_far_on_its_failures_come_at_its_hazard_between_them():
    # Followed to 400 failures or so and from there by the law it closes in
    # on, against the chain followed the whole way.
    life = W([1.0, 2.5])
    law, chain = FailureTimes(life, 0.5), FailureTimes(life, 0.5, until=40.0)
    x = np.array([25.0, 32.0, 40.0])
    assert law.until < 20.0
    np.testing.assert_allclose(law.expected(x), chain.expected(x), rtol=2e-5)
    np.testing.assert_allclose(law.rate(x), chain.rate(x), rtol=1e-4)


def test_a_unit_that_may_never_fail_stops_failing():
    # 60 % of units can fail: after a first failure at s the unit may still
    # have been one that fails, or be spared for good.
    life = W([1.0, 2.5], lfp_p=0.6)
    times = FailureTimes(life, 0.5, never=0.4)
    soon, far = times.expected(np.array([0.2, 1e6]))
    assert soon == pytest.approx(
        float(life.ff(0.2)) + second_by(life, 0.5, 0.2), rel=2e-5
    )
    second = second_by(life, 0.5, 30.0)
    chances = [p[0] for p in times.later(np.array([30.0]))]
    assert chances[0] == pytest.approx(second, rel=1e-5)
    assert far == pytest.approx(0.6 + sum(chances), rel=1e-5)
    # Its time to a failure has no mean, but its time to that or an age has.
    with pytest.raises(Unsettled, match="never reach its failure 2"):
        times.cycle(2, math.inf)
    ran, failures, replaced, kept = times.cycle(2, 1e5)
    assert replaced == pytest.approx(second, rel=1e-5)
    assert kept == pytest.approx(1.0 - second, rel=1e-5)
    assert failures == pytest.approx(0.6 + second, rel=1e-5)
    assert ran == pytest.approx((1.0 - second) * 1e5, rel=1e-4)


# -- Kijima II: a chain in the age it fails at ------------------------------


def played(life, q, model, rng, histories, failures):
    """The times between failures of units repaired by Kijima's ``model``,
    a row a failure."""
    age, gaps = np.zeros(histories), []
    for _ in range(failures):
        left = life.sf(age) * rng.random(histories)
        lasts = life.qf(1.0 - left) - age
        gaps.append(lasts)
        age = q * lasts + (age if model == 1 else q * age)
    return np.array(gaps)


@pytest.mark.parametrize("beta, q", [(2.5, 0.5), (0.6, 0.7), (4.0, 0.95)])
def test_the_closed_form_for_a_power_law_against_the_chain(beta, q):
    life = W([100.0, beta])
    ages = AgesAtFailure(life, q)
    np.testing.assert_allclose(
        ages.means(6), power_law_ages(100.0, beta, q, 6), rtol=1e-6
    )
    assert ages.long_run() == pytest.approx(
        power_law_long_run(100.0, beta, q), rel=1e-6
    )


def test_the_closed_form_s_second_age_by_quadrature():
    # Failed first at s it is as old as q s, and fails next as old as
    # q s + the mean life left there.
    alpha, beta, q = 100.0, 2.5, 0.5
    life = W([alpha, beta])

    def next_age(s):
        old = q * s
        left = quad(lambda x: float(life.sf(x)), old, 1000.0, epsrel=1e-11)[0]
        return float(life.df(s)) * (old + left / float(life.sf(old)))

    second = quad(next_age, 0.0, 600.0, epsrel=1e-10, limit=200)[0]
    ages = power_law_ages(alpha, beta, q, 2)
    assert ages[0] == pytest.approx(float(life.mean()), rel=1e-12)
    assert ages[1] == pytest.approx(second, rel=1e-8)


def test_the_closed_form_where_a_power_law_is_exponential():
    # No age matters: it is q e + 100 at each failure, 100 / (1 - q) far on.
    ages = power_law_ages(100.0, 1.0, 0.6, 40)
    np.testing.assert_allclose(ages[:3], [100.0, 160.0, 196.0], rtol=1e-12)
    assert power_law_long_run(100.0, 1.0, 0.6) == pytest.approx(250.0)


@pytest.mark.parametrize("name", ["lognormal", "gamma", "guaranteed"])
def test_ages_of_other_lives_against_histories(name):
    life, q = LIVES[name], 0.7
    gaps = played(life, q, 2, np.random.default_rng(8), 40_000, 40)
    begin = 40.0 if name == "guaranteed" else 0.0
    long_run = (1.0 - q) * AgesAtFailure(life, q, begin).long_run()
    lasts = gaps[20:].mean(axis=0)
    error = lasts.std() / math.sqrt(lasts.size)
    assert abs(lasts.mean() - long_run) < 4.0 * error
    to_4th = gaps[:4].sum(axis=0)
    error = to_4th.std() / math.sqrt(to_4th.size)
    assert abs(to_4th.mean() - cycle(life, "kijima2", q, 4, math.inf).up) < (
        4.0 * error
    )


# -- in a diagram ------------------------------------------------------------

PRICES = dict(repair_cost=1.0, replace_cost=20.0)


def test_kijima_2_settles_where_minimal_repair_does_not():
    # In the long run it runs (1 - q) E[e] from a failure to the next, and
    # each repair takes 10 on average.
    rbd = single(W([100.0, 2.5]), repair=kijima(2, 0.5), **PRICES)
    ran = 0.5 * power_law_long_run(100.0, 2.5, 0.5)
    assert rbd.mean_availability() == pytest.approx(ran / (ran + 10.0), 1e-12)
    assert rbd.system_failure_frequency() == pytest.approx(
        1.0 / (ran + 10.0), rel=1e-12
    )
    assert rbd.expected_cost_rate() == pytest.approx(1 / (ran + 10), 1e-12)
    assert rbd.analysis_routes()["mean_availability"].route == r.EXACT
    rbd = single(L([4.5, 0.5]), repair=kijima(2, 0.5))
    assert rbd.analysis_routes()["mean_availability"].route == r.NUMERICAL


def test_replaced_at_its_third_failure():
    # Three lives and three repairs of 10, the last with the replacement.
    for number in (1, 2):
        rbd = single(
            W([100.0, 2.5]),
            repair=kijima(number, 0.5),
            replace_after=3,
            **PRICES,
        )
        ran = cycle(W([100.0, 2.5]), f"kijima{number}", 0.5, 3, math.inf).up
        length = ran + 30.0
        assert rbd.mean_availability() == pytest.approx(ran / length, 1e-9)
        assert rbd.expected_cost_rate() == pytest.approx(23.0 / length, 1e-9)
    # Up to its second failure the two repairs are one: q s = q e.
    first, second = (
        cycle(W([100.0, 2.5]), f"kijima{k}", 0.5, 2, math.inf).up
        for k in (1, 2)
    )
    assert first == pytest.approx(second, rel=1e-6)


def test_replaced_at_an_age():
    # At the operating age 150: the failures by then, each repaired in 10,
    # and the replacement in 5.
    rbd = single(
        W([100.0, 2.5]),
        repair=kijima(1, 0.5),
        preventive={"interval": 150.0, "cost": 5.0, "duration": FIXED(5.0)},
        **PRICES,
    )
    failures = float(
        FailureTimes(W([100.0, 2.5]), 0.5).expected(np.array([150.0]))[0]
    )
    length = 150.0 + 10.0 * failures + 5.0
    assert rbd.mean_availability() == pytest.approx(150.0 / length, 1e-9)
    assert rbd.expected_cost_rate() == pytest.approx(
        (failures + 5.0) / length, rel=1e-9
    )
    # The best age, found by the search and by looking at each.
    best = rbd.optimal_replacement_intervals()
    ages = np.linspace(200.0, 400.0, 4001)
    failures = FailureTimes(W([100.0, 2.5]), 0.5).expected(ages)
    rates = (failures + 5.0) / (ages + 10.0 * failures + 5.0)
    assert best.intervals["c"] == pytest.approx(ages[rates.argmin()], abs=0.2)
    assert best.cost_rate == pytest.approx(rates.min(), rel=1e-6)


PLAIN = dict(seed=11, control_variate=False, conditional=False)


def within(sim, value, horizon=1.0):
    return abs(sim.estimate / horizon - value) <= 4 * sim.standard_error / (
        horizon
    )


@pytest.mark.parametrize(
    "spec",
    [
        dict(life=W([100.0, 2.5]), repair=kijima(1, 0.5), replace_after=3),
        dict(
            life=L([4.5, 0.5]),
            repair=kijima(1, 0.7),
            replace_after=3,
            preventive={"interval": 200.0, "cost": 5.0, "duration": E([0.2])},
        ),
        dict(life=W([100.0, 2.5]), repair=kijima(2, 0.5)),
        dict(life=G([2.0, 0.02]), repair=kijima(2, 0.7), replace_after=4),
    ],
    ids=["I, third failure", "I, third failure or age", "II", "II, fourth"],
)
def test_the_long_run_against_the_simulation(spec):
    rbd = single(**spec, **PRICES)
    # (Long enough for its start, about a cycle, to be within the error.)
    horizon = 40000.0
    run = rbd.availability(horizon, mc_samples=60, **PLAIN)
    assert within(run.mean_availability_interval(), rbd.mean_availability())
    cost = rbd.cost(horizon, mc_samples=60, **PLAIN).mean_interval()
    assert within(cost, rbd.expected_cost_rate(), horizon)


@pytest.mark.parametrize(
    "life, repairs, q",
    [
        (W([100.0, 3.0]), L([2.0, 0.8]), 0.2),
        (L([4.5, 0.5]), E([0.1]), 0.7),
        (W([100.0, 2.0], lfp_p=0.7), E([0.1]), 0.5),
    ],
    ids=["Weibull", "lognormal", "may never fail"],
)
def test_a_window_against_the_simulation(life, repairs, q):
    rbd = single(life, repairs, repair=kijima(1, q), repair_cost=1.0)
    horizon, n = 300.0, 4000
    sim = rbd.availability(horizon, mc_samples=n, **PLAIN)
    grid = sim.timeline[1:-1]
    up = rbd.point_availability(grid)
    error = np.sqrt(up * (1.0 - up) / n)
    assert np.all(np.abs(sim.availability[1:-1] - up) < 4.0 * error + 1e-3)
    failures = rbd.expected_failures(horizon)
    error = float(np.std(sim.cost.samples)) / math.sqrt(n)
    assert abs(sim.cost.mean - failures) < 4.0 * error
    error = float(np.std(sim.uptimes)) / math.sqrt(n) / horizon
    assert (
        abs(sim.sample_mean_availability - rbd.mission_availability(horizon))
        < 4.0 * error
    )


def test_in_a_system_it_is_one_part_more():
    # Beside a spare, both must be down.
    worn = {
        "reliability": W([100.0, 2.5]),
        "repairability": L([2.0, 0.5]),
        "repair": kijima(1, 0.5),
    }
    spare = {"reliability": W([150.0, 1.5]), "repairability": E([0.1])}
    pair = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {"a": worn, "b": spare},
    )
    t = np.array([60.0, 250.0])
    alone = [
        RepairableRBD(EDGES, {"c": spec}).point_availability(t)
        for spec in (worn, spare)
    ]
    np.testing.assert_allclose(
        pair.point_availability(t),
        1.0 - (1.0 - alone[0]) * (1.0 - alone[1]),
        rtol=1e-12,
    )


@pytest.mark.parametrize("number", [1, 2])
def test_the_slopes_in_the_share_are_its_differences(number):
    def unit(q):
        return single(W([100.0, 2.5]), repair=kijima(number, q), **PRICES)

    def more(q):
        return dict(replace_after=3) if number == 1 or q == 1.0 else {}

    for q, low, high in ((0.5, 0.499, 0.501), (1.0, 0.999, 1.0)):
        values = [
            single(
                W([100.0, 2.5]), repair=kijima(number, v), **more(q)
            ).mean_availability()
            for v in (low, high)
        ]
        rbd = single(W([100.0, 2.5]), repair=kijima(number, q), **more(q))
        slopes = rbd.parameter_sensitivity()["c"]
        assert slopes["repair.q"] == pytest.approx(
            (values[1] - values[0]) / (high - low), rel=2e-3
        )


def test_a_fitted_generalised_renewal_process_is_its_kijima_model():
    process = surv.GeneralizedRenewal.from_params(
        [100.0, 2.5], 0.5, kijima="ii", dist=surv.Weibull
    )
    rbd = single(process)
    same = single(W([100.0, 2.5]), repair=kijima(2, 0.5))
    assert rbd.mean_availability() == same.mean_availability()


# -- what is refused ----------------------------------------------------------


def refused(rbd, name, ask, match):
    report = rbd.analysis_routes()[name]
    assert report.route == r.REFUSED
    with pytest.raises(NotImplementedError, match=match):
        ask(rbd)
    assert report.reason and "simulation" in report.reason


def test_what_is_still_simulated_says_why():
    life = W([100.0, 2.5])
    over = "point_availability", lambda rbd: rbd.point_availability([50.0])
    long = "mean_availability", lambda rbd: rbd.mean_availability()
    maintained = {"interval": 150.0, "cost": 1.0}
    refused(
        single(life, repair=kijima(2, 0.5)),
        *over,
        "does not follow from the time it has run",
    )
    refused(
        single(life, repair=kijima(1, 0.5), replace_after=3),
        *over,
        "replaced at its failure 3",
    )
    refused(single(life, repair=kijima(1, 0.5)), *long, "does not renew it")
    refused(
        single(life, repair=kijima(2, 0.5), preventive=maintained),
        *long,
        "does not renew it",
    )
    refused(
        single(
            W([100.0, 2.5], lfp_p=0.9),
            repair=kijima(1, 0.5),
            replace_after=2,
        ),
        *long,
        "may never reach its failure 2",
    )
    # More failures than are followed, one repair in a million hours.
    refused(
        single(L([0.0, 3.0]), repair=kijima(2, 0.9)),
        *long,
        "Kijima II, q = 0.9",
    )


def test_a_chain_is_kept_with_its_life():
    life = W([100.0, 2.5])
    first = _virtual_age.failure_times(life, 0.5)
    assert _virtual_age.failure_times(life, 0.5) is first
    assert _virtual_age.failure_times(life, 0.6) is not first


def test_the_catalogue_s_units_by_their_routes():
    kinds = catalogue.repairable_kinds()
    report = kinds["imperfect repair"].analysis_routes()
    assert report["expected_failures"].route == r.NUMERICAL
    assert report["mean_availability"].route == r.REFUSED


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_from_an_age_it_is_the_unit_a_run_simulates(q):
    """The worked-out values start new: from an age, a run simulates the
    unit and takes the others exactly given it, by default too."""
    rbd = RepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")],
        {
            "a": {
                "reliability": W([300.0, 2.0]),
                "repairability": E([0.1]),
                "repair": kijima(1, q),
            },
            "b": {"reliability": E([0.01]), "repairability": E([0.2])},
        },
    )
    aged = {"a": NodeState(age=40.0, virtual_age=80.0)}
    held = set(), set()
    assert rbd._conditional_modules(*held) == []
    assert rbd._conditional_modules(*held, {"b": NodeState(age=9.0)}) == []
    assert rbd._conditional_modules(*held, aged) == ["a"]
    given, usual, plain = (
        rbd.availability(
            500.0, mc_samples=1000, seed=seed, state=aged, **how
        ).mean_availability_interval()
        for seed, how in (
            (1, {"conditional": True}),
            (1, {}),
            (2, {"control_variate": False, "conditional": False}),
        )
    )
    assert usual.method == "conditional" and plain.method == "simulated"
    assert usual.standard_error < plain.standard_error
    assert given.estimate == pytest.approx(usual.estimate, rel=1e-9)
    error = math.hypot(given.standard_error, plain.standard_error)
    assert abs(given.estimate - plain.estimate) < 4.0 * error
