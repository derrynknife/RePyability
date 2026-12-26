"""How sure a best interval is: ``uncertainty=`` of
``NonRepairable.optimal_replacement_policy``,
``Repairable.optimal_overhaul_policy`` and
``optimal_failure_finding_interval`` (UC-97 of
``repyability/maintenance/README.md``).

The models a call draws are drawn again here from the same seed, and what
it says of each is checked against a closed form or an equation solved
here: a power law's best overhaul, a Weibull's best replacement age
(discounted or not), an exponential device's test intervals. That a fit's
parameters are drawn together is checked against the variance the answer
then has, on data where drawing each on its own would give several times
it.
"""

import math
import warnings

import numpy as np
import pytest
import scipy.stats as st
import surpyval as surv
from numpy.polynomial.hermite_e import hermegauss
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammainc, gammaincinv
from surpyval.bayes import BayesianParametric
from surpyval.recurrent import (
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GeneralizedRenewal,
)

from repyability import (
    NonRepairable,
    Repairable,
    optimal_failure_finding_interval,
)
from repyability.rbd import uncertainty as draws
from repyability.rbd.uncertainty import draw_models

W = surv.Weibull.from_params

#: The ages, in hours, at which twenty pumps failed.
PUMPS = [261, 377, 458, 525, 585, 640, 692, 742, 791, 839]
PUMPS += [888, 938, 990, 1044, 1102, 1166, 1239, 1325, 1439, 1626]
#: Eight ages with little wear-out in them.
EIGHT = [120, 340, 460, 700, 980, 1250, 1900, 2600]
#: When one machine failed, eight times.
MACHINE = [245, 512, 703, 863, 1004, 1133, 1252, 1363]
#: Three trips' lives, and a fourth trip still working at 600,000 hours.
TRIPS = dict(x=[400_000, 700_000, 300_000, 600_000], c=[0, 0, 0, 1])


def drawn(model, n, seed, spec="fit", needs=("sf",)):
    """The models a call with ``seed`` draws (``model`` as the unit keeps
    it)."""
    source = np.random.default_rng(seed)
    return draw_models(model, spec, n, source, "the model", needs)


def parameters(model, n, seed):
    """Those of the models a call with ``seed`` draws, a row for each."""
    return np.array([m.params for m in drawn(model, n, seed)], dtype=float).T


def pump(life, planned=1000.0, unplanned=5000.0):
    return NonRepairable(life, planned_cost=planned, unplanned_cost=unplanned)


def machine(process, repair=1.0, overhaul=5.0):
    unit = Repairable(process)
    unit.set_repair_and_overhaul_costs(cr=repair, co=overhaul)
    return unit


def trip(life=None):
    return NonRepairable(
        surv.Exponential.fit(**TRIPS) if life is None else life
    )


# -- an overhaul: each draw's closed form -------------------------------------


def test_each_draw_of_a_crow_amsaa_overhaul_is_its_closed_form():
    # (repair (T / alpha)^beta + overhaul) / T is least at
    # alpha (overhaul / repair / (beta - 1))^(1 / beta), for beta > 1.
    process = CrowAMSAA.fit(MACHINE)
    policy = machine(process).optimal_overhaul_policy(
        uncertainty="fit", n_draws=1000, seed=3
    )
    alpha, beta = parameters(process, 1000, 3)
    wears = beta > 1.0
    assert 0 < np.sum(~wears) < 500  # some draws never overhaul
    with np.errstate(all="ignore"):
        best = alpha * (5.0 / (beta - 1.0)) ** (1.0 / beta)
    best[~wears] = np.inf
    interval, cost_rate = (
        policy.uncertainty[name].samples for name in ("interval", "cost_rate")
    )
    np.testing.assert_allclose(interval, best, rtol=1e-5)
    cost = ((best / alpha) ** beta + 5.0)[wears] / best[wears]
    np.testing.assert_allclose(cost_rate[wears], cost, rtol=1e-9)
    # The share of the draws that say never is read from the samples.
    assert np.mean(np.isinf(interval)) == np.mean(beta <= 1.0)
    assert policy.uncertainty["interval"].undefined == 0
    assert policy.uncertainty["interval"].interval(0.99)[1] == math.inf


def test_each_draw_of_a_duane_overhaul_is_its_closed_form():
    # E[N(T)] = b T^alpha: repair b (alpha - 1) T^alpha = overhaul.
    process = Duane.fit(MACHINE)
    policy = machine(process).optimal_overhaul_policy(
        uncertainty="fit", n_draws=300, seed=4
    )
    alpha, b = parameters(process, 300, 4)
    with np.errstate(all="ignore"):
        best = (5.0 / (b * (alpha - 1.0))) ** (1.0 / alpha)
    best[alpha <= 1.0] = np.inf
    np.testing.assert_allclose(
        policy.uncertainty["interval"].samples, best, rtol=1e-5
    )


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")  # far ends
def test_each_draw_of_a_cox_lewis_overhaul_solves_its_equation():
    # The intensity is exp(a + b t): the best T has intensity * T less the
    # expected failures by T equal to overhaul / repair, for b > 0.
    process = CoxLewis.fit(MACHINE)
    policy = machine(process).optimal_overhaul_policy(
        uncertainty="fit", n_draws=300, seed=5
    )
    best = []
    for a, b in parameters(process, 300, 5).T:
        if b <= 0.0:
            best.append(math.inf)
            continue
        u = brentq(
            lambda u: u * math.exp(u) - math.expm1(u) - 5.0 * b * math.exp(-a),
            1e-6,
            500.0,
            xtol=1e-14,
        )
        best.append(u / b)
    assert 0 < np.sum(np.isinf(best)) < 150
    np.testing.assert_allclose(
        policy.uncertainty["interval"].samples, best, rtol=1e-5
    )


def test_no_draw_of_a_constant_rate_is_ever_overhauled():
    policy = machine(HPP.fit(MACHINE)).optimal_overhaul_policy(
        uncertainty="fit", n_draws=50, seed=1
    )
    spread = policy.uncertainty["interval"]
    assert np.all(np.isinf(spread.samples)) and math.isinf(spread.nominal)
    assert spread.interval(0.9) == (math.inf, math.inf)


# -- a replacement age: each draw's first-order condition ---------------------


def replaced(alpha, beta, planned, unplanned):
    """The cheapest age to replace a Weibull unit at, and the cost per
    unit time: ``h(T) integral_0^T R - F(T) = planned / (unplanned -
    planned)`` (Barlow and Hunter), the integral an incomplete gamma
    function; ``inf`` where replacing does not save a part in a million,
    as the search has it."""
    never = math.inf, unplanned / (alpha * math.gamma(1.0 + 1.0 / beta))

    def cycle(t):  # in alphas
        return math.gamma(1.0 + 1.0 / beta) * gammainc(1.0 / beta, t**beta)

    def excess(t):
        wears = beta * t ** (beta - 1.0) * cycle(t) + math.expm1(-(t**beta))
        return wears - planned / (unplanned - planned)

    old = 700.0 ** (1.0 / beta)  # by when all but e^-700 have failed
    if beta <= 1.0 or excess(old) < 0.0:
        return never
    t = brentq(excess, 1e-6, old, xtol=1e-15)
    failed = -math.expm1(-(t**beta))
    cost = planned + (unplanned - planned) * failed
    cost /= alpha * cycle(t)
    return (alpha * t, cost) if cost < never[1] * (1.0 - 1e-6) else never


def test_each_draw_of_a_replacement_age_solves_its_equation():
    life = surv.Weibull.fit(PUMPS)
    policy = pump(life).optimal_replacement_policy(
        uncertainty="fit", n_draws=100, seed=6
    )
    each = [
        replaced(a, b, 1000.0, 5000.0) for a, b in parameters(life, 100, 6).T
    ]
    best, cost = np.array(each).T
    assert np.all(np.isfinite(best))
    np.testing.assert_allclose(
        policy.uncertainty["interval"].samples, best, rtol=1e-5
    )
    np.testing.assert_allclose(
        policy.uncertainty["cost_rate"].samples, cost, rtol=1e-9
    )


def test_each_draw_of_a_long_tailed_life_finds_its_best_age():
    # A lognormal fit to forty bearings, a failure twenty times the price
    # of a planned replacement: the cost rate dips early and is all but
    # flat beyond the mean life, where a search that began there said
    # never to replace for one draw in three. The mean of a lognormal life
    # cut at an age has a closed form, taken here on a fine grid of ages.
    from scipy.stats import norm

    source = np.random.default_rng(1)
    life = surv.LogNormal.fit(np.exp(source.normal(8.5, 1.0, 40)))
    policy = pump(life, 1.0, 20.0).optimal_replacement_policy(
        uncertainty="fit", n_draws=60, seed=3
    )
    ages = np.geomspace(1.0, 1e6, 200_001)
    each = []
    for mu, sigma in parameters(life, 60, 3).T:
        z = (np.log(ages) - mu) / sigma
        mean = np.exp(mu + sigma**2 / 2)
        cycle = ages * norm.sf(z) + mean * norm.cdf(z - sigma)
        costs = (norm.sf(z) + 20.0 * norm.cdf(z)) / cycle
        never = 20.0 / mean
        pays = costs.min() < never * (1.0 - 1e-6)
        best = ages[np.argmin(costs)] if pays else math.inf
        each.append((best, min(costs.min(), never)))
    best, cost = np.array(each).T
    np.testing.assert_allclose(
        policy.uncertainty["interval"].samples, best, rtol=1e-3
    )
    np.testing.assert_allclose(
        policy.uncertainty["cost_rate"].samples, cost, rtol=1e-8
    )


def test_the_draws_that_never_replace_count_at_infinity():
    life = surv.Weibull.fit(EIGHT)
    policy = pump(life).optimal_replacement_policy(
        uncertainty="fit", n_draws=60, seed=7
    )
    each = [
        replaced(a, b, 1000.0, 5000.0) for a, b in parameters(life, 60, 7).T
    ]
    best, cost = np.array(each).T
    assert 0 < np.sum(np.isinf(best)) < 30
    spread = policy.uncertainty["interval"]
    np.testing.assert_array_equal(np.isinf(spread.samples), np.isinf(best))
    np.testing.assert_allclose(
        policy.uncertainty["cost_rate"].samples, cost, rtol=1e-9
    )
    assert spread.undefined == 0
    assert spread.interval(0.95)[1] == math.inf


def test_each_draw_of_a_discounted_age_solves_its_equation():
    # Fox's condition: h(T) A - B = planned / (unplanned - planned), A the
    # discounted length of a cycle and B its discounted chance of failure.
    delta = 1e-4
    life = surv.Weibull.fit(PUMPS)
    policy = pump(life).optimal_replacement_policy(
        discount_rate=delta, uncertainty="fit", n_draws=60, seed=8
    )
    assert set(policy.uncertainty) == {"interval", "cost_rate", "npv", "eac"}
    for k, (alpha, beta) in enumerate(parameters(life, 60, 8).T):

        def kept(t):
            return math.exp(-delta * t - (t / alpha) ** beta)

        def cycle(t):
            length = quad(kept, 0.0, t, epsabs=0.0, epsrel=1e-12)[0]
            return length, 1.0 - kept(t) - delta * length

        def excess(t):
            length, failed = cycle(t)
            hazard = beta / alpha * (t / alpha) ** (beta - 1.0)
            return hazard * length - failed - 0.25

        t = brentq(excess, 1e-3 * alpha, 5.0 * alpha, xtol=1e-10)
        length, failed = cycle(t)
        eac = (1000.0 * kept(t) + 5000.0 * failed) / length
        got = {name: s.samples[k] for name, s in policy.uncertainty.items()}
        assert got["interval"] == pytest.approx(t, rel=1e-5)
        assert got["eac"] == pytest.approx(eac, rel=1e-9)
        assert got["npv"] == pytest.approx(eac / delta, rel=1e-9)
        z = (got["interval"] / alpha) ** beta
        mean = alpha * math.gamma(1.0 + 1.0 / beta) * gammainc(1.0 / beta, z)
        cost = (1000.0 - 4000.0 * math.expm1(-z)) / mean
        assert got["cost_rate"] == pytest.approx(cost, rel=1e-9)


# -- a test interval: each draw's equation ------------------------------------


@pytest.mark.parametrize(
    "target",
    [
        dict(target_unavailability=0.01),
        dict(target_multiple_failure_rate=1e-7, demand_rate=1e-5),
    ],
)
def test_each_draw_of_an_exponential_target_solves_its_equation(target):
    # U(T) = 1 - (1 - e^-x) / x at x = rate T: one x for every draw.
    result = optimal_failure_finding_interval(
        trip(), **target, uncertainty="fit", n_draws=500, seed=9
    )
    x = brentq(
        lambda x: 1.0 + math.expm1(-x) / x - 0.01, 1e-6, 1.0, xtol=1e-16
    )
    (rate,) = parameters(trip().reliability, 500, 9)
    spread = result.uncertainty
    np.testing.assert_allclose(
        spread["interval"].samples, x / rate, rtol=1e-12
    )
    found = rate * -math.expm1(-x) / x
    np.testing.assert_allclose(
        spread["failures_found_rate"].samples, found, rtol=1e-12
    )
    np.testing.assert_allclose(
        spread["tests_rate"].samples, rate / x, rtol=1e-12
    )
    assert "cost_rate" not in spread  # no prices, no cost
    assert ("multiple_failure_rate" in spread) == ("demand_rate" in target)


def off_line(rate, tau, duration):
    """The mean unavailability of an exponential device off line
    ``duration`` for a test every ``tau``, working from each test's end to
    the next's start or its failure."""
    return 1.0 + math.expm1(-rate * (tau - duration)) / (rate * tau)


def test_the_draws_that_no_interval_suits_are_kept_counted_and_said():
    target, duration = 0.01, 24.0
    with pytest.warns(UserWarning, match="have no interval") as caught:
        result = optimal_failure_finding_interval(
            trip(),
            target_unavailability=target,
            test_duration=duration,
            uncertainty="fit",
            n_draws=200,
            seed=1,
        )
    expected = []
    for rate in parameters(trip().reliability, 200, 1)[0]:

        def excess(log_tau):
            return off_line(rate, math.exp(log_tau), duration) - target

        ends = math.log(duration * 1.01), math.log(10.0 / rate)
        least = minimize_scalar(excess, bounds=ends, method="bounded")
        if least.fun > 0.0:
            expected.append(math.nan)
        else:
            expected.append(math.exp(brentq(excess, least.x, ends[1])))
    none = int(np.sum(np.isnan(expected)))
    assert 0 < none < 100
    spread = result.uncertainty["interval"]
    np.testing.assert_allclose(spread.samples, expected, rtol=1e-9)
    # Counted, in every number, and said once, where the call was made.
    for name in result.uncertainty:
        assert result.uncertainty[name].undefined == none
    assert len(caught) == 1
    assert str(caught[0].message).startswith(f"{none} of the 200 draws")
    assert "No test interval keeps the mean" in str(caught[0].message)
    assert caught[0].filename == __file__
    # The summaries are of the draws that have one.
    has = np.array(expected)[~np.isnan(expected)]
    assert spread.median == pytest.approx(np.median(has))
    assert spread.interval(0.9)[0] == pytest.approx(np.percentile(has, 5))
    assert math.isfinite(spread.nominal)


def test_each_draw_of_the_cheapest_tests_is_a_quantile_of_a_gamma():
    # test / T + demand consequence U(T) is least where P(2, rate T), the
    # chance that a Gamma(2) is within it, is test rate / (demand
    # consequence); where that is 1 or more, testing never pays.
    prices = dict(test_cost=1.0, demand_rate=1e-3, consequence_cost=2e-3)
    device = NonRepairable(surv.Exponential.fit(**TRIPS))
    (rate,) = parameters(device.reliability, 400, 10)
    chance = rate / 2e-6
    best = gammaincinv(2.0, np.minimum(chance, 1.0)) / rate
    best[chance >= 1.0] = np.inf
    assert 0 < np.sum(chance >= 1.0) < 200
    # With renewed_at_test, which changes nothing for a device that does
    # not age, never to test is one of the answers.
    result = optimal_failure_finding_interval(
        device,
        **prices,
        renewed_at_test=True,
        uncertainty="fit",
        n_draws=400,
        seed=10,
    )
    spread = result.uncertainty
    np.testing.assert_allclose(spread["interval"].samples, best, rtol=1e-5)
    never = np.isinf(best)
    assert spread["interval"].undefined == 0
    np.testing.assert_array_equal(spread["cost_rate"].samples[never], 2e-6)
    np.testing.assert_array_equal(spread["tests_rate"].samples[never], 0.0)
    np.testing.assert_array_equal(
        spread["mean_unavailability"].samples[never], 1.0
    )


def test_a_draw_that_needs_no_testing_counts_at_infinity():
    # One life in 200 ever fails: within a target of 1% if never tested.
    mostly, half = W([1000.0, 2.0], lfp_p=0.005), W([1000.0, 2.0], lfp_p=0.5)
    ask = dict(target_unavailability=0.01, renewed_at_test=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an answer, with nothing to say
        result = optimal_failure_finding_interval(
            trip(half),
            **ask,
            demand_rate=0.1,
            uncertainty=[mostly, half],
            n_draws=40,
            seed=2,
        )
    spread = result.uncertainty
    never = np.isinf(spread["interval"].samples)
    picked = [m is mostly for m in drawn(half, 40, 2, [mostly, half])]
    np.testing.assert_array_equal(never, picked)
    assert np.all(spread["interval"].samples[~never] == result.interval)
    for name, value in (
        ("mean_unavailability", 0.005),
        ("multiple_failure_rate", 0.0005),
        ("failures_found_rate", 0.0),
        ("mean_time_to_find", math.inf),
    ):
        np.testing.assert_allclose(
            spread[name].samples[never], value, rtol=1e-12
        )
    assert spread["interval"].undefined == 0
    # Asked of that life alone, there is no interval to give, as before.
    with pytest.raises(ValueError, match="needs no testing"):
        optimal_failure_finding_interval(trip(mostly), **ask)


def assert_only_the_other_has_no_interval(models, said, **ask):
    """Of draws from two lives, the second's alone have no interval, and
    the one warning says what is ``said`` of it."""
    with pytest.warns(UserWarning, match="draws have no interval") as caught:
        result = optimal_failure_finding_interval(
            trip(models[0]), **ask, uncertainty=models, n_draws=30, seed=3
        )
    (warning,) = caught
    assert said in str(warning.message)
    picked = [m is models[1] for m in drawn(models[0], 30, 3, models)]
    assert 0 < sum(picked) < 30
    spread = result.uncertainty["interval"]
    np.testing.assert_array_equal(np.isnan(spread.samples), picked)
    assert spread.undefined == sum(picked)
    assert spread.median == spread.nominal == result.interval


def test_a_draw_too_often_dead_on_arrival_has_no_interval():
    assert_only_the_other_has_no_interval(
        [W([1000.0, 2.0]), W([1000.0, 2.0], f0=0.02)],
        "dead on arrival",
        target_unavailability=0.01,
        renewed_at_test=True,
    )


def test_a_draw_whose_sum_over_the_tests_is_given_up_has_no_interval():
    # A life whose tail falls so slowly that some outlast any number of
    # tests worth adding up.
    assert_only_the_other_has_no_interval(
        [W([1000.0, 2.0]), surv.LogLogistic.from_params([1000.0, 1.2])],
        "the sum over them is too long",
        target_unavailability=0.01,
    )


@pytest.mark.parametrize("d", [0.0, 0.5])
def test_a_draw_with_no_mean_life_has_no_interval(d):
    assert_only_the_other_has_no_interval(
        [W([1000.0, 2.0]), surv.LogLogistic.from_params([1000.0, 0.9])],
        "mean life is infinite",
        target_unavailability=0.05,
        test_duration=d,
    )


# -- a fit's parameters are drawn together ------------------------------------


def assert_drawn_together(samples, answer, fit, apart):
    """The variance of the samples' logs is the one ``answer``'s has over
    ``fit``'s parameters drawn together, log-normal with the fit's
    covariance carried to the logs (a product of Gauss and Hermite's
    rules), to four standard errors of a normal sample's variance; that
    over parameters drawn each on its own is at least ``apart`` times it,
    far outside."""
    at = np.asarray(fit.params, dtype=float)
    logs = np.asarray(fit.covariance()) / np.outer(at, at)
    x, w = hermegauss(16)
    z = np.array([(one, other) for one in x for other in x])
    w = np.outer(w, w).ravel() / (2.0 * math.pi)

    def variance(covariance):
        points = at * np.exp(z @ np.linalg.cholesky(covariance).T)
        values = np.log([answer(*point) for point in points])
        return w @ (values - w @ values) ** 2

    together = variance(logs)
    allowed = 4.0 * math.sqrt(2.0 / (len(samples) - 1))
    assert allowed < 0.5 * (apart - 1.0)
    assert variance(np.diag(np.diag(logs))) > apart * together
    assert np.var(np.log(samples), ddof=1) == pytest.approx(
        together, rel=allowed
    )


def lives_seen(n, share, shape):
    """The lives of ``n`` units of a Weibull of scale 1000, at the evenly
    spaced chances, the watch stopped once ``share`` have failed."""
    chances = (np.arange(n) + 0.5) / n
    x = 1000.0 * (-np.log1p(-chances)) ** (1.0 / shape)
    stop = 1000.0 * (-math.log1p(-share)) ** (1.0 / shape)
    return surv.Weibull.fit(np.minimum(x, stop), c=(x > stop).astype(int))


def test_an_overhaul_s_parameters_are_drawn_together():
    # 400 failures of a power law, each at its expected count's time.
    process = CrowAMSAA.fit(100.0 * np.arange(1, 401) ** (1 / 1.8))
    policy = machine(process, 1.0, 100.0).optimal_overhaul_policy(
        uncertainty="fit", n_draws=4000, seed=11
    )
    assert_drawn_together(
        policy.uncertainty["interval"].samples,
        lambda a, b: a * (100.0 / (b - 1.0)) ** (1.0 / b),
        process,
        apart=2.0,
    )


def test_a_replacement_age_s_parameters_are_drawn_together():
    life = lives_seen(2000, 0.2, 3.0)
    policy = pump(life, 1000.0, 20_000.0).optimal_replacement_policy(
        uncertainty="fit", n_draws=200, seed=12
    )
    assert_drawn_together(
        policy.uncertainty["interval"].samples,
        lambda a, b: replaced(a, b, 1000.0, 20_000.0)[0],
        life,
        apart=2.0,
    )


def test_a_test_interval_s_parameters_are_drawn_together():
    # As new after every test: U(T) = 1 - (1 / T) integral_0^T R.
    def longest(alpha, beta):
        mean = math.gamma(1.0 + 1.0 / beta)
        return alpha * brentq(
            lambda t: 0.99 - mean * gammainc(1.0 / beta, t**beta) / t,
            1e-3,
            1.0,
            xtol=1e-15,
        )

    life = lives_seen(2000, 0.2, 2.0)
    result = optimal_failure_finding_interval(
        trip(life),
        target_unavailability=0.01,
        renewed_at_test=True,
        uncertainty="fit",
        n_draws=400,
        seed=13,
    )
    assert_drawn_together(
        result.uncertainty["interval"].samples, longest, life, apart=2.0
    )


# -- each draw is asked the same question -------------------------------------


@pytest.fixture(scope="module")
def lives():
    """Kinds of life, what is known of each, and the band its draws give."""
    g = np.random.default_rng(3)
    posterior = np.c_[
        1000 * g.lognormal(0, 0.1, 20), 2.5 * g.lognormal(0, 0.1, 20)
    ]
    wears = W([1000.0, 2.5])
    others = [W([900.0, 2.0]), surv.LogNormal.from_params([6.8, 0.4])]
    return {
        "weibull": (surv.Weibull.fit(PUMPS), "fit", "confidence"),
        "lognormal": (surv.LogNormal.fit(PUMPS), "fit", "confidence"),
        "posterior": (
            BayesianParametric.from_draws(surv.Weibull, posterior),
            "fit",
            "credible",
        ),
        "named": (wears, {"beta": st.uniform(2.0, 1.0)}, "given"),
        "list": (wears, others, "given"),
    }


QUESTIONS = {
    "replacement": lambda life, **more: pump(life).optimal_replacement_policy(
        discount_rate=1e-4, **more
    ),
    "target": lambda life, **more: optimal_failure_finding_interval(
        trip(life), target_unavailability=0.1, test_duration=2.0, **more
    ),
    "cheapest": lambda life, **more: optimal_failure_finding_interval(
        trip(life),
        test_cost=1.0,
        repair_cost=5.0,
        demand_rate=1e-3,
        consequence_cost=100.0,
        **more,
    ),
}


def assert_each_draw_is_its_answer(ask, life, spec, band):
    alone = ask(life)
    result = ask(life, uncertainty=spec, n_draws=12, seed=14)
    # The answer is as it is without the question of how sure it is.
    assert alone.uncertainty is None
    assert result == alone
    each = [ask(m) for m in drawn(trip(life).reliability, 12, 14, spec)]
    for name, spread in result.uncertainty.items():
        assert spread.nominal == alone[name]
        assert (spread.n_draws, spread.band) == (12, band)
        np.testing.assert_array_equal(
            spread.samples, [answer[name] for answer in each]
        )
    # Every number that is worked out has its spread.
    given = {"basis", "discount_rate", "test_duration", "renewed_at_test"}
    given |= {"coverage", "demands_reveal"}
    numbers = {name for name in alone if alone[name] is not None}
    assert set(result.uncertainty) == numbers - given


@pytest.mark.parametrize("question", QUESTIONS)
@pytest.mark.parametrize(
    "kind", ["weibull", "lognormal", "posterior", "named", "list"]
)
def test_every_draw_is_the_answer_for_its_life(kind, question, lives):
    assert_each_draw_is_its_answer(QUESTIONS[question], *lives[kind])


@pytest.mark.filterwarnings("ignore:.*refits:UserWarning")
@pytest.mark.filterwarnings("ignore:.*offset:UserWarning")
def test_every_draw_of_an_offset_fit_is_a_refit_s_answer(monkeypatch):
    monkeypatch.setattr(draws, "BOOTSTRAP_REFITS", 20)  # 0.1 s each
    assert_each_draw_is_its_answer(
        QUESTIONS["replacement"],
        surv.Weibull.fit(PUMPS, offset=True),
        "fit",
        "confidence",
    )


@pytest.mark.filterwarnings("ignore:overflow:RuntimeWarning")  # far ends
def test_every_draw_of_a_list_of_processes_is_its_own_answer():
    processes = [
        CrowAMSAA.from_params([400.0, 1.6]),
        CoxLewis.from_params([-7.0, 0.001]),
        HPP.from_params([0.002]),
    ]
    alone = machine(processes[0]).optimal_overhaul_policy()
    policy = machine(processes[0]).optimal_overhaul_policy(
        uncertainty=processes, n_draws=30, seed=15
    )
    assert alone.uncertainty is None and policy == alone
    picked = drawn(processes[0], 30, 15, processes, ("cif", "mcf"))
    assert len({id(process) for process in picked}) == 3
    each = [machine(p).optimal_overhaul_policy() for p in picked]
    for name in ("interval", "cost_rate"):
        spread = policy.uncertainty[name]
        assert spread.band == "given" and spread.nominal == alone[name]
        np.testing.assert_array_equal(
            spread.samples, [answer[name] for answer in each]
        )


def test_the_time_to_replace_is_not_drawn():
    # No cost of replacing at an age depends on it: one with no covariance
    # is not refused, and the spread is that of a unit replaced at once.
    life = surv.Weibull.fit(PUMPS)
    takes_time = NonRepairable(
        life,
        surv.LogNormal.from_params([5.0, 0.5]),
        planned_cost=1000.0,
        unplanned_cost=5000.0,
    )
    one, other = (
        unit.optimal_replacement_policy(
            uncertainty="fit", n_draws=10, seed=18
        ).uncertainty["interval"]
        for unit in (pump(life), takes_time)
    )
    np.testing.assert_array_equal(one.samples, other.samples)


def test_a_seed_repeats_the_spread_and_another_gives_another():
    life = surv.Weibull.fit(PUMPS)

    def ask(seed):
        policy = pump(life).optimal_replacement_policy(
            discount_rate=1e-4, uncertainty="fit", n_draws=20, seed=seed
        )
        return policy.uncertainty["interval"].samples

    np.testing.assert_array_equal(ask(1), ask(1))
    assert np.all(ask(1) != ask(2))
    assert np.all(ask(None) != ask(None))


def test_an_unseeded_overhaul_draws_from_numpy_s_global_stream():
    # As an unseeded simulation does.
    unit = machine(CrowAMSAA.fit(MACHINE))
    state = np.random.get_state()
    try:
        spreads = []
        for seed in (7, 7, 8):
            np.random.seed(seed)
            policy = unit.optimal_overhaul_policy(
                uncertainty="fit", n_draws=20
            )
            spreads.append(policy.uncertainty["interval"].samples)
    finally:
        np.random.set_state(state)
    np.testing.assert_array_equal(spreads[0], spreads[1])
    assert np.any(spreads[0] != spreads[2])


# -- a simulated search -------------------------------------------------------


def renewal(scale):
    return GeneralizedRenewal.from_params(
        [scale, 2.2], 0.4, kijima="i", dist=surv.Weibull
    )


def test_every_draw_is_simulated_with_the_answer_s_seed():
    processes = [renewal(scale) for scale in (90.0, 100.0, 110.0)]
    ask = dict(seed=16, mc_samples=100)
    policy = machine(processes[1]).optimal_overhaul_policy(
        **ask, uncertainty=processes, n_draws=20
    )
    picked = drawn(processes[1], 20, 16, processes, ("cif", "mcf"))
    each = {
        id(p): machine(p).optimal_overhaul_policy(**ask) for p in processes
    }
    assert policy == each[id(processes[1])]
    for name in ("interval", "cost_rate"):
        np.testing.assert_array_equal(
            policy.uncertainty[name].samples,
            [each[id(p)][name] for p in picked],
        )


def test_the_draws_warnings_are_gathered_into_one_with_the_count():
    # A horizon of 200 is past the cheapest interval of one process and
    # short of the other's.
    soon, late = renewal(30.0), renewal(300.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        policy = machine(soon).optimal_overhaul_policy(
            seed=17,
            mc_samples=50,
            max_interval=200.0,
            uncertainty=[soon, late],
            n_draws=40,
        )
    short = policy.uncertainty["interval"].samples == 200.0
    assert 0 < np.sum(short) < 40 and policy.interval < 200.0
    (said,) = caught
    assert str(said.message).startswith(
        f"{np.sum(short)} of the 40 draws warn, the first: The cost rate is "
        "still falling at the search horizon (200)"
    )
    assert said.category is UserWarning and said.filename == __file__


# -- refusals -----------------------------------------------------------------


ASK = {
    "replacement": lambda **more: pump(
        more.pop("model", None) or surv.Weibull.fit(PUMPS)
    ).optimal_replacement_policy(**more),
    "overhaul": lambda **more: machine(
        more.pop("model", None) or CrowAMSAA.fit(MACHINE)
    ).optimal_overhaul_policy(**more),
    "test": lambda **more: optimal_failure_finding_interval(
        trip(more.pop("model", None)), target_unavailability=0.01, **more
    ),
}


@pytest.mark.parametrize("ask", ASK)
def test_what_cannot_be_drawn_is_refused(ask):
    given = CrowAMSAA.from_params([100.0, 1.5]) if ask == "overhaul" else None
    model = given or W([1000.0, 2.5])
    with pytest.raises(ValueError, match="covariance"):
        ASK[ask](model=model, uncertainty="fit")
    with pytest.raises(ValueError, match="unknown uncertainty 'fitted'"):
        ASK[ask](uncertainty="fitted")
    with pytest.raises(ValueError, match="must be 'fit'"):
        ASK[ask](uncertainty=0.1)
    with pytest.raises(ValueError, match="list of models is empty"):
        ASK[ask](uncertainty=[])
    for bad in (0, -5, 10.5, "100", True):
        with pytest.raises(ValueError, match="n_draws"):
            ASK[ask](uncertainty="fit", n_draws=bad)
    with pytest.raises(TypeError, match="seed"):
        ASK[ask](uncertainty="fit", n_draws=5, seed="one")


def test_a_list_holds_models_of_the_kind_that_is_asked_of():
    with pytest.raises(ValueError, match="needs cif or mcf"):
        ASK["overhaul"](uncertainty=[W([1000.0, 2.5])])
    with pytest.raises(ValueError, match="needs sf"):
        ASK["replacement"](uncertainty=[CrowAMSAA.from_params([100.0, 1.5])])
    with pytest.raises(ValueError, match="needs sf"):
        ASK["test"](uncertainty=[CrowAMSAA.from_params([100.0, 1.5])])


def test_a_life_with_no_parameters_has_no_fit_to_draw_from():
    estimate = surv.KaplanMeier.fit(PUMPS)
    with pytest.raises(ValueError, match="covariance"):
        ASK["replacement"](model=estimate, uncertainty="fit")


@pytest.mark.parametrize("ask", ["replacement", "test"])
@pytest.mark.parametrize("name", ["mc_samples", "N", "n_simulations"])
def test_a_number_of_simulations_is_refused_naming_the_draws(ask, name):
    # Each draw is worked out, not simulated.
    with pytest.raises(TypeError, match="n_draws"):
        ASK[ask](uncertainty="fit", **{name: 100})
