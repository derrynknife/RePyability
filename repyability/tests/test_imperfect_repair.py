"""
Tests the imperfect-repair (generalized-renewal / Kijima) support in the
``Repairable`` component: sourcing E[N(t)] from a ``GeneralizedRenewal``
model's ``mcf``, worked out or simulated, rather than an analytic ``cif``.

The exact anchors are the two ends of the range. At ``q = 1`` (minimal repair)
the generalized-renewal process reduces to the baseline's cumulative hazard and
the optimal overhaul interval has a closed form; at ``q = 0`` (perfect repair)
it is a renewal process, whose expected count is a closed form for an Erlang
life.
"""

import warnings

import numpy as np
import pytest
import surpyval as surv
from surpyval.recurrent import (
    ARI,
    CoxLewis,
    CrowAMSAA,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
)

from repyability.maintenance import FailureLimitPolicy
from repyability.rbd.routes import Refused
from repyability.repairable import (
    Repairable,
    minimal_repair_time_to_nth_failure,
)


def _gr(q, alpha=100.0, beta=2.0, kijima="ii"):
    """A generalized-renewal model, Weibull baseline, restoration factor q."""
    return GeneralizedRenewal.from_params(
        [alpha, beta], q, kijima=kijima, dist=surv.Weibull
    )


def test_is_simulated_flag():
    # surpyval works out a generalized-renewal model's expected failures, and
    # an analytic cumulative-intensity model (cif) states its own...
    assert Repairable(_gr(0.5)).is_simulated is False
    analytic = Repairable(CrowAMSAA.from_params([0.5, 1.6]))
    assert analytic.is_simulated is False
    # ...while those of a life counted in whole periods, and of a model of
    # one's own, are only simulated.
    counted = GeneralizedRenewal.from_params(
        [0.02], 0.5, kijima="i", dist=surv.Geometric
    )
    for model in (counted, _CutShort(np.inf, "unused")):
        unit = Repairable(model)
        assert unit.is_simulated is True
        unit.set_repair_and_overhaul_costs(1.0, 5.0)
        assert unit.analysis_routes()["cost"].route == "simulated"
        assert unit.cost(50.0, seed=1) == unit.cost(50.0, seed=1) >= 5.0


def test_minimal_repair_s_overhaul_is_worked_out_to_its_closed_form():
    """At ``q = 1`` the best interval is ``alpha * (co / (cr * (beta - 1)))
    ** (1 / beta)``, whatever the unit of time."""
    cr, co = 2.0, 9.0
    for alpha in (1e-4, 100.0, 1e7):
        for beta in (1.6, 2.0, 3.5):
            for kijima in ("i", "ii"):
                rep = Repairable(_gr(1.0, alpha, beta, kijima))
                rep.set_repair_and_overhaul_costs(cr, co)
                best = alpha * (co / (cr * (beta - 1.0))) ** (1.0 / beta)
                rate = (cr * (best / alpha) ** beta + co) / best
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    policy = rep.optimal_overhaul_policy()
                assert policy.interval == pytest.approx(best, rel=1e-4)
                assert policy.cost_rate == pytest.approx(rate, rel=1e-7)
                assert rep.cost_rate(best) == pytest.approx(rate, rel=1e-7)


def test_perfect_repair_s_costs_are_the_renewals_of_an_erlang():
    """At ``q = 0`` each repair renews the unit, and the renewals of a life of
    two exponential stages of rate ``r`` are ``r t / 2 - (1 - exp(-2 r t)) /
    4`` by ``t``."""
    r = 0.02
    rep = Repairable(
        GeneralizedRenewal.from_params(
            [2.0, r], 0.0, kijima="ii", dist=surv.Gamma
        )
    )
    rep.set_repair_and_overhaul_costs(3.0, 5.0)
    t = np.array([0.5, 20.0, 100.0, 700.0])
    renewals = r * t / 2 - (1 - np.exp(-2 * r * t)) / 4
    np.testing.assert_allclose(rep.cost(t) - 5.0, 3.0 * renewals, rtol=1e-5)
    np.testing.assert_allclose(
        rep.cost_rate(t), (3.0 * renewals + 5.0) / t, rtol=1e-6
    )


def test_no_age_up_to_the_horizon_costs_less_than_the_worked_out_optimum():
    """The search stops where its failures so far show that nothing further
    out can cost less: here against every age. A narrow life's cost rate dips
    before each failure, so the least of the early dips is not the best."""
    narrow = GeneralizedRenewal.from_params(
        [4.6, 0.05], 0.1, kijima="i", dist=surv.LogNormal
    )
    for model, co in (
        (narrow, 30.0),
        (_gr(0.5, beta=4.0, kijima="i"), 5.0),
        (_gr(0.9, beta=3.0), 40.0),
        (ARI.from_params([100.0, 2.5], 0.6), 8.0),
    ):
        rep = Repairable(model)
        rep.set_repair_and_overhaul_costs(1.0, co)
        policy = rep.optimal_overhaul_policy()
        ages = np.linspace(1.0, 1300.0, 1500)
        assert np.all(rep.cost_rate(ages) >= policy.cost_rate * (1 - 1e-6))


def test_a_worked_out_optimum_costs_less_than_any_age_beside_it():
    for model in (_gr(0.5, kijima="i"), _gr(0.9, beta=5.0, kijima="i")):
        rep = Repairable(model)
        rep.set_repair_and_overhaul_costs(1.0, 5.0)
        policy = rep.optimal_overhaul_policy()
        beside = policy.interval * np.array([0.98, 0.99, 1.01, 1.02])
        assert np.all(rep.cost_rate(beside) > policy.cost_rate)
        # Half as far off costs a quarter as much: the minimum of a smooth
        # curve, and not the nearest of some ages.
        excess = rep.cost_rate(beside) - policy.cost_rate
        np.testing.assert_allclose(
            excess[[0, 3]] / excess[[1, 2]], 4, atol=0.4
        )


@pytest.mark.parametrize("unit", [1e-5, 1.0, 1e5])
@pytest.mark.parametrize(
    "baseline, params, best",
    [
        # Minimal repair of a power law, and one whose failures die out,
        # where the horizon is 15 times the median first failure, of those
        # of its units that fail at all.
        (CrowAMSAA, (100.0, 2.0), 100.0 * 5.0**0.5),
        (CoxLewis, (np.log(0.02), -0.01), None),
    ],
)
def test_an_intensity_s_search_goes_by_its_own_time_scale(
    unit, baseline, params, best
):
    first, second = params
    params = (
        [first * unit, second]
        if baseline is CrowAMSAA
        else [first - np.log(unit), second / unit]
    )
    rep = Repairable(ARI.from_params(params, 0.0, baseline=baseline))
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    if best is not None:
        found = rep.find_optimal_overhaul_interval()
        assert found == pytest.approx(best * unit, rel=1e-4)
        return
    # P(fail by t) = 1 - exp(-2 (1 - exp(-0.01 t))), half of its end's.
    half = np.log(1.0 - 0.5 * -np.expm1(-2.0))
    median = -100.0 * np.log1p(half / 2.0)
    with pytest.warns(UserWarning, match="still falling"):
        found = rep.find_optimal_overhaul_interval()
    assert found == pytest.approx(15.0 * median * unit, rel=1e-6)


def test_only_a_number_of_histories_asks_for_the_simulation():
    rep = Repairable(_gr(0.5, kijima="i"))
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    state = np.random.get_state()[1].copy()
    policy = rep.optimal_overhaul_policy()
    assert policy == rep.optimal_overhaul_policy(seed=3)
    np.testing.assert_array_equal(state, np.random.get_state()[1])
    simulated = rep.optimal_overhaul_policy(seed=3, mc_samples=1000)
    assert simulated != policy
    assert simulated.cost_rate == pytest.approx(policy.cost_rate, rel=0.02)
    # What is simulated is the model's own simulation, with that seed.
    enf = _gr(0.5, kijima="i").mcf([150.0], items=400, random_state=3)
    assert rep.cost(150.0, seed=3, mc_samples=400) == 5.0 + enf[0]


def test_infinitely_many_failures_have_no_best_overhaul():
    """Each life is a tenth shorter than the one before, so that infinitely
    many fit in any time with some chance: every interval costs infinitely
    much, and the refusal says what to ask instead."""
    rep = Repairable(
        GeneralizedOneRenewal.from_params(
            [100.0, 2.0], -0.1, dist=surv.Weibull
        )
    )
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    with pytest.warns(UserWarning, match="infinite"):
        assert rep.cost(50.0) == np.inf
    with pytest.raises(Refused, match="infinite however short") as error:
        rep.optimal_overhaul_policy()
    assert "optimal_failure_limit_policy" in str(error.value)
    may_refuse = rep.analysis_routes()["optimal_overhaul_policy"].may_refuse
    assert "optimal_failure_limit_policy" in may_refuse
    assert rep.optimal_failure_limit_policy(seed=1, mc_samples=50).cost_rate


def test_a_time_too_long_to_be_worked_out_says_to_simulate_it():
    class TooFar(type(_gr(0.5))):
        """A model whose expected failures are worked out to 400 only."""

        def mcf(self, x, *args, **kwargs):
            if kwargs.get("method") == "exact" and np.max(x) > 400.0:
                raise ValueError("The lifetime ... finer steps ...")
            return super().mcf(x, *args, **kwargs)

    model = _gr(1.0)
    model.__class__ = TooFar
    rep = Repairable(model)
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    with pytest.raises(NotImplementedError, match="give mc_samples="):
        rep.cost(500.0)
    assert "mc_samples=" in rep.analysis_routes()["cost"].may_refuse
    assert rep.cost(500.0, seed=1, mc_samples=200) > 5.0
    # The search is shortened to where it can be worked out.
    assert rep.find_optimal_overhaul_interval() == pytest.approx(
        100.0 * 5.0**0.5, rel=1e-4
    )


def test_requires_cif_or_mcf():
    class NoCounting:
        pass

    with pytest.raises(ValueError, match="cif|mcf"):
        Repairable(NoCounting())


def test_q1_expected_failures_matches_cumulative_hazard():
    """At q=1 the process is minimal repair, so E[N(t)] equals the baseline
    Weibull cumulative hazard ``(t/alpha)**beta``."""
    rep = Repairable(_gr(1.0, alpha=100.0, beta=2.0))
    t = np.array([50.0, 100.0, 150.0])
    enf = rep._expected_failures(t, seed=3, n_simulations=8000)
    expected = (t / 100.0) ** 2.0
    np.testing.assert_allclose(enf, expected, rtol=0.05)


def test_cost_and_cost_rate_contract():
    rep = Repairable(_gr(0.5))
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    assert isinstance(rep.cost(100.0, seed=1, mc_samples=300), float)
    assert isinstance(rep.cost_rate(100.0, seed=1, mc_samples=300), float)
    arr = rep.cost_rate(np.array([100.0, 200.0]), seed=1, mc_samples=300)
    assert isinstance(arr, np.ndarray) and arr.shape == (2,)


def test_optimal_interval_matches_analytic_at_q1():
    """For minimal repair (q=1) with a Weibull baseline the optimal overhaul
    interval has the closed form ``alpha * (co/(cr*(beta-1))) ** (1/beta)``;
    the simulated optimum must land near it."""
    alpha, beta, cr, co = 100.0, 2.0, 1.0, 5.0
    analytic = alpha * (co / (cr * (beta - 1.0))) ** (1.0 / beta)
    rep = Repairable(_gr(1.0, alpha=alpha, beta=beta))
    rep.set_repair_and_overhaul_costs(cr, co)
    interval = rep.find_optimal_overhaul_interval(
        seed=2, mc_samples=1200, max_interval=600.0
    )
    assert interval == pytest.approx(analytic, rel=0.12)


def test_default_horizon_finds_the_minimal_repair_optimum():
    """Near-minimal repair drives the simulated virtual age to where the
    baseline survival underflows; surpyval then ends those histories early and
    the simulated E[N(t)] stops growing. The search must not take that for a
    falling cost rate: it used to return its default horizon (1329) here."""
    alpha, beta, cr, co = 100.0, 2.0, 10.0, 50.0
    analytic = alpha * (co / (cr * (beta - 1.0))) ** (1.0 / beta)  # 223.6
    rep = Repairable(_gr(1.0, alpha=alpha, beta=beta, kijima="i"))
    rep.set_repair_and_overhaul_costs(cr, co)
    with warnings.catch_warnings():
        # Nothing may surface: neither surpyval's warnings about the stalled
        # attempts the search discarded, nor a "still falling" warning.
        warnings.simplefilter("error")
        policy = rep.optimal_overhaul_policy(seed=0, mc_samples=400)
    assert policy.interval == pytest.approx(analytic, rel=0.12)

    def exact_rate(t):
        return (cr * (t / alpha) ** beta + co) / t

    # The cost rate is flat near its minimum: the interval found costs
    # within 1% of the true optimum.
    assert exact_rate(policy.interval) == pytest.approx(
        exact_rate(analytic), rel=0.01
    )


class _CutShort:
    """A simulation-backed stand-in whose E[N(t)] is minimal repair of a
    Weibull(100, 2), but whose "simulator" is cut short beyond ``limit``
    (warning as surpyval does), so E[N(t)] stops growing there."""

    def __init__(self, limit, message):
        self.limit = limit
        self.message = message

    def mcf(self, t, items=1000, random_state=None):
        t = np.asarray(t, dtype=float)
        if t.max() > self.limit:
            warnings.warn(self.message)
        return (np.minimum(t, self.limit) / 100.0) ** 2.0


@pytest.mark.parametrize(
    "message",
    [
        "Some sequences produced a near-zero interarrival time (< tol) "
        "before reaching T, indicating a possible asymptote; they were "
        "terminated early at their last event.",
        "Some sequences reached max_events (10000) before T; increase "
        "max_events or check the model parameters.",
    ],
    ids=["stalled", "max events"],
)
def test_a_simulation_cut_short_shortens_the_search(message):
    """Beyond 600 the stand-in's E[N(t)] is flat, so over a horizon of 2000
    the cost rate would fall to the horizon. The search halves the horizon
    (2000, 1000, 500) until the simulation is no longer cut short, finds the
    true optimum, and drops the warnings of the attempts it discarded."""
    rep = Repairable(_CutShort(600.0, message))
    rep.set_repair_and_overhaul_costs(10.0, 50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        interval = rep.find_optimal_overhaul_interval(max_interval=2000.0)
    # 100 * sqrt(5), to the spacing of the search grid.
    assert interval == pytest.approx(100.0 * 5.0**0.5, rel=0.012)


def test_an_optimum_beyond_max_interval_warns():
    """A cost rate still falling at the horizon is not an optimum: the
    horizon is returned with a warning to search further."""
    rep = Repairable(_CutShort(np.inf, "unused"))
    rep.set_repair_and_overhaul_costs(10.0, 50_000.0)  # optimum 7071
    with pytest.warns(UserWarning, match="Raise max_interval"):
        interval = rep.find_optimal_overhaul_interval(max_interval=2000.0)
    assert interval == 2000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        interval = rep.find_optimal_overhaul_interval(max_interval=20_000.0)
    assert interval == pytest.approx(100.0 * 5000.0**0.5, rel=0.012)


def test_an_optimum_beyond_the_horizon_warns():
    """With overhauls 1000 times dearer than repairs, the minimal-repair
    optimum (3162) lies beyond the default horizon (15 times the mean,
    1329.34). The search returns at most the horizon and warns, once, that
    the cost rate is still falling there, rather than returning a false
    optimum. A simulator that cannot resolve failures that far makes it
    shorten the horizon first, to where the baseline survival is 1e-10, and
    say so."""
    rep = Repairable(_gr(1.0, kijima="i"))
    rep.set_repair_and_overhaul_costs(1.0, 1000.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        interval = rep.find_optimal_overhaul_interval(seed=0, mc_samples=200)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 1
    assert "still falling at the search horizon" in messages[0]
    if "shortened from 1329.34" in messages[0]:
        assert interval == pytest.approx(100.0 * np.log(1e10) ** 0.5)
    else:
        assert "Raise max_interval" in messages[0]
        assert interval == pytest.approx(15.0 * 100.0 * np.sqrt(np.pi) / 2)


def test_stalls_the_search_cannot_avoid_are_reported():
    """When the simulation is cut short at every horizon the search tries
    (as it can be for q > 1, where the virtual age outruns the real age),
    the simulator's warning must reach the caller, not be
    swallowed with those of the discarded attempts."""
    rep = Repairable(
        _CutShort(
            1e-9,
            "Some sequences produced a near-zero interarrival time (< tol) "
            "before reaching T; they were ended early at their last event.",
        )
    )
    rep.set_repair_and_overhaul_costs(10.0, 50.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep.find_optimal_overhaul_interval(max_interval=2000.0)
    messages = [str(w.message) for w in caught]
    assert any("near-zero interarrival time" in m for m in messages)


def test_repairs_that_age_the_unit_bring_the_overhaul_forward():
    """With q > 1 each repair leaves the unit older than before the
    failure, so it wears out faster than under minimal repair and should be
    overhauled sooner than minimal repair's optimum, 100 * sqrt(5)."""
    rep = Repairable(_gr(1.5, kijima="i"))
    rep.set_repair_and_overhaul_costs(10.0, 50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the simulator may report stalls
        interval = rep.find_optimal_overhaul_interval(seed=0, mc_samples=100)
    assert 100.0 < interval < 100.0 * 5.0**0.5


def test_reproducible_with_seed():
    # Kijima I (the optimum, near 314, lies inside the horizon).
    rep = Repairable(_gr(0.5, kijima="i"))
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    p1 = rep.optimal_overhaul_policy(
        seed=7, mc_samples=400, max_interval=600.0
    )
    p2 = rep.optimal_overhaul_policy(
        seed=7, mc_samples=400, max_interval=600.0
    )
    assert p1.interval == p2.interval
    assert p1.cost_rate == p2.cost_rate


def test_costs_required_and_ordered():
    rep = Repairable(_gr(0.5))
    with pytest.raises(ValueError, match="costs not set"):
        rep.find_optimal_overhaul_interval(seed=1, mc_samples=200)
    with pytest.raises(ValueError, match="less than"):
        rep.set_repair_and_overhaul_costs(5.0, 1.0)


# -- Replace-at-N-th-failure policy ---------------------------------------


def test_minimal_repair_time_to_nth_failure_closed_form():
    # T_1 is just the baseline mean: alpha * Gamma(1 + 1/beta).
    from scipy.special import gamma

    assert minimal_repair_time_to_nth_failure(100.0, 2.0, 1) == pytest.approx(
        100.0 * gamma(1.5)
    )
    # A monotone increasing sequence.
    ts = [
        minimal_repair_time_to_nth_failure(100.0, 2.0, n) for n in range(1, 6)
    ]
    assert all(a < b for a, b in zip(ts, ts[1:]))
    with pytest.raises(ValueError):
        minimal_repair_time_to_nth_failure(100.0, 2.0, 0)


def test_expected_time_to_nth_failure_matches_closed_form_at_q1():
    rep = Repairable(_gr(1.0, alpha=100.0, beta=2.0))
    for n in (3, 6):
        sim = rep.expected_time_to_nth_failure(n, seed=1, mc_samples=5000)
        exact = minimal_repair_time_to_nth_failure(100.0, 2.0, n)
        assert sim == pytest.approx(exact, rel=0.05)


def test_expected_time_to_nth_failure_analytic_is_the_closed_form():
    # A Crow-AMSAA process is power-law minimal repair (#402).
    analytic = Repairable(CrowAMSAA.from_params([0.5, 1.6]))
    assert analytic.expected_time_to_nth_failure(3) == pytest.approx(
        minimal_repair_time_to_nth_failure(0.5, 1.6, 3), rel=1e-12
    )


def test_expected_time_to_nth_failure_validation():
    rep = Repairable(_gr(0.5))
    with pytest.raises(ValueError, match="positive"):
        rep.expected_time_to_nth_failure(0, seed=1, mc_samples=200)


def test_optimal_failure_limit_policy():
    rep = Repairable(_gr(0.4, kijima="i"))
    rep.set_repair_and_overhaul_costs(1.0, 5.0)
    policy = rep.optimal_failure_limit_policy(
        seed=3, mc_samples=1200, max_failures=25
    )
    assert isinstance(policy, FailureLimitPolicy)
    assert policy.failure_count >= 1
    assert policy.cost_rate > 0
    # Reproducible for a fixed seed.
    again = rep.optimal_failure_limit_policy(
        seed=3, mc_samples=1200, max_failures=25
    )
    assert policy == again


def test_failure_limit_costs_required():
    rep = Repairable(_gr(0.5))
    with pytest.raises(ValueError, match="costs not set"):
        rep.find_optimal_replacement_failure_count(seed=1, mc_samples=200)


def test_the_simulations_seed_goes_by_random_state():
    """surpyval 0.21 renamed the simulations' ``seed`` to ``random_state``,
    and 0.22 removed ``seed``: the seed goes by the new name, so nothing
    warns, and it reaches the model."""
    rep = Repairable(_gr(0.5))
    rep.set_repair_and_overhaul_costs(1.0, 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        rep.cost([50.0, 150.0], seed=3, mc_samples=100)
        rep.expected_time_to_nth_failure(2, seed=3, mc_samples=100)

    class Recording:
        """A model that records the random_state its simulations get."""

        def __init__(self):
            self.seen = []

        def mcf(self, x, items=1000, random_state=None):
            self.seen.append(("mcf", random_state))
            return np.asarray(x, dtype=float) / 100.0

        def count_terminated_simulation(
            self, events, items=1000, random_state=None
        ):
            self.seen.append(("count", random_state))
            return GeneralizedRenewal.from_params(
                [100.0, 2.0], 0.5, kijima="ii", dist=surv.Weibull
            ).count_terminated_simulation(events, items=items)

    model = Recording()
    rep = Repairable(model)
    rep.set_repair_and_overhaul_costs(1.0, 10.0)
    rep.cost([50.0], seed=7, mc_samples=50)
    rep.expected_time_to_nth_failure(1, seed=7, mc_samples=50)
    assert ("mcf", 7) in model.seen and ("count", 7) in model.seen


def test_the_time_to_a_failure_that_may_never_come_is_refused():
    # Each repair takes some of a falling intensity away, and once it has
    # taken all of it the unit never fails again: surpyval refuses to
    # simulate it to a number of failures, and its reason is passed on,
    # with what to ask instead.
    unit = Repairable(ARI.from_params([100.0, 0.7], 0.5))
    unit.set_repair_and_overhaul_costs(1.0, 10.0)
    routes = unit.analysis_routes()
    for name, ask in (
        ("expected_time_to_nth_failure", {"n": 3}),
        ("find_optimal_replacement_failure_count", {}),
        ("optimal_failure_limit_policy", {}),
    ):
        with pytest.raises(Refused, match="stop failing for good") as error:
            getattr(unit, name)(seed=1, mc_samples=20, **ask)
        assert "Ask for optimal_overhaul_policy" in str(error.value)
        assert "overhaul policy instead" in routes[name].may_refuse
    assert unit.cost_rate(200.0, seed=1, mc_samples=200) > 0
