"""A surpyval model with a hazard ratio (``hr``: its hazard ``hr`` times
its distribution's, its survival ``R(t) ** hr``) as a life.

RePyability's closed forms read a life's parameters through
``_model_utils.life_parameters``, which folds the ratio in where it is a
parameter (an Exponential's rate times it, a Weibull's scale times its
``-1 / beta``-th power) and leaves any other model with one to the general
route. Each site is checked against the same life written without a ratio
(to the bit where the fold is exact) and against a value worked out from
the base model's own ``sf`` raised to the ratio, or by hand.
"""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy import integrate, special

from repyability import (
    FaultTree,
    NonRepairable,
    RepairableRBD,
    StandbyModel,
)
from repyability.maintenance import scheduled_replacement
from repyability.rbd import _minimal_cycle
from repyability.rbd._event_loop import _aged_life
from repyability.rbd._model_utils import (
    failure_time_scale,
    hazard_ratio,
    life_parameters,
    never_fails,
)
from repyability.rbd.non_repairable_rbd import NonRepairableRBD
from repyability.stress_strength import stress_strength
from repyability.tests.test_simulation_engines import identical

#: A Weibull with a hazard ratio of 4: the life of a Weibull(500, 2),
#: since 1000 * 4 ** -0.5 is 500 exactly.
RATIO = 4.0
WEIBULL = surv.Weibull.from_params([1000.0, 2.0], hr=RATIO)
BASE = surv.Weibull.from_params([1000.0, 2.0])
SAME = surv.Weibull.from_params([500.0, 2.0])
#: An Exponential with a hazard ratio of 3, the life of an
#: Exponential(3 * 0.01).
EXPONENTIAL = surv.Exponential.from_params([0.01], hr=3.0)
SAME_EXPONENTIAL = surv.Exponential.from_params([3.0 * 0.01])
#: A LogNormal with a hazard ratio: no parameter of its own folds it in.
LOGNORMAL = surv.LogNormal.from_params([5.0, 1.0], hr=3.0)
LOGNORMAL_BASE = surv.LogNormal.from_params([5.0, 1.0])
REPAIR = surv.Exponential.from_params([0.1])

AGES = [0.0, 1e-3, 300.0, 2000.0]
UNIFORMS = [1e-12, 0.1, 0.5, 0.999999]


def after(base, ratio, age, x):
    """``S(age + x) / S(age)`` for the life whose survival is ``base``'s
    to the power ``ratio``."""
    s = np.asarray(base.sf(np.array([age, age + x])), dtype=float)
    return float((s[1] / s[0]) ** ratio)


# -- the parameters ----------------------------------------------------------


def test_the_ratio_is_folded_into_a_weibull_s_scale_and_an_exponential():
    assert hazard_ratio(WEIBULL) == RATIO
    assert hazard_ratio(SAME) == 1.0
    assert hazard_ratio("a name") == 1.0
    assert life_parameters(WEIBULL) == ("Weibull", (500.0, 2.0))
    assert life_parameters(WEIBULL) == life_parameters(SAME)
    assert life_parameters(EXPONENTIAL) == life_parameters(SAME_EXPONENTIAL)
    # Each is the life R(t) ** hr of its base model's own sf.
    t = np.array([10.0, 300.0, 1000.0, 3000.0])
    folded = surv.Weibull.from_params(list(life_parameters(WEIBULL)[1]))
    np.testing.assert_allclose(folded.sf(t), BASE.sf(t) ** RATIO, rtol=1e-13)
    np.testing.assert_allclose(folded.sf(t), WEIBULL.sf(t), rtol=1e-13)
    rate = life_parameters(EXPONENTIAL)[1][0]
    base = surv.Exponential.from_params([0.01])
    np.testing.assert_allclose(np.exp(-rate * t), base.sf(t) ** 3, rtol=1e-13)


def test_a_ratio_with_no_parameter_of_its_own_has_no_plain_parameters():
    assert life_parameters(LOGNORMAL) is None
    assert life_parameters(LOGNORMAL_BASE) == ("LogNormal", (5.0, 1.0))
    # Nor with a share that never fails, whatever the ratio.
    lfp = surv.Weibull.from_params([1000.0, 2.0], hr=RATIO, lfp_p=0.5)
    assert life_parameters(lfp) is None


def test_the_typical_failure_time_of_units_that_fail_keeps_the_ratio():
    # A limited failure population's units that fail: the Weibull with
    # the ratio, the mean of a Weibull(500, 2).
    lfp = surv.Weibull.from_params([1000.0, 2.0], hr=RATIO, lfp_p=0.5)
    alike = surv.Weibull.from_params([500.0, 2.0], lfp_p=0.5)
    assert failure_time_scale(lfp) == pytest.approx(
        500.0 * math.gamma(1.5), rel=1e-12
    )
    assert failure_time_scale(lfp) == pytest.approx(
        failure_time_scale(alike), rel=1e-12
    )


def test_two_models_differing_only_in_their_ratio_are_not_the_same():
    assert not NonRepairableRBD._same_model(WEIBULL, BASE)
    assert NonRepairableRBD._same_model(
        WEIBULL, surv.Weibull.from_params([1000.0, 2.0], hr=RATIO)
    )


# -- a life left at an age ---------------------------------------------------


@pytest.mark.parametrize("age", AGES)
@pytest.mark.parametrize("u", UNIFORMS)
def test_a_weibull_s_life_left_keeps_its_ratio(age, u):
    left = _aged_life(WEIBULL, age, u)
    assert left == _aged_life(SAME, age, u)
    assert after(BASE, RATIO, age, left) == pytest.approx(u, rel=1e-9)
    if age == 0.0:
        assert left == pytest.approx(float(WEIBULL.isf(u)), rel=1e-13)


@pytest.mark.parametrize("age", AGES)
@pytest.mark.parametrize("u", UNIFORMS)
def test_an_exponential_s_life_left_keeps_its_ratio(age, u):
    left = _aged_life(EXPONENTIAL, age, u)
    assert left == _aged_life(SAME_EXPONENTIAL, age, u)
    assert left == pytest.approx(-math.log(u) / 0.03, rel=1e-14)


@pytest.mark.parametrize(
    "model, base, ratio",
    [
        (LOGNORMAL, LOGNORMAL_BASE, 3.0),
        (
            surv.Gamma.from_params([2.0, 0.01], hr=0.5),
            surv.Gamma.from_params([2.0, 0.01]),
            0.5,
        ),
        (
            surv.Weibull.from_params([1000.0, 2.0], hr=RATIO, lfp_p=0.7),
            surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.7),
            RATIO,
        ),
    ],
)
@pytest.mark.parametrize("age", [0.0, 100.0, 300.0])
def test_any_other_life_left_keeps_its_ratio(model, base, ratio, age):
    # By surpyval's conditional_gaps, which takes the ratio from 0.34 on
    # (SurPyval #1904): the gap of the base model at u ** (1 / ratio).
    for u in (0.1, 0.5, 0.9):
        left = _aged_life(model, age, u)
        assert after(base, ratio, age, left) == pytest.approx(u, rel=1e-8)
        if age == 0.0:
            assert left == pytest.approx(float(model.isf(u)), rel=1e-8)


def test_a_life_left_at_a_ratio_whose_power_is_next_to_nothing():
    # The survival of a Gamma of shape 2, ((1 + x) exp(-x)) ** 0.01 with x a
    # hundredth of the time, falls to u where x is -100 log(u) + log(1 + x):
    # there u ** 100 rounds to 0 (SurPyval #1910).
    model, u = surv.Gamma.from_params([2.0, 0.01], hr=0.01), 5e-4
    x = 0.0
    for _ in range(50):
        x = math.log1p(x) - 100.0 * math.log(u)
    assert _aged_life(model, 0.0, u) == pytest.approx(100.0 * x, rel=1e-12)
    assert float(model.isf(u)) == pytest.approx(100.0 * x, rel=1e-12)
    # At an age, (1 + x) exp(-x) has fallen from what it was there.
    x = age = 3.0
    for _ in range(50):
        x = math.log1p(x) - 100.0 * math.log(u) + age - math.log1p(age)
    left = 100.0 * (x - age)
    assert _aged_life(model, 300.0, u) == pytest.approx(left, rel=1e-12)


def test_a_lognormal_with_a_ratio_minimally_repaired_fails_at_its_hazard():
    # Minimal repair in no time: the failures by 300 are Poisson, with
    # mean the cumulative hazard, 3 times the base model's. Each life
    # after the first is drawn at the unit's age (_aged_life).
    rbd = RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": LOGNORMAL,
                "repairability": "instant",
                "repair": {"model": "kijima1", "q": 1.0},
            }
        },
    )
    expected = -3.0 * math.log(float(LOGNORMAL_BASE.sf(300.0)))
    assert rbd.expected_failures(300.0) == pytest.approx(expected, rel=1e-9)
    n = 4000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run = rbd.availability(
            t_simulation=300.0,
            mc_samples=n,
            seed=11,
            control_variate=False,
            engine="python",
        )
    # Its failures over every simulation.
    assert float(run.system_failures) / n == pytest.approx(
        expected, abs=4.0 * math.sqrt(expected / n)
    )


# -- the closed forms --------------------------------------------------------


def test_a_weibull_s_power_law_keeps_its_ratio():
    assert _minimal_cycle.power_law(WEIBULL) == (500.0, 2.0)
    assert _minimal_cycle.power_law(WEIBULL) == _minimal_cycle.power_law(SAME)
    assert _minimal_cycle.power_law(EXPONENTIAL) == _minimal_cycle.power_law(
        SAME_EXPONENTIAL
    )
    assert _minimal_cycle.power_law(LOGNORMAL) is None


def minimally_repaired(life):
    return RepairableRBD(
        [("s", "a"), ("a", "t")],
        {
            "a": {
                "reliability": life,
                "repairability": REPAIR,
                "repair": {"model": "kijima1", "q": 1.0},
                "replace_after": 3,
            }
        },
    )


def test_a_minimally_repaired_weibull_replaced_at_its_third_failure():
    # The third failure of the power law (t / 500) ** 2 comes at
    # E[T_3] = 500 Gamma(3.5) / Gamma(3), each failure repaired in 10 on
    # average.
    up = 500.0 * math.exp(special.gammaln(3.5) - special.gammaln(3.0))
    value = minimally_repaired(WEIBULL).mean_availability()
    assert value == pytest.approx(up / (up + 30.0), rel=1e-12)
    assert value == pytest.approx(
        minimally_repaired(SAME).mean_availability(), rel=1e-12
    )


def test_an_exponential_with_a_ratio_and_demands_on_it():
    # Its failures at rate 0.03, and those of demands at rate 0.5 that
    # each fail it with chance 0.1: a unit failing at 0.08, repaired at
    # 0.1.
    def one(life):
        return RepairableRBD(
            [("s", "a"), ("a", "t")],
            {
                "a": {
                    "reliability": life,
                    "repairability": REPAIR,
                    "demand": {"probability": 0.1, "rate": 0.5},
                }
            },
        )

    value = one(EXPONENTIAL).mean_availability()
    assert value == one(SAME_EXPONENTIAL).mean_availability()
    assert value == pytest.approx(0.1 / (0.1 + 0.03 + 0.05), rel=1e-12)


def test_a_weibull_strength_with_a_ratio():
    # One stress: 1 / (1 + (300 / 500) ** 2).
    stress = surv.Weibull.from_params([300.0, 2.0])
    found = stress_strength(WEIBULL, stress)
    assert found.method == "exact"
    assert found.reliability == stress_strength(SAME, stress).reliability
    assert found.reliability == pytest.approx(1.0 / 1.36, rel=1e-14)


def test_a_normal_strength_with_a_ratio_is_worked_out_numerically():
    # No closed form takes the ratio: R = the integral of the stress's
    # density times the strength's survival, its base's to the power 2.
    strength = surv.Normal.from_params([10.0, 2.0], hr=2.0)
    base = surv.Normal.from_params([10.0, 2.0])
    stress = surv.Normal.from_params([6.0, 1.0])
    found = stress_strength(strength, stress)
    assert found.method == "numerical"
    by_hand, _ = integrate.quad(
        lambda x: float(stress.df(x)) * float(base.sf(x)) ** 2,
        -10.0,
        30.0,
        epsabs=0.0,
        epsrel=1e-12,
        limit=200,
    )
    assert found.reliability == pytest.approx(by_hand, rel=1e-8)


def test_a_ratio_s_unit_beside_its_base_has_a_curve_of_its_own():
    # Identical components share one curve: a unit with the ratio is not
    # its base model's twin. Two units in parallel, each repaired in 10
    # on average, against the same lives written without the ratio, and
    # against the units' own curves, from one-node diagrams.
    def parallel(a, b):
        return RepairableRBD(
            [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
            {
                "a": {"reliability": a, "repairability": REPAIR},
                "b": {"reliability": b, "repairability": REPAIR},
            },
        )

    def alone(life):
        return RepairableRBD(
            [("s", "a"), ("a", "t")],
            {"a": {"reliability": life, "repairability": REPAIR}},
        ).point_availability(t)

    t = np.array([100.0, 600.0])
    value = parallel(WEIBULL, BASE).point_availability(t)
    np.testing.assert_allclose(
        value, parallel(SAME, BASE).point_availability(t), rtol=1e-12
    )
    np.testing.assert_allclose(
        value, 1.0 - (1.0 - alone(SAME)) * (1.0 - alone(BASE)), rtol=1e-12
    )


def test_a_standby_group_with_a_ratio_s_unit_and_its_base():
    # Two of three operating, the third a cold spare: the first unit is
    # not the others' twin.
    t = np.array([800.0, 2000.0])
    np.testing.assert_allclose(
        StandbyModel([WEIBULL, BASE, BASE], k=2).sf(t),
        StandbyModel([SAME, BASE, BASE], k=2).sf(t),
        rtol=1e-9,
    )


# -- the engines -------------------------------------------------------------


def with_ratios():
    return RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")],
        {
            "a": {
                "reliability": WEIBULL,
                "repairability": surv.Exponential.from_params([0.05], hr=2.0),
            },
            "b": {"reliability": LOGNORMAL, "repairability": REPAIR},
        },
    )


def test_the_engines_agree_on_lives_with_ratios():
    pytest.importorskip("numba")
    options = dict(
        t_simulation=2000.0, mc_samples=200, seed=3, control_variate=False
    )
    rbd = with_ratios()
    assert rbd.analysis_routes()["availability"].engine == "numba"
    identical(
        rbd.availability(engine="python", **options),
        rbd.availability(engine="numba", **options),
    )


def test_a_simulation_of_lives_with_ratios_agrees_with_the_exact_values():
    # Two units in parallel, each in its own renewal cycle: the
    # simulation's mean availability against the exact one.
    rbd = with_ratios()
    exact = rbd.mean_availability()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run = rbd.availability(
            t_simulation=200_000.0,
            mc_samples=40,
            seed=5,
            control_variate=False,
            engine="python",
        )
    # Its uptime over every simulation.
    simulated = float(run.system_uptime) / (40 * 200_000.0)
    assert simulated == pytest.approx(exact, abs=1e-3)


def test_the_routes_of_a_diagram_with_ratios_are_its_methods():
    from repyability.tests.test_analysis_routes import (
        REPAIRABLE_CALLS,
        behaves_as_reported,
    )

    rbd = with_ratios()
    report = rbd.analysis_routes()
    for method in (
        "mean_availability",
        "node_availability",
        "point_availability",
        "expected_failures",
        "mean_time_to_first_failure",
        "availability",
    ):
        behaves_as_reported(
            report[method], lambda: REPAIRABLE_CALLS[method](rbd)
        )


# -- the Open-PSA export -----------------------------------------------------


@pytest.mark.parametrize("tested", [False, True])
def test_a_life_with_a_ratio_is_exported_as_its_plain_life(tested):
    # The document of each tree is the one of the same lives written
    # without a ratio: the Weibull's scale 500, the Exponential's rate
    # 3 * 0.01 (in a GLM and a periodic test too).
    def tree(weibull, exponential):
        a = (
            {
                "reliability": exponential,
                "repairability": REPAIR,
                "inspection": {"interval": 50.0, "duration": 1.0},
            }
            if tested
            else exponential
        )
        b = (
            {"reliability": exponential, "repairability": REPAIR}
            if tested
            else weibull
        )
        return FaultTree({"top": ("or", ["a", "b"])}, {"a": a, "b": b})

    document = tree(WEIBULL, EXPONENTIAL).to_open_psa()
    assert document == tree(SAME, SAME_EXPONENTIAL).to_open_psa()
    again = FaultTree.from_open_psa(document, mission_time=100.0)
    t = np.array([10.0, 300.0])
    if not tested:
        np.testing.assert_allclose(
            again.top_event_probability(t),
            1.0 - BASE.sf(t) ** RATIO * np.exp(-0.03 * t),
            rtol=1e-13,
        )


def test_the_share_that_never_fails_is_to_the_power_of_the_ratio():
    # surpyval's hr is of the whole survival, the share that never fails
    # and the share that starts included.
    for lfp_p, f0, ratio in (
        (0.8, 0.0, 2.0),
        (0.8, 0.1, 0.5),
        (0.6, 0.0, 1.0),
    ):
        model = surv.Weibull.from_params(
            [100.0, 2.0], lfp_p=lfp_p, f0=f0, hr=ratio
        )
        right = (1.0 - lfp_p) ** ratio
        assert never_fails(model) == pytest.approx(right, rel=1e-12)
        assert model.sf(np.array([1e9]))[0] == pytest.approx(right, rel=1e-12)
    # The values that rest on it. By hand, F(t) = 1 - (1 - 0.8 F0(t)) ** 2:
    # nine units in ten fail by the age where 0.8 F0 is 1 - 0.1 ** 0.5.
    part = NonRepairable(
        surv.Weibull.from_params([100.0, 2.0], lfp_p=0.8, hr=2.0),
        surv.Exponential.from_params([0.5], lfp_p=0.7, hr=2.0),
    )
    part.set_costs_planned_and_unplanned(1.0, 5.0)
    age = 100.0 * math.sqrt(-math.log1p(-(1.0 - 0.1**0.5) / 0.8))
    window = part.failures(target_failure_probability=0.9).window
    assert window == pytest.approx(age, rel=1e-9)
    planned = scheduled_replacement(part, target_failure_probability=0.9)
    assert planned.interval == pytest.approx(age, rel=1e-9)
    # A unit ends up for good (0.2 ** 2) or down for good (0.3 ** 2 of its
    # failures).
    up, down = 0.2**2, 0.3**2
    assert part.mean_availability() == pytest.approx(
        up / (up + (1.0 - up) * down), rel=1e-12
    )
