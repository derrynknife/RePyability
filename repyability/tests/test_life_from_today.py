"""The mean life and the quantiles of a system some of whose components are
held working or failed, or are in a state now, and those of each draw of
uncertain lives: against closed forms, mpmath and the diagram of what is
left."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    BetaFactor,
    CCFGroup,
    MarkovComponent,
    NodeState,
    NonRepairableRBD,
    PerfectReliability,
    PerfectUnreliability,
    StandbyModel,
)
from repyability.utils.wrappers import conditional_failure

PARALLEL = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
SERIES = [("s", "a"), ("a", "b"), ("b", "t")]
RATE = 0.01
E = surv.Exponential.from_params([RATE])
WEIBULL = surv.Weibull.from_params([1000.0, 2.0])
FAILED = NodeState(alive=False)


def alone(model) -> NonRepairableRBD:
    return NonRepairableRBD([("s", "a"), ("a", "t")], {"a": model})


def pair(edges, a, b=None, **more) -> NonRepairableRBD:
    return NonRepairableRBD(
        edges, {"a": a, "b": a if b is None else b}, **more
    )


def left(scale, shape, age, p) -> float:
    """The time from ``age`` by which a share ``p`` of Weibull units that
    have lasted to it have failed, in 60-digit arithmetic."""
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(60):
        scale, shape, age, p = map(mpmath.mpf, (scale, shape, age, p))
        used = (age / scale) ** shape
        return float(scale * (used - mpmath.log1p(-p)) ** (1 / shape) - age)


def mean_left(scale, shape, age) -> float:
    """The mean of what is left of a Weibull life at ``age``."""
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(60):
        scale, shape, age = map(mpmath.mpf, (scale, shape, age))
        used = (age / scale) ** shape
        area = mpmath.gammainc(1 / shape, used) * mpmath.exp(used)
        return float(scale / shape * area)


# -- components held ----------------------------------------------------------


def test_a_failed_part_leaves_the_other():
    system = pair(PARALLEL, E, WEIBULL)
    assert system.mean(broken_nodes=["b"]) == pytest.approx(100.0, rel=1e-9)
    assert system.mean(broken_nodes="a") == pytest.approx(
        1000.0 * math.gamma(1.5), rel=1e-9
    )
    assert system.mean_time_to_failure(broken_nodes=["b"]) == system.mean(
        broken_nodes=["b"]
    )
    assert system.mean_residual_life(broken_nodes=["b"]) == system.mean(
        broken_nodes=["b"]
    )


def test_a_part_held_working_never_fails():
    assert pair(PARALLEL, E).mean(working_nodes=["a"]) == math.inf
    series = pair(SERIES, E, WEIBULL)
    assert series.mean(working_nodes=["b"]) == pytest.approx(100.0, rel=1e-9)
    assert series.mean(broken_nodes=["b"]) == 0.0
    assert series.qf(0.3, broken_nodes=["b"]) == 0.0


@pytest.mark.parametrize(
    "node",
    [
        StandbyModel([E, E]),
        pair(PARALLEL, E),
        surv.Weibull.from_params([1000.0, 0.5], f0=0.3),
        surv.Weibull.from_params([1000.0, 2.0], gamma=200.0),
        surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.7),
    ],
    ids=["standby", "nested", "dead on arrival", "offset", "never"],
)
def test_any_node_may_be_held(node):
    # As the diagram with a perfect part, or one that never works, in its
    # place; the other as it was, and as it is at an age.
    system = pair(PARALLEL, node, E)
    for held, sure in (
        ("working_nodes", PerfectReliability),
        ("broken_nodes", PerfectUnreliability),
    ):
        for edges in (PARALLEL, SERIES):
            system, other = pair(edges, node, E), pair(edges, sure, E)
            how = {held: ["a"]}
            assert system.mean(**how) == pytest.approx(other.mean(), rel=1e-12)
            assert system.mean_residual_life({"b": 50}, **how) == (
                pytest.approx(other.mean(), rel=1e-9)  # with no memory
            )
            assert system.sf_given_state(20, {"b": 50}, **how) == (
                pytest.approx(other.sf(20), rel=1e-12)
            )
    system = pair(PARALLEL, node, E)
    lasts = -math.log(0.9) / RATE
    assert system.remaining_life(
        0.9, {"b": 50}, broken_nodes=["a"]
    ) == pytest.approx(lasts, rel=1e-9)
    assert system.bx_life(
        10, state={"b": 50}, broken_nodes=["a"]
    ) == pytest.approx(lasts, rel=1e-9)


def test_dead_on_arrival_is_a_share_of_the_mean():
    # Of units that work now none is dead on arrival; of new ones a share.
    life = surv.Weibull.from_params([1000.0, 0.5], f0=0.3)
    both = pair(SERIES, life, PerfectReliability)
    assert both.mean() == pytest.approx(0.7 * 2000.0, rel=1e-9)
    assert both.mean_residual_life({"a": 0}) == pytest.approx(2000, rel=1e-9)
    assert both.mean_residual_life({"a": 1000}) == pytest.approx(
        2 * 1000 * (1 + 1), rel=1e-9
    )


def test_a_part_safe_until_an_age_at_an_age_before_and_after_it():
    life = surv.Weibull.from_params([1000.0, 2.0], gamma=500.0)
    system = alone(life)
    whole = 1000.0 * math.gamma(1.5)
    assert system.mean_residual_life({"a": 200}) == pytest.approx(
        300 + whole, rel=1e-9
    )
    assert system.mean_residual_life({"a": 800}) == pytest.approx(
        mean_left(1000, 2, 300), rel=1e-9
    )
    found = system.qf([1e-9, 0.5], state={"a": 200})
    expected = [300 + left(1000, 2, 0, p) for p in (1e-9, 0.5)]
    np.testing.assert_allclose(found, expected, rtol=1e-9)


def test_a_common_cause_group_beside_a_held_node():
    # A pair of rate L of which a tenth fails both, in parallel: from any
    # age (no memory) its mean is (2 - 1 / 1.9) / L.
    models = {"a": E, "b": E, "v": WEIBULL}
    system = NonRepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "v"), ("b", "v"), ("v", "t")],
        models,
        ccf_groups=[CCFGroup(["a", "b"], BetaFactor(0.1, basis="rate"))],
    )
    mean = (2 - 1 / 1.9) / RATE
    ages = {"a": 70, "b": 70}
    assert system.mean(working_nodes=["v"]) == pytest.approx(mean, rel=1e-9)
    assert system.mean_residual_life(
        ages, working_nodes=["v"]
    ) == pytest.approx(mean, rel=1e-9)
    p = np.array([1e-9, 1e-3, 0.5])
    np.testing.assert_allclose(
        system.qf(p, state=ages, working_nodes=["v"]),
        system.qf(p, working_nodes=["v"]),
        rtol=1e-6,
    )
    found = system.mean_uncertainty(
        {("a", "b"): [E]}, n_draws=2, seed=1, state=ages, working_nodes=["v"]
    )
    np.testing.assert_allclose(found.samples, mean, rtol=1e-9)
    with pytest.raises(NotImplementedError, match="group member"):
        system.mean(broken_nodes=["a"])


# -- from a state -------------------------------------------------------------


@pytest.mark.parametrize("shape", [0.4, 1.0, 3.0])
@pytest.mark.parametrize("age", [1.0, 700.0, 2000.0])
def test_the_quantiles_from_an_age(shape, age):
    system = alone(surv.Weibull.from_params([1000.0, shape]))
    p = np.array([1e-9, 1e-6, 0.01, 0.5, 0.9, 0.999999])
    right = [left(1000, shape, age, one) for one in p]
    found = system.qf(p, state={"a": age})
    np.testing.assert_allclose(found, right, rtol=1e-5)
    np.testing.assert_allclose(found[2:], right[2:], rtol=1e-11)
    np.testing.assert_allclose(
        system.remaining_life(1 - p[2:], {"a": age}), right[2:], rtol=1e-8
    )
    assert system.mean_residual_life({"a": age}) == pytest.approx(
        mean_left(1000, shape, age), rel=1e-9
    )


def test_a_tiny_share_of_a_redundant_system_at_an_age():
    # Each fails by then with the square root of the share, 1e-10.
    system = pair(PARALLEL, WEIBULL)
    assert system.qf(1e-20, state={"a": 700, "b": 700}) == pytest.approx(
        left(1000, 2, 700, 1e-10), rel=1e-4
    )
    # Young ones have next to no hazard behind them to round it off.
    assert system.qf(1e-28, state={"a": 1, "b": 1}) == pytest.approx(
        left(1000, 2, 1, 1e-14), rel=1e-6, abs=0.0
    )


def test_what_fails_by_then_keeps_its_digits():
    mpmath = pytest.importorskip("mpmath")
    life = surv.Weibull.from_params([1000.0, 2.0])
    x = np.array([1e-9, 1.0, 5000.0])
    for age in (10.0, 700.0, 3000.0, 30_000.0):
        with mpmath.workdps(60):
            used = [
                (mpmath.mpf(age + t) / 1000) ** 2
                - (mpmath.mpf(age) / 1000) ** 2
                for t in x[1:]
            ]
            right = [float(-mpmath.expm1(-u)) for u in used]
        np.testing.assert_allclose(
            conditional_failure(life, x, age)[1:], right, rtol=1e-11
        )
    # One that cannot be of that age has failed.
    never = surv.Uniform.from_params([0.0, 10.0])
    assert conditional_failure(never, 1.0, 20.0)[0] == 1.0


def test_a_mean_far_past_the_life_a_model_gives():
    # What is left at ten times the life is a millionth of the life long:
    # too short for the life's own quantiles to find.
    system = alone(surv.Weibull.from_params([1000.0, 6.0]))
    assert system.mean_residual_life({"a": 10_000}) == pytest.approx(
        mean_left(1000, 6, 10_000), rel=1e-6
    )


def test_a_time_that_rounding_blurs_is_warned_of():
    system = alone(surv.Weibull.from_params([1000.0, 12.0]))
    with pytest.warns(RuntimeWarning, match="rounding"):
        system.qf(1e-9, state={"a": 2000})
    with pytest.warns(RuntimeWarning, match="unit of time"):
        system.mean_residual_life({"a": 50_000})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        system.qf([1e-6, 0.5], state={"a": 1000})
        # An old part whose failure hardly matters blurs nothing.
        beside = pair(PARALLEL, E, surv.Weibull.from_params([1000.0, 12.0]))
        beside.mean_residual_life({"b": 50_000})
        beside.qf(0.5, state={"b": 50_000})


def test_a_start_that_may_fail_is_a_share_failed_now():
    system = alone(E)
    state = {"a": NodeState(age=30, start_probability=0.8)}
    assert system.qf(0.19, state=state) == 0.0
    # 0.2 + 0.8 (1 - exp(-t / 100)) = 0.3
    assert system.qf(0.3, state=state) == pytest.approx(
        -math.log(1 - 0.1 / 0.8) / RATE, rel=1e-9
    )
    assert system.qf(0.6, state=state) == pytest.approx(
        math.log(2) / RATE, rel=1e-9
    )
    assert system.mean_residual_life(state) == pytest.approx(80, rel=1e-9)


# -- quantiles of a life with no median, and short ones -----------------------


def test_the_quantiles_of_a_life_that_more_than_half_do_not_have():
    # 64% dead on arrival; and 70% never failing.
    dead = pair(SERIES, surv.Weibull.from_params([1000.0, 2.0], f0=0.4))
    assert dead.qf(0.5) == 0.0
    # 0.36 exp(-2 (t / 1000)^2) = 0.1
    assert dead.qf(0.9) == pytest.approx(
        1000 * math.sqrt(math.log(3.6) / 2), rel=1e-12
    )
    never = alone(surv.Weibull.from_params([1000.0, 2.0], lfp_p=0.3))
    assert never.qf(0.1) == pytest.approx(
        1000 * math.sqrt(-math.log1p(-1 / 3)), rel=1e-12
    )
    assert never.qf(1.0) == math.inf
    with pytest.raises(ValueError, match="0.5 have failed.*below 0.7"):
        never.qf([0.1, 0.5])


def test_a_markov_component_with_no_median():
    chain = MarkovComponent(
        ["up", "failed"],
        {("up", "failed"): 0.04},
        up=["up"],
        start={"up": 0.4, "failed": 0.6},
    )
    # 0.4 exp(-0.04 t) = 0.1
    assert chain.qf(0.9) == pytest.approx(math.log(4) / 0.04, rel=1e-9)
    assert chain.qf(0.5) == 0.0


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1.0, 1e6])
def test_a_b_life_does_not_depend_on_the_unit_of_time(unit):
    system = alone(surv.Weibull.from_params([1000.0 * unit, 0.4]))
    for x in (1e-3, 1.0, 50.0):
        right = unit * left(1000, 0.4, 0, x / 100)
        assert system.bx_life(x) == pytest.approx(right, rel=1e-10, abs=0)
        assert system.bx_life(x, upper_bound=1e5 * unit) == pytest.approx(
            right, rel=1e-10, abs=0
        )


# -- each draw of uncertain lives ---------------------------------------------


def rates(*of):
    return [surv.Exponential.from_params([rate]) for rate in of]


def test_each_draw_s_mean_and_b_life_with_a_part_failed():
    system = pair(PARALLEL, E)
    either = {("a", "b"): rates(0.01, 0.04)}
    how = dict(n_draws=40, seed=2, broken_nodes=["b"])
    mean = system.mean_uncertainty(either, **how)
    np.testing.assert_allclose(np.unique(mean.samples.round(6)), [25, 100])
    assert mean.nominal == pytest.approx(100.0, rel=1e-9)
    share = np.mean(mean.samples > 50)
    assert mean.mean == pytest.approx(25 + 75 * share, rel=1e-9)
    assert mean.std == pytest.approx(
        75 * math.sqrt(share * (1 - share) * 40 / 39), rel=1e-9
    )
    assert mean.interval(0.9) == pytest.approx((25, 100))
    # The B-lives are of the same draws.
    lives = system.bx_life_uncertainty([10, 50], either, **how)
    for column, x in zip(lives.samples.T, (0.1, 0.5)):
        np.testing.assert_allclose(
            column, -math.log(1 - x) * mean.samples, rtol=1e-9
        )
    np.testing.assert_allclose(
        lives.nominal, [-100 * math.log(0.9), 100 * math.log(2)], rtol=1e-9
    )


def test_each_draw_from_an_age_is_of_the_life_drawn():
    scales = (700.0, 1500.0)
    models = [surv.Weibull.from_params([scale, 2.0]) for scale in scales]
    how = dict(n_draws=30, seed=1, state={"a": 600})
    system = alone(WEIBULL)
    means = system.mean_uncertainty({"a": models}, **how)
    right = np.array([mean_left(scale, 2, 600) for scale in scales])
    np.testing.assert_allclose(np.unique(means.samples), right, rtol=1e-9)
    assert means.nominal == pytest.approx(mean_left(1000, 2, 600), rel=1e-9)
    of = np.searchsorted(right, means.samples - 1e-6 * means.samples)
    for name, asked in (
        ("bx_life_uncertainty", 10),
        ("time_to_reliability_uncertainty", 0.9),
    ):
        found = getattr(system, name)(asked, {"a": models}, **how)
        ages = np.array([left(scale, 2, 600, 0.1) for scale in scales])
        np.testing.assert_allclose(found.samples, ages[of], rtol=1e-9)
        assert found.nominal == pytest.approx(
            left(1000, 2, 600, 0.1), rel=1e-9
        )


def test_draws_in_which_some_never_fail_have_no_finite_mean():
    some = [E, surv.Exponential.from_params([RATE], lfp_p=0.9)]
    found = alone(E).mean_uncertainty(
        {"a": some}, n_draws=40, seed=0, state={"a": 10}
    )
    assert set(found.samples.round(6)) == {100.0, math.inf}
    assert found.interval(0.99) == (pytest.approx(100.0), math.inf)


def test_a_new_system_s_draws_are_as_they_were():
    fitted = surv.Weibull.fit(WEIBULL.qf(np.linspace(0.025, 0.975, 20)))
    system = pair(PARALLEL, fitted)
    how = dict(n_draws=8, seed=4)
    plain = system.mean_uncertainty(**how).samples
    for new in (
        system.mean_uncertainty(state={}, **how),
        system.mean_uncertainty(state={"a": 0}, **how),
    ):
        np.testing.assert_allclose(new.samples, plain, rtol=1e-9)


# -- what is refused ----------------------------------------------------------


def test_what_cannot_be_taken_is_refused_by_name():
    system = pair(PARALLEL, E, StandbyModel([E, E]))
    asks = [
        lambda **more: system.mean_residual_life(**more),
        lambda **more: system.sf_given_state(1.0, **more),
        lambda **more: system.remaining_life(0.5, **more),
        lambda **more: system.qf(0.5, **more),
        lambda **more: system.bx_life(10, **more),
        lambda **more: system.mean_uncertainty({"a": [E]}, **more),
        lambda **more: system.bx_life_uncertainty(10, {"a": [E]}, **more),
    ]
    for ask in asks:
        with pytest.raises(ValueError, match="'a' is given both a state"):
            ask(state={"a": 5}, broken_nodes=["a"])
        with pytest.raises(ValueError, match="'a' is given both a state"):
            ask(state={"a": FAILED}, working_nodes=["a"])
        with pytest.raises(ValueError, match="nowhere"):
            ask(state={"a": 5}, broken_nodes=["nowhere"])
        with pytest.raises(ValueError, match="'b'"):
            ask(state={"b": FAILED})
    with pytest.raises(ValueError, match="method='simulate'"):
        system.mean(method="simulate", seed=1, broken_nodes=["a"])


def test_a_unit_s_own_model_is_not_taken_as_certain_by_the_draws():
    state = {"a": NodeState(age=5, model=WEIBULL)}
    with pytest.raises(ValueError, match="'a' gives its unit a model"):
        alone(E).mean_uncertainty({"a": [E]}, state=state)
