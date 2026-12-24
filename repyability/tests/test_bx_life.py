"""Tests for inverse-reliability queries: time_to_reliability and bx_life.

Validated against the closed-form Weibull B_X life,
``bx = alpha * (-ln(1 - x/100)) ** (1/beta)``.
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import FaultTree, Network, PhasedMission
from repyability.rbd._measures import Level, first_times
from repyability.rbd.non_repairable_rbd import NonRepairableRBD

FEP = surv.FixedEventProbability


def _weibull_bx(alpha, beta, x):
    return alpha * (-np.log(1.0 - x / 100.0)) ** (1.0 / beta)


def _single_weibull(alpha=100.0, beta=2.0):
    return NonRepairableRBD(
        [("s", 1), (1, "t")], {1: surv.Weibull.from_params([alpha, beta])}
    )


def test_bx_life_matches_weibull_closed_form():
    rbd = _single_weibull(100.0, 2.0)
    for x in (1.0, 10.0, 50.0, 90.0):
        assert rbd.bx_life(x) == pytest.approx(_weibull_bx(100.0, 2.0, x))


def test_time_to_reliability_is_inverse_of_sf():
    rbd = _single_weibull(80.0, 1.5)
    for target in (0.99, 0.9, 0.5, 0.2):
        t = rbd.time_to_reliability(target)
        assert float(rbd.sf(t)) == pytest.approx(target)


def test_bx_life_equals_time_to_reliability():
    rbd = _single_weibull()
    assert rbd.bx_life(10) == pytest.approx(rbd.time_to_reliability(0.9))


def test_series_solution_satisfies_sf():
    rbd = NonRepairableRBD(
        [("s", 1), (1, 2), (2, "t")],
        {
            1: surv.Weibull.from_params([100, 2]),
            2: surv.Weibull.from_params([50, 1.5]),
        },
    )
    t = rbd.time_to_reliability(0.9)
    assert float(rbd.sf(t)) == pytest.approx(0.9)


def test_conditioning_flows_through():
    # Forcing node 2 perfectly reliable reduces the series system to node 1,
    # so the B10 life equals node 1's own B10 life.
    rbd = NonRepairableRBD(
        [("s", 1), (1, 2), (2, "t")],
        {
            1: surv.Weibull.from_params([100, 2]),
            2: surv.Weibull.from_params([50, 1.5]),
        },
    )
    assert rbd.bx_life(10, working_nodes=[2]) == pytest.approx(
        _weibull_bx(100, 2, 10)
    )


def test_fixed_rbd_raises():
    rbd = NonRepairableRBD(
        [("s", "A"), ("A", "t")], {"A": FEP.from_params(0.2)}
    )
    with pytest.raises(ValueError, match="does not vary with time"):
        rbd.time_to_reliability(0.9)


def test_invalid_target_and_percentage_raise():
    rbd = _single_weibull()
    for bad in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="target reliability"):
            rbd.time_to_reliability(bad)
    for bad in (0.0, 100.0, 150.0):
        with pytest.raises(ValueError, match="percentage"):
            rbd.bx_life(bad)


def test_unreachable_target_raises():
    # A fixed node in series caps system reliability at 0.8, so R = 0.9 is
    # never reached.
    rbd = NonRepairableRBD(
        [("s", 1), (1, 2), (2, "t")],
        {1: FEP.from_params(0.2), 2: surv.Weibull.from_params([100, 2])},
    )
    with pytest.raises(ValueError, match="never reached"):
        rbd.time_to_reliability(0.9)


# -- each end to its own digits, and the first time at a level --------------

SHARES = [1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.5, 0.9, 1 - 1e-9]


def trees_and_networks(model):
    """The tree and the network of one unit, and of two in parallel."""
    both = {"a": model, "b": model}
    links = {name: ("s", "t", model) for name in "ab"}
    return [
        (1, FaultTree({"top": ("or", ["a"])}, {"a": model})),
        (1, Network({"a": links["a"]}, "s", "t")),
        (2, FaultTree({"top": ("and", ["a", "b"])}, both)),
        (2, Network(links, "s", "t")),
    ]


def diagrams(model):
    """The diagram of one unit, and of two in parallel."""
    pair = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
    return [
        (1, NonRepairableRBD([("s", "a"), ("a", "t")], {"a": model})),
        (2, NonRepairableRBD(pair, {"a": model, "b": model})),
    ]


@pytest.mark.parametrize("share", SHARES)
def test_the_time_by_which_a_share_has_failed_keeps_its_digits(share):
    # Of n alike units in parallel share = F(t)**n, and what is left 1 -
    # F(t)**n, with F(t) = 1 - exp(-(t / 1000)**1.5).
    unit = surv.Weibull.from_params([1000.0, 1.5])

    def by(failed, left, n):
        hazard = (
            -math.log1p(-(failed ** (1 / n)))
            if failed <= 0.5
            else -math.log(-math.expm1(math.log1p(-left) / n))
        )
        return pytest.approx(1000.0 * hazard ** (1 / 1.5), rel=1e-12, abs=0)

    percent, left = 100.0 * share, 1.0 - share
    for n, system in diagrams(unit) + trees_and_networks(unit):
        assert system.time_to_reliability(left) == by(1.0 - left, left, n)
        assert system.bx_life(percent) == by(
            percent / 100.0, (100.0 - percent) / 100.0, n
        )
        if hasattr(system, "qf"):
            assert system.qf(share) == by(share, left, n)


def test_a_tiny_share_from_an_age_and_over_draws():
    # Exponential units forget their age: -ln(1 - share) / rate from now.
    unit = surv.Exponential.from_params([1e-3])
    diagram = diagrams(unit)[0][1]
    tree, network = [system for _, system in trees_and_networks(unit)[:2]]
    right = -math.log1p(-1e-11) / 1e-3
    assert diagram.bx_life(1e-9, state={"a": 0.0}) == pytest.approx(
        right, rel=1e-13, abs=0
    )
    faster = surv.Exponential.from_params([4e-3])
    for system in (diagram, tree, network):
        result = system.bx_life_uncertainty(
            [1e-9, 50.0], {"a": [faster]}, n_draws=2, seed=1
        )
        rights = np.array([right, math.log(2.0) / 1e-3])
        np.testing.assert_allclose(result.nominal, rights, rtol=1e-13)
        np.testing.assert_allclose(
            result.samples, [rights / 4, rights / 4], rtol=1e-13
        )


def test_a_mission_s_tiny_share():
    # A unit of rate 0.001 flown for 100 hours, and then two of them: a
    # share fails by -ln(1 - share) / 0.001, or half of what is left later.
    unit = surv.Exponential.from_params([1e-3])
    one = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    two = NonRepairableRBD(
        [("s", "a"), ("a", "b"), ("b", "t")], {"a": unit, "b": unit}
    )
    mission = PhasedMission([("out", 100.0, one), ("back", 100.0, two)])
    for share in (1e-12, 1e-9, 1e-3):
        right = -math.log1p(-share) / 1e-3
        assert mission.bx_life(100 * share) == pytest.approx(
            right, rel=1e-13, abs=0
        )
    # b, new in the second phase, has flown the first as well.
    assert mission.sf() == pytest.approx(math.exp(-0.4))
    assert mission.bx_life(20) == pytest.approx(
        1000 * -math.log(0.8) / 2, rel=1e-12
    )


@pytest.mark.parametrize("which", [0, 1])
def test_the_time_to_a_step_is_the_step(which):
    # Ten failures at 1, 2, ... 10: a tenth have failed by the first, though
    # what is left is rounded (0.7999999999999999 at the second).
    fit = surv.KaplanMeier.fit(np.arange(1.0, 11.0))
    system = trees_and_networks(fit)[which][1]
    for k in range(1, 10):
        assert system.bx_life(10 * k) == pytest.approx(k, rel=1e-13)
        assert system.time_to_reliability(1 - k / 10) == pytest.approx(k)
        assert system.bx_life(10 * k - 5) == pytest.approx(k, rel=1e-13)
    by = system.bx_life([10, 15, 90])
    np.testing.assert_allclose(by, [1, 2, 9])
    # A time is the first at which they have failed, not the last before.
    np.testing.assert_allclose(system.ff(by), [0.1, 0.2, 0.9])


def test_the_first_time_at_a_level_that_lasts():
    # Half of the units fail between 10 and 20, evenly, and the rest never:
    # from 20 on half are left for good.
    unit = surv.Uniform.from_params([10.0, 20.0], lfp_p=0.5)
    rbd = NonRepairableRBD([("s", "a"), ("a", "t")], {"a": unit})
    assert rbd.bx_life(50) == pytest.approx(20.0, rel=1e-13)
    assert rbd.time_to_reliability(0.5) == pytest.approx(20.0, rel=1e-13)
    assert rbd.qf(0.5) == pytest.approx(20.0, rel=1e-13)
    # A life of just 30 h: every share has failed by then, and none before.
    fixed = NonRepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": surv.ExactEventTime.from_params([30.0])},
    )
    by = fixed.bx_life([1e-10, 10, 99])
    np.testing.assert_allclose(by, 30.0, rtol=1e-13)
    np.testing.assert_array_equal(fixed.ff(by), 1.0)


def test_the_ends_of_a_quantile():
    rbd = NonRepairableRBD(
        [("s", "a"), ("a", "t")],
        {"a": surv.Weibull.from_params([100.0, 2.0], f0=0.1)},
    )
    assert rbd.qf(0.0) == 0.0 and rbd.qf(0.1) == 0.0
    assert rbd.qf(1.0) == math.inf
    inner = 100.0 * math.sqrt(-math.log(0.5 / 0.9))
    np.testing.assert_allclose(
        rbd.qf([[0.0, 0.5], [0.05, 1.0]]), [[0.0, inner], [0.0, math.inf]]
    )
    assert rbd.time_to_reliability(0.9) == 0.0
    with pytest.raises(ValueError, match="exceeds the system reliability"):
        rbd.bx_life(5)


def test_an_upper_bound_has_to_reach_the_level():
    rbd = _single_weibull(100.0, 2.0)
    right = _weibull_bx(100.0, 2.0, 10.0)
    for bound in (33.0, 1e6):
        assert rbd.bx_life(10, bound) == pytest.approx(right, rel=1e-13)
    with pytest.raises(ValueError, match="upper_bound=30, where.*0.913931"):
        rbd.time_to_reliability(0.9, upper_bound=30.0)
    for bound in (0.0, -1.0, math.inf):
        with pytest.raises(ValueError, match="upper_bound must be a time"):
            rbd.time_to_reliability(0.9, upper_bound=bound)


def test_a_life_is_asked_for_no_time_long_past_the_level():
    # So late as 1e300 a life can take seconds to say how many have failed (a
    # joint model's did): it is asked only where the level may never come.
    life = surv.Weibull.from_params([1000.0, 1.5])
    latest = []

    def noted(function):
        def ask(t):
            latest.append(np.max(t, initial=0.0))
            return function(t)

        return ask

    level = Level(np.array([0.9, 1e-9]), np.array([0.1, 1.0 - 1e-9]))
    found = first_times(noted(life.sf), noted(life.ff), level)
    np.testing.assert_allclose(found, life.qf(level.fails), rtol=1e-6)
    assert max(latest) < 1e5
    # Three in ten ever fail; and a level that is far off is still found.
    some = surv.Weibull.from_params([1000.0, 1.5], lfp_p=0.3)
    level = Level(np.array([0.9, 0.5]), np.array([0.1, 0.5]))
    found = first_times(some.sf, some.ff, level)
    assert np.isfinite(found[0]) and found[1] == np.inf
    life = surv.Weibull.from_params([1e40, 1.5])
    found = first_times(life.sf, life.ff, level)
    np.testing.assert_allclose(found, life.qf(level.fails), rtol=1e-9)
