"""The one way every class takes a slope (``repyability.rbd._slopes``): of
functions whose slopes are known, that rise as a high power, jump on the way
or at the very point, bend, end, or are followed by a grid of their own; and
of the systems that no one step suited, against closed forms."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import (
    FaultTree,
    Network,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
)
from repyability.rbd._slopes import first_step, settled_slope, warn_undefined

E, W = surv.Exponential.from_params, surv.Weibull.from_params
LINE = [("s", "a"), ("a", "t")]


def slope_of(function, value, size=None, **more):
    """``settled_slope`` of ``function`` at ``value``, and how many times
    it asked."""
    asked = []

    def at(v):
        asked.append(v)
        return function(v)

    size = abs(value) if size is None else size
    found = settled_slope(at, value, size, function(value), **more)
    return found, len(asked)


# -- functions ----------------------------------------------------------------


def test_a_smooth_function_takes_two_steps():
    t = np.array([0.1, 1.0, 10.0])
    found, asked = slope_of(lambda v: np.exp(-v * t), 0.3)
    np.testing.assert_allclose(found, -t * np.exp(-0.3 * t), rtol=1e-8)
    assert asked == 4


@pytest.mark.parametrize("power", [2, 60, 3000])
def test_a_high_power_is_followed_on_its_log(power):
    # A first step of 1% moves a 3000th power by a factor of e^30.
    found, asked = slope_of(lambda v: np.array([v**power]), 0.9)
    np.testing.assert_allclose(found, power * 0.9 ** (power - 1), rtol=1e-9)
    assert asked == 4


def test_each_value_keeps_the_step_that_suits_it():
    # The time since the last of the tests every v, just after the first, the
    # tenth and the hundredth: the first step moves the last two past.
    many = np.array([1.0, 10.0, 100.0])
    t = many * 5.0 + 0.04

    def since_the_last(v):
        return 1.0 - np.exp(-0.1 * (t - v * np.floor(t / v)))

    found, asked = slope_of(since_the_last, 5.0)
    np.testing.assert_allclose(found, -many * 0.1 * np.exp(-0.004), rtol=1e-6)
    assert asked > 8


def test_a_jump_at_the_very_point_is_no_slope():
    def stepped(v):
        return np.array([1.0 + v + 0.1 * (v >= 2.0), 1.0 + v])

    found, asked = slope_of(stepped, 2.0)
    assert np.isnan(found[0]) and found[1] == pytest.approx(1.0, rel=1e-9)
    # Told at the second step, by the last: not by all the eight.
    assert asked == 6


def test_a_bend_is_no_slope():
    found, _ = slope_of(lambda v: np.array([1.0 + max(v, 2.0)]), 2.0)
    assert np.isnan(found[0])
    # One a hundred times smaller beside a slope is a slope still.
    found, _ = slope_of(lambda v: np.array([v + 1e-5 * max(v, 2.0)]), 2.0)
    assert found[0] == pytest.approx(1.0, rel=2e-5)


def test_the_end_of_a_range_gives_a_slope_from_one_side():
    def at_most_one(v):
        return None if v > 1.0 else np.array([math.exp(3.0 * v)])

    found, _ = slope_of(at_most_one, 1.0)
    assert found[0] == pytest.approx(3.0 * math.exp(3.0), rel=1e-6)
    # Near the end, the first steps from one side and the later from both.
    found, _ = slope_of(at_most_one, 0.9995)
    assert found[0] == pytest.approx(3.0 * math.exp(2.9985), rel=1e-6)
    # Nowhere but there.
    found, _ = slope_of(lambda v: np.array([1.0]) if v == 1.0 else None, 1.0)
    assert np.isnan(found[0])


def test_what_does_not_matter_has_a_slope_of_exactly_0():
    for noise in 0.0, 1e-16:
        rounded = iter(np.tile([1.0, -1.0, 1.0], 6))
        found, asked = slope_of(
            lambda v: np.array([0.3 * (1.0 + noise * next(rounded))]), 5.0
        )
        assert found[0] == 0.0 and asked == 2


def test_several_levers_at_once():
    # Powers of numbers of their own, each moved by its own size.
    value = np.array([1e-6, 3.0, 2e5])
    found, _ = slope_of(lambda v: v**2.5, value)
    np.testing.assert_allclose(found, 2.5 * value**1.5, rtol=1e-8)


def test_a_grid_s_own_error_is_not_differenced():
    # exp(-v), but for a ripple of a millionth that moves with v: smaller
    # and smaller steps climb its side, whose slope is 300 times its height.
    def rippled(v):
        return np.array([math.exp(-v) * (1.0 + 1e-7 * math.sin(3e3 * v))])

    found, _ = slope_of(rippled, 1.0)
    assert found[0] == pytest.approx(-math.exp(-1.0), rel=5e-4)


@pytest.mark.parametrize("step", [1e-6, 1e-4, 0.1, 0.4])
def test_the_first_step_changes_nothing(step):
    t = np.array([0.1, 1.0, 10.0])
    found, _ = slope_of(lambda v: np.exp(-v * t), 0.3, first=step)
    np.testing.assert_allclose(found, -t * np.exp(-0.3 * t), rtol=1e-6)


@pytest.mark.parametrize("step", [0.0, 0.5, -1e-3, math.nan, True, "0.1"])
def test_a_first_step_that_is_none_is_refused(step):
    with pytest.raises(ValueError, match="rel_step must be a number in"):
        first_step(step)


def test_the_warning_names_each_lever_and_the_times():
    report = {
        "a": {"alpha": np.array([1.0, np.nan, np.nan]), "beta": np.ones(3)},
        None: {"crews": np.nan},
    }
    with pytest.warns(UserWarning) as said:
        warn_undefined(report, np.array([1.0, 2.0, 3.0]))
    (one,) = said
    text = str(one.message)
    assert "'alpha' of 'a' at x = [2.0, 3.0], 'crews' at x = [" in text
    assert "beta" not in text and "tornado()" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_undefined({"a": {"alpha": np.ones(3)}}, np.ones(3))


# -- systems ------------------------------------------------------------------


@pytest.mark.parametrize("t", [150.0, 1050.0, 5003.0, 5050.0, 10003.0])
def test_a_test_many_intervals_on(t):
    # Failures found by a test every 100 h and mended at once: down since
    # the last test, 1 - exp(-rate (t - m T)), whose slope in T is
    # -m rate exp(-rate (t - m T)). At 5050 h a step of 1% of the interval
    # moves the 50th test past the time asked.
    rate, tests = 1e-4, t // 100.0
    tested = {
        "reliability": E([rate]),
        "repairability": "instant",
        "inspection": {"interval": 100.0},
    }
    right = tests * rate * math.exp(-rate * (t - 100.0 * tests))
    rbd = RepairableRBD(LINE, {"a": tested})
    net = Network({"a": ("s", "t", tested)}, "s", "t")
    for system in rbd, net:
        found = system.parameter_sensitivity(x=t)["a"]["inspection.interval"]
        assert found == pytest.approx(right, rel=1e-6)


@pytest.mark.parametrize("t", [1.0, 10.0, 100.0])
def test_a_shape_early_in_a_life(t):
    # F = 1 - exp(-(t / alpha)^beta): in beta, H log(t / alpha) exp(-H).
    life = W([1000.0, 2.5])
    hazard = (t / 1000.0) ** 2.5
    right = hazard * math.log(t / 1000.0) * math.exp(-hazard)
    line = NonRepairableRBD(LINE, {"a": life})
    tree = FaultTree({"top": ("or", ["a"])}, {"a": life})
    net = Network({"a": ("s", "t", life)}, "s", "t")
    mission = PhasedMission([("only", t, line)])
    for found in (
        line.parameter_sensitivity(t)["a"]["beta"],
        tree.parameter_sensitivity(t)["a"]["beta"],
        net.parameter_sensitivity(t)["a"]["beta"],
        mission.parameter_sensitivity()["a"]["beta"],
    ):
        assert found == pytest.approx(-right, rel=1e-6)


@pytest.mark.parametrize("rate", [1e-6, 1e-9, 1e-12])
def test_a_rare_failure_s_rate(rate):
    # F = 1 - exp(-rate t), whose slope at one hour is exp(-rate), though a
    # reliability of 1 - 1e-12 has only four digits to difference.
    line = NonRepairableRBD(LINE, {"a": E([rate])})
    repaired = RepairableRBD(
        LINE, {"a": {"reliability": E([rate]), "repairability": E([0.1])}}
    )
    right = math.exp(-rate)
    for found in (
        line.parameter_sensitivity(1.0)["a"]["failure_rate"],
        PhasedMission([("only", 1.0, line)]).parameter_sensitivity()["a"][
            "failure_rate"
        ],
    ):
        assert found == pytest.approx(-right, rel=1e-9)
    # Down an hour in: failed since, and not yet mended.
    k = rate + 0.1
    down = -math.expm1(-k)
    right = down / k - rate * down / k**2 + rate / k * math.exp(-k)
    found = repaired.parameter_sensitivity(x=1.0)["a"]
    assert found["reliability.failure_rate"] == pytest.approx(-right, rel=1e-8)


def test_a_lever_that_does_not_matter():
    # When the first of the tests is changes nothing in the long run, nor
    # does the interval before it: exactly 0, not the last digits of a grid.
    def tested(**more):
        return RepairableRBD(
            LINE,
            {
                "a": {
                    "reliability": W([900.0, 1.7]),
                    "repairability": W([20.0, 1.3]),
                    "inspection": {"interval": 100.0, **more},
                }
            },
        )

    offset = tested(offset=30.0)
    assert offset.parameter_sensitivity()["a"]["inspection.offset"] == 0.0
    early = offset.parameter_sensitivity(x=[10.0, 25.0])["a"]
    assert (early["inspection.interval"] == 0.0).all()
    assert (early["inspection.offset"] == 0.0).all()
    assert (early["repairability.beta"] == 0.0).all()


def test_the_slope_at_a_replacement_is_said_to_be_none():
    replaced = RepairableRBD(
        LINE,
        {
            "a": {
                "reliability": W([100.0, 2.0]),
                "repairability": E([0.5]),
                "preventive": {
                    "policy": "block",
                    "interval": 50.0,
                    "duration": E([1.0]),
                },
            }
        },
    )
    asked = "'preventive.interval' of 'a' at x = [100.0]"
    with pytest.warns(UserWarning) as said:
        found = replaced.parameter_sensitivity(x=[99.0, 100.0, 101.0])["a"]
    (one,) = [w for w in said if "no slope" in str(w.message)]
    assert asked in str(one.message)
    slope = found["preventive.interval"]
    assert np.isnan(slope[1]) and np.isfinite(slope[[0, 2]]).all()
    # An hour after, the replacements due at 100 h are still ending: later,
    # by as much as two intervals each moved an hour are.
    assert slope[2] < 0.0
    # Over a window that ends at one, only a shorter interval brings it in.
    with pytest.warns(UserWarning, match="the very end of the window"):
        found = replaced.parameter_sensitivity(window=100.0)["a"]
    assert np.isnan(found["preventive.interval"])
