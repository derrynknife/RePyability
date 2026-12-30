"""The one way every class takes a slope (``repyability.rbd._slopes``): of
functions whose slopes are known, that rise as a high power, jump on the way
or at the very point, bend, end, or are followed by a grid of their own; and
of the systems that no one step suited, against closed forms, and every system
of the catalogue, against itself with its levers set."""

import math
import warnings

import numpy as np
import pytest
import surpyval as surv
from scipy.linalg import expm

from repyability import (
    FaultTree,
    Network,
    NonRepairableRBD,
    PhasedMission,
    RepairableRBD,
)
from repyability.rbd._slopes import (
    first_step,
    settled_slope,
    slopes_at,
    warn_undefined,
)
from repyability.tests import catalogue
from repyability.tests.test_analysis_routes import networks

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


def test_a_jump_a_little_way_off_is_left_behind():
    # Steps past a thousandth go at 3 for 1, less a jump: the first two agree
    # better with each other than the third, the first within it, with them.
    def at(v):
        way = v - 1.0
        far = 3.0 * way - math.copysign(0.00025, way)
        return np.array([1.0 + (far if abs(way) > 1e-3 else way)])

    found = settled_slope(at, 1.0, 1.0, np.array([1.0]))
    assert found[0] == pytest.approx(1.0, rel=1e-6)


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


def beside_each_other(values, asked, roundings=1.0):
    """``at(v, which)`` of ``values(v)``, each off by the rounding of the
    largest of those asked for together (or so many ``roundings``), which
    goes up and down with ``v``; ``asked`` has how many each time."""

    def at(v, which):
        found = values(v)[which]
        asked.append(len(found))
        off = roundings * np.spacing(found.max())
        return found + off * math.sin(1e9 * v)

    return at


def test_a_far_smaller_value_is_asked_for_without_the_larger():
    # Beside the third the first has two digits and the second four, too few
    # to show a slope, and the fourth eight, enough for one to 2e-4 of itself:
    # the three together have enough for any.
    size = np.array([1e-14, 1e-12, 1.0, 5e-10])
    rate = np.array([3.0, 2.0, 1.0, 2.0])
    asked: list = []
    at = beside_each_other(lambda v: size * np.exp(-rate * v), asked)
    base = at(0.5, ...)
    found = slopes_at(at, 0.5, 0.5, base)
    right = -rate * size * np.exp(-rate / 2.0)
    np.testing.assert_allclose(found, right, rtol=1e-6)
    assert set(asked[1:]) == {1, 3} and asked[1:] == sorted(asked[1:])


def test_a_small_value_is_asked_for_again_without_the_larger():
    # Of a curve that is off by far more than its rounding: beside the third
    # the first has two digits and the second four, too few to show a slope;
    # together they have enough. (The first then moves by 5e-17 with the error
    # of the second: 4e-14 in its slope, by the second step.)
    size, rate = np.array([1e-8, 1e-6, 1.0]), np.array([3.0, 2.0, 1.0])
    asked: list = []
    at = beside_each_other(lambda v: size * np.exp(-rate * v), asked, 1e6)
    found = slopes_at(at, 0.5, 0.5, at(0.5, ...))
    right = -rate * size * np.exp(-rate / 2.0)
    np.testing.assert_allclose(found, right, rtol=1e-6, atol=4e-14)
    assert set(asked) == {3, 2} and asked == sorted(asked, reverse=True)
    beside = settled_slope(lambda v: at(v, ...), 0.5, 0.5, at(0.5, ...))
    assert not np.isclose(beside[:2], right[:2], rtol=1e-3, atol=0.0).any()


def test_what_does_not_settle_alone_is_asked_for_again_once():
    # The second and the third jump at the very point.
    def values(v):
        return np.array([1.0, 2.0, 3.0]) * math.exp(-v) + [0, v > 2, v > 2]

    asked: list = []
    at = beside_each_other(values, asked)
    found = slopes_at(at, 2.0, 2.0, at(2.0, ...))
    assert found[0] == pytest.approx(-math.exp(-2.0), rel=1e-6)
    assert np.isnan(found[1:]).all()
    assert asked.count(2) == asked.count(3)


@pytest.mark.parametrize("part", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_a_value_with_no_digits_to_move_is_not_said_to_stand_still(part):
    # A slope of -0.002 of a value known to a millionth of it: a step of a
    # ten-thousandth moves none of its digits.
    def rounded(v):
        return np.array([math.floor((1.0 - 0.002 * v) * 1e6 + part) / 1e6])

    found, _ = slope_of(rounded, 1.0)
    assert np.isnan(found[0]) or found[0] == pytest.approx(-0.002, abs=1e-5)
    # One that no step of this size moves has a slope of 0 to its digits.
    found, _ = slope_of(lambda v: np.array([math.floor(v / 9.0) + 5.0]), 1.0)
    assert found[0] == 0.0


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


def test_an_interval_many_replacements_on():
    # A unit of three stages, mended in two, and replaced at once every
    # 3,358 h if it works: a chain of five states, whose first three become
    # the first at each date. Its slope in the interval, 22 dates on.
    fails, mends, every, t = 0.0021278, 0.0351434, 3358.0, 75489.8115
    rates = np.diag([-fails] * 3 + [-mends] * 2)
    rates += np.diag([fails] * 3 + [mends], 1)
    rates[4, 0] = mends
    renewed = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])
    renewed[:3, :3] = [[1, 0, 0]] * 3

    def down(interval):
        over = np.linalg.matrix_power(expm(rates * interval) @ renewed, 22)
        return (over @ expm(rates * (t - 22 * interval)))[0, 3:].sum()

    unit = {
        "reliability": surv.Gamma.from_params([3.0, fails]),
        "repairability": surv.Gamma.from_params([2.0, mends]),
        "preventive": {
            "policy": "block",
            "interval": every,
            "duration": "instant",
        },
    }
    rbd = RepairableRBD(LINE, {"a": unit})
    found = rbd.parameter_sensitivity(x=t)["a"]["preventive.interval"]
    right = (down(every + 0.01) - down(every - 0.01)) / 0.02
    assert found == pytest.approx(-right, rel=5e-4)


def test_an_interval_that_does_not_matter():
    # Two units with no memory, side by side. How often ``b`` is replaced, in
    # no time, does not matter to it, nor when ``a`` is off for its own: a
    # window holds as many of its replacements a little sooner or later.
    def unit(fails, repair, takes):
        return {
            "reliability": E([fails]),
            "repairability": repair,
            "preventive": {
                "policy": "block",
                "interval": 14_508.0,
                "duration": takes,
            },
        }

    mended = surv.Gamma.from_params([2.0, 0.00708])
    units = {
        "a": unit(0.000318, mended, E([0.0046])),
        "b": unit(0.00048, E([0.00979]), "instant"),
    }
    rbd = RepairableRBD(
        [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")], units
    )
    until = 183_515.0
    down = rbd.mission_unavailability(until)
    slopes = rbd.parameter_sensitivity(window=until)
    for name in "ab":
        moved = slopes[name]["preventive.interval"] * 14_508.0
        assert abs(moved) < 1e-5 * down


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


@pytest.mark.parametrize("fails", [0.5, 0.999, 1.0 - 1e-9])
def test_a_share_that_a_step_takes_past_1(fails):
    # A new unit fails, ever, by a chance of p. A chain of those that will
    # (up, or down), with p moved by an imaginary step for its slope.
    rate, mend = 1e-3, 0.02
    rbd = RepairableRBD(
        LINE,
        {
            "a": {
                "reliability": E([rate], lfp_p=fails),
                "repairability": E([mend]),
            }
        },
    )
    t, by = np.array([20.0, 500.0, 3000.0]), 1e-30j
    p = fails + by
    chain = np.array([[-rate, rate], [mend * p, -mend]])
    down = [(np.array([p, 0]) @ expm(chain * each))[1].imag for each in t]
    found = rbd.parameter_sensitivity(x=t)["a"]["reliability.lfp_p"]
    np.testing.assert_allclose(found, -np.array(down) / by.imag, rtol=1e-3)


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


def joined(net):
    """The chance that a network's terminals are joined at 30 h."""
    if net.is_repairable:
        return net.point_availability(30.0)
    return net.sf(30.0)


#: What the slopes of each class are of, asked for at 30 h (a mission's, by
#: its end; a tree's, that its top event has not occurred).
#: (test_repairable_sensitivity has the repairable diagrams.)
SLOPES_OF = {
    "diagram": (catalogue.nonrepairable_kinds, lambda s: s.sf(30.0)),
    "tree": (
        catalogue.fault_tree_kinds,
        lambda s: -s.top_event_probability(30.0),
    ),
    "network": (networks, joined),
    "mission": (catalogue.mission_kinds, lambda s: s.reliability()),
}


@pytest.mark.parametrize(
    "kind, name",
    [(kind, name) for kind, (all_, _) in SLOPES_OF.items() for name in all_()],
)
def test_a_slope_is_that_of_the_system_with_its_levers_set(kind, name):
    systems, ask = SLOPES_OF[kind]
    system = systems()[name]
    when = () if kind == "mission" else (30.0,)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            slopes = system.parameter_sensitivity(*when)
        except (NotImplementedError, ValueError):
            assert (
                system.analysis_routes()["parameter_sensitivity"].route
                == "refused"
            )
            return
        for lever in system.levers():
            low, high = lever.bounds
            steps = [0.01 * abs(lever.value), 0.005 * abs(lever.value)]
            if not steps[0] or lever.value - steps[0] < low:
                continue
            if lever.value + steps[0] > high:
                continue
            whole, half = (
                (
                    ask(system.with_levers({lever: lever.value + h}))
                    - ask(system.with_levers({lever: lever.value - h}))
                )
                / (2 * h)
                for h in steps
            )
            # (To the rounding of a value near 1 over the smaller step, and
            # that of a repaired element's curve, whose grid follows its
            # life.)
            assert slopes[lever.key][lever.name] == pytest.approx(
                float(4 * half - whole) / 3,
                rel=1e-4 if getattr(system, "is_repairable", False) else 1e-6,
                abs=1e-15 / steps[1],
            ), lever


@pytest.mark.parametrize("ever", [0.998, 0.9995, 1 - 1e-6])
def test_a_share_near_its_end_is_stepped_one_way(ever):
    """A share that ever fails so near 1 that the first step would take it
    past: its slope is taken from below, and is as good as that of a share
    further off, the probability of being down going as the share does."""

    def slope(ever):
        life = surv.Weibull.from_params([1000.0, 2.0], lfp_p=ever)
        repair = surv.LogNormal.from_params([3.0, 0.8])
        rbd = RepairableRBD(
            [("s", "a"), ("a", "t")],
            {"a": {"reliability": life, "repairability": repair}},
        )
        found = rbd.parameter_sensitivity(x=50.0)["a"]
        return found["reliability.lfp_p"]

    assert slope(ever) == pytest.approx(slope(0.9), rel=1e-4)
