"""How fast the availability changes just after 0
(``RepairableRBD.availability_rate``), against closed forms.

A new unit whose life has the density ``f``, dead on arrival with
probability ``p``, and whose repairs have the density ``g``: just after 0
only its first failure, and the repair begun at 0 of a unit dead on arrival,
have had time to happen, so its availability changes at
``-f(0+) + p (1 - p) g(0+)``. Where a density has no bound there, there is no
rate.
"""

import warnings

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import _point_availability

E = surv.Exponential.from_params
G = surv.Gamma.from_params
LN = surv.LogNormal.from_params
W = surv.Weibull.from_params

#: Lives, each with its density just after 0 and its share dead on arrival.
LIVES = {
    "exponential": (E([0.001]), 0.001, 0.0),
    "Weibull 2": (W([1000, 2]), 0.0, 0.0),
    "Weibull 1.3": (W([1000, 1.3]), 0.0, 0.0),
    "Weibull 0.7": (W([1000, 0.7]), np.inf, 0.0),
    "gamma 1.2": (G([1.2, 0.001]), 0.0, 0.0),
    "gamma 0.5": (G([0.5, 0.001]), np.inf, 0.0),
    "lognormal 0.5": (LN([6, 0.5]), 0.0, 0.0),
    "lognormal 2": (LN([6, 2.0]), 0.0, 0.0),
    "lognormal 4": (LN([6, 4.0]), 0.0, 0.0),
    "Weibull 0.7 from 50": (W([1000, 0.7], gamma=50), 0.0, 0.0),
    "uniform": (surv.Uniform.from_params([0, 1000]), 0.001, 0.0),
    "exponential, some dead": (E([0.001], f0=0.1), 0.0009, 0.1),
    "Weibull 2, some dead": (W([1000, 2], f0=0.1), 0.0, 0.1),
    "lognormal 3, some dead": (LN([6, 3.0], f0=0.1), 0.0, 0.1),
}
#: Repairs, each with its density just after 0.
REPAIRS = {
    "exponential": (E([0.05]), 0.05),
    "Weibull 2": (W([20, 2]), 0.0),
    "Weibull 0.5": (W([20, 0.5]), np.inf),
    "lognormal 1": (LN([2, 1.0]), 0.0),
    "fixed": (surv.ExactEventTime.from_params(5.0), 0.0),
}


def alone(life, takes=E([0.05]), **options):
    return RepairableRBD(
        [("in", "a"), ("a", "out")],
        {"a": {"reliability": life, "repairability": takes, **options}},
    )


def pair(life):
    unit = {"reliability": life, "repairability": E([0.05])}
    return RepairableRBD(
        [("in", "a"), ("in", "b"), ("a", "out"), ("b", "out")],
        {"a": unit, "b": dict(unit)},
    )


def check(rbd, x, expected, **given):
    """The rate at 0, the first of the times ``x``."""
    if np.isfinite(expected):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rate = rbd.availability_rate(x, **given)
        found = np.ravel(rate.rate)[0]
        assert found == pytest.approx(expected, rel=1e-6, abs=1e-15)
    else:
        with pytest.warns(UserWarning, match="no rate at 0.*'a'"):
            rate = rbd.availability_rate(x, **given)
        assert np.isnan(np.ravel(rate.rate)[0])
    # Only what is at 0 is without a rate.
    assert np.all(np.isfinite(np.ravel(rate.rate)[1:]))


@pytest.mark.parametrize("repair", REPAIRS)
@pytest.mark.parametrize("life", LIVES)
def test_a_new_unit(life, repair):
    (life, f, dead), (repair, g) = LIVES[life], REPAIRS[repair]
    expected = -f + (dead * (1.0 - dead) * g if dead else 0.0)
    # Whatever other times are asked for with it.
    for x in (0.0, [0.0, 10.0], [0.0, 1e-6, 3000.0]):
        check(alone(life, repair), x, expected)


#: What is done to the unit, none of it just after 0.
KEPT = {
    "at an age": {"preventive": {"interval": 300.0, "duration": E([0.1])}},
    "in blocks": {
        "preventive": {
            "policy": "block",
            "interval": 300.0,
            "duration": E([0.1]),
        }
    },
    "minimal repair": {"repair": {"model": "kijima1", "q": 1.0}},
}


@pytest.mark.parametrize("kept", KEPT)
@pytest.mark.parametrize(
    "life", ["Weibull 1.3", "Weibull 0.7", "lognormal 4", "exponential"]
)
def test_a_unit_that_is_maintained(life, kept):
    life, f, _ = LIVES[life]
    check(alone(life, **KEPT[kept]), [0.0, 40.0], -f)


@pytest.mark.parametrize("later", [300.0, 5000.0])
@pytest.mark.parametrize("shape", [1.02, 1.1, 1.3])
def test_a_unit_that_all_but_starts_at_a_rate(shape, later):
    """Of a shape just over 1, none fails at the very start: whether or not
    repairs may take no time, and it is replaced by a later time asked."""
    for repair in (E([0.5]), E([0.5], f0=0.5)):
        plant = alone(
            W([500.0, shape]), repair, preventive={"interval": 200.0}
        )
        rate = plant.availability_rate(np.array([0.0, later])).rate
        assert rate[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("life", LIVES)
def test_a_unit_whose_failures_are_hidden(life):
    # Those dead on arrival wait for a test.
    life, f, _ = LIVES[life]
    check(alone(life, inspection={"interval": 100.0}), [0.0, 40.0], -f)


@pytest.mark.parametrize("repair", REPAIRS)
def test_a_unit_whose_repair_has_just_begun(repair):
    repair, g = REPAIRS[repair]
    state = {"a": NodeState(alive=False)}
    check(alone(W([1000, 1.3]), repair), [0.0, 40.0], g, state=state)


@pytest.mark.parametrize("life", ["Weibull 1.3", "Weibull 0.7"])
def test_a_unit_that_may_not_start(life):
    # The tenth that does not is in its repair from 0.
    life, f, _ = LIVES[life]
    state = {"a": NodeState(start_probability=0.9)}
    check(alone(life), [0.0, 40.0], -0.9 * f + 0.1 * 0.05, state=state)


@pytest.mark.parametrize("shape, expected", [(0.7, 0.0), (0.4, -np.inf)])
def test_two_in_parallel_that_fail_without_bound(shape, expected):
    # Both down, F(t)^2, which starts as t^(2 shape): each unit's rate has no
    # bound, but the pair's goes to 0 where the shape is over a half.
    check(pair(W([1000, shape])), [0.0, 40.0], expected)


def test_a_system_inside_another():
    outer = RepairableRBD(
        [("in", "a"), ("a", "out")], {"a": pair(W([1000, 0.7]))}
    )
    check(outer, [0.0, 40.0], 0.0)
    outer = RepairableRBD(
        [("in", "a"), ("a", "out")], {"a": alone(W([1000, 0.7]))}
    )
    check(outer, [0.0, 40.0], -np.inf)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_unit_of_time_does_not_matter(unit):
    rbd = alone(E([0.001 / unit], f0=0.1), E([0.05 / unit]))
    check(rbd, 0.0, (0.0045 - 0.0009) / unit)
    check(alone(W([1000 * unit, 0.7])), 0.0, -np.inf)


def test_steps_rounded_alike_are_not_taken_for_even():
    # 85.4 roundings a step, of which each of the first has 85: as even as can
    # be, and 0.5% off. (Which of them come out so depends on the processor.)
    rounding = np.spacing(0.7)
    rounded = 0.7 + 85 * rounding * np.arange(20)
    assert np.all(np.diff(rounded) == 85 * rounding)
    fine = _point_availability._Fine(0.0, 1.0, rounded)
    assert 0.4 / 85.4 < fine.uneven < 2.0 / 85.4


@pytest.mark.parametrize("kept", [None, 300.0], ids=["left", "replaced"])
@pytest.mark.parametrize("down_for", [None, 0.0, 1.2])
@pytest.mark.parametrize("repair", [E([0.5]), G([2.0, 0.5])])
def test_a_unit_that_may_be_dead_as_it_is_back(repair, down_for, kept):
    """How often it fails, at 0, is how often one dead on arrival goes in (and
    how fast it is up is lowered by as much); and an instant later, however
    short, how often one of its age fails too."""
    dead, options, state = 0.3, {}, {}
    if kept is not None:
        options["preventive"] = {"interval": kept, "duration": E([0.5])}
    plant = alone(W([500.0, 2.0], f0=dead), repair, **options)
    since, down = 0.0, dead
    if down_for is not None:
        state["state"] = {"a": NodeState(alive=False, down_for=down_for)}
        since, down = down_for, 1.0
    soon = np.array([0.0, 1e-14, 1e-9, 1e-6])
    back = down * repair.df(since + soon) / repair.sf(since)
    fails = (1 - down) * 2 * soon / 500.0**2
    often = plant.failure_frequency(soon, **state)
    right = dead * back + fails
    np.testing.assert_allclose(often, right, rtol=1e-5, atol=1e-15)
    rate = plant.availability_rate(soon, **state).rate
    np.testing.assert_allclose(rate, (1 - dead) * back, rtol=1e-5, atol=1e-8)
    # (Alone, too.)
    assert plant.failure_frequency(0.0, **state) == pytest.approx(
        often[0], rel=1e-5, abs=1e-15
    )
