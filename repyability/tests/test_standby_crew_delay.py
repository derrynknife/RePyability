"""A standby pair whose repair crews take time to come (``crew_delay``): where
the pair is all they work on, each repair is the delay and then the work
(``repyability.rbd._crews._delay_in_repair``)."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.rbd._repair_delay import time_down
from repyability.rbd.results import plain
from repyability.tests.accuracy.standby_pairs import Standby, down
from repyability.tests.accuracy.systems import Stages
from repyability.tests.test_analysis_routes import REPAIRABLE_CALLS

E = surv.Exponential.from_params
W = surv.Weibull.from_params
LN = surv.LogNormal.from_params


def pair(repair, crews=1, life=W([1000.0, 2.5]), beside=(), **options):
    crew = {
        key: options.pop(key)
        for key in ("crew_delay", "crew_hours", "call_out")
        if key in options
    }
    unit = {
        "reliability": life,
        "repairability": repair,
        "standby": {"units": 2, "k": 1, **options},
        "repair_cost": 3.0,
    }
    nodes = ["a", *beside]
    alone = {"reliability": E([1e-3]), "repairability": E([0.1])}
    return RepairableRBD(
        list(zip(["s", *nodes], [*nodes, "t"])),
        {"a": unit, **{node: alone for node in beside}},
        repair_crews=crews,
        downtime_cost_rate=5.0,
        **crew,
    )


@pytest.mark.parametrize("dormancy", [0.0, 0.4])
@pytest.mark.parametrize("crews", [1, 2])
def test_a_delay_in_stages_is_the_chain_of_them_all(crews, dormancy):
    # Two stages of delay and three of work, all alike, are five of repair.
    states = Standby(
        Stages(((1.0, 3, 0.003),)),
        Stages(((1.0, 5, 0.02),)),
        dormancy,
        crews=crews,
        delay=2,
    )
    rbd, ever = states.rbd(), states.chain().long_run()
    assert rbd.crew_delay is not None
    assert rbd.mean_unavailability() == pytest.approx(
        ever["downtime"], rel=1e-5
    )
    assert rbd.system_failure_frequency() == pytest.approx(
        ever["pair"], rel=1e-5
    )
    at, step = np.array([4, 40, 100, 400]), 1000 / 64
    chain = states.chain().follow(at, step)
    assert rbd.point_unavailability(at * step) == pytest.approx(
        chain.probability(down), rel=1e-3
    )


def _numbers(value, at=()):
    """Every number in a result, by where it is."""
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    else:
        number = isinstance(value, (int, float)) and value is not True
        return {at: value} if number else {}
    return {
        k: v for key, x in items for k, v in _numbers(x, (*at, key)).items()
    }


@pytest.mark.parametrize(
    "crews, per, options",
    [
        (1, "job", {}),
        (2, "job", {"switching_probability": 0.8}),
        (2, "call", {"switching_probability": 0.8}),
    ],
)
def test_every_analysis_has_the_delay_in_it(crews, per, options):
    # Against the same pair with the two times added up beforehand. (That one
    # has no levers in its repair, and its availability with nothing to wait
    # for, the inherent, has the delay in it.)
    delay, repair = LN([3.0, 0.4]), W([100.0, 1.5])
    given = pair(
        repair, crews, crew_delay={"time": delay, "per": per}, **options
    )
    added = pair(time_down(delay, repair), crews, **options)
    routes, others = given.analysis_routes(), added.analysis_routes()
    compared = 0
    for name, call in REPAIRABLE_CALLS.items():
        route = routes[name].route if name in routes else "refused"
        if name in (
            "parameter_sensitivity",
            "tornado",
            "availability_kinds",
        ) or route not in ("exact", "numerical"):
            continue
        assert others[name].route == route, name
        found, right = (_numbers(plain(call(x))) for x in (given, added))
        assert found == pytest.approx(right, rel=1e-6, nan_ok=True), name
        compared += 1
    assert compared > 15


@pytest.mark.parametrize("crews", [1, 2])
def test_its_levers_are_its_differences(crews):
    def down_with(scale=1000.0, delay=3.0):
        return pair(
            W([100.0, 1.5]),
            crews,
            W([scale, 2.5]),
            crew_delay=LN([delay, 0.4]),
        )

    slopes = down_with().parameter_sensitivity()
    for found, more, less, wide in (
        (
            slopes["a"]["reliability.alpha"],
            {"scale": 1001.0},
            {"scale": 999.0},
            2,
        ),
        (
            slopes[None]["crew_delay.mu"],
            {"delay": 3.001},
            {"delay": 2.999},
            0.002,
        ),
    ):
        change = (
            down_with(**less).mean_unavailability()
            - down_with(**more).mean_unavailability()
        )
        assert found == pytest.approx(change / wide, rel=1e-4)


@pytest.mark.parametrize("crews", [1, 2])
def test_a_fixed_delay_against_the_simulation(crews):
    rbd = pair(W([200.0, 1.5]), crews, crew_delay=72.0)
    runs, window = 20_000, 2500.0
    run = rbd.availability(
        window,
        mc_samples=runs,
        seed=31,
        control_variate=False,
        conditional=False,
    )
    up = np.asarray(run.uptimes) / window
    exact = rbd.mission_availability(window)
    assert abs(up.mean() - exact) < 4 * up.std(ddof=1) / math.sqrt(runs)
    without = pair(W([200.0, 1.5]), crews).mission_availability(window)
    assert exact < without - 10 * up.std(ddof=1) / math.sqrt(runs)


@pytest.mark.parametrize(
    "options",
    [
        # One crew goes on to the unit that waited with no delay.
        {"crew_delay": {"time": 24.0, "per": "call"}},
        # The crew is somewhere else, for some of the time.
        {"crew_delay": 24.0, "beside": ("b",)},
        {
            "crew_delay": 24.0,
            "crew_hours": {"period": 24.0, "on": [(8.0, 16.0)]},
        },
    ],
)
def test_where_it_is_more_than_a_longer_repair_it_is_refused(options):
    rbd = pair(W([200.0, 1.5]), **options)
    for ask in (
        rbd.mean_unavailability,
        lambda: rbd.point_unavailability(9.0),
    ):
        with pytest.raises(NotImplementedError, match=r"availability\(\)"):
            ask()
