"""A tested component with an inspection offset, started from a state on
its own calendar: last tested as long ago as makes the next test fall at the
offset, and every interval after it, its unit known up at that test, or from
0 if it is put in then. The exact methods and the simulation agree, for each
kind of tested component (instant tests and repairs of an exponential life,
any life, and timed repairs).
"""

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD

E = surv.Exponential.from_params
W = surv.Weibull.from_params
X = surv.ExactEventTime.from_params

ONE = [("s", "a"), ("a", "t")]
LAM = 1.0 / 300.0
INSPECTION = {"interval": 50.0, "offset": 20.0}
KINDS = {
    "closed": {
        "reliability": E([LAM]),
        "repairability": "instant",
        "inspection": INSPECTION,
    },
    "life": {
        "reliability": W([300.0, 2.0]),
        "repairability": "instant",
        "inspection": INSPECTION,
    },
    "unit": {
        "reliability": E([LAM]),
        "repairability": X([3.0]),
        "inspection": INSPECTION,
    },
}
#: In service for 100, last tested 30 ago: tested next at 20, its offset.
AGED = {"a": NodeState(age=100.0, since_scheduled=30.0)}
#: Put in now, on the same calendar.
NEW = {"a": NodeState(age=0.0, since_scheduled=30.0)}


def _rbd(kind):
    return RepairableRBD(ONE, {"a": KINDS[kind]})


def test_the_mission_availability_by_hand():
    def up(length):
        return -np.expm1(-LAM * length) / LAM

    # Put in at 0; tested at 20, 70, ..., 970: 20 before the first test, 19
    # whole intervals, then 30.
    new = (up(20.0) + 19 * up(50.0) + up(30.0)) / 1000.0
    rbd = _rbd("closed")
    assert rbd.mission_availability(1000.0, state=NEW) == pytest.approx(
        new, rel=1e-12
    )
    assert new == pytest.approx(0.922951, abs=1e-6)
    # The same as with no state: new, on the same calendar.
    assert rbd.mission_availability(1000.0, state=NEW) == pytest.approx(
        rbd.mission_availability(1000.0), rel=1e-12
    )
    # In service, it is known up from its last test, 30 before 0: what is
    # left of that interval, and the same from there.
    aged = (up(50.0) - up(30.0) + 19 * up(50.0) + up(30.0)) / 1000.0
    assert rbd.mission_availability(1000.0, state=AGED) == pytest.approx(
        aged, rel=1e-12
    )


def test_the_first_test_is_at_the_offset():
    x = np.array([10.0, 24.0])
    # Instant tests and repairs: known up 30 before 0, renewed at 20, up 4
    # since.
    closed = _rbd("closed").point_availability(x, state=AGED)
    np.testing.assert_allclose(
        closed, np.exp(-LAM * np.array([40.0, 4.0])), rtol=1e-12
    )
    # Any life: one that failed by 20 is new from then.
    model = W([300.0, 2.0])
    kept = model.sf(124.0) / model.sf(70.0)
    renewed = (1.0 - model.sf(120.0) / model.sf(70.0)) * model.sf(4.0)
    life = _rbd("life").point_availability(x, state=AGED)
    np.testing.assert_allclose(
        life,
        [model.sf(110.0) / model.sf(70.0), kept + renewed],
        rtol=1e-9,
    )
    # A repair of 3: one found failed at 20 is up again, new, at 23.
    unit = _rbd("unit").point_availability(x, state=AGED)
    np.testing.assert_allclose(
        unit,
        [
            np.exp(-LAM * 40.0),
            np.exp(-LAM * 54.0) - np.expm1(-LAM * 50.0) * np.exp(-LAM),
        ],
        rtol=1e-9,
    )


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize(
    "state",
    [AGED, NEW, {"a": NodeState(age=0.0)}],
    ids=["aged", "new", "new, no calendar given"],
)
def test_exact_matches_the_simulation(kind, state):
    rbd = _rbd(kind)
    exact = rbd.mission_availability(1000.0, state=state)
    run = rbd.availability(
        1000.0,
        mc_samples=20_000,
        seed=11,
        state=state,
        control_variate=False,
        conditional=False,
    )
    interval = run.mean_availability_interval(0.95)
    assert interval.method == "simulated"
    assert abs(run.mean_availability - exact) < 4.0 * interval.standard_error


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("age", [0.0, 100.0])
def test_tested_at_0_is_on_the_calendar_from_0(kind, age):
    # since_scheduled=0: tested (and found working) at 0, so tested
    # next after an interval, at 50, 100, ...: the offset no longer
    # places it, in the exact methods as in the simulation.
    rbd = _rbd(kind)
    state = {"a": NodeState(age=age, since_scheduled=0.0)}
    exact = rbd.mission_availability(1000.0, state=state)
    run = rbd.availability(
        1000.0,
        mc_samples=20_000,
        seed=11,
        state=state,
        control_variate=False,
        conditional=False,
    )
    interval = run.mean_availability_interval(0.95)
    assert abs(run.mean_availability - exact) < 4.0 * interval.standard_error
    if kind == "closed":
        whole = -np.expm1(-LAM * 50.0) / (LAM * 50.0)
        assert exact == pytest.approx(whole, rel=1e-12)
    if kind != "life":
        # A memoryless life: its age does not matter, only its calendar.
        other = {"a": NodeState(age=100.0 - age, since_scheduled=0.0)}
        assert exact == pytest.approx(
            rbd.mission_availability(1000.0, state=other), rel=1e-9
        )
