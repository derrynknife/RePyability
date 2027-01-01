"""Age replacement and tests on an upgraded component (UC-72): the unit
up at the upgrade is replaced then (as at its age, or in no time before
its tests), and every unit put into service from then has the new life;
or, with ``"replace_in_service": False``, the unit in service stays
until its next failure or due replacement.

The references are age replacement alone (an upgrade to the same life
of a memoryless unit replaced in no time changes nothing but one more
replacement; one kept in service is nothing at all, run for run), a
memoryless unit's two-state chain whose rate changes at the upgrade,
the closed form of a memoryless unit tested and renewed, and the
simulation.
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.maintenance import Upgrade
from repyability.rbd import routes
from repyability.rbd.serialisation import rbd_from_dict, rbd_to_dict
from repyability.utils.own_models import own

E = surv.Exponential.from_params
W = surv.Weibull.from_params
FIXED = surv.ExactEventTime.from_params
LN = surv.LogNormal.from_params
EDGES = [("s", "a"), ("a", "t")]
LIFE = W([300, 2.0])
NEW = W([900, 2.0])
AGE = {"policy": "age", "interval": 150.0, "cost": 10.0}
TESTS = {"interval": 50.0, "cost": 1.0}
BLOCK = {"policy": "block", "interval": 150.0, "cost": 10.0}
Z = 4.0


def one(life=LIFE, repair=None, **more):
    return RepairableRBD(
        EDGES,
        {
            "a": {
                "reliability": life,
                "repairability": E([0.05]) if repair is None else repair,
                "repair_cost": 6.0,
                **more,
            }
        },
    )


def upgrade(at=400.0, life=NEW, **more):
    return {"at": at, "reliability": life, **more}


def plain_run(rbd, T, seed, state=None, **more):
    return rbd.availability(
        T,
        mc_samples=20_000,
        seed=seed,
        state=state,
        control_variate=False,
        conditional=False,
        **more,
    )


# -- the same life -------------------------------------------------------


def test_a_memoryless_unit_upgraded_to_its_own_life_is_age_replacement():
    # Exponential life and repair, replaced at its age in no time: a
    # replacement changes nothing but the count of replacements, so the
    # upgrade to the same life adds the unit up at the upgrade's.
    life, repair = E([1 / 200.0]), E([0.1])
    upgraded = one(life, repair, preventive=AGE, upgrade=upgrade(life=life))
    alone = one(life, repair, preventive=AGE)
    # Away from the replacements at fixed ages (the grid's own error,
    # some 1e-5 within a step of them, is alike in both).
    t = np.arange(0.0, 1000.0, 7.3)
    np.testing.assert_allclose(
        upgraded.point_availability(t), alone.point_availability(t), atol=1e-6
    )
    mine, theirs = upgraded.expected_events(1000.0), alone.expected_events(
        1000.0
    )
    assert mine.node_failures["a"] == pytest.approx(
        theirs.node_failures["a"], abs=2e-7
    )
    # Its replacements: age replacement's to the upgrade, the one at it,
    # and from there those of a unit new (replaced) or in a repair (its
    # repair memoryless), each the component's from that state.
    up = float(alone.point_availability(np.array([400.0]))[0])
    down = {"a": NodeState(alive=False, down_for=1.0)}
    after = (
        up * alone.expected_events(600.0).node_preventive["a"]
        + (1.0 - up)
        * alone.expected_events(600.0, state=down).node_preventive["a"]
    )
    assert mine.node_preventive["a"] == pytest.approx(
        alone.expected_events(400.0).node_preventive["a"] + up + after,
        rel=1e-9,
    )


@pytest.mark.parametrize(
    "more",
    [
        {"preventive": {**AGE, "duration": FIXED([3.0])}},
        {"inspection": TESTS},
        {},
    ],
    ids=["age replacement", "tests", "no task"],
)
def test_a_unit_kept_in_service_to_its_own_life_is_nothing(more):
    # Kept in service, each unit's life is drawn from the life in service
    # when it starts, from the same uniform: the same life is the
    # component without its upgrade, run for run.
    kept = one(upgrade=upgrade(life=LIFE, replace_in_service=False), **more)
    alone = one(**more)
    tested = 0.0 if "inspection" in more else None  # just now
    aged = NodeState(age=100.0, since_scheduled=tested)
    for state in (None, {"a": aged}):
        mine = kept.cost(1000.0, mc_samples=500, seed=3, state=state)
        theirs = alone.cost(1000.0, mc_samples=500, seed=3, state=state)
        np.testing.assert_array_equal(mine.samples, theirs.samples)
        up = kept.availability(1000.0, mc_samples=500, seed=3, state=state)
        down = alone.availability(1000.0, mc_samples=500, seed=3, state=state)
        np.testing.assert_array_equal(up.uptimes, down.uptimes)


# -- memoryless references -----------------------------------------------


def two_state(t, lam_at, mu, at):
    """A memoryless unit new at 0, repaired at rate ``mu``, failing at
    ``lam_at(s)``: its two-state chain, its rate changing at ``at``."""

    def chain(lam, s, up):
        total = lam + mu
        return mu / total + (up - mu / total) * np.exp(-total * s)

    t = np.asarray(t, dtype=float)
    before = chain(lam_at(0.0), np.minimum(t, at), 1.0)
    at_upgrade = float(chain(lam_at(0.0), np.array(at), 1.0))
    after = chain(lam_at(at), np.maximum(t - at, 0.0), at_upgrade)
    return np.where(t < at, before, after)


def test_a_memoryless_unit_against_its_chain():
    lam, new, mu, at = 1 / 200.0, 1 / 800.0, 1 / 10.0, 400.0
    rbd = one(E([lam]), E([mu]), preventive=AGE, upgrade=upgrade(at, E([new])))
    t = np.array([0.0, 50.0, 120.0, 200.0, 280.0, 350.0, 399.9, 400.1])
    t = np.concatenate([t, [420.0, 520.0, 600.0, 999.0]])

    def rate_at(s):
        return lam if s < at else new

    # (6.4e-7 off just after the upgrade before the early grids, and
    # what is left of a repair read from its table by a cubic.)
    np.testing.assert_allclose(
        rbd.point_availability(t), two_state(t, rate_at, mu, at), atol=1e-7
    )


def test_the_units_replaced_at_an_upgrade_are_back_together():
    # A memoryless unit, repaired in no time and replaced at the age of A
    # for D, upgraded at U, between A + D and 2 A. By hand: as it is
    # upgraded it is in a replacement with the chance m, as soon begun at
    # any time of the last D, and so back as soon at any of the next; if
    # not (1 - m), it is replaced then and back at U + D exactly. Those
    # replacements come again an age later, from the units still at work
    # then, among them those put in after a failure at any time.
    old, new, A, D, U = 1 / 3000.0, 1 / 5000.0, 1000.0, 40.0, 1500.0
    rbd = one(
        E([old]),
        "instant",
        preventive={"policy": "age", "interval": A, "duration": FIXED([D])},
        upgrade=upgrade(U, E([new])),
    )
    lasts, m = np.exp(-old * A), old * D * np.exp(-old * A)

    def began(s):
        """How many, of those in a replacement at the upgrade, begin
        another within ``s`` of U + A, by the chance of lasting to it."""
        s = np.clip(s, 0.0, D)
        return m / D * (s + new * s**2 / 2)

    def down(t):
        s = t - A
        known = (s >= D) * (1.0 - m) + new * np.maximum(s - D, 0.0)
        over = (s >= 2 * D) * (1.0 - m) + new * np.maximum(s - 2 * D, 0.0)
        due = began(s) - began(s - D) + known - over
        return (t < D) * (1.0 - m * t / D) + np.exp(-new * A) * due

    t = np.array([0.0, 10.0, 39.9, 40.0, 500.0, 999.9, 1000.0, 1010.0])
    t = np.append(t, [1039.9, 1039.99, 1040.0, 1040.1, 1060.0, 1079.9])
    t = np.append(t, [1080.0, 1080.1, 1500.0, 1999.0])
    np.testing.assert_allclose(
        rbd.point_unavailability(U + t), down(t), rtol=1e-6, atol=1e-11
    )
    # The replacements begun, and the time down, by then: those at the end of
    # the replacements from the upgrade come together, at U + A + D.
    before = lasts * np.array([1 + old * (U - A), D * (1 + old * (U - A))])
    before[1] -= lasts * old * D**2 / 2
    x, w = np.polynomial.legendre.leggauss(8)
    for end in (30.0, 1040.0, 1040.1, 1080.0, 1500.0):
        edges = np.unique(np.minimum([0, D, A, A + D, A + 2 * D, end], end))
        half = np.diff(edges) / 2
        at = edges[:-1, None] + half[:, None] * (1 + x)
        hours = before[1] + half @ down(at) @ w
        known = (end > A + D) * (1 - m) + new * max(end - A - D, 0.0)
        begun = 1 - m + np.exp(-new * A) * (began(end - A) + known)
        events = rbd.expected_events(U + end)
        assert events.node_preventive["a"] == pytest.approx(
            before[0] + begun, rel=1e-6
        )
        assert events.node_downtime["a"] == pytest.approx(hours, rel=1e-6)
        assert rbd.mission_unavailability(U + end) == pytest.approx(
            hours / (U + end), rel=1e-6
        )


@pytest.mark.parametrize("scale", [1.0, 0.1])
@pytest.mark.parametrize("at", [2050.0, 2080.0, 2040.0])
def test_a_unit_in_its_replacement_at_an_upgrade_is_not_replaced_again(
    at, scale
):
    # Units that cannot fail yet, replaced from 1,000 to 1,040 and from 2,040
    # to 2,080: upgraded in the second replacement, as it ends or as it is
    # due, it is that one, and the next is an age after its end.
    life = W([1000.0 * scale, 2.0], gamma=9000.0 * scale)
    rbd = one(
        life,
        preventive={
            "policy": "age",
            "interval": 1000.0 * scale,
            "duration": FIXED([40.0 * scale]),
        },
        upgrade=upgrade(at * scale, life),
    )
    t = np.array([2039, 2041, 2079, 2080, 2081, 3079, 3080, 3081, 3119, 3120])
    down = [0, 1, 1, 0, 0, 0, 1, 1, 1, 0]
    begun = [1, 2, 2, 2, 2, 2, 2, 3, 3, 3]
    near = t + 1e-6 * np.isin(t, [2080, 3080, 3120])
    np.testing.assert_array_equal(rbd.point_unavailability(near * scale), down)
    np.testing.assert_allclose(
        rbd.expected_events(t * scale).node_preventive["a"], begun, atol=1e-12
    )


def test_a_dead_unit_in_its_repair_at_an_upgrade_is_back_as_that_ends():
    # Units that cannot fail yet, but for one in five dead on arrival, each
    # replaced at the age of 1,000 in no time and repaired in 30: of the four
    # in five put in at 0 live, and so replaced at 1,000, one in five is in
    # its repair as it is upgraded at 1,010, and is back at 1,030. The others
    # are replaced then, by units none of which are dead.
    life = W([1000.0, 2.0], gamma=9000.0, f0=0.2)
    rbd = one(
        life,
        FIXED([30.0]),
        preventive={"policy": "age", "interval": 1000.0},
        upgrade=upgrade(1010.0, W([1000.0, 2.0], gamma=9000.0)),
    )
    t = np.array([999.0, 1000.0, 1009.0, 1010.0, 1029.0, 1029.999, 1030.0])
    np.testing.assert_allclose(
        rbd.point_unavailability(t),
        [0, 0.16, 0.16, 0.16, 0.16, 0.16, 0],
        atol=1e-12,
    )
    t = np.array([1000.0, 1001.0, 1010.0, 1011.0, 2010.0, 2011.0, 2030.0])
    np.testing.assert_allclose(
        rbd.expected_events(np.append(t, 2031.0)).node_preventive["a"],
        [0, 0.8, 0.8, 1.64, 1.64, 2.48, 2.48, 2.64],
        atol=1e-12,
    )


def found_by_tests(t, lam_at, interval, at):
    """A memoryless unit with hidden failures, tested every ``interval``
    and renewed in no time when found failed, and replaced at ``at``:
    up with probability ``exp(-lambda (t - last))``, ``last`` its last
    test or the upgrade."""
    t = np.asarray(t, dtype=float)
    last = np.floor(t / interval) * interval
    last = np.where((t >= at) & (last < at), at, last)
    return np.exp(-np.where(t < at, lam_at(0.0), lam_at(at)) * (t - last))


def test_a_memoryless_tested_unit_against_its_closed_form():
    lam, new, at = 1 / 200.0, 1 / 800.0, 420.0
    rbd = one(
        E([lam]),
        "instant",
        inspection=TESTS,
        upgrade=upgrade(at, E([new])),
    )
    t = np.array([0.0, 10.0, 49.9, 50.1, 419.9, 420.0, 430.0, 449.9, 450.1])
    t = np.concatenate([t, [700.0, 999.0]])

    def rate_at(s):
        return lam if s < at else new

    np.testing.assert_allclose(
        rbd.point_availability(t),
        found_by_tests(t, rate_at, 50.0, at),
        atol=1e-9,
    )
    # The unit in service at the upgrade is replaced: working, a
    # preventive action; failed unseen, it is never found.
    events = rbd.expected_events(1000.0)
    up = float(np.exp(-lam * (at - 400.0)))
    assert events.node_preventive["a"] == pytest.approx(up, rel=1e-9)


# -- the simulation -------------------------------------------------------


@pytest.mark.parametrize(
    "more, states",
    [
        (
            {"preventive": {**AGE, "duration": FIXED([3.0])}},
            (
                None,
                {"a": NodeState(age=100.0)},
                {"a": NodeState(alive=False, down_for=2.0)},
                {"a": NodeState(alive=False, down_for=1.0, maintenance=True)},
            ),
        ),
        (
            {
                "preventive": {**AGE, "duration": E([1 / 5.0])},
                "repair": None,
                "repairability": FIXED([7.0]),
            },
            (None, {"a": NodeState(age=100.0)}),
        ),
        (
            {"inspection": TESTS, "repairability": "instant"},
            (None, {"a": NodeState(age=100.0, since_scheduled=30.0)}),
        ),
    ],
    ids=["age, fixed replacement", "age, fixed repair", "tests"],
)
def test_the_simulation_agrees_from_new_and_from_a_state(more, states):
    more = {key: value for key, value in more.items() if value is not None}
    repair = more.pop("repairability", None)
    rbd = one(repair=repair, upgrade=upgrade(cost=50.0), **more)
    T = 1000.0
    for seed, state in enumerate(states, start=1):
        run = plain_run(rbd, T, seed, state)
        interval = run.mean_availability_interval()
        exact = rbd.mission_availability(T, state=state)
        assert abs(interval.estimate - exact) <= Z * interval.standard_error
        cost = rbd.expected_cost(T, state=state)
        assert abs(run.cost.sample_mean - cost.mean) <= (
            Z * run.cost.sample_se
        )


def test_its_npv_follows_its_events():
    rbd = one(
        preventive={**AGE, "duration": FIXED([3.0])},
        upgrade=upgrade(cost=50.0),
    )
    T = 1000.0
    priced = rbd.expected_npv(T, discount_rate=0.0)
    assert priced.cost == pytest.approx(rbd.expected_cost(T).mean, rel=1e-9)
    assert priced.cost_by_category["capital"] == pytest.approx(50.0)


# -- the unit kept in service -----------------------------------------------


def lives(old, new, **more):
    return one(
        FIXED([old]),
        "instant",
        upgrade=upgrade(life=FIXED([new]), **more),
    )


@pytest.mark.parametrize("keep, failures", [(False, 1.0), (True, 2.0)])
def test_kept_in_service_the_old_unit_runs_to_its_failure(keep, failures):
    # Lives of exactly 300 and, from 400, 1000: replaced at 400, the unit
    # put in at 300 never fails by 1000; kept, it fails at 600, and the
    # unit put in then has the new life.
    rbd = lives(300.0, 1000.0, replace_in_service=not keep)
    counted = rbd.cost(1000.0, mc_samples=50, seed=1)
    np.testing.assert_array_equal(counted.samples, 6.0 * failures)


KEPT_STATES = (
    None,
    {"a": NodeState(age=100.0)},
    {"a": NodeState(alive=False, down_for=2.0)},
)


@pytest.mark.parametrize(
    "more, states",
    [
        ({}, KEPT_STATES),
        ({"preventive": AGE}, KEPT_STATES),
        (
            {"preventive": {**AGE, "duration": FIXED([3.0])}},
            KEPT_STATES
            + ({"a": NodeState(alive=False, down_for=1.0, maintenance=True)},),
        ),
    ],
    ids=["no task", "age, in no time", "age, a fixed time"],
)
def test_kept_in_service_its_own_life_is_the_component_over_a_horizon(
    more, states
):
    # Each unit has the life in service when it is put in: to its own
    # life, the renewal equation split at the upgrade is the component's
    # own, but for rounding, as are its replacements one after another.
    kept = one(upgrade=upgrade(life=LIFE, replace_in_service=False), **more)
    alone = one(**more)
    t = np.concatenate([np.linspace(0.0, 1000.0, 2001), [151.0, 152.9]])
    for state in states:
        np.testing.assert_allclose(
            kept.point_availability(t, state=state),
            alone.point_availability(t, state=state),
            rtol=0.0,
            atol=1e-12,
        )
        mine = kept.expected_events(1000.0, state=state)
        theirs = alone.expected_events(1000.0, state=state)
        for name in ("node_failures", "node_preventive"):
            assert getattr(mine, name)["a"] == pytest.approx(
                getattr(theirs, name)["a"], rel=1e-12, abs=1e-12
            )
        assert kept.expected_npv(
            1000.0, discount_rate=1e-3, state=state
        ).npv == pytest.approx(
            alone.expected_npv(1000.0, discount_rate=1e-3, state=state).npv,
            rel=1e-12,
        )


@pytest.mark.parametrize(
    "takes",
    ["instant", FIXED([3.0]), E([1 / 5.0])],
    ids=["in no time", "a fixed time", "a time that varies"],
)
@pytest.mark.parametrize("state", KEPT_STATES, ids=["new", "old", "down"])
def test_kept_in_service_a_life_the_same_as_its_own(takes, state):
    # The same life as another model: the units put in from the upgrade on
    # are followed from when each is, and are to come to the component's own.
    more = {"preventive": {**AGE, "duration": takes}}
    same = upgrade(life=W([300, 2.0]), replace_in_service=False)
    kept, alone = one(upgrade=same, **more), one(**more)
    t = np.concatenate([np.linspace(1.0, 1000.0, 1000), [600.1, 903.5]])
    np.testing.assert_allclose(
        kept.point_unavailability(t, state=state),
        alone.point_unavailability(t, state=state),
        rtol=1e-4,
    )
    mine = kept.expected_events(1000.0, state=state)
    theirs = alone.expected_events(1000.0, state=state)
    for name in ("node_failures", "node_preventive", "node_downtime"):
        assert getattr(mine, name)["a"] == pytest.approx(
            getattr(theirs, name)["a"], rel=1e-5
        )


def test_kept_in_service_its_own_life_with_a_varying_replacement_time():
    # A replacement of an exponential time: the replacements one after
    # another are followed exactly only while each unit surely starts on
    # one side of the upgrade, the grid taking the rest, so the integrals
    # agree to the grid's precision.
    more = {"preventive": {**AGE, "duration": E([1 / 5.0])}}
    kept = one(
        LIFE,
        FIXED([7.0]),
        upgrade=upgrade(life=LIFE, replace_in_service=False),
        **more,
    )
    alone = one(LIFE, FIXED([7.0]), **more)
    for state in (None, {"a": NodeState(age=100.0)}):
        assert kept.mission_availability(1000.0, state=state) == pytest.approx(
            alone.mission_availability(1000.0, state=state)
        )
        assert kept.expected_cost(1000.0, state=state).mean == pytest.approx(
            alone.expected_cost(1000.0, state=state).mean, rel=1e-6
        )


def kept_chain(t, lam, new, mu, at, up_at):
    """A memoryless unit kept in service at ``at``, up then with
    probability ``up_at``: the old unit up fails at ``lam``, a repair
    ends at ``mu``, and every unit put in from ``at`` fails at ``new``
    (states: the old unit up, down, a new unit up)."""
    from scipy.linalg import expm

    Q = np.array(
        [[-lam, lam, 0.0], [0.0, -mu, mu], [0.0, new, -new]], dtype=float
    )
    start = np.array([up_at, 1.0 - up_at, 0.0])
    return np.array(
        [(start @ expm(Q * (s - at)))[[0, 2]].sum() for s in np.ravel(t)]
    )


def test_a_memoryless_unit_kept_in_service_against_its_chain():
    lam, new, mu, at = 1 / 200.0, 1 / 800.0, 1 / 10.0, 400.0
    rbd = one(
        E([lam]),
        E([mu]),
        upgrade=upgrade(at, E([new]), replace_in_service=False),
    )
    before = np.array([0.0, 50.0, 200.0, 399.9])
    after = np.array([400.1, 420.0, 520.0, 600.0, 999.0])
    up_at = two_state(at, lambda s: lam, mu, at)
    np.testing.assert_allclose(
        rbd.point_availability(before),
        two_state(before, lambda s: lam, mu, at),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        rbd.point_availability(after),
        kept_chain(after, lam, new, mu, at, float(up_at)),
        atol=3e-7,
    )


@pytest.mark.parametrize(
    "more, states",
    [
        ({}, KEPT_STATES),
        (
            {"preventive": {**AGE, "duration": FIXED([3.0])}},
            KEPT_STATES
            + ({"a": NodeState(alive=False, down_for=1.0, maintenance=True)},),
        ),
        (
            {
                "preventive": {**AGE, "duration": E([1 / 5.0])},
                "repairability": FIXED([7.0]),
            },
            (None, {"a": NodeState(age=100.0)}),
        ),
    ],
    ids=["no task", "age, fixed replacement", "age, fixed repair"],
)
def test_kept_in_service_the_simulation_agrees(more, states):
    more = dict(more)
    repair = more.pop("repairability", None)
    rbd = one(
        repair=repair,
        upgrade=upgrade(cost=50.0, replace_in_service=False),
        **more,
    )
    T = 1000.0
    for seed, state in enumerate(states, start=1):
        run = plain_run(rbd, T, seed, state)
        interval = run.mean_availability_interval()
        exact = rbd.mission_availability(T, state=state)
        assert abs(interval.estimate - exact) <= Z * interval.standard_error
        cost = rbd.expected_cost(T, state=state)
        assert abs(run.cost.sample_mean - cost.mean) <= (
            Z * run.cost.sample_se
        )


@pytest.mark.parametrize(
    "more",
    [
        {},
        {"preventive": {**AGE, "duration": FIXED([3.0])}},
        {"preventive": BLOCK},
        {"inspection": TESTS, "repairability": "instant"},
    ],
    ids=["no task", "age replacement", "block replacement", "tests"],
)
def test_a_unit_kept_in_service_is_worked_out_over_a_horizon(more):
    more = dict(more)
    repair = more.pop("repairability", None)
    rbd = one(repair=repair, upgrade=upgrade(replace_in_service=False), **more)
    report = rbd.analysis_routes()
    for name in ("point_availability", "expected_cost", "expected_npv"):
        assert report[name].route == routes.NUMERICAL


@pytest.mark.parametrize(
    "more",
    [{}, {"preventive": AGE}, {"preventive": BLOCK}],
    ids=["no task", "age replacement", "block replacement"],
)
def test_a_unit_kept_in_service_is_not_followed_from_its_long_run(more):
    # (It was given its long run after the upgrade, from the start on.)
    rbd = one(upgrade=upgrade(replace_in_service=False), **more)
    with pytest.raises(NotImplementedError, match="give its age now"):
        rbd.point_availability([100.0], state="stationary")


def test_a_unit_kept_in_service_with_tests_that_take_time_is_worked_out():
    rbd = one(
        repair="instant",
        inspection={**TESTS, "duration": FIXED([1.0])},
        upgrade=upgrade(replace_in_service=False),
    )
    report = rbd.analysis_routes()
    for name in ("point_availability", "expected_cost", "expected_npv"):
        assert report[name].route == routes.NUMERICAL
    for name in ("availability", "cost"):
        assert report[name].route == routes.SIMULATED
    assert math.isfinite(rbd.mission_availability(600.0))
    rbd.availability(600.0, mc_samples=20, seed=1)


# -- kept in service under block replacement or tests ----------------------


@pytest.mark.parametrize(
    "more, at, states",
    [
        ({"preventive": BLOCK}, 400.0, KEPT_STATES),
        ({"preventive": BLOCK}, 100.0, KEPT_STATES),
        (
            {"preventive": {**BLOCK, "duration": FIXED([3.0])}},
            400.0,
            KEPT_STATES
            + ({"a": NodeState(alive=False, down_for=1.0, maintenance=True)},),
        ),
        (
            {"inspection": TESTS, "repairability": "instant"},
            400.0,
            (None, {"a": NodeState(age=100.0, since_scheduled=30.0)}),
        ),
        (
            {"inspection": TESTS, "repairability": "instant"},
            420.0,
            (None, {"a": NodeState(age=100.0, since_scheduled=30.0)}),
        ),
    ],
    ids=[
        "block",
        "block, upgraded before its first block time",
        "block, a fixed replacement",
        "tests, upgraded at a test",
        "tests, between tests",
    ],
)
def test_kept_in_service_its_own_life_is_the_component_with_its_task(
    more, at, states
):
    # The stretch (or tests) holding the upgrade is the component's own,
    # less what the units started from the upgrade bring with the old
    # life, plus what they bring with the new: to the same life, the
    # component to rounding (a plan of equal stretches is block
    # replacement on that period to rounding; the tested unit's renewals
    # are followed to 1e-13 of their long run).
    more = dict(more)
    repair = more.pop("repairability", None)
    kept = one(
        repair=repair,
        upgrade=upgrade(at, life=LIFE, replace_in_service=False),
        **more,
    )
    alone = one(repair=repair, **more)
    t = np.concatenate([np.linspace(0.0, 1000.0, 2001), [151.0, 421.0]])
    for state in states:
        np.testing.assert_allclose(
            kept.point_availability(t, state=state),
            alone.point_availability(t, state=state),
            rtol=0.0,
            atol=1e-12,
        )
        mine = kept.expected_events(1000.0, state=state)
        theirs = alone.expected_events(1000.0, state=state)
        for name in ("node_failures", "node_preventive", "node_corrective"):
            assert getattr(mine, name)["a"] == pytest.approx(
                getattr(theirs, name)["a"], rel=1e-12, abs=1e-12
            )
        assert kept.expected_npv(
            1000.0, discount_rate=1e-3, state=state
        ).npv == pytest.approx(
            alone.expected_npv(1000.0, discount_rate=1e-3, state=state).npv,
            rel=1e-12,
        )


def test_kept_with_tests_whose_dates_are_not_round_numbers():
    # Tested every 0.7 or every half of a unit of time, the same unit: units
    # that go into service just as a test's interval ends are of the next.
    def down(T, times):
        unit = one(
            W([8.0 * T, 3.0]),
            repair=E([1.4 / T]),
            inspection={"interval": T},
            upgrade=upgrade(
                3 * T, W([4.0 * T, 2.0]), replace_in_service=False
            ),
        )
        return np.append(
            unit.point_unavailability(times * T),
            unit.expected_failures(times[-1] * T),
        )

    times = np.array([3.5, 4.0, 4.5, 5.0, 6.0, 12.0, 24.0, 24.5])
    np.testing.assert_allclose(down(0.7, times), down(0.5, times), rtol=1e-9)


def test_a_memoryless_unit_kept_with_its_tests_against_its_closed_form():
    # Tests every 50 in no time: up with probability exp(-lambda s), s
    # since the last test, lambda the life of the unit in service, which
    # is the new one once a test after the upgrade has renewed it. Kept
    # at 420, the unit up at its test at 400 is old until it fails and is
    # found (at 450 at the soonest).
    lam, new, at = 1 / 200.0, 1 / 800.0, 420.0
    rbd = one(
        E([lam]),
        "instant",
        inspection=TESTS,
        upgrade=upgrade(at, E([new]), replace_in_service=False),
    )

    def closed(x):
        # From the last test u: the unit then is old if no test in
        # (at, u] renewed it: with no test since the upgrade, or found
        # working at every one, the old unit carrying on.
        x = np.asarray(x, dtype=float)
        last = np.floor(x / 50.0) * 50.0
        tests = np.maximum((last - 400.0) / 50.0, 0.0)  # since the upgrade
        # P(the old unit still in service at u) = exp(-lam (u - 400)).
        old = np.where(last > 400.0, np.exp(-lam * (last - 400.0)), 1.0)
        s = x - last
        return np.where(
            x < at,
            np.exp(-lam * s),
            np.where(
                tests > 0,
                old * np.exp(-lam * s) + (1.0 - old) * np.exp(-new * s),
                np.exp(-lam * s),
            ),
        )

    t = np.array([10.0, 399.0, 419.0, 421.0, 449.9, 450.1, 499.0, 777.0])
    np.testing.assert_allclose(
        rbd.point_availability(t), closed(t), atol=1e-12
    )


@pytest.mark.parametrize("at", [30.0, 50.0, 420.0])
def test_kept_with_its_tests_from_the_long_run_test_by_test(at):
    # In the long run at 0, just tested, the unit in service has been
    # through j tests with a chance in proportion to R(j T). From there it
    # is followed from each test to the next: the life in service, the tests
    # it has been through, and the units found failed, renewed with the life
    # in service then.
    T, j = 50.0, np.arange(80)
    old = np.exp(-((j * T / 300.0) ** 2))
    rbd = one(
        W([300, 2.0]),
        "instant",
        inspection=TESTS,
        upgrade=upgrade(at, W([900, 2.0]), replace_in_service=False),
    )
    scale = np.array([[300.0], [900.0]])
    units, test, found, up, failures = (
        np.array([old, 0.0 * old]),
        0,
        0.0,
        [],
        [],
    )
    units /= old.sum()

    def left(s):
        """The units still up ``s`` after the last test."""
        gone = ((j * T + s) / scale) ** 2 - (j * T / scale) ** 2
        return units * np.exp(-gone)

    t = np.array([0.0, 10.0, 49.0, 60.0, 419.0, 470.0, 777.0, 2020.0])
    for x in t:
        while (test + 1) * T < x:
            test, ended = test + 1, left(T)
            units = np.c_[np.zeros(2), ended[:, :-1]]
            units[int(test * T >= at), 0] = 1.0 - ended.sum()
            found += 1.0 - ended.sum()
        up.append(left(x - test * T).sum())
        failures.append(found + 1.0 - up[-1])
    np.testing.assert_allclose(
        rbd.point_availability(t, state="stationary"), up, rtol=1e-7
    )
    events = rbd.expected_events(t[1:], state="stationary")
    np.testing.assert_allclose(
        events.node_failures["a"], failures[1:], rtol=1e-7
    )


@pytest.mark.parametrize(
    "more, at, states",
    [
        ({"preventive": BLOCK}, 400.0, KEPT_STATES),
        ({"preventive": BLOCK}, 100.0, KEPT_STATES),
        (
            {"preventive": {**BLOCK, "duration": FIXED([3.0])}},
            400.0,
            KEPT_STATES
            + ({"a": NodeState(alive=False, down_for=1.0, maintenance=True)},),
        ),
        (
            {"inspection": TESTS, "repairability": "instant"},
            400.0,
            (None, {"a": NodeState(age=100.0, since_scheduled=30.0)}),
        ),
    ],
    ids=[
        "block",
        "block, before its first block time",
        "block, a fixed replacement",
        "tests",
    ],
)
def test_kept_in_service_with_its_task_the_simulation_agrees(more, at, states):
    more = dict(more)
    repair = more.pop("repairability", None)
    rbd = one(
        repair=repair,
        upgrade=upgrade(at, cost=50.0, replace_in_service=False),
        **more,
    )
    T = 1000.0
    for seed, state in enumerate(states, start=1):
        run = plain_run(rbd, T, seed, state)
        interval = run.mean_availability_interval()
        exact = rbd.mission_availability(T, state=state)
        assert abs(interval.estimate - exact) <= Z * interval.standard_error
        cost = rbd.expected_cost(T, state=state)
        assert abs(run.cost.sample_mean - cost.mean) <= (
            Z * run.cost.sample_se
        )


# -- replaced at the upgrade, tests that take time or miss -----------------

TIMED = {**TESTS, "duration": FIXED([5.0])}
MISSING = {**TESTS, "coverage": 0.5, "full_test": 200.0}


@pytest.mark.parametrize(
    "life, new, repair, tests, at, states",
    [
        (
            LIFE,
            NEW,
            FIXED([7.0]),
            TIMED,
            402.0,
            (
                None,
                {"a": NodeState(age=100.0, since_scheduled=30.0)},
                {"a": NodeState(alive=False, down_for=2.0)},
            ),
        ),
        (LIFE, NEW, "instant", MISSING, 400.0, (None,)),
        (E([1 / 200.0]), E([1 / 800.0]), "instant", MISSING, 400.0, (None,)),
    ],
    ids=[
        "tests and repairs of fixed lengths",
        "tests that miss",
        "memoryless",
    ],
)
def test_tested_and_replaced_the_simulation_agrees(
    life, new, repair, tests, at, states
):
    # Replaced at the upgrade if up or failed unseen; off line for its
    # test (402 falls in the test at 400), once the test is over; found
    # failed, once its test and repair are.
    rbd = one(
        life,
        repair,
        inspection=tests,
        upgrade=upgrade(at, new, cost=50.0),
    )
    T = 1000.0
    for seed, state in enumerate(states, start=1):
        run = plain_run(rbd, T, seed, state)
        interval = run.mean_availability_interval()
        exact = rbd.mission_availability(T, state=state)
        assert abs(interval.estimate - exact) <= Z * interval.standard_error
        cost = rbd.expected_cost(T, state=state)
        assert abs(run.cost.sample_mean - cost.mean) <= (
            Z * run.cost.sample_se
        )


def test_a_memoryless_unit_replaced_with_tests_that_miss_is_a_new_one():
    # Memoryless, every unit is replaced at 400, a full test's time (not
    # done then): from there it is a unit of the new life new at 0, whose
    # full tests fall alike.
    rbd = one(
        E([1 / 200.0]),
        "instant",
        inspection=MISSING,
        upgrade=upgrade(400.0, E([1 / 800.0])),
    )
    fresh = one(E([1 / 800.0]), "instant", inspection=MISSING)
    t = np.array([401.0, 449.0, 451.0, 600.0, 777.0, 999.0])
    np.testing.assert_allclose(
        rbd.point_availability(t),
        fresh.point_availability(t - 400.0),
        atol=1e-12,
    )
    assert rbd.mission_availability(1000.0) * 1000.0 == pytest.approx(
        one(
            E([1 / 200.0]), "instant", inspection=MISSING
        ).mission_availability(400.0)
        * 400.0
        + fresh.mission_availability(600.0) * 600.0,
        rel=1e-8,  # the integrals' tolerance (_quadrature.TOLERANCE)
    )


def test_tests_of_varying_length_are_worked_out():
    rbd = one(
        inspection={**TESTS, "duration": LN([1.5, 0.3])},
        upgrade=upgrade(),
    )
    route = rbd.analysis_routes()["point_availability"]
    assert route.route == routes.NUMERICAL
    assert math.isfinite(rbd.mission_availability(1000.0))
    rbd.availability(1000.0, mc_samples=20, seed=1)


# -- tests or repairs of varying length, and kept with timed tests -------

TIMED_TEST = LN([1.5, 0.3])  # mean 4.7, over by 37 but for 1e-12
TIMED_REPAIR = LN([2.0, 0.5])  # mean 8.4
STATES = (
    None,
    {"a": NodeState(age=100.0, since_scheduled=30.0)},
    {"a": NodeState(alive=False, down_for=2.0)},
)


@pytest.mark.parametrize(
    "repair, tests",
    [
        (FIXED([7.0]), {**TESTS, "duration": FIXED([5.0])}),
        (TIMED_REPAIR, {**TESTS, "duration": FIXED([5.0])}),
        (FIXED([7.0]), {**TESTS, "duration": TIMED_TEST}),
        (TIMED_REPAIR, {**TESTS, "duration": TIMED_TEST}),
        ("instant", MISSING),
    ],
    ids=["fixed", "repair varies", "test varies", "both vary", "tests miss"],
)
def test_kept_with_timed_tests_its_own_life_is_the_component(repair, tests):
    # The component's own curve, less the curve from the first units put
    # in from the upgrade with the old life, plus the same with the new:
    # to the same life, the two cancel to rounding.
    kept = one(
        repair=repair,
        inspection=tests,
        upgrade=upgrade(402.0, LIFE, replace_in_service=False),
    )
    alone = one(repair=repair, inspection=tests)
    t = np.concatenate([np.linspace(0.0, 1000.0, 401), [402.0, 403.0]])
    states = STATES if "coverage" not in tests else (None,)
    for state in states:
        np.testing.assert_allclose(
            kept.point_availability(t, state=state),
            alone.point_availability(t, state=state),
            rtol=0.0,
            atol=1e-12,
        )
        mine = kept.expected_events(1000.0, state=state)
        theirs = alone.expected_events(1000.0, state=state)
        for name in ("node_failures", "node_preventive", "node_corrective"):
            assert getattr(mine, name)["a"] == pytest.approx(
                getattr(theirs, name)["a"], rel=1e-12, abs=1e-12
            )
        assert kept.expected_cost(1000.0, state=state).mean == pytest.approx(
            alone.expected_cost(1000.0, state=state).mean, rel=1e-12
        )


def kept_repaired_chain(x, lam, new, at, R, T):
    """A memoryless unit kept at its upgrade, tested every ``T`` in no
    time (finding every failure) and repaired in ``R < T``: at each test
    it is working with the old life, the new one, or found failed, and
    the unit put in ``R`` later has the life in service then. ``x`` at
    most ``n T`` for the tests' count ``n``: its point availability."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    old, fresh, failed = 1.0, 0.0, 0.0
    for n in range(int(np.ceil(x.max() / T)) + 1):
        lo = n * T
        rate = new if lo + R >= at else lam
        s = x - lo
        inside = (s >= 0.0) & (s < T)
        back = np.where(s >= R, np.exp(-rate * np.maximum(s - R, 0.0)), 0.0)
        out[inside] = (
            old * np.exp(-lam * s[inside])
            + fresh * np.exp(-new * s[inside])
            + failed * back[inside]
        )
        # At the next test.
        kept_old = old * math.exp(-lam * T)
        kept_new = fresh * math.exp(-new * T)
        renewed = failed * math.exp(-rate * (T - R))
        if rate == new:
            kept_new += renewed
        else:
            kept_old += renewed
        old, fresh = kept_old, kept_new
        failed = 1.0 - old - fresh
    return out


def test_a_memoryless_unit_kept_with_repairs_in_time_against_its_chain():
    # Upgraded at 402: the failure found at 350 is back at 357 with the
    # old life, the one found at 400 at 407 with the new. On the grid
    # (h = T / 2000) the walk's restarts fall on its points, and a
    # memoryless life's survival split between two points errs by at most
    # (lambda h)^2 / 8 = 2e-9 of a restart's chance: 1e-8 over the
    # horizon's few restarts.
    lam, new, at, R = 1 / 200.0, 1 / 800.0, 402.0, 7.0
    rbd = one(
        E([lam]),
        FIXED([R]),
        inspection=TESTS,
        upgrade=upgrade(at, E([new]), replace_in_service=False),
    )
    t = np.array([10.0, 356.0, 358.0, 401.0, 406.0, 408.0, 451.0, 999.0])
    np.testing.assert_allclose(
        rbd.point_availability(t),
        kept_repaired_chain(t, lam, new, at, R, 50.0),
        rtol=0.0,
        atol=1e-8,
    )


@pytest.mark.parametrize(
    "repair, tests, kept, states",
    [
        (TIMED_REPAIR, {**TESTS, "duration": TIMED_TEST}, False, STATES),
        (FIXED([7.0]), {**TESTS, "duration": TIMED_TEST}, False, STATES),
        (TIMED_REPAIR, {**TESTS, "duration": TIMED_TEST}, True, STATES),
        (FIXED([7.0]), {**TESTS, "duration": FIXED([5.0])}, True, STATES),
        ("instant", MISSING, True, (None,)),
    ],
    ids=[
        "replaced, both vary",
        "replaced, the test varies",
        "kept, both vary",
        "kept, fixed lengths",
        "kept, tests that miss",
    ],
)
def test_varying_or_kept_the_simulation_agrees(repair, tests, kept, states):
    # Upgraded at 402, in the test from 400.
    rbd = one(
        LIFE,
        repair,
        inspection=tests,
        upgrade=upgrade(402.0, NEW, cost=50.0, replace_in_service=not kept),
    )
    T = 1000.0
    for seed, state in enumerate(states, start=1):
        run = plain_run(rbd, T, seed, state)
        interval = run.mean_availability_interval()
        exact = rbd.mission_availability(T, state=state)
        assert abs(interval.estimate - exact) <= Z * interval.standard_error
        cost = rbd.expected_cost(T, state=state)
        assert abs(run.cost.sample_mean - cost.mean) <= (
            Z * run.cost.sample_se
        )


# -- refusals and the spec ----------------------------------------------------


@pytest.mark.parametrize(
    "at, tests, found", [(402.0, 10, 2), (400.0, 9, 2), (460.0, 10, 1)]
)
def test_a_unit_off_line_for_its_test_is_replaced_once_it_is_back(
    at, tests, found
):
    # Tested every 50 for 5, repaired in no time; the old unit never
    # fails, the new one 30 after it is put in. Upgraded at 402, in the
    # test from 400, the unit is replaced at 405 and fails at 435 (found
    # at 450, back at 455) and 485 (found at 500). At 400 it is replaced
    # before that test, which is not done, and fails at 430 and 485. At
    # 460 it fails at 490 (found at 500). By 520: the tests done, at 1
    # each, and the repair of each failure found, at 6.
    rbd = one(
        FIXED([1e6]),
        "instant",
        inspection={**TESTS, "duration": FIXED([5.0])},
        upgrade=upgrade(at, FIXED([30.0])),
    )
    counted = rbd.cost(520.0, mc_samples=5, seed=1)
    np.testing.assert_array_equal(counted.samples, tests * 1.0 + 6.0 * found)


def test_its_tests_calendar_is_its_own_but_it_has_no_long_run_state():
    rbd = one(inspection=TESTS, repair="instant", upgrade=upgrade())
    rbd.mission_availability(
        500.0, state={"a": NodeState(age=10.0, since_scheduled=10.0)}
    )
    with pytest.raises(ValueError, match="no long-run state"):
        rbd.mission_availability(
            500.0, state={"a": NodeState(stationary=True)}
        )


def test_the_option_is_saved_and_a_plan_writes_it():
    rbd = one(
        preventive=AGE,
        upgrade=upgrade(replace_in_service=False, cost=5.0),
    )
    again = rbd_from_dict(rbd_to_dict(rbd))
    assert again._upgrades["a"].kept
    task = Upgrade(at=400.0, life=NEW, replace_in_service=False)
    assert task.spec() == {
        "at": 400.0,
        "reliability": own(NEW),
        "replace_in_service": False,
    }
    assert "replace_in_service" not in Upgrade(at=1.0, life=NEW).spec()


def test_the_upgrade_takes_age_replacement_and_tests_together_with_none_else():
    with pytest.raises(ValueError, match="a preventive task other than"):
        one(
            preventive={
                "policy": "condition",
                "interval": 100.0,
                "threshold": 0.1,
            },
            upgrade=upgrade(),
        )
    assert math.isfinite(
        one(preventive=AGE, upgrade=upgrade()).mission_availability(500.0)
    )


def test_a_tested_unit_kept_at_its_upgrade_does_not_depend_on_what_follows():
    # The units put in after the later tests are followed with it, and there
    # are none of them before: only rounding, which nothing may be measured by
    # (it once made the unavailability 2% wrong, and its rate twice what it is,
    # where values were asked for some tests later too).
    G = surv.Gamma.from_params
    rbd = one(
        G([2.0, 0.00176]),
        FIXED(67.0),
        inspection={"interval": 958.0, "duration": FIXED(40.0), "offset": 597},
        upgrade=upgrade(1583.0, G([2.0, 0.00116]), replace_in_service=False),
    )
    x = np.array([1000.0, 1500.0, 1650.0, 1700.0, 1800.0, 2000.0, 2300.0])
    for value in (rbd.point_unavailability, rbd.failure_frequency):
        alone = value(x)
        for later in (3500.0, 4457.0, 9000.0):
            np.testing.assert_allclose(
                value(np.append(x, later))[:-1], alone, rtol=1e-9
            )
