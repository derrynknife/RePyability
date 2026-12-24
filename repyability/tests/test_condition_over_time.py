"""Replacement on condition over time (#161): a component inspected every
interval, and replaced at an inspection when it is more likely than a
threshold to fail before the next, followed from new (or from a state) one
inspection interval at a time, with the units each inspection keeps by age.
Checked against block replacement (a threshold of 0 replaces at every
inspection), its long-run values, the inspection that decides on the unit
in service at the start at its exact age, and the simulation."""

import math

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.optimize import brentq

from repyability import NodeState, RepairableRBD
from repyability.rbd import _runs
from repyability.rbd import routes as r

W, E, LN, FIXED = (
    surv.Weibull.from_params,
    surv.Exponential.from_params,
    surv.LogNormal.from_params,
    surv.ExactEventTime.from_params,
)
LIFE, REPAIR, INTERVAL = W([1000.0, 2.5]), LN([2.0, 0.5]), 200.0
SHARED = ("replace", "preventive")


def unit(policy="condition", threshold=0.2):
    preventive = {
        "interval": INTERVAL,
        "policy": policy,
        "duration": E([1 / 4.0]),
        "cost": 20.0,
    }
    if policy == "condition":
        preventive.update(threshold=threshold, inspection_cost=3.0)
    return {
        "reliability": LIFE,
        "repairability": REPAIR,
        "replace_cost": 50.0,
        "preventive": preventive,
    }


def single(spec):
    return RepairableRBD([("s", "c"), ("c", "t")], {"c": spec})


def categories(cost) -> dict:
    return {key: float(np.ravel(v)[0]) for key, v in cost.by_category.items()}


TIMES = np.array([50.0, 199.0, 200.0, 201.0, 650.0, 1000.0, 1999.0, 5000.0])


@pytest.mark.parametrize(
    "state",
    [None, {"c": NodeState(age=30.0, since_scheduled=50.0)}],
    ids=["new", "from a state"],
)
def test_a_threshold_of_0_is_block_replacement(state):
    # Every unit up at an inspection is then replaced.
    kw = {} if state is None else {"state": state}
    condition, block = single(unit(threshold=0.0)), single(unit("block"))
    np.testing.assert_allclose(
        condition.point_availability(TIMES, **kw),
        block.point_availability(TIMES, **kw),
        atol=1e-12,
    )
    ours = categories(condition.expected_cost(3000.0, **kw))
    theirs = categories(block.expected_cost(3000.0, **kw))
    for key in SHARED:
        assert ours[key] == pytest.approx(theirs[key], rel=1e-9)
    # Charged at each inspection the unit is up at: each replacement's.
    assert ours["inspection"] / 3.0 == pytest.approx(
        ours["preventive"] / 20.0, rel=1e-9
    )


@pytest.mark.parametrize("phase", [0.0, 70.0])
@pytest.mark.parametrize("threshold", [0.05, 0.2, 0.5])
def test_it_settles_into_its_long_run_cycle(threshold, phase):
    # From its long-run state, every interval is alike: the values over whole
    # intervals are the long-run ones.
    # Over [T, 4T): at phase 0 the inspection at the start is past.
    rbd = single(unit(threshold=threshold))
    state = {"c": NodeState(stationary=True, since_scheduled=phase)}
    ends = np.array([INTERVAL, 4 * INTERVAL])
    mission = np.ravel(rbd.mission_availability(ends, state=state))
    up = (ends[1] * mission[1] - ends[0] * mission[0]) / (3 * INTERVAL)
    assert up == pytest.approx(rbd.mean_availability(), abs=2e-6)
    cost = np.ravel(rbd.expected_cost(ends, state=state).total)
    rate = (cost[1] - cost[0]) / (3 * INTERVAL)
    assert rate == pytest.approx(rbd.expected_cost_rate(), rel=2e-6)
    # It repeats from one interval to the next.
    later = rbd.point_availability(TIMES[:4] + 7 * INTERVAL, state=state)
    np.testing.assert_allclose(
        rbd.point_availability(TIMES[:4], state=state), later, atol=1e-10
    )


def threshold_age(threshold: float) -> float:
    """The age from which an inspection replaces the unit."""

    def likely(age):
        return 1.0 - LIFE.sf(age + INTERVAL) / LIFE.sf(age) - threshold

    return brentq(likely, 1.0, 5000.0, xtol=1e-12)


@pytest.mark.parametrize("side", [-1.0, 1.0], ids=["kept", "replaced"])
def test_the_first_inspection_decides_at_the_unit_s_own_age(side):
    # The unit in service at the start reaches its first inspection at its
    # own age, however it falls on the grid: just short of the threshold
    # age it is kept, just past it replaced (if it has not failed).
    phase = 50.0
    first = INTERVAL - phase
    age = threshold_age(0.2) - first + side * 1e-3
    rbd = single(unit(threshold=0.2))
    state = {"c": NodeState(age=age, since_scheduled=phase)}
    replaced = categories(rbd.expected_cost(first + 1.0, state=state))
    unfailed = LIFE.sf(age + first) / LIFE.sf(age)
    expected = unfailed if side > 0 else 0.0
    assert replaced["preventive"] / 20.0 == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "state",
    [
        None,
        {"c": NodeState(age=700.0, since_scheduled=50.0)},
        {"c": NodeState(alive=False, down_for=1.0, since_scheduled=150.0)},
    ],
    ids=["new", "up and kept so far", "in a repair"],
)
def test_against_the_simulation(state):
    rbd = single(unit())
    kw = {} if state is None else {"state": state}
    horizon, n = 1400.0, 8_000
    mission = float(np.ravel(rbd.mission_availability(horizon, **kw))[0])
    failures = float(np.ravel(rbd.expected_failures(horizon, **kw))[0])
    costs = categories(rbd.expected_cost(horizon, **kw))
    simulated = rbd.availability(
        horizon, mc_samples=n, seed=5, control_variate=False, **kw
    )
    up = np.asarray(simulated.uptimes, dtype=float).ravel() / horizon
    assert mission == pytest.approx(up.mean(), abs=4 * up.std() / np.sqrt(n))
    counted = simulated.system_failures / n
    assert failures == pytest.approx(counted, abs=4 * np.sqrt(failures / n))
    cost = simulated.cost
    for key, each in (("replace", 50.0), ("preventive", 20.0)):
        mean = costs[key] / each
        got = float(np.mean(cost.by_category[key])) / each
        assert mean == pytest.approx(got, abs=4 * np.sqrt(mean / n) + 1e-3)
    inspections = float(np.mean(cost.by_category["inspection"])) / 3.0
    assert costs["inspection"] / 3.0 == pytest.approx(inspections, abs=0.02)


def test_the_twin_keeps_it_and_a_run_to_a_tolerance_takes_exact_values():
    rbd = single(unit())
    twin, changes = _runs._twin(rbd)
    assert twin._preventive["c"].policy == "condition" and not changes
    report = rbd.analysis_routes()
    for name in (
        "point_availability",
        "mission_availability",
        "expected_events",
        "expected_cost",
    ):
        assert report[name].route == r.NUMERICAL
    assert "by default a run's means are theirs" in (
        report["availability"].reason
    )
    result = rbd.availability(500.0, tolerance=0.01, mc_samples=200, seed=1)
    exact = float(np.ravel(rbd.mission_availability(500.0))[0])
    estimate = result.mean_availability_interval().estimate
    assert estimate == pytest.approx(exact, abs=1e-12)


@pytest.mark.parametrize("mended", [2.0, 0.0], ids=["2 hours", "no time"])
@pytest.mark.parametrize("threshold", [1e-6, 1e-5, 1e-4])
def test_a_unit_first_replaced_after_many_inspections(threshold, mended):
    # Inspected every 100: young units are kept at every inspection, and
    # next to none has failed by the age at which one is first replaced,
    # that of the first inspection ``n`` more likely than the threshold to
    # be followed by a failure before the next. So it is replaced every
    # ``n`` inspections, but for the few that fail before.
    shape, scale, T = 8.0, 1e4, 100.0
    ages = T * np.arange(1, 200)
    hazard = (ages / scale) ** shape
    before_next = -np.expm1(hazard - ((ages + T) / scale) ** shape)
    n = 1 + int(np.argmax(before_next > threshold))
    fails = -np.expm1(-hazard[n - 1])

    def inspected(**costs):
        preventive = {
            "interval": T,
            "policy": "condition",
            "threshold": threshold,
            **costs,
        }
        return RepairableRBD(
            [("s", "a"), ("a", "t")],
            {
                "a": {
                    "reliability": W([scale, shape]),
                    "repairability": FIXED([mended]),
                    "preventive": preventive,
                }
            },
        )

    assert n > 15 and fails < 2e-3
    # Over a window that ends between the replacements.
    window = (4 * n + 0.5) * T
    events = inspected().expected_events(window)
    assert events.node_preventive["a"] == pytest.approx(4.0, abs=5 * fails)
    assert events.node_failures["a"] == pytest.approx(4 * fails, rel=0.2)
    # In the long run: one replacement every ``n`` intervals, and an
    # inspection every interval.
    replacements = inspected(cost=1.0).expected_cost_rate()
    inspections = inspected(inspection_cost=1.0).expected_cost_rate()
    assert replacements == pytest.approx(1.0 / (n * T), rel=2 * fails)
    assert inspections == pytest.approx(1.0 / T, rel=2 * fails)


@pytest.mark.parametrize("age", [0.0, 30.0], ids=["new", "from a state"])
@pytest.mark.parametrize("intervals", [2, 5, 15])
def test_a_unit_guaranteed_for_many_inspections(intervals, age):
    # None can fail before the inspection at the end of its guarantee, and
    # none is likely enough to fail before the next to be replaced: until the
    # one that takes its place could fail, the failures are those of the
    # first, and it is down for 5 hours after them.
    guaranteed = 100.0 * intervals
    life = E([1 / 900.0], gamma=guaranteed)
    preventive = {
        "interval": 100.0,
        "policy": "condition",
        "threshold": 0.9999,
    }
    rbd = single(
        {
            "reliability": life,
            "repairability": FIXED([5.0]),
            "preventive": preventive,
        }
    )
    state = {"c": NodeState(age=age)} if age else None
    left = np.array([-10.0, 2.0, 50.0, 0.7 * guaranteed, guaranteed + 4.0])
    failed = -np.expm1(-np.maximum([left, left - 5.0], 0.0) / 900.0)
    times = guaranteed - age + left
    events = rbd.expected_events(times, state=state)
    np.testing.assert_allclose(events.node_failures["c"], failed[0], 1e-5)
    np.testing.assert_allclose(
        rbd.point_unavailability(times, state=state),
        failed[0] - failed[1],
        rtol=1e-5,
        atol=1e-15,
    )
    for time, expected in zip(times, failed[0]):
        assert rbd.expected_failures(time, state=state) == pytest.approx(
            expected, rel=1e-5
        )


@pytest.mark.parametrize(
    "every, old", [(8682.0, 15644.0), (1000.0, 15000.0), (500.0, 18000.0)]
)
def test_few_replacements_are_counted_to_their_own_size(every, old):
    # A life of three exponential stages, mended in no time, and replaced at
    # the first stop that finds it ``old``: one unit in 10 billion, or in a
    # trillion, gets there. Units are put in at the rate ``put_in`` of such
    # lives one after another.
    rate = 0.002
    turn = math.sqrt(3.0) / 2.0 * rate

    def put_in(t):
        wave = math.cos(turn * t) + math.sqrt(3.0) * math.sin(turn * t)
        return rate / 3.0 * (1.0 - math.exp(-1.5 * rate * t) * wave)

    def reaches(a):
        x = rate * a
        return math.exp(-x) * (1.0 + x + x**2 / 2.0)

    def total(low, high, f):
        return quad(f, low, high, epsabs=0.0, epsrel=1e-10, limit=200)[0]

    def replaced(n):
        """By just after the ``n``-th stop: at the ``k``-th, the units it is
        the first to find ``old``, the one new at 0 perhaps among them."""
        first = every * math.ceil(old / every)
        out = reaches(first) if first <= n * every else 0.0
        for k in range(1, n + 1):
            by = k * every
            if by > old:
                out += total(
                    max(by - old - every, 0.0),
                    by - old,
                    lambda t: put_in(t) * reaches(by - t),
                )
        return out

    rbd = RepairableRBD(
        [("s", "c"), ("c", "t")],
        {
            "c": {
                "reliability": surv.Gamma.from_params([3.0, rate]),
                "repairability": "instant",
                "preventive": {
                    "shutdown": "stop",
                    "older_than": old,
                    "cost": 1.0,
                },
            }
        },
        shutdowns={"stop": {"period": every, "duration": 0.0}},
    )
    stops = np.array([4, 45, 90])
    events = rbd.expected_events((stops + 0.5) * every)
    np.testing.assert_allclose(
        events.node_preventive["c"], [replaced(n) for n in stops], rtol=1e-5
    )
    # In the long run each unit is first found so at an age anywhere in the
    # ``every`` hours from ``old`` on.
    settled = rate / 3.0 * total(old, old + every, reaches)
    assert rbd.expected_cost_rate() * every == pytest.approx(settled, rel=1e-5)


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"age": 90.0, "since_scheduled": 40.0},
        {"alive": False, "down_for": 5.0, "since_scheduled": 40.0},
        {"alive": False, "down_for": 5.0, "since_scheduled": 95.0},
    ],
    ids=["new", "aged", "in a repair", "in a repair, soon inspected"],
)
def test_a_unit_no_inspection_replaces_is_never_told_of_them(state):
    # Kept at every inspection, whatever its age: the plain unit, from any
    # state, one put into service between the start and the first
    # inspection by its age there.
    plain = {"reliability": W([400.0, 3.0]), "repairability": LN([3.0, 0.4])}
    inspected = {"interval": 100.0, "policy": "condition", "threshold": 0.9999}
    times = np.array([100.0, 150.0, 200.0, 333.0, 480.0])
    calendar = dict(state)
    calendar.pop("since_scheduled", None)
    np.testing.assert_allclose(
        single({**plain, "preventive": inspected}).point_unavailability(
            times, state={"c": NodeState(**state)} if state else None
        ),
        single(plain).point_unavailability(
            times, state={"c": NodeState(**calendar)} if state else None
        ),
        rtol=2e-5,
    )


def test_a_first_inspection_soon_after_a_repair_ends():
    # 4 hours into a repair of 60, its next inspection in 60, back at 56
    # and kept at every inspection: down at ``t`` if it has failed since 56,
    # up to the end of a repair begun then.
    life = surv.Gamma.from_params([3.0, 0.02])
    rbd = single(
        {
            "reliability": life,
            "repairability": FIXED([60.0]),
            "preventive": {
                "interval": 100.0,
                "policy": "condition",
                "threshold": 0.99,
            },
        }
    )
    state = {"c": NodeState(alive=False, down_for=4.0, since_scheduled=40.0)}
    times = np.array([61.0, 75.0, 110.0])
    np.testing.assert_allclose(
        rbd.point_unavailability(times, state=state),
        life.ff(times - 56.0),
        rtol=1e-4,
    )


def test_a_settled_unit_rarely_replaced_repeats_its_long_run():
    # Replaced once in some 31 inspections, for 40 hours: too many to
    # follow from new until they settle, one interval after another.
    rbd = single(
        {
            "reliability": W([5000.0, 2.0]),
            "repairability": FIXED([10.0]),
            "preventive": {
                "interval": 100.0,
                "policy": "condition",
                "threshold": 0.02,
                "duration": FIXED([40.0]),
            },
        }
    )
    cycle = rbd.replacement_cycle("c")
    assert cycle.length == pytest.approx(3088.0, rel=1e-3)
    mean = (10.0 * cycle.failures + 40.0) / cycle.length
    assert rbd.mean_unavailability() == pytest.approx(mean, rel=1e-9)
    windows = np.array([100.0, 1000.0])
    np.testing.assert_allclose(
        rbd.mission_unavailability(windows, state="stationary"),
        mean,
        rtol=1e-9,
    )
