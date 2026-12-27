"""An upgraded component simulated (UC-52): a life that starts at or
after the upgrade's time is the upgrade's, from the same uniform as the
old life would have taken it, and the capital cost is charged then.

The references are a plain replacement at the upgrade's time (an
upgrade to the same life at no cost is one, draw for draw), memoryless
units either side of the upgrade in closed form, and the numerical
values over a horizon (`mission_availability`, `expected_cost`,
`expected_npv`).
"""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import _compiled, _event_loop, _events
from repyability.tests import catalogue

E = surv.Exponential.from_params
W = surv.Weibull.from_params
EDGES = [("s", "a"), ("a", "t")]
#: Standard errors a simulated estimate may be from the exact value.
Z = 4.0


def one(life, repair=None, **more):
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


def plain(**more):
    return dict(control_variate=False, conditional=False, **more)


@pytest.mark.parametrize("repair", [None, "instant"])
def test_an_upgrade_to_the_same_life_at_no_cost_is_a_replacement(repair):
    life = W([300, 2.0])
    upgraded = one(life, repair, upgrade={"at": 200.0, "reliability": life})
    replaced = one(life, repair, preventive={"replace_at": [200.0]})
    for state in (None, {"a": NodeState(age=120.0)}):
        mine = upgraded.availability(
            900.0, mc_samples=2000, seed=5, state=state, **plain()
        )
        theirs = replaced.availability(
            900.0, mc_samples=2000, seed=5, state=state, **plain()
        )
        assert (
            mine.mean_availability_interval().estimate
            == theirs.mean_availability_interval().estimate
        )
        np.testing.assert_array_equal(mine.cost.samples, theirs.cost.samples)


def test_memoryless_units_either_side_of_the_upgrade():
    # Before the upgrade a two-state chain at rate lam; a unit up at it is
    # replaced in no time (memoryless, nothing changes), and from it the
    # chain is at the new rate from where it was.
    lam, new, mu, at, T = 1 / 100.0, 1 / 400.0, 1 / 10.0, 300.0, 800.0

    def mean_up(rate, up, length):
        total = rate + mu
        steady = mu / total
        return (
            steady * length
            + (up - steady) * -math.expm1(-total * length) / total
        )

    def up_at(rate, up, s):
        total = rate + mu
        return mu / total + (up - mu / total) * math.exp(-total * s)

    expected = (
        mean_up(lam, 1.0, at) + mean_up(new, up_at(lam, 1.0, at), T - at)
    ) / T
    rbd = one(
        E([lam]),
        E([mu]),
        upgrade={"at": at, "reliability": E([new]), "cost": 25.0},
    )
    assert rbd.mission_availability(T) == pytest.approx(expected, abs=2e-6)
    run = rbd.availability(T, mc_samples=20_000, seed=21, **plain())
    interval = run.mean_availability_interval()
    assert abs(interval.estimate - expected) <= Z * interval.standard_error
    # The capital cost in every simulation that reaches it, none before.
    assert run.cost.by_category["capital"] == pytest.approx(25.0)
    short = rbd.availability(at, mc_samples=200, seed=21, **plain())
    assert short.cost.by_category["capital"] == 0.0


def test_the_simulation_agrees_with_the_numerical_values():
    rbd = catalogue.repairable_kinds()["upgraded at a time"]
    T, rate = 1000.0, 1e-3
    run = rbd.availability(T, mc_samples=20_000, seed=3, **plain())
    interval = run.mean_availability_interval()
    exact = rbd.mission_availability(T)
    assert abs(interval.estimate - exact) <= Z * interval.standard_error
    cost = rbd.expected_cost(T)
    assert abs(run.cost.sample_mean - cost.mean) <= Z * run.cost.sample_se
    assert cost.by_category["capital"] == pytest.approx(50.0)
    # From a state: the unit in service ages towards the upgrade.
    state = {"a": NodeState(age=200.0)}
    run = rbd.availability(
        T, mc_samples=20_000, seed=4, state=state, **plain()
    )
    interval = run.mean_availability_interval()
    exact = rbd.mission_availability(T, state=state)
    assert abs(interval.estimate - exact) <= Z * interval.standard_error
    # The NPV's spread, and its mean against the expected NPV.
    spread = rbd.npv_distribution(
        T, discount_rate=rate, value_rate=2.0, mc_samples=20_000, seed=9
    )
    expected = rbd.expected_npv(T, discount_rate=rate, value_rate=2.0)
    se = float(np.std(spread.samples, ddof=1)) / math.sqrt(spread.samples.size)
    assert np.std(spread.samples) > 0.0
    assert abs(spread.mean - expected.npv) <= Z * se


def test_an_upgrade_is_compared_run_by_run_with_keeping_the_old_life():
    life = W([300, 2.0])
    kept = one(life)
    upgraded = one(
        life, upgrade={"at": 200.0, "reliability": W([900, 2.0]), "cost": 40.0}
    )
    T, rate = 1500.0, 1e-3
    comparison = upgraded.compare_npv(
        kept, T, discount_rate=rate, value_rate=3.0, mc_samples=10_000, seed=2
    )
    expected = (
        upgraded.expected_npv(T, discount_rate=rate, value_rate=3.0).npv
        - kept.expected_npv(T, discount_rate=rate, value_rate=3.0).npv
    )
    interval = comparison.interval
    assert abs(comparison.mean - expected) <= Z * interval.standard_error
    # Matched runs (the old and the new life from the same uniforms) pin
    # the difference down better than independent ones (0.51 against
    # 0.94 here).
    assert interval.standard_error < comparison.independent_standard_error


def test_the_compiled_engine_leaves_an_upgrade_to_python():
    rbd = catalogue.repairable_kinds()["upgraded at a time"]
    plan = _event_loop._stream_plan(rbd, 100.0, 0, False)[0]
    assert _compiled.unsupported(rbd, plan, None, numba=True) == "an upgrade"
    route = rbd.analysis_routes()["availability"]
    assert route.engine == "python"


def failures_of_a_tested_unit(old, new, every, at, until):
    """The failures expected by ``until`` of a unit tested every so often, a
    test in no time putting a new one in for one it finds failed, and
    replaced by one of a ``new`` life ``at`` a time between two tests."""
    total, ages = 0.0, {0.0: 1.0}
    dates = [k * every for k in range(1, math.ceil(until / every))]
    now, life = 0.0, old
    for date in sorted([*dates, at, until]):
        step, after, failed = date - now, {}, 0.0
        for age, chance in ages.items():
            left = float(life.sf(age + step) / life.sf(age))
            after[age + step] = chance * left
            failed += chance * (1.0 - left)
        total, now = total + failed, date
        after[0.0] = failed
        ages = after
        if date == at:
            ages, life = {0.0: 1.0}, new
    return total


TESTED = dict(inspection={"interval": 100.0})
OLD, NEW = W([500, 1.5]), W([900, 2.0])


@pytest.mark.parametrize("at", [230.0, 250.0])
def test_replacing_a_tested_unit_at_its_upgrade_is_no_failure(at):
    # Repaired in no time: 0.3276 failures by 350 h with the upgrade at 250.
    rbd = one(OLD, "instant", upgrade={"at": at, "reliability": NEW}, **TESTED)
    runs, until = 20_000, 350.0
    right = failures_of_a_tested_unit(OLD, NEW, 100.0, at, until)
    assert rbd.expected_events(until).system_failures == pytest.approx(right)
    found = rbd.simulate_timelines(until, mc_samples=runs, seed=1).system
    error = found.failures.std(ddof=1) / math.sqrt(runs)
    assert abs(found.failures.mean() - right) <= Z * error
    run = rbd.availability(until, mc_samples=runs, seed=1, **plain())
    assert run.system_failures == found.failures.sum()


@pytest.mark.parametrize("duration", [None, 2.0])
@pytest.mark.parametrize(
    "repair", ["instant", E([0.5]), E([0.1], f0=0.5), W([5.0, 3.0])]
)
def test_a_tested_unit_is_replaced_once_at_its_upgrade(repair, duration):
    tests = {"interval": 100.0}
    if duration is not None:
        tests["duration"] = surv.ExactEventTime.from_params([duration])
    rbd = one(
        OLD,
        repair,
        inspection=tests,
        upgrade={"at": 250.0, "reliability": NEW},
    )
    runs, until = 4_000, 350.0
    tally = _event_loop._run(
        rbd, until, set(), set(), "p", runs, False, 2, histories=True
    )
    counted = tally.histories.counted()[0]
    expected = rbd.expected_events(until)
    for kind, right in (
        (_events.TALLY_PREVENTIVE, expected.node_preventive["a"]),
        (_events.TALLY_FAILURE, expected.node_failures["a"]),
    ):
        each = np.bincount(
            counted.history[(counted.kinds & kind) != 0], minlength=runs
        )
        if kind == _events.TALLY_PREVENTIVE:
            assert each.max() == 1
        error = each.std(ddof=1) / math.sqrt(runs)
        assert abs(each.mean() - right) <= Z * error + 1e-12


# -- a unit that had failed, unseen, before 0 -------------------------------


def aged_spare(crews=None, at=100.0, **more):
    """A pump beside a tested spare, upgraded at ``at``."""
    return RepairableRBD(
        [("s", "pump"), ("s", "spare"), ("pump", "t"), ("spare", "t")],
        {
            "pump": {"reliability": E([1 / 50]), "repairability": E([1 / 10])},
            "spare": {
                "reliability": W([200.0, 2.0]),
                "repairability": E([1 / 10]),
                "inspection": {"interval": 500.0},
                "upgrade": {"at": at, "reliability": W([400.0, 2.0]), **more},
            },
        },
        repair_crews=crews,
    )


#: Last known up at an age of 50 h, 250 h ago: it has most likely failed
#: since, and its next test is at 250 h.
UNSEEN = {"spare": NodeState(age=300.0, since_scheduled=250.0)}


@pytest.mark.parametrize("kept", [False, True], ids=["replaced", "kept"])
@pytest.mark.parametrize("at", [0.5, 100.0, 250.0, 400.0])
def test_a_unit_failed_unseen_before_0_is_replaced_at_its_upgrade(at, kept):
    # At 250 the upgrade comes in place of the test due then, and at 400
    # after it; a unit kept waits for its test either way.
    rbd = aged_spare(at=at, replace_in_service=not kept)
    run = rbd.availability(
        1000.0, mc_samples=4000, seed=1, state=UNSEEN, **plain()
    )
    exact = rbd.mission_availability(1000.0, state=UNSEEN)
    mine = run.mean_availability_interval()
    assert abs(mine.estimate - exact) < Z * mine.standard_error


def test_a_unit_known_to_have_failed_is_down_until_its_upgrade():
    # A life of 100 h put in 300 h ago and last tested 250 h ago has failed
    # since: down until 80 h, then up with a life that outlasts the window.
    fixed = surv.ExactEventTime.from_params
    rbd = one(
        fixed(100.0),
        inspection={"interval": 500.0},
        upgrade={"at": 80.0, "reliability": fixed(1e6)},
    )
    state = {"a": NodeState(age=300.0, since_scheduled=250.0)}
    runs = rbd.simulate_timelines(1000.0, mc_samples=3, seed=1, state=state)
    for line in runs.components["a"]:
        assert not line.up and list(line.changes) == [80.0]


def test_a_unit_waiting_for_its_upgrade_from_0_takes_no_crew():
    # Upgraded to a life that does not fail in the window, the spare asks
    # for no crew where it has failed by 0: so one crew does what two do.
    def histories(crews):
        rbd = RepairableRBD(
            [("s", "pump"), ("s", "spare"), ("pump", "t"), ("spare", "t")],
            {
                "pump": {
                    "reliability": E([1 / 50]),
                    "repairability": E([1 / 10]),
                },
                "spare": {
                    "reliability": surv.ExactEventTime.from_params(100.0),
                    "repairability": E([1 / 10]),
                    "inspection": {"interval": 500.0},
                    "upgrade": {
                        "at": 200.0,
                        "reliability": surv.ExactEventTime.from_params(1e6),
                    },
                },
            },
            repair_crews=crews,
        )
        return rbd.simulate_timelines(
            1000.0, mc_samples=60, seed=1, state=UNSEEN
        ).to_dict()

    assert histories(1) == histories(2)
