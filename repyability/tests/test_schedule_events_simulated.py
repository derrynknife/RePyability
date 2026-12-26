"""``events_by_period`` and ``cost_by_window`` where a diagram's values have
no exact form: counted and priced in the simulations' histories, as on a
duty plan that changes over time, whatever keeps them from being exact.

The references are worked out by hand (a unit repaired in place, whose age
is known), exact values of the same system in a form the exact methods take,
or the same runs priced another way. Bounds fixed before the runs: four
standard errors."""

import numpy as np
import pytest
import surpyval as surv

from repyability import RepairableRBD
from repyability.maintenance import (
    BlockPolicy,
    ImperfectRepair,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.schedule import (
    CalendarContext,
    DutyPlan,
    Recurrence,
    Services,
    Shifts,
    Task,
    UsageForecast,
    events_by_period,
    task_value,
)

E = surv.Exponential.from_params
YEAR = UsageForecast.calendar("2027-01-01", "2028-01-01")
SHIFTS = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
    "2027-01-01", "2028-01-01"
)
QUARTERLY = Recurrence.every(3, "months", "2027-04-01")
#: The quarters' ends and the services on them, in hours from the start.
QUARTERS = 24.0 * np.array([90, 181, 273, 365])
SCALE, SHAPE = 3000.0, 2.5


def alone(plan):
    """The plan's unit as a system of its own."""
    return RepairableRBD([("s", "g"), ("g", "t")], {"g": plan})


def serviced(**more):
    """A gearbox repaired in place at $1,000, each quarterly service ($80)
    taking 40% off its age: no exact method takes a unit restored partly."""
    service = BlockPolicy(
        times=QUARTERS[:-1], cost=80.0, restoration=Restoration(q=0.6)
    )
    return UnitPlan(
        surv.Weibull.from_params([SCALE, SHAPE]),
        "instant",
        prices=Prices(repair=1000.0),
        imperfect_repair=ImperfectRepair(q=1.0),
        tasks=(service,),
        **more,
    )


def by_hand():
    """The gearbox's expected failures in each quarter: the hazard from its
    age after each service to its age at the next."""
    out, age = [], 0.0
    for hours in np.diff(QUARTERS, prepend=0.0):
        after = age + hours
        out.append((after / SCALE) ** SHAPE - (age / SCALE) ** SHAPE)
        age = 0.6 * after
    return np.array(out)


def test_a_unit_restored_partly_round_the_clock():
    n = 4000
    found = events_by_period(
        alone(serviced()),
        YEAR,
        "quarter",
        unit="hours",
        cost=True,
        mc_samples=n,
        seed=1,
    )
    each = by_hand()
    failures = found.events.node_failures["g"]
    assert np.all(np.abs(failures - each) < 4.0 * np.sqrt(each / n))
    assert np.array_equal(found.events.node_corrective["g"], failures)
    # A service at each quarter's end is the next quarter's.
    assert found.events.node_preventive["g"].tolist() == [0.0, 1.0, 1.0, 1.0]
    cost = found.cost
    assert np.array_equal(cost.mean, cost.simulated_mean)
    want = 1000.0 * each + 80.0 * np.array([0, 1, 1, 1])
    assert np.all(np.abs(cost.mean - want) < 4000.0 * np.sqrt(each / n))
    assert found.notes[0].startswith("expected_events refuses the diagram")
    assert f"means of {n} runs" in found.notes[0]
    assert any("mean cost is simulated" in note for note in found.notes)


def test_an_exact_diagram_stays_exact():
    """And draws nothing: numpy's random numbers go on as they were."""
    plan = UnitPlan(
        surv.Weibull.from_params([SCALE, SHAPE]),
        "instant",
        prices=Prices(repair=1000.0),
        tasks=(BlockPolicy(interval=2190.0, cost=80.0),),
    )
    rbd = alone(plan)
    np.random.seed(4)
    ref = np.random.random()
    np.random.seed(4)
    found = events_by_period(rbd, YEAR, "quarter", unit="hours")
    assert np.random.random() == ref
    exact = rbd.expected_events_by_window(QUARTERS)
    assert np.array_equal(found.events.system_failures, exact.system_failures)
    assert not any("simulat" in note for note in found.notes)
    cost = rbd.cost_by_window(QUARTERS, mc_samples=500, seed=1)
    assert np.array_equal(
        cost.mean, np.diff(rbd.expected_cost(QUARTERS).mean, prepend=0.0)
    )
    assert not np.array_equal(cost.mean, cost.simulated_mean)


def test_the_report_says_which_mean_is_exact():
    route = alone(serviced()).analysis_routes()["cost_by_window"]
    assert route.route == "simulated"
    assert route.reason.startswith("expected_cost refuses the diagram")
    plain = alone(UnitPlan(E([0.001]), "instant", prices=Prices(repair=1.0)))
    route = plain.analysis_routes()["cost_by_window"]
    assert route.route == "simulated"
    assert "the difference of expected_cost (exact)" in route.reason


def pump(**more):
    """A pump whose repairs take time: on weekday shifts it is simulated."""
    prices = more.pop("prices", Prices(repair=1000.0))
    return UnitPlan(
        surv.Weibull.from_params([SCALE, SHAPE]),
        E([0.1]),
        prices=prices,
        **more,
    )


def on_shifts(plan, **more):
    return events_by_period(
        alone(plan),
        CalendarContext(YEAR, {"g": SHIFTS}, unit="hours"),
        "quarter",
        cost=True,
        mc_samples=1000,
        seed=2,
        **more,
    )


def test_present_values_of_the_runs_the_costs_are_the_means_of():
    """At no discount they are the costs themselves; at 7% each period's is
    worth what its days allow."""
    at_0 = on_shifts(pump(), discount=0.0)
    assert at_0.expected_npv == pytest.approx(at_0.cost.mean, rel=1e-12)
    found = on_shifts(pump(), discount=0.07)
    worth = 1.07 ** (-np.concatenate(([0.0], QUARTERS)) / 24.0 / 365.25)
    assert np.all(found.expected_npv < found.cost.mean * worth[:-1])
    assert np.all(found.expected_npv > found.cost.mean * worth[1:])
    assert found.npv == pytest.approx(found.expected_npv.sum(), rel=1e-12)


@pytest.mark.parametrize(
    "own",
    [
        {"prices": Prices(repair=1000.0, acquisition=50_000.0)},
        {"salvage": 10_000.0},
        {"salvage": lambda age: 10_000.0 - age},
        {"escalation": 1e-5},
        {"retire_at": 5000.0},
    ],
    ids=["purchase", "salvage", "salvage by age", "escalation", "retirement"],
)
def test_a_period_s_present_value_is_its_costs_alone(own):
    """What values a unit over its whole life is in no period, as in the
    exact values (and as the note says)."""
    plain = on_shifts(pump(), discount=0.07)
    found = on_shifts(pump(**own), discount=0.07)
    assert found.expected_npv == pytest.approx(plain.expected_npv, rel=1e-12)
    # The exact values of the same plans round the clock.
    exact = [
        events_by_period(
            alone(plan),
            YEAR,
            "quarter",
            unit="hours",
            cost=True,
            discount=0.07,
            mc_samples=100,
            seed=2,
        ).expected_npv
        for plan in (pump(), pump(**own))
    ]
    assert exact[1] == pytest.approx(exact[0], rel=1e-12)


def test_prices_rising_faster_than_the_discount():
    found = on_shifts(pump(), discount=0.02, escalation=0.05)
    grown = (1.05 / 1.02) ** (np.concatenate(([0.0], QUARTERS)) / 24 / 365.25)
    assert np.all(found.expected_npv > found.cost.mean * grown[:-1])
    assert np.all(found.expected_npv < found.cost.mean * grown[1:])


def test_a_standby_pair_beside_a_unit_on_shifts():
    """The pair's repairs are each unit's, not each time the pair fails:
    exact round the clock, where the unit beside it does not matter."""
    rbd = RepairableRBD(
        [("s", "pair"), ("pair", "unit"), ("unit", "t")],
        {
            "pair": {
                "reliability": E([1.0 / 500.0]),
                "repairability": E([1.0 / 20.0]),
                "standby": {"units": 2, "k": 1},
            },
            "unit": {
                "reliability": surv.Weibull.from_params([SCALE, SHAPE]),
                "repairability": E([0.1]),
            },
        },
    )
    n = 1000
    exact = events_by_period(rbd, YEAR, "quarter", unit="hours").events
    found = events_by_period(
        rbd,
        CalendarContext(YEAR, {"unit": SHIFTS}, unit="hours"),
        "quarter",
        mc_samples=n,
        seed=3,
    ).events
    for name in ("node_failures", "node_corrective"):
        want = getattr(exact, name)["pair"]
        got = getattr(found, name)["pair"]
        assert np.all(np.abs(got - want) < 4.0 * np.sqrt(want / n)), name
    # Some 4.4 repairs a quarter, and a failure of the pair in six.
    assert np.all(
        exact.node_corrective["pair"] > 20 * exact.node_failures["pair"]
    )


# ------------------------------------------ a service's value, by the runs


TASK = Task("service", every=QUARTERLY, cost=80.0)


def worth(plan, **more):
    return task_value(
        TASK,
        Services(plan, Restoration(q=0.6)),
        YEAR,
        unit="hours",
        period="quarter",
        mc_samples=500,
        seed=5,
        **more,
    )


def test_a_plan_s_own_escalation_grows_its_failures_prices():
    """As a yearly rate of the same growth does, but for the service's own
    cost, which is the task's."""
    grows = np.log(1.04) / (365.25 * 24.0)
    own = worth(pump(escalation=grows), discount=0.07)
    yearly = worth(pump(), discount=0.07, escalation=0.04)
    assert own.without_task == pytest.approx(yearly.without_task, rel=1e-9)
    assert own.with_task - own.task_cost == pytest.approx(
        yearly.with_task - yearly.task_cost, rel=1e-9
    )
    plain = worth(pump(), discount=0.07)
    assert np.array_equal(own.task_cost, plain.task_cost)
    assert np.all(own.without_task > plain.without_task)
    assert np.all(own.cost_without > plain.cost_without)
    assert any("own escalation" in note for note in own.notes)
    with pytest.raises(ValueError, match="give one of the two"):
        worth(pump(escalation=grows), discount=0.07, escalation=0.04)


def test_a_service_s_value_as_prices_rise_faster_than_the_discount():
    found = worth(pump(), discount=0.02, escalation=0.05)
    at_0 = worth(pump())
    grown = (1.05 / 1.02) ** (np.concatenate(([0.0], QUARTERS)) / 24 / 365.25)
    for name in ("with_task", "without_task"):
        now, then = getattr(at_0, name), getattr(found, name)
        assert np.all(then >= now * grown[:-1]), name
        assert np.all(then <= now * grown[1:]), name
