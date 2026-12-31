"""Maintenance at an operating age that restores a unit only partly, worked
out (UC-250): a cycle by hand, the cases that are another unit's (nothing
restored, all of it, a constant failure rate, each third task a replacement),
the first failures of a Weibull unit written out, and the simulation. Units
of lives made of stages are checked against their delay equations in the
accuracy standard (``accuracy/restored.py``)."""

import math

import numpy as np
import pytest
import surpyval as surv

from repyability import NodeState, RepairableRBD
from repyability.rbd import routes

EDGES = [("s", "a"), ("a", "t")]
PAIR = [("s", "a"), ("s", "b"), ("a", "t"), ("b", "t")]
FIXED = surv.ExactEventTime.from_params
LIFE = surv.Weibull.from_params([100.0, 2.0])
REPAIR = surv.LogNormal.from_params([1.8, 0.7])
#: What a unit is priced at.
PRICES = {"repair_cost": 1.0, "replace_cost": 10.0, "downtime_cost": 0.5}


def restored(model, q, **task):
    return {"interval": 40.0, "restoration": {"model": model, "q": q}, **task}


def unit(preventive=None, life=LIFE, mends=REPAIR, **more):
    spec = {"reliability": life, "repairability": mends, **PRICES, **more}
    if preventive is not None:
        spec["preventive"] = preventive
    return RepairableRBD(EDGES, {"a": spec})


def over_time(rbd, times):
    """What happens to a unit by each time, and what it costs by the last."""
    events = rbd.expected_events(times)
    return {
        "down": np.ravel(rbd.point_unavailability(times)),
        "failures": events.node_failures["a"],
        "tasks": events.node_preventive["a"],
        "downtime": events.node_downtime["a"],
        "planned downtime": events.node_planned_downtime["a"],
        "cost": rbd.expected_cost(times[-1]).mean,
    }


def long_run(rbd):
    return {
        what: getattr(rbd, what)()
        for what in (
            "mean_availability",
            "mean_unavailability",
            "system_failure_frequency",
            "mean_up_time",
            "mean_down_time",
            "expected_cost_rate",
        )
    }


def agree(one, other, rtol, but=()):
    for what, value in one.items():
        if what not in but:
            np.testing.assert_allclose(
                value, other[what], rtol=rtol, atol=1e-15, err_msg=what
            )


@pytest.mark.parametrize("hour", [1e-6, 1.0, 1e6])
def test_a_cycle_by_hand(hour):
    # Failures come evenly over 100 hours. After 40 of them (0.6 come to it) a
    # task halves its age, to 20: of the 0.8 that would outlast that, a half
    # still work 40 hours later, when a task replaces them. The mean time up
    # is 32 hours, and 0.6 of 30.
    rbd = RepairableRBD(
        EDGES,
        {
            "a": {
                "reliability": surv.Uniform.from_params([0.0, 100.0 * hour]),
                "repairability": FIXED([10.0 * hour]),
                "preventive": {
                    "interval": 40.0 * hour,
                    "duration": FIXED([1.0 * hour]),
                    "cost": 2.0,
                    "restoration": {"model": "kijima2", "q": 0.5},
                    "replace_every": 2,
                    "replacement_cost": 7.0,
                },
                "repair_cost": 5.0,
            }
        },
    )
    length = 50.0 + 0.7 * 10.0 + 0.9 * 1.0
    assert rbd.mean_availability() == pytest.approx(50 / length, rel=1e-12)
    assert rbd.system_failure_frequency() * hour == pytest.approx(
        0.7 / length, rel=1e-12
    )
    assert rbd.expected_cost_rate() * hour == pytest.approx(
        (5 * 0.7 + 2 * 0.6 + 7 * 0.3) / length, rel=1e-12
    )
    # By 45 hours: the first unit's failures, and those of one put in after a
    # repair of 10 hours, and of a third. Its task is over at 41.
    second, third = 0.35**2 / 2, 0.25**3 / 6
    fails = 0.4 + 0.6 * 4 / 80 + second + third + 0.15**4 / 24 + 0.05**5 / 120
    events = rbd.expected_events(45.0 * hour)
    assert events.node_failures["a"] == pytest.approx(fails, rel=1e-6)
    assert events.node_preventive["a"] == pytest.approx(0.6, rel=1e-9)
    assert events.node_planned_downtime["a"] / hour == pytest.approx(0.6)
    # By 85 hours, a second task (at 81), and the first of the units put in
    # after one repair by 45, after two and so on: 0.6 of each.
    late = 0.6 * (0.35 + 0.25**2 / 2 + 0.15**3 / 6 + 0.05**4 / 24)
    cost = rbd.expected_cost(85.0 * hour).by_category["preventive"]
    assert cost == pytest.approx(2 * (0.6 + late) + 7 * 0.3, rel=1e-5)


def test_the_first_failures_of_a_weibull_unit_written_out():
    # Repairs take longer than the times asked about, so that every failure is
    # the first; a task takes 5 hours.
    alpha, beta, q, interval, takes = 1000.0, 2.5, 0.4, 60.0, 5.0
    rbd = unit(
        {
            "interval": interval,
            "duration": FIXED([takes]),
            "restoration": {"model": "kijima2", "q": q},
        },
        surv.Weibull.from_params([alpha, beta]),
        FIXED([400.0]),
    )

    def hazard(x):
        return (x / alpha) ** beta

    times = np.array(
        [1.0, 59.0, 62.0, 66.0, 100.0, 126.0, 180.0, 290.0, 399.0]
    )
    failed, in_task = [], []
    for t in times:
        age, so_far, start, busy = 0.0, 0.0, 0.0, False
        while True:
            worked = min(t - start, interval)
            so_far += hazard(age + worked) - hazard(age)
            if t < start + interval:
                break
            busy = t < start + interval + takes
            if busy:
                break
            age, start = q * (age + interval), start + interval + takes
        failed.append(-math.expm1(-so_far))
        in_task.append(math.exp(-so_far) if busy else 0.0)
    events = rbd.expected_events(times)
    np.testing.assert_allclose(events.node_failures["a"], failed, rtol=1e-6)
    np.testing.assert_allclose(
        rbd.point_unavailability(times),
        np.add(failed, in_task),
        rtol=1e-6,
    )


def test_tasks_that_restore_nothing_change_nothing():
    # Kijima's first rule with q = 1, in no time: the plain life.
    times = np.array([0.5, 39.0, 40.0, 41.0, 100.0, 333.0, 900.0])
    plain, kept = unit(), unit(restored("kijima1", 1.0))
    agree(over_time(plain, times), over_time(kept, times), 1e-6, ["tasks"])
    agree(long_run(plain), long_run(kept), 1e-12)


@pytest.mark.parametrize("life", [LIFE, surv.Weibull.from_params([90, 0.7])])
def test_each_third_task_a_replacement(life):
    # With nothing restored by the others, a replacement at three times the
    # age, at a price of its own.
    times = np.array([5.0, 119.0, 120.0, 125.0, 260.0, 400.0, 800.0])
    third = unit({"interval": 120.0, "cost": 7.0}, life)
    task = restored("kijima1", 1.0, replace_every=3, replacement_cost=7.0)
    kept = unit(task, life)
    agree(over_time(third, times), over_time(kept, times), 1e-5, ["tasks"])
    agree(long_run(third), long_run(kept), 1e-11)
    # And so are the spares used, which a task that restores does not.
    for rbd in (third, kept):
        assert rbd.analysis_routes()["spares_demand"].route == "numerical"
    np.testing.assert_allclose(
        third.spares_demand(500.0)["a"].probabilities,
        kept.spares_demand(500.0)["a"].probabilities[
            : len(third.spares_demand(500.0)["a"].probabilities)
        ],
        rtol=1e-4,
        atol=1e-9,
    )
    one, other = (
        rbd.spares_stock(30.0, fill_rate=0.95)["a"] for rbd in (third, kept)
    )
    assert one.stock == other.stock
    assert one.fill_rate == pytest.approx(other.fill_rate, rel=1e-6)


def test_all_but_all_restored_is_a_replacement():
    times = np.array([5.0, 40.0, 41.0, 85.0, 200.0, 500.0])
    takes = surv.Exponential.from_params([0.5])
    new = unit({"interval": 40.0, "duration": takes, "cost": 2.0})
    all_but = unit(restored("kijima2", 1e-13, duration=takes, cost=2.0))
    agree(over_time(new, times), over_time(all_but, times), 1e-6)
    agree(long_run(new), long_run(all_but), 1e-11)


def test_a_constant_failure_rate_is_not_restored():
    life = surv.Exponential.from_params([0.01])
    repair = surv.Exponential.from_params([0.2])
    times = np.array([0.01, 39.0, 41.0, 500.0, 5000.0])
    plain = unit(None, life, repair)
    kept = unit(restored("kijima1", 0.5), life, repair)
    agree(over_time(plain, times), over_time(kept, times), 1e-6, ["tasks"])
    agree(long_run(plain), long_run(kept), 1e-12)


def test_failures_all_but_none_have_left():
    # Half never fail, the others at a constant rate of 1 a mean life. Of
    # those that come through a first phase of 60 mean lives, taken back to 50
    # by each task, exp(-50) are yet to fail.
    unit = RepairableRBD(
        EDGES,
        {
            "a": {
                "reliability": surv.Exponential.from_params([0.01], lfp_p=0.5),
                "repairability": FIXED([2.0]),
                "preventive": {"interval": 6000.0, "restore_to": 5000.0},
            }
        },
    )
    left = math.exp(-50.0)
    chance = left * -math.expm1(-60.0) / (1.0 + left)
    up = 0.5 * 6000.0 / chance
    assert unit.mean_up_time() == pytest.approx(up, rel=1e-9)
    assert unit.mean_down_time() == pytest.approx(2.0, rel=1e-9)
    assert unit.mean_unavailability() == pytest.approx(2.0 / up, rel=1e-9)


@pytest.mark.parametrize("hour", [1e-6, 1e6])
def test_the_unit_of_time_does_not_matter(hour):
    def one(hour):
        return RepairableRBD(
            EDGES,
            {
                "a": {
                    "reliability": surv.Weibull.from_params([100 * hour, 2]),
                    "repairability": surv.Gamma.from_params([2, 0.2 / hour]),
                    "preventive": {
                        "interval": 40.0 * hour,
                        "duration": surv.Exponential.from_params([0.5 / hour]),
                        "cost": 2.0,
                        "restore_to": 15.0 * hour,
                        "replace_every": 4,
                        "replacement_cost": 9.0,
                    },
                    "repair_cost": 1.0,
                }
            },
        )

    times = np.array([1.0, 41.0, 150.0, 700.0])
    given, scaled = over_time(one(1.0), times), over_time(
        one(hour), times * hour
    )
    for what in ("downtime", "planned downtime"):
        scaled[what] = scaled[what] / hour
    agree(given, scaled, 1e-8)
    assert one(hour).expected_cost_rate() * hour == pytest.approx(
        one(1.0).expected_cost_rate(), rel=1e-12
    )


def test_a_time_asked_alone_is_the_same():
    # A task that is under way as the window ends has begun in it.
    task = restored("kijima2", 0.5, duration=FIXED([1.0]))
    times = np.array([39.5, 40.0, 40.5, 81.0, 81.5, 82.0])
    together = unit(task).point_unavailability(times)
    for t, right in zip(times, together):
        alone = unit(task).point_unavailability(np.array([t]))
        assert alone[0] == pytest.approx(right, rel=1e-6)


def test_a_duty_is_a_longer_life_on_the_calendar():
    longer = surv.Weibull.from_params([400.0, 2.0])
    part = unit({"interval": 40.0, "restore_to": 10.0}, duty=0.25)
    whole = unit({"interval": 40.0, "restore_to": 40.0}, longer)
    times = np.array([10.0, 100.0, 600.0])
    agree(over_time(part, times), over_time(whole, times), 1e-12)
    agree(long_run(part), long_run(whole), 1e-12)


def test_units_restored_otherwise_have_curves_of_their_own():
    def pair(*tasks):
        spec = {"reliability": LIFE, "repairability": REPAIR}
        return RepairableRBD(
            PAIR,
            {
                node: {**spec, "preventive": task}
                for node, task in zip("ab", tasks)
            },
        )

    tasks = restored("kijima1", 0.2), restored("kijima1", 0.9)
    times = np.array([30.0, 150.0, 450.0])
    alone = [np.ravel(unit(t).point_unavailability(times)) for t in tasks]
    np.testing.assert_allclose(
        pair(*tasks).point_unavailability(times),
        alone[0] * alone[1],
        rtol=1e-9,
    )


def test_against_the_simulation():
    # Two of them in parallel, by different rules, one with each second task
    # a replacement at a price of its own.
    def part(preventive, price):
        return {
            "reliability": LIFE,
            "repairability": REPAIR,
            "preventive": {"cost": price, **preventive},
            **PRICES,
        }

    rbd = RepairableRBD(
        PAIR,
        {
            "a": part(
                restored(
                    "kijima1",
                    0.5,
                    duration=surv.Exponential.from_params([0.5]),
                ),
                2.0,
            ),
            "b": part(
                {
                    "interval": 30.0,
                    "restore_to": 12.0,
                    "replace_every": 2,
                    "replacement_cost": 6.0,
                },
                1.0,
            ),
        },
        downtime_cost_rate=20.0,
    )
    until, n = 400.0, 4000
    run = rbd.cost(until, mc_samples=n, seed=11, control_variate=False)
    right = rbd.expected_cost(until)
    error = run.samples.std(ddof=1) / math.sqrt(n)
    assert abs(run.samples.mean() - right.mean) <= 4 * error
    up = rbd.availability(until, mc_samples=n, seed=12, control_variate=False)
    error = up.uptimes.std(ddof=1) / math.sqrt(n)
    downtime = rbd.expected_events(until).system_downtime
    assert abs(until - up.uptimes.mean() - downtime) <= 4 * error
    # By default a run's means are those worked out.
    exact = rbd.availability(until, mc_samples=10, seed=1)
    assert exact.mean_availability_interval().method == "exact"


def test_the_spares_of_tasks_that_take_a_set_time():
    task = restored(
        "kijima2", 0.5, duration=FIXED([2.0]), replace_every=3, cost=0.0
    )
    rbd = unit({**task, "replacement_cost": 1.0})
    until = 500.0
    demand = rbd.spares_demand(until)["a"]
    failures = rbd.expected_failures(until)
    replaced = rbd.expected_cost(until).by_category["preventive"]
    assert demand.mean == pytest.approx(failures + replaced, rel=1e-5)
    # Those on order in a lead time, on average: the rate they are used at.
    stock = rbd.spares_stock(30.0, fill_rate=0.9)["a"]
    rate = rbd.system_failure_frequency() + (
        unit(
            {**task, "replacement_cost": 1.0}, downtime_cost=0.0
        ).expected_cost_rate()
        - 11.0 * rbd.system_failure_frequency()
    )
    used = stock.on_order @ np.arange(len(stock.on_order))
    assert used == pytest.approx(30.0 * rate, rel=1e-6)
    # Tasks of a time that varies are counted by simulation.
    varies = unit({**task, "duration": surv.Exponential.from_params([0.5])})
    with pytest.raises(NotImplementedError, match="take a time that varies"):
        varies.spares_demand(until)
    counted = varies.spares_demand(
        until, method="simulate", mc_samples=50, seed=1
    )
    assert counted["a"].mean > 0.0


@pytest.mark.parametrize(
    "task",
    [
        restored("kijima2", 0.5, cost=2.0),
        restored("kijima2", 0.5, cost=2.0, replace_every=3)
        | {"replacement_cost": 8.0},
    ],
)
def test_the_best_interval(task):
    plan = unit(task).optimal_replacement_intervals()
    rates = [
        unit(
            {**task, "interval": plan.intervals["a"] * f}
        ).expected_cost_rate()
        for f in (0.9, 0.99, 1.0, 1.01, 1.1)
    ]
    assert min(rates) == rates[2] == pytest.approx(plan.cost_rate, rel=1e-9)
    # A task that is never done, which the search looks at too.
    never = unit().expected_cost_rate()
    assert plan.cost_rate < never
    kept = unit(
        {**task, "cost": 1e3, "replacement_cost": 1e3}
        if len(task) > 3
        else {**task, "cost": 1e3}
    )
    assert kept.optimal_replacement_intervals().intervals["a"] == math.inf


def test_what_is_worked_out_and_what_is_not():
    report = unit(restored("kijima1", 0.3)).analysis_routes()
    for method in (
        "mean_availability",
        "point_availability",
        "expected_cost",
        "expected_cost_rate",
        "expected_events",
        "importances",
        "spares_demand",
        "optimal_replacement_intervals",
    ):
        assert report[method].route == routes.NUMERICAL, method
    says = "restored only partly by its preventive maintenance"
    for task, more, why in (
        (restored("kijima1", 0.3, policy="block"), {}, "fall on the calendar"),
        (
            restored("kijima1", 0.3),
            {"repair": {"model": "kijima1", "q": 0.5}},
            "its repairs do not renew it either",
        ),
    ):
        rbd = unit(task, **more)
        for ask in (rbd.mean_availability, lambda: rbd.expected_events(9.0)):
            with pytest.raises(NotImplementedError, match=says) as refusal:
                ask()
            assert why in str(refusal.value)
            assert "simulation, with availability()" in str(refusal.value)
    with pytest.raises(NotImplementedError, match="taken by the simulations"):
        unit(restored("kijima1", 0.3)).point_availability(
            [5.0], state={"a": NodeState(age=9.0)}
        )
    with pytest.raises(NotImplementedError, match="restored only partly"):
        unit(restored("kijima1", 0.3)).optimal_replacement_intervals(
            objective="eac", discount_rate=0.01
        )


@pytest.mark.parametrize(
    "life, task, why",
    [
        (
            FIXED([100.0]),
            restored("kijima2", 0.5, interval=60.0),
            "may end at an exact time",
        ),
        (
            surv.Weibull.from_params([100.0, 2.0], f0=0.2),
            restored("kijima2", 0.5, replace_every=2),
            "dead on arrival",
        ),
    ],
)
def test_what_only_the_long_run_is_worked_out_for(life, task, why):
    rbd = unit(task, life)
    rbd.mean_availability()
    with pytest.raises(NotImplementedError, match=why) as refusal:
        rbd.point_availability([50.0])
    assert "mean_availability(), expected_cost_rate()" in str(refusal.value)
    assert rbd.analysis_routes()["expected_cost"].route == routes.REFUSED


def test_a_life_of_a_fixed_length_in_the_long_run():
    # It fails at 100 hours: a task at 60 leaves it at 30, one 60 hours later
    # at 45, and 55 hours after that it is 100 old. Two tasks, 175 hours.
    rbd = unit(
        restored("kijima2", 0.5, interval=60.0, cost=2.0),
        FIXED([100.0]),
        FIXED([25.0]),
        downtime_cost=0.0,
    )
    assert rbd.mean_availability() == pytest.approx(175 / 200, rel=1e-12)
    assert rbd.expected_cost_rate() == pytest.approx(15 / 200, rel=1e-12)
