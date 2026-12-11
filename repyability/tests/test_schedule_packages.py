"""Packages on one asset and the visits of a strategy
(repyability.schedule, UC-91 of ``repyability/schedule/README.md``)."""

import json
import random
from datetime import date, timedelta

import pytest

from repyability.schedule import (
    Package,
    PackageTask,
    Recurrence,
    Stop,
    Strategy,
    StrategyTotals,
    StrategyVisits,
    Task,
    Visit,
)

D = date.fromisoformat
FIRST_MONDAYS = [
    "2027-01-04",
    "2027-02-01",
    "2027-03-01",
    "2027-04-05",
    "2027-05-03",
    "2027-06-07",
    "2027-07-05",
    "2027-08-02",
    "2027-09-06",
    "2027-10-04",
    "2027-11-01",
    "2027-12-06",
]


def iso(days):
    return [d.isoformat() for d in days]


def conveyor(resets=None, anchor="2027-02-15", monthly_tasks=None):
    """UC-91's conveyor drive: a monthly inspection, a quarterly service
    and an annual overhaul that covers both."""
    monthly = Package(
        "Monthly inspection",
        every=Recurrence.monthly(weekday="Mon", nth=1),
        tasks=monthly_tasks
        or [PackageTask("Inspect", cost=80.0, duration=1.0)],
        visit_cost=150.0,
        downtime=0.0,
        window=(3, 3),
    )
    quarterly = Package(
        "Quarterly service",
        every=Recurrence.every(3, "months", anchor),
        tasks=[PackageTask("Service", cost=900.0, duration=6.0)],
        visit_cost=400.0,
        downtime=4.0,
        window=(30, 14),
        resets=resets,
    )
    overhaul = Package(
        "Annual overhaul",
        every=Recurrence.yearly(month="November", weekday="Tue", nth=1),
        tasks=[PackageTask("Overhaul", cost=12_000.0, duration=60.0)],
        visit_cost=2_500.0,
        downtime=48.0,
        covers=["Quarterly service", "Monthly inspection"],
    )
    return Strategy([monthly, quarterly, overhaul])


def test_the_overhaul_covers_the_service_and_the_inspection_in_2027():
    plan = conveyor().visits("2027-01-01", "2027-12-31")
    assert isinstance(plan, StrategyVisits)
    (overhaul,) = plan.visits["Annual overhaul"]
    assert overhaul.date == D("2027-11-02") and overhaul.status == "held"
    service = plan.visits["Quarterly service"]
    assert iso(v.due for v in service) == [
        "2027-02-15",
        "2027-05-15",
        "2027-08-15",
        "2027-11-15",
    ]
    assert [v.status for v in service] == ["held"] * 3 + ["covered"]
    last = service[-1]
    assert last.date == D("2027-11-02") and last.moved == -13
    assert last.by == "Annual overhaul" and last.tasks == ()
    assert last.left_off == ("Service",)
    inspection = plan.visits["Monthly inspection"]
    assert iso(v.due for v in inspection) == FIRST_MONDAYS
    covered = [v for v in inspection if v.status == "covered"]
    assert len(covered) == 1 and covered[0].due == D("2027-11-01")
    assert covered[0].date == D("2027-11-02") and covered[0].moved == 1
    # The stop on 2 November holds the overhaul and covers both.
    (stop,) = [s for s in plan.stops if s.date == D("2027-11-02")]
    assert isinstance(stop, Stop)
    assert [v.package for v in stop.held] == ["Annual overhaul"]
    assert {v.package for v in stop.covered} == {
        "Monthly inspection",
        "Quarterly service",
    }
    assert stop.cost == 14_500.0 and stop.downtime == 48.0


def test_the_strategy_against_each_package_on_its_own():
    plan = conveyor().visits("2027-01-01", "2027-12-31")
    assert isinstance(plan.totals, StrategyTotals)
    t, s = plan.totals, plan.separate
    assert (t.stops, t.cost, t.hours, t.downtime) == (15, 20_930.0, 89.0, 60.0)
    assert (s.stops, s.cost, s.hours, s.downtime) == (17, 22_460.0, 96.0, 64.0)
    assert t.visit_cost + t.task_cost == t.cost
    assert t.visit_cost == 11 * 150 + 3 * 400 + 2_500
    assert not (t.no_cost or t.no_hours or t.no_visit_cost or t.no_downtime)


def test_the_service_restarts_from_the_overhaul_by_default():
    plan = conveyor().visits("2027-01-01", "2028-12-31")
    assert plan.next_due == {
        "Monthly inspection": D("2029-01-01"),
        "Quarterly service": D("2029-02-07"),
        "Annual overhaul": D("2029-11-06"),
    }
    service = plan.visits["Quarterly service"]
    assert iso(v.due for v in service[4:]) == [
        "2028-02-02",
        "2028-05-02",
        "2028-08-02",
        "2028-11-02",
    ]
    last = service[-1]
    assert last.status == "covered" and last.date == D("2028-11-07")
    assert last.moved == 5
    one_year = conveyor().visits("2027-01-01", "2027-12-31")
    assert one_year.next_due["Quarterly service"] == D("2028-02-02")
    assert one_year.next_due["Monthly inspection"] == D("2028-01-03")


def test_the_service_keeps_its_dates_with_resets_false():
    plan = conveyor(resets=False).visits("2027-01-01", "2028-12-31")
    service = plan.visits["Quarterly service"]
    assert iso(v.due for v in service[4:]) == [
        "2028-02-15",
        "2028-05-15",
        "2028-08-15",
        "2028-11-15",
    ]
    assert service[-1].date == D("2028-11-07") and service[-1].moved == -8
    assert [v.status for v in service] == ["held"] * 3 + ["covered"] + [
        "held"
    ] * 3 + ["covered"]


def test_a_near_miss_is_held_on_its_own_date():
    # Counted from 15 January the service is due 15 October, its window
    # ending 29 October: the overhaul on 2 November is outside it.
    plan = conveyor(anchor="2027-01-15").visits("2027-01-01", "2027-12-31")
    service = plan.visits["Quarterly service"]
    assert iso(v.date for v in service) == [
        "2027-01-15",
        "2027-04-15",
        "2027-07-15",
        "2027-10-15",
    ]
    assert all(v.status == "held" for v in service)


def test_every_third_visit_from_the_second_keeps_its_rhythm():
    tasks = [
        PackageTask("Inspect", cost=80.0, duration=1.0),
        PackageTask("Sample the oil", cost=40.0, every_nth=3, first=2),
    ]
    plan = conveyor(monthly_tasks=tasks).visits("2027-01-01", "2027-12-31")
    inspection = plan.visits["Monthly inspection"]
    with_sample = [v for v in inspection if "Sample the oil" in v.tasks]
    assert iso(v.date for v in with_sample) == [
        "2027-02-01",
        "2027-05-03",
        "2027-08-02",
    ]
    # Visit 11 (1 November) was covered: its sample left off, not done.
    eleventh = inspection[10]
    assert eleventh.number == 11 and eleventh.status == "covered"
    assert eleventh.left_off == ("Inspect", "Sample the oil")
    assert [v.number for v in inspection] == list(range(1, 13))
    assert plan.totals.task_cost == 11 * 80 + 3 * 40 + 3 * 900 + 12_000


def test_first_and_every_nth_on_a_visit():
    task = PackageTask("t", every_nth=3, first=2)
    assert [n for n in range(1, 12) if task.on_visit(n)] == [2, 5, 8, 11]
    assert [n for n in range(1, 5) if PackageTask("u").on_visit(n)] == [
        1,
        2,
        3,
        4,
    ]
    assert [
        n for n in range(1, 9) if PackageTask("v", first=4).on_visit(n)
    ] == [
        4,
        5,
        6,
        7,
        8,
    ]


def test_a_task_covers_another_at_the_same_stop():
    # The weekly check of belt tension is left off on the day the belt is
    # replaced, at the monthly visit; on the other weeks it is done.
    weekly = Package(
        "Weekly check",
        every=Recurrence.weekly("Mon"),
        tasks=[PackageTask("Check belt tension", cost=20.0, duration=0.5)],
        visit_cost=50.0,
    )
    monthly = Package(
        "Monthly",
        every=Recurrence.monthly(weekday="Mon", nth=1),
        tasks=[
            PackageTask(
                "Replace the belt",
                cost=300.0,
                duration=2.0,
                covers="Check belt tension",
            )
        ],
        visit_cost=150.0,
    )
    plan = Strategy([weekly, monthly]).visits("2027-01-01", "2027-01-31")
    first = plan.stops[0]
    assert first.date == D("2027-01-04")
    assert first.tasks == (("Monthly", "Replace the belt"),)
    assert first.left_off == (("Weekly check", "Check belt tension"),)
    # One stop, the larger call-out, and the check not counted.
    assert first.visit_cost == 150.0 and first.task_cost == 300.0
    assert first.hours == 2.0
    weekly_visit = plan.visits["Weekly check"][0]
    assert weekly_visit.status == "held" and weekly_visit.tasks == ()
    assert weekly_visit.left_off == ("Check belt tension",)
    others = plan.stops[1:]
    assert [s.tasks for s in others] == [
        (("Weekly check", "Check belt tension"),)
    ] * 3
    # Each on its own, the check is done every week, a stop each.
    assert plan.separate.stops == 5 and plan.totals.stops == 4
    assert plan.separate.task_cost == 4 * 20 + 300


def test_a_task_left_off_covers_nothing():
    a = PackageTask("A", covers="B")
    b = PackageTask("B", covers="C")
    c = PackageTask("C")
    p = Package(
        "P", every=Recurrence.every(1, "weeks", "2027-01-04"), tasks=[a, b, c]
    )
    plan = Strategy([p]).visits("2027-01-04", "2027-01-04")
    (stop,) = plan.stops
    assert stop.tasks == (("P", "A"), ("P", "C"))
    assert stop.left_off == (("P", "B"),)


def test_visits_on_one_date_are_one_stop():
    def two(downtime_a, downtime_b):
        a = Package(
            "A",
            every=Recurrence.monthly(day=1),
            visit_cost=100.0,
            downtime=downtime_a,
        )
        b = Package(
            "B",
            every=Recurrence.every(2, "months", "2027-01-01"),
            visit_cost=250.0,
            downtime=downtime_b,
        )
        return Strategy([a, b])

    plan = two(2.0, 5.0).visits("2027-01-01", "2027-03-31")
    assert [s.date for s in plan.stops] == [
        D("2027-01-01"),
        D("2027-02-01"),
        D("2027-03-01"),
    ]
    first = plan.stops[0]
    assert len(first.held) == 2
    assert first.visit_cost == 250.0 and first.downtime == 5.0
    assert first.task_cost == 0.0 and first.hours == 0.0
    summed = two(2.0, 5.0).visits("2027-01-01", "2027-03-31", downtime="sum")
    assert summed.stops[0].downtime == 7.0
    assert summed.totals.downtime == 7.0 + 2.0 + 7.0
    assert plan.totals.stops == 3 and plan.separate.stops == 5
    assert plan.separate.visit_cost == 3 * 100 + 2 * 250
    assert plan.separate.downtime == 3 * 2 + 2 * 5
    assert "sum of them" in " ".join(summed.notes)


def test_what_was_never_given_is_named_not_counted():
    a = Package(
        "A",
        every=Recurrence.monthly(day=1),
        tasks=[PackageTask("x", cost=10.0), PackageTask("y")],
        visit_cost=100.0,
    )
    b = Package("B", every=Recurrence.every(2, "months", "2027-01-01"))
    plan = Strategy([a, b]).visits("2027-01-01", "2027-02-28")
    t = plan.totals
    assert t.visit_cost == 200.0 and t.task_cost == 20.0 and t.cost == 220.0
    assert t.hours is None and t.downtime is None
    assert t.no_visit_cost == ("B",)
    assert t.no_downtime == ("A", "B")
    assert t.no_cost == (("A", "y"),)
    assert t.no_hours == (("A", "x"), ("A", "y"))
    alone = Strategy([b]).visits("2027-01-01", "2027-02-28")
    assert alone.totals.visit_cost is None and alone.totals.cost is None
    assert alone.totals.task_cost == 0.0
    nothing = Strategy([b]).visits("2027-02-02", "2027-02-28")
    assert nothing.totals.stops == 0 and nothing.totals.cost == 0.0


def test_with_no_links_each_package_is_its_own_task():
    rng = random.Random(91)
    rules = [
        lambda a: Recurrence.every(rng.randint(1, 9), "weeks", a),
        lambda a: Recurrence.every(rng.randint(1, 5), "months", a),
        lambda a: Recurrence.monthly(day=rng.randint(1, 31)),
        lambda a: Recurrence.weekly(rng.choice(["Mon", "Wed", "Sat"])),
        lambda a: Recurrence.yearly(month=rng.randint(1, 12), day=15),
    ]
    for trial in range(30):
        start = D("2027-01-01") + timedelta(days=rng.randint(0, 400))
        end = start + timedelta(days=rng.randint(0, 800))
        packages = []
        for i in range(3):
            anchor = start + timedelta(days=rng.randint(-200, 100))
            last = (
                None
                if rng.random() < 0.5
                else start - timedelta(days=rng.randint(1, 90))
            )
            packages.append(
                Package(
                    f"p{i}",
                    every=rng.choice(rules)(anchor),
                    window=(rng.randint(0, 20), rng.randint(0, 20)),
                    last_done=last,
                    visit_cost=10.0,
                )
            )
        plan = Strategy(packages).visits(start, end)
        for p in packages:
            task = Task(p.name, every=p.every, last_done=p.last_done)
            due = task.due(start, end)
            visits = plan.visits[p.name]
            assert [v.due for v in visits] == list(due.dates), trial
            assert [v.date for v in visits] == list(due.done), trial
            assert all(v.status == "held" for v in visits)
            one = Strategy([p]).visits(start, end)
            assert one.totals == one.separate


def test_an_overdue_visit_is_held_on_the_start():
    p = Package(
        "P",
        every=Recurrence.every(1, "months", "2027-01-10"),
        last_done="2027-01-10",
    )
    plan = Strategy([p]).visits("2027-03-01", "2027-04-30")
    first = plan.visits["P"][0]
    assert first.overdue and first.due == D("2027-02-10")
    assert first.date == D("2027-03-01") and first.moved == 19
    assert iso(v.date for v in plan.visits["P"]) == [
        "2027-03-01",
        "2027-04-01",
    ]
    assert any("overdue" in n for n in plan.notes)


def test_a_visit_covered_after_the_period_belongs_to_the_next():
    # Due 30 December, covered on 3 January: not this year's stop.
    small = Package(
        "S",
        every=Recurrence.on(["2027-12-30"]),
        window=(0, 5),
        visit_cost=1.0,
    )
    big = Package(
        "B", every=Recurrence.on(["2028-01-03"]), covers="S", visit_cost=2.0
    )
    plan = Strategy([small, big]).visits("2027-01-01", "2027-12-31")
    assert plan.visits["S"] == () and plan.stops == ()
    assert plan.next_due["S"] == D("2027-12-30")
    assert plan.separate.stops == 1


def test_the_nearest_covering_visit_and_the_earlier_on_a_tie():
    small = Package("S", every=Recurrence.on(["2027-06-10"]), window=(5, 5))
    a = Package(
        "A", every=Recurrence.on(["2027-06-07", "2027-06-13"]), covers="S"
    )
    plan = Strategy([small, a]).visits("2027-06-01", "2027-06-30")
    assert plan.visits["S"][0].date == D("2027-06-07")
    b = Package(
        "B", every=Recurrence.on(["2027-06-05", "2027-06-15"]), covers="S"
    )
    plan = Strategy([small, b]).visits("2027-06-01", "2027-06-30")
    assert plan.visits["S"][0].date == D("2027-06-05")
    assert plan.visits["S"][0].moved == -5


def test_a_covered_visit_covers_nothing_itself():
    # C covers B, B covers A; B is covered on 1 June, so A, due then, is
    # held: B was not held.
    a = Package("A", every=Recurrence.on(["2027-06-01"]))
    b = Package("B", every=Recurrence.on(["2027-06-01"]), covers="A")
    c = Package("C", every=Recurrence.on(["2027-06-01"]), covers="B")
    plan = Strategy([a, b, c]).visits("2027-06-01", "2027-06-01")
    assert plan.visits["A"][0].status == "held"
    assert plan.visits["B"][0].status == "covered"
    (stop,) = plan.stops
    assert [v.package for v in stop.held] == ["A", "C"]


def test_round_trips_through_plain_data():
    tasks = [
        PackageTask("Inspect", cost=80.0, duration=1.0),
        PackageTask("Sample", every_nth=3, first=2, covers="Inspect"),
    ]
    strategy = conveyor(resets=False, monthly_tasks=tasks)
    data = json.loads(json.dumps(strategy.to_dict()))
    again = Strategy.from_dict(data)
    assert again == strategy
    for p in strategy.packages:
        assert Package.from_dict(p.to_dict()) == p
    plan = strategy.visits("2027-01-01", "2027-12-31")
    assert again.visits("2027-01-01", "2027-12-31") == plan
    out = json.loads(json.dumps(plan.to_dict()))
    assert out["totals"]["cost"] == plan.totals.cost
    assert out["visits"]["Quarterly service"][0]["due"] == "2027-02-15"
    assert isinstance(plan.stops[0].held[0], Visit)
    p = Package(
        "P",
        every=Recurrence.every(1, "months", "2027-01-01"),
        last_done="2027-01-01",
        downtime=2.0,
        window=(1, 2),
    )
    assert Package.from_dict(p.to_dict()) == p
    with pytest.raises(ValueError, match="not a saved package"):
        Package.from_dict({"kind": "task"})
    with pytest.raises(ValueError, match="later version"):
        Strategy.from_dict({"kind": "strategy", "version": 99, "packages": []})


def test_describe():
    strategy = conveyor()
    text = strategy.describe()
    assert "Annual overhaul: the first Tuesday of November" in text
    assert "covers Quarterly service, Monthly inspection" in text
    assert "3 days early to 3 days late" in text
    assert PackageTask("Inspect").describe() == "Inspect: on every visit"


def test_refusals():
    rule = Recurrence.monthly(day=1)
    a = Package("A", every=rule)
    with pytest.raises(ValueError, match="'A' is used more than once"):
        Strategy([a, Package("A", every=rule)])
    with pytest.raises(ValueError, match="'A' covers 'Z', which is not"):
        Strategy([Package("A", every=rule, covers="Z")])
    with pytest.raises(ValueError, match="links loop: 'A' -> 'B' -> 'A'"):
        Strategy(
            [
                Package("A", every=rule, covers="B"),
                Package("B", every=rule, covers="A"),
            ]
        )
    with pytest.raises(ValueError, match="covers itself"):
        Package("A", every=rule, covers="A")
    for bad in ((-1, 0), (0, -2), (1.5, 0), (3,), 3):
        with pytest.raises(ValueError, match="window must be two whole"):
            Package("A", every=rule, window=bad)
    with pytest.raises(ValueError, match="names that differ"):
        Package("A", every=rule, tasks=[PackageTask("t"), PackageTask("t")])
    with pytest.raises(TypeError, match="every must be a Recurrence"):
        Package("A", every=3)
    with pytest.raises(ValueError, match="every_nth must be a whole"):
        PackageTask("t", every_nth=0)
    with pytest.raises(ValueError, match="first must be a whole"):
        PackageTask("t", first=0)
    with pytest.raises(ValueError, match="cost must be a number"):
        PackageTask("t", cost=-1)
    with pytest.raises(ValueError, match="covers itself"):
        PackageTask("t", covers="t")
    t1 = PackageTask("t1", covers="t2")
    t2 = PackageTask("t2", covers="t1")
    with pytest.raises(ValueError, match="task links loop"):
        Strategy([Package("A", every=rule, tasks=[t1, t2])])
    with pytest.raises(ValueError, match="'t1' of package 'A' covers 'zz'"):
        Strategy(
            [Package("A", every=rule, tasks=[PackageTask("t1", covers="zz")])]
        )
    with pytest.raises(ValueError, match="downtime must be 'longest'"):
        Strategy([a]).visits("2027-01-01", "2027-02-01", downtime="max")
    with pytest.raises(TypeError, match="list of Package"):
        Strategy(a)
    with pytest.raises(ValueError, match="at least one package"):
        Strategy([])
    late = Package("L", every=rule, last_done="2028-01-01")
    with pytest.raises(ValueError, match="after the period ends"):
        Strategy([late]).visits("2027-01-01", "2027-12-31")


# ------------------------------------------------------------ UC-92


def shutdowns():
    return Package(
        "Shutdown",
        every=Recurrence.monthly(
            weekday="Tue", nth=1, every=3, anchor="2027-02-01"
        ),
    )


def oil_change(**options):
    return Package(
        "Gearbox oil change",
        every=Recurrence.every(6, "months", "2027-03-10"),
        last_done="2027-03-10",
        needs="Shutdown",
        tasks=[PackageTask("Change the oil", cost=600.0)],
        **options,
    )


def test_the_oil_change_is_done_at_the_last_shutdown_before_it():
    plan = Strategy([shutdowns(), oil_change()]).visits(
        "2027-01-01", "2028-12-31"
    )
    oil = plan.visits["Gearbox oil change"]
    assert [(str(v.due), str(v.date), v.moved) for v in oil] == [
        ("2027-09-10", "2027-08-03", -38),
        ("2028-02-03", "2028-02-01", -2),
        ("2028-08-01", "2028-08-01", 0),
        # Due 1 Feb 2029; the February shutdown is on 6 Feb, after it.
        ("2029-02-01", "2028-11-07", -86),
    ]
    assert all(v.status == "needs" and v.by == "Shutdown" for v in oil)
    assert oil[0].tasks == ("Change the oil",)
    # Each at a shutdown's stop: no stop of its own.
    assert plan.totals.stops == 8 and plan.separate.stops == 8 + 3
    # A late window of 5 days takes the last one to 6 Feb 2029.
    later = Strategy([shutdowns(), oil_change(window=(0, 5))]).visits(
        "2027-01-01", "2028-12-31"
    )
    assert len(later.visits["Gearbox oil change"]) == 3
    assert later.next_due["Gearbox oil change"] == D("2029-02-01")


def test_the_oil_change_keeping_its_dates_is_done_early_each_time():
    plan = Strategy([shutdowns(), oil_change(resets=False)]).visits(
        "2027-01-01", "2028-12-31"
    )
    oil = plan.visits["Gearbox oil change"]
    assert iso(v.due for v in oil) == [
        "2027-09-10",
        "2028-03-10",
        "2028-09-10",
    ]
    assert [v.moved for v in oil] == [-38, -38, -40]


def test_with_no_needed_visit_it_is_held_and_marked_unplaced():
    stops = Package("Stops", every=Recurrence.on(["2027-02-01"]))
    task = Package(
        "T",
        every=Recurrence.every(3, "months", "2027-01-15"),
        needs="Stops",
        visit_cost=10.0,
    )
    plan = Strategy([stops, task]).visits("2027-01-01", "2027-12-31")
    visits = plan.visits["T"]
    assert [v.status for v in visits] == ["unplaced", "needs"] + [
        "unplaced"
    ] * 3
    # 15 Jan: no stop before it; 15 Apr: the stop on 1 Feb; then none
    # after it was last done.
    assert iso(v.date for v in visits) == [
        "2027-01-15",
        "2027-02-01",
        "2027-05-01",
        "2027-08-01",
        "2027-11-01",
    ]
    assert sum(n.startswith("'T' due") for n in plan.notes) == 4


def test_needs_comes_before_covers():
    big = Package("Big", every=Recurrence.on(["2027-06-05"]), covers="Small")
    stop = Package("Stop", every=Recurrence.on(["2027-06-01"]))
    small = Package(
        "Small",
        every=Recurrence.on(["2027-06-06"]),
        window=(10, 0),
        needs="Stop",
    )
    plan = Strategy([big, stop, small]).visits("2027-06-01", "2027-06-30")
    (v,) = plan.visits["Small"]
    assert v.status == "needs" and v.date == D("2027-06-01")


def test_the_lubrication_round_joins_the_inspection_when_close():
    inspection = Package(
        "Monthly inspection",
        every=Recurrence.monthly(weekday="Mon", nth=1),
        window=(3, 3),
        visit_cost=150.0,
        downtime=1.0,
    )
    round_ = Package(
        "Lubrication round",
        every=Recurrence.every(5, "weeks", "2027-01-13"),
        window=(7, 7),
        joins="Monthly inspection",
        visit_cost=100.0,
        downtime=2.0,
        tasks=[PackageTask("Grease", cost=50.0, duration=1.0)],
    )
    plan = Strategy([inspection, round_]).visits("2027-01-01", "2027-12-31")
    rounds = plan.visits["Lubrication round"]
    assert [(str(v.due), str(v.date), v.status, v.moved) for v in rounds] == [
        ("2027-01-13", "2027-01-13", "held", 0),
        ("2027-02-17", "2027-02-17", "held", 0),
        ("2027-03-24", "2027-03-24", "held", 0),
        ("2027-04-28", "2027-05-03", "joined", 5),
        ("2027-06-07", "2027-06-07", "joined", 0),
        ("2027-07-12", "2027-07-05", "joined", -7),
        ("2027-08-09", "2027-08-02", "joined", -7),
        ("2027-09-06", "2027-09-06", "joined", 0),
        ("2027-10-11", "2027-10-04", "joined", -7),
        ("2027-11-08", "2027-11-01", "joined", -7),
        ("2027-12-06", "2027-12-06", "joined", 0),
    ]
    assert all(v.tasks == ("Grease",) for v in rounds)
    assert rounds[3].by == "Monthly inspection"
    assert plan.totals.stops == 15 and plan.separate.stops == 23
    joined = [s for s in plan.stops if s.date == D("2027-05-03")][0]
    assert joined.visit_cost == 150.0 and joined.downtime == 2.0
    assert joined.task_cost == 50.0
    assert plan.totals.visit_cost == 12 * 150 + 3 * 100
    assert plan.separate.visit_cost == 12 * 150 + 11 * 100
    alone = Package(
        "Lubrication round",
        every=Recurrence.every(5, "weeks", "2027-01-13"),
    )
    own = Strategy([alone]).visits("2027-01-01", "2027-12-31")
    assert iso(v.date for v in own.visits["Lubrication round"]) == [
        "2027-01-13",
        "2027-02-17",
        "2027-03-24",
        "2027-04-28",
        "2027-06-02",
        "2027-07-07",
        "2027-08-11",
        "2027-09-15",
        "2027-10-20",
        "2027-11-24",
        "2027-12-29",
    ]


def test_a_belt_check_joins_known_production_stops():
    stops = Package(
        "Production stops",
        every=Recurrence.on(["2027-03-17", "2027-09-22"]),
        visit_cost=0.0,
        downtime=0.0,
    )
    belt = Package(
        "Belt check",
        every=Recurrence.every(6, "months", "2027-03-01"),
        window=(21, 21),
        joins="Production stops",
        visit_cost=300.0,
        downtime=3.0,
        tasks=[PackageTask("Check the belt", cost=200.0, duration=2.0)],
    )
    plan = Strategy([stops, belt]).visits("2027-01-01", "2027-12-31")
    checks = plan.visits["Belt check"]
    assert [(str(v.due), str(v.date), v.moved) for v in checks] == [
        ("2027-03-01", "2027-03-17", 16),
        ("2027-09-17", "2027-09-22", 5),
    ]
    assert all(v.status == "joined" for v in checks)
    assert plan.next_due == {
        "Production stops": None,
        "Belt check": D("2028-03-22"),
    }
    assert plan.totals.stops == 2 and plan.totals.cost == 1_000.0
    assert plan.separate.stops == 4


def test_a_joined_visit_is_held_for_those_that_join_or_need_it():
    # C joins B, B joins A: C finds B on A's date.
    a = Package("A", every=Recurrence.on(["2027-06-10"]))
    b = Package(
        "B", every=Recurrence.on(["2027-06-08"]), window=(0, 3), joins="A"
    )
    c = Package(
        "C", every=Recurrence.on(["2027-06-12"]), window=(2, 0), joins="B"
    )
    plan = Strategy([c, b, a]).visits("2027-06-01", "2027-06-30")
    assert plan.visits["B"][0].date == D("2027-06-10")
    assert plan.visits["C"][0].date == D("2027-06-10")
    (stop,) = plan.stops
    assert [v.package for v in stop.held] == ["C", "B", "A"]


def test_links_through_joins_and_needs_do_not_loop():
    rule = Recurrence.monthly(day=1)
    with pytest.raises(ValueError, match="links loop"):
        Strategy(
            [
                Package("A", every=rule, joins="B"),
                Package("B", every=rule, needs="C"),
                Package("C", every=rule, joins="A"),
            ]
        )
    with pytest.raises(ValueError, match="joins itself"):
        Package("A", every=rule, joins="A")
    with pytest.raises(ValueError, match="'A' needs 'Z', which is not"):
        Strategy([Package("A", every=rule, needs=["Z"])])
    p = Package("A", every=rule, joins="B", needs=["C", "D"])
    assert Package.from_dict(p.to_dict()) == p
    assert "joins B; needs C, D" in p.describe()


# ------------------------------------------------------------ UC-93


def pump(rate=7.0):
    from repyability.schedule import DutyPlan, Rate

    plan = DutyPlan(Rate(rate, per="day"))
    return plan.forecast("2027-01-01", "2029-01-01", readings={"hours": 0})


def service_and_overhaul(resets=None, also=None):
    from repyability.schedule import Usage

    service = Package(
        "Service",
        every=Usage(250, "hours"),
        also=also,
        last_done="2027-01-01",
        last_done_reading=0,
        window=(10, 10),
        resets=resets,
    )
    overhaul = Package(
        "Overhaul",
        every=Recurrence.every(6, "months", "2027-07-01"),
        covers="Service",
    )
    return Strategy([service, overhaul])


def test_the_service_by_hours_is_covered_by_the_overhaul():
    usage = pump()
    plan = service_and_overhaul().visits("2027-01-01", "2027-12-31", usage)
    service = plan.visits["Service"]
    assert iso(v.due for v in service[:5]) == [
        "2027-02-05",
        "2027-03-13",
        "2027-04-18",
        "2027-05-23",
        "2027-06-28",
    ]
    assert [v.reading for v in service[:5]] == pytest.approx(
        [250, 500, 750, 1000, 1250]
    )
    covered = service[4]
    assert covered.status == "covered" and covered.date == D("2027-07-01")
    assert covered.moved == 3
    assert usage.at("2027-07-01")["hours"] == pytest.approx(1267)
    # Restarting from the reading on 1 July.
    assert service[5].due == D("2027-08-05")
    assert service[5].reading == pytest.approx(1517)
    assert iso(v.due for v in service[6:]) == [
        "2027-09-10",
        "2027-10-16",
        "2027-11-20",
    ]
    # Due 26 December, covered on 1 January 2028: next year's.
    assert plan.next_due["Service"] == D("2027-12-26")
    next_year = service_and_overhaul().visits(
        "2027-01-01", "2028-01-31", usage
    )
    last = next_year.visits["Service"][9]
    assert last.due == D("2027-12-26") and last.date == D("2028-01-01")
    assert last.status == "covered" and last.moved == 6


def test_the_service_keeping_its_readings():
    plan = service_and_overhaul(resets=False).visits(
        "2027-01-01", "2027-12-31", pump()
    )
    service = plan.visits["Service"]
    assert service[5].due == D("2027-08-03")
    assert service[5].reading == pytest.approx(1500)
    assert [v.reading for v in service] == pytest.approx(
        [250 * k for k in range(1, 10)]
    )


def test_five_held_and_one_covered_to_the_end_of_august():
    plan = service_and_overhaul().visits("2027-01-01", "2027-08-31", pump())
    statuses = [v.status for v in plan.visits["Service"]]
    assert statuses.count("held") == 5 and statuses.count("covered") == 1
    alone = Strategy([service_and_overhaul().packages[0]]).visits(
        "2027-01-01", "2027-08-31", pump()
    )
    assert len(alone.visits["Service"]) == 6
    # Each on its own, in the same call:
    assert plan.separate.stops == 6 + 1


def test_the_six_month_limit_meets_the_overhaul_on_a_standby_pump():
    six = Recurrence.every(6, "months", "2027-01-01")
    plan = service_and_overhaul(also=six).visits(
        "2027-01-01", "2028-12-31", pump(rate=1.0)
    )
    service = plan.visits["Service"]
    assert [(str(v.due), v.limit, v.status) for v in service] == [
        ("2027-07-01", "also", "covered"),
        ("2028-01-01", "also", "covered"),
        ("2028-07-01", "also", "covered"),
    ]
    assert any(
        "'Service': the limit \"every 250 hours\" set none" in n
        for n in plan.notes
    )
    busy = service_and_overhaul(also=six).visits(
        "2027-01-01", "2027-12-31", pump()
    )
    assert {v.limit for v in busy.visits["Service"]} == {"every"}
    assert any("set none" in n and "6 months" in n for n in busy.notes)


def test_a_package_by_use_needs_the_usage():
    with pytest.raises(ValueError, match="give usage="):
        service_and_overhaul().visits("2027-01-01", "2027-12-31")


# ------------------------------------------------------------ UC-94


def test_the_strategy_and_each_on_its_own_by_month():
    from repyability.schedule import StrategyByPeriod

    plan = conveyor().visits("2027-01-01", "2027-12-31")
    months = plan.by_period("month")
    assert isinstance(months, StrategyByPeriod)
    assert len(months.starts) == 12 and months.ends[-1] == D("2027-12-31")

    def row(totals):
        return [(t.stops, t.cost, t.hours, t.downtime) for t in totals]

    plain, busy = (1, 230.0, 1.0, 0.0), (2, 1_530.0, 7.0, 4.0)
    expected = [plain, busy, plain, plain, busy, plain, plain, busy, plain]
    expected += [plain, (1, 14_500.0, 60.0, 48.0), plain]
    assert row(months.strategy) == expected
    alone = expected[:10] + [(3, 16_030.0, 67.0, 52.0), plain]
    assert row(months.separate) == alone


def test_the_periods_add_up_to_the_whole():
    rng = random.Random(94)
    for trial in range(20):
        start = D("2027-01-01") + timedelta(days=rng.randint(0, 200))
        end = start + timedelta(days=rng.randint(0, 900))
        a = Package(
            "A",
            every=Recurrence.every(rng.randint(1, 8), "weeks", start),
            visit_cost=float(rng.randint(0, 9)),
            downtime=float(rng.randint(0, 9)),
            window=(rng.randint(0, 9), rng.randint(0, 9)),
            tasks=[PackageTask("a", cost=3.0, duration=1.0, every_nth=2)],
        )
        b = Package(
            "B",
            every=Recurrence.monthly(day=rng.randint(1, 28)),
            visit_cost=50.0,
            downtime=float(rng.randint(0, 30)),
            window=(rng.randint(0, 9), rng.randint(0, 9)),
            tasks=[PackageTask("b", cost=20.0, duration=4.0)],
            covers=rng.choice([(), ("A",)]),
            joins=rng.choice([(), ("C",)]),
        )
        c = Package(
            "C",
            every=Recurrence.every(rng.randint(2, 6), "months", start),
            visit_cost=200.0,
            tasks=[PackageTask("c", duration=9.0)],
        )
        plan = Strategy([a, b, c]).visits(start, end)
        for period in ("day", "week", "month", "quarter", "year"):
            parts = plan.by_period(period, year_start=rng.randint(1, 12))
            for mine, whole in (
                (parts.strategy, plan.totals),
                (parts.separate, plan.separate),
            ):
                assert sum(t.stops for t in mine) == whole.stops
                for key in (
                    "visit_cost",
                    "task_cost",
                    "cost",
                    "hours",
                    "downtime",
                ):
                    got = sum(getattr(t, key) or 0.0 for t in mine)
                    assert got == pytest.approx(getattr(whole, key) or 0.0)
            assert parts.starts[0] == start and parts.ends[-1] == end
            for a_end, b_start in zip(parts.ends, parts.starts[1:]):
                assert b_start == a_end + timedelta(days=1)


def test_financial_years():
    plan = conveyor().visits("2027-01-01", "2028-12-31")
    years = plan.by_period("year", year_start="July")
    assert iso(years.ends) == ["2027-06-30", "2028-06-30", "2028-12-31"]
    assert sum(t.stops for t in years.strategy) == plan.totals.stops
    with pytest.raises(ValueError, match="period must be one of"):
        plan.by_period("fortnight")


def test_each_package_counted_with_its_longest_gap():
    plan = conveyor().visits("2027-01-01", "2027-12-31")
    q = plan.packages["Quarterly service"]
    assert (q.due, q.held, q.covered, q.joined) == (4, 3, 1, 0)
    assert (q.most_early, q.most_late, q.longest_gap) == (13, 0, 92)
    m = plan.packages["Monthly inspection"]
    assert (m.due, m.held, m.covered) == (12, 11, 1)
    assert (m.most_early, m.most_late, m.longest_gap) == (0, 1, 35)
    o = plan.packages["Annual overhaul"]
    assert o.due == 1 and o.longest_gap is None
    restart = conveyor().visits("2027-01-01", "2028-12-31")
    assert restart.packages["Quarterly service"].longest_gap == 97
    keep = conveyor(resets=False).visits("2027-01-01", "2028-12-31")
    assert keep.packages["Quarterly service"].longest_gap == 105
    # Up to the first 2028 visit, restarting: 92 days, 2 Nov to 2 Feb.
    early = conveyor().visits("2027-01-01", "2028-03-31")
    assert early.packages["Quarterly service"].longest_gap == 92
    # Joined and needed visits are counted as such.
    plan = Strategy([shutdowns(), oil_change()]).visits(
        "2027-01-01", "2028-12-31"
    )
    oil = plan.packages["Gearbox oil change"]
    assert (oil.needs, oil.most_early) == (4, 86)
    # From last done (10 March 2027), 146 days to 3 August; then 182 to
    # 1 February 2028, 182 to 1 August and 98 to 7 November.
    assert oil.longest_gap == 182
    out = json.loads(json.dumps(plan.to_dict()))
    assert out["packages"]["Gearbox oil change"]["needs"] == 4


# ------------------------------------------------------------ UC-95


def test_the_monthly_and_the_four_weekly_drift_past_each_other():
    from repyability.schedule import Alignment, PairAlignment

    first = Package("Monthly", every=Recurrence.monthly(day=1))
    four = Package(
        "4-weekly",
        every=Recurrence.every(4, "weeks", "2027-01-01"),
        window=(3, 3),
    )
    result = Strategy([four, first]).alignment("2027-01-01", "2027-12-31")
    assert isinstance(result, Alignment)
    (pair,) = result.pairs
    assert isinstance(pair, PairAlignment)
    assert (pair.longer, pair.shorter) == ("Monthly", "4-weekly")
    assert len(pair.dates) == 12
    assert pair.offsets == (0, -3, -3, -6, -8, -11, -13, 12, 9, 7, 4, 2)
    assert (pair.same_day, pair.within_window, pair.nearest_miss) == (1, 4, 2)
    assert (
        json.loads(json.dumps(result.to_dict()))["pairs"][0]["nearest_miss"]
        == 2
    )


def test_intervals_on_one_anchor_nest():
    monthly = Package("M", every=Recurrence.every(1, "months", "2027-01-01"))
    quarterly = Package("Q", every=Recurrence.every(3, "months", "2027-01-01"))
    yearly = Package("Y", every=Recurrence.every(1, "years", "2027-01-01"))
    pairs = (
        Strategy([monthly, quarterly, yearly])
        .alignment("2027-01-01", "2027-12-31")
        .pairs
    )
    by = {(p.longer, p.shorter): p for p in pairs}
    mq = by[("Q", "M")]
    assert (len(mq.dates), mq.same_day, mq.nearest_miss) == (4, 4, None)
    assert by[("Y", "M")].same_day == 1 and by[("Y", "Q")].same_day == 1


def test_the_near_miss_of_uc_91_is_18_days():
    strategy = conveyor(anchor="2027-01-15")
    pairs = strategy.alignment("2027-01-01", "2027-12-31").pairs
    (pair,) = [
        p
        for p in pairs
        if {p.longer, p.shorter} == {"Annual overhaul", "Quarterly service"}
    ]
    assert pair.longer == "Annual overhaul"
    assert pair.offsets == (-18,) and pair.nearest_miss == 18
    assert pair.same_day == 0 and pair.within_window == 0
    # From 15 February, the overhaul is within the service's window.
    pairs = conveyor().alignment("2027-01-01", "2027-12-31").pairs
    (pair,) = [p for p in pairs if p.longer == "Annual overhaul"][1:]
    assert pair.shorter == "Quarterly service"
    assert pair.offsets == (13,) and pair.within_window == 1


def test_a_pair_with_no_dates():
    a = Package("A", every=Recurrence.on(["2026-01-01"]))
    b = Package("B", every=Recurrence.monthly(day=1))
    (pair,) = Strategy([a, b]).alignment("2027-01-01", "2027-03-31").pairs
    assert pair.longer == "A" and pair.dates == ()
    assert pair.nearest_miss is None
    (pair,) = Strategy([b, a]).alignment("2027-01-01", "2027-03-31").pairs
    assert pair.longer == "A"
    c = Package("C", every=Recurrence.on(["2026-06-01"]))
    (pair,) = Strategy([b, c]).alignment("2027-01-01", "2027-03-31").pairs
    assert pair.longer == "C"


def test_offsets_against_a_search_of_every_date():
    rng = random.Random(95)
    for trial in range(30):
        start = D("2027-01-01") + timedelta(days=rng.randint(0, 300))
        end = start + timedelta(days=rng.randint(30, 700))
        a = Package(
            "A",
            every=Recurrence.every(rng.randint(1, 10), "weeks", start),
        )
        b = Package(
            "B",
            every=Recurrence.monthly(day=rng.randint(1, 28)),
            window=(rng.randint(0, 10), rng.randint(0, 10)),
        )
        (pair,) = Strategy([a, b]).alignment(start, end).pairs
        longer, shorter = (a, b) if pair.longer == "A" else (b, a)
        theirs = (
            Task("t", every=shorter.every)
            .due(start, end + timedelta(days=366))
            .dates
        )
        mine = Task("t", every=longer.every).due(start, end).dates
        assert pair.dates == mine
        for t, offset in zip(mine, pair.offsets):
            best = min(theirs, key=lambda d: (abs((d - t).days), d))
            assert offset == (best - t).days
        early, late = shorter.window
        assert pair.within_window == sum(
            any(-late <= (d - t).days <= early for d in theirs) for t in mine
        )
