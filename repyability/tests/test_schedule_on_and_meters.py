"""A task on its package's visits that fall on a rule's dates, and packages
that go by counters of their own in one plan (repyability.schedule, UC-197 and
UC-198 of ``repyability/schedule/README.md``)."""

import json
from datetime import timedelta

import numpy as np
import pytest

from repyability.schedule import (
    DutyPlan,
    Package,
    PackageTask,
    Rate,
    Recurrence,
    Strategy,
    Usage,
    best_packages,
)

from .test_schedule_recurrence import iso, on_pattern, random_rule

FIRST_SATURDAY = Recurrence.monthly(weekday="Sat", nth=1)
WINCH = Package(
    "Winch",
    every=Recurrence.weekly("Saturday"),
    tasks=[PackageTask("Look"), PackageTask("Load test", on=FIRST_SATURDAY)],
)


def saved(thing):
    return json.loads(json.dumps(thing.to_dict()))


def load_tests(plan):
    """The dates it is done."""
    return iso(s.date for s in plan.stops if ("Winch", "Load test") in s.tasks)


# --------------------------------------------------- on the visits it falls on


def test_a_load_test_on_the_first_saturday():
    plan = Strategy([WINCH])
    visits = plan.visits("2027-01-01", "2027-03-31")
    assert len(visits.stops) == 13
    assert load_tests(visits) == ["2027-01-02", "2027-02-06", "2027-03-06"]
    # Put off, the visit keeps it.
    moved = plan.visits(
        "2027-01-01",
        "2027-03-31",
        deferred={"Winch": {"2027-02-06": "2027-02-08"}},
    )
    assert load_tests(moved) == ["2027-01-02", "2027-02-08", "2027-03-06"]
    # Covered, it is left off with the rest.
    big = Package("Big", every=Recurrence.on(["2027-02-06"]), covers="Winch")
    covered = Strategy([WINCH, big]).visits("2027-01-01", "2027-03-31")
    assert load_tests(covered) == ["2027-01-02", "2027-03-06"]
    (visit,) = [v for v in covered.visits["Winch"] if v.status == "covered"]
    assert visit.left_off == ("Look", "Load test")


def test_random_rules_read_off_the_calendar():
    rng = np.random.default_rng(197)
    origin = Recurrence.on(["2026-01-01"]).given[0]
    done = 0
    for _ in range(120):
        every = Recurrence.every(int(rng.integers(1, 6)), "days", origin)
        task = random_rule(rng, origin)
        package = Package("P", every=every, tasks=[PackageTask("t", on=task)])
        start = origin + int(rng.integers(100, 900)) * timedelta(days=1)
        end = start + timedelta(days=300)
        visits = Strategy([package]).visits(start, end).visits["P"]
        for v in visits:
            assert bool(v.tasks) == on_pattern(task, v.due)
        done += sum(bool(v.tasks) for v in visits)
    assert done > 200


def test_on_in_words_and_saved():
    look, test = WINCH.tasks
    assert test.describe() == (
        "Load test: on the visits due on the first Saturday of every month"
    )
    assert saved(test)["version"] == 2 and "version" not in saved(look)
    assert Package.from_dict(saved(WINCH)) == WINCH
    assert test.on_visit(9, "2027-02-06") and not test.on_visit(
        1, "2027-02-13"
    )
    assert look.on_visit(9)
    with pytest.raises(ValueError, match="give due="):
        test.on_visit(1)
    with pytest.raises(ValueError, match="give one of them"):
        PackageTask("t", on=FIRST_SATURDAY, every_nth=2)
    with pytest.raises(TypeError, match="on must be a Recurrence"):
        PackageTask("t", on="Saturday")


# ------------------------------------------------- each on its own counter

ENGINE = Package(
    "Engine service", every=Usage(250, "hours"), last_done_reading=4_750
)


def crane(window=(7, 7)):
    return Strategy(
        [
            ENGINE,
            Package(
                "Winch check",
                every=Usage(1_000, "cycles"),
                last_done_reading=8_620,
                window=window,
                joins="Engine service",
            ),
        ]
    )


def counters(end="2027-07-01"):
    engine = DutyPlan(Rate(10, per="day"))
    winch = DutyPlan(Rate(40, per="day", meter="cycles"))
    return {
        "Engine service": engine.forecast(
            "2027-01-01", end, readings={"hours": 4_905}
        ),
        "Winch check": winch.forecast(
            "2027-01-01", end, readings={"cycles": 9_000}
        ),
    }


def test_an_engine_by_its_hours_and_a_winch_by_its_cycles():
    plan = crane().visits("2027-01-01", "2027-03-10", counters())
    dates = ["2027-01-10", "2027-02-04", "2027-03-01"]
    assert iso(s.date for s in plan.stops) == dates
    assert [v.status for v in plan.visits["Winch check"]] == ["joined"] * 3
    assert [v.moved for v in plan.visits["Winch check"]] == [-6, 0, 0]
    assert plan.visits["Winch check"][1].reading == 10_360
    assert plan.separate.stops == 6
    # On their own they are never due on one day.
    (pair,) = crane().alignment("2027-01-01", "2027-03-10", counters()).pairs
    assert pair.same_day == 0 and pair.within_window == 3


def test_a_window_on_its_own_counter():
    # The engine's noon on 10 January is 9,380 cycles: 240 before 9,620.
    for cycles, status in ((239, "held"), (241, "joined")):
        plan = crane(Usage(cycles, "cycles")).visits(
            "2027-01-01", "2027-02-01", counters()
        )
        first = plan.visits["Winch check"][0]
        assert first.status == status
    assert plan.visits["Winch check"][1:] == ()
    assert plan.next_due["Winch check"].isoformat() == "2027-02-04"


def test_a_forecast_each():
    usage = counters("2027-02-01")
    plan = crane().visits("2027-01-01", "2027-03-10", usage)
    ends = [n for n in plan.notes if "The usage forecast ends" in n]
    assert [n.split(":")[0] for n in ends] == [
        "'Engine service'",
        "'Winch check'",
    ]
    monthly = Package("Monthly", every=Recurrence.monthly(day=1))
    both = Strategy([ENGINE, monthly])
    one = {"Engine service": counters()["Engine service"]}
    assert both.visits("2027-01-01", "2027-03-10", one).totals.stops == 5
    with pytest.raises(ValueError, match="Package 'Winch check' falls due by"):
        crane().visits("2027-01-01", "2027-03-10", one)
    with pytest.raises(ValueError, match="none of the packages"):
        both.visits("2027-01-01", "2027-03-10", counters())
    with pytest.raises(TypeError, match="usage must be one UsageForecast"):
        best_packages(
            [PackageTask("t", cost=1.0)],
            [ENGINE],
            "2027-01-01",
            "2027-02-01",
            one,
        )
