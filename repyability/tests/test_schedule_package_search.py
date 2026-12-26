"""Which tasks to do together, and how often: ``best_packages`` (UC-120 of
``repyability/schedule/README.md``).

Checked against the year worked by hand there, and against every strategy of
random assets, their days walked one at a time by the guide's words
(``accuracy/by_day.py``).
"""

import json
import math
import re
from datetime import timedelta

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.maintenance import (
    ImperfectRepair,
    Prices,
    Restoration,
    UnitPlan,
)
from repyability.schedule import (
    BestPackages,
    DutyPlan,
    Finds,
    Package,
    PackageTask,
    Rate,
    Recurrence,
    Services,
    Strategy,
    Task,
    TaskChoice,
    Usage,
    UsageForecast,
    best_packages,
    task_value,
)
from repyability.tests.accuracy.by_day import every_way, walked
from repyability.tests.accuracy.schedules import START, a_choice, offered

YEAR = "2027-01-01", "2027-12-31"


def held(name, n, unit, first="2027-01-04", **more):
    more.setdefault("visit_cost", 400.0)
    return Package(name, every=Recurrence.every(n, unit, first), **more)


SIX_WEEKLY = held("6-weekly", 6, "weeks")
TWO_MONTHLY = held("2-monthly", 2, "months")
QUARTERLY = held("Quarterly", 3, "months")
OFFERED = [SIX_WEEKLY, TWO_MONTHLY, QUARTERLY]

GREASE = TaskChoice(PackageTask("Grease", cost=60.0), "6-weekly")
BELT = TaskChoice(PackageTask("Belt", cost=90.0), ["6-weekly", "2-monthly"])
OIL = PackageTask("Oil", cost=250.0)
TASKS = [GREASE, BELT, OIL]


# There are 6 strategies: with tries=5 they are searched by the sets of
# packages held.
@pytest.mark.parametrize("tries", [2000, 5])
def test_uc120_a_year_by_hand(tries):
    """Greasing every 6 weeks, a belt check at least every 2 months and an oil
    change at least every quarter, $400 a visit: 9 visits of $550 with the
    greasing and the belt, and 4 of an oil change, one at the same stop."""
    best = best_packages(TASKS, OFFERED, *YEAR, tries=tries)
    assert best.packages == {
        "6-weekly": ("Grease", "Belt"),
        "Quarterly": ("Oil",),
    }
    assert best.cost == pytest.approx(9 * 550 + 4 * 250 + 3 * 400, rel=1e-12)
    assert best.visits.totals.stops == 12
    assert best.proven and best.bound == best.cost
    assert (best.least, best.downtime, best.downtime_limit) == (
        "cost",
        None,
        None,
    )
    assert best.failure_cost == best.failures == {}
    if tries == 2000:
        assert best.tried == 6
        assert "Every strategy allowed was priced (6)." in best.notes[0]
    else:
        assert best.tried <= 5
        assert "There are 6 ways to put the tasks in the pa" in best.notes[0]
    assert "No strategy allowed costs less." in best.notes[0]


@pytest.mark.parametrize("tries", [2000, 5])
def test_uc120_with_two_weeks_to_join_the_greasing(tries):
    """The oil is then changed at a greasing each time: no visit of its own."""
    joining = held("Quarterly", 3, "months", window=(14, 14), joins="6-weekly")
    best = best_packages(
        TASKS, [SIX_WEEKLY, TWO_MONTHLY, joining], *YEAR, tries=tries
    )
    assert best.packages["Quarterly"] == ("Oil",)
    assert [v.date.isoformat() for v in best.visits.visits["Quarterly"]] == [
        "2027-01-04",
        "2027-03-29",
        "2027-06-21",
        "2027-09-13",
        "2027-12-06",
    ]
    assert best.cost == pytest.approx(9 * 550 + 5 * 250, rel=1e-12)
    assert best.visits.totals.stops == 9
    assert best.proven


def test_the_strategy_is_priced_by_its_own_visits():
    """What it comes to is ``Strategy.visits``' of the packages it gives, with
    the links they were offered with."""
    joining = held("Quarterly", 3, "months", window=(14, 14), joins="6-weekly")
    best = best_packages(TASKS, [SIX_WEEKLY, TWO_MONTHLY, joining], *YEAR)
    assert best.strategy == Strategy(
        [
            held("6-weekly", 6, "weeks", tasks=[GREASE.task, BELT.task]),
            held(
                "Quarterly",
                3,
                "months",
                tasks=[OIL],
                window=(14, 14),
                joins="6-weekly",
            ),
        ]
    )
    visits = best.strategy.visits(*YEAR)
    assert best.visits.totals == visits.totals
    assert best.cost == visits.totals.cost
    # Alone, it joins nothing: what it was offered to join is not held.
    alone = best_packages([OIL], [SIX_WEEKLY, joining], *YEAR)
    assert alone.packages == {"Quarterly": ("Oil",)}
    assert alone.strategy.packages[0].joins == ()


def test_tasks_that_go_together_and_tasks_kept_apart():
    # In one package, the oil is changed 9 times.
    best = best_packages(TASKS, OFFERED, *YEAR, together=[("Grease", "Oil")])
    assert best.packages == {"6-weekly": ("Grease", "Belt", "Oil")}
    assert best.cost == pytest.approx(9 * (400 + 60 + 90 + 250), rel=1e-12)
    # All that share a task go in one, in however many groups.
    tied = [("Grease", "Belt"), ("Belt", "Oil")]
    assert best_packages(TASKS, OFFERED, *YEAR, together=tied).cost == (
        best.cost
    )
    # Every package has a visit on 4 January, so that a package each is not
    # enough to keep two tasks apart.
    apart = [("Grease", "Oil")]
    text = "keeps the tasks of apart= apart: .* together at 1 stop[.]"
    with pytest.raises(ValueError, match=text):
        best_packages(TASKS, OFFERED, *YEAR, apart=apart)
    # Two weeks later it never meets the greasing: 9 x 550 and 4 x 650.
    later = held("Quarterly", 3, "months", "2027-01-18")
    best = best_packages(TASKS, [*OFFERED[:2], later], *YEAR, apart=apart)
    assert best.cost == pytest.approx(9 * 550 + 4 * 650, rel=1e-12)
    assert best.visits.totals.stops == 13


def test_the_most_packages_to_hold():
    assert best_packages(TASKS, OFFERED, *YEAR, most=2).cost == 7_150.0
    one = best_packages(TASKS, OFFERED, *YEAR, most=1)
    assert (one.packages, one.cost) == (
        {"6-weekly": ("Grease", "Belt", "Oil")},
        7_200.0,
    )
    seldom = TaskChoice(PackageTask("Paint", cost=1.0), "Quarterly")
    for tries in (2000, 1):
        with pytest.raises(ValueError, match="No 1 of the packages"):
            best_packages(
                [*TASKS, seldom], OFFERED, *YEAR, most=1, tries=tries
            )


def test_the_least_hours_and_then_the_least_cost():
    """Two hours a visit whatever is done at it, so that a visit less is what
    counts; and of those with as few, the cheapest."""
    offered = [
        held(name, n, unit, downtime=2.0)
        for name, n, unit in (
            ("6-weekly", 6, "weeks"),
            ("2-monthly", 2, "months"),
            ("Quarterly", 3, "months"),
        )
    ]
    tasks = [
        TaskChoice(PackageTask("Grease", cost=60.0, downtime=0.5), "6-weekly"),
        TaskChoice(
            PackageTask("Belt", cost=90.0, downtime=0.5),
            ["6-weekly", "2-monthly"],
        ),
        PackageTask("Oil", cost=250.0, downtime=0.5),
    ]
    best = best_packages(tasks, offered, *YEAR, least="downtime")
    assert best.packages == {"6-weekly": ("Grease", "Belt", "Oil")}
    assert (best.downtime, best.cost, best.bound) == (22.5, 7_200.0, 22.5)
    # The cheapest takes 9 x 2.5 + 3 x 2.5 = 30 hours: allowed 29, no more
    # than the one above is.
    cheapest = best_packages(tasks, offered, *YEAR)
    assert (cheapest.cost, cheapest.downtime) == (7_150.0, 30.0)
    within = best_packages(tasks, offered, *YEAR, downtime_limit=29.0)
    assert (within.cost, within.downtime) == (7_200.0, 22.5)
    assert within.downtime_limit == 29.0
    # At its hours exactly, it is allowed.
    same = best_packages(tasks, offered, *YEAR, downtime_limit=30.0)
    assert same.cost == 7_150.0
    for tries, none in ((2000, "No strategy keeps"), (5, "No strategy found")):
        with pytest.raises(ValueError, match=none):
            best_packages(
                tasks, offered, *YEAR, downtime_limit=22.0, tries=tries
            )


# -- tasks with a life -------------------------------------------------------

#: 360 days from new, over which a gearbox repaired in place fails (gap /
#: 360)^2 times between services that make it new.
DAYS = "2027-01-01", "2027-12-26"
GEARBOX = UnitPlan(
    surv.Weibull.from_params([360.0, 2.0]),
    "instant",
    imperfect_repair=ImperfectRepair(q=1.0),
    prices=Prices(repair=3_600.0),
)


def service(**more):
    return TaskChoice(
        PackageTask("Oil", cost=100.0, downtime=more.pop("hours", None)),
        does=Services(GEARBOX, Restoration(0.0)),
        unit="days",
        **more,
    )


def by_days(*gaps, **more):
    """Packages of so many days, the first visit that long into 2027."""
    more.setdefault("visit_cost", 300.0)
    return [
        held(f"{n}-day", n, "days", START + timedelta(n), **more) for n in gaps
    ]


@pytest.mark.parametrize("tries", [2000, 4])
def test_uc120_a_service_done_more_often_where_others_are_done(tries):
    """Alone, n visits at $400 leave $3,600 / (n + 1) of failures: 2 are best.
    With a round every 60 days there already, a visit costs $100: 5 are."""
    offered = by_days(30, 60, 90, 120, 180)
    alone = best_packages(service(), offered, *DAYS, tries=tries)
    assert alone.packages == {"120-day": ("Oil",)}
    assert alone.cost == pytest.approx(2 * 400 + 3_600 / 3, rel=1e-9)
    assert alone.failure_cost == {"Oil": pytest.approx(1_200.0, rel=1e-9)}
    assert alone.failures == {"Oil": pytest.approx(1 / 3, rel=1e-9)}
    assert alone.visits.totals.cost == 800.0
    assert alone.proven
    grease = TaskChoice(PackageTask("Grease", cost=50.0), "60-day")
    both = best_packages([grease, service()], offered, *DAYS, tries=tries)
    assert both.packages == {"60-day": ("Grease", "Oil")}
    assert both.cost == pytest.approx(5 * 450 + 3_600 / 6, rel=1e-9)
    assert both.proven
    assert any("task_value's on the dates" in note for note in both.notes)


def test_the_hours_of_the_failures_a_task_leaves():
    """10 hours at each failure and 2 a visit: n visits take 2n + 10 / (n + 1)
    hours, the least at 1."""
    offered = by_days(60, 90, 120, 180, downtime=2.0)
    best = best_packages(
        service(hours=0.0, failure_downtime=10.0),
        offered,
        *DAYS,
        least="downtime",
    )
    assert best.packages == {"180-day": ("Oil",)}
    assert best.downtime == pytest.approx(2.0 + 10.0 / 2, rel=1e-9)
    # (0 is an answer; not given, they are left out and that is said.)
    note = "failures of 'Oil' are not given (failure_downtime=)"
    given = best_packages(
        service(hours=0.0, failure_downtime=0.0), offered, *DAYS
    )
    unknown = best_packages(service(hours=0.0), offered, *DAYS)
    assert given.downtime == unknown.downtime == 4.0
    assert not any(note in text for text in given.notes)
    assert any(note in text for text in unknown.notes)
    with pytest.raises(ValueError, match="'Oil' leaves failures"):
        best_packages(service(hours=0.0), offered, *DAYS, least="downtime")


@pytest.mark.parametrize("tries", [2000, 1])
def test_a_covered_visit_s_task_is_as_good_as_done(tries):
    """An overhaul on day 180 does the work of that day's round: the gearbox
    is new every 60 days, though the oil is changed four times."""
    overhaul = Package(
        "Overhaul",
        every=Recurrence.on([START + timedelta(180)]),
        tasks=[PackageTask("Overhaul", cost=5_000.0)],
        visit_cost=0.0,
        covers="60-day",
    )
    best = best_packages(
        service(), by_days(60), *DAYS, fixed=overhaul, tries=tries
    )
    assert best.packages == {"Overhaul": ("Overhaul",), "60-day": ("Oil",)}
    assert best.failures == {"Oil": pytest.approx(1 / 6, rel=1e-9)}
    assert best.cost == pytest.approx(5_000 + 4 * 400 + 600, rel=1e-9)
    # So is a task that another at the stop covers: every 90 days is then
    # cheaper, 3 visits and 2 oil changes, the gearbox new 4 times.
    does_it = PackageTask("Overhaul", cost=5_000.0, covers="Oil")
    beside = Package(
        "Overhaul", every=overhaul.every, tasks=[does_it], visit_cost=0.0
    )
    best = best_packages(
        service(), by_days(60, 90), *DAYS, fixed=[beside], tries=tries
    )
    assert best.failures == {"Oil": pytest.approx(1 / 4, rel=1e-9)}
    assert best.cost == pytest.approx(5_000 + 3 * 300 + 200 + 900, rel=1e-9)
    # What one adds then depends on where the others are.
    assert (best.proven, best.bound is None) == (tries > 1, tries == 1)
    if tries == 1:
        assert "is not worked out where a task covers" in best.notes[0]


def test_a_task_never_done_leaves_what_never_doing_it_does():
    """A package with no visit in the period costs nothing, but the failures
    of a year unserviced."""
    best = best_packages(service(), by_days(400), *DAYS)
    assert best.visits.totals.stops == 0
    assert best.cost == pytest.approx(3_600.0, rel=1e-9)
    # At an age, what it leaves is from there: (1 + a)^2 - a^2.
    aged = best_packages(service(age=180.0), by_days(400), *DAYS)
    assert aged.cost == pytest.approx(3_600.0 * (1.5**2 - 0.5**2), rel=1e-9)


def test_the_meter_of_a_life_that_runs_half_the_time():
    """The period's readings are the part's age: 12 hours a day, a service
    every 60 days, against ``task_value`` on those dates."""
    usage = DutyPlan(Rate(12, per="day")).forecast("2027-01-01", "2028-02-01")
    hours = UnitPlan(
        surv.Weibull.from_params([4_000.0, 2.0]),
        "instant",
        imperfect_repair=ImperfectRepair(q=1.0),
        prices=Prices(repair=3_600.0),
    )
    does = Services(hours, Restoration(0.0))
    choice = TaskChoice(PackageTask("Oil", cost=100.0), does=does)
    best = best_packages(choice, by_days(60), *DAYS, usage)
    assert best.failures["Oil"] == pytest.approx(
        6 * (60 * 12 / 4_000) ** 2, rel=1e-9
    )
    # And a package due by its hours, of the same dates.
    by_hours = Package(
        "720 h", every=Usage(720.0, "hours", first=720.0), visit_cost=300.0
    )
    same = best_packages(choice, by_hours, *DAYS, usage)
    assert same.failures["Oil"] == pytest.approx(
        best.failures["Oil"], rel=1e-6
    )


def test_a_test_of_a_device_that_fails_unseen():
    """Against ``task_value``'s total on the dates chosen, and the visits."""
    does = Finds(
        NonRepairable(surv.Weibull.from_params([900.0, 1.4])),
        demand_rate=1 / 200,
        consequence_cost=8_000.0,
        repair_cost=250.0,
        coverage=0.9,
    )
    trip = TaskChoice(
        PackageTask("Test the trip", cost=75.0), does=does, unit="days"
    )
    best = best_packages(trip, by_days(30, 60, 90, 120), *DAYS)
    ((name, _),) = best.packages.items()
    (package,) = by_days(int(name.partition("-")[0]))
    value = task_value(
        Task("Test the trip", every=package.every, cost=75.0),
        does,
        UsageForecast.calendar(START, START + timedelta(360)),
        unit="days",
    )
    assert best.cost == pytest.approx(
        value.total["cost_with"] + 300.0 * best.visits.totals.stops, rel=1e-6
    )


# -- every strategy of random assets, walked ---------------------------------


def an_asset(seed):
    """Two or three packages and as many tasks, most with a life, and what is
    allowed of them: the arguments of ``best_packages``, and each strategy
    allowed walked a day at a time."""
    rng = np.random.default_rng(seed)
    rounds, jobs, may, lives = a_choice(rng)
    days = int(rng.integers(200, 500))
    least = str(rng.choice(["cost", "downtime"]))
    how, put_together = [("longest", max), ("sum", sum)][rng.integers(2)]
    names = [job.name for job in jobs]
    asked = {"least": least, "downtime": how}
    if rng.random() < 0.3:
        asked["most"] = int(rng.integers(1, len(rounds) + 1))
    if rng.random() < 0.3:
        asked["apart"] = [names[:2]]
    elif rng.random() < 0.3:
        asked["together"] = [names[:2]]
    ways = {
        tuple(places.values()): walked(
            rounds, jobs, places, days, put_together
        )
        for places in every_way(jobs, may)
    }
    if rng.random() < 0.4:
        hours = [way.hours for way in ways.values()]
        asked["downtime_limit"] = float(np.quantile(hours, rng.uniform()))
    allowed = {
        places: way
        for places, way in ways.items()
        if len(set(places)) <= asked.get("most", len(rounds))
        and not any(way.meet(pair) for pair in asked.get("apart", ()))
        and ("together" not in asked or places[0] == places[1])
        and way.hours <= asked.get("downtime_limit", math.inf) * (1 + 1e-9)
    }
    period = START, START + timedelta(days - 1)
    arguments = *offered(rounds, jobs, may, lives), *period
    return names, arguments, asked, ways, allowed


@pytest.mark.parametrize("seed", range(16))
def test_random_assets_against_every_strategy_walked(seed):
    """In full, the best there is; by the sets of packages, no better than
    that and no worse than its bound says, and the same where it says so."""
    names, arguments, asked, ways, allowed = an_asset(seed)

    def value(way):
        return way.cost if asked["least"] == "cost" else way.hours

    for tries in (2000, max(len(ways) - 1, 1)):
        if not allowed:
            # (Of all there are, or as no package may have two that go
            # together.)
            why = "^No |go together, and none of the packages may have them"
            with pytest.raises(ValueError, match=why):
                best_packages(*arguments, **asked, tries=tries)
            continue
        right = min(map(value, allowed.values()))
        best = best_packages(*arguments, **asked, tries=tries)
        within = {
            task: p for p, them in best.packages.items() for task in them
        }
        way = allowed[tuple(within[name] for name in names)]
        assert best.cost == pytest.approx(way.cost, rel=1e-6)
        assert best.downtime == pytest.approx(way.hours, rel=1e-6)
        assert best.visits.totals.stops == len(way.stops)
        assert best.bound <= right * (1 + 1e-6)
        assert right <= value(way) * (1 + 1e-6)
        if tries == 2000 or best.proven:
            assert best.proven
            assert value(way) == pytest.approx(right, rel=1e-6)


# -- what is refused ---------------------------------------------------------


@pytest.mark.parametrize(
    "tasks, packages, more, error, text",
    [
        ([], OFFERED, {}, ValueError, "tasks is empty"),
        (["Oil"], OFFERED, {}, TypeError, "PackageTask or TaskChoice"),
        (TASKS, ["Quarterly"], {}, TypeError, "packages must be a list"),
        (TASKS, OFFERED, {"least": "time"}, ValueError, "least must be"),
        (TASKS, OFFERED, {"downtime": "most"}, ValueError, "downtime must"),
        (TASKS, OFFERED, {"tries": 0}, ValueError, "tries"),
        (TASKS, OFFERED, {"most": 0}, ValueError, "most"),
        (
            [*TASKS, OIL],
            OFFERED,
            {},
            ValueError,
            "Each task needs its own name; 'Oil' is used",
        ),
        (
            TASKS,
            [*OFFERED, QUARTERLY],
            {},
            ValueError,
            "Each package needs its own name; 'Quarterly' is used",
        ),
        (
            TASKS,
            [held("Quarterly", 3, "months", tasks=[OIL])],
            {},
            ValueError,
            "'Quarterly' is offered with tasks in it",
        ),
        (
            TASKS,
            [*OFFERED, held("Yearly", 1, "years", covers="Quarterly")],
            {},
            ValueError,
            "'Yearly' covers 'Quarterly': the tasks of a covered visit",
        ),
        (
            TASKS,
            [*OFFERED, held("Yearly", 1, "years", joins="Shutdown")],
            {},
            ValueError,
            "'Yearly' joins 'Shutdown', not one of the packages",
        ),
        (
            TASKS,
            [*OFFERED, held("Yearly", 1, "years", needs="Quarterly")],
            {},
            ValueError,
            "what others need goes in fixed=",
        ),
        (
            [TaskChoice(OIL, needs="Quarterly")],
            OFFERED,
            {},
            ValueError,
            "Task 'Oil' needs 'Quarterly', which may not be held",
        ),
        (
            [TaskChoice(OIL, "Yearly")],
            OFFERED,
            {},
            ValueError,
            "Task 'Oil' may go in 'Yearly', which is not one of the",
        ),
        (
            [
                PackageTask("Oil", cost=1.0, covers=[("6-weekly", "Grease")]),
                GREASE,
            ],
            OFFERED,
            {},
            ValueError,
            "name the task alone",
        ),
        (
            [PackageTask("Oil")],
            OFFERED,
            {},
            ValueError,
            "Task 'Oil' has no cost, which the search adds up",
        ),
        (
            [OIL],
            [held("Quarterly", 3, "months", visit_cost=None)],
            {},
            ValueError,
            "Package 'Quarterly' has no visit_cost, which the search adds",
        ),
        (
            [OIL],
            OFFERED,
            {"least": "downtime"},
            ValueError,
            "Package '6-weekly' has no downtime, which the search adds up",
        ),
        (
            [OIL],
            OFFERED,
            {"downtime_limit": 4.0},
            ValueError,
            "Package '6-weekly' has no downtime, which the search adds up",
        ),
        (
            TASKS,
            OFFERED,
            {"together": [("Grease", "Filter")]},
            ValueError,
            "together names 'Filter', which is not one of the tasks",
        ),
        (
            TASKS,
            OFFERED,
            {"apart": [("Grease", "Filter")]},
            ValueError,
            "apart names 'Filter', which is not one of the tasks",
        ),
        (
            TASKS,
            OFFERED,
            {"apart": ["Grease", "Oil"]},
            ValueError,
            "apart must be a list of groups of two tasks or more",
        ),
        (
            TASKS,
            OFFERED,
            {"together": [("Grease", "Oil")], "apart": [("Oil", "Grease")]},
            ValueError,
            "together and apart both name tasks 'Grease' and 'Oil'",
        ),
        (
            [GREASE, TaskChoice(OIL, "Quarterly")],
            OFFERED,
            {"together": [("Grease", "Oil")]},
            ValueError,
            "'Grease', 'Oil' go together, and none of the packages may",
        ),
    ],
)
def test_refusals(tasks, packages, more, error, text):
    with pytest.raises(error, match=re.escape(text)):
        best_packages(tasks, packages, *YEAR, **more)


@pytest.mark.parametrize(
    "more, error, text",
    [
        ({"packages": []}, ValueError, "'Oil' may go in no package"),
        (
            {"failure_downtime": 2.0},
            ValueError,
            "failure_downtime and no does",
        ),
        ({"does": "new oil"}, TypeError, "does must say what the task does"),
        (
            {"does": Services(GEARBOX)},
            ValueError,
            "'Oil' has no stated effect on its unit's failures",
        ),
        ({"window": (-1, 0)}, ValueError, "window"),
    ],
)
def test_a_choice_that_says_nothing_or_too_little(more, error, text):
    with pytest.raises(error, match=re.escape(text)):
        TaskChoice(OIL, **more)


def test_a_service_whose_failures_are_simulated_is_refused():
    worn = UnitPlan(
        surv.Weibull.from_params([360.0, 2.0]),
        "instant",
        imperfect_repair=ImperfectRepair(q=0.5),
        prices=Prices(repair=3_600.0),
    )
    with pytest.raises(NotImplementedError, match="failures are simulated"):
        TaskChoice(OIL, does=Services(worn, Restoration(0.0)), unit="days")


def test_too_many_packages_for_a_problem_too_big_to_search_in_full():
    many = by_days(*range(30, 41))
    text = "11 packages are offered, .* at most 1024: offer fewer"
    with pytest.raises(ValueError, match=text):
        best_packages([OIL], many, *YEAR, tries=1)
    assert best_packages([OIL], many, *YEAR, tries=1, most=2).proven


# -- where a task may go, and packages held whatever is chosen ---------------

SHUTDOWN = Package(
    "Shutdown",
    every=Recurrence.on(["2027-04-05", "2027-10-04", "2028-04-03"]),
    tasks=[PackageTask("Isolate", cost=100.0)],
    visit_cost=0.0,
)


def test_a_task_done_only_at_the_shutdowns():
    """The seal goes in the shutdown (2 x $700), or in a package held only at
    shutdowns; and the oil, which may go anywhere offered, is not put in the
    shutdown."""
    seal = TaskChoice(PackageTask("Seal", cost=600.0), needs="Shutdown")
    best = best_packages([seal, OIL], [QUARTERLY], *YEAR, fixed=[SHUTDOWN])
    assert best.packages == {
        "Shutdown": ("Isolate", "Seal"),
        "Quarterly": ("Oil",),
    }
    assert best.cost == pytest.approx(2 * 700 + 4 * 650, rel=1e-12)
    yearly = held("Yearly", 1, "years", "2027-04-05", needs="Shutdown")
    oil = TaskChoice(OIL, "Quarterly")
    best = best_packages(
        [seal, oil], [QUARTERLY, yearly], *YEAR, fixed=[SHUTDOWN]
    )
    assert best.packages["Yearly"] == ("Seal",)
    assert best.cost == pytest.approx(
        2 * 100 + (400 + 600) + 4 * 650, rel=1e-12
    )
    # A task whose packages name the shutdown may go there too.
    there = TaskChoice(OIL, ["Shutdown", "Quarterly"])
    best = best_packages([there], [QUARTERLY], *YEAR, fixed=[SHUTDOWN])
    assert best.packages == {"Shutdown": ("Isolate", "Oil")}
    assert best.cost == pytest.approx(2 * 350, rel=1e-12)


def test_a_task_that_may_not_move_as_far_as_a_package_does():
    moving = held("Quarterly", 3, "months", window=(14, 14))
    exact = TaskChoice(OIL, window=(0, 7))
    best = best_packages([exact], [SIX_WEEKLY, moving], *YEAR)
    assert best.packages == {"6-weekly": ("Oil",)}
    with pytest.raises(ValueError, match="'Oil' may go in none of the pack"):
        best_packages([exact], [moving], *YEAR)
    assert best_packages([OIL], [moving], *YEAR).packages == {
        "Quarterly": ("Oil",)
    }


# -- the search of a bigger problem, and its result --------------------------


def test_a_bigger_problem_says_how_far_from_the_best_it_may_be():
    """Hours side by side are the longest task's, which the bound takes as
    one task's alone: what is found takes more, and by how much at most is
    said."""
    offered = [
        held(name, n, "weeks", downtime=1.0)
        for name, n in (("4-weekly", 4), ("6-weekly", 6))
    ]
    tasks = [
        TaskChoice(PackageTask("Grease", cost=1.0, downtime=4.0), "6-weekly"),
        TaskChoice(PackageTask("Belt", cost=1.0, downtime=3.0), "4-weekly"),
    ]
    full = best_packages(tasks, offered, *YEAR, least="downtime")
    # One way alone is searched in full; a third task makes it two.
    assert full.proven and full.tried == 1
    third = PackageTask("Oil", cost=1.0, downtime=2.0)
    full = best_packages([*tasks, third], offered, *YEAR, least="downtime")
    found = best_packages(
        [*tasks, third], offered, *YEAR, least="downtime", tries=1
    )
    assert full.proven and not found.proven
    assert found.bound < full.downtime <= found.downtime
    most = found.downtime / found.bound - 1.0
    assert f"this one is at most {most:.2%} above the best" in found.notes[0]
    assert "none allowed takes fewer hours than" in found.notes[0]


def test_the_bound_takes_a_task_where_it_takes_the_fewest_hours():
    """The gearbox may go with the greasing (13 of 8 hours) or on 9 days of
    its own: 9 x 8 + 13 x 0.5, which is no less than its own 9 x 8."""
    offered = [
        held("4-weekly", 4, "weeks", "2027-01-05", downtime=0.0),
        held("6-weekly", 6, "weeks", downtime=0.0),
    ]
    tasks = [
        TaskChoice(PackageTask("Grease", cost=0.0, downtime=0.5), "4-weekly"),
        PackageTask("Gearbox", cost=0.0, downtime=8.0),
    ]
    full = best_packages(tasks, offered, *YEAR, least="downtime")
    assert (full.downtime, full.bound, full.proven) == (78.5, 78.5, True)
    found = best_packages(tasks, offered, *YEAR, least="downtime", tries=1)
    assert (found.downtime, found.bound, found.proven) == (78.5, 72.0, False)


def test_a_bigger_problem_moves_a_task_that_was_put_in_too_soon():
    """The seal goes in first, where there are the fewest visits (9 of 8
    hours). The gearbox then takes 8 hours at each of the other 13, and the
    seal with it none: 13 x 8 + 9 x 1, not 13 x 8 + 9 x 8."""
    offered = [
        held("4-weekly", 4, "weeks", "2027-01-05", downtime=0.0),
        held("6-weekly", 6, "weeks", downtime=0.0),
        held("Weekly", 1, "weeks", "2027-01-06", downtime=0.0),
    ]
    tasks = [
        PackageTask("Seal", cost=0.0, downtime=8.0),
        TaskChoice(PackageTask("Gearbox", cost=0.0, downtime=8.0), "4-weekly"),
        TaskChoice(PackageTask("Grease", cost=0.0, downtime=1.0), "6-weekly"),
    ]
    for tries in (2000, 2):
        best = best_packages(
            tasks, offered, *YEAR, least="downtime", tries=tries
        )
        assert best.packages["4-weekly"] == ("Seal", "Gearbox")
        assert best.downtime == 13 * 8 + 9 * 1
        assert best.tried <= tries


def test_a_bigger_problem_has_two_tasks_change_places():
    """Two tasks kept apart, in rounds that never meet: the dear one belongs
    in the round that goes out less often, and neither can move alone."""
    offered = [
        held("4-weekly", 4, "weeks", "2027-01-05"),
        held("6-weekly", 6, "weeks"),
    ]
    tasks = [
        PackageTask("Cheap", cost=10.0),
        PackageTask("Dear", cost=100.0),
        PackageTask("Either", cost=1.0),
    ]
    for tries in (2000, 7):
        best = best_packages(
            tasks, offered, *YEAR, apart=[("Cheap", "Dear")], tries=tries
        )
        assert best.packages == {
            "4-weekly": ("Cheap",),
            "6-weekly": ("Dear", "Either"),
        }
        assert best.cost == (13 + 9) * 400 + 13 * 10 + 9 * 101


@pytest.mark.parametrize("tries", [2000, 3])
def test_of_two_as_good_the_better_by_the_other(tries):
    """Two rounds of as many visits: at one price the one that takes less
    time, and of the same length the one that costs less."""
    offered = [
        held("Long", 6, "weeks", visit_cost=400.0, downtime=3.0),
        held("Short", 6, "weeks", visit_cost=400.0, downtime=2.0),
        held("Cheap", 6, "weeks", visit_cost=500.0, downtime=1.0),
        held("Cheaper", 6, "weeks", visit_cost=450.0, downtime=1.0),
    ]
    oil = PackageTask("Oil", cost=0.0, downtime=0.0)
    best = best_packages(oil, offered, *YEAR, tries=tries)
    assert (best.cost, best.downtime) == (9 * 400.0, 18.0)
    best = best_packages(oil, offered, *YEAR, least="downtime", tries=tries)
    assert (best.cost, best.downtime) == (9 * 450.0, 9.0)


def test_the_result_is_plain_data():
    best = best_packages(
        [service(hours=1.0, failure_downtime=5.0)],
        by_days(60, 120, downtime=1.0),
        *DAYS,
    )
    assert isinstance(best, BestPackages)
    data = json.loads(json.dumps(best.to_dict()))
    assert data["packages"] == {"120-day": ["Oil"]}
    assert data["cost"] == best.cost and data["proven"] is True
    assert data["failures"]["Oil"] == best.failures["Oil"]
    again = Strategy.from_dict(json.loads(json.dumps(best.strategy.to_dict())))
    assert again == best.strategy
    assert again.visits(*DAYS).totals == best.visits.totals
