"""A site described by its rules: extra runs and shutdowns on the days a
``Recurrence`` falls on, inside a duty plan (UC-107 of
``repyability/schedule/README.md``)."""

import json
from datetime import date, datetime, timedelta

import pytest
import surpyval as surv

from repyability import NonRepairable
from repyability.schedule import (
    Continuous,
    DutyPlan,
    Rate,
    Recurrence,
    Roster,
    Runs,
    Shifts,
    Task,
    Usage,
    failures_by_period,
)

FIRST_SATURDAY = Recurrence.monthly(weekday="Saturday", nth=1)
JULY = Recurrence.yearly(month=7, weekday="Monday", nth=2)
HOLIDAYS = [
    Recurrence.yearly(month=1, day=1),
    Recurrence.yearly(month=12, day=25),
    Recurrence.yearly(month=12, day=26),
]
SITE = Shifts(
    [("Mon-Fri", "06:00", "22:00"), (FIRST_SATURDAY, "06:00", "14:00")]
)
SHUT = [*HOLIDAYS, (JULY, "06:00", 14 * 24)]
START, END = "2027-01-01", "2030-01-01"


# ------------------------------------------------ UC-107 by hand


def test_a_site_by_its_rules():
    pump = DutyPlan(SITE, outages=SHUT).forecast(
        START, END, readings={"hours": 0.0, "starts": 0.0}
    )
    # Weekdays of 16 h and 12 Saturdays of 8, less July's 10 weekdays and
    # the holidays that fall on days worked: 1 January 2027, in 2028 1
    # January (the first Saturday) and Christmas, in 2029 all three.
    years = [
        261 * 16 + 12 * 8 - 160 - 16,
        260 * 16 + 12 * 8 - 160 - 8 - 32,
        261 * 16 + 12 * 8 - 160 - 16 - 32,
    ]
    assert years == [4096, 4056, 4064]
    starts = [261 + 12 - 10 - 1, 260 + 12 - 10 - 3, 261 + 12 - 10 - 3]
    for k in range(3):
        at = pump.at(f"{2028 + k}-01-01")
        assert at["hours"] == sum(years[: k + 1])
        assert at["starts"] == sum(starts[: k + 1])
    service = Task("s", every=Usage(1000), last_done_reading=0)
    due = service.due(START, "2027-12-31", usage=pump)
    assert [str(moment) for moment in due.moments] == [
        "2027-03-29 22:00:00",
        "2027-06-22 22:00:00",
        "2027-09-29 22:00:00",
        "2027-12-23 22:00:00",
    ]


# -------------------------------------------- against the dates typed out


@pytest.mark.parametrize("zone", [None, "Australia/Sydney"])
def test_it_is_its_dates_typed_out(zone):
    def at(day, clock, hours):
        on = datetime.combine(day, datetime.strptime(clock, "%H:%M").time())
        return on, on + timedelta(hours=hours)

    days = [date(2027, 1, 1) + timedelta(days=k) for k in range(3 * 366)]
    runs = [at(day, "06:00", 16) for day in days if day.weekday() < 5]
    runs += [
        at(day, "06:00", 8)
        for day in days
        if day.weekday() == 5 and day.day <= 7
    ]
    shut = [
        at(day, "00:00", 24)
        for day in days
        if (day.month, day.day) in [(1, 1), (12, 25), (12, 26)]
    ]
    for july in (date(2027, 7, 12), date(2028, 7, 10), date(2029, 7, 9)):
        shut.append(at(july, "06:00", 336))
    typed = DutyPlan(Runs(sorted(runs)), outages=shut, time_zone=zone)
    rules = DutyPlan(SITE, outages=SHUT, time_zone=zone)
    a, b = (plan.forecast(START, END) for plan in (typed, rules))
    for day in days[: 3 * 365]:
        for hour in (0, 11):
            when = datetime.combine(day, datetime.min.time())
            when += timedelta(hours=hour)
            assert a.at(when) == b.at(when)


def test_a_length_is_by_the_clock():
    # Two weeks from 06:00 on the fourth Monday of March end at 06:00,
    # though London's clocks go forward on the 28th: 335 h of March and
    # April's 1,464 less the hour.
    march = Recurrence.yearly(month=3, weekday="Monday", nth=4)
    shut = DutyPlan(
        Continuous(),
        outages=[(march, "06:00", 14 * 24)],
        time_zone="Europe/London",
    )
    f = shut.forecast("2027-03-01", "2027-05-01")
    assert f.at("2027-05-01")["hours"] == 1463 - 335
    assert (
        f.at("2027-04-05 06:00")["hours"] == f.at("2027-03-22 06:00")["hours"]
    )
    assert f.at("2027-04-05 07:00")["hours"] == 21 * 24 + 6 + 1


def test_runs_that_last_for_days():
    # A weekend's run, and a campaign of two weeks: one start each.
    weekend = Shifts("Fri", "18:00", 60)
    assert weekend.hours_a_week == 60.0
    f = DutyPlan(weekend).forecast("2027-01-04", "2027-02-01")
    # Four Fridays, the last run's last 6 h past the end; and the last 6 h
    # of the one that started on 1 January.
    assert f.at("2027-02-01") == {"hours": 6 + 4 * 60 - 6, "starts": 4.0}
    assert str(f.when(hours=7).moment) == "2027-01-08 19:00:00"
    assert str(f.when(hours=7).next_stop_after) == "2027-01-11 06:00:00"
    f = DutyPlan(Shifts(JULY, "06:00", 336)).forecast(START, "2029-01-01")
    assert f.at("2029-01-01") == {"hours": 672.0, "starts": 2.0}
    assert str(f.when(hours=337).moment) == "2028-07-10 07:00:00"
    # Whole days go on into what starts as they end, as one run.
    more = Shifts([("Fri", "18:00", 48), ("Sun", "18:00", 12)])
    f = DutyPlan(more).forecast("2027-01-04", "2027-02-01")
    assert f.at("2027-02-01") == {"hours": 240.0, "starts": 4.0}
    assert str(f.when(hours=7).next_stop_after) == "2027-01-11 06:00:00"


def test_an_extra_run_that_starts_as_a_shift_ends():
    # The first Friday's evening shift goes on from the day's: a run of its
    # own, as two shifts that meet are.
    friday = Recurrence.monthly(weekday="Friday", nth=1)
    shifts = Shifts([("Fri", "06:00", "22:00"), (friday, "22:00", 8)])
    f = DutyPlan(shifts).forecast("2027-01-04", "2027-03-01")
    # Fridays from 8 January to 26 February: eight, one of them the first
    # of its month.
    assert f.at("2027-03-01") == {"hours": 8 * 16 + 8, "starts": 9.0}
    assert str(f.when(hours=65).next_stop_after) == "2027-02-05 22:00:00"
    assert str(f.when(hours=81).next_stop_after) == "2027-02-06 06:00:00"


@pytest.mark.parametrize("begin", ["2027-07-20", "2027-07-27"])
def test_a_forecast_that_begins_in_or_after_a_shut(begin):
    # The shut began on the 12th: the first week's forecast begins inside
    # it.
    f = DutyPlan(SITE, outages=SHUT).forecast(begin, "2027-08-01")
    worked = 5 if begin == "2027-07-20" else 4
    assert f.at("2027-08-01") == {"hours": 16.0 * worked, "starts": worked}


# --------------------------------------------------- outages that overlap


def test_outages_that_overlap_or_meet_are_one():
    monday = Recurrence.weekly("Monday")
    each = DutyPlan(
        SITE,
        outages=[
            ("2027-03-01 10:00", "2027-03-02 12:00"),
            monday,
            ("Mon", "20:00", "08:00"),
            ("2027-03-02 12:00", "2027-03-03"),
        ],
    )
    whole = DutyPlan(
        SITE,
        outages=[
            (f"2027-03-{day:02}", f"2027-03-{day + 1:02} 08:00")
            for day in (1, 8, 15, 22, 29)
        ]
        + [("2027-03-02", "2027-03-03")],
    )
    a, b = (p.forecast("2027-03-01", "2027-04-01") for p in (each, whole))
    for hour in range(31 * 24):
        when = datetime(2027, 3, 1) + timedelta(hours=hour)
        assert a.at(when) == b.at(when)
    # Four Mondays gone whole, Tuesdays from 08:00, the 2nd gone.
    # (The 1st and the 29th are Mondays too; the first Saturday is the 6th.)
    assert a.at("2027-04-01")["hours"] == (23 - 5) * 16 - 16 - 4 * 2 + 8


def test_a_shut_that_ends_as_one_part_hands_over_to_another():
    # Days to Wednesday the 27th, then nights, 22:00 to 10:00; shut on the
    # Wednesday. The nights' part takes over at midnight, inside its run
    # from Wednesday 22:00: with the site shut until then, that is a start,
    # as it is when the shut ends a minute later.
    parts = [
        Shifts("Mon-Fri", "06:00", "14:00", until="2027-01-28"),
        Shifts("Mon-Fri", "22:00", "10:00", from_="2027-01-28"),
    ]
    for end, starts in (("2027-01-28", 5), ("2027-01-28 00:01", 5)):
        plan = DutyPlan(*parts, outages=[("2027-01-27", end)])
        f = plan.forecast("2027-01-25", "2027-01-30")
        assert f.at("2027-01-30")["starts"] == starts
    # With no shut the Wednesday's day shift is the fifth, and the handover
    # itself is no start.
    f = DutyPlan(*parts).forecast("2027-01-25", "2027-01-30")
    assert f.at("2027-01-30")["starts"] == 5
    # And a shut that starts as the nights hand over, inside their run,
    # is where that run stops.
    parts = [
        Shifts("Mon-Fri", "22:00", "10:00", until="2027-01-28"),
        Shifts("Mon-Fri", "06:00", "14:00", from_="2027-01-28"),
    ]
    plan = DutyPlan(*parts, outages=[("2027-01-28", "2027-01-29")])
    f = plan.forecast("2027-01-25", "2027-01-30")
    assert str(f.when(hours=25).moment) == "2027-01-27 23:00:00"
    assert str(f.when(hours=25).next_stop_after) == "2027-01-28 00:00:00"


def test_a_budget_filled_with_outages_before_the_forecast():
    # 100 h a year, what the booked runs left of it spread over the rest:
    # January's runs lose the Mondays to the site's cleaning, though the
    # forecast starts in June.
    booked = Runs(
        [
            (f"2027-01-{day:02} 08:00", f"2027-01-{day:02} 18:00")
            for day in range(4, 9)
        ]
    )
    mondays = [date(2027, 1, 4) + timedelta(days=7 * k) for k in range(52)]
    typed = [(day, day + timedelta(days=1)) for day in mondays]
    hours = [
        DutyPlan(
            Rate(100, per="year"),
            specific=[booked],
            outages=outages,
            fill="top_up",
        )
        .forecast("2027-06-01", "2027-07-01")
        .at("2027-07-01")["hours"]
        for outages in (typed, [Recurrence.weekly("Monday")], None)
    ]
    assert hours[0] == hours[1]
    # 60 h left rather than 50, over the year's 8,760 h less the runs' span;
    # and June's four Mondays off.
    left = 8760 - 4 * 24 - 10
    assert hours[0] == pytest.approx(60 / left * 26 * 24)
    assert hours[2] == pytest.approx(50 / left * 30 * 24)


# --------------------------------------------------------- what is refused


def test_a_rule_on_a_day_already_worked():
    first = Recurrence.monthly(day=1)
    plan = DutyPlan(
        Shifts([("Mon-Fri", "06:00", "22:00"), (first, "06:00", "14:00")])
    )
    with pytest.raises(ValueError, match="starts on 1 Feb 2027 06:00") as no:
        plan.forecast("2027-01-04", "2027-03-01")
    assert "excluding=['Mon-Fri']" in str(no.value)
    # Only what the forecast covers is looked at.
    assert plan.forecast("2027-01-04", "2027-02-01").at("2027-02-01") == {
        "hours": 320.0,
        "starts": 20.0,
    }
    # As the message says: 1 May 2027 is a Saturday.
    first = Recurrence.monthly(day=1, excluding=["Mon-Fri"])
    plan = DutyPlan(
        Shifts([("Mon-Fri", "06:00", "22:00"), (first, "06:00", "14:00")])
    )
    f = plan.forecast("2027-05-01", "2027-05-08")
    assert f.at("2027-05-08") == {"hours": 88.0, "starts": 6.0}


@pytest.mark.parametrize(
    "make, error, words",
    [
        (lambda: Shifts(JULY, "06:00"), TypeError, "days, start and stop"),
        (lambda: Shifts(JULY, "06:00", 0), ValueError, "more than 0"),
        (lambda: Shifts(JULY, "06:00", 1e6), ValueError, "87,600"),
        (lambda: Shifts(JULY, "06:00", True), TypeError, "clock time"),
        (lambda: Shifts("Mon", "06:00", 200), ValueError, "overlap"),
        (lambda: Shifts("Mon", "06:00", 168), ValueError, "Continuous"),
        (lambda: SITE.hours_a_week, ValueError, "not the same every week"),
        (
            lambda: Roster((4, 4), START, "06:00", 12),
            TypeError,
            "stop must be a clock time",
        ),
        (
            lambda: DutyPlan(SITE, outages=JULY),
            TypeError,
            "outages must be a list",
        ),
        (
            lambda: DutyPlan(SITE, outages=[JULY, "2027-01-01"]),
            TypeError,
            "Each of outages must be",
        ),
        (
            lambda: DutyPlan(SITE, outages=[("2027-01-02", "2027-01-01")]),
            ValueError,
            "must end after it starts",
        ),
        (
            lambda: DutyPlan(
                Shifts(Recurrence.every(1, "days", START), "06:00", 24)
            ).forecast(START, "2027-02-01"),
            ValueError,
            "no stop",
        ),
    ],
)
def test_refusals(make, error, words):
    with pytest.raises(error, match=words):
        make()


# ------------------------------------------------------ in words, and saved


def test_in_words_and_saved():
    plan = DutyPlan(SITE, outages=[*SHUT, ("Sun", "06:00", "18:00")])
    assert plan.describe() == (
        "Mon-Fri 06:00-22:00 and the first Saturday of every month "
        "(06:00-14:00)"
    )
    assert Shifts(JULY, "06:00", 336).describe() == (
        "the second Monday of July, every year (06:00 for 14 days)"
    )
    assert Shifts("Fri", "18:00", 60).describe() == "Fri 18:00 for 60 h"
    saved = json.loads(json.dumps(plan.to_dict()))
    again = DutyPlan.from_dict(saved)
    assert again == plan
    assert again.to_dict() == plan.to_dict()
    a, b = (p.forecast(START, END) for p in (plan, again))
    assert a.at(END) == b.at(END)


def test_a_plan_with_no_rule_is_saved_as_it_was():
    plan = DutyPlan(
        Shifts("Mon, Tue", "06:00", "22:00"),
        outages=[("2027-03-01 08:00", "2027-03-03")],
    )
    saved = plan.to_dict()
    assert saved["background"][0]["windows"] == [
        [[0, 1], "06:00:00", "22:00:00"]
    ]
    assert saved["outages"] == [["2027-03-01T08:00:00", "2027-03-03T00:00:00"]]
    assert DutyPlan.from_dict(saved) == plan


# ------------------------------------------------ what comes after the end


def test_a_rule_goes_on_past_the_forecast():
    # Every day but Sunday, written four ways: the same value for ever.
    part = NonRepairable(
        surv.Weibull.from_params([9000.0, 2.5]), unplanned_cost=4800.0
    )
    sunday = Recurrence.weekly("Sunday")
    values = [
        failures_by_period(
            part,
            plan.forecast(START, "2028-01-01"),
            discount=0.07,
            for_ever=True,
        ).total["npv_for_ever"]
        for plan in (
            DutyPlan(Shifts("Mon-Sat", "00:00", "00:00")),
            DutyPlan(Shifts(Recurrence.weekly("Mon-Sat"), "00:00", "00:00")),
            DutyPlan(Continuous(), outages=[sunday]),
            DutyPlan(Continuous(), outages=[("Sun", "00:00", 24)]),
        )
    ]
    assert values[1:] == pytest.approx([values[0]] * 3, rel=1e-12)


@pytest.mark.parametrize(
    "outage, steady",
    [
        ("2027-12-31", True),  # over as the forecast ends
        ("2028-01-01", False),
        ("2028-05-05", False),
    ],
)
def test_dates_named_past_the_end_are_refused_for_ever(outage, steady):
    part = NonRepairable(
        surv.Weibull.from_params([9000.0, 2.5]), unplanned_cost=4800.0
    )
    after = date.fromisoformat(outage) + timedelta(days=1)
    less = Recurrence.weekly("Mon-Fri", excluding=[outage])
    week = Shifts("Mon-Fri", "06:00", "22:00")
    for plan in (
        DutyPlan(week, outages=[(outage, after.isoformat())]),
        DutyPlan(week, outages=[Recurrence.on([outage])]),
        DutyPlan(week, outages=[Recurrence.every(7, "days", after)]),
        DutyPlan(week, outages=[(less, "12:00", "13:00")]),
        DutyPlan(Shifts(less, "06:00", "22:00")),
    ):
        f = plan.forecast(START, "2028-01-01")

        def value():
            return failures_by_period(part, f, discount=0.07, for_ever=True)

        if steady:
            assert value().total["npv_for_ever"] > 0
        else:
            with pytest.raises(ValueError, match="change after it"):
                value()
