"""Working days in a recurrence rule (UC-99 and UC-109 of
``repyability/schedule/README.md``): the nth working day of a month, dates
moved off weekends and holidays, and every so many working days. The
hand-worked dates, and random rules against their definition walked a day
at a time."""

import calendar
import json
from datetime import date, timedelta

import numpy as np
import pytest

from repyability.schedule import Recurrence, Season, Task
from repyability.schedule._recurrence import _read_rrule
from repyability.tests.test_schedule_recurrence import (
    WEEKDAYS,
    month_length,
    on_pattern,
    random_rule,
)

DAY = timedelta(days=1)
#: The Christmas shuts of UC-99.
SHUTS = [("2027-12-24", "2028-01-02"), ("2028-12-23", "2029-01-01")]
#: The holidays of UC-99, in 2027.
HOLIDAYS = [
    "2027-01-01",
    "2027-03-26",
    "2027-03-29",
    "2027-05-03",
    "2027-05-31",
]


def said(days):
    return [f"{d:%a} {d.day} {d:%b %Y}" for d in days]


# ---------------------------------------------------------------- hand-worked


def test_the_last_working_day_of_each_quarter_round_the_shuts():
    rule = Recurrence.monthly(
        workday=-1, every=3, anchor="2027-03-01", excluding=SHUTS
    )
    assert said(rule.dates("2027-01-01", "2028-12-31")) == [
        "Wed 31 Mar 2027",
        "Wed 30 Jun 2027",
        "Thu 30 Sep 2027",
        "Thu 23 Dec 2027",
        "Fri 31 Mar 2028",
        "Fri 30 Jun 2028",
        "Fri 29 Sep 2028",
        "Fri 22 Dec 2028",
    ]
    plain = Recurrence.monthly(workday=-1, every=3, anchor="2027-03-01")
    december = [d for d in plain.dates("2027-01-01", "2028-12-31")][3::4]
    assert said(december) == ["Fri 31 Dec 2027", "Fri 29 Dec 2028"]


def test_the_first_and_fifth_working_days_round_the_holidays():
    first = Recurrence.monthly(workday=1, excluding=HOLIDAYS)
    assert said(first.dates("2027-01-01", "2027-06-30")) == [
        "Mon 4 Jan 2027",
        "Mon 1 Feb 2027",
        "Mon 1 Mar 2027",
        "Thu 1 Apr 2027",
        "Tue 4 May 2027",
        "Tue 1 Jun 2027",
    ]
    fifth = Recurrence.monthly(workday=5, excluding=HOLIDAYS)
    assert said(fifth.dates("2027-01-01", "2027-06-30")) == [
        "Fri 8 Jan 2027",
        "Fri 5 Feb 2027",
        "Fri 5 Mar 2027",
        "Wed 7 Apr 2027",
        "Mon 10 May 2027",
        "Mon 7 Jun 2027",
    ]


def test_the_15th_or_the_next_working_day():
    rule = Recurrence.monthly(
        day=15, excluding=["Sat-Sun", *HOLIDAYS], moved="after"
    )
    dates = rule.dates("2027-01-01", "2027-12-31")
    moved = {5: 17, 8: 16}  # Saturday 15 May, Sunday 15 August
    assert [d.day for d in dates] == [moved.get(m, 15) for m in range(1, 13)]
    assert rule.notes("2027-01-01", "2027-12-31").text == (
        "15 May 2027 is excluded: moved to 17 May 2027.",
        "15 Aug 2027 is excluded: moved to 16 Aug 2027.",
    )


def test_a_sunday_to_thursday_week():
    rule = Recurrence.monthly(
        workday=-1, every=3, anchor="2027-03-01", excluding=["Fri", "Sat"]
    )
    assert said(rule.dates("2027-01-01", "2027-12-31")) == [
        "Wed 31 Mar 2027",
        "Wed 30 Jun 2027",
        "Thu 30 Sep 2027",
        "Thu 30 Dec 2027",
    ]


def test_the_last_working_day_of_the_financial_year():
    # 30 June 2029 is a Saturday, 30 June 2030 a Sunday.
    rule = Recurrence.yearly(month="June", workday=-1)
    assert said(rule.dates("2027-07-01", "2030-12-31")) == [
        "Fri 30 Jun 2028",
        "Fri 29 Jun 2029",
        "Fri 28 Jun 2030",
    ]


def test_every_ten_working_days_round_the_holidays():
    # Every other Monday, and a day later for each holiday since: a Tuesday
    # after 26 January, a Thursday after Good Friday and Easter Monday.
    holidays = ["2027-01-26", "2027-03-26", "2027-03-29"]
    rule = Recurrence.every(
        10, "working days", "2027-01-04", excluding=holidays
    )
    assert said(rule.dates("2027-01-01", "2027-04-30")) == [
        "Mon 4 Jan 2027",
        "Mon 18 Jan 2027",
        "Tue 2 Feb 2027",
        "Tue 16 Feb 2027",
        "Tue 2 Mar 2027",
        "Tue 16 Mar 2027",
        "Thu 1 Apr 2027",
        "Thu 15 Apr 2027",
        "Thu 29 Apr 2027",
    ]
    assert rule.number("2027-04-15") == 8
    # With no holidays, every other Monday.
    plain = Recurrence.every(10, "working days", "2027-01-04")
    fortnight = Recurrence.every(2, "weeks", "2027-01-04")
    span = "2027-01-01", "2029-12-31"
    assert plain.dates(*span) == fortnight.dates(*span)
    # Done two days late, the next is ten working days from then.
    brakes = Task("check the brakes", every=rule, last_done="2027-01-20")
    due = brakes.due("2027-01-21", "2027-02-28")
    assert said(due.dates) == ["Thu 4 Feb 2027", "Thu 18 Feb 2027"]


def test_a_report_due_five_working_days_after_the_inspection():
    # Inspected on Wednesday 22 December, two working days before the shut,
    # or on a Saturday, which is not one: counted from the Monday.
    for inspected, due in (
        ("2027-12-22", "Thu 6 Jan 2028"),
        ("2027-12-11", "Fri 17 Dec 2027"),
    ):
        report = Recurrence.every(
            5, "working days", inspected, excluding=SHUTS
        )
        assert said([report.after(inspected)]) == [due]


def test_working_days_to_the_last_date_there_is():
    # 31 December 9999 is a Friday.
    rule = Recurrence.every(3, "working days", "9999-12-20")
    assert said(rule.dates("9999-12-21", "9999-12-31")) == [
        "Thu 23 Dec 9999",
        "Tue 28 Dec 9999",
        "Fri 31 Dec 9999",
    ]
    late = Recurrence.every(3, "working days", "9999-12-21")
    assert late.on_or_after("9999-12-30") is None


# ---------------------------------------------------------- the definition


def random_exclusions(rng, origin):
    """Some days of the week, dates and ranges, as given and as a function
    of a day."""
    off = sorted(
        {int(d) for d in rng.integers(0, 7, size=int(rng.integers(0, 4)))}
    )
    given = [WEEKDAYS[d] for d in off]
    ranges = []
    for _ in range(int(rng.integers(0, 12))):
        first = origin + int(rng.integers(0, 2600)) * DAY
        last = first + int(rng.choice([0, 0, 0, 1, 3, 9, 45])) * DAY
        ranges.append((first, last))
        given.append(first if first == last else (first, last))

    def excluded(day):
        return day.weekday() in off or any(a <= day <= b for a, b in ranges)

    return given, excluded


def moved_off(day, excluded, how):
    if how == "nearest":
        away = 0
        while excluded(day - away * DAY) and excluded(day + away * DAY):
            away += 1
        near = day - away * DAY  # the day before, of two as near
        return day + away * DAY if excluded(near) else near
    while excluded(day):
        day += DAY if how == "after" else -DAY
    return day


def test_moves_off_weekends_and_holidays_walked_a_day_at_a_time():
    rng = np.random.default_rng(99)
    origin = date(2026, 1, 1)
    checked = 0
    for _ in range(400):
        plain = random_rule(rng, origin)
        given, excluded = random_exclusions(rng, origin)
        if not given:
            continue
        how = str(rng.choice(["skip", "before", "after", "nearest"]))
        data = {**plain.to_dict(), "excluding": given, "moved": how}
        try:
            rule = Recurrence.from_dict(data)
        except ValueError as error:
            assert how == "skip" and "falls only on" in str(error)
            continue
        start = origin + int(rng.integers(100, 1800)) * DAY
        end = start + int(rng.integers(0, 700)) * DAY
        # Every raw date near enough to be moved into the period.
        raw, day = [], start - 90 * DAY
        while day <= end + 90 * DAY:
            if on_pattern(plain, day):
                raw.append(day)
            day += DAY
        if how == "skip":
            kept = {d for d in raw if not excluded(d)}
        else:
            kept = {moved_off(d, excluded, how) for d in raw}
        want = tuple(sorted(d for d in kept if start <= d <= end))
        assert rule.dates(start, end) == want, rule
        if want:
            assert rule.on_or_after(start) == want[0]
        checked += len(want)
    assert checked > 5000


def test_working_days_of_the_month_counted_a_day_at_a_time():
    rng = np.random.default_rng(100)
    origin = date(2026, 1, 1)
    checked = 0
    for _ in range(350):
        given, excluded = random_exclusions(rng, origin)
        n = int(rng.choice([1, 2, 3, 5, 10, 21, -1, -2, -4, -20]))
        every = int(rng.integers(1, 5))
        anchor = origin + int(rng.integers(0, 900)) * DAY
        anchored = every > 1 or rng.random() < 0.5
        month = int(rng.integers(1, 13)) if rng.random() < 0.3 else None
        options = dict(
            workday=n,
            every=every,
            anchor=anchor if anchored else None,
            excluding=given,
        )
        try:
            if month is None:
                rule = Recurrence.monthly(**options)
            else:
                rule = Recurrence.yearly(month=month, **options)
        except ValueError as error:
            assert "No month the rule falls in has" in str(error)
            continue
        if not any(isinstance(item, str) for item in given):
            # No day of the week named: Monday to Friday are worked.
            named = excluded

            def excluded(day, named=named):
                return day.weekday() >= 5 or named(day)

        start = origin + int(rng.integers(0, 1800)) * DAY
        end = start + int(rng.integers(0, 900)) * DAY
        want, missing, day = [], [], start.replace(day=1)
        while day <= end:
            on_cycle = month is None or day.month == month
            if anchored:
                since = day.year - anchor.year
                if month is None:
                    since = 12 * since + day.month - anchor.month
                on_cycle = on_cycle and since >= 0 and since % every == 0
            # Each day of the month, counting the worked ones.
            worked = [
                date(day.year, day.month, k + 1)
                for k in range(month_length(day))
                if not excluded(date(day.year, day.month, k + 1))
            ]
            over = day + (month_length(day) - 1) * DAY
            if on_cycle and len(worked) < abs(n):
                # (A month over before the anchor is not missing.)
                if not anchored or over >= anchor:
                    missing.append(f"{day:%Y-%m}")
            elif on_cycle:
                found = worked[n - 1] if n > 0 else worked[n]
                if start <= found <= end and not (anchored and found < anchor):
                    want.append(found)
            day += month_length(day) * DAY
        assert rule.dates(start, end) == tuple(want), rule
        assert list(rule.notes(start, end).missing_months) == missing, rule
        checked += len(want)
    assert checked > 1500


def test_intervals_of_working_days_counted_a_day_at_a_time():
    rng = np.random.default_rng(109)
    origin = date(2026, 1, 1)
    checked = 0
    for _ in range(400):
        given, excluded = random_exclusions(rng, origin)
        n = int(rng.choice([1, 2, 3, 5, 8, 10, 21, 65]))
        anchor = origin + int(rng.integers(0, 1200)) * DAY
        months = Season(months=[3, 4, 5, 9, 10])
        season = months if rng.random() < 0.3 else None
        rule = Recurrence.every(
            n, "working days", anchor, excluding=given, season=season
        )
        if not any(isinstance(item, str) for item in given):
            named = excluded

            def excluded(day, named=named):
                return day.weekday() >= 5 or named(day)

        start = origin + int(rng.integers(0, 1800)) * DAY
        end = start + int(rng.integers(0, 900)) * DAY
        # The anchor, if it is worked, and each n-th working day after it,
        # in season or not.
        want, place, day = [], 0, anchor
        while day <= end:
            if not excluded(day):
                place += day > anchor
                counts = season is None or season.includes(day)
                if place % n == 0 and day >= start and counts:
                    if place or day == anchor:
                        want.append(day)
            day += DAY
        assert rule.dates(start, end) == tuple(want), rule
        checked += len(want)
    assert checked > 10_000


def test_first_and_last_working_days_are_the_1st_and_31st_moved():
    # The two ways of saying it, wherever every month has a working day.
    rng = np.random.default_rng(101)
    for _ in range(40):
        off = ["Sat-Sun", "Fri-Sat", "Sunday"][int(rng.integers(0, 3))]
        holidays = [
            date(2026, 1, 1) + int(d) * DAY
            for d in rng.integers(0, 2000, size=60)
        ]
        excluding = [off, *holidays]
        for workday, day, moved in ((1, 1, "after"), (-1, 31, "before")):
            a = Recurrence.monthly(workday=workday, excluding=excluding)
            b = Recurrence.monthly(day=day, excluding=excluding, moved=moved)
            assert a.dates("2026-02-01", "2031-01-31") == b.dates(
                "2026-02-01", "2031-01-31"
            )


def test_a_month_shut_throughout_has_no_working_day():
    shut = [("2027-02-01", "2027-02-28")]
    last = Recurrence.monthly(workday=-1, excluding=shut)
    assert said(last.dates("2027-01-01", "2027-03-31")) == [
        "Fri 29 Jan 2027",
        "Wed 31 Mar 2027",
    ]
    notes = last.notes("2027-01-01", "2027-03-31")
    assert notes.missing_months == ("2027-02",)
    assert notes.text == (
        "1 month has no last working day and is skipped: Feb 2027.",
    )
    # The 31st moved to the day before goes out of the month instead.
    moved = Recurrence.monthly(
        day=31, excluding=["Sat-Sun", *shut], moved="before"
    )
    assert said(moved.dates("2027-01-01", "2027-03-31")) == [
        "Fri 29 Jan 2027",
        "Wed 31 Mar 2027",
    ]
    assert said(b for _, b in moved.notes("2027-02-01", "2027-02-28").moved)[
        0
    ] == ("Fri 29 Jan 2027")


# ---------------------------------------------- words, saving and iCalendar


@pytest.mark.parametrize(
    "rule, words",
    [
        (
            Recurrence.monthly(workday=-1),
            "the last working day (Monday to Friday) of every month",
        ),
        (
            Recurrence.monthly(workday=12, excluding=["2027-01-01"]),
            "the 12th working day (Monday to Friday, less 1 Jan 2027) of "
            "every month",
        ),
        (
            Recurrence.monthly(
                workday=-6, every=3, anchor="2027-03-01", excluding=["Fri-Sat"]
            ),
            "the 6th from last working day (Sunday to Thursday) of every 3rd "
            "month, from 1 Mar 2027",
        ),
        (
            Recurrence.monthly(workday=1, excluding=["Wed", "Sun"]),
            "the first working day (Monday, Tuesday and Thursday to "
            "Saturday) of every month",
        ),
        (
            Recurrence.yearly(month=6, workday=-1, excluding=HOLIDAYS),
            "the last working day (Monday to Friday, less 5 excluded dates "
            "or ranges) of June, every year",
        ),
        (
            Recurrence.monthly(
                day=15, excluding=["Sat-Sun", "2027-01-01"], moved="after"
            ),
            "the 15th of every month, except Saturdays, Sundays and 1 Jan "
            "2027 (moved to the day after)",
        ),
        (
            Recurrence.every(10, "days", "2027-01-04", excluding=["Sun"]),
            "every 10 days from 4 Jan 2027, except Sundays (skipped)",
        ),
        (
            Recurrence.every(
                10, "working days", "2027-01-04", excluding=["2027-01-26"]
            ),
            "every 10 working days (Monday to Friday, less 26 Jan 2027) "
            "from 4 Jan 2027",
        ),
        (
            Recurrence.every(
                1, "working day", "2027-01-04", excluding=["Fri-Sat"]
            ),
            "every working day (Sunday to Thursday) from 4 Jan 2027",
        ),
    ],
)
def test_the_words_and_the_saved_form(rule, words):
    assert rule.describe() == words
    data = json.loads(json.dumps(rule.to_dict()))
    assert Recurrence.from_dict(data) == rule
    assert Recurrence.from_dict(data).to_dict() == data


def test_working_days_as_icalendar_text():
    rule = Recurrence.monthly(workday=-1, every=3, anchor="2027-03-01")
    text = rule.to_rrule()
    assert text == (
        "DTSTART:20270301T000000\n"
        "RRULE:FREQ=MONTHLY;INTERVAL=3;BYSETPOS=-1;BYDAY=MO,TU,WE,TH,FR"
    )
    for n in (1, 5, 20, -1, -3):
        for off in (None, ["Fri-Sat"], ["Sunday"]):
            season = Season(months=[1, 2, 3, 4, 5, 11, 12])
            rules = [
                Recurrence.monthly(workday=n, excluding=off, season=season),
                Recurrence.yearly(month=4, workday=n, excluding=off),
            ]
            for rule in rules:
                text = rule.to_rrule(start="2027-01-01")
                read = _read_rrule(text, "2027-01-01", "2032-12-31")
                assert read == rule.dates("2027-01-01", "2032-12-31"), text


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "make, words",
    [
        (lambda: Recurrence.monthly(workday=0), "workday must be which"),
        (lambda: Recurrence.monthly(workday=1.5), "workday must be which"),
        (lambda: Recurrence.monthly(workday=True), "workday must be which"),
        (lambda: Recurrence.monthly(workday=32), "workday must be which"),
        (
            lambda: Recurrence.monthly(workday=24),
            r"No month the rule falls in has 24 working days \(Monday to "
            r"Friday\), .* workday goes up to 23, or -23 from the month's end",
        ),
        (
            lambda: Recurrence.yearly(month="Feb", workday=-22),
            "workday goes up to 21",
        ),
        (lambda: Recurrence.monthly(workday=1, day=3), "one of them"),
        (
            lambda: Recurrence.yearly(month=6, workday=1, weekday="Mon"),
            "one of them",
        ),
        (
            lambda: Recurrence.monthly(workday=1, nth=2),
            r"nth goes with a weekday .*\(workday= says which\)",
        ),
        (
            lambda: Recurrence.monthly(workday=-1, moved="before"),
            "a working day is never excluded: leave moved out",
        ),
        (
            lambda: Recurrence.every(
                5, "working days", "2027-01-04", moved="after"
            ),
            "a working day is never excluded: leave moved out",
        ),
        (
            lambda: Recurrence.every(5, "workdays", "2027-01-04"),
            "unit must be one of 'days', 'weeks', 'months', 'years', "
            "'working days'; got 'workdays'",
        ),
        (
            lambda: Recurrence.every(
                5, "working days", "2027-01-04", short_months="skip"
            ),
            "short_months goes with a day of the month",
        ),
        (
            lambda: Recurrence.every(
                5, "working days", "2027-01-04"
            ).to_rrule(),
            "iCalendar cannot count an interval in working days: write the "
            "rule's dates",
        ),
        (
            lambda: Recurrence.monthly(day=1, excluding=["Mon-Sun"]),
            "every day of the week, which leaves no dates",
        ),
        (
            lambda: Recurrence.monthly(day=1, excluding=["Satday"]),
            "excluding must be a day of the week",
        ),
        (
            lambda: Recurrence.monthly(day=1, excluding=["2027-13-01"]),
            "excluding must be a date",
        ),
        (
            lambda: Recurrence.weekly("Sat", excluding=["Sat-Sun"]),
            r"The rule \(every Saturday\) falls only on Saturday, which "
            r"excluding= leaves out.*Give moved='before' or 'after'",
        ),
        (
            lambda: Recurrence.monthly(
                weekday="Sunday", nth=-1, excluding=["Sun"]
            ),
            "falls only on Sunday",
        ),
        (
            lambda: Recurrence.every(
                2, "weeks", "2027-01-02", excluding=["Sat"]
            ),
            "falls only on Saturday",
        ),
        (
            lambda: Recurrence.every(
                2, "weeks", "2027-01-04", excluding=["Sat"]
            ).reanchored("2027-01-02"),
            "falls only on Saturday",
        ),
        (
            lambda: Recurrence.monthly(
                workday=-1, excluding=["2027-01-01"]
            ).to_rrule(start="2027-01-01"),
            r"count working days round excluded dates: write the rule's "
            r"dates, Recurrence\.on\(rule\.dates\(start, end\)\)",
        ),
        (
            lambda: Recurrence.monthly(day=3, excluding=["Sun"]).to_rrule(
                start="2027-01-01"
            ),
            "leave out days of the week",
        ),
    ],
)
def test_refusals_say_what_to_do(make, words):
    with pytest.raises(ValueError, match=words):
        make()


def test_the_refused_text_can_be_written_as_its_dates():
    rule = Recurrence.monthly(workday=-1, excluding=SHUTS)
    dates = rule.dates("2027-01-01", "2028-12-31")
    text = Recurrence.on(dates).to_rrule()
    assert _read_rrule(text, "2027-01-01", "2028-12-31") == dates


# ------------------------------------------------------------------ a task


def test_a_task_on_the_last_working_day_and_one_moved_off_weekends():
    inspect = Task(
        "lifting gear",
        every=Recurrence.monthly(
            workday=-1, every=3, anchor="2027-03-01", excluding=SHUTS
        ),
        last_done="2027-06-30",
        cost=400.0,
    )
    due = inspect.due("2027-07-01", "2028-03-31")
    assert said(due.dates) == [
        "Thu 30 Sep 2027",
        "Thu 23 Dec 2027",
        "Fri 31 Mar 2028",
    ]
    assert due.cost == 1200.0
    # Every 30 days from Friday 1 January 2027, the weekends moved to the
    # Monday: Sunday 31 January to 1 February, Tuesday 2 March, 1 April,
    # Saturday 1 May to Monday the 3rd. Its interval is no plain one, so
    # its value for ever is summed by its dates.
    grease = Task(
        "grease",
        every=Recurrence.every(
            30, "days", "2027-01-01", excluding=["Sat-Sun"], moved="after"
        ),
        cost=100.0,
    )
    assert said(grease.due("2027-01-01", "2027-05-31").dates) == [
        "Fri 1 Jan 2027",
        "Mon 1 Feb 2027",
        "Tue 2 Mar 2027",
        "Thu 1 Apr 2027",
        "Mon 3 May 2027",
        "Mon 31 May 2027",
    ]
    assert grease.long_run_value("2027-01-01", 0.07).method == "summed"
    assert calendar.day_name[date(2027, 5, 31).weekday()] == "Monday"
