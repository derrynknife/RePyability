"""Whole runs lost (``DutyPlan(..., lost="runs")``): when the hours reach a
reading, and how early or late it could be.

The worked example is UC-10's in ``repyability/schedule/README.md``: the
pump on weekday shifts with 9 runs in 10 going ahead, where the run the
reading falls in is the nth to go ahead, a negative binomial.
"""

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from scipy.stats import binom

from repyability.schedule import (
    DutyPlan,
    Rate,
    Recurrence,
    Runs,
    Shifts,
    Task,
    Usage,
)


def _pump(utilisation=0.9, lost="runs", end="2027-03-01"):
    plan = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"),
        utilisation=utilisation,
        lost=lost,
    )
    return plan.forecast("2026-10-12", end, readings={"hours": 12_340})


def _weekdays(first: date, count: int):
    out, day = [], first
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _binomial_dates(runs_needed: int, hour: int, qs, p=0.9):
    """The run the reading falls in at each chance: the smallest n with
    P(at least ``runs_needed`` of n runs go ahead) >= q."""
    days = _weekdays(date(2026, 10, 12), 200)
    out = []
    for q in qs:
        n = runs_needed
        while binom.sf(runs_needed - 1, n, p) < q:
            n += 1
        out.append(
            datetime.combine(days[n - 1], datetime.min.time()).replace(
                hour=hour
            )
        )
    return out


def test_uc10_dates_with_nine_runs_in_ten():
    due = _pump().due(Usage(500, "hours"), last_done_reading=12_000)
    # 12,500 h: ten runs gone ahead, at a run's stop (22:00). All ten of
    # the first ten go ahead with chance 0.9^10 = 0.349, so the 5th
    # percentile is every run's date; the median the 11th run's, the 95th
    # the 13th's.
    assert due.earliest[0] == datetime(2026, 10, 23, 22)
    assert due.moments[0] == datetime(2026, 10, 26, 22)
    assert due.latest[0] == datetime(2026, 10, 28, 22)
    # 13,000 h: 41 runs and 4 h, so 10:00 of the run that is the 42nd to
    # go ahead: the 43rd, 46th and 51st planned runs.
    assert due.earliest[1] == datetime(2026, 12, 9, 10)
    assert due.moments[1] == datetime(2026, 12, 14, 10)
    assert due.latest[1] == datetime(2026, 12, 21, 10)
    # 13,500 h: 72 runs and 8 h, 14:00 of the 73rd to go ahead.
    assert due.earliest[2] == datetime(2027, 1, 26, 14)
    assert due.moments[2] == datetime(2027, 2, 1, 14)
    assert due.latest[2] == datetime(2027, 2, 8, 14)
    assert all(due.exact)
    for k, (runs, hour) in enumerate(((10, 22), (42, 10), (73, 14))):
        low, middle, high = _binomial_dates(runs, hour, (0.05, 0.5, 0.95))
        assert (due.earliest[k], due.moments[k], due.latest[k]) == (
            low,
            middle,
            high,
        )


def test_uc10_ten_fifty_and_ninety_percent():
    # UC-10's quoted dates: Thu 10, Mon 14 and Fri 18 December, 10:00.
    usage = _pump()
    found = [
        usage._moment(usage._lost.percentiles(660.0, (q,))[0])
        for q in (0.1, 0.5, 0.9)
    ]
    assert found == [
        datetime(2026, 12, 10, 10),
        datetime(2026, 12, 14, 10),
        datetime(2026, 12, 18, 10),
    ]


def test_the_median_moment_has_its_stops():
    crossing = _pump().when(hours=13_000)
    assert crossing.moment == datetime(2026, 12, 14, 10)
    assert crossing.next_stop_after == datetime(2026, 12, 14, 22)
    assert crossing.last_stop_before == datetime(2026, 12, 11, 22)


def test_a_task_by_use_takes_the_median():
    service = Task(
        "service", every=Usage(500, "hours"), last_done_reading=12_000
    )
    due = service.due("2026-10-12", "2027-03-01", usage=_pump())
    assert due.dates[:3] == (
        date(2026, 10, 26),
        date(2026, 12, 14),
        date(2027, 2, 1),
    )


def test_readings_are_the_expected_values_either_way():
    runs, hours = _pump(lost="runs"), _pump(lost="hours")
    for moment in ("2026-11-01", "2026-12-14 10:00", "2027-02-20"):
        assert runs.at(moment)["hours"] == hours.at(moment)["hours"]
    assert runs.by_period("month").usage == hours.by_period("month").usage


def test_every_run_going_ahead_is_the_plain_date():
    sure = _pump(utilisation=1.0, lost="runs")
    plain = _pump(utilisation=1.0, lost="hours")
    a = sure.due(Usage(500, "hours"), last_done_reading=12_000)
    b = plain.due(Usage(500, "hours"), last_done_reading=12_000)
    assert a.moments == b.moments
    assert a.earliest == a.moments == a.latest


def test_runs_of_two_lengths_and_an_outage_against_a_simulation():
    # Weekdays 06:00-22:00 (16 h) and Saturdays 06:00-12:00 (6 h), each
    # run going ahead with chance 0.7; an outage on Wednesday 21 October
    # 10:00-14:00 splits that run in two, which still go ahead together.
    plan = DutyPlan(
        Shifts([("Mon-Fri", "06:00", "22:00"), ("Sat", "06:00", "12:00")]),
        utilisation=0.7,
        lost="runs",
        outages=[("2026-10-21 10:00", "2026-10-21 14:00")],
    )
    usage = plan.forecast("2026-10-12", "2027-01-31", readings={"hours": 0})
    need = 333.0
    crossing = usage.when(hours=need)
    # The planned runs, laid out by hand: (start, [pieces]).
    runs = []
    day = datetime(2026, 10, 12)
    while day < datetime(2027, 1, 31):
        if day.weekday() < 5:
            on, off = day.replace(hour=6), day.replace(hour=22)
            if day.date() == date(2026, 10, 21):
                pieces = [
                    (on, day.replace(hour=10)),
                    (day.replace(hour=14), off),
                ]
            else:
                pieces = [(on, off)]
            runs.append(pieces)
        elif day.weekday() == 5:
            runs.append([(day.replace(hour=6), day.replace(hour=12))])
        day += timedelta(days=1)
    rng = np.random.default_rng(20261208)
    sims = 200_000
    ahead = rng.random((sims, len(runs))) < 0.7
    lengths = np.array(
        [sum((b - a).total_seconds() for a, b in p) / 3600 for p in runs]
    )
    total = np.cumsum(ahead * lengths, axis=1)
    k = np.argmax(total >= need, axis=1)  # the run the reading falls in
    assert (total[:, -1] >= need).all()
    before = np.where(k > 0, total[np.arange(sims), k - 1], 0.0)
    left = need - before  # hours into run k
    origin = datetime(2026, 10, 12)
    moment = np.empty(sims)
    for j, pieces in enumerate(runs):
        rows = k == j
        if not rows.any():
            continue
        out = np.full(rows.sum(), np.nan)
        rest = left[rows].copy()
        for a, b in pieces:
            length = (b - a).total_seconds() / 3600
            here = np.isnan(out) & (rest <= length)
            out[here] = (a - origin).total_seconds() + rest[here] * 3600
            rest = np.where(np.isnan(out), rest - length, rest)
        moment[rows] = out

    def seconds(m):
        return (m - origin).total_seconds()

    for q, m in (
        (0.05, crossing.earliest),
        (0.5, crossing.moment),
        (0.95, crossing.latest),
    ):
        t = seconds(m)
        error = 4 * np.sqrt(q * (1 - q) / sims)
        # The q-th percentile: reached by then at least q of the time,
        # and before then at most q.
        assert np.mean(moment <= t) >= q - error
        assert np.mean(moment < t) <= q + error


def test_a_rate_is_sure():
    # A general rate loses no runs: its dates are the plain ones.
    a = DutyPlan(Rate(3, per="day"), utilisation=0.9, lost="runs")
    b = DutyPlan(Rate(3, per="day"), utilisation=0.9)
    x = a.forecast("2026-12-01", "2027-12-01", readings={"hours": 1180})
    y = b.forecast("2026-12-01", "2027-12-01", readings={"hours": 1180})
    assert x.when(hours=1250).moment == y.when(hours=1250).moment
    assert x.when(hours=1500).latest == y.when(hours=1500).latest


def test_saving_keeps_how_runs_are_lost():
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"), lost="runs")
    data = json.loads(json.dumps(plan.to_dict()))
    assert data["lost"] == "runs"
    assert DutyPlan.from_dict(data).lost == "runs"
    old = dict(data)
    del old["lost"]
    assert DutyPlan.from_dict(old).lost == "hours"


def test_refusals():
    with pytest.raises(ValueError, match="lost"):
        DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"), lost="shifts")
    with pytest.raises(ValueError, match="range of hours"):
        DutyPlan(Rate((2, 4), per="day"), lost="runs")
    usage = _pump()
    with pytest.raises(NotImplementedError, match="'starts'"):
        usage.when(starts=40)


RUNS = [
    ("2026-10-12 06:00", "2026-10-12 14:00"),
    ("2026-10-13 08:00", "2026-10-13 20:00"),
    ("2026-10-14 06:00", "2026-10-14 11:30"),
    ("2026-10-15 22:00", "2026-10-16 07:00"),
    ("2026-10-17 09:00", "2026-10-17 19:00"),
]
OUTAGE = ("2026-10-13 12:00", "2026-10-13 13:30")


def _enumerated_plan(lost, dropped=()):
    from repyability.schedule import Runs

    runs = Runs(RUNS, until="2026-10-18", utilisation=0.6 if lost else 1.0)
    rate = Rate(3, per="day", from_="2026-10-18")
    outages = [OUTAGE] + [RUNS[i] for i in dropped]
    return DutyPlan(
        background=[runs, rate],
        lost="runs" if lost else "hours",
        outages=outages,
    ).forecast("2026-10-12", "2026-11-01", readings={"hours": 100.0})


@pytest.mark.parametrize(
    "reading", [104.0, 108.0, 110.5, 117.2, 125.0, 130.5, 139.0, 148.5]
)
def test_against_every_outcome_enumerated(reading):
    # Each of five runs (one split by an outage) goes ahead with 0.6; a
    # rate of 3 h a day follows them for sure. Each outcome is the same
    # plan with the runs that do not go ahead taken out as outages.
    import itertools

    found = []
    for ahead in itertools.product((True, False), repeat=len(RUNS)):
        dropped = [i for i, a in enumerate(ahead) if not a]
        chance = 0.6 ** (len(RUNS) - len(dropped)) * 0.4 ** len(dropped)
        moment = _enumerated_plan(False, dropped).when(hours=reading).moment
        found.append((moment or datetime.max, chance))
    found.sort()
    moments = [m for m, _ in found]
    cumulative = np.cumsum([c for _, c in found])
    crossing = _enumerated_plan(True).when(hours=reading)
    for q, got in (
        (0.05, crossing.earliest),
        (0.5, crossing.moment),
        (0.95, crossing.latest),
    ):
        want = moments[int(np.searchsorted(cumulative, q - 1e-12))]
        want = None if want == datetime.max else want
        if want is None or got is None:
            assert got == want
        else:
            assert abs((got - want).total_seconds()) < 1e-3


def test_a_specific_run_inside_a_shift():
    from repyability.schedule import Runs

    def usage(u, lost):
        return DutyPlan(
            background=Shifts("Mon-Fri", "06:00", "22:00"),
            specific=[Runs([("2026-10-14 10:00", "2026-10-14 12:00")])],
            utilisation=u,
            lost=lost,
        ).forecast("2026-10-12", "2026-11-01", readings={"hours": 12_340})

    every = usage(1.0, "runs").when(hours=12_377)
    assert every.moment == usage(1.0, "hours").when(hours=12_377).moment
    assert every.moment == datetime(2026, 10, 14, 11)
    # 37 h: Monday's and Tuesday's 16 h, Wednesday's 4 h to 10:00 and an
    # hour of the specific run: all four go ahead with 0.9^4 = 0.656.
    assert usage(0.9, "runs").when(hours=12_377).moment == datetime(
        2026, 10, 14, 11
    )


def test_a_reading_at_a_run_s_end_stays_reached():
    usage = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"), utilisation=0.9, lost="runs"
    ).forecast("2026-10-12", "2027-03-01", readings={"hours": 396.7})
    crossing = usage.when(hours=556.7)  # 160 h: ten runs, at 22:00
    assert (crossing.earliest, crossing.moment, crossing.latest) == (
        datetime(2026, 10, 23, 22),
        datetime(2026, 10, 26, 22),
        datetime(2026, 10, 28, 22),
    )


def test_counted_from_when_the_meters_were_read():
    plan = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"), utilisation=0.9, lost="runs"
    )
    usage = plan.forecast(
        "2026-11-02",
        "2027-03-01",
        readings={"hours": 12_340},
        read_at="2026-10-12",
    )
    crossing = usage.when(hours=13_000)
    assert (crossing.earliest, crossing.moment, crossing.latest) == (
        datetime(2026, 12, 9, 10),
        datetime(2026, 12, 14, 10),
        datetime(2026, 12, 21, 10),
    )
    with pytest.raises(ValueError, match="at or before"):
        plan.forecast(
            "2026-10-12",
            "2027-03-01",
            readings={"hours": 12_340},
            read_at="2026-11-02",
        )


@pytest.mark.parametrize("visits", [None, "fortnightly"])
def test_tasks_at_every_run_are_the_plain_ones(visits):
    from repyability.schedule import Recurrence

    kwargs = {}
    if visits:
        kwargs["visits"] = Recurrence.every(14, "days", "2026-10-12")
    for every, last in ((500, 12_000), (100, 12_000)):
        task = Task(
            "service",
            every=Usage(every, "hours"),
            last_done_reading=last,
            resets=True,
            **kwargs,
        )
        a = task.due("2026-10-12", "2027-01-31", usage=_pump(1.0, "runs"))
        b = task.due("2026-10-12", "2027-01-31", usage=_pump(1.0, "hours"))
        assert a.dates == b.dates


def test_due_goes_on_past_the_expected_readings():
    usage = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"), utilisation=0.9, lost="runs"
    ).forecast("2026-10-12", "2026-10-17", readings={"hours": 0})
    # The expected readings end at 72 h; five runs (80 h) all go ahead
    # with 0.59, so 80 h has a median, Friday 22:00.
    due = usage.due(Usage(16, "hours"), 0)
    assert due.readings == (16.0, 32.0, 48.0, 64.0, 80.0)
    assert due.moments[-1] == datetime(2026, 10, 16, 22)
    task = Task("t", every=Usage(16, "hours"), last_done_reading=0)
    assert task.due("2026-10-12", "2026-10-17", usage=usage).count == 5


def test_top_up_is_refused_with_whole_runs_lost():
    with pytest.raises(ValueError, match="top_up"):
        DutyPlan(
            Rate(15, per="month"),
            specific=[Shifts("Sat", "06:00", "12:00")],
            fill="top_up",
            lost="runs",
        )
    # With no specific parts, nothing a top-up gives depends on the runs.
    DutyPlan(Rate(15, per="month"), fill="top_up", lost="runs")


def test_a_reading_before_the_start_counts_its_runs_from_then():
    # Read at 12,340 h on 12 October, forecast from 2 November: the runs
    # from 12 October go ahead by chance. 13,000 h has UC-10's dates.
    plan = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"), utilisation=0.9, lost="runs"
    )
    usage = plan.forecast(
        "2026-11-02",
        "2027-03-01",
        readings={"hours": 12_340},
        read_at="2026-10-12",
    )
    crossing = usage.when(hours=13_000)
    assert crossing.moment == datetime(2026, 12, 14, 10)
    # By the binomial chances of the runs from 12 October: 660 h is the
    # 42nd run to go ahead at 4 h, 5th to 95th percentile 9 to 21
    # December.
    assert crossing.earliest == datetime(2026, 12, 9, 10)
    assert crossing.latest == datetime(2026, 12, 21, 10)
    # 217 h on is 13 runs and 9 h, the 14th to go ahead: by 30 October at
    # 15:00 with a chance of a half, before the forecast's start, so it is
    # reached already (its chance by 2 November is P(Bin(15, 0.9) >= 14)
    # = 0.549), with no moment.
    early = usage.when(hours=12_557)
    assert early.already_reached and early.moment is None


def test_unread_hours_count_their_runs_from_the_start():
    plan = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"), utilisation=0.9, lost="runs"
    )
    usage = plan.forecast("2026-11-02", "2027-03-01", read_at="2026-10-12")
    # 100 h from 2 November: 6 runs and 4 h, the 7th run to go ahead at
    # 10:00: by the binomial chances, Wednesday 11 November (median),
    # Tuesday 10 (5th percentile, the 7th run itself) to Friday 13
    # November (95th).
    crossing = usage.when(hours=100)
    assert crossing.moment == datetime(2026, 11, 11, 10)
    assert crossing.earliest == datetime(2026, 11, 10, 10)
    assert crossing.latest == datetime(2026, 11, 13, 10)


def test_reached_already_by_its_chance_not_by_the_expected_reading():
    # Two runs of 10 h, each going ahead with 0.3; read at 100 h before
    # the first, forecast from between them (the expected reading then
    # 103 h). 102 h is reached by the start only if the first run went
    # ahead (0.3 < a half): not reached already, its median the second
    # run's 2 h (0.3 + 0.7 x 0.3 = 0.51), 5 March at 02:00; and a task
    # every 2 h from 100 h is not overdue, as Task.due has it.
    plan = DutyPlan(
        Runs(
            [
                ("2027-03-01 00:00", "2027-03-01 10:00"),
                ("2027-03-05 00:00", "2027-03-05 10:00"),
            ],
            utilisation=0.3,
        ),
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": 100},
        read_at="2027-02-28",
    )
    crossing = usage.when(hours=102)
    assert not crossing.already_reached
    assert crossing.moment == datetime(2027, 3, 5, 2)
    due = usage.due(Usage(2, "hours"), 100)
    assert not due.overdue
    assert due.moments[0] == datetime(2027, 3, 5, 2)


def test_due_from_a_later_start_never_before_it():
    due = _pump().due(Usage(500, "hours"), 12_000, start="2026-12-14 12:00")
    assert all(m >= datetime(2026, 12, 14, 12) for m in due.moments if m)


def test_many_readings_in_one_pass():
    import time

    plan = DutyPlan(
        Shifts([("Mon-Fri", "06:00", "22:00"), ("Sat", "06:00", "12:00")]),
        utilisation=0.9,
        lost="runs",
    )
    usage = plan.forecast("2026-10-12", "2029-10-12", readings={"hours": 0})
    began = time.perf_counter()
    due = usage.due(Usage(100, "hours"), 0)
    assert due.count > 100
    assert time.perf_counter() - began < 20.0


def test_a_sure_meter_of_its_own_is_plain():
    plan = DutyPlan(
        background=Shifts("Mon-Fri", "06:00", "22:00"),
        specific=[Rate(400, per="day", meter="km")],
        utilisation=0.9,
        lost="runs",
    )
    usage = plan.forecast("2026-10-12", "2027-01-01", readings={"hours": 0})
    # 400 km a day at 0.9 of it, sure: 4,000 km 11 1/9 days on.
    assert usage.when(km=4000).moment == datetime(2026, 10, 23, 2, 40)


@pytest.mark.parametrize("chance", [0.5, 0.6])
def test_an_overdue_task_by_use_moves_past_what_it_met(chance):
    # Two runs of 10 h, each going ahead with 0.5 or 0.6, read at 100 h
    # before the first, forecast from between them: 102 h is reached by
    # the start with a chance of at least a half, so a task every 2 h is
    # overdue, done at the start. It met more than the expected reading
    # then (105 h or 106 h): every due reached by the start (by when()'s
    # rule) is passed, to 112 h, reached only if both runs go ahead (0.25
    # or 0.36, under a half), so there is none, as usage.due has it (it
    # searched for ever, then raised).
    plan = DutyPlan(
        Runs(
            [
                ("2027-03-01 00:00", "2027-03-01 10:00"),
                ("2027-03-05 00:00", "2027-03-05 10:00"),
            ],
            utilisation=chance,
        ),
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": 100},
        read_at="2027-02-28",
    )
    due = Task("svc", every=Usage(2, "hours"), last_done_reading=100).due(
        "2027-03-03", "2027-03-10", usage=usage
    )
    assert due.overdue and due.readings == (102.0,)
    by_usage = usage.due(Usage(2, "hours"), 100)
    assert by_usage.overdue and by_usage.readings == (102.0,)


@pytest.mark.timeout(60)  # it searched for ever
def test_an_overdue_task_by_use_at_a_chance_of_exactly_a_half():
    # A 20 h run at 0.5 between two 10 h and 5 h runs at 0.06, all before
    # the start: 120 h is reached by then with a chance of exactly a half
    # (reached already, by when()'s rule), and a task every 5 h from
    # 100 h moves past it rather than meeting it again for ever.
    plan = DutyPlan(
        background=[
            Runs(
                [("2027-03-01 00:00", "2027-03-01 10:00")],
                utilisation=0.06,
                until="2027-03-01 12:00",
            ),
            Runs(
                [("2027-03-02 00:00", "2027-03-02 20:00")],
                utilisation=0.5,
                until="2027-03-02 22:00",
            ),
            Runs(
                [("2027-03-03 00:00", "2027-03-03 05:00")],
                utilisation=0.06,
                until="2027-03-04",
            ),
        ],
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-04",
        "2027-03-08",
        readings={"hours": 100},
        read_at="2027-03-01",
    )
    assert usage.when(hours=120).already_reached
    due = Task("s", every=Usage(5, "hours"), last_done_reading=100).due(
        "2027-03-04", "2027-03-08", usage=usage
    )
    # Overdue at 105 h, and nothing more, as usage.due has it.
    assert due.overdue and due.readings == (105.0,)
    assert usage.due(Usage(5, "hours"), 100).readings == (105.0,)


@pytest.mark.timeout(60)  # it searched for ever
def test_an_overdue_task_by_use_a_bit_off_a_multiple():
    # Last done at 100.000000006 h, every 2 h on fixed readings: the
    # target a bit past a multiple is still reached by the start, and is
    # passed, not met again for ever.
    plan = DutyPlan(
        Runs([("2027-03-01 00:00", "2027-03-01 10:00")], utilisation=0.9),
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": 100},
        read_at="2027-02-28",
    )
    due = Task(
        "svc",
        every=Usage(2, "hours"),
        last_done_reading=100.000000006,
        resets=False,
    ).due("2027-03-03", "2027-03-10", usage=usage)
    assert due.overdue and due.readings == (102.000000006,)
    by_usage = usage.due(Usage(2, "hours"), 100.000000006)
    assert by_usage.readings == (102.000000006,)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("resets", [True, False])
def test_a_reset_task_counts_on_from_the_reading_it_met(resets):
    # Three runs of 10 h at a half, the first before the start: the
    # expected reading at the start is 105 h, but 110 h is reached by
    # then (with a half) and 111 h not. Overdue at 102 h, the task met
    # 110 h; reset or on fixed readings, the next is 112 h, then every 2 h
    # through the two runs after the start.
    plan = DutyPlan(
        Runs(
            [
                ("2027-03-01 00:00", "2027-03-01 10:00"),
                ("2027-03-05 00:00", "2027-03-05 10:00"),
                ("2027-03-06 00:00", "2027-03-06 10:00"),
            ],
            utilisation=0.5,
        ),
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": 100},
        read_at="2027-02-28",
    )
    due = Task(
        "s", every=Usage(2, "hours"), last_done_reading=100, resets=resets
    ).due("2027-03-03", "2027-03-10", usage=usage)
    assert due.overdue
    assert due.readings == pytest.approx((102, 112, 114, 116, 118, 120))


@pytest.mark.timeout(60)
@pytest.mark.parametrize("resets", [True, False])
def test_a_task_by_use_at_visits_passes_what_it_met(resets):
    # Runs of 10 h at 0.8, visits every 4 days: a task done at a visit
    # met every due reached by then, as on a plan whose every run goes
    # ahead, so one due a visit (102 h, then 122 h).
    runs = [
        ("2027-03-02 00:00", "2027-03-02 10:00"),
        ("2027-03-03 00:00", "2027-03-03 10:00"),
        ("2027-03-06 00:00", "2027-03-06 10:00"),
        ("2027-03-07 00:00", "2027-03-07 10:00"),
    ]
    plan = DutyPlan(Runs(runs, utilisation=0.8), lost="runs")
    usage = plan.forecast(
        "2027-03-01",
        "2027-03-10",
        readings={"hours": 100},
        read_at="2027-03-01",
    )
    due = Task(
        "s",
        every=Usage(2, "hours"),
        last_done_reading=100,
        resets=resets,
        visits=Recurrence.every(4, "days", "2027-03-01"),
    ).due("2027-03-01", "2027-03-10", usage=usage)
    assert due.readings == pytest.approx((102, 122))
    assert len(set(due.done)) == len(due.done)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("read", [100.0, 123_456.789, 98_765_432.1])
@pytest.mark.parametrize("every", [2.0, 6.0])
def test_a_reset_task_met_a_total_the_runs_made(read, every):
    # A run of 10 h 0 min 17 s at a half before the start: the reading a
    # task overdue at the start met is that run's total on the reading
    # (reached by the start with a half), exactly, whatever the interval
    # or the size of the readings; the next due is an interval on.
    runs = [
        ("2027-03-01 00:00:00", "2027-03-01 10:00:17"),
        ("2027-03-05 00:00", "2027-03-05 10:00"),
        ("2027-03-06 00:00", "2027-03-06 10:00"),
    ]
    plan = DutyPlan(Runs(runs, utilisation=0.5), lost="runs")
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": read},
        read_at="2027-02-28",
    )
    due = Task(
        "s", every=Usage(every, "hours"), last_done_reading=read, resets=True
    ).due("2027-03-03", "2027-03-10", usage=usage)
    # (The most the runs may have made by the start.)
    met = usage._lost.largest(usage._start_s, lambda hours: True)
    assert met == (10 * 3600 + 17) / 3600
    assert due.overdue
    assert due.readings[1] == read + met + every


@pytest.mark.timeout(60)
@pytest.mark.parametrize("read", [100.0, 1e7, 1e8])
def test_a_reset_task_done_in_a_run_at_a_large_reading(read):
    # Overdue at the start, which falls inside a run at a half: the most
    # reached by then is that run's 3 h 53 min so far, reached at the
    # start itself; asked through a large reading (here 1e8 h), its
    # rounding put it after (the search then met the same due for ever).
    plan = DutyPlan(
        Runs(
            [
                ("2027-03-01 20:07:00", "2027-03-02 03:07:00"),
                ("2027-03-02 03:07:00", "2027-03-02 12:20:00"),
            ],
            utilisation=0.5,
        ),
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-02",
        "2027-03-05",
        readings={"hours": read},
        read_at="2027-02-28 17:07:00",
    )
    due = Task(
        "svc",
        every=Usage(2, "hours"),
        last_done_reading=read - 11.0,
        resets=True,
    ).due("2027-03-02", "2027-03-05", usage=usage)
    assert due.overdue
    moments = [m for m in due.moments[1:] if m is not None]
    assert all(m > datetime(2027, 3, 2) for m in moments)
    assert list(due.readings) == sorted(set(due.readings))
    # An interval on from the 3 h 53 min run by the start (to the
    # reading's last bits).
    assert due.readings[1] == pytest.approx(read + 3 + 53 / 60 + 2, abs=1e-6)


@pytest.mark.timeout(60)
def test_an_interval_too_small_for_the_reading_is_refused():
    # An interval below what a reading of 1e9 h can hold does not move a
    # due the task met: refused, rather than met for ever.
    plan = DutyPlan(
        Runs([("2027-03-01 00:00", "2027-03-01 10:00")], utilisation=0.9),
        lost="runs",
    )
    usage = plan.forecast(
        "2027-03-03",
        "2027-03-10",
        readings={"hours": 1e9},
        read_at="2027-02-28",
    )
    task = Task("svc", every=Usage(1e-8, "hours"), last_done_reading=1e9)
    # (Refused at once, as under 2**-40 of the reading.)
    with pytest.raises(ValueError, match="under 2"):
        task.due("2027-03-03", "2027-03-10", usage=usage)


@pytest.mark.timeout(120)
def test_a_five_year_plan_keeps_few_totals_whole():
    # #665: the five years of shifts in the issue. 1,827 runs end, and the
    # distribution of the total at every one of them (42.6 million totals
    # in all) took 1.1 GB on the first reading asked for. The total is
    # kept whole at few run ends, each step keeping the runs since: the
    # moments are as they were.
    plan = DutyPlan(
        Shifts(
            [
                ("Mon-Fri", "06:00", "22:00"),
                ("Sat", "06:00", "12:00"),
                ("Sun", "01:00", "04:30"),
            ],
            utilisation=0.9,
        ),
        lost="runs",
        time_zone="Europe/London",
    )
    usage = plan.forecast("2026-11-16", "2031-11-16", readings={"hours": 0.0})
    crossing = usage.when(hours=20000.0)
    london = ZoneInfo("Europe/London")
    assert crossing.moment == datetime(2031, 8, 19, 15, tzinfo=london)
    assert crossing.earliest == datetime(2031, 7, 25, 18, 30, tzinfo=london)
    assert crossing.latest == datetime(2031, 9, 12, 22, tzinfo=london)
    steps = usage._lost.steps
    kept = {id(step[2]): step[2] for step in steps}
    assert len(kept) < 1827 / 10
    assert sum(k.totals.size for k in kept.values()) < 42.6e6 / 10


@pytest.mark.parametrize("need", [0.0, 1.5, 7.25, 1e4, 3e9, 1e12, 1e300])
@pytest.mark.parametrize("more", [0.0, 0.75, 2.5])
def test_the_least_total_reaching_a_reading_is_its_definition(need, more):
    # #665: `_first` is the least total (microseconds) up to `most` that
    # passes every reading's test, or `most + 1` where none does: checked
    # against the test applied to each total near the answer. Needs past
    # what int64 microseconds hold (about 2.56e9 hours) are not reached.
    from repyability.schedule._usage import _HOUR_S, _US, _LostRuns

    most = 10 * 3600 * 10**6

    def reaches(total):
        tolerance = 1e-9 * max(1.0, abs(need))
        return need - total / (_US * _HOUR_S) - tolerance <= more

    first = _LostRuns._first(need, more, most)
    assert 0 <= first <= most + 1
    if first <= most:
        assert reaches(first)
    if first > 0:
        assert not reaches(first - 1)
    if need >= 3e9:
        assert first == most + 1


def test_a_reading_past_any_total_is_not_reached():
    # #665: a reading of 1e12 hours (past int64 microseconds) is answered
    # at once, as never reached, not by an overflow or a long walk.
    plan = DutyPlan(
        Shifts([("Mon-Fri", "06:00", "22:00")], utilisation=0.9),
        lost="runs",
        time_zone="Europe/London",
    )
    usage = plan.forecast("2026-11-16", "2026-12-16", readings={"hours": 0.0})
    crossing = usage.when(hours=1e12)
    assert crossing.moment is None
    assert isinstance(
        usage._lost.largest(usage._start_s, lambda hours: True), float
    )
