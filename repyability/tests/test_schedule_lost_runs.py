"""Whole runs lost (``DutyPlan(..., lost="runs")``): when the hours reach a
reading, and how early or late it could be.

The worked example is UC-10's in ``repyability/schedule/README.md``: the
pump on weekday shifts with 9 runs in 10 going ahead, where the run the
reading falls in is the nth to go ahead, a negative binomial.
"""

import json
from datetime import date, datetime, timedelta

import numpy as np
import pytest
from scipy.stats import binom

from repyability.schedule import (
    DutyPlan,
    Rate,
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
        usage._moment(
            usage._lost.percentiles(usage._start_s, usage._end_s, 660.0, (q,))[
                0
            ]
        )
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
    with pytest.raises(ValueError, match="range of rates"):
        DutyPlan(Rate((2, 4), per="day"), lost="runs")
    usage = _pump()
    with pytest.raises(NotImplementedError, match="'starts'"):
        usage.when(starts=40)
