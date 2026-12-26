"""What an inspection for a warning is worth: ``task_value`` with
``Inspects`` (UC-90 of ``repyability/schedule/README.md``).

Checked against an exponential part's closed form (every gap between
inspections at least the P-F interval), discounted shift by shift by
hand, against seeded simulations of the inspected part, and against run
to failure where the inspections can find nothing.
"""

import json
import math
from datetime import datetime, timedelta
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad
from scipy.special import ndtr

from repyability import NonRepairable
from repyability.maintenance._inspection_window import _inspected
from repyability.schedule import (
    DutyPlan,
    Inspects,
    Recurrence,
    Shifts,
    Task,
    task_value,
)
from repyability.tests._recorded import as_recorded

LAM, PF, P = 1e-4, 240.0, 0.8
ROUND_COST, FOUND, FAILED = 150.0, 2_000.0, 12_000.0
YEAR_SECONDS = 365.25 * 86400.0
START = datetime(2026, 11, 16)


def bearing(life=None, **costs):
    costs.setdefault("planned_cost", FOUND)
    costs.setdefault("unplanned_cost", FAILED)
    life = surv.Exponential.from_params([LAM]) if life is None else life
    return NonRepairable(life, **costs)


def vibration_round(**options):
    options.setdefault("cost", ROUND_COST)
    return Task(
        "vibration round",
        every=Recurrence.monthly(weekday="Mon", nth=1),
        **options,
    )


@pytest.fixture(scope="module")
def pump():
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    return plan.forecast("2026-11-16", "2029-11-16", readings={"hours": 0.0})


def simulate(model, age, rounds, window, pf, p, runs, seed):
    """Each run's failures and the inspection each warning is found at:
    the plan itself, a part at a time."""
    rng = np.random.default_rng(seed)
    failures = np.zeros(runs)
    found = np.zeros((runs, rounds.size))
    reached = float(model.sf(age))
    for r in range(runs):
        put_in, life = -age, float(model.isf(rng.random() * reached))
        meets = 0  # the first inspection the part in now meets
        while True:
            fails = put_in + life
            shows = max(put_in, fails - pf)
            k = max(meets, int(np.searchsorted(rounds, shows, "left")))
            hit = None
            while k < rounds.size and rounds[k] < fails:
                if rng.random() < p:
                    hit = k
                    break
                k += 1
            if hit is not None:
                found[r, hit] += 1
                put_in, meets = rounds[hit], hit + 1
            elif fails > window:
                break
            else:
                failures[r] += 1
                put_in = fails
                meets = int(np.searchsorted(rounds, fails, "right"))
            life = float(model.isf(rng.random()))
    return failures, found


def closed_form(rounds, window):
    """An exponential part's expected failures and finds when every gap
    between inspections is at least the P-F interval: a part in at an
    inspection has an exponential life left, whatever came before."""
    keep = math.exp(-LAM * PF)
    found = P * (1.0 - keep) * np.ones(rounds.size)
    gaps = np.diff(np.r_[rounds, window])
    assert np.all(gaps[:-1] >= PF)

    def after(u):
        return np.where(
            u <= PF, LAM * u * (1 - P * keep), LAM * u - P * LAM * PF * keep
        )

    return LAM * rounds[0] + float(np.sum(after(gaps))), found, after


def test_uc90_the_monthly_vibration_round(pump):
    value = task_value(
        vibration_round(),
        Inspects(bearing(), pf_interval=PF, detection_probability=P),
        pump,
        unit="hours",
    )
    total = value.total
    assert total["count"] == 36
    assert value.model_times[0] == 240.0
    assert set(np.diff(value.model_times)) == {320.0, 400.0}
    failures, found, _ = closed_form(value.model_times, 12_544.0)
    assert total["failures_without"] == pytest.approx(1.2544, rel=1e-9)
    assert total["failures_with"] == pytest.approx(failures, rel=1e-7)
    assert failures == pytest.approx(0.58709, abs=5e-6)
    assert total["found"] == pytest.approx(found.sum(), rel=1e-7)
    assert total["found"] == pytest.approx(0.68297, abs=5e-6)
    assert total["without_task"] == pytest.approx(15_052.80, abs=1e-6)
    assert total["with_task"] == pytest.approx(13_811.01, abs=0.01)
    assert total["value"] == pytest.approx(1_241.79, abs=0.01)
    assert value.precision < 0.01
    assert value.found.sum() == pytest.approx(total["found"])


def test_uc90_discounted_shift_by_shift(pump):
    # At 7% a year: each failure's rate (the closed form's, by stretch of
    # the pump's clock) discounted over each shift it runs in, exactly; a
    # round and a change on a warning from the round's midnight.
    value = task_value(
        vibration_round(),
        Inspects(bearing(), pf_interval=PF, detection_probability=P),
        pump,
        unit="hours",
        discount=0.07,
    )
    rounds = value.model_times
    keep = math.exp(-LAM * PF)
    edges = np.unique(np.r_[0.0, rounds, rounds + PF, 12_544.0])
    rate = math.log(1.07) / YEAR_SECONDS

    def failure_rate(y):  # per hour of running, with the rounds
        before = rounds[rounds <= y]
        if not before.size or y - before[-1] >= PF:
            return LAM
        return LAM * (1 - P * keep)

    with_failures = without = 0.0
    clock = 0.0
    day = START
    while clock < 12_544.0:
        if day.weekday() < 5:
            s0 = (day + timedelta(hours=6) - START).total_seconds()
            cuts = edges[(edges > clock) & (edges < clock + 16.0)]
            for a, b in zip(np.r_[clock, cuts], np.r_[cuts, clock + 16.0]):
                sa, sb = s0 + (a - clock) * 3600, s0 + (b - clock) * 3600
                worth = (math.exp(-rate * sa) - math.exp(-rate * sb)) / (
                    3600 * rate
                )
                with_failures += FAILED * failure_rate(0.5 * (a + b)) * worth
                without += FAILED * LAM * worth
            clock += 16.0
        day += timedelta(days=1)
    at = np.array(
        [
            (datetime.combine(d, datetime.min.time()) - START).total_seconds()
            for d in value.dates
        ]
    )
    each = ROUND_COST + FOUND * P * (1 - keep)
    with_task = with_failures + each * float(np.sum(np.exp(-rate * at)))
    total = value.total
    assert total["without_task"] == pytest.approx(
        without, abs=value.precision + 1e-9 * without
    )
    assert total["with_task"] == pytest.approx(
        with_task, abs=value.precision + 1e-9 * with_task
    )
    assert value.precision < 1.0
    assert total["value"] == pytest.approx(1_118.33, abs=0.01)


def test_rounds_closer_than_the_warning_against_a_simulation():
    # Every 100 h with a warning 250 h long: a part's warning may be met
    # two or three times, and a missed one is caught at the next.
    model = surv.Exponential.from_params([1 / 500.0])
    rounds = np.arange(50.0, 3000.0, 100.0)
    solved = _inspected(model, 0.0, rounds, 3000.0, 250.0, 0.6)
    failures, found = simulate(
        model, 0.0, rounds, 3000.0, 250.0, 0.6, 20_000, 3
    )
    for got, runs in (
        (solved.failures(np.array([3000.0]))[0], failures),
        (solved.found.sum(), found.sum(axis=1)),
    ):
        error = runs.std() / math.sqrt(runs.size)
        assert got == pytest.approx(runs.mean(), abs=4 * error)
    errors = found.std(axis=0) / math.sqrt(found.shape[0])
    assert np.all(np.abs(solved.found - found.mean(axis=0)) <= 4 * errors)


def test_a_wearing_bearing_on_the_shifts_against_a_simulation(pump):
    # Weibull (9,000 h, 2.5), 5,200 h old, a warning 600 h before it
    # fails, found with 0.7 at the monthly round, on the real dates.
    life = surv.Weibull.from_params([9000.0, 2.5])
    value = task_value(
        vibration_round(),
        Inspects(bearing(life), pf_interval=600.0, detection_probability=0.7),
        pump,
        unit="hours",
        age=5200.0,
    )
    failures, found = simulate(
        life, 5200.0, value.model_times, 12_544.0, 600.0, 0.7, 20_000, 90
    )
    total = value.total
    for got, runs in (
        (total["failures_with"], failures),
        (total["found"], found.sum(axis=1)),
    ):
        error = runs.std() / math.sqrt(runs.size)
        assert got == pytest.approx(runs.mean(), abs=4 * error)
    simulated = (
        ROUND_COST * total["count"]
        + FOUND * found.sum(axis=1).mean()
        + FAILED * failures.mean()
    )
    spread = math.sqrt(
        np.var(FOUND * found.sum(axis=1) + FAILED * failures) / failures.size
    )
    assert total["with_task"] == pytest.approx(
        simulated, abs=4 * spread + value.precision
    )
    assert total["failures_without"] == pytest.approx(
        float(bearing(life).failures(12_544.0, age=5200.0).expected_failures),
        rel=1e-12,
    )


def test_no_rounds_and_no_warning_are_run_to_failure():
    part = bearing(surv.Weibull.from_params([9000.0, 2.5]))
    times = np.array([1000.0, 4000.0, 12_000.0])
    expected = part.failures(times, age=5200.0).expected_failures
    # Within the tolerance, 1e-6 of the window's failures, and the run to
    # failure's own grid's error.
    close = 1e-6 * expected[-1] + part._failures_error(12_000.0, 5200.0)
    none = _inspected(
        part.reliability, 5200.0, np.array([]), 12_000.0, 600.0, 0.7
    )
    assert none.failures(times) == pytest.approx(expected, abs=close)
    rounds = np.arange(100.0, 12_000.0, 350.0)
    brief = _inspected(part.reliability, 5200.0, rounds, 12_000.0, 1e-6, 0.7)
    assert brief.failures(times) == pytest.approx(expected, abs=close)
    assert brief.found.sum() < 1e-8


def erlang_failures(t, scale):
    """The expected failures by ``t`` of parts whose lives have two stages,
    each exponential of mean ``scale``, a new one put in at each failure: the
    renewal function in closed form."""
    x = np.asarray(t, float) / scale
    return 0.5 * x + 0.25 * np.expm1(-2.0 * x)


def test_the_failures_by_any_time_before_the_first_round():
    """Run to failure's, in closed form, wherever a period ends between the
    grid's points (it was up to 2e-5 of a failure off, a line drawn across
    the cell)."""
    life = surv.Gamma.from_params([2.0, 1 / 500.0])
    rounds = np.array([1000.0, 1400.0, 2900.0])
    solved = _inspected(life, 0.0, rounds, 3000.0, 150.0, 0.7)
    ends = np.random.default_rng(1).uniform(0.0, 1000.0, 200)
    right = erlang_failures(ends, 500.0)
    assert solved.failures(ends) == pytest.approx(right, rel=1e-9, abs=1e-9)


def test_a_month_before_the_first_round_is_worth_nothing(pump):
    """A round cannot change what fails before it: the month's failures are
    the same with the task and without it."""
    value = task_value(
        Task(
            "round", every=Recurrence.yearly(month=4, day=5), cost=ROUND_COST
        ),
        Inspects(
            bearing(surv.Weibull.from_params([9000.0, 2.5])),
            pf_interval=PF,
            detection_probability=P,
        ),
        pump,
        unit="hours",
        age=3000.0,
    )
    first = sum(end <= datetime(2027, 4, 5) for end in value.ends)
    failed = value.failures_without[:first]
    assert failed.min() > 0.003
    assert value.failures_with[:first] == pytest.approx(failed, rel=1e-7)
    assert value.value[:first] == pytest.approx(0.0, abs=1e-5)


def test_a_tiny_chance_keeps_its_digits():
    """A lognormal part hardly fails early in its life: by the first round
    but one in 26 million million, in closed form (one less its survival
    was 4% off)."""
    life = surv.LogNormal.from_params([-3.7247, 0.19276])
    solved = _inspected(life, 0.0, np.array([0.006, 0.11]), 0.17, 0.0006, 1.0)
    ends = np.array([0.0045, 0.005, 0.0057])
    right = ndtr((np.log(ends) + 3.7247) / 0.19276)
    assert right[-1] == pytest.approx(3.9e-14, rel=0.1)
    assert solved.failures(ends) == pytest.approx(right, rel=1e-9, abs=0.0)


@pytest.mark.parametrize("shape", [0.41, 0.6])
def test_parts_that_often_fail_soon(shape):
    """Many of the parts put in fail within the grid's first step after it,
    and what replaces them within the same. The failures in each of 19
    periods before the first round are run to failure's, by its series in
    powers of the time."""
    mp = pytest.importorskip("mpmath").mp
    ends = np.arange(1, 20) / 19.5
    life = surv.Weibull.from_params([1.0, shape])
    solved = _inspected(life, 0.0, np.array([1.0]), 2.0, 0.3, 0.8)
    with mp.workdps(50):
        once = [mp.gamma(1 + shape * n) / mp.factorial(n) for n in range(81)]
        each = [0]
        for n in range(1, 81):
            before = sum(once[j] * each[n - j] for j in range(1, n))
            each.append(once[n] - before)
        right = [
            float(
                -sum(
                    each[n] * (-(mp.mpf(t) ** shape)) ** n
                    # (Its sign goes with n, its size as a power of t.)
                    / mp.gamma(1 + shape * n)
                    for n in range(1, 81)
                )
            )
            for t in ends
        ]
    got = np.diff(solved.failures(ends), prepend=0.0)
    assert got == pytest.approx(np.diff(right, prepend=0.0), rel=1e-5)


@pytest.mark.parametrize(
    "scale, offset, rounds",
    [
        (1.24698535, 20.0, [41.07736479, 105.3978106]),
        (9.38, 40.0, [81.0, 120.0]),
    ],
)
def test_the_failures_to_any_time_are_within_a_period_s_error(
    scale, offset, rounds
):
    """Lives that cannot fail before an offset, with a density infinite
    at it (#681). Before the first inspection the expected failures are the
    first part's and the second's, a convolution (a third cannot have failed
    yet). Just after twice the offset, where the second starts to fail, they
    were 0.05 and 0.01 out while the grid's cells there were even; now they
    are as close as the window's."""
    life = surv.Weibull.from_params([scale, 0.3], gamma=offset)
    solved = _inspected(
        life, 0.0, np.array(rounds), 150.0, 28.370241381320632, 0.38877197
    )

    def failed(t):
        return -np.expm1(-((np.maximum(t - offset, 0.0) / scale) ** 0.3))

    def expected(t):
        most = float(failed(t - offset))  # the first failed by t - offset
        if most == 0.0:
            return float(failed(t))
        # Over the first's chance of having failed, from the end where the
        # second has just been put in and may not have failed.
        cuts = most * np.array([0.0, 1e-9, 1e-6, 1e-4, 0.01, 0.1, 0.5, 1.0])
        second = sum(
            quad(
                lambda v: float(
                    failed(
                        t - offset - scale * (-np.log1p(v - most)) ** (1 / 0.3)
                    )
                ),
                a,
                b,
                epsabs=1e-9,
            )[0]
            for a, b in zip(cuts[:-1], cuts[1:])
        )
        return float(failed(t)) + second

    after = np.geomspace(1e-4, 1.0, 25)
    times = np.r_[offset + after, 2 * offset + after]
    off = np.abs(solved.failures(times) - [expected(t) for t in times])
    assert off.max() <= solved.failures_error <= solved.period_error
    assert solved.failures_error < 5e-4


def test_the_failures_by_any_time_are_as_close_as_the_window_s():
    # A bearing 9,000 h old, looked at every month for three years: the
    # two grids are 2e-9 of a failure apart at the end, and the failures by
    # any time closer than that to a finer grid's (they were 4e-6 out).
    life = surv.Weibull.from_params([24_000.0, 2.6])
    rounds = np.arange(1, 37) * 730.0
    args = (life, 9000.0, rounds, 26_280.0, 900.0, 0.8)
    solved, finer = _inspected(*args), _inspected(*args, tolerance=1e-12)
    assert finer.fine.edges.size > 4 * solved.fine.edges.size
    times = np.linspace(0.0, 26_280.0, 3001)
    off = np.ptp(solved.failures(times) - finer.failures(times))
    assert off < 1e-9
    assert off <= solved.failures_error <= solved.period_error


def test_each_month_is_within_its_own_precision(pump, monkeypatch):
    # A wearing bearing by the month, against the same worked out as far
    # as the work limit goes: the months are further out than the whole.
    from repyability.maintenance import _inspection_window as window

    does = Inspects(
        bearing(surv.Weibull.from_params([9000.0, 2.5])),
        pf_interval=PF,
        detection_probability=P,
    )

    def worked():
        return task_value(
            vibration_round(), does, pump, unit="hours", discount=0.07
        )

    value = worked()
    monkeypatch.setattr(
        window, "_inspected", partial(_inspected, tolerance=1e-12)
    )
    finer = worked()
    off = np.abs(value.value - finer.value).max()
    assert off <= value.period_precision + finer.period_precision
    assert abs(value.total["value"] - finer.total["value"]) <= value.precision
    assert value.period_precision > value.precision
    assert value.to_dict()["period_precision"] == value.period_precision


def test_a_round_at_the_start_can_find_the_warning():
    # The part in at the start, 5,200 h old: a round then finds its
    # warning if it fails within 600 h, with chance 0.7.
    life = surv.Weibull.from_params([9000.0, 2.5])
    solved = _inspected(life, 5200.0, np.array([0.0]), 1000.0, 600.0, 0.7)
    left = float(life.sf(5800.0) / life.sf(5200.0))
    assert solved.found[0] == pytest.approx(0.7 * (1 - left), rel=1e-12)


def test_rounds_while_the_pump_stands_are_one_inspection(pump):
    # Saturday and Sunday rounds are at one time on the pump's clock: each
    # costs, and the Saturday one finds what there is to find.
    weekend = Task(
        "weekend round",
        every=Recurrence.weekly(weekdays=["Sat", "Sun"]),
        cost=ROUND_COST,
    )
    saturday = Task(
        "saturday round",
        every=Recurrence.weekly(weekdays=["Sat"]),
        cost=ROUND_COST,
    )
    does = Inspects(bearing(), pf_interval=PF, detection_probability=P)
    both = task_value(weekend, does, pump, unit="hours")
    one = task_value(saturday, does, pump, unit="hours")
    assert both.total["count"] == 2 * one.total["count"]
    assert both.total["found"] == pytest.approx(one.total["found"], rel=1e-12)
    assert both.total["with_task"] - one.total["with_task"] == pytest.approx(
        ROUND_COST * one.total["count"], rel=1e-12
    )


def test_periods_add_up_and_the_result_goes_through_json(pump):
    value = task_value(
        vibration_round(),
        Inspects(bearing(), pf_interval=PF, detection_probability=P),
        pump,
        unit="hours",
        discount=0.07,
        period="quarter",
    )
    for key in ("with_task", "without_task", "value", "found"):
        assert float(np.sum(getattr(value, key))) == pytest.approx(
            value.total[key], rel=1e-12
        )
    assert value.unavailability_with is None
    json.dumps(value.to_dict())


def test_the_unit_of_time_does_not_matter():
    # The same bearing in minutes: the same value.
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    usage = plan.forecast("2026-11-16", "2027-11-16", readings={"hours": 0})
    hours = task_value(
        vibration_round(),
        Inspects(bearing(), pf_interval=PF, detection_probability=P),
        usage,
        unit="hours",
        discount=0.07,
    )
    minutes = task_value(
        vibration_round(),
        Inspects(
            bearing(surv.Exponential.from_params([LAM / 60.0])),
            pf_interval=PF * 60.0,
            detection_probability=P,
        ),
        usage,
        unit="minutes",
        discount=0.07,
    )
    days = task_value(
        vibration_round(),
        Inspects(
            bearing(surv.Exponential.from_params([LAM * 24.0])),
            pf_interval=PF / 24.0,
            detection_probability=P,
        ),
        usage,
        unit="days",
        discount=0.07,
    )
    for key in ("with_task", "without_task", "found", "failures_with"):
        assert minutes.total[key] == pytest.approx(hours.total[key], rel=1e-6)
        assert days.total[key] == pytest.approx(hours.total[key], rel=1e-6)


@pytest.mark.parametrize("scale", [1.0, 3.0, 7.3, 10.0, 1e-3])
def test_a_round_plus_the_warning_is_a_cell_s_edge_exactly(scale):
    # A cell cut at a round plus the P-F interval meets that round
    # whatever the rounding of the times (b - X may miss it by a bit):
    # the same answer at every scale.
    life = surv.Weibull.from_params([2.0 * scale, 3.0])
    rounds = np.array([0.1, 0.3, 0.7, 0.9, 1.3, 1.7, 2.1, 2.3, 2.9])
    solved = _inspected(
        life, 0.5 * scale, rounds * scale, 3.0 * scale, 0.2 * scale, 0.5
    )
    assert solved.failures(np.array([3.0 * scale]))[0] == pytest.approx(
        1.1052722254861, rel=1e-9
    )
    assert solved.found.sum() == pytest.approx(0.4491204132730, rel=1e-9)
    assert solved.failures_error < 1e-6


def test_refusals(pump):
    does = Inspects(bearing(), pf_interval=PF)
    with pytest.raises(ValueError, match="what one inspection costs"):
        task_value(vibration_round(cost=None), does, pump)
    with pytest.raises(TypeError, match="NonRepairable"):
        Inspects(surv.Exponential.from_params([LAM]), pf_interval=PF)
    with pytest.raises(TypeError, match="pf_interval"):
        Inspects(bearing())
    with pytest.raises(
        ValueError, match="pf_interval must be a finite number"
    ):
        Inspects(bearing(), pf_interval=0.0)
    with pytest.raises(ValueError, match="detection_probability"):
        Inspects(bearing(), pf_interval=PF, detection_probability=0.0)
    with pytest.raises(ValueError, match="detection_probability"):
        Inspects(bearing(), pf_interval=PF, detection_probability=1.5)
    with pytest.raises(ValueError, match="found_cost must be a finite number"):
        Inspects(bearing(), pf_interval=PF, found_cost=-1.0)
    with pytest.raises(NotImplementedError, match="at most 2000"):
        _inspected(
            surv.Exponential.from_params([LAM]),
            0.0,
            np.arange(2001.0),
            3000.0,
            PF,
            P,
        )
    with pytest.raises(ValueError, match="time_to_replace"):
        Inspects(
            NonRepairable(
                surv.Exponential.from_params([LAM]),
                surv.Exponential.from_params([1.0]),
                unplanned_cost=1.0,
            ),
            pf_interval=PF,
        )
    unpriced = Inspects(bearing(unplanned_cost=None), pf_interval=PF)
    with pytest.raises(ValueError, match="unplanned_cost"):
        task_value(vibration_round(), unpriced, pump)
    no_plan = NonRepairable(
        surv.Exponential.from_params([LAM]), unplanned_cost=FAILED
    )
    with pytest.raises(ValueError, match="found_cost="):
        task_value(vibration_round(), Inspects(no_plan, pf_interval=PF), pump)
    priced = task_value(
        vibration_round(),
        Inspects(no_plan, pf_interval=PF, found_cost=FOUND),
        pump,
        unit="hours",
    )
    assert priced.total["with_task"] == pytest.approx(
        task_value(vibration_round(), does, pump, unit="hours").total[
            "with_task"
        ]
    )


def test_a_part_that_can_be_dead_on_arrival(pump):
    # Each part that works comes after f0 / (1 - f0) that do not: those after
    # a failure are counted with it, and those put in on a warning, or at the
    # start, at that instant.
    window, rounds, runs = 4380.0, np.arange(300.0, 4300.0, 365.0), 4000
    life = surv.Weibull.from_params([1500.0, 2.5], f0=0.3)
    some = _inspected(life, 0.0, rounds, window, PF, P)
    works = surv.Weibull.from_params([1500.0, 2.5])
    each = _inspected(works, 0.0, rounds, window, PF, P)
    failures, found = float(each.failures(np.array([window]))[0]), each.found
    assert float(some.failures(np.array([window]))[0]) == pytest.approx(
        failures / 0.7, rel=1e-9
    )
    np.testing.assert_allclose(some.found, found, rtol=1e-9)
    # (The part in at the start works, as ``simulate`` has it.)
    failures += 0.3 / 0.7 * (failures + found.sum())
    drawn, finds = simulate(life, 0.0, rounds, window, PF, P, runs, seed=90)
    error = drawn.std(ddof=1) / math.sqrt(runs)
    assert abs(drawn.mean() - failures) < 4.0 * error
    error = finds.std(axis=0, ddof=1) / math.sqrt(runs)
    assert np.all(np.abs(finds.mean(axis=0) - found) < 4.0 * error)


def test_rounds_within_the_warning_count_in_the_work_and_are_refused():
    # 1,000 rounds 10 apart with a warning 1e5 long: each round's finds
    # are summed over every round before it, some 1.7e9 survival values
    # on the first two grids alone: refused at once, saying what to
    # shorten (it took 155 s).
    from time import perf_counter

    life = surv.Weibull.from_params([1000.0, 2.0])
    rounds = np.arange(1, 1001) * 10.0
    started = perf_counter()
    with pytest.raises(NotImplementedError, match="forecast end.*every"):
        _inspected(life, 0.0, rounds, 10_010.0, 1e5, 0.3)
    assert perf_counter() - started < 2.0


def test_the_work_counts_the_ages_asked_about(monkeypatch):
    # _work is the count of the ages a pass asks a life's chances at, on
    # grids with rounds within X of each other and without.
    from repyability.maintenance import _inspection_window as window

    life = surv.Weibull.from_params([10.0, 2.0])
    for rounds, pf in (
        (np.array([1.0, 2.0, 2.5, 4.0]), 1.5),
        (np.array([0.0, 3.0]), 0.5),
    ):
        asked = []

        class Counted(window._Chances):
            def by(self, at, s):
                asked.append(np.size(at - s))
                return super().by(at, s)

            def fails_at_once(self, length):
                asked.append(np.size(length))
                return super().fails_at_once(length)

            def lasts(self, ages):
                asked.append(np.size(ages))
                return super().lasts(ages)

        cuts, counts = window._cuts(rounds, 5.0, pf)
        edges = window._edges(cuts, counts)
        with monkeypatch.context() as patched:
            patched.setattr(window, "_Chances", Counted)
            window._solve(life, 1.0, rounds, 5.0, pf, 0.4, edges)
        assert sum(asked) == window._work(edges, rounds, pf)


def test_the_shared_grid_driver_changes_no_number():
    # The two grids and Richardson's step, now _two_grids' for both
    # dated models: dev's numbers before it (at ab739c0).
    from repyability import failure_finding_window

    life = surv.Weibull.from_params([2.0, 3.0])
    rounds = np.array([0.1, 0.3, 0.7, 0.9, 1.3, 1.7, 2.1, 2.3, 2.9])
    solved = _inspected(life, 0.5, rounds, 3.0, 0.2, 0.6)
    assert solved.failures(np.array([3.0]))[0] == as_recorded(
        1.0237297861617813
    )
    assert solved.found.tolist() == as_recorded(
        [
            0.021560925111253588,
            0.034010339273074765,
            0.06022145071565373,
            0.07074443392336738,
            0.0803575624080627,
            0.07544323594571763,
            0.06672348067127727,
            0.06441276919155667,
            0.0667238332025892,
        ]
    )
    tested = failure_finding_window(
        NonRepairable(surv.Weibull.from_params([10.0, 2.2])),
        [0.5, 1.0, 2.0, 2.2],
        3.0,
        age=4.0,
        test_cost=200.0,
        repair_cost=1500.0,
        demand_rate=0.5,
        consequence_cost=50_000.0,
        discount_rate=0.07,
    )
    assert tested.present_value == as_recorded(2976.7111829310948)
    assert tested.found_at_tests.tolist() == as_recorded(
        [
            0.03425821059013275,
            0.037568817894160667,
            0.0746954617266687,
            0.019211022910390858,
        ]
    )


def test_the_halving_stops_where_it_always_has(monkeypatch):
    # Stopped by the work limit, not the tolerance (a limit of 8e4 here,
    # between the next grid's cells measure, 7e4, which goes on, and its
    # counted work, 8.6e4, which would have stopped a grid sooner): the
    # same grid, and the same numbers, as before the work was
    # counted (dev at ab739c0, with the same limit), the work count being
    # the refusal's alone.
    from repyability.maintenance import _two_grids

    monkeypatch.setattr(_two_grids, "WORK", 8e4)
    life = surv.Weibull.from_params([100.0, 1.5])
    rounds = np.arange(1, 31) * 10.0
    solved = _inspected(life, 0.0, rounds, 310.0, 25.0, 0.6)
    assert solved.fine.edges.size == 249
    assert solved.failures_error > 1e-6 * 0.6128618084352342  # short of it
    assert solved.failures(np.array([310.0]))[0] == as_recorded(
        0.6128618084352342
    )
    assert solved.found.tolist() == as_recorded(
        [
            0.09609837619092554,
            0.08163086802817476,
            0.08495545075883754,
            0.09097886391567106,
            0.09588551916548148,
            0.09968540723771324,
            0.10257779752619059,
            0.10475184737379734,
            0.10636293000328528,
            0.1075372533685263,
            0.10837680200896009,
            0.10896335079360787,
            0.10936178058752444,
            0.10962291592488578,
            0.10978599355287638,
            0.10988081280470241,
            0.10992959469146461,
            0.1099485692143463,
            0.1099493102159671,
            0.10993983932612977,
            0.10992552291171863,
            0.10990978742817112,
            0.10989467889929883,
            0.10988129148376734,
            0.10987008844037625,
            0.10986113655159248,
            0.10985427246844014,
            0.10984921672462857,
            0.10984564850866507,
            0.10984325180370422,
        ]
    )


@pytest.mark.parametrize("block", [1, 7, 10**9])
def test_the_block_of_parts_changes_no_number(monkeypatch, block):
    # The finds are summed piece by piece in order, in blocks of parts
    # sized for memory: any block gives the same numbers, to the bit.
    from repyability.maintenance import _inspection_window as window

    life = surv.Weibull.from_params([100.0, 1.5])
    rounds = np.arange(1, 31) * 10.0
    default = _inspected(life, 0.0, rounds, 310.0, 25.0, 0.6)
    monkeypatch.setattr(window, "_BLOCK", block)
    blocked = _inspected(life, 0.0, rounds, 310.0, 25.0, 0.6)
    assert blocked.found.tolist() == default.found.tolist()
    assert (
        blocked.failures(np.array([310.0]))[0]
        == default.failures(np.array([310.0]))[0]
    )


def _inspected_cases():
    """Lives whose counts start at 0 for a while (an offset), rise
    steeply, or spread, each inspected at uneven times."""
    rounds = np.array([45.0, 57.6, 60.9, 95.9, 122.1, 148.1])
    return [
        (surv.Weibull.from_params([1.0, 1.5], gamma=30.0), rounds, 2.0),
        (surv.Weibull.from_params([100.0, 4.0]), rounds, 15.0),
        (surv.LogNormal.from_params([4.0, 0.3]), rounds, 15.0),
    ]


@pytest.mark.parametrize("case", range(3))
def test_the_counts_are_richardson_s_at_the_coarse_edges(case):
    # Richardson's step is taken where both grids have values, the
    # coarse edges, and its correction carried linearly between them.
    # No linear combination of two grids need rise: between the edges a
    # count may fall (by 7e-7 for the life with an offset), and is not
    # clipped.
    from repyability.maintenance._two_grids import extrapolated

    life, rounds, pf = _inspected_cases()[case]
    solved = _inspected(life, 0.0, rounds, 150.0, pf, 0.9)
    edges = solved.coarse.edges
    assert np.array_equal(
        solved.failures(edges),
        extrapolated(solved.fine.failures(edges), solved.coarse.failed),
    )
    times = np.unique(np.concatenate([np.linspace(0.0, 150.0, 30001), edges]))
    counts = solved.failures(times)
    assert counts[0] == 0.0
    assert np.all(counts >= 0.0)


@pytest.mark.parametrize("case", range(3))
def test_a_find_is_within_0_and_1_and_moved_within_its_precision(case):
    # Richardson's step on a find made by parts just past their life's
    # offset can go below 0 (each grid's find is at least 0): it is
    # moved up to 0, by at most (coarse - fine) / 3.
    from repyability.maintenance._two_grids import extrapolated

    life, rounds, pf = _inspected_cases()[case]
    solved = _inspected(life, 0.0, rounds, 150.0, pf, 0.9)
    fine, coarse = solved.fine.found, solved.coarse.found
    step = extrapolated(fine, coarse)
    assert np.all((solved.found >= 0.0) & (solved.found <= 1.0))
    below = step < 0.0
    assert below.any() == (case == 0)  # the life with an offset
    assert np.array_equal(solved.found[~below], step[~below])
    moved = solved.found[below] - step[below]
    assert np.all(moved <= (coarse[below] - fine[below]) / 3.0)


def test_before_the_first_round_the_counts_are_the_life_s_own():
    # A life of offset 30: no new part fails before 60, and none is found
    # before the round at 45, so up to 45 the expected failures are the
    # first part's, F(t), which each grid has exactly at its edges. The
    # count at every edge of the finer grid is F (Richardson's step taken
    # at the coarse edges alone; it was 6e-4 off, at the fine edges
    # between, as the coarse grid's line was taken there).
    life, rounds, pf = _inspected_cases()[0]
    solved = _inspected(life, 0.0, rounds, 150.0, pf, 0.9)
    edges = solved.fine.edges[solved.fine.edges <= 45.0]
    np.testing.assert_allclose(
        solved.failures(edges), life.ff(edges), rtol=0.0, atol=1e-14
    )


def test_a_life_that_says_minus_0_where_nothing_has_failed():
    """A chance of 0 may come as minus 0, as a joint model's does (it is minus
    ``expm1`` of 0), at some ages and not at others: it is no part that is
    certain to fail."""
    from repyability.maintenance import _inspection_window as window

    life = surv.Weibull.from_params([10.0, 2.0], gamma=3.0)

    def ff(ages):
        failed = life.ff(ages)
        return np.where((failed == 0.0) & (ages > 0.0), -0.0, failed)

    rounds = np.array([2.0, 4.0, 9.0])
    cuts, counts = window._cuts(rounds, 12.0, 1.5)
    edges = window._edges(cuts, counts)
    asked = 0.0, rounds, 12.0, 1.5, 0.8, edges
    minus = window._solve(SimpleNamespace(sf=life.sf, ff=ff), *asked)
    np.testing.assert_array_equal(
        minus.failed, window._solve(life, *asked).failed
    )


def test_a_forecast_with_no_inspection_in_it():
    """The task's first date is after the forecast: the part runs to failure
    with it or without, so it is worth nothing, to the last bit. (The two
    sides were worked out apart, the one on a grid of 4,800 cells.)"""
    days = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
        "2026-11-16", "2027-02-16"
    )
    later = Task(
        "vibration round",
        every=Recurrence.every(30, "days", "2027-03-01"),
        cost=ROUND_COST,
    )
    life = surv.Gamma.from_params([0.4, 0.002])
    does = Inspects(bearing(life), pf_interval=PF, detection_probability=P)
    value = task_value(later, does, days, unit="hours", discount=0.07)
    assert value.total["count"] == 0 and value.total["found"] == 0.0
    assert value.total["without_task"] > 0.0
    np.testing.assert_array_equal(value.with_task, value.without_task)
    np.testing.assert_array_equal(value.value, 0.0)
