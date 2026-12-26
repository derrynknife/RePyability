"""How many failures, and how many changes on a warning, an inspected part
has in each month, and how sure that is (UC-104 of
``repyability/schedule/README.md``): ``failures_by_period`` with
``Inspects`` and a task, and in model time ``InspectionRounds``.

Checked against an exponential part's closed form, month by month;
against a wearing part's integrals over its failure times; against
simulations of the plan written out here; and against ``task_value``'s
expected numbers and present values, worked out by another route.
"""

import json
import math
from datetime import date, datetime, timedelta

import numpy as np
import pytest
import surpyval as surv
from scipy.integrate import quad

from repyability import InspectionRounds, NonRepairable
from repyability.schedule import (
    DutyPlan,
    Finds,
    Inspects,
    Recurrence,
    Shifts,
    Task,
    Usage,
    failures_by_period,
    task_value,
)

LAM, PF, P = 1e-4, 240.0, 0.8
FOUND, FAILED = 2_000.0, 12_000.0
START, END = date(2026, 11, 16), date(2029, 11, 16)


def bearing(life=None, **costs):
    costs.setdefault("planned_cost", FOUND)
    costs.setdefault("unplanned_cost", FAILED)
    life = surv.Exponential.from_params([LAM]) if life is None else life
    return NonRepairable(life, **costs)


def inspected(part=None, **how):
    how = {"pf_interval": PF, "detection_probability": P, **how}
    return Inspects(bearing() if part is None else part, **how)


def vibration_round(rule=None, **options):
    rule = rule or Recurrence.monthly(weekday="Mon", nth=1)
    return Task("vibration round", every=rule, **options)


@pytest.fixture(scope="module")
def pump():
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    return plan.forecast(START.isoformat(), END.isoformat())


def same_size(*tables):
    """Tables of chances, padded with zeros to one shape."""
    rows = max(t.shape[0] for t in tables)
    columns = max(t.shape[1] for t in tables)
    out = np.zeros((len(tables), rows, columns))
    for one, t in zip(out, tables):
        one[: t.shape[0], : t.shape[1]] = t
    return out


def assert_same(got, by_hand, atol):
    got, by_hand = same_size(got, by_hand)
    np.testing.assert_allclose(got, by_hand, rtol=0, atol=atol)


# -- by hand ------------------------------------------------------------------


def poisson(mean, n=16):
    k = np.arange(n)
    logs = np.array([math.lgamma(i + 1.0) for i in k])
    return np.exp(k * math.log(mean) - mean - logs) if mean else 1.0 * (k == 0)


def after_a_round(u):
    """The chance of each number of failures (rows) and changes (columns)
    from a round to ``u`` hours after it, before the next: an exponential
    life starts afresh at each, every gap at least the P-F interval."""
    shows = -math.expm1(-LAM * PF)
    out = np.zeros((16, 2))
    out[:, 1] = P * shows * poisson(LAM * u)
    if u >= PF:
        # The first failure within the P-F interval: a warning the round
        # met, missed or it was changed.
        later = math.exp(-LAM * PF) * poisson(LAM * (u - PF))
        out[:, 0] = poisson(LAM * u) - P * (poisson(LAM * u) - later)
    else:
        out[:, 0] = (1.0 - P) * poisson(LAM * u)
        out[0, 0] += P * math.exp(-LAM * PF)
    return out


def together(a, b):
    """Two independent stretches' numbers added up."""
    out = np.zeros((a.shape[0], a.shape[1] + b.shape[1] - 1))
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            out[i:, j : j + b.shape[1]] += a[i, j] * b[: b.shape[0] - i]
    return out


def months_by_hand():
    """Each month's table, and the three years'."""

    def hours(a, b):
        return 16.0 * float(np.busday_count(a, b))

    firsts = [
        date(y, m, 1)
        for y in range(2026, 2030)
        for m in range(1, 13)
        if START < date(y, m, 1) < END
    ]
    months, whole = [], np.eye(16, 1)
    for a, b in zip([START, *firsts], [*firsts, END]):
        monday = a.replace(day=1)
        monday += timedelta(days=-monday.weekday() % 7)
        if monday >= a:  # the round is in the month (not in November 2026)
            table = together(
                poisson(LAM * hours(a, monday))[:, None],
                after_a_round(hours(monday, b)),
            )
        else:
            table = poisson(LAM * hours(a, b))[:, None]
        months.append(table)
        whole = together(whole, table)
    return months, whole


def test_uc104_the_round_s_changes_and_failures(pump):
    got = failures_by_period(inspected(), pump, task=vibration_round())
    assert (got.policy, got.method) == ("on condition", "numerical")
    months, whole = months_by_hand()
    assert len(got.starts) == len(months) == 37
    failures = np.array([t.sum(axis=1) for t in months])
    changes = [t.sum(axis=0) for t in months]
    count = np.arange(16)
    np.testing.assert_allclose(
        got.expected_failures, failures @ count, atol=1e-9
    )
    np.testing.assert_allclose(
        got.expected_planned,
        [np.arange(len(c)) @ c for c in changes],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        got.probability_in_period, 1.0 - failures[:, 0], atol=1e-9
    )
    # A failure by each month's end: the months are independent.
    np.testing.assert_allclose(
        got.probability, 1.0 - np.cumprod(failures[:, 0]), atol=1e-9
    )
    # The use case's own numbers: December 2026, then the three years.
    assert got.starts[1] == datetime(2026, 12, 1)
    assert got.expected_planned[1] == pytest.approx(0.018971, abs=5e-7)
    assert got.expected_failures[1] == pytest.approx(0.018055, abs=5e-7)
    assert got.probability_in_period[1] == pytest.approx(0.0178, abs=5e-5)
    total = got.total
    assert total["expected_planned"] == pytest.approx(0.68297, abs=5e-6)
    assert total["expected_failures"] == pytest.approx(0.58709, abs=5e-6)
    assert total["expected_cost"] == pytest.approx(8_411.01, abs=0.01)
    np.testing.assert_allclose(
        total["planned_probabilities"][:3], [0.5018, 0.3493, 0.1182], atol=5e-5
    )
    np.testing.assert_allclose(
        total["failure_probabilities"][:3], [0.5569, 0.3250, 0.0958], atol=5e-5
    )
    np.testing.assert_allclose(
        total["replacement_probabilities"][:3],
        [sum(whole[i, n - i] for i in range(n + 1)) for n in range(3)],
        atol=1e-9,
    )
    assert (total["planned_low"], total["planned_high"]) == (0.0, 2.0)
    assert (total["failures_low"], total["failures_high"]) == (0.0, 2.0)
    in_all = (total["replacements_low"], total["replacements_high"])
    assert in_all == (0.0, 3.0)
    assert (total["cost_low"], total["cost_high"]) == (0.0, 26_000.0)
    assert np.all(got.replacements_high == 0.0)  # a month with one is 1 in 27
    assert "work_by_period" in " ".join(got.notes)
    json.dumps(got.to_dict())


def test_every_month_s_chances_against_the_closed_form(pump):
    # The same months in model time: the chance of every pair of numbers.
    task, months = vibration_round(), months_by_hand()
    worth = task_value(
        Task("round", every=task.every, cost=0.0), inspected(), pump
    )
    rounds = InspectionRounds(
        worth.model_times, pf_interval=PF, detection_probability=P
    )
    ends = 16.0 * np.cumsum(
        [
            np.busday_count(a.date(), b.date())
            for a, b in zip(worth.starts, worth.ends)
        ]
    )
    windows = bearing().cost_by_window(ends, rounds=rounds)
    assert windows.policy == "on condition"
    for w, by_hand in zip(windows.windows, months[0]):
        assert_same(w.probabilities, by_hand, 1e-9)
    assert_same(windows.total.probabilities, months[1], 1e-9)
    assert windows.precision < 1e-6
    # One window of the three years is the whole of them.
    one = bearing().cost_distribution(ends[-1], rounds=rounds)
    assert_same(one.probabilities, months[1], 1e-9)
    assert one.planned_cost == FOUND and one.every is None


# -- a wearing part -----------------------------------------------------------


def life_of(scale, shape):
    return lambda t: np.exp(-((np.maximum(t, 0.0) / scale) ** shape))


def test_two_rounds_by_quadrature():
    # A part 700 h old, two rounds 150 h apart and a warning of 200 h, by
    # integrals over the one failure there is.
    scale, shape, age = 1_000.0, 2.5, 700.0
    pf, p, q = 200.0, 0.7, 0.3
    rounds, window = [100.0, 250.0], 500.0
    R = life_of(scale, shape)

    def missed(put_in, fails):
        """The chance no round finds a part that fails at ``fails``."""
        met = [t for t in rounds if put_in < t and fails - pf <= t < fails]
        return q ** len(met)

    def chance(put_in, a, b, old=0.0):
        """Of failing in ``(a, b]``, its warning missed, from ``put_in``."""
        cuts = [a, *(t for r in rounds for t in (r, r + pf) if a < t < b), b]
        return sum(
            missed(put_in, 0.5 * (x + y))
            * (R(x - put_in + old) - R(y - put_in + old))
            for x, y in zip(sorted(cuts), sorted(cuts)[1:])
        ) / R(old)

    def nothing(put_in, old=0.0):
        """Neither failing nor found by the window's end."""
        return chance(put_in, window, 1e6, old)

    def found(k, put_in, old=0.0):
        """Found at round ``k``: neither before nor at an earlier one."""
        t = rounds[k]
        if put_in >= t:
            return 0.0
        # Failing in (t, t + pf], a warning that shows at round k; the
        # earlier rounds it shows at missed it.
        cuts = sorted({t, t + pf, *(r + pf for r in rounds[:k] if r > put_in)})
        cuts = [x for x in cuts if t <= x <= t + pf]
        total = 0.0
        for x, y in zip(cuts, cuts[1:]):
            middle = 0.5 * (x + y)
            met = [r for r in rounds[:k] if put_in < r and middle - pf <= r]
            total += q ** len(met) * (
                R(x - put_in + old) - R(y - put_in + old)
            )
        return p * total / R(old)

    def density(s, put_in, old=0.0):
        t = s - put_in + old
        rate = shape / scale * (t / scale) ** (shape - 1.0)
        return rate * R(t) / R(old) * missed(put_in, s)

    def over(put_in, old, then):
        """A failure at ``s``, from ``put_in``, and ``then(s)`` after."""
        points = [t for r in rounds for t in (r, r + pf)] + [window - pf]
        points = sorted({t for t in points if put_in < t < window})
        edges = [max(put_in, 0.0), *(t for t in points if t > 0.0), window]
        return sum(
            quad(
                lambda s: density(s, put_in, old) * then(s),
                a,
                b,
                epsabs=1e-13,
            )[0]
            for a, b in zip(edges, edges[1:])
        )

    by_hand = {
        (0, 0): nothing(0.0, age),
        (0, 1): sum(found(k, 0.0, age) * nothing(rounds[k]) for k in range(2)),
        (0, 2): found(0, 0.0, age) * found(1, rounds[0]) * nothing(rounds[1]),
        (1, 0): over(0.0, age, nothing),
        (1, 1): sum(
            over(0.0, age, lambda s: found(k, s) * nothing(rounds[k]))
            + found(k, 0.0, age) * over(rounds[k], 0.0, nothing)
            for k in range(2)
        ),
    }
    part = bearing(surv.Weibull.from_params([scale, shape]))
    got = part.cost_distribution(
        window,
        age=age,
        rounds=InspectionRounds(
            rounds, pf_interval=pf, detection_probability=p
        ),
    )
    for (failures, changes), chance_of in by_hand.items():
        assert got.probabilities[failures, changes] == pytest.approx(
            chance_of, abs=2e-7
        )
    # The rest is two failures or more: each in the table.
    rest = 1.0 - sum(by_hand.values())
    assert got.failure_probabilities[2:].sum() + got.probabilities[
        1, 2
    ] == pytest.approx(rest, abs=1e-6)


def play(life, age, rounds, pf, p, window, runs, seed):
    """The plan itself, simulated: ``(run, time, found)`` of every
    renewal in the window. ``life`` gives a failure time from an
    exponential one."""
    rng = np.random.default_rng(seed)
    reached = life[1](age)
    fails = life[0](reached + rng.exponential(size=runs)) - age
    put_in = np.full(runs, -np.inf)
    run = np.arange(runs)
    events = []
    while run.size:
        ends = fails.copy()
        found = np.zeros(run.size, dtype=bool)
        for t in rounds:
            shows = ~found & (put_in < t) & (fails - pf <= t) & (t < fails)
            finds = shows & (rng.random(run.size) < p)
            ends[finds] = t
            found |= finds
        inside = ends < window
        run, put_in = run[inside], ends[inside]
        events.append((run, put_in, found[inside]))
        fails = put_in + life[0](rng.exponential(size=run.size))
    return [np.concatenate(x) for x in zip(*events)]


def counted(events, a, b, runs):
    """The share of the runs with each pair of numbers in ``[a, b)``."""
    run, at, found = events
    inside = (at >= a) & (at < b)
    failures = np.bincount(run[inside & ~found], minlength=runs)
    changes = np.bincount(run[inside & found], minlength=runs)
    out = np.zeros((failures.max() + 1, changes.max() + 1))
    np.add.at(out, (failures, changes), 1.0 / runs)
    return out


@pytest.mark.parametrize(
    "scale, shape, age, pf, p, every, window",
    [
        # Rounds closer than the warning is long, from part-worn; a warning
        # longer than most lives (it shows from new); a life that wears in.
        (1_500.0, 3.0, 900.0, 230.0, 0.6, 100.0, 1_250.0),
        (300.0, 2.0, 100.0, 250.0, 0.5, 90.0, 1_200.0),
        (200.0, 0.8, 0.0, 60.0, 0.7, 50.0, 500.0),
    ],
)
def test_a_wearing_bearing_against_a_simulation(
    scale, shape, age, pf, p, every, window
):
    runs = 200_000
    rounds = np.arange(0.0, window, every)
    events = play(
        (
            lambda e: scale * e ** (1.0 / shape),
            lambda t: (t / scale) ** shape,
        ),
        age,
        rounds,
        pf,
        p,
        window,
        runs,
        seed=104,
    )
    part = bearing(surv.Weibull.from_params([scale, shape]))
    how = InspectionRounds(rounds, pf_interval=pf, detection_probability=p)
    edges = np.linspace(0.0, window, 5)
    exact = part.cost_by_window(edges[1:], age=age, rounds=how)
    drawn = part.cost_by_window(
        edges[1:],
        age=age,
        rounds=how,
        method="simulate",
        mc_samples=runs,
        seed=105,
    )
    spans = [*zip(edges, edges[1:]), (0.0, window)]
    for (a, b), w, d in zip(
        spans,
        [*exact.windows, exact.total],
        [*drawn.windows, drawn.total],
    ):
        tables = same_size(
            w.probabilities, counted(events, a, b, runs), d.probabilities
        )
        chance = tables[0]
        error = np.sqrt(np.maximum(chance * (1.0 - chance), 1e-9) / runs)
        often = chance > 1e-4
        assert np.all(np.abs(tables[1] - chance)[often] < 4.5 * error[often])
        assert np.all(np.abs(tables[2] - chance)[often] < 4.5 * error[often])
    assert exact.precision < 1e-6


# -- on dates -----------------------------------------------------------------


@pytest.mark.parametrize(
    "rule",
    [
        Recurrence.monthly(weekday="Mon", nth=1),
        Recurrence.monthly(weekday="Sun", nth=-1),
        Recurrence.weekly("Wed"),
        300.0,
    ],
    ids=["first Monday", "last Sunday", "weekly", "every 300 hours"],
)
def test_the_expected_numbers_are_task_value_s(rule):
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    usage = plan.forecast("2027-01-01", "2028-07-01")
    part = bearing(surv.Weibull.from_params([4_000.0, 2.2]))
    does = inspected(part)
    task = (
        Task("round", every=Usage(rule), last_done_reading=0.0, cost=150.0)
        if isinstance(rule, float)
        else vibration_round(rule, cost=150.0)
    )
    got = failures_by_period(does, usage, "quarter", task=task, age=2_500.0)
    worth = task_value(task, does, usage, period="quarter", age=2_500.0)
    np.testing.assert_allclose(got.expected_planned, worth.found, atol=1e-6)
    np.testing.assert_allclose(
        got.expected_failures, worth.failures_with, atol=1e-6
    )
    np.testing.assert_allclose(
        got.expected_cost, worth.with_task - worth.task_cost, atol=0.02
    )
    # The chance of a failure by each end: from the counts over each span.
    how = InspectionRounds(
        worth.model_times, pf_interval=PF, detection_probability=P
    )
    for end, chance in zip(got.model_ends, got.probability):
        span = part.cost_distribution(end, age=2_500.0, rounds=how)
        assert chance == pytest.approx(
            1.0 - span.failure_probabilities[0], abs=1e-6
        )


def test_a_round_on_a_day_the_pump_stands_is_in_its_own_month():
    # Sunday 31 January 2027, from the Saturday: the pump's clock reads what
    # it reads as February starts. The part is 3,000 h old.
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    usage = plan.forecast("2027-01-30", "2027-02-08")
    part = bearing(surv.Weibull.from_params([4_000.0, 2.2]))
    got = failures_by_period(
        inspected(part),
        usage,
        task=vibration_round(Recurrence.monthly(weekday="Sun", nth=-1)),
        age=3_000.0,
    )
    R = life_of(4_000.0, 2.2)
    found = P * (R(3_000.0) - R(3_240.0)) / R(3_000.0)
    np.testing.assert_allclose(got.model_ends, [0.0, 80.0])
    np.testing.assert_allclose(got.expected_planned, [found, 0.0], rtol=1e-9)
    assert got.planned_high.tolist() == [1.0, 0.0]
    assert got.cost_high.tolist() == [FOUND, 0.0]
    assert got.expected_failures[0] == got.probability[0] == 0.0
    assert got.probability[1] > 0.0
    np.testing.assert_allclose(
        got.probability, got.probability_in_period, rtol=1e-9
    )
    # On the part's clock alone, an inspection at a window's end is in the
    # next window: it finds the part in then, this one or, where it has
    # failed since (at ``s``), the one after it.
    how = InspectionRounds([80.0], pf_interval=PF, detection_probability=P)
    clock = part.cost_by_window([80.0, 160.0], age=3_000.0, rounds=how)

    def after(s):
        rate = 2.2 / 4_000.0 * ((3_000.0 + s) / 4_000.0) ** 1.2
        return rate * R(3_000.0 + s) * (R(80.0 - s) - R(320.0 - s))

    found = P * (R(3_080.0) - R(3_320.0) + quad(after, 0.0, 80.0)[0])
    assert clock.windows[0].expected_planned == 0.0
    assert clock.windows[1].expected_planned == pytest.approx(
        found / R(3_000.0), rel=1e-6
    )


def test_a_pump_that_never_runs_is_still_inspected():
    # Shut all winter: no failure, and each round is at one time on the
    # part's clock, so the first finds what there is.
    plan = DutyPlan(
        Shifts("Mon-Fri", "06:00", "22:00"),
        outages=[("2026-11-01", "2027-06-01")],
    )
    usage = plan.forecast("2026-11-16", "2027-02-16")
    part = bearing(surv.Weibull.from_params([4_000.0, 2.2]))
    R = life_of(4_000.0, 2.2)
    found = P * (R(3_000.0) - R(3_240.0)) / R(3_000.0)
    got = failures_by_period(
        inspected(part),
        usage,
        task=vibration_round(),
        age=3_000.0,
        discount=0.07,
        seed=104,
    )
    np.testing.assert_allclose(
        got.expected_planned, [0.0, found, 0.0, 0.0], rtol=1e-9
    )
    assert np.all(got.expected_failures == 0.0)
    assert np.all(got.probability == 0.0)
    # Its change is worth less by the three weeks to Monday 7 December.
    weeks = 21.0 / 365.25
    assert got.npv == pytest.approx(FOUND * found * 1.07**-weeks, rel=1e-9)
    assert got.total["npv_high"] == pytest.approx(
        FOUND * 1.07**-weeks, rel=1e-9
    )
    worth = task_value(
        vibration_round(cost=150.0),
        inspected(part),
        usage,
        age=3_000.0,
        discount=0.07,
    )
    np.testing.assert_allclose(worth.found, got.expected_planned, rtol=1e-9)
    # The rounds' own cost is discounted too, though the pump never runs.
    days = np.array([21.0, 49.0, 77.0])
    np.testing.assert_allclose(
        worth.task_cost[1:], 150.0 * 1.07 ** (-days / 365.25), rtol=1e-9
    )
    np.testing.assert_allclose(
        worth.with_task - worth.task_cost, got.expected_npv, rtol=1e-9
    )


def test_present_values_are_task_value_s(pump):
    task, does = vibration_round(cost=150.0), inspected()
    got = failures_by_period(does, pump, task=task, discount=0.07, seed=104)
    worth = task_value(task, does, pump, discount=0.07)
    np.testing.assert_allclose(
        got.expected_npv, worth.with_task - worth.task_cost, rtol=1e-9
    )
    assert got.npv == pytest.approx(got.expected_npv.sum(), rel=1e-12)
    assert 0.0 < got.npv_precision < 1e-3 * got.npv
    assert got.total["expected_npv"] == got.npv
    # The range, against the plan simulated here: a failure's cost from the
    # hour it falls in a shift, a change's from its round's midnight.
    runs = 200_000
    clock = worth.model_times
    run, at, found = play(
        (lambda e: e / LAM, lambda t: LAM * t),
        0.0,
        clock,
        PF,
        P,
        12_544.0,
        runs,
        seed=105,
    )
    shifts, inside = np.divmod(at, 16.0)
    days = 7.0 * (shifts // 5.0) + shifts % 5.0 + (6.0 + inside) / 24.0
    midnights = np.array([(d - START).days for d in worth.dates], float)
    days[found] = midnights[np.searchsorted(clock, at[found])]
    price = np.where(found, FOUND, FAILED) * 1.07 ** (-days / 365.25)
    drawn = np.bincount(run, weights=price, minlength=runs)
    assert got.npv == pytest.approx(
        drawn.mean(), abs=4.0 * drawn.std() / math.sqrt(runs)
    )
    assert got.total["npv_low"] == np.percentile(drawn, 5.0) == 0.0
    low, high = np.percentile(drawn, [94.0, 96.0])
    assert low < got.total["npv_high"] < high
    # Half the runs of the forecast's own, seeded, repeat.
    again = failures_by_period(does, pump, task=task, discount=0.07, seed=104)
    assert again.total["npv_high"] == got.total["npv_high"]


def test_escalation_above_the_discount_grows_the_precision(pump):
    # A net rate below 0 weighs what falls late by more than 1.
    task, does = vibration_round(cost=150.0), inspected()
    money = {"discount": 0.02, "escalation": 0.08}
    got = failures_by_period(does, pump, task=task, seed=1, **money)
    worth = task_value(task, does, pump, **money)
    np.testing.assert_allclose(
        got.expected_npv, worth.with_task - worth.task_cost, rtol=1e-9
    )
    assert got.npv > got.total["expected_cost"]
    assert 0.0 < got.npv_precision <= worth.precision


# -- against the other policies -----------------------------------------------


def test_no_rounds_and_no_warning_are_run_to_failure(pump):
    part = bearing(surv.Weibull.from_params([4_000.0, 2.2]))
    alone = failures_by_period(part, pump, "quarter", age=1_000.0)
    never = vibration_round(Recurrence.monthly(day=1, anchor="2031-01-01"))
    for does, task in (
        (inspected(part), never),
        (inspected(part, pf_interval=1e-9), vibration_round()),
    ):
        got = failures_by_period(does, pump, "quarter", task=task, age=1_000.0)
        np.testing.assert_allclose(
            got.expected_failures, alone.expected_failures, atol=2e-6
        )
        np.testing.assert_allclose(
            got.probability, alone.probability, atol=1e-9
        )
        np.testing.assert_allclose(got.expected_planned, 0.0, atol=1e-9)
        np.testing.assert_array_equal(got.cost_high, alone.cost_high)
        np.testing.assert_array_equal(
            got.replacements_high, alone.failures_high
        )
    # Run to failure has no planned replacements to range over.
    assert alone.planned_low is None and alone.planned_high is None
    assert not [key for key in alone.total if "planned" in key]
    np.testing.assert_array_equal(alone.replacements_high, alone.failures_high)


def test_every_policy_gives_the_range_of_its_replacements(pump):
    part = bearing(surv.Weibull.from_params([4_000.0, 2.2]))
    policy = {"every": 1_500.0, "resets": True, "age": 400.0}
    got = failures_by_period(part, pump, "year", **policy)
    counts = part.counts_by_window(
        got.model_ends, levels=(5.0, 95.0), **policy
    )
    pairs = {
        "failures": counts.failure_percentiles,
        "planned": counts.planned_percentiles,
        "replacements": counts.replacement_percentiles,
    }
    for name, percentiles in pairs.items():
        np.testing.assert_array_equal(
            getattr(got, f"{name}_low"), percentiles[:, 0]
        )
        np.testing.assert_array_equal(
            getattr(got, f"{name}_high"), percentiles[:, 1]
        )
    assert got.total["replacements_high"] == (
        counts.total.replacement_percentiles[1]
    )
    assert got.total["expected_planned"] == pytest.approx(
        got.expected_planned.sum(), abs=1e-6
    )


def test_three_bearings_are_one_three_times():
    part = bearing(surv.Weibull.from_params([300.0, 2.0]))
    how = InspectionRounds(
        90.0 * np.arange(1, 7), pf_interval=100.0, detection_probability=0.6
    )
    ends = [200.0, 600.0]
    alone = [
        part.cost_by_window(ends, age=age, rounds=how) for age in (0.0, 150.0)
    ]
    fleet = part.counts_by_window(
        ends, age=[0.0, 150.0], units=[2, 1], rounds=how
    )
    assert (fleet.policy, fleet.units) == ("on condition", 3)
    for k in range(3):
        new, old = (
            [*one.windows, one.total][k].probabilities for one in alone
        )
        size = 24
        padded = [np.zeros((size, size)) for _ in range(2)]
        for wide, one in zip(padded, (new, old)):
            wide[: one.shape[0], : one.shape[1]] = one
        new, old = (np.fft.rfft2(wide) for wide in padded)
        by_hand = np.fft.irfft2(new * new * old, s=(size, size))
        w = [*fleet.windows, fleet.total][k]
        got = np.zeros((size, size))
        got[np.ix_(w.failures, w.planned)] = w.probabilities
        np.testing.assert_allclose(got, by_hand, atol=2e-6)
    # Counted without prices: a part with neither.
    unpriced = NonRepairable(part.reliability)
    again = unpriced.counts_by_window(ends, units=2, rounds=how)
    assert again.total.expected_planned == pytest.approx(
        2.0 * alone[0].total.expected_planned, abs=1e-6
    )


def test_a_change_s_own_price_and_a_life_in_starts():
    # Counted in starts, one a shift, the warning's time too; a change on a
    # warning at the inspection's own price.
    plan = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))
    usage = plan.forecast("2027-01-04", "2027-07-05")
    life = surv.Weibull.from_params([100.0, 2.0])
    part = bearing(life, planned_cost=None)
    does = inspected(part, pf_interval=20.0, found_cost=900.0)
    got = failures_by_period(
        does, usage, "quarter", task=vibration_round(), unit="starts"
    )
    assert got.unit == "starts" and got.operating.sum() == 26 * 5
    np.testing.assert_allclose(
        got.expected_cost,
        900.0 * got.expected_planned + FAILED * got.expected_failures,
    )
    # The first Monday of a month starts its shift at 06:00: the round, at
    # midnight, is before it.
    mondays = 5.0 * np.array([0.0, 4.0, 8.0, 13.0, 17.0, 22.0, 26.0])[:-1]
    how = InspectionRounds(
        mondays, pf_interval=20.0, detection_probability=P, found_cost=900.0
    )
    clock = part.cost_by_window(got.model_ends, rounds=how)
    np.testing.assert_allclose(got.expected_cost, clock.mean, rtol=1e-9)
    np.testing.assert_array_equal(
        got.cost_high, [w.percentile(95.0) for w in clock.windows]
    )


# -- refused ------------------------------------------------------------------


def test_refusals(pump):
    task, part = vibration_round(), bearing()
    with pytest.raises(TypeError, match=r"give task="):
        failures_by_period(inspected(), pump)
    with pytest.raises(TypeError, match=r"Inspects\(part, pf_interval"):
        failures_by_period(part, pump, task=task)
    tested = Finds(
        NonRepairable(part.reliability), demand_rate=0.1, consequence_cost=1.0
    )
    with pytest.raises(TypeError, match=r"Inspects\(part, pf_interval"):
        failures_by_period(tested, pump, task=task)
    for policy in ({"every": 500.0}, {"since_renewal": 5.0}, {"resets": True}):
        with pytest.raises(ValueError, match="give it no every"):
            failures_by_period(inspected(), pump, task=task, **policy)
    with pytest.raises(NotImplementedError, match=r"\(task, Inspects"):
        failures_by_period(
            inspected(), pump, task=task, discount=0.07, for_ever=True
        )
    with pytest.raises(ValueError, match="unplanned_cost"):
        failures_by_period(
            inspected(NonRepairable(part.reliability)), pump, task=task
        )
    with pytest.raises(ValueError, match="found_cost="):
        failures_by_period(
            inspected(bearing(planned_cost=None)), pump, task=task
        )
    offset = bearing(surv.Uniform.from_params([0.0, 100.0]))
    with pytest.raises(ValueError, match="no chance of reaching"):
        failures_by_period(inspected(offset), pump, task=task, age=150.0)


def test_refused_rounds():
    part = bearing()
    good = InspectionRounds([10.0, 20.0], pf_interval=5.0)
    assert good.times == (10.0, 20.0)
    for times in ([20.0, 10.0], [10.0, 10.0], [-1.0], [math.nan], "soon"):
        with pytest.raises(ValueError, match="times must be"):
            InspectionRounds(times, pf_interval=5.0)
    for name, value in (
        ("pf_interval", 0.0),
        ("pf_interval", "a day"),
        ("detection_probability", 0.0),
        ("detection_probability", 1.5),
        ("found_cost", -1.0),
    ):
        with pytest.raises(ValueError, match=name):
            InspectionRounds([10.0], **{"pf_interval": 5.0, name: value})
    with pytest.raises(TypeError, match="rounds must be InspectionRounds"):
        part.cost_by_window([100.0], rounds=[10.0, 20.0])
    with pytest.raises(ValueError, match="give it no every"):
        part.counts_by_window([100.0], 50.0, rounds=good)


def test_too_much_work_is_refused_before_it_starts():
    often = InspectionRounds(np.arange(1.0, 2_500.0), pf_interval=5.0)
    with pytest.raises(NotImplementedError, match="at most 2000"):
        bearing().cost_by_window([3_000.0], rounds=often)
    # Worn out every 10 h or so for three years: the chance of every
    # number, some 1,200 of them, over 1,000 rounds.
    short = bearing(surv.Weibull.from_params([10.0, 3.0]))
    often = InspectionRounds(np.arange(12.0, 12_000.0, 12.0), pf_interval=2.0)
    with pytest.raises(NotImplementedError, match="too much work") as told:
        short.cost_by_window([6_000.0, 12_000.0], rounds=often)
    assert "method='simulate'" in str(told.value)
