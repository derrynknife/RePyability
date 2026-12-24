"""Parts that may be dead on arrival over windows (``maintenance.
_dead_on_arrival``): each part put in comes after a geometric number that do
not work, against closed forms and sums written out."""

import numpy as np
import pytest
import surpyval as surv
from scipy.stats import nbinom, poisson

from repyability import (
    ImperfectRepair,
    InspectionRounds,
    NonRepairable,
    StandbyModel,
)
from repyability.maintenance import Prices, UnitPlan
from repyability.maintenance._dead_on_arrival import with_dead
from repyability.schedule import (
    DutyPlan,
    HazardRatio,
    Inspects,
    Recurrence,
    Services,
    Shifts,
    Task,
    failures_by_period,
    task_value,
)

DEAD = 0.3
EACH = DEAD / (1 - DEAD)
#: One that works all but never fails later.
LASTS = NonRepairable(
    surv.Weibull.from_params([1e15, 2.0], f0=DEAD),
    planned_cost=2.0,
    unplanned_cost=10.0,
)
RATE = 1e-3
RANDOM = NonRepairable(
    surv.Exponential.from_params([RATE], f0=DEAD), unplanned_cost=10.0
)


def dead(put_in: int, most: int) -> np.ndarray:
    """The chance of ``0`` to ``most - 1`` dead ones before so many that
    work."""
    if not put_in:
        return np.eye(1, most)[0]
    return nbinom.pmf(np.arange(most), put_in, 1 - DEAD)


def test_the_dead_ones_come_with_each_part_put_in():
    # Two counts, written out: 0 failures and 1 change, or 1 and 2.
    P = np.zeros((2, 3))
    P[0, 1], P[1, 2] = 0.4, 0.6
    found = with_dead(P, np.arange(3), 1, DEAD)
    right = np.zeros_like(found)
    right[:, 1] = 0.4 * dead(2, len(found))
    right[1:, 2] = 0.6 * dead(4, len(found) - 1)
    np.testing.assert_allclose(found, right, atol=1e-15)


@pytest.mark.parametrize(
    "policy, planned",
    [
        ({}, [0, 0, 0]),
        ({"every": 100.0, "resets": True}, [1, 0, 2]),
        ({"every": 100.0, "resets": False}, [1, 0, 2]),
        ({"replace_at": [0.0, 160.0, 300.0]}, [1, 1, 1]),
    ],
)
@pytest.mark.parametrize("age", [0.0, 30.0])
def test_the_counts_of_parts_that_only_fail_on_arrival(policy, planned, age):
    if "every" in policy and age:
        policy = {**policy, "every": 130.0}  # the same dates
        ends, planned = [150.0, 220.0, 370.0], [1, 0, 2]
    else:
        ends = [150.0, 190.0, 390.0]
    if policy.get("resets") is False and age:
        policy = {**policy, "since_renewal": age}
    found = LASTS.cost_by_window(ends, age=age, **policy)
    new = int(age == 0.0)
    for window, number, first in zip(
        [*found.windows, found.total],
        [*planned, sum(planned)],
        [new, 0, 0, new],
    ):
        chances = window.failure_probabilities
        np.testing.assert_allclose(
            chances, dead(number + first, len(chances)), atol=1e-12
        )
        assert window.expected_planned == pytest.approx(number, abs=1e-12)
        assert window.mean == pytest.approx(
            2.0 * number + 10.0 * EACH * (number + first), abs=1e-9
        )


def test_random_failures_each_bring_their_dead():
    # Each of Poisson's failures, and the first part, after its dead ones.
    ends, most = [700.0, 2500.0], 40
    found = RANDOM.counts_by_window(ends)
    for window, length, new in zip(found.windows, (700.0, 1800.0), (1, 0)):
        comes = poisson.pmf(np.arange(most), RATE * length)
        right = np.zeros(2 * most)
        for n, chance in enumerate(comes):
            right[n : n + most] += chance * dead(n + new, most)
        size = window.failure_probabilities.size
        np.testing.assert_allclose(
            window.failure_probabilities[:20], right[:20], atol=1e-7
        )
        assert size > 20
        assert window.expected_failures == pytest.approx(
            RATE * length * (1 + EACH) + new * EACH, rel=1e-6
        )
    # What the renewal function counts from new.
    assert found.total.expected_failures == pytest.approx(
        RANDOM.failures(2500.0).expected_failures, rel=1e-6
    )


@pytest.mark.parametrize("age", [0.0, 400.0])
@pytest.mark.parametrize(
    "policy",
    [
        {},
        {"every": 500.0, "resets": True},
        {"every": 500.0, "resets": False},
        {"replace_at": [0.0, 400.0, 1000.0]},
        {"rounds": InspectionRounds([0.0, 400.0, 900.0], pf_interval=200.0)},
    ],
)
def test_the_runs_count_what_the_sums_do(policy, age):
    part = NonRepairable(
        surv.Weibull.from_params([1000.0, 2.0], f0=DEAD),
        planned_cost=2.0,
        unplanned_cost=10.0,
    )
    ends, runs = [400.0, 1500.0], 20_000
    summed = part.cost_by_window(ends, age=age, **policy)
    drawn = part.cost_by_window(
        ends, age=age, method="simulate", mc_samples=runs, seed=3, **policy
    )
    for one, other in zip(
        [*summed.windows, summed.total], [*drawn.windows, drawn.total]
    ):
        assert abs(one.mean - other.mean) < 4.5 * other.standard_error
        error = np.sqrt(0.25 / runs)
        size = min(len(one.failure_probabilities), 4)
        assert np.all(
            np.abs(
                one.failure_probabilities[:size]
                - other.failure_probabilities[:size]
            )
            < 4.5 * error
        )


PLANT = DutyPlan(Shifts("Mon-Fri", "08:00", "16:00")).forecast(
    "2027-05-01", "2027-05-15"  # from a Saturday
)
WEEKEND = Task(
    "look", every=Recurrence.on(["2027-05-08", "2027-05-09"]), cost=1
)


def test_a_policy_s_new_part_fails_the_day_it_is_put_in():
    """New on a Saturday the plant stands on: it is dead that day."""
    found = failures_by_period(LASTS, PLANT, "day", every=24.0, resets=False)
    put_in = np.zeros(14)
    # Due as Wednesday's shift stops (24 h), Monday's and Thursday's.
    put_in[[0, 4, 9, 12]] = 1.0
    np.testing.assert_allclose(
        found.expected_failures, EACH * put_in, atol=1e-9
    )
    np.testing.assert_allclose(
        found.probability, 1 - (1 - DEAD) ** np.cumsum(put_in), atol=1e-9
    )
    worth = failures_by_period(
        LASTS, PLANT, "day", every=24.0, resets=False, discount=0.2, seed=1
    )
    # (Paid for on the day; the replacements as the shift stops.)
    assert worth.expected_npv[0] == pytest.approx(10.0 * EACH, rel=1e-9)
    assert worth.expected_npv[1] == pytest.approx(0.0, abs=1e-9)


def test_an_inspected_part_new_at_the_weekend():
    """Nothing shows on one that lasts: only the first can be dead."""
    does = Inspects(LASTS, pf_interval=10.0)
    found = failures_by_period(does, PLANT, "day", task=WEEKEND)
    first = np.eye(1, 14)[0]
    np.testing.assert_allclose(
        found.expected_failures, EACH * first, atol=1e-9
    )
    np.testing.assert_allclose(found.probability, DEAD, atol=1e-12)
    worth = task_value(WEEKEND, does, PLANT)
    assert worth.total["failures_with"] == pytest.approx(EACH, rel=1e-9)
    assert worth.total["value"] == pytest.approx(-2.0, abs=1e-9)


def test_an_inspected_part_whose_warning_always_shows():
    """The round of the weekend changes it for certain, and what it puts in
    may be dead too (its second day finds nothing new)."""
    part = NonRepairable(
        RANDOM.reliability, planned_cost=2.0, unplanned_cost=10.0
    )
    does = Inspects(part, pf_interval=1e6)
    found = failures_by_period(does, PLANT, "day", task=WEEKEND)
    new = 1 + (np.arange(14) >= 7)
    lasts = (1 - DEAD) ** new * np.exp(-RATE * np.asarray(found.model_ends))
    np.testing.assert_allclose(found.probability, 1 - lasts, atol=1e-9)


@pytest.mark.parametrize("in_place", [False, True])
def test_a_serviced_unit_new_at_the_start(in_place):
    """Replaced, the dead ones come one after another; repaired where it is,
    a unit that was dead works from then on."""
    plan = UnitPlan(
        surv.Weibull.from_params([1e15, 2.0], f0=DEAD),
        repair="instant",
        prices=Prices(repair=10.0),
        **({"imperfect_repair": ImperfectRepair(q=1)} if in_place else {}),
    )
    does = Services(plan, HazardRatio(2.0, overdue_after=8.0))
    found = failures_by_period(does, PLANT, "day", task=WEEKEND)
    first = np.eye(1, 14)[0]
    each = DEAD if in_place else EACH
    np.testing.assert_allclose(
        found.expected_failures, each * first, atol=1e-9
    )
    np.testing.assert_allclose(found.probability, DEAD, atol=1e-12)
    worth = task_value(WEEKEND, does, PLANT)
    assert worth.total["failures_with"] == pytest.approx(each, rel=1e-9)
    assert worth.total["failures_without"] == pytest.approx(each, rel=1e-9)


@pytest.mark.parametrize("age", [0.0, 150.0])
def test_a_part_renewed_at_fixed_services(age):
    # Failures at random, each part put in after its dead ones: at the start
    # if it is new, at each failure and at each service.
    part = NonRepairable(
        surv.Exponential.from_params([RATE], f0=DEAD),
        planned_cost=2.0,
        unplanned_cost=10.0,
    )
    plan = part.renewal_forecast(
        2100.0, 500.0, resets=False, age=age, since_renewal=100.0
    )
    assert plan.service_times == [400.0, 900.0, 1400.0, 1900.0]
    assert plan.expected_renewals == 4.0
    right = RATE * 2100.0 * (1 + EACH) + EACH * (4 + (age == 0.0))
    assert plan.expected_failures == pytest.approx(right, rel=1e-6)
    assert plan.expected_cost == pytest.approx(8.0 + 10.0 * right, rel=1e-6)


def test_fixed_services_of_a_mixture():
    # Between services so far apart from its lives, a renewal count's sum.
    modes = [[300.0, 1.5], [2000.0, 3.0]]
    life = surv.MixtureModel.from_params(surv.Weibull, modes, [0.3, 0.7])
    part = NonRepairable(life, planned_cost=1.0, unplanned_cost=5.0)
    plan = part.renewal_forecast(50.0, 20.0, resets=False)
    # At most one failure in so short a stretch, but for F(20) squared.
    once = 2 * float(life.ff(20.0)) + float(life.ff(10.0))
    assert plan.expected_failures == pytest.approx(once, rel=0.02)
    assert plan.expected_failures > once


def test_the_counts_of_a_standby_pair():
    # Two units at random, one after the other: two Poisson events a life.
    pair = StandbyModel([surv.Exponential.from_params([RATE])] * 2)
    part = NonRepairable(pair)
    found = part.counts_by_window([2000.0]).total.failure_probabilities
    events = poisson.pmf(np.arange(40), RATE * 2000.0)
    right = events[::2] + events[1::2]
    assert found == pytest.approx(right[: len(found)], abs=1e-7)


def test_the_counts_of_a_standby_pair_some_dead_on_arrival():
    """Each unit is dead on arrival with a chance: of the pairs that work, a
    share has both units to go and the rest the last."""
    unit = surv.Exponential.from_params([RATE], f0=DEAD)
    part = NonRepairable(StandbyModel([unit] * 2))
    works = 1 - DEAD**2
    last = 2 * DEAD * (1 - DEAD) / works
    # The chance p(t) that the last unit runs: p' = rate (1 - p (2 - last)).
    t, away = 2000.0, 2 - last
    settled = 1 / away
    lag = (last - settled) * -np.expm1(-RATE * away * t) / (RATE * away)
    right = (RATE * (settled * t + lag) + DEAD**2) / works
    found = part.counts_by_window([t]).total.expected_failures
    assert found == pytest.approx(right, rel=1e-6)


def test_a_standby_arrangement_only_simulated_is_refused():
    lives = [surv.Weibull.from_params([1000.0 / k, 1.5]) for k in (1, 2, 3)]
    part = NonRepairable(StandbyModel([lives[0]] * 3 + lives[1:], k=3))
    with pytest.raises(NotImplementedError, match="Only simulations"):
        part.counts_by_window([1000.0])
