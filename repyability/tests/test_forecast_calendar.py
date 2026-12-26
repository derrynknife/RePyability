"""A part's failures by period under the policy at its opportunities
(``failures_by_period(calendar=)``), in model time and on real dates."""

import numpy as np
import pytest
import surpyval as surv

from repyability import NonRepairable, Opportunities, Opportunity
from repyability.schedule import (
    DutyPlan,
    Shifts,
    UsageForecast,
    failures_by_period,
)

LIFE = surv.Weibull.from_params([9000.0, 4.0])
PART = NonRepairable(
    LIFE, planned_cost=900.0, unplanned_cost=9000.0, opportunity_cost=500.0
)
TWO_YEARS = UsageForecast.calendar("2027-01-01", "2029-01-01")


def counted(limit, every, ends, step=10.0):
    """The failures and planned replacements by each of ``ends`` of a part
    new at 0, replaced once ``limit`` old at a stop ``every`` so long: its
    successors followed back from each end by when each is put in."""
    out = []
    for end in ends:
        n = int(round(end / step))
        found = np.zeros((n + 1, 2))
        for i in range(n - 1, -1, -1):
            at = i * step
            stop = every * np.ceil((at + limit) / every - 1e-9)
            last = min(int(round(stop / step)), n)
            fails = -np.diff(LIFE.sf(np.arange(last - i + 1) * step))
            after = 0.5 * (found[i:last] + found[i + 1 : last + 1])
            found[i] = fails @ (after + [1.0, 0.0])
            if stop < end:
                kept = 1.0 - fails.sum()
                found[i] += kept * (found[last] + [0.0, 1.0])
        out.append(found[0])
    return np.diff(np.array(out), axis=0, prepend=0.0)


@pytest.mark.parametrize(
    "stops, asked",
    [
        ([Opportunity("shut", period=2000.0)], {}),
        ([Opportunity("shut", every=2000.0)], {}),
        ([Opportunity("shut", every="2000 h")], {"now": "2027-01-01"}),
    ],
)
def test_the_policy_at_opportunities_by_year(stops, asked):
    if asked:
        asked = {**asked, "unit": "hours"}
    policy = PART.optimal_opportunity_policy(
        Opportunities(stops, any_day=False), **asked
    )
    limit = (
        policy.rule.thresholds["shut"][0]
        if hasattr(policy, "rule")
        else policy.schedule(until=1.0)[0][2]
    )
    assert 2000.0 < limit < 6000.0
    years = failures_by_period(
        PART, TWO_YEARS, "year", calendar=policy, unit="hours"
    )
    right = counted(limit, 2000.0, 24.0 * np.array([365.0, 731.0]))
    assert years.expected_failures == pytest.approx(right[:, 0], rel=2e-4)
    assert years.expected_planned == pytest.approx(right[:, 1], rel=2e-4)
    assert years.expected_cost == pytest.approx(
        right @ [9000.0, 500.0], rel=2e-4
    )


def test_a_policy_timed_from_another_day_or_plan_warns_until_0_23():
    shut = Opportunities([Opportunity("shut", every="2000 h")])
    for asked in (
        {"now": "2027-02-01"},
        {
            "now": "2027-01-01",
            "plan": DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")),
            "method": "averaged",
        },
    ):
        policy = PART.optimal_opportunity_policy(shut, unit="hours", **asked)
        with pytest.warns(FutureWarning, match="0.23 this refuses: work"):
            found = failures_by_period(
                PART, TWO_YEARS, "year", calendar=policy, unit="hours"
            )
        assert found.expected_failures.shape == (2,)


def test_the_part_in_now_is_the_policy_s():
    policy = PART.optimal_opportunity_policy(
        Opportunities([Opportunity("shut", every="2000 h")]),
        now="2027-01-01",
        unit="hours",
        age=3000.0,
    )
    found, given = (
        failures_by_period(
            PART, TWO_YEARS, "year", calendar=policy, unit="hours", age=age
        )
        for age in (0.0, 3000.0)
    )
    assert np.array_equal(found.expected_cost, given.expected_cost)
