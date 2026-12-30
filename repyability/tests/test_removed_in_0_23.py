"""What 0.22 deprecated is refused in 0.23: a life's times taken as hours,
at stops on dates, where it names no unit of time and no plan turns it into
dates; and a forecast given a site's policy whose stops are timed from
another day, or on another plan. (Every route:
``test_maintenance_shutdowns.py`` and ``test_forecast_calendar.py``.)"""

import warnings

import pytest
import surpyval as surv

from repyability import NonRepairable, Opportunities, Opportunity
from repyability.schedule import (
    DutyPlan,
    Shifts,
    UsageForecast,
    failures_by_period,
)

LIFE = surv.Weibull.from_params([1000.0, 2.5])
PART = NonRepairable(LIFE, planned_cost=1.0, unplanned_cost=5.0)
STOPS = Opportunities([Opportunity("shut", every="30 days")])


def test_dates_for_a_life_with_no_unit():
    for stops in (Opportunities(), STOPS):
        with pytest.raises(ValueError, match="names no unit: give unit="):
            PART.optimal_opportunity_policy(stops, now="2027-01-01")
    with pytest.raises(ValueError, match="is in km: give plan="):
        PART.optimal_opportunity_policy(
            Opportunities(), now="2027-01-01", unit="km"
        )
    # Given one, or on a plan (of whose running they are hours), it is
    # worked out, and nothing is warned of.
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for given in (
            {"unit": "hours"},
            {"plan": DutyPlan(Shifts("Mon-Fri", "06:00", "22:00"))},
        ):
            found = PART.optimal_opportunity_policy(
                STOPS, now="2027-01-01", **given
            )
            assert found.cost_rate > 0


def test_a_forecast_on_a_policy_of_another_day():
    policy = PART.optimal_opportunity_policy(
        STOPS, now="2027-02-01", unit="hours"
    )
    year = UsageForecast.calendar("2027-01-01", "2028-01-01")
    with pytest.raises(ValueError, match="timed from 2027-02-01"):
        failures_by_period(PART, year, "year", calendar=policy, unit="hours")
