"""What 0.20 deprecated is gone in 0.21 (UC-45 and UC-44 of
``repyability/maintenance/README.md``): ``Calendar``, ``Shutdown`` and
``Shutdowns``, for ``Opportunities`` and ``Opportunity``; a price on an
opportunity, which the part now carries; ``optimal_calendar_policy``
and ``calendar_policy_cost``, for ``optimal_opportunity_policy`` and
``opportunity_policy_cost``; and ``method="auto"`` sampling a calendar
too long to work out exactly, which now refuses
(``test_exact_or_horizon.py``,
``test_auto_refuses_a_cycle_too_long_with_a_ready_horizon``)."""

import pytest
import surpyval as surv

import repyability
from repyability import NonRepairable, Opportunities, Opportunity, maintenance
from repyability.schedule import Recurrence

LIFE = surv.Weibull.from_params([1000.0, 2.5])


@pytest.mark.parametrize("name", ["Calendar", "Shutdown", "Shutdowns"])
def test_the_old_records_are_gone(name):
    assert not hasattr(repyability, name)
    assert name not in repyability.__all__
    assert not hasattr(maintenance, name)


@pytest.mark.parametrize(
    "name", ["optimal_calendar_policy", "calendar_policy_cost"]
)
def test_the_old_method_names_are_gone(name):
    assert not hasattr(NonRepairable, name)
    part = NonRepairable(LIFE, planned_cost=1.0, unplanned_cost=5.0)
    assert not hasattr(part, name)


def test_a_price_on_an_opportunity_is_refused():
    with pytest.raises(TypeError, match="0.21 removed.*opportunity_cost"):
        Opportunity("weekly", 3.0, period=7.0)
    with pytest.raises(TypeError, match="cost"):
        Opportunity("weekly", period=7.0, cost=3.0)
    rule = Recurrence.yearly(month=11, weekday="Tuesday", nth=1)
    with pytest.raises(TypeError, match="0.21 removed"):
        Opportunity.from_recurrence(
            "overhaul", 1.0, rule, "2026-11-14", "2029-12-31"
        )
    with pytest.raises(TypeError, match="cost"):
        Opportunity.from_recurrence(
            "overhaul", rule, "2026-11-14", "2029-12-31", cost=1.0
        )
    assert Opportunity("weekly", period=7.0).cost is None


def test_a_price_on_any_day_is_refused():
    with pytest.raises(TypeError, match="any_day.*planned_cost"):
        Opportunities([], any_day=4.0)


def test_saved_prices_are_refused():
    weekly = Opportunity("weekly", period=7.0).to_dict()
    assert "cost" not in weekly
    with pytest.raises(ValueError, match="0.21 removed"):
        Opportunity.from_dict({**weekly, "cost": 3.0})
    saved = Opportunities([Opportunity("weekly", period=7.0)]).to_dict()
    for key in ("any_day_price", "failure_price"):
        with pytest.raises(ValueError, match=f"{key}.*0.21 removed"):
            Opportunities.from_dict({**saved, key: 4.0})
    with pytest.raises(ValueError, match="Shutdowns, which 0.21 removed"):
        Opportunities.from_dict({"kind": "shutdowns", "shutdowns": []})
