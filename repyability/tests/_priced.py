"""The 0.14 and 0.19 forms of opportunities, with the prices on them
(``Calendar``, ``Shutdown``, ``Shutdowns``, ``Opportunity(name, cost,
...)``, ``optimal_calendar_policy``, ``calendar_policy_cost``), which 0.21
removed, for the tests written in them: each record is the solvers' own
(``_calendar.Calendar``, ``_shutdowns.Shutdowns``), and a policy lays it on
the public forms, each price the part's (``opportunity_costs`` for an
opportunity's, ``planned_cost`` for any day's, ``unplanned_cost`` for a
failure's), so the tests check the numbers the public methods give.
``test_removed_in_0_21.py`` checks the removed forms are refused."""

from repyability import NonRepairable, Opportunities
from repyability import Opportunity as _Opportunity
from repyability.maintenance import _calendar, _shutdowns
from repyability.maintenance._calendar import _is_part, _price

Calendar = _calendar.Calendar
Shutdown = _shutdowns.Shutdown
Shutdowns = _shutdowns.Shutdowns


def Opportunity(name, *args, cost=None, **kwargs):
    """An ``Opportunity``, with the price the 0.14 form put on it (the
    second argument, or ``cost=``), as the solvers' calendar takes it."""
    if args and not isinstance(args[0], (int, float)):
        rule, args = args[0], args[1:]
    else:
        rule = None
    if args:
        if cost is not None:
            raise TypeError("The price is given twice.")
        cost, rest = args[0], args[1:]
        kwargs.update(zip(("period", "offset", "dates"), rest))
    made = _Opportunity(name, rule, **kwargs)
    if cost is None:
        return made
    return made._replaced(cost=_price(cost, f"The cost of {name!r}"))


def from_recurrence(name, cost, rule, start, end, **kwargs):
    """``Opportunity.from_recurrence`` with the 0.14 form's price."""
    made = _Opportunity.from_recurrence(name, rule, start, end, **kwargs)
    return made._replaced(cost=_price(cost, f"The cost of {name!r}"))


def new_forms(part, record):
    """``record`` (a ``Calendar`` or ``Shutdowns``, or already
    ``Opportunities``) as ``Opportunities``, and ``part`` with the
    record's prices as its own."""
    if isinstance(record, Opportunities):
        return part, record
    if isinstance(record, (_Opportunity, list, tuple)):
        return part, Opportunities(record)
    if isinstance(record, Calendar):
        opportunities = [o._replaced(cost=None) for o in record.opportunities]
        costs = {o.name: o.cost for o in record.opportunities}
        any_day = record.anytime is not None
        planned = (
            None
            if record.anytime is None or _is_part(record.anytime)
            else record.anytime
        )
        failure = None if _is_part(record.failure) else record.failure
        collection = Opportunities(opportunities, any_day=any_day)
        collection._clock = "model"
    elif isinstance(record, Shutdowns):
        opportunities = [
            _Opportunity(
                s.name,
                s.rule,
                dates=s.dates,
                then_every=s.then_every,
                every=s.every,
                also_every=s.also_every,
                duration=s.duration,
                at=s.at,
            )
            for s in record.shutdowns
        ]
        costs = {s.name: float(s.replace_cost) for s in record.shutdowns}
        planned, failure = record.any_day, None
        collection = Opportunities(
            opportunities,
            any_day=record.any_day is not None,
            time_zone=record.time_zone,
        )
        collection._clock = "dates"
    else:
        raise TypeError(f"Not a record of opportunities: {record!r}.")
    return priced(part, costs, planned, failure), collection


def priced(part, costs, planned=None, failure=None):
    """A copy of ``part`` whose ``opportunity_costs`` are ``costs`` (its
    own on top), with ``planned`` its ``planned_cost`` and ``failure`` its
    ``unplanned_cost`` where given."""
    own = dict(getattr(part, "opportunity_costs", None) or {})
    made = NonRepairable(
        part.reliability,
        part.time_to_replace,
        opportunity_cost=getattr(part, "opportunity_cost", None),
        job_duration=getattr(part, "job_duration", None),
        opportunity_costs={**costs, **own},
    )
    cp = planned if planned is not None else getattr(part, "cp", None)
    cu = failure if failure is not None else getattr(part, "cu", None)
    if cp is not None:
        made.cp = float(cp)
    if cu is not None:
        made.cu = float(cu)
    return made


def optimal_calendar_policy(part, record, **options):
    """``part.optimal_opportunity_policy`` over ``record``, its prices
    the part's."""
    part, collection = new_forms(part, record)
    return part.optimal_opportunity_policy(collection, **options)


def calendar_policy_cost(part, record, rule, **options):
    """``part.opportunity_policy_cost`` over ``record``, its prices the
    part's."""
    part, collection = new_forms(part, record)
    return part.opportunity_policy_cost(collection, rule, **options)


def optimal_next_replacement(part, age, *, site, **options):
    """``part.optimal_next_replacement`` with ``site`` a ``Shutdowns``,
    its prices the part's."""
    part, collection = new_forms(part, site)
    return part.optimal_next_replacement(age, site=collection, **options)
