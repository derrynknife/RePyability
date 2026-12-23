"""Opportunities to replace a part, and the part's prices at them (UC-45
of this package's ``README.md``).

An [`Opportunity`][repyability.Opportunity] says when a stop or shut
happens, how long it lasts and what it takes down; it carries no price,
as it applies to every part. [`Opportunities`][repyability.Opportunities]
collects a site's (or a calendar's, in model time), and says whether a
planned replacement may be made on any other day. Each part brings its
own prices (`NonRepairable`'s ``planned_cost``, ``unplanned_cost``,
``opportunity_cost``, ``opportunity_costs`` and ``job_duration``), and a
policy lays them on the opportunities here (``resolve``): as the
model-time solvers' ``Calendar``, or the real-date solvers' site, each
opportunity with the part's price. No numerical method is touched.

The 0.14 and 0.19 forms, which put the prices on the opportunities
(``Calendar``, ``Shutdown``, ``Shutdowns``), were deprecated in 0.20 and
removed in 0.21.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from repyability.maintenance import _calendar, _shutdowns
from repyability.maintenance._calendar import PART, Opportunity, _price
from repyability.rbd.results import _ResultMapping
from repyability.rbd.routes import Refused
from repyability.utils import checks

#: The kinds of row a price list has.
OPPORTUNITY = "opportunity"
ANY_DAY = "any day"
FAILURE = "failure"

#: Where a price came from.
OVERRIDE = "override"
OPPORTUNITY_COST = "opportunity_cost"
PLANNED_COST = "planned_cost"
UNPLANNED_COST = "unplanned_cost"
NOT_USED = "not used"

#: The keyword arguments that only a site on real dates takes.
_SITE_ONLY = ("plan", "now", "readings", "unit", "horizon", "discount")


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class OpportunityPrice(_ResultMapping):
    """One row of [`OpportunityPrices`][repyability.OpportunityPrices]:
    the price a part pays at an opportunity, on any other day or at a
    failure, and where it came from.

    Attributes
    ----------
    name : str
        The opportunity's name, ``"any day"`` or ``"failure"``.
    kind : str
        ``"opportunity"``, ``"any day"`` or ``"failure"``.
    price : float
        The price; ``nan`` where it is not used.
    used : bool
        Whether the policy may replace the part there.
    source : str
        Where the price came from: ``"override"`` (the part's
        ``opportunity_costs``), ``"opportunity_cost"``,
        ``"planned_cost"`` (an opportunity priced as any other day, as the
        part has no ``opportunity_cost``), ``"unplanned_cost"`` or
        ``"not used"``; from
        ``NonRepairable.opportunity_prices``, the formula's terms.
    reason : str
        The same in words, and why a row is not used ("the 6 h job
        doesn't fit in the 4 h weekly stop").
    """

    name: str
    kind: str
    price: float
    used: bool
    source: str
    reason: str


@dataclass(frozen=True)
class OpportunityPrices(_ResultMapping):
    """A part's prices at each opportunity, on any other day and at a
    failure, one row each: what a policy priced the opportunities at (its
    ``prices``), or what
    [`NonRepairable.opportunity_prices`][repyability.NonRepairable.opportunity_prices]
    works out from a replacement's cost and downtime.

    Attributes
    ----------
    rows : tuple of OpportunityPrice
        The opportunities in order, then ``"any day"`` and ``"failure"``.
    planned_cost : float or None
        From ``opportunity_prices``: the part's price on any day. None
        on a policy's prices.
    unplanned_cost : float or None
        From ``opportunity_prices``: the part's price at a failure.
    opportunity_cost : float or None
        From ``opportunity_prices``: the part's price at an opportunity
        the job fits in.
    job_duration : float or str or None
        From ``opportunity_prices``: how long the replacement takes.
    """

    rows: Tuple[OpportunityPrice, ...] = ()
    planned_cost: Optional[float] = None
    unplanned_cost: Optional[float] = None
    opportunity_cost: Optional[float] = None
    job_duration: Any = None

    def __repr__(self) -> str:
        return (
            "OpportunityPrices("
            + "; ".join(f"{r.name}: {_money_or_not(r)}" for r in self.rows)
            + ")"
        )

    def row(self, name: str) -> OpportunityPrice:
        """The row named ``name``.

        Parameters
        ----------
        name : str
            An opportunity's name, ``"any day"`` or ``"failure"``.

        Returns
        -------
        OpportunityPrice
        """
        for r in self.rows:
            if r.name == name:
                return r
        raise KeyError(
            f"No price for {name!r}; the rows are "
            f"{[r.name for r in self.rows]}."
        )

    def price(self, name: str) -> float:
        """The price at ``name``, ``nan`` where it is not used.

        Parameters
        ----------
        name : str
            An opportunity's name, ``"any day"`` or ``"failure"``.

        Returns
        -------
        float
        """
        return self.row(name).price

    @property
    def unused(self) -> Tuple[str, ...]:
        """The opportunities not used, by name (the rows say why)."""
        return tuple(
            r.name for r in self.rows if r.kind == OPPORTUNITY and not r.used
        )

    def describe(self) -> str:
        """The prices, a line each, with where each came from."""
        return "\n".join(
            f"{r.name}: {_money_or_not(r)} ({r.reason})" for r in self.rows
        )

    def apply(self, part):
        """Give ``part`` these prices (from
        [`NonRepairable.opportunity_prices`][repyability.NonRepairable.opportunity_prices]):
        its ``planned_cost`` (any day), ``unplanned_cost`` (a failure),
        ``opportunity_cost`` and ``job_duration``, its per-opportunity
        overrides cleared, so a policy prices every opportunity as these
        rows do. The downtime cost stays here: it is the system's, not
        the part's.

        Parameters
        ----------
        part : NonRepairable
            The part, changed in place (as
            ``set_costs_planned_and_unplanned`` changes it).

        Returns
        -------
        NonRepairable
            ``part``.
        """
        if self.planned_cost is None or self.unplanned_cost is None:
            raise ValueError(
                "These are a policy's prices, already the part's: only "
                "NonRepairable.opportunity_prices(...) gives prices to "
                "apply."
            )
        part.set_costs_planned_and_unplanned(
            self.planned_cost, self.unplanned_cost
        )
        part._set_opportunity_prices(
            opportunity_cost=self.opportunity_cost,
            job_duration=self.job_duration,
            opportunity_costs=None,
        )
        return part


def _money_or_not(row: OpportunityPrice) -> str:
    if not row.used or not math.isfinite(row.price):
        return "not used"
    return _shutdowns._money(row.price)


def with_prices(policy, prices: OpportunityPrices):
    """``policy`` (a ``CalendarPolicy``, ``ShutdownPolicy`` or
    ``RuleCost``) carrying how the opportunities were priced."""
    object.__setattr__(policy, "_prices", prices)
    return policy


# --------------------------------------------------------- the collection


class Opportunities:
    """A site's opportunities to replace parts (or a calendar's, in model
    time), as one record: each kind of stop or shut, whether a planned
    replacement may be made on any other day, and the site's time zone.

    It carries no prices: each part brings its own (`NonRepairable`'s
    ``planned_cost`` on any day, ``unplanned_cost`` at a failure,
    ``opportunity_cost`` at an opportunity, ``opportunity_costs`` for one
    opportunity, and ``job_duration``), so one record serves every part
    ([`NonRepairable.optimal_opportunity_policy`][repyability.NonRepairable.optimal_opportunity_policy]).
    It is in model time or on real dates, by what its opportunities are;
    a mix is refused. It replaced ``Calendar`` (model time, 0.14) and
    ``Shutdowns`` (real dates, 0.19), which 0.21 removed.

    Parameters
    ----------
    opportunities : list of Opportunity
        The kinds of opportunity, each with its own name.
    any_day : bool, optional
        Whether a planned replacement may be made on any other day, at the
        part's ``planned_cost``; by default True. False: only at the
        opportunities (and at failures).
    time_zone : str, optional
        On real dates: the site's IANA zone (``"Australia/Brisbane"``);
        None: clock times as they are, with no daylight saving.
    shut_costs : dict, optional
        The site's own cost of each kind of shut, by name, charged at
        every shut when the record is a diagram's shutdowns
        (``RepairableRBD(shutdowns=...)``, as a shutdown's ``"cost"``):
        not a part's price, which each part brings. By default none.

    Examples
    --------
    >>> from repyability import Opportunities, Opportunity
    >>> from repyability.schedule import Recurrence
    >>> site = Opportunities(
    ...     [
    ...         Opportunity("weekly stop", Recurrence.weekly("Sat"),
    ...                     duration="8h"),
    ...         Opportunity("turnaround", dates=["2027-03-03"],
    ...                     duration="21d", takes_down=["Line 2"]),
    ...     ],
    ...     time_zone="Australia/Brisbane",
    ... )
    >>> site.model_time, site.names
    (False, ('weekly stop', 'turnaround'))
    >>> plant = Opportunities([Opportunity("stop", period=28.0)],
    ...                       any_day=False)
    >>> plant.model_time
    True
    """

    def __init__(
        self,
        opportunities=(),
        *,
        any_day=True,
        time_zone=None,
        shut_costs=None,
    ):
        from repyability.schedule._meters import zone

        if isinstance(opportunities, Opportunity):
            opportunities = [opportunities]
        listed: List[Opportunity] = []
        for o in opportunities:
            if not isinstance(o, Opportunity):
                raise TypeError(
                    "Opportunities takes a list of Opportunity, one per "
                    f"kind of stop or shut; got {o!r}."
                )
            listed.append(o)
        names = [o.name for o in listed]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(
                f"Opportunity names must differ; {repeated} repeat."
            )
        model = [o.name for o in listed if o.model_time]
        dated = [o.name for o in listed if not o.model_time]
        if model and dated:
            raise ValueError(
                "Opportunities are all in model time (a period, or dates "
                "as numbers) or all on real dates (a rule, dates, or "
                f"every=); {_listed(model)} "
                f"{'is' if len(model) == 1 else 'are'} in model time and "
                f"{_listed(dated)} on real dates. Keep one collection per "
                "clock."
            )
        if model and time_zone is not None:
            raise ValueError(
                "time_zone is for opportunities on real dates; these are in "
                "model time."
            )
        zone(time_zone)
        if any_day is None:
            any_day = False
        if not isinstance(any_day, bool):
            raise TypeError(
                "any_day must be True (a planned replacement on any other "
                "day, at the part's planned_cost) or False; got "
                f"{any_day!r}."
                + (
                    " (A price on any other day, which 0.21 removed, is "
                    "the part's planned_cost.)"
                    if checks.is_number(any_day)
                    else ""
                )
            )
        self.opportunities: Tuple[Opportunity, ...] = tuple(listed)
        self.any_day: bool = any_day
        self.shut_costs: Dict[str, float] = _shut_costs(shut_costs, names)
        self.time_zone = time_zone
        #: The clock: "model", "dates", or None (empty, and not said).
        self._clock: Optional[str] = (
            "model"
            if model
            else "dates" if dated or time_zone is not None else None
        )

    # -- reading it ----------------------------------------------------

    @property
    def model_time(self) -> Optional[bool]:
        """True in model time, False on real dates; None for an empty
        collection with no time zone, which a policy takes as model time
        unless it is given a site's arguments (``now=``, ``plan=``, ...)."""
        return None if self._clock is None else self._clock == "model"

    @property
    def names(self) -> Tuple[str, ...]:
        """The opportunities' names, in order."""
        return tuple(o.name for o in self.opportunities)

    def __getitem__(self, name: str) -> Opportunity:
        for o in self.opportunities:
            if o.name == name:
                return o
        raise KeyError(
            f"No opportunity named {name!r}; these are {list(self.names)}."
        )

    def __iter__(self):
        return iter(self.opportunities)

    def __len__(self) -> int:
        return len(self.opportunities)

    def __repr__(self) -> str:
        return (
            f"Opportunities({list(self.opportunities)!r}, any_day="
            f"{self.any_day!r}, time_zone={self.time_zone!r})"
        )

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Opportunities)
            and self.to_dict() == other.to_dict()
        )

    def __hash__(self) -> int:
        return hash(repr(self.to_dict()))

    def describe(self) -> str:
        """The collection in a sentence."""
        other = (
            "a planned replacement on any other day"
            if self.any_day
            else "no planned replacement on other days"
        )
        if not self.opportunities:
            return f"No opportunities; {other}."
        n = len(self.opportunities)
        listed = _shutdowns._listed([o.describe() for o in self.opportunities])
        return (
            f"{n} {'opportunity' if n == 1 else 'opportunities'}: {listed}; "
            f"{other}."
        )

    # -- on real dates -------------------------------------------------

    def _site(self, prices: Optional[Dict[str, float]] = None, any_day=None):
        """The opportunities on real dates as the site solvers take them:
        each a shut at its price in ``prices`` (0 where none is given, for
        what needs no price)."""
        if self._clock == "model":
            raise ValueError(
                "These opportunities are in model time; dates, a diagram's "
                "outages and a site's route are for opportunities on real "
                "dates."
            )
        prices = prices or {}
        return _shutdowns.Shutdowns(
            [o._shutdown(prices.get(o.name, 0.0)) for o in self.opportunities],
            any_day=any_day,
            time_zone=self.time_zone,
        )

    def dates(self, start, end, *, plan=None, readings=None):
        """Every opportunity from ``start`` to ``end`` (both included), by
        kind, as ``Shutdowns.dates`` gave them (real dates only).

        Parameters
        ----------
        start : date or str
            The first day.
        end : date or str
            The last day (included).
        plan : DutyPlan, optional
            How the equipment runs, for opportunities by use.
        readings : dict, optional
            The meters at ``start``, for opportunities by use.

        Returns
        -------
        dict
            Each kind's name and its dates, in order.
        """
        return self._site().dates(start, end, plan=plan, readings=readings)

    def on_diagram(self, start, end, **kwargs) -> Dict[str, dict]:
        """The opportunities as a diagram's outages (real dates only): the
        spec [`RepairableRBD(shutdowns=...)`][repyability.RepairableRBD]
        takes, one per kind, each lasting its ``duration``. The keyword
        arguments (``unit``, ``plan``, ``readings``, ``cost``, ``scope``,
        ``idle_ageing``) are as for ``Shutdowns.on_diagram``.

        Parameters
        ----------
        start : date or str
            The diagram's time 0 is ``start``'s midnight.
        end : date or str
            The last day taken (included).
        **kwargs
            As above.

        Returns
        -------
        dict
            ``{name: {"times": [...], "duration": ...}}``.
        """
        return self._site().on_diagram(start, end, **kwargs)

    def route(self, part, *, where=None, **kwargs):
        """How ``part``'s policy at this site will be worked out, before
        working it out (real dates only), as
        ``optimal_opportunity_policy`` would take it: the keyword
        arguments are its site arguments (``plan``, ``method``,
        ``horizon``, ``discount``, ``now``, ``readings``, ``unit``,
        ``failure_timing``, ``dated_until``).

        Parameters
        ----------
        part : NonRepairable
            The part, with its prices.
        where : str, optional
            As for ``optimal_opportunity_policy``.
        **kwargs
            As above.

        Returns
        -------
        ShutdownRoute
        """
        site, _ = resolve(part, self, where=where, on_dates=True)
        return site.route(part, **kwargs)

    # -- saving --------------------------------------------------------

    def to_dict(self) -> dict:
        """The collection as plain data, ready for ``json.dumps``
        (``"kind"`` ``"opportunities"``, with a ``"version"``)."""
        out: Dict[str, Any] = {
            "kind": "opportunities",
            "version": 1,
            "opportunities": [o.to_dict() for o in self.opportunities],
            "any_day": self.any_day,
            "time_zone": self.time_zone,
        }
        if self._clock is not None:
            out["time"] = self._clock
        if self.shut_costs:
            out["shut_costs"] = dict(self.shut_costs)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Opportunities":
        """A collection from its ``to_dict()``.

        Parameters
        ----------
        data : dict
            What ``to_dict()`` gave.

        Returns
        -------
        Opportunities
        """
        if isinstance(data, dict) and data.get("kind") == "shutdowns":
            raise ValueError(
                "This is a saved Shutdowns, which 0.21 removed with its "
                "prices on the shuts: save the site again as Opportunities "
                "with RePyability 0.20 (Opportunities.to_dict()), or build "
                "it as Opportunities, each Shutdown an Opportunity with the "
                "same rule, dates and duration, and give each part its "
                "prices (opportunity_costs={name: price})."
            )
        if not isinstance(data, dict) or data.get("kind") != "opportunities":
            raise ValueError(
                "Not saved Opportunities: its kind must be 'opportunities'; "
                f"got {data!r:.80}."
            )
        if data.get("version", 1) > 1:
            raise ValueError(
                "These Opportunities were saved by a newer RePyability "
                f"(version {data['version']}): upgrade to read them."
            )
        for key in ("any_day_price", "failure_price"):
            if data.get(key) is not None:
                raise ValueError(
                    f"These saved Opportunities have a {key}, a price on "
                    "the opportunities, which 0.21 removed: take it out "
                    "and give each part its planned_cost (any day) and "
                    "unplanned_cost (a failure)."
                )
        made = cls(
            [Opportunity.from_dict(o) for o in data.get("opportunities", [])],
            any_day=bool(data.get("any_day", True)),
            time_zone=data.get("time_zone"),
        )
        made._clock = data.get("time")
        made.shut_costs = _shut_costs(data.get("shut_costs"), made.names)
        return made

    # -- on a diagram --------------------------------------------------

    def _diagram_shutdowns(self) -> Dict[str, dict]:
        """The record as a diagram's shutdowns (model time only): one
        shutdown per kind, by name, in the spec the dict form takes, so
        that the record and the dicts it stands for are one diagram."""
        if self.model_time is False:
            raise ValueError(
                "A diagram runs on model time, and these opportunities are "
                "on real dates: put them on the diagram's clock with "
                "Opportunities.on_diagram(start, end) and give the dict it "
                "returns as shutdowns."
            )
        out: Dict[str, dict] = {}
        for o in self.opportunities:
            spec: Dict[str, Any] = {}
            if o.period is not None:
                period = float(o.period)
                # Every period from the offset, both ways: on the diagram's
                # clock, the first after 0 (a shut at 0 itself is not taken,
                # as a task due at 0 is not).
                spec["period"] = period
                spec["offset"] = float(o.offset) % period
            else:
                spec["times"] = list(o.dates or ())
            spec["duration"] = 0.0 if o.duration is None else o.duration
            if o.takes_down is not None:
                spec["scope"] = list(o.takes_down)
            if o.name in self.shut_costs:
                spec["cost"] = self.shut_costs[o.name]
            if not o.idle_ageing:
                spec["idle_ageing"] = False
            if o.opportunistic is not None:
                spec["opportunistic"] = (
                    dict(o.opportunistic)
                    if isinstance(o.opportunistic, tuple)
                    else o.opportunistic
                )
            out[o.name] = spec
        return out


def _shut_costs(given, names) -> Dict[str, float]:
    """``Opportunities``' ``shut_costs`` checked: a cost, 0 or more, by the
    name of one of its opportunities."""
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        raise TypeError(
            "shut_costs must map each kind of shut, by name, to the site's "
            f"cost of it; got {given!r}."
        )
    out: Dict[str, float] = {}
    for name, cost in given.items():
        if name not in names:
            raise ValueError(
                f"shut_costs names {name!r}, which is not one of the "
                f"opportunities {list(names)}."
            )
        out[name] = _price(cost, f"The shut cost of {name!r}")
    return out


def _listed(names: List[str]) -> str:
    return _shutdowns._listed([repr(n) for n in names])


# -------------------------------------------- the part's prices laid on


def as_opportunities(value) -> Opportunities:
    """``value`` as ``Opportunities``: itself, an ``Opportunity`` or a
    list of them."""
    if isinstance(value, Opportunities):
        return value
    if isinstance(value, Opportunity):
        return Opportunities([value])
    if isinstance(value, (list, tuple)) and all(
        isinstance(o, Opportunity) for o in value
    ):
        return Opportunities(value)
    raise TypeError(
        "Give the opportunities as Opportunities([Opportunity(...), ...]); "
        f"got {value!r:.80}."
    )


def _overrides(part, collection: Opportunities) -> Dict[str, float]:
    """The part's per-opportunity prices by name, each key checked
    against the collection: a name or an ``Opportunity`` not in it is
    refused, with the names it has."""
    given = getattr(part, "opportunity_costs", None) or {}
    names = collection.names
    have = (
        f"these opportunities are {', '.join(map(repr, names))}"
        if names
        else "there are no opportunities"
    )
    out: Dict[str, float] = {}
    for key, price in given.items():
        if isinstance(key, Opportunity):
            if key not in collection.opportunities:
                raise ValueError(
                    f"The part's opportunity_costs prices the opportunity "
                    f"{key.name!r}, which is not one of these: {have}."
                )
            out[key.name] = float(price)
        elif key in names:
            out[key] = float(price)
        else:
            raise ValueError(
                f"The part's opportunity_costs names {key!r}, which is not "
                f"an opportunity here: {have}."
            )
    return out


def _job_length(job, clock: str) -> Optional[float]:
    """A part's ``job_duration`` in the opportunities' terms: hours on real
    dates (text or a number of hours), the life's unit in model time (a
    number)."""
    if job is None:
        return None
    if clock == "model":
        if not checks.is_number(job):
            raise ValueError(
                f"The part's job_duration {job!r} is text, which is for "
                "opportunities on real dates; in model time give it as a "
                "number in the life's unit."
            )
        return float(job)
    return _shutdowns._duration(job)


def _length_words(value: float, clock: str) -> str:
    if clock == "model":
        return f"{value:g}"
    return f"{_shutdowns._number(value)} h"


def _fit(o: Opportunity, job: Optional[float], clock: str) -> Optional[str]:
    """Why a job of ``job`` does not fit in ``o``; None where it fits
    (or either length is not said)."""
    if job is None or o.duration is None or o.duration >= job:
        return None
    words = (
        f"the {_length_words(job, clock)} job doesn't fit in the "
        f"{_length_words(o.duration, clock)} {o.name}"
    )
    if clock == "model":
        words += " (in the life's unit)"
    return words


def require_failure_price(part) -> None:
    """Refuse a part with no price for a failure, which every policy on
    opportunities weighs."""
    if not hasattr(part, "cu"):
        raise Refused(
            "A failure costs the part's own unplanned_cost, which this part "
            "has none of: give it one (NonRepairable(..., unplanned_cost=))."
        )


def _require_new_units_work(part) -> None:
    """The policies follow each new unit from working, so a life with
    units dead on arrival (more than rounding's) is refused, with how to
    price them in: each replacement is followed at once by ``f0 / (1 -
    f0)`` failures on average, whatever the policy."""
    dead = 1.0 - float(np.ravel(part.reliability_function(0.0))[0])
    if dead <= 1e-9:
        return
    after = f"{dead / (1.0 - dead):g}"
    raise NotImplementedError(
        f"A share of {dead:g} of the part's units is dead on arrival, which "
        "the policies on opportunities do not cover. Price them in: give "
        f"the life without them, and add {after} times the unplanned_cost "
        f"to each of the part's prices, the unplanned_cost too ({after} "
        "units fail at once after each replacement, on average)."
    )


def resolve(part, value, *, where=None, on_dates=False):
    """The part's prices laid on the opportunities: the solvers' own
    record (a ``Calendar`` in model time, a ``Shutdowns`` site on real
    dates), each opportunity used at the part's price, and the prices
    (``OpportunityPrices``) with where each came from.

    An opportunity's price is the part's override for it
    (``opportunity_costs``), else the part's ``opportunity_cost``, else
    its ``planned_cost`` (as any other day). One that does not take
    ``where`` down, or that the part's job does not fit in, is left out,
    and listed as not used.
    ``on_dates`` says an empty collection that names no clock is on real
    dates (the policy was given a site's arguments).
    """
    _require_new_units_work(part)
    collection = as_opportunities(value)
    clock = collection._clock or ("dates" if on_dates else "model")
    if where is not None and not isinstance(where, str):
        raise TypeError(f"where must be a label (text); got {where!r}.")
    overrides = _overrides(part, collection)
    job = _job_length(getattr(part, "job_duration", None), clock)
    general = getattr(part, "opportunity_cost", None)
    planned = getattr(part, "cp", None)
    rows: List[OpportunityPrice] = []
    kept: List[Tuple[Opportunity, float]] = []
    for o in collection.opportunities:
        if (
            where is not None
            and o.takes_down is not None
            and (where not in o.takes_down)
        ):
            rows.append(
                OpportunityPrice(
                    o.name,
                    OPPORTUNITY,
                    math.nan,
                    False,
                    NOT_USED,
                    f"it doesn't take {where!r} down (it takes down "
                    f"{', '.join(o.takes_down)})",
                )
            )
            continue
        why_not = _fit(o, job, clock)
        if why_not is not None:
            rows.append(
                OpportunityPrice(
                    o.name, OPPORTUNITY, math.nan, False, NOT_USED, why_not
                )
            )
            continue
        if o.name in overrides:
            price, source = overrides[o.name], OVERRIDE
            reason = f"the part's opportunity_costs[{o.name!r}]"
        elif general is not None:
            price, source = float(general), OPPORTUNITY_COST
            reason = "the part's opportunity_cost"
        elif planned is not None:
            price, source = float(planned), PLANNED_COST
            reason = (
                "the part's planned_cost: it has no opportunity_cost, so "
                "an opportunity is priced as any other day"
            )
        else:
            raise ValueError(
                f"Opportunity {o.name!r} has no price for this part: give "
                "the part an opportunity_cost (or a planned_cost, which "
                "prices an opportunity as any other day), or "
                f"opportunity_costs={{{o.name!r}: price}}."
            )
        rows.append(
            OpportunityPrice(o.name, OPPORTUNITY, price, True, source, reason)
        )
        kept.append((o, price))
    any_day: Optional[float]
    if not collection.any_day:
        any_day = None
        rows.append(
            OpportunityPrice(
                ANY_DAY,
                ANY_DAY,
                math.nan,
                False,
                NOT_USED,
                "not allowed: any_day=False",
            )
        )
    elif planned is not None:
        any_day = float(planned)
        rows.append(
            OpportunityPrice(
                ANY_DAY,
                ANY_DAY,
                any_day,
                True,
                PLANNED_COST,
                "the part's planned_cost",
            )
        )
    else:
        any_day = None
        rows.append(
            OpportunityPrice(
                ANY_DAY,
                ANY_DAY,
                math.nan,
                False,
                NOT_USED,
                "the part has no planned_cost",
            )
        )
    if getattr(part, "cu", None) is not None:
        rows.append(
            OpportunityPrice(
                FAILURE,
                FAILURE,
                float(part.cu),
                True,
                UNPLANNED_COST,
                "the part's unplanned_cost",
            )
        )
    else:
        rows.append(
            OpportunityPrice(
                FAILURE,
                FAILURE,
                math.nan,
                False,
                NOT_USED,
                "the part has no unplanned_cost",
            )
        )
    prices = OpportunityPrices(rows=tuple(rows))
    if clock == "model":
        calendar = _calendar.Calendar(
            [o._replaced(cost=price) for o, price in kept],
            failure=PART,
            anytime=PART if collection.any_day else None,
        )
        return calendar, prices
    site = _shutdowns.Shutdowns(
        [o._shutdown(price) for o, price in kept],
        any_day=any_day,
        time_zone=collection.time_zone,
    )
    return site, prices


def site_given(**given) -> bool:
    """Whether a policy call gave a site's arguments (so an empty
    collection naming no clock is on real dates)."""
    age = given.pop("age", 0.0)
    timing = given.pop("failure_timing", "half_step")
    return (
        any(v is not None for v in given.values())
        or not (checks.is_number(age) and float(age) == 0.0)
        or timing != "half_step"
    )


# -------------------------------------------------- the part's prices


def check_part_prices(opportunity_cost, job_duration, opportunity_costs):
    """A part's opportunity prices, checked: ``opportunity_cost`` a price
    or None; ``job_duration`` a number more than 0, text such as
    ``"6h"``, or None (kept as given); ``opportunity_costs`` a mapping
    from opportunity names (text) or ``Opportunity`` objects to prices
    (kept as a dict; checked against the opportunities when a policy
    runs)."""
    if opportunity_cost is not None:
        opportunity_cost = _price(opportunity_cost, "opportunity_cost")
    if job_duration is not None:
        if checks.is_number(job_duration):
            if not 0.0 < float(job_duration) < math.inf:
                raise ValueError(
                    "job_duration must be more than 0; got "
                    f"{job_duration!r}."
                )
            job_duration = float(job_duration)
        elif isinstance(job_duration, str):
            _shutdowns._period_hours(job_duration, "job_duration")
        else:
            raise TypeError(
                "job_duration must be a number (the life's unit in model "
                "time, hours on real dates) or text such as '6h'; got "
                f"{job_duration!r}."
            )
    costs: Dict[Any, float] = {}
    if opportunity_costs is not None:
        if not isinstance(opportunity_costs, Mapping):
            raise TypeError(
                "opportunity_costs must be a dict of opportunity (or its "
                f"name) to price; got {opportunity_costs!r}."
            )
        for key, price in opportunity_costs.items():
            if not (
                isinstance(key, Opportunity) or (isinstance(key, str) and key)
            ):
                raise TypeError(
                    "opportunity_costs' keys must be opportunities' names "
                    f"or the Opportunity objects; got {key!r}."
                )
            label = key.name if isinstance(key, Opportunity) else key
            costs[key] = _price(price, f"opportunity_costs[{label!r}]")
    return opportunity_cost, job_duration, costs


def opportunity_prices(
    opportunities,
    *,
    replacement_cost,
    replacement_duration,
    failure_cost,
    failure_duration,
    downtime_cost,
) -> OpportunityPrices:
    """See ``NonRepairable.opportunity_prices``."""
    collection = as_opportunities(opportunities)
    text = isinstance(replacement_duration, str) or isinstance(
        failure_duration, str
    )
    clock = collection._clock or ("dates" if text else "model")
    replacement_cost = _price(replacement_cost, "replacement_cost")
    failure_cost = _price(failure_cost, "failure_cost")
    downtime_cost = _price(downtime_cost, "downtime_cost")
    lengths: Dict[str, float] = {}
    for name, value in (
        ("replacement_duration", replacement_duration),
        ("failure_duration", failure_duration),
    ):
        if isinstance(value, str):
            if clock == "model":
                raise ValueError(
                    f"{name} {value!r} is text, which is for opportunities "
                    "on real dates; in model time give it as a number in "
                    "the life's unit."
                )
            lengths[name] = float(_shutdowns._period_hours(value, name)[0])
        elif checks.is_number(value) and 0.0 <= float(value) < math.inf:
            lengths[name] = float(value)
        else:
            raise ValueError(
                f"{name} must be a number, at least 0, or text such as "
                f"'6h'; got {value!r}."
            )
    job = lengths["replacement_duration"]
    unit = "h" if clock == "dates" else "(the life's unit)"
    rows: List[OpportunityPrice] = []
    for o in collection.opportunities:
        why_not = _fit(o, job if job > 0.0 else None, clock)
        if why_not is None:
            rows.append(
                OpportunityPrice(
                    o.name,
                    OPPORTUNITY,
                    replacement_cost,
                    True,
                    "replacement_cost",
                    "replacement_cost alone: the plant is down anyway",
                )
            )
        else:
            rows.append(
                OpportunityPrice(
                    o.name, OPPORTUNITY, math.nan, False, NOT_USED, why_not
                )
            )
    planned = replacement_cost + downtime_cost * job
    rows.append(
        OpportunityPrice(
            ANY_DAY,
            ANY_DAY,
            planned,
            collection.any_day,
            "replacement_cost + downtime_cost x replacement_duration",
            f"{replacement_cost:g} + {downtime_cost:g} x {job:g} {unit}"
            + ("" if collection.any_day else "; not allowed: any_day=False"),
        )
    )
    unplanned = failure_cost + downtime_cost * lengths["failure_duration"]
    rows.append(
        OpportunityPrice(
            FAILURE,
            FAILURE,
            unplanned,
            True,
            "failure_cost + downtime_cost x failure_duration",
            f"{failure_cost:g} + {downtime_cost:g} x "
            f"{lengths['failure_duration']:g} {unit}",
        )
    )
    return OpportunityPrices(
        rows=tuple(rows),
        planned_cost=planned,
        unplanned_cost=unplanned,
        opportunity_cost=replacement_cost,
        job_duration=None if job == 0.0 else replacement_duration,
    )
