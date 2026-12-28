"""The calendar an analysis runs on: when it starts, at which site, to
when, and each unit's duty plan (how many operating hours by when).

A diagram's clock is calendar time from the calendar's start. Each unit
whose life is in operating time reaches it through its own duty plan
``D(t)``, the operating time from the start to ``t``: its life on the
calendar is ``R(D(t))``, a unit put into service at ``t0`` failing when
``D`` has run its operating life on from ``D(t0)``, and a task counted in
operating time falls when ``D`` reaches it. A plan that runs one share of
the time throughout is the block's ``"duty"`` share, worked out exactly; on
a plan that changes (weekday shifts, a season) a unit whose repairs and
tasks take no time is its operating-time process seen through ``D``, also
exact over time, one whose repairs take time and that has no task is worked
out numerically from new, and any other is followed by the simulations. The
duty plans belong to the analysis, not to the units' plans: the same diagram
runs on another site's calendar with other plans.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Mapping, Optional

import numpy as np

from repyability.utils.checks import is_number, one_of

from ._meters import UNITS
from ._usage import DutySchedule, UsageForecast


@dataclass(frozen=True)
class CalendarContext:
    """The calendar an analysis runs on (see the module's notes).

    Parameters
    ----------
    usage : UsageForecast
        The calendar's frame: its start ("now", the diagram's 0), end,
        time zone and periods
        (``UsageForecast.calendar(start, end)`` for one with no plan of
        its own).
    duty : mapping, optional
        Node -> its duty plan: a ``UsageForecast`` from the same start to
        at least the same end (``DutyPlan(...).forecast(...)``), or a
        share of the time in (0, 1]. A node left out keeps its spec's
        ``"duty"``, if any.
    unit : str, optional
        The unit of the diagram's models (``"hours"``, the default,
        ``"days"``, ...): of its clock and of each life in operating time.
    use : mapping, optional
        Node -> the unit of use its life is counted in (``"km"``,
        ``"miles"``, ``"cycles"``, ``"starts"`` or a meter of its plan's
        own), read from its duty plan's meter of it
        (``UsageForecast.reading``): its duty is then that use's rate per
        unit of the diagram's clock (400 km a day), and its tasks counted
        in operating time (``"basis": "operating"``) are counted in that
        use. A node left out has its life in operating time.

    Examples
    --------
    >>> from repyability.schedule import CalendarContext, DutyPlan, Shifts
    >>> from repyability.schedule import UsageForecast
    >>> frame = UsageForecast.calendar("2027-01-04", "2027-01-11")
    >>> shifts = DutyPlan(Shifts("Mon-Fri", "06:00", "22:00")).forecast(
    ...     "2027-01-04", "2027-01-11"
    ... )
    >>> plan = CalendarContext(frame, {"pump": shifts}).duty_plan("pump")
    >>> plan.times[:3], plan.shares[:3]
    ((0.0, 6.0, 22.0), (0.0, 1.0, 0.0))
    """

    usage: UsageForecast
    duty: Mapping[Any, Any] = field(default_factory=dict)
    unit: str = "hours"
    use: Mapping[Any, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.usage, UsageForecast):
            raise TypeError(
                "usage must be a UsageForecast (DutyPlan(...).forecast(...), "
                "or UsageForecast.calendar(start, end) with no plan); got "
                f"{self.usage!r}."
            )
        one_of("unit", self.unit, tuple(UNITS))
        if not isinstance(self.duty, Mapping):
            raise TypeError(
                "duty must map each node to its duty plan (a "
                "UsageForecast, or a share of the time); got "
                f"{self.duty!r}."
            )
        object.__setattr__(self, "duty", dict(self.duty))
        if not isinstance(self.use, Mapping):
            raise TypeError(
                "use must map each node to the unit of use its life is "
                f"counted in (such as 'km'); got {self.use!r}."
            )
        object.__setattr__(self, "use", dict(self.use))
        for node, unit in self.use.items():
            if node not in self.duty or is_number(self.duty[node]):
                raise ValueError(
                    f"The life of node {node!r} is counted in {unit!r}, "
                    "which is read from its duty plan's meter: give the "
                    "node its duty plan (a UsageForecast) in duty."
                )
        for node in self.duty:
            self.duty_plan(node)  # checked where it is given

    # -- each unit's plan ---------------------------------------------------

    def duty_plan(self, node) -> Any:
        """Node ``node``'s duty as a block's ``"duty"`` takes it: a share
        of the time, or the steps of its forecast over the diagram's clock
        (a ``DutySchedule`` in the calendar's unit); None for a node the
        calendar gives no plan.

        Parameters
        ----------
        node : hashable
            The diagram's node, as named in ``duty``.
        """
        if node not in self.duty:
            return None
        given = self.duty[node]
        if is_number(given):
            return float(given)
        if not isinstance(given, UsageForecast):
            raise TypeError(
                f"The duty plan of node {node!r} must be a UsageForecast "
                "(DutyPlan(...).forecast(start, end)) or a share of the "
                f"time; got {given!r}."
            )
        if given.start != self.usage.start:
            raise ValueError(
                f"The duty plan of node {node!r} starts at {given.start}, "
                f"and the calendar at {self.usage.start}: forecast it from "
                "the calendar's start."
            )
        if given.end < self.usage.end:
            raise ValueError(
                f"The duty plan of node {node!r} ends at {given.end}, "
                f"before the calendar does ({self.usage.end}): forecast it "
                "to the calendar's end at least."
            )
        if node in self.use:
            # A rate of use, kept as steps (the block's duty takes a rate
            # above 1 only as a plan of that use).
            return given.schedule(self.unit, use=self.use[node])
        steps = given.schedule(self.unit)
        if len(set(steps.shares)) == 1:
            return float(steps.shares[0])
        return steps

    def model_time(self, moments) -> np.ndarray:
        """The diagram's clock at each moment: real time since the
        calendar's start, in its unit.

        Parameters
        ----------
        moments : str, datetime or sequence of them
            The moments, as the calendar's ``UsageForecast`` reads them
            (local to its time zone).
        """
        usage = self.usage
        given = [moments] if isinstance(moments, (str, datetime)) else moments
        seconds = np.array(
            [usage._seconds(m) - usage._start_s for m in given], dtype=float
        )
        return seconds / 3600.0 / UNITS[self.unit]

    def rule_times(self, rule, at=None) -> np.ndarray:
        """A recurrence rule's dates within the calendar, each at the clock
        time ``at`` (midnight by default), on the diagram's clock: those
        that come after its start (a task due at the start itself is due
        now, and is not taken as done) and by its end, at that time: a
        ``"preventive"`` spec's ``"replace_at"`` for a task on the rule.

        Parameters
        ----------
        rule : Recurrence
            The recurrence rule whose dates are taken.
        at : str or time, optional
            The clock time on each date (``"06:00"``); midnight by default.

        Examples
        --------
        >>> from repyability.schedule import CalendarContext, Recurrence
        >>> from repyability.schedule import UsageForecast
        >>> frame = UsageForecast.calendar("2027-01-01", "2028-01-01")
        >>> quarterly = Recurrence.monthly(
        ...     weekday="Monday", nth=1, every=3, anchor="2027-01-01"
        ... )
        >>> CalendarContext(frame, unit="days").rule_times(quarterly).tolist()
        [3.0, 94.0, 185.0, 276.0]
        """
        from ._forecast import _instants, _rule

        usage = self.usage
        dates = _rule(rule).dates(usage.start.date(), usage.end.date())
        start, end = (
            usage._clock.instant(moment, "moment")
            for moment in (usage.start, usage.end)
        )
        moments = _instants(dates, usage._clock, at)
        # On its first and last day the clock time may be outside it.
        return self.model_time([m for m in moments if start < m <= end])

    # -- the diagram on it ----------------------------------------------------

    def diagram(self, rbd, components=None, **options):
        """A ``RepairableRBD`` on this calendar: each node the calendar
        gives a plan has it as its ``"duty"``, and each task on a
        recurrence rule (``OnRule``, a ``"preventive"`` spec's
        ``"rule"``) replaces its unit at the rule's dates within the
        calendar (``rule_times``). Given a diagram, the diagram itself
        when the calendar changes nothing.

        A diagram whose tasks are on rules cannot be built without a
        calendar: give its ``edges`` and ``components`` (and any of
        ``RepairableRBD``'s options) here in place of the diagram.

        Parameters
        ----------
        rbd : RepairableRBD or sequence of edges
            The diagram, each node the calendar's ``duty`` names a unit
            with a life (a spec or a ``UnitPlan``); or the edges of the
            diagram to build, with ``components``.
        components : dict, optional
            With edges: the diagram's components, as ``RepairableRBD``
            takes them.
        **options
            With edges: ``RepairableRBD``'s other arguments.

        Examples
        --------
        >>> import surpyval as surv
        >>> from repyability import OnRule, UnitPlan
        >>> from repyability.schedule import CalendarContext, Recurrence
        >>> from repyability.schedule import UsageForecast
        >>> frame = UsageForecast.calendar("2027-01-01", "2028-01-01")
        >>> quarterly = Recurrence.monthly(
        ...     weekday="Monday", nth=1, every=3, anchor="2027-01-01"
        ... )
        >>> plan = UnitPlan(
        ...     surv.Weibull.from_params([3000.0, 2.0]),
        ...     "instant",
        ...     tasks=(OnRule(quarterly, at="06:00", cost=50.0),),
        ... )
        >>> rbd = CalendarContext(frame).diagram(
        ...     [("input", "pump"), ("pump", "output")], {"pump": plan}
        ... )
        >>> rbd.expected_cost(8760.0).by_category["preventive"]
        200.0
        """
        from repyability.maintenance import UnitPlan
        from repyability.rbd.repairable_rbd import RepairableRBD

        if components is None:
            if not isinstance(rbd, RepairableRBD):
                raise TypeError(
                    "diagram takes a RepairableRBD, or a diagram's edges "
                    f"with its components; got {rbd!r}."
                )
            if options:
                raise TypeError(
                    "A diagram's options are given with its edges and "
                    "components, not with a diagram already built."
                )
            args = dict(rbd._init_args)
        else:
            if isinstance(rbd, RepairableRBD):
                raise TypeError(
                    "Give a diagram already built alone, or the edges and "
                    "components of one to build, not both."
                )
            args = {**options, "edges": rbd, "components": components}
        given = dict(args["components"])
        components = {}
        changed = False
        for node, spec in given.items():
            if isinstance(spec, UnitPlan):
                spec = spec.spec()
            if not isinstance(spec, dict):
                if node in self.duty:
                    raise ValueError(
                        f"The calendar gives node {node!r} a duty plan, "
                        "and it is not a unit with a life (a spec or a "
                        "UnitPlan): leave it out of the calendar's duty."
                    )
                components[node] = spec
                continue
            on_rule = self._on_rule(node, spec)
            if on_rule is not spec:
                spec = on_rule
                changed = True
            plan = self.duty_plan(node)
            if plan is not None:
                spec = {**spec, "duty": plan}
                changed = True
            components[node] = spec
        for node in self.duty:
            if node not in components:
                raise ValueError(
                    f"The calendar gives node {node!r} a duty plan, and "
                    f"the diagram has no node {node!r}."
                )
        if not changed and isinstance(rbd, RepairableRBD):
            return rbd
        return RepairableRBD(**{**args, "components": components})

    def _on_rule(self, node, spec: dict) -> dict:
        """Spec ``spec`` with its task on a recurrence rule, if any, put
        on this calendar: replaced at the rule's dates within it (its
        ``"replace_at"``), or no task when none falls within it; the spec
        itself when its task is on no rule."""
        task = spec.get("preventive")
        if not isinstance(task, dict) or task.get("rule") is None:
            return spec
        if task.get("basis") not in (None, "calendar"):
            raise ValueError(
                f"Component {node!r}: its task is on a recurrence rule, "
                "whose dates are on the calendar, so its basis cannot be "
                f"{task['basis']!r}."
            )
        from ._forecast import _rule

        times = self.rule_times(_rule(task["rule"]), task.get("at"))
        rest = {k: v for k, v in task.items() if k not in ("rule", "at")}
        out = {k: v for k, v in spec.items() if k != "preventive"}
        if times.size:
            out["preventive"] = {**rest, "replace_at": tuple(times.tolist())}
        return out

    # -- saving --------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """The calendar as plain data: its frame, each node's plan (a
        share, or its steps on the diagram's clock) and its unit."""
        plans: Dict[str, Any] = {}
        for node in self.duty:
            plan = self.duty_plan(node)
            plans[str(node)] = (
                plan if isinstance(plan, float) else _steps_dict(plan)
            )
        out = {
            "usage": self.usage.to_dict(),
            "duty": plans,
            "unit": self.unit,
        }
        if self.use:
            out["use"] = {str(node): unit for node, unit in self.use.items()}
        return out


def _steps_dict(plan: DutySchedule) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "unit": plan.unit,
        "times": list(plan.times),
        "shares": list(plan.shares),
    }
    if plan.use is not None:
        out["use"] = plan.use
    return out


def calendar_of(usage) -> Optional[CalendarContext]:
    """``usage`` if it is a ``CalendarContext``, else None."""
    return usage if isinstance(usage, CalendarContext) else None
