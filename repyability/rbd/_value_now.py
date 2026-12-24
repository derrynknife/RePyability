"""A plan's value kept current as events come in: what it is worth now, and
what each thing that has happened did to it (``RepairableRBD.value_now``);
and what each component's next planned replacement is worth, done at once,
when due, later or not at all (``RepairableRBD.next_actions``).

The value at a time is what has been spent and earned by then, plus what the
rest of the plan is expected to be worth from the components' states then
(``expected_npv``'s value, put on the plan's clock by
``_plan_actual.the_rest``). Both follow from the history alone: each
component is a ``_Component``, how it is at a time, and each ``PlanEvent``
changes it. The plan is valued just before each event and just after it, and
every line of the result is the difference of two values, one after the
other, so the effects add up to the whole change whatever happened. The
options for a planned replacement are events that have not happened yet,
valued the same way.

What a history leaves open the plan settles (``_Component.by_plan``): a
planned replacement that is overdue, and work that has gone on for longer
than the plan has it ever take, are taken as done now, the first at the
plan's price.
"""

import copy
import dataclasses
import itertools
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, Hashable, List, NamedTuple, Optional, Tuple

import numpy as np

from repyability.rbd import (
    _crews,
    _curves,
    _nested_costs,
    _npv,
    _plan_actual,
    _pricing,
    _requirements,
)
from repyability.rbd._common import _sf_values
from repyability.rbd._events import due_on
from repyability.rbd.node_state import NodeState
from repyability.rbd.results import (
    ActionValue,
    ExpectedNPV,
    NextActions,
    ValueChange,
    ValueNow,
    _ResultMapping,
)
from repyability.rbd.routes import AnalysisRoute, Refused, refusal, refused
from repyability.utils import checks

#: What can happen, and what each event may say beside it.
_TAKES: Dict[str, Tuple[str, ...]] = {
    "failed": ("paid", "age"),
    "restored": ("age",),
    "replaced": ("paid", "age"),
    "rescheduled": ("due",),
    "skipped": (),
    "aged": ("age",),
    "paid": ("paid",),
}

#: What an event must say.
_NEEDS = {
    "rescheduled": ("due", "when its planned replacement is now due"),
    "aged": ("age", "how old its unit is then"),
    "paid": ("paid", "how much, money received below 0"),
}

#: What to do about a component a history does not follow.
_INSTEAD = (
    " Value the rest from the components' states now instead, with "
    "plan_vs_actual(state=) or expected_npv(state=)."
)


@dataclass(frozen=True)
class PlanEvent(_ResultMapping):
    """One thing that has happened since a plan began: given, in a list,
    to [`RepairableRBD.value_now`][repyability.RepairableRBD.value_now] and
    [`RepairableRBD.next_actions`][repyability.RepairableRBD.next_actions]
    as the plan's history.

    Parameters
    ----------
    at : float
        When it happened, on the plan's clock (0 its start), in the
        models' unit of time.
    what : str
        What happened to the component:

        - ``"failed"``: it went down for a repair. Where the plan has its
          repairs take no time, it is back as new at once.
        - ``"restored"``: it is back in service, its repair or its planned
          replacement over.
        - ``"replaced"``: its next planned replacement was done (or begun,
          where the plan has it take time), early, late or when due.
        - ``"rescheduled"``: its next planned replacement was moved, to
          ``due``.
        - ``"skipped"``: its next planned replacement was left out: the
          next one is the calendar's next date, or, replaced at an age,
          another interval later.
        - ``"aged"``: its age was read, as ``age``.
        - ``"paid"``: nothing happened to it, but money was paid.
    component : hashable, optional
        The component it happened to. It may be left out where the diagram
        has one component (a [`UnitPlan`][repyability.UnitPlan]'s unit),
        and for ``"paid"`` where the money is no component's.
    paid : float, optional
        What the repair or the planned replacement cost (``"failed"``,
        ``"replaced"``), by default None: the plan's prices. For
        ``"paid"``, the money paid. It is the money of the day it was paid
        (no escalation is added to it), and below 0 for money received.
    due : float, optional
        For ``"rescheduled"``: when the replacement is now due, on the
        plan's clock.
    age : float, optional
        For ``"aged"``: how old the unit in service is, as
        [`NodeState`][repyability.NodeState]'s ``age`` counts it. For the
        event that puts a unit into service (``"restored"``, or
        ``"failed"`` or ``"replaced"`` where that takes no time in the
        plan): how old that unit is, by default 0, a new one.

    Raises
    ------
    ValueError
        If ``what`` is none of these, a time is not a number from 0, or
        the event says something that is not its own (a price of a
        restoration, say) or leaves out what it needs.

    Examples
    --------
    >>> from repyability import PlanEvent
    >>> PlanEvent(800, "failed", "pump", paid=620)
    PlanEvent(800, 'failed', 'pump', paid=620)
    >>> PlanEvent(2000, "rescheduled", "pump")
    Traceback (most recent call last):
        ...
    ValueError: A 'rescheduled' event needs due: when its planned ...
    """

    at: float
    what: str
    component: Optional[Hashable] = None
    paid: Optional[float] = None
    due: Optional[float] = None
    age: Optional[float] = None

    def __post_init__(self) -> None:
        checks.one_of("PlanEvent.what", self.what, tuple(_TAKES))
        checks.finite(
            self.at, "PlanEvent.at (a time on the plan's clock)", False
        )
        needed, meaning = _NEEDS.get(self.what, (None, ""))
        if needed is not None and getattr(self, needed) is None:
            raise ValueError(
                f"A {self.what!r} event needs {needed}: {meaning}."
            )
        for name in ("paid", "due", "age"):
            value = getattr(self, name)
            if value is None:
                continue
            if name not in _TAKES[self.what]:
                raise ValueError(
                    f"A {self.what!r} event takes no {name}."
                    + (
                        " What a repair or a planned replacement cost goes "
                        "on the event that starts it ('failed' or "
                        "'replaced'); other money is a 'paid' event of its "
                        "own."
                        if name == "paid"
                        else ""
                    )
                )
            if name == "paid":
                if not math.isfinite(checks.number_or_nan(value)):
                    raise ValueError(
                        f"PlanEvent.paid must be a finite number, got "
                        f"{value!r}."
                    )
            else:
                checks.finite(value, f"PlanEvent.{name}", False)
        if self.due is not None and self.due < self.at:
            raise ValueError(
                f"PlanEvent.due ({self.due:g}) is before the event itself "
                f"(at {self.at:g}): it is when the replacement is now due, "
                "on the plan's clock."
            )

    def __repr__(self) -> str:
        said = [repr(self.at), repr(self.what)]
        if self.component is not None:
            said.append(repr(self.component))
        for name in ("paid", "due", "age"):
            value = getattr(self, name)
            if value is not None:
                said.append(f"{name}={value!r}")
        return f"PlanEvent({', '.join(said)})"


def _by(due: float, t: float) -> bool:
    """Whether ``due`` has come by ``t`` (to the rounding of a date worked
    out two ways)."""
    return due <= t or math.isclose(due, t, rel_tol=1e-12)


class _Component:
    """How a component is, by what has happened to it so far: the age of its
    unit in service, or since when it is down and for what; and when its next
    planned replacements are due. Its methods are what can happen to it.

    A date that falls while it is down is missed, as in the simulation. What
    happens at one time happens together: a planned replacement done, moved
    or left out at the very time of a failure or of a restoration is the one
    that was due before it (``kept``), and not the calendar's next."""

    def __init__(self, rbd, node, start: NodeState):
        for name, given in (
            ("stationary", start.stationary),
            ("level", start.level is not None),
            ("start_probability", start.start_probability < 1.0),
        ):
            if given:
                raise ValueError(
                    f"Component {node!r}: a history is followed from a known "
                    f"state, and a start_state with {name} does not say how "
                    "old its unit is later on, or whether it is up. Give "
                    "its age, or since when it is down."
                )
        component = rbd.components[node]
        self.node = node
        #: The time its repairs take (None: none), and its planned
        #: replacements.
        self.repair = (
            component.time_to_replace
            if _requirements._repairs_take_time(component)
            else None
        )
        self.schedule = rbd._preventive.get(node)
        #: When its unit in service was new, and that unit's own life.
        self.born, self.model = -float(start.age), start.model
        #: Since when it is down (None: up), and whether for planned work.
        self.down = None if start.alive else -float(start.down_for)
        self.planned = start.maintenance
        #: Its next planned replacements, where they are not when its policy
        #: has them; and on block dates, how long before 0 the last one was
        #: and the last one done with since.
        self.ahead: Tuple[float, ...] = ()
        if start.due_in is not None:
            self.ahead = tuple(np.atleast_1d(start.due_in).tolist())
        self.since = float(start.since_scheduled or 0.0)
        self.done = 0.0
        if self.on_dates and self.since == self.schedule.interval:
            self.done = -self.since  # the one at 0 is still to be done
        self.kept: Optional[tuple] = None
        #: Whether it was up at 0, and the times it went down or came back.
        self.up_at_0 = start.alive
        self.changes: Tuple[float, ...] = ()

    @property
    def on_dates(self) -> bool:
        return self.schedule is not None and self.schedule.policy == "block"

    def dues(self) -> Tuple[float, ...]:
        """When its next planned replacements are due: those moved, or the
        next one its policy has; none for one never replaced, or replaced at
        an age and down."""
        if self.schedule is None or not (self.on_dates or self.down is None):
            return ()
        if self.ahead:
            return self.ahead
        if self.on_dates:
            return (due_on(self.schedule, self.done, self.since),)
        return (self.born + self.schedule.interval,)

    def due(self) -> float:
        """When the next of them is due (``inf``: there is none)."""
        return self.dues()[0] if self.dues() else math.inf

    def _pass(self, t: float, one_at_t: bool = True) -> None:
        """On block dates: those before ``t`` are done with, and one at
        ``t`` itself (or, not ``one_at_t``, still to come)."""

        def gone(due):
            return _by(due, t) and (
                one_at_t or not math.isclose(due, t, rel_tol=1e-12)
            )

        self.ahead = tuple(due for due in self.ahead if not gone(due))
        if not self.ahead:
            self.done = max(self.done, t - self.schedule.interval)
            if gone(self.due()):
                self.done = self.due()

    def _interrupted(self, t: float) -> None:
        """It fails, stops or comes back at ``t``: its dates so far are done
        with, but for an event at the same time (``kept``)."""
        if self.on_dates:
            if self.kept is None or self.kept[0] != t:
                self.kept = (t, self.ahead, self.done)
            self._pass(t)

    def _put_in(self, t: float, age: float) -> None:
        self.born, self.model = t - age, None
        if not self.on_dates:
            self.ahead = ()  # each unit's is due at its own age

    def _stop(self, t: float, lasts, planned: bool, age: float) -> None:
        """It goes down at ``t`` for work that takes the time ``lasts``, or
        (None) is back at once with a unit of ``age``."""
        self._interrupted(t)
        if lasts is None:
            self._put_in(t, age)
        else:
            self.down, self.planned = t, planned
            self.changes += (t,)

    def fail(self, t: float, age: float = 0.0) -> None:
        self._stop(t, self.repair, False, age)

    def restore(self, t: float, age: float = 0.0) -> None:
        self._interrupted(t)
        self._put_in(t, age)
        self.down = None
        self.changes += (t,)

    def _next_at(self, t: float) -> None:
        """Its next planned replacement is dealt with at ``t``: the one due
        before what else happened then."""
        if self.kept is not None and self.kept[0] == t:
            _, self.ahead, self.done = self.kept
        elif self.down is not None:
            self._pass(t, one_at_t=False)
        self.kept = None

    def replace(self, t: float, age: float = 0.0) -> None:
        self.skip(t)
        self._stop(t, self.schedule.duration, True, age)

    def skip(self, t: float) -> None:
        self._next_at(t)
        due = self.due()
        if self.on_dates:
            self.ahead = self.ahead[1:]
            self.done = max(self.done, due)
        else:
            self.ahead = (due + self.schedule.interval,)

    def reschedule(self, t: float, due: float) -> None:
        """On block dates the others stay where they are, but for those
        before ``due``, which are left out."""
        self._next_at(t)
        later = self.ahead[1:]
        if self.on_dates and not later:
            later = (due_on(self.schedule, self.due(), self.since),)
        self.ahead = (due, *(date for date in later if not _by(date, due)))

    def by_plan(self, t: float) -> Tuple["_Component", Optional[str]]:
        """It at ``t``, with what the plan has done by then that its history
        does not say: a planned replacement that is overdue
        (``"replaced"``), or work that has gone on for longer than it ever
        takes (``"restored"``), done at ``t``."""
        if self.down is None:
            what = "replaced" if _by(self.due(), t) else None
        else:
            lasts = self.schedule.duration if self.planned else self.repair
            assert lasts is not None  # it is never down for work in no time
            left = _sf_values(lasts.sf, np.array([t - self.down]))[0]
            what = None if left > 0.0 else "restored"
        if what is None:
            return self, None
        done = copy.copy(self)
        (done.replace if what == "replaced" else done.restore)(t)
        return done, what

    def state(self, t: float) -> NodeState:
        """Its state at ``t``, for the methods that start from one."""
        since = own = None  # its place on its calendar, and its own next date
        if self.on_dates:
            T = self.schedule.interval
            # (One of its dates at t itself is done with.)
            since = _plan_actual._on_calendar(self.since + t, T) % T
            own = T - since
        elif self.schedule is not None:
            own = self.born + self.schedule.interval - t
        due_in: Any = tuple(d - t for d in self.dues() if not _by(d, t))
        if len(due_in) == 1:
            due_in = due_in[0]
            if math.isclose(due_in, own, rel_tol=1e-9):  # type: ignore
                due_in = None
        if self.down is None:
            return NodeState(
                age=t - self.born,
                since_scheduled=since,
                model=self.model,
                due_in=due_in or None,
            )
        return NodeState(
            alive=False,
            down_for=t - self.down,
            maintenance=self.planned,
            since_scheduled=since,
            due_in=due_in or None,
        )


def _happen(component: _Component, event: PlanEvent) -> None:
    """Let ``event`` happen to its ``component``; a ValueError naming it if
    it cannot have."""
    t, what, age = float(event.at), event.what, float(event.age or 0.0)
    schedule = component.schedule

    def cannot(why: str) -> ValueError:
        return ValueError(
            f"{event!r} cannot have happened: component "
            f"{component.node!r} {why}"
        )

    if what in ("replaced", "rescheduled", "skipped") and schedule is None:
        raise cannot(
            "has no planned replacements. A unit put in outside the plan is "
            "an 'aged' event of age 0, and what it cost a 'paid' event."
        )
    if what == "restored":
        if component.down is None:
            raise cannot(
                "is up then. Work that takes no time in the plan is over at "
                "its 'failed' or 'replaced' event, which then says how old "
                "the unit put in is."
            )
        component.restore(t, age)
        return
    if component.down is not None and not (
        what in ("rescheduled", "skipped") and component.on_dates
    ):
        raise cannot(
            f"is down then, since {component.down:g}. Give the 'restored' "
            "event that put it back in service first"
            + (", with its age." if what == "aged" else ".")
        )
    if what == "aged":
        component.born = t - age
    elif what == "skipped":
        component.skip(t)
    elif what == "rescheduled":
        component.reschedule(t, float(event.due))  # type: ignore[arg-type]
    else:
        failed = what == "failed"
        lasts = component.repair if failed else schedule.duration
        if event.age is not None and lasts is not None:
            raise cannot(
                "is then down, for work that takes time in the plan: say how "
                "old the unit put in is on its 'restored' event."
            )
        (component.fail if failed else component.replace)(t, age)


# -- the plan and its history ------------------------------------------------


def _require_followed(rbd) -> None:
    """Raise if a history of events does not say how a component is, or if
    the rest from a time would start one of the diagram's clocks again."""
    _plan_actual._require_whole(rbd)
    for name, group in rbd._maintenance.items():
        if group.setup_cost:
            raise NotImplementedError(
                f"Maintenance group {name!r} has a set-up cost, charged at "
                "each of its stops, which a history of its components' "
                "events does not tell apart." + _INSTEAD
            )
    for node in rbd.components:
        reason = _plan_actual._log_state_refusal(rbd, node, _INSTEAD, True)
        schedule = rbd._preventive.get(node)
        if reason is None and _crews._markov(rbd, node):
            reason = (
                f"Component {node!r} is a MarkovComponent: a history of "
                "events does not say which of its states it is in." + _INSTEAD
            )
        elif (
            reason is None
            and schedule is not None
            and schedule.policy not in ("age", "block")
        ):
            reason = (
                f"Component {node!r} is replaced on condition, by what each "
                "of its inspections finds, which a history of events does "
                "not follow." + _INSTEAD
            )
        if reason is not None:
            raise NotImplementedError(reason)


def _require_choices(rbd) -> None:
    """Raise if there is no planned replacement to do now, put off or leave
    out, or a history does not say how the components are."""
    if not rbd._preventive:
        raise Refused(
            "No component of this diagram has a planned replacement (a "
            "'preventive' policy), so there is none to do now, put off or "
            "leave out. value_now gives what the plan is worth now."
        )
    _require_followed(rbd)


def routes(rbd, npv_route: AnalysisRoute) -> Dict[str, AnalysisRoute]:
    """How ``value_now`` and ``next_actions`` are worked out: as
    ``expected_npv`` is, where a history says how the components are."""
    out = {}
    for name, check in (
        ("value_now", _require_followed),
        ("next_actions", _require_choices),
    ):
        why = refusal(partial(check, rbd))
        out[name] = npv_route if why is None else refused(why)
    return out


def _events(rbd, history, now: float) -> List[PlanEvent]:
    """The ``history``'s events in the order they happened (those at one
    time as given), checked."""
    if isinstance(history, (Mapping, str)) or not isinstance(
        history, Iterable
    ):
        raise TypeError(
            "history is a list of what has happened, each a PlanEvent (or a "
            f"dict of its fields); got {history!r}."
        )
    fields = [field.name for field in dataclasses.fields(PlanEvent)]
    only = next(iter(rbd.components)) if len(rbd.components) == 1 else None
    events = []
    for event in history:
        if not isinstance(event, Mapping):
            raise TypeError(
                "history holds PlanEvents (or dicts of their fields), got "
                f"{event!r}."
            )
        if not isinstance(event, PlanEvent):
            if not {"at", "what"} <= set(event) <= set(fields):
                raise ValueError(
                    f"history: the event {dict(event)!r} must have at and "
                    f"what, and may have {', '.join(fields[2:])}."
                )
            event = PlanEvent(**event)
        if event.component is None and only is not None:
            event = dataclasses.replace(event, component=only)
        if event.component is None:
            if event.what != "paid":
                raise ValueError(
                    f"history: {event!r} does not say which component it "
                    "happened to."
                )
        elif event.component not in rbd.components:
            raise _requirements._not_a_component(
                rbd, event.component, "history"
            )
        if event.at > now:
            raise ValueError(
                f"history: {event!r} is after now ({now:g}). A history holds "
                "what has happened: give a later now, or leave it out."
            )
        events.append(event)
    return sorted(events, key=lambda event: event.at)


class _Outlook(NamedTuple):
    """What the rest of a plan is expected to be worth at a time: from which
    ``states``, with what the plan has done by then that the history does
    not say (``assumed``); as ``expected_npv`` has it, on its own clock
    (``rest``); and as of the plan's start, less the price of what is
    ``assumed`` (``npv``)."""

    states: Dict[Hashable, NodeState]
    assumed: Dict[Hashable, str]
    rest: ExpectedNPV
    npv: float


class _Plan:
    """A plan, the terms it is valued on and its value as it was made
    (``whole``), with its ``events`` and its ``components`` as they are at
    the start."""

    def __init__(
        self,
        rbd,
        history,
        now,
        horizon,
        *,
        discount_rate,
        value_rate,
        method,
        start_state,
        escalation,
        rates,
        inflation,
    ):
        _require_followed(rbd)
        escalation = _npv.own_escalation(rbd, escalation)
        self.rbd = rbd
        self.money = _npv.Money(
            rbd, discount_rate, value_rate, escalation, rates, inflation
        )
        self.valued = dict(
            discount_rate=self.money.given_rate,
            value_rate=value_rate,
            escalation=escalation,
            rates=rates,
            inflation=inflation,
            method=method,
        )
        self.now, self.horizon = _plan_actual._to_the_end(
            rbd, now, horizon, strict=False
        )
        if self.now == self.horizon:
            raise ValueError(
                f"now ({self.now:g}) is the end of the plan: nothing of it "
                "is left to value. plan_vs_actual sets what happened beside "
                "the whole of it."
            )
        if start_state is not None and not isinstance(start_state, Mapping):
            raise TypeError(
                "start_state must be a dict of NodeStates by component, got "
                f"{start_state!r}."
            )
        self.events = _events(rbd, history, self.now)
        self.start_state = start_state
        starts = _curves._states(rbd, start_state)
        self.components = {
            node: _Component(rbd, node, starts.get(node, NodeState()))
            for node in rbd.components
        }

    def value(self) -> float:
        """What it was worth as it was made, before anything happened."""
        return _npv.expected_npv(
            self.rbd,
            self.horizon,
            **self.valued,
            periods=None,
            working_nodes=None,
            broken_nodes=None,
            state=self.start_state,
        ).npv

    def paid(self, t: float, price: float, growth: float = 0.0) -> np.ndarray:
        """``price`` paid at ``t``, grown to then: its present value, and
        undiscounted."""
        grown = -float(price) * math.exp(growth * t)
        return np.array([grown * math.exp(-self.money.rate * t), grown])

    def charged(self, node, planned: bool, t: float) -> np.ndarray:
        """The plan's prices of a failure of ``node`` at ``t``, or of a
        planned replacement."""
        out = np.zeros(2)
        for category, price in _pricing.charges(
            self.rbd, node, planned
        ).items():
            out += self.paid(t, price, self.money.growth(node, category))
        return out

    def take(self, event: PlanEvent, components: dict) -> np.ndarray:
        """Let ``event`` happen among ``components``: what it cost, as
        ``paid`` gives it."""
        if event.component is not None and event.what != "paid":
            _happen(components[event.component], event)
        if event.paid is not None:
            return self.paid(float(event.at), event.paid)
        if event.what in ("failed", "replaced"):
            return self.charged(
                event.component, event.what == "replaced", float(event.at)
            )
        return np.zeros(2)

    def outlook(self, components: dict, t: float) -> _Outlook:
        """What the rest is worth at ``t``, from ``components``."""
        states, assumed, owed = {}, {}, 0.0
        for node, component in components.items():
            component, what = component.by_plan(t)
            states[node] = component.state(t)
            if what is not None:
                assumed[node] = what
            if what == "replaced":
                owed += self.charged(node, True, t)[0]
        rest, rows = _plan_actual.the_rest(
            self.rbd,
            t,
            np.array([self.horizon]),
            states,
            self.start_state,
            self.money,
            self.valued,
        )
        npv = float(_plan_actual._total(rows) + owed)
        return _Outlook(states, assumed, rest, npv)

    def over_time(self, ends: List[float]) -> List[np.ndarray]:
        """What the time to each of ``ends`` since the one before cost and
        earned: the components and the system down, the system up, and the
        crews."""
        from repyability.timelines import Timeline, _system_timeline

        out = [np.zeros(2) for _ in ends]
        if not ends:
            return out
        rbd, end = self.rbd, ends[-1]
        logs = {
            node: Timeline(component.changes, end, component.up_at_0)
            for node, component in self.components.items()
        }
        system = None
        if rbd.downtime_cost_rate or self.money.earns:
            system = _system_timeline(rbd, logs)._data
        # (What an event cost is in its own line.)
        events = {
            (category, node)
            for node in rbd.costs
            for planned in (False, True)
            for category in _pricing.charges(rbd, node, planned)
        }
        ledger = _pricing.priced(
            rbd,
            {node: logs[node]._data for node in rbd.costs},
            system,
            np.array(ends),
            self.money,
            events,
        )
        for row in ledger.rows():
            out[row["period"] - 1] += (
                row["present_value"],
                row["undiscounted"],
            )
        return out


def value_now(rbd, history, now, horizon, **terms) -> ValueNow:
    """See ``RepairableRBD.value_now``."""
    plan = _Plan(rbd, history, now, horizon, **terms)
    # What happened, each with when it began and ended: the time between
    # two events (None), and the events. And what the rest is worth after.
    steps: List[Tuple[float, float, Optional[PlanEvent], Any, _Outlook]] = []
    at, rest = 0.0, None
    times = itertools.groupby(plan.events, key=lambda event: float(event.at))
    whole = plan.value()
    for t, events in itertools.chain(times, [(plan.now, ())]):
        with rbd._sharing_curves():
            if t > at:
                rest = plan.outlook(plan.components, t)
                steps.append((at, t, None, None, rest))
                at = t
            for happened in events:
                cash = plan.take(happened, plan.components)
                if rest is None or happened.what != "paid":
                    rest = plan.outlook(plan.components, t)
                steps.append((t, t, happened, cash, rest))
    if rest is None:  # nothing has happened, and no time has passed
        rest = plan.outlook(plan.components, plan.now)
    passed = iter(
        plan.over_time([t for _, t, event, _, _ in steps if event is None])
    )
    bought = sum(_nested_costs.acquisitions(rbd).values())
    spent = plan.paid(0.0, bought)
    lines, npv, left = [], whole, whole - float(spent[0])
    for start, end, event, cash, after in steps:
        if event is None:
            cash = next(passed)
        spent = spent + cash
        value = float(spent[0]) + after.npv
        lines.append(
            ValueChange(
                start=start,
                at=end,
                event=event,
                effect=value - npv,
                cash=float(cash[0]),
                outlook=after.npv - left,
                npv=value,
            )
        )
        npv, left = value, after.npv
    by_component: Dict[Optional[Hashable], float] = {}
    for line in lines:
        if line.event is not None:
            whose = line.event.component
            by_component[whose] = by_component.get(whose, 0.0) + line.effect
    return ValueNow(
        now=plan.now,
        horizon=plan.horizon,
        discount_rate=plan.money.given_rate,
        value_rate=plan.money.value_rate,
        plan_npv=whole,
        npv=float(spent[0]) + rest.npv,
        change=float(spent[0]) + rest.npv - whole,
        so_far=float(spent[0]),
        undiscounted_so_far=float(spent[1]),
        rest_npv=rest.npv,
        lines=lines,
        time_passed=sum(x.effect for x in lines if x.event is None),
        by_component=by_component,
        states=rest.states,
        assumed=rest.assumed,
        rest=rest.rest,
        **plan.money.stated(),
    )


def next_actions(
    rbd, history, now, horizon, *, defer_by=(), **terms
) -> NextActions:
    """See ``RepairableRBD.next_actions``."""
    _require_choices(rbd)
    waits = np.atleast_1d(checks.real_array(defer_by, "defer_by"))
    if waits.ndim != 1 or not np.all(np.isfinite(waits) & (waits > 0.0)):
        raise ValueError(
            "defer_by is how long to put a planned replacement off by, a "
            f"number more than 0 or several; got {defer_by!r}."
        )
    plan = _Plan(rbd, history, now, horizon, **terms)
    for event in plan.events:
        plan.take(event, plan.components)
    now = plan.now

    def valued(kind: str, event: PlanEvent) -> ActionValue:
        """The choice of ``event``, as if it happened now."""
        node = event.component
        chosen = {**plan.components, node: copy.copy(plan.components[node])}
        cost = plan.take(event, chosen)[0]
        npv = float(cost + plan.outlook(chosen, now).npv)
        due = now if kind == "now" else chosen[node].due()
        return ActionValue(node, kind, due, npv, npv - as_planned.npv)

    actions: Dict[Hashable, Tuple[ActionValue, ...]] = {}
    with rbd._sharing_curves():
        as_planned = plan.outlook(plan.components, now)
        for node, component in plan.components.items():
            due = component.due()
            if component.down is not None or not math.isfinite(due):
                continue
            overdue = _by(due, now)
            due = now if overdue else due
            choices = [ActionValue(node, "replace", due, as_planned.npv, 0.0)]
            if not overdue:
                choices.append(valued("now", PlanEvent(now, "replaced", node)))
            choices += [
                valued(
                    "defer",
                    PlanEvent(now, "rescheduled", node, due=due + wait),
                )
                for wait in waits.tolist()
            ]
            choices.append(valued("skip", PlanEvent(now, "skipped", node)))
            actions[node] = tuple(choices)
    return NextActions(
        now=now,
        horizon=plan.horizon,
        discount_rate=plan.money.given_rate,
        value_rate=plan.money.value_rate,
        rest_npv=as_planned.npv,
        actions=actions,
        best={
            node: max(choices, key=lambda choice: choice.npv)
            for node, choices in actions.items()
        },
        states=as_planned.states,
        assumed=as_planned.assumed,
        **plan.money.stated(),
    )
