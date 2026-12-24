"""A plan against what happened (``RepairableRBD.plan_vs_actual``): the
plan's expected cash flows over ``[0, now]`` (``expected_npv``'s table)
beside those an outage log implies, priced with the diagram's own costs
and discounted at the times they fell; and the plan re-valued from the
components' states now, which the log gives where the diagram's rules
let it.

What the log determines, by cost category:

- a failure (an unplanned change down) is charged its repair and replace
  costs at its instant, but for a standby group (whose log is the
  group's, not its units'), a tested unit (charged when a test finds the
  failure, which the log does not record) and an imperfect repair
  replaced at some failures (the replace cost, which falls at failures
  counted from a renewal the log does not mark);
- a planned outage of a unit with preventive replacements that take time
  is charged the preventive cost at its start; replacements that take no
  time leave no outage, and a calendar policy prices each at its
  opportunity: neither is compared;
- inspections and tests that find nothing leave no outage: the
  inspection costs are not compared; nor are a maintenance group's
  set-up costs, charged at stops the log does not all mark, nor the
  acquisition costs, which the log does not record (both carried as
  planned in the re-valued plan);
- the time each component is down (``downtime_cost``), the time the
  system is down (``downtime_cost_rate``, its timeline merged from the
  components' through the structure) and the value earned while it is up
  are integrated exactly over each span, discounted.
"""

import dataclasses
import math
from collections.abc import Mapping
from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np

from repyability.rbd import (
    _crews,
    _nested_costs,
    _npv,
    _pricing,
    _requirements,
    _starts,
)
from repyability.rbd._common import _constant_rate
from repyability.rbd._covariate_schedule import scheduled
from repyability.rbd._markov_chain import names
from repyability.rbd._model_utils import is_fixed_probability
from repyability.rbd._point_availability import chain_due
from repyability.rbd.node_state import NodeState
from repyability.rbd.results import ExpectedNPV, PlanVsActual
from repyability.utils import checks
from repyability.value.value_schedule import ValueSchedule

#: What to do about a component whose log does not give its state.
_ASK = " Give its current state in state=."


def _log_state_refusal(
    rbd, node, ask: str = _ASK, tasks: bool = False
) -> Optional[str]:
    """Why the log of component ``node`` does not give its state now
    under the diagram's rules, or None if it does: its age since its last
    restoration, how long it has been down and why, and where it is on a
    block or inspection calendar. ``ask`` says what to do about it. With
    ``tasks`` the log tells of planned replacements that take no time too
    (a history of events, ``_value_now``), which an outage log does not."""
    from repyability.rbd.degrading_node import DegradingNode
    from repyability.rbd.repairable_rbd import RepairableRBD

    component = rbd.components[node]
    if isinstance(component, RepairableRBD):
        return (
            f"Component {node!r} is a nested RBD: its state is its own "
            "components' states, which its log (the nested system's) does "
            "not give." + ask
        )
    if _crews._markov(rbd, node):
        return None  # as the log itself says (see _state_named)
    if node in rbd._standby:
        return (
            f"Component {node!r} is {rbd._standby[node].what}: its log "
            "does not say "
            "which of its units are up, nor their ages." + ask
        )
    if node in rbd._imperfect:
        return (
            f"Component {node!r} is repaired imperfectly: its log does not "
            "give its virtual age." + ask
        )
    if node in rbd._restoring:
        return (
            f"Component {node!r} is restored only partly by its "
            "maintenance: its log does not give its virtual age." + ask
        )
    if node in rbd._inspection:
        return (
            f"Component {node!r} has hidden failures: its log does not say "
            "when each was found, nor whether a failure is waiting for a "
            "test." + ask
        )
    schedule = rbd._preventive.get(node)
    if schedule is not None:
        if schedule.level is not None:
            return (
                f"Component {node!r} is replaced on condition by its "
                "measured degradation level, which its log does not give."
                + ask
            )
        if schedule.policy == "calendar":
            return (
                f"Component {node!r} is replaced on a calendar policy, "
                "whose state its log does not give." + ask
            )
        if schedule.duration is None and not tasks:
            return (
                f"Component {node!r} has planned replacements that take no "
                "time, which leave no mark in its log: its age is not "
                "known." + ask
            )
    if isinstance(component.reliability, DegradingNode):
        return (
            f"Component {node!r} degrades through stages, and its log "
            "does not say which it is in." + ask
        )
    for what, model in (
        ("reliability", component.reliability),
        ("repairability", component.time_to_replace),
    ):
        if is_fixed_probability(model):
            return (
                f"Component {node!r}: its {what} model is a probability, "
                "not a distribution of times, so the values from a state "
                "part way through a life or repair are not worked out." + ask
            )
    if any(node in group.members for group in rbd.ccf_groups):
        return (
            f"Component {node!r} is in a common-cause group, whose values "
            "from a current state are not worked out." + ask
        )
    if _crews._crews_limited(rbd) and node in _crews._crew_served(rbd):
        return (
            f"Component {node!r} may have to wait for a repair crew: its "
            "log does not say whether, while down, it was being repaired or "
            "waiting for one." + ask
        )
    return None


def _require_log_states(rbd, given=()) -> None:
    """Raise ``NotImplementedError`` for the first component, not in
    ``given``, whose log does not give its state now."""
    for node in rbd.components:
        if node in given:
            continue
        reason = _log_state_refusal(rbd, node)
        if reason is not None:
            raise NotImplementedError(reason)


def _require_no_plans(rbd) -> None:
    """Raise if a component (a nested diagram's too) is upgraded, replaced
    at the times of a plan or on a duty plan that changes, which are
    counted from 0: the rest from today is valued on the same diagram from
    today, where they would be counted again."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if rbd._upgrades:
        raise NotImplementedError(
            f"{_requirements._upgraded(rbd)}, counted from 0, which the "
            "rest from today is not valued with yet: value the plan with "
            "expected_npv, and the rest on a diagram whose upgrade is at "
            "the time still to come, counted from today (or, once it is "
            "past, with the new life), with expected_npv(state=)."
        )
    planned = _requirements._planned(rbd)
    if planned:
        raise NotImplementedError(
            f"Component {planned[0]!r} is replaced at the times of a plan "
            "(replace_at), counted from 0, which the rest from today is "
            "not valued with yet: value the plan with expected_npv, and "
            "the rest on a diagram whose replace_at holds the times still "
            "to come, counted from today, with expected_npv(state=)."
        )
    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            _require_no_plans(component)
        elif scheduled(component) is not None:
            raise NotImplementedError(
                f"Component {node!r} is on a duty plan that changes over "
                "time, counted from 0, which the rest from today is not "
                "valued with yet: value the plan with expected_npv, and the "
                "rest on a diagram whose duty is the plan's from today on, "
                "with expected_npv(state=)."
            )


def _require_whole(rbd) -> None:
    """Raise if the rest of the plan from today would start one of the
    diagram's clocks again (see ``_require_no_plans``), if a component of
    several retires at a time of its own, or if one's salvage is by its
    age, which is worked out from new alone."""
    _require_no_plans(rbd)
    for node in _npv.own_salvage_by_age(rbd):
        raise NotImplementedError(
            f"Component {node!r} has a salvage by age, which is worked out "
            "for a unit from new, and not from a state part way through "
            "the plan: give its salvage as a number."
        )


def route(rbd, npv_route):
    """``plan_vs_actual``'s route: ``expected_npv``'s (it values the plan
    and the rest from today with it), unless a component's state now is
    not given by its log."""
    from repyability.rbd import routes as r

    if npv_route.route == r.REFUSED:
        return npv_route
    whole = r.refusal(lambda: _require_whole(rbd))
    if whole:
        return r.refused(whole)
    for node in rbd.components:
        reason = _log_state_refusal(rbd, node)
        if reason is not None:
            return r.refused(reason, (node,))
    unsaid = [
        node
        for node, component in rbd.components.items()
        if _crews._markov(rbd, node) and _several_states(component)
    ]
    if unsaid:
        return dataclasses.replace(
            npv_route,
            may_refuse=f"the log of {names(unsaid)} must name the state it "
            "is in now (Timeline(..., end_state=)), or state= must give it.",
        )
    return npv_route


def _checked_logs(rbd, timelines, now: float) -> Dict[Hashable, Any]:
    """``timelines`` checked: a log (a ``Timeline``) for every component,
    each ending at ``now``."""
    from repyability.timelines import Timeline

    if not isinstance(timelines, Mapping):
        raise TypeError(
            "Give the outage logs as a mapping, {component: Timeline}."
        )
    for node, log in timelines.items():
        if node not in rbd.components:
            raise _requirements._not_a_component(rbd, node, "timelines")
        if not isinstance(log, Timeline):
            raise TypeError(
                f"The log of component {node!r} must be a Timeline (one "
                f"history), got {type(log).__name__}."
            )
        if log.end_state is not None and not _crews._markov(rbd, node):
            raise ValueError(
                f"The log of component {node!r} names a state, "
                f"{log.end_state!r}, and it is not a MarkovComponent, which "
                "has states to name: leave its end_state out."
            )
        if not math.isclose(log.end, now, rel_tol=1e-12):
            raise ValueError(
                f"The log of component {node!r} ends at {log.end:g}, not at "
                f"now ({now:g}): every log runs from 0 to now."
            )
    missing = [node for node in rbd.components if node not in timelines]
    if missing:
        raise ValueError(
            f"No log for component(s) {missing}: a component left out is "
            "not taken to have run without failing. Give each its log "
            "(Timeline([], end=now) for one that never went down)."
        )
    return dict(timelines)


def _check_planned(rbd, node, log) -> None:
    """Refuse planned outages in the log of a component with nothing
    planned that takes it off line."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if not (np.any(log.planned) or log._starting):
        return
    if isinstance(rbd.components[node], RepairableRBD):
        return
    schedule = rbd._preventive.get(node)
    inspection = rbd._inspection.get(node)
    if (schedule is not None and schedule.duration is not None) or (
        inspection is not None and inspection.duration is not None
    ):
        return
    raise ValueError(
        f"The log of component {node!r} has planned outages, but it has no "
        "maintenance or test that takes it off line: a change down not "
        "planned is a failure (planned=False)."
    )


def _on_calendar(t: float, interval: float) -> float:
    """How long ``t`` is after the last date before it of a calendar of one
    every ``interval``: on one of them, to the rounding of a date (as
    ``_events.moved_dates`` has it), the whole interval, the date itself
    being due then."""
    since, near = math.fmod(t, interval), 1e-9 * interval
    return since if near < since < interval - near else float(interval)


def _start_of(start_state, node) -> NodeState:
    if start_state is None:
        return NodeState()
    value = start_state.get(node)
    return value if isinstance(value, NodeState) else NodeState()


def _still_in(rbd, node, now: float, start: NodeState) -> NodeState:
    """The state now of the unit that component ``node`` was started with,
    in state ``start``, and still has: that much older, with the life of its
    own it may have; refused where ``start`` does not say how old it is, or
    gives its level then."""
    ages = _constant_rate(rbd.components[node].reliability) is None
    if start.level is not None or (
        start.stationary and (ages or node in rbd._preventive)
    ):
        given = "stationary" if start.stationary else "its level"
        raise NotImplementedError(
            f"Component {node!r} is still the unit it was at the start, and "
            f"its start_state ({given}) does not say how it is after "
            f"{now:g} in service." + _ASK
        )
    return NodeState(age=float(start.age + now), model=start.model)


def _still_moved(rbd, node, now: float, start: NodeState, due_now) -> Any:
    """When the planned replacements of component ``node`` that ``start``
    has moved are due, from ``now``, as a ``due_in``: those still ahead,
    and with ``due_now`` one that falls now (to rounding); refused where one
    at an age is overdue, as its log says nothing of it."""
    assert start.due_in is not None  # moved, so said when to
    near = 1e-9 * rbd._preventive[node].interval
    ahead = np.atleast_1d(start.due_in) - now
    dues = tuple(float(due) for due in ahead if due > near)
    if due_now and np.any(np.abs(ahead) <= near):
        dues = (0.0, *dues)
    if rbd._preventive[node].policy == "age" and not dues:
        raise NotImplementedError(
            f"Component {node!r} was due to be replaced at "
            f"{start.due_in:g} (its start_state's due_in), and its log has "
            "no planned outage: it does not say whether it still is." + _ASK
        )
    return dues[0] if len(dues) == 1 else dues or None


def _several_states(component) -> bool:
    """Whether a Markov component works, or is failed, in more states than
    one, so that being up or down does not say which it is in."""
    return len(component.up) > 1 or len(component.states) > 2


def _state_named(rbd, node, log, start: NodeState) -> NodeState:
    """The state of a Markov component now: the one its log names, or the
    only one there is of those it works in (or is failed in), whichever
    the log leaves it."""
    component = rbd.components[node]
    begins_up = float(component._starting(start) @ component._up)
    if not (begins_up if log.up else 1.0 - begins_up) > 0.0:
        raise _starts_unlike(node, log.up)
    # (An outage that starts now has begun.)
    changes = len(log.changes) + (log._starting is not None)
    up = bool(log.up) == (changes % 2 == 0)
    could = [s for s in component.states if (s in component.up) == up]
    left = "up" if up else "down"
    if log.end_state is not None:
        component._known(log.end_state, f"The log of component {node!r}")
        if log.end_state not in could:
            raise ValueError(
                f"The log of component {node!r} leaves it {left}, and names "
                f"the state {log.end_state!r}, which it is not {left} in: "
                f"name one of {names(could)}."
            )
        could = [log.end_state]
    if len(could) > 1:
        raise NotImplementedError(
            f"Component {node!r} is a Markov component, and its log leaves "
            f"it {left} without saying in which of its states "
            f"({names(could)}): name it in the log "
            "(Timeline(..., end_state=)), or give its current state in "
            "state= (NodeState(state=...))."
        )
    return component._placed(node, NodeState(state=could[0]))


def _starts_unlike(node, up) -> ValueError:
    """The error of a log that starts ``up`` (or down), as the plan does
    not."""
    ways = ("down", "up")
    return ValueError(
        f"The log of component {node!r} starts {ways[bool(up)]}, but the "
        f"plan starts it {ways[not up]} (start_state)."
    )


def _derived_state(rbd, node, log, now: float, start: NodeState) -> NodeState:
    """The state of component ``node`` now from its log, for a kind
    ``_log_state_refusal`` passes: up, its age since its last restoration
    (or since the start, the unit it had then: ``_still_in``); down, how
    long, and whether for maintenance (the last change's planned flag);
    and, on a block or inspection calendar, the time since its last
    scheduled time. One that falls now is due now, but where its log has an
    outage that starts now: that is it, or a failure, which comes first.
    Planned replacements moved at the start still are: at an age, that of
    the unit in service then."""
    changes, marks = [*log.changes], [*log.planned]
    if log._starting is not None:
        changes.append(now)
        marks.append(log._starting)
        if not log._starting and not _requirements._repairs_take_time(
            rbd.components[node]
        ):
            changes.append(now)  # back at once
            marks.append(False)
    count = len(changes)
    up = log.up if count % 2 == 0 else not log.up
    since = ahead = None
    schedule = rbd._preventive.get(node)
    if schedule is not None and schedule.policy in ("block", "condition"):
        since = _on_calendar(
            (start.since_scheduled or 0.0) + now, schedule.interval
        )
        if log._starting is not None:
            since %= schedule.interval
    if start.due_in is not None and (schedule.policy == "block" or not count):
        ahead = _still_moved(rbd, node, now, start, log._starting is None)
    if up and not count:
        return dataclasses.replace(
            _still_in(rbd, node, now, start),
            since_scheduled=since,
            due_in=ahead,
        )
    if up:
        return NodeState(
            age=float(now - changes[-1]), since_scheduled=since, due_in=ahead
        )
    if count:
        down_for = now - changes[-1]
        maintenance = bool(marks[-1])
    else:
        down_for = start.down_for + now
        maintenance = start.maintenance
    return NodeState(
        alive=False,
        down_for=float(down_for),
        maintenance=maintenance,
        since_scheduled=since,
        due_in=ahead,
    )


def _states_now(rbd, logs, now, given, start_state) -> Tuple[dict, list]:
    """The components' states now: those ``given``, and the rest from
    their logs (refusing where a log does not give one); and the
    components whose states came from their logs."""
    _require_log_states(rbd, given)
    states = dict(given)
    derived = []
    for node in rbd.components:
        if node in given:
            continue
        log = logs[node]
        if _crews._markov(rbd, node):
            start = _start_of(start_state, node)
            states[node] = _state_named(rbd, node, log, start)
            derived.append(node)
            continue
        # (Of a component that may not have started, its log says.)
        starts = [s for _, s in _starts.possible(_start_of(start_state, node))]
        start = next((s for s in starts if s.alive == log.up), starts[0])
        if log.up != start.alive:
            raise _starts_unlike(node, log.up)
        states[node] = _derived_state(rbd, node, log, now, start)
        derived.append(node)
    return states, derived


def _begun(rbd, logs, skip) -> Dict[tuple, float]:
    """What the outages that the ``logs`` have start now cost, by component
    (None: a maintenance group's set-up) and category, but for the cells in
    ``skip``: what falls now falls in the rest of the plan, whose states are
    those once they have begun."""
    started = {
        node: log._starting
        for node, log in logs.items()
        if log._starting is not None
    }
    out: Dict[tuple, float] = {
        (node, category): price
        for node, planned in started.items()
        for category, price in _pricing.charges(rbd, node, planned).items()
        if (category, node) not in skip
    }
    for group in rbd._maintenance.values():
        if group.setup_cost and started.keys() & set(group.members):
            setup = out.get((None, "setup"), 0.0)
            out[(None, "setup")] = setup + group.setup_cost
    return out


# -- pricing a log ----------------------------------------------------------


def _priced_log(rbd, logs, ends: np.ndarray, money, skip) -> List[dict]:
    """The cash flows the logs imply over ``[0, ends[-1]]``, by period,
    category and component, priced with the diagram's costs (a cost drawn
    from a distribution at its mean) at the times they fell, but for the
    cells in ``skip``, ``{(category, component)}``, valued by ``money``
    (an ``_npv.Money``, see ``_pricing``)."""
    from repyability.timelines import _system_timeline

    system = (
        _system_timeline(rbd, logs)._data
        if rbd.downtime_cost_rate or money.earns
        else None
    )
    data = {node: logs[node]._data for node in rbd.costs}
    ledger = _pricing.priced(rbd, data, system, ends, money, skip)
    _nested_costs.price_logs(rbd, logs, ledger, money)
    return ledger.rows()


# -- the analysis -----------------------------------------------------------


def _cut_at(ends: np.ndarray, now: float) -> np.ndarray:
    """The periods' ends with one at ``now``: a period ``now`` falls in
    is split there."""
    near = np.isclose(ends, now, rtol=1e-12, atol=0.0)
    if np.any(near):
        ends = ends.copy()
        ends[np.argmax(near)] = now
        return ends
    return np.sort(np.append(ends, now))


def _without_acquisition(result: ExpectedNPV) -> ExpectedNPV:
    """``result`` with no acquisition cost: the rest of a plan whose
    components are bought."""
    rows = [r for r in result.cash_flows if r["category"] != "acquisition"]
    bought = sum(
        -r["present_value"]
        for r in result.cash_flows
        if r["category"] == "acquisition"
    )
    if not bought:
        return result
    by_component = dict(result.cost_by_component)
    for node, price in _acquired(result.cash_flows).items():
        by_component[node] = by_component.get(node, 0.0) - price
    cost = result.cost - bought
    out = dataclasses.replace(
        result,
        npv=result.npv + bought,
        cost=cost,
        undiscounted_npv=result.undiscounted_npv + bought,
        undiscounted_cost=result.undiscounted_cost - bought,
        cost_by_category={
            k: v
            for k, v in result.cost_by_category.items()
            if k != "acquisition"
        },
        cost_by_component=by_component,
        cash_flows=rows,
    )
    out.eac = cost / out.annuity_factor
    return out


def _acquired(rows) -> Dict[Hashable, float]:
    out: Dict[Hashable, float] = {}
    for r in rows:
        if r["category"] == "acquisition":
            out[r["component"]] = (
                out.get(r["component"], 0.0) - r["present_value"]
            )
    return out


def _variance(actual: List[dict], expected: List[dict]) -> List[dict]:
    """Actual less expected, cell by cell (signed amounts: positive is in
    the plan's favour)."""
    cells: Dict[tuple, dict] = {}
    for rows, sign in ((actual, 1.0), (expected, -1.0)):
        for r in rows:
            key = (r["period"], r["category"], r["component"])
            cell = cells.setdefault(
                key,
                _pricing.row(
                    r["period"],
                    r["start"],
                    r["end"],
                    r["category"],
                    r["component"],
                    0.0,
                    0.0,
                ),
            )
            cell["present_value"] += sign * r["present_value"]
            cell["undiscounted"] += sign * r["undiscounted"]
    return _pricing.sort_rows(list(cells.values()))


def _total(rows, key: str = "present_value") -> float:
    return float(sum(r[key] for r in rows))


def _from(value_rate, now: float):
    """The value earned from ``now`` on its own clock: a schedule's steps
    from then (the step in force at ``now`` from 0), or the rate."""
    if not isinstance(value_rate, ValueSchedule):
        return value_rate
    times = np.asarray(value_rate.times)
    later = times > now
    first = int(np.flatnonzero(~later)[-1])
    return ValueSchedule(
        np.concatenate(([0.0], times[later] - now)),
        np.concatenate(
            ([value_rate.rates[first]], np.asarray(value_rate.rates)[later])
        ),
    )


def _to_the_end(rbd, now, horizon, strict: bool) -> Tuple[float, float]:
    """``now`` (more than 0, if ``strict``) and ``horizon``, checked. A
    plan's own retirement ends it (and the rest from now) there, with its
    salvage credited at that end, as ``expected_npv`` credits it."""
    now = checks.finite(now, "now", strict=strict)
    horizon = checks.finite(horizon, "horizon", strict=True)
    if math.isclose(now, horizon, rel_tol=1e-12):
        now = horizon
    if now > horizon:
        raise ValueError(
            f"now ({now:g}) is past the horizon ({horizon:g}): the plan "
            "ends before today."
        )
    retire_at = _npv.own_terms(rbd, horizon, None, None, None)[2]
    if retire_at is not None:
        if now > retire_at and not math.isclose(now, retire_at, rel_tol=1e-12):
            raise ValueError(
                f"now ({now:g}) is past the retirement on the plan "
                f"({retire_at:g}): the plan ends before today. Compare the "
                "log with a plan to a later retire_at, or without one."
            )
        horizon = float(retire_at)
        now = min(now, horizon)
    return now, horizon


def _shift(rbd, ends: np.ndarray, start_state) -> np.ndarray:
    """How far to move a plan's ``ends`` where its dates are worked out from
    another time than its start. A date is then another number, by its last
    digits, and one that falls at an end can come to either side of it. It is
    to be on the side that it is on in the plan itself, from ``start_state``:
    not in what the end ends, as what falls at an end is not, or in it where
    the plan has it so (every 0.7, the third date is just before 2.1)."""
    near = 1e-14 * ends
    side = np.full(len(ends), -1.0)
    for node, schedule in (*rbd._preventive.items(), *rbd._inspection.items()):
        start, every = _start_of(start_state, node), schedule.interval
        if math.isinf(every):
            continue  # it is replaced at a calendar's own times
        by_age = getattr(schedule, "policy", None) == "age"
        done = start.age if by_age else start.since_scheduled or 0.0
        first = (schedule.offset or every) - done
        n = np.maximum(np.round((ends - first) / every), 0.0)
        before = ends - chain_due(first, every, n)
        side[(before > 0.0) & (before <= near)] = 1.0
    return side * near


def the_rest(
    rbd,
    now: float,
    ends: np.ndarray,
    states: dict,
    start_state,
    money,
    valued: dict,
    begun: Optional[Dict[tuple, float]] = None,
) -> Tuple[ExpectedNPV, List[dict]]:
    """What the plan is worth from ``now`` to ``ends[-1]`` from the
    components' ``states`` then, what it buys at the start being bought:
    ``expected_npv``'s result on its own clock, from ``now``, and its cash
    flows by the periods ``ends`` on the plan's clock, each stream grown to
    ``now`` and discounted back to the start (when the components were in
    ``start_state``). ``valued`` holds the terms ``expected_npv`` values it
    on (its ``value_rate`` on the plan's clock), and ``begun`` what the work
    that begins ``now`` costs."""
    periods = ends - now
    with rbd._sharing_curves():
        rest = _without_acquisition(
            _npv.expected_npv(
                rbd,
                float(periods[-1]),
                **{**valued, "value_rate": _from(valued["value_rate"], now)},
                periods=periods,
                working_nodes=None,
                broken_nodes=None,
                state=states,
                begun=begun,
                shift=_shift(rbd, ends, start_state),
            )
        )
    rows = []
    for r in rest.cash_flows:
        g = _row_growth(money, r["category"], r["component"], rbd)
        rows.append(
            _pricing.row(
                r["period"],
                r["start"] + now,
                r["end"] + now,
                r["category"],
                r["component"],
                r["present_value"] * math.exp(-(money.rate - g) * now),
                r["undiscounted"] * math.exp(g * now),
            )
        )
    return rest, rows


def _row_growth(money, category: str, component, rbd=None) -> float:
    """The growth of a cash-flow row's stream (see ``_npv.Money``): a
    nested diagram's, as its node's."""
    if component is None or category in ("value", "salvage"):
        return money.growth(category)
    if rbd is not None:
        component = _nested_costs.owner(rbd, component)
    return money.growth(component, category)


def plan_vs_actual(
    rbd,
    timelines,
    now,
    horizon,
    *,
    discount_rate: float,
    value_rate,
    periods,
    method: str,
    state,
    start_state,
    escalation=None,
    rates: str = "nominal",
    inflation=None,
) -> PlanVsActual:
    """See ``RepairableRBD.plan_vs_actual``."""
    escalation = _npv.own_escalation(rbd, escalation)
    money = _npv.Money(
        rbd, discount_rate, value_rate, escalation, rates, inflation
    )
    valued = dict(
        discount_rate=money.given_rate,
        value_rate=value_rate,
        escalation=escalation,
        rates=rates,
        inflation=inflation,
        method=method,
    )
    now, horizon = _to_the_end(rbd, now, horizon, strict=True)
    for name, given in (("state", state), ("start_state", start_state)):
        if given is not None and not isinstance(given, Mapping):
            raise TypeError(
                f"{name} must be a dict of NodeStates by component, got "
                f"{given!r}."
            )
    ends = _cut_at(_npv._period_ends(periods, horizon), now)
    logs = _checked_logs(rbd, timelines, now)
    for node, log in logs.items():
        _check_planned(rbd, node, log)

    with rbd._sharing_curves():
        plan = _npv.expected_npv(
            rbd,
            horizon,
            **valued,
            periods=ends,
            working_nodes=None,
            broken_nodes=None,
            state=start_state,
        )
    _require_whole(rbd)
    given = dict(state or {})
    states, derived = _states_now(rbd, logs, now, given, start_state)
    left_out = _pricing.unrecorded(rbd) + _nested_costs.unlogged(
        rbd, plan.cash_flows
    )
    skip = {(category, node) for category, node, _ in left_out}
    so_far = int(np.searchsorted(ends, now, side="right"))
    rest = None
    rest_rows: List[dict] = []
    if ends[so_far:].size:
        rest, rest_rows = the_rest(
            rbd,
            now,
            ends[so_far:],
            states,
            start_state,
            money,
            valued,
            _begun(rbd, logs, skip),
        )
        for r in rest_rows:
            r["period"] += so_far

    before = [r for r in plan.cash_flows if r["period"] <= so_far]
    expected = [
        r for r in before if (r["category"], r["component"]) not in skip
    ]
    as_planned = [r for r in before if (r["category"], r["component"]) in skip]
    actual = _priced_log(rbd, logs, ends[:so_far], money, skip)
    variance = _variance(actual, expected)

    by_category: Dict[str, float] = {}
    by_component: Dict[Hashable, float] = {}
    for r in variance:
        by_category[r["category"]] = (
            by_category.get(r["category"], 0.0) + r["present_value"]
        )
        if r["component"] is not None:
            by_component[r["component"]] = (
                by_component.get(r["component"], 0.0) + r["present_value"]
            )

    actual_so_far = _total(actual)
    as_planned_so_far = _total(as_planned)
    rest_npv = _total(rest_rows)
    revalued = actual_so_far + as_planned_so_far + rest_npv
    return PlanVsActual(
        now=now,
        horizon=horizon,
        discount_rate=money.given_rate,
        value_rate=money.value_rate,
        plan_npv=plan.npv,
        revalued_npv=revalued,
        change=revalued - plan.npv,
        expected_so_far=_total(expected),
        actual_so_far=actual_so_far,
        variance_so_far=_total(variance),
        undiscounted_expected_so_far=_total(expected, "undiscounted"),
        undiscounted_actual_so_far=_total(actual, "undiscounted"),
        as_planned_so_far=as_planned_so_far,
        plan_rest_npv=_total(
            [r for r in plan.cash_flows if r["period"] > so_far]
        ),
        rest_npv=rest_npv,
        variance_by_category=by_category,
        variance_by_component=by_component,
        period_ends=[float(x) for x in ends],
        expected_cash_flows=expected,
        actual_cash_flows=actual,
        variance_cash_flows=variance,
        rest_cash_flows=rest_rows,
        not_compared=[
            {"category": c, "component": n, "reason": why}
            for c, n, why in left_out
        ],
        states=states,
        derived_states=derived,
        plan=plan,
        rest=rest,
        **money.stated(),
    )
