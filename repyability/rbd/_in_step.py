"""Components that never lose step with each other, in the long run.

The long-run values take the components as independent, each up for its own
share of the time whatever the others do. Chance makes them so: where a
life or a repair varies, components that started together drift apart until
where one is in its cycle says nothing of where another is. A component
whose cycles are made of fixed times alone never drifts. Two of them, both
up for 10 hours and down for 2, new together, are down together for ever;
and one beside work done on a calendar keeps its place on that calendar.

What the long-run formulas give is then the average over every way that
they could be in step, and not the value of the way they start in. So the
grid that every such value is averaged over (``_long_run._long_run_cells``)
asks here, and one warning is given a call of a public method
(``begin``, ``end``), however many diagrams it works out on the way.

Over a window a component's place in its cycle is followed. One whose every
cycle lasts the same fails at times known exactly, which are taken together
with every other's (``_windows._atom_groups``); where a cycle lasts one of
several fixed times, by chance, only its first failure is, so the counts say
so too (``warn_counts``).
"""

import math
import warnings
from contextvars import ContextVar, Token
from typing import Collection, Hashable, List, Optional

from repyability.rbd._common import _fixed_length, _repair_rate
from repyability.rbd._model_utils import model_ff
from repyability.rbd._repair_delay import DelayedRepair, _lengths
from repyability.rbd.degrading_node import DegradingNode
from repyability.utils.wrappers import outside_level

#: Whether the public call going on has warned; None outside one.
_SAID: ContextVar[Optional[List[bool]]] = ContextVar("in_step", default=None)


def begin() -> Optional[Token]:
    """A public method is called: what ``end`` takes as it returns, or None
    within another's call."""
    return _SAID.set([]) if _SAID.get() is None else None


def end(token: Optional[Token]) -> None:
    """The call that ``begin`` gave ``token`` for is over."""
    if token is not None:
        _SAID.reset(token)


def _is_fixed(time) -> bool:
    """Whether a time, a model, is a fixed one, or one of several fixed ones
    by chance (dead on arrival or 10 hours, say)."""
    if isinstance(time, DelayedRepair):
        return _is_fixed(time.delay) and _is_fixed(time.repair)
    if isinstance(time, DegradingNode):
        return all(_is_fixed(stage) for _, stage in time.stages)
    return bool(_lengths(time))


def _failing(rbd, node) -> float:
    """The chance that a cycle of a component under age replacement, or that is
    restored partly at an age, ends in a failure."""
    from repyability.rbd import _long_run

    schedule = rbd._preventive[node]
    if node in rbd._restoring:
        return _long_run._served_cycle(rbd, node).failures
    life = rbd.components[node].reliability
    return float(model_ff(life, schedule.interval))


def _keeps_step(rbd, node) -> bool:
    """Whether every cycle of a component is made of fixed times: whichever
    of its failure and its age replacement may end its time up, and the time
    down that follows. One replaced or tested on a calendar goes by that."""
    component = rbd.components[node]
    if node in rbd._inspection or not hasattr(component, "time_to_replace"):
        return False
    life, repair = component.reliability, component.time_to_replace
    schedule = rbd._preventive.get(node)
    if schedule is None:
        return _is_fixed(life) and _is_fixed(repair)
    if schedule.policy != "age":
        return False
    failed = _failing(rbd, node)
    fails = failed == 0.0 or (_is_fixed(life) and _is_fixed(repair))
    replaced = schedule.duration is None or _is_fixed(schedule.duration)
    return fails and (failed == 1.0 or replaced)


def _varies(rbd, node) -> bool:
    """Whether the cycles of a component that keeps step have failures, and
    last one of several times by chance."""
    component, schedule = rbd.components[node], rbd._preventive.get(node)
    life = component.reliability
    if schedule is not None and not _failing(rbd, node) > 0.0:
        return False
    return _fixed_length(life) is None or (
        _fixed_length(component.time_to_replace) is None
        and _repair_rate(component.time_to_replace) != math.inf
    )


def _in(rbd, several: bool = False) -> List[str]:
    """The components that keep step, by name, those of nested RBDs too;
    with ``several``, those of them whose cycles vary (``_varies``)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    found: List[str] = []
    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            inside = _in(component, several)
            found += [f"{name} of {node!r}" for name in inside]
        elif _keeps_step(rbd, node) and (not several or _varies(rbd, node)):
            found.append(repr(node))
    return found


def _on_calendar(rbd) -> bool:
    """Whether work is done on a calendar, in a nested RBD too."""
    from repyability.rbd import _long_run, _shutdowns
    from repyability.rbd.repairable_rbd import RepairableRBD

    return bool(
        rbd._inspection or _long_run._block_nodes(rbd) or _shutdowns.timed(rbd)
    ) or any(
        isinstance(component, RepairableRBD) and _on_calendar(component)
        for component in rbd.components.values()
    )


def warn(rbd, copied: Collection[Hashable] = ()) -> None:
    """Warn, once a call, if a long-run value of the diagram takes as
    independent components that never lose step with each other or with a
    calendar; ``copied`` are those that may be given copies."""
    names = _in(rbd)
    copies = any(repr(node) in names for node in copied)
    _say(
        rbd,
        names,
        copies,
        "This long-run value is the average over every way they could be in "
        "step, and not that of the way they start in. For that, ask over a "
        "window from the state they start in: mission_availability() for "
        "the time up, expected_events() for the failures too.",
    )


def warn_counts(rbd) -> None:
    """Warn, once a call, if the system's events over a window take
    components that keep step as failing at times of their own, where they
    fail together: those whose cycles last one of several fixed times (one of
    a single length has every failure at its exact time, see
    ``FixedCycleCurve``)."""
    names = _in(rbd)
    if _in(rbd, several=True):
        _say(
            rbd,
            names,
            False,
            "Some of those times are one of several by chance, and then only "
            "a first failure is counted as at an exact time: the system's "
            "expected failures and planned outages take the later ones as "
            "never at one instant. Count them by simulation: "
            "simulate_timelines(), or the system_failures of "
            "availability().",
        )


def _say(rbd, names: List[str], copies: bool, what: str) -> None:
    """The warning about the components ``names``, if there is any other or
    a calendar (or ``copies`` of one) for them to keep step with."""
    said = _SAID.get()
    if said or not names:
        return
    calendar = _on_calendar(rbd)
    if len(names) < 2 and not copies and not calendar:
        return
    if said is not None:
        said.append(True)
    listed = ", ".join(names[:5])
    if len(names) > 5:
        listed += f" and {len(names) - 5} more"
    beside = "each other"
    if len(names) < 2:
        beside = "its copies" if copies else "the work done on a calendar"
    elif calendar:
        beside += " and with the work done on a calendar"
    warnings.warn(
        f"The cycles of component(s) {listed} are made of fixed times alone "
        "(a life known exactly, or a replacement at an age that none fails "
        "before, and a repair of a fixed length or none), so they never "
        f"lose step with {beside}. {what}",
        UserWarning,
        stacklevel=outside_level(),
    )
