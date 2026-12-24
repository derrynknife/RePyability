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
"""

import warnings
from contextvars import ContextVar, Token
from typing import Collection, Hashable, List, Optional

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
    failed = float(model_ff(life, schedule.interval))
    fails = failed == 0.0 or (_is_fixed(life) and _is_fixed(repair))
    replaced = schedule.duration is None or _is_fixed(schedule.duration)
    return fails and (failed == 1.0 or replaced)


def _in(rbd) -> List[str]:
    """The components that keep step, by name, those of nested RBDs too."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    found: List[str] = []
    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            found += [f"{name} of {node!r}" for name in _in(component)]
        elif _keeps_step(rbd, node):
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
    said = _SAID.get()
    if said:
        return
    names = _in(rbd)
    copies = [node for node in copied if repr(node) in names]
    calendar = _on_calendar(rbd)
    if not names or (len(names) < 2 and not copies and not calendar):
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
        f"lose step with {beside}. This long-run value is the average over "
        "every way they could be in step, and not that of the way they "
        "start in. For that, ask over a window from the state they start "
        "in: mission_availability() for the time up, or a simulation, "
        "availability(), for the failures too.",
        UserWarning,
        stacklevel=outside_level(),
    )
