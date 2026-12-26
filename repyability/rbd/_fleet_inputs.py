"""What a fleet is given as, checked and in the form its analyses take:
the part each component is, each member's components' states and the
stock. ``Campaign`` and ``MissionProgramme`` take them alike."""

import math
from typing import Any, Dict, Hashable, Iterable, Mapping

from repyability.rbd._model_utils import require_told
from repyability.rbd.node_state import NodeState
from repyability.utils.checks import number_or_nan, whole_number


def hashable(value: Any, what: str) -> None:
    """Raise unless ``value`` can name something."""
    try:
        hash(value)
    except TypeError:
        raise TypeError(
            f"{what} must be hashable (text, a number, a tuple), got "
            f"{value!r}."
        ) from None


def unit_state(
    member: Hashable, node: Hashable, given: Any, whose: str
) -> NodeState:
    """A component's state at the start, from an age or a ``NodeState`` of
    an age and whether it is alive; ``whose`` start it is (``"a
    campaign"``)."""
    if isinstance(given, NodeState):
        plain = NodeState(age=given.age, alive=given.alive)
        if given != plain:
            raise ValueError(
                f"Member {member!r}, component {node!r}: {whose} takes a "
                "component's age and whether it is alive, "
                f"NodeState(age=..., alive=...), got {given!r}."
            )
        return given
    age = number_or_nan(given)
    if not 0.0 <= age < math.inf:
        raise ValueError(
            f"Member {member!r}, component {node!r}: the state must be an "
            f"age (a finite number, not negative) or a NodeState, got "
            f"{given!r}."
        )
    return NodeState(age=age)


def part_names(
    parts: Any, components: Mapping[Hashable, Any], where: str
) -> Dict[Hashable, Hashable]:
    """The part each of ``components`` is: as ``parts`` says, or a part of
    its own; ``where`` the components are from (``"the legs"``)."""
    if parts is None:
        parts = {}
    if not isinstance(parts, Mapping):
        raise TypeError(
            "parts must be a mapping of each component to its part, "
            f"got {type(parts).__name__}."
        )
    for node, part in parts.items():
        if node not in components:
            raise ValueError(
                f"parts names {node!r}, which is not a component of "
                f"{where}: they are {list(components)!r}."
            )
        hashable(part, f"The part of component {node!r}")
    return {node: parts.get(node, node) for node in components}


def member_states(
    members: Mapping[Hashable, Any],
    components: Mapping[Hashable, Any],
    where: str,
    whose: str,
) -> Dict[Hashable, Dict[Hashable, NodeState]]:
    """Each member's every component's state at the start, a component
    left out being new, from the ``components``' models; ``where`` they are
    from (``"the legs"``) and ``whose`` start it is (``"a campaign"``)."""
    out: Dict[Hashable, Dict[Hashable, NodeState]] = {}
    for member, states in members.items():
        if not isinstance(states, Mapping):
            raise TypeError(
                f"Member {member!r}: the states must be a mapping of "
                "component to age or NodeState ({} for a new member), "
                f"got {type(states).__name__}."
            )
        for node in states:
            if node not in components:
                raise ValueError(
                    f"Member {member!r} has a state for {node!r}, which "
                    f"is not a component of {where}: they are "
                    f"{list(components)!r}."
                )
        out[member] = {
            node: unit_state(member, node, states.get(node, 0.0), whose)
            for node in components
        }
        for node, unit in out[member].items():
            if unit.alive:
                who = f"Component {node!r} of member {member!r}"
                require_told(components[node], 0.0, unit.age, who)
    return out


def stock_held(stock: Any, parts: Iterable[Hashable]) -> Dict[Hashable, int]:
    """How many of each of ``parts`` are held, 0 of one ``stock`` leaves
    out."""
    known = list(dict.fromkeys(parts))
    if stock is None:
        stock = {}
    if not isinstance(stock, Mapping):
        raise TypeError(
            "stock must be a mapping of each part to how many are "
            f"held, got {type(stock).__name__}."
        )
    for part, held in stock.items():
        if part not in known:
            raise ValueError(
                f"stock names {part!r}, which is no component's part: "
                f"the parts are {known!r} (parts= says which "
                "components share one)."
            )
        whole_number(held, f"The stock of part {part!r}", minimum=0)
    return {part: int(stock.get(part, 0)) for part in known}
