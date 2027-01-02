"""A component called on at 0, which may not start (a state's
``start_probability``, see :class:`~repyability.rbd.node_state.NodeState`).

With that chance it is in the rest of its state; otherwise it is down from
0, its repair just begun, as ``NodeState(alive=False)`` on the state's
calendar (:func:`possible`). The calls on several components are
independent, so an analysis from such states is the mean of those from
every joint state of the components that start and those that do not,
weighted by their chances. Each takes it without working the joint states
out one by one:

- the values over time are linear in each independent component's
  probability of being up, so they take the mean of its two curves
  (``_curves._node_curve``);
- a Markov chain starts from its states' chances, the joint states being
  among its own: the repair crews' and the first failure's
  (:func:`joint`), and a common-cause group's, member by member
  (``_ccf_chain.OverTime``);
- a first failure by a series' survival takes the chance that every
  component it needs starts (``_first_failure._all_up``);
- a simulation draws which components start, one uniform each from a
  stream of their own (:func:`drawn`), and is from then on the
  simulation from the joint state it drew.

So what asks whether a component is up at 0 asks for the chance
(:func:`up_chance`), not for its state's ``alive`` alone, which says that
it was called on.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import (
    Callable,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)

from repyability.rbd.node_state import NodeState


@dataclass(frozen=True, repr=False)
class DidNotStart(NodeState):
    """Down from 0, as it did not start when it was called on, which says
    nothing of the time ``before`` (the rest of its state does): no test found
    a failure of it, as one did of a unit whose failures are hidden and that is
    given as down."""

    before: NodeState = field(default=NodeState(), compare=False)


def as_before(state: Optional[NodeState]) -> Optional[NodeState]:
    """What ``state`` says of the time before 0."""
    return state.before if isinstance(state, DidNotStart) else state


def up_chance(state: Optional[NodeState]) -> float:
    """The chance that a component given ``state`` (None: new) is up at 0,
    but for a failure its tests have not found."""
    if state is None:
        return 1.0
    return float(state.start_probability) if state.alive else 0.0


def possible(state: NodeState) -> List[Tuple[float, NodeState]]:
    """The states a component given ``state`` may be in at 0, each with
    its chance: ``state`` itself, but where it may fail to start, the rest
    of it, and down with its repair just begun."""
    chance = state.start_probability
    if chance == 1.0:
        return [(1.0, state)]
    starts = replace(state, start_probability=1.0)
    fails = DidNotStart(
        alive=False, since_scheduled=state.since_scheduled, before=starts
    )
    each = [(float(chance), starts), (1.0 - float(chance), fails)]
    return [(own, one) for own, one in each if own > 0.0]


@contextmanager
def in_one(node, state: NodeState, one: NodeState) -> Iterator[None]:
    """Check, or work out, component ``node`` in ``one`` of the states it
    may be in given ``state`` (see ``possible``). What is raised of it down
    because it failed to start names its ``start_probability``: a
    component that cannot be down at 0 cannot be one that may fail to
    start."""
    try:
        yield
    except (ValueError, NotImplementedError) as error:
        if one.alive or not state.alive:
            raise
        raise type(error)(
            f"Component {node!r} may fail to start (its start_probability "
            f"is {state.start_probability:g}), and is then down from 0 with "
            "its repair just begun, which is refused here: leave its "
            f"start_probability at 1. The reason: {error}"
        ) from None


def require_crews(states: Iterable[NodeState], crews: int) -> None:
    """Raise if more of the components in ``states``, each served by the
    ``crews`` repair crews, are down at 0, or may be, than there are
    crews: their repairs are under way, and a state does not say which
    jobs wait."""
    chances = [up_chance(state) for state in states]
    down = sum(chance == 0.0 for chance in chances)
    unsure = sum(0.0 < chance < 1.0 for chance in chances)
    if down + unsure <= crews:
        return
    raise ValueError(
        f"{down + unsure} components are down at the start, in repairs or "
        "maintenance going on"
        + (f", or may fail to start ({unsure})" if unsure else "")
        + f", which takes more than the {crews} repair crew(s): a state "
        "does not say which jobs wait."
        + (
            " Give a start_probability below 1 to no more components than "
            "the crews left."
            if unsure
            else ""
        )
    )


def joint(
    states: Sequence[Optional[NodeState]],
) -> List[Tuple[float, Tuple[int, ...]]]:
    """Which of the components in ``states`` (None: new) are down at 0, as
    their places in it, with the chance of each such set: one set for
    certain, unless some may fail to start."""
    out: List[Tuple[float, Tuple[int, ...]]] = [(1.0, ())]
    for place, state in enumerate(states):
        up = up_chance(state)
        out = [
            (chance * own, down + more)
            for chance, down in out
            for own, more in ((up, ()), (1.0 - up, (place,)))
            if own > 0.0
        ]
    return out


def drawn(
    states: dict, uniform: Callable[[tuple], float], path: tuple = ()
) -> dict:
    """The components' ``states`` (checked by ``_curves._states``, which
    gives one sure not to start as down) at the start of a simulation,
    given which of those called on start: each is in the rest of its state
    if the uniform for its place (``uniform(path + (node,))``, the path
    down through nested RBDs) is below its ``start_probability``, else
    down."""
    out = {}
    for node, state in states.items():
        place = path + (node,)
        if isinstance(state, dict):
            state = drawn(state, uniform, place)
        elif state.start_probability < 1.0:
            (chance, starts), (_, fails) = possible(state)
            state = starts if uniform(place) < chance else fails
        out[node] = state
    return out
