"""The exact values of components whose lives depend on others: the Markov
chain of each set of them that dependencies tie together (see
``dependencies``, whose rules it follows).

A component that stops or fails for want of others, or whose life runs
faster without them, is not independent of them. Such a component, with
everything it depends on and everything else tied to that, is a set apart
(``dependencies.clusters``), independent of the rest of the diagram: a
``TiedGroup``, which the exact methods take as they
take a common-cause group (``RepairableRBD._joint_groups``, see
``_ccf_groups``), given which of its members are up together. That comes
from the members' Markov chain, built as the repair crews' is
(``_crew_chain``) with a crew for every job. It needs lives that are
exponential, and repairs that are exponential or take no time, of
components that are a life and a repair alone; any other set is left to
the simulations.

A member's own values are those of its own state in the chain
(``seen_alone``).
"""

from functools import partial
from typing import Hashable, List, NamedTuple, NoReturn, Optional, Tuple

import numpy as np

from repyability.rbd import _ccf_chain, _ccf_states, _crew_chain, _starts
from repyability.rbd._common import _constant_rate, _repair_rate
from repyability.rbd._events import MARKOV
from repyability.rbd.dependencies import Ties, clusters, more_than_a_unit

#: The most states a set's chain is followed over time for: its states'
#: probabilities are kept at every step.
MAX_OVER_TIME = 4_096

#: How a member's own values are found, and the system's with it.
HOW = "the Markov chain of the components it is tied to by dependencies"
JOINTLY = (
    " Components tied together by dependencies are taken jointly, from the "
    "Markov chain of their states."
)


class TiedGroup(NamedTuple):
    """The components of a set tied together (``members``, in the
    diagram's order), and how their lives depend on each other
    (``model``)."""

    members: Tuple[Hashable, ...]
    model: Ties


def tied_groups(rbd) -> List[TiedGroup]:
    """A built diagram's sets of components that its dependencies tie
    together."""
    return [
        TiedGroup(members, Ties(members, rbd.dependencies))
        for members in clusters(list(rbd.components), rbd.dependencies)
    ]


def is_tied(group) -> bool:
    """Whether a joint group is one of these, and not a common-cause
    group."""
    return isinstance(group, TiedGroup)


def rates(rbd, group) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """The members' failure rates and repair rates (``inf`` for a repair in
    no time), for their chain. Raise, saying why and what to do, if it does
    not take them."""

    def refuse(why: str) -> NoReturn:
        raise NotImplementedError(
            f"Components {list(group.members)} are tied together by "
            "dependencies (the lives of some depend on others being up), "
            "and their exact values come from a Markov chain of them all: "
            f"{why}. Estimate the values by simulation, with availability() "
            "or cost()."
        )

    if rbd._crews_couple():
        refuse(
            "with limited repair crews they wait for a crew with the other "
            "components, which that chain does not follow (the crews' own "
            "takes them in where it works the values out)"
        )
    lives: List[float] = []
    repairs: List[float] = []
    for member in group.members:
        what = more_than_a_unit(rbd, member)
        if what is not None:
            refuse(
                "it takes components with a life and a repair of their own, "
                f"and no more, and component {member!r} {what}"
            )
        component = rbd.components[member]
        life = _constant_rate(component.reliability)
        if life is None:
            refuse(
                "it needs exponential lives (a constant failure rate), and "
                f"the life of component {member!r} is not"
            )
        repair = _repair_rate(component.time_to_replace)
        if repair is None:
            refuse(
                "it needs exponential repair times (or instant repair), and "
                f"the repair times of component {member!r} are not"
            )
        lives.append(life)
        repairs.append(repair)
    chain = _chain(rbd, group, tuple(lives), tuple(repairs))
    if chain is None:
        refuse(
            f"here it has more than the {_crew_chain.MAX_STATES:,} states "
            "it is solved for"
        )
    return tuple(lives), tuple(repairs)


def _chain(
    rbd, group, lives: Tuple[float, ...], repairs: Tuple[float, ...]
) -> Optional[_crew_chain.CrewChain]:
    """The members' Markov chain and its long run, solved once for each set
    of rates and kept, its states enumerated once for them all; None where
    it has too many."""
    count = len(group.members)
    key = ("tied", group.members, group.model.key(), lives, repairs)
    kept = rbd._cache.kept("crew_chains")
    if key not in kept:
        moves = rbd._cache.kept("crew_moves")
        alike = (*key[:3], tuple(map(_crew_chain.shape, repairs)))
        solved = _crew_chain.solve(
            group.members,
            lives,
            repairs,
            [0.0] * count,
            crews=count,
            limit=_crew_chain.MAX_STATES + 1,
            ties=group.model,
            moves=moves.get(alike),
        )
        moves[alike] = solved.moves
        kept[key] = None if solved.probabilities is None else solved
    return kept[key]


def chain(rbd, group) -> _crew_chain.CrewChain:
    """The members' Markov chain and its long run; raise if there is none
    (see ``rates``)."""
    found = _chain(rbd, group, *rates(rbd, group))
    assert found is not None  # refused (see ``rates``)
    return found


def states(rbd, group) -> _ccf_states.GroupStates:
    """The members' joint states in the long run: those they can come
    to."""
    solved = chain(rbd, group)
    return _ccf_states.GroupStates(
        group.members, ~solved.up, solved.probabilities[None, :]
    )


def at_start(rbd, group, states: dict) -> np.ndarray:
    """The probability of each of the members' joint states at 0: every
    one up, or as ``states`` has them (each up or in a repair by its
    chance, or all in their long run). Raise if their chain is not
    followed over time from there."""
    solved = chain(rbd, group)
    where = (
        f"Components {list(group.members)} are tied together by "
        "dependencies, and their states over time come from their Markov "
        "chain"
    )
    if len(solved.states) > MAX_OVER_TIME:
        raise NotImplementedError(
            f"{where}, whose {len(solved.states):,} states are more than "
            f"the {MAX_OVER_TIME:,} it is followed for. Simulate with "
            "availability()."
        )
    starts = {member: states.get(member) for member in group.members}
    settled = [m for m, start in starts.items() if start and start.stationary]
    if settled:
        if len(settled) < len(starts):
            raise NotImplementedError(
                f"{where}: {settled} start in their long-run state and the "
                "others do not, and the long run is a joint one. Give every "
                "one of them a stationary state (state='stationary'), or "
                "none."
            )
        return solved.probabilities
    ups = np.array([_starts.up_chance(start) for start in starts.values()])
    out = np.where(solved.up, ups, 1.0 - ups).prod(axis=1)
    if abs(out.sum() - 1.0) > 1e-12:
        raise NotImplementedError(
            f"{where}, which never comes to a state that the ones given "
            "start them in: with one down that stands still while another "
            "is, or whose repair takes no time. Start them up, or simulate "
            "with availability()."
        )
    return out


def over_time(rbd, group, states: dict) -> _ccf_chain.OverTime:
    """The members' joint states over time (see ``_ccf_chain.OverTime``),
    from every one up at 0, or from their ``states`` (see ``at_start``)."""
    from repyability.rbd import _curves

    solved = chain(rbd, group)
    sources, targets, moving, whose = solved.transitions
    followed = _curves._uniformized(
        f"Components {list(group.members)} are tied together by "
        "dependencies, and their",
        solved.generator,
        at_start(rbd, group, states),
        solved.probabilities,
        np.identity(len(solved.states)),
    )
    down = ~solved.up
    out = _ccf_chain.OverTime(
        group.members,
        partial(_ccf_states.GroupStates, group.members, down),
        followed.settle,
        None,
    )
    out._chain = followed
    out.down, out.combination = down, np.arange(len(down))
    out.failing = solved.failing()
    out.moves = [
        (i, sources[mine], targets[mine], moving[mine])
        for i in range(len(group.members))
        for mine in [whose == i]
    ]
    return out


class _Member:
    """A member of a set of tied components by itself, as the exact methods
    read a ``MarkovComponent``: the set's chain, from ``start``, working in
    the states the member is up in, and failing at the rate it does in
    each. Its repairs are its ``component``'s."""

    capacity = None

    def __init__(
        self,
        solved: _crew_chain.CrewChain,
        place: int,
        component,
        start: Optional[np.ndarray],
    ):
        self.reliability = component.reliability
        self.time_to_replace = component.time_to_replace
        self.states = solved.states
        self._generator = solved.generator
        self._steady = solved.probabilities
        self._up = solved.up[:, place].astype(float)
        self._failures = solved.failures()[:, place]
        self._start = start

    def _starting(self, now) -> Optional[np.ndarray]:
        """The probability of each of the set's states at 0, which has the
        member's own state, ``now``, in it."""
        return self._start


def seen_alone(rbd, group, node, states: Optional[dict] = None):
    """The diagram a member's own values are worked out on: a view of
    ``rbd`` with the member in its place as its set's chain has it (see
    ``_Member``), and the set no longer a joint one. Over time (with
    ``states``) it starts as the set does."""
    from repyability.rbd.rbd import _Cache

    member = _Member(
        chain(rbd, group),
        group.members.index(node),
        rbd.components[node],
        None if states is None else at_start(rbd, group, states),
    )
    view = rbd._shallow_copy(*_Cache.__slots__)
    view.components = {**rbd.components, node: member}
    view._standby = {**rbd._standby, node: MARKOV}
    view._tied_groups = [g for g in rbd._tied_groups if g is not group]
    return view


def group_of(rbd, node) -> Optional[TiedGroup]:
    """The set of tied components ``node`` is in, or None."""
    return next((g for g in rbd._tied_groups if node in g.members), None)
