"""The values of components that are tied together with no crews to wait for:
the chain of the states of each set of them that dependencies tie together
(see ``dependencies``, whose rules it follows), and of a common-cause group
whose members' lives or repairs are not exponential.

A component that stops or fails for want of others, or whose life runs
faster without them, is not independent of them. Such a component, with
everything it depends on and everything else tied to that, is a set apart
(``dependencies.clusters``), independent of the rest of the diagram: a
``TiedGroup``, which the exact methods take as they
take a common-cause group (``RepairableRBD._joint_groups``, see
``_ccf_groups``), given which of its members are up together. That comes
from the members' Markov chain, built as the repair crews' is
(``_crew_chain``) with a crew for every job, where their lives are
exponential and their repairs exponential or of no time. Where any other is
among them, how far each life and each repair has gone is followed too
(``_worn_chain``). It takes components that are a life and a repair alone; any
other set is left to the simulations.

A common-cause group has a chain of its own where its members' lives and
repairs are exponential (``_ccf_chain``). One whose failures are revealed
comes here where they are not (``built_here``): the members of a ``Shocks``
group, whose shocks strike beside the members' own lives, may wear, and those
of any other, which splits a constant failure rate, may have repairs of any
length.

A member's own values are those of its own state in the chain
(``seen_alone``).
"""

from functools import partial
from typing import (
    Any,
    Callable,
    Hashable,
    List,
    NamedTuple,
    NoReturn,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _ccf_chain,
    _ccf_states,
    _crew_chain,
    _starts,
    _worn_chain,
)
from repyability.rbd._common import _constant_rate, _repair_rate
from repyability.rbd._events import MARKOV
from repyability.rbd.ccf import Shocks
from repyability.rbd.dependencies import Ties, clusters, more_than_a_unit

#: The most states a set's chain is followed over time for: its states'
#: probabilities are kept at every step.
MAX_OVER_TIME = 4_096

JOINTLY = (
    " Components tied together by dependencies are taken jointly, from the "
    "Markov chain of their states"
)
FOLLOWED = (
    " (with how far each life and each repair has gone, where these are not "
    "exponential)"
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


def built_here(rbd, group) -> bool:
    """Whether a joint group's chain is this module's: one of components tied
    together, or a common-cause group that it takes and whose members' lives
    or repairs are not all exponential."""
    if is_tied(group):
        return True
    if rbd._crews_couple() or not wears(rbd, group):
        return False
    return not any(
        member in rbd._inspection
        or more_than_a_unit(rbd, member, causes=False) is not None
        or (
            _constant_rate(rbd.components[member].reliability) is None
            and not isinstance(group.model, Shocks)
        )
        for member in group.members
    )


def wears(rbd, group) -> bool:
    """Whether a life or a repair of a joint group's members is not
    exponential, so that how far it has gone is followed too."""
    return rbd._in_stages or any(
        not isinstance(component, type(rbd))
        and (
            _constant_rate(component.reliability) is None
            or _repair_rate(component.time_to_replace) is None
        )
        for component in (rbd.components[member] for member in group.members)
    )


def how(rbd, group) -> str:
    """How a member's own values are found, and the system's with it, in a
    route's words."""
    if not wears(rbd, group):
        return "the Markov chain of the components it is tied to"
    others = (
        "the components it is tied to"
        if is_tied(group)
        else "its common-cause group's members"
    )
    return f"the states of {others}{FOLLOWED}"


def jointly(rbd) -> str:
    """How the sets of tied components are taken, in a route's words."""
    worn = any(wears(rbd, group) for group in rbd._tied_groups)
    return JOINTLY + (FOLLOWED if worn else "")


def _why(rbd, group) -> str:
    """Why the members have a chain, in words."""
    if is_tied(group):
        return (
            f"Components {list(group.members)} are tied together by "
            "dependencies (the lives of some depend on others being up)"
        )
    return f"Components {list(group.members)} are in a common-cause group"


def require(rbd, group) -> None:
    """Raise, saying why and what to do, if the members' chain does not take
    them."""

    def refuse(why: str) -> NoReturn:
        raise NotImplementedError(
            f"{_why(rbd, group)}, and their exact values come from a Markov "
            f"chain of them all: {why}. Estimate the values by simulation, "
            "with availability() or cost()."
        )

    if rbd._crews_couple():
        refuse(
            "with limited repair crews they wait for a crew with the other "
            "components, which that chain does not follow (the crews' own "
            "takes them in where it works the values out)"
        )
    for member in group.members:
        what = more_than_a_unit(rbd, member, causes=is_tied(group))
        if what is not None:
            refuse(
                "it takes components with a life and a repair of their own, "
                f"and no more, and component {member!r} {what}"
            )
    if wears(rbd, group):
        _worn_chain.require(rbd, list(group.members), refuse)
    elif _chain(rbd, group) is None:
        refuse(
            f"here it has more than the {_crew_chain.MAX_STATES:,} states "
            "it is solved for"
        )


def _chain(rbd, group) -> Optional[_crew_chain.CrewChain]:
    """The Markov chain of tied components with exponential lives and repairs
    and its long run, solved once and kept, its states enumerated once
    whatever their rates; None where it has too many states."""
    count = len(group.members)
    key = ("tied", group.members)
    kept = rbd._cache.kept("crew_chains")
    if key not in kept:
        components = [rbd.components[member] for member in group.members]
        lives = [_constant_rate(c.reliability) for c in components]
        repairs = [_repair_rate(c.time_to_replace) for c in components]
        moves = rbd._cache.kept("crew_moves")
        shapes = tuple(map(_crew_chain.shape, repairs))
        alike = (*key, group.model.key(), shapes)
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


def chain(rbd, group, each: bool = False) -> _crew_chain.CrewChain:
    """The members' chain and its long run; raise if there is none
    (see ``require``). (``each``: see ``_worn_chain.of``.)"""
    require(rbd, group)
    if wears(rbd, group):
        nodes = list(group.members)
        return _worn_chain.of(rbd, nodes, _why(rbd, group), each=each)
    found = _chain(rbd, group)
    assert found is not None  # refused (see ``require``)
    return found


def states(rbd, group, each: bool = False) -> _ccf_states.GroupStates:
    """The members' joint states in the long run: those they can come
    to."""
    solved = chain(rbd, group, each)
    return _ccf_states.GroupStates(
        group.members, ~solved.up, solved.probabilities[None, :]
    )


def at_start(rbd, group, states: dict) -> Any:
    """The probability of each of the members' joint states at 0: every
    one up, or as ``states`` has them (each up or in a repair by its
    chance, or all in their long run); or, where their lives or repairs are
    not exponential, them as they are followed from then
    (``_worn_chain.OverTime``). Raise if their chain is not followed over time
    from there."""
    solved = chain(rbd, group)
    where = (
        f"{_why(rbd, group)}, and their states over time come from their "
        "Markov chain"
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
        if solved.worn is not None:
            return solved.worn.late
        return solved.probabilities
    if solved.worn is not None:
        try:
            return _worn_chain.started(rbd, solved, starts)
        except KeyError:
            _never(where)
    ups = np.array([_starts.up_chance(start) for start in starts.values()])
    out = np.where(solved.up, ups, 1.0 - ups).prod(axis=1)
    if abs(out.sum() - 1.0) > 1e-12:
        _never(where)
    return out


def _never(where: str) -> NoReturn:
    """Raise that the chain never comes to the start it is given."""
    raise NotImplementedError(
        f"{where}, which never comes to a state that the ones given "
        "start them in: with one down that stands still while another "
        "is, or whose repair takes no time. Start them up, or simulate "
        "with availability()."
    )


def moves(solved: _crew_chain.CrewChain, often: Callable) -> _ccf_chain.Moves:
    """The moves of the members' chain, made as ``often`` says at given
    times."""
    source, target, _, whose = solved.transitions
    own = whose < len(solved.nodes)
    return _ccf_chain.Moves(
        np.where(own, whose, _ccf_chain.SHARED),
        source,
        target,
        solved.struck() > 0.0,
        often,
    )


def settled_moves(solved: _crew_chain.CrewChain) -> _ccf_chain.Moves:
    """The same in the long run."""
    source, _, rates, _ = solved.transitions
    often = (solved.probabilities[source] * rates)[None, :]
    return moves(solved, lambda x, summed: often)


def over_time(rbd, group, states: dict) -> _ccf_chain.OverTime:
    """The members' joint states over time (see ``_ccf_chain.OverTime``),
    from every one up at 0, or from their ``states`` (see ``at_start``)."""
    from repyability.rbd import _curves

    solved, start = chain(rbd, group), at_start(rbd, group, states)
    followed: Any
    if solved.worn is not None:
        followed = _worn_chain.Every(start)
    else:
        followed = _curves._uniformized(
            f"{_why(rbd, group)}, and their",
            solved.generator,
            start,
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
    out._chain, out.down = followed, down
    if solved.worn is not None:
        every = _worn_chain.Every(start, made=True)

        def often(x: np.ndarray, summed: bool) -> np.ndarray:
            return every.paces(x) if summed else every.values(x)

    else:
        source, _, rates, _ = solved.transitions

        def often(x: np.ndarray, summed: bool) -> np.ndarray:
            return out.raw(x)[:, source] * rates

    out.moves = moves(solved, often)
    return out


class Member:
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
        start: Any,
    ):
        self.reliability = component.reliability
        self.time_to_replace = component.time_to_replace
        self.states = solved.states
        self._generator = solved.generator
        self._steady = solved.probabilities
        self._up = solved.up[:, place].astype(float)
        self._failures = solved.failures()[:, place]
        self._start = start
        self._chain, self._place = solved, place

    def followed(self) -> Any:
        """Its chain over time, as ``_chain_transient.ChainCurve`` takes it,
        where how far its set's lives and repairs have gone is followed; None
        where its rates say all."""
        if self._chain.worn is None:
            return None
        fails = self._chain.counted(self._chain.struck()[:, self._place])
        return _worn_chain.Columns(
            self._start, [self._up, fails, fails, 1.0 - self._up]
        )

    def _starting(self, now) -> Any:
        """The probability of each of the set's states at 0, which has the
        member's own state, ``now``, in it."""
        return self._start


def seen_alone(rbd, group, node, states: Optional[dict] = None):
    """The diagram a member's own values are worked out on: a view of
    ``rbd`` with the member in its place as its set's chain has it (see
    ``Member``), and the set no longer a joint one. Over time (with
    ``states``) it starts as the set does."""
    from repyability.rbd.rbd import _Cache

    member = Member(
        chain(rbd, group),
        group.members.index(node),
        rbd.components[node],
        None if states is None else at_start(rbd, group, states),
    )
    view = rbd._shallow_copy(*_Cache.__slots__)
    view.components = {**rbd.components, node: member}
    view._standby = {**rbd._standby, node: MARKOV}
    view._tied_groups = [g for g in rbd._tied_groups if g is not group]
    view.ccf_groups = [g for g in rbd.ccf_groups if g is not group]
    return view


def group_of(rbd, node) -> Optional[TiedGroup]:
    """The set of tied components ``node`` is in, or None."""
    return next((g for g in rbd._tied_groups if node in g.members), None)
