"""Reliability and mean time to the first system failure of a
``RepairableRBD``.

The probability that the system runs to ``t`` without a failure, and the
mean time until the first one, differ from a non-repairable diagram's: a
component can fail and be repaired while its partner in a redundant pair
keeps the system up. Three routes cover what they can, the first two exact:

- **Series structures** (every component a cut set of one). No repair
  can happen before the first system failure, since the first failure of
  any component is one of the system. So ``R(t) = prod_i R_i(t)``, each
  from the component's state at 0, whatever its life distribution.
- **Exponential lives and repairs** (or instant repairs), with any
  number of repair crews. The components' joint states form a Markov
  chain (the crews' chain of ``_crew_chain``, which has one crew per
  component when the diagram has no limit). Making the states where the
  system is down absorbing, ``R(t)`` is the chain's probability of not
  having been absorbed by ``t``, followed by uniformization
  (``p(t) 1 = E[s_N]``, ``s_k = p(0) P^k 1`` and ``N`` Poisson with mean
  ``L t``, as in ``_chain_transient``) or, for a small chain that would
  take many steps, by doubling, and the mean time to absorption is
  one linear solve over the states where the system is up. A component
  repaired in no time can take the system down for an instant alone, which
  is a failure of it and no state of the chain: the chain ends at such a
  failure too (``_failures_mended``). An Erlang's life or repair (a gamma of
  a whole shape) is so many exponential ones in a row, and in the chain too.
- **Any other lives and repairs**, in the same chain, how far each life and
  repair under way has gone followed over time (``_any_lives``): closer and
  closer, until two levels in a row agree to ``rtol``.

The last two take each redundant part of the structure on its own
(``_factors``): the first failure of independent parts in series is the
first of theirs.

A sub-system (a nested ``RepairableRBD``) with nothing coupling it to
the rest (no repair crews or call-out of its own or around it, no
common-cause, maintenance or shutdown groups in it) is the same, to its
first failure, as its components drawn into the diagram in its place,
each as ``(node, component)``: ``_flat`` draws it so for these two
methods, and the routes above take the drawn diagram.

A component whose life others change (the diagram's ``dependencies``:
one that stops or fails for want of them, or wears faster without them)
is in one chain with them (``dependencies.Ties``), whatever the structure:
its series factors are independent only once those that a dependency ties
are taken as one (``_modules``). What fails the system alone is up until
the first failure, and so is all that it needs, so neither ties anything
(``_felt``).

Tests and planned replacements at an interval have a chain of their own, which
is followed from one of their dates to the next (``_first_failure_dates``).

Everything else (maintenance on condition or in groups, a redundant unit that
may be dead on arrival, a common-cause or standby group whose units are not
exponential, a coupled sub-system) is simulated on request:
``method="simulate"`` reads each history's first failure off
``simulate_timelines``.

Wherever the expected events are worked out, the first failure is also
bracketed (``first_failure_bounds``). With ``F(t)`` the probability that
the system has failed by ``t`` (or was down at the start), ``Q(t)`` its
unavailability, ``W(t)`` its expected failures in ``[0, t)`` and ``D`` the
chance that it is down in the state it starts from (``_at_start``): a
system down at ``s <= t`` has failed by ``t``, so ``F(t) >= Q(s)``; and
one that was up at the start has as its first failure one of those
counted, so ``F(t) <= D + W(t)``. ``Q(0)`` is no part of the second: a new
unit that is dead on arrival fails at 0, and is counted there.
The first holds only while every outage is a failure: a diagram that can
be down for planned work (maintenance, tests or shuts that take time) can
be down without having failed, and its upper bound is 1. The mean's lower
bound is the integral of ``max(0, 1 - D - W(t))``.
"""

import copy
import math
import warnings
from collections import Counter
from contextlib import contextmanager
from functools import partial
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    List,
    NamedTuple,
    NoReturn,
    Optional,
    Tuple,
    Union,
)

import numpy as np

from repyability.rbd import (
    _any_lives,
    _ccf_groups,
)
from repyability.rbd import _crew_chain as crew_chain
from repyability.rbd import (
    _crews,
    _curves,
    _first_failure_dates,
    _overrides,
    _phase_type,
    _requirements,
    _shutdowns,
    _starts,
    _unplanned,
)
from repyability.rbd._chain_transient import (
    _MARGIN,
    _SPREAD,
    Doubled,
    _past,
    _poisson,
)
from repyability.rbd._common import (
    _cdf_from,
    _cdf_values,
    _constant_rate,
    _repair_rate,
)
from repyability.rbd._exponentials import Time, at_rate, begun, time_of
from repyability.rbd._mean_lifetime import (
    _integrate,
    mean_lifetime,
    model_knots,
)
from repyability.rbd._model_utils import (
    before_nudge,
    dead_apart,
    is_nudged,
    never_fails,
    nudged,
)
from repyability.rbd._repair_delay import DelayedRepair
from repyability.rbd.dependencies import (
    Cascade,
    Ties,
    by_dependent,
    needed_by,
    speed_range,
    tied,
    within,
)
from repyability.rbd.modular import NODE, SERIES, GraphStructure
from repyability.rbd.results import ConfidenceInterval, FirstFailureBounds
from repyability.rbd.routes import (
    NUMERICAL,
    REFUSED,
    AnalysisRoute,
    refusal,
)
from repyability.utils.checks import (
    is_number,
    nonnegative_times,
    one_of,
    simulation_options,
)
from repyability.utils.vectors import dot, just_after

#: The most steps uniformization takes, and the most work (steps times the
#: chain's transitions) it does before the chain is given up on.
MAX_STEPS = 2_000_000
MAX_WORK = 1e10
#: The most states of a chain that is followed by doubling, which works on
#: whole matrices; and what a step of uniformization costs beside the
#: chain's transitions, counted in them.
MAX_DOUBLED = 512
_A_STEP = 10_000
#: The most states of a chain whose lives and repairs have phases of their
#: own (an Erlang's).
MAX_PHASE_STATES = 400_000
#: The least probability that a value's accuracy is sized by.
_FLOOR = 1e-12
#: How the exact values are worked out (``_require_exact``).
AS_SERIES, AS_CHAIN, AS_PHASES = "series", "chain", "phases"
AS_DATES = "dates"
#: A step's survival probability below this has ended: the rest of the
#: chain's survival is within it.
_ENDED = 1e-18


class _Unfollowed(NotImplementedError):
    """Why the exact values are refused, before what to do instead."""


def _refuse(why: str) -> NoReturn:
    raise _Unfollowed(why + ".")


@contextmanager
def _saying_what_to_do(rbd):
    """Whatever is refused within says what to do of this diagram instead:
    simulate it, or bracket it where the bounds are worked out."""
    try:
        yield
    except (_Unfollowed, _phase_type.NotSettled) as error:
        unplayed = refusal(partial(_ccf_groups._require_groups_simulated, rbd))
        instead = (
            f"It is not simulated either: {unplayed}"
            if unplayed
            else "Estimate it with method='simulate' (with t_simulation and "
            "mc_samples)"
        )
        if _bracketed(rbd):
            instead += ", or bracket it with first_failure_bounds(t)"
            if not refusal(partial(_requirements._require_tested_settle, rbd)):
                instead += (
                    " (and its mean with mean_time_to_first_failure_bound())"
                )
            instead += ", from the expected failures"
        instead = instead.removesuffix(".")
        settled = isinstance(error, _phase_type.NotSettled)
        kind = _phase_type.NotSettled if settled else NotImplementedError
        raise kind(f"{error} {instead}.") from error


def _bracketed(rbd) -> bool:
    """Whether ``first_failure_bounds`` are worked out of the diagram."""
    return all(
        _curves._over_time(rbd, kind=kind).route != REFUSED
        for kind in ("window", "availability")
    )


def _coupling(rbd) -> Optional[str]:
    """What ties a sub-system's components to each other beyond its
    structure, or None."""
    if _crews._crews_limited(rbd) or _crews._call_when(rbd):
        return "repair crews"
    if rbd.ccf_groups:
        return "common-cause groups"
    if rbd._maintenance:
        return "maintenance groups"
    if rbd._shutdowns:
        return "shutdowns"
    return None


_WORKING_HOURS = (
    "The exact values do not follow the repair crews' working hours "
    "(crew_hours)"
)


def _flat(rbd, state=None):
    """The diagram with each sub-system drawn in its place (see the
    module's notes), its components named ``(node, component)``, and the
    state as given; the diagram itself if it has none. Raise if a
    sub-system is coupled, or is given a state."""
    from repyability.rbd.helper_classes import PerfectReliability
    from repyability.rbd.repairable_rbd import RepairableRBD

    nested = [
        node
        for node, component in rbd.components.items()
        if isinstance(component, RepairableRBD)
    ]
    if not nested:
        return rbd
    if _crews._crews_limited(rbd):
        # Drawn in, its components' repairs would wait for the crews.
        _refuse(
            "The exact values do not cover a nested diagram (component "
            f"{nested[0]!r}) beside repair crews that jobs wait for, "
            "which its components' repairs, drawn into the diagram, would "
            "wait for too"
        )
    for dependency in rbd.dependencies:
        named = [node for node in nested if node in dependency.names()]
        if named:
            _refuse(
                "The exact values do not cover a nested diagram "
                f"(component {named[0]!r}) that a dependency names, whose "
                "own components would be drawn into this one"
            )
    dependencies = list(rbd.dependencies)
    if isinstance(state, dict) and any(node in state for node in nested):
        given = next(node for node in nested if node in state)
        _refuse(
            "The exact values do not cover a nested diagram given a state "
            f"(component {given!r})"
        )
    args = rbd._init_args
    components = {
        node: spec
        for node, spec in args["components"].items()
        if node not in nested
    }
    k = dict(args["k"] or {})
    ports: Dict[Any, Tuple[Any, Any]] = {}
    edges: list = []
    for node in nested:
        coupled = _coupling(rbd.components[node])
        if coupled:
            _refuse(
                "The exact values do not cover a nested diagram "
                f"(component {node!r}) with {coupled}, which tie its "
                "components together"
            )
        inner = _flat(rbd.components[node])
        given = inner._init_args
        ports[node] = ((node, inner.input_node), (node, inner.output_node))
        edges += [((node, u), (node, v)) for u, v in given["edges"]]
        drawn = [name for edge in given["edges"] for name in edge]
        for name in dict.fromkeys([*drawn, *given["components"]]):
            components[(node, name)] = given["components"].get(
                name, PerfectReliability
            )
        dependencies += within(node, inner.dependencies)
        k.update(
            {(node, name): value for name, value in (given["k"] or {}).items()}
        )
        if node in k:
            k[ports[node][0]] = k.pop(node)
    for u, v in args["edges"]:
        edges.append(
            (
                ports[u][1] if u in ports else u,
                ports[v][0] if v in ports else v,
            )
        )
    # No job waits for a crew (above, and in each sub-system): drawn in,
    # every component has one.
    return RepairableRBD(
        **dict(
            args,
            edges=edges,
            components=components,
            k=k or None,
            **_crews.UNLIMITED,
            dependencies=dependencies,
        )
    )


def _components_are_plain(rbd) -> None:
    """Raise if the first failure's exact values do not cover the
    diagram's kinds of component or maintenance."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    if rbd._maintenance:
        _refuse(
            "The exact values do not cover maintenance groups, which "
            "stop their members together"
        )
    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            _refuse(
                "The exact values do not cover a nested diagram "
                f"(component {node!r}), which has repairs of its own"
            )
        for table, what in (
            (rbd._preventive, "scheduled maintenance at a fixed interval"),
            (rbd._inspection, "inspections at a fixed interval"),
            (rbd._imperfect, "imperfect repair"),
        ):
            if node in table:
                _refuse(
                    f"The exact values do not cover {what}, which "
                    f"component {node!r} has"
                )
        _requirements._require_reliabilities(rbd, node)
    _groups_fit(rbd)


def _groups_fit(rbd) -> None:
    """Raise if the chain does not take the diagram's common-cause or
    standby groups in: they are chains of exponential units, and no
    component's life depends on a standby group, whose chain goes beside
    the others'."""
    for node, others in _felt(rbd).items():
        for other in others & rbd._standby.keys():
            _refuse(
                "The exact values do not cover a component whose life "
                f"depends on {rbd._standby[other].what} (component "
                f"{other!r}), as that of component {node!r} does by the "
                "diagram's dependencies"
            )
    for node in rbd._standby:
        what = rbd._standby[node].what
        # A Markov component takes no crew (``_crews._crew_served``): its
        # chain goes beside the crews' as it does beside the rest.
        if rbd._crews_couple() and not _crews._markov(rbd, node):
            _refuse(
                f"The exact values do not cover {what} (component "
                f"{node!r}) whose units wait for repair crews with other "
                "components' jobs"
            )
        from repyability.rbd import _long_run

        try:
            _long_run._standby_rates(rbd, node)
        except NotImplementedError:
            _refuse(
                f"The exact values cover {what} only of units with "
                "exponential lives and repair times, which those of "
                f"component {node!r} are not"
            )
    for group in rbd.ccf_groups:
        for member in group.members:
            component = rbd.components[member]
            if member in rbd._standby:
                _refuse(
                    "The exact values do not cover a standby group in a "
                    f"common-cause group, as component {member!r} is"
                )
            if _constant_rate(component.reliability) is None or not (
                0.0
                < (_repair_rate(component.time_to_replace) or 0.0)
                < math.inf
            ):
                _refuse(
                    "The exact values cover a common-cause group only of "
                    "members with exponential lives and repair times, "
                    f"which those of member {member!r} of group "
                    f"{list(group.members)} are not"
                )


def member_rates(rbd) -> Dict[Any, tuple]:
    """The failure and repair rates of the common-cause groups' members."""
    return {
        member: (
            _constant_rate(rbd.components[member].reliability),
            _repair_rate(rbd.components[member].time_to_replace),
        )
        for group in rbd.ccf_groups
        for member in group.members
    }


def causes(
    rbd, nodes: list, refuse: Any = None
) -> Tuple[Dict[Any, Optional[float]], List[tuple]]:
    """The common-cause groups' causes over the chain's ``nodes`` (see
    ``_crews._crew_causes``): each member's own cause's rate, and the
    shared causes."""
    if not rbd.ccf_groups:
        return {}, []
    return _crews._crew_causes(rbd, nodes, member_rates(rbd), refuse)


def _group(rbd, node, start=None) -> tuple:
    """A standby group's Markov chain (or a Markov component's own; see
    ``_long_run._group_chain``) and its states' probabilities at the
    start (a Markov component's from its ``start``, a ``NodeState``), as
    its curve over time takes them
    (``_curves._standby_curve``)."""
    from repyability.rbd import _long_run

    chain = _long_run._group_chain(rbd, node)
    if rbd._standby[node].key == "markov":
        return chain, rbd.components[node]._starting(start)
    first = np.zeros(len(chain.states))
    first[0] = 1.0
    return chain, first


def _in_series(structure, term: int) -> bool:
    """Whether the term is a node or a series of terms like it."""
    kind = structure.terms[term][0]
    if kind == NODE:
        return True
    return kind == SERIES and all(
        _in_series(structure, child) for child in structure.terms[term][1]
    )


def _solo(structure) -> set:
    """The nodes each of which fails the system alone."""
    nodes = list(structure.nodes)
    lost = np.identity(len(nodes))
    up = {node: 1.0 - lost[:, k] for k, node in enumerate(nodes)}
    works = structure.probabilities(up, shape=(len(nodes),))[0]
    return {node for node, value in zip(nodes, works) if value < 0.5}


def _felt(rbd) -> Dict[Any, set]:
    """For each component whose life others change before the system first
    fails, those of them that may be down until then, through others too: a
    component that fails the system alone is not, nor has it lost what it
    needs."""
    structure = rbd._decomposition()
    solo = _solo(structure)
    needs = {
        node: [d for d in on if node not in solo or isinstance(d, Cascade)]
        for node, on in by_dependent(rbd.dependencies).items()
    }
    through = {node: on for node, on in needs.items() if node not in solo}
    out = {
        node: {
            other
            for other in needed_by(node, {**through, node: needs[node]})
            if other in rbd.components and other not in solo
        }
        for node in tied(rbd.dependencies)
        if node in rbd.components
    }
    # A life that nothing the system needs depends on changes nothing.
    seen: set = set()
    left = [node for node in out if node in structure.nodes]
    while left:
        node = left.pop()
        seen.add(node)
        left += [n for n in out[node] if n in out and n not in seen]
    return {node: others for node, others in out.items() if node in seen}


def _is_series(rbd) -> bool:
    """Whether every component is a cut set of one: the system works only
    while all its relevant components do, whose lives are then their
    own."""
    structure = rbd._decomposition()
    if isinstance(structure, GraphStructure):
        return False
    if structure.always_works:
        return True
    if rbd.ccf_groups or rbd._standby:
        # A group's members fail together, and a standby group's units
        # are repaired before it fails.
        return False
    return (
        structure.root is not None
        and _in_series(structure, structure.root)
        and not any(_felt(rbd).values())
    )


def _rates(rbd) -> Optional[Dict[Any, Tuple[float, float]]]:
    """Each component's failure and repair rates (``inf`` for an instant
    repair) if every life and repair is exponential; None otherwise.
    (Not a standby group's, which has a chain of its own.)"""
    rates: Dict[Any, Tuple[float, float]] = {}
    for node, component in rbd.components.items():
        if node in rbd._standby:
            continue  # a chain of its own (``_groups_fit``)
        life = _constant_rate(component.reliability)
        repair = _repair_rate(component.time_to_replace)
        if life is None or repair is None:
            return None
        rates[node] = (life, repair)
    return rates


def _crew_count(rbd) -> int:
    return rbd.repair_crews or max(len(rbd.components), 1)


def _queued(rbd) -> bool:
    """Whether repairs can wait for a crew, which ties every component to
    the others."""
    return bool(rbd._crews_couple())


def _with_delays(rbd, repairs: list) -> Optional[tuple]:
    """``repairs`` (each its rate, or its phases) with the crews' delays
    before them (see ``_crews._with_delays``), or None with no delay."""
    return _crews._with_delays(
        rbd, repairs, lambda why: _refuse(f"Its Markov chain: {why}")
    )


def _chain_states(rbd, rates: dict) -> int:
    """The most states the chain of exponential components has."""
    plain = list(rates)
    count = crew_chain.state_count(
        [rbd._priority.get(node, 0.0) for node in plain],
        [math.isinf(rates[node][1]) for node in plain],
        _crew_count(rbd),
        _crews._call_when(rbd),
        jobs=_with_delays(rbd, [rates[node][1] for node in plain]),
    )
    for node in rbd._standby:
        count *= len(_group(rbd, node)[0].states)
    return count


def _chain_fits(rbd, rates: dict) -> None:
    """Raise if the chain of exponential components is too large."""
    if _chain_states(rbd, rates) > crew_chain.MAX_STATES:
        # (With a call-out crew or a delay, they are counted only that far.)
        _refuse(
            "Its Markov chain has more than the "
            f"{crew_chain.MAX_STATES:,} states it is solved for"
        )


def _modules(rbd) -> Tuple[list, list]:
    """``(alone, modules)``: the components each of which fails the
    system alone, and the other series factors of the structure, each the
    list of its components, those that a dependency ties taken as one, with
    all that their lives depend on. With repairs that wait for a crew, one
    module of every component, as the queue ties them; a standby group is a
    module, never alone."""
    if _queued(rbd):
        return [], [list(rbd.components)]
    alone, modules = _factors(rbd)
    for node, others in _felt(rbd).items():
        if others:
            joined = {node, *others}
            for module in [m for m in modules if joined & {*m}]:
                modules.remove(module)
                joined.update(module)
            modules.append([n for n in rbd.components if n in joined])
            alone = [n for n in alone if n not in joined]
    return alone, modules


def _factors(rbd) -> Tuple[list, list]:
    """The series factors of the structure (see ``_modules``)."""
    structure = rbd._decomposition()
    if structure.always_works:
        return [], []
    if structure.root is None or rbd.ccf_groups:
        # (A common-cause group ties its members' modules together.)
        return [], [[n for n in rbd.components if n in structure.nodes]]
    alone: list = []
    modules: list = []

    def under(term: int) -> list:
        entry = structure.terms[term]
        if entry[0] == NODE:
            return [entry[1]]
        return [node for child in entry[1] for node in under(child)]

    def walk(term: int) -> None:
        entry = structure.terms[term]
        if entry[0] == NODE and entry[1] in rbd._standby:
            modules.append([entry[1]])
        elif entry[0] == NODE:
            alone.append(entry[1])
        elif entry[0] == SERIES:
            for child in entry[1]:
                walk(child)
        else:
            modules.append(under(term))

    walk(structure.root)
    return alone, modules


def _own_phases(rbd, nodes: list, states: dict) -> Optional[list]:
    """The phases of the life and of the repair of each of ``nodes`` (the
    repair a rate of ``inf`` if instant), from its state, where every one of
    them has phases of its own (an exponential time, or an Erlang's: see
    ``_phase_type.exact``), and so has every crew's delay; None otherwise.
    A common-cause group's member fails on its own at its own cause's
    rate."""
    # (None: its own cause is its life.)
    own = {n: r for n, r in causes(rbd, nodes)[0].items() if r is not None}
    if any(
        delay is not None and _phase_type.exact(delay) is None
        for delay in _crews._delays(rbd)
    ):
        return None
    out = []
    for node in nodes:
        component, state = rbd.components[node], states.get(node)
        life = (
            _phase_type.exponential(own[node])
            if node in own
            else _phase_type.exact(component.reliability)
        )
        repair = (
            math.inf
            if _repair_rate(component.time_to_replace) == math.inf
            else _phase_type.exact(component.time_to_replace)
        )
        if life is None or repair is None:
            return None
        if state is not None:
            # What is left of an exponential time is one like it.
            going, gone = (
                (life, state.age) if state.alive else (repair, state.down_for)
            )
            staged = isinstance(going, _phase_type.Phases) and going.rates[1:]
            if state.own_life or (gone > 0.0 and staged):
                return None
        out.append((life, repair))
    return out


class _Runs(NamedTuple):
    """A series factor with a life or a repair that has no phases of its
    own, as ``_any_lives`` follows it: its ``units``, the ``places`` that
    they come to, and up to which time the lives that others change are all
    but over (``longest``; 0 with none: the chances by any time are then
    those of one chain)."""

    units: List[_any_lives.Unit]
    places: _any_lives.Places
    longest: float


def told_apart(
    rbd, nodes: list, states: dict, broken=(), for_ever: bool = False
) -> Tuple[List[_any_lives.Unit], _any_lives.Told]:
    """The ``nodes`` from their ``states``, as their lives and repairs are
    followed, and the chain of them all told apart, with those ``broken``
    held down; with ``for_ever``, after so long that none is in its first
    life. Raise ``Unaffordable`` if they come to too many states."""
    own, shared = causes(rbd, nodes)
    starts = _starts.joint([states.get(node) for node in nodes])
    ties = None
    if rbd._ties is not None:
        ties = Ties(nodes, rbd.dependencies, broken)
    times, takes = _kept(time_of), _kept(begun)
    units = [
        _unit(
            rbd,
            node,
            states.get(node),
            own.get(node),
            (
                0.0
                if ties is None or _steady(ties, i, starts)
                else speed_range(node, rbd.dependencies)[1]
            ),
            times,
            takes,
            for_ever,
        )
        for i, node in enumerate(nodes)
    ]
    return units, _any_lives.told_apart(
        units,
        [rbd._priority.get(node, 0.0) for node in nodes],
        _crew_count(rbd),
        _crews._call_when(rbd),
        shared,
        starts,
        ties,
    )


def _runs(rbd, states: dict, every: list) -> _Runs:
    """The components of a series factor, those of ``every``, from their
    ``states``. Raise ``Unaffordable`` if they come to too many places."""
    groups = [node for node in every if node in rbd._standby]
    nodes = [node for node in every if node not in rbd._standby]
    units, told = told_apart(rbd, nodes, states)
    for node in groups:
        chain, first = _group(rbd, node, states.get(node))
        told, unit = _any_lives.beside(told, chain, first)
        units.append(unit)
    order = {node: k for k, node in enumerate(nodes + groups)}
    structure = rbd._decomposition()

    def works(up: np.ndarray) -> np.ndarray:
        # The other components are taken as up.
        each = {
            node: (
                up[:, order[node]].astype(float)
                if node in order
                else np.ones(len(up))
            )
            for node in structure.nodes
        }
        return structure.probabilities(each, shape=(len(up),))[0] > 0.5

    return _Runs(
        units,
        _any_lives.places(told, alike_to(rbd, list(order), states), works),
        _any_lives.longest(units),
    )


def _kept(work: Callable) -> Callable:
    """``work`` of a model, or of what is left of it at an age: one answer
    for all the models that are the same (but another for one that a slope
    moves, which is followed as what it was)."""
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    same = NonRepairableRBD._same_model
    known: List[Tuple[Any, tuple, Any]] = []

    def of(model, *age: float) -> Any:
        how = is_nudged(model), *age
        for other, at, found in known:
            if at == how and same(other, model):
                return found
        known.append((model, how, work(model, *age)))
        return known[-1][2]

    return of


def _steady(ties: Ties, i: int, starts: list) -> bool:
    """Whether the first life of the component at ``i`` runs by the clock
    until it is over, from each of the ``starts``: nothing makes it run
    faster or slower, or stand still, or it fails when something would."""
    needs = ties.needs.get(i, ())
    outs = [
        ties.out([k in down for k in range(len(ties.nodes))])
        for _, down in starts
    ]
    return all(
        need.speed == 1.0
        or (need.fails and not any(need.lost(out) for out in outs))
        for need in needs
    )


def _unit(
    rbd,
    node,
    state,
    own: Optional[float],
    fastest: float,
    times: Callable,
    takes: Callable,
    for_ever: bool = False,
) -> _any_lives.Unit:
    """Component ``node``, from its ``state`` (None: new), as its lives and
    repairs are followed: a common-cause group's member fails on its own at
    its ``own`` cause's rate; and ``fastest``, if not 0, is how much faster
    than the clock others may make its lives run. ``times`` and ``takes`` are
    ``time_of`` and ``begun``, kept (``_kept``). ``for_ever``, it has lived
    so long that its first life is as any other."""
    component = rbd.components[node]
    later = at_rate(own) if own is not None else times(component.reliability)
    first, gone = later, 0.0
    if state is not None and state.alive:
        life, age = component.reliability, float(state.age)
        if state.own_life:
            life, at = _overrides.life_now(node, component, state)
            age = 0.0 if at is None else at
        if own is None and (age > 0.0 or state.own_life):
            first = times(life, age)
    elif state is not None:
        gone = float(state.down_for)
    lives: List[Time] = []
    known: Tuple[int, ...] = ()
    if fastest or first.rate or for_ever:
        _kind(lives, first)
        _kind(lives, later)
    else:
        lives, known = [first, later], (0,)
    repair = component.time_to_replace
    instant = _repair_rate(repair) == math.inf
    called, onward, call_out = _crews._delays(rbd)

    def lasts(delay, repair=repair) -> Any:
        """How long a repair takes after a crew's ``delay`` (None: none)."""
        if instant or delay is None:
            return delay if instant else repair
        both = DelayedRepair(delay, repair)
        if is_nudged(delay) or is_nudged(repair):
            was = before_nudge(delay), before_nudge(repair)
            return nudged(both, DelayedRepair(*was))
        return both

    repairs: List[Time] = []

    def begins(delay) -> Tuple[Optional[int], float]:
        """The kind of a repair that takes some time, begun after a crew's
        ``delay``, and the share that is over at once."""
        model = lasts(delay)
        if model is None:
            return None, 0.0
        time, over = takes(model)
        return (_kind(repairs, time), over) if over < 1.0 else (None, 0.0)

    (first_in, called_over), (next_in, onward_over), (call_in, call_over) = (
        map(begins, (called, onward, call_out))
    )
    under_way = 0
    if state is not None and _starts.up_chance(state) < 1.0:
        # Its repair is under way: a crew came to it as it failed. (It is
        # down, so not in one of those that take no time.)
        time = (
            times(repair, gone)
            if gone
            else takes(lasts(called, dead_apart(repair)[0]))[0]
        )
        if time.rate:
            under_way = _kind(repairs, time)
        else:
            under_way = len(repairs)
            repairs.append(time)
            known += (len(lives) + under_way,)
    return _any_lives.Unit(
        lives + repairs,
        len(lives),
        known,
        fastest,
        _any_lives.kinds(len(lives)),
        (
            crew_chain.Job(
                _any_lives.kinds(len(repairs)),
                first_in,
                next_in,
                call_in,
                under_way,
                (called_over, onward_over, call_over),
            )
            if repairs
            else crew_chain.as_job(math.inf)
        ),
    )


def _kind(each: List[Time], time: Time) -> int:
    """The place of ``time`` among those of ``each`` kind of run, put last
    if it is not there."""
    for k, other in enumerate(each):
        if time is other or (time.rate and time.rate == other.rate):
            return k
    each.append(time)
    return len(each) - 1


def alike_to(
    rbd, nodes: list, states: dict, anywhere: bool = False
) -> List[int]:
    """For each of ``nodes``, the first that it could change places with:
    of the same life, repair, priority and state, beside it in the structure
    (``anywhere`` in it, where each is asked about for itself, and then not
    one that queues before or behind it for a crew, ``_in_turn``), and which
    the common-cause groups and the dependencies treat alike
    (``_exchanged``)."""
    from repyability.rbd.non_repairable_rbd import NonRepairableRBD

    same = NonRepairableRBD._same_model
    apart = rbd._standby.keys()
    terms = rbd._decomposition().terms
    under = {
        terms[child][1]: parent
        for parent, term in enumerate(terms)
        if term[0] != NODE
        for child in term[1]
        if terms[child][0] == NODE
    }

    def moves(component) -> bool:
        models = component.reliability, component.time_to_replace
        return any(map(is_nudged, models))

    def alike(a, b) -> bool:
        one, other = rbd.components[a], rbd.components[b]
        return (
            not apart & {a, b}
            and not (moves(one) or moves(other))
            and (
                not _in_turn(rbd, a, b)
                if anywhere
                else a in under and under.get(b) == under[a]
            )
            and rbd._priority.get(a, 0.0) == rbd._priority.get(b, 0.0)
            and states.get(a) == states.get(b)
            and same(one.reliability, other.reliability)
            and same(one.time_to_replace, other.time_to_replace)
            and _exchanged(rbd, a, b)
        )

    out: List[int] = []
    for i, node in enumerate(nodes):
        out.append(next((j for j in out if alike(nodes[j], node)), i))
    return out


def _in_turn(rbd, a, b) -> bool:
    """Whether the components ``a`` and ``b`` may fail at one instant, of a
    shared cause or for want of what both need, and then ask for the repair
    crews in turn, in the diagram's order."""
    return rbd._crews_couple() and any(
        {a, b} <= {*names}
        for names in (
            *(group.members for group in rbd.ccf_groups),
            *(
                needs.dependents
                for needs in rbd.dependencies
                if getattr(needs, "effect", None) == "fails"
            ),
        )
    )


def _exchanged(rbd, a, b) -> bool:
    """Whether the common-cause groups and the dependencies stay as they are
    with the components ``a`` and ``b`` in each other's places."""
    groups = [
        (group.model, frozenset(group.members)) for group in rbd.ccf_groups
    ]
    other = {a: b, b: a}
    return all(
        (model, frozenset(other.get(m, m) for m in members)) in groups
        for model, members in groups
    ) and Counter(d._exchanged(other) for d in rbd.dependencies) == Counter(
        d._exchanged({}) for d in rbd.dependencies
    )


def _followed(rbd, states: dict, nodes: list) -> Union["_Absorbing", _Runs]:
    """How the first failure of a series factor, the components ``nodes``,
    is worked out: by the chain of its phases where every life and repair
    has its own, and it is not too large; as runs otherwise."""
    plain = [node for node in nodes if node not in rbd._standby]
    phases = _own_phases(rbd, plain, states)
    if phases is not None:
        count = math.prod(
            len(_group(rbd, node)[0].states)
            for node in nodes
            if node in rbd._standby
        ) * math.prod(
            len(life.rates) + (0 if repair == math.inf else len(repair.rates))
            for life, repair in phases
        )
        if count <= MAX_PHASE_STATES:
            return _Absorbing(rbd, states, nodes)
    return _runs(rbd, states, nodes)


def _runs_fit(rbd) -> None:
    """Raise if the diagram's lives and repairs cannot be followed: a time
    with no distribution function, a redundant component's life that may be
    over at 0, or a series factor with too many states at the second of the
    levels that they are followed at, as two have to agree."""
    _crews.require_comes(
        rbd, lambda why: _refuse(f"A structure that is not a series: {why}")
    )
    for module in _modules(rbd)[1]:
        for node in module:
            if node in rbd._standby:
                continue
            component = rbd.components[node]
            for what, model in (
                ("life", component.reliability),
                ("repair times", component.time_to_replace),
            ):
                if not callable(getattr(model, "ff", None)):
                    _refuse(
                        "A structure that is not a series follows its lives "
                        f"and repairs over time, and the {what} of component "
                        f"{node!r} have no distribution function (ff) to "
                        "take them from"
                    )
            if float(np.ravel(component.reliability.ff(np.zeros(1)))[0]) > 0.0:
                _refuse(
                    "A structure that is not a series does not follow a life "
                    "with a share of units dead on arrival, as component "
                    f"{node!r} has"
                )
        try:
            factor = _followed(rbd, {}, module)
            if isinstance(factor, _Runs):
                _any_lives.AnyLives(
                    factor.units, factor.places, _any_lives.LEVELS[1]
                )
        except _phase_type.Unaffordable as error:
            _refuse(f"The first failure of components {module}: {error}")


def _require_exact(rbd) -> str:
    """``_way``; a refusal says what to do instead."""
    with _saying_what_to_do(rbd):
        return _way(rbd)


def _way(rbd) -> str:
    """Raise if the first failure's exact values do not cover the diagram;
    otherwise how it is worked out: ``AS_SERIES``, ``AS_CHAIN`` (the
    Markov chain of exponential components), ``AS_PHASES`` (chains
    of other lives and repairs, each as its own phases or followed over
    time) or ``AS_DATES`` (chains from one date to the next, of tests and
    planned work). A sub-system is drawn in (``_flat``)."""
    rbd = _flat(rbd)
    structure = rbd._decomposition()
    if isinstance(structure, GraphStructure):
        raise NotImplementedError(structure.reason)
    if _first_failure_dates.followed(rbd):
        _first_failure_dates.require(rbd)
        if rbd.crew_hours is not None:
            _refuse(_WORKING_HOURS)
        _first_failure_dates.require_sizes(rbd)
        return AS_DATES if _first_failure_dates.on_dates(rbd) else AS_PHASES
    _components_are_plain(rbd)
    if _is_series(rbd):
        return AS_SERIES
    for node in rbd.components:
        if _crews._delays_crews(rbd, node):
            _refuse(
                "The exact values do not cover a delay before a repair asks "
                f"for one of the limited crews, which component {node!r} "
                "has (its repair_delay)"
            )
    if rbd.crew_hours is not None:
        _refuse(_WORKING_HOURS)
    rates = _rates(rbd)
    if rates is not None and _own_phases(rbd, list(rates), {}) is not None:
        _chain_fits(rbd, rates)
        return AS_CHAIN
    _runs_fit(rbd)
    return AS_PHASES


_GROUPS = (
    " Common-cause groups' shared causes strike in the chain as in the "
    "crews' chain, and a standby group's own chain of its units goes "
    "beside it."
)
_TIED = (
    " A component whose life others change (dependencies) is in one chain "
    "with them."
)
_ROUTES = {
    AS_SERIES: "A series structure: the product of each component's "
    "survival from its state at 0, as no repair can come before the first "
    "failure.",
    AS_CHAIN: "The Markov chain of the components' states (with the repair "
    "crews' queue), the states the system is down in made absorbing (as "
    "is a failure that a repair taking no time mends at once): "
    "the survival probability by uniformization, or by doubling, and the "
    "mean time to absorption from one linear solve.",
    AS_PHASES: "The Markov chain of the components' states (with the "
    "repair crews' queue), the states the system is down in made "
    "absorbing, each series factor of the structure on its own. How far "
    "each life and repair that is not exponential has gone is followed "
    "over time: by its own distribution from the start, and then as "
    "phases (a sum of a few exponentials; an Erlang's own, exactly). They "
    "are followed closer and closer until two levels in a row agree to "
    "rtol (1e-3, by default, of each probability of failing or of not, "
    "the lesser), and refused when the values are asked for if none do.",
    AS_DATES: "The chain of the components' states from one date to the "
    "next: at each date a failure is found, or a unit is taken off line or "
    "replaced, and between two of them every life and repair under way is "
    "followed in a few stages. The system's failures end the chain, and "
    "planned work that takes it down does not. Dates that repeat together "
    "are followed by doubling their cycle. A component that fails the "
    "system alone, and whose work takes no time, is taken by its own "
    "survival from date to date. Lives and repairs that are not exponential "
    "are followed closer and closer, until two levels in a row agree to "
    "rtol (1e-3, by default, of each probability of failing or of not, the "
    "lesser), and refused when the values are asked for if none do.",
}


_MAY_REFUSE = {
    AS_CHAIN: f"a chain of more than {MAX_DOUBLED} states is followed by "
    "uniformization, in steps that grow with the times asked and with its "
    "fastest rate, and is refused when they are too many (or the chain too "
    "large) for the times asked.",
    AS_PHASES: "the values are refused (NotSettled, a NotImplementedError) "
    "when no two levels agree to rtol within the states and the steps that "
    "they may take, which grow with each level (a looser rtol takes them), "
    "and when a chance of lasting is so small that it comes of a few long "
    "lives, which they do not follow closely enough.",
    AS_DATES: "the values are refused (NotSettled, a NotImplementedError) "
    "when no two levels agree to rtol within the states that they may take, "
    "which grow with each level (a looser rtol takes them), as may be where "
    "two redundant units are replaced at an age in work that takes time; "
    "and when the dates never repeat together and there are too many of "
    "them for the times asked.",
}


def exact_route(rbd, bracketed: bool) -> AnalysisRoute:
    """The route of the exact values, for ``analysis_routes``: raise if they
    are refused. ``bracketed`` says whether their bounds are worked out."""
    way = _require_exact(rbd)
    may_refuse = _may_refuse(rbd, way)
    if may_refuse and way != AS_CHAIN:
        may_refuse += " method='simulate' estimates them" + (
            ", and first_failure_bounds brackets them." if bracketed else "."
        )
    return AnalysisRoute(
        NUMERICAL, _how(rbd, way), may_refuse=may_refuse, solver=way
    )


def _may_refuse(rbd, way: str) -> str:
    """When the exact values can still be refused once asked for: "" for a
    series structure and a small chain."""
    if way == AS_DATES and _first_failure_dates.settled(_flat(rbd)):
        return ""
    if way == AS_CHAIN:
        flat = _flat(rbd)
        if _chain_states(flat, _rates(flat) or {}) <= MAX_DOUBLED:
            return ""
    return _MAY_REFUSE.get(way, "")


def _how(rbd, way: str) -> str:
    """How the exact values are worked out."""
    flat = _flat(rbd)
    return (
        _ROUTES[way]
        + (_GROUPS if flat.ccf_groups or flat._standby else "")
        + (_TIED if flat._ties is not None and way != AS_SERIES else "")
    )


# -- a series structure ------------------------------------------------------


def _series_parts(rbd, states: dict, nodes=None) -> list:
    """For each component the system needs (or each of ``nodes``):
    ``(sf, age)``, its survival
    function and age at 0, where it is up then (see ``_all_up``)."""
    structure = rbd._decomposition()
    needed = [
        node
        for node in rbd.components
        if node in (structure.nodes if nodes is None else nodes)
    ]
    parts = []
    for node in needed:
        state = states.get(node)
        age = 0.0 if state is None else float(state.age)
        life = rbd.components[node].reliability
        if state is not None and state.alive and state.own_life:
            # A life of its own (see _overrides), from now or at its age.
            life, at = _overrides.life_now(node, rbd.components[node], state)
            age = 0.0 if at is None else at
        parts.append((life, age))
    return parts


def _all_up(rbd, states: dict, nodes=None) -> float:
    """The chance that every component the system needs (or each of
    ``nodes``) is up at 0: 0 with one down, and below 1 with one that may
    fail to start (see ``_starts``)."""
    structure = rbd._decomposition()
    if nodes is None:
        nodes = () if structure.always_works else structure.nodes
    return math.prod(
        _starts.up_chance(state)
        for node, state in states.items()
        if node in nodes
    )


def _series_sf(parts: list, x: np.ndarray) -> np.ndarray:
    out = np.ones(x.shape)
    for model, age in parts:
        if age > 0.0:
            out = out * (
                np.asarray(model.sf(age + x), dtype=float)
                / float(np.asarray(model.sf(np.array([age])))[0])
            )
        else:
            out = out * np.asarray(model.sf(x), dtype=float)
    return out


def _series_ff(parts: list, x: np.ndarray) -> np.ndarray:
    """``1 - _series_sf(parts, x)``, worked out as itself."""
    out = np.zeros(x.shape)
    for model, age in parts:
        fails = (
            _cdf_from(model, age)(x) if age > 0.0 else _cdf_values(model, x)
        )
        out = out + (1.0 - out) * fails
    return out


def _series_mean(parts: list) -> float:
    knots = [np.array([1.0])]
    for model, age in parts:
        shifted = np.asarray(model_knots(model), dtype=float) - age
        knots.append(shifted[shifted > 0.0])
    return mean_lifetime(
        lambda t: _series_sf(parts, np.asarray(t, dtype=float)),
        np.concatenate(knots),
    )


# -- the Markov chain --------------------------------------------------------


_FAR_APART = (
    "Its Markov chain's rates are too far apart to follow over this long"
)


class _Absorbing:
    """The crews' chain of ``nodes`` (every component, by default) with
    the system-down states made absorbing, from the start distribution
    ``start`` over its states; each life and repair as its own phases
    (``_own_phases``). The other components are taken as up: ``nodes`` are a
    series factor of the structure. Raise ``_phase_type.Unaffordable`` if
    the chain is too large, or too long to follow."""

    def __init__(self, rbd, states: dict, nodes=None):
        from scipy import sparse

        every = list(rbd.components) if nodes is None else list(nodes)
        groups = [node for node in every if node in rbd._standby]
        nodes = [node for node in every if node not in rbd._standby]
        named = {node: states[node] for node in every if node in states}
        _overrides.refuse_in_chain(named)
        shared = causes(rbd, nodes)[1]
        times = _own_phases(rbd, nodes, named)
        stationary = [node for node, s in named.items() if s.stationary]
        if stationary:
            if len(stationary) < len(every):
                raise NotImplementedError(
                    "The components' long-run states are tied together by "
                    "the repair queue: start every component in its "
                    "long-run state (state='stationary'), or give each its "
                    "state."
                )
            if times is None or any(
                time != math.inf and len(time.rates) > 1
                for pair in times
                for time in pair
            ):
                _refuse(
                    "The exact values do not start lives and repairs that "
                    "are not exponential from their long-run state "
                    "(state='stationary'): give each component's state"
                )
            starts = None
        else:
            _starts.require_crews(
                [named[node] for node in nodes if node in named],
                rbd.repair_crews or len(every),
            )
            chances, down = zip(
                *_starts.joint([named.get(node) for node in nodes])
            )
            starts = [(places, ()) for places in down]
        assert times is not None  # (``_Factored`` follows the others.)
        tied = rbd._ties is not None
        repairs = [repair for _, repair in times]
        chain = crew_chain.solve(
            nodes,
            [life for life, _ in times],
            _with_delays(rbd, repairs) or repairs,
            [rbd._priority.get(node, 0.0) for node in nodes],
            _crew_count(rbd),
            _crews._call_when(rbd),
            shared,
            starts=starts,
            limit=MAX_PHASE_STATES + 1,
            ties=Ties(nodes, rbd.dependencies) if tied else None,
        )
        size = len(chain.states)
        if starts is None:
            begin = np.array(chain.probabilities, dtype=float)
        else:
            begin = np.zeros(size)
            begin[: len(chances)] = chances
        generator = sparse.csr_matrix(chain.generator)
        ups = {
            node: chain.up[:, k].astype(float)
            for k, node in enumerate(chain.nodes)
        }
        for node in groups:
            # A standby group's own chain beside the rest: independent of
            # it, so the states are pairs and the generators add.
            group, first = _group(rbd, node, named.get(node))
            count = len(group.states)
            if size * count > MAX_PHASE_STATES:
                size *= count
                break
            begin = np.kron(
                begin, group.probabilities if starts is None else first
            )
            generator = sparse.kron(
                generator, sparse.identity(count), format="csr"
            ) + sparse.kron(
                sparse.identity(size),
                sparse.csr_matrix(group.generator),
                format="csr",
            )
            ups = {name: np.repeat(up, count) for name, up in ups.items()}
            ups[node] = np.tile(group.up.astype(float), size)
            size *= count
        if size > MAX_PHASE_STATES:
            raise _phase_type.Unaffordable(
                "Its Markov chain has more than the "
                f"{MAX_PHASE_STATES:,} states it is followed over"
            )
        structure = rbd._decomposition()
        node_up = {node: np.ones(size) for node in structure.nodes}
        node_up.update(
            {node: up for node, up in ups.items() if node in node_up}
        )

        def works(up: dict, count: int) -> np.ndarray:
            return structure.probabilities(up, shape=(count,))[0] > 0.5

        self.up = works(node_up, size)
        rows = generator[self.up]
        self.generator = rows[:, self.up].tocsr()
        #: The rate at which the system fails from each state it is up in.
        self.fails = np.asarray(rows[:, ~self.up].sum(axis=1)).ravel()
        if any(repair == math.inf for _, repair in times):
            # A repair that takes no time brings the system back at the
            # instant it fails, which no state shows: that failure too
            # ends the chain.
            lost = sparse.csr_matrix(
                _failures_mended(chain, node_up, size, works), (size, size)
            )[self.up][:, self.up]
            self.generator = self.generator - lost
            self.fails += np.asarray(lost.sum(axis=1)).ravel()
        self.start = begin[self.up]
        # The system down at the start has failed already.
        self.at_start = float(self.start.sum())
        # Uniformization's steps so far (``_followed``).
        self._jump: Any = None
        self._vector = self.start.copy()
        self._lasts, self._failed = [self.at_start], [0.0]
        self._over = False
        self._doubled: Optional[Doubled] = None

    def _followed(self, rate: float, needed: int, to_end: bool) -> tuple:
        """``s_k = p(0) P^k 1`` for the first ``needed`` steps of the
        chain uniformized at ``rate`` (fewer once the chain has ended), and
        the probability that it has been absorbed by each, kept from call
        to call. With ``to_end``, as many of them as the work allows are
        taken before giving up: the chain may end first."""
        from scipy import sparse

        matrix = self.generator
        size = matrix.shape[0]
        if self._jump is None:
            self._jump = (
                sparse.identity(size, format="csr") + matrix / rate
            ).T
        steps = min(needed, MAX_STEPS)
        afford = int(MAX_WORK / max(matrix.nnz, 1))
        if not self._over and needed > afford:
            if not to_end:
                raise _phase_type.Unaffordable(_FAR_APART)
            steps = min(steps, afford)
        ones, fails = np.ones(size), self.fails / rate
        while len(self._lasts) < steps and not self._over:
            # Summed as itself or as what has failed, whichever is less.
            lasts, failed = self._lasts[-1], self._failed[-1]
            few = failed < lasts
            if few:
                failed += dot(self._vector, fails)
                lasts = self.at_start - failed
            self._vector = self._jump @ self._vector
            if not few:
                lasts = dot(self._vector, ones)
                failed = self.at_start - lasts
            if lasts < _ENDED:
                lasts, failed, self._over = 0.0, self.at_start, True
            self._lasts.append(lasts)
            self._failed.append(failed)
        if not self._over and steps < needed:
            raise _phase_type.Unaffordable(_FAR_APART)
        taken = min(needed, len(self._lasts))
        return np.array(self._lasts[:taken]), np.array(self._failed[:taken])

    def chances(self, x: np.ndarray, to_end: bool = False) -> np.ndarray:
        """The chance of no failure by each time, ``p(0) exp(T t) 1``, and
        that of one, each added up as itself: by uniformization, or by
        doubling where that is less work."""
        if self.at_start == 0.0 or not self.fails.any():
            up = np.full(x.shape, self.at_start)
            return np.stack([up, 1.0 - up])
        rate = 1.02 * float(np.max(-self.generator.diagonal()))
        mean = rate * float(x.max())
        needed = int(mean + _SPREAD * math.sqrt(mean) + _MARGIN) + 1
        size, moves = self.generator.shape[0], self.generator.nnz
        products = size**3 * math.log2(needed)
        if size <= MAX_DOUBLED and products < needed * (_A_STEP + moves):
            return self._by_doubling(x)
        lasts, failed = self._followed(rate, needed, to_end)
        # From here on every step is past the last followed.
        most = _past(len(lasts))
        out = np.empty((2, x.size))
        for i, t in enumerate(x.ravel()):
            low, chances = _poisson(min(rate * t, most))
            k = np.minimum(low + np.arange(len(chances)), len(lasts) - 1)
            gone, left = float(chances @ failed[k]), float(chances @ lasts[k])
            if gone < left:
                left = self.at_start - gone
            else:
                gone = self.at_start - left
            out[:, i] = left, 1.0 - self.at_start + gone
        return out.reshape(2, *x.shape)

    def _by_doubling(self, x: np.ndarray) -> np.ndarray:
        """``chances``, with the system's failure one state more, which
        the chain does not leave."""
        if self._doubled is None:
            size = len(self.start)
            whole = np.zeros((size + 1, size + 1))
            whole[:size, :size] = self.generator.toarray()
            whole[:size, size] = self.fails
            start = np.append(self.start, 1.0 - self.at_start)
            self._doubled = Doubled(whole, start, np.empty((size + 1, 0)))
        there = self._doubled.states(x)[0]
        left, gone = there[:, :-1].sum(axis=1), there[:, -1]
        few = gone < left
        left, gone = np.where(few, 1 - gone, left), np.where(
            few, gone, 1 - left
        )
        return np.stack([left, gone]).reshape(2, *x.shape)

    def ends(self) -> bool:
        """Whether the system is sure to fail: whether it can from every
        state it may come to before it does. Where it may come to one that
        it cannot fail from (its units never do, or every repair is
        instant), the mean time is infinite."""
        from scipy import sparse
        from scipy.sparse.csgraph import breadth_first_order

        size = self.generator.shape[0]
        moves = self.generator.copy()
        moves.setdiag(0.0)
        # One state more: its failures lead to it, and it to the start.
        moves = sparse.csr_matrix(
            sparse.bmat(
                [[moves, self.fails[:, None]], [self.start[None, :], None]]
            )
        )
        moves.eliminate_zeros()
        reached, failing = (
            breadth_first_order(way, size, return_predecessors=False)
            for way in (moves, moves.T.tocsr())
        )
        return bool(np.isin(reached, failing).all())

    def mean(self) -> float:
        """The mean time to absorption from the start distribution: the
        time spent in each state before it, from the balance of what comes
        and goes. For a system that seldom fails those equations are all
        but singular, and rounding scales every time in them alike: so the
        times are scaled to make its chance of failing, their sum over the
        rates it fails at, that of its being up at the start."""
        from scipy import sparse
        from scipy.sparse.linalg import splu

        if self.at_start == 0.0:
            return 0.0
        if not self.ends():
            return math.inf
        leaving = sparse.csc_matrix(-self.generator.T)
        # (A little more than leaves each state, so never quite singular.)
        leaving = leaving + sparse.diags(1e-14 * leaving.diagonal())
        times = splu(
            leaving.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        ).solve(self.start)
        return float(self.at_start * times.sum() / dot(times, self.fails))


def _failures_mended(chain, node_up: dict, size: int, works) -> tuple:
    """The rates ``(rate, (source, target))`` of the failures of the
    crews' chain's components that the system is down at the instant of,
    whatever is repaired at once: among the ``size`` states of the chain
    beside the standby groups' (the groups' states the last), each saying
    which nodes are up (``node_up``), ``works`` whether the system is."""
    beside = np.arange(size // len(chain.states))
    sources, targets, rates, _ = chain.transitions
    found: list = []
    for cause, struck in enumerate(chain.causes):
        at = np.flatnonzero(chain.strikes == cause)
        source, target = (
            (state[at, np.newaxis] * beside.size + beside).ravel()
            for state in (sources, targets)
        )
        up = {node: values[source] for node, values in node_up.items()}
        for i in struck:
            if chain.nodes[i] in up:
                up[chain.nodes[i]] = np.zeros(source.size)
        down = ~works(up, source.size)
        rate = np.repeat(rates[at], beside.size)
        found.append((rate[down], source[down], target[down]))
    rate, source, target = map(np.concatenate, zip(*found))
    return rate, (source, target)


class _Factored:
    """The first failure of a diagram whose repairs wait for no crew, as
    its structure's series factors: the components that fail the system
    alone, by their survival (and the chance ``at_start`` that they are
    all up at 0), and the other factors, independent of each other, each
    by its chain: ``at`` a level, those whose lives and repairs are followed
    over time (``_followed``)."""

    def __init__(self, rbd, states: dict):
        alone, modules = _modules(rbd)
        self.at_start = _all_up(rbd, states, alone)
        self.parts = _series_parts(rbd, states, alone)
        self.models = [
            rbd.components[node].reliability
            for module in modules
            for node in module
            if node not in rbd._standby
        ]
        self.factors = [_followed(rbd, states, module) for module in modules]
        self.runs = [f for f in self.factors if isinstance(f, _Runs)]
        self.longest = max((runs.longest for runs in self.runs), default=0.0)
        self.levels, self.halvings = _any_lives.LEVELS, 1
        self.chains: list = [
            f for f in self.factors if isinstance(f, _Absorbing)
        ]

    def at(
        self, level: _any_lives.Level, last: float = math.inf
    ) -> "_Factored":
        """This, each factor followed at a ``level``, up to the ``last`` of
        the times."""
        out = copy.copy(self)
        out.chains = [
            _any_lives.AnyLives(f.units, f.places, level, last)
            for f in self.runs
        ] + self.chains
        return out

    def chances(self, x: np.ndarray, to_end: bool = False) -> np.ndarray:
        """The chance of no failure by each time, and that of one, each
        worked out as itself."""
        lasts, gone = np.ones(x.shape), np.zeros(x.shape)

        def then(at, left, failed):
            """Take in a factor's own two chances at the times ``at``."""
            gone[at] += lasts[at] * failed
            lasts[at] *= left

        then(..., self.at_start, 1.0 - self.at_start)
        then(..., _series_sf(self.parts, x), _series_ff(self.parts, x))
        # A chain is followed only as far as the others leave anything:
        # one too long to follow to its end may not need to be.
        waiting = list(self.chains)
        while waiting:
            later, short = [], None
            for chain in waiting:
                live = lasts > _ENDED
                if not live.any():
                    continue
                try:
                    then(live, *chain.chances(x[live], to_end))
                except _phase_type.Unaffordable as error:
                    later.append(chain)
                    short = error
            if short is not None and len(later) == len(waiting):
                raise short
            waiting = later
        return np.stack([lasts, gone])

    def off(self, x: np.ndarray, lasts: np.ndarray) -> np.ndarray:
        """About how far off the chance ``lasts`` of no failure by each time
        is, where it is small (``AnyLives.tail``)."""
        out = np.zeros(x.shape)
        for chain in self.chains:
            if isinstance(chain, _any_lives.AnyLives):
                own, off = chain.tail(x)
                rest = np.ones(x.shape)
                out += off * np.divide(lasts, own, out=rest, where=own > 0.0)
        return out

    def mean(self) -> float:
        if not self.parts and len(self.chains) == 1:
            return self.chains[0].mean()
        if self.at_start == 0.0:
            return 0.0
        if not self.parts and not any(chain.ends() for chain in self.chains):
            return math.inf
        knots = [np.array([1.0])]
        for model, age in self.parts:
            shifted = np.asarray(model_knots(model), dtype=float) - age
            knots.append(shifted[shifted > 0.0])
        knots += [
            np.asarray(model_knots(model), dtype=float)
            for model in self.models
        ]

        def lasts(t: np.ndarray) -> np.ndarray:
            return self.chances(np.asarray(t, dtype=float), True)[0]

        lasts(np.array([math.inf]))
        # A chain followed over time bends, a little, as each step begins.
        bends = [
            chain.edges()
            for chain in self.chains
            if isinstance(chain, _any_lives.AnyLives)
        ]
        return mean_lifetime(
            lasts, np.concatenate(knots), np.concatenate([*bends, []])
        )


def _lesser(failing: np.ndarray) -> np.ndarray:
    """What the accuracy of each probability of ``failing`` is a share of:
    itself or the probability of not failing, whichever is less (and never
    less than ``_FLOOR``)."""
    return np.maximum(np.minimum(failing, 1.0 - failing), _FLOOR)


def _check_rtol(rtol) -> float:
    if not is_number(rtol) or not 0.0 < rtol < 1.0:
        raise ValueError(
            f"rtol must be a number above 0 and below 1, got {rtol!r}."
        )
    return float(rtol)


def _by_factors(rbd, states: dict) -> Any:
    """The diagram's series factors, by their chains: those of
    ``_first_failure_dates`` where it has tests or planned work, or a group
    of units that wear."""
    if _first_failure_dates.followed(rbd):
        return _first_failure_dates.Factors(rbd, states)
    return _Factored(rbd, states)


def _settled(
    factored: Any,
    value: Callable[[Any], Tuple[np.ndarray, np.ndarray]],
    rtol: float,
    size: Callable[[np.ndarray], np.ndarray],
    last: float = math.inf,
) -> np.ndarray:
    """The values that ``value`` takes from the factors: as they are, where
    each is a chain of phases, and otherwise at one level after another
    until they agree to ``rtol * size(values)`` (``_any_lives.settled``)."""
    if not factored.runs:
        try:
            return value(factored.at(factored.levels[-1], last))[0]
        except _phase_type.Unaffordable as error:
            _refuse(str(error))
    return _any_lives.settled(
        lambda level: value(factored.at(level, last)),
        rtol,
        size,
        factored.levels,
        " (a looser rtol takes them)",
    )


def _sf_by_phases(rbd, states: dict, x: np.ndarray, rtol: float) -> np.ndarray:
    """``first_failure_sf`` at the times ``x``: of the chance of no failure
    by a time and that of one, the levels agree on the lesser, whose digits
    the other would lose."""
    factored = _by_factors(rbd, states)
    out = np.empty(x.shape)
    # Where others change how fast lives run, a time's chances are those of a
    # chain that is followed to it, or to at most twice as long; up to the
    # longest of those lives.
    longest = factored.longest
    with np.errstate(divide="ignore"):
        halvings = np.ceil(np.log2(longest / x)) if longest else 0.0 * x
    each = factored.halvings
    halvings = np.where(x > 0.0, np.maximum(halvings, 0.0), 0.0) // each * each
    for by in np.unique(halvings):
        on = np.flatnonzero(halvings == by)
        fails: Any = None

        def lesser(at: _Factored) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal fails
            lasts, gone = at.chances(x[on])
            if fails is None:  # at the first level
                fails = gone < lasts
            off = np.where(fails, 0.0, at.off(x[on], lasts))
            return np.where(fails, gone, lasts), off

        values = _settled(
            factored,
            lesser,
            rtol,
            lambda best: _lesser(np.where(fails, best, 1.0 - best)),
            longest * 2.0 ** (1.0 - by) if by else math.inf,
        )
        out[on] = np.where(fails, 1.0 - values, values)
    return out


# -- the methods -------------------------------------------------------------


def _chain(rbd, states: dict) -> _Absorbing:
    try:
        return _Absorbing(rbd, states)
    except _phase_type.Unaffordable as error:
        _refuse(str(error))


def _own_lives(states: dict) -> bool:
    """Whether a component starts with a life of its own."""
    return any(state.alive and state.own_life for state in states.values())


def _exact_sf(rbd, x: np.ndarray, state, rtol: float) -> np.ndarray:
    rbd = _flat(rbd, state)
    states = _curves._states(rbd, state)
    how = _way(rbd)
    if _first_failure_dates.followed(rbd):
        _first_failure_dates.check_states(rbd, states)
    if any(s.stationary for s in states.values()):
        how = AS_CHAIN
    elif how == AS_SERIES:
        up = _all_up(rbd, states)
        if up == 0.0:
            return np.zeros(x.shape)
        return up * _series_sf(_series_parts(rbd, states), x)
    elif how in (AS_PHASES, AS_DATES) or _own_lives(states):
        out = _sf_by_phases(rbd, states, x.ravel(), rtol)
        return np.clip(out, 0.0, 1.0).reshape(x.shape)
    try:
        return _chain(rbd, states).chances(x)[0]
    except _phase_type.Unaffordable as error:
        _refuse(str(error))


def _exact_mean(rbd, state, rtol: float) -> float:
    rbd = _flat(rbd, state)
    states = _curves._states(rbd, state)
    how = _way(rbd)
    if _first_failure_dates.followed(rbd):
        _first_failure_dates.check_states(rbd, states)
    if any(s.stationary for s in states.values()):
        how = AS_CHAIN
    elif how == AS_SERIES:
        up = _all_up(rbd, states)
        if up == 0.0:
            return 0.0
        return up * _series_mean(_series_parts(rbd, states))
    elif how in (AS_PHASES, AS_DATES) or _own_lives(states):
        return float(
            _settled(
                _by_factors(rbd, states),
                lambda factored: (np.array([factored.mean()]), np.zeros(1)),
                rtol,
                lambda value: np.maximum(np.abs(value), 1e-300),
            )[0]
        )
    return _chain(rbd, states).mean()


def first_failure_sf(
    rbd,
    x,
    state=None,
    method: str = "exact",
    t_simulation: Optional[float] = None,
    mc_samples: Optional[int] = None,
    seed: Optional[int] = None,
    engine: str = "auto",
    rtol: float = 1e-3,
):
    """See ``RepairableRBD.first_failure_sf``."""
    one_of("method", method, ("exact", "simulate"))
    times = nonnegative_times(x)
    scalar = np.ndim(x) == 0
    rtol = _check_rtol(rtol)
    if method == "exact":
        simulation_options(
            "first_failure_sf()",
            {
                "t_simulation": t_simulation,
                "mc_samples": mc_samples,
                "seed": seed,
                "engine": None if engine == "auto" else engine,
            },
        )
        with _saying_what_to_do(rbd):
            out = _exact_sf(rbd, times, state, rtol)
    else:
        first = _simulated(
            rbd,
            float(times.max()) if t_simulation is None else t_simulation,
            state,
            mc_samples,
            seed,
            engine,
        )
        out = np.array([float(np.mean(first > t)) for t in times])
    return float(out[0]) if scalar else out.reshape(np.shape(x))


def _simulated(rbd, t_simulation, state, mc_samples, seed, engine):
    """The time of the system's first failure in each simulation (inf
    without one): 0 in one that starts with the system down, whose
    history has no failure there."""
    system = rbd.simulate_timelines(
        t_simulation,
        mc_samples=mc_samples,
        seed=seed,
        engine=engine,
        state=state,
    ).system
    return np.where(system.up, system.first_failure, 0.0)


def mean_time_to_first_failure(
    rbd,
    state=None,
    method: str = "exact",
    t_simulation: Optional[float] = None,
    mc_samples: Optional[int] = None,
    seed: Optional[int] = None,
    engine: str = "auto",
    confidence: float = 0.95,
    rtol: float = 1e-3,
):
    """See ``RepairableRBD.mean_time_to_first_failure``."""
    one_of("method", method, ("exact", "simulate"))
    rtol = _check_rtol(rtol)
    if method == "exact":
        simulation_options(
            "mean_time_to_first_failure()",
            {
                "t_simulation": t_simulation,
                "mc_samples": mc_samples,
                "seed": seed,
                "engine": None if engine == "auto" else engine,
            },
        )
        with _saying_what_to_do(rbd):
            return _exact_mean(rbd, state, rtol)
    if t_simulation is None:
        raise ValueError(
            "method='simulate' needs t_simulation, the time each "
            "simulation runs to."
        )
    from scipy.stats import norm

    first = _simulated(rbd, t_simulation, state, mc_samples, seed, engine)
    limited = np.minimum(first, float(t_simulation))
    cut = int(np.sum(~np.isfinite(first)))
    if cut:
        warnings.warn(
            f"{cut} of {len(first)} simulations had no system failure by "
            f"t_simulation={t_simulation}: the estimate is their mean "
            "time to the first failure or t_simulation, a lower bound of "
            "the mean. Simulate for longer for the mean itself.",
            stacklevel=2,
        )
    n = len(limited)
    error = float(np.std(limited, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    z = float(norm.ppf(0.5 + confidence / 2.0))
    estimate = float(np.mean(limited))
    return ConfidenceInterval(
        estimate=estimate,
        lower=max(0.0, estimate - z * error),
        upper=estimate + z * error,
        confidence=confidence,
        standard_error=error,
        n_samples=n,
        method="simulated",
    )


# -- the bracket -------------------------------------------------------------


def _at_start(rbd, state) -> Tuple[float, float]:
    """``D``, the chance that the system is down in the state it starts
    from, before anything happens at 0 (a new unit is found dead on
    arrival, a stop is due), and its expected failures at 0."""
    states = _curves._states(rbd, state)
    start = _curves._nested_curve(rbd, 0.0, counts=True, start=states)
    then = start.atoms(np.nextafter(0.0, 1.0))
    down = float(start.down_at(np.zeros(1))[0]) - float(then.drop.sum())
    return down, float(then.failure.sum() + then.arriving.sum())


def _expected_failures(rbd, times: np.ndarray, state) -> np.ndarray:
    return np.asarray(
        rbd.expected_events(times, state=state).system_failures, dtype=float
    ).reshape(times.shape)


def first_failure_bounds(rbd, t, state=None) -> FirstFailureBounds:
    """See ``RepairableRBD.first_failure_bounds``."""
    times = nonnegative_times(t).ravel()
    scalar = np.ndim(t) == 0
    # (Those at ``t`` too, as its unavailability there has them.)
    failures = _expected_failures(rbd, just_after(just_after(times)), state)
    down = np.asarray(
        rbd.point_unavailability(np.concatenate(([0.0], times)), state=state),
        dtype=float,
    ).reshape(times.size + 1)
    at_start, unavailability = float(down[0]), down[1:]
    given, begun = _at_start(rbd, state)
    # (``W(0)`` counts none: at 0 itself, those of that instant.)
    lower = np.clip(1.0 - given - np.maximum(failures, begun), 0.0, 1.0)
    planned = _unplanned.takes_planned_outages(rbd)
    if planned:
        upper = np.ones(times.shape)
    else:
        # The first failure's probability never falls: it is at least the
        # unavailability at every time given up to each.
        order = np.argsort(times, kind="stable")
        highest = np.maximum.accumulate(
            np.maximum(unavailability[order], at_start)
        )
        upper = np.empty(times.shape)
        upper[order] = np.clip(1.0 - highest, 0.0, 1.0)

    def shaped(values: np.ndarray):
        return float(values[0]) if scalar else values.reshape(np.shape(t))

    return FirstFailureBounds(
        time=shaped(times),
        lower=shaped(lower),
        upper=shaped(upper),
        expected_failures=shaped(failures),
        unavailability=shaped(unavailability),
        planned_outages=planned,
    )


#: The relative accuracy of the lower bound of the mean: below the
#: expected failures' own (about 1e-7), which it is no more accurate than.
_MEAN_RTOL = 1e-8
#: The times at which the expected failures are worked out at once, in the
#: search for the time the lower bound reaches 0.
_BATCH = 16
#: The relative width that time is found to.
_END_RTOL = 1e-6


#: The expected failures left to a unit, some of which never fail, that are
#: next to none; and how far short of what is looked for the system's have to
#: be then: a thousand times as many, as the others may fail while one of
#: those units is down.
_NONE_LEFT = 1e-6
_WELL_SHORT = 1e-3


def _some_never_fail(rbd) -> bool:
    """Whether some units of a component never fail."""
    lives = [getattr(c, "reliability", None) for c in rbd.components.values()]
    return any(life is not None and never_fails(life) for life in lives)


def mean_bound_may_refuse(rbd) -> str:
    """When ``mean_time_to_first_failure_bound`` can still refuse, for its
    route ("" where it cannot)."""
    if not _some_never_fail(rbd) or _all_failures(rbd, None) is not None:
        return ""
    return (
        "where the system's expected failures level off below 1, as some "
        "units never fail: ask for the bounds at the times that matter, "
        "with first_failure_bounds(t)."
    )


def _stops_failing(rbd) -> bool:
    """Whether the system fails no more in the long run, as units that never
    fail take the others' places in the end."""
    if not _some_never_fail(rbd):
        return False
    try:
        return rbd.system_failure_frequency() == 0.0
    except (NotImplementedError, ValueError):  # it has no long run
        return False


def _all_failures(rbd, state) -> Optional[Dict[Hashable, float]]:
    """For each component some of whose units never fail, all the failures
    it will ever have: one renewed at each failure, a new unit failing with
    chance ``p``, has ``p / (1 - p)`` from new. None where that is not known
    of each."""
    if rbd._preventive or rbd._upgrades or _shutdowns.timed(rbd):
        return None
    states = _curves._states(rbd, state)
    out = {}
    for node, component in rbd.components.items():
        if node in rbd._standby or isinstance(component, type(rbd)):
            return None
        life = component.reliability
        never = never_fails(life)
        if never == 0.0:
            continue
        if node in rbd._imperfect:
            return None
        first, start = 1.0 - never, states.get(node)
        if start is not None and not start.new:
            if (
                start.stationary
                or not start.alive
                or start.start_probability < 1
            ):
                return None
            first = 1.0 - never / float(np.ravel(life.sf(start.age))[0])
        out[node] = first / never
    return out


def _bound_ends(rbd, state, up: float) -> Tuple[float, float]:
    """``(low, high)``, the second at most twice the first, with ``W(low)
    < up <= W(high)``: where the lower bound ``up - W(t)``, above 0 at the
    start, reaches 0; ``(inf, inf)`` if it never does, as where the system
    has had all the failures it will (``_all_failures``). Searched for from 1
    (whatever the unit of time): down by powers of 2, ``_BATCH`` at a time;
    up by doubling one at a time, as the expected events are worked out to
    the furthest time asked."""
    low = high = 1.0
    if _expected_failures(rbd, np.array([1.0]), state)[0] < up:
        ends, before = _stops_failing(rbd), math.inf
        ever = _all_failures(rbd, state) if ends else None
        had = False
        while True:
            events = rbd.expected_events(high, state=state)
            failures = float(events.system_failures)
            if not failures < up:
                break
            # Level since half the time, and well short of what is looked
            # for: for good, if its units had had all their failures by then.
            level = abs(failures - before) <= _NONE_LEFT * failures
            if ends and level and up - failures > _WELL_SHORT:
                if had:
                    return math.inf, math.inf
                if ever is None and failures > 0.0:
                    raise NotImplementedError(
                        "The mean of the first failure's lower bound needs "
                        "to know whether the system's expected failures ever "
                        f"reach 1: some units never fail, by {high:g} they "
                        f"have levelled off at {failures:.6g}, and whether "
                        "more are to come is not worked out for this "
                        "diagram's components. Ask for the bounds at the "
                        "times that matter, with first_failure_bounds(t)."
                    )
            before = failures
            had = ever is not None and all(
                abs(events.node_failures[node] - each) <= _NONE_LEFT
                for node, each in ever.items()
            )
            low, high = high, 2.0 * high
            if high > 1e300:
                return math.inf, math.inf
    else:
        while low == high:
            times = high * 2.0 ** -np.arange(_BATCH, 0, -1.0)
            short = _expected_failures(rbd, times, state) < up
            if not short.any():
                low = high = times[0]
                continue
            k = int(np.sum(short))
            low = times[k - 1]
            high = times[k] if k < times.size else high
    return low, high


def mean_time_to_first_failure_bound(rbd, state=None) -> float:
    """See ``RepairableRBD.mean_time_to_first_failure_bound``."""
    _requirements._require_tested_settle(rbd)
    _shutdowns.require_over_time(rbd)
    given, begun = _at_start(rbd, state)
    up = 1.0 - given
    if up <= begun:
        return 0.0
    # (The curves to the last time asked for are worked out once.)
    with rbd._sharing_curves():
        low, high = _bound_ends(rbd, state, up)
        if not math.isfinite(high):
            return math.inf
        last = high

        def failures(x: np.ndarray) -> np.ndarray:
            # Always with ``last`` among the windows, so that every call
            # sums on the same pieces and they are one function of time.
            return _expected_failures(rbd, np.append(x, last), state)[:-1]

        def bound(x: np.ndarray) -> np.ndarray:
            return np.maximum(up - failures(x), 0.0)

        # Where it reaches 0, to ``_END_RTOL``, on geometric grids.
        while high - low > _END_RTOL * high:
            times = np.geomspace(low, high, _BATCH + 2)[1:-1]
            k = int(np.sum(failures(times) < up))
            low = times[k - 1] if k else low
            high = times[k] if k < times.size else high
        # Pieces an octave long up to ``low``; the rest, to ``high``, is a
        # triangle at most ``_END_RTOL`` of the whole.
        octaves = low * 2.0 ** -np.arange(30.0, -1.0, -1.0)
        mean = _integrate(bound, np.append(0.0, octaves), _MEAN_RTOL)
        return mean + 0.5 * float(bound(np.array([low]))[0]) * (high - low)
