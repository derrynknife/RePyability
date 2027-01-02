"""A ``RepairableRBD``'s repair crews in the exact methods: whether the
crews limit or couple the components, and the crews' Markov chain
(``_crew_chain``, which copies the simulation's queue) with its rates,
state probabilities and outage terms in the long run.
``RepairableRBD``'s methods call these.
"""

import math
from collections import Counter
from functools import partial
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Hashable,
    List,
    NoReturn,
    Optional,
    Tuple,
)

import numpy as np

from repyability.rbd import (
    _ccf_chain,
)
from repyability.rbd import _crew_chain as crew_chain
from repyability.rbd import (
    _long_run,
    _phase_type,
    _repair_delay,
    _requirements,
    _sampling,
    _spec,
)
from repyability.rbd._common import (
    _constant_rate,
    _repair_rate,
)
from repyability.rbd._events import (
    _Unit,
)
from repyability.rbd._model_utils import never_fails
from repyability.rbd._phase_type import Phases
from repyability.rbd.ccf import Shocks
from repyability.rbd.dependencies import Ties
from repyability.rbd.results import CrewJob, CrewStates
from repyability.rbd.routes import Refused


def _crew_served(rbd) -> list:
    """The jobs the repair crews work on, by key: this RBD's own
    components, not a nested RBD's (which has crews of its own) nor a
    Markov component's (restored by its own transitions), and each unit
    of a standby group (``_Unit(node, unit)``)."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    served: list = []
    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD) or _markov(rbd, node):
            continue
        arrangement = rbd._standby.get(node)
        if arrangement is None:
            served.append(node)
        else:
            served.extend(
                _Unit(node, unit) for unit in range(arrangement.units)
            )
    return served


def _markov(rbd, node) -> bool:
    """Whether ``node`` is a Markov component: restored by its own
    transitions, it takes no repair crew, and beside the crews it is
    independent of the rest, as a nested RBD is."""
    arrangement = rbd._standby.get(node)
    return arrangement is not None and arrangement.key == "markov"


#: How the crews' chain of components that wear is followed
#: (``_worn_chain``), in a route's words.
WEARING = (
    "with how far each life and each repair has gone (those that are not "
    "exponential as sums of a few exponentials, closer and closer until two "
    "levels in a row agree)"
)


def _crews_limited(rbd) -> bool:
    """Whether a job may have to wait before work on it starts: there are
    fewer repair crews than components that may need one, or the crews
    have a delay or working hours."""
    if rbd.repair_crews is None:
        return False
    return _short(rbd) or bool(
        _crew_served(rbd)
        and (rbd._crew_delay is not None or rbd._crew_hours is not None)
    )


#: The crews' arguments of a diagram whose jobs never wait for one, and
#: whose crews, as many as are needed, are not paid.
UNLIMITED: Dict[str, Any] = {
    "repair_crews": None,
    "crew_cost_rate": 0.0,
    "call_out": None,
    "crew_delay": None,
    "crew_hours": None,
}


def _unlimited(rbd):
    """This diagram with work on each job starting as it falls due: built
    as it was, but with as many crews as jobs (which are not paid), and
    without their delay or working hours."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    return RepairableRBD(**{**rbd._init_args, **UNLIMITED})


def _limits(rbd) -> List[str]:
    """What may make a job wait before work on it starts, in words."""
    if not _crews_limited(rbd):
        return []
    out = []
    if _short(rbd):
        out.append("the limit on repair crews")
    if rbd.crew_delay is not None:
        out.append("the crews' delay")
    if rbd.crew_hours is not None:
        out.append("the crews' working hours")
    return out


def _job_place(job) -> tuple:
    """A job's place below its diagram's own, which names its streams (see
    ``_streams``): its component's, or its unit's."""
    return (job.node, job.unit) if isinstance(job, _Unit) else (job,)


def _delay_models(rbd) -> Dict[tuple, Any]:
    """The models of the delays before the repair crews start, by place
    (``_job_place``): each job's, with a ``crew_delay``, and at ``()`` the
    call-out crew's own, with one. Empty where no job waits."""
    out: Dict[tuple, Any] = {}
    if not _crews_limited(rbd):
        return out
    if rbd._crew_delay is not None:
        model = _spec._time_model(rbd._crew_delay.time)
        out = {_job_place(job): model for job in _crew_served(rbd)}
    if rbd._call_out is not None and rbd._call_out.delay is not None:
        out[()] = _spec._time_model(rbd._call_out.delay)
    return out


def check(rbd) -> None:
    """Refuse a built diagram whose crews' delay or working hours are given
    beside what the simulation does not follow them with yet: work that
    nobody planned at a maintenance group's stop, whose crew is not booked;
    and with working hours, a call-out crew, shutdowns, and the tests and
    replacements on condition that take time, which are not put off to a
    shift."""
    given = [
        name
        for name in ("crew_delay", "crew_hours")
        if getattr(rbd, name) is not None
    ]
    if not given:
        return
    for node in rbd._early_members:
        raise NotImplementedError(
            f"{given[0]} is not followed yet beside opportunistic "
            f"maintenance: component {node!r} may be renewed early at a "
            "stop of its maintenance group that nobody planned, so with no "
            "crew booked for it. Leave its 'opportunity' out, or leave "
            f"{' and '.join(given)} out."
        )
    if rbd.crew_hours is None:
        return
    beside = None
    if rbd.call_out is not None:
        beside = (
            "a call-out crew (when it would come off shift): leave call_out"
        )
    elif rbd._shutdowns:
        beside = (
            "shutdowns (whose work has a length of its own): leave shutdowns"
        )
    for node, inspection in rbd._inspection.items():
        if inspection.duration is not None:
            beside = (
                f"tests that take time, as those of component {node!r} do "
                "(one due off shift would have to be put off): make them "
                "'instant', which needs no crew, or leave their 'duration'"
            )
    for node, schedule in rbd._preventive.items():
        if schedule.policy == "condition" and schedule.duration is not None:
            beside = (
                "replacements on condition that take time, as those of "
                f"component {node!r} do (one due off shift would have to be "
                "put off): make them 'instant', which needs no crew, or "
                "leave their 'duration'"
            )
    if beside is not None:
        raise NotImplementedError(
            f"crew_hours is not followed yet beside {beside} out, or leave "
            "crew_hours out."
        )


def check_state(rbd, node, state) -> None:
    """Refuse component ``node`` in a repair or maintenance under way at
    the start (``state``, down for a while) whose crew has a delay or
    working hours, or that waits out a delay of its own before it asks for
    one: how much of the work is done is not said."""
    if node not in _crew_served(rbd) or not state.down_for:
        return
    if rbd.crew_hours is not None:
        what = "working hours (crew_hours)"
    elif rbd.crew_delay is not None and not state.maintenance:
        what = "a delay before work starts (crew_delay)"
    elif _delays_crews(rbd, node) and not state.maintenance:
        what = "a delay before it asks for a crew (repair_delay)"
    else:
        return
    raise NotImplementedError(
        f"Component {node!r} has been down for {state.down_for:g}, and with "
        f"{what} that does not say how much of the work is done: leave its "
        "down_for at 0 (its repair is then just begun), or leave it out "
        "(new)."
    )


def _delays_crews(rbd, node) -> bool:
    """Whether a repair of ``node`` waits out a delay of its own (its
    ``"repair_delay"``) before it asks for one of the limited crews: it is
    then down for longer than the crew works on it."""
    return node in rbd._delays and _crews_limited(rbd)


def check_delays(rbd) -> None:
    """Refuse a built diagram in which a repair waits out a delay of its own
    before it asks for one of the limited crews, where the simulation does
    not follow the two apart."""
    from repyability.rbd import _event_loop

    for node in rbd._delays:
        if not _delays_crews(rbd, node):
            continue
        tests = rbd._inspection.get(node)
        samplers = map(_sampling.stream_sampler, rbd._delays[node])
        if tests is not None and tests.duration is not None:
            why = (
                "its tests take time, and its crew would go from the test "
                "that finds a failure to the repair: make them 'instant'"
            )
        elif None in (_event_loop._life_sampler(rbd, node), *samplers):
            why = (
                "its life, its delay or its repair draws its times its own "
                "way: give surpyval models of them"
            )
        else:
            continue
        raise NotImplementedError(
            f"Component {node!r} has a repair_delay before it asks for one "
            f"of the {rbd.repair_crews} repair crew(s), which is not "
            f"simulated where {why}, or give no repair_crews (each repair "
            "then has a crew of its own)."
        )


def require_stepped(rbd) -> None:
    """Refuse to step a diagram event by event in which a repair waits out
    a delay of its own before it asks for one of the limited crews (or in
    which a nested RBD's does): its draws do not keep the two apart."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    for node, component in rbd.components.items():
        if isinstance(component, RepairableRBD):
            require_stepped(component)
        elif _delays_crews(rbd, node):
            raise NotImplementedError(
                f"Component {node!r} has a repair_delay before it asks for "
                "one of the limited repair crews, which stepping a "
                "simulation event by event does not draw apart from the "
                "repair: simulate it with availability() or "
                "simulate_timelines()."
            )


def _call_when(rbd) -> int:
    """How many waiting jobs call the call-out crew (``call_out``'s
    ``"when_waiting"``); 0 with none, or where no job can wait."""
    call_out = getattr(rbd, "_call_out", None)
    if call_out is None or not _crews_limited(rbd):
        return 0
    return call_out.when_waiting


def _call_out_priced(rbd) -> bool:
    """Whether a call-out crew that can be called costs anything."""
    call_out = getattr(rbd, "_call_out", None)
    return bool(
        call_out is not None
        and (call_out.fee or call_out.rate)
        and _crews_limited(rbd)
    )


def _call_out_charge(rbd, calls, engaged):
    """What the call-out crew costs for ``calls`` call-outs and a time
    ``engaged``: its fee each time it comes, and its rate while engaged."""
    return rbd._call_out.fee * calls + rbd._call_out.rate * engaged


def _call_out_vector(rbd, chain) -> np.ndarray:
    """The rate at which the call-out crew costs in each state of the
    crews' ``chain``: its fee at the rate it is called there, and its
    rate where it is engaged."""
    return _call_out_charge(rbd, chain.calls, chain.engaged.astype(float))


def _call_out_counted(rbd, chain) -> Any:
    """``_call_out_vector`` as the chain is followed over time with it."""
    return chain.counted(
        rbd._call_out.fee * chain.called,
        rbd._call_out.rate * chain.engaged.astype(float),
    )


def _call_out_cost_rate(rbd, working_nodes, broken_nodes) -> float:
    """The call-out crew's long-run cost per unit time, from the crews'
    chain without the nodes held (0.0 where it costs nothing)."""
    if not _call_out_priced(rbd):
        return 0.0
    chain = _crew_chain(rbd, working_nodes or (), broken_nodes or ())
    return float(chain.probabilities @ _call_out_vector(rbd, chain))


def _require_unlimited_crews(
    rbd,
    assumes: str = "these values assume",
    advice: str = "Simulate the system with availability() or cost().",
) -> None:
    """Raise if a job may wait for a repair crew: components then no
    longer fail and recover independently, which ``assumes`` (what
    assumes it, and ``assume``): do ``advice`` instead."""
    if rbd._crews_couple():
        raise NotImplementedError(
            f"{_can_wait(rbd)}, so the components no longer fail and "
            f"recover {_alone(rbd)}, which {assumes}. {advice}"
        )


def _jobs(rbd) -> float:
    """How many jobs the repair crews may have: this diagram's, and those
    of the copies it may be given (``_with_copies``)."""
    return len(_crew_served(rbd)) + rbd._jobs_to_come


def _delay_in_repair(rbd, node) -> Any:
    """The crews' delay where it is a part of each repair of ``node``, a
    model of the time; None where there is none to add. It is one where the
    crews work on nothing but the two units of a standby pair, and the delay
    comes before each repair: every job's (``"per": "job"``, a crew that goes
    on to the next one too), or, with a crew for each unit, every call's. The
    crew is held through both, so a repair is the delay and then the work."""
    delay, arrangement = rbd._crew_delay, rbd._standby.get(node)
    if (
        delay is None
        or rbd._crew_hours is not None
        or _call_when(rbd)
        or arrangement is None
        or arrangement.key == "markov"
        or arrangement.rates is not None
        or (arrangement.units, arrangement.k) != (2, 1)
        or _jobs(rbd) != 2
        or (delay.per == "call" and rbd.repair_crews < 2)
    ):
        return None
    if isinstance(delay.time, float):
        return _repair_delay.fixed_time(delay.time)
    return delay.time


def _short(rbd) -> bool:
    """Whether there are fewer repair crews than jobs."""
    return rbd.repair_crews < _jobs(rbd)


def _with_copies(rbd, copies: Dict[Hashable, float]):
    """This diagram as its crews find it when up to ``copies[node]`` more
    of each node may be fitted (``inf``: any number): each copy is as many
    jobs more as its node is, so whether a job can wait for a crew
    (``_crews_limited``, ``_crews_couple``) is asked of them all. The
    diagram itself with no copy that needs a crew."""
    if rbd.repair_crews is None:
        return rbd
    own = Counter(
        job.node if isinstance(job, _Unit) else job
        for job in _crew_served(rbd)
    )
    more = sum(n * own[node] for node, n in copies.items() if own[node])
    if not more:
        return rbd
    out = rbd._shallow_copy()
    out._jobs_to_come = more
    return out


def _can_wait(rbd) -> str:
    """That a job may have to wait, as a refusal begins."""
    if _short(rbd):
        own = len(_crew_served(rbd))
        copies = " and their copies" if rbd._jobs_to_come else ""
        return (
            f"With {rbd.repair_crews} repair crew(s) for "
            f"{own} component{'s' * (own != 1)}{copies}, a component "
            "can wait for a crew"
        )
    return (
        f"With {' and '.join(_limits(rbd))}, work on a repair can start "
        "later than the failure"
    )


def _alone(rbd) -> str:
    """What the components are no more then."""
    return "independently" if _short(rbd) else "by their own models alone"


def _no_crew_chain(rbd, why: str) -> NoReturn:
    """Raise that the repair crews' Markov chain does not cover this RBD,
    because ``why``."""
    raise NotImplementedError(
        f"{_can_wait(rbd)}, and the exact long-run values come from a "
        "Markov chain of the components' states and the repair queue: "
        f"{why}. Simulate the system with availability() or cost()."
    )


def _crew_chain_nodes(rbd) -> list:
    """The components the repair crews work on, for their chain (see
    ``_crew_chain.py``). Raise if it does not cover them: scheduled
    maintenance or inspection, imperfect repair, a standby group's units, a
    delay before a repair asks for its crew, or the crews' working hours."""
    assert rbd.repair_crews is not None  # limited crews only
    if rbd.crew_hours is not None:
        _no_crew_chain(
            rbd, "it has no place for the crews' working hours (crew_hours)"
        )
    for node in rbd._standby:
        if _markov(rbd, node):
            continue  # no crew's job (``_crew_served``)
        _no_crew_chain(
            rbd,
            "it has no place for a standby group, which component "
            f"{node!r} is",
        )
    nodes = list(_crew_served(rbd))
    for node in nodes:
        if node in rbd._preventive:
            _no_crew_chain(
                rbd,
                "it has no place for scheduled maintenance, which "
                f"component {node!r} has",
            )
        if node in rbd._inspection:
            _no_crew_chain(
                rbd,
                "it has no place for inspections, which component "
                f"{node!r} has",
            )
        if node in rbd._imperfect:
            _no_crew_chain(
                rbd,
                "it has no place for imperfect repair, which component "
                f"{node!r} has",
            )
        if _delays_crews(rbd, node):
            _no_crew_chain(
                rbd,
                "it has no place for a delay before a repair asks for its "
                f"crew, which component {node!r} has (its repair_delay)",
            )
    return nodes


def _wears(rbd, held: Collection[Hashable] = ()) -> bool:
    """Whether a life or a repair that the crews' chain follows, of a
    component that is not ``held``, is not exponential, or a delay of the crews
    that come to them has no stages, so that how far it has gone is followed
    too (``_worn_chain``). (A standby group's units, which it does not follow,
    are none.)"""
    served = [
        rbd.components[node]
        for node in _crew_served(rbd)
        if node in rbd.components and node not in held
    ]
    if any(
        _constant_rate(component.reliability) is None
        or _repair_rate(component.time_to_replace) is None
        for component in served
    ):
        return True
    return bool(served) and any(
        delay is not None and _phase_type.exact(delay) is None
        for delay in _delays(rbd)
    )


def _crew_chain_rates(rbd) -> Dict[Any, Tuple[float, float]]:
    """The failure and repair rates (``inf`` for an instant repair) of
    the components of the crews' chain (``_crew_chain_nodes``), for an
    analysis that needs them. Raise if a life or a repair time is not
    exponential, or the chain has more states than it is solved for."""
    rates: Dict[Any, Tuple[float, float]] = {}
    for node in _crew_chain_nodes(rbd):
        component = rbd.components[node]
        life = _constant_rate(component.reliability)
        if life is None:
            _no_crew_chain(
                rbd,
                "it needs exponential lives (a constant failure rate), "
                f"and the life of component {node!r} is not one",
            )
        repair = _repair_rate(component.time_to_replace)
        if repair is None:
            _no_crew_chain(
                rbd,
                "it needs exponential repair times (or instant repair), "
                f"and the repair times of component {node!r} are not",
            )
        rates[node] = (life, repair)
    priorities = tuple(rbd._priority.get(node, 0.0) for node in rates)
    instant = tuple(math.isinf(repair) for _, repair in rates.values())
    call_when = _call_when(rbd)
    jobs = _with_delays(rbd, [repair for _, repair in rates.values()])
    # (Kept beside the chains, under a key of another shape.)
    counts = rbd._cache.kept("crew_chains")
    key = (priorities, instant, rbd.repair_crews, call_when, None, jobs)
    if key not in counts:
        counts[key] = crew_chain.state_count(*key)
    if counts[key] > crew_chain.MAX_STATES:
        # (With either, the states are counted no further than the limit.)
        some = bool(call_when) or jobs is not None
        _no_crew_chain(
            rbd,
            (
                "here it has more than the "
                if some
                else f"here it has {counts[key]:,} states, more than the "
            )
            + f"{crew_chain.MAX_STATES:,} "
            + ("states " if some else "")
            + "it is solved for",
        )
    return rates


def _delays(rbd) -> Tuple[Any, Any, Any]:
    """How long a crew takes to come to a job: one called to it, one that
    goes on to it from the job before, and the call-out crew. Each a model
    of the time, or None for no time at all."""
    own = None if rbd._call_out is None else rbd._call_out.delay

    def model(time) -> Any:
        model = _spec._time_model(time)
        return None if _repair_rate(model) == math.inf else model

    called = onward = None
    if rbd._crew_delay is not None:
        called = model(rbd._crew_delay.time)
        onward = called if rbd._crew_delay.per == "job" else None
    return called, onward, called if own is None else model(own)


def require_comes(rbd, refuse: Callable[[str], Any]) -> None:
    """Have ``refuse`` raise, given why, if what follows how long the crews
    take to come over time (``_any_lives``) has no place for it: a time with
    no distribution function, or one that may have no end."""
    for delay in _delays(rbd):
        if delay is None:
            continue
        if not callable(getattr(delay, "ff", None)):
            refuse(
                "it follows how long the repair crews take to come over "
                "time, which has no distribution function (ff) to take it "
                "from"
            )
        if never_fails(delay) > 0.0:
            refuse(
                "it follows how long the repair crews take to come over "
                "time, and has no place for one that may never come"
            )


def _with_delays(
    rbd, repairs: list, refuse: Optional[Callable[[str], Any]] = None
) -> Optional[tuple]:
    """Repairs (each its rate, or its phases) as the crews' chain takes
    them with the crews' delays (each a ``_crew_chain.Job``), or None with
    no delay. If the chain has no place for a delay (neither exponential,
    nor an Erlang's), ``refuse`` it, by default as the crews' chain."""
    if rbd._crew_delay is None and (
        rbd._call_out is None or rbd._call_out.delay is None
    ):
        return None

    def phases(model, name: str) -> Optional[Phases]:
        if model is None:
            return None  # no delay
        found = _phase_type.exact(model)
        if found is None:
            (refuse or partial(_no_crew_chain, rbd))(
                f"it follows {name} in stages, which takes an exponential "
                "time or a Gamma time of a whole shape (one of shape k and "
                "rate k / mean is the nearer to a fixed time the larger k)"
            )
        return found

    called, onward, call_out = _delays(rbd)
    first = phases(called, "crew_delay")
    delays = (
        first,
        first if onward is called else None,
        (
            first
            if call_out is called
            else phases(call_out, "call_out's 'delay'")
        ),
    )
    return tuple(crew_chain.delayed(repair, *delays) for repair in repairs)


def _chain_repairs(rbd, nodes, rates: Dict[Any, Tuple[float, float]]) -> list:
    """The repairs of ``nodes``, of these ``rates`` (failure, repair), as
    the crews' chain takes them: each its rate, or with the crews' delays
    its ``_crew_chain.Job``."""
    repairs = [rates[node][1] for node in nodes]
    return list(_with_delays(rbd, repairs) or repairs)


def _crew_failures(rbd, node, working=(), broken=()) -> float:
    """How often a component of the crews' chain fails, in the long run
    (each of its failures a repair), with the nodes ``working`` and
    ``broken`` held."""
    chain = _crew_chain(rbd, working, broken)
    failing = chain.failures()[:, chain.nodes.index(node)]
    return float(chain.probabilities @ failing)


def _crew_failure_rate(rbd, node) -> Optional[float]:
    """The rate at which a component of the crews' chain fails while it is
    up, where that is always the same: its life's, and that of the shocks of
    its ``Shocks`` group. None where it wears, or its life depends on
    others."""
    rate = _constant_rate(rbd.components[node].reliability)
    tied = any(node in group.members for group in rbd._tied_groups)
    if rate is None or tied:
        return None
    return rate + _requirements._shock_rate(rbd, node)


def _crew_causes(
    rbd, nodes, rates: Optional[dict] = None, refuse: Any = None
) -> Tuple[Dict[Any, Optional[float]], List[tuple]]:
    """The causes of failure of the crews' chain's ``nodes`` with
    common-cause groups (#251), as the simulation strikes them (see
    ``_ccf_groups._shared_causes``): each node's own cause's rate (its
    failure rate, outside the groups; None where it wears, and its own cause
    is its life), and the shared causes, each ``(the
    places in nodes of the members it strikes, in the diagram's order,
    which is the order the simulation's queue takes failures at one
    instant in (see ``_events._EventQueue``); its rate; its group's
    place)``. A member not among ``nodes`` (held working, it never fails,
    and held broken it is never repaired) is struck no more, and the
    causes it shares still strike the others. Raise if the chain does not
    take a group in: a member repaired instantly, or one that wears and
    whose failures the group splits. The shocks that fail a member that wears
    alone are a shared cause too, of its own. ``rates`` are the members'
    failure and repair rates (None: not constant), by default from the crews'
    chain (``_crew_chain_rates``); the first failure's chain gives its
    own; and ``refuse`` raises, given why, by default for the crews'."""
    refuse = refuse or partial(_no_crew_chain, rbd)
    if rates is None:
        rates = _crew_chain_rates(rbd)
    own = {node: rates[node][0] for node in nodes if node in rates}
    place = {node: k for k, node in enumerate(nodes)}
    order = {node: k for k, node in enumerate(rbd.components)}
    shared: List[tuple] = []
    for g, group in enumerate(rbd.ccf_groups):
        members = list(group.members)
        if not {*members} & {*place}:
            continue
        where = f"common-cause group {members}"
        for member in members:
            if rates[member][1] == math.inf:
                refuse(
                    f"it takes no member of a common-cause group repaired "
                    f"instantly, as member {member!r} of {where} is",
                )
        # A Shocks group's shocks add to each member's own rate; the
        # other models split the members' one.
        wear = {m for m in members if rates[m][0] is None}
        lives: Any
        if isinstance(group.model, Shocks):
            lives = tuple(rates[member][0] or 0.0 for member in members)
        elif wear:
            refuse(
                "it takes a common-cause group of members that wear only "
                "where shocks fail them (Shocks), as the other models split "
                "a constant failure rate, and the life of member "
                f"{min(wear, key=members.index)!r} of {where} is not "
                "exponential",
            )
        else:
            lives = rates[members[0]][0]
        alone = dict.fromkeys(wear & {*place}, 0.0)
        for struck, rate in _ccf_chain.causes(group.model, members, lives):
            left = sorted(
                (members[i] for i in struck if members[i] in place),
                key=order.__getitem__,
            )
            if len(left) > 1:
                shared.append((tuple(place[m] for m in left), rate, g))
            elif left and left[0] in alone:
                alone[left[0]] += rate
            elif left and len(struck) == 1:
                own[left[0]] = rate
            elif left:
                own[left[0]] += rate
        shared += [((place[m],), rate, g) for m, rate in alone.items() if rate]
    return own, shared


def _worn() -> Any:
    """``_worn_chain``, which imports this module."""
    from repyability.rbd import _worn_chain

    return _worn_chain


def _require_crew_chain(rbd) -> None:
    """Raise if the exact long-run values with limited repair crews
    cannot be computed: the Markov chain does not cover the components
    (see ``_crew_chain_rates``), their common-cause groups (#251, see
    ``_crew_causes``) or what dependencies tie together, or nested RBDs'
    calendars fall together (see ``_require_calendars``), or a component
    draws on a shelf of spares (see ``_require_no_shelves``)."""
    _requirements._require_no_shelves(rbd)
    nodes = _crew_chain_nodes(rbd)
    if _wears(rbd):
        _worn().require(rbd, nodes, partial(_no_crew_chain, rbd))
    else:
        _crew_chain_rates(rbd)
        if rbd.ccf_groups:
            _crew_causes(rbd, nodes)
    for group in rbd._tied_groups:
        for member in group.members:
            if member not in nodes:
                _no_crew_chain(
                    rbd,
                    "it takes components whose lives depend on others "
                    "where the crews repair those too, and "
                    f"component {member!r} has repairs of its own",
                )
    _requirements._require_calendars(rbd)


def _crew_chain(
    rbd,
    working: Collection[Hashable] = (),
    broken: Collection[Hashable] = (),
) -> "crew_chain.CrewChain":
    """The Markov chain of the components the repair crews work on, and
    its long-run distribution (see ``_crew_chain.py``), leaving out the
    nodes held ``working`` or ``broken``: held working a node never fails,
    and held broken it is never repaired, so neither needs a crew. Solved
    once for each set of rates and kept. Where a life or a repair is not
    exponential, see ``_worn_chain``."""
    _require_crew_chain(rbd)
    if _wears(rbd):
        nodes = [n for n in _crew_chain_nodes(rbd) if n not in working]
        return _worn().of(rbd, nodes, _can_wait(rbd), broken)
    rates = _crew_chain_rates(rbd)
    assert rbd.repair_crews is not None  # limited crews only
    forced = {*working, *broken}
    nodes = [node for node in rates if node not in forced]
    priorities = [rbd._priority.get(node, 0.0) for node in nodes]
    call_when = _call_when(rbd)
    own = {node: rates[node][0] for node in nodes}
    shared: List[tuple] = []
    if rbd.ccf_groups:
        own, shared = _crew_causes(rbd, nodes)
    repairs = _chain_repairs(rbd, nodes, rates)
    ties = None
    if rbd._ties is not None:
        ties = Ties(nodes, rbd.dependencies, broken)
    key = (
        rbd.repair_crews,
        call_when,
        tuple(zip(nodes, (own[node] for node in nodes), repairs, priorities)),
        tuple(shared),
        None if ties is None else ties.key(),
    )
    cache = rbd._cache.kept("crew_chains")
    if key not in cache:
        cache[key] = crew_chain.solve(
            nodes,
            [own[node] for node in nodes],
            repairs,
            priorities,
            rbd.repair_crews,
            call_when,
            shared,
            ties=ties,
        )
    return cache[key]


def _chain_probabilities(
    rbd, working_nodes, broken_nodes
) -> Tuple[dict, np.ndarray]:
    """With limited repair crews, every node's availability in each
    state of their Markov chain (1 or 0 for the components the crews
    work on and those held working or broken, and a nested RBD's own
    long-run availability, as it has crews of its own), and the states'
    long-run probabilities: the long-run values are then averages over
    the states, as over the times of ``_long_run_grid``."""
    working_nodes = set(working_nodes or ())
    broken_nodes = set(broken_nodes or ())
    rbd._validate_node_overrides(working_nodes, broken_nodes)
    chain = _crew_chain(rbd, working_nodes, broken_nodes)
    size = len(chain.probabilities)
    out: dict = {
        node: chain.up[:, k].astype(float)
        for k, node in enumerate(chain.nodes)
    }
    for node, component in rbd.components.items():
        if node in working_nodes:
            out[node] = np.ones(size)
        elif node in broken_nodes:
            out[node] = np.zeros(size)
        elif node not in out:
            out[node] = np.full(size, float(component.mean_availability()))
    for node in rbd.in_or_out:
        out[node] = np.ones(size)
    return out, chain.probabilities


def crew_jobs(rbd) -> List[CrewJob]:
    """See ``RepairableRBD.crew_jobs``."""
    return [
        (
            CrewJob(key.node, key.unit)
            if isinstance(key, _Unit)
            else CrewJob(key, None)
        )
        for key in _crew_served(rbd)
    ]


def _require_coupling_crews(rbd) -> None:
    """Raise (``routes.Refused``) if no job can wait for a repair crew
    behind another component's, so that there is no crews' chain: the
    crews are unlimited, or as many as their jobs, or serve one standby
    group's units alone (whose own chain counts them)."""
    if not rbd._crews_couple():
        raise Refused(
            "No job here can wait for a repair crew behind another "
            "component's (the crews are unlimited, as many as their jobs, "
            "or serve one standby group's units alone), so the components "
            "fail and recover independently, with no crews' chain: "
            "node_availability gives each one's long-run availability."
        )


def crew_states(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> CrewStates:
    """See ``RepairableRBD.crew_states``."""
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    _require_coupling_crews(rbd)
    availability, probabilities = _chain_probabilities(rbd, working, broken)
    chain = _crew_chain(rbd, working, broken)
    return CrewStates(
        availability,
        probabilities,
        np.array(chain.calls, dtype=float),
        chain.engaged.astype(float),
    )


def _chain_outage_terms(
    rbd, working_nodes, broken_nodes
) -> Tuple[List[Tuple[Any, float]], float]:
    """``_outage_terms`` with limited repair crews, over the
    states of their Markov chain: in each, a component fails at its rate
    there (its own cause's, in a common-cause group), and takes the system
    down if it is critical there. A nested RBD enters through its own
    frequencies, as it has crews of its own."""
    availability, unavailability, weights = (
        _long_run._long_run_unavailabilities(rbd, working_nodes, broken_nodes)
    )
    forced = set(working_nodes or ()) | set(broken_nodes or ())
    chain = _crew_chain(rbd, working_nodes or (), broken_nodes or ())
    failing = dict(zip(chain.nodes, chain.failing().T))
    birnbaum = rbd._birnbaum_importance(
        availability, node_failures=unavailability
    )
    terms: List[Tuple[Any, float]] = []
    planned = 0.0
    for node in rbd.components:
        if node in forced:
            continue
        importance = np.asarray(birnbaum[node])
        if node in failing:
            node_failures, node_planned = failing[node], 0.0
        else:
            node_failures, _, node_planned = _long_run._node_frequencies(
                rbd, node
            )
        terms.append((node, float(weights @ (importance * node_failures))))
        planned += float(weights @ (importance * node_planned))
    if rbd.ccf_groups:
        # Each group's shared causes: a strike takes the system down
        # where it is up, and down with the members struck down.
        from repyability.rbd import _curves

        struck = chain.per_state(
            _curves._crew_strikes(rbd, chain, availability)
        )
        for g, group in enumerate(rbd.ccf_groups):
            terms.append((tuple(group.members), float(weights @ struck[:, g])))
    return terms, planned
