"""A ``RepairableRBD``'s repair crews in the exact methods: whether the
crews limit or couple the components, and the crews' Markov chain
(``_crew_chain``, which copies the simulation's queue) with its rates,
state probabilities and outage terms in the long run.
``RepairableRBD``'s methods call these.

Where the whole chain has more states than it is solved for, one that follows
at most so many components down at once takes its place (``_cut_chain``): as
many as it takes for what it leaves out not to matter. How far that can put
any probability off is known (``CrewChain.missed``), and it is held to the
rarest event that a value of the system turns on, which is that all of a
minimal cut set is down at once (``_rarest``).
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
    NamedTuple,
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
    _safe_mean,
)
from repyability.rbd._covariate_schedule import is_scheduled
from repyability.rbd._events import (
    _Unit,
)
from repyability.rbd._from_zero import _NEGLIGIBLE
from repyability.rbd._model_utils import is_nudging, never_fails
from repyability.rbd._phase_type import Phases
from repyability.rbd.ccf import Shocks
from repyability.rbd.dependencies import Ties
from repyability.rbd.results import CrewJob, CrewStates
from repyability.rbd.routes import Refused
from repyability.utils.vectors import WITHIN

#: How far off a chain that leaves out its longest queues may put any
#: probability, as a share of that of the rarest event a value of the system
#: turns on: half of what a result may be off by (``docs/accuracy.md``), as an
#: importance is a difference of two.
_MAY_MISS = 5e-4
#: The most minimal cut sets that such a chain is held to.
_MOST_CUT_SETS = 5_000
#: What such a chain is not right for, as a refusal says it.
EACH_CAPACITY = "the chance of each capacity"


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


def _own_rates(rbd, nodes: Collection[Hashable]) -> Dict[Any, tuple]:
    """The failure and repair rates (``inf`` for an instant repair) of these
    components, each None where the life or the repair is not exponential."""
    return {
        node: (
            _constant_rate(rbd.components[node].reliability),
            _repair_rate(rbd.components[node].time_to_replace),
        )
        for node in nodes
    }


def _wears(
    rbd, held: Collection[Hashable] = (), over_time: bool = False
) -> bool:
    """Whether the crews' chain follows how far lives and repairs have gone
    (``_worn_chain``): a life or a repair, of a component that is not
    ``held``, is not exponential, or a delay of the crews that come to them
    has no stages. (But not for the long run, unless it is ``over_time``,
    where that turns on the means of the lives alone: ``_more_than_means``. A
    standby group's units, which it does not follow, are none.)"""
    if rbd._in_stages:
        return True
    rates = _own_rates(
        rbd,
        [
            n
            for n in _crew_served(rbd)
            if n in rbd.components and n not in held
        ],
    )
    lives, repairs = zip(*rates.values()) if rates else ((), ())
    if (
        None in repairs
        or rates
        and any(
            delay is not None and _phase_type.exact(delay) is None
            for delay in _delays(rbd)
        )
    ):
        return True
    return None in lives and (over_time or bool(_more_than_means(rbd, rates)))


def _crew_chain_rates(rbd) -> Dict[Any, Tuple[float, float]]:
    """The failure and repair rates (``inf`` for an instant repair) of
    the components of the crews' chain (``_crew_chain_nodes``), for what needs
    them: of a life that is not exponential, one over its mean, where that is
    all the long run turns on (see ``_more_than_means``). Raise if a life or a
    repair time is not exponential otherwise, or the crews come in a time
    that has no stages."""
    rates = _own_rates(rbd, _crew_chain_nodes(rbd))
    for node, (_, repair) in rates.items():
        if repair is None:
            _no_crew_chain(
                rbd,
                "it needs exponential repair times (or instant repair), "
                f"and the repair times of component {node!r} are not",
            )
    wears = [node for node, (life, _) in rates.items() if life is None]
    why = _more_than_means(rbd, rates) if wears else ""
    if why:
        _no_crew_chain(
            rbd,
            "it needs exponential lives (a constant failure rate), and the "
            f"life of component {wears[0]!r} is not one. (In the long run a "
            "life that wears is taken by its mean alone where every repair is "
            "exponential, all at one rate, first come, first served: "
            f"{why}.)",
        )
    for node in wears:
        life = rbd.components[node].reliability
        rates[node] = _mean_rate(life), rates[node][1]
    # (Which raises where the chain has no place for a delay.)
    _with_delays(rbd, [repair for _, repair in rates.values()])
    return rates


def _mean_rate(life) -> float:
    """How often a unit of this ``life``, as good as new after each repair,
    fails while it is up: one over its mean. 0 where that says too little of
    it: where the mean has no end, as some units never fail say, or units are
    dead on arrival, or how long one lives turns on the date it is put in (a
    ``ClockLife``)."""
    mean = _safe_mean(life)
    if not 0.0 < mean < math.inf or is_scheduled(life) or never_fails(life):
        return 0.0
    if not callable(getattr(life, "ff", None)):
        return 0.0  # (None to tell a share dead on arrival by.)
    dead, by_then = np.ravel(life.ff(np.array([0.0, mean])))
    return 0.0 if dead > _NEGLIGIBLE * by_then else 1.0 / mean


def _more_than_means(rbd, rates: Dict[Any, tuple]) -> str:
    """What more than the means of their lives the long run of the crews'
    components turns on, given their ``rates`` (``_own_rates``), some of the
    lives not exponential: "" if nothing.

    There is nothing more where every repair is exponential, at one rate
    whatever it is of, and the jobs are taken first come, first served (F.
    Baskett, K. M. Chandy, R. R. Muntz and F. G. Palacios, "Open, closed, and
    mixed networks of queues with different classes of customers", Journal of
    the ACM 22(2), 1975: the components go round between a place where each
    stays for its life, and none waits, and the crews). The units at work are
    then as far into their lives as they would each be by themselves, whatever
    the queue, so that each fails at one over its mean life in every state."""
    repairs = [repair for _, repair in rates.values()]
    if max(repairs) > min(repairs) * WITHIN or math.inf in repairs:
        return "the repairs here are not all at one rate"
    if len({rbd._priority.get(node, 0.0) for node in rates}) > 1:
        return "some jobs here go first (a priority)"
    if rbd._call_out is not None or rbd._crew_delay is not None:
        return "the crews here take time to come, or call another out"
    if rbd._joint_groups:
        return "the components here fail together, or need each other"
    if not all(
        _mean_rate(rbd.components[node].reliability)
        for node, (life, _) in rates.items()
        if life is None
    ):
        return (
            "a life here has no finite mean (some units never fail, say), or "
            "units dead on arrival, or turns on the date"
        )
    return ""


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


def _require_covered(rbd, over_time: bool = False) -> None:
    """Raise if the repair crews' Markov chain does not cover the components
    (see ``_crew_chain_rates``), their common-cause groups (#251, see
    ``_crew_causes``) or what dependencies tie together, or nested RBDs'
    calendars fall together (see ``_require_calendars``), or a component
    draws on a shelf of spares (see ``_require_no_shelves``): in the long run,
    or ``over_time``."""
    _requirements._require_no_shelves(rbd)
    nodes = _crew_chain_nodes(rbd)
    if _wears(rbd, over_time=over_time):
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


def _require_crew_chain(rbd, over_time: bool = False) -> None:
    """Raise if the values with limited repair crews, in the long run or
    ``over_time``, cannot be worked out from their Markov chain: it does not
    cover the diagram (see ``_require_covered``), or has too many states and
    cannot do with fewer (see ``_cut_chain``)."""
    _require_covered(rbd, over_time)
    if not _whole(rbd, over_time):
        _cut_chain(rbd, _queue(rbd), {})


def _whole(rbd, over_time: bool = False) -> bool:
    """Whether the chain of the components that the crews work on, which it
    covers, is followed in all its states (as one that follows how far lives
    and repairs have gone always is)."""
    return (
        _wears(rbd, over_time=over_time)
        or _queue(rbd).states(rbd._cache) <= crew_chain.MOST_STATES
    )


def _require_whole_chain(rbd, what: str, over_time: bool = False) -> None:
    """Raise where the crews' chain raises, or is not followed in all its
    states: ``what`` may turn on rarer ones than those it is held to (see
    ``_cut_chain``)."""
    _require_crew_chain(rbd, over_time)
    if not _whole(rbd, over_time):
        _no_crew_chain(
            rbd,
            f"here {_too_many(rbd, _queue(rbd))}, and with its longest queues "
            "left out it is right for the system's availability, failures "
            f"and costs, but not for {what}",
        )


def _too_many(rbd, queue: "_Queue") -> str:
    """That a ``queue``'s chain has too many states."""
    states, limit = queue.states(rbd._cache), crew_chain.MOST_STATES
    if queue.delayed():  # (counted no further)
        return f"it has more than the {limit:,} states it is solved for"
    return (
        f"it has {states:,} states, more than the {limit:,} it is solved for"
    )


class _Queue(NamedTuple):
    """What the chain of some of the components that the crews work on is
    made of: the ``nodes``, each one's own failure rate and its repair (see
    ``_chain_repairs``) and priority, the crews, the ``shared`` causes (see
    ``_crew_causes``), and how lives depend on each other (``ties``)."""

    nodes: List[Hashable]
    failures: List[float]
    repairs: list
    priorities: List[float]
    crews: int
    call_when: int
    shared: List[tuple]
    ties: Optional[Ties]

    def delayed(self) -> bool:
        """Whether a crew takes time to come to a repair."""
        return any(isinstance(job, crew_chain.Job) for job in self.repairs)

    def plain(self) -> bool:
        """Whether each node fails and is repaired at a rate of its own
        alone, as the chain that leaves out states takes them."""
        return not (self.shared or self.ties or self.delayed())

    def alike(self) -> tuple:
        """What decides the chain's states: neither the rates nor, but where
        lives depend on each other, which the nodes are (so that the chains
        with one or another of them held, for the importances, have theirs
        enumerated once)."""
        return (
            self.crews,
            self.call_when,
            tuple(map(crew_chain.shape, self.repairs)),
            tuple(self.priorities),
            tuple((struck, group) for struck, _, group in self.shared),
            self.ties and (tuple(self.nodes), self.ties.key()),
        )

    def driving(self) -> np.ndarray:
        """The rates that drive the chain (``crew_chain.driving``)."""
        return crew_chain.driving(self.failures, self.repairs, self.shared)

    def key(self, most: int) -> Tuple[tuple, tuple]:
        """What the chain is kept under, with at most ``most`` down: what
        decides its states, and its nodes and their rates."""
        own = tuple(self.nodes), tuple(self.failures), tuple(self.repairs)
        return (self.alike(), most), (*own, tuple(self.shared))

    def states(self, cache, most: int = 0) -> int:
        """How many states the chain has, with at most ``most`` components
        down (0: any number), counted once and kept."""
        kept, key = cache.kept("crew_moves"), ("states", self.alike(), most)
        if key not in kept:
            jobs = [crew_chain.as_job(repair) for repair in self.repairs]
            kept[key] = crew_chain.state_count(
                self.priorities,
                [job.called is None for job in jobs],
                self.crews,
                self.call_when,
                jobs=jobs if self.delayed() else None,
                limit=crew_chain.MOST_STATES + 1,
                most=most,
            )
        return kept[key]

    def solved(self, cache, most: int = 0) -> "crew_chain.CrewChain":
        """The chain and its long run, solved once for each set of rates and
        kept, its states enumerated once for them all
        (``crew_chain.Moves``)."""
        key = alike, _ = self.key(most)
        chains, moves = cache.kept("crew_chains"), cache.kept("crew_moves")
        if key not in chains:
            solved = crew_chain.solve(
                self.nodes,
                self.failures,
                self.repairs,
                self.priorities,
                self.crews,
                self.call_when,
                self.shared,
                ties=self.ties,
                most=most,
                moves=moves.get(alike),
            )
            chains[key], moves[alike] = solved, solved.moves
        return chains[key]


def _queue(
    rbd,
    working: Collection[Hashable] = (),
    broken: Collection[Hashable] = (),
) -> _Queue:
    """What the crews' chain is made of without the nodes held ``working``
    or ``broken``: held working a node never fails, and held broken it is
    never repaired, so neither needs a crew."""
    rates = _crew_chain_rates(rbd)
    assert rbd.repair_crews is not None  # limited crews only
    forced = {*working, *broken}
    nodes = [node for node in rates if node not in forced]
    own: Dict[Any, Any] = {node: rates[node][0] for node in nodes}
    shared: List[tuple] = []
    if rbd.ccf_groups:
        own, shared = _crew_causes(rbd, nodes)
    return _Queue(
        nodes,
        [own[node] for node in nodes],
        _chain_repairs(rbd, nodes, rates),
        [rbd._priority.get(node, 0.0) for node in nodes],
        rbd.repair_crews,
        _call_when(rbd),
        shared,
        None if rbd._ties is None else Ties(nodes, rbd.dependencies, broken),
    )


def _crew_chain(
    rbd,
    working: Collection[Hashable] = (),
    broken: Collection[Hashable] = (),
    states: Optional[dict] = None,
    each: bool = False,
) -> "crew_chain.CrewChain":
    """The Markov chain of the components the repair crews work on, and
    its long-run distribution (see ``_crew_chain.py``), leaving out the
    nodes held ``working`` or ``broken`` (see ``_queue``). With the
    components' ``states`` at 0, it is to be followed over time from
    there. Where a life or a repair is not exponential, see
    ``_worn_chain``: ``each`` of its states' chances is then as close as
    those that the system turns on."""
    over_time = states is not None
    _require_covered(rbd, over_time)
    if _wears(rbd, over_time=over_time):
        nodes = [n for n in _crew_chain_nodes(rbd) if n not in working]
        return _worn().of(rbd, nodes, _can_wait(rbd), broken, each)
    queue = _queue(rbd, working, broken)
    if queue.states(rbd._cache) <= crew_chain.MOST_STATES:
        return queue.solved(rbd._cache)
    return _cut_chain(rbd, queue, states or {})


def _cut_chain(rbd, queue: _Queue, states: dict) -> "crew_chain.CrewChain":
    """The chain of a ``queue`` of too many states, following at most so
    many components down at once: the fewest with which no probability, in
    the long run or over time from the ``states`` at 0 (from new without
    any), can be off by more than ``_MAY_MISS`` of the ``_rarest`` event's.
    Raise, saying why, where that takes too many states as well."""
    from repyability.rbd import _curves

    def refuse(why: str) -> NoReturn:
        _no_crew_chain(rbd, f"here {_too_many(rbd, queue)}{why}")

    if not queue.plain():
        refuse("")
    kept = rbd._cache.kept("crew_moves")
    key = "most", tuple(queue.nodes), queue.alike()
    if is_nudging() and key in kept:
        # A slope is taken with what is left out the same throughout.
        return queue.solved(rbd._cache, kept[key])
    without = ", and its longest queues cannot be left out: "
    cuts = _cuts(rbd, queue)
    if cuts is None:
        refuse(
            f"{without}how little they matter is told by the diagram's "
            f"minimal cut sets, of which it has more than {_MOST_CUT_SETS:,}"
        )
    # Of each component, one cut set at least is to be seen down.
    fewest = {
        node: min(len(cut.places) for cut in cuts if node in cut.members)
        for node in queue.nodes
    }
    most = max(*fewest.values(), queue.crews + queue.call_when)
    # A frequency may be off by all the failure rates together times what a
    # probability may, and is itself the chance that a set is down times how
    # fast it comes back, the slowest repair's rate at least.
    rates = [rate for rate in queue.repairs if rate < math.inf]
    load = max(1.0, math.fsum(queue.failures) / min(rates))
    off = ""
    while queue.states(rbd._cache, most) <= crew_chain.MOST_STATES:
        chain = queue.solved(rbd._cache, most)
        chances, known = rbd._cache.kept("crew_chains"), queue.key(most)
        if ("rarest", known) not in chances:
            chances["rarest", known] = _rarest(chain, cuts)
        rarest = chances["rarest", known]
        start = _curves._crew_start(rbd, chain, states)
        at = start > 0.0
        begun = float((start[at] / chain.probabilities[at]).max())
        missed = chain.missed * max(begun, 1.0) * load
        if missed <= _MAY_MISS * rarest:
            kept[key] = most
            return chain
        off = (
            f"following at most {most} components down at once, the most it "
            f"can, may put a probability off by {min(missed, 1.0):.1e}, too "
            f"much beside a chance of {rarest:.1e} that a minimal cut set is "
            "down (the likeliest of its least critical component's)"
        )
        most += 1
    refuse(
        without
        + (
            off
            or f"up to {most} components have to be followed down at once "
            "(a minimal cut set, or the queue that calls the call-out "
            f"crew), which takes {queue.states(rbd._cache, most):,}"
        )
    )


class _Cut(NamedTuple):
    """A minimal cut set of the diagram beside its crews' chain: its
    components, the places in the chain of those that may be found down
    there, and the chance that the others, which take no crew, are down."""

    members: frozenset
    places: List[int]
    beside: float


def _cut_sets(rbd, nodes: Collection[Hashable]) -> Optional[List[frozenset]]:
    """The diagram's minimal cut sets, and of itself each of the ``nodes``
    that is in none; None where there are more than ``_MOST_CUT_SETS``, or the
    diagram is too meshed to list them."""
    if rbd._too_meshed() or rbd.count_minimal_cut_sets() > _MOST_CUT_SETS:
        return None
    sets = list(map(frozenset, rbd.get_min_cut_sets()))
    alone = {*nodes}.difference(*sets)
    return sets + [frozenset([node]) for node in alone]


def _cuts(rbd, queue: _Queue) -> Optional[List[_Cut]]:
    """The ``_cut_sets`` beside the ``queue``. One held is no matter: what is
    asked is how the system does with it down."""
    sets = _cut_sets(rbd, _crew_served(rbd))
    if sets is None:
        return None
    # (Repaired at once, a component is never found down.)
    place = {
        node: k
        for k, node in enumerate(queue.nodes)
        if queue.repairs[k] < math.inf
    }
    beside = {
        node: float(component.mean_unavailability())
        for node, component in rbd.components.items()
        if node not in _crew_served(rbd)
    }
    return [
        _Cut(
            members,
            [place[node] for node in members if node in place],
            math.prod(beside.get(node, 1.0) for node in members),
        )
        for members in sets
    ]


def left_out(rbd, over_time: bool = False) -> str:
    """What the crews' chain, which covers the diagram, leaves out, as a
    route's reason says it: nothing, or its longest queues."""
    if _whole(rbd, over_time):
        return ""
    chain = _crew_chain(rbd)
    most = int((~chain.up).sum(axis=1).max())
    return (
        f" With all its queues it has {_queue(rbd).states(rbd._cache):,} "
        f"states: it is followed with at most {most} components down at once "
        f"({len(chain.states):,} states, a failure past them mended at "
        "once), as many as it takes for no probability to be off by more "
        f"than {_MAY_MISS:g} of the chance that all of a minimal cut set is "
        "down, of the likeliest that each component is in."
    )


def _rarest(chain, cuts: List[_Cut]) -> float:
    """The long-run probability, by the ``chain``, of the least likely event
    that a value of the system turns on: for each component, all of the
    likeliest minimal cut set that it is in being down; or the call-out crew
    being there."""
    patterns, which = np.unique(
        np.packbits(~chain.up, axis=1), axis=0, return_inverse=True
    )
    down = np.unpackbits(patterns, axis=1, count=chain.up.shape[1])
    down = np.asfortranarray(down.astype(bool))
    weights = np.bincount(which.ravel(), chain.probabilities)
    likeliest: Dict[Hashable, float] = {}
    for cut in cuts:
        chance = cut.beside * (weights @ down[:, cut.places].all(axis=1))
        for node in cut.members:
            likeliest[node] = max(likeliest.get(node, 0.0), float(chance))
    found = [*likeliest.values(), float(chain.probabilities @ chain.engaged)]
    return min(chance for chance in found if chance > 0.0)


def _chain_probabilities(
    rbd, working_nodes, broken_nodes, each: bool = False
) -> Tuple[dict, np.ndarray]:
    """With limited repair crews, every node's availability in each
    state of their Markov chain (1 or 0 for the components the crews
    work on and those held working or broken, and a nested RBD's own
    long-run availability, as it has crews of its own), and the states'
    long-run probabilities (``each`` of them as close: see ``_crew_chain``):
    the long-run values are then averages over the states, as over the times
    of ``_long_run_grid``."""
    working_nodes = set(working_nodes or ())
    broken_nodes = set(broken_nodes or ())
    rbd._validate_node_overrides(working_nodes, broken_nodes)
    chain = _crew_chain(rbd, working_nodes, broken_nodes, each=each)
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


def _require_each_state(rbd) -> None:
    """Raise if the long-run chance of each state of the crews is not worked
    out: no job waits for one, or their chain is not followed whole."""
    _require_coupling_crews(rbd)
    _require_whole_chain(rbd, "the chance of each state of the crews")


def crew_states(
    rbd,
    working_nodes: Optional[Collection[Hashable]],
    broken_nodes: Optional[Collection[Hashable]],
) -> CrewStates:
    """See ``RepairableRBD.crew_states``."""
    working, broken = rbd._held_nodes(working_nodes, broken_nodes)
    _require_each_state(rbd)
    availability, probabilities = _chain_probabilities(
        rbd, working, broken, each=True
    )
    chain = _crew_chain(rbd, working, broken, each=True)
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
