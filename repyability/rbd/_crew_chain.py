"""The Markov chain of components that wait for repair crews (#90).

With fewer ``repair_crews`` than components, a ``RepairableRBD``'s
components no longer fail and recover independently: a component that fails
while every crew is busy waits for one (see ``_Crews``). With exponential
lives and repairs the system is then a continuous-time Markov chain. Its
state is which components are under repair and which are waiting, in the
order the crews will take them: by priority, then first come first served.
The rest are up. Each state says which components are up, so the long-run
values are the system's, state by state, averaged over the chain's
long-run distribution.

(In the long run a life may be of any shape where the repairs are all of one
rate and no job goes first: only its mean counts. See
``_crews._by_their_means``.)

A repair that is ``"instant"`` takes no time once a crew starts it. A
component that fails while a crew is free is never down, and one that waits
comes back up the moment a crew reaches it. That crew then takes the next
job.

With a call-out crew (``call_when``, a ``RepairableRBD``'s ``call_out``),
a job that makes that many wait brings one more crew, which takes the
first waiting job at once; while it is engaged there is a crew more, and
it leaves at the first end of a job that leaves a crew with none to take
(the job it has then, if any, is finished by the crew that came free:
the crews are alike). So it is engaged exactly in the states with a job
more under repair than there are crews, and the chain needs no more of a
state. ``calls`` is the rate at which it is called in each state and
``engaged`` those states, for its fee and its rate while engaged.

With common-cause groups (``shared``, #251), a shared cause strikes at its
rate and fails the components it names that are up, at once, as the
simulation's does (``_event_loop._strike``): they join the queue one after
another in the diagram's order, each as a failure of its own would, which
is the order the simulation's event queue takes failures at one instant
in (``_events._EventQueue``), however many the cause strikes. A
component of a group fails on its own at its own cause's rate, which is
what ``failure_rates`` then holds.

Where some components' lives depend on others (``ties``, a diagram's
``dependencies``), each fails at its rate times the speed its life runs at
in the state (0 for one that stands still for want of what it needs), and
a failure takes with it, in the same transition, those that fail with it:
``dependencies.Ties`` says which.

With a delay before a crew starts (``crew_delay``, or a call-out crew's
own), a repair is followed in stages: the delay's, then the repair's, each
an exponential time (a ``Job``: its ``Phases``, and the stage it starts in,
which depends on whether a crew was called to it, went on to it from the
job before, or is the call-out crew coming for it). A state then says
which stage each repair is in (``phases``).

A share of a component's repairs may take no time (``Job.at_once``): a
transition that has a crew take one is then two, each with its share of the
rate, one to the state with the repair under way and one to where it is over,
the crew gone on to the next job.

A component may stand for several alike copies (``copies``, for the
redundancy allocation's designs): a state then says how many of them are
under repair and waiting (the component as many times among those under
repair and in the queue), not which, as the copies are alike in rates and
priority. Each copy up fails at the component's rate and each under
repair is repaired at its rate, so the chain is that of the copies told
apart, with the states that differ only by which copy is where taken
together.

The chain is enumerated from the state with every component up. Which
states it comes to, and how, does not depend on the rates, only on which
components wait for which (``Moves``): each transition is a share of one of
the rates it is driven by (``CrewChain.driving``), so a chain with a rate
moved takes the same ones. Its long run comes from sweeps over the states, by
how many components are down (``_sweeps``), which keep every probability's
own digits, however small it is: some twenty of them, a second in all with
the states enumerated, for a first-come-first-served chain of eight
components and one crew, 109,601 states.

**At most so many down at once** (``most``). A longer queue has many orders
and next to no chance, so a chain may leave them out: a component that fails
with ``most`` down already is mended at once. How far that can put any
probability off is known (``CrewChain.missed``). Let the whole chain and the
cut one run side by side from every component up, as one until the cut one
mends a component that the whole one does not. From then on neither has more
down than a third process has, which starts with ``most + 1`` down, and with
``k`` down has the next failure at the sum of the ``n - k`` largest failure
rates and the next repair at that of the ``min(k, crews)`` smallest repair
rates: whenever either chain has as many down as it has, that chain fails no
faster and repairs no slower (as no crew is idle while a job waits, whichever
it takes; a call-out crew only adds to them, and repairs in no time only take
several off at once). So once it has nothing down, neither have they, and the
two are one again. They therefore differ for no more of the time than

    missed = R (h_1 + ... + h_(most + 1)),
    h_k = (1 + up_k h_(k + 1)) / down_k,

``R`` the long-run rate at which the cut chain mends at once with ``most``
down, and ``h_k`` the mean time the third process takes from ``k`` down to
``k - 1``, as it fails at ``up_k`` and repairs at ``down_k``. No set of states
has a long-run probability in one chain further than that from its own in the
other, and a rate that is at most ``a`` in every state no mean further than
``a`` times it. The same holds at any time of a chain that starts in its long
run, and of one that starts otherwise with ``missed`` times the largest ratio
of a state's probability at the start to its long-run one: the probabilities
over time then never pass that many times the long-run ones, nor does the
rate of mending at once.
"""

import math
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Hashable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from repyability.rbd._phase_type import Phases, exponential
from repyability.rbd._sweeps import Sweeps

if TYPE_CHECKING:
    from repyability.rbd.dependencies import Ties

#: The most states of a chain that is solved for many times over (a design
#: of a search each) or followed to the system's first failure.
MAX_STATES = 15_000
#: The most states that the long run is worked out over: two seconds or so,
#: most of them to enumerate the states.
MOST_STATES = 200_000

#: The ways that a crew begins a repair, in a ``Job``'s order: called to it,
#: going on to it from the job before, and as the call-out crew.
_CALLED, _ONWARD, _CALL_OUT = range(3)

#: A state: the components under repair (sorted), and those waiting, in the
#: order the crews will take them.
State = Tuple[Tuple[int, ...], Tuple[int, ...]]


class Job(NamedTuple):
    """A component's repair as a crew does it: its ``phases``, any delay's
    before the repair's own, and the phase it starts in when an idle crew
    is ``called`` to it, when a crew goes ``onward`` to it from the job
    before, and when the ``call_out`` crew comes for it (None: it is done
    at once). One under way at the chain's start is in phase ``begun``.
    ``at_once`` is the share of the repairs that are done at once, begun in
    each of the three ways; the phases are those of the others."""

    phases: Phases
    called: Optional[int]
    onward: Optional[int]
    call_out: Optional[int]
    begun: int = 0
    at_once: Tuple[float, float, float] = (0.0, 0.0, 0.0)


def as_job(repair) -> Job:
    """A repair as a job: a ``Job`` as given, and one with no delay (its
    rate, or its phases)."""
    if isinstance(repair, Job):
        return repair
    phases = _phased(repair)
    start = None if math.isinf(phases.rates[0]) else phases.fresh
    return Job(phases, start, start, start)


def delayed(
    repair,
    called: Optional[Phases],
    onward: Optional[Phases],
    call_out: Optional[Phases],
) -> Job:
    """A repair (its rate, ``inf`` for an instant one, or its phases) after
    a crew's delay: the phases of the delay of a crew called to it, of one
    going on to it, and of the call-out crew, each of which ends in its
    last phase alone (None for no delay). Each different delay is a run of
    phases, the repair's own following it; those of a repair under way at
    the chain's start come before them all."""
    given = _phased(repair)
    work = list(zip(given.rates, given.ends))
    phases, work = work[: given.fresh], work[given.fresh :]
    if math.isinf(given.rates[0]):
        work = []
    starts: Dict[Optional[Phases], Optional[int]] = {}
    for delay in (called, onward, call_out):
        if delay is not None and delay not in starts:
            starts[delay] = len(phases)
            phases += [(rate, 0.0) for rate in delay.rates] + work
            phases[-1] = (phases[-1][0], 1.0)
    if not starts:
        return as_job(repair)
    # With no delay it starts at its own first phase, in the last run.
    starts[None] = len(phases) - len(work) if work else None
    rates, ends = zip(*phases)
    return Job(
        Phases(rates, ends, fresh=given.fresh),
        starts[called],
        starts[onward],
        starts[call_out],
        0 if given.fresh else starts[called] or 0,
    )


class Moved(NamedTuple):
    """What each of a chain's transitions (rows) counts for, in one thing
    counted or in several (columns), where how often they are made is
    followed by itself (``CrewChain.worn``); and what its states count for
    besides, if anything."""

    weights: np.ndarray
    states: Optional[np.ndarray] = None


class Moves(NamedTuple):
    """The states that a chain comes to, and its transitions one by one
    (arrays, but for the ``states``, their ``phases`` and the ``causes``),
    which are the same whatever its rates.

    Each transition is from one state (``sources``) to another
    (``targets``), at a rate that is a share (``shares``) of one of those the
    chain is driven by, whose place among them (see ``driving``) is in
    ``drives``. ``components`` says whose it is, ``calls`` how many times it
    calls the call-out crew and ``strikes`` which of the ``causes`` it is, if
    a failure (see ``CrewChain``). In each state, ``working`` is how many of
    each component's copies (columns) are up, and ``engaged`` whether the
    call-out crew is there."""

    states: List[State]
    sources: np.ndarray
    targets: np.ndarray
    shares: np.ndarray
    drives: np.ndarray
    components: np.ndarray
    calls: np.ndarray
    phases: List[Tuple[int, ...]]
    strikes: np.ndarray
    causes: List[Tuple[int, ...]]
    working: np.ndarray
    engaged: np.ndarray

    def rates(self, driving: np.ndarray) -> np.ndarray:
        """The transitions' rates, of a chain driven by these."""
        return self.shares * driving[self.drives]

    def down(self) -> np.ndarray:
        """How many components (or copies) are down in each state of a chain
        that starts with every one up."""
        up = self.working.sum(axis=1)
        return up[0] - up

    def by_down(self) -> np.ndarray:
        """The states by how many are down, the order they are swept in."""
        return np.argsort(self.down(), kind="stable")


def shape(repair) -> Job:
    """What of a repair decides the states that a chain comes to: how its
    phases follow each other, and whether it takes no time. Two chains alike
    in this, and in all but their rates, have the same ``Moves``."""
    job = as_job(repair)
    rates = tuple(
        rate if math.isinf(rate) else 1.0 for rate in job.phases.rates
    )
    return job._replace(phases=job.phases._replace(rates=rates))


def driving(
    failure_rates: Sequence[Any],
    repair_rates: Sequence[Any],
    shared: Sequence[Tuple[Tuple[int, ...], float, int]] = (),
) -> np.ndarray:
    """The rates that drive a chain, one after another: each component's
    failure rate (that of each phase of its life), then each one's repair
    rate (of each phase of its job), then each shared cause's."""
    times = [_phased(rate) for rate in failure_rates]
    times += [as_job(rate).phases for rate in repair_rates]
    return np.array(
        [rate for time in times for rate in time.rates]
        + [rate for _, rate, _ in shared]
    )


class CrewChain(NamedTuple):
    """The states of a crew chain and their long-run probabilities.

    ``up[s, i]`` says whether ``nodes[i]`` is up in state ``s``, and
    ``probabilities[s]`` is the long-run fraction of time in state ``s``.
    ``states`` are the states themselves (the first with every component
    up), and ``generator`` the rates between them (a sparse matrix, ``[s,
    t]`` the rate from ``s`` to ``t``), for the chain over time (see
    ``_chain_transient``). ``transitions`` are its transitions one by one,
    ``(sources, targets, rates, components)``: each a component's failure
    or the end of its repair (with the jobs the crew then takes that are
    done at once), labelled with that component's position, or a shared
    cause's strike, labelled with ``len(nodes)`` plus its group's place
    (``groups`` of them). A failure mended at once is among them, whether
    or not it changes the state, as where the chain is cut (see the module
    docstring). ``strikes`` says which transitions are
    failures, by the place in ``causes`` of what strikes (-1 for the
    others), and ``causes`` the positions of the components each fails: a
    component's own first, then the shared ones, then those of a
    component that takes others with it (``ties``). ``calls`` is
    the rate at which a call-out crew is called in each state, and
    ``engaged`` whether it is engaged there (see the module docstring):
    zeros without one.
    """

    nodes: Tuple[Hashable, ...]
    up: np.ndarray
    probabilities: Any
    states: Tuple[State, ...] = ()
    generator: Any = None
    transitions: Any = None
    calls: Any = None
    engaged: Any = None
    groups: int = 0
    #: How many of each component's copies are up in each state (1 or 0
    #: without copies): ``up`` says whether any is.
    working: Any = None
    strikes: Any = None
    causes: Tuple[Tuple[int, ...], ...] = ()
    #: Each state's phases, one for each component (see ``Job``): 0 for
    #: each that is up or waiting, or with one phase.
    phases: Tuple[Tuple[int, ...], ...] = ()
    #: How many times each transition calls the call-out crew.
    called: Any = None
    #: What the transitions are whatever the rates, and the rates that drive
    #: them (see ``driving``).
    moves: Any = None
    driving: Any = None
    #: How far any probability can be from the whole chain's: 0 but for a
    #: chain that is cut (see the module docstring).
    missed: float = 0.0
    #: Where a life or a repair is not exponential, the components as they
    #: are followed (``_worn_chain.WornChain``): the rates of the transitions
    #: are then those of the long run, and there is no ``generator``.
    worn: Any = None

    def availability(self, node) -> float:
        """The long-run probability that ``node`` is up."""
        column = self.up[:, self.nodes.index(node)]
        return float(self.probabilities @ column)

    def per_state(self, weights: np.ndarray) -> np.ndarray:
        """The rate in each state (rows) of what its transitions count for:
        so much each (``weights``, a row for each transition)."""
        from scipy import sparse

        sources, _, rates, _ = self.transitions
        each = np.arange(len(rates))
        shape = len(self.states), len(rates)
        return sparse.csr_matrix((rates, (sources, each)), shape) @ weights

    def counted(
        self, weights: np.ndarray, states: Optional[np.ndarray] = None
    ) -> Any:
        """What its transitions count for, and its ``states`` besides, as
        the chain is followed over time with it: the rate in each state, or
        as they are where the states do not give the transitions' rates."""
        if self.worn is not None:
            return Moved(weights, states)
        rates = self.per_state(weights)
        return rates if states is None else rates + states

    def _by(self, on: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """A one for each transition ``on``, in its own of the ``columns``:
        one for each component, and then for each common-cause group."""
        out = np.zeros((len(on), len(self.nodes) + self.groups))
        out[on, columns[on]] = 1.0
        return out

    def struck(self) -> np.ndarray:
        """Which components (columns) fail in each transition, by its own
        cause or with others (struck by a shared cause, or taken with another
        by the ``ties``)."""
        out = np.zeros((len(self.strikes), len(self.nodes)))
        for cause, struck in enumerate(self.causes):
            out[np.ix_(self.strikes == cause, list(struck))] = 1.0
        return np.where(self.up[self.transitions[0]], out, 0.0)

    def fails_alone(self) -> np.ndarray:
        """Whether each transition is a failure of its component's (columns)
        own cause."""
        by = self._by(self.strikes >= 0, self.transitions[3])
        return by[:, : len(self.nodes)]

    def failing(self) -> np.ndarray:
        """The rate at which each component (columns) fails on its own in
        each state: its own cause's while it is up, at the speed its life
        runs at there (``ties``)."""
        return self.per_state(self.fails_alone())

    def failures(self) -> np.ndarray:
        """The rate at which each component (columns) fails in each state
        (``struck``)."""
        return self.per_state(self.struck())

    def slopes(self, reward: np.ndarray) -> np.ndarray:
        """How the long-run mean of a ``reward`` (a value in each state)
        moves with each of the rates that drive the chain (``driving``): all
        of them from one solution, what each state is worth to it (see
        ``_sweeps.Sweeps.worth``)."""
        sweeps = Sweeps(self.generator, self.moves.by_down())
        worth = sweeps.worth(reward, self.probabilities)
        sources, targets, _, _ = self.transitions
        return np.bincount(
            self.moves.drives,
            self.probabilities[sources]
            * self.moves.shares
            * (worth[targets] - worth[sources]),
            len(self.driving),
        )

    def changes(self, vector: np.ndarray) -> np.ndarray:
        """How much each transition changes a value that the states have, in
        the column of the component that makes it, and then of the
        common-cause group whose shared cause does: of ``Q_i v``, ``Q_i`` the
        part of the generator made of a component's transitions, ``Q = sum_i
        Q_i``, so that ``p(t) Q_i v`` is the part of ``d/dt p(t) v`` that its
        failures and repairs make."""
        sources, targets, _, components = self.transitions
        vector = np.asarray(vector, dtype=float)
        every = np.ones(len(sources), dtype=bool)
        change = vector[targets] - vector[sources]
        return self._by(every, components) * change[:, None]


def state_count(
    priorities: Sequence[float],
    instant: Sequence[bool],
    crews: int,
    call_when: int = 0,
    copies: Optional[Sequence[int]] = None,
    jobs: Optional[Sequence[Job]] = None,
    limit: int = MAX_STATES + 1,
    most: int = 0,
) -> int:
    """The number of states of the chain, counted without building it.

    In a state either nothing waits, and at most ``crews`` of the components
    whose repairs take time are under repair; or every crew is busy with
    such a repair, and some of the other components wait, in any order
    within each priority. A call-out crew (``call_when``) is there in those
    with one more under repair, and in the others fewer wait than call it.
    With copies of components (``copies``) or delays (``jobs``) the states
    are counted as they are reached, up to ``limit``: more than that many
    are not told apart.

    Parameters
    ----------
    priorities : Sequence[float]
        Each component's priority.
    instant : Sequence[bool]
        Whether each component's repair is instant.
    crews : int
        The number of crews.
    call_when : int, optional
        How many waiting jobs call the call-out crew (0: there is none).
    copies : Sequence[int], optional
        How many alike copies each component stands for (one each, by
        default).
    jobs : Sequence[Job], optional
        Each component's repair with the crews' delays, where they have
        any.
    limit : int, optional
        How far to count states that have to be reached.
    most : int, optional
        At most how many components are down at once (0: any number).

    Returns
    -------
    int
        The number of states.
    """
    if copies is not None or jobs is not None:
        return len(
            _enumerate(
                [1.0] * len(instant),
                (
                    [math.inf if now else 1.0 for now in instant]
                    if jobs is None
                    else jobs
                ),
                priorities,
                crews,
                call_when,
                limit,
                (),
                copies,
                most=most,
            ).states
        )
    most = most or len(instant)
    timed = sum(1 for now in instant if not now)
    classes: Dict[float, List[int]] = {}
    for priority, now in zip(priorities, instant):
        sizes = classes.setdefault(priority, [0, 0])
        sizes[0] += not now
        sizes[1] += 1

    def busy(crews: int, fewest: int, longest: int) -> int:
        """How many ways ``crews`` crews can be busy while from ``fewest`` to
        ``longest`` components wait, in any order within each priority."""
        # ways[b, w]: how the priorities so far can keep b crews busy and
        # have w components wait.
        ways = {(0, 0): 1}
        longest = min(longest, most - crews)
        for timed_here, size in classes.values():
            grown: Dict[Tuple[int, int], int] = {}
            for (here, waiting), total in ways.items():
                for k in range(min(timed_here, crews - here) + 1):
                    chosen = total * math.comb(timed_here, k)
                    for w in range(min(size - k, longest - waiting) + 1):
                        key = here + k, waiting + w
                        grown[key] = grown.get(key, 0) + (
                            chosen * math.perm(size - k, w)
                        )
            ways = grown
        return sum(
            total
            for (here, waiting), total in ways.items()
            if here == crews and waiting >= fewest
        )

    idle = range(min(crews, timed, most) + 1)
    count = sum(math.comb(timed, k) for k in idle)
    if not call_when:
        return count + busy(crews, 1, most)
    return count + busy(crews, 1, call_when - 1) + busy(crews + 1, 0, most)


def _phased(rate) -> Phases:
    """A rate as the one phase of its exponential time; phases as given."""
    return rate if isinstance(rate, Phases) else exponential(rate)


def _enumerate(
    failure_rates: Sequence[Any],
    repair_rates: Sequence[Any],
    priorities: Sequence[float],
    crews: int,
    call_when: int = 0,
    limit: int = 0,
    shared: Sequence[Tuple[Tuple[int, ...], float, int]] = (),
    copies: Optional[Sequence[int]] = None,
    starts: Sequence[State] = (((), ()),),
    ties: Optional["Ties"] = None,
    most: int = 0,
) -> Moves:
    """The states reached from ``starts``, which come first (by default
    the one with every component up), and the transitions between them.

    What a transition is of (``Moves.components``) is the component whose
    failure or repair it is or, for a strike of one of the ``shared``
    causes, each ``(components struck, rate, group)``, the number of
    components plus its group. ``call_when`` waiting jobs call the call-out
    crew (see the module docstring). The ``causes`` of a failure, each the
    components it fails, are a component's own first, then the shared ones,
    then those of a component that takes others with it; a transition that
    is no failure strikes -1. With a ``limit``, it stops once it has reached
    that many states. With ``copies``, each component stands for that many
    alike ones, and with ``ties`` their lives depend on each other's states
    (see the module docstring). With ``most``, a failure past that many down
    is mended at once. A rate is that of an exponential time, or a time's
    ``Phases``, or for a repair with the crews' delays its ``Job``: only how
    its phases follow each other is read, and whether it is ``inf``."""
    lives = [_phased(rate) for rate in failure_rates]
    jobs = [as_job(rate) for rate in repair_rates]
    repairs = [job.phases for job in jobs]
    count = len(lives)
    # A state here is (under repair, waiting, each component's phase).
    states = [
        (
            serving,
            queue,
            tuple(jobs[i].begun if i in serving else 0 for i in range(count)),
        )
        for serving, queue in starts
    ]
    index = {state: place for place, state in enumerate(states)}
    # Where each one's rates start among those that drive the chain.
    starts_at = [0]
    for time in lives + repairs:
        starts_at.append(starts_at[-1] + len(time.rates))
    sources: List[int] = []
    targets: List[int] = []
    shares: List[float] = []
    drives: List[int] = []
    components: List[int] = []
    calls: List[int] = []
    strikes: List[int] = []
    causes: List[Tuple[int, ...]] = [(i,) for i in range(count)]
    causes += [tuple(struck) for struck, _, _ in shared]
    together: Dict[Tuple[int, ...], int] = {}

    def reach(
        source: int,
        state: tuple,
        share: float,
        drive: int,
        component: int,
        call: int = 0,
        strike: int = -1,
    ) -> None:
        target = index.get(state)
        if target is None:
            target = index[state] = len(states)
            states.append(state)
        sources.append(source)
        targets.append(target)
        shares.append(share)
        drives.append(drive)
        components.append(component)
        calls.append(call)
        strikes.append(strike)

    def at(phases: tuple, i: int, phase: int) -> tuple:
        return phases[:i] + (phase,) + phases[i + 1 :]

    def begun(
        serving: tuple, queue: tuple, phases: tuple, i: int, way: int
    ) -> Tuple[List[Tuple[tuple, float]], float]:
        """The state with a crew at the repair of ``i``, begun in one of the
        three ways of a ``Job``, with its chance (none where every such
        repair is done at once); and the chance that it is done at once."""
        job = jobs[i]
        start = (job.called, job.onward, job.call_out)[way]
        over = job.at_once[way]
        if start is None:
            return [], 1.0
        under_way = tuple(sorted(serving + (i,)))
        return [((under_way, queue, at(phases, i, start)), 1.0 - over)], over

    def taken(
        serving: tuple, waiting: tuple, phases: tuple, call_out: bool = False
    ) -> List[Tuple[tuple, float]]:
        """The states, each with its chance, once a crew has taken the next
        waiting job (one going on from the job before, or the ``call_out``
        crew): one done at once leaves it to go on to the one after."""
        out: List[Tuple[tuple, float]] = []
        chance = 1.0
        while waiting and chance:
            head, waiting = waiting[0], waiting[1:]
            found, over = begun(
                serving,
                waiting,
                phases,
                head,
                _CALL_OUT if call_out else _ONWARD,
            )
            out += [(state, chance * share) for state, share in found]
            chance *= over
            phases = at(phases, head, lives[head].fresh)
            call_out = False
        return out + [((serving, waiting, phases), chance)] * bool(chance)

    def failed(state: tuple, i: int) -> List[Tuple[tuple, int, float]]:
        """The states once component ``i``, up in ``state``, has failed,
        each with whether that called the call-out crew and its chance."""
        serving, queue, phases = state
        if most and len(serving) + len(queue) >= most:
            return [(state, 0, 1.0)]  # mended at once
        if len(serving) < crews:
            found, over = begun(serving, queue, phases, i, _CALLED)
            if over:
                # Repaired at once: a new life starts.
                new = at(phases, i, lives[i].fresh)
                found.append(((serving, queue, new), over))
            return [(after, 0, chance) for after, chance in found]
        # Behind every waiting job of the same priority or higher.
        place = len(queue)
        while place and priorities[queue[place - 1]] < priorities[i]:
            place -= 1
        waiting = queue[:place] + (i,) + queue[place:]
        phases = at(phases, i, 0)
        if call_when and len(serving) == crews and len(waiting) >= call_when:
            # The call-out crew comes, and takes the first of them.
            came = taken(serving, waiting, phases, call_out=True)
            return [(after, 1, chance) for after, chance in came]
        return [((serving, waiting, phases), 0, 1.0)]

    def strike(
        source: int,
        down: List[bool],
        hit: List[int],
        share: float,
        drive: int,
        component: int,
        cause: int,
    ) -> None:
        """Reach the states once the components ``hit``, up in the state
        ``source``, have failed, at a ``share`` of a rate, and those that
        they take with them (``ties``), one after another; ``cause`` is the
        place in the causes of what struck them, if it takes none with
        them."""
        fail = hit if ties is None else ties.struck(hit, down)
        found = [(states[source], 0, 1.0)]
        for i in fail:
            found = [
                (after, calls + call, chance * of)
                for before, calls, chance in found
                for after, call, of in failed(before, i)
            ]
        if len(fail) > len(hit):
            new = len(causes) + len(together)
            cause = together.setdefault(tuple(fail), new)
        for after, call, chance in found:
            reach(source, after, share * chance, drive, component, call, cause)

    alike = [1] * count if copies is None else list(copies)
    source = 0
    while source < len(states) and not (limit and len(states) >= limit):
        state = states[source]
        serving, queue, phases = state
        # How many of each component's copies are up.
        up = list(alike)
        for i in serving + queue:
            up[i] -= 1
        down = [not each for each in up]
        if ties is not None:
            speeds = ties.speeds(ties.out(down))
        for i, life in enumerate(lives):
            if not up[i]:
                continue
            phase = phases[i]
            ends, drive = life.ends[phase], starts_at[i] + phase
            speed = 1.0 if ties is None else speeds[i]
            if not speed:
                continue
            if ends:
                strike(source, down, [i], up[i] * speed * ends, drive, i, i)
            if ends < 1.0 and not life.last(phase):
                reach(
                    source,
                    (serving, queue, at(phases, i, phase + 1)),
                    speed * (1.0 - ends),
                    drive,
                    i,
                )
        for c, (struck, _, group) in enumerate(shared):
            # Those up fail one after another, in the diagram's order.
            hit = [i for i in struck if up[i]]
            if hit:
                strike(
                    source,
                    down,
                    hit,
                    1.0,
                    starts_at[-1] + c,
                    count + group,
                    count + c,
                )
        for i in sorted(set(serving)):
            # One of its copies under repair is done.
            place = serving.index(i)
            rest = serving[:place] + serving[place + 1 :]
            phase = phases[i]
            ends, drive = repairs[i].ends[phase], starts_at[count + i] + phase
            # The crew takes the next job; with none, the call-out crew
            # (engaged with a job more than the crews under repair) goes.
            if ends:
                leaves = serving.count(i) * ends
                new = at(phases, i, lives[i].fresh)
                for after, chance in taken(rest, queue, new):
                    reach(source, after, leaves * chance, drive, i)
            if ends < 1.0 and not repairs[i].last(phase):
                reach(
                    source,
                    (serving, queue, at(phases, i, phase + 1)),
                    1.0 - ends,
                    drive,
                    i,
                )
        source += 1
    working = np.tile(np.array(alike, dtype=np.intp), (len(states), 1))
    away = [serving + queue for serving, queue, _ in states]
    which = np.repeat(np.arange(len(states)), [len(each) for each in away])
    np.subtract.at(
        working, (which, np.fromiter(chain(*away), np.intp, len(which))), 1
    )
    return Moves(
        [state[:2] for state in states],
        np.array(sources, dtype=np.intp),
        np.array(targets, dtype=np.intp),
        np.array(shares, dtype=float),
        np.array(drives, dtype=np.intp),
        np.array(components, dtype=np.intp),
        np.array(calls, dtype=float),
        [state[2] for state in states],
        np.array(strikes, dtype=np.intp),
        causes + list(together),
        working,
        np.array([len(serving) > crews for serving, _, _ in states]),
    )


def _time_apart(
    failure_rates: Sequence[float],
    repair_rates: Sequence[float],
    crews: int,
    most: int,
) -> float:
    """The most that the mean time can be from when a chain that is cut
    mends at once with ``most`` down to when it and the whole one have
    nothing down: ``h_1 + ... + h_(most + 1)`` (see the module
    docstring)."""
    fastest = sorted(failure_rates, reverse=True)
    slowest = sorted(rate for rate in repair_rates if rate < math.inf)
    mean = total = 0.0
    for k in range(len(fastest), 0, -1):
        # The mean time from k down to k - 1.
        up = math.fsum(fastest[: len(fastest) - k])
        mean = (1.0 + up * mean) / math.fsum(slowest[: min(k, crews)])
        if k <= most + 1:
            total += mean
    return total


def solve(
    nodes: Sequence[Hashable],
    failure_rates: Sequence[Any],
    repair_rates: Sequence[Any],
    priorities: Sequence[float],
    crews: int,
    call_when: int = 0,
    shared: Sequence[Tuple[Tuple[int, ...], float, int]] = (),
    copies: Optional[Sequence[int]] = None,
    starts: Optional[Sequence[State]] = None,
    limit: int = 0,
    ties: Optional["Ties"] = None,
    most: int = 0,
    moves: Optional[Moves] = None,
) -> CrewChain:
    """The chain of ``nodes`` with these failure and repair rates (``inf``
    for an instant repair) and priorities (higher first), sharing ``crews``
    crews, and its long-run distribution (see the module docstring).

    Parameters
    ----------
    nodes : Sequence[Hashable]
        The components.
    failure_rates, repair_rates : Sequence[float]
        Each component's failure rate, and repair rate (or its ``Job``,
        with the crews' delays).
    priorities : Sequence[float]
        Each component's priority for a crew.
    crews : int
        The number of crews.
    call_when : int, optional
        How many waiting jobs call a call-out crew (0, the default: there
        is none).
    shared : sequence, optional
        The common-cause groups' shared causes, each ``(positions of the
        components it strikes, in the order they fail in; its rate; its group's
        place)``; ``failure_rates`` are then the components' own causes'.
    copies : Sequence[int], optional
        How many alike copies each component stands for (one each, by
        default): ``working`` then counts those up, and ``up`` says
        whether any is. Not with ``shared`` causes.
    starts : Sequence[State], optional
        The states the chain may start in, for a chain over time alone:
        its long-run distribution is then not worked out
        (``probabilities`` is None), and its first ``states`` are
        ``starts``, in order, with every component in the phase its time
        at the start begins in. A rate may then be a time's ``Phases``
        (see ``_phase_type``).
    limit : int, optional
        Stop once this many states are reached (0: no limit): the chain is
        then not whole, and its long-run distribution is not worked out
        (``probabilities`` is None).
    ties : Ties, optional
        How the lives of the ``nodes`` depend on each other's states (see
        ``dependencies.Ties``). Not with ``copies``.
    most : int, optional
        At most how many components the chain follows down at once (0: any
        number): ``missed`` is then how far off that can put any of its
        probabilities (see the module docstring). Not with ``shared``
        causes, ``copies``, ``ties`` or the crews' delays.
    moves : Moves, optional
        Those of the same chain with other rates, where they are known:
        its states are then not enumerated again.

    Returns
    -------
    CrewChain
        The states, which components are up in each, and their long-run
        probabilities.
    """
    from scipy import sparse

    if moves is None:
        moves = _enumerate(
            failure_rates,
            repair_rates,
            priorities,
            crews,
            call_when,
            limit,
            shared,
            copies,
            [((), ())] if starts is None else starts,
            ties,
            most,
        )
    size = len(moves.states)
    drives = driving(failure_rates, repair_rates, shared)
    rate = moves.rates(drives)
    source, target = moves.sources, moves.targets
    # (A failure mended at once may leave the state as it is.)
    moved = source != target
    generator = sparse.csr_matrix(
        (rate[moved], (source[moved], target[moved])), shape=(size, size)
    )
    generator = (
        generator - sparse.diags(np.asarray(generator.sum(axis=1)).ravel())
    ).tocsr()
    probabilities, missed = None, 0.0
    if starts is None and not (limit and size >= limit):
        probabilities = Sweeps(generator, moves.by_down()).long_run()
        if most:
            mended = ~moved & (moves.down()[source] == most)
            missed = float(
                probabilities[source[mended]] @ rate[mended]
            ) * _time_apart(failure_rates, repair_rates, crews, most)
    return CrewChain(
        tuple(nodes),
        moves.working > 0,
        probabilities,
        tuple(moves.states),
        generator,
        (source, target, rate, moves.components),
        np.bincount(source, weights=rate * moves.calls, minlength=size),
        moves.engaged,
        1 + max((group for _, _, group in shared), default=-1),
        moves.working,
        moves.strikes,
        tuple(moves.causes),
        tuple(moves.phases),
        moves.calls,
        moves,
        drives,
        missed,
    )
