"""Dynamic gates (PAND, SPARE, SEQ) over repaired events, and repair crews.

Where nothing is repaired, a dynamic gate occurs once, at a time worked out
from the times its inputs occur (``_ft_dynamic``). Where the events are
repaired it comes and goes, and what a repair does to it has to be said.
The rules (the guide gives them with the published ones they follow):

- **PAND** is in effect while all its inputs are down, the failures they
  are down with begun in their order, left to right (inclusive: inputs
  that go down at one instant are in order, even if one brings the other
  about). So the last failure of each input counts, and the gate stops at
  the first repair of any of them.
- **SPARE** runs on the first of its units, the primary and then the
  spares in the order given, that is neither down nor in use by another
  gate, and is in effect while there is none. So a repaired primary (or a
  repaired spare before the one in use) takes over at once, and the spare
  it relieves goes back to reserve with the age it has, ageing at the
  dormancy factor there. A unit that fails in reserve is under repair from
  then on. A spare that several gates want goes to the one listed first in
  the tree, once it is free: no gate takes one that another runs on.
- **SEQ** is in effect while all its inputs are down, and each input after
  the first ages only while the one before it is down: while that one works
  its clock stands still at the age it has. Each is repaired on its own.
- **FDEP** is written out before anything here: an event it forces is out
  while its trigger is in effect, and back with it unless it has failed on
  its own meanwhile (it goes on ageing, and being repaired, as it would).
- What happens at one instant is taken failures first, all of them at
  once, and then the repairs that end, one after another in the events'
  order: a unit that is dead on arrival fails before the next is back.
- A clock that stands still finds nothing: a cold spare that is dead on
  arrival, or a SEQ's input, is up as an event until it is called on, and
  fails then.
- With fewer ``repair_crews`` than repaired events, a failed event waits
  for a crew as a ``RepairableRBD``'s component does (``_events._Crews``):
  by priority, then first come first served, those that fail at one instant
  in the events' order.

``Rules`` holds these rules, once: what a failure or a repair makes of the
states the events and gates of a part of the tree are in, for many cases
at a time. With exponential lives and repairs the states are a Markov
chain's (``PartChain``), which stands for the part as an event of the
static tree above it. ``histories`` simulates the same states with any
lives and repair times. ``Repairs`` is a tree's use of the two.
"""

import functools
import itertools
import math
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    NoReturn,
    Optional,
    Tuple,
)

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from repyability.rbd import _curves, _streams
from repyability.rbd._common import _constant_rate, _repair_rate
from repyability.rbd._crew_chain import MAX_STATES
from repyability.rbd._crews import _markov
from repyability.rbd._sampling import stream_sampler
from repyability.rbd._time_order import _working_over_time
from repyability.rbd.markov_node import MarkovComponent
from repyability.rbd.results import AvailabilityResult

#: An event's ``job`` while a crew is at it.
_SERVED = -1
#: The histories simulated together: for speed alone, as each draws its
#: own streams.
_BATCH = 8192


class States(NamedTuple):
    """Where a part of a tree is in each of many cases, a row each."""

    #: Which of its events are down and gates in effect, by place.
    now: np.ndarray
    #: Which pairs of a PAND gate's neighbouring inputs are both down, the
    #: first of the two since no later than the second.
    ordered: np.ndarray
    #: The pairs whose second went down at this very instant.
    fresh: np.ndarray
    #: The unit each SPARE gate runs on, by its place among the gate's
    #: inputs (0 the primary); their number where it has none.
    using: np.ndarray
    #: With too few repair crews, where each event is with them: its place
    #: in the queue, from 1; ``_SERVED`` once a crew is at it; 0 with no
    #: repair to do.
    job: np.ndarray
    #: The events that are down for good, one in a sequence once its turn
    #: has come.
    held: np.ndarray

    def at(self, rows) -> "States":
        """These ``rows`` of the states."""
        return States(*(values[rows] for values in self))

    def later(self, passed=True) -> "States":
        """The states once time has ``passed`` (a flag for all, or each)."""
        same = ~np.broadcast_to(passed, len(self.now))
        return self._replace(fresh=self.fresh & same[:, None])


class _Gate(NamedTuple):
    """A gate of ``Rules``, its inputs as places."""

    place: int
    kind: str
    k: int
    inputs: List[int]
    #: A PAND gate's pairs of neighbours, among the ``ordered``.
    pairs: slice
    #: A SPARE gate's place in ``using``.
    spare: int


def _in_turn(mask: np.ndarray) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """The columns set in each row of ``mask``, one a row at a time, from
    the first: the rows that have one left, and its column."""
    left = mask.copy()
    rows = np.flatnonzero(left.any(axis=1))
    while rows.size:
        first = left[rows].argmax(axis=1)
        yield rows, first
        left[rows, first] = False
        rows = rows[left[rows].any(axis=1)]


class Rules:
    """The rules of the gates and events below the gate ``root``: what
    follows from the states they are in.

    An event, and a gate, is a place: the events first, in the tree's
    order, and then the gates, each after what it depends on (``dynamic``,
    a ``_ft_dynamic.Dynamic``, has the order). ``repaired`` are the events
    that are repaired, and so take a crew, by their priorities; ``crews``
    how many crews there are, or None for one each.
    """

    def __init__(
        self,
        dynamic,
        root: Hashable,
        repaired: Dict[Hashable, float],
        crews: Optional[int] = None,
    ):
        tree = dynamic.tree
        gates, below = tree._gates, set(tree._post_order(root))
        self.events = [e for e in tree._leaves if e in below]
        self.gates = [g for g in dynamic.order if g in below and g in gates]
        place = {x: i for i, x in enumerate([*self.events, *self.gates])}
        self.root = place[root]
        self.crews = crews
        self._repaired = np.array([e in repaired for e in self.events])
        self._priority = np.array([repaired.get(e, 0.0) for e in self.events])
        # The SPARE gates, in the tree's order: the units of each, and the
        # gates that share its spares, which are given theirs together.
        spares = [g for g in gates if g in below and gates[g].kind == "spare"]
        self._units = [[place[x] for x in gates[g].inputs] for g in spares]
        self._pools = [
            [spares.index(h) for h in dynamic.pool_of.get(g, (g,))]
            for g in spares
        ]
        # How fast a spare ages in reserve, and where it may serve: the
        # gates, and its place in each. A sequence's event, and the one
        # before it.
        self._reserve: Dict[int, Tuple[float, List[Tuple[int, int]]]] = {}
        self._follows: Dict[int, int] = {}
        self._gates: List[_Gate] = []
        pairs = 0
        for g in self.gates:
            gate = gates[g]
            inputs = [place[x] for x in gate.inputs]
            of_gate = slice(pairs, pairs + len(inputs) - 1)
            spare = -1
            if gate.kind == "pand":
                pairs = of_gate.stop
            elif gate.kind == "spare":
                spare = spares.index(g)
                for n, x in enumerate(inputs[1:], 1):
                    ages = dynamic.reserve(gate, gate.inputs[n])
                    _, serves = self._reserve.setdefault(x, (ages, []))
                    serves.append((spare, n))
            elif gate.kind == "seq":
                self._follows.update(zip(inputs[1:], inputs[:-1]))
            self._gates.append(
                _Gate(place[g], gate.kind, gate.k, inputs, of_gate, spare)
            )
        self._pairs = pairs

    def start(self, held: np.ndarray) -> States:
        """The states at 0, a row a case: every event working but those
        ``held`` (a column each), which are down for good."""
        size, count = held.shape
        working = States(
            now=np.zeros((size, count + len(self.gates)), dtype=bool),
            ordered=np.zeros((size, self._pairs), dtype=bool),
            fresh=np.zeros((size, self._pairs), dtype=bool),
            using=np.zeros((size, len(self._units)), dtype=np.int16),
            job=np.zeros((size, count), dtype=np.int16),
            held=held,
        )
        at_once = ~np.isin(np.arange(count), [*self._follows])
        return self._settled(working, held & at_once, working.job)

    def failed(self, states: States, failing: np.ndarray) -> States:
        """What follows once the events ``failing`` (a column each), all
        working, have failed at one instant."""
        job = states.job.copy()
        if self.crews is not None:
            for rows, i in _in_turn(failing & self._repaired):
                # With every crew at work, behind every waiting job of the
                # same priority or higher.
                jobs = job[rows]
                busy = (jobs == _SERVED).sum(axis=1) >= self.crews
                waiting = jobs > 0
                behind = waiting & (self._priority < self._priority[i, None])
                place = 1 + (waiting & ~behind).sum(axis=1)
                jobs[behind] += 1
                jobs[np.arange(len(rows)), i] = np.where(busy, place, _SERVED)
                job[rows] = jobs
        down = states.now[:, : len(self.events)] | failing
        return self._settled(states, down, job)

    def restored(self, states: States, ending: np.ndarray) -> States:
        """What follows once the repair of an event has ended (``ending``, a
        column each, one a case at the most) and its crew has taken the
        next job. Of repairs that end at one instant, each is a step of its
        own: a unit that is back may fail before the next one is."""
        rows = np.flatnonzero(ending.any(axis=1))
        some = states.at(rows)
        down = some.now[:, : len(self.events)] & ~ending[rows]
        job = some.job
        job[ending[rows]] = 0
        first = job == 1
        job[job > 0] -= 1
        job[first] = _SERVED
        states = States(*(values.copy() for values in states))
        for values, after in zip(states, self._settled(some, down, job)):
            values[rows] = after
        return states

    def _settled(
        self, before: States, down: np.ndarray, job: np.ndarray
    ) -> States:
        """What follows the states ``before`` once the events ``down`` are
        down, the gates taken in their order."""
        now = np.empty_like(before.now)
        now[:, : down.shape[1]] = down
        for i, previous in self._follows.items():
            now[:, i] |= before.held[:, i] & now[:, previous]
        ordered, fresh = before.ordered.copy(), before.fresh.copy()
        using = before.using.copy()
        given: set = set()
        for gate in self._gates:
            inputs = now[:, gate.inputs]
            if gate.kind == "pand":
                # A pair both down is in order if it was, or if the second
                # went down at this instant.
                was_up = ~before.now[:, gate.inputs[1:]]
                began = inputs[:, 1:] & (was_up | fresh[:, gate.pairs])
                in_order = inputs[:, :-1] & inputs[:, 1:]
                in_order &= ordered[:, gate.pairs] | began
                ordered[:, gate.pairs] = in_order
                fresh[:, gate.pairs] = began
                occurs = in_order.all(axis=1)
            elif gate.kind == "spare":
                if gate.spare not in given:
                    self._allocate(self._pools[gate.spare], using, now)
                    given.update(self._pools[gate.spare])
                occurs = using[:, gate.spare] == len(gate.inputs)
            elif gate.kind == "not":
                occurs = ~inputs[:, 0]
            else:
                occurs = inputs.sum(axis=1) >= gate.k
            now[:, gate.place] = occurs
        return States(now, ordered, fresh, using, job, before.held)

    def _allocate(self, pool: List[int], using: np.ndarray, now) -> None:
        """Give each SPARE gate of ``pool`` its unit, in ``using``: the
        first of its own that is neither down nor in use by another. The
        first of the gates that has one before its own to move to moves,
        and so on until none has."""
        for g in pool:
            for n, unit in enumerate(self._units[g]):
                lost = (using[:, g] == n) & now[:, unit]
                using[lost, g] = len(self._units[g])
        while True:
            moved = np.zeros(len(now), dtype=bool)
            for g in pool:
                for n, unit in enumerate(self._units[g]):
                    move = ~moved & (using[:, g] > n) & ~now[:, unit]
                    if n:
                        move &= ~self._in_use(unit, using)
                    using[move, g] = n
                    moved |= move
            if not moved.any():
                return

    def _in_use(self, spare: int, using: np.ndarray) -> np.ndarray:
        """Whether a gate runs on the event ``spare``."""
        _, serves = self._reserve[spare]
        return np.any([using[:, g] == n for g, n in serves], axis=0)

    def clocks(self, states: States) -> np.ndarray:
        """How fast each event's clock runs: its age while it works (its
        dormancy factor in reserve; 0 in a sequence, until the one before
        it is down), and its repair while it is down (0 while it waits for
        a crew, or if it is not repaired)."""
        down = states.now[:, : len(self.events)]
        ageing = np.ones(down.shape)
        for i, (dormancy, _) in self._reserve.items():
            in_use = self._in_use(i, states.using)
            ageing[:, i] = np.where(in_use, 1.0, dormancy)
        for i, before in self._follows.items():
            ageing[:, i] = down[:, before]
        repairing = (
            self._repaired if self.crews is None else states.job == _SERVED
        )
        return np.where(down, repairing, ageing)


class PartChain(MarkovComponent):
    """A part of a tree whose lives and repairs are exponential, as the
    Markov component it is: the chain of its ``rules``' states, failed
    while the gate at its root is in effect, from every event working.

    ``failures`` and ``repairs`` give each repaired event's rates, by place
    (``inf`` for a repair in no time), and ``chances`` the events that are
    fixed probabilities instead, each down for good from 0 with its chance
    and otherwise never. A repair in no time ends at the instant it
    begins, so no state has one under way; the root going into effect
    meanwhile is counted all the same, as a diagram counts an outage of no
    length. ``refuse`` raises, given why, where the chain has too many
    states to be solved for.

    The long-run probabilities are found as the repair crews' chain's are
    (``_crew_chain``): each state's relative to that of every event
    working, by elimination from the states with the most events down to
    those with the fewest, which keeps the small ones precise. The fixed
    probabilities leave a chain for each way their events may be, each
    solved apart, over the states it ends among, and weighed by its chance.
    """

    def __init__(
        self,
        rules: Rules,
        failures: Dict[int, float],
        repairs: Dict[int, float],
        chances: Dict[int, float],
        refuse: Callable[[str], NoReturn],
    ):
        self.rules = rules
        self.capacity = None
        self.repairable = True
        count = len(rules.events)
        self._at_once = np.isin(
            np.arange(count), [i for i, r in repairs.items() if math.isinf(r)]
        )
        ways, start = [], []
        for held in itertools.product((False, True), repeat=len(chances)):
            chance = math.prod(
                q if down else 1.0 - q
                for q, down in zip(chances.values(), held)
            )
            if chance > 0.0:
                ways.append(held)
                start.append(chance)
        held_down = np.zeros((len(ways), count), dtype=bool)
        held_down[:, list(chances)] = ways
        states = rules.start(held_down).later()

        # The states reached, a block at a time: each block's failures and
        # repairs lead to the next.
        numbers: Dict[bytes, int] = {}
        found: List[States] = []
        none = np.empty(0, dtype=np.intp)
        moves: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (none, none, np.empty(0))
        ]
        entering: List[np.ndarray] = []
        self._numbered(states, numbers)
        while len(states.now):
            found.append(states)
            first = len(numbers) - len(states.now)
            clocks = rules.clocks(states)
            entering.append(np.zeros(len(states.now)))
            fresh = [states.at(slice(0))]
            for i in failures:
                down = states.now[:, i]
                event = np.arange(count) == i
                for rows, rate, move in (
                    (~down, failures[i], rules.failed),
                    (down, repairs[i], rules.restored),
                ):
                    rows = np.flatnonzero(rows & (clocks[:, i] > 0.0))
                    before = states.at(rows)
                    after, entered = self._rested(
                        before, move(before, np.tile(event, (len(rows), 1)))
                    )
                    rates = clocks[rows, i] * rate
                    entering[-1][rows] += rates * entered
                    targets, new = self._numbered(after, numbers)
                    fresh.append(after.at(new))
                    moves.append((first + rows, targets, rates))
                if len(numbers) > MAX_STATES:
                    refuse(
                        f"here it has more than {MAX_STATES:,} states, the "
                        "most it is solved for"
                    )
            states = States(*map(np.concatenate, zip(*fresh)))
        #: Every state, a row each.
        self.found = States(*map(np.concatenate, zip(*found)))
        size = len(self.found.now)
        self.states = tuple(range(size))
        sources, targets, rates = map(np.concatenate, zip(*moves))
        flow = sparse.csr_matrix((rates, (sources, targets)), (size, size))
        self._chain = (
            flow - sparse.diags(np.asarray(flow.sum(axis=1)).ravel())
        ).tocsr()
        self._generator = self._chain
        self._start = np.zeros(size)
        self._start[: len(start)] = start
        self._entering = np.concatenate(entering)
        self._up = 1.0 - self.found.now[:, rules.root]

    @staticmethod
    def _numbered(
        states: States, numbers: Dict[bytes, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Each state's number in ``numbers``, which is given those it
        does not have; and the rows of those, each once."""
        table = np.column_stack(states).astype(np.int16)
        known = len(numbers)
        out = np.array(
            [numbers.setdefault(row.tobytes(), len(numbers)) for row in table],
            dtype=np.intp,
        )
        _, first = np.unique(out, return_index=True)
        return out, first[out[first] >= known]

    def _rested(
        self, before: States, after: States
    ) -> Tuple[States, np.ndarray]:
        """What ``after``, which followed ``before``, comes to once the
        repairs in no time that are then under way have ended, one after
        another; and whether the root went into effect on the way."""
        rules = self.rules
        entered = np.zeros(len(after.now), dtype=bool)
        while True:
            entered |= after.now[:, rules.root] & ~before.now[:, rules.root]
            down = after.now[:, : len(rules.events)]
            done = down & self._at_once & (rules.clocks(after) > 0.0)
            if not done.any():
                return after.later(), entered
            first = done & (np.cumsum(done, axis=1) == 1)
            before, after = after, rules.restored(after, first)

    @functools.cached_property
    def _steady(self) -> np.ndarray:  # type: ignore[override]
        """Each state's long-run probability (see the class's notes)."""
        down = self.found.now[:, : len(self.rules.events)]
        job = self.found.job
        # Those with the most events down first, and among them by the
        # crews' queue (its events in turn), an order that fills in little.
        turns = np.where(job > 0, job, len(down) + 1)
        queue = np.argsort(turns, axis=1, kind="stable")
        waiting = np.arange(job.shape[1]) < (job > 0).sum(axis=1)[:, None]
        keys = np.column_stack(
            [-down.sum(axis=1), np.where(waiting, queue, -1), job < 0, down]
        )
        order = np.lexsort(keys.T[::-1])
        balance = sparse.csc_matrix(self._chain.T)
        steady = np.zeros(len(down))
        held = self.found.held
        out = (down & held).sum(axis=1)
        for start in np.flatnonzero(self._start):
            # What is down for good in a sequence is so at last, however
            # late its turn comes.
            way = (held == held[start]).all(axis=1)
            way &= out == out[way].max()
            places = order[way[order]]
            relative = np.ones(1)
            if len(places) > 1:
                inside = balance[places][:, places]
                others = splu(
                    sparse.csc_matrix(inside[:-1, :-1]),
                    permc_spec="NATURAL",
                    diag_pivot_thresh=0.0,
                ).solve(-inside[:-1, -1].toarray().ravel())
                relative = np.append(np.maximum(others, 0.0), 1.0)
            steady[places] = self._start[start] * relative / relative.sum()
        return steady

    @property
    def _failures(self) -> np.ndarray:
        """In each state, the rate at which the gate at the root goes into
        effect."""
        return self._entering

    def gate_probabilities(self, times: np.ndarray) -> Dict[Hashable, Any]:
        """Each of the part's gates' probability of being in effect at each
        of the ``times``."""
        rules = self.rules
        chain = _curves._uniformized(
            f"The events under gate {rules.gates[-1]!r} have a",
            self._chain,
            self._start,
            self._steady,
            self.found.now[:, len(rules.events) :],
        )
        values = np.clip(chain.values(times), 0.0, 1.0)
        return dict(zip(rules.gates, values.T))


class Drawn(NamedTuple):
    """How a simulation draws an event, each a function of the histories
    (by row) it is drawn for."""

    #: Its lives.
    life: Callable[[np.ndarray], np.ndarray]
    #: Its repair times; None for an event that is not repaired.
    repair: Optional[Callable[[np.ndarray], np.ndarray]]
    #: When a failure at each of these times is found, and its repair can
    #: begin; None for at once.
    found: Optional[Callable[[np.ndarray], np.ndarray]] = None


def histories(
    rules: Rules,
    draws: Dict[int, Drawn],
    held: np.ndarray,
    horizon: float,
) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Simulated histories of a part of a tree over ``[0, horizon)``, the
    events ``held`` (a row a history) down for good: ``(rows, start, stop,
    now)``, the histories ``rows`` each in one state from ``start`` to
    ``stop`` (which may be one instant), with what is down and in effect
    there (``States.now``). A history's states come in order, from the one
    it is in at 0 once what fails there at once has.

    An event fails when its clock (see ``Rules.clocks``) has run its life,
    none at all if it is ``held``, and is repaired when it has run its
    repair time.
    """
    count = len(rules.events)

    def runs_out(left, since, clocks):
        """When each clock runs out, with ``left`` on it at ``since``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(clocks > 0.0, since + left / clocks, np.inf)

    rows, now = np.arange(len(held)), np.zeros(len(held))
    states = rules.start(np.zeros_like(held))
    clocks = rules.clocks(states)
    since, left = np.zeros(held.shape), np.where(held, 0.0, np.inf)
    for i, drawn in draws.items():
        left[:, i] = drawn.life(rows)
    due = runs_out(left, since, clocks)
    while rows.size:
        # What happens now: the failures, or if none, the first repair to
        # end; what else falls at this instant comes in the next steps.
        down = states.now[:, :count]
        moving = due == now[:, None]
        failing = moving & ~down
        ending = moving & down & ~failing.any(axis=1)[:, None]
        ending &= np.cumsum(ending, axis=1) == 1
        states = rules.restored(rules.failed(states, failing), ending)
        # The clocks that start anew, and those that change their rate.
        rate = rules.clocks(states)
        changed = failing | ending | (rate != clocks)
        run = np.where(changed, now[:, None] - since, 0.0)
        left = np.maximum(left - clocks * run, 0.0)
        since = np.where(changed, now[:, None], since)
        for i, drawn in draws.items():
            ended, failed = ending[:, i], failing[:, i]
            if ended.any():
                left[ended, i] = drawn.life(rows[ended])
            if failed.any() and drawn.repair is not None:
                left[failed, i] = drawn.repair(rows[failed])
                if drawn.found is not None:
                    since[failed, i] = drawn.found(now[failed])
        due = np.where(changed, runs_out(left, since, rate), due)
        then = due.min(axis=1)
        yield rows, now, np.minimum(then, horizon), states.now
        states = states.later(then > now)
        going = then < horizon
        rows, now, states = rows[going], then[going], states.at(going)
        left, since, clocks, due = (
            values[going] for values in (left, since, rate, due)
        )


class _Stream:
    """An event's lives, or its repair times, for the histories of a
    batch: each one's next, from its own stream of the run's random
    numbers (``_streams``)."""

    def __init__(self, plan: _streams.Plan, spec: _streams.Spec, batch: int):
        self._block = plan.block(spec, batch)
        self._used = np.zeros(spec.width, dtype=np.intp)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        used = self._used[rows]
        self._used[rows] += 1
        while used.max(initial=0) >= self._block.values.shape[1]:
            self._block.extend()
        return self._block.values[rows, used]


class Repairs:
    """How a tree is worked out whose repaired events do not stand alone,
    but under dynamic gates, or with too few repair crews to serve them
    all: its ``parts``, each a gate and all below it, are followed
    together, and the static tree above takes each as one event. A part is
    the smallest independent part of the tree that holds a dynamic gate;
    or, with too few crews, where any event may wait for any other, the
    whole tree."""

    def __init__(self, tree):
        from repyability._ft_dynamic import Dynamic

        self.tree = tree
        self.dynamic = tree._dynamic or Dynamic(tree)
        #: The events as a diagram's components, their specs read.
        self._events = events = tree._repaired
        #: The events that are down for good or never, with their chances
        #: of being down: the probabilities, and those that never fail
        #: (which are no components of a diagram).
        self._fixed = {
            e: events._fixed.get(e, 0.0)
            for e in tree._leaves
            if e not in events.components and e not in events._lives
        }
        #: The events a crew repairs (not a Markov component, restored by
        #: its own transitions), with their priorities.
        self.priorities = {
            e: events._priority.get(e, 0.0)
            for e in events.components
            if not _markov(events, e)
        }
        crews = tree.repair_crews
        #: How many crews there are, if fewer than the events they repair.
        self.crews = (
            crews
            if crews is not None and crews < len(self.priorities)
            else None
        )
        self.parts: List[Hashable] = (
            list(self.dynamic.plan(simulate=True))
            if self.crews is None
            else [tree.top]
        )

    @property
    def followed(self) -> str:
        """What ``solved`` does with the parts, for the routes' reasons."""
        return (
            f" The gates and events below {', '.join(map(repr, self.parts))} "
            "are followed together, by a Markov chain of their states"
            + ("" if self.crews is None else " and of the repair queue")
            + ", as one event."
        )

    # -- exactly -----------------------------------------------------------

    def _refuse(self, part: Hashable, why: str) -> NoReturn:
        """Raise that the Markov chain does not cover ``part``."""
        raise NotImplementedError(
            (
                f"The dynamic gates under {part!r} are over repaired "
                "events, and the exact values come from a Markov chain of "
                "the events' states"
                if self.crews is None
                else f"With {self.crews} repair crew(s) for "
                f"{len(self.priorities)} repaired events, an event can wait "
                "for a crew, and the exact values come from a Markov chain "
                "of the events' states and the repair queue"
            )
            + f": {why}. Simulate the tree with top_event_probability(t, "
            "method='simulate') or availability()."
        )

    def _chain(self, part: Hashable) -> PartChain:
        """The Markov chain of a part of the tree; raise if its events'
        lives and repairs are not exponential, or it is too large."""
        rules = self._rules(part)
        refuse = functools.partial(self._refuse, part)
        failures: Dict[int, float] = {}
        repairs: Dict[int, float] = {}
        chances: Dict[int, float] = {}
        for i, event in enumerate(rules.events):
            if event in self._fixed:
                chances[i] = self._fixed[event]
                continue
            if event in self._events._lives:
                refuse(
                    "it needs every event repaired, and the life of event "
                    f"{event!r} is not"
                )
            self._require_own_repairs(event)
            if event in self._events._inspection:
                refuse(
                    "it has no place for tests at given times, which event "
                    f"{event!r} has"
                )
            component = self._events.components[event]
            life = _constant_rate(component.reliability)
            if life is None:
                refuse(
                    "it needs exponential lives (a constant failure rate), "
                    f"and the life of event {event!r} is not one"
                )
            repair = _repair_rate(component.time_to_replace)
            if repair is None:
                refuse(
                    "it needs exponential repair times (or instant repair), "
                    f"and the repair times of event {event!r} are not"
                )
            failures[i], repairs[i] = life, repair
        return PartChain(rules, failures, repairs, chances, refuse)

    def _require_own_repairs(self, event: Hashable) -> None:
        """Raise if ``event`` is a Markov component."""
        if not _markov(self._events, event):
            return
        raise NotImplementedError(
            f"Event {event!r} is a Markov component, restored by its own "
            "transitions, which the tree does not follow "
            + (
                "under a dynamic gate: give it as a component spec "
                "('reliability' and 'repairability')."
                if self.crews is None
                else "beside events that wait for a repair crew"
                + (
                    " and a dynamic gate in one tree: give it as a component "
                    "spec ('reliability' and 'repairability')."
                    if self.tree.is_dynamic
                    else ": draw it as a diagram with to_repairable_rbd(), "
                    "which takes both."
                )
            )
        )

    @functools.cached_property
    def solved(self):
        """The static tree above the parts, each an event that follows its
        own Markov chain: the tree's exact values are its own."""
        return self._above({part: self._chain(part) for part in self.parts})

    def _above(self, parts: Dict[Hashable, Any]):
        """The static tree above the ``parts``, given each as an event."""
        from repyability.fault_tree import FaultTree

        top = self.tree.top
        if top in parts:
            return FaultTree({(top,): ("or", [top])}, parts)
        return self.dynamic._reduced(top, parts)

    def gate_probabilities(self, t: np.ndarray) -> Dict[Hashable, Any]:
        """Each gate's probability of being in effect at each of the times
        ``t``."""
        out = self.solved._gates_at(t)
        for part in self.parts:
            out.update(self.solved.events[part].gate_probabilities(t))
        return out

    # -- simulated ---------------------------------------------------------

    def _histories(
        self, rules: Rules, size: int, horizon: float, entropy: int
    ) -> Iterator[Tuple[int, np.ndarray, Iterator[tuple]]]:
        """``size`` simulated histories of a part of the tree (its
        ``rules``) over ``[0, horizon)``, a batch at a time: the number of
        its first history, what the events that are down for good leave
        down and in effect at 0, and the batch as ``histories`` gives it."""
        plan = _streams.Plan(entropy, False, {})
        draws = self._draws(rules)
        fixed = {
            i: self._fixed[event]
            for i, event in enumerate(rules.events)
            if event in self._fixed
        }
        for batch, first in enumerate(range(0, size, _BATCH)):
            rows = np.arange(min(_BATCH, size - first))
            streams = {
                i: Drawn(
                    _Stream(plan, life, batch),
                    None if repair is None else _Stream(plan, repair, batch),
                    found,
                )
                for i, (life, repair, found) in draws.items()
            }
            held = np.zeros((len(rows), len(rules.events)), dtype=bool)
            for i, chance in fixed.items():
                held[:, i] = streams.pop(i).life(rows) < chance
            now = rules.start(held).now
            yield first, now, histories(rules, streams, held, horizon)

    def require_simulated(self) -> None:
        """Raise if ``availability`` does not take the tree's events."""
        self._draws(self._rules(self.tree.top))

    def _rules(self, part: Hashable) -> Rules:
        """The rules of the gates and events of a part of the tree."""
        return Rules(self.dynamic, part, self.priorities, self.crews)

    def _draws(self, rules: Rules) -> Dict[int, tuple]:
        """How each of a part's events is drawn (see ``_drawn``)."""
        return {
            i: self._drawn(rules, i, event)
            for i, event in enumerate(rules.events)
        }

    def _drawn(self, rules: Rules, i: int, event: Hashable) -> tuple:
        """The streams of an event's lives and of its repair times (None if
        it is not repaired), and when its failures are found (None for at
        once); for a fixed probability, of one uniform a history. Raise if
        the simulation does not take the event."""

        def stream(kind: int, model) -> _streams.Spec:
            sampler = stream_sampler(model)
            if sampler is None:
                raise NotImplementedError(
                    f"The model of event {event!r} cannot be drawn from its "
                    "quantile function, which the simulation of the tree "
                    "takes: give it a surpyval distribution."
                )
            return _streams.Spec((event,), kind, sampler, 4, _BATCH)

        events = self._events
        if event in self._fixed:
            uniform = _streams.Spec(
                (event,), _streams.FAILURE, lambda u: u, 1, _BATCH
            )
            return uniform, None, None
        if event in events._lives:
            life = self.tree._leaves[event]
            return stream(_streams.FAILURE, life), None, None
        self._require_own_repairs(event)
        component = events.components[event]
        return (
            stream(_streams.FAILURE, component.reliability),
            stream(_streams.REPAIR, component.time_to_replace),
            self._tests(rules, i, event),
        )

    def _tests(
        self, rules: Rules, i: int, event: Hashable
    ) -> Optional[Callable[[np.ndarray], np.ndarray]]:
        """When a failure of a tested ``event`` is found, or None for one
        that is seen at once. Raise for tests the simulation does not
        take."""
        tests = self._events._inspection.get(event)
        if tests is None:
            return None
        why = None
        if tests.duration is not None:
            why = "take time"
            instead = "leave their 'duration' out"
        elif tests.partial:
            why = "can miss a failure"
            instead = "leave their 'coverage' out"
        elif self.crews is not None:
            why = "find failures that then wait for a repair crew"
            instead = (
                "leave repair_crews out, or, for static gates alone, ask the "
                "tree's diagram, to_repairable_rbd().availability(), which "
                "takes both"
            )
        elif any(i in units for units in rules._units):
            why = (
                "are of a unit of a SPARE gate, which would not switch from "
                "a unit whose failure is not found yet"
            )
            instead = (
                "leave its 'inspection' out, its failures then seen as they "
                "happen"
            )
        if why is not None:
            raise NotImplementedError(
                f"The tests of event {event!r} {why}, which the simulation "
                f"of the tree does not take: {instead}."
            )
        return lambda now: np.array([tests.finds(t) for t in now.tolist()])

    def simulated(
        self, t: np.ndarray, size: int, entropy: int
    ) -> Dict[Hashable, Any]:
        """Each gate's probability of being in effect at each of the times
        ``t``, the parts simulated in ``size`` histories: a gate of a part
        from its share of them, and a gate above exactly, given those."""
        out: Dict[Hashable, Any] = {}
        order = np.sort(t)
        # What happens at the last time has happened then.
        horizon = float(np.nextafter(order.max(initial=0.0), np.inf))
        for part in self.parts:
            rules = self._rules(part)
            gates = slice(len(rules.events), None)
            # The histories each gate comes into effect in, less those it
            # goes out of effect in, before each time.
            net = np.zeros((len(t) + 1, len(rules.gates)))
            for *_, batch in self._histories(rules, size, horizon, entropy):
                for _, start, stop, now in batch:
                    begin = np.searchsorted(order, start)
                    end = np.searchsorted(order, stop)
                    seen = begin < end
                    np.add.at(net, begin[seen], now[seen, gates])
                    np.subtract.at(net, end[seen], now[seen, gates])
            share = np.cumsum(net, axis=0)[np.searchsorted(order, t)] / size
            out.update(zip(rules.gates, share.T))
        above = self._above({part: 0.5 for part in self.parts})
        p, q = above._event_probabilities(t)
        for part in self.parts:
            p[part], q[part] = 1.0 - out[part], out[part]
        for gate in above._gates:
            _, out[gate] = above._structure(gate).probabilities(
                p, q, shape=len(t), works=False, fails=True
            )
        return out

    def availability(
        self, t_simulation: float, size: int, entropy: int
    ) -> AvailabilityResult:
        """``size`` simulated histories of the whole tree over ``[0,
        t_simulation]``, summed up as a diagram's are."""
        rules = self._rules(self.tree.top)
        count = len(rules.events)
        downtime = np.zeros(size)
        down = np.zeros(count)
        changed_at: List[np.ndarray] = [np.empty(0)]
        deltas: List[np.ndarray] = [np.empty(0, dtype=np.int64)]
        started = 0
        for first, at_start, batch in self._histories(
            rules, size, t_simulation, entropy
        ):
            was = at_start[:, rules.root].copy()
            started += int((~was).sum())
            for rows, start, stop, now in batch:
                failed, length = now[:, rules.root], stop - start
                downtime[first + rows] += failed * length
                down += length @ now[:, :count]
                moved = np.flatnonzero(failed != was[rows])
                changed_at.append(start[moved])
                deltas.append(np.where(failed[moved], -1, 1))
                was[rows] = failed
        change = np.concatenate(deltas)
        timeline, working = _working_over_time(
            np.concatenate(changed_at), change, t_simulation, started
        )
        total = size * t_simulation
        return AvailabilityResult(
            timeline=timeline,
            availability=working / size,
            system_uptime=float(total - downtime.sum()),
            time_simulated_to=t_simulation,
            criticalities=None,
            node_uptime=dict(zip(rules.events, (total - down).tolist())),
            node_downtime=dict(zip(rules.events, down.tolist())),
            system_downtime=float(downtime.sum()),
            system_failures=int((change < 0).sum()),
            system_restorations=int((change > 0).sum()),
            n_simulations=size,
            uptimes=t_simulation - downtime,
            system_planned_downtime=0.0,
            system_unplanned_downtime=float(downtime.sum()),
        )
