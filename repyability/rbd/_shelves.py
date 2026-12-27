"""A shelf of spares in the simulation: a stock ``S``, reordered one for
one, each order arriving a lead time ``L`` after it was placed.

A shelf belongs to a component (or to a part that several share, or to a
node and its copies). Each *demand* on it takes a spare: by default each
replacement, as ``spares_demand`` counts them (a failure repaired as new,
or a standby, load-sharing or identical group's unit failure), while a
failure repaired imperfectly (the spec's ``"repair"``) is a repair, which
takes none, unless the shelf's ``repairs`` is True. A demand places an
order at once (one for one, ``(S - 1, S)``). With a spare on the shelf the
repair starts at once; with none, it waits for the first order still to
arrive that no earlier demand waits for. Orders arrive first in, first
out, as every one takes ``L``: the ``k``-th demand's spare is ready at
``max(t_k, t_{k - S} + L)`` (``t_k + L`` with no stock), so the repair,
and the unit's downtime, start late by the difference. A repair that
waits is a *stock-out*. Nothing else changes: the draws are those of the
run without a shelf, so a stock no run uses up gives that run bit for bit.

With an *emergency time* ``E``, a demand that would wait longer than that
places an emergency order in place of its ordinary one, whose spare is in
``E`` later and is its own: the orders still to arrive are left to the
demands after it. A planned replacement's demand is taken as any other.

A repair that waits for its spare keeps the unit down until the spare is
in, and then (with repair crews) queues for a crew: the crew is not held
while the spare is on its way, so the job falls due when the spare
arrives (see ``_events._Asks``). A
preventive task that replaces the unit, and finds the shelf empty, is
put off until the spare is in: the unit runs on as it is, and should it
fail first, the failure takes the spare ordered for the task (and the
task, its spare used, is not done). A test that finds a hidden failure
is a demand: the repair starts once the test is over and the spare is
in. With repair crews, the crew that tests it goes on with the repair if
the spare is in by then, and otherwise leaves: the repair asks for a crew
once the spare is in (``testing``). A unit that an inspection finds due for
replacement on condition takes its spare then, and is replaced once it is
in, with no inspection between (``looked``).

A stop of a maintenance group, or a shutdown, renews a unit early only with
a spare that is on the shelf by then: one with none is left as it is, and
nothing is ordered for it, as it is not due. The members take what there is in
the group's order.

A sub-system's (a nested RBD's) component draws on a shelf keyed
``(node, component)``, run in the sub-system's own loop, by the same
rules. Its parent asks it for its next change, and it runs ahead to it. A
shelf that it shares with components outside it (the parent's, or another
sub-system's) would then see its demands out of time order. Such a
sub-system goes *in step*: its loop gives the parent the time of the next
event inside it, whatever that is, and goes on only as the parent comes to
it (``_events._Step``). At one instant it is taken where a restoration of
the sub-system would be. A sub-system with shelves of its own alone runs
ahead as ever, and what either draws is the same. A fleet's systems draw
on one shelf as one diagram of their copies (``fleet``).

The compiled loop takes the shelves of the system's own units, whose
failures are seen and whose tasks are by age or on a block, each repair
with a crew of its own (``_kernel._take`` is ``_Stock.take``); anything else
here is the Python loop's alone (``_compiled._unsupported_shelves`` says
what). A component's spec gives its own (``"spares"``: a shelf for the
node alone, named ``Own(node)``, and ``Own((node, component))`` for a
sub-system's component), which the diagram holds (``own``), so every
simulation takes it and every exact method refuses the node
(``_requirements._require_no_shelf``, where they check its models). The
simulated routes that try shelves of their own,
``spares_stock(method="simulate")`` and ``least_spend_for_downtime``'s
``spares`` lever, run a copy of the diagram (``shelved``) whose shelves
are theirs over the spec's: a node they give a shelf draws on theirs,
the others on their own. Refused, with the reason and what to do: nested
RBDs themselves, and with repair crews a node a shutdown pauses.
"""

import copy
import math
from collections import deque
from dataclasses import dataclass
from functools import partial
from typing import (
    Any,
    Dict,
    FrozenSet,
    Hashable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
)

import numpy as np

from repyability.utils import checks


class Shelf(NamedTuple):
    """A shelf's settings: its ``stock``, its ``lead_time``, whether a
    failure repaired imperfectly takes a spare too (``repairs``), and the
    time an emergency order takes (``emergency_time``: infinite, none is
    placed)."""

    stock: int
    lead_time: float
    repairs: bool = False
    emergency_time: float = math.inf


class Shelves(NamedTuple):
    """The shelves of a run: each shelf's settings by its name
    (``shelves``), and the shelf each node draws on (``of``)."""

    shelves: Dict[Hashable, Shelf]
    of: Dict[Hashable, Hashable]


@dataclass(frozen=True)
class Own:
    """The name of the shelf a component's spec gives it (its
    ``"spares"``): a dataclass, so equal to no node or part name that a
    route's own shelves are named by."""

    node: Any


#: The keys of a component spec's ``"spares"``.
SPEC_KEYS = ("stock", "lead_time", "repairs")


def from_spec(node, spares) -> Shelf:
    """A component spec's ``"spares"`` (``SPEC_KEYS``), checked."""
    if (
        not isinstance(spares, dict)
        or set(spares) - set(SPEC_KEYS)
        or not {"stock", "lead_time"} <= set(spares)
    ):
        raise ValueError(
            f"Component {node!r}: spares must be a dict of 'stock' (the "
            "spares on its shelf at the start, a whole number), "
            "'lead_time' (the time a spare ordered takes to arrive) and "
            "optionally 'repairs' (whether a failure repaired imperfectly "
            f"takes a spare too, by default False); got {spares!r}."
        )
    return shelf(
        spares["stock"],
        spares["lead_time"],
        spares.get("repairs", False),
        f"the shelf of component {node!r}",
    )


def shelf(
    stock,
    lead_time,
    repairs=False,
    what: str = "the shelf",
    emergency_time: float = math.inf,
) -> Shelf:
    """A shelf's settings, checked (``emergency_time`` by
    ``emergencies``)."""
    if not (checks.is_number(stock) and int(stock) == stock and stock >= 0):
        raise ValueError(
            f"The stock of {what} must be a whole number, at least 0; got "
            f"{stock!r}."
        )
    lead = checks.number_or_nan(lead_time)
    if not (math.isfinite(lead) and lead >= 0.0):
        raise ValueError(
            f"The lead time of {what} must be a number, at least 0; got "
            f"{lead_time!r}."
        )
    if not isinstance(repairs, (bool, np.bool_)):
        raise ValueError(
            f"repairs (whether a failure repaired imperfectly takes a spare "
            f"from {what}) must be True or False; got {repairs!r}."
        )
    return Shelf(int(stock), float(lead), bool(repairs), emergency_time)


def emergencies(emergency_time, emergency_cost, lead_time) -> float:
    """The time an emergency order takes, checked with its cost
    (infinite with none given: no emergency order is placed)."""
    if emergency_time is None:
        if emergency_cost is not None:
            raise ValueError(
                "emergency_cost is what each emergency order costs: give "
                "the emergency_time one takes to arrive too."
            )
        return math.inf
    urgent = checks.number_or_nan(emergency_time)
    if not 0.0 <= urgent < lead_time:
        raise ValueError(
            "emergency_time must be a number, at least 0 and less than the "
            f"lead time ({lead_time:g}) it cuts short, got "
            f"{emergency_time!r}."
        )
    if emergency_cost is not None:
        cost = checks.number_or_nan(emergency_cost)
        if not (math.isfinite(cost) and cost >= 0.0):
            raise ValueError(
                "emergency_cost must be a number, at least 0 (what each "
                f"emergency order costs), got {emergency_cost!r}."
            )
    return urgent


#: Why a Markov component draws on no shelf.
_MARKOV = (
    "it is a MarkovComponent, restored by its own transitions, whose rates "
    "take in any wait: write the wait for a spare as a state, or give it no "
    "shelf"
)


def _home(rbd, key) -> Optional[Tuple[Any, Hashable]]:
    """The diagram that a component is drawn in, and its name there: the
    diagram's own, or a sub-system's as ``(node, component)``, whose
    ``component`` may be such a pair itself; None if ``key`` names none."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    while key not in rbd.components:
        if not (isinstance(key, tuple) and len(key) == 2):
            return None
        inner = rbd.components.get(key[0])
        if not isinstance(inner, RepairableRBD):
            return None
        rbd, key = inner, key[1]
    return rbd, key


def components(rbd) -> List[Hashable]:
    """Every component of a diagram, and then its sub-systems', each as
    ``(node, component)``."""
    from repyability.rbd import _spares

    nested = _spares._nested(rbd)
    return [node for node in rbd.components if node not in nested] + [
        (node, c) for node in nested for c in components(rbd.components[node])
    ]


def is_inner(rbd, key) -> bool:
    """Whether ``key`` names a sub-system's component, ``(node,
    component)``."""
    return key not in rbd.components and _home(rbd, key) is not None


def why_not(rbd, node) -> Optional[str]:
    """Why component ``node`` (or a sub-system's, ``(node, component)``)
    cannot draw on a shelf in the simulation, or None."""
    return _why_not(*(_home(rbd, node) or (rbd, node)))


def why_none(rbd, nodes) -> Optional[str]:
    """Why some components cannot share a shelf in the simulation: the
    reason of the first of them that cannot draw on one (``why_not``), or
    None."""
    return next(filter(None, (why_not(rbd, node) for node in nodes)), None)


def _why_not(rbd, node) -> Optional[str]:
    from repyability.rbd import _crews, _shutdowns
    from repyability.rbd.repairable_rbd import RepairableRBD

    if isinstance(rbd.components[node], RepairableRBD):
        return (
            "it is a nested RBD, whose components' spares are its own: "
            "give its components' shelves as (node, component)"
        )
    if _crews._markov(rbd, node):
        return _MARKOV
    if _crews._crews_limited(rbd) and any(
        paused for _, paused in _shutdowns.holding(rbd, node)
    ):
        return (
            "a shutdown pauses it, and with repair crews a job waiting "
            "for its spare through a pause is not simulated yet: give "
            "the diagram no repair_crews (each repair then has a crew of "
            "its own), give the shutdown 'idle_ageing': True (the unit "
            "ages while it is held), or give it no shelf"
        )
    return None


def require(rbd, node, what: str) -> None:
    """Raise if component ``node`` cannot draw on a shelf (see
    ``why_not``); ``what`` names where the shelf was asked for."""
    from repyability.rbd import _requirements

    if not is_inner(rbd, node):
        _requirements._require_component(rbd, node, what)
    reason = why_not(rbd, node)
    if reason is not None:
        raise NotImplementedError(
            f"{what}: component {node!r} cannot draw on a shelf of spares "
            f"in the simulation, as {reason}."
        )


def own(rbd) -> Optional[Shelves]:
    """The shelves the components' specs give (their ``"spares"``), each
    named ``Own(node)``, a sub-system's components' as ``(node,
    component)``, or None: worked out once, when the diagram is built
    (``check_own``)."""
    return rbd.__dict__.get("_own_shelves")


def check_own(rbd, given: Dict[Hashable, Shelf]) -> Optional[Shelves]:
    """The shelves of a diagram being built, from its components' specs
    (``given``, by node) and its sub-systems' own, each checked as
    ``require`` checks a route's (so a shelf no simulation takes is
    refused when the diagram is built), or None."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    shelves: Dict[Hashable, Shelf] = {}
    of: Dict[Hashable, Hashable] = {}
    for node, settings in given.items():
        require(rbd, node, f"The 'spares' of component {node!r}")
        shelves[Own(node)] = settings
        of[node] = Own(node)
    for node, component in rbd.components.items():
        inner = (
            own(component) if isinstance(component, RepairableRBD) else None
        )
        if inner is None:
            continue
        for key, name in inner.of.items():
            # (Checked as the sub-system was built.)
            shelves[Own((node, key))] = inner.shelves[name]
            of[(node, key)] = Own((node, key))
    return Shelves(shelves, of) if shelves else None


def merged(rbd, shelves: Shelves) -> Optional[Shelves]:
    """``shelves`` over the diagram's own (see ``own``): a node they
    name draws on theirs, the others on their own; or None if there are
    none."""
    base = own(rbd)
    of = {**({} if base is None else base.of), **shelves.of}
    held = {**({} if base is None else base.shelves), **shelves.shelves}
    used = set(of.values())
    out = Shelves({k: v for k, v in held.items() if k in used}, of)
    return out if out.shelves else None


def shelved(rbd, shelves: Shelves):
    """A copy of ``rbd`` whose simulations draw on ``shelves``, over its
    components' own (see ``merged``). Its other methods are not for use:
    only the simulated routes that build it run it."""
    out = copy.copy(rbd)
    out.__dict__.pop("_run_state", None)
    out._shelves = merged(rbd, shelves)
    return out


#: The diagram's settings a fleet's diagram of copies cannot carry: each
#: would couple its systems, or name their nodes.
_FLEET_REFUSES = (
    "repair_crews",
    "maintenance_groups",
    "ccf_groups",
    "shutdowns",
    "call_out",
)


def fleet_of(rbd, fleet: int):
    """One diagram of ``fleet`` copies of ``rbd``'s components, ``(j,
    node)`` for the ``j``-th system's, each between one input and one
    output (their structure does not change their events, as nothing
    couples a component to the others), so that a shelf can be drawn on
    across the fleet. Refused where something does couple them."""
    from repyability.rbd.repairable_rbd import RepairableRBD

    args = rbd._init_args
    given = [name for name in _FLEET_REFUSES if args.get(name)]
    nested = [
        node
        for node, c in rbd.components.items()
        if isinstance(c, RepairableRBD)
    ]
    if rbd._ties is not None:
        given.append("dependencies")
    if given or nested:
        what = f"its {given[0]}" if given else f"the sub-system {nested[0]!r}"
        raise NotImplementedError(
            f"A fleet's shelf is simulated as one diagram of the systems' "
            f"components, which {what} would couple or nest: "
            "spares_stock(method='simulate') takes a fleet of diagrams "
            "with no repair crews, maintenance or common-cause groups, "
            "shutdowns, call-out crew or sub-systems. Give the fleet as "
            "one diagram yourself, with parts= pooling its shelves."
        )
    source, sink = ("fleet", "input"), ("fleet", "output")
    components, edges = {}, []
    for j in range(fleet):
        for node in rbd.components:
            given = args["components"][node]
            components[(j, node)] = (
                dict(given) if isinstance(given, dict) else copy.copy(given)
            )
            edges += [(source, (j, node)), ((j, node), sink)]
    return RepairableRBD(
        edges, components, input_node=source, output_node=sink
    )


def of(rbd) -> Optional[Shelves]:
    """The shelves a diagram's simulations draw on: a route's over the
    components' own (``shelved``), or their own (``own``), or None."""
    held = rbd.__dict__
    if "_shelves" in held:
        return held["_shelves"]
    return held.get("_own_shelves")


def held(rbd, node) -> bool:
    """Whether component ``node`` draws on a shelf in the simulations,
    which no exact method takes."""
    shelves = of(rbd)
    return shelves is not None and node in shelves.of


class _Stock:
    """A shelf during one simulation: the arrival times of the last
    ``stock`` ordinary orders (fewer, early on, while spares are left on
    the shelf), and each demand's time, its wait and when the order it
    placed arrives, with how many of those were emergencies."""

    __slots__ = (
        "stock",
        "lead",
        "emergency",
        "_orders",
        "times",
        "waits",
        "arrivals",
        "emergencies",
    )

    def __init__(self, settings: Shelf):
        self.stock = settings.stock
        self.lead = settings.lead_time
        self.emergency = settings.emergency_time
        self._orders: deque = deque()
        self.times: List[float] = []
        self.waits: List[float] = []
        self.arrivals: List[float] = []
        self.emergencies = 0

    def _ready(self, t: float) -> float:
        """When the spare of a demand at ``t`` is in, by the ordinary
        orders."""
        if self.stock == 0:
            return t + self.lead
        if len(self._orders) < self.stock:
            return t
        return max(t, self._orders[0])

    def on_hand(self, t: float) -> bool:
        """Whether a demand at ``t`` finds a spare on the shelf."""
        return self._ready(t) <= t

    def take(self, t: float) -> float:
        """A demand at ``t``: when its spare is ready (``t``, with one on
        the shelf)."""
        orders = self._orders
        ready = self._ready(t)
        arrival = t + self.lead
        if ready > t + self.emergency:
            # Its own spare, sooner: the ordinary orders are not its.
            ready = arrival = t + self.emergency
            self.emergencies += 1
        elif self.stock:
            if len(orders) == self.stock:
                orders.popleft()
            orders.append(arrival)
        self.times.append(t)
        self.waits.append(ready - t)
        self.arrivals.append(arrival)
        return ready


class Running(NamedTuple):
    """The shelves of one simulation: each by its name, and the one each
    node draws on, with whether its repairs take a spare; and as it runs,
    when the spare already taken for a node's next replacement is in
    (``ready``: a task put off for it, or a test's repair), when each
    shelved unit with a preventive task is due to fail (``ends``), the units
    whose inspection has found them due and whose replacement was put off
    (``looked``), and those in a test by a repair crew whose spare will not
    be in by the end of it, with when it is and how long the repair takes
    (``testing``).

    ``outside`` are the shelves that components outside the diagram (a
    sub-system) draw on too; ``in_step``, whether it draws on one of them
    itself, and so goes in step with its parent."""

    stocks: Dict[Hashable, _Stock]
    of: Dict[Hashable, Tuple[_Stock, bool]]
    ready: Dict[Hashable, float]
    ends: Dict[Hashable, float]
    looked: Set[Hashable]
    testing: Dict[Hashable, Tuple[float, float]]
    outside: FrozenSet[_Stock] = frozenset()
    in_step: bool = False


def start(shelves: Optional[Shelves]) -> Optional[Running]:
    """The shelves at the start of a simulation, full."""
    if shelves is None:
        return None
    stocks = {name: _Stock(s) for name, s in shelves.shelves.items()}
    return Running(
        stocks,
        {
            node: (stocks[name], shelves.shelves[name].repairs)
            for node, name in shelves.of.items()
        },
        {},
        {},
        set(),
        {},
    )


def inner(running: Optional[Running], node) -> Optional[Running]:
    """The shelves sub-system ``node``'s own loop draws on in a
    simulation: its components' (keyed ``(node, component)`` above), or
    None."""
    if running is None:
        return None
    of = {
        key[1]: held
        for key, held in running.of.items()
        if isinstance(key, tuple) and len(key) == 2 and key[0] == node
    }
    if not of:
        return None
    others = {
        stock
        for key, (stock, _) in running.of.items()
        if not (isinstance(key, tuple) and len(key) == 2 and key[0] == node)
    }
    outside = running.outside | others
    in_step = any(stock in outside for stock, _ in of.values())
    return Running(running.stocks, of, {}, {}, set(), {}, outside, in_step)


class Record(NamedTuple):
    """One shelf over one simulation: its demands, those that waited
    (stock-outs), the time they waited in all, the time it was out of
    stock (no spare on the shelf), and its emergency orders."""

    demands: int
    stockouts: int
    waited: float
    out_of_stock: float
    emergencies: int


def _out_of_stock(stock: _Stock, end: float) -> float:
    """The time in ``[0, end)`` with no spare on the shelf: with ``S`` or
    more orders outstanding, each from its demand to its arrival."""
    if stock.stock == 0:
        return end
    if len(stock.times) < stock.stock:
        return 0.0
    placed = np.asarray(stock.times, dtype=float)
    arrived = np.minimum(np.asarray(stock.arrivals, dtype=float), end)
    edges = np.concatenate([placed, arrived])
    steps = np.concatenate(
        [np.ones(len(placed), int), -np.ones(len(placed), int)]
    )
    # At one time, arrivals before demands: an order that arrives as
    # another is placed leaves the count as it was.
    order = np.lexsort((steps, edges))
    edges, outstanding = edges[order], np.cumsum(steps[order])
    spans = np.diff(np.append(edges, end))
    return float(spans[outstanding >= stock.stock].sum())


class Records:
    """Each simulation's record of each shelf (``records``), in order: given
    (by the Python loop), or as the demands on the shelves in turn (by the
    compiled one), from which the shelves themselves give theirs when they
    are asked for."""

    def __init__(self) -> None:
        self._blocks: List[Any] = []

    def append(self, record: Dict[Hashable, Record]) -> None:
        self._blocks.append([record])

    def append_block(
        self,
        shelves: Shelves,
        end: float,
        count: np.ndarray,
        times: np.ndarray,
        which: np.ndarray,
    ) -> None:
        """Simulations up to ``end``, each with ``count`` demands of the
        ``times`` and the shelves (``which``, by place) that follow the ones
        before."""
        self._blocks.append(
            partial(_replayed, shelves, end, count.copy(), times, which)
        )

    def extend(self, other: "Records") -> None:
        self._blocks.extend(other._blocks)

    def __iter__(self) -> Iterator[Dict[Hashable, Record]]:
        for block in self._blocks:
            yield from block if isinstance(block, list) else block()


def _replayed(
    shelves: Shelves,
    end: float,
    count: np.ndarray,
    times: np.ndarray,
    which: np.ndarray,
) -> Iterator[Dict[Hashable, Record]]:
    """The records of the simulations whose demands these are."""
    names = list(shelves.shelves)
    stops = np.cumsum(count).tolist()
    demands = list(zip(times.tolist(), which.tolist()))
    for begin, stop in zip([0, *stops], stops):
        running = start(shelves)
        assert running is not None
        for t, k in demands[begin:stop]:
            running.stocks[names[k]].take(t)
        yield records(running, end)


def records(running: Optional[Running], end: float):
    """Each shelf's record of a simulation over ``[0, end)``."""
    if running is None:
        return None
    return {
        name: Record(
            len(stock.times),
            sum(1 for w in stock.waits if w > 0.0),
            float(sum(stock.waits)),
            _out_of_stock(stock, end),
            stock.emergencies,
        )
        for name, stock in running.stocks.items()
    }
